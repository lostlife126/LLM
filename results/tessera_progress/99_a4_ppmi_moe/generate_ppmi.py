# -*- coding: utf-8 -*-
"""A4 (99_a4_ppmi_moe): PPMI+SVD embedding init files for other d_model values.

Protocol from A1 (94_a1_ppmi_sweep, best variant):
  W=8, shift k=1, p=0.5, rank=min(128, d_model), element RMS=0.04.
Statistics: TRAIN part only (first 90% tokens of data/tinyshakespeare.txt),
tokenized with data/shakespeare-1024.bpe (vocab=1024).
Writes float32 little-endian row-major (vocab, dim) binaries + JSON metadata
and verifies bit-exact reproducibility of the A1 base / rms2 variants.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATA = os.path.join(ROOT, "data")
TP = os.path.join(ROOT, "results", "tessera_progress")

K = 1024
W = 8
P = 0.5
SHIFT_K = 1
RMS_TARGET = 0.04
DIMS = [64, 128]


def load_bpe(path):
    with open(path, "r", encoding="ascii") as f:
        lines = f.read().split("\n")
    assert lines[0].strip() == "llmbpe 1", repr(lines[0])
    assert lines[1].strip().startswith("merges"), repr(lines[1])
    n = int(lines[1].split()[1])
    merges = []
    for i in range(n):
        left, right = lines[2 + i].split()
        merges.append((int(left), int(right)))
    return merges


def is_space(b):
    return b in (32, 9, 10, 13, 11, 12)


def is_letter(b):
    return (97 <= b <= 122) or (65 <= b <= 90) or b >= 0x80


def is_digit(b):
    return 48 <= b <= 57


def pre_tokenize(text):
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        start = i
        if text[i] == 32 and i + 1 < n and not is_space(text[i + 1]):
            i += 1
        head = text[i]
        if is_letter(head):
            j = i
            while j < n and is_letter(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        elif is_digit(head):
            j = i
            while j < n and is_digit(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        elif is_space(head):
            j = i
            while j < n and is_space(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        else:
            chunks.append(bytes(text[start:i + 1]))
            i += 1
    return chunks


def apply_merges(chunk, merges, rank, cache):
    cached = cache.get(chunk)
    if cached is not None:
        return cached
    syms = list(chunk)
    while True:
        best = -1
        for i in range(len(syms) - 1):
            r = rank.get((syms[i], syms[i + 1]))
            if r is not None and (best < 0 or r < best):
                best = r
        if best < 0:
            break
        left, right = merges[best]
        new = 259 + best
        out = []
        i = 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == left and syms[i + 1] == right:
                out.append(new)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    cache[chunk] = syms
    return syms


def tokenize(text, merges, rank):
    tokens = []
    cache = {}
    for chunk in pre_tokenize(text):
        tokens.extend(apply_merges(chunk, merges, rank, cache))
    return tokens, cache


def build_ppmi():
    merges = load_bpe(os.path.join(DATA, "shakespeare-1024.bpe"))
    rank = {(l, r): i for i, (l, r) in enumerate(merges)}
    assert 259 + len(merges) == K, (259 + len(merges), K)
    with open(os.path.join(DATA, "tinyshakespeare.txt"), "rb") as f:
        text = f.read()
    tokens, _ = tokenize(text, merges, rank)
    n = len(tokens)
    split = int(n * 0.9)
    train = np.asarray(tokens[:split], dtype=np.int64)
    n_val = n - split
    assert train.max() < K and train.min() >= 0

    cooc = np.zeros((K, K), dtype=np.float64)
    for d in range(1, W + 1):
        a = train[:-d]
        b = train[d:]
        cooc += np.bincount(a * K + b, minlength=K * K).reshape(K, K)
    cooc = cooc + cooc.T

    row = cooc.sum(axis=1)
    col = cooc.sum(axis=0)
    total = cooc.sum()
    assert total > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooc * total) / (row[:, None] * col[None, :]))
    pmi[~np.isfinite(pmi)] = 0.0
    ppmi = np.maximum(pmi - math.log(SHIFT_K), 0.0)
    nz = int(np.count_nonzero(ppmi > 0))
    return train, n, split, n_val, ppmi, nz


def main():
    train, n, split, n_val, ppmi, nz = build_ppmi()
    print("corpus: %d tokens total, %d train, %d val (val NOT used)" %
          (n, split, n_val))
    u, s, vt = np.linalg.svd(ppmi, full_matrices=False)
    energy_total = float(np.sum(s * s))

    checks = {}

    # --- verify reproducibility of A1 base (dim=128, rank=128, rms=0.02) ---
    def make(dim, rms_target):
        rank_r = min(128, dim)
        w_raw = u[:, :rank_r] * (s[:rank_r] ** P)[None, :]
        rms_raw = float(np.sqrt(np.mean(w_raw * w_raw)))
        scale = rms_target / rms_raw
        w = (w_raw * scale).astype(np.float32)
        return w, rank_r, rms_raw, scale

    w_base, _, _, _ = make(128, 0.02)
    base_ref_path = os.path.join(TP, "94_a1_ppmi_sweep", "emb_init_base.bin")
    if os.path.exists(base_ref_path):
        ref = np.fromfile(base_ref_path, dtype=np.float32).reshape(K, 128)
        diff = float(np.max(np.abs(w_base.astype(np.float64) -
                                    ref.astype(np.float64))))
        exact = bool(np.array_equal(w_base, ref))
        checks["base_repro_max_abs_diff"] = diff
        checks["base_repro_bit_exact"] = exact
        print("base repro: bit_exact=%s max_abs_diff=%.9g" % (exact, diff))

    w_rms2, _, _, _ = make(128, 0.04)
    rms2_ref_path = os.path.join(TP, "94_a1_ppmi_sweep", "emb_init_rms2.bin")
    if os.path.exists(rms2_ref_path):
        ref2 = np.fromfile(rms2_ref_path, dtype=np.float32).reshape(K, 128)
        diff2 = float(np.max(np.abs(w_rms2.astype(np.float64) -
                                    ref2.astype(np.float64))))
        exact2 = bool(np.array_equal(w_rms2, ref2))
        checks["rms2_repro_max_abs_diff"] = diff2
        checks["rms2_repro_bit_exact"] = exact2
        # also compare against base*2 in float64
        rescaled = (w_base.astype(np.float64) * 2.0).astype(np.float32)
        diff_r = float(np.max(np.abs(ref2.astype(np.float64) -
                                     rescaled.astype(np.float64))))
        checks["rms2_vs_base_x2_max_abs_diff"] = diff_r
        print("rms2 repro: bit_exact=%s max_abs_diff=%.9g | vs base*2=%.9g" %
              (exact2, diff2, diff_r))

    meta_all = {}
    for dim in DIMS:
        rank_r = min(128, dim)
        w, _, rms_raw, scale = make(dim, RMS_TARGET)
        energy_r = float(np.sum(s[:rank_r] * s[:rank_r]))
        row_norms = np.sqrt(np.sum(w.astype(np.float64) ** 2, axis=1))
        elem_rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
        sv = np.linalg.svd(w.astype(np.float64), compute_uv=False)
        p_sv = sv * sv
        p_sv = p_sv / p_sv.sum()
        eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-300)))))

        bin_name = "emb_init_ppmi_r%d_rms04.bin" % dim
        bin_path = os.path.join(HERE, bin_name)
        w.tofile(bin_path)
        meta = {
            "experiment": "99_a4_ppmi_moe",
            "method": "PPMI + truncated SVD, W = U_r * S_r^p, scaled to target RMS",
            "tokenizer": "data/shakespeare-1024.bpe (project llm-bpe replica)",
            "corpus": "data/tinyshakespeare.txt",
            "statistics_part": "train only (first 90% tokens, val excluded)",
            "tokens_total": n,
            "tokens_train": split,
            "tokens_val_excluded": n_val,
            "vocab_size": K,
            "dim": dim,
            "window": W,
            "shift_k": float(SHIFT_K),
            "rank": rank_r,
            "svd_power_p": P,
            "rms_target": RMS_TARGET,
            "ppmi_nonzero": nz,
            "ppmi_density": nz / float(K * K),
            "singular_values_top": [float(x) for x in s[:8]],
            "singular_value_rank_r": float(s[rank_r - 1]),
            "energy_total": energy_total,
            "energy_rank_r": energy_r,
            "energy_explained": energy_r / energy_total,
            "raw_rms": rms_raw,
            "scale": scale,
            "rms_elements": elem_rms,
            "row_norm_mean": float(row_norms.mean()),
            "row_norm_std": float(row_norms.std()),
            "row_norm_min": float(row_norms.min()),
            "row_norm_max": float(row_norms.max()),
            "zero_rows_effective": int(np.sum(row_norms < 1e-8)),
            "zero_rows_exact": int(np.sum(row_norms == 0.0)),
            "effective_rank": eff_rank,
            "dtype": "float32",
            "layout": "row-major (vocab_size, dim), little-endian",
            "bytes": int(w.size * 4),
            "bin_file": bin_name,
        }
        with open(os.path.join(HERE, "emb_init_ppmi_r%d_rms04.json" % dim),
                  "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")
        meta_all[str(dim)] = meta
        print("dim=%d rank=%d energy=%.4f rms=%.6f rownorm=%.6f zero_rows=%d "
              "bytes=%d -> %s" % (dim, rank_r, energy_r / energy_total,
                                  elem_rms, float(row_norms.mean()),
                                  meta["zero_rows_effective"], w.size * 4,
                                  bin_path))

    with open(os.path.join(HERE, "ppmi_files_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump({"checks": checks, "files": meta_all}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
