# -*- coding: utf-8 -*-
"""94_a1_ppmi_sweep: parameter sweep of the PPMI+SVD embedding init (mechanism 70).

Same tokenizer / train-only statistics as 70_spectral_ppmi_init/build_ppmi_init.py:
  1. tokenize data/tinyshakespeare.txt with data/shakespeare-1024.bpe replica;
  2. first 90% tokens = train (val tokens NOT used);
  3. symmetric co-occurrence in window W over train;
  4. PPMI with shift k: max(log(c_ij * total / (row_i * col_j)) - log(k), 0);
  5. truncated SVD rank R: W_raw = U_r * S_r^p;
  6. scale so element RMS == target RMS (baseline init_std = 0.02);
  7. optional zero-row fill (rows with norm < 1e-8 replaced by mean of nonzero
     rows, then rescaled to the same element RMS);
  8. optional rank R < 128 embedded into 128 dims by right-multiplication with a
     fixed-seed random row-orthonormal matrix Q (R x 128, Q Q^T = I_R);
  9. write float32 row-major (vocab x dim) binary + JSON metadata.

Variants:
  base : W=8,  k=1, p=0.5,  R=128, RMS=0.02  (repro check vs 70_spectral_ppmi_init)
  w4   : W=4
  w16  : W=16
  p025 : p=0.25
  k2   : k=2  (stronger sparsification: subtract log(2) ~ 0.693)
  rms2 : RMS=0.04 (2x init_std)
  rms05: RMS=0.01 (0.5x init_std)
  zfill: zero-row fill (mean of nonzero rows) on base
  rank96: R=96 embedded into 128 dims with random orthonormal Q (seed 20261224)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATA = os.path.join(ROOT, "data")
BASE70 = os.path.join(ROOT, "results", "tessera_progress",
                      "70_spectral_ppmi_init", "emb_init_ppmi.bin")

K = 1024          # vocab size
DIM = 128         # d_model
INIT_STD = 0.02   # baseline ModelConfig::init_std
MIX_SEED = 20261224


# --- tokenizer replica (ctw_bench.py, identical to 70 build_ppmi_init.py) ---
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


def build_ppmi(train, window, shift_k):
    cooc = np.zeros((K, K), dtype=np.float64)
    for d in range(1, window + 1):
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
    ppmi = np.maximum(pmi - math.log(shift_k), 0.0)
    return ppmi


def build_variant(ppmi, name, window, shift_k, p, rank, rms_target,
                  zero_fill=False, extra=None):
    u, s, _vt = np.linalg.svd(ppmi, full_matrices=False)
    energy_total = float(np.sum(s * s))
    energy_r = float(np.sum(s[:rank] * s[:rank]))
    energy_explained = energy_r / energy_total if energy_total > 0 else 0.0
    w_raw = u[:, :rank] * (s[:rank] ** p)[None, :]

    mix_desc = None
    if rank < DIM:
        rng = np.random.default_rng(MIX_SEED)
        # columns of q are orthonormal (128 x rank); Q = q^T is rank x 128
        # with row-orthonormal rows: Q Q^T = I_rank.
        g = rng.standard_normal((DIM, rank))
        q, r = np.linalg.qr(g)
        q = q[:, :rank]
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs[None, :]
        q_row = q.T
        assert q_row.shape == (rank, DIM)
        assert np.allclose(q_row @ q_row.T, np.eye(rank), atol=1e-9)
        w_raw = w_raw @ q_row
        assert w_raw.shape == (K, DIM), w_raw.shape
        mix_desc = {
            "mix": "right-multiply by row-orthonormal Q = q^T (rank x dim), "
                   "Q Q^T = I_rank; q = orthonormal columns of QR(N(0,1) "
                   "(dim x rank))",
            "mix_seed": MIX_SEED,
            "mix_method": "QR of N(0,1) (128 x rank), sign-normalized",
        }

    fill_desc = None
    if zero_fill:
        rn = np.sqrt(np.sum(w_raw * w_raw, axis=1))
        zero_mask = rn < 1e-8
        n_zero = int(np.sum(zero_mask))
        mean_row = w_raw[~zero_mask].mean(axis=0)
        w_raw[zero_mask] = mean_row[None, :]
        fill_desc = {
            "zero_fill": "mean of nonzero-norm rows",
            "zero_rows_filled": n_zero,
            "zero_fill_rms_after_rescale": rms_target,
        }

    rms_raw = float(np.sqrt(np.mean(w_raw * w_raw)))
    scale = rms_target / rms_raw
    w64 = w_raw * scale
    w = w64.astype(np.float32)

    row_norms = np.sqrt(np.sum(w.astype(np.float64) ** 2, axis=1))
    elem_rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    wn = w.astype(np.float64) / np.maximum(row_norms[:, None], 1e-12)
    cos = wn @ wn.T
    off = cos[~np.eye(K, dtype=bool)]
    sv = np.linalg.svd(w.astype(np.float64), compute_uv=False)
    p_sv = sv * sv
    p_sv = p_sv / p_sv.sum()
    eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-300)))))
    nz = int(np.count_nonzero(ppmi > 0))

    bin_name = "emb_init_%s.bin" % name
    json_name = "emb_init_%s.json" % name
    bin_path = os.path.join(HERE, bin_name)
    w.tofile(bin_path)

    meta = {
        "experiment": "94_a1_ppmi_sweep",
        "variant": name,
        "method": "PPMI + truncated SVD, W = U_r * S_r^p, scaled to target RMS",
        "tokenizer": "data/shakespeare-1024.bpe (project llm-bpe replica)",
        "corpus": "data/tinyshakespeare.txt",
        "statistics_part": "train only (first 90% tokens, val excluded)",
        "tokens_total": 457105,
        "tokens_train": 411394,
        "tokens_val_excluded": 45711,
        "vocab_size": K,
        "dim": DIM,
        "window": window,
        "shift_k": shift_k,
        "rank": rank,
        "svd_power_p": p,
        "init_std_target": rms_target,
        "ppmi_nonzero": nz,
        "ppmi_density": nz / float(K * K),
        "singular_values_top": [float(x) for x in s[:8]],
        "singular_value_rank_r": float(s[rank - 1]),
        "energy_total": energy_total,
        "energy_rank_r": energy_r,
        "energy_explained": energy_explained,
        "raw_rms": rms_raw,
        "scale": scale,
        "rms_elements": elem_rms,
        "row_norm_mean": float(row_norms.mean()),
        "row_norm_std": float(row_norms.std()),
        "row_norm_min": float(row_norms.min()),
        "row_norm_max": float(row_norms.max()),
        "zero_rows_effective": int(np.sum(row_norms < 1e-8)),
        "zero_rows_exact": int(np.sum(row_norms == 0.0)),
        "row_cosine_mean_abs": float(np.mean(np.abs(off))),
        "row_cosine_max": float(off.max()),
        "row_cosine_min": float(off.min()),
        "effective_rank": eff_rank,
        "dtype": "float32",
        "layout": "row-major (vocab_size, dim), little-endian",
        "bytes": int(w.size * 4),
        "bin_file": bin_name,
    }
    if mix_desc:
        meta.update(mix_desc)
    if fill_desc:
        meta.update(fill_desc)
    if extra:
        meta.update(extra)
    with open(os.path.join(HERE, json_name), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print("%-7s W=%2d k=%g p=%.2f R=%3d rms=%.3f ppmi_nnz=%d energy=%.4f "
          "row_norm=%.4f+-%.4f zero=%d eff_rank=%.1f sv0=%.2f sv[R-1]=%.3f" %
          (name, window, shift_k, p, rank, rms_target, nz, energy_explained,
           row_norms.mean(), row_norms.std(), int(np.sum(row_norms < 1e-8)),
           eff_rank, s[0], s[rank - 1]))
    return bin_path, w


def main():
    os.makedirs(HERE, exist_ok=True)
    merges = load_bpe(os.path.join(DATA, "shakespeare-1024.bpe"))
    rank_map = {(l, r): i for i, (l, r) in enumerate(merges)}
    assert 259 + len(merges) == K, (259 + len(merges), K)
    with open(os.path.join(DATA, "tinyshakespeare.txt"), "rb") as f:
        text = f.read()
    tokens, _ = tokenize(text, merges, rank_map)
    n = len(tokens)
    split = int(n * 0.9)
    train = np.asarray(tokens[:split], dtype=np.int64)
    n_val = n - split
    assert train.max() < K and train.min() >= 0
    assert split == 411394 and n_val == 45711, (split, n_val)
    print("corpus: %d tokens total, %d train, %d val (val NOT used)" %
          (n, split, n_val))

    # PPMI matrices needed: W=4,8,16 at k=1; W=8 at k=2
    ppmi = {}
    for wnd, k in ((4, 1.0), (8, 1.0), (16, 1.0), (8, 2.0)):
        ppmi[(wnd, k)] = build_ppmi(train, wnd, k)

    results = {}

    # base (reproducibility check)
    _, w_base = build_variant(ppmi[(8, 1.0)], "base", 8, 1.0, 0.5, 128,
                              0.02)
    if os.path.exists(BASE70):
        ref = np.fromfile(BASE70, dtype=np.float32)
        cur = w_base.astype(np.float32).ravel()
        if ref.size == cur.size:
            max_abs = float(np.max(np.abs(ref.astype(np.float64) -
                                         cur.astype(np.float64))))
            eq = bool(np.array_equal(ref, cur))
            print("BASE_REPRO: size=%d max_abs_diff=%.6g bit_exact=%s" %
                  (ref.size, max_abs, eq))
            results["base_repro_max_abs_diff"] = max_abs
            results["base_repro_bit_exact"] = eq
        else:
            print("BASE_REPRO: size mismatch ref=%d cur=%d" %
                  (ref.size, cur.size))
    else:
        print("BASE_REPRO: reference file missing:", BASE70)

    build_variant(ppmi[(4, 1.0)], "w4", 4, 1.0, 0.5, 128, 0.02)
    build_variant(ppmi[(16, 1.0)], "w16", 16, 1.0, 0.5, 128, 0.02)
    build_variant(ppmi[(8, 1.0)], "p025", 8, 1.0, 0.25, 128, 0.02)
    build_variant(ppmi[(8, 2.0)], "k2", 8, 2.0, 0.5, 128, 0.02)
    build_variant(ppmi[(8, 1.0)], "rms2", 8, 1.0, 0.5, 128, 0.04)
    build_variant(ppmi[(8, 1.0)], "rms05", 8, 1.0, 0.5, 128, 0.01)
    build_variant(ppmi[(8, 1.0)], "zfill", 8, 1.0, 0.5, 128, 0.02,
                  zero_fill=True)
    build_variant(ppmi[(8, 1.0)], "rank96", 8, 1.0, 0.5, 96, 0.02)

    with open(os.path.join(HERE, "build_variants_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print("DONE")


if __name__ == "__main__":
    sys.exit(main())
