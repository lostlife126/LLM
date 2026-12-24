# -*- coding: utf-8 -*-
"""93_gemma4_moe_transfer (PPMI r112, d_model=112): PPMI+SVD initialization of the tied token embedding.

Builds a rank-128 spectral initialization from the TRAIN part of the corpus
(no validation tokens are used for statistics):

  1. tokenize data/tinyshakespeare.txt with the project BPE
     (port of the tokenizer from results/tessera_progress/ctw_benchmark/ctw_bench.py);
  2. split 0.9 train / 0.1 val (same split as the trainer);
  3. symmetric co-occurrence in a window W over train tokens only;
  4. PPMI with shift k=1: max(log(c_ij * sum_c / (row_i * col_j)) - log(1), 0);
  5. truncated SVD rank R=128: W = U_r * S_r^p (p=0.5, symmetric factor);
  6. scale so that element RMS equals init_std=0.02 of the baseline model;
  7. write float32 row-major (vocab x dim) binary + JSON metadata.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATA = os.path.join(ROOT, "data")

K = 1024          # vocab size
DIM = 112         # d_model
RANK = 112        # SVD rank
W = 8             # co-occurrence window
P = 0.5           # exponent of singular values (U * S^p)
SHIFT_K = 1       # PPMI shift
INIT_STD = 0.02   # baseline ModelConfig::init_std


# --- tokenizer replica (ctw_bench.py) ---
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


def main():
    os.makedirs(HERE, exist_ok=True)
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
    print("corpus: %d tokens total, %d train, %d val (val NOT used)" %
          (n, split, n_val))

    # symmetric co-occurrence in window W over train tokens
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

    # truncated SVD (symmetric PPMI -> U == V)
    u, s, vt = np.linalg.svd(ppmi, full_matrices=False)
    energy_total = float(np.sum(s * s))
    energy_r = float(np.sum(s[:RANK] * s[:RANK]))
    energy_explained = energy_r / energy_total if energy_total > 0 else 0.0
    w_raw = u[:, :RANK] * (s[:RANK] ** P)[None, :]

    # scale to baseline element RMS = init_std
    rms_raw = float(np.sqrt(np.mean(w_raw * w_raw)))
    scale = INIT_STD / rms_raw
    w = (w_raw * scale).astype(np.float32)

    # diagnostics
    row_norms = np.sqrt(np.sum(w.astype(np.float64) ** 2, axis=1))
    elem_rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    # cosine similarity between token rows (geometry sanity)
    wn = w.astype(np.float64) / np.maximum(row_norms[:, None], 1e-12)
    cos = wn @ wn.T
    off = cos[~np.eye(K, dtype=bool)]
    # effective rank of the initialized matrix
    sv = np.linalg.svd(w.astype(np.float64), compute_uv=False)
    p_sv = sv * sv
    p_sv = p_sv / p_sv.sum()
    eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-300)))))

    bin_path = os.path.join(HERE, "emb_init_ppmi_r112.bin")
    w.tofile(bin_path)

    meta = {
        "experiment": "93_gemma4_moe_transfer (PPMI r112, d_model=112)",
        "method": "PPMI + truncated SVD, W = U_r * S_r^p, scaled to init_std",
        "tokenizer": "data/shakespeare-1024.bpe (project llm-bpe replica)",
        "corpus": "data/tinyshakespeare.txt",
        "statistics_part": "train only (first 90% tokens, val excluded)",
        "tokens_total": n,
        "tokens_train": split,
        "tokens_val_excluded": n_val,
        "vocab_size": K,
        "dim": DIM,
        "window": W,
        "shift_k": SHIFT_K,
        "rank": RANK,
        "svd_power_p": P,
        "init_std_target": INIT_STD,
        "ppmi_nonzero": nz,
        "ppmi_density": nz / float(K * K),
        "singular_values_top": [float(x) for x in s[:8]],
        "singular_value_rank112": float(s[RANK - 1]),
        "energy_total": energy_total,
        "energy_rank112": energy_r,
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
        "bin_file": "emb_init_ppmi_r112.bin",
    }
    with open(os.path.join(HERE, "emb_init_ppmi_r112.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print("W=%d p=%.2f rank=%d shift=%.1f ppmi_nnz=%d (%.1f%%)" %
          (W, P, RANK, SHIFT_K, nz, 100.0 * nz / (K * K)))
    print("energy explained rank112: %.4f (sv[0]=%.3f, sv[127]=%.4f)" %
          (energy_explained, s[0], s[RANK - 1]))
    print("raw rms=%.6g scale=%.6g -> rms=%.6g, row_norm mean=%.6f std=%.6f [%.6f, %.6f]" %
          (rms_raw, scale, elem_rms, row_norms.mean(), row_norms.std(),
           row_norms.min(), row_norms.max()))
    print("row cosine mean|.|=%.4f min=%.4f max=%.4f effective_rank=%.1f" %
          (np.mean(np.abs(off)), off.min(), off.max(), eff_rank))
    print("saved: %s (%d bytes)" % (bin_path, w.size * 4))


if __name__ == "__main__":
    sys.exit(main())
