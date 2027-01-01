#!/usr/bin/env python3
"""PPMI + SVD инициализация эмбеддинга для Aurelia.

Вход — файл ОБУЧАЮЩИХ токенов из apps/tokenize_dump (int32 LE): в нём нет ни
проверочной, ни тестовой части, поэтому утечки быть не может. Метод как в
журнале Tessera (70_spectral_ppmi_init): симметричная совстречаемость в окне,
PPMI со сдвигом, усечённый SVD, W = U_r * S_r^p, затем масштаб к заданному RMS
элементов. Выход — float32 row-major (vocab x dim) для LLM_EMB_INIT.

  tokenize_dump data/tinyshakespeare.txt data/shakespeare-1024.bpe train.tok
  python3 tools/aurelia/build_ppmi_init.py --tokens train.tok --vocab-size 1024 \
      --dim 128 --out ppmi128.bin
"""

import argparse
import json
import math
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--shift", type=float, default=1.0)
    parser.add_argument("--power", type=float, default=0.5)
    parser.add_argument("--rms", type=float, default=0.04,
                        help="целевой RMS элементов (в журнале Tessera 0.04 "
                             "лучше 0.02)")
    args = parser.parse_args()

    k = args.vocab_size
    if args.dim > k:
        raise SystemExit("dim (%d) не может превышать vocab-size (%d)"
                         % (args.dim, k))
    train = np.fromfile(args.tokens, dtype="<i4").astype(np.int64)
    if train.size <= args.window + 1:
        raise SystemExit("слишком мало токенов: %d" % train.size)
    if train.min() < 0 or train.max() >= k:
        raise SystemExit("токены вне словаря [0, %d): min=%d max=%d"
                         % (k, train.min(), train.max()))

    cooc = np.zeros((k, k), dtype=np.float64)
    for d in range(1, args.window + 1):
        cooc += np.bincount(train[:-d] * k + train[d:],
                            minlength=k * k).reshape(k, k)
    cooc = cooc + cooc.T
    row = cooc.sum(axis=1)
    col = cooc.sum(axis=0)
    total = cooc.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooc * total) / (row[:, None] * col[None, :]))
    pmi[~np.isfinite(pmi)] = 0.0
    ppmi = np.maximum(pmi - math.log(args.shift), 0.0)

    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    raw = u[:, :args.dim] * (s[:args.dim] ** args.power)[None, :]
    raw_rms = float(np.sqrt(np.mean(raw * raw)))
    if not raw_rms > 0:
        raise SystemExit("нулевая матрица после SVD")
    weights = (raw * (args.rms / raw_rms)).astype("<f4")
    if not np.all(np.isfinite(weights)):
        raise SystemExit("нефинитные значения в инициализации")
    weights.tofile(args.out)

    row_norms = np.sqrt(np.sum(weights.astype(np.float64) ** 2, axis=1))
    meta = {
        "tokens_train": int(train.size), "vocab_size": k, "dim": args.dim,
        "window": args.window, "shift": args.shift, "power": args.power,
        "rms_target": args.rms,
        "rms_actual": float(np.sqrt(np.mean(weights.astype(np.float64) ** 2))),
        "zero_rows": int(np.sum(row_norms < 1e-8)),
        "energy_explained": float(np.sum(s[:args.dim] ** 2) / np.sum(s ** 2)),
        "bytes": int(weights.size * 4),
    }
    with open(args.out + ".json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
        handle.write("\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    sys.exit(main())
