# -*- coding: utf-8 -*-
"""A1.2a: control matrices (random Gaussian) and PPMI RMS sweep files.

All outputs are 1024x128 float32 little-endian row-major (524288 bytes),
used via LLM_EMB_INIT=<abs path> for preset tessera_4l_wide_hd64.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.dirname(HERE)
K, DIM = 1024, 128
RMS2_SRC = os.path.join(TP, "94_a1_ppmi_sweep", "emb_init_rms2.bin")
PPMI_META_SRC = os.path.join(TP, "94_a1_ppmi_sweep", "emb_init_rms05.json")
RANDOM_SEED = 20261224


def stats(w64):
    rms = float(np.sqrt(np.mean(w64 * w64)))
    row_norms = np.sqrt(np.sum(w64 * w64, axis=1))
    wn = w64 / np.maximum(row_norms[:, None], 1e-12)
    cos = wn @ wn.T
    off = cos[~np.eye(K, dtype=bool)]
    sv = np.linalg.svd(w64, compute_uv=False)
    p = sv * sv
    p = p / p.sum()
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-300)))))
    return {
        "rms_elements": rms,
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
    }


def write_bin(name, w32):
    path = os.path.join(HERE, name)
    w32.astype("<f4").tofile(path)
    assert os.path.getsize(path) == K * DIM * 4
    return path


def write_json(name, meta):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")


def make_random(target):
    rng = np.random.default_rng(RANDOM_SEED)
    raw = rng.standard_normal((K, DIM)).astype(np.float64)
    raw_rms = float(np.sqrt(np.mean(raw * raw)))
    scale = target / raw_rms
    w32 = (raw * scale).astype(np.float32)
    w64 = w32.astype(np.float64)
    tag = ("rms04" if abs(target - 0.04) < 1e-12
           else "rms02" if abs(target - 0.02) < 1e-12
           else "rms%g" % (target * 100))
    bin_name = "emb_init_random_%s.bin" % tag
    write_bin(bin_name, w32)
    s = stats(w64)
    meta = {
        "experiment": "95_a1_ppmi_control",
        "variant": "random_%s" % tag,
        "method": "i.i.d. standard normal (numpy default_rng) scaled to exact target RMS",
        "rng": "numpy.random.default_rng(PCG64)",
        "seed": RANDOM_SEED,
        "vocab_size": K,
        "dim": DIM,
        "init_std_target": target,
        "raw_rms": raw_rms,
        "scale": scale,
        "dtype": "float32",
        "layout": "row-major (vocab_size, dim), little-endian",
        "bytes": int(w32.size * 4),
        "bin_file": bin_name,
    }
    meta.update(s)
    meta["finite"] = bool(np.all(np.isfinite(w32)))
    write_json(bin_name.replace(".bin", ".json"), meta)
    print("%-26s target=%.4f measured_rms=%.9f row_norm=%.6f+-%.6f "
          "eff_rank=%.2f bytes=%d" % (
              bin_name, target, s["rms_elements"], s["row_norm_mean"],
              s["row_norm_std"], s["effective_rank"],
              os.path.getsize(os.path.join(HERE, bin_name))))


def make_ppmi(target, tag):
    src = np.fromfile(RMS2_SRC, dtype="<f4").reshape(K, DIM).astype(np.float64)
    src_rms = float(np.sqrt(np.mean(src * src)))
    factor = target / src_rms
    w32 = (src * factor).astype(np.float32)
    w64 = w32.astype(np.float64)
    bin_name = "emb_init_%s.bin" % tag
    write_bin(bin_name, w32)
    with open(PPMI_META_SRC, encoding="utf-8") as f:
        meta = json.load(f)
    raw_rms = float(meta["raw_rms"])
    meta.update(stats(w64))
    meta.update({
        "experiment": "95_a1_ppmi_control",
        "variant": tag,
        "method": "PPMI + truncated SVD, W = U_r * S_r^p, scaled to target RMS "
                  "(rescaled linearly from 94_a1_rms2.bin; train-only stats)",
        "source_bin": "results/tessera_progress/94_a1_ppmi_sweep/emb_init_rms2.bin",
        "source_rms": src_rms,
        "rescale_factor_from_source": factor,
        "init_std_target": target,
        "scale": target / raw_rms,
        "bin_file": bin_name,
        "finite": bool(np.all(np.isfinite(w32))),
    })
    write_json(bin_name.replace(".bin", ".json"), meta)
    print("%-26s target=%.4f measured_rms=%.9f row_norm=%.6f+-%.6f "
          "eff_rank=%.2f bytes=%d" % (
              bin_name, target, meta["rms_elements"], meta["row_norm_mean"],
              meta["row_norm_std"], meta["effective_rank"],
              os.path.getsize(os.path.join(HERE, bin_name))))


def main():
    os.makedirs(HERE, exist_ok=True)
    make_random(0.04)
    make_random(0.02)
    make_ppmi(0.03, "rms03")
    make_ppmi(0.05, "rms05")
    make_ppmi(0.06, "rms06")


if __name__ == "__main__":
    main()
