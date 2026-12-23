# -*- coding: utf-8 -*-
"""72_lowrank_tied_head_to_ffn: spectral diagnostics.

(a) Energy explained by top-96 singular values of the train-only PPMI matrix
    (same construction as 70_spectral_ppmi_init/build_ppmi_init.py).
(b) Energy explained by top-96 singular values of the learned tied
    token_embedding (1024 x 128) from 28_budget_4l_wide_hd64 seeds 1234/1235.
"""
import importlib.util
import json
import math
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATA = os.path.join(ROOT, "data")
K = 1024
DIM = 128
RANK = 96


def load_ppmi_builder():
    path = os.path.join(os.path.dirname(HERE), "70_spectral_ppmi_init",
                        "build_ppmi_init.py")
    spec = importlib.util.spec_from_file_location("build_ppmi_init", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ppmi_diagnostics():
    mod = load_ppmi_builder()
    merges = mod.load_bpe(os.path.join(DATA, "shakespeare-1024.bpe"))
    rank = {(l, r): i for i, (l, r) in enumerate(merges)}
    with open(os.path.join(DATA, "tinyshakespeare.txt"), "rb") as f:
        text = f.read()
    tokens, _ = mod.tokenize(text, merges, rank)
    split = int(len(tokens) * 0.9)
    train = np.asarray(tokens[:split], dtype=np.int64)
    cooc = np.zeros((K, K), dtype=np.float64)
    for d in range(1, mod.W + 1):
        a = train[:-d]
        b = train[d:]
        cooc += np.bincount(a * K + b, minlength=K * K).reshape(K, K)
    cooc = cooc + cooc.T
    row = cooc.sum(axis=1)
    col = cooc.sum(axis=0)
    total = cooc.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooc * total) / (row[:, None] * col[None, :]))
    pmi[~np.isfinite(pmi)] = 0.0
    ppmi = np.maximum(pmi - math.log(mod.SHIFT_K), 0.0)
    s = np.linalg.svd(ppmi, compute_uv=False)
    e = s * s
    et = float(e.sum())
    er = float(e[:RANK].sum())
    er128 = float(e[:128].sum())
    return {
        "tokens_train": int(split),
        "ppmi_nonzero": int(np.count_nonzero(ppmi > 0)),
        "rank": RANK,
        "sv_top8": [float(x) for x in s[:8]],
        "sv_rank96": float(s[RANK - 1]),
        "sv_rank128": float(s[127]),
        "energy_total": et,
        "energy_top96": er,
        "energy_top128": er128,
        "energy_explained_top96": er / et if et > 0 else 0.0,
        "energy_explained_top128": er128 / et if et > 0 else 0.0,
        "top96_share_of_top128": er / er128 if er128 > 0 else 0.0,
    }


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, n):
        out = self.data[self.pos:self.pos + n]
        if len(out) != n:
            raise ValueError("truncated")
        self.pos += n
        return out

    def u8(self):
        return struct.unpack("<B", self.take(1))[0]

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def i64(self):
        return struct.unpack("<q", self.take(8))[0]

    def f32(self):
        return struct.unpack("<f", self.take(4))[0]


def skip_f32_array(r, stride):
    n = r.u32()
    r.take(n * stride)
    return n


def parse_checkpoint(path):
    with open(path, "rb") as f:
        r = Reader(f.read())
    magic = r.u32()
    version = r.u32()
    endian = r.u32()
    fmark = r.f32()
    assert magic == 0x574D4C4C, hex(magic)
    assert endian == 0x01020304
    assert abs(fmark - 1.5) < 1e-6
    cfg = {}
    for key in ["vocab_size", "d_model", "n_layers", "n_heads",
                "n_kv_heads", "max_seq_len", "ffn_hidden"]:
        cfg[key] = r.i64()
    r.f32(); r.f32(); r.f32()
    r.u8()
    if version >= 2:
        r.u8(); r.u8(); r.u8(); r.u8()
    if version >= 3:
        r.u8(); r.f32()
    if version >= 4:
        r.f32()
    if version >= 5:
        r.i64(); r.u8(); r.u8(); r.f32(); r.f32()
        r.i64(); r.i64(); r.f32(); r.f32()
    if version >= 6:
        r.i64(); r.i64(); r.u8(); r.u8()
        skip_f32_array(r, 8)
        skip_f32_array(r, 8)
        skip_f32_array(r, 1)
        skip_f32_array(r, 4)
    if version >= 7:
        r.u8()
    if version >= 8:
        r.u8(); r.u8(); r.f32(); r.i64()
        r.f32(); r.f32(); r.f32(); r.f32(); r.f32()
    if version >= 9:
        r.i64()
        n = r.u32(); r.take(n)
        r.i64(); r.i64(); r.i64(); r.i64(); r.i64(); r.i64()
        r.u8()
    if version >= 10:
        n = r.u32(); r.take(n * 4)
        n = r.u32(); r.take(n * 8)
        n = r.u32(); r.take(n * 8)
        r.i64()
    if version >= 11:
        r.i64(); r.i64()
    if version >= 12:
        r.i64(); r.i64(); r.i64(); r.i64()
        r.u8(); r.f32(); r.f32()
    if version >= 13:
        r.i64(); r.f32()
    if version >= 14:
        r.f32()
    if version >= 15:
        cfg["embedding_rank"] = r.i64()
    if version >= 16:
        r.i64(); r.i64(); r.i64()
    if version >= 17:
        r.i64(); r.i64()
    if version >= 18:
        r.i64(); r.i64()
    if version >= 19:
        r.i64(); r.i64()
    if version >= 20:
        r.i64(); r.i64()
    if version >= 21:
        r.i64(); r.i64(); r.i64()
    if version >= 22:
        r.i64(); r.i64(); r.i64()
    if version >= 23:
        cfg["emb_rank"] = r.i64()
    step = r.i64()
    count = r.u32()
    params = {}
    for _ in range(count):
        nlen = r.u32()
        name = r.take(nlen).decode("ascii")
        ndim = r.u32()
        dims = [r.u32() for _ in range(ndim)]
        numel = 1
        for d in dims:
            numel *= d
        raw = r.take(numel * 4)
        if name in ("token_embedding", "emb_u", "emb_v"):
            arr = np.frombuffer(raw, dtype="<f4").reshape(dims)
            params[name] = arr.astype(np.float64)
    return {"version": version, "step": step, "config": cfg, "params": params}


def read_embedding_scan(path):
    raw = open(path, "rb").read()
    version = struct.unpack("<I", raw[4:8])[0]
    idx = raw.find(b"token_embedding")
    if idx < 0:
        idx = raw.find(b"emb_u")
    if idx < 0:
        raise ValueError("embedding parameter name not found")
    nlen = struct.unpack("<I", raw[idx - 4:idx])[0]
    name = raw[idx:idx + nlen].decode("ascii")
    pos = idx + nlen
    ndim = struct.unpack("<I", raw[pos:pos + 4])[0]
    pos += 4
    dims = list(struct.unpack("<" + "q" * ndim, raw[pos:pos + 8 * ndim]))
    pos += 8 * ndim
    numel = 1
    for d in dims:
        numel *= d
    arr = np.frombuffer(raw[pos:pos + numel * 4], dtype="<f4").reshape(dims)
    return version, name, arr.astype(np.float64)


def spectrum_diagnostics(paths):
    out = {}
    for tag, path in paths.items():
        version, pname, tab = read_embedding_scan(path)
        s = np.linalg.svd(tab, compute_uv=False)
        e = s * s
        et = float(e.sum())
        er = float(e[:RANK].sum())
        er128 = float(e[:128].sum())
        out[tag] = {
            "path": os.path.relpath(path, ROOT),
            "version": version,
            "param_name": pname,
            "shape": list(tab.shape),
            "sv_top8": [float(x) for x in s[:8]],
            "sv_rank96": float(s[RANK - 1]),
            "sv_rank128": float(s[127]) if len(s) >= 128 else None,
            "energy_total": et,
            "energy_top96": er,
            "energy_top128": er128,
            "energy_explained_top96": er / et if et > 0 else 0.0,
            "energy_explained_top128": er128 / et if et > 0 else 0.0,
            "top96_share_of_top128": er / er128 if er128 > 0 else 0.0,
        }
    return out


def main():
    result = {}
    if "--skip-ppmi" not in sys.argv:
        result["ppmi"] = ppmi_diagnostics()
        print("PPMI top-96 energy:", result["ppmi"]["energy_explained_top96"])
    paths = {}
    for seed in (1234, 1235):
        paths["28_4l_s%d" % seed] = os.path.join(
            ROOT, "results", "tessera_progress", "28_budget_4l_wide_hd64",
            "seed_%d" % seed,
            "28_budget_4l_wide_hd64_s%d.llmw" % seed)
    result["learned_embeddings"] = spectrum_diagnostics(paths)
    out = os.path.join(HERE, "spectrum_diagnostics.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.exit(main())
