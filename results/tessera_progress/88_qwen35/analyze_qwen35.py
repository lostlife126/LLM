# -*- coding: utf-8 -*-
"""Summarize 88_qwen35 screening/5-seed results vs reference_5seeds/qwen35 and matched control."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SEEDS5 = [1234, 1235, 1236, 1237, 1238]
SEEDS2 = [1234, 1235]


def load(exp, seed):
    if exp == "baseline":
        p = os.path.join(ROOT, "results", "reference_5seeds", "qwen35",
                         "seed_%d" % seed,
                         "qwen35_s%d.llmw.metrics.json" % seed)
    else:
        p = os.path.join(ROOT, "results", "tessera_progress", exp,
                         "seed_%d" % seed,
                         "%s_s%d.llmw.metrics.json" % (exp, seed))
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ctx_gain(m):
    v = m["validation_history"][-1]
    q = v["loss_by_quarter"]
    return q[0] - q[3]


def row(exp, seed):
    m = load(exp, seed)
    q = m["quality"]
    d = m["dynamics"]
    r = m["runtime"]
    return {
        "loss": m["loss"]["validation_final"],
        "acc": q["final_validation_accuracy"],
        "top5": q["validation_top5_accuracy"],
        "mrr": q["validation_mrr"],
        "bpb": q["validation_bits_per_byte"],
        "ctx": ctx_gain(m),
        "grad": d["grad_norm_mean"],
        "clip": d["grad_clipped_fraction"],
        "upd": d["update_ratio_mean"],
        "sec": r["seconds"],
        "params": m["params"]["total"],
        "ema": m.get("ema"),
        "emb_init": m.get("emb_init"),
        "val_steps": {int(v["step"]): v["loss"] for v in m["validation_history"]},
        "train_final": m["loss"]["train_final"],
        "lr": m["training"].get("max_learning_rate"),
        "gc": m["training"].get("grad_clip"),
    }


def mean_std(xs):
    if len(xs) < 2:
        return xs[0], 0.0
    return sum(xs) / len(xs), statistics.stdev(xs)


def show(exp, seeds, base="baseline"):
    rows = {s: row(exp, s) for s in seeds}
    bas = {s: row(base, s) for s in seeds}
    print("=== %s (n=%d) vs %s ===" % (exp, len(seeds), base))
    print("seed  val        base       delta      acc     top5    mrr     bpb")
    for s in seeds:
        r, b = rows[s], bas[s]
        print("%d  %.5f  %.5f  %+.5f  %.4f  %.4f  %.4f  %.4f" % (
            s, r["loss"], b["loss"], r["loss"] - b["loss"], r["acc"],
            r["top5"], r["mrr"], r["bpb"]))
    for key in ["loss", "acc", "top5", "mrr", "bpb", "ctx", "grad", "upd",
                "sec", "train_final"]:
        bm, bs = mean_std([bas[s][key] for s in seeds])
        nm, ns = mean_std([rows[s][key] for s in seeds])
        fmt = "%.5f" if key in ("loss", "train_final") else "%.4f"
        print("  %-11s base=%s+%s new=%s+%s delta=%+.5f" % (
            key, fmt % bm, fmt % bs, fmt % nm, fmt % ns, nm - bm))
    for st in (400, 800, 1200, 1600, 2000):
        if st in rows[seeds[0]]["val_steps"]:
            bm, bs = mean_std([bas[s]["val_steps"][st] for s in seeds])
            nm, ns = mean_std([rows[s]["val_steps"][st] for s in seeds])
            print("  step %4d   base=%.5f+%.5f new=%.5f+%.5f delta=%+.5f" % (
                st, bm, bs, nm, ns, nm - bm))
    for s in seeds:
        r = rows[s]
        ex = ""
        if r["ema"]:
            e = r["ema"]
            ex += " | ema upd=%d d_rel=%.4f vtheta=%.5f vema=%.5f gain=%+.5f" % (
                e["updates"], e["distance_rel"], e["val_loss_theta"],
                e["val_loss_ema"], e["val_gain"])
        if r["emb_init"]:
            e = r["emb_init"]
            ex += " | emb zero_rows=%d cos=%.4f rms=%.4f" % (
                e["zero_rows"], e["cosine_with_seed"], e["rms"])
        print("  seed %d: grad=%.3f clip=%.4f upd=%.6f sec=%.1f lr=%g gc=%g%s" % (
            s, r["grad"], r["clip"], r["upd"], r["sec"], r["lr"], r["gc"], ex))
    print()


def main():
    show("88_qwen35_ema", SEEDS2, "baseline")
    show("88_qwen35_ema", SEEDS2, "88_qwen35_control")
    show("88_qwen35_ppmi", SEEDS5, "baseline")
    show("88_qwen35_ppmi", SEEDS2, "88_qwen35_control")
    show("88_qwen35_ppmi", SEEDS5, "88_qwen35_control")
    show("88_qwen35_both", SEEDS2, "baseline")
    show("88_qwen35_both", SEEDS2, "88_qwen35_control")
    show("88_qwen35_both", SEEDS2, "88_qwen35_ppmi")
    show("88_qwen35_control", SEEDS5, "baseline")


if __name__ == "__main__":
    main()
