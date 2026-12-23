# -*- coding: utf-8 -*-
"""Summarize 70_spectral_ppmi_init screening vs 28_budget_4l_wide_hd64."""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
EXP = "70_spectral_ppmi_init"
BASE = "28_budget_4l_wide_hd64"
SEEDS = [1234, 1235]
STEPS = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]


def load(exp, seed):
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
        "ppl": m["loss"]["validation_final_perplexity"],
        "acc": q["final_validation_accuracy"],
        "top5": q["validation_top5_accuracy"],
        "bpb": q["validation_bits_per_byte"],
        "ctx": ctx_gain(m),
        "grad": d["grad_norm_mean"],
        "clip": d["grad_clipped_fraction"],
        "upd": d["update_ratio_mean"],
        "sec": r["seconds"],
        "params": m["params"]["total"],
        "mrr": q["validation_mrr"],
        "tail": q["validation_loss_tail_tokens"],
        "emb_init": m.get("emb_init"),
        "val_steps": {int(v["step"]): v["loss"] for v in m["validation_history"]},
    }


def mean_std(xs):
    if len(xs) < 2:
        return xs[0], 0.0
    return sum(xs) / len(xs), statistics.stdev(xs)


def main():
    rows = {s: row(EXP, s) for s in SEEDS}
    base = {s: row(BASE, s) for s in SEEDS}
    for key in ["loss", "ppl", "acc", "top5", "bpb", "ctx", "grad", "upd",
                "sec", "mrr", "tail"]:
        bm, bs = mean_std([base[s][key] for s in SEEDS])
        nm, ns = mean_std([rows[s][key] for s in SEEDS])
        fmt = (lambda x: "%.5f" % x) if key == "loss" else (lambda x: "%.4f" % x)
        print("%-5s base=%s±%s new=%s±%s delta=%+.5f" %
              (key, fmt(bm), fmt(bs), fmt(nm), fmt(ns), nm - bm))
    print()
    for s in SEEDS:
        r, b = rows[s], base[s]
        print("seed %d: loss %.5f (base %.5f, d=%+.5f) ppl %.2f acc %.2f%% top5 %.2f%% bpb %.4f ctx %.4f grad %.3f upd %.6f sec %.1f mrr %.4f tail %.4f params %d" %
              (s, r["loss"], b["loss"], r["loss"] - b["loss"], r["ppl"],
               100 * r["acc"], 100 * r["top5"], r["bpb"], r["ctx"], r["grad"],
               r["upd"], r["sec"], r["mrr"], r["tail"], r["params"]))
        if r["emb_init"]:
            e = r["emb_init"]
            print("  emb_init: rms=%.6f seed=%.6f cos=%.6f row_norm=%.6f zero_rows=%d" %
                  (e["rms"], e["rms_seed"], e["cosine_with_seed"],
                   e["mean_row_norm"], e["zero_rows"]))
        print("  sec: " + ", ".join("%d=%.5f(base %.5f, d=%+.5f)" %
              (st, r["val_steps"][st], b["val_steps"][st],
               r["val_steps"][st] - b["val_steps"][st])
              for st in (400, 800, 1200)))
    print()
    for st in (400, 800, 1200):
        bm, bs = mean_std([base[s]["val_steps"][st] for s in SEEDS])
        nm, ns = mean_std([rows[s]["val_steps"][st] for s in SEEDS])
        print("step %d: base %.5f±%.5f new %.5f±%.5f delta %+.5f" %
              (st, bm, bs, nm, ns, nm - bm))


if __name__ == "__main__":
    main()
