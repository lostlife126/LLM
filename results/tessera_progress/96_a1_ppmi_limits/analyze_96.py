# -*- coding: utf-8 -*-
"""Summarize 96_a1 PPMI-init limits: untied, blend, 4000 steps (2 seeds)."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.dirname(HERE)
SEEDS = [1234, 1235]

REF = [
    ("28_4l", "28_budget_4l_wide_hd64"),
    ("rms2", "94_a1_rms2"),
]
VARIANTS = [
    ("untied_base", "96_a1_untied_base"),
    ("untied_ppmi", "96_a1_untied_ppmi"),
    ("blend05", "96_a1_blend05"),
    ("blend075", "96_a1_blend075"),
    ("4000_base", "96_a1_4000_base"),
    ("4000_rms2", "96_a1_4000_rms2"),
]


def load(exp, seed):
    p = os.path.join(TP, exp, "seed_%d" % seed,
                     "%s_s%d.llmw.metrics.json" % (exp, seed))
    with open(p, encoding="utf-8") as f:
        return json.load(f)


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
        "mrr": q["validation_mrr"],
        "grad": d["grad_norm_mean"],
        "clip": d["grad_clipped_fraction"],
        "upd": d["update_ratio_mean"],
        "sec": r["seconds"],
        "params": m["params"]["total"],
        "emb_init": m.get("emb_init"),
        "init_std": m.get("config", {}).get("init_std"),
        "steps": m.get("training", {}).get("steps"),
        "warmup": m.get("training", {}).get("warmup_steps"),
    }


def ms(xs):
    return (sum(xs) / len(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    data = {}
    print("=== references (2 seeds) ===")
    for label, exp in REF:
        rows = {s: row(exp, s) for s in SEEDS}
        mx = ms([rows[s]["loss"] for s in SEEDS])
        print("%-12s %s mean %.5f+-%.5f" % (
            label, ", ".join("%d=%.5f" % (s, rows[s]["loss"]) for s in SEEDS),
            mx[0], mx[1]))
        data[label] = {
            "exp": exp,
            "seeds": {str(s): rows[s] for s in SEEDS},
            "mean": mx[0], "std": mx[1],
        }
    m28 = data["28_4l"]["mean"]
    mrms2 = data["rms2"]["mean"]
    print()
    print("=== variants ===")
    out = {}
    for label, exp in VARIANTS:
        try:
            rows = {s: row(exp, s) for s in SEEDS}
        except FileNotFoundError:
            print("%-12s MISSING" % label)
            continue
        mx = ms([rows[s]["loss"] for s in SEEDS])
        print("%-12s seeds: %s | mean %.5f+-%.5f | d28 %+.5f | drms2 %+.5f" % (
            label,
            ", ".join("%d=%.5f" % (s, rows[s]["loss"]) for s in SEEDS),
            mx[0], mx[1], mx[0] - m28, mx[0] - mrms2))
        for s in SEEDS:
            r = rows[s]
            e = r["emb_init"] or {}
            print("   s%d loss %.5f acc %.2f%% top5 %.2f%% bpb %.4f ppl %.2f "
                  "mrr %.4f grad %.3f clip %.4f upd %.6f sec %.1f params %s "
                  "steps %s | emb blend %s rms %.5f seed %.5f file %.5f cos %+.5f zero %s" % (
                      s, r["loss"], 100 * r["acc"], 100 * r["top5"],
                      r["bpb"], r["ppl"], r["mrr"], r["grad"], r["clip"],
                      r["upd"], r["sec"], r["params"], r["steps"],
                      e.get("blend", "-"), e.get("rms", 0),
                      e.get("rms_seed", 0), e.get("rms_file", 0),
                      e.get("cosine_with_seed", 0), e.get("zero_rows", -1)))
        out[label] = {
            "exp": exp,
            "seeds": {str(s): {k: rows[s][k] for k in
                               ("loss", "ppl", "acc", "top5", "bpb", "mrr",
                                "grad", "clip", "upd", "sec", "params",
                                "emb_init", "init_std", "steps", "warmup")}
                      for s in SEEDS},
            "mean": mx[0], "std": mx[1],
            "delta_28": mx[0] - m28,
            "delta_rms2": mx[0] - mrms2,
        }
    res = {"references": data, "variants": out}
    with open(os.path.join(HERE, "summary_screening.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
