# -*- coding: utf-8 -*-
"""Summarize A4 fullval JSONs for extended presets (ctrl vs ppmi, 5 seeds)."""
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
PRESETS = ["deepseek_v2", "deepseek_v3", "tessera_hybrid"]
SEEDS = [1234, 1235, 1236, 1237, 1238]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ms(xs):
    return (sum(xs) / len(xs),
            statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    out = {}
    for p in PRESETS:
        e = {}
        for cfg in ["ctrl", "ppmi"]:
            d = os.path.join(HERE, "fullval_%s_%s" % (p, cfg))
            rows = {}
            for s in SEEDS:
                fp = os.path.join(d, "%s_s%d.fullval.json" % (cfg, s))
                if os.path.exists(fp):
                    j = load(fp)
                    rows[str(s)] = j
            e[cfg] = rows
            if rows:
                for key in ["loss", "accuracy", "top5_accuracy",
                            "bits_per_byte", "mrr", "context_gain"]:
                    vals = [r[key] for r in rows.values() if key in r]
                    if vals:
                        mn, sd = ms(vals)
                        e.setdefault(cfg + "_agg", {})[key] = {
                            "mean": mn, "std": sd, "n": len(vals)}
        common = [s for s in SEEDS if str(s) in e["ctrl"] and str(s) in e["ppmi"]]
        if common:
            diffs = [e["ppmi"][str(s)]["loss"] - e["ctrl"][str(s)]["loss"]
                     for s in common]
            mn, sd = ms(diffs)
            t = (mn / (sd / len(diffs) ** 0.5)) if sd and len(diffs) > 1 else 0.0
            e["delta"] = {
                "per_seed": {str(s): diffs[i] for i, s in enumerate(common)},
                "mean": mn, "std": sd, "t": t,
                "better": sum(1 for x in diffs if x < 0), "n": len(diffs)}
        out[p] = e

    with open(os.path.join(HERE, "summary_fullval.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    for p in PRESETS:
        e = out[p]
        print("=== fullval %s ===" % p)
        for cfg in ["ctrl", "ppmi"]:
            agg = e.get(cfg + "_agg")
            if not agg:
                continue
            print("  %-4s loss %.5f +- %.5f (n=%d) acc %.4f top5 %.4f bpb %.4f mrr %.4f ctx %.4f" % (
                cfg, agg["loss"]["mean"], agg["loss"]["std"], agg["loss"]["n"],
                agg["accuracy"]["mean"], agg["top5_accuracy"]["mean"],
                agg["bits_per_byte"]["mean"], agg["mrr"]["mean"],
                agg["context_gain"]["mean"]))
        if "delta" in e:
            d = e["delta"]
            print("  DELTA: " + " ".join("s%s=%+.5f" % (s, v)
                                         for s, v in d["per_seed"].items()) +
                  " mean=%+.5f sd=%.5f t=%.2f better=%d/%d" % (
                      d["mean"], d["std"], d["t"], d["better"], d["n"]))
        print()


if __name__ == "__main__":
    main()
