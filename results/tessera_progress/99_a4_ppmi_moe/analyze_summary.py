# -*- coding: utf-8 -*-
"""A4 summary: 2-seed (and optional 5-seed) screening tables for 4 presets."""
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TP = os.path.join(ROOT, "results", "tessera_progress")

PRESETS = ["deepseek_v2", "deepseek_v3", "tessera_hybrid", "tessera_wide_hybrid"]
SEEDS2 = [1234, 1235]
SEEDS5 = [1234, 1235, 1236, 1237, 1238]


def load_metrics(exp, seed):
    p = os.path.join(TP, exp, "seed_%d" % seed,
                     "%s_s%d.llmw.metrics.json" % (exp, seed))
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def row(m):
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
        "ctx": d.get("validation_context_gain"),
        "grad_mean": d.get("grad_norm_mean"),
        "clip_frac": d.get("grad_clipped_fraction"),
        "upd_mean": d.get("update_ratio_mean"),
        "sec": r.get("seconds"),
        "params": m["params"]["total"],
        "emb_init": m.get("emb_init"),
    }


def ms(xs):
    if not xs:
        return None, None
    return (sum(xs) / len(xs),
            statistics.stdev(xs) if len(xs) > 1 else 0.0)


def collect(exp, seeds):
    out = {}
    for s in seeds:
        m = load_metrics(exp, s)
        if m is not None:
            out[str(s)] = row(m)
    return out


def main():
    summary = {"presets": {}}
    for p in PRESETS:
        ctrl_exp = "99_a4_%s_ctrl" % p
        ppmi_exp = "99_a4_%s_ppmi" % p
        entry = {}
        all_seeds = sorted(set(
            [int(s) for s in collect(ctrl_exp, SEEDS5)] +
            [int(s) for s in collect(ppmi_exp, SEEDS5)]))
        ctrl = collect(ctrl_exp, all_seeds)
        ppmi = collect(ppmi_exp, all_seeds)
        common = [s for s in all_seeds if str(s) in ctrl and str(s) in ppmi]
        entry["seeds_available"] = common
        entry["ctrl"] = ctrl
        entry["ppmi"] = ppmi
        for name, rows in [("ctrl", ctrl), ("ppmi", ppmi)]:
            if not rows:
                continue
            n = len(rows)
            agg = {}
            for key in ["loss", "ppl", "acc", "top5", "bpb", "mrr", "ctx",
                        "grad_mean", "clip_frac", "upd_mean", "sec"]:
                vals = [r[key] for r in rows.values() if r[key] is not None]
                mn, sd = ms(vals)
                agg[key] = {"mean": mn, "std": sd, "n": len(vals)}
            entry[name + "_agg"] = agg
        if common:
            diffs = [ppmi[str(s)]["loss"] - ctrl[str(s)]["loss"]
                     for s in common]
            mn, sd = ms(diffs)
            t = (mn / (sd / len(diffs) ** 0.5)) if sd and sd > 0 and len(diffs) > 1 else 0.0
            entry["delta"] = {
                "per_seed": {str(s): diffs[i] for i, s in enumerate(common)},
                "mean": mn, "std": sd, "t": t,
                "better": sum(1 for x in diffs if x < 0), "n": len(diffs),
            }
        summary["presets"][p] = entry

    with open(os.path.join(HERE, "summary_screening.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    for p in PRESETS:
        e = summary["presets"][p]
        print("=== %s ===" % p)
        common = e.get("seeds_available", [])
        if not common:
            print("  no data yet")
            continue
        for name in ["ctrl", "ppmi"]:
            agg = e.get(name + "_agg")
            print("  %-4s n=%d loss %.5f +- %.5f" % (
                name, agg["loss"]["n"], agg["loss"]["mean"], agg["loss"]["std"]))
            for s in common:
                r = e[name][str(s)]
                print("    s%d loss=%.5f acc=%.4f top5=%.4f bpb=%.4f mrr=%.4f "
                      "ctx=%.4f sec=%.1f" % (
                          s, r["loss"], r["acc"], r["top5"], r["bpb"],
                          r["mrr"], r["ctx"] if r["ctx"] is not None else float("nan"),
                          r["sec"]))
        if "delta" in e:
            d = e["delta"]
            print("  DELTA ppmi-ctrl: " + " ".join(
                "s%s=%+.5f" % (s, v) for s, v in d["per_seed"].items()) +
                " mean=%+.5f sd=%.5f t=%.2f better=%d/%d" % (
                    d["mean"], d["std"], d["t"], d["better"], d["n"]))
        print()


if __name__ == "__main__":
    main()
