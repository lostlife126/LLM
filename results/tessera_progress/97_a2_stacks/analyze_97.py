# -*- coding: utf-8 -*-
"""Summarize 97_a2: 58/63 5-seed + fullval, and 70+58 / 70+63 stacks."""
import json
import math
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
TP = os.path.join(ROOT, "results", "tessera_progress")
HERE = os.path.dirname(os.path.abspath(__file__))

ALL_SEEDS = [1234, 1235, 1236, 1237, 1238]
EXPS = [
    ("28_4l", "28_budget_4l_wide_hd64", ALL_SEEDS),
    ("rms2", "94_a1_rms2", ALL_SEEDS),
    ("70_ppmi", "70_spectral_ppmi_init", ALL_SEEDS),
    ("58_old2", "58_natural_gradient", [1234, 1235]),
    ("63_old2", "63_hamiltonian_residual", [1234, 1235]),
    ("58_5s", "97_a2_58_ng", ALL_SEEDS),
    ("63_5s", "97_a2_63_ham", ALL_SEEDS),
    ("70_58", "97_a2_70_58", ALL_SEEDS),
    ("70_63", "97_a2_70_63", ALL_SEEDS),
]


def load(exp, seed):
    p = os.path.join(TP, exp, "seed_%d" % seed,
                     "%s_s%d.llmw.metrics.json" % (exp, seed))
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_fullval(exp):
    out = {}
    for seed in ALL_SEEDS:
        p = os.path.join(TP, exp, "fullval", "seed_%d.json" % seed)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out[seed] = json.load(f)
    return out


def ctx_gain(m):
    v = m["validation_history"][-1]
    q = v["loss_by_quarter"]
    return q[0] - q[3]


def row(exp, seed):
    m = load(exp, seed)
    q = m["quality"]
    d = m["dynamics"]
    r = m["runtime"]
    ng = m.get("natural_gradient") or {}
    ei = m.get("emb_init") or {}
    return {
        "loss": m["loss"]["validation_final"],
        "ppl": m["loss"]["validation_final_perplexity"],
        "acc": q["final_validation_accuracy"],
        "top5": q["validation_top5_accuracy"],
        "top10": q["validation_top10_accuracy"],
        "bpb": q["validation_bits_per_byte"],
        "mrr": q["validation_mrr"],
        "ece": q["validation_ece"],
        "ctx": ctx_gain(m),
        "grad": d["grad_norm_mean"],
        "clip": d["grad_clipped_fraction"],
        "upd": d["update_ratio_mean"],
        "sec": r["seconds"],
        "params": m["params"]["total"],
        "ng_enabled": ng.get("enabled", False),
        "ng_steps": ng.get("steps", 0),
        "ng_matrices": ng.get("preconditioned_matrices", 0),
        "ng_fallback": ng.get("fallback_events", 0),
        "ng_sec": ng.get("seconds", 0.0),
        "emb_rms": ei.get("rms", 0.0),
        "ema": bool(m.get("ema")),
    }


def ms(xs):
    if not xs:
        return (float("nan"), float("nan"))
    return (sum(xs) / len(xs),
            statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    data = {}
    for name, exp, seeds in EXPS:
        rows = {}
        for s in seeds:
            try:
                rows[s] = row(exp, s)
            except FileNotFoundError:
                pass
        data[name] = {"exp": exp, "rows": rows,
                      "fullval": load_fullval(exp)}

    base5 = [data["28_4l"]["rows"][s]["loss"] for s in ALL_SEEDS
             if s in data["28_4l"]["rows"]]
    rms5 = [data["rms2"]["rows"][s]["loss"] for s in ALL_SEEDS
            if s in data["rms2"]["rows"]]
    base2 = [data["28_4l"]["rows"][s]["loss"] for s in [1234, 1235]]
    rms2v = [data["rms2"]["rows"][s]["loss"] for s in [1234, 1235]]
    m28_5 = ms(base5)
    mrms_5 = ms(rms5)
    m28_2 = ms(base2)
    mrms_2 = ms(rms2v)

    print("28_4l 5s: mean %.5f+-%.5f | 2s mean %.5f+-%.5f" % (
        m28_5[0], m28_5[1], m28_2[0], m28_2[1]))
    print("rms2  5s: mean %.5f+-%.5f | 2s mean %.5f+-%.5f" % (
        mrms_5[0], mrms_5[1], mrms_2[0], mrms_2[1]))
    print()

    summary = {}
    for name, exp, seeds in EXPS:
        rows = data[name]["rows"]
        if not rows:
            print("%-8s MISSING" % name)
            continue
        ss = sorted(rows)
        vals = [rows[s]["loss"] for s in ss]
        mm = ms(vals)
        d28 = mm[0] - m28_5[0]
        drms = mm[0] - mrms_5[0]
        print("%-8s (%s) seeds=%s | mean %.5f+-%.5f | d28 %+.5f | drms %+.5f" % (
            name, exp, ",".join(str(s) for s in ss), mm[0], mm[1], d28, drms))
        for s in ss:
            r = rows[s]
            print("   s%d loss %.5f ppl %.2f acc %.2f%% top5 %.2f%% bpb %.4f "
                  "mrr %.4f ece %.4f ctx %.4f grad %.3f clip %.3f upd %.6f "
                  "sec %.1f ng(s=%d f=%d %.1fs) emb %.4f" % (
                      s, r["loss"], r["ppl"], 100 * r["acc"], 100 * r["top5"],
                      r["bpb"], r["mrr"], r["ece"], r["ctx"], r["grad"],
                      r["clip"], r["upd"], r["sec"], r["ng_steps"],
                      r["ng_fallback"], r["ng_sec"], r["emb_rms"]))
        fv = data[name]["fullval"]
        if fv:
            fss = sorted(fv)
            fl = [fv[s]["loss"] for s in fss]
            fm = ms(fl)
            print("   fullval seeds=%s mean %.5f+-%.5f" % (
                ",".join(str(s) for s in fss), fm[0], fm[1]))
            for s in fss:
                v = fv[s]
                print("      s%d fv %.5f acc %.2f%% top5 %.2f%% bpb %.4f "
                      "mrr %.4f ece %.4f ctx %.4f sec %.1f" % (
                          s, v["loss"], 100 * v["accuracy"],
                          100 * v["top5_accuracy"], v["bits_per_byte"],
                          v["mrr"], v["ece"], v["context_gain"],
                          v["seconds"]))
        summary[name] = {
            "experiment": exp,
            "seeds": {str(s): rows[s] for s in ss},
            "mean": mm[0], "std": mm[1],
            "delta_28_5s": d28, "delta_rms2_5s": drms,
            "fullval": {
                "seeds": {str(s): fv[s] for s in sorted(fv)},
                "mean": ms([fv[s]["loss"] for s in sorted(fv)])[0]
                if fv else None,
                "std": ms([fv[s]["loss"] for s in sorted(fv)])[1]
                if fv else None,
            },
        }
    with open(os.path.join(HERE, "summary_97.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
