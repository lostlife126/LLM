# -*- coding: utf-8 -*-
"""Summarize 98_a3 champion sweep: lr sweep for rms2, EMA+rms2, 3-layer budget."""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
TP = os.path.join(ROOT, "results", "tessera_progress")
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS2 = [1234, 1235]
SEEDS5 = [1234, 1235, 1236, 1237, 1238]


def load(exp, seed):
    p = os.path.join(TP, exp, "seed_%d" % seed,
                     "%s_s%d.llmw.metrics.json" % (exp, seed))
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_fullval(exp, seed):
    p = os.path.join(TP, exp, "fullval", "seed_%d.json" % seed)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def row(exp, seed):
    m = load(exp, seed)
    q = m["quality"]
    d = m["dynamics"]
    r = m["runtime"]
    return {
        "loss": m["loss"]["validation_final"],
        "best": m["loss"]["validation_best"],
        "ppl": m["loss"]["validation_final_perplexity"],
        "acc": q["final_validation_accuracy"],
        "top5": q["validation_top5_accuracy"],
        "bpb": q["validation_bits_per_byte"],
        "ctx": d.get("validation_context_gain", 0.0),
        "grad": d["grad_norm_mean"],
        "upd": d["update_ratio_mean"],
        "sec": r["seconds"],
        "params": m["params"]["total"],
        "layers": m["config"]["n_layers"],
        "ffn": m["config"]["ffn_hidden"],
        "lr": m.get("training", {}).get("max_learning_rate"),
        "emb_rms": (m.get("emb_init") or {}).get("rms"),
        "ema": m.get("ema"),
    }


def ms(xs):
    return (sum(xs) / len(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)


def summarize(exp, seeds):
    rows = {}
    for s in seeds:
        try:
            rows[s] = row(exp, s)
        except FileNotFoundError:
            pass
    if not rows:
        return None
    used = sorted(rows)
    mx = ms([rows[s]["loss"] for s in used])
    fv = {}
    for s in used:
        f = load_fullval(exp, s)
        if f:
            fv[s] = f["loss"]
    fms = ms([fv[s] for s in sorted(fv)]) if fv else (None, None)
    return {
        "seeds": {str(s): rows[s] for s in used},
        "seed_ids": used,
        "mean": mx[0], "std": mx[1],
        "fullval_mean": fms[0], "fullval_std": fms[1],
        "fullval_seeds": {str(s): fv[s] for s in sorted(fv)},
    }


def fmt(x):
    return "%.5f" % x


def main():
    refs = {
        "28_4l": ("28_budget_4l_wide_hd64", SEEDS5),
        "rms2": ("94_a1_rms2", SEEDS5),
        "70": ("70_spectral_ppmi_init", SEEDS5),
        "87_ema": ("87_combined_70_67", SEEDS5),
    }
    ref_data = {}
    print("=== REFERENCE (5 seeds) ===")
    for name, (exp, seeds) in refs.items():
        s = summarize(exp, seeds)
        ref_data[name] = s
        if not s:
            print("%-8s MISSING" % name)
            continue
        r2 = summarize(exp, SEEDS2)
        print("%-8s 5s mean %s+-%s fullval %s+-%s | 2s %s+-%s (1234=%s 1235=%s)" % (
            name, fmt(s["mean"]), fmt(s["std"]),
            fmt(s["fullval_mean"]) if s["fullval_mean"] else "-",
            fmt(s["fullval_std"]) if s["fullval_std"] else "-",
            fmt(r2["mean"]), fmt(r2["std"]),
            fmt(r2["seeds"]["1234"]["loss"]),
            fmt(r2["seeds"]["1235"]["loss"])))
    print()

    exps = [
        ("lr5e-4", "98_a3_rms2_lr5e-4"),
        ("lr6e-4", "98_a3_rms2_lr6e-4"),
        ("lr7e-4(rms2)", "94_a1_rms2"),
        ("lr8e-4", "98_a3_rms2_lr8e-4"),
        ("lr1e-3", "98_a3_rms2_lr1e-3"),
        ("ema_rms2", "98_a3_ema_rms2"),
        ("3l_base", "98_a3_3l_base"),
        ("3l_rms2", "98_a3_3l_rms2"),
    ]
    out = {"references": ref_data, "candidates": {}}
    rms2_2 = summarize("94_a1_rms2", SEEDS2)
    base28_2 = summarize("28_budget_4l_wide_hd64", SEEDS2)
    print("=== CANDIDATES ===")
    for name, exp in exps:
        s = summarize(exp, SEEDS2)
        if not s:
            print("%-13s MISSING/not finished" % name)
            continue
        d_rms2 = s["mean"] - rms2_2["mean"]
        d_28 = s["mean"] - base28_2["mean"]
        r0 = s["seeds"][str(s["seed_ids"][0])]
        print("%-13s seeds %s | mean %s+-%s | d_rms2 %+.5f d_28 %+.5f | "
              "lr %s params %d layers %d ffn %d" % (
                  name, ",".join("%d=%s" % (i, fmt(s["seeds"][str(i)]["loss"]))
                                 for i in s["seed_ids"]),
                  fmt(s["mean"]), fmt(s["std"]), d_rms2, d_28,
                  r0["lr"], r0["params"], r0["layers"], r0["ffn"]))
        for i in s["seed_ids"]:
            r = s["seeds"][str(i)]
            print("   s%d loss %s acc %.2f%% top5 %.2f%% bpb %.4f sec %.1f "
                  "emb_rms %s ema %s" % (
                      i, fmt(r["loss"]), 100 * r["acc"], 100 * r["top5"],
                      r["bpb"], r["sec"], r["emb_rms"],
                      "on" if r["ema"] else "off"))
        out["candidates"][name] = {
            "experiment": exp,
            "mean": s["mean"], "std": s["std"],
            "delta_rms2": d_rms2, "delta_28": d_28,
            "seeds": {str(i): {k: s["seeds"][str(i)][k] for k in
                               ("loss", "best", "ppl", "acc", "top5", "bpb",
                                "ctx", "grad", "upd", "sec", "params",
                                "layers", "ffn", "lr", "emb_rms")}
                      for i in s["seed_ids"]},
        }
    # Optional 5-seed extensions if present
    for name, exp in [("lr1e-3", "98_a3_rms2_lr1e-3"),
                      ("ema_rms2", "98_a3_ema_rms2"),
                      ("3l_base", "98_a3_3l_base"),
                      ("3l_rms2", "98_a3_3l_rms2")]:
        s5 = summarize(exp, SEEDS5)
        if s5 and len(s5["seed_ids"]) > 2:
            print("EXT %-10s 5s mean %s+-%s fullval %s+-%s (seeds %s)" % (
                name, fmt(s5["mean"]), fmt(s5["std"]),
                fmt(s5["fullval_mean"]) if s5["fullval_mean"] else "-",
                fmt(s5["fullval_std"]) if s5["fullval_std"] else "-",
                s5["seed_ids"]))
            out["candidates"][name + "_5seed"] = {
                "experiment": exp, "mean": s5["mean"], "std": s5["std"],
                "fullval_mean": s5["fullval_mean"],
                "fullval_std": s5["fullval_std"],
                "seeds": s5["seeds"],
            }
    with open(os.path.join(HERE, "summary_98.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
