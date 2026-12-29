#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сводка результатов 122_jepa_v3 по metrics.json экспериментов."""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PROGRESS = os.path.dirname(ROOT)
REPO = os.path.dirname(os.path.dirname(PROGRESS))

# Reference gemma4 (ref-протокол, сиды 1234/1235) из отчётов 120/121.
REF = {1234: 4.02768, 1235: 4.03170}
REF2_MEAN = 4.02969
REF5_MEAN = 4.03292
REF5_STD = 0.02311
REF5_FULLVAL = 4.08327

EXPERIMENTS = [
    ("122_jepa3_g4_span8_l005", "span8 l=0.05"),
    ("122_jepa3_g4_span8_l002", "span8 l=0.02"),
    ("122_jepa3_g4_span8_l005_ramp", "span8 l=0.05 ramp500"),
    ("122_jepa3_g4_span8_l01_early", "span8 l=0.05 stop1000"),
    ("122_jepa3_g4_next_l005", "next l=0.05"),
    ("122_jepa3_g4_view_self_l01", "view self l=0.1"),
    ("122_jepa3_g4_view_self_l005", "view self l=0.05"),
    ("122_jepa3_g4_view_self_l002", "view self l=0.02"),
    ("122_jepa3_g4_view_ema_l01", "view ema l=0.1"),
    ("122_jepa3_g4_infonce_next_l005", "infonce next l=0.05"),
    ("122_jepa3_g4_infonce_span8_l005", "infonce span8 l=0.05"),
]


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def collect(exp):
    exp_dir = os.path.join(PROGRESS, exp)
    seeds = []
    for name in sorted(os.listdir(exp_dir)) if os.path.isdir(exp_dir) else []:
        if not name.startswith("seed_"):
            continue
        seed = int(name.split("_")[1])
        ck = os.path.join(exp_dir, name, "{0}_s{1}.llmw.metrics.json".format(exp, seed))
        if not os.path.exists(ck):
            continue
        with open(ck, "r", encoding="utf-8") as f:
            m = json.load(f)
        val = m.get("quality", {}).get("validation_loss")
        if val is None:
            vh = m.get("validation_history") or []
            val = vh[-1]["loss"] if vh else None
        j = m.get("jepa", {})
        rt = m.get("runtime", {})
        seeds.append({
            "seed": seed,
            "val": val,
            "seconds": rt.get("seconds"),
            "jepa_steps": j.get("steps"),
            "lambda": j.get("lambda"),
            "lambda_eff_mean": j.get("lambda_eff_mean"),
            "lambda_ramp": j.get("lambda_ramp"),
            "stop": j.get("stop"),
            "target": j.get("target"),
            "view": j.get("view"),
            "view_target": j.get("view_target"),
            "k": j.get("k"),
            "lr_mult": j.get("lr_mult"),
            "loss_kind": j.get("loss_kind"),
            "loss_mean": j.get("loss_mean"),
            "inv_mean": j.get("invariance_mean"),
            "var_mean": j.get("variance_mean"),
            "cov_mean": j.get("covariance_mean"),
            "p_norm_mean": j.get("p_norm_mean"),
            "z_norm_mean": j.get("z_norm_mean"),
            "pgrad_mean": j.get("predictor_grad_norm_mean"),
            "p_norm_final": j.get("p_norm_final"),
            "z_norm_final": j.get("z_norm_final"),
        })
    return seeds


def main():
    out = {"reference": {"seed_1234": REF[1234], "seed_1235": REF[1235],
                         "ref2_mean": REF2_MEAN, "ref5_mean": REF5_MEAN,
                         "ref5_std": REF5_STD, "ref5_fullval": REF5_FULLVAL},
           "experiments": {}}
    lines = []
    for exp, label in EXPERIMENTS:
        seeds = collect(exp)
        if not seeds:
            continue
        vals = [s["val"] for s in seeds]
        deltas = []
        for s in seeds:
            if s["seed"] in REF:
                s["delta_ref"] = s["val"] - REF[s["seed"]]
                deltas.append(s["delta_ref"])
            else:
                s["delta_ref"] = None
        fullval = []
        fv_dir = os.path.join(ROOT, "fullval_{0}".format(exp))
        if os.path.isdir(fv_dir):
            for fn in sorted(os.listdir(fv_dir)):
                if fn.startswith("seed_") and fn.endswith(".json"):
                    with open(os.path.join(fv_dir, fn), "r", encoding="utf-8") as f:
                        fj = json.load(f)
                    fullval.append({"seed": int(fn[5:-5]), "loss": fj["loss"]})
        fv_mean = mean([x["loss"] for x in fullval]) if fullval else None
        rec = {
            "label": label,
            "seeds": seeds,
            "mean": mean(vals),
            "std": std(vals),
            "delta_ref2_mean": mean(vals) - REF2_MEAN,
            "delta_ref5_mean": mean(vals) - REF5_MEAN,
            "delta_ref_seeds_mean": mean(deltas) if deltas else None,
            "fullval": fullval,
            "fullval_mean": fv_mean,
            "fullval_delta_ref5": (fv_mean - REF5_FULLVAL) if fv_mean is not None else None,
        }
        out["experiments"][exp] = rec
        lines.append("{0:36s} n={1} val={2:.5f} +- {3:.5f}  dRef2={4:+.5f}  dRef5={5:+.5f}  dRefPerSeed={6}{7}".format(
            exp, len(seeds), rec["mean"], rec["std"], rec["delta_ref2_mean"],
            rec["delta_ref5_mean"],
            ("{:+.5f}".format(rec["delta_ref_seeds_mean"]))
            if rec["delta_ref_seeds_mean"] is not None else "n/a",
            ("  fullval={0:.5f} dRef5_fv={1:+.5f}".format(fv_mean, rec["fullval_delta_ref5"]))
            if fv_mean is not None else ""))
        for s in seeds:
            lines.append("    seed {0}: val={1:.5f} dRef={2} sec={3} jepa_steps={4} "
                         "lambda={5} lambda_eff={6} loss={7} inv={8} pn={9} zn={10} pgrad={11}".format(
                             s["seed"], s["val"],
                             ("{:+.5f}".format(s["delta_ref"])) if s["delta_ref"] is not None else "n/a",
                             s["seconds"], s["jepa_steps"], s["lambda"], s["lambda_eff_mean"],
                             s["loss_mean"], s["inv_mean"], s["p_norm_mean"],
                             s["z_norm_mean"], s["pgrad_mean"]))
    with open(os.path.join(ROOT, "summary_all.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(ROOT, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
