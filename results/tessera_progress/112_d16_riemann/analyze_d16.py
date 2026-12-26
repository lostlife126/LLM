#!/usr/bin/env python3
"""D16: сводка screening-результатов 112_d16_* против 28_4l и 79."""
import glob
import json
import os
import statistics
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCREEN_SEEDS = [1234, 1235]
BASE = "28_budget_4l_wide_hd64"
OLD = "79_riemannian_head"

VARIANTS = [
    ("112_d16_norm_dt", "norm_dt (dt_mode=2)"),
    ("112_d16_scale01", "scale=0.1"),
    ("112_d16_small_g", "small_g (bg_init=-4, g_max=0.25)"),
    ("112_d16_center_dt", "center_dt (dt_mode=1)"),
]


def find_metrics(exp, seed):
    path = os.path.join(ROOT, exp, "seed_%d" % seed, "*.metrics.json")
    hits = sorted(glob.glob(path))
    return hits[0] if hits else None


def load_one(exp, seed):
    path = find_metrics(exp, seed)
    if not path:
        return None
    with open(path, encoding="utf-8") as handle:
        m = json.load(handle)
    loss = m.get("loss", {})
    quality = m.get("quality", {})
    dyn = m.get("dynamics", {})
    run = m.get("runtime", {})
    riem = m.get("riemann", {})
    train = m.get("training", {})
    val_hist = m.get("validation_history", [])
    return {
        "seed": seed,
        "val_loss": loss.get("validation_final"),
        "perplexity": loss.get("validation_final_perplexity"),
        "acc": quality.get("final_validation_accuracy"),
        "top5": quality.get("validation_top5_accuracy"),
        "bpb": quality.get("validation_bits_per_byte"),
        "mrr": quality.get("validation_mrr"),
        "ctx_gain": dyn.get("validation_context_gain"),
        "tail_loss": quality.get("validation_loss_tail_tokens"),
        "log_z": quality.get("final_validation_log_z"),
        "best_val": loss.get("validation_best"),
        "best_step": loss.get("validation_best_step"),
        "train_final": loss.get("train_final"),
        "grad_clip_frac": dyn.get("grad_clipped_fraction"),
        "grad_norm_mean": dyn.get("grad_norm_mean"),
        "seconds": run.get("seconds"),
        "params": m.get("params", {}).get("total"),
        "riemann_g_mean": riem.get("g_mean"),
        "riemann_g_std": riem.get("g_std"),
        "delta_abs_mean": riem.get("delta_logits_abs_mean"),
        "delta_changed": riem.get("delta_logits_changed_fraction"),
        "head_time_share": riem.get("head_time_share"),
        "scale": riem.get("scale", train.get("riemann_scale")),
        "dt_mode": riem.get("dt_mode", m.get("config", {}).get("riemann_dt_mode")),
        "bg_init": riem.get("bg_init", m.get("config", {}).get("riemann_bg_init")),
        "g_max": riem.get("g_max", m.get("config", {}).get("riemann_g_max")),
        "metrics_path": path,
        "validation_history": val_hist,
    }


def summarize(exp, seeds):
    rows = [r for r in (load_one(exp, s) for s in seeds) if r is not None]
    if not rows:
        return None
    out = {"experiment": exp, "seeds": [r["seed"] for r in rows], "runs": rows}
    keys = ["val_loss", "perplexity", "acc", "top5", "bpb", "mrr",
            "ctx_gain", "tail_loss", "best_step", "grad_norm_mean",
            "seconds", "riemann_g_mean", "delta_abs_mean"]
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r[k], (int, float))]
        if vals:
            mean = statistics.mean(vals)
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            out[k + "_mean"] = mean
            out[k + "_std"] = std
    return out


def main():
    summary = {}
    base = summarize(BASE, SCREEN_SEEDS)
    old = summarize(OLD, SCREEN_SEEDS)
    summary["base_28_4l"] = base
    summary["old_79"] = old
    base_mean = base["val_loss_mean"] if base else None
    old_mean = old["val_loss_mean"] if old else None
    for exp, label in VARIANTS:
        s = summarize(exp, SCREEN_SEEDS)
        if not s:
            continue
        s["label"] = label
        if base_mean is not None:
            s["delta_vs_28_4l"] = s["val_loss_mean"] - base_mean
        if old_mean is not None:
            s["delta_vs_79"] = s["val_loss_mean"] - old_mean
        summary[exp] = s
        with open(os.path.join(os.path.dirname(__file__), "summary_%s.json" % exp),
                  "w", encoding="utf-8") as handle:
            json.dump(s, handle, ensure_ascii=False, indent=2)
    out_path = os.path.join(os.path.dirname(__file__), "summary_screening.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    # Печать компактной таблицы.
    print("%-42s %10s %10s %10s %8s %8s %9s %8s" %
          ("experiment", "val_mean", "val_std", "d28", "acc%", "top5%", "bpb", "g_mean"))
    for key in ["base_28_4l", "old_79"] + [v[0] for v in VARIANTS]:
        s = summary.get(key)
        if not s:
            continue
        print("%-42s %10.5f %10.5f %10s %8.2f %8.2f %9.5f %8.4f" % (
            key, s["val_loss_mean"], s["val_loss_std"],
            ("%+.5f" % s["delta_vs_28_4l"]) if "delta_vs_28_4l" in s else "-",
            100.0 * s["acc_mean"], 100.0 * s["top5_mean"],
            s["bpb_mean"], s.get("riemann_g_mean_mean", 0.0)))
        for r in s["runs"]:
            print("   seed %d: val=%.5f ppl=%.3f acc=%.2f%% top5=%.2f%% bpb=%.4f ctx=%.4f g=%.4f d=%.4f sec=%.1f" % (
                r["seed"], r["val_loss"], r["perplexity"], 100.0 * r["acc"],
                100.0 * r["top5"], r["bpb"], r["ctx_gain"] or 0.0,
                r["riemann_g_mean"] or 0.0, r["delta_abs_mean"] or 0.0,
                r["seconds"] or 0.0))
    print("saved", out_path)


if __name__ == "__main__":
    sys.exit(main())
