#!/usr/bin/env python3
"""Сводка D17 (113): per-seed/mean±std метрик против 28_4l и 69_multi_token_prediction."""
import json
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = r"C:\Users\User\source\repos\LLM\results\tessera_progress"
BASE = "28_budget_4l_wide_hd64"
PARENT69 = "69_multi_token_prediction"
SEEDS = [1234, 1235]


def load_seed(exp, seed):
    path = os.path.join(ROOT, exp, f"seed_{seed}",
                        f"{exp}_s{seed}.llmw.metrics.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize(exp, seeds=SEEDS):
    rows = []
    for seed in seeds:
        m = load_seed(exp, seed)
        dyn = m.get("dynamics", {})
        q = m.get("quality", {})
        loss = m.get("loss", {})
        rt = m.get("runtime", {})
        mtp = m.get("mtp", {})
        rows.append({
            "seed": seed,
            "val_loss": loss.get("validation_final"),
            "ppl": loss.get("validation_final_perplexity"),
            "acc": q.get("final_validation_accuracy"),
            "top5": q.get("validation_top5_accuracy"),
            "bpb": q.get("validation_bits_per_byte"),
            "ctx_gain": dyn.get("validation_context_gain"),
            "grad_norm": dyn.get("grad_norm_mean"),
            "grad_norm_max": dyn.get("grad_norm_max"),
            "update_ratio": dyn.get("update_ratio_mean"),
            "clip_events": dyn.get("grad_clip_events"),
            "seconds": rt.get("seconds"),
            "params": m.get("params", {}).get("total"),
            "mtp": mtp,
        })
    def mean_std(key):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            return None, None
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals) if len(vals) > 1 else 0.0
        return mean, math.sqrt(var)
    out = {"experiment": exp, "seeds": rows}
    for key in ("val_loss", "ppl", "acc", "top5", "bpb", "ctx_gain",
                "grad_norm", "update_ratio", "seconds", "params"):
        mean, std = mean_std(key)
        out[f"mean_{key}"] = mean
        out[f"std_{key}"] = std
    return out


def main():
    exps = sys.argv[1:]
    if not exps:
        print("usage: analyze.py EXP [EXP ...]")
        sys.exit(1)
    base = summarize(BASE)
    p69 = summarize(PARENT69)
    base_mean = base["mean_val_loss"]
    p69_mean = p69["mean_val_loss"]
    result = {"base_28_4l": base, "parent_69": p69, "experiments": {}}
    for exp in exps:
        s = summarize(exp)
        s["delta_vs_28_4l"] = s["mean_val_loss"] - base_mean
        s["delta_vs_69"] = s["mean_val_loss"] - p69_mean
        result["experiments"][exp] = s
        print(f"== {exp} ==")
        for r in s["seeds"]:
            print(f"  seed {r['seed']}: val={r['val_loss']:.5f} ppl={r['ppl']:.2f} "
                  f"acc={100*r['acc']:.2f}% top5={100*r['top5']:.2f}% bpb={r['bpb']:.4f} "
                  f"ctx={r['ctx_gain']:.4f} grad={r['grad_norm']:.3f} "
                  f"upd={r['update_ratio']:.6f} clip={r['clip_events']} "
                  f"sec={r['seconds']:.1f} params={r['params']}")
        print(f"  mean±std: {s['mean_val_loss']:.5f} ± {s['std_val_loss']:.5f} "
              f"(Δ28={s['delta_vs_28_4l']:+.5f}, Δ69={s['delta_vs_69']:+.5f}) "
              f"acc={100*s['mean_acc']:.2f}% top5={100*s['mean_top5']:.2f}% "
              f"bpb={s['mean_bpb']:.4f} ctx={s['mean_ctx_gain']:.4f} "
              f"sec={s['mean_seconds']:.1f}")
        mtp0 = s["seeds"][0]["mtp"]
        print(f"  mtp: {mtp0}")
    out_path = os.path.join(ROOT, "113_d17_mtp", "summary_all.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
