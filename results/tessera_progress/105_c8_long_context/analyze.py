"""C8 long-context analysis: collects metrics from 105_c8_* experiments."""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PROGRESS = os.path.dirname(ROOT)


def load_metrics(exp, seed):
    path = os.path.join(PROGRESS, exp, f"seed_{seed}", f"{exp}_s{seed}.llmw.metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def seed_stats(m):
    vh = m.get("validation_history") or []
    last = vh[-1] if vh else {}
    q = m.get("quality", {})
    quarters = last.get("loss_by_quarter") or q.get("validation_loss_by_quarter") or []
    ctx_gain = (quarters[0] - quarters[-1]) if len(quarters) == 4 else None
    best = min((e.get("loss", 1e9) for e in vh), default=None)
    tr = m.get("training", {})
    rt = m.get("runtime", {})
    cfg = m.get("config", {})
    params = m.get("params", {})
    total_params = params.get("total") if isinstance(params, dict) else None
    if total_params is None:
        total_params = cfg.get("parameter_count")
    return {
        "model": m.get("model", ""),
        "preset": m.get("preset", ""),
        "seq_len": tr.get("seq_len"),
        "steps": tr.get("steps"),
        "warmup_steps": tr.get("warmup_steps"),
        "eval_batches": tr.get("eval_batches"),
        "grad_clip": tr.get("grad_clip"),
        "lr": tr.get("max_learning_rate"),
        "weight_decay": tr.get("weight_decay"),
        "val_tokens_evaluated": tr.get("validation_tokens_evaluated"),
        "val_batches": last.get("batches"),
        "val_loss": last.get("loss"),
        "best_val_loss": best,
        "val_acc": last.get("accuracy", q.get("final_validation_accuracy")),
        "val_top5": last.get("top5_accuracy", q.get("validation_top5_accuracy")),
        "val_mrr": last.get("mrr", q.get("validation_mrr")),
        "bpb": last.get("bits_per_byte", q.get("validation_bits_per_byte")),
        "ctx_gain": ctx_gain,
        "loss_by_quarter": quarters,
        "sec": rt.get("seconds"),
        "step_p50": rt.get("step_time_p50"),
        "tok_s": rt.get("tokens_per_second"),
        "peak_rss_mb": (rt.get("peak_rss_bytes") or 0) / (1024.0 * 1024.0),
        "params": total_params,
        "threads": m.get("run_info", {}).get("threads"),
        "git_commit": m.get("run_info", {}).get("git_commit"),
        "val_history_steps": [e.get("step") for e in vh],
    }


def mean_std(xs):
    xs = [x for x in xs if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    if not xs:
        return None, None
    mu = sum(xs) / len(xs)
    if len(xs) < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
    return mu, math.sqrt(var)


def main():
    exps = sorted(d for d in os.listdir(PROGRESS)
                  if d.startswith("105_c8_") and os.path.isdir(os.path.join(PROGRESS, d)))
    out = {"experiments": {}}
    for exp in exps:
        edir = os.path.join(PROGRESS, exp)
        seeds = sorted(int(s.split("_")[1]) for s in os.listdir(edir)
                       if s.startswith("seed_") and s.split("_")[1].isdigit())
        per_seed = {}
        for sd in seeds:
            m = load_metrics(exp, sd)
            if m is not None:
                per_seed[str(sd)] = seed_stats(m)
        if not per_seed:
            continue
        agg = {}
        for key in ("val_loss", "best_val_loss", "val_acc", "val_top5", "val_mrr",
                    "bpb", "ctx_gain", "sec", "step_p50", "tok_s", "peak_rss_mb"):
            vals = [v.get(key) for v in per_seed.values()]
            mu, std = mean_std(vals)
            agg[key] = {"mean": mu, "std": std, "n": sum(1 for x in vals if x is not None)}
        meta_path = os.path.join(edir, "experiment.json")
        meta = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8-sig") as f:
                    meta = json.load(f)
            except Exception as e:
                meta = {"parse_error": str(e)}
        out["experiments"][exp] = {"meta": meta, "seeds": per_seed, "aggregate": agg}

    # attach deltas to control with same seq_len (105_c8_ctrl_s<seq>)
    for exp, rec in out["experiments"].items():
        seeds = rec["seeds"]
        any_seed = next(iter(seeds.values())) if seeds else {}
        seq = any_seed.get("seq_len")
        ctrl_name = f"105_c8_ctrl_s{seq}"
        if exp == ctrl_name or ctrl_name not in out["experiments"]:
            continue
        ctrl = out["experiments"][ctrl_name]["seeds"]
        rec["delta"] = {}
        for metric in ("val_loss", "bpb", "ctx_gain", "val_acc", "val_top5", "val_mrr"):
            rec["delta"][metric] = {
                "mean": (rec["aggregate"][metric]["mean"] - out["experiments"][ctrl_name]["aggregate"][metric]["mean"])
                if rec["aggregate"][metric]["mean"] is not None and out["experiments"][ctrl_name]["aggregate"][metric]["mean"] is not None else None,
                "per_seed": {
                    sd: (seeds[sd].get(metric) - ctrl[sd].get(metric))
                    if sd in ctrl and seeds[sd].get(metric) is not None and ctrl[sd].get(metric) is not None else None
                    for sd in seeds
                },
            }

    summary_path = os.path.join(ROOT, "summary_analysis.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # print concise table
    print(f"{'experiment':28s} {'seq':>5s} {'n':>2s} {'val_loss mean+-std':>22s} {'d_ctrl':>8s} "
          f"{'bpb':>7s} {'ctx_gain':>8s} {'acc%':>6s} {'top5%':>6s} {'sec':>7s} {'rssMB':>7s}")
    for exp, rec in out["experiments"].items():
        a = rec["aggregate"]
        sd = next(iter(rec["seeds"].values())) if rec["seeds"] else {}
        vl = a["val_loss"]
        vl_s = f"{vl['mean']:.5f}+-{vl['std']:.5f}" if vl["mean"] is not None else "n/a"
        d = rec.get("delta", {}).get("val_loss", {}).get("mean")
        d_s = f"{d:+.5f}" if d is not None else "-"
        def fmt(k, scale=1.0, w=7):
            v = a[k]["mean"]
            return (f"{v*scale:{w}.4f}" if v is not None else "n/a").strip()
        print(f"{exp:28s} {str(sd.get('seq_len')):>5s} {vl['n']:2d} {vl_s:>22s} {d_s:>8s} "
              f"{fmt('bpb'):>7s} {fmt('ctx_gain'):>8s} {fmt('val_acc', 100, 6):>6s} "
              f"{fmt('val_top5', 100, 6):>6s} {fmt('sec', 1, 7):>7s} {fmt('peak_rss_mb'):>7s}")
    print("saved", summary_path)


if __name__ == "__main__":
    main()
