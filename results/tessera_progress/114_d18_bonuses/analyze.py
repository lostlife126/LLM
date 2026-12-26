import json
import math
import statistics
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"C:\Users\User\source\repos\LLM\results\tessera_progress")


def metrics_path(exp, seed):
    return ROOT / exp / f"seed_{seed}" / f"{exp}_s{seed}.llmw.metrics.json"


def load_row(exp, seed):
    p = metrics_path(exp, seed)
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    loss = j["loss"]
    q = j["quality"]
    r = j["runtime"]
    d = j["dynamics"]
    val = float(loss["validation_final"])
    # context gain: loss at first position vs last position from validation_history
    ctx_gain = d.get("validation_context_gain")
    if ctx_gain is not None:
        ctx_gain = float(ctx_gain)
    return {
        "seed": seed,
        "val_loss": val,
        "ppl": math.exp(val),
        "acc": float(q["final_validation_accuracy"]),
        "top5": float(q["validation_top5_accuracy"]),
        "mrr": float(q["validation_mrr"]),
        "bpb": float(q["validation_bits_per_byte"]),
        "train_final": float(loss["train_final"]),
        "ctx_gain": ctx_gain,
        "grad_norm_mean": float(d["grad_norm_mean"]),
        "update_ratio_mean": float(d["update_ratio_mean"]),
        "sec": float(r["seconds"]),
        "params": j.get("params", {}).get("total"),
        "validation_best_step": loss.get("validation_best_step"),
        "grad_norm_max": float(d["grad_norm_max"]),
        "batch_loss_std": float(q["validation_batch_loss_std"]),
    }


def summarize(rows):
    vals = [r["val_loss"] for r in rows]
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    out = {"n": len(rows), "mean": mean, "std": std}
    for key in ["val_loss", "ppl", "acc", "top5", "mrr", "bpb", "train_final",
                "ctx_gain", "grad_norm_mean", "update_ratio_mean", "sec",
                "grad_norm_max", "batch_loss_std"]:
        xs = [r[key] for r in rows if r[key] is not None]
        if xs:
            out[key] = statistics.mean(xs)
    return out


def main():
    variants = [
        ("28_4l", "28_budget_4l_wide_hd64", [1234, 1235]),
        ("73_gfirst", "73_attention_window_realloc", [1234, 1235]),
        ("114_window32", "114_d18_window32", [1234, 1235]),
        ("114_sghmc", "114_d18_sghmc", [1234, 1235]),
        ("114_armijo", "114_d18_armijo", [1234, 1235]),
        ("114_stiefel", "114_d18_stiefel", [1234, 1235]),
    ]
    result = {}
    for name, exp, seeds in variants:
        rows = [r for r in (load_row(exp, s) for s in seeds) if r is not None]
        if not rows:
            continue
        result[name] = {"rows": rows, "summary": summarize(rows)}
        print(f"== {name} ==")
        for r in rows:
            print(
                f"  seed {r['seed']}: val={r['val_loss']:.5f} ppl={r['ppl']:.2f} "
                f"acc={r['acc']*100:.2f}% top5={r['top5']*100:.2f}% "
                f"mrr={r['mrr']:.4f} bpb={r['bpb']:.4f} "
                f"train_final={r['train_final']:.4f} sec={r['sec']:.1f} "
                f"ctx_gain={r['ctx_gain']}"
            )
        s = result[name]["summary"]
        print(f"  mean±std: {s['mean']:.5f} ± {s['std']:.5f} (n={s['n']})")
    base = result.get("28_4l", {}).get("summary")
    g73 = result.get("73_gfirst", {}).get("summary")
    if base:
        for name, data in result.items():
            if name in ("28_4l",):
                continue
            s = data["summary"]
            s["delta_base"] = s["mean"] - base["mean"]
            if g73:
                s["delta_73"] = s["mean"] - g73["mean"]
            print(
                f"{name}: Δ28={s['mean']-base['mean']:+.5f}"
                + (f" Δ73={s['mean']-g73['mean']:+.5f}" if g73 else "")
            )
    out = ROOT / "114_d18_bonuses" / "summary_all.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
