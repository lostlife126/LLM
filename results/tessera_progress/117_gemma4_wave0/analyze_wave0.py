import glob
import json
import math
import os
import statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
TP = os.path.join(ROOT, "results", "tessera_progress")
W0 = os.path.join(TP, "117_gemma4_wave0")

NEW = [
    "117_w0_wide_layer_scale_off",
    "117_w0_wide_softcap_off",
    "117_w0_wide_sliding_off",
    "117_w0_wide_uniform_ffn192",
    "117_w0_wide_gqa2_scale24",
    "117_w0_wide_perscale",
    "117_w0_g4_lr7_clip1",
    "117_w0_g4_lr3_clip5",
]
# Опциональные/дополнительные прогоны, если есть.
OPTIONAL = [
    "117_w0_g4_lr7_clip5",
    "117_w0_g4_lr7_clip5_w201",
]

BASE_WIDE = ("91_gemma4_wide", [1234, 1235])
BASE_SCALE24 = ("100_d19_attn_scale24", [1234, 1235])
BASE_G4_REF = None  # числа ref-протокола заданы в ТЗ
CONTROL_90 = ("90_gemma4_control", [1234, 1235])


def load_metrics(exp, seed):
    pats = [
        os.path.join(TP, exp, f"seed_{seed}", "*.metrics.json"),
        os.path.join(TP, exp, f"seed_{seed}", "*.llmw.metrics.json"),
    ]
    for p in pats:
        fs = glob.glob(p)
        if fs:
            with open(fs[0], "r", encoding="utf-8") as fh:
                return json.load(fh)
    return None


def summarize(exp, seeds):
    rows = []
    for s in seeds:
        d = load_metrics(exp, s)
        if d is None:
            continue
        q = d.get("quality", {})
        loss = d.get("loss", {})
        params = d.get("params", {})
        rows.append({
            "seed": s,
            "val": loss.get("validation_final"),
            "acc": q.get("final_validation_accuracy"),
            "top5": q.get("validation_top5_accuracy"),
            "bpb": q.get("validation_bits_per_byte"),
            "mrr": q.get("validation_mrr"),
            "params": params.get("total"),
            "model": d.get("model"),
            "preset": d.get("preset"),
            "steps_run": d.get("training", {}).get("steps_run"),
            "lr": d.get("training", {}).get("max_learning_rate"),
            "grad_clip": d.get("training", {}).get("grad_clip"),
            "runtime_s": d.get("runtime", {}).get("elapsed_seconds"),
        })
    vals = [r["val"] for r in rows if r["val"] is not None]
    if not vals:
        return None
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "experiment": exp,
        "seeds": rows,
        "n": len(vals),
        "mean": mean,
        "std": std,
        "acc": statistics.mean([r["acc"] for r in rows if r["acc"] is not None]),
        "top5": statistics.mean([r["top5"] for r in rows if r["top5"] is not None]),
        "bpb": statistics.mean([r["bpb"] for r in rows if r["bpb"] is not None]),
        "params": rows[0]["params"],
    }


def main():
    out = {"runs": {}, "baselines": {}}
    for name, (exp, seeds) in [("wide_base", BASE_WIDE), ("scale24", BASE_SCALE24),
                               ("control90", CONTROL_90)]:
        s = summarize(exp, seeds)
        if s is not None:
            out["baselines"][name] = s
    for exp in NEW + OPTIONAL:
        s = summarize(exp, [1234, 1235])
        if s is not None:
            out["runs"][exp] = s

    wide_mean = out["baselines"].get("wide_base", {}).get("mean")
    scale_mean = out["baselines"].get("scale24", {}).get("mean")
    for k, s in out["runs"].items():
        s["delta_wide"] = (s["mean"] - wide_mean) if wide_mean is not None else None
        s["delta_scale24"] = (s["mean"] - scale_mean) if scale_mean is not None else None
        per_seed_wide = []
        per_seed_wide_map = {r["seed"]: r["val"] for r in out["baselines"].get("wide_base", {}).get("seeds", [])}
        for r in s["seeds"]:
            if r["seed"] in per_seed_wide_map:
                per_seed_wide.append(r["val"] - per_seed_wide_map[r["seed"]])
        s["delta_wide_per_seed"] = per_seed_wide

    with open(os.path.join(W0, "summary_wave0.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print("experiment | n | params | per-seed | mean ± std | d_wide | d_scale24 | acc | top5 | BPB")
    for k, s in out["baselines"].items():
        seeds = "/".join(f"{r['val']:.5f}" for r in s["seeds"])
        print(f"BASE {k} | {s['n']} | {s['params']} | {seeds} | {s['mean']:.5f} ± {s['std']:.5f} | - | - | {s['acc']:.5f} | {s['top5']:.5f} | {s['bpb']:.5f}")
    for k, s in out["runs"].items():
        seeds = "/".join(f"{r['val']:.5f}" for r in s["seeds"])
        print(f"{k} | {s['n']} | {s['params']} | {seeds} | {s['mean']:.5f} ± {s['std']:.5f} | {s['delta_wide']:+.5f} | {s['delta_scale24']:+.5f} | {s['acc']:.5f} | {s['top5']:.5f} | {s['bpb']:.5f}")
    missing = [e for e in NEW if e not in out["runs"]]
    if missing:
        print("MISSING:", ", ".join(missing))


if __name__ == "__main__":
    main()
