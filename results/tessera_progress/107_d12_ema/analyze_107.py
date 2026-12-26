#!/usr/bin/env python3
"""Сводка результатов D12 (107_d12_ema): per-seed, mean/std, Δ к чемпиону 103."""
import json
import math
import os
import statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
PROGRESS = os.path.dirname(ROOT)

VARIANTS = [
    ("champion_995", "103_tail_ema_rms2_lr1e-3", [1234, 1235, 1236, 1237, 1238]),
    ("ema_b99", "107_d12_ema_b99", [1234, 1235]),
    ("ema_b997", "107_d12_ema_b997", [1234, 1235, 1236, 1237, 1238]),
    ("ema_partial", "107_d12_ema_partial", [1234, 1235]),
    ("ema_selfdistill", "107_d12_ema_selfdistill", [1234, 1235, 1236, 1237, 1238]),
]


def load_metrics(exp, seed):
    p = os.path.join(PROGRESS, exp, f"seed_{seed}", f"{exp}_s{seed}.llmw.metrics.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    ema = d.get("ema", {}) or {}
    loss = d.get("loss", {})
    quality = d.get("quality", {})
    training = d.get("training", {})
    return {
        "seed": seed,
        "val": loss.get("validation_final"),
        "val_best": loss.get("validation_best"),
        "acc": quality.get("final_validation_accuracy"),
        "top5": quality.get("validation_top5_accuracy"),
        "mrr": quality.get("validation_mrr"),
        "bpb": quality.get("validation_bits_per_byte"),
        "train_final": loss.get("train_final"),
        "grad_norm_mean": d.get("dynamics", {}).get("grad_norm_mean"),
        "ema_enabled": ema.get("enabled"),
        "ema_beta": ema.get("beta"),
        "ema_scope": ema.get("scope"),
        "ema_param_count": ema.get("parameter_count"),
        "ema_val_theta": ema.get("val_loss_theta"),
        "ema_val_ema": ema.get("val_loss_ema"),
        "ema_dist_l2": ema.get("distance_l2"),
        "ema_dist_rel": ema.get("distance_rel"),
        "self_distill_weight": ema.get("self_distill_weight"),
        "self_distill_temp": ema.get("self_distill_temperature"),
        "seconds": d.get("runtime", {}).get("seconds") or d.get("runtime", {}).get("total_seconds"),
        "max_lr": training.get("max_learning_rate"),
    }


def load_fullval(exp, seed):
    p = os.path.join(PROGRESS, exp, "fullval", f"seed_{seed}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    return {"seed": seed, "fullval": d.get("loss")}


def mean_std(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    return m, st.stdev(xs)


def main():
    summary = {}
    champ_mean = None
    champ_full_mean = None
    for name, exp, seeds in VARIANTS:
        rows = []
        for s in seeds:
            m = load_metrics(exp, s)
            if m is None:
                continue
            fv = load_fullval(exp, s)
            if fv:
                m["fullval"] = fv["fullval"]
            rows.append(m)
        if not rows:
            continue
        out = {"experiment": exp, "seeds": rows}
        for key in ["val", "val_best", "acc", "top5", "mrr", "bpb", "fullval",
                    "ema_val_theta", "ema_val_ema", "ema_dist_l2", "ema_dist_rel",
                    "ema_param_count", "train_final", "grad_norm_mean", "seconds"]:
            m, sd = mean_std([r.get(key) for r in rows])
            out[f"{key}_mean"] = m
            out[f"{key}_std"] = sd
        if name == "champion_995":
            champ_mean = out["val_mean"]
            champ_full_mean = out.get("fullval_mean")
        summary[name] = out

    for name, out in summary.items():
        if champ_mean is not None and out.get("val_mean") is not None:
            out["delta_val"] = out["val_mean"] - champ_mean
        if champ_full_mean is not None and out.get("fullval_mean") is not None:
            out["delta_fullval"] = out["fullval_mean"] - champ_full_mean
        if "delta_val" not in out:
            out["delta_val"] = None

    with open(os.path.join(ROOT, "summary_all.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"{'variant':16s} {'n':>2s} {'val_mean':>10s} {'val_std':>9s} {'d_val':>9s} "
          f"{'acc':>7s} {'top5':>7s} {'bpb':>7s} {'fullval':>9s} {'d_full':>9s}")
    for name, out in summary.items():
        n = len(out["seeds"])
        def fmt(v, spec=".5f"):
            return "n/a" if v is None else format(v, spec)
        dv = out.get("delta_val")
        df = out.get("delta_fullval")
        print(f"{name:16s} {n:2d} {fmt(out['val_mean']):>10s} {fmt(out['val_std']):>9s} "
              f"{fmt(dv,'+.5f'):>9s} {fmt(out['acc_mean'],'.4f'):>7s} "
              f"{fmt(out['top5_mean'],'.4f'):>7s} {fmt(out['bpb_mean'],'.4f'):>7s} "
              f"{fmt(out['fullval_mean']):>9s} {fmt(df,'+.5f'):>9s}")
        for r in out["seeds"]:
            print(f"    seed {r['seed']}: val={r['val']:.5f} acc={r['acc']:.4f} "
                  f"top5={r['top5']:.4f} bpb={r['bpb']:.4f} "
                  f"fullval={r.get('fullval')} ema_beta={r.get('ema_beta')} "
                  f"scope={r.get('ema_scope')} sd={r.get('self_distill_weight')} "
                  f"dist_l2={r.get('ema_dist_l2')}")


if __name__ == "__main__":
    main()
