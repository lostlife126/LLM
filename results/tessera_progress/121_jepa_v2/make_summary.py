import glob, json, os, statistics, sys

ROOT = r"C:\Users\User\source\repos\LLM"
TP = os.path.join(ROOT, "results", "tessera_progress")

EXPERIMENTS = [
    ("121_jepa2_g4_byol", "gemma4"),
    ("121_jepa2_g4_span8", "gemma4"),
    ("121_jepa2_g4_masked", "gemma4"),
]

JEPA_KEYS = [
    "lambda", "k", "dim", "vicreg", "ema_beta", "start", "steps",
    "predictor_parameters", "loss_mean", "loss_final",
    "invariance_mean", "invariance_final", "variance_mean", "variance_final",
    "covariance_mean", "covariance_final", "target", "lr_mult", "loss_kind",
    "vicreg_mode", "pretrain_steps", "p_norm_mean", "p_norm_final",
    "z_norm_mean", "z_norm_final", "predictor_grad_norm_mean",
    "predictor_grad_norm_final",
]


def load_rows(pattern):
    rows = []
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p, encoding="utf-8"))
        seed = int(os.path.basename(os.path.dirname(p)).split("_")[1])
        q = d.get("quality", {})
        lo = d.get("loss", {})
        rt = d.get("runtime", {})
        tr = d.get("training", {})
        rows.append({
            "seed": seed,
            "val_loss": lo.get("validation_final"),
            "train_loss": lo.get("train_final"),
            "acc": q.get("final_validation_accuracy"),
            "top5": q.get("validation_top5_accuracy"),
            "bpb": q.get("validation_bits_per_byte"),
            "seconds": rt.get("seconds"),
            "steps": tr.get("steps_run"),
            "jepa": d.get("jepa"),
        })
    rows.sort(key=lambda r: r["seed"])
    return rows


def agg(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return None
    m = sum(v) / len(v)
    s = statistics.pstdev(v) if len(v) > 1 else 0.0
    return {"mean": m, "std": s, "n": len(v)}


ref_cache = {}
for preset in ("gemma4", "qwen4"):
    refrows = load_rows(os.path.join(
        ROOT, "results", "reference_5seeds", preset, "seed_*", "*.metrics.json"))
    ref2 = [r for r in refrows if r["seed"] in (1234, 1235)]
    ref_cache[preset] = (refrows, ref2)

out = {}
for exp, preset in EXPERIMENTS:
    refrows, ref2 = ref_cache[preset]
    rows = load_rows(os.path.join(TP, exp, "seed_*", "*.metrics.json"))
    if not rows:
        continue
    deltas = {}
    for r in rows:
        ref = next((x for x in refrows if x["seed"] == r["seed"]), None)
        if ref is not None:
            deltas[str(r["seed"])] = r["val_loss"] - ref["val_loss"]
    keys = ["val_loss", "train_loss", "acc", "top5", "bpb", "seconds"]
    jm = {}
    if rows and all(r.get("jepa") for r in rows):
        for k in JEPA_KEYS:
            vals = [r["jepa"].get(k) for r in rows if r["jepa"].get(k) is not None]
            if not vals:
                continue
            if isinstance(vals[0], (int, float)):
                jm[k] = sum(vals) / len(vals)
            else:
                jm[k] = vals[0]
    out[exp] = {
        "preset": preset,
        "rows": rows,
        "aggregate": {k: agg(rows, k) for k in keys},
        "reference_2seeds_mean": sum(r["val_loss"] for r in ref2) / len(ref2) if ref2 else None,
        "reference_2seeds": ref2,
        "reference_5seeds_aggregate": agg(refrows, "val_loss"),
        "delta_vs_ref_perseed": deltas,
        "delta_vs_ref2_mean": (sum(r["val_loss"] for r in rows) / len(rows)
                               - sum(r["val_loss"] for r in ref2) / len(ref2)) if ref2 else None,
        "jepa_mean": jm,
    }

with open(os.path.join(TP, "121_jepa_v2", "summary_all.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

for exp, v in out.items():
    print("==", exp, v["preset"])
    for r in v["rows"]:
        j = r.get("jepa") or {}
        print(f"  seed {r['seed']}: val={r['val_loss']:.5f} d={v['delta_vs_ref_perseed'].get(str(r['seed'])):+.5f} "
              f"acc={100*r['acc']:.2f}% top5={100*r['top5']:.2f}% bpb={r['bpb']:.4f} sec={r['seconds']:.1f} "
              f"inv={j.get('invariance_mean')} var={j.get('variance_mean')} cov={j.get('covariance_mean')} "
              f"pnorm={j.get('p_norm_mean')} znorm={j.get('z_norm_mean')} pgrad={j.get('predictor_grad_norm_mean')}")
    print("  val mean±std:", v["aggregate"]["val_loss"], "delta_ref2:", v["delta_vs_ref2_mean"],
          "per-seed:", v["delta_vs_ref_perseed"])
    print("  sec:", v["aggregate"]["seconds"])
    print("  jepa:", {k: v["jepa_mean"].get(k) for k in
                      ("target", "pretrain_steps", "steps", "invariance_mean", "variance_mean",
                       "covariance_mean", "p_norm_mean", "z_norm_mean", "predictor_grad_norm_mean")})
