import json, glob, os, statistics

ROOT = r"C:\Users\User\source\repos\LLM"
TP = os.path.join(ROOT, "results", "tessera_progress")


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
    return rows


def agg(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return None
    m = sum(v) / len(v)
    s = statistics.pstdev(v) if len(v) > 1 else 0.0
    return {"mean": m, "std": s, "n": len(v)}


out = {}
for preset, exp in [("gemma4", "120_jepa_g4_l01"), ("qwen4", "120_jepa_q4_l01")]:
    refrows = load_rows(os.path.join(ROOT, "results", "reference_5seeds", preset, "seed_*", "*.metrics.json"))
    rows = load_rows(os.path.join(TP, exp, "seed_*", "*.metrics.json"))
    ref2 = [r for r in refrows if r["seed"] in (1234, 1235)]
    deltas = {}
    for r in rows:
        ref = next(x for x in refrows if x["seed"] == r["seed"])
        deltas[str(r["seed"])] = r["val_loss"] - ref["val_loss"]
    keys = ["val_loss", "train_loss", "acc", "top5", "bpb", "seconds"]
    jm = {}
    has_jepa = all(r.get("jepa") for r in rows) and rows
    if has_jepa:
        for k in ["loss_mean", "loss_final", "invariance_mean", "invariance_final",
                  "variance_mean", "variance_final", "covariance_mean",
                  "covariance_final", "predictor_parameters", "steps", "lambda", "k", "dim", "vicreg", "ema_beta"]:
            jm[k] = sum(r["jepa"][k] for r in rows) / len(rows)
    out[exp] = {
        "preset": preset,
        "rows": rows,
        "aggregate": {k: agg(rows, k) for k in keys},
        "reference_5seeds": {"rows": refrows, "aggregate": {k: agg(refrows, k) for k in keys}},
        "reference_2seeds_mean": sum(r["val_loss"] for r in ref2) / len(ref2),
        "delta_vs_ref_perseed": deltas,
        "delta_vs_ref5_mean": sum(r["val_loss"] for r in rows) / len(rows) - sum(r["val_loss"] for r in refrows) / len(refrows),
        "delta_vs_ref2_mean": sum(r["val_loss"] for r in rows) / len(rows) - sum(r["val_loss"] for r in ref2) / len(ref2),
        "jepa_mean": jm,
    }

with open(os.path.join(TP, "120_jepa", "summary_all.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

for exp, v in out.items():
    print(exp)
    print("  val", v["aggregate"]["val_loss"], "ref2", v["reference_2seeds_mean"],
          "delta_ref2", v["delta_vs_ref2_mean"], "delta_ref5", v["delta_vs_ref5_mean"],
          "per-seed", v["delta_vs_ref_perseed"])
    print("  acc", v["aggregate"]["acc"])
    print("  top5", v["aggregate"]["top5"])
    print("  bpb", v["aggregate"]["bpb"])
    print("  sec", v["aggregate"]["seconds"])
    print("  jepa", v["jepa_mean"])
    for r in v["rows"]:
        print("  row", r["seed"], r["val_loss"], r["acc"], r["top5"], r["bpb"], r["seconds"])
