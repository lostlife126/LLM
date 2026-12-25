import json, os, statistics, sys

ROOT = r"C:\Users\User\source\repos\LLM\results\tessera_progress"
EXP = "103_tail_ema_rms2_lr1e-3"

def load_metrics(exp, seed):
    p = os.path.join(ROOT, exp, f"seed_{seed}", f"{exp}_s{seed}.llmw.metrics.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        m = json.load(f)
    return {
        "val": m["loss"]["validation_final"],
        "acc": m["quality"]["final_validation_accuracy"],
        "top5": m["quality"]["validation_top5_accuracy"],
        "bpb": m["quality"]["validation_bits_per_byte"],
        "val_theta": m["ema"]["val_loss_theta"] if m.get("ema", {}).get("enabled") else None,
        "val_ema": m["ema"]["val_loss_ema"] if m.get("ema", {}).get("enabled") else None,
        "ema_enabled": m.get("ema", {}).get("enabled"),
        "ema_beta": m.get("ema", {}).get("beta"),
        "ema_start": m.get("ema", {}).get("start"),
        "emb_rms": m.get("emb_init", {}).get("rms"),
        "emb_enabled": m.get("emb_init", {}).get("enabled"),
    }

def load_fullval(exp, seed):
    p = os.path.join(ROOT, exp, "fullval", f"seed_{seed}.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        j = json.load(f)
    return {
        "loss": j["loss"], "acc": j["accuracy"], "top5": j["top5_accuracy"],
        "bpb": j["bits_per_byte"],
    }

def summarize(exp, seeds):
    rows = {}
    for s in seeds:
        m = load_metrics(exp, s)
        if m is not None:
            rows[s] = {"metrics": m, "fullval": load_fullval(exp, s)}
    return rows

def stats(vals):
    if not vals:
        return None
    if len(vals) == 1:
        return {"n": 1, "mean": vals[0], "std": 0.0}
    return {"n": len(vals), "mean": statistics.mean(vals), "std": statistics.stdev(vals)}

def main():
    seeds_all = [1234, 1235, 1236, 1237, 1238]
    exps = {
        "exp103": (EXP, seeds_all),
        "ema_rms2_7e4": ("98_a3_ema_rms2", seeds_all),
        "rms2_7e4": ("94_a1_rms2", seeds_all),
        "rms2_1e3": ("98_a3_rms2_lr1e-3", seeds_all),
    }
    out = {}
    for key, (exp, seeds) in exps.items():
        rows = summarize(exp, seeds)
        entry = {"rows": {str(s): r for s, r in rows.items()}}
        for field in ["val", "acc", "top5", "bpb"]:
            vals = [r["metrics"][field] for r in rows.values()]
            entry[f"val_{field}"] = stats(vals)
        fv = [r["fullval"]["loss"] for r in rows.values() if r["fullval"]]
        if fv:
            entry["fullval_loss"] = stats(fv)
            for field in ["acc", "top5", "bpb"]:
                vv = [r["fullval"][field] for r in rows.values() if r["fullval"]]
                entry[f"fullval_{field}"] = stats(vv)
        out[key] = entry

    outp = os.path.join(ROOT, EXP, "summary_analysis.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # Print compact tables
    for key, e in out.items():
        n = e["val_val"]["n"]
        print(f"== {key}: n={n} val={e['val_val']['mean']:.5f} +/- {e['val_val']['std']:.5f}"
              + (f" fullval={e['fullval_loss']['mean']:.5f} +/- {e['fullval_loss']['std']:.5f}" if "fullval_loss" in e else ""))
        for s, r in sorted(e["rows"].items(), key=lambda kv: int(kv[0])):
            m = r["metrics"]
            fv = r["fullval"]
            line = (f"  seed {s}: val={m['val']:.5f} acc={m['acc']:.4f} top5={m['top5']:.4f} bpb={m['bpb']:.4f}"
                    f" ema={m['ema_enabled']} beta={m['ema_beta']} start={m['ema_start']} emb_rms={m['emb_rms']}")
            if fv:
                line += f" | fullval={fv['loss']:.5f} acc={fv['acc']:.4f} top5={fv['top5']:.4f} bpb={fv['bpb']:.4f}"
            print(line)

    # Deltas of exp103 (screening seeds or all available) vs baselines on matched seeds
    exp_seeds = sorted(int(s) for s in out["exp103"]["rows"].keys())
    print("\n-- Deltas (exp103 - baseline) on matched seeds:", exp_seeds)
    for bkey in ["ema_rms2_7e4", "rms2_7e4", "rms2_1e3"]:
        base = out[bkey]["rows"]
        deltas = []
        for s in exp_seeds:
            bs = str(s)
            if bs in base:
                deltas.append(out["exp103"]["rows"][bs]["metrics"]["val"] - base[bs]["metrics"]["val"])
        fvd = []
        for s in exp_seeds:
            bs = str(s)
            if bs in base and out["exp103"]["rows"][bs]["fullval"] and base[bs]["fullval"]:
                fvd.append(out["exp103"]["rows"][bs]["fullval"]["loss"] - base[bs]["fullval"]["loss"])
        print(f"  vs {bkey}: mean delta val = {statistics.mean(deltas):+.5f}"
              + (f", fullval = {statistics.mean(fvd):+.5f}" if fvd else "")
              + f" (n={len(deltas)}, per-seed={[round(d,5) for d in deltas]})")

if __name__ == "__main__":
    main()
