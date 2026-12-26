"""C8: per-position validation loss comparison (short <=64 vs long >64 positions)."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PROGRESS = os.path.dirname(ROOT)


def load(exp, seed):
    p = os.path.join(PROGRESS, exp, f"seed_{seed}", f"{exp}_s{seed}.llmw.metrics.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def bins_for(seq):
    if seq == 256:
        return [("0-63", 0, 64), ("64-127", 64, 128), ("128-191", 128, 192), ("192-254", 192, 255)]
    if seq == 512:
        return [("0-63", 0, 64), ("64-127", 64, 128), ("128-255", 128, 256),
                ("256-383", 256, 384), ("384-510", 384, 511)]
    if seq == 1024:
        return [("0-63", 0, 64), ("64-255", 64, 256), ("256-511", 256, 512),
                ("512-767", 512, 768), ("768-1022", 768, 1023)]
    return [("all", 0, seq - 1)]


def main():
    exps = sorted(d for d in os.listdir(PROGRESS)
                  if d.startswith("105_c8_") and os.path.isdir(os.path.join(PROGRESS, d)))
    out = {}
    for exp in exps:
        edir = os.path.join(PROGRESS, exp)
        seeds = sorted(int(s.split("_")[1]) for s in os.listdir(edir)
                       if s.startswith("seed_") and s.split("_")[1].isdigit())
        per_seed = {}
        seq = None
        for sd in seeds:
            m = load(exp, sd)
            if not m:
                continue
            seq = m.get("training", {}).get("seq_len")
            pos = m.get("quality", {}).get("validation_loss_by_position")
            if not pos:
                continue
            rec = {}
            for name, a, b in bins_for(seq):
                vals = pos[a:b]
                rec[name] = sum(vals) / len(vals) if vals else None
            # also loss at very end (last 32) and first 32
            rec["last32"] = sum(pos[-32:]) / 32.0
            rec["first32"] = sum(pos[:32]) / 32.0
            per_seed[str(sd)] = rec
        if per_seed:
            agg = {}
            names = list(next(iter(per_seed.values())).keys())
            for n in names:
                vals = [v[n] for v in per_seed.values() if v.get(n) is not None]
                agg[n] = sum(vals) / len(vals) if vals else None
            out[exp] = {"seq": seq, "seeds": per_seed, "mean": agg}

    # deltas vs ctrl at same seq
    for exp, rec in out.items():
        ctrl_name = f"105_c8_ctrl_s{rec['seq']}"
        if exp == ctrl_name or ctrl_name not in out:
            continue
        ctrl = out[ctrl_name]
        rec["delta_ctrl"] = {}
        for n, v in rec["mean"].items():
            cv = ctrl["mean"].get(n)
            rec["delta_ctrl"][n] = (v - cv) if (v is not None and cv is not None) else None
        rec["delta_per_seed"] = {}
        for sd, v in rec["seeds"].items():
            if sd in ctrl["seeds"]:
                rec["delta_per_seed"][sd] = {
                    n: (v[n] - ctrl["seeds"][sd][n]) if (v.get(n) is not None and ctrl["seeds"][sd].get(n) is not None) else None
                    for n in v
                }

    with open(os.path.join(ROOT, "summary_positions.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    for exp, rec in out.items():
        bins = [b for b in bins_for(rec["seq"]) if b[0] in rec["mean"]]
        line = f"{exp:22s} seq={rec['seq']:<4d} "
        for name, _, _ in bins:
            line += f"{name}={rec['mean'][name]:.4f} "
        if "delta_ctrl" in rec:
            line += "| d: "
            for name, _, _ in bins:
                line += f"{name}={rec['delta_ctrl'][name]:+.4f} "
        print(line)
    print("saved summary_positions.json")


if __name__ == "__main__":
    main()
