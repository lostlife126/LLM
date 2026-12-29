import json, glob, os, statistics, sys

ROOT = r"C:\Users\User\source\repos\LLM"
TP = os.path.join(ROOT, "results", "tessera_progress")


def metrics_for(exp_dir, pattern="*.metrics.json"):
    out = {}
    for p in glob.glob(os.path.join(exp_dir, "seed_*", pattern)):
        base = os.path.basename(os.path.dirname(p))
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except Exception as e:
            print("WARN", p, e)
            continue
        seed = int(base.split("_")[1])
        q = d.get("quality", {})
        rt = d.get("runtime", {})
        tr = d.get("training", {})
        lo = d.get("loss", {})
        out[seed] = {
            "val": lo.get("validation_final"),
            "train": lo.get("train_final"),
            "acc": q.get("final_validation_accuracy"),
            "top5": q.get("validation_top5_accuracy"),
            "bpb": q.get("validation_bits_per_byte"),
            "seconds": rt.get("seconds"),
            "jepa": d.get("jepa"),
            "params": d.get("params", {}).get("total"),
        }
    return out


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    m = sum(vals) / len(vals)
    s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return m, s


def show(name, m):
    print(f"\n== {name} ==")
    for seed in sorted(m):
        r = m[seed]
        j = r.get("jepa") or {}
        print(
            f"seed {seed}: val={r['val']:.5f} train={r['train']:.5f} "
            f"acc={r['acc']*100:.2f}% top5={r['top5']*100:.2f}% bpb={r['bpb']:.4f} "
            f"sec={r['seconds']:.1f} jepa_mean={j.get('loss_mean')} "
            f"inv={j.get('invariance_mean')} var={j.get('variance_mean')} cov={j.get('covariance_mean')}"
        )
    st = stats([r["val"] for r in m.values()])
    if st:
        print(f"val mean={st[0]:.5f} std={st[1]:.5f} n={len(m)}")
    st = stats([r["seconds"] for r in m.values()])
    if st:
        print(f"time mean={st[0]:.1f}s")


def main():
    refs = {}
    for preset in ("gemma4", "qwen4"):
        d = os.path.join(ROOT, "results", "reference_5seeds", preset)
        refs[preset] = metrics_for(d)
        show(f"reference {preset}", refs[preset])
    for exp in sorted(glob.glob(os.path.join(TP, "120_jepa_*"))):
        if not os.path.isdir(exp):
            continue
        m = metrics_for(exp)
        if not m:
            continue
        show(os.path.basename(exp), m)
        preset = "gemma4" if "g4" in os.path.basename(exp) else ("qwen4" if "q4" in os.path.basename(exp) else None)
        if preset and refs.get(preset):
            for seed in sorted(m):
                if seed in refs[preset]:
                    print(f"  seed {seed} delta vs ref: {m[seed]['val'] - refs[preset][seed]['val']:+.5f}")
    # fullval json
    for d in sorted(glob.glob(os.path.join(TP, "120_jepa*", "fullval*"))):
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                with open(p, encoding="utf-8") as f:
                    j = json.load(f)
                print("FULLVAL", p, {k: j.get(k) for k in ("loss", "validation_loss", "seconds") if k in j})
            except Exception:
                pass


if __name__ == "__main__":
    main()
