"""C8 seq1024 summary: per-seed metrics, matched-control deltas, trend 256->512->1024."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import analyze  # noqa: E402

PROGRESS = analyze.PROGRESS
SEEDS = (1234, 1235)
EXPS = ["105_c8_ctrl_s1024", "105_c8_77_s1024", "105_c8_31_s1024"]

CHECK_FIELDS = [
    ("steps", "steps"),
    ("steps_run", "steps_run"),
    ("seq_len", "seq_len"),
    ("batch_size", "batch_size"),
    ("dropout", "dropout"),
    ("lr", "max_learning_rate"),
    ("warmup_steps", "warmup_steps"),
    ("weight_decay", "weight_decay"),
    ("grad_clip", "grad_clip"),
    ("eval_batches", "eval_batches"),
    ("val_tokens_evaluated", "validation_tokens_evaluated"),
]


def protocol_check(m):
    tr = m.get("training", {})
    ri = m.get("run_info", {})
    cfg = m.get("config", {})
    return {
        **{out: tr.get(src) for out, src in CHECK_FIELDS},
        "threads_env": ri.get("env_threads"),
        "threads_run": ri.get("threads"),
        "max_seq_len_cfg": cfg.get("max_seq_len"),
        "git_commit": ri.get("git_commit"),
        "preset": m.get("preset"),
        "model": m.get("model"),
    }


def main():
    out = {"experiments": {}, "protocol": {}, "trend": {}}
    raw = {}
    for exp in EXPS:
        per_seed = {}
        prot = {}
        for sd in SEEDS:
            m = analyze.load_metrics(exp, sd)
            if m is None:
                continue
            raw[(exp, sd)] = m
            per_seed[str(sd)] = analyze.seed_stats(m)
            prot[str(sd)] = protocol_check(m)
        if not per_seed:
            continue
        agg = {}
        for key in ("val_loss", "best_val_loss", "val_acc", "val_top5", "val_mrr",
                    "bpb", "ctx_gain", "sec", "step_p50", "tok_s", "peak_rss_mb"):
            vals = [v.get(key) for v in per_seed.values()]
            mu, std = analyze.mean_std(vals)
            agg[key] = {"mean": mu, "std": std, "n": sum(1 for x in vals if x is not None)}
        meta_path = os.path.join(PROGRESS, exp, "experiment.json")
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8-sig") as f:
                meta = json.load(f)
        out["experiments"][exp] = {"meta": meta, "seeds": per_seed, "aggregate": agg}
        out["protocol"][exp] = prot

    ctrl = out["experiments"].get("105_c8_ctrl_s1024")
    if ctrl:
        for exp, rec in out["experiments"].items():
            if exp == "105_c8_ctrl_s1024":
                continue
            rec["delta"] = {}
            for metric in ("val_loss", "bpb", "ctx_gain", "val_acc", "val_top5", "val_mrr"):
                cm = ctrl["aggregate"][metric]["mean"]
                em = rec["aggregate"][metric]["mean"]
                rec["delta"][metric] = {
                    "mean": (em - cm) if (em is not None and cm is not None) else None,
                    "per_seed": {
                        sd: (rec["seeds"][sd].get(metric) - ctrl["seeds"][sd].get(metric))
                        if sd in ctrl["seeds"] and rec["seeds"][sd].get(metric) is not None
                        and ctrl["seeds"][sd].get(metric) is not None else None
                        for sd in rec["seeds"]
                    },
                }

    # trend from all available seqs (256/512/1024)
    summary_path = os.path.join(ROOT, "summary_analysis.json")
    all_exp = {}
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            all_exp = json.load(f).get("experiments", {})
    all_exp.update(out["experiments"])
    for tag in ("77", "31"):
        trend = []
        for seq in (256, 512, 1024):
            name = f"105_c8_{tag}_s{seq}"
            cname = f"105_c8_ctrl_s{seq}"
            if name in all_exp and cname in all_exp:
                rec = all_exp[name]
                vl = rec["aggregate"]["val_loss"]["mean"]
                ctrl_vl = all_exp[cname]["aggregate"]["val_loss"]["mean"]
                d = rec.get("delta", {}).get("val_loss", {}).get("mean")
                if d is None and vl is not None and ctrl_vl is not None:
                    d = vl - ctrl_vl
                trend.append({
                    "seq": seq,
                    "exp": name,
                    "val_loss_mean": vl,
                    "ctrl_val_loss_mean": ctrl_vl,
                    "delta_mean": d,
                    "delta_per_seed": (rec.get("delta", {}).get("val_loss", {}).get("per_seed")
                                       if rec.get("delta") else None),
                    "bpb_mean": rec["aggregate"]["bpb"]["mean"],
                    "ctrl_bpb_mean": all_exp[cname]["aggregate"]["bpb"]["mean"],
                    "val_acc_mean": rec["aggregate"]["val_acc"]["mean"],
                    "val_top5_mean": rec["aggregate"]["val_top5"]["mean"],
                    "ctx_gain_mean": rec["aggregate"]["ctx_gain"]["mean"],
                    "sec_mean": rec["aggregate"]["sec"]["mean"],
                })
        out["trend"][tag] = trend

    with open(os.path.join(ROOT, "summary_seq1024.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("PROTOCOL")
    for exp, prot in out["protocol"].items():
        for sd, p in prot.items():
            print(exp, sd, json.dumps(p, ensure_ascii=False))
    print()
    print(f"{'experiment':24s} {'seed':>5s} {'val':>8s} {'bpb':>7s} {'acc%':>6s} {'top5%':>6s} {'mrr':>6s} {'ctx':>7s} {'sec':>7s} {'p50':>5s} {'rssMB':>6s}")
    for exp, rec in out["experiments"].items():
        for sd, s in rec["seeds"].items():
            print(f"{exp:24s} {sd:>5s} {s['val_loss']:8.5f} {s['bpb']:7.4f} {s['val_acc']*100:6.2f} "
                  f"{s['val_top5']*100:6.2f} {s['val_mrr']:6.4f} {s['ctx_gain']:7.4f} {s['sec']:7.1f} "
                  f"{s['step_p50']:5.2f} {s['peak_rss_mb']:6.0f}")
        a = rec["aggregate"]
        d = rec.get("delta", {}).get("val_loss", {}).get("mean")
        ds = f"{d:+.5f}" if d is not None else "-"
        print(f"{exp:24s} MEAN  {a['val_loss']['mean']:8.5f}+-{a['val_loss']['std']:.5f} d={ds} "
              f"bpb={a['bpb']['mean']:.4f} acc={a['val_acc']['mean']*100:.2f} top5={a['val_top5']['mean']*100:.2f} "
              f"mrr={a['val_mrr']['mean']:.4f} ctx={a['ctx_gain']['mean']:+.4f} sec={a['sec']['mean']:.0f} "
              f"rss={a['peak_rss_mb']['mean']:.0f}")
    print()
    for tag, tr in out["trend"].items():
        print("trend", tag, [(t["seq"], round(t["delta_mean"], 5)) for t in tr])
    print("saved", os.path.join(ROOT, "summary_seq1024.json"))


if __name__ == "__main__":
    main()
