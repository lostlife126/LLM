import json, os, statistics, sys

REPO = r"C:\Users\User\source\repos\LLM"
ROOT = os.path.join(REPO, "results", "tessera_progress")
OUT = os.path.join(ROOT, "104_tail2_qwen4_transfer")


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    if len(xs) == 1:
        return {"n": 1, "mean": xs[0], "std": 0.0}
    return {"n": len(xs), "mean": statistics.mean(xs), "std": statistics.stdev(xs)}


def load_metrics_path(p):
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        m = json.load(f)
    q = m.get("quality", {})
    ema = m.get("ema", {})
    emb = m.get("emb_init", {})
    return {
        "val": m["loss"]["validation_final"],
        "val_best": m["loss"].get("validation_best"),
        "acc": q.get("final_validation_accuracy"),
        "top5": q.get("validation_top5_accuracy"),
        "top10": q.get("validation_top10_accuracy"),
        "mrr": q.get("validation_mrr"),
        "bpb": q.get("validation_bits_per_byte"),
        "ece": q.get("validation_ece"),
        "brier": q.get("validation_brier"),
        "seconds": m.get("runtime", {}).get("seconds"),
        "tok_s": m.get("runtime", {}).get("tokens_per_second"),
        "ema": ema if ema.get("enabled") else None,
        "emb_init": emb if emb.get("enabled") else None,
        "params": m.get("params", {}).get("total"),
        "git_commit": m.get("run_info", {}).get("git_commit"),
        "threads": m.get("run_info", {}).get("threads"),
        "steps": m.get("training", {}).get("steps"),
        "lr": m.get("training", {}).get("max_learning_rate"),
        "grad_clip": m.get("training", {}).get("grad_clip"),
        "warmup": m.get("training", {}).get("warmup_steps"),
        "wd": m.get("training", {}).get("weight_decay"),
        "eval_batches": m.get("training", {}).get("eval_batches"),
        "batch": m.get("training", {}).get("batch_size"),
        "seq": m.get("training", {}).get("seq_len"),
    }


def load_fullval_path(p):
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        j = json.load(f)
    return {
        "loss": j.get("loss"),
        "acc": j.get("accuracy"),
        "top5": j.get("top5_accuracy"),
        "top10": j.get("top10_accuracy"),
        "mrr": j.get("mrr"),
        "bpb": j.get("bits_per_byte"),
        "ece": j.get("ece"),
        "ctx": j.get("context_gain"),
        "seconds": j.get("seconds"),
    }


def load_exp(exp_dir, seeds, prefix, fullval_subdir):
    rows = {}
    for s in seeds:
        mp = os.path.join(exp_dir, f"seed_{s}", f"{prefix}_s{s}.llmw.metrics.json")
        m = load_metrics_path(mp)
        if m is None:
            continue
        fp = os.path.join(OUT, fullval_subdir, f"seed_{s}.json")
        rows[s] = {"metrics": m, "fullval": load_fullval_path(fp), "metrics_path": mp}
    return rows


def summarize(rows, key_fn, field):
    return mean_std([key_fn(r)[field] for r in rows.values() if key_fn(r) is not None and key_fn(r).get(field) is not None])


def summarize_val(rows, field):
    return mean_std([r["metrics"].get(field) for r in rows.values()])


def summarize_fv(rows, field):
    return mean_std([r["fullval"].get(field) for r in rows.values() if r["fullval"] is not None])


REF = load_exp(os.path.join(REPO, "results", "reference_5seeds", "qwen4"), [1234, 1235, 1236, 1237, 1238], "qwen4", "fullval_ref")
# fullval_ref lives in this experiment dir, not in reference_5seeds
for s in REF:
    fp = os.path.join(OUT, "fullval_ref", f"seed_{s}.json")
    REF[s]["fullval"] = load_fullval_path(fp)

EXPS = {}
for exp, suffix in [
    ("104_q4_ppmi", "ppmi"),
    ("104_q4_ppmi_ema", "ppmi_ema"),
    ("104_q4_ema", "ema"),
]:
    d = os.path.join(ROOT, exp)
    if os.path.isdir(d):
        EXPS[exp] = load_exp(d, [1234, 1235, 1236, 1237, 1238], exp, "fullval_" + suffix)

out = {"ref_qwen4": {str(s): {"metrics": r["metrics"], "fullval": r["fullval"]} for s, r in REF.items()}, "experiments": {}}
print("qwen4 ref: n=%d val=%s fullval=%s" % (
    len(REF),
    summarize_val(REF, "val"),
    summarize_fv(REF, "loss")))
for exp, rows in EXPS.items():
    sm = {
        "val": summarize_val(rows, "val"),
        "acc": summarize_val(rows, "acc"),
        "top5": summarize_val(rows, "top5"),
        "mrr": summarize_val(rows, "mrr"),
        "bpb": summarize_val(rows, "bpb"),
        "ece": summarize_val(rows, "ece"),
        "seconds": summarize_val(rows, "seconds"),
        "tok_s": summarize_val(rows, "tok_s"),
        "fullval_loss": summarize_fv(rows, "loss"),
        "fullval_acc": summarize_fv(rows, "acc"),
        "fullval_top5": summarize_fv(rows, "top5"),
        "fullval_bpb": summarize_fv(rows, "bpb"),
        "seeds": sorted(rows.keys()),
    }
    out["experiments"][exp] = {"summary": sm, "rows": {str(s): {"metrics": r["metrics"], "fullval": r["fullval"]} for s, r in rows.items()}}
    print(exp, json.dumps(sm, ensure_ascii=False))
    for s in sorted(rows):
        r = rows[s]
        print("  seed %d val=%s acc=%s top5=%s bpb=%s fullval=%s" % (
            s, r["metrics"]["val"], r["metrics"]["acc"], r["metrics"]["top5"],
            r["metrics"]["bpb"], None if r["fullval"] is None else r["fullval"]["loss"]))
        if r["metrics"]["ema"]:
            print("    ema:", json.dumps(r["metrics"]["ema"], ensure_ascii=False))
        if r["metrics"]["emb_init"]:
            print("    emb_init:", json.dumps(r["metrics"]["emb_init"], ensure_ascii=False))

with open(os.path.join(OUT, "summary_analysis.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("written", os.path.join(OUT, "summary_analysis.json"))
