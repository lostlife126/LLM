import json
import math
import os
import sys

BASE = r"C:\Users\User\source\repos\LLM\results\tessera_progress"
EXP_DIR = os.path.join(BASE, "110_d14_hier_softmax")


def load_seed(exp, seed):
    path = os.path.join(
        BASE, exp, "seed_%d" % seed, "%s_s%d.llmw.metrics.json" % (exp, seed)
    )
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    vh = d.get("validation_history", [])
    last = vh[-1] if vh else {}
    q = d.get("quality", {})
    loss = d.get("loss", {})
    rt = d.get("runtime", {})
    hier = d.get("hier", {})
    params = d.get("params", {})
    return {
        "seed": seed,
        "val_loss": loss.get("validation_final"),
        "train_final": loss.get("train_final"),
        "train_first": loss.get("train_first"),
        "acc": q.get("final_validation_accuracy"),
        "top5": q.get("validation_top5_accuracy"),
        "bpb": q.get("validation_bits_per_byte"),
        "ece": q.get("validation_ece"),
        "entropy": q.get("final_validation_prediction_entropy"),
        "head_time_share": hier.get("head_time_share"),
        "empty_fraction": hier.get("empty_probability_fraction"),
        "extra_parameters": hier.get("extra_parameters"),
        "params_total": params.get("total"),
        "seconds": rt.get("seconds"),
        "tokens_per_second": rt.get("tokens_per_second"),
        "best_step": loss.get("validation_best_step"),
        "model": d.get("model"),
    }


def stats(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    mean = sum(vals) / len(vals)
    if len(vals) > 1:
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {"mean": mean, "std": std, "n": len(vals)}


def summarize_exp(name, seeds):
    rows = []
    for s in seeds:
        r = load_seed(name, s)
        if r is not None:
            rows.append(r)
    if not rows:
        return None
    out = {"experiment": name, "seeds": rows}
    for key in [
        "val_loss",
        "train_final",
        "acc",
        "top5",
        "bpb",
        "ece",
        "entropy",
        "head_time_share",
        "empty_fraction",
        "params_total",
        "extra_parameters",
        "seconds",
        "tokens_per_second",
    ]:
        st = stats([r.get(key) for r in rows])
        if st is not None:
            out[key] = st
    return out


def main():
    os.makedirs(EXP_DIR, exist_ok=True)
    seeds = [1234, 1235]
    baseline = summarize_exp("28_budget_4l_wide_hd64", [1234, 1235])
    baseline5 = summarize_exp("28_budget_4l_wide_hd64", [1234, 1235, 1236, 1237, 1238])
    hier71 = summarize_exp("71_hierarchical_softmax_spectral", [1234, 1235])
    exps = {}
    for name in [
        "110_d14_hier_learn_rand",
        "110_d14_hier_learn_proto",
        "110_d14_ctrl_ffn571",
    ]:
        res = summarize_exp(name, seeds)
        if res is not None:
            exps[name] = res
            out = os.path.join(EXP_DIR, "summary_%s.json" % name)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
    b_mean = baseline["val_loss"]["mean"] if baseline else 3.39141
    b2_mean = 3.39141
    h71_mean = hier71["val_loss"]["mean"] if hier71 else 5.28662
    all_out = {
        "baseline_28_4l_seeds_1234_1235": baseline,
        "baseline_28_4l_5seeds": baseline5,
        "hier71_seeds_1234_1235": hier71,
        "experiments": exps,
        "deltas": {},
    }
    for name, res in exps.items():
        d1 = res["val_loss"]["mean"] - b2_mean
        d2 = res["val_loss"]["mean"] - h71_mean
        all_out["deltas"][name] = {
            "vs_28_4l_2seed": d1,
            "vs_28_4l_5seed": (res["val_loss"]["mean"] - baseline5["val_loss"]["mean"])
            if baseline5
            else None,
            "vs_71": d2,
        }
    with open(os.path.join(EXP_DIR, "summary_all.json"), "w", encoding="utf-8") as f:
        json.dump(all_out, f, ensure_ascii=False, indent=2)

    def show(label, res):
        if not res:
            print(label, "MISSING")
            return
        vl = res["val_loss"]
        acc = res.get("acc", {})
        top5 = res.get("top5", {})
        bpb = res.get("bpb", {})
        hts = res.get("head_time_share", {})
        print(
            "%-30s n=%d val=%.5f+-%.5f acc=%.4f top5=%.4f bpb=%.4f head=%.4f params=%s extra=%s"
            % (
                label,
                vl["n"],
                vl["mean"],
                vl["std"],
                acc.get("mean", float("nan")),
                top5.get("mean", float("nan")),
                bpb.get("mean", float("nan")),
                hts.get("mean", 0.0),
                res.get("params_total", {}).get("mean", "?"),
                res.get("extra_parameters", {}).get("mean", "?"),
            )
        )
        for r in res["seeds"]:
            print(
                "   seed %d: val=%.5f train_final=%.5f acc=%.4f top5=%.4f bpb=%.4f "
                "head=%.4f empty=%.4f sec=%.1f tok/s=%.1f"
                % (
                    r["seed"],
                    r["val_loss"],
                    r["train_final"],
                    r["acc"],
                    r["top5"],
                    r["bpb"],
                    r["head_time_share"] or 0.0,
                    r["empty_fraction"] or 0.0,
                    r["seconds"] or 0.0,
                    r["tokens_per_second"] or 0.0,
                )
            )

    show("28_4l (2 seeds)", baseline)
    show("28_4l (5 seeds)", baseline5)
    show("71 (2 seeds)", hier71)
    for name, res in exps.items():
        show(name, res)
        delta = all_out["deltas"][name]
        print(
            "   delta vs 28_4l(2s)=%+.5f vs 71=%+.5f"
            % (delta["vs_28_4l_2seed"], delta["vs_71"])
        )


if __name__ == "__main__":
    main()
