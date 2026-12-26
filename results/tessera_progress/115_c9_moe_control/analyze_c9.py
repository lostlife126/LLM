#!/usr/bin/env python3
"""C9: matched MoE controls (115_c9_moe_control + optional top3) vs
53_anti_experts vs 28_4l.

Reads metrics.json for seeds 1234/1235 of the experiments and writes
summary_screening.json next to this script. Protocol metric is
loss.validation_final (as in the 53 report); std is sample std (ddof=1).
"""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.abspath(__file__))
PROGRESS = os.path.dirname(ROOT)
SEEDS = [1234, 1235]

EXPERIMENTS = {
    "c9_control_top2": (
        "115_c9_moe_control",
        "tessera_4l_wide_hd64_anti:n_routed_experts=3,top_k_experts=2,"
        "n_shared_experts=1,n_anti_experts=0,anti_top_k_experts=0,"
        "moe_anti_scale=1.0",
    ),
    "c9_control_top3": (
        "115_c9_moe_control_top3",
        "tessera_4l_wide_hd64_anti:n_routed_experts=3,top_k_experts=3,"
        "n_shared_experts=1,n_anti_experts=0,anti_top_k_experts=0,"
        "moe_anti_scale=1.0",
    ),
    "53_anti": (
        "53_anti_experts",
        "tessera_4l_wide_hd64_anti",
    ),
    "28_4l": (
        "28_budget_4l_wide_hd64",
        "tessera_4l_wide_hd64",
    ),
}


def load_seed(exp_dir, seed):
    base = os.path.join(
        PROGRESS, exp_dir, f"seed_{seed}", f"{exp_dir}_s{seed}.llmw.metrics.json"
    )
    with open(base, "r", encoding="utf-8") as f:
        j = json.load(f)
    pg = j.get("parameter_groups", [])
    names = [g.get("name", "") for g in pg] if isinstance(pg, list) else []
    anti_groups = [n for n in names if "anti" in n.lower()]
    return {
        "loss": j["loss"]["validation_final"],
        "validation_best": j["loss"]["validation_best"],
        "validation_best_step": j["loss"]["validation_best_step"],
        "ppl": j["loss"]["validation_final_perplexity"],
        "acc": j["quality"]["final_validation_accuracy"],
        "top5": j["quality"]["validation_top5_accuracy"],
        "bpb": j["quality"]["validation_bits_per_byte"],
        "mrr": j["quality"]["validation_mrr"],
        "grad": j["dynamics"]["grad_norm_mean"],
        "grad_max": j["dynamics"]["grad_norm_max"],
        "clip": j["dynamics"]["grad_clip_events"],
        "upd": j["dynamics"]["update_ratio_mean"],
        "ctx": j["dynamics"]["validation_context_gain"],
        "sec": j["runtime"]["seconds"],
        "params": j["params"]["total"],
        "model": j["model"],
        "anti_parameter_groups": anti_groups,
    }


def mean_std(vals):
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


result = {"seeds": SEEDS, "experiments": {}}
for key, (exp_dir, preset) in EXPERIMENTS.items():
    if not os.path.isdir(os.path.join(PROGRESS, exp_dir)):
        continue
    seeds = {}
    for s in SEEDS:
        try:
            seeds[str(s)] = load_seed(exp_dir, s)
        except FileNotFoundError:
            continue
    if len(seeds) != len(SEEDS):
        continue
    losses = [seeds[str(s)]["loss"] for s in SEEDS]
    ms = mean_std(losses)
    result["experiments"][key] = {
        "exp": exp_dir,
        "preset": preset,
        "seeds": seeds,
        "mean": ms["mean"],
        "std": ms["std"],
    }

keys = list(result["experiments"].keys())
deltas = {k: {} for k in keys}
for key in keys:
    others = [k for k in keys if k != key]
    for other in others:
        entry = {}
        for s in SEEDS:
            ss = str(s)
            entry[ss] = (
                result["experiments"][key]["seeds"][ss]["loss"]
                - result["experiments"][other]["seeds"][ss]["loss"]
            )
        entry["mean"] = (
            result["experiments"][key]["mean"]
            - result["experiments"][other]["mean"]
        )
        deltas[key][f"minus_{other}"] = entry
result["deltas"] = deltas

out = os.path.join(ROOT, "summary_screening.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(deltas, indent=2))
print(f"wrote {out}")
