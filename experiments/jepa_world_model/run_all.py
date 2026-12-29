"""Run all experiments for 123_jepa_world_model.

Usage (from repo root):
  python experiments/jepa_world_model/run_all.py --out results/tessera_progress/123_jepa_world_model
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import world  # noqa: E402
import eval as ev  # noqa: E402
import train as tr  # noqa: E402


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    return obj


class Logger:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def get_experiment_configs(quick=False):
    # Recon-WM uses MSE reconstruction with a linear decoder output (mse_linear) and
    # lam_pred=0.1; see DECOMP/report notes: sigmoid+MSE on sparse one-hot observations
    # gets stuck at the marginal prior and reconstructs only static walls.
    recon_cfg = {"model_type": "recon", "use_vicreg": False, "k_steps": 1,
                 "recon_loss": "mse_linear", "lam_pred": 0.1}
    clean = [
        {"name": "jepa", "model_type": "jepa", "use_vicreg": True, "k_steps": 1},
        {"name": "recon", **recon_cfg},
        {"name": "jepa_novicreg", "model_type": "jepa", "use_vicreg": False, "k_steps": 1},
        {"name": "jepa_k2", "model_type": "jepa", "use_vicreg": True, "k_steps": 2},
    ]
    distractor = [
        {"name": "jepa", "model_type": "jepa", "use_vicreg": True, "k_steps": 1},
        {"name": "recon", **recon_cfg},
    ]
    if quick:
        clean = [clean[0], clean[1], clean[2]]
        distractor = [distractor[0], distractor[1]]
    return {"clean": clean, "distractor": distractor}


def flatten_scalars(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("per_episode", "history"):
                continue
            out.update(flatten_scalars(v, f"{prefix}{k}/"))
    elif isinstance(d, (int, float)):
        if d is not None:
            out[prefix.rstrip("/")] = float(d)
    return out


def aggregate(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    arr = np.array(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": mean, "std": std, "n": int(len(arr)), "values": vals}


def format_mean_std(d, key, digits=3, pct=False):
    if d is None or key not in d or d[key] is None:
        return "n/a"
    m = d[key]["mean"]
    s = d[key]["std"]
    if pct:
        return f"{100.0 * m:.1f}±{100.0 * s:.1f}%"
    return f"{m:.{digits}f}±{s:.{digits}f}"


def write_summary_txt(path, summary):
    lines = []
    lines.append("123_jepa_world_model — summary (mean±std over seeds)")
    lines.append("=" * 100)
    for env_name in ("clean", "distractor"):
        if env_name not in summary["results"]:
            continue
        res = summary["results"][env_name]
        lines.append("")
        lines.append(f"### ENV {env_name.upper()} (distractor={env_name == 'distractor'})")
        lines.append("")
        header = (f"{'model':<16}{'agent R2':>16}{'goal R2':>16}{'dist R2':>16}"
                  f"{'cell acc':>16}{'1step cos':>16}{'1step nMSE':>16}")
        lines.append(header)
        lines.append("-" * len(header))
        for cfg_name, ag in res["models"].items():
            a = ag["aggregated"]
            lines.append(
                f"{cfg_name:<16}"
                f"{format_mean_std(a, 'probes/probe_r2_agent_pos'):>16}"
                f"{format_mean_std(a, 'probes/probe_r2_goal_pos'):>16}"
                f"{format_mean_std(a, 'probes/probe_r2_dist'):>16}"
                f"{format_mean_std(a, 'probes/probe_acc_agent_cell'):>16}"
                f"{format_mean_std(a, 'one_step/cos_target'):>16}"
                f"{format_mean_std(a, 'one_step/norm_mse_target'):>16}"
            )
        lines.append("")
        header2 = (f"{'model':<16}{'roll cos k1':>15}{'k2':>15}{'k4':>15}{'k8':>15}"
                   f"{'posL2 k4':>15}{'posL2 k8':>15}{'erank':>15}{'pair cos':>15}")
        lines.append(header2)
        lines.append("-" * len(header2))
        for cfg_name, ag in res["models"].items():
            a = ag["aggregated"]
            lines.append(
                f"{cfg_name:<16}"
                f"{format_mean_std(a, 'rollout/k1/cos', 3):>15}"
                f"{format_mean_std(a, 'rollout/k2/cos', 3):>15}"
                f"{format_mean_std(a, 'rollout/k4/cos', 3):>15}"
                f"{format_mean_std(a, 'rollout/k8/cos', 3):>15}"
                f"{format_mean_std(a, 'rollout/k4/pos_l2', 3):>15}"
                f"{format_mean_std(a, 'rollout/k8/pos_l2', 3):>15}"
                f"{format_mean_std(a, 'repr/erank', 2):>15}"
                f"{format_mean_std(a, 'repr/mean_pair_cosine', 3):>15}"
            )
        lines.append("")
        header3 = (f"{'model / planner':<28}{'success':>16}{'steps(all)':>16}{'steps(ok)':>16}"
                   f"{'final dist':>16}{'ms/ep':>12}")
        lines.append(header3)
        lines.append("-" * len(header3))
        base = summary["baselines"][env_name]
        lines.append(f"{'oracle_bfs':<28}{'100.0%':>16}"
                     f"{base['oracle']['mean_steps']:>16.2f}"
                     f"{base['oracle']['mean_steps']:>16.2f}"
                     f"{0.0:>16.2f}{0.0:>12.1f}")
        rnd = base["random"]
        lines.append(f"{'random_policy':<28}{base['random']['success_rate'] * 100:>15.1f}%"
                     f"{rnd['mean_steps']:>16.2f}"
                     f"{rnd['mean_steps_success'] if rnd['mean_steps_success'] is not None else float('nan'):>16.2f}"
                     f"{rnd['mean_final_dist']:>16.2f}{rnd['ms_per_episode']:>12.2f}")
        for cfg_name, ag in res["models"].items():
            for mode, label in (("latent", "latent-cost"), ("probe", "probe-cost")):
                a = ag["aggregated"]
                ms = a.get("planning_" + mode + "/mean_steps_success")
                ms_s = f"{ms['mean']:.2f}" if ms else "n/a"
                lines.append(
                    f"{cfg_name + ' / ' + label:<28}"
                    f"{format_mean_std(a, 'planning_' + mode + '/success_rate', 1, pct=True):>16}"
                    f"{format_mean_std(a, 'planning_' + mode + '/mean_steps', 2):>16}"
                    f"{ms_s:>16}"
                    f"{format_mean_std(a, 'planning_' + mode + '/mean_final_dist', 2):>16}"
                    f"{format_mean_std(a, 'planning_' + mode + '/ms_per_episode', 1):>12}"
                )
        lines.append("")
        lines.append("Training time (s): " + ", ".join(
            f"{k}={format_mean_std(v['aggregated'], 'train_time_sec', 1)}"
            for k, v in res["models"].items()))
        lines.append("")
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tessera_progress/123_jepa_world_model")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--train-episodes", type=int, default=4000)
    ap.add_argument("--eval-episodes", type=int, default=500)
    ap.add_argument("--plan-episodes", type=int, default=120)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--plan-R", type=int, default=128)
    ap.add_argument("--plan-H", type=int, default=6)
    ap.add_argument("--plan-iters", type=int, default=2)
    ap.add_argument("--plan-elite", type=int, default=16)
    ap.add_argument("--plan-cost-agg", default="mean_final",
                    choices=["final", "mean_final", "mean"])
    ap.add_argument("--data-seed", type=int, default=1234)
    ap.add_argument("--plan-seed", type=int, default=4242)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.steps = min(args.steps, 60)
        args.train_episodes = min(args.train_episodes, 32)
        args.eval_episodes = min(args.eval_episodes, 8)
        args.plan_episodes = min(args.plan_episodes, 4)
        args.seeds = [0]
        args.plan_R = min(args.plan_R, 16)
        args.plan_H = min(args.plan_H, 3)
        args.plan_iters = 1
        args.plan_elite = 4

    torch.set_num_threads(int(args.threads))
    out_dir = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    log = Logger(os.path.join(out_dir, "logs", "run_all.log"))
    log(f"[run_all] args={vars(args)}")
    log(f"[run_all] torch={torch.__version__} numpy={np.__version__} threads={torch.get_num_threads()}")

    # ------------------------------------------------------------------ data
    t0 = time.perf_counter()
    datasets = {}
    for env_name, distractor in (("clean", False), ("distractor", True)):
        train_ds = world.generate_dataset(args.train_episodes, T=24, seed=args.data_seed, distractor=distractor)
        eval_ds = world.generate_dataset(args.eval_episodes, T=24, seed=args.data_seed + 50000, distractor=distractor)
        datasets[env_name] = {"train": train_ds, "eval": eval_ds}
        log(f"[data] {env_name}: train obs={train_ds['obs'].shape} eval obs={eval_ds['obs'].shape} "
            f"obs_dim={world.obs_dim_of(distractor)}")
    plan_episodes = world.sample_planning_episodes(args.plan_episodes, seed=args.plan_seed)
    with open(os.path.join(out_dir, "planning_episodes.json"), "w", encoding="utf-8") as f:
        json.dump(to_jsonable(plan_episodes), f, indent=1)
    log(f"[data] planning episodes={len(plan_episodes)} mean_shortest="
        f"{np.mean([e['shortest'] for e in plan_episodes]):.2f} "
        f"mean_limit={np.mean([e['limit'] for e in plan_episodes]):.2f} (gen {time.perf_counter() - t0:.1f}s)")

    plan_cfg = {
        "R": args.plan_R, "H": args.plan_H, "iters": args.plan_iters,
        "elite": args.plan_elite, "smoothing": 0.02, "planner_seed": args.plan_seed,
        "cost_agg": args.plan_cost_agg,
    }

    # -------------------------------------------------------------- baselines
    baselines = {}
    for env_name, distractor in (("clean", False), ("distractor", True)):
        rnd = ev.run_random_policy(plan_episodes, distractor=distractor, n_trials=10, seed=args.plan_seed + 17)
        orc = ev.oracle_metrics(plan_episodes)
        baselines[env_name] = {"random": to_jsonable(rnd), "oracle": to_jsonable(orc)}
        log(f"[baseline] {env_name}: random success={rnd['success_rate']:.3f} steps={rnd['mean_steps']:.2f} "
            f"final_dist={rnd['mean_final_dist']:.2f}; oracle steps={orc['mean_steps']:.2f}")

    configs = get_experiment_configs(quick=args.quick)
    summary = {
        "experiment": "123_jepa_world_model",
        "args": to_jsonable(vars(args)),
        "plan_config": plan_cfg,
        "envs": {"clean": {"distractor": False, "obs_dim": world.obs_dim_of(False)},
                 "distractor": {"distractor": True, "obs_dim": world.obs_dim_of(True)}},
        "dataset": {
            "T": 24, "data_seed": args.data_seed,
            "train_episodes": args.train_episodes, "eval_episodes": args.eval_episodes,
            "train_transitions": args.train_episodes * 24,
            "eval_transitions": args.eval_episodes * 24,
            "plan_episodes": len(plan_episodes),
            "plan_mean_shortest": float(np.mean([e["shortest"] for e in plan_episodes])),
            "plan_mean_limit": float(np.mean([e["limit"] for e in plan_episodes])),
            "layouts": len(world.LAYOUTS),
        },
        "baselines": baselines,
        "results": {},
    }

    total_t0 = time.perf_counter()
    for env_name in ("clean", "distractor"):
        distractor = env_name == "distractor"
        train_ds = datasets[env_name]["train"]
        eval_ds = datasets[env_name]["eval"]
        summary["results"][env_name] = {"models": {}}
        for cfg in configs[env_name]:
            cfg_name = cfg["name"]
            per_seed_summaries = []
            for seed in args.seeds:
                run_t0 = time.perf_counter()
                tcfg = tr.TrainConfig(
                    model_type=cfg["model_type"],
                    d=args.d,
                    hidden=args.hidden,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    seed=int(seed),
                    k_steps=int(cfg["k_steps"]),
                    use_vicreg=bool(cfg["use_vicreg"]),
                    recon_loss=cfg.get("recon_loss", "mse_linear"),
                    lam_pred=float(cfg.get("lam_pred", 0.1)),
                )
                model, history, train_time = tr.train_model(train_ds, tcfg)
                rep = ev.evaluate_representation(model, train_ds, eval_ds, seed=int(seed))
                probe = rep.pop("probe")
                plan_latent = ev.run_planning(model, probe, plan_episodes, distractor, "latent",
                                              plan_cfg, seed=args.plan_seed)
                plan_probe = ev.run_planning(model, probe, plan_episodes, distractor, "probe",
                                             plan_cfg, seed=args.plan_seed)
                metrics = {
                    "probes": rep["probes"],
                    "one_step": rep["one_step"],
                    "rollout": rep["rollout"],
                    "repr": rep["repr"],
                    "planning_latent": plan_latent,
                    "planning_probe": plan_probe,
                    "train_time_sec": train_time,
                    "total_time_sec": time.perf_counter() - run_t0,
                }
                run_record = {
                    "env": env_name,
                    "config": cfg,
                    "train_config": asdict(tcfg),
                    "seed": int(seed),
                    "metrics": metrics,
                    "history": history,
                }
                run_path = os.path.join(out_dir, "runs", f"{env_name}_{cfg_name}_seed{seed}.json")
                with open(run_path, "w", encoding="utf-8") as f:
                    json.dump(to_jsonable(run_record), f, indent=1)

                compact = {k: v for k, v in metrics.items() if k not in ("planning_latent", "planning_probe")}
                compact["planning_latent"] = {k: v for k, v in plan_latent.items() if k != "per_episode"}
                compact["planning_probe"] = {k: v for k, v in plan_probe.items() if k != "per_episode"}
                per_seed_summaries.append(to_jsonable({"seed": int(seed), "metrics": compact}))
                log(f"[run] env={env_name} cfg={cfg_name} seed={seed} "
                    f"probe_agentR2={rep['probes']['probe_r2_agent_pos']:.3f} "
                    f"1step_cos={rep['one_step']['cos_target']:.3f} "
                    f"roll_k8_cos={rep['rollout']['k8']['cos']:.3f} "
                    f"erank={rep['repr']['erank']:.2f} "
                    f"plan_latent={plan_latent['success_rate']:.3f} "
                    f"plan_probe={plan_probe['success_rate']:.3f} "
                    f"train={train_time:.1f}s total={time.perf_counter() - run_t0:.1f}s")
            # aggregate over seeds
            flat_per_seed = [flatten_scalars(s["metrics"]) for s in per_seed_summaries]
            keys = sorted(set().union(*[set(f.keys()) for f in flat_per_seed])) if flat_per_seed else []
            aggregated = {}
            for k in keys:
                vals = [f.get(k) for f in flat_per_seed]
                agg = aggregate(vals)
                if agg is not None:
                    aggregated[k] = agg
            summary["results"][env_name]["models"][cfg_name] = {
                "config": cfg,
                "aggregated": aggregated,
                "per_seed": [
                    {
                        "seed": s["seed"],
                        "metrics": {
                            k: v for k, v in s["metrics"].items()
                            if k not in ("planning_latent", "planning_probe")
                        },
                        "planning_latent": {k: v for k, v in s["metrics"]["planning_latent"].items()},
                        "planning_probe": {k: v for k, v in s["metrics"]["planning_probe"].items()},
                    }
                    for s in per_seed_summaries
                ],
            }
    summary["total_wall_time_sec"] = float(time.perf_counter() - total_t0)

    with open(os.path.join(out_dir, "summary_all.json"), "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, indent=1)
    txt = write_summary_txt(os.path.join(out_dir, "summary.txt"), summary)
    log("")
    log(txt)
    log(f"[done] total wall time {summary['total_wall_time_sec']:.1f}s")
    log.close()


if __name__ == "__main__":
    main()
