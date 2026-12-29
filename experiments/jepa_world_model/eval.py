"""Evaluation: linear probes, latent prediction / open-loop rollout,
representation diagnostics, and latent-MPC planning (latent-cost and probe-cost)."""
import time

import numpy as np
import torch
import torch.nn.functional as F

import models as M
import world
from world import GridWorld, ACTION_DELTAS


# ----------------------------------------------------------------------------
# Ridge probe helpers (numpy fit/predict, torch apply for planning)
# ----------------------------------------------------------------------------

def fit_ridge(X, Y, alpha=1.0):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std
    Xa = np.concatenate([Xs, np.ones((Xs.shape[0], 1), dtype=np.float64)], axis=1)
    reg = alpha * np.eye(Xa.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)
    return {"mean": mean, "std": std, "W": W, "alpha": float(alpha)}


def predict_ridge(probe, X):
    X = np.asarray(X, dtype=np.float64)
    Xs = (X - probe["mean"]) / probe["std"]
    Xa = np.concatenate([Xs, np.ones((Xs.shape[0], 1), dtype=np.float64)], axis=1)
    return Xa @ probe["W"]


class ProbeTorch:
    """Apply the (agent row, col) outputs of a numpy ridge probe inside torch."""

    def __init__(self, probe):
        self.mean = torch.tensor(probe["mean"], dtype=torch.float32)
        self.std = torch.tensor(probe["std"], dtype=torch.float32)
        W = probe["W"]
        d = W.shape[0] - 1
        self.W_pos = torch.tensor(W[:d, :2], dtype=torch.float32)
        self.b_pos = torch.tensor(W[d, :2], dtype=torch.float32)

    def predict_pos(self, z):
        zs = (z - self.mean) / self.std
        return zs @ self.W_pos + self.b_pos


def dataset_targets(ds):
    """(N, T+1, 5): agent_row, agent_col, goal_row, goal_col, manhattan_dist."""
    agent = ds["agent_pos"].astype(np.float64)
    goal = np.broadcast_to(ds["goal_pos"][:, None, :].astype(np.float64), agent.shape)
    dist = np.abs(agent - goal).sum(axis=-1)
    return np.concatenate([agent, goal, dist[..., None]], axis=-1)


def _cell_accuracy(pred, true):
    pr = np.clip(np.rint(pred[:, 0]), 0, world.H - 1)
    pc = np.clip(np.rint(pred[:, 1]), 0, world.H - 1)
    return float(np.mean((pr == true[:, 0]) & (pc == true[:, 1])))


def probe_metrics(probe, Z_eval, Y_eval):
    pred = predict_ridge(probe, Z_eval)
    Y = np.asarray(Y_eval, dtype=np.float64)
    r2 = []
    for j in range(Y.shape[1]):
        ss_res = float(((Y[:, j] - pred[:, j]) ** 2).sum())
        ss_tot = float(((Y[:, j] - Y[:, j].mean()) ** 2).sum())
        r2.append(1.0 - ss_res / max(ss_tot, 1e-12))
    mae = np.abs(pred - Y).mean(axis=0)
    return {
        "probe_r2_agent_row": r2[0],
        "probe_r2_agent_col": r2[1],
        "probe_r2_goal_row": r2[2],
        "probe_r2_goal_col": r2[3],
        "probe_r2_dist": r2[4],
        "probe_r2_agent_pos": 0.5 * (r2[0] + r2[1]),
        "probe_r2_goal_pos": 0.5 * (r2[2] + r2[3]),
        "probe_mae_agent_pos": float(0.5 * (mae[0] + mae[1])),
        "probe_mae_goal_pos": float(0.5 * (mae[2] + mae[3])),
        "probe_mae_dist": float(mae[4]),
        "probe_acc_agent_cell": _cell_accuracy(pred[:, 0:2], Y[:, 0:2]),
        "probe_acc_goal_cell": _cell_accuracy(pred[:, 2:4], Y[:, 2:4]),
    }


# ----------------------------------------------------------------------------
# Latent metrics / diagnostics
# ----------------------------------------------------------------------------

def encode_states(model, obs, which="online", batch_size=8192):
    model.eval()
    obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, obs_t.shape[0], batch_size):
            xb = obs_t[i:i + batch_size]
            if which == "target":
                z = model.encode_target(xb)
            else:
                z = model.encode_online(xb)
            out.append(z.cpu().numpy())
    return np.concatenate(out, axis=0)


def np_cos(p, t):
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    num = (p * t).sum(axis=-1)
    den = np.linalg.norm(p, axis=-1) * np.linalg.norm(t, axis=-1) + 1e-8
    return float((num / den).mean())


def np_norm_mse(p, t):
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    num = ((p - t) ** 2).sum(axis=-1)
    den = (p ** 2).sum(axis=-1) + (t ** 2).sum(axis=-1) + 1e-8
    return float((num / den).mean())


def repr_diagnostics(z, seed=0):
    z = np.asarray(z, dtype=np.float64)
    std_dim = z.std(axis=0)
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + 1e-12)
    erank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    rng = np.random.default_rng(int(seed))
    n_sub = min(2000, z.shape[0])
    idx = rng.choice(z.shape[0], size=n_sub, replace=False)
    zs = z[idx]
    zs = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-12)
    C = zs @ zs.T
    mean_pair_cos = float((C.sum() - n_sub) / (n_sub * (n_sub - 1)))
    return {
        "std_mean": float(std_dim.mean()),
        "std_min": float(std_dim.min()),
        "std_max": float(std_dim.max()),
        "erank": erank,
        "erank_norm": float(erank / z.shape[1]),
        "mean_pair_cosine": mean_pair_cos,
        "latent_norm_mean": float(np.linalg.norm(z, axis=1).mean()),
    }


def evaluate_representation(model, train_ds, eval_ds, seed=0, probe_alpha=1.0):
    torch.manual_seed(int(seed))
    obs_dim = eval_ds["obs"].shape[-1]
    T = int(eval_ds["T"])
    N_eval = int(eval_ds["obs"].shape[0])
    d = int(model.d)

    Y_tr = dataset_targets(train_ds)
    Y_ev = dataset_targets(eval_ds)
    z_tr = encode_states(model, train_ds["obs"].reshape(-1, obs_dim), which="online")
    z_ev = encode_states(model, eval_ds["obs"].reshape(-1, obs_dim), which="online").reshape(N_eval, T + 1, d)
    is_jepa = model.target_encoder is not None
    if is_jepa:
        z_ev_tgt = encode_states(model, eval_ds["obs"].reshape(-1, obs_dim), which="target").reshape(N_eval, T + 1, d)
    else:
        z_ev_tgt = z_ev

    # ---- linear probes (fit on train latents, evaluate on eval latents)
    probe = fit_ridge(z_tr, Y_tr.reshape(-1, 5), alpha=probe_alpha)
    pm = probe_metrics(probe, z_ev.reshape(-1, d), Y_ev.reshape(-1, 5))

    # ---- representation diagnostics
    repr_diag = repr_diagnostics(z_ev.reshape(-1, d), seed=seed)
    if is_jepa:
        repr_diag_target = repr_diagnostics(z_ev_tgt.reshape(-1, d), seed=seed)
        for k, v in repr_diag_target.items():
            repr_diag["target_" + k] = v

    # ---- teacher-forced 1-step latent prediction over all eval transitions
    z_eval_t = torch.from_numpy(z_ev).float()
    z_tgt_t = torch.from_numpy(z_ev_tgt).float()
    act_t = torch.from_numpy(eval_ds["actions"]).long()
    with torch.no_grad():
        zt = z_eval_t[:, :-1].reshape(-1, d)
        aoh = M.action_onehot(act_t.reshape(-1))
        p = model.predictor(zt, aoh).numpy()
    tgt_next = z_tgt_t[:, 1:].reshape(-1, d).numpy()
    onl_next = z_eval_t[:, 1:].reshape(-1, d).numpy()
    one_step = {
        "cos_target": np_cos(p, tgt_next),
        "norm_mse_target": np_norm_mse(p, tgt_next),
        "cos_online": np_cos(p, onl_next),
        "norm_mse_online": np_norm_mse(p, onl_next),
        "l2_target": float(np.linalg.norm(p - tgt_next, axis=-1).mean()),
    }

    # ---- open-loop rollout k = 1..8 from t=0 of every eval episode
    Kmax = min(8, T)
    agent_true = eval_ds["agent_pos"].astype(np.float64)
    rollout = {}
    with torch.no_grad():
        z_roll = z_eval_t[:, 0]
        for k in range(1, Kmax + 1):
            aoh_k = M.action_onehot(act_t[:, k - 1])
            z_roll = model.predictor(z_roll, aoh_k)
            zr = z_roll.numpy()
            zt_k = z_tgt_t[:, k].numpy()
            zo_k = z_eval_t[:, k].numpy()
            pred_pos = predict_ridge(probe, zr)[:, :2]
            true_pos = agent_true[:, k]
            pos_l2 = float(np.linalg.norm(pred_pos - true_pos, axis=1).mean())
            pos_l1 = float(np.abs(pred_pos - true_pos).sum(axis=1).mean())
            if k in (1, 2, 4, 8):
                rollout[f"k{k}"] = {
                    "cos": np_cos(zr, zt_k),
                    "norm_mse": np_norm_mse(zr, zt_k),
                    "cos_online": np_cos(zr, zo_k),
                    "norm_mse_online": np_norm_mse(zr, zo_k),
                    "pos_l2": pos_l2,
                    "pos_l1": pos_l1,
                }

    return {
        "probes": pm,
        "probe": probe,
        "one_step": one_step,
        "rollout": rollout,
        "repr": repr_diag,
    }


# ----------------------------------------------------------------------------
# Planning: latent random-shooting / CEM MPC
# ----------------------------------------------------------------------------

@torch.no_grad()
def cem_plan_action(model, z, z_goal, goal_rc, probe_t, mode, plan_cfg, gen):
    """CEM over action sequences of length H. Returns (first_action, best_cost).

    mode == 'latent': per-step cost d_h = ||z_hat_h - z_goal||^2
    mode == 'probe' : per-step cost d_h = |pred_row - goal_row| + |pred_col - goal_col|
                      where (goal_row, goal_col) is the probe prediction for the goal obs
    Sequence cost = mean_h d_h + 0.5 * d_H (aggregation controled by plan_cfg['cost_agg'],
    'mean_final' default, or 'final')."""
    R = int(plan_cfg["R"])
    H = int(plan_cfg["H"])
    iters = int(plan_cfg["iters"])
    elite = int(plan_cfg["elite"])
    smoothing = float(plan_cfg.get("smoothing", 0.02))
    cost_agg = plan_cfg.get("cost_agg", "mean_final")
    d = z.shape[-1]
    best_cost = float("inf")
    best_seq = None
    probs = None
    for it in range(iters):
        if probs is None:
            seq = torch.randint(0, M.N_ACTIONS, (R, H), generator=gen)
        else:
            cols = [torch.multinomial(probs[h], R, replacement=True, generator=gen) for h in range(H)]
            seq = torch.stack(cols, dim=1)
        zc = z.unsqueeze(0).expand(R, d)
        dists = []
        for h in range(H):
            aoh = F.one_hot(seq[:, h], num_classes=M.N_ACTIONS).float()
            zc = model.predictor(zc, aoh)
            if mode == "latent":
                dists.append(((zc - z_goal.unsqueeze(0)) ** 2).sum(dim=-1))
            elif mode == "probe":
                pos = probe_t.predict_pos(zc)
                dists.append((pos[:, 0] - goal_rc[0]).abs() + (pos[:, 1] - goal_rc[1]).abs())
            else:
                raise ValueError(mode)
        D = torch.stack(dists, dim=0)  # (H, R)
        if cost_agg == "final":
            cost = D[-1]
        elif cost_agg == "mean_final":
            cost = D.mean(dim=0) + 0.5 * D[-1]
        elif cost_agg == "mean":
            cost = D.mean(dim=0)
        else:
            raise ValueError(cost_agg)
        min_idx = int(torch.argmin(cost).item())
        min_cost = float(cost[min_idx].item())
        if min_cost < best_cost:
            best_cost = min_cost
            best_seq = seq[min_idx].clone()
        e_idx = torch.topk(cost, k=min(elite, R), largest=False).indices
        e_seq = seq[e_idx]
        probs = torch.zeros(H, M.N_ACTIONS)
        for h in range(H):
            counts = torch.bincount(e_seq[:, h], minlength=M.N_ACTIONS).float() / float(e_seq.shape[0])
            probs[h] = (1.0 - smoothing) * counts + smoothing / float(M.N_ACTIONS)
    return int(best_seq[0].item()), best_cost


def run_planning(model, probe, episodes, distractor, mode, plan_cfg, seed=4242):
    """Receding-horizon latent MPC on held-out planning episodes."""
    model.eval()
    probe_t = ProbeTorch(probe)
    env = GridWorld(distractor=distractor, layout_idx=0)
    t0 = time.perf_counter()
    successes, steps_list, final_dists = [], [], []
    per_episode = []
    for i, ep in enumerate(episodes):
        goal = tuple(ep["goal"])
        start = tuple(ep["start"])
        layout_idx = int(ep["layout_idx"])
        limit = int(ep["limit"])
        ep_seed = int(seed) + i * 1009
        env.reset(layout_idx=layout_idx, start=start, goal=goal, seed=ep_seed)
        obs = env.get_obs()
        goal_obs = env.goal_obs()
        with torch.no_grad():
            g_t = torch.from_numpy(goal_obs).float().unsqueeze(0)
            z_goal = model.encode_target(g_t)[0]
            z_goal_online = model.encode_online(g_t)[0]
            gp = probe_t.predict_pos(z_goal_online.unsqueeze(0))[0]
        gen = torch.Generator()
        gen.manual_seed(ep_seed + 77777)
        # probe-cost compares the predicted position against the probe's own goal prediction
        goal_rc = (float(gp[0].item()), float(gp[1].item()))
        success = False
        used_steps = limit
        ep_t0 = time.perf_counter()
        for step in range(limit):
            with torch.no_grad():
                z = model.encode_online(torch.from_numpy(obs).float().unsqueeze(0))[0]
            a, _ = cem_plan_action(model, z, z_goal, goal_rc, probe_t, mode, plan_cfg, gen)
            obs, done = env.step(a)
            if done:
                success = True
                used_steps = step + 1
                break
        fd = abs(env.agent[0] - goal[0]) + abs(env.agent[1] - goal[1])
        ep_time = time.perf_counter() - ep_t0
        successes.append(1.0 if success else 0.0)
        steps_list.append(float(used_steps))
        final_dists.append(float(fd))
        per_episode.append({
            "success": bool(success),
            "steps": int(used_steps),
            "final_dist": int(fd),
            "shortest": int(ep["shortest"]),
            "limit": limit,
            "time_sec": float(ep_time),
        })
    elapsed = float(time.perf_counter() - t0)
    succ = np.array(successes)
    steps = np.array(steps_list)
    succ_steps = steps[succ > 0.5]
    return {
        "success_rate": float(succ.mean()),
        "mean_steps": float(steps.mean()),
        "mean_steps_success": float(succ_steps.mean()) if succ_steps.size > 0 else None,
        "mean_final_dist": float(np.mean(final_dists)),
        "time_sec": elapsed,
        "ms_per_episode": float(1000.0 * elapsed / max(len(episodes), 1)),
        "n_episodes": int(len(episodes)),
        "per_episode": per_episode,
    }


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------

def run_random_policy(episodes, distractor=False, n_trials=10, seed=0):
    rng = np.random.default_rng(int(seed))
    env = GridWorld(distractor=distractor, layout_idx=0)
    t0 = time.perf_counter()
    all_succ, all_steps, all_fd = [], [], []
    for ep in episodes:
        for _ in range(n_trials):
            env.reset(layout_idx=ep["layout_idx"], start=ep["start"], goal=ep["goal"],
                      seed=int(rng.integers(2**31 - 1)))
            ok = False
            st = int(ep["limit"])
            for s in range(int(ep["limit"])):
                a = int(rng.integers(M.N_ACTIONS))
                _, done = env.step(a)
                if done:
                    ok = True
                    st = s + 1
                    break
            fd = abs(env.agent[0] - ep["goal"][0]) + abs(env.agent[1] - ep["goal"][1])
            all_succ.append(1.0 if ok else 0.0)
            all_steps.append(float(st))
            all_fd.append(float(fd))
    elapsed = float(time.perf_counter() - t0)
    return {
        "success_rate": float(np.mean(all_succ)),
        "mean_steps": float(np.mean(all_steps)),
        "mean_steps_success": float(np.mean([s for s, ok in zip(all_steps, all_succ) if ok > 0.5])) if any(all_succ) else None,
        "mean_final_dist": float(np.mean(all_fd)),
        "time_sec": elapsed,
        "ms_per_episode": float(1000.0 * elapsed / max(len(episodes) * n_trials, 1)),
        "n_episodes": int(len(episodes)),
        "n_trials": int(n_trials),
    }


def oracle_metrics(episodes):
    steps = np.array([ep["shortest"] for ep in episodes], dtype=np.float64)
    return {
        "success_rate": 1.0,
        "mean_steps": float(steps.mean()),
        "mean_steps_success": float(steps.mean()),
        "mean_final_dist": 0.0,
        "time_sec": 0.0,
        "ms_per_episode": 0.0,
        "n_episodes": int(len(episodes)),
    }
