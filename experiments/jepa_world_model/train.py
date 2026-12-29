"""Training loop for JEPA-WM / Recon-WM on GridWorld transition datasets."""
import math
import time
from dataclasses import dataclass, asdict, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

import models as M


@dataclass
class TrainConfig:
    model_type: str = "jepa"          # "jepa" or "recon"
    d: int = 64
    hidden: int = 128
    steps: int = 5000
    batch_size: int = 512
    lr: float = 1e-3
    lr_min: float = 1e-4
    wd: float = 1e-4
    grad_clip: float = 5.0
    ema_beta: float = 0.995
    k_steps: int = 1                  # multi-step rollout loss horizon (JEPA)
    use_vicreg: bool = True
    w_var: float = 1.0
    w_cov: float = 0.04
    vicreg_gamma: float = 1.0
    lam_pred: float = 1.0             # Recon-WM: weight of predictive loss
    recon_loss: str = "bce"           # Recon-WM reconstruction loss: "bce", "mse_sigmoid", "mse_linear"
    seed: int = 0
    log_every: int = 250


def _make_torch_dataset(ds):
    return {
        "obs": torch.from_numpy(ds["obs"]).float(),
        "actions": torch.from_numpy(ds["actions"]).long(),
        "T": int(ds["T"]),
        "N": int(ds["obs"].shape[0]),
    }


def train_model(train_ds_np, cfg: TrainConfig, device="cpu"):
    """Train a model from scratch. Returns (model, history, elapsed_sec)."""
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))

    ds = _make_torch_dataset(train_ds_np)
    obs_all = ds["obs"]
    act_all = ds["actions"]
    N, T = ds["N"], ds["T"]
    K = int(cfg.k_steps)
    assert 1 <= K <= T
    T0_max = T - K + 1  # t0 in [0, T-K], transitions t0..t0+K-1 -> obs t0..t0+K

    model = M.WorldModel(
        obs_dim=obs_all.shape[-1],
        model_type=cfg.model_type,
        d=cfg.d,
        hidden=cfg.hidden,
    ).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    gen = torch.Generator()
    gen.manual_seed(int(cfg.seed) + 12345)

    history = []
    t_start = time.perf_counter()

    for step in range(int(cfg.steps)):
        # cosine learning-rate decay
        frac = step / max(int(cfg.steps) - 1, 1)
        lr_t = cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + math.cos(math.pi * frac))
        for g in optimizer.param_groups:
            g["lr"] = lr_t

        ep = torch.randint(0, N, (cfg.batch_size,), generator=gen)
        t0 = torch.randint(0, T0_max, (cfg.batch_size,), generator=gen)

        optimizer.zero_grad()
        obs_t = obs_all[ep, t0]
        z = model.encoder(obs_t)
        loss_pred = torch.zeros((), device=device)
        loss_rec = torch.zeros((), device=device)
        loss_var = torch.zeros((), device=device)
        loss_cov = torch.zeros((), device=device)

        if cfg.model_type == "jepa":
            z_roll = z
            for k in range(K):
                a = M.action_onehot(act_all[ep, t0 + k])
                p = model.predictor(z_roll, a)
                with torch.no_grad():
                    z_tgt = model.target_encoder(obs_all[ep, t0 + k + 1])
                loss_pred = loss_pred + M.norm_mse(p, z_tgt)
                z_roll = p
            loss_pred = loss_pred / K
            loss = loss_pred
            if cfg.use_vicreg:
                loss_var = M.vicreg_var(z, gamma=cfg.vicreg_gamma)
                loss_cov = M.vicreg_cov(z)
                loss = loss + cfg.w_var * loss_var + cfg.w_cov * loss_cov
        else:  # recon
            rec_logits = model.decoder(z)
            if cfg.recon_loss == "bce":
                loss_rec = F.binary_cross_entropy_with_logits(rec_logits, obs_t)
            elif cfg.recon_loss == "mse_sigmoid":
                loss_rec = F.mse_loss(torch.sigmoid(rec_logits), obs_t)
            elif cfg.recon_loss == "mse_linear":
                loss_rec = F.mse_loss(rec_logits, obs_t)
            else:
                raise ValueError(cfg.recon_loss)
            z_roll = z
            for k in range(K):
                a = M.action_onehot(act_all[ep, t0 + k])
                p = model.predictor(z_roll, a)
                with torch.no_grad():
                    z_tgt = model.encoder(obs_all[ep, t0 + k + 1])
                loss_pred = loss_pred + M.norm_mse(p, z_tgt)
                if k < K - 1:
                    z_roll = p
            loss_pred = loss_pred / K
            loss = loss_rec + cfg.lam_pred * loss_pred

        loss.backward()
        if cfg.grad_clip and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if cfg.model_type == "jepa":
            model.ema_update(cfg.ema_beta)

        if (step + 1) % cfg.log_every == 0 or step == 0 or step == cfg.steps - 1:
            rec_entry = {
                "step": step + 1,
                "loss": float(loss.item()),
                "loss_pred": float(loss_pred.item()),
                "loss_rec": float(loss_rec.item()),
                "loss_var": float(loss_var.item()),
                "loss_cov": float(loss_cov.item()),
                "lr": float(lr_t),
                "elapsed_sec": float(time.perf_counter() - t_start),
            }
            history.append(rec_entry)

    elapsed = float(time.perf_counter() - t_start)
    model.eval()
    return model, history, elapsed


if __name__ == "__main__":
    import world
    ds = world.generate_dataset(8, 24, seed=1, distractor=False)
    cfg = TrainConfig(steps=20, batch_size=16, log_every=10)
    m, h, e = train_model(ds, cfg)
    print(e, h[-1])
