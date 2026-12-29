# 123_jepa_world_model — JEPA as a latent world model on GridWorld

Standalone Python/PyTorch experiment (CPU) comparing a JEPA-style latent world model
with a generative reconstruction world model (Recon-WM) and with random / oracle-BFS
baselines on a synthetic 8×8 GridWorld, in a clean environment and in an environment
with unpredictable distractor channels in the observations.

## Files

- `world.py` — 8×8 GridWorld, 4 fixed connected maze layouts, BFS shortest path,
  observation builder (`agent one-hot`, `goal one-hot`, `walls`, optional 2 distractor
  channels), random-policy trajectory dataset generator (train/eval split by seed),
  held-out planning-episode sampler.
- `models.py` — MLP `Encoder`, action-conditioned residual `Predictor` (`z + g(z,a)`),
  `Decoder` (Recon-WM), `WorldModel` wrapper (JEPA with EMA target encoder, or Recon),
  losses (`norm_mse`, `vicreg_var`, `vicreg_cov`, cosine).
- `train.py` — `TrainConfig` and `train_model`: AdamW + cosine LR, JEPA
  (`normMSE(p_t, stopgrad z̄_{t+1}) + w_var·VICReg_var + w_cov·VICReg_cov`, optional
  K-step rollout loss, EMA β=0.995) and Recon-WM
  (`MSE(dec(z_t), o_t) + λ_pred·normMSE(p_t, stopgrad z_{t+1})`, no EMA).
- `eval.py` — ridge linear probes on frozen latents (agent row/col, goal row/col,
  Manhattan distance), 1-step latent prediction, open-loop rollout k=1/2/4/8,
  representation diagnostics (std, effective rank, mean pairwise cosine), and
  receding-horizon latent CEM-MPC with latent-cost and probe-cost.
- `run_all.py` — one-command runner; saves per-run JSON, `summary_all.json`,
  `summary.txt`, `logs/run_all.log`, `planning_episodes.json`.
- `README.md` — this file.

The report is written to `results/tessera_progress/123_jepa_world_model/experiment.md`.

## Run

From the repository root:

```powershell
python experiments/jepa_world_model/run_all.py --out results/tessera_progress/123_jepa_world_model
```

Defaults: `--steps 5000 --train-episodes 4000 --eval-episodes 500 --plan-episodes 120`,
`--d 128 --hidden 128 --batch-size 512 --seeds 0 1`, planning
`--plan-R 128 --plan-H 6 --plan-iters 2 --plan-elite 16 --plan-cost-agg mean_final`,
`--threads 4`.  Smoke test (seconds):

```powershell
python experiments/jepa_world_model/run_all.py --quick --out tmp_smoke
```

## Experiment matrix

| Env | Configs |
|---|---|
| clean (`distractor=False`, obs_dim=192) | `jepa`, `recon`, `jepa_novicreg`, `jepa_k2` (2 seeds each), random, oracle |
| distractor (`distractor=True`, obs_dim=320) | `jepa`, `recon` (2 seeds each), random, oracle |

## Key design choices / deviations from the first draft

- **d=128** (instead of suggested 32/64) for both models: 64-dim latents gave weak
  linear probes and near-chance planning for Recon-WM; 128 gives comparable quality for
  both models. Hidden width 128, 2 hidden layers in encoder/decoder/predictor.
- **Predictor**: residual `ẑ = z + g(z, a)`; action is a 4-dim one-hot concatenated to z.
- **JEPA target**: EMA (`β=0.995`) copy of the encoder, stop-grad, no dropout.
- **Recon-WM loss**: `mse_linear` decoder (MSE on raw decoder output, no sigmoid) and
  `λ_pred=0.1`.  With sigmoid+MSE on sparse one-hot observations the decoder gets stuck
  at the marginal prior and reconstructs only walls; BCE reconstructs well but collapses
  the latent (low effective rank).  These are documented in the report.
- **Planning cost**: per-step latent/probe distance to goal, sequence cost =
  `mean_h d_h + 0.5 * d_H` (`mean_final`).  For probe-cost the target is the probe's own
  prediction on the goal observation (removes boundary shrinkage bias).
- **Distractor env**: obs has 2 extra channels (Uniform noise on all cells + random fake
  goal one-hot), resampled each step, irrelevant for dynamics.  For the goal observation
  used in planning, distractors are neutral (noise=0.5, fake-goal=0).
- JEPA latent collapse note: pure self-prediction + marginal VICReg can ignore the
  moving agent (static layout/goal already provide variance), so dynamics prediction is
  near-perfect while agent-position probes/planning are poor.  This is reported as a
  main finding, not hidden.
