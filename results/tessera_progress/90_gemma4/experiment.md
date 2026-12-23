# 90_gemma4 — перенос `70_spectral_ppmi_init` и `67_polyak_ema_selfdistill` на архитектуру `gemma4`

Ветка: `mech/90-gemma4-ema-ppmi` (main-предок + cherry-pick `0fc7efe` (67) и `45112c1` (70)).
Код механизмов не менялся. Отчёт и артефакты — только в `results/tessera_progress/90_gemma4*`.

## 1. Задача и архитектура

Проверить, переносятся ли два механизма чемпионского рецепта `87_combined_70_67` на пресет **`gemma4`**:

- **67 (EMA θ̄)**: `LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0 LLM_SELF_DISTILL=0`; усреднение весов Поляка–Рупперта, финальный val/чекпоинт на θ̄, блок `ema` в metrics.
- **70 (PPMI/SVD-init)**: `LLM_EMB_INIT=<path>`; файл `vocab × d_model` float32 LE, перезапись `token_embedding_`, блок `emb_init` в metrics.
- Файл инициализации: `results/tessera_progress/88_qwen35/emb_init_ppmi_r64.bin`
  (1024×64 float32 LE, 262 144 байта, RMS=0.02, train-only, W=8, shift=1, p=0.5; top-64 энергия 0.51025).
  Тот же vocab/tokenizer/корпус, что у qwen35/gemma3/gemma4.

Отличия `gemma4` от `tessera_4l_wide_hd64` (и от qwen35/gemma3), важные для переноса:

- `vocab=1024`, `d_model=64`, `n_layers=10`, `n_heads=4`, `n_kv_heads=1`, tied embeddings;
- per-layer `head_dim`: 16 (локальные слои) / 32 (каждый 5-й, глобальные);
- per-layer `ffn_hidden`: 128 / 256; `norm=kRmsNorm`, `ffn=kGeGlu`;
- `scale_embeddings=true`, `sandwich_norm=true`, `qk_norm=true`, `v_norm=true`, `layer_output_scale=true`;
- `final_logit_softcapping=30`, `sliding_window=16`, `sliding_window_pattern=5`;
- `rope_theta=1e6`, `rope_local_theta=10000`, `attn_scale_scalar=1.0`, частичный RoPE (`rope_freqs=16`);
- `shared_kv_layers=5`;
- **PLE** (`ple_dim=32`, per-layer embeddings, 62 112 параметров): `emb_init` перезаписывает только `token_embedding_` (tied с `lm_head`), `per_layer_embedding` не трогается — это нормально;
- `params.total = 863 754` (совпадает с reference).

## 2. Сборка, тесты, smoke

Сборка (vcvars64 + cmake, MSVC Release AVX2):
- clean → полная сборка 125/125, exit 0 (`build_release.log`).
- `llm_tests.exe Model`: **пройдено 47, упало 0** (`test_model.log`).
- `llm_tests.exe Train`: **пройдено 49, упало 0** (`test_train.log`), включая `Train.Ema…`, `Train.EmbInit…`.

Smoke (2 шага, `batch=4`, seed 1234, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`;
`out\build\smoke_struct\g90_*.llmw`, логи `smoke_*.log`):

| smoke | exit | params | блок(и) в metrics | val (2 шага) |
|---|---:|---:|---|---:|
| EMA | 0 | 863 754 | `ema.enabled=true, beta=0.995, start=0, updates=2, distance_l2=0.196928, distance_rel=0.003164, theta_norm=62.2477, weight_norm=62.2465, val_loss_theta=6.90697, val_loss_ema=6.91477, val_gain=-0.00780` | 6.91477 |
| PPMI | 0 | 863 754 | `emb_init.enabled=true, format=float32_le_rowmajor, vocab_size=1024, dim=64, zero_rows=217, rms=0.02, rms_seed=0.0200318, mean_row_norm=0.134897, min_row_norm=0, max_row_norm=0.420102, cosine_with_seed=0.006654, finite=true` | 6.86668 |
| оба | 0 | 863 754 | есть оба блока (`ema.updates=2`, `emb_init.zero_rows=217`, `emb_init.rms=0.02`); val_theta=6.86668, val_ema=6.87655 | 6.87655 |

Конфликтов с PLE/shared-KV/scale_embeddings/tied-head нет: `token_embedding_values()/set_token_embedding_values()` работают на gemma4, модель строится и делает шаги с обоими механизмами.

## 3. Протокол reference и matched control

Reference `results/reference_5seeds/gemma4` (5 сидов): **lr = 0.0003, clip = 1**, warmup 101, wd 0.1, eval_batches 8, 2000 шагов;
val mean **4.03292 ± 0.02311** (BPB 2.45881…2.48540, acc 0.2243…0.2370). Fullval для reference gemma4 нет (в `reference_5seeds/gemma4` только `seed_*`).

Скрининговый протокол (`run_stage.ps1 -GradClip 5.0 -Lr 0.0007`) **отличается от reference** (lr 7e-4 vs 3e-4, clip 5 vs 1), поэтому запущен **matched control** `90_gemma4_control` (без env механизмов) тем же скрининг-протоколом. Все сравнения механизмов — с control.

## 4. 2-сидовый скрининг (seeds 1234, 1235)

Протокол скрининга: `Preset=gemma4`, 2000 шагов, batch 16, dropout 0, lr 7e-4, clip 5, eval_batches 8.

| конфиг | val s1234 | val s1235 | mean ± std | Δ к control (s1234 / s1235) | лучше на сидах |
|---|---:|---:|---:|---:|---:|
| control (`90_gemma4_control`) | 3.56726 | 3.54171 | 3.55449 ± 0.01807 | — | — |
| EMA (`90_gemma4_ema`) | 3.57255 | 3.54710 | 3.55983 ± 0.01800 | **+0.00529 / +0.00539** | **0/2 (хуже)** |
| PPMI (`90_gemma4_ppmi`) | 3.54214 | 3.51379 | 3.52797 ± 0.02005 | **−0.02512 / −0.02792** | **2/2 (лучше)** |
| оба (`90_gemma4_both`) | 3.53920 | 3.51722 | 3.52821 ± 0.01554 | **−0.02806 / −0.02449** | **2/2 (лучше)** |

Скрининг-метрики (среднее 2 сидов):

| конфиг | acc | top5 | BPB | ctx gain | grad_norm mean/final | update_ratio mean/final | время, с |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 0.28150 | 0.48103 | 2.16993 | 0.16816 | 2.4995 / 2.8134 | 0.003389 / 0.000540 | 324.9 |
| EMA | 0.27976 | 0.48047 | 2.17319 | 0.16312 | 2.4995 / 2.8134 | 0.003389 / 0.000540 | 370.4 |
| PPMI | 0.28751 | 0.48431 | 2.15375 | 0.15670 | 2.1678 / 2.9449 | 0.003468 / 0.000543 | 330.2 |
| оба | 0.28590 | 0.48462 | 2.15390 | 0.15500 | 2.1678 / 2.9449 | 0.003468 / 0.000543 | 357.2 |

Диагностика EMA (2 сида): `distance_rel ≈ 1.25%` (`distance_l2 ≈ 0.997`, θ_norm ≈ 79.76), но `val_gain` **отрицательный на обоих сидах** (−0.00529, −0.00539): θ̄ хуже финального θ. EMA добавляет ~40 с к прогону (лишний замер/обновление θ̄).
Диагностика PPMI (2 сида): `emb_init` применяется без ошибок (`rms=0.02`, `zero_rows=217`, `cosine_with_seed` ≈ 0.0067 / −0.0039), `grad_norm_mean` ниже контроля (≈2.17 против 2.50), время чуть меньше контроля.

Вывод скрининга: EMA на gemma4 **не переносится** (оба сида хуже) → до 5 сидов не добирался. PPMI и комбо (PPMI+EMA) лучше control на обоих сидах → добор до 5 сидов и fullval.

## 5. Добор до 5 сидов (1234–1238)

Добраны control, PPMI и both (EMA — нет, т.к. отрицателен на скрининге). Протокол тот же (lr 7e-4, clip 5).

| seed | control val | PPMI val | Δ PPMI | both val | Δ both |
|---:|---:|---:|---:|---:|---:|
| 1234 | 3.56726 | 3.54214 | −0.02512 | 3.53920 | −0.02806 |
| 1235 | 3.54171 | 3.51379 | −0.02792 | 3.51722 | −0.02449 |
| 1236 | 3.54443 | 3.53534 | −0.00909 | 3.54091 | −0.00352 |
| 1237 | 3.57935 | 3.54081 | −0.03854 | 3.53698 | −0.04237 |
| 1238 | 3.56241 | 3.50401 | −0.05840 | 3.50569 | −0.05672 |
| **mean ± std** | **3.55903 ± 0.01585** | **3.52722 ± 0.01726** | **−0.03181** | **3.52800 ± 0.01571** | **−0.03103** |

- PPMI vs control: Δ val **−0.03181** (sd 0.01822, paired t = −3.90, **5/5**).
- both vs control: Δ val **−0.03103** (sd 0.01998, t = −3.47, **5/5**).
- both vs PPMI: Δ **+0.00078** (PPMI чуть лучше; по сидам: −0.00294, +0.00343, +0.00557, −0.00383, +0.00168; 2/5 лучше у both) — вклад EMA поверх PPMI на gemma4 отсутствует/в пределах шума.

Метрики 5 сидов (среднее):

| конфиг | acc | top5 | BPB | ctx gain | grad_norm mean/final | update_ratio mean/final | время, с |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 0.28199 | 0.48013 | 2.17271 | 0.16073 | 2.4841 / 2.7241 | 0.003392 / 0.000545 | 340.5 |
| PPMI | 0.28772 | 0.48495 | 2.15329 | 0.15342 | 2.1328 / 2.7489 | 0.003453 / 0.000543 | 328.1 |
| both | 0.28842 | 0.48477 | 2.15377 | 0.15062 | 2.1328 / 2.7489 | 0.003453 / 0.000543 | 341.9 |

EMA (2 сида, для справки): acc 0.27976, top5 0.48047, BPB 2.17319, ctx 0.16312, grad_norm mean/final 2.4995/2.8134, update_ratio 0.003389/0.000540, время 370.4 с; `ema.val_gain` mean −0.00534, `ema.distance_rel` 1.25%.

PPMI-диагностика по 5 сидам: `emb_init.rms=0.02`, `zero_rows=217`, `finite=true`; `cosine_with_seed` от −0.00682 до +0.00665 (mean −0.00142); ломающих конфликтов с PLE нет.
both-диагностика по 5 сидам: `ema.val_gain` mean −0.00078 (положителен на 2/5: +0.00294 и +0.00383), `distance_rel` 1.23%.

## 6. Fullval (5 сидов, eval_batches = −1: 44 батча, 44 352 токена)

Полная валидация по чекпоинтам control/PPMI/both (`results/tessera_progress/90_gemma4/fullval_{control,ppmi,both}/`).

| seed | control fullval | PPMI fullval | Δ PPMI | both fullval | Δ both |
|---:|---:|---:|---:|---:|---:|
| 1234 | 3.66555 | 3.63376 | −0.03180 | 3.63146 | −0.03409 |
| 1235 | 3.65131 | 3.62163 | −0.02968 | 3.62498 | −0.02633 |
| 1236 | 3.63651 | 3.62374 | −0.01277 | 3.62202 | −0.01449 |
| 1237 | 3.67786 | 3.63541 | −0.04245 | 3.63146 | −0.04640 |
| 1238 | 3.66067 | 3.61912 | −0.04156 | 3.61630 | −0.04438 |
| **mean ± std** | **3.65838 ± 0.01553** | **3.62673 ± 0.00738** | **−0.03165** | **3.62525 ± 0.00648** | **−0.03314** |

- PPMI vs control fullval: Δ **−0.03165** (sd 0.01199, t = −5.90, **5/5**).
- both vs control fullval: Δ **−0.03314** (sd 0.01320, t = −5.61, **5/5**).
- both vs PPMI fullval: mean −0.00149 (3/5 лучше у both) — стат. неотличимо от нуля.

Fullval-метрики (среднее 5 сидов):

| конфиг | val | acc | top5 | BPB | MRR | ctx gain |
|---|---:|---:|---:|---:|---:|---:|
| control | 3.65838 | 0.26455 | 0.46900 | 2.24167 | 0.36728 | 0.12041 |
| PPMI | 3.62673 | 0.27137 | 0.47341 | 2.22228 | 0.37292 | 0.11982 |
| both | 3.62525 | 0.27159 | 0.47327 | 2.22137 | 0.37282 | 0.11708 |

## 7. Вывод

1. **`70_spectral_ppmi_init` переносится на `gemma4` уверенно**: лучше matched control на обоих сидах скрининга (−0.0265), на 5 сидах — **−0.03181** val (5/5, t=−3.90) и **−0.03165** fullval (5/5, t=−5.90); улучшаются acc, top5, BPB, MRR; время и grad_norm не растут. Инициализация tied-эмбеддинга корректно сосуществует с PLE (PLE не затрагивается), shared-KV, scale_embeddings, v_norm, layer_scale, softcap.
2. **`67_polyak_ema_selfdistill` на `gemma4` в этом протоколе не работает**: на скрининге хуже control на обоих сидах (+0.00534, 0/2), `val_gain` отрицателен на обоих сидах; поверх PPMI вклад нулевой/слегка отрицательный (val +0.00078, fullval −0.00149 в пределах шума). Причина по диагностике: EMA отстаёт от финальной точки (θ̄ хуже θ на обоих сидах), т.е. усреднение хвостовых итератов на gemma4 при lr 7e-4/clip 5 не даёт выигрыша (в отличие от tessera/qwen35/gemma3, где финальная точка переобучена/зашумлена).
3. **Рекомендация:** для `gemma4` включать только `70` (`LLM_EMB_INIT=<...emb_init_ppmi_r64.bin>`); `67` (EMA) на gemma4 **не включать**. Комбинация `70+67` на gemma4 не лучше одного `70`.
4. Проверен только скрининговый протокол (lr 7e-4, clip 5); перенос PPMI на reference-протокол gemma4 (lr 3e-4, clip 1) не проверялся — baseline reference значительно хуже screening-control (4.03292 vs 3.55903), и сравнение ведётся с matched control.

## 8. Отклонения/проблемы/примечания

- Протокол reference gemma4 (lr 3e-4, clip 1) отличается от скрининга (lr 7e-4, clip 5) → потребовался и запущен matched control (5 сидов, val + fullval).
- Fullval для reference gemma4 отсутствует; fullval reference не считался, сравниваем только control/PPMI/both на своих чекпоинтах.
- EMA не добран до 5 сидов (отрицателен на обоих сидах скрининга) — 5-сидовые числа есть только для control/PPMI/both; fullval для EMA не считался.
- `run_stage.ps1` и код механизмов не менялись; `results/reference_5seeds/`, `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md` не изменялись; коммитов нет; ветка осталась `mech/90-gemma4-ema-ppmi`.
- Скрипты/логи/артефакты: `results/tessera_progress/90_gemma4/` (`run_smokes.ps1`, `smoke_*.log`, `test_model.log`, `test_train.log`, `build_release.log`, `run_screening.ps1`, `driver.log`, `run_extend5.ps1`, `extend5_driver.log`, `analyze.py`, `summary.py`, `fullval_{control,ppmi,both}/`), а также `results/tessera_progress/90_gemma4_{control,ema,ppmi,both}/seed_*/` и `stage_90_gemma4_*.log`.
