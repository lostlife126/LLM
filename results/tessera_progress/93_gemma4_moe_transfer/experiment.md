# 93_gemma4_moe_transfer: перенос `70_spectral_ppmi_init` и `67_polyak_ema_selfdistill` на `gemma4_moe`

Ветка `mech/93-gemma4-moe-transfer` (`512a458` `92_gemma4_moe` + cherry-pick
`0fc7efe` (67) → `3352dac`, `45112c1` (70) → `2cdc791`).

Пресет `gemma4_moe`: Gemma 4-стиль (`d_model=112`, 10 слоёв, 8/1 голов, shared KV 5,
PLE 32, v_norm, layer_output_scale, partial RoPE, softcap 30, per-layer head_dim
16/24, sandwich norm, qk_norm, GeGLU, scale_embeddings, tied embeddings) +
DeepSeek-V3-стиль MoE (8 routed top-2 + 1 shared, `moe_ffn_hidden=21`,
sigmoid-скоринг, `moe_routed_scale=2.5`, balance bias 0.001).
`params.total=1 535 090` (trainable `1 535 010`).

Reference-протокол: `lr=0.0003`, `grad_clip=1`, `warmup=101`, `weight_decay=0.1`,
2000 шагов, batch 16, seq 64, eval_batches=8.

## 1. PPMI-init r112

Шаблон — `results/tessera_progress/70_spectral_ppmi_init/build_ppmi_init.py`
(и параметризованная r64-версия из `88_qwen35`), train-only статистика
(411 394 токена, val 45 711 исключён), W=8, PPMI shift k=1, p=0.5, RMS=0.02.

- Скрипт: `results/tessera_progress/93_gemma4_moe_transfer/build_ppmi_init_112.py`
- Бинарь: `results/tessera_progress/93_gemma4_moe_transfer/emb_init_ppmi_r112.bin`
  — **458 752 байт** = 1024×112×4 (float32 LE, row-major).
- Метаданные: `results/tessera_progress/93_gemma4_moe_transfer/emb_init_ppmi_r112.json`:
  - `vocab_size=1024`, `dim=112`, `rank=112`, `window=8`, `shift_k=1`, `svd_power_p=0.5`;
  - `energy_explained=0.629371` (top-112), `sv[0]=152.342`, `sv[111]=15.9554`,
    `ppmi_nonzero=224368` (21.4%);
  - `raw_rms=0.146686`, `scale=0.136346`, `rms_elements=0.02`;
  - `row_norm_mean=0.179815`, `row_norm_min=0`, `row_norm_max=0.502044`;
  - `zero_rows_effective=217` (32 точных нуля; строки train-невиданных токенов);
  - `row_cosine_mean_abs=0.0549`, `effective_rank=101.54`.

## 2. Сборка, тесты, smoke

- Clean Release (`out\build\msvc-release-avx2`, 125 файлов):
  сборка успешна (`BUILD_EXIT=0`), лог — `build_release.log`.
- `llm_tests.exe Model`: **51 тест, 0 failed** (`test_model.log`).
- `llm_tests.exe Train`: **49 тестов, 0 failed** (`test_train.log`).
- Smoke (2 шага, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, пресет `gemma4_moe`, seed 1234,
  `out\build\smoke_struct\g93_{ema,ppmi,both}.llmw`):
  - все три запуска `exit=0`, `metrics=True`; `params=1535090`
    (trainable `1535010`);
  - `ema`: блок `ema` (`enabled=true, beta=0.995, start=0, updates=2,
    distance_rel=0.003519, val_gain=-0.01588`); блока `emb_init` нет;
  - `ppmi`: блок `emb_init` (`enabled=true, format=float32_le_rowmajor,
    vocab_size=1024, dim=112, zero_rows=217, rms=0.02, rms_seed=0.0200191,
    cosine_with_seed=-8.5e-05, finite=true`); блока `ema` нет; PLE не затрагивается
    (модель строится и обучается без ошибок, forward/backward конечны);
  - `both`: присутствуют оба блока (`ema.updates=2`, `emb_init.dim=112`).
  Логи — `smoke_ema.log`, `smoke_ppmi.log`, `smoke_both.log`.

## 3. 2-сидовый скрининг (1234, 1235)

Matched control — `92_gemma4_moe` (тот же протокол без env):
1234 = 3.74189, 1235 = 3.70755, mean 3.72472 ± 0.02428.

| конфиг | seed 1234 | Δ к control | seed 1235 | Δ к control | mean ± std | Δ mean | лучше |
|---|---:|---:|---:|---:|---:|---:|---:|
| control (`92_gemma4_moe`) | 3.74189 | — | 3.70755 | — | 3.72472 ± 0.02428 | — | — |
| **EMA (67)** | 3.74752 | +0.00563 | 3.71251 | +0.00496 | 3.73001 ± 0.02476 | **+0.00530** | 0/2 |
| **PPMI-init (70)** | 3.64794 | −0.09395 | 3.64092 | −0.06663 | 3.64443 ± 0.00496 | **−0.08029** | **2/2** |
| **both (70+67)** | 3.65180 | −0.09009 | 3.64338 | −0.06417 | 3.64759 ± 0.00595 | **−0.07713** | **2/2** |

- **PPMI-init** лучше matched control на обоих сидах (−0.094 / −0.067) → запущен
  добор до 5 сидов.
- **EMA** хуже на обоих сидах (+0.0056 / +0.0050, `val_gain` отрицателен) → не
  добирался; θ-траектория бит-в-бит совпадает с control (grad_norm/update_ratio
  идентичны), ухудшает только финальная подмена θ → θ̄.
- **both** также лучше control на обоих сидах (2/2) → добран до 5 сидов для
  полноты; при этом both хуже PPMI-alone на обоих сидах (+0.0039 / +0.0025).

Метрики скрининга (2 сида, среднее):

| метрика | control | EMA | PPMI | both |
|---|---:|---:|---:|---:|
| val loss | 3.72472 | 3.73001 | 3.64443 | 3.64759 |
| val acc | 0.26581 | 0.26377 | **0.27914** | 0.28001 |
| top5 acc | 0.46577 | 0.46360 | **0.47445** | 0.47241 |
| MRR | 0.36548 | 0.36346 | **0.37706** | 0.37697 |
| BPB | 2.27386 | 2.27710 | **2.22485** | 2.22678 |
| context gain | 0.12862 | 0.12192 | **0.16848** | 0.16036 |
| grad_norm mean | 3.6394 | 3.6394 | 3.2410 | 3.2410 |
| grad_norm max | 18.456 | 18.456 | 12.035 | 12.035 |
| update_ratio mean | 0.002140 | 0.002140 | 0.002113 | 0.002113 |
| время, с | 819.6 | 802.3 | 691.0 | 733.1 |

Диагностика EMA: `val_gain`: 1234 `−0.005635`, 1235 `−0.004959`; `distance_rel`
0.009267 / 0.009310; `theta_norm` 88.644 / 88.421, `weight_norm` 88.391 / 88.179.
В `both` `val_gain` на 2 сидах: `−0.003868` / `−0.002465`.

Диагностика `emb_init`: во всех PPMI/both прогонах `dim=112`, `vocab_size=1024`,
`zero_rows=217`, `rms=0.02`, `rms_seed≈0.01996–0.02005`, `cosine_with_seed≈0`,
`finite=true`, `mean_row_norm=0.179815`, `min_row_norm=0`, `max_row_norm=0.502044`.

## 4. Добор до 5 сидов (1234–1238)

Контрольные сиды 1236–1238 — `93_gemma4_moe_control` (сиды 1234–1235 остаются из
`92_gemma4_moe`, не перезаписывались). PPMI и both — `93_gemma4_moe_ppmi` и
`93_gemma4_moe_both`. EMA (0/2) не добирался.

| seed | control val | PPMI val | Δ PPMI | both val | Δ both | control fullval | PPMI fullval | Δ PPMI | both fullval | Δ both |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.74189 | 3.64794 | −0.09395 | 3.65180 | −0.09009 | 3.83865 | 3.72986 | −0.10880 | 3.73127 | −0.10738 |
| 1235 | 3.70755 | 3.64092 | −0.06663 | 3.64338 | −0.06417 | 3.79222 | 3.72496 | −0.06726 | 3.72783 | −0.06439 |
| 1236 | 3.74520 | 3.67038 | −0.07482 | 3.67050 | −0.07470 | 3.82586 | 3.75138 | −0.07448 | 3.74987 | −0.07599 |
| 1237 | 3.71733 | 3.64897 | −0.06836 | 3.65428 | −0.06305 | 3.82101 | 3.73150 | −0.08951 | 3.73491 | −0.08610 |
| 1238 | 3.72893 | 3.65653 | −0.07240 | 3.66346 | −0.06547 | 3.80539 | 3.74608 | −0.05931 | 3.75203 | −0.05336 |
| **mean ± std** | 3.72818 ± 0.01598 | **3.65295 ± 0.01121** | **−0.07523** | 3.65668 ± 0.01053 | −0.07150 | 3.81662 ± 0.01811 | **3.73676 ± 0.01135** | **−0.07987** | 3.73918 ± 0.01105 | −0.07744 |

Сводка 5 сидов:

| конфиг | val mean ± std | Δ val к control | лучше | t | fullval mean ± std | Δ fullval | лучше | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 3.72818 ± 0.01598 | — | — | — | 3.81662 ± 0.01811 | — | — | — |
| **PPMI (70)** | **3.65295 ± 0.01121** | **−0.07523** (±0.01095) | **5/5** | −15.36 | **3.73676 ± 0.01135** | **−0.07987** (±0.01962) | **5/5** | −9.10 |
| both (70+67) | 3.65668 ± 0.01053 | −0.07150 (±0.01137) | 5/5 | −14.06 | 3.73918 ± 0.01105 | −0.07744 (±0.02076) | 5/5 | −8.34 |

both vs PPMI: val +0.00374 (5/5 хуже), fullval +0.00243 (4/5 хуже) — вклад EMA
поверх PPMI отрицателен/в шуме; EMA в `both` `val_gain` отрицателен на всех 5
сидах (`−0.000115` на 1236 … `−0.006931` на 1238, `dist_rel≈0.0086–0.0090`).

Метрики 5 сидов:

| метрика (val / fullval) | control | PPMI | both |
|---|---:|---:|---:|
| val acc | 0.26545 | **0.27899** | 0.27887 |
| val top5 | 0.46312 | **0.47307** | 0.47178 |
| val MRR | 0.36462 | **0.37642** | 0.37608 |
| val BPB | 2.27597 | **2.23005** | 2.23233 |
| val context gain | 0.13069 | **0.15667** | 0.15230 |
| grad_norm mean / max | 3.624 / 18.46 | 3.194 / 11.70 | 3.194 / 11.70 |
| update_ratio mean / final | 0.002142 / 0.000325 | 0.002114 / 0.000320 | 0.002114 / 0.000320 |
| время, с (среднее) | 755.3 | **683.8** | 768.3 |
| fullval acc | 0.24956 | **0.26212** | 0.26176 |
| fullval top5 | 0.44978 | **0.46241** | 0.46149 |
| fullval MRR | 0.35062 | **0.36289** | 0.36230 |
| fullval BPB | 2.33864 | **2.28970** | 2.29118 |
| fullval context gain | 0.10112 | **0.10685** | 0.10462 |

Полная валидация (`eval_checkpoint.exe ... 16 64 -1 <json>` по 15 чекпоинтам,
логи и json — в `fullval_control/`, `fullval_ppmi/`, `fullval_both/`).
Ориентир `gemma4_wide` fullval = 3.79635 ± 0.01796: `gemma4_moe` control хуже
(3.81662), а с PPMI-init `gemma4_moe` **лучше** (3.73676).

## 5. Вывод

- **`70_spectral_ppmi_init` переносится на `gemma4_moe` и даёт крупный
  положительный эффект**: val −0.0752 (5/5, t=−15.36), fullval −0.0799 (5/5,
  t=−9.10); эффект даже больше, чем на плотном `gemma4` (−0.0318/−0.0317) и на
  `gemma3` (−0.0280/−0.0278); для `d_model=112` нужен новый файл r112
  (`emb_init_ppmi_r112.bin`, 1024×112, 458 752 байт).
- **`67_polyak_ema_selfdistill` (EMA θ̄) на `gemma4_moe` не переносится и вредит**:
  на 2 сидах +0.00530 (0/2, `val_gain` отрицателен на обоих), поверх PPMI
  (both) — хуже PPMI на 5/5 по val и 4/5 по fullval (+0.0037 / +0.0024).
  Согласуется с `gemma4` (+0.0053) и `qwen35` (+0.0088), но не с `gemma3`.
- **Рекомендация:** для `gemma4_moe` включать только `LLM_EMB_INIT=...\
  emb_init_ppmi_r112.bin` (без EMA). EMA на `gemma4_moe` не включать.
  Новый кандидат с PPMI-init: val 3.65295 ± 0.01121, fullval 3.73676 ± 0.01135
  (params 1 535 090, 0 новых параметров, inference/чекпоинт не меняются).

## 6. Отклонения и замечания

- Добор до 5 сидов выполнен для PPMI, both (оба были лучше control 2/2) и
  контроля (сиды 1236–1238 в `93_gemma4_moe_control`); EMA не добирался (0/2).
  Fullval выполнен для control, PPMI и both (5 сидов каждый).
- Clean Debug не запускался (ограничение по времени); Release + тесты Model/Train
  (51/0 и 49/0) и smoke (3/3, exit=0) зелёные.
- `results/reference_5seeds/`, `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md`
  не изменялись; ветка остаётся `mech/93-gemma4-moe-transfer`, коммитов не делалось.
- Вспомогательные файлы: `build_ppmi_init_112.py`, `run_smokes.ps1`,
  `run_screening.ps1`, `run_extend5.ps1`, `run_fullval.ps1`, `summary.py`,
  `analysis_output.txt`, логи `build_release.log`, `test_model.log`,
  `test_train.log`, `smoke_*.log`, `screening_driver.log`, `extend5_driver.log`.
