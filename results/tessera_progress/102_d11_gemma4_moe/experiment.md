# 102_d11_gemma4_moe — D11: MoE на gemma4 — другие конфигурации

Ветка: `mech/102-d11-gemma4-moe` (от `2cdc791`, `70_spectral_ppmi_init`), коммитов нет.
Код не изменялся: все нужные override-ключи уже были в ветке. Пересобраны только
бинарники текущей ветки (старый `out\build\msvc-release-avx2\train.exe` от 15:32 был
собран из другого состояния кода и падал на `gemma4_moe`).
`results/reference_5seeds/`, `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md` не
изменялись. Все результаты — в `results/tessera_progress/102_*`.

## 1. Инспекция `gemma4_moe`

`ModelConfig::gemma4_moe()` — `src/nn/config.cpp:1061-1081`: берёт `gemma4_wide()` и
заменяет FFN на MoE.

| параметр | значение |
|---|---|
| база | `gemma4_wide()`: `d_model=112`, `n_layers=10`, `n_heads=8`, `n_kv_heads=1`, `head_dim` per-layer 16 (лок.) / 24 (глоб.), `norm=kRmsNorm`, `ffn=kGeGlu`, `sandwich_norm`, `qk_norm`, `v_norm`, `layer_output_scale`, `scale_embeddings`, `ple_dim=32`, `shared_kv_layers=5`, `sliding_window=16/5`, `rope_theta=1e6`, `rope_local_theta=1e4`, partial RoPE (`rope_freqs`: 12 пар, 4×1.0 + 8×1e30), `final_logit_softcapping=30`, `tie_embeddings=true` |
| **`attn_scale_scalar`** | **`1.0`** — унаследован от `gemma4_wide()` (`config.cpp:1033`); подтверждено smoke-строкой модели `attn_scalar=1` |
| роутер | `n_routed_experts=8`, `top_k_experts=2`, `n_shared_experts=1`, `moe_ffn_hidden=21` (GeGLU-эксперты) |
| тип скоринга | `moe_sigmoid_score=true` (DeepSeek-V3-стиль), `moe_aux_loss_coef=0.0`, `moe_routed_scale=2.5`, `moe_balance_bias_gamma=0.001` |
| `ffn_hidden` / per-layer | `ffn_hidden=21`, `layer_ffn_hidden` очищен; **per-layer MoE-ширина не поддерживается** (комментарий `config.cpp:1065`) |
| параметры | **1 535 090** (`trainable=1 535 010`, 80 нетренируемых — balance bias 8×10) |

Override-ключи уже есть в `config.cpp:1687-1736`: `attn_scale_scalar`,
`n_routed_experts`, `top_k_experts`, `n_shared_experts`, `moe_ffn_hidden`,
`moe_sigmoid_score`, `moe_aux_loss_coef`, `moe_routed_scale`,
`moe_balance_bias_gamma`. Новые ключи/правки кода не требовались.

Сборка (текущая ветка, Release AVX2): `ninja train.exe eval_checkpoint.exe llm_tests.exe`
→ exit 0 (44 цели), лог `102_d11_gemma4_moe/build_release.log`. `llm_tests.exe` не
запускался (код не менялся). В `metrics.json` `git_commit=2cdc791`, `threads=4`,
`compile=Dec 25 2026 23:20:24`.

## 2. Smoke и проверка протокола

2 шага, batch 4, dropout 0, seed 1234, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, без
EMA/PPMI env:

| smoke | preset | exit | metrics | params | attn_scalar |
|---|---|---:|---|---:|---:|
| `smoke_base.log` | `gemma4_moe` | 0 | True | 1 535 090 | 1 |
| `smoke_scale24.log` | `gemma4_moe:attn_scale_scalar=24` | 0 | True | 1 535 090 | 24 |
| `smoke_top1.log` | `gemma4_moe:n_routed_experts=5,top_k_experts=1,moe_ffn_hidden=32` | 0 | True | 1 541 780 | 1 |
| `smoke_cap.log` | `gemma4_moe:top_k_experts=4` | 0 | True | 1 535 090 | 1 |
| `smoke_router.log` | `gemma4_moe:moe_sigmoid_score=false,moe_aux_loss_coef=0.01,moe_routed_scale=1.0,moe_balance_bias_gamma=0.0` | 0 | True | 1 535 010 | 1 |

Reference-протокол проверен по первому реальному прогону
(`102_moe_scale24/seed_1234/*.metrics.json`, `training`): `steps=2000`,
`max_learning_rate=0.0003`, `warmup_steps=101`, `weight_decay=0.1`, `grad_clip=1`,
`eval_batches=8`, `threads=4`, `validation_tokens_evaluated=8064`. Во всех боевых
прогонах использовался `run_stage.ps1` с `-GradClip 1.0 -Lr 0.0003 -WarmupSteps 101
-WeightDecay 0.1 -EvalBatches 8`; строка `protocol` в `experiment.json` совпадает.

Примечание: 2-шаговый smoke с `LLM_WARMUP_STEPS=101` падает с exit −1073740791
(`0xC0000409`, пустой лог) — артефакт `warmup > steps`; с `warmup=1` и на реальных
2000-шаговых прогонах всё exit=0.

## 3. Двухсидовый скрининг (seeds 1234, 1235, reference-протокол)

Конфигурации (override к `gemma4_moe`):

| вариант | override | params |
|---|---|---:|
| `102_moe_scale24` | `attn_scale_scalar=24` | 1 535 090 |
| `102_moe_top1` | `n_routed_experts=5,top_k_experts=1,moe_ffn_hidden=32` | 1 541 780 |
| `102_moe_cap` | `top_k_experts=4` | 1 535 090 |
| `102_moe_router` | `moe_sigmoid_score=false,moe_aux_loss_coef=0.01,moe_routed_scale=1.0,moe_balance_bias_gamma=0.0` | 1 535 010 |
| `102_moe_combo_scale24_cap` | `attn_scale_scalar=24,top_k_experts=4` | 1 535 090 |

Базовые точки на тех же 2 сидах (1234/1235):
`gemma4_moe` control = 3.74189 / 3.70755 → **3.72472 ± 0.02428**;
dense `gemma4_wide` = 3.73381 / 3.69771 → **3.71576 ± 0.02553**;
dense `gemma4_wide:attn_scale_scalar=24` = 3.65881 / 3.63053 → **3.64467 ± 0.02000**.
5-сидовые эталоны: control 3.72818 ± 0.01598; wide 3.71165 ± 0.02022;
wide+scale24 3.65246 ± 0.01488; MoE+PPMI (93) 3.65295 ± 0.01121.

| вариант (2 seeds) | params | s1234 | s1235 | mean ± std | Δ к MoE control | Δ к dense wide | Δ к wide+scale24 | acc | top5 | BPB | время/сид |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma4_moe` control | 1 535 090 | 3.74189 | 3.70755 | 3.72472 ± 0.02428 | — | +0.00896 | +0.08005 | 0.26581 | 0.46577 | 2.27386 | 819.6 с |
| dense `gemma4_wide` | 1 536 130 | 3.73381 | 3.69771 | 3.71576 ± 0.02553 | −0.00896 | — | +0.07109 | 0.27189 | 0.46894 | 2.26839 | 795.7 с |
| dense `gemma4_wide+scale24` | 1 536 130 | 3.65881 | 3.63053 | 3.64467 ± 0.02000 | −0.08005 | −0.07109 | — | 0.28020 | 0.47948 | 2.22499 | 1311.5 с |
| **`102_moe_scale24`** | 1 535 090 | 3.69377 | 3.66939 | **3.68158 ± 0.01724** | **−0.04314 (2/2)** | **−0.03418 (2/2)** | +0.03691 (0/2) | 0.27294 | 0.47080 | 2.24752 | 861.6 с |
| `102_moe_top1` | 1 541 780 | 3.74839 | 3.71134 | 3.72987 ± 0.02620 | +0.00514 (0/2) | +0.01411 (0/2) | +0.08520 (0/2) | 0.26166 | 0.46280 | 2.27700 | 844.0 с |
| `102_moe_cap` (top4) | 1 535 090 | 3.72683 | 3.70134 | 3.71408 ± 0.01802 | −0.01063 (2/2) | −0.00167 (1/2) | +0.06942 (0/2) | 0.26705 | 0.46379 | 2.26737 | 920.3 с |
| `102_moe_router` (V2 softmax+aux) | 1 535 010 | 3.73550 | 3.71104 | 3.72327 ± 0.01730 | −0.00145 (1/2) | +0.00751 (0/2) | +0.07860 (0/2) | 0.26792 | 0.46391 | 2.27297 | 1249.3 с* |
| **`102_moe_combo_scale24_cap`** | 1 535 090 | 3.66974 | 3.65146 | **3.66060 ± 0.01293** | **−0.06412 (2/2)** | **−0.05516 (2/2)** | +0.01593 (0/2) | 0.27493 | 0.46937 | 2.23472 | 1090.3 с |

\* `router` шёл дольше остальных (1221.7/1276.8 с) — вероятно внешняя нагрузка на
машину (4 логических ядра); на результат не влияет.

### Что показал каждый вариант

- **`scale24`** — `attn_scale_scalar=1.0 → 24` переносится на MoE: −0.04314 на 2 сидах
  (2/2), по 5 сидам −0.04511 (5/5, t=−24.62). Эффект заметно слабее, чем на dense
  `gemma4_wide` (−0.05919 по 5 сидам / −0.07109 на 2 сидах), но MoE+scale24 уже
  обходит dense `gemma4_wide` без фикса (−0.02858 на 5 сидах, 5/5).
- **`top1`** — top-1 с 5 routed + 1 shared, h=32 (активная ёмкость 2×32=64 ≈ 63 у
  control, бюджет +0.43%): **не помогает**, хуже control на обоих сидах (+0.00514,
  0/2) и хуже dense wide (+0.01411). Top-1-маршрутизация теряет качество.
- **`cap` (top-4)** — тот же бюджет и те же параметры (1 535 090), активная ёмкость
  +67% (5×21=105 против 3×21=63): **небольшое улучшение** −0.01063 к control (2/2),
  но с dense wide практически паритет (−0.00167, 1/2). Направление «больше активной
  ёмкости — лучше» есть, но в одиночку эффект ниже порога −0.02 для добора 5 сидов.
  (В реализации forward считает все эксперты независимо от top-k, так что top-4
  бесплатен по параметрам и примерно равен по времени.)
- **`router` (V2: softmax + aux 0.01 + routed_scale 1.0, без balance bias)** —
  **нейтрально**: −0.00145 (1/2), т.е. V3-стиль (sigmoid + scale 2.5 + aux-loss-free
  bias) не хуже; смена роутера/aux сама по себе качества не даёт.
- **`combo` (scale24 + top4)** — лучшая MoE-конфигурация серии: 3.66060 на 2 сидах,
  −0.06412 к control и −0.05516 к dense wide (2/2). Прирост top4 поверх scale24
  ≈ −0.014 (3.68307 → 3.66939), примерно аддитивен.

## 4. Добор 5 сидов и fullval

Порог добора (Δ mean ≤ −0.02 к control и/или dense wide на обоих сидах) выполнили
`102_moe_scale24` (−0.04314 к control, 2/2) и `102_moe_combo_scale24_cap` (−0.06412
к control, 2/2). Для обоих добраны сиды 1236–1238 (обе серии шли **параллельно**
двумя процессами на 4 логических ядрах → время/сид завышено: 1446–2247 с; значения
не затронуты, протокол тот же). Fullval — `eval_checkpoint.exe ... 16 64 -1`, 44
батча, 44 352 токена.

| вариант (5 seeds) | s1234 | s1235 | s1236 | s1237 | s1238 | mean ± std | Δ к MoE control | Δ к dense wide | Δ к wide+scale24 | Δ к MoE+PPMI (93) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `102_moe_scale24` | 3.69377 | 3.66939 | 3.69810 | 3.66985 | 3.68425 | **3.68307 ± 0.01326** | **−0.04511** (sd 0.00410, t=−24.62, 5/5) | **−0.02858** (sd 0.01387, t=−4.61, 5/5) | +0.03061 (sd 0.00891, t=7.69, 0/5) | +0.03012 (sd 0.00930, t=7.24, 0/5) |
| `102_moe_combo_scale24_cap` | 3.66974 | 3.65146 | 3.68852 | 3.66119 | 3.67606 | **3.66939 ± 0.01414** | **−0.05879** (sd 0.00762, t=−17.25, 5/5) | **−0.04226** (sd 0.01834, t=−5.15, 5/5) | +0.01693 (sd 0.00773, t=4.90, 0/5) | +0.01645 (sd 0.00769, t=7.59, 0/5) |
| `gemma4_moe` control (92+93) | 3.74189 | 3.70755 | 3.74520 | 3.71733 | 3.72893 | 3.72818 ± 0.01598 | — | +0.01653 | +0.07572 | +0.07523 |
| dense `gemma4_wide` (91) | 3.73381 | 3.69771 | 3.73189 | 3.70565 | 3.68920 | 3.71165 ± 0.02022 | −0.01653 | — | +0.05919 | +0.05870 |
| dense `gemma4_wide+scale24` (100) | 3.65881 | 3.63053 | 3.67116 | 3.65311 | 3.64870 | 3.65246 ± 0.01488 | −0.07572 | −0.05919 | — | −0.00049 |
| `gemma4_moe+PPMI` (93) | 3.64794 | 3.64092 | 3.67038 | 3.64897 | 3.65653 | 3.65295 ± 0.01121 | −0.07523 | −0.05870 | +0.00049 | — |

Per-seed Δ `102_moe_scale24` − control: −0.04812 / −0.03816 / −0.04710 / −0.04748 /
−0.04468. Per-seed Δ `combo` − control: −0.07215 / −0.05609 / −0.05668 / −0.05614 /
−0.05287. Per-seed Δ `combo` − wide+scale24: +0.01093 / +0.02093 / +0.01736 /
+0.00808 / +0.02736 (все 5 хуже).

### Качественные метрики (5 сидов, val)

| вариант | acc | top5 | BPB | MRR | ctx gain | grad norm mean |
|---|---:|---:|---:|---:|---:|---:|
| `gemma4_moe` control | 0.26545 | 0.46312 | 2.27597 | 0.36462 | 0.13069 | 3.624 |
| dense `gemma4_wide` | 0.27354 | 0.46935 | 2.26588 | 0.37121 | 0.11426 | 3.840 |
| dense `gemma4_wide+scale24` | 0.27870 | 0.47795 | 2.22975 | 0.37766 | 0.14580 | 3.191 |
| `102_moe_scale24` | 0.26989 | 0.46845 | 2.24844 | 0.36968 | 0.13739 | 2.884 |
| `102_moe_combo_scale24_cap` | 0.27232 | 0.47153 | 2.24009 | 0.37198 | 0.14103 | 2.969 |
| `gemma4_moe+PPMI` (93) | 0.27899 | 0.47307 | 2.23005 | 0.37642 | 0.15667 | 3.194 |

### Fullval (5 сидов)

| вариант | s1234 | s1235 | s1236 | s1237 | s1238 | mean ± std | Δ к MoE control | Δ к MoE+PPMI (93) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `102_moe_scale24` | 3.76799 | 3.74931 | 3.78009 | 3.76344 | 3.75706 | **3.76358 ± 0.01160** | −0.05305 | +0.02682 |
| `102_moe_combo_scale24_cap` | 3.75730 | 3.73874 | 3.76758 | 3.74166 | 3.76201 | **3.75346 ± 0.01268** | −0.06317 | +0.01670 |
| `gemma4_moe` control (93) | 3.83865 | 3.79222 | 3.82586 | 3.82101 | 3.80539 | 3.81662 ± 0.01811 | — | +0.07987 |
| `gemma4_moe+PPMI` (93) | 3.72986 | 3.72496 | 3.75138 | 3.73150 | 3.74608 | 3.73676 ± 0.01135 | −0.07987 | — |
| dense `gemma4_wide` (91) | — | — | — | — | — | 3.79635 | −0.02027 | — |

Fullval-метрики combo (5 сидов): acc 0.25721 ± 0.00303, top5 0.45855 ± 0.00107,
BPB 2.29993 ± 0.00777, MRR 0.35865 ± 0.00227, ctx 0.11654 ± 0.00648.
Fullval-метрики scale24: acc 0.25469 ± 0.00238, top5 0.45633 ± 0.00200, BPB
2.30613 ± 0.00711, MRR 0.35622 ± 0.00196, ctx 0.11325 ± 0.00914.
Fullval подтверждает порядок val: combo лучше scale24 на 5/5 сидов; оба лучше
control и dense wide; оба хуже MoE+PPMI (93). Fullval для dense
`gemma4_wide+scale24` в D19 не запускался.

## 5. Выводы

**(а) Переносится ли attn-scale фикс на MoE? — Да.** `attn_scale_scalar=24` на
`gemma4_moe` даёт −0.04511 к control (5/5, t=−24.62), fullval −0.05305; на dense
`gemma4_wide` аналогичный фикс даёт −0.05919 (5/5). Направление и значимость те же,
магнитуда на MoE примерно на четверть меньше. `gemma4_moe` действительно унаследовал
`attn_scale_scalar=1.0` — это подтверждено и кодом, и smoke-строкой модели.

**(б) Может ли MoE-конфигурация (масштаб/ёмкость/роутер) конкурировать с dense
`gemma4_wide` и `gemma3`?**
- Лучшая MoE-конфигурация серии — **`gemma4_moe:attn_scale_scalar=24,top_k_experts=4`**:
  **3.66939 ± 0.01414** (5 сидов, fullval 3.75346). Она **уверенно лучше** базового
  `gemma4_moe` (−0.05879, 5/5) и dense `gemma4_wide` без фикса (−0.04226, 5/5).
- Однако она **всё ещё хуже**:
  - dense `gemma4_wide+scale24` (3.65246): **+0.01693** (0/5, t=4.90);
  - `gemma4_moe+PPMI` из 93 (3.65295): **+0.01645** (0/5);
  - `gemma3` reference (3.58861 ± 0.00980): **+0.0808**.
- Из архитектурных изменений MoE без scale24 полезно только top-4 (≈ −0.011 на 2
  сидах, 2/2); top-1 хуже control (+0.005), V2-роутер (softmax+aux, scale 1.0) —
  нейтрален (−0.0015). Per-layer MoE-ширина в конфиге не поддерживается и не
  тестировалась.
- Итог по (б): MoE с исправленным масштабом и top-4 — лучший «чистый» MoE-вариант и
  он обходит dense `gemma4_wide` без фикса, но **не конкурирует** ни с dense
  `gemma4_wide+scale24`, ни с `gemma3`, ни даже с `gemma4_moe+PPMI` (без PPMI).
  Комбинация combo+PPMI не проверялась и является очевидным следующим кандидатом
  (ожидаемо может опуститься ниже 3.64, но это гипотеза).

**(в) Рекомендации:**
1. Для всех пресетов семейства gemma4 (включая `gemma4_wide` и `gemma4_moe`) ставить
   `attn_scale_scalar = head_dim` (для MoE/wide — 24); это доминирующий эффект.
2. Если MoE оставляется: `top_k_experts=4` (тот же бюджет, активная ёмкость 105
   против 63, без роста параметров), `scale24`; top-1 и V2-softmax/aux не дают выгоды.
3. Проверить `102_moe_combo_scale24_cap` + PPMI (5 сидов) и, при желании, top-8 /
   2 shared / большую активную ёмкость на том же бюджете (dense имеет активный FFN
   ~160/320, у MoE даже top-4 активная ёмкость 105 — всё ещё меньше).
4. Пока для бюджета ~1.536M предпочтителен dense `gemma4_wide+scale24` (3.65246) или
   `gemma4_moe+PPMI` (3.65295), а не MoE-архитектурные варианты без PPMI.

## 6. Отклонения / проблемы

- Старый предсобранный `train.exe` (15:32) падал на `gemma4_moe` с exit −1073740791
  (0xC0000409) и пустым логом — пересобран из текущей ветки (код не менялся).
- 2-шаговый smoke с `LLM_WARMUP_STEPS=101` падает (warmup > steps); боевые прогоны
  2000 шагов и smoke с warmup=1 — exit 0.
- Добор 5 сидов для `102_moe_scale24` и `102_moe_combo_scale24_cap` шёл двумя
  параллельными процессами (по 4 потока на 4 логических ядрах): время/сид 1446–2247 с
  (в таблицах 2-сидовых скринингов время честное: 1053–1130 с для combo).
  Значения не затронуты.
- `102_moe_router` шёл медленнее (1222–1277 с/сид) даже в одиночном режиме — вероятно
  внешняя нагрузка/накладные расходы aux-loss; на сравнение влияет только время.
- Per-layer MoE-ширина не поддерживается конфигом — вариант пропущен.
- Полный fullval для dense `gemma4_wide+scale24` отсутствует (не запускался в D19).
- Все 5 экспериментов имеют `experiment.json`; у `102_moe_scale24` и
  `102_moe_combo_scale24_cap` после добора `seeds` = 1234–1238 (плюс сохранены
  `experiment_2seeds.json`, поля `screening_seeds`/`extend_seeds`).

## 7. Файлы

- `results/tessera_progress/102_d11_gemma4_moe/experiment.md` — этот отчёт.
- `results/tessera_progress/102_d11_gemma4_moe/`:
  `summary.py`, `make_summaries.py`, `summary_print.txt`, `summary_2seeds.json`,
  `summary_5seeds.json`, `run_fullval.ps1`, `build_release.log`,
  `smoke_{base,scale24,top1,cap,router,proto,proto2}.log`,
  `fullval_combo/` (5 `*.fullval.json` + логи), `fullval_scale24/` (5 + логи).
- Эксперименты: `results/tessera_progress/102_moe_scale24/` (seed_1234–1238),
  `102_moe_combo_scale24_cap/` (seed_1234–1238), `102_moe_top1/`,
  `102_moe_cap/`, `102_moe_router/` (seed_1234–1235) — `experiment.json`,
  `seed_*/train.log`, чекпоинты `*.llmw` + `*.metrics.json` + CSV истории.
- Логи стадий: `results/tessera_progress/stage_102_moe_*.log`.
