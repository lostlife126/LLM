# 99_a4 — PPMI-init на других MoE/гибридных пресетах (A4)

Ветка: `mech/99-a4-ppmi-moe` (от `mech/96-a1-ppmi-limits`, `abc4fb3`).
Код не менялся; всё выключено по умолчанию. Протокол скрининга:
TinyShakespeare, `data/shakespeare-1024.bpe`, 2000 шагов, batch 16, seq 64,
dropout 0, `eval_batches=8`, Release AVX2, 4 потока, `lr=7e-4`,
`grad_clip=5`, `wd=0.1`, `warmup=100` (дефолт, как в 94/95–98).
Reference-протокол (`lr=3e-4, clip=1, warmup=101`) не использовался.
`LLM_EMA*` во всех запусках очищались; `LLM_EMB_INIT` выставлялся только
в `_ppmi`.

## 1. Инспекция пресетов

| Пресет | d_model | vocab | tie_embeddings | params total (trainable) | Архитектура | Время/сид (скрининг, 2 параллельно) |
|---|---:|---:|---|---:|---|---:|
| `deepseek_v2` | 128 | 1024 | true | 1 530 592 (1 530 592) | 6 слоёв, MLA (rank 16, rope 16), MoE 8 routed top-2 + 2 shared (h=38), aux-loss 0.01, SwiGLU, pre-RMSNorm | 1248–1874 с |
| `deepseek_v3` | 128 | 1024 | true | 1 538 320 (1 538 272) | 6 слоёв, MLA, MoE 8 routed top-2 + 1 shared (h=41), sigmoid score, routed_scale 2.5, balance bias 0.001, MTP depth 1 / weight 0.3 | 1144–1831 с |
| `tessera_hybrid` | 64 | 1024 | true | 229 948 (229 948) | 4 слоя, GDN + full attention 3:1 (`interval=4`, `layer_linear_attention={1,1,1,0}`), heads 4/2, head_dim 32, ffn 128, qk_norm, partial RoPE 8, attn output gate | 247–337 с |
| `tessera_wide_hybrid` | 128 | 1024 | true | 1 534 712 (1 534 712) | 8 слоёв, 6 GDN + 2 full attention (3:1), heads 4/2, head_dim 64, ffn 329, qk_norm, partial RoPE 8, attn output gate | 1098–1185 с |

Найденные/отсутствующие пресеты:
- `mixtral_moe` в `src/nn/config.cpp` на этой ветке **отсутствует**.
- `31_hybrid` из PLAN — это `31_budget_wide_hybrid`, пресет **`tessera_wide_hybrid`**
  (подтверждено `31_budget_wide_hybrid/experiment.json`).
- `deepseek_mla` — MLA без MoE (dense), в A4-скрининги не входит.
- `qwen35` — гибридный (GDN), уже проверялся в 88; `gemma4_moe` в текущем
  `src/nn/config.cpp` не зарегистрирован (результаты 92/93 получены в другом
  состоянии кода/ветке).

Все четыре A4-пресета — **tied** (`tie_embeddings=true`). Поэтому
`LLM_EMB_INIT` применялся к `token_embedding_` (и через tie — к выходному
`lm_head`); untied-ветка `apply_emb_init_from_file` (код 96) здесь не
задействована.

## 2. PPMI-файлы

Метод A1 (лучший по 94): PPMI W=8, k=1, p=0.5, rank=min(128,d_model),
элементный RMS=0.04, статистика только по train (первые 90% токенов,
411 394 из 457 105), PPMI nnz=224 368 (density 0.213974).

| Файл | dim | rank | energy_explained | raw_rms | scale | rms | row_norm mean [min; max] | zero_rows (<1e-8; exact 0) | bytes |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `emb_init_ppmi_r64_rms04.bin` | 64 | 64 | 0.510251 | 0.158228 | 0.252800 | 0.040000 | 0.269794 [0; 0.840203] | 217 (32) | 262 144 |
| `emb_init_ppmi_r128_rms04.bin` | 128 | 128 | 0.661536 | 0.143950 | 0.277875 | 0.040000 | 0.385372 [0; 1.040015] | 217 (32) | 524 288 |

Эффективный ранг: 56.79 (r64), 116.43 (r128).
Метаданные: `emb_init_ppmi_r64_rms04.json`, `emb_init_ppmi_r128_rms04.json`,
сводка `ppmi_files_summary.json`; генератор `generate_ppmi.py`.

Воспроизводимость (проверено в `generate_ppmi.py`, `ppmi_files_summary.json`):
- d=128 rms=0.02 (base) — **бит-в-бит** совпадает с
  `94_a1_ppmi_sweep/emb_init_base.bin` (`max_abs_diff=0`);
- d=128 rms=0.04 — **бит-в-бит** совпадает с
  `94_a1_ppmi_sweep/emb_init_rms2.bin` (`max_abs_diff=0`);
  отличие от `base*2` — 1.4e-45 (округление float32).

## 3. Сборка, тесты, smoke

- **Clean Debug** (`out/build/msvc`, `build_96_dbg.bat`, log
  `results/tessera_progress/99_a4_dbg_clean_build.log`): exit=0.
- **Clean Release AVX2** (`out/build/msvc-release-avx2`, `build_96_rel.bat`,
  log `results/tessera_progress/99_a4_release_clean_build.log`): exit=0.
- `llm_tests Model` и `llm_tests Train`:
  - Release: 50/50 и 50/50, 0 ошибок (`99_a4_test_model_rel.log`,
    `99_a4_test_train_rel.log`);
  - Debug: 50/50 и 50/50, 0 ошибок (`99_a4_test_model_dbg.log`,
    `99_a4_test_train_dbg.log`).
- Smoke 2 шага (Release AVX2, seed 1234, batch 16, dropout 0), 8 запусков
  (`smoke/`): все `exit=0`, метрики записаны.
  - ctrl: `emb_init` в metrics отсутствует;
  - ppmi: `emb_init.enabled=true`, `blend=1.0`, `rms=0.04`, `rms_file=0.04`,
    `zero_rows=217`, `finite=true`; d=64 использует r64-файл, d=128 — r128-файл.
  - params в smoke совпадают с таблицей п.1 (deepseek_v2 1 530 592,
    deepseek_v3 1 538 320, tessera_hybrid 229 948, tessera_wide_hybrid 1 534 712).

## 4. Скрининг 2 сида (1234, 1235)

Метрики — validation на 8 батчах (trainer validation_final), Δ = ppmi − ctrl.

| Пресет | Сид | ctrl val | ppmi val | Δ val | ctrl acc / top5 / BPB | ppmi acc / top5 / BPB | ctrl sec | ppmi sec |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `deepseek_v2` | 1234 | 3.49456 | 3.45837 | −0.03619 | 27.82% / 48.83% / 2.1334 | 28.41% / 49.69% / 2.1113 | 1686.8 | 1874.3 |
| `deepseek_v2` | 1235 | 3.45733 | 3.43269 | −0.02464 | 28.62% / 49.52% / 2.1106 | 29.30% / 50.15% / 2.0956 | 1701.5 | 1591.5 |
| `deepseek_v2` | mean±std | 3.47594±0.02633 | 3.44553±0.01816 | **−0.03041±0.00817** | | | | |
| `deepseek_v3` | 1234 | 3.52969 | 3.45018 | −0.07951 | 26.97% / 48.09% / 2.1548 | 28.58% / 49.79% / 2.1063 | 1697.5 | 1677.2 |
| `deepseek_v3` | 1235 | 3.50113 | 3.44091 | −0.06022 | 27.83% / 48.28% / 2.1374 | 29.03% / 49.49% / 2.1006 | 1718.8 | 1830.9 |
| `deepseek_v3` | mean±std | 3.51541±0.02019 | 3.44555±0.00655 | **−0.06986±0.01364** | | | | |
| `tessera_hybrid` | 1234 | 3.79918 | 3.73538 | −0.06380 | 23.76% / 44.51% / 2.3193 | 25.66% / 45.18% / 2.2804 | 336.6 | 318.2 |
| `tessera_hybrid` | 1235 | 3.75778 | 3.70172 | −0.05606 | 25.76% / 45.03% / 2.2940 | 25.98% / 45.70% / 2.2598 | 276.8 | 289.0 |
| `tessera_hybrid` | mean±std | 3.77848±0.02927 | 3.71855±0.02380 | **−0.05993±0.00547** | | | | |
| `tessera_wide_hybrid` | 1234 | 3.39775 | 3.39229 | −0.00546 | 30.11% / 50.93% / 2.0743 | 30.38% / 51.08% / 2.0709 | 1136.7 | 1185.0 |
| `tessera_wide_hybrid` | 1235 | 3.37224 | 3.37057 | −0.00167 | 30.98% / 51.43% / 2.0587 | 30.90% / 51.53% / 2.0577 | 1145.8 | 1098.0 |
| `tessera_wide_hybrid` | mean±std | 3.38499±0.01804 | 3.38143±0.01536 | **−0.00357±0.00268** | | | | |

Итог скрининга: `deepseek_v2`, `deepseek_v3`, `tessera_hybrid` — PPMI лучше
ctrl на обоих сидах с большим запасом (mean Δ ≤ −0.005) → добор до 5 сидов
и fullval. `tessera_wide_hybrid` — формально оба сида чуть лучше, но
|mean Δ| = 0.00357 < 0.005 (t≈−1.88) → слабый/шумовой сигнал, оставлены
2 сида, fullval не делался.

## 5. Добор до 5 сидов (1234–1238) и fullval

Добор выполнен для `deepseek_v2`, `deepseek_v3`, `tessera_hybrid` (matched
control и ppmi, сиды 1236–1238 добавлены; 1234–1235 переиспользованы).

### 5.1 Validation (trainer, 8 батчей)

| Пресет | Компонент | s1234 | s1235 | s1236 | s1237 | s1238 | mean±std |
|---|---|---:|---:|---:|---:|---:|---|
| `deepseek_v2` | ctrl | 3.49456 | 3.45733 | 3.46916 | 3.44797 | 3.49207 | 3.47222±0.02069 |
| `deepseek_v2` | ppmi | 3.45837 | 3.43269 | 3.42924 | 3.43967 | 3.44542 | 3.44108±0.01151 |
| `deepseek_v2` | Δ | −0.03619 | −0.02464 | −0.03992 | −0.00830 | −0.04665 | **−0.03114±0.01506** (t=−4.62, 5/5) |
| `deepseek_v3` | ctrl | 3.52969 | 3.50113 | 3.48532 | 3.49329 | 3.49205 | 3.50030±0.01736 |
| `deepseek_v3` | ppmi | 3.45018 | 3.44091 | 3.48368 | 3.42971 | 3.44715 | 3.45033±0.02023 |
| `deepseek_v3` | Δ | −0.07951 | −0.06022 | −0.00164 | −0.06358 | −0.04490 | **−0.04997±0.02968** (t=−3.76, 5/5) |
| `tessera_hybrid` | ctrl | 3.79918 | 3.75778 | 3.82665 | 3.77219 | 3.78929 | 3.78902±0.02636 |
| `tessera_hybrid` | ppmi | 3.73538 | 3.70172 | 3.72141 | 3.71374 | 3.70804 | 3.71606±0.01301 |
| `tessera_hybrid` | Δ | −0.06380 | −0.05606 | −0.10524 | −0.05845 | −0.08125 | **−0.07296±0.02056** (t=−7.94, 5/5) |

Средние по 5 сидам (ppmi/ctrl):
- `deepseek_v2`: acc 28.23%→29.01%, top5 49.03%→49.78%, BPB 2.1197→2.1007; Δ mean −0.03114.
- `deepseek_v3`: acc 27.88%→28.82%, top5 48.60%→49.36%, BPB 2.1369→2.1064; Δ mean −0.04997.
- `tessera_hybrid`: acc 24.49%→25.59%, top5 44.48%→45.61%, BPB 2.3131→2.2686; Δ mean −0.07296.

(Время/сид по 5 сидам лежит в диапазонах таблицы п.1: deepseek 1144–1874 с,
tessera_hybrid 247–337 с; файлы метрик — в `99_a4_<preset>_{ctrl,ppmi}/seed_*/`.)

### 5.2 Fullval (`eval_checkpoint`, 16×64, полный val, 44 батча / 44 352 токена)

| Пресет | cfg | fullval loss mean±std | acc | top5 | BPB | MRR | ctx gain |
|---|---|---:|---:|---:|---:|---:|---:|
| `deepseek_v2` | ctrl | 3.58735±0.02792 | 26.46% | 47.79% | 2.1982 | 0.3705 | 0.1313 |
| `deepseek_v2` | ppmi | 3.55281±0.01137 | 27.33% | 48.46% | 2.1770 | 0.3785 | 0.1448 |
| `deepseek_v2` | Δ | **−0.03454±0.01823** (t=−4.24, 5/5) | | | | | |
| `deepseek_v3` | ctrl | 3.60678±0.02126 | 26.21% | 47.52% | 2.2101 | 0.3681 | 0.1351 |
| `deepseek_v3` | ppmi | 3.55176±0.01289 | 27.08% | 48.46% | 2.1763 | 0.3770 | 0.1494 |
| `deepseek_v3` | Δ | **−0.05502±0.02493** (t=−4.93, 5/5) | | | | | |
| `tessera_hybrid` | ctrl | 3.88118±0.01198 | 23.38% | 43.33% | 2.3782 | 0.3350 | 0.0939 |
| `tessera_hybrid` | ppmi | 3.82069±0.01130 | 24.40% | 44.60% | 2.3411 | 0.3462 | 0.1032 |
| `tessera_hybrid` | Δ | **−0.06049±0.02060** (t=−6.56, 5/5) | | | | | |

Fullval Δ по сидам:
- `deepseek_v2`: s1234 −0.05203, s1235 −0.01799, s1236 −0.04557, s1237 −0.01188, s1238 −0.04524.
- `deepseek_v3`: s1234 −0.09421, s1235 −0.03758, s1236 −0.03021, s1237 −0.05291, s1238 −0.06019.
- `tessera_hybrid`: s1234 −0.07693, s1235 −0.04492, s1236 −0.07225, s1237 −0.03218, s1238 −0.07617.

Сводки: `summary_screening.json`, `summary_fullval.json`; JSON-ы fullval —
`fullval_<preset>_{ctrl,ppmi}/<cfg>_s<seed>.fullval.json`.

## 6. Выводы

1. **PPMI-init (W=8,k=1,p=0.5,rank=min(128,d_model),RMS=0.04) переносится
   на все проверенные MoE/гибридные пресеты, кроме `tessera_wide_hybrid`**:
   - `deepseek_v3` (MLA + MoE + MTP): Δ trainval −0.04997, fullval −0.05502, 5/5 сидов.
   - `tessera_hybrid` (GDN 3:1, d=64): Δ trainval −0.07296, fullval −0.06049, 5/5.
   - `deepseek_v2` (MLA + MoE): Δ trainval −0.03114, fullval −0.03454, 5/5.
   - `tessera_wide_hybrid` (GDN 3:1, d=128, 8 слоёв): Δ trainval −0.00357
     (оба сида в плюс, но ниже порога 0.005, t=−1.88); эффект практически
     в пределах шума, 2 сида, fullval не делался.
2. **Совпадение с предыдущими работами**: знак и устойчивость совпадают с
   70 (Spectrum PPMI) и 88–93. В частности, для `gemma4_moe` (93) PPMI дал
   screening Δ −0.07523 (5/5) и fullval Δ −0.07987 (5/5) — наш `deepseek_v3`
   и `tessera_hybrid` дают эффект того же порядка; `deepseek_v2` несколько
   слабее, но тоже устойчив. Для `qwen35`/`gemma3`/`gemma4` PPMI также был
   положительным (88–90); A4 показывает, что перенос не зависит от семейства
   (MLA/MoE/GDN) и от d_model=64/128 при rank=min(128,d_model) и RMS=0.04.
3. **Рекомендация**: включать PPMI-init как дешёвую инициализацию для
   `deepseek_v2`, `deepseek_v3`, `tessera_hybrid` (tied embeddings; код 70/96
   уже поддерживает и untied lm_head). Для `tessera_wide_hybrid` эффект пока
   не доказан (в пределах шума) — для него либо оставить baseline, либо
   проверить отдельно (больше сидов / иной rank/RMS).

## 7. Отклонения / проблемы

- `mixtral_moe` отсутствует в `src/nn/config.cpp` — проверить не удалось
  (зафиксировано).
- `31_hybrid` = `tessera_wide_hybrid` (см. п.1).
- `gemma4_moe` в текущем `config.cpp` не найден; использованы только
  зарегистрированные на ветке пресеты.
- `tessera_wide_hybrid` не добран до 5 сидов и без fullval — причина: mean Δ
  −0.00357 > −0.005, сигнал слабый (оба сида в плюс, но в пределах шума).
- Все A4-пресеты tied → ветка untied `lm_head` в A4 не проверялась (она
  проверена в 96).
- Сборки/тесты/скрининги выполнялись без изменений кода; `results/reference_5seeds/`,
  `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md` не менялись; коммитов не делалось.
- Время обучения deepseek-пресетов существенно больше (до ~1900 с/сид при
  2 параллельных обучениях на 4 логических ядрах), чем у `tessera_hybrid`.

## Артефакты

- Скрипты: `generate_ppmi.py`, `run_smokes.ps1`, `run_screening_one.ps1`,
  `run_fullval_one.ps1`, `analyze_summary.py`, `analyze_fullval.py`,
  `summarize_smoke.py`.
- Данные: `emb_init_ppmi_r{64,128}_rms04.bin/.json`, `ppmi_files_summary.json`,
  `smoke/` + `smoke_summary.json`, `summary_screening.json`,
  `summary_fullval.json`, `fullval_<preset>_{ctrl,ppmi}/`, driver-логи
  `driver_*.log`, `fullval_driver_*.log`.
- `experiment.json` — в каждой `results/tessera_progress/99_a4_<preset>_{ctrl,ppmi}/`.
- Логи Clean-сборок/тестов — `results/tessera_progress/99_a4_*_{dbg,rel}.log`.
