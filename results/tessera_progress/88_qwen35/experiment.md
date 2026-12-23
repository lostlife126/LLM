# 88_qwen35_ema_ppmi — перенос 70 (PPMI-init) и 67 (EMA θ̄) на `qwen35`

## Задача

Проверить переносимость двух механизмов, найденных на Tessera (`tessera_4l_wide_hd64`),
на архитектуру **`qwen35`** (Qwen3.5-стиль в проекте):

- **67 `polyak_ema_selfdistill`**: EMA весов θ̄ (`LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0
  LLM_SELF_DISTILL=0`), финальный val/чекпоинт на θ̄, блок `ema` в metrics.
- **70 `spectral_ppmi_init`**: PPMI/SVD-инициализация tied token-эмбеддинга
  (`LLM_EMB_INIT=<path>`), блок `emb_init` в metrics.

Архитектура `qwen35` (из `src/nn/config.cpp`, метрики qwen35):
`vocab=1024 d_model=64 layers=4 heads=4/2 head_dim=32 ffn=128 ctx=64 norm=rms/pre pos=rope
ffn_kind=swiglu head_dim_override=32 qk_norm interval=4 linear=(2x16,2x16,k4) partial_rope=8
attn_gate tied params=229948`.
Отличия от Tessera `4l_wide_hd64`: d_model=64 (вместо 128), 3 linear-attention слоя (GDN)
+ 1 full-attention слой, qk_norm, partial rope (8), attn_output_gate, `params=229948`
(вместо 1 536 132), tied embedding `vocab × 64`.

Ветка: `mech/88-qwen35-ema-ppmi` (main `2aec245` + cherry-pick `0fc7efe`, `45112c1`).
Коммиты не делались, reference/PLAN/README/summary/IDEAS не менялись.

## Сгенерированный PPMI-init r64

Скрипт-копия `results/tessera_progress/88_qwen35/build_ppmi_init_64.py` (DIM=64, RANK=64,
те же train-only статистики: 411 394 токенов, W=8, shift k=1, p=0.5, RMS=0.02).

- Файл: `results/tessera_progress/88_qwen35/emb_init_ppmi_r64.bin` — **262 144 байта**
  (1024 × 64 float32 LE, row-major), проверено.
- Метаданные: `results/tessera_progress/88_qwen35/emb_init_ppmi_r64.json`.
- PPMI: nnz = 224 368 (21.4%).
- SVD: `sv[0]=152.342`, `sv[63]=18.6379`; энергия top-64 = 61 144.24 из 119 831.74 —
  **energy_explained = 0.51025** (для r128 на d_model=128 было 0.66154).
- Масштаб: raw_rms=0.158228 → scale=0.126400 → rms элементов = 0.020000.
- Геометрия: row_norm mean=0.134897 std=0.086039 [0, 0.420102]; zero_rows_effective=217,
  zero_rows_exact=32; row_cosine mean|.|=0.0803, max=0.9926, min=-0.3041;
  effective_rank=56.79.

## Сборка, тесты, smoke

- Build: vcvars64 + cmake, Clean Release AVX2 (`out\build\msvc-release-avx2`,
  `--target clean` → `--build --parallel 4`): успешно, exit=0, 125/125 целей.
- `llm_tests.exe Model`: **47/47**, exit=0.
- `llm_tests.exe Train`: **49/49**, exit=0.
- Smoke (2 шага, batch 4, seed 1234, Release AVX2, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
  `data\tinyshakespeare.txt`, `qwen35`): все три конфига `exit=0`, `params=229948`,
  `preset=qwen35`; логи в `results/tessera_progress/88_qwen35/smoke/`.
  - (a) EMA: в metrics блок `ema`: `enabled=true beta=0.995 start=0 updates=2
    distance_rel=0.004428 val_loss_theta=6.92393 val_loss_ema=6.93111 val_gain=-0.00718`.
  - (b) PPMI r64: блок `emb_init`: `enabled=true format=float32_le_rowmajor
    vocab_size=1024 dim=64 zero_rows=217 rms=0.02 rms_seed=0.0200318
    cosine_with_seed=0.006654 finite=true`.
  - (c) оба: оба блока присутствуют; `emb_init` идентичен (b), `ema.updates=2`.
  Несовместимости нет: `embedding_rank=0`, tied-эмбеддинг загружается штатно.

## Протокол скрининга и важное замечание о baseline

Команда: `run_stage.ps1 -Experiment <...> -Preset qwen35 -Base qwen35
-Parent reference_5seeds/qwen35 -Seeds ... -GradClip 5.0 -Lr 0.0007`
(steps=2000, batch=16, seq=64, dropout=0, eval_batches=8, Release AVX2, 4 потока,
weight_decay=0.1, warmup=101). Время ≈ 160–195 с/сид.

**Замечание (отклонение от чистоты сравнения):** референсный baseline
`results/reference_5seeds/qwen35` обучен с дефолтными `lr=0.0003`, `grad_clip=1`
(clip fraction ≈ 0.78–0.80, update_ratio ≈ 0.00173), а скрининг по ТЗ — с
`lr=0.0007`, `grad_clip=5` (clip fraction ≈ 0, update_ratio ≈ 0.0034). Поэтому Δ к
reference_5seeds отражает в основном изменение протокола (lr/clip), а не механизм.
Чтобы отделить эффект механизма, дополнительно запущен **matched control**
`88_qwen35_control` с тем же протоколом (lr=0.0007, clip=5) и без env механизмов;
он же добран до 5 сидов. Все прогоны — в `results/tessera_progress/88_qwen35*/`.

## 2-сидовый скрининг (seeds 1234, 1235)

### Per-seed val (8 батчей)

| seed | baseline ref | control (lr7e-4/clip5) | EMA | PPMI r64 | both |
|---:|---:|---:|---:|---:|---:|
| 1234 | 4.30843 | 3.79934 | 3.80601 | **3.76992** | 3.77626 |
| 1235 | 4.27984 | 3.76705 | 3.77789 | **3.73237** | 3.74206 |
| mean ± std | 4.29414 ± 0.02022 | 3.78320 ± 0.02283 | 3.79195 ± 0.01988 | **3.75115 ± 0.02655** | 3.75916 ± 0.02418 |

Δ к reference baseline (2 сида): EMA −0.50219, PPMI −0.53687*, both −0.53498
(*для PPMI показан 5-сидовый mean ниже; 2-сидовый mean = 3.75115, Δ = −0.54299).
Δ к matched control:

| конфиг | 1234 | 1235 | mean Δ | вывод |
|---|---:|---:|---:|---|
| EMA (θ̄) | +0.00667 | +0.01084 | **+0.00875** | хуже control |
| PPMI r64 | −0.02942 | −0.03468 | **−0.03205** | лучше на обоих |
| both (PPMI+EMA θ̄) | −0.02308 | −0.02499 | **−0.02404** | лучше control, но хуже PPMI |

### Метрики 2-сидового скрининга (mean по 1234–1235)

| конфиг | val | acc | top5 | MRR | BPB | ctx gain | grad_norm | update_ratio | сек/сид |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline ref | 4.29414 | 18.58% | 36.15% | 0.2782 | 2.6215 | 0.0475 | 1.678 | 0.00173 | 392.1 |
| control | 3.78320 | 24.47% | 44.66% | 0.3466 | 2.3096 | 0.1289 | 1.785 | 0.00340 | 164.1 |
| EMA | 3.79195 | 24.48% | 44.41% | 0.3453 | 2.3149 | 0.1216 | 1.785 | 0.00340 | 179.4 |
| PPMI | 3.75115 | 25.17% | 45.11% | 0.3520 | 2.2900 | 0.1213 | 1.796 | 0.00347 | 185.7 |
| both | 3.75916 | 25.15% | 45.14% | 0.3510 | 2.2949 | 0.1137 | 1.796 | 0.00347 | 184.4 |

### Диагностика механизмов

- **EMA**: `updates=2000`, `distance_rel=0.0149/0.0137`, `val_loss_theta=3.79934/3.76705`
  — **точно совпадает с control** (EMA не меняет θ-траекторию), а `val_loss_ema
  (θ̄)=3.80601/3.77789` хуже θ на `val_gain = -0.00667 / -0.01085`. Т.е. на qwen35
  EMA θ̄ не помогает: финальный θ немного лучше усреднённого θ̄.
- **PPMI**: во всех 5 сидах `emb_init` одинаков: `dim=64, zero_rows=217, rms=0.0200,
  finite=true`; `cosine_with_seed` в диапазоне −0.0068…+0.0067 (инициализация не зависит
  от seed, как и задумано); train loss тоже ниже control (3.473 vs 3.489).
- **both**: θ-траектория и train_loss бит-в-бит равны PPMI (`val_loss_theta` =
  PPMI val: 3.76992/3.73237), а в отчёт идёт θ̄, который хуже θ на +0.00634/+0.00970.

## Добор до 5 сидов (positive signal: PPMI r64)

Добор `1236–1238` для `88_qwen35_ppmi` и matched control `88_qwen35_control`
(все 5 сидов, val — 8 батчей):

| seed | control | PPMI r64 | Δ (PPMI−control) |
|---:|---:|---:|---:|
| 1234 | 3.79934 | 3.76992 | −0.02942 |
| 1235 | 3.76705 | 3.73237 | −0.03468 |
| 1236 | 3.82296 | 3.80582 | −0.01714 |
| 1237 | 3.77654 | 3.75141 | −0.02513 |
| 1238 | 3.79850 | 3.74596 | −0.05254 |
| **mean ± std** | 3.79288 ± 0.02186 | **3.76110 ± 0.02840** | **−0.03178** (5/5 лучше; paired t ≈ −5.0) |

PPMI vs reference_5seeds: mean 3.76110 vs 4.29797, Δ = **−0.53687**, std 0.02840,
5/5 лучше (но см. замечание о lr/clip). Метрики PPMI 5 сидов: acc 24.90%, top5 44.93%,
MRR 0.3494, BPB 2.2961, ctx gain 0.1081, grad_norm 1.785, update_ratio 0.00346,
время 171.6 ± 14.3 с/сид.

### Fullval (44 батча, 44 352 токена; `eval_checkpoint.exe ... 16 64 -1 <json>`)

| seed | fullval PPMI | fullval control | Δ |
|---:|---:|---:|---:|
| 1234 | 3.86376 | 3.88562 | −0.02186 |
| 1235 | 3.83150 | 3.86838 | −0.03688 |
| 1236 | 3.86260 | 3.88005 | −0.01746 |
| 1237 | 3.85432 | 3.88062 | −0.02629 |
| 1238 | 3.87072 | 3.89685 | −0.02613 |
| **mean ± std** | **3.85658 ± 0.01518** | 3.88230 ± 0.01030 | **−0.02572 ± 0.00721** |

PPMI vs control fullval: 5/5 лучше, paired t = **−7.97**.
PPMI fullval метрики: acc 23.65%, top5 43.91%, MRR 0.3387, BPB 2.3631, ctx gain 0.0969.
Fullval референсного baseline qwen35 в `reference_5seeds` отсутствует.

## Вывод

1. **PPMI/SVD-init (70) переносится на qwen35** и даёт устойчивый положительный
   эффект: против matched control −0.0318 val (5/5 сидов) и −0.0257 fullval (5/5,
   t=−7.97). Против reference baseline Δ=−0.537, но большая часть этой разницы —
   протокол lr=0.0007/clip=5 (control сам даёт −0.505); чистый вклад PPMI ≈ −0.03.
2. **EMA θ̄ (67) на qwen35 не даёт пользы**: θ-траектория совпадает с control, а
   финальный val на θ̄ хуже θ на +0.0067/+0.0109 (2/2 сида). В комбинации both
   результат = PPMI θ, но с отчётом по θ̄, т.е. хуже чистого PPMI на +0.008.
   Рекомендация: для qwen35 EMA не включать.
3. **Рекомендация**: PPMI r64 — да (5 сидов + fullval положительны); EMA — нет;
   дальнейший 5-сидовый прогон `both` не требуется (both = PPMI+деградация EMA).

## Отклонения / проблемы

- **Протокол vs reference baseline**: ТЗ задаёт скрининг с `LLM_GRAD_CLIP=5`,
  `LLM_LR=0.0007`, тогда как `reference_5seeds/qwen35` обучен с `lr=0.0003`,
  `grad_clip=1`. Δ к reference поэтому смешан с эффектом lr/clip; добавлен
  matched control `88_qwen35_control` (5 сидов, fullval) — он не входит в
  reference_5seeds и лежит в `results/tessera_progress/88_qwen35_control/`.
- Первый запуск `run_screening.ps1` с `-Seeds 1234,1235` через `powershell -File`
  неверно распарсил массив (seed=12341235); процесс убит, каталог/лог удалены,
  скрипт исправлен (seeds зашиты), все результаты получены заново.
- `both` и `ema` добор до 5 сидов не делались осознанно: EMA отрицателен/нейтрален,
  both = PPMI θ + ухудшение от θ̄; 2-сидовый вывод однозначен.
- Скрипты/логи:
  `results/tessera_progress/88_qwen35/{build_ppmi_init_64.py, emb_init_ppmi_r64.bin,
  emb_init_ppmi_r64.json, run_screening.ps1, run_extend5.ps1, analyze_qwen35.py,
  smoke/, build_release.log, test_model.log, test_train.log, screening_driver.log,
  control_driver.log, extend5_driver.log}`;
  результаты: `results/tessera_progress/88_qwen35_{ema,ppmi,both,control}/`;
  stage-логи: `results/tessera_progress/stage_88_qwen35_*.log`.
