# 67_polyak_ema_selfdistill - Polyak-Ruppert EMA весов + self-distillation

## Гипотеза

Аудит `28_4l` (`tessera_4l_wide_hd64`, 1 536 132 параметра, 2000 шагов)
показал реальное переобучение: overfit gap 0.32-0.49, train_final 3.079/2.897
против val 3.395/3.388, лучший val на шаге 1800-2000, dropout=0 при ~7 эпохах.
Стохастическая аппроксимация (Polyak-Ruppert) усредняет итераты:
`θ̄ ← β_t·θ̄ + (1−β_t)·θ`, что уменьшает дисперсию финальной точки и должно
дать лучший val без изменения архитектуры, числа параметров, инференса и
формата чекпоинта (`kVersion=22`).

Prior-art: Polyak-Ruppert averaging - Ruppert, 1988; Polyak & Juditsky, 1992;
EMA весов / SWA - Izmailov et al., 2018; self-distillation / mean teacher -
Tarvainen & Valpola, 2017. В этой ветке реализован и проскринирован чистый
вариант **EMA-eval only**; self-distillation оставлен флагом и отклоняется
при ненулевом весе (см. «Отклонения»).

## Конфигурация

- Preset: `tessera_4l_wide_hd64`, `ModelConfig` и `kVersion=22` не менялись;
  параметров **1 536 132** (совпадает с `28_4l`).
- Override обучения: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`
  (`weight_decay=0.1`, `warmup_steps=101`) - как в `28_4l`.
- Env EMA (выставлены в PowerShell перед `run_stage.ps1`; при выключенном
  `LLM_EMA` артефакты и обучение бит-в-бит как раньше):
  - `LLM_EMA=1` - включить EMA (по умолчанию выключено);
  - `LLM_EMA_BETA=0.995` - β (допустимо `[0, 1)`);
  - `LLM_EMA_START=0` - номер шага (0-based), с которого ведётся EMA;
  - `LLM_SELF_DISTILL=0` - вес KL(p_θ ‖ p_θ̄); ненулевое значение
    отклоняется явной ошибкой (механизм не реализован).
- Warmup EMA: `β_t = min(β, 1 − 1/(t+1))`, где `t` - номер обновления EMA
  с нуля (0, 1, 2, ...). Ранние обновления дают точное среднее итератов
  (`t=0: β=0` → `θ̄=θ_1`; `t=1: 0.5` → среднее двух и т.д.), затем выход
  на постоянное β; деления на ноль нет.
- Инициализация: `θ̄ = θ_0`; обновление после `optimizer.step` на каждом
  шаге `step >= ema_start`. При `ema_start=0` и β=0.995 на шаге 2000
  вес θ₀ пренебрежимо мал, эффективное окно ~последние 200 шагов.
- Данные/протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов,
  batch 16, seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`,
  Release AVX2, 4 потока. Скрининг: сиды 1234, 1235.
- База: `28_budget_4l_wide_hd64` (1234=3.39530, 1235=3.38752,
  mean 3.39141 ± 0.00550).

## Реализация

- `src/train/trainer.h`:
  - `TrainConfig`: `ema=false`, `ema_beta=0.999`, `ema_start=0`,
    `self_distill_weight=0.0` (все по умолчанию выключены);
  - `TrainReport`: `ema_enabled`, `ema_beta`, `ema_start`, `ema_updates`,
    `ema_distance_l2`, `ema_distance_rms`, `ema_distance_rel`,
    `ema_theta_norm`, `ema_weight_norm`, `ema_val_loss_theta`,
    `ema_val_loss_ema`, `ema_parameter_count`;
  - объявлена `ema_decay_at(beta, update_index)`.
- `src/train/trainer.cpp`:
  - `ema_update_weights` - `θ̄ ← β_t·θ̄ + (1−β_t)·θ` по всем обучаемым
    параметрам (`optimizer.parameters()`), `ema_copy_weights` - запись θ̄ в
    параметры модели, `ema_distance_stats` - L2/RMS/нормы;
  - при `ema=true` перед циклом снимается `θ̄ = θ_0`; в цикле после
    `optimizer.step` (и `update_moe_balance_bias`) при `step >= ema_start`
    выполняется обновление с `β_t = ema_decay_at(beta, ema_updates)`;
    при `ema=false` ни одна из веток не выполняется - RNG, шаги и
    чекпоинты не меняются;
  - **финальный val**: промежуточные замеры (200, 400, ..., 1800) остаются
    на `θ` (кривая обучения не искажается). После цикла при включённом EMA
    веса модели заменяются на `θ̄`, считается `evaluate_detailed` на `θ̄`
    с теми же `eval_batches`, и последняя запись `validation_history`
    (шаг 2000) заменяется на этот замер; обновляются
    `final_validation_loss` / `final_validation_stats` / `final_*accuracy`
    и quality-поля. Старый val на `θ` сохраняется в `ema_val_loss_theta`,
    новый - в `ema_val_loss_ema`; если val на `θ̄` лучше `best_validation_loss`,
    `best_step` = 2000;
  - **чекпоинт**: при включённом EMA в конце обучения (шаг `stop_step`)
    безусловно сохраняется чекпоинт с весами `θ̄` (перезаписывает
    возможный `keep_best`-чекпоинт с `θ`); формат `*.llmw` не менялся -
    v22, те же тензоры. Модель после `train()` остаётся на `θ̄`;
  - диагностика и stdout-строка `ema: beta=... start=... updates=...
    dist_l2=... dist_rms=... rel=... val_theta=... val_ema=...`;
  - resume с включённым EMA явно отклоняется через `LLM_CHECK_MSG`
    (снимок `*.resume` не хранит `θ̄`); resume с выключенным EMA работает
    как раньше;
  - `self_distill_weight > 0` при включённом EMA отклоняется явной ошибкой;
    `ema_beta` вне `[0, 1)` и отрицательный `ema_start` отклоняются.
- `apps/train.cpp`: чтение env `LLM_EMA`, `LLM_EMA_BETA`, `LLM_EMA_START`,
  `LLM_SELF_DISTILL`; при `report.ema_enabled` в `metrics.json` пишется
  top-level блок `ema` (`enabled`, `beta`, `start`, `updates`,
  `parameter_count`, `distance_l2`, `distance_rms`, `distance_rel`,
  `theta_norm`, `weight_norm`, `val_loss_theta`, `val_loss_ema`,
  `val_gain`). При выключенном EMA блок не пишется - metrics.json
  бит-в-бит совпадает с baseline.
- `tests/test_ema.cpp` + `CMakeLists.txt`: 4 новых теста:
  - `Train.EmaDecayWarmupAndEdges` - формула warmup (`β_0=0`, `β_1=0.5`,
    `β_2=2/3`), монотонность, нет NaN/деления на ноль, выход на β;
  - `Train.EmaDisabledMatchesBaselineBitForBit` - `train_loss`,
    `grad_norm`, `update_ratio`, `final_validation_loss` и **байты
    чекпоинта** совпадают с baseline при `ema=false`;
  - `Train.EmaFinalValidationUsesAveragedWeights` - при β=0 `θ̄=θ`
    (distance_rms=0) и финальный val равен обычному; при
    `ema_start=steps` обновлений 0, `θ̄=θ_0` и финальный val совпадает
    с eval на инициализации (доказывает, что финальный val считается на `θ̄`);
  - `Train.EmaTrainWorksDeterministicAndCheckpointRoundtrip` - 30 шагов,
    `ema_beta=0.95`, `ema_start=5`: loss конечен, `θ̄≠θ`, детерминизм
    (два запуска совпадают бит-в-бит), чекпоинт v22 читается, eval на
    загруженном чекпоинте совпадает с `final_validation_loss`, логиты
    после roundtrip совпадают с моделью (веса `θ̄`).
- Модель, `ModelConfig`, инференс, `serialize/checkpoint.*` не менялись.

### Отклонения/ограничения

- **Self-distillation `KL(p_θ‖p_θ̄)` не реализован**: env-флаг
  `LLM_SELF_DISTILL` читается и проверяется, но ненулевой вес отклоняется
  ошибкой (а не игнорируется молча). Скрининг - чистый EMA-eval, самый
  безопасный вариант (модель/траектория обучения не меняются).
- `ema_beta=1` запрещён: при инициализации θ₀ это дало бы замороженный
  начальный вес; допустимо `[0, 1)`. Выбран β=0.995.
- Resume с EMA не поддерживается (явный отказ); `*.resume` не менялся.
- При EMA чекпоинт в конце - всегда `θ̄`, даже если `keep_best` ранее
  сохранял `θ`; `best_validation_loss/best_step` считаются по истории
  (в обоих сидах лучший val - финальный θ̄, шаг 2000).
- `final_train_stats`/`train_final` остаются от `θ` (последний обучающий
  форвард), `overfit_gap_final = val(θ̄) − train(θ)`; поскольку train-кривая
  не меняется, улучшение gap равно выигрышу EMA.
- Старые smoke-артефакты `out/build/smoke_struct/ema.llmw*` от прошлого
  запуска были удалены перед smoke (иначе существующий `*.resume` штатно
  отклоняется как EMA+resume); сам smoke перезаписан.

## Тесты, сборки, smoke

- Clean Debug (`out\build\msvc`, `--target clean`, затем `llm_tests`):
  `Model` **44/44**, `Train` **48/48** (+4 новых EMA-теста), 0 падений.
- Clean Release AVX2 (`out\build\msvc-release-avx2`, `--target clean`,
  полная сборка): `Model` **44/44**, `Train` **48/48**, 0 падений.
- `Train.ReadsOlderCheckpointFormat` не тронут (формат v22 не менялся).
- Smoke (Release AVX2, `tessera_4l_wide_hd64`, 2 шага, batch 4, dropout 0,
  seed 1234, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, `LLM_EMA=1`,
  `LLM_EMA_BETA=0.995`, `LLM_EMA_START=0`, `LLM_SELF_DISTILL=0`,
  чекпоинт `out\build\smoke_struct\ema.llmw`):
  `exit=0`, `params=1536132`, stdout:
  `ema: beta=0.995000 start=0 updates=2 dist_l2=0.308558
  dist_rms=2.489561e-04 rel=5.503359e-03 val_theta=6.8401 val_ema=6.8725`;
  в `metrics.json` присутствует блок `ema` (`enabled=true`, `updates=2`,
  `distance_l2=0.308558`, `val_loss_theta=6.84006`,
  `val_loss_ema=6.87247`, `val_gain=-0.0324` - на 2 шагах warmup EMA ещё
  не усреднил, это ожидаемо).
- Проверка отказов (Release `train.exe`): запуск с `LLM_EMA=1` на пути с
  существующим `*.resume` завершается ненулевым кодом без обучения;
  запуск с `LLM_EMA=1`, `LLM_SELF_DISTILL=0.1` также отклоняется
  ненулевым кодом.

## Скрининг (2 сида, 1234-1235)

Команда: `run_stage.ps1 -Experiment '67_polyak_ema_selfdistill' -Preset
'tessera_4l_wide_hd64' -Base 'tessera_4l_wide_hd64' -Parent
'28_budget_4l_wide_hd64' -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`
с env `LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0 LLM_SELF_DISTILL=0`.
Оба сида завершились `exit=0`, `metrics=True`, `params=1536132`.

| seed | val loss (EMA) | `28_4l` | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm mean | update_ratio mean | clip | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.38634 | 3.39530 | −0.00897 | 29.56 | 30.31% | 50.66% | 0.4042 | 2.0673 | 0.1902 | 1.7131 | 0.002263 | 0 | 630.7 |
| 1235 | 3.37493 | 3.38752 | −0.01259 | 29.22 | 30.93% | 50.58% | 0.4077 | 2.0603 | 0.2044 | 1.7153 | 0.002289 | 0 | 569.6 |
| **mean ± std** | **3.38064 ± 0.00807** | **3.39141 ± 0.00550** | **−0.01078** | 29.39 | 30.62% | 50.62% | 0.4059 | 2.0638 | 0.1973 | 1.7142 | 0.002276 | 0 | 600.1 |

Сравнение с `28_4l` по качеству (mean): acc 30.62% против 30.08%
(+0.54 п.п.), top5 50.62% против 50.66% (−0.04 п.п.), MRR 0.4059 против
0.4033 (+0.0026), BPB 2.0638 против 2.0704 (−0.0066), context gain 0.1973
против 0.1976 (без изменений). `grad_norm_mean` и `update_ratio_mean`
совпадают с базой (траектория обучения не меняется); `clip=0`;
`grad_norm_max` 3.196/3.212. Среднее время 600.1 с против 638.0 с у базы
(−6%; EMA добавляет лишь ~2·1.5M float-операций на шаг, разница в основном
от загрузки машины/4 потоков).

### Диагностика EMA по сидам

| seed | beta | start | updates | dist_l2 | dist_rms | dist_rel | ‖θ‖ | ‖θ̄‖ | val_theta | val_ema | val_gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 0.995 | 0 | 2000 | 1.07164 | 8.646e-4 | 1.435% | 74.655 | 74.424 | 3.39530 | 3.38634 | +0.00897 |
| 1235 | 0.995 | 0 | 2000 | 1.05742 | 8.532e-4 | 1.419% | 74.494 | 74.247 | 3.38752 | 3.37493 | +0.01259 |

`θ̄` заметно отличается от `θ` (RMS ~8.5e-4, относительное ~1.4%), при этом
val на `θ̄` лучше val на `θ` ровно на `val_gain` на обоих сидах.

### Loss по шагам и переобучение

| seed | 400 | 800 | 1200 | 1600 | 1800 | 2000 (θ→θ̄) | train_final | overfit gap (θ / θ̄) | best_step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 EMA | 4.1885 | 3.7374 | 3.5029 | 3.4252 | 3.4023 | 3.3953 → **3.3863** | 3.07875 | 0.3166 → **0.3076** | 2000 |
| 1234 база | 4.1885 | 3.7374 | 3.5029 | 3.4252 | 3.4023 | 3.3953 | 3.07875 | 0.3166 | 2000 |
| 1235 EMA | 4.1868 | 3.6790 | 3.5216 | 3.4158 | 3.3844 | 3.3875 → **3.3749** | 2.89683 | 0.4907 → **0.4781** | 2000 |
| 1235 база | 4.1868 | 3.6790 | 3.5216 | 3.4158 | 3.3844 | 3.3875 | 2.89683 | 0.4907 | 1800 |

Промежуточные замеры (200-1800) совпадают с базой - они на `θ`, как и
задумано; финальный замер на шаге 2000 заменён на `θ̄`. На 1235 EMA-финал
(3.37493) лучше даже лучшего промежуточного val базы (3.38443 на шаге 1800).

## Вывод

**Польза** (скромная, но на обоих сидах): mean val loss **3.38064 ± 0.00807**
против **3.39141 ± 0.00550** у `28_4l`, Δ **−0.01078** (−0.32% относительно).
Оба сида улучшились (1234: −0.00897, 1235: −0.01259), Δ превышает
разброс по сидам (std 0.00807). BPB, MRR и accuracy улучшились; top5 и
context gain - на уровне шума. Overfit gap уменьшился ровно на величину
выигрыша EMA (0.3166→0.3076 и 0.4907→0.4781), при этом train-кривая и
динамика (grad_norm, update_ratio, clip=0) не менялись.

Механизм пост-хок: EMA не влияет на обучение и не добавляет риска, стоит
почти ничего по времени, не меняет модель/инференс/формат чекпоинта (v22)
и выключен по умолчанию. **Стоит 5 сидов/fullval** для подтверждения;
дополнительно можно проверить β=0.99/0.997 (окно усреднения) и отдельным
экспериментом - self-distill (в этой ветке не реализован).

## Артефакты

- `results/tessera_progress/67_polyak_ema_selfdistill/experiment.json`,
  `seed_1234/`, `seed_1235/` (`train.log`, чекпоинты, `*.metrics.json`,
  `*.history.csv`, `*.validation.csv`, `*.layers.csv`),
  `results/tessera_progress/stage_67_polyak_ema_selfdistill.log`.
- Код: `src/train/trainer.h`, `src/train/trainer.cpp`, `apps/train.cpp`,
  `tests/test_ema.cpp`, `CMakeLists.txt`.
- Smoke: `out/build/smoke_struct/ema.llmw*`, `out/build/smoke_struct/ema.log`.

## Добор 5 сидов 1234–1238 + fullval (23.12.2026)

| seed | val 67 | val `28_4l` | Δ | fullval 67 | fullval `28_4l` | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 1234 | 3.38634 | 3.39530 | −0.00896 | 3.50204 | 3.51047 | −0.00844 |
| 1235 | 3.37493 | 3.38752 | −0.01259 | 3.47727 | 3.48972 | −0.01246 |
| 1236 | 3.38563 | 3.39431 | −0.00868 | 3.50409 | 3.51658 | −0.01249 |
| 1237 | 3.39899 | 3.40689 | −0.00790 | 3.50230 | 3.50640 | −0.00410 |
| 1238 | 3.39233 | 3.40171 | −0.00938 | 3.49572 | 3.50392 | −0.00820 |
| **mean ± std** | **3.38764 ± 0.00892** | 3.39715 ± 0.00741 | **−0.00950** | **3.49628 ± 0.01109** | 3.50542 ± 0.01000 | **−0.00914** |

- 5/5 сидов лучше и по val (8 батчей), и по fullval; paired t = −11.75;
- BPB 2.06808 против 2.07388, acc 30.57% против 30.31%, MRR 0.40567 против
  0.40383, top5 50.75% против 50.59%;
- θ (без EMA) совпадает с `28_4l` посидово (детерминизм), выигрыш даёт только
  усреднение θ̄; 0 параметров, инференс и формат чекпоинта v22 не меняются;
  `LLM_EMA=1`, `LLM_EMA_BETA=0.995`, `LLM_EMA_START=0`.
- **Вывод: `67_polyak_ema_selfdistill` (28_4l + EMA θ̄) — новый чемпион** по
  5 сидам и fullval; на время обучения не влияет.
