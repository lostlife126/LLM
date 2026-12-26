# 107_d12_ema — D12: EMA (67): β=0.99/0.997, partial EMA, self-distill KL

Ветка: `mech/107-d12-ema` (от `mech/103-tail1-ema-rms2-lr1e-3`, `7ff0c7b`).
Чемпион для сравнения: `103_tail_ema_rms2_lr1e-3` (rms2 PPMI-init + EMA β=0.995 +
lr=1e-3, clip=5, wd=0.1, 2000 шагов, batch 16, seq 64, dropout 0,
eval_batches=8, 4 потока, Release AVX2, сиды 1234–1238):
**val 3.32339 ± 0.00450**, **fullval 3.44795 ± 0.00808**, acc 31.62 %,
top5 51.73 %, BPB 2.0289.

Рецепт всех прогонов D12: пресет `tessera_4l_wide_hd64` (1 536 132 параметров,
`kVersion=23`), `LLM_EMB_INIT=...94_a1_ppmi_sweep\emb_init_rms2.bin`,
`LLM_GRAD_CLIP=5`, `LLM_LR=0.001` (`weight_decay=0.1`, `warmup_steps=101`),
2000 шагов, batch 16, seq 64, dropout 0, eval_batches=8, 4 потока.
Базовая EMA: `LLM_EMA=1 LLM_EMA_BETA=<β> LLM_EMA_START=0 LLM_SELF_DISTILL=0`.

## Что реализовано

### 1. β sweep (без изменения кода)

Код EMA не менялся (проверены существующие `ema_decay_at`, warmup
`β_t = min(β, 1 − 1/(t+1))`). Прогоны `b99` и `b997` выполнены тем же
Release-бинарём, что и базовая ветка (`out/build/msvc-release-avx2/train.exe`
до Clean-пересборки в рамках D12). Для β=0.997 добор сидов 1236–1238 и
fullval выполнены уже на пересобранном бинаре с новыми env-опциями (при
`LLM_EMA_SCOPE=0`, `LLM_SELF_DISTILL=0` — прежний путь EMA без изменений
арифметики; это проверяет штатный тест `EmaDisabledMatchesBaselineBitForBit`
и smoke).

### 2. Partial EMA (EMA части параметров)

- `src/train/trainer.h`: в `TrainConfig` добавлены
  `int ema_scope = 0` и `float self_distill_temperature = 1.0f`; в
  `TrainReport` — `ema_scope`, `self_distill_weight`,
  `self_distill_temperature`, `self_distill_steps`.
- `src/train/trainer.cpp`:
  - `ema_scope_includes(name, scope)`: `0` — все обучаемые параметры
    (прежнее поведение по умолчанию); `1` — только блоки трансформера
    (`block.*`), т.е. исключены `token_embedding`, `final_norm`, `lm_head`;
    `2` — только блочные матрицы без нормировок и масштабов
    (`block.*` без `norm` и `layer_output_scale`);
  - маска `ema_mask` строится один раз по именам `optimizer.parameters()`;
    `ema_update_weights`, `ema_copy_weights`, `ema_distance_stats` принимают
    маску и работают только по выбранным параметрам;
  - вне области EMA параметры не усредняются и в финале/чекпоинте остаются
    обученными весами `θ` (а не начальным `θ0`); `ema_parameter_count` —
    число параметров в области EMA; `distance_*` считаются только по ней;
  - проверка: `ema_scope` вне `{0,1,2}` отклоняется `LLM_CHECK_MSG`.
- `apps/train.cpp`: env `LLM_EMA_PARTIAL` (`1` — алиас `scope=1`, если
  `LLM_EMA_SCOPE` не задан) и `LLM_EMA_SCOPE` (`0/1/2`); в `metrics.json`
  в блок `ema` добавлены `scope`, `self_distill_weight`,
  `self_distill_temperature`, `self_distill_steps`. При `LLM_EMA=0` блок
  `ema` не пишется, как раньше.
- Для скрининга выбран `LLM_EMA_PARTIAL=1` (`ema_scope=1`): EMA только по
  блокам трансформера (1 404 932 из 1 536 132 параметров; исключены
  `token_embedding` 131 072 и `final_norm` 128).

### 3. Self-distillation KL (реализовано)

Реализовано `KL(p_student ‖ p_teacher)` по тем же токенам/батчу, где
учитель — EMA-веса `θ̄`, студент — текущие веса `θ`:

- `src/ops/loss.h/.cpp`: `distill_kl(student_logits, teacher_logits, T)` и
  `distill_kl_backward(...)`. Логиты `(n, vocab)`, `p = softmax(logits / T)`,
  значение — `mean_rows KL(p_s ‖ p_t) * T^2`. Учитель — константа, градиент
  только по `student_logits`:
  `dL/ds_j = (grad_out * T / n) * p_s,j * ((log p_s,j − log p_t,j) − KL_row)`.
- `src/autograd/nn.h/.cpp`: узел autograd `distill_kl(const Var&, const Tensor&, T)`.
- `src/nn/model.h/.cpp`: `Model::loss(..., const Tensor* teacher_logits=nullptr,
  float distill_weight=0.0f, float distill_temperature=1.0f)`; при
  `teacher_logits != nullptr && distill_weight > 0` к CE (+ MoE aux/z-loss)
  добавляется `distill_weight * KL(flat_student ‖ teacher_logits)`.
- `src/train/trainer.cpp`: при `LLM_EMA=1` и `LLM_SELF_DISTILL>0` на каждом
  шаге перед прямым проходом студента:
  1) веса студента `θ` сохраняются в переиспользуемый буфер;
  2) в модель временно копируются EMA-веса `θ̄` (по маске `ema_scope`);
  3) под `autograd::NoGradGuard` вне `TrainingScope` (без dropout и без
     расхода RNG) считается `model->forward(ids, batch, seq)` для учителя,
     берутся предсказания позиций `0..seq-2` и упаковываются в
     `(batch*(seq-1), vocab)`;
  4) веса студента `θ` восстанавливаются из буфера, затем выполняется
     обычный шаг студента с `loss = CE + λ * KL`.
  Градиент идёт только в студента; EMA-обновление `θ̄` — как раньше после
  `optimizer.step`.
- `src/train/trainer.h`: `self_distill_temperature` (по умолчанию `1.0`),
  `self_distill_weight` (по умолчанию `0`); проверки: `self_distill_weight`
  конечный и `>= 0`; при `weight > 0` обязателен `LLM_EMA=1` (иначе явная
  ошибка); `self_distill_temperature` конечная и `> 0`.
- `apps/train.cpp`: env `LLM_SELF_DISTILL` (вес `λ`) и
  `LLM_SELF_DISTILL_TEMP` (температура `T`, по умолчанию 1.0).
- В `metrics.json` блок `ema` содержит `self_distill_weight`,
  `self_distill_temperature`, `self_distill_steps` (число шагов с учителем).
- Скрининг: `λ=0.1`, `T=1.0`.

### 4. Тесты

Добавлены 3 теста в `tests/test_ema.cpp`:
- `Train.EmaPartialScopeOnlyAveragesSelectedParameters`: при `scope=1`
  параметры вне `block.*` (`token_embedding` и др.) побитно совпадают с
  обычным обучением `θ`, хотя бы один блочный параметр отличается (усреднён);
  `ema_parameter_count` строго между 0 и числом обучаемых; для `scope=2`
  параметров EMA меньше, чем в `scope=1`; `ema_scope=3` отклоняется.
- `Train.DistillKlValueGradientAndZeroAtTeacher`: при `student == teacher`
  `KL=0` и градиент нулевой; значение и аналитический градиент при `T=1.5`
  совпадают с центральной конечной разностью; `T=0` отклоняется.
- `Train.SelfDistillTrainFiniteDeterministicAndCheckpoint`: 12 шагов с
  `λ=0.5, T=1.5, ema_start=2`: loss/distance конечны,
  `self_distill_steps=12`, `ema_updates=10`, два запуска совпадают побитно,
  траектория отличается от `λ=0`, `λ>0` без EMA отклоняется, чекпоинт
  читается и логиты/eval совпадают с финальной моделью `θ̄`.

## Сборки, тесты, smoke

- Clean Release AVX2 (`out/build/msvc-release-avx2`, `--target clean`, затем
  `llm_tests train`): сборка OK (`build_rel_clean.log`).
  `llm_tests Model` — **49/49**, `llm_tests Train` — **58/58** (включая 3
  новых и 4 прежних EMA-теста), 0 падений (`test_model_rel.log`,
  `test_train_rel.log`).
- Clean Debug (`out/build/msvc`, `--target clean`, затем `llm_tests train`):
  сборка OK (`build_dbg_clean.log`). `llm_tests Model` — **49/49**,
  `llm_tests Train` — **58/58**, 0 падений (`test_model_dbg.log`,
  `test_train_dbg.log`).
- Smoke (Release AVX2, `tessera_4l_wide_hd64`, 2 шага, batch 4, dropout 0,
  seed 1234, `LLM_EMB_INIT=...emb_init_rms2.bin`, `LLM_GRAD_CLIP=5`,
  `LLM_LR=0.001`, `LLM_EMA=1`, `LLM_EMA_BETA=0.995`, `LLM_EMA_START=0`):
  - partial: `LLM_EMA_PARTIAL=1` (`scope=1`), чекпоинт
    `results/tessera_progress/107_d12_ema/smoke_partial.llmw`: `exit=0`,
    `metrics=True`; в `metrics.json`: `ema.scope=1`,
    `parameter_count=1404932` (< 1536132 ровно на 131 200 = `token_embedding`
    131 072 + `final_norm` 128), `updates=2`, `distance_l2=0.418538`,
    `distance_rel=0.007686`, `val_loss_theta=6.77135`,
    `val_loss_ema=6.77664`, `emb_init.rms=0.04` — блок `emb_init` на месте.
  - self-distill: `LLM_SELF_DISTILL=0.1`, `LLM_SELF_DISTILL_TEMP=1`,
    чекпоинт `.../smoke_distill.llmw`: `exit=0`, `metrics=True`;
    `ema.scope=0`, `parameter_count=1536132` (все параметры),
    `self_distill_weight=0.1`, `self_distill_temperature=1`,
    `self_distill_steps=2`, `updates=2`, `distance_l2=0.439364`,
    `val_loss_theta=6.77135`, `val_loss_ema=6.79118`, `emb_init.rms=0.04`.
  - Для partial и distill на 2 шагах `val_gain` отрицателен — ожидаемо:
    warmup EMA (`β_0=0`) на 2 шагах ещё не даёт выигрыша.

## Результаты скрининга (2 сида, 1234–1235)

Все варианты на рецепте чемпиона; сравнение с чемпионом 3.32339
(per-seed 1234=3.32532, 1235=3.32372).

| вариант | env | seed 1234 | seed 1235 | mean ± std | Δ к чемпиону | acc | top5 | BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| чемпион (β=0.995) | `LLM_EMA_BETA=0.995` | 3.32532 | 3.32372 | 3.32452 ± 0.00113* | (0) | 31.66% | 51.63% | 2.0296 |
| `107_d12_ema_b99` | `LLM_EMA_BETA=0.99` | 3.33073 | 3.32994 | 3.33033 ± 0.00056 | **+0.00695** | 31.65% | 51.61% | 2.0331 |
| `107_d12_ema_b997` | `LLM_EMA_BETA=0.997` | 3.32244 | 3.31983 | 3.32113 ± 0.00185 | **−0.00225** | 31.51% | 51.55% | 2.0275 |
| `107_d12_ema_partial` | `LLM_EMA_PARTIAL=1` (scope=1) | 3.32955 | 3.32676 | 3.32815 ± 0.00197 | **+0.00477** | 31.67% | 51.61% | 2.0318 |
| `107_d12_ema_selfdistill` | `LLM_SELF_DISTILL=0.1`, `T=1.0` | 3.32054 | 3.30888 | 3.31471 ± 0.00824 | **−0.00868** | 31.50% | 51.90% | 2.0236 |

\* для 2-сидового подмножества чемпиона (1234,1235); полный 5-сидовый
чемпион — 3.32339 ± 0.00450. Per-seed Δ к чемпиону:
b99: +0.00541/+0.00622 (оба хуже); b997: −0.00288/−0.00389 (оба лучше);
partial: +0.00423/+0.00304 (оба хуже); self-distill: −0.00478/−0.01484
(оба лучше).

- **β=0.99** — хуже на обоих сидах (+0.00695), меньше окно усреднения
  (`distance_l2` 0.822/0.826 против ~1.4 у β=0.995), сигнал негативный;
  добор/fullval не делались.
- **β=0.997** — лучше на обоих сидах (−0.00225), `distance_l2` ~2.39–2.49;
  сделан добор 5 сидов + fullval (ниже).
- **Partial EMA (scope=1, только блоки)** — хуже на обоих сидах (+0.00477);
  EMA по блокам не заменяет EMA эмбеддинга/финальной нормы (при этом
  `ema_parameter_count` 1 404 932 вместо 1 536 132 и `distance_l2` ~1.22);
  добор/fullval не делались.
- **Self-distill KL (λ=0.1, T=1.0)** — лучше на обоих сидах, особенно на
  1235 (−0.01484), mean −0.00868; положительный сигнал, сделан добор 5 сидов
  + fullval (ниже).

## Добор 5 сидов + fullval (позитивные варианты)

### β=0.997 (`107_d12_ema_b997`)

| seed | val b997 | val чемпион | Δ val | fullval b997 | fullval чемпион | Δ fullval |
|---|---:|---:|---:|---:|---:|---:|
| 1234 | 3.32244 | 3.32532 | −0.00288 | 3.44610 | 3.45069 | −0.00459 |
| 1235 | 3.31983 | 3.32372 | −0.00389 | 3.45408 | 3.45790 | −0.00383 |
| 1236 | 3.32685 | 3.32942 | −0.00257 | 3.43506 | 3.44116 | −0.00610 |
| 1237 | 3.31579 | 3.31748 | −0.00169 | 3.43497 | 3.43826 | −0.00329 |
| 1238 | 3.31939 | 3.32100 | −0.00161 | 3.44707 | 3.45174 | −0.00468 |
| **mean ± std** | **3.32086 ± 0.00410** | 3.32339 ± 0.00450 | **−0.00253** | **3.44345 ± 0.00824** | 3.44795 ± 0.00808 | **−0.00450** |

- 5/5 сидов лучше и по val (8 батчей), и по fullval; BPB 2.0273 против
  2.0289, acc 31.51 % против 31.62 %, top5 51.65 % против 51.73 %.
- Выигрыш по val (−0.00253) меньше разброса по сидам (std 0.0041–0.0045),
  но парный знак устойчив на всех 5 сидах; по fullval −0.00450 (std 0.0081).

### Self-distill KL λ=0.1 (`107_d12_ema_selfdistill`)

| seed | val distill | val чемпион | Δ val | fullval distill | fullval чемпион | Δ fullval |
|---|---:|---:|---:|---:|---:|---:|
| 1234 | 3.32054 | 3.32532 | −0.00478 | 3.44496 | 3.45069 | −0.00573 |
| 1235 | 3.30888 | 3.32372 | −0.01484 | 3.45516 | 3.45790 | −0.00275 |
| 1236 | 3.31689 | 3.32942 | −0.01253 | 3.43513 | 3.44116 | −0.00603 |
| 1237 | 3.31364 | 3.31748 | −0.00384 | 3.44170 | 3.43826 | +0.00345 |
| 1238 | 3.31976 | 3.32100 | −0.00124 | 3.45413 | 3.45174 | +0.00239 |
| **mean ± std** | **3.31594 ± 0.00479** | 3.32339 ± 0.00450 | **−0.00745** | **3.44622 ± 0.00848** | 3.44795 ± 0.00808 | **−0.00173** |

- 5/5 сидов лучше по val (8 батчей); на fullval лучше 3/5 (1237, 1238
  немного хуже, +0.00345/+0.00239), mean −0.00173 (в пределах std).
- acc 31.53 % против 31.62 %, top5 51.94 % против 51.73 % (+0.21 п.п.),
  BPB 2.0243 против 2.0289 (−0.0046). Время: 580.8–712.7 с/сид
  (учитель добавляет forward).

## Выводы и рекомендации

- **β**: из проверенных β=0.99 / 0.995 / 0.997 лучше всего **0.997**
  (val 3.32086 ± 0.00410, Δ −0.00253; fullval 3.44345 ± 0.00824,
  Δ −0.00450; 5/5 сидов лучше чемпиона); β=0.99 заметно хуже
  (+0.00695). Рекомендуется рассмотреть β=0.997 как кандидат в рецепт
  (с оговоркой о малом размере эффекта относительно std, но устойчивом
  знаке на 5 сидах и fullval).
- **Partial EMA**: EMA только по блокам трансформера (без `token_embedding`
  и `final_norm`) ухудшает val (+0.00477 на обоих сидах) — эмбеддинг/финальная
  норма тоже нуждаются в усреднении; вариант отклонён.
- **Self-distill KL**: реализован и работает (тесты на значение/градиент/
  детерминизм/чекпоинт, smoke, 2-сидовый скрининг mean −0.00868; 5 сидов —
  val **3.31594 ± 0.00479**, Δ −0.00745, **5/5 сидов лучше**; fullval
  3.44622 ± 0.00848, Δ −0.00173, лучше 3/5 — на fullval эффект в пределах
  шума, но по val/top5/BPB это лучший вариант D12). Дополнительный расход
  времени на шаг — один дополнительный forward учителя без градиента (в
  скрининге self-distill ~581–713 с/сид против ~420–615 с у EMA-only).
- **Чемпион**: однозначного нового чемпиона по всем метрикам нет.
  `107_d12_ema_selfdistill` (β=0.995, λ=0.1, T=1.0) — лучший по val
  (3.31594 ± 0.00479, 5/5 сидов, Δ −0.00745), top5 и BPB; но fullval
  выигрыш мал и не 5/5 (−0.00173, 3/5). `107_d12_ema_b997` — самый
  устойчивый по знаку: лучше 5/5 и по val (−0.00253), и по fullval
  (−0.00450, 5/5). Рекомендация: считать кандидатом в чемпионы
  `107_d12_ema_selfdistill` (по основной метрике val) с обязательным
  подтверждением fullval/доп. сидами, а `β=0.997` — как безопасный
  минимальный апгрейд рецепта EMA; перспективно проверить их комбинацию
  (β=0.997 + self-distill λ=0.1).

## Отклонения/проблемы

- `b99` и первые два сида `b997` (1234,1235) прогнаны старым Release-бинарём
  (до добавления новых env-опций), остальные прогоны — пересобранным Clean
  Release AVX2; при настройках по умолчанию (`scope=0`, `self_distill=0`)
  путь EMA не изменился (тесты + smoke).
- `LLM_SELF_DISTILL` в исходной ветке 67 отклонялся при `>0`; теперь при
  `LLM_EMA=1` реализован как `KL(p_θ ‖ p_θ̄) * T^2` с весом λ (не
  `KL(p_teacher ‖ p_student)`); при `LLM_EMA=0` и `λ>0` — явная ошибка.
- Для β=0.99 и partial EMA (негативный скрининг на обоих сидах) добор 5 сидов
  и fullval не выполнялись.
- Self-distill не проверялся при dropout>0 (в рецепте dropout=0; учитель
  считается вне `TrainingScope`, без dropout и без расхода RNG).
- Время прогонов: self-distill добавляет forward учителя (≈+15–35 % времени
  шага в зависимости от загрузки машины); на инференс/чекпоинт/формат v23
  не влияет.
- `results/reference_5seeds/`, `PLAN.md`, `README.md`, `summary.md`,
  `IDEAS.md` не изменялись; коммитов нет.

## Артефакты

- Отчёт: `results/tessera_progress/107_d12_ema/experiment.md`.
- Анализ: `results/tessera_progress/107_d12_ema/analyze_107.py`,
  `summary_all.json`.
- Эксперименты: `results/tessera_progress/107_d12_ema_b99/`,
  `107_d12_ema_b997/`, `107_d12_ema_partial/`,
  `107_d12_ema_selfdistill/` (в каждом `experiment.json`, `seed_*/`, у
  позитивных — `fullval/`), логи `stage_107_d12_ema_*.log`.
- Сборки/тесты/smoke: `build_rel_clean.log`, `build_dbg_clean.log`,
  `test_*_rel.log`, `test_*_dbg.log`, `smoke_partial.*`, `smoke_distill.*`.
- Код: `src/train/trainer.h`, `src/train/trainer.cpp`, `src/nn/model.h`,
  `src/nn/model.cpp`, `src/autograd/nn.h`, `src/autograd/nn.cpp`,
  `src/ops/loss.h`, `src/ops/loss.cpp`, `apps/train.cpp`,
  `tests/test_ema.cpp`.
