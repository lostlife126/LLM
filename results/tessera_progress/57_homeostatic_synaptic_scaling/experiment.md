# 57_homeostatic_synaptic_scaling — гомеостатическая пластичность (synaptic scaling)

## Гипотеза

Узкое место протокола `28_4l` — data-efficiency: 2000 шагов по 16×64 токенов
на TinyShakespeare, при этом часть выходных каналов/строк матриц получает
непропорционально большой или малый сигнал. Без изменения архитектуры, числа
параметров, инференса, `KvCache` и формата чекпоинта можно добавить
гомеостатический контроллер в оптимизатор: для каждой строки (выходного
канала) распадаемой матрицы отслеживать долгосрочную активность градиента и
модулировать effective weight decay и масштаб шага AdamW так, чтобы «тихие»
каналы получали меньший распад и больший шаг, а перевозбуждённые — больший
распад и меньший шаг. Цель — выравнивание активностей каналов и снижение
перекоса/переобучения без новых inference-параметров и без изменения бюджета
шагов.

Prior-art (новизна не заявляется): synaptic scaling / homeostatic plasticity —
Turrigiano, Leslie, Desai, Rutherford, Nelson, 1998; Turrigiano & Nelson, 2004;
adaptive / per-parameter weight decay и адаптивные оптимизаторы — Loshchilov &
Hutter, 2019 (AdamW/decoupled decay); activity regularization / homeostasis в
нейросетях — van Rossum et al., 2000; здесь проверяется лёгкий training-time
прототип на tiny-протоколе.

## Конфигурация

- Preset: `tessera_4l_wide_hd64` (без overrides, `ModelConfig` и `kVersion=22`
  не менялись; параметров **1 536 132**, `trainable=1 536 132`, из них с
  распадом веса **1 533 440**).
- Override обучения: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Homeostatic env-переменные (наследуются `train.exe` через `run_stage.ps1`;
  скрипт очищает только `LLM_THREADS`, `LLM_GRAD_CLIP`, `LLM_LR`,
  `LLM_WEIGHT_DECAY`, `LLM_EVAL_BATCHES`, `LLM_WARMUP_STEPS`, поэтому новые
  имена сохраняются):
  - `LLM_HOMEOSTATIC=1` — механизм включён;
  - `LLM_HOMEOSTATIC_RATE=0.01` — EMA-скорость активности строки за шаг
    (окно ≈100 шагов);
  - `LLM_HOMEOSTATIC_TARGET=1.0` — целевая активность строки относительно
    среднего по тензору (1.0 = равенство активностей);
  - `LLM_HOMEOSTATIC_WD_SCALE=1.0` — сила модуляции весового распада;
  - `LLM_HOMEOSTATIC_STEP_SCALE=0.5` — сила модуляции шага Adam.
- Родитель/база: `28_budget_4l_wide_hd64` (1234–1235: **3.39141 ± 0.00550**;
  база уже использует обычные фиксированные `weight_decay=0.1` и
  `grad_clip=5`, т.е. сравнение идёт с обычным weight decay + clipping).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока. Сиды скрининга: 1234, 1235.
- Env-конфиг также дописан в `experiment.json` в блок `homeostatic`.

## Реализация

- `src/train/optimizer.h`, `src/train/optimizer.cpp`:
  - в `AdamWConfig` добавлены `homeostatic` (по умолчанию `false`),
    `homeostatic_rate`, `homeostatic_target`, `homeostatic_wd_scale`,
    `homeostatic_step_scale`;
  - `HomeostaticStats` — сводка последнего шага (число строк/параметров,
    activity_mean, activity_cv, activity_rel_min/max, wd_mult_mean/min/max,
    lr_mult_mean/min/max);
  - для каждой распадаемой матрицы (rank ≥ 2) в конструкторе заводится
    per-row состояние: `rows = dim(0)`, `cols = numel / rows`,
    `row_activity[rows]` (O(rows) float, без O(N²)); для одномерных
    параметров (нормировки) механизм не применяется, как и weight decay;
  - на шаге для каждой строки считается наблюдаемая активность
    `mean_j(g[r,j]^2)` по (уже обрезанному) градиенту; на первом шаге
    `activity = observed`, далее EMA:
    `activity = (1 - rate) * activity + rate * observed`;
  - внутри тензора `rel = activity[row] / mean(activity)`;
    `wd_mult = clamp(1 + wd_scale * (rel - target), 0, 4)`,
    `lr_mult = clamp(1 + step_scale * (target - rel), 0.5, 2)`;
    к строке применяются `step_wd = weight_decay * wd_mult` и
    `step_lr = learning_rate * lr_mult`: тихая строка (`rel < target`)
    получает меньшее `wd` и больший шаг, перевозбуждённая — наоборот;
  - моменты Adam (`first`, `second`) обновляются как раньше; при
    `homeostatic=false` выполняется ровно прежняя ветка `step` без лишних
    операций над весами/моментами — обновления бит-в-бит совпадают с AdamW;
  - `restore()` не расширялся (формат моментов/шага не менялся); при
    `homeostatic=true` состояние строк в resume-снимок не пишется (см.
    «Отклонения»).
- `src/train/trainer.h`, `src/train/trainer.cpp`:
  - в `TrainConfig` — `homeostatic_scaling`, `homeostatic_rate`,
    `homeostatic_target`, `homeostatic_wd_scale`, `homeostatic_step_scale`
    (по умолчанию выключено);
  - в `TrainReport` — `homeostatic_enabled/steps/regulated_rows/
    regulated_parameters/activity_* /wd_mult_*/lr_mult_*` и конфиг;
  - в `train()` параметры передаются в `AdamWConfig`; после каждого шага
    статистика контроллера агрегируется в отчёт (среднее по шагам,
    first/last `activity_cv`, глобальные min/max множителей);
  - resume: при `homeostatic_scaling=true` и существующем resume-снимке
    обучение **явно отказывает** (`LLM_CHECK_MSG`), чтобы не получить молча
    другую траекторию. Resume без механизма работает как раньше
    (`Train.ResumedRunMatchesUninterruptedOne` зелёный).
- `apps/train.cpp`: чтение `LLM_HOMEOSTATIC` (0/1), `LLM_HOMEOSTATIC_RATE`,
  `LLM_HOMEOSTATIC_TARGET`, `LLM_HOMEOSTATIC_WD_SCALE`,
  `LLM_HOMEOSTATIC_STEP_SCALE`; в `metrics.json` добавлен отдельный
  top-level блок `homeostatic` (enabled/конфиг/статистика), в stdout — строка
  `homeostatic: ...`. Существующие поля JSON/CSV не менялись; модель,
  `parameter_count()`, `KvCache` и формат чекпоинта `kVersion=22` не тронуты.

### Отклонения/упрощения

- Активность — прокси по градиенту (EMA per-row `mean(g²)`), а не реальные
  активации нейронов: в оптимизаторе нет доступа к активациям, а добавлять
  хуки в модель/инференс запрещено. Это training-time прокси, зафиксировано
  осознанно.
- Механизм действует на строки всех распадаемых матриц, включая
  embedding/`lm_head` (там «каналы» — строки словаря); это даёт большой
  разброс относительной активности (см. таблицу ниже), но контроллер
  ограничен клампами `wd_mult ∈ [0,4]`, `lr_mult ∈ [0.5,2]`.
- Resume с включённым механизмом не поддерживается (явный отказ); формат
  resume-снимка не расширялся. Resume выключенного механизма не затронут.
- Сравнение с обычным weight decay/clipping — через базу `28_4l`
  (`wd=0.1`, `clip=5`); отдельных прогонов с другими `wd` не делалось.

## Тесты

- `Train.HomeostaticScalingController` (синтетика): матрица 2×4 с
  активной/тихой строкой — `regulated_rows=2`, `regulated_parameters=8`,
  `activity_cv > 0.5`, `wd_mult` высокий >1 у активной и <0.1 у тихой,
  `lr_mult` <1 у активной и >1 у тихой; веса конечны. После 12 шагов с
  однородным градиентом активность выравнивается (`activity_cv < 0.02`),
  средние множители `wd/lr` возвращаются к 1.0 ± 0.02.
- `Train.HomeostaticOffMatchesAdamWBitForBit` (синтетика): при
  `homeostatic=false` (даже с ненулевыми/странными homeostatic-параметрами)
  веса после 5 шагов бит-в-бит совпадают с дефолтным AdamW; включённый режим
  траекторию меняет.
- `Train.HomeostaticScalingWorks`: 30 шагов на маленьком батче — loss
  конечен и снижается (< 0.9 от старта), статистика контроллера заполнена
  (`steps=30`, `regulated_rows>0`, `regulated_parameters>0`), два прогона с
  одним seed дают идентичные `train_loss`/`grad_norm`; выключенный режим
  игнорирует homeostatic-параметры и бит-в-бит совпадает с дефолтным (loss и
  веса); checkpoint roundtrip сохраняет `ModelConfig` и логиты (формат v22 не
  менялся).
- `Train.HomeostaticScalingRefusesResume`: resume с включённым механизмом
  бросает исключение; resume без механизма стартует с шага 5 и даёт 15
  конечных шагов.
- Debug (`out\build\msvc`, clean build): `Model` **44/44**, `Train` **48/48**
  (`+4` новых теста), `0` падений; `Train.ReadsOlderCheckpointFormat` зелёный.
- Release AVX2 (`out\build\msvc-release-avx2`, clean build): `Model` **44/44**,
  `Train` **48/48**, `0` падений.
- Clean Debug и clean Release AVX2 — успешно.
- Smoke: `train.exe data\tinyshakespeare.txt data\shakespeare-1024.bpe
  tessera_4l_wide_hd64 2 4 0 1234 out\build\smoke_struct\homeostatic.llmw`
  с `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, `LLM_HOMEOSTATIC=1` и дефолтными
  homeostatic-параметрами: `exit=0`, `params=1536132`, `из них с распадом
  веса: 1533440`, `homeostatic: steps 2 rows 7236 params 1533440 activity
  2.561e-05 cv 1.395 (1.396 -> 1.394) rel [0.002; 59.542] wd x0.936 [0.002;
  4.000] lr x1.058 [0.500; 1.499]`; чекпоинт и `metrics.json` созданы.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 57_homeostatic_synaptic_scaling -Preset
'tessera_4l_wide_hd64' -Base 'tessera_4l_wide_hd64' -Parent
'28_budget_4l_wide_hd64' -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`
с env `LLM_HOMEOSTATIC=1 LLM_HOMEOSTATIC_RATE=0.01
LLM_HOMEOSTATIC_TARGET=1.0 LLM_HOMEOSTATIC_WD_SCALE=1.0
LLM_HOMEOSTATIC_STEP_SCALE=0.5`. Оба сида завершились `exit=0`,
`metrics=True`, `params=1536132`.

| seed | val loss (homeo) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | clip | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41250 | 3.39530 | +0.01720 | 30.34 | 29.99% | 50.38% | 2.0833 | 0.1520 | 1.737 | 0.002231 | 0 | 541.9 |
| 1235 | 3.38258 | 3.38752 | −0.00494 | 29.45 | 30.13% | 50.73% | 2.0650 | 0.2107 | 1.855 | 0.002244 | 1 | 604.6 |
| **mean ± std** | **3.39754 ± 0.02116** | 3.39141 ± 0.00550 | **+0.00613** | 29.89 | 30.06% | 50.56% | 2.0741 | 0.1814 | 1.796 | 0.002237 | 0.5 | 573.2 |

Контроль/детали:
- 1234: лучший val 3.41250 на шаге 2000; `train_final=3.0784`,
  `overfit_gap=0.3341` (у базы 3.0788 / 0.3166), MRR 0.4013, ECE 0.0222,
  tail-token loss 4.4182, `grad_norm_max=3.196`, 0 clip-событий.
- 1235: лучший val 3.37878 на шаге 1800; `train_final=2.9241`,
  `overfit_gap=0.4585` (у базы 2.8968 / 0.4907), MRR 0.4041, ECE 0.0304,
  tail-token loss 4.3901; 1 clip-событие (`grad_norm_max=23.336`, доля
  0.0005), средний `grad_norm` вырос с 1.715 до 1.855 (+8%).
- BPB 2.0741 против 2.0726 у базы (у 1234 хуже, у 1235 лучше); context gain
  0.1814 против 0.1976; acc/top5 в пределах шума (+0.03 п.п./−0.03 п.п.
  по среднему, 1235 лучше базы по acc/top5).
- Время 573 с/сид против ~638 с у базы на тех же сидах — в основном шум
  загрузки машины; добавленная стоимость контроллера мала (~15 с
  optimizer-времени из ~542–605 с).

### Статистика homeostatic (из `metrics.json` → `homeostatic`)

| seed | steps | rows | regulated params | activity mean | cv mean | cv first → last | rel [min; max] | wd× mean | wd× [min; max] | lr× mean | lr× [min; max] |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---|
| 1234 | 2000 | 7236 | 1 533 440 | 3.168e-06 | 1.403 | 2.142 → 1.099 | [4.18e-08; 213.54] | 0.935 | [5.96e-08; 4.000] | 1.068 | [0.500; 1.500] |
| 1235 | 2000 | 7236 | 1 533 440 | 3.314e-06 | 1.307 | 1.386 → 1.105 | [2.78e-08; 199.25] | 0.942 | [0.000; 4.000] | 1.062 | [0.500; 1.500] |

Контроллер работал на всех 2000 шагах: разброс относительной активности
каналов (`cv`) снижался к концу прогона (2.14/1.39 → 1.10/1.10), средние
множители `wd ×0.935–0.942` и `lr ×1.062–1.068` (т.к. большинство строк —
«тихие», их слегка усилили, а редкие перевозбуждённые упёрлись в клампы
`wd×4`/`lr×0.5`). При этом остаётся большой разброс из-за строк
embedding/`lm_head` (rel до ~200 и почти нулевые строки).

## Вывод

**Ничья/чуть хуже** `28_4l`: средний val loss хуже на **+0.0061 ната**
(seed 1234 хуже на +0.0172, seed 1235 лучше на −0.0049), разброс между
сидами вырос с 0.0055 до 0.0212; BPB почти не изменился (2.0741 против
2.0726), context gain ниже (0.1814 против 0.1976), acc/top5 в пределах шума.
Механизм реализован корректно (2000 шагов, 7236 строк, 1 533 440
регулируемых параметров, `cv` снижается, `cv≈1.10` к концу, 0/1 clip,
чекпоинт v22 читается, выключенный режим бит-в-бит прежний), но на
tiny-протоколе 2000/seq64 выигрыша не даёт: один сид лучше, один хуже,
средний эффект в худшую сторону в пределах/за шумом 2-сидового скрининга.
Похоже, per-row градиентная активность на крошечном бюджете больше шумит
(особенно на embedding-строках), чем выравнивает полезные каналы; рост
`grad_norm` и 1 clip на 1235 указывает на некоторую дестабилизацию.

Оснований для добора до 5 сидов/fullval нет. Negative result сохранён; код,
тесты и отчёт оставлены в ветке `mech/57-homeostatic-synaptic-scaling`.

## Файлы

- Код: `src/train/optimizer.h`, `src/train/optimizer.cpp`,
  `src/train/trainer.h`, `src/train/trainer.cpp`, `apps/train.cpp`,
  `tests/test_train.cpp`.
- Результаты: `results/tessera_progress/57_homeostatic_synaptic_scaling/`
  (`experiment.json` с дописанным блоком `homeostatic`, `seed_1234/`,
  `seed_1235/` — `train.log`, `*.metrics.json`, `*.history.csv`,
  `*.validation.csv`, `*.layers.csv`, чекпоинты),
  `results/tessera_progress/stage_57_homeostatic_synaptic_scaling.log`.
- Логи сборки/тестов/смоука: `out/build/homeostatic_build_dbg.log`,
  `out/build/homeostatic_build_rel.log`,
  `out/build/homeostatic_model_dbg.log`,
  `out/build/homeostatic_train_dbg.log`,
  `out/build/homeostatic_model_rel.log`,
  `out/build/homeostatic_train_rel.log`,
  `out/build/homeostatic_clean_rel.log`,
  `out/build/homeostatic_smoke.log`.
