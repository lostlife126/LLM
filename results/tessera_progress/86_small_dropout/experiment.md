# 86_small_dropout — лёгкий dropout (лечение переобучения)

## Гипотеза

Аудит `results/tessera_progress/audit_28_4l.md` (раздел 2) показал реальное
переобучение `28_4l` (`tessera_4l_wide_hd64`, 1 536 132 параметра, 2000 шагов):
overfit gap 0.317 (seed 1234) / 0.491 (seed 1235), train_final 3.079 / 2.897
против val 3.395 / 3.388, лучший val на шаге 1800–2000, dropout=0 при ~7
эпохах. Гипотеза: лёгкий dropout (`p=0.05`) на выходах подслоёв уменьшит
переобучение и улучшит/сохранит val loss при том же бюджете 2000 шагов.

## Prior-art

- Dropout — Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov, 2014
  («Dropout: A Simple Way to Prevent Neural Networks from Overfitting»):
  инвертированный dropout, маска Бернулли на активации, масштаб `1/(1-p)`.
- Dropout/стохастическая регуляризация в трансформерах — Vaswani et al., 2017
  (dropout на residual-подслоях и на весах внимания); в пре-нормовых блоках
  стандартно ставится на выход подслоя до сложения с остатком.
- В этой кодовой базе dropout уже реализован как штатная опция
  (`config.dropout`, CLI-аргумент, тесты); задача — проверить реализацию и
  измерить эффект одного разумного значения `p=0.05` на фиксированном бюджете.

## Что делает существующий dropout (проверка кода, правки не требовались)

- `src/nn/model.cpp:1360-1372` (`Block::forward`, ветка `sandwich_norm=true`):
  dropout стоит на выходе нормированного внимания до сложения с остатком и на
  выходе нормированного MLP до сложения с остатком:
  - `src/nn/model.cpp:1367-1368`: `dropout(post_attention_norm_.forward(attended), config_.dropout)`;
  - `src/nn/model.cpp:1371-1372`: `dropout(post_mlp_norm_.forward(transformed), config_.dropout)`.
  Для `tessera_4l_wide_hd64` `sandwich_norm=true` (preset `tessera_long`,
  `src/nn/config.cpp:1137`, наследуется через `tessera_wide_hd64` ->
  `tessera_4l_wide_hd64`), поэтому активны именно эти две точки на слой
  (8 точек дропаута на прямой проход, по 2 на каждый из 4 слоёв).
  Ветки `post_norm` (`model.cpp:1377,1380`) и pre-norm (`model.cpp:1388,1392`)
  для этого пресета не используются.
- Dropout НЕ применяется к весам внимания/softmax, token-эмбеддингу, самому
  residual-потоку и внутри MLP — только к двум подслоевым выходам выше.
- `src/nn/dropout.cpp:30-53`: `nn::dropout(input, p)`:
  - при `!g_enabled || probability <= 0.0f` возвращает `input` как есть, без
    узла ленты (`dropout.cpp:31-33`) — путь `dropout=0` бит-в-бит совпадает с
    baseline (лишний `TrainingScope` при этом rng не потребляет);
  - маска генерируется заново на каждый вызов через `ops::dropout_mask`
    (`dropout.cpp:39-40`), прямой проход `ops::dropout_forward`
    (`dropout.cpp:41`), обратный использует ту же самую маску
    (`dropout.cpp:50-52`).
- `src/ops/dropout.cpp:18-31`: маска — `rng->uniform() < p ? 0.0f : 1.0f`
  поэлементно; `src/ops/dropout.cpp:45-52`: инвертированный масштаб
  `scale = 1 / (1 - p)`, `result[i] = source[i] * keep[i] * scale`;
  `dropout_backward` (`dropout.cpp:56-61`) применяет ту же маску и масштаб к
  градиенту. Вероятность валидируется `[0,1)` (`dropout.cpp:9-14`).
- Детерминизм / RNG: `src/train/trainer.cpp:1052-1053` создаёт
  `nn::TrainingScope training(config.seed * 1000003u + step)` на время шага
  обучения; `TrainingScope` (`src/nn/dropout.cpp:17-26`) хранит собственный
  `Rng` (mt19937_64, 53-битный `uniform()`, `src/core/random.h:23-34`), так что
  маска детерминирована парой (seed, step) и не зависит от eval/генерации.
  Валидация и чекпоинт выполняются вне `TrainingScope` — dropout там выключен.
- Конфигурация: `ModelConfig::dropout` (`src/nn/config.h:109`, по умолчанию 0);
  CLI `apps/train.cpp:1266-1267` читает 6-й аргумент (`dropout`), `apps/train.cpp:1279`
  присваивает `config.dropout` после пресета (так что `0.05` не затирается
  пресетом); валидация `src/nn/config.cpp:22-23`; в строку модели
  `config.to_string()` попадает при `>0` (`src/nn/config.cpp:844-845`); в
  `metrics.json` пишется `training.dropout` (`apps/train.cpp:962`);
  чекпоинт сохраняет dropout (`tests/test_dropout.cpp:260-272`); override
  `dropout=...` поддержан (`src/nn/config.cpp:1605-1606`).
- Тесты dropout уже есть: `tests/test_dropout.cpp` (12 тестов: off-by-default,
  scope, identity при p=0, масштаб, сохранение среднего, та же маска в
  backward, детерминизм по seed, изменение только в training mode, p=0 не
  затронут, обучение с dropout, отказ при p=1/-0.1, roundtrip чекпоинта);
  подключены в `CMakeLists.txt:170`. Прогон Release AVX2
  `llm_tests.exe Dropout`: **12/12 OK**.
- **Правки кода не требовались**: реализация корректна (инвертированный
  dropout, `1/(1-p)`, та же маска в backward, только training mode,
  детерминизм по (seed, step)). Ветка `mech/86-small-dropout` не содержит
  изменений исходников; артефакты — только в
  `results/tessera_progress/86_small_dropout/` и `stage_86_small_dropout.log`.

## Конфигурация

- Preset: `tessera_4l_wide_hd64` (`kVersion=22`, параметров **1 536 132** —
  совпадает с `28_budget_4l_wide_hd64`).
- Единственное отличие от базы: `dropout=0.05` (training-time отклонение от
  протокола `dropout=0` базы `28_4l`; это и есть проверяемая ось). Остальные
  override как в базе: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`, `warmup_steps=101`, `eval_batches=8`,
  `diagnostics_every=200`).
- Данные/бюджет: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, Release AVX2, 4 потока; сиды `1234, 1235`.
- База: `28_budget_4l_wide_hd64` (1234=3.39530, 1235=3.38752,
  mean 3.39141 ± 0.00550).

## Тесты, сборка, smoke

- Код не менялся → пересборка/новые тесты не требовались.
- Существующие тесты dropout: Release AVX2 `llm_tests.exe Dropout` — 12/12 OK.
- Smoke (Release AVX2, 2 шага, batch 4, `dropout=0.05`, seed 1234,
  `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, чекпоинт
  `out\build\smoke_struct\drop.llmw`):
  - `exit=0`, `params=1536132`;
  - в stdout строка модели содержит `dropout=0.05`;
  - в `metrics.json`: `training.dropout=0.05`, `params.total=1536132`,
    `run_info.command_line` содержит аргумент `0.05`.

## Скрининг (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 86_small_dropout -Preset
'tessera_4l_wide_hd64' -Base 'tessera_4l_wide_hd64' -Parent
'28_budget_4l_wide_hd64' -Seeds @(1234,1235) -Dropout 0.05 -GradClip 5.0 -Lr 0.0007`.
Оба сида: `exit=0`, `metrics=True`, `params=1536132` (1234: 638.1 с, 1235:
628.1 с по `run_stage.ps1`).

| seed | val loss (drop 0.05) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm | update_ratio | clip | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.42330 | 3.39530 | +0.02800 | 30.67 | 29.74% | 50.40% | 0.3995 | 2.0899 | 0.1608 | 1.607 | 0.002269 | 0 | 637.2 |
| 1235 | 3.41041 | 3.38752 | +0.02289 | 30.28 | 29.95% | 50.11% | 0.4011 | 2.0820 | 0.1669 | 1.627 | 0.002292 | 0 | 627.2 |
| **mean ± std** | **3.41686 ± 0.00911** | 3.39141 ± 0.00550 | **+0.02545** | 30.47 | 29.84% | 50.25% | 0.4003 | 2.0859 | 0.1638 | 1.617 | 0.002280 | 0% | 632.2 |

Для сравнения, база `28_4l` средние: ppl 29.71, acc 30.08%, top5 50.66%,
MRR 0.4033, BPB 2.0704, ctx gain 0.1976, grad_norm 1.714, update_ratio 0.002276,
время 638.0 с/сид.

Дополнительно:
- `grad_norm_max` 3.169 / 3.434; clip-событий 0, `grad_clipped_fraction=0`.
- `train_final` 3.21125 / 3.03826 (база 3.07875 / 2.89683) — обучение заметно
  медленнее с dropout; `validation_best` 3.42330 (шаг 2000) / 3.40915
  (шаг 1800), то есть лучший val так же на 1800–2000, но кривая на всех
  шагах выше базовой (напр., шаг 200: 4.729/4.723 против 4.694/4.702;
  шаг 1000: 3.622/3.619 против 3.585/3.557).
- `validation_batch_loss_std` 0.1403 / 0.1433 (база 0.1328 / 0.1330);
  ECE 0.0248 / 0.0295, Brier 0.8029 / 0.8010.
- **Overfit gap**: 0.212 (1234) / 0.372 (1235), mean 0.292 против
  0.317 / 0.491 (mean 0.404) у базы. Переобучение действительно уменьшилось
  (gap −0.105 / −0.119), но ценой более высокой val loss на фиксированном
  бюджете 2000 шагов.

## Вывод

**Хуже `28_4l`**: средний val loss **+0.0254 ната** (хуже на обоих сидах:
+0.0280 и +0.0229; разброс по сидам 0.0091, т.е. деградация существенно
больше шума), BPB +0.0155, context gain −0.0338, acc −0.24 п.п.,
top5 −0.41 п.п., MRR −0.0030. Гипотеза о переобучении подтверждается
механически (gap снизился с 0.317/0.491 до 0.212/0.372), но на бюджете
2000 шагов `dropout=0.05` слишком сильный: он замедляет сходимость
(`train_final` выше на 0.13, val хуже на всех контрольных шагах), и
выигрыша от регуляризации к шагу 2000 нет. `grad_norm` ниже (1.617 против
1.714), `update_ratio` тот же, clip не срабатывал; время совпадает (632 с
против 638 с — в пределах шума).

**5 сидов/fullval не запускать.** Negative result зафиксирован; ветка
`mech/86-small-dropout` без изменений кода. Если возвращаться к оси dropout,
перспективнее меньшая вероятность (`p≈0.01–0.02`) или регуляризация,
нацеленная на позднюю стадию, но в рамках одного варианта на задачу бюджет
исчерпан. Возможно также, что «переобучение» на 7 эпохах tiny-корпуса —
естественное поведение при данном бюджете, а не главный резерв качества.

## Отклонения

- `dropout=0.05` — training-time отклонение от протокола `dropout=0` базы
  `28_4l`; это и есть ось эксперимента, остальные параметры идентичны.
- Изменений кода нет; пересборка не выполнялась (использован существующий
  `out\build\msvc-release-avx2\train.exe`, Release AVX2).
- Наблюдение (не влияет на результат): в `stage_86_small_dropout.log` строка
  `run_stage.ps1` печатает `dropout=0,05` из-за локали PowerShell; в
  `experiment.json` и `metrics.json` зафиксировано `0.05`, CLI-аргумент —
  `0.05`.

## Артефакты

- Спецификация: `results/tessera_progress/86_small_dropout/experiment.json`
- Логи обучения: `results/tessera_progress/86_small_dropout/seed_{1234,1235}/train.log`
- Метрики: `results/tessera_progress/86_small_dropout/seed_{1234,1235}/86_small_dropout_s{1234,1235}.llmw.metrics.json`
- Чекпоинты/истории: `.../86_small_dropout_s{1234,1235}.llmw(.history.csv/.validation.csv/.layers.csv/.resume)`
- Стадийный лог: `results/tessera_progress/stage_86_small_dropout.log`
- Smoke: `out/build/smoke_struct/drop.llmw(.metrics.json)`.
