# 58_natural_gradient — natural-gradient-подобное предобусловливание шага (Muon-style)

## Гипотеза

Узкое место протокола `28_4l` — оптимизационная эффективность 2000 шагов
AdamW на 1.5M-модели. При фиксированной архитектуре, числе параметров,
инференсе, `KvCache` и формате чекпоинта (`kVersion=22`) можно заменить шаг
AdamW для двумерных матриц на спектральный natural-gradient-подобный
preconditioner (Muon-подобная ортогонализация импульса), оставив AdamW для
1D-параметров, embedding и `lm_head`. Проверяется лёгкий training-time
прототип: меняется только траектория обучения, не модель и не inference.

Prior-art (новизна не заявляется): natural gradient — Amari, 1998; K-FAC —
Martens & Grosse, 2015; Shampoo — Gupta et al., 2018; Muon — Jordan et al.,
2024; AdaFactor — Shazeer & Stern, 2018. Здесь не полный K-FAC/Shampoo с
активациями (в оптимизаторе нет хуков модели), а минимальная матричная
схема с полярным фактором импульса и AdamW-fallback.

## Конфигурация

- Preset: `tessera_4l_wide_hd64`, `ModelConfig` и `kVersion=22` не менялись;
  параметров **1 536 132**.
- Override обучения: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007` (`weight_decay=0.1`),
  как в `28_4l`.
- Env natural gradient (наследуются `train.exe`, `run_stage.ps1` их не
  очищает; конфиг дописан в `experiment.json`):
  - `LLM_NATURAL_GRADIENT=1` — включён;
  - `LLM_NG_MOMENTUM=0.9` — beta1 импульса (fallback AdamW использует тот же);
  - `LLM_NG_EPS=1e-8` — порог нулевого/нечислового импульса для fallback;
  - `LLM_NG_SCALE=1.0` — масштаб шага: RMS предобусловленного обновления
    нормируется к `ng_scale` (сопоставимо с AdamW);
  - `LLM_NG_MAX_UPDATE=8.0` — поэлементный clamp обновления (в единицах lr);
  - `LLM_NG_NS_STEPS=3` — число итераций Newton-Schulz;
  - `LLM_NG_UPDATE_FREQ=1` — предобусловленный шаг каждый шаг (при >1
    промежуточные шаги идут AdamW-fallback без изменения состояния).
- База: `28_budget_4l_wide_hd64` (сиды 1234–1235: **3.39141 ± 0.00550**;
  1234=3.39530, 1235=3.38752).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока. Сиды скрининга: 1234, 1235.

## Реализация

- `src/train/optimizer.h`, `src/train/optimizer.cpp`:
  - в `AdamWConfig` добавлены `natural_gradient=false`, `ng_eps`, `ng_scale`,
    `ng_max_update`, `ng_ns_steps`, `ng_update_freq`, `ng_exclude_embeddings`;
  - двумерные (rank>=2) обучаемые матрицы, кроме имён с `embedding` и
    `lm_head`, помечаются как preconditioned (в `tessera_4l_wide_hd64` — 28
    матриц, 1 402 368 параметров; 1D-нормы и embedding идут AdamW-fallback);
  - математика: импульс — существующий первый момент Адама
    (`m = beta1*m + (1-beta1)*g`), затем Muon-подобная аппроксимация
    полярного фактора `P = U V^T`:
    1) нормировка на фробениусову норму;
    2) 3 итерации quintic Newton-Schulz
       `X <- 3.4445 X - 4.7750 (X X^T) X + 2.0315 (X X^T)^2 X`
       (при `rows > cols` — через `X^T X`), грамм-матрица над меньшей
       размерностью, умножения через `ops::gemm`;
    3) нормировка результата к RMS=1 (`sqrt(numel)/||P||_F * ng_scale`) и
       поэлементный clamp `[-ng_max_update, +ng_max_update]`;
    4) шаг `w -= lr * update`; decoupled weight decay применяется отдельно
       ровно как в AdamW; второй момент обновляется для состояния/resume;
  - fallback на тот же шаг AdamW (и счётчик `ng_fallback_events`), если
    норма импульса `<= ng_eps` или полярный фактор/масштаб не конечны;
  - при `natural_gradient=false` ветка не исполняется — исходный цикл AdamW
    остаётся бит-в-бит прежним (в тестах с ненулевыми NG-параметрами);
  - NG не вводит новых сохраняемых полей состояния: resume использует те же
    `first_moment`/`second_moment`/`step`, поэтому снимок корректен, отказ не
    нужен; детерминизм обеспечивается `ops::gemm` и фиксированными частями
    суммирования;
  - статистика: `ng_steps`, `preconditioned_matrix_count`,
    `preconditioned_parameter_count`, `ng_fallback_events`, средний/макс.
    применённый scale, `ng_seconds`.
- `src/train/trainer.h`, `src/train/trainer.cpp`: поля `TrainConfig`
  (`natural_gradient`, `ng_momentum`, `ng_eps`, `ng_scale`, `ng_max_update`,
  `ng_ns_steps`, `ng_update_freq`; по умолчанию выключено) и поля
  `TrainReport` для NG-статистики; при выключенном NG поля игнорируются.
- `apps/train.cpp`: env-переменные (`LLM_NATURAL_GRADIENT`, `LLM_NG_MOMENTUM`,
  `LLM_NG_EPS`, `LLM_NG_SCALE`, `LLM_NG_MAX_UPDATE`, `LLM_NG_NS_STEPS`,
  `LLM_NG_UPDATE_FREQ`), stdout-строка `natural_gradient:` и отдельный
  top-level блок `natural_gradient` в `metrics.json`; старые поля/CSV не
  ломались.
- `tests/test_train.cpp`: 5 новых тестов (ниже).
- Модель, `ModelConfig`, `parameter_count()`, `KvCache`, инференс и формат
  чекпоинта не менялись.

### Отклонения/ограничения

- Вместо полного K-FAC/Shampoo выбрана Muon-подобная схема: в оптимизаторе
  нет активаций и хуков, а Kronecker-факторы требуют eigendecomposition
  больших матриц; эта схема дёшева и честно проверяет матричную геометрию.
- `ng_ns_steps=3` (а не 5, как в Muon) — компромисс по стоимости шага;
  аппроксимация полярного фактора неполная для очень малых сингулярных
  чисел, что отражено в clamp/eps и тестах устойчивости.
- Проверена одна конфигурация при том же `lr=7e-4`; отдельной чувствительности
  к lr/β в этом скрининге нет.

## Синтетика и тесты

- `Train.NaturalGradientImprovesIllConditionedQuadratic`: 8x8 квадратичная
  задача с повёрнутой (Householder) матрицей Гессе `cond=100`, 100 шагов,
  `lr=0.01`; NG даёт меньшую ошибку, чем AdamW (`loss_ng < 0.7 * loss_adam`),
  веса конечны, `fallback_events=0`, `ng_steps=100`.
- `Train.NaturalGradientClampAndEpsFallback`: проверены срабатывание
  `ng_max_update` (шаг не превышает `lr*max_update`), fallback при импульсе
  ниже `ng_eps`, отсутствие NaN/взрыва на градиенте `1e6`.
- `Train.NaturalGradientDisabledMatchesAdamWBitForBit`: при
  `natural_gradient=false` с ненулевыми NG-параметрами веса и
  `update_ratio` бит-в-бит совпадают с AdamW.
- `Train.NaturalGradientWorks`: 60 шагов обучения с NG — loss конечен и
  снижается, детерминизм при одном seed, статистика NG в отчёте, совпадение
  выключенного NG с дефолтом, checkpoint roundtrip (конфиг + логиты) и
  `ReadsOlderCheckpointFormat` не затронуты.
- `Train.NaturalGradientResumeMatchesUninterrupted`: resume с NG на 15-м шаге
  из 30 бит-в-бит совпадает с непрерывным прогоном по loss и grad_norm.
- Отдельной проверки «sym-положительности» нет: схема не хранит
  ковариационных матриц; вместо этого проверены спектральная нормировка,
  ограничители и устойчивость.
- Debug clean: `Model` **44/44**, `Train` **49/49** (44 старых + 5 новых).
- Release AVX2 clean: `Model` **44/44**, `Train` **49/49**.
- Smoke (`tessera_4l_wide_hd64`, 2 шага, батч 4, `LLM_GRAD_CLIP=5`,
  `LLM_LR=0.0007`, NG включён): `exit=0`, `params=1536132`, NG `матриц=28
  параметров=1402368 fallback=0`, loss 6.9688 → 6.9143, scale mean/max
  21.3024/29.5287, NG time 0.087 с; чекпоинт и metrics записаны.
- 100-шаговый пробный прогон (batch 16): loss 6.9616 → 5.0849,
  val 5.2156, fallback 0, NG time 4.64 с — без срыва.

## Скрининг (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 58_natural_gradient -Preset
tessera_4l_wide_hd64 -Base tessera_4l_wide_hd64 -Parent
28_budget_4l_wide_hd64 -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007` с env
`LLM_NATURAL_GRADIENT=1 LLM_NG_MOMENTUM=0.9 LLM_NG_EPS=1e-8 LLM_NG_SCALE=1.0
LLM_NG_MAX_UPDATE=8.0 LLM_NG_NS_STEPS=3 LLM_NG_UPDATE_FREQ=1`.

| seed | val loss (NG) | `28_4l` | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm (mean) | update_ratio (mean) | clip | sec (metrics) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.39551 | 3.39530 | +0.00021 | 29.83 | 30.74% | 51.23% | 0.4089 | 2.0729 | 0.1875 | 0.9975 | 0.003161 | 0 | 677.7 |
| 1235 | 3.37042 | 3.38752 | −0.01710 | 29.09 | 30.85% | 51.50% | 0.4115 | 2.0576 | 0.1619 | 1.0007 | 0.003163 | 0 | 657.1 |
| **mean ± std** | **3.38297 ± 0.01774** | 3.39141 ± 0.00550 | **−0.00845** | 29.46 | 30.80% | 51.36% | 0.4102 | 2.0652 | 0.1747 | 0.9991 | 0.003162 | 0 | 667.4 |

Сравнение с `28_4l` (2 сида): среднее val loss лучше на **−0.00845**, но
разброс вырос в ~3 раза (std 0.01774 против 0.00550): 1234 — практически
ничья (+0.0002), 1235 — заметно лучше (−0.0171). Качество: acc +0.72 п.п.
(30.80% против 30.08%), top5 +0.71 п.п., MRR +0.0069, BPB −0.0052;
контекстный выигрыш хуже (0.1747 против 0.1976), clip 0 у обоих.

Стабильность: `fallback_events=0`, NaN/взрыва нет, `grad_norm_max`
3.196/3.211, `update_ratio` конечный и плавный. Переобучение сильнее:
`train_final` 2.811/2.647 против 3.079/2.897 у базы, overfit gap
0.585/0.724 против 0.317/0.491; лучшее val было на шаге 1600/1800
(3.3755/3.3576), затем рост до финала. Механизм при том же `lr` быстрее
утилизирует train-выборку, что на 2000 шагах даёт смешанный эффект на val.

### Время и статистика preconditioner

| seed | NG steps | матриц | параметров | fallback | scale mean | scale max | NG sec | optimizer sec | total sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 2000 | 28 | 1 402 368 | 0 | 20.8312 | 37.9002 | 103.33 | 106.48 | 677.7 |
| 1235 | 2000 | 28 | 1 402 368 | 0 | 20.8691 | 38.7262 | 126.34 | 130.93 | 657.1 |

Накладные расходы: optimizer-время выросло с 14.5 с (среднее 2 сидов) до
118.7 с (~+104 с, ~8x), NG-ветка занимает 103–126 с на 2000 шагов; общее
время выросло с 638.0 до 667.4 с (+29.4 с, +4.6%; разница меньше NG-времени
из-за вариативности forward/backward между прогонами), `step_time_mean`
0.319 против 0.303 с (+5.2%). Чекпоинты и inference не менялись.

## Вывод

**Слабая польза / ничья с высокой дисперсией.** Среднее val loss улучшилось
на −0.00845 (3.38297 против 3.39141), но 1234 — ничья (+0.0002), 1235 —
улучшение (−0.0171), std вырос до 0.0177; BPB/acc/MRR немного лучше,
context gain хуже, переобучение заметно сильнее (`train_final` ниже на
~0.27–0.31), накладные расходы ~+104 с optimizer-времени (~+5–15% в
зависимости от прогона). Механизм не является простой подменой lr: тот же
`lr=7e-4`, шаг нормирован к RMS≈1, как у AdamW, но спектрально
ортогонализован; однако чувствительность к lr/β и 5-сидовая проверка не
проводились. Рекомендация: 5 сидов/полную валидацию запускать только при
запасе времени как проверку гипотезы о пользе при более агрессивном
train-fit (или отдельно проверить lr/β и overfit-контроль); по 2 сидам
нельзя уверенно заявить выигрыш. Negative/ambiguous результат честный.

## Файлы

- Код: `src/train/optimizer.h`, `src/train/optimizer.cpp`,
  `src/train/trainer.h`, `src/train/trainer.cpp`, `apps/train.cpp`,
  `tests/test_train.cpp`.
- Результаты: `results/tessera_progress/58_natural_gradient/`
  (`experiment.json` с env-конфигом, `seed_1234/`, `seed_1235/` —
  `train.log`, `*.metrics.json` с блоком `natural_gradient`, `*.history.csv`,
  `*.validation.csv`, `*.layers.csv`, чекпоинты),
  `results/tessera_progress/stage_58_natural_gradient.log`.
- Логи сборок/тестов/smoke: `out/build/ng_clean_builds.log`,
  `out/build/ng_model_dbg.log`, `out/build/ng_train_dbg.log`,
  `out/build/ng_model_rel.log`, `out/build/ng_train_rel.log`,
  `out/build/ng_smoke.log`, `out/build/ng_probe.log`.
