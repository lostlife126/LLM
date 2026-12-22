# 62_developmental_pruning — избыточный рост → важностный прунинг → дообучение

## Гипотеза

Развитие мозга: избыточный синаптогенез → опыт-зависимый прунинг;
критический период ранней пластичности. Механизм: первые N% шагов обучать
временно более широкую модель FFN, затем выполнить структурированный
важностный прунинг нейронов до ровно baseline-ширины и дообучить оставшиеся
шаги. Финальная модель, инференс, `KvCache`, формат чекпоинта (`kVersion=22`)
и цена — как у baseline `tessera_4l_wide_hd64` (**1 536 132 параметра**,
4 слоя, `ffn_hidden=657`). Меняется только training-протокол: часть шагов
ранней фазы считается на более широкой временной модели; число
optimizer-шагов остаётся 2000.

Prior-art (новизна не заявляется): синаптический прунинг и критические
периоды — Hubel & Wiesel, 1970; Greenough et al., 1985 (нейрональный
overgrowth и последующий прунинг); magnitude pruning — Han et al., 2015;
lottery ticket hypothesis — Frankle & Carbin, 2018; progressive growing /
overgrowth — Karras et al., 2017. Здесь проверяется лёгкий training-time
прототип на tiny-протоколе (TinyShakespeare, 2000 шагов, seq 64).

## Конфигурация

- Preset: `tessera_4l_wide_hd64` (финальная модель; `ModelConfig`,
  `ffn_hidden=657`, **1 536 132 параметра**, `kVersion=22` не менялись).
- Overgrown-фаза: тот же пресет с `ffn_hidden=700` (6.5% шире FFN;
  **1 602 180 параметров**), `ModelConfig::by_name` не менялся, ширина
  задаётся env при запуске `train.exe`.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`, `warmup_steps=101`, `diagnostics_every=200`,
  `eval_batches=8` — как у baseline).
- Developmental env-переменные (training-time, наследуются `train.exe`;
  при выключенном/пустом env baseline-путь бит-в-бит прежний):
  - `LLM_DEVELOP_OVERGROW=700` — временная ширина FFN;
  - `LLM_DEVELOP_PRUNE_STEP=1000` — после 1000 optimizer-шагов первой фазы
    выполняется прунинг (1000 шагов overgrown + 1000 шагов pruned = 2000);
  - `LLM_DEVELOP_PRUNE_TO=657` — целевая ширина FFN (baseline).
- Схема шагов: шаги 1–1000 — overgrown-модель (ffn=700) на том же
  TinyShakespeare, batch 16, seq 64, dropout 0, та же lr-расписка (общая
  cosine/warmup на 2000 шагов, т.е. на шаге 1000 lr уже снижен, как в
  baseline) и те же сиды/батчи. На шаге 1000 (сразу после `optimizer.step`,
  до диагностики/валидации этого шага) — структурированный прунинг до 657,
  копирование весов в baseline-конфиг, пересоздание оптимизатора с нуля
  (моменты AdamW не переносятся: формы FFN-матриц изменились). Шаги
  1001–2000 — дообучение финальной модели до суммарно 2000 optimizer-шагов.
- Родитель/база: `28_budget_4l_wide_hd64` (1234–1235:
  **3.39141 ± 0.00550**, 1234=3.39530, 1235=3.38752).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока. Сиды скрининга: `1234, 1235`.

### Важностный критерий прунинга

Для каждого слоя и каждого скрытого нейрона `j` SwiGLU-FFN:
`score_j = ||gate.weight[:, j]||_2 + ||up.weight[:, j]||_2 +
||down.weight[j, :]||_2` (структурированный magnitude-критерий: норма
столбца gate + столбца up + строки down). В каждом слое остаются
`ffn_hidden=657` нейронов с максимальным score (при равенстве — с меньшим
индексом), затем индексы сохраняются по возрастанию; соответствующие
столбцы gate/up и строки down копируются в новую baseline-модель, все прочие
параметры копируются без изменений. Удалено 43 нейрона на слой (172 всего).
Критерий детерминирован, использует только веса (без градиентов) и не
добавляет параметров.

### Честность бюджета и отличия от baseline

- Число optimizer-шагов ровно 2000 (как у `28_4l`), та же расписка
  lr/clip/wd, те же данные/сиды/батчи; финальная модель — baseline-пресет
  1 536 132 параметра.
- Отличие: первые 1000 шагов считаются на более широкой модели
  (1 602 180 параметров, ~+4.3% параметров FFN / ~+2.5% compute на шаг);
  на шаге 1000 веса FFN сжимаются, оптимизатор пересоздаётся (моменты
  сброшены), поэтому фаза 2 начинается с «холодных» моментов AdamW.
- Валидационные замеры на шагах 200–800 (до прунинга) относятся к
  overgrown-модели; замер на шаге 1000 и далее — к финальной baseline-модели.
  Чекпоинт до прунинга не сохраняется как «лучший» (чтобы финальный
  артефакт всегда был baseline v22); финальный чекпоинт сохраняется на
  последнем шаге.
- `parameter_count()` финала: **1 536 132** (проверено в smoke и скрининге).
- Resume с включённым developmental pruning не поддерживается (явный отказ:
  снимок не хранит фазу/ширину); resume без него не затронут. Чекпоинт
  после прунинга — стандартный v22, roundtrip проверен тестом.

## Реализация

- `src/nn/model.h`, `src/nn/model.cpp`: `FfnPruneSummary` и
  `Model::prune_ffn_hidden(target_hidden, summary)`. Метод считает score
  нейронов по текущим весам, пересобирает `blocks_` под целевую ширину,
  копирует выбранные столбцы/строки `gate/up/down` и все остальные веса;
  `config_.ffn_hidden` становится `target_hidden`, `config()` равен
  baseline-пресету; `parameter_count()` = 1 536 132 для 700→657.
- `src/train/trainer.h`, `src/train/trainer.cpp`: в `TrainConfig` —
  `develop_prune_step`, `develop_prune_to` (по умолчанию 0 — выключено);
  в `TrainReport` — `DevelopSummary` (ширины, параметры, удалённые нейроны,
  loss/val до/после, score kept/removed). В `train()` при
  `develop_prune_step>0` после `optimizer.step()` на шаге
  `prune_step` вызывается прунинг, оптимизатор пересоздаётся, аналитика
  `param_info`/`initial_weights` пересобирается; при выключенном механизме
  ветка не исполняется. `update_moe_balance_bias`/eval/checkpoint идут тем
  же путём.
- `apps/train.cpp`: чтение `LLM_DEVELOP_OVERGROW`, `LLM_DEVELOP_PRUNE_STEP`,
  `LLM_DEVELOP_PRUNE_TO`; overgrown-конфиг применяется только к созданию
  `Model` (финальный `config` остаётся baseline), в `metrics.json`
  добавляется блок `developmental_pruning` (только при включённом
  механизме), в stdout — строка `developmental pruning: ...` и итоговая
  `developmental: ...`. Формат модели/чекпоинта не менялся.
- `tests/test_model.cpp`: `Model.DevelopmentalPruningWorks` — синтетика
  (важностный score оставляет заданные нейроны, нулевые удаляет; формы
  gate/up/down; конфиг = narrow; forward конечен), полный пресет 700→657
  (`parameter_count()==1 536 132`, `config()==baseline`), checkpoint
  roundtrip и бит-в-бит совпадение логитов.
- `tests/test_train.cpp`: `Train.DevelopmentalPruningWorks` — 30 шагов
  overgrown→prune→finetune (24→16), finite loss/grad, смена ширины/params
  на baseline, заполнение `DevelopSummary`, детерминизм при одном seed,
  выключенный механизм игнорирует develop-поля и совпадает с дефолтом,
  checkpoint после прунинга соответствует baseline-конфигу.

## Тесты и сборки

- Clean Debug (`out\build\msvc`, `llm_tests`): сборка успешна;
  `Model` **45/45**, `Train` **45/45** (включая новые
  `Model.DevelopmentalPruningWorks` и `Train.DevelopmentalPruningWorks`),
  0 падений.
- Clean Release AVX2 (`out\build\msvc-release-avx2`): сборка успешна;
  `Model` **45/45**, `Train` **45/45**.
- `Train.ReadsOlderCheckpointFormat` не затронут: формат v22 и
  `ModelConfig` не менялись.
- Smoke (`train.exe ... tessera_4l_wide_hd64 2 4 0 1234
  out\build\smoke_struct\develop.llmw`, `LLM_GRAD_CLIP=5`,
  `LLM_LR=0.0007`, `LLM_DEVELOP_OVERGROW=700`,
  `LLM_DEVELOP_PRUNE_STEP=1`, `LLM_DEVELOP_PRUNE_TO=657`): `exit=0`,
  лог: `ffn 700 -> 657, параметров 1602180 -> 1536132, удалено нейронов
  172, score kept 0.5345 / removed 0.4915, оптимизатор пересоздан`;
  финальный `params.total=1536132`, `config.ffn_hidden=657`, чекпоинт и
  `metrics.json` (с блоком `developmental_pruning`) созданы.

## Результаты скрининга (2 сида, 1234–1235)

Команда (env `LLM_DEVELOP_OVERGROW=700`, `LLM_DEVELOP_PRUNE_STEP=1000`,
`LLM_DEVELOP_PRUNE_TO=657`):

```powershell
& 'C:\Users\User\source\repos\LLM\results\tessera_progress\run_stage.ps1' `
  -Experiment '62_developmental_pruning' -Preset 'tessera_4l_wide_hd64' `
  -Base 'tessera_4l_wide_hd64' -Parent '28_budget_4l_wide_hd64' `
  -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007
```

Оба сида завершились `exit=0`, `metrics=True`, `params.total=1536132`,
`config.ffn_hidden=657`; в каждом `metrics.json` есть блок
`developmental_pruning`. Env-конфиг также дописан в `experiment.json`.

| seed | val loss (develop) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41441 | 3.39530 | +0.01911 | 30.40 | 30.05% | 50.33% | 2.0844 | 0.1647 | 1.730 | 0.002300 | 744.0 |
| 1235 | 3.39553 | 3.38752 | +0.00801 | 29.83 | 30.39% | 50.79% | 2.0729 | 0.1773 | 1.731 | 0.002298 | 442.3 |
| **mean ± std** | **3.40497 ± 0.01335** | 3.39141 ± 0.00550 | **+0.01356** | 30.11 | 30.22% | 50.56% | 2.0787 | 0.1710 | 1.730 | 0.002299 | 593.1 |

Оба сида хуже базы по val loss; BPB хуже на обоих (+0.01167 и +0.00489),
context gain хуже на обоих (−0.0225 и −0.0307). acc/top5 в пределах шума и
разнонаправлены: acc 1234 ниже (−0.07 п.п.), 1235 выше (+0.36 п.п.),
top5 1234 ниже (−0.26 п.п.), 1235 чуть выше (+0.07 п.п.). Train loss в конце
3.0894/2.90013 против 3.07875/2.89683 у базы; overfit-gap 0.325/0.495 против
0.317/0.491 — заметного переобучения на early capacity нет (как и выигрыша).

### Промежуточные фазы: overgrown (1–1000) и pruned (1001–2000)

Значения — val loss на контрольных шагах (`validation_history`); на шагах
200–800 модель ещё overgrown (ffn=700), на шаге 1000 и далее — уже pruned
(ffn=657).

| seed | val 400 | val 600 | val 800 (overgrown) | val 1000 (pruned) | val 2000 (final) | train loss before→after prune |
|---|---:|---:|---:|---:|---:|---:|
| 1234 | 4.18060 | 3.88696 | 3.74287 | 3.59163 | 3.41441 | 3.28863 → 3.26566 |
| 1235 | 4.14812 | 3.90053 | 3.67529 | 3.58611 | 3.39553 | 3.43731 → 3.14771 |
| база 1234 | 4.18851 | 3.89804 | 3.73738 | 3.58529 | 3.39530 | — |
| база 1235 | 4.18681 | 3.93453 | 3.67903 | 3.55669 | 3.38752 | — |

- Overgrown-фаза не дала устойчивого выигрыша даже до прунинга: на 400–600
  шагах 1235 чуть лучше базы, 1234 смешанно; на 800 шаге 1234 хуже на
  +0.0055, 1235 лучше на −0.0037. После прунинга на шаге 1000 оба сида хуже
  базы (+0.0063 и +0.0294) — сжатие в baseline-ширину не сохранило
  преимущества (которого и не было).
- `loss_before_prune`/`loss_after_prune` — последний train-loss overgrown-шага
  и первый train-loss pruned-модели на следующем (другом) батче; это не
  парное сравнение, а проверка конечности/масштаба.
- Прунинг удалил 172 нейрона (по 43 на слой). Важностный score (сумма
  L2-норм столбца gate, столбца up и строки down): 1234 kept
  mean 0.8108 / min 0.7304, removed mean 0.7123 / max 0.7377; 1235 kept
  mean 0.8127 / min 0.7320, removed mean 0.7139 / max 0.7386. Удалённые
  нейроны не были мёртвыми: их score лишь ~12% ниже среднего у оставшихся,
  распределение около порога узкое (min kept/max removed — по разным слоям;
  внутри слоя top-K гарантирует kept ≥ removed). Послойной активационной
  статистики (activity/gate-open по нейронам) не логировали — «важность»
  здесь только weight-magnitude; это ограничение прототипа.
- Лучший val loss у обоих сидов на шаге 1800 (3.40873 и 3.39462), поэтому
  при `keep_best=true` чекпоинт сохранён с шага 1800; он уже pruned-baseline
  (ffn=657, 1 536 132 параметра, v22). Метрики сравнения — `validation_final`
  на шаге 2000, как у `28_4l`.

### Контроль норм, градиентов, времени

- clip-события: 0 на обоих сидах; `grad_norm_max` 3.082/3.211 против
  3.196/3.212 у базы; средний `grad_norm` 1.730 против 1.714 (+0.9%);
  `update_ratio` 0.002299 против 0.002276 (+1.0%) — после пересоздания
  оптимизатора и прунинга взрыва/нестабильности нет.
- Время: 744.0 с (1234) и 442.3 с (1235), среднее 593.1 с против 638.0 с у
  базы. 1234 шёл параллельно с фоновым Debug-прогоном тестов (загрузка
  машины), 1235 — уже без него; overgrown-фаза добавляет лишь ~+2.5% compute
  на первых 1000 шагах (1 602 180 против 1 536 132 параметров, +4.3% по
  параметрам FFN), поэтому разница во времени — шум загрузки, не свойство
  механизма.
- `metrics.json` пишет `params.total=1536132`, `config.ffn_hidden=657`,
  `developmental_pruning.pruned_parameters=1536132`; `Train.ReadsOlderCheckpointFormat`
  и формат v22 не затронуты.

## Вывод

**Хуже/ничья** `28_4l`: средний val loss хуже на **+0.01356 ната**
(1234: +0.01911, 1235: +0.00801), BPB хуже на +0.00828, context gain хуже на
−0.0266; acc/top5 в пределах шума (разнонаправлены). Механизм реализован
честно (2000 optimizer-шагов, тот же протокол, финальная модель ровно
1 536 132 параметра, v22), но на tiny-протоколе 2000/seq64 временный
overgrowth FFN 700→657 не даёт выигрыша: overgrown-фаза не показывает
устойчивого преимущества, magnitude-прунинг срезает нейроны с важностью
лишь на ~12% ниже порога (не мёртвые/избыточные), а сброс моментов AdamW
после смены формы добавляет возмущение. Возможные альтернативы (gradient-
based важность, distillation/rewind, больший overgrowth 720–750, более
поздний/ранний prune) в этом скрининге не проверялись — выбран один
вариант по заданию.

Оснований для добора до 5 сидов/fullval нет: оба сида хуже базы по
основной метрике и BPB/context gain, средний эффект (+0.0136) заметно
больше шума 2-сидового скрининга и базы. Negative result сохранён; код,
тесты и артефакты оставлены в ветке `mech/62-developmental-pruning`.

## Файлы

- Код: `src/nn/model.h`, `src/nn/model.cpp`, `src/train/trainer.h`,
  `src/train/trainer.cpp`, `apps/train.cpp`, `tests/test_model.cpp`,
  `tests/test_train.cpp`.
- Результаты: `results/tessera_progress/62_developmental_pruning/experiment.json`,
  `seed_1234/`, `seed_1235/` (логи, metrics, history/validation/layers CSV,
  чекпоинты), `results/tessera_progress/stage_62_developmental_pruning.log`.
- Логи сборки/тестов/смоука: `out/build/build_62_debug.log`,
  `out/build/build_62_release.log`, `out/build/test_62_debug_model.log`,
  `out/build/test_62_debug_train.log`, `out/build/test_62_release_model.log`,
  `out/build/test_62_release_train.log`, `out/build/smoke_62_develop.log`.
