# 46_kwta_ffn — sparse dictionary FFN через k-WTA

## Гипотеза

Заменить dense FFN (SwiGLU) в `tessera_4l_wide_hd64` на разреженный
overcomplete-словарь: `W (d_model -> m)`, разреженный код
`a = top-k(W h)` (k-WTA, hard top-k + straight-through estimator), выход
`y = D a` (`D: m -> d_model`). Отдельного router/экспертов нет. При равном
бюджете параметров (~1.536M) проверить, даёт ли sparse dictionary FFN выигрыш
над dense SwiGLU на tiny-протоколе (`28_budget_4l_wide_hd64`).

Prior-art: sparse coding и dictionary learning (Olshausen & Field, 1996;
представление сигнала разреженным кодом по overcomplete-словарю), k-WTA /
top-k активации и straight-through estimator для дискретного отбора
активных нейронов — известные идеи. Новизна здесь не заявляется: проверяется
замена dense FFN на k-WTA sparse dictionary FFN в tiny-LM при равном бюджете.

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:ffn=kwta,kwta_dict=985,kwta_topk=8`.
- Словарь: `m = 985`, `k = 8` (0.81% активных атомов на токен).
- Параметров: **1 535 620** (baseline `28_4l` — **1 536 132**).
  Расчёт: non-FFN часть 526 980; dense FFN = `3 * 128 * 657 = 252 288`
  на слой; k-WTA = `2 * 128 * 985 = 252 160` на слой. Итого
  `526 980 + 4 * 252 160 = 1 535 620` (−512 к baseline, −128 на слой;
  `m = 985.5` дало бы точное равенство, выбрано `m = 985`).
  `m = 985` — overcomplete относительно `d_model=128` (7.7×) и в 1.5×
  шире dense `ffn_hidden=657` (равный бюджет с двумя матрицами вместо трёх).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235; 5-сидовый полный прогон: 3.50542 ± 0.01000).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды скрининга: `1234, 1235`.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`:
  - `FfnKind::kWta` (по умолчанию остаётся `kSwiGlu`, механизм выключен);
  - поля `kwta_dict_hidden` (0 — выключено) и `kwta_topk`;
  - `uses_kwta()`, валидация (`kwta_dict_hidden > 0`, `kwta_topk > 0`,
    `kwta_topk <= kwta_dict_hidden`, поля обнулены при `ffn != kWta`,
    не сочетается с MoE/MLA);
  - `parameter_count()` для `kWta`: `2 * d_model * kwta_dict_hidden`
    (+ bias при `mlp_bias`); `ffn_matrix_count() == 2`,
    `ffn_has_gate() == false`;
  - overrides: `ffn=kwta` (также `ffn_kind=kwta`), `kwta_dict=...`
    (алиас `kwta_dict_hidden=...`), `kwta_topk=...`; `to_string()` печатает
    `ffn_kind=kwta kwta=985x8`; поля включены в `operator==`.
- `src/ops/elementwise.*`, `src/autograd/nn.*`: новая операция
  `kwta_topk(input, k)` — по последней оси оставляет `k` наибольших значений
  строки, остальные зануляет; tie-break детерминированный (меньший индекс).
  Обратный проход — straight-through estimator (STE): градиент проходит
  только через активные позиции, остальные получают 0. Форма входа не
  меняется; работает для любой формы с последней осью = `m`.
- `src/nn/model.h`, `src/nn/model.cpp`: `Mlp` при `kind_ == kWta` использует
  `up_` как словарь `W (d_model -> m)` и `down_` как `D (m -> d_model)`,
  `gate_` не создаётся; forward: `z = up_(input)`, `a = kwta_topk(z, k)`,
  `y = down_(a)`. `collect()`/`freeze()`/LoRA учитывают только `up_`/`down_`.
- `src/serialize/checkpoint.cpp`: формат `kVersion 22 -> 23`; запись/чтение
  `kwta_dict_hidden`, `kwta_topk`; чекпоинты v22 и старше читаются с
  нулевыми полями (механизм выключен).
- `apps/train.cpp`: `ffn_name()` теперь пишет `kwta` в `config.ffn_kind`
  в `metrics.json` (строка `model` и раньше содержала `ffn_kind=kwta`).
- Активные атомы: на синтетическом тесте `16 x 64`, `k=4` проверяется, что
  в каждой строке ровно `k` ненулевых и что активных атомов > 20 из 64
  (детерминированно). Отдельной метрики usage/dead-atom в обучении нет —
  это риск/ограничение (см. ниже).

### Отклонения/упрощения

- Реализован hard top-k с STE (без soft-threshold): выбранные `k` значений
  сохраняются как есть (включая знак), невыбранные = 0; backward — маска
  активных позиций. Схема эквивалентна k-WTA и даёт ровно `k` ненулевых на
  токен.
- Нет auxiliary loss/load-balancing и нет штрафа за мёртвые атомы: в отличие
  от MoE, отдельного router нет, а балансировка словаря не добавлялась,
  чтобы не менять протокол сравнения.
- Нет отдельной нормализации `a`/`D`; инициализация словаря та же, что у
  линейных слоёв (`init_std` / `residual_init_std`).
- Отдельной метрики средней доли активных атомов/usage в `metrics.json` нет;
  dead-atom риск не измерялся в ходе обучения.

## Тесты

- `Model.KwtaFfnWorks`:
  - при выключенном механизме (`tessera_4l_wide_hd64`) `ffn_kind=swiglu`,
    `kwta_* = 0`, `parameter_count() = 1 536 132`, логиты бит-в-бит
    совпадают с явным `ffn=swiglu`;
  - при включённом `ffn=kwta,kwta_dict=985,kwta_topk=8`:
    `parameter_count() = 1 535 620`, 4 слоя с `up`/`down` без `gate`,
    сумма numel параметров равна `parameter_count()`, forward конечен,
    причинность сохранена, `full forward == пошаговый KvCache`, `kv_bytes`
    совпадает с dense-моделью, backward даёт конечные градиенты всех
    параметров, градиенты `mlp.up/down` ненулевые; проверяются ошибки
    валидации;
  - синтетический top-k/STE вынесен в `Nn.KwtaTopkIsSparseSteAndDeterministic`
    (см. ниже).
- `Nn.KwtaTopkIsSparseSteAndDeterministic`: ровно `k` ненулевых в строке,
  детерминизм и tie-break, отрицательные значения (signed top-k), маска
  STE в backward (1 на активных, 0 на остальных), конечность градиентов,
  диверсификация активных атомов на `16 x 64`, `k=4` (> 20 активных из 64).
- `Train.KwtaFfnTrainsAndCheckpoints`: overfit батча с `ffn=kwta`
  (`kwta_dict=32,kwta_topk=4`, 40 шагов), сохранение/чтение чекпоинта v23,
  совпадение конфига (`==`, `to_string()`) и логитов после roundtrip.
- `Train.ReadsOlderCheckpointFormat`: добавлены `v23_fields = 16`
  (`kwta_dict_hidden` + `kwta_topk`, два int64); старый чекпоинт v1
  читается с выключенным механизмом.
- Debug: `Model` 45/45, `Nn` 34/34, `Train` 45/45 (Release AVX2:
  `Model` 45/45, `Nn` 34/34, `Train` 45/45).
- Clean Debug и clean Release AVX2 — успешно.
- Smoke (2 шага, `ffn=kwta,kwta_dict=985,kwta_topk=8`,
  `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, batch 4): чекпоинт и `metrics.json`
  созданы; `model` содержит `ffn_kind=kwta kwta=985x8`,
  `params.total = params.trainable = 1 535 620`,
  `config.ffn_kind = "kwta"`.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 46_kwta_ffn -Preset
'tessera_4l_wide_hd64:ffn=kwta,kwta_dict=985,kwta_topk=8' -Base
tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds 1234,1235
-GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1535620`.

| seed | val loss (k-WTA) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.51532 | 3.39530 | +0.12002 | 33.63 | 28.15% | 48.67% | 0.3838 | 2.1460 | 0.1506 | 1.264 | 0.000249 | 529.8 |
| 1235 | 3.48011 | 3.38752 | +0.09259 | 32.46 | 28.30% | 49.26% | 0.3871 | 2.1245 | 0.2198 | 1.287 | 0.000254 | 549.9 |
| **mean ± std** | **3.49772 ± 0.02490** | 3.39141 ± 0.00550 | **+0.10631** | 33.05 | 28.22% | 48.97% | 0.3854 | 2.1353 | 0.1852 | 1.275 | 0.000251 | 539.9 |

Дополнительно: clip 0% на обоих сидах (`grad_clip_events=0`),
`grad_norm_max` 2.079/2.133; среднее время 539.9 с/сид (у базы на тех же
сидах 638.0 с; разница отражает шум загрузки машины, а не ускорение:
линейная часть FFN по числу элементов матриц примерно равна, сверху
добавляется top-k). Seed 1234: `val_best = 3.51532` на шаге 2000;
seed 1235: `val_best = 3.47967` на шаге 1800, финал 3.48011.
`update_ratio` ~0.00025 против ~0.00227 у базы (≈9× меньше), `grad_norm`
~1.28 против ~1.71: возможно, hard top-k + STE даёт более слабый/шумный
сигнал на словарь; это наблюдение, а не доказанная причина.
Тренировочные потери в конце: 3.250 / 3.063, т.е. модель переобучается
сильнее, чем растёт качество на валидации.

## Вывод

**Хуже** `28_4l`: средний val loss хуже на **+0.1063 ната** (2/2 сида хуже:
+0.1200 и +0.0926), ppl 33.05 против 29.88, acc 28.22% против 30.31%,
top5 48.97% против 50.59%, BPB 2.1353 против 2.0704; context gain
практически не изменился (0.1852 против 0.1976). Механизм обучается
стабильно (clip=0, градиенты конечные, чекпоинт v23 читается), но на
tiny-протоколе 2000/seq64 заменa dense SwiGLU на k-WTA sparse dictionary
FFN при равном бюджете даёт существенно худший результат. Оснований для
добора до 5 сидов и fullval нет: negative result сохранён; код и тесты
оставлены в ветке `mech/46-kwta-ffn`. Основные риски/ограничения:
отсутствие usage/dead-atom метрики в обучении, hard top-k без
soft-threshold и без auxiliary load-balancing/usage-loss.
