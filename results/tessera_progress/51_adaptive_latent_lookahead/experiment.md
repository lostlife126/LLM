# 51_adaptive_latent_lookahead — адаптивное латентное «думание» (shared low-rank lookahead)

## Гипотеза

Для неуверенных токенов запускать K дополнительных шагов маленького
shared latent-блока над скрытым состоянием, не порождая токены; для
уверенных — 0 шагов (мягкий per-token гейт). Распределение вычислений по
токенам может дать «второй проход» на структурных/алгоритмических токенах
без роста числа токенов и без изменения KV-кэша.

Prior-art: universal/looped transformers (Dehghani et al., 2018; повторное
применение общих весов), adaptive computation time / PonderNet (Graves, 2016;
Banino et al., 2021; per-token адаптивное число шагов через halting),
continuous latent reasoning Coconut (Hao et al., 2024; вычисления в скрытом
пространстве без эмиссии токенов), Mixture-of-Depths (Raposo et al., 2024;
token-wise распределение вычислений). Новизна здесь не заявляется:
проверяется лёгкий прототип в tiny-протоколе (TinyShakespeare, 2000 шагов,
seq 64).

## Конфигурация

- Preset: `tessera_4l_wide_hd64_lookahead`
  (= `tessera_4l_wide_hd64:ffn_hidden=654,lookahead_steps=2,lookahead_rank=17,lookahead_layer=1`),
  `lookahead_steps=2` (K), `lookahead_rank=17` (r), `lookahead_layer=1`
  (после блока слоя 1).
- Параметров: **1 536 005** (база `tessera_4l_wide_hd64` — 1 536 132).
  Вклад lookahead: shared block `2*128*17 = 4352` (down/up без bias),
  gate `Linear(128->1, bias) = 128+1 = 129`; всего **4481**.
  Компенсация: `ffn_hidden 657 -> 654` освобождает
  `4 слоя * 3 матрицы * 3 * 128 = 4608`; итог `1536132 - 4608 + 4481 = 1536005`
  (на 127 параметров ниже бюджета).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды скрининга: `1234, 1235`.

### Выбор варианта для скрининга

Один вариант: K=2, rank=17, layer=1, `ffn_hidden=654`.
K=2 даёт реальное повторное применение общих весов (а не один обычный
low-rank residual), но добавляет лишь ~0.6% forward-вычислений; rank=17
подобран так, чтобы бюджет был максимально близок к 1 536 132 без
превышения. Слой 1 — середина 4-слойной сети, после него остаются слои 2–3
(и финальная нормировка), поэтому lookahead влияет на последующие
представления, но остаётся token-wise и не трогает KV-кэш.

## Реализация

- `src/nn/config.h/.cpp`: поля `lookahead_steps` (K, 0 — выключено),
  `lookahead_rank` (r), `lookahead_layer`; `uses_adaptive_lookahead()`,
  валидация (при K=0 rank=0 и layer=-1; при K>0 rank в (0, d_model],
  layer в [0, n_layers), K<=16; только dense-модель без MLA/MoE/Qwen3.5),
  `to_string()` (`lookahead=KxR@L`), `operator==`, overrides
  `lookahead_steps/rank/layer`, именованный пресет
  `tessera_4l_wide_hd64_lookahead`.
- `src/nn/model.h/.cpp`: при `uses_adaptive_lookahead()` создаются
  `lookahead_down_` (d→r, без bias), `lookahead_up_` (r→d, без bias,
  residual-init), `lookahead_gate_` (d→1, bias). В `Model::forward` после
  `blocks_[layer].forward` на `lookahead_layer`:
  `g = sigmoid(lookahead_gate_(h))` (per-token, по h после блока слоя 1),
  затем K раз `h = h + g * lookahead_up_(silu(lookahead_down_(h)))`.
  Гейт один раз на токен (общий для всех K шагов), мягкая смесь
  дифференцируема; при g→0 токен не меняется. Новые параметры входят в
  `parameters()/collect()/trainable_parameters()/freeze()/enable_lora()`.
  Механизм выключен по умолчанию; `parameter_count()` без override не
  изменился (1 536 132), baseline и порядок RNG для него бит-в-бит прежние.
- Token-wise, без межтокенного состояния: `KvCache`/`kv_bytes()` не
  затронуты, полный forward совпадает с пошаговым `KvCache`, причинность
  сохранена.
- `src/serialize/checkpoint.cpp`: `kVersion 22 -> 23`, запись/чтение трёх
  int64 (`lookahead_steps/rank/layer`); старые чекпоинты читаются с
  выключенным механизмом.
- Диагностика активности гейта: `Model::lookahead_debug_stats()` /
  `reset_lookahead_debug_stats()` (mutable-счётчики токенов, доли gate>=0.5,
  mean/min/max); в чекпоинт и параметры не входят.

### Отклонения/упрощения

- Гейт мягкий (`sigmoid`), а не дискретный hard 0/K с STE: уверенные токены
  получают малый, но не строго нулевой вклад; зато обучение полностью
  дифференцируемо и не требует оценки градиента через дискретное решение.
- Гейт вычисляется один раз по h после блока слоя 1 и переиспользуется на
  всех K шагах (не пересчитывается после каждого шага).
- Shared latent-блок — простой low-rank residual MLP без bias/нормировок:
  `W2 silu(W1 h)`.
- Полноценный синтетический LM-бенчмарк copy/sort/brackets/arithmetic не
  запускался (нет отдельного пайплайна/датасета в этом этапе); вместо него
  сделан компактный детерминированный синтетический тест управляемой
  однослойной модели на адаптивность гейта, K шагов и эквивалентность при
  выключении (см. ниже), а основной замер — tiny-LM протокол.

## Тесты

- `Model.AdaptiveLookaheadSyntheticGate` (детерминированная синтетика):
  управляемая 1-слойная модель с обнулёнными блоками (hidden = эмбеддинг
  токена); гейт от первой координаты даёт g≈0.018 для чётных «уверенных»
  токенов и g≈0.982 для нечётных «неуверенных». Проверено: изменение
  логитов для уверенных < 0.25 от неуверенных (гейт адаптивный, не
  константа), при g≈0 (bias −100) выход совпадает с baseline, K=2 отличается
  от K=1 при одинаковом числе параметров (веса шарятся, второй шаг реально
  выполняется), один набор `lookahead_down.weight`, при K=0 новых параметров
  нет.
- `Model.AdaptiveLatentLookaheadWorks`: пресет/override, `parameter_count()`
  = 1 536 005 у пресета и совпадает с `Model`; состав параметров
  (down/up/gate weight+bias), `trainable_parameters()`; валидация
  (layer вне диапазона, rank=0, rank/layer при K=0, K<0); forward конечен;
  причинность; `full forward == пошаговый KvCache`, `kv_bytes` совпадает с
  выключенным вариантом; backward — все градиенты конечны, градиенты
  down/up/gate weight+bias ненулевые.
- `Train.AdaptiveLatentLookaheadTrainsAndCheckpoints`: overfit батча с
  включённым механизмом, save/load v23, совпадение конфига/`to_string`/
  логитов после roundtrip.
- `Train.ReadsOlderCheckpointFormat`: учтён `v23_fields = 24` (3 int64);
  старый чекпоинт читается с выключенным lookahead.
- Debug: `Model` 46/46, `Train` (см. ниже). Clean Debug и clean Release AVX2
  — успешно. Smoke (2 шага, пресет с lookahead, `LLM_GRAD_CLIP=5`,
  `LLM_LR=0.0007`): см. раздел smoke.

## Smoke

Команда: `train.exe data\tinyshakespeare.txt data\shakespeare-1024.bpe
"tessera_4l_wide_hd64_lookahead" 2 4 0 1234 out\build\smoke_struct\lookahead.llmw`
с `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`. `exit=0`, чекпоинт и `metrics.json`
созданы; в `metrics.json`: `params.total = 1536005`,
`params.trainable = 1536005`, `model` содержит `ffn=654` и
`lookahead=2x17@1`.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 51_adaptive_latent_lookahead -Preset
'tessera_4l_wide_hd64_lookahead' -Base tessera_4l_wide_hd64
-Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1536005`
(elapsed 697.9 s и 545.4 s).

| seed | val loss (lookahead) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.39924 | 3.39530 | +0.00394 | 29.94 | 30.53% | 50.51% | 2.0752 | 0.1449 | 1.737 | 0.003293 | 697.2 |
| 1235 | 3.40336 | 3.38752 | +0.01584 | 30.06 | 30.03% | 50.97% | 2.0777 | 0.1706 | 1.716 | 0.003581 | 544.9 |
| **mean ± std** | **3.40130 ± 0.00291** | 3.39141 ± 0.00550 | **+0.00989** | 30.00 | 30.28% | 50.74% | 2.0764 | 0.1578 | 1.726 | 0.003437 | 621.1 |

Дополнительно: `clip=0%` на обоих сидах, `best_step` 2000/1800,
`grad_norm_mean` 1.726 против 1.714 у базы, `update_ratio` 0.00344 против
0.00228; BPB 2.0764 против 2.0704; context gain 0.1578 против 0.1976;
ppl 30.00 против 29.71; оба сида хуже базы (1234 +0.0039, 1235 +0.0158).
По `runtime.flops_analytic_total_train` метрик оба прогона показывают
19.3455e12 (у базы 19.3471e12), но эта аналитическая оценка не учитывает
lookahead-блок; фактическую стоимость см. ниже.

## Активность гейта и compute-стоимость

Замер на сохранённых чекпоинтах (8 проверочных батчей × 16×64 = 8192
токенов на сид, `lookahead_debug_stats`, сброс перед оценкой):

| seed | токенов | доля gate >= 0.5 | gate mean | gate min | gate max | ожид. шагов (K*mean) |
|---|---:|---:|---:|---:|---:|---:|
| 1234 | 8192 | 10.95% | 0.2633 | 0.0198 | 0.8760 | 0.527 |
| 1235 | 8192 | 11.24% | 0.2913 | 0.0297 | 0.8918 | 0.583 |

Гейт адаптивный и не коллапсировал в 0/1: значения распределены широко
(0.02…0.89), в среднем ~0.26–0.29, «активных» (gate≥0.5) ~11% токенов,
ожидаемое число шагов ~0.53–0.58 при K=2 (мягкий гейт не даёт ровно 0/2
шагов, а масштабирует шаги). Compute-стоимость: shared block — 2×128×17 =
4352 MAC/токен/шаг, K=2 даёт 8704 MAC/токен, gate 128 MAC/токен, итого
8832 MAC/токен ≈ 17.7k FLOP/токен на forward (≈+0.6% к forward-стоимости
модели ~1.5M); в текущей мягкой реализации оба шага выполняются для всех
токенов (compute ×K, без реального пропуска вычислений), поэтому выигрыш
возможен только от качества представления, а не от экономии CPU; при
hard-гейте с порогом ~11% активных токенов экономия была бы возможна, но
требует отдельной реализации/STE.

## Вывод

**Хуже `28_4l`**: средний val loss 3.40130 ± 0.00291 против
3.39141 ± 0.00550 (Δ **+0.00989** ната; оба сида хуже — 1234 на +0.0039,
1235 на +0.0158), BPB и context gain также не улучшились, `update_ratio`
выше. Механизм обучается стабильно (`clip=0`, grad_norm ~1.73, чекпоинт
v23 читается), гейт действительно адаптивный (активность ~11%, mean
~0.26–0.29, диапазон 0.02–0.89), но на tiny-протоколе 2000/seq64 выигрыша
нет; оснований для добора до 5 сидов и fullval нет. Полноценный
синтетический бенчмарк copy/sort/brackets/arithmetic не запускался — вместо
него компактный детерминированный тест гейта/итераций; для проверки
алгоритмической пользы нужен отдельный синтетический пайплайн (и, вероятно,
hard-гейт с реальным пропуском вычислений), это вне данного этапа.
Negative result сохранён; код и тесты оставлены в ветке
`mech/51-adaptive-latent-lookahead`.
