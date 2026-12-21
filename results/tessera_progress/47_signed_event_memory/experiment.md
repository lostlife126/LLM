# 47_signed_event_memory — signed / inhibitory event memory

## Гипотеза

Расширяем существующую surprise-gated event memory двумя банками: возбуждающим
(event) и тормозящим (inhibitory / anti-event). Частые/служебные шаблоны токенов
пишутся преимущественно в тормозящий банк, уникальные события — в возбуждающий;
запись идёт по конкуренции гейтов surprise, чтение вычитает тормозящий вклад с
весом `lambda`. Ожидание: шумные повторы (anti-events) перестают «забивать»
чтение и не мешают вспоминать редкие события (synthetic recall / needle-in-haystack
мотив); риск — коллапс чтения в ноль при слишком сильном торможении, поэтому
`lambda` вынесена в конфиг и проверяется отдельно (в т.ч. `lambda=0` == классическая
event memory).

Prior-art (новизна не заявляется): Neural Turing Machines / DNC (Graves et al.,
2014/2016) — внешняя память с записью/чтением и стиранием; surprise-gated /
event memory — идея записи по неожиданности (surprise) и content-addressed
чтения; signed / inhibitory memory — идея тормозящих следов/anti-Hebbian
паттернов в ассоциативной памяти. Здесь проверяется лишь лёгкий tiny-прототип
в нашем протоколе (2000 шагов, seq 64, ~1.536M параметров).

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=649,event_memory_rank=16,event_memory_layer=1,event_memory_inhibitory=1,event_memory_lambda=1.0`.
- Параметров: **1 536 133** (база `28_4l` 1 536 132; `ffn_hidden` 657→649
  освобождает `8·4·3·128 = 12 288`, event memory добавляет
  `4·128·16 + 1 = 8 193`, второй банк — `2·128·16 = 4 096`; итого +1).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235; полная валидация 3.50542 ± 0.01000).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды: скрининг `1234, 1235`.

### Выбор lambda / режима

- `event_memory_lambda=1.0` — равный вес тормозящего вклада; при `g_neg = 1-g_pos`
  и симметричных K/V-проекциях это нейтральная стартовая точка. `lambda` —
  **конфигурируемый** скаляр (не обучаемый параметр): это даёт прямой контроль
  риска коллапса и гарантирует точное `lambda=0` == классическая event memory;
  на скрининге фиксирован один разумный вариант, без перебора весов.
- `event_memory_inhibitory=0` (default) — механизм полностью выключен, старые
  конфиги/чекпоинты работают как раньше.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`: поля
  `event_memory_inhibitory` (0/1, default 0) и `event_memory_lambda`
  (float, default 1.0, `>= 0`); валидация (`inhibitory` только 0/1, нельзя
  включить без `event_memory_rank`, lambda неотрицательна); вклад
  `2·d_model·rank` в `parameter_count()` при включённом втором банке;
  `to_string()` (`emem=.../signed(l=...)`), `operator==`; overrides
  `event_memory_inhibitory`, `event_memory_lambda`.
- `src/nn/model.h`, `src/nn/model.cpp`: новые `event_memory_inhibitory_key_` и
  `event_memory_inhibitory_value_` (`Linear d_model→rank`, без bias), создаются
  только при `event_memory_inhibitory>0` (RNG старых параметров не сдвигается),
  участвуют в `parameters()/collect()/freeze()`. При `inhibitory==0` вызов
  `event_memory_forward` идёт по старому коду без изменений.
- Знаковое чтение (`event_memory_signed_forward`):
  - гейты записи: `g_pos = sigmoid(RMS(h) - 1)`, `g_neg = 1 - g_pos`
    (конкуренция банков; оба detach от графа, как и раньше);
  - положительный банк: `K+ = W_k h`, `V+ = W_v h`, bias `log(g_pos + 1e-6)`;
  - тормозящий банк: `K- = W_k^- h`, `V- = W_v^- h`, запись масштабируется
    весом `g_neg`;
  - для каждого прошлого слота (causal, строго `t' < t`):
    `score = sim(q, K+) + log(g_pos+eps) - lambda * g_neg * sim(q, K-)`,
    `value = V+ - lambda * g_neg * V-`;
    внимание — тот же `masked_softmax` с causal-маской и тем же
    `event_memory_out_`/`event_memory_read_gate_`. При `lambda=0` члены с
    тормозящим банком зануляются, и математика совпадает с классической
    event memory.
- `src/nn/kv_cache.h`, `src/nn/kv_cache.cpp`: при `event_memory_inhibitory>0`
  добавлены `event_memory_inhibitory_keys_/values_` (batch, capacity, rank) и
  `event_memory_inhibitory_gates_` (batch, capacity, значения `g_neg`);
  `event_memory_prefix`/`append_event_memory` получили опциональные указатели
  второго банка; `kv_bytes()` учитывает второй банк
  (`+ (2·batch·capacity·rank + batch·capacity)·4` байт); `reset()` обнуляет оба
  банка; full forward == пошаговый `KvCache` и причинность проверены тестами.
- `src/serialize/checkpoint.cpp`: `kVersion 22 -> 23`, запись/чтение
  `event_memory_inhibitory` (int64) и `event_memory_lambda` (float) после полей
  v22; старые чекпоинты читаются с default (`inhibitory=0`, механизм выключен).
  `Train.ReadsOlderCheckpointFormat` обновлён: `v23_fields = 12`.

### Отклонения/упрощения

- Surprise — тот же упрощённый proxy `RMS(hidden)` (scale=1, threshold=1), без
  полноценного `-log p(token)`; конкуренция банков — комплементарные гейты
  `g_pos + g_neg = 1`, а не отдельные обучаемые write-гейты.
- Тормозящий банк имеет свои K/V-проекции, но общий query/out/read-gate с
  возбуждающим банком (экономия бюджета параметров, ~1:1 перенос идеи).
- `lambda` фиксирован конфигом (не обучается); это сознательный выбор для
  контроля коллапса и точного `lambda=0`.
- Слоты/консолидация/стирание не реализованы: банк — прошлые события (как в 38).
- Полноценный LM needle-in-haystack на длинном контексте не запускался;
  синтетическая проверка — изолированный deterministic signed read/recall
  (совпадение запроса с возбуждающим vs тормозящим ключом) + тесты на
  конечность/градиенты/причинность.

## Тесты

- `Model.SignedEventMemorySynthetic`: детерминированные веса, запрос совпадает
  с возбуждающим ключом → чтение вдоль value-направления сильнее, чем при
  совпадении с тормозящим ключом (score уменьшается на `lambda*g_neg*sim`;
  оба банка конкурентно пишутся через `g_pos/g_neg`); логиты конечны при
  разном RMS (surprise), без NaN/коллапса.
- `Model.SignedEventMemoryWorks`: `parameter_count()` пресета = **1 536 133**;
  baseline `tessera_4l_wide_hd64` = **1 536 132**, `inhibitory=0`; имена
  `event_memory_inhibitory_key/value.weight`; валидация (inhibitory=2,
  inhibitory без rank, lambda<0); `inhibitory=0` и `inhibitory=1,lambda=0`
  совпадают с классической event memory (логиты); forward конечен;
  причинность; full vs `KvCache`; точный прирост `kv_bytes`
  (`+(2·1·16·16 + 1·16)·4 = 2112` байт); reset/prefill; backward — конечные
  градиенты всех параметров, ненулевые `event_memory_key.weight`,
  `event_memory_inhibitory_key/value.weight`, `event_memory_read_gate`.
- `Train.SignedEventMemoryTrainsAndCheckpoints`: overfit батча с включённым
  механизмом, save/load чекпоинта v23, совпадение `config`/`to_string` и
  логитов.
- Debug (clean-сборка): `Model` **46/46**, `Train` **45/45** — зелёные
  (включая `Model.SignedEventMemorySynthetic`, `Model.SignedEventMemoryWorks`,
  `Train.SignedEventMemoryTrainsAndCheckpoints`, старые
  `Model.EventMemoryWorks`, `Train.EventMemoryTrainsAndCheckpoints` и
  `Train.ReadsOlderCheckpointFormat`).
- Release AVX2 (clean-сборка): успешна. Smoke (2 шага, `LLM_GRAD_CLIP=5`,
  `LLM_LR=0.0007`): `exit=0`, `params=1536133`,
  `model=vocab=1024 ... ffn=649 ... emem=16@1/signed(l=1) ... params=1536133`,
  чекпоинт и `metrics.json` созданы.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 47_signed_event_memory -Preset
'tessera_4l_wide_hd64:ffn_hidden=649,event_memory_rank=16,event_memory_layer=1,
event_memory_inhibitory=1,event_memory_lambda=1.0' -Base tessera_4l_wide_hd64
-Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1536133`.

| seed | val loss (signed) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40393 | 3.39530 | +0.00863 | 30.0822 | 29.94% | 50.15% | 0.4015 | 2.0780 | 0.1791 | 1.730 | 0.003791 | 551.7 |
| 1235 | 3.38181 | 3.38752 | −0.00571 | 29.4240 | 30.17% | 51.18% | 0.4060 | 2.0645 | 0.2019 | 1.736 | 0.003821 | 605.7 |
| **mean ± std** | **3.39287 ± 0.01564** | 3.39141 ± 0.00550 | **+0.00146** | 29.7531 | 30.05% | 50.66% | 0.4037 | 2.0713 | 0.1905 | 1.733 | 0.003806 | 578.7 |

Дополнительно: clip 0% на обоих сидах, `grad_norm_max` 3.070/3.084;
`update_ratio` 0.003806 (заметно выше базы 0.002287 и близко к 38_event_memory
0.003692); среднее время 578.7 с/сид против 549.7 с у базы (разница в пределах
шума загрузки + стоимость двух новых проекций). По сравнению с `28_4l`:
acc 30.05% против 30.31% (−0.26 п.п.), top5 50.66% против 50.59% (+0.07 п.п.),
BPB 2.0713 против 2.0739 (−0.0026, чуть лучше), context gain 0.1905 против
0.1951 (−0.0046).

Сравнение с `38_event_memory` (классическая event memory, r=16, ffn=652):
3.40194 ± 0.01289 (Δ к базе +0.01053). Signed-вариант дал 3.39287 ± 0.01564
(Δ +0.00146): средний loss лучше, чем у 38, на −0.0091, но разброс больше
(0.0156), и относительно `28_4l` это всё ещё ничья/чуть хуже.

## Вывод

**Ничья/чуть хуже** `28_4l`: средний val loss хуже на **+0.0015 ната**
(1234 хуже +0.0086, 1235 лучше −0.0057), std 0.0156 против 0.0055 у базы;
знак эффекта нестабилен между сидами. По метрикам смешанно: BPB/top5 чуть
лучше, acc/context gain чуть хуже. Механизм работает стабильно (`clip=0`,
`grad_norm` ~1.73, конечные градиенты обоих банков, чекпоинт v23 читается),
но на tiny-протоколе 2000/seq64 устойчивого выигрыша не даёт; ослабление
«шумных повторов» тормозящим банком не перевешивает потерю 8 единиц
`ffn_hidden` и цену двух новых проекций. **В 5 сидов/fullval не добираем**;
negative result сохранён, код и тесты — в ветке `mech/47-signed-event-memory`.

## Файлы

- `seed_1234/`, `seed_1235/` — чекпоинты `47_signed_event_memory_s*.llmw`,
  `*.metrics.json`, CSV-истории, `train.log`; `experiment.json`; этот
  `experiment.md`; `../stage_47_signed_event_memory.log`.
