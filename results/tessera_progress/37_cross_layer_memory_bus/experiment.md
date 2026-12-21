# 37_cross_layer_memory_bus — межслойная шина памяти (CrossLayerMemory)

## Гипотеза

Проверяем первый из творческих механизмов (creative #2): ранний слой
`source_layer` пишет сжатый банк представлений rank `r` через `W_write`,
поздний слой `target_layer` читает его causal cross-attention
(`q=W_q(h)`, `k=v=bank`, causal `masked_softmax`, `out=W_out(ctx)`) с
обучаемым residual-гейтом `sigmoid(gate)`. Вопрос: даёт ли «возврат» к
ранним признакам выигрыш при том же бюджете.

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=649,cross_memory_rank=32,cross_memory_source_layer=1,cross_memory_target_layer=3`.
- Параметров: **1 536 133** (база `28_4l` 1 536 132; `ffn_hidden` 657→649
  освобождает 12 288, cross-memory добавляет `3·128·32+1 = 12 289`).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель: `28_budget_4l_wide_hd64` (3.39715 ± 0.00741; fullval 3.50542).
- `KvCache`: добавлен банк `(batch, capacity, rank)`; учтён в `kv_bytes()`.
- Протокол: 2000 шагов, batch 16, seq 64, dropout 0, `eval_batches=8`,
  `diagnostics_every=200`, Release AVX2, 4 потока.
- Сиды: скрининг `1234, 1235`; при пользе — добор 1236–1238 до 5.

## Тесты

- `Model.CrossLayerMemoryWorks`: параметры/имена, причинность (изменение
  будущего токена не меняет прошлые логиты), full forward vs пошаговый
  `KvCache` с банком, reset/prefill, `kv_bytes`, backward (градиенты
  `cross_memory_write`/`cross_memory_gate` конечны и ненулевые).
- `Train.CrossLayerMemoryTrainsAndCheckpoints`: overfit + чекпоинт v16 +
  сверка логитов.
- Debug: Model 37/37, Train 38/38.

## Что смотрим

- `val loss` против `28_4l`; ppl/acc/top-5/MRR/BPB, скорость, память банка.

## Файлы

- `seed_1234`, `seed_1235/` — чекпоинты, `metrics.json`, CSV-истории,
  `train.log`; `experiment.json`; `../summary.md`.

## Результаты скрининга (2 сида, 1234–1235)

| seed | val loss (xmem) | `28_4l` (база) | Δ | acc | BPB | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40979 | 3.39530 | +0.01449 | — | — | — | — | — |
| 1235 | 3.37815 | 3.38752 | −0.00937 | — | — | — | — | — |
| **mean ± std** | **3.39397 ± 0.02237** | 3.39141 ± 0.00550 | **+0.00256** | 30.52% | 2.0719 | 1.735 | 0.003836 | 474.2 |

## Вывод

`CrossLayerMemory` (+12 289 параметров, `ffn_hidden` 657→649) даёт
**ничью/чуть хуже** `28_4l`: +0.0026 ната в среднем, один сид лучше
(−0.0094), другой хуже (+0.0145), разброс вырос до 0.0224. `update_ratio`
почти вдвое выше (0.0038 против 0.0023). Явного выигрыша нет; в 5 сидов
не добираем. Механизм реализован и покрыт тестами (v16), но как
архитектурный кандидат на tiny-протоколе не прошёл.
