# 38_event_memory — surprise-gated event memory (упрощённый прототип)

## Гипотеза

Проверяем creative #1 (событийная консолидация памяти) в минимальном
прототипе: на слое `event_memory_layer` скрытые состояния образуют банк
событий `K=W_k(h)`, `V=W_v(h)` (rank 16). Запись каждого токена взвешивается
гейтом `g = sigmoid(RMS(h) - 1)` (surprise proxy из RMS скрытого состояния,
detach от графа); чтение — content-addressed causal cross-attention по
прошлым событиям (`t' < t`) с логарифмическим bias `log(g_{t'}+1e-6)` и
обучаемым residual-гейтом чтения. Слоты/консолидация в этом прототипе
упрощены до банка прошлых событий (см. PLAN/IDEAS §8).

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=652,event_memory_rank=16,event_memory_layer=1`.
- Параметров: **1 536 645** (база `28_4l` 1 536 132; `ffn_hidden` 657→652
  освобождает 7 680, event memory добавляет `4·128·16 + 1 = 8 193`).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель: `28_budget_4l_wide_hd64` (3.39715 ± 0.00741; fullval 3.50542).
- `KvCache`: добавлен банк событий `keys/values (batch, capacity, rank)` и
  `gate_logs (batch, capacity)`; учтён в `kv_bytes()`.
- Протокол: 2000 шагов, batch 16, seq 64, dropout 0, `eval_batches=8`,
  `diagnostics_every=200`, Release AVX2, 4 потока.
- Сиды: скрининг `1234, 1235`; при пользе — добор до 5.

## Тесты

- `Model.EventMemoryWorks`: параметры/имена, причинность (будущий токен не
  меняет прошлые логиты), full forward vs пошаговый `KvCache` с банком
  событий, reset/prefill, `kv_bytes`, backward (градиенты
  `event_memory_key`/`event_memory_read_gate` конечны и ненулевы).
- `Train.EventMemoryTrainsAndCheckpoints`: overfit + чекпоинт v17 + сверка
  логитов.
- Debug: Model 38/38, Train 39/39.

## Упрощения/отклонения

- Нет фиксированных слотов/стирания/фоновой консолидации: банк — прошлые
  события, чтение causal cross-attention с event-весами.
- Surprise = RMS(hidden) с фиксированными `scale=1`, `threshold=1` (detach);
  полноценный `-log p(token)` из логитов — отдельный следующий шаг.

## Что смотрим

- `val loss` против `28_4l`; ppl/acc/top-5/MRR/BPB, скорость, память банка.

## Файлы

- `seed_1234`, `seed_1235/` — чекпоинты, `metrics.json`, CSV-истории,
  `train.log`; `experiment.json`; `../summary.md`.

## Результаты скрининга (2 сида, 1234–1235)

| seed | val loss (event mem) | `28_4l` (база) | Δ | acc | BPB | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41106 | 3.39530 | +0.01576 | — | — | — | — | — |
| 1235 | 3.39283 | 3.38752 | +0.00531 | — | — | — | — | — |
| **mean ± std** | **3.40194 ± 0.01289** | 3.39141 ± 0.00550 | **+0.01053** | 30.23% | 2.0768 | 1.740 | 0.003692 | 485.2 |

## Вывод

Упрощённый surprise-gated event memory даёт **+0.0105 ната** к `28_4l`
(оба сида хуже; ppl 30.02 против 29.71), `update_ratio` выше 0.0037.
В 5 сидов не добираем. Как прототип механизм реализован и покрыт тестами
(v17), но на tiny-протоколе выигрыша не дал.
