# 39_hierarchical_segmentation — динамическая иерархическая сегментация (прототип)

## Гипотеза

Упрощённый прототип creative #5: на слое `segment_layer` два causal
soft-EMA уровня (fine/coarse) с обучаемыми boundary-гейтами
`b1=sigmoid(W_f h)`, `b2=sigmoid(W_c h)`:
`fine_t = (1-b1_t)*fine_{t-1} + b1_t*h_t`,
`coarse_t = (1-b2_t)*coarse_{t-1} + b2_t*fine_t`.
Выход `coarse_t` проецируется low-rank `down/up` и добавляется к hidden с
обучаемым residual-гейтом. Вопрос: помогает ли динамическое
сегментирование на tiny-протоколе.

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=654,segment_rank=16,segment_layer=1`.
- Параметров: **1 535 879** (база `28_4l` 1 536 132; `ffn` 657→654
  освобождает 4 608, сегментация добавляет `2(d+1)+2·d·r+1 = 4 355`).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель: `28_budget_4l_wide_hd64`.
- `KvCache`: хранит `fine/coarse` состояния `(batch,1,d)`; учтены в `kv_bytes()`.
- Протокол: 2000 шагов, batch 16, seq 64, dropout 0, `eval_batches=8`,
  `diagnostics_every=200`, Release AVX2, 4 потока.
- Сиды: скрининг `1234, 1235`; при пользе — добор до 5.

## Упрощения/отклонения

Нет жёстких границ/STE, пулинга в дискретные сегменты, attention по
сегментам и обратного unpolling — уровни реализованы как causal soft-EMA
с обучаемыми split-гейтами (минимальный прототип для проверки идеи).

## Тесты

- `Model.SegmentationWorks`: параметры/имена, причинность, full vs
  пошаговый `KvCache` (fine/coarse состояния), reset/prefill, `kv_bytes`,
  backward (`segment_fine_gate`/`segment_read_gate` конечны и ненулевы).
- `Train.SegmentationTrainsAndCheckpoints`: overfit + чекпоинт v18 + логиты.
- Debug: Model 39/39, Train 40/40.

## Результаты скрининга (2 сида, 1234–1235)

| seed | val loss (seg) | `28_4l` (база) | Δ | acc | BPB | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40799 | 3.39530 | +0.01269 | — | — | — | — | — |
| 1235 | 3.40653 | 3.38752 | +0.01901 | — | — | — | — | — |
| **mean ± std** | **3.40726 ± 0.00103** | 3.39141 ± 0.00550 | **+0.01585** | 29.88% | 2.0801 | 1.723 | 0.003059 | 534.2 |

## Вывод

Упрощённая иерархическая сегментация (fine/coarse soft-EMA) даёт
**+0.0159 ната** к `28_4l` (оба сида хуже), ppl 30.18 против 29.71.
В 5 сидов не добираем; прототип реализован и покрыт тестами (v18), но
выигрыша на tiny-протоколе не дал.
