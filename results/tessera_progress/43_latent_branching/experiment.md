# 43_latent_branching — ветвящееся латентное планирование (прототип)

## Гипотеза

Упрощённый прототип creative #4: на слое `branch_layer` hidden проецируется
в `branch_count` латентных ветвей ранга `branch_rank`; все ветви проходят
общий `branch_mix` Linear, затем cross-branch softmax-смешивание (внимание
между ветвями одного токена) и обучаемый арбитр (Linear→1 + softmax по
ветвям); взвешенный контекст проецируется обратно в residual с обучаемым
гейтом. Ветвление только внутри токена (без рекуррентности/cache-состояния).

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=654,branch_count=4,branch_rank=8,branch_layer=1`.
- Параметров: **1 536 718** (база `28_4l` 1 536 132; `ffn` 657→654
  освобождает 4 608, ветвление добавляет `4·128·8 + 8·8 + (8+1) + 8·128 + 1 = 5 194`).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель: `28_budget_4l_wide_hd64`.
- Протокол: 2000 шагов, batch 16, seq 64, dropout 0, `eval_batches=8`,
  `diagnostics_every=200`, Release AVX2, 4 потока.
- Сиды: скрининг `1234, 1235`; при пользе — добор до 5.

## Упрощения/отклонения

Ветви не проходят полный общий transformer-блок (только линейный
branch-mix + cross-branch attention); нет aux-loss на диверсити ветвей.
Это минимальный прототип ветвления/арбитража.

## Тесты

- `Model.LatentBranchingWorks`: параметры/имена, причинность, full vs
  пошаговый `KvCache`, reset/prefill, backward (`branch_proj`/`branch_read_gate`
  конечны и ненулевы).
- `Train.LatentBranchingTrainsAndCheckpoints`: overfit + чекпоинт v21 +
  сверка логитов.
- Debug: Model 43/43, Train 43/43 (включая `LatentBranchingTrainsAndCheckpoints`, чекпоинт v21).

## Результаты скрининга (2 сида, 1234–1235)

| seed | val loss (branch) | `28_4l` (база) | Δ | acc | BPB | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.39979 | 3.39530 | +0.00449 | — | — | — | — | — |
| 1235 | 3.40030 | 3.38752 | +0.01278 | — | — | — | — | — |
| **mean ± std** | **3.40004 ± 0.00036** | 3.39141 ± 0.00550 | **+0.00863** | 30.14% | 2.0757 | 1.726 | 0.003108 | 692.8 |

## Вывод

Латентное ветвление (4 ветви × ранг 8, branch-mix, cross-branch
attention, арбитр) даёт **+0.0086 ната** к `28_4l` (оба сида хуже),
ppl 29.97 против 29.71, `update_ratio` выше 0.0031. В 5 сидов не
добираем; прототип реализован и покрыт тестами (v21), но выигрыша на
tiny-протоколе не дал.
