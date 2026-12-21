# 45_cpc_aux — contrastive predictive coding (InfoNCE) aux-loss

## Гипотеза

Дополнительный сигнал о долговременной структуре без изменения архитектуры,
параметров и инференса: между скрытыми состояниями финального слоя
`h_t` и `h_{t+k}` добавляется InfoNCE-loss. Якорь `h_t` и позитив `h_{t+k}`
L2-нормируются, позитив отсоединён (stop-gradient), negatives — остальные
позиции `t'` той же последовательности (кандидаты `h_{t'+k}`). При
`cpc_weight=0` механизм полностью выключен и совпадает с baseline.

Prior-art: CPC/InfoNCE — van den Oord et al., 2018 («Representation Learning
with Contrastive Predictive Coding»). Новизна здесь не заявляется: это
лёгкий aux-loss между временными скрытыми состояниями в нашем tiny-протоколе
(2000 шагов, seq 64), без новых параметров.

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:cpc_weight=0.1`
  (по умолчанию `cpc_horizon=4`, `cpc_temperature=0.1`).
- Параметров: **1 536 132** (как у `28_budget_4l_wide_hd64`; новых
  параметров нет).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды: скрининг `1234, 1235`.

### Выбор веса/horizon/temperature

- `cpc_weight=0.1` — середина рекомендованного диапазона 0.05–0.2; при
  стартовом InfoNCE ~log(60)≈4.1 вклад aux в полный loss ~0.4 ната, это
  заметный, но не доминирующий сигнал рядом с LM cross-entropy.
- `cpc_horizon=4` — предсказание на 4 токена вперёд (≈6% окна seq 64):
  достаточно далеко, чтобы требовать долговременной структуры, но остаётся
  60 якорей/кандидатов на последовательность.
- `cpc_temperature=0.1` — скалярное произведение единичных векторов
  масштабируется ×10 (типичный |dot| ~ 1/sqrt(128) ≈ 0.09 → логиты ~0.9),
  без насыщения softmax и без коллапса.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`: поля `cpc_weight` (0 — выключено),
  `cpc_horizon`, `cpc_temperature`; `uses_cpc()`, валидация, `to_string()`,
  `operator==`; overrides `cpc_weight`, `cpc_horizon`, `cpc_temperature`.
- `src/nn/model.cpp`: в `Model::forward` после `final_norm_`, только при
  `cpc_weight > 0` и переданном приёмнике aux-losses (путь обучения), при
  `seq > cpc_horizon`:
  `z = h / sqrt(sum(h^2, d) + 1e-6)`, `scores = z_anchor @ z_target^T / T`,
  `InfoNCE = cross_entropy(scores_i, i)` по позициям `t=0..seq-k-1`
  (метки — диагональ), aux добавляется в общий loss с весом `cpc_weight`.
  При инференсе (`moe_aux_losses == nullptr`) блок не выполняется, логиты и
  `KvCache` не меняются.
- `src/serialize/checkpoint.cpp`: версия формата `22 -> 23`, запись/чтение
  `cpc_weight`, `cpc_horizon`, `cpc_temperature`; старые чекпоинты читаются
  с дефолтами (`cpc_weight=0`, механизм выключен).
- Логирование: вес/шаг/температура видны в `preset` и строке `model` в
  `metrics.json` (`cpc=0.1/k4/t0.1`); отдельная метрика aux-loss не
  добавлялась, чтобы не менять формат `metrics.json`.

### Отклонения/упрощения

- `h_t` берётся с выхода `final_norm_` последнего слоя (без отдельного
  обучаемого слоя/проекции — иначе вырос бы `parameter_count`).
- Позитив `h_{t+k}` отсоединён stop-gradient; negatives — только позиции
  той же последовательности (без межбатчевых negatives), чтобы не
  раздувать матрицу сходства и не смешивать примеры.
- Отдельной метрики aux-loss в `metrics.json` нет; aux входит в общий
  `train_loss` и виден в конфиге (`model`, `preset`).

## Тесты

- `Model.CpcAuxWorks`:
  - `parameter_count()` для пресета с `cpc_weight=0.1` = **1 536 132**;
  - при `cpc_weight=0` (в т.ч. с иными horizon/temperature) логиты и loss
    бит-в-бит совпадают с baseline-конфигом;
  - включённый CPC не меняет инференс-логиты, полный loss конечен и больше
    CE-части (aux реально добавлен), backward даёт конечные градиенты всех
    обучаемых параметров и ненулевые для embedding/query;
  - причинность сохранена (изменение последнего токена не двигает ранние
    логиты); `full forward == пошаговый KvCache`, `kv_bytes` не меняется;
  - синтетический InfoNCE: позитив ближе негативов, градиентные шаги
    уменьшают loss.
- `Train.CpcAuxTrainsAndCheckpoints`: overfit батча с `cpc_weight=0.1`,
  сохранение/чтение чекпоинта v23, совпадение конфига и логитов после
  roundtrip.
- `Train.ReadsOlderCheckpointFormat`: учтён `v23_fields = 16` (float + int64 +
  float), старый чекпоинт читается с выключенным CPC.
- Debug: `Model` 45/45, `Train` 45/45. Release AVX2: `Model` 45/45,
  `Train` 45/45.
- Clean Debug и clean Release AVX2 — успешно. Smoke (2 шага, `cpc_weight=0.1`,
  `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`): `params=1536132`, чекпоинт и
  `metrics.json` созданы.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 45_cpc_aux -Preset
'tessera_4l_wide_hd64:cpc_weight=0.1' -Base tessera_4l_wide_hd64
-Parent 28_budget_4l_wide_hd64 -Seeds 1234,1235 -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1536132`.

| seed | val loss (CPC) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41023 | 3.39530 | +0.01493 | 30.27 | 30.46% | 50.78% | 2.0819 | 0.1852 | 1.702 | 0.002275 | 560.1 |
| 1235 | 3.38406 | 3.38752 | −0.00346 | 29.49 | 30.61% | 51.08% | 2.0659 | 0.2074 | 1.701 | 0.002276 | 499.2 |
| **mean ± std** | **3.39715 ± 0.01850** | 3.39141 ± 0.00550 | **+0.00574** | 29.88 | 30.53% | 50.93% | 2.0739 | 0.1963 | 1.701 | 0.002275 | 529.6 |

Дополнительно: clip 0% на обоих сидах, `grad_norm_max` 3.669/3.797;
среднее время 529.6 с/сид (у базы на тех же сидах 638.0 с, но разница
отражает шум загрузки машины, а не ускорение: CPC добавляет вычисления);
BPB 2.0739 против 2.0704 у базы; context gain 0.1963 против 0.1976;
acc/top5 чуть выше (+0.45 п.п./+0.27 п.п.), MRR 0.4064 против 0.4033.

## Вывод

**Ничья/чуть хуже** `28_4l`: средний val loss хуже на **+0.0057 ната**
(один сид лучше на −0.0035, другой хуже на +0.0149), разброс вырос с 0.0055
до 0.0185; BPB и context gain не улучшились. Aux-loss обучается стабильно
(`clip=0`, `grad_norm` ~1.70, чекпоинт v23 читается), но на tiny-протоколе
2000/seq64 выигрыша не даёт. Оснований для добора до 5 сидов и fullval нет:
механизм не лучше базы устойчиво ни на одном из двух сидов (1 лучше / 1 хуже),
средний эффект в пределах/за шумом в худшую сторону. Negative result
сохранён; код и тесты оставлены в ветке `mech/45-cpc-aux`.
