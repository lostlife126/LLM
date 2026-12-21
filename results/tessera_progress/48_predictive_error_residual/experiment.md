# 48_predictive_error_residual — predictive-error residual (delta-слой)

## Гипотеза

Residual-поток коррелирован по глубине. Если на выбранном слое вычесть из входа `h`
предсказуемую low-rank часть `p = P_l(h) = V(U(h))` (rank 16), то блок (attention/FFN)
работает с инновацией `e = h − p`, а выход собирается как `h' = p + block(e)`.
Предположение: инновация контрастнее/лучше обусловлена, и при том же бюджете ~1.536M
параметров это даст выигрыш по val loss относительно `28_budget_4l_wide_hd64`.
Контроль: механизм не должен вырождаться в тождество (`P = 0` / `P = I`), предиктор
должен получать ненулевой градиент, причинность и KV-кэш не должны ломаться.

Prior-art: predictive coding (Rao & Ballard, 1999), residual networks (He et al., 2016),
delta/error-driven обучение (delta rule, predictive-coding иерархии). Новизна не
заявляется: проверяется комбинация low-rank предиктора и residual-блока в tiny-протоколе
проекта.

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:ffn_hidden=654,delta_rank=16,delta_layer=2`.
- Слой: `delta_layer=2` (третий из четырёх, перед глобальным слоем); rank 16.
- Предиктор: `p = delta_up(delta_down(h))`, две матрицы без bias:
  `delta_down`: `d_model × rank = 128 × 16`, `delta_up`: `rank × d_model = 16 × 128`.
  Вклад: `2 * 128 * 16 = 4096` параметров.
- Бюджет: `ffn_hidden` уменьшен `657 → 654` (−3 × 4 слоя × 3 × 128 = −4608),
  итого **1 535 620** параметров (baseline `1 536 132`, разница −512; превышения
  бюджета нет).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16, seq 64,
  dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2, 4 threads.
- Сиды скрининга: **1234, 1235**.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`: поля `delta_rank` (0 — выключено),
  `delta_layer` (-1 при выключенном), `uses_delta_residual()`; валидация
  (`delta_rank >= 0`, при 0 `delta_layer == -1`, иначе `0 < delta_rank <= d_model` и
  `0 <= delta_layer < n_layers`); учёт `2 * d_model * delta_rank` в
  `parameter_count()`; `to_string()` выводит `delta=16@2`; `operator==`; overrides
  `delta_rank`, `delta_layer`.
- `src/nn/model.h`, `src/nn/model.cpp`: `Linear delta_down_`, `Linear delta_up_`
  (создаются только при `delta_rank > 0`, `init_std` / `residual_init_std`).
  В `Model::forward` на `layer_id == delta_layer`:
  `p = delta_up_(delta_down_(h))`; `e = h - p`; `hidden = p + Block(e)`.
  При выключенном механизме ветка не выполняется, новые параметры не создаются,
  RNG-поток и логиты baseline не меняются. Предиктор token-wise (действует по
  признакам каждого токена независимо), поэтому новое состояние в `KvCache` не
  добавляется, `kv_bytes()` не меняется, причинность сохраняется.
  Параметры попадают в `parameters()`/`collect()`/`trainable_parameters()`/`freeze()`.
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`, запись/чтение `delta_rank`,
  `delta_layer`; старые чекпоинты читаются с `delta_rank=0`, `delta_layer=-1`.

Отклонения/упрощения: использован один слой (не 1–2) и один token-wise low-rank
предиктор без нелинейности/EMA; нелинейность даёт сам `Block`, а отсутствие состояния
в предикторе сохраняет простоту KV-кэша. `P = 0` (нулевой `delta_up`) проверен как
эквивалентность обычному residual.

## Тесты и сборки

- `Model.DeltaResidualWorks`:
  - baseline `tessera_4l_wide_hd64` выключен по умолчанию, `parameter_count()=1 536 132`,
    `by_name("...:delta_rank=0")` совпадает с baseline, параметров `delta_*` нет;
  - preset с delta: `parameter_count()=1 535 620`, `delta_down.weight`/`delta_up.weight`
    присутствуют, `to_string()` содержит `delta=16@2` и `params=1535620`;
  - валидация отклоняет отрицательный/слишком большой rank, `delta_layer` вне диапазона
    и `delta_layer` без `delta_rank`;
  - forward конечен, причинность сохранена, `full forward == пошаговый KvCache`,
    `kv_bytes()` совпадает с моделью без delta;
  - backward: все градиенты конечны, градиенты `delta_down.weight` и `delta_up.weight`
    ненулевые;
  - синтетика: `e = h − P(h)` отличается от `h` (`p_sq > 1e-12`, `max_diff > 1e-6`),
    энергия инновации не вырождена (`0.1 * h_sq < e_sq < 10 * h_sq`);
  - при `P = 0` (обнулён `delta_up`) логиты совпадают с обычным residual (`1e-5`).
- `Train.DeltaResidualTrainsAndCheckpoints`: overfit батча с delta, save/load v23,
  совпадение `read_config`, `to_string()` и логитов.
- `Train.ReadsOlderCheckpointFormat`: добавлено `v23_fields = 16`, чтение v1-формата
  проверено.
- Clean Debug: сборка `out\build\msvc` успешна; `llm_tests.exe Model` — **45/45**,
  `Train` — **45/45**.
- Clean Release AVX2: сборка `out\build\msvc-release-avx2` успешна; `Model` — **45/45**,
  `Train` — **45/45**.
- Smoke (`train.exe`, 2 шага, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, `ffn_hidden=654,
  delta_rank=16,delta_layer=2`): exit 0, `params=1535620`, в `metrics.json`
  `delta=16@2` и `params=1535620`.

## Скрининг (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 48_predictive_error_residual -Preset
'tessera_4l_wide_hd64:ffn_hidden=654,delta_rank=16,delta_layer=2' -Base
tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235) -GradClip 5.0
-Lr 0.0007`. Оба сида: `exit=0`, `metrics=True`, `params=1535620`.

| seed | val loss (48) | `28_4l` | Δ к `28_4l` | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41126 | 3.39530 | +0.01596 | 30.30 | 30.03% | 50.64% | 0.4028 | 2.0825 | 0.1441 | 1.738 | 0.003820 | 464.1 |
| 1235 | 3.38667 | 3.38752 | −0.00085 | 29.57 | 30.72% | 50.26% | 0.4062 | 2.0675 | 0.1858 | 1.722 | 0.003779 | 464.4 |
| **mean ± std** | **3.39897 ± 0.01739** | 3.39141 ± 0.00550 | **+0.00756** | 29.94 | 30.38% | 50.45% | 0.4045 | 2.0750 | 0.1649 | 1.730 | 0.003800 | 464.2 |

Контроль норм/градиентов: `grad_clip_events = 0` на обоих сидах, `grad_norm_mean`
1.738/1.722 (у `28_4l` 1.713/1.715), NaN/выбросов нет; `update_ratio_mean`
0.00382/0.00378 (выше baseline 0.00226/0.00229), сходимость устойчивая.
Residual RMS по слоям (validation): 1234 `[1.45, 1.80, 2.15, 4.09]`, 1235
`[1.51, 1.92, 2.17, 4.11]`, kurtosis в норме (слой 2: 0.021/0.017), т.е. delta-слой
не привёл к коллапсу/взрыву активаций. В `metrics.json` `validation_context_gain`
0.144/0.186 (ниже baseline 0.187/0.208), BPB 2.0825/2.0675 (baseline 2.0728/2.0680).

## Вывод

**Ничья/хуже** относительно `28_4l`: mean val loss 3.39897 ± 0.01739 против
3.39141 ± 0.00550, Δ **+0.00756**. Сид 1234 заметно хуже (+0.0160), сид 1235 —
в пределах шума/чуть лучше (−0.0009). По качеству смешанно: acc/top5 около baseline,
но BPB и context gain хуже; механизм стабилен (clip=0, градиенты конечны, предиктор
обучается), но выигрыша в tiny-протоколе нет. Запускать 5 сидов/fullval не
рекомендуется; результат — tie/worse (negative/tie). Ветка
`mech/48-predictive-error-residual` оставлена с изменениями в рабочем дереве без
коммита.

Артефакты: `results/tessera_progress/48_predictive_error_residual/experiment.json`,
`seed_1234/train.log`, `seed_1235/train.log`, чекпоинты и `*.metrics.json` в
`seed_1234/`, `seed_1235/`; логи сборок/тестов/смоука —
`out/build/delta_dbg_clean_build.log`, `out/build/delta_rel_clean_build.log`,
`out/build/test_model_delta.log`, `out/build/test_train_delta.log`,
`out/build/test_model_release_delta.log`, `out/build/test_train_release_delta.log`,
`out/build/delta_smoke.log`, `out/build/smoke_struct/delta.llmw*`.
