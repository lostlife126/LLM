# 60_morphogen_field — causal reaction-diffusion (morphogen) field

## Гипотеза

Реакционно-диффузионное (морфогенетическое) low-dim поле `m_t` на позицию,
обновляемое причинно с обучаемой диффузией и нелинейной реакцией, даёт дешёвый
нелинейный аналог depthwise conv/SSM: поле накапливает контекст и
распространяет/затухает по последовательности, модулируя residual скрытых
состояний. На seq64 ожидается слабый/нулевой эффект (основная мотивация —
длинный контекст: волна/копирование на расстоянии, recall).

Prior-art: reaction-diffusion и морфогенез (A. Turing, «The Chemical Basis of
Morphogenesis», 1952), neural cellular automata (Mordvintsev et al., 2020),
модели с морфоген-полями/клеточными автоматами, а также как нелинейные
обобщения depthwise conv / SSM / Gated DeltaNet. Новизна не заявляется —
проверяется лёгкий causal-прототип в tiny-протоколе.

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=655,morphogen_rank=8,morphogen_layer=1,morphogen_steps=2,morphogen_hidden=59`.
- Целевой бюджет: **1 536 132** (`28_budget_4l_wide_hd64`), фактический
  `parameter_count()` пресета: **1 536 129** (−3 к baseline, без превышения).
  - `ffn_hidden` 657 → 655: `-2 * (4 * 3 * 128) = -3 072`.
  - morphogen-параметры: **3 069**:
    - injection `morphogen_in_` (`d_model -> rank`, без bias): `128 * 8 = 1 024`;
    - reaction MLP `morphogen_react_in_` (`rank -> hidden`, с bias):
      `8 * 59 + 59 = 531`;
    - reaction MLP `morphogen_react_out_` (`hidden -> rank`, с bias):
      `59 * 8 + 8 = 480`;
    - output `morphogen_out_` (`rank -> d_model`, без bias): `8 * 128 = 1 024`;
    - diffusion `morphogen_diffusion` (вектор на канал): `8`;
    - gamma `morphogen_gamma` (скаляр): `1`;
    - read gate `morphogen_read_gate` (скаляр): `1`.
  - Итого: `1 536 132 - 3 072 + 3 069 = 1 536 129`.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Baseline: `tessera_4l_wide_hd64` (`28_budget_4l_wide_hd64`).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`,
  Release AVX2, 4 потока.
- Сиды: `1234, 1235`.

## Реализация

### Формула

На слое `morphogen_layer = 1` в `Model::forward` вызывается
`Model::morphogen_forward(hidden, cache)`. Для каждого токена `t`:

- `h_t` — скрытое состояние позиции `t` (batch, 1, d_model);
- `m_{t-1}`, `m_{t-2}` — последние два состояния поля (на старте/в начале
  нового запроса — нули; при инференсе — из `KvCache`);
- `D = sigmoid(morphogen_diffusion)` ∈ (0, 1) — обучаемая поканальная
  диффузия; `gamma = 0.5 * sigmoid(morphogen_gamma)` ∈ (0, 0.5) — обучаемая
  скорость смешивания (обе границы дают контрактивную схему);
- `K = morphogen_steps = 2` внутренних шага, начиная с `m = m_{t-1}`:
  - причинный 1D-лапласиан: `lap = m + m_{t-2} - 2 * m_{t-1}`;
  - нелинейная реакция:
    `f(m, h_t) = tanh(W2 * tanh(W1 * m + b1) + b2 + B * h_t)`
    (MLP ширины `morphogen_hidden = 59`, `B` — проекция hidden в поле);
  - обновление: `m <- (1 - gamma) * m + gamma * (D * lap + f(m, h_t))`;
- после `K` шагов итоговое поле `m_t` подаётся в residual:
  `h_t <- h_t + sigmoid(gate) * W_out(m_t)`.

Причинность строгая: на позиции `t` используются только `h_t` и прошлые
состояния поля `m_{t-1}`, `m_{t-2}`; будущие токены не затрагиваются.
В пределе `gamma -> 0` или нулевых весах поле остаётся нулевым, и схема
эквивалентна baseline.

### KvCache

- При `morphogen_rank > 0` `KvCache` хранит `morphogen_state_ = m_t` и
  `morphogen_prev_ = m_{t-1}` формы `(batch, 1, morphogen_rank)`.
- `reset()` обнуляет оба тензора.
- `kv_bytes()` учитывает оба тензора: при batch=1, rank=8 прирост
  `2 * 1 * 8 * 4 = 64` байта.
- Реализованы `morphogen_state()`/`set_morphogen_state()`; при `cache != nullptr`
  загрузка состояния идёт как константы (без построения ленты), запись — после
  обработки блока токенов. Полный forward, пошаговый forward и chunked prefill
  (4 + 6) совпадают.

### Другие изменения

- `ModelConfig`: поля `morphogen_rank = 0`, `morphogen_layer = -1`,
  `morphogen_steps = 0`, `morphogen_hidden = 0`, `uses_morphogen_field()`;
  валидация (rank ∈ (0, d_model], layer в диапазоне, steps ∈ [1, 8], hidden ∈
  (0, 4*d_model], только dense без MLA/MoE/Qwen3.5; при rank=0 остальные поля
  обязаны быть 0/-1); `to_string()` (`morphogen=8x2h59@1`), `operator==`,
  override-ключи в `apply_config_override`/`by_name`.
- Выключенный режим не создаёт параметров/состояния; baseline-пресет
  по-прежнему `parameter_count() = 1 536 132`.
- Checkpoint: `kVersion 22 -> 23`, запись/чтение четырёх `int64_t`-полей
  (`rank/layer/steps/hidden`), старые чекпоинты читаются с выключенным
  механизмом; в `Train.ReadsOlderCheckpointFormat` добавлено
  `v23_fields = 32`.
- Параметры входят в `parameters()/collect()/trainable_parameters()/freeze()`
  (через `enable_lora`) и оптимизатор.
- Изменённые файлы: `src/nn/config.h`, `src/nn/config.cpp`,
  `src/nn/model.h`, `src/nn/model.cpp`, `src/nn/kv_cache.h`,
  `src/nn/kv_cache.cpp`, `src/serialize/checkpoint.cpp`,
  `tests/test_model.cpp`, `tests/test_train.cpp`.

### Отклонения/упрощения

- Пространственная сетка заменена на одномерную причинную лапласиан-схему по
  временной оси последовательности (последние два поля); это дешёвая
  дискретизация `D ∇² m`, не полная 2D/1D PDE-сетка.
- Поле модулирует residual через low-rank `W_out` и sigmoid read-gate;
  модуляция attention-гейтов/значений не реализована (выбран более простой
  residual-вариант из карточки).
- `gamma` ограничена сверху 0.5, `D` — сверху 1 ради устойчивости явной схемы.

## Синтетика и тесты

- `Model.MorphogenFieldSynthetic`:
  - нулевые веса механизма → выход совпадает с baseline `< 1e-5` (поле
    остаётся нулевым);
  - причинность: изменение последнего токена не меняет ранние логиты
    (`< 1e-4`);
  - импульс в первой позиции влияет на соседние/поздние позиции (ненулевая
    суммарная дельта логитов);
  - обнуление `morphogen_in.weight` (реакция от hidden) меняет выход;
  - обнуление `morphogen_out.weight` (W_out) меняет выход;
  - изменение `morphogen_diffusion` (D≈0 vs D≈0.5) меняет выход;
  - веса поля ×4: forward конечен, без NaN/взрыва.
- `Model.MorphogenFieldWorks`:
  - `parameter_count()` пресета = 1 536 129 ≤ 1 536 132; `to_string()`
    содержит `morphogen=8x2h59@1`;
  - выключенный пресет (`morphogen_* = 0/-1/0/0`) равен baseline, его
    `parameter_count() = 1 536 132`;
  - валидация отвергает плохие layer/steps/hidden и поля без rank;
  - forward конечен; причинность; `full forward == пошаговый KvCache ==
    chunked prefill (4+6) == reset/prefill` (`< 1e-3`);
  - `kv_bytes()` = baseline + `2 * 1 * 8 * 4 = 64` байта;
  - backward: все градиенты конечны, ненулевые градиенты у
    `morphogen_in`, `morphogen_react_in/out`, `morphogen_out`,
    `morphogen_diffusion`, `morphogen_gamma`.
- `Train.MorphogenFieldTrainsAndCheckpoints`: overfit батча (loss падает
  >10%), save/load v23, совпадение `read_config`, `to_string` и логитов.
- Clean Debug (`out\build\msvc`): `Model` 46/46, `Train` 45/45 — зелёные.
- Clean Release AVX2 (`out\build\msvc-release-avx2`): сборка exit 0;
  `Model` 46/46, `Train` 45/45 — зелёные.
- Smoke (2 шага, batch 4, seq 64, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
  `out\build\smoke_struct\morphogen.llmw`): exit 0, `params=1536129`,
  `model` содержит `morphogen=8x2h59@1`.

## Скрининг (2 сида, 1234–1235)

Запуск: `run_stage.ps1 -Experiment 60_morphogen_field -Preset
'tessera_4l_wide_hd64:ffn_hidden=655,morphogen_rank=8,morphogen_layer=1,morphogen_steps=2,morphogen_hidden=59'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235)
-GradClip 5.0 -Lr 0.0007`. Оба сида: `exit=0`, `metrics=True`,
`params=1536129`.

| seed | val loss (morphogen) | `28_4l` (baseline) | Δ к baseline | ppl | acc | top5 | BPB | ctx gain | grad_norm | grad_norm_max | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40617 | 3.39530 | +0.01087 | 30.150 | 30.12% | 50.27% | 2.0794 | 0.1737 | 2.205 | 3.121 | 0.002981 | 711.8 |
| 1235 | 3.38705 | 3.38752 | −0.00047 | 29.579 | 30.94% | 51.14% | 2.0677 | 0.1656 | 2.255 | 3.284 | 0.002970 | 591.1 |
| **mean ± std** | **3.39661 ± 0.01352** | **3.39141 ± 0.00550** | **+0.00520** | 29.864 | 30.53% | 50.71% | 2.0736 | 0.1697 | 2.230 | 3.202 | 0.002976 | 651.5* |

\* среднее время на сид; baseline mean `28_4l` ≈ 638.0 c/сид
(653.7 / 622.3 c).

Для сравнения, baseline `28_4l` (1234–1235): BPB 2.0704, context gain
0.1976, acc 30.08%, top5 50.66%, update_ratio 0.00228.

Контроль: `grad_clip_events = 0`, NaN/взрывов нет; `grad_norm` в норме
(2.205/2.255, max 3.121/3.284); `update_ratio` ~0.00298 — выше baseline
~0.00228 (~+31%). Время на сид выше baseline на ~2% (651.5 vs 638.0 c).

## Вывод

На seq64-пилоте **пользы нет: среднее чуть хуже baseline** —
`3.39661 ± 0.01352` против `3.39141 ± 0.00550` (Δ **+0.00520**): сид 1234
заметно хуже (+0.01087), сид 1235 практически ничья (−0.00047). BPB и
context gain ниже baseline (2.0736 vs 2.0704; 0.1697 vs 0.1976), acc/top5
незначительно выше (30.53%/50.71% vs 30.08%/50.66%), разброс по сидам
больше (std 0.0135 vs 0.0055). Обучение стабильно, причинность и KvCache
подтверждены тестами (включая chunked prefill).

Рекомендация главному агенту: по seq64-результату **не запускать 5
сидов/fullval** (сигнал отрицательный/в пределах шума). Если проверять
механизм на длинном контексте, информативнее отдельный синтетический
тест «волна/копирование на расстоянии» и seq-LM на 256/512/1024, чем ещё
один прогон seq64; на seq64 поле не окупает себя.

## Артефакты

- `results/tessera_progress/60_morphogen_field/experiment.json`
- `results/tessera_progress/60_morphogen_field/seed_1234/train.log`,
  `seed_1234/60_morphogen_field_s1234.llmw.metrics.json`,
  `seed_1234/60_morphogen_field_s1234.llmw`
- `results/tessera_progress/60_morphogen_field/seed_1235/train.log`,
  `seed_1235/60_morphogen_field_s1235.llmw.metrics.json`,
  `seed_1235/60_morphogen_field_s1235.llmw`
- `results/tessera_progress/stage_60_morphogen_field.log`
- `out/build/smoke_struct/morphogen.llmw.metrics.json`
