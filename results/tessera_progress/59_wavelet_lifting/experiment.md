# 59_wavelet_lifting — causal multi-resolution wavelet lifting

## Гипотеза

Многоуровневый lifting-вейвлет над скрытыми состояниями на одном из средних слоёв
даёт residual-потоку точные multi-scale признаки (детали чётных/нечётных позиций и
обновлённые агрегаты) без потери информации, в отличие от lossy-сегментации (39).
Для причинности выбран causal-вариант: `odd' = odd - P(even)` (predictor смотрит
только на текущий/прошлый чётный токен), `even' = even + U(odd_prev)` (update
использует только detail предыдущей пары; для первой пары вклад нулевой). Схема
обратима и проверяется на синтетике; на seq64 — быстрый пилот, целевой смысл —
длинный контекст (seq 256/512/1024).

Prior-art: lifting scheme / wavelets (W. Sweldens, «The lifting scheme: A
construction of second generation wavelets», 1995/1998; multiresolution analysis),
wavelet neural networks, multiresolution / renormalization-group идеи, а также
invertible flows и learned wavelet-like преобразования. Новизна не заявляется:
проверяется лёгкий causal-прототип в tiny-протоколе проекта.

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=649,wavelet_rank=8,wavelet_levels=3,wavelet_layer=1`.
- Фактическое число параметров: **1 536 132** (точно как `28_budget_4l_wide_hd64`).
  - `ffn_hidden` 657 → 649: минус `8 * 4 * 3 * 128 = 12 288` параметров
    (1 единица `ffn_hidden` = `4 * 3 * 128 = 1536`);
  - wavelet: 3 уровня × 4 матрицы low-rank (`P_down d×r`, `P_up r×d`,
    `U_down d×r`, `U_up r×d`) = `3 * 4 * 128 * 8 = 12 288`;
  - итог: `1 536 132 - 12 288 + 12 288 = 1 536 132`, превышения нет.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Базовый пресет для сравнения: `tessera_4l_wide_hd64` (`28_budget_4l_wide_hd64`).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16, seq 64,
  dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2, 4 потока.
- Сиды: `1234, 1235`.

## Реализация

### Lifting-схема

В `Model::forward` после блока слоя `wavelet_layer` (выбран слой 1) вызывается
`Model::wavelet_transform(hidden, position_offset, cache)`. Для уровня
`l = 0 .. L-1` (`L = wavelet_levels = 3`) шаг `stride = 2^l`; уровень действует на
позиции `p`, делящиеся на `stride`, с номером пары `k = p / stride`:

- нечётная пара (`k` нечётно, `p = (2k+1)·stride`):
  `odd' = x - P_l(even)`, где `P_l(x) = P_up_l(P_down_l(x))` (low-rank без bias,
  rank 8), а `even` — последнее обновлённое чётное значение этого уровня;
  результат `odd'` является detail и сохраняется в состоянии `odd_state[l]`;
- чётная пара (`k` чётно, `p = 2k·stride`):
  `even' = x + U_l(odd_prev)`, где `U_l(x) = U_up_l(U_down_l(x))`; `odd_prev` —
  detail предыдущей пары этого уровня; при `k = 0` update не применяется (нулевой
  вклад). Результат сохраняется в `even_state[l]`.

Токены обрабатываются слева направо; внутри токена уровни идут от 0 к `L-1`
(на позиции `p` активны уровни `l` с `2^l | p`). При нулевых `P/U` преобразование
— тождество. Up-проекции инициализируются нулём (`Linear::zero_weight()`), поэтому
на старте модель с включённым механизмом при прочих равных совпадает с baseline.
Все параметры (`wavelet{l}_predict_down.weight`, `wavelet{l}_predict_up.weight`,
`wavelet{l}_update_down.weight`, `wavelet{l}_update_up.weight`) входят в
`parameters()/collect()/trainable_parameters()`, замораживаются в `enable_lora()`.

### Причинность

На позиции `p` уровня `l` используются только:
- `even` с позиции `p - stride` (для нечётной пары, `p - stride < p`), который сам
  зависит только от токенов `<= p - stride`;
- `odd_prev` с предыдущей нечётной позиции `p - stride` (для чётной пары),
  который зависит только от токенов `<= p - stride`.

Индукцией по `l` и позиции `p`: выход на позиции `p` зависит только от входов на
позициях `<= p`; будущие токены не используются. Изменение последнего токена не
меняет более ранние логиты (проверено тестом).

### Обратимость

Для каждого уровня по выходам `y_even = e_k`, `y_odd = d_k`:
`x_odd = y_odd + P(e_k)`, `x_even = e_k - U(d_{k-1})` (при `k = 0` без update).
Уровни снимаются в обратном порядке `L-1 .. 0`; реализованы `wavelet_transform`
и `wavelet_inverse`. Тест на последовательности нечётной длины и на seq64 с
needle подтверждает восстановление с ошибкой `< 1e-4`.

### KvCache

При `wavelet_rank > 0` в `KvCache` добавлены `wavelet_even_state_` и
`wavelet_odd_state_` формы `(batch, levels, d_model)`; при выключенном механизме
они не создаются (`wavelet_levels_ = 0`). Поддержаны `reset()` (обнуление состояний),
`kv_bytes()` (прирост ровно `2 * batch * levels * d_model * 4` байт; для batch=1,
L=3, d=128 — 3072 байта), чтение/запись состояний для пошагового forward и
chunked prefill. Полный forward, пошаговый `KvCache` и chunked prefill дают
одинаковые логиты (допуск `< 1e-3`). При `cache != nullptr` действует та же
проверка, что у остальных stateful-механизмов: построение ленты с кэшем запрещено.

### Конфиг, чекпоинты, отклонения

- `ModelConfig`: поля `wavelet_rank = 0`, `wavelet_levels = 0`, `wavelet_layer = -1`,
  `uses_wavelet_lifting()`; валидация (rank в `(0, d_model]`, levels 1..16, layer в
  диапазоне слоёв, поля согласованы, только dense без MLA/MoE/Qwen3.5);
  `to_string()` добавляет `wavelet=8x3@1`; `operator==` сравнивает все три поля;
  override-ключи `wavelet_rank`, `wavelet_levels`, `wavelet_layer` добавлены в
  `apply_config_override` (через `ModelConfig::by_name`).
- Checkpoint: `kVersion 22 -> 23`, запись/чтение трёх `int64_t`; старые
  чекпоинты читаются с выключенным механизмом. В
  `Train.ReadsOlderCheckpointFormat` добавлено `v23_fields = 24`.
- Отклонения/упрощения:
  - один слой (`wavelet_layer=1`), один общий ранг 8 для `P` и `U`, 3 уровня
    (масштабы 2/4/8 токенов; на seq64 дальше 8 не идём);
  - `P`, `U` — low-rank линейные преобразования без нелинейности/MLP и без bias;
  - update использует detail предыдущей пары (causal-вариант), а не будущий
    нечётный токен той же пары — это осознанное отличие от некаузального
    стандартного lifting;
  - механизм применяется после блока transformer-слоя и заменяет `hidden`
    результатом обратимого lifting (residual-поток получает multi-scale признаки);
  - токен-за-токеном цикл в `wavelet_transform` проще и точно совпадает с
    потоковым `KvCache`, но добавляет overhead на коротких последовательностях.

## Синтетика и тесты

- `Model.WaveletLiftingWorks`:
  - выключенный режим (`wavelet_* = 0/-1`) и включённый с нулевыми весами
    совпадают с baseline бит-в-бит;
  - `parameter_count()` пресета = `1 536 132` (и совпадает с `Model::parameter_count()`);
  - имена всех `P/U`-параметров присутствуют; валидация битых конфигов падает;
  - forward конечен;
  - причинность: при изменении последнего токена максимальное отличие логитов на
    прошлых позициях `< 1e-4`;
  - обратимость `wavelet_transform`/`wavelet_inverse` на нечётной длине: ошибка
    `< 1e-4`;
  - пошаговый `KvCache`, chunked prefill (4 + 6) и reset/prefill совпадают с полным
    forward (`< 1e-3`);
  - `kv_bytes` = baseline + `2 * 1 * 3 * 128 * 4 = 3072` байт;
  - backward: все градиенты конечны, у `predict`- и `update`-параметров есть
    ненулевые градиенты.
- `Model.WaveletLiftingPreservesNeedleSeq64`: seq 64, seq64 hidden с needle в
  позиции 37 после `wavelet_transform` + `wavelet_inverse` восстанавливается
  (ошибка `< 1e-4`, needle сохранён); full forward конечен; пошаговый `KvCache`
  на seq64 совпадает с полным forward (`< 1e-3`). Это минимальная проверка, что
  механизм не ломает информацию на длинной последовательности; полноценный
  seq 256/512/1024 LM-бенчмарк не запускался (отдельный этап).
- `Train.WaveletLiftingTrainsAndCheckpoints`: overfit батча с включённым
  механизмом (loss падает >10%), save/load v23, совпадение конфига, `to_string`
  и логитов.
- Все старые тесты зелёные:
  - Clean Debug (`out\build\msvc`): `Model` 46/46, `Train` 45/45.
  - Clean Release AVX2 (`out\build\msvc-release-avx2`): `Model` 46/46,
    `Train` 45/45.
  - Smoke (2 шага, batch 4, seq 64, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
    `out\build\smoke_struct\wavelet.llmw`): exit 0, `params=1536132`,
    в `metrics.json` `preset` и `model` содержат `wavelet=8x3@1`.

## Скрининг (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 59_wavelet_lifting -Preset
'tessera_4l_wide_hd64:ffn_hidden=649,wavelet_rank=8,wavelet_levels=3,wavelet_layer=1'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235)
-GradClip 5.0 -Lr 0.0007`. Оба сида `exit=0`, `metrics=True`, `params=1536132`.
Время: seed 1234 — 935.4 c (первый прогон шёл параллельно с фоновым Debug-тестом
`Train`, поэтому время завышено), seed 1235 — 537.6 c (в пределах обычного
разброса baseline ~550 c/сид).

| seed | val loss (wavelet) | `28_4l` (baseline) | Δ к baseline | ppl | acc | top5 | BPB | ctx gain | grad_norm | grad_norm_max | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41339 | 3.39530 | +0.01809 | 30.368 | 30.44% | 50.51% | 2.0838 | 0.1716 | 1.720 | 3.070 | 0.003944 | 934.4 |
| 1235 | 3.38584 | 3.38752 | −0.00168 | 29.543 | 30.36% | 50.83% | 2.0670 | 0.2000 | 1.726 | 3.085 | 0.003975 | 537.1 |
| **mean ± std** | **3.39962 ± 0.01948** | **3.39141 ± 0.00550** | **+0.00820** | 29.955 | 30.40% | 50.67% | 2.0754 | 0.1858 | 1.723 | 3.077 | 0.003960 | 735.7* |

\* среднее время искажено seed 1234 из-за параллельного Debug-теста; по «чистому»
seed 1235 время 537.1 c (baseline mean 549.7 c).

Контроль норм/градиентов: clip 0% на обоих сидах (`grad_clip_events=0`),
`grad_norm` стабилен (1.720/1.726, max 3.070/3.085), `update_ratio` ~0.00396
(несколько выше baseline ~0.00229), потерь/NaN нет. BPB 2.0754 против 2.0704 у
baseline, context gain 0.1858 против 0.1976, acc/top5 практически на уровне
(30.40%/50.67% против 30.31%/50.59%).

## Вывод

На seq64-пилоте **средний val loss хуже baseline на +0.0082** (3.39962 против
3.39141): один сид хуже заметно (1234: +0.0181), второй практически на уровне
(1235: −0.0017). Разброс выше baseline (std 0.0195 против 0.0055), BPB и context
gain немного хуже; признаков нестабильности или поломки информации нет
(причинность, обратимость, needle seq64 и `KvCache` проверены). Механизм
обучается и не ломает старые режимы/чекпоинты.

Рекомендация: на seq64 **нет оснований запускать 5 сидов/fullval** — результат
в пределах шума/скорее отрицательный, как у lossy-сегментации (39). Ценность
идеи может проявляться только на длинном контексте, где multi-scale lifting
(масштабы 2/4/8, при желании больше уровней) даёт выигрыш; если главный агент
решит проверять её дальше, это должен быть отдельный синтетический
copy/needle/associative-recall бенчмарк на seq 256/512/1024 и/или длинный
seq-LM с числом уровней ≥ 4, а не 5-сидовый прогон seq64. Изменения оставлены в
рабочем дереве ветки `mech/59-wavelet-lifting` (`src/nn/config.h/.cpp`,
`src/nn/model.h/.cpp`, `src/nn/kv_cache.h/.cpp`,
`src/serialize/checkpoint.cpp`, `tests/test_model.cpp`, `tests/test_train.cpp`).

## Артефакты

- `results/tessera_progress/59_wavelet_lifting/experiment.json`
- `results/tessera_progress/59_wavelet_lifting/seed_1234/train.log`,
  `seed_1234/59_wavelet_lifting_s1234.llmw.metrics.json`
- `results/tessera_progress/59_wavelet_lifting/seed_1235/train.log`,
  `seed_1235/59_wavelet_lifting_s1235.llmw.metrics.json`
- `results/tessera_progress/stage_59_wavelet_lifting.log`
- `out/build/smoke_struct/wavelet.llmw.metrics.json`
