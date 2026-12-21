# 50_multiscale_ema — per-channel multi-timescale EMA residual

## Гипотеза

Многомасштабная память residual-потока без квадратичного attention и без
SSM-ядра: на выбранном слое для каждой группы часов `g` и канала `c` ведётся
состояние

`s_{g,t} = α_{g,c} · s_{g,t-1} + (1 − α_{g,c}) · h_t`, `α_{g,c} = sigmoid(θ_{g,c})`,

где группы инициализируются с разными константами времени (быстрые и медленные
часы). Чтение добавляет к residual low-rank проекцию состояния:
`h_t + W · concat_g(s_{g,t})`, `W = W_up(W_down(·))`. При `ema_groups = 0`,
`ema_rank = 0`, `ema_layer = -1` механизм полностью выключен и baseline не
меняется. На длинном контексте такая рекуррентная память могла бы заменить часть
полного внимания; на seq 64 эффект ожидаемо мал.

## Prior-art

- EMA/экспоненциальное сглаживание и momentum-память в рекуррентных сетях.
- State-space модели: S4, Mamba/Mamba-2 (линейные рекуррентные ядра с
  обучаемыми константами времени).
- Gated linear attention (GLA), RetNet, RWKV, xLSTM — линейные/рекуррентные
  альтернативы полному вниманию с забыванием.
- Multi-timescale EMA/leaky integrators как простейший частный случай
  диагональных SSM.

Новизна не заявляется: проверяется простая multi-timescale EMA-добавка с
low-rank чтением в tiny-протоколе при паритете параметров.

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:ffn_hidden=650,ema_groups=4,ema_rank=16,ema_layer=1`.
- Параметров: **1 536 132** — ровно как у `28_budget_4l_wide_hd64`.
  - `ffn_hidden 657 -> 650`: освобождает `7 × 4 слоя × 3 матрицы × 128 =
    10 752` параметра.
  - Механизм: `θ` (4×128 = 512) + `W_down` (512×16 = 8 192) +
    `W_up` (16×128 = 2 048) = **10 752**.
- `ema_groups = 4`: группы инициализируются логитами `-2, 1/3, 8/3, 5`
  (`α ≈ 0.119, 0.583, 0.935, 0.993`; `τ = 1/(1−α) ≈ 1.1, 2.4, 15.4, 149.0`
  токенов). `θ` per-group/per-channel, поэтому в обучении каналы могут
  расходиться внутри группы.
- `ema_rank = 16`: low-rank `W` над конкатенацией `G·d_model = 512` каналов;
  read-gate отсутствует (0 параметров), вклад на старте мал за счёт
  `residual_init_std`.
- `ema_layer = 1`: EMA применяется к residual-потоку после блока 1.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235; 3.39530 / 3.38752).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды: скрининг `1234, 1235`; длинный LM-прогон seq 256/512/1024 не
  запускался (отдельный этап).

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`:
  - поля `ema_groups` (0 — выключено), `ema_rank`, `ema_layer` (−1);
    хелпер `uses_multiscale_ema()`;
  - валидация: `ema_groups/ema_rank >= 0`; при `ema_groups == 0` требуется
    `ema_rank == 0 && ema_layer == -1`; иначе `ema_groups >= 2`,
    `ema_groups <= d_model`, `ema_rank ∈ (0, d_model]`, `ema_layer` в
    `[0, n_layers)`, только dense без MLA/MoE/Qwen3.5;
  - `parameter_count()`: `ema_groups·d_model + d_model·ema_groups·ema_rank +
    ema_rank·d_model`;
  - `to_string()`: `ema=4x16@1`; `operator==` сравнивает все три поля;
  - overrides `ema_groups`, `ema_rank`, `ema_layer` в `ModelConfig::by_name`.
- `src/nn/model.h`, `src/nn/model.cpp`:
  - в конструкторе создаются `ema_down_` (G·d → r), `ema_out_` (r → d) и
    `ema_theta_` формы `(G, d_model)` — лист autograd с групповой
    инициализацией логитов от −2 до 5;
  - `ema_forward(hidden, cache)` считает `α = sigmoid(θ)` и по шагам
    `t = 0..seq-1` обновляет `state (batch, G, d)` через `slice`/`expand`/
    `mul`/`add`, собирает состояния `cat` по оси seq, проецирует
    `reshape → ema_down_ → ema_out_` и возвращает `hidden + read`;
    градиент идёт в `θ`, `W` и `h`;
  - при `cache != nullptr` начальное состояние читается из `KvCache`, в конце
    записывается финальное; обучение без кэша дифференцируемо по всей
    последовательности;
  - механизм подключён в `Model::forward` после блока `ema_layer`;
  - параметры `ema_down.weight`, `ema_out.weight`, `ema_theta` собираются в
    `parameters()`, попадают в `trainable_parameters()`/оптимизатор,
    замораживаются в `enable_lora`/`freeze()`.
- `src/nn/kv_cache.h`, `src/nn/kv_cache.cpp`:
  - `ema_state_` формы `(batch, ema_groups, d_model)` выделяется только при
    `ema_groups > 0`; `ema_state()/set_ema_state()`;
  - `reset()` обнуляет состояние; `kv_bytes()` добавляет
    `batch · ema_groups · d_model · sizeof(float)` (для batch=1, G=4,
    d=128 — 2 048 байт).
- `src/serialize/checkpoint.cpp`: `kVersion 22 -> 23`, запись/чтение
  `ema_groups`, `ema_rank`, `ema_layer`; старые чекпоинты читаются с
  `ema_groups=0, ema_rank=0, ema_layer=-1` (механизм выключен).
- Логирование: `ema=4x16@1` в строке `model` metrics/чекпоинта; формат
  `metrics.json` не менялся.

### Отклонения/упрощения

- Read-gate не добавлялся: чтобы уложить механизм ровно в освобождённые
  `10 752` параметра, `W` масштабируется только инициализацией
  `residual_init_std`; вклад на старте мал, но не равен нулю.
- `W` — low-rank (`G·d -> 16 -> d`), а не полная матрица `(G·d)×d`: полная
  матрица вышла бы за бюджет паритета.
- Механизм включён на одном слое (`ema_layer=1`), а не на нескольких: это
  выбранный компромисс бюджета/простоты; расширение на несколько слоёв не
  проверялось.
- `θ` per-group/per-channel (`G×d`), но начальные значения внутри группы
  одинаковы (групповой logit); поканнальное расхождение появляется в
  обучении.
- Состояние не нормируется и не ортогонализуется; при выключенном механизме
  новых параметров и состояния нет.

## Синтетика многомасштабности

Тест `Model.MultiscaleEmaSyntheticRecurrence`:

- по параметру `ema_theta` проверено, что `α = sigmoid(θ) ∈ (0,1)`, средние по
  группам строго возрастают (`α` от ~0.12 до ~0.99, размах > 0.5);
- ступенька: на первом шаге быстрая группа забирает больше входа
  (`1−α_fast > 5·(1−α_slow)`);
- импульс в `t=0` и нули далее: через 12 шагов медленная группа сохраняет
  состояние более чем в 10 раз сильнее быстрой;
- реальная реализация с `KvCache` на повторяющемся токене без позиционного
  кодирования (постоянный `h_t`): по трём состояниям восстановлено `h` и
  проверено `s_2 = α s_1 + (1−α)h`, `s_3 = α s_2 + (1−α)h`; после `reset()`
  состояние ровно нулевое.

## Тесты

- `Model.MultiscaleEmaWorks`:
  - `parameter_count()` пресета с EMA = **1 536 132**, имена параметров
    `ema_theta`, `ema_down.weight`, `ema_out.weight` присутствуют;
  - выключенный режим: поля по умолчанию `0/0/-1`, `parameter_count() =
    1 536 132`, `to_string()` без `ema=`, детерминированный forward;
  - валидация отклоняет `ema_layer` вне диапазона, `ema_groups=1`,
    `ema_rank=0` при включённых группах, `ema_rank/ema_layer` без групп;
  - forward конечен, причинность сохранена (изменение последнего токена не
    двигает ранние логиты); обнуление `ema_out.weight` меняет логиты
    (`diff > 1e-6`), то есть чтение `W s_t` реально влияет на выход;
  - `kv_bytes()` с EMA = `kv_bytes()` без EMA + `batch·G·d·4` (2 048 байт),
    пошаговый `KvCache` совпадает с full forward, reset и chunked prefill
    (две части) совпадают;
  - backward: все градиенты конечны, градиенты `ema_theta`,
    `ema_down.weight`, `ema_out.weight` ненулевые.
- `Train.MultiscaleEmaTrainsAndCheckpoints`: overfit батча (40 шагов, lr
  3e-3) с включённым механизмом, save/load чекпоинта v23, совпадение
  конфига/`to_string`/логитов после roundtrip.
- `Train.ReadsOlderCheckpointFormat`: добавлены `v23_fields = 24`
  (`ema_groups/rank/layer`), старый чекпоинт v1 читается с выключенным EMA.
- Clean Debug: сборка `llm_tests` успешна; `Model` **46/46**, `Train`
  **45/45**.
- Clean Release AVX2: сборка успешна; `Model` **46/46**, `Train` **45/45**,
  `Nn` **33/33**.
- Smoke (2 шага, batch 4, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`): `model`
  содержит `ffn=650 ... ema=4x16@1 ... params=1536132`,
  `params.total=1536132`, чекпоинт и `metrics.json` созданы
  (`out/build/smoke_struct/ema.llmw`).

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 50_multiscale_ema -Preset
'tessera_4l_wide_hd64:ffn_hidden=650,ema_groups=4,ema_rank=16,ema_layer=1'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds 1234,1235
-GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1536132`.

| seed | val loss (EMA) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41030 | 3.39530 | +0.01500 | 30.27 | 30.10% | 50.37% | 2.0819 | 0.1796 | 1.723 | 0.002258 | 765.8 |
| 1235 | 3.38312 | 3.38752 | −0.00440 | 29.46 | 30.77% | 51.07% | 2.0653 | 0.2096 | 1.711 | 0.002288 | 502.9 |
| **mean ± std** | **3.39671 ± 0.01922** | 3.39141 ± 0.00550 | **+0.00530** | 29.87 | 30.43% | 50.72% | 2.0736 | 0.1946 | 1.717 | 0.002273 | 633.7 |

Дополнительно: MRR 0.4053 против 0.4033 у базы (среднее двух сидов); clip 0% на
обоих сидах, `grad_norm_max` 3.186/3.185 против 3.196/3.212 у базы; среднее
время 633.7 с/сид (у базы 638.0 с; сид 1234 шёл 765.8 с при параллельной
сборке/тестах, сид 1235 — 502.9 с, поэтому время отражает шум загрузки
машины/параллельных задач, а не чистую стоимость механизма).

Контроль норм/градиентов:

- `update_ratio` ~0.002273 против 0.002276 у базы; `grad_norm` ~1.717 против
  1.706; обрезки градиента нет (`clip=0`);
- residual RMS по слоям (validation): 1234 — `[1.453, 1.827, 2.177, 4.068]`
  против `[1.538, 1.801, 2.101, 3.958]` у базы; 1235 — `[1.532, 1.869, 2.187,
  4.091]` против `[1.477, 1.828, 2.134, 4.010]`; эксцесс в пределах ±0.11;
- группа параметров `other` (10 756 = 10 752 EMA + 4 `layer_output_scale`)
  обучается: `grad_norm` ~0.094–0.098, `weight_norm` ~62.8, NaN/взрывов нет;
- acc/top5/MRR немного выше базы (30.43% против 30.08%, 50.72% против 50.66%,
  0.4053 против 0.4033), но BPB 2.0736 против 2.0704 и context gain 0.1946
  против 0.1976 не улучшились.

## Вывод

**Ничья/чуть хуже** `28_4l` на коротком протоколе 2000/seq64: средний val loss
хуже на **+0.0053 ната** (сид 1235 лучше на −0.0044, сид 1234 хуже на +0.0150),
разброс вырос с 0.0055 до 0.0192; BPB и context gain не улучшились, acc/MRR
чуть выше. Механизм работает как задумано: параметров ровно **1 536 132**,
причинность и `KvCache` корректны, все градиенты (θ/W) ненулевые и конечные,
чекпоинт v23 читается.

Оснований для добора до 5 сидов и fullval на коротком протоколе нет: средний
эффект в пределах шума/в худшую сторону, устойчивого улучшения нет ни на одном
из двух сидов (1 лучше / 1 хуже). Гипотеза ориентирована на длинный контекст
(seq 256/512/1024), но эти прогоны по условию не запускались; на seq 64
многомасштабная EMA-добавка с low-rank чтением выигрыша не даёт и выглядит как
перераспределение 10 752 параметров из FFN без выигрыша по NLL. Рекомендация:
negative result сохранить в ветке `mech/50-multiscale-ema`; длинный контекст
проверять отдельным этапом/решением главного агента, но до появления сигнала
на длинном контексте в 5 сидов не продвигать.

## Артефакты

- Отчёт: `results/tessera_progress/50_multiscale_ema/experiment.md`
- Конфиг скрининга: `results/tessera_progress/50_multiscale_ema/experiment.json`
- Логи обучения: `results/tessera_progress/50_multiscale_ema/seed_1234/train.log`,
  `.../seed_1235/train.log`
- Метрики: `.../seed_1234/50_multiscale_ema_s1234.llmw.metrics.json`,
  `.../seed_1235/50_multiscale_ema_s1235.llmw.metrics.json`
- Чекпоинты: `.../seed_1234/50_multiscale_ema_s1234.llmw`,
  `.../seed_1235/50_multiscale_ema_s1235.llmw`
- Лог стадии: `results/tessera_progress/stage_50_multiscale_ema.log`
- Сборочные/тестовые логи: `out/build/ema_dbg_clean_build.log`,
  `out/build/ema_rel_clean_build.log`, `out/build/test_model_ema_dbg.log`,
  `out/build/test_train_ema_dbg.log`, `out/build/test_model_ema_rel.log`,
  `out/build/test_train_ema_rel.log`
- Smoke: `out/build/smoke_struct/ema.llmw` (+ `.metrics.json`),
  лог `out/build/ema_smoke.log`
