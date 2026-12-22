# 56_sleep_replay — сон/консолидация (training-time replay)

## Гипотеза

Узкое место протокола `28_4l` — data-efficiency: 2000 шагов по 16×64 токенов
на TinyShakespeare. Без изменения архитектуры, числа параметров, инференса,
`KvCache` и формата чекпоинта можно попробовать «сон/консолидацию»: хранить
небольшой буфер прошлых обучающих батчей с приоритетом по surprise (`loss` в
момент прихода), каждые K шагов вместо свежего батча делать шаг на replay-батче,
выбранном пропорционально `priority^alpha`, с затуханием старых приоритетов
(`decay`). Число optimizer-шагов остаётся 2000, расписание lr/clip/wd и eval не
меняются.

Prior-art (новизна не заявляется): experience replay — Lin, 1992;
prioritized experience replay — Schaul et al., 2015; sleep replay /
consolidation — Wilson & McNaughton, 1994; McClelland et al., 1995. Здесь
проверяется лёгкий training-time прототип на tiny-протоколе.

## Конфигурация

- Preset: `tessera_4l_wide_hd64` (без overrides, `ModelConfig` и `kVersion=22`
  не менялись; параметров **1 536 132**).
- Override обучения: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Replay (env-переменные, наследуются `train.exe` через `run_stage.ps1`):
  - `LLM_SLEEP_REPLAY=1` — включён;
  - `LLM_REPLAY_BUFFER=64` — ёмкость кольцевого буфера (батчей; 64×16×64 =
    65 536 токенов ≈ 3% обучающего корпуса);
  - `LLM_REPLAY_EVERY=8` — каждый 8-й шаг (номер шага кратен 8, считая с 1)
    является replay-шагом вместо свежего батча (250 из 2000 шагов, 12.5%);
  - `LLM_REPLAY_ALPHA=0.5` — выборка пропорциональна `priority^0.5`;
  - `LLM_REPLAY_DECAY=0.99` — каждый шаг все приоритеты умножаются на 0.99
    (затухание/recency; за 64 шага ≈ 0.53).
- Приятный момент: `run_stage.ps1` очищает только `LLM_THREADS`,
  `LLM_GRAD_CLIP`, `LLM_LR`, `LLM_WEIGHT_DECAY`, `LLM_EVAL_BATCHES`,
  `LLM_WARMUP_STEPS`; replay-переменные не стираются и попали в `metrics.json`
  (см. ниже), конфиг также дописан в `experiment.json` после прогона.
- Родитель/база: `28_budget_4l_wide_hd64` (1234–1235: **3.39141 ± 0.00550**).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока. Сиды скрининга: 1234, 1235.

## Реализация

- `src/train/replay.h`, `src/train/replay.cpp`: `ReplayBuffer` — кольцевой
  буфер ограниченной ёмкости; запись хранит `id` токенов и приоритет;
  `add(ids, surprise)` кладёт батч с `loss` в момент прихода (surprise),
  `sample(rng)` тянет запись пропорционально `priority^alpha`, `update_priority`
  обновляет приоритет записи после replay-шага новым `loss`,
  `decay_all()` умножает приоритеты на `decay`, `mean_priority()/max_priority()`
  для статистики.
- `src/train/trainer.h`: в `TrainConfig` добавлены `sleep_replay`,
  `replay_buffer_size`, `replay_every`, `replay_alpha`, `replay_decay`
  (по умолчанию выключено); в `TrainReport` — статистика replay (шаги, размер
  буфера, уникальные записи/токены, доля replay, доля повторов, покрытие
  токенов, средний/максимальный приоритет).
- `src/train/trainer.cpp`: на replay-шаге `dataset.sample_batch` не вызывается —
  используется сохранённый `ids` из буфера; optimizer-шаг, lr-расписание,
  clip/wd, диагностика и eval идут тем же путём и в том же числе (ровно 2000
  шагов). При `sleep_replay=false` ветка не исполняется: порядок обращений к
  RNG и батчи бит-в-бит прежние; replay-параметры игнорируются.
- `apps/train.cpp`: чтение `LLM_SLEEP_REPLAY` (целое 0/1), `LLM_REPLAY_BUFFER`,
  `LLM_REPLAY_EVERY`, `LLM_REPLAY_ALPHA`, `LLM_REPLAY_DECAY`; в
  `metrics.json` добавлен блок `sleep_replay` (конфиг + статистика), в
  stdout — строка `sleep replay: ...`. Формат модели/чекпоинта не менялся.
- Resume: снимок resume не хранит буфер, поэтому при `sleep_replay=true` и
  существующем снимке обучение явно отказывает (`LLM_CHECK_MSG`), чтобы не
  получить молча другую траекторию. Resume без replay работает как раньше
  (`Train.ResumedRunMatchesUninterruptedOne` зелёный).

### Отклонения/упрощения

- Приоритет — `loss` (не `grad_norm`), как один из вариантов карточки.
- Обновление приоритета при повторном обращении к записи — новым `loss`
  (упрощённый prioritized replay без importance-sampling весов; цель — равный
  бюджет шагов, не новая функция потерь).
- Resume с включённым replay не поддерживается (явная ошибка); формат снимка
  не расширялся.
- `metrics.json` расширен отдельным блоком `sleep_replay`; старые поля не
  менялись.

## Тесты

- `Train.ReplayBufferPrioritizesSurprise` (синтетика): выборка чаще берёт
  запись с высоким surprise; `update_priority` делает запись доминирующей;
  `decay_all` умножает приоритеты; кольцевой буфер ограничен capacity и
  вытесняет самый старый слот; выборка возвращает именно сохранённые id.
- `Train.SleepReplayTrainsAndCheckpoints`: 60 шагов, K=4, buffer=8,
  alpha=0.7, decay=0.95; `replay_steps=15` (25%), loss конечен и снижается
  (< 0.9 от старта), статистика буфера/покрытия заполнена; два прогона с
  одним seed дают идентичные `train_loss`/`grad_norm`; выключенный replay не
  зависит от replay-параметров и совпадает с дефолтным прогоном, а включённый
  меняет траекторию; checkpoint roundtrip сохраняет `ModelConfig`, шаг и
  бит-в-бит логиты.
- `Train.SleepReplayRefusesResume`: resume с replay отклоняется, resume без
  replay продолжает с шага 5.
- Debug (`out\build\msvc`, clean build): `Model` 44/44, `Train` 47/47
  (`+3` новых теста), `0` падений. `Train.ReadsOlderCheckpointFormat` не
  затронут (формат v22 не менялся).
- Release AVX2 (`out\build\msvc-release-avx2`, clean build): `Model` 44/44,
  `Train` 47/47, `0` падений.
- Smoke: `train.exe data\tinyshakespeare.txt data\shakespeare-1024.bpe
  tessera_4l_wide_hd64 2 4 0 1234 out\build\smoke_struct\sleep_replay.llmw`
  с `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, `LLM_SLEEP_REPLAY=1`,
  `LLM_REPLAY_EVERY=2` (чтобы replay-шаг реально случился за 2 шага):
  `exit=0`, `params=1536132`, `sleep replay: steps 1 (50.0%), buffer 1/64,
  token_coverage 0.165, ...`, чекпоинт и `metrics.json` созданы.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 56_sleep_replay -Preset
'tessera_4l_wide_hd64' -Base 'tessera_4l_wide_hd64' -Parent
'28_budget_4l_wide_hd64' -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`
с env `LLM_SLEEP_REPLAY=1 LLM_REPLAY_BUFFER=64 LLM_REPLAY_EVERY=8
LLM_REPLAY_ALPHA=0.5 LLM_REPLAY_DECAY=0.99`. Оба сида завершились
`exit=0`, `metrics=True`, `params=1536132`.

| seed | val loss (replay) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41621 | 3.39530 | +0.02091 | 30.45 | 30.01% | 50.07% | 2.0855 | 0.1981 | 1.780 | 0.002267 | 733.1 |
| 1235 | 3.38368 | 3.38752 | −0.00384 | 29.48 | 30.49% | 51.10% | 2.0657 | 0.1923 | 1.819 | 0.002287 | 593.0 |
| **mean ± std** | **3.39995 ± 0.02300** | 3.39141 ± 0.00550 | **+0.00854** | 30.01 | 30.25% | 50.59% | 2.0756 | 0.1952 | 1.800 | 0.002277 | 663.0 |

Контроль:
- clip-события: 0 на обоих сидах (`grad_norm_max` 3.213/3.212 против
  3.196/3.212 у базы); средний `grad_norm` вырос с 1.714 до 1.800 (+5%),
  `update_ratio` практически не изменился (0.002277 против 0.002276).
- Время: 663 с/сид против 638 с у базы на тех же сидах — в пределах шума
  загрузки машины; replay-шаг не добавляет вычислений (тот же forward/backward
  на другом батче), только O(capacity) выборку/затухание.
- `train_final` у replay 2.787/2.989 против 3.079/2.897 у базы (не основной
  критерий, но видно, что разрыв train/val растёт: `overfit_gap` 0.629/0.395
  против 0.317/0.491 — свежих уникальных батчей меньше: 1750 против 2000).
- validation tail tokens loss 4.4275/4.4289 (среднее 4.4282) против
  4.4229/4.4192 (4.4210) у базы; top10 tokens 1.7299 против 1.7123 —
  редкие/частые токены на валидации не улучшились.

### Статистика replay (из `metrics.json` → `sleep_replay`)

| seed | steps | fraction | buffer max/cap | unique entries | repeat frac | unique tokens | token coverage | mean priority | max priority |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 250 | 12.5% | 64/64 | 238 | 0.048 | 806 | 0.7871 | 2.169 | 3.253 |
| 1235 | 250 | 12.5% | 64/64 | 233 | 0.068 | 807 | 0.7881 | 2.143 | 3.007 |

Replay-шаги реально происходили (250 = 2000/8); буфер заполнялся до 64; повторы
среди replay-выборок редки (5–7%); replay-батчи покрыли ~79% словаря токенов,
т.е. это не повторение одного и того же окна.

## Вывод

**Ничья/хуже** `28_4l`: средний val loss хуже на **+0.0085 ната**
(seed 1234 хуже на +0.0209, seed 1235 лучше на −0.0038), разброс между сидами
вырос с 0.0055 до 0.0230; BPB и context gain не улучшились, acc/top5 в
пределах шума. Replay-механизм работает корректно (250 шагов, буфер 64,
покрытие токенов 0.79, нулевые clip-события, чекпоинт v22 читается), но на
tiny-протоколе 2000/seq64 замена 12.5% свежих батчей повторами не даёт
data-efficiency выигрыша; скорее видно переобучение на повторах (выше train/val
gap на 1234, рост среднего grad_norm, tail-token loss на валидации не лучше).

Оснований для добора до 5 сидов/fullval нет: механизм не улучшил ни один из
показателей устойчиво, средний эффект в худшую сторону и сопоставим/больше
шума 2-сидового скрининга (1 сид лучше, 1 хуже). Код, тесты и negative result
оставлены в ветке `mech/56-sleep-replay`.

## Файлы

- Код: `src/train/replay.h`, `src/train/replay.cpp`, `src/train/trainer.h`,
  `src/train/trainer.cpp`, `apps/train.cpp`, `CMakeLists.txt`,
  `tests/test_train.cpp`.
- Результаты: `results/tessera_progress/56_sleep_replay/experiment.json`
  (с дописанным блоком `sleep_replay`), `seed_1234/`, `seed_1235/` (логи,
  metrics, history/validation/layers CSV, чекпоинты),
  `results/tessera_progress/stage_56_sleep_replay.log`.
- Логи сборки/тестов/смоука: `out/build/sleep_replay_train_dbg.log`,
  `out/build/sleep_replay_train_rel.log`, `out/build/sleep_replay_model_rel.log`,
  `out/build/sleep_replay_smoke.log`.
