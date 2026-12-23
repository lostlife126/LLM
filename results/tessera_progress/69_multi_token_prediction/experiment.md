# 69_multi_token_prediction — multi-token prediction aux-loss (Gloeckle et al. 2024)

## Гипотеза

Дополнительный training-time сигнал без изменения архитектуры, инференса и
чекпоинта: на каждом шаге модель учится предсказывать не только `x_{t+1}` из
`h_t`, но и `x_{t+2}`, `x_{t+3}` из того же `h_t` через переиспользуемую
tied-голову. «Каждый шаг несёт в 2–3 раза больше пар (context → target) из тех
же данных». Новых параметров нет, модель/инференс/чекпоинт остаются как у
`tessera_4l_wide_hd64` (**1 536 132** параметра, `kVersion=22`). При
выключенном механизме шаг бит-в-бит совпадает с baseline.

Prior-art: Gloeckle et al., 2024, «Better & Faster Large Language Models via
Multi-token Prediction» (Meta). Новизна здесь не заявляется: это лёгкий
aux-loss на скрытых состояниях финального слоя в нашем tiny-протоколе
(2000 шагов, seq 64), с tied-головой вместо отдельных readout-голов.

## Конфигурация

- Preset: `tessera_4l_wide_hd64` — **1 536 132** параметра, чекпоинт v22.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`), как в базе.
- MTP env (все в том же PowerShell до вызова `run_stage.ps1`):
  - `LLM_MTP=1` — включить aux-loss (по умолчанию выключен);
  - `LLM_MTP_LAMBDA2=0.3` — вес горизонта `x_{t+2}`;
  - `LLM_MTP_LAMBDA3=0.1` — вес горизонта `x_{t+3}`;
  - `LLM_MTP_DECAY=1` — линейное убывание веса к 0 к концу расписания.
- Выбор весов: `λ₂=0.3, λ₃=0.1` (обратно пропорционально горизонту, в
  рекомендованном диапазоне 0.1–0.3; суммарный aux-вклад ~0.4 ната при
  стартовом CE ~6.9, не доминирует над основным next-token CE).
- Decay: `λ_k(step) = λ_k · max(0, 1 − step/(steps−1))`. На шаге 0 веса
  полные, на последнем шаге 2000 — нулевые; активных шагов 1999 из 2000.
- Родитель/база: `28_budget_4l_wide_hd64` (1234=3.39530, 1235=3.38752,
  mean 3.39141 ± 0.00550 на тех же сидах).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды скрининга: `1234, 1235`.

## Реализация

- `src/nn/model.h`, `src/nn/model.cpp`:
  - добавлена `struct MtpLossStats { ce_h2, ce_h3, valid_h2, valid_h3 }` и
    дополнительные параметры `Model::loss(ids, batch, seq, stats, mtp_stats,
    mtp_lambda2, mtp_lambda3)` (по умолчанию `mtp_stats=nullptr`, веса 0);
  - логиты для `t+2`/`t+3` берутся из тех же логитов модели `forward()`
    (tied-голова), сдвинутых по времени: `logits[:, 0:seq-k, :]` против
    целей `ids[:, k:seq]`; новых параметров нет;
  - маскирование: для `k=2` валидны `seq-2` позиций (`t=0..seq-3`, цель
    `ids[t+2]`), для `k=3` — `seq-3` позиций (`t=0..seq-4`, цель
    `ids[t+3]`); последние позиции окна не участвуют;
  - нормировка: `CE` — среднее по валидным позициям батча
    (`batch*(seq-2)` и `batch*(seq-3)`), итог:
    `L = CE_{t+1} + λ₂·CE(h_t→x_{t+2}) + λ₃·CE(h_t→x_{t+3})`;
  - при `mtp_stats == nullptr` (валидация, инференс, baseline) блок не
    выполняется, логиты и `stats->cross_entropy` не меняются; autograd-градиенты
    aux-веток текут в те же `h_t` и tied-веса;
  - `stats->cross_entropy` и `validation_final` — только основной next-token CE.
- `src/train/trainer.h`, `src/train/trainer.cpp`:
  - `TrainConfig`: `mtp_enabled`, `mtp_lambda2`, `mtp_lambda3`, `mtp_decay`;
  - `TrainReport`: история `mtp_lambda2/3`, `mtp_aux_ce2/3`, счётчики
    активных шагов/валидных целей и средние `mtp_aux_ce2_mean`,
    `mtp_aux_ce3_mean`, `mtp_aux_weighted_mean`, `*_last`;
  - в цикле обучения считается per-step decay, вызывается
    `model->loss(..., mtp_stats, λ₂_step, λ₃_step)`, aux-статистика
    накапливается отдельно; в `train.log` на строках лога печатается
    `mtp l2 ... l3 ... aux2 ... aux3 ...`;
  - `validation/evaluate` вызывают `model->loss` без `mtp_stats` — протокольная
    метрика чистая;
  - **resume с включённым MTP явно отклоняется**:
    `LLM_CHECK_MSG(!config.mtp_enabled, "MTP: возобновление снимка с включённым
    multi-token prediction не поддерживается (LLM_MTP=1)")`;
  - валидация отрицательных/не-конечных λ.
- `apps/train.cpp`:
  - env `LLM_MTP`, `LLM_MTP_LAMBDA2`, `LLM_MTP_LAMBDA3`, `LLM_MTP_DECAY`;
  - в `metrics.json` добавлен блок `"mtp": { enabled, lambda2, lambda3,
    decay, steps, steps_h2, steps_h3, valid_targets_h2_total,
    valid_targets_h3_total, aux_ce2_mean, aux_ce3_mean, aux_ce2_last,
    aux_ce3_last, aux_weighted_mean }`.
- Чекпоинт/конфиг модели не менялись (tied-голова, `kVersion=22`).
- Отклонений от `emp.c` нет (это новая training-time логика вне модели);
  осознанные решения: (1) tied-голова вместо отдельных readout-голов — 0 новых
  параметров и v22 без изменений; (2) линейный decay по всему расписанию до 0
  на последнем шаге; (3) resume с MTP не поддерживается и отклоняется.

## Тесты

- `Model.MultiTokenPredictionLossWorks` (`tests/test_model.cpp`):
  - `preset.parameter_count() == 1 536 132`; модель с изменённым vocab имеет
    `model.parameter_count() == config.parameter_count()`;
  - MTP off / `λ₂=λ₃=0` — loss бит-в-бит равен baseline (`base_zero == base`),
    aux-статистика нулевая;
  - при `batch=2, seq=4` маска даёт `valid_h2 == batch*(4−2) == 4`,
    `valid_h3 == batch*(4−3) == 2`; общий loss конечен и больше base,
    `ce_h2/ce_h3 > 0`;
  - backward: градиенты всех обучаемых параметров конечны, у
    `token_embedding` ненулевой; при больших λ=100 loss и градиенты конечны
    (без NaN/Inf);
  - логиты `forward()` до/после MTP совпадают бит-в-бит.
- `Train.MultiTokenPredictionTrainsAndCheckpoints` (`tests/test_train.cpp`):
  - 60 шагов на повторяющейся последовательности (`seq=8, batch=4`,
    `mtp_decay=false`): потери и aux CE конечны, `mtp_steps=60`,
    `valid_targets_h2_total=60·4·6`, `valid_targets_h3_total=60·4·5`;
    aux CE(k=2) и CE(k=3) убывают от первого к последнему шагу;
  - детерминизм: повторный прогон с тем же seed даёт те же final train loss и
    aux CE (в пределах 1e-6);
  - save/load чекпоинта: конфиг совпадает, `load_checkpoint` возвращает шаг
    60, логиты после roundtrip совпадают бит-в-бит (v22, tied-голова);
  - resume с `mtp_enabled=true` на существующем снимке выбрасывает исключение.
- Итоги:
  - **Debug**: `Model` 45/45, `Train` 45/45 (включая новые тесты).
  - **Clean Debug**: `clean` + сборка `llm_tests` успешно; после правки
    ожидания в тесте (vocab=32 уменьшает параметры модели, проверка эталона
    перенесена на preset) выполнен инкрементальный rebuild и `Model` 45/45;
    затем ещё раз clean Debug rebuild + `Model` 45/45. Полный `Train` 45/45
    снят на том же final-наборе исходников после этой правки.
  - **Clean Release AVX2**: `clean` + полная сборка (122 цели) успешно.
  - **Smoke** (2 шага, `batch=4`, `LLM_MTP=1`, `λ₂=0.3`, `λ₃=0.1`,
    `decay=1`, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`):
    `out\build\msvc-release-avx2\train.exe data\tinyshakespeare.txt
    data\shakespeare-1024.bpe "tessera_4l_wide_hd64" 2 4 0 1234
    out\build\smoke_struct\mtp.llmw` — `exit=0`, лог модели
    `params=1536132`, чекпоинт и `metrics.json` созданы. В `metrics.json`
    блок `mtp`: `enabled=true, lambda2=0.3, lambda3=0.1, decay=true,
    steps=1, valid_targets_h2_total=248, valid_targets_h3_total=244,
    aux_ce2_mean=6.97027, aux_ce3_mean=6.96098, aux_weighted_mean=2.78718`;
    на последнем (2-м) шаге decay даёт λ=0, поэтому в логе последней строки
    `mtp l2 0.0000 l3 0.0000` (aux посчитан на шаге 1).
- Clean Debug / Release логи сборки: `out\debug_build.log`,
  `out\release_build.log`; smoke: `out\build\smoke_struct\mtp.log`.
- `Train.log` скрининга: `results/tessera_progress/69_multi_token_prediction/seed_*/train.log`.

## Результаты скрининга (2 сида, 1234–1235)

Команда (env выставлены в том же PowerShell до вызова):
`LLM_MTP=1; LLM_MTP_LAMBDA2=0.3; LLM_MTP_LAMBDA3=0.1; LLM_MTP_DECAY=1;
run_stage.ps1 -Experiment 69_multi_token_prediction -Preset
tessera_4l_wide_hd64 -Base tessera_4l_wide_hd64 -Parent
28_budget_4l_wide_hd64 -Seeds 1234,1235 -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились `exit=0`, `metrics=True`, `params=1536132`.
Статус: `stage_69_run.log` → `STAGE_DONE`, `EXIT=0`.

| seed | val loss (MTP) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | clip | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.42965 | 3.39530 | +0.03435 | 30.87 | 30.07% | 50.26% | 2.0937 | 0.1635 | 1.648 | 0.002206 | 0 | 717.2 |
| 1235 | 3.42573 | 3.38752 | +0.03821 | 30.75 | 30.48% | 50.38% | 2.0913 | 0.1696 | 1.691 | 0.002229 | 0 | 435.7 |
| **mean ± std** | **3.42769 ± 0.00277** | 3.39141 ± 0.00550 | **+0.03628** | 30.81 | 30.28% | 50.32% | 2.0925 | 0.1666 | 1.669 | 0.002218 | 0 | 576.5 |

Дополнительно: MRR 0.4013/0.4035 (среднее 0.4024), ECE
0.0141/0.0211; `grad_norm_max` 3.981/4.032, clip 0% на обоих сидах;
`validation_loss` на 200/400 шагах: 4.8206/4.3529 (1234) и 4.8315/4.3747
(1235); итог 3.42965/3.42573. Среднее время 576.5 с/сид (1234 шёл 717.2 с
из-за параллельно работавших Debug-тестов; 1235 — 435.7 с; у базы на этих же
сидах 654.8/623.0 с, т.е. время в пределах шума машины, существенного
замедления кроме двух дополнительных softmax/CE не видно).

### Диагностика MTP в прогонах

Оба сида: `mtp.steps=1999` (шаг 2000 с λ=0 из-за линейного decay),
`valid_targets_h2_total=1 983 008` (16·62·1999),
`valid_targets_h3_total=1 951 024` (16·61·1999).

| seed | aux CE₂ mean | aux CE₃ mean | aux CE₂ last | aux CE₃ last | aux weighted mean |
|---|---:|---:|---:|---:|---:|
| 1234 | 6.00472 | 6.73005 | 6.64993 | 7.60308 | 1.20595 |
| 1235 | 6.01153 | 6.73189 | 6.70634 | 7.58815 | 1.20627 |

Aux-loss обучается и падает от стартовых ~6.9 (в `train.log`: на шаге 50
aux2 ~6.23/6.17, aux3 ~6.23/6.17; к шагу 400 — ~5.68/5.73 и ~6.29/6.33),
но к концу с decay веса aux-градиент затухает, и «last active» значения выше
средних (6.65/6.71 и 7.60/7.59). Итоговый `train loss` (включает aux с
затухающим весом) 3.1588/2.9779; `validation_final` — чистый next-token CE
3.42965/3.42573. Overfit не усилен: validation loss монотонно снижается,
best_step=2000 на обоих сидах; `clip=0`.

## Вывод

**Хуже `28_4l`**: средний val loss **3.42769 ± 0.00277** против
3.39141 ± 0.00550, **Δ = +0.03628 ната**; оба сида хуже
(+0.03435 и +0.03821). Ухудшились и BPB (2.0925 против 2.0739), и context gain
(0.1666 против 0.1951), и acc (30.28% против 30.31%), top5 (50.32% против
50.59%). Aux-loss корректно обучается, маски/нормировка/градиенты проверены,
но на tiny-протоколе 2000 шагов / seq 64 tied-голова с λ₂=0.3, λ₃=0.1 и
линейным decay даёт устойчивое ухудшение на обоих сидах. Оснований для добора
до 5 сидов/fullval нет; negative result сохранён. Код, тесты и отчёт оставлены
в ветке `mech/69-multi-token-prediction` (рабочее дерево, без commit);
модель/инференс/чекпоинт v22 не изменены.

## Отклонения/проблемы

- Tied-голова (0 новых параметров, `kVersion=22`) вместо отдельных лёгких
  readout-голов из идеи; компенсация `ffn_hidden` не потребовалась.
- Decay выбран линейным по всему расписанию до нуля на последнем шаге; поэтому
  последний шаг не имеет aux-вклада, а `aux_*_last` — последний активный шаг
  (1998).
- Resume снимка при `LLM_MTP=1` не поддерживается: явный `LLM_CHECK` в
  `trainer.cpp`. При выключенном MTP resume работает как прежде.
- Формат `metrics.json` расширен только новым блоком `"mtp"`; старые поля не
  менялись. `validation_final` остаётся чистым CE.
- Время сида 1234 (717.2 с) завышено конкуренцией с Debug-тестами; сид 1235
  (435.7 с) ближе к чистому замеру.
- Иных отклонений/проблем нет; `results/reference_5seeds/`,
  `28_budget_4l_wide_hd64`, `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md`
  не изменялись.
