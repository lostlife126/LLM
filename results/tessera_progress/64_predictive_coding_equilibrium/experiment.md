# 64_predictive_coding_equilibrium — иерархический predictive coding equilibrium

## Гипотеза

Кора как иерархия предсказаний и ошибок: вместо одного прямого residual-прохода
на выбранном слое поддерживать иерархию латентов `z_1, z_2` и error-нейроны
`e_0 = x - D_0 z_1`, `e_1 = z_1 - D_1 z_2`, а восприятие/обработку делать
итеративной релаксацией к минимуму свободной энергии с precision-весами
(обучаемыми inverse variance). `K` шагов рассылки ошибок вверх/вниз должны
улучшать реконструкцию/энергию по сравнению с одним прямым проходом; на
4-слойной seq64-модели ожидается скорее ничья/небольшой эффект (Tier C), но
проверяется честный минимальный прототип с error-нейронами и precision, а не
одношаговый delta-слой 48.

Prior-art (новизна не заявляется): predictive coding — Rao & Ballard, 1999;
free-energy principle — Friston, 2010; predictive coding networks —
Whittington & Bogacz, 2017; equilibrium/deep equilibrium models — Bai et al.,
2019. Здесь проверяется лишь лёгкий token-wise прототип в tiny-протоколе
проекта (TinyShakespeare, 2000 шагов, seq 64).

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=655,pc_rank=10,pc_layer=1,pc_steps=2`.
- Слой: `pc_layer=1` (второй из четырёх, локальный слой), два латента ранга
  `r=10`, `K=2` шага релаксации.
- Параметры механизма (2 929):
  - `pc_decode.weight` (`D0`: `d_model × r = 128 × 10`) — **1 280**;
    reciprocal-проекция: encode `z1 = x D0` и decode `pred0 = z1 D0^T`;
  - `pc_pred.weight` (`D1`: `r × r = 10 × 10`) — **100**;
    top-down `pred1 = z2 D1` и reciprocal encode `z2 = z1 D1^T`;
  - `pc_readout.weight` (`W_out`: `r × d_model = 10 × 128`) — **1 280**;
  - `pc_readout.bias` (`d_model`) — **128**;
  - `pc_precision0` (raw precision уровня 0, `d_model`) — **128**;
  - `pc_precision1` (raw precision уровня 1, `r`) — **10**;
  - `pc_step0`, `pc_step1`, `pc_read_gate` — **3**.
- Бюджет: `ffn_hidden` уменьшен `657 → 655`
  (−2 × 4 слоя × 3 × 128 = −3 072), механизм +2 929, итого
  **1 535 989** параметров (baseline `1 536 132`, разница −143; превышения
  бюджета нет). Проверено `ModelConfig::parameter_count()`,
  `Model::parameter_count()` и `metrics.json` (`params.total=1535989`).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`, `warmup_steps=101`, `diagnostics_every=200`,
  `eval_batches=8` — как у baseline).
- Родитель/база: `28_budget_4l_wide_hd64` (1234–1235:
  **3.39141 ± 0.00550**, 1234=3.39530, 1235=3.38752).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока. Сиды скрининга: **1234, 1235**.
- Механизм выключен по умолчанию: `pc_rank=0`, `pc_layer=-1`, `pc_steps=0`;
  параметров/состояния при этом нет, baseline бит-в-бит прежний
  (`parameter_count()=1 536 132`).

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`: поля `pc_rank`, `pc_layer`,
  `pc_steps`, метод `uses_predictive_coding()`; валидация (при `pc_rank=0`
  обязательны `pc_layer=-1`, `pc_steps=0`; при включённом — `0 < pc_rank <=
  d_model`, `0 <= pc_layer < n_layers`, `1 <= pc_steps <= 64`, только dense
  без MLA/MoE/Qwen3.5); учёт `2*d_model*pc_rank + pc_rank^2 + 2*d_model +
  pc_rank + 3` в `parameter_count()`; `to_string()` выводит
  `pc=10@1/k2`; `operator==` включает новые поля; overrides `pc_rank`,
  `pc_layer`, `pc_steps` в `ModelConfig::by_name`.
- `src/nn/model.h`, `src/nn/model.cpp`:
  - Иерархия из двух уровней латентов `z1, z2` (оба ранга `r`), строго
    token-wise: `x` формы `(B, S, d_model)` обрабатывается независимо по
    токенам, межтокенного состояния нет.
  - Инициализация латентов bottom-up reciprocal-проекциями:
    `z1 = x D0`, `z2 = z1 D1^T`; `D1` стартует как `0.9·I`, чтобы
    top-down ошибка `e1` была ненулевой уже на первом шаге и `eta1` получал
    градиент.
  - Precision: `pi0 = softplus(pc_precision0)` (per-channel, `d_model`),
    `pi1 = softplus(pc_precision1)` (per-channel, `r`); raw инициализирован
    `softplus^{-1}(1)=0.54132485`, т.е. `pi=1`.
  - Шаги: `eta0 = sigmoid(pc_step0)`, `eta1 = sigmoid(pc_step1)`, старт 0.25
    (`raw = log(1/3)`), отдельные обучаемые шаги для уровней.
  - `K = pc_steps` шагов градиентной релаксации свободной энергии
    `E = 0.5·mean(pi0·e0^2 + pi1·e1^2)`:
    - `pred0 = D0(z1)`, `e0 = x − pred0`, `pred1 = D1(z2)`, `e1 = z1 − pred1`;
    - `pe0 = pi0 ⊙ e0`, `pe1 = pi1 ⊙ e1`;
    - `z1 ← z1 − eta0·(pe1 − D0^T(pe0))`;
    - `z2 ← z2 + eta1·(D1^T(pe1))`.
    Схема — честный градиентный спуск по квадратичной энергии; при малых
    шагах энергия монотонно убывает, равновесие достигается при
    `e1=0` и минимуме ошибки реконструкции по подпространству `D0`.
  - Residual-выход: `h' = h + sigmoid(pc_read_gate)·W_out(z1)`; `W_out` —
    `Linear(r → d_model)` с bias; bias инициализирован нулём, `pc_read_gate`
    нулём (`sigmoid=0.5`). Все параметры попадают в
    `parameters()/collect()/trainable_parameters()/freeze()` и оптимизатор.
  - Диагностика: `PredictiveCodingDiagnostics` (опциональный аргумент
    `Model::forward`) считает `energy`, `recon_error`, `level_error` до/после
    `K` шагов без влияния на граф — используется синтетическими тестами.
- `KvCache`: механизм строго token-wise, `KvCache` и `kv_bytes()` не
  меняются, причинность сохраняется, `full forward == пошаговый KvCache`,
  `cache.reset()` согласован — проверено тестом.
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`, запись/чтение
  `pc_rank`, `pc_layer`, `pc_steps`; старые чекпоинты читаются с
  выключенным механизмом (значения по умолчанию). В
  `Train.ReadsOlderCheckpointFormat` добавлено `v23_fields = 24`.

### Отклонения/упрощения

- Два латентных уровня (не 2–3), ранг 10, `K=2`, один слой `pc_layer=1`:
  минимальный прототип под бюджет; другие ранги/слои/`K` не исследовались.
- Потенциал квадратичный/линейный (гауссов PC): энкодеры связаны с
  декодерами reciprocal-весами (`z1=xD0`, `z2=z1D1^T`), что экономит
  параметры и даёт устойчивую схему; нелинейность даёт сам блок
  трансформера до/после PC-слоя, отдельной MLP-потенциальной функции нет.
- Нет отдельного prior-члена на верхнем латенте `z2`; равновесие задаётся
  двумя error-термами (как в упрощённой двухуровневой PC-сети).
- Отдельный `W_out` (не tied с `D0`) и его bias добавлены для честного
  readout и близости к бюджету; bias влияет только на выход.
- Токен-wise без межтокенного рекуррентного состояния: PC-релаксация идёт
  внутри токена на слое, поэтому `KvCache` не расширяется.
- Отдельного бенчмарка inpainting/denoising на корпусе не запускалось:
  проверка синтетики — релаксация ошибки реконструкции/энергии на управляемом
  входе и латентах (см. ниже).

## Синтетика и тесты

- `Model.PredictiveCodingEquilibriumSynthetic` (малая модель `d_model=16`,
  2 слоя, `pc_rank=4`, `pc_layer=1`, `K=1/2/4`, одинаковый seed/веса):
  - энергия после `K` шагов строго меньше начальной (`K=1,2`), ошибка
    реконструкции `recon_error` после `K=2` меньше начальной;
  - `K=4` даёт строго меньшую конечную энергию, чем `K=2`, а `K=2`
    отличается от `K=1` по логитам (`max_diff > 1e-7`);
  - precision-веса влияют на шаг/результат: при `pc_precision0/1 = 2.0`
    (`π = softplus(2) ≈ 2.127`) конечная `recon_error` отличается от
    базовой (`> 1e-6`), энергия убывает, выход конечен;
  - крайние шаги `eta≈0.9` и `eta≈0.01` и масштаб `D0 ×3` — без NaN и
    взрыва (все логиты конечны, `|logit| < 1e6`);
  - при обнулении всех `pc_*` весов выход совпадает с выключенным
    baseline (`< 1e-6`);
  - причинность: изменение последнего токена не меняет логиты прошлых
    позиций.
- `Model.PredictiveCodingEquilibriumWorks`:
  - preset: `parameter_count()=1 535 989`, `to_string()` содержит
    `pc=10@1/k2` и `params=1535989`, параметры `pc_decode.weight`,
    `pc_pred.weight`, `pc_readout.weight/bias`, `pc_precision0/1`,
    `pc_step0/1`, `pc_read_gate` присутствуют;
  - выключенный режим: baseline `tessera_4l_wide_hd64` =
    `1 536 132`, `uses_predictive_coding()==false`, override `pc_rank=0`
    совпадает с baseline;
  - валидация отвергает `pc_layer=4`, `pc_steps=0`, `pc_layer` без
    `pc_rank`, `pc_rank > d_model`, неполный override в `by_name`;
  - forward конечен, причинность сохранена, `full forward == пошаговый
    KvCache` (порог `1e-3`), `kv_bytes()` равен модели без PC,
    `cache.reset()` согласован;
  - backward: все градиенты `trainable_parameters()` определены и конечны,
    ненулевые для `pc_decode.weight`, `pc_pred.weight`,
    `pc_readout.weight`, `pc_precision0`, `pc_precision1`, `pc_step0`,
    `pc_step1`, `pc_read_gate`.
- `Train.PredictiveCodingEquilibriumTrainsAndCheckpoints`: overfit батча
  (40 шагов) с включённым механизмом (loss падает), save/load checkpoint
  v23, `read_config == config`, `to_string()` совпадает, логиты после
  roundtrip бит-в-бит равны. `Train.ReadsOlderCheckpointFormat` учитывает
  `v23_fields = 24`, v1-чекпоинт читается с выключенным PC.
- Clean Debug: сборка `out\build\msvc` успешна; `llm_tests.exe Model` —
  **46/46**, `Train` — **45/45**.
- Clean Release AVX2: сборка `out\build\msvc-release-avx2` (все цели)
  успешна; `Model` — **46/46**, `Train` — **45/45**.
- Smoke (`train.exe`, 2 шага, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
  preset `ffn_hidden=655,pc_rank=10,pc_layer=1,pc_steps=2`): exit 0,
  в логе `params=1535989`, в `metrics.json` `model=... pc=10@1/k2 ...
  params=1535989`, `params.total=1535989`.

## Скрининг (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 64_predictive_coding_equilibrium
-Preset 'tessera_4l_wide_hd64:ffn_hidden=655,pc_rank=10,pc_layer=1,pc_steps=2'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64
-Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1535989`
(`STAGE_DONE experiment=64_predictive_coding_equilibrium`).

| seed | val loss (64) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.41183 | 3.39530 | +0.01653 | 30.32 | 29.72% | 50.24% | 0.4000 | 2.0829 | 0.1907 | 1.728 | 0.000379 | 456.2 |
| 1235 | 3.38492 | 3.38752 | −0.00260 | 29.52 | 30.42% | 50.68% | 0.4058 | 2.0664 | 0.1940 | 1.767 | 0.000383 | 595.6 |
| **mean ± std** | **3.39838 ± 0.01903** | 3.39141 ± 0.00550 | **+0.00697** | 29.92 | 30.07% | 50.46% | 0.4029 | 2.0746 | 0.1924 | 1.747 | 0.000381 | 525.9 |

Контроль норм/градиентов/времени:
- `grad_clip_events = 0` на обоих сидах, `grad_norm_mean` 1.728/1.767,
  `grad_norm_max` 3.120/3.283; NaN/выбросов нет.
- Группа `other` (2 929 параметров PC + 4 `layer_output_scale` = 2 933)
  получает ненулевой градиент: `grad_norm` 0.083/0.022,
  `update_ratio` 0.000867/0.000929; `update_ratio_mean` по модели
  0.000379/0.000383 (у baseline 0.002263/0.002289 — ниже, т.к. шаги
  релаксации/пресижены и readout малы, а PC-параметров мало).
- Residual RMS по слоям (validation): 1234 `[1.424, 1.868, 2.229, 4.124]`,
  1235 `[1.413, 1.891, 2.236, 4.172]` — без коллапса/взрыва активаций.
- BPB 2.0746 против 2.0704 у базы; context gain 0.1924 против 0.1976;
  acc/top5 30.07%/50.46% против 30.08%/50.66%; MRR 0.4029 против 0.4033.
- Время: 456.2/595.6 с (среднее 525.9 с) против 653.7/622.3 с у базы на
  тех же сидах (среднее 638.0 с) — разброс обусловлен загрузкой машины;
  теоретическая добавка PC мала (K=2 на одном слое: ~2·K·(2·d·r + r²)
  умножений/токен, <1% линейных FLOP модели), поэтому ускорением это не
  является.

## Вывод

**Ничья/хуже** относительно `28_4l`: mean val loss 3.39838 ± 0.01903 против
3.39141 ± 0.00550, Δ **+0.00697** ната. Сид 1234 хуже (+0.01653), сид 1235
чуть лучше в пределах шума (−0.00260). Разброс между сидами вырос до 0.0190;
BPB, context gain и top5 немного хуже, acc/MRR около baseline. Механизм
ведёт себя стабильно (clip=0, градиенты конечны, энергия на синтетике
убывает, `K=2 ≠ K=1`, precision и шаги обучаются), но на tiny-протоколе
4L/seq64 выигрыша не даёт. Запускать 5 сидов/fullval не рекомендуется:
результат — tie/worse (negative/tie), польза не доказана. Ветка
`mech/64-predictive-coding-equilibrium` оставлена с изменениями в рабочем
дереве без коммита.

### Артефакты

- Отчёт: `results/tessera_progress/64_predictive_coding_equilibrium/experiment.md`.
- Метаданные/скрининг: `results/tessera_progress/64_predictive_coding_equilibrium/experiment.json`,
  `seed_1234/train.log`, `seed_1235/train.log`,
  `seed_*/64_predictive_coding_equilibrium_s*.llmw.metrics.json` и чекпоинты.
- Лог стадии: `results/tessera_progress/stage_64_predictive_coding_equilibrium.log`.
- Сборки/тесты: `out/build/pc_debug_clean_build.log`,
  `out/build/pc_release_clean_build.log`, `out/build/test_model_pc_debug.log`,
  `out/build/test_train_pc_debug.log`, `out/build/test_model_pc_release.log`,
  `out/build/test_train_pc_release.log`.
- Smoke: `out/build/pc_eq_smoke.log`,
  `out/build/smoke_struct/pc_eq.llmw.metrics.json`.
