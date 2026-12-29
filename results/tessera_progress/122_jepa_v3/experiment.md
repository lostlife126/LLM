# 122_jepa_v3 — JEPA без борьбы с CE (малая доля/расписание λ; masked-view aux; InfoNCE)

Ветка: `mech/122-jepa-v3` (от `mech/121-jepa-v2` / `d025e87`). Оригинальные пресеты
`gemma4` (863 754) и `qwen4` (1 535 648), `kVersion=24` не изменялись. Всё новое —
env-gated, default off → бит-в-бит база. Коммитов нет; `results/reference_5seeds/`,
`PLAN.md`, `README.md`, `results/tessera_progress/README.md`, `summary.md`, `IDEAS.md`
не трогались.

Reference-протокол: TinyShakespeare, `data/shakespeare-1024.bpe`, 2000 шагов, batch=16,
seq=64, dropout=0, eval_batches=8, lr=3e-4, clip=1, warmup=101, wd=0.1, Release AVX2,
4 потока, сиды 1234–1238. `gemma4` ref: 1234=4.02768, 1235=4.03170 (ref2 mean 4.02969);
5 сидов 4.03292 ± 0.02311; fullval 4.08327.

## Что реализовано

### Опции (`TrainConfig`, env в `apps/train.cpp`, JSON в `metrics.json -> jepa`)

| Опция | env | default | смысл |
|---|---|---|---|
| `jepa_lambda_ramp` | `LLM_JEPA_LAMBDA_RAMP` | 0 | число шагов линейного роста λ; на шаге `step` при `start=...`: `λ_eff = λ · clamp((step - start + 1)/ramp, 0, 1)`; 0 = без ramp |
| `jepa_stop` | `LLM_JEPA_STOP` | 0 | шаг (0-based), начиная с которого JEPA выключается; 0 = все шаги; валидация `stop > start` |
| `jepa_view` | `LLM_JEPA_VIEW` | 0 | 0 = вариант A/B (next / mean_span / masked_pretrain); 1 = masked-view aux (CE всегда на чистом входе) |
| `jepa_view_target` | `LLM_JEPA_VIEW_TARGET` (`ema`/`self` или `0`/`1`) | 0 (`ema`) | цель для view=1: `ema` — EMA-учитель на чистых ids; `self` — stop-grad латент чистого студента из CE-forward (без teacher-forward) |
| `jepa_temperature` | `LLM_JEPA_TEMPERATURE` | 0.1 | температура InfoNCE для `LLM_JEPA_LOSS=2` |
| `LLM_JEPA_LOSS=2` | — | 0 | InfoNCE по косинусам `p_t` против `z_t` (позитив — диагональ), `cross_entropy` по матрице `rows x rows` |

`LLM_JEPA_START` (уже был в 121) работает как включение JEPA с шага `start`
(для view=0 `target != 2` и для view=1). Для `target=2` (`masked_pretrain`) поведение
121 сохранено: JEPA-претрейн на шагах `< pretrain_steps`, затем CE.
`LLM_JEPA_STOP` применяется ко всем режимам (в т.ч. к pretrain и view=1).

В `TrainReport`/JSON добавлены: `lambda_ramp`, `stop`, `view`, `view_target`,
`temperature`, `lambda_eff_mean` (среднее фактически применённое λ по JEPA-шагам;
для pretrain-шагов пишется 0, т.к. там λ не применяется). `jepa_needs_teacher =
jepa_active && !(view==1 && view_target==1)`: для `self` EMA-веса учителя не
создаются и не обновляются, teacher-forward не делается.

### Формулы

- **view=0** (как 121): `L = CE + λ_eff · mean(||p̂_t − ẑ_t||²)` для
  `loss_kind=1`; `target=mean_span K=8`: `ẑ_t = stopgrad(mean_{j=1..K} h_teacher(t+j))`,
  `p_t = g(h_student(t))`; `target=next K`: `ẑ_t = stopgrad(h_teacher(t+K))`.
  VICReg=0; отдельный AdamW предиктора с `lr · 5` (при `lr_mult != 1`).
- **view=1 (masked-view aux)**: `L = CE(clean) + λ_eff · mean_{t masked}( ||p̂_t − ẑ_t||² )`,
  где `p_t = g(h_masked_student(t))` — предиктор от финального скрытого состояния
  (после final norm) студента после **causal** forward по замаскированной
  последовательности; случайные блоки (`mask_blocks=3`, `mask_len=6`, как в 121,
  до ~28% позиций) заменены на `jepa_mask_id=0`. `ẑ_t = stopgrad(h_clean_target(t))`:
  * `ema`: clean hidden EMA-учителя (causal forward под `NoGradGuard`, без dropout,
    вне TrainingScope);
  * `self`: clean hidden самого студента из CE-forward, отвязанный (`Var::constant`).
  CE-ветка использует чистые `ids` и обычный causal forward; маскированная ветка —
  отдельный causal forward, CE на ней не считается и на CE-граф не влияет.
  Для `self`: 2 forward + 1 backward на общий `loss` (CE-граф + JEPA-граф);
  для `ema`: 3 forward (teacher + clean student + masked student).
- **loss_kind=2 (InfoNCE)**: `L = CE + λ_eff · CE_softmax((p̂ · ẑᵀ)/T, diag)`,
  `T=0.1`, позитив — индекс строки, негативы — остальные строки батча/последовательности;
  `z` всегда stop-grad (`Var::constant`). Для view=1 маска в InfoNCE не применяется
  (InfoNCE считается по всем строкам; в экспериментах 122 использовался только view=0).

### Файлы

- `src/train/trainer.h` — поля `TrainConfig`/`TrainReport`.
- `src/train/trainer.cpp` — валидация, расписание/стоп, masked-view ветка, InfoNCE,
  учёт `jepa_lambda_eff_mean`, teacher только при необходимости.
- `apps/train.cpp` — чтение env (`LLM_JEPA_LAMBDA_RAMP/STOP/VIEW/VIEW_TARGET/TEMPERATURE`),
  запись новых полей в JSON.
- `tests/test_jepa.cpp` — 5 новых тестов (всего 10 Jepa-тестов).

## Сборка, тесты, smoke

- Clean Release AVX2: `out\build\msvc-release-avx2` (`build_clean_rel.bat` →
  `build_release_clean.log`), exit 0.
- Debug: `out\build\msvc` (`build_dbg.bat` → `build_debug.log`), exit 0.
- Release-тесты: `Jepa` 10/10, `Model` 50/50, `Train` 50/50, `Qwen4` 22/22
  (`test_*_rel.log`). Debug-тесты: `Jepa` 10/10, `Model` 50/50, `Train` 50/50,
  `Qwen4` 22/22 (`test_*_dbg.log`).
  Новые тесты: `ViewMaskedZeroLambdaBitForBit` (view=1, λ=0 бит-в-бит off),
  `LambdaRampAndStopWindow` (stop=6, ramp=4 → 6 JEPA-шагов, λ_eff_mean=0.375),
  `MaskedViewSelfFiniteDeterministicAndCheckpoint` (детерминизм, чекпоинт-roundtrip),
  `MaskedViewEmaFinite`, `InfoNceLossFinite`.
- Smoke (2 шага, gemma4, `run_smoke.ps1`, `smoke/smoke_*.log`): off, span l=0.05,
  ramp+stop (1 JEPA-шаг), view self, view ema, infonce — все exit 0; `jepa.lambda_eff_mean`
  и числа конечны.

## Результаты (gemma4, ref-протокол, 2000 шагов)

Δ ref — к ref per-seed (1234: 4.02768, 1235: 4.03170); Δ mean — к ref2 mean 4.02969
(для 5-сидового добора также к ref5 mean 4.03292). VICReg=0 во всех прогонах
(var=cov=0); `inv` = loss (normMSE для loss_kind=1; InfoNCE для loss_kind=2);
`p_norm`/`z_norm`/`pgrad` — средние по шагам из `metrics.json -> jepa`.

### Часть 1 — малая λ и расписание (view=0, target=mean_span K=8, lr_mult=5, loss_kind=1)

| Experiment | Seed | val | Δ ref | sec | loss/inv | p_norm | z_norm | pgrad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `122_jepa3_g4_span8_l005` (λ=0.05) | 1234 | 4.04091 | +0.01323 | 571.5 | 0.40657 | 20.258 | 5.562 | 0.00376 |
| | 1235 | 4.03270 | +0.00100 | 670.8 | 0.41512 | 18.338 | 5.539 | 0.00360 |
| | **mean±std** | **4.03681 ± 0.00581** | **+0.00711** | 621.1 | | | | |
| `122_jepa3_g4_span8_l002` (λ=0.02) | 1234 | 4.03228 | +0.00460 | 626.4 | 0.40949 | 21.056 | 5.559 | 0.00148 |
| | 1235 | 4.04491 | +0.01321 | 747.2 | 0.41666 | 20.523 | 5.541 | 0.00136 |
| | **mean±std** | **4.03859 ± 0.00893** | **+0.00890** | 686.8 | | | | |
| `122_jepa3_g4_span8_l005_ramp` (λ=0.05, ramp=500; λ_eff_mean=0.04376) | 1234 | 4.02266 | −0.00502 | 854.6 | 0.40795 | 20.661 | 5.559 | 0.00251 |
| | 1235 | 4.02776 | −0.00394 | 830.9 | 0.41611 | 19.314 | 5.540 | 0.00248 |
| | 1236 | 4.02740 | — | 593.8 | 0.40982 | 21.847 | 5.526 | 0.00235 |
| | 1237 | 4.05779 | — | 559.5 | 0.40171 | 17.745 | 5.567 | 0.00259 |
| | 1238 | 4.01847 | — | 503.3 | 0.40521 | 20.895 | 5.559 | 0.00240 |
| | **mean±std (5)** | **4.03082 ± 0.01555** | **Δ ref5 −0.00210** | 668.4 | | | | |

- `l005_ramp` на 2 сидах выглядел положительно (оба сида лучше ref: −0.00502/−0.00394,
  mean 4.02521, Δ ref2 −0.00448), поэтому был сделан добор 5 сидов (1236–1238) и
  fullval по 5 чекпоинтам: **5с mean 4.03082 ± 0.01555 vs ref5 4.03292 ± 0.02311
  (Δ −0.00210, в пределах шума); fullval mean 4.08536 vs ref5 fullval 4.08327
  (Δ +0.00209)** — нейтрально/чуть хуже. Позитив 2 сидов не подтвердился.
- fullval per-seed `l005_ramp`: 1234=4.08646, 1235=4.07818, 1236=4.07407,
  1237=4.11099, 1238=4.07712.
- Предиктор при λ=0.05/0.02 учится слабее, чем при λ=1 (121: loss 0.348/0.353 →
  cos≈0.825; здесь loss 0.407–0.416 → cos≈0.792–0.797), pgrad масштабируется λ
  (0.0036 при 0.05, 0.0014 при 0.02); variance падений не измерялась (VICReg=0,
  var=cov=0). Гипотеза «работающий предиктор при малой λ не мешает CE» не
  подтвердилась: λ=0.05 и λ=0.02 оба хуже ref2 (+0.0071/+0.0089).

### Часть 2 — masked-view aux (view=1, masked causal forward, lr_mult=5, loss_kind=1)

| Experiment | Seed | val | Δ ref | sec | loss/inv | p_norm | z_norm | pgrad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `122_jepa3_g4_view_self_l01` (λ=0.1, target=self) | 1234 | 4.04165 | +0.01397 | 846.0 | 1.06163 | 14.036 | 9.654 | 0.01311 |
| | 1235 | 4.03893 | +0.00723 | 568.5 | 1.05683 | 12.082 | 9.649 | 0.01203 |
| | **mean±std** | **4.04029 ± 0.00192** | **+0.01060** | 707.3 | | | | |
| `122_jepa3_g4_view_self_l005` (λ=0.05, target=self) | 1234 | 4.03299 | +0.00531 | 710.9 | 1.06605 | 13.868 | 9.657 | 0.00662 |
| | 1235 | 4.02862 | −0.00308 | 610.5 | 1.06757 | 12.918 | 9.653 | 0.00620 |
| | **mean±std** | **4.03080 ± 0.00309** | **+0.00111** | 660.7 | | | | |

- `view self λ=0.1` вредит на обоих сидах (+0.0106). Снижение до λ=0.05 даёт
  нейтральный результат (+0.00111 vs ref2; сиды разнонаправлены: +0.00531/−0.00308),
  т.е. вреда почти нет, но и выигрыша нет.
- Предиктор в masked-view учится (loss≈1.06 → cos≈0.47; p_norm 12–14, z_norm 9.65,
  pgrad 0.006–0.013), но это не трансформируется в улучшение CE/val.
- `view_ema_l01` не запускался: сигнала у `self` нет (λ=0.1 хуже, λ=0.05 нейтрально),
  а `ema` — та же цель с более дорогим 3-м forward (~900 с/сид); по ТЗ ema-прогон
  только «если сигнал есть».

### Часть 3 — InfoNCE (view=0, next K=1, λ=0.05, T=0.1, loss_kind=2)

| Experiment | Seed | val | Δ ref | sec | InfoNCE | p_norm | z_norm | pgrad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `122_jepa3_g4_infonce_next_l005` | 1234 | 4.14385 | +0.11617 | 823.0 | 5.2205 | 2.623 | 9.403 | 0.05072 |
| | 1235 | 4.15532 | +0.12362 | 525.4 | 5.1959 | 2.433 | 9.393 | 0.05258 |
| | **mean±std** | **4.14959 ± 0.00811** | **+0.11989** | 674.2 | | | | |

InfoNCE с λ=0.05 катастрофически ухудшает CE-результат (+0.120): предиктор
схлопывает p_norm к ~2.5 (сильно коллапсирует представление, несмотря на
softmax-цель), цель z_norm ~9.4. Дискриминативный латентный лосс в этой
формулировке несовместим с LM-протоколом.

## Выводы

1. **Гипотеза «малая доля λ с работающим предиктором» не подтвердилась.**
   λ=0.05 и λ=0.02 с mean_span K=8, lr×5, normMSE, VICReg=0 дают одинаково
   небольшой, но устойчивый вред: +0.0071 и +0.0089 к ref2 (оба сида хуже/на
   уровне). Предиктор учится слабее, чем при λ=1, а CE всё равно чуть страдает.
   Ramp λ=0.05/500 шагов после добора 5 сидов и fullval — нейтрален (Δ val −0.0021,
   Δ fullval +0.0021): ранний пониженный λ не вредит, но и не помогает; 2-сидовый
   «позитив» оказался шумом.
2. **Гипотеза «JEPA на втором представлении» (masked-view aux с CE на чистом
   входе) не подтвердилась.** При λ=0.1 self-цель заметно вредит (+0.0106), при
   λ=0.05 — нейтральна (+0.0011). Даже без порчи CE-ветки дополнительный JEPA-лосс
   не даёт выигрыша; predictor учится, но пользы для LM нет. EMA-вариант не
   запускался из-за отсутствия сигнала у self.
3. **InfoNCE (loss_kind=2) в этой формулировке не работает** (+0.120): латент
   коллапсирует, CE разрушается.
4. **Перспектива JEPA на LM-протоколе**: в проверенных формулировках (120, 121,
   122: next/span/masked_pretrain, малая λ и ramp/stop, masked-view self/ema,
   InfoNCE, с VICReg и без, с отдельным lr предиктора) ни один вариант не даёт
   улучшения на gemma4. Итоговая рекомендация — **закрыть трек JEPA-aux для LM в
   текущем виде**; продолжение имело бы смысл только с принципиально иной
   постановкой (например, полностью отдельная self-supervised предтренировка без
   CE с последующим переносом, но 121 показал, что и masked-bidir pretrain
   разрушает causal LM). qwen4 не запускался, т.к. на gemma4 позитива нет
   (он дорогой: ~2200 с/сид с teacher-forward).
5. Добор 5 сидов + fullval делался только для `l005_ramp` (как для 2-сидового
   «позитива»); для остальных конфигов — 2 сида 1234/1235, fullval не делался.

## Отклонения / проблемы

- Два параллельных обучения (2 процесса × 4 потока на 4 логических ядрах) давали
  суммарно ~2830 ток/с против ~3390 ток/с у одного процесса, поэтому после
  стартовых ~100 шагов `l005`/`l002` они были остановлены, частичные артефакты
  удалены, и все прогоны выполнены последовательно по одному процессу через
  `run_stage.ps1` (через `run_122.ps1`). Время сида варьировалось 503–855 с из-за
  окружения/нагрузки.
- `LLM_JEPA_VIEW_TARGET` поддерживает `ema`/`self` и `0`/`1`.
- `view_ema_l01` (часть 2), `span8_l01_early` (stop=1000), `next_l005` (часть 1) и
  `qwen4` — не запускались (бюджет/отсутствие сигнала/дороговизна).
- InfoNCE для view=1 реализован без маскирования строк (не использовался).
- Новые опции не меняют поведение при выключенном JEPA и при λ=0 (подтверждено
  тестами `JepaDisabledAndZeroLambdaBitForBit`, `ViewMaskedZeroLambdaBitForBit`).

## Артефакты

`summary_all.json`, `summary.txt` (генерируются `summarize_122.py`), `run_122.ps1`,
`run_smoke.ps1`, `run_fullval_122.ps1`, `build_clean_rel.bat`, `build_dbg.bat`,
логи сборки/тестов/smoke, `fullval_122_jepa3_g4_span8_l005_ramp/seed_*.json`,
эксперименты в `results/tessera_progress/122_jepa3_g4_*`.
