# 113_d17_mtp — D17: `69` (MTP) — отдельные readout-головы (не tied) и другие λ

## Гипотеза / контекст

Отчёт 69 (`results/tessera_progress/69_multi_token_prediction/experiment.md`, `main`)
показал, что MTP aux-loss с **tied** readout-головой, `λ₂=0.3`, `λ₃=0.1` и линейным
decay даёт устойчивое ухудшение относительно `28_budget_4l_wide_hd64`: средний
`valid_loss` **3.42769 ± 0.00277** против **3.39141 ± 0.00550**, **Δ = +0.03628**
(per-seed 1234: 3.42965 vs 3.39530, 1235: 3.42573 vs 3.38752).

D17 проверяет две возможные причины этого ухудшения:

1. **tied readout-голова** у MTP (общая с `token_embedding`/lm_head) — не хватает
   отдельной ёмкости для предсказания `x_{t+2}`/`x_{t+3}`;
2. **слишком большие λ** (`0.3/0.1`) — aux-сигнал перетягивает ёмкость/градиенты
   с основного next-token CE.

Цель: разделить эффект головы и эффект λ, сохранив бюджет параметров
(~1.536M), протокол screening-а 69 и неизменное поведение при выключенном
MTP/по умолчанию (tied = режим 69).

## Реализация

### Опции MTP readout (по умолчанию — tied-поведение 69)

- `src/nn/config.h` / `src/nn/config.cpp`: в `ModelConfig` добавлено поле
  `int64_t mtp_readout_heads = 0`:
  - `0` — **tied**/прежнее поведение 69: aux-логиты берутся из логитов основной
    головы; новых параметров и изменений forward/loss по умолчанию нет
    (код ветки при `0` идёт тем же путём, RNG инициализации не меняется);
  - `1` — **shared**: одна общая отдельная `Linear(d_model → vocab)` без bias
    для горизонтов `h2` и `h3` (`131 072` параметра при `128×1024`);
  - `2` — **separate**: две отдельные `Linear(d_model → vocab)` без bias —
    `mtp_head_` для `h2`, `mtp_head3_` для `h3` (`262 144` параметра).
  - `validate()`: допустимы только `0/1/2`; `parameter_count()` учитывает
    `mtp_readout_heads * d_model * vocab_size`; `to_string()` печатает
    `mtp_readout=shared` / `mtp_readout=separate`; `operator==` учитывает поле.
  - Override в пресете: `mtp_readout=tied|shared|separate` (синонимы `0|1|2`)
    или `mtp_readout_heads=0|1|2`; пример:
    `tessera_4l_wide_hd64:ffn_hidden=571,mtp_readout=shared`.
- `apps/train.cpp`:
  - env `LLM_MTP_READOUT=tied|shared|separate` (`0|1|2`, регистр не важен),
    применяется поверх пресета до `config.validate()`; по умолчанию не задан;
  - в `metrics.json` блок `"mtp"` расширен полями `"readout_heads"` (0/1/2) и
    `"readout"` (`"tied"|"shared"|"separate"`); старые поля не менялись.
- `src/nn/model.h` / `src/nn/model.cpp`:
  - поля `Linear mtp_head_`, `Linear mtp_head3_`; создаются в конструкторе
    после всех базовых параметров (при `0` не создаются и RNG не трогают);
  - `forward()` получил необязательный выходной параметр
    `autograd::Var* mtp_hidden = nullptr`: если передан, возвращает
    final-norm hidden до основной головы; на обычный `forward()` не влияет;
  - `Model::loss(..., mtp_stats, λ₂, λ₃)`: при `mtp_readout_heads == 0` aux-логиты
    — прежние `logits` (tied); при `1/2` — `mtp_head_`/`mtp_head3_` от
    final-norm hidden (с тем же `final_logit_softcapping`, если он задан);
    маски/нормировка/статистика `MtpLossStats` не изменились; логиты
    `forward()` до/после MTP и `stats->cross_entropy`/`validation` — чистый
    next-token CE;
  - `parameters()` добавляет `mtp_head.weight` (`1`), `mtp_head3.weight` (`2`);
    `enable_lora()` замораживает эти головы вместе с остальной базой.
- `src/serialize/checkpoint.cpp`: формат чекпоинта `kVersion` 22 → **23**;
  пишется/читается `mtp_readout_heads` (int64). Старые чекпоинты v1–v22
  читаются с дефолтом `0` (tied-поведение 69); `test_train.cpp`
  `ReadsOlderCheckpointFormat` обновлён (`v23_fields = 8`).

### Компенсация бюджета через `ffn_hidden`

- 1 единица `ffn_hidden` = `4 слоя × 3 × 128` = **1536** параметров.
- **Tied** (контроль, как baseline/69): `ffn_hidden=657` → **1 536 132**.
- **Shared** (1 голова, `ffn_hidden=571`, `657−571=86` ед. = `−132 096`):
  `1 536 132 + 131 072 − 132 096 =` **1 535 108** (`−512`, `−0.033%` от
  baseline; ближайшее к бюджету целое `ffn_hidden`).
- **Separate** (2 головы, `ffn_hidden=486`, `657−486=171` ед. = `−262 656`):
  `1 536 132 + 262 144 − 262 656 =` **1 535 620** (`−512`; `ffn_hidden=487`
  дал бы `+1024` над baseline, поэтому взято 486). В скрининг
  separate-вариант не входил (см. «Отклонения»).
- Проверено тестами: `model.parameter_count() == config.parameter_count()`
  для обоих вариантов, имена параметров/градиенты/детерминизм/чекпоинт.

## Тесты, сборки, smoke

### Тесты

- `Model.MultiTokenPredictionUntiedReadoutHeadsWork` (`tests/test_model.cpp`):
  - override `mtp_readout=shared` (`ffn_hidden=571`) → `1535108` параметров;
    `mtp_readout=separate` (`ffn_hidden=486`) → `1535620`; `mtp_readout_heads=1`
    эквивалентен `mtp_readout=shared`;
  - невалидные `mtp_readout_heads=3` и `mtp_readout=maybe` отвергаются;
  - shared: в параметрах есть `mtp_head.weight`, нет `mtp_head3.weight`;
    MTP-loss конечен, `> base_loss`, маски `valid_h2=4`, `valid_h3=2`;
    градиенты всех параметров конечны, `mtp_head.weight` и `token_embedding`
    ненулевые; логиты `forward()` до/после MTP бит-в-бит совпадают;
    детерминизм при том же seed (`1e-6`); save/load чекпоинта v23:
    конфиг/to_string совпадают, шаг и логиты после roundtrip бит-в-бит;
  - separate: `+vocab*d_model` параметров (две головы), обе головы
    (`mtp_head.weight`, `mtp_head3.weight`) получают ненулевые градиенты.
- `Train.MultiTokenPredictionUntiedReadoutHeadsTrainAndCheckpoint`
  (`tests/test_train.cpp`): 20 шагов при `heads=1` и `heads=2`
  (`λ₂=0.1, λ₃=0.05, decay=false`) — потери/aux CE конечны и убывают,
  счётчики шагов/валидных целей верны; save/load roundtrip; отдельно
  `heads=1, λ₂=0.1, λ₃=0` — `steps_h2=5`, `steps_h3=0`,
  `valid_targets_h3_total=0`.
- `Train.ReadsOlderCheckpointFormat`: обновлён под v23 (старый v1-чекпоинт
  по-прежнему читается и совпадает с конфигом).
- Итоги прогонов `llm_tests`:
  - **Clean Debug**: `Model` **46/46**, `Train` **46/46** (`exit=0`);
  - **Clean Release AVX2**: `Model` **46/46**, `Train` **46/46** (`exit=0`).
  - Примечание: первый параллельный прогон Debug `Train` одновременно с
    Release `Train` дал ложное падение `Train.KeepsBestCheckpointNotLast`
    (оба теста пишут один временный файл `test_best_checkpoint.llmw` в cwd);
    при отдельном повторном прогоне Debug `Train` — **46/46**, `exit=0`.

### Сборки

- **Clean Debug** (`out\build\msvc`, `--target clean` + `llm_tests`, 92 цели):
  `EXIT=0`; лог `results/tessera_progress/113_build_dbg.log`.
- **Clean Release AVX2** (`out\build\msvc-release-avx2`, `--target clean` + полная
  сборка, 122 цели): `EXIT=0`; лог `results/tessera_progress/113_build_rel.log`.
- Скрипты сборки: `results/tessera_progress/113_build_dbg.bat`,
  `results/tessera_progress/113_build_rel.bat`.

### Smoke (2 шага, batch=4, seq=64, dropout=0, seed=1234, Release AVX2)

Команда: `train.exe data\tinyshakespeare.txt data\shakespeare-1024.bpe <preset>
2 4 0 1234 results\tessera_progress\113_d17_mtp\smoke\<file>.llmw` при
`LLM_MTP=1`, `LLM_MTP_DECAY=1`, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`.

| smoke | preset / head | λ₂, λ₃ | exit | params | `mtp.readout` / heads | steps (h2/h3) | valid h2/h3 | aux CE2/CE3 mean |
|---|---|---|---:|---:|---|---:|---:|---:|
| `a_untied_l03` | `tessera_4l_wide_hd64:ffn_hidden=571,mtp_readout=shared` | 0.3 / 0.1 | 0 | 1 535 108 | shared / 1 | 1 / 1 (1/1) | 248 / 244 | 6.97304 / 6.96869 |
| `b_untied_l01` | `tessera_4l_wide_hd64:ffn_hidden=571,mtp_readout=shared` | 0.1 / 0.05 | 0 | 1 535 108 | shared / 1 | 1 / 1 (1/1) | 248 / 244 | 6.97304 / 6.96869 |
| `c_tied_l01h2` | `tessera_4l_wide_hd64` (tied) | 0.1 / 0.0 | 0 | 1 536 132 | tied / 0 | 1 / 0 (1/0) | 248 / 0 | 6.97027 / 0 |

На 2-м шаге линейный decay даёт `λ=0` (активен только шаг 1); чекпоинты и
`metrics.json` созданы для всех трёх, блок `mtp` корректен, `params` и
`model`-строка содержат `mtp_readout=shared` / `params=1535108` для untied.

## Скрининг (2 сида 1234–1235)

Протокол (как в 69): TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов,
batch 16, seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`,
Release AVX2, 4 потока, `grad_clip=5.0`, `lr=0.0007` (wd=0.1), сиды 1234,1235.
Запуск: `run_stage.ps1` с env `LLM_MTP=1`, `LLM_MTP_DECAY=1`,
`LLM_MTP_LAMBDA2/3` в той же PowerShell-сессии; лямбды/пресет — в таблице.
Эксперименты запускались по **2 обучения одновременно** (разрешено 1–2),
поэтому `seconds` в таблице завышены конкуренцией и не являются сравнением
скорости; оба сида каждого варианта завершились `exit=0`, `metrics=True`,
`stage_DONE`; `params` соответствуют конфигу.

| вариант | head / preset | λ₂ / λ₃ / decay | params |
|---|---|---|---:|
| `113_d17_untied_shared_l03` | shared, `ffn_hidden=571,mtp_readout=shared` | 0.3 / 0.1 / да | 1 535 108 |
| `113_d17_untied_shared_l01` | shared, `ffn_hidden=571,mtp_readout=shared` | 0.1 / 0.05 / да | 1 535 108 |
| `113_d17_tied_l01h2` | tied, `tessera_4l_wide_hd64` | 0.1 / 0.0 / да | 1 536 132 |

### Per-seed и mean ± std

| эксперимент | seed | val loss | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | clip | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `28_budget_4l_wide_hd64` (база, из 69) | 1234 | 3.39530 | — | —* | —* | —* | —* | — | — | — | 654.8* |
| `28_budget_4l_wide_hd64` | 1235 | 3.38752 | — | — | — | — | — | — | — | — | 623.0* |
| **`28_4l` mean ± std** | — | **3.39141 ± 0.00550** | — | **30.31%** | **50.59%** | **2.0739** | **0.1951** | — | — | — | **638.9*** |
| `69_multi_token_prediction` (tied 0.3/0.1) | 1234 | 3.42965 | 30.87 | 30.07% | 50.26% | 2.0937 | 0.1635 | 1.648 | 0.002206 | 0 | 717.2 |
| `69_multi_token_prediction` | 1235 | 3.42573 | 30.75 | 30.48% | 50.38% | 2.0913 | 0.1696 | 1.691 | 0.002229 | 0 | 435.7 |
| **`69` mean ± std** | — | **3.42769 ± 0.00277** | **30.81** | **30.28%** | **50.32%** | **2.0925** | **0.1666** | **1.669** | **0.002218** | **0** | **576.5** |
| `113_d17_untied_shared_l03` (shared 0.3/0.1) | 1234 | 3.42852 | 30.831 | 29.75% | 50.36% | 2.09304 | 0.182165 | 1.728 | 0.002232 | 0 | 1128.8 |
| `113_d17_untied_shared_l03` | 1235 | 3.40018 | 29.970 | 30.01% | 50.64% | 2.07574 | 0.207884 | 1.706 | 0.002207 | 0 | 927.9 |
| **`untied_shared_l03` mean ± std** | — | **3.41435 ± 0.01417** | **30.40** | **29.88%** | **50.50%** | **2.0844** | **0.1950** | **1.717** | **0.002220** | **0** | **1028.4** |
| `113_d17_untied_shared_l01` (shared 0.1/0.05) | 1234 | 3.42179 | 30.624 | 29.37% | 49.88% | 2.08893 | 0.188735 | 1.722 | 0.002260 | 0 | 1162.5 |
| `113_d17_untied_shared_l01` | 1235 | 3.39040 | 29.678 | 30.02% | 50.84% | 2.06977 | 0.186085 | 1.710 | 0.002245 | 0 | 1103.3 |
| **`untied_shared_l01` mean ± std** | — | **3.40610 ± 0.01570** | **30.15** | **29.69%** | **50.36%** | **2.0793** | **0.1874** | **1.716** | **0.002252** | **0** | **1132.9** |
| `113_d17_tied_l01h2` (tied 0.1/0.0) | 1234 | 3.41610 | 30.451 | 30.05% | 50.32% | 2.08546 | 0.170361 | 1.681 | 0.002249 | 0 | 788.6 |
| `113_d17_tied_l01h2` | 1235 | 3.39728 | 29.883 | 30.67% | 50.38% | 2.07397 | 0.178278 | 1.706 | 0.002263 | 0 | 536.6 |
| **`tied_l01h2` mean ± std** | — | **3.40669 ± 0.00941** | **30.17** | **30.36%** | **50.35%** | **2.0797** | **0.1743** | **1.693** | **0.002256** | **0** | **662.6** |

`*` Для базы в отчёте 69 указаны только per-seed val loss и средние
acc/top5/BPB/ctx gain (per-seed метрики базы в таблицу не восстанавливались);
`grad_norm_max` в наших прогонах: `1.728/1.706` (l03), `1.722/1.710` (l01),
`1.681/1.706` (tied_l01h2), все `clip=0`; MRR/ECE:
l03 0.3994/0.4025, 0.0237/0.0266; l01 0.3984/0.4029, 0.0270/0.0307;
tied_l01h2 0.4023/0.4058, 0.0233/0.0230. `train_final` (включает aux с decay):
l03 3.1477/2.9544, l01 3.1299/2.9094, tied_l01h2 3.0863/2.9253;
`val_best_step=2000` на всех сидах, переобучения нет.

### Δ к базе и 69

| вариант | seed 1234 val | seed 1235 val | mean ± std | Δ mean к `28_4l` | Δ mean к `69` | per-seed Δ к `28_4l` |
|---|---:|---:|---:|---:|---:|---|
| `28_4l` | 3.39530 | 3.38752 | 3.39141 ± 0.00550 | 0 | −0.03628 | — |
| `69` tied 0.3/0.1 | 3.42965 | 3.42573 | 3.42769 ± 0.00277 | +0.03628 | 0 | — |
| `untied_shared_l03` | 3.42852 | 3.40018 | **3.41435 ± 0.01417** | **+0.02294** | **−0.01334** | +0.03322 / +0.01266 |
| `untied_shared_l01` | 3.42179 | 3.39040 | **3.40610 ± 0.01570** | **+0.01469** | **−0.02160** | +0.02649 / +0.00288 |
| `tied_l01h2` | 3.41610 | 3.39728 | **3.40669 ± 0.00941** | **+0.01528** | **−0.02100** | +0.02080 / +0.00976 |

### Диагностика MTP

- Все активные шаги: `steps=1999` (на 2000-м шаге линейный decay даёт λ=0).
- `untied_shared_l03` / `untied_shared_l01`: `steps_h2=steps_h3=1999`,
  `valid_targets_h2_total=1 983 008`, `valid_targets_h3_total=1 951 024`.
  - l03: `aux_ce2_mean` 4.9995/5.0038, `aux_ce3_mean` 5.6762/5.6768,
    `aux_ce2_last` 4.6698/4.7019, `aux_ce3_last` 5.5961/5.5675,
    `aux_weighted_mean` 1.0608/1.0609.
  - l01: `aux_ce2_mean` 5.0955/5.0973, `aux_ce3_mean` 5.6535/5.6549,
    `aux_ce2_last` 4.8027/4.8286, `aux_ce3_last` 5.5496/5.5346,
    `aux_weighted_mean` 0.40507/0.40506.
- `tied_l01h2`: `steps_h2=1999`, `steps_h3=0`, `valid_targets_h2_total=1 983 008`,
  `valid_targets_h3_total=0`; `aux_ce2_mean` 6.6292/6.6383,
  `aux_ce2_last` 7.2923/7.2468, `aux_weighted_mean` 0.32082/0.32108.
- Отдельная голова действительно обучается лучше на aux-целях
  (`aux CE₂ ~5.0` против `6.0` у tied 69), но это не переносится в
  улучшение основного validation loss; вклад в переобучение aux-головы не
  является выигрышем для next-token качества.

## Вывод

1. **Отдельная readout-голова помогает относительно 69, но не спасает его.**
   При тех же λ (0.3/0.1) untied-shared даёт `3.41435` против `3.42769`
   у 69: **Δ = −0.01334** к среднему (по сидам −0.0011 и −0.0256), но всё
   равно **+0.02294 хуже `28_4l`** и хуже на обоих сидах (+0.0332/+0.0127).
   Улучшение заметно в основном на сиде 1235 и соседствует с уменьшением
   `ffn_hidden` 657→571 (компенсация бюджета головы), поэтому чистого
   «спасения» tied-головой нет и здесь.
2. **Главный фактор — меньшие λ, а не голова.** Untied при 0.1/0.05 даёт
   `3.40610` (**+0.01469** к базе, ухудшение на обоих сидах: +0.0265/+0.0029;
   сид 1235 лишь в пределах шума от `28_4l`), tied при 0.1/0.0 — `3.40669`
   (**+0.01528**; +0.0208/+0.0098). Разница между untied 0.1/0.05 и tied
   0.1/0.0 всего **0.00059** — в пределах std, т.е. отдельная голова не даёт
   значимого выигрыша поверх простого уменьшения λ.
3. **69 не спасён; negative result закрывается.** Ни один из трёх вариантов
   не лучше `28_4l` на обоих сидах и не даёт явного позитивного сигнала
   (средний val loss всех вариантов > 3.406 при базе 3.391). Acc/top5/BPB/
   ctx gain также не лучше базы (лучший acc 30.36% у tied 0.1/0.0 — в
   пределах шума, BPB 2.0797 против 2.0739, ctx gain 0.1743 против 0.1951).
4. **Добор 5 сидов и fullval не выполнялся** — критерий явного позитива
   (лучше `28_4l` на обоих сидах / ясный сигнал) не выполнен.

## Рекомендации

- **Не развивать MTP aux-loss в этой конфигурации** (tiny-протокол 2000 шагов,
  4 слоя, seq 64): ни tied, ни untied readout, ни уменьшение λ до 0.1/0.05
  или только-h2 0.1/0.0 не дают улучшения относительно `28_4l`; направление
  можно считать закрытым для текущего протокола.
- Если проверять MTP дальше отдельно, то реалистичнее не aux-loss на финальном
  hidden, а полноценный MTP-модуль/отдельный слой или существенно более
  длинное обучение (где доп. сигнал успевает окупиться), а также проверка
  untied-головы **без** урезания `ffn_hidden` (или с точным бюджетным
  сравнением на нескольких `ffn_hidden`) — в текущем скрининге эффект головы
  и уменьшение FFN смешаны.
- `ffn_hidden=571, mtp_readout=shared` и env/override оставлены в ветке как
  рабочая опция (по умолчанию `0` = 69), но для продакшн-рецепта не
  рекомендуются.

## Отклонения / проблемы

- **Компенсация бюджета**: `ffn_hidden=571` для 1 головы даёт `1 535 108`
  (`−512` от `1 536 132`), для 2 голов `ffn_hidden=486` даёт `1 535 620`
  (`−512`); точное равенство 1 536 132 при шаге 1536 недостижимо. Вариант с
  двумя головами реализован и покрыт тестами, но в скрининг не включён
  (взят shared-вариант как основная проверка untied-гипотезы при 3 выбранных
  вариантах; separate-опция доступна через `mtp_readout=separate`).
- **Время скрининга** завышено: два обучения шли одновременно (и на части
  прогонов параллельно шёл Debug `Train`), поэтому `sec` в таблице
  (536–1162 с/сид) не сравнимы напрямую с 69 (436–717 с/сид); при одиночном
  прогоне (tied_l01h2 seed 1235 после завершения тестов) — 536.6 с, близко к
  протокольному 69 seed 1235 (435.7 с).
- **Чекпоинт**: `kVersion` повышен 22→23 ради нового поля конфига; старые
  v1–v22 читаются (дефолт 0 = tied), тест `ReadsOlderCheckpointFormat`
  обновлён и зелёный; при `mtp_readout_heads=0` поведение/инициализация
  модели и расчёт loss не меняются.
- **Инцидент с тестами**: первый параллельный запуск Debug `Train` и Release
  `Train` в одном cwd дал падение `Train.KeepsBestCheckpointNotLast` из-за
  общего временного файла `test_best_checkpoint.llmw`; повторный отдельный
  прогон Debug `Train` — 46/46. Файлы исходников не обрезались/не терялись.
- **Resume с `LLM_MTP=1`** по-прежнему не поддерживается (проверка из 69
  сохранена); для MTP-прогонов использовались только новые чекпоинты.
- Запретные файлы (`results/reference_5seeds/`, `PLAN.md`, `README.md`,
  `summary.md`, `IDEAS.md`) не изменялись; коммитов нет, ветка не
  переключалась. Все артефакты D17 — в `results/tessera_progress/113_*`.

## Артефакты

- Отчёт: `results/tessera_progress/113_d17_mtp/experiment.md`
- Анализ: `results/tessera_progress/113_d17_mtp/analyze.py`,
  `results/tessera_progress/113_d17_mtp/summary_all.json`
- Эксперименты (experiment.json + seed_1234/1235 + метрики/чекпоинты/логи):
  - `results/tessera_progress/113_d17_untied_shared_l03/`
  - `results/tessera_progress/113_d17_untied_shared_l01/`
  - `results/tessera_progress/113_d17_tied_l01h2/`
- Stage-логи: `results/tessera_progress/stage_113_d17_*.log`
- Сборки: `results/tessera_progress/113_build_dbg.log`,
  `results/tessera_progress/113_build_rel.log`,
  `113_build_dbg.bat`, `113_build_rel.bat`
- Тесты: `results/tessera_progress/113_test_model_dbg.log`,
  `113_test_model_rel.log`, `113_test_train_dbg.log`, `113_test_train_rel.log`
- Smoke: `results/tessera_progress/113_d17_mtp/smoke/` (логи и
  `.llmw.metrics.json` для `a_untied_l03`, `b_untied_l01`, `c_tied_l01h2`)
