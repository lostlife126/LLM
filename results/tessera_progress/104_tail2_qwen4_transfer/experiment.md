# 104_tail2_qwen4_transfer — EMA (67) + PPMI-init (70, untied lm_head из 96) на чистом `qwen4`

Ветка: `mech/104-tail2-qwen4-transfer` (от `main` `bff3e30`). Правки не закоммичены
(только рабочее дерево ветки). Чистый `qwen4` и другие пресеты без env не менялись.

## 1. Что портировано (файлы, конфликты)

- `src/nn/emb_init.h`, `src/nn/emb_init.cpp` — из `abc4fb3` без изменений
  (механизм 70 + untied-применение PPMI к `lm_head_` + `LLM_EMB_INIT_BLEND`).
- `src/train/trainer.h`, `src/train/trainer.cpp` — из `abc4fb3` без изменений
  (`main` отличался от `abc4fb3` только отсутствием EMA-блока 67: 171+/0− в
  `trainer.cpp`, 30+/0− в `trainer.h`, применено целиком).
- `src/nn/model.h`, `src/nn/model.cpp` — вручную перенесены:
  - `Linear::weight_values()/set_weight_values()`;
  - `Model::token_embedding_values()/set_token_embedding_values()`;
  - `Model::lm_head_values()/set_lm_head_values()` (транспонирование
    `Linear(d_model, vocab)` ↔ таблица `vocab × d_model`).
  Семантика Qwen4-блоков (HC/PLE/MoE/GDN) не затрагивалась.
- `apps/train.cpp` — вручную перенесены: `#include "nn/emb_init.h"`;
  применение `LLM_EMB_INIT` сразу после конструктора `Model`; парсинг
  `LLM_EMA`, `LLM_EMA_BETA`, `LLM_EMA_START`, `LLM_SELF_DISTILL`; блок `ema` в
  metrics.json; блок `emb_init` в metrics.json.
- `CMakeLists.txt` — добавлены `src/nn/emb_init.cpp` в `llm_core`,
  `tests/test_emb_init.cpp` и `tests/test_ema.cpp` в `llm_tests`.
- `tests/test_ema.cpp` — из `abc4fb3` без изменений.
- `tests/test_emb_init.cpp` — из `abc4fb3`, с двумя правками под `main`:
  - `EmbInitUntiedPresetAndBaseline` использует untied-пресет `qwen4`
    (`params=1535648`, `by_name("qwen4")`) вместо `tessera_4l_wide_hd64_untied`
    (его на `main` нет);
  - ожидание версии чекпоинта 24 вместо 22 (`kVersion=24` на `main`).
- `src/serialize/checkpoint.cpp`, `src/nn/config.*` — не менялись
  (`kVersion=24` не тронут); preset `qwen4` не менялся.

Без env переменных `LLM_EMB_INIT`, `LLM_EMA*`, `LLM_SELF_DISTILL` код механизмов
не активируется: поведение `qwen4` и остальных пресетов бит-в-бит как на `main`.

## 2. Сборки / тесты / smoke

- **Clean Debug** (`out\build\msvc`): `--target clean` → `--target llm_tests --parallel 4` → exit=0 (`build_debug.log`).
- **Clean Release AVX2** (`out\build\msvc-release-avx2`): clean → `llm_tests`, `train`, `eval_checkpoint` → exit=0 (`build_release.log`).
- После правки теста (ожидание версии 24) — инкрементальная пересборка `llm_tests` Debug/Release и `train`/`eval_checkpoint` Release: exit=0 (`build_inc.log`).
- **Тесты** (лог-файлы в этой папке):
  - Debug: `Model` — 50 OK / 0 fail; `Train` — 50 OK / 0 fail; `Qwen4` — 22 OK / 0 fail (`test_*_debug.log`).
  - Release AVX2: `Model` — 50 OK / 0 fail; `Train` — 50 OK / 0 fail; `Qwen4` — 22 OK / 0 fail (`test_model.log`, `test_train.log`, `test_qwen4.log`).
  - В т.ч. `Model.EmbInitUntiedAppliesToEmbeddingAndLmHead` (PPMI-матрица пишется и в `token_embedding_`, и в `lm_head_`, проверка транспонированной раскладки `lm_head.weight` — столбцы `lm_head.weight` равны строкам PPMI-матрицы), `Model.EmbInitUntiedPresetAndBaseline` (qwen4, untied), `Train.Ema*` (4 теста), `Train.EmbInit*` (version=24).
- **Smoke 2 шага `qwen4`** (`run_smokes.ps1`, лог `smoke_summary.log`, `smoke/*.metrics.json`):

| вариант | exit | params | `emb_init` | `ema` |
|---|---:|---:|---|---|
| base (без env) | 0 | 1 535 648 | нет | нет |
| `LLM_EMB_INIT=emb_init_rms2.bin` | 0 | 1 535 648 | enabled, rms=0.04, rms_file=0.04, rms_seed=0.0200261, blend=1.0, zero_rows=217 | нет |
| `LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0 LLM_SELF_DISTILL=0` | 0 | 1 535 648 | нет | enabled, beta=0.995, start=0, updates=2 |
| PPMI + EMA | 0 | 1 535 648 | enabled, rms=0.04 | enabled, beta=0.995, start=0, updates=2 |

## 3. Fullval-базис qwen4 ref

Fullval по 5 реф-чекпоинтам `results/reference_5seeds/qwen4/seed_*/qwen4_s*.llmw`
(`eval_checkpoint.exe`, 16×64, все 44 батча / 44 352 токена;
`fullval_ref/seed_*.json`; `reference_5seeds` не менялся). Ранее fullval для qwen4
не считался (`qwen4_ref/` содержит только report/metrics).

| seed | fullval loss | acc | top-5 | BPB |
|---:|---:|---:|---:|---:|
| 1234 | 3.72987 | 0.25906 | 0.45748 | 2.28548 |
| 1235 | 3.73415 | 0.26213 | 0.45639 | 2.28810 |
| 1236 | 3.74124 | 0.26096 | 0.45727 | 2.29244 |
| 1237 | 3.74945 | 0.26134 | 0.45538 | 2.29748 |
| 1238 | 3.73718 | 0.26459 | 0.45824 | 2.28996 |
| **mean ± std** | **3.73838 ± 0.00746** | 0.26162 ± 0.00201 | 0.45695 ± 0.00110 | 2.29069 ± 0.00457 |

## 4. Reference-протокол на `qwen4`

Протокол (подтверждён по metrics.json всех прогонов): lr=3e-4, grad_clip=1.0,
warmup=101, wd=0.1, eval_batches=8, steps=2000, batch=16, seq=64, dropout=0,
diagnostics_every=200, Release AVX2, 4 потока, `git_commit=bff3e30…`.
Запуск: `run_stage.ps1 -Preset qwen4 -Base qwen4 -Seeds @(...) -Steps 2000 -Batch 16 -Dropout 0.0 -GradClip 1.0 -Lr 0.0003 -WeightDecay 0.1 -EvalBatches 8 -WarmupSteps 101`
(+ env `LLM_EMB_INIT=...94_a1_ppmi_sweep\emb_init_rms2.bin`; для `_ema` также
`LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0 LLM_SELF_DISTILL=0`).

Скрининг на 2 сидах (1234–1235) дал улучшение на обоих сидах по обоим вариантам
(Δ −0.029…−0.035), порог добора (≤ −0.005) пройден → добор сидов 1236–1238 и
fullval на все 5 сидов. Два обучения шли параллельно на 4 ядрах (поэтому
elapsed ~1650–1700 с/сид против ~957 с в одиночном референсе — время не является
свойством модели).

### Per-seed: val loss (2000 шагов)

| seed | ref qwen4 | q4_ppmi | Δ к ref | q4_ppmi_ema | Δ к ref | EMA gain (θ→θ̄) |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.63291 | 3.60284 | −0.03007 | 3.59783 | −0.03508 | 0.00501 |
| 1235 | 3.60615 | 3.57725 | −0.02890 | 3.57706 | −0.02909 | 0.00019 |
| 1236 | 3.61310 | 3.59196 | −0.02114 | 3.59195 | −0.02115 | 0.00001 |
| 1237 | 3.62730 | 3.58673 | −0.04057 | 3.58172 | −0.04558 | 0.00502 |
| 1238 | 3.61257 | 3.60423 | −0.00834 | 3.60343 | −0.00914 | 0.00079 |
| **mean ± std** | **3.61841 ± 0.01120** | **3.59260 ± 0.01130** | **−0.02580** | **3.59040 ± 0.01096** | **−0.02801** | **0.00220** |

Оба варианта лучше ref qwen4 на **5/5 сидов** (val).

### Per-seed: fullval loss (eval_checkpoint, 44 батча)

| seed | ref qwen4 | q4_ppmi | Δ к ref | q4_ppmi_ema | Δ к ref |
|---:|---:|---:|---:|---:|---:|
| 1234 | 3.72987 | 3.69602 | −0.03385 | 3.69074 | −0.03913 |
| 1235 | 3.73415 | 3.68510 | −0.04905 | 3.68427 | −0.04988 |
| 1236 | 3.74124 | 3.69006 | −0.05117 | 3.68715 | −0.05408 |
| 1237 | 3.74945 | 3.70013 | −0.04932 | 3.69544 | −0.05401 |
| 1238 | 3.73718 | 3.67683 | −0.06035 | 3.67535 | −0.06183 |
| **mean ± std** | **3.73838 ± 0.00746** | **3.68963 ± 0.00916** | **−0.04875** | **3.68659 ± 0.00754** | **−0.05179** |

Оба варианта лучше ref на **5/5 сидов** и по fullval (Δ fullval даже больше, чем
Δ val).

### Метрики (mean по 5 сидам)

| вариант | val loss | val acc | val top-5 | val MRR | val BPB | val ECE | fullval loss | fullval acc | fullval top-5 | fullval BPB | сек/сид* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ref qwen4 | 3.61841 | 0.2831 | 0.4741 | 0.3790 | 2.2090 | 0.02244 | 3.73838 | 0.2616 | 0.4570 | 2.2907 | 957 |
| **104_q4_ppmi** | **3.59260** | 0.2876 | 0.4764 | 0.3835 | 2.1932 | 0.02409 | **3.68963** | 0.2670 | 0.4636 | 2.2608 | 1667.6* |
| **104_q4_ppmi_ema** | **3.59040** | 0.2885 | 0.4759 | 0.3838 | 2.1919 | 0.02084 | **3.68659** | 0.2670 | 0.4637 | 2.2590 | 1678.7* |

\* время при 2 параллельных прогонах на 4 ядрах (не сравнивать с 957 с референса).

Δ к `gemma3` (ref 3.58861 ± 0.00980): ref qwen4 +0.02980; `q4_ppmi` +0.00399;
`q4_ppmi_ema` +0.00179 — оба варианта практически догоняют (в пределах
погрешности) gemma3, который был на 0.03 лучше.

## 5. Выводы

- **PPMI-init (70) переносится на `qwen4` (untied + HC/PLE/MoE/GDN):**
  val 3.59260 ± 0.01130 (Δ −0.02580, 5/5 сидов лучше), fullval
  3.68963 ± 0.00916 (Δ −0.04875, 5/5). Эффект того же порядка/больше, чем на
  Tessera (−0.011…−0.031) и заметно сильнее, чем на qwen35/gemma4.
  Untied `lm_head` получает ту же PPMI-матрицу (проверено тестом и smoke).
- **EMA (67) поверх PPMI на qwen4 — слабоположительный, но меньше, чем на
  Tessera/gemma3:** `q4_ppmi_ema` val 3.59040 ± 0.01096 (Δ к ref −0.02801,
  5/5; Δ к `q4_ppmi` −0.00220), fullval 3.68659 ± 0.00754 (Δ к ref −0.05179,
  Δ к `q4_ppmi` −0.00304). Внутри одного прогона EMA-усреднение θ̄ лучше θ на
  всех 5 сидах, но gain разный: 0.00501 / 0.00019 / 0.00001 / 0.00502 / 0.00079
  (медиана ~0.0008). В отличие от qwen35/gemma4, где EMA вредил (+0.005…+0.009),
  на qwen4 он не вредит и слегка помогает; основной вклад — PPMI-init.
- **`qwen4` догоняет `gemma3`:** 3.59040 (PPMI+EMA) vs 3.58861 (gemma3),
  разрыв +0.0018 (было +0.0298) — статистически паритет; PPMI без EMA +0.0040.
  Оба варианта лучше прежнего лучшего qwen4-результата и входят в число
  лучших результатов при бюджете ~1.54M на reference-протоколе.
- **Рекомендация:** для `qwen4` включать `LLM_EMB_INIT=<...>/emb_init_rms2.bin`;
  `LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0` — опционально (плюс небольшой,
  ~−0.002 val / −0.003 fullval; цена — хранение копии весов). Проверить на
  других lr/бюджетах (напр. lr=1e-3, 4000 шагов) отдельно, т.к. на Tessera
  выигрыш PPMI/EMA зависит от lr/длины.

## 6. Отклонения / проблемы

- Обязательные `104_q4_ppmi`, `104_q4_ppmi_ema` (2 сида → добор 5 сидов +
  fullval) выполнены полностью. Опциональный `104_q4_ema` (EMA без PPMI) не
  запускался: 4 ядра заняты, добор 5 сидов приоритетен; вклад EMA отделён
  внутри `q4_ppmi_ema` парой `val_loss_theta`/`val_loss_ema` (`ema.val_gain`).
- Правки в `tests/test_emb_init.cpp` (пресет qwen4 вместо отсутствующего на main
  `tessera_4l_wide_hd64_untied`, версия чекпоинта 24 вместо 22) — технические,
  не меняют проверяемую семантику PPMI/untied/blend.
- `experiment.json` обоих экспериментов после добора вручную дополнены
  полным списком сидов 1234–1238 и env-блоками (run_stage при доборе перезаписал
  бы `seeds` только на 1236–1238); `protocol` сохранён из run_stage.
- Время: 2 параллельных обучения на 4 ядрах — ~28 мин/сид (скрининг 2×2 сида
  ~28 мин на сид, добор 3×2 сида ~84 мин); это артефакт параллельного запуска,
  не регрессия кода (без env smoke и тесты не замедлились).
- `results/reference_5seeds/`, `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md`
  не менялись; коммитов нет; ветка одна — `mech/104-tail2-qwen4-transfer`.

## 7. Файлы

- Отчёт: `results/tessera_progress/104_tail2_qwen4_transfer/experiment.md`
- Сводка: `summary_analysis.json` (скрипт `analyze.py`), `smoke_summary.log`.
- Сборки/тесты: `build_debug.log`, `build_release.log`, `build_inc.log`,
  `test_{model,train,qwen4}.log`, `test_*_debug.log`, `run_smokes.ps1`, `smoke/`.
- Прогоны:
  - `104_q4_ppmi/seed_1234..1238/` + `experiment.json` (скрининг `run_stage_screen_ppmi.log`, добор `run_stage_five_ppmi.log`);
  - `104_q4_ppmi_ema/seed_1234..1238/` + `experiment.json` (`run_stage_screen_ppmi_ema.log`, `run_stage_five_ppmi_ema.log`);
  - stage-логи: `results/tessera_progress/stage_104_q4_ppmi.log`, `stage_104_q4_ppmi_ema.log`.
- Fullval: `fullval_ref/seed_*.json` (ref qwen4), `fullval_ppmi/seed_*.json`,
  `fullval_ppmi_ema/seed_*.json`; скрипты `run_fullval_ref.ps1`, `run_fullval.ps1`.
