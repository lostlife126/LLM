# 65_kfac_natural_gradient — точный блочный Gauss–Newton / K-FAC для линейных слоёв

## Гипотеза

База `28_4l` (`tessera_4l_wide_hd64`, 1 536 132 параметра, 2000 шагов
AdamW) имеет реальное переобучение (overfit gap 0.32–0.49, best step
1800–2000) и доминирование хвоста в loss. Предшественник
`58_natural_gradient` с эвристическим Muon-подобным прекондиционером дал
слабый позитив (3.38297 ± 0.01774 против 3.39141 ± 0.00550), но с высокой
дисперсией. Здесь проверяется строгий апгрейд: точная геометрия Фишера
(K-FAC / блочный Gauss–Newton) для внутренних линейных матриц — факторы
`A = E[x xᵀ]` и `G = E[δ δᵀ]`, естественный шаг
`ΔW = −η · A⁻¹ (∇_W L) G⁻¹` с демпфированием.

Гипотеза: при том же бюджете 2000 шагов и тех же lr/clip/wd K-FAC ускорит
оптимизацию (train/val loss на 400–800 шагах ниже базы) и не ухудшит
финальный val loss. Отдельно контролируется переобучение: ускорение
оптимизации при фиксированном бюджете может увеличить gap.

Prior-art: natural gradient — Amari, 1998; K-FAC — Martens & Grosse, 2015;
Kronecker-factored curvature / Shampoo — Gupta et al., 2018; для головы в
logits-пространстве — mirror descent (KL-брегманова геометрия
категориальных семейств). В этой работе K-FAC реализован для 28 внутренних
линейных матриц (attention Q/K/V/O + SwiGLU gate/up/down, 1 402 368
параметров); tied token-embedding/голова и 1D-параметры остаются на AdamW
(mirror descent для головы не включался, см. «Отклонения»).

## Конфигурация

- Preset: `tessera_4l_wide_hd64`, `ModelConfig` и чекпоинт `kVersion=22`
  не менялись; параметров **1 536 132**.
- Override обучения: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
  `weight_decay=0.1` — как у `28_4l`.
- Env K-FAC (выставлены в PowerShell перед `run_stage.ps1`, унаследованы
  `train.exe`; значения также в `experiment.json` и `metrics.json`):
  - `LLM_KFAC=1` — включение (по умолчанию выключено);
  - `LLM_KFAC_LR=1.0` — множитель к расписанию: `lr_kfac = lr_schedule × 1.0`;
  - `LLM_KFAC_DAMPING=0.05` — относительный демпфинг
    `(S + 0.05 · mean(diag(S)) · I)⁻¹`;
  - `LLM_KFAC_EMA=0.9` — EMA факторов A, G по обновлениям;
  - `LLM_KFAC_MOMENTUM=0.9` — импульс на естественном направлении;
  - `LLM_KFAC_FACTOR_EVERY=10` — обновление факторов раз в 10 шагов
    (шаги 0,10,…,1990; 200 обновлений × 28 матриц = 5600);
  - `LLM_KFAC_INVERSE_EVERY=50` — пересчёт демпфированных обратных раз в
    50 шагов (40 раз × 28 = 1120);
  - `LLM_KFAC_MAX_UPDATE=8.0` — клэмп элемента нормированного направления
    в единицах RMS;
  - `LLM_KFAC_NORMALIZE=1` — нормировка направления на RMS=1 перед шагом.
- База: `28_budget_4l_wide_hd64` (1234–1235: **3.39141 ± 0.00550**;
  1234=3.39530, 1235=3.38752).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока. Сиды скрининга: 1234, 1235.

## Реализация

- `src/autograd/ops.h/.cpp`: необязательный observer `matmul` (`nullptr` по
  умолчанию; при выключенном K-FAC и в инференсе стоимость/поведение не
  меняются). Ловит вход `x` и узел выхода линейного слоя по указателю узла
  веса, не меняя `model.cpp`.
- `src/autograd/node.h/.cpp`: необязательный observer градиентов
  промежуточных узлов в `Var::backward()` (вызывается до `clear_grad`).
  Нужен для съёма `δ = dL/dy` выходов линейных слоёв, поскольку градиенты
  нелистовых узлов очищаются в конце backward.
- `src/train/kfac.h/.cpp`: `KfacPreconditioner`.
  - Выбирает 28 матриц по именам: `block.*.attention.{query,key,value,output}.weight`
    и `block.*.mlp.{gate,up,down}.weight`; проверяет shape `(n×m)`.
  - На шаге обновления факторов снимает для каждой матрицы плотный `x`
    (`rows = batch·seq`) и `δ`; считает батч-факторы
    `A_b = XᵀX/rows` (`n×n`), `G_b = ΔᵀΔ/rows` (`m×m`) через `ops::gemm`
    (attention — 128×128, gate/up — A 128×128 / G 657×657, down —
    A 657×657 / G 128×128).
  - EMA факторов: `A ← 0.9·A + 0.1·A_b`, `G ← 0.9·G + 0.1·G_b`
    (первое обновление — точное); симметризация после EMA.
  - Периодически (`inverse_every=50`) — обратные с относительным
    демпфингом: `(A + 0.05·mean(diag(A))·I)⁻¹` и
    `(G + 0.05·mean(diag(G))·I)⁻¹`; Холецкий в double с jitter-фолбэком,
    `A⁻¹ = L⁻ᵀL⁻¹`; результат симметричный. Относительный демпфинг делает
    шаг инвариантным к общему масштабу факторов.
  - На каждом шаге для выбранной матрицы: `D = P_A · g · P_G`
    (row-layout `n×m`, `g = ∇_W L` после клипа); импульс
    `m ← 0.9m + 0.1D`, bias-correction по номеру шага; нормировка
    `D_hat / RMS(D_hat)` на RMS=1, клэмп ±8; шаг
    `w ← w − lr_kfac · clamped`, `lr_kfac = lr_schedule · lr_scale`;
    decoupled weight decay — по `lr_schedule`, как в AdamW.
  - Остальные параметры (token_embedding/tied head, нормы, biases) —
    обычный AdamW; выбранные 28 матриц в AdamW не обновляются (их AdamW-
    моменты не ведутся), fallback на AdamW при неготовности/ошибке.
  - NaN-безопасность: проверки конечности `x`/`δ`/факторов/направления,
    при нулевом/невалидном градиенте или неудаче Холецкого — fallback на
    AdamW, без порчи веса; счётчик `fallback_events`.
- `src/train/optimizer.h/.cpp`: `AdamW::set_kfac(KfacPreconditioner*)`;
  при `nullptr` цикл обновления AdamW бит-в-бит прежний; при K-FAC
  вызываются `prepare(step)` и `apply_parameter(...)` только для выбранных
  параметров. `update_ratios` заполняются и для K-FAC-матриц.
- `src/train/trainer.h/.cpp`: `TrainConfig.kfac`, `TrainReport.kfac_stats`;
  `begin_forward`/`end_forward` вокруг `model->loss`, `begin_backward`/
  `end_backward` вокруг `loss.backward()`; resume с включённым K-FAC —
  явный отказ (`LLM_CHECK`: снимок не хранит факторы A/G и моменты K-FAC)
  и снимок resume не пишется; чекпоинт модели v22 сохраняется как раньше.
- `apps/train.cpp`: чтение env, stdout-строка `kfac: ...`, блок `kfac`
  в `metrics.json` (конфиг + диагностика).
- `tests/test_train.cpp`: 5 новых тестов (`KfacMatchesAnalyticNaturalGradient`,
  `KfacDampedInverseIsSymmetricPositiveDefinite`,
  `KfacDisabledMatchesAdamWBitForBit`,
  `KfacZeroGradientFallsBackWithoutNaN`,
  `KfacTrainWorksDeterministicAndCheckpointRoundtrip`).
- `CMakeLists.txt`: добавлен `src/train/kfac.cpp`.

### Диагностика K-FAC

- Матриц: 28 (1 402 368 параметров); `factor_updates=5600`,
  `inverse_updates=1120`, `applied_updates=56000`, `fallback_events=0` на
  обоих сидах.
- `natural_rms` (RMS `D = A⁻¹ g G⁻¹` до нормировки): 1.513e6 / 1.648e6
  (max 1.547e7 / 1.792e7) — масштаб кривизны; нормировка делает шаг
  сопоставимым с AdamW.
- Отношение нормы K-FAC-шага к гипотетическому AdamW-шагу на том же
  градиенте: mean **4.63 / 4.70**, max 71.6 / 136.7. Средний `update_ratio`
  по всем параметрам: 0.003178 / 0.003177 против 0.00226 / 0.00229 у базы
  (~1.4×, как у 58).
- Накладные расходы K-FAC: **216.1 с / 191.1 с** (optimizer time
  219.5 / 194.0 с против 17.3 / 11.7 с у базы); всего 760.1 / 737.8 с
  против ~638 с в среднем у базы (+~17%). Основная цена — GEMM факторов
  (657×657) 200 раз и Холецкий-инверсии 40 раз.
- NaN/взрывов нет: `grad_norm_max` 3.196 / 3.288, `clip=0`, потери и
  градиенты конечны; `fallback_events=0`.

## Тесты, сборки, smoke

- Новые тесты:
  - `Train.KfacMatchesAnalyticNaturalGradient`: игрушечная линейная задача
    `y = XW` (2×2, rows=4), точный аналитический шаг
    `A⁻¹ g G⁻¹` для `damping=0` и `damping=0.25` — совпадение < 1e-5;
    проверены счётчики `factor/inverse/applied=1`, `fallback=0`.
  - `Train.KfacDampedInverseIsSymmetricPositiveDefinite`: симметрия,
    SPD и `S_d · S_d⁻¹ ≈ I` для 3×3 SPD.
  - `Train.KfacDisabledMatchesAdamWBitForBit`: шаг AdamW с выключенным
    K-FAC бит-в-бит совпадает с AdamW без K-FAC.
  - `Train.KfacZeroGradientFallsBackWithoutNaN`: нулевой вход → A=0 →
    fallback, веса конечны, `applied_updates=0`.
  - `Train.KfacTrainWorksDeterministicAndCheckpointRoundtrip`: 30 шагов на
    тестовой модели с включённым K-FAC: loss конечен и падает, счётчики
    K-FAC ненулевые, fallback=0, два прогона с одним seed бит-в-бит
    совпадают, save/load чекпоинта v22 и логиты после roundtrip совпадают.
- Clean Debug (`out\build\msvc`, `--target clean`, затем сборка
  `llm_tests`): `Model` **44/44**, `Train` **49/49**.
- Clean Release AVX2 (`out\build\msvc-release-avx2`, `--target clean`,
  полная сборка): успешно.
- Smoke (`tessera_4l_wide_hd64`, 2 шага, batch 4, `LLM_GRAD_CLIP=5`,
  `LLM_LR=0.0007`, все env K-FAC как выше):
  `exit=0`, `params=1536132`, `factor_updates=28`,
  `inverse_updates=28`, `applied_updates=56`, `fallback_events=0`,
  loss 6.9688 → 6.9284, val 6.9392; строка `kfac:` и блок `kfac` в
  `metrics.json` присутствуют.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 65_kfac_natural_gradient -Preset
tessera_4l_wide_hd64 -Base tessera_4l_wide_hd64 -Parent
28_budget_4l_wide_hd64 -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`
с env `LLM_KFAC=1 LLM_KFAC_LR=1.0 LLM_KFAC_DAMPING=0.05 LLM_KFAC_EMA=0.9
LLM_KFAC_MOMENTUM=0.9 LLM_KFAC_FACTOR_EVERY=10 LLM_KFAC_INVERSE_EVERY=50
LLM_KFAC_MAX_UPDATE=8.0 LLM_KFAC_NORMALIZE=1`.

| seed | val loss (K-FAC) | `28_4l` | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm mean | update_ratio mean | clip | sec (metrics) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.47996 | 3.39530 | +0.08466 | 32.46 | 29.72% | 49.67% | 0.3973 | 2.1244 | 0.1924 | 1.5592 | 0.003178 | 0 | 760.1 |
| 1235 | 3.45832 | 3.38752 | +0.07080 | 31.76 | 30.11% | 50.01% | 0.4002 | 2.1112 | 0.1848 | 1.5583 | 0.003177 | 0 | 737.8 |
| **mean ± std** | **3.46914 ± 0.01530** | **3.39141 ± 0.00550** | **+0.07773** | 32.11 | 29.92% | 49.84% | 0.3987 | 2.1178 | 0.1886 | 1.5587 | 0.003178 | 0 | 749.0 |

### Валидация по шагам (loss) и переобучение

| seed | 400 | 800 | 1200 | 2000 | train_final | overfit gap | best_step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1234 K-FAC | 4.1316 | 3.6911 | 3.5129 | 3.4800 | 2.9033 | 0.5766 | 1600 |
| 1234 база | 4.1885 | 3.7374 | 3.5029 | 3.3953 | 3.0787 | 0.3166 | 2000 |
| 1235 K-FAC | 4.1119 | 3.6221 | 3.5158 | 3.4583 | 2.7321 | 0.7262 | 1800 |
| 1235 база | 4.1868 | 3.6790 | 3.5216 | 3.3875 | 2.8970 | 0.4910 | 1800 |

- На 400 и 800 шагах K-FAC заметно ниже базы по val loss на обоих сидах
  (−0.057…−0.075 на 400, −0.046…−0.057 на 800) — ускорение оптимизации
  подтверждено. К 1200 шагам кривые сходятся, а к 2000 K-FAC хуже на
  +0.071…+0.085.
- Train loss у K-FAC существенно ниже (2.90/2.73 против 3.08/2.90), но
  overfit gap вырос почти вдвое (0.58/0.73 против 0.32/0.49); лучший
  шаг сдвинулся на 1600/1800. Это согласуется с аудитом: K-FAC ускоряет
  не только обобщающую, но и запоминающую часть при фиксированном бюджете
  и dropout=0.
- Метрики качества (acc/top5/MRR/BPB) ухудшились согласованно с val loss;
  context gain немного ниже средней базы (0.1886 против 0.1976).
- `grad_norm_mean` ниже (1.559 против 1.714), `clip=0`.

### Диагностика K-FAC по сидам

| seed | factor_updates | inverse_updates | applied_updates | fallback | natural_rms mean/max | kfac/adamw mean/max | K-FAC sec | optimizer sec | total sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 5600 | 1120 | 56000 | 0 | 1.513e6 / 1.547e7 | 4.634 / 71.6 | 216.08 | 219.52 | 760.1 |
| 1235 | 5600 | 1120 | 56000 | 0 | 1.648e6 / 1.792e7 | 4.703 / 136.7 | 191.09 | 193.98 | 737.8 |

## Вывод

**Хуже**: mean val loss **3.46914 ± 0.01530** против **3.39141 ± 0.00550**
у `28_4l`, Δ **+0.07773** (+2.3% относительно базы), на обоих сидах
ухудшение (+0.0847 и +0.0708). Механизм работает корректно (не вырождается
в AdamW: `fallback=0`, `natural_rms`/`kfac_vs_adamw` ненулевые), и
подтверждает гипотезу ускорения оптимизации на ранних/средних шагах
(400–800), но при фиксированном бюджете 2000 шагов и dropout=0 ускорение
превращается в усиленное переобучение: train loss падает сильнее, gap растёт
с 0.32–0.49 до 0.58–0.73, финальный val хуже. Накладные расходы K-FAC
~+17% общего времени (в основном GEMM факторов 657×657 и Холецкий-инверсии).

Рекомендация: **5 сидов/fullval не запускать** в текущем виде. Если
развивать направление — снижать эффективную силу K-FAC во второй половине
обучения (lr-множитель/затухание, больший damping), сочетать с dropout/EMA
весов (`67`) или ограничить K-FAC подмножеством слоёв; отдельно проверить
более дешёвую периодичность фактор-обновлений/инверсий.

## Отклонения/упрощения

- K-FAC применён к 28 внутренним линейным матрицам (attention Q/K/V/O +
  FFN gate/up/down, 1 402 368 параметров), как и preconditioner в `58`;
  tied token-embedding/lm_head (1024×128) и 1D-параметры остаются на AdamW.
  Mirror descent для головы в logits-пространстве не реализовывался:
  tied-эмбеддинг одновременно является таблицей входов и головой, и его
  отдельный K-FAC/зеркальный шаг смешал бы две геометрии; это оставлено
  как возможное расширение.
- Факторы обновляются EMA не каждый шаг, а раз в 10 шагов
  (`LLM_KFAC_FACTOR_EVERY=10`), обратные — раз в 50; это компромисс по
  времени (в отчёте измерены накладные расходы).
- Направление нормируется на RMS=1 (и клэмпится ±8) перед шагом с
  `lr_kfac = lr_schedule · 1.0`; это убирает произвольный масштаб кривизны
  и делает шаг сопоставимым с AdamW (`update_ratio` ~1.4× базы), сохраняя
  направление естественного градиента. В юнит-тесте точного совпадения с
  аналитикой нормировка отключена (`normalize_update=false`).
- Resume с включённым K-FAC не поддерживается (явный отказ; снимок resume
  не пишется), чекпоинт модели остаётся v22 и не меняется.
- Изменения не закоммичены; все артефакты оставлены в рабочем дереве ветки
  `mech/65-kfac-natural-gradient`.

## Артефакты

- `results/tessera_progress/65_kfac_natural_gradient/experiment.json`,
  `seed_1234/`, `seed_1235/` (`train.log`, чекпоинты, `*.metrics.json`,
  `*.history.csv`, `*.validation.csv`, `*.layers.csv`),
  `results/tessera_progress/stage_65_kfac_natural_gradient.log`.
- Код: `src/train/kfac.h`, `src/train/kfac.cpp`, правки
  `src/train/optimizer.*`, `src/train/trainer.*`, `src/autograd/node.*`,
  `src/autograd/ops.*`, `apps/train.cpp`, `tests/test_train.cpp`,
  `CMakeLists.txt`.
- Smoke: `out/build/smoke_struct/kfac.llmw*`, `kfac.log`.
