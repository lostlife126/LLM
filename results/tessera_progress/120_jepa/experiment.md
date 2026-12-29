# 120_jepa: JEPA aux-loss на оригинальных gemma4 и qwen4

## Итог кратко

JEPA aux-loss (EMA-учитель + MLP-предиктор + cosine + VICReg) реализован как
env-gated механизм (`LLM_JEPA=1`, по умолчанию выключен). На reference-протоколе
TinyShakespeare (2000 шагов, batch 16, seq 64, lr=3e-4, grad_clip=1, warmup=101,
wd=0.1, eval_batches=8, Release AVX2, 4 потока) **пользы не показал**:

- `gemma4`, `120_jepa_g4_l01` (λ=0.1, K=1, DIM=64, VICReg=1, β=0.995):
  - seed 1234: 4.03674 vs ref 4.02768 (**+0.00906**, хуже);
  - seed 1235: 4.01766 vs ref 4.03170 (**−0.01404**, лучше);
  - mean±std (2 сида): **4.02720 ± 0.00954** vs ref2 4.02969 (Δ mean −0.00249),
    но знак Δ разный, критерий «лучше на обоих сидах / Δ mean ≤ −0.005» не выполнен.
- `qwen4`, `120_jepa_q4_l01` (те же env):
  - seed 1234: 3.63786 vs ref 3.63291 (**+0.00495**, хуже);
  - seed 1235: 3.60953 vs ref 3.60615 (**+0.00338**, хуже);
  - mean±std (2 сида): **3.62369 ± 0.01416** vs ref2 3.61953 (Δ mean **+0.00416**).

Добор до 5 сидов и fullval **не выполнялся**: ни один вариант не лучше ref на обоих
сидах и Δ mean не ≤ −0.005. Вариант B (маскированный блок) и sweep λ=0.5/K=2 не
запускались: базовый вариант A сигнала не дал, а один прогон qwen4 с JEPA занял
~30–43 мин/сид (учитель — второй полный forward).

## Дизайн JEPA

### Формула

Для батча `(B, S)` и `h_t` — финальное скрытое состояние (вход `lm_head`, после
final norm / HC-mixer):

- студент: `h = Model(θ)` (строится граф); срез `h_{0..S-K-1}`;
- учитель: `z = stopgrad(Node(θ̄))`; срез `h̄_{K..S-1}` (без графа, без dropout);
- предиктор: `p_t = W2 · SiLU(W1 · h_t + b1) + b2` (MLP `D → DIM → D`, bias);
- инвариантность: `L_inv = 1 − mean_t cos(p_t, z_t)` (L2-нормировка по строкам,
  eps=1e-8);
- анти-коллапс VICReg на **предсказаниях** `p` (градиент идёт в предиктор и
  студента):
  - `L_var = mean_j max(0, 1 − std_j(p))`, `std_j` по всем `B·(S−K)` строкам
    (biased variance, eps=1e-4);
  - `L_cov = sum_{i≠j} Cov(p)_{ij}^2 / D` (off-diagonal, маска `1−I`);
  - `L_vic = L_var + L_cov`;
- итог: `L = CE(θ) + λ · (L_inv + VICReg · L_vic)`.

### Учитель (EMA)

- Собственный EMA-учитель: `θ̄ ← β·θ̄ + (1−β)·θ` после каждого шага оптимизатора,
  `β = LLM_JEPA_EMA_BETA` (default/в экспериментах 0.995), init `θ̄ = θ_0`.
- На шаге: веса студента сохраняются в буфер, в модель временно копируются `θ̄`,
  делается `model->forward(...)` под `NoGradGuard` **вне** `TrainingScope`
  (dropout/RNG выключены), извлекается `h̄` (`hidden_out`), затем веса студента
  восстанавливаются. Градиент в учителя не течёт.
- `LLM_EMA=1` с JEPA не комбинируется (явная проверка); финальная модель и
  чекпоинт — веса студента `θ`, а не `θ̄`.

### Параметры и чекпоинт

- Предиктор живёт **в trainer** как отдельные `nn::Linear` (`jepa_fc1/fc2`),
  его параметры добавляются в `optimizer.parameters()` (обучаются тем же AdamW),
  но **не** входят в `Model::parameters()`, `parameter_count()`, чекпоинт и
  `kVersion` (формат v24 не менялся).
- Инициализация предиктора — отдельный `Rng(seed ^ 0x9e3779b97f4a7c15)`; порядок
  батчей/основной RNG не сдвигаются.
- Параметров предиктора: gemma4 (D=64, DIM=64) — **8 320**; qwen4 (D=128,
  DIM=64) — **16 576**; `parameter_count` модели не изменился.
- Имена параметров: `jepa.predictor.fc1.{weight,bias}`,
  `jepa.predictor.fc2.{weight,bias}` (в градиентной аналитике попадают в группу
  `other`, слой −1).

### Env-параметры

| env | смысл | default |
|---|---|---|
| `LLM_JEPA` | 1 — включить механизм | 0 (off) |
| `LLM_JEPA_LAMBDA` | λ (при 0 — бит-в-бит как off) | 0.1 |
| `LLM_JEPA_K` | сдвиг целевой позиции `t+K` | 1 |
| `LLM_JEPA_DIM` | скрытый размер MLP-предиктора | 64 |
| `LLM_JEPA_VICREG` | вес `L_var+L_cov` (0 — выключить) | 1.0 |
| `LLM_JEPA_EMA_BETA` | β EMA-учителя | 0.995 |
| `LLM_JEPA_START` | 0-based шаг старта JEPA-лосса | 0 |

При `LLM_JEPA=0` или `LLM_JEPA_LAMBDA=0` предиктор не создаётся, учитель не
считается, оптимизатор/граф/чекпоинт не меняются (проверено тестом).

### Изменённые файлы

- `src/nn/model.h`, `src/nn/model.cpp` — опциональный `hidden_out` у
  `Model::forward/loss` (финальное скрытое состояние; поведение без него не
  меняется).
- `src/train/trainer.h`, `src/train/trainer.cpp` — поля `TrainConfig`/`TrainReport`
  для JEPA, предиктор, EMA-учитель, JEPA-лосс, диагностика; запрет комбинации с
  `LLM_EMA` и resume (снимок resume не хранит предиктор/учителя).
- `apps/train.cpp` — парсинг env и блок `jepa` в `metrics.json`.
- `tests/test_jepa.cpp` — тесты JEPA; `CMakeLists.txt` — файл и suite `Jepa`.
- Оригинальные пресеты `gemma4`/`qwen4` и `kVersion` не менялись; коммиты не
  делались.

## Сборка, тесты, smoke

- **Clean Debug** (`out/build/msvc`, `--clean-first`, цель `train llm_tests`):
  exit 0, лог `build_debug_clean.log`.
  - `llm_tests Jepa`: 3/3 OK; `Model`: 50/50 OK; `Train`: 50/50 OK;
    `Qwen4`: 22/22 OK (логи `test_*_dbg.log`).
- **Clean Release AVX2**: из-за того что основной `out/build/msvc-release-avx2`
  использовался запущенными обучениями, чистая сборка выполнена в отдельном
  каталоге `out/build/msvc-release-avx2-clean` (Release, `/arch:AVX2`, Ninja):
  exit 0, лог `build_release_clean.log`.
  - `Jepa` 3/3 OK, `Model` 50/50 OK, `Train` 50/50 OK, `Qwen4` 22/22 OK (логи
    `test_*_rel_clean.log`).
  - В основном `out/build/msvc-release-avx2` собраны `train`/`llm_tests` (Release
    AVX2) для прогонов и smoke (логи `build_release_inc*.log`).
- **Тесты JEPA** (`tests/test_jepa.cpp`):
  1. `JepaDisabledAndZeroLambdaBitForBit` — off vs `jepa=1, lambda=0`: совпадение
     `train_loss`, `grad_norm`, final val и логитов бит-в-бит; `jepa_steps=0`,
     predictor params=0, `parameter_count` модели не меняется.
  2. `JepaTrainDeterministicFiniteAndCheckpoint` — два прогона с одинаковым seed
     бит-в-бит по loss/grad/JEPA; все JEPA-компоненты конечны и неотрицательны;
     predictor params = 280 для d=16/dim=8; чекпоинт читается как v24,
     `parameter_count` не меняется, forward после roundtrip совпадает.
  3. `JepaTeacherStopGradAndGradientFlow` — учитель под `NoGradGuard` не имеет
     `requires_grad`/узла, его значения не меняются после backward; градиенты
     конечны и текут в предиктор и параметры модели; cosine-loss конечен и ≥ 0.
- **Smoke 2 шага** (`results/tessera_progress/120_jepa/smoke/`):
  - gemma4 off exit=0, jepa (`λ=0.1,K=1,DIM=64,VICReg=1,β=0.995`) exit=0; в
    metrics есть блок `jepa` (`steps=2`, `predictor_parameters=8320`, loss
    finite, inv≈1, var≈0.47, cov≈0.13).
  - qwen4 off exit=0, jepa exit=0; `predictor_parameters=16576`, блок `jepa`
    присутствует, loss finite.
  - Отдельный smoke λ=0 / off подтверждён тестом бит-в-бит.

## Результаты

Reference-протокол: TinyShakespeare, `data/shakespeare-1024.bpe`, 2000 шагов,
batch 16, seq 64, dropout 0, eval_batches=8, lr=3e-4, grad_clip=1, warmup=101,
wd=0.1, Release AVX2, 4 потока, seed 1234/1235. Время — из `runtime.seconds`
(включая второй forward учителя).

### gemma4 (`120_jepa_g4_l01`)

| run | seed | val loss | Δ к ref | acc | top5 | BPB | time, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| ref | 1234 | 4.02768 | — | 23.70% | 41.93% | 2.4588 | 303.0 |
| JEPA λ=0.1 | 1234 | 4.03674 | **+0.00906** | 23.43% | 41.70% | 2.4643 | 1059.7 |
| ref | 1235 | 4.03170 | — | 23.30% | 41.63% | 2.4613 | 298.8 |
| JEPA λ=0.1 | 1235 | 4.01766 | **−0.01404** | 23.16% | 42.04% | 2.4527 | 859.8 |
| **2-seed mean±std** | | **4.02720 ± 0.00954** | **−0.00249 vs ref2 4.02969** | 23.29% ± 0.13 | 41.87% ± 0.17 | 2.4585 ± 0.0058 | 959.7 |
| ref 5 seeds | | 4.03292 ± 0.02311 | — | — | — | — | — |

Диагностика JEPA (среднее по 2 сидам): `loss_mean 1.425`, `loss_final 1.292`,
`invariance_mean 0.9960`, `variance_mean 0.293` (final 0.161),
`covariance_mean 0.136`. То есть cosine-выравнивание почти не растёт
(cos≈0.004), а variance предсказаний падает к 0.16 при цели 1 — признак
частичного коллапса/недостаточной анти-коллапс-регуляризации при λ=0.1.

### qwen4 (`120_jepa_q4_l01`)

| run | seed | val loss | Δ к ref | acc | top5 | BPB | time, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| ref | 1234 | 3.63291 | — | 28.41% | 47.17% | 2.2178 | 942.9 |
| JEPA λ=0.1 | 1234 | 3.63786 | **+0.00495** | 28.21% | 47.12% | 2.2208 | 2575.8 |
| ref | 1235 | 3.60615 | — | 28.52% | 47.42% | 2.2015 | 952.2 |
| JEPA λ=0.1 | 1235 | 3.60953 | **+0.00338** | 28.42% | 47.02% | 2.2035 | 1818.7 |
| **2-seed mean±std** | | **3.62369 ± 0.01416** | **+0.00416 vs ref2 3.61953** | 28.32% ± 0.11 | 47.07% ± 0.05 | 2.2122 ± 0.0086 | 2197.3 |
| ref 5 seeds | | 3.61841 ± 0.01120 | — | — | — | — | — |

Диагностика JEPA (среднее по 2 сидам): `loss_mean 1.580`, `loss_final 1.533`,
`invariance_mean 0.9986`, `variance_mean 0.446` (final 0.388),
`covariance_mean 0.135`. Аналогично: выравнивание слабое, variance ниже цели.

### Что с масштабом λ / коллапсом

- При λ=0.1 JEPA добавляет к оптимизируемой цели ≈ `0.1 · 1.3–1.5 ≈ 0.13–0.15`
  (в начале ~0.16, к концу ~0.13–0.15), то есть влияние на градиенты заметное,
  но положительного эффекта на CE/val нет.
- VICReg на предсказаниях с весом 1 не удерживает variance около 1
  (`L_var` остаётся ~0.15–0.45): анти-коллапс-часть, вероятно, нужно усиливать
  (например, ×5–25 как в VICReg) либо применять к студенческим `h_t` до
  предиктора; в текущем виде цель JEPA конкурирует с CE и не улучшает LM.
- Учитель — второй полный forward: накладные расходы ~3.1× на gemma4
  (960 vs 300 с) и ~2.3× на qwen4 (2197 vs 950 с) при 2 параллельных/последовательных
  прогонах; это делает JEPA дорогим для скрининга.

## Выводы и рекомендации

1. На оригинальных `gemma4` и `qwen4` JEPA aux-loss в конфигурации
   λ=0.1, K=1, DIM=64, VICReg=1, β=0.995 **не улучшает** качество LM:
   gemma4 — смешанный/нулевой эффект, qwen4 — стабильно хуже ref на обоих сидах.
2. Комбинировать с PPMI/EMA/self-distill или переносить на `gemma4-lab` по
   текущим данным **не рекомендуется** без пересмотра анти-коллапс-части
   (усиление VICReg, нормализация/детерминированный whitening, иной масштаб λ)
   и без дешёвого teacher-forward (например, кэш/разреженный учитель).
3. Полные 5-сидовые прогоны/fullval не оправданы: критерий добора не достигнут.
4. Если продолжать: сначала проверить на gemma4 усиленный VICReg (25) или
   VICReg на `h_t`/целевых латентах с λ sweep; только при появлении
   отрицательной Δ на обоих сидах — 5 сидов и fullval.

## Отклонения/проблемы

- `LLM_JEPA=1` несовместим с `LLM_EMA=1` и с resume из существующего `*.resume`
  (явные `LLM_CHECK`); это сделано, чтобы финальная модель оставалась студентом
  `θ`, а не `θ̄`, и чтобы не терять предиктор/EMA-учителя при возобновлении.
- Предиктор — training-only в trainer: в `Model::parameters()`/чекпоинт/`kVersion`
  не входит; при возобновлении из `*.resume` его пришлось бы сериализовать
  отдельно — поэтому resume с JEPA запрещён.
- `loss_value` в `train_loss`/metrics — это **суммарная** цель `CE + λ·L_jepa`,
  тогда как `validation_final` — чистая CE. Для сравнения с ref использована
  `validation_final`.
- Clean Release AVX2 проверен в отдельном каталоге
  `out/build/msvc-release-avx2-clean`, т.к. основной release-каталог был занят
  запущенными обучениями; код и флаги идентичны (Release, `/arch:AVX2`).
- Вариант B (masked JEPA) и sweep λ=0.5/K=2 не реализованы/не запускались из-за
  отсутствия положительного сигнала у варианта A и времени (qwen4 ~30–43 мин/сид).
- Все артефакты: `results/tessera_progress/120_jepa/` (логи сборок/тестов/smoke,
  `summary_all.json`, `summarize.py`, `make_summary.py`),
  `results/tessera_progress/120_jepa_g4_l01/`,
  `results/tessera_progress/120_jepa_q4_l01/`, `stage_120_jepa_*.log`.
