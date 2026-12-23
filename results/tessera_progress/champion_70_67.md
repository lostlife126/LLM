# Удачные изменения серии 65–86: `70_spectral_ppmi_init` и `67_polyak_ema_selfdistill`

Два независимых улучшения поверх `tessera_4l_wide_hd64` (`28_budget_4l_wide_hd64`):
оба бесплатны (0 новых параметров, инференс не меняется, формат чекпоинта `v22`
тот же самый), оба подтверждены на 5 сидах `1234–1238` и полной валидации
(`eval_batches=-1`).

## Сводка результатов (5 сидов, perm-seed — в таблицах ниже)

| конфиг | val (8 батчей) | Δ к `28_4l` | fullval | Δ |
|---|---:|---:|---:|---:|
| `28_4l` (baseline) | 3.39715 ± 0.00741 | — | 3.50542 ± 0.01000 | — |
| **`70_spectral_ppmi_init`** | **3.38015 ± 0.00583** | **−0.01699** (5/5, t=−3.27) | **3.49207 ± 0.01203** | **−0.01335** (4/5) |
| **`67_polyak_ema_selfdistill`** | **3.38764 ± 0.00892** | **−0.00950** (5/5, t=−11.75) | **3.49628 ± 0.01109** | **−0.00914** (5/5) |

`70` — новый чемпион. Оба — пост-хок-совместимые оси: `70` меняет только
инициализацию tied-эмбеддинга, `67` — способ получить финальные веса (EMA θ̄).

---

## 1. `70_spectral_ppmi_init` — спектральная инициализация tied-эмбеддинга

**Идея.** Tied-матрица `W_emb` (1024×128) используется и для входа (lookup строки
токена), и для выхода (`logits = h·w_tᵀ`). Вместо случайной инициализации —
инициализация из спектра корпуса: PPMI-матрица токенов (train-only), top-128
SVD, `W_emb = U·Σ^0.5`, масштаб до `RMS = init_std = 0.02`. Модель стартует в
правильной геометрии токенов; ранние шаги не тратятся на её переоткрытие.

**Построение (скрипт в `results/tessera_progress/70_spectral_ppmi_init/`):**
- `build_ppmi_init.py` — реплика токенизатора проекта (byte-level BPE,
  pre_tokenize llm-bpe; та же, что в `ctw_bench.py`); статистика **только по
  train-части** (411 394 токена; val 45 711 исключён);
- окно W=8 (симметричная ко-встречаемость), PPMI shift `k=1`, top-128 SVD,
  `p=0.5`, масштаб до RMS=0.02;
- артефакты: `emb_init_ppmi.bin` (524 288 байт = 1024×128 float32 LE
  row-major) и `emb_init_ppmi.json` (энергия top-128 = 0.6615, sv[0]=152.34,
  sv[127]=15.20, эффективный ранг 116.4, raw_rms 0.14395, scale 0.138937;
  217 строк ~0 — токены, не встречавшиеся в train; |cos| строк в среднем 0.0502).

**Код (ветка `mech/70-spectral-ppmi-init`, коммит `45112c1`):**
- `src/nn/emb_init.h/.cpp` — `load_emb_init_file` (точный размер
  `vocab*dim*4`, конечность значений → явная ошибка),
  `apply_emb_init_from_file` (проверяет `embedding_rank==0` и размер таблицы,
  считает статистику, перезаписывает `token_embedding_`);
- `src/nn/model.h/.cpp` — `token_embedding_values()` /
  `set_token_embedding_values()`; tied `lm_head` использует ту же матрицу;
- `apps/train.cpp` — env **`LLM_EMB_INIT=<path>`**: после создания модели
  применяет файл; блок `emb_init` в `metrics.json` (`enabled, path, format,
  vocab_size, dim, zero_rows, rms, rms_seed, mean_row_norm, min_row_norm,
  max_row_norm, cosine_with_seed, finite`); при выключенном env — ничего не
  происходит (init бит-в-бит baseline);
- `tests/test_emb_init.cpp`, `CMakeLists.txt`.

**Включение:** `LLM_EMB_INIT=<repo>\results\tessera_progress\70_spectral_ppmi_init\emb_init_ppmi.bin`
(пресет остаётся `tessera_4l_wide_hd64`, `params=1 536 132`, чекпоинт v22).

**Результаты:** см. выше + per-seed:

| seed | val 70 | val `28_4l` | Δ | fullval 70 | fullval `28_4l` | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 1234 | 3.37664 | 3.39530 | −0.01866 | 3.47610 | 3.51047 | −0.03437 |
| 1235 | 3.38370 | 3.38752 | −0.00382 | 3.49608 | 3.48972 | +0.00636 |
| 1236 | 3.38805 | 3.39431 | −0.00626 | 3.50143 | 3.51658 | −0.01515 |
| 1237 | 3.37911 | 3.40689 | −0.02778 | 3.50377 | 3.50640 | −0.00263 |
| 1238 | 3.37326 | 3.40171 | −0.02845 | 3.48297 | 3.50392 | −0.02095 |
| **mean ± std** | **3.38015 ± 0.00583** | 3.39715 ± 0.00741 | **−0.01699** | **3.49207 ± 0.01203** | 3.50542 ± 0.01000 | **−0.01335** |

- BPB 2.06351, acc 30.50%, top5 50.96%, MRR 0.40665 (база: 2.07388 / 30.31% / 50.59% / 0.40383);
- ранние шаги (валидация, среднее 2 сидов) значительно лучше: шаг 400 — −0.101,
  800 — −0.043, 1200 — −0.029;
- **caveats:** 217 train-невиданных токенов стартуют с ~нулевых строк; context
  gain слегка ниже (0.1830 против 0.1951); one-shot PPMI, перебор W/p/rank не делался.

**Тесты:** off-init бит-в-бит baseline; загрузка синтетического 1024×128
бит-в-бит + tied-путь/forward/backward/детерминизм; отказ при неверном
размере/NaN/отсутствии файла/несовпадении vocab; train-тест 25 шагов
(конечность, детерминизм, v22 roundtrip).

---

## 2. `67_polyak_ema_selfdistill` — EMA весов θ̄ (усреднение Поляка–Рупперта)

**Идея.** Классика стохастической аппроксимации (Ruppert 1988; Polyak &
Juditsky 1992): хвостовое среднее итератов асимптотически оптимально по
дисперсии. Практика: EMA весов `θ̄` и **финальная оценка по `θ̄`** вместо
последнего итерата. Аудит `28_4l` показал реальное переобучение (overfit gap
0.32–0.49, best val на шаге 1800–2000) — усреднение прямо лечит дисперсию
финальной точки.

**Механика (ветка `mech/67-polyak-ema-selfdistill`, коммит `0fc7efe`):**
- `θ̄ ← β_t·θ̄ + (1−β_t)·θ` по всем обучаемым параметрам; `θ̄ = θ₀` на старте;
  обновление после `optimizer.step` для `step >= ema_start`;
- warmup: `β_t = min(β, 1 − 1/(t+1))`, где `t` — номер обновления EMA с нуля
  (ранние шаги дают точное среднее итератов);
- **финальный val на `θ̄`**: промежуточные замеры 200–1800 — на `θ`, последняя
  запись `validation_history` (шаг 2000), `loss.validation_final` и
  quality-поля заменяются замером на `θ̄`;
- **чекпоинт** в конце при включённом EMA сохраняет `θ̄` (формат v22, те же
  тензоры); модель после `train()` остаётся на `θ̄`;
- env: **`LLM_EMA=1`**, `LLM_EMA_BETA=0.995`, `LLM_EMA_START=0`,
  `LLM_SELF_DISTILL=0` (ненулевой вес → явная ошибка: self-distill не
  реализован);
- диагностика: `metrics.json` → блок `ema` (`beta, start, updates,
  distance_l2/rms/rel, theta_norm, weight_norm, val_loss_theta, val_loss_ema,
  val_gain`), stdout-строка `ema: ...`; при выключенном EMA блок не пишется,
  артефакты бит-в-бит как раньше; resume с EMA явно отклоняется;
- файлы: `src/train/trainer.h/.cpp`, `apps/train.cpp`, `tests/test_ema.cpp`,
  `CMakeLists.txt`.

**Включение:** `LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0 LLM_SELF_DISTILL=0`
(пресет `tessera_4l_wide_hd64`, 1 536 132 параметра, v22).

**Результаты:**

| seed | val 67 | val `28_4l` | Δ | fullval 67 | fullval `28_4l` | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 1234 | 3.38634 | 3.39530 | −0.00896 | 3.50204 | 3.51047 | −0.00844 |
| 1235 | 3.37493 | 3.38752 | −0.01259 | 3.47727 | 3.48972 | −0.01246 |
| 1236 | 3.38563 | 3.39431 | −0.00868 | 3.50409 | 3.51658 | −0.01249 |
| 1237 | 3.39899 | 3.40689 | −0.00790 | 3.50230 | 3.50640 | −0.00410 |
| 1238 | 3.39233 | 3.40171 | −0.00938 | 3.49572 | 3.50392 | −0.00820 |
| **mean ± std** | **3.38764 ± 0.00892** | 3.39715 ± 0.00741 | **−0.00950** | **3.49628 ± 0.01109** | 3.50542 ± 0.01000 | **−0.00914** |

- BPB 2.06808, acc 30.57%, MRR 0.40567, top5 50.75%; `dist_rel` ≈ 1.4%
  (норма θ̄−θ мала — это «мягкая» поправка к финальной точке);
- **caveats:** self-distill KL не реализован; resume с EMA отклоняется;
  β=0.995 выбран одним значением (β=0.99/0.997 не проверялись).

**Тесты:** warmup/края; выключенный режим бит-в-бит (включая байты
чекпоинта); β=0 → `θ̄=θ` и `ema_start=steps` → val на `θ₀`; детерминизм,
`θ̄≠θ`, v22 roundtrip и совпадение eval/логитов.

---

## 3. Комбинация `70 + 67`

Оси независимы: `70` задаёт стартовую точку (инициализацию эмбеддинга), `67` —
финальные веса (усреднение θ̄). Совместимы, оба поверх одного пресета
`tessera_4l_wide_hd64` (1 536 132 параметра, v22):

```
build:  ветка mech/87-combined-70-67 (main + коммиты 0fc7efe и 45112c1)
run:    LLM_EMB_INIT=<repo>\results\tessera_progress\70_spectral_ppmi_init\emb_init_ppmi.bin \
        LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0 LLM_SELF_DISTILL=0 \
        run_stage.ps1 -Experiment '87_combined_70_67' -Preset 'tessera_4l_wide_hd64' \
          -Base 'tessera_4l_wide_hd64' -Parent '28_budget_4l_wide_hd64' \
          -Seeds @(1234,1235,1236,1237,1238) -GradClip 5.0 -Lr 0.0007
```

Ожидание при аддитивности: `3.39715 − 0.01699 − 0.00950 ≈ 3.37066` (val) и
`3.50542 − 0.01335 − 0.00914 ≈ 3.48293` (fullval). Факт — в
`results/tessera_progress/87_combined_70_67/experiment.md`.

## 4. Как воспроизвести всё

```powershell
# 70: инициализация
python results\tessera_progress\70_spectral_ppmi_init\build_ppmi_init.py
$env:LLM_EMB_INIT='<repo>\results\tessera_progress\70_spectral_ppmi_init\emb_init_ppmi.bin'
& results\tessera_progress\run_stage.ps1 -Experiment '70_spectral_ppmi_init' -Preset 'tessera_4l_wide_hd64' -Base 'tessera_4l_wide_hd64' -Parent '28_budget_4l_wide_hd64' -Seeds @(1234,1235,1236,1237,1238) -GradClip 5.0 -Lr 0.0007

# 67: EMA θ̄
$env:LLM_EMA='1'; $env:LLM_EMA_BETA='0.995'; $env:LLM_EMA_START='0'; $env:LLM_SELF_DISTILL='0'
& results\tessera_progress\run_stage.ps1 -Experiment '67_polyak_ema_selfdistill' -Preset 'tessera_4l_wide_hd64' -Base 'tessera_4l_wide_hd64' -Parent '28_budget_4l_wide_hd64' -Seeds @(1234,1235,1236,1237,1238) -GradClip 5.0 -Lr 0.0007

# fullval по чекпоинтам
out\build\msvc-release-avx2\eval_checkpoint.exe data\tinyshakespeare.txt data\shakespeare-1024.bpe <ckpt> 16 64 -1 <out.json>
```

## 5. Где что лежит

- `results/tessera_progress/70_spectral_ppmi_init/` — `experiment.md`,
  `build_ppmi_init.py`, `emb_init_ppmi.bin/.json`, `seed_{1234..1238}/`, `fullval/`.
- `results/tessera_progress/67_polyak_ema_selfdistill/` — `experiment.md`,
  `seed_{1234..1238}/`, `fullval/`.
- Ветки: `mech/70-spectral-ppmi-init` (`45112c1`), `mech/67-polyak-ema-selfdistill`
  (`0fc7efe`), `mech/87-combined-70-67` (комбинация).
- `main`: `PLAN.md`, `IDEAS.md` (§11.3, §11.6), `results/tessera_progress/README.md`,
  `summary.md`, `family_comparison.md` — актуальные сводки.

## 6. Клитинги/оговорки

- `70`: PPMI-статистика только по train-части (val не участвует); инициализация
  не зависит от seed модели; 217 train-невиданных строк почти нулевые.
- `67`: β=0.995, warmup `min(β, 1−1/(t+1))`, старт 0; self-distill не реализован;
  resume с EMA отклоняется; моменты оптимизатора не усредняются (усредняются
  только веса).
- Оба механизма по умолчанию выключены (env), baseline бит-в-бит не меняется.
