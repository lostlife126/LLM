# Удачные изменения серии 65–86: `70_spectral_ppmi_init` и `67_polyak_ema_selfdistill`

Два независимых улучшения поверх `tessera_4l_wide_hd64` (`28_budget_4l_wide_hd64`):
оба бесплатны (0 новых параметров, инференс не меняется, формат чекпоинта `v22`
тот же самый), оба подтверждены на 5 сидах `1234–1238` и полной валидации
(`eval_batches=-1`).

## Сводка результатов (5 сидов, perm-seed — в таблицах ниже)

| конфиг | val (8 батчей) | Δ к `28_4l` | fullval | Δ |
|---|---:|---:|---:|---:|
| `28_4l` (baseline) | 3.39715 ± 0.00741 | — | 3.50542 ± 0.01000 | — |
| **`87_combined_70_67`** (70+67) | **3.36816 ± 0.00619** | **−0.02899** (5/5, t=−6.14) | **3.47965 ± 0.01241** | **−0.02577** (5/5, t=−3.39) |
| **`70_spectral_ppmi_init`** | **3.38015 ± 0.00583** | **−0.01699** (5/5, t=−3.27) | **3.49207 ± 0.01203** | **−0.01335** (4/5) |
| **`67_polyak_ema_selfdistill`** | **3.38764 ± 0.00892** | **−0.00950** (5/5, t=−11.75) | **3.49628 ± 0.01109** | **−0.00914** (5/5) |

`87_combined_70_67` (комбинация `70 + 67`) — **новый чемпион**, складывается
сверх-аддитивно (ожидание 3.37065 → факт 3.36816 по val; 3.48293 → 3.47965 по
fullval). Обе оси пост-хок-совместимы: `70` меняет только инициализацию
tied-эмбеддинга, `67` — способ получить финальные веса (EMA θ̄).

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

## 3. Комбинация `70 + 67` — `87_combined_70_67` (5 сидов, 1234–1238)

Оси независимы и совместимы: `70` задаёт стартовую точку (инициализация
эмбеддинга), `67` — финальные веса (EMA θ̄). Ветка `mech/87-combined-70-67` =
`main` + cherry-pick `0fc7efe` (67) и `45112c1` (70) — применились без
конфликтов; обе фичи активны одновременно, чекпоинт v22, 1 536 132 параметра.

```
run:    LLM_EMB_INIT=<repo>\results\tessera_progress\70_spectral_ppmi_init\emb_init_ppmi.bin \
        LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0 LLM_SELF_DISTILL=0 \
        run_stage.ps1 -Experiment '87_combined_70_67' -Preset 'tessera_4l_wide_hd64' \
          -Base 'tessera_4l_wide_hd64' -Parent '28_budget_4l_wide_hd64' \
          -Seeds @(1234,1235,1236,1237,1238) -GradClip 5.0 -Lr 0.0007
```

| seed | val 87 | val 70 | val 67 | val `28_4l` | Δ87−28 | fullval 87 | fullval 70 | fullval 67 | fullval `28_4l` | Δ87−28 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.36331 | 3.37664 | 3.38634 | 3.39530 | −0.03199 | 3.46161 | 3.47610 | 3.50204 | 3.51047 | −0.04887 |
| 1235 | 3.36930 | 3.38370 | 3.37493 | 3.38752 | −0.01822 | 3.48452 | 3.49608 | 3.47727 | 3.48972 | −0.00520 |
| 1236 | 3.37670 | 3.38805 | 3.38563 | 3.39431 | −0.01761 | 3.48645 | 3.50143 | 3.50409 | 3.51658 | −0.03013 |
| 1237 | 3.37042 | 3.37911 | 3.39899 | 3.40689 | −0.03647 | 3.49284 | 3.50377 | 3.50230 | 3.50640 | −0.01356 |
| 1238 | 3.36107 | 3.37326 | 3.39233 | 3.40171 | −0.04064 | 3.47282 | 3.48297 | 3.49572 | 3.50392 | −0.03110 |
| **mean ± std** | **3.36816 ± 0.00619** | 3.38015 ± 0.00583 | 3.38764 ± 0.00892 | 3.39715 ± 0.00741 | **−0.02899** | **3.47965 ± 0.01241** | 3.49207 ± 0.01203 | 3.49628 ± 0.01109 | 3.50542 ± 0.01000 | **−0.02577** |

- Δ к `28_4l`: val **−0.02899** (5/5, paired t=−6.14); fullval **−0.02577**
  (5/5, t=−3.39);
- Δ к `70`: val −0.01199 (5/5, t=−12.32); fullval −0.01242 (5/5, t=−12.76);
- Δ к `67`: val −0.01948 (5/5, t=−3.76); fullval −0.01664 (4/5, t=−2.12);
- **аддитивность:** ожидание val 3.37065 → факт 3.36816 (лучше на −0.00249,
  5/5, t=−4.20); fullval 3.48293 → факт 3.47965 (лучше на −0.00328, 4/5,
  t=−2.32) — небольшая **сверх-аддитивность**; вклад EMA поверх PPMI-init
  (−0.01199) даже чуть больше, чем на случайной инициализации (−0.00950);
- метрики screening: acc 30.87% (28: 30.31%), top5 51.02% (50.59%),
  MRR 0.40882 (0.40383), BPB 2.05619 (2.07388), context gain 0.1829
  (0.1951 — на уровне 70); fullval: acc 29.07% (28.57%), top5 49.78% (49.39%),
  MRR 0.39392 (0.38931), BPB 2.13215 (2.14795), context gain 0.1393 (0.1403);
  clip=0, grad_norm max 3.51–4.06;
- **новый чемпион: `87_combined_70_67`** (0 новых параметров, инференс и
  чекпоинт v22 не меняются). Рекомендуемый рецепт: `tessera_4l_wide_hd64` +
  `LLM_EMB_INIT=...\emb_init_ppmi.bin` + `LLM_EMA=1 LLM_EMA_BETA=0.995
  LLM_EMA_START=0 LLM_SELF_DISTILL=0`.
- Отчёт: `results/tessera_progress/87_combined_70_67/experiment.md`.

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

---

## 7. Перенос на реальные архитектуры: пилот `qwen35`

Первый шаг проверки переносимости — архитектура **`qwen35`** (Qwen3.5-стиль:
`d_model=64`, 4 слоя — 3 linear-attention (GDN) + 1 full attention, `qk_norm`,
partial RoPE 8, `attn_output_gate`, tied embedding vocab×64, `params=229 948`),
ветка `mech/88-qwen35-ema-ppmi` (`main 2aec245` + cherry-pick 67 и 70).

PPMI-init для d_model=64: `results/tessera_progress/88_qwen35/emb_init_ppmi_r64.bin`
(1024×64 float32 LE, 262 144 байта, RMS=0.02; train-only, W=8, shift 1, p=0.5;
энергия top-64 = 0.51025; effective rank 56.79).

**Важно:** `reference_5seeds/qwen35` обучен с другим протоколом (`lr=0.0003`,
`clip=1` против скрининговых `lr=7e-4`, `clip=5`) — поэтому сравнение с
**matched control** (те же 2000 шагов/протокол без env механизмов), а не с
сырым reference.

2 сида 1234–1235:

| конфиг | val mean±std | Δ к matched control |
|---|---:|---:|
| matched control (без env) | 3.78320 ± 0.02283 | — |
| EMA (67) | 3.79195 ± 0.01988 | +0.00875 (хуже) |
| PPMI-init (70) | 3.75115 ± 0.02655 | **−0.03205** (лучше) |
| both (70+67) | 3.75916 ± 0.02418 | −0.02404 |

5 сидов 1234–1238 (PPMI-init + matched control) + fullval:

| seed | control val | PPMI val | Δ | control fullval | PPMI fullval | Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.79934 | 3.76992 | −0.02942 | 3.88562 | 3.86376 | −0.02186 |
| 1235 | 3.76705 | 3.73237 | −0.03468 | 3.86838 | 3.83150 | −0.03688 |
| 1236 | 3.82296 | 3.80582 | −0.01714 | 3.88005 | 3.86260 | −0.01746 |
| 1237 | 3.77654 | 3.75141 | −0.02513 | 3.88062 | 3.85432 | −0.02629 |
| 1238 | 3.79850 | 3.74596 | −0.05254 | 3.89685 | 3.87072 | −0.02613 |
| **mean±std** | 3.79288 ± 0.02186 | **3.76110 ± 0.02840** | **−0.03178** (5/5, t≈−5.0) | 3.88230 ± 0.01030 | **3.85658 ± 0.01518** | **−0.02572** (5/5, t=−7.97) |

**Вывод по qwen35:** `70` (PPMI/SVD-init) переносится (5/5 сидов, val и
fullval); `67` (EMA θ̄) на qwen35 **не работает и вредит** (+0.00875: θ̄ хуже θ,
θ-траектория бит-в-бит совпадает с control); `both` = PPMI θ с отчётом по
худшему θ̄. На qwen35 EMA не включать. Отчёт:
`results/tessera_progress/88_qwen35/experiment.md`.

Дальше: `gemma3` (ветка `mech/89-gemma3-ema-ppmi`, d_model=128 — подходит
существующий `emb_init_ppmi.bin` 1024×128) и `gemma4` (ветка
`mech/90-gemma4-ema-ppmi`, d_model=64 — `emb_init_ppmi_r64.bin`).

---

## 8. Перенос на `gemma3`

`gemma3` (Gemma 3-стиль: `d_model=128`, 6 слоёв, `head_dim=64`, `qk_norm`,
sliding pattern 6, softcaps, `scale_embeddings=true`, tied,
`params=1 535 872`), ветка `mech/89-gemma3-ema-ppmi` (main + cherry-pick 67 и
70). PPMI-init — готовый `results/tessera_progress/70_spectral_ppmi_init/emb_init_ppmi.bin`
(1024×128, d_model=128).

**Важно:** `reference_5seeds/gemma3` обучен с `lr=0.0003, clip=1` (val
3.58861 ± 0.00980, fullval 3.68160) — не скрининговый протокол 7e-4/clip5 →
запущен matched control (`89_gemma3_control`, тот же протокол без механизмов).

5 сидов 1234–1238 (val / fullval):

| конфиг | val mean±std | Δ vs control | лучше | fullval mean±std | Δ vs control | лучше |
|---|---:|---:|---:|---:|---:|---:|
| control | 3.40398 ± 0.01507 | — | — | 3.52042 ± 0.00811 | — | — |
| ema | 3.39762 ± 0.01409 | −0.00636 (t=−4.45) | 5/5 | 3.51297 ± 0.00950 | −0.00745 (t=−5.47) | 5/5 |
| ppmi | 3.37601 ± 0.01083 | −0.02797 (t=−2.57) | 4/5 | 3.49264 ± 0.01445 | −0.02778 (t=−3.44) | 5/5 |
| **both** | **3.36602 ± 0.01193** | **−0.03796** (t=−3.39) | 5/5 | **3.48318 ± 0.01495** | **−0.03724** (t=−4.39) | 5/5 |

- 2-сидовый скрининг (1234,1235): control 3.41223; ema 3.40477 (−0.0075);
  ppmi 3.37152 (−0.0407); both 3.36208 (−0.0502);
- BPB both: 2.0549 (val) / 2.1343 (fullval); EMA `val_gain` положителен на
  всех 5 сидах (+0.00293…+0.01071), в both +0.00738…+0.01301; both немного
  супераддитивен;
- **вывод:** на gemma3 переносятся оба механизма; лучший — **both**. Отчёт:
  `results/tessera_progress/89_gemma3/experiment.md`.

---

## 9. Перенос на `gemma4`

`gemma4` (Gemma 4-стиль: `d_model=64`, 10 слоёв, PLE `ple_dim=32`, shared KV 5,
per-layer `head_dim` 16/32, `ffn` 128/256, `v_norm`, `layer_output_scale`,
`final_logit_softcapping=30`, `scale_embeddings=true`, tied,
`params=863 754`), ветка `mech/90-gemma4-ema-ppmi` (main + cherry-pick 67 и 70).
PPMI-init для d_model=64 — `results/tessera_progress/88_qwen35/emb_init_ppmi_r64.bin`
(1024×64, RMS=0.02; совместим с PLE — PLE `per_layer_embedding` не затрагивается).

**Важно:** `reference_5seeds/gemma4` обучен с `lr=0.0003, clip=1` (mean
4.03292 ± 0.02311) → запущен matched control (`90_gemma4_control`, тот же
скрининговый протокол 7e-4/clip5 без механизмов).

2 сида (1234,1235): control 3.55449 ± 0.01807; EMA 3.55983 (+0.0053, хуже
0/2 → не добран, `val_gain` отрицателен); PPMI 3.52797 (−0.0406/−0.0405 к
control, 2/2); both 3.52821 (2/2).

5 сидов 1234–1238 + fullval:

| конфиг | val mean±std | Δ vs control | лучше | fullval mean±std | Δ vs control | лучше |
|---|---:|---:|---:|---:|---:|---:|
| control | 3.55903 ± 0.01585 | — | — | 3.65838 ± 0.01553 | — | — |
| PPMI | 3.52722 ± 0.01726 | **−0.03181** (t=−3.90) | 5/5 | 3.62673 ± 0.00738 | **−0.03165** (t=−5.90) | 5/5 |
| both | 3.52800 ± 0.01571 | −0.03103 (t=−3.47) | 5/5 | 3.62525 ± 0.00648 | −0.03314 (t=−5.61) | 5/5 |

- both vs PPMI: val +0.00078 (PPMI чуть лучше), fullval −0.00149 (3/5, в
  пределах шума) — вклад EMA поверх PPMI отсутствует;
- fullval-метрики: PPMI acc 0.27137 / top5 0.47341 / BPB 2.22228 / MRR 0.37292;
  both acc 0.27159 / top5 0.47327 / BPB 2.22137 / MRR 0.37282; control acc
  0.26455 / top5 0.46900 / BPB 2.24167 / MRR 0.36728;
- **вывод:** PPMI-init переносится на gemma4 (−0.0318 val / −0.0317 fullval,
  5/5); EMA — нет. Отчёт: `results/tessera_progress/90_gemma4/experiment.md`.

---

## 10. Итог переноса на реальные архитектуры

| архитектура (d_model) | PPMI-init (70) | EMA (67) | оба (70+67) |
|---|---|---|---|
| `qwen35` (64) | −0.0318 val / −0.0257 fullval, 5/5 | **+0.0088 (хуже)** | −0.0240 (хуже PPMI) |
| `gemma3` (128) | −0.0280 / −0.0278, 4–5/5 | −0.0064 / −0.0075, 5/5 | **−0.0380 / −0.0372**, 5/5 |
| `gemma4` (64) | −0.0318 / −0.0317, 5/5 | +0.0053 (хуже) | −0.0310 / −0.0331 (вклад EMA в шуме) |

- **`70_spectral_ppmi_init` (PPMI/SVD-инициализация) переносится на все три
  архитектуры** — устойчиво (5/5 сидов) и по val, и по fullval; для d_model=64
  нужен файл r64 (`emb_init_ppmi_r64.bin`), для d_model=128 — `emb_init_ppmi.bin`.
- **`67_polyak_ema_selfdistill` (EMA θ̄) переносится только на gemma3** (слабо,
  −0.006…−0.007); на qwen35 и gemma4 вредит/в пределах шума.
- Сравнение ведётся с matched control, т.к. `reference_5seeds` обучены с
  `lr=0.0003, clip=1`, а скрининг — `lr=7e-4, clip=5`.
- Ветки: `mech/88-qwen35-ema-ppmi`, `mech/89-gemma3-ema-ppmi`,
  `mech/90-gemma4-ema-ppmi`; `main` и чистые пресеты не менялись.

---

## 11. Перенос на `gemma4_moe` (честный gemma4 + MoE)

`gemma4_moe` (1 535 090; d_model=112, 10 слоёв, PLE, shared KV, v_norm,
layer_output_scale, partial RoPE, softcap, GeGLU-эксперты: 8 routed top-2 + 1
shared, `moe_ffn_hidden=21`), ветка `mech/93-gemma4-moe-transfer`
(= `mech/92-gemma4-moe` + cherry-pick 67 и 70). PPMI-init r112:
`results/tessera_progress/93_gemma4_moe_transfer/emb_init_ppmi_r112.bin`
(1024×112, RMS=0.02, энергия top-112 = 0.6294). Reference-протокол (lr 0.0003,
clip 1, warmup 101), matched control `gemma4_moe`.

| конфиг (5 сидов 1234–1238) | val mean±std | Δ vs control | лучше | fullval mean±std | Δ vs control | лучше |
|---|---:|---:|---:|---:|---:|---:|
| control | 3.72818 ± 0.01598 | — | — | 3.81662 ± 0.01811 | — | — |
| **PPMI (r112)** | **3.65295 ± 0.01121** | **−0.07523** (t=−15.36) | **5/5** | **3.73676 ± 0.01135** | **−0.07987** (t=−9.10) | **5/5** |
| both | 3.65668 ± 0.01053 | −0.07150 (t=−14.06) | 5/5 | 3.73918 ± 0.01105 | −0.07744 (t=−8.34) | 5/5 |

- 2-сидовый скрининг: EMA +0.00530 (0/2, `val_gain` отрицателен — не добран);
  PPMI −0.08029 (2/2); both −0.07713 (2/2).
- **вывод:** `70` (PPMI/SVD-init) переносится на `gemma4_moe` (−0.0752 val /
  −0.0799 fullval, 5/5) — эффект крупнее, чем на плотных gemma4/gemma3;
  `67` (EMA θ̄) — нет. `gemma4_moe` + PPMI (fullval 3.73676) лучше dense
  `gemma4_wide` (3.79635). Отчёт:
  `results/tessera_progress/93_gemma4_moe_transfer/experiment.md`.

---

## 12. Тюнинг PPMI-init (A1.1, 24.12.2026)

Sweep параметров PPMI (W, shift k, p, rank, RMS, zero-rows): отчёт
`results/tessera_progress/94_a1_ppmi_sweep/experiment.md`, ветка
`mech/94-a1-ppmi-sweep`.

- **RMS = 0.04 (×2 от `init_std=0.02`)** — лучший вариант: val **3.35419 ± 0.00456**
  (Δ к 70 −0.02597, 5/5, t=−5.63; Δ к `28_4l` −0.04296), fullval
  **3.47758 ± 0.00410** (Δ70 −0.01449, 4/5); acc 31.00%, top5 51.63%, BPB 2.0477.
- RMS = 0.01 — хуже (+0.041); W=4/16, p=0.25, k=2, rank96 — шум/хуже;
  zero-fill — слабый вторичный плюс (fullval −0.00559, 5/5; val −0.00185).
- Требуется контроль: не объясняется ли выигрыш просто масштабом
  (random-embedding RMS 0.04; `init_std=0.04`) — **A1.2a выполнен 24.12.2026**
  (ветка `mech/95-a1-ppmi-control`, отчёт
  `results/tessera_progress/95_a1_ppmi_control/experiment.md`):
  - random-embedding RMS=0.04 — val 3.39384 ± 0.01844 (Δ28 +0.00243): одна шкала без
    PPMI выигрыша не даёт; random RMS=0.02 — 3.40955; `init_std=0.04` на всю модель —
    3.41806 (+0.02665, вредно);
  - RMS sweep PPMI (2 сида): 0.03 — 3.36033; 0.05 — 3.35784; 0.06 — 3.35598 — плато
    0.04–0.06, лучший подтверждённый (5 сидов/fullval) — **RMS=0.04 (rms2)**;
  - **вывод:** масштаб важен для PPMI (0.02→0.04 −0.02488; 0.01 хуже), но причина не в
    масштабе: PPMI@0.04 лучше random@0.04 на **−0.03855** (на обоих сидах).

## 13. Границы PPMI-init (A1.2b, 24.12.2026)

Ветка `mech/96-a1-ppmi-limits` (коммит `abc4fb3`), отчёт
`results/tessera_progress/96_a1_ppmi_limits/experiment.md`.

- **Untied-эмбеддинги** (`tessera_4l_wide_hd64_untied`, ffn_hidden=571,
  1 535 108 параметров; PPMI применяется и к `lm_head`): untied base —
  3.41143 ± 0.01648, **untied+PPMI(rms2) — 3.34742 ± 0.00915** (Δ к untied base
  −0.06919, оба сида; на −0.00787 лучше tied rms2). Механизм переносится и на
  untied (реальные Gemma-подобные) эмбеддинги.
- **Мягкая инициализация** (`LLM_EMB_INIT_BLEND=α`, W = α·file + (1−α)·seed_scaled):
  α=0.75 — 3.36401, α=0.5 — 3.37965; монотонно хуже α=1. Жёсткий PPMI-init нужен.
- **Длинное обучение (4000 шагов, warmup=201):** base 3.40137 ± 0.00632,
  rms2 **3.42089 ± 0.00019** (+0.01952 к base, оба сида хуже; на 2000 шагах было
  −0.03613). Выигрыш PPMI-init — **ускорение ранней сходимости**: траектории
  сходятся на ~2400–2800 шагах, далее rms2 уходит в худший val loss при больших
  acc/top5/MRR и ECE (0.0864 vs 0.0741). Для длинного обучения PPMI-init как
  постоянный эффект не держится.
- **Итог A1:** `rms2` (W=8, k=1, p=0.5, R=128, **RMS=0.04**) — лучшая инициализация
  для 2000-шагового протокола; масштаб важен, но причина не в нём; работает на tied
  и untied; за пределами ~2400 шагов выигрыш разворачивается.
