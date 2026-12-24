# 92_gemma4_moe — MoE в архитектуре Gemma 4

**Ветка:** `mech/92-gemma4-moe` (от `mech/91-gemma4-wide`, коммит `3f14682`)
**Родитель:** `91_gemma4_wide` (`gemma4_wide`, dense, 1 536 130 параметров)
**Статус:** код реализован, тесты/сборки/smoke пройдены; 2-сидовый скрининг — **хуже dense на обоих сидах**, поэтому 5 сидов и fullval по протоколу не запускались.

## 1. Что сделано в коде

### 1.1 Эксперты на общем `FfnKind` (GeGLU для Gemma 4)

- `src/nn/model.cpp`, `MoEFeedForward::MoEFeedForward`: удалено принудительное
  `expert_config.ffn = FfnKind::kSwiGlu;`. Теперь `expert_config` наследует
  `config_.ffn` (SwiGLU у DeepSeek, GeGLU у Gemma 4).
- `Mlp` уже поддерживает `kGeGlu` (gate + up + down, gate = GELU в tanh-приближении),
  `Mlp::collect` кладёт `.gate/.up/.down`; `parameter_count()` для MoE использует
  `ffn_matrix_count()` (=3 для GeGLU/SwiGLU), поэтому счёт параметров совпадает с
  реальным числом тензоров (`Model::parameter_count()` проверен тестом).
- У deepseek-пресетов (`ffn = kSwiGlu`) поведение не изменилось.

### 1.2 Расширение `validate()` (`src/nn/config.cpp`)

В ветке `uses_moe()`:
- разрешены `ffn == kSwiGlu || ffn == kGeGlu` (было только `kSwiGlu`);
- сняты запреты на Gemma-4-механизмы: `sandwich_norm`, `scale_embeddings`,
  `layer_output_scale`, `ple_dim > 0`, `rope_freqs`, `!has_gemma4_features()`
  (тем самым разрешены PLE, shared KV, `v_norm`, per-layer `head_dim`,
  `final_logit_softcapping`, partial RoPE);
- сохранены старые ограничения: `layer_ffn_hidden.empty()`, `norm == kRmsNorm`,
  `position == kRope`, `!post_norm`, `!mlp_bias`, `!has_qwen35_features()`,
  а также все проверки MLA/Qwen3.5/размерностей;
- не-MoE-конфиги проверяются как раньше; MLA по-прежнему требует SwiGLU.

### 1.3 Пресет `gemma4_moe` (алиас `gemma4-moe`)

`src/nn/config.h` — объявление `static ModelConfig gemma4_moe();`;
`src/nn/config.cpp` — `ModelConfig::gemma4_moe()` = `gemma4_wide()` + DeepSeek-MoE;
`by_name`: `"gemma4_moe"` / `"gemma4-moe"` (+ строка списка пресетов).

```cpp
ModelConfig config = gemma4_wide();
config.n_routed_experts = 8;        // 8 routed экспертов
config.top_k_experts = 2;           // top-2 на токен
config.n_shared_experts = 1;        // 1 always-on shared эксперт
config.moe_ffn_hidden = 21;         // ширина эксперта (GeGLU, 3 матрицы)
config.ffn_hidden = 21;             // dense-ширина для совместимости (не используется)
config.layer_ffn_hidden.clear();    // per-layer FFN-ширина в MoE не поддержана
config.moe_sigmoid_score = true;    // V3-стиль: sigmoid-скоринг
config.moe_aux_loss_coef = 0.0f;    // aux-loss выключен
config.moe_routed_scale = 2.5f;     // V3-стиль routed_scale
config.moe_balance_bias_gamma = 0.001f;  // aux-loss-free balance bias (V3)
```

Маршрутизация и опции выбраны как в `deepseek_v3`: sigmoid + top-k нормализация,
`routed_scale=2.5`, aux-loss=0, balance-bias `gamma=0.001` (non-trainable bias).
`to_string`, `operator==` уже покрывают все MoE-поля и менять их не потребовалось;
`gemma4_wide`/`gemma4`/`deepseek_v2`/`deepseek_v3` бит-в-бит не изменились
(их `parameter_count()` тоже проверяется тестом).

### 1.4 Бюджет: `gemma4_wide` vs `gemma4_moe`

Единая `moe_ffn_hidden` на все слои выбрана как более простая и чистая: `MoEFeedForward`
и `parameter_count()` уже рассчитаны на одну ширину, per-layer MoE-ширина потребовала бы
менять оба. Отклонение зафиксировано ниже.

| Компонент | gemma4_wide (dense) | gemma4_moe |
|---|---:|---:|
| Embedding (tied) | 114 688 | 114 688 |
| PLE (таблица + проекция + norm) | 363 552 | 363 552 |
| Attention + norms + PLE-слои (10 слоёв) | 412 770 | 412 770 |
| — из них lookup_embedding (embed+PLE-таблица) | 442 368 | 442 368 |
| — dense_non_lookup | 1 093 762 | 1 092 722 |
| FFN routed (8 × 3×112×21 × 10) | — | 564 480 |
| Router (112×8 × 10) | — | 8 960 |
| FFN shared (1 × 3×112×21 × 10) | — | 70 560 |
| Balance bias (8 × 10, non-trainable) | — | 80 |
| Dense FFN (8×3×112×160 + 2×3×112×320) | 645 120 | — |
| **Итого `parameter_count()`** | **1 536 130** | **1 535 090** |
| Обучаемых | 1 536 130 | 1 535 010 |
| Отклонение от бюджета | 0 | −1 040 (−0,0677 %) |

- Активная ширина FFN на токен в слое: dense 160 (локальные)/320 (глобальные);
  MoE: top-2 routed 2×21 = 42 + shared 21 = **63**.
- Полный перебор E=2..16, S=0..4, gamma∈{0,1}, H=1..79: точное совпадение
  1 536 130 достижимо только для E=6/S=4/H=19, E=9/S=0/H=21 и E=15/S=2/H=11.
  В заданном диапазоне (E 4–8, S 1–2) максимум близости — E=8/S=1/H=21
  (1 535 090 при gamma=0.001), что вдобавок точно повторяет топологию DeepSeek-V3
  (8 routed top-2 + 1 shared).

## 2. Тесты, сборки, smoke

### Тесты (`tests/test_model.cpp`)

Добавлены два теста; существующие тесты валидации MoE не пришлось менять (тестов,
ожидавших отказа MoE с gemma4-фичами, не оказалось).

- `Model.Gemma4MoePresetMatchesBudget` — все поля пресета, `parameter_count() == 1 535 090`,
  `to_string` (`ffn_kind=geglu`, `ple=32`, `shared_kv=5`, `per_layer_head_dim`,
  `moe=8/top2/shared1(h=21)/sigmoid/scale2.5/bias0.001`, `params=1535090`),
  `by_name("gemma4_moe"/"gemma4-moe")`, неравенство `gemma4_wide`/`gemma4`,
  неизменность baseline-пресетов (`gemma4_wide=1536130`, `gemma4=863754`,
  `gemma3=1535872`, `deepseek_v2=1530592`, `deepseek_v3=1538320`),
  `Model::parameter_count() == config.parameter_count()`.
- `Model.Gemma4MoeForwardKvCacheBackwardCheckpoint` — forward конечен; причинность
  (изменение токена 13 не влияет на позиции <13); пошаговый `KvCache` совпадает с
  полным forward (включая shared KV, допуск 1e-3); backward конечен для всех
  обучаемых параметров, роутер/эксперты/shared имеют ненулевой градиент,
  `balance_bias` non-trainable; checkpoint roundtrip v22 (save/load/read_config/forward).

Результаты (Debug, `out\build\msvc\llm_tests.exe`):
- `Model`: **48 пройдено, 0 упало** — `test_model_debug.log`
- `Train`: **44 пройдено, 0 упало** — `test_train_debug.log`

### Сборки

- Clean Debug: `--target clean` → `--target llm_tests --parallel 4` — успех,
  92/92, `build_debug.log`.
- Clean Release: `--target clean` → `--build out\build\msvc-release-avx2 --parallel 4` —
  успех, 122/122, `build_release.log`.

### Smoke (2 шага)

Команда:
```
LLM_GRAD_CLIP=5 LLM_LR=0.0007 out\build\msvc-release-avx2\train.exe data\tinyshakespeare.txt data\shakespeare-1024.bpe "gemma4_moe" 2 4 0 1234 out\build\smoke_struct\g4m.llmw
```
Лог: `results\tessera_progress\92_gemma4_moe\smoke.log` (exit=0).

- модель: `... ffn=21 ... ffn_kind=geglu ... per_layer_head_dim shared_kv=5 ple=32 v_norm layer_scale rope_freqs=12 moe=8/top2/shared1(h=21)/sigmoid/scale2.5/bias0.001 qk_norm tied params=1535090`
- параметров 1 535 090, обучаемых 1 535 010, с weight decay 1 528 992;
- норма∇ 26.710, скорость 1566 ток/с, 14.4 GFLOPS;
- потери 6.9536 → 6.9508; val 6.9154 (ppl 1007.7); top1 0.94 %, top5 2.98 %, BPB 4.1140;
- диагностика: доля открытых вентилей 25 % (маска top-2 из 8 экспертов = 2/8);
- метрики: `out\build\smoke_struct\g4m.llmw.metrics.json` (группы параметров:
  embedding 442 368, attention_q/o 157 696, PLE 108 672, `other` 644 010 = MoE-FFN +
  layer_output_scale, и т.д.).

## 3. Скрининг (reference-протокол, 2 сида)

Запуск: напрямую `& 'results\tessera_progress\run_stage.ps1' -Experiment '92_gemma4_moe'
-Preset 'gemma4_moe' -Base 'gemma4_wide' -Parent '91_gemma4_wide' -GradClip 1.0
-Lr 0.0003 -WarmupSteps 101 -Seeds @(1234,1235)` (wd=0.1 и eval_batches=8 — дефолты
trainer'а; steps=2000, batch=16, seq=64, dropout=0). `screening_driver.log`:
seed 1234 — 876.4 с, seed 1235 — 763.9 с, оба exit=0, `STAGE_DONE`.

### Per-seed метрики

| Сид | val loss | train loss | acc | top5 | BPB | MRR | ECE | время | ток/с | GFLOPS | loss по четвертям (q1−q4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.74189 | 3.48761 | 26.33 % | 46.45 % | 2.28434 | 0.3629 | 0.02532 | 875.9 с | 2338 | 21.54 | 3.828→3.698 (0.131) |
| 1235 | 3.70755 | 3.30247 | 26.84 % | 46.70 % | 2.26338 | 0.3681 | 0.02118 | 763.4 с | 2683 | 24.71 | 3.799→3.672 (0.126) |
| **mean ± std** | **3.72472 ± 0.02428** | — | 26.58 % | 46.58 % | 2.27386 | 0.3655 | 0.02325 | 819.6 с | 2510 | 23.12 | — |

Контекст-гейн в fullval-формате не снимался (fullval не запускался, см. ниже);
для train-метрик есть только четверть-лосс (q1−q4 ≈ 0.131/0.126).

### Сравнение с baseline

| Модель | n сидов | val loss (mean ± std) | Per-seed val | fullval |
|---|---:|---:|---|---:|
| **gemma4_moe** | 2 | **3.72472 ± 0.02428** | 1234: 3.74189; 1235: 3.70755 | не запускался |
| gemma4_wide (dense, тот же бюджет) | 5 | 3.71165 ± 0.02022 | 1234: 3.73381; 1235: 3.69771; 1236: 3.73189; 1237: 3.70565; 1238: 3.68920 | 3.79635 ± 0.01796 |
| gemma4_wide, 2 совпавших сида | 2 | 3.71576 | 1234: 3.73381; 1235: 3.69771 | — |
| gemma4 (ref) | 5 | 4.03292 ± 0.02311 | — | 4.08327 ± 0.02165 |
| gemma3 (ref) | 5 | 3.58861 ± 0.00980 | — | 3.68160 ± 0.01387 |

- Δ к `gemma4_wide` per-seed: **+0.00808** (1234) и **+0.00984** (1235) — хуже
  на обоих сидах; среднее Δ = **+0.00896** (хуже).
- По 5-сидовому mean `gemma4_wide` разница +0.01307 (в пределах ~0.5σ разброса),
  но по протоколу позитивом считается лучше на обоих сидах — здесь этого нет.
- Скорость: gemma4_moe 2510 ток/с (2 сида) против 2918 ток/с (5 сидов gemma4_wide)
  и 2649 ток/с на тех же 2 сидах — по throughput MoE не быстрее (хотя активная
  ширина FFN 63 против 160/320); время сида 764–876 с против 662–930 с.
- **5 сидов и fullval не запускались**: критерий позитива (лучше `gemma4_wide` на
  обоих сидах 1234–1235) не выполнен.

## 4. Вывод

**MoE на Gemma 4 при равном бюджете в этой постановке не окупается.**
`gemma4_moe` (8 routed top-2 + 1 shared GeGLU-экспертов ширины 21, V3-стиль
sigmoid/routed_scale/balance-bias) уступает dense `gemma4_wide` на обоих сидах
(+0.008/+0.010 нат, mean 3.72472 против 3.71576 на тех же 2 сидах; против 5-сидового
3.71165 ± 0.02022 — на границе шума) и не даёт выигрыша по скорости.

Вероятные причины (без дополнительных запусков): при равном общем бюджете MoE
тратит параметры на 8 routed-экспертов, из-за чего активная ширина на токен падает
до 63 (top-2×21 + shared 21) против 160/320 у dense — ёмкость на токен меньше;
на 1.5M-модели и 2000 шагах (batch 16×seq 64) специализация экспертов и
балансировка не успевают дать отдачу, а shared-эксперт фактически остаётся
основным dense-путём.

**Рекомендация:** оставить `gemma4_wide` как рабочий dense-пресет; `gemma4_moe`
оставить как архитектурный/исследовательский пресет. Если продолжать MoE на Gemma 4,
следующие варианты: (а) V2-стиль softmax + aux-loss=0.01 (как `deepseek_v2`);
(б) больше активной ёмкости — больше shared-экспертов или per-layer MoE-ширина
(потребует доработки `MoEFeedForward`/`parameter_count`); (в) больший бюджет шагов.

## 5. Отклонения и проблемы

1. **Единая `moe_ffn_hidden` на все слои.** `gemma4_wide` имеет per-layer FFN
   (160 локальные / 320 глобальные), но `validate()` для MoE требует пустой
   `layer_ffn_hidden`, а `MoEFeedForward` и `parameter_count()` используют одну
   `moe_ffn_hidden`. В `gemma4_moe` `layer_ffn_hidden` очищается, `moe_ffn_hidden=21`.
   Отклонение от точного бюджета: −1 040 параметров (−0,0677 %) к 1 536 130.
2. **`validate()` расширена шире одного пресета:** разрешает любые MoE-конфиги с
   Gemma-4-фичами и GeGLU; старые ограничения для не-Gemma-4 случаев (MLA → SwiGLU,
   запрет `post_norm`/`mlp_bias`/Qwen3.5) сохранены.
3. **Balance bias non-trainable:** 80 параметров (8×10) входят в `parameter_count()`
   (1 535 090), но не в обучаемые (1 535 010). Это согласовано с существующим
   `deepseek_v3` и тестом `DeepSeekMoePresetsWork`.
4. **Fullval/context_gain не снимались** — по протоколу при негативном скрининге
   5 сидов и fullval не запускаются. В таблице указан только четверть-лосс
   валидации из `validation_history`.
5. Файлы `results/reference_5seeds/`, `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md`
   не изменялись; коммитов не делалось; ветка `mech/92-gemma4-moe`.

## 6. Артефакты

- Код: `src/nn/config.h`, `src/nn/config.cpp`, `src/nn/model.cpp`, `tests/test_model.cpp`.
- Логи/метрики: `results\tessera_progress\92_gemma4_moe\` — `build_debug.log`,
  `build_release.log`, `test_model_debug.log`, `test_train_debug.log`, `smoke.log`,
  `screening_driver.log`, `experiment.json`, `seed_1234/`, `seed_1235/`.
- Smoke-чекпоинт/метрики: `out\build\smoke_struct\g4m.llmw*`.
