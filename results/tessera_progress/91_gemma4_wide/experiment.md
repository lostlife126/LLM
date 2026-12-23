# 91_gemma4_wide — честный (бюджетно-выровненный) тест Gemma 4 против Gemma 3

Ветка: `mech/91-gemma4-wide` (от `main`, baseline `3517ea0`, код-база `6adbec9`,
checkpoint `kVersion=22`). Коммитов нет. `results/reference_5seeds/`, `PLAN.md`,
`README.md`, `summary.md`, `IDEAS.md` не изменялись.

## 1. Мотивация

В `reference_5seeds` сравнение `gemma4` с `gemma3` было **нечестным по бюджету**:

- `gemma4` = **863 754** параметра (`d_model=64`, 10 слоёв, `n_heads=4`, FFN 128/256);
- `gemma3` = **1 535 872** параметра (`d_model=128`, 6 слоёв, `head_dim=64`, FFN 352).

При этом `gemma4` хуже `gemma3` на reference-протоколе (`lr=3e-4`, `clip=1`,
`warmup=101`, `wd=0.1`, 2000 шагов, batch 16, seq 64, eval_batches 8, 5 сидов):
val **4.03292 ± 0.02311** против **3.58861 ± 0.00980** (разрыв 0.44431).
Цель `gemma4_wide` — масштабировать ширину `gemma4` до бюджета Tessera/gemma3
(~1.536M параметров), **сохранив все признаки Gemma 4**, и проверить, закрывает
ли это разрыв.

## 2. Конфигурация

Оригинальный `gemma4` не изменялся; добавлен отдельный пресет `gemma4_wide`
(алиас `gemma4-wide`). Итог: **1 536 130 параметров** (цель Tessera 1 536 132,
разница −2; `gemma3` 1 535 872).

| параметр | `gemma4` (baseline) | `gemma4_wide` (новый) | `gemma3` (baseline) |
|---|---:|---:|---:|
| `vocab_size` | 1024 | 1024 | 1024 |
| `d_model` | 64 | **112** | 128 |
| `n_layers` | 10 | 10 | 6 |
| `n_heads` / `n_kv_heads` | 4 / 1 | **8 / 1** | 4 / 2 |
| `head_dim` локальные / глобальные | 16 / 32 | **16 / 24** | 64 (все слои) |
| `head_dim_override` | 32 | 24 | 64 |
| `ffn_hidden` локальные / глобальные | 128 / 256 | **160 / 320** | 352 (все слои) |
| `ffn_hidden` (базовое) | 128 | 160 | 352 |
| `ple_dim` (PLE) | 32 | 32 | 0 |
| `shared_kv_layers` | 5 | 5 | 0 |
| `sliding_window` / `pattern` | 16 / 5 | 16 / 5 | 32 / 6 |
| `rope_theta` / `rope_local_theta` | 1e6 / 10000 | 1e6 / 10000 | 1e6 / 10000 |
| `rope_freqs` (частичный RoPE) | 16 пар (4×1.0 + 12×1e30) | **12 пар** (4×1.0 + 8×1e30) | нет |
| `norm` / `ffn` | kRmsNorm / kGeGlu | kRmsNorm / kGeGlu | kGemmaRmsNorm / kGeGlu |
| `scale_embeddings` / `sandwich_norm` | true / true | true / true | true / true |
| `qk_norm` / `v_norm` / `layer_output_scale` | true / true / true | true / true / true | true / false / false |
| `final_logit_softcapping` | 30 | 30 | 0 |
| `attn_scale_scalar` | 1.0 | 1.0 | 64 |
| `tie_embeddings` | true | true | true |
| **`parameter_count()`** | **863 754** | **1 536 130** | **1 535 872** |

Что изменено относительно `gemma4`:

- `d_model`: 64 → 112; `n_heads`: 4 → 8 (`n_kv_heads=1` сохранён);
- per-layer `head_dim`: локальные 16 (как было), глобальные 24 (было 32);
  `head_dim_override=24`; локальные/глобальные слои по шаблону `4+1` × 2;
- per-layer `ffn_hidden`: 160/320 (было 128/256); `ffn_hidden=160`;
- `ple_dim=32`, `shared_kv_layers=5`, sliding window 16/5, `kGeGlu`,
  `kRmsNorm`, `scale_embeddings`, `sandwich_norm`, `qk_norm`, `v_norm`,
  `layer_output_scale`, `final_logit_softcapping=30`, `attn_scale_scalar=1.0`,
  `rope_theta=1e6`, `rope_local_theta=10000` — сохранены;
- `rope_freqs`: длина согласована с глобальным `head_dim` (`24/2 = 12` пар);
  как и в `gemma4`, вращаются первые 4 пары (`1.0`), остальные заморожены
  (`1e30`).

### Распределение параметров `gemma4_wide`

| компонент | параметров |
|---|---:|
| token embedding (tied с `lm_head`) `1024×112` | 114 688 |
| PLE: таблица `1024×10×32` | 327 680 |
| PLE: проекция `112×10×32` | 35 840 |
| PLE: общая нормировка `32` | 32 |
| PLE: per-layer (`inp_gate + proj + post_norm`), `10 × 7 280` | 72 800 |
| attention (Q/O + K/V на 5 KV-слоях + QK-нормы) | 335 104 |
| FFN (GeGLU): `8×3×112×160 + 2×3×112×320` | 645 120 |
| нормы слоёв (sandwich `4×112×10` + qk_norm 264 + layer_scale 10) | 4 754 |
| финальная норма | 112 |
| **Итого** | **1 536 130** |

Проверка smoke-метрик: `params.total=1536130`, `trainable=1536130`,
`lookup_embedding=442368` (=114688+327680), `dense_non_lookup=1093762`.

## 3. Тесты, сборки, smoke

### Изменения кода

- `src/nn/config.h`, `src/nn/config.cpp`: `ModelConfig::gemma4_wide()`,
  регистрация `gemma4_wide`/`gemma4-wide` в `by_name()`, обновлён список
  доступных пресетов в тексте ошибки.
- `tests/test_model.cpp`: добавлены:
  - `Model.Gemma4WidePresetMatchesBudget`: валидность, поля конфигурации,
    per-layer head_dim/FFN, shared KV, длина/значения `rope_freqs` (12),
    `parameter_count()==1 536 130`, фактическое число параметров модели,
    `to_string()`, `by_name()`/алиас, `operator==`, неизменность baseline
    `gemma4` (863 754) и `gemma3` (1 535 872);
  - `Model.Gemma4WideForwardKvCacheBackwardCheckpoint`: причинность
    (изменение токена на позиции 13 не влияет на логиты 0..12), полный
    forward == пошаговый `KvCache` (seq 20, допуск 1e-3), конечность backward
    для всех параметров, checkpoint roundtrip (`save_checkpoint`/`read_config`/
    `load_checkpoint`, step 22, логиты побитово совпадают).

### Сборки

- **Clean Debug**: `cmake --build out\build\msvc --target clean` →
  `--build out\build\msvc --target llm_tests --parallel 4` — успешно (92/92,
  exit 0), лог `build_debug.log`.
  - `llm_tests.exe Model`: **пройдено 46, упало 0** (`test_model_debug.log`).
  - `llm_tests.exe Train`: **пройдено 44, упало 0** (`test_train_debug.log`).
- **Clean Release (AVX2)**: `--target clean` → `--build
  out\build\msvc-release-avx2 --parallel 4` — успешно (122/122, exit 0), лог
  `build_release.log`.

### Smoke (2 шага)

Команда: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
`out\build\msvc-release-avx2\train.exe data\tinyshakespeare.txt
data\shakespeare-1024.bpe "gemma4_wide" 2 4 0 1234
out\build\smoke_struct\g4w.llmw`. Exit 0, лог `smoke.log`.

- Модель: `vocab=1024 d_model=112 layers=10 heads=8/1 head_dim=24 ffn=160
  ctx=64 norm=rms/sandwich pos=rope ffn_kind=geglu head_dim_override=24
  emb_scale logit_softcap=30 window=16/5 rope_local=10000 attn_scalar=1
  per_layer_head_dim per_layer_ffn shared_kv=5 ple=32 v_norm layer_scale
  rope_freqs=12 qk_norm tied params=1536130`.
- `params`: **total=1 536 130, trainable=1 536 130**; веса 6.14 MB,
  optimistic/AdamW state ~12.29 MB; checkpoint 6 152 815 байт.
- Валидация (2 шага): **val=6.91281**; top1 1.69%, top5 3.17%, BPB 4.1124.

## 4. 5-сидовый скрининг на reference-протоколе

Протокол (через `run_stage.ps1`, seeds 1234–1238): `Preset=gemma4_wide`,
`Base=gemma4`, `Parent=reference_5seeds/gemma4`, `GradClip=1.0`,
`Lr=0.0003`, `WarmupSteps=101`, `Steps=2000`, `Batch=16`, `Dropout=0`,
`EvalBatches=8`, Release AVX2, 4 потока. Все 5 сидов `exit=0`, `metrics=True`;
`STAGE_DONE`.

### Валидация (`validation_final`)

| seed | gemma4 ref | gemma4_wide | gemma3 ref | Δ wide − gemma4 | Δ wide − gemma3 |
|---:|---:|---:|---:|---:|---:|
| 1234 | 4.02768 | 3.73381 | 3.60010 | −0.29387 | +0.13371 |
| 1235 | 4.03170 | 3.69771 | 3.57327 | −0.33399 | +0.12444 |
| 1236 | 4.00884 | 3.73189 | 3.59045 | −0.27695 | +0.14144 |
| 1237 | 4.07123 | 3.70565 | 3.58721 | −0.36558 | +0.11844 |
| 1238 | 4.02517 | 3.68920 | 3.59202 | −0.33597 | +0.09718 |
| **mean ± std** | **4.03292 ± 0.02311** | **3.71165 ± 0.02022** | **3.58861 ± 0.00980** | **−0.32127** | **+0.12304** |

- `gemma4_wide` vs `gemma4`: Δ val **−0.32127** (sd 0.03555, paired t=−20.21,
  **5/5** лучше).
- `gemma4_wide` vs `gemma3`: Δ val **+0.12304** (sd 0.01691, paired t=+16.27,
  **0/5** лучше; хуже на всех сидах).
- Разрыв `gemma4`–`gemma3` (0.44431) сокращён на 0.32127 (≈72%), но остаётся
  статистически значимым 0.12304 в пользу `gemma3`.

### Метрики скрининга (среднее 5 сидов)

| конфиг | params | acc | top5 | BPB | ctx gain | grad_norm mean/final | update_ratio mean/final | время, с |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma4 ref | 863 754 | 0.23190 | 0.41726 | 2.46201 | 0.07921 | 3.3469 / 3.7799 | 0.001729 / 0.000285 | 307.6 |
| **gemma4_wide** | **1 536 130** | **0.27354** | **0.46935** | **2.26588** | **0.11426** | 3.8396 / 4.5560 | 0.001802 / 0.000293 | 722.7 |
| gemma3 ref | 1 535 872 | 0.28638 | 0.48383 | 2.19077 | 0.16857 | 2.6330 / 3.5233 | 0.004397 / 0.000330 | 524.0 |

`gemma4_wide` улучшает все качественные метрики относительно `gemma4`
(acc +0.04164, top5 +0.05208, BPB −0.19613, ctx +0.03505), но по всем им
уступает `gemma3` (acc −0.01285, top5 −0.01448, BPB +0.07511, ctx −0.05431).

Время по сидам (driver elapsed): 931.1 / 662.4 / 755.5 / 716.6 / 551.4 с
(mean 723.4 с ≈ 12.1 мин). Сид 1234 шёл дольше остальных, т.к. пересекался с
параллельным прогоном Clean Debug `llm_tests.exe Train` (после его завершения
скорость выросла с ~1.5–2.1k до ~2.8–3.7k ток/с).

## 5. Fullval (eval_batches = −1: 44 батча, 44 352 токена)

`fullval/` — чекпоинты `gemma4_wide`; `fullval_ref_gemma4/` — reference-чекпоинты
`gemma4` (посчитаны только на чтение, `reference_5seeds` не менялись);
`protocol_fullval_reference/gemma3/` — reference `gemma3`.

| seed | gemma4 ref fullval | gemma4_wide fullval | gemma3 ref fullval | Δ wide − gemma4 | Δ wide − gemma3 |
|---:|---:|---:|---:|---:|---:|
| 1234 | 4.07863 | 3.81968 | 3.69334 | −0.25895 | +0.12634 |
| 1235 | 4.08104 | 3.78340 | 3.66157 | −0.29764 | +0.12183 |
| 1236 | 4.06063 | 3.80814 | 3.69227 | −0.25249 | +0.11588 |
| 1237 | 4.11924 | 3.79510 | 3.68798 | −0.32414 | +0.10712 |
| 1238 | 4.07683 | 3.77542 | 3.67285 | −0.30140 | +0.10258 |
| **mean ± std** | **4.08327 ± 0.02165** | **3.79635 ± 0.01796** | **3.68160 ± 0.01387** | **−0.28692** | **+0.11475** |

- `gemma4_wide` vs `gemma4`: Δ fullval **−0.28692** (sd 0.03032, t=−21.16,
  **5/5** лучше).
- `gemma4_wide` vs `gemma3`: Δ fullval **+0.11475** (sd 0.00990, t=+25.92,
  **0/5** лучше).
- Разрыв `gemma4`–`gemma3` (0.40167) сужен на 0.28692 (≈71%), но остаётся
  +0.11475 в пользу `gemma3`.

### Полные метрики fullval (среднее 5 сидов)

| конфиг | loss | acc | top5 | BPB | MRR | ctx gain | время, с |
|---|---:|---:|---:|---:|---:|---:|---:|
| gemma4 ref | 4.08327 | 0.22064 | 0.40722 | 2.50203 | 0.31663 | 0.07132 | 41.88 |
| **gemma4_wide** | **3.79635** | **0.25597** | **0.45524** | **2.32621** | **0.35620** | **0.09397** | **16.53** |
| gemma3 ref | 3.68160 | 0.26966 | 0.47014 | 2.25590 | 0.37081 | 0.12719 | 14.96 |

## 6. Вывод

1. **Бюджет — главная, но не единственная причина отставания Gemma 4.**
   При честном бюджете ~1.536M параметров `gemma4_wide` уверенно лучше
   `gemma4` reference: val **−0.32127** (5/5, t=−20.21), fullval **−0.28692**
   (5/5, t=−21.16); улучшены acc, top5, BPB, MRR, context gain.
2. **Но при равном бюджете `gemma4_wide` всё ещё статистически значимо хуже
   `gemma3`**: val **+0.12304** (0/5, t=+16.27), fullval **+0.11475**
   (0/5, t=+25.92); `gemma3` лучше по всем метрикам, включая context gain
   (0.1686 против 0.1143 на val; 0.1272 против 0.0940 на fullval).
   То есть выравнивание бюджета закрывает ~71–72% исходного разрыва
   (0.44431 → 0.12304 по val; 0.40167 → 0.11475 по fullval), но **честный тест
   Gemma 4 не догоняет Gemma 3**: остаётся архитектурный/конфигурационный
   проигрыш ~0.11–0.12 nats.
3. Возможные направления дальнейшего анализа (не проверялись): вклад малого
   скользящего окна (16 против 32), большего числа слоёв (10 против 6),
   shared-KV/PLE/частичного RoPE и конкретной пропорции ширины 112/16-24/160-320
   при том же бюджете.

## 7. Отклонения, проблемы, примечания

- `gemma4_wide` выбран с `d_model=112`, `n_heads=8`, per-layer `head_dim`
  16/24, per-layer FFN 160/320, `ple_dim=32`: это даёт **1 536 130** параметров
  (на 2 меньше цели 1 536 132 и на 258 больше `gemma3`), сохраняя все признаки
  Gemma 4. `rope_freqs` согласован с `head_dim` (`12` пар, первые 4 пары
  вращаются). `d_model=112` не кратен 32; сборка/обучение/eval работают, но
  GGUF-квантование (не входило в задачу) отдельно не проверялось.
- Время обучения вышло больше ожидаемых ~5–8 мин/сид: ~9.2–12.6 мин на сид
  (сид 1234 — 15.5 мин из-за параллельного Clean Debug `llm_tests.exe Train`);
  причина — больший объём вычислений (10 слоёв, 8 голов, шире FFN/PLE) при
  том же протоколе. Протокол и число шагов не менялись.
- Fullval для reference `gemma4` ранее отсутствовал; посчитан в
  `fullval_ref_gemma4/` (только чтение reference-чекпоинтов).
- Baseline `gemma4` не изменялся (изменения только в `src/nn/config.h`,
  `src/nn/config.cpp`, `tests/test_model.cpp`); baseline-тесты зелёные.
- Артефакты: `results/tessera_progress/91_gemma4_wide/` — `experiment.json`,
  `build_debug.log`, `build_release.log`, `test_model_debug.log`,
  `test_train_debug.log`, `smoke.log`, `screening_driver.log`, `summary.py`,
  `seed_1234..1238/`, `fullval/`, `fullval_ref_gemma4/`; лог стадии
  `results/tessera_progress/stage_91_gemma4_wide.log`.
