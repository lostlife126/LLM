# 117_gemma4_wave0 — Gemma4 Lab, Волна 0 (диагностика)

Ветка: `arch/gemma4-lab` (от `2cdc791`). Коммитов нет; ветка не переключалась;
`results/reference_5seeds/`, `PLAN.md`, `README.md`, `results/tessera_progress/README.md`,
`summary.md`, `IDEAS.md` не изменялись. Все новые артефакты — в
`results/tessera_progress/117_gemma4_wave0/` и `results/tessera_progress/117_w0_*`.
Оригинальные пресеты `gemma4`, `gemma4_wide`, `gemma4_moe` не изменялись
(`gemma4_wide` по-прежнему 1 536 130 параметров, `gemma4` — 863 754).

## 1. Что портировано/реализовано в коде

Изменены только 4 файла (не закоммичены):

- `src/nn/config.cpp`
  - портированы из коммита `24ff675` override-ключи:
    - `layer_head_dim=<int>` или список через `:` длины `n_layers` (uniform
      значение также ставит `head_dim_override`);
    - `layer_ffn_hidden=<int>` или список через `:` длины `n_layers` (uniform
      также ставит `ffn_hidden`);
    - `partial_rope=false` — очищает `rope_freqs` (полный RoPE);
    - `sliding_window_off=true` — ставит `sliding_window=0`,
      `sliding_window_pattern=0`, сохраняя `layer_sliding` (локальные
      `rope_theta=10000` и правило `rope_freqs` не меняются; отключается
      только маска окна — внимание становится полным причинным);
  - `validate()`: для `layer_sliding` разрешено `sliding_window == 0`
    (ablation-режим «окно выключено»), как в `24ff675`;
  - новый override-ключ `attn_scale_per_layer=true|false` (bool);
  - `operator==` и `to_string()` учитывают `attn_scale_per_layer`
    (в `to_string()` печатается `attn_per_layer`);
  - MoE-поля и существующие override-ключи не затронуты.
- `src/nn/config.h`
  - добавлено поле `bool attn_scale_per_layer = false;` рядом с
    `attn_scale_scalar` (по умолчанию выключено — поведение не меняется).
- `src/nn/model.cpp`
  - `Attention::forward` и `Attention::forward_mla`: если
    `attn_scale_per_layer`, масштаб внимания слоя = `1/sqrt(head_dim слоя)`
    (`layer_head_dim_at(layer_)`; для MLA — `layer_head_dim_at + mla_rope_dim`),
    иначе прежняя логика (`attn_scale_scalar` > 0 → `1/sqrt(attn_scale_scalar)`,
    иначе `1/sqrt(head_dim)`).
- `tests/test_model.cpp`
  - `Model.Gemma4WideAblationOverrides`: проверяет все override-пресеты
    (`ple_off`, `shared_kv_off`, `partial_rope=false`, `uniform_hd24`,
    `v_norm=false`, `layer_output_scale=false`, `final_logit_softcapping=0`,
    `layer_ffn_hidden=192`, `sliding_window_off=true`), их `validate()`,
    точные `parameter_count()` и семантику полей; проверяет фактическое
    `parameter_count()` модели на уменьшенном `uniform_hd24`.
  - `Model.Gemma4PerLayerAttentionScale`: проверяет парсинг/`validate()`/
    `operator==`/`to_string()`, что `attn_scale_per_layer` не меняет число
    параметров, что forward с пер-слойным масштабом отличается от глобального
    `attn_scale_scalar=24`, и GQA2-компенсацию (`params=1 536 018`).

## 2. Сборка, тесты, smoke

- **Release AVX2**: `out/build/msvc-release-avx2`, сборка через
  `vcvars64.bat` + CMake (`115_build_rel.bat`), exit 0
  (`build_rel.log`).
- `llm_tests.exe Model`: **пройдено 53, упало 0**, exit 0
  (`test_model_rel.log`).
- `llm_tests.exe Train`: **пройдено 49, упало 0**, exit 0
  (`test_train_rel.log`).
- **Smoke** (2 шага, batch 16, dropout 0, seed 1234, `train.exe` прямо,
  без env lr/clip; логи `smoke/*.log`, чекпоинты `smoke/*.llmw`):

| smoke-конфиг | override | exit | params (факт) | примечание |
|---|---|---:|---:|---|
| `layer_scale_off` | `gemma4_wide:layer_output_scale=false` | 0 | 1536120 | −10 скаляров layer_scale |
| `softcap_off` | `gemma4_wide:final_logit_softcapping=0` | 0 | 1536130 | logit_softcap отсутствует в model |
| `sliding_off` | `gemma4_wide:sliding_window_off=true` | 0 | 1536130 | window=0, rope_local=10000 сохранён |
| `uniform_ffn192` | `gemma4_wide:layer_ffn_hidden=192` | 0 | 1536130 | 8×160+2×320 = 10×192 |
| `gqa2_scale24` | `gemma4_wide:n_kv_heads=2,attn_scale_scalar=24,layer_ffn_hidden=153:153:153:153:318:153:153:153:153:319` | 0 | 1536018 | heads=8/2, attn_scalar=24 |
| `perscale` | `gemma4_wide:attn_scale_per_layer=true` | 0 | 1536130 | в model `attn_per_layer` |
| `partial_rope_false` | `gemma4_wide:partial_rope=false` | 0 | 1536130 | rope_freqs отсутствует |
| `uniform_hd24` | `gemma4_wide:layer_head_dim=24` | 0 | 1658082 | только smoke (без компенсации бюджета) |

## 3. Протокол

Все 8 основных прогонов — **reference-протокол**: TinyShakespeare,
`data/shakespeare-1024.bpe`, 2000 шагов, batch 16, seq 64, dropout 0,
`eval_batches=8`, `lr=3e-4`, `grad_clip=1`, `warmup=101`, `wd=0.1`,
Release AVX2, 4 потока, сиды 1234 и 1235. Проверено по каждому
`*.metrics.json` (`training`: `max_learning_rate=0.0003`, `grad_clip=1`,
`warmup_steps=101`, `weight_decay=0.1`, `eval_batches=8`, `steps_run=2000`,
`batch_size=16`). Исключения — D1/D2 (там меняются lr/clip по ТЗ) и
опциональный `w201` (warmup=201).

Все прогоны запускались по 2 обучения параллельно (как в D19), поэтому
`runtime.seconds` в 1.5–2.5 раза больше одиночных. Все exit=0, все
`experiment.json` сохранены в `results/tessera_progress/117_w0_*/experiment.json`.

## 4. Результаты A–C (`gemma4_wide`, 2 сида)

Базы для сравнения:
- `gemma4_wide` (2 сида): **3.73381 / 3.69771 → 3.71576 ± 0.02553**
  (acc 0.27189, top5 0.46894, BPB 2.26839);
- `gemma4_wide:attn_scale_scalar=24` (2 сида): **3.65881 / 3.63053 →
  3.64467 ± 0.02000** (acc 0.28020, top5 0.47948, BPB 2.22499).
  Δ в таблице — к средним 3.71576 (wide) и 3.64467 (scale24); в скобках —
  по сидам 1234/1235.

| вариант | override | params | s1234 | s1235 | mean ± std | Δ wide (s1234/s1235; mean) | Δ scale24 (s1234/s1235; mean) | acc | top5 | BPB | сек (ср.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma4_wide` (база) | — | 1536130 | 3.73381 | 3.69771 | 3.71576 ± 0.02553 | — | — | 0.27189 | 0.46894 | 2.26839 | — |
| `scale24` (база) | `attn_scale_scalar=24` | 1536130 | 3.65881 | 3.63053 | 3.64467 ± 0.02000 | −0.07109 | — | 0.28020 | 0.47948 | 2.22499 | — |
| **A1** `layer_scale_off` | `layer_output_scale=false` | 1536120 | 3.73338 | 3.70203 | 3.71771 ± 0.02217 | −0.00043/+0.00432; **+0.00195** | +0.07457/+0.07150; **+0.07304** | 0.27214 | 0.46677 | 2.26958 | 1106.9 |
| **A2** `softcap_off` | `final_logit_softcapping=0` | 1536130 | 3.71595 | 3.68031 | 3.69813 ± 0.02520 | −0.01786/−0.01740; **−0.01763** | +0.05714/+0.04978; **+0.05346** | 0.27604 | 0.46906 | 2.25763 | 1107.9 |
| **A3** `sliding_off` | `sliding_window_off=true` | 1536130 | 3.66207 | 3.63692 | 3.64949 ± 0.01778 | −0.07174/−0.06079; **−0.06627** | +0.00326/+0.00639; **+0.00483** | 0.27641 | 0.47681 | 2.22794 | 1173.3 |
| **A4** `uniform_ffn192` | `layer_ffn_hidden=192` | 1536130 | 3.73661 | 3.68232 | 3.70946 ± 0.03839 | +0.00280/−0.01539; **−0.00630** | +0.07780/+0.05179; **+0.06480** | 0.27375 | 0.46677 | 2.26455 | 1095.5 |
| **B** `gqa2_scale24` | `n_kv_heads=2,attn_scale_scalar=24,layer_ffn_hidden=153:153:153:153:318:153:153:153:153:319` | 1536018 | 3.64378 | 3.64343 | 3.64360 ± 0.00025 | −0.09003/−0.05428; **−0.07215** | −0.01503/+0.01290; **−0.00106** | 0.28051 | 0.47563 | 2.22435 | 1125.5 |
| **C** `perscale` | `attn_scale_per_layer=true` | 1536130 | 3.65599 | 3.62493 | 3.64046 ± 0.02196 | −0.07782/−0.07278; **−0.07530** | −0.00282/−0.00560; **−0.00421** | 0.28082 | 0.48041 | 2.22243 | 1076.1 |

Для контекста (D19, 2 сида, Δ к `gemma4_wide` 3.71576):
`ple_off` **+0.13461** (0/2, PLE полезен); `shared_kv_off` **−0.01639**;
`full_rope` **−0.01211**; `uniform_hd24` **+0.01984** (per-layer head_dim
полезен); `v_norm_off` (5с) **−0.00777**; `norm_gemma` **−0.00347**;
`combo3` **+0.00206**; `combo_attn_vnorm` **−0.05985**;
`attn_scale24` **−0.07109**.

### Выводы по A

- **A1 `layer_output_scale=false`** — **нейтрально** (+0.002, знак смешанный
  по сидам: −0.0004 / +0.0043). `layer_output_scale` не является причиной
  разрыва; отключать не обязательно.
- **A2 `final_logit_softcapping=0`** — **слабо полезно**: −0.0176 на обоих
  сидах (2/2). Softcap=30 на `gemma4_wide` немного вредит; отключение
  закрывает ~25% разрыва wide→scale24. Стоит проверить в комбинациях.
- **A3 `sliding_window_off=true`** — **крупный эффект**: −0.0663 на обоих
  сидах (2/2), практически достигает уровня `scale24` (+0.0048 к нему;
  закрывает ~93% разрыва wide→scale24). Полное причинное внимание (без окна
  16) на `gemma4_wide` существенно полезнее; локальная `rope_theta=10000`
  и per-layer `head_dim` при этом сохранены. Цена — больше времени на
  локальных слоях (1173 с против ~1100 с в среднем под параллельной
  нагрузкой; на 2 параллельных процессах разброс велик).
- **A4 `uniform_ffn192`** — **нейтрально/слабо полезно** (−0.0063; по сидам
  +0.0028 / −0.0154, 1/2). Перераспределение FFN 160/320 → 192/192 при том
  же бюджете не даёт устойчивого выигрыша; как причина разрыва не значимо.

Итог по фичам `gemma4_wide`: **вредят** (по убыванию вклада в разрыв):
`attn_scale_scalar=1` (−0.071 при scale24), `sliding_window` (−0.066 при
выключении), `final_logit_softcapping=30` (−0.018), `shared_kv` (−0.016),
`partial RoPE` (−0.012), `v_norm` (−0.008), `norm=kRmsNorm` vs `kGemmaRmsNorm`
(−0.003); **полезны**: `PLE` (+0.135 при удалении), per-layer `head_dim`
(+0.020 при uniform); **нейтральны**: `layer_output_scale` (+0.002),
per-layer FFN 160/320 vs uniform 192 (−0.006).

### Выводы по B (GQA2 vs MQA1 на scale24)

Добавка K/V при `n_kv_heads 1→2`: только у слоёв с собственными KV (0–3
локальные `head_dim=16`, слой 4 глобальный `head_dim=24`):
`Σ 2 * d_model * n_kv_heads * head_dim = 2*112*1*(4*16+24) = 19 712`
параметров. FFN компенсирован на −59 единиц ширины
(`59 * 3 * 112 = 19 824`), ширины слоёв
`153:153:153:153:318:153:153:153:153:319` (сумма 1861 против 1920).
Итог `params = 1 536 018` (−112 к базе, −0.007%).

Результат: **3.64378 / 3.64343 → 3.64360 ± 0.00025**; к `scale24`
**−0.00106** (по сидам −0.01503 / +0.01290, 1/2) — **выигрыша нет**,
в пределах шума. GQA2 не улучшает качество на этом бюджете и вдвое
увеличивает KV-кэш по головам (2 KV-головы против 1); оставлять MQA1.
Примечательно малый разброс сидов (0.00025), но среднее не лучше scale24.

### Выводы по C (per-layer attention scale)

`attn_scale_per_layer=true`: локальные слои (`head_dim=16`) получают
масштаб `1/4 = 0.25` вместо `1/sqrt(24)=0.204`, глобальные (`head_dim=24`)
остаются `1/sqrt(24)`.

Результат: **3.65599 / 3.62493 → 3.64046 ± 0.02196**; к `scale24`
**−0.00421** (по сидам −0.00282 / −0.00560, **2/2 лучше**, но величина мала
и сопоставима с шумом 2 сидов); к `gemma4_wide` −0.07530. Это чуть лучше
глобального scale24 и не требует подбора скаляра под per-layer head_dim.
Рекомендация: проверить на 5 сидах и в комбинации с `sliding_window_off`;
пока считать кандидатом с малым положительным эффектом.

## 5. D. LR/clip-чувствительность оригинальной `gemma4`

2×2 фактор на reference-протоколе (2000 шагов, warmup=101, wd=0.1,
eval_batches=8, batch 16, dropout 0; проверено по metrics). `control90` —
существующий matched control `90_gemma4_control` (тот же протокол:
warmup_steps=101, weight_decay=0.1, eval_batches=8; 5 сидов
3.55903 ± 0.01585, 2 сида 1234/1235 = 3.56726/3.54171).

| lr / clip | источник | s1234 | s1235 | mean ± std (2 сида) | Δ к ref lr3/clip1 (2с: 4.02969) | Δ к control90 (3.55449) |
|---|---|---:|---:|---:|---:|---:|
| lr=3e-4, clip=1 | ref `reference_5seeds/gemma4` (эндпоинт из ТЗ) | 4.02768 | 4.03170 | 4.02969 ± 0.00284 | — | +0.47520 |
| **D1** lr=7e-4, clip=1 | `117_w0_g4_lr7_clip1` (новый) | 3.57185 | 3.53074 | 3.55130 ± 0.02907 | **−0.47839** | −0.00319 |
| **D2** lr=3e-4, clip=5 | `117_w0_g4_lr3_clip5` (новый) | 4.03162 | 4.01838 | 4.02500 ± 0.00936 | −0.00469 | +0.47051 |
| lr=7e-4, clip=5 | `90_gemma4_control` (matched control) | 3.56726 | 3.54171 | 3.55449 ± 0.01807 | −0.47520 | — |
| опц. lr=7e-4, clip=5, warmup=201 | `117_w0_g4_lr7_clip5_w201` | 3.55202 | 3.54066 | 3.54634 ± 0.00803 | −0.48335 | −0.00815 |

Метрики D1/D2 (среднее 2 сидов):

| прогон | acc | top5 | BPB | сек (ср.) |
|---|---:|---:|---:|---:|
| D1 `g4_lr7_clip1` | 0.28621 | 0.48252 | 2.16799 | 620.0 |
| D2 `g4_lr3_clip5` | 0.23450 | 0.42045 | 2.45718 | 617.1 |
| ref lr3/clip1 (5с, для справки) | ~0.2243–0.2370 | — | 2.45881–2.48540 | — |
| control90 (5с, для справки) | 0.28199 | 0.48013 | 2.17271 | 340.5* |
| D3 w201 (опц.) | 0.28485 | 0.48438 | 2.16497 | 341.0 |

\* время control90 приведено для одиночных прогонов, не под параллельной
нагрузкой; D1/D2/D3 — под одиночным запуском (D1/D2 ~620 с/сид, D3 ~341 с/сид).

**Вывод D:** причина разницы **4.03 vs 3.56 — learning rate, а не grad_clip**:
- при `lr=3e-4` clip 5 даёт 4.02500 против 4.02969 у clip 1 (Δ −0.0047,
  в пределах шума) — clip почти не влияет;
- при `lr=7e-4` clip 1 даёт 3.55130 против 3.55449 у clip 5 (Δ −0.0032,
  в пределах шума) — clip снова почти не влияет;
- переход `lr 3e-4 → 7e-4` даёт **−0.475…−0.478** (огромный эффект,
  acc/top5/BPB тоже сильно лучше: 0.286/0.483/2.168 против
  0.235/0.420/2.457).

`gemma4` на reference-протоколе (lr=3e-4) просто недообучен; screening-протокол
с lr=7e-4 гораздо ближе к оптимуму. Clip 1 vs 5 на этих числах неразличим.
Warmup=201 (опциональный прогон D3) даёт 3.54634 ± 0.00803 против
3.55449 ± 0.01807 у warmup=101 (Δ −0.00815, оба сида чуть лучше:
3.55202 < 3.56726 и 3.54066 < 3.54171) — эффект мал и в пределах шума
2 сидов; он также не объясняет разницу 4.03 vs 3.56. Warmup=101 оставить
базовым, warmup=201 — кандидат на проверку 5 сидами, не более.

## 6. Рекомендации для Волны 1

1. **Комбинации победителей на `gemma4_wide`**: `sliding_window_off=true`
   (−0.066) + `attn_scale_scalar=24` или `attn_scale_per_layer=true`
   (−0.075) + `final_logit_softcapping=0` (−0.018) и, возможно,
   `v_norm=false` (−0.008) / `partial_rope=false` (−0.012) /
   `shared_kv_layers=0` (−0.016). Проверить аддитивность: оба главных
   эффекта (окно и масштаб) могут частично перекрываться; если комбинация
   даст < 3.60 — это главный кандидат. `uniform_ffn=192` и
   `layer_output_scale=false` не приоритетны (нейтральны).
2. **`attn_scale_per_layer`**: 2/2 сида лучше глобального scale24, но эффект
   мал (−0.004); прогнать 5 сидов и комбинацию со `sliding_window_off`,
   а также проверить на оригинальной `gemma4` (там 16/32; при lr=7e-4 и
   scale=1 разница масштаба ещё больше). Если 5 сидов подтвердят — заменить
   ручной `attn_scale_scalar` на пер-слойный для Gemma4-пресетов.
3. **GQA2 не нужен**: −0.001 к scale24 (в шуме), KV-кэш хуже; оставить MQA1.
4. **Протокол**: для `gemma4` использовать lr=7e-4 (clip 1 или 5 — без
   разницы); reference lr=3e-4 искажает сравнение архитектур (gemma4 4.03
   vs screening 3.56). Для честного сравнения фич ширины с gemma3/другими
   пресетами — либо единый screening-протокол, либо проверять lr-чувствительность
   и других пресетов (gemma4_wide scale24 на lr3 может тоже выиграть от lr7).
   Warmup 101 достаточен; w201 — опциональная проверка.
5. **5 сидов + fullval** для топ-комбинации(й) Волны 1; на 2 сидах разброс
   по сидам ~0.02, поэтому эффекты <0.01 требуют добора.

## 7. Артефакты

- `results/tessera_progress/117_w0_wide_layer_scale_off/` — experiment.json, seed_1234/1235 (+ train.log, metrics, checkpoint).
- `results/tessera_progress/117_w0_wide_softcap_off/`
- `results/tessera_progress/117_w0_wide_sliding_off/`
- `results/tessera_progress/117_w0_wide_uniform_ffn192/`
- `results/tessera_progress/117_w0_wide_gqa2_scale24/`
- `results/tessera_progress/117_w0_wide_perscale/`
- `results/tessera_progress/117_w0_g4_lr7_clip1/`
- `results/tessera_progress/117_w0_g4_lr3_clip5/`
- `results/tessera_progress/117_w0_g4_lr7_clip5_w201/` (опциональный D3)
- `results/tessera_progress/117_gemma4_wave0/`:
  - `experiment.md` (этот отчёт);
  - `analyze_wave0.py`, `summary_wave0.json` (сводка по 2 сидам, baselines, Δ);
  - `run_wave0.ps1`, `run_117_w0_*.ps1`, `wave0_driver.log`, `out_*.log`;
  - `build_rel.log`, `test_model_rel.log`, `test_train_rel.log`;
  - `smoke/*.log`, `smoke/*.llmw`.

## 8. Отклонения/проблемы

- Коммитов нет; ветка не переключалась. Оригинальные пресеты не менялись.
- `layer_head_dim`, `layer_ffn_hidden`, `partial_rope`, `sliding_window_off`
  портированы из `24ff675` (D19); `attn_scale_per_layer` добавлен на этой
  ветке (в D19 его не было). Конфликтов с MoE-полями нет.
- `uniform_hd24` в smoke запускался без компенсации бюджета (params 1 658 082) —
  только проверка парсинга/validate/forward; в экспериментах A его нет
  (это абляция D19).
- Прогоны A–D выполнялись по 2 параллельных обучения на 4-потоковой машине;
  время в таблицах — фактическое под нагрузкой (для D1/D2/D3 — одиночный
  запуск, ~610–625 с/сид).
- Опциональный `117_w0_g4_lr7_clip5_w201` (warmup=201, lr=7e-4, clip=5)
  успешно завершён (2 сида, exit=0), числа отражены в таблице D и
  `summary_wave0.json`.
