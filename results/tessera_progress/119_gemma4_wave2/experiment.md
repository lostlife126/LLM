# Gemma4 Lab — Волна 2 (структурные улучшения), 119_gemma4_wave2

Ветка `arch/gemma4-lab`, база коммит `39ed69a` (Волны 0–1). Оригинальный пресет `gemma4` не изменялся; все новые опции по умолчанию выключены (поведение старых конфигов сохранено).

## 1. Что реализовано в коде

Файлы (не закоммичено):
- `src/nn/config.h`, `src/nn/config.cpp`:
  - `ple_shared_table` (bool): одна общая таблица PLE `(vocab x ple_dim)` вместо `(vocab x n_layers*ple_dim)`. Проекция скрытого состояния (`n_layers*ple_dim`), norm и per-layer гейты/проекции остаются как были; во все слои идёт срез таблицы с offset=0. Экономия для `gemma4_wide`: `1024*9*32 = 294 912` параметров (`1 536 130 -> 1 241 218`).
  - `moe_layer_mask` (int64, бит i = слой i использует MoE; 0 = все слои). `layer_uses_moe(layer)`, учёт в `parameter_count()`, `Block` (конструктор/forward/lora/merge/freeze/collect), валидация.
  - `moe_expert_choice` (bool): expert-choice routing. Capacity на эксперта `ceil(tokens*top_k/n_experts)`, каждый эксперт выбирает top-capacity токенов по своему скору; гейты `scores * mask` без top-k нормализации на токен (routed_scale сохраняется).
  - `mod_capacity` (float, `[0,1)`): прототип Mixture-of-Depths. На слой добавляется `mod_router_` (`Linear(d_model,1)` без bias), выбираются top-`floor(seq*cap)` токенов на каждую строку батча по sigmoid-скору, остальные — residual passthrough; маска detached, гейт дифференцируем. `parameter_count` добавляет `d_model` на слой (`+1 120` для `gemma4_wide`).
  - override-ключи: `ple_shared_table=true|false`, `mod_capacity=<float>`, `moe_layer_mask=<int>`, `moe_expert_choice=true|false`; `to_string()`/`operator==` обновлены.
- `src/serialize/checkpoint.cpp`: `kVersion=24`; пишутся/читаются 4 новых поля (`ple_shared_table`, `moe_layer_mask`, `moe_expert_choice`, `mod_capacity`). Старые v22/v23 читаются (новые поля по умолчанию).
- `src/nn/model.h`, `src/nn/model.cpp`:
  - PLE shared table (см. выше).
  - `Model::ple_embedding_values()` / `set_ple_embedding_values()` для PLE-PPMI init.
  - MoD-роутер и гейтирование FFN/MoE выхода в `Block::forward`.
  - MoE expert-choice, per-layer MoE.
- `src/nn/emb_init.h`, `src/nn/emb_init.cpp`: `apply_ple_init_from_file(Model*, path, target_rms, PleInitStats*)` — читает float32 `(vocab x source_dim)` (source_dim определяется по размеру файла), берёт первые `ple_dim` колонок, нормирует RMS на `target_rms` (по умолчанию 0.04), заполняет одну общую таблицу или повторяет срез по слоям. `PleInitStats`.
- `apps/train.cpp`: env `LLM_PLE_INIT` (путь), `LLM_PLE_INIT_RMS` (по умолчанию 0.04). `LLM_EMB_INIT` (PPMI token_embedding) сохранён.
- `tests/test_model.cpp`: `Gemma4Wave2StructuralOverrides` (params, to_string, shared PLE/MoD/MoE mask/EC smoke, checkpoint v24 roundtrip). `tests/test_emb_init.cpp`/`tests/test_train.cpp`: обновлены под kVersion=24 и v24_fields.

Ограничения/отклонения:
- `LLM_PLE_INIT` применяется только к `per_layer_embedding_` (не к `per_layer_model_proj_`); PLE-PPMI experiment = `LLM_EMB_INIT` (token) + `LLM_PLE_INIT` (PLE table), rms 0.04.
- `glema4` original not touched; defaults unchanged; `gemma4_wide`/`gemma4_moe` unchanged by default.
- Контекстный/n-gram PLE из `main` (`a1cc4f5`, 1330 строк, HC/conv/KV-кэши) в Волне 2 не портирован — отложен на Волну 3 (см. ниже).
- MoD: выбор top-capacity идёт по строке батча по всей длине seq (маска detached; гейт через sigmoid); это прототип, не финальная causal-схема.

## 2. Сборка, тесты, smoke

- Бинарь: `out/build/w2rel/{train.exe,eval_checkpoint.exe,llm_tests.exe}`, Release AVX2 (`/arch:AVX2 /O2`, Ninja/MSVC 19.52). Основной `out/build/msvc-release-avx2` обновляется копированием скриптом очереди после завершения текущих обучений (см. ниже).
- Тесты: `llm_tests.exe Model` — exit 0; `llm_tests.exe Train` — exit 0 (после правки ожидаемого kVersion=24/полей в тестах; 47 passed, 2 failed в первой сборке из-за kVersion, исправлено).
- Smoke (2 шага, seed 1234, `results/tessera_progress/119_gemma4_wave2/smoke/`): `ple_shared` exit=0, `moe_ec` exit=0, `ple_init` (LLM_EMB_INIT+LLM_PLE_INIT) exit=0, `mod` exit=0. Логи: `smoke/*.log`.

## 3. Эксперименты

### Уже запущенные/выполняющиеся
Протокол ref: 2000 шагов, batch 16, seq 64, dropout 0, eval_batches 8, lr=3e-4, clip=1, warmup=101, wd=0.1, Release AVX2, 4 потока. lr=7e-4 варианты: clip=5, lr=7e-4 (matched только между собой).

На 11:28 запущены (lr7e-4 clip5, matched между собой):
- `119_w2_wide_lr7e-4_ctrl` — `gemma4_wide`, seeds 1234,1235: **3.44383 / 3.43300, mean 3.43841 ± 0.00766** (2с, завершено).
- `119_w2_wide_perscale_lr7e-4` — `gemma4_wide:attn_scale_per_layer=true`, seeds 1234,1235: **3.42238 / 3.38885, mean 3.40562 ± 0.02371** (2с, завершено).

В очереди (`results/tessera_progress/119_gemma4_wave2/run_queue_w2.ps1`, запущен в фоне, ждёт завершения train-процессов, копирует w2rel бинари в основной build и запускает пары последовательно, логи `queue_w2.log` / `out_*.log`):
1. `119_w2_wide_perscale_lr7e-4_ppmi` (`perscale` + `LLM_EMB_INIT` r112 rms04, lr7e-4 clip5, seeds 1234,1235) + `119_w2_perscale_untied_ppmi` (`perscale untied budget` из Волны 1 + PPMI, ref, seeds 1234,1235).
2. `119_w2_perscale_kvrank4_ppmi_budget` (`perscale, shared_kv_rank=4, layer_ffn_hidden=160:160:160:160:319:160:160:160:160:317`, strict-budget 1 536 194, + PPMI, ref) + `119_w2_perscale_pleshared_ppmi` (`perscale, ple_shared_table=true` + PPMI, ref, params 1 241 218).
3. `119_w2_perscale_pleinit_ppmi` (`perscale` + `LLM_EMB_INIT` + `LLM_PLE_INIT` r112 rms04, ref) + `119_w2_perscale_ple16_ppmi` (`perscale, ple_dim=16` + PPMI, params 1 318 514, ref).
4. `119_w2_moe_perscale_top4_ppmi` (`gemma4_moe:attn_scale_per_layer=true,top_k_experts=4` + PPMI, ref) + `119_w2_moe_16e_top4_h11_ppmi` (`gemma4_moe:attn_scale_per_layer=true,n_routed_experts=16,top_k_experts=4,moe_ffn_hidden=11` + PPMI, ref; params ≈1 537 330).

Результаты этих run'ов появятся в `seed_*/` и читаются скриптом `summary_w2.py <names>`; на момент записи отчёта они ещё не завершены.

### Результаты Волны 2 (2-сидовый скрининг завершён 15:12)
| Эксперимент | Протокол | Seeds | Per-seed val | Mean ± std | Δ / комментарий |
|---|---|---|---|---|---|
| `119_w2_wide_lr7e-4_ctrl` (`gemma4_wide`) | lr7e-4 clip5 | 1234,1235 | 3.44383 / 3.43300 | 3.43841 ± 0.00766 | matched control |
| `119_w2_wide_perscale_lr7e-4` | lr7e-4 clip5 | 1234,1235 | 3.42238 / 3.38885 | 3.40562 ± 0.02371 | −0.03279 к control; −0.00907 к `scale24 lr7e-4` |
| `119_w2_wide_perscale_lr7e-4_ppmi` | lr7e-4 clip5 + PPMI | 1234,1235 | 3.38802 / 3.38036 | **3.38419 ± 0.00542** | **лучший результат всего gemma4**; −0.02143 к perscale lr7e-4 без PPMI; −0.12892 к `perscale+PPMI` ref (3.51311); −0.01979 к `gemma3` screening (3.40398) |
| `119_w2_perscale_untied_ppmi` | ref + PPMI | 1234,1235 | 3.53449 / 3.52747 | 3.53098 ± 0.00496 | −0.06369 к `perscale+untied budget` (3.59467), но +0.01787 к `perscale+PPMI` (3.51311) |
| `119_w2_perscale_kvrank4_ppmi_budget` | ref + PPMI, strict budget (params 1 536 194) | 1234,1235 | 3.51289 / 3.49963 | **3.50626 ± 0.00938** | −0.00685 к `perscale+PPMI` (3.51311) / −0.01435 к первым 2 сидам базы (3.52061); −0.13208 к `perscale+kvrank4` без PPMI (3.63834) |
| `119_w2_perscale_pleshared_ppmi` | ref + PPMI, `ple_shared_table=true`, params **1 241 218** | 1234,1235 | 3.51413 / 3.50850 | **3.51132 ± 0.00398** | −0.00179 к `perscale+PPMI` (3.51311, в пределах шума) при −294 912 параметрах (−19.2%) — сильный efficiency-результат |
| `119_w2_perscale_pleinit_ppmi` | ref + `LLM_PLE_INIT` r112 rms0.04 + PPMI token | 1234,1235 | 3.52437 / 3.51218 | 3.51828 ± 0.00862 | +0.00517 к `perscale+PPMI` (3.51311) — PLE-PPMI init не помогает (в пределах/чуть хуже) |
| `119_w2_perscale_ple16_ppmi` | ref + PPMI, `ple_dim=16`, params **1 318 514** | 1234,1235 | 3.52912 / 3.52973 | 3.52942 ± 0.00043 | +0.01631 к `perscale+PPMI`, несмотря на −217 616 параметров — хуже; `ple_dim=32` нужен |
| `119_w2_moe_perscale_top4_ppmi` | ref + PPMI, `gemma4_moe:attn_scale_per_layer=true,top_k_experts=4`, params 1 535 090 | 1234,1235 | 3.55049 / 3.52627 | 3.53838 ± 0.01713 | −0.00466 к `gemma4_moe combo+PPMI` (3.54304, шум); +0.02527 хуже dense `perscale+PPMI` (3.51311) |
| `119_w2_moe_16e_top4_h11_ppmi` | ref + PPMI, 16 routed top4 h11, params ≈1 537 330 | 1234,1235 | 3.55228 / 3.54840 | 3.55034 ± 0.00274 | +0.01196 хуже `moe perscale top4` (3.53838); fine-grained 16 экспертов не помогает |

Ключевые выводы:
- **Новый лучший gemma4-результат:** `gemma4_wide:attn_scale_per_layer=true` + PPMI rms0.04 + **lr=7e-4 clip=5**: **3.38419 ± 0.00542** (2с) — лучше всех Волн 0–2 и `gemma3` screening control (3.40398). PPMI даёт −0.0214 поверх луча perscale lr7e-4; перспектива — 5 сидов + fullval (запущено).
- **PLE 2.0:** `ple_shared_table=true` сохраняет качество `perscale+PPMI` (3.5113 vs 3.5131) при сокращении модели на 294 912 параметров (до 1.241M) → лучший efficiency-вариант; PLE-PPMI init и `ple_dim=16` не дают выигрыша; `ple_dim=64` не запускался (дорогая бюджет-компенсация).
- **PPMI + untied:** PPMI помогает untied (−0.064), но untied всё равно хуже tied `perscale+PPMI` (+0.018).
- **PPMI + kvrank4 strict-budget:** 3.50626 (2с) — небольшое улучшение над `perscale+PPMI` (−0.0069, шум/на грани), явно лучше kvrank4 без PPMI; перспективно для проверки 5 сидов.
- **MoE глубже:** perscale+top4+PPMI ≈ combo+PPMI (3.538 vs 3.543), но хуже dense; 16 экспертов top4 h11 хуже (3.550). Dense остаётся лучшим.
- **lr7e-4 matched:** control 3.43841, perscale 3.40562 (+PPMI 3.38419) — lr/clip даёт большой самостоятельный буст (~−0.27 к ref baseline), perscale и PPMI складываются с ним.

### Доборы 5 сидов (завершены 16:07–16:08)
| Эксперимент | Seeds | Per-seed val | Mean ± std | Δ |
|---|---|---|---|---|
| `119_w2_wide_perscale_lr7e-4_ppmi` | 1234–1238 | 3.38802 / 3.38036 / 3.40096 / 3.38517 / 3.36575 | **3.38405 ± 0.01276** | −0.12906 к `perscale+PPMI` 5с (3.51311); −0.01993 к `gemma3` screening 5с (3.40398); −0.03064 к `scale24 lr7e-4` 2с (3.41469) |
| `119_w2_perscale_pleshared_ppmi` | 1234–1238 | 3.51413 / 3.50850 / 3.52641 / 3.51699 / 3.51334 | **3.51587 ± 0.00663** | +0.00276 к `perscale+PPMI` 5с (3.51311, в пределах шума) при 1 241 218 параметрах (−294 912 / −19.2%) |

### Fullval (eval_checkpoint, 5 сидов, завершён 16:10:59)
| Эксперимент | Per-seed fullval loss | Mean ± std | Δ к `perscale+PPMI` fullval (3.60855 ± 0.00695) |
|---|---|---|---|
| `119_w2_wide_perscale_lr7e-4_ppmi` | 3.50967 / 3.49710 / 3.50428 / 3.50417 / 3.48540 | **3.50012 ± 0.00936** | **−0.10843** — новый лучший gemma4 fullval; лучше `gemma3` screening/ref? −0.19148 к gemma3 ref 3.68160, −0.10843 к perscale+PPMI 3.60855; лучше `moE combo+PPMI` 3.63511 на −0.13499 |
| `119_w2_perscale_pleshared_ppmi` | 3.61450 / 3.61349 / 3.60429 / 3.61500 / 3.60771 | **3.61100 ± 0.00475** | +0.00245 (в пределах шума) при 1 241 218 параметрах (−294 912 / −19.2%) |

Файлы: `results/tessera_progress/119_gemma4_wave2/fullval/{pleshared,best_lr7e4_ppmi}_s*.json` (44352 токена, 44 батча; sanity-метрики в том же JSON).

### Опорные значения (для сравнения)
- Baseline `gemma4_wide` (ref): 5с val 3.71165 ± 0.02022, fullval 3.79635; `scale24`: 3.65246 ± 0.01488 / 3.74064.
- Волна 1: `perscale+PPMI` 5с val **3.51311 ± 0.00926**, fullval **3.60855 ± 0.00695**; `perscale+untied budget` 3.59467 ± 0.01156 / 3.68910 ± 0.01051; `perscale+shared_kv_rank=4` 3.63834 ± 0.01027 / 3.72938 ± 0.01097; `moE combo+PPMI` 3.54304 / 3.63511; `scale24 lr7e-4 clip5` 3.41469 ± 0.03203 (2с, другой протокол).
- Screening lr7e-4 clip5 (Волна 1): `gemma3` 3.40398 ± 0.01507; `gemma4` 3.55903 ± 0.01585.

### Запланировано/не выполнено (из-за времени)
- доборы 5 сидов + fullval для позитивов — по мере получения результатов;
- `ple_dim=64` (бюджет-компенсация FFN нереальна без сильного урезания: +435 232 параметров = ~1295 единиц FFN-ширины из 1920 суммарно; оставлено на отдельную проработку / shared PLE);
- MoE: `top_k_experts=8` (params 1 535 090), `n_shared_experts=2` (h19 ≈1 538 450 / h18 ≈1 504 850), MoE только в глобальных слоях (`moe_layer_mask=528`), `moe_sigmoid_score=false,moe_aux_loss_coef=0.01`, `moe_routed_scale=1.0`, `gamma=0` — опции готовы, прогоны не запускались; expert-choice 2 сида — не запускались;
- MoD 2 сида (`mod_capacity=0.5` на perscale) — код и smoke готовы, прогоны не запускались;
- контекстный/n-gram PLE (Qwen4-стиль из `main:a1cc4f5`) — отложен на Волну 3: порт требует autograd/ops/conv1d/KV-кэш/HC-трек (~1330 строк в 17 файлах), не укладывается в 1.5–2 ч.
- `LLM_PLE_INIT` отдельный тест в `tests/test_emb_init.cpp` не добавлен (smoke ple_init прошёл exit=0).

## 4. Выводы

- **Новый лучший gemma4-результат:** `gemma4_wide:attn_scale_per_layer=true` + PPMI rms0.04 + **lr=7e-4 clip=5**: 5с val **3.38405 ± 0.01276**, fullval **3.50012 ± 0.00936**. Лучше `perscale+PPMI` ref (3.51311 / 3.60855) на −0.12906 / −0.10843; лучше `gemma3` screening (3.40398) на −0.01993 и `gemma3` ref fullval (3.68160) на −0.18148; лучше `scale24 lr7e-4` (3.41469, 2с) на −0.03064; лучше `gemma4_moe combo+PPMI` (3.54304 / 3.63511) на −0.15899 / −0.13499. Складываются три фактора: lr/clip (matched control 3.43841 → perscale 3.40562 (+PPMI 3.38419 на 2с)), PPMI (−0.02143 поверх perscale lr7e-4) и perscale.
- **PLE 2.0:** `ple_shared_table=true` при 1 241 218 параметрах (−294 912 / −19.2%) сохраняет качество `perscale+PPMI`: 5с val **3.51587 ± 0.00663** (Δ +0.00276, шум) и fullval **3.61100 ± 0.00475** (Δ +0.00245, шум) — лучший efficiency-вариант. PLE-PPMI init (r112 rms0.04, первые 32 компоненты, 10 слоёв) не помогает: 3.51828 (2с, +0.005 к базе); `ple_dim=16` хуже: 3.52942 (2с, +0.016) несмотря на −217 616 параметров; `ple_dim=64` не запускался.
- **PPMI + untied (budget):** PPMI сильно помогает untied (3.59467 → 3.53098, −0.06369), но untied всё равно хуже tied `perscale+PPMI` (+0.01787 на 2с).
- **PPMI + shared_kv_rank=4 strict-budget (1 536 194):** 3.50626 ± 0.00938 (2с) — небольшое улучшение над `perscale+PPMI` (−0.00685 к 5с / −0.01435 к первым 2 сидам 3.52061), но в пределах/на грани шума; без PPMI kvrank4 был 3.63834, т.е. основной вклад — PPMI. 5 сидов не добирались (нет явного позитива).
- **MoE глубже:** `gemma4_moe:perscale,top_k=4+PPMI` 3.53838 ± 0.01713 (2с; params 1 535 090) — на уровне `combo+PPMI` 3.54304 (Δ −0.00466, шум), но хуже dense `perscale+PPMI` (+0.02527). Fine-grained 16 routed top4 h11 (params ≈1 537 330): 3.55034 ± 0.00274 — хуже (Δ +0.01196). Dense остаётся лучшим.
- **lr=7e-4 matched:** control `gemma4_wide` 3.43841 ± 0.00766, `perscale` 3.40562 ± 0.02371, `perscale+PPMI` 3.38419 (2с)/3.38405 (5с). lr/clip сам по себе даёт большой буст (~−0.27 к ref baseline 3.71165), perscale и PPMI складываются с ним.
- **MoD, MoE mask, expert-choice, V2-router, top8, 2 shared, `ple_dim=64`, контекстный/n-gram PLE** — код/опции готовы (MoD/mask/EC покрыты smoke/тестами), но 2-сидовые прогоны не выполнялись (время).

## 5. Рекомендации для Волны 3

1. Главный кандидат: `gemma4_wide:attn_scale_per_layer=true` + PPMI rms0.04 + lr=7e-4 clip=5 (3.38405/3.50012, 5с). Проверить на других клипах/скоростях (например lr 5e-4/9e-4, clip 3/8) и с EMA (67) — буст lr/clip может комбинироваться с EMA/self-distill; сравнить с `gemma3` на том же lr7e-4 протоколе 5с (есть только screening 3.40398).
2. PLE: `ple_shared_table` — efficiency-выигрыш без потери качества; имеет смысл `ple_shared_table + ple_dim=64` (таблица 1024×64 = 65 536 параметров — всё ещё меньше исходной таблицы 1024×320; бюджет-компенсация не нужна, параметры считаются через `parameter_count`) и shared PLE + lr7e-4/PPMI; `ple_dim=16` не подтвердился.
3. Контекстный/n-gram PLE: адаптировать Qwen4-порт (hashed bigram/trigram, splitmix64) как отдельную опцию на `arch/gemma4-lab` без HC-зависимости.
4. MoD: проверить causal-вариант маски (top-capacity по префиксу/порогу) и 2 сида; текущая схема — прототип.
5. MoE: `gemma4_moe` perscale+top4 не лучше dense; осмысленны только дешёвые проверки `top8`/2 shared при явной гипотезе; fine-grained 16 экспертов h11 — отрицательно.
6. Топология: GDN hybrid (`qwen35`-стиль) / гибрид attention+SSM на бюджете gemma4_wide — следующий крупный блок; PPMI и lr7e-4 совместимы с ним (env/overrides ортогональны).

## 6. Отклонения/проблемы

- В ходе работы дважды менялась конфигурация сборки: повреждённый/занятый каталог `msvc-release-avx2-w2` заменён на `out/build/w2rel`; сборка и тесты там зелёные.
- Тесты Train падали после поднятия `kVersion` до 24 (ожидался 23 в `test_emb_init.cpp`, не учтены v24-поля в `ReadsOlderCheckpointFormat` в `test_train.cpp`); исправлено, повторный прогон exit 0.
- Очередь экспериментов (`run_queue_w2.ps1`) завершена 15:12:23 (`QUEUE_DONE`), все 8 скрининговых экспериментов и оба 5-сидовых добора + fullval завершены (exit=0).
