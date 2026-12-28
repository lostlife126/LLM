# Gemma 4 Lab — Волна 1: проверенные фиксы + бюджет

Ветка: `arch/gemma4-lab` (база `d87443b`, код Волны 0; без коммита).
Протокол (если не указано иное): TinyShakespeare, vocab=1024, steps=2000, batch=16, seq=64,
dropout=0, lr=3e-4, grad_clip=1, warmup=101, wd=0.1, eval_batches=8, Release AVX2.
Метрика `val` — `loss.validation_final` из `metrics.json` (8 батчей, 8064 токена).
`fullval` — `eval_checkpoint.exe ... 16 64 -1 out.json` (44 батча, 44352 токена).
Оригинальный пресет `gemma4` не менялся.

## Опорные точки (из Волны 0 / 117)

| Вариант | seeds | val mean ± std | fullval mean |
|---|---:|---:|---:|
| `gemma4_wide` | 2 | 3.71576 (3.73381 / 3.69771) | — |
| `gemma4_wide` | 5 | 3.71165 ± 0.02022 | 3.79635 |
| `gemma4_wide:attn_scale_scalar=24` | 2 | 3.64467 (3.65881 / 3.63053) | — |
| `gemma4_wide:attn_scale_scalar=24` | 5 | 3.65246 ± 0.01488 | 3.74064 |
| `gemma4_wide:attn_scale_per_layer=true` | 2 | 3.64046 (3.65599 / 3.62493) | — |
| `gemma4_wide:sliding_window_off=true` | 2 | 3.64949 | — |
| `gemma4_wide:final_logit_softcapping=0` | 2 | 3.69813 | — |
| `gemma4_moe` combo(scale24+top4)+PPMI | 5 | 3.54304 ± 0.01103 | 3.63511 |
| gemma3 ref | — | 3.58861 | — |

Δ в таблицах ниже считается к **матched по числу сидов** средним:
для 2 сидов — wide=3.71576, scale24=3.64467;
для 5 сидов — wide=3.71165, scale24=3.65246.
Отрицательное Δ — лучше.

## Что реализовано / исправлено

1. **`shared_kv_rank` уже был в ветке** (реализация low-rank адаптеров для shared-KV слоёв,
   `src/nn/model.cpp` строки 308–320, 482–512, 787–804; тесты
   `tests/test_model.cpp` `Model.TesseraSharedKvHasLowRankAdapters`,
   `TesseraForwardMatchesKvCache`, `Train.TesseraPresetsTrainAndCheckpoint`).
   Новая реализация адаптеров не потребовалась. Проверено override-ключом
   `shared_kv_rank=4` поверх `gemma4_wide:attn_scale_per_layer=true`:
   параметры `1 537 538` (+1 408 к `gemma4_wide` 1 536 130, +0.0917% бюджета;
   это 4 слоя с head_dim=16 и слой 9 с head_dim=24: `4*(4*16*4) + 4*24*4 = 1408`).
   Туман `shared_kv_layers=0,shared_kv_rank=4` корректно отклоняется `validate()`
   (адаптеры не к чему применить — shared-слоёв нет); это не баг.

2. **Untied `lm_head` + бюджет-компенсация**.
   Preset:
   `gemma4_wide:attn_scale_per_layer=true,tie_embeddings=false,layer_ffn_hidden=149:149:149:149:194:149:149:149:149:193`
   - untied добавляет 1024×112 = 114 688 параметров;
   - 1 единица `layer_ffn_hidden` на слой GeGLU = 3×112 = 336 параметров;
   - сумма `layer_ffn_hidden`: было 1920 (8×160 + 2×320), стало 1579
     (8×149 + 194 + 193), то есть −341 единица = −114 576 параметров;
   - итого `1 536 130 + 114 688 − 114 576 = 1 536 242` (+112 параметров, +0.0073%).
   Точное 1 536 130 только ширинами FFN недостижимо (341.333 единицы);
   отклонение +112 минимально при сохранении per-layer шаблона.
   PPMI (`src/nn/emb_init.cpp`) применяется только к `token_embedding_`
   (`set_token_embedding_values`), не к `lm_head_`; поэтому отдельный untied+PPMI
   не запускался (в ТЗ не обязателен).

3. **Найден и исправлен баг сериализации Волны 0**: поле `attn_scale_per_layer`
   не сохранялось в checkpoint (kVersion=22), из-за чего `eval_checkpoint.exe`
   после загрузки чекпоинта терял per-layer масштаб и давал неверный `fullval`
   для всех `attn_scale_per_layer=true`-экспериментов (например, `perscale` seed1234
   давал 3.965 вместо корректного значения).
   Исправления (не закоммичены):
   - `src/serialize/checkpoint.cpp`: kVersion 22 → 23; запись/чтение
     `attn_scale_per_layer` в конце конфигурации; для старых v22-чекпоинтов
     поддержан явный legacy-override через env `LLM_EVAL_ATTN_SCALE_PER_LAYER`
     (1/true/on или 0/false/off), чтобы можно было корректно переоценить уже
     обученные чекпоинты.
   - `tests/test_model.cpp`: roundtrip-проверка `attn_scale_per_layer` в
     `Gemma4PerLayerAttentionScale`.
   - `tests/test_emb_init.cpp`: ожидаемая версия чекпоинта 22 → 23.
   - `tests/test_train.cpp`: учтён 1 байт v23 в `ReadsOlderCheckpointFormat`.
   Итоговые `fullval` для `118_w1_best_ppmi`, `118_w1_perscale_kvrank4`,
   `118_w1_perscale_untied_budget` пересчитаны с этим исправлением.

4. **Сборка/тесты/smoke**:
   - инкрементальная Release AVX2 сборка: exit=0
     (`results/tessera_progress/118_gemma4_wave1/build_rel_fix3.log`);
   - `llm_tests Model`: 53 пройдено, 0 упало;
   - `llm_tests Train`: 49 пройдено, 0 упало;
   - smoke 2 шага новых override/конфигураций: exit=0, параметры совпадают
     (в т.ч. post-fix smoke `118_gemma4_wave1/smoke/post_fix_perscale_ppmi.log`,
     params=1 536 130; ранее — smoke всех комбинаций, `params=1 537 538` для
     kvrank4 и `1 536 242` для untied).

## Результаты всех прогонов Волны 1

| Эксперимент | seeds | val по сидам | val mean ± std | Δ wide | Δ scale24 | params | acc | top5 | fullval mean ± std |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 118_w1_scale24_slidingoff | 2 | 3.67631 / 3.63962 | 3.65797 ± 0.02594 | −0.05780 | +0.01329 | 1 536 130 | 0.2674 | 0.4720 | — |
| 118_w1_perscale_slidingoff | 2 | 3.67100 / 3.62861 | 3.64981 ± 0.02997 | −0.06596 | +0.00513 | 1 536 130 | 0.2718 | 0.4700 | — |
| 118_w1_perscale_slidingoff_softcapoff | 2 | 3.66616 / 3.62532 | 3.64574 ± 0.02888 | −0.07002 | +0.00107 | 1 536 130 | 0.2728 | 0.4702 | — |
| 118_w1_scale24_slidingoff_softcapoff | 2 | 3.67386 / 3.63353 | 3.65370 ± 0.02852 | −0.06207 | +0.00902 | 1 536 130 | 0.2696 | 0.4725 | — |
| 118_w1_best_ppmi | 5 | 3.52329 / 3.51792 / 3.51650 / 3.50814 / 3.49970 | 3.51311 ± 0.00926 | −0.19854 | −0.13935 | 1 536 130 | 0.2972 | 0.4912 | 3.60855 ± 0.00695 |
| 118_w1_perscale_kvrank4 | 5 | 3.64864 / 3.62292 / 3.64677 / 3.63590 / 3.63746 | 3.63834 ± 0.01027 | −0.07331 | −0.01412 | 1 537 538 | 0.2813 | 0.4786 | 3.72938 ± 0.01097 |
| 118_w1_perscale_untied_budget | 5 | 3.60617 / 3.59797 / 3.59160 / 3.57630 / 3.60132 | 3.59467 ± 0.01156 | −0.11698 | −0.05779 | 1 536 242 | 0.2766 | 0.4777 | 3.68910 ± 0.01051 |
| 118_w1_wide_scale24_lr7e-4 | 2 | 3.43734 / 3.39204 | 3.41469 ± 0.03203 | −0.30107 | −0.22998 | 1 536 130 | 0.2982 | 0.5027 | — |
| 118_w1_perscale_partial_rope_off | 2 | 3.66244 / 3.62563 | 3.64404 ± 0.02603 | −0.07172 | −0.00063 | 1 536 130 | 0.2804 | 0.4784 | — |

Примечания:
- `118_w1_best_ppmi`: `gemma4_wide:attn_scale_per_layer=true`, env
  `LLM_EMB_INIT=results\tessera_progress\106_quick_tails\emb_init_ppmi_r112_rms04.bin`.
  Per-seed fullval: 3.612355 / 3.605844 / 3.617953 / 3.607047 / 3.599566.
- `118_w1_perscale_kvrank4`: `gemma4_wide:attn_scale_per_layer=true,shared_kv_rank=4`.
  Per-seed fullval: 3.745184 / 3.717491 / 3.734519 / 3.728236 / 3.721494.
- `118_w1_perscale_untied_budget`: пресет из раздела 2.
  Per-seed fullval: 3.686249 / 3.695132 / 3.678807 / 3.681126 / 3.704194.
- `118_w1_wide_scale24_lr7e-4`: lr=7e-4, grad_clip=5, warmup=101, preset
  `gemma4_wide:attn_scale_scalar=24`.
- `118_w1_perscale_partial_rope_off`: `gemma4_wide:attn_scale_per_layer=true,partial_rope=false`.

### Комбинации: проверка критерия Δ ≤ −0.005 на обоих сидах к scale24

Ни одна комбинация не дала Δ ≤ −0.005 на **обоих** сидах к scale24:
- `scale24+slidingoff`: +0.0175 / +0.0091 (к scale24 по сидам);
- `perscale+slidingoff`: +0.0122 / −0.0019;
- `perscale+slidingoff+softcapoff`: +0.0074 / −0.0052;
- `scale24+slidingoff+softcapoff`: +0.0151 / +0.0030;
- `perscale+partial_rope_off`: +0.0036 / −0.0049.
Поэтому 5-сидовый добор по комбинациям не запускался.

## Доборы 5 сидов + fullval

Порог «лучше scale24 на обоих сидах с запасом» прошли три конфигурации:
- `118_w1_best_ppmi`: 5 сидов, **3.51311 ± 0.00926**, fullval **3.60855 ± 0.00695**;
- `118_w1_perscale_untied_budget`: 5 сидов, **3.59467 ± 0.01156**, fullval **3.68910 ± 0.01051**;
- `118_w1_perscale_kvrank4`: 5 сидов, **3.63834 ± 0.01027**, fullval **3.72938 ± 0.01097**.
  (Δ к scale24 по сидам 1234–1238: −0.0102 / −0.0076 / −0.0244 / −0.0172 / −0.0112.)

Сравнение с лучшим результатом линии `gemma4_moe` combo+PPMI (3.54304 val / 3.63511 fullval):
- dense wide + PPMI: **val −0.02993 лучше**, **fullval −0.02656 лучше** — цель «подойти/побить на dense» достигнута.

## Выводы

1. **Лучшая dense-конфигурация Волны 1 — `gemma4_wide:attn_scale_per_layer=true` + PPMI rms0.04.**
   val 5 сидов 3.51311 (лучше `gemma4_moe` combo+PPMI 3.54304 и gemma3 ref 3.58861),
   fullval 3.60855 (лучше `gemma4_moe` combo+PPMI 3.63511). PPMI-файл имеет 217 нулевых
   строк (токены, не встретившиеся в train); при tied-эмбеддингах это также нулевые
   столбцы lm_head, что является известной особенностью PPMI, а не ошибкой оценки.

2. **PPMI на dense wide работает**: прирост к `perscale` без PPMI:
   val −0.12735 (3.64046 → 3.51311, 5 сидов), fullval −0.13209 к scale24.
   PPMI — главный источник результата; комбинации `sliding_window_off` и
   `final_logit_softcapping=0` с ним не тестировались, т.к. по отдельности они
   не дали аддитивного выигрыша.

3. **Untied lm_head с бюджет-компенсацией — сильный структурный фикс**:
   3.59467 val / 3.68910 fullval, лучше scale24 (3.65246 / 3.74064) на −0.05779 / −0.05154,
   лучше wide на −0.11698 / −0.10725, но хуже PPMI-dense. Бюджет +112 параметров (+0.0073%).
   `lm_head` PPMI не инициализируется (только `token_embedding_`), поэтому связка
   untied+PPMI требует отдельной проверки в Волне 2.

4. **Shared-KV low-rank адаптеры (`shared_kv_rank=4`)** дают небольшой, но устойчивый
   выигрыш: 2 сида 3.63578 vs scale24 3.64467 (−0.00889), 5 сидов 3.63834 vs
   scale24 3.65246 (−0.01412), fullval 3.72938 vs 3.74064 (−0.01126).
   Цена — +1 408 параметров (+0.0917% бюджета). Показатель хуже PPMI и untied,
   но полезен как дешёвая структурная добавка; для строгого бюджета можно снять
   4 единицы FFN (−1 344 параметра), получив 1 536 194 (+64, +0.0042%).

5. **lr=7e-4 (screening-стиль, clip=5)** даёт огромный буст и на wide:
   `wide:scale24` 3.41469 ± 0.03203 против ref scale24 3.64467 (−0.22998) и
   против `gemma4` screening-control 3.55903 (−0.14434); также лучше
   оригинального `gemma4` lr7/clip5 3.55449 (−0.13980).
   Это важный вывод для Волны 2, но протокол не matched к ref (lr/clip изменены);
   для корректного сравнения нужен matched-protocol контроль.

6. **Комбинации с `sliding_window_off` / `softcap_off` не аддитивны**:
   ни одна не побила чистый `scale24`/`perscale`; `partial_rope=false` на `perscale`
   также не дал выигрыша (3.64404, в пределах шума).
   `attn_scale_per_layer` в протоколе 2 сидов немного лучше `attn_scale_scalar=24`
   (3.64046 vs 3.64467), и именно он взят базой для PPMI/untied/kvrank4.

## Рекомендации для Волны 2

1. **Matched-protocol контроль для lr=7e-4** на `gemma4_wide` (и на лучшем dense:
   `perscale`, untied): тот же lr/clip при базовом пресете и при фиче, чтобы отделить
   эффект lr от архитектурных фиксов; затем fullval.
2. **Проверить PPMI + untied lm_head** (с учётом того, что PPMI инициализирует только
   token_embedding, lm_head остаётся случайным) и **PPMI + shared_kv_rank=4**
   (возможна сумма двух небольших фиксов; бюджет адаптеров компенсировать FFN).
3. Для строгого бюджета: untied-вариант можно оставить +112 (0.0073%), либо
   подобрать ширины/head_dim для точного совпадения; kvrank4 обязательно
   компенсировать (например, `layer_ffn_hidden` минус 4 единицы суммарно).
4. Использовать исправленный checkpoint v23 (с `attn_scale_per_layer`);
   старые v22-чекпоинты с per-layer флагом переоценивать только с
   `LLM_EVAL_ATTN_SCALE_PER_LAYER=1` (иначе fullval занижен из-за потери флага).

## Отклонения / проблемы

- **Баг сериализации `attn_scale_per_layer` (kVersion=22)** — найден при проверке
  fullval; исправлен в рабочем дереве (v23 + тесты + legacy env-override).
  Первые (некорректные) fullval-числа для per-layer конфигураций перезаписаны
  корректными после исправления.
- **`shared_kv_layers=0,shared_kv_rank=4`** — аварийное завершение smoke ожидаемо:
  `validate()` требует хотя бы один shared-KV слой при `shared_kv_rank>0`.
  Для теста адаптеров использовался штатный `shared_kv_layers=5` (`gemma4_wide`).
- **Untied бюджет**: точное `1 536 130` только `layer_ffn_hidden` недостижимо
  (шаг 336 параметров); получено 1 536 242 (+112). Другие измерения не менялись.
- **kvrank4**: 1 537 538 (+1 408, +0.0917%) — над бюджетом; требует компенсации
  в Волне 2 при строгом сравнении.
- **PPMI** применяется только к `token_embedding_`; для untied отдельный тест
  не запускался (отмечено в ТЗ как необязательный).
- **lr7e-4** — screening-протокол (lr=7e-4, clip=5), не matched к ref-протоколу;
  fullval для 2-сидового скрининга не считался.

## Артефакты

- Отчёт: `results/tessera_progress/118_gemma4_wave1/experiment.md`.
- Логи/эксперименты: `results/tessera_progress/118_w1_*`, `out_118_w1_*.log`, `smoke/`.
- Fullval JSON: `results/tessera_progress/118_w1_*/fullval/seed_*.json`.
- Логи сборки/тестов: `results/tessera_progress/118_gemma4_wave1/build_rel_fix*.log`,
  `test_model_rel.log`, `test_train_rel.log`.
