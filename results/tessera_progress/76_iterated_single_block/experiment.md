# 76_iterated_single_block — weight tying: 2 блока × 2 применения

## Гипотеза

Параметры модели концентрируются в небольшом числе блоков, которые
применяются несколько раз подряд (итерация автономной динамики / приближение
к неподвижной точке). Проверяется лёгкий прототип в бюджете ~1.536M:
**2 уникальных блока × 2 применения** (слои 0 и 2 используют блок A, слои 1 и
3 — блок B) при том же числе слоёв/вычислений, что и `28_budget_4l_wide_hd64`.
Высвободившиеся параметры уходят в более широкий FFN (`ffn_hidden=1571`
против 657 у baseline). Вариант 1 блок × 4 применения не проверялся: он
даёт ~5× FFN-FLOPs против ~2× у 2×2.

Prior-art: ALBERT (Lan et al., 2020 — weight tying слоёв), Universal
Transformer (Dehghani et al., 2019 — итерация общего блока), Deep Equilibrium
Models (Bai et al., 2019 — фиксированная точка). Новизна не заявляется:
проверяется лёгкий прототип weight tying в нашем tiny-протоколе.

## Конфигурация/пресет

- Preset/override: `tessera_4l_wide_hd64:tie=2,ffn_hidden=1571`
  (`tie` — алиас `tied_blocks`/`tied_block_count`).
- Схема: слой `i` применяет уникальный блок `i % tied_block_count`:
  layers 0,2 → A (`block.0`), layers 1,3 → B (`block.1`).
- Фактическое число параметров: **1 535 618** (baseline `28_4l` —
  1 536 132; Δ = **−514**).
  - Вне блоков: embedding 1024×128 = 131 072 + final_norm 128 = 131 200.
  - Один уникальный блок при `ffn_hidden=F`: attention Q/K/V/O = 98 304,
    sandwich-norm 4×128 + qk_norm 2×64 + layer_output_scale 1 = 641,
    SwiGLU FFN = 3×128×F = 384F. Итого 98 945 + 384F.
  - Два блока: 2×(98 945 + 384F) + 131 200 = 329 090 + 768F.
    При F=1571: 329 090 + 1 206 528 = **1 535 618**.
    При F=1572: 329 090 + 1 207 296 = 1 536 386 (> 1 536 132).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`), как в `28_budget_4l_wide_hd64`.
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`,
  Release AVX2, 4 потока.
- Сиды скрининга: `1234, 1235`.

## Реализация

- `src/nn/config.h/.cpp`: поле `tied_block_count` (0 — выключено,
  baseline не меняется), `uses_block_tying()`, `block_index_for_layer()`;
  `validate()` (значение ≥0; при >0: меньше `n_layers`, делит `n_layers`,
  только dense attention без MLA/MoE/Qwen3.5/shared-KV/PLE/cross-memory/
  event-memory/segment/phasor/hyper/branch/register/MTP, одинаковые
  head_dim/FFN по слоям); `parameter_count()` считает параметры только
  уникальных блоков; `to_string()` добавляет `tie=<N>`;
  `operator==`; override `tie`/`tied_blocks`/`tied_block_count` в
  `apply_config_override`/`by_name`.
- `src/nn/model.h/.cpp`: `Model` создаёт `blocks_` длиной
  `tied_block_count` (при 0 — `n_layers`, как раньше), инициализация общих
  весов один раз. `Model::forward` по-прежнему проходит все `n_layers` слоёв,
  но берёт `blocks_[layer % tied_block_count]` и передаёт фактический
  `layer_id` для расписания слоя (скользящее окно, RoPE theta, частичный
  RoPE) и слота `KvCache`. `Attention::forward` использует переданный слой
  для per-layer расписания; при `layer != layer_` множители частичного RoPE
  пересчитываются для фактического слоя. Автограф суммирует градиенты
  повторных применений в одни и те же `Var`, потому что блок хранится один
  раз; `parameters()/collect()/trainable_parameters()/freeze()` видят только
  уникальные блоки (`block.0`, `block.1`).
- `layer_output_scale`: остаётся полем shared-блока, то есть **общий на
  уникальный блок** (2 скаляра на 4 применения), а не отдельный на каждый
  слой; параметры по-прежнему считаются один раз, в `parameters()` нет
  дублей.
- `KvCache`: у каждого применения свой слот по индексу слоя (`layer_id`),
  поэтому 4 слоя имеют 4 KV-слота, как в baseline; `kv_bytes()` не вырос
  (проверено тестом). Полный forward совпадает с пошаговым `KvCache`.
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`; в v23 пишется/читается
  `tied_block_count` (int64); v22 и старше читаются с `tied_block_count=0`
  (механизм выключен).

### Отклонения/упрощения

- `layer_output_scale` общий на уникальный блок, а не per-application:
  сохранён принцип «один блок — один набор параметров».
- Требуется равное число применений каждого блока (`n_layers % tie == 0`) и
  только dense attention-архитектура без перечисленных в validate механизмов;
  для прототипа 76 этого достаточно.
- Диагностика `train.exe` по слоям для переиспользованных применений
  (слои 2 и 3) показывает `norm∇ = 0`, т.к. отдельного набора параметров
  `block.2`/`block.3` нет; фактические градиенты общих весов ненулевые
  (проверено тестом backward).

## Тесты и сборки

- Unit/synthetic (`tests/test_model.cpp`, новые тесты):
  - `Model.IteratedBlockTyingPresetAndValidation`: выключенный режим
    (`tie=0`) == baseline бит-в-бит, `parameter_count()=1 536 132` и
    `to_string()` без `tie=`; `tie=2,ffn_hidden=1571` → 1 535 618,
    `tie=2` в строке, алиасы override, уникальные параметры без дублей
    (`parameters()`/`trainable_parameter_count()`), отсутствие
    `block.2/3`, валидация некорректных значений (отрицательное, ≥n_layers,
    не делит n_layers, shared-KV, несовместимые механизмы, разные
    head_dim/FFN).
  - `Model.IteratedBlockTyingMatchesManualStack`: логиты tied-модели
    совпадают с ручным применением A,B,A,B (4-слойная эталонная модель с
    скопированными весами A→слои 0,2, B→слои 1,3); градиент общего
    параметра равен сумме градиентов его применений в эталоне.
  - `Model.IteratedBlockTyingCausalityKvCacheBackward`: причинность,
    `full forward == пошаговый KvCache`, `kv_bytes == baseline`, forward
    конечен, backward конечен и ненулевой у всех обучаемых параметров,
    включая оба общих блока.
- Train (`tests/test_train.cpp`):
  - `Train.IteratedBlockTrainsAndCheckpoints`: overfit батча с `tie=2`,
    save/load v23, совпадение `ModelConfig`, `to_string()` и логитов.
  - `Train.ReadsOlderCheckpointFormat`: учтён `v23_fields = 8`
    (`tied_block_count`), старый формат читается с выключенным tying.
- Clean Debug `out/build/msvc`: сборка `llm_tests` успешна;
  `llm_tests.exe Model` — **47/47**, `llm_tests.exe Train` — **45/45**.
- Clean Release AVX2 `out/build/msvc-release-avx2`: сборка успешна;
  `llm_tests.exe Model` — **47/47**, `llm_tests.exe Train` — **45/45**.
- Smoke (2 шага, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, Release AVX2,
  `tessera_4l_wide_hd64:tie=2,ffn_hidden=1571`): `exit=0`,
  `params=1535618`, `model=... tie=2 ... params=1535618`,
  `validation_final=6.8340`, чекпоинт и `metrics.json` созданы
  (`out/build/smoke_struct/tie.llmw`).

## Скрининг (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 76_iterated_single_block -Preset
'tessera_4l_wide_hd64:tie=2,ffn_hidden=1571' -Base tessera_4l_wide_hd64
-Parent 28_budget_4l_wide_hd64 -Seeds 1234,1235 -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1535618`
(`tie=2 tied`), время 978.9 с и 798.1 с (среднее 888.5 с/сид).

| seed | val loss (tie) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | top10 | MRR | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.46448 | 3.39530 | +0.06918 | 31.96 | 29.80% | 49.74% | 59.11% | 0.3976 | 2.1150 | 0.1573 | 1.780 | 0.002328 | 978.9 |
| 1235 | 3.42299 | 3.38752 | +0.03547 | 30.66 | 29.61% | 50.12% | 59.86% | 0.3978 | 2.0897 | 0.1586 | 1.773 | 0.002340 | 798.1 |
| **mean ± std** | **3.44374 ± 0.02934** | 3.39141 ± 0.00550 | **+0.05233** | 31.30 | 29.71% | 49.93% | 59.49% | 0.3977 | 2.1023 | 0.1580 | 1.776 | 0.002334 | 888.5 |

Дополнительно: clip-событий 0 на обоих сидах (`grad_norm_max` 2.959/3.169);
`ECE` 0.0216/0.0275; `train_final` 3.168/2.968 (overfit gap 0.297/0.455);
лучшая валидация: шаг 1800 (3.45839) у 1234 и шаг 2000 (3.42299) у 1235;
пиковый RSS ~265 МБ против ~194 МБ у baseline; чекпоинт 6 144 457 байт
против 6 147 695 у baseline (меньше на 514 параметров и два блока
параметров); `kv_bytes` не менялся (4 слота KV, проверено тестом).
Среднее время 888.5 с/сид против 638.0 с у baseline на тех же сидах
(~1.39×; 978.9 против 653.7 с у 1234 и 798.1 против 622.2 с у 1235).

## Вывод

**Гипотеза не подтверждается: 2×2 weight tying хуже `28_4l` на обоих
сидах** (+0.0692 и +0.0355 ната, среднее **+0.0523** ната; разброс вырос с
0.0055 до 0.0293). Ухудшение согласованное: ниже accuracy/top-5/MRR,
BPB 2.102 против 2.069, context gain 0.158 против ~0.198, обучение ~1.4×
медленнее, пиковая память ~1.37×. Механизм технически работает (v23,
градиенты общих весов суммируются, KV-кэш и причинность корректны), но
концентрация параметров в 2 блоках с широким FFN на tiny-протоколе
2000/seq64 не окупается. **5 сидов и fullval запускать не стоит**;
вариант закрыт как отрицательный результат. Ветка
`mech/76-iterated-single-block`.

## Риски/проблемы и наблюдения

- Ухудшение может быть связано с потерей специализации слоёв: блок B
  обслуживает и локальный слой 1, и глобальный слой 3 (разные окно/RoPE), а
  блок A — локальные слои 0 и 2; общие веса вынуждены совмещать разные роли.
- Широкий FFN (1571 против 657) даёт ~1.4× времени и ~1.37× пиковой памяти
  без выигрыша в качестве; `grad_norm` и `update_ratio` остались в норме
  (1.776/0.00233 против 1.706/0.00229 у baseline), clip=0, т.е. проблема не
  в нестабильности обучения.
- Наблюдение по диагностике: в `layers.csv`/`metrics.json` у слоёв 2 и 3
  `parameter_count=0` и `grad_norm=0`, т.к. параметры принадлежат уникальным
  блокам `block.0/block.1`; фактические градиенты общих весов ненулевые
  (проверено `IteratedBlockTyingCausalityKvCacheBackward` и сравнением с
  ручным стеком). Для будущих прогонов диагностику стоит маппить по
  `block_index_for_layer`.
- Реализация ограничена dense attention-моделями с одинаковыми
  `head_dim`/FFN по слоям и равным числом применений (`n_layers % tie == 0`);
  вариант 1×4 не проверялся (ожидаемо ~2× медленнее по FFN-FLOPs, чем 2×2).
