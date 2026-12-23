# 74_unified_associative_memory — один блок = одна ассоциативная память

## Гипотеза

Внимание и FFN можно рассматривать как один примитив `q·k → softmax → Σ w·v`:
внимание читает эпизодическую память (ключи — прошлые токены), FFN —
семантическую (ключи/значения — веса). Идея 74: заменить в слое пару
«attention + SwiGLU FFN» одним блоком, где к ключам прошлых токенов
добавляются обученные слоты памяти, и все они участвуют в **одном softmax**.
Проверялась лёгкая реализация этого блока в бюджете ~1.536M параметров.

Prior-art: современные сети Хопфилда (Ramsauer et al., 2020), FFN как
key-value память (Geva et al., 2021), memorizing transformers. Новизна не
заявляется — проверяется прототип унифицированного блока.

## Конфигурация/пресет

- Preset/override: `tessera_4l_wide_hd64:uam_slots=986`.
- Все 4 слоя UAM (`layer_uam` пуст — маска по умолчанию включает все слои).
- Фактическое число параметров: **1 535 624** (baseline `28_4l` —
  1 536 132; Δ = **−508**).
  - QKVO в каждом слое остаётся как в baseline: 98 304 параметра.
  - Нормы UAM-слоя: 2 sandwich-RMSNorm (pre-attention + post-attention) +
    qk_norm (128) + `layer_output_scale` (1) = 385.
  - Банк слотов: `K_mem`, `V_mem` по (986 × 128) = 252 416; плюс
    скаляр `uam_slot_bias` = 1. Итого слой: 351 106; 4 слоя + embedding +
    final_norm = 1 535 624.
- S=986 — максимальное целое, не превышающее бюджет: S=987 даёт 1 536 648
  (> 1 536 132), S=985 даёт 1 534 600.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`), как в `28_budget_4l_wide_hd64`.
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`,
  Release AVX2, 4 потока.
- Сиды скрининга: `1234, 1235`.

## Реализация

- `src/nn/config.h/.cpp`: `uam_slots` (0 — выключено), необязательная
  `layer_uam` (0/1 по слоям), `uses_uam()`, `layer_uses_uam(layer)`;
  валидация (несовместимость с MLA/MoE/Qwen3.5/MTP/PLE, собственные K/V,
  корректность маски); `parameter_count()`, `to_string()` (`uam=986`),
  `operator==`, override `uam_slots` в `by_name`/`apply_config_override`.
- `src/nn/model.h/.cpp`:
  - В UAM-слое `Block` содержит только один подслой: pre/post sandwich-norm
    вокруг `Attention::forward_uam` + residual + `layer_output_scale`;
    `Mlp`, `mlp_norm_`, `post_mlp_norm_` не создаются.
  - Сохранена multi-head GQA-схема baseline: 4 query-головы / 2 KV-головы,
    head_dim=64, Q/K/V/O — как в baseline.
  - Токенные ключи/значения: проекции `W_q/W_k/W_v`, qk_norm, RoPE,
    causal-маска и sliding window (16 у слоёв 0–2) — как в baseline.
  - Слоты: `uam_key`/`uam_value` формы (S × 128), где 128 =
    `n_kv_heads * head_dim`; трактуются как дополнительные K/V в KV-пространстве
    и размножаются по query-головам через GQA. Логиты слотов считаются
    **контентным запросом до RoPE** (слоты не позиционные), токенные логиты —
    ротированным запросом; затем логиты и значения объединяются:
    `scores = [scores_tokens, scores_slots]`, `values = [values_tokens, values_slots]`.
  - Масштаб логитов — baseline `1/sqrt(head_dim)`; к логитам слотов добавлен
    обучаемый скаляр `uam_slot_bias` (инициализация `-log(S)`, т.е. банк на
    старте имеет суммарный вес ~один псевдо-ключ). Ключи слотов
    инициализируются с std `1/sqrt(head_dim)`, значения — с
    `init_std * sqrt(d_model)`.
  - `masked_softmax`/`masked_softmax_backward` (`src/ops/nn.cpp`,
    `src/autograd/nn.cpp/.h`) расширены параметром `suffix_visible`: последние
    S ключей (слоты) всегда видимы, токенные ключи сохраняют обычную
    causal/оконную маску. При `suffix_visible=0` поведение побитово прежнее.
  - Веса UAM собираются через `Attention::collect` (`attention.uam_key`,
    `attention.uam_value`, `attention.uam_slot_bias`), попадают в
    `parameters()`/`trainable_parameters()`/оптимизатор; `freeze()` их
    замораживает. `Block::collect/freeze/enable_lora` учитывают отсутствие FFN.
  - `KvCache` не менялся: межтокенного состояния сверх обычного KV нет;
    `kv_bytes()` совпадает с baseline (проверено тестом).
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`; в v23 пишутся
  `uam_slots` (int64), длина `layer_uam` (uint32) и элементы (int64).
  Старые v22 читаются с `uam_slots=0` и пустой маской.
- `tests/test_model.cpp`: добавлены `UamPresetAndConfigValidation`,
  `UamRetrievalSynthetic` (слот с совпадающим ключом выигрывает softmax и
  возвращает своё значение), `UamCausalityKvCacheBackwardAndFinite`
  (причинность, `full forward == пошаговый KvCache`, совпадение `kv_bytes`,
  конечность forward/backward, ненулевые градиенты
  `W_q/W_k/W_v/W_o/K_mem/V_mem`, разные `init_std`, отсутствие NaN).
- `tests/test_train.cpp`: добавлен `UamTrainsAndCheckpoints` (overfit батча,
  save/load v23, совпадение конфига/`to_string`/логитов); в
  `Train.ReadsOlderCheckpointFormat` добавлено `v23_fields = 8 + 4 +
  layer_uam.size()*8`.

### Отклонения/упрощения

- `uam_slot_bias` — добавленный обучаемый скаляр на слой (не описан в карточке
  74): без него 986 слотов в одном softmax с ≤16–64 токенами на старте
  забирают ~94% массы; инициализация `-log(S)` задаёт приор ~1 псевдо-ключа.
  Это 1 параметр на слой, учтён в `parameter_count()` и чекпоинте.
- Слоты не проходят qk_norm/RoPE: они обученные и позиционно-независимые;
  сравнение с запросом идёт в контентном (до-RoPE) пространстве.
- В UAM-слое удалён FFN вместе с его двумя нормами; из четырёх sandwich-норм
  baseline остались две (вокруг единственного подслоя). `attn_output_gate`,
  MLA, MoE, Qwen3.5, MTP, PLE для UAM запрещены валидацией.
- Диагностика внимания (`attention_entropy`, distance, sink/prev mass) для
  UAM-слоёв пишется как NaN/null (аналогично linear_attention-слоям), т.к.
  fused-диагностика рассчитана на токенную causal-маску; `gate_open_fraction`
  отсутствует (нет FFN).
- Статистика `attention` в `metrics.json` для UAM не интерпретируется;
  `shared_kv_delta_ratio=0`.

## Тесты и сборки

- Clean Debug `out/build/msvc`: сборка `llm_tests` успешна; `Model` —
  **47/47**, `Train` — **45/45** (включая `Train.ReadsOlderCheckpointFormat`
  и `Train.UamTrainsAndCheckpoints`).
- Clean Release AVX2 `out/build/msvc-release-avx2`: сборка успешна;
  `Model` — **47/47**, `Train` — **45/45**.
- Smoke (2 шага, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, Release AVX2):
  `tessera_4l_wide_hd64:uam_slots=986` → `exit=0`, `params=1535624`,
  `model=... uam=986 ... params=1535624`, `validation_final=6.88548`.

## Скрининг (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 74_unified_associative_memory -Preset
'tessera_4l_wide_hd64:uam_slots=986' -Base tessera_4l_wide_hd64
-Parent 28_budget_4l_wide_hd64 -Seeds 1234,1235 -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились `exit=0`, `metrics=True`, `params=1535624`.

| seed | val loss (UAM) | `28_4l` | Δ к `28_4l` | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.67742 | 3.39530 | +0.28212 | 39.54 | 25.62% | 45.54% | 2.2450 | 0.1338 | 1.832 | 0.000378 | 1270.7 |
| 1235 | 3.61331 | 3.38752 | +0.22579 | 37.09 | 26.87% | 47.33% | 2.2059 | 0.1340 | 1.853 | 0.000373 | 1047.1 |
| **mean ± std** | **3.64537 ± 0.04533** | 3.39141 ± 0.00550 | **+0.25396** | 38.31 | 26.25% | 46.43% | 2.2254 | 0.1339 | 1.843 | 0.000375 | 1158.9 |

Дополнительно: MRR 0.3581 / 0.3702 (среднее 0.3642 против 0.4038 у `28_4l`),
top-10 55.43% / 57.42%, ECE ~0.016; `train_final` 3.421 / 3.261
(overfit gap 0.256 / 0.352); clip-события 1 (1234, `grad_norm_max=8.88`) и
2 (1235, `grad_norm_max=5.68`); средний `grad_norm_mean` 1.843 (baseline
1.706), `update_ratio_mean` 0.000375 (baseline 0.002287 — существенно ниже).
Время: 1270.7 / 1047.1 с (среднее 1158.9 против 549.7 у `28_4l`, ~2.1×);
peak RSS ~492.8 МБ против ~194 МБ (~2.5×); чекпоинт 6 145 519 байт
(baseline 6 147 695; параметров на 508 меньше). Память KV не выросла
(`kv_bytes_runtime_alloc=114688`, как у baseline).

## Вывод

**Гипотеза не подтверждается: UAM-блок существенно хуже `28_4l` на обоих
сидах** (+0.226 и +0.282 ната, среднее **+0.254** ната; разброс между сидами
0.045 больше, чем у baseline 0.0055). Ухудшение согласованное: ниже
accuracy/top-5/MRR, BPB 2.225 против 2.074, context gain 0.134 против 0.195,
обучение ~2.1× медленнее и требует ~2.5× больше пиковой памяти. **5 сидов
запускать не стоит**; вариант закрыт как отрицательный результат.

## Риски/проблемы и наблюдения

- Один softmax над банком из 986 слотов и коротким контекстом (16–64 токена)
  создаёт сильный дисбаланс массы; даже с приором `-log(S)` слоты и токены
  конкурируют в одном распределении, а `update_ratio` слотов/слоёв заметно
  ниже baseline. Возможно, слоты не успевают стать селективной
  key-value-памятью за 2000 шагов.
- В блоке остался только один подслой (attention+слоты) вместо
  attention+FFN: потеряна нелинейная FFN-ёмкость и глубина преобразования;
  число параметров сохранено, но вычисления на токен стали дороже
  (O(S·seq) на слой), а не дешевле.
- `uam_slot_bias` — вынужденная добавка прототипа; без неё дисбаланс массы
  ещё сильнее. Возможные направления, если возвращаться к идее: меньшее S с
  несколькими слотами/головами, отдельная температура/приор слотов,
  общий банк слотов между слоями или гибрид с сохранённым small-FFN — но в
  рамках одной проверки это не исследовалось.
- Наблюдение: при `uam_slots=0` baseline-пресеты и старые тесты не изменились
  (бит-в-бит forward проверен тестом); новые параметры и чекпоинт v23
  работают, v22 читается.
