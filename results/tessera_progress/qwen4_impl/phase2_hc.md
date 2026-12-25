# Qwen4 — этап 2 «HC / Gated Residual» (реализация, golden, сборки, smoke)

Ветка: `arch/qwen4` (коммитов не делал). Базовый коммит этапа 1: `9a1b3ca`.
Область этапа: Hyper-connections / Gated Residual (HC) в Qwen4-режиме;
PLE/ngram (этап 3), QSA, mRoPE, MTP-изменения, HF/GGUF import/export/runner
не трогались.

## 1. Новые поля `ModelConfig`

Файлы: `src/nn/config.h`, `src/nn/config.cpp`.

| Поле | Тип / дефолт | Семантика |
|---|---|---|
| `hc_count` | `int64_t`, `0` | число потоков residual-trunk. `0` или `1` — HC выключен, ровно старый путь (прежние пресеты бит-в-бит); `> 1` — Gated Residual с trunk `[B,S,hc_count*d]`. У HF Qwen4: `4`. |
| `hc_lowrank` | `int64_t`, `0` | ранг low-rank mixer (`input_mix_weight_down/up`). Обязателен `> 0` при `hc_count > 1`; при `hc_count <= 1` обязан быть `0`. У HF Qwen4: `256 = d/8`. |
| `uses_hc()` | метод | `hc_count > 1`. |

- `has_qwen4_features()` теперь включает `uses_hc()` (плюс прежние
  `moe_shared_sigmoid_gate`, `moe_norm_topk_prob`, `linear_output_gate==kSigmoid`).
- `validate()`:
  - `hc_count >= 0 && hc_lowrank >= 0`;
  - при `!uses_hc()`: `hc_lowrank == 0` (иначе ошибка);
  - при `uses_hc()`: `hc_lowrank > 0`; запрещены `MLA`, механизмы Tessera
    (`cross_memory`, `event_memory`, `segment`, `phasor`, `hyper`, `branch`,
    `register`), Gemma4/shared-KV/per-layer RoPE (`has_gemma4_features()`,
    `shared_kv_layers`, `layer_kv_sources`, `shared_kv_rank`,
    `layer_rope_theta`, `layer_partial_rope_dim`, `layer_head_dim`,
    `layer_ffn_hidden`, `rope_freqs`). Общие Qwen4-проверки (SwiGLU, RoPE,
    `kGemmaRmsNorm`, `mtp_depth==0`, запрет Gemma/Qwen2-допов, QK-норма,
    `attn_output_gate`, `head_dim_override>0`, `partial_rope_dim`,
    sigmoid-гейт GDN, MoE-инварианты при `uses_moe()`) остаются.
  - HC допустим с MoE и GDN+full, как в Qwen4; dense SwiGLU технически тоже
    проходит (HC-модули стоят вокруг любого подслоя).
- `operator==`, `to_string()` (`" hc=<count>/lr<lowrank>"`), override-парсер
  (`hc_count=...`, `hc_lowrank=...`), `parameter_count()`:
  - на слой вместо `attention_norm`/`mlp_norm` считается 2 HC-модуля:
    `hc_norm (hc*d) + down (hc*d × hc_lowrank) + up (hc_lowrank × hc*d) +
    block_inject (hc*d × hc_count)`;
  - финальный mixer: `hc_norm (hc*d) + down + up` (без inject) вместо
    `final_norm`;
  - qk-нормы внимания/GDN-нормы считаются как раньше.
  - Существующие пресеты: `hc_count=0, hc_lowrank=0`, `to_string()` без `hc=`,
    `parameter_count()` не изменился (проверено тестом `ExistingPresetsStayNeutral`).
- Сериализация: `src/serialize/checkpoint.cpp`, `kVersion` остаётся **24**;
  в конец v24-конфига добавлены `int64 hc_count` и `int64 hc_lowrank`
  (итого v24-поля: 12 байт этапа 1 + 16 байт этапа 2 = 28 байт).
  Чтение — под `if (version >= 24)`; v22 и ниже читаются с дефолтами `0/0`.
  `tests/test_train.cpp` (`v24_fields=28`) и синтетическая v22-фикстура
  в `CheckpointRoundTripV24AndOldV22` (`config_end=16+523`, вырезаются 28 байт)
  обновлены.

## 2. Формулы HC / Gated Residual (сверено с первоисточником)

Источник: `results/tessera_progress/qwen4_spec/sources/modeling_qwen4_moe.py`:
`Qwen4MoeTextRMSNorm` L75-91, `Qwen4MoeTextGatedResidual` L1511-1539,
`Qwen4MoeTextDecoderLayer.forward` L1557-1592,
`Qwen4MoeTextModel.__init__/forward` L1605-1700, `_init_weights` L1005-1032.

Для каждого подслоя (attention/GDN, затем MLP/MoE):

```
hc_dim = hc_count * d_model
hn = grouped_rms_norm_1pw(h)             # группа d_model на каждый из hc_count потоков,
                                         # вес (1+w), w init 0
mix = sigmoid(up(silu(down(hn) / hc_count)))  # down: hc_dim→hc_lowrank, up: hc_lowrank→hc_dim
mix = mix.unflatten(-1, (hc_count, d_model))  # flatten order: поток-мажорный (hc,d)
mixed = mean_s(mix_s * hn_s)             # (B,S,d_model) — вход подслоя
inj = 2 * sigmoid(block_inject(hn) / hc_count)  # (B,S,hc_count)
y = sublayer(mixed)                      # attention/GDN или MLP/MoE
h_new = h + (y[:,None,:] * inj[:,:,None]).flatten(-2)   # (B,S,hc_dim)
```

- Старт: `h = embed[ids].repeat(1,1,hc_count)` — в нашей реализации
  `cat([hidden]*hc_count, axis=2)` (одинаковая поток-мажорная раскладка).
- Финальный `hyper_connection_mixer` (`use_combine=False`): только
  `grouped_rms_norm_1pw → down → silu(/hc) → up → sigmoid → mean_s`;
  **финальной RMSNorm нет** — её роль выполняет mixer (`lm_head` получает
  `(B,S,d_model)`). В HF `Qwen4MoeTextModel` финального `norm` нет.
- В HC-режиме у слоя **нет** отдельных `attention_norm`/`mlp_norm` — их
  функции выполняет `attn_hyper_connection`/`mlp_hyper_connection`
  (`Qwen4MoeTextDecoderLayer.__init__` L1542-1554).
- `input_mix_weight_down/up` и `block_inject_weight` — `Linear(..., bias=False)`
  с generic init HF (`normal`, std=`initializer_range`=config.init_std=0.02);
  `hc_norm.weight` стартует с нуля `(1+w)`. При нулевом `block_inject_weight`
  `inj = 2*sigmoid(0) = 1.0` — проверено тестом `HcInitWeightsAndInjection`
  (в старте веса случайные малые, смещение отсутствует, поэтому `inj ≈ 1.0`).
- Имена параметров (как в HF):
  `block.{i}.attn_hyper_connection.{hc_norm.weight,input_mix_weight_down.weight,input_mix_weight_up.weight,block_inject_weight.weight}`,
  `block.{i}.mlp_hyper_connection.{...}`,
  `hyper_connection_mixer.{hc_norm.weight,input_mix_weight_down.weight,input_mix_weight_up.weight}`.

## 3. Изменения в модели

Файлы: `src/nn/model.h`, `src/nn/model.cpp`.

- Новый класс `GatedResidual` (`model.h/.cpp`):
  - `GatedResidual(config, use_combine, rng)`; поля `norm_weight_`,
    `input_mix_weight_down_`, `input_mix_weight_up_`, `block_inject_weight_`
    (последний только при `use_combine=true`);
  - `normalize()` — grouped RMSNorm через примитивы autograd
    (`reshape → mean(x²) по оси d → sqrt(var+eps) → div → *(1+w)`), поэтому
    forward/backward полностью дифференцируемы без новых ядер;
  - `mix_from_normalized()` — low-rank mixer + mean по потокам;
  - `forward_combine()` — возвращает `mixed`, `residual`, `injection_weights`;
  - `forward_mixer()` — финальный mixer без inject;
  - `collect(prefix, out)` / `freeze()`.
- `Block`:
  - при `uses_hc()` создаёт `attn_hyper_connection_` и `mlp_hyper_connection_`
    вместо `attention_norm_`/`mlp_norm_`;
  - `Block::forward` в HC-ветке: attention HC → `run_attention(mixed)` →
    inject в residual → MLP HC → `run_mlp(mixed)` → inject;
    inject реализован как `reshape`/broadcast `mul`/`reshape`/`add`
    (эквивалент `y[:,None,:] * inj[:,:,None]`);
  - `collect`/`freeze` для HC-модулей (имена выше); `sandwich_norm`,
    `post_norm`, при `uses_hc()` запрещены `validate()` (старые ветки не
    изменены);
  - `stats` (residual_rms/max_abs/kurtosis и GDN/attention статистика)
    собираются как раньше (residual теперь размерности `hc*d`).
- `Model`:
  - при `uses_hc()` создаёт `hyper_connection_mixer_` и не создаёт `final_norm_`;
  - `forward`: после эмбеддинга/масштаба/позиции — repeat по `hc_count`;
    после всех слоёв — `hyper_connection_mixer_.forward_mixer(hidden)` вместо
    `final_norm_.forward(hidden)`; далее прежний `lm_head`;
  - `parameters()`/`collect`: при HC — `hyper_connection_mixer` вместо
    `final_norm`; `enable_lora()`/`freeze()` замораживает mixer вместо
    `final_norm_`;
  - `forward_last`, `loss`, `KvCache` работают без изменений: HC-потоки
    stateless (зависят только от текущих токенов), KV-кэш хранит K/V
    подслоёв внимания; пошаговый `forward_last` с кэшем проверен на HC
    (допуск 2e-4).
  - Тренер (`src/train/trainer.cpp`) не менялся: параметры HC попадают в
    общий список `model.parameters()`/`trainable_parameters()`, оптимизатор и
    чекпоинт работают штатно. В smoke-метриках 1D `hc_norm` попали в группу
    `norm` (2304 = 4×2×256 + 256), остальные HC-матрицы — в `other`
    (138496 = 47360−2304... с учётом qwen35-части; без ошибок).
- Legacy-путь при `hc_count <= 1`: ветвления `uses_hc()` выключены, старые
  пресеты используют прежние нормы/final_norm/parameter_count и бит-в-бит
  прежнее поведение (Qwen4-golden этапа 1 и все пресеты проходят без изменений).

## 4. Golden-сверка с Python-эталоном

- Новый независимый numpy-эталон:
  `results/tessera_progress/qwen4_impl/qwen4_hc_golden.py` (переиспользует
  операции этапа 1 из `qwen4_core_golden.py`, добавляет repeat embed, HC
  grouped norm/mix/inject, финальный mixer и отсутствие финальной нормы).
  Вывод сохранён в `golden_hc_output.json`.
- Конфиг golden: `vocab=11, d_model=8, n_layers=2, head_dim=16,
  partial_rope_dim=4, n_k=2, n_v=4 (2:1), n_experts=4, top_k=2, shared=6,
  aux=0.001, untied, hc_count=4, hc_lowrank=4`; веса — детерминированный LCG
  по `FNV-1a64(имя параметра)` (как этап 1).
- Зафиксировано в `tests/test_qwen4.cpp` (`HcGoldensMatchPythonReference`):
  44 логита (`ids={1,3,7,2}`), `loss = 2.380793763340525`
  (`ce = 2.378790277303022`, `aux = 0.0020034860375031578`), допуск `2e-4`.
  C++ golden прошёл в Debug и Release AVX2.
- Backward: `HcBackwardFiniteAndNumeric` проверяет конечность/определённость
  всех градиентов, ненулевые градиенты `hc_norm`, `input_mix_weight_down/up`,
  `block_inject_weight` и `hyper_connection_mixer.hc_norm`, а также
  численную сверку (центральная разность, шаг `1e-2`, допуск `5e-3`) для 7
  HC-параметров (включая mixer).
- Детерминизм: повторный forward и вторая модель с теми же весами
  (через LCG) совпадают бит-в-бит; отдельно проверена детерминированность
  инициализации по seed (`HcInitWeightsAndInjection`).
- Checkpoint: `HcCheckpointRoundTripV24` — v24 roundtrip HC-модели
  (config/веса/логиты, version=24); `CheckpointRoundTripV24AndOldV22`
  по-прежнему читает синтетическую v22-фикстуру с дефолтами `hc=0/0`.

## 5. Тесты

`tests/test_qwen4.cpp` — добавлены 5 тестов (набор `Qwen4`: 13 тестов):
`HcConfigValidateAndParams`, `HcInitWeightsAndInjection`,
`HcGoldensMatchPythonReference`, `HcBackwardFiniteAndNumeric`,
`HcCheckpointRoundTripV24`; в `ExistingPresetsStayNeutral` добавлены проверки
`!uses_hc()`, `hc_count==0`, `hc_lowrank==0`, отсутствие `"hc="` в `to_string`.

- Clean Debug (`out\build\msvc`: clean 93 файла → `llm_tests --parallel 4`,
  лог `out\build\qwen4_hc_dbg_clean_build.log`):
  - `llm_tests Qwen4`: **13 OK, 0 fail** (`out\build\qwen4_hc_dbg_test_qwen4_clean.log`);
  - `llm_tests Model`: **44 OK, 0 fail** (`out\build\qwen4_hc_dbg_test_model_clean.log`);
  - `llm_tests Train`: **44 OK, 0 fail** (`out\build\qwen4_hc_dbg_test_train_clean.log`).
- Clean Release AVX2 (`out\build\msvc-release-avx2`: clean 95 файлов →
  `llm_tests train --parallel 4`, лог `out\build\qwen4_hc_rel_clean_build.log`):
  - `llm_tests Qwen4`: **13 OK, 0 fail** (`out\build\qwen4_hc_rel_test_qwen4.log`);
  - `llm_tests Model`: **44 OK, 0 fail** (`out\build\qwen4_hc_rel_test_model.log`);
  - `llm_tests Train`: **44 OK, 0 fail** (`out\build\qwen4_hc_rel_test_train.log`).

## 6. Smoke (2 шага, Release AVX2)

Команда: `out\build\msvc-release-avx2\train.exe data\tinyshakespeare.txt
data\shakespeare-1024.bpe "<qwen4-core+HC override qwen35>" 2 2 0.0 1234
out\build\qwen4_hc_smoke.llmw`; пресет:
`qwen35:norm=gemma_rmsnorm,tie_embeddings=false,linear_num_value_heads=4,
linear_output_gate=sigmoid,n_routed_experts=4,top_k_experts=2,
n_shared_experts=1,moe_ffn_hidden=24,shared_expert_hidden=24,
moe_shared_sigmoid_gate=true,moe_norm_topk_prob=true,
moe_aux_loss_global=true,moe_aux_loss_coef=0.001,hc_count=4,hc_lowrank=8`
(финальный пресет `qwen4` не регистрировался).

- `exit=0`; лог `out\build\qwen4_hc_smoke.log`,
  метрики `out\build\qwen4_hc_smoke.llmw.metrics.json`.
- Модель: `hc=4/lr8`, params `total=357000`, `trainable=357000`
  (этап 1: 310216; +47360 HC − 576 старых pre/final-норм = 357000),
  weights `1.428 MB`, checkpoint `1 436 798` байт.
- Потери: начало `6.9309` → конец шага 2 `6.9493` (`6.9493` в строке шага),
  validation loss `6.9414`, `gate_open_fraction=0.5`, все 4 слоя
  диагностируются, чекпоинт/истории записаны.

## 7. Изменённые/добавленные файлы

- `src/nn/config.h`, `src/nn/config.cpp` — HC-поля, `uses_hc()`,
  `has_qwen4_features()`, `validate()`, `parameter_count()`, `to_string()`,
  `operator==`, override-парсер.
- `src/nn/model.h`, `src/nn/model.cpp` — `GatedResidual`, HC-ветки
  `Block`/`Model`, параметры/инициализация/forward/backward/кэш/заморозка.
- `src/serialize/checkpoint.cpp` — v24: `hc_count`, `hc_lowrank` (+16 байт).
- `tests/test_qwen4.cpp` — golden HC + 5 тестов, проверки нейтральности.
- `tests/test_train.cpp` — `v24_fields=28`.
- `results/tessera_progress/qwen4_impl/qwen4_hc_golden.py`,
  `golden_hc_output.json`, `phase2_hc.md`.
- Логи сборок/тестов/smoke — `out\build\qwen4_hc_*` (не отслеживаются git).
- Не тронуты: `results/reference_5seeds/`, `PLAN.md`, `README.md`,
  `summary.md`, `IDEAS.md`; коммитов не делал, ветка `arch/qwen4`.

## 8. Отклонения и открытые вопросы (PLE / далее)

1. **Раскладка параметров HC vs таблица design §4**: в HF
   `Qwen4MoeTextDecoderLayer` нет отдельных `attention_norm`/`mlp_norm`, и
   `parameter_count()` в HC-режиме их не считает (design §4 ошибочно включал
   «базовые RMSNorm слоя 512»). В эталоне порт = первоисточник HF; при
   импорте реального чекпоинта имена/число параметров совпадают с HF
   (`attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`).
2. **Финальная RMSNorm**: отсутствует только при `hc_count > 1` (HC-режим).
   Если Qwen4-конфиг без HC (только ядро этапа 1), сохраняется старый путь с
   `final_norm` (ради bit-в-bit golden этапа 1 и обратной совместимости).
3. **v24-формат**: версия оставлена 24, как требовало ТЗ (ветка не merged),
   но формат расширен на 16 байт. Старые v24-чекпоинты этапа 1 (до этапа 2) с
   этим кодом не читаются; v22 и ниже читаются корректно. Если где-то уже
   есть сохранённые v24-файлы этапа 1 — нужен отдельный переходный путь.
4. **Группировка параметров в trainer-метриках**: `hc_norm.*` попали в группу
   `norm`, матрицы HC — в `other` (отдельная группа `hc` не добавлялась,
   trainer не менялся). На обучение/оптимизатор это не влияет; для
   читаемости отчётов можно добавить группу `hc` отдельным PR.
5. **HC в `LayerNorm`-режиме** не поддерживается: HC требует Qwen4-инварианты
   (`kGemmaRmsNorm`), grouped norm реализован с `(1+w)` жёстко, как в HF.
6. **PLE (этап 3)**: `GatedResidual.normalize` уже изолирован как grouped
   RMSNorm `(1+w)` по группе d — при переносе PLE можно переиспользовать эту
   логику для `norm_key/norm_query/norm_conv`. PLE-слой в HF прибавляет свой
   выход к `hidden_states` HC-транка `(B,S,hc*d)` до attention-HC; в нашем
   `Block::forward` HC-ветка пока не содержит PLE-хука (в Qwen4 `ple_dim==0`,
   Qwen4-PLE будет отдельными полями этапа 3).
7. **Инициализация линейных HC-матриц**: использован `config.init_std`
   (`0.02`, generic `PreTrainedModel._init_weights` нормальный init для
   `nn.Linear`); HF-файл `modeling_qwen4_moe.py` собственного init для
   `Qwen4MoeTextGatedResidual` не задаёт. Если в конкретной версии transformers
   `super()._init_weights` использует kaiming_uniform для Linear — при импорте
   реальных весов это не важно (веса приходят из чекпоинта), для обучения с
   нуля соответствует принятому в порте `init_std`.
8. **QSA/mRoPE/MTP/vision/HF/GGUF import/export/runner** не реализованы и не
   затронуты этапом 2 (как и этапом 1; см. `phase1_core.md`).
