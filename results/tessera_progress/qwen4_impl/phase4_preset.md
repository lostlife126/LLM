# Qwen4 — этап 4 «чистый пресет `qwen4` ~1.5M» (пресет, тесты, сборки, smoke)

Ветка: `arch/qwen4` (коммитов не делал). Базовые коммиты этапов 1–3:
`9a1b3ca` (ядро), `8af098a` (HC / Gated Residual), `a1cc4f5` (PLE / n-gram).
Область этапа: именованный пресет `ModelConfig::qwen4()` и его регистрация
в `by_name`, без изменения существующих пресетов и без env-флагов.
QSA, mRoPE, MTP, vision, HF/GGUF import/export/runner не трогались.

## 1. Конфигурация пресета `qwen4`

Файлы: `src/nn/config.h` (объявление `static ModelConfig qwen4();`),
`src/nn/config.cpp` (реализация, `by_name`: `qwen4` и алиас `qwen-4`,
строка списка пресетов в сообщении об ошибке обновлена).

| Поле | Значение | Комментарий |
|---|---|---|
| `vocab_size` | 1024 | протокол TinyShakespeare |
| `max_seq_len` | 64 | как у `tessera`/`nano` |
| `d_model` | 128 | бюджет этапа 4 |
| `n_layers` | 4 | 3 linear_attention + 1 full |
| `n_heads` | 4 | полное внимание Q |
| `n_kv_heads` | 2 | GQA 2:1 |
| `head_dim_override` | 32 | `head_dim=32` (Qwen4: head_dim=256 при d=2048) |
| `partial_rope_dim` | 8 | 0.25 × head_dim (у Qwen4 64 из 256) |
| `rope_theta` | `1e7` | как у Qwen4 |
| `norm_eps` | `1e-6` | как у Qwen4 |
| `init_std` | 0.02 | дефолт (HF `initializer_range=0.02`) |
| `norm` | `NormKind::kGemmaRmsNorm` | `(1+w)`, init 0 |
| `position` | `PositionKind::kRope` | |
| `ffn` | `FfnKind::kSwiGlu` | MoE-эксперты SwiGLU |
| `post_norm` | false | |
| `qk_norm` | true | QK-RMSNorm полного внимания |
| `attention_bias` | false | |
| `mlp_bias` | false | |
| `z_loss_coef` | 0 | |
| `dropout` | 0 | |
| `tie_embeddings` | false | untied `token_embedding` + `lm_head` |
| `embedding_rank` | 0 | |
| `head_dim_override` | 32 | |
| `scale_embeddings` | false | |
| `sandwich_norm` | false | |
| softcap-поля | 0 | |
| `sliding_window`/`pattern` | 0/0 | |
| `rope_local_theta` | 0 | |
| `attn_scale_scalar` | 0 | |
| `shared_kv_layers` | 0 | |
| `ple_dim` | 0 | Gemma4-PLE off; используется Qwen4 PLE |
| `v_norm` | false | |
| `layer_output_scale` | false | |
| `full_attention_interval` | 4 | |
| `layer_linear_attention` | `{1, 1, 1, 0}` | слои 0,1,2 — GDN; 3 — full attention |
| `linear_conv_kernel` | 4 | |
| `linear_key_head_dim` | 16 | == `linear_value_head_dim`; вдвое меньше head_dim full (у HF 128/256) |
| `linear_value_head_dim` | 16 | |
| `linear_num_key_heads` | 4 | |
| `linear_num_value_heads` | 8 | 2:1 к key-головам (у HF 16/32) |
| `linear_output_gate` | `OutputGateAct::kSigmoid` | Qwen4 `output_gate_type="sigmoid"` |
| `attn_output_gate` | true | sigmoid output gate полного внимания |
| `n_routed_experts` | 4 | Qwen4: 256 |
| `top_k_experts` | 2 | Qwen4: 8 |
| `n_shared_experts` | 1 | |
| `moe_ffn_hidden` | 32 | `d/4` (у HF 512 при d=2048) |
| `shared_expert_hidden` | 32 | == `moe_ffn_hidden` (validate требует `0` или `moe_ffn_hidden * n_shared_experts`) |
| `moe_sigmoid_score` | false | мягкий softmax-роутер |
| `moe_aux_loss_coef` | `0.001` | |
| `moe_routed_scale` | 1.0 | |
| `moe_balance_bias_gamma` | 0.0 | |
| `moe_shared_sigmoid_gate` | true | `shared(x) * sigmoid(W_g x)` |
| `moe_norm_topk_prob` | true | |
| `moe_aux_loss_global` | true | глобальная нормировка Switch-aux-loss по всем MoE-слоям |
| `hc_count` | 4 | 4 потока Gated Residual |
| `hc_lowrank` | 16 | `d/8` (у HF 256 при d=2048) |
| `ple_layer_ids` | `{2}` | 1-based → 0-based слой 1 (linear_attention/GDN) |
| `ple_embed_dim` | 128 | == `d_model` (у HF 2048) |
| `ple_conv_kernel_size` | 4 | |
| `ngram_size` | 3 | биграммы + триграммы |
| `heads_per_ngram` | 8 | 16 голов, `head_dim_per_ngram=128/16=8` |
| `ngram_vocab_size_base` | 3804 | основной рычаг бюджета; 16 простых 3821…3929, сумма 62 044 |
| `ngram_vocab_divisor` | 512 | padded_vocab = 62 464 |
| `ple_seed` | 1234 | |
| `ple_eos_token_id` | 257 | `Bpe::kEos` нашей 1024-лексики; сброс n-грамм на EOS |
| `ffn_hidden` | 128 | в MoE-режиме dense-FFN не используется (нужно >0 для validate) |
| `mla_kv_rank`/`mla_rope_dim` | 0/0 | MLA off |
| `mtp_depth`/`mtp_loss_weight` | 0/0.0 | MTP отложен |
| механизмы Tessera (cross/event/segment/phasor/hyper/branch/register) | 0/-1 | off |
| `layer_head_dim`/`layer_ffn_hidden`/`layer_sliding`/`layer_rope_theta`/`layer_partial_rope_dim`/`layer_kv_sources`/`rope_freqs` | пустые | |

`to_string()`:
```
vocab=1024 d_model=128 layers=4 heads=4/2 head_dim=32 ffn=128 ctx=64 norm=gemma_rms/pre pos=rope ffn_kind=swiglu head_dim_override=32 moe=4/top2/shared1(h=32)/aux0.001/shared_sigmoid_gate/norm_topk/shared_h=32/aux_global hc=4/lr16 ple_ngram=3x8/dim128/base3804/k4/eos257@2 qk_norm qwen35 interval=4 linear=(4x16,8x16,k4) partial_rope=8 attn_gate linear_gate=sigmoid untied params=1535648
```

## 2. Разбивка параметров (ручной расчёт == `parameter_count()` == `Model`)

| Компонент | Формула | Параметров |
|---|---|---:|
| Embedding + lm_head (untied) | `2 × 1024 × 128` | 262 144 |
| GDN, 3 linear-слоя | на слой: `128×256` (qkv) + `128×128` (z) + `2×128×8` (α/β) + `128×128` (out) + `256×4` (conv) + `2×8` (dt/A) + `16` (norm) = 68 640; `×3` | 205 920 |
| Full attention, 1 слой | `128×256` (Q+gate) + `128×128` (O) + `2×128×2×32` (K/V) + `2×32` (q/k norm) | 65 600 |
| MoE, 4 слоя | на слой: `4×3×128×32` (routed) + `128×4` (router) + `3×128×32` (shared) + `128` (shared gate) = 62 080; `×4` | 248 320 |
| HC / Gated Residual | на модуль: `512` (norm) + `512×16` (down) + `16×512` (up) + `512×4` (inject) = 18 944; `4 слоя × 2 модуля × 18 944 = 151 552`; финальный mixer `512 + 2×512×16 = 16 896` | 168 448 |
| PLE (слой 1) | таблица `padded_vocab 62 464 × head_dim 8 = 499 712`; `key_proj 128×512 = 65 536`; `value_proj 128×128 = 16 384`; 3 grouped norm `3×512 = 1 536`; conv `512×4 = 2 048` | 585 216 |
| **Итого** | `262 144 + 205 920 + 65 600 + 248 320 + 168 448 + 585 216` | **1 535 648** |

Отдельных `attention_norm`/`mlp_norm`/`final_norm` в HC-режиме нет — их роль
выполняют HC-модули (см. этап 2). `ParameterCount` в `Model` совпадает с
формулой; в тесте `PresetConfigValidateAndParams` дополнительно проверены
суммы по группам имён (`token_embedding`+`lm_head`, `.linear_attention.`,
`.attention.`, `.moe.`, HC, `.ple.`) и нулевая группа `other`.

## 3. Бюджет и подгонка

Цель — параметрический паритет с `tessera_4l_wide_hd64` (**1 536 132**) при
условии `parameter_count() ≤ 1 536 132` (допустимо ±1–2k, как у других
пресетов: 1 535 872 / 1 535 108 / 1 535 107).

Выбрана «HF-пропорциональная» база: GDN head_dim 16 (½ от full head_dim 32,
как 128/256 у HF), key/value heads 4/8 (2:1), MoE hidden 32 (`d/4`), 4 routed
top-2 + 1 shared, HC `hc_lowrank=16` (`d/8`, как 256 у HF при 2048). Не-табличная
часть вместе с embed/lm_head/full/GDN/MoE/HC/PLE-overhead даёт **1 035 936**
параметров. Остаток бюджета закрывается n-граммной таблицей
`padded_vocab × 8`; `padded_vocab` кратен `ngram_vocab_divisor=512`, поэтому
шаг таблицы = 4 096 параметров.

Подбор `ngram_vocab_size_base` (скрипт `qwen4_preset_budget.py`, перебор
структурных вариантов и base; `qwen4_preset_probe.cpp` — контрольный расчёт
через реальный `config.cpp`):

| base | простые (16 голов) | сумма | padded (÷512) | таблица | всего |
|---:|---|---:|---:|---:|---:|
| 3804 | 3821, 3823, 3833, …, 3917, 3919, 3923, 3929 | 62 044 | 62 464 | 499 712 | **1 535 648** |
| — | — | — | — | — | цель 1 536 132, отклонение **−484** |

Ближайшая снизу достижимая конфигурация при выбранной структуре — ровно
1 535 648 (−484 от цели; ближе, чем у эталонных 1 535 872/−260 и
1 535 108/−1024). Сверху при той же структуре было бы 1 539 744 (+3 612), что
хуже. Другие структурные комбинации дают минимум −388…+4, но требуют менее
пропорциональных HF размерностей (например, `n_routed_experts=6` или иные
head_dim/ранги), поэтому выбран HF-пропорциональный вариант.

## 4. Что отложено / отклонения и примечания

- **QSA indexer** — отложен (full-attention слой dense causal; при seq=64
  QSA с budget 2048 вырождается в dense attention, как отмечено в design §4).
- **MTP** — отложен (`mtp_depth=0`; в HF MTP используется только при обучении
  и игнорируется при загрузке `^mtp.*`).
- **Vision tower** — отложен (text-only порт).
- **mRoPE** — для текста вырождается в partial RoPE; используется
  `partial_rope_dim=8` (`0.25 × head_dim`), как у Qwen4 (`partial_rotary_factor=0.25`).
- **PLE EOS = 257** (`Bpe::kEos` рабочей 1024-лексики; у HF `eos_token_id=248044`);
  PLE layer id `{2}` (1-based, как в `qwen4_config.json`) → 0-based слой 1
  (linear_attention/GDN), что проверяется `validate()`.
- **`shared_expert_hidden`**: в HF Qwen4 shared_expert_intermediate_size=512
  совпадает с moe_intermediate_size=512; наш `validate()` требует
  `shared_expert_hidden == 0` или `moe_ffn_hidden * n_shared_experts`, поэтому
  задано `32 == 32×1` (это не независимый рычаг бюджета). `0` дал бы тот же
  размер (fallback в `parameter_count()`/модели — `moe_ffn_hidden*n_shared`).
- **`ffn_hidden=128`** — dense-FFN не используется в MoE-режиме и на параметры
  не влияет (нужно >0 для общей проверки `validate()`).
- **Новых полей/механизмов не добавлялось**, существующие пресеты не менялись:
  их конфиги и `parameter_count()`/`to_string()` зафиксированы в тесте
  `ExistingPresetsStayNeutral` (25 пресетов, эталонные `params` и FNV1a64
  хэши строк), плюс все прежние тесты Model/Train/Qwen4.
- Прочие ограничения Qwen4 из этапов 1–3 (v24 формат, `split_ngram_parts`
  не реализован, буферы PLE не в чекпоинте, padding-mask не применяется)
  остаются в силе; подробности — `phase1_core.md`, `phase2_hc.md`,
  `phase3_ple.md`.

## 5. Изменённые/добавленные файлы

- `src/nn/config.h` — объявление `static ModelConfig qwen4();`.
- `src/nn/config.cpp` — реализация `ModelConfig::qwen4()`, регистрация
  `by_name` (`qwen4`, `qwen-4`), обновлён список пресетов в сообщении.
- `tests/test_qwen4.cpp` — в `ExistingPresetsStayNeutral` добавлены эталонные
  `parameter_count` и FNV1a64-хэши `to_string()` для 25 старых пресетов;
  новые тесты `PresetConfigValidateAndParams`,
  `PresetInitDeterministicForwardBackward`, `PresetCheckpointRoundTripV24`
  (21 тест Qwen4 суммарно).
- `tests/test_model.cpp` — `qwen4` добавлен в
  `StructuralBudgetPresetsAreConsistent` (params 1 535 648, `by_name`,
  `Model::parameter_count()`); цикл по кейсам заменён на `sizeof(cases)/...`.
- `results/tessera_progress/qwen4_impl/qwen4_preset_budget.py`,
  `qwen4_preset_probe.cpp`, `phase4_preset.md` (untracked отчёты/скрипты).
- Не тронуты: `results/reference_5seeds/`, `PLAN.md`, `README.md`,
  `summary.md`, `IDEAS.md`; коммитов не делал, ветка `arch/qwen4`.

## 6. Сборки, тесты, smoke

- **Clean Debug** (`out\build\msvc`: clean → `--target llm_tests --parallel 4`,
  93 шага, лог `out\build\qwen4_phase4_dbg_clean_build.log`):
  - `llm_tests Qwen4`: **22 OK, 0 fail**
    (`out\build\qwen4_phase4_dbg_test_qwen4.log`);
  - `llm_tests Model`: **44 OK, 0 fail**
    (`out\build\qwen4_phase4_dbg_test_model.log`);
  - `llm_tests Train`: **44 OK, 0 fail**
    (`out\build\qwen4_phase4_dbg_test_train.log`).
- **Clean Release AVX2** (`out\build\msvc-release-avx2`: clean →
  `--target llm_tests train --parallel 4`, 95 шагов, лог
  `out\build\qwen4_phase4_rel_clean_build.log`):
  - `llm_tests Qwen4`: **22 OK, 0 fail**
    (`out\build\qwen4_phase4_rel_test_qwen4.log`);
  - `llm_tests Model`: **44 OK, 0 fail**
    (`out\build\qwen4_phase4_rel_test_model.log`);
  - `llm_tests Train`: **44 OK, 0 fail**
    (`out\build\qwen4_phase4_rel_test_train.log`; запускался из
    `out\build\qwen4_train_rel_run` для изоляции временных файлов).
- **Smoke 2 шага Release `train.exe` с пресетом `qwen4` (без env):**
  - команда:
    ```
    out\build\msvc-release-avx2\train.exe data\tinyshakespeare.txt
    data\shakespeare-1024.bpe qwen4 2 2 0.0 1234
    out\build\qwen4_phase4_smoke.llmw
    ```
  - `EXIT=0` (лог `out\build\qwen4_phase4_smoke.log`);
  - модель: `qwen4`, `params=1535648` (строка `модель:` содержит
    `moe=4/top2/shared1(h=32)... hc=4/lr16
    ple_ngram=3x8/dim128/base3804/k4/eos257@2 ... untied
    params=1535648`);
  - `параметров: 1535648, обучаемых: 1535648, из них с распадом веса: 1529344`;
  - в `qwen4_phase4_smoke.llmw.metrics.json`: `"preset": "qwen4"`,
    `params.total = 1535648`, `params.trainable = 1535648`;
  - потери: начало `6.9218` → конец шага 2 `6.9445`, validation loss
    `6.9271` (перплексия 1019.6), все 4 слоя диагностируются, `gate_open=50%`;
  - записаны: `qwen4_phase4_smoke.llmw` (6 151 823 байт),
    `.metrics.json`, `.history.csv`, `.validation.csv`, `.layers.csv`,
    `.resume` (18 448 135 байт).

Команда smoke (Release AVX2, без env-флагов):
```
out\build\msvc-release-avx2\train.exe data\tinyshakespeare.txt
data\shakespeare-1024.bpe qwen4 2 2 0.0 1234
out\build\qwen4_phase4_smoke.llmw
```
