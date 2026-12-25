# Qwen4 — этап 1 «ядро» (реализация, golden, сборки, smoke)

Ветка: `arch/qwen4` (от `main` = `b602603`). Коммитов не делал.
Область этапа: только ядро (RMSNorm `(1+w)`, GDN, MoE, full attention,
untied, конфиг/валидация/чекпоинт/тесты). HC, PLE/ngram, QSA, MTP-изменения и
vision **не реализованы** (см. «Отклонения и открытые вопросы»).

## 1. Новые/изменённые поля `ModelConfig`

Файлы: `src/nn/config.h`, `src/nn/config.cpp`.

| Поле | Тип / дефолт | Семантика |
|---|---|---|
| `OutputGateAct` (enum) | `{kSilu=0, kSigmoid=1}` | активация выходного гейта GDN |
| `linear_output_gate` | `kSilu` | GDN: `silu(z)` (Qwen3.5, дефолт) или `sigmoid(z)` (Qwen4 `output_gate_type="sigmoid"`, modeling_qwen4_moe.py L99-113, L491) |
| `moe_shared_sigmoid_gate` | `false` | Qwen4: `shared_out * sigmoid(W_g x)`; в HF `shared_expert_gate` (modeling L727, L736) |
| `moe_norm_topk_prob` | `false` | при true нормировка top-k весов к сумме 1 **без** `+1e-6` (HF `router_top_value /= sum`, L714-715); при false — историческая формула с `1e-6` |
| `shared_expert_hidden` | `0` | ширина shared-эксперта; 0 = `moe_ffn_hidden * n_shared_experts`; для Qwen4 = 512 (в мини-конфиге = `moe_ffn_hidden`) |
| `moe_aux_loss_global` | `false` | при true — глобальная нормировка Switch-aux-loss по всем MoE-слоям, как в HF `load_balancing_loss_func` L2429-2507 (и с множителем `E`); при false — прежняя per-layer формула (бит-совместимость старых пресетов) |
| `has_qwen4_features()` | метод | `moe_shared_sigmoid_gate \|\| moe_norm_topk_prob \|\| linear_output_gate==kSigmoid` (этап 1; HC/PLE/QSA добавятся в этапах 2–3) |

- RMSNorm `(1+w)` реализуется существующим `NormKind::kGemmaRmsNorm`
  (вес инициализируется нулём, `Norm::forward` использует `1 + w`, `model.cpp`
  L73-99). Отдельный вид нормы не добавлялся. QK-норма full attention и
  `attention_norm/mlp_norm/final_norm` в Qwen4-режиме используют `kGemmaRmsNorm`
  (`Attention` уже выбирает ветку `1+w` и init 0, `model.cpp` L273-280, L382-386).
  GDN `RMSNormGated` остаётся с обычным весом ones (init ones уже был).
- Все новые поля добавлены в `validate()`, `operator==`, `to_string()`,
  override-парсер (`moe_shared_sigmoid_gate` + алиас `moe_shared_gate`,
  `moe_norm_topk_prob`, `shared_expert_hidden`, `moe_aux_loss_global`,
  `linear_output_gate=silu|sigmoid`), `parameter_count()` и чекпоинт.
- Дефолты всех новых полей нейтральны: `ExistingPresetsStayNeutral` проверяет
  все пресеты (`nano/tiny/small/gemma1-4/qwen2/3/35/tessera*/deepseek*/mistral*`).

## 2. Модель и валидация

Файлы: `src/nn/model.h`, `src/nn/model.cpp`, `src/nn/config.cpp`.

- **GDN (`LinearAttention::forward`)**: выбор `sigmoid(z)` vs `silu(z)` по
  `linear_output_gate`. Grouped value heads уже поддержаны существующим
  `expand_heads` (`n_v = n_k * group`, repeat_interleave, `model.cpp` L886-899);
  `validate()` требует `linear_num_value_heads % linear_num_key_heads == 0`
  (существующая проверка Qwen3.5), а в Qwen4-режиме также
  `linear_key_head_dim == linear_value_head_dim`. `dt_bias` (ones) и `A_log`
  (`log(uniform(0.01,16))`) уже инициализировались как в HF (L818-823);
  проверено тестом `InitWeightsMatchHF`. `l2norm` eps = `config.norm_eps`
  (для Qwen4 1e-6); масштаб `1/sqrt(head_k_dim)` уже есть (`gdn_scale`).
- **Full attention**: раскладка `q_proj` `[q(hd), gate(hd)]` per-head уже была
  реализована (`Attention::forward` L365-378, reshape
  `(B,S,heads,2*hd)`); GQA (`repeat_kv`), `head_dim_override`, partial RoPE
  (`partial_rope_dim`), QK-norm `(1+w)` и sigmoid-гейт (`result * sigmoid(gate)`)
  уже были. Добавлены только golden-проверка и совместимость validate с
  `kGemmaRmsNorm` в Qwen4-режиме. Внутренний RoPE — adjacent-pair (`ops/rope.cpp`);
  HF halves-layout (`rotate_half`) конвертируется на импорте (как у Qwen3.5).
- **MoE (`MoEFeedForward`)**:
  - `shared_gate_` — `Linear(d_model -> 1, bias=false)` при
    `moe_shared_sigmoid_gate`; forward:
    `routed + shared(x) * sigmoid(shared_gate(x))`. Добавлен в `collect`,
    `freeze`, `parameters`, `parameter_count` (+`d_model` на слой).
  - `shared_expert_hidden` учитывается в конструкторе shared `Mlp` и
    `parameter_count`; при 0 сохранено прежнее `moe_ffn_hidden * n_shared`.
  - `moe_norm_topk_prob=true`: `masked / sum(masked)` без `1e-6`; при false
    сохранён прежний путь `masked / (sum + 1e-6)`.
  - `moe_aux_loss_global=true`: каждый MoE-слой складывает в
    `std::vector<MoEAuxLayerStats>` (hits, tokens, `mean_probs` узел ленты);
    `Model::forward` после слоёв считает
    `f_e = Σ_l hits_el / total_rows`,
    `P_e = Σ_l (tokens_l/total_rows) * mean_probs_el`,
    `aux = coef * E * Σ_e f_e P_e` (`mean(weighted) * coef * E * E`), добавляет
    один узел в `moe_aux_losses`. При false прежняя per-layer формула не
    тронута (бит-совместимость). Замечено: историческая per-layer формула
    фактически давала `coef * Σ fP` (без множителя E); глобальный режим
    соответствует HF (`coef * E * Σ fP` + одна нормировка на total_rows).
- **validate()**: существующие запреты сохранены для пресетов без Qwen4-флагов.
  В Qwen4-режиме (`has_qwen4_features()`):
  - разрешены `norm=kGemmaRmsNorm` + `has_qwen35_features()` (MoE+hybrid),
    изменены проверки Qwen3.5 и MoE-ветки на
    `norm==kRmsNorm || (has_qwen4_features() && norm==kGemmaRmsNorm)` и
    `!has_qwen35_features() || has_qwen4_features()`;
  - проверяются: SwiGLU/RoPE, отсутствие Gemma/Qwen2-допов, `mtp_depth==0`,
    `mean_pool` и т.п.; MoE: softmax (`!moe_sigmoid_score`), `gamma==0`,
    `routed_scale==1`, `moe_norm_topk_prob`, `moe_shared_sigmoid_gate`,
    `shared_expert_hidden == 0 || == moe_ffn_hidden*n_shared_experts`;
    attention/GDN: `qk_norm`, `attn_output_gate`,
    `head_dim_override>0`, `partial_rope_dim>0/чётный/<=head_dim`,
    `linear_key_head_dim==linear_value_head_dim`,
    `linear_output_gate==kSigmoid`;
  - поля MoE-расширений без `uses_moe()` запрещены;
  - `moe_aux_loss_global` разрешён и на старых MoE-пресетах (не входит в
    `has_qwen4_features()`), проверено `deepseek_v2:moe_aux_loss_global=true`.
- **untied**: `tie_embeddings=false` уже работает (отдельный `lm_head`,
  учитывается в `parameter_count` и `parameters()`); golden-конфиг untied,
  `ConfigValidateAndParams` сверяет фактический и формульный подсчёт.

## 3. Чекпоинт

Файл: `src/serialize/checkpoint.cpp`.

- `kVersion` поднят `22 -> 24`; `23` оставлена ветке 63.
- В `write_config` добавлены 5 полей (12 байт): 3 флага uint8
  (`moe_shared_sigmoid_gate`, `moe_norm_topk_prob`, `moe_aux_loss_global`),
  `shared_expert_hidden` int64, `linear_output_gate` uint8.
- `read_config_body` читает их только при `version >= 24`; для v22 и ниже
  действуют дефолты (`false/false/0/false/kSilu`), `validate()` проходит.
- Тест `Qwen4.CheckpointRoundTripV24AndOldV22`: v24 roundtrip (config + веса +
  логиты), а также синтетический v22-файл (v24 qwen35-чекпоинт с version=22 и
  удалёнными 12 байтами новых полей) читается с дефолтами и весами.
- Существующий `Train.CheckpointReadsVersion1` обновлён на `v24_fields=12`
  (иначе фикстура v1 не вырезала бы новые поля).

## 4. Golden-сверка с Python-эталоном

- `results/tessera_progress/qwen4_impl/qwen4_core_golden.py` — независимый
  numpy-эталон (float64, веса float32 из детерминированного LCG по
  `FNV-1a64(имя параметра)`). `golden_output.json` — сохранённый вывод.
- Покрывает сквозной прогон мини-модели (2 слоя: GDN + full attention),
  `vocab=11, d_model=8, head_dim=16, partial_rope_dim=4, n_k=2, n_v=4
  (2:1), n_experts=4, top_k=2, shared=6, aux=0.001, untied`:
  RMSNorm `(1+w)`; GDN (conv1d k=3 + SiLU, l2norm q/k, `repeat_interleave`
  2:1, recurrent delta rule, sigmoid-выходной гейт, RMSNormGated weight ones);
  full attention (`q_proj` per-head `[q, gate]`, QK-norm `(1+w)`, partial RoPE
  adjacent-pair, GQA, causal softmax, sigmoid gate); MoE (softmax, top-2,
  norm_topk без eps, SwiGLU эксперты, shared sigmoid gate, глобальный aux-loss);
  untied lm_head.
- Эталонные значения зафиксированы в `tests/test_qwen4.cpp`:
  44 логита (`ids={1,3,7,2}`), `loss = 2.354246668`
  (`ce=2.352233427`, `aux=0.002013241`). Допуск сверки `2e-4`.
  Наблюдаемое расхождение C++ (float32) с Python (float64): в пределах
  `2e-4` по логам/лоссу (тест зелёный; логиты совпали с первого раза после
  исправления имён norm-параметров).

## 5. Тесты

Новый файл: `tests/test_qwen4.cpp` (подключён в `CMakeLists.txt`).
8 тестов набора `Qwen4` (Debug и Release AVX2 — 8/8):

1. `ConfigValidateAndParams` — поля/`to_string`/`operator==`, `parameter_count`,
   негативные `validate()` (Qwen4-инварианты, MoE+hybrid без Qwen4-флагов,
   MoE-поля без MoE).
2. `ExistingPresetsStayNeutral` — все существующие пресеты проходят validate
   и не имеют включённых Qwen4-полей.
3. `OverridesParseNewFields` — override-парсер новых ключей (+ алиас
   `moe_shared_gate`), `deepseek_v2:moe_aux_loss_global=true`.
4. `InitWeightsMatchHF` — `kGemmaRmsNorm` init 0, GDN norm ones, `dt_bias`=1,
   `A_log` в `log([0.01,16])`, `shared_gate` (d×1), untied `lm_head`.
5. `GoldensMatchPythonReference` — сверка логитов и loss с Python-эталоном,
   детерминизм прохода и второй модели с теми же весами.
6. `BackwardFiniteAndAuxGlobalDiffers` — конечность/формы всех градиентов,
   ненулевые градиенты `shared_gate` и `a_log`, влияние aux-loss.
7. `KvCacheMatchesFullForward` — пошаговый forward с `KvCache` совпадает с
   полным (для гибрида GDN+full attention).
8. `CheckpointRoundTripV24AndOldV22` — v24 roundtrip + чтение v22-фикстуры.

## 6. Сборки, тесты, smoke

- **Clean Debug** (`out\build\msvc`: clean → `--target llm_tests --parallel 4`):
  успешно, 93/93 шагов, `out/build/qwen4_dbg_clean_build.log`.
  - `llm_tests.exe Model`: 44 OK, 0 fail (`out/build/qwen4_dbg_test_model.log`).
  - `llm_tests.exe Train`: 44 OK, 0 fail (`out/build/qwen4_dbg_test_train.log`).
  - `llm_tests.exe Qwen4` (после clean): 8 OK, 0 fail.
- **Clean Release AVX2** (`out\build\msvc-release-avx2`: clean → `llm_tests` +
  `train`, `--parallel 4`): успешно, 95/95 шагов,
  `out/build/qwen4_rel_clean_build.log`.
  - `llm_tests.exe Model`: 44 OK, 0 fail (`out/build/qwen4_rel_test_model.log`).
  - `llm_tests.exe Train`: 44 OK, 0 fail (`out/build/qwen4_rel_test_train.log`).
  - `llm_tests.exe Qwen4`: 8 OK, 0 fail (консольный прогон).
- **Smoke 2 шага** (release `train.exe`, временная Qwen4-конфигурация через
  override существующего `qwen35`: `norm=gemma_rmsnorm, tie_embeddings=false,
  linear_num_value_heads=4, linear_output_gate=sigmoid, n_routed_experts=4,
  top_k_experts=2, n_shared_experts=1, moe_ffn_hidden=24,
  shared_expert_hidden=24, moe_shared_sigmoid_gate=true,
  moe_norm_topk_prob=true, moe_aux_loss_global=true, moe_aux_loss_coef=0.001`):
  `exit=0`; `out/build/qwen4_smoke.log`, `out/build/qwen4_smoke.llmw.metrics.json`.
  - params: `total=310216`, `trainable=310216`, lookup 131072 (untied
    embed+lm_head = 2×1024×64), weights ~1.24 MB.
  - блоки: 4 слоя по 40920 параметров (GDN/MoE, 3 linear + 1 full attention),
    `gate_open_fraction=0.5` (top-2 из 4), `linear_output_gate_fraction≈0.49`,
    `norm=gemma_rmsnorm`; loss 6.9369 → 6.9184 за 2 шага; чекпоинт записан.
  - Финальный пресет `qwen4` не регистрировался (по ТЗ — этап 4).

## 7. Изменённые/добавленные файлы

- `src/nn/config.h`, `src/nn/config.cpp` — новые поля, `OutputGateAct`,
  `has_qwen4_features()`, validate/params/to_string/==/override.
- `src/nn/model.h`, `src/nn/model.cpp` — sigmoid-гейт GDN, shared sigmoid gate,
  `shared_expert_hidden`, `norm_topk_prob` без eps, глобальный aux-loss
  (`MoEAuxLayerStats`, `Block::forward`/`Model::forward`).
- `src/serialize/checkpoint.cpp` — `kVersion=24`, сериализация v24-полей,
  чтение с `version >= 24`.
- `CMakeLists.txt` — `tests/test_qwen4.cpp` в `llm_tests`.
- `tests/test_qwen4.cpp` — новый набор `Qwen4`.
- `tests/test_train.cpp` — `v24_fields=12` в фикстуре v1.
- `results/tessera_progress/qwen4_impl/qwen4_core_golden.py`,
  `golden_output.json`, `phase1_core.md`.
- Не тронуты: `results/reference_5seeds/`, `PLAN.md`, `README.md`,
  `summary.md`, `IDEAS.md`; коммиты не делались.

## 8. Отклонения и открытые вопросы (этапы 2–3: HC, PLE)

1. **HC (`hc_count/hc_lowrank`, grouped `RMSNorm`, 3D-residual trunk, финальный
   mixer)** не реализованы — этап 2. Сейчас Qwen4-конфиг использует обычный
   `Block` с pre-norm и существующий `final_norm`; в реальном Qwen4 финальной
   RMSNorm нет (её заменяет `hyper_connection_mixer`, design §2.1/§2.7).
   Поля `hc_*` и grouped `RMSNorm` нужно добавить в этапе 2; тогда же
   потребуется расширить `has_qwen4_features()` и `validate()` (в т.ч.
   запрет HC+Tessera/MLA, `hc_lowrank`).
2. **PLE/ngram (`ple_layer_ids`, `ngram_*`, `ple_*`, splitmix64-буферы,
   dilated conv, состояния кэша)** не реализованы — этап 3. `ple_dim` остаётся
   Gemma4-PLE и в Qwen4-режиме запрещён (`validate()`).
3. **QSA indexer** не реализован; для `seq <= indexer_budget` (наш мини-протокол)
   он тождествен dense causal attention (design §2.5), поля `indexer_*` в
   этапе 1 не добавлялись. **mRoPE** поля (`mrope_section`,
   `mrope_interleaved`) не добавлялись (text-only вырождается в partial RoPE);
   при импорте реального Qwen4 их надо будет парсить/сохранять.
4. **MTP**: для Qwen4-режима `validate()` требует `mtp_depth == 0`;
   существующий DeepSeek-V3-style MTP не расширялся.
5. **Partial RoPE**: наш внутренний `ops/rope.cpp` вращает adjacent-пары
   (`(2p,2p+1)`), в то время как HF Qwen4 применяет `rotate_half` (halves,
   `(i,i+32)` внутри первых `rotary_dim`). Для обучения с нуля это
   эквивалентно с точностью до перестановки каналов; golden использует
   внутреннюю раскладку. При HF/GGUF-импорте реального Qwen4 нужна
   перестановка `halves↔pairs` (уже есть в `qwen35_halves_to_pairs` для
   Qwen3.5 — переиспользовать/проверить для partial_rope_dim=64).
6. **Aux-loss исторический режим**: при `moe_aux_loss_global=false` оставлена
   прежняя per-layer формула (ради бит-совместимости существующих пресетов);
   она отличается от HF множителем `E` и per-layer нормировкой. Qwen4-режим
   использует `moe_aux_loss_global=true` и полностью соответствует HF.
   Если потребуется и для старых MoE-пресетов исправить множитель `E` — это
   отдельное изменение поведения, требующее согласования.
7. **Имена**: поле названо `moe_shared_sigmoid_gate` (по ТЗ), в дизайн-доке
   было `moe_shared_gate`; override-парсер принимает оба (`moe_shared_gate`
   как алиас), сериализация и `operator==` — одно поле.
8. **HfConfig/HF import/GGUF import/export/runner** для `qwen4_moe_text`/
   `qwen4exp` не трогались (это последующие этапы; дизайн §5).
