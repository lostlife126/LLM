# Qwen4: спецификация, сопоставление с кодом и дизайн порта (read-only)

Дата: 2026-12-25. Статус: **спецификация и дизайн, без правок кода**.
База сравнения: `main` = `51106bb` (читалось через `git show main:<path>`).
Рабочий каталог субагента: `results/tessera_progress/qwen4_spec/` (не отслеживается git).
Все внешние данные (HF, GitHub, llama.cpp) — **только информация** (TAINTED).

Обозначения достоверности:
- **[П]** — подтверждено официальным источником (HF `transformers` `modeling_qwen4_moe.py` /
  `configuration_qwen4_moe.py`, `config.json`, README QwenLM/Qwen4, llama.cpp);
- **[Н]** — наблюдение/следствие кода (вывод, не дословная цитата);
- **[?]** — предположение или пробел (нужно проверить).

---

## §1. Что такое Qwen4-35B-A3B и источники

### 1.1 Паспорт модели [П]

HF `Qwen/Qwen4-35B-A3B`, создана 2026-12-03T02:45:46Z, sha `c93e56b88723044caa5fb44d752795e41f7a0cc8`,
лицензия apache-2.0, `pipeline_tag: image-text-to-text`, `transformers_version: 5.26.0.dev0`.
По API HF: 56 823 261 843 параметров (BF16 56 823 261 808 + I64 35), 33 шарда safetensors,
~113.6 GB. В репозитории модели нет `modeling_qwen4*.py` — код в `transformers` main
(`src/transformers/models/qwen4_moe/`): `configuration_qwen4_moe.py`,
`modeling_qwen4_moe.py` (автогенерируется из `modular_qwen4_moe.py`).
Копии: `sources/` (см. `sources.md`), `qwen4_config.json`.

Внешний конфиг (`qwen4_moe`, `architectures: ["Qwen4MoeForConditionalGeneration"]`) —
мультимодальная обёртка (`image_token_id=248056`, `video_token_id=248057`,
`vision_start_token_id=248053`, `vision_end_token_id=248054`, `language_model_only=false`,
`tie_word_embeddings=false`), текстовая часть — `text_config` с
`model_type: qwen4_moe_text`. Для text-only порта берём только `text_config`.

### 1.2 Ключевые поля `text_config` из `qwen4_config.json` [П]

| Группа | Поля |
|---|---|
| Базовое | `hidden_size=2048`, `num_hidden_layers=40`, `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`, `max_position_embeddings=1048576`, `rms_norm_eps=1e-6`, `hidden_act=silu`, `attention_bias=false`, `attention_dropout=0.0`, `initializer_range=0.02`, `dtype=bfloat16`, `tie_word_embeddings=false`, `vocab_size=248320`, `bos_token_id=eos_token_id=248044`, `pad_token_id=null`, `use_cache=true` |
| Гибрид слоёв | `full_attention_interval=4`; `layer_types` = 40 значений: 3×`linear_attention`, 1×`full_attention` (30 linear + 10 full; позиции 3,7,11,...,39 — 0-based) |
| Gated DeltaNet | `linear_conv_kernel_dim=4`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `mamba_ssm_dtype=float32`, `output_gate_type="sigmoid"` |
| RoPE/mRoPE | `rope_parameters={rope_type:"default", rope_theta=1e7, partial_rotary_factor=0.25, mrope_section=[11,11,10], mrope_interleaved=true}` |
| MoE | `num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `router_aux_loss_coef=0.001`, `output_router_logits=false` |
| Hyper-connections | `hc_count=4`, `hc_lowrank=256` |
| n-gram/PLE | `ngram_size=3`, `ngram_vocab_size_base=10000000`, `split_ngram_parts=128`, `heads_per_ngram=8`, `make_ngram_vocab_size_divisible_by=512`, `ple_conv_kernel_size=4`, `ple_embed_dim=2048`, `ple_layer_ids=[2]` (1-based!) |
| QSA indexer | `indexer_budget=2048`, `indexer_compress_ratio=4`, `indexer_head_dim=128`, `indexer_kv_heads=1`, `indexer_n_heads=4` |
| MTP | `mtp_num_hidden_layers=1`, `mtp_use_dedicated_embeddings=false`, `mtp={hybrid:true, layer_types:["full_attention"], rope_theta:1e7, mtp_use_hidden_state_from_layer:null}` |
| Vision (не нужен text-only) | `depth=27`, `hidden_size=1152`, `num_heads=16`, `intermediate_size=4304`, `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`, `out_hidden_size=2048`, `num_position_embeddings=2304`, `model_type=qwen4_moe_vision` |

Отличия дефолтов класса `Qwen4MoeTextConfig` от фактического чекпоинта [Н]:
`num_experts=512`/`num_experts_per_tok=10` (в чекпоинте 256/8),
`ngram_vocab_size_base=20_000_000` (10M), `hc_lowrank=320` (256),
`make_ngram_vocab_size_divisible_by=128` (512), `split_ngram_parts=512` (128),
`indexer_head_dim=256` (128), `max_position_embeddings=32768` (1M).
В `__post_init__` `Qwen4MoeTextConfig`:
- `"full_attention"` в `layer_types` заменяется на `"indexed_attention"` (полное внимание
  с QSA-индексером; HF хранит в чекпоинте `full_attention`, конвертер/llama.cpp считают
  такие слои QSA-слоями) [П];
- `ple_layer_ids` сортируется (1-based); `ple_embed_dim` по умолчанию `hidden_size`;
- `number_of_conv_states = 3 if ple_layer_ids else 1` (отдельные conv-состояния GDN,
  PLE-conv и n-gram-контекста) [П];
- `num_mtp_layers` берётся из `mtp_num_hidden_layers`; `mtp_layer_types` из
  `mtp["layer_types"]` с заменой `full_attention → indexed_attention` [П].

`validate_architecture()` в конфиге [П] требует: типы слоёв только
`linear_attention`/`indexed_attention`; `output_gate_type ∈ {sigmoid, silu}`;
`hc_count > 1`; `num_experts > 0`; `0 < num_experts_per_tok <= num_experts`;
`moe_intermediate_size > 0` и `shared_expert_intermediate_size > 0`;
если задан любой indexer-параметр — заданы все, положительные, `indexer_kv_heads == 1`,
`indexer_budget % indexer_compress_ratio == 0`,
`rotary_dim = int(head_dim*partial_rotary_factor) <= indexer_head_dim`;
для PLE: `ngram_heads = (ngram_size-1)*heads_per_ngram > 0`,
`ple_embed_dim % ngram_heads == 0`, `ple_layer_ids` в `[1, num_hidden_layers]`,
**только linear_attention-слои**, `eos_token_id` задан.

### 1.3 Источники (подробно — `sources.md`)

1. `qwen4_config.json` — HF raw config.
2. HF `transformers` main: `sources/modeling_qwen4_moe.py`, `sources/configuration_qwen4_moe.py`,
   `sources/modular_qwen4_moe.py`.
3. QwenLM/Qwen4 `README.md` (Qwen4 = архитектура Qwen4-Max на базе Qwen3.8-Flash-Next;
   «Attention: GDN + QSA hybrid; Residual: Gated Residual (4 ветви); Embedding: N-gram
   Embedding; Optimization: Muon»).
4. llama.cpp master: `sources/src_models_qwen4exp.cpp` (`LLM_ARCH_QWEN4EXP`, строка
   `qwen4exp`), `llama-arch.cpp`, `llama-model.cpp`, `gguf-py/gguf/constants.py`,
   `conversion/qwen4exp.py` (класс `Qwen4ExpTextModel`, регистрируется на
   `Qwen4Exp*/Qwen4Moe*/Qwen4*ForConditionalGeneration/ForCausalLM`).
   **llama.cpp называет архитектуру `qwen4exp`**, HF `model_type` — `qwen4_moe`/`qwen4_moe_text`.

Ключевые цитаты-ориентиры (строки `sources/modeling_qwen4_moe.py`):
- `L1660-1682`: инициализация `hidden_states = inputs_embeds.repeat(1,1,hc_count)` и
  проход по слоям;
- `L1695`: `hidden_states = self.hyper_connection_mixer(hidden_states)` — финального
  `norm` в текстовой модели нет (llama.cpp: «there is no output_norm: the final
  hyper-connection mixer carries it»);
- `L2562-2564`: `logits = self.lm_head(hidden_states)` — отдельная lm_head (tie=false);
- `L1551-1554`: `ple_layer_index = config.ple_layer_ids.index(layer_idx + 1) ...`
  (1-based), `attn_hyper_connection`, `mlp_hyper_connection` на слой;
- `L1567-1592`: порядок слоя: PLE → HC mix → attn → HC inject → HC mix → MoE → HC inject;
- `L996`: `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` — HF игнорирует MTP при загрузке.

---

## §2. Формулы и схемы блоков

### 2.1 Общая схема текстовой модели [П]

```
ids (B,S)
  → embed_tokens: E[ids]                      # (B,S,d), weight (248320, 2048), init N(0, 0.02)
  → repeat: h = [x, x, ..., x]                # (B,S,hc*d), hc=4 → 8192
  for layer i = 0..39:
      if i+1 in ple_layer_ids (здесь i=1, «слой 2»):
          h = h + PLE_i(h, ids)               # (B,S,hc*d)
      # --- attention sublayer ---
      x, h_res, w_inj = attn_hyper_connection(h)   # x: (B,S,d), w_inj: (B,S,hc)
      y = linear_attn_i(x)   если layer_types[i]=="linear_attention"
          иначе self_attn_i(x)                    # indexed/full attention
      h = h_res + y[:,None,:] * w_inj[:,:,None]    # (B,S,hc*d), inject во все потоки
      # --- mlp (MoE) sublayer ---
      x, h_res, w_inj = mlp_hyper_connection(h)
      y = sparse_moe_i(x)
      h = h_res + y[:,None,:] * w_inj[:,:,None]
  x = hyper_connection_mixer(h)                 # (B,S,d): grouped norm + low-rank mix + mean
  logits = lm_head(x)                           # (B,S,vocab), weight (248320, 2048), bias=false
```
Внимание: **финальной RMSNorm нет** — её роль выполняет `hyper_connection_mixer`
(`hc_norm` + `input_mix_weight_down/up` + среднее по потокам). [П]

### 2.2 Нормировки [П]

1. `Qwen4MoeTextRMSNorm(hidden_size, group_size=None, eps=1e-6)`:
   ```
   x = x.float().unflatten(-1, (-1, group_size))      # group_size = hidden_size, если None
   var = mean(x^2, dim=-1, keepdim=True)
   x = x * rsqrt(var + eps)
   y = x.flatten(-2) * (1.0 + weight.float())         # weight инициализируется НУЛЯМИ!
   ```
   Т.е. это «центрированная» RMSNorm `(1+w)`, как Gemma (`NormKind::kGemmaRmsNorm` в нашем
   коде). При `group_size=d` норма считается **по каждому потоку отдельно** (HC-потоки,
   PLE-потоки), а гамма `(1+w)` — своя на каждый элемент `hc*d`.
   Применяется: `hc_norm` (group_size=d, вектор hc*d), `norm_key/norm_query/norm_conv` PLE
   (group_size=d, вектор hc*d), `q_norm`/`k_norm` полного внимания (вектор head_dim=256),
   `q_layernorm`/`k_layernorm` индексеров (вектор indexer_head_dim=128).
2. `Qwen4MoeTextRMSNormGated(hidden_size, eps, activation)`:
   ```
   y = x.float() * rsqrt(mean(x^2)+eps); y = weight * y; y = y * act(gate.float())
   ```
   `weight` инициализируется **единицами** (не 1+w). Используется только в GDN:
   `hidden_size = linear_value_head_dim = 128`, `activation = config.output_gate_type or hidden_act`.
   В чекпоинте `output_gate_type="sigmoid"` → гейт `sigmoid(z)` (а не `silu(z)`, как в
   Qwen3.5!). [П] Это важное отличие от нашего текущего GDN.

### 2.3 Gated DeltaNet (`linear_attention`, 30 слоёв) [П]

Конфиг: `d=2048`, `num_k_heads=16`, `num_v_heads=32`, `head_k_dim=head_v_dim=128`,
`conv_kernel=4`; `key_dim=16*128=2048`, `value_dim=32*128=4096`, `conv_dim=2*key_dim+value_dim=8192`.

Параметры слоя:
- `in_proj_qkv`: `d → conv_dim` (2048→8192), bias=false;
- `in_proj_z`: `d → value_dim` (2048→4096), bias=false (выходной гейт GDN);
- `in_proj_b`: `d → num_v_heads` (2048→32), bias=false (β);
- `in_proj_a`: `d → num_v_heads` (2048→32), bias=false (шаг затухания);
- `conv1d`: depthwise Conv1d, `groups=conv_dim`, kernel=4, bias=false, padding=3 (causal);
- `dt_bias`: вектор (32), init ones; `A_log`: вектор (32), init `log(uniform(0.01, 16))`;
- `norm`: `RMSNormGated(head_v_dim=128, eps=1e-6, activation=output_gate_type="sigmoid")`;
- `out_proj`: `value_dim → d` (4096→2048), bias=false.

Forward (батч, seq; для генерации есть conv/recurrent state):
```
raw = in_proj_qkv(x)                          # (B,S,8192)
raw = causal_conv1d_silu(raw, conv1d, state)  # depthwise causal conv, kernel 4, SiLU
q, k, v = split(raw, [2048, 2048, 4096], -1)
q = q.reshape(B,S,n_k,128); k = k.reshape(B,S,n_k,128); v = v.reshape(B,S,n_v,128)
z = in_proj_z(x).reshape(B,S,n_v,128)
b = in_proj_b(x); a = in_proj_a(x)
β = sigmoid(b)                                            # (B,S,n_v)
g = -exp(A_log.float()) * softplus(a.float() + dt_bias)   # (B,S,n_v), g <= 0
# grouped value attention: k-голова h обслуживает 2 последовательные v-головы
# (repeat_interleave: v-голова j использует k-голову floor(j / (n_v/n_k)) = floor(j/2))
q = l2norm(q, eps=1e-6); k = l2norm(k, eps=1e-6); q = q / sqrt(128)
# q,k repeat_interleave до n_v голов; всё внутри — fp32
# рекуррентно по t (эквивалент chunked-формы):
S_t = S_{t-1} * exp(g_t)                                   # S: (B,n_v,128,128)
kv_mem = S_t · k_t                                         # sum over k-dim
δ = (v_t - kv_mem) * β_t
S_t = S_t + k_t ⊗ δ
o_t = S_t · q_t                                            # (B,n_v,128)
o = reshape(B,S,n_v,128) ; o = out_proj( reshape( norm(o_flat, z_flat), (B,S,4096) ) )
```
где `norm(o,z) = RMSNorm(o; weight=1) * sigmoid(z)` (гейт — sigmoid, см. 2.2).
`l2norm(x) = x * rsqrt(sum(x^2)+eps)`.
Chunked-вариант (`torch_chunk_gated_delta_rule`, chunk_size=64) математически эквивалентен
рекуррентному (UT-преобразование), для обучения использовался chunked-вариант.
[?] При генерации с кэшем `seq_len==1` используется рекуррентный шаг.

Отличия от нашей реализации GDN (Qwen3.5) — см. §3, таблица: активация гейта
`sigmoid` вместо `silu`; группировка value-голов 2:1 (`repeat_interleave`, у нас уже есть
`expand_heads`); веса `norm` — обычные ones (не (1+w)); инициализация `A_log` — лог
равномерного [0.01,16], `dt_bias` — ones; масштаб `1/sqrt(head_k_dim)` после l2norm.

### 2.4 Full / indexed attention (10 слоёв) [П]

Параметры (`Qwen4MoeTextAttention`, `head_dim=256`, `n_heads=16`, `n_kv_heads=2`, `gqa=8`):
- `q_proj`: `d → n_heads*head_dim*2` (2048→8192), bias=false;
- `k_proj`, `v_proj`: `d → n_kv_heads*head_dim` (2048→512), bias=false;
- `o_proj`: `n_heads*head_dim → d` (4096→2048), bias=false;
- `q_norm`, `k_norm`: `RMSNorm(head_dim=256)` с `(1+w)`;
- `indexer`: `QSAIndexer` (см. 2.5): `index_qk_proj (d → (4+1)*128 = 640)`, `q_layernorm`, `k_layernorm`.

Forward:
```
qg = q_proj(x).view(B,S,n_heads,2*head_dim);  q, gate = chunk(qg, 2, dim=-1)
gate = gate.reshape(B,S,n_heads*head_dim)           # [q(hd), gate(hd)] на голову
q = q_norm(q);  k = k_norm(k_proj(x).view(B,S,n_kv,head_dim));  v = v_proj(x)
cos,sin = rotary_emb(x, position_ids)               # см. mRoPE ниже, форма (B,S,64)
q,k = apply_rotary_pos_emb(q, k, cos, sin)          # частичный RoPE: первые 64 канала
# QSA: topk_indices = indexer(x, cos/sin, attention_mask, cache)
# attention_mask = build_attention_mask_from_topk(config, topk_indices, q, kv_len)
attn = softmax( (q @ k^T) * scaling + mask ) @ v     # scaling = 1/sqrt(256)
attn = attn.reshape(B,S,4096) * sigmoid(gate)        # выходной гейт (сигмоида)
out = o_proj(attn)
```
Детали:
- **Частичный RoPE**: `rotary_dim = int(head_dim * partial_rotary_factor) = int(256*0.25) = 64`;
  `inv_freq = 1 / (base^(arange(0, 64, 2)/64))`, `base = 1e7`.
  `apply_rotary_pos_emb`: `q_rope = q[..., :64]`; `rotate_half(x) = cat(-x[32:], x[:32])`
  (NeoX halves, пары (i, i+32) внутри первых 64 каналов); `q_rope*cos + rotate_half(q_rope)*sin`;
  остальные 192 канала (`q_nope`) не трогаются. Наш импорт Qwen3.5 уже делает такое
  преобразование halves→pairs (`qwen35_halves_to_pairs`).
- **mRoPE**: `position_ids` формы (3, B, S) — сетки (T, H, W). `Qwen4MoeTextRotaryEmbedding.forward`:
  `freqs = position_ids * inv_freq` → (3, B, S, 32); `recomposition_frequencies`:
  `freqs_thw = freq[0]`; для `dim ∈ {1,2}` (H,W), `offset=1,2`: `length = mrope_section[dim]*3`;
  `idx = slice(offset, length, 3)`; `freqs_thw[..., idx] = freq[dim, ..., idx]`;
  затем `cat(freqs_thw, freqs_thw)` → (B,S,64). `mrope_section=[11,11,10]` (сумма 32 = 64/2).
  **Для text-only все три сетки равны (T=H=W=позиция)** → перестановка ничего не меняет,
  `mRoPE` сводится к обычному частичному RoPE (частоты первого 32-наборного блока
  дублируются: `cat(f, f)` соответствует `rotate_half` по половинам 64). [П/Н]
- **QK-norm**: `q_norm`, `k_norm` — RMSNorm(1+w) по `head_dim=256`.
- **Scaling**: `1/sqrt(head_dim) = 1/16` (не `1/sqrt(d_model/n_heads)`).
- **Выходной гейт**: `attn_output * sigmoid(gate)` перед `o_proj` (у нас `attn_output_gate=true`,
  `sigmoid`). [П]

### 2.5 QSA indexer (Qwen Sparse Attention) [П]

Конфиг: `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`,
`indexer_budget=2048` (токенов), `indexer_compress_ratio=4` (→ 512 групп), `include_tail=True`.

Параметры: `index_qk_proj: d → (4+1)*128 = 640` (bias=false); `q_layernorm`, `k_layernorm`:
RMSNorm(128) с (1+w).

Алгоритм (`Qwen4MoeTextQSAIndexer` + `Qwen4MoeTextIndexerSelector` + `select_compression_indices`
+ `prepare_compression_groups`):
1. `qk = index_qk_proj(hidden)`; `q` (4 головы ×128), `k` (1 голова ×128);
   `q = q_layernorm(q)`; `q = RoPE(q, cos, sin)` (те же `cos,sin` частичного RoPE: вращаются
   первые 64 из 128 каналов — условие `rotary_dim <= indexer_head_dim` соблюдено); `k` без RoPE
   на этом шаге.
2. Группировка ключей по `compress_ratio=4` **видимых** токенов (маска внимания —
   кумулятивные счётчики валидных токенов; паддинги и упакованные последовательности
   учитываются): состояние на токен = `concat(k[128], cos[64], sin[64])`; окно делится на
   группы по 4; хвост (неполная группа) сохраняется в кэше и переносится на следующий вызов.
3. Сжатие: `k_pool = k_layernorm( mean(keys группы 4 токенов) )`, затем RoPE-применение
   позицией **первого** токена группы (`cos_groups[:,:,0]`, `sin_groups[:,:,0]`).
4. Скоринг: `scores = Σ_{h=0..3} relu(q_h · k_pool) / sqrt(128)` (fp32), форма (B, S_q, S_groups).
5. Выбор: только **полные** причинно доступные группы (`candidates` из `first_group` по
   `complete_groups-1`); берётся top `group_budget = budget // ratio = 512` групп
   (недоступные = -inf, индексы -1); разворачиваются в ранги токенов (×4); добиваются до
   `budget` токенов `-1`; добавляется неполная хвостовая группа (до 3 токенов, вне бюджета);
   ранги переводятся в физические KV-индексы через cumulative attention mask
   (`searchsorted`); для паддингов/недоступных — `-1`.
6. `build_attention_mask_from_topk` строит маску: полное внимание (GQA, causal) только по
   выбранным KV-индексам (+ хвост) для каждого запроса.

**Следствие [Н]:** при `seq_len <= indexer_budget = 2048` (и одной последовательности без
паддингов) все полные группы + хвост попадают в выбор (512 групп × 4 ≥ 2048 токенов),
поэтому QSA **математически эквивалентен плотному causal full attention**. Для нашего
TinyShakespeare (`seq=64`) индексер можно не включать во «чистый» мини-пресет; он становится
нужен только для длинных последовательностей или как отдельный экспериментальный флаг.

### 2.6 MoE (`Qwen4MoeTextSparseMoeBlock`) [П]

Состав слоя:
- `gate = Qwen4MoeTextTopKRouter`: `weight` (256 × 2048), init N(0, 0.02);
  `norm_topk_prob = True` (дефолт класса `Qwen4MoeTextConfig`, в config.json поле отсутствует);
- `experts`: fused-параметры `gate_up_proj` (256, 2*512, 2048) и `down_proj` (256, 2048, 512),
  SwiGLU (`silu(gate) * up`);
- `shared_expert`: MLP ширины `shared_expert_intermediate_size=512` (3 матрицы: gate/up/down);
- `shared_expert_gate`: `Linear(d → 1, bias=false)` (вес 2048×1).

Forward:
```
logits = x @ W_router^T                        # (N, 256), N = B*S
probs  = softmax(logits.float(), dim=-1)       # fp32
(top_val, top_idx) = topk(probs, 8, dim=-1)
if norm_topk_prob: top_val /= top_val.sum(-1, keepdim=True)   # сумма 8 весов = 1
routed = Σ_{e ∈ top-8} top_val[e] * down_e( silu(gate_e(x)) * up_e(x) )
shared = sigmoid( shared_expert_gate(x) ) * shared_expert(x)   # скалярный гейт на токен
out = routed + shared                          # БЕЗ routed_scale (=1.0), без expert bias
```
`router_aux_loss_coef = 0.001`: `load_balancing_loss_func` (Switch-Transformer, ур. 4–6):
```
f_e = (число попаданий e в top-k за все слои/токены) / total_rows
P_e = Σ_rows probs[..., e] / total_rows
aux = num_experts * Σ_e f_e * P_e          # усреднение по всем слоям сразу (сумма затем норм.)
loss += router_aux_loss_coef * aux
```
Усреднение по слоям: счётчики суммируются по всем слоям, делятся на суммарное число строк
всех слоёв (т.е. не среднее средних). Паддинги исключаются `attention_mask`.
`output_router_logits=false` — логиты роутера не возвращаются. Балансировочного bias нет.

Отличия от нашего `MoEFeedForward` (DeepSeekMoE):
1. Нужен **sigmoid-гейт shared-эксперта** (`sigmoid(W_g x) * shared(x)`) — у нас shared
   прибавляется с весом 1. [П]
2. `norm_topk_prob=True`: у нас для softmax-скоринга (V2-стиль) — [?] проверить, нормируются
   ли top-k веса; для Qwen4 нужна нормировка top-k (сумма=1). Скорее всего, потребуется
   поле `moe_norm_topk_prob`.
3. Ширина shared-эксперта равна `moe_ffn_hidden` при `n_shared_experts=1` (512=512) — наше
   ограничение `moe_ffn_hidden * n_shared_experts` совместимо.
4. В HF веса экспертов хранятся fused (`gate_up_proj` [E,2I,H], `down_proj` [E,H,I]), у нас
   `std::vector<Mlp> experts_` с отдельными `gate/up/down` Linear (in,out) — нужна
   распаковка/транспонирование при импорте.
5. `validate()` в нашем коде сейчас **запрещает** MoE вместе с `has_qwen35_features()`.

### 2.7 Gated Residual / Hyper-connections (`hc_count=4`, `hc_lowrank=256`) [П]

«Gated Residual» из блога Qwen; в HF/llama.cpp — hyper-connections (HC). Идея: residual
stream расширяется в `hc_count` параллельных потоков (trunk ширины `hc*d = 8192`);
каждый подслой (attention / MoE) читает из потоков **взвешенное среднее** (динамический гейт
чтения), а свой выход **инжектирует во все потоки** с динамическими весами.

`Qwen4MoeTextGatedResidual(config, use_combine=True)` — параметры:
- `hc_norm`: `RMSNorm(hc*d, group_size=d, eps=1e-6)` с `(1+w)` (вектор hc*d; норма каждого
  из hc потоков отдельно);
- `input_mix_weight_down`: Linear(`hc*d → hc_lowrank`) (8192→256), bias=false;
- `input_mix_weight_up`: Linear(`hc_lowrank → hc*d`) (256→8192), bias=false;
- `block_inject_weight`: Linear(`hc*d → hc`) (8192→4), bias=false (только при `use_combine=True`).

Forward (`hyper_input` (B,S,hc*d)):
```
hn = hc_norm(hyper_input)                                # (B,S,hc*d), grouped RMS (1+w)
mix = sigmoid( input_mix_weight_up( silu( input_mix_weight_down(hn) / hc ) ) )  # (B,S,hc*d)
mix = mix.unflatten(-1, (hc, d))
mixed_input = mean_{stream s}( mix[s] * hn[s] )          # (B,S,d) — вход подслоя
if use_combine:
    inj = 2 * sigmoid( block_inject_weight(hn) / hc )    # (B,S,hc) ∈ (0,2)
    return mixed_input, hyper_input, inj
else:
    return mixed_input                                   # final hyper_connection_mixer
```
Inject в декодере:
```
injection = y.unsqueeze(-2) * inj.unsqueeze(-1)          # (B,S,hc,d)
h_new = hyper_input + injection.flatten(-2)              # (B,S,hc*d)
```
Инициализация потока: `h = embed.repeat(1,1,hc)` (все потоки одинаковы).
Финальный `hyper_connection_mixer` (в `Qwen4MoeTextModel`) — тот же `GatedResidual` с
`use_combine=False` (только `hc_norm` + `down` + `up` + `silu`/`sigmoid` + среднее по потокам),
он же выполняет роль финальной нормировки перед `lm_head`. [П]

Параметров на слой (2 HC-модуля) при d=2048, hc=4, hc_lowrank=256:
`2 * (8192 + 8192*256 + 256*8192 + 8192*4) = 2 * (8192 + 2 097 152 + 2 097 152 + 32 768) = 8 470 528`;
финальный mixer: `8192 + 2*2 097 152 = 4 202 496`. Итого HC ≈ 343M параметров на 40 слоёв. [Н]
Отличия от «обычной» hyper-connection DeepSeek: только `input_mix` (чтение), `inject`
(запись) — без Sinkhorn/матрицы связей между потоками; в llama.cpp ключи
`hyper_connection.count`, `hyper_connection.low_rank` (без `sinkhorn_iterations` и т.п.).

### 2.8 PLE и n-gram embedding (`ngram_size=3`, `heads_per_ngram=8`) [П]

PLE (Per-Layer Embedding) здесь — **hashed n-gram embedding** (не таблица по токену, как
Gemma 4 PLE). Слой PLE ставится на слой с 1-based id из `ple_layer_ids` (у Qwen4 `[2]` →
0-based индекс 1; допустим только на `linear_attention`-слоях). Вход PLE: `hidden_states`
формы (B,S,hc*d) и `input_ids` (B,S); выход (B,S,hc*d) прибавляется к residual-потокам
до attention-HC.

**Словарь/hash (`Qwen4MoeTextNGramEmbedding`)**:
- `ngram_heads = (ngram_size-1) * heads_per_ngram = 2*8 = 16` (8 голов на биграмму, 8 на триграмму);
- `head_dim_per_ngram = ple_embed_dim // ngram_heads = 2048 // 16 = 128`;
- для головы `h`: `size_h = _find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)`
  — `(global_head_idx+1)`-е простое число строго больше `10 000 000 - 1`
  (`_is_prime` — пробный перебор до `isqrt`; `global_head_idx = ple_layer_index*ngram_heads + h`);
- `offsets_h` — накопительная сумма размеров предыдущих голов; `total_vocab_size = Σ size_h`;
- `padded_vocab_size = ceil(total_vocab_size / make_ngram_vocab_size_divisible_by) * divisor`
  (512); таблица `ngram_embedding = Embedding(padded_vocab_size, 128)`;
- `layer_multipliers`: детерминированные нечётные 64-битные числа из splitmix64:
  ```
  max_long = 2^63-1; multiplier_max = max_long // max(unigram_vocab_size,1)   # vocab=248320
  half_bound = max(1, multiplier_max // 2)
  base_seed = seed + 10007 * ple_layer_index          # seed default 1234 (в config.json нет)
  для index in 0..ngram_size-1:
      value = (base_seed + 0x9E3779B97F4A7C15 * (index+1)) & (2^64-1)
      multipliers[index] = 2 * (splitmix64(value) % half_bound) + 1
  splitmix64(x): x += GAMMA; x = ((x^(x>>30))*M1); x = ((x^(x>>27))*M2); return x^(x>>31)  # всё mod 2^64
  ```
  (константы `_SPLITMIX_GAMMA`, `_SPLITMIX_M1=0xBF58476D1CE4E5B9`, `_SPLITMIX_M2=0x94D049BB133111EB`
  — начальная константа GAMMA в файле обрезана, стандартная splitmix64 = 0x9E3779B97F4A7C15; [?]
  сверить точное значение `_SPLITMIX_GAMMA` в `sources/modeling_qwen4_moe.py`).
- `ngram_heads_vocab_sizes`, `ngram_heads_offsets`, `layer_multipliers` — persistent-буферы,
  сохраняются в чекпоинте (в HF `init.copy_` при `_init_weights`).

**Формирование id (`forward`)**:
```
# контекст: последние context_len = ngram_size-1 = 2 токена (в кэше — отдельный conv_state
# state_idx=2; в начале — eos_token_id); token_history = [prev_context(2), input_ids]
for shift in 0..ngram_size-1:
    shifted[shift] = shift_right_ignore_eos(token_history, shift)
      # сегмент начинается после EOS (и после границы packed-последовательности seq_idx);
      # если в сегменте меньше shift токенов — подставляется eos_token_id
blocks = []
for ngram in 2..ngram_size:                # 2: биграммы (головы 0..7), 3: триграммы (8..15)
    mixed = shifted[0] * mult[0]
    for p in 1..ngram-1: mixed ^= shifted[p] * mult[p]        # int64 (переполнение = mod 2^64)
    ids = (mixed mod head_vocab_sizes[start:end]) + head_offsets[start:end]   # (B,S,8)
    blocks.append(ids)
ngram_ids = cat(blocks, -1)[:, -S:]       # (B,S,16) — последние S позиций
emb = ngram_embedding(ngram_ids).flatten(-2)              # (B,S,16*128=2048)
```

**Слой PLE (`Qwen4MoeTextPLELayer`)**:
- параметры: `ple_embedding` (таблица + буферы), `key_proj: ple_embed_dim → hc*d` (2048→8192),
  `value_proj: ple_embed_dim → d` (2048→2048), `norm_key`, `norm_query`, `norm_conv` —
  grouped RMSNorm(hc*d, group_size=d, 1+w), `conv1d`: depthwise Conv1d(hc*d, kernel=4,
  dilation=ngram_size=3, bias=false), длина состояния
  `short_conv_state_len = (kernel-1)*dilation = 9`.
- forward:
  ```
  e = ple_embedding(ids)                                   # (B,S,2048)
  kn = norm_key(key_proj(e)).unflatten(-1,(hc,d))          # (B,S,hc,d)
  v  = value_proj(e)                                       # (B,S,d)
  qn = norm_query(hidden_states).unflatten(-1,(hc,d))      # hidden_states: (B,S,hc*d)
  gate = (kn*qn).sum(-1,keepdim=True) / sqrt(d)             # (B,S,hc,1)
  gate = sqrt(max(|gate|,1e-6)) * sign(gate)
  gv = sigmoid(gate) * v.unsqueeze(-2)                     # (B,S,hc,d)
  gvn = norm_conv(gv.flatten(-2))                          # (B,S,hc*d)
  out = gv.flatten(-2) + short_conv_silu_dilated(gvn)      # depthwise conv kernel 4, dilation 3, SiLU
  # conv_mask: паддинги обнуляются до/после (apply_mask_to_padding_states)
  return out                                               # (B,S,hc*d)
  ```
- В декодере: `hidden_states = hidden_states + ple(hidden_states, ple_input_ids, ...)`.
- Для `ple_input_ids` при `inputs_embeds` без `input_ids` HF делает `reverse_embedding`
  (поиск точного совпадения строки эмбеддинга) — для нашего порта не нужно (ids всегда есть). [Н]

Размер таблицы: для фактического конфига 16 голов × ~10M × 128 ≈ **20.5B параметров (~41 GB
bf16)**; HF-комментарий «~45B == 90 GiB» соответствует дефолтному `ngram_vocab_size_base=20M`
(≈41B). Т.е. в реальном Qwen4-35B-A3B основная масса параметров — n-gram-таблица
(по API HF total 56.8B; 35B «активных/обычных» + ~20B n-gram). Это объясняет `_no_placement_params`
и `split_ngram_parts=128` (таблица шардится на 128 частей в чекпоинте; `split_ngram_parts`
на архитектуру/инференс не влияет — только раскладка при сохранении/загрузке). [П/Н]

### 2.9 MTP (multi-token prediction) [П + ?]

Из `config.json` и `Qwen4MoeTextConfig`: `mtp_num_hidden_layers=1`,
`mtp_use_dedicated_embeddings=false`, `mtp={hybrid:true, layer_types:["full_attention"],
rope_theta:1e7, mtp_use_hidden_state_from_layer:null}`; в `__post_init__`
`num_mtp_layers=1`, `mtp_layer_types=["indexed_attention"]` (full_attention → indexed).
HF `Qwen4MoePreTrainedModel._keys_to_ignore_on_load_unexpected = [r"^mtp\."]`,
`Qwen4MoeForCausalLM`: `[r"^mtp.*", r"^model.visual.*"]` — **HF при инференсе MTP-веса
игнорирует**; в `modeling_qwen4_moe.py` класса MTP нет → MTP используется только при
обучении (aux-голова), в `Qwen4MoeForCausalLM.forward` его нет. [П]
llama.cpp (независимо) поддерживает MTP как nextn-блок: ключи/тензоры
`blk.N.nextn.*` / `nextn.*`: `nextn.eh_proj` [2*n_embd, n_embd], `nextn.enorm` [n_embd],
`nextn.hnorm` [hc_dim], `nextn.hc_head_norm` [n_embd,hc], `nextn.hc_head_down` [hc_dim,hc_lr],
`nextn.hc_head_up` [hc_lr,hc_dim]; комментарий llama.cpp: «the MTP block: one full-attention
QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream», «one RMS over the whole
hc*n_embd trunk residual, not per hc stream (as in the reference MTP)», «the MTP head reads
the hc-wide residual, before the final mixer». `conversion/qwen4exp.py`: `supports_mtp_export=True`,
`_MTP_EXTRA = {"fc_embedding": "nextn_fc_embedding", "fc_hidden": "nextn_fc_hidden",
"hyper_connection_mixer": "nextn_hc_head"}`; MTP-блок — тоже QSA-слой, ему пишется
`compress_ratio` в `attention.compress_ratios` (последним).
[?] Точные формулы потерь/масштабов MTP в HF не опубликованы в modeling-файле (пробел);
для инференса и нашего референсного протокола MTP не нужен. Влияние на «чистый пресет qwen4»:
MTP выключен (`mtp_depth=0`); при желании — отдельная экспериментальная ветка/суффикс.

### 2.10 Vision tower (не нужен для text-only) [П]

`Qwen4MoeVisionConfig`: `depth=27`, `hidden_size=1152`, `num_heads=16`,
`intermediate_size=4304`, `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`,
`out_hidden_size=2048`, `num_position_embeddings=2304`, `hidden_act=gelu_pytorch_tanh`,
`in_channels=3`, `deepstack_visual_indexes=[]`, `model_type=qwen4_moe_vision`;
`Qwen4MoeVisionRotaryEmbedding` (axial 2D RoPE), `Qwen4MoeVisionPatchEmbed`,
`Qwen4MoeVisionPatchMerger`, `Qwen4MoeVisionAttention/Block/Model`; обёртка
`Qwen4MoeForConditionalGeneration` + `Qwen4MoeModel` (vision + `get_rope_index` 3D
позиции T/H/W + placeholder-токены). Для text-only порта vision не реализуем; из
text_config от мультимодальности зависят только mRoPE-позиции (для текста вырождаются в
обычные) и специальные токены в словаре (248053..248057). [П/Н]

### 2.11 Токенизатор / словарь [П]

`vocab_size=248320`, `tie_word_embeddings=false` → отдельные `embed_tokens` (248320×2048)
и `lm_head` (2048×248320): 2×248320×2048 ≈ 1.017B параметров. BOS=EOS=248044 (один
спец-токен, в tokenizer_config `eos_token="[special-token]"`). Токенизатор tiktoken
(`encoding_qwen4.py`, `tiktoken.model`), в llama.cpp pretokenizer-правило `"qwen4"`
(«hashes like Qwen3.5 but is tiktoken-encoded (ignore_merges)», `_get_qwen4_vocab_base_pre`).
Для нашего мини-пресета словарь берётся из протокола TinyShakespeare (vocab=1024) —
реальный токенизатор не нужен; для импорта реального чекпоинта — отдельная задача
(см. §5). [П]

### 2.12 Имена тензоров HF и GGUF [П/Н]

**HF (`Qwen4MoeForCausalLM` / `Qwen4MoeTextModel`)** — имена выведены из классов HF
(сверять с `model.safetensors.index.json` при реальном импорте — [?]):
- `model.embed_tokens.weight` (248320×2048); `lm_head.weight` (248320×2048) — при
  `tie_word_embeddings=false` оба лежат в чекпоинте;
- на слой `model.layers.{i}.`:
  - общие: `attn_hyper_connection.{hc_norm.weight, input_mix_weight_down.weight,
    input_mix_weight_up.weight, block_inject_weight.weight}`,
    `mlp_hyper_connection.{... те же 4 ...}`;
  - linear_attention: `linear_attn.{in_proj_qkv.weight, in_proj_z.weight, in_proj_b.weight,
    in_proj_a.weight, conv1d.weight [8192,1,4], dt_bias, A_log, norm.weight [128], out_proj.weight}`;
  - full/indexed: `self_attn.{q_proj.weight [8192,2048], k_proj.weight, v_proj.weight,
    o_proj.weight, q_norm.weight [256], k_norm.weight [256],
    indexer.index_qk_proj.weight [640,2048], indexer.q_layernorm.weight [128],
    indexer.k_layernorm.weight [128]}`;
  - MoE: `mlp.gate.weight [256,2048]`, `mlp.experts.gate_up_proj [256,1024,2048]`,
    `mlp.experts.down_proj [256,2048,512]`, `mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight`,
    `mlp.shared_expert_gate.weight [1,2048]`;
  - PLE (слой i=1): `ple.ple_embedding.ngram_embedding.weight` (шардируется:
    `.ngram_embedding.shard_*` + возможно `weight_scale` для FP8; `split_ngram_parts=128`),
    буферы `ple.ple_embedding.{layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets}`,
    `ple.key_proj.weight [8192,2048]`, `ple.value_proj.weight [2048,2048]`,
    `ple.norm_key.weight [8192]`, `ple.norm_query.weight [8192]`, `ple.norm_conv.weight [8192]`,
    `ple.conv1d.weight [8192,1,4]`;
- вне `model`: `model.hyper_connection_mixer.{hc_norm.weight, input_mix_weight_down.weight,
  input_mix_weight_up.weight}`; `mtp.*` (игнорируются HF; llama.cpp конвертирует в `nextn.*`).

**GGUF (llama.cpp, arch `qwen4exp`)** — имена из `llama-arch.cpp` / `src_models_qwen4exp.cpp`:
- метаданные: стандартные `qwen4exp.{context_length, block_count, embedding_length,
  feed_forward_length, attention.head_count, attention.head_count_kv,
  attention.key_length, attention.value_length, attention.layer_norm_rms_epsilon,
  rope.freq_base, rope.dimension_sections, expert_count, expert_used_count,
  expert_feed_forward_length, expert_shared_feed_forward_length, ...}` +
  - `qwen4exp.hyper_connection.count` (=hc_count=4),
    `qwen4exp.hyper_connection.low_rank` (=hc_lowrank=256);
  - `qwen4exp.attention.indexer.head_count` (4), `...key_length` (128), `...top_k` (2048),
    `qwen4exp.attention.compress_ratios` (по слоям, включая MTP-слой);
  - `qwen4exp.ple.layers` ([1] — 0-based, конвертер вычитает 1 из ple_layer_ids),
    `qwen4exp.ple.ngram_size` (3), `...heads_per_ngram` (8), `...conv_kernel` (4),
    `...eos_token_id`, `...image_token_id` (опционально), `...layer_multipliers`,
    `...head_offsets`, `...head_vocab_sizes`, `qwen4exp.embedding_length_per_layer_input` (=128,
    `head_dim_per_ngram`);
  - `ssm.conv_kernel`, `ssm.inner_size`, `ssm.state_size`, `ssm.time_step_rank`, `ssm.group_count`.
- тензоры:
  - `token_embd.weight` [2048,248320], `output.weight` [2048,248320],
    `per_layer_token_embd.weight` [ple_head_dim=128, ple_rows≈padded_vocab] (flat gather-цель,
    строки — по головам/офсетам), `per_layer_token_embd.scale` (опц. FP8);
  - `hc_head_norm.weight` [n_embd, hc], `hc_head_down.weight` [hc_dim, hc_lr],
    `hc_head_up.weight` [hc_lr, hc_dim] (финальный mixer);
  - `blk.{il}.hc_attn_norm.weight` [n_embd, hc], `hc_attn_up.weight` [hc_lr, hc_dim],
    `hc_attn_down.weight` [hc_dim, hc_lr], `hc_attn_inject.weight` [hc_dim, hc],
    (или merged `hc_attn_down_inject.weight`); аналогично `hc_ffn_*`;
  - full: `blk.{il}.attn_qkv.weight` (+ `attn_gate.weight` или merged `attn_qkv_gate.weight`),
    `attn_q_norm.weight`, `attn_k_norm.weight`, `attn_output.weight`,
    `indexer_q_proj.weight`, `indexer_k_proj.weight`, `indexer_q_norm.weight`, `indexer_k_norm.weight`;
  - linear: `blk.{il}.ssm_conv1d.weight`, `ssm_dt.bias`, `ssm_a` (= -exp(A_log)),
    `ssm_norm.weight`, `ssm_out.weight`, `ssm_beta`|`ssm_alpha` (или merged `ssm_beta_alpha_cat`);
    merged `attn_qkv_gate` для `in_proj_qkv`+`in_proj_z`;
  - MoE: `blk.{il}.ffn_gate_inp.weight`, `ffn_gate_exps.weight`, `ffn_up_exps.weight`,
    `ffn_down_exps.weight` (или gate_up merged), `ffn_gate_inp_shexp.weight`,
    `ffn_gate_shexp.weight`, `ffn_up_shexp.weight`, `ffn_down_shexp.weight`;
  - PLE (на слое с PLE): `blk.{il}.ple_key.weight`, `ple_value.weight`, `ple_norm_key.weight`,
    `ple_norm_query.weight`, `ple_norm_conv.weight`, `ple_conv1d.weight`;
  - MTP: `blk.{il}.nextn.{eh_proj.weight, enorm.weight, hnorm.weight,
    hc_head_norm.weight, hc_head_down.weight, hc_head_up.weight}`.
  (llama.cpp хранит гаммы grouped-norm как [n_embd, hc] с `TENSOR_ALLOW_RESHAPE` — для
  корректной раскладки при экспорте/импорте учитывать порядок reshape; merged-тензоры
  `[a | b]` конвертер пишет, чтобы уменьшить число matmul.)

---

## §3. Наш порт: что уже есть, чего не хватает, инварианты

### 3.1 Что есть в `main` (`51106bb`)

**`src/nn/config.h/.cpp` (`ModelConfig`)** — уже есть:
- Qwen3.5-семейство: `full_attention_interval`, `layer_linear_attention`,
  `linear_conv_kernel`, `linear_key_head_dim`, `linear_value_head_dim`,
  `linear_num_key_heads`, `linear_num_value_heads`, `partial_rope_dim`, `attn_output_gate`,
  `layer_partial_rope_dim`, `layer_rope_theta`, `layer_kv_sources`, `shared_kv_rank`,
  `has_qwen35_features()`, `layer_is_linear_attention()`, `linear_conv_dim()`;
- RoPE: `rope_theta`, `rope_scaling` (kLinear/kYarn/kLlama3), `partial_rope_dim`,
  `rope_freqs`, `layer_head_dim`, `layer_ffn_hidden`, `layer_sliding`, `sliding_window*`,
  `rope_local_theta`, `attn_scale_scalar`, softcap-поля;
- внимание: `qk_norm`, `attention_bias`, `mlp_bias`, `head_dim_override`, `v_norm`,
  `sandwich_norm`, `layer_output_scale`, `scale_embeddings`, `attn_output_gate`;
- эмбеддинги: `tie_embeddings`, `embedding_rank`, Gemma4-style `ple_dim` (таблица
  vocab×n_layers*ple_dim + проекция + норма — **это не Qwen4 PLE!**);
- MoE (DeepSeekMoE): `n_routed_experts`, `top_k_experts`, `n_shared_experts`,
  `moe_ffn_hidden`, `moe_sigmoid_score`, `moe_aux_loss_coef`, `moe_routed_scale`,
  `moe_balance_bias_gamma`, `uses_moe()`;
- MTP (DeepSeek-V3-style): `mtp_depth` (только 1), `mtp_loss_weight`, `uses_mtp()`;
- Tessera-механизмы (cross_memory, event_memory, segment, phasor, hyper, branch, register);
- `NormKind {kRmsNorm, kLayerNorm, kGemmaRmsNorm}` — `kGemmaRmsNorm` = `(1+w)` c init 0
  (то, что нужно нормам Qwen4), но норма **скалярная по d_model**, без `group_size`;
- `parameter_count()`, `validate()`, `to_string()`, `operator==/!=`, override-парсер
  (`mtp_depth`, `mtp_loss_weight`, …), `by_name()`, пресеты (`qwen3`, `qwen35`, `gemma4`, …).

**`src/nn/model.h/.cpp`**:
- `Norm` (RMSNorm/LayerNorm/GemmaRMSNorm), `Linear` (+LoRA), `Attention` (GQA, MLA,
  partial RoPE, `qk_norm`, output gate, sliding window, shared KV, softcap),
  `LinearAttention` (Gated DeltaNet: qkv/z/alpha/beta, conv1d+silu, L2-norm q/k, β/α,
  `gated_delta_net`, gated RMSNorm с silu(z), out_proj; `expand_heads` — repeat
  value-голов; кэш conv/recurrent state), `Mlp`, `MoEFeedForward` (router softmax/sigmoid,
  top-k, experts, shared Mlp, aux_losses, balance_bias), `Block` (pre/post norm, GDN ИЛИ
  attention, Mlp ИЛИ MoE, Gemma4 PLE-поля), `Model` (token_embeddings, lm_head, MTP-поля,
  Tessera-механизмы, `forward`, `forward_last`, `loss`, `parameter_count`).
- Ограничение: `Model::forward`/`Block::forward` работают с hidden формы (B,S,d_model) —
  **нет 3D residual-потока (hc_count потоков)**.

**`src/train/trainer.cpp`**: вызовы `model->update_moe_balance_bias()` (стр. 1112, 1456);
отдельной обработки MTP/aux в найденных местах нет — [?] проверить, где потребляются
`moe_aux_losses` (в `Model::loss`/`trainer` — при реализации сверить, что aux-loss
Switch-стиля Qwen4 совпадает с нашей формулой; `MoEFeedForward::forward` уже принимает
`aux_losses`).

**`src/serialize/checkpoint.cpp`**: `kVersion = 22` (main). На ветке
`mech/63-hamiltonian-residual` версия уже поднята до **23** — **не занимать 23**; после
слития A4/63 согласовать следующий свободный номер (кандидат: 24, если никто не занял).
Новые поля обязаны попасть в `operator==`, `to_string()`, override-парсер, checkpoint
write/read (с веткой `if (version >= N)`), `parameter_count()`, `validate()`, `by_name()`.

**`src/serialize/hf_config.cpp`**: whitelist `kHarmlessFields`, `model_type` только
`llama`, `qwen2`, `qwen3`, `qwen3_5`/`qwen3_5_text` (+ text_config для qwen3_5), `gemma`,
`gemma2`, `gemma3_text`/`gemma3`. MoE-поля в whitelist не входят (тест `tests/test_hf.cpp:691`:
«MoE-поля не входят в белый список: отказ, а не тихая загрузка dense-части»).
`qwen4_moe`/`qwen4_moe_text` не принимаются; новые поля (`hc_*`, `ngram_*`, `ple_*`,
`indexer_*`, `mtp*`, `mrope_*`, `output_gate_type`, `router_aux_loss_coef`,
`shared_expert_intermediate_size`, `norm_topk_prob`) не читаются.

**`src/serialize/hf_import.cpp`**: умеет Qwen3.5: `qwen35_halves_to_pairs`,
`qwen35_pairs_to_halves` (partial RoPE halves→pairs, с учётом gate-раскладки q_proj
`[query, gate]`), `squeeze_conv1d` (Conv1d [C,1,K] → [C,K]), копирование
`linear_attn.in_proj_qkv/z/a/b`, `conv1d`, `dt_bias`, `A_log`, `norm`, `out_proj`;
QFQ-нормы (1+w конвертируются в plain добавлением 1); сравнение shape (qk_norm,
layer_linear_attention, linear_*, partial_rope_dim, attn_output_gate). Нет: MoE-экспертов,
HC, QSA indexer, PLE/ngram.

**`src/serialize/gguf_import.cpp`**: архитектуры `gemma`, `gemma2`, `gemma3`, `gemma4`,
`qwen2`, `qwen3`, `qwen35`, `llama`; для `qwen35` читает `ssm.*`, `attention.*`,
`rope.*` и т.п., `ssm_a` → `A_log` (переворот знака/лог). Нет `qwen4exp` и его ключей
HC/indexer/PLE/compress_ratios.

**`src/serialize/gguf_export.cpp`**: экспорт только Gemma 1–4, Qwen2/2.5, Qwen3, Qwen3.5
(`has_qwen35_features()` → arch `qwen35`); Qwen4 не экспортируется.

**`src/infer/gguf_runner.cpp`**: `GgufGemmaRunner` поддерживает gemma/gemma4 и qwen35
(отдельный путь `init_qwen35`/`qwen35_forward_token`, conv/recurrent state, full attention
+ GDN); `qwen4exp` не поддерживается (нужен отдельный загрузчик/раннер или явный отказ).

**`src/nn/kv_cache.h/.cpp`**: есть `linear_conv_states_`, `linear_recurrent_states_`,
`has_linear_state_` для GDN; нет состояний PLE conv/ngram-контекста (Qwen4: 3 conv state
на PLE-слое) и нет кэша сжатых ключей QSA/tail.

**Тесты**: `tests/test_model.cpp` — `Qwen35PresetRunsAndMatchesKvCache`, проверка
`has_qwen35_features`, `parameter_count`; `tests/test_hf.cpp` — whitelist MoE-полей,
`Qwen35RoundTripThroughForeignLayout`; `tests/test_gguf_import.cpp` — `qwen35`
pretokenizer-правило; `tests/test_gguf_export.cpp` — `ExportsQwen35RoundTrip`;
`tests/test_gguf_runner.cpp` — `RunsQwen35HybridModel`; `tests/test_variants.cpp` — пресеты.

### 3.2 Таблица: модуль Qwen4 → есть/частично/нет → где → объём

| Модуль Qwen4 | Статус в `main` | Где в коде | Что нужно / объём |
|---|---|---|---|
| RMSNorm `(1+w)` (центрированная) | **есть** | `NormKind::kGemmaRmsNorm` (`config.h`, `Norm::forward` `model.cpp:88-90`) | для Qwen4-конфига использовать `kGemmaRmsNorm` (или конвертировать веса как в qwen35-импорте: +1 к весу, режим plain); нужно снять ограничение `validate()` для Qwen4-механизмов + согласовать, что `has_qwen35_features()` не требует `norm==kRmsNorm` при `kGemmaRmsNorm` |
| Grouped RMSNorm (`group_size=d`, `(1+w)`, для HC и PLE `key/query/conv`) | **нет** | — | новый модуль `GroupedRmsNorm(d*hc, group_size=d, 1+w)`: forward/backward (норма по последнему `d`-срезу, веса `(1+w)` длины `hc*d`), `parameter_count`; ~0.5–1 день |
| Partial RoPE | **есть** | `partial_rope_dim`/`layer_partial_rope_dim`, `Attention::forward`, импорт halves↔pairs | использовать `partial_rope_dim = head_dim/4` (64 при hd=256; 8 при hd=32); для QSA-индексера — RoPE на первые `rotary_dim` каналов головы индексера (учесть, что `rotary_dim=64 <= indexer_head_dim=128`) |
| mRoPE (`mrope_section`, `mrope_interleaved`, 3 сетки T/H/W) | **нет** | — | text-only: тождественно обычному partial RoPE (все 3 сетки = позиция) → поля `mrope_section`/`mrope_interleaved` можно только парсить и валидировать (сохранять в конфиге для полноты); реализация нужна только при добавлении vision (~1–2 дня, вне мини-пресета) |
| Full attention: GQA 16/2, `head_dim_override=256`, QK-norm, `output_gate_type=sigmoid`, `attention_bias=false`, scaling `1/sqrt(head_dim)` | **есть, частично** | `Attention` (`model.cpp:230+`), `attn_output_gate`, `qk_norm`, `head_dim_override` | проверить раскладку gate `[q(hd), gate(hd)]` на голову и что `partial_rope_dim`/`qk_norm` работают при hd=256 (у нас тесты только hd=32/64?) — тест на hd=64/256; изменений кода почти не нужно |
| Gated DeltaNet (16 k-head, 32 v-head, hk=hv=128, conv 4, grouped value heads) | **есть, частично** | `LinearAttention` (`model.cpp:801-968`), `autograd::gated_delta_net`, `expand_heads`, `CausalConv1dSilu` | **отличие**: активация выходного гейта GDN `sigmoid(z)` вместо `silu(z)` (`output_gate_type="sigmoid"`); новое поле `output_gate_type`/`linear_gate_activation` (silu по умолчанию — не ломает qwen35); проверить init `A_log` (`log(uniform(0.01,16))`) и `dt_bias` (ones) — при обучении с нуля и при импорте; проверить grouped-norm веса GDN (ones, не 1+w) |
| MoE: 256 экспертов top-8 (softmax fp32 + `norm_topk_prob=True`), SwiGLU 512, shared 512, shared sigmoid gate, `routed_scale=1`, `aux_loss_coef=0.001` | **частично** | `MoEFeedForward` (`model.cpp:1072-1278`), `config.h` поля `n_routed_experts` и др. | 1) новое поле `moe_shared_gate` (bool) — `sigmoid(W_g x) * shared(x)` (4 Linear/inject в forward/backward, +d параметров на слой); 2) новое поле `moe_norm_topk_prob` (bool) — нормировка top-k весов (для softmax-скорера; у нас [?] проверить текущее поведение); 3) `shared_expert_intermediate_size` == `moe_ffn_hidden` при `n_shared_experts=1` — ок; 4) снять запрет `validate()`: MoE + `has_qwen35_features()`; 5) сверить aux-loss (`E·Σ f·P`, нормировка на суммарные строки всех слоёв) с нашим `moe_aux_losses`; 6) распаковка HF fused `gate_up_proj/down_proj` ↔ наши `Mlp` (in,out). ~1–1.5 дня |
| Hyper-connections / Gated Residual (`hc_count=4`, `hc_lowrank=256`): 2 модуля на слой + финальный mixer | **нет** | — | новый модуль `GatedResidual` (grouped `hc_norm`, `mix_down` `hc*d→lr`, `mix_up` `lr→hc*d`, `silu`+`/hc`, `sigmoid`, среднее по потокам; `block_inject_weight` `hc*d→hc`, `2*sigmoid(/hc)`); **3D-residual trunk** (B,S,hc*d) в `Model::forward/forward_last/loss`, `Block::forward`, inject; финальный mixer перед `lm_head`; поля `hc_count`, `hc_lowrank`; `parameter_count`, checkpoint, override, `validate`; HF/GGUF импорт/экспорт; тесты. **Самый большой объём: ~2–3 дня** (плюс ~0.5–1 день на kv-cache/forward_last) |
| PLE / hashed n-gram (`ngram_size=3`, `heads_per_ngram=8`, `ngram_vocab_size_base=10M`, `split_ngram_parts=128`, `make_ngram_vocab_size_divisible_by=512`, `ple_conv_kernel_size=4`, `ple_embed_dim=2048`, `ple_layer_ids=[2]`) | **нет** (есть только Gemma4 `ple_dim` — другая сущность!) | `ple_dim` в `config.h` = Gemma4 token-PLE, не путать | новый `Qwen4PleLayer`: (a) hash-константы: `_is_prime`, `_find_nth_prime_after`, splitmix64-`layer_multipliers`, `head_vocab_sizes`, `head_offsets`, padding до divisor; (b) `ngram_embedding` таблица (lookup + backward scatter-add), `shift_right_ignore_eos` (сброс на EOS), id-хэш биграмм/триграмм `XOR(tok*mult)` mod size + offset; (c) `key_proj`, `value_proj`, 3 grouped RMSNorm (1+w), sqrt-abs gate, `sigmoid`, dilated depthwise conv (kernel 4, dilation 3, SiLU, bias=false), residual; (d) кэш: PLE conv state + ngram context state (2 доп. conv-состояния на PLE-слое); (e) поля конфига `ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by`, `ple_seed`, `ple_layer_ids` (1-based), `ple_embed_dim`, `ple_conv_kernel_size`, `ple_eos_token_id`, `split_ngram_parts`; (f) `validate`; (g) тесты против Python-эталона. **~2–3 дня** |
| QSA indexer (`indexer_n_heads=4`, `kv_heads=1`, `head_dim=128`, `budget=2048`, `ratio=4`) | **нет** | — | новый `QSAIndexer` (`index_qk_proj d→640`, q/k RMSNorm(1+w), RoPE q по первым `rotary_dim`, `prepare_compression_groups` (mean→norm→RoPE первого токена группы), `scores = Σ relu(q·k)/sqrt(128)`, top-`budget/ratio` полных групп + tail, `build_attention_mask_from_topk`); кэш сжатых ключей/tail; маскированное внимание в `Attention` (сейчас только dense causal/sliding). Для `seq <= budget` тождественно dense (см. 2.5) — в мини-пресете выключен. **~3–5 дней** (можно отложить) |
| MTP (`mtp_num_hidden_layers=1`, full_attention/QSA, `rope_theta=1e7`) | **частично** (наш DeepSeek-V3-style `mtp_depth=1`: 2 нормы + проекция `2d→d`) | `mtp_depth`, `mtp_loss_weight`, `Model::mtp_*` | Qwen4 MTP — не просто проекция, а полноценный QSA-слой + MoE + HC-голова; HF его при инференсе игнорирует; для чистого пресета/референса не нужен. Отдельная ветка ~2–4 дня; формулы HF не опубликованы [?] |
| Vision tower | **нет (и не нужно)** | — | не переносим (text-only); из мультимодальности только mRoPE (text-вырождение) и спец-токены словаря |
| Norm `(1+w)` для q/k/indexer/grouped; init весов | **частично** | `kGemmaRmsNorm`; `init` Linear normal(0, 0.02) в我們的 коде | для Qwen4-пресета — `norm=kGemmaRmsNorm` (init 0 → эффективно 1); для `RMSNormGated` (GDN) — plain weight init 1 (у нас проверить); `A_log`/`dt_bias` init — см. выше |
| Config/checkpoint/override/`by_name`/`to_string`/`parameter_count`/`operator==` | **есть, расширить** | `config.h/.cpp`, `checkpoint.cpp` | добавить поля (см. 3.3), инварианты `validate()`, версия чекпоинта (согласовать после merge 63/A4), пресет `qwen4`; ~0.5–1 день |
| HF config/import (`qwen4_moe_text`) | **нет** | `hf_config.cpp`, `hf_import.cpp` | принять `qwen4_moe`/`qwen4_moe_text`, читать поля (см. §5), whitelist/строгий разбор, конвертация раскладок (halves→pairs, `gate_up_proj` chunk→gate/up, transpose, grouped-norm reshape, HC-веса, PLE-шарды); synthetic-tiny тесты; ~1.5–2 дня |
| GGUF import/export (`qwen4exp`) | **нет** | `gguf_import.cpp`, `gguf_export.cpp` | arch `qwen4exp`, ключи `hyper_connection.*`, `attention.indexer.*`, `attention.compress_ratios`, `ple.*`, `embedding_length_per_layer_input`; маппинг тензоров (merged/раздельные варианты, `ssm_a→A_log`); экспорт + roundtrip-тесты; ~1.5–2 дня |
| GGUF runner (`qwen4exp`) | **нет** | `gguf_runner.cpp` | отдельный путь для qwen4exp (или явный отказ с сообщением); полный инференс — вне мини-пресета; ~2–4 дня (опционально) |
| Тесты/эталон | **есть для qwen35** | `tests/test_model.cpp`, `test_hf.cpp`, `test_gguf_*.cpp` | новые тесты: конфиг/params, HC/PLE/MoE-SwiGLU-shared-gate gradcheck, hash-константы, single-token vs prefill (кэш), синтетический HF/GGUF roundtrip, сверка с Python-эталоном |

### 3.3 Что добавить в `ModelConfig` (новые поля; все по умолчанию — «выключено»)

Предлагаемый набор (имена — по смыслу, в стиле существующих полей):
```
// --- Qwen4 ---
int64_t hc_count = 1;                    // 1 = выключено; Qwen4: 4
int64_t hc_lowrank = 0;                  // 0 при hc_count==1; Qwen4: 256
bool qwen4_hc() const { return hc_count > 1; }

// PLE / n-gram
std::vector<int64_t> ple_layer_ids;      // 1-based, пусто = выключено; Qwen4: {2}
int64_t ple_embed_dim = 0;               // 2048; должно делиться на (ngram_size-1)*heads_per_ngram
int64_t ple_conv_kernel_size = 0;        // 4
int64_t ngram_size = 0;                  // 0 = выкл; Qwen4: 3
int64_t heads_per_ngram = 0;             // 8
int64_t ngram_vocab_size_base = 0;       // 10_000_000
int64_t ngram_vocab_divisible_by = 0;    // 512 (make_ngram_vocab_size_divisible_by)
int64_t ple_seed = 1234;                 // seed (в config.json нет → дефолт HF 1234)
int64_t ple_eos_token_id = -1;           // обязателен при PLE (Qwen4: 248044)
int64_t split_ngram_parts = 0;           // 128 — только формат чекпоинта; на вычисления не влияет
bool qwen4_ple() const { return !ple_layer_ids.empty(); }

// QSA indexer (0/0 = выкл; Qwen4: 4/1/128/2048/4)
int64_t indexer_n_heads = 0;
int64_t indexer_kv_heads = 0;
int64_t indexer_head_dim = 0;
int64_t indexer_budget = 0;
int64_t indexer_compress_ratio = 0;
bool qsa_indexer() const { return indexer_n_heads > 0; }
// при qsa_indexer(): budget % ratio == 0, kv_heads == 1, partial_rope_dim_at(layer) <= indexer_head_dim
// (слой либо indexed (budget>0) либо dense — все full-слои используют indexer, если он включён)

// MoE-расширения Qwen4
bool moe_shared_gate = false;            // sigmoid(shared_expert_gate(x)) * shared(x)
bool moe_norm_topk_prob = false;         // нормировать top-k веса к сумме 1 (Qwen4: true)
int64_t shared_expert_hidden = 0;        // 0 = moe_ffn_hidden * n_shared_experts; Qwen4: 512 (== moe_ffn_hidden при n_shared=1)

// GDN: активация выходного гейта
enum class OutputGateAct { kSilu = 0, kSigmoid = 1 };  // или string; по умолчанию kSilu (Qwen3.5)
OutputGateAct linear_output_gate = OutputGateAct::kSilu; // Qwen4: kSigmoid ("output_gate_type")

// (опционально, для полноты конфига; на text-only вычисления не влияют)
std::vector<int64_t> mrope_section;      // [11,11,10]; пусто = обычный RoPE
bool mrope_interleaved = false;
```
Совместимость: все дефолты — «старое поведение»; `qwen4_features()` =
`hc_count>1 || qwen4_ple() || qsa_indexer() || moe_shared_gate || moe_norm_topk_prob ||
linear_output_gate==kSigmoid || !mrope_section.empty()`.
`has_qwen35_features()` не трогать (или добавить новые поля в отдельный `has_qwen4_features()`),
`by_name("qwen4")` → пресет §4.

**Инварианты `validate()` для Qwen4-полей** (только когда `has_qwen4_features()`):
- `norm == kGemmaRmsNorm` (или разрешить `kRmsNorm` при импорте-конвертации; в мини-пресете —
  `kGemmaRmsNorm`), `ffn == kSwiGlu`, `position == kRope`, `!post_norm && !sandwich_norm`,
  `attention_bias == false`, `mlp_bias == false`, `rope_scaling == kNone`,
  `sliding_window == 0 && layer_sliding.empty()`, `attn_logit_softcapping == 0`,
  `final_logit_softcapping == 0`, `!v_norm`, `!layer_output_scale`, `ple_dim == 0`
  (Gemma4-PLE несовместим с Qwen4-PLE), `head_dim_override > 0`;
- `qk_norm`, `attn_output_gate`, `tie_embeddings == false` (Qwen4: tie=false; но обратимость
  с tie=true для экспериментов можно не запрещать — [?] решить);
- GDN (для linear-слоёв): `full_attention_interval > 0` или `layer_linear_attention`,
  `layer_linear_attention` содержит и linear, и full слои; `linear_num_value_heads %
  linear_num_key_heads == 0`; `linear_key_head_dim == linear_value_head_dim` (у Qwen4 128=128);
  `partial_rope_dim > 0 && partial_rope_dim % 2 == 0 && partial_rope_dim <= head_dim()`
  (Qwen4: `partial_rope_dim == head_dim()/4`; для пресета — можно требовать `== head_dim()/4`);
  `linear_output_gate == kSigmoid` для Qwen4;
- HC: `hc_count >= 2`; `hc_lowrank > 0`; (`hc_lowrank <= hc_count*d_model`); `hc_count` не
  сочетать с Tessera-механизмами (cross_memory/event/segment/phasor/hyper/branch/register)
  и MLA;
- MoE: `uses_moe()`; `n_shared_experts == 1` (или `shared_expert_hidden > 0`);
  `!moe_sigmoid_score` (Qwen4: softmax); `moe_balance_bias_gamma == 0`; `moe_routed_scale == 1.0`;
  `moe_norm_topk_prob` (для Qwen4); `moe_shared_gate`; `top_k_experts <= n_routed_experts`;
  `shared_expert_hidden == 0 || shared_expert_hidden == moe_ffn_hidden * n_shared_experts`
  (в Qwen4 512=512 при n_shared=1);
- PLE: `ple_layer_ids` 1-based в `[1, n_layers]`, отсортированы/уникальны (или проверять),
  каждый слой — `linear_attention`; `ngram_size >= 2`; `heads_per_ngram > 0`;
  `ngram_heads = (ngram_size-1)*heads_per_ngram > 0`;
  `ple_embed_dim > 0 && ple_embed_dim % ngram_heads == 0`; `ple_conv_kernel_size > 0`;
  `ngram_vocab_size_base >= 2`; `ngram_vocab_divisible_by > 0`; `ple_eos_token_id >= 0 &&
  < vocab_size`; `!qsa_indexer() || ple_* ...` (QSA к PLE не привязан);
  `ple_layer_ids` не сочетать с Gemma4 `ple_dim`;
- QSA: все 5 полей > 0 или все 0; `indexer_kv_heads == 1`;
  `indexer_budget % indexer_compress_ratio == 0`; `partial_rope_dim_at(layer) <= indexer_head_dim`
  для всех full-слоёв; `indexer_compress_ratio > 1`; `indexer_compress_ratio <= indexer_budget`;
- MTP: при `has_qwen4_features()` — `mtp_depth == 0` (Qwen4-механизмы с MTP пока не
  сочетать; отдельная ветка);
- существующие проверки: `has_qwen35_features()` сейчас требует `norm==kRmsNorm`,
  `!ple_dim`, `head_dim_override>=0` и т.п. — для Qwen4-GDN с `kGemmaRmsNorm` и новыми полями
  либо ввести `has_qwen4_features()` в обход старых требований, либо аккуратно расширить
  условие (`norm == kRmsNorm || (qwen4 && norm == kGemmaRmsNorm)`); MoE-ветка `validate()`
  сейчас запрещает `has_qwen35_features()` — нужно разрешить для Qwen4; MTP-ветка — запрет
  оставить.

**parameter_count()**: добавить:
- HC: на слой `2*(hc*d + hc*d*hc_lowrank + hc_lowrank*hc*d + hc*d*hc)`; финальный mixer
  `hc*d + 2*hc*d*hc_lowrank`;
- PLE: таблица `padded_vocab * head_dim_per_ngram` (padded_vocab считается тем же прайм-поиском!),
  `ple_embed_dim*hc*d` (key_proj), `ple_embed_dim*d` (value_proj), `3*hc*d` (3 grouped norm,
  `(1+w)` — вес длины hc*d), `ple_conv_kernel_size*hc*d` (conv1d);
- MoE: `+ d` на слой при `moe_shared_gate` (shared_expert_gate), shared-ширина `shared_expert_hidden`;
- QSA: `d*(indexer_n_heads+indexer_kv_heads)*indexer_head_dim + 2*indexer_head_dim`
  (index_qk_proj + q/k layernorm);
- линейное внимание — как сейчас (проверить, что в нашем подсчёте GDN `norm_weight_` = `linear_value_head_dim`
  и совпадает с HF `RMSNormGated(head_v_dim)` — да, `l_v=128`).
- RMSNorm `(1+w)` в `parameter_count` уже считается как `d_model`/`layer_head_dim` (вес один).

**Совместимость с существующими пресетами**: ни одно поле не меняет дефолты; все новые
ветки в `Model`/`Block`/`validate`/`parameter_count`/`to_string`/`operator==`/checkpoint
включаются только при `has_qwen4_features()`. `to_string()`/`operator==`/override-парсер —
добавить новые ключи (иначе чекпоинты с одинаковой формой не отличить); checkpoint — поднять
версию (после merge 63/A4; 23 уже занята веткой 63 → кандидат 24) и читать новые поля под
`if (version >= N)`.

---

## §4. Мини-пресет `qwen4` для референсного протокола TinyShakespeare

Протокол: `vocab=1024`, `max_seq_len=64`, бюджет ~200–300k (допустимо до ~1.5M).
Цель — воспроизвести **все отличительные механизмы Qwen4** в миниатюре, насколько это
возможно, и измерить их вклад на нашем протоколе.

### 4.1 Предлагаемая конфигурация (`ModelConfig::qwen4()`) — 388 744 параметра

| Параметр | Значение | Почему / аналог в Qwen4-35B-A3B |
|---|---|---|
| `vocab_size` | 1024 | протокол |
| `d_model` | 64 | как у `qwen35`/`tessera` |
| `n_layers` | 4 | 3 linear + 1 full (`layer_linear_attention = {1,1,1,0}`, `full_attention_interval=4`), как 3:1 у Qwen4 |
| `n_heads` / `n_kv_heads` | 4 / 2 | GQA 2:1 (в Qwen4 16/2 = 8:1 — при n_heads=4 сделать n_kv=1? тогда GQA 4:1; предлагаем 4/2 для стабильности на 4 слоях; при желании `n_kv=1`) |
| `head_dim_override` | 32 | Qwen4: head_dim=256 при d/heads=128 → head_dim = 2×d/heads; здесь d/heads=16 → hd=32 |
| `partial_rope_dim` | 8 | `0.25 * head_dim` (Qwen4: 64 из 256); `rope_theta=1e7`, `norm_eps=1e-6` |
| `norm` | `kGemmaRmsNorm` (`1+w`, init 0) | Qwen4MoeTextRMSNorm = `(1+w)` |
| `ffn` | `kSwiGlu` | Qwen4 SwiGLU |
| `qk_norm`, `attn_output_gate` | `true`, `true` | Qwen4: QK-norm + sigmoid output gate |
| `tie_embeddings` | `false` | Qwen4: tie=false (embed + lm_head = 2×1024×64 = 131 072) |
| GDN: `linear_conv_kernel` / `key_head_dim` / `value_head_dim` / `num_key_heads` / `num_value_heads` | 4 / 16 / 16 / 2 / 4 | Qwen4: 4 / 128 / 128 / 16 / 32 — та же пропорция 2:1 (val heads = 2× key heads), conv kernel 4 |
| `linear_output_gate` | `kSigmoid` | Qwen4 `output_gate_type="sigmoid"` |
| MoE: `n_routed_experts` / `top_k_experts` / `moe_ffn_hidden` / `n_shared_experts` | 4 / 2 / 24 / 1 | 256 / 8 / 512 / 1; в мини: 4 эксперта top-2 (50% активны), ширина 24 (~3/8 d) |
| `shared_expert_hidden` | 24 (== moe_ffn_hidden) | shared_expert_intermediate_size=512 |
| `moe_sigmoid_score` / `moe_norm_topk_prob` / `moe_shared_gate` / `moe_aux_loss_coef` / `moe_routed_scale` | `false` / `true` / `true` / `0.001` / `1.0` | Qwen4: softmax top-8 + norm_topk_prob + sigmoid shared gate + aux 0.001, routed_scale 1.0 |
| `hc_count` / `hc_lowrank` | 4 / 8 | Qwen4: 4 / 256 (= d/8); здесь 8 = 64/8 — тот же ratio |
| PLE: `ple_layer_ids` | `{2}` (1-based → слой 1, linear) | Qwen4: `[2]` (слой 2 1-based, linear) |
| `ple_embed_dim` | 64 (== d_model) | Qwen4: 2048 == hidden_size; 64/16 голов = 4 на голову |
| `ngram_size` / `heads_per_ngram` | 3 / 8 | Qwen4: 3 / 8 → 16 голов (8 биграмм + 8 триграмм) |
| `ngram_vocab_size_base` / `ngram_vocab_divisible_by` | 101 / 64 | Qwen4: 10M / 512; здесь 16 простых после 100: 101..179, сумма 2206 → padded 2240; таблица 2240×4 = 8 960 параметров |
| `ple_conv_kernel_size` / `ple_eos_token_id` / `ple_seed` | 4 / `0` (или `1023`) / 1234 | kernel 4, dilation=ngram_size=3; eos — спец-токен для сброса сегмента/пэддинга контекста (в TinyShakespeare vocab=1024; выбрать 0, если он не встречается в тексте, иначе 1023); seed 1234 (дефолт HF) |
| `qsa_indexer` | **выкл** (все поля 0), full-слой — dense causal attention | при seq=64 ≤ budget 2048 QSA тождественен dense (см. §2.5); включение индексера не изменит математику, но добавит параметры/сложность |
| `mtp_depth` | 0 | Qwen4 MTP — training-only QSA-слой (HF игнорирует ^mtp.*); отдельная ветка |

**Расчёт параметров (точно, по компонентам):**

| Компонент | Параметров | Формула |
|---|---|---|
| Эмбеддинги + lm_head (tie=false) | 131 072 | 2 × 1024 × 64 |
| GDN, 3 linear-слоя | 52 296 | на слой: `d*conv_dim` (64·128=8192) + `d*value_dim` (64·64=4096) + `2*d*n_v_heads` (2·64·4=512) + `value_dim*d` (4096) + `conv_dim*k` (128·4=512) + `2*n_v_heads` (8) + `l_v` (16) = 17 432 → ×3 |
| Full attention, 1 слой | 32 832 | `d*nh*hd*2` (64·4·32·2=16 384) + `nh*hd*d` (8 192) + `2*nkv*hd*d` (2·2·32·64=8 192) + `q_norm`,`k_norm` (2·32=64) = 32 832 |
| Hyper-connections, 4 слоя × 2 модуля + финальный mixer | 47 360 | на модуль: `hc_norm` hc·d=256 + `down` 256·8=2 048 + `up` 8·256=2 048 + `inject` 256·4=1 024 = 5 376; ×2×4=43 008; финальный mixer: 256+2 048+2 048=4 352; итого 47 360 |
| MoE, 4 слоя | 93 440 | на слой: router `d*nE`=256; experts `nE*3*d*I`=4·3·64·24=18 432; shared `3*d*I`=4 608; shared gate `d`=64 → 23 360; ×4 |
| Базовые RMSNorm слоя (pre-attn, pre-mlp) | 512 | 2·d × 4 слоя |
| PLE (слой 1) | 31 232 | таблица 2240×4=8 960; `key_proj` 64·256=16 384; `value_proj` 64·64=4 096; 3×grouped norm hc·d=3·256=768; conv1d kernel4×256=1 024; (буферы hash-констант не параметры) |
| **ИТОГО** | **388 744** | (≈0.389M) |

Всего 388 744 параметра — верхняя граница «~200–300k» превышена на ~30%; это осознанно
(включены все механизмы: HC + PLE + MoE + GDN + full + partial RoPE + QK-norm + output gates).
Более лёгкие варианты (для абляций, расчёт тот же):
- **qwen4_light** (2 эксперта top-1, ширина 16, shared 16, HC 4/lr8, PLE ple_embed_dim=64):
  **332 936** (MoE 37 632; PLE 31 232; HC 47 360; emb 131 072; GDN 52 296; full 32 832; нормы 512).
- **qwen4_nople** (как base, но без PLE): **357 512** — для абляции вклада n-gram/PLE.
- **qwen4_dense** (без MoE, SwiGLU ffn=128, HC 4/lr8, PLE): **393 864** — сравнение «MoE vs dense»
  при близком числе параметров (но у нас ffn=128 в dense даёт 98 560 на 4 слоя).
- **без HC** (base без HC): **327 752** — абляция HC.
- Абляции удобно делать override-ключами/env-суффиксами (как принято в проекте для
  механизмов Gemma/Qwen), не меняя чистый `qwen4`.

### 4.2 Какие механизмы Qwen4 имеет смысл использовать в наших сборках ~1M

| Механизм | Стоимость | Полезность для нас | Рекомендация |
|---|---|---|---|
| Shared-expert sigmoid gate (`sigmoid(W_g x) * shared(x)`) | +d параметров на слой (копейки) | дёшево, даёт токен-зависимую модуляцию общего эксперта; ортогонально нашим MoE-экспериментам | **да**, флагом `moe_shared_gate` (по умолчанию off) |
| `norm_topk_prob` (нормировка top-k весов) | 0 | стабилизирует масштаб гейта при softmax-роутинге | **да**, флагом `moe_norm_topk_prob` |
| GDN с sigmoid-выходным гейтом | 0 | отличие от silu — кандидат на абляцию (`linear_output_gate`) | **да**, флаг |
| Hashed n-gram PLE | таблица ~9–37k в мини (у нас своя, маленькая); проекции/нормы/conv ~22k | «ёмкость без вычислений»: n-gram хэши ловят локальный контекст; у нас уже есть Gemma4-PLE (по токену) — n-граммовая версия сильнее для маленького словаря; хороший кандидат в experimental-ветки ~1M | **да** (отдельная ветка `mech/…-qwen4-ngram-ple`, суффикс `qwen4_ple`) |
| Hyper-connections (4 потока, low-rank mix) | ~47k в мини (12% бюджета), в 1M-сборке ~0.2–0.3M при d=128 | дороже; но может помочь стабильности/потоку информации; проверить на нашем протоколе | **опционально**, отдельная ветка (`qwen4_hc`), не в чистый пресет |
| QSA indexer | ~ d·(4+1)·128 + 2·128*... в мини: при indexer_n_heads=2, kv=1, head_dim=16, budget=16, ratio=4 → ~64·3·16+2·16=3 104 + сжатые ключи в кэше | на seq=64 (≤budget) бесполезен (тождественен dense); имеет смысл только для длинных последовательностей (сравнить на seq 128–256 с budget 16–32) | **опционально** (ветка `qwen4_qsa`, после HC/PLE) |
| MTP | как отдельный QSA+MoE слой — сопоставим с целым слоем | у нас уже есть простой DeepSeek-V3-style MTP (`mtp_depth=1`); Qwen4-вариант дорог и не определён в HF | **нет** (оставить существующий MTP) |
| mRoPE | 0 для текста | text-only вырождается в partial RoPE | **нет** (только парсинг полей) |
| `kGemmaRmsNorm` (`1+w`) | 0 | уже есть; Qwen4 использует `1+w` | **да** для `qwen4` |

Вывод: в «собственных сборках ~1M» наиболее перспективны дешёвые добавки: **shared sigmoid
gate + norm_topk_prob** (нулевая/копеечная цена), **hashed n-gram PLE** (малая таблица,
отдельная ветка; учитывать, что хэш-таблица на 1M-бюджете должна быть маленькой — например
`ngram_vocab_size_base=101..509`, `ple_embed_dim=64..128`), **sigmoid GDN gate** (абляция).
HC и QSA — дорогие/специфичные, проверять отдельными ветками и только после базового qwen4.

---

## §5. HF/GGUF импорт реальной Qwen4 и проверка без запуска 35B

### 5.1 Что добавить для импорта реального Qwen4

**`src/serialize/hf_config.cpp`**:
- принимать `model_type`: `qwen4_moe_text` (текст) и обёртку `qwen4_moe` с `text_config`
  (как `qwen3_5` + `text_config`; outer `vision_config` — игнорировать/отметить);
- читать и раскладывать в `ModelConfig`: `hidden_size→d_model`, `num_hidden_layers→n_layers`,
  `num_attention_heads→n_heads`, `num_key_value_heads→n_kv_heads`, `head_dim→head_dim_override`,
  `vocab_size`, `tie_word_embeddings` (false), `rms_norm_eps`, `full_attention_interval`,
  `layer_types` → `layer_linear_attention` (0 для full/indexed, 1 для linear), `hidden_act=silu`,
  `attention_bias=false`; GDN-поля (`linear_*`, `output_gate_type` → `linear_output_gate=kSigmoid`);
  RoPE из `rope_parameters` (`rope_theta`, `partial_rotary_factor`→`partial_rope_dim =
  int(head_dim*0.25)` = 64, `mrope_section`, `mrope_interleaved` — только сохранение/валидация);
  MoE (`num_experts→n_routed_experts`, `num_experts_per_tok→top_k_experts`,
  `moe_intermediate_size→moe_ffn_hidden`, `shared_expert_intermediate_size→shared_expert_hidden`,
  `n_shared_experts=1`, `norm_topk_prob` (в JSON нет → default true),
  `router_aux_loss_coef→moe_aux_loss_coef`, `moe_sigmoid_score=false`, `moe_shared_gate=true`,
  `moe_norm_topk_prob=true`, `moe_routed_scale=1.0`, `moe_balance_bias_gamma=0`);
  HC (`hc_count→hc_count`, `hc_lowrank→hc_lowrank`); PLE (`ngram_size`, `heads_per_ngram`,
  `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by→ngram_vocab_divisible_by`,
  `ple_embed_dim`, `ple_conv_kernel_size`, `ple_layer_ids`, `split_ngram_parts`, `seed`
  (отсутствует → 1234), `eos_token_id` (248044) → `ple_eos_token_id`); QSA (`indexer_*`);
  MTP (`mtp_num_hidden_layers`, `mtp`, `mtp_use_dedicated_embeddings`) — в policy-поле
  «mtp есть, но HF его игнорирует» (можно `mtp_depth=0` + предупреждение/сохранённые поля);
  vision_config — игнорировать с явной пометкой «vision не поддерживается»;
- whitelist: внести все новые ключи в `kHarmlessFields`/разобранные поля; всё незнакомое —
  ошибка (текущий принцип). Negative-тесты обязательны.

**`src/serialize/hf_import.cpp`** (имена — §2.12; проверить по `model.safetensors.index.json`):
- `model.embed_tokens.weight` → token_embedding (2048×248320 → наша (vocab,d) транспонируется
  как обычно), `lm_head.weight` → lm_head при tie=false; `model.hyper_connection_mixer.*`
  → финальный mixer (`hc_norm.weight` — перепаковка [n_embd,hc] → [hc*d] (порядок потоков!),
  `input_mix_weight_down/up` — транспонирование (Linear(in,out) в torch → (in,out) у нас уже
  так? наш Linear хранит (in,out): torch weight (out,in) → транспонировать, как обычно));
- HC каждого слоя: `attn_hyper_connection.*`, `mlp_hyper_connection.*` (4 тензора; `hc_norm`
  `(1+w)` — при `kGemmaRmsNorm` веса как есть (HF хранит w, мы храним w и делаем +1 в forward),
  при plain-режиме — прибавить 1);
- QK-norm / indexer norm / GDN `norm.weight` — plain (не 1+w), копировать как есть;
- `linear_attn.*`: `in_proj_qkv` [8192,2048], `in_proj_z` [4096,2048], `in_proj_b/a` [32,2048],
  `conv1d.weight` [8192,1,4] → squeeze → [8192,4], `dt_bias` [32], `A_log` [32],
  `norm.weight` [128], `out_proj.weight` [2048,4096];
- `self_attn.*`: `q_proj.weight` [8192,2048] — раскладка по головам `[q(256), gate(256)]` на
  голову (как Qwen3.5: `qwen35_halves_to_pairs` с `with_gate=true` для partial RoPE 64 из 256);
  `k_proj/v_proj` [512,2048], `o_proj` [2048,4096], `q_norm/k_norm` [256],
  `indexer.index_qk_proj.weight` [640,2048] → split на `indexer_q_proj.weight` (512,2048) и
  `indexer_k_proj.weight` (128,2048) (или хранить fused), `indexer.q_layernorm/k_layernorm` [128];
- MoE: `mlp.gate.weight` [256,2048] → router; `mlp.experts.gate_up_proj` [256,1024,2048] →
  для каждого эксперта `gate_up.chunk(2)` → `gate` [512,2048], `up` [512,2048], транспонировать
  в (2048,512); `down_proj` [256,2048,512] → (512,2048); `mlp.shared_expert.{gate,up,down}_proj`
  и `mlp.shared_expert_gate.weight` [1,2048] → (2048,1);
- PLE: `ple.ple_embedding.ngram_embedding.weight` — 128 шардов склеить по строкам (или по
  раскладке `split_ngram_parts`, см. `conversion_qwen4exp.py`/HF load) в [padded_vocab, 128];
  буферы `layer_multipliers` (3×int64), `ngram_heads_vocab_sizes` (16×int64),
  `ngram_heads_offsets` (16×int64) — сверить с нашим вычислением по splitmix64/primes
  (если сходятся — можно не хранить, но для импорта лучше проверять и брать из чекпоинта);
  `key_proj` [8192,2048], `value_proj` [2048,2048], `norm_key/norm_query/norm_conv` [8192]
  (grouped, [hc, d] порядок как в HF — flatten(-1) даёт поток-мажорный порядок),
  `conv1d.weight` [8192,1,4] → [8192,4];
- MTP: `mtp.*` — игнорировать (как HF), либо warning; `_keys_to_ignore...`;
- проверка shape/согласованности (расширить `shape_matches`).

**`src/serialize/gguf_import.cpp` / `gguf_export.cpp`**:
- arch `qwen4exp`; ключи метаданных §2.12 (`hyper_connection.count`, `hyper_connection.low_rank`,
  `attention.indexer.{head_count,key_length,top_k}`, `attention.compress_ratios`,
  `ple.layers`, `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`, `ple.eos_token_id`,
  `ple.image_token_id`, `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`,
  `embedding_length_per_layer_input`, стандартные `ssm.*`, `expert_*`, `attention.*`);
  `qwen4exp` метаданные генерируются конвертером llama.cpp (`conversion/qwen4exp.py`) —
  сверить ключи по нему; экспорт — уметь писать оба варианта merged/раздельных тензоров
  (llama.cpp принимает оба: `create_merged` проверяет merged и fallback на раздельные);
  `per_layer_token_embd.weight` — плоская таблица [ple_head_dim, ple_rows] с row-offset по
  головам (llama.cpp gather по `ple_head_offsets`); при экспорте 20.5B строк — нереально
  для реальной модели, но для мини-пресета/preset `qwen4` — ок; тест roundtrip на tiny.

**`src/infer/gguf_runner.cpp`**: либо явный отказ для `qwen4exp` («не поддерживается»),
либо отдельный `init_qwen4exp` (HC-поток, PLE lookup, QSA mask + compressed-key cache,
GDN + sigmoid gate, MoE + shared gate, финальный mixer); вне мини-пресета — опционально.

### 5.2 Стратегия проверки без запуска 35B

1. **Синтетический крошечный HF-чекпоинт** (тот же `qwen4_config.json`, уменьшенный:
   d=16..64, n_layers=2 (1 linear + 1 full), head_dim=8/16, partial_rotary_factor=0.25
   (rotary_dim 2/4), hc_count=2..4, hc_lowrank=4..8, num_experts=2..4, top_k=1..2,
   moe_intermediate_size=8..16, shared=8..16, PLE на linear-слое с `ngram_vocab_size_base=11`
   (просты́е после 10: 11,13,17,19,...), `split_ngram_parts=2..4`, indexer с budget=8,
   ratio=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=4..8 (rotary_dim ≤
   indexer_head_dim: при head_dim=16, partial=0.25 → rotary_dim=4 ≤ 8)). Записать safetensors
   с **HF-именами** (вручную сгенерированные веса, фиксированный seed) и прогнать
   `hf_config` → `hf_import` → `Model::forward`; сравнить логиты с эталоном.
2. **Независимая Python-реализация**: (а) если на машине доступны `torch` + `transformers`
   версии с `qwen4_moe` — использовать официальный `Qwen4MoeForCausalLM` на конфиге из (1)
   (CPU, fp32); (б) иначе — standalone-скрипт, повторяющий формулы §2 по `sources/modeling_qwen4_moe.py`
   (HC, GDN sigmoid-gate, MoE+shared gate, PLE hash, partial RoPE, QSA) — ~300 строк; сравнение
   с нашим C++ на одном и том же синтетическом чекпоинте, допуск ~1e-4…1e-5 (fp32), плюс
   покомпонентная сверка промежуточных значений (после embed/repeat, после HC mix, GDN, MoE,
   PLE, финального mixer, logits). Для QSA — отдельный тест маски/выбора на примере из
   документации `select_compression_indices` (group_size=2, budget=2, include_tail=True →
   [4,5,6]) и на синтетических последовательностях с паддингами/packed-seq.
3. **Чек-лист hash-констант PLE** (без весов): `splitmix64` и `layer_multipliers` для seed=1234,
   `ple_layer_index=0,1`; `head_vocab_sizes` = 16 последовательных простых после
   `base-1`; `head_offsets`; `padded_vocab = ceil(total/divisor)*divisor`; сравнение с Python-эталоном;
   `ngram_ids` для конкретных последовательностей (включая EOS-сброс, начало
   последовательности с eos-паддингом, packed-seq границы) — golden-векторы.
4. **Gradcheck** (наши `tests/gradcheck.*` / конечные разности) для: HC (hc_norm, down/up,
   inject, финальный mixer), PLE (lookup scatter-add, key/value proj, 3 grouped norm, sqrt-abs
   gate, sigmoid, dilated conv), MoE shared-gate + norm_topk_prob, GDN sigmoid-norm-gate.
5. **KV-cache / генерация**: для мини-пресета — `forward(seq)` vs пошаговый `forward_last` с
   кэшем (GDN conv/recurrent, PLE conv + ngram context, QSA compressed keys/tail если
   включён) — логиты должны совпасть; это ловит ошибки в состоянии/кэше (у нас уже есть
   `Qwen35PresetRunsAndMatchesKvCache`).
6. **Config/checkpoint**: парсинг реального `qwen4_config.json` (текст→`ModelConfig`, проверка
   всех значений §1.2) без весов; roundtrip `ModelConfig` с новыми полями через checkpoint
   (version bump) и `operator==`; negative-тесты: неизвестное поле в HF config → ошибка;
   несовместимые комбинации (`ple_layer_ids` на full-слое, `budget % ratio != 0`,
   `hc_count<=1`, `indexer_kv_heads≠1`, `ple_embed_dim % ngram_heads != 0`).
7. **GGUF**: синтетический GGUF с arch `qwen4exp` и ключами §2.12 (tiny размерности) →
   `gguf_import` → сравнить `ModelConfig` и тензоры с эталоном; `gguf_export` → `gguf_import`
   roundtrip; сверка с `conversion/qwen4exp.py` по списку ключей (статический чек-лист);
   `gguf_runner` — либо тест отказа, либо (если реализован) сверка с `Model` на том же tiny GGUF.
8. **Spec-conformance чек-лист** (проверять на каждом этапе):
   - [ ] `parameter_count()` = сумме реальных параметров `Model::parameters()` (на мини-пресете и на урезанных конфигах);
   - [ ] раскладка весов совпадает с HF: q_proj gate `[q, gate]` per-head, halves→pairs RoPE,
     fused `gate_up_proj` порядок `[gate, up]`, HC `[hc, d]` flatten порядок, PLE таблица
     row-offset по головам, `ssm_a = -exp(A_log)`;
   - [ ] `validate()` отвергает все невалидные комбинации из `validate_architecture()` HF;
   - [ ] все существующие пресеты/тесты не изменились (`qwen35`, `gemma*`, `deepseek_v3`, `tessera*`);
   - [ ] новые механизмы выключены по умолчанию (все дефолты = старые).

**Что останется непроверяемым на нашей машине:** загрузка/конвертация реальных 56.8B весов
(нет RAM/диска; PLE-таблица ~20.5B параметров ~41 GB + 35B обычных), численная точность
реального Qwen4 в bf16, качество модели/бенчмарки, длинный контекст QSA (seq 1M), vision
tower, MTP-тренировка (формулы в HF отсутствуют), реальный токенизатор (tiktoken 248k — если
не переносить `tiktoken.model`/`encoding_qwen4.py`, паритет токенизации не проверить),
производительность/память 35B-инференса.

---

## §6. Поэтапный план реализации (после A4 / merge main)

Оценки — рабочие дни одного агента, без учёта очереди на ревью/слияние. Порядок — по
зависимостям и по отношению «эффект/риск». Ветки — `mech/NN-qwen4-…` от актуального main
(после A4 и с учётом занятой версии 23 у ветки 63).

| Этап | Ветка / содержимое | Тесты | Оценка |
|---|---|---|---|
| 0. Спека | (готово) `results/tessera_progress/qwen4_spec/` | — | сделано |
| 1. Config + qwen4-пресет | `mech/NN-qwen4-config`: поля §3.3, `has_qwen4_features()`, `validate()`, `parameter_count()`, `to_string()`, `operator==`, override-парсер, `by_name("qwen4")`, checkpoint version (согласовать с merge 63/A4; 23 не занимать; кандидат 24), пресет §4 | unit-тесты: парсинг/валидация/params пресета (=388 744), checkpoint roundtrip, negative-тесты validate, существующие тесты не сломаны | 0.5–1 день |
| 2. MoE-расширения | `mech/NN-qwen4-moe-ext`: `moe_shared_gate` (forward/backward/params/импорт), `moe_norm_topk_prob`, `shared_expert_hidden`, снять запрет MoE+hybrid в `validate()`, сверить aux-loss `E·Σ f·P` с нашим `moe_aux_losses` (при расхождении — привести к HF для Qwen4-режима), тесты MoE+GDN | gradcheck shared-gate/norm_topk; test_model: `qwen4`-подобный MoE-гибрид учится/сходится на smoke; aux-loss compare с Python | 1 день |
| 3. GDN: sigmoid output gate + init | `mech/NN-qwen4-gdn`: поле `linear_output_gate` (kSilu/kSigmoid), передача активации в gated RMSNorm GDN; проверка/правка init `A_log`/`dt_bias` при обучении с нуля для Qwen4-режима (и при импорте — из весов); тест | gradcheck; тест «kSilu = старое поведение» (qwen35 байт-в-байт); тест sigmoid vs эталон | 0.5 дня |
| 4. Hyper-connections | `mech/NN-qwen4-hc`: `GatedResidual` (grouped RMSNorm (1+w), low-rank mix, inject), 3D residual trunk в `Model`/`Block` (forward/forward_last/loss), финальный mixer вместо финального norm, HC в `kv_cache`/`forward_last` (там состояние не нужно — только trunk), `parameter_count`, checkpoint/override, HF/GGUF-импорт/экспорт HC-тензоров, тесты | gradcheck каждого элемента HC; тест «hc_count=1 → прежний путь»; тест эквивалентности HC с фиксированными весами (если mix = const и inject = const → сумма потоков = обычный residual? проверить формулой); Qwen4-mini forward/backward smoke | 2–3 дня |
| 5. PLE / n-gram | `mech/NN-qwen4-ple`: hash-константы (splitmix64, prime, offsets, padding), `ngram_embedding` lookup+backward, `shift_right_ignore_eos`, `Qwen4PleLayer` (key/value proj, 3 grouped norm, sqrt-abs gate, sigmoid, dilated conv SiLU, residual), состояния кэша (PLE conv + ngram context), поля конфига, `parameter_count`, импорт/экспорт PLE-тензоров (шарды), валидация | golden-тесты hash/id против Python; gradcheck; KV-cache/prefill vs step для PLE; тест EOS-сброса/паддинга | 2–3 дня |
| 6. QSA indexer (опционально) | `mech/NN-qwen4-qsa`: `QSAIndexer`, `prepare_compression_groups` + `select_compression_indices` (эквивалент HF), `build_attention_mask_from_topk`, маскированное внимание в `Attention`, кэш сжатых ключей/tail, импорт/экспорт | тест примера из docstring; тест «seq <= budget ≡ dense»; тест выбора на синтетике; gradcheck (q/k прокс, без градиента по выбору индексов); сверка с HF на tiny | 3–5 дней |
| 7. HF/GGUF импорт/экспорт | `mech/NN-qwen4-io`: `hf_config` (qwen4_moe_text/qwen4_moe → поля), `hf_import` (маппинг §5.1), `gguf_import`/`gguf_export` (`qwen4exp`), `gguf_runner` — либо явный отказ, либо отдельный путь; roundtrip-тесты, синтетический tiny HF/GGUF | test_hf: парсинг реального `qwen4_config.json`, synthetic-tiny import→forward vs Python; test_gguf_import/export: qwen4exp roundtrip; negative-тесты | 1.5–3 дня |
| 8. (опц.) MTP-голова Qwen4 | `mech/NN-qwen4-mtp`: QSA+MoE+HC-голова по данным llama.cpp (`nextn.*`), формулы по `conversion_qwen4exp.py`/`src_models_qwen4exp.cpp`; требует уточнения у пользователя (в HF формул нет) | тесты структуры/импорта; обучение — отдельно | 2–4 дня (не входит в критический путь) |
| 9. Референсный протокол TinyShakespeare | прогон `qwen4` (и абляций `qwen4_nople`/`qwen4_light`/…), сравнение с `qwen35`/`tessera_hybrid` на 5 сидах | `experiment.json` по протоколу | после этапов 1–5 + IO |

**Критический путь для обучаемого мини-пресета `qwen4` (этапы 1–5, 7-минимум): ~7–10
рабочих дней.** С QSA и MTP: ~12–18 дней. Порядок после A4: 1 → 3 → 2 → 4 → 5 → (6) → 7 → 9;
IO (7) можно вести параллельно после этапа 1 (конфиг готов).

**Риски и неизвестные:**
1. **Версия чекпоинта**: main=22, ветка 63 уже подняла до 23; A4 или другие ветки могут
   занять 24 → номер согласовать непосредственно перед merge; читать старые версии
   обязательно (`if (version >= N)`), новые поля не должны ломать загрузку v22.
2. **Много полей**: `ModelConfig` растёт (HC/PLE/QSA/MoE-ext/mRoPE/seed/…) → риск забыть поле
   в `operator==`, `to_string`, override-парсере, checkpoint, `to_bytes`; лечить чек-листом
   и тестом roundtrip всех новых полей.
3. **3D-residual (HC)**: затронет `Model::forward/loss/forward_last`, `Block`, `Model::parameters`,
   `trainer` (формы тензоров), `KvCache` (для HC состояние не нужно), `gguf_runner`. Нужны
   тесты на каждую точку входа; `hc_count=1` должен идти старым путём без изменений.
4. **Конвенции весов**: `(1+w)` vs plain (norm kinds), halves↔pairs RoPE (64 из 256),
   fused `gate_up_proj` `[gate, up]`, HC-порядок `[hc, d]` vs `[d, hc]`, PLE row-offset —
   каждая ошибка тихая (модель «работает», но числа не те); закрывать golden-тестами против
   Python-эталона и synthetic-tiny импортом.
5. **Aux-loss**: HF `load_balancing_loss_func` суммирует счётчики по всем слоям и нормализует
   один раз; наш `moe_aux_losses` может считать иначе (послойное среднее / только по выбранным
   экспертам) — сверить и, если нужно, ввести Qwen4-вариант; на мини-пресете 4 слоя разница
   заметна.
6. **PLE-таблица**: для реального 35B ~20.5B параметров — импорт/экспорт невозможен на нашей
   машине; тестируем только tiny; в экспорт GGUF `per_layer_token_embd` — только для мини.
7. **Нет HF-формул MTP**: не реализовывать без согласования; в чистом пресете MTP off.
8. **QSA**: маскированное внимание с произвольным набором KV-индексов + кэш сжатых ключей/tail
   + packed-sequences — самая сложная часть после HC; при откладывании QSA мини-пресет
   корректен (эквивалентность dense при seq ≤ budget), но «полный» Qwen4-спек без QSA не закрыт.
9. **Имя архитектуры в llama.cpp** `qwen4exp` vs HF `qwen4_moe` — не перепутать в импорте/экспорте;
   `attention.compress_ratios` включает MTP-слой; ключи `ple.layers` 0-based (HF 1-based).
10. **Отличия дефолтов HF-класса от чекпоинта** (20M/10M, 512/10 экспертов, 320/256 и т.д.):
    при парсинге реального `config.json` брать фактические значения, при отсутствии поля —
    дефолты класса HF, но для мини-пресета задавать всё явно.

**Открытые вопросы (нужны решения/данные):**
- версия чекпоинта после merge A4/63 (кто занимает 23/24);
- включать ли `qwen4` в чистое сравнение на TinyShakespeare сразу (388 744 параметра) или
  сначала лёгкий ~300k-вариант; приемлемо ли превышение «200–300k»;
- выбор `ple_eos_token_id` для TinyShakespeare (0 или 1023 — зависит от словаря/данных; надо
  проверить, встречается ли 0 в токенизированном тексте; в Qwen4 роль EOS — 248044);
- точное значение `_SPLITMIX_GAMMA` в `modeling_qwen4_moe.py` (в нашем чтении строка 744
  обрезана — сверить при реализации; стандартная splitmix64 = `0x9E3779B97F4A7C15`);
- `moe_norm_topk_prob` для softmax-скорера: проверить текущую реализацию `MoEFeedForward`
  (если уже нормирует — поле не нужно, только тест);
- нужен ли вообще QSA/MTP/vision в рамках «Qwen4-спеки» для пользователя или достаточно
  мини-пресета и HF-импорта без инференса 35B (по ТЗ — «референсные данные на нашем
  TinyShakespeare-протоколе»; QSA/MTP/vision — за рамками, если не попросят).

---

## §7. Чек-лист «что именно проверяем без реальной модели» и что непроверяемо

**Проверяемо на нашей машине (без 35B):**
- [ ] Парсинг `qwen4_config.json` → `ModelConfig` (все поля §1.2, значения по умолчанию HF при
      отсутствии ключа, строгий отказ на незнакомые/противоречивые поля).
- [ ] `ModelConfig::validate()` — все инварианты Qwen4/HC/PLE/QSA/MoE (§3.3), negative-тесты.
- [ ] `parameter_count()` = сумме `Model::parameters()` на `qwen4`-пресете (388 744) и на
      урезанных конфигах; совпадение с ручной формулой; детектор ошибок при правке ширин.
- [ ] Формулы и градиенты новых модулей против независимого Python-эталона на tiny-размерах:
      HC (mix/inject/финальный mixer), GDN sigmoid-gate, MoE shared-gate + norm_topk + aux-loss
      (`E·Σ f·P`), PLE (splitmix64/prime/hash id/EOS-сброс/grouped norm/sqrt-abs gate/dilated
      conv), QSA (сжатие групп/выбор top-k/маска) — если QSA реализован.
- [ ] Synthetic-tiny HF checkpoint (safetensors с HF-именами) → `hf_config` + `hf_import` →
      `Model::forward` → сверка логитов с Python-референсом (official `Qwen4MoeForCausalLM`,
      если доступен torch+transformers, иначе standalone по `sources/modeling_qwen4_moe.py`).
- [ ] Synthetic-tiny GGUF (`arch=qwen4exp`, ключи §2.12) → `gguf_import` → `ModelConfig`/тензоры;
      `gguf_export` → `gguf_import` roundtrip; сверка списка ключей с `conversion/qwen4exp.py`.
- [ ] Prefill vs пошаговый decode с кэшем (GDN conv/recurrent, PLE conv+context, QSA
      compressed/tail) — побитово/в допуске fp32.
- [ ] Checkpoint roundtrip новых полей (version bump), `operator==`, override-парсер, `to_string`.
- [ ] Регрессия: все существующие пресеты/тесты (`qwen35`, `gemma*`, `deepseek_v3`, `tessera*`)
      не изменились; новые механизмы off по умолчанию.
- [ ] Обучение smoke на TinyShakespeare (`qwen4`, малый шаг/несколько шагов) — loss убывает,
      нет NaN/взрыва; абляции `qwen4_nople`/`qwen4_light`/… (после разрешения на запуски).
- [ ] Спец-конформность по чек-листу §5.2(8).

**Непроверяемо на нашей машине (честно фиксируем):**
- загрузка/конвертация реальных весов Qwen4-35B-A3B (56.8B парам., PLE-таблица ~20.5B ≈ 41 GB
  bf16 + 35B обычных + 33 шарда ≈ 113 GB) — нет памяти/диска; только tiny-синтетика;
- численная точность реальной модели в bf16 и её качество/бенчмарки;
- длинный контекст (1M, QSA на seq > budget), поведение `select_compression_indices` на
  packed/паддингах в реальных масштабах (проверяем только на tiny-примерах);
- vision tower (27 слоёв) и мультимодальные позиционные сетки (mRoPE T/H/W) — не реализуем;
- MTP-тренировка (в HF formulas отсутствуют — только структура тензоров по llama.cpp);
- реальный tiktoken-токенизатор 248k (без переноса `tiktoken.model`/`encoding_qwen4.py`
  паритет токенизации не проверить; для мини-пресета словарь TinyShakespeare, 1024);
- производительность/память/скорость инференса 35B; GGUF-раннер для qwen4exp (если не
  реализован — только импорт/экспорт).
