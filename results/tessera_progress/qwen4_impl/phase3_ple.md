# Qwen4 — этап 3 «PLE / n-gram» (реализация, golden, сборки, smoke)

Ветка: `arch/qwen4` (коммитов не делал). Базовые коммиты: `9a1b3ca` (ядро),
`8af098a` (HC / Gated Residual). Область этапа: Qwen4 PLE / hashed n-gram
embeddings (HF `Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`),
`kVersion=24` дополнен полями PLE. QSA, mRoPE, MTP, vision, HF/GGUF
import/export/runner не трогались; финальный пресет `qwen4` не
регистрировался.

## 1. Новые поля `ModelConfig` и дефолты

Файлы: `src/nn/config.h`, `src/nn/config.cpp`.

| Поле | Тип / дефолт | Семантика |
|---|---|---|
| `ple_layer_ids` | `std::vector<int64_t>`, `{}` | 1-based id слоёв, где включён PLE (как `HF Qwen4MoeTextConfig.ple_layer_ids`). Пусто — PLE выключен, старые пресеты бит-в-бит прежние. Требуется строгое возрастание (HF `sorted(set(...))`) и только `linear_attention`-слои. |
| `ple_embed_dim` | `int64_t`, `0` | ширина n-граммного эмбеддинга; `0` → `d_model` (HF `None` → `hidden_size`). У Qwen4 `2048`. |
| `ple_conv_kernel_size` | `int64_t`, `4` | kernel depthwise conv1d PLE; dilation = `ngram_size`, длина состояния `(kernel-1)*ngram_size`. |
| `ngram_size` | `int64_t`, `3` | размер n-грамм (2 = биграммы, 3 = биграммы+триграммы); `>= 2` при PLE. |
| `heads_per_ngram` | `int64_t`, `8` | голов на каждый порядок n-граммы; `ngram_heads = (ngram_size-1)*heads_per_ngram` (у Qwen4 16). |
| `ngram_vocab_size_base` | `int64_t`, `20000000` | база для простых размеров голов (`_find_nth_prime_after(base-1, ...)`). Дефолт HF-класса `Qwen4MoeTextConfig` (в `qwen4_config.json` реального Qwen4 — `10000000`). |
| `ngram_vocab_divisor` | `int64_t`, `128` | `make_ngram_vocab_size_divisible_by`: паддинг суммы размеров голов вверх до кратного (дефолт HF-класса; в `qwen4_config.json` — `512`). |
| `ple_seed` | `int64_t`, `1234` | seed множителей n-граммного хэша (HF `config.seed` по умолчанию 1234; в `qwen4_config.json` не задан). |
| `ple_eos_token_id` | `int64_t`, `257` | токен сброса n-граммного контекста (HF `eos_token_id`). Для нашей 1024-лексики `Bpe::kEos = 257` (`src/tokenizer/bpe.h` L38-40: `kBos=256, kEos=257, kPad=258`). `-1` отключает сброс внутри последовательности (контекст сбрасывается только на начале сегмента, заполнитель — токен `0`). |

Вспомогательные методы `ModelConfig` (используются `validate()`,
`parameter_count()`, `KvCache`, `Qwen4Ple`):
`uses_qwen4_ple()`, `qwen4_ple_embed_dim()`, `ngram_heads()`,
`ngram_head_dim()`, `qwen4_ple_conv_state_len()`, `qwen4_ple_eos_fill()`,
`qwen4_ple_layer_index(layer)`, `ngram_head_layout(ple_layer_index, ...)`,
`qwen4_ple_padded_vocab(ple_layer_index)`, `ngram_layer_multipliers(...)`.

- `has_qwen4_features()` включает `uses_qwen4_ple()`; поэтому PLE требует
  Qwen4-инварианты (`kGemmaRmsNorm`, SwiGLU, RoPE, `head_dim_override`,
  `partial_rope_dim`, QK-норма, выходной гейт).
- `validate()` (при включённом PLE): `uses_hc()` (`hc_count > 1`),
  `ngram_size >= 2`, `heads_per_ngram > 0`,
  `qwen4_ple_embed_dim() % ngram_heads() == 0`, `ngram_vocab_size_base >= 2`,
  `ngram_vocab_divisor > 0`, `ple_eos_token_id == -1 || 0 <= eos < vocab_size`,
  `ple_layer_ids` строго возрастают и лежат в `[1, n_layers]`, каждый слой —
  `linear_attention`, `padded_vocab <= INT32_MAX`. Глобальные проверки полей
  (`ple_embed_dim >= 0`, `ple_conv_kernel_size > 0`, `ngram_size >= 0`,
  `heads_per_ngram >= 0`, `base >= 2`, `divisor > 0`) не задевают старые
  пресеты (дефолты валидны).
- `parameter_count()` на каждом PLE-слое:
  `padded_vocab * head_dim_per_ngram` (таблица) +
  `ple_embed_dim * (hc*d)` (`key_proj`) + `ple_embed_dim * d` (`value_proj`)
  + `3 * (hc*d)` (`norm_key/query/conv`) + `(hc*d) * conv_kernel`
  (`conv1d.weight`). Совпадает с числом параметров `Model` (проверено тестом
  и smoke).
- `to_string()`: при включённом PLE добавляет
  `" ple_ngram=<ngram>x<heads>/dim<dim>/base<base>/k<kernel>/eos<eos>@<layers>"`.
- `operator==` сравнивает все новые поля, включая `ple_layer_ids`.
- Override-парсер: `ple_layer_ids` (список через `+`/`;`/`|`, т.к. `,` занят
  разделителем overrides; например `ple_layer_ids=2` или `ple_layer_ids=1+2`),
  `ple_embed_dim`, `ple_conv_kernel_size`, `ngram_size`, `heads_per_ngram`,
  `ngram_vocab_size_base`, `ngram_vocab_divisor`, `ple_seed`,
  `ple_eos_token_id`.
- Сериализация (`src/serialize/checkpoint.cpp`): `kVersion` остаётся **24**;
  в конец v24-конфига добавлены 8 × `int64` (`ngram_size`, `heads_per_ngram`,
  `ngram_vocab_size_base`, `ngram_vocab_divisor`, `ple_embed_dim`,
  `ple_conv_kernel_size`, `ple_seed`, `ple_eos_token_id`) + `uint32` count +
  `int64[] ple_layer_ids` = **68 байт** (итого v24-поля: 12 core + 16 HC + 68
  PLE = **96 байт**). v22 и ниже читаются с дефолтами; `tests/test_train.cpp`
  (`v24_fields=96`) и синтетическая v22-фикстура в
  `CheckpointRoundTripV24AndOldV22` (`config_end = 16 + 523 + 68`, вырезаются
  96 байт) обновлены.

## 2. Точные формулы/константы (сверено с HF)

Источник: `results/tessera_progress/qwen4_spec/sources/modeling_qwen4_moe.py`:
`_splitmix64` L743-754, `_build_layer_multipliers` L757-766, `_is_prime` /
`_find_nth_prime_after` L769-786, `Qwen4MoeTextNGramEmbedding` L789-901
(`_shift_right_ignore_eos` L823-845, `forward` L848-901),
`Qwen4MoeTextPLELayer` L905-985, `_init_weights` L1005-1032,
`Qwen4MoeTextDecoderLayer.forward` L1557-1592,
`Qwen4MoeTextModel.forward` L1620-1700; конфиг —
`configuration_qwen4_moe.py` L138-190, L250-274.

### SplitMix64 и множители
```
_MASK64 = 2^64 - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1    = 0xBF58476D1CE4E5B9
_SPLITMIX_M2    = 0x94D049BB133111EB
_PRIME_1        = 10007

splitmix64(x):
    x = (x + GAMMA) mod 2^64
    x = ((x ^ (x >> 30)) * M1) mod 2^64
    x = ((x ^ (x >> 27)) * M2) mod 2^64
    return (x ^ (x >> 31)) mod 2^64

max_long       = 2^63 - 1
multiplier_max = max_long // max(vocab_size, 1)
half_bound     = max(1, multiplier_max // 2)
base_seed      = ple_seed + 10007 * ple_layer_index
for index in 0..ngram_size-1:
    value = (base_seed + GAMMA * (index + 1)) mod 2^64
    mult[index] = 2 * (splitmix64(value) % half_bound) + 1   # нечётный
```
`ple_layer_index` — позиция слоя в отсортированном `ple_layer_ids` (у Qwen4
`[2]` → слой 0-based 1, `ple_layer_index=0`).

### Простые размеры голов, офсеты, таблица
```
ngram_heads      = (ngram_size - 1) * heads_per_ngram
head_dim_per_head = ple_embed_dim // ngram_heads
for head_idx in 0..ngram_heads-1:
    global_head = ple_layer_index * ngram_heads + head_idx
    size[head]  = _find_nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
    offset[head] = sum(size[0..head-1])
total_vocab  = sum(size)
padded_vocab = ceil(total_vocab / ngram_vocab_divisor) * ngram_vocab_divisor
ngram_embedding.weight: (padded_vocab, head_dim_per_head)
```
Для `ngram_vocab_size_base=11`, `ple_layer_index=0`, `ngram_size=3`,
`heads_per_ngram=2`: размеры `[11, 13, 17, 19]`, офсеты `[0, 11, 24, 41]`,
total 60, padded 64 (divisor 16). Для Qwen4 (`base=10M`, 16 голов,
divisor 512): `padded = ceil(sum/512)*512`.

### n-граммные id и `_shift_right_ignore_eos`
- `context_len = ngram_size - 1 = 2`; при отсутствии кэша
  `previous_context[b] = eos_token_id` (наш fill = `qwen4_ple_eos_fill()`),
  `token_history = [previous_context, ids]` длины `L = context_len + seq`.
- Для позиции `p` строго до `p` ищется последний EOS:
  `previous_eos[p] = max{q < p : history[q] == eos}` (или -1);
  `segment_start = previous_eos[p] + 1`; `pos_in_seg = p - segment_start`.
  `shifted[0][p] = history[p]` (без маски); для `shift >= 1`:
  `source = p - shift`; `shifted[shift][p] = (pos_in_seg >= shift && source >= 0)
  ? history[source] : eos_fill`.
- Хэш для `ngram = 2..ngram_size` (heads `[start, start+heads_per_ngram)`,
  `start = (ngram-2)*heads_per_ngram`):
  `mixed = shifted[0] * mult[0] xor shifted[1] * mult[1] xor ... xor
  shifted[ngram-1] * mult[ngram-1]` (int64/64-бит; произведение < 2^63);
  `id[h] = (mixed mod size[h]) + offset[h]`.
  Остаток для неотрицательного `mixed` совпадает с `torch.remainder`.
- Выход: `ngram_embedding(ngram_ids).flatten(-2)` → `(B,S,ple_embed_dim)`,
  порядок голов мажорный: `[head0_dims..., head1_dims...]`.
- Сброс на EOS: токен EOS остаётся в конце текущего сегмента; следующий за
  ним токен начинает новый сегмент (`shifted[shift>0] = eos_fill`).

### PLE-слой (`Qwen4MoeTextPLELayer`)
Параметры: `key_proj: ple_embed_dim → hc*d` (bias=false),
`value_proj: ple_embed_dim → d` (bias=false), `norm_key`, `norm_query`,
`norm_conv` — grouped RMSNorm `(1+w)` (`group_size=d`, weights zero-init),
`conv1d` — depthwise `Conv1d(hc*d, kernel=ple_conv_kernel_size,
dilation=ngram_size, groups=hc*d, bias=false)`, weight zero-init
(`_init_weights` L1031-1032). `ngram_embedding.weight` и `key/value_proj`
инициализируются normal(std=`initializer_range`=`config.init_std`).

```
e   = ngram_embedding(ids)                                # (B,S,ple_embed_dim)
kn  = norm_key(key_proj(e))                               # grouped (1+w), (B,S,hc*d)
v   = value_proj(e)                                       # (B,S,d)
qn  = norm_query(hidden_states)                           # grouped (1+w), (B,S,hc*d)
gate = sum_h(kn_h * qn_h) / sqrt(d)                       # (B,S,hc,1)
gate = sign(gate) * sqrt(max(|gate|, 1e-6))
gv  = sigmoid(gate) * v.unsqueeze(-2)                     # (B,S,hc,d)
gvn = norm_conv(gv.flatten(-2))                           # grouped (1+w)
out = gv.flatten(-2) + silu(depthwise_conv_dilated(gvn, dilation=ngram_size))
return out                                                # (B,S,hc*d)
```
Conv causal с dilation `D=ngram_size`: для токена `t`
`acc[t,c] = sum_{k=0..K-1} w[c,k] * x[t - (K-1-k)*D, c]`, отрицательные
времена = 0 (либо состояние кэша); затем `silu(acc)`. Длина состояния
`short_conv_state_len = (K-1)*D = 9` при `K=4, D=3`.

Вставка в декодер (HF L1567-1572): **до** attention-HC:
`hidden_states = hidden_states + ple(hidden_states, ple_input_ids, cache)`,
затем `attn_hyper_connection(hidden_states)` (residual обновлён), attn/GDN,
inject, MLP-HC, MoE/FFN, inject. В нашем `Block::forward` HC-ветка делает
`trunk = input + qwen4_ple_.forward(trunk, ids, batch, seq, cache)` перед
`attn_hyper_connection_.forward_combine(trunk, ...)`. PLE-слой стоит только на
слоях из `ple_layer_ids`; в HF `ple_layer_index` также участвует в простых
размерах голов и seed множителей.

## 3. Реализация в C++

Файлы:
- `src/ops/elementwise.{h,cpp}`: добавлены `absolute`, `sign`, `clamp_min`,
  `clamp_min_grad` (для `sign(g)*sqrt(max(|g|,1e-6))` с точным backward).
- `src/autograd/ops.{h,cpp}`: `absolute`, `sign`, `clamp_min` (backward
  `sign`: нулевой градиент; `clamp_min`: маска `input >= min`).
- `src/ops/conv1d.{h,cpp}`: `causal_conv1d_silu_forward/backward` получили
  `dilation` (по умолчанию 1 — существующий GDN-путь бит-в-бит прежний);
  история `(kernel-1)*dilation`, тап `ext = t + k*dilation`; `initial_state`
  может быть не определён (нули). `src/autograd/nn.{h,cpp}`:
  `causal_conv1d_silu(..., dilation=1)` пробрасывает dilation.
- `src/nn/model.{h,cpp}`: новый класс `Qwen4Ple` (`Qwen4Ple::forward`,
  `collect`, `freeze`), helper `grouped_rms_norm_one_plus_w` (та же арифметика,
  что `GatedResidual::normalize`, но с произвольным weight для 3 норм PLE).
  `Block` создаёт `qwen4_ple_` на PLE-слоях, применяет его в HC-ветке до
  attention-HC, включает в `collect`/`freeze`; `Block::forward` получил
  необязательный `token_ids` (последним параметром), `Model::forward` передаёт
  `&ids`. Имена параметров:
  `block.{i}.ple.ple_embedding.ngram_embedding.weight`,
  `block.{i}.ple.{key_proj,value_proj}.weight`,
  `block.{i}.ple.{norm_key,norm_query,norm_conv}.weight`,
  `block.{i}.ple.conv1d.weight` (форма `(hc*d, K)`).
- `src/nn/kv_cache.{h,cpp}`: PLE-состояние на PLE-слой — conv-состояние
  `(batch, (K-1)*D, hc*d)` (zeros) и n-граммный контекст
  `(batch * (ngram_size-1))` (инициализируется `eos_fill`), сброс в
  `reset()`, методы `has_ple_state`, `ple_conv_state`,
  `write_ple_conv_state`, `read_ple_token_state`, `write_ple_token_state`.
  Инференс с KV-кэшем поддержан полностью (conv-контекст + n-граммный
  контекст), проверено пошаговым декодом и chunked prefill (см. тест
  `PleKvCacheMatchesFullForward`).
- `src/serialize/checkpoint.cpp`: поля PLE в v24 (см. §1).

Ограничения/отклонения:
1. **PLE требует HC** (`uses_hc()`, `hc_count > 1`): HF PLE всегда работает с
   trunk `(B,S,hc*d)`; не-HC путь для PLE не реализуется и запрещён
   `validate()` (как и раньше для HC-механик).
2. **`conv_mask`/padding-маска** не применяется: в порте нет padding-маски
   (все токены валидны). В HF `apply_mask_to_padding_states` обнуляет
   `gated_value`/`gated_value_normed` на padding-позициях; это возможно
   только при добавлении attention_mask в модель (не входит в этап 3).
3. **`ple_eos_token_id=-1`**: сброс на EOS отключён; заполнитель контекста и
   сдвинутых позиций — токен `0` (в HF `eos_token_id` обязателен; у нас
   `validate()` при PLE допускает `-1`). Дефолт `257` соответствует
   `Bpe::kEos` нашей 1024-лексики (в `bpe.h` также `kBos=256`, `kPad=258`).
   При `vocab_size <= 257` нужно задать `ple_eos_token_id` явно (иначе
   `validate()` сообщит выход за диапазон); в golden используется EOS=5.
4. **Буферы** HF (`layer_multipliers`, `ngram_heads_vocab_sizes`,
   `ngram_heads_offsets`) не входят в `parameters()`/чекпоинт — они
   детерминированно вычисляются из конфига; `parameter_count()` считает
   только обучаемые параметры (как и `Model::parameter_count()`).
5. **`split_ngram_parts` / шардинг таблицы** не реализованы: таблица
   материализуется плотно (`padded_vocab × head_dim_per_ngram`). Для реального
   Qwen4 (10M база, ~20B параметров) это неприменимо — в порте для маленьких
   пресетов задаётся малая `ngram_vocab_size_base`. `ple_layer_ids` в HF
   сортируются/дедуплицируются (`sorted(set(...))`), у нас требуется строго
   возрастающий список (проверяется `validate()`); override-список использует
   `+` как разделитель из-за `,` в синтаксисе overrides.
6. **`kv_bytes()`** не учитывает PLE conv/контекст (добавление не влияло на
   функциональность; при необходимости — отдельная правка).
7. **v24 формат**: как и на этапе 2, версия оставлена 24 по ТЗ (ветка не
   merged), но формат расширен на 68 байт; старые v24-чекпоинты этапов 1–2 с
   этим кодом не читаются; v22 и ниже читаются с дефолтами.
8. **Имена параметров** совпадают с HF-модулями (`ple.ple_embedding.
   ngram_embedding.weight`, `ple.key_proj.weight`, `ple.value_proj.weight`,
   `ple.norm_key.weight`, `ple.norm_query.weight`, `ple.norm_conv.weight`,
   `ple.conv1d.weight`) с нашим префиксом `block.{i}.` (экспорт/импорт
   HF/GGUF на этапе 3 не трогались).

## 4. Golden-сверка

Независимый Python-эталон: `results/tessera_progress/qwen4_impl/
qwen4_ple_golden.py` (numpy; переиспользует `qwen4_core_golden.py` и
`qwen4_hc_golden.py` для GDN/attention/MoE/HC, PLE/ngram-формулы перенесены
построчно из HF). Выход: `golden_ple_output.json`.

Конфиг golden (`ple_golden_config()` в `tests/test_qwen4.cpp`):
`d_model=8`, `n_layers=2`, `vocab=11`, HC `4/4`, PLE `ple_layer_ids={1}`
(слой 0, GDN/linear_attention), `ngram_size=3`, `heads_per_ngram=2`,
`ple_embed_dim=8` (`head_dim=2`, 4 головы), `ngram_vocab_size_base=11`,
`ngram_vocab_divisor=16` (простые `[11,13,17,19]`, офсеты `[0,11,24,41]`,
padded 64), `ple_conv_kernel_size=4` (состояние 9), `ple_seed=1234`,
`ple_eos_token_id=5`; `ids = {1,3,5,7,2,3,5,9}` (два EOS=5 внутри
последовательности).

Эталонные значения:
- множители `layer_multipliers = [73077407744147129, 749479866669413493,
  395950012578265759]`;
- логитов `1×8×11 = 88` (в `kPleGoldenLogits[88]` в `tests/test_qwen4.cpp`);
- `loss = 2.4599353328715385` (`ce = 2.4579226846015905`,
  `aux = 0.0020126482699480042`);
- допуск `2e-4` (forward/loss).

В C++ golden пройден в Debug и Release AVX2; дополнительно тестом проверено,
что `ple_eos_token_id=-1` меняет логиты (сброс на EOS реально работает), и
что батч=2 из двух одинаковых строк не смешивает контекст.

## 5. Тесты

`tests/test_qwen4.cpp` — добавлено 6 PLE-тестов (всего по набору `Qwen4`:
**19 OK, 0 fail**):
- `PleConfigValidateAndParams` — поля/хелперы (`ngram_heads=4`,
  `head_dim=2`, `padded=64`, простые/офсеты/множители), `to_string`,
  `parameter_count() == model.parameter_count()`, `operator==`, отрицательные
  проверки `validate()` (PLE без HC, PLE на full-attention слое, id вне
  диапазона/дубликаты, `ple_embed_dim=6`, EOS вне `[-1, vocab)`,
  `ngram_size=1`, допустимость `-1`), override-парсер всех новых полей;
- `PleInitWeightsShapes` — формы/имена PLE-параметров, `ngram_embedding` и
  `key/value_proj` ненулевые, `norm_*` и `conv1d.weight` нулевые ((1+w) /
  HF `_init_weights`), отсутствие PLE на слое 1, детерминизм инициализации по
  seed;
- `PleGoldensMatchPythonReference` — golden logits/loss, детерминизм
  повторного forward, влияние отключения EOS-сброса, батч=2;
- `PleBackwardFiniteAndNumeric` — конечность/наличие градиентов всех
  PLE-параметров, численная сверка (central difference, шаг `1e-2`, допуск
  `5e-3`) для 7 PLE-параметров (включая разреженную `ngram_embedding` по
  максимальным |grad|);
- `PleKvCacheMatchesFullForward` — пошаговый декод с нуля и prefill из 3
  токенов (с EOS=5) + декод остатка, допуск `2e-4`;
- `PleCheckpointRoundTripV24` — v24 roundtrip конфига/весов/forward,
  version=24.

Также обновлены:
- `ExistingPresetsStayNeutral` — проверка дефолтов всех новых полей и
  отсутствия `"ple_ngram="` в `to_string()` у 25 существующих пресетов;
- `CheckpointRoundTripV24AndOldV22` — сдвиг конца v24-конфига (+68 байт),
  вырезание 96 байт v24-полей для v22;
- `tests/test_train.cpp` — `v24_fields = 96`.
Старые golden-тесты Qwen4-core (13) и этапа 2 HC остались бит-в-бит
проходящими.

## 6. Сборки, тесты, smoke

- **Clean Debug** (`out\build\msvc`, clean 93 файла → `llm_tests`, лог
  `out\build\qwen4_ple_dbg_clean_build.log`):
  - `llm_tests Qwen4`: **19 OK, 0 fail** (`qwen4_ple_dbg_test_qwen4_clean.log`);
  - `llm_tests Model`: **44 OK, 0 fail** (`qwen4_ple_dbg_test_model_clean.log`);
  - `llm_tests Train`: **44 OK, 0 fail** (`qwen4_ple_dbg_test_train_clean.log`).
- **Clean Release AVX2** (`out\build\msvc-release-avx2`, clean 95 файлов →
  `llm_tests train`, лог `out\build\qwen4_ple_rel_clean_build.log`):
  - `llm_tests Qwen4`: **19 OK, 0 fail** (`qwen4_ple_rel_test_qwen4.log`);
  - `llm_tests Model`: **44 OK, 0 fail** (`qwen4_ple_rel_test_model.log`);
  - `llm_tests Train`: **44 OK, 0 fail** (`qwen4_ple_rel_test_train.log`).
- **Smoke 2 шага** (Release AVX2, полный Qwen4-конфиг: ядро + HC + PLE через
  override `qwen35`, финальный пресет `qwen4` не регистрировался):
  ```
  out\build\msvc-release-avx2\train.exe data\tinyshakespeare.txt
  data\shakespeare-1024.bpe
  "qwen35:norm=gemma_rmsnorm,tie_embeddings=false,
   linear_num_value_heads=4,linear_output_gate=sigmoid,
   n_routed_experts=4,top_k_experts=2,n_shared_experts=1,
   moe_ffn_hidden=24,shared_expert_hidden=24,
   moe_shared_sigmoid_gate=true,moe_norm_topk_prob=true,
   moe_aux_loss_global=true,moe_aux_loss_coef=0.001,
   hc_count=4,hc_lowrank=8,ple_layer_ids=2,ngram_size=3,
   heads_per_ngram=2,ple_embed_dim=8,ngram_vocab_size_base=11,
   ngram_vocab_divisor=16,ple_conv_kernel_size=4,ple_seed=1234,
   ple_eos_token_id=257"
  2 2 0.0 1234 out\build\qwen4_ple_smoke.llmw
  ```
  - `exit=0`; лог `out\build\qwen4_ple_smoke.log`, метрики
    `out\build\qwen4_ple_smoke.llmw.metrics.json`.
  - Модель: `ple_ngram=3x2/dim8/base11/k4/eos257@2`,
    `d_model=64`, `hc=4/lr8`, params `total=361480`, `trainable=361480`
    ([этап 2 smoke: 357000; +4480 PLE: 128 таблица + 2048 key + 512 value +
    768 нормы + 1024 conv]).
  - Потери: начало `6.9478` → конец шага 2 `6.9489`, validation loss
    `6.9318`, все 4 слоя диагностируются, чекпоинт/истории записаны.

## 7. Изменённые/добавленные файлы

- `src/nn/config.h`, `src/nn/config.cpp` — PLE-поля, хелперы простых/
  splitmix64/офсетов/padded, `validate()`, `parameter_count()`, `to_string()`,
  `operator==`, override-парсер.
- `src/nn/model.h`, `src/nn/model.cpp` — `Qwen4Ple`, `grouped_rms_norm_one_plus_w`,
  PLE-хук в `Block::forward` до attention-HC, `collect`/`freeze`,
  `Model::forward` передаёт `ids`.
- `src/nn/kv_cache.h`, `src/nn/kv_cache.cpp` — PLE conv/токен-состояние и
  методы доступа, сброс.
- `src/ops/conv1d.h`, `src/ops/conv1d.cpp`, `src/autograd/nn.h`,
  `src/autograd/nn.cpp` — dilation в causal depthwise conv1d + SiLU.
- `src/ops/elementwise.h`, `src/ops/elementwise.cpp`, `src/autograd/ops.h`,
  `src/autograd/ops.cpp` — `absolute`, `sign`, `clamp_min` (forward/backward).
- `src/serialize/checkpoint.cpp` — v24: +68 байт PLE-полей.
- `tests/test_qwen4.cpp`, `tests/test_train.cpp` — golden PLE + тесты,
  обновление v24/v22 фикстур.
- `results/tessera_progress/qwen4_impl/qwen4_ple_golden.py`,
  `golden_ple_output.json`, `phase3_ple.md`.
- Логи сборок/тестов/smoke — `out\build\qwen4_ple_*` (не отслеживаются git).
- Не тронуты: `results/reference_5seeds/`, `PLAN.md`, `README.md`,
  `summary.md`, `IDEAS.md`; коммитов не делал, ветка `arch/qwen4`.

## 8. Рекомендации для пресета `qwen4` (~1.5M, этап 4)

База этапа 2 (qwen35-размерности smoke: `d_model=64`, 4 слоя, `hc=4/lr8`,
MoE 4/top2/shared1 h=24, `linear_num_value_heads=4`, gemma RMSNorm,
untied) даёт **357 000** параметров. Один PLE-слой (`ple_layer_ids=2`,
1-based слой 1 — GDN) с HF-пропорциями `ngram_size=3`,
`heads_per_ngram=8` (16 голов) и `ple_embed_dim=64` (head_dim=4):
не-табличная часть `64*256 + 64*64 + 3*256 + 256*4 = 22 272`; таблица
`padded_vocab * 4`. Варианты по `ngram_vocab_size_base` при divisor 512:

| base | total_vocab (16 простых) | padded | таблица | всего параметров |
|---|---|---|---|---|
| 10000 | 161 278 | 161 280 | 645 120 | 1 024 392 |
| 17000 | 273 174 | 273 408 | 1 093 632 | 1 472 904 |
| 17500 | 281 460 | 281 600 | 1 126 400 | **1 505 672** |
| 18000 | 289 350 | 289 792 | 1 159 168 | 1 538 440 |

Рекомендация для этапа 4: `ple_layer_ids=2`, `ngram_size=3`,
`heads_per_ngram=8`, `ple_embed_dim=64`, `ngram_vocab_size_base=17500`
(≈1.506M, чуть выше паритета 1.536M; при желании ровно ~1.535M — base=18000
или подобрать `ngram_vocab_divisor`), `ple_conv_kernel_size=4`,
`ple_seed=1234`, `ple_eos_token_id=257` (BPE EOS), `hc_count=4`,
`hc_lowrank=8`. Если хочется строго HF-дефолты `heads_per_ngram=8` оставить,
этот вариант их сохраняет; таблица ~1.13M параметров (75% бюджета PLE) —
именно n-граммная таблица является основным рычагом бюджета.
