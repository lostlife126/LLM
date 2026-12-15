#include "serialize/checkpoint.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

#include "core/check.h"
#include "core/int8.h"

namespace llm {
namespace serialize {
namespace {

const uint32_t kMagic = 0x574d4c4cu;  // "LLMW" в little-endian
// Квантованный чекпоинт: тот же заголовок и та же конфигурация, но матрицы
// хранятся квантованными, а не float. Отдельная метка, чтобы загрузка не
// принимала один формат за другой: float-загрузчик, встретив квантованную
// запись, прочитал бы байты значений как числа с плавающей точкой.
const uint32_t kQuantizedMagic = 0x514d4c4cu;  // "LLMQ" в little-endian
const uint32_t kVersion = 36;  // 2 — развилки, 3 — QK-норма и z-loss,
                               // 4 — дропаут, 5 — частичный поворот,
                               // 6 — нулевой центр веса нормировки,
                               // 7 — вентиль на выходе внимания,
                               // 8 — период полного внимания,
                               // 9 — размерности линейного внимания,
                               // 10 — самостоятельная размерность головы,
                               // 11 — свободные члены у проекций q, k, v,
                               // 12 — скользящее окно внимания,
                               // 13 — разреженный FFN,
                               // 14 — растяжение позиций,
                               // 15 — период полного внимания при окне,
                               // 16 — сэндвич-нормировка,
                               // 17 — мягкие пределы логитов,
                               // 18 — стоки внимания,
                               // 19 — GeGLU, множитель эмбеддингов,
                               // масштаб внимания, локальное основание RoPE,
                               // 20 — роутер на сигмоидах, плотные первые слои,
                               // 21 — внимание со скрытым представлением,
                               // 22 — предсказание нескольких токенов,
                               // 23 — оценка группы экспертов по максимуму,
                               // 24 — разреженное внимание DSA,
                               // 25 — двойное чанковое внимание DCA,
                               // 26 — многомерный поворот M-RoPE,
                               // 27 — вес потери индексатора DSA,
                               // 28 — таблица делителей частоты (rope_freqs),
                               // 29 — RG-LRU и свободные члены выходной
                               // проекции и FFN (RecurrentGemma),
                               // 30 — Gemma 3n (AltUp, LAuReL, вход по слоям,
                               // общий KV, разреженность активации),
                               // 31 — двунаправленное внимание (энкодер),
                               // 32 — перекрёстное внимание декодера,
                               // 33 — слитое внимание, окно энкодера
                               // T5Gemma 2, строка eoi,
                               // 34 — Gemma 4: вход по слою внутри слоя,
                               // скаляр слоя, глобальные слои иной формы,
                               // 35 — разреженный слой Gemma 4,
                               // 36 — блоки изображения Gemma 4

// Метка представления чисел. Если файл читают на машине с другим порядком
// байтов или другим форматом float, эти два значения не совпадут, и загрузка
// откажется вместо того, чтобы выдать правдоподобный мусор.
const uint32_t kEndianMarker = 0x01020304u;
const float kFloatMarker = 1.5f;

template <typename T>
void write_pod(std::ofstream* file, const T& value) {
  file->write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::ifstream* file, const std::string& path) {
  T value;
  file->read(reinterpret_cast<char*>(&value), sizeof(T));
  LLM_CHECK_MSG(file->good(), "файл " << path << " оборвался при чтении");
  return value;
}

void write_string(std::ofstream* file, const std::string& text) {
  write_pod<uint32_t>(file, static_cast<uint32_t>(text.size()));
  file->write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string read_string(std::ifstream* file, const std::string& path) {
  const uint32_t length = read_pod<uint32_t>(file, path);
  LLM_CHECK_MSG(length < (1u << 20), "неправдоподобная длина имени в " << path);
  std::string text(length, '\0');
  file->read(&text[0], static_cast<std::streamsize>(length));
  LLM_CHECK_MSG(file->good(), "файл " << path << " оборвался при чтении имени");
  return text;
}

// Развилка архитектуры, прочитанная из файла. Предел проверяется здесь, а не
// там, где развилка понадобится: дальше выбор делается сравнением с одним
// значением («это LayerNorm?»), и незнакомый байт молча означал бы другую
// ветвь. Чекпоинт с испорченным байтом загрузился бы и считал бы не то, что в
// нём записано, — ровно тот случай, ради которого в заголовке стоят метки
// порядка байтов и формата float.
uint8_t read_choice(std::ifstream* file, const std::string& path,
                    const char* what, uint8_t limit) {
  const uint8_t value = read_pod<uint8_t>(file, path);
  LLM_CHECK_MSG(value < limit, "в чекпоинте "
                                   << path << " развилка " << what << " равна "
                                   << static_cast<int>(value)
                                   << ", а известны значения от 0 до "
                                   << static_cast<int>(limit - 1));
  return value;
}

void write_config(std::ofstream* file, const nn::ModelConfig& config) {
  write_pod<int64_t>(file, config.vocab_size);
  write_pod<int64_t>(file, config.d_model);
  write_pod<int64_t>(file, config.n_layers);
  write_pod<int64_t>(file, config.n_heads);
  write_pod<int64_t>(file, config.n_kv_heads);
  write_pod<int64_t>(file, config.max_seq_len);
  write_pod<int64_t>(file, config.ffn_hidden);
  write_pod<float>(file, config.rope_theta);
  write_pod<float>(file, config.norm_eps);
  write_pod<float>(file, config.init_std);
  write_pod<uint8_t>(file, config.tie_embeddings ? 1 : 0);
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.norm));
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.position));
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.ffn));
  write_pod<uint8_t>(file, config.post_norm ? 1 : 0);
  write_pod<uint8_t>(file, config.qk_norm ? 1 : 0);
  write_pod<float>(file, config.z_loss_coef);
  write_pod<float>(file, config.dropout);
  write_pod<int64_t>(file, config.rope_rotary_dim);
  write_pod<uint8_t>(file, config.zero_centered_norm ? 1 : 0);
  write_pod<uint8_t>(file, config.attention_output_gate ? 1 : 0);
  write_pod<int64_t>(file, config.full_attention_period);
  write_pod<int64_t>(file, config.linear_key_heads);
  write_pod<int64_t>(file, config.linear_value_heads);
  write_pod<int64_t>(file, config.linear_key_head_dim);
  write_pod<int64_t>(file, config.linear_value_head_dim);
  write_pod<int64_t>(file, config.linear_conv_kernel);
  write_pod<int64_t>(file, config.attention_head_dim);
  write_pod<uint8_t>(file, config.attention_qkv_bias ? 1 : 0);
  write_pod<int64_t>(file, config.sliding_window);
  write_pod<int64_t>(file, config.full_attention_layers);
  write_pod<int64_t>(file, config.moe_experts);
  write_pod<int64_t>(file, config.moe_experts_per_token);
  write_pod<int64_t>(file, config.moe_hidden);
  write_pod<int64_t>(file, config.moe_shared_hidden);
  write_pod<int64_t>(file, config.moe_period);
  write_pod<uint8_t>(file, config.moe_normalize_weights ? 1 : 0);
  write_pod<float>(file, config.moe_balance_coef);
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.rope_scaling));
  write_pod<float>(file, config.rope_scaling_factor);
  write_pod<int64_t>(file, config.rope_original_max_position);
  write_pod<float>(file, config.rope_beta_fast);
  write_pod<float>(file, config.rope_beta_slow);
  write_pod<float>(file, config.rope_attention_factor);
  write_pod<float>(file, config.rope_low_freq_factor);
  write_pod<float>(file, config.rope_high_freq_factor);
  write_pod<int64_t>(file, config.sliding_window_period);
  write_pod<uint8_t>(file, config.sandwich_norm ? 1 : 0);
  write_pod<float>(file, config.attn_logit_softcap);
  write_pod<float>(file, config.final_logit_softcap);
  write_pod<uint8_t>(file, config.attention_sinks ? 1 : 0);
  write_pod<uint8_t>(file, config.scale_embeddings ? 1 : 0);
  write_pod<float>(file, config.query_pre_attn_scalar);
  write_pod<float>(file, config.rope_local_theta);
  write_pod<int64_t>(file, config.moe_first_dense);
  write_pod<uint8_t>(file, config.moe_sigmoid_router ? 1 : 0);
  write_pod<int64_t>(file, config.moe_groups);
  write_pod<int64_t>(file, config.moe_top_groups);
  write_pod<float>(file, config.moe_routed_scale);
  write_pod<float>(file, config.moe_bias_rate);
  write_pod<uint8_t>(file, config.moe_shared_gate ? 1 : 0);
  write_pod<int64_t>(file, config.mla_kv_rank);
  write_pod<int64_t>(file, config.mla_q_rank);
  write_pod<int64_t>(file, config.mla_nope_dim);
  write_pod<int64_t>(file, config.mla_rope_dim);
  write_pod<int64_t>(file, config.mla_value_dim);
  write_pod<float>(file, config.mla_score_multiplier);
  write_pod<int64_t>(file, config.mtp_depth);
  write_pod<float>(file, config.mtp_loss_coef);
  write_pod<uint8_t>(file, config.moe_group_score_max ? 1 : 0);
  write_pod<int64_t>(file, config.dsa_topk);
  write_pod<int64_t>(file, config.dsa_heads);
  write_pod<int64_t>(file, config.dsa_head_dim);
  write_pod<int64_t>(file, config.dca_chunk_size);
  write_pod<int64_t>(file, config.dca_local_size);
  write_pod<int64_t>(file, config.mrope_time);
  write_pod<int64_t>(file, config.mrope_height);
  write_pod<int64_t>(file, config.mrope_width);
  write_pod<uint8_t>(file, config.mrope_interleaved ? 1 : 0);
  write_pod<float>(file, config.dsa_loss_coef);
  write_pod<uint64_t>(file, config.rope_divisors.size());
  for (std::size_t i = 0; i < config.rope_divisors.size(); ++i) {
    write_pod<double>(file, config.rope_divisors[i]);
  }
  write_pod<uint8_t>(file, static_cast<uint8_t>(config.linear_kind));
  write_pod<int64_t>(file, config.lru_width);
  write_pod<uint8_t>(file, config.attention_out_bias ? 1 : 0);
  write_pod<uint8_t>(file, config.ffn_bias ? 1 : 0);
  write_pod<uint8_t>(file, config.embedding_multiplier_bf16 ? 1 : 0);
  write_pod<int64_t>(file, config.altup_inputs);
  write_pod<uint8_t>(file, config.altup_correct_scale ? 1 : 0);
  write_pod<int64_t>(file, config.laurel_rank);
  write_pod<int64_t>(file, config.per_layer_dim);
  write_pod<int64_t>(file, config.per_layer_vocab);
  write_pod<int64_t>(file, config.kv_shared_layers);
  write_pod<uint8_t>(file, config.value_norm ? 1 : 0);
  write_pod<uint64_t>(file, config.ffn_hidden_layers.size());
  for (std::size_t i = 0; i < config.ffn_hidden_layers.size(); ++i) {
    write_pod<int64_t>(file, config.ffn_hidden_layers[i]);
  }
  write_pod<uint64_t>(file, config.activation_sparsity.size());
  for (std::size_t i = 0; i < config.activation_sparsity.size(); ++i) {
    write_pod<float>(file, config.activation_sparsity[i]);
  }
  write_pod<uint8_t>(file, config.bidirectional_attention ? 1 : 0);
  write_pod<int64_t>(file, config.cross_attention_width);
  write_pod<uint8_t>(file, config.cross_merged ? 1 : 0);
  write_pod<uint8_t>(file, config.bidirectional_extra_right ? 1 : 0);
  write_pod<int64_t>(file, config.eoi_token);
  write_pod<uint8_t>(file, config.ple_residual ? 1 : 0);
  write_pod<uint8_t>(file, config.layer_scalar ? 1 : 0);
  write_pod<uint8_t>(file, config.attention_k_eq_v ? 1 : 0);
  write_pod<int64_t>(file, config.global_head_dim);
  write_pod<int64_t>(file, config.global_kv_heads);
  write_pod<float>(file, config.rope_global_fraction);
  write_pod<uint8_t>(file, config.moe_gemma4 ? 1 : 0);
  write_pod<uint8_t>(file, config.vision_blocks_windowed ? 1 : 0);
}

// Версия 1 не знала про архитектурные развилки. Их значения по умолчанию —
// ровно те, с которыми она и писалась (RMSNorm, pre-norm, RoPE, SwiGLU),
// поэтому старые чекпоинты читаются без потерь, и переобучать модель из-за
// смены формата не нужно.
nn::ModelConfig read_config_body(std::ifstream* file, const std::string& path,
                                 uint32_t version) {
  nn::ModelConfig config;
  config.vocab_size = read_pod<int64_t>(file, path);
  config.d_model = read_pod<int64_t>(file, path);
  config.n_layers = read_pod<int64_t>(file, path);
  config.n_heads = read_pod<int64_t>(file, path);
  config.n_kv_heads = read_pod<int64_t>(file, path);
  config.max_seq_len = read_pod<int64_t>(file, path);
  config.ffn_hidden = read_pod<int64_t>(file, path);
  config.rope_theta = read_pod<float>(file, path);
  config.norm_eps = read_pod<float>(file, path);
  config.init_std = read_pod<float>(file, path);
  config.tie_embeddings = read_pod<uint8_t>(file, path) != 0;
  if (version >= 2) {
    config.norm =
        static_cast<nn::NormKind>(read_choice(file, path, "нормировки", 2));
    config.position =
        static_cast<nn::PositionKind>(read_choice(file, path, "позиций", 3));
    config.ffn = static_cast<nn::FfnKind>(read_choice(file, path, "FFN", 3));
    config.post_norm = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 3) {
    config.qk_norm = read_pod<uint8_t>(file, path) != 0;
    config.z_loss_coef = read_pod<float>(file, path);
  }
  if (version >= 4) {
    // Дропаут на веса не влияет вовсе — он существует только при обучении, —
    // поэтому старые чекпоинты читаются с нулём и остаются правильными.
    config.dropout = read_pod<float>(file, path);
  }
  if (version >= 5) {
    // Ноль — это «вся голова», то есть ровно то поведение, с которым писались
    // все предыдущие версии. Поэтому старые чекпоинты читаются правильно без
    // всяких оговорок, а не «почти правильно».
    config.rope_rotary_dim = read_pod<int64_t>(file, path);
  }
  if (version >= 6) {
    // Ложь — обычный вес от единицы, то есть опять-таки ровно то, с чем
    // писались все предыдущие версии.
    config.zero_centered_norm = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 7) {
    // Ложь — внимание без вентиля, то есть прежнее поведение. Здесь это
    // особенно существенно: признак меняет ФОРМУ проекции запросов, и чекпоинт
    // без него несовместим с моделью, у которой он включён. Несовместимость
    // поймает сравнение конфигураций, а не чтение весов.
    config.attention_output_gate = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 8) {
    // Ноль — все слои обычного внимания, то есть прежнее поведение.
    config.full_attention_period = read_pod<int64_t>(file, path);
  }
  if (version >= 9) {
    // Нули означают «взять из полей обычного внимания», то есть прежнее
    // поведение: у модели без линейных слоёв эти поля ни на что не влияют.
    config.linear_key_heads = read_pod<int64_t>(file, path);
    config.linear_value_heads = read_pod<int64_t>(file, path);
    config.linear_key_head_dim = read_pod<int64_t>(file, path);
    config.linear_value_head_dim = read_pod<int64_t>(file, path);
    config.linear_conv_kernel = read_pod<int64_t>(file, path);
  }
  if (version >= 10) {
    // Ноль — выводить делением, то есть прежнее поведение.
    config.attention_head_dim = read_pod<int64_t>(file, path);
  }
  if (version >= 11) {
    // Ложь — проекции без свободных членов, то есть прежнее поведение. Сами
    // векторы идут общим списком весов по именам, и отдельной правки чтения
    // весов не требуют.
    config.attention_qkv_bias = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 12) {
    // Нули — окна нет, то есть прежнее поведение.
    config.sliding_window = read_pod<int64_t>(file, path);
    config.full_attention_layers = read_pod<int64_t>(file, path);
  }
  if (version >= 13) {
    // Нули — экспертов нет, FFN плотный, то есть прежнее поведение. Проверка
    // согласованности остаётся за validate: при нулевом числе экспертов она
    // требует нулей и у остальных полей, и испорченный файл на этом
    // остановится, а не соберёт модель с экспертами нулевой ширины.
    config.moe_experts = read_pod<int64_t>(file, path);
    config.moe_experts_per_token = read_pod<int64_t>(file, path);
    config.moe_hidden = read_pod<int64_t>(file, path);
    config.moe_shared_hidden = read_pod<int64_t>(file, path);
    config.moe_period = read_pod<int64_t>(file, path);
    config.moe_normalize_weights = read_pod<uint8_t>(file, path) != 0;
    config.moe_balance_coef = read_pod<float>(file, path);
  }
  if (version >= 14) {
    // kNone и нули — растяжения нет, то есть прежнее поведение. Развилка
    // читается через read_choice: незнакомый байт означал бы приём, которого
    // мы не знаем, и молча считать его отсутствием растяжения нельзя.
    config.rope_scaling = static_cast<ops::RopeScaling>(
        read_choice(file, path, "растяжения позиций", 5));
    config.rope_scaling_factor = read_pod<float>(file, path);
    config.rope_original_max_position = read_pod<int64_t>(file, path);
    config.rope_beta_fast = read_pod<float>(file, path);
    config.rope_beta_slow = read_pod<float>(file, path);
    config.rope_attention_factor = read_pod<float>(file, path);
    config.rope_low_freq_factor = read_pod<float>(file, path);
    config.rope_high_freq_factor = read_pod<float>(file, path);
  }
  if (version >= 15) {
    // Ноль — действует схема «первые N слоёв полные», то есть прежнее
    // поведение.
    config.sliding_window_period = read_pod<int64_t>(file, path);
  }
  if (version >= 16) {
    // Ложь — обычное расположение нормировок, то есть прежнее поведение.
    // Здесь это особенно существенно: признак добавляет по две нормировки на
    // слой, и чекпоинт без них несовместим с моделью, у которой он включён.
    // Несовместимость поймает сравнение конфигураций, а не чтение весов.
    config.sandwich_norm = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 17) {
    // Ноль — пределов нет, то есть прежнее поведение. Новых параметров они не
    // добавляют, то есть веса совместимы в обе стороны; несовместимы ответы,
    // и это поймает сравнение конфигураций.
    config.attn_logit_softcap = read_pod<float>(file, path);
    config.final_logit_softcap = read_pod<float>(file, path);
  }
  if (version >= 18) {
    // Ложь — стоков нет, то есть прежнее поведение. Признак добавляет по
    // скаляру на голову в каждом слое внимания, и чекпоинт без них с моделью,
    // у которой они включены, несовместим по числу параметров. Поймает это
    // сравнение конфигураций, а не чтение весов.
    config.attention_sinks = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 19) {
    // Нули и ложь — прежнее поведение. Новых параметров эти три поля не
    // добавляют (GeGLU — тот же набор матриц, что у SwiGLU), то есть веса
    // совместимы; несовместимы ответы, и это поймает сравнение конфигураций.
    config.scale_embeddings = read_pod<uint8_t>(file, path) != 0;
    config.query_pre_attn_scalar = read_pod<float>(file, path);
    config.rope_local_theta = read_pod<float>(file, path);
  }
  if (version >= 20) {
    // Нули, ложь и единица множителя — прежнее поведение; вентиль общего
    // эксперта по умолчанию истинен. Сдвиг роутера добавляет параметры
    // (по числу на эксперта), и несовместимость поймает сравнение
    // конфигураций, а не чтение весов.
    config.moe_first_dense = read_pod<int64_t>(file, path);
    config.moe_sigmoid_router = read_pod<uint8_t>(file, path) != 0;
    config.moe_groups = read_pod<int64_t>(file, path);
    config.moe_top_groups = read_pod<int64_t>(file, path);
    config.moe_routed_scale = read_pod<float>(file, path);
    config.moe_bias_rate = read_pod<float>(file, path);
    config.moe_shared_gate = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 21) {
    // Нули и единица множителя — обычное внимание. MLA меняет ВЕСА слоя
    // внимания целиком, и чекпоинт без него с моделью, где оно включено,
    // несовместим; поймает это сравнение конфигураций.
    config.mla_kv_rank = read_pod<int64_t>(file, path);
    config.mla_q_rank = read_pod<int64_t>(file, path);
    config.mla_nope_dim = read_pod<int64_t>(file, path);
    config.mla_rope_dim = read_pod<int64_t>(file, path);
    config.mla_value_dim = read_pod<int64_t>(file, path);
    config.mla_score_multiplier = read_pod<float>(file, path);
  }
  if (version >= 22) {
    // Ноль — модулей нет, то есть прежняя модель. Модули MTP добавляют
    // параметры, и чекпоинт без них несовместим с моделью, где они включены;
    // поймает это сравнение конфигураций.
    config.mtp_depth = read_pod<int64_t>(file, path);
    config.mtp_loss_coef = read_pod<float>(file, path);
  }
  if (version >= 23) {
    // Ложь — сумма двух лучших, как было всегда; максимум меняет только
    // выбор экспертов, а не набор весов, поэтому чекпоинт без поля читается
    // как с ложью.
    config.moe_group_score_max = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 24) {
    // Нули — обычное внимание. Индексатор добавляет параметры, и чекпоинт без
    // них несовместим с моделью, где DSA включено; поймает это сравнение
    // конфигураций.
    config.dsa_topk = read_pod<int64_t>(file, path);
    config.dsa_heads = read_pod<int64_t>(file, path);
    config.dsa_head_dim = read_pod<int64_t>(file, path);
  }
  if (version >= 25) {
    // Нули — обычное внимание. DCA не добавляет параметров, но меняет ответы,
    // и поймает расхождение сравнение конфигураций.
    config.dca_chunk_size = read_pod<int64_t>(file, path);
    config.dca_local_size = read_pod<int64_t>(file, path);
  }
  if (version >= 26) {
    // Нули — обычный поворот. M-RoPE не добавляет параметров, но меняет ответы
    // на токенах с разведёнными осями; расхождение поймает сравнение
    // конфигураций.
    config.mrope_time = read_pod<int64_t>(file, path);
    config.mrope_height = read_pod<int64_t>(file, path);
    config.mrope_width = read_pod<int64_t>(file, path);
    config.mrope_interleaved = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 27) {
    // Ноль — индексатор не учится. Коэффициент меняет веса, которые считаются
    // обучаемыми, и вместе с ним сравнивается конфигурация.
    config.dsa_loss_coef = read_pod<float>(file, path);
  }
  if (version >= 28) {
    // Пусто — таблицы делителей нет, то есть прежнее поведение. Число
    // ограничено: оно приходит из файла, а память под него выделяется здесь.
    const uint64_t count = read_pod<uint64_t>(file, path);
    LLM_CHECK_MSG(count <= (1u << 20),
                  "файл " << path << ": " << count
                          << " делителей частоты — не похоже на чекпоинт");
    for (uint64_t i = 0; i < count; ++i) {
      config.rope_divisors.push_back(read_pod<double>(file, path));
    }
  }
  if (version >= 29) {
    config.linear_kind = static_cast<nn::LinearKind>(
        read_choice(file, path, "вида линейных слоёв", 2));
    config.lru_width = read_pod<int64_t>(file, path);
    config.attention_out_bias = read_pod<uint8_t>(file, path) != 0;
    config.ffn_bias = read_pod<uint8_t>(file, path) != 0;
    config.embedding_multiplier_bf16 = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 30) {
    config.altup_inputs = read_pod<int64_t>(file, path);
    config.altup_correct_scale = read_pod<uint8_t>(file, path) != 0;
    config.laurel_rank = read_pod<int64_t>(file, path);
    config.per_layer_dim = read_pod<int64_t>(file, path);
    config.per_layer_vocab = read_pod<int64_t>(file, path);
    config.kv_shared_layers = read_pod<int64_t>(file, path);
    config.value_norm = read_pod<uint8_t>(file, path) != 0;
    // Длины списков приходят из файла, а память под них выделяется здесь:
    // предел — число слоёв, которого у настоящей модели не бывает больше.
    const uint64_t widths = read_pod<uint64_t>(file, path);
    LLM_CHECK_MSG(widths <= (1u << 16),
                  "файл " << path << ": " << widths
                          << " ширин FFN по слоям — не похоже на чекпоинт");
    for (uint64_t i = 0; i < widths; ++i) {
      config.ffn_hidden_layers.push_back(read_pod<int64_t>(file, path));
    }
    const uint64_t sparsity = read_pod<uint64_t>(file, path);
    LLM_CHECK_MSG(sparsity <= (1u << 16),
                  "файл " << path << ": " << sparsity
                          << " долей разреженности — не похоже на чекпоинт");
    for (uint64_t i = 0; i < sparsity; ++i) {
      config.activation_sparsity.push_back(read_pod<float>(file, path));
    }
  }
  if (version >= 31) {
    config.bidirectional_attention = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 32) {
    config.cross_attention_width = read_pod<int64_t>(file, path);
  }
  if (version >= 33) {
    config.cross_merged = read_pod<uint8_t>(file, path) != 0;
    config.bidirectional_extra_right = read_pod<uint8_t>(file, path) != 0;
    config.eoi_token = read_pod<int64_t>(file, path);
  }
  if (version >= 34) {
    config.ple_residual = read_pod<uint8_t>(file, path) != 0;
    config.layer_scalar = read_pod<uint8_t>(file, path) != 0;
    config.attention_k_eq_v = read_pod<uint8_t>(file, path) != 0;
    config.global_head_dim = read_pod<int64_t>(file, path);
    config.global_kv_heads = read_pod<int64_t>(file, path);
    config.rope_global_fraction = read_pod<float>(file, path);
  }
  if (version >= 35) {
    config.moe_gemma4 = read_pod<uint8_t>(file, path) != 0;
  }
  if (version >= 36) {
    config.vision_blocks_windowed = read_pod<uint8_t>(file, path) != 0;
  }
  config.validate();
  return config;
}

// Возвращает версию формата: она нужна дальше, чтобы решить, есть ли в файле
// поля архитектурных развилок.
uint32_t read_header(std::ifstream* file, const std::string& path,
                     bool* quantized) {
  const uint32_t magic = read_pod<uint32_t>(file, path);
  LLM_CHECK_MSG(magic == kMagic || magic == kQuantizedMagic,
                "файл " << path << " не является чекпоинтом");
  *quantized = magic == kQuantizedMagic;
  const uint32_t version = read_pod<uint32_t>(file, path);
  LLM_CHECK_MSG(version >= 1 && version <= kVersion,
                "версия чекпоинта "
                    << version
                    << " не поддержана: эта сборка читает версии с 1 по "
                    << kVersion);
  LLM_CHECK_MSG(read_pod<uint32_t>(file, path) == kEndianMarker,
                "чекпоинт " << path << " записан с другим порядком байтов");
  LLM_CHECK_MSG(read_pod<float>(file, path) == kFloatMarker,
                "чекпоинт " << path << " записан с другим форматом float");
  return version;
}

}  // namespace

void save_checkpoint(const std::string& path, nn::Model* model, int64_t step) {
  LLM_CHECK(model != nullptr);
  std::ofstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть для записи: " << path);

  write_pod<uint32_t>(&file, kMagic);
  write_pod<uint32_t>(&file, kVersion);
  write_pod<uint32_t>(&file, kEndianMarker);
  write_pod<float>(&file, kFloatMarker);
  write_config(&file, model->config());
  write_pod<int64_t>(&file, step);

  const std::vector<nn::NamedParameter> parameters = model->parameters();
  write_pod<uint32_t>(&file, static_cast<uint32_t>(parameters.size()));

  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const Tensor& value = parameters[i].value->value();
    LLM_CHECK(value.is_contiguous());
    write_string(&file, parameters[i].name);
    write_pod<uint32_t>(&file, static_cast<uint32_t>(value.rank()));
    for (int axis = 0; axis < value.rank(); ++axis) {
      write_pod<int64_t>(&file, value.dim(axis));
    }
    file.write(reinterpret_cast<const char*>(value.data()),
               static_cast<std::streamsize>(value.numel() * sizeof(float)));
  }
  LLM_CHECK_MSG(file.good(), "ошибка записи в " << path);
}

nn::ModelConfig read_config(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть: " << path);
  bool quantized = false;
  const uint32_t version = read_header(&file, path, &quantized);
  return read_config_body(&file, path, version);
}

namespace {

// Читает запись float-тензора в слот. Слот либо float (читается прямо в его
// тензор), либо квантованная матрица (читается во временный float-тензор,
// квантуется и освобождается: float-копия живёт ровно столько, сколько
// занимает одна эта матрица, а не вся модель).
void read_float_entry(std::ifstream* file, const std::string& path,
                      const nn::NamedParameter& slot, const std::string& name) {
  const bool quantized = slot.is_quantized();
  const uint32_t expected_rank =
      quantized ? 2u : static_cast<uint32_t>(slot.value->value().rank());
  const uint32_t rank = read_pod<uint32_t>(file, path);
  LLM_CHECK_MSG(rank == expected_rank,
                "у параметра " << name << " в файле ранг " << rank);
  std::vector<int64_t> sizes(rank, 0);
  for (uint32_t axis = 0; axis < rank; ++axis) {
    sizes[axis] = read_pod<int64_t>(file, path);
    // У квантованного слота-матрицы оси (глубина, ширина); у слота-таблицы
    // (rows) источник приходит построчно, то есть (ширина, глубина).
    const int64_t expected =
        quantized ? ((axis == 0) == !slot.rows ? slot.depth : slot.width)
                  : slot.value->value().dim(static_cast<int>(axis));
    LLM_CHECK_MSG(sizes[axis] == expected,
                  "у параметра " << name << " разошлась ось " << axis);
  }

  if (quantized && slot.rows) {
    // Таблица идёт построчно (словарь, d_model) — ровно так, как лежит в файле,
    // поэтому читается порциями и квантуется на лету: float-копия живёт лишь
    // одну порцию, а не всю таблицу. Матрицы (вход, выход) так не читаются:
    // их строка файла — это строка ГЛУБИНЫ, а не столбец хранилища, и порция
    // потребовала бы транспонирования; они остаются целиком (см. README).
    nn::begin_weight_rows(slot);
    const int64_t step = nn::weight_rows_per_chunk(slot);
    for (int64_t first = 0; first < slot.width; first += step) {
      const int64_t count = std::min(step, slot.width - first);
      Tensor chunk = Tensor::uninitialized(Shape({count, slot.depth}));
      file->read(reinterpret_cast<char*>(chunk.data()),
                 static_cast<std::streamsize>(chunk.numel() * sizeof(float)));
      LLM_CHECK_MSG(file->good(),
                    "файл " << path << " оборвался на параметре " << name);
      nn::assign_weight_rows(slot, first, chunk, name);
    }
    return;
  }

  if (quantized) {
    Tensor matrix = Tensor::uninitialized(Shape({sizes[0], sizes[1]}));
    file->read(reinterpret_cast<char*>(matrix.data()),
               static_cast<std::streamsize>(matrix.numel() * sizeof(float)));
    LLM_CHECK_MSG(file->good(),
                  "файл " << path << " оборвался на параметре " << name);
    nn::assign_weight(slot, matrix, name);
    return;
  }

  // Та же проверка, что и при записи. Читается сплошной кусок длиной в numel,
  // и для разреженного вида это означало бы запись мимо: часть значений легла
  // бы в чужие ячейки, а часть весов осталась бы прежней. Молча — формы-то
  // совпали.
  Tensor& value = slot.value->value();
  LLM_CHECK_MSG(value.is_contiguous(),
                "параметр " << name << " лежит не сплошным куском");
  file->read(reinterpret_cast<char*>(value.data()),
             static_cast<std::streamsize>(value.numel() * sizeof(float)));
  LLM_CHECK_MSG(file->good(),
                "файл " << path << " оборвался на параметре " << name);
}

// Читает запись уже квантованной матрицы прямо в хранилище слота, без
// промежуточного float: значения и масштабы ложатся туда, где будут жить.
void read_quantized_entry(std::ifstream* file, const std::string& path,
                          const nn::NamedParameter& slot,
                          const std::string& name) {
  const int64_t depth = read_pod<int64_t>(file, path);
  const int64_t width = read_pod<int64_t>(file, path);
  LLM_CHECK_MSG(depth == slot.depth && width == slot.width,
                "у параметра " << name << " в файле матрица " << depth << " x "
                               << width << ", а слоту нужна " << slot.depth
                               << " x " << slot.width);
  Int8Weights& target = *slot.quantized;
  target.depth = depth;
  target.width = width;
  target.values.assign(static_cast<std::size_t>(depth * width), 0);
  target.scales.assign(static_cast<std::size_t>(width * quant_blocks(depth)),
                       0.0f);
  file->read(reinterpret_cast<char*>(target.values.data()),
             static_cast<std::streamsize>(target.values.size()));
  file->read(
      reinterpret_cast<char*>(target.scales.data()),
      static_cast<std::streamsize>(target.scales.size() * sizeof(float)));
  LLM_CHECK_MSG(file->good(),
                "файл " << path << " оборвался на параметре " << name);
}

}  // namespace

int64_t load_checkpoint(const std::string& path, nn::Model* model) {
  LLM_CHECK(model != nullptr);
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть: " << path);

  bool quantized = false;
  const uint32_t version = read_header(&file, path, &quantized);
  const nn::ModelConfig stored = read_config_body(&file, path, version);
  const nn::ModelConfig& current = model->config();
  // Сравнение по всем полям, а не по to_string(): та показывает только форму
  // модели, а веса несовместимы и при расхождении в theta для RoPE или в
  // epsilon нормировки, когда форма совпадает.
  LLM_CHECK_MSG(stored == current,
                "чекпоинт описывает другую модель:\n  в файле: "
                    << stored.to_string()
                    << "\n  в памяти: " << current.to_string());

  // Квантованный файл читается ТОЛЬКО в модель без float-весов. В обычную он
  // не загрузится не потому, что нельзя — а потому, что результат был бы
  // обманом: float-вес, восстановленный из восьми разрядов, выглядел бы
  // исходным, и по нему можно было бы начать обучение, не заметив потери.
  // Float-файл в такую модель читается (матрицы квантуются на лету, как при
  // импорте), а квантованный — нет: он в восьми разрядах, и класть его в
  // четыре значило бы молча терять точность второй раз.
  LLM_CHECK_MSG(!quantized || !model->weights_four_bit(),
                "файл " << path
                        << " — квантованный чекпоинт в восьми разрядах, а "
                           "модель в четырёх (WeightStorage::kInt4Only): "
                           "читать его в неё нельзя. Файл Q4_0 читается в неё "
                           "прямо из GGUF, float-чекпоинт — через float");
  LLM_CHECK_MSG(!quantized || model->weights_quantized_only(),
                "файл " << path
                        << " — квантованный чекпоинт, а модель в памяти "
                           "обычная: float-весов из него не получить. "
                           "Создайте модель с WeightStorage::kInt8Only");

  const int64_t step = read_pod<int64_t>(&file, path);
  if (quantized) {
    // Размер блока — часть формата: масштаб относится к блоку из стольких
    // весов, и файл, записанный с другим размером, при чтении по нашему дал бы
    // связные числа и неверные ответы.
    const int32_t block = read_pod<int32_t>(&file, path);
    LLM_CHECK_MSG(block == static_cast<int32_t>(kQuantBlock),
                  "файл " << path << " записан с блоком квантования " << block
                          << ", а эта сборка читает " << kQuantBlock);
  }
  const uint32_t count = read_pod<uint32_t>(&file, path);

  // Слоты, а не parameters(): у модели kInt8Only float-весов нет, и часть
  // слотов — квантованные матрицы, которые принимают тензор и квантуют его на
  // лету. Для обычной модели слоты и параметры — одно и то же.
  std::vector<nn::NamedParameter> parameters = model->weight_slots();
  LLM_CHECK_MSG(count == parameters.size(),
                "в чекпоинте " << count << " тензоров, а модели нужно "
                               << parameters.size());

  for (uint32_t i = 0; i < count; ++i) {
    const std::string name = read_string(&file, path);
    LLM_CHECK_MSG(name == parameters[i].name,
                  "порядок параметров разошёлся: в файле '"
                      << name << "', ожидался '" << parameters[i].name << "'");
    const nn::NamedParameter& slot = parameters[i];

    if (!quantized) {
      read_float_entry(&file, path, slot, name);
      continue;
    }
    // Квантованный файл: перед каждой записью байт вида, и он обязан совпасть
    // с видом слота. Расхождение — другая модель или другой список квантуемых
    // матриц, и молча читать нельзя: байты значений пошли бы как float.
    const uint8_t kind = read_pod<uint8_t>(&file, path);
    const bool slot_is_quantized = slot.is_quantized();
    LLM_CHECK_MSG(kind <= 1, "у параметра " << name
                                            << " неизвестный вид записи "
                                            << static_cast<int>(kind));
    LLM_CHECK_MSG(
        (kind == 1) == slot_is_quantized,
        "у параметра "
            << name << " в файле " << (kind == 1 ? "квантованная" : "float")
            << " запись, а слот "
            << (slot_is_quantized ? "квантованный" : "float")
            << (name == "token_embedding"
                    ? " (режим таблицы эмбеддингов не совпадает с файлом: "
                      "kInt8Only держит её float, kInt8WithTable — "
                      "квантованной)"
                    : ""));
    if (kind == 1) {
      read_quantized_entry(&file, path, slot, name);
    } else {
      read_float_entry(&file, path, slot, name);
    }
  }
  model->finish_loading();
  return step;
}

void save_quantized_checkpoint(const std::string& path, nn::Model* model,
                               int64_t step) {
  LLM_CHECK(model != nullptr);
  LLM_CHECK_MSG(!model->weights_four_bit(),
                "модель в четырёх разрядах (WeightStorage::kInt4Only): формат "
                "чекпоинта хранит матрицы в восьми разрядах, и записать её в "
                "него значило бы раздуть четыре разряда до восьми. Сохранять "
                "такую модель нечем: она читается из GGUF каждый раз");
  LLM_CHECK_MSG(model->weights_quantized_only(),
                "квантованный чекпоинт пишется из модели без float-весов "
                "(WeightStorage::kInt8Only): у обычной модели нет единого "
                "списка квантуемых матриц, а угадывать его здесь значило бы "
                "записать то, чего модель не считает. Загрузите float-файл в "
                "модель kInt8Only и сохраните её");
  std::ofstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть для записи: " << path);

  write_pod<uint32_t>(&file, kQuantizedMagic);
  write_pod<uint32_t>(&file, kVersion);
  write_pod<uint32_t>(&file, kEndianMarker);
  write_pod<float>(&file, kFloatMarker);
  write_config(&file, model->config());
  write_pod<int64_t>(&file, step);
  write_pod<int32_t>(&file, static_cast<int32_t>(kQuantBlock));

  const std::vector<nn::NamedParameter> slots = model->weight_slots();
  write_pod<uint32_t>(&file, static_cast<uint32_t>(slots.size()));
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const nn::NamedParameter& slot = slots[i];
    write_string(&file, slot.name);
    if (slot.quantized != nullptr) {
      const Int8Weights& weights = *slot.quantized;
      LLM_CHECK_MSG(
          weights.depth == slot.depth && weights.width == slot.width &&
              static_cast<int64_t>(weights.values.size()) ==
                  slot.depth * slot.width,
          "матрица " << slot.name << " не загружена: сохранять нечего");
      write_pod<uint8_t>(&file, 1);
      write_pod<int64_t>(&file, weights.depth);
      write_pod<int64_t>(&file, weights.width);
      file.write(reinterpret_cast<const char*>(weights.values.data()),
                 static_cast<std::streamsize>(weights.values.size()));
      file.write(
          reinterpret_cast<const char*>(weights.scales.data()),
          static_cast<std::streamsize>(weights.scales.size() * sizeof(float)));
    } else {
      const Tensor& value = slot.value->value();
      LLM_CHECK(value.is_contiguous());
      write_pod<uint8_t>(&file, 0);
      write_pod<uint32_t>(&file, static_cast<uint32_t>(value.rank()));
      for (int axis = 0; axis < value.rank(); ++axis) {
        write_pod<int64_t>(&file, value.dim(axis));
      }
      file.write(reinterpret_cast<const char*>(value.data()),
                 static_cast<std::streamsize>(value.numel() * sizeof(float)));
    }
  }
  LLM_CHECK_MSG(file.good(), "ошибка записи в " << path);

  // weight_slots() объявил подготовленные копии недействительными — в том
  // числе квантованную выходную проекцию, построенную из таблицы. Без этой
  // строки модель, которую только что сохранили, продолжила бы работать с
  // потерянной проекцией.
  model->finish_loading();
}

bool checkpoint_table_is_quantized(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть: " << path);
  bool quantized = false;
  const uint32_t version = read_header(&file, path, &quantized);
  if (!quantized) {
    return false;
  }
  read_config_body(&file, path, version);
  read_pod<int64_t>(&file, path);   // шаг
  read_pod<int32_t>(&file, path);   // размер блока
  read_pod<uint32_t>(&file, path);  // число записей
  // Таблица эмбеддингов — всегда первая запись.
  const std::string name = read_string(&file, path);
  LLM_CHECK_MSG(name == "token_embedding", "первая запись файла "
                                               << path << " — '" << name
                                               << "', а не token_embedding");
  return read_pod<uint8_t>(&file, path) == 1;
}

bool checkpoint_is_quantized(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть: " << path);
  bool quantized = false;
  read_header(&file, path, &quantized);
  return quantized;
}

}  // namespace serialize
}  // namespace llm
