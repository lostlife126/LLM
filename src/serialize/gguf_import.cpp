#include "serialize/gguf_import.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#include "core/check.h"
#include "serialize/hf_import.h"

namespace llm {
namespace serialize {
namespace {

uint64_t require_uint(const GgufFile& file, const std::string& key) {
  LLM_CHECK_MSG(file.has_metadata(key),
                file.path() << ": в метаданных нет ключа \"" << key << "\"");
  return file.metadata_at(key).as_uint64();
}

double require_number(const GgufFile& file, const std::string& key) {
  LLM_CHECK_MSG(file.has_metadata(key),
                file.path() << ": в метаданных нет ключа \"" << key << "\"");
  return file.metadata_at(key).as_double();
}

int32_t optional_token_id(const GgufFile& file, const std::string& key) {
  if (!file.has_metadata(key)) {
    return -1;
  }
  const uint64_t value = file.metadata_at(key).as_uint64();
  LLM_CHECK_MSG(value <=
                    static_cast<uint64_t>(
                        std::numeric_limits<int32_t>::max()),
                file.path() << ": \"" << key << "\" = " << value
                             << " не влезает в номер токена");
  return static_cast<int32_t>(value);
}

// Период локальных слоёв: из скаляра или из массива флагов по слоям (true —
// слой со скользящим окном). Массивы с произвольным чередованием наша
// ModelConfig не описывает, поэтому такой файл отвергается, а не читается
// приблизительно.
int64_t read_sliding_pattern(const GgufFile& file, const std::string& key,
                             int64_t n_layers, int64_t fallback) {
  if (!file.has_metadata(key)) {
    return fallback;
  }
  const GgufValue& value = file.metadata_at(key);
  if (!value.is_array()) {
    const int64_t pattern = value.as_int64();
    LLM_CHECK_MSG(pattern > 0,
                  file.path() << ": \"" << key << "\" = " << pattern
                               << " должен быть положительным");
    return pattern;
  }
  LLM_CHECK_MSG(static_cast<int64_t>(value.array_size()) == n_layers,
                file.path() << ": в \"" << key << "\" "
                             << value.array_size() << " флагов, а слоёв "
                             << n_layers);
  std::vector<bool> local(static_cast<std::size_t>(n_layers), false);
  for (int64_t layer = 0; layer < n_layers; ++layer) {
    const GgufValue& item = value.at(static_cast<std::size_t>(layer));
    if (item.type == GgufValueType::kBool) {
      local[static_cast<std::size_t>(layer)] = item.as_bool();
    } else {
      local[static_cast<std::size_t>(layer)] = item.as_int64() != 0;
    }
  }
  // Ищем наименьший период p, при котором слой i локальный тогда и только
  // тогда, когда (i + 1) % p != 0 — то же правило, что в ModelConfig.
  for (int64_t candidate = 1; candidate <= n_layers; ++candidate) {
    bool matches = true;
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      const bool expected = ((layer + 1) % candidate) != 0;
      if (local[static_cast<std::size_t>(layer)] != expected) {
        matches = false;
        break;
      }
    }
    if (matches) {
      return candidate;
    }
  }
  LLM_CHECK_MSG(false,
                file.path() << ": шаблон скользящего окна в \"" << key
                             << "\" не сводится к периодическому правилу "
                                "нашей модели");
  return fallback;
}

std::string layer_prefix(int64_t layer) {
  std::ostringstream out;
  out << "block." << layer << ".";
  return out.str();
}

std::string blk_prefix(int64_t layer) {
  std::ostringstream out;
  out << "blk." << layer << ".";
  return out.str();
}

// Транспонирование (rows, columns) -> (columns, rows).
Tensor transpose_matrix(const Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 2);
  const int64_t rows = input.dim(0);
  const int64_t columns = input.dim(1);
  Tensor out = Tensor::uninitialized(Shape({columns, rows}));
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t column = 0; column < columns; ++column) {
      out(column, row) = input(row, column);
    }
  }
  return out;
}

void copy_into(const Tensor& source, autograd::Var* destination,
               const std::string& name, int64_t* values_copied) {
  Tensor& target = destination->value();
  LLM_CHECK_MSG(source.rank() == target.rank(),
                "у " << name << " ранг " << source.rank() << ", а нужен "
                     << target.rank());
  for (int axis = 0; axis < source.rank(); ++axis) {
    LLM_CHECK_MSG(source.dim(axis) == target.dim(axis),
                  "у " << name << " ось " << axis << " равна "
                       << source.dim(axis) << ", а нужна " << target.dim(axis));
  }
  const Tensor dense = source.contiguous();
  std::copy(dense.data(), dense.data() + dense.numel(), target.data());
  *values_copied += dense.numel();
}

autograd::Var* find_parameter(std::vector<nn::NamedParameter>* parameters,
                              const std::string& name) {
  for (std::size_t i = 0; i < parameters->size(); ++i) {
    if ((*parameters)[i].name == name) {
      return (*parameters)[i].value;
    }
  }
  std::ostringstream available;
  for (std::size_t i = 0; i < parameters->size() && i < 6; ++i) {
    available << (i == 0 ? "" : ", ") << (*parameters)[i].name;
  }
  LLM_CHECK_MSG(false, "в модели нет параметра "
                           << name << "; есть: " << available.str() << ", ...");
  return nullptr;
}

// В GGUF нормировки Gemma хранят (1 + w), потому что llama.cpp прибавляет
// единицу при конвертации (conversion/gemma.py: data_torch = data_torch + 1).
// Наша модель хранит w и делает (1 + w) в прямом проходе, поэтому возвращаем
// исходное представление.
Tensor norm_from_gguf(const Tensor& source) {
  Tensor dense = source.contiguous();
  Span<float> values = dense.flat();
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] -= 1.0f;
  }
  return dense;
}

// GGUF ssm_a хранит -exp(A_log); внутри модели держим A_log (как HF), чтобы
// инициализация и градиенты совпадали с формулой g = -exp(A_log)*softplus(...).
Tensor a_log_from_ssm_a(const Tensor& source) {
  const Tensor dense = source.contiguous();
  Tensor out = Tensor::uninitialized(dense.shape());
  for (int64_t i = 0; i < dense.numel(); ++i) {
    const float value = dense.data()[i];
    LLM_CHECK_MSG(value < 0.0f,
                  "qwen35: ssm_a должен быть отрицательным (-exp(A_log)), "
                  "получено "
                      << value);
    out.data()[i] = std::log(-value);
  }
  return out;
}

}  // namespace

void parse_gguf_rope_scaling(const GgufFile& file, const std::string& prefix,
                             nn::ModelConfig* model) {
  const std::string type_key = prefix + "rope.scaling.type";
  if (!file.has_metadata(type_key)) {
    return;
  }
  const std::string type = file.get_string(type_key);
  if (type == "none") {
    return;
  }
  const double factor = file.get_number(prefix + "rope.scaling.factor", 1.0);
  LLM_CHECK_MSG(factor > 0.0,
                file.path() << ": rope.scaling.factor <= 0");
  if (type == "linear") {
    model->rope_scaling = nn::ModelConfig::RopeScalingKind::kLinear;
    model->rope_scaling_factor = static_cast<float>(factor);
    return;
  }
  if (type == "yarn") {
    const double original = static_cast<double>(file.get_uint(
        prefix + "rope.scaling.original_context_length",
        static_cast<uint64_t>(model->max_seq_len)));
    LLM_CHECK_MSG(original > 0.0,
                  file.path() << ": yarn original_context_length <= 0");
    double beta_fast =
        file.get_number(prefix + "rope.scaling.yarn_beta_fast", 32.0);
    double beta_slow =
        file.get_number(prefix + "rope.scaling.yarn_beta_slow", 1.0);
    LLM_CHECK_MSG(beta_fast > 0.0 && beta_slow > 0.0,
                  file.path() << ": yarn beta_fast/beta_slow <= 0");
    double attention_factor = file.get_number(
        prefix + "rope.scaling.attn_factor", 0.0);
    if (attention_factor <= 0.0) {
      attention_factor = file.get_number(
          prefix + "rope.scaling.yarn_attn_factor", 0.0);
    }
    if (attention_factor <= 0.0) {
      attention_factor = 0.1 * std::log(factor) + 1.0;
    }
    model->rope_scaling = nn::ModelConfig::RopeScalingKind::kYarn;
    model->rope_scaling_factor = static_cast<float>(factor);
    model->rope_scaling_original_max = static_cast<int64_t>(original);
    model->rope_beta_fast = static_cast<float>(beta_fast);
    model->rope_beta_slow = static_cast<float>(beta_slow);
    model->rope_attention_factor = static_cast<float>(attention_factor);
    return;
  }
  if (type == "llama3") {
    const double original = static_cast<double>(file.get_uint(
        prefix + "rope.scaling.original_context_length", 0));
    LLM_CHECK_MSG(original > 0.0,
                  file.path() << ": llama3 original_context_length <= 0");
    double low = file.get_number(prefix + "rope.scaling.low_freq_factor", 1.0);
    double high =
        file.get_number(prefix + "rope.scaling.high_freq_factor", 4.0);
    LLM_CHECK_MSG(low > 0.0 && high > 0.0 && low != high,
                  file.path() << ": llama3 low/high_freq_factor неверные");
    model->rope_scaling = nn::ModelConfig::RopeScalingKind::kLlama3;
    model->rope_scaling_factor = static_cast<float>(factor);
    model->rope_scaling_original_max = static_cast<int64_t>(original);
    model->rope_low_freq_factor = static_cast<float>(low);
    model->rope_high_freq_factor = static_cast<float>(high);
    model->rope_attention_factor = 1.0f;
    return;
  }
  LLM_CHECK_MSG(false, file.path() << ": rope.scaling.type=\"" << type
                                   << "\" не поддержан (умеем none, linear, "
                                      "yarn, llama3)");
}

GgufConfig read_gguf_config(const GgufFile& file, int64_t max_seq_len) {
  GgufConfig out;
  LLM_CHECK_MSG(file.has_metadata("general.architecture"),
                file.path() << ": в GGUF нет general.architecture");
  out.architecture = file.get_string("general.architecture");
  if (file.has_metadata("general.name")) {
    out.name = file.get_string("general.name");
  }

  const bool gemma = out.architecture == "gemma";
  const bool gemma2 = out.architecture == "gemma2";
  const bool gemma3 = out.architecture == "gemma3";
  const bool gemma4 = out.architecture == "gemma4";
  const bool qwen2 = out.architecture == "qwen2";
  const bool qwen3 = out.architecture == "qwen3";
  const bool qwen35 = out.architecture == "qwen35";
  // GGUF llama.cpp хранит Mistral/Llama-модели под general.architecture=llama
  // (MistralForCausalLM конвертируется в этот же граф).
  const bool llama = out.architecture == "llama";
  LLM_CHECK_MSG(
      gemma || gemma2 || gemma3 || gemma4 || qwen2 || qwen3 || qwen35 || llama,
      file.path() << ": архитектура \"" << out.architecture
                  << "\" не поддержана; умеем gemma, gemma2, gemma3, gemma4, "
                     "llama (Mistral/Llama), qwen2, qwen3 и qwen35");

  const std::string prefix = out.architecture + ".";
  nn::ModelConfig& model = out.model;

  model.n_layers =
      static_cast<int64_t>(require_uint(file, prefix + "block_count"));
  model.d_model =
      static_cast<int64_t>(require_uint(file, prefix + "embedding_length"));
  {
    // У Gemma 4 feed_forward_length — массив по слоям; для приблизительного
    // ModelConfig берём значение первого слоя (точные размеры слоёв читает
    // квантованный раннер Gemma 4 напрямую из метаданных).
    const std::string key = prefix + "feed_forward_length";
    LLM_CHECK_MSG(file.has_metadata(key),
                  file.path() << ": в метаданных нет ключа \"" << key << "\"");
    const GgufValue& value = file.metadata_at(key);
    if (value.is_array()) {
      LLM_CHECK_MSG(value.array_size() > 0,
                    file.path() << ": пустой массив \"" << key << "\"");
      model.ffn_hidden = static_cast<int64_t>(value.at(0).as_uint64());
    } else {
      model.ffn_hidden = static_cast<int64_t>(value.as_uint64());
    }
  }
  model.n_heads =
      static_cast<int64_t>(require_uint(file, prefix + "attention.head_count"));
  model.n_kv_heads =
      file.has_metadata(prefix + "attention.head_count_kv")
          ? static_cast<int64_t>(
                require_uint(file, prefix + "attention.head_count_kv"))
          : model.n_heads;

  // Словарь: у модели это число строк таблицы эмбеддингов; она может быть
  // выровнена вверх относительно числа токенов токенизатора.
  if (file.has_tensor("token_embd.weight")) {
    const GgufTensorInfo& info = file.tensor("token_embd.weight");
    LLM_CHECK_MSG(info.dims.size() == 2,
                  file.path() << ": token_embd.weight должен быть двумерным");
    LLM_CHECK_MSG(info.dims[0] == static_cast<uint64_t>(model.d_model),
                  file.path() << ": у token_embd.weight ne0=" << info.dims[0]
                               << ", а embedding_length=" << model.d_model);
    model.vocab_size = static_cast<int64_t>(info.dims[1]);
  } else if (file.has_metadata("tokenizer.ggml.tokens")) {
    model.vocab_size = static_cast<int64_t>(
        file.metadata_at("tokenizer.ggml.tokens").array_size());
  } else {
    LLM_CHECK_MSG(false, file.path()
                             << ": не удалось определить размер словаря: нет ни "
                                "тензора token_embd.weight, ни "
                                "tokenizer.ggml.tokens");
  }

  const int64_t natural_head_dim = model.d_model / model.n_heads;
  int64_t key_length = natural_head_dim;
  if (file.has_metadata(prefix + "attention.key_length")) {
    key_length = static_cast<int64_t>(
        require_uint(file, prefix + "attention.key_length"));
  } else if (qwen3 && file.has_tensor("blk.0.attn_q.weight")) {
    // У Qwen3 размерность головы может не совпадать с d_model / n_heads.
    // Если key_length не записан, берём её из формы attn_q.weight:
    // ne1 = n_heads * head_dim.
    const GgufTensorInfo& q_info = file.tensor("blk.0.attn_q.weight");
    LLM_CHECK_MSG(q_info.dims.size() == 2,
                  file.path() << ": attn_q.weight должен быть двумерным");
    const int64_t q_out = static_cast<int64_t>(q_info.dims[1]);
    LLM_CHECK_MSG(q_out % model.n_heads == 0,
                  file.path() << ": attn_q.weight ne1=" << q_out
                               << " не делится на число голов " << model.n_heads);
    key_length = q_out / model.n_heads;
  }
  if (file.has_metadata(prefix + "attention.value_length")) {
    const int64_t value_length = static_cast<int64_t>(
        require_uint(file, prefix + "attention.value_length"));
    LLM_CHECK_MSG(value_length == key_length,
                  file.path() << ": value_length=" << value_length
                               << " не равен key_length=" << key_length
                               << " — разная размерность Q/K и V не поддержана");
  }
  // У Qwen3 размерность головы фиксируем явно всегда; у Gemma 2/3 ноль
  // означает совпадение с d_model / n_heads.
  model.head_dim_override =
      (qwen3 || qwen35) ? key_length
                        : (key_length == natural_head_dim ? 0 : key_length);

  model.norm_eps = static_cast<float>(
      require_number(file, prefix + "attention.layer_norm_rms_epsilon"));
  model.rope_theta = static_cast<float>(file.get_number(
      prefix + "rope.freq_base",
      qwen35 ? 10000000.0
             : ((gemma3 || qwen2 || qwen3) ? 1000000.0 : 10000.0)));

  // Отличительные черты семейства, которые в GGUF задаются архитектурой.
  // У Gemma 4, Qwen2/Qwen3 и Qwen3.5 нормы заданы без сдвига (1+w): это
  // обычный RMSNorm.
  model.norm = (gemma4 || qwen2 || qwen3 || qwen35 || llama)
                   ? nn::NormKind::kRmsNorm
                   : nn::NormKind::kGemmaRmsNorm;
  model.position = nn::PositionKind::kRope;
  model.ffn = (qwen2 || qwen3 || qwen35 || llama) ? nn::FfnKind::kSwiGlu
                                                  : nn::FfnKind::kGeGlu;
  model.post_norm = false;
  model.z_loss_coef = 0.0f;
  model.dropout = 0.0f;
  model.init_std = 0.02f;
  model.scale_embeddings = !(qwen2 || qwen3 || qwen35 || llama);
  model.sandwich_norm = gemma2 || gemma3 || gemma4;
  model.qk_norm = gemma3 || gemma4 || qwen3;
  model.attention_bias = file.has_tensor("blk.0.attn_q.bias");
  model.mlp_bias = file.has_tensor("blk.0.ffn_gate.bias");
  // Gemma 3 (4B и крупнее) хранит линейное масштабирование RoPE глобальных
  // слоёв (gemma3.rope.scaling.type=linear, factor=8): без него глобальные
  // слои считались бы с немасштабированными частотами. Локальные слои его не
  // получают (layer_has_local_rope). У Gemma 1/2/4 масштабирования в GGUF нет
  // (Gemma 4 задаёт частоты тензором rope_freqs).
  if (!(gemma || gemma2 || gemma4)) {
    parse_gguf_rope_scaling(file, prefix, &model);
  }
  model.attn_logit_softcapping = 0.0f;
  model.final_logit_softcapping = 0.0f;
  model.sliding_window = 0;
  model.sliding_window_pattern = 0;
  model.rope_local_theta = 0.0f;
  model.attn_scale_scalar = 0.0f;
  model.tie_embeddings = !file.has_tensor("output.weight");

  if (gemma4) {
    // Полная конфигурация Gemma 4: PLE, shared KV, разные head_dim у
    // SWA/global слоёв, массив FFN и шаблона окна, частичный RoPE.
    model.rope_theta = static_cast<float>(file.get_number(
        prefix + "rope.freq_base", 1000000.0));
    model.rope_local_theta = static_cast<float>(file.get_number(
        prefix + "rope.freq_base_swa", 10000.0));
    model.attn_scale_scalar = 1.0f;  // Gemma 4: масштаб внимания 1.0
    model.final_logit_softcapping = static_cast<float>(file.get_number(
        prefix + "final_logit_softcapping", 30.0));
    model.v_norm = true;
    model.layer_output_scale =
        file.has_tensor("blk.0.layer_output_scale.weight");
    model.shared_kv_layers = static_cast<int64_t>(
        file.get_uint(prefix + "attention.shared_kv_layers", 0));
    model.ple_dim = static_cast<int64_t>(
        file.get_uint(prefix + "embedding_length_per_layer_input", 0));

    if (file.has_metadata(prefix + "feed_forward_length")) {
      const GgufValue& value =
          file.metadata_at(prefix + "feed_forward_length");
      if (value.is_array()) {
        LLM_CHECK_MSG(static_cast<int64_t>(value.array_size()) ==
                          model.n_layers,
                      file.path() << ": feed_forward_length должен быть длины "
                                  << model.n_layers);
        model.layer_ffn_hidden.resize(
            static_cast<std::size_t>(model.n_layers));
        for (int64_t layer = 0; layer < model.n_layers; ++layer) {
          const int64_t width = static_cast<int64_t>(
              value.at(static_cast<std::size_t>(layer)).as_uint64());
          LLM_CHECK_MSG(width > 0,
                        file.path() << ": ширина FFN слоя " << layer
                                    << " не положительна");
          model.layer_ffn_hidden[static_cast<std::size_t>(layer)] = width;
        }
        model.ffn_hidden = model.layer_ffn_hidden[0];
      }
    }

    const double window = file.get_number(
        prefix + "attention.sliding_window", 512.0);
    LLM_CHECK_MSG(window >= 0.0, file.path() << ": отрицательное окно внимания");
    if (window > 0.0) {
      model.sliding_window = static_cast<int64_t>(window);
    }
    if (file.has_metadata(prefix + "attention.sliding_window_pattern")) {
      const GgufValue& value =
          file.metadata_at(prefix + "attention.sliding_window_pattern");
      if (value.is_array()) {
        LLM_CHECK_MSG(static_cast<int64_t>(value.array_size()) ==
                          model.n_layers,
                      file.path() << ": sliding_window_pattern должен быть "
                                     "длины "
                                  << model.n_layers);
        model.layer_sliding.assign(
            static_cast<std::size_t>(model.n_layers), 0);
        for (int64_t layer = 0; layer < model.n_layers; ++layer) {
          const GgufValue& item =
              value.at(static_cast<std::size_t>(layer));
          const bool local = item.type == GgufValueType::kBool
                                 ? item.as_bool()
                                 : (item.as_int64() != 0);
          model.layer_sliding[static_cast<std::size_t>(layer)] =
              local ? 1 : 0;
        }
        // Если массив сводится к периодическому правилу нашей модели,
        // сохраняем период (для to_string и проверок).
        for (int64_t candidate = 1; candidate <= model.n_layers; ++candidate) {
          bool matches = true;
          for (int64_t layer = 0; layer < model.n_layers; ++layer) {
            const bool expected = ((layer + 1) % candidate) != 0;
            if (expected !=
                (model.layer_sliding[static_cast<std::size_t>(layer)] != 0)) {
              matches = false;
              break;
            }
          }
          if (matches) {
            model.sliding_window_pattern = candidate;
            break;
          }
        }
      } else {
        model.sliding_window_pattern = value.as_int64();
        LLM_CHECK_MSG(model.sliding_window_pattern > 0,
                      file.path() << ": sliding_window_pattern <= 0");
      }
    } else if (model.sliding_window > 0) {
      model.sliding_window_pattern = 5;
    }
    if (model.sliding_window == 0) {
      model.sliding_window_pattern = 0;
    }

    // Размерность головы: глобальные слои — key_length, SWA — key_length_swa.
    const int64_t global_head_dim = key_length;
    const int64_t swa_head_dim =
        file.has_metadata(prefix + "attention.key_length_swa")
            ? static_cast<int64_t>(
                  require_uint(file, prefix + "attention.key_length_swa"))
            : global_head_dim;
    if (file.has_metadata(prefix + "attention.value_length_swa")) {
      const int64_t swa_value = static_cast<int64_t>(
          require_uint(file, prefix + "attention.value_length_swa"));
      LLM_CHECK_MSG(swa_value == swa_head_dim,
                    file.path() << ": value_length_swa=" << swa_value
                                 << " не равен key_length_swa=" << swa_head_dim);
    }
    model.head_dim_override = global_head_dim;
    model.layer_head_dim.assign(static_cast<std::size_t>(model.n_layers),
                                global_head_dim);
    for (int64_t layer = 0; layer < model.n_layers; ++layer) {
      if (model.layer_is_sliding(layer)) {
        model.layer_head_dim[static_cast<std::size_t>(layer)] = swa_head_dim;
      }
    }

    if (file.has_tensor("rope_freqs.weight")) {
      const Tensor freqs = file.read_tensor("rope_freqs.weight").contiguous();
      model.rope_freqs.assign(freqs.data(), freqs.data() + freqs.numel());
    }
  } else if (qwen2) {
    // У Qwen2.5 metadata sliding_window может быть равен объявленному контексту
    // при use_sliding_window=false — это обычное полное внимание. Окно меньше
    // контекста означает включённое скользящее внимание: схема слоёв берётся
    // из массива attention.sliding_window_pattern (наш экспорт), иначе из
    // attention.max_window_layers (суффикс [max_window_layers, n_layers), как
    // в HF Qwen2Config), иначе по умолчанию max_window_layers=28.
    if (file.has_metadata(prefix + "attention.sliding_window")) {
      const double window =
          file.get_number(prefix + "attention.sliding_window", 0.0);
      LLM_CHECK_MSG(window >= 0.0,
                    file.path() << ": отрицательное окно внимания");
      const int64_t declared_context =
          static_cast<int64_t>(file.get_uint(prefix + "context_length", 0));
      const int64_t effective_context =
          declared_context > 0 ? declared_context
                               : (max_seq_len > 0 ? max_seq_len : 0);
      if (window > 0.0 &&
          (effective_context <= 0 ||
           static_cast<int64_t>(window) < effective_context)) {
        model.sliding_window = static_cast<int64_t>(window);
        bool have_pattern = false;
        const std::string pattern_key =
            prefix + "attention.sliding_window_pattern";
        if (file.has_metadata(pattern_key)) {
          const GgufValue& value = file.metadata_at(pattern_key);
          if (value.is_array()) {
            LLM_CHECK_MSG(static_cast<int64_t>(value.array_size()) ==
                              model.n_layers,
                          file.path() << ": sliding_window_pattern должен "
                                         "быть длины "
                                      << model.n_layers);
            model.layer_sliding.assign(
                static_cast<std::size_t>(model.n_layers), 0);
            for (int64_t layer = 0; layer < model.n_layers; ++layer) {
              const GgufValue& item =
                  value.at(static_cast<std::size_t>(layer));
              const bool local = item.type == GgufValueType::kBool
                                     ? item.as_bool()
                                     : (item.as_int64() != 0);
              model.layer_sliding[static_cast<std::size_t>(layer)] =
                  local ? 1 : 0;
            }
            // Если флаги совпали с периодическим правилом — сохраняем и
            // период, чтобы to_string/сравнения были информативнее.
            for (int64_t candidate = 1; candidate <= model.n_layers;
                 ++candidate) {
              bool matches = true;
              for (int64_t layer = 0; layer < model.n_layers; ++layer) {
                const bool expected = ((layer + 1) % candidate) != 0;
                if (expected !=
                    (model.layer_sliding[static_cast<std::size_t>(layer)] !=
                     0)) {
                  matches = false;
                  break;
                }
              }
              if (matches) {
                model.sliding_window_pattern = candidate;
                break;
              }
            }
            have_pattern = true;
          } else {
            const int64_t period = value.as_int64();
            LLM_CHECK_MSG(period > 0,
                          file.path() << ": sliding_window_pattern <= 0");
            model.sliding_window_pattern = period;
            have_pattern = true;
          }
        }
        if (!have_pattern) {
          int64_t max_window_layers = 28;  // как в HF Qwen2Config
          if (file.has_metadata(prefix + "attention.max_window_layers")) {
            max_window_layers = static_cast<int64_t>(
                require_uint(file, prefix + "attention.max_window_layers"));
            LLM_CHECK_MSG(max_window_layers >= 0,
                          file.path() << ": max_window_layers < 0");
          }
          if (max_window_layers < model.n_layers) {
            model.layer_sliding.assign(
                static_cast<std::size_t>(model.n_layers), 0);
            for (int64_t layer = max_window_layers; layer < model.n_layers;
                 ++layer) {
              model.layer_sliding[static_cast<std::size_t>(layer)] = 1;
            }
            have_pattern = true;
          }
        }
        if (!have_pattern) {
          // Окно меньше контекста, но ни флагов, ни max_window_layers нет —
          // не выдумываем локальные слои: внимание остаётся полным.
          model.sliding_window = 0;
        }
      }
    }
  } else if (qwen3) {
    // У Qwen3 dense полное внимание; скользящее окно не поддержано.
    if (file.has_metadata(prefix + "attention.sliding_window")) {
      const double window =
          file.get_number(prefix + "attention.sliding_window", 0.0);
      LLM_CHECK_MSG(window <= 0.0,
                    file.path() << ": скользящее окно Qwen не поддержано "
                                   "(window="
                                 << window << ")");
    }
  } else if (qwen35) {
    // Qwen3.5: Gated DeltaNet в linear-слоях и full attention каждый
    // full_attention_interval-й слой; partial/mRoPE по rope.dimension_count.
    out.qwen35_full_attention_interval = static_cast<int64_t>(
        file.get_uint(prefix + "full_attention_interval", 4));
    out.qwen35_ssm_conv_kernel = static_cast<int64_t>(
        require_uint(file, prefix + "ssm.conv_kernel"));
    out.qwen35_ssm_group_count = static_cast<int64_t>(
        require_uint(file, prefix + "ssm.group_count"));
    out.qwen35_ssm_inner_size = static_cast<int64_t>(
        require_uint(file, prefix + "ssm.inner_size"));
    out.qwen35_ssm_state_size = static_cast<int64_t>(
        require_uint(file, prefix + "ssm.state_size"));
    out.qwen35_ssm_time_step_rank = static_cast<int64_t>(
        require_uint(file, prefix + "ssm.time_step_rank"));
    out.qwen35_rope_dim = static_cast<int64_t>(
        file.get_uint(prefix + "rope.dimension_count", model.head_dim()));
    LLM_CHECK_MSG(
        out.qwen35_full_attention_interval > 0 &&
            out.qwen35_ssm_conv_kernel > 0 &&
            out.qwen35_ssm_group_count > 0 &&
            out.qwen35_ssm_inner_size > 0 &&
            out.qwen35_ssm_state_size > 0 &&
            out.qwen35_ssm_time_step_rank > 0,
        file.path() << ": qwen35: неположительные SSM-параметры");
    LLM_CHECK_MSG(
        out.qwen35_ssm_inner_size ==
            out.qwen35_ssm_state_size * out.qwen35_ssm_time_step_rank,
        file.path() << ": qwen35: ssm.inner_size должен быть равен "
                       "ssm.state_size * ssm.time_step_rank");
    LLM_CHECK_MSG(
        out.qwen35_rope_dim > 0 &&
            out.qwen35_rope_dim <= model.head_dim() &&
            out.qwen35_rope_dim % 2 == 0,
        file.path() << ": qwen35: rope.dimension_count="
                    << out.qwen35_rope_dim << " не подходит для head_dim="
                    << model.head_dim());
    if (file.has_metadata(prefix + "attention.recurrent_layers")) {
      const GgufValue& value =
          file.metadata_at(prefix + "attention.recurrent_layers");
      LLM_CHECK_MSG(
          value.is_array() &&
              static_cast<int64_t>(value.array_size()) == model.n_layers,
          file.path() << ": qwen35.attention.recurrent_layers должен быть "
                         "массивом длины "
                      << model.n_layers);
      out.qwen35_recurrent_layers.resize(
          static_cast<std::size_t>(model.n_layers));
      for (int64_t layer = 0; layer < model.n_layers; ++layer) {
        out.qwen35_recurrent_layers[static_cast<std::size_t>(layer)] =
            value.at(static_cast<std::size_t>(layer)).as_bool() ? 1 : 0;
      }
    }
    if (file.has_metadata(prefix + "rope.dimension_sections")) {
      const GgufValue& sections =
          file.metadata_at(prefix + "rope.dimension_sections");
      LLM_CHECK_MSG(sections.is_array() && sections.array_size() > 0,
                    file.path() << ": qwen35.rope.dimension_sections должен "
                                   "быть непустым массивом");
      int64_t sum = 0;
      for (std::size_t i = 0; i < sections.array_size(); ++i) {
        const int64_t value = sections.at(i).as_int64();
        LLM_CHECK_MSG(value >= 0,
                      file.path() << ": отрицательная секция mRoPE");
        out.qwen35_rope_dimension_sections.push_back(value);
        sum += value;
      }
      LLM_CHECK_MSG(
          sum == out.qwen35_rope_dim / 2,
          file.path() << ": сумма rope.dimension_sections=" << sum
                      << " не равна rope.dimension_count/2="
                      << out.qwen35_rope_dim / 2);
    }
    // Заполняем общий ModelConfig для nn::Model (тот же гибрид, что у
    // квантованного раннера).
    model.qk_norm = true;
    model.attention_bias = false;
    model.mlp_bias = false;
    model.full_attention_interval = out.qwen35_full_attention_interval;
    model.linear_conv_kernel = out.qwen35_ssm_conv_kernel;
    model.linear_key_head_dim = out.qwen35_ssm_state_size;
    model.linear_value_head_dim =
        out.qwen35_ssm_inner_size / out.qwen35_ssm_time_step_rank;
    model.linear_num_key_heads = out.qwen35_ssm_group_count;
    model.linear_num_value_heads = out.qwen35_ssm_time_step_rank;
    model.partial_rope_dim = out.qwen35_rope_dim;
    model.attn_output_gate = true;
    model.layer_linear_attention.resize(
        static_cast<std::size_t>(model.n_layers));
    if (!out.qwen35_recurrent_layers.empty()) {
      model.layer_linear_attention = out.qwen35_recurrent_layers;
    } else {
      for (int64_t layer = 0; layer < model.n_layers; ++layer) {
        model.layer_linear_attention[static_cast<std::size_t>(layer)] =
            ((layer + 1) % out.qwen35_full_attention_interval) != 0 ? 1 : 0;
      }
    }
  } else if (gemma2 || gemma3) {
    // У Gemma 2 мягкие ограничения логитов записаны в GGUF; у Gemma 3
    // ограничения внимания нет, а выходное по умолчанию нулевое (если ключ
    // всё же есть — читаем его).
    const double attn_cap = file.get_number(
        prefix + "attn_logit_softcapping", gemma2 ? 50.0 : 0.0);
    const double final_cap = file.get_number(
        prefix + "final_logit_softcapping", gemma2 ? 30.0 : 0.0);
    LLM_CHECK_MSG(attn_cap >= 0.0 && final_cap >= 0.0,
                  file.path() << ": отрицательное мягкое ограничение логитов");
    model.attn_logit_softcapping = static_cast<float>(attn_cap);
    model.final_logit_softcapping = static_cast<float>(final_cap);

    // Масштаб оценок внимания. llama.cpp (src/models/gemma2.cpp,
    // gemma3.cpp) считает его как 1/sqrt(head_dim), кроме 27B-моделей
    // (46 слоёв у Gemma 2, 62 у Gemma 3), где берётся 1/sqrt(d_model/n_heads).
    // Ноль в нашем поле означает именно 1/sqrt(head_dim).
    if ((gemma2 && model.n_layers == 46) ||
        (gemma3 && model.n_layers == 62)) {
      model.attn_scale_scalar =
          static_cast<float>(model.d_model) / static_cast<float>(model.n_heads);
    }

    // Скользящее окно: у Gemma 2 оно есть всегда (по умолчанию 4096), у
    // Gemma 3 — только если ключ записан и положителен (как в gemma3.cpp).
    const double default_window = gemma2 ? 4096.0 : 0.0;
    const double window =
        file.get_number(prefix + "attention.sliding_window", default_window);
    LLM_CHECK_MSG(window >= 0.0, file.path() << ": отрицательное окно внимания");
    if (window > 0.0) {
      model.sliding_window = static_cast<int64_t>(window);
      model.sliding_window_pattern = read_sliding_pattern(
          file, prefix + "attention.sliding_window_pattern", model.n_layers,
          gemma2 ? 2 : 6);
    }
    if (gemma3) {
      model.rope_local_theta = static_cast<float>(file.get_number(
          prefix + "rope.freq_base_swa", 10000.0));
    }
  }

  out.context_length = static_cast<int64_t>(
      file.get_uint(prefix + "context_length", 0));
  if (max_seq_len > 0) {
    model.max_seq_len = max_seq_len;
  } else {
    LLM_CHECK_MSG(out.context_length > 0,
                  file.path() << ": окно не задано, а \"" << prefix
                               << "context_length\" отсутствует или ноль");
    model.max_seq_len = out.context_length;
  }

  out.bos_token_id = optional_token_id(file, "tokenizer.ggml.bos_token_id");
  out.eos_token_id = optional_token_id(file, "tokenizer.ggml.eos_token_id");
  out.pad_token_id =
      optional_token_id(file, "tokenizer.ggml.padding_token_id");
  out.unk_token_id =
      optional_token_id(file, "tokenizer.ggml.unknown_token_id");

  model.validate();
  return out;
}

GgufImportReport import_gguf_weights(const GgufFile& file, nn::Model* model) {
  LLM_CHECK(model != nullptr);
  const nn::ModelConfig& shape = model->config();
  const bool qwen35 = shape.has_qwen35_features();
  const bool gemma4 = shape.has_gemma4_features();
  const bool qwen3 = !gemma4 && !qwen35 &&
                     shape.norm == nn::NormKind::kRmsNorm && shape.qk_norm &&
                     shape.ffn == nn::FfnKind::kSwiGlu;
  const bool qwen2 = !gemma4 && !qwen35 &&
                     shape.norm == nn::NormKind::kRmsNorm &&
                     shape.attention_bias && !shape.qk_norm &&
                     shape.ffn == nn::FfnKind::kSwiGlu;
  const bool gemma_legacy =
      !gemma4 && shape.norm == nn::NormKind::kGemmaRmsNorm;
  LLM_CHECK_MSG((gemma4 && shape.norm == nn::NormKind::kRmsNorm) ||
                    gemma_legacy || qwen2 || qwen3 || qwen35,
                "импорт весов GGUF реализован для Gemma 1-4, Qwen2, Qwen3 "
                "и Qwen3.5");
  // У Gemma 1-3 нормы в GGUF сдвинуты на +1; у Gemma 4, Qwen2 и Qwen3 — обычные.
  const bool subtract_norm_shift = gemma_legacy;

  std::vector<nn::NamedParameter> parameters = model->parameters();
  GgufImportReport report;
  std::vector<std::string> used;

  const auto mark_used = [&used, &report](const std::string& name) {
    used.push_back(name);
    ++report.tensors_used;
  };

  const auto copy_embedding = [&](const std::string& source_name,
                                  const std::string& target_name) {
    copy_into(file.read_tensor(source_name),
              find_parameter(&parameters, target_name), source_name,
              &report.values_copied);
    mark_used(source_name);
  };

  const auto copy_norm = [&](const std::string& source_name,
                             const std::string& target_name) {
    Tensor value = file.read_tensor(source_name);
    if (subtract_norm_shift) {
      value = norm_from_gguf(value);
    }
    copy_into(value, find_parameter(&parameters, target_name), source_name,
              &report.values_copied);
    mark_used(source_name);
  };

  const auto copy_linear = [&](const std::string& source_name,
                               const std::string& target_name) {
    const Tensor value = file.read_tensor(source_name);
    copy_into(transpose_matrix(value),
              find_parameter(&parameters, target_name), source_name,
              &report.values_copied);
    mark_used(source_name);
  };

  // Q/K в Gemma и Qwen3 GGUF лежат в раскладке половинок (llama.cpp крутит их
  // NEOX; на реальной Qwen3-0.6B GGUF-строки совпадают с HF напрямую, а не с
  // переставленными соседними парами), наша модель — в раскладке соседних
  // пар, поэтому переставляем строки голов так же, как при импорте
  // HuggingFace, и только потом транспонируем.
  const auto copy_qk = [&](const std::string& source_name,
                           const std::string& target_name, int64_t heads,
                           int64_t head_dim_value) {
    const Tensor value = file.read_tensor(source_name);
    const Tensor permuted = halves_to_pairs(value, heads, head_dim_value);
    copy_into(transpose_matrix(permuted),
              find_parameter(&parameters, target_name), source_name,
              &report.values_copied);
    mark_used(source_name);
  };

  const auto copy_qk_norm = [&](const std::string& source_name,
                                const std::string& target_name,
                                int64_t head_dim_value) {
    Tensor value = file.read_tensor(source_name);
    if (subtract_norm_shift) {
      value = norm_from_gguf(value);
    }
    copy_into(halves_to_pairs_vector(value, head_dim_value),
              find_parameter(&parameters, target_name), source_name,
              &report.values_copied);
    mark_used(source_name);
  };

  copy_embedding("token_embd.weight", "token_embedding");
  copy_norm("output_norm.weight", "final_norm.weight");

  if (shape.ple_dim > 0) {
    copy_embedding("per_layer_token_embd.weight", "per_layer_embedding");
    copy_linear("per_layer_model_proj.weight", "per_layer_model_proj.weight");
    copy_norm("per_layer_proj_norm.weight", "per_layer_proj_norm.weight");
  }
  if (gemma4 && file.has_tensor("rope_freqs.weight")) {
    // Значения уже прочитаны в ModelConfig::rope_freqs при разборе
    // конфигурации; здесь только помечаем тензор использованным.
    mark_used("rope_freqs.weight");
  }

  for (int64_t layer = 0; layer < shape.n_layers; ++layer) {
    const std::string source = blk_prefix(layer);
    const std::string target = layer_prefix(layer);
    const int64_t layer_head_dim = shape.layer_head_dim_at(layer);
    const bool has_kv = shape.layer_has_kv(layer);

    if (qwen35) {
      copy_norm(source + "attn_norm.weight", target + "attention_norm.weight");
      copy_norm(source + "post_attention_norm.weight",
                target + "mlp_norm.weight");
      if (shape.layer_is_linear_attention(layer)) {
        const std::string lin = target + "linear_attention.";
        // В GGUF головы значений лежат в плиточном порядке (llama.cpp
        // переставляет их при конвертации), у нас — сгруппированном, как у
        // transformers; см. qwen35_permute_value_heads. При равном числе голов
        // ключей и значений перестановки нет.
        const int64_t key_heads = shape.linear_num_key_heads;
        const int64_t value_heads = shape.linear_num_value_heads;
        const bool regroup = key_heads != value_heads;
        const int64_t per_key = regroup ? value_heads / key_heads : 1;
        const int64_t value_head_dim = shape.linear_value_head_dim;
        const auto untile = [&](const Tensor& value, int64_t axis,
                                int64_t offset, int64_t head_size) {
          return regroup ? qwen35_permute_value_heads(
                               value, axis, offset, key_heads, per_key,
                               head_size, false)
                         : value;
        };
        const auto copy_untiled_linear = [&](const std::string& source_name,
                                             const std::string& target_name,
                                             int64_t axis, int64_t offset,
                                             int64_t head_size) {
          const Tensor value = file.read_tensor(source_name);
          copy_into(transpose_matrix(untile(value, axis, offset, head_size)),
                    find_parameter(&parameters, target_name), source_name,
                    &report.values_copied);
          mark_used(source_name);
        };
        const auto copy_untiled = [&](const std::string& source_name,
                                      const std::string& target_name,
                                      int64_t offset, int64_t head_size) {
          const Tensor value = file.read_tensor(source_name);
          copy_into(untile(value, 0, offset, head_size),
                    find_parameter(&parameters, target_name), source_name,
                    &report.values_copied);
          mark_used(source_name);
        };
        copy_untiled_linear(source + "attn_qkv.weight", lin + "qkv.weight", 0,
                            2 * shape.linear_key_dim(), value_head_dim);
        copy_untiled_linear(source + "attn_gate.weight", lin + "z.weight", 0,
                            0, value_head_dim);
        copy_untiled_linear(source + "ssm_alpha.weight", lin + "alpha.weight",
                            0, 0, 1);
        copy_untiled_linear(source + "ssm_beta.weight", lin + "beta.weight", 0,
                            0, 1);
        copy_untiled_linear(source + "ssm_out.weight", lin + "out.weight", 1,
                            0, value_head_dim);
        copy_untiled(source + "ssm_conv1d.weight", lin + "conv1d.weight",
                     2 * shape.linear_key_dim(), value_head_dim);
        copy_untiled(source + "ssm_dt.bias", lin + "dt_bias", 0, 1);
        const std::string a_name = source + "ssm_a";
        copy_into(a_log_from_ssm_a(untile(file.read_tensor(a_name), 0, 0, 1)),
                  find_parameter(&parameters, lin + "a_log"), a_name,
                  &report.values_copied);
        mark_used(a_name);
        copy_embedding(source + "ssm_norm.weight", lin + "norm.weight");
      } else {
        const std::string att = target + "attention.";
        const auto copy_qwen35_qk = [&](const std::string& src,
                                        const std::string& dst,
                                        int64_t heads, bool with_gate) {
          const Tensor value = file.read_tensor(src);
          const Tensor permuted = qwen35_halves_to_pairs(
              value, heads, layer_head_dim, shape.partial_rope_dim, with_gate);
          copy_into(transpose_matrix(permuted),
                    find_parameter(&parameters, dst), src,
                    &report.values_copied);
          mark_used(src);
        };
        copy_qwen35_qk(source + "attn_q.weight", att + "query.weight",
                       shape.n_heads, shape.attn_output_gate);
        copy_qwen35_qk(source + "attn_k.weight", att + "key.weight",
                       shape.n_kv_heads, false);
        copy_linear(source + "attn_v.weight", att + "value.weight");
        copy_linear(source + "attn_output.weight", att + "output.weight");
        const auto copy_qwen35_norm = [&](const std::string& src,
                                          const std::string& dst) {
          const Tensor value = file.read_tensor(src);
          copy_into(qwen35_halves_to_pairs_vector(
                        value, layer_head_dim, shape.partial_rope_dim),
                    find_parameter(&parameters, dst), src,
                    &report.values_copied);
          mark_used(src);
        };
        copy_qwen35_norm(source + "attn_q_norm.weight", att + "query_norm");
        copy_qwen35_norm(source + "attn_k_norm.weight", att + "key_norm");
      }
      copy_linear(source + "ffn_gate.weight", target + "mlp.gate.weight");
      copy_linear(source + "ffn_up.weight", target + "mlp.up.weight");
      copy_linear(source + "ffn_down.weight", target + "mlp.down.weight");
      continue;
    }

    copy_norm(source + "attn_norm.weight", target + "attention_norm.weight");
    if (shape.sandwich_norm) {
      copy_norm(source + "post_attention_norm.weight",
                target + "post_attention_norm.weight");
    }
    copy_qk(source + "attn_q.weight", target + "attention.query.weight",
            shape.n_heads, layer_head_dim);
    if (shape.qk_norm) {
      copy_qk_norm(source + "attn_q_norm.weight",
                   target + "attention.query_norm", layer_head_dim);
    }
    if (shape.attention_bias) {
      {
        const std::string bias_name = source + "attn_q.bias";
        const Tensor bias = file.read_tensor(bias_name);
        copy_into(halves_to_pairs_heads(bias, shape.n_heads, layer_head_dim),
                  find_parameter(&parameters, target + "attention.query.bias"),
                  bias_name, &report.values_copied);
        mark_used(bias_name);
      }
    }
    if (has_kv) {
      copy_qk(source + "attn_k.weight", target + "attention.key.weight",
              shape.n_kv_heads, layer_head_dim);
      if (shape.qk_norm) {
        copy_qk_norm(source + "attn_k_norm.weight",
                     target + "attention.key_norm", layer_head_dim);
      }
      if (shape.attention_bias) {
        {
          const std::string bias_name = source + "attn_k.bias";
          const Tensor bias = file.read_tensor(bias_name);
          copy_into(halves_to_pairs_heads(bias, shape.n_kv_heads,
                                          layer_head_dim),
                    find_parameter(&parameters, target + "attention.key.bias"),
                    bias_name, &report.values_copied);
          mark_used(bias_name);
        }
      }
      copy_linear(source + "attn_v.weight", target + "attention.value.weight");
      if (shape.attention_bias) {
        const std::string bias_name = source + "attn_v.bias";
        const Tensor bias = file.read_tensor(bias_name);
        copy_into(
            bias,
            find_parameter(&parameters, target + "attention.value.bias"),
            bias_name, &report.values_copied);
        mark_used(bias_name);
      }
    } else if (gemma4) {
      // В GGUF Gemma 4 E2B тензоры K/V есть и у shared-KV слоёв, но
      // архитектура их не использует: помечаем использованными, чтобы отчёт
      // не считал их забытыми.
      if (file.has_tensor(source + "attn_k.weight")) {
        mark_used(source + "attn_k.weight");
      }
      if (file.has_tensor(source + "attn_k_norm.weight")) {
        mark_used(source + "attn_k_norm.weight");
      }
      if (file.has_tensor(source + "attn_v.weight")) {
        mark_used(source + "attn_v.weight");
      }
    }
    copy_linear(source + "attn_output.weight",
                target + "attention.output.weight");

    copy_norm(source + "ffn_norm.weight", target + "mlp_norm.weight");
    if (shape.sandwich_norm) {
      copy_norm(source + "post_ffw_norm.weight", target + "post_mlp_norm.weight");
    }
    copy_linear(source + "ffn_gate.weight", target + "mlp.gate.weight");
    copy_linear(source + "ffn_up.weight", target + "mlp.up.weight");
    copy_linear(source + "ffn_down.weight", target + "mlp.down.weight");
    if (shape.mlp_bias) {
      const std::string bias_names[3][2] = {
          {source + "ffn_gate.bias", target + "mlp.gate.bias"},
          {source + "ffn_up.bias", target + "mlp.up.bias"},
          {source + "ffn_down.bias", target + "mlp.down.bias"},
      };
      for (int i = 0; i < 3; ++i) {
        const Tensor bias = file.read_tensor(bias_names[i][0]);
        copy_into(bias, find_parameter(&parameters, bias_names[i][1]),
                  bias_names[i][0], &report.values_copied);
        mark_used(bias_names[i][0]);
      }
    }

    if (shape.ple_dim > 0) {
      copy_norm(source + "post_norm.weight", target + "ple_post_norm.weight");
      copy_linear(source + "inp_gate.weight", target + "ple_inp_gate.weight");
      copy_linear(source + "proj.weight", target + "ple_proj.weight");
    }
    if (shape.layer_output_scale) {
      copy_embedding(source + "layer_output_scale.weight",
                     target + "layer_output_scale.weight");
    }
  }

  if (!shape.tie_embeddings) {
    copy_linear("output.weight", "lm_head.weight");
  }

  // Чего не тронули. Для Gemma 1/2/3 тут обычно ничего нет; всё прочее —
  // повод разобраться, поэтому список возвращается вызывающему.
  const std::vector<GgufTensorInfo>& all = file.tensors();
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (std::find(used.begin(), used.end(), all[i].name) == used.end()) {
      report.unused.push_back(all[i].name);
    }
  }
  return report;
}

HfTokenizer tokenizer_from_gguf(const GgufFile& file) {
  const std::string tokenizer_model =
      file.has_metadata("tokenizer.ggml.model")
          ? file.get_string("tokenizer.ggml.model")
          : std::string();
  const bool sentencepiece = tokenizer_model == "llama";
  const bool byte_bpe = tokenizer_model == "gpt2";
  const bool gemma4 = tokenizer_model == "gemma4";
  LLM_CHECK_MSG(
      sentencepiece || byte_bpe || gemma4,
      file.path() << ": tokenizer.ggml.model=\"" << tokenizer_model
                  << "\" не поддержан; ожидается \"llama\" (SentencePiece "
                     "Gemma), \"gpt2\" (байтовый BPE) или \"gemma4\"");

  LLM_CHECK_MSG(file.has_metadata("tokenizer.ggml.tokens"),
                file.path() << ": в метаданных нет tokenizer.ggml.tokens");
  const GgufValue& tokens_value = file.metadata_at("tokenizer.ggml.tokens");
  LLM_CHECK_MSG(tokens_value.is_array(),
                file.path() << ": tokenizer.ggml.tokens не массив");
  const std::size_t count = tokens_value.array_size();
  LLM_CHECK_MSG(count > 0, file.path() << ": словарь GGUF пуст");
  std::vector<std::string> tokens;
  tokens.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    tokens.push_back(tokens_value.at(i).as_string());
  }

  std::vector<int32_t> token_types(count, 1);
  if (file.has_metadata("tokenizer.ggml.token_type")) {
    const GgufValue& types_value = file.metadata_at("tokenizer.ggml.token_type");
    LLM_CHECK_MSG(types_value.is_array() && types_value.array_size() == count,
                  file.path() << ": в tokenizer.ggml.token_type "
                               << types_value.array_size() << " значений, а "
                               << "токенов " << count);
    for (std::size_t i = 0; i < count; ++i) {
      const int64_t type = types_value.at(i).as_int64();
      LLM_CHECK_MSG(type >= 0 && type <= 255,
                    file.path() << ": тип токена " << i << " = " << type
                                 << " вне диапазона 0..255");
      token_types[i] = static_cast<int32_t>(type);
    }
  }

  if (gemma4) {
    LLM_CHECK_MSG(file.has_metadata("tokenizer.ggml.merges"),
                  file.path() << ": в метаданных нет tokenizer.ggml.merges — "
                                 "без слияний Gemma 4 не восстановить");
    const GgufValue& merges_value = file.metadata_at("tokenizer.ggml.merges");
    LLM_CHECK_MSG(merges_value.is_array(),
                  file.path() << ": tokenizer.ggml.merges не массив");
    std::vector<std::string> merges;
    merges.reserve(merges_value.array_size());
    for (std::size_t i = 0; i < merges_value.array_size(); ++i) {
      merges.push_back(merges_value.at(i).as_string());
    }
    int32_t unk_id = -1;
    if (file.has_metadata("tokenizer.ggml.unknown_token_id")) {
      const uint64_t value =
          file.metadata_at("tokenizer.ggml.unknown_token_id").as_uint64();
      LLM_CHECK_MSG(value < count,
                    file.path() << ": unknown_token_id=" << value
                                 << " вне словаря размера " << count);
      unk_id = static_cast<int32_t>(value);
    }
    return HfTokenizer::from_gguf_gemma4(tokens, merges, token_types, unk_id);
  }

  if (sentencepiece) {
    LLM_CHECK_MSG(file.has_metadata("tokenizer.ggml.scores"),
                  file.path() << ": в метаданных нет tokenizer.ggml.scores — "
                                 "порядок слияний SentencePiece не восстановить");
    const GgufValue& scores_value = file.metadata_at("tokenizer.ggml.scores");
    LLM_CHECK_MSG(scores_value.is_array() &&
                      scores_value.array_size() == count,
                  file.path() << ": в tokenizer.ggml.scores "
                               << scores_value.array_size() << " значений, а "
                               << "токенов " << count);
    std::vector<float> scores(count, 0.0f);
    for (std::size_t i = 0; i < count; ++i) {
      scores[i] = static_cast<float>(scores_value.at(i).as_double());
    }

    int32_t unk_id = -1;
    if (file.has_metadata("tokenizer.ggml.unknown_token_id")) {
      const uint64_t value =
          file.metadata_at("tokenizer.ggml.unknown_token_id").as_uint64();
      LLM_CHECK_MSG(value < count,
                    file.path() << ": unknown_token_id=" << value
                                 << " вне словаря размера " << count);
      unk_id = static_cast<int32_t>(value);
    }
    return HfTokenizer::from_gguf_vocab(tokens, scores, token_types, unk_id);
  }

  // Байтовый BPE (tokenizer.ggml.model = "gpt2"): слияния лежат отдельным
  // массивом строк «левое правое» в байтовом алфавите GPT-2.
  LLM_CHECK_MSG(file.has_metadata("tokenizer.ggml.merges"),
                file.path() << ": в метаданных нет tokenizer.ggml.merges — "
                               "без слияний байтовый BPE не восстановить");
  const GgufValue& merges_value = file.metadata_at("tokenizer.ggml.merges");
  LLM_CHECK_MSG(merges_value.is_array(),
                file.path() << ": tokenizer.ggml.merges не массив");
  std::vector<std::string> merges;
  merges.reserve(merges_value.array_size());
  for (std::size_t i = 0; i < merges_value.array_size(); ++i) {
    merges.push_back(merges_value.at(i).as_string());
  }

  // Точное правило нашего .bpe хранится в отдельном ключе llm.bpe_pre:
  // стандартный tokenizer.ggml.pre="gpt-2" описывает regex GPT-2, который
  // режет пунктуацию и юникод иначе. У Qwen в tokenizer.ggml.pre стоит
  // "qwen2"/"qwen3"/"qwen35" — своё правило, где цифра всегда отдельный кусок
  // (а у Qwen3.5 комбинирующие метки входят в буквенный кусок).
  PretokenizeRule rule = PretokenizeRule::kGpt2;
  bool explicit_pre = false;
  if (file.has_metadata("llm.bpe_pre")) {
    explicit_pre = true;
    const std::string pre = file.get_string("llm.bpe_pre");
    if (pre == "llm-bpe") {
      rule = PretokenizeRule::kLlmBpe;
    } else {
      LLM_CHECK_MSG(false, file.path() << ": llm.bpe_pre=\"" << pre
                                        << "\" не поддержан");
    }
  } else if (file.has_metadata("tokenizer.ggml.pre")) {
    explicit_pre = true;
    const std::string pre = file.get_string("tokenizer.ggml.pre");
    if (pre == "qwen2" || pre == "qwen3") {
      rule = PretokenizeRule::kQwen2;
    } else if (pre == "qwen35") {
      rule = PretokenizeRule::kQwen35;
    } else if (pre != "gpt-2" && pre != "gpt2") {
      LLM_CHECK_MSG(false, file.path() << ": tokenizer.ggml.pre=\"" << pre
                                        << "\" не поддержан (умеем gpt-2, "
                                           "qwen2/qwen3/qwen35 и llm-bpe)");
    }
  }
  // Старые Qwen1.5/Qwen2 GGUF не пишут tokenizer.ggml.pre, хотя их
  // tokenizer.json использует то же правило Qwen2 (цифра отдельным куском).
  if (!explicit_pre && file.has_metadata("general.architecture")) {
    const std::string arch = file.get_string("general.architecture");
    if (arch == "qwen2" || arch == "qwen3") {
      rule = PretokenizeRule::kQwen2;
    } else if (arch == "qwen35") {
      rule = PretokenizeRule::kQwen35;
    }
  }
  return HfTokenizer::from_gguf_bpe(tokens, merges, token_types, rule);
}

}  // namespace serialize
}  // namespace llm
