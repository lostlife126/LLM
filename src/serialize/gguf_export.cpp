#include "serialize/gguf_export.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "core/check.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_import.h"
#include "tokenizer/utf8.h"

namespace llm {
namespace serialize {
namespace {

std::string detect_arch(const nn::ModelConfig& config) {
  LLM_CHECK_MSG(config.position == nn::PositionKind::kRope && !config.post_norm,
                "экспорт в GGUF поддержан только для Gemma 1-4, Qwen2/Qwen2.5, "
                "Qwen3 и Qwen3.5 (RoPE; без пост-нормировки)");
  LLM_CHECK_MSG(!config.uses_experimental_modules(),
                "исследовательские модули (memory, segment, phasor, hyper, "
                "branch, register) в GGUF не записываются");
  LLM_CHECK_MSG(!config.uses_unexportable_attention(),
                "выходной гейт внимания и скалярный частичный RoPE без "
                "раскладки Qwen3.5 в GGUF не записываются");
  if (config.has_qwen35_features()) {
    LLM_CHECK_MSG(config.norm == nn::NormKind::kRmsNorm &&
                      config.ffn == nn::FfnKind::kSwiGlu &&
                      config.qk_norm && !config.attention_bias &&
                      !config.mlp_bias && !config.sandwich_norm &&
                      !config.scale_embeddings,
                  "экспорт Qwen3.5 требует обычный RMSNorm, SwiGLU, QK-норму "
                  "без bias");
    LLM_CHECK_MSG(config.linear_value_head_dim ==
                      config.linear_key_head_dim,
                  "GGUF qwen35 поддерживает только linear_key_head_dim == "
                  "linear_value_head_dim");
    return "qwen35";
  }
  if (!config.has_gemma4_features() && config.norm == nn::NormKind::kRmsNorm &&
      config.qk_norm && !config.attention_bias) {
    LLM_CHECK_MSG(config.ffn == nn::FfnKind::kSwiGlu &&
                      !config.scale_embeddings && !config.sandwich_norm,
                  "экспорт Qwen3 требует SwiGLU, без масштаба эмбеддингов и "
                  "сэндвич-нормировки");
    LLM_CHECK_MSG(config.attn_logit_softcapping == 0.0f &&
                      config.final_logit_softcapping == 0.0f &&
                      config.sliding_window == 0 &&
                      config.sliding_window_pattern == 0 &&
                      config.rope_local_theta == 0.0f &&
                      config.attn_scale_scalar == 0.0f,
                  "у Qwen3 dense нет softcap, скользящего окна, локальной "
                  "частоты RoPE и отдельного масштаба внимания");
    return "qwen3";
  }
  if (!config.has_gemma4_features() && config.norm == nn::NormKind::kRmsNorm &&
      config.attention_bias && !config.qk_norm) {
    LLM_CHECK_MSG(config.ffn == nn::FfnKind::kSwiGlu &&
                      !config.scale_embeddings && !config.sandwich_norm,
                  "экспорт Qwen2/Qwen2.5 требует SwiGLU, без QK-нормы, "
                  "масштаба эмбеддингов и сэндвич-нормировки");
    LLM_CHECK_MSG(config.attn_logit_softcapping == 0.0f &&
                      config.final_logit_softcapping == 0.0f &&
                      config.rope_local_theta == 0.0f &&
                      config.attn_scale_scalar == 0.0f,
                  "у Qwen2/Qwen2.5 нет softcap, локальной частоты RoPE и "
                  "отдельного масштаба внимания");
    return "qwen2";
  }
  LLM_CHECK_MSG(config.ffn == nn::FfnKind::kGeGlu &&
                    config.scale_embeddings,
                "экспорт в GGUF поддержан только для Gemma 1-4 "
                "(RoPE, GeGLU, масштаб эмбеддингов)");
  LLM_CHECK_MSG(!config.mlp_bias,
                "mlp_bias экспортируется в GGUF только для Qwen2/Qwen3");
  if (config.has_gemma4_features()) {
    LLM_CHECK_MSG(!config.uses_rope_scaling(),
                  "rope_scaling у Gemma 4 задаётся тензором rope_freqs");
    LLM_CHECK_MSG(config.norm == nn::NormKind::kRmsNorm &&
                      config.sandwich_norm && config.qk_norm,
                  "экспорт Gemma 4 требует обычный RMSNorm, сэндвич-нормировку "
                  "и QK-норму");
    LLM_CHECK_MSG(config.attn_logit_softcapping == 0.0f,
                  "у Gemma 4 нет attn_logit_softcapping");
    LLM_CHECK_MSG(std::fabs(config.attn_scale_scalar - 1.0f) <= 1e-6f,
                  "у Gemma 4 масштаб внимания 1.0");
    return "gemma4";
  }
  LLM_CHECK_MSG(config.norm == nn::NormKind::kGemmaRmsNorm,
                "экспорт в GGUF поддержан только для Gemma 1-3 "
                "(Gemma RMSNorm)");
  LLM_CHECK_MSG(!config.qk_norm || config.sandwich_norm,
                "QK-норма Gemma 3 поддержана только вместе с "
                "сэндвич-нормировками");

  // Gemma 2 и 3 различаются сэндвич-нормировками и QK-нормой: у Gemma 2
  // сэндвич есть, QK-нормы нет; у Gemma 3 есть обе; у Gemma 1 нет ни того,
  // ни другого.
  const std::string arch = config.qk_norm
                               ? "gemma3"
                               : (config.sandwich_norm ? "gemma2" : "gemma");
  LLM_CHECK_MSG(!config.uses_rope_scaling() || arch == "gemma3",
                "rope_scaling экспортируется в GGUF только для Gemma 3 и "
                "Qwen2/Qwen3");

  // В GGUF нет query_pre_attn_scalar: наш раннер и импорт выводят масштаб
  // внимания как 1/sqrt(head_dim) (0 в поле), кроме 27B-моделей, где
  // берётся 1/sqrt(d_model/n_heads). По умолчанию в пресетах Gemma 2/3
  // стоит именно head_dim — это эквивалентно нулю, его и разрешаем.
  if (std::fabs(config.attn_scale_scalar) > 1e-6f) {
    const float head = static_cast<float>(config.head_dim());
    const bool same_as_head =
        std::fabs(config.attn_scale_scalar - head) <=
        1e-3f * std::max(1.0f, head);
    const bool special_27b =
        ((arch == "gemma2" && config.n_layers == 46) ||
         (arch == "gemma3" && config.n_layers == 62)) &&
        std::fabs(config.attn_scale_scalar -
                  static_cast<float>(config.d_model) /
                      static_cast<float>(config.n_heads)) <= 1e-3f;
    LLM_CHECK_MSG(same_as_head || special_27b,
                  "GGUF не хранит query_pre_attn_scalar: attn_scale_scalar="
                      << config.attn_scale_scalar
                      << " экспортируется только если он равен head_dim "
                         "(эквивалентно нулю) или правилу 27B-моделей");
  }

  if (arch == "gemma") {
    LLM_CHECK_MSG(config.attn_logit_softcapping == 0.0f &&
                      config.final_logit_softcapping == 0.0f &&
                      config.sliding_window == 0 &&
                      config.sliding_window_pattern == 0 &&
                      config.rope_local_theta == 0.0f,
                  "у Gemma 1 не бывает softcap, скользящего окна и локальной "
                  "частоты RoPE — это поля Gemma 2/3");
  }
  if (arch == "gemma2") {
    LLM_CHECK_MSG(config.rope_local_theta == 0.0f,
                  "локальная частота RoPE — признак Gemma 3, а не Gemma 2");
  }
  return arch;
}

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

std::vector<float> flat_values(const Tensor& tensor) {
  const Tensor dense = tensor.contiguous();
  return std::vector<float>(dense.data(), dense.data() + dense.numel());
}

Tensor tensor_from_values(const std::vector<float>& values,
                          const std::vector<int64_t>& dims) {
  Tensor tensor = Tensor::uninitialized(Shape(dims));
  LLM_CHECK_EQ(tensor.numel(), static_cast<int64_t>(values.size()));
  std::copy(values.begin(), values.end(), tensor.data());
  return tensor;
}

Tensor parameter_tensor(std::vector<nn::NamedParameter>* parameters,
                        const std::string& name) {
  for (std::size_t i = 0; i < parameters->size(); ++i) {
    if ((*parameters)[i].name == name) {
      return (*parameters)[i].value->value().contiguous();
    }
  }
  LLM_CHECK_MSG(false, "в модели нет параметра " << name);
  return Tensor();
}

std::vector<float> parameter_values(std::vector<nn::NamedParameter>* parameters,
                                    const std::string& name) {
  return flat_values(parameter_tensor(parameters, name));
}

// Байтовый алфавит GPT-2: печатные байты отображаются в себя, остальные — в
// кодовые точки начиная с U+0100 по порядку. Тот же правило строит и
// HfTokenizer::build_byte_alphabet.
std::vector<std::string> build_gpt2_symbols() {
  std::vector<std::string> symbols(256);
  uint32_t next = 256;
  for (int byte = 0; byte < 256; ++byte) {
    const bool printable =
        (byte >= '!' && byte <= '~') || (byte >= 0xA1 && byte <= 0xAC) ||
        (byte >= 0xAE && byte <= 0xFF);
    const uint32_t code =
        printable ? static_cast<uint32_t>(byte) : next++;
    append_utf8(code, &symbols[static_cast<std::size_t>(byte)]);
  }
  return symbols;
}

std::string alphabet_of_bytes(const std::string& bytes,
                              const std::vector<std::string>& symbols) {
  std::string out;
  out.reserve(bytes.size() * 2);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    out += symbols[static_cast<std::size_t>(
        static_cast<unsigned char>(bytes[i]))];
  }
  return out;
}

}  // namespace

GgufExportInfo export_gguf_model(nn::Model* model, const Bpe& tokenizer,
                                 const std::string& output_path,
                                 GgufQuant quant, const std::string& name) {
  LLM_CHECK(model != nullptr);
  const nn::ModelConfig& config = model->config();
  const std::string arch = detect_arch(config);
  const bool gemma2 = arch == "gemma2";
  const bool gemma3 = arch == "gemma3";
  const bool gemma4 = arch == "gemma4";
  const bool qwen2 = arch == "qwen2";
  const bool qwen3 = arch == "qwen3";
  const bool qwen35 = arch == "qwen35";
  LLM_CHECK_MSG(tokenizer.vocab_size() <= config.vocab_size,
                "в словаре " << tokenizer.vocab_size()
                             << " токенов, а модель знает "
                             << config.vocab_size);

  // У Gemma 4 размерность головы своя у SWA и глобальных слоёв; в GGUF
  // attention.key_length — глобальная, key_length_swa — у скользящего окна.
  int64_t head_dim = config.head_dim();
  int64_t swa_head_dim = head_dim;
  if (gemma4) {
    bool found_global = false;
    bool found_swa = false;
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      const int64_t hd = config.layer_head_dim_at(layer);
      if (config.layer_is_sliding(layer)) {
        if (!found_swa) {
          swa_head_dim = hd;
          found_swa = true;
        }
      } else if (!found_global) {
        head_dim = hd;
        found_global = true;
      }
    }
    if (!found_swa) {
      swa_head_dim = head_dim;
    }
  }
  // У Gemma 1-3 нормировки в GGUF хранят (1 + w); у Gemma 4 — обычный вес.
  const bool norm_shift = config.norm == nn::NormKind::kGemmaRmsNorm;
  const int64_t d_model = config.d_model;
  const int64_t vocab_size = config.vocab_size;
  std::vector<nn::NamedParameter> parameters = model->parameters();

  GgufWriter writer(output_path);
  writer.add_u32("general.alignment", 32);
  writer.add_string("general.architecture", arch);
  writer.add_string("general.name",
                    name.empty() ? std::string("llm-") + arch : name);
  if (quant == GgufQuant::kQ4_0 || quant == GgufQuant::kQ8_0) {
    writer.add_u32("general.quantization_version", 2);
  }

  const std::string prefix = arch + ".";
  writer.add_u32(prefix + "context_length",
                 static_cast<uint32_t>(config.max_seq_len));
  writer.add_u32(prefix + "block_count",
                 static_cast<uint32_t>(config.n_layers));
  writer.add_u32(prefix + "embedding_length",
                 static_cast<uint32_t>(d_model));
  if (gemma4 && !config.layer_ffn_hidden.empty()) {
    std::vector<int32_t> widths;
    widths.reserve(static_cast<std::size_t>(config.n_layers));
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      widths.push_back(static_cast<int32_t>(config.layer_ffn_hidden_at(layer)));
    }
    writer.add_i32_array(prefix + "feed_forward_length", widths);
  } else {
    writer.add_u32(prefix + "feed_forward_length",
                   static_cast<uint32_t>(config.ffn_hidden));
  }
  writer.add_u32(prefix + "attention.head_count",
                 static_cast<uint32_t>(config.n_heads));
  writer.add_u32(prefix + "attention.head_count_kv",
                 static_cast<uint32_t>(config.n_kv_heads));
  writer.add_u32(prefix + "attention.key_length",
                 static_cast<uint32_t>(head_dim));
  writer.add_u32(prefix + "attention.value_length",
                 static_cast<uint32_t>(head_dim));
  writer.add_f32(prefix + "attention.layer_norm_rms_epsilon",
                 config.norm_eps);
  writer.add_f32(prefix + "rope.freq_base", config.rope_theta);
  if (config.rope_scaling == nn::ModelConfig::RopeScalingKind::kLinear) {
    writer.add_string(prefix + "rope.scaling.type", "linear");
    writer.add_f32(prefix + "rope.scaling.factor",
                   config.rope_scaling_factor);
  } else if (config.rope_scaling == nn::ModelConfig::RopeScalingKind::kYarn) {
    writer.add_string(prefix + "rope.scaling.type", "yarn");
    writer.add_f32(prefix + "rope.scaling.factor",
                   config.rope_scaling_factor);
    writer.add_u32(prefix + "rope.scaling.original_context_length",
                   static_cast<uint32_t>(config.rope_scaling_original_max));
    writer.add_f32(prefix + "rope.scaling.yarn_beta_fast",
                   config.rope_beta_fast);
    writer.add_f32(prefix + "rope.scaling.yarn_beta_slow",
                   config.rope_beta_slow);
    writer.add_f32(prefix + "rope.scaling.attn_factor",
                   config.rope_attention_factor);
  } else if (config.rope_scaling ==
             nn::ModelConfig::RopeScalingKind::kLlama3) {
    writer.add_string(prefix + "rope.scaling.type", "llama3");
    writer.add_f32(prefix + "rope.scaling.factor",
                   config.rope_scaling_factor);
    writer.add_u32(prefix + "rope.scaling.original_context_length",
                   static_cast<uint32_t>(config.rope_scaling_original_max));
    // llama.cpp для llama3 знает fixed low/high (1 и 4); если у модели
    // пороги другие, кладём их отдельными ключами, чтобы импорт был точным.
    if (config.rope_low_freq_factor != 1.0f) {
      writer.add_f32(prefix + "rope.scaling.low_freq_factor",
                     config.rope_low_freq_factor);
    }
    if (config.rope_high_freq_factor != 4.0f) {
      writer.add_f32(prefix + "rope.scaling.high_freq_factor",
                     config.rope_high_freq_factor);
    }
  }
  if (qwen35) {
    const int64_t rope_dim =
        config.partial_rope_dim > 0 ? config.partial_rope_dim : head_dim;
    const int64_t interval =
        config.full_attention_interval > 0 ? config.full_attention_interval
                                           : 4;
    writer.add_u32(prefix + "rope.dimension_count",
                   static_cast<uint32_t>(rope_dim));
    writer.add_u32(prefix + "full_attention_interval",
                   static_cast<uint32_t>(interval));
    writer.add_u32(prefix + "ssm.conv_kernel",
                   static_cast<uint32_t>(config.linear_conv_kernel));
    writer.add_u32(prefix + "ssm.group_count",
                   static_cast<uint32_t>(config.linear_num_key_heads));
    writer.add_u32(prefix + "ssm.inner_size",
                   static_cast<uint32_t>(config.linear_value_dim()));
    writer.add_u32(prefix + "ssm.state_size",
                   static_cast<uint32_t>(config.linear_key_head_dim));
    writer.add_u32(prefix + "ssm.time_step_rank",
                   static_cast<uint32_t>(config.linear_num_value_heads));
    std::vector<uint8_t> recurrent(static_cast<std::size_t>(config.n_layers),
                                   0);
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      recurrent[static_cast<std::size_t>(layer)] =
          config.layer_is_linear_attention(layer) ? 1 : 0;
    }
    writer.add_bool_array(prefix + "attention.recurrent_layers", recurrent);
  }
  if (qwen2 || qwen3) {
    writer.add_u32(prefix + "rope.dimension_count",
                   static_cast<uint32_t>(head_dim));
    if (qwen2 && config.sliding_window > 0) {
      writer.add_u32(prefix + "attention.sliding_window",
                     static_cast<uint32_t>(config.sliding_window));
      std::vector<uint8_t> pattern(static_cast<std::size_t>(config.n_layers),
                                   0);
      for (int64_t layer = 0; layer < config.n_layers; ++layer) {
        pattern[static_cast<std::size_t>(layer)] =
            config.layer_is_sliding(layer) ? 1 : 0;
      }
      writer.add_bool_array(prefix + "attention.sliding_window_pattern",
                            pattern);
    }
  } else if (gemma4) {
    writer.add_u32(prefix + "attention.key_length_swa",
                   static_cast<uint32_t>(swa_head_dim));
    writer.add_u32(prefix + "attention.value_length_swa",
                   static_cast<uint32_t>(swa_head_dim));
    writer.add_u32(prefix + "attention.sliding_window",
                   static_cast<uint32_t>(config.sliding_window));
    std::vector<uint8_t> pattern(static_cast<std::size_t>(config.n_layers), 0);
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      pattern[static_cast<std::size_t>(layer)] =
          config.layer_is_sliding(layer) ? 1 : 0;
    }
    writer.add_bool_array(prefix + "attention.sliding_window_pattern",
                          pattern);
    writer.add_u32(prefix + "attention.shared_kv_layers",
                   static_cast<uint32_t>(config.shared_kv_layers));
    writer.add_f32(prefix + "final_logit_softcapping",
                   config.final_logit_softcapping);
    writer.add_f32(prefix + "rope.freq_base_swa", config.rope_local_theta);
    writer.add_u32(prefix + "embedding_length_per_layer_input",
                   static_cast<uint32_t>(config.ple_dim));
  } else if (gemma2 || gemma3) {
    writer.add_f32(prefix + "attn_logit_softcapping",
                   config.attn_logit_softcapping);
    writer.add_f32(prefix + "final_logit_softcapping",
                   config.final_logit_softcapping);
    writer.add_u32(prefix + "attention.sliding_window",
                   static_cast<uint32_t>(config.sliding_window));
    if (config.sliding_window > 0) {
      writer.add_u32(prefix + "attention.sliding_window_pattern",
                     static_cast<uint32_t>(config.sliding_window_pattern));
    }
    if (gemma3) {
      writer.add_f32(prefix + "rope.freq_base_swa", config.rope_local_theta);
    }
  }

  // --- токенизатор: наш .bpe как GGUF gpt2 ---
  const std::vector<std::string> symbols = build_gpt2_symbols();
  const int64_t vocab = tokenizer.vocab_size();
  std::vector<std::string> tokens;
  std::vector<int32_t> token_types;
  tokens.reserve(static_cast<std::size_t>(vocab));
  token_types.reserve(static_cast<std::size_t>(vocab));
  for (int64_t id = 0; id < vocab; ++id) {
    if (id < Bpe::kByteTokenCount) {
      tokens.push_back(symbols[static_cast<std::size_t>(id)]);
      token_types.push_back(1);
    } else if (id == Bpe::kBos) {
      tokens.push_back("<bos>");
      token_types.push_back(3);
    } else if (id == Bpe::kEos) {
      tokens.push_back("<eos>");
      token_types.push_back(3);
    } else if (id == Bpe::kPad) {
      tokens.push_back("<pad>");
      token_types.push_back(3);
    } else {
      tokens.push_back(alphabet_of_bytes(
          tokenizer.token_bytes(static_cast<int32_t>(id)), symbols));
      token_types.push_back(1);
    }
  }

  std::vector<std::string> merges;
  merges.reserve(static_cast<std::size_t>(tokenizer.merge_count()));
  for (int32_t rank = 0; rank < tokenizer.merge_count(); ++rank) {
    int32_t left = 0;
    int32_t right = 0;
    tokenizer.merge_pair(rank, &left, &right);
    const std::string left_text =
        alphabet_of_bytes(tokenizer.token_bytes(left), symbols);
    const std::string right_text =
        alphabet_of_bytes(tokenizer.token_bytes(right), symbols);
    LLM_CHECK_MSG(!left_text.empty() && !right_text.empty(),
                  "слияние " << rank << " ссылается на служебный токен без "
                                 "байтового представления");
    merges.push_back(left_text + " " + right_text);
  }

  writer.add_string("tokenizer.ggml.model", "gpt2");
  writer.add_string("tokenizer.ggml.pre", "gpt-2");
  writer.add_string("llm.bpe_pre", "llm-bpe");
  writer.add_string_array("tokenizer.ggml.tokens", tokens);
  writer.add_string_array("tokenizer.ggml.merges", merges);
  writer.add_i32_array("tokenizer.ggml.token_type", token_types);
  writer.add_u32("tokenizer.ggml.bos_token_id",
                 static_cast<uint32_t>(Bpe::kBos));
  writer.add_u32("tokenizer.ggml.eos_token_id",
                 static_cast<uint32_t>(Bpe::kEos));
  writer.add_u32("tokenizer.ggml.padding_token_id",
                 static_cast<uint32_t>(Bpe::kPad));

  // --- веса ---
  const GgufQuant embed_quant =
      quant == GgufQuant::kQ4_0 ? GgufQuant::kQ8_0 : quant;

  const auto add_norm = [&](const std::string& parameter,
                            const std::string& tensor_name, int64_t length) {
    std::vector<float> values = parameter_values(&parameters, parameter);
    LLM_CHECK_EQ(static_cast<int64_t>(values.size()), length);
    // У Gemma 1-3 в GGUF лежит готовый множитель (1 + w); у Gemma 4 —
    // обычный вес RMSNorm, без сдвига.
    if (norm_shift) {
      for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] += 1.0f;
      }
    }
    writer.add_tensor(tensor_name,
                      {static_cast<uint64_t>(length)}, std::move(values),
                      GgufQuant::kF32);
  };

  // Матрицы слоёв: при q4_0 это Q4_0 (эмбеддинги и выход — Q8_0, см.
  // embed_quant выше); в остальных режимах тот же тип, что и у всех матриц.
  const auto add_linear = [&](const std::string& parameter,
                              const std::string& tensor_name) {
    const Tensor weight = parameter_tensor(&parameters, parameter);
    LLM_CHECK_EQ(weight.rank(), 2);
    const int64_t in = weight.dim(0);
    const int64_t out = weight.dim(1);
    const Tensor transposed = transpose_matrix(weight);
    writer.add_tensor(
        tensor_name, {static_cast<uint64_t>(in), static_cast<uint64_t>(out)},
        flat_values(transposed), quant);
  };

  // token_embd пишется как есть: наша таблица (vocab, d_model) лежит в памяти
  // построчно, и dims GGUF [d_model, vocab] (ne0 = d_model) — тот же порядок.
  {
    Tensor embedding = parameter_tensor(&parameters, "token_embedding");
    LLM_CHECK_EQ(embedding.rank(), 2);
    LLM_CHECK_EQ(embedding.dim(0), vocab_size);
    LLM_CHECK_EQ(embedding.dim(1), d_model);
    writer.add_tensor(
        "token_embd.weight",
        {static_cast<uint64_t>(d_model), static_cast<uint64_t>(vocab_size)},
        flat_values(embedding), embed_quant);
  }
  add_norm("final_norm.weight", "output_norm.weight", d_model);

  if (gemma4 && config.ple_dim > 0) {
    const int64_t ple_width = config.n_layers * config.ple_dim;
    {
      Tensor ple = parameter_tensor(&parameters, "per_layer_embedding");
      LLM_CHECK_EQ(ple.rank(), 2);
      LLM_CHECK_EQ(ple.dim(0), vocab_size);
      LLM_CHECK_EQ(ple.dim(1), ple_width);
      // Таблица (vocab, n_layers * ple_dim) лежит построчно, как и
      // token_embd: dims GGUF [ple_width, vocab].
      writer.add_tensor(
          "per_layer_token_embd.weight",
          {static_cast<uint64_t>(ple_width), static_cast<uint64_t>(vocab_size)},
          flat_values(ple), embed_quant);
    }
    add_linear("per_layer_model_proj.weight", "per_layer_model_proj.weight");
    {
      std::vector<float> values =
          parameter_values(&parameters, "per_layer_proj_norm.weight");
      LLM_CHECK_EQ(static_cast<int64_t>(values.size()), config.ple_dim);
      writer.add_tensor("per_layer_proj_norm.weight",
                        {static_cast<uint64_t>(config.ple_dim)},
                        std::move(values), GgufQuant::kF32);
    }
  }
  if (gemma4 && !config.rope_freqs.empty()) {
    std::vector<float> freqs = config.rope_freqs;
    // Размер берётся ДО перемещения: порядок вычисления аргументов вызова не
    // определён, и с GCC перемещение шло первым (размер выходил нулевым).
    const uint64_t freqs_count = static_cast<uint64_t>(freqs.size());
    writer.add_tensor("rope_freqs.weight", {freqs_count}, std::move(freqs),
                      GgufQuant::kF32);
  }

  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const std::string source = "block." + std::to_string(layer) + ".";
    const std::string target = "blk." + std::to_string(layer) + ".";
    const int64_t layer_head_dim = config.layer_head_dim_at(layer);
    const bool has_kv = config.layer_has_kv(layer);
    add_norm(source + "attention_norm.weight", target + "attn_norm.weight",
             d_model);
    if (qwen35) {
      // Qwen3.5: post_attention_layernorm (у нас mlp_norm) лежит в GGUF как
      // post_attention_norm.weight; отдельного ffn_norm нет.
      add_norm(source + "mlp_norm.weight",
               target + "post_attention_norm.weight", d_model);
      if (config.layer_is_linear_attention(layer)) {
        const std::string lin = source + "linear_attention.";
        // Головы значений в GGUF — в плиточном порядке (так их ждёт llama.cpp
        // и наш раннер), у нас — сгруппированном; см.
        // qwen35_permute_value_heads. При равном числе голов ключей и
        // значений перестановки нет.
        const int64_t key_heads = config.linear_num_key_heads;
        const int64_t value_heads = config.linear_num_value_heads;
        const bool regroup = key_heads != value_heads;
        const int64_t per_key = regroup ? value_heads / key_heads : 1;
        const int64_t value_head_dim = config.linear_value_head_dim;
        const auto tile = [&](const Tensor& value, int64_t axis,
                              int64_t offset, int64_t head_size) {
          return regroup ? qwen35_permute_value_heads(
                               value, axis, offset, key_heads, per_key,
                               head_size, true)
                         : value;
        };
        const auto add_tiled_linear = [&](const std::string& parameter,
                                          const std::string& tensor_name,
                                          int64_t axis, int64_t offset,
                                          int64_t head_size) {
          const Tensor weight = parameter_tensor(&parameters, parameter);
          LLM_CHECK_EQ(weight.rank(), 2);
          const int64_t in = weight.dim(0);
          const int64_t out = weight.dim(1);
          const Tensor transposed =
              tile(transpose_matrix(weight), axis, offset, head_size);
          writer.add_tensor(
              tensor_name,
              {static_cast<uint64_t>(in), static_cast<uint64_t>(out)},
              flat_values(transposed), quant);
        };
        add_tiled_linear(lin + "qkv.weight", target + "attn_qkv.weight", 0,
                         2 * config.linear_key_dim(), value_head_dim);
        add_tiled_linear(lin + "z.weight", target + "attn_gate.weight", 0, 0,
                         value_head_dim);
        add_tiled_linear(lin + "alpha.weight", target + "ssm_alpha.weight", 0,
                         0, 1);
        add_tiled_linear(lin + "beta.weight", target + "ssm_beta.weight", 0, 0,
                         1);
        add_tiled_linear(lin + "out.weight", target + "ssm_out.weight", 1, 0,
                         value_head_dim);
        {
          std::vector<float> conv = parameter_values(
              &parameters, lin + "conv1d.weight");
          LLM_CHECK_EQ(
              static_cast<int64_t>(conv.size()),
              config.linear_conv_dim() * config.linear_conv_kernel);
          conv = flat_values(tile(
              tensor_from_values(conv, {config.linear_conv_dim(),
                                        config.linear_conv_kernel}),
              0, 2 * config.linear_key_dim(), value_head_dim));
          writer.add_tensor(
              target + "ssm_conv1d.weight",
              {static_cast<uint64_t>(config.linear_conv_kernel),
               static_cast<uint64_t>(config.linear_conv_dim())},
              std::move(conv), GgufQuant::kF32);
        }
        {
          std::vector<float> dt =
              parameter_values(&parameters, lin + "dt_bias");
          dt = flat_values(tile(tensor_from_values(dt, {value_heads}), 0, 0, 1));
          writer.add_tensor(
              target + "ssm_dt.bias",
              {static_cast<uint64_t>(config.linear_num_value_heads)},
              std::move(dt), GgufQuant::kF32);
        }
        {
          std::vector<float> a =
              parameter_values(&parameters, lin + "a_log");
          LLM_CHECK_EQ(static_cast<int64_t>(a.size()),
                       config.linear_num_value_heads);
          for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = -std::exp(a[i]);
          }
          a = flat_values(tile(tensor_from_values(a, {value_heads}), 0, 0, 1));
          writer.add_tensor(
              target + "ssm_a",
              {static_cast<uint64_t>(config.linear_num_value_heads)},
              std::move(a), GgufQuant::kF32);
        }
        {
          std::vector<float> norm =
              parameter_values(&parameters, lin + "norm.weight");
          writer.add_tensor(
              target + "ssm_norm.weight",
              {static_cast<uint64_t>(config.linear_value_head_dim)},
              std::move(norm), GgufQuant::kF32);
        }
      } else {
        const auto add_q35_qk = [&](const std::string& parameter,
                                    const std::string& tensor_name,
                                    int64_t heads, bool with_gate) {
          const Tensor weight = parameter_tensor(&parameters, parameter);
          LLM_CHECK_EQ(weight.rank(), 2);
          const int64_t in = weight.dim(0);
          const int64_t out = weight.dim(1);
          const Tensor transposed = transpose_matrix(weight);
          const Tensor halved = qwen35_pairs_to_halves(
              transposed, heads, layer_head_dim, config.partial_rope_dim,
              with_gate);
          writer.add_tensor(
              tensor_name,
              {static_cast<uint64_t>(in), static_cast<uint64_t>(out)},
              flat_values(halved), quant);
        };
        add_q35_qk(source + "attention.query.weight", target + "attn_q.weight",
                   config.n_heads, config.attn_output_gate);
        add_q35_qk(source + "attention.key.weight", target + "attn_k.weight",
                   config.n_kv_heads, false);
        add_linear(source + "attention.value.weight",
                   target + "attn_v.weight");
        add_linear(source + "attention.output.weight",
                   target + "attn_output.weight");
        const auto add_q35_norm = [&](const std::string& parameter,
                                      const std::string& tensor_name) {
          std::vector<float> values = parameter_values(&parameters, parameter);
          const Tensor vector =
              tensor_from_values(values, {layer_head_dim});
          const Tensor halved = qwen35_pairs_to_halves_vector(
              vector, layer_head_dim, config.partial_rope_dim);
          writer.add_tensor(tensor_name,
                            {static_cast<uint64_t>(layer_head_dim)},
                            flat_values(halved), GgufQuant::kF32);
        };
        add_q35_norm(source + "attention.query_norm",
                     target + "attn_q_norm.weight");
        add_q35_norm(source + "attention.key_norm",
                     target + "attn_k_norm.weight");
      }
      add_linear(source + "mlp.gate.weight", target + "ffn_gate.weight");
      add_linear(source + "mlp.up.weight", target + "ffn_up.weight");
      add_linear(source + "mlp.down.weight", target + "ffn_down.weight");
      continue;
    }
    if (config.sandwich_norm) {
      add_norm(source + "post_attention_norm.weight",
               target + "post_attention_norm.weight", d_model);
    }
    {
      const Tensor weight =
          parameter_tensor(&parameters, source + "attention.query.weight");
      LLM_CHECK_EQ(weight.rank(), 2);
      const int64_t in = weight.dim(0);
      const int64_t out = weight.dim(1);
      const Tensor transposed = transpose_matrix(weight);
      // Q/K и у Gemma, и у Qwen3 в GGUF хранятся половинками (llama.cpp
      // вращает их NEOX; проверено на реальной Qwen3-0.6B).
      const Tensor halves =
          pairs_to_halves(transposed, config.n_heads, layer_head_dim);
      writer.add_tensor(
          target + "attn_q.weight",
          {static_cast<uint64_t>(in), static_cast<uint64_t>(out)},
          flat_values(halves), quant);
    }
    if (has_kv) {
      const Tensor weight =
          parameter_tensor(&parameters, source + "attention.key.weight");
      LLM_CHECK_EQ(weight.rank(), 2);
      const int64_t in = weight.dim(0);
      const int64_t out = weight.dim(1);
      const Tensor transposed = transpose_matrix(weight);
      const Tensor halves =
          pairs_to_halves(transposed, config.n_kv_heads, layer_head_dim);
      writer.add_tensor(
          target + "attn_k.weight",
          {static_cast<uint64_t>(in), static_cast<uint64_t>(out)},
          flat_values(halves), quant);
    }
    if (config.qk_norm) {
      const auto add_qk_norm = [&](const std::string& parameter,
                                   const std::string& tensor_name) {
        std::vector<float> values = parameter_values(&parameters, parameter);
        LLM_CHECK_EQ(static_cast<int64_t>(values.size()), layer_head_dim);
        const Tensor vector =
            tensor_from_values(values, {layer_head_dim});
        const Tensor halves = pairs_to_halves_vector(vector, layer_head_dim);
        std::vector<float> out = flat_values(halves);
        if (norm_shift) {
          for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += 1.0f;
          }
        }
        writer.add_tensor(tensor_name,
                          {static_cast<uint64_t>(layer_head_dim)},
                          std::move(out), GgufQuant::kF32);
      };
      add_qk_norm(source + "attention.query_norm",
                  target + "attn_q_norm.weight");
      if (has_kv) {
        add_qk_norm(source + "attention.key_norm",
                    target + "attn_k_norm.weight");
      }
    }
    if (config.attention_bias) {
      {
        std::vector<float> values =
            parameter_values(&parameters, source + "attention.query.bias");
        const int64_t length = config.n_heads * layer_head_dim;
        LLM_CHECK_EQ(static_cast<int64_t>(values.size()), length);
        const Tensor vector = tensor_from_values(values, {length});
        const Tensor halves =
            pairs_to_halves_heads(vector, config.n_heads, layer_head_dim);
        writer.add_tensor(target + "attn_q.bias",
                          {static_cast<uint64_t>(length)}, flat_values(halves),
                          GgufQuant::kF32);
      }
      if (has_kv) {
        std::vector<float> values =
            parameter_values(&parameters, source + "attention.key.bias");
        const int64_t length = config.n_kv_heads * layer_head_dim;
        LLM_CHECK_EQ(static_cast<int64_t>(values.size()), length);
        const Tensor vector = tensor_from_values(values, {length});
        const Tensor halves =
            pairs_to_halves_heads(vector, config.n_kv_heads, layer_head_dim);
        writer.add_tensor(target + "attn_k.bias",
                          {static_cast<uint64_t>(length)}, flat_values(halves),
                          GgufQuant::kF32);
      }
      if (has_kv) {
        std::vector<float> values =
            parameter_values(&parameters, source + "attention.value.bias");
        const int64_t length = config.n_kv_heads * layer_head_dim;
        LLM_CHECK_EQ(static_cast<int64_t>(values.size()), length);
        writer.add_tensor(target + "attn_v.bias",
                          {static_cast<uint64_t>(length)}, std::move(values),
                          GgufQuant::kF32);
      }
    }
    if (has_kv) {
      add_linear(source + "attention.value.weight", target + "attn_v.weight");
    }
    add_linear(source + "attention.output.weight",
               target + "attn_output.weight");
    add_norm(source + "mlp_norm.weight", target + "ffn_norm.weight", d_model);
    if (config.sandwich_norm) {
      add_norm(source + "post_mlp_norm.weight", target + "post_ffw_norm.weight",
               d_model);
    }
    add_linear(source + "mlp.gate.weight", target + "ffn_gate.weight");
    add_linear(source + "mlp.up.weight", target + "ffn_up.weight");
    add_linear(source + "mlp.down.weight", target + "ffn_down.weight");
    if (config.mlp_bias) {
      const auto add_bias = [&](const std::string& parameter,
                                const std::string& name, int64_t length) {
        std::vector<float> values = parameter_values(&parameters, parameter);
        LLM_CHECK_EQ(static_cast<int64_t>(values.size()), length);
        writer.add_tensor(name, {static_cast<uint64_t>(length)},
                          std::move(values), GgufQuant::kF32);
      };
      add_bias(source + "mlp.gate.bias", target + "ffn_gate.bias",
               config.ffn_hidden);
      add_bias(source + "mlp.up.bias", target + "ffn_up.bias",
               config.ffn_hidden);
      add_bias(source + "mlp.down.bias", target + "ffn_down.bias", d_model);
    }
    if (config.ple_dim > 0) {
      add_norm(source + "ple_post_norm.weight", target + "post_norm.weight",
               d_model);
      add_linear(source + "ple_inp_gate.weight", target + "inp_gate.weight");
      add_linear(source + "ple_proj.weight", target + "proj.weight");
    }
    if (config.layer_output_scale) {
      std::vector<float> values =
          parameter_values(&parameters, source + "layer_output_scale.weight");
      LLM_CHECK_EQ(values.size(), static_cast<std::size_t>(1));
      writer.add_tensor(target + "layer_output_scale.weight",
                        {static_cast<uint64_t>(1)}, std::move(values),
                        GgufQuant::kF32);
    }
  }
  if (!config.tie_embeddings) {
    const Tensor weight = parameter_tensor(&parameters, "lm_head.weight");
    LLM_CHECK_EQ(weight.rank(), 2);
    const int64_t in = weight.dim(0);
    const int64_t out = weight.dim(1);
    const Tensor transposed = transpose_matrix(weight);
    writer.add_tensor(
        "output.weight",
        {static_cast<uint64_t>(in), static_cast<uint64_t>(out)},
        flat_values(transposed), embed_quant);
  }

  GgufExportInfo info;
  info.architecture = arch;
  info.quant = gguf_quant_name(quant);
  info.tensor_count = static_cast<int64_t>(writer.tensor_count());
  info.vocab_size = vocab;
  info.merge_count = tokenizer.merge_count();
  writer.finish();

  std::ifstream file(output_path.c_str(), std::ios::binary | std::ios::ate);
  if (file.good()) {
    const std::streamoff end = file.tellg();
    if (end > 0) {
      info.file_bytes = static_cast<uint64_t>(end);
    }
  }
  return info;
}

GgufExportInfo export_gguf(const std::string& checkpoint_path,
                           const std::string& vocab_path,
                           const std::string& output_path, GgufQuant quant,
                           const std::string& name) {
  const nn::ModelConfig config = read_config(checkpoint_path);
  nn::Model model(config, 0);
  load_checkpoint(checkpoint_path, &model);
  const Bpe tokenizer = Bpe::load(vocab_path);
  return export_gguf_model(&model, tokenizer, output_path, quant, name);
}

}  // namespace serialize
}  // namespace llm
