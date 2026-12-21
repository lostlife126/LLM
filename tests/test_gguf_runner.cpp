// Квантованный проход Gemma по GGUF: сверка с обычной float32-моделью.
//
// Синтетический GGUF собирается из детерминированных весов маленькой Gemma
// 1/2/3 в двух вариантах: все матрицы F32 и матрицы Q4_0 + эмбеддинги Q8_0.
// Затем один и тот же файл импортируется в nn::Model (эталон, веса
// деквантуются в float32) и читается GgufGemmaRunner. Логиты обеих моделей на
// одной последовательности обязаны совпасть: для F32 — с точностью float, для
// квантованного варианта — с точностью, которую даёт Q8-квантование активаций.
// Это разом проверяет и квантованные ядра, и RoPE, и внимание, и нормировки,
// и softcap/окно/QK-норму Gemma 2/3.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "core/check.h"
#include "infer/gguf_runner.h"
#include "nn/model.h"
#include "serialize/gguf.h"
#include "serialize/gguf_import.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::testing::TempFile;

void append_u32(std::string* out, uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out->push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
  }
}

void append_u64(std::string* out, uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out->push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
  }
}

void append_f32(std::string* out, float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  append_u32(out, bits);
}

void append_string(std::string* out, const std::string& value) {
  append_u64(out, value.size());
  out->append(value);
}

void append_u16(std::string* out, uint16_t value) {
  out->push_back(static_cast<char>(value & 0xFFu));
  out->push_back(static_cast<char>((value >> 8) & 0xFFu));
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

uint16_t float_to_f16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u |
                                 (mantissa != 0 ? 0x0200u : 0u));
  }
  int32_t new_exp = static_cast<int32_t>(exponent) - 127 + 15;
  if (new_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
    uint32_t half_mant = mantissa >> shift;
    if ((mantissa >> (shift - 1)) & 1u) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }
  uint32_t half_mant = mantissa >> 13;
  const uint32_t remainder = mantissa & 0x1FFFu;
  if (remainder > 0x1000u ||
      (remainder == 0x1000u && (half_mant & 1u) != 0)) {
    ++half_mant;
    if (half_mant == 0x400u) {
      half_mant = 0;
      ++new_exp;
      if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
      }
    }
  }
  return static_cast<uint16_t>(sign |
                               (static_cast<uint32_t>(new_exp) << 10) |
                               half_mant);
}

class Builder {
 public:
  void add_u32(const std::string& key, uint32_t value) {
    std::string payload;
    append_u32(&payload, value);
    add_meta(key, 4, payload);
  }

  void add_f32(const std::string& key, float value) {
    std::string payload;
    append_f32(&payload, value);
    add_meta(key, 6, payload);
  }

  void add_str(const std::string& key, const std::string& value) {
    std::string payload;
    append_string(&payload, value);
    add_meta(key, 8, payload);
  }

  void add_f32_tensor(const std::string& name,
                      const std::vector<uint64_t>& dims,
                      const std::vector<float>& values) {
    std::string bytes;
    bytes.reserve(values.size() * 4);
    for (std::size_t i = 0; i < values.size(); ++i) {
      append_f32(&bytes, values[i]);
    }
    add_tensor(name, dims, 0, bytes);
  }

  void add_f16_tensor(const std::string& name,
                      const std::vector<uint64_t>& dims,
                      const std::vector<float>& values) {
    std::string bytes;
    bytes.reserve(values.size() * 2);
    for (std::size_t i = 0; i < values.size(); ++i) {
      append_u16(&bytes, float_to_f16(values[i]));
    }
    add_tensor(name, dims, 1, bytes);
  }

  void add_bool_array(const std::string& key,
                      const std::vector<bool>& values) {
    std::string payload;
    append_u32(&payload, 7);
    append_u64(&payload, values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      payload.push_back(values[i] ? 1 : 0);
    }
    add_meta(key, 9, payload);
  }

  // Q8_0: на каждые 32 значения fp16-масштаб + 32 int8.
  void add_q8_0_tensor(const std::string& name,
                       const std::vector<uint64_t>& dims,
                       const std::vector<float>& values) {
    LLM_CHECK_EQ(dims.size(), static_cast<std::size_t>(2));
    LLM_CHECK_EQ(dims[0] % 32, static_cast<uint64_t>(0));
    LLM_CHECK_EQ(values.size(), static_cast<std::size_t>(dims[0] * dims[1]));
    std::string bytes;
    bytes.reserve(values.size() + (values.size() / 32) * 2);
    for (std::size_t block = 0; block < values.size() / 32; ++block) {
      const float* src = values.data() + block * 32;
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) {
        amax = std::max(amax, std::fabs(src[i]));
      }
      const uint16_t half_scale = float_to_f16(amax / 127.0f);
      append_u16(&bytes, half_scale);
      const float scale = llm::serialize::f16_to_float(half_scale);
      const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
      for (int i = 0; i < 32; ++i) {
        const float scaled = src[i] * inverse;
        int q = static_cast<int>(scaled >= 0.0f ? scaled + 0.5f
                                                : scaled - 0.5f);
        q = std::max(-127, std::min(127, q));
        bytes.push_back(static_cast<char>(static_cast<int8_t>(q)));
      }
    }
    add_tensor(name, dims, 8, bytes);
  }

  // Q4_0: на каждые 32 значения fp16-масштаб + 16 байт полубайтов.
  void add_q4_0_tensor(const std::string& name,
                       const std::vector<uint64_t>& dims,
                       const std::vector<float>& values) {
    LLM_CHECK_EQ(dims.size(), static_cast<std::size_t>(2));
    LLM_CHECK_EQ(dims[0] % 32, static_cast<uint64_t>(0));
    LLM_CHECK_EQ(values.size(), static_cast<std::size_t>(dims[0] * dims[1]));
    std::string bytes;
    bytes.reserve(values.size() / 2 + (values.size() / 32) * 2);
    for (std::size_t block = 0; block < values.size() / 32; ++block) {
      const float* src = values.data() + block * 32;
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) {
        amax = std::max(amax, std::fabs(src[i]));
      }
      const uint16_t half_scale = float_to_f16(amax / 7.0f);
      append_u16(&bytes, half_scale);
      const float scale = llm::serialize::f16_to_float(half_scale);
      const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
      int q[32];
      for (int i = 0; i < 32; ++i) {
        const float scaled = src[i] * inverse;
        int value = static_cast<int>(scaled >= 0.0f ? scaled + 0.5f
                                                     : scaled - 0.5f);
        value = std::max(0, std::min(15, value + 8));
        q[i] = value;
      }
      for (int j = 0; j < 16; ++j) {
        const unsigned char packed = static_cast<unsigned char>(
            (q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
        bytes.push_back(static_cast<char>(packed));
      }
    }
    add_tensor(name, dims, 2, bytes);
  }

  // Сырые байты тензора заданного типа GGML — для K-квантов, где проверяется
  // совпадение декванта раннера с деквантом gguf.cpp на произвольных блоках.
  void add_raw_tensor(const std::string& name,
                      const std::vector<uint64_t>& dims, uint32_t type,
                      const std::string& bytes) {
    add_tensor(name, dims, type, bytes);
  }

  std::string build() const {
    std::string head;
    append_u32(&head, 0x46554747u);
    append_u32(&head, 3);
    append_u64(&head, tensors_.size());
    append_u64(&head, metas_.size());
    for (std::size_t i = 0; i < metas_.size(); ++i) {
      append_string(&head, metas_[i].key);
      append_u32(&head, metas_[i].type);
      head += metas_[i].payload;
    }
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      append_string(&head, tensors_[i].name);
      append_u32(&head, static_cast<uint32_t>(tensors_[i].dims.size()));
      for (std::size_t d = 0; d < tensors_[i].dims.size(); ++d) {
        append_u64(&head, tensors_[i].dims[d]);
      }
      append_u32(&head, static_cast<uint32_t>(tensors_[i].type));
      append_u64(&head, tensors_[i].offset);
    }
    const uint64_t data_start =
        align_up(static_cast<uint64_t>(head.size()), 32);
    std::string file = head;
    file.resize(static_cast<std::size_t>(data_start), '\0');
    file += data_section_;
    return file;
  }

 private:
  struct Meta {
    std::string key;
    uint32_t type;
    std::string payload;
  };
  struct TensorDesc {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    uint64_t offset;
  };

  void add_meta(const std::string& key, uint32_t type,
                const std::string& payload) {
    Meta meta;
    meta.key = key;
    meta.type = type;
    meta.payload = payload;
    metas_.push_back(meta);
  }

  void add_tensor(const std::string& name,
                  const std::vector<uint64_t>& dims, uint32_t type,
                  const std::string& bytes) {
    TensorDesc desc;
    desc.name = name;
    desc.dims = dims;
    desc.type = type;
    desc.offset = align_up(data_section_.size(), 32);
    data_section_.resize(static_cast<std::size_t>(desc.offset), '\0');
    data_section_ += bytes;
    tensors_.push_back(desc);
  }

  std::vector<Meta> metas_;
  std::vector<TensorDesc> tensors_;
  std::string data_section_;
};

std::string write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path.c_str(), std::ios::binary);
  LLM_CHECK(out.good());
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  LLM_CHECK(out.good());
  return path;
}

ModelConfig make_config(const std::string& family) {
  ModelConfig config;
  config.vocab_size = 64;
  config.d_model = 32;
  config.n_layers = 2;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.max_seq_len = 32;
  config.ffn_hidden = 32;
  config.norm_eps = 1e-6f;
  config.init_std = 0.02f;
  config.dropout = 0.0f;
  config.z_loss_coef = 0.0f;
  config.norm = llm::nn::NormKind::kGemmaRmsNorm;
  config.position = llm::nn::PositionKind::kRope;
  config.ffn = llm::nn::FfnKind::kGeGlu;
  config.scale_embeddings = true;
  if (family == "gemma2" || family == "gemma3") {
    config.sandwich_norm = true;
    config.attn_logit_softcapping = 50.0f;
    config.final_logit_softcapping = 30.0f;
    config.sliding_window = 8;
    config.sliding_window_pattern = 2;
  }
  if (family == "gemma3") {
    config.n_layers = 3;
    config.qk_norm = true;
    config.attn_logit_softcapping = 0.0f;
    config.final_logit_softcapping = 0.0f;
    config.rope_theta = 1000000.0f;
    config.rope_local_theta = 10000.0f;
    config.sliding_window = 8;
    config.sliding_window_pattern = 2;
  }
  config.validate();
  return config;
}

Tensor get_tensor(Model* model, const std::string& name) {
  std::vector<llm::nn::NamedParameter> parameters = model->parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    if (parameters[i].name == name) {
      return parameters[i].value->value().contiguous();
    }
  }
  LLM_CHECK_MSG(false, "в модели нет параметра " << name);
  return Tensor();
}

void fill_deterministic(Model* model) {
  std::vector<llm::nn::NamedParameter> parameters = model->parameters();
  uint32_t state = 0x12345678u;
  for (std::size_t p = 0; p < parameters.size(); ++p) {
    Tensor& tensor = parameters[p].value->value();
    llm::Span<float> values = tensor.flat();
    for (std::size_t i = 0; i < values.size(); ++i) {
      state = state * 1664525u + 1013904223u;
      const float unit =
          static_cast<float>((state >> 8) & 0xFFFFu) / 65535.0f;
      values[i] = (unit - 0.5f) * 0.4f;
    }
  }
}

Tensor transpose_tensor(const Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 2);
  const int64_t rows = input.dim(0);
  const int64_t columns = input.dim(1);
  Tensor out = Tensor::uninitialized(llm::Shape({columns, rows}));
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

std::string build_model_gguf(const std::string& arch, Model* model,
                             bool quantized) {
  const ModelConfig& config = model->config();
  Builder builder;
  builder.add_str("general.architecture", arch);
  builder.add_str("general.name", "test-" + arch);
  const std::string p = arch + ".";
  builder.add_u32(p + "context_length", 512);
  builder.add_u32(p + "block_count",
                  static_cast<uint32_t>(config.n_layers));
  builder.add_u32(p + "embedding_length",
                  static_cast<uint32_t>(config.d_model));
  builder.add_u32(p + "feed_forward_length",
                  static_cast<uint32_t>(config.ffn_hidden));
  builder.add_u32(p + "attention.head_count",
                  static_cast<uint32_t>(config.n_heads));
  builder.add_u32(p + "attention.head_count_kv",
                  static_cast<uint32_t>(config.n_kv_heads));
  builder.add_u32(p + "attention.key_length",
                  static_cast<uint32_t>(config.head_dim()));
  builder.add_u32(p + "attention.value_length",
                  static_cast<uint32_t>(config.head_dim()));
  builder.add_f32(p + "attention.layer_norm_rms_epsilon", config.norm_eps);
  builder.add_f32(p + "rope.freq_base", config.rope_theta);
  if (arch != "gemma") {
    if (config.attn_logit_softcapping > 0.0f) {
      builder.add_f32(p + "attn_logit_softcapping",
                      config.attn_logit_softcapping);
    }
    if (config.final_logit_softcapping > 0.0f) {
      builder.add_f32(p + "final_logit_softcapping",
                      config.final_logit_softcapping);
    }
    if (config.sliding_window > 0) {
      builder.add_u32(p + "attention.sliding_window",
                      static_cast<uint32_t>(config.sliding_window));
      builder.add_u32(p + "attention.sliding_window_pattern",
                      static_cast<uint32_t>(config.sliding_window_pattern));
    }
    if (arch == "gemma3" && config.rope_local_theta > 0.0f) {
      builder.add_f32(p + "rope.freq_base_swa", config.rope_local_theta);
    }
  }

  const int64_t head_dim = config.head_dim();
  const auto add_matrix = [&](const std::string& name,
                              const std::vector<uint64_t>& dims,
                              const std::vector<float>& values) {
    if (quantized) {
      builder.add_q4_0_tensor(name, dims, values);
    } else {
      builder.add_f32_tensor(name, dims, values);
    }
  };

  const Tensor embedding = get_tensor(model, "token_embedding");
  const std::vector<uint64_t> embedding_dims = {
      static_cast<uint64_t>(config.d_model),
      static_cast<uint64_t>(config.vocab_size)};
  if (quantized) {
    builder.add_q8_0_tensor("token_embd.weight", embedding_dims,
                            flat_values(embedding));
  } else {
    builder.add_f32_tensor("token_embd.weight", embedding_dims,
                           flat_values(embedding));
  }

  const auto add_norm = [&](const std::string& name,
                            const std::string& parameter) {
    Tensor value = get_tensor(model, parameter);
    std::vector<float> values = flat_values(value);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] += 1.0f;
    }
    builder.add_f32_tensor(
        name, {static_cast<uint64_t>(value.numel())}, values);
  };

  const auto add_linear = [&](const std::string& name,
                              const std::string& parameter) {
    const Tensor weight = get_tensor(model, parameter);
    const Tensor transposed = transpose_tensor(weight);
    add_matrix(name,
               {static_cast<uint64_t>(weight.dim(0)),
                static_cast<uint64_t>(weight.dim(1))},
               flat_values(transposed));
  };

  const auto add_qk = [&](const std::string& name,
                          const std::string& parameter, int64_t heads) {
    const Tensor weight = get_tensor(model, parameter);
    const Tensor transposed = transpose_tensor(weight);
    const Tensor halves =
        llm::serialize::pairs_to_halves(transposed, heads, head_dim);
    add_matrix(name,
               {static_cast<uint64_t>(weight.dim(0)),
                static_cast<uint64_t>(weight.dim(1))},
               flat_values(halves));
  };

  const auto add_qk_norm = [&](const std::string& name,
                               const std::string& parameter) {
    const Tensor weight = get_tensor(model, parameter);
    const Tensor halves =
        llm::serialize::pairs_to_halves_vector(weight, head_dim);
    std::vector<float> values = flat_values(halves);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] += 1.0f;
    }
    builder.add_f32_tensor(
        name, {static_cast<uint64_t>(head_dim)}, values);
  };

  add_norm("output_norm.weight", "final_norm.weight");
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const std::string source = "blk." + std::to_string(layer) + ".";
    const std::string target = "block." + std::to_string(layer) + ".";
    add_norm(source + "attn_norm.weight", target + "attention_norm.weight");
    if (config.sandwich_norm) {
      add_norm(source + "post_attention_norm.weight",
               target + "post_attention_norm.weight");
    }
    add_qk(source + "attn_q.weight", target + "attention.query.weight",
           config.n_heads);
    add_qk(source + "attn_k.weight", target + "attention.key.weight",
           config.n_kv_heads);
    if (config.qk_norm) {
      add_qk_norm(source + "attn_q_norm.weight",
                  target + "attention.query_norm");
      add_qk_norm(source + "attn_k_norm.weight",
                  target + "attention.key_norm");
    }
    add_linear(source + "attn_v.weight", target + "attention.value.weight");
    add_linear(source + "attn_output.weight",
               target + "attention.output.weight");
    add_norm(source + "ffn_norm.weight", target + "mlp_norm.weight");
    if (config.sandwich_norm) {
      add_norm(source + "post_ffw_norm.weight", target + "post_mlp_norm.weight");
    }
    add_linear(source + "ffn_gate.weight", target + "mlp.gate.weight");
    add_linear(source + "ffn_up.weight", target + "mlp.up.weight");
    add_linear(source + "ffn_down.weight", target + "mlp.down.weight");
  }
  if (!config.tie_embeddings) {
    add_linear("output.weight", "lm_head.weight");
  }
  return builder.build();
}

}  // namespace

LLM_TEST(GgufRunner, MatchesFloatModel) {
  const char* families[3] = {"gemma", "gemma2", "gemma3"};
  for (int family_index = 0; family_index < 3; ++family_index) {
    const std::string family = families[family_index];
    const ModelConfig config = make_config(family);
    for (int quantization = 0; quantization < 2; ++quantization) {
      const bool quantized = quantization == 1;
      Model original(config, 7);
      fill_deterministic(&original);

      const std::string path = write_file(
          "test_gguf_runner_" + family +
              (quantized ? "_q4q8" : "_f32") + ".gguf",
          build_model_gguf(family, &original, quantized));
      const TempFile cleanup(path);
      const llm::serialize::GgufFile file =
          llm::serialize::GgufFile::load(path);
      const llm::serialize::GgufConfig parsed =
          llm::serialize::read_gguf_config(file, config.max_seq_len);
      LLM_CHECK_MSG(parsed.model == config,
                    "конфигурация " << family << " разошлась: "
                                    << parsed.model.to_string());

      Model reference(parsed.model, 99);
      const llm::serialize::GgufImportReport report =
          llm::serialize::import_gguf_weights(file, &reference);
      LLM_CHECK(report.unused.empty());
      LLM_CHECK_EQ(report.values_copied, reference.parameter_count());

      llm::infer::GgufGemmaRunner runner =
          llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
      LLM_CHECK(runner.config() == config);
      runner.reset();

      const std::vector<int32_t> ids = {1, 5, 9, 3};
      const double tolerance = quantized ? 0.15 : 1e-2;
      std::vector<int32_t> prefix;
      for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
        prefix.push_back(ids[static_cast<std::size_t>(pos)]);
        const std::vector<float> actual =
            runner.forward_token(ids[static_cast<std::size_t>(pos)], pos);
        LLM_CHECK_EQ(actual.size(),
                     static_cast<std::size_t>(config.vocab_size));
        const Tensor logits = reference.forward(prefix, 1, pos + 1).value().contiguous();
        const float* expected =
            logits.data() + static_cast<int64_t>(pos) * config.vocab_size;
        double max_diff = 0.0;
        for (int64_t v = 0; v < config.vocab_size; ++v) {
          const double diff =
              std::fabs(static_cast<double>(actual[static_cast<std::size_t>(v)]) -
                        static_cast<double>(expected[v]));
          if (diff > max_diff) {
            max_diff = diff;
          }
        }
        LLM_CHECK_MSG(max_diff <= tolerance,
                      family << (quantized ? " q4q8" : " f32") << " позиция "
                             << pos << ": логиты разошлись на " << max_diff
                             << " (допуск " << tolerance << ")");
      }

      // Генерация без стоп-токенов упирается в лимит и выдаёт ровно его.
      if (!quantized && family == "gemma") {
        llm::infer::GgufGenerateOptions options;
        options.max_tokens = 3;
        const llm::infer::GgufGenerateResult generated =
            llm::infer::generate_tokens(&runner, {1, 5, 9}, options);
        LLM_CHECK_EQ(generated.tokens.size(), static_cast<size_t>(3));
        LLM_CHECK(generated.stopped_by_limit);
      }
    }
  }
}

namespace {

std::string make_kquant_tensor_bytes(llm::serialize::GgufType type,
                                     const std::vector<uint64_t>& dims,
                                     uint32_t seed) {
  const uint64_t block_elements = llm::serialize::gguf_block_elements(type);
  const uint64_t block_bytes = llm::serialize::gguf_block_bytes(type);
  LLM_CHECK_EQ(dims.size(), static_cast<std::size_t>(2));
  LLM_CHECK_EQ(dims[0] % block_elements, static_cast<uint64_t>(0));
  const uint64_t blocks = (dims[0] * dims[1]) / block_elements;
  std::string out;
  out.resize(static_cast<std::size_t>(blocks * block_bytes));
  for (uint64_t b = 0; b < blocks; ++b) {
    uint8_t* block = reinterpret_cast<uint8_t*>(
        &out[static_cast<std::size_t>(b * block_bytes)]);
    for (uint64_t i = 0; i < block_bytes; ++i) {
      block[i] = static_cast<uint8_t>(
          (seed * 131u + static_cast<uint32_t>(b) * 37u +
           static_cast<uint32_t>(i) * 53u + 11u) &
          0xFFu);
    }
    // Масштаб 2^-8 (0x1C00 в fp16), чтобы значения оставались умеренными.
    const uint16_t half = 0x1C00;
    const auto put_half = [&](uint64_t offset) {
      block[offset] = static_cast<uint8_t>(half & 0xFFu);
      block[offset + 1] = static_cast<uint8_t>((half >> 8) & 0xFFu);
    };
    if (type == llm::serialize::GgufType::kQ2_K) {
      put_half(80);
      put_half(82);
    } else if (type == llm::serialize::GgufType::kQ3_K) {
      put_half(108);
    } else if (type == llm::serialize::GgufType::kQ4_K ||
               type == llm::serialize::GgufType::kQ5_K) {
      put_half(0);
      put_half(2);
    } else if (type == llm::serialize::GgufType::kQ6_K) {
      put_half(208);
      for (int i = 0; i < 16; ++i) {
        block[192 + i] = static_cast<uint8_t>((i + b) % 4);
      }
    } else if (type == llm::serialize::GgufType::kQ8_K) {
      const float d = 0.00390625f;
      uint32_t bits = 0;
      std::memcpy(&bits, &d, sizeof(bits));
      block[0] = static_cast<uint8_t>(bits & 0xFFu);
      block[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
      block[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
      block[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
    }
  }
  return out;
}

double max_logit_difference(const std::vector<float>& actual,
                            const Tensor& logits, int64_t vocab_size) {
  double max_diff = 0.0;
  for (int64_t v = 0; v < vocab_size; ++v) {
    const double diff =
        std::fabs(static_cast<double>(actual[static_cast<std::size_t>(v)]) -
                  static_cast<double>(logits.data()[v]));
    if (diff > max_diff) {
      max_diff = diff;
    }
  }
  return max_diff;
}

}  // namespace

LLM_TEST(GgufRunner, MatchesFloatModelForKQuants) {
  const llm::serialize::GgufType types[] = {
      llm::serialize::GgufType::kQ2_K, llm::serialize::GgufType::kQ3_K,
      llm::serialize::GgufType::kQ4_K, llm::serialize::GgufType::kQ5_K,
      llm::serialize::GgufType::kQ6_K, llm::serialize::GgufType::kQ8_K};
  for (int type_index = 0; type_index < 6; ++type_index) {
    const llm::serialize::GgufType type = types[type_index];
    ModelConfig config;
    config.vocab_size = 16;
    config.d_model = 256;
    config.n_layers = 1;
    config.n_heads = 2;
    config.n_kv_heads = 1;
    config.max_seq_len = 8;
    config.ffn_hidden = 256;
    config.norm_eps = 1e-6f;
    config.init_std = 0.02f;
    config.dropout = 0.0f;
    config.z_loss_coef = 0.0f;
    config.norm = llm::nn::NormKind::kGemmaRmsNorm;
    config.position = llm::nn::PositionKind::kRope;
    config.ffn = llm::nn::FfnKind::kGeGlu;
    config.scale_embeddings = true;
    config.validate();

    Model original(config, 7);
    fill_deterministic(&original);

    Builder builder;
    builder.add_str("general.architecture", "gemma");
    builder.add_u32("gemma.context_length", 8);
    builder.add_u32("gemma.block_count", 1);
    builder.add_u32("gemma.embedding_length", 256);
    builder.add_u32("gemma.feed_forward_length", 256);
    builder.add_u32("gemma.attention.head_count", 2);
    builder.add_u32("gemma.attention.head_count_kv", 1);
    builder.add_u32("gemma.attention.key_length", 128);
    builder.add_u32("gemma.attention.value_length", 128);
    builder.add_f32("gemma.attention.layer_norm_rms_epsilon", 1e-6f);
    builder.add_f32("gemma.rope.freq_base", 10000.0f);

    const auto add_norm = [&](const std::string& tensor_name,
                              const std::string& parameter) {
      Tensor value = get_tensor(&original, parameter);
      std::vector<float> values = flat_values(value);
      for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] += 1.0f;
      }
      builder.add_f32_tensor(
          tensor_name, {static_cast<uint64_t>(value.numel())}, values);
    };
    add_norm("output_norm.weight", "final_norm.weight");
    add_norm("blk.0.attn_norm.weight", "block.0.attention_norm.weight");
    add_norm("blk.0.ffn_norm.weight", "block.0.mlp_norm.weight");

    struct Matrix {
      const char* name;
      uint64_t in;
      uint64_t out;
    };
    const Matrix matrices[] = {
        {"token_embd.weight", 256, 16},
        {"blk.0.attn_q.weight", 256, 256},
        {"blk.0.attn_k.weight", 256, 128},
        {"blk.0.attn_v.weight", 256, 128},
        {"blk.0.attn_output.weight", 256, 256},
        {"blk.0.ffn_gate.weight", 256, 256},
        {"blk.0.ffn_up.weight", 256, 256},
        {"blk.0.ffn_down.weight", 256, 256},
    };
    for (int m = 0; m < 8; ++m) {
      const std::vector<uint64_t> dims = {matrices[m].in, matrices[m].out};
      builder.add_raw_tensor(
          matrices[m].name, dims, static_cast<uint32_t>(type),
          make_kquant_tensor_bytes(type, dims,
                                   static_cast<uint32_t>(m + 1 + type_index * 10)));
    }

    const std::string path = write_file(
        "test_gguf_runner_kquant_" +
            llm::serialize::gguf_type_name(type) + ".gguf",
        builder.build());
    const TempFile cleanup(path);
    const llm::serialize::GgufFile file = llm::serialize::GgufFile::load(path);
    const llm::serialize::GgufConfig parsed =
        llm::serialize::read_gguf_config(file, config.max_seq_len);
    LLM_CHECK_MSG(parsed.model == config,
                  "конфигурация K-кванта разошлась: " << parsed.model.to_string());
    Model reference(parsed.model, 99);
    const llm::serialize::GgufImportReport report =
        llm::serialize::import_gguf_weights(file, &reference);
    LLM_CHECK(report.unused.empty());
    LLM_CHECK_EQ(report.values_copied, reference.parameter_count());

    llm::infer::GgufGemmaRunner runner =
        llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
    runner.reset();
    const std::vector<float> actual = runner.forward_token(1, 0);
    const Tensor logits = reference.forward({1}, 1, 1).value().contiguous();
    const double diff =
        max_logit_difference(actual, logits, config.vocab_size);
    LLM_CHECK_MSG(diff <= 1e-2,
                  llm::serialize::gguf_type_name(type)
                      << ": логиты разошлись на " << diff);
  }
}

LLM_TEST(GgufRunner, MatchesFloatModelWithSlidingWindow) {
  ModelConfig config = make_config("gemma2");
  config.sliding_window = 2;
  config.sliding_window_pattern = 2;
  config.validate();
  Model original(config, 7);
  fill_deterministic(&original);
  const std::string path = write_file(
      "test_gguf_runner_sliding.gguf",
      build_model_gguf("gemma2", &original, false));
  const TempFile cleanup(path);
  const llm::serialize::GgufFile file = llm::serialize::GgufFile::load(path);
  const llm::serialize::GgufConfig parsed =
      llm::serialize::read_gguf_config(file, config.max_seq_len);
  LLM_CHECK(parsed.model == config);
  Model reference(parsed.model, 99);
  const llm::serialize::GgufImportReport report =
      llm::serialize::import_gguf_weights(file, &reference);
  LLM_CHECK(report.unused.empty());

  llm::infer::GgufGemmaRunner runner =
      llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
  runner.reset();
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7};
  std::vector<int32_t> prefix;
  for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
    prefix.push_back(ids[static_cast<std::size_t>(pos)]);
    const std::vector<float> actual =
        runner.forward_token(ids[static_cast<std::size_t>(pos)], pos);
    const Tensor logits =
        reference.forward(prefix, 1, pos + 1).value().contiguous();
    const float* expected =
        logits.data() + static_cast<int64_t>(pos) * config.vocab_size;
    double max_diff = 0.0;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const double diff =
          std::fabs(static_cast<double>(actual[static_cast<std::size_t>(v)]) -
                    static_cast<double>(expected[v]));
      if (diff > max_diff) {
        max_diff = diff;
      }
    }
    LLM_CHECK_MSG(max_diff <= 1e-2,
                  "скользящее окно, позиция " << pos << ": разошлось на "
                                              << max_diff);
  }
}

LLM_TEST(GgufRunner, RunsQwen35HybridModel) {
  // Крошечный синтетический qwen35: слой 0 — Gated DeltaNet, слой 1 —
  // full attention с выходным гейтом и частичным RoPE (2 из 4 каналов).
  const uint64_t d_model = 8;
  const uint64_t vocab = 4;
  Builder b;
  b.add_str("general.architecture", "qwen35");
  b.add_u32("qwen35.context_length", 8);
  b.add_u32("qwen35.block_count", 2);
  b.add_u32("qwen35.embedding_length", 8);
  b.add_u32("qwen35.feed_forward_length", 8);
  b.add_u32("qwen35.attention.head_count", 2);
  b.add_u32("qwen35.attention.head_count_kv", 1);
  b.add_u32("qwen35.attention.key_length", 4);
  b.add_u32("qwen35.attention.value_length", 4);
  b.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
  b.add_f32("qwen35.rope.freq_base", 10000000.0f);
  b.add_u32("qwen35.rope.dimension_count", 2);
  b.add_u32("qwen35.full_attention_interval", 2);
  b.add_u32("qwen35.ssm.conv_kernel", 2);
  b.add_u32("qwen35.ssm.group_count", 1);
  b.add_u32("qwen35.ssm.inner_size", 4);
  b.add_u32("qwen35.ssm.state_size", 4);
  b.add_u32("qwen35.ssm.time_step_rank", 1);
  b.add_bool_array("qwen35.attention.recurrent_layers",
                   std::vector<bool>{true, false});

  uint32_t seed = 12345u;
  const auto add_vector = [&b](const std::string& name, int64_t n,
                               float value) {
    b.add_f32_tensor(name, {static_cast<uint64_t>(n)},
                     std::vector<float>(static_cast<std::size_t>(n), value));
  };
  const auto add_matrix = [&b, &seed](const std::string& name, int64_t in,
                                      int64_t out) {
    std::vector<float> values(static_cast<std::size_t>(in * out));
    for (std::size_t i = 0; i < values.size(); ++i) {
      seed = seed * 1664525u + 1013904223u;
      const float u = static_cast<float>((seed >> 8) & 0xFFFFu) / 65535.0f;
      values[i] = (u - 0.5f) * 0.2f;
    }
    b.add_f32_tensor(name, {static_cast<uint64_t>(in),
                            static_cast<uint64_t>(out)},
                     values);
  };

  add_matrix("token_embd.weight", 8, 4);
  add_vector("output_norm.weight", 8, 1.0f);
  // Слой 0: Gated DeltaNet.
  add_vector("blk.0.attn_norm.weight", 8, 1.0f);
  add_vector("blk.0.post_attention_norm.weight", 8, 1.0f);
  add_matrix("blk.0.ffn_gate.weight", 8, 8);
  add_matrix("blk.0.ffn_up.weight", 8, 8);
  add_matrix("blk.0.ffn_down.weight", 8, 8);
  add_matrix("blk.0.attn_qkv.weight", 8, 12);
  add_matrix("blk.0.attn_gate.weight", 8, 4);
  b.add_f16_tensor("blk.0.ssm_conv1d.weight", {2, 12},
                   std::vector<float>(24, 0.25f));
  add_matrix("blk.0.ssm_alpha.weight", 8, 1);
  add_matrix("blk.0.ssm_beta.weight", 8, 1);
  add_matrix("blk.0.ssm_out.weight", 4, 8);
  add_vector("blk.0.ssm_dt.bias", 1, 0.0f);
  add_vector("blk.0.ssm_a", 1, -1.0f);
  add_vector("blk.0.ssm_norm.weight", 4, 1.0f);
  // Слой 1: full attention + output gate + partial RoPE.
  add_vector("blk.1.attn_norm.weight", 8, 1.0f);
  add_vector("blk.1.post_attention_norm.weight", 8, 1.0f);
  add_matrix("blk.1.ffn_gate.weight", 8, 8);
  add_matrix("blk.1.ffn_up.weight", 8, 8);
  add_matrix("blk.1.ffn_down.weight", 8, 8);
  add_matrix("blk.1.attn_q.weight", 8, 16);
  add_matrix("blk.1.attn_k.weight", 8, 4);
  add_matrix("blk.1.attn_v.weight", 8, 4);
  add_matrix("blk.1.attn_output.weight", 8, 8);
  add_vector("blk.1.attn_q_norm.weight", 4, 1.0f);
  add_vector("blk.1.attn_k_norm.weight", 4, 1.0f);

  const std::string path =
      write_file("test_gguf_runner_qwen35.gguf", b.build());
  const TempFile cleanup(path);
  const llm::serialize::GgufFile file =
      llm::serialize::GgufFile::load(path);
  const llm::serialize::GgufConfig parsed =
      llm::serialize::read_gguf_config(file, 8);
  LLM_CHECK_EQ(parsed.architecture, std::string("qwen35"));
  LLM_CHECK_EQ(parsed.qwen35_full_attention_interval,
               static_cast<int64_t>(2));
  LLM_CHECK_EQ(parsed.qwen35_ssm_conv_kernel, static_cast<int64_t>(2));
  LLM_CHECK_EQ(parsed.qwen35_ssm_group_count, static_cast<int64_t>(1));
  LLM_CHECK_EQ(parsed.qwen35_ssm_inner_size, static_cast<int64_t>(4));
  LLM_CHECK_EQ(parsed.qwen35_ssm_state_size, static_cast<int64_t>(4));
  LLM_CHECK_EQ(parsed.qwen35_ssm_time_step_rank, static_cast<int64_t>(1));
  LLM_CHECK_EQ(parsed.qwen35_rope_dim, static_cast<int64_t>(2));
  LLM_CHECK_EQ(parsed.qwen35_recurrent_layers.size(),
               static_cast<std::size_t>(2));
  LLM_CHECK_EQ(parsed.qwen35_recurrent_layers[0], static_cast<uint8_t>(1));
  LLM_CHECK_EQ(parsed.qwen35_recurrent_layers[1], static_cast<uint8_t>(0));
  LLM_CHECK_EQ(parsed.model.head_dim(), static_cast<int64_t>(4));

  llm::infer::GgufGemmaRunner runner =
      llm::infer::GgufGemmaRunner::load(file, 8);
  LLM_CHECK(runner.config() == parsed.model);
  runner.reset();
  const std::vector<float> first = runner.forward_token(1, 0);
  LLM_CHECK_EQ(first.size(), static_cast<std::size_t>(4));
  for (std::size_t i = 0; i < first.size(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(first[i])));
  }
  const std::vector<float> second = runner.forward_token(2, 1);
  for (std::size_t i = 0; i < second.size(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(second[i])));
  }
  runner.reset();
  const std::vector<float> again = runner.forward_token(1, 0);
  for (std::size_t i = 0; i < first.size(); ++i) {
    LLM_EXPECT_NEAR(again[i], first[i], 1e-6);
  }
}
