// Импорт GGUF: конфигурация Gemma 1/2/3, перенос весов и токенизатор из
// метаданных.
//
// Синтетические GGUF собираются прямо в тесте: сначала модель создаётся по
// нашей конфигурации, заполняется детерминированными весами и раскладывается в
// GGUF так, как это делает llama.cpp (матрицы транспонированы, Q/K в раскладке
// половинок, нормировки сдвинуты на +1). После импорта в свежую модель все
// параметры и логиты обязаны совпасть — это проверяет и раскладку, и
// транспонирование, и восстановление конфигурации, разом.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "core/check.h"
#include "nn/model.h"
#include "serialize/gguf.h"
#include "serialize/gguf_import.h"
#include "serialize/hf_import.h"
#include "testing.h"
#include "tokenizer/chat_template.h"

namespace {

using llm::Tensor;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::testing::TempFile;
using llm::serialize::GgufConfig;
using llm::serialize::GgufFile;
using llm::serialize::GgufImportReport;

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

uint64_t align_up(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

class GgufBuilder {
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
    add_meta(key, 8, encode_string(value));
  }

  void add_str_array(const std::string& key,
                     const std::vector<std::string>& values) {
    std::string payload;
    append_u32(&payload, 8);
    append_u64(&payload, values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      payload += encode_string(values[i]);
    }
    add_meta(key, 9, payload);
  }

  void add_f32_array(const std::string& key,
                     const std::vector<float>& values) {
    std::string payload;
    append_u32(&payload, 6);
    append_u64(&payload, values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      append_f32(&payload, values[i]);
    }
    add_meta(key, 9, payload);
  }

  void add_i32_array(const std::string& key,
                     const std::vector<int32_t>& values) {
    std::string payload;
    append_u32(&payload, 5);
    append_u64(&payload, values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      append_u32(&payload, static_cast<uint32_t>(values[i]));
    }
    add_meta(key, 9, payload);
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

  void add_f32_tensor(const std::string& name,
                      const std::vector<uint64_t>& dims,
                      const std::vector<float>& values) {
    uint64_t numel = 1;
    for (std::size_t d = 0; d < dims.size(); ++d) {
      numel *= dims[d];
    }
    LLM_CHECK_MSG(static_cast<uint64_t>(values.size()) == numel,
                  "у тензора " << name << " значений " << values.size()
                               << ", а по dims " << numel);
    TensorDesc desc;
    desc.name = name;
    desc.dims = dims;
    desc.offset = align_up(data_section_.size(), 32);
    data_section_.resize(static_cast<std::size_t>(desc.offset), '\0');
    for (std::size_t i = 0; i < values.size(); ++i) {
      append_f32(&data_section_, values[i]);
    }
    tensors_.push_back(desc);
  }

  std::string build() const {
    std::string head;
    append_u32(&head, 0x46554747u);  // "GGUF"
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
      append_u32(&head, 0);  // F32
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
    uint64_t offset;
  };

  static std::string encode_string(const std::string& value) {
    std::string out;
    append_string(&out, value);
    return out;
  }

  void add_meta(const std::string& key, uint32_t type,
                const std::string& payload) {
    Meta meta;
    meta.key = key;
    meta.type = type;
    meta.payload = payload;
    metas_.push_back(meta);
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

std::vector<std::string> tiny_tokens() {
  std::vector<std::string> tokens;
  for (int i = 0; i < 8; ++i) {
    tokens.push_back("t" + std::to_string(i));
  }
  return tokens;
}

GgufConfig read_config_bytes(const std::string& path, int64_t max_seq_len,
                             const char* name) {
  const std::string file_path =
      write_file(std::string("test_gguf_import_") + name + ".gguf", path);
  const TempFile cleanup(file_path);
  const GgufFile file = GgufFile::load(file_path);
  const GgufConfig config = llm::serialize::read_gguf_config(file, max_seq_len);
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
      values[i] = (unit - 0.5f) * 1.5f;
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

ModelConfig make_small_config(const std::string& family) {
  ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.max_seq_len = 32;
  config.ffn_hidden = 24;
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
  if (family == "gemma2") {
    config.tie_embeddings = false;
  }
  if (family == "gemma3") {
    config.d_model = 32;
    config.n_layers = 3;
    config.head_dim_override = 8;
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

std::string build_model_gguf(const std::string& arch, Model* model) {
  const ModelConfig& config = model->config();
  GgufBuilder builder;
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
  const Tensor embedding = get_tensor(model, "token_embedding");
  builder.add_f32_tensor(
      "token_embd.weight",
      {static_cast<uint64_t>(config.d_model),
       static_cast<uint64_t>(config.vocab_size)},
      flat_values(embedding));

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
    builder.add_f32_tensor(name,
                           {static_cast<uint64_t>(weight.dim(0)),
                            static_cast<uint64_t>(weight.dim(1))},
                           flat_values(transposed));
  };

  const auto add_qk = [&](const std::string& name,
                          const std::string& parameter, int64_t heads) {
    const Tensor weight = get_tensor(model, parameter);
    const Tensor transposed = transpose_tensor(weight);
    const Tensor halves = llm::serialize::pairs_to_halves(
        transposed, heads, head_dim);
    builder.add_f32_tensor(name,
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

void expect_models_equal(Model* expected, Model* actual) {
  std::vector<llm::nn::NamedParameter> a = expected->parameters();
  std::vector<llm::nn::NamedParameter> b = actual->parameters();
  LLM_CHECK_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    LLM_CHECK_MSG(a[i].name == b[i].name,
                  "имя параметра " << i << ": " << a[i].name << " и "
                                   << b[i].name);
    const Tensor left = a[i].value->value().contiguous();
    const Tensor right = b[i].value->value().contiguous();
    LLM_CHECK_EQ(left.rank(), right.rank());
    for (int axis = 0; axis < left.rank(); ++axis) {
      LLM_CHECK_EQ(left.dim(axis), right.dim(axis));
    }
    LLM_CHECK_EQ(left.numel(), right.numel());
    for (int64_t k = 0; k < left.numel(); ++k) {
      LLM_EXPECT_NEAR(right.data()[k], left.data()[k], 1e-5);
    }
  }
}

}  // namespace

LLM_TEST(GgufImport, ReadsGemmaConfigs) {
  GgufBuilder base;
  base.add_str_array("tokenizer.ggml.tokens", tiny_tokens());

  // Gemma 1: gemma:2b-подобные параметры.
  GgufBuilder g1 = base;
  g1.add_str("general.architecture", "gemma");
  g1.add_str("general.name", "gemma-test");
  g1.add_u32("gemma.context_length", 8192);
  g1.add_u32("gemma.block_count", 18);
  g1.add_u32("gemma.embedding_length", 2048);
  g1.add_u32("gemma.feed_forward_length", 16384);
  g1.add_u32("gemma.attention.head_count", 8);
  g1.add_u32("gemma.attention.head_count_kv", 1);
  g1.add_u32("gemma.attention.key_length", 256);
  g1.add_u32("gemma.attention.value_length", 256);
  g1.add_f32("gemma.attention.layer_norm_rms_epsilon", 1e-6f);
  g1.add_u32("tokenizer.ggml.bos_token_id", 2);
  g1.add_u32("tokenizer.ggml.eos_token_id", 1);
  g1.add_u32("tokenizer.ggml.padding_token_id", 0);
  g1.add_u32("tokenizer.ggml.unknown_token_id", 3);
  const GgufConfig c1 = read_config_bytes(g1.build(), 128, "config_g1");
  LLM_CHECK_EQ(c1.architecture, std::string("gemma"));
  LLM_CHECK_EQ(c1.name, std::string("gemma-test"));
  LLM_CHECK_EQ(c1.context_length, static_cast<int64_t>(8192));
  LLM_CHECK_EQ(c1.model.vocab_size, static_cast<int64_t>(8));
  LLM_CHECK_EQ(c1.model.d_model, static_cast<int64_t>(2048));
  LLM_CHECK_EQ(c1.model.n_layers, static_cast<int64_t>(18));
  LLM_CHECK_EQ(c1.model.n_heads, static_cast<int64_t>(8));
  LLM_CHECK_EQ(c1.model.n_kv_heads, static_cast<int64_t>(1));
  LLM_CHECK_EQ(c1.model.ffn_hidden, static_cast<int64_t>(16384));
  LLM_CHECK_EQ(c1.model.max_seq_len, static_cast<int64_t>(128));
  LLM_CHECK(c1.model.norm == llm::nn::NormKind::kGemmaRmsNorm);
  LLM_CHECK(c1.model.ffn == llm::nn::FfnKind::kGeGlu);
  LLM_CHECK(c1.model.scale_embeddings);
  LLM_CHECK(!c1.model.sandwich_norm);
  LLM_CHECK(!c1.model.qk_norm);
  LLM_CHECK(c1.model.tie_embeddings);
  LLM_CHECK_EQ(c1.model.head_dim(), static_cast<int64_t>(256));
  LLM_CHECK_EQ(c1.model.head_dim_override, static_cast<int64_t>(0));
  LLM_EXPECT_NEAR(c1.model.norm_eps, 1e-6, 1e-12);
  LLM_EXPECT_NEAR(c1.model.rope_theta, 10000.0, 1e-3);
  LLM_CHECK_EQ(c1.model.sliding_window, static_cast<int64_t>(0));
  LLM_EXPECT_NEAR(c1.model.attn_logit_softcapping, 0.0, 1e-9);
  LLM_EXPECT_NEAR(c1.model.final_logit_softcapping, 0.0, 1e-9);
  LLM_EXPECT_NEAR(c1.model.rope_local_theta, 0.0, 1e-9);
  LLM_EXPECT_NEAR(c1.model.attn_scale_scalar, 0.0, 1e-9);
  LLM_CHECK_EQ(c1.bos_token_id, 2);
  LLM_CHECK_EQ(c1.eos_token_id, 1);
  LLM_CHECK_EQ(c1.pad_token_id, 0);
  LLM_CHECK_EQ(c1.unk_token_id, 3);

  // Gemma 2: сэндвич-нормировки, softcap, окно по умолчанию (период 2).
  GgufBuilder g2 = base;
  g2.add_str("general.architecture", "gemma2");
  g2.add_u32("gemma2.context_length", 8192);
  g2.add_u32("gemma2.block_count", 26);
  g2.add_u32("gemma2.embedding_length", 2304);
  g2.add_u32("gemma2.feed_forward_length", 9216);
  g2.add_u32("gemma2.attention.head_count", 8);
  g2.add_u32("gemma2.attention.head_count_kv", 4);
  g2.add_u32("gemma2.attention.key_length", 256);
  g2.add_u32("gemma2.attention.value_length", 256);
  g2.add_f32("gemma2.attention.layer_norm_rms_epsilon", 1e-6f);
  g2.add_f32("gemma2.attn_logit_softcapping", 50.0f);
  g2.add_f32("gemma2.final_logit_softcapping", 30.0f);
  g2.add_u32("gemma2.attention.sliding_window", 4096);
  const GgufConfig c2 = read_config_bytes(g2.build(), 64, "config_g2");
  LLM_CHECK_EQ(c2.architecture, std::string("gemma2"));
  LLM_CHECK_EQ(c2.model.n_layers, static_cast<int64_t>(26));
  LLM_CHECK_EQ(c2.model.d_model, static_cast<int64_t>(2304));
  // 2304 / 8 = 288, а head_dim = 256 — должен включиться override.
  LLM_CHECK_EQ(c2.model.head_dim_override, static_cast<int64_t>(256));
  LLM_CHECK_EQ(c2.model.head_dim(), static_cast<int64_t>(256));
  LLM_CHECK(c2.model.sandwich_norm);
  LLM_CHECK(!c2.model.qk_norm);
  LLM_CHECK(c2.model.tie_embeddings);
  LLM_EXPECT_NEAR(c2.model.attn_logit_softcapping, 50.0, 1e-6);
  LLM_EXPECT_NEAR(c2.model.final_logit_softcapping, 30.0, 1e-6);
  LLM_CHECK_EQ(c2.model.sliding_window, static_cast<int64_t>(4096));
  LLM_CHECK_EQ(c2.model.sliding_window_pattern, static_cast<int64_t>(2));
  LLM_EXPECT_NEAR(c2.model.rope_local_theta, 0.0, 1e-9);
  LLM_EXPECT_NEAR(c2.model.attn_scale_scalar, 0.0, 1e-9);
  LLM_EXPECT_NEAR(c2.model.rope_theta, 10000.0, 1e-3);

  // Gemma 3: QK-норма, две частоты RoPE, шаблон окна 6, без softcap.
  GgufBuilder g3 = base;
  g3.add_str("general.architecture", "gemma3");
  g3.add_u32("gemma3.context_length", 131072);
  g3.add_u32("gemma3.block_count", 18);
  g3.add_u32("gemma3.embedding_length", 640);
  g3.add_u32("gemma3.feed_forward_length", 2048);
  g3.add_u32("gemma3.attention.head_count", 4);
  g3.add_u32("gemma3.attention.head_count_kv", 1);
  g3.add_u32("gemma3.attention.key_length", 256);
  g3.add_u32("gemma3.attention.value_length", 256);
  g3.add_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
  g3.add_f32("gemma3.rope.freq_base", 1000000.0f);
  g3.add_f32("gemma3.rope.freq_base_swa", 10000.0f);
  g3.add_u32("gemma3.attention.sliding_window", 512);
  g3.add_u32("gemma3.attention.sliding_window_pattern", 6);
  const GgufConfig c3 = read_config_bytes(g3.build(), 256, "config_g3");
  LLM_CHECK_EQ(c3.architecture, std::string("gemma3"));
  LLM_CHECK_EQ(c3.model.head_dim(), static_cast<int64_t>(256));
  LLM_CHECK_EQ(c3.model.head_dim_override, static_cast<int64_t>(256));
  LLM_CHECK(c3.model.sandwich_norm);
  LLM_CHECK(c3.model.qk_norm);
  LLM_CHECK(c3.model.scale_embeddings);
  LLM_EXPECT_NEAR(c3.model.attn_logit_softcapping, 0.0, 1e-9);
  LLM_EXPECT_NEAR(c3.model.final_logit_softcapping, 0.0, 1e-9);
  LLM_CHECK_EQ(c3.model.sliding_window, static_cast<int64_t>(512));
  LLM_CHECK_EQ(c3.model.sliding_window_pattern, static_cast<int64_t>(6));
  LLM_EXPECT_NEAR(c3.model.rope_theta, 1000000.0, 1.0);
  LLM_EXPECT_NEAR(c3.model.rope_local_theta, 10000.0, 1e-3);
  LLM_EXPECT_NEAR(c3.model.attn_scale_scalar, 0.0, 1e-9);

  // Особый масштаб внимания 27B-моделей (46 слоёв у Gemma 2): 1/sqrt(4608/32).
  GgufBuilder g2_27b = base;
  g2_27b.add_str("general.architecture", "gemma2");
  g2_27b.add_u32("gemma2.context_length", 8192);
  g2_27b.add_u32("gemma2.block_count", 46);
  g2_27b.add_u32("gemma2.embedding_length", 4608);
  g2_27b.add_u32("gemma2.feed_forward_length", 36864);
  g2_27b.add_u32("gemma2.attention.head_count", 32);
  g2_27b.add_u32("gemma2.attention.head_count_kv", 16);
  g2_27b.add_u32("gemma2.attention.key_length", 128);
  g2_27b.add_u32("gemma2.attention.value_length", 128);
  g2_27b.add_f32("gemma2.attention.layer_norm_rms_epsilon", 1e-6f);
  const GgufConfig c27b = read_config_bytes(g2_27b.build(), 64, "config_g2_27b");
  LLM_EXPECT_NEAR(c27b.model.attn_scale_scalar, 144.0, 1e-6);

  // Массив флагов локальных слоёв [T,F,T,F] сворачивается в период 2,
  // а непериодический шаблон отвергается. Массив неверной длины тоже.
  GgufBuilder pattern_ok;
  pattern_ok.add_str("general.architecture", "gemma3");
  pattern_ok.add_str_array("tokenizer.ggml.tokens", tiny_tokens());
  pattern_ok.add_u32("gemma3.context_length", 1024);
  pattern_ok.add_u32("gemma3.block_count", 4);
  pattern_ok.add_u32("gemma3.embedding_length", 64);
  pattern_ok.add_u32("gemma3.feed_forward_length", 128);
  pattern_ok.add_u32("gemma3.attention.head_count", 4);
  pattern_ok.add_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
  pattern_ok.add_u32("gemma3.attention.sliding_window", 16);
  pattern_ok.add_bool_array("gemma3.attention.sliding_window_pattern",
                            std::vector<bool>{true, false, true, false});
  const GgufConfig cp =
      read_config_bytes(pattern_ok.build(), 32, "config_pattern_ok");
  LLM_CHECK_EQ(cp.model.sliding_window_pattern, static_cast<int64_t>(2));
  GgufBuilder pattern_bad2;
  pattern_bad2.add_str("general.architecture", "gemma3");
  pattern_bad2.add_str_array("tokenizer.ggml.tokens", tiny_tokens());
  pattern_bad2.add_u32("gemma3.context_length", 1024);
  pattern_bad2.add_u32("gemma3.block_count", 4);
  pattern_bad2.add_u32("gemma3.embedding_length", 64);
  pattern_bad2.add_u32("gemma3.feed_forward_length", 128);
  pattern_bad2.add_u32("gemma3.attention.head_count", 4);
  pattern_bad2.add_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
  pattern_bad2.add_u32("gemma3.attention.sliding_window", 16);
  pattern_bad2.add_bool_array("gemma3.attention.sliding_window_pattern",
                              std::vector<bool>{true, false, true, true});
  LLM_EXPECT_THROWS(
      read_config_bytes(pattern_bad2.build(), 32, "config_pattern_bad"));

  // Неподдержанная архитектура и отсутствие обязательного ключа.
  GgufBuilder llama;
  llama.add_str("general.architecture", "llama");
  llama.add_str_array("tokenizer.ggml.tokens", tiny_tokens());
  LLM_EXPECT_THROWS(read_config_bytes(llama.build(), 64, "config_llama"));
  GgufBuilder missing;
  missing.add_str("general.architecture", "gemma");
  missing.add_str_array("tokenizer.ggml.tokens", tiny_tokens());
  LLM_EXPECT_THROWS(read_config_bytes(missing.build(), 64, "config_missing"));
}

LLM_TEST(GgufImport, RoundTripsGemmaWeights) {
  const char* families[3] = {"gemma", "gemma2", "gemma3"};
  for (int family_index = 0; family_index < 3; ++family_index) {
    const std::string family = families[family_index];
    const ModelConfig config = make_small_config(family);

    Model original(config, 7);
    fill_deterministic(&original);

    const std::string path = write_file(
        "test_gguf_import_model_" + family + ".gguf",
        build_model_gguf(family, &original));
    const TempFile cleanup(path);
    const GgufFile file = GgufFile::load(path);

    const GgufConfig imported_config =
        llm::serialize::read_gguf_config(file, config.max_seq_len);
    LLM_CHECK_MSG(imported_config.model == config,
                  "конфигурация " << family << " разошлась: в файле "
                                  << imported_config.model.to_string()
                                  << ", ожидалось " << config.to_string());
    LLM_CHECK_EQ(imported_config.architecture, family);

    Model imported(imported_config.model, 99);
    const GgufImportReport report =
        llm::serialize::import_gguf_weights(file, &imported);
    LLM_CHECK_MSG(report.unused.empty(),
                  "остались неиспользованные тензоры: "
                      << (report.unused.empty() ? std::string()
                                                : report.unused[0]));
    LLM_CHECK_EQ(report.values_copied, imported.parameter_count());

    expect_models_equal(&original, &imported);

    // Логиты: проверяют вместе с весами, что конфигурация перенесена
    // семантически верно (нормировки, softcap, окно, общие QK-нормы).
    const std::vector<int32_t> ids = {1, 5, 3, 7};
    const Tensor expected_logits =
        original.forward(ids, 1, 4).value().contiguous();
    const Tensor actual_logits =
        imported.forward(ids, 1, 4).value().contiguous();
    LLM_CHECK_EQ(expected_logits.numel(), actual_logits.numel());
    for (int64_t k = 0; k < expected_logits.numel(); ++k) {
      LLM_EXPECT_NEAR(actual_logits.data()[k], expected_logits.data()[k], 1e-3);
    }
  }
}

LLM_TEST(GgufImport, BuildsTokenizerFromMetadata) {
  const std::string meta_space("\xE2\x96\x81");
  GgufBuilder builder;
  builder.add_str("general.architecture", "gemma");
  builder.add_str("tokenizer.ggml.model", "llama");
  builder.add_u32("tokenizer.ggml.bos_token_id", 2);
  builder.add_u32("tokenizer.ggml.eos_token_id", 1);
  builder.add_u32("tokenizer.ggml.padding_token_id", 0);
  builder.add_u32("tokenizer.ggml.unknown_token_id", 3);

  // Раскладка как у Gemma: служебные токены 0..3, затем байтовые <0xXX>,
  // затем обычные куски (всё до первого байтового токена — added_tokens).
  const std::vector<std::string> tokens = {
      "<pad>", "<eos>", "<bos>", "<unk>", "<0xC3>", "<0xA9>",
      meta_space, "h", "i", "hi", meta_space + "hi", "!"};
  const std::vector<float> scores = {0, 0, 0, 0, 0, 0,
                                     0, 0, 0, -1, -2, 0};
  const std::vector<int32_t> types = {3, 3, 3, 2, 6, 6, 1, 1, 1, 1, 1, 1};
  builder.add_str_array("tokenizer.ggml.tokens", tokens);
  builder.add_f32_array("tokenizer.ggml.scores", scores);
  builder.add_i32_array("tokenizer.ggml.token_type", types);

  const std::string path =
      write_file("test_gguf_import_tokenizer.gguf", builder.build());
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);
  const llm::HfTokenizer tokenizer =
      llm::serialize::tokenizer_from_gguf(file);
  LLM_CHECK_EQ(tokenizer.vocab_size(), static_cast<int64_t>(12));
  LLM_CHECK(tokenizer.sentencepiece());
  LLM_CHECK_EQ(tokenizer.token_id("<eos>"), 1);
  LLM_CHECK_EQ(tokenizer.token_id(meta_space + "hi"), 10);

  const std::vector<int32_t> hi_space =
      tokenizer.encode(meta_space + "hi");
  LLM_CHECK_EQ(hi_space.size(), static_cast<size_t>(1));
  LLM_CHECK_EQ(hi_space[0], 10);

  const std::vector<int32_t> hi = tokenizer.encode("hi");
  LLM_CHECK_EQ(hi.size(), static_cast<size_t>(1));
  LLM_CHECK_EQ(hi[0], 9);

  const std::vector<int32_t> with_space = tokenizer.encode(" hi");
  LLM_CHECK_EQ(with_space.size(), static_cast<size_t>(1));
  LLM_CHECK_EQ(with_space[0], 10);

  const std::vector<int32_t> sentence = tokenizer.encode(" hi!");
  LLM_CHECK_EQ(sentence.size(), static_cast<size_t>(2));
  LLM_CHECK_EQ(sentence[0], 10);
  LLM_CHECK_EQ(sentence[1], 11);
  LLM_CHECK_EQ(tokenizer.decode(sentence), std::string(" hi!"));

  // Байтовый откат: символа «é» в словаре нет, есть только <0xC3> и <0xA9>.
  const std::vector<int32_t> accented = tokenizer.encode("\xC3\xA9");
  LLM_CHECK_EQ(accented.size(), static_cast<size_t>(2));
  LLM_CHECK_EQ(accented[0], 4);
  LLM_CHECK_EQ(accented[1], 5);
  LLM_CHECK_EQ(tokenizer.decode(accented), std::string("\xC3\xA9"));

  // Особый токен вырезается до нормализации и слияний.
  const std::vector<int32_t> special = tokenizer.encode("<bos>");
  LLM_CHECK_EQ(special.size(), static_cast<size_t>(1));
  LLM_CHECK_EQ(special[0], 2);
  LLM_CHECK_EQ(tokenizer.decode(special), std::string("<bos>"));

  // Неподдержанная модель токенизатора и отсутствие scores — отказ.
  GgufBuilder bad_model;
  bad_model.add_str("tokenizer.ggml.model", "gpt2");
  bad_model.add_str_array("tokenizer.ggml.tokens", tokens);
  bad_model.add_f32_array("tokenizer.ggml.scores", scores);
  const std::string bad_model_path =
      write_file("test_gguf_import_tok_bad_model.gguf", bad_model.build());
  const TempFile bad_model_cleanup(bad_model_path);
  const GgufFile bad_model_file = GgufFile::load(bad_model_path);
  LLM_EXPECT_THROWS(llm::serialize::tokenizer_from_gguf(bad_model_file));

  GgufBuilder no_scores;
  no_scores.add_str("tokenizer.ggml.model", "llama");
  no_scores.add_str_array("tokenizer.ggml.tokens", tokens);
  const std::string no_scores_path =
      write_file("test_gguf_import_tok_no_scores.gguf", no_scores.build());
  const TempFile no_scores_cleanup(no_scores_path);
  const GgufFile no_scores_file = GgufFile::load(no_scores_path);
  LLM_EXPECT_THROWS(llm::serialize::tokenizer_from_gguf(no_scores_file));
}

LLM_TEST(GgufImport, ReadsChatTemplateFromMetadata) {
  const std::string turn_open = std::string("<") + "|turn>";
  const std::string turn_close = std::string("<turn") + "|>";
  const std::string gemma4_template =
      "{{ bos_token }}" + turn_open + "{{ role }}" + turn_close;
  GgufBuilder builder;
  builder.add_str("tokenizer.chat_template", gemma4_template);
  const std::string path = write_file(
      "test_gguf_import_chat_template.gguf", builder.build());
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);
  const llm::ChatTemplate chat = llm::ChatTemplate::from_gguf(file, "<bos>");
  LLM_CHECK(chat.kind() == llm::ChatTemplateKind::kGemma4);
  std::vector<llm::ChatMessage> messages;
  llm::ChatMessage user;
  user.role = "user";
  user.content = "привет";
  messages.push_back(user);
  LLM_CHECK_EQ(chat.render(messages, true),
               std::string("<bos>") + turn_open + "user\nпривет" +
                   turn_close + "\n" + turn_open + "model\n");

  // Массив шаблонов (как в части GGUF llama.cpp): берётся первый.
  GgufBuilder array_builder;
  array_builder.add_str_array("tokenizer.chat_template",
                              std::vector<std::string>(1, gemma4_template));
  const std::string array_path = write_file(
      "test_gguf_import_chat_template_array.gguf", array_builder.build());
  const TempFile array_cleanup(array_path);
  const GgufFile array_file = GgufFile::load(array_path);
  LLM_CHECK(llm::ChatTemplate::from_gguf(array_file, "<bos>").kind() ==
            llm::ChatTemplateKind::kGemma4);

  // Без ключа — шаблон Gemma 1/2/3 по умолчанию.
  GgufBuilder empty_builder;
  const std::string empty_path = write_file(
      "test_gguf_import_chat_template_missing.gguf", empty_builder.build());
  const TempFile empty_cleanup(empty_path);
  const GgufFile empty_file = GgufFile::load(empty_path);
  const llm::ChatTemplate fallback =
      llm::ChatTemplate::from_gguf(empty_file, "");
  LLM_CHECK(fallback.kind() == llm::ChatTemplateKind::kGemmaTurns);
  LLM_CHECK_EQ(fallback.render(messages, true),
               std::string("<start_of_turn>user\nпривет<end_of_turn>\n"
                           "<start_of_turn>model\n"));

  // ChatML (Qwen) из метаданных GGUF.
  const std::string im_start = std::string("<") + "|im_start|>";
  const std::string im_end = std::string("<") + "|im_end|>";
  GgufBuilder chatml_builder;
  chatml_builder.add_str("tokenizer.chat_template",
                         im_start + "{{ role }}" + im_end);
  const std::string chatml_path = write_file(
      "test_gguf_import_chat_template_chatml.gguf", chatml_builder.build());
  const TempFile chatml_cleanup(chatml_path);
  const GgufFile chatml_file = GgufFile::load(chatml_path);
  const llm::ChatTemplate chatml =
      llm::ChatTemplate::from_gguf(chatml_file, "");
  LLM_CHECK(chatml.kind() == llm::ChatTemplateKind::kChatML);
  LLM_CHECK_EQ(chatml.render(messages, true),
               im_start + "user\nпривет" + im_end + "\n" + im_start +
                   "assistant\n");
}

LLM_TEST(GgufImport, ReadsQwen3ConfigAndTokenizerRule) {
  // Конфигурация qwen3 без attention.key_length: head_dim берётся из формы
  // attn_q.weight (ne1 / n_heads = 8 / 2 = 4).
  GgufBuilder config_builder;
  config_builder.add_str("general.architecture", "qwen3");
  config_builder.add_u32("qwen3.block_count", 1);
  config_builder.add_u32("qwen3.context_length", 512);
  config_builder.add_u32("qwen3.embedding_length", 8);
  config_builder.add_u32("qwen3.feed_forward_length", 16);
  config_builder.add_u32("qwen3.attention.head_count", 2);
  config_builder.add_u32("qwen3.attention.head_count_kv", 1);
  config_builder.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
  config_builder.add_f32("qwen3.rope.freq_base", 1000000.0f);
  config_builder.add_f32_tensor(
      "token_embd.weight", {static_cast<uint64_t>(8),
                            static_cast<uint64_t>(10)},
      std::vector<float>(80, 0.0f));
  config_builder.add_f32_tensor(
      "blk.0.attn_q.weight", {static_cast<uint64_t>(8),
                              static_cast<uint64_t>(8)},
      std::vector<float>(64, 0.0f));
  const std::string config_path = write_file(
      "test_gguf_import_qwen3_config.gguf", config_builder.build());
  const TempFile config_cleanup(config_path);
  const GgufFile config_file = GgufFile::load(config_path);
  const GgufConfig config =
      llm::serialize::read_gguf_config(config_file, 32);
  LLM_CHECK_EQ(config.architecture, std::string("qwen3"));
  LLM_CHECK(config.model.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(config.model.ffn == llm::nn::FfnKind::kSwiGlu);
  LLM_CHECK(config.model.qk_norm);
  LLM_CHECK(!config.model.scale_embeddings);
  LLM_CHECK(!config.model.sandwich_norm);
  LLM_CHECK_EQ(config.model.head_dim(), static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.model.head_dim_override, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.model.vocab_size, static_cast<int64_t>(10));
  LLM_CHECK_EQ(config.model.ffn_hidden, static_cast<int64_t>(16));
  LLM_CHECK_EQ(config.model.max_seq_len, static_cast<int64_t>(32));

  // tokenizer.ggml.pre="qwen2": цифры режутся по одной, поэтому слияние "1 2"
  // не срабатывает (в отличие от правила GPT-2/GPT-4).
  GgufBuilder tok_builder;
  tok_builder.add_str("tokenizer.ggml.model", "gpt2");
  tok_builder.add_str("tokenizer.ggml.pre", "qwen2");
  const std::vector<std::string> tokens = {"1", "2", "12", "<|endoftext|>"};
  const std::vector<int32_t> types = {1, 1, 1, 3};
  tok_builder.add_str_array("tokenizer.ggml.tokens", tokens);
  tok_builder.add_str_array("tokenizer.ggml.merges",
                            std::vector<std::string>(1, "1 2"));
  tok_builder.add_i32_array("tokenizer.ggml.token_type", types);
  const std::string tok_path = write_file(
      "test_gguf_import_qwen3_tokenizer.gguf", tok_builder.build());
  const TempFile tok_cleanup(tok_path);
  const GgufFile tok_file = GgufFile::load(tok_path);
  const llm::HfTokenizer tokenizer =
      llm::serialize::tokenizer_from_gguf(tok_file);
  LLM_CHECK(tokenizer.rule() == llm::PretokenizeRule::kQwen2);
  const std::vector<int32_t> ids = tokenizer.encode("12");
  LLM_CHECK_EQ(ids.size(), static_cast<std::size_t>(2));
  LLM_CHECK_EQ(ids[0], 0);
  LLM_CHECK_EQ(ids[1], 1);

  // Незнакомое tokenizer.ggml.pre — отказ, а не GPT-2 по умолчанию.
  GgufBuilder bad_tok;
  bad_tok.add_str("tokenizer.ggml.model", "gpt2");
  bad_tok.add_str("tokenizer.ggml.pre", "unknown-pre");
  bad_tok.add_str_array("tokenizer.ggml.tokens", tokens);
  bad_tok.add_str_array("tokenizer.ggml.merges",
                        std::vector<std::string>(1, "1 2"));
  bad_tok.add_i32_array("tokenizer.ggml.token_type", types);
  const std::string bad_tok_path = write_file(
      "test_gguf_import_qwen3_bad_pre.gguf", bad_tok.build());
  const TempFile bad_tok_cleanup(bad_tok_path);
  const GgufFile bad_tok_file = GgufFile::load(bad_tok_path);
  LLM_EXPECT_THROWS(llm::serialize::tokenizer_from_gguf(bad_tok_file));
}

LLM_TEST(GgufImport, AcceptsQwen35TokenizerRule) {
  GgufBuilder builder;
  builder.add_str("tokenizer.ggml.model", "gpt2");
  builder.add_str("tokenizer.ggml.pre", "qwen35");
  const std::vector<std::string> tokens = {"1", "2", "12", "<|endoftext|>"};
  const std::vector<int32_t> types = {1, 1, 1, 3};
  builder.add_str_array("tokenizer.ggml.tokens", tokens);
  builder.add_str_array("tokenizer.ggml.merges",
                        std::vector<std::string>(1, "1 2"));
  builder.add_i32_array("tokenizer.ggml.token_type", types);
  const std::string path = write_file("test_gguf_import_qwen35_tok.gguf",
                                      builder.build());
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);
  const llm::HfTokenizer tokenizer =
      llm::serialize::tokenizer_from_gguf(file);
  LLM_CHECK(tokenizer.rule() == llm::PretokenizeRule::kQwen35);
  const std::vector<int32_t> ids = tokenizer.encode("12");
  LLM_CHECK_EQ(ids.size(), static_cast<std::size_t>(2));
  LLM_CHECK_EQ(ids[0], 0);
  LLM_CHECK_EQ(ids[1], 1);
}

LLM_TEST(GgufImport, AcceptsOldQwenTokenizerWithoutPre) {
  // Старый Qwen1.5 GGUF: архитектура qwen2, но tokenizer.ggml.pre нет.
  GgufBuilder builder;
  builder.add_str("general.architecture", "qwen2");
  builder.add_str("tokenizer.ggml.model", "gpt2");
  const std::vector<std::string> tokens = {"1", "2", "12", "<|endoftext|>"};
  const std::vector<int32_t> types = {1, 1, 1, 3};
  builder.add_str_array("tokenizer.ggml.tokens", tokens);
  builder.add_str_array("tokenizer.ggml.merges",
                        std::vector<std::string>(1, "1 2"));
  builder.add_i32_array("tokenizer.ggml.token_type", types);
  const std::string path =
      write_file("test_gguf_import_qwen15_tok.gguf", builder.build());
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);
  const llm::HfTokenizer tokenizer =
      llm::serialize::tokenizer_from_gguf(file);
  LLM_CHECK(tokenizer.rule() == llm::PretokenizeRule::kQwen2);
  const std::vector<int32_t> ids = tokenizer.encode("12");
  LLM_CHECK_EQ(ids.size(), static_cast<std::size_t>(2));
  LLM_CHECK_EQ(ids[0], 0);
  LLM_CHECK_EQ(ids[1], 1);
}

LLM_TEST(GgufImport, ReadsQwen2ConfigWithBias) {
  GgufBuilder builder;
  builder.add_str("general.architecture", "qwen2");
  builder.add_u32("qwen2.context_length", 32768);
  builder.add_u32("qwen2.block_count", 1);
  builder.add_u32("qwen2.embedding_length", 8);
  builder.add_u32("qwen2.feed_forward_length", 16);
  builder.add_u32("qwen2.attention.head_count", 2);
  builder.add_u32("qwen2.attention.head_count_kv", 1);
  builder.add_u32("qwen2.attention.key_length", 4);
  builder.add_u32("qwen2.attention.value_length", 4);
  builder.add_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
  builder.add_f32("qwen2.rope.freq_base", 1000000.0f);
  // Как у Qwen2.5: sliding_window равен контексту при полном внимании.
  builder.add_u32("qwen2.attention.sliding_window", 32768);
  builder.add_f32_tensor(
      "token_embd.weight",
      {static_cast<uint64_t>(8), static_cast<uint64_t>(10)},
      std::vector<float>(80, 0.0f));
  builder.add_f32_tensor(
      "blk.0.attn_q.bias", {static_cast<uint64_t>(8)},
      std::vector<float>(8, 0.0f));
  const std::string path = write_file(
      "test_gguf_import_qwen2_config.gguf", builder.build());
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);
  const GgufConfig config = llm::serialize::read_gguf_config(file, 32);
  LLM_CHECK_EQ(config.architecture, std::string("qwen2"));
  LLM_CHECK(config.model.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(config.model.ffn == llm::nn::FfnKind::kSwiGlu);
  LLM_CHECK(!config.model.qk_norm);
  LLM_CHECK(config.model.attention_bias);
  LLM_CHECK(!config.model.scale_embeddings);
  LLM_CHECK(!config.model.sandwich_norm);
  LLM_CHECK_EQ(config.model.head_dim(), static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.model.head_dim_override, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.vocab_size, static_cast<int64_t>(10));
  LLM_CHECK_EQ(config.model.max_seq_len, static_cast<int64_t>(32));
}

LLM_TEST(GgufImport, ReadsLlamaMistralConfig) {
  // Mistral/Llama в llama.cpp GGUF хранятся под general.architecture="llama":
  // обычный RMSNorm, SwiGLU, RoPE, без QK-нормы и bias, output отдельный.
  GgufBuilder builder;
  builder.add_str("general.architecture", "llama");
  builder.add_u32("llama.context_length", 131072);
  builder.add_u32("llama.block_count", 2);
  builder.add_u32("llama.embedding_length", 8);
  builder.add_u32("llama.feed_forward_length", 16);
  builder.add_u32("llama.attention.head_count", 2);
  builder.add_u32("llama.attention.head_count_kv", 1);
  builder.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
  builder.add_f32("llama.rope.freq_base", 10000.0f);
  builder.add_f32_tensor(
      "token_embd.weight",
      {static_cast<uint64_t>(8), static_cast<uint64_t>(10)},
      std::vector<float>(80, 0.0f));
  builder.add_f32_tensor(
      "output.weight",
      {static_cast<uint64_t>(8), static_cast<uint64_t>(10)},
      std::vector<float>(80, 0.0f));
  const std::string path =
      write_file("test_gguf_import_llama_mistral_config.gguf", builder.build());
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);
  const GgufConfig config = llm::serialize::read_gguf_config(file, 32);
  LLM_CHECK_EQ(config.architecture, std::string("llama"));
  LLM_CHECK(config.model.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(config.model.ffn == llm::nn::FfnKind::kSwiGlu);
  LLM_CHECK(!config.model.qk_norm);
  LLM_CHECK(!config.model.attention_bias);
  LLM_CHECK(!config.model.mlp_bias);
  LLM_CHECK(!config.model.scale_embeddings);
  LLM_CHECK(!config.model.sandwich_norm);
  LLM_CHECK(!config.model.tie_embeddings);
  LLM_CHECK_EQ(config.model.head_dim(), static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.model.head_dim_override, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.model.vocab_size, static_cast<int64_t>(10));
  LLM_CHECK_EQ(config.model.max_seq_len, static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.model.rope_theta, 10000.0f);
}

LLM_TEST(GgufImport, ReadsQwen2SlidingWindowWithPatternAndMaxWindow) {
  // Окно меньше контекста + массив флагов слоёв (наш экспорт).
  {
    GgufBuilder builder;
    builder.add_str("general.architecture", "qwen2");
    builder.add_u32("qwen2.context_length", 512);
    builder.add_u32("qwen2.block_count", 4);
    builder.add_u32("qwen2.embedding_length", 8);
    builder.add_u32("qwen2.feed_forward_length", 16);
    builder.add_u32("qwen2.attention.head_count", 2);
    builder.add_u32("qwen2.attention.head_count_kv", 1);
    builder.add_u32("qwen2.attention.key_length", 4);
    builder.add_u32("qwen2.attention.value_length", 4);
    builder.add_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    builder.add_f32("qwen2.rope.freq_base", 1000000.0f);
    builder.add_u32("qwen2.attention.sliding_window", 16);
    builder.add_bool_array("qwen2.attention.sliding_window_pattern",
                           {false, true, true, true});
    builder.add_f32_tensor(
        "token_embd.weight", {8, 10}, std::vector<float>(80, 0.0f));
    builder.add_f32_tensor("blk.0.attn_q.bias", {8},
                           std::vector<float>(8, 0.0f));
    const std::string path = write_file(
        "test_gguf_import_qwen2_sliding_pattern.gguf", builder.build());
    const TempFile cleanup(path);
    const GgufFile file = GgufFile::load(path);
    const GgufConfig config = llm::serialize::read_gguf_config(file, 32);
    LLM_CHECK_EQ(config.model.sliding_window, static_cast<int64_t>(16));
    LLM_CHECK_EQ(config.model.layer_sliding.size(),
                 static_cast<std::size_t>(4));
    LLM_CHECK(!config.model.layer_is_sliding(0));
    LLM_CHECK(config.model.layer_is_sliding(1));
    LLM_CHECK(config.model.layer_is_sliding(2));
    LLM_CHECK(config.model.layer_is_sliding(3));
  }
  // Окно меньше контекста + max_window_layers (суффикс HF Qwen2).
  {
    GgufBuilder builder;
    builder.add_str("general.architecture", "qwen2");
    builder.add_u32("qwen2.context_length", 512);
    builder.add_u32("qwen2.block_count", 4);
    builder.add_u32("qwen2.embedding_length", 8);
    builder.add_u32("qwen2.feed_forward_length", 16);
    builder.add_u32("qwen2.attention.head_count", 2);
    builder.add_u32("qwen2.attention.head_count_kv", 1);
    builder.add_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    builder.add_u32("qwen2.attention.sliding_window", 16);
    builder.add_u32("qwen2.attention.max_window_layers", 2);
    builder.add_f32_tensor(
        "token_embd.weight", {8, 10}, std::vector<float>(80, 0.0f));
    builder.add_f32_tensor("blk.0.attn_q.bias", {8},
                           std::vector<float>(8, 0.0f));
    const std::string path = write_file(
        "test_gguf_import_qwen2_sliding_max_window.gguf",
        builder.build());
    const TempFile cleanup(path);
    const GgufFile file = GgufFile::load(path);
    const GgufConfig config = llm::serialize::read_gguf_config(file, 32);
    LLM_CHECK_EQ(config.model.sliding_window, static_cast<int64_t>(16));
    LLM_CHECK_EQ(config.model.layer_sliding.size(),
                 static_cast<std::size_t>(4));
    LLM_CHECK(!config.model.layer_is_sliding(0));
    LLM_CHECK(!config.model.layer_is_sliding(1));
    LLM_CHECK(config.model.layer_is_sliding(2));
    LLM_CHECK(config.model.layer_is_sliding(3));
  }
}
