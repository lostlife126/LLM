// Экспорт Gemma 1/2/3/4, Qwen3 и нашего .bpe в GGUF: круговой тест.
//
// Модель с детерминированными весами экспортируется в GGUF (F32, F16, Q8_0 и
// Q4_0/Q8_0), затем файл читается нашими же читателем, импортёром весов,
// квантованным раннером и токенизатором из метаданных. Для F32 веса обязаны
// вернуться к исходным, для всех режимов логиты раннера обязаны совпасть с
// float32-моделью, собранной из этого же файла. Словарь из GGUF обязан
// кодировать и декодировать текст ровно так же, как исходный .bpe.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/check.h"
#include "infer/gguf_runner.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "serialize/gguf.h"
#include "serialize/gguf_export.h"
#include "serialize/gguf_import.h"
#include "serialize/gguf_writer.h"
#include "tokenizer/bpe.h"
#include "tokenizer/hf_tokenizer.h"
#include "tokenizer/pretokenize.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::testing::TempFile;

llm::Bpe make_bpe() {
  const std::string corpus =
      "привет мир привет мир привет мир! hello world hello world hello world!\n"
      "собственные примеры для обучения словаря: раз, два, три, раз, два, три.\n"
      "0123456789 0123456789 abc abc abc ...\n";
  const llm::Bpe bpe = llm::Bpe::train(corpus, 280, false);
  LLM_CHECK_MSG(bpe.merge_count() > 0, "словарь получился без слияний");
  return bpe;
}

ModelConfig make_config(const std::string& family, int64_t vocab_size) {
  ModelConfig config;
  config.vocab_size = vocab_size;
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
    // Как в пресетах Gemma 2/3: эквивалентно нулю (1/sqrt(head_dim)).
    config.attn_scale_scalar = static_cast<float>(config.head_dim());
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
    config.attn_scale_scalar = static_cast<float>(config.head_dim());
  }
  config.validate();
  return config;
}

ModelConfig expected_config_after_gguf(const ModelConfig& config) {
  ModelConfig expected = config;
  if (config.has_gemma4_features()) {
    return expected;
  }
  // GGUF не хранит query_pre_attn_scalar: эквивалентное head_dim значение
  // после чтения становится нулём.
  expected.attn_scale_scalar = 0.0f;
  return expected;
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

void expect_models_near(Model* expected, Model* actual, double tolerance) {
  std::vector<llm::nn::NamedParameter> a = expected->parameters();
  std::vector<llm::nn::NamedParameter> b = actual->parameters();
  LLM_CHECK_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    LLM_CHECK_MSG(a[i].name == b[i].name,
                  "имя параметра " << i << ": " << a[i].name << " и "
                                   << b[i].name);
    const Tensor left = a[i].value->value().contiguous();
    const Tensor right = b[i].value->value().contiguous();
    LLM_CHECK_EQ(left.numel(), right.numel());
    for (int64_t k = 0; k < left.numel(); ++k) {
      LLM_EXPECT_NEAR(right.data()[k], left.data()[k], tolerance);
    }
  }
}

double max_logits_diff(const std::vector<float>& actual, const Tensor& logits,
                       int64_t position, int64_t vocab_size) {
  const float* expected = logits.data() + position * vocab_size;
  double max_diff = 0.0;
  for (int64_t v = 0; v < vocab_size; ++v) {
    const double diff =
        std::fabs(static_cast<double>(actual[static_cast<std::size_t>(v)]) -
                  static_cast<double>(expected[v]));
    if (diff > max_diff) {
      max_diff = diff;
    }
  }
  return max_diff;
}

}  // namespace

LLM_TEST(GgufExport, ExportsGemmaFamiliesRoundTrip) {
  const llm::Bpe tokenizer = make_bpe();
  const char* families[6] = {"gemma", "gemma2", "gemma3",
                             "gemma4", "qwen3", "qwen2"};
  const llm::serialize::GgufQuant quants[4] = {
      llm::serialize::GgufQuant::kF32, llm::serialize::GgufQuant::kF16,
      llm::serialize::GgufQuant::kQ8_0, llm::serialize::GgufQuant::kQ4_0};
  const char* texts[] = {"привет мир",
                         "hello world",
                         "  пробелы, знаки! и\tтабы\n",
                         "12345, точность... 42?",
                         "смешанный текст 42 и Hello",
                         ""};

  for (int family_index = 0; family_index < 6; ++family_index) {
    const std::string family = families[family_index];
    ModelConfig config;
    if (family == "gemma4" || family == "qwen3" || family == "qwen2") {
      config = family == "gemma4"
                   ? ModelConfig::gemma4()
                   : (family == "qwen3" ? ModelConfig::qwen3()
                                        : ModelConfig::qwen2());
      config.vocab_size = tokenizer.vocab_size();
      config.validate();
    } else {
      config = make_config(family, tokenizer.vocab_size());
    }
    for (int quant_index = 0; quant_index < 4; ++quant_index) {
      const llm::serialize::GgufQuant quant = quants[quant_index];
      Model original(config, 7);
      fill_deterministic(&original);

      const std::string path =
          "test_gguf_export_" + family + "_" +
          llm::serialize::gguf_quant_name(quant) + ".gguf";
      const TempFile cleanup(path);
      const llm::serialize::GgufExportInfo info =
          llm::serialize::export_gguf_model(&original, tokenizer, path, quant,
                                            "test-" + family);
      LLM_CHECK_EQ(info.architecture, family);
      LLM_CHECK_EQ(info.vocab_size, tokenizer.vocab_size());
      LLM_CHECK_EQ(info.merge_count, tokenizer.merge_count());
      LLM_CHECK(info.tensor_count > 0);
      LLM_CHECK(info.file_bytes > 0);

      const llm::serialize::GgufFile file =
          llm::serialize::GgufFile::load(path);
      LLM_CHECK_EQ(static_cast<int64_t>(file.tensors().size()),
                   info.tensor_count);
      const llm::serialize::GgufConfig parsed =
          llm::serialize::read_gguf_config(file, config.max_seq_len);
      LLM_CHECK_EQ(parsed.architecture, family);
      LLM_CHECK_EQ(parsed.name, std::string("test-") + family);
      LLM_CHECK_MSG(parsed.model == expected_config_after_gguf(config),
                    "конфигурация " << family << " разошлась: "
                                    << parsed.model.to_string());

      const llm::serialize::GgufType expected_embed =
          quant == llm::serialize::GgufQuant::kQ4_0 ||
                  quant == llm::serialize::GgufQuant::kQ8_0
              ? llm::serialize::GgufType::kQ8_0
              : (quant == llm::serialize::GgufQuant::kF16
                     ? llm::serialize::GgufType::kF16
                     : llm::serialize::GgufType::kF32);
      const llm::serialize::GgufType expected_layer =
          quant == llm::serialize::GgufQuant::kQ4_0
              ? llm::serialize::GgufType::kQ4_0
              : expected_embed;
      LLM_CHECK(file.tensor("token_embd.weight").type == expected_embed);
      LLM_CHECK(file.tensor("blk.0.attn_q.weight").type == expected_layer);
      LLM_CHECK(file.tensor("blk.0.ffn_down.weight").type == expected_layer);
      LLM_CHECK(file.tensor("output_norm.weight").type ==
                llm::serialize::GgufType::kF32);
      LLM_CHECK(file.tensor("blk.0.attn_norm.weight").type ==
                llm::serialize::GgufType::kF32);
      if (family == "gemma3" || family == "gemma4" || family == "qwen3") {
        LLM_CHECK(file.has_tensor("blk.0.attn_q_norm.weight"));
        LLM_CHECK(file.has_tensor("blk.0.attn_k_norm.weight"));
        LLM_CHECK(file.tensor("blk.0.attn_q_norm.weight").type ==
                  llm::serialize::GgufType::kF32);
      } else {
        LLM_CHECK(!file.has_tensor("blk.0.attn_q_norm.weight"));
      }
      if (family == "gemma2" || family == "gemma3" || family == "gemma4") {
        LLM_CHECK(file.has_tensor("blk.0.post_attention_norm.weight"));
        LLM_CHECK(file.has_tensor("blk.0.post_ffw_norm.weight"));
      }
      if (family == "qwen3") {
        // У Qwen3 нет сэндвич-нормировок, PLE и shared KV.
        LLM_CHECK(!file.has_tensor("blk.0.post_attention_norm.weight"));
        LLM_CHECK(!file.has_tensor("blk.0.post_ffw_norm.weight"));
        LLM_CHECK(!file.has_tensor("blk.0.inp_gate.weight"));
        LLM_CHECK(file.has_tensor("blk.0.ffn_gate.weight"));
        LLM_CHECK(file.has_tensor("blk.0.ffn_up.weight"));
        LLM_CHECK(file.has_tensor("blk.0.ffn_down.weight"));
      }
      if (family == "qwen2") {
        // Qwen2/Qwen2.5: bias у q/k/v, нет QK-нормы, сэндвич-нормировок и PLE.
        LLM_CHECK(file.has_tensor("blk.0.attn_q.bias"));
        LLM_CHECK(file.has_tensor("blk.0.attn_k.bias"));
        LLM_CHECK(file.has_tensor("blk.0.attn_v.bias"));
        LLM_CHECK(file.tensor("blk.0.attn_q.bias").type ==
                  llm::serialize::GgufType::kF32);
        LLM_CHECK(file.tensor("blk.0.attn_k.bias").type ==
                  llm::serialize::GgufType::kF32);
        LLM_CHECK(file.tensor("blk.0.attn_v.bias").type ==
                  llm::serialize::GgufType::kF32);
        LLM_CHECK(!file.has_tensor("blk.0.post_attention_norm.weight"));
        LLM_CHECK(!file.has_tensor("blk.0.post_ffw_norm.weight"));
        LLM_CHECK(!file.has_tensor("blk.0.inp_gate.weight"));
        LLM_CHECK(file.has_tensor("blk.0.ffn_gate.weight"));
        LLM_CHECK(file.has_tensor("blk.0.ffn_up.weight"));
        LLM_CHECK(file.has_tensor("blk.0.ffn_down.weight"));
      }
      if (family == "gemma4") {
        LLM_CHECK(file.has_tensor("per_layer_token_embd.weight"));
        LLM_CHECK(file.has_tensor("per_layer_model_proj.weight"));
        LLM_CHECK(file.has_tensor("per_layer_proj_norm.weight"));
        LLM_CHECK(file.has_tensor("rope_freqs.weight"));
        LLM_CHECK(file.has_tensor("blk.0.inp_gate.weight"));
        LLM_CHECK(file.has_tensor("blk.0.proj.weight"));
        LLM_CHECK(file.has_tensor("blk.0.post_norm.weight"));
        LLM_CHECK(file.has_tensor("blk.0.layer_output_scale.weight"));
        // Shared-KV слои не пишут собственные K/V.
        LLM_CHECK(file.has_tensor("blk.3.attn_k.weight"));
        LLM_CHECK(!file.has_tensor("blk.5.attn_k.weight"));
        LLM_CHECK(!file.has_tensor("blk.5.attn_v.weight"));
      }

      // Токенизатор из GGUF обязан совпасть с исходным .bpe.
      const llm::HfTokenizer from_gguf =
          llm::serialize::tokenizer_from_gguf(file);
      LLM_CHECK(!from_gguf.sentencepiece());
      LLM_CHECK(from_gguf.rule() == llm::PretokenizeRule::kLlmBpe);
      LLM_CHECK_EQ(from_gguf.vocab_size(), tokenizer.vocab_size());
      LLM_CHECK_EQ(from_gguf.token_id("<eos>"), llm::Bpe::kEos);
      for (std::size_t t = 0; t < sizeof(texts) / sizeof(texts[0]); ++t) {
        const std::vector<int32_t> expected_ids = tokenizer.encode(texts[t]);
        const std::vector<int32_t> actual_ids = from_gguf.encode(texts[t]);
        LLM_CHECK_MSG(expected_ids == actual_ids,
                      "токенизация разошлась на \"" << texts[t] << "\"");
        LLM_CHECK_EQ(from_gguf.decode(actual_ids), std::string(texts[t]));
        LLM_CHECK_EQ(tokenizer.decode(expected_ids), std::string(texts[t]));
      }

      // Импорт весов в float32-модель и сверка с квантованным раннером.
      Model reference(parsed.model, 99);
      const llm::serialize::GgufImportReport report =
          llm::serialize::import_gguf_weights(file, &reference);
      LLM_CHECK(report.unused.empty());
      LLM_CHECK_EQ(report.values_copied, reference.parameter_count());
      if (quant == llm::serialize::GgufQuant::kF32) {
        expect_models_near(&original, &reference, 1e-5);
      }

      llm::infer::GgufGemmaRunner runner =
          llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
      LLM_CHECK(runner.config() == parsed.model);
      runner.reset();
      const std::vector<int32_t> ids = {1, 50, 120, 3};
      const double tolerance = quant == llm::serialize::GgufQuant::kF32
                                   ? 1e-2
                                   : 0.15;
      std::vector<int32_t> prefix;
      for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
        prefix.push_back(ids[static_cast<std::size_t>(pos)]);
        const std::vector<float> actual =
            runner.forward_token(ids[static_cast<std::size_t>(pos)], pos);
        const Tensor logits =
            reference.forward(prefix, 1, pos + 1).value().contiguous();
        const double diff =
            max_logits_diff(actual, logits, pos, config.vocab_size);
        LLM_CHECK_MSG(diff <= tolerance,
                      family << " "
                             << llm::serialize::gguf_quant_name(quant)
                             << " позиция " << pos << ": логиты разошлись на "
                             << diff << " (допуск " << tolerance << ")");
      }
    }
  }
}

LLM_TEST(GgufExport, ExportsQwenWithMlpBiasAndRopeScaling) {
  const llm::Bpe tokenizer = make_bpe();
  const llm::serialize::GgufQuant quants[2] = {
      llm::serialize::GgufQuant::kF32, llm::serialize::GgufQuant::kQ8_0};
  for (int variant = 0; variant < 3; ++variant) {
    ModelConfig config = ModelConfig::qwen2();
    config.vocab_size = tokenizer.vocab_size();
    config.max_seq_len = 16;
    config.mlp_bias = true;
    if (variant == 0) {
      config.rope_scaling = ModelConfig::RopeScalingKind::kLinear;
      config.rope_scaling_factor = 2.0f;
    } else if (variant == 1) {
      config.rope_scaling = ModelConfig::RopeScalingKind::kYarn;
      config.rope_scaling_factor = 2.0f;
      config.rope_scaling_original_max = 4;
      config.rope_beta_fast = 32.0f;
      config.rope_beta_slow = 1.0f;
      config.rope_attention_factor =
          static_cast<float>(0.1 * std::log(2.0) + 1.0);
    } else {
      config.rope_scaling = ModelConfig::RopeScalingKind::kLlama3;
      config.rope_scaling_factor = 8.0f;
      config.rope_scaling_original_max = 4;
      config.rope_low_freq_factor = 1.0f;
      config.rope_high_freq_factor = 4.0f;
      config.rope_attention_factor = 1.0f;
    }
    config.validate();
    for (int quant_index = 0; quant_index < 2; ++quant_index) {
      const llm::serialize::GgufQuant quant = quants[quant_index];
      Model original(config, 7);
      fill_deterministic(&original);
      const std::string path =
          "test_gguf_export_qwen2_debts_" + std::to_string(variant) + "_" +
          llm::serialize::gguf_quant_name(quant) + ".gguf";
      const TempFile cleanup(path);
      const llm::serialize::GgufExportInfo info =
          llm::serialize::export_gguf_model(&original, tokenizer, path, quant,
                                            "qwen2-debts");
      LLM_CHECK_EQ(info.architecture, std::string("qwen2"));
      const llm::serialize::GgufFile file =
          llm::serialize::GgufFile::load(path);
      LLM_CHECK(file.has_tensor("blk.0.ffn_gate.bias"));
      LLM_CHECK(file.has_tensor("blk.0.ffn_up.bias"));
      LLM_CHECK(file.has_tensor("blk.0.ffn_down.bias"));
      const llm::serialize::GgufConfig parsed =
          llm::serialize::read_gguf_config(file, config.max_seq_len);
      LLM_CHECK_MSG(parsed.model == config,
                    "конфигурация qwen2+долги разошлась:\n"
                        << parsed.model.to_string() << "\nпротив "
                        << config.to_string());
      Model reference(parsed.model, 99);
      const llm::serialize::GgufImportReport report =
          llm::serialize::import_gguf_weights(file, &reference);
      LLM_CHECK(report.unused.empty());
      LLM_CHECK_EQ(report.values_copied, reference.parameter_count());
      if (quant == llm::serialize::GgufQuant::kF32) {
        expect_models_near(&original, &reference, 1e-5);
      }
      llm::infer::GgufGemmaRunner runner =
          llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
      runner.reset();
      const std::vector<int32_t> ids = {1, 50, 120, 3};
      const double tolerance =
          quant == llm::serialize::GgufQuant::kF32 ? 1e-2 : 0.15;
      std::vector<int32_t> prefix;
      for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
        prefix.push_back(ids[static_cast<std::size_t>(pos)]);
        const std::vector<float> actual = runner.forward_token(
            ids[static_cast<std::size_t>(pos)], pos);
        const Tensor logits =
            reference.forward(prefix, 1, pos + 1).value().contiguous();
        const double diff =
            max_logits_diff(actual, logits, pos, config.vocab_size);
        LLM_CHECK_MSG(diff <= tolerance,
                      "qwen2+долги вариант " << variant << " "
                          << llm::serialize::gguf_quant_name(quant)
                          << " позиция " << pos << ": логиты разошлись на "
                          << diff << " (допуск " << tolerance << ")");
      }
    }
  }
}

LLM_TEST(GgufExport, ExportsQwen2SlidingWindow) {
  const llm::Bpe tokenizer = make_bpe();
  ModelConfig config = ModelConfig::qwen2();
  config.vocab_size = tokenizer.vocab_size();
  config.n_layers = 5;
  config.max_seq_len = 16;
  config.sliding_window = 6;
  config.layer_sliding = {0, 0, 0, 1, 1};
  config.mlp_bias = true;
  config.validate();
  const llm::serialize::GgufQuant quants[2] = {
      llm::serialize::GgufQuant::kF32, llm::serialize::GgufQuant::kQ8_0};
  for (int quant_index = 0; quant_index < 2; ++quant_index) {
    const llm::serialize::GgufQuant quant = quants[quant_index];
    Model original(config, 7);
    fill_deterministic(&original);
    const std::string path =
        std::string("test_gguf_export_qwen2_sliding_") +
        llm::serialize::gguf_quant_name(quant) + ".gguf";
    const TempFile cleanup(path);
    const llm::serialize::GgufExportInfo info =
        llm::serialize::export_gguf_model(&original, tokenizer, path, quant,
                                          "qwen2-sliding");
    LLM_CHECK_EQ(info.architecture, std::string("qwen2"));
    const llm::serialize::GgufFile file =
        llm::serialize::GgufFile::load(path);
    LLM_CHECK_EQ(file.get_uint("qwen2.attention.sliding_window", 0),
                 static_cast<uint64_t>(6));
    const llm::serialize::GgufConfig parsed =
        llm::serialize::read_gguf_config(file, config.max_seq_len);
    LLM_CHECK_MSG(parsed.model == config,
                  "конфигурация qwen2 со скользящим окном разошлась:\n"
                      << parsed.model.to_string() << "\nпротив "
                      << config.to_string());
    LLM_CHECK_EQ(parsed.model.layer_sliding.size(),
                 static_cast<std::size_t>(5));
    LLM_CHECK(!parsed.model.layer_is_sliding(0));
    LLM_CHECK(!parsed.model.layer_is_sliding(2));
    LLM_CHECK(parsed.model.layer_is_sliding(3));
    LLM_CHECK(parsed.model.layer_is_sliding(4));
    Model reference(parsed.model, 99);
    const llm::serialize::GgufImportReport report =
        llm::serialize::import_gguf_weights(file, &reference);
    LLM_CHECK(report.unused.empty());
    if (quant == llm::serialize::GgufQuant::kF32) {
      expect_models_near(&original, &reference, 1e-5);
    }
    llm::infer::GgufGemmaRunner runner =
        llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
    runner.reset();
    const std::vector<int32_t> ids = {1, 50, 120, 3, 77, 88};
    const double tolerance =
        quant == llm::serialize::GgufQuant::kF32 ? 1e-2 : 0.15;
    std::vector<int32_t> prefix;
    for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
      prefix.push_back(ids[static_cast<std::size_t>(pos)]);
      const std::vector<float> actual = runner.forward_token(
          ids[static_cast<std::size_t>(pos)], pos);
      const Tensor logits =
          reference.forward(prefix, 1, pos + 1).value().contiguous();
      const double diff =
          max_logits_diff(actual, logits, pos, config.vocab_size);
      LLM_CHECK_MSG(diff <= tolerance,
                    "qwen2+окно " << llm::serialize::gguf_quant_name(quant)
                                  << " позиция " << pos << ": логиты "
                                  << diff << " (допуск " << tolerance << ")");
    }
  }
}

LLM_TEST(GgufExport, ExportsCheckpointAndRejectsBadModels) {
  const llm::Bpe tokenizer = make_bpe();
  const ModelConfig config = make_config("gemma", tokenizer.vocab_size());
  Model model(config, 7);
  fill_deterministic(&model);

  const std::string checkpoint_path = "test_gguf_export_checkpoint.llmw";
  const TempFile checkpoint_cleanup(checkpoint_path);
  const std::string bpe_path = "test_gguf_export_vocab.bpe";
  const TempFile bpe_cleanup(bpe_path);
  const std::string gguf_path = "test_gguf_export_from_checkpoint.gguf";
  const TempFile gguf_cleanup(gguf_path);
  llm::serialize::save_checkpoint(checkpoint_path, &model, 42);
  tokenizer.save(bpe_path);
  const llm::serialize::GgufExportInfo info = llm::serialize::export_gguf(
      checkpoint_path, bpe_path, gguf_path,
      llm::serialize::GgufQuant::kQ8_0, "from-checkpoint");
  LLM_CHECK_EQ(info.architecture, std::string("gemma"));
  LLM_CHECK_EQ(info.quant, std::string("q8_0"));
  LLM_CHECK(info.file_bytes > 0);

  const llm::serialize::GgufFile file =
      llm::serialize::GgufFile::load(gguf_path);
  LLM_CHECK_EQ(file.get_string("general.name"), std::string("from-checkpoint"));
  const llm::serialize::GgufConfig parsed =
      llm::serialize::read_gguf_config(file, config.max_seq_len);
  LLM_CHECK(parsed.model == config);
  const llm::HfTokenizer tokenizer_from_file =
      llm::serialize::tokenizer_from_gguf(file);
  LLM_CHECK(tokenizer_from_file.encode("привет мир") ==
            tokenizer.encode("привет мир"));

  // Не Gemma (по умолчанию Llama-подобная конфигурация) — отказ.
  ModelConfig llama_like;
  llama_like.vocab_size = tokenizer.vocab_size();
  llama_like.d_model = 32;
  llama_like.n_layers = 1;
  llama_like.n_heads = 2;
  llama_like.n_kv_heads = 1;
  llama_like.max_seq_len = 8;
  llama_like.ffn_hidden = 32;
  llama_like.validate();
  Model llama_model(llama_like, 7);
  const TempFile bad_non_gemma_cleanup("test_gguf_export_bad_non_gemma.gguf");
  LLM_EXPECT_THROWS(llm::serialize::export_gguf_model(
      &llama_model, tokenizer, "test_gguf_export_bad_non_gemma.gguf",
      llm::serialize::GgufQuant::kF32));

  // Q4_0 требует dims[0] кратным 32: d_model=24 — отказ.
  ModelConfig odd = make_config("gemma", tokenizer.vocab_size());
  odd.d_model = 24;
  odd.ffn_hidden = 24;
  odd.n_layers = 1;
  odd.max_seq_len = 8;
  odd.validate();
  Model odd_model(odd, 7);
  const TempFile bad_q4_cleanup("test_gguf_export_bad_q4.gguf");
  LLM_EXPECT_THROWS(llm::serialize::export_gguf_model(
      &odd_model, tokenizer, "test_gguf_export_bad_q4.gguf",
      llm::serialize::GgufQuant::kQ4_0));

  LLM_CHECK(llm::serialize::parse_gguf_quant("q4_0") ==
            llm::serialize::GgufQuant::kQ4_0);
  LLM_CHECK(llm::serialize::parse_gguf_quant("f32") ==
            llm::serialize::GgufQuant::kF32);
  LLM_EXPECT_THROWS(llm::serialize::parse_gguf_quant("q3_k"));
}

LLM_TEST(GgufExport, ExportsQwen35RoundTrip) {
  const llm::Bpe tokenizer = make_bpe();
  const llm::serialize::GgufQuant quants[2] = {
      llm::serialize::GgufQuant::kF32, llm::serialize::GgufQuant::kQ8_0};
  for (int untied = 0; untied < 2; ++untied) {
    ModelConfig config = ModelConfig::qwen35();
    config.vocab_size = tokenizer.vocab_size();
    config.max_seq_len = 16;
    config.tie_embeddings = (untied == 0);
    config.validate();
    const int quant_count = untied == 0 ? 2 : 1;
    for (int quant_index = 0; quant_index < quant_count; ++quant_index) {
      const llm::serialize::GgufQuant quant = quants[quant_index];
      Model original(config, 7);
      fill_deterministic(&original);
      const std::string path =
          std::string("test_gguf_export_qwen35_") +
          (untied == 0 ? "tied_" : "untied_") +
          llm::serialize::gguf_quant_name(quant) + ".gguf";
      const TempFile cleanup(path);
      const llm::serialize::GgufExportInfo info =
          llm::serialize::export_gguf_model(&original, tokenizer, path, quant,
                                            "qwen35-roundtrip");
      LLM_CHECK_EQ(info.architecture, std::string("qwen35"));
      const llm::serialize::GgufFile file =
          llm::serialize::GgufFile::load(path);
      LLM_CHECK(file.has_tensor("blk.0.linear_attention.qkv.weight") == false);
      LLM_CHECK(file.has_tensor("blk.0.attn_qkv.weight"));
      LLM_CHECK(file.has_tensor("blk.0.ssm_conv1d.weight"));
      LLM_CHECK(file.has_tensor("blk.0.ssm_a"));
      LLM_CHECK(file.has_tensor("blk.3.attn_q.weight"));
      LLM_CHECK(file.has_tensor("blk.3.attn_q_norm.weight"));
      LLM_CHECK(file.has_tensor("blk.0.post_attention_norm.weight"));
      LLM_CHECK(!file.has_tensor("blk.0.ffn_norm.weight"));
      LLM_CHECK_EQ(file.has_tensor("output.weight"), untied != 0);
      const llm::serialize::GgufConfig parsed =
          llm::serialize::read_gguf_config(file, config.max_seq_len);
      LLM_CHECK_EQ(parsed.architecture, std::string("qwen35"));
      LLM_CHECK_MSG(parsed.model == config,
                    "конфигурация qwen35 разошлась:\n"
                        << parsed.model.to_string() << "\nпротив "
                        << config.to_string());
      LLM_CHECK_EQ(parsed.qwen35_full_attention_interval,
                   static_cast<int64_t>(4));
      LLM_CHECK_EQ(parsed.qwen35_ssm_conv_kernel,
                   static_cast<int64_t>(4));
      LLM_CHECK_EQ(parsed.qwen35_ssm_state_size,
                   static_cast<int64_t>(16));
      LLM_CHECK_EQ(parsed.qwen35_rope_dim, static_cast<int64_t>(8));
      LLM_CHECK_EQ(parsed.qwen35_recurrent_layers.size(),
                   static_cast<std::size_t>(4));
      LLM_CHECK_EQ(parsed.qwen35_recurrent_layers[0], static_cast<uint8_t>(1));
      LLM_CHECK_EQ(parsed.qwen35_recurrent_layers[3], static_cast<uint8_t>(0));

      Model reference(parsed.model, 99);
      const llm::serialize::GgufImportReport report =
          llm::serialize::import_gguf_weights(file, &reference);
      LLM_CHECK(report.unused.empty());
      LLM_CHECK_EQ(report.values_copied, reference.parameter_count());
      if (quant == llm::serialize::GgufQuant::kF32) {
        expect_models_near(&original, &reference, 1e-5);
      }
      llm::infer::GgufGemmaRunner runner =
          llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
      runner.reset();
      const std::vector<int32_t> ids = {1, 50, 120, 3};
      const double tolerance =
          quant == llm::serialize::GgufQuant::kF32 ? 1e-2 : 0.15;
      std::vector<int32_t> prefix;
      for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
        prefix.push_back(ids[static_cast<std::size_t>(pos)]);
        const std::vector<float> actual = runner.forward_token(
            ids[static_cast<std::size_t>(pos)], pos);
        const Tensor logits =
            reference.forward(prefix, 1, pos + 1).value().contiguous();
        const double diff =
            max_logits_diff(actual, logits, pos, config.vocab_size);
        LLM_CHECK_MSG(diff <= tolerance,
                      "qwen35 untied=" << untied << " "
                                       << llm::serialize::gguf_quant_name(quant)
                                       << " позиция " << pos << ": логиты "
                                       << diff << " (допуск " << tolerance
                                       << ")");
      }
    }
  }
}

LLM_TEST(GgufExport, ExportsQwen35WithMoreValueHeadsThanKeyHeads) {
  const llm::Bpe tokenizer = make_bpe();
  const llm::serialize::GgufQuant quants[2] = {
      llm::serialize::GgufQuant::kF32, llm::serialize::GgufQuant::kQ8_0};
  for (int untied = 0; untied < 2; ++untied) {
    ModelConfig config = ModelConfig::qwen35();
    config.vocab_size = tokenizer.vocab_size();
    config.max_seq_len = 16;
    config.tie_embeddings = (untied == 0);
    // Голов значений вдвое больше голов ключей, как у крупных Qwen3.5: в GGUF
    // они лежат в плиточном порядке (llama.cpp), у нас — сгруппированном.
    config.linear_num_key_heads = 2;
    config.linear_num_value_heads = 4;
    config.validate();
    const int quant_count = untied == 0 ? 2 : 1;
    for (int quant_index = 0; quant_index < quant_count; ++quant_index) {
      const llm::serialize::GgufQuant quant = quants[quant_index];
      Model original(config, 7);
      fill_deterministic(&original);
      const std::string path =
          std::string("test_gguf_export_qwen35v_") +
          (untied == 0 ? "tied_" : "untied_") +
          llm::serialize::gguf_quant_name(quant) + ".gguf";
      const TempFile cleanup(path);
      const llm::serialize::GgufExportInfo info =
          llm::serialize::export_gguf_model(&original, tokenizer, path, quant,
                                            "qwen35-roundtrip");
      LLM_CHECK_EQ(info.architecture, std::string("qwen35"));
      const llm::serialize::GgufFile file =
          llm::serialize::GgufFile::load(path);
      LLM_CHECK(file.has_tensor("blk.0.linear_attention.qkv.weight") == false);
      LLM_CHECK(file.has_tensor("blk.0.attn_qkv.weight"));
      LLM_CHECK(file.has_tensor("blk.0.ssm_conv1d.weight"));
      LLM_CHECK(file.has_tensor("blk.0.ssm_a"));
      LLM_CHECK(file.has_tensor("blk.3.attn_q.weight"));
      LLM_CHECK(file.has_tensor("blk.3.attn_q_norm.weight"));
      LLM_CHECK(file.has_tensor("blk.0.post_attention_norm.weight"));
      LLM_CHECK(!file.has_tensor("blk.0.ffn_norm.weight"));
      LLM_CHECK_EQ(file.has_tensor("output.weight"), untied != 0);
      const llm::serialize::GgufConfig parsed =
          llm::serialize::read_gguf_config(file, config.max_seq_len);
      LLM_CHECK_EQ(parsed.architecture, std::string("qwen35"));
      LLM_CHECK_MSG(parsed.model == config,
                    "конфигурация qwen35 разошлась:\n"
                        << parsed.model.to_string() << "\nпротив "
                        << config.to_string());
      LLM_CHECK_EQ(parsed.qwen35_full_attention_interval,
                   static_cast<int64_t>(4));
      LLM_CHECK_EQ(parsed.qwen35_ssm_conv_kernel,
                   static_cast<int64_t>(4));
      LLM_CHECK_EQ(parsed.qwen35_ssm_state_size,
                   static_cast<int64_t>(16));
      LLM_CHECK_EQ(parsed.qwen35_rope_dim, static_cast<int64_t>(8));
      LLM_CHECK_EQ(parsed.qwen35_recurrent_layers.size(),
                   static_cast<std::size_t>(4));
      LLM_CHECK_EQ(parsed.qwen35_recurrent_layers[0], static_cast<uint8_t>(1));
      LLM_CHECK_EQ(parsed.qwen35_recurrent_layers[3], static_cast<uint8_t>(0));

      Model reference(parsed.model, 99);
      const llm::serialize::GgufImportReport report =
          llm::serialize::import_gguf_weights(file, &reference);
      LLM_CHECK(report.unused.empty());
      LLM_CHECK_EQ(report.values_copied, reference.parameter_count());
      if (quant == llm::serialize::GgufQuant::kF32) {
        expect_models_near(&original, &reference, 1e-5);
      }
      llm::infer::GgufGemmaRunner runner =
          llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
      runner.reset();
      const std::vector<int32_t> ids = {1, 50, 120, 3};
      const double tolerance =
          quant == llm::serialize::GgufQuant::kF32 ? 1e-2 : 0.15;
      std::vector<int32_t> prefix;
      for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
        prefix.push_back(ids[static_cast<std::size_t>(pos)]);
        const std::vector<float> actual = runner.forward_token(
            ids[static_cast<std::size_t>(pos)], pos);
        const Tensor logits =
            reference.forward(prefix, 1, pos + 1).value().contiguous();
        const double diff =
            max_logits_diff(actual, logits, pos, config.vocab_size);
        LLM_CHECK_MSG(diff <= tolerance,
                      "qwen35 untied=" << untied << " "
                                       << llm::serialize::gguf_quant_name(quant)
                                       << " позиция " << pos << ": логиты "
                                       << diff << " (допуск " << tolerance
                                       << ")");
      }
    }
  }
}

// Shared KV Gemma 4 с локальным слоем в конце KV-части (слой 5): источник
// каждого потребителя — последний KV-слой того же типа (HF kv_sharing_modes).
// Раннер и nn::Model выбирают источник независимо, логиты обязаны совпасть.
LLM_TEST(GgufExport, Gemma4SharedKvSourceMatchesBetweenModelAndRunner) {
  const llm::Bpe tokenizer = make_bpe();
  ModelConfig config = ModelConfig::gemma4();
  config.vocab_size = tokenizer.vocab_size();
  config.max_seq_len = 16;
  config.shared_kv_layers = 4;
  config.validate();
  LLM_CHECK_EQ(config.layer_kv_source(9), static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.layer_kv_source(6), static_cast<int64_t>(5));
  Model original(config, 7);
  fill_deterministic(&original);
  const std::string path = "test_gguf_export_gemma4_kv.gguf";
  const TempFile cleanup(path);
  llm::serialize::export_gguf_model(&original, tokenizer, path,
                                    llm::serialize::GgufQuant::kF32,
                                    "gemma4-kv");
  const llm::serialize::GgufFile file = llm::serialize::GgufFile::load(path);
  const llm::serialize::GgufConfig parsed =
      llm::serialize::read_gguf_config(file, config.max_seq_len);
  LLM_CHECK_EQ(parsed.model.shared_kv_layers, static_cast<int64_t>(4));
  Model reference(parsed.model, 99);
  const llm::serialize::GgufImportReport report =
      llm::serialize::import_gguf_weights(file, &reference);
  LLM_CHECK(report.unused.empty());
  llm::infer::GgufGemmaRunner runner =
      llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
  runner.reset();
  const std::vector<int32_t> ids = {1, 50, 120, 3, 77, 9};
  std::vector<int32_t> prefix;
  for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
    prefix.push_back(ids[static_cast<std::size_t>(pos)]);
    const std::vector<float> actual =
        runner.forward_token(ids[static_cast<std::size_t>(pos)], pos);
    const Tensor logits =
        reference.forward(prefix, 1, pos + 1).value().contiguous();
    const double diff =
        max_logits_diff(actual, logits, pos, config.vocab_size);
    LLM_CHECK_MSG(diff <= 1e-2, "gemma4 shared-KV позиция "
                                    << pos << ": логиты " << diff);
  }
}

// Gemma 3 4B и крупнее: линейное масштабирование RoPE глобальных слоёв
// (gemma3.rope.scaling.type=linear). Импорт обязан его прочитать, а раннер и
// nn::Model — применить к глобальным слоям и не применять к локальным.
LLM_TEST(GgufExport, Gemma3LinearRopeScalingSurvivesRoundTrip) {
  const llm::Bpe tokenizer = make_bpe();
  ModelConfig config = make_config("gemma3", tokenizer.vocab_size());
  config.rope_scaling = ModelConfig::RopeScalingKind::kLinear;
  config.rope_scaling_factor = 8.0f;
  config.validate();
  Model original(config, 7);
  fill_deterministic(&original);
  const std::string path = "test_gguf_export_gemma3_rope.gguf";
  const TempFile cleanup(path);
  llm::serialize::export_gguf_model(&original, tokenizer, path,
                                    llm::serialize::GgufQuant::kF32,
                                    "gemma3-rope");
  const llm::serialize::GgufFile file = llm::serialize::GgufFile::load(path);
  const llm::serialize::GgufConfig parsed =
      llm::serialize::read_gguf_config(file, config.max_seq_len);
  LLM_CHECK_MSG(parsed.model == expected_config_after_gguf(config),
                "конфигурация gemma3 разошлась: " << parsed.model.to_string());
  LLM_CHECK(parsed.model.rope_scaling ==
            ModelConfig::RopeScalingKind::kLinear);
  Model reference(parsed.model, 99);
  const llm::serialize::GgufImportReport report =
      llm::serialize::import_gguf_weights(file, &reference);
  LLM_CHECK(report.unused.empty());
  expect_models_near(&original, &reference, 1e-5);
  llm::infer::GgufGemmaRunner runner =
      llm::infer::GgufGemmaRunner::load(file, config.max_seq_len);
  runner.reset();
  // Тот же вес без масштабирования даёт другие логиты: тест чувствителен.
  ModelConfig plain_config = config;
  plain_config.rope_scaling = ModelConfig::RopeScalingKind::kNone;
  Model plain(plain_config, 7);
  fill_deterministic(&plain);
  const std::vector<int32_t> ids = {1, 50, 120, 3, 77, 9, 14, 8, 60, 2};
  const Tensor scaled_logits =
      original.forward(ids, 1, static_cast<int64_t>(ids.size()))
          .value()
          .contiguous();
  const Tensor plain_logits =
      plain.forward(ids, 1, static_cast<int64_t>(ids.size()))
          .value()
          .contiguous();
  double difference = 0.0;
  for (int64_t i = 0; i < scaled_logits.numel(); ++i) {
    difference = std::max(
        difference, static_cast<double>(std::fabs(
                        scaled_logits.data()[i] - plain_logits.data()[i])));
  }
  LLM_CHECK_MSG(difference > 1e-4, "масштабирование RoPE не влияет на логиты");
  std::vector<int32_t> prefix;
  for (int pos = 0; pos < static_cast<int>(ids.size()); ++pos) {
    prefix.push_back(ids[static_cast<std::size_t>(pos)]);
    const std::vector<float> actual =
        runner.forward_token(ids[static_cast<std::size_t>(pos)], pos);
    const Tensor logits =
        reference.forward(prefix, 1, pos + 1).value().contiguous();
    const double diff =
        max_logits_diff(actual, logits, pos, config.vocab_size);
    LLM_CHECK_MSG(diff <= 1e-2,
                  "gemma3 rope позиция " << pos << ": логиты " << diff);
  }
}

// Небольшой файл целиком лежит в буфере ofstream: ошибка записи (кончилось
// место) проявляется только при сбросе буфера при закрытии, и finish() обязан
// её заметить. /dev/full — устройство Linux, на котором любая запись
// заканчивается ENOSPC.
LLM_TEST(GgufExport, FinishReportsWriteFailure) {
#ifdef __linux__
  std::FILE* probe = std::fopen("/dev/full", "wb");
  if (probe == nullptr) {
    return;
  }
  std::fclose(probe);
  llm::serialize::GgufWriter writer("/dev/full");
  writer.add_u32("test.value", 1);
  LLM_EXPECT_THROWS(writer.finish());
#endif
}

LLM_TEST(GgufExport, RejectsExperimentalModules) {
  ModelConfig config = ModelConfig::by_name(
      "tessera:event_memory_rank=16,event_memory_layer=1");
  Model model(config, 1);
  const llm::Bpe tokenizer = make_bpe();
  TempFile file("experimental.gguf");
  LLM_EXPECT_THROWS(llm::serialize::export_gguf_model(
      &model, tokenizer, file.path(), llm::serialize::GgufQuant::kF32, "x"));
}

LLM_TEST(GgufExport, RefusesGateWithoutQwen35Layout) {
  const llm::Bpe tokenizer = make_bpe();
  ModelConfig config = make_config("gemma", tokenizer.vocab_size());
  config.attn_output_gate = true;
  config.validate();
  Model model(config, 7);
  const TempFile cleanup("test_gguf_export_gate.gguf");
  LLM_EXPECT_THROWS(llm::serialize::export_gguf_model(
      &model, tokenizer, "test_gguf_export_gate.gguf",
      llm::serialize::GgufQuant::kF32));
}
