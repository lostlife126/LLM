// Qwen3-VL-MoE (текстовая часть): описание, слитые эксперты, M-RoPE.
//
// Устройство текста — Qwen3-MoE (роутер softmax с нормировкой выбранных весов
// всегда, эксперты без общего) с M-RoPE Qwen3-VL; в файле эксперты лежат либо
// по одному (прежняя выкладка), либо двумя 3-мерными тензорами (нынешний
// transformers). Слитый файл здесь собирается из выгрузки модели по
// независимому правилу: gate_up_proj = склейка (gate, up) по строкам.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "gradcheck.h"
#include "nn/model.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::serialize::NamedTensor;
using llm::testing::random_tensor;

std::string moe_vl_config(const std::string& text_extra,
                          const std::string& outer_extra = "",
                          const std::string& only_dense = "[0]") {
  return std::string(
             "{\"architectures\":[\"Qwen3VLMoeForConditionalGeneration\"],"
             "\"model_type\":\"qwen3_vl_moe\",\"image_token_id\":15,"
             "\"video_token_id\":14,\"vision_start_token_id\":13,"
             "\"vision_end_token_id\":12,\"tie_word_embeddings\":false,"
             "\"vision_config\":{\"depth\":2,\"deepstack_visual_indexes\":[0,1]"
             "},"
             "\"text_config\":{\"model_type\":\"qwen3_vl_moe_text\","
             "\"vocab_size\":16,\"hidden_size\":48,\"intermediate_size\":24,"
             "\"num_hidden_layers\":3,\"num_attention_heads\":4,"
             "\"num_key_value_heads\":2,\"head_dim\":12,"
             "\"hidden_act\":\"silu\",\"rms_norm_eps\":1e-06,"
             "\"attention_bias\":false,\"max_position_embeddings\":32768,"
             "\"num_experts\":4,\"num_experts_per_tok\":2,"
             "\"moe_intermediate_size\":8,\"mlp_only_layers\":" +
             only_dense +
             ",\"rope_parameters\":{\"rope_type\":\"default\","
             "\"rope_theta\":5000000.0,\"mrope_interleaved\":true,"
             "\"mrope_section\":[3,2,1]}") +
         text_extra + "}" + outer_extra + "}";
}

void randomize(llm::nn::Model* model, std::uint64_t seed) {
  std::vector<llm::nn::NamedParameter> params = model->parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    Tensor& value = params[i].value->value();
    const bool is_norm = params[i].name.find("norm") != std::string::npos;
    const Tensor fresh = random_tensor(
        value.shape(), ++seed, is_norm ? 0.6f : -0.5f, is_norm ? 1.4f : 0.5f);
    for (int64_t k = 0; k < value.numel(); ++k)
      value.data()[k] = fresh.data()[k];
  }
}

double at(const Tensor& t, int64_t i) { return t.data()[i]; }

}  // namespace

LLM_TEST(Qwen3VlMoe, ConfigIsReadWithMoeFieldsAndRefusals) {
  const llm::serialize::HfConfig config =
      llm::serialize::parse_hf_config(moe_vl_config(""), "vlmoe", 16);
  const llm::nn::ModelConfig& m = config.model;
  LLM_CHECK(config.vision_wrapper);
  LLM_CHECK_EQ(m.moe_experts, static_cast<int64_t>(4));
  LLM_CHECK_EQ(m.moe_experts_per_token, static_cast<int64_t>(2));
  LLM_CHECK_EQ(m.moe_hidden, static_cast<int64_t>(8));
  LLM_CHECK_EQ(m.moe_period, static_cast<int64_t>(1));
  LLM_CHECK_EQ(m.moe_first_dense, static_cast<int64_t>(1));  // mlp_only_layers
  LLM_CHECK_EQ(m.moe_shared_hidden, static_cast<int64_t>(0));
  LLM_CHECK(m.moe_normalize_weights);  // всегда у их роутера
  LLM_CHECK(!m.layer_is_sparse(0) && m.layer_is_sparse(1) &&
            m.layer_is_sparse(2));
  LLM_CHECK(m.qk_norm && m.mrope_interleaved);
  LLM_CHECK_EQ(m.mrope_time, static_cast<int64_t>(3));
  LLM_CHECK_EQ(config.architecture,
               std::string("Qwen3VLMoeForConditionalGeneration"));
  LLM_CHECK(config.has_vision);

  // num_local_experts — то же число под вторым именем (attribute_map).
  std::string renamed = moe_vl_config("");
  const std::size_t at_name = renamed.find("\"num_experts\"");
  renamed.replace(at_name, std::string("\"num_experts\"").size(),
                  "\"num_local_experts\"");
  LLM_CHECK(llm::serialize::parse_hf_config(renamed, "alias", 16).model == m);
  // Два имени с разными числами — отказ.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      moe_vl_config(",\"num_local_experts\":5"), "alias", 16));

  // Умолчания класса при опущенных полях: 60 экспертов, 4 на токен, 1408.
  const std::string bare =
      "{\"model_type\":\"qwen3_vl_moe\",\"vision_config\":{},"
      "\"text_config\":{\"vocab_size\":16,\"hidden_size\":48,"
      "\"intermediate_size\":24,\"num_hidden_layers\":2,"
      "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":12,"
      "\"rms_norm_eps\":1e-06,\"rope_parameters\":{\"mrope_section\":[3,2,1]}}"
      "}";
  const llm::serialize::HfConfig defaults =
      llm::serialize::parse_hf_config(bare, "bare", 16);
  LLM_CHECK_EQ(defaults.model.moe_experts, static_cast<int64_t>(60));
  LLM_CHECK_EQ(defaults.model.moe_experts_per_token, static_cast<int64_t>(4));
  LLM_CHECK_EQ(defaults.model.moe_hidden, static_cast<int64_t>(1408));
  LLM_CHECK_EQ(defaults.model.mrope_time, static_cast<int64_t>(3));

  // Без mrope_section: умолчания Qwen3-VL — [24, 20, 20] (голова 128, 64 пары).
  const std::string no_section =
      "{\"model_type\":\"qwen3_vl_moe\",\"vision_config\":{},"
      "\"text_config\":{\"vocab_size\":16,\"hidden_size\":1024,"
      "\"intermediate_size\":24,\"num_hidden_layers\":2,"
      "\"num_attention_heads\":8,\"num_key_value_heads\":2,"
      "\"head_dim\":128,\"rms_norm_eps\":1e-06}}";
  const llm::serialize::HfConfig sections =
      llm::serialize::parse_hf_config(no_section, "sections", 16);
  LLM_CHECK_EQ(sections.model.mrope_time, static_cast<int64_t>(24));
  LLM_CHECK_EQ(sections.model.mrope_height, static_cast<int64_t>(20));
  LLM_CHECK_EQ(sections.model.mrope_width, static_cast<int64_t>(20));
  LLM_CHECK(sections.model.mrope_interleaved);
  LLM_CHECK(sections.model.rope_theta == 500000.0f);

  // Шаг разреженных слоёв (без списка плотных).
  const llm::serialize::HfConfig stepped = llm::serialize::parse_hf_config(
      moe_vl_config(",\"decoder_sparse_step\":2", "", "[]"), "step", 16);
  LLM_CHECK_EQ(stepped.model.moe_period, static_cast<int64_t>(2));
  LLM_CHECK_EQ(stepped.model.moe_first_dense, static_cast<int64_t>(0));

  // Отказы: поля, которых у класса нет (общий эксперт, norm_topk_prob), и
  // список плотных слоёв не из начала.
  const auto parse = [](const std::string& text) {
    return llm::serialize::parse_hf_config(text, "vlmoe", 16);
  };
  LLM_EXPECT_THROWS(parse(moe_vl_config(",\"norm_topk_prob\":false")));
  LLM_EXPECT_THROWS(
      parse(moe_vl_config(",\"shared_expert_intermediate_size\":8")));
  LLM_EXPECT_THROWS(parse(moe_vl_config(",\"mystery\":1")));
  LLM_EXPECT_THROWS(parse(moe_vl_config(",\"decoder_sparse_step\":0")));
  LLM_EXPECT_THROWS(parse(moe_vl_config("", ",\"mystery\":1")));
}

LLM_TEST(Qwen3VlMoe, FusedAndPerExpertFilesGiveTheSameModel) {
  const llm::serialize::HfConfig config =
      llm::serialize::parse_hf_config(moe_vl_config(""), "vlmoe", 16);
  llm::nn::Model source(config.model, 9301);
  randomize(&source, 5000);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6};
  const Tensor before = source.forward(ids, 1, 9).value().contiguous();
  double signal = 0.0;
  for (int64_t i = 0; i < before.numel(); ++i)
    signal = std::max(signal, std::fabs(at(before, i)));
  LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");

  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  const int64_t experts = config.model.moe_experts;
  const int64_t width = config.model.moe_hidden;
  const int64_t d = config.model.d_model;

  // Слитый вид: gate_up_proj (E, 2I, d) = для каждого эксперта строки gate,
  // потом строки up; down_proj (E, d, I) — матрицы down как есть.
  std::vector<NamedTensor> fused;
  int fused_layers = 0;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    const std::string& name = plain[i].name;
    if (name.find(".mlp.experts.") != std::string::npos) continue;
    fused.push_back(plain[i]);
  }
  for (int layer = 0; layer < config.model.n_layers; ++layer) {
    const std::string base =
        "model.layers." + std::to_string(layer) + ".mlp.experts.";
    const auto find = [&](const std::string& name) -> const Tensor* {
      for (std::size_t i = 0; i < plain.size(); ++i)
        if (plain[i].name == name) return &plain[i].value;
      return nullptr;
    };
    if (find(base + "0.gate_proj.weight") == nullptr) continue;
    ++fused_layers;
    NamedTensor gate_up;
    gate_up.name = base + "gate_up_proj";
    gate_up.value = Tensor::zeros(llm::Shape({experts, 2 * width, d}));
    NamedTensor down;
    down.name = base + "down_proj";
    down.value = Tensor::zeros(llm::Shape({experts, d, width}));
    for (int64_t e = 0; e < experts; ++e) {
      const std::string one = base + std::to_string(e) + ".";
      const Tensor* g = find(one + "gate_proj.weight");
      const Tensor* u = find(one + "up_proj.weight");
      const Tensor* o = find(one + "down_proj.weight");
      LLM_CHECK(g != nullptr && u != nullptr && o != nullptr);
      for (int64_t r = 0; r < width; ++r)
        for (int64_t c = 0; c < d; ++c) {
          gate_up.value.data()[(e * 2 * width + r) * d + c] =
              g->data()[r * d + c];
          gate_up.value.data()[(e * 2 * width + width + r) * d + c] =
              u->data()[r * d + c];
        }
      for (int64_t r = 0; r < d; ++r)
        for (int64_t c = 0; c < width; ++c)
          down.value.data()[(e * d + r) * width + c] = o->data()[r * width + c];
    }
    fused.push_back(gate_up);
    fused.push_back(down);
  }
  LLM_CHECK_EQ(fused_layers, 2);  // слой 0 плотный

  for (int variant = 0; variant < 2; ++variant) {
    const std::vector<NamedTensor>& source_file = variant == 0 ? plain : fused;
    std::vector<NamedTensor> file;
    for (std::size_t i = 0; i < source_file.size(); ++i) {
      NamedTensor t = source_file[i];
      if (t.name.compare(0, 6, "model.") == 0)
        t.name = "model.language_model." + t.name.substr(6);
      file.push_back(t);
    }
    const std::string path = "/tmp/llm_q3vlmoe.safetensors";
    llm::serialize::write_safetensors(path, file);
    llm::nn::Model restored(config.model, 1);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(
            llm::serialize::SafeTensors::load(path), config, &restored);
    LLM_CHECK_MSG(
        report.unused.empty(),
        "не прочитано: " << (report.unused.empty() ? std::string()
                                                   : report.unused[0]));
    const Tensor after = restored.forward(ids, 1, 9).value().contiguous();
    for (int64_t i = 0; i < before.numel(); ++i)
      LLM_CHECK_MSG(at(before, i) == at(after, i),
                    "логит " << i << ", вид " << variant);
    std::remove(path.c_str());
  }

  // Слитый тензор не той формы (оси переставлены) отвергается, а не читается.
  {
    std::vector<NamedTensor> bad = fused;
    for (std::size_t i = 0; i < bad.size(); ++i) {
      if (bad[i].name.find("gate_up_proj") != std::string::npos) {
        bad[i].value = Tensor::zeros(llm::Shape({experts, d, 2 * width}));
        break;
      }
    }
    for (std::size_t i = 0; i < bad.size(); ++i)
      if (bad[i].name.compare(0, 6, "model.") == 0)
        bad[i].name = "model.language_model." + bad[i].name.substr(6);
    const std::string path = "/tmp/llm_q3vlmoe_bad.safetensors";
    llm::serialize::write_safetensors(path, bad);
    llm::nn::Model restored(config.model, 1);
    LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(
        llm::serialize::SafeTensors::load(path), config, &restored));
    std::remove(path.c_str());
  }
}
