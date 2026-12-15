// Двунаправленное внимание Gemma (EmbeddingGemma): config, чекпоинт и сама
// маска на уровне модели.

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "gradcheck.h"
#include "nn/embedding.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::serialize::HfConfig;

ModelConfig tiny(bool bidirectional, int64_t window, int64_t layers) {
  ModelConfig config;
  config.vocab_size = 31;
  config.d_model = 24;
  config.n_layers = layers;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.attention_head_dim = 8;
  config.max_seq_len = 16;
  config.ffn_hidden = 40;
  config.ffn = llm::nn::FfnKind::kGeGlu;
  config.zero_centered_norm = true;
  config.scale_embeddings = true;
  config.sandwich_norm = true;
  config.qk_norm = true;
  config.norm_eps = 1e-6f;
  config.sliding_window = window;  // у слоёв с окном — r + 1
  config.bidirectional_attention = bidirectional;
  config.validate();
  return config;
}

void scatter(Model* model, uint32_t seed) {
  std::vector<llm::nn::NamedParameter> all = model->parameters();
  uint32_t state = seed;
  for (std::size_t i = 0; i < all.size(); ++i) {
    Tensor& value = all[i].value->value();
    for (int64_t j = 0; j < value.numel(); ++j) {
      state = state * 1664525u + 1013904223u;
      value.data()[j] =
          (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.8f;
    }
  }
}

void copy_weights(Model* from, Model* to) {
  std::vector<llm::nn::NamedParameter> a = from->parameters();
  std::vector<llm::nn::NamedParameter> b = to->parameters();
  LLM_CHECK_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    LLM_CHECK(a[i].name == b[i].name);
    b[i].value->value() = a[i].value->value().contiguous();
  }
}

float max_gap(const Tensor& a, const Tensor& b, int64_t row, int64_t width,
              int64_t row_b = -1) {
  if (row_b < 0) row_b = row;
  float gap = 0.0f;
  for (int64_t k = 0; k < width; ++k)
    gap = std::max(gap, std::fabs(a.data()[row * width + k] -
                                  b.data()[row_b * width + k]));
  return gap;
}

}  // namespace

LLM_TEST(GemmaEncoder, ConfigHalvesTheWindowIntoRadiusAndReadsGemmaOne) {
  const std::string head =
      "{\"vocab_size\": 40, \"hidden_size\": 32, \"num_hidden_layers\": 6, "
      "\"num_attention_heads\": 4, \"num_key_value_heads\": 2, "
      "\"intermediate_size\": 48, \"rms_norm_eps\": 1e-6, "
      "\"max_position_embeddings\": 64, \"head_dim\": 8, ";
  const auto parse = [&](const std::string& body) {
    return llm::serialize::parse_hf_config(head + body + "}", "ручной", 16);
  };
  // Окно 8 -> радиус 4 -> наше окно 5 (запрос и четыре позади).
  const HfConfig even = parse(
      "\"model_type\": \"gemma3_text\", \"use_bidirectional_attention\": true, "
      "\"sliding_window\": 8");
  LLM_CHECK(even.model.bidirectional_attention);
  LLM_CHECK_EQ(even.model.sliding_window, static_cast<int64_t>(5));
  // Нечётное целое делится вниз, как у них: 7 // 2 = 3, окно 4.
  const HfConfig odd = parse(
      "\"model_type\": \"gemma3_text\", \"use_bidirectional_attention\": true, "
      "\"sliding_window\": 7");
  LLM_CHECK_EQ(odd.model.sliding_window, static_cast<int64_t>(4));
  // Без флага окно читается как есть.
  const HfConfig causal =
      parse("\"model_type\": \"gemma3_text\", \"sliding_window\": 8");
  LLM_CHECK(!causal.model.bidirectional_attention);
  LLM_CHECK_EQ(causal.model.sliding_window, static_cast<int64_t>(8));
  // Gemma 2 тоже объявляет поле (configuration_gemma2.py).
  const HfConfig second = parse(
      "\"model_type\": \"gemma2\", \"use_bidirectional_attention\": true, "
      "\"sliding_window\": 8");
  LLM_CHECK(second.model.bidirectional_attention);
  LLM_CHECK_EQ(second.model.sliding_window, static_cast<int64_t>(5));
  // Без окна радиуса нет вовсе.
  const HfConfig none = parse(
      "\"model_type\": \"gemma3_text\", \"use_bidirectional_attention\": true, "
      "\"sliding_window\": null, \"layer_types\": [\"full_attention\", "
      "\"full_attention\", \"full_attention\", \"full_attention\", "
      "\"full_attention\", \"full_attention\"]");
  LLM_CHECK(none.model.bidirectional_attention);
  LLM_CHECK_EQ(none.model.sliding_window, static_cast<int64_t>(0));
  // У первой Gemma поле тоже есть (configuration_gemma.py), окна у неё нет.
  const HfConfig first =
      parse("\"model_type\": \"gemma\", \"use_bidirectional_attention\": true");
  LLM_CHECK(first.model.bidirectional_attention);
  LLM_CHECK_EQ(first.model.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK(!first.model.sandwich_norm);
}

LLM_TEST(GemmaEncoder, FlagIsPartOfIdentityCheckpointAndValidation) {
  const ModelConfig causal = tiny(false, 0, 2);
  const ModelConfig encoder = tiny(true, 0, 2);
  LLM_CHECK(causal != encoder);
  LLM_CHECK(encoder.to_string().find("bidirectional") != std::string::npos);
  const std::string path = "/tmp/llm_gemma_encoder.llmw";
  Model model(tiny(true, 3, 2), 5);
  llm::serialize::save_checkpoint(path, &model, 1);
  LLM_CHECK(llm::serialize::read_config(path) == tiny(true, 3, 2));
  std::remove(path.c_str());
  // Совместимость с вещами, которых режим не проверяли, — отказ.
  ModelConfig sinks = encoder;
  sinks.attention_sinks = true;
  LLM_EXPECT_THROWS(sinks.validate());
}

LLM_TEST(GemmaEncoder, LastPositionMatchesCausalAndEarlierOnesSeeTheFuture) {
  // Один слой без окна: последняя позиция видит весь вход при любой маске,
  // поэтому у неё результат тот же, а у остальных — другой.
  Model causal(tiny(false, 0, 1), 3);
  scatter(&causal, 17);
  Model encoder(tiny(true, 0, 1), 4);
  copy_weights(&causal, &encoder);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1, 22};
  const llm::autograd::NoGradGuard no_grad;
  const Tensor c = causal.forward(ids, 1, 7).value().contiguous();
  const Tensor e = encoder.forward(ids, 1, 7).value().contiguous();
  const int64_t vocab = 31;
  LLM_CHECK_EQ(max_gap(c, e, 6, vocab), 0.0f);
  for (int64_t row = 0; row < 6; ++row)
    LLM_CHECK_GT(max_gap(c, e, row, vocab), 1e-4f);
  // Будущий токен меняет прошлые позиции у энкодера и не меняет у каузальной.
  std::vector<int32_t> changed = ids;
  changed[6] = 5;
  const Tensor c2 = causal.forward(changed, 1, 7).value().contiguous();
  const Tensor e2 = encoder.forward(changed, 1, 7).value().contiguous();
  for (int64_t row = 0; row < 6; ++row) {
    LLM_CHECK_EQ(max_gap(c, c2, row, vocab), 0.0f);
    LLM_CHECK_GT(max_gap(e, e2, row, vocab), 1e-5f);
  }
  // Строки батча не видят друг друга.
  std::vector<int32_t> two = ids;
  two.insert(two.end(), changed.begin(), changed.end());
  const Tensor together = encoder.forward(two, 2, 7).value().contiguous();
  for (int64_t row = 0; row < 7; ++row) {
    LLM_CHECK_EQ(max_gap(together, e, row, vocab), 0.0f);
    LLM_CHECK_EQ(max_gap(together, e2, 7 + row, vocab, row), 0.0f);
  }
}

LLM_TEST(GemmaEncoder, WindowGivesExactlyThePlusMinusRadiusNeighbourhood) {
  // Один слой, окно на всех слоях, радиус r = 2 (наше окно 3). Позиция q
  // видит [q - 2, q + 2]: её результат равен результату энкодера без окна на
  // обрезке [q - 2, q + 2] в строке 2 — относительный поворот одинаков, а
  // абсолютный угол различается только округлением.
  const int64_t radius = 2;
  Model windowed(tiny(true, radius + 1, 1), 6);
  scatter(&windowed, 23);
  Model full(tiny(true, 0, 1), 7);
  copy_weights(&windowed, &full);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1, 22, 5, 11, 2};
  const llm::autograd::NoGradGuard no_grad;
  const Tensor w = windowed.forward(ids, 1, 10).value().contiguous();
  const int64_t vocab = 31;
  for (int64_t q = radius; q + radius < 10; ++q) {
    const std::vector<int32_t> crop(ids.begin() + (q - radius),
                                    ids.begin() + (q + radius + 1));
    const Tensor f = full.forward(crop, 1, 2 * radius + 1).value().contiguous();
    float gap = 0.0f;
    for (int64_t k = 0; k < vocab; ++k)
      gap = std::max(gap, std::fabs(w.data()[q * vocab + k] -
                                    f.data()[radius * vocab + k]));
    LLM_CHECK_MSG(gap < 2e-5f, "позиция " << q << ": " << gap);
  }
  // Токен за радиусом не влияет, внутри радиуса влияет — в обе стороны.
  const int64_t q = 5;
  const auto probe = [&](int64_t at) {
    std::vector<int32_t> other = ids;
    other[static_cast<std::size_t>(at)] =
        (ids[static_cast<std::size_t>(at)] + 7) % 31;
    const Tensor t = windowed.forward(other, 1, 10).value().contiguous();
    return max_gap(w, t, q, vocab);
  };
  LLM_CHECK_EQ(probe(q + radius + 1), 0.0f);
  LLM_CHECK_EQ(probe(q - radius - 1), 0.0f);
  LLM_CHECK_GT(probe(q + radius), 1e-6f);
  LLM_CHECK_GT(probe(q - radius), 1e-6f);
}

LLM_TEST(GemmaEncoder, MixedLayersFullOnesSeeEverythingAndGradientsFlow) {
  // Два слоя: первый с окном, второй полный (период 2). Токен далеко в
  // будущем достигает прошлой позиции только через второй слой.
  ModelConfig config = tiny(true, 2, 2);
  config.sliding_window_period = 2;
  config.validate();
  Model model(config, 8);
  scatter(&model, 29);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1, 22, 5};
  const llm::autograd::NoGradGuard no_grad;
  const Tensor base = model.forward(ids, 1, 8).value().contiguous();
  std::vector<int32_t> other = ids;
  other[7] = 17;
  const Tensor moved = model.forward(other, 1, 8).value().contiguous();
  LLM_CHECK_GT(max_gap(base, moved, 0, 31), 1e-6f);
  // Тот же вход без полного слоя (оба с окном): позиция 0 токена 7 не видит.
  ModelConfig local = tiny(true, 2, 2);
  Model windowed(local, 9);
  copy_weights(&model, &windowed);
  const Tensor wbase = windowed.forward(ids, 1, 8).value().contiguous();
  const Tensor wmoved = windowed.forward(other, 1, 8).value().contiguous();
  LLM_CHECK_EQ(max_gap(wbase, wmoved, 0, 31), 0.0f);
}

LLM_TEST(GemmaEncoder, GradientReachesEveryParameterAndCacheIsRefused) {
  Model model(tiny(true, 3, 2), 10);
  scatter(&model, 31);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1};
  llm::testing::weighted_sum(model.forward(ids, 1, 6), 3).backward();
  for (const llm::nn::NamedParameter& p : model.parameters()) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double total = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i)
      total += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(total > 0.0, "градиент " << p.name << " нулевой");
  }
  llm::nn::KvCache cache(model.config(), 1);
  LLM_EXPECT_THROWS(model.forward(ids, 1, 6, 0, &cache));
  LLM_EXPECT_THROWS(model.forward(ids, 1, 6, 2));
}

namespace {

void make_directory(const std::string& path) { mkdir(path.c_str(), 0755); }

void write_text(const std::string& path, const std::string& text) {
  std::ofstream file(path.c_str(), std::ios::binary);
  file << text;
}

std::string pooling_json(const char* mode) {
  std::string out = "{\"word_embedding_dimension\": 5";
  const char* const all[] = {
      "pooling_mode_cls_token",           "pooling_mode_mean_tokens",
      "pooling_mode_max_tokens",          "pooling_mode_mean_sqrt_len_tokens",
      "pooling_mode_weightedmean_tokens", "pooling_mode_lasttoken"};
  for (const char* name : all)
    out += std::string(", \"") + name +
           "\": " + (std::string(name) == mode ? "true" : "false");
  return out + ", \"include_prompt\": true}";
}

llm::serialize::NamedTensor tensor_of(const std::string& name,
                                      const Tensor& t) {
  llm::serialize::NamedTensor item;
  item.name = name;
  item.value = t;
  return item;
}

void write_dense(const std::string& dir, const Tensor& weight,
                 const Tensor* bias, const char* activation) {
  make_directory(dir);
  std::vector<llm::serialize::NamedTensor> tensors = {
      tensor_of("linear.weight", weight)};
  if (bias != nullptr) tensors.push_back(tensor_of("linear.bias", *bias));
  llm::serialize::write_safetensors(dir + "/model.safetensors", tensors);
  write_text(dir + "/config.json",
             "{\"in_features\": " + std::to_string(weight.dim(1)) +
                 ", \"out_features\": " + std::to_string(weight.dim(0)) +
                 ", \"bias\": " + (bias != nullptr ? "true" : "false") +
                 ", \"activation_function\": \"" + activation + "\"}");
}

Tensor random_matrix(int64_t rows, int64_t cols, uint32_t seed) {
  Tensor t = Tensor::uninitialized(llm::Shape({rows, cols}));
  uint32_t state = seed;
  for (int64_t i = 0; i < t.numel(); ++i) {
    state = state * 1664525u + 1013904223u;
    t.data()[i] = static_cast<float>(state >> 8) / 16777216.0f - 0.5f;
  }
  return t;
}

}  // namespace

LLM_TEST(GemmaEncoder, SentenceTransformerPipelineMatchesDoubleReference) {
  const std::string root = "/tmp/llm_st_pipeline";
  make_directory(root);
  const Tensor w1 = random_matrix(7, 5, 11);  // (out, in) как в файле
  const Tensor b1 = random_matrix(1, 7, 12).reshape(llm::Shape({7}));
  const Tensor w2 = random_matrix(3, 7, 13);
  write_text(
      root + "/modules.json",
      "[{\"idx\": 0, \"name\": \"0\", \"path\": \"\", \"type\": "
      "\"sentence_transformers.models.Transformer\"}, {\"idx\": 1, "
      "\"name\": \"1\", \"path\": \"1_Pooling\", \"type\": "
      "\"sentence_transformers.models.Pooling\"}, {\"idx\": 2, \"name\": "
      "\"2\", \"path\": \"2_Dense\", \"type\": "
      "\"sentence_transformers.models.Dense\"}, {\"idx\": 3, \"name\": "
      "\"3\", \"path\": \"3_Dense\", \"type\": "
      "\"sentence_transformers.models.Dense\"}, {\"idx\": 4, \"name\": "
      "\"4\", \"path\": \"4_Normalize\", \"type\": "
      "\"sentence_transformers.models.Normalize\"}]");
  make_directory(root + "/1_Pooling");
  write_dense(root + "/2_Dense", w1, &b1, "torch.nn.modules.activation.Tanh");
  write_dense(root + "/3_Dense", w2, nullptr,
              "torch.nn.modules.linear.Identity");
  make_directory(root + "/4_Normalize");

  Tensor hidden = random_matrix(6, 5, 21);
  // Колонка 0 целиком отрицательна (максимум по ней отрицателен), колонка 1
  // целиком положительна.
  for (int t = 0; t < 6; ++t) {
    hidden.data()[t * 5] = -0.1f - 0.05f * static_cast<float>(t);
    hidden.data()[t * 5 + 1] = 0.2f + 0.05f * static_cast<float>(t);
  }
  const char* const modes[] = {
      "pooling_mode_mean_tokens", "pooling_mode_cls_token",
      "pooling_mode_max_tokens", "pooling_mode_mean_sqrt_len_tokens"};
  for (const char* mode : modes) {
    write_text(root + "/1_Pooling/config.json", pooling_json(mode));
    const llm::nn::EmbeddingPipeline pipeline =
        llm::nn::EmbeddingPipeline::read(root);
    LLM_CHECK_EQ(pipeline.steps().size(), static_cast<std::size_t>(4));
    // Эталон на double по определениям из sentence-transformers.
    std::vector<double> pooled(5, 0.0);
    for (int k = 0; k < 5; ++k) {
      double acc = std::string(mode) == "pooling_mode_max_tokens" ? -1e9 : 0.0;
      if (std::string(mode) == "pooling_mode_cls_token") {
        acc = hidden.data()[k];
      } else {
        for (int t = 0; t < 6; ++t) {
          const double v = hidden.data()[t * 5 + k];
          acc = std::string(mode) == "pooling_mode_max_tokens"
                    ? std::max(acc, v)
                    : acc + v;
        }
      }
      if (std::string(mode) == "pooling_mode_mean_tokens") acc /= 6.0;
      if (std::string(mode) == "pooling_mode_mean_sqrt_len_tokens")
        acc /= std::sqrt(6.0);
      pooled[static_cast<std::size_t>(k)] = acc;
    }
    std::vector<double> first(7, 0.0);
    for (int o = 0; o < 7; ++o) {
      double acc = b1.data()[o];
      for (int i = 0; i < 5; ++i)
        acc += pooled[static_cast<std::size_t>(i)] * w1.data()[o * 5 + i];
      first[static_cast<std::size_t>(o)] = std::tanh(acc);
    }
    std::vector<double> second(3, 0.0);
    double norm = 0.0;
    for (int o = 0; o < 3; ++o) {
      for (int i = 0; i < 7; ++i)
        second[static_cast<std::size_t>(o)] +=
            first[static_cast<std::size_t>(i)] * w2.data()[o * 7 + i];
      norm += second[static_cast<std::size_t>(o)] *
              second[static_cast<std::size_t>(o)];
    }
    norm = std::sqrt(norm);
    const std::vector<float> got = pipeline.apply(hidden);
    LLM_CHECK_EQ(got.size(), static_cast<std::size_t>(3));
    double unit = 0.0;
    for (int o = 0; o < 3; ++o) {
      LLM_CHECK_MSG(
          std::fabs(got[static_cast<std::size_t>(o)] -
                    second[static_cast<std::size_t>(o)] / norm) < 2e-6,
          mode << " " << o);
      unit += static_cast<double>(got[static_cast<std::size_t>(o)]) *
              got[static_cast<std::size_t>(o)];
    }
    LLM_CHECK(std::fabs(unit - 1.0) < 1e-5);
  }
  // Одна строка: среднее равно самой строке, а не делится на что-то ещё.
  {
    write_text(root + "/1_Pooling/config.json",
               pooling_json("pooling_mode_mean_tokens"));
    const llm::nn::EmbeddingPipeline pipeline =
        llm::nn::EmbeddingPipeline::read(root);
    Tensor one = Tensor::uninitialized(llm::Shape({1, 5}));
    for (int k = 0; k < 5; ++k) one.data()[k] = hidden.data()[2 * 5 + k];
    write_text(root + "/1_Pooling/config.json",
               pooling_json("pooling_mode_cls_token"));
    const std::vector<float> cls_of_row =
        llm::nn::EmbeddingPipeline::read(root).apply(one);
    const std::vector<float> mean_of_row = pipeline.apply(one);
    for (std::size_t k = 0; k < 3; ++k)
      LLM_CHECK(std::fabs(cls_of_row[k] - mean_of_row[k]) < 1e-6f);
  }
  // Режимы разные между собой (иначе сверка выше доказала бы мало).
  write_text(root + "/1_Pooling/config.json",
             pooling_json("pooling_mode_mean_tokens"));
  const std::vector<float> mean =
      llm::nn::EmbeddingPipeline::read(root).apply(hidden);
  write_text(root + "/1_Pooling/config.json",
             pooling_json("pooling_mode_max_tokens"));
  const std::vector<float> max =
      llm::nn::EmbeddingPipeline::read(root).apply(hidden);
  LLM_CHECK_GT(std::fabs(mean[0] - max[0]) + std::fabs(mean[1] - max[1]),
               1e-4f);

  // Отказы: не поддержанные и неоднозначные режимы, неизвестные активации и
  // модули, форма веса не та, энкодер не двунаправленный.
  write_text(root + "/1_Pooling/config.json",
             pooling_json("pooling_mode_lasttoken"));
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  write_text(root + "/1_Pooling/config.json",
             pooling_json("pooling_mode_weightedmean_tokens"));
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  write_text(root + "/1_Pooling/config.json", pooling_json("none"));
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  write_text(
      root + "/1_Pooling/config.json",
      "{\"pooling_mode_mean_tokens\": true, \"pooling_mode_cls_token\": true}");
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  write_text(root + "/1_Pooling/config.json",
             "{\"pooling_mode_mean_tokens\": true, "
             "\"pooling_mode_lasttoken\": true}");
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  write_text(root + "/1_Pooling/config.json",
             "{\"pooling_mode_mean_tokens\": true, "
             "\"pooling_mode_weightedmean_tokens\": true}");
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  write_text(root + "/1_Pooling/config.json",
             pooling_json("pooling_mode_mean_tokens"));
  write_dense(root + "/3_Dense", w2, nullptr,
              "torch.nn.modules.activation.ReLU");
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  write_dense(root + "/3_Dense", w2, nullptr,
              "torch.nn.modules.linear.Identity");
  write_text(root + "/3_Dense/config.json",
             "{\"in_features\": 6, \"out_features\": 3, \"bias\": false, "
             "\"activation_function\": \"torch.nn.modules.linear.Identity\"}");
  LLM_EXPECT_THROWS(llm::nn::EmbeddingPipeline::read(root));
  Model causal(tiny(false, 0, 1), 3);
  llm::nn::EmbeddingStep pool;
  pool.kind = llm::nn::EmbeddingStep::kPooling;
  const llm::nn::EmbeddingPipeline plain(
      std::vector<llm::nn::EmbeddingStep>(1, pool));
  LLM_EXPECT_THROWS(plain.embed(causal, {1, 2, 3}));

  // Сквозной вызов: те же скрытые состояния, что отдаёт сам энкодер.
  Model encoder(tiny(true, 0, 1), 4);
  scatter(&encoder, 41);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7};
  const std::vector<float> direct = plain.embed(encoder, ids);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor states = encoder.hidden_states(ids, 1, 5).value().contiguous();
  for (int64_t k = 0; k < 24; ++k) {
    double mean_k = 0.0;
    for (int t = 0; t < 5; ++t) mean_k += states.data()[t * 24 + k];
    LLM_CHECK(std::fabs(direct[static_cast<std::size_t>(k)] - mean_k / 5.0) <
              1e-5);
  }
}

LLM_TEST(GemmaEncoder, BaseModelFileWithoutModelPrefixIsRead) {
  // EmbeddingGemma хранится как Gemma3TextModel: имена без model., без головы.
  ModelConfig config = tiny(true, 3, 2);
  config.sliding_window_period = 2;
  config.validate();
  Model source(config, 12);
  scatter(&source, 61);
  std::vector<llm::serialize::NamedTensor> file;
  const std::vector<llm::serialize::NamedTensor> all =
      llm::serialize::export_hf_weights(&source);
  for (llm::serialize::NamedTensor t : all) {
    LLM_CHECK(t.name.compare(0, 6, "model.") == 0);
    t.name = t.name.substr(6);
    file.push_back(t);
  }
  const std::string path = "/tmp/llm_gemma_base.safetensors";
  llm::serialize::write_safetensors(path, file);
  HfConfig read;
  read.model = config;
  read.tie_embeddings = true;
  Model restored(config, 1);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(llm::serialize::SafeTensors::load(path),
                                        read, &restored);
  LLM_CHECK(report.unused.empty());
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1};
  const llm::autograd::NoGradGuard no_grad;
  const Tensor a = source.hidden_states(ids, 1, 6).value().contiguous();
  const Tensor b = restored.hidden_states(ids, 1, 6).value().contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) LLM_CHECK(a.data()[i] == b.data()[i]);
  // С головой: lm_head.weight лежит рядом и имя не меняет.
  ModelConfig untied = config;
  untied.tie_embeddings = false;
  untied.validate();
  Model head_source(untied, 13);
  scatter(&head_source, 62);
  std::vector<llm::serialize::NamedTensor> headed;
  for (llm::serialize::NamedTensor t :
       llm::serialize::export_hf_weights(&head_source)) {
    if (t.name.compare(0, 6, "model.") == 0) t.name = t.name.substr(6);
    headed.push_back(t);
  }
  llm::serialize::write_safetensors(path, headed);
  HfConfig untied_read;
  untied_read.model = untied;
  untied_read.tie_embeddings = false;
  Model head_restored(untied, 2);
  const llm::serialize::HfImportReport head_report =
      llm::serialize::import_hf_weights(llm::serialize::SafeTensors::load(path),
                                        untied_read, &head_restored);
  LLM_CHECK(head_report.unused.empty());
  const Tensor c = head_source.forward(ids, 1, 6).value().contiguous();
  const Tensor d = head_restored.forward(ids, 1, 6).value().contiguous();
  for (int64_t i = 0; i < c.numel(); ++i) LLM_CHECK(c.data()[i] == d.data()[i]);
  std::remove(path.c_str());
}
