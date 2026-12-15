// PaliGemma: config, линейный проектор SigLIP, префикс с двунаправленным
// вниманием (prefix-LM), чтение файла. Эталоны — независимые: проектор на
// циклах и double, маска — сравнением с энкодером и с каузальной моделью.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "gradcheck.h"
#include "image/image.h"
#include "nn/image_input.h"
#include "nn/model.h"
#include "nn/siglip.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::nn::ImageFeatures;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::nn::SiglipConfig;
using llm::nn::SiglipEncoder;
using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::serialize::SafeTensors;

SiglipConfig tiny_siglip() {
  SiglipConfig c;
  c.hidden_size = 16;
  c.intermediate_size = 24;
  c.num_layers = 2;
  c.num_heads = 2;
  c.channels = 3;
  c.image_size = 8;
  c.patch_size = 2;  // 16 патчей
  c.text_hidden = 24;
  c.mm_tokens_per_image = 16;
  c.linear_projector = true;
  return c;
}

ModelConfig gemma1(int64_t layers, bool bidirectional) {
  ModelConfig c;
  c.vocab_size = 37;
  c.d_model = 24;
  c.n_layers = layers;
  c.n_heads = 4;
  c.n_kv_heads = 1;
  c.attention_head_dim = 8;
  c.max_seq_len = 32;
  c.ffn_hidden = 40;
  c.ffn = llm::nn::FfnKind::kGeGlu;
  c.zero_centered_norm = true;
  c.scale_embeddings = true;
  c.norm_eps = 1e-6f;
  c.bidirectional_attention = bidirectional;
  c.validate();
  return c;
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

float row_gap(const Tensor& a, int64_t ra, const Tensor& b, int64_t rb,
              int64_t width) {
  float gap = 0.0f;
  for (int64_t k = 0; k < width; ++k)
    gap = std::max(
        gap, std::fabs(a.data()[ra * width + k] - b.data()[rb * width + k]));
  return gap;
}

const char* kTextGemma =
    "{\"model_type\": \"gemma\", \"hidden_size\": 24, \"intermediate_size\": "
    "40, "
    "\"num_hidden_layers\": 2, \"num_attention_heads\": 4, "
    "\"num_key_value_heads\": 1, \"head_dim\": 8, \"vocab_size\": 37, "
    "\"num_image_tokens\": 16, \"is_encoder_decoder\": false, "
    "\"use_bidirectional_attention\": true}";

const char* kVision =
    "{\"model_type\": \"siglip_vision_model\", \"hidden_size\": 16, "
    "\"intermediate_size\": 24, \"num_hidden_layers\": 2, "
    "\"num_attention_heads\": 2, \"image_size\": 8, \"patch_size\": 2, "
    "\"projection_dim\": 24, \"projector_hidden_act\": \"gelu_fast\", "
    "\"vision_use_head\": false, \"num_image_tokens\": 16}";

std::string paligemma(const std::string& text, const std::string& vision,
                      const std::string& extra, int projection = 24) {
  return "{\"architectures\": [\"PaliGemmaForConditionalGeneration\"], "
         "\"model_type\": \"paligemma\", \"text_config\": " +
         text + ", \"vision_config\": " + vision +
         ", \"image_token_index\": 30, \"projection_dim\": " +
         std::to_string(projection) +
         ", \"hidden_size\": 24, \"vocab_size\": 37" + extra + "}";
}

}  // namespace

LLM_TEST(PaliGemma, ConfigReadsBothTextClassesWithTheirDefaultsAndRefusals) {
  const HfConfig first = llm::serialize::parse_hf_config(
      paligemma(kTextGemma, kVision, ""), "pg", 32);
  LLM_CHECK(first.vision_wrapper && first.has_siglip);
  LLM_CHECK_EQ(first.image_token_id, static_cast<int64_t>(30));
  LLM_CHECK(first.siglip.linear_projector);
  LLM_CHECK_EQ(first.siglip.text_hidden, static_cast<int64_t>(24));
  LLM_CHECK_EQ(first.siglip.mm_tokens_per_image, static_cast<int64_t>(16));
  LLM_CHECK(first.tie_embeddings);
  // Префикс-LM задаётся не флагом текста: у PaliGemma он «истина» по
  // умолчанию, а маска каузальная вне префикса.
  LLM_CHECK(!first.model.bidirectional_attention);
  LLM_CHECK(!first.model.sandwich_norm && first.model.scale_embeddings);
  LLM_CHECK_EQ(first.model.n_kv_heads, static_cast<int64_t>(1));
  // Умолчания подконфигов: без полей — 2048, 18 слоёв, голова ключей одна;
  // башня 1152 / 4096 / 14 / 224 / 27 / 16.
  const HfConfig bare = llm::serialize::parse_hf_config(
      "{\"model_type\": \"paligemma\", \"text_config\": {}, "
      "\"vision_config\": {}}",
      "pg", 32);
  LLM_CHECK_EQ(bare.model.d_model, static_cast<int64_t>(2048));
  LLM_CHECK_EQ(bare.model.n_layers, static_cast<int64_t>(18));
  LLM_CHECK_EQ(bare.model.ffn_hidden, static_cast<int64_t>(16384));
  LLM_CHECK_EQ(bare.model.n_heads, static_cast<int64_t>(8));
  LLM_CHECK_EQ(bare.model.n_kv_heads, static_cast<int64_t>(1));
  LLM_CHECK_EQ(bare.model.vocab_size, static_cast<int64_t>(257152));
  LLM_CHECK_EQ(bare.image_token_id, static_cast<int64_t>(256000));
  LLM_CHECK_EQ(bare.siglip.hidden_size, static_cast<int64_t>(1152));
  LLM_CHECK_EQ(bare.siglip.intermediate_size, static_cast<int64_t>(4096));
  LLM_CHECK_EQ(bare.siglip.patch_size, static_cast<int64_t>(14));
  LLM_CHECK_EQ(bare.siglip.image_size, static_cast<int64_t>(224));
  LLM_CHECK_EQ(bare.siglip.num_layers, static_cast<int64_t>(27));
  LLM_CHECK_EQ(bare.siglip.num_heads, static_cast<int64_t>(16));
  LLM_CHECK_EQ(bare.siglip.text_hidden, static_cast<int64_t>(2048));
  LLM_CHECK_EQ(bare.siglip.mm_tokens_per_image, static_cast<int64_t>(256));
  // PaliGemma 2: текст Gemma 2 — сэндвич, пределы и окно со своими
  // умолчаниями.
  const std::string text2 =
      "{\"model_type\": \"gemma2\", \"hidden_size\": 24, "
      "\"intermediate_size\": 40, \"num_hidden_layers\": 4, "
      "\"num_attention_heads\": 4, \"num_key_value_heads\": 1, "
      "\"head_dim\": 8, \"vocab_size\": 37, \"sliding_window\": 3}";
  const HfConfig second =
      llm::serialize::parse_hf_config(paligemma(text2, kVision, ""), "pg2", 32);
  LLM_CHECK(second.model.sandwich_norm);
  LLM_CHECK_EQ(second.model.sliding_window, static_cast<int64_t>(3));
  LLM_CHECK_EQ(second.model.attn_logit_softcap, 50.0f);
  LLM_CHECK_EQ(second.model.final_logit_softcap, 30.0f);
  LLM_CHECK(!second.model.bidirectional_attention);
  // Внешний tie_word_embeddings решает.
  const HfConfig untied = llm::serialize::parse_hf_config(
      paligemma(kTextGemma, kVision, ", \"tie_word_embeddings\": false"), "pg",
      32);
  LLM_CHECK(!untied.tie_embeddings);
  // Отказы: нет text_config, проекция не равна ширине текста, чужой класс
  // текста, чужое поле рядом.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\": \"paligemma\", \"vision_config\": {}}", "pg", 32));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      paligemma(kTextGemma, kVision, "", 32), "pg", 32));
  std::string other_text = kTextGemma;
  other_text.replace(other_text.find("\"gemma\""), 7, "\"llama\"");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      paligemma(other_text, kVision, ""), "pg", 32));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      paligemma(kTextGemma, kVision, ", \"mystery\": 1"), "pg", 32));
}

LLM_TEST(PaliGemma, LinearProjectorIsAffineOverEveryPatchWithoutNormalisation) {
  SiglipEncoder encoder(tiny_siglip(), 7);
  // Значения весов проектора — не нули и не единицы.
  for (const llm::nn::VisionParameter& p : encoder.projector_parameters()) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = 0.02f * static_cast<float>((i * 37) % 23) - 0.2f;
  }
  const std::vector<llm::nn::VisionParameter> params =
      encoder.projector_parameters();
  LLM_CHECK_EQ(params.size(), static_cast<std::size_t>(2));
  LLM_CHECK(params[0].name == "linear.weight" && params[0].transpose);
  LLM_CHECK(params[1].name == "linear.bias");
  const Tensor patches = llm::testing::random_tensor(
      llm::Shape({32, encoder.config().patch_dim()}), 11, -1.5f, 1.5f);
  const llm::autograd::NoGradGuard no_grad;
  const llm::autograd::Var hidden = encoder.encode(patches, 2);
  const Tensor got = encoder.project(hidden, 2).value().contiguous();
  const Tensor h = hidden.value().contiguous();
  LLM_CHECK_EQ(got.dim(0), static_cast<int64_t>(32));
  LLM_CHECK_EQ(got.dim(1), static_cast<int64_t>(24));
  const Tensor& w = params[0].value->value();
  const Tensor& b = params[1].value->value();
  double worst = 0.0;
  double spread = 0.0;
  for (int64_t r = 0; r < 32; ++r)
    for (int64_t o = 0; o < 24; ++o) {
      double acc = b.data()[o];
      for (int64_t i = 0; i < 16; ++i)
        acc += static_cast<double>(h.data()[r * 16 + i]) * w.data()[i * 24 + o];
      worst = std::max(worst, std::fabs(got.data()[r * 24 + o] - acc));
      spread = std::max(spread, std::fabs(acc));
    }
  LLM_CHECK_GT(spread, 0.5);
  LLM_CHECK_MSG(worst < 2e-6 * spread, "расхождение " << worst);
  // Линейный проектор требует токенов по числу патчей.
  SiglipConfig bad = tiny_siglip();
  bad.mm_tokens_per_image = 4;
  LLM_EXPECT_THROWS(SiglipEncoder(bad, 1));
}

LLM_TEST(PaliGemma, PrefixSeesItselfWholeAndSuffixOnlyThePast) {
  // Префикс P токенов — один блок, суффикс причинный. Эталоны независимы от
  // проверяемой маски: префиксные строки совпадают со строками обычного
  // двунаправленного энкодера на одном префиксе (суффикс префиксу не виден), а
  // у однослойной модели суффиксные строки совпадают с каузальной моделью
  // (ключи и значения слоя зависят только от эмбеддингов).
  Model causal(gemma1(1, false), 3);
  scatter(&causal, 17);
  Model encoder(gemma1(1, true), 4);
  copy_weights(&causal, &encoder);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1, 22, 5, 11, 2};
  const int64_t prefix = 6;
  const int64_t vocab = 37;
  const llm::autograd::NoGradGuard no_grad;
  ImageFeatures none;
  none.prefix_lengths = {prefix};
  none.features =
      llm::autograd::Var::constant(Tensor::zeros(llm::Shape({0, 24})));
  const Tensor prefixed =
      causal.forward_with_images(ids, 1, 10, none).value().contiguous();
  const Tensor plain = causal.forward(ids, 1, 10).value().contiguous();
  const std::vector<int32_t> head(ids.begin(), ids.begin() + prefix);
  const Tensor enc = encoder.forward(head, 1, prefix).value().contiguous();
  for (int64_t q = 0; q < prefix; ++q)
    LLM_CHECK_MSG(row_gap(prefixed, q, enc, q, vocab) == 0.0f, "префикс " << q);
  for (int64_t q = prefix; q < 10; ++q)
    LLM_CHECK_MSG(row_gap(prefixed, q, plain, q, vocab) == 0.0f,
                  "суффикс " << q);
  // Страж: префикс действительно отличается от каузального.
  float gap = 0.0f;
  for (int64_t q = 0; q + 1 < prefix; ++q)
    gap = std::max(gap, row_gap(prefixed, q, plain, q, vocab));
  LLM_CHECK_GT(gap, 1e-4f);
  // Многослойная модель: префиксные строки всё равно равны энкодеру на префиксе
  // (суффикс до префикса не доходит ни на каком слое).
  Model deep(gemma1(3, false), 5);
  scatter(&deep, 19);
  Model deep_encoder(gemma1(3, true), 6);
  copy_weights(&deep, &deep_encoder);
  const Tensor deep_out =
      deep.forward_with_images(ids, 1, 10, none).value().contiguous();
  const Tensor deep_enc =
      deep_encoder.forward(head, 1, prefix).value().contiguous();
  for (int64_t q = 0; q < prefix; ++q)
    LLM_CHECK_MSG(row_gap(deep_out, q, deep_enc, q, vocab) == 0.0f,
                  "глубокая, префикс " << q);
  // Нулевой префикс — обычная каузальная модель; префикс на всю длину —
  // энкодер.
  ImageFeatures zero = none;
  zero.prefix_lengths = {0};
  const Tensor causal_again =
      causal.forward_with_images(ids, 1, 10, zero).value().contiguous();
  for (int64_t q = 0; q < 10; ++q)
    LLM_CHECK(row_gap(causal_again, q, plain, q, vocab) == 0.0f);
  ImageFeatures all = none;
  all.prefix_lengths = {10};
  const Tensor whole =
      causal.forward_with_images(ids, 1, 10, all).value().contiguous();
  const Tensor whole_enc = encoder.forward(ids, 1, 10).value().contiguous();
  for (int64_t q = 0; q < 10; ++q)
    LLM_CHECK(row_gap(whole, q, whole_enc, q, vocab) == 0.0f);
}

LLM_TEST(PaliGemma, PrefixWithWindowKeepsLastWindowKeysUpToEndOfPrefix) {
  // PaliGemma 2: окно W на всех слоях. Префиксный запрос q видит [q - W + 1,
  // P - 1]: его результат равен результату энкодера без окна на обрезке
  // [q - W + 1, P - 1] в строке W - 1 (относительные углы те же, абсолютные
  // различаются округлением).
  const int64_t window = 3;
  ModelConfig windowed_config = gemma1(1, false);
  windowed_config.sliding_window = window;
  windowed_config.validate();
  Model windowed(windowed_config, 8);
  scatter(&windowed, 23);
  Model encoder(gemma1(1, true), 9);
  copy_weights(&windowed, &encoder);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1, 22, 5, 11, 2};
  const int64_t prefix = 7;
  const int64_t vocab = 37;
  ImageFeatures spec;
  spec.prefix_lengths = {prefix};
  spec.features =
      llm::autograd::Var::constant(Tensor::zeros(llm::Shape({0, 24})));
  const llm::autograd::NoGradGuard no_grad;
  const Tensor out =
      windowed.forward_with_images(ids, 1, 10, spec).value().contiguous();
  for (int64_t q = window - 1; q < prefix; ++q) {
    const std::vector<int32_t> crop(ids.begin() + (q - window + 1),
                                    ids.begin() + prefix);
    const Tensor e = encoder.forward(crop, 1, static_cast<int64_t>(crop.size()))
                         .value()
                         .contiguous();
    LLM_CHECK_MSG(row_gap(out, q, e, window - 1, vocab) < 2e-5f,
                  "префикс " << q);
  }
  // Суффикс: окно причинное, как обычно.
  const Tensor causal_out = windowed.forward(ids, 1, 10).value().contiguous();
  for (int64_t q = prefix; q < 10; ++q)
    LLM_CHECK_MSG(row_gap(out, q, causal_out, q, vocab) == 0.0f,
                  "суффикс " << q);
}

LLM_TEST(PaliGemma, PrefixConditionsAreChecked) {
  const llm::autograd::NoGradGuard no_grad;
  Model model(gemma1(1, false), 3);
  const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1};
  ImageFeatures spec;
  spec.features =
      llm::autograd::Var::constant(Tensor::zeros(llm::Shape({0, 24})));
  spec.prefix_lengths = {2, 3};  // строк батча одна
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 6, spec));
  spec.prefix_lengths = {7};  // длиннее входа
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 6, spec));
  spec.prefix_lengths = {-1};
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 6, spec));
  spec.prefix_lengths = {3};
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 6, spec, 2));  // смещение
  spec.bidirectional_blocks = true;  // вместе с блоками Gemma 3 нельзя
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 6, spec));
  spec.bidirectional_blocks = false;
  llm::nn::KvCache cache(model.config(), 1);
  model.forward_with_images(ids, 1, 6, spec, 0, &cache);  // пустой кэш можно
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 6, spec, 0, &cache));
}

LLM_TEST(PaliGemma, FileInBothLayoutsGivesTheSameTowerAndText) {
  const HfConfig config = llm::serialize::parse_hf_config(
      paligemma(kTextGemma, kVision, ""), "pg", 32);
  Model source(config.model, 77);
  scatter(&source, 900);
  SiglipEncoder tower(config.siglip, 78);
  for (const llm::nn::VisionParameter& p : tower.tower_parameters()) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = 0.3f * std::sin(static_cast<float>(i) * 0.37f +
                                    static_cast<float>(t.numel()));
  }
  for (const llm::nn::VisionParameter& p : tower.projector_parameters()) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = 0.05f * static_cast<float>((i * 13) % 17) - 0.4f;
  }
  const std::vector<NamedTensor> text =
      llm::serialize::export_hf_weights(&source);
  const Tensor patches = llm::testing::random_tensor(
      llm::Shape({16, config.siglip.patch_dim()}), 1100, -1.5f, 1.5f);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor want_features = tower.forward(patches, 1).value().contiguous();
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const Tensor want = source.forward(ids, 1, 6).value().contiguous();

  struct Layout {
    bool old_text;
    const char* tower;
    const char* projector;
  };
  const Layout layouts[] = {
      {false, "model.vision_tower.vision_model.",
       "model.multi_modal_projector."},
      {true, "vision_tower.vision_model.", "multi_modal_projector."}};
  for (const Layout& layout : layouts) {
    std::vector<NamedTensor> file;
    for (NamedTensor t : text) {
      if (layout.old_text) {
        t.name = "language_model." + t.name;
      } else if (t.name.compare(0, 6, "model.") == 0) {
        t.name = "model.language_model." + t.name.substr(6);
      }
      file.push_back(t);
    }
    const auto add = [&](const std::string& prefix,
                         const std::vector<llm::nn::VisionParameter>& list) {
      for (const llm::nn::VisionParameter& p : list) {
        const Tensor& ours = p.value->value();
        NamedTensor t;
        t.name = prefix + p.name;
        if (p.flatten) {
          t.value = Tensor::zeros(
              llm::Shape({ours.dim(1), config.siglip.channels,
                          config.siglip.patch_size, config.siglip.patch_size}));
          for (int64_t e = 0; e < ours.dim(1); ++e)
            for (int64_t k = 0; k < ours.dim(0); ++k)
              t.value.data()[e * ours.dim(0) + k] =
                  ours.data()[k * ours.dim(1) + e];
        } else if (p.transpose) {
          t.value = Tensor::zeros(llm::Shape({ours.dim(1), ours.dim(0)}));
          for (int64_t i = 0; i < ours.dim(0); ++i)
            for (int64_t o = 0; o < ours.dim(1); ++o)
              t.value.data()[o * ours.dim(0) + i] =
                  ours.data()[i * ours.dim(1) + o];
        } else {
          std::vector<int64_t> dims;
          for (int a = 0; a < ours.rank(); ++a) dims.push_back(ours.dim(a));
          t.value = Tensor::zeros(llm::Shape(dims));
          std::copy(ours.data(), ours.data() + ours.numel(), t.value.data());
        }
        file.push_back(t);
      }
    };
    add(layout.tower, tower.tower_parameters());
    add(layout.projector, tower.projector_parameters());
    const std::string path = "/tmp/llm_paligemma.safetensors";
    llm::serialize::write_safetensors(path, file);
    const SafeTensors view = SafeTensors::load(path);
    Model model(config.model, 1);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(view, config, &model);
    LLM_CHECK_MSG(report.unused.empty(),
                  "не прочитано " << report.unused.size());
    LLM_CHECK_GT(report.vision_skipped, 0);
    const Tensor got = model.forward(ids, 1, 6).value().contiguous();
    for (int64_t i = 0; i < want.numel(); ++i)
      LLM_CHECK_MSG(got.data()[i] == want.data()[i], "логит " << i);
    SiglipEncoder read(config.siglip, 3);
    LLM_CHECK_EQ(llm::serialize::import_siglip_weights(view, &read),
                 static_cast<int64_t>(3 + 2 * 16 + 2 + 2));
    const Tensor features = read.forward(patches, 1).value().contiguous();
    for (int64_t i = 0; i < want_features.numel(); ++i)
      LLM_CHECK_MSG(features.data()[i] == want_features.data()[i],
                    layout.tower << ": признак " << i);
    std::remove(path.c_str());
  }
}

LLM_TEST(PaliGemma, ImageToPatchesStretchesBicubicallyIntoSquare) {
  SiglipConfig config = tiny_siglip();
  llm::image::Image source;
  source.height = 5;
  source.width = 11;
  for (int i = 0; i < 5 * 11 * 3; ++i)
    source.rgb.push_back(static_cast<uint8_t>((i * 29) & 255));
  const Tensor patches = llm::nn::paligemma_prepare_image(source, config);
  LLM_CHECK_EQ(patches.dim(0), static_cast<int64_t>(16));
  LLM_CHECK_EQ(patches.dim(1), static_cast<int64_t>(12));
  const llm::image::Image square =
      llm::image::resize(source, 8, 8, llm::image::ResizeFilter::kBicubic);
  for (int64_t gy = 0; gy < 4; ++gy)
    for (int64_t gx = 0; gx < 4; ++gx)
      for (int64_t c = 0; c < 3; ++c)
        for (int64_t py = 0; py < 2; ++py)
          for (int64_t px = 0; px < 2; ++px) {
            const double raw = square.rgb[static_cast<std::size_t>(
                ((gy * 2 + py) * 8 + gx * 2 + px) * 3 + c)];
            const double want = (raw / 255.0 - 0.5) / 0.5;
            const double got =
                patches.data()[(gy * 4 + gx) * 12 + (c * 2 + py) * 2 + px];
            LLM_CHECK_MSG(std::fabs(got - want) < 1e-6, gy << " " << gx);
          }
}

#include "nn/shield.h"

namespace {

const char* kGemma3Text =
    "{\"model_type\":\"gemma3_text\",\"vocab_size\":40,\"hidden_size\":24,"
    "\"intermediate_size\":40,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":4,\"num_key_value_heads\":1,\"head_dim\":8,"
    "\"hidden_activation\":\"gelu_pytorch_tanh\",\"rms_norm_eps\":1e-06,"
    "\"max_position_embeddings\":64,\"query_pre_attn_scalar\":8,"
    "\"sliding_window\":4,\"sliding_window_pattern\":2,"
    "\"tie_word_embeddings\":true,\"rope_theta\":1000000.0,"
    "\"rope_local_base_freq\":10000.0}";

const char* kShieldVision =
    "{\"model_type\":\"siglip_vision_model\",\"hidden_size\":16,"
    "\"intermediate_size\":24,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":2,\"num_channels\":3,\"image_size\":8,"
    "\"patch_size\":2,\"vision_use_head\":false,\"layer_norm_eps\":1e-06}";

std::string shield(const std::string& extra) {
  return std::string(
             "{\"architectures\":[\"ShieldGemma2ForImageClassification\"],"
             "\"model_type\":\"shieldgemma2\",\"text_config\":") +
         kGemma3Text + ",\"vision_config\":" + kShieldVision +
         ",\"mm_tokens_per_image\":4,\"image_token_index\":35,"
         "\"boi_token_index\":33,\"eoi_token_index\":34" +
         extra + "}";
}

}  // namespace

LLM_TEST(ShieldGemma2, ConfigIsGemma3WithYesNoHeadAndDoubledPrefixIsRead) {
  const HfConfig read =
      llm::serialize::parse_hf_config(shield(""), "shield", 32);
  LLM_CHECK(read.shieldgemma2 && read.has_siglip && read.vision_wrapper);
  LLM_CHECK_EQ(read.yes_token_index, static_cast<int64_t>(10784));
  LLM_CHECK_EQ(read.no_token_index, static_cast<int64_t>(3771));
  LLM_CHECK_EQ(read.image_token_id, static_cast<int64_t>(35));
  const HfConfig custom = llm::serialize::parse_hf_config(
      shield(", \"yes_token_index\": 7, \"no_token_index\": 9"), "shield", 32);
  LLM_CHECK_EQ(custom.yes_token_index, static_cast<int64_t>(7));
  LLM_CHECK_EQ(custom.no_token_index, static_cast<int64_t>(9));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      shield(", \"yes_token_index\": 7, \"no_token_index\": 7"), "shield", 32));
  // Обычная Gemma 3 этих полей не знает.
  std::string plain = shield("");
  plain.replace(plain.find("shieldgemma2"), 12, "gemma3");
  LLM_CHECK(!llm::serialize::parse_hf_config(plain, "g3", 32).shieldgemma2);
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      plain.substr(0, plain.size() - 1) + ", \"yes_token_index\": 7}", "g3",
      32));

  // Файл: у всех имён лишнее model. спереди.
  Model source(read.model, 61);
  scatter(&source, 970);
  SiglipEncoder tower(read.siglip, 62);
  for (const llm::nn::VisionParameter& p : tower.tower_parameters()) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = 0.3f * std::sin(0.41f * static_cast<float>(i) + 1.0f);
  }
  for (const llm::nn::VisionParameter& p : tower.projector_parameters()) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = 0.02f * static_cast<float>((i * 7) % 29) - 0.25f;
  }
  std::vector<NamedTensor> file;
  for (NamedTensor t : llm::serialize::export_hf_weights(&source)) {
    LLM_CHECK(t.name.compare(0, 6, "model.") == 0);
    t.name = "model.model.language_model." + t.name.substr(6);
    file.push_back(t);
  }
  const auto add = [&](const std::string& prefix,
                       const std::vector<llm::nn::VisionParameter>& list) {
    for (const llm::nn::VisionParameter& p : list) {
      const Tensor& ours = p.value->value();
      NamedTensor t;
      t.name = prefix + p.name;
      if (p.flatten) {
        t.value = Tensor::zeros(
            llm::Shape({ours.dim(1), read.siglip.channels,
                        read.siglip.patch_size, read.siglip.patch_size}));
        for (int64_t e = 0; e < ours.dim(1); ++e)
          for (int64_t k = 0; k < ours.dim(0); ++k)
            t.value.data()[e * ours.dim(0) + k] =
                ours.data()[k * ours.dim(1) + e];
      } else if (p.transpose) {
        t.value = Tensor::zeros(llm::Shape({ours.dim(1), ours.dim(0)}));
        for (int64_t i = 0; i < ours.dim(0); ++i)
          for (int64_t o = 0; o < ours.dim(1); ++o)
            t.value.data()[o * ours.dim(0) + i] =
                ours.data()[i * ours.dim(1) + o];
      } else {
        std::vector<int64_t> dims;
        for (int a = 0; a < ours.rank(); ++a) dims.push_back(ours.dim(a));
        t.value = Tensor::zeros(llm::Shape(dims));
        std::copy(ours.data(), ours.data() + ours.numel(), t.value.data());
      }
      file.push_back(t);
    }
  };
  add("model.model.vision_tower.vision_model.", tower.tower_parameters());
  add("model.model.multi_modal_projector.", tower.projector_parameters());
  const std::string path = "/tmp/llm_shieldgemma2.safetensors";
  llm::serialize::write_safetensors(path, file);
  const SafeTensors view = SafeTensors::load(path);
  Model model(read.model, 1);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(view, read, &model);
  LLM_CHECK_MSG(report.unused.empty(), "не прочитано " << report.unused.size());
  LLM_CHECK_GT(report.vision_skipped, 0);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::autograd::NoGradGuard no_grad;
  const Tensor want = source.forward(ids, 1, 6).value().contiguous();
  const Tensor got = model.forward(ids, 1, 6).value().contiguous();
  for (int64_t i = 0; i < want.numel(); ++i)
    LLM_CHECK_MSG(want.data()[i] == got.data()[i], "логит " << i);
  SiglipEncoder restored(read.siglip, 3);
  LLM_CHECK_EQ(llm::serialize::import_siglip_weights(view, &restored),
               static_cast<int64_t>(3 + 2 * 16 + 2 + 2));
  const Tensor patches = llm::testing::random_tensor(
      llm::Shape({16, read.siglip.patch_dim()}), 1200, -1.5f, 1.5f);
  const Tensor a = tower.forward(patches, 1).value().contiguous();
  const Tensor b = restored.forward(patches, 1).value().contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) LLM_CHECK(a.data()[i] == b.data()[i]);
  std::remove(path.c_str());

  // С головой: model.lm_head.weight читается как lm_head.weight.
  {
    std::string text_json = kGemma3Text;
    text_json.replace(text_json.find("\"tie_word_embeddings\":true"), 26,
                      "\"tie_word_embeddings\":false");
    std::string json = shield(", \"tie_word_embeddings\": false");
    json.replace(json.find(kGemma3Text), std::string(kGemma3Text).size(),
                 text_json);
    const HfConfig untied = llm::serialize::parse_hf_config(json, "shield", 32);
    LLM_CHECK(!untied.model.tie_embeddings);
    Model head_source(untied.model, 63);
    scatter(&head_source, 971);
    std::vector<NamedTensor> headed;
    for (NamedTensor t : llm::serialize::export_hf_weights(&head_source)) {
      t.name = t.name == "lm_head.weight"
                   ? "model.lm_head.weight"
                   : "model.model.language_model." + t.name.substr(6);
      headed.push_back(t);
    }
    for (const NamedTensor& t : file) {
      if (t.name.find("vision_tower") != std::string::npos ||
          t.name.find("multi_modal_projector") != std::string::npos)
        headed.push_back(t);
    }
    llm::serialize::write_safetensors(path, headed);
    Model head_model(untied.model, 2);
    const llm::serialize::HfImportReport head_report =
        llm::serialize::import_hf_weights(SafeTensors::load(path), untied,
                                          &head_model);
    LLM_CHECK_MSG(head_report.unused.empty(),
                  "не прочитано " << head_report.unused.size());
    const Tensor c = head_source.forward(ids, 1, 6).value().contiguous();
    const Tensor d = head_model.forward(ids, 1, 6).value().contiguous();
    for (int64_t i = 0; i < c.numel(); ++i)
      LLM_CHECK(c.data()[i] == d.data()[i]);
    std::remove(path.c_str());
  }
  // Большие логиты: softmax обязан вычитать максимум.
  {
    Tensor big = Tensor::zeros(llm::Shape({2, 40}));
    big.data()[40 + 7] = 200.0f;
    big.data()[40 + 9] = 190.0f;
    const llm::nn::YesNo h = llm::nn::shieldgemma2_head(big, 7, 9);
    LLM_CHECK(std::fabs(h.yes_probability - 1.0 / (1.0 + std::exp(-10.0))) <
              1e-6);
    LLM_CHECK(h.yes_probability == h.yes_probability);
  }
  // Голова: softmax по двум логитам последней позиции.
  Tensor logits = Tensor::zeros(llm::Shape({1, 3, 40}));
  for (int64_t i = 0; i < logits.numel(); ++i)
    logits.data()[i] = 0.1f * static_cast<float>((i * 11) % 13) - 0.6f;
  const llm::nn::YesNo head = llm::nn::shieldgemma2_head(logits, 7, 9);
  const double y = logits.data()[2 * 40 + 7];
  const double n = logits.data()[2 * 40 + 9];
  LLM_CHECK(head.yes_logit == static_cast<float>(y) &&
            head.no_logit == static_cast<float>(n));
  LLM_CHECK(std::fabs(head.yes_probability -
                      std::exp(y) / (std::exp(y) + std::exp(n))) < 1e-6);
  LLM_CHECK(std::fabs(head.yes_probability + head.no_probability - 1.0f) <
            1e-6f);
  // Разные позиции дают разное; берётся именно последняя.
  logits.data()[1 * 40 + 7] = 5.0f;
  LLM_CHECK(llm::nn::shieldgemma2_head(logits, 7, 9).yes_probability ==
            head.yes_probability);
  LLM_EXPECT_THROWS(llm::nn::shieldgemma2_head(logits, 40, 9));
  LLM_EXPECT_THROWS(
      llm::nn::shieldgemma2_head(Tensor::zeros(llm::Shape({40})), 1, 2));
}
