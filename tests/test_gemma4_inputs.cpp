// Сборка входа Gemma 4: места заглушек, признаки по видам, видео по кадрам.

#include <cmath>
#include <cstdint>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "gradcheck.h"
#include "nn/gemma4_inputs.h"
#include "nn/gemma4_vision.h"
#include "nn/model.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::Gemma4Media;
using llm::nn::Gemma4Tokens;
using llm::testing::random_tensor;

double at(const Tensor& t, int64_t i) { return t.data()[i]; }

Gemma4Tokens tokens() {
  Gemma4Tokens t;
  t.image = 11;
  t.video = 12;
  t.audio = 13;
  return t;
}

}  // namespace

LLM_TEST(Gemma4Inputs, PlacesFeaturesByKindAndDropsPaddingFrames) {
  const int64_t d = 6;
  // Места: изображение на 1 и 2, видео на 4, звук на 6 и 7 (пять кадров, два
  // из них заполнители).
  const std::vector<int32_t> ids = {3, 11, 11, 5, 12, 7, 13, 13, 2};
  const Tensor image = random_tensor(llm::Shape({2, d}), 1);
  const Tensor video = random_tensor(llm::Shape({1, d}), 2);
  const Tensor audio = random_tensor(llm::Shape({4, d}), 3);
  const std::vector<char> invalid = {0, 1, 0, 1};  // настоящие: кадры 0 и 2
  const Var image_var = Var::constant(image);
  const Var video_var = Var::constant(video);
  const Var audio_var = Var::constant(audio);
  Gemma4Media media;
  media.image_features = &image_var;
  media.video_features = &video_var;
  media.audio_features = &audio_var;
  media.audio_invalid = &invalid;
  const llm::nn::ImageFeatures out =
      llm::nn::gemma4_multimodal_features(ids, tokens(), media, d);
  const std::vector<int32_t> expected_positions = {1, 2, 4, 6, 7};
  LLM_CHECK(out.positions == expected_positions);
  LLM_CHECK_EQ(out.features.shape(), llm::Shape({5, d}));
  const Tensor got = out.features.value();
  for (int64_t c = 0; c < d; ++c) {
    LLM_CHECK_EQ(at(got, 0 * d + c), at(image, 0 * d + c));
    LLM_CHECK_EQ(at(got, 1 * d + c), at(image, 1 * d + c));
    LLM_CHECK_EQ(at(got, 2 * d + c), at(video, c));
    LLM_CHECK_EQ(at(got, 3 * d + c), at(audio, 0 * d + c));  // кадр 0
    LLM_CHECK_EQ(at(got, 4 * d + c), at(audio, 2 * d + c));  // кадр 2
  }
  LLM_CHECK(!out.bidirectional_blocks);

  // Без медиа: ничего не подставляется.
  const llm::nn::ImageFeatures none = llm::nn::gemma4_multimodal_features(
      {3, 5, 2}, tokens(), Gemma4Media(), d);
  LLM_CHECK(none.positions.empty());
  LLM_CHECK_EQ(none.features.shape(), llm::Shape({0, d}));

  // Отказы: нехватка, избыток, не та ширина, длина маски, совпавшие токены.
  Gemma4Media short_image = media;
  const Var one = Var::constant(random_tensor(llm::Shape({1, d}), 4));
  short_image.image_features = &one;
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_multimodal_features(ids, tokens(), short_image, d));
  Gemma4Media missing = media;
  missing.video_features = nullptr;
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_multimodal_features(ids, tokens(), missing, d));
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_multimodal_features({3, 5, 2}, tokens(), media, d));
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_multimodal_features(ids, tokens(), media, d + 1));
  const std::vector<char> wrong_mask = {0, 0};
  Gemma4Media bad_mask = media;
  bad_mask.audio_invalid = &wrong_mask;
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_multimodal_features(ids, tokens(), bad_mask, d));
  Gemma4Tokens same = tokens();
  same.video = same.image;
  // Совпавшие токены отвергаются сами по себе, даже если признаки сошлись.
  Gemma4Media only_image;
  only_image.image_features = &image_var;
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_multimodal_features({3, 11, 11, 2}, same, only_image, d));
  llm::nn::gemma4_multimodal_features({3, 11, 11, 2}, tokens(), only_image, d);
}

LLM_TEST(Gemma4Inputs, VideoFramesAreEncodedSeparatelyAndJoinedInOrder) {
  llm::nn::Gemma4VisionConfig c;
  c.hidden_size = 16;
  c.intermediate_size = 24;
  c.num_hidden_layers = 1;
  c.num_attention_heads = 2;
  c.num_key_value_heads = 2;
  c.head_dim = 8;
  c.patch_size = 2;
  c.pooling_kernel_size = 2;
  c.position_embedding_size = 12;
  c.text_hidden = 6;
  const llm::nn::Gemma4VisionEncoder encoder(c, 9);

  // Три кадра с разным числом заполнителей: 4x2 патча (две ячейки) и 2x2
  // (одна), у каждого свои заполнители до восьми и четырёх строк.
  const auto frame = [&](int gx, int gy, int total, std::uint64_t seed,
                         Tensor* patches, std::vector<int32_t>* positions) {
    *patches = random_tensor(llm::Shape({total, c.patch_dim()}), seed, 0, 1);
    positions->clear();
    for (int y = 0; y < gy; ++y)
      for (int x = 0; x < gx; ++x) {
        positions->push_back(x);
        positions->push_back(y);
      }
    while (static_cast<int>(positions->size()) < 2 * total) {
      positions->push_back(-1);
      positions->push_back(-1);
    }
  };
  std::vector<Tensor> patches(3);
  std::vector<std::vector<int32_t>> positions(3);
  frame(4, 2, 8, 21, &patches[0], &positions[0]);
  frame(2, 2, 4, 22, &patches[1], &positions[1]);
  frame(4, 2, 8, 23, &patches[2], &positions[2]);
  std::vector<int64_t> counts;
  const Var joined = encoder.encode_frames(patches, positions, &counts);
  LLM_CHECK_EQ(counts.size(), static_cast<std::size_t>(3));
  LLM_CHECK_EQ(counts[0], static_cast<int64_t>(2));
  LLM_CHECK_EQ(counts[1], static_cast<int64_t>(1));
  LLM_CHECK_EQ(counts[2], static_cast<int64_t>(2));
  LLM_CHECK_EQ(joined.shape(), llm::Shape({5, c.hidden_size}));
  int64_t row = 0;
  for (std::size_t f = 0; f < 3; ++f) {
    const Var single = encoder.encode(patches[f], positions[f]);
    for (int64_t i = 0; i < single.value().numel(); ++i)
      LLM_CHECK_MSG(
          at(joined.value(), row * c.hidden_size + i) == at(single.value(), i),
          "кадр " << f << " расходится при склейке");
    row += counts[f];
  }
  // Кадры различимы: перестановка кадров меняет результат.
  const Var swapped =
      encoder.encode_frames({patches[1], patches[0], patches[2]},
                            {positions[1], positions[0], positions[2]});
  double gap = 0.0;
  for (int64_t i = 0; i < joined.value().numel(); ++i)
    gap = std::max(gap,
                   std::fabs(at(joined.value(), i) - at(swapped.value(), i)));
  LLM_CHECK_MSG(gap > 1e-3, "порядок кадров не виден: " << gap);

  LLM_EXPECT_THROWS(encoder.encode_frames({}, {}));
  LLM_EXPECT_THROWS(encoder.encode_frames({patches[0]}, {}));
}

LLM_TEST(Gemma4Inputs, VideoAndImageTokensFeedTheModelTheSameWay) {
  llm::nn::ModelConfig config = llm::nn::ModelConfig::nano();
  llm::nn::Model model(config, 31);
  const int64_t d = config.d_model;
  const Tensor rows = random_tensor(llm::Shape({3, d}), 61, -1.0f, 1.0f);
  const Var features = Var::constant(rows);
  Gemma4Media media;
  const std::vector<int32_t> with_image = {3, 11, 11, 11, 4, 2};
  const std::vector<int32_t> with_video = {3, 12, 12, 12, 4, 2};
  media.image_features = &features;
  const llm::nn::ImageFeatures a =
      llm::nn::gemma4_multimodal_features(with_image, tokens(), media, d);
  media.image_features = nullptr;
  media.video_features = &features;
  const llm::nn::ImageFeatures b =
      llm::nn::gemma4_multimodal_features(with_video, tokens(), media, d);
  LLM_CHECK(a.positions == b.positions);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor la =
      model.forward_with_images(with_image, 1, 6, a).value().contiguous();
  const Tensor lb =
      model.forward_with_images(with_video, 1, 6, b).value().contiguous();
  for (int64_t i = 0; i < la.numel(); ++i)
    LLM_CHECK_MSG(at(la, i) == at(lb, i), "логит " << i);
}
