// Видео Qwen-VL: размер кадра, число патчей, выбор кадров, нарезка.
//
// Числа в ожиданиях получены отдельным пересчётом формул из
// video_processing_qwen2_vl.py и video_processing_qwen3_vl.py (на Python,
// math), а не вызовом проверяемых функций.

#include <cstdint>
#include <vector>

#include "image/image.h"
#include "nn/qwen_video_input.h"
#include "testing.h"

namespace {

using llm::nn::QwenVideoFamily;
using llm::nn::QwenVideoSize;

QwenVideoSize qwen2_size() {
  QwenVideoSize s;  // умолчания Qwen2-VL
  return s;
}

QwenVideoSize qwen3_size() {
  QwenVideoSize s;
  s.patch_size = 16;
  s.min_pixels = 128 * 32 * 32;
  s.max_pixels = 32 * 32 * 768;
  s.max_video_tokens = 768;
  return s;
}

void size_of(QwenVideoFamily f, int64_t n, int64_t h, int64_t w,
             const QwenVideoSize& s, int64_t want_h, int64_t want_w) {
  int64_t oh = 0, ow = 0;
  llm::nn::qwen_video_target_size(f, n, h, w, s, &oh, &ow);
  LLM_CHECK_MSG(oh == want_h && ow == want_w,
                n << " кадров " << h << "x" << w << ": получили " << oh << "x"
                  << ow << ", ждали " << want_h << "x" << want_w);
}

}  // namespace

LLM_TEST(QwenVideoInput, Qwen2TargetSizeFollowsImageSmartResize) {
  const QwenVideoSize s = qwen2_size();
  size_of(QwenVideoFamily::kQwen2, 8, 480, 640, s, 476, 644);
  size_of(QwenVideoFamily::kQwen2, 8, 1080, 1920, s, 560, 1008);
  size_of(QwenVideoFamily::kQwen2, 8, 100, 100, s, 336, 336);
  // Предел на кадр: доля общего бюджета max_video_tokens.
  QwenVideoSize cap = s;
  cap.cap_pixels_per_frame = true;
  cap.max_video_tokens = 64;  // площадь на кадр 105369
  size_of(QwenVideoFamily::kQwen2, 8, 1080, 1920, cap, 224, 420);
  // Бюджет между нижним и верхним пределами: доля кадра решает.
  cap.max_video_tokens = 1500;
  size_of(QwenVideoFamily::kQwen2, 8, 1080, 1920, cap, 364, 672);
  // Нижняя граница int(1.05 * min_pixels), а не min_pixels.
  cap.max_video_tokens = 80;
  size_of(QwenVideoFamily::kQwen2, 8, 1000, 1500, cap, 252, 392);
  cap.max_video_tokens = 100000;  // предел выше per-frame cap — без изменений
  size_of(QwenVideoFamily::kQwen2, 8, 1080, 1920, cap, 560, 1008);
}

LLM_TEST(QwenVideoInput, Qwen3TargetSizeCountsFrames) {
  const QwenVideoSize s = qwen3_size();
  size_of(QwenVideoFamily::kQwen3, 8, 480, 640, s, 256, 352);
  size_of(QwenVideoFamily::kQwen3, 16, 1080, 1920, s, 160, 288);
  size_of(QwenVideoFamily::kQwen3, 4, 64, 64, s, 192, 192);
  // Кадр меньше фактора сначала растягивается по меньшей стороне.
  size_of(QwenVideoFamily::kQwen3, 5, 20, 50, s, 96, 256);
  // Только одна сторона меньше фактора: растягивание по большей из долей.
  size_of(QwenVideoFamily::kQwen3, 8, 20, 2000, s, 32, 3104);
  size_of(QwenVideoFamily::kQwen3, 8, 60, 20, s, 224, 96);
  // Нечётное число кадров считается с t_bar, а не с num_frames.
  size_of(QwenVideoFamily::kQwen3, 5, 1080, 1920, s, 256, 480);
  size_of(QwenVideoFamily::kQwen3, 3, 1080, 1920, s, 320, 576);
  QwenVideoSize cap = s;
  cap.cap_pixels_per_frame = true;
  cap.max_video_tokens = 64;
  size_of(QwenVideoFamily::kQwen3, 8, 1080, 1920, cap, 256, 480);
  // Предел зажат делением на число кадров и умножается обратно.
  cap.max_video_tokens = 768;
  size_of(QwenVideoFamily::kQwen3, 8, 1080, 1920, cap, 256, 480);
  size_of(QwenVideoFamily::kQwen3, 4, 1080, 1920, cap, 320, 576);
  size_of(QwenVideoFamily::kQwen3, 32, 1080, 1920, s, 96, 192);
  int64_t h = 0, w = 0;
  // Кадров меньше временного множителя; отношение сторон больше 200.
  LLM_EXPECT_THROWS(llm::nn::qwen_video_target_size(QwenVideoFamily::kQwen3, 1,
                                                    480, 640, s, &h, &w));
  LLM_EXPECT_THROWS(llm::nn::qwen_video_target_size(QwenVideoFamily::kQwen3, 8,
                                                    32, 6600, s, &h, &w));
  LLM_EXPECT_THROWS(llm::nn::qwen_video_target_size(
      QwenVideoFamily::kQwen2, 8, 28, 6000, qwen2_size(), &h, &w));
}

LLM_TEST(QwenVideoInput, PatchCountPadsFramesAndQwen2IgnoresTheCap) {
  // 8 кадров 480x640: Qwen2 кадр 476x644 -> 34 x 46 патчей, 4 временных.
  LLM_CHECK_EQ(llm::nn::qwen_video_patch_count(QwenVideoFamily::kQwen2, 8, 480,
                                               640, qwen2_size()),
               4 * 34 * 46);
  // 5 кадров — три временных патча (последний кадр повторяется).
  LLM_CHECK_EQ(llm::nn::qwen_video_patch_count(QwenVideoFamily::kQwen2, 5, 480,
                                               640, qwen2_size()),
               3 * 34 * 46);
  // Qwen3: 256x352 при патче 16 -> 16 x 22.
  LLM_CHECK_EQ(llm::nn::qwen_video_patch_count(QwenVideoFamily::kQwen3, 8, 480,
                                               640, qwen3_size()),
               4 * 16 * 22);
  // Предел на кадр: Qwen2 в подсчёте его не учитывает (560x1008 -> 40 x 72),
  // хотя кадр режется до 224x420; Qwen3 учитывает (256x480 -> 16 x 30).
  QwenVideoSize cap2 = qwen2_size();
  cap2.cap_pixels_per_frame = true;
  cap2.max_video_tokens = 64;
  LLM_CHECK_EQ(llm::nn::qwen_video_patch_count(QwenVideoFamily::kQwen2, 8, 1080,
                                               1920, cap2),
               4 * 40 * 72);
  QwenVideoSize cap3 = qwen3_size();
  cap3.cap_pixels_per_frame = true;
  cap3.max_video_tokens = 64;
  LLM_CHECK_EQ(llm::nn::qwen_video_patch_count(QwenVideoFamily::kQwen3, 8, 1080,
                                               1920, cap3),
               4 * 16 * 30);
}

LLM_TEST(QwenVideoInput, Qwen2SamplingRoundsToTemporalPatchAndUsesArange) {
  using V = std::vector<int64_t>;
  // num_frames: round(n / 2) * 2, шаг 30 / 8.
  LLM_CHECK((llm::nn::qwen2_video_sample_indices(30, 0, 8, 0, 2, 4, 768) ==
             V{0, 3, 7, 11, 15, 18, 22, 26}));
  // Округление половины к чётному: 5 -> round(2.5) = 2 -> 4 кадра; 7 -> 8.
  LLM_CHECK_EQ(
      llm::nn::qwen2_video_sample_indices(30, 0, 5, 0, 2, 4, 768).size(), 4u);
  LLM_CHECK_EQ(
      llm::nn::qwen2_video_sample_indices(30, 0, 7, 0, 2, 4, 768).size(), 8u);
  // По fps: 100 / 25 * 2 = 8 кадров.
  LLM_CHECK(
      (llm::nn::qwen2_video_sample_indices(100, 25.0, 0, 2.0, 2, 4, 768) ==
       V{0, 12, 25, 37, 50, 62, 75, 87}));
  // Дробное число кадров округляется вниз до кратного: 50 / 20 * 3 = 7.5 -> 6.
  LLM_CHECK((llm::nn::qwen2_video_sample_indices(50, 20.0, 0, 3.0, 2, 4, 768) ==
             V{0, 8, 16, 25, 33, 41}));
  // Дробный шаг 10 / 3: 3.33 и 6.66 отбрасываются вниз.
  LLM_CHECK((llm::nn::qwen2_video_sample_indices(10, 0, 3, 0, 1, 1, 768) ==
             V{0, 3, 6}));
  // Нижний предел кадров: 10 / 30 * 2 < 4 -> 4.
  LLM_CHECK_EQ(
      llm::nn::qwen2_video_sample_indices(10, 30.0, 0, 2.0, 2, 4, 768).size(),
      4u);
  // Ничего не задано — все кадры.
  LLM_CHECK((llm::nn::qwen2_video_sample_indices(4, 0, 0, 0, 2, 4, 768) ==
             V{0, 1, 2, 3}));
  // Отказы: оба параметра; fps без частоты; больше, чем есть.
  LLM_EXPECT_THROWS(
      llm::nn::qwen2_video_sample_indices(30, 25.0, 8, 2.0, 2, 4, 768));
  LLM_EXPECT_THROWS(
      llm::nn::qwen2_video_sample_indices(30, 0.0, 0, 2.0, 2, 4, 768));
  LLM_EXPECT_THROWS(
      llm::nn::qwen2_video_sample_indices(6, 0.0, 8, 0.0, 2, 4, 768));
}

LLM_TEST(QwenVideoInput, Qwen3SamplingIsRoundedLinspace) {
  using V = std::vector<int64_t>;
  // 100 кадров, 25 к/с, 2 к/с -> 8 кадров: 0, 14.14, 28.29, ..., 99.
  LLM_CHECK((llm::nn::qwen3_video_sample_indices(100, 25.0, 0, 2.0, 4, 768) ==
             V{0, 14, 28, 42, 57, 71, 85, 99}));
  // Нижний предел: 10 / 30 * 2 -> 0 -> 4 кадра: 0, 3, 6, 9.
  LLM_CHECK((llm::nn::qwen3_video_sample_indices(10, 30.0, 0, 2.0, 4, 768) ==
             V{0, 3, 6, 9}));
  // Явное число кадров не зажимается: 3 из 5.
  LLM_CHECK(
      (llm::nn::qwen3_video_sample_indices(5, 0, 3, 0, 4, 768) == V{0, 2, 4}));
  // Половина к чётному: linspace(0, 1, 3) = 0, 0.5, 1 -> 0, 0, 1.
  LLM_CHECK(
      (llm::nn::qwen3_video_sample_indices(2, 0, 3, 0, 4, 768) == V{0, 0, 1}));
  // Без fps и числа: кадров не меньше нижнего предела (2 -> 4).
  LLM_CHECK((llm::nn::qwen3_video_sample_indices(2, 0, 0, 0, 4, 768) ==
             V{0, 0, 1, 1}));
  LLM_CHECK((llm::nn::qwen3_video_sample_indices(6, 0, 0, 0, 4, 768) ==
             V{0, 1, 2, 3, 4, 5}));
  // Один кадр: индекс 0.
  LLM_CHECK((llm::nn::qwen3_video_sample_indices(9, 0, 1, 0, 4, 768) == V{0}));
  // Верхний предел.
  LLM_CHECK_EQ(
      llm::nn::qwen3_video_sample_indices(100, 1.0, 0, 50.0, 4, 10).size(),
      10u);
  LLM_EXPECT_THROWS(
      llm::nn::qwen3_video_sample_indices(30, 25.0, 8, 2.0, 4, 768));
  LLM_EXPECT_THROWS(
      llm::nn::qwen3_video_sample_indices(30, 0.0, 0, 2.0, 4, 768));
}

namespace {

llm::image::Image frame(int64_t f, int64_t h, int64_t w) {
  llm::image::Image im;
  im.height = h;
  im.width = w;
  im.rgb.resize(static_cast<size_t>(h * w * 3));
  for (int64_t y = 0; y < h; ++y)
    for (int64_t x = 0; x < w; ++x)
      for (int64_t c = 0; c < 3; ++c)
        im.rgb[static_cast<size_t>((y * w + x) * 3 + c)] =
            static_cast<uint8_t>(f * 60 + c * 20 + y * 3 + x);
  return im;
}

}  // namespace

LLM_TEST(QwenVideoInput, PrepareVideoOrdersBlocksChannelFrameRowColumn) {
  llm::nn::VisionConfig config;
  config.patch_size = 2;
  config.temporal_patch_size = 2;
  config.spatial_merge_size = 2;
  config.embed_dim = 16;
  config.num_heads = 2;
  config.depth = 1;
  config.hidden_size = 16;
  config.image_mean = {0.0f, 0.0f, 0.0f};
  config.image_std = {1.0f, 1.0f, 1.0f};
  QwenVideoSize s;
  s.patch_size = 2;
  s.merge_size = 2;
  s.temporal_patch_size = 2;
  s.min_pixels = 1;
  s.max_pixels = 100000;
  const int64_t h = 8, w = 12;
  std::vector<llm::image::Image> frames = {frame(0, h, w), frame(1, h, w),
                                           frame(2, h, w)};
  for (QwenVideoFamily fam :
       {QwenVideoFamily::kQwen2, QwenVideoFamily::kQwen3}) {
    llm::nn::VisionGrid grid;
    const llm::Tensor p =
        llm::nn::qwen_vl_prepare_video(frames, config, fam, s, &grid);
    // 3 кадра -> 2 временных патча; сетка 4 x 6 патчей.
    LLM_CHECK(grid.t == 2 && grid.h == 4 && grid.w == 6);
    LLM_CHECK_EQ(p.dim(0), static_cast<int64_t>(2 * 4 * 6));
    LLM_CHECK_EQ(p.dim(1), static_cast<int64_t>(3 * 2 * 2 * 2));
    int64_t row = 0;
    for (int64_t t = 0; t < 2; ++t)
      for (int64_t by = 0; by < 2; ++by)
        for (int64_t bx = 0; bx < 3; ++bx)
          for (int64_t iy = 0; iy < 2; ++iy)
            for (int64_t ix = 0; ix < 2; ++ix, ++row)
              for (int64_t c = 0; c < 3; ++c)
                for (int64_t k = 0; k < 2; ++k)
                  for (int64_t py = 0; py < 2; ++py)
                    for (int64_t px = 0; px < 2; ++px) {
                      const int64_t f = t * 2 + k > 2 ? 2 : t * 2 + k;
                      const int64_t y = (by * 2 + iy) * 2 + py;
                      const int64_t x = (bx * 2 + ix) * 2 + px;
                      const float want =
                          static_cast<float>(f * 60 + c * 20 + y * 3 + x) *
                          (1.0f / 255.0f);
                      const int64_t col = ((c * 2 + k) * 2 + py) * 2 + px;
                      LLM_CHECK_MSG(p.data()[row * p.dim(1) + col] == want,
                                    row << " " << col);
                    }
  }
  // Расхождение параметров башни и размера, пустое видео, кадры разных
  // размеров.
  llm::nn::VisionGrid g;
  QwenVideoSize bad = s;
  bad.temporal_patch_size = 1;
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_prepare_video(
      frames, config, QwenVideoFamily::kQwen2, bad, &g));
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_prepare_video(
      {}, config, QwenVideoFamily::kQwen2, s, &g));
  QwenVideoSize bad_patch = s;
  bad_patch.patch_size = 4;
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_prepare_video(
      frames, config, QwenVideoFamily::kQwen2, bad_patch, &g));
  std::vector<llm::image::Image> mixed_h = {frame(0, h, w), frame(0, 4, w)};
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_prepare_video(
      mixed_h, config, QwenVideoFamily::kQwen2, s, &g));
  std::vector<llm::image::Image> mixed = {frame(0, h, w), frame(0, h, 8)};
  LLM_EXPECT_THROWS(llm::nn::qwen_vl_prepare_video(
      mixed, config, QwenVideoFamily::kQwen2, s, &g));
}
