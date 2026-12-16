// Подготовка входа Gemma 4: размер картинки, патчи, текст заглушек, число
// токенов звука, мел-фильтры и мел-признаки.
//
// Числа размеров, числа токенов звука и значения мел-фильтров получены
// отдельным пересчётом формул из image_processing_gemma4.py,
// processing_gemma4.py и audio_utils.py на Python; мел-признаки сверяются с
// прямым ДПФ, написанным здесь же (БПФ проверяемого кода в нём не участвует).

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "image/image.h"
#include "nn/gemma4_input.h"
#include "testing.h"

namespace {

using llm::nn::Gemma4AudioFeatureConfig;
using llm::nn::Gemma4ImageInputConfig;

Gemma4ImageInputConfig image_config(int64_t patch, int64_t soft, int64_t k) {
  Gemma4ImageInputConfig c;
  c.patch_size = patch;
  c.max_soft_tokens = soft;
  c.pooling_kernel_size = k;
  return c;
}

void target(int64_t h, int64_t w, const Gemma4ImageInputConfig& c,
            int64_t want_h, int64_t want_w) {
  int64_t th = 0, tw = 0;
  llm::nn::gemma4_target_size(h, w, c, &th, &tw);
  LLM_CHECK_MSG(th == want_h && tw == want_w, h << "x" << w << ": получили "
                                                << th << "x" << tw << ", ждали "
                                                << want_h << "x" << want_w);
}

}  // namespace

LLM_TEST(Gemma4Input, TargetSizeKeepsAspectAndDividesBySide) {
  const Gemma4ImageInputConfig d = image_config(16, 280, 3);
  target(480, 640, d, 672, 912);
  target(1080, 1920, d, 576, 1056);
  target(100, 100, image_config(16, 70, 3), 384, 384);
  target(16, 16, image_config(2, 70, 1), 16, 16);
  target(30, 50, image_config(16, 1120, 3), 1200, 2064);
  // Одна сторона округлилась до нуля: она становится одной стороной блока, а
  // вторая — min(floor(отношение) * блок, max_side).
  target(3, 1000, image_config(16, 70, 3), 48, 3360);
  target(1000, 3, image_config(16, 70, 3), 3360, 48);
  target(20, 3000, d, 48, 9792);
  target(1, 100, image_config(16, 70, 3), 48, 3360);
  int64_t h = 0, w = 0;
  LLM_EXPECT_THROWS(llm::nn::gemma4_target_size(0, 10, d, &h, &w));
  LLM_EXPECT_THROWS(llm::nn::gemma4_target_size(10, 0, d, &h, &w));
  // validate() сам: размер патча, ядро пулера и допустимый бюджет.
  d.validate();
  LLM_EXPECT_THROWS(image_config(0, 70, 3).validate());
  LLM_EXPECT_THROWS(image_config(16, 70, 0).validate());
  LLM_EXPECT_THROWS(image_config(16, 71, 3).validate());
  image_config(16, 1120, 1).validate();
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_target_size(10, 10, image_config(16, 100, 3), &h, &w));
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_target_size(10, 10, image_config(0, 70, 3), &h, &w));
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_target_size(10, 10, image_config(16, 70, 0), &h, &w));
}

namespace {

llm::image::Image pattern(int64_t h, int64_t w, int64_t salt) {
  llm::image::Image im;
  im.height = h;
  im.width = w;
  im.rgb.resize(static_cast<size_t>(h * w * 3));
  for (int64_t y = 0; y < h; ++y)
    for (int64_t x = 0; x < w; ++x)
      for (int64_t c = 0; c < 3; ++c)
        im.rgb[static_cast<size_t>((y * w + x) * 3 + c)] =
            static_cast<uint8_t>((y * 13 + x * 7 + c * 61 + salt) % 256);
  return im;
}

}  // namespace

LLM_TEST(Gemma4Input, PatchesAreRowMajorWithPositionsAndZeroPadding) {
  // 16x16 при патче 2 и бюджете 70 остаётся 16x16 (без растяжения): 64
  // патча в 70 мест.
  const Gemma4ImageInputConfig c = image_config(2, 70, 1);
  const llm::image::Image im = pattern(16, 16, 5);
  const llm::nn::Gemma4Patches p = llm::nn::gemma4_prepare_image(im, c);
  LLM_CHECK_EQ(p.patches.dim(0), static_cast<int64_t>(70));
  LLM_CHECK_EQ(p.patches.dim(1), static_cast<int64_t>(12));
  LLM_CHECK_EQ(p.positions.size(), 140u);
  LLM_CHECK_EQ(p.soft_tokens, 64);
  for (int64_t r = 0; r < 8; ++r) {
    for (int64_t col = 0; col < 8; ++col) {
      const int64_t patch = r * 8 + col;
      // Позиция — (столбец, строка).
      LLM_CHECK_EQ(p.positions[static_cast<size_t>(2 * patch)], col);
      LLM_CHECK_EQ(p.positions[static_cast<size_t>(2 * patch + 1)], r);
      for (int64_t iy = 0; iy < 2; ++iy)
        for (int64_t ix = 0; ix < 2; ++ix)
          for (int64_t ch = 0; ch < 3; ++ch) {
            const int64_t y = r * 2 + iy, x = col * 2 + ix;
            const float want =
                static_cast<float>(
                    im.rgb[static_cast<size_t>((y * 16 + x) * 3 + ch)]) /
                255.0f;
            LLM_CHECK_MSG(
                p.patches.data()[patch * 12 + (iy * 2 + ix) * 3 + ch] == want,
                patch << " " << iy << " " << ix << " " << ch);
          }
    }
  }
  // Добивка: нули и позиция (-1, -1).
  for (int64_t patch = 64; patch < 70; ++patch) {
    LLM_CHECK_EQ(p.positions[static_cast<size_t>(2 * patch)], -1);
    LLM_CHECK_EQ(p.positions[static_cast<size_t>(2 * patch + 1)], -1);
    for (int64_t v = 0; v < 12; ++v)
      LLM_CHECK_EQ(p.patches.data()[patch * 12 + v], 0.0f);
  }
}

LLM_TEST(Gemma4Input, ImageIsResizedAndSoftTokensCountPooledCells) {
  // 30x50 при патче 2, бюджете 70, ядре 2: сторона блока 4.
  const Gemma4ImageInputConfig c = image_config(2, 70, 2);
  int64_t th = 0, tw = 0;
  llm::nn::gemma4_target_size(30, 50, c, &th, &tw);
  const llm::nn::Gemma4Patches p =
      llm::nn::gemma4_prepare_image(pattern(30, 50, 0), c);
  const int64_t real = (th / 2) * (tw / 2);
  LLM_CHECK_EQ(p.soft_tokens, real / 4);
  LLM_CHECK_EQ(p.patches.dim(0), static_cast<int64_t>(280));
  // Последний настоящий патч — позиция (последний столбец, последняя строка).
  LLM_CHECK_EQ(p.positions[static_cast<size_t>(2 * (real - 1))], tw / 2 - 1);
  LLM_CHECK_EQ(p.positions[static_cast<size_t>(2 * (real - 1) + 1)],
               th / 2 - 1);
  LLM_CHECK_EQ(p.positions[static_cast<size_t>(2 * real)], -1);
}

LLM_TEST(Gemma4Input, VideoFramesShareSizeAndKeepOrder) {
  const Gemma4ImageInputConfig c = image_config(2, 70, 1);
  const std::vector<llm::image::Image> frames = {pattern(16, 16, 1),
                                                 pattern(16, 16, 90)};
  const std::vector<llm::nn::Gemma4Patches> v =
      llm::nn::gemma4_prepare_video(frames, c);
  LLM_CHECK_EQ(v.size(), 2u);
  for (size_t f = 0; f < 2; ++f) {
    const float want = static_cast<float>(frames[f].rgb[0]) / 255.0f;
    LLM_CHECK_EQ(v[f].patches.data()[0], want);
    LLM_CHECK_EQ(v[f].soft_tokens, 64);
  }
  LLM_CHECK(v[0].patches.data()[0] != v[1].patches.data()[0]);
  LLM_EXPECT_THROWS(llm::nn::gemma4_prepare_video({}, c));
  LLM_EXPECT_THROWS(llm::nn::gemma4_prepare_video(
      {pattern(16, 16, 1), pattern(16, 18, 1)}, c));
}

LLM_TEST(Gemma4Input, ReplacementStringsFollowTheProcessor) {
  LLM_CHECK(llm::nn::gemma4_image_replacement("<b>", "<i>", 3, "<e>") ==
            "<b><i><i><i><e>");
  LLM_CHECK(llm::nn::gemma4_audio_replacement("<ba>", "<a>", 2, "<ea>") ==
            "<ba><a><a><ea>");
  LLM_CHECK(llm::nn::gemma4_image_replacement("<b>", "<i>", 0, "<e>") ==
            "<b><e>");
  // Видео: метка mm:ss, пробел, граница, токены, граница; кадры через пробел.
  // 75 с -> 01:15; 5.9 с -> 00:05 (дробная часть отбрасывается); 3725 с ->
  // 62:05 (минуты не переходят в часы).
  LLM_CHECK(llm::nn::gemma4_video_replacement("<b>", "<v>", 2, "<e>",
                                              {0.0, 75.0, 5.9, 3725.0}) ==
            "00:00 <b><v><v><e> 01:15 <b><v><v><e> 00:05 <b><v><v><e> "
            "62:05 <b><v><v><e>");
  LLM_CHECK(llm::nn::gemma4_video_replacement("<b>", "<v>", 1, "<e>", {}) ==
            "");
  LLM_EXPECT_THROWS(
      llm::nn::gemma4_video_replacement("<b>", "<v>", 1, "<e>", {-1.0}));
}

LLM_TEST(Gemma4Input, AudioSoftTokensSimulateTwoStrideTwoConvolutions) {
  const auto tokens = [](int64_t real, int64_t pad) {
    std::vector<char> m(static_cast<size_t>(real), 1);
    m.resize(static_cast<size_t>(real + pad), 0);
    return llm::nn::gemma4_audio_soft_tokens(m);
  };
  LLM_CHECK_EQ(tokens(8, 0), 2);
  LLM_CHECK_EQ(tokens(9, 0), 3);
  LLM_CHECK_EQ(tokens(5, 3), 2);
  LLM_CHECK_EQ(tokens(128, 0), 32);
  LLM_CHECK_EQ(tokens(100, 28), 25);
  LLM_CHECK_EQ(tokens(1, 0), 1);
  LLM_CHECK_EQ(tokens(2, 0), 1);
  LLM_CHECK_EQ(tokens(3, 0), 1);
  LLM_CHECK_EQ(tokens(0, 0), 0);
  // Ненастоящий кадр в начале выбирается шагом 2 и не считается.
  const std::vector<char> lead = {0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  LLM_CHECK_EQ(llm::nn::gemma4_audio_soft_tokens(lead), 2);
}

LLM_TEST(Gemma4Input, AudioConfigLengthsRoundLikeThePython) {
  Gemma4AudioFeatureConfig c;
  LLM_CHECK_EQ(c.frame_length(), 320);
  LLM_CHECK_EQ(c.hop_length(), 160);
  LLM_CHECK_EQ(c.fft_length(), 512);
  c.sampling_rate = 22050;  // 441 отсчёт окна, 220.5 -> 221 шага (round)
  LLM_CHECK_EQ(c.frame_length(), 441);
  LLM_CHECK_EQ(c.hop_length(), 221);
  LLM_CHECK_EQ(c.fft_length(), 512);
  c.sampling_rate = 8000;
  c.frame_length_ms = 25.0;
  LLM_CHECK_EQ(c.frame_length(), 200);
  LLM_CHECK_EQ(c.fft_length(), 256);
  // Окно ровно в степень двойки: БПФ той же длины, а не вдвое больше.
  c.sampling_rate = 16000;
  c.frame_length_ms = 16.0;
  LLM_CHECK_EQ(c.frame_length(), 256);
  LLM_CHECK_EQ(c.fft_length(), 256);
}

LLM_TEST(Gemma4Input, MelFiltersMatchTheReferenceBank) {
  Gemma4AudioFeatureConfig c;
  c.feature_size = 4;
  const std::vector<double> fb = llm::nn::gemma4_mel_filters(c);
  LLM_CHECK_EQ(fb.size(), static_cast<size_t>(257 * 4));
  struct Row {
    int k;
    double v[4];
  };
  // Значения из пересчёта mel_filter_bank (htk, norm=None) на Python.
  const Row rows[] = {
      {0, {0, 0, 0, 0}},
      {5, {0.340614242582639, 0, 0, 0}},
      {20, {0.781036254424991, 0.218963745575009, 0, 0}},
      {40, {0, 0.974604971476475, 0.0253950285235255, 0}},
      {100, {0, 0, 0.687630208629858, 0.312369791370142}},
      {256, {0, 0, 0, 5.28124088549718e-16}},
  };
  for (const Row& r : rows)
    for (int m = 0; m < 4; ++m)
      LLM_CHECK_MSG(
          std::fabs(fb[static_cast<size_t>(r.k * 4 + m)] - r.v[m]) < 1e-12,
          r.k << " " << m << ": " << fb[static_cast<size_t>(r.k * 4 + m)]
              << " против " << r.v[m]);
  // Полоса не с нуля: 300..6000 Гц (проверяет и нижнюю границу мела).
  Gemma4AudioFeatureConfig band = c;
  band.min_frequency = 300.0;
  band.max_frequency = 6000.0;
  const std::vector<double> fb2 = llm::nn::gemma4_mel_filters(band);
  const Row banded[] = {
      {10, {0.027003609495324, 0, 0, 0}},
      {20, {0.702093846878424, 0, 0, 0}},
      {40, {0.280693454935761, 0.719306545064239, 0, 0}},
      {80, {0, 0, 0.952198089941168, 0.0478019100588323}},
      {100, {0, 0, 0.520930381018365, 0.479069618981635}},
      {140, {0, 0, 0, 0.766487945431658}},
      {192, {0, 0, 0, 0}},
  };
  for (const Row& r : banded)
    for (int m = 0; m < 4; ++m)
      LLM_CHECK_MSG(
          std::fabs(fb2[static_cast<size_t>(r.k * 4 + m)] - r.v[m]) < 1e-12,
          "полоса " << r.k << " " << m);
  // Фильтры неотрицательны и не превышают единицы.
  for (double v : fb) LLM_CHECK(v >= 0.0 && v <= 1.0 + 1e-12);
  Gemma4AudioFeatureConfig bad = c;
  bad.min_frequency = 9000.0;
  LLM_EXPECT_THROWS(llm::nn::gemma4_mel_filters(bad));
}

namespace {

std::vector<float> wave(int64_t n) {
  std::vector<float> w(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    w[static_cast<size_t>(i)] =
        static_cast<float>(0.5 * std::sin(0.3 * static_cast<double>(i)) +
                           0.2 * std::cos(0.004 * static_cast<double>(i * i)));
  return w;
}

Gemma4AudioFeatureConfig small_audio() {
  Gemma4AudioFeatureConfig c;
  c.feature_size = 4;
  return c;
}

// Эталон одной строки: окно Хэнна, прямое ДПФ длины 512, фильтры, логарифм.
// padded — дополненный слева и справа звук (без масштаба), f — номер кадра.
std::vector<double> reference_row(const std::vector<double>& padded, int64_t f,
                                  const Gemma4AudioFeatureConfig& c) {
  const int64_t frame = c.frame_length(), hop = c.hop_length();
  const int64_t n_fft = c.fft_length(), n_freqs = n_fft / 2 + 1;
  const std::vector<double> fb = llm::nn::gemma4_mel_filters(c);
  std::vector<double> mag(static_cast<size_t>(n_freqs));
  for (int64_t k = 0; k < n_freqs; ++k) {
    double re = 0.0, im = 0.0;
    for (int64_t n = 0; n < frame; ++n) {
      const double win =
          0.5 - 0.5 * std::cos(2.0 * M_PI * static_cast<double>(n) / frame);
      const double v = padded[static_cast<size_t>(f * hop + n)] * win;
      const double ang = -2.0 * M_PI * static_cast<double>(k * n) / n_fft;
      re += v * std::cos(ang);
      im += v * std::sin(ang);
    }
    mag[static_cast<size_t>(k)] = std::sqrt(re * re + im * im);
  }
  std::vector<double> row(static_cast<size_t>(c.feature_size));
  for (int64_t m = 0; m < c.feature_size; ++m) {
    double s = 0.0;
    for (int64_t k = 0; k < n_freqs; ++k)
      s += mag[static_cast<size_t>(k)] *
           fb[static_cast<size_t>(k * c.feature_size + m)];
    row[static_cast<size_t>(m)] = std::log(s + c.mel_floor);
  }
  return row;
}

// Звук, дополненный слева frame / 2 нулями и справа нулями до total.
std::vector<double> padded_wave(const std::vector<float>& w, int64_t real,
                                int64_t total, int64_t left, double scale) {
  std::vector<double> x(static_cast<size_t>(total), 0.0);
  for (int64_t i = 0; i < real; ++i)
    x[static_cast<size_t>(left + i)] =
        static_cast<double>(w[static_cast<size_t>(i)]) * scale;
  return x;
}

void expect_row(const llm::nn::Gemma4Mel& got, int64_t f,
                const std::vector<double>& want) {
  for (size_t m = 0; m < want.size(); ++m) {
    const double g = got.mel.data()[f * static_cast<int64_t>(want.size()) +
                                    static_cast<int64_t>(m)];
    LLM_CHECK_MSG(
        std::fabs(g - want[m]) < 2e-4,
        "кадр " << f << " полоса " << m << ": " << g << " против " << want[m]);
  }
}

}  // namespace

LLM_TEST(Gemma4Input, MelFeaturesMatchDirectDftAndMaskPaddingFrames) {
  const Gemma4AudioFeatureConfig c = small_audio();
  const std::vector<float> w = wave(300);
  // 300 -> 384 (кратно 128), слева 160: всего 544, кадров (544 - 321) / 160 +
  // 1 = 2. Кадр 1: последний отсчёт окна 480 - 160 = 320 >= 300 — заполнитель.
  const llm::nn::Gemma4Mel m = llm::nn::gemma4_audio_features(w, c);
  LLM_CHECK_EQ(m.mel.dim(0), static_cast<int64_t>(2));
  LLM_CHECK_EQ(m.mel.dim(1), static_cast<int64_t>(4));
  LLM_CHECK_EQ(m.invalid.size(), 2u);
  LLM_CHECK(m.invalid[0] == 0 && m.invalid[1] == 1);
  const std::vector<double> x = padded_wave(w, 300, 544, 160, 1.0);
  expect_row(m, 0, reference_row(x, 0, c));
  for (int64_t k = 0; k < 4; ++k) LLM_CHECK_EQ(m.mel.data()[4 + k], 0.0f);
  // 600 отсчётов -> 640, всего 800: кадров (800 - 321) / 160 + 1 = 3 (а не
  // (800 - 320) / 160 + 1 = 4 — окно берёт frame + 1 отсчёт).
  LLM_CHECK_EQ(llm::nn::gemma4_audio_features(wave(600), c).mel.dim(0),
               static_cast<int64_t>(3));
  // Граница настоящего кадра: 321 отсчёт — кадр 1 уже настоящий, 320 — нет.
  const llm::nn::Gemma4Mel b321 = llm::nn::gemma4_audio_features(wave(321), c);
  LLM_CHECK(b321.invalid[0] == 0 && b321.invalid[1] == 0);
  expect_row(b321, 1,
             reference_row(padded_wave(wave(321), 321, 544, 160, 1.0), 1, c));
  const llm::nn::Gemma4Mel b320 = llm::nn::gemma4_audio_features(wave(320), c);
  LLM_CHECK(b320.invalid[0] == 0 && b320.invalid[1] == 1);
}

LLM_TEST(Gemma4Input, MelFeaturePaddingTruncationScaleAndNormalisation) {
  const Gemma4AudioFeatureConfig c = small_audio();
  // Длина, уже кратная 128, не дополняется ещё одним блоком: 256 -> 416 всего,
  // один кадр.
  LLM_CHECK_EQ(llm::nn::gemma4_audio_features(wave(256), c).mel.dim(0),
               static_cast<int64_t>(1));
  // 129 -> 256, тоже один кадр; 128 -> 128 — короче кадра: отказ.
  LLM_CHECK_EQ(llm::nn::gemma4_audio_features(wave(129), c).mel.dim(0),
               static_cast<int64_t>(1));
  LLM_EXPECT_THROWS(llm::nn::gemma4_audio_features(wave(128), c));
  // Усечение: max_length 200 из 300 — как звук из 200 отсчётов.
  Gemma4AudioFeatureConfig cut = c;
  cut.max_length = 200;
  const std::vector<float> w = wave(300);
  const llm::nn::Gemma4Mel t = llm::nn::gemma4_audio_features(w, cut);
  LLM_CHECK_EQ(t.mel.dim(0), static_cast<int64_t>(1));
  expect_row(t, 0, reference_row(padded_wave(w, 200, 416, 160, 1.0), 0, c));
  // Масштаб входа.
  Gemma4AudioFeatureConfig scaled = c;
  scaled.input_scale_factor = 2.0;
  expect_row(llm::nn::gemma4_audio_features(w, scaled), 0,
             reference_row(padded_wave(w, 300, 544, 160, 2.0), 0, scaled));
  // Среднее и разброс по полосам: (v - mean) / std после логарифма.
  Gemma4AudioFeatureConfig norm = c;
  norm.per_bin_mean = {0.5, -1.0, 2.0, 0.0};
  norm.per_bin_stddev = {2.0, 4.0, 0.5, 1.0};
  const llm::nn::Gemma4Mel base = llm::nn::gemma4_audio_features(w, c);
  const llm::nn::Gemma4Mel nm = llm::nn::gemma4_audio_features(w, norm);
  for (int m = 0; m < 4; ++m) {
    const double want = (static_cast<double>(base.mel.data()[m]) -
                         norm.per_bin_mean[static_cast<size_t>(m)]) /
                        norm.per_bin_stddev[static_cast<size_t>(m)];
    LLM_CHECK_MSG(std::fabs(nm.mel.data()[m] - want) < 1e-5, m);
  }
  // Тишина: каждый настоящий кадр — log(mel_floor).
  const llm::nn::Gemma4Mel silence =
      llm::nn::gemma4_audio_features(std::vector<float>(300, 0.0f), c);
  for (int m = 0; m < 4; ++m)
    LLM_EXPECT_NEAR(silence.mel.data()[m], std::log(1e-3), 1e-6);
  // Отказы.
  LLM_EXPECT_THROWS(llm::nn::gemma4_audio_features({}, c));
  Gemma4AudioFeatureConfig bad_mean = c;
  bad_mean.per_bin_mean = {0.0};
  LLM_EXPECT_THROWS(llm::nn::gemma4_audio_features(w, bad_mean));
  Gemma4AudioFeatureConfig bad_std = c;
  bad_std.per_bin_stddev = {1.0, 1.0};
  LLM_EXPECT_THROWS(llm::nn::gemma4_audio_features(w, bad_std));
}
