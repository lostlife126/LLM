// Подготовка входа Gemma 4 (порядок шагов и источники — в nn/gemma4_input.h).
#include "nn/gemma4_input.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>

#include "core/check.h"
#include "nn/audio_input.h"

namespace llm {
namespace nn {

void Gemma4ImageInputConfig::validate() const {
  LLM_CHECK_MSG(
      patch_size >= 1 && pooling_kernel_size >= 1,
      "размер патча " << patch_size << ", ядро пулера " << pooling_kernel_size);
  // _SUPPORTED_SOFT_TOKENS у них.
  LLM_CHECK_MSG(max_soft_tokens == 70 || max_soft_tokens == 140 ||
                    max_soft_tokens == 280 || max_soft_tokens == 560 ||
                    max_soft_tokens == 1120,
                "max_soft_tokens=" << max_soft_tokens
                                   << ": допустимы 70, 140, 280, 560, 1120");
}

void gemma4_target_size(int64_t height, int64_t width,
                        const Gemma4ImageInputConfig& config,
                        int64_t* target_height, int64_t* target_width) {
  config.validate();
  LLM_CHECK_MSG(height >= 1 && width >= 1,
                "картинка " << height << " x " << width);
  const int64_t max_patches = config.max_patches();
  const double total_px =
      static_cast<double>(height) * static_cast<double>(width);
  const double target_px =
      static_cast<double>(max_patches) *
      static_cast<double>(config.patch_size * config.patch_size);
  const double factor = std::sqrt(target_px / total_px);
  const double ideal_height = factor * static_cast<double>(height);
  const double ideal_width = factor * static_cast<double>(width);
  const int64_t side = config.pooling_kernel_size * config.patch_size;

  int64_t th = static_cast<int64_t>(std::floor(ideal_height / side)) * side;
  int64_t tw = static_cast<int64_t>(std::floor(ideal_width / side)) * side;
  LLM_CHECK_MSG(!(th == 0 && tw == 0),
                "растяжение до 0 x 0: сторона обязана делиться на " << side);
  const int64_t max_side = (max_patches / (config.pooling_kernel_size *
                                           config.pooling_kernel_size)) *
                           side;
  if (th == 0) {
    th = side;
    tw =
        std::min(static_cast<int64_t>(std::floor(static_cast<double>(width) /
                                                 static_cast<double>(height))) *
                     side,
                 max_side);
  } else if (tw == 0) {
    tw = side;
    th = std::min(static_cast<int64_t>(std::floor(static_cast<double>(height) /
                                                  static_cast<double>(width))) *
                      side,
                  max_side);
  }
  LLM_CHECK_MSG(static_cast<double>(th * tw) <= target_px,
                "растяжение " << height << "x" << width << " до " << th << "x"
                              << tw << " превышает " << max_patches
                              << " патчей");
  *target_height = th;
  *target_width = tw;
}

Gemma4Patches gemma4_prepare_image(const image::Image& picture,
                                   const Gemma4ImageInputConfig& config) {
  int64_t th = 0;
  int64_t tw = 0;
  gemma4_target_size(picture.height, picture.width, config, &th, &tw);
  const image::Image fitted =
      (th == picture.height && tw == picture.width)
          ? picture
          : image::resize(picture, th, tw, image::ResizeFilter::kBicubic);
  const Tensor chw = image::to_chw_tensor(fitted);  // (3, th, tw), 0..255
  const int64_t ps = config.patch_size;
  const int64_t ph = th / ps;
  const int64_t pw = tw / ps;
  const int64_t real = ph * pw;
  const int64_t max_patches = config.max_patches();
  LLM_CHECK_MSG(real <= max_patches,
                "патчей " << real << " больше " << max_patches);
  Gemma4Patches out;
  out.patches = Tensor::zeros(Shape({max_patches, 3 * ps * ps}));
  out.positions.assign(static_cast<std::size_t>(2 * max_patches), -1);
  // convert_image_to_patches: (канал, строки патчей, строка в патче, столбцы
  // патчей, столбец в патче) -> (строки патчей, столбцы патчей, строка в
  // патче, столбец в патче, канал).
  for (int64_t r = 0; r < ph; ++r) {
    for (int64_t c = 0; c < pw; ++c) {
      const int64_t patch = r * pw + c;
      out.positions[static_cast<std::size_t>(2 * patch)] =
          static_cast<int32_t>(c);
      out.positions[static_cast<std::size_t>(2 * patch + 1)] =
          static_cast<int32_t>(r);
      for (int64_t iy = 0; iy < ps; ++iy) {
        for (int64_t ix = 0; ix < ps; ++ix) {
          for (int64_t ch = 0; ch < 3; ++ch) {
            const float value =
                chw.data()[(ch * th + (r * ps + iy)) * tw + (c * ps + ix)] /
                255.0f;
            out.patches.data()[patch * 3 * ps * ps + (iy * ps + ix) * 3 + ch] =
                value;
          }
        }
      }
    }
  }
  out.soft_tokens =
      real / (config.pooling_kernel_size * config.pooling_kernel_size);
  return out;
}

std::vector<Gemma4Patches> gemma4_prepare_video(
    const std::vector<image::Image>& frames,
    const Gemma4ImageInputConfig& config) {
  LLM_CHECK_MSG(!frames.empty(), "в видео нет кадров");
  std::vector<Gemma4Patches> out;
  for (const image::Image& frame : frames) {
    LLM_CHECK_MSG(
        frame.height == frames[0].height && frame.width == frames[0].width,
        "кадры видео разного размера");
    out.push_back(gemma4_prepare_image(frame, config));
  }
  return out;
}

namespace {

std::string repeat(const std::string& text, int64_t count) {
  std::string out;
  for (int64_t i = 0; i < count; ++i) out += text;
  return out;
}

}  // namespace

std::string gemma4_image_replacement(const std::string& boi,
                                     const std::string& image_token,
                                     int64_t soft_tokens,
                                     const std::string& eoi) {
  return boi + repeat(image_token, soft_tokens) + eoi;
}

std::string gemma4_video_replacement(const std::string& boi,
                                     const std::string& video_token,
                                     int64_t soft_tokens_per_frame,
                                     const std::string& eoi,
                                     const std::vector<double>& timestamps) {
  std::string out;
  for (std::size_t i = 0; i < timestamps.size(); ++i) {
    const double seconds = timestamps[i];
    LLM_CHECK_MSG(seconds >= 0.0,
                  "метка времени " << seconds << " отрицательна");
    char stamp[32];
    std::snprintf(stamp, sizeof(stamp), "%02d:%02d",
                  static_cast<int>(std::floor(seconds / 60.0)),
                  static_cast<int>(std::fmod(seconds, 60.0)));
    if (i != 0) out += " ";
    out += std::string(stamp) + " " + boi +
           repeat(video_token, soft_tokens_per_frame) + eoi;
  }
  return out;
}

std::string gemma4_audio_replacement(const std::string& boa,
                                     const std::string& audio_token,
                                     int64_t soft_tokens,
                                     const std::string& eoa) {
  return boa + repeat(audio_token, soft_tokens) + eoa;
}

int64_t gemma4_audio_soft_tokens(const std::vector<char>& valid_frames) {
  std::vector<char> mask = valid_frames;
  for (int i = 0; i < 2; ++i) {
    const int64_t t = static_cast<int64_t>(mask.size());
    if (t == 0) return 0;
    const int64_t t_out = (t + 2 - 3) / 2 + 1;
    std::vector<char> next;
    for (std::size_t j = 0; j < mask.size(); j += 2) next.push_back(mask[j]);
    if (static_cast<int64_t>(next.size()) > t_out) next.resize(t_out);
    mask = next;
  }
  int64_t count = 0;
  for (char v : mask) count += v ? 1 : 0;
  return count;
}

int64_t Gemma4AudioFeatureConfig::frame_length() const {
  return static_cast<int64_t>(std::llround(static_cast<double>(sampling_rate) *
                                           frame_length_ms / 1000.0));
}

int64_t Gemma4AudioFeatureConfig::hop_length() const {
  return static_cast<int64_t>(std::llround(static_cast<double>(sampling_rate) *
                                           hop_length_ms / 1000.0));
}

int64_t Gemma4AudioFeatureConfig::fft_length() const {
  int64_t n = 1;
  while (n < frame_length()) n *= 2;
  return n;
}

std::vector<double> gemma4_mel_filters(const Gemma4AudioFeatureConfig& c) {
  // mel_filter_bank(norm=None, mel_scale="htk"): центры фильтров — равномерная
  // сетка по мелам, частоты бинов — linspace(0, sr // 2, n_freqs) в герцах,
  // фильтр — max(0, min(спуск, подъём)) в герцах.
  const int64_t n_freqs = c.fft_length() / 2 + 1;
  const int64_t n_mels = c.feature_size;
  LLM_CHECK_MSG(n_freqs >= 2 && c.min_frequency <= c.max_frequency,
                "мел-фильтры: бинов " << n_freqs << ", полоса "
                                      << c.min_frequency << ".."
                                      << c.max_frequency);
  const double mel_min = 2595.0 * std::log10(1.0 + c.min_frequency / 700.0);
  const double mel_max = 2595.0 * std::log10(1.0 + c.max_frequency / 700.0);
  std::vector<double> centers(static_cast<std::size_t>(n_mels + 2));
  for (int64_t i = 0; i < n_mels + 2; ++i) {
    const double mel = i == n_mels + 1
                           ? mel_max
                           : mel_min + static_cast<double>(i) *
                                           ((mel_max - mel_min) /
                                            static_cast<double>(n_mels + 1));
    centers[static_cast<std::size_t>(i)] =
        700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
  }
  const double top = static_cast<double>(c.sampling_rate / 2);
  std::vector<double> fb(static_cast<std::size_t>(n_freqs * n_mels), 0.0);
  for (int64_t k = 0; k < n_freqs; ++k) {
    const double freq =
        k == n_freqs - 1
            ? top
            : static_cast<double>(k) * (top / static_cast<double>(n_freqs - 1));
    for (int64_t m = 0; m < n_mels; ++m) {
      const double lo = centers[static_cast<std::size_t>(m)];
      const double mid = centers[static_cast<std::size_t>(m + 1)];
      const double hi = centers[static_cast<std::size_t>(m + 2)];
      const double down = -(lo - freq) / (mid - lo);
      const double up = (hi - freq) / (hi - mid);
      fb[static_cast<std::size_t>(k * n_mels + m)] =
          std::max(0.0, std::min(down, up));
    }
  }
  return fb;
}

Gemma4Mel gemma4_audio_features(const std::vector<float>& waveform,
                                const Gemma4AudioFeatureConfig& c) {
  LLM_CHECK_MSG(!waveform.empty(), "пустой звук");
  const int64_t frame = c.frame_length();
  const int64_t hop = c.hop_length();
  const int64_t fft_n = c.fft_length();
  LLM_CHECK_MSG(
      frame >= 2 && hop >= 1 && fft_n >= frame,
      "длины окна " << frame << ", шага " << hop << ", БПФ " << fft_n);
  LLM_CHECK_MSG(
      c.per_bin_mean.empty() ||
          static_cast<int64_t>(c.per_bin_mean.size()) == c.feature_size,
      "per_bin_mean не той длины");
  LLM_CHECK_MSG(
      c.per_bin_stddev.empty() ||
          static_cast<int64_t>(c.per_bin_stddev.size()) == c.feature_size,
      "per_bin_stddev не той длины");

  // Усечение и дополнение справа до кратного (pad), потом полупричинное
  // дополнение слева frame / 2 нулями.
  int64_t real = static_cast<int64_t>(waveform.size());
  if (c.max_length > 0 && real > c.max_length) real = c.max_length;
  int64_t padded = real;
  if (c.pad_to_multiple_of > 0 && padded % c.pad_to_multiple_of != 0) {
    padded = (padded / c.pad_to_multiple_of + 1) * c.pad_to_multiple_of;
  }
  const int64_t pad_left = frame / 2;
  std::vector<float> x(static_cast<std::size_t>(pad_left + padded), 0.0f);
  for (int64_t i = 0; i < real; ++i)
    x[static_cast<std::size_t>(pad_left + i)] =
        waveform[static_cast<std::size_t>(i)] *
        static_cast<float>(c.input_scale_factor);
  const int64_t total = static_cast<int64_t>(x.size());
  const int64_t size = frame + 1;
  const int64_t frames = total >= size ? (total - size) / hop + 1 : 0;
  LLM_CHECK_MSG(frames >= 1, "звук короче одного кадра");

  // Периодическое окно Хэнна во float32.
  std::vector<float> window(static_cast<std::size_t>(frame));
  for (int64_t n = 0; n < frame; ++n)
    window[static_cast<std::size_t>(n)] = static_cast<float>(
        0.5 - 0.5 * std::cos(2.0 * M_PI * static_cast<double>(n) /
                             static_cast<double>(frame)));
  const std::vector<double> filters = gemma4_mel_filters(c);
  const int64_t n_freqs = fft_n / 2 + 1;
  const int64_t n_mels = c.feature_size;

  Gemma4Mel out;
  out.mel = Tensor::zeros(Shape({frames, n_mels}));
  out.invalid.assign(static_cast<std::size_t>(frames), 0);
  std::vector<std::complex<double>> buffer(static_cast<std::size_t>(fft_n));
  std::vector<double> magnitude(static_cast<std::size_t>(n_freqs));
  for (int64_t f = 0; f < frames; ++f) {
    // Кадр настоящий, если настоящий последний отсчёт его окна из
    // frame + 1 (индекс f * hop + frame в дополненном слева звуке).
    const int64_t last = f * hop + frame;
    const bool valid = last >= pad_left && last - pad_left < real;
    out.invalid[static_cast<std::size_t>(f)] = valid ? 0 : 1;
    if (!valid) continue;  // строка обнуляется (speech * mask)
    const float* s = x.data() + f * hop;
    std::fill(buffer.begin(), buffer.end(), std::complex<double>(0.0, 0.0));
    for (int64_t n = 0; n < frame; ++n)
      buffer[static_cast<std::size_t>(n)] =
          static_cast<double>(s[n] * window[static_cast<std::size_t>(n)]);
    fft_radix2(&buffer);
    for (int64_t k = 0; k < n_freqs; ++k)
      magnitude[static_cast<std::size_t>(k)] =
          std::abs(buffer[static_cast<std::size_t>(k)]);
    for (int64_t m = 0; m < n_mels; ++m) {
      double sum = 0.0;
      for (int64_t k = 0; k < n_freqs; ++k)
        sum += magnitude[static_cast<std::size_t>(k)] *
               filters[static_cast<std::size_t>(k * n_mels + m)];
      double v = std::log(sum + c.mel_floor);
      if (!c.per_bin_mean.empty())
        v -= c.per_bin_mean[static_cast<std::size_t>(m)];
      if (!c.per_bin_stddev.empty())
        v /= c.per_bin_stddev[static_cast<std::size_t>(m)];
      out.mel.data()[f * n_mels + m] = static_cast<float>(v);
    }
  }
  return out;
}

}  // namespace nn
}  // namespace llm
