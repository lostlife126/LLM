// Мел-спектрограмма Gemma 3n (описание порядка шагов — в nn/audio_input.h).
//
// В файле три части: длины окна, шага и БПФ (производные от миллисекунд и
// частоты дискретизации, и округляются они именно так, как у них — int(round)),
// матрица мел-фильтров и сам расчёт кадров. БПФ написан здесь, потому что
// стандартной библиотеки C++14 для него нет; он в double и для степени двойки.
#include "nn/audio_input.h"

#include <algorithm>
#include <cmath>
#include <complex>

#include "core/check.h"

namespace llm {
namespace nn {

int64_t Gemma3nAudioFeatureConfig::frame_length() const {
  return static_cast<int64_t>(std::llround(static_cast<double>(sampling_rate) *
                                           frame_length_ms / 1000.0));
}

int64_t Gemma3nAudioFeatureConfig::hop_length() const {
  return static_cast<int64_t>(std::llround(static_cast<double>(sampling_rate) *
                                           hop_length_ms / 1000.0));
}

int64_t Gemma3nAudioFeatureConfig::fft_length() const {
  int64_t n = 1;
  while (n < frame_length()) n *= 2;
  return fft_overdrive ? n * 2 : n;
}

// Матрица мел-фильтров (create_fb_matrix у них, norm=None). Шкала HTK:
// mel = 2595 * log10(1 + f / 700). Границы n_mels + 2 точек равномерны по
// мелам между min_frequency и max_frequency, фильтр m — треугольник через
// точки m, m + 1, m + 2: растёт от нуля на левой до единицы в середине и
// падает до нуля на правой. Частота бина считается в float32, как у них
// (np.arange(..., dtype=float32) * (sr / fft)): разница с double мала, но
// она могла бы сдвинуть бин через границу фильтра. Нормировки по площади
// (slaney) нет.
std::vector<double> gemma3n_mel_filters(const Gemma3nAudioFeatureConfig& c) {
  const int64_t n_freqs = c.fft_length() / 2 + 1;
  const int64_t n_mels = c.feature_size;
  const double m_min = 2595.0 * std::log10(1.0 + c.min_frequency / 700.0);
  const double m_max = 2595.0 * std::log10(1.0 + c.max_frequency / 700.0);
  std::vector<double> f_pts(static_cast<std::size_t>(n_mels + 2));
  for (int64_t i = 0; i < n_mels + 2; ++i) {
    const double m = m_min + (m_max - m_min) * static_cast<double>(i) /
                                 static_cast<double>(n_mels + 1);
    f_pts[static_cast<std::size_t>(i)] =
        700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
  }
  std::vector<double> fb(static_cast<std::size_t>(n_freqs * n_mels), 0.0);
  for (int64_t k = 0; k < n_freqs; ++k) {
    // all_freqs у них float32: частота бина округляется до float.
    const double freq = static_cast<double>(
        static_cast<float>(k) *
        static_cast<float>(static_cast<double>(c.sampling_rate) /
                           static_cast<double>(c.fft_length())));
    for (int64_t m = 0; m < n_mels; ++m) {
      const double lo = f_pts[static_cast<std::size_t>(m)];
      const double mid = f_pts[static_cast<std::size_t>(m + 1)];
      const double hi = f_pts[static_cast<std::size_t>(m + 2)];
      const double down = (-1.0 * (lo - freq)) / (mid - lo);
      const double up = (hi - freq) / (hi - mid);
      fb[static_cast<std::size_t>(k * n_mels + m)] =
          std::max(0.0, std::min(down, up));
    }
  }
  return fb;
}

namespace {

// БПФ по основанию 2 на месте: сначала перестановка по битам, потом проходы
// длины 2, 4, ..., n с «бабочками». Длина обязана быть степенью двойки (у нас
// это 1024 при окне 512 и fft_overdrive). Поворотные множители считаются
// заново через cos/sin на каждый проход — медленнее таблицы, зато без
// накопления ошибки; кадров мало (сотни), и это не узкое место.
void fft(std::vector<std::complex<double>>* a) {
  const std::size_t n = a->size();
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap((*a)[i], (*a)[j]);
  }
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double angle = -2.0 * M_PI / static_cast<double>(len);
    for (std::size_t i = 0; i < n; i += len) {
      for (std::size_t k = 0; k < len / 2; ++k) {
        const std::complex<double> w(std::cos(angle * static_cast<double>(k)),
                                     std::sin(angle * static_cast<double>(k)));
        const std::complex<double> u = (*a)[i + k];
        const std::complex<double> v = (*a)[i + k + len / 2] * w;
        (*a)[i + k] = u + v;
        (*a)[i + k + len / 2] = u - v;
      }
    }
  }
}

}  // namespace

// Полный расчёт. Порядок и типы выбраны так, чтобы повторять их NumPy-код:
// предыскажение и окно — во float (у них звук float32), БПФ, модуль и
// фильтры — в double (numpy.fft считает в double), логарифм — double, итог
// кладётся во float32.
Gemma3nMel gemma3n_audio_features(const std::vector<float>& waveform,
                                  const Gemma3nAudioFeatureConfig& c) {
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

  // Обрезка и дополнение нулями справа до кратного.
  int64_t real = static_cast<int64_t>(waveform.size());
  if (c.max_length > 0 && real > c.max_length) real = c.max_length;
  int64_t padded = real;
  if (c.pad_to_multiple_of > 0 && padded % c.pad_to_multiple_of != 0) {
    padded = (padded / c.pad_to_multiple_of + 1) * c.pad_to_multiple_of;
  }
  std::vector<float> x(static_cast<std::size_t>(padded), 0.0f);
  for (int64_t i = 0; i < real; ++i)
    x[static_cast<std::size_t>(i)] = waveform[static_cast<std::size_t>(i)] *
                                     static_cast<float>(c.input_scale_factor);

  const int64_t size = frame + 1;
  const int64_t frames = padded >= size ? (padded - size) / hop + 1 : 0;
  LLM_CHECK_MSG(frames >= 1, "звук короче одного кадра");

  std::vector<float> window(static_cast<std::size_t>(frame));
  for (int64_t n = 0; n < frame; ++n)
    window[static_cast<std::size_t>(n)] = static_cast<float>(
        0.5 * (1.0 - std::cos(2.0 * M_PI * static_cast<double>(n) /
                              static_cast<double>(frame))));
  const std::vector<double> filters = gemma3n_mel_filters(c);
  const int64_t n_freqs = fft_n / 2 + 1;
  const int64_t n_mels = c.feature_size;

  Gemma3nMel out;
  out.mel = Tensor::zeros(Shape({frames, n_mels}));
  const float p = static_cast<float>(c.preemphasis);
  std::vector<std::complex<double>> buffer(static_cast<std::size_t>(fft_n));
  std::vector<double> magnitude(static_cast<std::size_t>(n_freqs));
  for (int64_t f = 0; f < frames; ++f) {
    const float* s = x.data() + f * hop;
    std::fill(buffer.begin(), buffer.end(), std::complex<double>(0.0, 0.0));
    for (int64_t n = 0; n < frame; ++n) {
      float v;
      if (c.preemphasis > 0.0) {
        if (c.preemphasis_htk_flavor) {
          v = n == 0 ? s[0] * static_cast<float>(1.0 - c.preemphasis)
                     : s[n] - p * s[n - 1];
        } else {
          v = s[n + 1] - p * s[n];
        }
      } else {
        v = s[n];
      }
      buffer[static_cast<std::size_t>(n)] =
          static_cast<double>(v * window[static_cast<std::size_t>(n)]);
    }
    fft(&buffer);
    for (int64_t k = 0; k < n_freqs; ++k)
      magnitude[static_cast<std::size_t>(k)] =
          std::abs(buffer[static_cast<std::size_t>(k)]);
    for (int64_t m = 0; m < n_mels; ++m) {
      double sum = 0.0;
      for (int64_t k = 0; k < n_freqs; ++k)
        sum += magnitude[static_cast<std::size_t>(k)] *
               filters[static_cast<std::size_t>(k * n_mels + m)];
      double v = std::log(std::max(sum, c.mel_floor));
      if (!c.per_bin_mean.empty())
        v -= c.per_bin_mean[static_cast<std::size_t>(m)];
      if (!c.per_bin_stddev.empty())
        v /= c.per_bin_stddev[static_cast<std::size_t>(m)];
      out.mel.data()[f * n_mels + m] = static_cast<float>(v);
    }
  }
  out.invalid.assign(static_cast<std::size_t>(frames), 0);
  for (int64_t f = 0; f < frames; ++f)
    out.invalid[static_cast<std::size_t>(f)] = (f * hop >= real) ? 1 : 0;
  return out;
}

}  // namespace nn
}  // namespace llm
