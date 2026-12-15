// Мел-спектрограмма для звуковой башни Gemma 3n.
//
// Источник (прочитан): feature_extraction_gemma3n.py,
// Gemma3nAudioFeatureExtractor. Не использует audio_utils.spectrogram — у них
// своё окно и предыскажение.
//
// Порядок: звук дополняется нулями справа до кратного 128 числа отсчётов
// (pad_to_multiple_of; длиннее max_length обрезается); кадры по frame_length +
// 1 отсчётов с шагом hop; предыскажение в HTK-варианте (первый отсчёт кадра
// умножается на 1 - p, остальные — x[i] - p * x[i - 1], последний из
// frame_length
// + 1 отсчётов отбрасывается); окно Хэнна по периодической формуле
// 0.5 * (1 - cos(2 pi n / frame_length)); БПФ длины fft_length (степень двойки,
// вдвое больше при fft_overdrive); модуль; умножение на треугольные мел-фильтры
// (HTK-шкала, без нормировки); log(max(x, mel_floor)); необязательные среднее
// и деление по полосам. Маска: отсчёт mask[::hop] первых кадров; кадр
// заполнитель, если его отсчёт — дополнение.
//
// Расхождение с NumPy: БПФ у нас всегда в double, а предыскажение и окно в
// float, как у них при float32-входе; побитового совпадения с numpy.fft
// (pocketfft) мы не обещаем.

#ifndef LLM_NN_AUDIO_INPUT_H_
#define LLM_NN_AUDIO_INPUT_H_

#include <complex>
#include <cstdint>
#include <vector>

#include "core/tensor.h"

namespace llm {
namespace nn {

struct Gemma3nAudioFeatureConfig {
  int64_t feature_size = 128;
  int64_t sampling_rate = 16000;
  double frame_length_ms = 32.0;
  double hop_length_ms = 10.0;
  double min_frequency = 125.0;
  double max_frequency = 7600.0;
  double preemphasis = 0.97;
  bool preemphasis_htk_flavor = true;
  bool fft_overdrive = true;
  double mel_floor = 1e-5;
  double input_scale_factor = 1.0;
  int64_t pad_to_multiple_of = 128;
  int64_t max_length = 480000;
  std::vector<double> per_bin_mean;  // пусто — без вычитания
  std::vector<double> per_bin_stddev;  // пусто — без деления

  int64_t frame_length() const;
  int64_t hop_length() const;
  int64_t fft_length() const;
};

// Матрица мел-фильтров (n_freqs, n_mels) — create_fb_matrix без нормировки.
std::vector<double> gemma3n_mel_filters(
    const Gemma3nAudioFeatureConfig& config);

struct Gemma3nMel {
  Tensor mel;                 // (кадры, feature_size)
  std::vector<char> invalid;  // 1 — кадр заполнитель
};

// БПФ по основанию 2 на месте (длина — степень двойки); открыт ради
// извлечения признаков Gemma 4, у которого тот же БПФ.
void fft_radix2(std::vector<std::complex<double>>* a);

Gemma3nMel gemma3n_audio_features(const std::vector<float>& waveform,
                                  const Gemma3nAudioFeatureConfig& config);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_AUDIO_INPUT_H_
