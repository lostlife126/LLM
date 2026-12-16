// Подготовка входа Gemma 4: картинка и видео -> патчи, звук -> мел-кадры,
// число и текст заглушек. Это алгоритмы процессоров transformers; сверки с
// ними на настоящих данных у нас нет (tests/test_gemma4_input.cpp сверяет с
// отдельным пересчётом формул и прямым ДПФ).
//
// Источники (прочитаны): image_processing_gemma4.py,
// video_processing_gemma4.py, feature_extraction_gemma4.py,
// processing_gemma4.py (Gemma4Processor: replace_image_token,
// replace_video_token, replace_audio_token, _compute_audio_num_tokens),
// audio_utils.py (mel_filter_bank, window_function). НЕ читались: базовый
// класс видео-процессора (выбор кадров: num_frames = 32, do_sample_frames, и
// метаданные: fps, timestamps), шаблон чата и токенизатор (где лежат строки
// специальных токенов boi/eoi/boa/eoa/image/video/audio): их вызывающий
// передаёт параметрами.
//
// Картинка. Размер подгоняется (get_aspect_ratio_preserving_size) так, чтобы
// число патчей не превышало max_soft_tokens * k^2, обе стороны делились на
// patch_size * k; бикубическое растяжение. Оговорка: у них оно идёт через
// torchvision с antialias на float-тензоре, у нас — Pillow бит в бит на
// восьмибитной картинке; они близки по замыслу, но не обязаны совпадать до
// последнего бита. Значения делятся на 255 (нормировки нет: среднее 0,
// разброс 1). Патч — строка из (строка, столбец, канал) значений patch_size x
// patch_size; патчи идут по строкам сетки; позиция — пара (x, y) = (столбец,
// строка); добивка до max_patches нулями, позиция (-1, -1).
//
// Звук. Усечение до max_length отсчётов и дополнение нулями справа до
// кратного pad_to_multiple_of; слева frame_length / 2 нулей (полупричинное
// дополнение); кадры по frame_length + 1 отсчётов с шагом hop, последний
// отсчёт отбрасывается (без предыскажения); периодическое окно Хэнна; модуль
// БПФ длины fft_length (степень двойки не меньше кадра, без overdrive);
// мел-фильтры HTK без нормировки (mel_filter_bank); log(мел + mel_floor);
// необязательные среднее и разброс по полосам. Кадр настоящий, если НАСТОЯЩИМ
// отсчётом является последний отсчёт его окна; строки ненастоящих кадров
// обнуляются.

#ifndef LLM_NN_GEMMA4_INPUT_H_
#define LLM_NN_GEMMA4_INPUT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "image/image.h"

namespace llm {
namespace nn {

struct Gemma4ImageInputConfig {
  int64_t patch_size = 16;
  // 70, 140, 280, 560 или 1120; у картинки по умолчанию 280, у видео 70.
  int64_t max_soft_tokens = 280;
  int64_t pooling_kernel_size = 3;
  int64_t max_patches() const {
    return max_soft_tokens * pooling_kernel_size * pooling_kernel_size;
  }
  void validate() const;
};

// get_aspect_ratio_preserving_size: целевые высота и ширина.
void gemma4_target_size(int64_t height, int64_t width,
                        const Gemma4ImageInputConfig& config,
                        int64_t* target_height, int64_t* target_width);

// Вход башни: патчи (max_patches, 3 * patch_size^2) в [0, 1] и позиции (по две
// на патч, (-1, -1) у добивки); soft_tokens — число мягких токенов, которое
// займёт картинка в тексте (настоящих патчей / k^2).
struct Gemma4Patches {
  Tensor patches;
  std::vector<int32_t> positions;
  int64_t soft_tokens = 0;
};

Gemma4Patches gemma4_prepare_image(const image::Image& picture,
                                   const Gemma4ImageInputConfig& config);

// Видео: каждый кадр готовится как картинка своим размером (все кадры одного
// размера, поэтому и сетка одна). Выбор кадров здесь не делается.
std::vector<Gemma4Patches> gemma4_prepare_video(
    const std::vector<image::Image>& frames,
    const Gemma4ImageInputConfig& config);

// Текст, которым заменяется заглушка в запросе. Строки специальных токенов
// передаёт вызывающий.
std::string gemma4_image_replacement(const std::string& boi,
                                     const std::string& image_token,
                                     int64_t soft_tokens,
                                     const std::string& eoi);
// Видео: по кадру «mm:ss boi video_token * n eoi», через пробел; секунды
// форматируются как int(s // 60):02d и int(s % 60):02d.
std::string gemma4_video_replacement(const std::string& boi,
                                     const std::string& video_token,
                                     int64_t soft_tokens_per_frame,
                                     const std::string& eoi,
                                     const std::vector<double>& timestamps);
std::string gemma4_audio_replacement(const std::string& boa,
                                     const std::string& audio_token,
                                     int64_t soft_tokens,
                                     const std::string& eoa);

// Число мягких токенов звука по маске кадров мел-спектрограммы (1 — настоящий),
// как replace_audio_token: две свёртки шага 2 (длина (t + 2 - 3) / 2 + 1,
// маска берёт каждый второй кадр и обрезается до длины).
int64_t gemma4_audio_soft_tokens(const std::vector<char>& valid_frames);

struct Gemma4AudioFeatureConfig {
  int64_t feature_size = 128;
  int64_t sampling_rate = 16000;
  double frame_length_ms = 20.0;
  double hop_length_ms = 10.0;
  double min_frequency = 0.0;
  double max_frequency = 8000.0;
  double mel_floor = 1e-3;
  double input_scale_factor = 1.0;
  int64_t pad_to_multiple_of = 128;
  int64_t max_length = 480000;
  std::vector<double> per_bin_mean;  // пусто — без вычитания
  std::vector<double> per_bin_stddev;  // пусто — без деления

  int64_t frame_length() const;
  int64_t hop_length() const;
  int64_t fft_length() const;
};

// Матрица (n_freqs, feature_size): mel_filter_bank(norm=None, htk).
std::vector<double> gemma4_mel_filters(const Gemma4AudioFeatureConfig& config);

struct Gemma4Mel {
  Tensor mel;  // (кадры, feature_size), строки заполнителей — нули
  std::vector<char> invalid;  // 1 — кадр заполнитель
};

Gemma4Mel gemma4_audio_features(const std::vector<float>& waveform,
                                const Gemma4AudioFeatureConfig& config);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_GEMMA4_INPUT_H_
