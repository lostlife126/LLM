// Подготовка видео для Qwen2-VL, Qwen2.5-VL и Qwen3-VL: выбор кадров, размер
// кадра, число патчей и нарезка в патчи.
//
// Источники (прочитаны): video_processing_qwen2_vl.py (sample_frames, resize,
// patchify, get_num_of_video_patches, smart_resize),
// video_processing_qwen3_vl.py (то же, smart_resize с числом кадров).
// Qwen2.5-VL берёт процессор Qwen2-VL (этот файл Qwen2.5-VL не читался
// отдельно).
//
// НЕ читались и потому не воспроизведены: базовый BaseVideoProcessor (умолчания
// num_frames и fps у Qwen2, нормировка, преобразование цвета), реализация
// torch.arange с дробным шагом и numpy.linspace — отбор кадров ниже написан по
// определению их формул, а не по их коду. Декодирование видеофайла не
// делается: кадры подаёт вызывающий. Растяжение кадров — бикубическое по
// Pillow (в процессоре — torchvision по стопке кадров, сверки с ним нет).

#ifndef LLM_NN_QWEN_VIDEO_INPUT_H_
#define LLM_NN_QWEN_VIDEO_INPUT_H_

#include <cstdint>
#include <vector>

#include "core/tensor.h"
#include "image/image.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

// Параметры размера видео (size у процессора и поля patch_size, merge_size,
// temporal_patch_size, cap_pixels_per_frame, max_video_tokens).
struct QwenVideoSize {
  int64_t patch_size = 14;
  int64_t merge_size = 2;
  int64_t temporal_patch_size = 2;
  int64_t min_pixels = 128 * 28 * 28;  // size["shortest_edge"]
  int64_t max_pixels = 28 * 28 * 768;  // size["longest_edge"]
  bool cap_pixels_per_frame = false;
  int64_t max_video_tokens = 128000;  // у Qwen3-VL по умолчанию 768
};

// Какой процессор повторяем: у них разные smart_resize и предел площади.
enum class QwenVideoFamily { kQwen2, kQwen3 };

// Размер кадра после растяжения (resize процессора) для видео из num_frames
// кадров height x width.
void qwen_video_target_size(QwenVideoFamily family, int64_t num_frames,
                            int64_t height, int64_t width,
                            const QwenVideoSize& size, int64_t* out_height,
                            int64_t* out_width);

// Число патчей (get_num_of_video_patches). У Qwen2-VL оно НЕ учитывает
// cap_pixels_per_frame (в исходнике этого учёта нет), так что при включённом
// пределе может отличаться от настоящей сетки — это повторено как есть.
int64_t qwen_video_patch_count(QwenVideoFamily family, int64_t num_frames,
                               int64_t height, int64_t width,
                               const QwenVideoSize& size);

// Отбор кадров. Нулевое или отрицательное значение — «не задано».
// Qwen2-VL (sample_frames): число кадров кратно temporal_patch_size; fps
// требует частоту видео; индексы — int(arange(0, total, total / n)).
std::vector<int64_t> qwen2_video_sample_indices(
    int64_t total_frames, double video_fps, int64_t num_frames, double fps,
    int64_t temporal_patch_size, int64_t min_frames, int64_t max_frames);
// Qwen3-VL: round(linspace(0, total - 1, n)); частота по умолчанию 24 —
// решение вызывающего (video_fps обязана быть задана).
std::vector<int64_t> qwen3_video_sample_indices(int64_t total_frames,
                                                double video_fps,
                                                int64_t num_frames, double fps,
                                                int64_t min_frames,
                                                int64_t max_frames);

// Кадры -> патчи: растяжение каждого кадра до qwen_video_target_size,
// добавление последнего кадра до кратного temporal_patch_size, нарезка
// (grid_t * grid_h * grid_w, patch_dim) в порядке блоков слияния; у патча
// сначала канал, потом кадр временного патча, потом строка и столбец.
// Нормировка — как у patchify_image (config.image_mean / image_std).
Tensor qwen_vl_prepare_video(const std::vector<image::Image>& frames,
                             const VisionConfig& config, QwenVideoFamily family,
                             const QwenVideoSize& size, VisionGrid* grid);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_QWEN_VIDEO_INPUT_H_
