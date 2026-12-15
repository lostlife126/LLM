// От картинки к входу зрительной башни: растяжение, как у процессоров моделей,
// и нарезка на патчи. Каждая функция повторяет порядок действий процессора
// своего семейства (прочитаны image_processing_gemma3.py,
// image_processing_deepseek_vl*.py, image_processing_qwen2_vl.py).
//
// Растяжение — по алгоритму Pillow бит в бит (image/image.h). Оговорка:
// нынешний transformers по умолчанию берёт «быстрые» процессоры на torchvision,
// а не Pillow; их uint8-ресайз с antialias задуман близким к Pillow, но не
// обязан совпадать с ним до последнего бита, и сверки с ними у нас нет.

#ifndef LLM_NN_IMAGE_INPUT_H_
#define LLM_NN_IMAGE_INPUT_H_

#include <cstdint>

#include "core/tensor.h"
#include "image/image.h"
#include "nn/deepseek_vl.h"
#include "nn/siglip.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

// Gemma 3: картинка растягивается прямо в image_size x image_size БЕЗ
// сохранения отношения сторон (Gemma3ImageProcessor: resample BILINEAR, size
// 896 x 896), затем siglip_patchify. «Pan and scan» не делается.
Tensor gemma3_prepare_image(const image::Image& picture,
                            const SiglipConfig& config);

struct DeepseekVlPixels {
  Tensor low;   // (576, patch_dim SigLIP)
  Tensor high;  // (4096, patch_dim SAM); пуст у простой версии
  bool has_high = false;
};

// DeepSeek-VL: наибольшая сторона становится размером башни (384; у SAM 1024),
// отношение сторон сохраняется, бикубическое растяжение, добивка до квадрата по
// центру цветом int(mean * 255), нормировка CLIP.
DeepseekVlPixels deepseek_vl_prepare_image(const image::Image& picture,
                                           const DeepseekVlConfig& config);

// PaliGemma (SiglipImageProcessor: resample BICUBIC, размер image_size x
// image_size без сохранения отношения сторон, среднее и разброс 0.5, прочитан
// image_processing_siglip.py): бикубически в квадрат и siglip_patchify.
Tensor paligemma_prepare_image(const image::Image& picture,
                               const SiglipConfig& config);

// Qwen2-VL, Qwen2.5-VL, Qwen3-VL: smart_resize (кратно patch_size * merge,
// площадь в пределах [min_pixels, max_pixels]), бикубическое растяжение,
// затем patchify_image. Умолчания Qwen2-VL: 56 * 56 и 28 * 28 * 1280; у других
// выпусков они в preprocessor_config.json — их задаёт вызывающий.
const int64_t kQwenMinPixels = 56 * 56;
const int64_t kQwenMaxPixels = 28 * 28 * 1280;
Tensor qwen_vl_prepare_image(const image::Image& picture,
                             const VisionConfig& config, int64_t min_pixels,
                             int64_t max_pixels, VisionGrid* grid);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_IMAGE_INPUT_H_
