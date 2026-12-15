#include "nn/image_input.h"

#include "core/check.h"

namespace llm {
namespace nn {

// Gemma 3: растяжение билинейное прямо в квадрат image_size, без сохранения
// пропорций и без «pan and scan». Фильтр и порядок (сначала растяжение с
// уровня 0..255, потом рескейл и нормировка внутри siglip_patchify) выбраны по
// процессору: они влияют на числа, и поменять их значило бы получить
// другую, хотя и правдоподобную, картинку на входе.
Tensor gemma3_prepare_image(const image::Image& picture,
                            const SiglipConfig& config) {
  config.validate();
  const image::Image fitted =
      image::resize(picture, config.image_size, config.image_size,
                    image::ResizeFilter::kBilinear);
  return siglip_patchify(image::to_chw_tensor(fitted), config);
}

// PaliGemma: то же, но фильтр бикубический (так задан его процессор). Разница
// с Gemma 3 — только в фильтре: тот же SigLIP, те же патчи.
Tensor paligemma_prepare_image(const image::Image& picture,
                               const SiglipConfig& config) {
  config.validate();
  const image::Image fitted =
      image::resize(picture, config.image_size, config.image_size,
                    image::ResizeFilter::kBicubic);
  return siglip_patchify(image::to_chw_tensor(fitted), config);
}

namespace {

// Один вход DeepSeek-VL: сторона size, патч patch. Картинка растягивается
// бикубически так, чтобы большая сторона стала size (меньшая не короче 14),
// дополняется до квадрата фоном из среднего (int(mean * 255) по каналу) и
// режется на патчи с нормировкой mean/std — порядок процессора, а не
// вычислительное удобство.
Tensor deepseek_square(const image::Image& picture, int64_t size, int64_t patch,
                       const std::vector<float>& mean,
                       const std::vector<float>& stddev) {
  int64_t h = 0;
  int64_t w = 0;
  deepseek_vl_resized_size(picture.height, picture.width, size, 14, &h, &w);
  const image::Image fitted =
      image::resize(picture, h, w, image::ResizeFilter::kBicubic);
  const Tensor squared =
      deepseek_vl_pad_to_square(image::to_chw_tensor(fitted), mean);
  return patchify_square(squared, patch, mean, stddev);
}

}  // namespace

DeepseekVlPixels deepseek_vl_prepare_image(const image::Image& picture,
                                           const DeepseekVlConfig& config) {
  config.validate();
  DeepseekVlPixels out;
  out.low = deepseek_square(picture, config.siglip.image_size,
                            config.siglip.patch_size, config.siglip.image_mean,
                            config.siglip.image_std);
  if (config.hybrid) {
    out.high =
        deepseek_square(picture, config.sam.image_size, config.sam.patch_size,
                        config.high_res_mean, config.high_res_std);
    out.has_high = true;
  }
  return out;
}

Tensor qwen_vl_prepare_image(const image::Image& picture,
                             const VisionConfig& config, int64_t min_pixels,
                             int64_t max_pixels, VisionGrid* grid) {
  config.validate();
  int64_t h = 0;
  int64_t w = 0;
  smart_resize(picture.height, picture.width,
               config.patch_size * config.spatial_merge_size, min_pixels,
               max_pixels, &h, &w);
  const image::Image fitted =
      image::resize(picture, h, w, image::ResizeFilter::kBicubic);
  return patchify_image(image::to_chw_tensor(fitted), config, grid);
}

}  // namespace nn
}  // namespace llm
