// Зрительная часть DeepSeek-VL: SigLIP, при «гибридной» версии ещё SAM, и
// выравниватель (aligner) в ширину языковой модели.
//
// Источники (все прочитаны): modeling_deepseek_vl.py (DeepseekVLAligner,
// get_image_features, get_placeholder_mask), configuration_deepseek_vl.py,
// modeling_deepseek_vl_hybrid.py (DeepseekVLHybridAligner,
// DeepseekVLSamVisionNeck, DeepseekVLSamVisionProj,
// DeepseekVLHybridModel.get_high_res_image_features),
// configuration_*_hybrid.py, modeling_sam.py (SamPatchEmbeddings,
// SamVisionAttention, SamVisionLayer, SamVisionNeck, SamVisionEncoder),
// configuration_sam.py, image_processing_deepseek_vl.py и
// image_processing_deepseek_vl_hybrid.py, utils/output_capturing.py (какие
// hidden_states отдаёт SAM).
//
// Простая версия (deepseek_vl, 1.3B): SigLIP (nn/siglip.h) по картинке 384x384,
// без проектора и без пулинга — 576 токенов; выравниватель linear1 -> GELU
// (точный) -> linear2 в ширину текста.
//
// Гибридная (deepseek_vl_hybrid, 7B): та же SigLIP плюс SAM ViT-B по картинке
// 1024x1024. SAM: патчи 16x16 (сетка 64x64), абсолютная позиция, блоки с
// вниманием в окнах 14x14 (с дополнением нулями ПОСЛЕ нормировки, в ключах окна
// дополнение участвует) и глобальным вниманием в блоках global_attn_indexes,
// относительные позиции по высоте и ширине (разложенные), нашейник (1x1 conv,
// LayerNorm по каналам, 3x3 conv, LayerNorm). Дальше DeepseekVLSamVisionProj:
// билинейно 64x64 -> 96x96, две свёртки 3x3 шага 2 (256 -> 512 -> 1024 канала)
// = сетка 24x24; то же самое для выхода блока global_attn_indexes[0] после
// своего нашейника, и выход = последний + глобальный * alpha (alpha — обучаемый
// скаляр, нуль на старте). Результат 576 x 1024 идёт в выравниватель:
// vision_proj и high_res_vision_proj (каждая в половину ширины текста), склейка
// [высокое разрешение, низкое], GELU, proj.
//
// Свёртки записаны как «развернуть окрестности и умножить на матрицу» (im2col):
// матрица веса лежит как (kh * kw * входные каналы, выходные), порядок внутри
// строки — (ky, kx, канал). Растяжение картинки и дополнение до квадрата
// описаны в deepseek_vl_pad_to_square; всю подготовку от картинки до патчей
// делает deepseek_vl_prepare_image (nn/image_input.h).

#ifndef LLM_NN_DEEPSEEK_VL_H_
#define LLM_NN_DEEPSEEK_VL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/tensor.h"
#include "nn/siglip.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

struct SamConfig {
  int64_t hidden_size = 768;
  int64_t output_channels = 256;
  int64_t num_layers = 12;
  int64_t num_heads = 12;
  int64_t channels = 3;
  int64_t image_size = 1024;
  int64_t patch_size = 16;
  double layer_norm_eps = 1e-6;
  int64_t mlp_dim = 3072;  // int(hidden_size * mlp_ratio)
  int64_t window_size = 14;
  std::vector<int64_t> global_blocks = {2, 5, 8, 11};

  int64_t grid() const { return image_size / patch_size; }
  int64_t patch_dim() const { return channels * patch_size * patch_size; }
  void validate() const;
};

struct DeepseekVlConfig {
  bool hybrid = false;
  SiglipConfig siglip;  // text_hidden — ширина текста; mm_tokens_per_image =
                        // число патчей (пулинга нет)
  SamConfig sam;
  // OPENAI_CLIP_MEAN / STD обоих изображений (utils/constants через
  // image_utils; прочитано в image_processing_deepseek_vl*.py).
  std::vector<float> high_res_mean = {0.48145466f, 0.4578275f, 0.40821073f};
  std::vector<float> high_res_std = {0.26862954f, 0.26130258f, 0.27577711f};

  int64_t tokens() const { return siglip.patches(); }
  void validate() const;
};

struct SamLayer {
  autograd::Var norm1_weight, norm1_bias;
  autograd::Var qkv_weight, qkv_bias;
  autograd::Var proj_weight, proj_bias;
  autograd::Var rel_pos_h, rel_pos_w;
  autograd::Var norm2_weight, norm2_bias;
  autograd::Var lin1_weight, lin1_bias, lin2_weight, lin2_bias;
};

// Нашейник: conv1 1x1 (без смещения), LayerNorm, conv3x3, LayerNorm.
struct SamNeck {
  autograd::Var conv1, norm1_weight, norm1_bias;
  autograd::Var conv2, norm2_weight, norm2_bias;
};

class DeepseekVlEncoder {
 public:
  DeepseekVlEncoder(const DeepseekVlConfig& config, uint64_t seed);
  const DeepseekVlConfig& config() const { return config_; }

  // low — (images * 576, patch_dim SigLIP); high — (images * 4096, patch_dim
  // SAM) у гибридной версии и пустой указатель у простой. Результат — (images *
  // 576, text_hidden): то, что get_image_features кладёт на заглушки.
  autograd::Var forward(const Tensor& low, const Tensor* high,
                        int64_t images) const;

  // Высокое разрешение до выравнивателя: (images * 576, 1024).
  autograd::Var high_res_features(const Tensor& high, int64_t images) const;

  // Параметры по группам, имена относительно своей приставки файла.
  SiglipEncoder& siglip() { return siglip_; }
  std::vector<VisionParameter> aligner_parameters();
  std::vector<VisionParameter> high_res_parameters();

 private:
  // SAM: возвращает выход шейки и выход блока global_blocks[0] (до шейки), оба
  // как строки (grid*grid, канал).
  void sam_encode(const Tensor& patches, int64_t images,
                  autograd::Var* neck_out, autograd::Var* global_out) const;
  autograd::Var sam_neck(const autograd::Var& x, const SamNeck& neck,
                         int64_t grid) const;
  // DeepseekVLSamVisionProj: (grid*grid, C) -> (tokens, 4 C).
  autograd::Var sam_proj(const autograd::Var& x, int64_t grid) const;

  DeepseekVlConfig config_;
  SiglipEncoder siglip_;
  // Выравниватель простой версии: linear1, linear2.
  autograd::Var linear1_weight_, linear1_bias_, linear2_weight_, linear2_bias_;
  // Гибридный: vision_proj, high_res_vision_proj, proj.
  autograd::Var vision_proj_weight_, vision_proj_bias_;
  autograd::Var high_proj_weight_, high_proj_bias_;
  autograd::Var proj_weight_, proj_bias_;
  // SAM.
  autograd::Var sam_patch_weight_, sam_patch_bias_;  // (3*16*16, hidden)
  autograd::Var sam_pos_;                            // (grid*grid, hidden)
  std::vector<SamLayer> sam_layers_;
  SamNeck sam_neck_;                       // внутри SamVisionEncoder
  SamNeck high_res_neck_;                  // DeepseekVLSamVisionNeck
  autograd::Var proj_conv1_, proj_conv2_;  // DeepseekVLSamVisionProj
  autograd::Var alpha_;
};

// Размер после «наибольшая сторона = size, отношение сторон сохранено, не
// меньше min_size» (resize из image_processing_deepseek_vl.py): round — как у
// Python, к чётному на половине.
void deepseek_vl_resized_size(int64_t height, int64_t width, int64_t size,
                              int64_t min_size, int64_t* out_height,
                              int64_t* out_width);

// pad_to_square: картинка (3, h, w) со значениями 0..255 — в квадрат по большей
// стороне, на фоне background (у них int(mean * 255) по каналу), картинка по
// центру (start = (max - сторона) // 2).
Tensor deepseek_vl_pad_to_square(const Tensor& pixels,
                                 const std::vector<float>& mean);

// Квадратная картинка (3, size, size) 0..255 -> патчи (строка за строкой,
// внутри патча (канал, строка, столбец)) с нормировкой (x / 255 - mean) / std.
Tensor patchify_square(const Tensor& pixels, int64_t patch,
                       const std::vector<float>& mean,
                       const std::vector<float>& stddev);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_DEEPSEEK_VL_H_
