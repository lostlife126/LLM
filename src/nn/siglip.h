// Зрительная башня Gemma 3: SigLIP и проектор в ширину языковой модели.
//
// Источники (все прочитаны): modeling_siglip.py (SiglipVisionEmbeddings,
// SiglipAttention, SiglipMLP, SiglipEncoderLayer, SiglipVisionModel),
// configuration_siglip.py, modeling_gemma3.py (Gemma3MultiModalProjector,
// Gemma3Model.get_image_features / get_placeholder_mask / forward,
// get_block_sequence_ids_for_mask), configuration_gemma3.py,
// processing_gemma3.py и image_processing_gemma3.py (константы
// IMAGENET_STANDARD из utils/constants.py).
//
// Устройство. Изображение image_size x image_size режется на патчи
// patch_size x patch_size в порядке «строка за строкой»; Conv2d с ядром, равным
// шагу, со смещением — умножение строки патча (канал, строка, столбец) на
// матрицу. К патчам прибавляется обучаемая позиция (по строке таблицы на патч,
// без растяжения: Gemma 3 всегда подаёт ровно image_size). Блоки: LayerNorm
// (eps из config) → внимание БЕЗ маски и БЕЗ поворота (q, k, v, out — со
// смещениями) → LayerNorm → MLP fc1-активация-fc2, оба подслоя с остатком; в
// конце post_layernorm. Голова с пулингом (vision_use_head) Gemma 3 не нужна:
// она берёт last_hidden_state, и мы голову не читаем.
//
// Проектор (Gemma3MultiModalProjector): патчи как сетка g x g, усреднение
// окнами k x k (k = g / sqrt(mm_tokens_per_image)), RMSNorm с (1 + вес) и eps
// башни, умножение на mm_input_projection_weight (hidden башни, hidden текста;
// матрица ЛЕЖИТ уже в нашей раскладке — транспонировать нельзя).
//
// Порядок: сначала все патчи одной картинки, потом следующей; выход — по
// mm_tokens_per_image строк на картинку в порядке «строка за строкой» сетки
// после усреднения.

#ifndef LLM_NN_SIGLIP_H_
#define LLM_NN_SIGLIP_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/tensor.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

struct SiglipConfig {
  int64_t hidden_size = 768;
  int64_t intermediate_size = 3072;
  int64_t num_layers = 12;
  int64_t num_heads = 12;
  int64_t channels = 3;
  int64_t image_size = 224;
  int64_t patch_size = 16;
  VisionActivation activation = VisionActivation::kGeluTanh;
  double layer_norm_eps = 1e-6;
  // Проектор Gemma 3.
  int64_t text_hidden = 2304;
  int64_t mm_tokens_per_image = 256;
  // PaliGemma (modeling_paligemma.py, прочитан): проектор — один nn.Linear
  // (ширина башни -> projection_dim, со смещением) над КАЖДЫМ патчем: ни
  // усреднения, ни нормировки. text_hidden тогда — projection_dim, а токенов
  // столько же, сколько патчей.
  bool linear_projector = false;
  // IMAGENET_STANDARD_MEAN / STD: 0.5 и 0.5.
  std::vector<float> image_mean = {0.5f, 0.5f, 0.5f};
  std::vector<float> image_std = {0.5f, 0.5f, 0.5f};

  int64_t grid() const { return image_size / patch_size; }
  int64_t patches() const { return grid() * grid(); }
  int64_t patch_dim() const { return channels * patch_size * patch_size; }
  int64_t tokens_per_side() const;
  int64_t pool_kernel() const { return grid() / tokens_per_side(); }
  void validate() const;
};

struct SiglipLayer {
  autograd::Var norm1_weight, norm1_bias;
  autograd::Var q_weight, q_bias, k_weight, k_bias, v_weight, v_bias;
  autograd::Var out_weight, out_bias;
  autograd::Var norm2_weight, norm2_bias;
  autograd::Var fc1_weight, fc1_bias, fc2_weight, fc2_bias;
};

class SiglipEncoder {
 public:
  SiglipEncoder(const SiglipConfig& config, uint64_t seed);
  const SiglipConfig& config() const { return config_; }

  // patches — (images * patches(), patch_dim) в порядке строк сетки; выход —
  // last_hidden_state после post_layernorm, (images * patches(), hidden).
  autograd::Var encode(const Tensor& patches, int64_t images) const;

  // Проектор над выходом encode: (images * mm_tokens_per_image, text_hidden).
  autograd::Var project(const autograd::Var& hidden, int64_t images) const;

  // encode + project: то, что get_image_features кладёт на места заглушек.
  autograd::Var forward(const Tensor& patches, int64_t images) const {
    return project(encode(patches, images), images);
  }

  // Параметры башни под именами SiglipVisionModel без приставки
  // (embeddings.patch_embedding.weight,
  // encoder.layers.N.self_attn.q_proj.weight, post_layernorm.weight, ...) и
  // проектора (mm_input_projection_weight, mm_soft_emb_norm.weight; у
  // PaliGemma — linear.weight и linear.bias).
  std::vector<VisionParameter> tower_parameters();
  std::vector<VisionParameter> projector_parameters();

 private:
  SiglipConfig config_;
  autograd::Var patch_weight_, patch_bias_;  // (C*P*P, E), (E)
  autograd::Var position_;                   // (patches, E)
  std::vector<SiglipLayer> layers_;
  autograd::Var post_weight_, post_bias_;
  autograd::Var projection_;  // (E, text_hidden), без смещения
  autograd::Var projection_bias_;  // только у линейного проектора
  autograd::Var soft_norm_;  // (E): RMSNorm по (1 + вес)
};

// Изображение (3, image_size, image_size) со значениями 0..255, уже нужного
// размера, — в патчи: умножение на 1/255, нормировка (x - mean) / std, нарезка
// строка за строкой, внутри патча (канал, строка, столбец). Растяжение до
// image_size (билинейное у Gemma3ImageProcessor) делает gemma3_prepare_image
// (nn/image_input.h); «pan and scan» мы не делаем.
Tensor siglip_patchify(const Tensor& pixels, const SiglipConfig& config);

// Номера позиций, где стоит токен-заглушка изображения (маска
// input_ids == image_token_id у get_placeholder_mask). Для батча — плоские
// номера в порядке «батч, позиция».
std::vector<int32_t> placeholder_positions(const std::vector<int32_t>& ids,
                                           int64_t token_id);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_SIGLIP_H_
