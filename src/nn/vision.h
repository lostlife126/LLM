// Зрительная башня Qwen2-VL.
//
// Источник: modeling_qwen2_vl.py (transformers, main), классы PatchEmbed,
// Qwen2VLVisionRotaryEmbedding, VisionAttention, Qwen2VLVisionBlock,
// PatchMerger, Qwen2VisionTransformerPretrainedModel; vision_utils.py
// (get_vision_position_ids, get_vision_cu_seqlens); configuration_qwen2_vl.py
// (Qwen2VLVisionConfig); image_processing_qwen2_vl.py (smart_resize, patchify).
// Всё это ПРОЧИТАНО.
//
// Устройство. Изображение режется на патчи patch_size x patch_size (и на
// temporal_patch_size кадров: у одной картинки кадр повторяется). Патч —
// строка из C * T * P * P значений, порядок осей (канал, время, строка,
// столбец); Conv3d с ядром и шагом, равными патчу, и без смещения — это то же
// самое, что умножение этой строки на матрицу, поэтому слой записан матрицей.
// Блок: LayerNorm (с eps 1e-6) → внимание без маски (qkv со смещением, поворот
// по двум осям, проекция) → LayerNorm → MLP (fc1, активация, fc2), обе ветви с
// остатком. Внимание идёт отдельно внутри каждого КАДРА (cu_seqlens режет по
// h * w, t кусков на изображение). Поворот осевой: половина головы вращается
// по строке сетки, половина — по столбцу (см. rope_tables). После блоков
// PatchMerger: LayerNorm, склейка spatial_merge_size^2 соседних патчей в одну
// строку, MLP с точным GELU в hidden_size языковой модели.
//
// Порядок патчей на входе и выходе — блоками слияния: сначала все патчи
// одного блока m x m, потом следующий блок по строке сетки (так их выдаёт
// patchify). Поэтому «склейка соседних» — это просто reshape (N, E) в
// (N / m^2, m^2 E).
//
// Башня считается через ленту (autograd) — это даёт градиент даром и проверку
// градиента в тестах; обучать её мы не заявляем.

#ifndef LLM_NN_VISION_H_
#define LLM_NN_VISION_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/random.h"
#include "core/tensor.h"

namespace llm {
namespace nn {

enum class VisionActivation {
  kQuickGelu,  // x * sigmoid(1.702 x): "quick_gelu", по умолчанию у Qwen2-VL
  kGelu,      // точный GELU: "gelu"
  kGeluTanh,  // "gelu_pytorch_tanh", "gelu_new", "gelu_fast"
};

struct VisionConfig {
  int64_t depth = 32;
  int64_t embed_dim = 1280;
  int64_t hidden_size = 3584;  // ширина языковой модели: выход слияния
  int64_t num_heads = 16;
  int64_t mlp_ratio = 4;  // int в config: int(embed_dim * mlp_ratio)
  int64_t in_channels = 3;
  int64_t patch_size = 14;
  int64_t temporal_patch_size = 2;
  int64_t spatial_merge_size = 2;
  // Основание поворота. В configuration_qwen2_vl.py у зрительной части своего
  // значения по умолчанию не видно (default_theta там задан только у текстовой
  // части, 1e6); 10000 — значение прежнего
  // VisionRotaryEmbedding(theta=10000.0), известное по памяти, а не по
  // прочитанному коду. Если в config.json оно есть
  // (rope_parameters.rope_theta), берётся оттуда.
  double rope_theta = 10000.0;
  VisionActivation activation = VisionActivation::kQuickGelu;

  int64_t head_dim() const { return embed_dim / num_heads; }
  int64_t mlp_hidden() const { return embed_dim * mlp_ratio; }
  // Значений в одном патче: C * T * P * P.
  int64_t patch_dim() const {
    return in_channels * temporal_patch_size * patch_size * patch_size;
  }
  void validate() const;
};

// Сетка одного изображения или видео: число кадров, строк и столбцов ПАТЧЕЙ
// (до слияния), как image_grid_thw у transformers.
struct VisionGrid {
  int64_t t = 1;
  int64_t h = 0;
  int64_t w = 0;
  int64_t patches() const { return t * h * w; }
};

struct VisionBlock {
  autograd::Var norm1_weight, norm1_bias;
  autograd::Var qkv_weight, qkv_bias;    // (E, 3E), (3E)
  autograd::Var proj_weight, proj_bias;  // (E, E), (E)
  autograd::Var norm2_weight, norm2_bias;
  autograd::Var fc1_weight, fc1_bias;  // (E, mlp), (mlp)
  autograd::Var fc2_weight, fc2_bias;  // (mlp, E), (E)
};

// Параметр башни под именем из файла HF (без приставки visual.) и форма, в
// которой он лежит у НАС; transpose — в файле матрица (выход, вход) и её надо
// транспонировать, flatten — у веса Conv3d (E, C, T, P, P) сначала сводится в
// (E, C*T*P*P), потом транспонируется.
struct VisionParameter {
  std::string name;
  autograd::Var* value = nullptr;
  bool transpose = false;
  bool flatten = false;
};

class VisionEncoder {
 public:
  VisionEncoder(const VisionConfig& config, uint64_t seed);

  const VisionConfig& config() const { return config_; }

  // patches — (N, patch_dim), N = сумма patches() по сеткам, в порядке
  // блоков слияния внутри кадра; результат — (N / m^2, hidden_size).
  autograd::Var forward(const Tensor& patches,
                        const std::vector<VisionGrid>& grids) const;

  // Все параметры под именами HF без приставки: patch_embed.proj.weight,
  // blocks.N.attn.qkv.weight, merger.mlp.0.weight и т. д.
  std::vector<VisionParameter> parameters();

  // Таблицы поворота для сеток: (N, head_dim) каждая. Открыты ради тестов.
  void rope_tables(const std::vector<VisionGrid>& grids, Tensor* cos,
                   Tensor* sin) const;

 private:
  autograd::Var activate(const autograd::Var& input) const;

  VisionConfig config_;
  autograd::Var patch_weight_;  // (C*T*P*P, E), без смещения
  std::vector<VisionBlock> blocks_;
  autograd::Var merger_norm_weight_, merger_norm_bias_;
  autograd::Var merger_fc1_weight_, merger_fc1_bias_;  // (m^2 E, m^2 E)
  autograd::Var merger_fc2_weight_, merger_fc2_bias_;  // (m^2 E, hidden)
};

// --- Подготовка изображения (image_processing_qwen2_vl.py) ---

// smart_resize: размеры, кратные factor, в пределах [min_pixels, max_pixels],
// с сохранением отношения сторон. Отказ при отношении сторон больше 200.
void smart_resize(int64_t height, int64_t width, int64_t factor,
                  int64_t min_pixels, int64_t max_pixels, int64_t* out_height,
                  int64_t* out_width);

// Изображение (3, H, W) со значениями 0..255 — ЦЕЛИКОМ УЖЕ нужного размера (H и
// W кратны patch_size * merge) — в патчи: умножение на 1/255, нормировка
// средним и разбросом CLIP, нарезка в порядке блоков слияния, кадр повторяется
// temporal_patch_size раз. Растяжение до нужного размера (бикубическое у них)
// мы не делаем: у проекта нет ни декодера картинок, ни ресайзера, и подменять
// его похожим значило бы выдать приближение за их обработку.
Tensor patchify_image(const Tensor& pixels, const VisionConfig& config,
                      VisionGrid* grid);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_VISION_H_
