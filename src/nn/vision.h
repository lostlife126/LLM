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
  kSilu,      // "silu", по умолчанию у Qwen2.5-VL
};

// Чья башня. Qwen2-VL: LayerNorm со смещением, MLP fc1-активация-fc2, внимание
// везде по кадрам. Qwen2.5-VL (Qwen2_5_VisionTransformerPretrainedModel):
// RMSNorm, MLP gate/up/down со смещениями и активацией на вентиле, внимание
// ОКНАМИ во всех блоках, кроме перечисленных в fullatt_blocks, где оно по
// кадрам. Qwen3-VL (Qwen3VLVisionModel): как Qwen2-VL (LayerNorm,
// fc1-активация- fc2, внимание по кадрам), но патч-эмбеддинг со смещением, к
// нему прибавляется обучаемая таблица позиций, билинейно растянутая на сетку
// изображения, и из блоков с номерами deepstack_indexes снимаются
// ДОПОЛНИТЕЛЬНЫЕ признаки (DeepStack), которые модель прибавляет к скрытому
// состоянию первых слоёв.
enum class VisionFamily { kQwen2Vl, kQwen25Vl, kQwen3Vl };

struct VisionConfig {
  VisionFamily family = VisionFamily::kQwen2Vl;
  int64_t depth = 32;
  // Ширина башни. У Qwen2.5-VL это hidden_size из vision_config, а ширина
  // языковой модели — out_hidden_size (она же hidden_size здесь).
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
  // Только Qwen2.5-VL: ширина SwiGLU (intermediate_size), размер окна в
  // пикселях (window_size) и номера блоков с вниманием по кадру
  // (fullatt_block_indexes).
  int64_t intermediate_size = 3420;
  int64_t window_size = 112;
  std::vector<int64_t> fullatt_blocks = {7, 15, 23, 31};
  // Только Qwen3-VL: intermediate_size (ширина fc1; общая с Qwen2.5-VL),
  // размер обучаемой таблицы позиций (квадратная сетка со стороной
  // sqrt(num_position_embeddings)) и блоки, с которых снимается DeepStack.
  int64_t num_position_embeddings = 2304;
  std::vector<int64_t> deepstack_indexes = {8, 16, 24};
  // Нормировка пикселей. По умолчанию CLIP (OPENAI_CLIP_MEAN/STD из
  // utils/constants.py, прочитано); у Qwen3-VL значения лежат в
  // preprocessor_config.json, которого мы не читали, — их задаёт вызывающий.
  std::vector<float> image_mean = {0.48145466f, 0.4578275f, 0.40821073f};
  std::vector<float> image_std = {0.26862954f, 0.26130258f, 0.27577711f};

  int64_t head_dim() const { return embed_dim / num_heads; }
  int64_t mlp_hidden() const {
    return family == VisionFamily::kQwen2Vl ? embed_dim * mlp_ratio
                                            : intermediate_size;
  }
  // Сторона окна в блоках слияния: window_size // merge // patch.
  int64_t window_blocks() const {
    return window_size / spatial_merge_size / patch_size;
  }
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
  // Qwen2.5-VL вместо fc1/fc2: down(act(gate(x)) * up(x)), все со смещением.
  autograd::Var gate_weight, gate_bias;  // (E, mlp), (mlp)
  autograd::Var up_weight, up_bias;      // (E, mlp), (mlp)
  autograd::Var down_weight, down_bias;  // (mlp, E), (E)
};

// Слияние: LayerNorm, склейка, fc1, точный GELU, fc2. Основное у всех семейств,
// у Qwen3-VL ещё по одному на уровень DeepStack — с нормировкой уже ПОСЛЕ
// склейки (use_postshuffle_norm), то есть по m^2 E значений.
struct VisionMerger {
  autograd::Var norm_weight, norm_bias;
  autograd::Var fc1_weight, fc1_bias;  // (m^2 E, m^2 E)
  autograd::Var fc2_weight, fc2_bias;  // (m^2 E, hidden)
};

// Растяжение обучаемой квадратной таблицы позиций (side x side) на сетки
// (get_vision_interpolation_indices_and_weights, билинейно, align_corners):
// для каждого патча в порядке блоков слияния четыре строки таблицы и их веса.
// indices — по четыре на патч (индекс строки таблицы), weights — по четыре.
// Кадры видео повторяют одну и ту же раскладку.
void vision_position_interpolation(const std::vector<VisionGrid>& grids,
                                   int64_t side, int64_t merge_size,
                                   std::vector<int32_t>* indices,
                                   std::vector<float>* weights);

// Окна внимания Qwen2.5-VL (get_vision_window_index из vision_utils.py).
// index — перестановка БЛОКОВ СЛИЯНИЯ: новый j-й блок — старый index[j]; окна
// идут подряд, внутри окна блоки по строкам. cu_tokens — границы окон В ПАТЧАХ
// (блок слияния = spatial_merge_size^2 патчей), без повторов: пустые окна у
// края картинки, дающие нулевую длину, отброшены (unique_consecutive).
// Каждое изображение и каждый кадр режутся окнами сами по себе.
void vision_window_index(const std::vector<VisionGrid>& grids,
                         int64_t merge_size, int64_t window_blocks,
                         std::vector<int64_t>* index,
                         std::vector<int64_t>* cu_tokens);

// Параметр башни под именем из файла HF (без приставки visual.) и форма, в
// которой он лежит у НАС; transpose — в файле матрица (выход, вход) и её надо
// транспонировать, flatten — у веса Conv3d (E, C, T, P, P) сначала сводится в
// (E, C*T*P*P), потом транспонируется.
struct VisionParameter {
  std::string name;
  autograd::Var* value = nullptr;
  bool transpose = false;
  bool flatten = false;
  // Ранг тензора файла, который сводится в матрицу (flatten): у Conv3d Qwen —
  // пять осей, у Conv2d SigLIP — четыре.
  int source_rank = 5;
  // Ядро свёртки (Cout, Cin, kh, kw), развёрнутое в матрицу (kh * kw * Cin,
  // Cout) с порядком строки (ky, kx, канал): так её умножает im2col
  // (nn/deepseek_vl.h).
  bool conv_taps = false;
  // Тензор файла (…, last) сводится в матрицу (numel / last, last): абсолютная
  // позиция SAM (1, g, g, E) в (g * g, E).
  bool merge_leading = false;
  // Ядро depthwise-свёртки (C, 1, kh, kw) сводится в (kh * kw, C) с порядком
  // строки (ky, kx): так его умножает сумма по отводам (nn/mobilenet_v5.h).
  bool depthwise_taps = false;
};

class VisionEncoder {
 public:
  VisionEncoder(const VisionConfig& config, uint64_t seed);

  const VisionConfig& config() const { return config_; }

  // patches — (N, patch_dim), N = сумма patches() по сеткам, в порядке
  // блоков слияния внутри кадра; результат — (N / m^2, hidden_size).
  // deepstack (необязательный) получает признаки DeepStack Qwen3-VL — по одному
  // (N / m^2, hidden_size) на номер из deepstack_indexes; у других семейств
  // остаётся пустым.
  autograd::Var forward(const Tensor& patches,
                        const std::vector<VisionGrid>& grids,
                        std::vector<autograd::Var>* deepstack = nullptr) const;

  // Все параметры под именами HF без приставки: patch_embed.proj.weight,
  // blocks.N.attn.qkv.weight, merger.mlp.0.weight и т. д.
  std::vector<VisionParameter> parameters();

  // Таблицы поворота для сеток: (N, head_dim) каждая. Открыты ради тестов.
  void rope_tables(const std::vector<VisionGrid>& grids, Tensor* cos,
                   Tensor* sin) const;

 private:
  autograd::Var activate(const autograd::Var& input) const;

  VisionConfig config_;
  autograd::Var patch_weight_;  // (C*T*P*P, E)
  autograd::Var patch_bias_;    // только Qwen3-VL
  autograd::Var pos_embed_;  // только Qwen3-VL: (num_position_embeddings, E)
  std::vector<VisionBlock> blocks_;
  VisionMerger merger_;
  std::vector<VisionMerger> deepstack_mergers_;  // только Qwen3-VL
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
// temporal_patch_size раз. Растяжение до нужного размера (бикубическое, по
// smart_resize) вместе с этой нарезкой делает qwen_vl_prepare_image
// (nn/image_input.h).
Tensor patchify_image(const Tensor& pixels, const VisionConfig& config,
                      VisionGrid* grid);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_VISION_H_
