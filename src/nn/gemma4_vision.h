// Зрительная башня Gemma 4 и проектор в ширину языковой модели.
//
// Источники (прочитаны): modeling_gemma4.py (Gemma4VisionModel,
// Gemma4VisionPatchEmbedder, Gemma4VisionEncoder, Gemma4VisionEncoderLayer,
// Gemma4VisionAttention, Gemma4VisionMLP, Gemma4VisionRotaryEmbedding,
// apply_multidimensional_rope, Gemma4VisionPooler, Gemma4ClippableLinear,
// Gemma4MultimodalEmbedder), configuration_gemma4.py (Gemma4VisionConfig).
// Не читались: процессор изображений (как из картинки получаются патчи и их
// позиции) и шаблон чата — башня принимает уже готовые патчи.
//
// Устройство. Вход — патчи patch_size x patch_size, каждый — строка из
// 3 * patch_size^2 значений в [0, 1] и своя пара позиций (x, y) на сетке;
// заполнители (padding) помечены позицией (-1, -1). Патч переводится в
// 2 * (значение - 0.5), проецируется матрицей без свободного члена и получает
// сумму двух строк таблицы позиций: по x из первой половины, по y из второй.
// Блок энкодера — тот же сэндвич Gemma (четыре RMSNorm, нормировка запроса и
// ключа с весом, значения без веса, GeGLU, оценки без масштаба), внимание
// двунаправленное по всем настоящим патчам, голов ключей может быть меньше
// голов запросов. Поворот двумерный осевой: первая половина головы вращается по
// x, вторая — по y, каждая как обычный rotate_half с частотами
// theta^(-2j / (head_dim / 2)). После блоков пулер усредняет патчи по ячейкам
// k x k (k = pooling_kernel_size) и умножает на sqrt(hidden_size); если задано
// standardize, потом (x - std_bias) * std_scale. Проектор
// (Gemma4MultimodalEmbedder): RMSNorm без веса и матрица в ширину текста.
//
// Заполнители. У них патчи-заполнители проходят энкодер, но как ключи
// замаскированы, а в пулере их строки обнулены; значит, на настоящие патчи
// они не влияют, и мы их просто не считаем (проверено эталоном, который
// заполнители проносит насквозь).
//
// Gemma4ClippableLinear (use_clipped_linears): перед матрицей вход, после неё
// выход ограничиваются по модулю обучаемыми буферами input_min/max,
// output_min/max (у выпущенных весов они конечны, по умолчанию -inf / +inf).

#ifndef LLM_NN_GEMMA4_VISION_H_
#define LLM_NN_GEMMA4_VISION_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/tensor.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

// Описание башни: имена полей — Gemma4VisionConfig, умолчания — класса.
// text_hidden — ширина языковой модели (в config.json лежит у text_config).
struct Gemma4VisionConfig {
  int64_t hidden_size = 768;
  int64_t intermediate_size = 3072;
  int64_t num_hidden_layers = 16;
  int64_t num_attention_heads = 12;
  int64_t num_key_value_heads = 12;
  int64_t head_dim = 64;
  float rms_norm_eps = 1e-6f;
  // rope_parameters["rope_theta"]; тип только "axial".
  float rope_theta = 100.0f;
  int64_t pooling_kernel_size = 3;
  int64_t patch_size = 16;
  // Строк в каждой из двух таблиц позиций (по x и по y).
  int64_t position_embedding_size = 10 * 1024;
  bool use_clipped_linears = false;
  bool standardize = false;
  int64_t text_hidden = 2560;

  int64_t patch_dim() const { return 3 * patch_size * patch_size; }
  void validate() const;
};

class Gemma4VisionEncoder {
 public:
  Gemma4VisionEncoder(const Gemma4VisionConfig& config, uint64_t seed);
  const Gemma4VisionConfig& config() const { return config_; }

  // patches — (N, patch_dim) в [0, 1]; positions — 2 * N чисел (x, y) по
  // патчам, (-1, -1) у заполнителей. N делится на k^2 (k = pooling_kernel_size)
  // — это выход пулера. Возвращает (число настоящих ячеек, hidden_size) — у
  // них «mask = есть ли в ячейке настоящий патч» и строки без него
  // выброшены; cells (необязательный) получает номера оставшихся ячеек.
  autograd::Var encode(const Tensor& patches,
                       const std::vector<int32_t>& positions,
                       std::vector<int64_t>* cells = nullptr) const;

  // Видео (get_video_features): кадры кодируются каждый как отдельная картинка
  // (у них кадры всех роликов лежат подряд по оси кадров), строки признаков
  // склеиваются в порядке кадров; frame_counts получает число строк каждого
  // кадра. Каждый кадр — (patches, positions) в смысле encode.
  autograd::Var encode_frames(
      const std::vector<Tensor>& patches,
      const std::vector<std::vector<int32_t>>& positions,
      std::vector<int64_t>* frame_counts = nullptr) const;

  // Мягкие признаки башни -> ширина языковой модели.
  autograd::Var embed(const autograd::Var& hidden) const;

  // Имена без приставок: vision_tower.* — tower_parameters, embed_vision.* —
  // embedder_parameters.
  std::vector<VisionParameter> tower_parameters();
  std::vector<VisionParameter> embedder_parameters();

 private:
  // Gemma4ClippableLinear: матрица (вход, выход) и четыре границы (по одному
  // числу в тензоре формы (1)); границы заводятся только при
  // use_clipped_linears.
  struct Linear {
    autograd::Var weight;
    autograd::Var input_min, input_max, output_min, output_max;
  };
  struct Block {
    Linear q, k, v, o, gate, up, down;
    autograd::Var q_norm, k_norm;
    autograd::Var input_norm, post_attention_norm, pre_feedforward_norm,
        post_feedforward_norm;
  };

  autograd::Var apply(const Linear& linear, const autograd::Var& x) const;

  Gemma4VisionConfig config_;
  autograd::Var input_proj_;
  autograd::Var position_table_;  // (2 * position_embedding_size, hidden)
  std::vector<Block> blocks_;
  autograd::Var std_bias_, std_scale_;
  autograd::Var embedding_projection_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_GEMMA4_VISION_H_
