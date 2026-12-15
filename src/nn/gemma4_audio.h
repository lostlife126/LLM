// Звуковая башня Gemma 4: конформер в духе Universal Speech Model и проектор в
// ширину языковой модели.
//
// Источники (прочитаны): modeling_gemma4.py (Gemma4AudioModel,
// Gemma4AudioSubSampleConvProjection и его слой,
// Gemma4AudioRelPositionalEncoding, Gemma4AudioLayer, Gemma4AudioFeedForward,
// Gemma4AudioAttention, Gemma4AudioLightConv1d, Gemma4AudioCausalConv1d,
// Gemma4ClippableLinear, Gemma4MultimodalEmbedder,
// Gemma4Model.get_audio_features), configuration_gemma4.py (Gemma4AudioConfig).
// Не читались: извлечение признаков (как из звука получаются мел-кадры) и
// шаблон чата — башня принимает готовые мел-кадры (кадры, input_feat_size).
//
// Устройство. Две свёртки 3x3 шага 2 с одинаковым дополнением по одному с
// каждой стороны (у Gemma 3n время дополнялось только снизу), у каждой
// LayerNorm по каналам с весом и без свободного члена и ReLU; кадры-
// заполнители перед каждой свёрткой умножаются на нуль, маска прореживается
// каждым вторым. Потом матрица (частота/4 * каналы) -> hidden. Блок: полублок
// FFN (RMSNorm, 4x, SiLU, RMSNorm, вес 0.5 к остатку), локальное внимание
// (RMSNorm до и после, остаток), лёгкая свёртка (GLU, причинная depthwise-
// свёртка ядра 5), второй полублок FFN, ограничение значений, RMSNorm блока.
// В конце матрица со свободным членом hidden -> output_proj_dims. Все линейные
// слои конформера — Gemma4ClippableLinear: вход и выход ограничиваются
// обучаемыми буферами input/output_min/max.
//
// Внимание. Блоками по chunk_size запросов, ключи — окно [t - (left - 1), t +
// right], как у Gemma 3n, но позиция входит иначе: относительный сигнал
// (синусы и косинусы позиций context/2 ... 0) проходит через relative_k_proj
// и скалярно умножается на запрос; хитрость rel_shift у них сводится к
// «слот f окна берёт строку f сигнала, если она есть, иначе нуль». Оценки —
// мягкий предел cap * tanh(x / cap), закрытые — подставляются значением
// attention_invalid_logits_value, а не прибавкой. Мы считаем по запросам, а не
// по блокам (то же множество ключей и те же оценки), условие равнозначности
// проверяется в validate().
//
// Проектор (Gemma4MultimodalEmbedder): RMSNorm без веса и матрица в ширину
// текста (output_proj_dims -> text_hidden).

#ifndef LLM_NN_GEMMA4_AUDIO_H_
#define LLM_NN_GEMMA4_AUDIO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/tensor.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

// Описание башни: имена полей — Gemma4AudioConfig, умолчания — класса.
// text_hidden — ширина языковой модели.
struct Gemma4AudioConfig {
  int64_t hidden_size = 1024;
  int64_t num_hidden_layers = 12;
  int64_t num_attention_heads = 8;
  // Каналы двух свёрток. Мел-полос на кадр столько же, сколько каналов у
  // первой (так задана ширина входной матрицы: (c0 / 4) * c1).
  int64_t subsampling_conv_channels[2] = {128, 32};
  int64_t conv_kernel_size = 5;
  float residual_weight = 0.5f;
  int64_t attention_chunk_size = 12;
  int64_t attention_context_left = 13;
  int64_t attention_context_right = 0;
  float attention_logit_cap = 50.0f;
  float attention_invalid_logits_value = -1.0e9f;
  bool use_clipped_linears = true;
  float rms_norm_eps = 1e-6f;
  float gradient_clipping = 1e10f;
  int64_t output_proj_dims = 1536;
  int64_t text_hidden = 2560;

  int64_t head_dim() const { return hidden_size / num_attention_heads; }
  int64_t input_feat_size() const { return subsampling_conv_channels[0]; }
  int64_t max_past() const { return attention_context_left - 1; }
  // Длина окна контекста блока у них: chunk + past + future.
  int64_t context_size() const {
    return attention_chunk_size + max_past() + attention_context_right;
  }
  // Строк относительного сигнала.
  int64_t relative_rows() const { return context_size() / 2 + 1; }
  void validate() const;
};

class Gemma4AudioEncoder {
 public:
  Gemma4AudioEncoder(const Gemma4AudioConfig& config, uint64_t seed);
  const Gemma4AudioConfig& config() const { return config_; }

  // mel — (кадры, input_feat_size); invalid[t] != 0 — кадр заполнитель.
  // Выход — (кадров после свёрток, output_proj_dims) по всем кадрам (строки
  // заполнителей не обнуляются, как у них); out_invalid получает маску выхода
  // (true — заполнитель). Настоящие строки выбирает вызывающий (у них:
  // audio_features[mask]).
  autograd::Var encode(const Tensor& mel, const std::vector<char>& invalid,
                       std::vector<char>* out_invalid) const;

  // Признаки башни -> ширина языковой модели.
  autograd::Var embed(const autograd::Var& hidden) const;

  // Имена без приставок: audio_tower.* — tower_parameters, embed_audio.* —
  // embedder_parameters.
  std::vector<VisionParameter> tower_parameters();
  std::vector<VisionParameter> embedder_parameters();

 private:
  // Gemma4ClippableLinear: матрица (вход, выход) и четыре границы.
  struct Linear {
    autograd::Var weight;
    autograd::Var input_min, input_max, output_min, output_max;
  };
  struct FeedForward {
    Linear first, second;
    autograd::Var pre_norm, post_norm;
  };
  struct Block {
    FeedForward ff1, ff2;
    Linear q, k, v, post;
    autograd::Var relative_k, per_dim_scale;
    Linear linear_start, linear_end;
    autograd::Var depthwise, conv_pre_norm, conv_norm;
    autograd::Var norm_pre_attn, norm_post_attn, norm_out;
  };

  autograd::Var apply(const Linear& linear, const autograd::Var& x) const;
  autograd::Var feed_forward(const FeedForward& ff,
                             const autograd::Var& x) const;
  autograd::Var attention(const Block& block, const autograd::Var& x,
                          const std::vector<char>& invalid) const;

  Gemma4AudioConfig config_;
  autograd::Var conv_weight_[2];
  autograd::Var conv_norm_[2];
  autograd::Var input_proj_;
  std::vector<Block> blocks_;
  autograd::Var output_weight_, output_bias_;
  autograd::Var embedding_projection_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_GEMMA4_AUDIO_H_
