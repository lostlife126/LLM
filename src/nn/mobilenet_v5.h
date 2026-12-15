// Зрительная башня Gemma 3n: MobileNetV5 (энкодерный вариант
// mobilenetv5_300m_enc из timm) и проектор мягких токенов в ширину языковой
// модели.
//
// Источники (прочитаны): timm/models/mobilenetv5.py (MobileNetV5Encoder,
// MobileNetV5MultiScaleFusionAdapter, _gen_mobilenet_v5),
// _efficientnet_builder.py (разбор строк «uir_r1_a5_k5_s2_e6_c640»,
// EfficientNetBuilder), _efficientnet_blocks.py (EdgeResidual,
// UniversalInvertedResidual, MobileAttention), layers/attention2d.py
// (MultiQueryAttention2d), layers/norm.py и norm_act.py (RmsNorm2d,
// RmsNormAct2d), fast_norm.py (rms_norm2d), layer_scale.py, padding.py и
// conv2d_same.py («same»-дополнение), helpers.py (make_divisible);
// modeling_gemma3n.py (get_image_features, Gemma3nMultimodalEmbedder).
//
// Устройство. Пиксели (3, H, W) в [0, 1] (среднее 0, разброс 1: никакой
// нормировки), свёртка 3x3 шага 2 с СВОБОДНЫМ ЧЛЕНОМ, RMSNorm по каналам (вес —
// множитель, eps 1e-6), GELU (tanh). Дальше четыре стека блоков трёх видов:
//   er  — EdgeResidual: свёртка kxk (плотная) шагом s в mid = make_divisible(in
//         * e), норма + GELU, 1x1 в out, норма без активации; остаток, если in
//         = out и s = 1;
//   uir — UniversalInvertedResidual: необязательная depthwise «a» перед
//         расширением (норма без активации), 1x1 в mid (норма + GELU),
//         depthwise «k» шагом s (норма + GELU), 1x1 в out (норма), LayerScale
//         (гамма 1e-5 в начале), остаток;
//   mqa — MobileAttention: RmsNorm2d, потом MultiQueryAttention2d (запросы —
//         h голов по key_dim из 1x1, ключ и значение — ОДНА голова из 1x1; при
//         kv_stride 2 им предшествуют depthwise 3x3 шагом 2 и RmsNorm2d),
//         масштаб key_dim^-0.5, выход h * key_dim -> out через 1x1, LayerScale,
//         остаток.
// Все свёртки — «same» из TensorFlow: полное дополнение max((ceil(n / s) - 1) *
// s + k - n, 0), слева его половина (целая), справа остаток; при чётном
// входе и шаге 2 это (0, 1), а не симметрично.
// MSFA: выходы двух последних стеков (разрешение второго меньше): ближайшим
// соседом до разрешения первого, склейка по каналам, 1x1 расширение (x2, норма
// + GELU), 1x1 в 2048 (норма), усреднение окнами до msfa_resolution (если
// делится нацело), RmsNorm2d. Результат (res * res, 2048) умножается на
// корень из 2048 и идёт в проектор Gemma3nMultimodalEmbedder.
//
// Свёртки записаны как «развернуть окрестности и умножить»: плотная — через
// выборку строк, depthwise — суммой по отводам ядра (иначе при 192x192 и 768
// каналах выборка заняла бы гигабайты).

#ifndef LLM_NN_MOBILENET_V5_H_
#define LLM_NN_MOBILENET_V5_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/tensor.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

struct MobileNetV5Block {
  enum Kind { kEdgeResidual, kInvertedResidual, kAttention };
  Kind kind = kEdgeResidual;
  int64_t out_channels = 0;
  int64_t stride = 1;
  float exp_ratio = 1.0f;
  // er: exp_kernel; uir: start_kernel (0 — нет), mid_kernel (0 — нет),
  // end_kernel (0 — нет); mqa: dw_kernel (для ключей и значений).
  int64_t exp_kernel = 3;
  int64_t start_kernel = 0;
  int64_t mid_kernel = 3;
  int64_t end_kernel = 0;
  // mqa.
  int64_t heads = 8;
  int64_t key_dim = 64;
  int64_t kv_stride = 1;
};

struct MobileNetV5Config {
  int64_t image_size = 768;
  int64_t in_channels = 3;
  int64_t stem_channels = 64;
  std::vector<std::vector<MobileNetV5Block>> stages;
  // Номера стеков, чьи выходы идут в MSFA (в порядке убывания разрешения).
  std::vector<int> msfa_stages = {2, 3};
  int64_t msfa_channels = 2048;
  float msfa_expansion = 2.0f;
  int64_t msfa_resolution = 16;
  float layer_scale_init = 1e-5f;
  float norm_eps = 1e-6f;
  // Gemma3nMultimodalEmbedder.
  int64_t text_hidden = 2048;
  int64_t vocab_size = 128;
  int64_t vocab_offset = 262144;
  float embedder_eps = 1e-6f;

  // mobilenetv5_300m_enc: четыре стека из прочитанного списка arch_def.
  static MobileNetV5Config gemma3n_300m();
  // Одна строка списка («uir_r1_a5_k5_s2_e6_c640»,
  // «mqa_r1_k3_h12_v2_s1_d64_c640», «er_r1_k3_s2_e4_c128») -> блок; повторы r
  // раскладываются в вызывающем.
  static std::vector<MobileNetV5Block> parse_block(const std::string& text);
  void validate() const;
};

// timm round_channels(multiplier = 1.0): make_divisible(v, 8, round_limit 0.9).
int64_t mobilenet_round_channels(double value);

class MobileNetV5Encoder {
 public:
  MobileNetV5Encoder(const MobileNetV5Config& config, uint64_t seed);
  const MobileNetV5Config& config() const { return config_; }

  // pixels — (3, H, W), H = W = image_size, значения 0..1 (рескейл 1/255 —
  // забота вызывающего). Возвращает (res * res, msfa_channels): то, что
  // MobileNetV5Encoder.forward отдаёт после MSFA, строки в порядке «строка за
  // строкой».
  autograd::Var encode(const Tensor& pixels) const;

  // Мягкие токены в ширину языковой модели: умножение на корень из
  // msfa_channels, мягкая норма, проекция, норма без веса.
  autograd::Var embed_soft(const autograd::Var& hidden) const;
  autograd::Var embed_hard(const std::vector<int32_t>& ids) const;

  // Имена как в timm (без приставки vision_tower.timm_model.) и проектора
  // (без приставки embed_vision.).
  std::vector<VisionParameter> tower_parameters();
  std::vector<VisionParameter> embedder_parameters();

  // Число параметров башни (без проектора).
  int64_t tower_parameter_count();

 private:
  struct ConvNorm {
    autograd::Var weight;  // (k * k * cin, cout) плотная; (k * k, c) depthwise
    autograd::Var bias;  // только у stem
    autograd::Var norm;  // вес RmsNorm2d
    int64_t kernel = 1;
    bool depthwise = false;
  };
  struct Block {
    MobileNetV5Block spec;
    int64_t in_channels = 0;
    ConvNorm exp, pwl;  // er: conv_exp+bn1, conv_pwl+bn2
    ConvNorm dw_start, pw_exp, dw_mid, pw_proj, dw_end;  // uir
    autograd::Var gamma;                                 // layer_scale.gamma
    autograd::Var attn_norm;                             // mqa: norm
    autograd::Var query, key_down, key_down_norm, key, value_down,
        value_down_norm, value, output;
  };

  autograd::Var run_block(const Block& b, const autograd::Var& x, int64_t* h,
                          int64_t* w) const;

  MobileNetV5Config config_;
  ConvNorm stem_;
  std::vector<std::vector<Block>> stages_;
  ConvNorm msfa_exp_, msfa_proj_;
  autograd::Var msfa_norm_;
  autograd::Var embedding_, hard_norm_, soft_norm_, projection_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_MOBILENET_V5_H_
