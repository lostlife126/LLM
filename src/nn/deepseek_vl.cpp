#include "nn/deepseek_vl.h"

#include <algorithm>
#include <cmath>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"

namespace llm {
namespace nn {

namespace {

using autograd::Var;

Var make_weight(const Shape& shape, Rng* rng, const char* name) {
  Tensor t = Tensor::uninitialized(shape);
  for (int64_t i = 0; i < t.numel(); ++i) {
    t.data()[i] = rng->normal(0.0f, 0.02f);
  }
  return Var::leaf(t, true, name);
}
Var make_zeros(int64_t n, const char* name) {
  return Var::leaf(Tensor::zeros(Shape({n})), true, name);
}
Var make_ones(int64_t n, const char* name) {
  Tensor t = Tensor::zeros(Shape({n}));
  for (int64_t i = 0; i < n; ++i) t.data()[i] = 1.0f;
  return Var::leaf(t, true, name);
}
Var affine(const Var& x, const Var& w, const Var& b) {
  return autograd::add(autograd::matmul(x, w), b);
}

// Свёртка как «развернуть окрестности и умножить»: x — строки (h * w, c) в
// порядке «строка за строкой», weight — (k * k * c, cout) с порядком (ky, kx,
// канал). Нулевое дополнение — отдельная строка из нулей, на которую
// указывают отводы за краем.
Var conv_rows(const Var& x, int64_t h, int64_t w, const Var& weight, int64_t k,
              int64_t stride, int64_t pad, int64_t* out_h, int64_t* out_w) {
  const int64_t c = x.shape().dim(1);
  *out_h = (h + 2 * pad - k) / stride + 1;
  *out_w = (w + 2 * pad - k) / stride + 1;
  LLM_CHECK_MSG(weight.shape().dim(0) == k * k * c,
                "ядро " << weight.shape() << " не подходит к " << c
                        << " каналам и окну " << k);
  const Var padded =
      autograd::cat({x, Var::constant(Tensor::zeros(Shape({1, c})))}, 0);
  std::vector<int32_t> indices;
  indices.reserve(static_cast<std::size_t>(*out_h * *out_w * k * k));
  for (int64_t oy = 0; oy < *out_h; ++oy) {
    for (int64_t ox = 0; ox < *out_w; ++ox) {
      for (int64_t ky = 0; ky < k; ++ky) {
        for (int64_t kx = 0; kx < k; ++kx) {
          const int64_t iy = oy * stride - pad + ky;
          const int64_t ix = ox * stride - pad + kx;
          indices.push_back(static_cast<int32_t>(
              (iy >= 0 && iy < h && ix >= 0 && ix < w) ? iy * w + ix : h * w));
        }
      }
    }
  }
  const Var gathered = autograd::reshape(autograd::take_rows(padded, indices),
                                         Shape({*out_h * *out_w, k * k * c}));
  return autograd::matmul(gathered, weight);
}

// Билинейное растяжение сетки (g, g) до (out, out) как F.interpolate(mode=
// "bilinear", align_corners=False): src = max((o + 0.5) * g / out - 0.5, 0),
// два отвода floor и min(floor + 1, g - 1).
Var resize_bilinear(const Var& x, int64_t g, int64_t out) {
  struct Axis {
    int32_t low[2];
    float weight[2];
  };
  std::vector<Axis> axes(static_cast<std::size_t>(out));
  const float scale = static_cast<float>(g) / static_cast<float>(out);
  for (int64_t o = 0; o < out; ++o) {
    float src = (static_cast<float>(o) + 0.5f) * scale - 0.5f;
    if (src < 0.0f) src = 0.0f;
    const int64_t i0 = static_cast<int64_t>(src);
    const int64_t i1 = i0 < g - 1 ? i0 + 1 : i0;
    const float l1 = src - static_cast<float>(i0);
    Axis a;
    a.low[0] = static_cast<int32_t>(i0);
    a.low[1] = static_cast<int32_t>(i1);
    a.weight[0] = 1.0f - l1;
    a.weight[1] = l1;
    axes[static_cast<std::size_t>(o)] = a;
  }
  Var result;
  for (int tap = 0; tap < 4; ++tap) {
    const int ty = tap / 2;
    const int tx = tap % 2;
    std::vector<int32_t> ids(static_cast<std::size_t>(out * out));
    Tensor w = Tensor::zeros(Shape({out * out, 1}));
    for (int64_t oy = 0; oy < out; ++oy) {
      for (int64_t ox = 0; ox < out; ++ox) {
        const Axis& ay = axes[static_cast<std::size_t>(oy)];
        const Axis& ax = axes[static_cast<std::size_t>(ox)];
        ids[static_cast<std::size_t>(oy * out + ox)] =
            static_cast<int32_t>(ay.low[ty] * g + ax.low[tx]);
        w.data()[oy * out + ox] = ay.weight[ty] * ax.weight[tx];
      }
    }
    const Var term =
        autograd::mul(autograd::take_rows(x, ids), Var::constant(w));
    result = tap == 0 ? term : autograd::add(result, term);
  }
  return result;
}

}  // namespace

void SamConfig::validate() const {
  LLM_CHECK_MSG(hidden_size >= 1 && output_channels >= 1 && num_layers >= 1 &&
                    num_heads >= 1 && channels >= 1 && image_size >= 1 &&
                    patch_size >= 1 && mlp_dim >= 1 && window_size >= 1,
                "размеры SAM должны быть положительными");
  LLM_CHECK_MSG(hidden_size % num_heads == 0,
                "hidden_size " << hidden_size << " не делится на число голов "
                               << num_heads);
  LLM_CHECK_MSG(image_size % patch_size == 0,
                "image_size " << image_size << " не делится на patch_size "
                              << patch_size);
  for (std::size_t i = 0; i < global_blocks.size(); ++i) {
    LLM_CHECK_MSG(global_blocks[i] >= 0 && global_blocks[i] < num_layers,
                  "global_attn_indexes: блок " << global_blocks[i] << " вне 0.."
                                               << num_layers);
  }
}

void DeepseekVlConfig::validate() const {
  siglip.validate();
  LLM_CHECK_MSG(siglip.mm_tokens_per_image == siglip.patches(),
                "у DeepSeek-VL нет пулинга: токенов столько же, сколько "
                "патчей ("
                    << siglip.patches() << "), а не "
                    << siglip.mm_tokens_per_image);
  if (hybrid) {
    sam.validate();
    LLM_CHECK_MSG(!sam.global_blocks.empty(),
                  "у гибридной версии нужен хотя бы один глобальный блок SAM");
    LLM_CHECK_MSG(siglip.text_hidden % 2 == 0,
                  "ширина текста " << siglip.text_hidden
                                   << " нечётна: выравниватель берёт половины");
    LLM_CHECK_MSG(high_res_mean.size() == 3 && high_res_std.size() == 3,
                  "нормировке SAM нужны три среднего и три разброса");
  }
}

DeepseekVlEncoder::DeepseekVlEncoder(const DeepseekVlConfig& config,
                                     uint64_t seed)
    : config_(config), siglip_(config.siglip, seed) {
  config_.validate();
  Rng rng(seed + 1);
  const int64_t e = config_.siglip.hidden_size;
  const int64_t t = config_.siglip.text_hidden;
  if (!config_.hybrid) {
    linear1_weight_ = make_weight(Shape({e, t}), &rng, "linear1.weight");
    linear1_bias_ = make_zeros(t, "linear1.bias");
    linear2_weight_ = make_weight(Shape({t, t}), &rng, "linear2.weight");
    linear2_bias_ = make_zeros(t, "linear2.bias");
    return;
  }
  const SamConfig& s = config_.sam;
  const int64_t high_in = s.output_channels * 4;
  vision_proj_weight_ = make_weight(Shape({e, t / 2}), &rng, "vision_proj");
  vision_proj_bias_ = make_zeros(t / 2, "vision_proj.bias");
  high_proj_weight_ =
      make_weight(Shape({high_in, t / 2}), &rng, "high_res_vision_proj");
  high_proj_bias_ = make_zeros(t / 2, "high_res_vision_proj.bias");
  proj_weight_ = make_weight(Shape({t, t}), &rng, "proj");
  proj_bias_ = make_zeros(t, "proj.bias");

  const int64_t sh = s.hidden_size;
  const int64_t d = sh / s.num_heads;
  sam_patch_weight_ =
      make_weight(Shape({s.patch_dim(), sh}), &rng, "sam.patch");
  sam_patch_bias_ = make_zeros(sh, "sam.patch.bias");
  sam_pos_ = make_weight(Shape({s.grid() * s.grid(), sh}), &rng, "sam.pos");
  for (int64_t i = 0; i < s.num_layers; ++i) {
    SamLayer l;
    const bool global =
        std::find(s.global_blocks.begin(), s.global_blocks.end(), i) !=
        s.global_blocks.end();
    const int64_t side = global ? s.grid() : s.window_size;
    l.norm1_weight = make_ones(sh, "sam.norm1.weight");
    l.norm1_bias = make_zeros(sh, "sam.norm1.bias");
    l.qkv_weight = make_weight(Shape({sh, 3 * sh}), &rng, "sam.qkv.weight");
    l.qkv_bias = make_zeros(3 * sh, "sam.qkv.bias");
    l.proj_weight = make_weight(Shape({sh, sh}), &rng, "sam.proj.weight");
    l.proj_bias = make_zeros(sh, "sam.proj.bias");
    l.rel_pos_h = make_weight(Shape({2 * side - 1, d}), &rng, "sam.rel_pos_h");
    l.rel_pos_w = make_weight(Shape({2 * side - 1, d}), &rng, "sam.rel_pos_w");
    l.norm2_weight = make_ones(sh, "sam.norm2.weight");
    l.norm2_bias = make_zeros(sh, "sam.norm2.bias");
    l.lin1_weight =
        make_weight(Shape({sh, s.mlp_dim}), &rng, "sam.lin1.weight");
    l.lin1_bias = make_zeros(s.mlp_dim, "sam.lin1.bias");
    l.lin2_weight =
        make_weight(Shape({s.mlp_dim, sh}), &rng, "sam.lin2.weight");
    l.lin2_bias = make_zeros(sh, "sam.lin2.bias");
    sam_layers_.push_back(l);
  }
  const auto make_neck = [&]() {
    SamNeck n;
    n.conv1 = make_weight(Shape({sh, s.output_channels}), &rng, "neck.conv1");
    n.norm1_weight = make_ones(s.output_channels, "neck.norm1.weight");
    n.norm1_bias = make_zeros(s.output_channels, "neck.norm1.bias");
    n.conv2 = make_weight(Shape({9 * s.output_channels, s.output_channels}),
                          &rng, "neck.conv2");
    n.norm2_weight = make_ones(s.output_channels, "neck.norm2.weight");
    n.norm2_bias = make_zeros(s.output_channels, "neck.norm2.bias");
    return n;
  };
  sam_neck_ = make_neck();
  high_res_neck_ = make_neck();
  proj_conv1_ =
      make_weight(Shape({9 * s.output_channels, 2 * s.output_channels}), &rng,
                  "proj.conv1");
  proj_conv2_ =
      make_weight(Shape({9 * 2 * s.output_channels, 4 * s.output_channels}),
                  &rng, "proj.conv2");
  // Нуль на старте, как nn.Parameter(torch.zeros(1)).
  alpha_ = Var::leaf(Tensor::zeros(Shape({1})), true, "alpha");
}

std::vector<VisionParameter> DeepseekVlEncoder::aligner_parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value, bool transpose) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    out.push_back(p);
  };
  if (!config_.hybrid) {
    add("aligner.linear1.weight", &linear1_weight_, true);
    add("aligner.linear1.bias", &linear1_bias_, false);
    add("aligner.linear2.weight", &linear2_weight_, true);
    add("aligner.linear2.bias", &linear2_bias_, false);
  } else {
    add("aligner.vision_proj.weight", &vision_proj_weight_, true);
    add("aligner.vision_proj.bias", &vision_proj_bias_, false);
    add("aligner.high_res_vision_proj.weight", &high_proj_weight_, true);
    add("aligner.high_res_vision_proj.bias", &high_proj_bias_, false);
    add("aligner.proj.weight", &proj_weight_, true);
    add("aligner.proj.bias", &proj_bias_, false);
  }
  return out;
}

std::vector<VisionParameter> DeepseekVlEncoder::high_res_parameters() {
  std::vector<VisionParameter> out;
  if (!config_.hybrid) {
    return out;
  }
  const auto add = [&](const std::string& name, Var* value,
                       bool transpose = false, bool flatten = false,
                       bool taps = false, bool merge = false, int rank = 5) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    p.flatten = flatten;
    p.conv_taps = taps;
    p.merge_leading = merge;
    p.source_rank = rank;
    out.push_back(p);
  };
  const std::string m = "high_res_vision_model.";
  add(m + "patch_embed.projection.weight", &sam_patch_weight_, true, true,
      false, false, 4);
  add(m + "patch_embed.projection.bias", &sam_patch_bias_);
  add(m + "pos_embed", &sam_pos_, false, false, false, true);
  for (std::size_t i = 0; i < sam_layers_.size(); ++i) {
    const std::string p = m + "layers." + std::to_string(i) + ".";
    SamLayer& l = sam_layers_[i];
    add(p + "layer_norm1.weight", &l.norm1_weight);
    add(p + "layer_norm1.bias", &l.norm1_bias);
    add(p + "attn.qkv.weight", &l.qkv_weight, true);
    add(p + "attn.qkv.bias", &l.qkv_bias);
    add(p + "attn.proj.weight", &l.proj_weight, true);
    add(p + "attn.proj.bias", &l.proj_bias);
    add(p + "attn.rel_pos_h", &l.rel_pos_h);
    add(p + "attn.rel_pos_w", &l.rel_pos_w);
    add(p + "layer_norm2.weight", &l.norm2_weight);
    add(p + "layer_norm2.bias", &l.norm2_bias);
    add(p + "mlp.lin1.weight", &l.lin1_weight, true);
    add(p + "mlp.lin1.bias", &l.lin1_bias);
    add(p + "mlp.lin2.weight", &l.lin2_weight, true);
    add(p + "mlp.lin2.bias", &l.lin2_bias);
  }
  const auto add_neck = [&](const std::string& p, SamNeck* n) {
    add(p + "conv1.weight", &n->conv1, false, false, true, false, 4);
    add(p + "layer_norm1.weight", &n->norm1_weight);
    add(p + "layer_norm1.bias", &n->norm1_bias);
    add(p + "conv2.weight", &n->conv2, false, false, true, false, 4);
    add(p + "layer_norm2.weight", &n->norm2_weight);
    add(p + "layer_norm2.bias", &n->norm2_bias);
  };
  add_neck(m + "neck.", &sam_neck_);
  add_neck("high_res_vision_neck.", &high_res_neck_);
  add("high_res_vision_proj.conv1.weight", &proj_conv1_, false, false, true,
      false, 4);
  add("high_res_vision_proj.conv2.weight", &proj_conv2_, false, false, true,
      false, 4);
  add("high_res_vision_alpha", &alpha_);
  return out;
}

Var DeepseekVlEncoder::sam_neck(const Var& x, const SamNeck& neck,
                                int64_t grid) const {
  const float eps = static_cast<float>(config_.sam.layer_norm_eps);
  int64_t oh = 0;
  int64_t ow = 0;
  Var y = conv_rows(x, grid, grid, neck.conv1, 1, 1, 0, &oh, &ow);
  // LayerNorm по каналам в каждой позиции (channels_first у них; у нас строки —
  // позиции, каналы — последняя ось).
  y = autograd::layer_norm(y, neck.norm1_weight, neck.norm1_bias, eps);
  y = conv_rows(y, grid, grid, neck.conv2, 3, 1, 1, &oh, &ow);
  return autograd::layer_norm(y, neck.norm2_weight, neck.norm2_bias, eps);
}

Var DeepseekVlEncoder::sam_proj(const Var& x, int64_t grid) const {
  const int64_t output_size = config_.siglip.grid();
  const int64_t big = 4 * output_size;
  const Var scaled = resize_bilinear(x, grid, big);
  int64_t oh = 0;
  int64_t ow = 0;
  const Var first = conv_rows(scaled, big, big, proj_conv1_, 3, 2, 1, &oh, &ow);
  int64_t oh2 = 0;
  int64_t ow2 = 0;
  const Var second = conv_rows(first, oh, ow, proj_conv2_, 3, 2, 1, &oh2, &ow2);
  LLM_CHECK_MSG(oh2 == output_size && ow2 == output_size,
                "сетка после проектора SAM " << oh2 << "x" << ow2 << ", ждали "
                                             << output_size);
  return second;
}

void DeepseekVlEncoder::sam_encode(const Tensor& patches, int64_t images,
                                   Var* neck_out, Var* global_out) const {
  const SamConfig& s = config_.sam;
  const int64_t g = s.grid();
  const int64_t n = g * g;
  const int64_t e = s.hidden_size;
  const int64_t heads = s.num_heads;
  const int64_t d = e / heads;
  LLM_CHECK_MSG(images >= 1 && patches.rank() == 2 &&
                    patches.dim(0) == images * n &&
                    patches.dim(1) == s.patch_dim(),
                "патчи SAM " << patches.shape() << ", ждали (" << images * n
                             << ", " << s.patch_dim() << ")");
  const float eps = static_cast<float>(s.layer_norm_eps);
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));

  std::vector<Var> neck_parts;
  std::vector<Var> global_parts;
  for (int64_t image = 0; image < images; ++image) {
    Tensor mine = Tensor::uninitialized(Shape({n, s.patch_dim()}));
    std::copy(patches.data() + image * n * s.patch_dim(),
              patches.data() + (image + 1) * n * s.patch_dim(), mine.data());
    Var x = affine(Var::constant(mine), sam_patch_weight_, sam_patch_bias_);
    x = autograd::add(x, sam_pos_);
    Var captured;
    for (std::size_t li = 0; li < sam_layers_.size(); ++li) {
      const SamLayer& l = sam_layers_[li];
      const bool global =
          std::find(s.global_blocks.begin(), s.global_blocks.end(),
                    static_cast<int64_t>(li)) != s.global_blocks.end();
      const int64_t side = global ? g : s.window_size;
      const Var normed =
          autograd::layer_norm(x, l.norm1_weight, l.norm1_bias, eps);

      // Окна: порядок (строка окон, столбец окон), внутри окна построчно;
      // за краем сетки — строка нулей ПОСЛЕ нормировки (F.pad после
      // layer_norm1), и она участвует в ключах окна.
      std::vector<std::vector<int32_t>> windows;
      int64_t padded_side = g;
      if (global) {
        std::vector<int32_t> all(static_cast<std::size_t>(n));
        for (int64_t i = 0; i < n; ++i)
          all[static_cast<std::size_t>(i)] = static_cast<int32_t>(i);
        windows.push_back(all);
      } else {
        padded_side = ((g + side - 1) / side) * side;
        for (int64_t wy = 0; wy < padded_side / side; ++wy) {
          for (int64_t wx = 0; wx < padded_side / side; ++wx) {
            std::vector<int32_t> rows;
            for (int64_t y = 0; y < side; ++y) {
              for (int64_t xx = 0; xx < side; ++xx) {
                const int64_t gy = wy * side + y;
                const int64_t gx = wx * side + xx;
                rows.push_back(
                    static_cast<int32_t>((gy < g && gx < g) ? gy * g + gx : n));
              }
            }
            windows.push_back(rows);
          }
        }
      }
      const Var with_zero = autograd::cat(
          {normed, Var::constant(Tensor::zeros(Shape({1, e})))}, 0);

      std::vector<Var> window_outputs;
      for (std::size_t w = 0; w < windows.size(); ++w) {
        const Var tokens = autograd::take_rows(with_zero, windows[w]);
        const int64_t count = side * side;
        const Var qkv =
            autograd::reshape(affine(tokens, l.qkv_weight, l.qkv_bias),
                              Shape({count, 3, heads, d}));
        const auto part = [&](int64_t k) {
          return autograd::permute(
              autograd::reshape(autograd::slice(qkv, 1, k, 1),
                                Shape({count, heads, d})),
              {1, 0, 2});  // (heads, count, d)
        };
        const Var q = part(0);
        const Var k = part(1);
        const Var v = part(2);
        Var scores = autograd::matmul(autograd::mul_scalar(q, scale),
                                      autograd::transpose(k, 1, 2));
        {
          // Разложенные относительные позиции: rel_h[b, hq, wq, kh] = q . Rh[hq
          // - kh + side - 1], rel_w[b, hq, wq, kw] = q . Rw[wq - kw + side -
          // 1]; слагаемое оценки (hq, wq) -> (kh, kw) — rel_h[..., kh] +
          // rel_w[..., kw]. q здесь НЕ умножена на масштаб.
          std::vector<int32_t> table(static_cast<std::size_t>(side * side));
          for (int64_t a = 0; a < side; ++a)
            for (int64_t b = 0; b < side; ++b)
              table[static_cast<std::size_t>(a * side + b)] =
                  static_cast<int32_t>(a - b + side - 1);
          const Var rh = autograd::reshape(
              autograd::take_rows(l.rel_pos_h, table), Shape({side, side, d}));
          const Var rw = autograd::reshape(
              autograd::take_rows(l.rel_pos_w, table), Shape({side, side, d}));
          const Var q_grid =
              autograd::reshape(q, Shape({heads, side, side, d}));
          std::vector<Var>
              by_h;  // для каждой строки запроса hq: (heads, wq, kh)
          for (int64_t hq = 0; hq < side; ++hq) {
            const Var rows = autograd::reshape(
                autograd::slice(q_grid, 1, hq, 1), Shape({heads, side, d}));
            const Var table_h = autograd::transpose(
                autograd::reshape(autograd::slice(rh, 0, hq, 1),
                                  Shape({side, d})),
                0, 1);  // (d, kh)
            by_h.push_back(autograd::reshape(autograd::matmul(rows, table_h),
                                             Shape({heads, 1, side, side})));
          }
          const Var rel_h = autograd::cat(by_h, 1);  // (heads, hq, wq, kh)
          std::vector<Var> by_w;
          for (int64_t wq = 0; wq < side; ++wq) {
            const Var cols = autograd::reshape(
                autograd::slice(q_grid, 2, wq, 1), Shape({heads, side, d}));
            const Var table_w = autograd::transpose(
                autograd::reshape(autograd::slice(rw, 0, wq, 1),
                                  Shape({side, d})),
                0, 1);  // (d, kw)
            by_w.push_back(autograd::reshape(autograd::matmul(cols, table_w),
                                             Shape({heads, side, 1, side})));
          }
          const Var rel_w = autograd::cat(by_w, 2);  // (heads, hq, wq, kw)
          const Var summed = autograd::add(
              autograd::reshape(rel_h, Shape({heads, side, side, side, 1})),
              autograd::reshape(rel_w, Shape({heads, side, side, 1, side})));
          scores = autograd::add(
              scores, autograd::reshape(summed, Shape({heads, count, count})));
        }
        const Var mixed = autograd::matmul(autograd::softmax(scores),
                                           v);  // (heads, count, d)
        const Var merged = autograd::reshape(
            autograd::permute(mixed, {1, 0, 2}), Shape({count, e}));
        window_outputs.push_back(affine(merged, l.proj_weight, l.proj_bias));
      }
      Var attended;
      if (global) {
        attended = window_outputs[0];
      } else {
        // Обратно: строка исходной сетки берёт свою строку из своего окна.
        const Var stacked = autograd::cat(window_outputs, 0);
        std::vector<int32_t> back(static_cast<std::size_t>(n));
        const int64_t per_row = padded_side / side;
        for (int64_t gy = 0; gy < g; ++gy)
          for (int64_t gx = 0; gx < g; ++gx)
            back[static_cast<std::size_t>(gy * g + gx)] = static_cast<int32_t>(
                ((gy / side) * per_row + gx / side) * side * side +
                (gy % side) * side + gx % side);
        attended = autograd::take_rows(stacked, back);
      }
      x = autograd::add(x, attended);
      const Var n2 = autograd::layer_norm(x, l.norm2_weight, l.norm2_bias, eps);
      x = autograd::add(
          x,
          affine(autograd::gelu_exact(affine(n2, l.lin1_weight, l.lin1_bias)),
                 l.lin2_weight, l.lin2_bias));
      if (static_cast<int64_t>(li) == s.global_blocks[0]) {
        captured = x;
      }
    }
    neck_parts.push_back(sam_neck(x, sam_neck_, g));
    global_parts.push_back(captured);
  }
  *neck_out =
      neck_parts.size() == 1 ? neck_parts[0] : autograd::cat(neck_parts, 0);
  *global_out = global_parts.size() == 1 ? global_parts[0]
                                         : autograd::cat(global_parts, 0);
}

Var DeepseekVlEncoder::high_res_features(const Tensor& high,
                                         int64_t images) const {
  LLM_CHECK_MSG(config_.hybrid,
                "высокое разрешение есть только у гибридной версии");
  const int64_t g = config_.sam.grid();
  const int64_t n = g * g;
  Var neck_out;
  Var global_out;
  sam_encode(high, images, &neck_out, &global_out);
  std::vector<Var> parts;
  for (int64_t image = 0; image < images; ++image) {
    const Var last = sam_proj(autograd::slice(neck_out, 0, image * n, n), g);
    const Var global_state =
        sam_proj(sam_neck(autograd::slice(global_out, 0, image * n, n),
                          high_res_neck_, g),
                 g);
    parts.push_back(autograd::add(last, autograd::mul(global_state, alpha_)));
  }
  return parts.size() == 1 ? parts[0] : autograd::cat(parts, 0);
}

Var DeepseekVlEncoder::forward(const Tensor& low, const Tensor* high,
                               int64_t images) const {
  const Var low_features = siglip_.encode(low, images);
  if (!config_.hybrid) {
    LLM_CHECK_MSG(high == nullptr, "у простой версии нет высокого разрешения");
    return affine(autograd::gelu_exact(
                      affine(low_features, linear1_weight_, linear1_bias_)),
                  linear2_weight_, linear2_bias_);
  }
  LLM_CHECK_MSG(high != nullptr, "гибридной версии нужны оба изображения");
  const Var high_features = high_res_features(*high, images);
  const Var joined = autograd::cat(
      {affine(high_features, high_proj_weight_, high_proj_bias_),
       affine(low_features, vision_proj_weight_, vision_proj_bias_)},
      1);
  return affine(autograd::gelu_exact(joined), proj_weight_, proj_bias_);
}

void deepseek_vl_resized_size(int64_t height, int64_t width, int64_t size,
                              int64_t min_size, int64_t* out_height,
                              int64_t* out_width) {
  LLM_CHECK_MSG(height >= 1 && width >= 1 && size >= 1,
                "размеры изображения " << height << "x" << width);
  const double delta =
      static_cast<double>(size) / static_cast<double>(std::max(height, width));
  // round Python — к чётному на половине.
  const auto round_to_even = [](double v) {
    const double f = std::floor(v);
    const double diff = v - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return std::fmod(f, 2.0) == 0.0 ? f : f + 1.0;
  };
  *out_height = std::max<int64_t>(
      static_cast<int64_t>(round_to_even(static_cast<double>(height) * delta)),
      min_size);
  *out_width = std::max<int64_t>(
      static_cast<int64_t>(round_to_even(static_cast<double>(width) * delta)),
      min_size);
}

Tensor deepseek_vl_pad_to_square(const Tensor& pixels,
                                 const std::vector<float>& mean) {
  LLM_CHECK_MSG(pixels.rank() == 3 && pixels.dim(0) == 3 && mean.size() == 3,
                "изображение " << pixels.shape() << ": ждали (3, h, w)");
  const int64_t h = pixels.dim(1);
  const int64_t w = pixels.dim(2);
  const Tensor dense = pixels.contiguous();
  if (h == w) {
    return dense;
  }
  const int64_t side = std::max(h, w);
  Tensor out = Tensor::uninitialized(Shape({3, side, side}));
  for (int64_t c = 0; c < 3; ++c) {
    // Фон — int(mean * 255): усечение, как tuple(int(x * 255)).
    const float background = static_cast<float>(
        static_cast<int64_t>(mean[static_cast<std::size_t>(c)] * 255.0f));
    for (int64_t i = 0; i < side * side; ++i) {
      out.data()[c * side * side + i] = background;
    }
  }
  const int64_t top = w > h ? (side - h) / 2 : 0;
  const int64_t left = w > h ? 0 : (side - w) / 2;
  for (int64_t c = 0; c < 3; ++c) {
    for (int64_t y = 0; y < h; ++y) {
      for (int64_t x = 0; x < w; ++x) {
        out.data()[(c * side + top + y) * side + left + x] =
            dense.data()[(c * h + y) * w + x];
      }
    }
  }
  return out;
}

Tensor patchify_square(const Tensor& pixels, int64_t patch,
                       const std::vector<float>& mean,
                       const std::vector<float>& stddev) {
  LLM_CHECK_MSG(
      pixels.rank() == 3 && pixels.dim(0) == 3 &&
          pixels.dim(1) == pixels.dim(2) && mean.size() == 3 &&
          stddev.size() == 3,
      "изображение " << pixels.shape() << ": ждали квадрат (3, s, s)");
  const int64_t side = pixels.dim(1);
  LLM_CHECK_MSG(patch >= 1 && side % patch == 0,
                "сторона " << side << " не делится на патч " << patch);
  const int64_t g = side / patch;
  const Tensor dense = pixels.contiguous();
  Tensor out = Tensor::uninitialized(Shape({g * g, 3 * patch * patch}));
  int64_t row = 0;
  for (int64_t gy = 0; gy < g; ++gy) {
    for (int64_t gx = 0; gx < g; ++gx) {
      float* dst = out.data() + row * 3 * patch * patch;
      for (int64_t c = 0; c < 3; ++c) {
        for (int64_t py = 0; py < patch; ++py) {
          for (int64_t px = 0; px < patch; ++px) {
            const float value =
                dense.data()[(c * side + gy * patch + py) * side + gx * patch +
                             px] *
                (1.0f / 255.0f);
            *dst++ = (value - mean[static_cast<std::size_t>(c)]) /
                     stddev[static_cast<std::size_t>(c)];
          }
        }
      }
      ++row;
    }
  }
  return out;
}

}  // namespace nn
}  // namespace llm
