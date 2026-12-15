#include "nn/vision.h"

#include <cmath>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"

namespace llm {
namespace nn {

namespace {

using autograd::Var;

Tensor normal_matrix(const Shape& shape, float stddev, Rng* rng) {
  Tensor tensor = Tensor::uninitialized(shape);
  for (int64_t i = 0; i < tensor.numel(); ++i) {
    tensor.data()[i] = rng->normal(0.0f, stddev);
  }
  return tensor;
}

Var weight(const Shape& shape, Rng* rng, const char* name) {
  return Var::leaf(normal_matrix(shape, 0.02f, rng), true, name);
}
Var zeros(int64_t n, const char* name) {
  return Var::leaf(Tensor::zeros(Shape({n})), true, name);
}
Var ones(int64_t n, const char* name) {
  Tensor t = Tensor::zeros(Shape({n}));
  for (int64_t i = 0; i < n; ++i) t.data()[i] = 1.0f;
  return Var::leaf(t, true, name);
}

// Линейный слой со смещением: (rows, in) x (in, out) + (out).
Var affine(const Var& x, const Var& w, const Var& b) {
  return autograd::add(autograd::matmul(x, w), b);
}

// rotate_half по последней оси ранга 3: (-вторая половина, первая половина).
Var rotate_half(const Var& x) {
  const int64_t d = x.shape().dim(2);
  const Var first = autograd::slice(x, 2, 0, d / 2);
  const Var second = autograd::slice(x, 2, d / 2, d / 2);
  return autograd::cat({autograd::neg(second), first}, 2);
}

}  // namespace

void VisionConfig::validate() const {
  LLM_CHECK_MSG(depth >= 1 && embed_dim >= 1 && hidden_size >= 1 &&
                    num_heads >= 1 && mlp_ratio >= 1 && in_channels >= 1 &&
                    patch_size >= 1 && temporal_patch_size >= 1 &&
                    spatial_merge_size >= 1,
                "размеры зрительной башни должны быть положительными");
  LLM_CHECK_MSG(
      embed_dim % num_heads == 0,
      "embed_dim " << embed_dim << " не делится на число голов " << num_heads);
  // Поворот: половина головы на ось, и в половине частот вдвое меньше, чем
  // значений (arange(0, head_dim / 2, 2)), то есть голова делится на четыре.
  LLM_CHECK_MSG(head_dim() % 4 == 0,
                "голова " << head_dim()
                          << " не делится на четыре: осевой поворот по двум "
                             "осям требует head_dim % 4 == 0");
  LLM_CHECK_MSG(rope_theta > 1.0, "основание поворота " << rope_theta);
}

VisionEncoder::VisionEncoder(const VisionConfig& config, uint64_t seed)
    : config_(config) {
  config_.validate();
  Rng rng(seed);
  const int64_t e = config_.embed_dim;
  patch_weight_ = weight(Shape({config_.patch_dim(), e}), &rng, "patch");
  for (int64_t i = 0; i < config_.depth; ++i) {
    VisionBlock b;
    b.norm1_weight = ones(e, "norm1.weight");
    b.norm1_bias = zeros(e, "norm1.bias");
    b.qkv_weight = weight(Shape({e, 3 * e}), &rng, "qkv.weight");
    b.qkv_bias = zeros(3 * e, "qkv.bias");
    b.proj_weight = weight(Shape({e, e}), &rng, "proj.weight");
    b.proj_bias = zeros(e, "proj.bias");
    b.norm2_weight = ones(e, "norm2.weight");
    b.norm2_bias = zeros(e, "norm2.bias");
    b.fc1_weight = weight(Shape({e, config_.mlp_hidden()}), &rng, "fc1.weight");
    b.fc1_bias = zeros(config_.mlp_hidden(), "fc1.bias");
    b.fc2_weight = weight(Shape({config_.mlp_hidden(), e}), &rng, "fc2.weight");
    b.fc2_bias = zeros(e, "fc2.bias");
    blocks_.push_back(b);
  }
  const int64_t merged =
      e * config_.spatial_merge_size * config_.spatial_merge_size;
  merger_norm_weight_ = ones(e, "merger.ln_q.weight");
  merger_norm_bias_ = zeros(e, "merger.ln_q.bias");
  merger_fc1_weight_ = weight(Shape({merged, merged}), &rng, "merger.fc1");
  merger_fc1_bias_ = zeros(merged, "merger.fc1.bias");
  merger_fc2_weight_ =
      weight(Shape({merged, config_.hidden_size}), &rng, "merger.fc2");
  merger_fc2_bias_ = zeros(config_.hidden_size, "merger.fc2.bias");
}

std::vector<VisionParameter> VisionEncoder::parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value,
                       bool transpose = false, bool flatten = false) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    p.flatten = flatten;
    out.push_back(p);
  };
  add("patch_embed.proj.weight", &patch_weight_, true, true);
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    VisionBlock& b = blocks_[i];
    add(p + "norm1.weight", &b.norm1_weight);
    add(p + "norm1.bias", &b.norm1_bias);
    add(p + "attn.qkv.weight", &b.qkv_weight, true);
    add(p + "attn.qkv.bias", &b.qkv_bias);
    add(p + "attn.proj.weight", &b.proj_weight, true);
    add(p + "attn.proj.bias", &b.proj_bias);
    add(p + "norm2.weight", &b.norm2_weight);
    add(p + "norm2.bias", &b.norm2_bias);
    add(p + "mlp.fc1.weight", &b.fc1_weight, true);
    add(p + "mlp.fc1.bias", &b.fc1_bias);
    add(p + "mlp.fc2.weight", &b.fc2_weight, true);
    add(p + "mlp.fc2.bias", &b.fc2_bias);
  }
  add("merger.ln_q.weight", &merger_norm_weight_);
  add("merger.ln_q.bias", &merger_norm_bias_);
  add("merger.mlp.0.weight", &merger_fc1_weight_, true);
  add("merger.mlp.0.bias", &merger_fc1_bias_);
  add("merger.mlp.2.weight", &merger_fc2_weight_, true);
  add("merger.mlp.2.bias", &merger_fc2_bias_);
  return out;
}

Var VisionEncoder::activate(const Var& input) const {
  switch (config_.activation) {
    case VisionActivation::kQuickGelu:
      // QuickGELUActivation: input * sigmoid(1.702 * input).
      return autograd::mul(
          input, autograd::sigmoid(autograd::mul_scalar(input, 1.702f)));
    case VisionActivation::kGelu:
      return autograd::gelu_exact(input);
    case VisionActivation::kGeluTanh:
      return autograd::gelu(input);
  }
  LLM_CHECK_MSG(false, "неизвестная активация");
  return input;
}

void VisionEncoder::rope_tables(const std::vector<VisionGrid>& grids,
                                Tensor* cos, Tensor* sin) const {
  const int64_t m = config_.spatial_merge_size;
  const int64_t d = config_.head_dim();
  const int64_t quarter = d / 4;
  // inv_freq = 1 / theta^(arange(0, d/2, 2) / (d/2)); в float, как torch.float.
  std::vector<float> inverse(static_cast<std::size_t>(quarter));
  for (int64_t i = 0; i < quarter; ++i) {
    inverse[static_cast<std::size_t>(i)] = static_cast<float>(
        1.0 / std::pow(config_.rope_theta, static_cast<double>(2 * i) /
                                               static_cast<double>(d / 2)));
  }
  int64_t total = 0;
  for (std::size_t g = 0; g < grids.size(); ++g) {
    total += grids[g].patches();
  }
  *cos = Tensor::zeros(Shape({total, d}));
  *sin = Tensor::zeros(Shape({total, d}));
  int64_t row = 0;
  for (std::size_t g = 0; g < grids.size(); ++g) {
    const VisionGrid& grid = grids[g];
    LLM_CHECK_MSG(grid.t >= 1 && grid.h >= 1 && grid.w >= 1 &&
                      grid.h % m == 0 && grid.w % m == 0,
                  "сетка " << grid.t << "x" << grid.h << "x" << grid.w
                           << " не делится на блок слияния " << m);
    for (int64_t t = 0; t < grid.t; ++t) {
      // Порядок как у get_vision_position_ids: блок m x m, внутри блока строка
      // за строкой; номера строки и столбца — в сетке патчей.
      for (int64_t by = 0; by < grid.h / m; ++by) {
        for (int64_t bx = 0; bx < grid.w / m; ++bx) {
          for (int64_t iy = 0; iy < m; ++iy) {
            for (int64_t ix = 0; ix < m; ++ix) {
              const float pos[2] = {static_cast<float>(by * m + iy),
                                    static_cast<float>(bx * m + ix)};
              float* c = cos->data() + row * d;
              float* s = sin->data() + row * d;
              for (int axis = 0; axis < 2; ++axis) {
                for (int64_t i = 0; i < quarter; ++i) {
                  // Угол — произведение во float, как position.float() *
                  // inv_freq.
                  const float angle =
                      pos[axis] * inverse[static_cast<std::size_t>(i)];
                  const int64_t at = axis * quarter + i;
                  c[at] = c[at + d / 2] = std::cos(angle);
                  s[at] = s[at + d / 2] = std::sin(angle);
                }
              }
              ++row;
            }
          }
        }
      }
    }
  }
}

Var VisionEncoder::forward(const Tensor& patches,
                           const std::vector<VisionGrid>& grids) const {
  const int64_t e = config_.embed_dim;
  const int64_t heads = config_.num_heads;
  const int64_t d = config_.head_dim();
  int64_t total = 0;
  for (std::size_t g = 0; g < grids.size(); ++g) {
    total += grids[g].patches();
  }
  LLM_CHECK_MSG(patches.rank() == 2 && patches.dim(0) == total &&
                    patches.dim(1) == config_.patch_dim(),
                "патчи " << patches.shape() << ", ждали (" << total << ", "
                         << config_.patch_dim() << ")");

  Tensor cos_table;
  Tensor sin_table;
  rope_tables(grids, &cos_table, &sin_table);
  const Var cos = Var::constant(cos_table.reshape(Shape({total, 1, d})));
  const Var sin = Var::constant(sin_table.reshape(Shape({total, 1, d})));

  // Границы кусков внимания: каждый кадр — свой кусок (h * w патчей).
  std::vector<int64_t> bounds(1, 0);
  for (std::size_t g = 0; g < grids.size(); ++g) {
    for (int64_t t = 0; t < grids[g].t; ++t) {
      bounds.push_back(bounds.back() + grids[g].h * grids[g].w);
    }
  }

  Var x = autograd::matmul(Var::constant(patches), patch_weight_);
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    const VisionBlock& b = blocks_[i];
    const Var h = autograd::layer_norm(x, b.norm1_weight, b.norm1_bias, 1e-6f);
    const Var qkv = autograd::reshape(affine(h, b.qkv_weight, b.qkv_bias),
                                      Shape({total, 3, heads, d}));
    const auto part = [&](int64_t k) {
      return autograd::reshape(autograd::slice(qkv, 1, k, 1),
                               Shape({total, heads, d}));
    };
    // Поворот: q * cos + rotate_half(q) * sin, значения те же float.
    const auto rotate = [&](const Var& v) {
      return autograd::add(autograd::mul(v, cos),
                           autograd::mul(rotate_half(v), sin));
    };
    const Var q = rotate(part(0));
    const Var k = rotate(part(1));
    const Var v = part(2);

    std::vector<Var> outputs;
    for (std::size_t s = 0; s + 1 < bounds.size(); ++s) {
      const int64_t from = bounds[s];
      const int64_t length = bounds[s + 1] - bounds[s];
      const auto head_major = [&](const Var& t) {
        return autograd::permute(autograd::slice(t, 0, from, length),
                                 {1, 0, 2});  // (heads, length, d)
      };
      const Var scores = autograd::mul_scalar(
          autograd::matmul(head_major(q),
                           autograd::transpose(head_major(k), 1, 2)),
          scale);
      const Var weights = autograd::softmax(scores);
      const Var mixed = autograd::matmul(weights, head_major(v));
      outputs.push_back(autograd::reshape(autograd::permute(mixed, {1, 0, 2}),
                                          Shape({length, e})));
    }
    const Var attended =
        outputs.size() == 1 ? outputs[0] : autograd::cat(outputs, 0);
    x = autograd::add(x, affine(attended, b.proj_weight, b.proj_bias));

    const Var n = autograd::layer_norm(x, b.norm2_weight, b.norm2_bias, 1e-6f);
    x = autograd::add(x, affine(activate(affine(n, b.fc1_weight, b.fc1_bias)),
                                b.fc2_weight, b.fc2_bias));
  }

  const int64_t m2 = config_.spatial_merge_size * config_.spatial_merge_size;
  const Var normed =
      autograd::layer_norm(x, merger_norm_weight_, merger_norm_bias_, 1e-6f);
  const Var merged = autograd::reshape(normed, Shape({total / m2, e * m2}));
  return affine(autograd::gelu_exact(
                    affine(merged, merger_fc1_weight_, merger_fc1_bias_)),
                merger_fc2_weight_, merger_fc2_bias_);
}

void smart_resize(int64_t height, int64_t width, int64_t factor,
                  int64_t min_pixels, int64_t max_pixels, int64_t* out_height,
                  int64_t* out_width) {
  LLM_CHECK_MSG(height >= 1 && width >= 1 && factor >= 1,
                "размеры изображения " << height << "x" << width);
  const int64_t longer = height > width ? height : width;
  const int64_t shorter = height > width ? width : height;
  LLM_CHECK_MSG(
      static_cast<double>(longer) / static_cast<double>(shorter) <= 200.0,
      "отношение сторон больше 200: " << longer << "/" << shorter);
  // Python round — к чётному на половине; здесь половина достижима
  // (height / factor с остатком factor / 2), поэтому повторяем банковское.
  const auto round_to_even = [](double v) {
    const double f = std::floor(v);
    const double diff = v - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return std::fmod(f, 2.0) == 0.0 ? f : f + 1.0;
  };
  int64_t h_bar = static_cast<int64_t>(
                      round_to_even(static_cast<double>(height) / factor)) *
                  factor;
  int64_t w_bar =
      static_cast<int64_t>(round_to_even(static_cast<double>(width) / factor)) *
      factor;
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(static_cast<double>(height * width) /
                                  static_cast<double>(max_pixels));
    h_bar = std::max<int64_t>(
        factor,
        static_cast<int64_t>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max<int64_t>(
        factor,
        static_cast<int64_t>(std::floor(width / beta / factor)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  static_cast<double>(height * width));
    h_bar = static_cast<int64_t>(std::ceil(height * beta / factor)) * factor;
    w_bar = static_cast<int64_t>(std::ceil(width * beta / factor)) * factor;
  }
  *out_height = h_bar;
  *out_width = w_bar;
}

Tensor patchify_image(const Tensor& pixels, const VisionConfig& config,
                      VisionGrid* grid) {
  config.validate();
  LLM_CHECK_MSG(pixels.rank() == 3 && pixels.dim(0) == config.in_channels &&
                    config.in_channels == 3,
                "изображение " << pixels.shape() << ": ждали (3, H, W)");
  const int64_t p = config.patch_size;
  const int64_t m = config.spatial_merge_size;
  const int64_t height = pixels.dim(1);
  const int64_t width = pixels.dim(2);
  LLM_CHECK_MSG(height % (p * m) == 0 && width % (p * m) == 0,
                "размеры " << height << "x" << width << " не кратны " << p * m
                           << ": изображение должно быть уже "
                              "растянуто до нужного размера");
  const int64_t gh = height / p;
  const int64_t gw = width / p;
  const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  const float stddev[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  const Tensor dense = pixels.contiguous();
  const int64_t t = config.temporal_patch_size;
  Tensor out = Tensor::uninitialized(Shape({gh * gw, config.patch_dim()}));
  int64_t row = 0;
  for (int64_t by = 0; by < gh / m; ++by) {
    for (int64_t bx = 0; bx < gw / m; ++bx) {
      for (int64_t iy = 0; iy < m; ++iy) {
        for (int64_t ix = 0; ix < m; ++ix) {
          float* dst = out.data() + row * config.patch_dim();
          for (int64_t c = 0; c < 3; ++c) {
            for (int64_t frame = 0; frame < t; ++frame) {
              for (int64_t py = 0; py < p; ++py) {
                for (int64_t px = 0; px < p; ++px) {
                  const int64_t y = (by * m + iy) * p + py;
                  const int64_t x = (bx * m + ix) * p + px;
                  // rescale (умножение на 1/255), затем (x - mean) / std.
                  const float value =
                      dense.data()[(c * height + y) * width + x] *
                      (1.0f / 255.0f);
                  *dst++ = (value - mean[c]) / stddev[c];
                }
              }
            }
          }
          ++row;
        }
      }
    }
  }
  grid->t = 1;
  grid->h = gh;
  grid->w = gw;
  return out;
}

}  // namespace nn
}  // namespace llm
