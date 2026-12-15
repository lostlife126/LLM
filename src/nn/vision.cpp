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
  if (family == VisionFamily::kQwen3Vl) {
    LLM_CHECK_MSG(intermediate_size >= 1,
                  "intermediate_size " << intermediate_size);
    const int64_t side = static_cast<int64_t>(
        std::llround(std::sqrt(static_cast<double>(num_position_embeddings))));
    LLM_CHECK_MSG(side >= 1 && side * side == num_position_embeddings,
                  "num_position_embeddings "
                      << num_position_embeddings
                      << " не квадрат: таблица позиций "
                         "должна быть квадратной сеткой");
    for (std::size_t i = 0; i < deepstack_indexes.size(); ++i) {
      LLM_CHECK_MSG(deepstack_indexes[i] >= 0 && deepstack_indexes[i] < depth,
                    "deepstack_visual_indexes: блок " << deepstack_indexes[i]
                                                      << " вне 0.." << depth);
      for (std::size_t j = 0; j < i; ++j) {
        LLM_CHECK_MSG(
            deepstack_indexes[i] != deepstack_indexes[j],
            "deepstack_visual_indexes повторяет блок " << deepstack_indexes[i]);
      }
    }
  }
  LLM_CHECK_MSG(image_mean.size() == 3 && image_std.size() == 3,
                "image_mean и image_std — по три числа");
  for (int i = 0; i < 3; ++i) {
    LLM_CHECK_MSG(image_std[static_cast<std::size_t>(i)] > 0.0f,
                  "image_std должен быть положительным");
  }
  if (family == VisionFamily::kQwen25Vl) {
    LLM_CHECK_MSG(intermediate_size >= 1,
                  "intermediate_size " << intermediate_size);
    // Окно — целое число блоков слияния, и не пустое (vit_merger_window_size у
    // transformers равно window_size // merge // patch).
    LLM_CHECK_MSG(window_blocks() >= 1,
                  "window_size " << window_size << " меньше блока слияния "
                                 << spatial_merge_size * patch_size
                                 << " пикселей");
    for (std::size_t i = 0; i < fullatt_blocks.size(); ++i) {
      LLM_CHECK_MSG(fullatt_blocks[i] >= 0 && fullatt_blocks[i] < depth,
                    "fullatt_block_indexes: блок " << fullatt_blocks[i]
                                                   << " вне 0.." << depth);
    }
  }
}

void vision_window_index(const std::vector<VisionGrid>& grids,
                         int64_t merge_size, int64_t window_blocks,
                         std::vector<int64_t>* index,
                         std::vector<int64_t>* cu_tokens) {
  LLM_CHECK_MSG(merge_size >= 1 && window_blocks >= 1,
                "merge " << merge_size << ", окно " << window_blocks);
  index->clear();
  cu_tokens->assign(1, 0);
  const int64_t unit = merge_size * merge_size;
  int64_t offset = 0;
  for (std::size_t g = 0; g < grids.size(); ++g) {
    const VisionGrid& grid = grids[g];
    LLM_CHECK_MSG(grid.t >= 1 && grid.h >= 1 && grid.w >= 1 &&
                      grid.h % merge_size == 0 && grid.w % merge_size == 0,
                  "сетка " << grid.t << "x" << grid.h << "x" << grid.w
                           << " не делится на блок слияния " << merge_size);
    const int64_t rows = grid.h / merge_size;
    const int64_t columns = grid.w / merge_size;
    // У transformers дополнение pad = window - rows % window, то есть при
    // кратности это ЦЕЛОЕ лишнее окно из одних пустых мест; его длина нуль, и
    // unique_consecutive выкидывает такие повторы. Здесь пустые окна просто не
    // порождаются — результат тот же.
    const int64_t windows_h = (rows + window_blocks - 1) / window_blocks;
    const int64_t windows_w = (columns + window_blocks - 1) / window_blocks;
    for (int64_t t = 0; t < grid.t; ++t) {
      for (int64_t wy = 0; wy < windows_h; ++wy) {
        for (int64_t wx = 0; wx < windows_w; ++wx) {
          int64_t count = 0;
          for (int64_t y = wy * window_blocks;
               y < std::min(rows, (wy + 1) * window_blocks); ++y) {
            for (int64_t x = wx * window_blocks;
                 x < std::min(columns, (wx + 1) * window_blocks); ++x) {
              index->push_back(offset + (t * rows + y) * columns + x);
              ++count;
            }
          }
          cu_tokens->push_back(cu_tokens->back() + count * unit);
        }
      }
    }
    offset += grid.t * rows * columns;
  }
}

VisionEncoder::VisionEncoder(const VisionConfig& config, uint64_t seed)
    : config_(config) {
  config_.validate();
  Rng rng(seed);
  const int64_t e = config_.embed_dim;
  patch_weight_ = weight(Shape({config_.patch_dim(), e}), &rng, "patch");
  const bool q3 = config_.family == VisionFamily::kQwen3Vl;
  if (q3) {
    patch_bias_ = zeros(e, "patch.bias");
    pos_embed_ =
        weight(Shape({config_.num_position_embeddings, e}), &rng, "pos_embed");
  }
  for (int64_t i = 0; i < config_.depth; ++i) {
    VisionBlock b;
    const bool gated = config_.family == VisionFamily::kQwen25Vl;
    b.norm1_weight = ones(e, "norm1.weight");
    if (!gated) b.norm1_bias = zeros(e, "norm1.bias");
    b.qkv_weight = weight(Shape({e, 3 * e}), &rng, "qkv.weight");
    b.qkv_bias = zeros(3 * e, "qkv.bias");
    b.proj_weight = weight(Shape({e, e}), &rng, "proj.weight");
    b.proj_bias = zeros(e, "proj.bias");
    b.norm2_weight = ones(e, "norm2.weight");
    if (!gated) b.norm2_bias = zeros(e, "norm2.bias");
    const int64_t mlp = config_.mlp_hidden();
    if (gated) {
      b.gate_weight = weight(Shape({e, mlp}), &rng, "gate.weight");
      b.gate_bias = zeros(mlp, "gate.bias");
      b.up_weight = weight(Shape({e, mlp}), &rng, "up.weight");
      b.up_bias = zeros(mlp, "up.bias");
      b.down_weight = weight(Shape({mlp, e}), &rng, "down.weight");
      b.down_bias = zeros(e, "down.bias");
    } else {
      b.fc1_weight = weight(Shape({e, mlp}), &rng, "fc1.weight");
      b.fc1_bias = zeros(mlp, "fc1.bias");
      b.fc2_weight = weight(Shape({mlp, e}), &rng, "fc2.weight");
      b.fc2_bias = zeros(e, "fc2.bias");
    }
    blocks_.push_back(b);
  }
  const int64_t merged =
      e * config_.spatial_merge_size * config_.spatial_merge_size;
  const auto make_merger = [&](int64_t norm_width) {
    VisionMerger m;
    m.norm_weight = ones(norm_width, "merger.norm.weight");
    if (config_.family != VisionFamily::kQwen25Vl) {
      m.norm_bias = zeros(norm_width, "merger.norm.bias");
    }
    m.fc1_weight = weight(Shape({merged, merged}), &rng, "merger.fc1");
    m.fc1_bias = zeros(merged, "merger.fc1.bias");
    m.fc2_weight =
        weight(Shape({merged, config_.hidden_size}), &rng, "merger.fc2");
    m.fc2_bias = zeros(config_.hidden_size, "merger.fc2.bias");
    return m;
  };
  merger_ = make_merger(e);
  if (q3) {
    for (std::size_t i = 0; i < config_.deepstack_indexes.size(); ++i) {
      deepstack_mergers_.push_back(make_merger(merged));
    }
  }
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
  const bool q3 = config_.family == VisionFamily::kQwen3Vl;
  add("patch_embed.proj.weight", &patch_weight_, true, true);
  if (q3) {
    add("patch_embed.proj.bias", &patch_bias_);
    add("pos_embed.weight", &pos_embed_);
  }
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    VisionBlock& b = blocks_[i];
    const bool gated = config_.family == VisionFamily::kQwen25Vl;
    add(p + "norm1.weight", &b.norm1_weight);
    if (!gated) add(p + "norm1.bias", &b.norm1_bias);
    add(p + "attn.qkv.weight", &b.qkv_weight, true);
    add(p + "attn.qkv.bias", &b.qkv_bias);
    add(p + "attn.proj.weight", &b.proj_weight, true);
    add(p + "attn.proj.bias", &b.proj_bias);
    add(p + "norm2.weight", &b.norm2_weight);
    if (!gated) add(p + "norm2.bias", &b.norm2_bias);
    if (gated) {
      add(p + "mlp.gate_proj.weight", &b.gate_weight, true);
      add(p + "mlp.gate_proj.bias", &b.gate_bias);
      add(p + "mlp.up_proj.weight", &b.up_weight, true);
      add(p + "mlp.up_proj.bias", &b.up_bias);
      add(p + "mlp.down_proj.weight", &b.down_weight, true);
      add(p + "mlp.down_proj.bias", &b.down_bias);
    } else {
      // У Qwen3-VL линейные слои MLP зовутся linear_fc1/linear_fc2.
      const std::string mlp = q3 ? "mlp.linear_fc" : "mlp.fc";
      add(p + mlp + "1.weight", &b.fc1_weight, true);
      add(p + mlp + "1.bias", &b.fc1_bias);
      add(p + mlp + "2.weight", &b.fc2_weight, true);
      add(p + mlp + "2.bias", &b.fc2_bias);
    }
  }
  const auto add_merger = [&](const std::string& prefix, VisionMerger* m) {
    // Qwen2-VL и Qwen2.5-VL: ln_q и Sequential mlp.0/mlp.2; Qwen3-VL: norm,
    // linear_fc1, linear_fc2.
    const std::string norm = q3 ? prefix + "norm" : prefix + "ln_q";
    const std::string first = q3 ? prefix + "linear_fc1" : prefix + "mlp.0";
    const std::string second = q3 ? prefix + "linear_fc2" : prefix + "mlp.2";
    add(norm + ".weight", &m->norm_weight);
    if (config_.family != VisionFamily::kQwen25Vl) {
      add(norm + ".bias", &m->norm_bias);
    }
    add(first + ".weight", &m->fc1_weight, true);
    add(first + ".bias", &m->fc1_bias);
    add(second + ".weight", &m->fc2_weight, true);
    add(second + ".bias", &m->fc2_bias);
  };
  add_merger("merger.", &merger_);
  for (std::size_t i = 0; i < deepstack_mergers_.size(); ++i) {
    add_merger("deepstack_merger_list." + std::to_string(i) + ".",
               &deepstack_mergers_[i]);
  }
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
    case VisionActivation::kSilu:
      return autograd::silu(input);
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

void vision_position_interpolation(const std::vector<VisionGrid>& grids,
                                   int64_t side, int64_t merge_size,
                                   std::vector<int32_t>* indices,
                                   std::vector<float>* weights) {
  LLM_CHECK_MSG(side >= 1 && merge_size >= 1,
                "side " << side << ", merge " << merge_size);
  indices->clear();
  weights->clear();
  // Одна ось: src = index * (side - 1) / max(size - 1, 1) в float
  // (align_corners = True у _interpolation_axis_taps_weights), два отвода floor
  // и floor + 1, зажатые в таблицу, вес 1 - |src - floor - смещение|.
  const auto axis = [&](int64_t index, int64_t size, int32_t taps[2],
                        float w[2]) {
    const float src = static_cast<float>(index) * static_cast<float>(side - 1) /
                      static_cast<float>(std::max<int64_t>(size - 1, 1));
    const float floor_value = std::floor(src);
    for (int k = 0; k < 2; ++k) {
      const int64_t raw = static_cast<int64_t>(floor_value) + k;
      taps[k] =
          static_cast<int32_t>(std::min(std::max<int64_t>(raw, 0), side - 1));
      const float distance =
          std::fabs(src - floor_value - static_cast<float>(k));
      w[k] = std::max(1.0f - distance, 0.0f);
    }
  };
  for (std::size_t g = 0; g < grids.size(); ++g) {
    const VisionGrid& grid = grids[g];
    LLM_CHECK_MSG(grid.t >= 1 && grid.h >= 1 && grid.w >= 1 &&
                      grid.h % merge_size == 0 && grid.w % merge_size == 0,
                  "сетка " << grid.t << "x" << grid.h << "x" << grid.w
                           << " не делится на блок слияния " << merge_size);
    for (int64_t t = 0; t < grid.t; ++t) {
      for (int64_t by = 0; by < grid.h / merge_size; ++by) {
        for (int64_t bx = 0; bx < grid.w / merge_size; ++bx) {
          for (int64_t iy = 0; iy < merge_size; ++iy) {
            for (int64_t ix = 0; ix < merge_size; ++ix) {
              int32_t h_taps[2];
              int32_t w_taps[2];
              float h_weights[2];
              float w_weights[2];
              axis(by * merge_size + iy, grid.h, h_taps, h_weights);
              axis(bx * merge_size + ix, grid.w, w_taps, w_weights);
              // Внешнее произведение отводов: строка таблицы h * side + w.
              for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                  indices->push_back(
                      static_cast<int32_t>(h_taps[i] * side + w_taps[j]));
                  weights->push_back(h_weights[i] * w_weights[j]);
                }
              }
            }
          }
        }
      }
    }
  }
}

Var VisionEncoder::forward(const Tensor& patches,
                           const std::vector<VisionGrid>& grids,
                           std::vector<Var>* deepstack) const {
  if (deepstack != nullptr) {
    deepstack->clear();
  }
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

  const bool windowed = config_.family == VisionFamily::kQwen25Vl;
  const int64_t m2 = config_.spatial_merge_size * config_.spatial_merge_size;
  // Qwen2.5-VL: патчи переставляются блоками слияния так, чтобы окно лежало
  // подряд (permute_input_for_window_attn), поворот переставляется так же, а в
  // конце выход возвращается в прежний порядок обратной перестановкой.
  std::vector<int64_t> window_blocks;
  std::vector<int64_t> window_bounds;
  std::vector<int32_t> row_order;
  std::vector<int32_t> restore;
  if (windowed) {
    vision_window_index(grids, config_.spatial_merge_size,
                        config_.window_blocks(), &window_blocks,
                        &window_bounds);
    for (std::size_t j = 0; j < window_blocks.size(); ++j) {
      for (int64_t k = 0; k < m2; ++k) {
        row_order.push_back(static_cast<int32_t>(window_blocks[j] * m2 + k));
      }
    }
    restore.assign(window_blocks.size(), 0);
    for (std::size_t j = 0; j < window_blocks.size(); ++j) {
      restore[static_cast<std::size_t>(window_blocks[j])] =
          static_cast<int32_t>(j);
    }
    const auto gather = [&](const Tensor& table) {
      Tensor out = Tensor::uninitialized(table.shape());
      for (std::size_t r = 0; r < row_order.size(); ++r) {
        std::copy(table.data() + row_order[r] * d,
                  table.data() + (row_order[r] + 1) * d,
                  out.data() + static_cast<int64_t>(r) * d);
      }
      return out;
    };
    cos_table = gather(cos_table);
    sin_table = gather(sin_table);
  }
  const Var cos = Var::constant(cos_table.reshape(Shape({total, 1, d})));
  const Var sin = Var::constant(sin_table.reshape(Shape({total, 1, d})));

  // Границы кусков внимания по кадрам: каждый кадр — свой кусок (h * w
  // патчей). Перестановка окон остаётся внутри кадра, поэтому границы те же.
  std::vector<int64_t> frame_bounds(1, 0);
  for (std::size_t g = 0; g < grids.size(); ++g) {
    for (int64_t t = 0; t < grids[g].t; ++t) {
      frame_bounds.push_back(frame_bounds.back() + grids[g].h * grids[g].w);
    }
  }

  Var x = autograd::matmul(Var::constant(patches), patch_weight_);
  const bool q3 = config_.family == VisionFamily::kQwen3Vl;
  if (q3) {
    // Conv3d со смещением, затем обучаемые позиции, растянутые на сетку:
    // sum_k таблица[индекс_k] * вес_k по четырём отводам.
    x = autograd::add(x, patch_bias_);
    const int64_t side = static_cast<int64_t>(std::llround(
        std::sqrt(static_cast<double>(config_.num_position_embeddings))));
    std::vector<int32_t> indices;
    std::vector<float> weights;
    vision_position_interpolation(grids, side, config_.spatial_merge_size,
                                  &indices, &weights);
    Var positions;
    for (int tap = 0; tap < 4; ++tap) {
      std::vector<int32_t> ids(static_cast<std::size_t>(total));
      Tensor w = Tensor::zeros(Shape({total, 1}));
      for (int64_t i = 0; i < total; ++i) {
        ids[static_cast<std::size_t>(i)] =
            indices[static_cast<std::size_t>(i * 4 + tap)];
        w.data()[i] = weights[static_cast<std::size_t>(i * 4 + tap)];
      }
      const Var term =
          autograd::mul(autograd::embedding(pos_embed_, ids), Var::constant(w));
      positions = tap == 0 ? term : autograd::add(positions, term);
    }
    x = autograd::add(x, positions);
  }
  // Хвост слияния: fc1, точный GELU, fc2 (после склейки и нормировки).
  const auto merge_tail = [&](const Var& glued, const VisionMerger& m) {
    return affine(autograd::gelu_exact(affine(glued, m.fc1_weight, m.fc1_bias)),
                  m.fc2_weight, m.fc2_bias);
  };
  if (windowed) {
    x = autograd::take_rows(x, row_order);
  }
  // Нормировка перед вниманием и MLP: LayerNorm со смещением у Qwen2-VL,
  // RMSNorm без него у Qwen2.5-VL.
  const auto normalize = [&](const Var& v, const Var& w, const Var& bias) {
    return windowed ? autograd::rms_norm(v, w, 1e-6f)
                    : autograd::layer_norm(v, w, bias, 1e-6f);
  };
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    const VisionBlock& b = blocks_[i];
    const Var h = normalize(x, b.norm1_weight, b.norm1_bias);
    // Окна — во всех блоках, кроме перечисленных: там внимание по кадрам.
    bool full = !windowed;
    for (std::size_t f = 0; f < config_.fullatt_blocks.size(); ++f) {
      full = full || config_.fullatt_blocks[f] == static_cast<int64_t>(i);
    }
    const std::vector<int64_t>& bounds = full ? frame_bounds : window_bounds;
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

    const Var n = normalize(x, b.norm2_weight, b.norm2_bias);
    if (windowed) {
      // down(act(gate(x)) * up(x)), как Qwen2_5_VLMLP.
      const Var gated =
          autograd::mul(activate(affine(n, b.gate_weight, b.gate_bias)),
                        affine(n, b.up_weight, b.up_bias));
      x = autograd::add(x, affine(gated, b.down_weight, b.down_bias));
    } else {
      x = autograd::add(x, affine(activate(affine(n, b.fc1_weight, b.fc1_bias)),
                                  b.fc2_weight, b.fc2_bias));
    }
    // DeepStack: после блока из списка его выход проходит своё слияние, где
    // нормировка стоит ПОСЛЕ склейки (use_postshuffle_norm).
    if (q3 && deepstack != nullptr) {
      for (std::size_t k = 0; k < config_.deepstack_indexes.size(); ++k) {
        if (config_.deepstack_indexes[k] == static_cast<int64_t>(i)) {
          const VisionMerger& m = deepstack_mergers_[k];
          const Var glued = autograd::reshape(x, Shape({total / m2, e * m2}));
          deepstack->push_back(merge_tail(
              autograd::layer_norm(glued, m.norm_weight, m.norm_bias, 1e-6f),
              m));
        }
      }
    }
  }

  // Основное слияние: нормировка ДО склейки, по ширине башни.
  const Var normed = normalize(x, merger_.norm_weight, merger_.norm_bias);
  const Var out = merge_tail(
      autograd::reshape(normed, Shape({total / m2, e * m2})), merger_);
  return windowed ? autograd::take_rows(out, restore) : out;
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
  LLM_CHECK_MSG(config.image_mean.size() == 3 && config.image_std.size() == 3,
                "нормировке нужно три среднего и три разброса");
  const float* const mean = config.image_mean.data();
  const float* const stddev = config.image_std.data();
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
