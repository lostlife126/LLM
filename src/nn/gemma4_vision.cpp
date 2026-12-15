// Зрительная башня Gemma 4 (см. nn/gemma4_vision.h за общим описанием).
//
// Порядок файла: помощники, проверка описания, конструктор (веса в порядке
// прохода), ограничиваемая линейная матрица, encode, проектор, перечень
// параметров для чтения файла.
#include "nn/gemma4_vision.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"
#include "core/random.h"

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

Var make_ones(int64_t n, const char* name) {
  return Var::leaf(Tensor::full(Shape({n}), 1.0f), true, name);
}

// Граница ограничения: постоянный узел из одного числа (буфер, не вес).
Var make_bound(float value) {
  return Var::constant(Tensor::full(Shape({1}), value));
}

// RMSNorm Gemma4RMSNorm: вес — множитель (не 1 + вес).
Var rms(const Var& x, const Var& weight, float eps) {
  return autograd::rms_norm(x, weight, eps, false);
}

// rotate_half по четвертям последней оси ранга 3 для двух независимых половин
// головы: (a, b, c, d) -> (-b, a, -d, c). Так rotate_half каждой половины
// (x-половины и y-половины) стоит там, где у них склеены [x, x, y, y].
Var rotate_quarters(const Var& v) {
  const int64_t q = v.shape().dim(2) / 4;
  const Var a = autograd::slice(v, 2, 0, q);
  const Var b = autograd::slice(v, 2, q, q);
  const Var c = autograd::slice(v, 2, 2 * q, q);
  const Var d = autograd::slice(v, 2, 3 * q, q);
  return autograd::cat({autograd::neg(b), a, autograd::neg(d), c}, 2);
}

// torch.clamp(x, lo, hi) с бесконечными границами «как нет».
Var clamp_between(const Var& x, float low, float high) {
  Var out = x;
  if (std::isfinite(low)) {
    out = autograd::clamp_min(out, low);
  }
  if (std::isfinite(high)) {
    out = autograd::neg(autograd::clamp_min(autograd::neg(out), -high));
  }
  return out;
}

}  // namespace

void Gemma4VisionConfig::validate() const {
  LLM_CHECK_MSG(hidden_size >= 1 && intermediate_size >= 1 &&
                    num_hidden_layers >= 1 && num_attention_heads >= 1 &&
                    num_key_value_heads >= 1 && head_dim >= 4 &&
                    patch_size >= 1 && pooling_kernel_size >= 1 &&
                    position_embedding_size >= 1 && text_hidden >= 1,
                "размеры башни Gemma 4 должны быть положительны");
  LLM_CHECK_MSG(num_attention_heads % num_key_value_heads == 0,
                "голов запросов " << num_attention_heads
                                  << " не делится на голов ключей "
                                  << num_key_value_heads);
  // Поворот двумерный: голова делится пополам (по x и по y), каждая половина —
  // на пары.
  LLM_CHECK_MSG(head_dim % 4 == 0,
                "размер головы " << head_dim << " не делится на 4");
  LLM_CHECK_MSG(rope_theta > 0.0f && std::isfinite(rope_theta),
                "основание поворота " << rope_theta);
  LLM_CHECK_MSG(rms_norm_eps > 0.0f && std::isfinite(rms_norm_eps),
                "eps нормировки " << rms_norm_eps);
}

Gemma4VisionEncoder::Gemma4VisionEncoder(const Gemma4VisionConfig& config,
                                         uint64_t seed)
    : config_(config) {
  config_.validate();
  Rng rng(seed);
  const int64_t e = config_.hidden_size;
  const int64_t hd = config_.head_dim;
  input_proj_ =
      make_weight(Shape({config_.patch_dim(), e}), &rng, "input_proj");
  position_table_ = make_weight(Shape({2 * config_.position_embedding_size, e}),
                                &rng, "position_embedding_table");
  const auto linear = [&](int64_t in, int64_t out, const char* name) {
    Linear l;
    l.weight = make_weight(Shape({in, out}), &rng, name);
    if (config_.use_clipped_linears) {
      const float inf = std::numeric_limits<float>::infinity();
      l.input_min = make_bound(-inf);
      l.input_max = make_bound(inf);
      l.output_min = make_bound(-inf);
      l.output_max = make_bound(inf);
    }
    return l;
  };
  for (int64_t i = 0; i < config_.num_hidden_layers; ++i) {
    Block b;
    b.q = linear(e, config_.num_attention_heads * hd, "q_proj");
    b.k = linear(e, config_.num_key_value_heads * hd, "k_proj");
    b.v = linear(e, config_.num_key_value_heads * hd, "v_proj");
    b.o = linear(config_.num_attention_heads * hd, e, "o_proj");
    b.gate = linear(e, config_.intermediate_size, "gate_proj");
    b.up = linear(e, config_.intermediate_size, "up_proj");
    b.down = linear(config_.intermediate_size, e, "down_proj");
    b.q_norm = make_ones(hd, "q_norm");
    b.k_norm = make_ones(hd, "k_norm");
    b.input_norm = make_ones(e, "input_layernorm");
    b.post_attention_norm = make_ones(e, "post_attention_layernorm");
    b.pre_feedforward_norm = make_ones(e, "pre_feedforward_layernorm");
    b.post_feedforward_norm = make_ones(e, "post_feedforward_layernorm");
    blocks_.push_back(b);
  }
  if (config_.standardize) {
    // Буферы, а не веса: до загрузки из файла тождественное преобразование.
    std_bias_ = Var::constant(Tensor::zeros(Shape({e})));
    std_scale_ = Var::constant(Tensor::full(Shape({e}), 1.0f));
  }
  embedding_projection_ = make_weight(Shape({e, config_.text_hidden}), &rng,
                                      "embedding_projection");
}

Var Gemma4VisionEncoder::apply(const Linear& linear, const Var& x) const {
  Var in = x;
  if (config_.use_clipped_linears) {
    in = clamp_between(in, linear.input_min.value().data()[0],
                       linear.input_max.value().data()[0]);
  }
  Var out = autograd::matmul(in, linear.weight);
  if (config_.use_clipped_linears) {
    out = clamp_between(out, linear.output_min.value().data()[0],
                        linear.output_max.value().data()[0]);
  }
  return out;
}

Var Gemma4VisionEncoder::encode(const Tensor& patches,
                                const std::vector<int32_t>& positions,
                                std::vector<int64_t>* cells) const {
  const int64_t total = patches.rank() == 2 ? patches.dim(0) : -1;
  const int64_t e = config_.hidden_size;
  const int64_t heads = config_.num_attention_heads;
  const int64_t kv_heads = config_.num_key_value_heads;
  const int64_t hd = config_.head_dim;
  const int64_t k = config_.pooling_kernel_size;
  LLM_CHECK_MSG(patches.rank() == 2 && patches.dim(1) == config_.patch_dim(),
                "патчи " << patches.shape() << ", ждали (N, "
                         << config_.patch_dim() << ")");
  LLM_CHECK_MSG(static_cast<int64_t>(positions.size()) == 2 * total,
                "позиций " << positions.size() << " при " << total
                           << " патчах: нужно по две на патч");
  LLM_CHECK_MSG(total % (k * k) == 0,
                "патчей " << total << " не делится на " << k * k
                          << ": пулер не сводит их к целому числу ячеек");
  const int64_t length = total / (k * k);

  // Настоящие патчи: заполнитель — позиция (-1, -1) целиком.
  std::vector<int32_t> real;
  for (int64_t i = 0; i < total; ++i) {
    const int32_t x = positions[static_cast<std::size_t>(2 * i)];
    const int32_t y = positions[static_cast<std::size_t>(2 * i + 1)];
    if (x == -1 && y == -1) {
      continue;
    }
    LLM_CHECK_MSG(x >= 0 && y >= 0 && x < config_.position_embedding_size &&
                      y < config_.position_embedding_size,
                  "позиция патча "
                      << i << " (" << x << ", " << y << ") вне таблицы из "
                      << config_.position_embedding_size << " строк");
    real.push_back(static_cast<int32_t>(i));
  }
  const int64_t n = static_cast<int64_t>(real.size());
  LLM_CHECK_MSG(n > 0, "в входе нет ни одного настоящего патча");
  const bool padded = n != total;

  // Вход патча: 2 * (значение - 0.5), без свободного члена, плюс сумма двух
  // строк таблицы (x из первой половины, y из второй).
  Tensor pixels = Tensor::uninitialized(Shape({n, config_.patch_dim()}));
  std::vector<int32_t> ids_x(static_cast<std::size_t>(n));
  std::vector<int32_t> ids_y(static_cast<std::size_t>(n));
  for (int64_t r = 0; r < n; ++r) {
    const int64_t from = real[static_cast<std::size_t>(r)];
    for (int64_t c = 0; c < config_.patch_dim(); ++c) {
      pixels.data()[r * config_.patch_dim() + c] =
          2.0f * (patches.data()[from * config_.patch_dim() + c] - 0.5f);
    }
    ids_x[static_cast<std::size_t>(r)] =
        positions[static_cast<std::size_t>(2 * from)];
    ids_y[static_cast<std::size_t>(r)] =
        static_cast<int32_t>(config_.position_embedding_size) +
        positions[static_cast<std::size_t>(2 * from + 1)];
  }
  Var x = autograd::matmul(Var::constant(pixels), input_proj_);
  x = autograd::add(x,
                    autograd::add(autograd::embedding(position_table_, ids_x),
                                  autograd::embedding(position_table_, ids_y)));

  // Поворот: частоты theta^(-2j / (hd / 2)), j < hd / 4; таблица склеена как
  // [x, x, y, y] по четвертям головы.
  const int64_t quarter = hd / 4;
  Tensor cos_table = Tensor::uninitialized(Shape({n, 1, hd}));
  Tensor sin_table = Tensor::uninitialized(Shape({n, 1, hd}));
  for (int64_t r = 0; r < n; ++r) {
    const double position[2] = {
        static_cast<double>(ids_x[static_cast<std::size_t>(r)]),
        static_cast<double>(ids_y[static_cast<std::size_t>(r)]) -
            static_cast<double>(config_.position_embedding_size)};
    for (int64_t j = 0; j < quarter; ++j) {
      const double frequency =
          std::pow(static_cast<double>(config_.rope_theta),
                   -2.0 * static_cast<double>(j) / static_cast<double>(hd / 2));
      for (int axis = 0; axis < 2; ++axis) {
        const float c =
            static_cast<float>(std::cos(position[axis] * frequency));
        const float s =
            static_cast<float>(std::sin(position[axis] * frequency));
        for (int copy = 0; copy < 2; ++copy) {
          const int64_t at = r * hd + (2 * axis + copy) * quarter + j;
          cos_table.data()[at] = c;
          sin_table.data()[at] = s;
        }
      }
    }
  }
  const Var cos = Var::constant(cos_table);
  const Var sin = Var::constant(sin_table);
  const auto rotate = [&](const Var& v) {
    return autograd::add(autograd::mul(v, cos),
                         autograd::mul(rotate_quarters(v), sin));
  };
  const Var unit = Var::constant(Tensor::full(Shape({hd}), 1.0f));
  const int64_t groups = heads / kv_heads;
  // Головы ключей повторяются по группам: голова запроса h читает ключ
  // h / groups (repeat_kv).
  const auto repeat = [&](const Var& v) {
    if (groups == 1) {
      return v;
    }
    std::vector<Var> parts;
    for (int64_t g = 0; g < kv_heads; ++g) {
      for (int64_t r = 0; r < groups; ++r) {
        parts.push_back(autograd::slice(v, 1, g, 1));
      }
    }
    return autograd::cat(parts, 1);
  };
  const auto head_major = [&](const Var& t) {
    return autograd::permute(t, {1, 0, 2});  // (голов, n, hd)
  };

  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    const Block& b = blocks_[i];
    const Var h = rms(x, b.input_norm, config_.rms_norm_eps);
    Var q = autograd::reshape(apply(b.q, h), Shape({n, heads, hd}));
    Var kk = autograd::reshape(apply(b.k, h), Shape({n, kv_heads, hd}));
    Var v = autograd::reshape(apply(b.v, h), Shape({n, kv_heads, hd}));
    q = rotate(rms(q, b.q_norm, config_.rms_norm_eps));
    kk = rotate(rms(kk, b.k_norm, config_.rms_norm_eps));
    v = rms(v, unit, config_.rms_norm_eps);  // нормировка значения без веса
    // Оценки без масштаба (scaling = 1.0); двунаправленно по настоящим патчам.
    const Var scores = autograd::matmul(
        head_major(q), autograd::transpose(head_major(repeat(kk)), 1, 2));
    const Var mixed =
        autograd::matmul(autograd::softmax(scores), head_major(repeat(v)));
    const Var attended = autograd::reshape(autograd::permute(mixed, {1, 0, 2}),
                                           Shape({n, heads * hd}));
    x = autograd::add(x, rms(apply(b.o, attended), b.post_attention_norm,
                             config_.rms_norm_eps));
    const Var m = rms(x, b.pre_feedforward_norm, config_.rms_norm_eps);
    const Var inner =
        autograd::mul(autograd::gelu(apply(b.gate, m)), apply(b.up, m));
    x = autograd::add(x, rms(apply(b.down, inner), b.post_feedforward_norm,
                             config_.rms_norm_eps));
  }

  // Пулер. Без свёртки (k = 1) ячейки — сами патчи в исходном порядке; иначе
  // ячейка получает среднее патчей своего квадрата k x k, номер ячейки —
  // x / k + (max_x / k) * (y / k), где max_x — наибольшая настоящая x плюс
  // один (_avg_pool_by_positions). Заполнители у них попадают в ячейку 0 с
  // нулевым вкладом, поэтому при наличии заполнителей ячейка 0 «заполнена»
  // всегда.
  Var pooled;
  std::vector<int64_t> kept;
  if (k == 1) {
    pooled = x;
    for (int64_t r = 0; r < n; ++r) {
      kept.push_back(real[static_cast<std::size_t>(r)]);
    }
  } else {
    int32_t max_x = 0;
    for (int64_t r = 0; r < n; ++r) {
      max_x = std::max(max_x, ids_x[static_cast<std::size_t>(r)]);
    }
    const int64_t row_cells = (max_x + 1) / k;
    Tensor weights = Tensor::zeros(Shape({length, n}));
    std::vector<char> filled(static_cast<std::size_t>(length), 0);
    filled[0] = padded ? 1 : 0;
    for (int64_t r = 0; r < n; ++r) {
      const int64_t cell = ids_x[static_cast<std::size_t>(r)] / k +
                           row_cells * ((ids_y[static_cast<std::size_t>(r)] -
                                         config_.position_embedding_size) /
                                        k);
      LLM_CHECK_MSG(cell < length, "патч " << real[static_cast<std::size_t>(r)]
                                           << " попал в ячейку " << cell
                                           << " при " << length << " ячейках");
      weights.data()[cell * n + r] = 1.0f / static_cast<float>(k * k);
      filled[static_cast<std::size_t>(cell)] = 1;
    }
    pooled = autograd::matmul(Var::constant(weights), x);
    for (int64_t cell = 0; cell < length; ++cell) {
      if (filled[static_cast<std::size_t>(cell)]) {
        kept.push_back(cell);
      }
    }
  }
  std::vector<int32_t> rows(kept.begin(), kept.end());
  Var out =
      autograd::mul_scalar(k == 1 ? pooled : autograd::take_rows(pooled, rows),
                           std::sqrt(static_cast<float>(e)));
  if (config_.standardize) {
    out = autograd::mul(autograd::sub(out, std_bias_), std_scale_);
  }
  if (cells != nullptr) {
    *cells = kept;
  }
  return out;
}

Var Gemma4VisionEncoder::encode_frames(
    const std::vector<Tensor>& patches,
    const std::vector<std::vector<int32_t>>& positions,
    std::vector<int64_t>* frame_counts) const {
  LLM_CHECK_MSG(
      !patches.empty() && patches.size() == positions.size(),
      "кадров " << patches.size() << ", позиций для " << positions.size());
  std::vector<Var> parts;
  if (frame_counts != nullptr) {
    frame_counts->clear();
  }
  for (std::size_t f = 0; f < patches.size(); ++f) {
    const Var rows = encode(patches[f], positions[f]);
    parts.push_back(rows);
    if (frame_counts != nullptr) {
      frame_counts->push_back(rows.shape().dim(0));
    }
  }
  return parts.size() == 1 ? parts[0] : autograd::cat(parts, 0);
}

Var Gemma4VisionEncoder::embed(const Var& hidden) const {
  // Gemma4MultimodalEmbedder: RMSNorm без веса, затем матрица.
  const Var unit =
      Var::constant(Tensor::full(Shape({config_.hidden_size}), 1.0f));
  return autograd::matmul(rms(hidden, unit, config_.rms_norm_eps),
                          embedding_projection_);
}

std::vector<VisionParameter> Gemma4VisionEncoder::tower_parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value, bool transpose,
                       bool merge = false) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    p.merge_leading = merge;
    out.push_back(p);
  };
  add("patch_embedder.input_proj.weight", &input_proj_, true);
  add("patch_embedder.position_embedding_table", &position_table_, false, true);
  for (std::size_t l = 0; l < blocks_.size(); ++l) {
    Block& b = blocks_[l];
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    const auto linear = [&](const std::string& name, Linear* lin) {
      add(p + name + ".linear.weight", &lin->weight, true);
      if (config_.use_clipped_linears) {
        add(p + name + ".input_min", &lin->input_min, false);
        add(p + name + ".input_max", &lin->input_max, false);
        add(p + name + ".output_min", &lin->output_min, false);
        add(p + name + ".output_max", &lin->output_max, false);
      }
    };
    linear("self_attn.q_proj", &b.q);
    linear("self_attn.k_proj", &b.k);
    linear("self_attn.v_proj", &b.v);
    linear("self_attn.o_proj", &b.o);
    add(p + "self_attn.q_norm.weight", &b.q_norm, false);
    add(p + "self_attn.k_norm.weight", &b.k_norm, false);
    linear("mlp.gate_proj", &b.gate);
    linear("mlp.up_proj", &b.up);
    linear("mlp.down_proj", &b.down);
    add(p + "input_layernorm.weight", &b.input_norm, false);
    add(p + "post_attention_layernorm.weight", &b.post_attention_norm, false);
    add(p + "pre_feedforward_layernorm.weight", &b.pre_feedforward_norm, false);
    add(p + "post_feedforward_layernorm.weight", &b.post_feedforward_norm,
        false);
  }
  if (config_.standardize) {
    add("std_bias", &std_bias_, false);
    add("std_scale", &std_scale_, false);
  }
  return out;
}

std::vector<VisionParameter> Gemma4VisionEncoder::embedder_parameters() {
  std::vector<VisionParameter> out;
  VisionParameter p;
  p.name = "embedding_projection.weight";
  p.value = &embedding_projection_;
  p.transpose = true;
  out.push_back(p);
  return out;
}

}  // namespace nn
}  // namespace llm
