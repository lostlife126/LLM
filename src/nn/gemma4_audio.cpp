// Звуковая башня Gemma 4 (см. nn/gemma4_audio.h за общим описанием).
//
// Порядок файла: помощники, проверка описания, конструктор (веса в порядке
// прохода), ограничиваемая матрица, полублок FFN, свёртка как «развернуть и
// умножить», внимание, encode, проектор, перечень параметров для файла.
#include "nn/gemma4_audio.h"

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

Var make_bound(float value) {
  return Var::constant(Tensor::full(Shape({1}), value));
}

Var rms(const Var& x, const Var& weight, float eps) {
  return autograd::rms_norm(x, weight, eps, false);
}

// torch.clamp(x, -c, c).
Var clip(const Var& x, float c) {
  if (!(c > 0.0f) || !std::isfinite(c)) return x;
  return autograd::neg(
      autograd::clamp_min(autograd::neg(autograd::clamp_min(x, -c)), -c));
}

// torch.clamp(x, lo, hi) с бесконечными границами «как нет».
Var clamp_between(const Var& x, float low, float high) {
  Var out = x;
  if (std::isfinite(low)) out = autograd::clamp_min(out, low);
  if (std::isfinite(high))
    out = autograd::neg(autograd::clamp_min(autograd::neg(out), -high));
  return out;
}

// Свёртка как «развернуть окрестности и умножить» над строками (h * w, c) с
// дополнением по краям поровну; ядро (kh * kw * c, выход), строка в порядке
// (ky, kx, канал).
Var conv_rows(const Var& x, int64_t h, int64_t w, const Var& weight, int64_t kh,
              int64_t kw, int64_t stride, int64_t pad, int64_t* out_h,
              int64_t* out_w) {
  const int64_t c = x.shape().dim(1);
  *out_h = (h + 2 * pad - kh) / stride + 1;
  *out_w = (w + 2 * pad - kw) / stride + 1;
  LLM_CHECK_MSG(*out_h >= 1 && *out_w >= 1, "вход короче ядра свёртки");
  LLM_CHECK_MSG(
      weight.shape().dim(0) == kh * kw * c,
      "ядро " << weight.shape() << " не подходит к " << c << " каналам");
  const Var padded =
      autograd::cat({x, Var::constant(Tensor::zeros(Shape({1, c})))}, 0);
  std::vector<int32_t> indices;
  indices.reserve(static_cast<std::size_t>(*out_h * *out_w * kh * kw));
  for (int64_t oy = 0; oy < *out_h; ++oy)
    for (int64_t ox = 0; ox < *out_w; ++ox)
      for (int64_t ky = 0; ky < kh; ++ky)
        for (int64_t kx = 0; kx < kw; ++kx) {
          const int64_t iy = oy * stride - pad + ky;
          const int64_t ix = ox * stride - pad + kx;
          indices.push_back(static_cast<int32_t>(
              (iy >= 0 && iy < h && ix >= 0 && ix < w) ? iy * w + ix : h * w));
        }
  const Var gathered = autograd::reshape(autograd::take_rows(padded, indices),
                                         Shape({*out_h * *out_w, kh * kw * c}));
  return autograd::matmul(gathered, weight);
}

}  // namespace

void Gemma4AudioConfig::validate() const {
  LLM_CHECK_MSG(hidden_size >= 1 && num_hidden_layers >= 1 &&
                    num_attention_heads >= 1 &&
                    hidden_size % num_attention_heads == 0,
                "hidden_size " << hidden_size << " не делится на число голов "
                               << num_attention_heads);
  LLM_CHECK_MSG(conv_kernel_size >= 1 && attention_chunk_size >= 1 &&
                    attention_context_left >= 1 &&
                    attention_context_right >= 0 && output_proj_dims >= 1 &&
                    text_hidden >= 1 && subsampling_conv_channels[0] >= 4 &&
                    subsampling_conv_channels[0] % 4 == 0 &&
                    subsampling_conv_channels[1] >= 1,
                "размеры звуковой башни Gemma 4 не годятся");
  LLM_CHECK_MSG(
      attention_logit_cap > 0.0f && std::isfinite(attention_logit_cap),
      "предел оценок внимания " << attention_logit_cap);
  LLM_CHECK_MSG(rms_norm_eps > 0.0f && std::isfinite(rms_norm_eps),
                "eps нормировки " << rms_norm_eps);
  // rel_shift у них переносит строки сигнала в соседний слот, если блок
  // длиннее, чем строк сигнала плюс запас; тогда запрос получил бы позиционную
  // добавку, зависящую от номера в блоке. Наш пересчёт «по запросам» этого не
  // умеет и для таких настроек отказывает (у выпущенных chunk 12, контекст 24).
  LLM_CHECK_MSG(attention_chunk_size <= context_size() + 2 - relative_rows(),
                "блок внимания "
                    << attention_chunk_size << " при контексте "
                    << context_size()
                    << ": rel_shift у них здесь заворачивает строки "
                       "сигнала, а это мы не воспроизводим");
}

Gemma4AudioEncoder::Gemma4AudioEncoder(const Gemma4AudioConfig& config,
                                       uint64_t seed)
    : config_(config) {
  config_.validate();
  Rng rng(seed);
  const int64_t h = config_.hidden_size;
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
  int64_t in_channels = 1;
  for (int i = 0; i < 2; ++i) {
    conv_weight_[i] = make_weight(
        Shape({3 * 3 * in_channels, config_.subsampling_conv_channels[i]}),
        &rng, "conv");
    conv_norm_[i] =
        make_ones(config_.subsampling_conv_channels[i], "conv_norm");
    in_channels = config_.subsampling_conv_channels[i];
  }
  input_proj_ = make_weight(Shape({(config_.subsampling_conv_channels[0] / 4) *
                                       config_.subsampling_conv_channels[1],
                                   h}),
                            &rng, "input_proj");
  for (int64_t l = 0; l < config_.num_hidden_layers; ++l) {
    Block b;
    for (FeedForward* f : {&b.ff1, &b.ff2}) {
      f->first = linear(h, 4 * h, "ffw1");
      f->second = linear(4 * h, h, "ffw2");
      f->pre_norm = make_ones(h, "ffw_pre");
      f->post_norm = make_ones(h, "ffw_post");
    }
    b.q = linear(h, h, "q");
    b.k = linear(h, h, "k");
    b.v = linear(h, h, "v");
    b.post = linear(h, h, "post");
    b.relative_k = make_weight(Shape({h, h}), &rng, "relative_k");
    b.per_dim_scale = Var::leaf(Tensor::zeros(Shape({config_.head_dim()})),
                                true, "per_dim_scale");
    b.linear_start = linear(h, 2 * h, "linear_start");
    b.linear_end = linear(h, h, "linear_end");
    b.depthwise = make_weight(Shape({h, config_.conv_kernel_size}), &rng, "dw");
    b.conv_pre_norm = make_ones(h, "conv_pre");
    b.conv_norm = make_ones(h, "conv_norm");
    b.norm_pre_attn = make_ones(h, "norm_pre_attn");
    b.norm_post_attn = make_ones(h, "norm_post_attn");
    b.norm_out = make_ones(h, "norm_out");
    blocks_.push_back(b);
  }
  output_weight_ =
      make_weight(Shape({h, config_.output_proj_dims}), &rng, "output_proj");
  output_bias_ = Var::leaf(Tensor::zeros(Shape({config_.output_proj_dims})),
                           true, "output_bias");
  embedding_projection_ =
      make_weight(Shape({config_.output_proj_dims, config_.text_hidden}), &rng,
                  "embedding_projection");
}

Var Gemma4AudioEncoder::apply(const Linear& linear, const Var& x) const {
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

Var Gemma4AudioEncoder::feed_forward(const FeedForward& ff,
                                     const Var& x) const {
  // Gemma4AudioFeedForward: ограничение, норма, 4x, SiLU, обратно, ограничение,
  // норма, вес остатка и остаток. Нормы у них здесь без eps из описания:
  // умолчание 1e-6.
  const float clipping = config_.gradient_clipping;
  Var y = rms(clip(x, clipping), ff.pre_norm, 1e-6f);
  y = apply(ff.second, autograd::silu(apply(ff.first, y)));
  y = rms(clip(y, clipping), ff.post_norm, 1e-6f);
  return autograd::add(x, autograd::mul_scalar(y, config_.residual_weight));
}

Var Gemma4AudioEncoder::attention(const Block& b, const Var& x,
                                  const std::vector<char>& invalid) const {
  const int64_t t = x.shape().dim(0);
  const int64_t heads = config_.num_attention_heads;
  const int64_t hd = config_.head_dim();
  const int64_t hidden = config_.hidden_size;
  const int64_t past = config_.max_past();
  const int64_t future = config_.attention_context_right;
  const int64_t slots = past + future + 1;
  const int64_t rows = config_.relative_rows();

  // q * (hd^-0.5 / ln 2) * softplus(per_dim_scale), k * ln(1 + e) / ln 2.
  const float q_scale = static_cast<float>(
      std::pow(static_cast<double>(hd), -0.5) / std::log(2.0));
  const float k_scale =
      static_cast<float>(std::log(1.0 + std::exp(1.0)) / std::log(2.0));
  Var q = autograd::reshape(apply(b.q, x), Shape({t, heads, hd}));
  q = autograd::mul(autograd::mul_scalar(q, q_scale),
                    autograd::softplus(b.per_dim_scale));
  const Var k = autograd::mul_scalar(apply(b.k, x), k_scale);
  const Var v = apply(b.v, x);

  // Слот f запроса i — ключ j = i - (past - f): от самого далёкого прошлого к
  // самому далёкому будущему. Вне входа и у заполнителей — нулевая строка и
  // закрытая оценка.
  std::vector<int32_t> indices;
  indices.reserve(static_cast<std::size_t>(t * slots));
  Tensor keep = Tensor::zeros(Shape({1, t, slots}));
  for (int64_t i = 0; i < t; ++i)
    for (int64_t f = 0; f < slots; ++f) {
      const int64_t j = i - (past - f);
      const bool inside =
          j >= 0 && j < t && !invalid[static_cast<std::size_t>(j)];
      indices.push_back(static_cast<int32_t>(j >= 0 && j < t ? j : t));
      if (inside) keep.data()[i * slots + f] = 1.0f;
    }
  const auto windows = [&](const Var& rows_in) {
    const Var padded = autograd::cat(
        {rows_in, Var::constant(Tensor::zeros(Shape({1, hidden})))}, 0);
    const Var g = autograd::reshape(autograd::take_rows(padded, indices),
                                    Shape({t, slots, heads, hd}));
    return autograd::reshape(autograd::permute(g, {2, 0, 1, 3}),
                             Shape({heads * t, slots, hd}));
  };
  const Var key_windows = windows(k);
  const Var value_windows = windows(v);

  const Var query_heads = autograd::permute(q, {1, 0, 2});  // (heads, t, hd)
  const Var content = autograd::reshape(
      autograd::matmul(
          autograd::reshape(query_heads, Shape({heads * t, 1, hd})),
          autograd::transpose(key_windows, -2, -1)),
      Shape({heads, t, slots}));

  // Позиционная часть. Строка r сигнала — позиция context/2 - r, синусы
  // первой половины каналов, косинусы второй, частоты от 1 до 1e-4. Слот f
  // берёт строку f, если она есть (f < rows), иначе нуль: так результат
  // rel_shift у них (разбор — в gemma4_audio.h и в тесте).
  const int64_t timescales = hidden / 2;
  const double increment =
      std::log(1.0e4) /
      static_cast<double>(std::max<int64_t>(timescales - 1, 1));
  Tensor signal = Tensor::zeros(Shape({rows, hidden}));
  for (int64_t r = 0; r < rows; ++r) {
    const double position = static_cast<double>(config_.context_size() / 2 - r);
    for (int64_t i = 0; i < timescales; ++i) {
      const float inv =
          std::exp(static_cast<float>(i) * -static_cast<float>(increment));
      const float scaled = static_cast<float>(position) * inv;
      signal.data()[r * hidden + i] = std::sin(scaled);
      signal.data()[r * hidden + timescales + i] = std::cos(scaled);
    }
  }
  const Var projected =
      autograd::reshape(autograd::matmul(Var::constant(signal), b.relative_k),
                        Shape({rows, heads, hd}));
  const Var position =
      autograd::permute(projected, {1, 2, 0});  // (heads, hd, rows)
  Var positional = autograd::matmul(query_heads, position);  // (heads, t, rows)
  if (rows < slots) {
    positional = autograd::cat(
        {positional,
         Var::constant(Tensor::zeros(Shape({heads, t, slots - rows})))},
        2);
  } else if (rows > slots) {
    positional = autograd::slice(positional, 2, 0, slots);
  }

  Var logits = autograd::add(content, positional);
  logits = autograd::softcap(logits, 1.0f, config_.attention_logit_cap);
  // masked_fill: закрытые слоты получают значение, а не прибавку.
  Tensor closed = Tensor::zeros(Shape({1, t, slots}));
  for (int64_t i = 0; i < closed.numel(); ++i)
    closed.data()[i] =
        (1.0f - keep.data()[i]) * config_.attention_invalid_logits_value;
  logits = autograd::add(autograd::mul(logits, Var::constant(keep)),
                         Var::constant(closed));
  const Var weights = autograd::softmax(logits);
  const Var mixed = autograd::matmul(
      autograd::reshape(weights, Shape({heads * t, 1, slots})), value_windows);
  const Var merged = autograd::reshape(
      autograd::permute(autograd::reshape(mixed, Shape({heads, t, hd})),
                        {1, 0, 2}),
      Shape({t, hidden}));

  // Запрос, у которого закрыты ВСЕ слоты (заполнитель или хвост без настоящих
  // ключей), у них всё равно получает ответ: masked_fill ставит одно и то же
  // число на весь контекст блока, softmax равномерен, и ответ — среднее
  // значений по chunk + past + future позициям блока (вне входа нули). Он
  // попадёт в следующие слои через причинную свёртку, поэтому воспроизводится
  // точно.
  const int64_t chunk = config_.attention_chunk_size;
  const int64_t context = config_.context_size();
  Tensor fallback = Tensor::zeros(Shape({t, t}));
  Tensor open = Tensor::zeros(Shape({t, 1}));
  Tensor closed_rows = Tensor::zeros(Shape({t, 1}));
  bool any_closed = false;
  for (int64_t i = 0; i < t; ++i) {
    bool any_open = false;
    for (int64_t f = 0; f < slots; ++f)
      any_open = any_open || keep.data()[i * slots + f] != 0.0f;
    open.data()[i] = any_open ? 1.0f : 0.0f;
    if (any_open) continue;
    any_closed = true;
    closed_rows.data()[i] = 1.0f;
    const int64_t block_start = (i / chunk) * chunk;
    for (int64_t j = 0; j < context; ++j) {
      const int64_t key = block_start - past + j;
      if (key >= 0 && key < t)
        fallback.data()[i * t + key] = 1.0f / static_cast<float>(context);
    }
  }
  Var result = merged;
  if (any_closed) {
    result = autograd::add(
        autograd::mul(merged, Var::constant(open)),
        autograd::mul(autograd::matmul(Var::constant(fallback), v),
                      Var::constant(closed_rows)));
  }
  return apply(b.post, result);
}

Var Gemma4AudioEncoder::encode(const Tensor& mel,
                               const std::vector<char>& invalid,
                               std::vector<char>* out_invalid) const {
  LLM_CHECK_MSG(mel.rank() == 2 && mel.dim(1) == config_.input_feat_size(),
                "мел-кадры " << mel.shape() << ", ждали (кадры, "
                             << config_.input_feat_size() << ")");
  const int64_t frames = mel.dim(0);
  LLM_CHECK_MSG(
      static_cast<int64_t>(invalid.size()) == frames,
      "маска из " << invalid.size() << " при " << frames << " кадрах");
  LLM_CHECK(out_invalid != nullptr);

  // Свёртки: кадры-заполнители обнуляются перед каждой, маска прореживается
  // каждым вторым; LayerNorm — по каналам в каждой точке (время, частота).
  Var x =
      Var::constant(mel.contiguous().reshape(Shape({frames * mel.dim(1), 1})));
  int64_t t = frames;
  int64_t f = config_.input_feat_size();
  std::vector<char> mask = invalid;
  for (int i = 0; i < 2; ++i) {
    Tensor valid = Tensor::zeros(Shape({t * f, 1}));
    for (int64_t r = 0; r < t; ++r)
      for (int64_t c = 0; c < f; ++c)
        valid.data()[r * f + c] =
            mask[static_cast<std::size_t>(r)] ? 0.0f : 1.0f;
    x = autograd::mul(x, Var::constant(valid));
    int64_t out_t = 0;
    int64_t out_f = 0;
    const Var conv =
        conv_rows(x, t, f, conv_weight_[i], 3, 3, 2, 1, &out_t, &out_f);
    const int64_t channels = config_.subsampling_conv_channels[i];
    x = autograd::relu(autograd::layer_norm(
        conv, conv_norm_[i], Var::constant(Tensor::zeros(Shape({channels}))),
        config_.rms_norm_eps));
    std::vector<char> next;
    for (std::size_t r = 0; r < mask.size(); r += 2) next.push_back(mask[r]);
    mask = next;
    t = out_t;
    f = out_f;
  }
  LLM_CHECK_EQ(static_cast<int64_t>(mask.size()), t);
  x = autograd::matmul(
      autograd::reshape(x,
                        Shape({t, f * config_.subsampling_conv_channels[1]})),
      input_proj_);

  const float clipping = config_.gradient_clipping;
  const float eps = config_.rms_norm_eps;
  for (const Block& b : blocks_) {
    Var h = feed_forward(b.ff1, x);
    {
      const Var residual = h;
      Var y = rms(clip(h, clipping), b.norm_pre_attn, 1e-6f);
      y = attention(b, y, mask);
      y = rms(clip(y, clipping), b.norm_post_attn, 1e-6f);
      h = autograd::add(y, residual);
    }
    {
      // Лёгкая свёртка: заполнители здесь не обнуляются (у них нет маски).
      const Var residual = h;
      Var y = rms(h, b.conv_pre_norm, eps);
      y = apply(b.linear_start, y);
      const int64_t hidden = config_.hidden_size;
      y = autograd::mul(
          autograd::slice(y, 1, 0, hidden),
          autograd::sigmoid(autograd::slice(y, 1, hidden, hidden)));
      y = autograd::reshape(
          autograd::causal_conv1d(autograd::reshape(y, Shape({1, t, hidden})),
                                  b.depthwise),
          Shape({t, hidden}));
      y = rms(clip(y, clipping), b.conv_norm, eps);
      y = apply(b.linear_end, autograd::silu(y));
      h = autograd::add(y, residual);
    }
    h = feed_forward(b.ff2, h);
    x = rms(clip(h, clipping), b.norm_out, 1e-6f);
  }
  *out_invalid = mask;
  return autograd::add(autograd::matmul(x, output_weight_), output_bias_);
}

Var Gemma4AudioEncoder::embed(const Var& hidden) const {
  const Var unit =
      Var::constant(Tensor::full(Shape({config_.output_proj_dims}), 1.0f));
  return autograd::matmul(rms(hidden, unit, config_.rms_norm_eps),
                          embedding_projection_);
}

std::vector<VisionParameter> Gemma4AudioEncoder::tower_parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value, bool transpose,
                       bool conv_taps = false, bool merge = false) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    p.conv_taps = conv_taps;
    p.merge_leading = merge;
    out.push_back(p);
  };
  for (int i = 0; i < 2; ++i) {
    const std::string base =
        "subsample_conv_projection.layer" + std::to_string(i);
    add(base + ".conv.weight", &conv_weight_[i], false, true);
    add(base + ".norm.weight", &conv_norm_[i], false);
  }
  add("subsample_conv_projection.input_proj_linear.weight", &input_proj_, true);
  for (std::size_t l = 0; l < blocks_.size(); ++l) {
    Block& b = blocks_[l];
    const std::string p = "layers." + std::to_string(l) + ".";
    const auto linear = [&](const std::string& name, Linear* lin) {
      add(p + name + ".linear.weight", &lin->weight, true);
      if (config_.use_clipped_linears) {
        add(p + name + ".input_min", &lin->input_min, false);
        add(p + name + ".input_max", &lin->input_max, false);
        add(p + name + ".output_min", &lin->output_min, false);
        add(p + name + ".output_max", &lin->output_max, false);
      }
    };
    const auto ffw = [&](const std::string& name, FeedForward* f) {
      linear(name + ".ffw_layer_1", &f->first);
      linear(name + ".ffw_layer_2", &f->second);
      add(p + name + ".pre_layer_norm.weight", &f->pre_norm, false);
      add(p + name + ".post_layer_norm.weight", &f->post_norm, false);
    };
    ffw("feed_forward1", &b.ff1);
    linear("self_attn.q_proj", &b.q);
    linear("self_attn.k_proj", &b.k);
    linear("self_attn.v_proj", &b.v);
    linear("self_attn.post", &b.post);
    add(p + "self_attn.relative_k_proj.weight", &b.relative_k, true);
    add(p + "self_attn.per_dim_scale", &b.per_dim_scale, false);
    linear("lconv1d.linear_start", &b.linear_start);
    add(p + "lconv1d.depthwise_conv1d.weight", &b.depthwise, false, false,
        true);
    add(p + "lconv1d.pre_layer_norm.weight", &b.conv_pre_norm, false);
    add(p + "lconv1d.conv_norm.weight", &b.conv_norm, false);
    linear("lconv1d.linear_end", &b.linear_end);
    ffw("feed_forward2", &b.ff2);
    add(p + "norm_pre_attn.weight", &b.norm_pre_attn, false);
    add(p + "norm_post_attn.weight", &b.norm_post_attn, false);
    add(p + "norm_out.weight", &b.norm_out, false);
  }
  add("output_proj.weight", &output_weight_, true);
  add("output_proj.bias", &output_bias_, false);
  return out;
}

std::vector<VisionParameter> Gemma4AudioEncoder::embedder_parameters() {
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
