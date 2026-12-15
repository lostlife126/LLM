// Звуковая башня Gemma 3n (см. nn/gemma3n_audio.h за общим описанием).
//
// Файл устроен так: сначала мелкие помощники (инициализация, RMSNorm,
// ограничение значений, накопительная сумма), потом свёртки (conv_rows) и
// накопительная групповая нормировка, потом Gemma3nAudioEncoder: конструктор
// (заводит все веса в порядке прохода), attention (локальное внимание), encode
// (весь проход), проекторы и перечень параметров для чтения файла.
//
// Единый принцип: всё, что у них сделано ради XLA и TPU (блоки по 12 запросов,
// относительный сдвиг через дополнение и перестановку, батч), у нас записано
// проще, но даёт те же числа; доказательством служит тест
// Gemma3nAudio.EncoderMatchesBlockwiseReferenceWithMaskAndClipping, где
// эталон написан по их коду буквально.
#include "nn/gemma3n_audio.h"

#include <algorithm>
#include <cmath>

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
  Tensor t = Tensor::zeros(Shape({n}));
  for (int64_t i = 0; i < n; ++i) t.data()[i] = 1.0f;
  return Var::leaf(t, true, name);
}

// RMSNorm Gemma3nRMSNorm: x * (mean(x^2) + eps)^-0.5 * вес, вес — множитель
// (не 1 + вес): так у них в этом классе.
Var rms(const Var& x, const Var& weight, float eps) {
  return autograd::rms_norm(x, weight, eps, false);
}

// torch.clamp(x, -c, c) через те операции, что у нас есть: max(x, -c) и
// зеркально. Нулевой предел — «не ограничивать».
Var clip(const Var& x, float c) {
  if (c <= 0.0f) return x;
  return autograd::neg(
      autograd::clamp_min(autograd::neg(autograd::clamp_min(x, -c)), -c));
}

// Нижнетреугольная матрица из единиц (n, n): накопительная сумма по времени
// записана как умножение на неё. Накопительной суммы по оси в автограде нет,
// а матричное умножение в нём есть и дифференцируется; длины здесь —
// десятки-сотни шагов, так что матрица n x n ничего не стоит.
Var lower_ones(int64_t n) {
  Tensor t = Tensor::zeros(Shape({n, n}));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j <= i; ++j) t.data()[i * n + j] = 1.0f;
  return Var::constant(t);
}

}  // namespace

void Gemma3nAudioConfig::validate() const {
  LLM_CHECK_MSG(hidden_size >= 1 && conf_num_attention_heads >= 1 &&
                    hidden_size % conf_num_attention_heads == 0,
                "hidden_size " << hidden_size << " не делится на число голов "
                               << conf_num_attention_heads);
  LLM_CHECK_MSG(conf_num_hidden_layers >= 1 && conf_conv_kernel_size >= 1 &&
                    conf_reduction_factor >= 1 && input_feat_size >= 1 &&
                    conf_attention_chunk_size >= 1 &&
                    conf_attention_context_left >= 0 &&
                    conf_attention_context_right >= 0 && text_hidden >= 1 &&
                    vocab_size >= 1,
                "размеры звуковой башни должны быть положительными");
  for (int i = 0; i < 2; ++i) {
    LLM_CHECK_MSG(sscp_channels[i] >= 1 && sscp_kernel[i][0] >= 1 &&
                      sscp_kernel[i][1] >= 1 && sscp_stride[i][0] >= 1 &&
                      sscp_stride[i][1] >= 1,
                  "параметры свёртки " << i << " не положительны");
  }
  LLM_CHECK_MSG(conf_attention_logit_cap > 0.0f, "предел логитов внимания");
}

Gemma3nAudioEncoder::Gemma3nAudioEncoder(const Gemma3nAudioConfig& config,
                                         uint64_t seed)
    : config_(config) {
  config_.validate();
  Rng rng(seed);
  const int64_t h = config_.hidden_size;
  int64_t freq = config_.input_feat_size;
  int64_t in_channels = 1;
  for (int i = 0; i < 2; ++i) {
    const int64_t kh = config_.sscp_kernel[i][0];
    const int64_t kw = config_.sscp_kernel[i][1];
    conv_weight_[i] = make_weight(
        Shape({kh * kw * in_channels, config_.sscp_channels[i]}), &rng, "conv");
    conv_norm_[i] = make_ones(config_.sscp_channels[i], "conv_norm");
    freq = (freq + 2 - kw) / config_.sscp_stride[i][1] + 1;
    in_channels = config_.sscp_channels[i];
  }
  input_proj_ = make_weight(Shape({freq * in_channels, h}), &rng, "input_proj");
  for (int64_t l = 0; l < config_.conf_num_hidden_layers; ++l) {
    Block b;
    for (FeedForward* f : {&b.start, &b.end}) {
      f->pre_norm = make_ones(h, "ffw_pre");
      f->w1 = make_weight(Shape({h, 4 * h}), &rng, "ffw1");
      f->w2 = make_weight(Shape({4 * h, h}), &rng, "ffw2");
      f->post_norm = make_ones(h, "ffw_post");
    }
    b.attn_pre_norm = make_ones(h, "attn_pre");
    b.q = make_weight(Shape({h, h}), &rng, "q");
    b.k = make_weight(Shape({h, h}), &rng, "k");
    b.v = make_weight(Shape({h, h}), &rng, "v");
    b.per_dim_scale = Var::leaf(Tensor::zeros(Shape({config_.head_dim()})),
                                true, "per_dim_scale");
    b.pos_proj = make_weight(Shape({h, h}), &rng, "pos_proj");
    b.post = make_weight(Shape({h, h}), &rng, "post");
    b.attn_post_norm = make_ones(h, "attn_post");
    b.conv_pre_norm = make_ones(h, "conv_pre");
    b.linear_start = make_weight(Shape({h, 2 * h}), &rng, "linear_start");
    b.depthwise =
        make_weight(Shape({h, config_.conf_conv_kernel_size}), &rng, "dw");
    b.conv_norm = make_ones(h, "conv_norm");
    b.linear_end = make_weight(Shape({h, h}), &rng, "linear_end");
    b.norm = make_ones(h, "block_norm");
    blocks_.push_back(b);
  }
  embedding_ = make_weight(Shape({config_.vocab_size, h}), &rng, "embedding");
  hard_norm_ = make_ones(h, "hard_norm");
  soft_norm_ = make_ones(h, "soft_norm");
  projection_ = make_weight(Shape({h, config_.text_hidden}), &rng, "proj");
}

namespace {

// Свёртка как «развернуть окрестности и умножить» над строками (h * w, c).
// Дополнение — отдельные величины по сторонам: у них время только снизу
// (reverse_causal), частота по одному с обеих сторон.
Var conv_rows(const Var& x, int64_t h, int64_t w, const Var& weight, int64_t kh,
              int64_t kw, int64_t sh, int64_t sw, int64_t pad_top,
              int64_t pad_bottom, int64_t pad_left, int64_t pad_right,
              int64_t* out_h, int64_t* out_w) {
  const int64_t c = x.shape().dim(1);
  *out_h = (h + pad_top + pad_bottom - kh) / sh + 1;
  *out_w = (w + pad_left + pad_right - kw) / sw + 1;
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
          const int64_t iy = oy * sh - pad_top + ky;
          const int64_t ix = ox * sw - pad_left + kx;
          indices.push_back(static_cast<int32_t>(
              (iy >= 0 && iy < h && ix >= 0 && ix < w) ? iy * w + ix : h * w));
        }
  const Var gathered = autograd::reshape(autograd::take_rows(padded, indices),
                                         Shape({*out_h * *out_w, kh * kw * c}));
  return autograd::matmul(gathered, weight);
}

// Накопительная групповая нормировка (Gemma3nAudioCumulativeGroupNorm) над
// строками (t * f, c): статистики шага времени — по всем (f, c) шага и по всем
// шагам до него. Среднее и дисперсия считаются по накопленным суммам; разность
// для дисперсии берётся от накопленного среднего ТЕКУЩЕГО шага.
Var cumulative_group_norm(const Var& rows, int64_t t, int64_t f, int64_t c,
                          const Var& weight, float eps) {
  const Var x = autograd::reshape(rows, Shape({t, f * c}));
  const Var triangle = lower_ones(t);
  Tensor inverse = Tensor::zeros(Shape({t, 1}));
  for (int64_t i = 0; i < t; ++i)
    inverse.data()[i] =
        1.0f / (static_cast<float>(i + 1) * static_cast<float>(f * c));
  const Var inv = Var::constant(inverse);
  const Var sum = autograd::sum(x, {1}, true);  // (t, 1)
  const Var mean = autograd::mul(autograd::matmul(triangle, sum), inv);
  const Var diff = autograd::sub(x, mean);
  const Var squares = autograd::sum(autograd::mul(diff, diff), {1}, true);
  const Var variance = autograd::mul(autograd::matmul(triangle, squares), inv);
  const Var normed =
      autograd::div(diff, autograd::sqrt(autograd::add_scalar(variance, eps)));
  return autograd::mul(autograd::reshape(normed, Shape({t * f, c})), weight);
}

}  // namespace

Var Gemma3nAudioEncoder::attention(const Block& b, const Var& x,
                                   const std::vector<char>& invalid) const {
  const int64_t t = x.shape().dim(0);
  const int64_t heads = config_.conf_num_attention_heads;
  const int64_t hd = config_.head_dim();
  const int64_t hidden = config_.hidden_size;
  const int64_t left = config_.max_backward();
  const int64_t right = config_.conf_attention_context_right;
  const int64_t slots = left + right + 1;

  // Запросы масштабируются поэлементно: q * (hd^-0.5 / softplus(0)) *
  // softplus(per_dim_scale), где per_dim_scale — обучаемый вектор по
  // измерениям головы. Деление на softplus(0) = ln 2 нужно, чтобы нулевой
  // per_dim_scale давал обычный множитель hd^-0.5 (так сделаны у них).
  const float q_scale = static_cast<float>(
      std::pow(static_cast<double>(hd), -0.5) / std::log(2.0));
  Var q = autograd::reshape(autograd::matmul(x, b.q), Shape({t, heads, hd}));
  q = autograd::mul(autograd::mul_scalar(q, q_scale),
                    autograd::softplus(b.per_dim_scale));
  const Var k = autograd::matmul(x, b.k);
  const Var v = autograd::matmul(x, b.v);

  // Ключ слота f запроса t — позиция j = t - d, d = left - f: слоты идут от
  // самого далёкого прошлого (d = left) к самому далёкому будущему (d =
  // -right), как pos_indices у них. Вне входа и у заполнителей — нулевая строка
  // и закрытая оценка.
  std::vector<int32_t> indices;
  indices.reserve(static_cast<std::size_t>(t * slots));
  Tensor mask = Tensor::zeros(Shape({1, t, slots}));
  const float closed =
      -1e30f;  // как finfo.min у них: строка из закрытых — равномерная
  for (int64_t i = 0; i < t; ++i)
    for (int64_t f = 0; f < slots; ++f) {
      const int64_t j = i - (left - f);
      const bool inside =
          j >= 0 && j < t && !invalid[static_cast<std::size_t>(j)];
      indices.push_back(static_cast<int32_t>(j >= 0 && j < t ? j : t));
      if (!inside) mask.data()[i * slots + f] = closed;
    }
  const auto windows = [&](const Var& rows) {
    const Var padded = autograd::cat(
        {rows, Var::constant(Tensor::zeros(Shape({1, hidden})))}, 0);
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

  // Позиционная часть: синусоидальный сигнал относительного расстояния d
  // (первые hidden/2 каналов — синусы, вторые — косинусы, частоты от 1 до
  // 1e-4 по геометрической прогрессии) проходит через pos_proj и делится на
  // головы; оценка позиции запроса t и ключа j — скалярное произведение
  // запроса на проекцию сигнала расстояния t - j. Сигнал не зависит от
  // входа, поэтому считается один раз на слой для всех slots расстояний.
  const int64_t timescales = hidden / 2;
  const double increment =
      std::log(1.0e4 / 1.0) /
      static_cast<double>(std::max<int64_t>(timescales - 1, 1));
  Tensor signal = Tensor::zeros(Shape({slots, hidden}));
  for (int64_t f = 0; f < slots; ++f) {
    const double d = static_cast<double>(left - f);
    for (int64_t i = 0; i < timescales; ++i) {
      const float inv =
          std::exp(static_cast<float>(i) * -static_cast<float>(increment));
      const float scaled = static_cast<float>(d) * inv;
      signal.data()[f * hidden + i] = std::sin(scaled);
      signal.data()[f * hidden + timescales + i] = std::cos(scaled);
    }
  }
  const Var projected =
      autograd::reshape(autograd::matmul(Var::constant(signal), b.pos_proj),
                        Shape({slots, heads, hd}));
  const Var position =
      autograd::permute(projected, {1, 2, 0});  // (heads, hd, slots)
  const Var positional =
      autograd::matmul(query_heads, position);  // (heads, t, slots)

  Var logits = autograd::add(content, positional);
  logits = autograd::softcap(logits, 1.0f, config_.conf_attention_logit_cap);
  logits = autograd::add(logits, Var::constant(mask));
  const Var weights = autograd::softmax(logits);
  const Var context = autograd::matmul(
      autograd::reshape(weights, Shape({heads * t, 1, slots})), value_windows);
  return autograd::reshape(
      autograd::permute(autograd::reshape(context, Shape({heads, t, hd})),
                        {1, 0, 2}),
      Shape({t, hidden}));
}

Var Gemma3nAudioEncoder::encode(const Tensor& mel,
                                const std::vector<char>& invalid,
                                std::vector<char>* out_invalid) const {
  LLM_CHECK_MSG(mel.rank() == 2 && mel.dim(1) == config_.input_feat_size,
                "мел-кадры " << mel.shape() << ", ждали (кадры, "
                             << config_.input_feat_size << ")");
  const int64_t frames = mel.dim(0);
  LLM_CHECK_MSG(
      static_cast<int64_t>(invalid.size()) == frames,
      "маска из " << invalid.size() << " при " << frames << " кадрах");
  LLM_CHECK(out_invalid != nullptr);

  Var x =
      Var::constant(mel.contiguous().reshape(Shape({frames * mel.dim(1), 1})));
  int64_t t = frames;
  int64_t f = config_.input_feat_size;
  for (int i = 0; i < 2; ++i) {
    const int64_t kh = config_.sscp_kernel[i][0];
    const int64_t kw = config_.sscp_kernel[i][1];
    int64_t out_t = 0;
    int64_t out_f = 0;
    const Var conv =
        conv_rows(x, t, f, conv_weight_[i], kh, kw, config_.sscp_stride[i][0],
                  config_.sscp_stride[i][1], 0, kh - 1, 1, 1, &out_t, &out_f);
    x = autograd::relu(
        cumulative_group_norm(conv, out_t, out_f, config_.sscp_channels[i],
                              conv_norm_[i], config_.sscp_group_norm_eps));
    t = out_t;
    f = out_f;
  }
  x = autograd::matmul(
      autograd::reshape(x, Shape({t, f * config_.sscp_channels[1]})),
      input_proj_);

  // Маска кадров после свёрток. Каждый кадр после двух свёрток шага 2
  // «отвечает» за четыре исходных; заполнителем он считается, если заполнителем
  // был кадр с номером t_sub * 4 (так у них, `gather` по таким индексам). Номер
  // обрезается до последнего кадра: у хвоста свёртки с дополнением снизу
  // дают на один-два кадра больше, чем влезает.
  int64_t stride_product = 1;
  for (int i = 0; i < 2; ++i) stride_product *= config_.sscp_stride[i][0];
  std::vector<char> mask(static_cast<std::size_t>(t));
  for (int64_t i = 0; i < t; ++i)
    mask[static_cast<std::size_t>(i)] = invalid[static_cast<std::size_t>(
        std::min(i * stride_product, frames - 1))];

  const float clipping = config_.gradient_clipping;
  const float eps = config_.rms_norm_eps;
  const auto feed_forward = [&](const FeedForward& ff, const Var& in) {
    Var y = rms(clip(in, clipping), ff.pre_norm, 1e-6f);
    y = autograd::matmul(autograd::silu(autograd::matmul(y, ff.w1)), ff.w2);
    y = rms(clip(y, clipping), ff.post_norm, 1e-6f);
    return autograd::add(in,
                         autograd::mul_scalar(y, config_.conf_residual_weight));
  };
  // Блок конформера: FFN -> внимание -> лёгкая свёртка -> FFN -> RMSNorm.
  // Первый и последний FFN — «макаронная» схема: каждый вносит в остаток по
  // половине (conf_residual_weight), а не целиком.
  for (const Block& b : blocks_) {
    Var h = feed_forward(b.start, x);

    // Внимание: пре-норма, локальное внимание, проекция, пост-норма и сумма с
    // остатком (норма стоит на выходе подслоя, как у Gemma, а не на остатке).
    {
      const Var normed = rms(clip(h, clipping), b.attn_pre_norm, 1e-6f);
      Var out = attention(b, normed, mask);
      out = autograd::matmul(out, b.post);
      out = rms(clip(out, clipping), b.attn_post_norm, 1e-6f);
      h = autograd::add(h, out);
    }

    // Лёгкая свёртка: пре-норма, линейное расширение вдвое, GLU (первая
    // половина умножается на сигмоиду второй), depthwise-свёртка по времени,
    // ограничение, норма, SiLU, линейный выход и остаток. Кадры-заполнители
    // обнуляются на входе: иначе причинная свёртка протаскивала бы мусор
    // заполнителя в следующие настоящие кадры (это видно, только если
    // заполнитель не в хвосте, — тест ставит дырку посередине). Остаток берётся
    // от обнулённого входа: у заполнителей он и так обнуляется на выходе.
    {
      Tensor valid = Tensor::zeros(Shape({t, 1}));
      for (int64_t i = 0; i < t; ++i)
        valid.data()[i] = mask[static_cast<std::size_t>(i)] ? 0.0f : 1.0f;
      const Var masked = autograd::mul(h, Var::constant(valid));
      Var y = rms(masked, b.conv_pre_norm, eps);
      y = autograd::matmul(y, b.linear_start);
      const int64_t hidden = config_.hidden_size;
      y = autograd::mul(
          autograd::slice(y, 1, 0, hidden),
          autograd::sigmoid(autograd::slice(y, 1, hidden, hidden)));
      y = autograd::reshape(
          autograd::causal_conv1d(autograd::reshape(y, Shape({1, t, hidden})),
                                  b.depthwise),
          Shape({t, hidden}));
      y = rms(clip(y, clipping), b.conv_norm, eps);
      y = autograd::matmul(autograd::silu(y), b.linear_end);
      h = autograd::add(y, masked);
    }

    h = feed_forward(b.end, h);
    x = rms(clip(h, clipping), b.norm, 1e-6f);
  }

  // Прореживание и обнуление заполнителей.
  const int64_t reduction = config_.conf_reduction_factor;
  std::vector<int32_t> keep;
  out_invalid->clear();
  for (int64_t i = 0; i < t; i += reduction) {
    keep.push_back(static_cast<int32_t>(i));
    out_invalid->push_back(mask[static_cast<std::size_t>(i)]);
  }
  Var out = autograd::take_rows(x, keep);
  Tensor valid = Tensor::zeros(Shape({static_cast<int64_t>(keep.size()), 1}));
  for (std::size_t i = 0; i < keep.size(); ++i)
    valid.data()[i] = (*out_invalid)[i] ? 0.0f : 1.0f;
  return autograd::mul(out, Var::constant(valid));
}

Var Gemma3nAudioEncoder::embed_soft(const Var& hidden) const {
  const Var normed = rms(hidden, soft_norm_, config_.rms_norm_eps);
  const Var projected = autograd::matmul(normed, projection_);
  return rms(projected,
             Var::constant(Tensor::full(Shape({config_.text_hidden}), 1.0f)),
             config_.rms_norm_eps);
}

Var Gemma3nAudioEncoder::embed_hard(const std::vector<int32_t>& ids) const {
  const Var rows = autograd::embedding(embedding_, ids);
  const Var normed = rms(rows, hard_norm_, config_.rms_norm_eps);
  const Var projected = autograd::matmul(normed, projection_);
  return rms(projected,
             Var::constant(Tensor::full(Shape({config_.text_hidden}), 1.0f)),
             config_.rms_norm_eps);
}

std::vector<VisionParameter> Gemma3nAudioEncoder::tower_parameters() {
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
        "subsample_conv_projection.conv_" + std::to_string(i);
    add(base + ".conv.weight", &conv_weight_[i], false, true);
    add(base + ".norm.weight", &conv_norm_[i], false);
  }
  add("subsample_conv_projection.input_proj_linear.weight", &input_proj_, true);
  for (std::size_t l = 0; l < blocks_.size(); ++l) {
    Block& b = blocks_[l];
    const std::string p = "conformer." + std::to_string(l) + ".";
    const auto ffw = [&](const std::string& name, FeedForward* f) {
      add(p + name + ".pre_layer_norm.weight", &f->pre_norm, false);
      add(p + name + ".ffw_layer_1.weight", &f->w1, true);
      add(p + name + ".ffw_layer_2.weight", &f->w2, true);
      add(p + name + ".post_layer_norm.weight", &f->post_norm, false);
    };
    ffw("ffw_layer_start", &b.start);
    add(p + "attention.pre_attn_norm.weight", &b.attn_pre_norm, false);
    add(p + "attention.attn.q_proj.weight", &b.q, true);
    add(p + "attention.attn.k_proj.weight", &b.k, true);
    add(p + "attention.attn.v_proj.weight", &b.v, true);
    add(p + "attention.attn.per_dim_scale", &b.per_dim_scale, false);
    add(p + "attention.attn.relative_position_embedding.pos_proj.weight",
        &b.pos_proj, true);
    add(p + "attention.post.weight", &b.post, true);
    add(p + "attention.post_norm.weight", &b.attn_post_norm, false);
    add(p + "lconv1d.pre_layer_norm.weight", &b.conv_pre_norm, false);
    add(p + "lconv1d.linear_start.weight", &b.linear_start, true);
    add(p + "lconv1d.depthwise_conv1d.weight", &b.depthwise, false, false,
        true);
    add(p + "lconv1d.conv_norm.weight", &b.conv_norm, false);
    add(p + "lconv1d.linear_end.weight", &b.linear_end, true);
    ffw("ffw_layer_end", &b.end);
    add(p + "norm.weight", &b.norm, false);
  }
  return out;
}

std::vector<VisionParameter> Gemma3nAudioEncoder::embedder_parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value, bool transpose) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    out.push_back(p);
  };
  add("embedding.weight", &embedding_, false);
  add("hard_embedding_norm.weight", &hard_norm_, false);
  add("soft_embedding_norm.weight", &soft_norm_, false);
  add("embedding_projection.weight", &projection_, true);
  return out;
}

}  // namespace nn
}  // namespace llm
