// Звуковая башня Gemma 3n: мел-спектрограмма, свёртки с накопительной
// нормировкой, конформер с блочным локальным вниманием, проектор, чтение файла.
// Эталон энкодера написан по их коду буквально — блоками, с относительным
// сдвигом через дополнение и перестановку, — на double и циклах; у нас то же
// считается по запросам, и совпадение двух раскладок — как раз то, что
// проверяется.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "gradcheck.h"
#include "nn/audio_input.h"
#include "nn/gemma3n_audio.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::Gemma3nAudioConfig;
using llm::nn::Gemma3nAudioEncoder;
using llm::serialize::NamedTensor;
using llm::serialize::SafeTensors;

using Mat = std::vector<std::vector<double>>;

Gemma3nAudioConfig tiny_config() {
  Gemma3nAudioConfig c;
  c.vocab_size = 5;
  c.vocab_offset = 100;
  c.input_feat_size = 8;
  c.hidden_size = 16;
  c.gradient_clipping = 0.8f;
  c.conf_attention_chunk_size = 3;
  c.conf_attention_context_left = 4;
  c.conf_attention_context_right = 1;
  c.conf_attention_logit_cap = 5.0f;
  c.conf_num_attention_heads = 2;
  c.conf_num_hidden_layers = 2;
  c.conf_conv_kernel_size = 3;
  c.conf_reduction_factor = 2;
  c.sscp_channels[0] = 4;
  c.sscp_channels[1] = 3;
  c.text_hidden = 12;
  c.validate();
  return c;
}

void scatter(Gemma3nAudioEncoder* encoder, uint32_t seed) {
  uint32_t state = seed;
  std::vector<llm::nn::VisionParameter> all = encoder->tower_parameters();
  const std::vector<llm::nn::VisionParameter> emb =
      encoder->embedder_parameters();
  all.insert(all.end(), emb.begin(), emb.end());
  for (const llm::nn::VisionParameter& p : all) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i) {
      state = state * 1664525u + 1013904223u;
      t.data()[i] =
          (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.8f;
    }
  }
}

const Tensor& param(Gemma3nAudioEncoder* e, const std::string& name) {
  std::vector<llm::nn::VisionParameter> all = e->tower_parameters();
  const std::vector<llm::nn::VisionParameter> emb = e->embedder_parameters();
  all.insert(all.end(), emb.begin(), emb.end());
  for (const llm::nn::VisionParameter& p : all)
    if (p.name == name) return p.value->value();
  LLM_CHECK_MSG(false, "нет параметра " << name);
  static Tensor none;
  return none;
}

// y = x @ w, w — (вход, выход).
std::vector<double> lin(const Tensor& w, const std::vector<double>& x) {
  const Tensor c = w.contiguous();
  std::vector<double> y(static_cast<std::size_t>(c.dim(1)), 0.0);
  for (int64_t i = 0; i < c.dim(0); ++i)
    for (int64_t o = 0; o < c.dim(1); ++o)
      y[static_cast<std::size_t>(o)] +=
          x[static_cast<std::size_t>(i)] * c.data()[i * c.dim(1) + o];
  return y;
}

std::vector<double> rms_ref(const std::vector<double>& x, const Tensor* w,
                            double eps) {
  double mean = 0.0;
  for (double v : x) mean += v * v;
  mean /= static_cast<double>(x.size());
  const double inv = std::pow(mean + eps, -0.5);
  std::vector<double> y(x.size());
  const Tensor c = w != nullptr ? w->contiguous() : Tensor();
  for (std::size_t i = 0; i < x.size(); ++i)
    y[i] = x[i] * inv * (w != nullptr ? static_cast<double>(c.data()[i]) : 1.0);
  return y;
}

double clamp_ref(double v, double c) { return std::max(-c, std::min(c, v)); }
double silu_ref(double v) { return v / (1.0 + std::exp(-v)); }
double softplus_ref(double v) { return std::log(1.0 + std::exp(v)); }

struct Reference {
  Mat out;  // (кадры после прореживания, hidden)
  std::vector<char> mask;  // 1 — заполнитель
};

Reference reference_encode(Gemma3nAudioEncoder* e, const Gemma3nAudioConfig& c,
                           const Tensor& mel,
                           const std::vector<char>& invalid) {
  const Tensor m = mel.contiguous();
  const int64_t frames = m.dim(0);
  // --- свёртки ---
  // x[канал][время][частота]
  std::vector<Mat> x(
      1, Mat(static_cast<std::size_t>(frames),
             std::vector<double>(static_cast<std::size_t>(c.input_feat_size))));
  for (int64_t t = 0; t < frames; ++t)
    for (int64_t f = 0; f < c.input_feat_size; ++f)
      x[0][static_cast<std::size_t>(t)][static_cast<std::size_t>(f)] =
          m.data()[t * c.input_feat_size + f];
  for (int i = 0; i < 2; ++i) {
    const std::string base =
        "subsample_conv_projection.conv_" + std::to_string(i);
    const Tensor w = param(e, base + ".conv.weight").contiguous();
    const Tensor g = param(e, base + ".norm.weight").contiguous();
    const int64_t kh = c.sscp_kernel[i][0], kw = c.sscp_kernel[i][1];
    const int64_t sh = c.sscp_stride[i][0], sw = c.sscp_stride[i][1];
    const int64_t cin = static_cast<int64_t>(x.size());
    const int64_t cout = c.sscp_channels[i];
    const int64_t th = static_cast<int64_t>(x[0].size());
    const int64_t tw = static_cast<int64_t>(x[0][0].size());
    // Дополнение: время снизу kh - 1, частота по одному с обеих сторон.
    const int64_t ph = th + kh - 1;
    const int64_t pw = tw + 2;
    std::vector<Mat> padded(
        static_cast<std::size_t>(cin),
        Mat(static_cast<std::size_t>(ph),
            std::vector<double>(static_cast<std::size_t>(pw), 0.0)));
    for (int64_t ch = 0; ch < cin; ++ch)
      for (int64_t t = 0; t < th; ++t)
        for (int64_t f = 0; f < tw; ++f) padded[ch][t][f + 1] = x[ch][t][f];
    const int64_t oh = (ph - kh) / sh + 1;
    const int64_t ow = (pw - kw) / sw + 1;
    std::vector<Mat> y(
        static_cast<std::size_t>(cout),
        Mat(static_cast<std::size_t>(oh),
            std::vector<double>(static_cast<std::size_t>(ow), 0.0)));
    for (int64_t oc = 0; oc < cout; ++oc)
      for (int64_t ot = 0; ot < oh; ++ot)
        for (int64_t of = 0; of < ow; ++of) {
          double s = 0.0;
          for (int64_t ic = 0; ic < cin; ++ic)
            for (int64_t ky = 0; ky < kh; ++ky)
              for (int64_t kx = 0; kx < kw; ++kx)
                s += static_cast<double>(
                         w.data()[((ky * kw + kx) * cin + ic) * cout + oc]) *
                     padded[ic][ot * sh + ky][of * sw + kx];
          y[oc][ot][of] = s;
        }
    // Накопительная нормировка.
    const double count = static_cast<double>(ow * cout);
    double cum_sum = 0.0;
    double cum_sq = 0.0;
    std::vector<double> means(static_cast<std::size_t>(oh));
    std::vector<double> vars(static_cast<std::size_t>(oh));
    for (int64_t t = 0; t < oh; ++t) {
      double s = 0.0;
      for (int64_t oc = 0; oc < cout; ++oc)
        for (int64_t of = 0; of < ow; ++of) s += y[oc][t][of];
      cum_sum += s;
      const double mean = cum_sum / (static_cast<double>(t + 1) * count);
      double sq = 0.0;
      for (int64_t oc = 0; oc < cout; ++oc)
        for (int64_t of = 0; of < ow; ++of)
          sq += (y[oc][t][of] - mean) * (y[oc][t][of] - mean);
      cum_sq += sq;
      means[t] = mean;
      vars[t] = cum_sq / (static_cast<double>(t + 1) * count);
    }
    for (int64_t oc = 0; oc < cout; ++oc)
      for (int64_t t = 0; t < oh; ++t)
        for (int64_t of = 0; of < ow; ++of) {
          const double v =
              (y[oc][t][of] - means[t]) /
              std::sqrt(vars[t] + static_cast<double>(c.sscp_group_norm_eps)) *
              static_cast<double>(g.data()[oc]);
          y[oc][t][of] = std::max(0.0, v);
        }
    x = y;
  }
  const int64_t t_sub = static_cast<int64_t>(x[0].size());
  const int64_t f_sub = static_cast<int64_t>(x[0][0].size());
  const int64_t channels = c.sscp_channels[1];
  const int64_t hidden = c.hidden_size;
  Mat h(static_cast<std::size_t>(t_sub));
  const Tensor input_proj =
      param(e, "subsample_conv_projection.input_proj_linear.weight");
  for (int64_t t = 0; t < t_sub; ++t) {
    std::vector<double> row(static_cast<std::size_t>(f_sub * channels));
    for (int64_t f = 0; f < f_sub; ++f)
      for (int64_t ch = 0; ch < channels; ++ch)
        row[static_cast<std::size_t>(f * channels + ch)] = x[ch][t][f];
    h[t] = lin(input_proj, row);
  }
  // Маска кадров после свёрток.
  int64_t stride_product = c.sscp_stride[0][0] * c.sscp_stride[1][0];
  std::vector<char> mask(static_cast<std::size_t>(t_sub));
  for (int64_t t = 0; t < t_sub; ++t)
    mask[t] = invalid[static_cast<std::size_t>(
        std::min(t * stride_product, frames - 1))];

  const double clip = c.gradient_clipping;
  const auto ffn = [&](const std::string& p, const Mat& in) {
    Mat out = in;
    const Tensor pre = param(e, p + ".pre_layer_norm.weight");
    const Tensor post = param(e, p + ".post_layer_norm.weight");
    for (std::size_t t = 0; t < in.size(); ++t) {
      std::vector<double> y = in[t];
      for (double& v : y) v = clamp_ref(v, clip);
      y = rms_ref(y, &pre, 1e-6);
      y = lin(param(e, p + ".ffw_layer_1.weight"), y);
      for (double& v : y) v = silu_ref(v);
      y = lin(param(e, p + ".ffw_layer_2.weight"), y);
      for (double& v : y) v = clamp_ref(v, clip);
      y = rms_ref(y, &post, 1e-6);
      for (std::size_t i = 0; i < y.size(); ++i)
        out[t][i] =
            in[t][i] + y[i] * static_cast<double>(c.conf_residual_weight);
    }
    return out;
  };

  const int64_t heads = c.conf_num_attention_heads;
  const int64_t hd = c.head_dim();
  const int64_t chunk = c.conf_attention_chunk_size;
  const int64_t past = std::max<int64_t>(0, c.conf_attention_context_left - 1);
  const int64_t future = c.conf_attention_context_right;
  const int64_t context = chunk + past + future;
  const int64_t span = past + future + 1;
  const double lowest = -static_cast<double>(std::numeric_limits<float>::max());

  for (int64_t layer = 0; layer < c.conf_num_hidden_layers; ++layer) {
    const std::string p = "conformer." + std::to_string(layer) + ".";
    h = ffn(p + "ffw_layer_start", h);

    // --- внимание, буквально по блокам ---
    {
      const Tensor pre = param(e, p + "attention.pre_attn_norm.weight");
      Mat normed = h;
      for (std::size_t t = 0; t < h.size(); ++t) {
        std::vector<double> y = h[t];
        for (double& v : y) v = clamp_ref(v, clip);
        normed[t] = rms_ref(y, &pre, 1e-6);
      }
      const Tensor pds =
          param(e, p + "attention.attn.per_dim_scale").contiguous();
      const double q_scale =
          std::pow(static_cast<double>(hd), -0.5) / softplus_ref(0.0);
      Mat q(h.size()), k(h.size()), v(h.size());
      for (std::size_t t = 0; t < h.size(); ++t) {
        q[t] = lin(param(e, p + "attention.attn.q_proj.weight"), normed[t]);
        k[t] = lin(param(e, p + "attention.attn.k_proj.weight"), normed[t]);
        v[t] = lin(param(e, p + "attention.attn.v_proj.weight"), normed[t]);
        for (int64_t hh = 0; hh < heads; ++hh)
          for (int64_t d = 0; d < hd; ++d)
            q[t][hh * hd + d] *= q_scale * softplus_ref(pds.data()[d]);
      }
      const int64_t T = t_sub;
      const int64_t blocks = (T + chunk - 1) / chunk;
      // Синусоидальные позиции past, past - 1, ..., -future через pos_proj.
      const int64_t timescales = hidden / 2;
      const double inc =
          std::log(1.0e4) /
          static_cast<double>(std::max<int64_t>(timescales - 1, 1));
      Mat sin_emb(static_cast<std::size_t>(span));
      for (int64_t f = 0; f < span; ++f) {
        std::vector<double> signal(static_cast<std::size_t>(hidden));
        const double pos = static_cast<double>(past - f);
        for (int64_t i = 0; i < timescales; ++i) {
          const double scaled = pos * std::exp(-static_cast<double>(i) * inc);
          signal[i] = std::sin(scaled);
          signal[timescales + i] = std::cos(scaled);
        }
        sin_emb[f] = lin(param(e, p + "attention.attn.relative_position_"
                                      "embedding.pos_proj.weight"),
                         signal);
      }
      // Дополненные ключи, значения и маска: слева past, справа future + chunk
      // - 1.
      const int64_t padded_len = T + past + future + chunk - 1;
      Mat kp(static_cast<std::size_t>(padded_len),
             std::vector<double>(static_cast<std::size_t>(hidden), 0.0));
      Mat vp = kp;
      std::vector<char> valid_p(static_cast<std::size_t>(padded_len), 0);
      for (int64_t t = 0; t < T; ++t) {
        kp[t + past] = k[t];
        vp[t + past] = v[t];
        valid_p[t + past] = !mask[t];
      }
      Mat ctx(static_cast<std::size_t>(blocks * chunk),
              std::vector<double>(static_cast<std::size_t>(hidden), 0.0));
      for (int64_t u = 0; u < blocks; ++u)
        for (int64_t hh = 0; hh < heads; ++hh) {
          // term_ac и term_bd до сдвига.
          std::vector<std::vector<double>> ac(
              chunk, std::vector<double>(context, 0.0));
          std::vector<double> bd_flat(
              static_cast<std::size_t>(chunk * (context + 1)), 0.0);
          for (int64_t w = 0; w < chunk; ++w) {
            const int64_t qt = u * chunk + w;
            std::vector<double> qv(static_cast<std::size_t>(hd), 0.0);
            if (qt < T)
              for (int64_t d = 0; d < hd; ++d) qv[d] = q[qt][hh * hd + d];
            for (int64_t cc = 0; cc < context; ++cc) {
              double s = 0.0;
              for (int64_t d = 0; d < hd; ++d)
                s += qv[d] * kp[u * chunk + cc][hh * hd + d];
              ac[w][cc] = s;
            }
            for (int64_t f = 0; f < span; ++f) {
              double s = 0.0;
              for (int64_t d = 0; d < hd; ++d)
                s += qv[d] * sin_emb[f][hh * hd + d];
              bd_flat[w * (context + 1) + f] =
                  s;  // дополнено нулями до context + 1
            }
          }
          // Относительный сдвиг: первые chunk * context чисел дополненной
          // матрицы, заново как (chunk, context).
          for (int64_t w = 0; w < chunk; ++w) {
            std::vector<double> logits(static_cast<std::size_t>(context));
            std::vector<char> allowed(static_cast<std::size_t>(context));
            for (int64_t cc = 0; cc < context; ++cc) {
              const double bd = bd_flat[w * context + cc];
              double l = ac[w][cc] + bd;
              const double cap = c.conf_attention_logit_cap;
              l = std::tanh(l / cap) * cap;
              const bool local = cc >= w && cc <= w + past + future;
              allowed[cc] = local && valid_p[u * chunk + cc];
              logits[cc] = allowed[cc] ? l : lowest;
            }
            double top = logits[0];
            for (double l : logits) top = std::max(top, l);
            double sum = 0.0;
            for (double& l : logits) {
              l = std::exp(l - top);
              sum += l;
            }
            for (int64_t cc = 0; cc < context; ++cc)
              for (int64_t d = 0; d < hd; ++d)
                ctx[u * chunk + w][hh * hd + d] +=
                    logits[cc] / sum * vp[u * chunk + cc][hh * hd + d];
          }
        }
      const Tensor post_norm = param(e, p + "attention.post_norm.weight");
      for (int64_t t = 0; t < T; ++t) {
        std::vector<double> y =
            lin(param(e, p + "attention.post.weight"), ctx[t]);
        for (double& value : y) value = clamp_ref(value, clip);
        y = rms_ref(y, &post_norm, 1e-6);
        for (int64_t i = 0; i < hidden; ++i) h[t][i] += y[i];
      }
    }

    // --- лёгкая свёртка ---
    {
      Mat masked = h;
      for (int64_t t = 0; t < t_sub; ++t)
        if (mask[t])
          for (double& v : masked[t]) v = 0.0;
      const Tensor pre = param(e, p + "lconv1d.pre_layer_norm.weight");
      const Tensor cn = param(e, p + "lconv1d.conv_norm.weight");
      const Tensor dw =
          param(e, p + "lconv1d.depthwise_conv1d.weight").contiguous();
      const int64_t kernel = c.conf_conv_kernel_size;
      Mat glu(static_cast<std::size_t>(t_sub));
      for (int64_t t = 0; t < t_sub; ++t) {
        std::vector<double> y = rms_ref(masked[t], &pre, 1e-6);
        y = lin(param(e, p + "lconv1d.linear_start.weight"), y);
        glu[t].resize(static_cast<std::size_t>(hidden));
        for (int64_t i = 0; i < hidden; ++i)
          glu[t][i] = y[i] / (1.0 + std::exp(-y[hidden + i]));
      }
      for (int64_t t = 0; t < t_sub; ++t) {
        std::vector<double> y(static_cast<std::size_t>(hidden), 0.0);
        for (int64_t ch = 0; ch < hidden; ++ch)
          for (int64_t kk = 0; kk < kernel; ++kk) {
            const int64_t src = t - (kernel - 1) + kk;
            if (src >= 0)
              y[ch] += static_cast<double>(dw.data()[ch * kernel + kk]) *
                       glu[src][ch];
          }
        for (double& v : y) v = clamp_ref(v, clip);
        y = rms_ref(y, &cn, 1e-6);
        for (double& v : y) v = silu_ref(v);
        y = lin(param(e, p + "lconv1d.linear_end.weight"), y);
        for (int64_t i = 0; i < hidden; ++i) h[t][i] = y[i] + masked[t][i];
      }
    }

    h = ffn(p + "ffw_layer_end", h);
    const Tensor norm = param(e, p + "norm.weight");
    for (int64_t t = 0; t < t_sub; ++t) {
      for (double& v : h[t]) v = clamp_ref(v, clip);
      h[t] = rms_ref(h[t], &norm, 1e-6);
    }
  }

  Reference r;
  for (int64_t t = 0; t < t_sub; t += c.conf_reduction_factor) {
    Mat::value_type row = h[t];
    if (mask[t]) std::fill(row.begin(), row.end(), 0.0);
    r.out.push_back(row);
    r.mask.push_back(mask[t]);
  }
  return r;
}

}  // namespace

LLM_TEST(Gemma3nAudio, EncoderMatchesBlockwiseReferenceWithMaskAndClipping) {
  const Gemma3nAudioConfig config = tiny_config();
  Gemma3nAudioEncoder encoder(config, 5);
  scatter(&encoder, 77);
  const int64_t frames = 39;
  const Tensor mel = llm::testing::random_tensor(
      llm::Shape({frames, config.input_feat_size}), 21, -2.0f, 2.0f);
  std::vector<char> invalid(static_cast<std::size_t>(frames), 0);
  // Заполнители не только в хвосте: у кадров после дырки лёгкая свёртка
  // видит нули, а не мусор, и это различимо. Граница хвоста — 29, чтобы шаг
  // маски (кадр t_sub * 4) попадал в неё по-разному при сдвиге на единицу.
  for (int64_t t = 12; t < 16; ++t) invalid[static_cast<std::size_t>(t)] = 1;
  for (int64_t t = 29; t < frames; ++t)
    invalid[static_cast<std::size_t>(t)] = 1;

  const llm::autograd::NoGradGuard no_grad;
  std::vector<char> got_mask;
  const Tensor got =
      encoder.encode(mel, invalid, &got_mask).value().contiguous();
  const Reference want = reference_encode(&encoder, config, mel, invalid);
  LLM_CHECK_EQ(got.dim(0), static_cast<int64_t>(want.out.size()));
  LLM_CHECK_EQ(got.dim(1), config.hidden_size);
  LLM_CHECK(got_mask == want.mask);
  double worst = 0.0;
  double scale = 0.0;
  int64_t zero_rows = 0;
  for (int64_t t = 0; t < got.dim(0); ++t) {
    bool zero = true;
    for (int64_t i = 0; i < config.hidden_size; ++i) {
      const double w =
          want.out[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)];
      worst = std::max(worst,
                       std::fabs(got.data()[t * config.hidden_size + i] - w));
      scale = std::max(scale, std::fabs(w));
      if (w != 0.0) zero = false;
    }
    zero_rows += zero ? 1 : 0;
  }
  std::fprintf(
      stderr,
      "  Gemma3nAudio: энкодер против блочного эталона %.3e (из %.3f)\n", worst,
      scale);
  // Стражи: сигнал есть, заполнители есть и есть настоящие кадры.
  LLM_CHECK_GT(scale, 0.3);
  LLM_CHECK_GT(zero_rows, 0);
  LLM_CHECK_LT(zero_rows, got.dim(0));
  LLM_CHECK_MSG(worst < 8e-7, "расходится на " << worst);
}

LLM_TEST(Gemma3nAudio, ClippingAndMaskAndLeftContextAreNotVacuous) {
  // Каждая из трёх вещей меняет результат: предел значений (при нём выход
  // отличается от выхода без предела), заполнители (выход валидных кадров
  // зависит от того, лежат ли за ними настоящие кадры), и правый контекст.
  const Gemma3nAudioConfig config = tiny_config();
  Gemma3nAudioEncoder encoder(config, 5);
  scatter(&encoder, 77);
  const Tensor mel = llm::testing::random_tensor(
      llm::Shape({39, config.input_feat_size}), 21, -2.0f, 2.0f);
  const llm::autograd::NoGradGuard no_grad;
  const auto run = [&](const Gemma3nAudioConfig& cfg,
                       const std::vector<char>& invalid) {
    Gemma3nAudioEncoder e(cfg, 5);
    scatter(&e, 77);
    std::vector<char> m;
    return e.encode(mel, invalid, &m).value().contiguous();
  };
  const std::vector<char> none(39, 0);
  const Tensor base = run(config, none);
  const auto gap = [&](const Tensor& a, const Tensor& b) {
    double g = 0.0;
    for (int64_t i = 0; i < std::min(a.numel(), b.numel()); ++i)
      g = std::max(g,
                   static_cast<double>(std::fabs(a.data()[i] - b.data()[i])));
    return g;
  };
  Gemma3nAudioConfig loose = config;
  loose.gradient_clipping = 1e10f;
  LLM_CHECK_GT(gap(base, run(loose, none)), 1e-3);
  Gemma3nAudioConfig no_future = config;
  no_future.conf_attention_context_right = 0;
  LLM_CHECK_GT(gap(base, run(no_future, none)), 1e-3);
  Gemma3nAudioConfig short_past = config;
  short_past.conf_attention_context_left = 2;
  LLM_CHECK_GT(gap(base, run(short_past, none)), 1e-3);
  // Заполнитель с конца: кадры раньше него меняются (правый контекст и
  // накопительная нормировка видят только прошлое — поэтому меняются лишь
  // кадры, которым заполнитель мог быть соседом справа).
  std::vector<char> tail(39, 0);
  for (int64_t t = 20; t < 39; ++t) tail[static_cast<std::size_t>(t)] = 1;
  const Tensor padded = run(config, tail);
  LLM_CHECK_GT(gap(base, padded), 1e-3);
}

LLM_TEST(Gemma3nAudio, ProjectorMatchesFormulaForSoftAndHardTokens) {
  const Gemma3nAudioConfig config = tiny_config();
  Gemma3nAudioEncoder encoder(config, 5);
  scatter(&encoder, 78);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor soft_in = llm::testing::random_tensor(
      llm::Shape({3, config.hidden_size}), 31, -1.0f, 1.0f);
  const Tensor soft =
      encoder.embed_soft(Var::constant(soft_in)).value().contiguous();
  const Tensor hard = encoder.embed_hard({4, 0, 2}).value().contiguous();
  const Tensor soft_w = param(&encoder, "soft_embedding_norm.weight");
  const Tensor hard_w = param(&encoder, "hard_embedding_norm.weight");
  const Tensor table = param(&encoder, "embedding.weight").contiguous();
  const Tensor proj = param(&encoder, "embedding_projection.weight");
  double worst = 0.0;
  for (int64_t r = 0; r < 3; ++r) {
    std::vector<double> x(static_cast<std::size_t>(config.hidden_size));
    for (int64_t i = 0; i < config.hidden_size; ++i)
      x[i] = soft_in.contiguous().data()[r * config.hidden_size + i];
    std::vector<double> want =
        rms_ref(lin(proj, rms_ref(x, &soft_w, 1e-6)), nullptr, 1e-6);
    const int64_t ids[3] = {4, 0, 2};
    std::vector<double> row(static_cast<std::size_t>(config.hidden_size));
    for (int64_t i = 0; i < config.hidden_size; ++i)
      row[i] = table.data()[ids[r] * config.hidden_size + i];
    std::vector<double> want_hard =
        rms_ref(lin(proj, rms_ref(row, &hard_w, 1e-6)), nullptr, 1e-6);
    for (int64_t i = 0; i < config.text_hidden; ++i) {
      worst = std::max(
          worst, std::fabs(soft.data()[r * config.text_hidden + i] - want[i]));
      worst = std::max(
          worst,
          std::fabs(hard.data()[r * config.text_hidden + i] - want_hard[i]));
    }
  }
  LLM_CHECK_MSG(worst < 2e-6, "расходится на " << worst);
  // Конечный RMSNorm без веса: у каждой строки среднеквадратичное 1.
  double ms = 0.0;
  for (int64_t i = 0; i < config.text_hidden; ++i)
    ms += soft.data()[i] * soft.data()[i];
  LLM_CHECK_MSG(
      std::fabs(ms / static_cast<double>(config.text_hidden) - 1.0) < 1e-3, ms);
}

LLM_TEST(Gemma3nAudio, GradientReachesEveryParameter) {
  const Gemma3nAudioConfig config = tiny_config();
  Gemma3nAudioEncoder encoder(config, 5);
  scatter(&encoder, 79);
  const Tensor mel = llm::testing::random_tensor(
      llm::Shape({39, config.input_feat_size}), 22, -2.0f, 2.0f);
  std::vector<char> mask;
  const Var hidden = encoder.encode(mel, std::vector<char>(39, 0), &mask);
  llm::testing::weighted_sum(encoder.embed_soft(hidden), 3).backward();
  for (const llm::nn::VisionParameter& p : encoder.tower_parameters()) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double sum = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i) sum += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(sum > 0.0, "градиент " << p.name << " нулевой");
  }
  for (const llm::nn::VisionParameter& p : encoder.embedder_parameters()) {
    if (p.name == "embedding.weight" || p.name == "hard_embedding_norm.weight")
      continue;  // жёсткий путь не в ленте
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
  }
}

LLM_TEST(Gemma3nAudio, ConfigRefusesNonsense) {
  Gemma3nAudioConfig c = tiny_config();
  c.conf_num_attention_heads = 3;  // 16 не делится на 3
  LLM_EXPECT_THROWS(c.validate());
  c = tiny_config();
  c.conf_reduction_factor = 0;
  LLM_EXPECT_THROWS(c.validate());
  c = tiny_config();
  c.conf_attention_logit_cap = 0.0f;
  LLM_EXPECT_THROWS(c.validate());
  Gemma3nAudioEncoder encoder(tiny_config(), 5);
  std::vector<char> mask;
  LLM_EXPECT_THROWS(encoder.encode(llm::Tensor::zeros(llm::Shape({39, 7})),
                                   std::vector<char>(39, 0), &mask));
  LLM_EXPECT_THROWS(encoder.encode(llm::Tensor::zeros(llm::Shape({39, 8})),
                                   std::vector<char>(38, 0), &mask));
}

LLM_TEST(Gemma3nAudio, MelFeaturesMatchNaiveDftReference) {
  // Звук: сумма двух синусов и чуть шума — 1000 отсчётов, не кратно 128,
  // поэтому дополнение нулями и маска заполнителей работают.
  llm::nn::Gemma3nAudioFeatureConfig config;
  std::vector<float> wave(1000);
  uint32_t state = 7;
  for (std::size_t i = 0; i < wave.size(); ++i) {
    state = state * 1664525u + 1013904223u;
    wave[i] = 0.4f * std::sin(2.0f * 3.14159265f * 440.0f *
                              static_cast<float>(i) / 16000.0f) +
              0.2f * std::sin(2.0f * 3.14159265f * 3100.0f *
                              static_cast<float>(i) / 16000.0f) +
              0.01f * (static_cast<float>(state >> 8) / 16777216.0f - 0.5f);
  }
  const llm::nn::Gemma3nMel got = llm::nn::gemma3n_audio_features(wave, config);
  // 1000 -> 1024 отсчётов; кадр 512 + 1, шаг 160: (1024 - 513) / 160 + 1 = 4.
  LLM_CHECK_EQ(got.mel.dim(0), static_cast<int64_t>(4));
  LLM_CHECK_EQ(got.mel.dim(1), static_cast<int64_t>(128));
  LLM_CHECK_EQ(got.invalid.size(), static_cast<std::size_t>(4));
  // Кадр f читает отсчёт f * 160: 0, 160, 320, 480 — все настоящие (< 1000).
  for (char v : got.invalid) LLM_CHECK(v == 0);

  // Эталон: прямое ДПФ (двойная сумма), фильтры по формуле треугольников.
  const int64_t frame = 512;
  const int64_t fft = 1024;
  const double sr = 16000.0;
  const auto mel_of = [](double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
  };
  const auto hz_of = [](double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
  };
  std::vector<double> edges(130);
  for (int i = 0; i < 130; ++i)
    edges[i] =
        hz_of(mel_of(125.0) + (mel_of(7600.0) - mel_of(125.0)) * i / 129.0);
  double worst = 0.0;
  double top = -1e9;
  for (int64_t f = 0; f < 4; ++f) {
    std::vector<double> x(static_cast<std::size_t>(frame));
    for (int64_t n = 0; n < frame; ++n) {
      const int64_t at = f * 160 + n;
      const double cur = at < 1000 ? wave[at] : 0.0;
      const double prev = (n == 0) ? 0.0 : (at - 1 < 1000 ? wave[at - 1] : 0.0);
      const double pre = n == 0 ? cur * (1.0 - 0.97) : cur - 0.97 * prev;
      x[n] = pre * (0.5 * (1.0 - std::cos(2.0 * M_PI * n / frame)));
    }
    std::vector<double> magnitude(513);
    for (int64_t k = 0; k <= 512; ++k) {
      double re = 0.0, im = 0.0;
      for (int64_t n = 0; n < frame; ++n) {
        re += x[n] * std::cos(2.0 * M_PI * k * n / fft);
        im -= x[n] * std::sin(2.0 * M_PI * k * n / fft);
      }
      magnitude[k] = std::sqrt(re * re + im * im);
    }
    for (int m = 0; m < 128; ++m) {
      double sum = 0.0;
      for (int64_t k = 0; k <= 512; ++k) {
        const double hz = static_cast<double>(static_cast<float>(k) *
                                              static_cast<float>(sr / fft));
        double w = 0.0;
        if (hz > edges[m] && hz <= edges[m + 1])
          w = (hz - edges[m]) / (edges[m + 1] - edges[m]);
        else if (hz > edges[m + 1] && hz < edges[m + 2])
          w = (edges[m + 2] - hz) / (edges[m + 2] - edges[m + 1]);
        sum += magnitude[k] * w;
      }
      const double want = std::log(std::max(sum, 1e-5));
      worst = std::max(worst, std::fabs(got.mel.data()[f * 128 + m] - want));
      top = std::max(top, want);
    }
  }
  std::fprintf(stderr, "  Gemma3nAudio: мел против прямого ДПФ %.3e\n", worst);
  LLM_CHECK_GT(top, 0.0);  // страж: сигнал виден
  LLM_CHECK_MSG(worst < 2e-4, "расходится на " << worst);

  // Короткий звук — отказ. У одного звука заполнителей нет: кадр читает 513
  // отсчётов, а дополнение короче 128, так что кадр, начинающийся в
  // дополнении, не помещается.
  LLM_EXPECT_THROWS(
      llm::nn::gemma3n_audio_features(std::vector<float>(300, 0.1f), config));
  const llm::nn::Gemma3nMel longer =
      llm::nn::gemma3n_audio_features(std::vector<float>(1500, 0.1f), config);
  LLM_CHECK_EQ(longer.mel.dim(0), static_cast<int64_t>(7));
  for (char v : longer.invalid) LLM_CHECK(v == 0);
  // Среднее и разброс по полосам применяются.
  llm::nn::Gemma3nAudioFeatureConfig scaled = config;
  scaled.per_bin_mean.assign(128, 1.0);
  scaled.per_bin_stddev.assign(128, 2.0);
  const llm::nn::Gemma3nMel norm =
      llm::nn::gemma3n_audio_features(wave, scaled);
  for (int64_t i = 0; i < norm.mel.numel(); ++i)
    LLM_CHECK_MSG(std::fabs(norm.mel.data()[i] -
                            (got.mel.data()[i] - 1.0f) / 2.0f) < 1e-5f,
                  i);
  // Обрезка по max_length.
  llm::nn::Gemma3nAudioFeatureConfig cut = config;
  cut.max_length = 1000;
  const llm::nn::Gemma3nMel trimmed =
      llm::nn::gemma3n_audio_features(std::vector<float>(5000, 0.1f), cut);
  LLM_CHECK_EQ(trimmed.mel.dim(0), static_cast<int64_t>(4));
}

LLM_TEST(Gemma3nAudio, FileWithTheirNamesGivesTheSameEncoder) {
  const Gemma3nAudioConfig config = tiny_config();
  Gemma3nAudioEncoder source(config, 5);
  scatter(&source, 91);

  // Файл в раскладке PyTorch: nn.Linear (выход, вход), Conv2d (Cout, Cin, kh,
  // kw), depthwise Conv1d (E, 1, K); имена — как у них.
  std::vector<NamedTensor> file;
  const auto add = [&](const std::string& prefix,
                       const std::vector<llm::nn::VisionParameter>& list) {
    for (const llm::nn::VisionParameter& p : list) {
      const Tensor ours = p.value->value().contiguous();
      NamedTensor t;
      t.name = prefix + p.name;
      if (p.conv_taps) {
        const int64_t cout = ours.dim(1);
        const int64_t cin = p.name.find("conv_0") != std::string::npos
                                ? 1
                                : config.sscp_channels[0];
        t.value = Tensor::zeros(llm::Shape({cout, cin, 3, 3}));
        for (int64_t o = 0; o < cout; ++o)
          for (int64_t c = 0; c < cin; ++c)
            for (int64_t y = 0; y < 3; ++y)
              for (int64_t x = 0; x < 3; ++x)
                t.value.data()[((o * cin + c) * 3 + y) * 3 + x] =
                    ours.data()[((y * 3 + x) * cin + c) * cout + o];
      } else if (p.merge_leading) {
        t.value = Tensor::zeros(llm::Shape({ours.dim(0), 1, ours.dim(1)}));
        std::copy(ours.data(), ours.data() + ours.numel(), t.value.data());
      } else if (p.transpose) {
        t.value = Tensor::zeros(llm::Shape({ours.dim(1), ours.dim(0)}));
        for (int64_t i = 0; i < ours.dim(0); ++i)
          for (int64_t o = 0; o < ours.dim(1); ++o)
            t.value.data()[o * ours.dim(0) + i] =
                ours.data()[i * ours.dim(1) + o];
      } else {
        std::vector<int64_t> dims;
        for (int a = 0; a < ours.rank(); ++a) dims.push_back(ours.dim(a));
        t.value = Tensor::zeros(llm::Shape(dims));
        std::copy(ours.data(), ours.data() + ours.numel(), t.value.data());
      }
      file.push_back(t);
    }
  };
  add("model.audio_tower.", source.tower_parameters());
  add("model.embed_audio.", source.embedder_parameters());
  const std::string path = "/tmp/llm_gemma3n_audio.safetensors";
  llm::serialize::write_safetensors(path, file);

  Gemma3nAudioEncoder restored(config, 6);
  const int64_t used = llm::serialize::import_gemma3n_audio_weights(
      SafeTensors::load(path), &restored);
  LLM_CHECK_EQ(used, static_cast<int64_t>(file.size()));
  // Всё в файле — в нашем списке: у каждого слоя конформера 22 тензора, плюс
  // 5 у свёрток и 4 у проектора.
  LLM_CHECK_EQ(used, static_cast<int64_t>(5 + 2 * 22 + 4));

  const Tensor mel = llm::testing::random_tensor(
      llm::Shape({39, config.input_feat_size}), 23, -2.0f, 2.0f);
  const std::vector<char> invalid(39, 0);
  const llm::autograd::NoGradGuard no_grad;
  std::vector<char> m1, m2;
  const Tensor a =
      source.embed_soft(source.encode(mel, invalid, &m1)).value().contiguous();
  const Tensor b = restored.embed_soft(restored.encode(mel, invalid, &m2))
                       .value()
                       .contiguous();
  for (int64_t i = 0; i < a.numel(); ++i)
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], i);
  const Tensor ha = source.embed_hard({1, 3}).value().contiguous();
  const Tensor hb = restored.embed_hard({1, 3}).value().contiguous();
  for (int64_t i = 0; i < ha.numel(); ++i)
    LLM_CHECK(ha.data()[i] == hb.data()[i]);

  // Без тензора файла — отказ.
  std::vector<NamedTensor> shorter(file.begin(), file.end() - 1);
  llm::serialize::write_safetensors(path, shorter);
  Gemma3nAudioEncoder third(config, 7);
  LLM_EXPECT_THROWS(llm::serialize::import_gemma3n_audio_weights(
      SafeTensors::load(path), &third));
  std::remove(path.c_str());
}
