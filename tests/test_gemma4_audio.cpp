// Звуковая башня Gemma 4. Эталон написан на double и циклах по тексту
// modeling_gemma4.py над тензорами в ИХ раскладке и устроен буквально так, как
// у них: внимание считается БЛОКАМИ (convert_to_block, extract_block_context,
// сдвиг rel_shift через дополнение и переразметку, пятимерная маска блоков),
// поэтому совпадение с ним проверяет и пересчёт «по запросам», и перевод весов.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "gradcheck.h"
#include "nn/gemma4_audio.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::Gemma4AudioConfig;
using llm::nn::Gemma4AudioEncoder;
using llm::serialize::NamedTensor;
using llm::testing::random_tensor;

typedef std::vector<double> Row;

double at(const Tensor& t, int64_t i) { return t.data()[i]; }

Gemma4AudioConfig small_config() {
  Gemma4AudioConfig c;
  c.hidden_size = 16;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 2;
  c.subsampling_conv_channels[0] = 8;
  c.subsampling_conv_channels[1] = 4;
  c.conv_kernel_size = 3;
  c.attention_chunk_size = 3;
  c.attention_context_left = 4;
  c.attention_context_right = 1;
  c.attention_logit_cap = 5.0f;
  c.output_proj_dims = 12;
  c.text_hidden = 10;
  c.gradient_clipping = 2.5f;
  return c;
}

std::vector<NamedTensor> audio_file(const Gemma4AudioConfig& c, bool clip) {
  std::uint64_t seed = 52000;
  std::vector<NamedTensor> out;
  const auto add = [&](const std::string& name, const llm::Shape& shape,
                       float low, float high) {
    NamedTensor t;
    t.name = name;
    t.value = random_tensor(shape, ++seed, low, high);
    out.push_back(t);
  };
  const auto scalar = [&](const std::string& name, float value) {
    NamedTensor t;
    t.name = name;
    t.value = Tensor::full(llm::Shape(), value);
    out.push_back(t);
  };
  const std::string a = "model.audio_tower.";
  const int64_t h = c.hidden_size;
  add(a + "subsample_conv_projection.layer0.conv.weight",
      llm::Shape({c.subsampling_conv_channels[0], 1, 3, 3}), -0.6f, 0.6f);
  add(a + "subsample_conv_projection.layer0.norm.weight",
      llm::Shape({c.subsampling_conv_channels[0]}), 0.6f, 1.4f);
  add(a + "subsample_conv_projection.layer1.conv.weight",
      llm::Shape({c.subsampling_conv_channels[1],
                  c.subsampling_conv_channels[0], 3, 3}),
      -0.4f, 0.4f);
  add(a + "subsample_conv_projection.layer1.norm.weight",
      llm::Shape({c.subsampling_conv_channels[1]}), 0.6f, 1.4f);
  add(a + "subsample_conv_projection.input_proj_linear.weight",
      llm::Shape({h, (c.subsampling_conv_channels[0] / 4) *
                         c.subsampling_conv_channels[1]}),
      -0.5f, 0.5f);
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = a + "layers." + std::to_string(l) + ".";
    const auto linear = [&](const std::string& name, int64_t o, int64_t i) {
      add(p + name + ".linear.weight", llm::Shape({o, i}), -0.5f, 0.5f);
      if (c.use_clipped_linears) {
        const float inf = std::numeric_limits<float>::infinity();
        scalar(p + name + ".input_min", clip ? -3.0f : -inf);
        scalar(p + name + ".input_max", clip ? 3.0f : inf);
        scalar(p + name + ".output_min", clip ? -2.0f : -inf);
        scalar(p + name + ".output_max", clip ? 2.0f : inf);
      }
    };
    for (const char* ff : {"feed_forward1", "feed_forward2"}) {
      linear(std::string(ff) + ".ffw_layer_1", 4 * h, h);
      linear(std::string(ff) + ".ffw_layer_2", h, 4 * h);
      add(p + ff + std::string(".pre_layer_norm.weight"), llm::Shape({h}), 0.6f,
          1.4f);
      add(p + ff + std::string(".post_layer_norm.weight"), llm::Shape({h}),
          0.6f, 1.4f);
    }
    linear("self_attn.q_proj", h, h);
    linear("self_attn.k_proj", h, h);
    linear("self_attn.v_proj", h, h);
    linear("self_attn.post", h, h);
    add(p + "self_attn.relative_k_proj.weight", llm::Shape({h, h}), -0.5f,
        0.5f);
    add(p + "self_attn.per_dim_scale", llm::Shape({c.head_dim()}), -0.8f, 0.8f);
    linear("lconv1d.linear_start", 2 * h, h);
    linear("lconv1d.linear_end", h, h);
    add(p + "lconv1d.depthwise_conv1d.weight",
        llm::Shape({h, 1, c.conv_kernel_size}), -0.6f, 0.6f);
    add(p + "lconv1d.pre_layer_norm.weight", llm::Shape({h}), 0.6f, 1.4f);
    add(p + "lconv1d.conv_norm.weight", llm::Shape({h}), 0.6f, 1.4f);
    for (const char* n : {"norm_pre_attn", "norm_post_attn", "norm_out"})
      add(p + n + std::string(".weight"), llm::Shape({h}), 0.6f, 1.4f);
  }
  add(a + "output_proj.weight", llm::Shape({c.output_proj_dims, h}), -0.5f,
      0.5f);
  add(a + "output_proj.bias", llm::Shape({c.output_proj_dims}), -0.5f, 0.5f);
  add("model.embed_audio.embedding_projection.weight",
      llm::Shape({c.text_hidden, c.output_proj_dims}), -0.5f, 0.5f);
  return out;
}

Tensor get(const std::vector<NamedTensor>& file, const std::string& name) {
  for (std::size_t i = 0; i < file.size(); ++i)
    if (file[i].name == name) return file[i].value;
  LLM_CHECK_MSG(false, "в файле нет " << name);
  return file[0].value;
}

bool has(const std::vector<NamedTensor>& file, const std::string& name) {
  for (std::size_t i = 0; i < file.size(); ++i)
    if (file[i].name == name) return true;
  return false;
}

Row mat(const Tensor& w, const Row& x) {
  Row out(static_cast<std::size_t>(w.dim(0)), 0.0);
  for (int64_t i = 0; i < w.dim(0); ++i)
    for (int64_t j = 0; j < w.dim(1); ++j)
      out[i] += at(w, i * w.dim(1) + j) * x[j];
  return out;
}

Row clipped(const std::vector<NamedTensor>& file, const std::string& base,
            const Row& x, bool use) {
  Row in = x;
  const bool bounds = has(file, base + ".input_min");
  if (use && bounds) {
    const double lo = at(get(file, base + ".input_min"), 0);
    const double hi = at(get(file, base + ".input_max"), 0);
    for (double& v : in) v = std::min(std::max(v, lo), hi);
  }
  Row out = mat(get(file, base + ".linear.weight"), in);
  if (use && bounds) {
    const double lo = at(get(file, base + ".output_min"), 0);
    const double hi = at(get(file, base + ".output_max"), 0);
    for (double& v : out) v = std::min(std::max(v, lo), hi);
  }
  return out;
}

Row rms(const Row& x, const Tensor* w) {
  double mean = 0.0;
  for (double v : x) mean += v * v;
  mean /= static_cast<double>(x.size());
  const double scale = std::pow(mean + 1e-6, -0.5);
  Row out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] =
        x[i] * scale * (w != nullptr ? at(*w, static_cast<int64_t>(i)) : 1.0);
  return out;
}

Row clamp_all(const Row& x, double c) {
  Row out = x;
  for (double& v : out) v = std::min(std::max(v, -c), c);
  return out;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }
double softplus(double x) { return std::log1p(std::exp(x)); }

struct Options {
  bool clip = true;
  bool rel_position = true;
  bool softcap = true;
  bool mask_invalid = true;
  bool grad_clip = true;
};

bool invalid_key(const std::vector<char>& mask, int64_t key,
                 const Options& opt) {
  return opt.mask_invalid && mask[static_cast<std::size_t>(key)];
}

// Башня целиком, как она выписана у них (блоки, rel_shift, пятимерная маска).
std::vector<Row> reference(const Gemma4AudioConfig& c,
                           const std::vector<NamedTensor>& file,
                           const Tensor& mel, const std::vector<char>& invalid,
                           std::vector<char>* out_invalid, const Options& opt) {
  const std::string a = "model.audio_tower.";
  const int64_t frames = mel.dim(0);
  const int64_t h = c.hidden_size;
  const int64_t heads = c.num_attention_heads;
  const int64_t hd = c.head_dim();

  // Свёртки: (канал, время, частота), обнуление заполнителей до каждой,
  // padding = 1 со всех сторон, шаг 2, LayerNorm по каналам, ReLU.
  int64_t t = frames;
  int64_t f = c.input_feat_size();
  std::vector<std::vector<std::vector<double>>> grid(
      1, std::vector<std::vector<double>>(t, std::vector<double>(f)));
  for (int64_t i = 0; i < t; ++i)
    for (int64_t j = 0; j < f; ++j) grid[0][i][j] = at(mel, i * f + j);
  std::vector<char> mask = invalid;
  for (int layer = 0; layer < 2; ++layer) {
    const std::string base =
        a + "subsample_conv_projection.layer" + std::to_string(layer);
    const Tensor w = get(file, base + ".conv.weight");
    const Tensor norm = get(file, base + ".norm.weight");
    const int64_t cin = static_cast<int64_t>(grid.size());
    const int64_t cout = c.subsampling_conv_channels[layer];
    for (int64_t ch = 0; ch < cin; ++ch)
      for (int64_t i = 0; i < t; ++i)
        for (int64_t j = 0; j < f; ++j)
          if (mask[i]) grid[ch][i][j] = 0.0;
    const int64_t ot = (t + 2 - 3) / 2 + 1;
    const int64_t of = (f + 2 - 3) / 2 + 1;
    std::vector<std::vector<std::vector<double>>> next(
        cout,
        std::vector<std::vector<double>>(ot, std::vector<double>(of, 0.0)));
    for (int64_t o = 0; o < cout; ++o)
      for (int64_t y = 0; y < ot; ++y)
        for (int64_t x = 0; x < of; ++x) {
          double sum = 0.0;
          for (int64_t ci = 0; ci < cin; ++ci)
            for (int64_t ky = 0; ky < 3; ++ky)
              for (int64_t kx = 0; kx < 3; ++kx) {
                const int64_t iy = y * 2 - 1 + ky;
                const int64_t ix = x * 2 - 1 + kx;
                if (iy < 0 || iy >= t || ix < 0 || ix >= f) continue;
                sum += grid[ci][iy][ix] *
                       at(w, ((o * cin + ci) * 3 + ky) * 3 + kx);
              }
          next[o][y][x] = sum;
        }
    for (int64_t y = 0; y < ot; ++y)
      for (int64_t x = 0; x < of; ++x) {
        Row channels(cout);
        for (int64_t o = 0; o < cout; ++o) channels[o] = next[o][y][x];
        double mean = 0.0;
        for (double v : channels) mean += v;
        mean /= static_cast<double>(cout);
        double var = 0.0;
        for (double v : channels) var += (v - mean) * (v - mean);
        var /= static_cast<double>(cout);
        for (int64_t o = 0; o < cout; ++o)
          next[o][y][x] = std::max(
              0.0, (channels[o] - mean) / std::sqrt(var + 1e-6) * at(norm, o));
      }
    std::vector<char> thinned;
    for (std::size_t i = 0; i < mask.size(); i += 2) thinned.push_back(mask[i]);
    mask = thinned;
    grid = next;
    t = ot;
    f = of;
  }
  std::vector<Row> x(t);
  for (int64_t i = 0; i < t; ++i) {
    Row flat;
    for (int64_t j = 0; j < f; ++j)
      for (int64_t o = 0; o < c.subsampling_conv_channels[1]; ++o)
        flat.push_back(grid[o][i][j]);
    x[i] =
        mat(get(file, a + "subsample_conv_projection.input_proj_linear.weight"),
            flat);
  }

  const double gc = opt.grad_clip ? c.gradient_clipping : 1e30;
  const int64_t chunk = c.attention_chunk_size;
  const int64_t past = c.attention_context_left - 1;
  const int64_t future = c.attention_context_right;
  const int64_t context = chunk + past + future;
  const int64_t rows = context / 2 + 1;
  const int64_t num_blocks = (t + chunk - 1) / chunk;

  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = a + "layers." + std::to_string(l) + ".";
    const auto ffw = [&](const std::string& name, const std::vector<Row>& in) {
      const Tensor pre = get(file, p + name + ".pre_layer_norm.weight");
      const Tensor post = get(file, p + name + ".post_layer_norm.weight");
      std::vector<Row> out(in.size());
      for (std::size_t i = 0; i < in.size(); ++i) {
        Row y = rms(clamp_all(in[i], gc), &pre);
        y = clipped(file, p + name + ".ffw_layer_1", y, opt.clip);
        for (double& v : y) v = silu(v);
        y = clipped(file, p + name + ".ffw_layer_2", y, opt.clip);
        y = rms(clamp_all(y, gc), &post);
        out[i].resize(h);
        for (int64_t j = 0; j < h; ++j)
          out[i][j] = in[i][j] + y[j] * c.residual_weight;
      }
      return out;
    };
    std::vector<Row> hs = ffw("feed_forward1", x);
    const std::vector<Row> residual = hs;
    const Tensor pre_attn = get(file, p + "norm_pre_attn.weight");
    std::vector<Row> normed(t);
    for (int64_t i = 0; i < t; ++i)
      normed[i] = rms(clamp_all(hs[i], gc), &pre_attn);

    // Внимание блоками.
    const Tensor pds = get(file, p + "self_attn.per_dim_scale");
    const double q_scale =
        std::pow(static_cast<double>(hd), -0.5) / std::log(2.0);
    const double k_scale = std::log(1.0 + std::exp(1.0)) / std::log(2.0);
    std::vector<Row> q(t), k(t), v(t);
    for (int64_t i = 0; i < t; ++i) {
      q[i] = clipped(file, p + "self_attn.q_proj", normed[i], opt.clip);
      k[i] = clipped(file, p + "self_attn.k_proj", normed[i], opt.clip);
      v[i] = clipped(file, p + "self_attn.v_proj", normed[i], opt.clip);
      for (int64_t g = 0; g < heads; ++g)
        for (int64_t d = 0; d < hd; ++d) {
          q[i][g * hd + d] *= q_scale * softplus(at(pds, d));
          k[i][g * hd + d] *= k_scale;
        }
    }
    // Относительный сигнал и его проекция.
    const int64_t timescales = h / 2;
    const double increment =
        std::log(1.0e4) /
        static_cast<double>(std::max<int64_t>(timescales - 1, 1));
    std::vector<Row> relative(rows);
    for (int64_t r = 0; r < rows; ++r) {
      Row signal(h);
      const double position = static_cast<double>(context / 2 - r);
      for (int64_t i = 0; i < timescales; ++i) {
        const double inv = std::exp(-static_cast<double>(i) * increment);
        signal[i] = std::sin(position * inv);
        signal[timescales + i] = std::cos(position * inv);
      }
      relative[r] =
          mat(get(file, p + "self_attn.relative_k_proj.weight"), signal);
    }
    std::vector<Row> attended(t, Row(h, 0.0));
    for (int64_t b = 0; b < num_blocks; ++b) {
      for (int64_t g = 0; g < heads; ++g) {
        // bd до сдвига: (блок, rows), потом rel_shift: дополнение до
        // context + 1 колонки, плоская переразметка, обрезка до block *
        // context.
        std::vector<std::vector<double>> bd0(
            chunk, std::vector<double>(context + 1, 0.0));
        for (int64_t i = 0; i < chunk; ++i) {
          const int64_t qi = b * chunk + i;
          for (int64_t r = 0; r < rows; ++r) {
            double dot = 0.0;
            if (qi < t && opt.rel_position)
              for (int64_t d = 0; d < hd; ++d)
                dot += q[qi][g * hd + d] * relative[r][g * hd + d];
            bd0[i][r] = dot;
          }
        }
        std::vector<double> flat;
        for (int64_t i = 0; i < chunk; ++i)
          for (int64_t j = 0; j < context + 1; ++j) flat.push_back(bd0[i][j]);
        for (int64_t i = 0; i < chunk; ++i) {
          const int64_t qi = b * chunk + i;
          if (qi >= t) continue;
          std::vector<double> score(context);
          std::vector<char> closed(context, 0);
          for (int64_t j = 0; j < context; ++j) {
            const int64_t key = b * chunk - past + j;
            double ac = 0.0;
            if (key >= 0 && key < t)
              for (int64_t d = 0; d < hd; ++d)
                ac += q[qi][g * hd + d] * k[key][g * hd + d];
            double logit = ac + flat[i * context + j];
            if (opt.softcap)
              logit = std::tanh(logit / c.attention_logit_cap) *
                      c.attention_logit_cap;
            score[j] = logit;
            const bool outside = key < 0 || key >= t;
            const bool bad_key = !outside && invalid_key(mask, key, opt);
            const int64_t distance = qi - key;
            const bool window = distance > past || -distance > future;
            closed[j] = outside || bad_key || window;
            if (closed[j]) score[j] = c.attention_invalid_logits_value;
          }
          double top = score[0];
          for (double sc : score) top = std::max(top, sc);
          double sum = 0.0;
          for (double& sc : score) sum += (sc = std::exp(sc - top));
          for (int64_t j = 0; j < context; ++j) {
            const int64_t key = b * chunk - past + j;
            if (key < 0 || key >= t) continue;
            for (int64_t d = 0; d < hd; ++d)
              attended[qi][g * hd + d] += score[j] / sum * v[key][g * hd + d];
          }
        }
      }
    }
    for (int64_t i = 0; i < t; ++i)
      attended[i] = clipped(file, p + "self_attn.post", attended[i], opt.clip);
    const Tensor post_attn = get(file, p + "norm_post_attn.weight");
    for (int64_t i = 0; i < t; ++i) {
      Row y = rms(clamp_all(attended[i], gc), &post_attn);
      for (int64_t j = 0; j < h; ++j) hs[i][j] = y[j] + residual[i][j];
    }

    // Лёгкая свёртка.
    const Tensor lpre = get(file, p + "lconv1d.pre_layer_norm.weight");
    const Tensor lnorm = get(file, p + "lconv1d.conv_norm.weight");
    const Tensor dw = get(file, p + "lconv1d.depthwise_conv1d.weight");
    std::vector<Row> glu(t);
    for (int64_t i = 0; i < t; ++i) {
      Row y = clipped(file, p + "lconv1d.linear_start", rms(hs[i], &lpre),
                      opt.clip);
      glu[i].resize(h);
      for (int64_t j = 0; j < h; ++j)
        glu[i][j] = y[j] / (1.0 + std::exp(-y[h + j]));
    }
    std::vector<Row> next(t);
    for (int64_t i = 0; i < t; ++i) {
      Row y(h, 0.0);
      for (int64_t j = 0; j < h; ++j)
        for (int64_t kk = 0; kk < c.conv_kernel_size; ++kk) {
          const int64_t src = i - (c.conv_kernel_size - 1) + kk;
          if (src >= 0)
            y[j] += glu[src][j] * at(dw, j * c.conv_kernel_size + kk);
        }
      y = rms(clamp_all(y, gc), &lnorm);
      for (double& value : y) value = silu(value);
      y = clipped(file, p + "lconv1d.linear_end", y, opt.clip);
      next[i].resize(h);
      for (int64_t j = 0; j < h; ++j) next[i][j] = y[j] + hs[i][j];
    }
    next = ffw("feed_forward2", next);
    const Tensor norm_out = get(file, p + "norm_out.weight");
    for (int64_t i = 0; i < t; ++i)
      x[i] = rms(clamp_all(next[i], gc), &norm_out);
  }
  std::vector<Row> out(t);
  const Tensor bias = get(file, a + "output_proj.bias");
  for (int64_t i = 0; i < t; ++i) {
    out[i] = mat(get(file, a + "output_proj.weight"), x[i]);
    for (int64_t j = 0; j < c.output_proj_dims; ++j) out[i][j] += at(bias, j);
  }
  *out_invalid = mask;
  return out;
}

void load(const std::vector<NamedTensor>& file, Gemma4AudioEncoder* encoder,
          const std::string& path) {
  llm::serialize::write_safetensors(path, file);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::serialize::import_gemma4_audio_weights(loaded, encoder);
}

double compare(const Tensor& got, const std::vector<Row>& want,
               double* signal) {
  double worst = 0.0;
  *signal = 0.0;
  for (std::size_t r = 0; r < want.size(); ++r)
    for (std::size_t j = 0; j < want[r].size(); ++j) {
      worst = std::max(
          worst,
          std::fabs(at(got, static_cast<int64_t>(r * want[r].size() + j)) -
                    want[r][j]));
      *signal = std::max(*signal, std::fabs(want[r][j]));
    }
  return worst;
}

double gap(const std::vector<Row>& a, const std::vector<Row>& b) {
  double worst = 0.0;
  for (std::size_t r = 0; r < std::min(a.size(), b.size()); ++r)
    for (std::size_t j = 0; j < a[r].size(); ++j)
      worst = std::max(worst, std::fabs(a[r][j] - b[r][j]));
  return worst;
}

}  // namespace

LLM_TEST(Gemma4Audio, MatchesBlockwiseReferenceWithHoleTailAndClipping) {
  const Gemma4AudioConfig c = small_config();
  const std::vector<NamedTensor> file = audio_file(c, true);
  Gemma4AudioEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4a.safetensors");
  const int frames = 40;
  const Tensor mel =
      random_tensor(llm::Shape({frames, c.input_feat_size()}), 71, -1.0f, 1.0f);
  // Дырка (кадры 8..11, то есть выход 2) и длинный хвост заполнителей (кадры
  // 17..39): у последних строк выхода закрыты ВСЕ слоты окна.
  std::vector<char> invalid(frames, 0);
  for (int i = 8; i < 12; ++i) invalid[i] = 1;
  for (int i = 17; i < frames; ++i) invalid[i] = 1;
  std::vector<char> out_invalid;
  const Var out = encoder.encode(mel, invalid, &out_invalid);
  std::vector<char> want_invalid;
  const std::vector<Row> want =
      reference(c, file, mel, invalid, &want_invalid, Options());
  LLM_CHECK(out_invalid == want_invalid);
  LLM_CHECK_EQ(out.shape(), llm::Shape({static_cast<int64_t>(want.size()),
                                        c.output_proj_dims}));
  int holes = 0, tail = 0;
  for (std::size_t i = 0; i < out_invalid.size(); ++i) {
    if (out_invalid[i]) (i < 4 ? holes : tail)++;
  }
  LLM_CHECK_MSG(holes == 1 && tail >= 5,
                "в выходе нет дырки или длинного хвоста");
  double signal = 0.0;
  const double worst = compare(out.value(), want, &signal);
  std::printf(
      "  звук Gemma 4 против блочного эталона: расхождение %.3g при "
      "размахе %.3g\n",
      worst, signal);
  LLM_CHECK_MSG(signal > 0.5, "выход слишком мал для проверки");
  LLM_CHECK_MSG(worst < 5e-4 * signal, "расхождение с эталоном " << worst);

  const struct {
    const char* what;
    Options options;
  } variants[5] = {{"границы ограничения", {false, true, true, true, true}},
                   {"относительная позиция", {true, false, true, true, true}},
                   {"мягкий предел", {true, true, false, true, true}},
                   {"маска заполнителей", {true, true, true, false, true}},
                   {"ограничение градиента", {true, true, true, true, false}}};
  for (int i = 0; i < 5; ++i) {
    std::vector<char> ignored;
    const double distance = gap(
        reference(c, file, mel, invalid, &ignored, variants[i].options), want);
    std::printf("  чувствительность, %s: %.3g\n", variants[i].what, distance);
    LLM_CHECK_MSG(distance > 20.0 * worst && distance > 1e-2 * signal,
                  variants[i].what << " не видно в эталоне: " << distance);
  }
  std::remove("/tmp/llm_g4a.safetensors");
}

LLM_TEST(Gemma4Audio, ReleasedStyleContextWithoutFutureMatchesReference) {
  // Как у выпущенных: будущего контекста нет (right = 0), блок 3, контекст 6.
  Gemma4AudioConfig c = small_config();
  c.attention_context_right = 0;
  c.use_clipped_linears = false;
  const std::vector<NamedTensor> file = audio_file(c, false);
  Gemma4AudioEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4a_r0.safetensors");
  const Tensor mel = random_tensor(llm::Shape({28, 8}), 72, -1.0f, 1.0f);
  std::vector<char> invalid(28, 0);
  for (int i = 25; i < 28; ++i) invalid[i] = 1;
  std::vector<char> out_invalid;
  const Var out = encoder.encode(mel, invalid, &out_invalid);
  std::vector<char> want_invalid;
  const std::vector<Row> want =
      reference(c, file, mel, invalid, &want_invalid, Options());
  double signal = 0.0;
  const double worst = compare(out.value(), want, &signal);
  LLM_CHECK_MSG(worst < 5e-4 * signal, "расхождение с эталоном " << worst);
  std::remove("/tmp/llm_g4a_r0.safetensors");
}

LLM_TEST(Gemma4Audio, ProjectorMatchesRmsNormWithoutWeightThenMatrix) {
  const Gemma4AudioConfig c = small_config();
  const std::vector<NamedTensor> file = audio_file(c, false);
  Gemma4AudioEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4a_emb.safetensors");
  const Tensor soft =
      random_tensor(llm::Shape({3, c.output_proj_dims}), 90, -2.0f, 2.0f);
  const Var out = encoder.embed(Var::constant(soft));
  const Tensor weight =
      get(file, "model.embed_audio.embedding_projection.weight");
  double worst = 0.0;
  double signal = 0.0;
  for (int r = 0; r < 3; ++r) {
    Row row(c.output_proj_dims);
    for (int j = 0; j < c.output_proj_dims; ++j)
      row[j] = at(soft, r * c.output_proj_dims + j);
    const Row expected = mat(weight, rms(row, nullptr));
    for (int j = 0; j < c.text_hidden; ++j) {
      worst = std::max(worst, std::fabs(at(out.value(), r * c.text_hidden + j) -
                                        expected[j]));
      signal = std::max(signal, std::fabs(expected[j]));
    }
  }
  LLM_CHECK_MSG(signal > 0.1, "выход слишком мал");
  LLM_CHECK_MSG(worst < 1e-5, "проектор разошёлся с эталоном: " << worst);
  std::remove("/tmp/llm_g4a_emb.safetensors");
}

LLM_TEST(Gemma4Audio, RefusesBadInputConfigAndFiles) {
  const Gemma4AudioConfig c = small_config();
  Gemma4AudioEncoder encoder(c, 5);
  std::vector<char> out_invalid;
  const Tensor mel = random_tensor(llm::Shape({12, 8}), 73);
  LLM_EXPECT_THROWS(encoder.encode(random_tensor(llm::Shape({12, 9}), 73),
                                   std::vector<char>(12, 0), &out_invalid));
  LLM_EXPECT_THROWS(
      encoder.encode(mel, std::vector<char>(11, 0), &out_invalid));

  Gemma4AudioConfig bad = c;
  bad.hidden_size = 15;
  LLM_EXPECT_THROWS(bad.validate());
  bad = c;
  bad.subsampling_conv_channels[0] = 6;  // не делится на 4
  LLM_EXPECT_THROWS(bad.validate());
  bad = c;
  bad.attention_logit_cap = 0.0f;
  LLM_EXPECT_THROWS(bad.validate());
  bad = c;
  bad.attention_context_left = 0;
  LLM_EXPECT_THROWS(bad.validate());
  // Блок длиннее, чем rel_shift у них переносит без заворота строк сигнала.
  bad = c;
  bad.attention_chunk_size = 9;
  bad.attention_context_left = 1;
  bad.attention_context_right = 0;
  LLM_EXPECT_THROWS(bad.validate());

  std::vector<NamedTensor> file = audio_file(c, true);
  std::vector<NamedTensor> without = file;
  without.erase(without.begin() + 4);
  llm::serialize::write_safetensors("/tmp/llm_g4a_bad.safetensors", without);
  LLM_EXPECT_THROWS(llm::serialize::import_gemma4_audio_weights(
      llm::serialize::SafeTensors::load("/tmp/llm_g4a_bad.safetensors"),
      &encoder));
  std::vector<NamedTensor> reshaped = file;
  reshaped[0].value = random_tensor(llm::Shape({8, 1, 5, 5}), 1);
  llm::serialize::write_safetensors("/tmp/llm_g4a_bad.safetensors", reshaped);
  LLM_EXPECT_THROWS(llm::serialize::import_gemma4_audio_weights(
      llm::serialize::SafeTensors::load("/tmp/llm_g4a_bad.safetensors"),
      &encoder));
  llm::serialize::write_safetensors("/tmp/llm_g4a_bad.safetensors", file);
  LLM_CHECK_EQ(
      llm::serialize::import_gemma4_audio_weights(
          llm::serialize::SafeTensors::load("/tmp/llm_g4a_bad.safetensors"),
          &encoder),
      static_cast<int64_t>(file.size()));
  std::remove("/tmp/llm_g4a_bad.safetensors");
}

LLM_TEST(Gemma4Audio, GradientsReachTheTowerWeights) {
  Gemma4AudioConfig c = small_config();
  c.use_clipped_linears = false;
  const std::vector<NamedTensor> file = audio_file(c, false);
  Gemma4AudioEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4a_grad.safetensors");
  const Tensor mel = random_tensor(llm::Shape({16, 8}), 74, -1.0f, 1.0f);
  const std::vector<char> invalid(16, 0);
  const Tensor weights = random_tensor(llm::Shape({4, c.output_proj_dims}), 75);
  const auto loss = [&]() {
    std::vector<char> ignored;
    return llm::autograd::sum_all(llm::autograd::mul(
        encoder.encode(mel, invalid, &ignored), Var::constant(weights)));
  };
  std::vector<llm::nn::VisionParameter> params = encoder.tower_parameters();
  int checked = 0;
  for (std::size_t p = 0; p < params.size(); ++p) {
    const std::string& name = params[p].name;
    const bool wanted =
        name == "subsample_conv_projection.layer0.conv.weight" ||
        name == "subsample_conv_projection.layer1.norm.weight" ||
        name == "layers.0.self_attn.relative_k_proj.weight" ||
        name == "layers.1.self_attn.per_dim_scale" ||
        name == "layers.0.lconv1d.depthwise_conv1d.weight" ||
        name == "layers.1.feed_forward2.post_layer_norm.weight" ||
        name == "output_proj.bias";
    if (!wanted) continue;
    for (std::size_t q = 0; q < params.size(); ++q)
      params[q].value->zero_grad();
    loss().backward();
    Tensor& value = params[p].value->value();
    const Tensor analytic = params[p].value->grad().clone();
    double scale = 0.0;
    for (int64_t i = 0; i < analytic.numel(); ++i)
      scale =
          std::max(scale, static_cast<double>(std::fabs(analytic.data()[i])));
    LLM_CHECK_MSG(scale > 1e-6, "нулевой градиент у " << name);
    double worst = 0.0;
    const int64_t stride = std::max<int64_t>(1, value.numel() / 10);
    for (int64_t i = 0; i < value.numel(); i += stride) {
      const float keep = value.data()[i];
      double up;
      double down;
      {
        llm::autograd::NoGradGuard no_grad;
        value.data()[i] = keep + 2e-3f;
        up = loss().value().data()[0];
        value.data()[i] = keep - 2e-3f;
        down = loss().value().data()[0];
      }
      value.data()[i] = keep;
      worst =
          std::max(worst, std::fabs((up - down) / 4e-3 - analytic.data()[i]));
    }
    LLM_CHECK_MSG(
        worst < 0.03 * scale + 1e-3,
        "градиент " << name << ": ошибка " << worst << " при " << scale);
    ++checked;
  }
  LLM_CHECK_EQ(checked, 7);
  std::remove("/tmp/llm_g4a_grad.safetensors");
}

LLM_TEST(Gemma4Audio, ConfigIsReadFromTheWrapperWithClassDefaults) {
  const auto parse = [](const std::string& audio, const std::string& tail) {
    return llm::serialize::parse_hf_config(
        "{\"model_type\":\"gemma4\",\"text_config\":{\"model_type\":\"gemma4_"
        "text\",\"hidden_size\":1536,\"num_hidden_layers\":30,\"head_dim\":"
        "256,\"global_head_dim\":512,\"num_attention_heads\":8}" +
            (audio.empty() ? "" : ",\"audio_config\":" + audio) + tail + "}",
        "g4a", 64);
  };
  LLM_CHECK(!parse("", "").has_gemma4_audio);
  const llm::serialize::HfConfig plain = parse("{}", "");
  LLM_CHECK(plain.has_gemma4_audio);
  const Gemma4AudioConfig& d = plain.gemma4_audio;
  LLM_CHECK_EQ(d.hidden_size, static_cast<int64_t>(1024));
  LLM_CHECK_EQ(d.num_hidden_layers, static_cast<int64_t>(12));
  LLM_CHECK_EQ(d.num_attention_heads, static_cast<int64_t>(8));
  LLM_CHECK_EQ(d.subsampling_conv_channels[0], static_cast<int64_t>(128));
  LLM_CHECK_EQ(d.subsampling_conv_channels[1], static_cast<int64_t>(32));
  LLM_CHECK_EQ(d.conv_kernel_size, static_cast<int64_t>(5));
  LLM_CHECK_EQ(d.attention_chunk_size, static_cast<int64_t>(12));
  LLM_CHECK_EQ(d.attention_context_left, static_cast<int64_t>(13));
  LLM_CHECK_EQ(d.attention_context_right, static_cast<int64_t>(0));
  LLM_CHECK_EQ(d.output_proj_dims, static_cast<int64_t>(1536));
  LLM_CHECK(d.residual_weight == 0.5f && d.attention_logit_cap == 50.0f);
  LLM_CHECK(d.attention_invalid_logits_value == -1.0e9f);
  LLM_CHECK(d.use_clipped_linears);
  LLM_CHECK(d.rms_norm_eps == 1e-6f && d.gradient_clipping == 1e10f);
  LLM_CHECK_EQ(d.text_hidden, static_cast<int64_t>(1536));

  const llm::serialize::HfConfig set = parse(
      "{\"model_type\":\"gemma4_audio\",\"hidden_size\":512,"
      "\"num_hidden_layers\":6,\"num_attention_heads\":4,"
      "\"subsampling_conv_channels\":[64,16],\"conv_kernel_size\":3,"
      "\"residual_weight\":0.25,\"attention_chunk_size\":8,"
      "\"attention_context_left\":9,\"attention_context_right\":1,"
      "\"attention_logit_cap\":30.0,\"attention_invalid_logits_value\":-2e9,"
      "\"use_clipped_linears\":false,\"rms_norm_eps\":1e-5,"
      "\"gradient_clipping\":100.0,\"output_proj_dims\":768}",
      ",\"audio_token_id\":258881,\"boa_token_id\":256000,"
      "\"eoa_token_index\":258883");
  const Gemma4AudioConfig& s = set.gemma4_audio;
  LLM_CHECK_EQ(s.hidden_size, static_cast<int64_t>(512));
  LLM_CHECK_EQ(s.num_hidden_layers, static_cast<int64_t>(6));
  LLM_CHECK_EQ(s.num_attention_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(s.subsampling_conv_channels[0], static_cast<int64_t>(64));
  LLM_CHECK_EQ(s.subsampling_conv_channels[1], static_cast<int64_t>(16));
  LLM_CHECK_EQ(s.conv_kernel_size, static_cast<int64_t>(3));
  LLM_CHECK(s.residual_weight == 0.25f);
  LLM_CHECK_EQ(s.attention_chunk_size, static_cast<int64_t>(8));
  LLM_CHECK_EQ(s.attention_context_left, static_cast<int64_t>(9));
  LLM_CHECK_EQ(s.attention_context_right, static_cast<int64_t>(1));
  LLM_CHECK(s.attention_logit_cap == 30.0f);
  LLM_CHECK(s.attention_invalid_logits_value == -2.0e9f);
  LLM_CHECK(!s.use_clipped_linears);
  LLM_CHECK(s.rms_norm_eps == 1e-5f && s.gradient_clipping == 100.0f);
  LLM_CHECK_EQ(s.output_proj_dims, static_cast<int64_t>(768));
  LLM_CHECK_EQ(set.audio_token_id, static_cast<int64_t>(258881));
  LLM_CHECK_EQ(set.audio_start_token_id, static_cast<int64_t>(256000));
  LLM_CHECK_EQ(set.audio_end_token_id, static_cast<int64_t>(258883));

  LLM_EXPECT_THROWS(parse("{\"mystery\":1}", ""));
  LLM_EXPECT_THROWS(parse("{\"hidden_act\":\"gelu\"}", ""));
  LLM_EXPECT_THROWS(parse("{\"subsampling_conv_channels\":[64]}", ""));
  LLM_EXPECT_THROWS(parse("{\"hidden_size\":15}", ""));
  LLM_EXPECT_THROWS(parse("[]", ""));
}
