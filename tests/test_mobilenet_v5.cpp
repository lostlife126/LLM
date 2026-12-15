// Зрительная башня Gemma 3n: MobileNetV5. Эталон написан на double и циклах в
// раскладке PyTorch (NCHW, ядра (Cout, Cin, kh, kw)) — той самой, что лежит в
// файлах, — поэтому совпадение с ним проверяет и сами блоки, и перевод весов.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "gradcheck.h"
#include "nn/mobilenet_v5.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::MobileNetV5Block;
using llm::nn::MobileNetV5Config;
using llm::nn::MobileNetV5Encoder;
using llm::serialize::NamedTensor;
using llm::serialize::SafeTensors;

struct Img {
  int64_t c = 0, h = 0, w = 0;
  std::vector<double> d;
  Img() {}
  Img(int64_t c_, int64_t h_, int64_t w_)
      : c(c_), h(h_), w(w_), d(static_cast<std::size_t>(c_ * h_ * w_), 0.0) {}
  double& at(int64_t ch, int64_t y, int64_t x) {
    return d[static_cast<std::size_t>((ch * h + y) * w + x)];
  }
  double at(int64_t ch, int64_t y, int64_t x) const {
    return d[static_cast<std::size_t>((ch * h + y) * w + x)];
  }
};

using Weights = std::map<std::string, Tensor>;

std::vector<std::vector<MobileNetV5Block>> stages_of(
    const std::vector<std::vector<std::string>>& text) {
  std::vector<std::vector<MobileNetV5Block>> out;
  for (const auto& stage : text) {
    std::vector<MobileNetV5Block> blocks;
    for (const std::string& s : stage) {
      const std::vector<MobileNetV5Block> one =
          MobileNetV5Config::parse_block(s);
      blocks.insert(blocks.end(), one.begin(), one.end());
    }
    out.push_back(blocks);
  }
  return out;
}

MobileNetV5Config tiny(int64_t image, int64_t resolution) {
  MobileNetV5Config c;
  c.image_size = image;
  c.stem_channels = 8;
  c.stages =
      stages_of({{"er_r1_k3_s2_e2_c8", "er_r1_k3_s1_e2_c8"},
                 {"uir_r1_a3_k3_s2_e2_c16", "uir_r1_a0_k0_s1_e2_c24"},
                 {"uir_r1_a3_k5_s2_e2_c24", "mqa_r1_k3_h2_v2_s1_d4_c24",
                  "uir_r1_a0_k0_s1_e2_c24", "mqa_r1_k3_h2_s1_d4_c24"},
                 {"uir_r1_a0_k3_p3_s2_e2_c32", "mqa_r1_k3_h2_s1_d8_c32"}});
  c.msfa_channels = 16;
  c.msfa_resolution = resolution;
  c.text_hidden = 12;
  c.vocab_size = 5;
  c.layer_scale_init = 0.3f;
  c.validate();
  return c;
}

void scatter(MobileNetV5Encoder* encoder, uint32_t seed) {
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
          (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.9f;
    }
  }
}

int64_t divisible(double v) {
  int64_t r = static_cast<int64_t>(v + 4.0) / 8 * 8;
  r = std::max<int64_t>(r, 8);
  if (static_cast<double>(r) < 0.9 * v) r += 8;
  return r;
}

Tensor random_like(const std::vector<int64_t>& dims, uint32_t* state,
                   float amp) {
  Tensor t = Tensor::zeros(llm::Shape(dims));
  for (int64_t i = 0; i < t.numel(); ++i) {
    *state = *state * 1664525u + 1013904223u;
    t.data()[i] = (static_cast<float>(*state >> 8) / 16777216.0f - 0.5f) * amp;
  }
  return t;
}

// Тензоры файла в раскладке PyTorch, под именами timm: форма каждого выведена
// здесь заново из описания блоков, а не из самой башни.
Weights make_weights(const MobileNetV5Config& c, uint32_t seed) {
  Weights w;
  uint32_t state = seed;
  const auto add = [&](const std::string& name, std::vector<int64_t> dims,
                       float amp = 0.9f) {
    w[name] = random_like(dims, &state, amp);
  };
  const int64_t stem = divisible(static_cast<double>(c.stem_channels));
  add("conv_stem.conv.weight", {stem, c.in_channels, 3, 3});
  add("conv_stem.conv.bias", {stem});
  add("conv_stem.bn.weight", {stem});
  int64_t in = stem;
  std::vector<int64_t> stage_out;
  for (std::size_t si = 0; si < c.stages.size(); ++si) {
    for (std::size_t bi = 0; bi < c.stages[si].size(); ++bi) {
      const MobileNetV5Block& b = c.stages[si][bi];
      const std::string p =
          "blocks." + std::to_string(si) + "." + std::to_string(bi) + ".";
      const int64_t out = divisible(static_cast<double>(b.out_channels));
      const int64_t mid = divisible(static_cast<double>(in) * b.exp_ratio);
      if (b.kind == MobileNetV5Block::kEdgeResidual) {
        add(p + "conv_exp.weight", {mid, in, b.exp_kernel, b.exp_kernel});
        add(p + "bn1.weight", {mid});
        add(p + "conv_pwl.weight", {out, mid, 1, 1});
        add(p + "bn2.weight", {out});
      } else if (b.kind == MobileNetV5Block::kInvertedResidual) {
        if (b.start_kernel > 0) {
          add(p + "dw_start.conv.weight",
              {in, 1, b.start_kernel, b.start_kernel});
          add(p + "dw_start.bn.weight", {in});
        }
        add(p + "pw_exp.conv.weight", {mid, in, 1, 1});
        add(p + "pw_exp.bn.weight", {mid});
        if (b.mid_kernel > 0) {
          add(p + "dw_mid.conv.weight", {mid, 1, b.mid_kernel, b.mid_kernel});
          add(p + "dw_mid.bn.weight", {mid});
        }
        add(p + "pw_proj.conv.weight", {out, mid, 1, 1});
        add(p + "pw_proj.bn.weight", {out});
        if (b.end_kernel > 0) {
          add(p + "dw_end.conv.weight", {out, 1, b.end_kernel, b.end_kernel});
          add(p + "dw_end.bn.weight", {out});
        }
        add(p + "layer_scale.gamma", {out}, 0.6f);
      } else {
        add(p + "norm.weight", {in});
        add(p + "attn.query.proj.weight", {b.heads * b.key_dim, in, 1, 1});
        if (b.kv_stride > 1) {
          add(p + "attn.key.down_conv.weight",
              {in, 1, b.mid_kernel, b.mid_kernel});
          add(p + "attn.key.norm.weight", {in});
        }
        add(p + "attn.key.proj.weight", {b.key_dim, in, 1, 1});
        if (b.kv_stride > 1) {
          add(p + "attn.value.down_conv.weight",
              {in, 1, b.mid_kernel, b.mid_kernel});
          add(p + "attn.value.norm.weight", {in});
        }
        add(p + "attn.value.proj.weight", {b.key_dim, in, 1, 1});
        add(p + "attn.output.proj.weight", {out, b.heads * b.key_dim, 1, 1});
        add(p + "layer_scale.gamma", {out}, 0.6f);
      }
      in = out;
    }
    stage_out.push_back(in);
  }
  const int64_t msfa_in =
      stage_out[static_cast<std::size_t>(c.msfa_stages[0])] +
      stage_out[static_cast<std::size_t>(c.msfa_stages[1])];
  const int64_t msfa_mid =
      divisible(static_cast<double>(msfa_in) * c.msfa_expansion);
  add("msfa.ffn.pw_exp.conv.weight", {msfa_mid, msfa_in, 1, 1});
  add("msfa.ffn.pw_exp.bn.weight", {msfa_mid});
  add("msfa.ffn.pw_proj.conv.weight", {c.msfa_channels, msfa_mid, 1, 1});
  add("msfa.ffn.pw_proj.bn.weight", {c.msfa_channels});
  add("msfa.norm.weight", {c.msfa_channels});
  return w;
}

Weights make_embedder(const MobileNetV5Config& c, uint32_t seed) {
  Weights w;
  uint32_t state = seed;
  w["embedding.weight"] =
      random_like({c.vocab_size, c.msfa_channels}, &state, 0.9f);
  w["hard_embedding_norm.weight"] =
      random_like({c.msfa_channels}, &state, 0.9f);
  w["soft_embedding_norm.weight"] =
      random_like({c.msfa_channels}, &state, 0.9f);
  w["embedding_projection.weight"] =
      random_like({c.text_hidden, c.msfa_channels}, &state, 0.9f);
  return w;
}

void write_file(const std::string& path, const Weights& tower,
                const Weights& embedder) {
  std::vector<NamedTensor> file;
  for (const auto& kv : tower) {
    NamedTensor t;
    t.name = "model.vision_tower.timm_model." + kv.first;
    t.value = kv.second;
    file.push_back(t);
  }
  for (const auto& kv : embedder) {
    NamedTensor t;
    t.name = "model.embed_vision." + kv.first;
    t.value = kv.second;
    file.push_back(t);
  }
  llm::serialize::write_safetensors(path, file);
}

// --- эталон ---

double gelu_tanh(double x) {
  return 0.5 * x *
         (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

// Свёртка «same» по TensorFlow; weight (Cout, Cin / groups, kh, kw).
Img conv_ref(const Img& x, const Tensor& weight, const Tensor* bias,
             int64_t stride, bool depthwise) {
  const Tensor w = weight.contiguous();
  const int64_t cout = w.dim(0), cin_g = w.dim(1), kh = w.dim(2), kw = w.dim(3);
  const auto pad_of = [&](int64_t n, int64_t k) {
    const int64_t out = (n + stride - 1) / stride;
    const int64_t total = std::max<int64_t>((out - 1) * stride + k - n, 0);
    return std::pair<int64_t, int64_t>(out, total / 2);
  };
  const auto py = pad_of(x.h, kh);
  const auto px = pad_of(x.w, kw);
  Img y(cout, py.first, px.first);
  for (int64_t oc = 0; oc < cout; ++oc)
    for (int64_t oy = 0; oy < y.h; ++oy)
      for (int64_t ox = 0; ox < y.w; ++ox) {
        double s = bias != nullptr
                       ? static_cast<double>(bias->contiguous().data()[oc])
                       : 0.0;
        for (int64_t ic = 0; ic < cin_g; ++ic)
          for (int64_t ky = 0; ky < kh; ++ky)
            for (int64_t kx = 0; kx < kw; ++kx) {
              const int64_t iy = oy * stride - py.second + ky;
              const int64_t ix = ox * stride - px.second + kx;
              if (iy < 0 || iy >= x.h || ix < 0 || ix >= x.w) continue;
              const int64_t src = depthwise ? oc : ic;
              s += static_cast<double>(
                       w.data()[((oc * cin_g + ic) * kh + ky) * kw + kx]) *
                   x.at(src, iy, ix);
            }
        y.at(oc, oy, ox) = s;
      }
  return y;
}

Img rms_ref(const Img& x, const Tensor& weight, bool act) {
  const Tensor w = weight.contiguous();
  Img y = x;
  for (int64_t py = 0; py < x.h; ++py)
    for (int64_t px = 0; px < x.w; ++px) {
      double m = 0.0;
      for (int64_t c = 0; c < x.c; ++c) m += x.at(c, py, px) * x.at(c, py, px);
      m /= static_cast<double>(x.c);
      const double inv = 1.0 / std::sqrt(m + 1e-6);
      for (int64_t c = 0; c < x.c; ++c) {
        double v = x.at(c, py, px) * inv * static_cast<double>(w.data()[c]);
        y.at(c, py, px) = act ? gelu_tanh(v) : v;
      }
    }
  return y;
}

Img scale_ref(const Img& x, const Tensor& gamma) {
  Img y = x;
  const Tensor g = gamma.contiguous();
  for (int64_t c = 0; c < x.c; ++c)
    for (int64_t i = 0; i < x.h * x.w; ++i)
      y.d[static_cast<std::size_t>(c * x.h * x.w + i)] *= g.data()[c];
  return y;
}

Img add_ref(const Img& a, const Img& b) {
  Img y = a;
  for (std::size_t i = 0; i < y.d.size(); ++i) y.d[i] += b.d[i];
  return y;
}

Img reference_encode(const MobileNetV5Config& c, const Weights& w,
                     const Tensor& pixels) {
  const auto W = [&](const std::string& n) -> const Tensor& {
    const auto it = w.find(n);
    LLM_CHECK_MSG(it != w.end(), "нет тензора " << n);
    return it->second;
  };
  Img x(c.in_channels, c.image_size, c.image_size);
  const Tensor px = pixels.contiguous();
  for (std::size_t i = 0; i < x.d.size(); ++i) x.d[i] = px.data()[i];
  x = conv_ref(x, W("conv_stem.conv.weight"), &W("conv_stem.conv.bias"), 2,
               false);
  x = rms_ref(x, W("conv_stem.bn.weight"), true);
  std::vector<Img> stage_end;
  for (std::size_t si = 0; si < c.stages.size(); ++si) {
    for (std::size_t bi = 0; bi < c.stages[si].size(); ++bi) {
      MobileNetV5Block b = c.stages[si][bi];
      if (bi > 0) b.stride = 1;
      const std::string p =
          "blocks." + std::to_string(si) + "." + std::to_string(bi) + ".";
      const Img in = x;
      Img y = x;
      const int64_t out = divisible(static_cast<double>(b.out_channels));
      if (b.kind == MobileNetV5Block::kEdgeResidual) {
        y = conv_ref(y, W(p + "conv_exp.weight"), nullptr, b.stride, false);
        y = rms_ref(y, W(p + "bn1.weight"), true);
        y = conv_ref(y, W(p + "conv_pwl.weight"), nullptr, 1, false);
        y = rms_ref(y, W(p + "bn2.weight"), false);
      } else if (b.kind == MobileNetV5Block::kInvertedResidual) {
        if (b.start_kernel > 0) {
          y = conv_ref(y, W(p + "dw_start.conv.weight"), nullptr,
                       b.mid_kernel > 0 ? 1 : b.stride, true);
          y = rms_ref(y, W(p + "dw_start.bn.weight"), false);
        }
        y = conv_ref(y, W(p + "pw_exp.conv.weight"), nullptr, 1, false);
        y = rms_ref(y, W(p + "pw_exp.bn.weight"), true);
        if (b.mid_kernel > 0) {
          y = conv_ref(y, W(p + "dw_mid.conv.weight"), nullptr, b.stride, true);
          y = rms_ref(y, W(p + "dw_mid.bn.weight"), true);
        }
        y = conv_ref(y, W(p + "pw_proj.conv.weight"), nullptr, 1, false);
        y = rms_ref(y, W(p + "pw_proj.bn.weight"), false);
        if (b.end_kernel > 0) {
          y = conv_ref(
              y, W(p + "dw_end.conv.weight"), nullptr,
              (b.start_kernel == 0 && b.mid_kernel == 0) ? b.stride : 1, true);
          y = rms_ref(y, W(p + "dw_end.bn.weight"), false);
        }
        y = scale_ref(y, W(p + "layer_scale.gamma"));
      } else {
        const Img n = rms_ref(in, W(p + "norm.weight"), false);
        // q: (heads * kd, h, w) -> по голове и позиции.
        const Img q =
            conv_ref(n, W(p + "attn.query.proj.weight"), nullptr, 1, false);
        Img kin = n, vin = n;
        if (b.kv_stride > 1) {
          kin = rms_ref(conv_ref(n, W(p + "attn.key.down_conv.weight"), nullptr,
                                 b.kv_stride, true),
                        W(p + "attn.key.norm.weight"), false);
          vin = rms_ref(conv_ref(n, W(p + "attn.value.down_conv.weight"),
                                 nullptr, b.kv_stride, true),
                        W(p + "attn.value.norm.weight"), false);
        }
        const Img k =
            conv_ref(kin, W(p + "attn.key.proj.weight"), nullptr, 1, false);
        const Img v =
            conv_ref(vin, W(p + "attn.value.proj.weight"), nullptr, 1, false);
        const int64_t N = in.h * in.w, M = k.h * k.w, kd = b.key_dim;
        Img o(b.heads * kd, in.h, in.w);
        for (int64_t hh = 0; hh < b.heads; ++hh)
          for (int64_t i = 0; i < N; ++i) {
            std::vector<double> logit(static_cast<std::size_t>(M));
            for (int64_t m = 0; m < M; ++m) {
              double sdot = 0.0;
              for (int64_t d = 0; d < kd; ++d)
                sdot += q.d[static_cast<std::size_t>((hh * kd + d) * N + i)] *
                        k.d[static_cast<std::size_t>(d * M + m)];
              logit[static_cast<std::size_t>(m)] =
                  sdot * std::pow(static_cast<double>(kd), -0.5);
            }
            double top = logit[0];
            for (double l : logit) top = std::max(top, l);
            double sum = 0.0;
            for (double& l : logit) {
              l = std::exp(l - top);
              sum += l;
            }
            for (int64_t d = 0; d < kd; ++d) {
              double a = 0.0;
              for (int64_t m = 0; m < M; ++m)
                a += logit[static_cast<std::size_t>(m)] / sum *
                     v.d[static_cast<std::size_t>(d * M + m)];
              o.d[static_cast<std::size_t>((hh * kd + d) * N + i)] = a;
            }
          }
        y = conv_ref(o, W(p + "attn.output.proj.weight"), nullptr, 1, false);
        y = scale_ref(y, W(p + "layer_scale.gamma"));
      }
      if (in.c == out && b.stride == 1) y = add_ref(y, in);
      x = y;
    }
    for (int index : c.msfa_stages)
      if (static_cast<std::size_t>(index) == si) stage_end.push_back(x);
  }
  // MSFA.
  const Img& high = stage_end[0];
  Img cat(stage_end[0].c + stage_end[1].c, high.h, high.w);
  for (int64_t ch = 0; ch < high.c; ++ch)
    for (int64_t yy = 0; yy < high.h; ++yy)
      for (int64_t xx = 0; xx < high.w; ++xx)
        cat.at(ch, yy, xx) = high.at(ch, yy, xx);
  const Img& low = stage_end[1];
  for (int64_t ch = 0; ch < low.c; ++ch)
    for (int64_t yy = 0; yy < high.h; ++yy)
      for (int64_t xx = 0; xx < high.w; ++xx)
        cat.at(high.c + ch, yy, xx) =
            low.at(ch, yy * low.h / high.h, xx * low.w / high.w);
  Img f = conv_ref(cat, W("msfa.ffn.pw_exp.conv.weight"), nullptr, 1, false);
  f = rms_ref(f, W("msfa.ffn.pw_exp.bn.weight"), true);
  f = conv_ref(f, W("msfa.ffn.pw_proj.conv.weight"), nullptr, 1, false);
  f = rms_ref(f, W("msfa.ffn.pw_proj.bn.weight"), false);
  if (f.h != c.msfa_resolution) {
    const int64_t s = f.h / c.msfa_resolution;
    Img pooled(f.c, c.msfa_resolution, c.msfa_resolution);
    for (int64_t ch = 0; ch < f.c; ++ch)
      for (int64_t yy = 0; yy < pooled.h; ++yy)
        for (int64_t xx = 0; xx < pooled.w; ++xx) {
          double a = 0.0;
          for (int64_t ky = 0; ky < s; ++ky)
            for (int64_t kx = 0; kx < s; ++kx)
              a += f.at(ch, yy * s + ky, xx * s + kx);
          pooled.at(ch, yy, xx) = a / static_cast<double>(s * s);
        }
    f = pooled;
  }
  return rms_ref(f, W("msfa.norm.weight"), false);
}

double compare(const Tensor& got, const Img& want, double* scale_out) {
  const Tensor g = got.contiguous();
  LLM_CHECK_EQ(g.dim(0), want.h * want.w);
  LLM_CHECK_EQ(g.dim(1), want.c);
  double worst = 0.0, scale = 0.0;
  for (int64_t p = 0; p < want.h * want.w; ++p)
    for (int64_t ch = 0; ch < want.c; ++ch) {
      const double w =
          want.d[static_cast<std::size_t>(ch * want.h * want.w + p)];
      worst = std::max(worst, std::fabs(g.data()[p * want.c + ch] - w));
      scale = std::max(scale, std::fabs(w));
    }
  *scale_out = scale;
  return worst;
}

}  // namespace

LLM_TEST(MobileNetV5, ChannelRoundingAndBlockStringsFollowTimm) {
  // make_divisible: ближайшее кратное 8, не ниже 8, и не ниже 90% исходного.
  LLM_CHECK_EQ(llm::nn::mobilenet_round_channels(64.0),
               static_cast<int64_t>(64));
  LLM_CHECK_EQ(llm::nn::mobilenet_round_channels(100.0),
               static_cast<int64_t>(104));
  LLM_CHECK_EQ(llm::nn::mobilenet_round_channels(12.0),
               static_cast<int64_t>(16));
  LLM_CHECK_EQ(llm::nn::mobilenet_round_channels(9.0),
               static_cast<int64_t>(16));
  LLM_CHECK_EQ(llm::nn::mobilenet_round_channels(3.0), static_cast<int64_t>(8));
  LLM_CHECK_EQ(llm::nn::mobilenet_round_channels(3840.0),
               static_cast<int64_t>(3840));
  // Взято по одному примеру каждого вида из списка arch_def.
  const MobileNetV5Block er =
      MobileNetV5Config::parse_block("er_r1_k3_s2_e4_c128")[0];
  LLM_CHECK(er.kind == MobileNetV5Block::kEdgeResidual);
  LLM_CHECK_EQ(er.exp_kernel, static_cast<int64_t>(3));
  LLM_CHECK_EQ(er.stride, static_cast<int64_t>(2));
  LLM_CHECK_EQ(er.exp_ratio, 4.0f);
  LLM_CHECK_EQ(er.out_channels, static_cast<int64_t>(128));
  const MobileNetV5Block uir =
      MobileNetV5Config::parse_block("uir_r1_a5_k5_s2_e6_c640")[0];
  LLM_CHECK(uir.kind == MobileNetV5Block::kInvertedResidual);
  LLM_CHECK_EQ(uir.start_kernel, static_cast<int64_t>(5));
  LLM_CHECK_EQ(uir.mid_kernel, static_cast<int64_t>(5));
  LLM_CHECK_EQ(uir.end_kernel, static_cast<int64_t>(0));
  LLM_CHECK_EQ(uir.stride, static_cast<int64_t>(2));
  const MobileNetV5Block none =
      MobileNetV5Config::parse_block("uir_r1_a0_k0_s1_e1_c640")[0];
  // Без «a» и «p» начального и конечного depthwise нет.
  const MobileNetV5Block bare =
      MobileNetV5Config::parse_block("uir_r1_k3_s1_e2_c8")[0];
  LLM_CHECK_EQ(bare.start_kernel, static_cast<int64_t>(0));
  LLM_CHECK_EQ(bare.end_kernel, static_cast<int64_t>(0));
  // Блок копируется: ссылка на элемент временного вектора к проверке умерла бы.
  const MobileNetV5Block ended =
      MobileNetV5Config::parse_block("uir_r1_a0_k3_p5_s1_e2_c8")[0];
  LLM_CHECK_EQ(ended.end_kernel, static_cast<int64_t>(5));
  const MobileNetV5Block mixed =
      MobileNetV5Config::parse_block("uir_r1_a5_k3_s1_e2_c8")[0];
  LLM_CHECK_EQ(mixed.start_kernel, static_cast<int64_t>(5));
  LLM_CHECK_EQ(mixed.mid_kernel, static_cast<int64_t>(3));
  LLM_CHECK_EQ(none.start_kernel, static_cast<int64_t>(0));
  LLM_CHECK_EQ(none.mid_kernel, static_cast<int64_t>(0));
  const MobileNetV5Block mqa =
      MobileNetV5Config::parse_block("mqa_r1_k3_h12_v2_s1_d64_c640")[0];
  LLM_CHECK(mqa.kind == MobileNetV5Block::kAttention);
  LLM_CHECK_EQ(mqa.heads, static_cast<int64_t>(12));
  LLM_CHECK_EQ(mqa.key_dim, static_cast<int64_t>(64));
  LLM_CHECK_EQ(mqa.kv_stride, static_cast<int64_t>(2));
  const MobileNetV5Block wide =
      MobileNetV5Config::parse_block("mqa_r1_k3_h16_s1_d96_c1280")[0];
  LLM_CHECK_EQ(wide.kv_stride, static_cast<int64_t>(1));
  LLM_CHECK_EQ(MobileNetV5Config::parse_block("er_r3_k3_s1_e4_c128").size(),
               static_cast<std::size_t>(3));
  LLM_EXPECT_THROWS(MobileNetV5Config::parse_block("xyz_r1_k3_s1_c8"));
  LLM_EXPECT_THROWS(MobileNetV5Config::parse_block("er_r1_k3_s3_e4_c128"));
  LLM_EXPECT_THROWS(MobileNetV5Config::parse_block("er_r1_k3_s1_e4"));
  LLM_EXPECT_THROWS(MobileNetV5Config::parse_block("er_r1_k3_s1_e4_c128_z9"));

  // mobilenetv5_300m_enc: числа блоков по стекам из списка (3, 5, 37, 39),
  // разрешение 768, выход 16 x 16 x 2048.
  const MobileNetV5Config c = MobileNetV5Config::gemma3n_300m();
  LLM_CHECK_EQ(c.stages.size(), static_cast<std::size_t>(4));
  LLM_CHECK_EQ(c.stages[0].size(), static_cast<std::size_t>(3));
  LLM_CHECK_EQ(c.stages[1].size(), static_cast<std::size_t>(5));
  LLM_CHECK_EQ(c.stages[2].size(), static_cast<std::size_t>(37));
  LLM_CHECK_EQ(c.stages[3].size(), static_cast<std::size_t>(39));
  LLM_CHECK_EQ(c.image_size, static_cast<int64_t>(768));
  LLM_CHECK_EQ(c.msfa_channels, static_cast<int64_t>(2048));
  LLM_CHECK_EQ(c.msfa_resolution, static_cast<int64_t>(16));
  int64_t attention = 0;
  for (const auto& stage : c.stages)
    for (const MobileNetV5Block& b : stage)
      if (b.kind == MobileNetV5Block::kAttention) ++attention;
  LLM_CHECK_EQ(attention, static_cast<int64_t>(14 + 19));
  c.validate();
}

LLM_TEST(MobileNetV5, EncoderMatchesNchwReferenceForOddAndEvenSizes) {
  // Размер 40: 20, 10, 5, 3, 2 — нечётные размеры (5, 3) дают несимметричное
  // «same»-дополнение; в MSFA ближайший сосед 2 -> 3 с неровным шагом.
  // Размер 64: 32, 16, 8, 4, 2; MSFA сжимает 4 -> 2 усреднением 2 x 2.
  const int64_t sizes[2] = {40, 64};
  const int64_t resolutions[2] = {3, 2};
  for (int t = 0; t < 2; ++t) {
    const MobileNetV5Config config = tiny(sizes[t], resolutions[t]);
    const Weights weights =
        make_weights(config, 100 + static_cast<uint32_t>(t));
    const Weights embedder = make_embedder(config, 200);
    const std::string path = "/tmp/llm_mnv5_ref.safetensors";
    write_file(path, weights, embedder);
    MobileNetV5Encoder encoder(config, 1);
    LLM_CHECK_EQ(llm::serialize::import_gemma3n_vision_weights(
                     SafeTensors::load(path), &encoder),
                 static_cast<int64_t>(weights.size() + embedder.size()));
    std::remove(path.c_str());
    const Tensor pixels =
        llm::testing::random_tensor(llm::Shape({3, sizes[t], sizes[t]}),
                                    5 + static_cast<uint64_t>(t), 0.0f, 1.0f);
    const llm::autograd::NoGradGuard no_grad;
    const Tensor got = encoder.encode(pixels).value().contiguous();
    const Img want = reference_encode(config, weights, pixels);
    double scale = 0.0;
    const double worst = compare(got, want, &scale);
    std::fprintf(stderr,
                 "  MobileNetV5 (%lld): башня против эталона %.3e (из %.3f)\n",
                 static_cast<long long>(sizes[t]), worst, scale);
    LLM_CHECK_GT(scale, 0.3);
    LLM_CHECK_MSG(worst < 4e-6, "расходится на " << worst);
  }
}

LLM_TEST(MobileNetV5, ProjectorMatchesFormulaAndGradientReachesEveryParameter) {
  const MobileNetV5Config config = tiny(40, 3);
  MobileNetV5Encoder encoder(config, 3);
  scatter(&encoder, 41);
  const int64_t c = config.msfa_channels;
  {
    const llm::autograd::NoGradGuard no_grad;
    const Tensor in =
        llm::testing::random_tensor(llm::Shape({4, c}), 31, -1.0f, 1.0f);
    const Tensor soft =
        encoder.embed_soft(Var::constant(in)).value().contiguous();
    const Tensor hard = encoder.embed_hard({4, 0}).value().contiguous();
    std::map<std::string, Tensor> p;
    for (const llm::nn::VisionParameter& q : encoder.embedder_parameters())
      p[q.name] = q.value->value().contiguous();
    const auto norm = [](std::vector<double> x, const Tensor* w) {
      double m = 0.0;
      for (double v : x) m += v * v;
      const double inv =
          std::pow(m / static_cast<double>(x.size()) + 1e-6, -0.5);
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = x[i] * inv *
               (w != nullptr ? static_cast<double>(w->data()[i]) : 1.0);
      return x;
    };
    const auto project = [&](const std::vector<double>& x) {
      std::vector<double> y(static_cast<std::size_t>(config.text_hidden), 0.0);
      for (int64_t i = 0; i < c; ++i)
        for (int64_t o = 0; o < config.text_hidden; ++o)
          y[static_cast<std::size_t>(o)] +=
              x[static_cast<std::size_t>(i)] *
              p["embedding_projection.weight"]
                  .data()[i * config.text_hidden + o];
      return y;
    };
    double worst = 0.0;
    for (int64_t r = 0; r < 4; ++r) {
      std::vector<double> x(static_cast<std::size_t>(c));
      for (int64_t i = 0; i < c; ++i)
        x[static_cast<std::size_t>(i)] = in.contiguous().data()[r * c + i] *
                                         std::sqrt(static_cast<double>(c));
      const std::vector<double> want =
          norm(project(norm(x, &p["soft_embedding_norm.weight"])), nullptr);
      for (int64_t i = 0; i < config.text_hidden; ++i)
        worst =
            std::max(worst, std::fabs(soft.data()[r * config.text_hidden + i] -
                                      want[static_cast<std::size_t>(i)]));
    }
    const int64_t ids[2] = {4, 0};
    for (int64_t r = 0; r < 2; ++r) {
      std::vector<double> x(static_cast<std::size_t>(c));
      for (int64_t i = 0; i < c; ++i)
        x[static_cast<std::size_t>(i)] =
            p["embedding.weight"].data()[ids[r] * c + i];
      const std::vector<double> want =
          norm(project(norm(x, &p["hard_embedding_norm.weight"])), nullptr);
      for (int64_t i = 0; i < config.text_hidden; ++i)
        worst =
            std::max(worst, std::fabs(hard.data()[r * config.text_hidden + i] -
                                      want[static_cast<std::size_t>(i)]));
    }
    LLM_CHECK_MSG(worst < 2e-6, "расходится на " << worst);
  }

  const Tensor pixels =
      llm::testing::random_tensor(llm::Shape({3, 40, 40}), 7, 0.0f, 1.0f);
  llm::testing::weighted_sum(encoder.embed_soft(encoder.encode(pixels)), 3)
      .backward();
  for (const llm::nn::VisionParameter& q : encoder.tower_parameters()) {
    const Tensor grad = q.value->grad();
    LLM_CHECK_MSG(grad.defined(), q.name);
    double sum = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i) sum += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(sum > 0.0, "градиент " << q.name << " нулевой");
  }
  LLM_EXPECT_THROWS(encoder.encode(
      llm::testing::random_tensor(llm::Shape({3, 41, 41}), 7, 0.0f, 1.0f)));
}

LLM_TEST(MobileNetV5, ConfigRefusesNonsenseAndFileNeedsEveryTensor) {
  MobileNetV5Config c = tiny(40, 3);
  c.msfa_stages = {3, 2};
  LLM_EXPECT_THROWS(c.validate());
  c = tiny(40, 3);
  c.stages[2][1].stride = 2;  // у внимания шаг запросов не читаем
  LLM_EXPECT_THROWS(c.validate());
  c = tiny(40, 3);
  c.stages[2][1].kv_stride = 3;
  LLM_EXPECT_THROWS(c.validate());
  // 4 / 3 не целое: билинейное сжатие не читаем.
  MobileNetV5Encoder odd(tiny(40, 2), 4);
  LLM_EXPECT_THROWS(odd.encode(
      llm::testing::random_tensor(llm::Shape({3, 40, 40}), 7, 0.0f, 1.0f)));

  const MobileNetV5Config config = tiny(40, 3);
  Weights weights = make_weights(config, 77);
  const Weights embedder = make_embedder(config, 78);
  const std::string path = "/tmp/llm_mnv5_missing.safetensors";
  weights.erase("blocks.2.3.layer_scale.gamma");
  write_file(path, weights, embedder);
  MobileNetV5Encoder encoder(config, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_gemma3n_vision_weights(
      SafeTensors::load(path), &encoder));
  // Тензор не той формы.
  weights = make_weights(config, 77);
  weights["msfa.norm.weight"] = Tensor::zeros(llm::Shape({7}));
  write_file(path, weights, embedder);
  LLM_EXPECT_THROWS(llm::serialize::import_gemma3n_vision_weights(
      SafeTensors::load(path), &encoder));
  // Прежняя выкладка — без приставки model.
  std::vector<NamedTensor> old;
  for (const auto& kv : make_weights(config, 77)) {
    NamedTensor t;
    t.name = "vision_tower.timm_model." + kv.first;
    t.value = kv.second;
    old.push_back(t);
  }
  for (const auto& kv : embedder) {
    NamedTensor t;
    t.name = "embed_vision." + kv.first;
    t.value = kv.second;
    old.push_back(t);
  }
  llm::serialize::write_safetensors(path, old);
  MobileNetV5Encoder second(config, 2);
  LLM_CHECK_EQ(llm::serialize::import_gemma3n_vision_weights(
                   SafeTensors::load(path), &second),
               static_cast<int64_t>(old.size()));
  std::remove(path.c_str());
}
