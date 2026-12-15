// Зрительный вход DeepSeek-VL: выравниватель над SigLIP, гибридная версия с
// SAM ViT-B (окна, разложенные относительные позиции, шейка, проектор в
// 24x24), подготовка изображения, разбор config.json и чтение весов. Башня
// сверяется с независимо написанным эталоном на циклах и double.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/nn.h"
#include "autograd/node.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/deepseek_vl.h"
#include "nn/model.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::DeepseekVlConfig;
using llm::nn::DeepseekVlEncoder;
using llm::nn::VisionParameter;
using llm::testing::random_tensor;

typedef std::vector<double> Vec;

DeepseekVlConfig tiny_config(bool hybrid) {
  DeepseekVlConfig c;
  c.hybrid = hybrid;
  c.siglip.hidden_size = 16;
  c.siglip.intermediate_size = 24;
  c.siglip.num_layers = 2;
  c.siglip.num_heads = 2;
  c.siglip.channels = 3;
  c.siglip.image_size = 8;
  c.siglip.patch_size = 2;  // сетка 4 x 4 = 16 токенов
  c.siglip.text_hidden = 12;
  c.siglip.mm_tokens_per_image = 16;
  c.sam.hidden_size = 16;
  c.sam.output_channels = 4;
  c.sam.num_layers = 3;
  c.sam.num_heads = 2;
  c.sam.channels = 3;
  c.sam.image_size = 12;
  c.sam.patch_size = 2;  // сетка 6 x 6
  c.sam.mlp_dim = 20;
  c.sam.window_size = 4;  // 6 не делится на 4: окна с дополнением нулями
  c.sam.global_blocks = {1};
  return c;
}

std::vector<VisionParameter> all_parameters(DeepseekVlEncoder* encoder) {
  std::vector<VisionParameter> all = encoder->siglip().tower_parameters();
  const std::vector<VisionParameter> aligner = encoder->aligner_parameters();
  all.insert(all.end(), aligner.begin(), aligner.end());
  const std::vector<VisionParameter> high = encoder->high_res_parameters();
  all.insert(all.end(), high.begin(), high.end());
  return all;
}

// Значения с заметным разбросом: нормировки и смещения тоже обязаны влиять.
void scatter(DeepseekVlEncoder* encoder, uint64_t seed) {
  llm::Rng rng(seed);
  for (const VisionParameter& p : all_parameters(encoder)) {
    Tensor& value = p.value->value();
    const bool is_norm = p.name.find("layer_norm") != std::string::npos ||
                         p.name.find("post_layernorm") != std::string::npos;
    const bool is_bias = p.name.find("bias") != std::string::npos;
    for (int64_t i = 0; i < value.numel(); ++i) {
      if (p.name == "high_res_vision_alpha") {
        value.data()[i] = 0.7f;
      } else if (is_norm && !is_bias) {
        value.data()[i] = 1.0f + rng.normal(0.0f, 0.2f);
      } else if (is_bias) {
        value.data()[i] = rng.normal(0.0f, 0.1f);
      } else {
        value.data()[i] = rng.normal(0.0f, 0.35f);
      }
    }
  }
}

Tensor& named(DeepseekVlEncoder* encoder, const std::string& name) {
  for (const VisionParameter& p : all_parameters(encoder)) {
    if (p.name == name) return p.value->value();
  }
  LLM_CHECK_MSG(false, "нет параметра " << name);
  static Tensor none;
  return none;
}

std::vector<Vec> matmul(const std::vector<Vec>& a, const Tensor& w,
                        const Tensor* bias) {
  const int64_t in = w.dim(0);
  const int64_t out = w.dim(1);
  std::vector<Vec> r(a.size(), Vec(static_cast<std::size_t>(out), 0.0));
  for (std::size_t i = 0; i < a.size(); ++i)
    for (int64_t o = 0; o < out; ++o) {
      double s = bias != nullptr ? bias->data()[o] : 0.0;
      for (int64_t k = 0; k < in; ++k)
        s += a[i][static_cast<std::size_t>(k)] * w.data()[k * out + o];
      r[i][static_cast<std::size_t>(o)] = s;
    }
  return r;
}

std::vector<Vec> layer_norm(const std::vector<Vec>& a, const Tensor& w,
                            const Tensor& b, double eps) {
  std::vector<Vec> r = a;
  for (std::size_t i = 0; i < a.size(); ++i) {
    double mean = 0.0;
    for (double v : a[i]) mean += v;
    mean /= static_cast<double>(a[i].size());
    double var = 0.0;
    for (double v : a[i]) var += (v - mean) * (v - mean);
    var /= static_cast<double>(a[i].size());
    for (std::size_t k = 0; k < a[i].size(); ++k)
      r[i][k] =
          (a[i][k] - mean) / std::sqrt(var + eps) * w.data()[k] + b.data()[k];
  }
  return r;
}

double gelu(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }

void apply_gelu(std::vector<Vec>* rows) {
  for (Vec& row : *rows)
    for (double& v : row) v = gelu(v);
}

std::vector<Vec> from_tensor(const Tensor& t) {
  const Tensor dense = t.contiguous();
  std::vector<Vec> r(static_cast<std::size_t>(dense.dim(0)),
                     Vec(static_cast<std::size_t>(dense.dim(1)), 0.0));
  for (int64_t i = 0; i < dense.dim(0); ++i)
    for (int64_t k = 0; k < dense.dim(1); ++k)
      r[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] =
          dense.data()[i * dense.dim(1) + k];
  return r;
}

// Свёртка явными циклами: ядро (k * k * cin, cout), порядок (ky, kx, канал).
std::vector<Vec> conv(const std::vector<Vec>& x, int64_t h, int64_t w,
                      const Tensor& weight, int64_t k, int64_t stride,
                      int64_t pad, int64_t* out_h, int64_t* out_w) {
  const int64_t cin = static_cast<int64_t>(x[0].size());
  const int64_t cout = weight.dim(1);
  *out_h = (h + 2 * pad - k) / stride + 1;
  *out_w = (w + 2 * pad - k) / stride + 1;
  std::vector<Vec> r;
  for (int64_t oy = 0; oy < *out_h; ++oy)
    for (int64_t ox = 0; ox < *out_w; ++ox) {
      Vec cell(static_cast<std::size_t>(cout), 0.0);
      for (int64_t ky = 0; ky < k; ++ky)
        for (int64_t kx = 0; kx < k; ++kx) {
          const int64_t iy = oy * stride - pad + ky;
          const int64_t ix = ox * stride - pad + kx;
          if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
          for (int64_t c = 0; c < cin; ++c)
            for (int64_t o = 0; o < cout; ++o)
              cell[static_cast<std::size_t>(o)] +=
                  x[static_cast<std::size_t>(iy * w + ix)]
                   [static_cast<std::size_t>(c)] *
                  weight.data()[((ky * k + kx) * cin + c) * cout + o];
        }
      r.push_back(cell);
    }
  return r;
}

// Билинейно, как F.interpolate(align_corners=False), из (g, g) в (out, out).
std::vector<Vec> bilinear(const std::vector<Vec>& x, int64_t g, int64_t out) {
  const auto axis = [&](int64_t o, int64_t* i0, int64_t* i1, double* l1) {
    double src = (static_cast<double>(o) + 0.5) * static_cast<double>(g) /
                     static_cast<double>(out) -
                 0.5;
    if (src < 0.0) src = 0.0;
    *i0 = static_cast<int64_t>(std::floor(src));
    *i1 = std::min(*i0 + 1, g - 1);
    *l1 = src - static_cast<double>(*i0);
  };
  std::vector<Vec> r;
  for (int64_t oy = 0; oy < out; ++oy)
    for (int64_t ox = 0; ox < out; ++ox) {
      int64_t y0, y1, x0, x1;
      double ly, lx;
      axis(oy, &y0, &y1, &ly);
      axis(ox, &x0, &x1, &lx);
      Vec cell(x[0].size(), 0.0);
      for (std::size_t c = 0; c < cell.size(); ++c)
        cell[c] =
            (1 - ly) * (1 - lx) * x[static_cast<std::size_t>(y0 * g + x0)][c] +
            (1 - ly) * lx * x[static_cast<std::size_t>(y0 * g + x1)][c] +
            ly * (1 - lx) * x[static_cast<std::size_t>(y1 * g + x0)][c] +
            ly * lx * x[static_cast<std::size_t>(y1 * g + x1)][c];
      r.push_back(cell);
    }
  return r;
}

// Шейка SAM: 1x1, LayerNorm по каналам, 3x3, LayerNorm.
std::vector<Vec> neck(DeepseekVlEncoder* encoder, const std::string& prefix,
                      const std::vector<Vec>& x, int64_t g) {
  const double eps = encoder->config().sam.layer_norm_eps;
  int64_t oh = 0;
  int64_t ow = 0;
  std::vector<Vec> y =
      conv(x, g, g, named(encoder, prefix + "conv1.weight"), 1, 1, 0, &oh, &ow);
  y = layer_norm(y, named(encoder, prefix + "layer_norm1.weight"),
                 named(encoder, prefix + "layer_norm1.bias"), eps);
  y = conv(y, g, g, named(encoder, prefix + "conv2.weight"), 3, 1, 1, &oh, &ow);
  return layer_norm(y, named(encoder, prefix + "layer_norm2.weight"),
                    named(encoder, prefix + "layer_norm2.bias"), eps);
}

std::vector<Vec> sam_projection(DeepseekVlEncoder* encoder,
                                const std::vector<Vec>& x, int64_t g) {
  const int64_t out = encoder->config().siglip.grid();
  const std::vector<Vec> big = bilinear(x, g, 4 * out);
  int64_t oh = 0;
  int64_t ow = 0;
  const std::vector<Vec> a = conv(
      big, 4 * out, 4 * out,
      named(encoder, "high_res_vision_proj.conv1.weight"), 3, 2, 1, &oh, &ow);
  int64_t oh2 = 0;
  int64_t ow2 = 0;
  return conv(a, oh, ow, named(encoder, "high_res_vision_proj.conv2.weight"), 3,
              2, 1, &oh2, &ow2);
}

// Эталон SAM для одной картинки: возвращает (выход шейки, состояние после
// блока global_blocks[0]) в виде строк (g * g, канал). Окна — явными индексами,
// относительные позиции — по определению через пары (запрос, ключ).
void reference_sam(DeepseekVlEncoder* encoder, const Tensor& patches,
                   std::vector<Vec>* neck_out, std::vector<Vec>* global_out) {
  const llm::nn::SamConfig& s = encoder->config().sam;
  const int64_t g = s.grid();
  const int64_t e = s.hidden_size;
  const int64_t d = e / s.num_heads;
  const double eps = s.layer_norm_eps;
  const std::string m = "high_res_vision_model.";
  std::vector<Vec> x = matmul(
      from_tensor(patches), named(encoder, m + "patch_embed.projection.weight"),
      &named(encoder, m + "patch_embed.projection.bias"));
  const Tensor& pos = named(encoder, m + "pos_embed");
  for (int64_t i = 0; i < g * g; ++i)
    for (int64_t k = 0; k < e; ++k)
      x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] +=
          pos.data()[i * e + k];
  for (int64_t li = 0; li < s.num_layers; ++li) {
    const std::string p = m + "layers." + std::to_string(li) + ".";
    const bool global =
        std::find(s.global_blocks.begin(), s.global_blocks.end(), li) !=
        s.global_blocks.end();
    const int64_t side = global ? g : s.window_size;
    const std::vector<Vec> h =
        layer_norm(x, named(encoder, p + "layer_norm1.weight"),
                   named(encoder, p + "layer_norm1.bias"), eps);
    const Tensor& rel_h = named(encoder, p + "attn.rel_pos_h");
    const Tensor& rel_w = named(encoder, p + "attn.rel_pos_w");
    std::vector<Vec> attended(static_cast<std::size_t>(g * g),
                              Vec(static_cast<std::size_t>(e), 0.0));
    const int64_t windows_per_row = (g + side - 1) / side;
    for (int64_t wy = 0; wy < windows_per_row; ++wy)
      for (int64_t wx = 0; wx < windows_per_row; ++wx) {
        // Токены окна; за краем — нули (после нормировки).
        std::vector<Vec> tokens;
        for (int64_t y = 0; y < side; ++y)
          for (int64_t xx = 0; xx < side; ++xx) {
            const int64_t gy = wy * side + y;
            const int64_t gx = wx * side + xx;
            tokens.push_back((gy < g && gx < g)
                                 ? h[static_cast<std::size_t>(gy * g + gx)]
                                 : Vec(static_cast<std::size_t>(e), 0.0));
          }
        const std::vector<Vec> q =
            matmul(tokens, named(encoder, p + "attn.qkv.weight"),
                   &named(encoder, p + "attn.qkv.bias"));
        std::vector<Vec> mixed(tokens.size(),
                               Vec(static_cast<std::size_t>(e), 0.0));
        for (int64_t head = 0; head < s.num_heads; ++head)
          for (int64_t i = 0; i < side * side; ++i) {
            const int64_t qy = i / side;
            const int64_t qx = i % side;
            const auto part = [&](int64_t row, int64_t which, int64_t t) {
              return q[static_cast<std::size_t>(row)]
                      [static_cast<std::size_t>(which * e + head * d + t)];
            };
            std::vector<double> scores;
            double top = -1e300;
            for (int64_t j = 0; j < side * side; ++j) {
              const int64_t ky = j / side;
              const int64_t kx = j % side;
              double dot = 0.0;
              double rel = 0.0;
              for (int64_t t = 0; t < d; ++t) {
                dot += part(i, 0, t) * part(j, 1, t);
                // q здесь без масштаба.
                rel += part(i, 0, t) *
                       (rel_h.data()[(qy - ky + side - 1) * d + t] +
                        rel_w.data()[(qx - kx + side - 1) * d + t]);
              }
              scores.push_back(dot / std::sqrt(static_cast<double>(d)) + rel);
              top = std::max(top, scores.back());
            }
            double total = 0.0;
            for (double& v : scores) {
              v = std::exp(v - top);
              total += v;
            }
            for (int64_t j = 0; j < side * side; ++j)
              for (int64_t t = 0; t < d; ++t)
                mixed[static_cast<std::size_t>(i)]
                     [static_cast<std::size_t>(head * d + t)] +=
                    scores[static_cast<std::size_t>(j)] / total * part(j, 2, t);
          }
        const std::vector<Vec> projected =
            matmul(mixed, named(encoder, p + "attn.proj.weight"),
                   &named(encoder, p + "attn.proj.bias"));
        for (int64_t y = 0; y < side; ++y)
          for (int64_t xx = 0; xx < side; ++xx) {
            const int64_t gy = wy * side + y;
            const int64_t gx = wx * side + xx;
            if (gy < g && gx < g)
              attended[static_cast<std::size_t>(gy * g + gx)] =
                  projected[static_cast<std::size_t>(y * side + xx)];
          }
      }
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t k = 0; k < x[i].size(); ++k) x[i][k] += attended[i][k];
    std::vector<Vec> hidden =
        matmul(layer_norm(x, named(encoder, p + "layer_norm2.weight"),
                          named(encoder, p + "layer_norm2.bias"), eps),
               named(encoder, p + "mlp.lin1.weight"),
               &named(encoder, p + "mlp.lin1.bias"));
    apply_gelu(&hidden);
    const std::vector<Vec> back =
        matmul(hidden, named(encoder, p + "mlp.lin2.weight"),
               &named(encoder, p + "mlp.lin2.bias"));
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t k = 0; k < x[i].size(); ++k) x[i][k] += back[i][k];
    if (li == s.global_blocks[0]) *global_out = x;
  }
  *neck_out = neck(encoder, m + "neck.", x, g);
}

// Эталон гибридного входа целиком: SigLIP берётся у самой башни (его проверяет
// test_siglip.cpp), остальное — заново.
std::vector<Vec> reference_hybrid(DeepseekVlEncoder* encoder, const Tensor& low,
                                  const Tensor& high, int64_t images) {
  const llm::nn::DeepseekVlConfig& c = encoder->config();
  const int64_t g = c.sam.grid();
  const int64_t tokens = c.tokens();
  const std::vector<Vec> low_hidden =
      from_tensor(encoder->siglip().encode(low, images).value());
  const double alpha = named(encoder, "high_res_vision_alpha").data()[0];
  std::vector<Vec> joined;
  for (int64_t image = 0; image < images; ++image) {
    Tensor mine = Tensor::zeros(llm::Shape({g * g, c.sam.patch_dim()}));
    std::copy(high.data() + image * g * g * c.sam.patch_dim(),
              high.data() + (image + 1) * g * g * c.sam.patch_dim(),
              mine.data());
    std::vector<Vec> last;
    std::vector<Vec> captured;
    reference_sam(encoder, mine, &last, &captured);
    const std::vector<Vec> main = sam_projection(encoder, last, g);
    const std::vector<Vec> side = sam_projection(
        encoder, neck(encoder, "high_res_vision_neck.", captured, g), g);
    std::vector<Vec> features = main;
    for (std::size_t i = 0; i < features.size(); ++i)
      for (std::size_t k = 0; k < features[i].size(); ++k)
        features[i][k] += side[i][k] * alpha;
    const std::vector<Vec> high_part =
        matmul(features, named(encoder, "aligner.high_res_vision_proj.weight"),
               &named(encoder, "aligner.high_res_vision_proj.bias"));
    std::vector<Vec> low_rows(low_hidden.begin() + image * tokens,
                              low_hidden.begin() + (image + 1) * tokens);
    const std::vector<Vec> low_part =
        matmul(low_rows, named(encoder, "aligner.vision_proj.weight"),
               &named(encoder, "aligner.vision_proj.bias"));
    for (int64_t i = 0; i < tokens; ++i) {
      Vec row = high_part[static_cast<std::size_t>(i)];
      row.insert(row.end(), low_part[static_cast<std::size_t>(i)].begin(),
                 low_part[static_cast<std::size_t>(i)].end());
      joined.push_back(row);
    }
  }
  apply_gelu(&joined);
  return matmul(joined, named(encoder, "aligner.proj.weight"),
                &named(encoder, "aligner.proj.bias"));
}

double compare(const Tensor& got, const std::vector<Vec>& want,
               double* spread) {
  const Tensor dense = got.contiguous();
  LLM_CHECK_EQ(dense.dim(0), static_cast<int64_t>(want.size()));
  double worst = 0.0;
  *spread = 0.0;
  for (int64_t i = 0; i < dense.dim(0); ++i)
    for (int64_t k = 0; k < dense.dim(1); ++k) {
      const double w =
          want[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
      worst =
          std::max(worst, std::fabs(dense.data()[i * dense.dim(1) + k] - w));
      *spread = std::max(*spread, std::fabs(w));
    }
  return worst;
}

Tensor images_of(const DeepseekVlConfig& c, int64_t images, uint64_t seed,
                 bool high) {
  const int64_t rows = high ? c.sam.grid() * c.sam.grid() : c.tokens();
  const int64_t width = high ? c.sam.patch_dim() : c.siglip.patch_dim();
  return random_tensor(llm::Shape({images * rows, width}), seed, -1.5f, 1.5f);
}

}  // namespace

LLM_TEST(DeepseekVl, PlainAlignerIsLinearGeluLinearOverSiglip) {
  DeepseekVlEncoder encoder(tiny_config(false), 11);
  scatter(&encoder, 300);
  const DeepseekVlConfig& c = encoder.config();
  const int64_t images = 2;
  const Tensor low = images_of(c, images, 301, false);
  const Tensor got = encoder.forward(low, nullptr, images).value().contiguous();
  LLM_CHECK_EQ(got.dim(0), static_cast<int64_t>(images * 16));
  LLM_CHECK_EQ(got.dim(1), static_cast<int64_t>(12));
  std::vector<Vec> hidden =
      matmul(from_tensor(encoder.siglip().encode(low, images).value()),
             named(&encoder, "aligner.linear1.weight"),
             &named(&encoder, "aligner.linear1.bias"));
  apply_gelu(&hidden);
  const std::vector<Vec> want =
      matmul(hidden, named(&encoder, "aligner.linear2.weight"),
             &named(&encoder, "aligner.linear2.bias"));
  double spread = 0.0;
  const double worst = compare(got, want, &spread);
  std::printf("  DeepSeek-VL простая: расхождение %.2e при размахе %.2f\n",
              worst, spread);
  LLM_CHECK_GT(spread, 0.5);
  LLM_CHECK_MSG(worst < 1e-6 * spread, "расхождение " << worst);
  // У простой версии нет высокого разрешения и башни SAM.
  LLM_CHECK(encoder.high_res_parameters().empty());
  LLM_EXPECT_THROWS(encoder.forward(low, &low, images));
  LLM_EXPECT_THROWS(encoder.high_res_features(low, images));
}

LLM_TEST(DeepseekVl, HybridMatchesIndependentReferenceWindowsRelPosAndNeck) {
  DeepseekVlEncoder encoder(tiny_config(true), 12);
  scatter(&encoder, 310);
  const DeepseekVlConfig& c = encoder.config();
  const int64_t images = 2;
  const Tensor low = images_of(c, images, 311, false);
  const Tensor high = images_of(c, images, 312, true);
  const Tensor got = encoder.forward(low, &high, images).value().contiguous();
  const std::vector<Vec> want = reference_hybrid(&encoder, low, high, images);
  double spread = 0.0;
  const double worst = compare(got, want, &spread);
  std::printf("  DeepSeek-VL гибридная: расхождение %.2e при размахе %.2f\n",
              worst, spread);
  LLM_CHECK_GT(spread, 0.5);
  LLM_CHECK_MSG(worst < 6e-6 * spread, "расхождение " << worst);
  LLM_CHECK_EQ(got.dim(0), static_cast<int64_t>(images * 16));
  LLM_CHECK_EQ(got.dim(1), static_cast<int64_t>(12));
  LLM_EXPECT_THROWS(encoder.forward(low, nullptr, images));

  // Высокое разрешение само: (токены, 4 * каналов шейки).
  const Tensor features =
      encoder.high_res_features(high, images).value().contiguous();
  LLM_CHECK_EQ(features.dim(0), static_cast<int64_t>(images * 16));
  LLM_CHECK_EQ(features.dim(1), static_cast<int64_t>(16));
}

LLM_TEST(DeepseekVl, AlphaScalesTheGlobalBranchAndStartsAtZero) {
  DeepseekVlEncoder encoder(tiny_config(true), 13);
  // Как в обученной модели при инициализации: alpha = 0 — ветка глобального
  // состояния не влияет ни на что, как бы ни были заданы её веса.
  scatter(&encoder, 320);
  const DeepseekVlConfig& c = encoder.config();
  const Tensor high = images_of(c, 1, 321, true);
  named(&encoder, "high_res_vision_alpha").data()[0] = 0.0f;
  const Tensor base = encoder.high_res_features(high, 1).value().contiguous();
  Tensor& conv1 = named(&encoder, "high_res_vision_neck.conv1.weight");
  for (int64_t i = 0; i < conv1.numel(); ++i) conv1.data()[i] += 0.3f;
  const Tensor same = encoder.high_res_features(high, 1).value().contiguous();
  for (int64_t i = 0; i < base.numel(); ++i)
    LLM_CHECK_MSG(base.data()[i] == same.data()[i], "признак " << i);
  // Страж от пустоты: при ненулевом alpha та же правка меняет результат.
  named(&encoder, "high_res_vision_alpha").data()[0] = 1.0f;
  const Tensor moved = encoder.high_res_features(high, 1).value().contiguous();
  double gap = 0.0;
  for (int64_t i = 0; i < base.numel(); ++i)
    gap = std::max(
        gap, static_cast<double>(std::fabs(moved.data()[i] - base.data()[i])));
  LLM_CHECK_GT(gap, 1e-3);
  // И alpha = 2 даёт ровно вклад глобальной ветки, удвоенный относительно 1:
  // основная ветка не зависит от alpha.
  const Tensor one = moved;
  named(&encoder, "high_res_vision_alpha").data()[0] = 2.0f;
  const Tensor two = encoder.high_res_features(high, 1).value().contiguous();
  for (int64_t i = 0; i < base.numel(); ++i) {
    const double side_one = static_cast<double>(one.data()[i]) - base.data()[i];
    const double side_two = static_cast<double>(two.data()[i]) - base.data()[i];
    LLM_CHECK_MSG(std::fabs(side_two - 2.0 * side_one) < 2e-5, "признак " << i);
  }
}

LLM_TEST(DeepseekVl, ImagesAreIndependentAndEveryParameterGetsGradient) {
  DeepseekVlEncoder encoder(tiny_config(true), 14);
  scatter(&encoder, 330);
  const DeepseekVlConfig& c = encoder.config();
  const Tensor low = images_of(c, 2, 331, false);
  const Tensor high = images_of(c, 2, 332, true);
  const Tensor together = encoder.forward(low, &high, 2).value().contiguous();
  const int64_t rows = c.tokens();
  for (int64_t image = 0; image < 2; ++image) {
    Tensor one_low = Tensor::zeros(llm::Shape({rows, c.siglip.patch_dim()}));
    std::copy(low.data() + image * one_low.numel(),
              low.data() + (image + 1) * one_low.numel(), one_low.data());
    const int64_t hn = c.sam.grid() * c.sam.grid() * c.sam.patch_dim();
    Tensor one_high = Tensor::zeros(
        llm::Shape({c.sam.grid() * c.sam.grid(), c.sam.patch_dim()}));
    std::copy(high.data() + image * hn, high.data() + (image + 1) * hn,
              one_high.data());
    const Tensor alone =
        encoder.forward(one_low, &one_high, 1).value().contiguous();
    for (int64_t i = 0; i < alone.numel(); ++i)
      LLM_CHECK_MSG(
          together.data()[image * alone.numel() + i] == alone.data()[i],
          "картинка " << image << ", " << i);
  }
  // Страж: картинки на самом деле различны.
  bool differs = false;
  for (int64_t i = 0; i < together.numel() / 2; ++i)
    differs = differs ||
              together.data()[i] != together.data()[together.numel() / 2 + i];
  LLM_CHECK(differs);

  llm::testing::weighted_sum(encoder.forward(low, &high, 2), 3).backward();
  const std::vector<VisionParameter> all = all_parameters(&encoder);
  // SigLIP: 3 + 2 * 16 + 2 (post_layernorm), выравниватель: 6, SAM: 3 + 14 * 3
  // + 2 * 6 + 2 + 1.
  LLM_CHECK_EQ(all.size(),
               static_cast<std::size_t>(37 + 6 + 3 + 14 * 3 + 12 + 2 + 1));
  for (const VisionParameter& p : all) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double total = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i)
      total += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(total > 0.0, "градиент " << p.name << " нулевой");
  }

  // Конфигурации, которых быть не может.
  DeepseekVlConfig bad = tiny_config(true);
  bad.siglip.mm_tokens_per_image = 4;  // пулинга у DeepSeek-VL нет
  LLM_EXPECT_THROWS(DeepseekVlEncoder(bad, 1));
  bad = tiny_config(true);
  bad.siglip.text_hidden = 11;
  LLM_EXPECT_THROWS(DeepseekVlEncoder(bad, 1));
  bad = tiny_config(true);
  bad.sam.global_blocks = {3};
  LLM_EXPECT_THROWS(DeepseekVlEncoder(bad, 1));
  bad = tiny_config(true);
  bad.sam.global_blocks.clear();
  LLM_EXPECT_THROWS(DeepseekVlEncoder(bad, 1));
  bad = tiny_config(true);
  bad.sam.hidden_size = 15;
  LLM_EXPECT_THROWS(DeepseekVlEncoder(bad, 1));
  // Проектор SAM должен давать ту же сетку, что и SigLIP.
  bad = tiny_config(true);
  bad.siglip.image_size = 12;
  bad.siglip.mm_tokens_per_image = 36;
  LLM_EXPECT_THROWS(
      DeepseekVlEncoder(bad, 1).forward(images_of(bad, 1, 1, false), &high, 1));
}

LLM_TEST(DeepseekVlImage, ResizeKeepsAspectRoundsToEvenAndHonoursMinimum) {
  int64_t h = 0;
  int64_t w = 0;
  llm::nn::deepseek_vl_resized_size(100, 300, 384, 14, &h, &w);
  LLM_CHECK_EQ(h, static_cast<int64_t>(128));
  LLM_CHECK_EQ(w, static_cast<int64_t>(384));
  // Половинки округляются к чётному, как round в Python: 3 * 2.5 = 7.5 -> 8,
  // 1 * 2.5 = 2.5 -> 2; 5 * 2.5 = 12.5 -> 12.
  llm::nn::deepseek_vl_resized_size(3, 4, 10, 1, &h, &w);
  LLM_CHECK_EQ(h, static_cast<int64_t>(8));
  LLM_CHECK_EQ(w, static_cast<int64_t>(10));
  llm::nn::deepseek_vl_resized_size(1, 4, 10, 1, &h, &w);
  LLM_CHECK_EQ(h, static_cast<int64_t>(2));
  // Наибольшая сторона становится ровно size.
  llm::nn::deepseek_vl_resized_size(5, 4, 10, 1, &h, &w);
  LLM_CHECK_EQ(h, static_cast<int64_t>(10));
  LLM_CHECK_EQ(w, static_cast<int64_t>(8));
  // Узкая полоса не тоньше min_size.
  llm::nn::deepseek_vl_resized_size(1000, 3, 100, 14, &h, &w);
  LLM_CHECK_EQ(h, static_cast<int64_t>(100));
  LLM_CHECK_EQ(w, static_cast<int64_t>(14));
  LLM_EXPECT_THROWS(llm::nn::deepseek_vl_resized_size(0, 3, 100, 14, &h, &w));
}

LLM_TEST(DeepseekVlImage, PadToSquareCentresOnTruncatedMeanBackground) {
  const std::vector<float> mean = {0.48145466f, 0.4578275f, 0.40821073f};
  // Фон — int(mean * 255): 122, 116, 104.
  const float background[3] = {122.0f, 116.0f, 104.0f};
  const auto make = [](int64_t h, int64_t w) {
    Tensor t = Tensor::zeros(llm::Shape({3, h, w}));
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = static_cast<float>(1 + i % 200);
    return t;
  };
  // Горизонтальная: 2 x 5 -> 5 x 5, сверху (5 - 2) / 2 = 1.
  {
    const Tensor src = make(2, 5);
    const Tensor out = llm::nn::deepseek_vl_pad_to_square(src, mean);
    LLM_CHECK_EQ(out.dim(1), static_cast<int64_t>(5));
    LLM_CHECK_EQ(out.dim(2), static_cast<int64_t>(5));
    for (int64_t c = 0; c < 3; ++c)
      for (int64_t y = 0; y < 5; ++y)
        for (int64_t x = 0; x < 5; ++x) {
          const float got = out.data()[(c * 5 + y) * 5 + x];
          if (y >= 1 && y < 3)
            LLM_CHECK(got == src.data()[(c * 2 + (y - 1)) * 5 + x]);
          else
            LLM_CHECK_MSG(got == background[c], c << " " << y << " " << x);
        }
  }
  // Вертикальная: 5 x 2 -> слева (5 - 2) / 2 = 1.
  {
    const Tensor src = make(5, 2);
    const Tensor out = llm::nn::deepseek_vl_pad_to_square(src, mean);
    for (int64_t c = 0; c < 3; ++c)
      for (int64_t y = 0; y < 5; ++y)
        for (int64_t x = 0; x < 5; ++x) {
          const float got = out.data()[(c * 5 + y) * 5 + x];
          if (x >= 1 && x < 3)
            LLM_CHECK(got == src.data()[(c * 5 + y) * 2 + (x - 1)]);
          else
            LLM_CHECK_MSG(got == background[c], c << " " << y << " " << x);
        }
  }
  // Квадрат остаётся как есть.
  {
    const Tensor src = make(4, 4);
    const Tensor out = llm::nn::deepseek_vl_pad_to_square(src, mean);
    for (int64_t i = 0; i < src.numel(); ++i)
      LLM_CHECK(out.data()[i] == src.data()[i]);
  }
  LLM_EXPECT_THROWS(llm::nn::deepseek_vl_pad_to_square(
      Tensor::zeros(llm::Shape({1, 4, 4})), mean));
}

LLM_TEST(DeepseekVlImage, PatchifyNormalisesPerChannelWithClipStatistics) {
  const std::vector<float> mean = {0.48145466f, 0.4578275f, 0.40821073f};
  const std::vector<float> stddev = {0.26862954f, 0.26130258f, 0.27577711f};
  Tensor image = Tensor::zeros(llm::Shape({3, 4, 4}));
  for (int64_t c = 0; c < 3; ++c)
    for (int64_t y = 0; y < 4; ++y)
      for (int64_t x = 0; x < 4; ++x)
        image.data()[(c * 4 + y) * 4 + x] =
            static_cast<float>(c * 70 + y * 4 + x);
  const Tensor patches = llm::nn::patchify_square(image, 2, mean, stddev);
  LLM_CHECK_EQ(patches.dim(0), static_cast<int64_t>(4));
  LLM_CHECK_EQ(patches.dim(1), static_cast<int64_t>(12));
  for (int64_t gy = 0; gy < 2; ++gy)
    for (int64_t gx = 0; gx < 2; ++gx)
      for (int64_t c = 0; c < 3; ++c)
        for (int64_t py = 0; py < 2; ++py)
          for (int64_t px = 0; px < 2; ++px) {
            const double raw = c * 70 + (gy * 2 + py) * 4 + gx * 2 + px;
            const double want =
                (raw / 255.0 - mean[static_cast<std::size_t>(c)]) /
                stddev[static_cast<std::size_t>(c)];
            const double got =
                patches.data()[(gy * 2 + gx) * 12 + (c * 2 + py) * 2 + px];
            LLM_CHECK_MSG(std::fabs(got - want) < 1e-5,
                          "патч (" << gy << ", " << gx << ")");
          }
  LLM_EXPECT_THROWS(llm::nn::patchify_square(
      Tensor::zeros(llm::Shape({3, 4, 6})), 2, mean, stddev));
  LLM_EXPECT_THROWS(llm::nn::patchify_square(image, 3, mean, stddev));
}

namespace {

const char* kLlamaText =
    "{\"vocab_size\":32,\"hidden_size\":12,\"intermediate_size\":24,"
    "\"num_hidden_layers\":2,\"num_attention_heads\":2}";

const char* kSiglipJson =
    "{\"hidden_size\":16,\"intermediate_size\":24,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":2,\"num_channels\":3,\"image_size\":8,"
    "\"patch_size\":2,\"layer_norm_eps\":1e-06}";

const char* kSamJson =
    "{\"hidden_size\":16,\"output_channels\":4,\"num_hidden_layers\":3,"
    "\"num_attention_heads\":2,\"image_size\":12,\"patch_size\":2,"
    "\"mlp_ratio\":1.25,\"window_size\":4,\"global_attn_indexes\":[1],"
    "\"use_rel_pos\":true,\"use_abs_pos\":true,\"qkv_bias\":true}";

std::string deepseek(const char* type, const std::string& text,
                     const std::string& extra) {
  return std::string(
             "{\"architectures\":[\"DeepseekVLForConditionalGeneration"
             "\"],\"model_type\":\"") +
         type + "\",\"text_config\":" + text +
         ",\"vision_config\":" + kSiglipJson + extra + "}";
}

}  // namespace

LLM_TEST(DeepseekVlFiles, ConfigTakesLlamaDefaultsAndTiesByTheOuterField) {
  using llm::serialize::HfConfig;
  const HfConfig plain = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl", kLlamaText, ""), "dsvl", 16);
  LLM_CHECK(plain.vision_wrapper && plain.has_deepseek_vl);
  LLM_CHECK(!plain.deepseek_vl.hybrid);
  LLM_CHECK(!plain.has_siglip);
  LLM_CHECK_EQ(plain.image_token_id, static_cast<int64_t>(100015));
  // Умолчания LlamaConfig: голов KV столько же, сколько голов запросов,
  // eps 1e-6, SwiGLU; поле model_type у text_config можно опустить.
  LLM_CHECK_EQ(plain.model.n_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(plain.model.n_kv_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(plain.model.d_model, static_cast<int64_t>(12));
  LLM_CHECK_EQ(plain.model.norm_eps, 1e-6f);
  // Семейство Llama: у проекций внимания смещений нет (у Qwen2 были бы).
  LLM_CHECK(!plain.model.attention_qkv_bias);
  // Связь решает внешний класс: по умолчанию True, а не умолчание Llama.
  LLM_CHECK(plain.tie_embeddings && plain.model.tie_embeddings);
  const DeepseekVlConfig& d = plain.deepseek_vl;
  LLM_CHECK_EQ(d.siglip.hidden_size, static_cast<int64_t>(16));
  LLM_CHECK_EQ(d.siglip.text_hidden, static_cast<int64_t>(12));
  LLM_CHECK_EQ(d.siglip.mm_tokens_per_image, static_cast<int64_t>(16));
  LLM_CHECK_EQ(d.tokens(), static_cast<int64_t>(16));
  LLM_CHECK(std::fabs(d.siglip.image_mean[0] - 0.48145466f) < 1e-7f);
  LLM_CHECK(std::fabs(d.siglip.image_std[2] - 0.27577711f) < 1e-7f);

  const HfConfig untied = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl", kLlamaText, ",\"tie_word_embeddings\":false"),
      "dsvl", 16);
  LLM_CHECK(!untied.tie_embeddings && !untied.model.tie_embeddings);
  // Внутренний text_config тут не решает: tie_word_embeddings=true внутри не
  // связывает, когда снаружи сказано false.
  std::string inner = kLlamaText;
  inner.insert(inner.size() - 1, ",\"tie_word_embeddings\":true");
  const HfConfig outer_wins = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl", inner, ",\"tie_word_embeddings\":false"), "x",
      16);
  LLM_CHECK(!outer_wins.tie_embeddings);
  const HfConfig token = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl", kLlamaText, ",\"image_token_id\":21"), "x", 16);
  LLM_CHECK_EQ(token.image_token_id, static_cast<int64_t>(21));

  // Гибридная: SAM из high_res_vision_config; mlp_dim = int(hidden * ratio).
  const HfConfig hybrid = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl_hybrid", kLlamaText,
               std::string(",\"high_res_vision_config\":") + kSamJson),
      "dsvl", 16);
  LLM_CHECK(hybrid.has_deepseek_vl && hybrid.deepseek_vl.hybrid);
  const llm::nn::SamConfig& s = hybrid.deepseek_vl.sam;
  LLM_CHECK_EQ(s.hidden_size, static_cast<int64_t>(16));
  LLM_CHECK_EQ(s.output_channels, static_cast<int64_t>(4));
  LLM_CHECK_EQ(s.num_layers, static_cast<int64_t>(3));
  LLM_CHECK_EQ(s.num_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(s.image_size, static_cast<int64_t>(12));
  LLM_CHECK_EQ(s.patch_size, static_cast<int64_t>(2));
  LLM_CHECK_EQ(s.mlp_dim, static_cast<int64_t>(20));
  LLM_CHECK_EQ(s.window_size, static_cast<int64_t>(4));
  LLM_CHECK(s.global_blocks == std::vector<int64_t>({1}));
  // Без high_res_vision_config — класс SamVisionConfig с умолчаниями (ViT-B).
  const HfConfig base = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl_hybrid", kLlamaText, ""), "dsvl", 16);
  LLM_CHECK_EQ(base.deepseek_vl.sam.hidden_size, static_cast<int64_t>(768));
  LLM_CHECK_EQ(base.deepseek_vl.sam.mlp_dim, static_cast<int64_t>(3072));
  LLM_CHECK_EQ(base.deepseek_vl.sam.window_size, static_cast<int64_t>(14));
  LLM_CHECK(base.deepseek_vl.sam.global_blocks ==
            std::vector<int64_t>({2, 5, 8, 11}));
  // Пустой text_config целиком из умолчаний LlamaConfig
  // (configuration_llama.py, прочитан): ширина 4096, 32 слоя и 32 головы,
  // словарь 32000, FFN 11008.
  const HfConfig bare = llm::serialize::parse_hf_config(
      "{\"model_type\":\"deepseek_vl\",\"text_config\":{},\"vision_config\":{}"
      "}",
      "bare", 16);
  LLM_CHECK_EQ(bare.model.d_model, static_cast<int64_t>(4096));
  LLM_CHECK_EQ(bare.model.n_layers, static_cast<int64_t>(32));
  LLM_CHECK_EQ(bare.model.n_heads, static_cast<int64_t>(32));
  LLM_CHECK_EQ(bare.model.n_kv_heads, static_cast<int64_t>(32));
  LLM_CHECK_EQ(bare.model.vocab_size, static_cast<int64_t>(32000));
  LLM_CHECK_EQ(bare.model.ffn_hidden, static_cast<int64_t>(11008));
  LLM_CHECK_EQ(bare.deepseek_vl.siglip.text_hidden, static_cast<int64_t>(4096));
  // У простой версии high_res_vision_config не читается совсем.
  const HfConfig ignored_sam = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl", kLlamaText,
               std::string(",\"high_res_vision_config\":") + kSamJson),
      "dsvl", 16);
  LLM_CHECK(!ignored_sam.deepseek_vl.hybrid);

  // Отказы: нет text_config, нет vision_config, чужое поле рядом, SAM без
  // относительных позиций, другая активация, блок вне слоёв.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"deepseek_vl\",\"vision_config\":" +
          std::string(kSiglipJson) + "}",
      "x", 16));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"deepseek_vl\",\"text_config\":" +
          std::string(kLlamaText) + "}",
      "x", 16));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      deepseek("deepseek_vl", kLlamaText, ",\"mystery\":1"), "x", 16));
  const auto with_sam = [&](const std::string& from, const std::string& to) {
    std::string sam = kSamJson;
    sam.replace(sam.find(from), from.size(), to);
    return deepseek("deepseek_vl_hybrid", kLlamaText,
                    ",\"high_res_vision_config\":" + sam);
  };
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with_sam("\"use_rel_pos\":true", "\"use_rel_pos\":false"), "x", 16));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with_sam("\"qkv_bias\":true", "\"qkv_bias\":false"), "x", 16));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with_sam("\"global_attn_indexes\":[1]", "\"global_attn_indexes\":[3]"),
      "x", 16));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      with_sam("\"window_size\":4",
               "\"hidden_act\":\"relu\",\"window_size\":4"),
      "x", 16));
}

namespace {

// Тензор для файла: из нашей раскладки в раскладку PyTorch (обратно к
// load_vision_parameter, написанно здесь заново).
llm::serialize::NamedTensor to_file(const std::string& name,
                                    const VisionParameter& p,
                                    const DeepseekVlConfig& c) {
  const Tensor& ours = p.value->value();
  llm::serialize::NamedTensor t;
  t.name = name;
  if (p.flatten) {
    const int64_t patch = name.find("high_res") != std::string::npos
                              ? c.sam.patch_size
                              : c.siglip.patch_size;
    t.value = Tensor::zeros(
        llm::Shape({ours.dim(1), ours.dim(0) / (patch * patch), patch, patch}));
    for (int64_t e = 0; e < ours.dim(1); ++e)
      for (int64_t k = 0; k < ours.dim(0); ++k)
        t.value.data()[e * ours.dim(0) + k] = ours.data()[k * ours.dim(1) + e];
  } else if (p.conv_taps) {
    const int64_t k =
        name.find("conv1.weight") != std::string::npos &&
                name.find("high_res_vision_proj") == std::string::npos
            ? 1
            : 3;
    const int64_t cin = ours.dim(0) / (k * k);
    const int64_t cout = ours.dim(1);
    t.value = Tensor::zeros(llm::Shape({cout, cin, k, k}));
    for (int64_t o = 0; o < cout; ++o)
      for (int64_t ch = 0; ch < cin; ++ch)
        for (int64_t y = 0; y < k; ++y)
          for (int64_t x = 0; x < k; ++x)
            t.value.data()[((o * cin + ch) * k + y) * k + x] =
                ours.data()[((y * k + x) * cin + ch) * cout + o];
  } else if (p.merge_leading) {
    const int64_t g = c.sam.grid();
    t.value = Tensor::zeros(llm::Shape({1, g, g, ours.dim(1)}));
    std::copy(ours.data(), ours.data() + ours.numel(), t.value.data());
  } else if (p.transpose) {
    t.value = Tensor::zeros(llm::Shape({ours.dim(1), ours.dim(0)}));
    for (int64_t i = 0; i < ours.dim(0); ++i)
      for (int64_t o = 0; o < ours.dim(1); ++o)
        t.value.data()[o * ours.dim(0) + i] = ours.data()[i * ours.dim(1) + o];
  } else {
    std::vector<int64_t> dims;
    for (int axis = 0; axis < ours.rank(); ++axis)
      dims.push_back(ours.dim(axis));
    t.value = Tensor::zeros(llm::Shape(dims));
    std::copy(ours.data(), ours.data() + ours.numel(), t.value.data());
  }
  return t;
}

}  // namespace

LLM_TEST(DeepseekVlFiles, WeightsOfBothLayoutsAreReadTextTowerAlignerAndSam) {
  for (int hybrid = 0; hybrid < 2; ++hybrid) {
    const std::string high =
        hybrid ? std::string(",\"high_res_vision_config\":") + kSamJson : "";
    const llm::serialize::HfConfig config = llm::serialize::parse_hf_config(
        deepseek(hybrid ? "deepseek_vl_hybrid" : "deepseek_vl", kLlamaText,
                 high),
        "dsvl", 16);
    llm::nn::Model source(config.model, 91);
    {
      std::vector<llm::nn::NamedParameter> weights = source.parameters();
      for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i].name.find("norm") != std::string::npos) continue;
        Tensor& t = weights[i].value->value();
        const Tensor values = random_tensor(t.shape(), 940 + i);
        for (int64_t k = 0; k < t.numel(); ++k)
          t.data()[k] = values.data()[k] * 0.5f;
      }
    }
    DeepseekVlEncoder tower_source(config.deepseek_vl, 92);
    scatter(&tower_source, 1500);
    const std::vector<llm::serialize::NamedTensor> text =
        llm::serialize::export_hf_weights(&source);
    const Tensor low = images_of(config.deepseek_vl, 1, 1501, false);
    const Tensor high_patches = images_of(config.deepseek_vl, 1, 1502, true);
    const Tensor* high_ptr = hybrid ? &high_patches : nullptr;
    const llm::autograd::NoGradGuard no_grad;
    const Tensor want_features =
        tower_source.forward(low, high_ptr, 1).value().contiguous();
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
    const Tensor want = source.forward(ids, 1, 6).value().contiguous();

    struct Layout {
      bool root;          // приставка model.
      const char* tower;  // между root и embeddings.*
    };
    const Layout layouts[] = {{true, "vision_model.vision_model."},
                              {true, "vision_model."},
                              {false, "vision_model.vision_model."}};
    for (const Layout& layout : layouts) {
      const std::string root = layout.root ? "model." : "";
      std::vector<llm::serialize::NamedTensor> file;
      for (llm::serialize::NamedTensor t : text) {
        // Текст лежит под language_model.: model.language_model.* у нынешней
        // выкладки и language_model.model.* у прежней.
        if (layout.root) {
          if (t.name.compare(0, 6, "model.") == 0)
            t.name = "model.language_model." + t.name.substr(6);
        } else {
          t.name = "language_model." + t.name;
        }
        file.push_back(t);
      }
      const std::vector<VisionParameter> tower =
          tower_source.siglip().tower_parameters();
      for (const VisionParameter& p : tower)
        file.push_back(
            to_file(root + layout.tower + p.name, p, config.deepseek_vl));
      for (const VisionParameter& p : tower_source.aligner_parameters())
        file.push_back(to_file(root + p.name, p, config.deepseek_vl));
      for (const VisionParameter& p : tower_source.high_res_parameters())
        file.push_back(to_file(root + p.name, p, config.deepseek_vl));
      const std::string path = "/tmp/llm_deepseek_vl.safetensors";
      llm::serialize::write_safetensors(path, file);
      const llm::serialize::SafeTensors view =
          llm::serialize::SafeTensors::load(path);

      llm::nn::Model model(config.model, 1);
      const llm::serialize::HfImportReport report =
          llm::serialize::import_hf_weights(view, config, &model);
      LLM_CHECK_MSG(report.unused.empty(),
                    "не прочитано "
                        << report.unused.size() << ": "
                        << (report.unused.empty() ? "" : report.unused[0]));
      LLM_CHECK_GT(report.vision_skipped, 0);
      const Tensor got = model.forward(ids, 1, 6).value().contiguous();
      for (int64_t i = 0; i < want.numel(); ++i)
        LLM_CHECK_MSG(got.data()[i] == want.data()[i], "логит " << i);

      DeepseekVlEncoder tower_read(config.deepseek_vl, 3);
      const int64_t used =
          llm::serialize::import_deepseek_vl_weights(view, &tower_read);
      LLM_CHECK_EQ(used,
                   static_cast<int64_t>(all_parameters(&tower_read).size()));
      const Tensor features =
          tower_read.forward(low, high_ptr, 1).value().contiguous();
      for (int64_t i = 0; i < want_features.numel(); ++i)
        LLM_CHECK_MSG(features.data()[i] == want_features.data()[i],
                      "признак " << i);
      // Свёртки и позиции прочитаны поэлементно, а не только «сошлось в сумме».
      if (hybrid) {
        const Tensor& a =
            named(&tower_read, "high_res_vision_proj.conv2.weight");
        const Tensor& b =
            named(&tower_source, "high_res_vision_proj.conv2.weight");
        for (int64_t i = 0; i < a.numel(); ++i)
          LLM_CHECK_MSG(a.data()[i] == b.data()[i], "свёртка " << i);
        const Tensor& pa =
            named(&tower_read, "high_res_vision_model.pos_embed");
        const Tensor& pb =
            named(&tower_source, "high_res_vision_model.pos_embed");
        for (int64_t i = 0; i < pa.numel(); ++i)
          LLM_CHECK_MSG(pa.data()[i] == pb.data()[i], "позиция " << i);
      }
      std::remove(path.c_str());
    }

    // Файл без башни и файл с тензором чужой формы — отказ.
    const std::string path = "/tmp/llm_deepseek_vl_none.safetensors";
    llm::serialize::write_safetensors(path, text);
    DeepseekVlEncoder empty(config.deepseek_vl, 4);
    LLM_EXPECT_THROWS(llm::serialize::import_deepseek_vl_weights(
        llm::serialize::SafeTensors::load(path), &empty));
    std::remove(path.c_str());
  }
}

LLM_TEST(DeepseekVlModel, ImageFeaturesLandOnPlaceholdersWithCausalMask) {
  const llm::serialize::HfConfig config = llm::serialize::parse_hf_config(
      deepseek("deepseek_vl", kLlamaText, ",\"image_token_id\":21"), "dsvl",
      32);
  llm::nn::Model model(config.model, 93);
  DeepseekVlEncoder encoder(config.deepseek_vl, 94);
  scatter(&encoder, 1600);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor low = images_of(config.deepseek_vl, 1, 1601, false);
  llm::nn::ImageFeatures images;
  images.positions.clear();
  for (int64_t i = 0; i < 16; ++i) images.positions.push_back(1 + i);
  images.features = encoder.forward(low, nullptr, 1);
  // У DeepSeek-VL внимание над изображением причинное, как у остального
  // текста: двунаправленных блоков нет.
  LLM_CHECK(!images.bidirectional_blocks);
  std::vector<int32_t> ids(18, 21);
  ids[0] = 1;
  ids[17] = 2;
  const Tensor with_image =
      model.forward_with_images(ids, 1, 18, images).value().contiguous();
  const int64_t vocab = with_image.numel() / 18;
  LLM_CHECK_EQ(vocab, config.model.vocab_size);
  // Позиция 0 стоит до изображения и не может его видеть.
  const std::vector<int32_t> text_only = {1};
  const Tensor start = model.forward(text_only, 1, 1).value().contiguous();
  for (int64_t k = 0; k < vocab; ++k)
    LLM_CHECK(with_image.data()[k] == start.data()[k]);
  // Страж: последняя позиция изображение видит.
  const Tensor tail =
      model.forward(std::vector<int32_t>(18, 21), 1, 18).value().contiguous();
  double gap = 0.0;
  for (int64_t k = 0; k < vocab; ++k)
    gap = std::max(
        gap, static_cast<double>(std::fabs(with_image.data()[17 * vocab + k] -
                                           tail.data()[17 * vocab + k])));
  LLM_CHECK_GT(gap, 1e-6);
}
