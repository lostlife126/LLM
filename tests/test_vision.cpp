// Зрительная башня Qwen2-VL: точный GELU, подготовка изображения, поворот по
// двум осям и сама башня против независимо написанного эталона на циклах в
// double (с std::erf и std::exp из libm — эталону libm не вредит).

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
#include "nn/model.h"
#include "nn/mrope.h"
#include "nn/vision.h"
#include "ops/nn.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::VisionConfig;
using llm::nn::VisionEncoder;
using llm::nn::VisionGrid;
using llm::testing::random_tensor;

}  // namespace

LLM_TEST(Vision, ErfMatchesKnownValuesWithoutLibm) {
  // Литералы — math.erf / math.erfc из Python (17 значащих цифр), не наш код.
  struct Case {
    double x, erf, erfc;
  };
  const Case cases[] = {
      {0.1, 0.1124629160182849, 0.8875370839817152},
      {0.5, 0.5204998778130465, 0.4795001221869535},
      {1.0, 0.8427007929497149, 0.15729920705028513},
      {2.0, 0.9953222650189527, 0.004677734981047265},
      {2.9, 0.9999589021219005, 4.109787809945886e-05},
      {3.0, 0.9999779095030014, 2.2090496998585438e-05},
      {3.1, 0.9999883513426328, 1.1648657367199589e-05},
      {4.0, 0.9999999845827421, 1.541725790028002e-08},
      {5.0, 0.9999999999984626, 1.5374597944280351e-12},
      {6.0, 1.0, 2.1519736712498916e-17},
  };
  double worst_erf = 0.0;
  double worst_erfc = 0.0;
  for (const Case& c : cases) {
    worst_erf =
        std::max(worst_erf, std::fabs(llm::ops::erf_exact(c.x) - c.erf));
    worst_erfc = std::max(
        worst_erfc, std::fabs(llm::ops::erfc_exact(c.x) - c.erfc) / c.erfc);
    // Нечётность.
    LLM_CHECK(llm::ops::erf_exact(-c.x) == -llm::ops::erf_exact(c.x));
  }
  std::printf("  erf: абсолютная %.2e, erfc: относительная %.2e\n", worst_erf,
              worst_erfc);
  LLM_CHECK_MSG(worst_erf < 2e-15, "erf: " << worst_erf);
  LLM_CHECK_MSG(worst_erfc < 4e-13, "erfc: " << worst_erfc);
  LLM_CHECK(llm::ops::erfc_exact(0.0) == 1.0);
}

LLM_TEST(Vision, GeluExactIsXTimesNormalCdfAndDiffersFromTanhVersion) {
  const Tensor x = random_tensor(llm::Shape({4, 50}), 91, -6.0f, 6.0f);
  const Tensor y = llm::ops::gelu_exact(x);
  const Tensor tanh_version = llm::ops::gelu(x);
  double worst = 0.0;
  double apart = 0.0;
  for (int64_t i = 0; i < x.numel(); ++i) {
    const double v = x.data()[i];
    // Эталон — libm: x * 0.5 * (1 + erf(x / sqrt 2)); для больших
    // отрицательных x вычитание теряет цифры, поэтому берём erfc libm.
    const double want = 0.5 * v * std::erfc(-v / std::sqrt(2.0));
    worst = std::max(worst, std::fabs(y.data()[i] - want) /
                                std::max(std::fabs(want), 1e-30));
    apart = std::max(
        apart,
        static_cast<double>(std::fabs(y.data()[i] - tanh_version.data()[i])));
  }
  std::printf(
      "  gelu_exact: относительное отклонение от libm %.2e, от tanh-версии "
      "%.2e\n",
      worst, apart);
  LLM_CHECK_MSG(worst < 4e-7, "отклонение " << worst);
  // Страж от пустоты: это другая функция, а не та же под другим именем.
  LLM_CHECK_MSG(apart > 1e-4, "gelu_exact неотличим от tanh-версии: " << apart);
  // Точки, известные из определения: нуль и пределы.
  LLM_CHECK(llm::ops::gelu_exact(Tensor::zeros(llm::Shape({1}))).data()[0] ==
            0.0f);
  Tensor big = Tensor::zeros(llm::Shape({2}));
  big.data()[0] = 8.0f;
  big.data()[1] = -8.0f;
  const Tensor limits = llm::ops::gelu_exact(big);
  LLM_CHECK(limits.data()[0] == 8.0f);
  LLM_CHECK(std::fabs(limits.data()[1]) < 1e-14f);

  // Производная: проверка численным дифференцированием.
  const std::vector<Tensor> inputs = {
      random_tensor(llm::Shape({3, 7}), 92, -3.0f, 3.0f)};
  const auto fn = [](const std::vector<Var>& v) {
    return llm::testing::weighted_sum(llm::autograd::gelu_exact(v[0]), 3);
  };
  LLM_EXPECT_GRADCHECK(fn, inputs);
}

LLM_TEST(Vision, SmartResizeFollowsTheRulesAndPythonRounding) {
  struct Case {
    int64_t h, w, out_h, out_w;
  };
  // Ожидания посчитаны по тексту smart_resize на Python (round, floor, ceil).
  const Case cases[] = {{480, 640, 476, 644},    {28, 28, 56, 56},
                        {4000, 3000, 1148, 840}, {70, 70, 56, 56},
                        {42, 100, 56, 112},      {1, 200, 28, 812},
                        {100, 1000, 112, 1008}};
  for (const Case& c : cases) {
    int64_t h = 0;
    int64_t w = 0;
    llm::nn::smart_resize(c.h, c.w, 28, 56 * 56, 14 * 14 * 4 * 1280, &h, &w);
    LLM_CHECK_MSG(h == c.out_h && w == c.out_w,
                  c.h << "x" << c.w << " -> " << h << "x" << w << ", ждали "
                      << c.out_h << "x" << c.out_w);
  }
  int64_t h = 0;
  int64_t w = 0;
  LLM_EXPECT_THROWS(
      llm::nn::smart_resize(1, 201, 28, 56 * 56, 14 * 14 * 4 * 1280, &h, &w));
}

LLM_TEST(Vision, PatchifyOrdersValuesByMergeBlockChannelTimeRowColumn) {
  VisionConfig config;
  config.patch_size = 2;
  config.temporal_patch_size = 2;
  config.spatial_merge_size = 2;
  // Изображение 8x12: сетка патчей 4x6, блоков слияния 2x3.
  const int64_t height = 8;
  const int64_t width = 12;
  Tensor image = Tensor::zeros(llm::Shape({3, height, width}));
  for (int64_t c = 0; c < 3; ++c)
    for (int64_t y = 0; y < height; ++y)
      for (int64_t x = 0; x < width; ++x)
        image.data()[(c * height + y) * width + x] =
            static_cast<float>(c * 80 + y * 7 + x);  // уникально, до 255
  VisionGrid grid;
  const Tensor patches = llm::nn::patchify_image(image, config, &grid);
  LLM_CHECK(grid.t == 1 && grid.h == 4 && grid.w == 6);
  LLM_CHECK_EQ(patches.dim(0), static_cast<int64_t>(24));
  LLM_CHECK_EQ(patches.dim(1), static_cast<int64_t>(3 * 2 * 2 * 2));

  const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  const float stddev[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  // Номер патча в порядке блоков: блок (by, bx), в нём (iy, ix). Позиция
  // значения внутри строки патча: ((c * 2 + t) * 2 + py) * 2 + px.
  int64_t row = 0;
  for (int64_t by = 0; by < 2; ++by)
    for (int64_t bx = 0; bx < 3; ++bx)
      for (int64_t iy = 0; iy < 2; ++iy)
        for (int64_t ix = 0; ix < 2; ++ix) {
          for (int64_t c = 0; c < 3; ++c)
            for (int64_t t = 0; t < 2; ++t)
              for (int64_t py = 0; py < 2; ++py)
                for (int64_t px = 0; px < 2; ++px) {
                  const int64_t y = (by * 2 + iy) * 2 + py;
                  const int64_t x = (bx * 2 + ix) * 2 + px;
                  const float raw = static_cast<float>(c * 80 + y * 7 + x);
                  const float want =
                      (raw * (1.0f / 255.0f) - mean[c]) / stddev[c];
                  const float got =
                      patches
                          .data()[row * 24 + ((c * 2 + t) * 2 + py) * 2 + px];
                  LLM_CHECK_MSG(got == want,
                                "патч " << row << " канал " << c << " t " << t);
                }
          ++row;
        }
  // Изображение не кратного размера отвергается, а не обрезается молча.
  LLM_EXPECT_THROWS(llm::nn::patchify_image(
      Tensor::zeros(llm::Shape({3, 10, 12})), config, &grid));
}

namespace {

typedef std::vector<double> Vec;

VisionConfig tiny_vision(llm::nn::VisionActivation activation) {
  VisionConfig config;
  config.depth = 2;
  config.embed_dim = 16;
  config.hidden_size = 12;
  config.num_heads = 2;  // голова 8: четверть — две частоты
  config.mlp_ratio = 2;
  config.in_channels = 3;
  config.patch_size = 2;
  config.temporal_patch_size = 2;
  config.spatial_merge_size = 2;
  config.activation = activation;
  return config;
}

// Веса со случайным разбросом: при инициализации 0.02 внимание почти
// равномерно, и ошибка в нём не видна.
void scatter(VisionEncoder* encoder, uint64_t seed) {
  llm::Rng rng(seed);
  for (const llm::nn::VisionParameter& p : encoder->parameters()) {
    Tensor& value = p.value->value();
    const bool is_norm_weight = p.name.find("norm") != std::string::npos &&
                                p.name.find("weight") != std::string::npos;
    const bool is_ln_q = p.name.find("ln_q.weight") != std::string::npos;
    const bool is_bias = p.name.find("bias") != std::string::npos;
    for (int64_t i = 0; i < value.numel(); ++i) {
      if (is_norm_weight || is_ln_q) {
        value.data()[i] = 1.0f + rng.normal(0.0f, 0.2f);
      } else if (is_bias) {
        value.data()[i] = rng.normal(0.0f, 0.1f);
      } else {
        value.data()[i] = rng.normal(0.0f, 0.35f);
      }
    }
  }
}

const Tensor& named(VisionEncoder* encoder, const std::string& name) {
  for (const llm::nn::VisionParameter& p : encoder->parameters()) {
    if (p.name == name) return p.value->value();
  }
  LLM_CHECK_MSG(false, "нет параметра " << name);
  static Tensor none;
  return none;
}

double act_reference(llm::nn::VisionActivation a, double x) {
  switch (a) {
    case llm::nn::VisionActivation::kQuickGelu:
      return x / (1.0 + std::exp(-1.702 * x));
    case llm::nn::VisionActivation::kGelu:
      return 0.5 * x * std::erfc(-x / std::sqrt(2.0));
    case llm::nn::VisionActivation::kGeluTanh:
      return 0.5 * x *
             (1.0 +
              std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
    case llm::nn::VisionActivation::kSilu:
      return x / (1.0 + std::exp(-x));
  }
  return x;
}

// Эталон: всё на циклах и double, позиции — разложением плоского номера, а не
// вложенными циклами реализации.
std::vector<Vec> reference_forward(
    VisionEncoder* encoder, const Tensor& patches,
    const std::vector<VisionGrid>& grids,
    std::vector<std::vector<Vec>>* deepstack = nullptr) {
  const VisionConfig& c = encoder->config();
  const bool is3 = c.family == llm::nn::VisionFamily::kQwen3Vl;
  const int64_t e = c.embed_dim;
  const int64_t heads = c.num_heads;
  const int64_t d = c.head_dim();
  const int64_t m = c.spatial_merge_size;
  const int64_t n = patches.dim(0);

  // Позиции и границы кусков внимания.
  std::vector<int64_t> pos_h;
  std::vector<int64_t> pos_w;
  // Кадр токена и окно токена (кадр, строка окна, столбец окна) — окно по
  // определению: блок слияния (hb, wb) лежит в окне (hb / v, wb / v), где v —
  // сторона окна в блоках. У реализации то же получается перестановкой и
  // границами; здесь — прямо по принадлежности.
  std::vector<int64_t> frame_group;
  std::vector<int64_t> window_group;
  std::vector<int64_t> grid_h;  // размеры сетки того изображения, где токен
  std::vector<int64_t> grid_w;
  const bool is25 = c.family == llm::nn::VisionFamily::kQwen25Vl;
  const int64_t v_blocks = is25 ? c.window_blocks() : 1;
  int64_t frame_counter = 0;
  for (const VisionGrid& g : grids) {
    for (int64_t t = 0; t < g.t; ++t) {
      ++frame_counter;
      for (int64_t f = 0; f < g.h * g.w; ++f) {
        const int64_t ix = f % m;
        const int64_t iy = (f / m) % m;
        const int64_t wb = (f / (m * m)) % (g.w / m);
        const int64_t hb = f / (m * m * (g.w / m));
        pos_h.push_back(hb * m + iy);
        pos_w.push_back(wb * m + ix);
        frame_group.push_back(frame_counter);
        grid_h.push_back(g.h);
        grid_w.push_back(g.w);
        window_group.push_back(frame_counter * 1000000 +
                               (hb / v_blocks) * 1000 + wb / v_blocks);
      }
    }
  }

  const auto weight = [&](const std::string& name) -> const Tensor& {
    return named(encoder, name);
  };
  const auto matmul = [&](const std::vector<Vec>& a, const Tensor& w,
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
  };
  // Qwen2-VL: LayerNorm со смещением; Qwen2.5-VL: RMSNorm без него
  // (weight * x * rsqrt(mean(x^2) + eps)).
  const auto layer_norm = [&](const std::vector<Vec>& a, const Tensor& w,
                              const Tensor* b) {
    std::vector<Vec> r = a;
    if (is25) {
      for (std::size_t i = 0; i < a.size(); ++i) {
        double mean_square = 0.0;
        for (double value : a[i]) mean_square += value * value;
        mean_square /= static_cast<double>(a[i].size());
        for (std::size_t k = 0; k < a[i].size(); ++k)
          r[i][k] = a[i][k] / std::sqrt(mean_square + 1e-6) * w.data()[k];
      }
      return r;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
      double mean = 0.0;
      for (double v : a[i]) mean += v;
      mean /= static_cast<double>(a[i].size());
      double var = 0.0;
      for (double v : a[i]) var += (v - mean) * (v - mean);
      var /= static_cast<double>(a[i].size());
      for (std::size_t k = 0; k < a[i].size(); ++k)
        r[i][k] = (a[i][k] - mean) / std::sqrt(var + 1e-6) * w.data()[k] +
                  b->data()[k];
    }
    return r;
  };

  std::vector<Vec> x(static_cast<std::size_t>(n),
                     Vec(static_cast<std::size_t>(c.patch_dim()), 0.0));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k = 0; k < c.patch_dim(); ++k)
      x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] =
          patches.data()[i * c.patch_dim() + k];
  x = matmul(x, weight("patch_embed.proj.weight"), nullptr);
  if (is3) {
    // Смещение патча и обучаемые позиции: билинейно, align_corners = True,
    // в double и прямо по формуле (соседние строки и столбцы таблицы).
    const Tensor& table = weight("pos_embed.weight");
    const int64_t side = static_cast<int64_t>(
        std::llround(std::sqrt(static_cast<double>(table.dim(0)))));
    const Tensor& bias = weight("patch_embed.proj.bias");
    for (int64_t i = 0; i < n; ++i) {
      const auto at = [&](int64_t index, int64_t size, int64_t* low,
                          int64_t* high, double* fraction) {
        const double src = static_cast<double>(index) *
                           static_cast<double>(side - 1) /
                           static_cast<double>(std::max<int64_t>(size - 1, 1));
        *low = static_cast<int64_t>(std::floor(src));
        *high = std::min(*low + 1, side - 1);
        *fraction = src - static_cast<double>(*low);
      };
      int64_t r0, r1, c0, c1;
      double fr, fc;
      at(pos_h[static_cast<std::size_t>(i)],
         grid_h[static_cast<std::size_t>(i)], &r0, &r1, &fr);
      at(pos_w[static_cast<std::size_t>(i)],
         grid_w[static_cast<std::size_t>(i)], &c0, &c1, &fc);
      for (int64_t k = 0; k < e; ++k) {
        const auto cell = [&](int64_t r, int64_t col) {
          return static_cast<double>(table.data()[(r * side + col) * e + k]);
        };
        x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] +=
            bias.data()[k] + (1 - fr) * (1 - fc) * cell(r0, c0) +
            (1 - fr) * fc * cell(r0, c1) + fr * (1 - fc) * cell(r1, c0) +
            fr * fc * cell(r1, c1);
      }
    }
  }

  // Частоты: 1 / theta^(2i / (d / 2)), i < d / 4.
  const int64_t quarter = d / 4;
  for (int64_t layer = 0; layer < c.depth; ++layer) {
    const std::string p = "blocks." + std::to_string(layer) + ".";
    bool full = !is25;
    for (int64_t f : c.fullatt_blocks) full = full || f == layer;
    const std::vector<int64_t>& group = full ? frame_group : window_group;
    const std::vector<Vec> h =
        layer_norm(x, weight(p + "norm1.weight"),
                   is25 ? nullptr : &weight(p + "norm1.bias"));
    const std::vector<Vec> qkv =
        matmul(h, weight(p + "attn.qkv.weight"), &weight(p + "attn.qkv.bias"));
    // qkv: (N, 3, heads, d). Поворот q и k.
    std::vector<Vec> q(static_cast<std::size_t>(n),
                       Vec(static_cast<std::size_t>(e)));
    std::vector<Vec> k = q;
    std::vector<Vec> v = q;
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t head = 0; head < heads; ++head) {
        // Полный угол на канал j головы: j < d/2 — [h-частоты, w-частоты],
        // j >= d/2 — то же самое ещё раз.
        std::vector<double> cosv(static_cast<std::size_t>(d));
        std::vector<double> sinv(static_cast<std::size_t>(d));
        for (int64_t j = 0; j < d; ++j) {
          const int64_t jj = j % (d / 2);
          const int64_t axis = jj / quarter;
          const int64_t fi = jj % quarter;
          const double inv =
              1.0 / std::pow(c.rope_theta, 2.0 * static_cast<double>(fi) /
                                               static_cast<double>(d / 2));
          const double position = static_cast<double>(
              axis == 0 ? pos_h[static_cast<std::size_t>(i)]
                        : pos_w[static_cast<std::size_t>(i)]);
          cosv[static_cast<std::size_t>(j)] = std::cos(position * inv);
          sinv[static_cast<std::size_t>(j)] = std::sin(position * inv);
        }
        for (int which = 0; which < 3; ++which) {
          std::vector<double> src(static_cast<std::size_t>(d));
          for (int64_t j = 0; j < d; ++j)
            src[static_cast<std::size_t>(j)] =
                qkv[static_cast<std::size_t>(i)]
                   [static_cast<std::size_t>((which * heads + head) * d + j)];
          std::vector<double> out = src;
          if (which < 2) {
            for (int64_t j = 0; j < d; ++j) {
              const double rotated =
                  j < d / 2 ? -src[static_cast<std::size_t>(j + d / 2)]
                            : src[static_cast<std::size_t>(j - d / 2)];
              out[static_cast<std::size_t>(j)] =
                  src[static_cast<std::size_t>(j)] *
                      cosv[static_cast<std::size_t>(j)] +
                  rotated * sinv[static_cast<std::size_t>(j)];
            }
          }
          Vec& dst = which == 0 ? q[static_cast<std::size_t>(i)]
                                : (which == 1 ? k[static_cast<std::size_t>(i)]
                                              : v[static_cast<std::size_t>(i)]);
          for (int64_t j = 0; j < d; ++j)
            dst[static_cast<std::size_t>(head * d + j)] =
                out[static_cast<std::size_t>(j)];
        }
      }
    }
    std::vector<Vec> attended(static_cast<std::size_t>(n),
                              Vec(static_cast<std::size_t>(e), 0.0));
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t head = 0; head < heads; ++head) {
        std::vector<int64_t> peers;
        for (int64_t j = 0; j < n; ++j)
          if (group[static_cast<std::size_t>(j)] ==
              group[static_cast<std::size_t>(i)])
            peers.push_back(j);
        std::vector<double> scores;
        double top = -1e300;
        for (int64_t j : peers) {
          double dot = 0.0;
          for (int64_t t = 0; t < d; ++t)
            dot += q[static_cast<std::size_t>(i)]
                    [static_cast<std::size_t>(head * d + t)] *
                   k[static_cast<std::size_t>(j)]
                    [static_cast<std::size_t>(head * d + t)];
          scores.push_back(dot / std::sqrt(static_cast<double>(d)));
          top = std::max(top, scores.back());
        }
        double total = 0.0;
        for (double& sc : scores) {
          sc = std::exp(sc - top);
          total += sc;
        }
        for (std::size_t pj = 0; pj < peers.size(); ++pj)
          for (int64_t t = 0; t < d; ++t)
            attended[static_cast<std::size_t>(i)]
                    [static_cast<std::size_t>(head * d + t)] +=
                scores[pj] / total *
                v[static_cast<std::size_t>(peers[pj])]
                 [static_cast<std::size_t>(head * d + t)];
      }
    }
    const std::vector<Vec> projected =
        matmul(attended, weight(p + "attn.proj.weight"),
               &weight(p + "attn.proj.bias"));
    for (int64_t i = 0; i < n; ++i)
      for (int64_t k2 = 0; k2 < e; ++k2)
        x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k2)] +=
            projected[static_cast<std::size_t>(i)]
                     [static_cast<std::size_t>(k2)];
    const std::vector<Vec> n2 =
        layer_norm(x, weight(p + "norm2.weight"),
                   is25 ? nullptr : &weight(p + "norm2.bias"));
    std::vector<Vec> hidden;
    std::vector<Vec> back;
    if (is25) {
      // down(act(gate(x)) * up(x)), все три со смещением.
      hidden = matmul(n2, weight(p + "mlp.gate_proj.weight"),
                      &weight(p + "mlp.gate_proj.bias"));
      const std::vector<Vec> up = matmul(n2, weight(p + "mlp.up_proj.weight"),
                                         &weight(p + "mlp.up_proj.bias"));
      for (std::size_t i = 0; i < hidden.size(); ++i)
        for (std::size_t k2 = 0; k2 < hidden[i].size(); ++k2)
          hidden[i][k2] =
              act_reference(c.activation, hidden[i][k2]) * up[i][k2];
      back = matmul(hidden, weight(p + "mlp.down_proj.weight"),
                    &weight(p + "mlp.down_proj.bias"));
    } else {
      const std::string fc = is3 ? "mlp.linear_fc" : "mlp.fc";
      hidden =
          matmul(n2, weight(p + fc + "1.weight"), &weight(p + fc + "1.bias"));
      for (Vec& row : hidden)
        for (double& value : row) value = act_reference(c.activation, value);
      back = matmul(hidden, weight(p + fc + "2.weight"),
                    &weight(p + fc + "2.bias"));
    }
    for (int64_t i = 0; i < n; ++i)
      for (int64_t k2 = 0; k2 < e; ++k2)
        x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k2)] +=
            back[static_cast<std::size_t>(i)][static_cast<std::size_t>(k2)];
    // DeepStack: выход блока из списка склеивается 2x2, нормируется ПОСЛЕ
    // склейки, и дальше fc1, точный GELU, fc2.
    for (std::size_t ds = 0; ds < c.deepstack_indexes.size(); ++ds) {
      if (!is3 || deepstack == nullptr || c.deepstack_indexes[ds] != layer)
        continue;
      std::vector<Vec> joined(static_cast<std::size_t>(n / (m * m)),
                              Vec(static_cast<std::size_t>(e * m * m), 0.0));
      for (int64_t i = 0; i < n; ++i)
        for (int64_t k2 = 0; k2 < e; ++k2)
          joined[static_cast<std::size_t>(
              i / (m * m))][static_cast<std::size_t>((i % (m * m)) * e + k2)] =
              x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k2)];
      const std::string q = "deepstack_merger_list." + std::to_string(ds) + ".";
      std::vector<Vec> mid = matmul(
          layer_norm(joined, weight(q + "norm.weight"),
                     &weight(q + "norm.bias")),
          weight(q + "linear_fc1.weight"), &weight(q + "linear_fc1.bias"));
      for (Vec& row : mid)
        for (double& value : row)
          value = act_reference(llm::nn::VisionActivation::kGelu, value);
      deepstack->push_back(matmul(mid, weight(q + "linear_fc2.weight"),
                                  &weight(q + "linear_fc2.bias")));
    }
  }

  const std::string norm_name = is3 ? "merger.norm" : "merger.ln_q";
  const std::string first_name = is3 ? "merger.linear_fc1" : "merger.mlp.0";
  const std::string second_name = is3 ? "merger.linear_fc2" : "merger.mlp.2";
  const std::vector<Vec> normed =
      layer_norm(x, weight(norm_name + ".weight"),
                 is25 ? nullptr : &weight(norm_name + ".bias"));
  std::vector<Vec> glued(static_cast<std::size_t>(n / (m * m)),
                         Vec(static_cast<std::size_t>(e * m * m), 0.0));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k2 = 0; k2 < e; ++k2)
      glued[static_cast<std::size_t>(i / (m * m))][static_cast<std::size_t>(
          (i % (m * m)) * e + k2)] =
          normed[static_cast<std::size_t>(i)][static_cast<std::size_t>(k2)];
  std::vector<Vec> mid = matmul(glued, weight(first_name + ".weight"),
                                &weight(first_name + ".bias"));
  for (Vec& row : mid)
    for (double& value : row)
      value = act_reference(llm::nn::VisionActivation::kGelu, value);
  return matmul(mid, weight(second_name + ".weight"),
                &weight(second_name + ".bias"));
}

}  // namespace

LLM_TEST(Vision, TowerMatchesIndependentReferenceForEveryActivation) {
  const llm::nn::VisionActivation kinds[] = {
      llm::nn::VisionActivation::kQuickGelu, llm::nn::VisionActivation::kGelu,
      llm::nn::VisionActivation::kGeluTanh};
  for (int a = 0; a < 3; ++a) {
    VisionEncoder encoder(tiny_vision(kinds[a]), 7);
    scatter(&encoder, 100 + a);
    // Картинка 4x6 патчей и «видео» из двух кадров 2x4: внимание обязано идти
    // по кадрам, а не по всей последовательности.
    const std::vector<VisionGrid> grids = {{1, 4, 6}, {2, 2, 4}};
    const int64_t n = 24 + 16;
    const Tensor patches = random_tensor(
        llm::Shape({n, encoder.config().patch_dim()}), 200 + a, -1.5f, 1.5f);
    const Tensor got = encoder.forward(patches, grids).value().contiguous();
    const std::vector<Vec> want = reference_forward(&encoder, patches, grids);
    LLM_CHECK_EQ(got.dim(0), static_cast<int64_t>(want.size()));
    LLM_CHECK_EQ(got.dim(1), static_cast<int64_t>(12));
    double worst = 0.0;
    double spread = 0.0;
    for (int64_t i = 0; i < got.dim(0); ++i)
      for (int64_t k = 0; k < 12; ++k) {
        const double w =
            want[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
        worst = std::max(worst, std::fabs(got.data()[i * 12 + k] - w));
        spread = std::max(spread, std::fabs(w));
      }
    std::printf(
        "  активация %d: наибольшее расхождение %.2e при размахе %.2f\n", a,
        worst, spread);
    LLM_CHECK_GT(spread, 0.5);  // страж от пустоты: значения не вырождены
    // Измерено 4.1e-7-4.6e-7 размаха (float против double); допуск в четыре
    // раза шире.
    LLM_CHECK_MSG(worst < 2e-6 * spread, "расхождение " << worst);
  }
}

LLM_TEST(Vision, ImagesInOneCallDoNotSeeEachOther) {
  VisionEncoder encoder(tiny_vision(llm::nn::VisionActivation::kQuickGelu), 8);
  scatter(&encoder, 300);
  const int64_t pd = encoder.config().patch_dim();
  const Tensor a = random_tensor(llm::Shape({24, pd}), 301, -1.5f, 1.5f);
  const Tensor b = random_tensor(llm::Shape({16, pd}), 302, -1.5f, 1.5f);
  Tensor both = Tensor::zeros(llm::Shape({40, pd}));
  std::copy(a.data(), a.data() + a.numel(), both.data());
  std::copy(b.data(), b.data() + b.numel(), both.data() + a.numel());
  const Tensor together =
      encoder.forward(both, {{1, 4, 6}, {1, 4, 4}}).value().contiguous();
  const Tensor alone_a = encoder.forward(a, {{1, 4, 6}}).value().contiguous();
  const Tensor alone_b = encoder.forward(b, {{1, 4, 4}}).value().contiguous();
  double worst = 0.0;
  for (int64_t i = 0; i < alone_a.numel(); ++i)
    worst = std::max(worst, static_cast<double>(std::fabs(together.data()[i] -
                                                          alone_a.data()[i])));
  for (int64_t i = 0; i < alone_b.numel(); ++i)
    worst = std::max(
        worst, static_cast<double>(std::fabs(
                   together.data()[alone_a.numel() + i] - alone_b.data()[i])));
  std::printf("  изображения порознь и вместе: расхождение %.2e\n", worst);
  // Страж от пустоты: если внимание видело бы чужие патчи, расхождение было бы
  // порядка самих значений.
  LLM_CHECK_MSG(worst == 0.0, "изображения влияют друг на друга: " << worst);

  // Изображение и то же, перенесённое в «видео» из двух кадров: кадры не
  // смотрят друг на друга, поэтому каждый кадр считается как отдельная
  // картинка.
  Tensor twice = Tensor::zeros(llm::Shape({48, pd}));
  std::copy(a.data(), a.data() + a.numel(), twice.data());
  std::copy(a.data(), a.data() + a.numel(), twice.data() + a.numel());
  const Tensor video = encoder.forward(twice, {{2, 4, 6}}).value().contiguous();
  for (int64_t i = 0; i < alone_a.numel(); ++i) {
    LLM_CHECK(video.data()[i] == alone_a.data()[i]);
    LLM_CHECK(video.data()[alone_a.numel() + i] == alone_a.data()[i]);
  }
}

LLM_TEST(Vision, GradientsReachEveryParameterAndConfigIsValidated) {
  VisionEncoder encoder(tiny_vision(llm::nn::VisionActivation::kGelu), 9);
  scatter(&encoder, 400);
  const Tensor patches =
      random_tensor(llm::Shape({24, encoder.config().patch_dim()}), 401);
  const Var out = encoder.forward(patches, {{1, 4, 6}});
  llm::testing::weighted_sum(out, 5).backward();
  int64_t reached = 0;
  for (const llm::nn::VisionParameter& p : encoder.parameters()) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double total = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i)
      total += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(total > 0.0, "градиент " << p.name << " нулевой");
    ++reached;
  }
  LLM_CHECK_EQ(reached, static_cast<int64_t>(2 * 12 + 7));

  VisionConfig bad = tiny_vision(llm::nn::VisionActivation::kGelu);
  bad.num_heads = 3;  // 16 не делится на 3
  LLM_EXPECT_THROWS(VisionEncoder(bad, 1));
  bad = tiny_vision(llm::nn::VisionActivation::kGelu);
  bad.embed_dim = 12;  // голова 6, не кратная четырём
  LLM_EXPECT_THROWS(VisionEncoder(bad, 1));
  // Сетка, не делящаяся на блок слияния, и патчи не той ширины.
  LLM_EXPECT_THROWS(encoder.forward(
      random_tensor(llm::Shape({15, encoder.config().patch_dim()}), 2),
      {{1, 3, 5}}));
  LLM_EXPECT_THROWS(
      encoder.forward(random_tensor(llm::Shape({24, 5}), 3), {{1, 4, 6}}));
}

namespace {

// Qwen2-VL прежней (плоской) выкладки: текст и vision_config рядом.
std::string vl_json(const char* kind, const std::string& vision,
                    const std::string& extra) {
  return std::string(
             "{\"architectures\":[\"Qwen2VLForConditionalGeneration\"],"
             "\"model_type\":\"") +
         kind +
         "\",\"vocab_size\":16,\"hidden_size\":48,\"intermediate_size\":24,"
         "\"num_hidden_layers\":2,\"num_attention_heads\":4,"
         "\"num_key_value_heads\":2,\"hidden_act\":\"silu\","
         "\"rms_norm_eps\":1e-06,\"max_position_embeddings\":32768,"
         "\"rope_theta\":1000000.0,\"use_sliding_window\":false,"
         "\"max_window_layers\":2,\"tie_word_embeddings\":false,"
         "\"rope_scaling\":{\"type\":\"mrope\",\"mrope_section\":[1,2,3]},"
         "\"vision_config\":" +
         vision +
         ",\"image_token_id\":15,\"video_token_id\":14,"
         "\"vision_start_token_id\":13,\"vision_end_token_id\":12" +
         extra + "}";
}

const char* kVision25 =
    "{\"model_type\":\"qwen2_5_vl\",\"depth\":3,\"hidden_size\":16,"
    "\"hidden_act\":\"silu\",\"intermediate_size\":24,\"num_heads\":2,"
    "\"in_chans\":3,\"patch_size\":2,\"spatial_patch_size\":2,"
    "\"spatial_merge_size\":2,\"temporal_patch_size\":2,"
    "\"tokens_per_second\":2,\"window_size\":8,\"out_hidden_size\":48,"
    "\"fullatt_block_indexes\":[1]}";

const char* kVision =
    "{\"model_type\":\"qwen2_vl\",\"depth\":3,\"embed_dim\":16,"
    "\"hidden_size\":48,\"hidden_act\":\"gelu\",\"mlp_ratio\":2,"
    "\"num_heads\":2,\"in_chans\":3,\"in_channels\":3,\"patch_size\":2,"
    "\"spatial_patch_size\":2,\"spatial_merge_size\":2,"
    "\"temporal_patch_size\":2}";

}  // namespace

LLM_TEST(VisionFiles, ConfigIsReadForQwen2VlOnlyAndRefusesWhatItCannotCompute) {
  const llm::serialize::HfConfig config = llm::serialize::parse_hf_config(
      vl_json("qwen2_vl", kVision, ""), "vl", 16);
  LLM_CHECK(config.has_vision);
  const VisionConfig& v = config.vision;
  LLM_CHECK_EQ(v.depth, static_cast<int64_t>(3));
  LLM_CHECK_EQ(v.embed_dim, static_cast<int64_t>(16));
  LLM_CHECK_EQ(v.hidden_size, static_cast<int64_t>(48));
  LLM_CHECK_EQ(v.num_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(v.mlp_ratio, static_cast<int64_t>(2));
  LLM_CHECK_EQ(v.patch_size, static_cast<int64_t>(2));
  LLM_CHECK_EQ(v.spatial_merge_size, static_cast<int64_t>(2));
  LLM_CHECK_EQ(v.temporal_patch_size, static_cast<int64_t>(2));
  LLM_CHECK(v.activation == llm::nn::VisionActivation::kGelu);
  LLM_CHECK_EQ(config.image_token_id, static_cast<int64_t>(15));
  LLM_CHECK_EQ(config.video_token_id, static_cast<int64_t>(14));
  LLM_CHECK_EQ(config.vision_start_token_id, static_cast<int64_t>(13));
  LLM_CHECK_EQ(config.vision_end_token_id, static_cast<int64_t>(12));
  // Поля, не влияющие на вычисление, записаны как пропущенные.
  LLM_CHECK(std::find(config.ignored.begin(), config.ignored.end(),
                      "vision_config.model_type") != config.ignored.end());

  // Qwen2.5-VL: свой vision_config (ширина башни — hidden_size, ширина
  // языковой модели — out_hidden_size), окна и блоки с полным вниманием.
  const llm::serialize::HfConfig other = llm::serialize::parse_hf_config(
      vl_json("qwen2_5_vl", kVision25, ""), "vl", 16);
  LLM_CHECK(other.has_vision && other.vision_wrapper);
  const VisionConfig& w = other.vision;
  LLM_CHECK(w.family == llm::nn::VisionFamily::kQwen25Vl);
  LLM_CHECK_EQ(w.embed_dim, static_cast<int64_t>(16));
  LLM_CHECK_EQ(w.hidden_size, static_cast<int64_t>(48));
  LLM_CHECK_EQ(w.intermediate_size, static_cast<int64_t>(24));
  LLM_CHECK_EQ(w.window_size, static_cast<int64_t>(8));
  LLM_CHECK_EQ(w.window_blocks(), static_cast<int64_t>(2));
  LLM_CHECK(w.fullatt_blocks == std::vector<int64_t>({1}));
  LLM_CHECK(w.activation == llm::nn::VisionActivation::kSilu);
  LLM_CHECK(std::find(other.ignored.begin(), other.ignored.end(),
                      "vision_config.tokens_per_second") !=
            other.ignored.end());
  // Блок с полным вниманием вне глубины и пустое окно — отказ.
  std::string bad_full = kVision25;
  bad_full.replace(bad_full.find("[1]"), 3, "[3]");  // глубина 3: номера 0..2
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      vl_json("qwen2_5_vl", bad_full, ""), "vl", 16));
  std::string bad_window = kVision25;
  bad_window.replace(bad_window.find("\"window_size\":8"), 15,
                     "\"window_size\":2");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      vl_json("qwen2_5_vl", bad_window, ""), "vl", 16));

  // Активацию, которой нет, считать нельзя: отказ, а не подмена.
  std::string unknown = kVision;
  unknown.replace(unknown.find("\"gelu\""), 6, "\"relu6\"");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      vl_json("qwen2_vl", unknown, ""), "vl", 16));
  // Размеры, не проходящие проверку (голова не кратна четырём).
  std::string bad_heads = kVision;
  bad_heads.replace(bad_heads.find("\"embed_dim\":16"), 14, "\"embed_dim\":12");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      vl_json("qwen2_vl", bad_heads, ""), "vl", 16));
  // Основание поворота из файла.
  std::string with_theta = kVision;
  with_theta.insert(with_theta.size() - 1,
                    ",\"rope_parameters\":{\"rope_theta\":500.0}");
  LLM_CHECK(llm::serialize::parse_hf_config(vl_json("qwen2_vl", with_theta, ""),
                                            "vl", 16)
                .vision.rope_theta == 500.0);
}

LLM_TEST(VisionFiles, WeightsAreReadFromBothPrefixesWithTheirTransposes) {
  // Обе башни: у Qwen2.5-VL другие тензоры (gate/up/down, RMSNorm без
  // смещения) и один параметр на блок меньше не бывает — число считается явно.
  for (int family = 0; family < 2; ++family)
    for (int prefix_kind = 0; prefix_kind < 2; ++prefix_kind) {
      const llm::serialize::HfConfig config = llm::serialize::parse_hf_config(
          family == 0 ? vl_json("qwen2_vl", kVision, "")
                      : vl_json("qwen2_5_vl", kVision25, ""),
          "vl", 16);
      LLM_CHECK(config.has_vision);
      const VisionConfig& v = config.vision;
      const std::string prefix = prefix_kind == 0 ? "visual." : "model.visual.";
      VisionEncoder source(v, 1);
      std::vector<llm::serialize::NamedTensor> file;
      // Файл строится от формы параметра, значения — уникальные числа по месту.
      int index = 0;
      for (const llm::nn::VisionParameter& p : source.parameters()) {
        const Tensor& shape_of = p.value->value();
        std::vector<int64_t> dims;
        if (p.flatten) {
          dims = {shape_of.dim(1), v.in_channels, v.temporal_patch_size,
                  v.patch_size, v.patch_size};
        } else if (p.transpose) {
          dims = {shape_of.dim(1), shape_of.dim(0)};
        } else {
          for (int axis = 0; axis < shape_of.rank(); ++axis)
            dims.push_back(shape_of.dim(axis));
        }
        llm::serialize::NamedTensor tensor;
        tensor.name = prefix + p.name;
        tensor.value = Tensor::zeros(llm::Shape(dims));
        for (int64_t i = 0; i < tensor.value.numel(); ++i) {
          tensor.value.data()[i] =
              static_cast<float>((index * 7919 + i * 31) % 1009) / 100.0f;
        }
        file.push_back(tensor);
        ++index;
      }
      const std::string path = "/tmp/llm_vision_weights.safetensors";
      llm::serialize::write_safetensors(path, file);
      const llm::serialize::SafeTensors loaded =
          llm::serialize::SafeTensors::load(path);

      VisionEncoder tower(v, 2);
      LLM_CHECK_EQ(llm::serialize::import_vision_weights(loaded, &tower),
                   static_cast<int64_t>(family == 0 ? 3 * 12 + 7 : 3 * 12 + 6));
      index = 0;
      for (const llm::nn::VisionParameter& p : tower.parameters()) {
        const Tensor& got = p.value->value();
        const Tensor& raw = file[static_cast<std::size_t>(index)].value;
        if (p.flatten) {
          // Файл: (e, c, t, py, px); у нас строка патча ((c*T + t)*P + py)*P +
          // px.
          const int64_t patch = got.dim(0);
          for (int64_t e = 0; e < got.dim(1); ++e)
            for (int64_t k = 0; k < patch; ++k)
              LLM_CHECK_MSG(
                  got.data()[k * got.dim(1) + e] == raw.data()[e * patch + k],
                  p.name << " (" << k << ", " << e << ")");
        } else if (p.transpose) {
          for (int64_t i = 0; i < got.dim(0); ++i)
            for (int64_t o = 0; o < got.dim(1); ++o)
              LLM_CHECK_MSG(got.data()[i * got.dim(1) + o] ==
                                raw.data()[o * got.dim(0) + i],
                            p.name << " (" << i << ", " << o << ")");
        } else {
          for (int64_t i = 0; i < got.numel(); ++i)
            LLM_CHECK_MSG(got.data()[i] == raw.data()[i], p.name);
        }
        ++index;
      }

      // Нет тензора — отказ с именем; неверная форма — отказ.
      std::vector<llm::serialize::NamedTensor> missing = file;
      missing.pop_back();
      llm::serialize::write_safetensors(path, missing);
      LLM_EXPECT_THROWS(llm::serialize::import_vision_weights(
          llm::serialize::SafeTensors::load(path), &tower));
      std::vector<llm::serialize::NamedTensor> wrong = file;
      wrong[3].value = Tensor::zeros(llm::Shape({5}));
      llm::serialize::write_safetensors(path, wrong);
      LLM_EXPECT_THROWS(llm::serialize::import_vision_weights(
          llm::serialize::SafeTensors::load(path), &tower));
      // Файл одной башни в башню другой не читается: тензоры называются иначе.
      llm::serialize::write_safetensors(path, file);
      VisionEncoder foreign(
          llm::serialize::parse_hf_config(
              family == 0 ? vl_json("qwen2_5_vl", kVision25, "")
                          : vl_json("qwen2_vl", kVision, ""),
              "vl", 16)
              .vision,
          4);
      LLM_EXPECT_THROWS(llm::serialize::import_vision_weights(
          llm::serialize::SafeTensors::load(path), &foreign));
      std::remove(path.c_str());
    }
  // Файл без башни.
  const std::string path = "/tmp/llm_vision_none.safetensors";
  llm::serialize::NamedTensor other;
  other.name = "model.embed_tokens.weight";
  other.value = Tensor::zeros(llm::Shape({2, 2}));
  llm::serialize::write_safetensors(path, {other});
  VisionEncoder tower(llm::serialize::parse_hf_config(
                          vl_json("qwen2_vl", kVision, ""), "vl", 16)
                          .vision,
                      3);
  LLM_EXPECT_THROWS(llm::serialize::import_vision_weights(
      llm::serialize::SafeTensors::load(path), &tower));
  std::remove(path.c_str());
}

namespace {

llm::nn::ModelConfig image_text_config() {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 48;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 32;
  config.ffn_hidden = 24;
  config.rope_theta = 30.0f;
  config.mrope_time = 2;
  config.mrope_height = 2;
  config.mrope_width = 2;
  config.validate();
  return config;
}

}  // namespace

LLM_TEST(VisionModel, ImageVectorsReplaceEmbeddingRowsAndNothingElse) {
  const llm::nn::ModelConfig config = image_text_config();
  llm::nn::Model model(config, 21);
  // Вход: батч 2, длина 6; заглушки (токен 15) на трёх позициях.
  const std::vector<int32_t> ids = {1, 15, 15, 3, 4, 5, 6, 7, 15, 9, 2, 3};
  const std::vector<int32_t> positions = {1, 2, 8};
  // Векторы изображения — строки таблицы эмбеддингов токенов 10, 11, 12: тогда
  // подстановка должна дать БИТ-В-БИТ то же, что обычный вход с этими токенами
  // на тех же местах.
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  LLM_CHECK(params[0].name == "token_embedding");
  const Tensor table = params[0].value->value();
  Tensor rows = Tensor::zeros(llm::Shape({3, config.d_model}));
  const int32_t donors[3] = {10, 11, 12};
  for (int r = 0; r < 3; ++r)
    for (int64_t k = 0; k < config.d_model; ++k)
      rows.data()[r * config.d_model + k] =
          table.data()[donors[r] * config.d_model + k];
  llm::nn::ImageFeatures images;
  images.positions = positions;
  images.features = Var::constant(rows);

  std::vector<int32_t> swapped = ids;
  for (int r = 0; r < 3; ++r)
    swapped[static_cast<std::size_t>(positions[r])] = donors[r];
  const llm::autograd::NoGradGuard no_grad;
  const Tensor want = model.forward(swapped, 2, 6).value().contiguous();
  const Tensor got =
      model.forward_with_images(ids, 2, 6, images).value().contiguous();
  for (int64_t i = 0; i < want.numel(); ++i)
    LLM_CHECK_MSG(got.data()[i] == want.data()[i], "логит " << i);
  // Страж от пустоты: без подстановки результат другой.
  const Tensor plain = model.forward(ids, 2, 6).value().contiguous();
  bool differs = false;
  for (int64_t i = 0; i < want.numel(); ++i)
    differs = differs || plain.data()[i] != want.data()[i];
  LLM_CHECK(differs);

  // Отказы: позиция повторена, вне входа, ширина не та, число не то.
  llm::nn::ImageFeatures bad = images;
  bad.positions = {1, 1, 8};
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 2, 6, bad));
  bad.positions = {1, 2, 12};
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 2, 6, bad));
  bad = images;
  bad.features = Var::constant(Tensor::zeros(llm::Shape({3, 7})));
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 2, 6, bad));
  bad = images;
  bad.positions = {1, 2};
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 2, 6, bad));
}

LLM_TEST(VisionModel, GradientFlowsFromLogitsBackIntoTheTower) {
  const llm::nn::ModelConfig config = image_text_config();
  llm::nn::Model model(config, 22);
  VisionConfig vc = tiny_vision(llm::nn::VisionActivation::kQuickGelu);
  vc.hidden_size = config.d_model;
  VisionEncoder tower(vc, 23);
  scatter(&tower, 500);
  // Картинка 4x6 патчей -> 6 векторов после слияния 2x2.
  const Tensor patches = random_tensor(llm::Shape({24, vc.patch_dim()}), 501);
  const Var features = tower.forward(patches, {{1, 4, 6}});
  LLM_CHECK_EQ(features.shape().dim(0), static_cast<int64_t>(6));
  const std::vector<int32_t> ids = {1, 15, 15, 15, 15, 15, 15, 2, 3};
  llm::nn::ImageFeatures images;
  images.positions = {1, 2, 3, 4, 5, 6};
  images.features = features;
  const Var logits = model.forward_with_images(ids, 1, 9, images);
  llm::testing::weighted_sum(logits, 6).backward();
  int64_t reached = 0;
  for (const llm::nn::VisionParameter& p : tower.parameters()) {
    const Tensor grad = p.value->grad();
    if (!grad.defined()) continue;
    double total = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i)
      total += std::fabs(grad.data()[i]);
    if (total > 0.0) ++reached;
  }
  // Каждый параметр башни получает ненулевой градиент от потери языковой
  // модели.
  LLM_CHECK_EQ(reached, static_cast<int64_t>(2 * 12 + 7));
}

LLM_TEST(VisionModel, ImageChangesLaterTokensAndNeverEarlierOnes) {
  const llm::nn::ModelConfig config = image_text_config();
  llm::nn::Model model(config, 24);
  VisionConfig vc = tiny_vision(llm::nn::VisionActivation::kQuickGelu);
  vc.hidden_size = config.d_model;
  VisionEncoder tower(vc, 25);
  scatter(&tower, 600);
  // Текст из двух токенов, картинка 4x6 патчей (6 векторов), текст из трёх.
  const std::vector<int32_t> ids = {1, 13, 15, 15, 15, 15, 15, 15, 12, 4, 5};
  const std::vector<llm::nn::MropeSegment> segments = [] {
    std::vector<llm::nn::MropeSegment> s(3);
    s[0].length = 2;
    s[1].vision = true;
    s[1].grid_t = 1;
    s[1].grid_h = 2;  // после слияния: 4/2 x 6/2
    s[1].grid_w = 3;
    s[2].length = 3;
    return s;
  }();
  // Токены 12 и 13 вокруг картинки — обычный текст в нашей раскладке; считаем
  // текстом два токена до картинки (1, 13), шесть векторов, три после (12, 4,
  // 5).
  const llm::nn::MropeLayout layout = llm::nn::mrope_layout(segments);
  const std::vector<int32_t> positions = {2, 3, 4, 5, 6, 7};
  const llm::autograd::NoGradGuard no_grad;
  Tensor result[2];
  for (int variant = 0; variant < 2; ++variant) {
    const Tensor patches =
        random_tensor(llm::Shape({24, vc.patch_dim()}), 700 + variant);
    llm::nn::ImageFeatures images;
    images.positions = positions;
    images.features = tower.forward(patches, {{1, 4, 6}});
    result[variant] = model
                          .forward_with_images(ids, 1, 11, images, 0, nullptr,
                                               &layout.positions)
                          .value()
                          .contiguous();
  }
  const int64_t vocab = config.vocab_size;
  // До картинки (позиции 0, 1) логиты те же; на позициях картинки и после —
  // разные.
  for (int64_t i = 0; i < 2 * vocab; ++i)
    LLM_CHECK_MSG(result[0].data()[i] == result[1].data()[i],
                  "текст до картинки увидел картинку: " << i);
  double after = 0.0;
  for (int64_t i = 8 * vocab; i < 11 * vocab; ++i)
    after = std::max(after, static_cast<double>(std::fabs(
                                result[0].data()[i] - result[1].data()[i])));
  LLM_CHECK_MSG(after > 1e-4,
                "текст после картинки не зависит от неё: " << after);
  // Позиции M-RoPE у картинки на самом деле заданы: те же векторы при
  // обычных позициях дают другой результат.
  llm::nn::ImageFeatures same;
  same.positions = positions;
  same.features = tower.forward(
      random_tensor(llm::Shape({24, vc.patch_dim()}), 700), {{1, 4, 6}});
  const Tensor with_layout =
      model.forward_with_images(ids, 1, 11, same, 0, nullptr, &layout.positions)
          .value()
          .contiguous();
  const Tensor plain_positions =
      model.forward_with_images(ids, 1, 11, same).value().contiguous();
  bool differs = false;
  for (int64_t i = 0; i < with_layout.numel(); ++i)
    differs = differs || with_layout.data()[i] != plain_positions.data()[i];
  LLM_CHECK(differs);
}

namespace {

VisionConfig tiny_vision25() {
  VisionConfig config = tiny_vision(llm::nn::VisionActivation::kSilu);
  config.family = llm::nn::VisionFamily::kQwen25Vl;
  config.depth = 3;
  config.intermediate_size = 24;
  config.window_size = 8;  // 8 / 2 / 2 = окно 2x2 блока слияния
  config.fullatt_blocks = {1};
  return config;
}

}  // namespace

LLM_TEST(Vision25, WindowsFollowHandWorkedExamplesAndAnIndependentSort) {
  std::vector<int64_t> index;
  std::vector<int64_t> cu;
  // Сетка 6x10 патчей = блоки 3x5, окно 2x2: правый и нижний края неполные.
  // Выписано руками: окна идут по строкам, внутри окна блоки по строкам.
  llm::nn::vision_window_index({{1, 6, 10}}, 2, 2, &index, &cu);
  const std::vector<int64_t> want_index = {0, 1, 5,  6,  2,  3,  7, 8,
                                           4, 9, 10, 11, 12, 13, 14};
  const std::vector<int64_t> want_cu = {0, 16, 32, 40, 48, 56, 60};
  LLM_CHECK(index == want_index);
  LLM_CHECK(cu == want_cu);
  // Размер кратен окну: у transformers дополнение даёт целое пустое окно, его
  // длина нуль, повтор границы выбрасывается — результат без пустых окон.
  llm::nn::vision_window_index({{2, 4, 4}}, 2, 2, &index, &cu);
  LLM_CHECK(index == std::vector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7}));
  LLM_CHECK(cu == std::vector<int64_t>({0, 16, 32}));

  // Независимая формулировка: блоки сортируются по ключу (изображение, кадр,
  // строка окна, столбец окна, строка, столбец); окна — группы равного ключа.
  struct Case {
    std::vector<VisionGrid> grids;
    int64_t window;
  };
  const Case cases[] = {{{{2, 8, 4}, {1, 6, 10}}, 2},
                        {{{3, 14, 6}}, 3},
                        {{{1, 2, 2}, {1, 10, 14}}, 4},
                        {{{2, 12, 12}}, 1}};
  for (const Case& c : cases) {
    llm::nn::vision_window_index(c.grids, 2, c.window, &index, &cu);
    struct Block {
      int64_t id, frame, wy, wx, y, x;
    };
    std::vector<Block> blocks;
    int64_t offset = 0;
    int64_t frame = 0;
    for (const VisionGrid& g : c.grids) {
      const int64_t rows = g.h / 2;
      const int64_t columns = g.w / 2;
      for (int64_t t = 0; t < g.t; ++t) {
        ++frame;
        for (int64_t y = 0; y < rows; ++y)
          for (int64_t x = 0; x < columns; ++x)
            blocks.push_back({offset + (t * rows + y) * columns + x, frame,
                              y / c.window, x / c.window, y, x});
      }
      offset += g.t * rows * columns;
    }
    std::sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) {
      if (a.frame != b.frame) return a.frame < b.frame;
      if (a.wy != b.wy) return a.wy < b.wy;
      if (a.wx != b.wx) return a.wx < b.wx;
      if (a.y != b.y) return a.y < b.y;
      return a.x < b.x;
    });
    LLM_CHECK_EQ(index.size(), blocks.size());
    std::vector<int64_t> want_cu_sorted(1, 0);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      LLM_CHECK_MSG(index[i] == blocks[i].id, "блок " << i);
      const bool last = i + 1 == blocks.size();
      if (last || blocks[i + 1].frame != blocks[i].frame ||
          blocks[i + 1].wy != blocks[i].wy || blocks[i + 1].wx != blocks[i].wx)
        want_cu_sorted.push_back(static_cast<int64_t>(i + 1) * 4);
    }
    LLM_CHECK(cu == want_cu_sorted);
    // Перестановка: каждый блок ровно один раз.
    std::vector<int64_t> seen = index;
    std::sort(seen.begin(), seen.end());
    for (std::size_t i = 0; i < seen.size(); ++i)
      LLM_CHECK(seen[i] == static_cast<int64_t>(i));
  }
  LLM_EXPECT_THROWS(
      llm::nn::vision_window_index({{1, 6, 9}}, 2, 2, &index, &cu));
  LLM_EXPECT_THROWS(
      llm::nn::vision_window_index({{1, 6, 10}}, 2, 0, &index, &cu));
}

LLM_TEST(Vision25, TowerMatchesIndependentReferenceAndWindowsMatter) {
  VisionEncoder encoder(tiny_vision25(), 11);
  scatter(&encoder, 800);
  // 4x6 блоков при окне 2x2 — окна ровные; 3x5 блоков — края неполные; у видео
  // каждый кадр режется окнами отдельно.
  const std::vector<VisionGrid> grids = {{1, 8, 12}, {2, 6, 10}};
  const int64_t n = 96 + 2 * 60;
  const Tensor patches = random_tensor(
      llm::Shape({n, encoder.config().patch_dim()}), 801, -1.5f, 1.5f);
  const Tensor got = encoder.forward(patches, grids).value().contiguous();
  const std::vector<Vec> want = reference_forward(&encoder, patches, grids);
  LLM_CHECK_EQ(got.dim(0), static_cast<int64_t>(want.size()));
  double worst = 0.0;
  double spread = 0.0;
  for (int64_t i = 0; i < got.dim(0); ++i)
    for (int64_t k = 0; k < 12; ++k) {
      const double w =
          want[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
      worst = std::max(worst, std::fabs(got.data()[i * 12 + k] - w));
      spread = std::max(spread, std::fabs(w));
    }
  std::printf("  Qwen2.5-VL: наибольшее расхождение %.2e при размахе %.2f\n",
              worst, spread);
  LLM_CHECK_GT(spread, 0.5);
  // Измерено 1.2e-6 размаха (шесть слоёв поворота и окон); допуск 5e-6.
  LLM_CHECK_MSG(worst < 5e-6 * spread, "расхождение " << worst);

  // Окна на самом деле влияют: те же веса с полным вниманием во всех блоках
  // дают другой результат (иначе тест не отличил бы окна от кадра).
  VisionConfig all_full = tiny_vision25();
  all_full.fullatt_blocks = {0, 1, 2};
  VisionEncoder full(all_full, 11);
  scatter(&full, 800);
  const Tensor other = full.forward(patches, grids).value().contiguous();
  double apart = 0.0;
  for (int64_t i = 0; i < got.numel(); ++i)
    apart = std::max(
        apart, static_cast<double>(std::fabs(got.data()[i] - other.data()[i])));
  LLM_CHECK_MSG(apart > 1e-3 * spread, "окна не влияют: " << apart);
}

LLM_TEST(Vision25, ImagesAreIndependentAndParametersMatchTheirFiles) {
  VisionEncoder encoder(tiny_vision25(), 12);
  scatter(&encoder, 900);
  const int64_t pd = encoder.config().patch_dim();
  const Tensor a = random_tensor(llm::Shape({96, pd}), 901, -1.5f, 1.5f);
  const Tensor b = random_tensor(llm::Shape({60, pd}), 902, -1.5f, 1.5f);
  Tensor both = Tensor::zeros(llm::Shape({156, pd}));
  std::copy(a.data(), a.data() + a.numel(), both.data());
  std::copy(b.data(), b.data() + b.numel(), both.data() + a.numel());
  const Tensor together =
      encoder.forward(both, {{1, 8, 12}, {1, 6, 10}}).value().contiguous();
  const Tensor alone_a = encoder.forward(a, {{1, 8, 12}}).value().contiguous();
  const Tensor alone_b = encoder.forward(b, {{1, 6, 10}}).value().contiguous();
  for (int64_t i = 0; i < alone_a.numel(); ++i)
    LLM_CHECK_MSG(together.data()[i] == alone_a.data()[i], "A " << i);
  for (int64_t i = 0; i < alone_b.numel(); ++i)
    LLM_CHECK_MSG(together.data()[alone_a.numel() + i] == alone_b.data()[i],
                  "B " << i);

  // Имена параметров — те, что у Qwen2_5_VisionTransformerPretrainedModel;
  // у RMSNorm смещения нет, у MLP — gate/up/down со смещением.
  std::vector<std::string> names;
  for (const llm::nn::VisionParameter& p : encoder.parameters())
    names.push_back(p.name);
  const auto has = [&](const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  LLM_CHECK(has("blocks.2.mlp.gate_proj.bias") &&
            has("blocks.0.mlp.up_proj.weight"));
  LLM_CHECK(has("blocks.1.mlp.down_proj.weight") && has("merger.ln_q.weight"));
  LLM_CHECK(!has("blocks.0.norm1.bias") && !has("merger.ln_q.bias") &&
            !has("blocks.0.mlp.fc1.weight"));
  LLM_CHECK_EQ(names.size(), static_cast<std::size_t>(3 * 12 + 6));

  // Градиент доходит до каждого параметра.
  const Var out = encoder.forward(a, {{1, 8, 12}});
  llm::testing::weighted_sum(out, 7).backward();
  for (const llm::nn::VisionParameter& p : encoder.parameters()) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double total = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i)
      total += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(total > 0.0, "градиент " << p.name << " нулевой");
  }
}

namespace {

VisionConfig tiny_vision3() {
  VisionConfig config = tiny_vision(llm::nn::VisionActivation::kGeluTanh);
  config.family = llm::nn::VisionFamily::kQwen3Vl;
  config.depth = 3;
  config.intermediate_size = 24;
  config.num_position_embeddings = 16;  // сторона 4
  config.deepstack_indexes = {0, 2};
  return config;
}

}  // namespace

LLM_TEST(Vision3, PositionTableIsStretchedBilinearlyWithAlignedCorners) {
  std::vector<int32_t> indices;
  std::vector<float> weights;
  // Сетка 2x2 патча на таблице 4x4: строки 0 и 1 попадают на 0 и 3 (углы
  // выровнены), веса единичные.
  llm::nn::vision_position_interpolation({{1, 2, 2}}, 4, 2, &indices, &weights);
  LLM_CHECK_EQ(indices.size(), static_cast<std::size_t>(16));
  // Первый патч (0, 0): строки 0 и 1 таблицы, столбцы 0 и 1, вес 1 у (0, 0).
  LLM_CHECK(indices[0] == 0 && indices[1] == 1 && indices[2] == 4 &&
            indices[3] == 5);
  LLM_CHECK(weights[0] == 1.0f && weights[1] == 0.0f && weights[2] == 0.0f &&
            weights[3] == 0.0f);
  // Последний патч (1, 1) — угол таблицы (3, 3): отводы зажаты, вес у первого.
  LLM_CHECK(indices[12] == 15 && indices[13] == 15 && indices[14] == 15 &&
            indices[15] == 15);
  LLM_CHECK(weights[12] == 1.0f && weights[13] == 0.0f);

  // Таблица 5x5, сетка 4x4: src = i * 4 / 3, у i = 1 это 1.3333: строки 1 и 2
  // с весами 2/3 и 1/3. Патч (1, 1) стоит на втором месте блока (0, 0): в
  // порядке блоков слияния это четвёртый патч.
  llm::nn::vision_position_interpolation({{1, 4, 4}}, 5, 2, &indices, &weights);
  const std::size_t fourth = 3 * 4;
  LLM_CHECK(indices[fourth] == 1 * 5 + 1 && indices[fourth + 1] == 1 * 5 + 2 &&
            indices[fourth + 2] == 2 * 5 + 1 &&
            indices[fourth + 3] == 2 * 5 + 2);
  LLM_CHECK(std::fabs(weights[fourth] - 4.0 / 9.0) < 1e-6);
  LLM_CHECK(std::fabs(weights[fourth + 1] - 2.0 / 9.0) < 1e-6);
  LLM_CHECK(std::fabs(weights[fourth + 2] - 2.0 / 9.0) < 1e-6);
  LLM_CHECK(std::fabs(weights[fourth + 3] - 1.0 / 9.0) < 1e-6);

  // Свойства на разных сетках, включая видео (кадры повторяют раскладку) и
  // одну строку (размер 1: знаменатель зажат до единицы): веса дают единицу,
  // отводы в таблице.
  const std::vector<VisionGrid> grids = {{1, 2, 6}, {2, 8, 4}, {1, 6, 2}};
  llm::nn::vision_position_interpolation(grids, 7, 2, &indices, &weights);
  int64_t patches = 0;
  for (const VisionGrid& g : grids) patches += g.patches();
  LLM_CHECK_EQ(indices.size(), static_cast<std::size_t>(4 * patches));
  for (int64_t i = 0; i < patches; ++i) {
    double total = 0.0;
    for (int k = 0; k < 4; ++k) {
      LLM_CHECK(indices[static_cast<std::size_t>(i * 4 + k)] >= 0 &&
                indices[static_cast<std::size_t>(i * 4 + k)] < 49);
      total += weights[static_cast<std::size_t>(i * 4 + k)];
    }
    LLM_CHECK_MSG(std::fabs(total - 1.0) < 1e-6, "патч " << i << ": " << total);
  }
  // Второй кадр видео получает ровно те же индексы, что первый.
  const std::size_t second_grid_start = 4 * 12;
  const std::size_t frame = 4 * 32;
  for (std::size_t k = 0; k < frame; ++k)
    LLM_CHECK(indices[second_grid_start + k] ==
              indices[second_grid_start + frame + k]);
  LLM_EXPECT_THROWS(llm::nn::vision_position_interpolation({{1, 3, 4}}, 4, 2,
                                                           &indices, &weights));
}

LLM_TEST(Vision3, TowerAndDeepStackMatchIndependentReference) {
  VisionEncoder encoder(tiny_vision3(), 31);
  scatter(&encoder, 1000);
  const std::vector<VisionGrid> grids = {{1, 4, 6}, {2, 2, 4}};
  const int64_t n = 24 + 16;
  const Tensor patches = random_tensor(
      llm::Shape({n, encoder.config().patch_dim()}), 1001, -1.5f, 1.5f);
  std::vector<Var> deepstack;
  const Tensor got =
      encoder.forward(patches, grids, &deepstack).value().contiguous();
  std::vector<std::vector<Vec>> want_deepstack;
  const std::vector<Vec> want =
      reference_forward(&encoder, patches, grids, &want_deepstack);
  LLM_CHECK_EQ(deepstack.size(), static_cast<std::size_t>(2));
  LLM_CHECK_EQ(want_deepstack.size(), static_cast<std::size_t>(2));
  double worst = 0.0;
  double spread = 0.0;
  const auto compare = [&](const Tensor& have, const std::vector<Vec>& ref) {
    LLM_CHECK_EQ(have.dim(0), static_cast<int64_t>(ref.size()));
    for (int64_t i = 0; i < have.dim(0); ++i)
      for (int64_t k = 0; k < 12; ++k) {
        const double w =
            ref[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
        worst = std::max(worst, std::fabs(have.data()[i * 12 + k] - w));
        spread = std::max(spread, std::fabs(w));
      }
  };
  compare(got, want);
  for (std::size_t k = 0; k < 2; ++k)
    compare(deepstack[k].value().contiguous(), want_deepstack[k]);
  std::printf("  Qwen3-VL: наибольшее расхождение %.2e при размахе %.2f\n",
              worst, spread);
  LLM_CHECK_GT(spread, 0.5);
  LLM_CHECK_MSG(worst < 5e-6 * spread, "расхождение " << worst);
  // Уровни DeepStack различны и отличны от выхода: без этого сравнение с
  // эталоном не отличило бы их порядок.
  double apart = 0.0;
  for (int64_t i = 0; i < got.numel(); ++i)
    apart = std::max(apart, static_cast<double>(std::fabs(
                                deepstack[0].value().contiguous().data()[i] -
                                deepstack[1].value().contiguous().data()[i])));
  LLM_CHECK_GT(apart, 1e-3 * spread);

  // Обучаемая таблица позиций влияет: сдвиг одной её строки меняет выход.
  VisionEncoder other(tiny_vision3(), 31);
  scatter(&other, 1000);
  for (const llm::nn::VisionParameter& p : other.parameters())
    if (p.name == "pos_embed.weight") p.value->value().data()[5] += 3.0f;
  const Tensor moved = other.forward(patches, grids).value().contiguous();
  double shift = 0.0;
  for (int64_t i = 0; i < got.numel(); ++i)
    shift = std::max(
        shift, static_cast<double>(std::fabs(got.data()[i] - moved.data()[i])));
  LLM_CHECK_GT(shift, 1e-4);

  // Параметры: смещение патча, таблица, три слияния; 12 на блок.
  LLM_CHECK_EQ(encoder.parameters().size(),
               static_cast<std::size_t>(3 * 12 + 2 + 1 + 6 + 2 * 6));
}

namespace {

std::string vl3_json(const std::string& vision) {
  return std::string(
             "{\"architectures\":[\"Qwen3VLForConditionalGeneration\"],"
             "\"model_type\":\"qwen3_vl\",\"image_token_id\":15,"
             "\"video_token_id\":14,\"vision_start_token_id\":13,"
             "\"vision_end_token_id\":12,\"tie_word_embeddings\":true,"
             "\"vision_config\":") +
         vision +
         ",\"text_config\":{\"model_type\":\"qwen3_vl_text\","
         "\"vocab_size\":16,\"hidden_size\":48,\"intermediate_size\":24,"
         "\"num_hidden_layers\":2,\"num_attention_heads\":4,"
         "\"num_key_value_heads\":2,\"head_dim\":12,"
         "\"hidden_act\":\"silu\",\"rms_norm_eps\":1e-06,"
         "\"attention_bias\":false,\"max_position_embeddings\":32768,"
         "\"rope_parameters\":{\"rope_type\":\"default\","
         "\"rope_theta\":5000000.0,\"mrope_interleaved\":true,"
         "\"mrope_section\":[3,2,1]}}}";
}

const char* kVision3 =
    "{\"model_type\":\"qwen3_vl\",\"depth\":3,\"hidden_size\":16,"
    "\"hidden_act\":\"gelu_pytorch_tanh\",\"intermediate_size\":24,"
    "\"num_heads\":2,\"in_channels\":3,\"patch_size\":2,"
    "\"spatial_merge_size\":2,\"temporal_patch_size\":2,"
    "\"out_hidden_size\":48,\"num_position_embeddings\":16,"
    "\"deepstack_visual_indexes\":[0,2]}";

}  // namespace

LLM_TEST(Vision3Files, ConfigAndWeightsAreReadAndForeignTowersAreRefused) {
  const llm::serialize::HfConfig config =
      llm::serialize::parse_hf_config(vl3_json(kVision3), "vl3", 16);
  LLM_CHECK(config.has_vision);
  const VisionConfig& v = config.vision;
  LLM_CHECK(v.family == llm::nn::VisionFamily::kQwen3Vl);
  LLM_CHECK_EQ(v.embed_dim, static_cast<int64_t>(16));
  LLM_CHECK_EQ(v.hidden_size, static_cast<int64_t>(48));
  LLM_CHECK_EQ(v.intermediate_size, static_cast<int64_t>(24));
  LLM_CHECK_EQ(v.num_position_embeddings, static_cast<int64_t>(16));
  LLM_CHECK(v.deepstack_indexes == std::vector<int64_t>({0, 2}));
  LLM_CHECK(v.activation == llm::nn::VisionActivation::kGeluTanh);
  LLM_CHECK_EQ(config.image_token_id, static_cast<int64_t>(15));
  // Умолчания Qwen3VLVisionConfig, когда поля нет: 27 слоёв, 1152, патч 16.
  const llm::serialize::HfConfig defaults = llm::serialize::parse_hf_config(
      vl3_json("{\"deepstack_visual_indexes\":[8,16,24]}"), "vl3", 16);
  LLM_CHECK_EQ(defaults.vision.depth, static_cast<int64_t>(27));
  LLM_CHECK_EQ(defaults.vision.embed_dim, static_cast<int64_t>(1152));
  LLM_CHECK_EQ(defaults.vision.patch_size, static_cast<int64_t>(16));
  LLM_CHECK_EQ(defaults.vision.num_position_embeddings,
               static_cast<int64_t>(2304));
  // Таблица не квадратная, блок DeepStack вне глубины или повторён — отказ.
  std::string bad = kVision3;
  bad.replace(bad.find("\"num_position_embeddings\":16"), 28,
              "\"num_position_embeddings\":15");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(vl3_json(bad), "vl3", 16));
  // 17 ближе всего к квадрату 16, но сам не квадрат.
  bad = kVision3;
  bad.replace(bad.find("\"num_position_embeddings\":16"), 28,
              "\"num_position_embeddings\":17");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(vl3_json(bad), "vl3", 16));
  bad = kVision3;
  bad.replace(bad.find("[0,2]"), 5, "[0,3]");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(vl3_json(bad), "vl3", 16));
  bad = kVision3;
  bad.replace(bad.find("[0,2]"), 5, "[1,1]");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(vl3_json(bad), "vl3", 16));

  // Веса: оба префикса, транспонирования, число тензоров.
  for (int prefix_kind = 0; prefix_kind < 2; ++prefix_kind) {
    const std::string prefix = prefix_kind == 0 ? "visual." : "model.visual.";
    VisionEncoder source(v, 1);
    std::vector<llm::serialize::NamedTensor> file;
    int index = 0;
    for (const llm::nn::VisionParameter& p : source.parameters()) {
      const Tensor& shape_of = p.value->value();
      std::vector<int64_t> dims;
      if (p.flatten) {
        dims = {shape_of.dim(1), v.in_channels, v.temporal_patch_size,
                v.patch_size, v.patch_size};
      } else if (p.transpose) {
        dims = {shape_of.dim(1), shape_of.dim(0)};
      } else {
        for (int axis = 0; axis < shape_of.rank(); ++axis)
          dims.push_back(shape_of.dim(axis));
      }
      llm::serialize::NamedTensor tensor;
      tensor.name = prefix + p.name;
      tensor.value = Tensor::zeros(llm::Shape(dims));
      for (int64_t i = 0; i < tensor.value.numel(); ++i)
        tensor.value.data()[i] =
            static_cast<float>((index * 7919 + i * 31) % 1009) / 100.0f;
      file.push_back(tensor);
      ++index;
    }
    const std::string path = "/tmp/llm_vision3_weights.safetensors";
    llm::serialize::write_safetensors(path, file);
    VisionEncoder tower(v, 2);
    LLM_CHECK_EQ(llm::serialize::import_vision_weights(
                     llm::serialize::SafeTensors::load(path), &tower),
                 static_cast<int64_t>(3 * 12 + 2 + 1 + 6 + 12));
    index = 0;
    for (const llm::nn::VisionParameter& p : tower.parameters()) {
      const Tensor& got = p.value->value();
      const Tensor& raw = file[static_cast<std::size_t>(index)].value;
      if (p.flatten) {
        for (int64_t e = 0; e < got.dim(1); ++e)
          for (int64_t k = 0; k < got.dim(0); ++k)
            LLM_CHECK_MSG(got.data()[k * got.dim(1) + e] ==
                              raw.data()[e * got.dim(0) + k],
                          p.name);
      } else if (p.transpose) {
        for (int64_t i = 0; i < got.dim(0); ++i)
          for (int64_t o = 0; o < got.dim(1); ++o)
            LLM_CHECK_MSG(got.data()[i * got.dim(1) + o] ==
                              raw.data()[o * got.dim(0) + i],
                          p.name);
      } else {
        for (int64_t i = 0; i < got.numel(); ++i)
          LLM_CHECK_MSG(got.data()[i] == raw.data()[i], p.name);
      }
      ++index;
    }
    // Башня другого семейства из этого файла не читается.
    VisionEncoder foreign(tiny_vision(llm::nn::VisionActivation::kQuickGelu),
                          3);
    LLM_EXPECT_THROWS(llm::serialize::import_vision_weights(
        llm::serialize::SafeTensors::load(path), &foreign));
    std::remove(path.c_str());
  }
}

LLM_TEST(Vision3Model, DeepStackIsAddedAfterItsLayerAtImagePositionsOnly) {
  const llm::nn::ModelConfig config = image_text_config();  // два слоя
  llm::nn::Model model(config, 41);
  const std::vector<int32_t> ids = {1, 2, 15, 15, 15, 15, 4, 5, 6};
  llm::Rng rng(77);
  const auto features = [&](float scale) {
    Tensor t = Tensor::zeros(llm::Shape({4, config.d_model}));
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = rng.normal(0.0f, scale);
    return Var::constant(t);
  };
  llm::nn::ImageFeatures base;
  base.positions = {2, 3, 4, 5};
  base.features = features(1.0f);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor plain =
      model.forward_with_images(ids, 1, 9, base).value().contiguous();

  // Нулевые признаки DeepStack ничего не меняют (побитово).
  llm::nn::ImageFeatures zero = base;
  zero.deepstack = {Var::constant(Tensor::zeros(base.features.shape())),
                    Var::constant(Tensor::zeros(base.features.shape()))};
  const Tensor same =
      model.forward_with_images(ids, 1, 9, zero).value().contiguous();
  for (int64_t i = 0; i < plain.numel(); ++i)
    LLM_CHECK_MSG(same.data()[i] == plain.data()[i], "логит " << i);

  const int64_t vocab = config.vocab_size;
  // Признаки после ПОСЛЕДНЕГО слоя: дальше только нормировка и голова по
  // строкам, поэтому меняются логиты на позициях изображения и больше нигде.
  llm::nn::ImageFeatures last = base;
  last.deepstack = {Var::constant(Tensor::zeros(base.features.shape())),
                    features(0.5f)};
  const Tensor after_last =
      model.forward_with_images(ids, 1, 9, last).value().contiguous();
  for (int64_t pos = 0; pos < 9; ++pos) {
    double change = 0.0;
    for (int64_t k = 0; k < vocab; ++k)
      change = std::max(
          change,
          static_cast<double>(std::fabs(after_last.data()[pos * vocab + k] -
                                        plain.data()[pos * vocab + k])));
    if (pos >= 2 && pos <= 5) {
      LLM_CHECK_MSG(change > 1e-4, "позиция " << pos << " не изменилась");
    } else {
      LLM_CHECK_MSG(change == 0.0,
                    "позиция " << pos << " изменилась: " << change);
    }
  }
  // Признаки после ПЕРВОГО слоя видит и второй слой: меняются и позиции после
  // изображения, а до него — нет (причинность).
  llm::nn::ImageFeatures first = base;
  first.deepstack = {features(0.5f)};
  const Tensor after_first =
      model.forward_with_images(ids, 1, 9, first).value().contiguous();
  double later = 0.0;
  for (int64_t pos = 0; pos < 9; ++pos)
    for (int64_t k = 0; k < vocab; ++k) {
      const double change = std::fabs(after_first.data()[pos * vocab + k] -
                                      plain.data()[pos * vocab + k]);
      if (pos < 2) LLM_CHECK_MSG(change == 0.0, "до картинки: позиция " << pos);
      if (pos >= 6) later = std::max(later, change);
    }
  LLM_CHECK_MSG(later > 1e-4, "текст после картинки не увидел DeepStack");
}

LLM_TEST(Vision3Model, GradientReachesEveryDeepStackLevelAndRefusalsHold) {
  const llm::nn::ModelConfig config = image_text_config();
  llm::nn::Model model(config, 42);
  const std::vector<int32_t> ids = {1, 2, 15, 15, 15, 15, 4, 5, 6};
  llm::nn::ImageFeatures images;
  images.positions = {2, 3, 4, 5};
  images.features = Var::leaf(random_tensor(llm::Shape({4, config.d_model}), 5),
                              true, "features");
  const Var level0 =
      Var::leaf(random_tensor(llm::Shape({4, config.d_model}), 6, -0.5f, 0.5f),
                true, "d0");
  const Var level1 =
      Var::leaf(random_tensor(llm::Shape({4, config.d_model}), 7, -0.5f, 0.5f),
                true, "d1");
  images.deepstack = {level0, level1};
  llm::testing::weighted_sum(model.forward_with_images(ids, 1, 9, images), 9)
      .backward();
  for (const Var& leaf : {images.features, level0, level1}) {
    const Tensor grad = leaf.grad();
    LLM_CHECK(grad.defined());
    double total = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i)
      total += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(total > 0.0, "нулевой градиент");
  }

  // Уровней больше слоёв; не та форма уровня.
  llm::nn::ImageFeatures too_many = images;
  too_many.deepstack = {level0, level1, level1};
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 9, too_many));
  llm::nn::ImageFeatures wrong = images;
  wrong.deepstack = {
      Var::constant(Tensor::zeros(llm::Shape({3, config.d_model})))};
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 9, wrong));
}

LLM_TEST(Vision3, NormalisationUsesTheConfiguredMeanAndSpread) {
  VisionConfig config = tiny_vision3();
  config.image_mean = {0.5f, 0.25f, 0.75f};
  config.image_std = {0.5f, 0.125f, 0.25f};
  Tensor image = Tensor::zeros(llm::Shape({3, 8, 8}));
  for (int64_t i = 0; i < image.numel(); ++i)
    image.data()[i] = static_cast<float>(i % 256);
  VisionGrid grid;
  const Tensor patches = llm::nn::patchify_image(image, config, &grid);
  // Первый патч, значение (канал c, кадр 0, строка 0, столбец 0) лежит в
  // изображении на (c, 0, 0): индекс c * 64.
  for (int c = 0; c < 3; ++c) {
    const float raw = static_cast<float>((c * 64) % 256);
    const float want =
        (raw * (1.0f / 255.0f) - config.image_mean[c]) / config.image_std[c];
    LLM_CHECK_MSG(patches.data()[c * 8] == want, "канал " << c);
  }
  config.image_std = {0.5f, 0.0f, 0.25f};
  LLM_EXPECT_THROWS(llm::nn::patchify_image(image, config, &grid));
  config.image_std = {0.5f, 0.5f};
  LLM_EXPECT_THROWS(llm::nn::patchify_image(image, config, &grid));
}
