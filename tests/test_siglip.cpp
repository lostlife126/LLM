// Зрительная башня Gemma 3: SigLIP, проектор, двунаправленные блоки изображения
// в причинном внимании и чтение многомодального config.json и весов. Башня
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
#include "nn/model.h"
#include "nn/siglip.h"
#include "ops/nn.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::SiglipConfig;
using llm::nn::SiglipEncoder;
using llm::testing::random_tensor;

typedef std::vector<double> Vec;

SiglipConfig tiny_siglip() {
  SiglipConfig config;
  config.hidden_size = 16;
  config.intermediate_size = 24;
  config.num_layers = 2;
  config.num_heads = 2;
  config.channels = 3;
  config.image_size = 8;
  config.patch_size = 2;  // сетка 4 x 4 = 16 патчей
  config.text_hidden = 12;
  config.mm_tokens_per_image = 4;  // 2 x 2, окно усреднения 2 x 2
  return config;
}

void scatter(SiglipEncoder* encoder, uint64_t seed) {
  llm::Rng rng(seed);
  std::vector<llm::nn::VisionParameter> all = encoder->tower_parameters();
  const std::vector<llm::nn::VisionParameter> heads =
      encoder->projector_parameters();
  all.insert(all.end(), heads.begin(), heads.end());
  for (const llm::nn::VisionParameter& p : all) {
    Tensor& value = p.value->value();
    const bool is_norm = p.name.find("layer_norm") != std::string::npos ||
                         p.name.find("post_layernorm") != std::string::npos;
    const bool is_bias = p.name.find("bias") != std::string::npos;
    const bool soft = p.name.find("mm_soft_emb_norm") != std::string::npos;
    for (int64_t i = 0; i < value.numel(); ++i) {
      if (is_norm && !is_bias) {
        value.data()[i] = 1.0f + rng.normal(0.0f, 0.2f);
      } else if (is_bias) {
        value.data()[i] = rng.normal(0.0f, 0.1f);
      } else if (soft) {
        value.data()[i] = rng.normal(0.0f, 0.3f);  // (1 + вес) обязан влиять
      } else {
        value.data()[i] = rng.normal(0.0f, 0.35f);
      }
    }
  }
}

const Tensor& named(const std::vector<llm::nn::VisionParameter>& all,
                    const std::string& name) {
  for (const llm::nn::VisionParameter& p : all) {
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

// Эталон башни: всё на циклах и double.
std::vector<Vec> reference_encode(SiglipEncoder* encoder, const Tensor& patches,
                                  int64_t images) {
  const SiglipConfig& c = encoder->config();
  const std::vector<llm::nn::VisionParameter> all = encoder->tower_parameters();
  const int64_t n = c.patches();
  const int64_t e = c.hidden_size;
  const int64_t d = e / c.num_heads;
  std::vector<Vec> x(static_cast<std::size_t>(images * n),
                     Vec(static_cast<std::size_t>(c.patch_dim()), 0.0));
  for (int64_t i = 0; i < images * n; ++i)
    for (int64_t k = 0; k < c.patch_dim(); ++k)
      x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] =
          patches.data()[i * c.patch_dim() + k];
  x = matmul(x, named(all, "embeddings.patch_embedding.weight"),
             &named(all, "embeddings.patch_embedding.bias"));
  const Tensor& position = named(all, "embeddings.position_embedding.weight");
  for (int64_t i = 0; i < images * n; ++i)
    for (int64_t k = 0; k < e; ++k)
      x[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] +=
          position.data()[(i % n) * e + k];
  for (int64_t layer = 0; layer < c.num_layers; ++layer) {
    const std::string p = "encoder.layers." + std::to_string(layer) + ".";
    const std::vector<Vec> h =
        layer_norm(x, named(all, p + "layer_norm1.weight"),
                   named(all, p + "layer_norm1.bias"), c.layer_norm_eps);
    const auto proj = [&](const char* which) {
      return matmul(h, named(all, p + "self_attn." + which + "_proj.weight"),
                    &named(all, p + "self_attn." + which + "_proj.bias"));
    };
    const std::vector<Vec> q = proj("q");
    const std::vector<Vec> k = proj("k");
    const std::vector<Vec> v = proj("v");
    std::vector<Vec> attended(static_cast<std::size_t>(images * n),
                              Vec(static_cast<std::size_t>(e), 0.0));
    for (int64_t image = 0; image < images; ++image)
      for (int64_t i = 0; i < n; ++i)
        for (int64_t head = 0; head < c.num_heads; ++head) {
          std::vector<double> scores;
          double top = -1e300;
          for (int64_t j = 0; j < n; ++j) {
            double dot = 0.0;
            for (int64_t t = 0; t < d; ++t)
              dot += q[static_cast<std::size_t>(image * n + i)]
                      [static_cast<std::size_t>(head * d + t)] *
                     k[static_cast<std::size_t>(image * n + j)]
                      [static_cast<std::size_t>(head * d + t)];
            scores.push_back(dot / std::sqrt(static_cast<double>(d)));
            top = std::max(top, scores.back());
          }
          double total = 0.0;
          for (double& s : scores) {
            s = std::exp(s - top);
            total += s;
          }
          for (int64_t j = 0; j < n; ++j)
            for (int64_t t = 0; t < d; ++t)
              attended[static_cast<std::size_t>(image * n + i)]
                      [static_cast<std::size_t>(head * d + t)] +=
                  scores[static_cast<std::size_t>(j)] / total *
                  v[static_cast<std::size_t>(image * n + j)]
                   [static_cast<std::size_t>(head * d + t)];
        }
    const std::vector<Vec> out =
        matmul(attended, named(all, p + "self_attn.out_proj.weight"),
               &named(all, p + "self_attn.out_proj.bias"));
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t kk = 0; kk < x[i].size(); ++kk) x[i][kk] += out[i][kk];
    std::vector<Vec> hidden = matmul(
        layer_norm(x, named(all, p + "layer_norm2.weight"),
                   named(all, p + "layer_norm2.bias"), c.layer_norm_eps),
        named(all, p + "mlp.fc1.weight"), &named(all, p + "mlp.fc1.bias"));
    for (Vec& row : hidden)
      for (double& value : row)
        value = 0.5 * value *
                (1.0 + std::tanh(std::sqrt(2.0 / M_PI) *
                                 (value + 0.044715 * value * value * value)));
    const std::vector<Vec> back =
        matmul(hidden, named(all, p + "mlp.fc2.weight"),
               &named(all, p + "mlp.fc2.bias"));
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t kk = 0; kk < x[i].size(); ++kk) x[i][kk] += back[i][kk];
  }
  return layer_norm(x, named(all, "post_layernorm.weight"),
                    named(all, "post_layernorm.bias"), c.layer_norm_eps);
}

// Эталон проектора: окна усреднения явными циклами, RMSNorm по (1 + вес).
std::vector<Vec> reference_project(SiglipEncoder* encoder,
                                   const std::vector<Vec>& hidden,
                                   int64_t images) {
  const SiglipConfig& c = encoder->config();
  const std::vector<llm::nn::VisionParameter> heads =
      encoder->projector_parameters();
  const int64_t g = c.grid();
  const int64_t side = c.tokens_per_side();
  const int64_t k = c.pool_kernel();
  std::vector<Vec> pooled;
  for (int64_t image = 0; image < images; ++image)
    for (int64_t ty = 0; ty < side; ++ty)
      for (int64_t tx = 0; tx < side; ++tx) {
        Vec cell(static_cast<std::size_t>(c.hidden_size), 0.0);
        for (int64_t dy = 0; dy < k; ++dy)
          for (int64_t dx = 0; dx < k; ++dx)
            for (int64_t f = 0; f < c.hidden_size; ++f)
              cell[static_cast<std::size_t>(f)] +=
                  hidden[static_cast<std::size_t>(
                      image * g * g + (ty * k + dy) * g + tx * k + dx)]
                        [static_cast<std::size_t>(f)] /
                  static_cast<double>(k * k);
        pooled.push_back(cell);
      }
  const Tensor& soft = named(heads, "mm_soft_emb_norm.weight");
  for (Vec& row : pooled) {
    double mean_square = 0.0;
    for (double v : row) mean_square += v * v;
    mean_square /= static_cast<double>(row.size());
    for (std::size_t f = 0; f < row.size(); ++f)
      row[f] = row[f] / std::sqrt(mean_square + c.layer_norm_eps) *
               (1.0 + soft.data()[f]);
  }
  return matmul(pooled, named(heads, "mm_input_projection_weight"), nullptr);
}

}  // namespace

LLM_TEST(Siglip, PatchifyOrdersPatchesRowByRowAndNormalisesWithOneHalf) {
  SiglipConfig config = tiny_siglip();
  Tensor image = Tensor::zeros(llm::Shape({3, 8, 8}));
  for (int64_t c = 0; c < 3; ++c)
    for (int64_t y = 0; y < 8; ++y)
      for (int64_t x = 0; x < 8; ++x)
        image.data()[(c * 8 + y) * 8 + x] =
            static_cast<float>(c * 70 + y * 8 + x);
  const Tensor patches = llm::nn::siglip_patchify(image, config);
  LLM_CHECK_EQ(patches.dim(0), static_cast<int64_t>(16));
  LLM_CHECK_EQ(patches.dim(1), static_cast<int64_t>(12));
  for (int64_t gy = 0; gy < 4; ++gy)
    for (int64_t gx = 0; gx < 4; ++gx)
      for (int64_t c = 0; c < 3; ++c)
        for (int64_t py = 0; py < 2; ++py)
          for (int64_t px = 0; px < 2; ++px) {
            const float raw =
                static_cast<float>(c * 70 + (gy * 2 + py) * 8 + gx * 2 + px);
            const float want = (raw * (1.0f / 255.0f) - 0.5f) / 0.5f;
            const float got =
                patches.data()[(gy * 4 + gx) * 12 + (c * 2 + py) * 2 + px];
            LLM_CHECK_MSG(got == want, "патч (" << gy << ", " << gx << ")");
          }
  LLM_EXPECT_THROWS(
      llm::nn::siglip_patchify(Tensor::zeros(llm::Shape({3, 8, 12})), config));
  LLM_EXPECT_THROWS(
      llm::nn::siglip_patchify(Tensor::zeros(llm::Shape({1, 8, 8})), config));
}

LLM_TEST(Siglip, TowerAndProjectorMatchIndependentReference) {
  SiglipEncoder encoder(tiny_siglip(), 5);
  scatter(&encoder, 100);
  const int64_t images = 2;
  const Tensor patches =
      random_tensor(llm::Shape({images * 16, encoder.config().patch_dim()}),
                    101, -1.5f, 1.5f);
  const Var hidden = encoder.encode(patches, images);
  const Tensor got_hidden = hidden.value().contiguous();
  const std::vector<Vec> want_hidden =
      reference_encode(&encoder, patches, images);
  double worst = 0.0;
  double spread = 0.0;
  for (int64_t i = 0; i < got_hidden.dim(0); ++i)
    for (int64_t k = 0; k < 16; ++k) {
      const double w =
          want_hidden[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
      worst = std::max(worst, std::fabs(got_hidden.data()[i * 16 + k] - w));
      spread = std::max(spread, std::fabs(w));
    }
  LLM_CHECK_GT(spread, 0.5);
  LLM_CHECK_MSG(worst < 5e-6 * spread, "башня: расхождение " << worst);
  const Tensor got = encoder.project(hidden, images).value().contiguous();
  const std::vector<Vec> want =
      reference_project(&encoder, want_hidden, images);
  LLM_CHECK_EQ(got.dim(0), static_cast<int64_t>(images * 4));
  LLM_CHECK_EQ(got.dim(1), static_cast<int64_t>(12));
  double worst_projected = 0.0;
  double spread_projected = 0.0;
  for (int64_t i = 0; i < got.dim(0); ++i)
    for (int64_t k = 0; k < 12; ++k) {
      const double w =
          want[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
      worst_projected =
          std::max(worst_projected, std::fabs(got.data()[i * 12 + k] - w));
      spread_projected = std::max(spread_projected, std::fabs(w));
    }
  std::printf("  SigLIP: башня %.2e при размахе %.2f, проектор %.2e при %.2f\n",
              worst, spread, worst_projected, spread_projected);
  LLM_CHECK_GT(spread_projected, 0.5);
  LLM_CHECK_MSG(worst_projected < 5e-6 * spread_projected,
                "проектор: расхождение " << worst_projected);
  // forward — то же, что encode + project.
  const Tensor same = encoder.forward(patches, images).value().contiguous();
  for (int64_t i = 0; i < got.numel(); ++i)
    LLM_CHECK(same.data()[i] == got.data()[i]);
}

LLM_TEST(Siglip, ImagesDoNotSeeEachOtherAndEveryParameterGetsGradient) {
  SiglipEncoder encoder(tiny_siglip(), 6);
  scatter(&encoder, 200);
  const int64_t pd = encoder.config().patch_dim();
  const Tensor a = random_tensor(llm::Shape({16, pd}), 201, -1.5f, 1.5f);
  const Tensor b = random_tensor(llm::Shape({16, pd}), 202, -1.5f, 1.5f);
  Tensor both = Tensor::zeros(llm::Shape({32, pd}));
  std::copy(a.data(), a.data() + a.numel(), both.data());
  std::copy(b.data(), b.data() + b.numel(), both.data() + a.numel());
  const Tensor together = encoder.forward(both, 2).value().contiguous();
  const Tensor alone_a = encoder.forward(a, 1).value().contiguous();
  const Tensor alone_b = encoder.forward(b, 1).value().contiguous();
  for (int64_t i = 0; i < alone_a.numel(); ++i) {
    LLM_CHECK(together.data()[i] == alone_a.data()[i]);
    LLM_CHECK(together.data()[alone_a.numel() + i] == alone_b.data()[i]);
  }
  // Страж от пустоты: картинки на самом деле различны.
  bool differs = false;
  for (int64_t i = 0; i < alone_a.numel(); ++i)
    differs = differs || alone_a.data()[i] != alone_b.data()[i];
  LLM_CHECK(differs);

  llm::testing::weighted_sum(encoder.forward(a, 1), 3).backward();
  std::vector<llm::nn::VisionParameter> all = encoder.tower_parameters();
  const std::vector<llm::nn::VisionParameter> heads =
      encoder.projector_parameters();
  all.insert(all.end(), heads.begin(), heads.end());
  LLM_CHECK_EQ(all.size(), static_cast<std::size_t>(3 + 2 * 16 + 2 + 2));
  for (const llm::nn::VisionParameter& p : all) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double total = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i)
      total += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(total > 0.0, "градиент " << p.name << " нулевой");
  }

  // Конфигурация: сетка не делится на окно усреднения, токены не квадрат.
  SiglipConfig bad = tiny_siglip();
  bad.mm_tokens_per_image = 9;  // 3 x 3 на сетке 4 x 4
  LLM_EXPECT_THROWS(SiglipEncoder(bad, 1));
  bad = tiny_siglip();
  bad.mm_tokens_per_image = 5;
  LLM_EXPECT_THROWS(SiglipEncoder(bad, 1));
  bad = tiny_siglip();
  bad.image_size = 9;
  LLM_EXPECT_THROWS(SiglipEncoder(bad, 1));
}

LLM_TEST(SiglipMask, BlockReachMatchesBruteForceMaskWithAndWithoutWindow) {
  const int64_t batches = 2;
  const int64_t heads = 3;
  const int64_t queries = 8;
  // Группы блоков по позициям каждой строки батча (-1 — не изображение). В
  // первой строке один блок 2..4, во второй два соседних: 1..2 и 4..6 (между
  // ними обычный токен).
  const int group[2][8] = {{-1, -1, 0, 0, 0, -1, -1, -1},
                           {-1, 0, 0, -1, 1, 1, 1, -1}};
  const auto reach = std::make_shared<llm::ops::AttentionReach>();
  reach->batches = batches;
  reach->last.assign(static_cast<std::size_t>(batches * queries), 0);
  for (int64_t b = 0; b < batches; ++b)
    for (int64_t q = 0; q < queries; ++q) {
      int64_t last = q;
      if (group[b][q] >= 0)
        for (int64_t k = 0; k < queries; ++k)
          if (group[b][k] == group[b][q]) last = std::max(last, k);
      reach->last[static_cast<std::size_t>(b * queries + q)] =
          static_cast<int32_t>(last);
    }
  for (int64_t window : {0, 3}) {
    const Tensor scores =
        random_tensor(llm::Shape({batches * heads, queries, queries}),
                      300 + window, -2.0f, 2.0f);
    const float scale = 0.7f;
    const Tensor got = llm::ops::masked_softmax(scores, scale, 0, window,
                                                Tensor(), reach.get());
    int64_t bidirectional_cells = 0;
    for (int64_t m = 0; m < batches * heads; ++m) {
      const int64_t b = m / heads;
      for (int64_t q = 0; q < queries; ++q) {
        std::vector<char> allowed(static_cast<std::size_t>(queries), 0);
        for (int64_t k = 0; k < queries; ++k) {
          // Определение HF: AND(окно, OR(причинно, тот же блок)).
          const bool causal = k <= q;
          const bool block = group[b][q] >= 0 && group[b][k] == group[b][q];
          const bool in_window = window == 0 || k > q - window;
          allowed[static_cast<std::size_t>(k)] = in_window && (causal || block);
          if (allowed[static_cast<std::size_t>(k)] && k > q)
            ++bidirectional_cells;
        }
        double top = -1e300;
        for (int64_t k = 0; k < queries; ++k)
          if (allowed[static_cast<std::size_t>(k)])
            top = std::max(top,
                           static_cast<double>(
                               scores.data()[(m * queries + q) * queries + k]) *
                               scale);
        double total = 0.0;
        for (int64_t k = 0; k < queries; ++k)
          if (allowed[static_cast<std::size_t>(k)])
            total += std::exp(
                scores.data()[(m * queries + q) * queries + k] * scale - top);
        for (int64_t k = 0; k < queries; ++k) {
          const double want =
              allowed[static_cast<std::size_t>(k)]
                  ? std::exp(scores.data()[(m * queries + q) * queries + k] *
                                 scale -
                             top) /
                        total
                  : 0.0;
          LLM_CHECK_MSG(std::fabs(got.data()[(m * queries + q) * queries + k] -
                                  want) < 2e-6,
                        "окно " << window << ", матрица " << m << ", запрос "
                                << q << ", ключ " << k);
        }
      }
    }
    // Страж от пустоты: будущие ключи внутри блока на самом деле открыты.
    LLM_CHECK_GT(bidirectional_cells, 0);
  }

  // Градиент по оценкам совпадает с численным (маска входит в прямой проход).
  const std::vector<Tensor> inputs = {
      random_tensor(llm::Shape({batches * heads, queries, queries}), 310)};
  const auto fn = [&](const std::vector<Var>& v) {
    return llm::testing::weighted_sum(
        llm::autograd::masked_softmax(v[0], 0.7f, 0, 3, Var(), reach), 5);
  };
  LLM_EXPECT_GRADCHECK(fn, inputs);

  // Таблица не той длины и число элементов батча, не делящее матрицы, — отказ.
  auto wrong = std::make_shared<llm::ops::AttentionReach>(*reach);
  wrong->last.pop_back();
  const Tensor scores =
      random_tensor(llm::Shape({batches * heads, queries, queries}), 311);
  LLM_EXPECT_THROWS(
      llm::ops::masked_softmax(scores, 1.0f, 0, 0, Tensor(), wrong.get()));
  auto bad_batches = std::make_shared<llm::ops::AttentionReach>(*reach);
  bad_batches->batches = 4;  // 6 матриц на 4 элемента не делятся
  bad_batches->last.assign(static_cast<std::size_t>(4 * queries), 0);
  LLM_EXPECT_THROWS(llm::ops::masked_softmax(scores, 1.0f, 0, 0, Tensor(),
                                             bad_batches.get()));
}

namespace {

llm::nn::ModelConfig gemma_like(int64_t layers) {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 32;
  config.n_layers = layers;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 32;
  config.ffn_hidden = 24;
  config.validate();
  return config;
}

}  // namespace

LLM_TEST(SiglipModel, BidirectionalImageBlockChangesOnlyWhatItShould) {
  const int64_t seq = 10;
  const std::vector<int32_t> ids = {1, 2, 15, 15, 15, 15, 4, 5, 6, 7};
  llm::Rng rng(9);
  const auto features = [&]() {
    Tensor t = Tensor::zeros(llm::Shape({4, 32}));
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = rng.normal(0.0f, 1.0f);
    return Var::constant(t);
  };
  llm::nn::ImageFeatures causal;
  causal.positions = {2, 3, 4, 5};
  causal.features = features();
  llm::nn::ImageFeatures blocks = causal;
  blocks.bidirectional_blocks = true;
  const int64_t vocab = 16;
  const auto row_gap = [&](const Tensor& a, const Tensor& b, int64_t pos) {
    double gap = 0.0;
    for (int64_t k = 0; k < vocab; ++k)
      gap = std::max(gap,
                     static_cast<double>(std::fabs(a.data()[pos * vocab + k] -
                                                   b.data()[pos * vocab + k])));
    return gap;
  };
  const llm::autograd::NoGradGuard no_grad;

  // Один слой: внимание видит только эмбеддинги, поэтому меняются СТРОКИ
  // БЛОКА, кроме последней (она и так видит весь блок), а всё остальное —
  // до блока, его последний токен и текст после — побитово то же.
  {
    llm::nn::Model model(gemma_like(1), 51);
    const Tensor a =
        model.forward_with_images(ids, 1, seq, causal).value().contiguous();
    const Tensor b =
        model.forward_with_images(ids, 1, seq, blocks).value().contiguous();
    for (int64_t pos = 0; pos < seq; ++pos) {
      const double gap = row_gap(a, b, pos);
      if (pos >= 2 && pos <= 4) {
        LLM_CHECK_MSG(gap > 1e-5, "позиция блока " << pos << " не изменилась");
      } else {
        LLM_CHECK_MSG(gap == 0.0, "позиция " << pos << " изменилась: " << gap);
      }
    }
  }
  // Два слоя: изменённые строки блока видит и текст после него, но до блока
  // по-прежнему ничего не меняется.
  {
    llm::nn::Model model(gemma_like(2), 52);
    const Tensor a =
        model.forward_with_images(ids, 1, seq, causal).value().contiguous();
    const Tensor b =
        model.forward_with_images(ids, 1, seq, blocks).value().contiguous();
    LLM_CHECK(row_gap(a, b, 0) == 0.0 && row_gap(a, b, 1) == 0.0);
    LLM_CHECK_GT(row_gap(a, b, 7), 1e-5);
  }
  // Без признака результат прежний; с признаком, но без изображений — тоже
  // (нет блоков).
  {
    llm::nn::Model model(gemma_like(2), 53);
    const Tensor plain = model.forward(ids, 1, seq).value().contiguous();
    llm::nn::ImageFeatures none;
    none.bidirectional_blocks = true;
    none.features = Var::constant(Tensor::zeros(llm::Shape({0, 32})));
    const Tensor same =
        model.forward_with_images(ids, 1, seq, none).value().contiguous();
    for (int64_t i = 0; i < plain.numel(); ++i)
      LLM_CHECK(plain.data()[i] == same.data()[i]);
  }
}

LLM_TEST(SiglipModel,
         AdjacentImagesFormOneBlockBatchRowsAreIndependentAndCacheIsRefused) {
  llm::nn::Model model(gemma_like(1), 54);
  llm::Rng rng(10);
  const auto features = [&](int64_t rows) {
    Tensor t = Tensor::zeros(llm::Shape({rows, 32}));
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = rng.normal(0.0f, 1.0f);
    return Var::constant(t);
  };
  const llm::autograd::NoGradGuard no_grad;
  const int64_t vocab = 16;
  // Два изображения БЕЗ разделителя: позиции 1..4 подряд — один блок, поэтому
  // первое изображение видит и второе. С разделителем (позиция 3 — текст)
  // блоков два.
  {
    const std::vector<int32_t> ids = {1, 15, 15, 15, 15, 4};
    llm::nn::ImageFeatures joined;
    joined.bidirectional_blocks = true;
    joined.positions = {1, 2, 3, 4};
    joined.features = features(4);
    const Tensor one_block =
        model.forward_with_images(ids, 1, 6, joined).value().contiguous();
    const std::vector<int32_t> ids2 = {1, 15, 15, 4, 15, 15};
    llm::nn::ImageFeatures split = joined;
    split.positions = {1, 2, 4, 5};
    const Tensor two_blocks =
        model.forward_with_images(ids2, 1, 6, split).value().contiguous();
    // Позиция 1 (начало первого изображения) в первом случае видит до позиции
    // 4, во втором — только до 2: при одних и тех же строках признаков первых
    // двух токенов логиты разные.
    double gap = 0.0;
    for (int64_t k = 0; k < vocab; ++k)
      gap = std::max(gap, static_cast<double>(
                              std::fabs(one_block.data()[1 * vocab + k] -
                                        two_blocks.data()[1 * vocab + k])));
    LLM_CHECK_GT(gap, 1e-6);
  }
  // Батч из двух строк: у каждой свой блок, и строка не видит чужого. Результат
  // каждой строки равен вызову с батчем 1.
  {
    const std::vector<int32_t> row0 = {1, 15, 15, 15, 4, 5};
    const std::vector<int32_t> row1 = {1, 2, 3, 15, 15, 5};
    std::vector<int32_t> ids = row0;
    ids.insert(ids.end(), row1.begin(), row1.end());
    const Tensor f0 = features(3).value();
    const Tensor f1 = features(2).value();
    Tensor both = Tensor::zeros(llm::Shape({5, 32}));
    std::copy(f0.data(), f0.data() + f0.numel(), both.data());
    std::copy(f1.data(), f1.data() + f1.numel(), both.data() + f0.numel());
    llm::nn::ImageFeatures batched;
    batched.bidirectional_blocks = true;
    batched.positions = {1, 2, 3, 6 + 3, 6 + 4};
    batched.features = Var::constant(both);
    const Tensor together =
        model.forward_with_images(ids, 2, 6, batched).value().contiguous();
    llm::nn::ImageFeatures only0;
    only0.bidirectional_blocks = true;
    only0.positions = {1, 2, 3};
    only0.features = Var::constant(f0);
    llm::nn::ImageFeatures only1;
    only1.bidirectional_blocks = true;
    only1.positions = {3, 4};
    only1.features = Var::constant(f1);
    const Tensor a =
        model.forward_with_images(row0, 1, 6, only0).value().contiguous();
    const Tensor b =
        model.forward_with_images(row1, 1, 6, only1).value().contiguous();
    for (int64_t i = 0; i < a.numel(); ++i)
      LLM_CHECK_MSG(together.data()[i] == a.data()[i], "строка 0, " << i);
    for (int64_t i = 0; i < b.numel(); ++i)
      LLM_CHECK_MSG(together.data()[a.numel() + i] == b.data()[i],
                    "строка 1, " << i);
  }
  // Блок, упирающийся в конец входа: его последний токен — последняя позиция.
  {
    const std::vector<int32_t> ids = {1, 2, 15, 15, 15};
    llm::nn::ImageFeatures images;
    images.bidirectional_blocks = true;
    images.positions = {2, 3, 4};
    images.features = features(3);
    llm::nn::ImageFeatures causal = images;
    causal.bidirectional_blocks = false;
    const Tensor a =
        model.forward_with_images(ids, 1, 5, causal).value().contiguous();
    const Tensor b =
        model.forward_with_images(ids, 1, 5, images).value().contiguous();
    // Один слой: меняются строки блока, кроме последней (позиция 4, конец
    // входа); та и строки до блока совпадают побитово.
    for (int64_t pos = 0; pos < 5; ++pos) {
      double gap = 0.0;
      for (int64_t k = 0; k < vocab; ++k)
        gap = std::max(
            gap, static_cast<double>(std::fabs(a.data()[pos * vocab + k] -
                                               b.data()[pos * vocab + k])));
      if (pos == 2 || pos == 3) {
        LLM_CHECK_MSG(gap > 1e-6, "позиция " << pos);
      } else {
        LLM_CHECK_MSG(gap == 0.0, "позиция " << pos << ": " << gap);
      }
    }
  }
  // Блок обязан целиком лежать в вызове с нуля: смещение и непустой кэш —
  // отказ.
  {
    const std::vector<int32_t> ids = {1, 15, 15, 4};
    llm::nn::ImageFeatures images;
    images.bidirectional_blocks = true;
    images.positions = {1, 2};
    images.features = features(2);
    LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 4, images, 3));
    llm::nn::KvCache cache(model.config(), 1);
    model.forward_with_images(ids, 1, 4, images, 0,
                              &cache);  // пустой кэш можно
    LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 4, images, 4, &cache));
    // Смещение нуль, но кэш уже непуст (после первого вызова он продвинулся).
    LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 4, images, 0, &cache));
  }
}

namespace {

// Gemma 3 (текст), заданная целиком, как после парсера: тот же JSON идёт и
// как корень gemma3_text, и как text_config внутри многомодальной обёртки.
const char* kGemmaText =
    "{\"model_type\":\"gemma3_text\",\"vocab_size\":16,\"hidden_size\":32,"
    "\"intermediate_size\":24,\"num_hidden_layers\":3,"
    "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,"
    "\"hidden_activation\":\"gelu_pytorch_tanh\",\"rms_norm_eps\":1e-06,"
    "\"max_position_embeddings\":64,\"query_pre_attn_scalar\":8,"
    "\"sliding_window\":4,\"sliding_window_pattern\":3,"
    "\"tie_word_embeddings\":true,\"rope_theta\":1000000.0,"
    "\"rope_local_base_freq\":10000.0}";

const char* kSiglipJson =
    "{\"model_type\":\"siglip_vision_model\",\"hidden_size\":16,"
    "\"intermediate_size\":24,\"num_hidden_layers\":2,"
    "\"num_attention_heads\":2,\"num_channels\":3,\"image_size\":8,"
    "\"patch_size\":2,\"vision_use_head\":false,\"layer_norm_eps\":1e-06}";

std::string multimodal(const std::string& text, const std::string& vision,
                       const std::string& extra) {
  return "{\"architectures\":[\"Gemma3ForConditionalGeneration\"],"
         "\"model_type\":\"gemma3\",\"text_config\":" +
         text + ",\"vision_config\":" + vision +
         ",\"mm_tokens_per_image\":4,\"image_token_index\":15,"
         "\"boi_token_index\":13,\"eoi_token_index\":14" +
         extra + "}";
}

}  // namespace

LLM_TEST(SiglipFiles, MultimodalConfigTakesClassDefaultsForMissingTextFields) {
  using llm::serialize::HfConfig;
  const HfConfig plain =
      llm::serialize::parse_hf_config(kGemmaText, "text", 16);
  const HfConfig wrapped = llm::serialize::parse_hf_config(
      multimodal(kGemmaText, kSiglipJson, ""), "vl", 16);
  // Текст из обёртки — то же описание, что у отдельного gemma3_text.
  LLM_CHECK(wrapped.model == plain.model);
  LLM_CHECK(wrapped.vision_wrapper && wrapped.has_siglip);
  LLM_CHECK_EQ(wrapped.image_token_id, static_cast<int64_t>(15));
  LLM_CHECK_EQ(wrapped.vision_start_token_id, static_cast<int64_t>(13));
  LLM_CHECK_EQ(wrapped.vision_end_token_id, static_cast<int64_t>(14));
  const SiglipConfig& s = wrapped.siglip;
  LLM_CHECK_EQ(s.hidden_size, static_cast<int64_t>(16));
  LLM_CHECK_EQ(s.num_layers, static_cast<int64_t>(2));
  LLM_CHECK_EQ(s.image_size, static_cast<int64_t>(8));
  LLM_CHECK_EQ(s.text_hidden, static_cast<int64_t>(32));
  LLM_CHECK_EQ(s.mm_tokens_per_image, static_cast<int64_t>(4));
  LLM_CHECK_EQ(s.pool_kernel(), static_cast<int64_t>(2));
  LLM_CHECK(std::find(wrapped.ignored.begin(), wrapped.ignored.end(),
                      "vision_config.vision_use_head") !=
            wrapped.ignored.end());

  // В config.json настоящих выпусков текст перечислен частично, остальное — по
  // умолчанию Gemma3TextConfig (configuration_gemma3.py, прочитан): 4 головы KV
  // из 8, голова 256, словарь 262208, 4096 -> здесь окно 1024 из файла.
  const char* const partial_text =
      "{\"hidden_size\":2560,\"intermediate_size\":10240,"
      "\"model_type\":\"gemma3_text\",\"num_hidden_layers\":34,"
      "\"rope_scaling\":{\"factor\":8.0,\"rope_type\":\"linear\"},"
      "\"sliding_window\":1024}";
  const char* const real_vision =
      "{\"hidden_size\":1152,\"image_size\":896,\"intermediate_size\":4304,"
      "\"model_type\":\"siglip_vision_model\",\"num_attention_heads\":16,"
      "\"num_hidden_layers\":27,\"patch_size\":14,\"vision_use_head\":false}";
  const std::string real =
      "{\"architectures\":[\"Gemma3ForConditionalGeneration\"],"
      "\"boi_token_index\":255999,\"eoi_token_index\":256000,"
      "\"image_token_index\":262144,\"initializer_range\":0.02,"
      "\"mm_tokens_per_image\":256,\"model_type\":\"gemma3\","
      "\"text_config\":" +
      std::string(partial_text) + ",\"vision_config\":" + real_vision + "}";
  const HfConfig big = llm::serialize::parse_hf_config(real, "4b", 16);
  LLM_CHECK_EQ(big.model.vocab_size, static_cast<int64_t>(262208));
  LLM_CHECK_EQ(big.model.d_model, static_cast<int64_t>(2560));
  LLM_CHECK_EQ(big.model.n_layers, static_cast<int64_t>(34));
  LLM_CHECK_EQ(big.model.n_heads, static_cast<int64_t>(8));
  LLM_CHECK_EQ(big.model.n_kv_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(big.model.head_dim(), static_cast<int64_t>(256));
  LLM_CHECK_EQ(big.model.sliding_window, static_cast<int64_t>(1024));
  LLM_CHECK_EQ(big.model.sliding_window_period, static_cast<int64_t>(6));
  LLM_CHECK(big.model.rope_scaling == llm::ops::RopeScaling::kLinear);
  LLM_CHECK_EQ(big.model.rope_scaling_factor, 8.0f);
  LLM_CHECK(big.model.tie_embeddings && big.model.qk_norm);
  LLM_CHECK_EQ(big.image_token_id, static_cast<int64_t>(262144));
  LLM_CHECK_EQ(big.siglip.image_size, static_cast<int64_t>(896));
  LLM_CHECK_EQ(big.siglip.grid(), static_cast<int64_t>(64));
  LLM_CHECK_EQ(big.siglip.pool_kernel(), static_cast<int64_t>(4));
  LLM_CHECK_EQ(big.siglip.text_hidden, static_cast<int64_t>(2560));
  LLM_CHECK(big.siglip.activation == llm::nn::VisionActivation::kGeluTanh);

  // Отказы: нет text_config, незнакомое поле рядом, окно усреднения не целое,
  // активацию, которой нет.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"gemma3\",\"vision_config\":" +
          std::string(kSiglipJson) + "}",
      "x", 16));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      multimodal(kGemmaText, kSiglipJson, ",\"mystery\":1"), "x", 16));
  std::string bad = kSiglipJson;
  bad.replace(bad.find("\"image_size\":8"), 14, "\"image_size\":6");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      multimodal(kGemmaText, bad, ""), "x", 16));
  bad = kSiglipJson;
  bad.insert(bad.size() - 1, ",\"hidden_act\":\"relu6\"");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      multimodal(kGemmaText, bad, ""), "x", 16));
}

LLM_TEST(SiglipFiles, WeightsOfBothLayoutsAreReadTextAndTowerAndProjector) {
  const llm::serialize::HfConfig config = llm::serialize::parse_hf_config(
      multimodal(kGemmaText, kSiglipJson, ""), "vl", 16);
  llm::nn::Model source(config.model, 77);
  {
    std::vector<llm::nn::NamedParameter> weights = source.parameters();
    for (std::size_t i = 0; i < weights.size(); ++i) {
      if (weights[i].name.find("norm") != std::string::npos) continue;
      Tensor& t = weights[i].value->value();
      const Tensor values = random_tensor(t.shape(), 900 + i);
      for (int64_t k = 0; k < t.numel(); ++k)
        t.data()[k] = values.data()[k] * 0.5f;
    }
  }
  SiglipEncoder tower_source(config.siglip, 78);
  scatter(&tower_source, 1000);
  const std::vector<llm::serialize::NamedTensor> text =
      llm::serialize::export_hf_weights(&source);

  struct Layout {
    bool old_text;
    const char* tower;
    const char* projector;
  };
  const Layout layouts[] = {
      {false, "model.vision_tower.", "model.multi_modal_projector."},
      {false, "model.vision_tower.vision_model.",
       "model.multi_modal_projector."},
      {true, "vision_tower.vision_model.", "multi_modal_projector."},
      {true, "vision_tower.", "multi_modal_projector."}};
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8};
  const llm::autograd::NoGradGuard no_grad;
  const Tensor want = source.forward(ids, 1, 8).value().contiguous();
  const Tensor patches = random_tensor(
      llm::Shape({16, config.siglip.patch_dim()}), 1100, -1.5f, 1.5f);
  const Tensor want_features =
      tower_source.forward(patches, 1).value().contiguous();

  for (const Layout& layout : layouts) {
    std::vector<llm::serialize::NamedTensor> file;
    for (llm::serialize::NamedTensor t : text) {
      if (layout.old_text) {
        t.name = t.name.compare(0, 6, "model.") == 0
                     ? "language_model." + t.name
                     : "language_model." + t.name;
      } else if (t.name.compare(0, 6, "model.") == 0) {
        t.name = "model.language_model." + t.name.substr(6);
      }
      file.push_back(t);
    }
    const auto add = [&](const std::string& prefix,
                         const std::vector<llm::nn::VisionParameter>& list) {
      for (const llm::nn::VisionParameter& p : list) {
        const Tensor& shape_of = p.value->value();
        std::vector<int64_t> dims;
        if (p.flatten) {
          dims = {config.siglip.hidden_size, config.siglip.channels,
                  config.siglip.patch_size, config.siglip.patch_size};
        } else if (p.transpose) {
          dims = {shape_of.dim(1), shape_of.dim(0)};
        } else {
          for (int axis = 0; axis < shape_of.rank(); ++axis)
            dims.push_back(shape_of.dim(axis));
        }
        llm::serialize::NamedTensor t;
        t.name = prefix + p.name;
        t.value = Tensor::zeros(llm::Shape(dims));
        // Файл — чужая раскладка: значения кладутся из наших весов обратным
        // преобразованием, чтобы прочитанное сошлось с источником.
        if (p.flatten) {
          const int64_t patch = shape_of.dim(0);
          for (int64_t e = 0; e < shape_of.dim(1); ++e)
            for (int64_t k = 0; k < patch; ++k)
              t.value.data()[e * patch + k] =
                  shape_of.data()[k * shape_of.dim(1) + e];
        } else if (p.transpose) {
          for (int64_t i = 0; i < shape_of.dim(0); ++i)
            for (int64_t o = 0; o < shape_of.dim(1); ++o)
              t.value.data()[o * shape_of.dim(0) + i] =
                  shape_of.data()[i * shape_of.dim(1) + o];
        } else {
          std::copy(shape_of.data(), shape_of.data() + shape_of.numel(),
                    t.value.data());
        }
        file.push_back(t);
      }
    };
    add(layout.tower, tower_source.tower_parameters());
    add(layout.projector, tower_source.projector_parameters());
    // Голова пулинга, которой Gemma 3 не пользуется, в файле лежит.
    llm::serialize::NamedTensor head;
    head.name = std::string(layout.tower) + "head.probe";
    head.value = Tensor::zeros(llm::Shape({1, 1, 16}));
    file.push_back(head);

    const std::string path = "/tmp/llm_gemma3_vl.safetensors";
    llm::serialize::write_safetensors(path, file);
    const llm::serialize::SafeTensors view =
        llm::serialize::SafeTensors::load(path);

    llm::nn::Model model(config.model, 1);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(view, config, &model);
    // Текст прочитан весь; всё нетекстовое посчитано как пропущенное.
    LLM_CHECK_MSG(report.unused.empty(),
                  "не прочитано "
                      << report.unused.size() << ": "
                      << (report.unused.empty() ? "" : report.unused[0]));
    LLM_CHECK_GT(report.vision_skipped, 0);
    const Tensor got = model.forward(ids, 1, 8).value().contiguous();
    for (int64_t i = 0; i < want.numel(); ++i)
      LLM_CHECK_MSG(got.data()[i] == want.data()[i], "логит " << i);

    SiglipEncoder tower(config.siglip, 3);
    LLM_CHECK_EQ(llm::serialize::import_siglip_weights(view, &tower),
                 static_cast<int64_t>(3 + 2 * 16 + 2 + 2));
    const Tensor features = tower.forward(patches, 1).value().contiguous();
    for (int64_t i = 0; i < want_features.numel(); ++i)
      LLM_CHECK_MSG(features.data()[i] == want_features.data()[i],
                    layout.tower << ": признак " << i);
    std::remove(path.c_str());
  }

  // Файл без башни и файл без проектора — отказ.
  const std::string path = "/tmp/llm_gemma3_vl_none.safetensors";
  llm::serialize::write_safetensors(path, text);
  SiglipEncoder tower(config.siglip, 4);
  LLM_EXPECT_THROWS(llm::serialize::import_siglip_weights(
      llm::serialize::SafeTensors::load(path), &tower));
  std::remove(path.c_str());
}

LLM_TEST(SiglipModel, GemmaPipelineWithSlidingWindowLayersAndProjectedImage) {
  const llm::serialize::HfConfig config = llm::serialize::parse_hf_config(
      multimodal(kGemmaText, kSiglipJson, ""), "vl", 16);
  // Три слоя Gemma 3: два скользящих (окно 4) и один полный; блок из четырёх
  // токенов лежит в окне собственных запросов.
  llm::nn::ModelConfig one_layer = config.model;
  LLM_CHECK_EQ(one_layer.n_layers, static_cast<int64_t>(3));
  LLM_CHECK_EQ(one_layer.sliding_window, static_cast<int64_t>(4));
  llm::nn::Model model(one_layer, 91);
  SiglipEncoder tower(config.siglip, 92);
  scatter(&tower, 1200);
  const llm::autograd::NoGradGuard no_grad;
  // Две картинки подряд нельзя — одна, 4 токена после проектора. Вход: два
  // текстовых токена, граница начала, 4 заглушки, граница конца, текст.
  const std::vector<int32_t> ids = {1, 2, 13, 15, 15, 15, 15, 14, 4, 5};
  const std::vector<int32_t> positions =
      llm::nn::placeholder_positions(ids, config.image_token_id);
  LLM_CHECK(positions == std::vector<int32_t>({3, 4, 5, 6}));
  const Tensor patches = random_tensor(
      llm::Shape({16, config.siglip.patch_dim()}), 1201, -1.5f, 1.5f);
  llm::nn::ImageFeatures images;
  images.positions = positions;
  images.features = tower.forward(patches, 1);
  LLM_CHECK_EQ(images.features.shape().dim(0),
               static_cast<int64_t>(positions.size()));
  llm::nn::ImageFeatures causal = images;
  images.bidirectional_blocks = true;
  const Tensor a =
      model.forward_with_images(ids, 1, 10, causal).value().contiguous();
  const Tensor b =
      model.forward_with_images(ids, 1, 10, images).value().contiguous();
  const int64_t vocab = one_layer.vocab_size;
  for (int64_t pos = 0; pos < 10; ++pos) {
    double gap = 0.0;
    for (int64_t k = 0; k < vocab; ++k)
      gap = std::max(gap,
                     static_cast<double>(std::fabs(a.data()[pos * vocab + k] -
                                                   b.data()[pos * vocab + k])));
    // До блока ничего не меняется (причинность); блок и всё после него
    // меняются: изменённые строки видят следующие слои.
    if (pos >= 3) {
      LLM_CHECK_MSG(gap > 1e-6, "позиция " << pos);
    } else {
      LLM_CHECK_MSG(gap == 0.0, "позиция " << pos << ": " << gap);
    }
  }
}

LLM_TEST(Siglip, ProjectorAveragesWindowsEvenWhenNormalisationHidesTheScale) {
  // RMSNorm не чувствителен к общему множителю, поэтому среднее и сумма окна
  // различаются только через eps. При малых значениях (порядка корня из eps)
  // разница видна: проверка идёт на таком входе.
  SiglipEncoder encoder(tiny_siglip(), 8);
  scatter(&encoder, 400);
  const int64_t images = 2;
  Tensor hidden =
      random_tensor(llm::Shape({images * 16, 16}), 401, -1.0f, 1.0f);
  for (int64_t i = 0; i < hidden.numel(); ++i) hidden.data()[i] *= 1e-3f;
  const Tensor got =
      encoder.project(Var::constant(hidden), images).value().contiguous();
  std::vector<Vec> rows;
  for (int64_t i = 0; i < hidden.dim(0); ++i) {
    Vec row(16);
    for (int64_t k = 0; k < 16; ++k)
      row[static_cast<std::size_t>(k)] = hidden.data()[i * 16 + k];
    rows.push_back(row);
  }
  const std::vector<Vec> want = reference_project(&encoder, rows, images);
  double worst = 0.0;
  double spread = 0.0;
  for (int64_t i = 0; i < got.dim(0); ++i)
    for (int64_t k = 0; k < 12; ++k) {
      const double w =
          want[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
      worst = std::max(worst, std::fabs(got.data()[i * 12 + k] - w));
      spread = std::max(spread, std::fabs(w));
    }
  LLM_CHECK_GT(spread, 0.1);
  LLM_CHECK_MSG(worst < 5e-6 * spread, "расхождение " << worst);
}
