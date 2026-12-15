// T5Gemma 2: энкодер-декодер Gemma 3 со слитым вниманием. Config, слитое
// внимание против цикла на double, окно энкодера, строка eoi, кэш декодера,
// чтение файла.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "nn/siglip.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::Attention;
using llm::nn::CrossMemory;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::nn::SiglipEncoder;
using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::serialize::SafeTensors;

void scatter(std::vector<llm::nn::NamedParameter> all, uint32_t seed) {
  uint32_t state = seed;
  for (std::size_t i = 0; i < all.size(); ++i) {
    Tensor& value = all[i].value->value();
    for (int64_t j = 0; j < value.numel(); ++j) {
      state = state * 1664525u + 1013904223u;
      value.data()[j] =
          (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.8f;
    }
  }
}

const Tensor& named(const std::vector<llm::nn::NamedParameter>& all,
                    const std::string& name) {
  for (const llm::nn::NamedParameter& p : all)
    if (p.name == name) return p.value->value();
  LLM_CHECK_MSG(false, "нет параметра " << name);
  static Tensor none;
  return none;
}

std::string encoder_text(int window) {
  return "{\"hidden_size\": 16, \"intermediate_size\": 24, "
         "\"num_hidden_layers\": 2, \"num_attention_heads\": 2, "
         "\"num_key_value_heads\": 1, \"head_dim\": 8, \"vocab_size\": 31, "
         "\"query_pre_attn_scalar\": 8, \"sliding_window_pattern\": 2, "
         "\"attn_logit_softcapping\": 50.0, \"sliding_window\": " +
         std::to_string(window) + "}";
}

const char* kVision =
    "{\"hidden_size\": 16, \"intermediate_size\": 24, \"num_hidden_layers\": "
    "2, \"num_attention_heads\": 2, \"image_size\": 8, \"patch_size\": 2}";

const char* kDecoder =
    "{\"hidden_size\": 16, \"intermediate_size\": 40, \"num_hidden_layers\": "
    "2, \"num_attention_heads\": 4, \"num_key_value_heads\": 2, \"head_dim\": "
    "8, \"vocab_size\": 31, \"query_pre_attn_scalar\": 8, "
    "\"sliding_window_pattern\": 2, \"sliding_window\": 3, "
    "\"final_logit_softcapping\": 20.0, \"attn_logit_softcapping\": 30.0, "
    "\"model_type\": \"t5gemma2_decoder\"}";

std::string t5gemma2(int window, const std::string& decoder,
                     const std::string& extra) {
  return "{\"architectures\": [\"T5Gemma2ForConditionalGeneration\"], "
         "\"model_type\": \"t5gemma2\", \"is_encoder_decoder\": true, "
         "\"image_token_index\": 29, \"encoder\": {\"model_type\": "
         "\"t5gemma2_encoder\", \"text_config\": " +
         encoder_text(window) + ", \"vision_config\": " + kVision +
         ", \"mm_tokens_per_image\": 4, \"boi_token_index\": 27, "
         "\"eoi_token_index\": 28}, \"decoder\": " +
         decoder + extra + "}";
}

HfConfig read_config(int window = 4) {
  return llm::serialize::parse_hf_config(t5gemma2(window, kDecoder, ""), "t5g2",
                                         32);
}

// Эталон: как строка Gemma 3 с rotate по парам (2p, 2p + 1) нашей раскладки.
void rotate(double* v, int64_t head_dim, double theta, int64_t position) {
  for (int64_t p = 0; p < head_dim / 2; ++p) {
    const double angle = static_cast<double>(position) *
                         std::pow(theta, -2.0 * static_cast<double>(p) /
                                             static_cast<double>(head_dim));
    const double a = v[2 * p];
    const double b = v[2 * p + 1];
    v[2 * p] = a * std::cos(angle) - b * std::sin(angle);
    v[2 * p + 1] = a * std::sin(angle) + b * std::cos(angle);
  }
}

std::vector<double> project(const Tensor& w, const std::vector<double>& x) {
  // w — (вход, выход), как у наших Linear.
  const Tensor c = w.contiguous();
  std::vector<double> y(static_cast<std::size_t>(c.dim(1)), 0.0);
  for (int64_t i = 0; i < c.dim(0); ++i)
    for (int64_t o = 0; o < c.dim(1); ++o)
      y[static_cast<std::size_t>(o)] +=
          x[static_cast<std::size_t>(i)] * c.data()[i * c.dim(1) + o];
  return y;
}

// RMSNorm головы с весом (1 + w): так у Gemma, у них и у нас.
void head_norm(double* v, int64_t d, const Tensor& weight, double eps) {
  double mean = 0.0;
  for (int64_t i = 0; i < d; ++i) mean += v[i] * v[i];
  mean /= static_cast<double>(d);
  const double inv = 1.0 / std::sqrt(mean + eps);
  const Tensor w = weight.contiguous();
  for (int64_t i = 0; i < d; ++i)
    v[i] = v[i] * inv * (1.0 + static_cast<double>(w.data()[i]));
}

}  // namespace

LLM_TEST(T5Gemma2, ConfigGivesAsymmetricEncoderAndMergedDecoder) {
  const HfConfig read = read_config(4);
  LLM_CHECK(read.t5gemma2 && !read.t5gemma);
  const ModelConfig& enc = read.encoder_model;
  const ModelConfig& dec = read.model;
  LLM_CHECK(enc.bidirectional_attention && enc.sandwich_norm && enc.qk_norm);
  // Окно W = 4: позади (W + 1) // 2 = 2 ключа вместе с собой, впереди W // 2 =
  // 2, то есть на один дальше, чем позади, — отсюда правая добавка.
  LLM_CHECK_EQ(enc.sliding_window, static_cast<int64_t>(2));
  LLM_CHECK(enc.bidirectional_extra_right);
  LLM_CHECK_EQ(enc.sliding_window_period, static_cast<int64_t>(2));
  // Предел логитов внимания у них читается, но не применяется.
  LLM_CHECK_EQ(enc.attn_logit_softcap, 0.0f);
  LLM_CHECK_EQ(dec.attn_logit_softcap, 0.0f);
  LLM_CHECK_EQ(enc.eoi_token, static_cast<int64_t>(28));
  LLM_CHECK_EQ(dec.eoi_token, static_cast<int64_t>(28));
  LLM_CHECK(enc.tie_embeddings && dec.tie_embeddings);
  LLM_CHECK(dec.cross_merged && dec.cross_attention());
  LLM_CHECK(!dec.cross_separate() && !dec.bidirectional_attention);
  LLM_CHECK_EQ(dec.cross_attention_width, static_cast<int64_t>(16));
  LLM_CHECK_EQ(dec.sliding_window, static_cast<int64_t>(3));
  LLM_CHECK_EQ(dec.final_logit_softcap, 20.0f);
  LLM_CHECK(read.has_siglip);
  LLM_CHECK_EQ(read.image_token_id, static_cast<int64_t>(29));
  LLM_CHECK_EQ(read.vision_start_token_id, static_cast<int64_t>(27));
  LLM_CHECK_EQ(read.vision_end_token_id, static_cast<int64_t>(28));
  LLM_CHECK_EQ(read.siglip.mm_tokens_per_image, static_cast<int64_t>(4));
  LLM_CHECK_EQ(read.siglip.text_hidden, static_cast<int64_t>(16));
  LLM_CHECK_EQ(read.siglip.hidden_size, static_cast<int64_t>(16));

  // Нечётное окно: радиус одинаков в обе стороны, добавки нет.
  const HfConfig odd = read_config(5);
  LLM_CHECK_EQ(odd.encoder_model.sliding_window, static_cast<int64_t>(3));
  LLM_CHECK(!odd.encoder_model.bidirectional_extra_right);

  // Умолчания T5Gemma2TextConfig и конфига энкодера.
  const HfConfig bare = llm::serialize::parse_hf_config(
      "{\"model_type\": \"t5gemma2\"}", "t5g2", 32);
  LLM_CHECK_EQ(bare.encoder_model.d_model, static_cast<int64_t>(2304));
  LLM_CHECK_EQ(bare.model.vocab_size, static_cast<int64_t>(262208));
  LLM_CHECK_EQ(bare.encoder_model.sliding_window, static_cast<int64_t>(2048));
  LLM_CHECK(bare.encoder_model.bidirectional_extra_right);
  LLM_CHECK_EQ(bare.model.sliding_window, static_cast<int64_t>(4096));
  LLM_CHECK_EQ(bare.model.final_logit_softcap, 0.0f);
  LLM_CHECK_EQ(bare.model.eoi_token, static_cast<int64_t>(256000));
  LLM_CHECK_EQ(bare.image_token_id, static_cast<int64_t>(256001));
  LLM_CHECK(!bare.has_siglip);
  LLM_CHECK_EQ(bare.vision_start_token_id, static_cast<int64_t>(255999));
  LLM_CHECK_EQ(bare.vision_end_token_id, static_cast<int64_t>(256000));
  // mm_tokens_per_image по умолчанию 256: кадр 896 при патче 14 — сетка 64 x
  // 64, усреднение окнами 4 x 4 даёт 16 x 16 токенов.
  const HfConfig seen = llm::serialize::parse_hf_config(
      "{\"model_type\": \"t5gemma2\", \"encoder\": {\"vision_config\": "
      "{\"image_size\": 896, \"patch_size\": 14, \"hidden_size\": 16, "
      "\"num_attention_heads\": 2}}}",
      "t5g2", 32);
  LLM_CHECK(seen.has_siglip);
  LLM_CHECK_EQ(seen.siglip.mm_tokens_per_image, static_cast<int64_t>(256));

  // Внешняя связь с головой.
  const HfConfig untied = llm::serialize::parse_hf_config(
      t5gemma2(4, kDecoder, ", \"tie_word_embeddings\": false"), "t5g2", 32);
  LLM_CHECK(!untied.tie_embeddings && !untied.model.tie_embeddings);

  // Отказы.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      t5gemma2(4, kDecoder, ", \"mystery\": 1"), "t5g2", 32));
  std::string not_ed = t5gemma2(4, kDecoder, "");
  not_ed.replace(not_ed.find("\"is_encoder_decoder\": true"), 26,
                 "\"is_encoder_decoder\": false");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(not_ed, "t5g2", 32));
  std::string wide = kDecoder;
  wide.replace(wide.find("\"hidden_size\": 16"), 17, "\"hidden_size\": 24");
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(t5gemma2(4, wide, ""), "t5g2", 32));
  std::string vocab = kDecoder;
  vocab.replace(vocab.find("\"vocab_size\": 31"), 16, "\"vocab_size\": 32");
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config(t5gemma2(4, vocab, ""), "t5g2", 32));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\": \"t5gemma2\", \"encoder\": {\"mystery\": 1}}", "t5g2",
      32));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\": \"t5gemma2\", \"decoder\": 5}", "t5g2", 32));
}

LLM_TEST(T5Gemma2, MergedAttentionMatchesLoopReference) {
  const HfConfig read = read_config(4);
  const ModelConfig& config = read.model;
  llm::Rng rng(11);
  Attention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  scatter(params, 77);
  const int64_t batch = 2;
  const int64_t seq = 7;
  const int64_t length = 5;
  const int64_t d_model = 16;
  const Tensor x = llm::testing::random_tensor(
      llm::Shape({batch, seq, d_model}), 21, -1.0f, 1.0f);
  const Tensor mem = llm::testing::random_tensor(
      llm::Shape({batch, length, d_model}), 22, -1.0f, 1.0f);

  const int64_t heads = 4;
  const int64_t kv_heads = 2;
  const int64_t hd = 8;
  const double scale = 1.0 / std::sqrt(8.0);
  const double eps = static_cast<double>(config.norm_eps);
  const Tensor& wq = named(params, "attn.query.weight");
  const Tensor& wk = named(params, "attn.key.weight");
  const Tensor& wv = named(params, "attn.value.weight");
  const Tensor& wo = named(params, "attn.output.weight");
  const Tensor& nq = named(params, "attn.query_norm");
  const Tensor& nk = named(params, "attn.key_norm");

  // Слой 0 — с окном 3 и локальным основанием 10000, слой 1 — полный с
  // основанием 10^6 (умолчания конфига T5Gemma2: период 2).
  const int64_t windows[2] = {3, 0};
  const double thetas[2] = {10000.0, 1000000.0};
  double worst = 0.0;
  double scale_out = 0.0;
  for (int layer_index = 0; layer_index < 2; ++layer_index) {
    CrossMemory memory;
    memory.states = Var::constant(mem);
    const llm::autograd::NoGradGuard no_grad;
    const Tensor got =
        layer
            .forward(Var::constant(x), 0, nullptr, layer_index, nullptr,
                     nullptr, nullptr, nullptr, nullptr, &memory)
            .value()
            .contiguous();
    for (int64_t b = 0; b < batch; ++b) {
      const auto row = [&](const Tensor& t, int64_t i, int64_t width) {
        std::vector<double> r(static_cast<std::size_t>(width));
        for (int64_t c = 0; c < width; ++c)
          r[static_cast<std::size_t>(c)] =
              t.contiguous().data()[(b * t.dim(1) + i) * width + c];
        return r;
      };
      std::vector<std::vector<double>> q(seq), k(seq), v(seq);
      for (int64_t t = 0; t < seq; ++t) {
        const std::vector<double> in = row(x, t, d_model);
        q[t] = project(wq, in);
        k[t] = project(wk, in);
        v[t] = project(wv, in);
        for (int64_t h = 0; h < heads; ++h) {
          head_norm(&q[t][h * hd], hd, nq, eps);
          rotate(&q[t][h * hd], hd, thetas[layer_index], t);
        }
        for (int64_t h = 0; h < kv_heads; ++h) {
          head_norm(&k[t][h * hd], hd, nk, eps);
          rotate(&k[t][h * hd], hd, thetas[layer_index], t);
        }
      }
      // Память: ключи нормируются, но без поворота; значения как есть.
      std::vector<std::vector<double>> mk(length), mv(length);
      for (int64_t j = 0; j < length; ++j) {
        const std::vector<double> in = row(mem, j, d_model);
        mk[j] = project(wk, in);
        mv[j] = project(wv, in);
        for (int64_t h = 0; h < kv_heads; ++h)
          head_norm(&mk[j][h * hd], hd, nk, eps);
      }
      for (int64_t i = 0; i < seq; ++i) {
        std::vector<double> concat(heads * hd, 0.0);
        for (int64_t h = 0; h < heads; ++h) {
          const int64_t g = h / (heads / kv_heads);
          std::vector<double> score;
          std::vector<const double*> value;
          for (int64_t j = 0; j <= i; ++j) {
            if (windows[layer_index] > 0 && i - j >= windows[layer_index])
              continue;
            double dot = 0.0;
            for (int64_t d = 0; d < hd; ++d)
              dot += q[i][h * hd + d] * k[j][g * hd + d];
            score.push_back(dot * scale);
            value.push_back(&v[j][g * hd]);
          }
          for (int64_t j = 0; j < length; ++j) {
            double dot = 0.0;
            for (int64_t d = 0; d < hd; ++d)
              dot += q[i][h * hd + d] * mk[j][g * hd + d];
            score.push_back(dot * scale);
            value.push_back(&mv[j][g * hd]);
          }
          double top = score[0];
          for (double s : score) top = std::max(top, s);
          double sum = 0.0;
          for (double& s : score) {
            s = std::exp(s - top);
            sum += s;
          }
          for (std::size_t j = 0; j < score.size(); ++j)
            for (int64_t d = 0; d < hd; ++d)
              concat[h * hd + d] += score[j] / sum * value[j][d];
        }
        const std::vector<double> y = project(wo, concat);
        for (int64_t c = 0; c < d_model; ++c) {
          const double want = y[static_cast<std::size_t>(c)];
          const double have = got.data()[(b * seq + i) * d_model + c];
          worst = std::max(worst, std::fabs(have - want));
          scale_out = std::max(scale_out, std::fabs(want));
        }
      }
    }
  }
  std::fprintf(stderr,
               "  T5Gemma2: слитое внимание против цикла %.3e (из %.3f)\n",
               worst, scale_out);
  LLM_CHECK_GT(scale_out, 0.05);
  LLM_CHECK_MSG(worst < 4e-6, "расходится на " << worst);

  // Страж пустоты: окно слоя 0 действительно режет (запрос 6 при окне 3 не
  // видит ключ 0), и память влияет на результат.
  CrossMemory other;
  Tensor changed = mem.contiguous();
  Tensor copy = Tensor::zeros(changed.shape());
  for (int64_t i = 0; i < changed.numel(); ++i)
    copy.data()[i] = changed.data()[i];
  copy.data()[(0 * length + 2) * d_model + 3] += 0.7f;
  other.states = Var::constant(copy);
  CrossMemory base;
  base.states = Var::constant(mem);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor a = layer
                       .forward(Var::constant(x), 0, nullptr, 1, nullptr,
                                nullptr, nullptr, nullptr, nullptr, &base)
                       .value()
                       .contiguous();
  const Tensor c = layer
                       .forward(Var::constant(x), 0, nullptr, 1, nullptr,
                                nullptr, nullptr, nullptr, nullptr, &other)
                       .value()
                       .contiguous();
  double gap = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i)
    gap = std::max(gap,
                   static_cast<double>(std::fabs(a.data()[i] - c.data()[i])));
  LLM_CHECK_GT(gap, 1e-4);
}

LLM_TEST(T5Gemma2, EncoderWindowIsAsymmetricLikeTheirMask) {
  // Видимость в слое энкодера, снятая возмущением входа: токен j влияет на
  // выход позиции q ровно тогда, когда sliding_window_mask_function(W,
  // is_causal=False) его пропускает: dist = q - j; (dist >= 0 && dist < (W +
  // 1) / 2) || (dist < 0 && -dist < W / 2 + 1). Условие выписано здесь заново.
  for (int window = 2; window <= 5; ++window) {
    // Один оконный слой: схема с периодом выражает только «каждый period-й
    // слой полный», поэтому из прочитанного конфига слой собирается руками.
    ModelConfig one = read_config(window).encoder_model;
    one.n_layers = 1;
    one.sliding_window_period = 0;
    one.full_attention_layers = 0;
    one.validate();
    Model encoder(one, 5);
    scatter(encoder.parameters(), 300 + static_cast<uint32_t>(window));
    const int64_t seq = 9;
    const std::vector<int32_t> ids = {3, 9, 4, 12, 7, 1, 15, 6, 10};
    const llm::autograd::NoGradGuard no_grad;
    const Tensor base = encoder.hidden_states(ids, 1, seq).value().contiguous();
    int64_t seen = 0;
    int64_t hidden = 0;
    for (int64_t j = 0; j < seq; ++j) {
      std::vector<int32_t> moved = ids;
      moved[static_cast<std::size_t>(j)] =
          (moved[static_cast<std::size_t>(j)] + 7) % 27;
      const Tensor now =
          encoder.hidden_states(moved, 1, seq).value().contiguous();
      for (int64_t q = 0; q < seq; ++q) {
        const int64_t dist = q - j;
        const bool visible = (dist >= 0 && dist < (window + 1) / 2) ||
                             (dist < 0 && -dist < window / 2 + 1);
        bool differs = false;
        for (int64_t c = 0; c < 16; ++c)
          if (base.data()[q * 16 + c] != now.data()[q * 16 + c]) differs = true;
        LLM_CHECK_MSG(differs == visible,
                      "W=" << window << " запрос " << q << " токен " << j
                           << (visible ? ": виден, а не влияет"
                                       : ": не виден, а влияет"));
        (visible ? seen : hidden) += 1;
      }
    }
    // Страж: оба случая встретились.
    LLM_CHECK_GT(seen, 0);
    LLM_CHECK_GT(hidden, 0);
  }
}

LLM_TEST(T5Gemma2, EoiRowIsLearnedVectorWithoutScale) {
  const HfConfig read = read_config(4);
  Model model(read.model, 7);
  scatter(model.parameters(), 91);
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  const Tensor table = named(params, "token_embedding").contiguous();
  const Tensor eoi = named(params, "eoi_embedding").contiguous();
  LLM_CHECK_EQ(eoi.numel(), static_cast<int64_t>(16));
  const std::vector<int32_t> ids = {3, 28, 9, 28, 4};
  {
    const llm::autograd::NoGradGuard no_grad;
    const Tensor rows = model.embed(ids, 1, 5).value().contiguous();
    for (int64_t t = 0; t < 5; ++t)
      for (int64_t c = 0; c < 16; ++c) {
        const float want =
            ids[static_cast<std::size_t>(t)] == 28
                ? eoi.data()[c]
                : table.data()[ids[static_cast<std::size_t>(t)] * 16 + c] *
                      4.0f;
        LLM_CHECK_MSG(rows.data()[t * 16 + c] == want,
                      "позиция " << t << " канал " << c);
      }
  }
  // Градиент: строка таблицы токена eoi не получает ничего, вектор eoi — сумму
  // по двум позициям; без токена eoi вектор градиента не получает.
  llm::testing::weighted_sum(model.embed(ids, 1, 5), 4).backward();
  const auto grad_of = [&](const std::string& name) {
    for (const llm::nn::NamedParameter& p : params)
      if (p.name == name) return p.value->grad();
    return Tensor();
  };
  const Tensor grad_eoi = grad_of("eoi_embedding");
  LLM_CHECK(grad_eoi.defined());
  double total = 0.0;
  for (int64_t c = 0; c < 16; ++c) total += std::fabs(grad_eoi.data()[c]);
  LLM_CHECK_GT(total, 0.0);
  const Tensor grad_table = grad_of("token_embedding").contiguous();
  for (int64_t c = 0; c < 16; ++c)
    LLM_CHECK_MSG(grad_table.data()[28 * 16 + c] == 0.0f,
                  "строка eoi таблицы получила градиент");
  double other_rows = 0.0;
  for (int64_t c = 0; c < 16; ++c)
    other_rows += std::fabs(grad_table.data()[3 * 16 + c]);
  LLM_CHECK_GT(other_rows, 0.0);

  // Токен с номером 0 — тоже настоящий eoi, а не «нет такого».
  {
    ModelConfig zero = read.model;
    zero.eoi_token = 0;
    zero.validate();
    Model zero_model(zero, 7);
    scatter(zero_model.parameters(), 92);
    const std::vector<llm::nn::NamedParameter> zp = zero_model.parameters();
    const llm::autograd::NoGradGuard no_grad;
    const Tensor row = zero_model.embed({0, 5}, 1, 2).value().contiguous();
    const Tensor vector = named(zp, "eoi_embedding").contiguous();
    for (int64_t c = 0; c < 16; ++c)
      LLM_CHECK(row.data()[c] == vector.data()[c]);
  }

  // Без токена eoi строки таблицы идут как есть.
  const std::vector<int32_t> plain = {3, 9, 4};
  const llm::autograd::NoGradGuard no_grad;
  const Tensor rows = model.embed(plain, 1, 3).value().contiguous();
  for (int64_t t = 0; t < 3; ++t)
    for (int64_t c = 0; c < 16; ++c)
      LLM_CHECK(rows.data()[t * 16 + c] ==
                table.data()[plain[static_cast<std::size_t>(t)] * 16 + c] *
                    4.0f);
}

LLM_TEST(T5Gemma2, DecoderStepsWithCachesAndGradientsReachMemoryAndEoi) {
  const HfConfig read = read_config(4);
  Model decoder(read.model, 3);
  scatter(decoder.parameters(), 51);
  Model encoder(read.encoder_model, 4);
  scatter(encoder.parameters(), 52);
  const std::vector<int32_t> source = {3, 9, 4, 28, 7, 1};
  const std::vector<int32_t> target = {2, 5, 28, 6, 11, 8};
  const int64_t seq = 6;
  const int64_t vocab = 31;

  // Слитое внимание — без отдельных перекрёстных параметров; eoi — один
  // лишний вектор. Подсчёт параметров сходится с настоящим.
  int64_t total = 0;
  bool has_eoi = false;
  for (const llm::nn::NamedParameter& p : decoder.parameters()) {
    LLM_CHECK_MSG(p.name.find("cross") == std::string::npos, p.name);
    total += p.value->value().numel();
    has_eoi = has_eoi || p.name == "eoi_embedding";
  }
  LLM_CHECK(has_eoi);
  LLM_CHECK_EQ(total, read.model.parameter_count());

  {
    const llm::autograd::NoGradGuard no_grad;
    CrossMemory memory;
    memory.states = encoder.hidden_states(source, 1, 6);
    const Tensor full = decoder
                            .forward(target, 1, seq, 0, nullptr, nullptr,
                                     nullptr, nullptr, &memory)
                            .value()
                            .contiguous();
    // Память меняет результат.
    std::vector<int32_t> other_source = source;
    other_source[5] = 20;
    CrossMemory other;
    other.states = encoder.hidden_states(other_source, 1, 6);
    const Tensor changed = decoder
                               .forward(target, 1, seq, 0, nullptr, nullptr,
                                        nullptr, nullptr, &other)
                               .value()
                               .contiguous();
    float gap = 0.0f;
    for (int64_t i = 0; i < full.numel(); ++i)
      gap = std::max(gap, std::fabs(full.data()[i] - changed.data()[i]));
    LLM_CHECK_GT(gap, 1e-5f);
    // Память нужна, и только слитой модели.
    LLM_EXPECT_THROWS(decoder.forward(target, 1, seq));
    LLM_EXPECT_THROWS(encoder.forward(source, 1, 6, 0, nullptr, nullptr,
                                      nullptr, nullptr, &memory));

    // По шагам: КВ-кэш самих ключей и кэш ключей памяти. Окно слоя 0 (3) уже
    // короче шести позиций, то есть кэш обязан резать окно, а не только
    // накапливать.
    llm::nn::KvCache cache(read.model, 1);
    CrossMemory stepping;
    stepping.states = memory.states;
    float worst = 0.0f;
    for (int64_t step = 0; step < seq; ++step) {
      const std::vector<int32_t> one(target.begin() + step,
                                     target.begin() + step + 1);
      const Tensor row = decoder
                             .forward(one, 1, 1, step, &cache, nullptr, nullptr,
                                      nullptr, &stepping)
                             .value()
                             .contiguous();
      for (int64_t k = 0; k < vocab; ++k)
        worst = std::max(
            worst, std::fabs(row.data()[k] - full.data()[step * vocab + k]));
    }
    std::fprintf(stderr, "  T5Gemma2: шаги против полного прохода %.3e\n",
                 worst);
    LLM_CHECK_MSG(worst < 2e-5f, "расходится на " << worst);
    LLM_CHECK_EQ(stepping.cache.size(), static_cast<std::size_t>(2));
    LLM_CHECK(stepping.cache[0].defined && stepping.cache[1].defined);
    // Кэш памяти — ключи (batch, kv, длина, голова).
    LLM_CHECK_EQ(stepping.cache[0].keys.shape().dim(2),
                 static_cast<int64_t>(6));
    // Кэш действительно читается: подмена ключей слоя 0 меняет выход, а
    // нетронутый кэш даёт прежний.
    const std::vector<int32_t> first(target.begin(), target.begin() + 1);
    const auto step_with = [&](const CrossMemory& source_cache) {
      CrossMemory copy;
      copy.states = memory.states;
      copy.cache = source_cache.cache;
      llm::nn::KvCache fresh(read.model, 1);
      return decoder
          .forward(first, 1, 1, 0, &fresh, nullptr, nullptr, nullptr, &copy)
          .value()
          .contiguous();
    };
    const Tensor kept = step_with(stepping);
    CrossMemory poisoned = stepping;
    poisoned.cache[0].keys =
        Var::constant(Tensor::zeros(stepping.cache[0].keys.shape()));
    const Tensor broken = step_with(poisoned);
    float kept_gap = 0.0f;
    float poisoned_gap = 0.0f;
    for (int64_t k = 0; k < vocab; ++k) {
      kept_gap = std::max(kept_gap, std::fabs(kept.data()[k] - full.data()[k]));
      poisoned_gap =
          std::max(poisoned_gap, std::fabs(broken.data()[k] - full.data()[k]));
    }
    LLM_CHECK_MSG(kept_gap < 2e-5f, "кэш памяти испортил выход " << kept_gap);
    LLM_CHECK_GT(poisoned_gap, 1e-4f);
    // С включённой лентой кэш памяти не заполняется.
  }
  CrossMemory taped;
  taped.states = encoder.hidden_states(source, 1, 6);
  llm::testing::weighted_sum(decoder.forward(target, 1, seq, 0, nullptr,
                                             nullptr, nullptr, nullptr, &taped),
                             3)
      .backward();
  LLM_CHECK(taped.cache.empty());
  for (const llm::nn::NamedParameter& p : decoder.parameters()) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double sum = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i) sum += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(sum > 0.0, "градиент " << p.name << " нулевой");
  }
  double encoder_total = 0.0;
  for (const llm::nn::NamedParameter& p : encoder.parameters()) {
    const Tensor grad = p.value->grad();
    if (!grad.defined()) continue;
    for (int64_t i = 0; i < grad.numel(); ++i)
      encoder_total += std::fabs(grad.data()[i]);
  }
  LLM_CHECK_GT(encoder_total, 0.0);
}

LLM_TEST(T5Gemma2, EncoderTakesImageRowsAndRefusesBlocksAndPrefix) {
  const HfConfig read = read_config(4);
  Model encoder(read.encoder_model, 6);
  scatter(encoder.parameters(), 61);
  const std::vector<int32_t> ids = {27, 29, 29, 29, 29, 28, 3, 9};
  llm::nn::ImageFeatures images;
  images.positions = {1, 2, 3, 4};
  images.features = Var::constant(
      llm::testing::random_tensor(llm::Shape({4, 16}), 63, -1.0f, 1.0f));
  const llm::autograd::NoGradGuard no_grad;
  const Tensor with = encoder
                          .hidden_states(ids, 1, 8, 0, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, &images)
                          .value()
                          .contiguous();
  // Заглушка подменена: id под ней значения не имеет.
  std::vector<int32_t> other = ids;
  for (int i = 1; i <= 4; ++i) other[static_cast<std::size_t>(i)] = 5;
  const Tensor same = encoder
                          .hidden_states(other, 1, 8, 0, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, &images)
                          .value()
                          .contiguous();
  for (int64_t i = 0; i < with.numel(); ++i)
    LLM_CHECK_MSG(with.data()[i] == same.data()[i], i);
  // А без изображения выход другой, и признаки действительно ложатся на строки.
  const Tensor without = encoder.hidden_states(ids, 1, 8).value().contiguous();
  float gap = 0.0f;
  for (int64_t i = 0; i < with.numel(); ++i)
    gap = std::max(gap, std::fabs(with.data()[i] - without.data()[i]));
  LLM_CHECK_GT(gap, 1e-3f);
  // Видимость и без блоков полная: нужные тут блоки и префикс лишние.
  llm::nn::ImageFeatures blocks = images;
  blocks.bidirectional_blocks = true;
  LLM_EXPECT_THROWS(encoder.hidden_states(ids, 1, 8, 0, nullptr, nullptr,
                                          nullptr, nullptr, nullptr, &blocks));
  llm::nn::ImageFeatures prefix = images;
  prefix.prefix_lengths = {5};
  LLM_EXPECT_THROWS(encoder.hidden_states(ids, 1, 8, 0, nullptr, nullptr,
                                          nullptr, nullptr, nullptr, &prefix));
}

LLM_TEST(T5Gemma2, ConfigIdentityCheckpointAndValidation) {
  const HfConfig read = read_config(4);
  const ModelConfig& dec = read.model;
  LLM_CHECK(dec.to_string().find("merged") != std::string::npos);
  LLM_CHECK(dec.to_string().find("eoi=28") != std::string::npos);
  LLM_CHECK(read.encoder_model.to_string().find("right+1") !=
            std::string::npos);
  ModelConfig changed = dec;
  changed.cross_merged = false;
  LLM_CHECK(changed != dec);
  changed = dec;
  changed.eoi_token = 27;
  LLM_CHECK(changed != dec);
  changed = read.encoder_model;
  changed.bidirectional_extra_right = false;
  LLM_CHECK(changed != read.encoder_model);

  // Чекпоинт хранит все три поля и eoi_embedding.
  const std::string path = "/tmp/llm_t5gemma2.llmw";
  Model model(dec, 5);
  scatter(model.parameters(), 8);
  llm::serialize::save_checkpoint(path, &model, 1);
  LLM_CHECK(llm::serialize::read_config(path) == dec);
  Model restored(dec, 9);
  llm::serialize::load_checkpoint(path, &restored);
  const std::vector<int32_t> ids = {2, 28, 5};
  CrossMemory m;
  m.states = Var::constant(
      llm::testing::random_tensor(llm::Shape({1, 3, 16}), 4, -1.0f, 1.0f));
  {
    const llm::autograd::NoGradGuard no_grad;
    const Tensor a =
        model.forward(ids, 1, 3, 0, nullptr, nullptr, nullptr, nullptr, &m)
            .value()
            .contiguous();
    const Tensor b =
        restored.forward(ids, 1, 3, 0, nullptr, nullptr, nullptr, nullptr, &m)
            .value()
            .contiguous();
    for (int64_t i = 0; i < a.numel(); ++i)
      LLM_CHECK_MSG(a.data()[i] == b.data()[i], i);
  }
  Model enc_model(read.encoder_model, 6);
  llm::serialize::save_checkpoint(path, &enc_model, 1);
  LLM_CHECK(llm::serialize::read_config(path) == read.encoder_model);
  std::remove(path.c_str());

  // Отказы валидации.
  ModelConfig bad = dec;
  bad.cross_attention_width = 24;  // k_proj общий: ширина памяти = d_model
  LLM_EXPECT_THROWS(bad.validate());
  bad = dec;
  bad.qk_norm = false;
  LLM_EXPECT_THROWS(bad.validate());
  bad = dec;
  bad.attn_logit_softcap = 30.0f;
  LLM_EXPECT_THROWS(bad.validate());
  bad = dec;
  bad.cross_attention_width = 0;
  LLM_EXPECT_THROWS(bad.validate());
  bad = dec;
  bad.bidirectional_extra_right = true;  // без двунаправленного внимания
  LLM_EXPECT_THROWS(bad.validate());
  bad = dec;
  bad.eoi_token = dec.vocab_size;
  LLM_EXPECT_THROWS(bad.validate());
  // Упаковка весов и адаптеры для таких слоёв не описаны.
  Model packed(dec, 6);
  LLM_EXPECT_THROWS(packed.pack_int8());
}

LLM_TEST(T5Gemma2, FileWithTheirNamesGivesTheSameEncoderDecoderAndTower) {
  const HfConfig read = read_config(4);
  Model encoder_source(read.encoder_model, 71);
  scatter(encoder_source.parameters(), 61);
  Model decoder_source(read.model, 72);
  scatter(decoder_source.parameters(), 62);
  SiglipEncoder tower_source(read.siglip, 73);
  for (const llm::nn::VisionParameter& p : tower_source.tower_parameters()) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = 0.3f * std::sin(0.41f * static_cast<float>(i) + 1.0f);
  }
  for (const llm::nn::VisionParameter& p :
       tower_source.projector_parameters()) {
    Tensor& t = p.value->value();
    for (int64_t i = 0; i < t.numel(); ++i)
      t.data()[i] = 0.02f * static_cast<float>((i * 7) % 29) - 0.25f;
  }

  // Файл. Слои — Gemma 3 через независимый экспорт двойника без особенностей
  // T5Gemma 2, дальше только переименования.
  const auto exported = [&](Model* m) {
    ModelConfig plain = m->config();
    plain.cross_attention_width = 0;
    plain.cross_merged = false;
    plain.bidirectional_attention = false;
    plain.bidirectional_extra_right = false;
    plain.eoi_token = -1;
    plain.validate();
    Model twin(plain, 1);
    std::vector<llm::nn::NamedParameter> from = m->parameters();
    std::vector<llm::nn::NamedParameter> to = twin.parameters();
    for (std::size_t i = 0; i < to.size(); ++i) {
      bool found = false;
      for (std::size_t k = 0; k < from.size(); ++k)
        if (from[k].name == to[i].name) {
          to[i].value->value() = from[k].value->value().contiguous();
          found = true;
        }
      LLM_CHECK_MSG(found, to[i].name);
    }
    return llm::serialize::export_hf_weights(&twin);
  };
  const auto rename = [](std::string name, const std::string& root) {
    const std::string post = "post_attention_layernorm";
    const std::string in = "input_layernorm";
    std::size_t at = name.find(post);
    if (at != std::string::npos)
      name.replace(at, post.size(), "post_self_attn_layernorm");
    else if ((at = name.find(in)) != std::string::npos)
      name.replace(at, in.size(), "pre_self_attn_layernorm");
    LLM_CHECK(name.compare(0, 6, "model.") == 0);
    return root + name.substr(6);
  };
  const std::string enc_root = "model.encoder.text_model.";
  const std::string dec_root = "model.decoder.";
  const auto one = [](const Tensor& t) {
    NamedTensor n;
    n.value = t.contiguous();
    return n;
  };
  std::vector<NamedTensor> body;  // без общих копий таблицы и eoi
  for (NamedTensor t : exported(&encoder_source)) {
    t.name = rename(t.name, enc_root);
    if (t.name == enc_root + "embed_tokens.weight") continue;
    body.push_back(t);
  }
  for (NamedTensor t : exported(&decoder_source)) {
    t.name = rename(t.name, dec_root);
    if (t.name == dec_root + "embed_tokens.weight") continue;
    body.push_back(t);
  }
  NamedTensor eoi = one(named(decoder_source.parameters(), "eoi_embedding"));
  // Башня и проектор — под именами SiglipVisionModel.
  const auto add = [&](const std::string& prefix,
                       const std::vector<llm::nn::VisionParameter>& list) {
    for (const llm::nn::VisionParameter& p : list) {
      const Tensor& ours = p.value->value();
      NamedTensor t;
      t.name = prefix + p.name;
      if (p.flatten) {
        t.value = Tensor::zeros(
            llm::Shape({ours.dim(1), read.siglip.channels,
                        read.siglip.patch_size, read.siglip.patch_size}));
        for (int64_t e = 0; e < ours.dim(1); ++e)
          for (int64_t k = 0; k < ours.dim(0); ++k)
            t.value.data()[e * ours.dim(0) + k] =
                ours.data()[k * ours.dim(1) + e];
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
      body.push_back(t);
    }
  };
  add("model.encoder.vision_tower.vision_model.",
      tower_source.tower_parameters());
  add("model.encoder.multi_modal_projector.",
      tower_source.projector_parameters());

  // Таблица и eoi у энкодера и декодера общие (_tied_weights_keys): значения
  // приравниваются, в файле они будут одни.
  const auto copy_named = [&](Model* from, Model* to, const std::string& name) {
    const std::vector<llm::nn::NamedParameter> f = from->parameters();
    const std::vector<llm::nn::NamedParameter> t = to->parameters();
    const Tensor src = named(f, name).contiguous();
    for (const llm::nn::NamedParameter& p : t)
      if (p.name == name) {
        Tensor& dst = p.value->value();
        LLM_CHECK(dst.numel() == src.numel());
        for (int64_t i = 0; i < src.numel(); ++i) dst.data()[i] = src.data()[i];
      }
  };
  copy_named(&decoder_source, &encoder_source, "token_embedding");
  copy_named(&decoder_source, &encoder_source, "eoi_embedding");

  const std::vector<int32_t> source = {27, 29, 29, 29, 29, 28, 3, 9};
  const std::vector<int32_t> target = {2, 5, 28, 6};
  llm::nn::ImageFeatures images;
  images.positions = {1, 2, 3, 4};
  const Tensor patches = llm::testing::random_tensor(
      llm::Shape({16, read.siglip.patch_dim()}), 1200, -1.5f, 1.5f);
  images.features = tower_source.forward(patches, 1);
  const std::string path = "/tmp/llm_t5gemma2.safetensors";

  // Три раскладки общих тензоров: обе копии, только у энкодера, только у
  // декодера.
  for (int variant = 0; variant < 3; ++variant) {
    std::vector<NamedTensor> file = body;
    NamedTensor et;
    et.name = enc_root + "embed_tokens.weight";
    et.value =
        named(encoder_source.parameters(), "token_embedding").contiguous();
    NamedTensor dt;
    dt.name = dec_root + "embed_tokens.weight";
    dt.value = et.value;
    NamedTensor ee = eoi;
    ee.name = enc_root + "embed_tokens.eoi_embedding";
    NamedTensor de = eoi;
    de.name = dec_root + "embed_tokens.eoi_embedding";
    if (variant != 2) {
      file.push_back(et);
      file.push_back(ee);
    }
    if (variant != 1) {
      file.push_back(dt);
      file.push_back(de);
    }
    llm::serialize::write_safetensors(path, file);
    const SafeTensors view = SafeTensors::load(path);
    Model encoder(read.encoder_model, 1);
    Model decoder(read.model, 2);
    SiglipEncoder tower(read.siglip, 3);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_t5gemma2_weights(view, read, &encoder, &decoder,
                                                &tower);
    LLM_CHECK_MSG(report.unused.empty(), "вариант " << variant
                                                    << ": не прочитано "
                                                    << report.unused.size());
    LLM_CHECK_EQ(report.values_copied, encoder_source.parameter_count() +
                                           decoder_source.parameter_count());

    const llm::autograd::NoGradGuard no_grad;
    const Tensor enc_want =
        encoder_source
            .hidden_states(source, 1, 8, 0, nullptr, nullptr, nullptr, nullptr,
                           nullptr, &images)
            .value()
            .contiguous();
    llm::nn::ImageFeatures got_images;
    got_images.positions = images.positions;
    got_images.features = tower.forward(patches, 1);
    const Tensor enc_got =
        encoder
            .hidden_states(source, 1, 8, 0, nullptr, nullptr, nullptr, nullptr,
                           nullptr, &got_images)
            .value()
            .contiguous();
    for (int64_t i = 0; i < enc_want.numel(); ++i)
      LLM_CHECK_MSG(enc_want.data()[i] == enc_got.data()[i],
                    "энкодер " << variant << " " << i);
    CrossMemory want_memory;
    want_memory.states = Var::constant(enc_want);
    CrossMemory got_memory;
    got_memory.states = Var::constant(enc_got);
    const Tensor want = decoder_source
                            .forward(target, 1, 4, 0, nullptr, nullptr, nullptr,
                                     nullptr, &want_memory)
                            .value()
                            .contiguous();
    const Tensor got = decoder
                           .forward(target, 1, 4, 0, nullptr, nullptr, nullptr,
                                    nullptr, &got_memory)
                           .value()
                           .contiguous();
    for (int64_t i = 0; i < want.numel(); ++i)
      LLM_CHECK_MSG(want.data()[i] == got.data()[i],
                    "декодер " << variant << " " << i);
    float spread = 0.0f;
    for (int64_t i = 1; i < want.numel(); ++i)
      spread = std::max(spread, std::fabs(want.data()[i] - want.data()[0]));
    LLM_CHECK_GT(spread, 1e-3f);
  }

  // Обе копии eoi в файле: каждая модель берёт СВОЮ.
  {
    std::vector<NamedTensor> both = body;
    NamedTensor te;
    te.name = enc_root + "embed_tokens.weight";
    te.value =
        named(encoder_source.parameters(), "token_embedding").contiguous();
    both.push_back(te);
    NamedTensor ee = eoi;
    ee.name = enc_root + "embed_tokens.eoi_embedding";
    NamedTensor de = eoi;
    de.name = dec_root + "embed_tokens.eoi_embedding";
    de.value = eoi.value.contiguous();
    Tensor shifted = Tensor::zeros(eoi.value.shape());
    for (int64_t i = 0; i < shifted.numel(); ++i)
      shifted.data()[i] = eoi.value.contiguous().data()[i] + 1.0f;
    de.value = shifted;
    both.push_back(ee);
    both.push_back(de);
    llm::serialize::write_safetensors(path, both);
    Model e(read.encoder_model, 1);
    Model d(read.model, 2);
    SiglipEncoder tower(read.siglip, 3);
    llm::serialize::import_t5gemma2_weights(SafeTensors::load(path), read, &e,
                                            &d, &tower);
    const Tensor got_enc = named(e.parameters(), "eoi_embedding").contiguous();
    const Tensor got_dec = named(d.parameters(), "eoi_embedding").contiguous();
    for (int64_t i = 0; i < got_enc.numel(); ++i) {
      LLM_CHECK(got_enc.data()[i] == eoi.value.contiguous().data()[i]);
      LLM_CHECK(got_dec.data()[i] == shifted.data()[i]);
    }
  }

  // Лишний тензор виден; файл без eoi — отказ; описание без башни при файле с
  // башней не мешает, а башня без приёмника — отказ.
  std::vector<NamedTensor> file = body;
  NamedTensor et;
  et.name = enc_root + "embed_tokens.weight";
  et.value = named(encoder_source.parameters(), "token_embedding").contiguous();
  file.push_back(et);
  {
    Model e(read.encoder_model, 1);
    Model d(read.model, 2);
    llm::serialize::write_safetensors(path, file);
    LLM_EXPECT_THROWS(llm::serialize::import_t5gemma2_weights(
        SafeTensors::load(path), read, &e, &d, nullptr));
    NamedTensor ee = eoi;
    ee.name = enc_root + "embed_tokens.eoi_embedding";
    file.push_back(ee);
    NamedTensor mystery;
    mystery.name = "model.decoder.mystery.weight";
    mystery.value = Tensor::zeros(llm::Shape({2}));
    file.push_back(mystery);
    llm::serialize::write_safetensors(path, file);
    SiglipEncoder tower(read.siglip, 3);
    const llm::serialize::HfImportReport extra =
        llm::serialize::import_t5gemma2_weights(SafeTensors::load(path), read,
                                                &e, &d, &tower);
    LLM_CHECK_EQ(extra.unused.size(), static_cast<std::size_t>(1));
  }
  std::remove(path.c_str());
}
