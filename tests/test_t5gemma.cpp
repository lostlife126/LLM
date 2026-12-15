// T5Gemma: энкодер-декодер с перекрёстным вниманием. Config, перекрёстное
// внимание против цикла на double, память и кэш, чтение файла.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::CrossAttention;
using llm::nn::CrossMemory;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::serialize::SafeTensors;

ModelConfig decoder_config(int64_t layers, int64_t cross_width) {
  ModelConfig c;
  c.vocab_size = 31;
  c.d_model = 24;
  c.n_layers = layers;
  c.n_heads = 4;
  c.n_kv_heads = 2;
  c.attention_head_dim = 8;
  c.max_seq_len = 32;
  c.ffn_hidden = 40;
  c.ffn = llm::nn::FfnKind::kGeGlu;
  c.zero_centered_norm = true;
  c.scale_embeddings = true;
  c.sandwich_norm = true;
  c.query_pre_attn_scalar = 8.0f;
  c.attn_logit_softcap = 30.0f;
  c.final_logit_softcap = 20.0f;
  c.norm_eps = 1e-6f;
  c.cross_attention_width = cross_width;
  c.validate();
  return c;
}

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

const char* kEncoderJson =
    "{\"hidden_size\": 16, \"intermediate_size\": 24, \"num_hidden_layers\": "
    "2, "
    "\"num_attention_heads\": 2, \"num_key_value_heads\": 1, \"head_dim\": 8, "
    "\"vocab_size\": 31, \"query_pre_attn_scalar\": 8, \"sliding_window\": 3, "
    "\"is_decoder\": false, \"dropout_rate\": 0.0, \"model_type\": "
    "\"t5_gemma_module\"}";
const char* kDecoderJson =
    "{\"hidden_size\": 24, \"intermediate_size\": 40, \"num_hidden_layers\": "
    "2, "
    "\"num_attention_heads\": 4, \"num_key_value_heads\": 2, \"head_dim\": 8, "
    "\"vocab_size\": 31, \"query_pre_attn_scalar\": 8, \"sliding_window\": 3, "
    "\"is_decoder\": true, \"cross_attention_hidden_size\": 16, "
    "\"final_logit_softcapping\": 20.0, \"attn_logit_softcapping\": 30.0, "
    "\"model_type\": \"t5_gemma_module\"}";

std::string t5gemma(const std::string& encoder, const std::string& decoder,
                    const std::string& extra) {
  return "{\"architectures\": [\"T5GemmaForConditionalGeneration\"], "
         "\"model_type\": \"t5gemma\", \"is_encoder_decoder\": true, "
         "\"encoder\": " +
         encoder + ", \"decoder\": " + decoder + extra + "}";
}

}  // namespace

LLM_TEST(T5Gemma, ConfigGivesBidirectionalEncoderAndDecoderWithCrossAttention) {
  const HfConfig read = llm::serialize::parse_hf_config(
      t5gemma(kEncoderJson, kDecoderJson, ""), "t5", 32);
  LLM_CHECK(read.t5gemma);
  const ModelConfig& enc = read.encoder_model;
  const ModelConfig& dec = read.model;
  LLM_CHECK(enc.bidirectional_attention && enc.sandwich_norm &&
            enc.scale_embeddings);
  LLM_CHECK_EQ(enc.d_model, static_cast<int64_t>(16));
  // Радиус окна энкодера — всё значение (|q - k| <= 3), наше окно на единицу
  // больше; период — «через слой», как у Gemma 2.
  LLM_CHECK_EQ(enc.sliding_window, static_cast<int64_t>(4));
  LLM_CHECK_EQ(enc.sliding_window_period, static_cast<int64_t>(2));
  LLM_CHECK_EQ(enc.attn_logit_softcap, 50.0f);
  LLM_CHECK(enc.tie_embeddings);
  LLM_CHECK(!dec.bidirectional_attention);
  LLM_CHECK_EQ(dec.cross_attention_width, static_cast<int64_t>(16));
  LLM_CHECK_EQ(dec.d_model, static_cast<int64_t>(24));
  LLM_CHECK_EQ(dec.sliding_window, static_cast<int64_t>(3));
  LLM_CHECK_EQ(dec.final_logit_softcap, 20.0f);
  LLM_CHECK_EQ(dec.attn_logit_softcap, 30.0f);
  LLM_CHECK(read.tie_embeddings && dec.tie_embeddings);
  // Внешнее поле решает связь декодера с головой.
  const HfConfig untied = llm::serialize::parse_hf_config(
      t5gemma(kEncoderJson, kDecoderJson, ", \"tie_word_embeddings\": false"),
      "t5", 32);
  LLM_CHECK(!untied.tie_embeddings && !untied.model.tie_embeddings);
  // Умолчания модуля — Gemma 2: пустые encoder и decoder.
  const HfConfig bare = llm::serialize::parse_hf_config(
      "{\"model_type\": \"t5gemma\", \"encoder\": {}, \"decoder\": {}}", "t5",
      32);
  LLM_CHECK_EQ(bare.encoder_model.d_model, static_cast<int64_t>(2304));
  LLM_CHECK_EQ(bare.encoder_model.n_layers, static_cast<int64_t>(26));
  LLM_CHECK_EQ(bare.encoder_model.sliding_window, static_cast<int64_t>(4097));
  LLM_CHECK_EQ(bare.model.cross_attention_width, static_cast<int64_t>(2304));
  LLM_CHECK_EQ(bare.model.final_logit_softcap, 30.0f);
  LLM_CHECK_EQ(bare.model.vocab_size, static_cast<int64_t>(256000));
  // Первое из умолчаний (vocab_size) тоже заменяется заданным значением.
  LLM_CHECK_EQ(enc.vocab_size, static_cast<int64_t>(31));
  LLM_CHECK_EQ(dec.vocab_size, static_cast<int64_t>(31));
  // Отказы.
  std::string wrong = kDecoderJson;
  wrong.replace(wrong.find("\"cross_attention_hidden_size\": 16"), 33,
                "\"cross_attention_hidden_size\": 17");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      t5gemma(kEncoderJson, wrong, ""), "t5", 32));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      t5gemma(kEncoderJson, kDecoderJson, ", \"mystery\": 1"), "t5", 32));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\": \"t5gemma\", \"encoder\": 5, \"decoder\": {}}", "t5",
      32));
}

LLM_TEST(T5Gemma, CrossAttentionMatchesLoopReferenceAndCachesMemory) {
  // Без предела логитов масштаб входит в softmax, с пределом — в предел.
  {
    const float cap_value = 0.0f;
    ModelConfig config = decoder_config(1, 16);
    config.attn_logit_softcap = cap_value;
    config.validate();
    llm::Rng rng(5);
    CrossAttention cross(config, &rng);
    std::vector<llm::nn::NamedParameter> params;
    cross.collect("c", &params);
    scatter(params, 41);
    const int64_t batch = 2;
    const int64_t seq = 3;
    const int64_t length = 5;
    const Tensor x = llm::testing::random_tensor(llm::Shape({batch, seq, 24}),
                                                 7, -1.0f, 1.0f);
    const Tensor mem = llm::testing::random_tensor(
        llm::Shape({batch, length, 16}), 8, -1.0f, 1.0f);
    CrossMemory memory;
    memory.states = Var::constant(mem);
    const llm::autograd::NoGradGuard no_grad;
    const Tensor got =
        cross.forward(Var::constant(x), memory, 0).value().contiguous();
    LLM_CHECK_EQ(got.dim(0), batch);
    LLM_CHECK_EQ(got.dim(1), seq);
    LLM_CHECK_EQ(got.dim(2), static_cast<int64_t>(24));

    // Эталон: циклы и double. Ключи/значения — из памяти, запросы — из потока,
    // без поворота и без маски; масштаб query_pre_attn_scalar^-0.5, предел 30
    // применяется к оценкам после масштаба: cap * tanh(s * scale / cap).
    const Tensor& wq = named(params, "c.query.weight");
    const Tensor& wk = named(params, "c.key.weight");
    const Tensor& wv = named(params, "c.value.weight");
    const Tensor& wo = named(params, "c.output.weight");
    const int64_t heads = 4;
    const int64_t kv_heads = 2;
    const int64_t d = 8;
    const double scale = 1.0 / std::sqrt(8.0);
    const double cap = cap_value;
    double worst = 0.0;
    double spread = 0.0;
    for (int64_t b = 0; b < batch; ++b) {
      std::vector<std::vector<double>> k(
          length, std::vector<double>(kv_heads * d, 0.0));
      std::vector<std::vector<double>> v = k;
      for (int64_t j = 0; j < length; ++j)
        for (int64_t o = 0; o < kv_heads * d; ++o)
          for (int64_t i = 0; i < 16; ++i) {
            k[j][o] +=
                static_cast<double>(mem.data()[(b * length + j) * 16 + i]) *
                wk.data()[i * kv_heads * d + o];
            v[j][o] +=
                static_cast<double>(mem.data()[(b * length + j) * 16 + i]) *
                wv.data()[i * kv_heads * d + o];
          }
      for (int64_t t = 0; t < seq; ++t) {
        std::vector<double> q(heads * d, 0.0);
        for (int64_t o = 0; o < heads * d; ++o)
          for (int64_t i = 0; i < 24; ++i)
            q[o] += static_cast<double>(x.data()[(b * seq + t) * 24 + i]) *
                    wq.data()[i * heads * d + o];
        std::vector<double> merged(heads * d, 0.0);
        for (int64_t h = 0; h < heads; ++h) {
          const int64_t kh = h / (heads / kv_heads);
          std::vector<double> s(length);
          double top = -1e300;
          for (int64_t j = 0; j < length; ++j) {
            double dot = 0.0;
            for (int64_t e = 0; e < d; ++e)
              dot += q[h * d + e] * k[j][kh * d + e];
            s[j] = cap > 0.0 ? cap * std::tanh(dot * scale / cap) : dot * scale;
            top = std::max(top, s[j]);
          }
          double total = 0.0;
          for (double& value : s) {
            value = std::exp(value - top);
            total += value;
          }
          for (int64_t j = 0; j < length; ++j)
            for (int64_t e = 0; e < d; ++e)
              merged[h * d + e] += s[j] / total * v[j][kh * d + e];
        }
        for (int64_t o = 0; o < 24; ++o) {
          double acc = 0.0;
          for (int64_t i = 0; i < heads * d; ++i)
            acc += merged[i] * wo.data()[i * 24 + o];
          worst = std::max(worst,
                           std::fabs(got.data()[(b * seq + t) * 24 + o] - acc));
          spread = std::max(spread, std::fabs(acc));
        }
      }
    }
    LLM_CHECK_GT(spread, 0.05);
    LLM_CHECK_MSG(worst < 5e-6 * std::max(spread, 1.0),
                  "расхождение " << worst << " при размахе " << spread);
  }
  const float cap_value = 30.0f;
  ModelConfig config = decoder_config(1, 16);
  config.attn_logit_softcap = cap_value;
  config.validate();
  llm::Rng rng(5);
  CrossAttention cross(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  cross.collect("c", &params);
  scatter(params, 41);
  const int64_t batch = 2;
  const int64_t seq = 3;
  const int64_t length = 5;
  const Tensor x =
      llm::testing::random_tensor(llm::Shape({batch, seq, 24}), 7, -1.0f, 1.0f);
  const Tensor mem = llm::testing::random_tensor(
      llm::Shape({batch, length, 16}), 8, -1.0f, 1.0f);
  CrossMemory memory;
  memory.states = Var::constant(mem);
  const llm::autograd::NoGradGuard no_grad;
  const Tensor got =
      cross.forward(Var::constant(x), memory, 0).value().contiguous();
  LLM_CHECK_EQ(got.dim(0), batch);
  LLM_CHECK_EQ(got.dim(1), seq);
  LLM_CHECK_EQ(got.dim(2), static_cast<int64_t>(24));

  // Эталон: циклы и double. Ключи/значения — из памяти, запросы — из потока,
  // без поворота и без маски; масштаб query_pre_attn_scalar^-0.5, предел 30
  // применяется к оценкам после масштаба: cap * tanh(s * scale / cap).
  const Tensor& wq = named(params, "c.query.weight");
  const Tensor& wk = named(params, "c.key.weight");
  const Tensor& wv = named(params, "c.value.weight");
  const Tensor& wo = named(params, "c.output.weight");
  const int64_t heads = 4;
  const int64_t kv_heads = 2;
  const int64_t d = 8;
  const double scale = 1.0 / std::sqrt(8.0);
  const double cap = cap_value;
  double worst = 0.0;
  double spread = 0.0;
  for (int64_t b = 0; b < batch; ++b) {
    std::vector<std::vector<double>> k(length,
                                       std::vector<double>(kv_heads * d, 0.0));
    std::vector<std::vector<double>> v = k;
    for (int64_t j = 0; j < length; ++j)
      for (int64_t o = 0; o < kv_heads * d; ++o)
        for (int64_t i = 0; i < 16; ++i) {
          k[j][o] +=
              static_cast<double>(mem.data()[(b * length + j) * 16 + i]) *
              wk.data()[i * kv_heads * d + o];
          v[j][o] +=
              static_cast<double>(mem.data()[(b * length + j) * 16 + i]) *
              wv.data()[i * kv_heads * d + o];
        }
    for (int64_t t = 0; t < seq; ++t) {
      std::vector<double> q(heads * d, 0.0);
      for (int64_t o = 0; o < heads * d; ++o)
        for (int64_t i = 0; i < 24; ++i)
          q[o] += static_cast<double>(x.data()[(b * seq + t) * 24 + i]) *
                  wq.data()[i * heads * d + o];
      std::vector<double> merged(heads * d, 0.0);
      for (int64_t h = 0; h < heads; ++h) {
        const int64_t kh = h / (heads / kv_heads);
        std::vector<double> s(length);
        double top = -1e300;
        for (int64_t j = 0; j < length; ++j) {
          double dot = 0.0;
          for (int64_t e = 0; e < d; ++e)
            dot += q[h * d + e] * k[j][kh * d + e];
          s[j] = cap > 0.0 ? cap * std::tanh(dot * scale / cap) : dot * scale;
          top = std::max(top, s[j]);
        }
        double total = 0.0;
        for (double& value : s) {
          value = std::exp(value - top);
          total += value;
        }
        for (int64_t j = 0; j < length; ++j)
          for (int64_t e = 0; e < d; ++e)
            merged[h * d + e] += s[j] / total * v[j][kh * d + e];
      }
      for (int64_t o = 0; o < 24; ++o) {
        double acc = 0.0;
        for (int64_t i = 0; i < heads * d; ++i)
          acc += merged[i] * wo.data()[i * 24 + o];
        worst = std::max(worst,
                         std::fabs(got.data()[(b * seq + t) * 24 + o] - acc));
        spread = std::max(spread, std::fabs(acc));
      }
    }
  }
  LLM_CHECK_GT(spread, 0.05);
  LLM_CHECK_MSG(worst < 5e-6 * std::max(spread, 1.0),
                "расхождение " << worst << " при размахе " << spread);

  // Память читается один раз: после первого вызова ключи и значения лежат в
  // кэше, и подмена состояний памяти уже не влияет (так и задумано — память на
  // время декодирования постоянна), а новая память со свежим кэшем — влияет.
  LLM_CHECK_EQ(memory.cache.size(), static_cast<std::size_t>(1));
  CrossMemory other;
  Tensor changed = mem;
  changed.data()[0] += 1.0f;
  other.states = Var::constant(changed);
  const Tensor moved =
      cross.forward(Var::constant(x), other, 0).value().contiguous();
  float gap = 0.0f;
  for (int64_t i = 0; i < moved.numel(); ++i)
    gap = std::max(gap, std::fabs(moved.data()[i] - got.data()[i]));
  LLM_CHECK_GT(gap, 1e-6f);
  memory.states = Var::constant(changed);
  const Tensor cached =
      cross.forward(Var::constant(x), memory, 0).value().contiguous();
  for (int64_t i = 0; i < cached.numel(); ++i)
    LLM_CHECK(cached.data()[i] == got.data()[i]);
  // Память неверной ширины или батча — отказ.
  CrossMemory wrong;
  wrong.states = Var::constant(Tensor::zeros(llm::Shape({batch, 4, 17})));
  LLM_EXPECT_THROWS(cross.forward(Var::constant(x), wrong, 0));
  wrong.states = Var::constant(Tensor::zeros(llm::Shape({3, 4, 16})));
  LLM_EXPECT_THROWS(cross.forward(Var::constant(x), wrong, 0));
}

LLM_TEST(T5Gemma, DecoderUsesMemoryCacheIsExactAndGradientsFlowToBothSides) {
  const ModelConfig dec_config = decoder_config(2, 16);
  Model decoder(dec_config, 3);
  scatter(decoder.parameters(), 51);
  ModelConfig enc_config = decoder_config(2, 0);
  enc_config.d_model = 16;
  enc_config.n_heads = 2;
  enc_config.n_kv_heads = 1;
  enc_config.ffn_hidden = 24;
  enc_config.bidirectional_attention = true;
  enc_config.sliding_window = 3;
  enc_config.sliding_window_period = 2;
  enc_config.final_logit_softcap = 0.0f;
  enc_config.validate();
  Model encoder(enc_config, 4);
  scatter(encoder.parameters(), 52);
  const std::vector<int32_t> source = {3, 9, 4, 12, 7, 1};
  const std::vector<int32_t> target = {2, 5, 11, 6};
  const int64_t vocab = 31;

  // Параметры: перекрёстные тензоры есть у каждого слоя и считаются в
  // parameter_count.
  const std::vector<llm::nn::NamedParameter> names = decoder.parameters();
  int64_t cross_tensors = 0;
  for (const llm::nn::NamedParameter& p : names)
    if (p.name.find("cross") != std::string::npos) ++cross_tensors;
  LLM_CHECK_EQ(cross_tensors, static_cast<int64_t>(2 * 6));
  int64_t total = 0;
  for (const llm::nn::NamedParameter& p : names)
    total += p.value->value().numel();
  LLM_CHECK_EQ(total, dec_config.parameter_count());

  const llm::autograd::NoGradGuard no_grad;
  CrossMemory memory;
  memory.states = encoder.hidden_states(source, 1, 6);
  const Tensor full =
      decoder
          .forward(target, 1, 4, 0, nullptr, nullptr, nullptr, nullptr, &memory)
          .value()
          .contiguous();
  // Память меняет результат.
  std::vector<int32_t> other_source = source;
  other_source[5] = 20;
  CrossMemory other;
  other.states = encoder.hidden_states(other_source, 1, 6);
  const Tensor changed =
      decoder
          .forward(target, 1, 4, 0, nullptr, nullptr, nullptr, nullptr, &other)
          .value()
          .contiguous();
  float gap = 0.0f;
  for (int64_t i = 0; i < full.numel(); ++i)
    gap = std::max(gap, std::fabs(full.data()[i] - changed.data()[i]));
  LLM_CHECK_GT(gap, 1e-5f);
  // Без памяти или с лишней — отказ.
  LLM_EXPECT_THROWS(decoder.forward(target, 1, 4));
  LLM_EXPECT_THROWS(encoder.forward(source, 1, 6, 0, nullptr, nullptr, nullptr,
                                    nullptr, &memory));

  // Генерация по шагам с КВ-кэшем и кэшем памяти даёт те же строки логитов,
  // что и полный проход.
  llm::nn::KvCache cache(dec_config, 1);
  CrossMemory stepping;
  stepping.states = memory.states;
  for (int64_t step = 0; step < 4; ++step) {
    const std::vector<int32_t> one(target.begin() + step,
                                   target.begin() + step + 1);
    const Tensor row = decoder
                           .forward(one, 1, 1, step, &cache, nullptr, nullptr,
                                    nullptr, &stepping)
                           .value()
                           .contiguous();
    float diff = 0.0f;
    for (int64_t k = 0; k < vocab; ++k)
      diff = std::max(diff,
                      std::fabs(row.data()[k] - full.data()[step * vocab + k]));
    LLM_CHECK_MSG(diff < 2e-5f, "шаг " << step << ": " << diff);
  }
  LLM_CHECK_EQ(stepping.cache.size(), static_cast<std::size_t>(2));
}

LLM_TEST(T5Gemma, CrossSublayerIsAPureResidualAddition) {
  // Выход перекрёстного подслоя нулевой (веса выходной проекции — нули), и
  // нормировка после него остаётся нулём: поток идёт дальше как есть, то есть
  // модель с перекрёстным вниманием равна модели БЕЗ него с теми же прочими
  // весами. Этим проверяется место подслоя в остатке: «заменил поток» или
  // «прибавил к нему» здесь различимы.
  const ModelConfig with = decoder_config(2, 16);
  ModelConfig bare = decoder_config(2, 0);
  Model crossed(with, 3);
  scatter(crossed.parameters(), 51);
  Model plain(bare, 4);
  std::vector<llm::nn::NamedParameter> from = crossed.parameters();
  std::vector<llm::nn::NamedParameter> to = plain.parameters();
  for (std::size_t i = 0; i < to.size(); ++i) {
    bool found = false;
    for (std::size_t k = 0; k < from.size(); ++k)
      if (from[k].name == to[i].name) {
        to[i].value->value() = from[k].value->value().contiguous();
        found = true;
      }
    LLM_CHECK_MSG(found, to[i].name);
  }
  for (const llm::nn::NamedParameter& p : from) {
    if (p.name.find("cross_attention.output.weight") != std::string::npos) {
      Tensor& value = p.value->value();
      for (int64_t i = 0; i < value.numel(); ++i) value.data()[i] = 0.0f;
    }
  }
  const std::vector<int32_t> target = {2, 5, 11, 6};
  const llm::autograd::NoGradGuard no_grad;
  CrossMemory memory;
  memory.states = Var::constant(
      llm::testing::random_tensor(llm::Shape({1, 5, 16}), 9, -1.0f, 1.0f));
  const Tensor a =
      crossed
          .forward(target, 1, 4, 0, nullptr, nullptr, nullptr, nullptr, &memory)
          .value()
          .contiguous();
  const Tensor b = plain.forward(target, 1, 4).value().contiguous();
  for (int64_t i = 0; i < a.numel(); ++i)
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], i);
}

LLM_TEST(T5Gemma, GradientReachesCrossWeightsAndEncoder) {
  const ModelConfig dec_config = decoder_config(2, 16);
  Model decoder(dec_config, 3);
  scatter(decoder.parameters(), 51);
  ModelConfig enc_config = decoder_config(2, 0);
  enc_config.d_model = 16;
  enc_config.n_heads = 2;
  enc_config.n_kv_heads = 1;
  enc_config.ffn_hidden = 24;
  enc_config.bidirectional_attention = true;
  enc_config.validate();
  Model encoder(enc_config, 4);
  scatter(encoder.parameters(), 52);
  const std::vector<int32_t> source = {3, 9, 4, 12, 7, 1};
  const std::vector<int32_t> target = {2, 5, 11, 6};
  CrossMemory memory;
  memory.states = encoder.hidden_states(source, 1, 6);
  llm::testing::weighted_sum(decoder.forward(target, 1, 4, 0, nullptr, nullptr,
                                             nullptr, nullptr, &memory),
                             3)
      .backward();
  for (const llm::nn::NamedParameter& p : decoder.parameters()) {
    const Tensor grad = p.value->grad();
    LLM_CHECK_MSG(grad.defined(), p.name);
    double sum = 0.0;
    for (int64_t i = 0; i < grad.numel(); ++i) sum += std::fabs(grad.data()[i]);
    LLM_CHECK_MSG(sum > 0.0, "градиент " << p.name << " нулевой");
  }
  // Градиент идёт дальше в энкодер: через память (кроме эмбеддингов токенов,
  // которых нет в ленте только у неиспользуемых строк, поэтому проверяем
  // сумму).
  double encoder_total = 0.0;
  for (const llm::nn::NamedParameter& p : encoder.parameters()) {
    const Tensor grad = p.value->grad();
    if (!grad.defined()) continue;
    for (int64_t i = 0; i < grad.numel(); ++i)
      encoder_total += std::fabs(grad.data()[i]);
  }
  LLM_CHECK_GT(encoder_total, 0.0);
}

LLM_TEST(T5Gemma, ConfigIdentityCheckpointAndValidation) {
  const ModelConfig with = decoder_config(2, 16);
  const ModelConfig without = decoder_config(2, 0);
  LLM_CHECK(with != without);
  LLM_CHECK(with.to_string().find("cross=16") != std::string::npos);
  const std::string path = "/tmp/llm_t5gemma_cross.llmw";
  Model model(with, 5);
  llm::serialize::save_checkpoint(path, &model, 1);
  LLM_CHECK(llm::serialize::read_config(path) == with);
  Model restored(with, 9);
  llm::serialize::load_checkpoint(path, &restored);
  std::remove(path.c_str());
  ModelConfig bad = with;
  bad.sandwich_norm = false;
  LLM_EXPECT_THROWS(bad.validate());
  bad = with;
  bad.bidirectional_attention = true;
  LLM_EXPECT_THROWS(bad.validate());
  bad = with;
  bad.cross_attention_width = -1;
  LLM_EXPECT_THROWS(bad.validate());
  // Упаковка весов для таких слоёв не описана — отказ.
  Model packed(with, 6);
  LLM_EXPECT_THROWS(packed.pack_int8());
}

LLM_TEST(T5Gemma, FileWithTheirNamesGivesTheSameEncoderAndDecoder) {
  const HfConfig read = llm::serialize::parse_hf_config(
      t5gemma(kEncoderJson, kDecoderJson, ""), "t5", 32);
  Model encoder_source(read.encoder_model, 71);
  scatter(encoder_source.parameters(), 61);
  Model decoder_source(read.model, 72);
  scatter(decoder_source.parameters(), 62);

  // Файл: имена T5Gemma. Слои Gemma 2 переводятся в их названия
  // независимо от читателя: значения берутся из НАШИХ параметров по прямым
  // соответствиям, а q/k для поворота идут через экспорт Gemma 2.
  std::vector<NamedTensor> file;
  const auto exported = [&](Model* m) {
    ModelConfig plain = m->config();
    plain.cross_attention_width = 0;
    plain.bidirectional_attention = false;
    plain.validate();
    Model twin(plain, 1);
    std::vector<llm::nn::NamedParameter> from = m->parameters();
    std::vector<llm::nn::NamedParameter> to = twin.parameters();
    for (std::size_t i = 0; i < to.size(); ++i)
      for (std::size_t k = 0; k < from.size(); ++k)
        if (from[k].name == to[i].name)
          to[i].value->value() = from[k].value->value().contiguous();
    return llm::serialize::export_hf_weights(&twin);
  };
  const auto rename = [](std::string name, const std::string& root) {
    const std::string pre =
        "post_attention_layernorm";  // у Gemma 2 после внимания
    const std::string in = "input_layernorm";
    std::size_t at = name.find(pre);
    if (at != std::string::npos)
      name.replace(at, pre.size(), "post_self_attn_layernorm");
    else if ((at = name.find(in)) != std::string::npos)
      name.replace(at, in.size(), "pre_self_attn_layernorm");
    LLM_CHECK(name.compare(0, 6, "model.") == 0);
    return root + name.substr(6);
  };
  for (NamedTensor t : exported(&encoder_source)) {
    t.name = rename(t.name, "model.encoder.");
    file.push_back(t);
  }
  for (NamedTensor t : exported(&decoder_source)) {
    t.name = rename(t.name, "model.decoder.");
    file.push_back(t);
  }
  // Перекрёстные тензоры: (выход, вход) как у nn.Linear.
  std::vector<llm::nn::NamedParameter> dp = decoder_source.parameters();
  const auto transposed = [&](const std::string& ours) {
    const Tensor& w = named(dp, ours);
    Tensor out = Tensor::zeros(llm::Shape({w.dim(1), w.dim(0)}));
    for (int64_t i = 0; i < w.dim(0); ++i)
      for (int64_t o = 0; o < w.dim(1); ++o)
        out.data()[o * w.dim(0) + i] = w.data()[i * w.dim(1) + o];
    return out;
  };
  for (int layer = 0; layer < 2; ++layer) {
    const std::string to =
        "block." + std::to_string(layer) + ".cross_attention.";
    const std::string from =
        "model.decoder.layers." + std::to_string(layer) + ".";
    const char* pieces[4] = {"q", "k", "v", "o"};
    const char* ours[4] = {"query", "key", "value", "output"};
    for (int i = 0; i < 4; ++i) {
      NamedTensor t;
      t.name = from + "cross_attn." + pieces[i] + "_proj.weight";
      t.value = transposed(to + ours[i] + ".weight");
      file.push_back(t);
    }
    NamedTensor pre;
    pre.name = from + "pre_cross_attn_layernorm.weight";
    pre.value =
        named(dp, "block." + std::to_string(layer) + ".cross_norm.weight")
            .contiguous();
    file.push_back(pre);
    NamedTensor post;
    post.name = from + "post_cross_attn_layernorm.weight";
    post.value =
        named(dp, "block." + std::to_string(layer) + ".cross_post_norm.weight")
            .contiguous();
    file.push_back(post);
  }
  const std::string path = "/tmp/llm_t5gemma.safetensors";
  llm::serialize::write_safetensors(path, file);
  const SafeTensors view = SafeTensors::load(path);

  Model encoder(read.encoder_model, 1);
  Model decoder(read.model, 2);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_t5gemma_weights(view, read, &encoder, &decoder);
  LLM_CHECK_MSG(report.unused.empty(),
                "не прочитано "
                    << report.unused.size()
                    << (report.unused.empty() ? "" : ": " + report.unused[0]));
  LLM_CHECK_EQ(report.values_copied, encoder_source.parameter_count() +
                                         decoder_source.parameter_count());

  const std::vector<int32_t> source = {3, 9, 4, 12, 7, 1};
  const std::vector<int32_t> target = {2, 5, 11, 6};
  const llm::autograd::NoGradGuard no_grad;
  CrossMemory want_memory;
  want_memory.states = encoder_source.hidden_states(source, 1, 6);
  CrossMemory got_memory;
  got_memory.states = encoder.hidden_states(source, 1, 6);
  const Tensor a = want_memory.states.value().contiguous();
  const Tensor b = got_memory.states.value().contiguous();
  for (int64_t i = 0; i < a.numel(); ++i)
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], "энкодер " << i);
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
    LLM_CHECK_MSG(want.data()[i] == got.data()[i], "декодер " << i);
  // Страж: перекрёстные веса действительно участвуют.
  float spread = 0.0f;
  for (int64_t i = 1; i < want.numel(); ++i)
    spread = std::max(spread, std::fabs(want.data()[i] - want.data()[0]));
  LLM_CHECK_GT(spread, 1e-3f);

  // Без связи: голова лежит под lm_head.out_proj.weight.
  {
    HfConfig free_read = llm::serialize::parse_hf_config(
        t5gemma(kEncoderJson, kDecoderJson, ", \"tie_word_embeddings\": false"),
        "t5", 32);
    Model head_decoder_source(free_read.model, 73);
    scatter(head_decoder_source.parameters(), 63);
    std::vector<NamedTensor> headed;
    for (NamedTensor t : exported(&head_decoder_source)) {
      t.name = t.name == "lm_head.weight" ? "lm_head.out_proj.weight"
                                          : rename(t.name, "model.decoder.");
      headed.push_back(t);
    }
    for (NamedTensor t : exported(&encoder_source)) {
      t.name = rename(t.name, "model.encoder.");
      headed.push_back(t);
    }
    std::vector<llm::nn::NamedParameter> hp = head_decoder_source.parameters();
    for (int layer = 0; layer < 2; ++layer) {
      const std::string to =
          "block." + std::to_string(layer) + ".cross_attention.";
      const std::string from =
          "model.decoder.layers." + std::to_string(layer) + ".";
      const char* pieces[4] = {"q", "k", "v", "o"};
      const char* ours[4] = {"query", "key", "value", "output"};
      for (int i = 0; i < 4; ++i) {
        NamedTensor t;
        t.name = from + "cross_attn." + pieces[i] + "_proj.weight";
        const Tensor& w = named(hp, to + ours[i] + ".weight");
        t.value = Tensor::zeros(llm::Shape({w.dim(1), w.dim(0)}));
        for (int64_t a2 = 0; a2 < w.dim(0); ++a2)
          for (int64_t o3 = 0; o3 < w.dim(1); ++o3)
            t.value.data()[o3 * w.dim(0) + a2] = w.data()[a2 * w.dim(1) + o3];
        headed.push_back(t);
      }
      NamedTensor pre;
      pre.name = from + "pre_cross_attn_layernorm.weight";
      pre.value =
          named(hp, "block." + std::to_string(layer) + ".cross_norm.weight")
              .contiguous();
      headed.push_back(pre);
      NamedTensor post;
      post.name = from + "post_cross_attn_layernorm.weight";
      post.value = named(hp, "block." + std::to_string(layer) +
                                 ".cross_post_norm.weight")
                       .contiguous();
      headed.push_back(post);
    }
    llm::serialize::write_safetensors(path, headed);
    Model e3(free_read.encoder_model, 1);
    Model d3(free_read.model, 2);
    const llm::serialize::HfImportReport r3 =
        llm::serialize::import_t5gemma_weights(SafeTensors::load(path),
                                               free_read, &e3, &d3);
    LLM_CHECK_MSG(r3.unused.empty(), "не прочитано " << r3.unused.size());
    CrossMemory m3;
    m3.states = e3.hidden_states(source, 1, 6);
    CrossMemory m4;
    m4.states = encoder_source.hidden_states(source, 1, 6);
    const Tensor x3 =
        d3.forward(target, 1, 4, 0, nullptr, nullptr, nullptr, nullptr, &m3)
            .value()
            .contiguous();
    const Tensor x4 =
        head_decoder_source
            .forward(target, 1, 4, 0, nullptr, nullptr, nullptr, nullptr, &m4)
            .value()
            .contiguous();
    for (int64_t i = 0; i < x3.numel(); ++i)
      LLM_CHECK_MSG(x3.data()[i] == x4.data()[i], "с головой " << i);
  }

  // Лишний тензор файла виден как невостребованный.
  NamedTensor mystery;
  mystery.name = "model.decoder.mystery.weight";
  mystery.value = Tensor::zeros(llm::Shape({2}));
  file.push_back(mystery);
  llm::serialize::write_safetensors(path, file);
  Model encoder2(read.encoder_model, 1);
  Model decoder2(read.model, 2);
  const llm::serialize::HfImportReport extra =
      llm::serialize::import_t5gemma_weights(SafeTensors::load(path), read,
                                             &encoder2, &decoder2);
  LLM_CHECK_EQ(extra.unused.size(), static_cast<std::size_t>(1));
  std::remove(path.c_str());
}
