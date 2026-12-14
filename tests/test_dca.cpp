// Двойное чанковое внимание (DCA, Qwen2.5-1M): поведение слоя.
//
// Ожидаемое здесь написано циклами по формуле из vLLM v0.10.0
// (DualChunkRotaryEmbedding и dual_chunk_flash_attn.py), а не через код слоя:
// transformers DCA не содержит вовсе, сверять не с чем, кроме самой формулы.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "ops/rope.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;

// chunk 6, local 2: L = 4. При длине 14 есть четыре чанка, зажим успешной
// позиции (i mod 4 + 4 > 6 при i mod 4 >= 3) и зажим межчанковой (2L-1 = 7 >
// 6).
llm::nn::ModelConfig dca_config(int64_t chunk, int64_t local) {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 16;
  config.n_layers = 1;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 16;
  config.ffn_hidden = 24;
  config.rope_theta = 30.0f;
  config.dca_chunk_size = chunk;
  config.dca_local_size = local;
  config.validate();
  return config;
}

void fill_all(std::vector<llm::nn::NamedParameter>* params, std::uint64_t seed,
              float factor) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    llm::nn::NamedParameter& p = (*params)[i];
    llm::Tensor& target = p.value->value();
    if (p.name.find("norm") != std::string::npos) {
      continue;
    }
    const llm::Tensor values = random_tensor(target.shape(), ++seed);
    for (int64_t k = 0; k < target.numel(); ++k) {
      target.data()[k] = values.data()[k] * factor;
    }
  }
}

llm::Tensor weight_of(std::vector<llm::nn::NamedParameter>* params,
                      const std::string& name) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].name == name) {
      return (*params)[i].value->value();
    }
  }
  LLM_CHECK_MSG(false, "нет веса " << name);
  return (*params)[0].value->value();
}

// y = x W для одной позиции; W — (in, out).
std::vector<double> project(const llm::Tensor& w,
                            const std::vector<double>& x) {
  std::vector<double> y(static_cast<std::size_t>(w.dim(1)), 0.0);
  for (int64_t o = 0; o < w.dim(1); ++o) {
    for (int64_t i = 0; i < w.dim(0); ++i) {
      y[static_cast<std::size_t>(o)] +=
          x[static_cast<std::size_t>(i)] * w(i, o);
    }
  }
  return y;
}

// Поворот пар (2p, 2p+1) головы на угол position * theta^(-2p/head_dim).
void rotate(double* v, int64_t head_dim, double theta, int64_t position) {
  for (int64_t p = 0; p < head_dim / 2; ++p) {
    const double angle =
        static_cast<double>(position) *
        std::pow(theta, -2.0 * p / static_cast<double>(head_dim));
    const double a = v[2 * p];
    const double b = v[2 * p + 1];
    v[2 * p] = a * std::cos(angle) - b * std::sin(angle);
    v[2 * p + 1] = a * std::sin(angle) + b * std::cos(angle);
  }
}

// Эталон слоя: для каждой позиции i и головы — своя тройка запросов по чанку
// ключа, одна общая нормировка softmax.
llm::Tensor reference_layer(const llm::nn::ModelConfig& config,
                            std::vector<llm::nn::NamedParameter>* params,
                            const llm::Tensor& input) {
  const int64_t batch = input.dim(0);
  const int64_t seq = input.dim(1);
  const int64_t hd = config.head_dim();
  const int64_t length = config.dca_chunk_length();
  const int64_t chunk = config.dca_chunk_size;
  const int64_t repeats = config.n_heads / config.n_kv_heads;
  const llm::Tensor wq = weight_of(params, "attn.query.weight");
  const llm::Tensor wk = weight_of(params, "attn.key.weight");
  const llm::Tensor wv = weight_of(params, "attn.value.weight");
  const llm::Tensor wo = weight_of(params, "attn.output.weight");
  const double theta = static_cast<double>(config.rope_theta);
  llm::Tensor out = llm::Tensor::zeros(input.shape());
  for (int64_t b = 0; b < batch; ++b) {
    std::vector<std::vector<double>> q(static_cast<std::size_t>(seq));
    std::vector<std::vector<double>> k(static_cast<std::size_t>(seq));
    std::vector<std::vector<double>> v(static_cast<std::size_t>(seq));
    for (int64_t t = 0; t < seq; ++t) {
      std::vector<double> x(static_cast<std::size_t>(config.d_model));
      for (int64_t c = 0; c < config.d_model; ++c) {
        x[static_cast<std::size_t>(c)] = input(b, t, c);
      }
      q[static_cast<std::size_t>(t)] = project(wq, x);
      k[static_cast<std::size_t>(t)] = project(wk, x);
      v[static_cast<std::size_t>(t)] = project(wv, x);
      for (int64_t h = 0; h < config.n_kv_heads; ++h) {
        rotate(
            &k[static_cast<std::size_t>(t)][static_cast<std::size_t>(h * hd)],
            hd, theta, t % length);
      }
    }
    for (int64_t i = 0; i < seq; ++i) {
      std::vector<double> concat(static_cast<std::size_t>(config.d_model), 0.0);
      for (int64_t h = 0; h < config.n_heads; ++h) {
        const int64_t kv = h / repeats;
        std::vector<double> score;
        for (int64_t j = 0; j <= i; ++j) {
          const int64_t gap = i / length - j / length;
          int64_t position = 0;
          if (gap == 0) {
            position = i % length;
          } else if (gap == 1) {
            position = std::min(i % length + length, chunk);
          } else {
            position = std::min(2 * length - 1, chunk);
          }
          std::vector<double> query(
              q[static_cast<std::size_t>(i)].begin() + h * hd,
              q[static_cast<std::size_t>(i)].begin() + (h + 1) * hd);
          rotate(query.data(), hd, theta, position);
          double dot = 0.0;
          for (int64_t d = 0; d < hd; ++d) {
            dot += query[static_cast<std::size_t>(d)] *
                   k[static_cast<std::size_t>(j)]
                    [static_cast<std::size_t>(kv * hd + d)];
          }
          score.push_back(dot / std::sqrt(static_cast<double>(hd)));
        }
        double top = score[0];
        for (std::size_t j = 0; j < score.size(); ++j) {
          top = std::max(top, score[j]);
        }
        double sum = 0.0;
        for (std::size_t j = 0; j < score.size(); ++j) {
          score[j] = std::exp(score[j] - top);
          sum += score[j];
        }
        for (int64_t j = 0; j <= i; ++j) {
          for (int64_t d = 0; d < hd; ++d) {
            concat[static_cast<std::size_t>(h * hd + d)] +=
                score[static_cast<std::size_t>(j)] / sum *
                v[static_cast<std::size_t>(j)]
                 [static_cast<std::size_t>(kv * hd + d)];
          }
        }
      }
      const std::vector<double> y = project(wo, concat);
      for (int64_t c = 0; c < config.d_model; ++c) {
        out(b, i, c) = static_cast<float>(y[static_cast<std::size_t>(c)]);
      }
    }
  }
  return out;
}

double relative_gap(const llm::Tensor& got, const llm::Tensor& want) {
  double worst = 0.0;
  double scale = 0.0;
  const llm::Tensor a = got.contiguous();
  const llm::Tensor b = want.contiguous();
  LLM_CHECK_EQ(a.numel(), b.numel());
  for (int64_t i = 0; i < a.numel(); ++i) {
    scale = std::max(scale, static_cast<double>(std::fabs(b.data()[i])));
    worst = std::max(worst,
                     static_cast<double>(std::fabs(a.data()[i] - b.data()[i])));
  }
  LLM_CHECK_MSG(scale > 1e-2, "выход почти нулевой — сверять нечего");
  return worst / scale;
}

}  // namespace

LLM_TEST(Dca, LayerMatchesFormulaWrittenWithLoops) {
  const llm::nn::ModelConfig config = dca_config(6, 2);
  llm::Rng rng(91);
  llm::nn::Attention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 2000, 1.2f);
  const llm::Tensor input =
      random_tensor(llm::Shape({2, 14, config.d_model}), 31, -1.5f, 1.5f);
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor got = layer.forward(Var::constant(input), 0).value();
  const llm::Tensor want = reference_layer(config, &params, input);
  const double gap = relative_gap(got, want);
  std::fprintf(stderr, "  DCA: слой против формулы %.3e\n", gap);
  // Допуск — измерением (печатается выше), вчетверо выше замеренного.
  LLM_CHECK_MSG(gap < 2.2e-6, "расходится на " << gap);
}

LLM_TEST(Dca, DiffersFromOrdinaryAttentionOnceSequenceExceedsChunkLength) {
  // Без этого предыдущий тест прошёл бы и у слоя, где DCA молча выключен и
  // эталон случайно близок.
  const llm::nn::ModelConfig config = dca_config(6, 2);
  llm::nn::ModelConfig plain = config;
  plain.dca_chunk_size = 0;
  plain.dca_local_size = 0;
  plain.validate();
  llm::Rng rng_a(92);
  llm::Rng rng_b(93);
  llm::nn::Attention with(config, &rng_a);
  llm::nn::Attention without(plain, &rng_b);
  std::vector<llm::nn::NamedParameter> a;
  std::vector<llm::nn::NamedParameter> b;
  with.collect("attn", &a);
  without.collect("attn", &b);
  fill_all(&a, 2100, 1.2f);
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i].value->value() = weight_of(&a, b[i].name);
  }
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor input =
      random_tensor(llm::Shape({1, 14, config.d_model}), 32, -1.5f, 1.5f);
  const llm::Tensor x = with.forward(Var::constant(input), 0).value();
  const llm::Tensor y = without.forward(Var::constant(input), 0).value();

  // Внутри первого чанка длиной L = 4 оба слоя обязаны совпасть побитово:
  // позиция запроса i mod L равна i, позиция ключа j mod L равна j.
  const llm::Tensor short_input = input.slice(1, 0, 4).contiguous();
  const llm::Tensor xs = with.forward(Var::constant(short_input), 0).value();
  const llm::Tensor ys = without.forward(Var::constant(short_input), 0).value();
  const llm::Tensor xc = xs.contiguous();
  const llm::Tensor yc = ys.contiguous();
  for (int64_t i = 0; i < xc.numel(); ++i) {
    LLM_CHECK_MSG(xc.data()[i] == yc.data()[i], "элемент " << i);
  }
  LLM_CHECK(relative_gap(x, y) > 1e-2);
}

LLM_TEST(Dca, CachedStepsMatchFullPass) {
  const llm::nn::ModelConfig config = dca_config(6, 2);
  llm::Rng rng(94);
  llm::nn::Attention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 2200, 1.2f);
  const int64_t seq = 14;
  const llm::Tensor input =
      random_tensor(llm::Shape({2, seq, config.d_model}), 33, -1.5f, 1.5f);
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor full = layer.forward(Var::constant(input), 0).value();

  // Порция в 5 позиций пересекает границу чанка (L = 4), шаги по одной — нет.
  const int64_t first_take[2] = {1, 5};
  double worst = 0.0;
  for (int variant = 0; variant < 2; ++variant) {
    llm::nn::KvCache cache(config, 2);
    int64_t done = 0;
    bool first = true;
    while (done < seq) {
      const int64_t take = first ? first_take[variant] : 1;
      first = false;
      const llm::Tensor part = input.slice(1, done, take).contiguous();
      const llm::Tensor out =
          layer.forward(Var::constant(part), done, &cache, 0)
              .value()
              .contiguous();
      cache.advance(take);
      for (int64_t item = 0; item < 2; ++item) {
        for (int64_t t = 0; t < take; ++t) {
          for (int64_t c = 0; c < config.d_model; ++c) {
            worst = std::max(
                worst, static_cast<double>(std::fabs(out(item, t, c) -
                                                     full(item, done + t, c))));
          }
        }
      }
      done += take;
    }
  }
  std::fprintf(stderr, "  DCA: кэш против полного прохода %.3e\n", worst);
  LLM_CHECK_MSG(worst < 1e-6, "расходится на " << worst);
}

LLM_TEST(Dca, RopeAtWithConsecutivePositionsIsBitEqualToRope) {
  const llm::Tensor input = random_tensor(llm::Shape({3, 5, 6}), 34);
  const std::vector<int64_t> positions = {7, 8, 9, 10, 11};
  const llm::Tensor a = llm::ops::rope(input, 7, 50.0f).contiguous();
  const llm::Tensor b = llm::ops::rope_at(input, positions, 50.0f).contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], "элемент " << i);
  }
}

LLM_TEST(Dca, RopeAtUsesGivenPositionPerRow) {
  // Две строки с одной позицией получают один и тот же поворот, а позиция 0 —
  // тождество; порядок строк не обязан быть возрастающим.
  llm::Tensor input = llm::Tensor::zeros(llm::Shape({1, 3, 2}));
  for (int64_t t = 0; t < 3; ++t) {
    input(0, t, 0) = 1.0f;
  }
  const std::vector<int64_t> positions = {2, 0, 2};
  const llm::Tensor out =
      llm::ops::rope_at(input, positions, 10.0f).contiguous();
  const double angle = 2.0;  // единственная пара: частота theta^0 = 1
  LLM_EXPECT_NEAR(out(0, 0, 0), std::cos(angle), 1e-6);
  LLM_EXPECT_NEAR(out(0, 0, 1), std::sin(angle), 1e-6);
  LLM_CHECK(out(0, 1, 0) == 1.0f && out(0, 1, 1) == 0.0f);
  LLM_CHECK(out(0, 2, 0) == out(0, 0, 0) && out(0, 2, 1) == out(0, 0, 1));
  const std::vector<int64_t> wrong = {1, 2};
  LLM_EXPECT_THROWS(llm::ops::rope_at(input, wrong, 10.0f));
}

LLM_TEST(Dca, GradientsMatchFiniteDifferences) {
  const llm::nn::ModelConfig config = dca_config(6, 2);
  llm::Rng rng(95);
  llm::nn::Attention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 2300, 1.0f);
  const llm::Tensor input =
      random_tensor(llm::Shape({1, 10, config.d_model}), 35, -1.0f, 1.0f);
  const auto fn = [&](const std::vector<Var>& in) {
    return llm::testing::weighted_sum(layer.forward(in[0], 0), 77);
  };
  LLM_EXPECT_GRADCHECK(fn, std::vector<llm::Tensor>({input}));
}

LLM_TEST(Dca, ConfigValidationAndIdentity) {
  llm::nn::ModelConfig base = dca_config(6, 2);
  LLM_CHECK(base.dca());
  LLM_CHECK_EQ(base.dca_chunk_length(), static_cast<int64_t>(4));
  LLM_CHECK(base.to_string().find("dca=6/2") != std::string::npos);
  llm::nn::ModelConfig other = base;
  LLM_CHECK(other == base);
  other.dca_local_size = 1;
  LLM_CHECK(!(other == base));
  other = base;
  other.dca_chunk_size = 7;
  LLM_CHECK(!(other == base));

  const auto rejects = [&](const llm::nn::ModelConfig& c) {
    LLM_EXPECT_THROWS(c.validate());
  };
  llm::nn::ModelConfig c = base;
  c.dca_local_size = 6;  // chunk не больше local
  rejects(c);
  c = base;
  c.dca_local_size = -1;
  rejects(c);
  c = base;
  c.dca_chunk_size = 0;  // local без chunk
  rejects(c);
  c = base;
  c.sliding_window = 3;
  rejects(c);
  c = base;
  c.attn_logit_softcap = 20.0f;
  rejects(c);
  c = base;
  c.attention_sinks = true;
  rejects(c);
  c = base;
  c.position = llm::nn::PositionKind::kLearned;
  rejects(c);
}

LLM_TEST(Dca, CheckpointKeepsConfigAndWeights) {
  const llm::nn::ModelConfig config = dca_config(6, 2);
  llm::nn::Model source(config, 5150);
  const std::string path = "/tmp/llm_dca_checkpoint.bin";
  llm::serialize::save_checkpoint(path, &source, 3);
  llm::nn::Model restored(config, 1);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &restored),
               static_cast<int64_t>(3));
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6, 1, 3, 5, 7, 9};
  const llm::Tensor a = source.forward(ids, 1, 14).value().contiguous();
  const llm::Tensor b = restored.forward(ids, 1, 14).value().contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], "логит " << i);
  }
  std::remove(path.c_str());
}

namespace {

std::string qwen2_with(const std::string& extra) {
  return std::string("{") +
         "\"architectures\":[\"Qwen2ForCausalLM\"],"
         "\"model_type\":\"qwen2\","
         "\"vocab_size\":1024,\"hidden_size\":256,\"intermediate_size\":768,"
         "\"num_hidden_layers\":4,\"num_attention_heads\":8,"
         "\"num_key_value_heads\":2,\"hidden_act\":\"silu\","
         "\"rms_norm_eps\":1e-06,\"tie_word_embeddings\":false,"
         "\"use_sliding_window\":false,\"max_window_layers\":28,"
         "\"rope_parameters\":{\"rope_type\":\"default\","
         "\"rope_theta\":1000000.0}" +
         extra + "}";
}

}  // namespace

LLM_TEST(Dca, HfConfigIsReadWithDefaultsAndRefusals) {
  const auto parse = [](const std::string& extra) {
    return llm::serialize::parse_hf_config(qwen2_with(extra), "Qwen2", 1024);
  };
  const llm::serialize::HfConfig plain = parse("");
  LLM_CHECK(!plain.model.dca());

  const llm::serialize::HfConfig given = parse(
      ",\"dual_chunk_attention_config\":{\"chunk_size\":6,\"local_size\":2}");
  LLM_CHECK_EQ(given.model.dca_chunk_size, static_cast<int64_t>(6));
  LLM_CHECK_EQ(given.model.dca_local_size, static_cast<int64_t>(2));

  // Умолчания vLLM: 8192 и 1024.
  const llm::serialize::HfConfig defaults =
      parse(",\"dual_chunk_attention_config\":{}");
  LLM_CHECK_EQ(defaults.model.dca_chunk_size, static_cast<int64_t>(8192));
  LLM_CHECK_EQ(defaults.model.dca_local_size, static_cast<int64_t>(1024));

  // Незнакомое поле, множитель по логарифму длины, разреженное внимание.
  LLM_EXPECT_THROWS(
      parse(",\"dual_chunk_attention_config\":{\"chunk_size\":6,"
            "\"local_size\":2,\"mystery\":1}"));
  LLM_EXPECT_THROWS(
      parse(",\"dual_chunk_attention_config\":{\"chunk_size\":6,"
            "\"local_size\":2,\"original_max_position_embeddings\":4096}"));
  LLM_EXPECT_THROWS(
      parse(",\"dual_chunk_attention_config\":{\"chunk_size\":6,"
            "\"local_size\":2,\"sparse_attention_config\":{}}"));
  LLM_EXPECT_THROWS(
      parse(",\"dual_chunk_attention_config\":{\"chunk_size\":0}"));
  // Явно выключенное разреженное внимание не мешает.
  const llm::serialize::HfConfig off = parse(
      ",\"dual_chunk_attention_config\":{\"chunk_size\":6,\"local_size\":2,"
      "\"sparse_attention_config\":{},\"sparse_attention_enabled\":false}");
  LLM_CHECK(off.model.dca());
}

LLM_TEST(Dca, WeightsSurviveRoundTripThroughForeignLayout) {
  llm::nn::ModelConfig config = dca_config(6, 2);
  config.tie_embeddings = false;
  config.attention_qkv_bias = true;
  llm::nn::Model source(config, 6161);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6, 1, 3, 5, 7, 9};
  const llm::Tensor before = source.forward(ids, 1, 14).value().contiguous();

  const std::string text = llm::serialize::hf_config_json(config);
  LLM_CHECK(text.find("dual_chunk_attention_config") != std::string::npos);
  const llm::serialize::HfConfig read =
      llm::serialize::parse_hf_config(text, "своё", config.max_seq_len);
  LLM_CHECK(read.model == config);

  const std::string path = "/tmp/llm_dca_hf.safetensors";
  llm::serialize::write_safetensors(path,
                                    llm::serialize::export_hf_weights(&source));
  llm::nn::Model restored(read.model, 1);
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &restored);
  LLM_CHECK(report.unused.empty());
  const llm::Tensor after = restored.forward(ids, 1, 14).value().contiguous();
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == after.data()[i], "логит " << i);
  }

  // Модель, собранная с другими размерами DCA, чем описание: размеры весов
  // те же, молча загрузилось бы, а внимание считалось бы другое.
  for (int64_t variant = 0; variant < 3; ++variant) {
    llm::nn::ModelConfig skewed = read.model;
    if (variant == 0) {
      skewed.dca_local_size = 1;
    } else if (variant == 1) {
      skewed.dca_chunk_size = 7;
    } else {
      skewed.dca_chunk_size = 0;
      skewed.dca_local_size = 0;
    }
    llm::nn::Model wrong(skewed, 1);
    LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(file, read, &wrong));
  }
  std::remove(path.c_str());
}
