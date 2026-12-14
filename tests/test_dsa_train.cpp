// Обучение индексатора DSA: потеря KL между основным вниманием и индексатором
// (отчёт DeepSeek-V3.2-Exp, раздел 2.1, формулы 3 и 4).
//
// Ожидаемое написано циклами по формулам, а не через код слоя.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;

llm::nn::ModelConfig train_config(int64_t topk, float coef) {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 12;
  config.n_layers = 2;
  config.n_heads = 3;
  config.n_kv_heads = 3;
  config.max_seq_len = 16;
  config.ffn_hidden = 16;
  config.rope_theta = 50.0f;
  config.mla_kv_rank = 5;
  config.mla_q_rank = 6;
  config.mla_nope_dim = 4;
  config.mla_rope_dim = 2;
  config.mla_value_dim = 3;
  config.dsa_topk = topk;
  config.dsa_heads = topk > 0 ? 3 : 0;
  config.dsa_head_dim = topk > 0 ? 6 : 0;
  config.dsa_loss_coef = coef;
  config.validate();
  return config;
}

void fill_params(std::vector<llm::nn::NamedParameter>* params,
                 std::uint64_t seed, float factor) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    llm::nn::NamedParameter& p = (*params)[i];
    if (p.value == nullptr || p.name.find("norm") != std::string::npos) {
      continue;
    }
    llm::Tensor& target = p.value->value();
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
  return llm::Tensor();
}

llm::nn::NamedParameter* find_param(
    std::vector<llm::nn::NamedParameter>* params, const std::string& name) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].name == name) {
      return &(*params)[i];
    }
  }
  return nullptr;
}

std::vector<int32_t> sample_ids(int64_t count) {
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(static_cast<int32_t>((i * 5 + 3) % 16));
  }
  return ids;
}

void rotate_head(std::vector<double>* v, int64_t offset, int64_t rope_dim,
                 double theta, int64_t position) {
  for (int64_t p = 0; p < rope_dim / 2; ++p) {
    const double angle =
        static_cast<double>(position) *
        std::pow(theta, -2.0 * p / static_cast<double>(rope_dim));
    const double a = (*v)[static_cast<std::size_t>(offset + 2 * p)];
    const double b = (*v)[static_cast<std::size_t>(offset + 2 * p + 1)];
    (*v)[static_cast<std::size_t>(offset + 2 * p)] =
        a * std::cos(angle) - b * std::sin(angle);
    (*v)[static_cast<std::size_t>(offset + 2 * p + 1)] =
        a * std::sin(angle) + b * std::cos(angle);
  }
}

// I[b, s, t] по формуле transformers: sum_h (w_h * heads^-0.5) *
// ReLU(dim^-0.5 * q_h . k_t), q и k с поворотом первых rope_dim каналов, ключ
// после LayerNorm.
llm::Tensor reference_scores(const llm::nn::ModelConfig& config,
                             std::vector<llm::nn::NamedParameter>* params,
                             const std::string& prefix,
                             const llm::Tensor& input,
                             const llm::Tensor& q_resid) {
  const int64_t batch = input.dim(0);
  const int64_t seq = input.dim(1);
  const int64_t heads = config.dsa_heads;
  const int64_t dim = config.dsa_head_dim;
  const int64_t rope_dim = config.mla_rope_dim;
  const llm::Tensor wq = weight_of(params, prefix + ".indexer.wq_b.weight");
  const llm::Tensor wk = weight_of(params, prefix + ".indexer.wk.weight");
  const llm::Tensor ww =
      weight_of(params, prefix + ".indexer.weights_proj.weight");
  const llm::Tensor nw = weight_of(params, prefix + ".indexer.k_norm.weight");
  const llm::Tensor nb = weight_of(params, prefix + ".indexer.k_norm.bias");
  const double theta = static_cast<double>(config.rope_theta);
  llm::Tensor out = llm::Tensor::zeros(llm::Shape({batch, seq, seq}));
  for (int64_t b = 0; b < batch; ++b) {
    std::vector<std::vector<double>> q(static_cast<std::size_t>(seq));
    std::vector<std::vector<double>> k(static_cast<std::size_t>(seq));
    std::vector<std::vector<double>> w(static_cast<std::size_t>(seq));
    for (int64_t s = 0; s < seq; ++s) {
      const std::size_t at = static_cast<std::size_t>(s);
      q[at].assign(static_cast<std::size_t>(heads * dim), 0.0);
      for (int64_t o = 0; o < heads * dim; ++o) {
        for (int64_t i = 0; i < config.mla_q_rank; ++i) {
          q[at][static_cast<std::size_t>(o)] += q_resid(b, s, i) * wq(i, o);
        }
      }
      k[at].assign(static_cast<std::size_t>(dim), 0.0);
      for (int64_t o = 0; o < dim; ++o) {
        for (int64_t i = 0; i < config.d_model; ++i) {
          k[at][static_cast<std::size_t>(o)] += input(b, s, i) * wk(i, o);
        }
      }
      double mean = 0.0;
      for (int64_t o = 0; o < dim; ++o) {
        mean += k[at][static_cast<std::size_t>(o)];
      }
      mean /= static_cast<double>(dim);
      double var = 0.0;
      for (int64_t o = 0; o < dim; ++o) {
        const double d = k[at][static_cast<std::size_t>(o)] - mean;
        var += d * d;
      }
      var /= static_cast<double>(dim);
      for (int64_t o = 0; o < dim; ++o) {
        k[at][static_cast<std::size_t>(o)] =
            (k[at][static_cast<std::size_t>(o)] - mean) /
                std::sqrt(var + 1e-6) * nw.data()[o] +
            nb.data()[o];
      }
      w[at].assign(static_cast<std::size_t>(heads), 0.0);
      for (int64_t h = 0; h < heads; ++h) {
        for (int64_t i = 0; i < config.d_model; ++i) {
          w[at][static_cast<std::size_t>(h)] += input(b, s, i) * ww(i, h);
        }
      }
      for (int64_t h = 0; h < heads; ++h) {
        rotate_head(&q[at], h * dim, rope_dim, theta, s);
      }
      rotate_head(&k[at], 0, rope_dim, theta, s);
    }
    for (int64_t s = 0; s < seq; ++s) {
      for (int64_t t = 0; t < seq; ++t) {
        double total = 0.0;
        for (int64_t h = 0; h < heads; ++h) {
          double dot = 0.0;
          for (int64_t i = 0; i < dim; ++i) {
            dot += q[static_cast<std::size_t>(s)]
                    [static_cast<std::size_t>(h * dim + i)] *
                   k[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)];
          }
          const double activated =
              std::max(0.0, dot / std::sqrt(static_cast<double>(dim)));
          total += w[static_cast<std::size_t>(s)][static_cast<std::size_t>(h)] /
                   std::sqrt(static_cast<double>(heads)) * activated;
        }
        out(b, s, t) = static_cast<float>(total);
      }
    }
  }
  return out;
}

// KL(p || softmax(I)) на допустимых позициях, усреднённый по строкам.
double reference_kl(const llm::Tensor& scores, const llm::Tensor& allowed,
                    const llm::Tensor& target) {
  const int64_t batch = scores.dim(0);
  const int64_t seq = scores.dim(1);
  double total = 0.0;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t s = 0; s < seq; ++s) {
      double top = -1e300;
      for (int64_t t = 0; t < seq; ++t) {
        if (allowed(b, s, t) > 0.5f) {
          top = std::max(top, static_cast<double>(scores(b, s, t)));
        }
      }
      double norm = 0.0;
      for (int64_t t = 0; t < seq; ++t) {
        if (allowed(b, s, t) > 0.5f) {
          norm += std::exp(scores(b, s, t) - top);
        }
      }
      for (int64_t t = 0; t < seq; ++t) {
        const double p = target(b, s, t);
        if (p > 0.0) {
          const double log_q = scores(b, s, t) - top - std::log(norm);
          total += p * (std::log(p) - log_q);
        }
      }
    }
  }
  return total / static_cast<double>(batch * seq);
}

}  // namespace

LLM_TEST(DsaTrain, ScoresAndLossMatchFormulasWrittenWithLoops) {
  double worst_scores = 0.0;
  double worst_loss = 0.0;
  for (int dense = 0; dense < 2; ++dense) {
    const llm::nn::ModelConfig config = train_config(3, 1.0f);
    llm::Rng rng(301);
    llm::nn::LatentAttention layer(config, &rng);
    std::vector<llm::nn::NamedParameter> params;
    layer.collect("attn", &params);
    fill_params(&params, 6000, 0.8f);
    layer.set_dense(dense == 1);
    const int64_t seq = 9;
    const llm::Tensor input =
        random_tensor(llm::Shape({2, seq, config.d_model}), 51, -1.5f, 1.5f);
    llm::nn::IndexTrace trace;
    trace.detailed = true;
    layer.forward(Var::constant(input), 0, nullptr, 0, nullptr, &trace);
    LLM_CHECK_EQ(trace.records.size(), static_cast<std::size_t>(1));
    const llm::nn::IndexRecord& record = trace.records[0];

    const llm::Tensor want =
        reference_scores(config, &params, "attn", input, record.q_resid);
    double gap = 0.0;
    double scale = 0.0;
    for (int64_t i = 0; i < want.numel(); ++i) {
      scale = std::max(scale, static_cast<double>(std::fabs(want.data()[i])));
      gap = std::max(gap, static_cast<double>(std::fabs(
                              record.scores.data()[i] - want.data()[i])));
    }
    LLM_CHECK_MSG(scale > 1e-2, "оценки почти нулевые");
    worst_scores = std::max(worst_scores, gap / scale);

    // Допустимые позиции: при плотном внимании — все видимые; при выборе —
    // ровно topk видимых (у строк длиннее topk) либо все.
    for (int64_t b = 0; b < 2; ++b) {
      for (int64_t s = 0; s < seq; ++s) {
        int64_t count = 0;
        for (int64_t t = 0; t < seq; ++t) {
          if (record.allowed(b, s, t) > 0.5f) {
            ++count;
            LLM_CHECK_MSG(t <= s, "допустима будущая позиция");
          }
        }
        const int64_t visible = s + 1;
        const int64_t expected_count =
            dense == 1 ? visible : std::min<int64_t>(visible, 3);
        LLM_CHECK_EQ(count, expected_count);
      }
    }

    const double expected =
        reference_kl(record.scores, record.allowed, record.target);
    const double got = *record.loss.value().data();
    worst_loss = std::max(worst_loss, std::fabs(got - expected));
    LLM_CHECK_MSG(got > 1e-4, "потеря почти нулевая — сверять нечего");
  }
  std::fprintf(stderr, "  DSA, обучение: оценки %.3e, потеря %.3e\n",
               worst_scores, worst_loss);
  LLM_CHECK_MSG(worst_scores < 1e-5, "оценки расходятся на " << worst_scores);
  LLM_CHECK_MSG(worst_loss < 1e-5, "потеря расходится на " << worst_loss);
}

LLM_TEST(DsaTrain, TargetIsHeadAverageOfAttentionOnAllowedPositions) {
  const llm::nn::ModelConfig config = train_config(3, 1.0f);
  llm::Rng rng(302);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_params(&params, 6100, 0.8f);
  const int64_t seq = 9;
  const llm::Tensor input =
      random_tensor(llm::Shape({2, seq, config.d_model}), 52, -1.5f, 1.5f);
  llm::nn::IndexTrace trace;
  trace.detailed = true;
  layer.forward(Var::constant(input), 0, nullptr, 0, nullptr, &trace);
  const llm::nn::IndexRecord& record = trace.records[0];
  const int64_t heads = config.n_heads;
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t s = 0; s < seq; ++s) {
      double row = 0.0;
      for (int64_t t = 0; t < seq; ++t) {
        double mean = 0.0;
        for (int64_t h = 0; h < heads; ++h) {
          mean += record.attention((b * heads + h), s, t);
        }
        mean /= static_cast<double>(heads);
        LLM_CHECK_MSG(std::fabs(record.target(b, s, t) - mean) < 1e-6,
                      "цель не равна среднему по головам");
        // При выборе внимание вне допустимых позиций нулевое.
        if (record.allowed(b, s, t) < 0.5f) {
          LLM_CHECK(record.target(b, s, t) == 0.0f);
        }
        row += record.target(b, s, t);
      }
      LLM_CHECK_MSG(std::fabs(row - 1.0) < 1e-5, "строка цели не единичная");
    }
  }
}

LLM_TEST(DsaTrain, SignalsAreSeparatedBetweenMainModelAndIndexer) {
  // Основная модель получает градиент только от языковой потери, индексатор —
  // только от потери индексатора (отчёт, 2.1: «training signal of the indexer
  // is from only L_I»).
  const std::vector<int32_t> ids = sample_ids(2 * 10);
  const llm::nn::ModelConfig base = train_config(3, 0.0f);
  const llm::nn::ModelConfig one = train_config(3, 1.0f);
  const llm::nn::ModelConfig two = train_config(3, 2.0f);

  llm::nn::Model plain(base, 71);
  llm::nn::Model first(one, 71);
  llm::nn::Model second(two, 71);
  std::vector<llm::nn::NamedParameter> source = first.parameters();
  fill_params(&source, 7000, 0.8f);
  const auto copy_into = [&](llm::nn::Model* target) {
    std::vector<llm::nn::NamedParameter> to = target->parameters();
    for (std::size_t i = 0; i < to.size(); ++i) {
      llm::nn::NamedParameter* from = find_param(&source, to[i].name);
      LLM_CHECK_MSG(from != nullptr, to[i].name);
      to[i].value->value() = from->value->value();
    }
  };
  copy_into(&plain);
  copy_into(&second);

  const auto gradients = [&](llm::nn::Model* model) {
    std::vector<llm::nn::NamedParameter> params = model->parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      params[i].value->zero_grad();
    }
    model->loss(ids, 2, 10).backward();
    return params;
  };
  std::vector<llm::nn::NamedParameter> g0 = gradients(&plain);
  std::vector<llm::nn::NamedParameter> g1 = gradients(&first);
  std::vector<llm::nn::NamedParameter> g2 = gradients(&second);

  int64_t main_compared = 0;
  int64_t indexer_compared = 0;
  double indexer_mass = 0.0;
  for (std::size_t i = 0; i < g1.size(); ++i) {
    const std::string& name = g1[i].name;
    const bool indexer = name.find(".indexer.") != std::string::npos;
    const Var* a = g1[i].value;
    const llm::nn::NamedParameter* ref = find_param(&g0, name);
    const llm::nn::NamedParameter* twice = find_param(&g2, name);
    LLM_CHECK(twice != nullptr);
    if (indexer) {
      // Градиент индексатора пропорционален весу потери: языковая потеря в
      // нём не участвует, иначе удвоение веса не удвоило бы градиент.
      LLM_CHECK_MSG(a->grad().defined() && twice->value->grad().defined(),
                    "у индексатора нет градиента: " << name);
      for (int64_t k = 0; k < a->grad().numel(); ++k) {
        LLM_CHECK_MSG(
            twice->value->grad().data()[k] == 2.0f * a->grad().data()[k],
            name << " [" << k << "]");
        indexer_mass += std::fabs(a->grad().data()[k]);
      }
      ++indexer_compared;
    } else {
      // Градиент основной модели не зависит от индексатора: побитово тот же,
      // что у модели без обучения индексатора.
      LLM_CHECK(ref != nullptr);
      if (!ref->value->grad().defined()) {
        LLM_CHECK_MSG(!a->grad().defined(), name);
        continue;
      }
      LLM_CHECK_MSG(a->grad().defined(), name);
      for (int64_t k = 0; k < a->grad().numel(); ++k) {
        LLM_CHECK_MSG(a->grad().data()[k] == ref->value->grad().data()[k],
                      name << " [" << k << "]");
        LLM_CHECK_MSG(twice->value->grad().data()[k] == a->grad().data()[k],
                      name << " [" << k << "] при другом весе");
      }
      ++main_compared;
    }
  }
  LLM_CHECK_MSG(main_compared > 10, "основных параметров сравнено мало");
  // У двух слоёв: wq_b, wk, weights_proj, вес и сдвиг нормировки.
  LLM_CHECK_EQ(indexer_compared, static_cast<int64_t>(10));
  LLM_CHECK_MSG(indexer_mass > 1e-6, "градиент индексатора нулевой");
}

LLM_TEST(DsaTrain, WarmupIsDenseAndGivesMainModelNoGradient) {
  const std::vector<int32_t> ids = sample_ids(2 * 10);
  const llm::nn::ModelConfig sparse = train_config(3, 1.0f);
  llm::nn::ModelConfig dense_config = train_config(0, 0.0f);
  dense_config.dsa_heads = 0;
  dense_config.dsa_head_dim = 0;
  dense_config.validate();

  llm::nn::Model model(sparse, 72);
  llm::nn::Model dense(dense_config, 72);
  std::vector<llm::nn::NamedParameter> source = model.parameters();
  fill_params(&source, 7100, 0.8f);
  std::vector<llm::nn::NamedParameter> to = dense.parameters();
  for (std::size_t i = 0; i < to.size(); ++i) {
    llm::nn::NamedParameter* from = find_param(&source, to[i].name);
    LLM_CHECK_MSG(from != nullptr, to[i].name);
    to[i].value->value() = from->value->value();
  }

  const llm::Tensor sparse_logits =
      model.forward(ids, 2, 10).value().contiguous();
  const llm::Tensor dense_logits =
      dense.forward(ids, 2, 10).value().contiguous();
  LLM_EXPECT_THROWS(dense.set_dsa_warmup(true));

  model.set_dsa_warmup(true);
  LLM_CHECK(model.dsa_warmup());
  const llm::Tensor warm_logits =
      model.forward(ids, 2, 10).value().contiguous();
  bool differs = false;
  for (int64_t i = 0; i < dense_logits.numel(); ++i) {
    LLM_CHECK_MSG(warm_logits.data()[i] == dense_logits.data()[i],
                  "разогрев не плотный: " << i);
    differs = differs || sparse_logits.data()[i] != dense_logits.data()[i];
  }
  LLM_CHECK_MSG(differs, "выбор не отличается от плотного — сравнение пустое");

  std::vector<llm::nn::NamedParameter> all = model.parameters();
  for (std::size_t i = 0; i < all.size(); ++i) {
    all[i].value->zero_grad();
  }
  llm::nn::ForwardStats stats;
  model.loss(ids, 2, 10, &stats).backward();
  LLM_CHECK(stats.index_kl > 0.0f);
  int64_t with_gradient = 0;
  for (std::size_t i = 0; i < all.size(); ++i) {
    const bool indexer = all[i].name.find(".indexer.") != std::string::npos;
    const llm::Tensor& grad = all[i].value->grad();
    bool nonzero = false;
    if (grad.defined()) {
      for (int64_t k = 0; k < grad.numel(); ++k) {
        nonzero = nonzero || grad.data()[k] != 0.0f;
      }
    }
    if (indexer) {
      with_gradient += nonzero ? 1 : 0;
    } else {
      LLM_CHECK_MSG(!nonzero, "градиент у основного параметра "
                                  << all[i].name << " при разогреве");
    }
  }
  LLM_CHECK_MSG(with_gradient >= 8,
                "градиент получили лишь " << with_gradient << " параметров");
  // Выключение возвращает выбор.
  model.set_dsa_warmup(false);
  const llm::Tensor again = model.forward(ids, 2, 10).value().contiguous();
  for (int64_t i = 0; i < again.numel(); ++i) {
    LLM_CHECK(again.data()[i] == sparse_logits.data()[i]);
  }
}

LLM_TEST(DsaTrain, TrainingTheIndexerMovesSelectionTowardAttentionMass) {
  // Разогрев по-настоящему учит: потеря падает, а доля основного внимания,
  // попавшая в top-k индексатора, растёт.
  const llm::nn::ModelConfig config = train_config(3, 1.0f);
  llm::nn::Model model(config, 73);
  std::vector<llm::nn::NamedParameter> all = model.parameters();
  fill_params(&all, 7200, 0.8f);
  model.set_dsa_warmup(true);
  const std::vector<int32_t> ids = sample_ids(2 * 12);

  const auto kl_now = [&]() {
    llm::nn::ForwardStats stats;
    const llm::autograd::NoGradGuard no_grad;
    model.loss(ids, 2, 12, &stats);
    return static_cast<double>(stats.index_kl);
  };
  const double before = kl_now();
  std::vector<llm::nn::NamedParameter> mine = model.indexer_parameters();
  LLM_CHECK_EQ(mine.size(), static_cast<std::size_t>(10));
  const float rate = 0.05f;
  for (int step = 0; step < 150; ++step) {
    for (std::size_t i = 0; i < mine.size(); ++i) {
      mine[i].value->zero_grad();
    }
    model.loss(ids, 2, 12).backward();
    for (std::size_t i = 0; i < mine.size(); ++i) {
      const llm::Tensor grad = mine[i].value->grad();
      if (!grad.defined()) {
        continue;
      }
      llm::Tensor& weight = mine[i].value->value();
      for (int64_t k = 0; k < weight.numel(); ++k) {
        weight.data()[k] -= rate * grad.data()[k];
      }
    }
  }
  const double after = kl_now();
  std::fprintf(stderr, "  DSA, разогрев: KL %.4f -> %.4f\n", before, after);
  LLM_CHECK_MSG(before > 0.05, "стартовая потеря мала: " << before);
  // Допуск — по измерению (печатается выше): падение заметно больше половины.
  LLM_CHECK_MSG(after < 0.5 * before,
                "потеря не упала: " << before << " -> " << after);
}

LLM_TEST(DsaTrain, ConfigAndCheckpointKeepTheCoefficient) {
  const llm::nn::ModelConfig config = train_config(3, 0.7f);
  LLM_CHECK(config.to_string().find("dsa_loss=0.7") != std::string::npos);
  llm::nn::ModelConfig other = config;
  LLM_CHECK(other == config);
  other.dsa_loss_coef = 0.5f;
  LLM_CHECK(!(other == config));

  llm::nn::ModelConfig bad = config;
  bad.dsa_loss_coef = -1.0f;
  LLM_EXPECT_THROWS(bad.validate());
  bad = train_config(0, 0.0f);
  bad.dsa_heads = 0;
  bad.dsa_head_dim = 0;
  bad.dsa_loss_coef = 1.0f;  // без DSA вес ни на что не влияет
  LLM_EXPECT_THROWS(bad.validate());

  llm::nn::Model source(config, 74);
  const std::string path = "/tmp/llm_dsa_train.bin";
  llm::serialize::save_checkpoint(path, &source, 5);
  llm::nn::Model restored(config, 1);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &restored),
               static_cast<int64_t>(5));
  LLM_CHECK(restored.config() == config);
  // Индексатор после загрузки остаётся обучаемым.
  LLM_CHECK_EQ(restored.indexer_parameters().size(),
               static_cast<std::size_t>(10));
  std::remove(path.c_str());

  // Без веса потери индексатор не обучаем (прежнее поведение).
  llm::nn::Model frozen(train_config(3, 0.0f), 75);
  LLM_CHECK_EQ(frozen.indexer_parameters().size(), static_cast<std::size_t>(0));
}

LLM_TEST(DsaTrain, LossIsReportedWithoutGradientAndMatchesWithGradient) {
  const llm::nn::ModelConfig config = train_config(3, 1.0f);
  llm::nn::Model model(config, 76);
  std::vector<llm::nn::NamedParameter> all = model.parameters();
  fill_params(&all, 7300, 0.8f);
  const std::vector<int32_t> ids = sample_ids(2 * 10);
  llm::nn::ForwardStats with_grad;
  model.loss(ids, 2, 10, &with_grad);
  llm::nn::ForwardStats without;
  {
    const llm::autograd::NoGradGuard no_grad;
    model.loss(ids, 2, 10, &without);
  }
  LLM_CHECK(with_grad.index_kl > 0.0f);
  LLM_CHECK(with_grad.index_kl == without.index_kl);
}

LLM_TEST(DsaTrain, ModelLossIsLanguageLossPlusWeightedMeanOverLayers) {
  const llm::nn::ModelConfig plain_config = train_config(3, 0.0f);
  const llm::nn::ModelConfig config = train_config(3, 0.5f);
  llm::nn::Model plain(plain_config, 77);
  llm::nn::Model model(config, 77);
  std::vector<llm::nn::NamedParameter> source = model.parameters();
  fill_params(&source, 7400, 0.8f);
  std::vector<llm::nn::NamedParameter> to = plain.parameters();
  for (std::size_t i = 0; i < to.size(); ++i) {
    to[i].value->value() = find_param(&source, to[i].name)->value->value();
  }
  const std::vector<int32_t> ids = sample_ids(2 * 10);

  // Потери слоёв, снятые отдельно, через след.
  llm::nn::IndexTrace trace;
  model.hidden_states(ids, 2, 10, 0, nullptr, nullptr, nullptr, nullptr,
                      &trace);
  LLM_CHECK_EQ(trace.records.size(), static_cast<std::size_t>(2));
  const double first = *trace.records[0].loss.value().data();
  const double second = *trace.records[1].loss.value().data();
  LLM_CHECK_MSG(first > 1e-3 && second > 1e-3 && first != second,
                "потери слоёв: " << first << " " << second);

  llm::nn::ForwardStats stats;
  const double total = *model.loss(ids, 2, 10, &stats).value().data();
  const double language = *plain.loss(ids, 2, 10).value().data();
  LLM_CHECK_MSG(std::fabs(stats.index_kl - 0.5 * (first + second)) < 1e-6,
                "средняя потеря индексатора " << stats.index_kl);
  LLM_CHECK_MSG(
      std::fabs(total - language - 0.5 * 0.5 * (first + second)) < 1e-5,
      "полная потеря " << total << " при языковой " << language);
}

LLM_TEST(DsaTrain, NoTraceWithCacheAndMtpBlocksAreTrained) {
  const llm::nn::ModelConfig config = train_config(3, 1.0f);
  llm::Rng rng(303);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_params(&params, 6200, 0.8f);
  {
    // С кэшем (генерация) потеря не собирается: градиента там нет, а записи
    // индексатора не имели бы смысла.
    llm::nn::KvCache cache(config, 1);
    const llm::autograd::NoGradGuard no_grad;
    llm::nn::IndexTrace trace;
    layer.forward(Var::constant(random_tensor(
                      llm::Shape({1, 4, config.d_model}), 53, -1.0f, 1.0f)),
                  0, &cache, 0, nullptr, &trace);
    LLM_CHECK_EQ(trace.records.size(), static_cast<std::size_t>(0));
  }

  llm::nn::ModelConfig with_mtp = train_config(3, 1.0f);
  with_mtp.mtp_depth = 1;
  with_mtp.mtp_loss_coef = 0.3f;
  with_mtp.validate();
  llm::nn::Model model(with_mtp, 78);
  std::vector<llm::nn::NamedParameter> all = model.parameters();
  fill_params(&all, 7500, 0.8f);
  for (std::size_t i = 0; i < all.size(); ++i) {
    all[i].value->zero_grad();
  }
  model.loss(sample_ids(2 * 10), 2, 10).backward();
  int64_t mtp_indexer_with_gradient = 0;
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].name.find("mtp") != std::string::npos &&
        all[i].name.find(".indexer.") != std::string::npos) {
      const llm::Tensor& grad = all[i].value->grad();
      bool nonzero = false;
      if (grad.defined()) {
        for (int64_t k = 0; k < grad.numel(); ++k) {
          nonzero = nonzero || grad.data()[k] != 0.0f;
        }
      }
      mtp_indexer_with_gradient += nonzero ? 1 : 0;
    }
  }
  LLM_CHECK_MSG(mtp_indexer_with_gradient >= 4,
                "у индексатора блока MTP градиент получили лишь "
                    << mtp_indexer_with_gradient << " параметров");
}
