// Слой RG-LRU (Griffin, RecurrentGemma).
//
// Эталон — наивная реализация прямо в тесте, в double и по тексту
// modeling_recurrent_gemma.py (RecurrentGemmaRglru,
// RecurrentGemmaRecurrentBlock; прочитан), а не вызов тех же функций модели.

#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/config.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::LinearKind;
using llm::nn::LinearState;
using llm::nn::ModelConfig;
using llm::nn::NamedParameter;
using llm::nn::RgLru;
using llm::testing::random_tensor;

ModelConfig layer_config() {
  ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 16;
  config.n_layers = 3;
  config.n_heads = 4;  // четыре блока гейтов по четыре канала
  config.n_kv_heads = 1;
  config.ffn_hidden = 24;
  config.max_seq_len = 32;
  config.full_attention_period = 3;
  config.linear_kind = LinearKind::kRgLru;
  config.linear_conv_kernel = 4;
  config.validate();
  return config;
}

// Модель в духе RecurrentGemma: рекуррентные слои и внимание с окном, один
// ключевой канал (MQA), частичный поворот, GeGLU со свободными членами,
// свободный член у выходной проекции, множитель входа, предел логитов.
ModelConfig model_config() {
  ModelConfig config = layer_config();
  config.ffn = llm::nn::FfnKind::kGeGlu;
  config.ffn_bias = true;
  config.attention_out_bias = true;
  config.zero_centered_norm = true;
  config.scale_embeddings = true;
  config.embedding_multiplier_bf16 = true;
  config.rope_rotary_dim = 2;
  config.sliding_window = 5;
  config.final_logit_softcap = 30.0f;
  config.validate();
  return config;
}

std::map<std::string, Tensor*> by_name(std::vector<NamedParameter>* params) {
  std::map<std::string, Tensor*> out;
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].value != nullptr) {
      out[(*params)[i].name] = &(*params)[i].value->value();
    }
  }
  return out;
}

void randomize(std::vector<NamedParameter>* params, std::uint64_t seed) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    Tensor& target = (*params)[i].value->value();
    // Параметр скорости забывания берётся там, где он живёт у настоящей
    // модели: softplus около 0.05-0.15, то есть a заметно ближе к единице, чем
    // при значениях около нуля. Иначе sqrt(1 - a^2) почти равен единице, и
    // сброс на позиции ноль в выходе не виден.
    const bool forgetting =
        (*params)[i].name.find("recurrent_param") != std::string::npos;
    const Tensor values =
        forgetting ? random_tensor(target.shape(), ++seed, -4.0f, -2.0f)
                   : random_tensor(target.shape(), ++seed, -0.6f, 0.6f);
    for (int64_t k = 0; k < target.numel(); ++k) {
      target.data()[k] = values.data()[k];
    }
  }
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double softplus(double x) { return std::log1p(std::exp(x)); }
double gelu_tanh(double x) {
  return 0.5 * x *
         (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
}

// Один пример, вся последовательность. reset — первый шаг сбрасывает состояние
// (позиция ноль). Возвращает (seq, d).
std::vector<std::vector<double>> reference_layer(
    const std::map<std::string, Tensor*>& w, const std::string& p,
    const std::vector<std::vector<double>>& input, bool reset, int64_t blocks,
    int64_t kernel) {
  const int64_t seq = static_cast<int64_t>(input.size());
  const int64_t d = static_cast<int64_t>(input[0].size());
  const Tensor& wy = *w.at(p + ".linear_y.weight");
  const Tensor& by = *w.at(p + ".linear_y.bias");
  const Tensor& wx = *w.at(p + ".linear_x.weight");
  const Tensor& bx = *w.at(p + ".linear_x.bias");
  const Tensor& wo = *w.at(p + ".linear_out.weight");
  const Tensor& bo = *w.at(p + ".linear_out.bias");
  const Tensor& conv = *w.at(p + ".conv");
  const Tensor& conv_bias = *w.at(p + ".conv_bias");
  const Tensor& wi = *w.at(p + ".input_gate");
  const Tensor& bi = *w.at(p + ".input_gate_bias");
  const Tensor& wr = *w.at(p + ".recurrent_gate");
  const Tensor& br = *w.at(p + ".recurrent_gate_bias");
  const Tensor& param = *w.at(p + ".recurrent_param");
  const int64_t width = wy.dim(1);
  const int64_t bw = width / blocks;

  std::vector<std::vector<double>> y(seq, std::vector<double>(width));
  std::vector<std::vector<double>> xb(seq, std::vector<double>(width));
  for (int64_t t = 0; t < seq; ++t) {
    for (int64_t c = 0; c < width; ++c) {
      double ay = by(c);
      double ax = bx(c);
      for (int64_t k = 0; k < d; ++k) {
        ay += input[t][k] * wy(k, c);
        ax += input[t][k] * wx(k, c);
      }
      y[t][c] = gelu_tanh(ay);
      xb[t][c] = ax;
    }
  }
  std::vector<double> state(width, 0.0);
  std::vector<std::vector<double>> out(seq, std::vector<double>(d, 0.0));
  for (int64_t t = 0; t < seq; ++t) {
    std::vector<double> conv_out(width);
    for (int64_t c = 0; c < width; ++c) {
      double sum = conv_bias(c);
      for (int64_t k = 0; k < kernel; ++k) {
        const int64_t source = t - (kernel - 1) + k;
        if (source >= 0) {
          sum += static_cast<double>(conv(c, k)) * xb[source][c];
        }
      }
      conv_out[c] = sum;
    }
    const bool first = reset && t == 0;
    std::vector<double> mixed(width);
    for (int64_t c = 0; c < width; ++c) {
      const int64_t h = c / bw;
      const int64_t o = c % bw;
      double gi = bi(h, o);
      double gr = br(h, o);
      for (int64_t j = 0; j < bw; ++j) {
        gi += conv_out[h * bw + j] * wi(h, j, o);
        gr += conv_out[h * bw + j] * wr(h, j, o);
      }
      const double input_gate = sigmoid(gi);
      const double recurrent_gate = sigmoid(gr);
      const double log_a = -8.0 * recurrent_gate * softplus(param(c));
      const double a = std::exp(log_a);
      const double a_square = std::exp(2.0 * log_a);
      const double multiplier = first ? 1.0 : std::sqrt(1.0 - a_square);
      const double decay = first ? 0.0 : a;
      state[c] = decay * state[c] + multiplier * (conv_out[c] * input_gate);
      mixed[c] = state[c] * y[t][c];
    }
    for (int64_t k = 0; k < d; ++k) {
      double sum = bo(k);
      for (int64_t c = 0; c < width; ++c) sum += mixed[c] * wo(c, k);
      out[t][k] = sum;
    }
  }
  return out;
}

std::vector<std::vector<double>> rows_of(const Tensor& input, int64_t item) {
  std::vector<std::vector<double>> rows(
      static_cast<std::size_t>(input.dim(1)),
      std::vector<double>(static_cast<std::size_t>(input.dim(2))));
  for (int64_t t = 0; t < input.dim(1); ++t) {
    for (int64_t k = 0; k < input.dim(2); ++k) {
      rows[static_cast<std::size_t>(t)][static_cast<std::size_t>(k)] =
          input(item, t, k);
    }
  }
  return rows;
}

double max_difference(const Tensor& actual,
                      const std::vector<std::vector<double>>& expected,
                      int64_t item) {
  double worst = 0.0;
  for (int64_t t = 0; t < static_cast<int64_t>(expected.size()); ++t) {
    for (int64_t k = 0; k < static_cast<int64_t>(expected[t].size()); ++k) {
      worst = std::max(
          worst,
          std::fabs(static_cast<double>(actual(item, t, k)) - expected[t][k]));
    }
  }
  return worst;
}

}  // namespace

LLM_TEST(RgLru, LayerMatchesIndependentReference) {
  const ModelConfig config = layer_config();
  llm::Rng rng(41);
  RgLru layer(config, &rng);
  std::vector<NamedParameter> params;
  layer.collect("rg", &params);
  randomize(&params, 700);
  const auto weights = by_name(&params);

  const Tensor input = random_tensor(llm::Shape({2, 9, 16}), 701, -1.0f, 1.0f);
  const Var output = layer.forward(Var::constant(input), 0);
  LLM_CHECK(output.value().shape() == input.shape());

  double worst = 0.0;
  double signal = 0.0;
  for (int64_t item = 0; item < 2; ++item) {
    const auto expected = reference_layer(weights, "rg", rows_of(input, item),
                                          true, 4, config.linear_conv_kernel);
    worst = std::max(worst, max_difference(output.value(), expected, item));
    for (int64_t t = 0; t < 9; ++t) {
      for (int64_t k = 0; k < 16; ++k) {
        signal = std::max(signal, std::fabs(expected[t][k]));
      }
    }
  }
  std::printf("  RG-LRU против эталона: расхождение %.3g при размахе %.3g\n",
              worst, signal);
  // Размах выхода — не пустяк: проверка не должна проходить на нулях.
  LLM_CHECK_MSG(signal > 0.05, "выход слишком мал для проверки: " << signal);
  LLM_CHECK_MSG(worst < 1.5e-6, "расхождение с эталоном " << worst);

  // Сброс — часть вычисления: тот же слой без сброса на позиции ноль даёт
  // другое, и эталон без сброса это показывает. Страж от пустоты.
  const auto no_reset = reference_layer(weights, "rg", rows_of(input, 0), false,
                                        4, config.linear_conv_kernel);
  LLM_CHECK_MSG(max_difference(output.value(), no_reset, 0) > 100.0 * worst &&
                    max_difference(output.value(), no_reset, 0) > 1e-3,
                "сброс на позиции ноль ничего не меняет в эталоне");
}

LLM_TEST(RgLru, ResetAtPositionZeroIgnoresIncomingState) {
  // Позиция ноль — начало документа: состояние, пришедшее извне, не читается
  // (a = 0 на первом шаге). Так у них reset по position_ids == 0.
  const ModelConfig config = layer_config();
  llm::Rng rng(45);
  RgLru layer(config, &rng);
  std::vector<NamedParameter> params;
  layer.collect("rg", &params);
  randomize(&params, 740);
  llm::autograd::NoGradGuard no_grad;
  const Tensor input = random_tensor(llm::Shape({1, 4, 16}), 741, -1.0f, 1.0f);
  LinearState state;
  state.recurrent = random_tensor(llm::Shape({1, 16}), 742, -3.0f, 3.0f);
  const Var clean = layer.forward(Var::constant(input), 0);
  const Var with_state = layer.forward(Var::constant(input), 0, state);
  for (int64_t i = 0; i < clean.value().numel(); ++i) {
    LLM_CHECK_MSG(clean.value().data()[i] == with_state.value().data()[i],
                  "состояние вошло в позицию ноль");
  }
  // А со сдвигом позиции то же состояние уже читается: страж от пустоты.
  const Var shifted = layer.forward(Var::constant(input), 2, state);
  const Var shifted_clean = layer.forward(Var::constant(input), 2);
  double gap = 0.0;
  for (int64_t i = 0; i < shifted.value().numel(); ++i) {
    gap = std::max(
        gap, std::fabs(static_cast<double>(shifted.value().data()[i] -
                                           shifted_clean.value().data()[i])));
  }
  LLM_CHECK_MSG(gap > 1e-3, "состояние не влияет и со сдвигом: " << gap);
}

LLM_TEST(RgLru, SaturatedForgetKeepsGradientsFinite) {
  // Параметр скорости забывания очень мал: a округляется до единицы, и
  // 1 - a^2 равно нулю. У обычного корня производная там бесконечна, и
  // градиенты стали бы NaN; ограниченная (до 1000) держит их конечными.
  const ModelConfig config = layer_config();
  llm::Rng rng(46);
  RgLru layer(config, &rng);
  std::vector<NamedParameter> params;
  layer.collect("rg", &params);
  randomize(&params, 750);
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find("recurrent_param") != std::string::npos) {
      Tensor& value = params[i].value->value();
      for (int64_t k = 0; k < value.numel(); ++k) value.data()[k] = -25.0f;
    }
  }
  const Tensor input = random_tensor(llm::Shape({1, 6, 16}), 751, -1.0f, 1.0f);
  const Var x = Var::leaf(input.clone(), true, "x");
  llm::autograd::sum_all(layer.forward(x, 0)).backward();
  for (int64_t i = 0; i < x.grad().numel(); ++i) {
    LLM_CHECK_MSG(std::isfinite(x.grad().data()[i]),
                  "градиент по входу не конечен: " << x.grad().data()[i]);
  }
  // Непустота: градиент не нулевой, а значит, срез действительно сработал.
  double largest = 0.0;
  for (int64_t i = 0; i < x.grad().numel(); ++i) {
    largest =
        std::max(largest, static_cast<double>(std::fabs(x.grad().data()[i])));
  }
  LLM_CHECK_MSG(largest > 1e-3, "градиент нулевой: " << largest);
}

LLM_TEST(RgLru, NonzeroOffsetSkipsTheReset) {
  const ModelConfig config = layer_config();
  llm::Rng rng(42);
  RgLru layer(config, &rng);
  std::vector<NamedParameter> params;
  layer.collect("rg", &params);
  randomize(&params, 710);
  const auto weights = by_name(&params);
  const Tensor input = random_tensor(llm::Shape({1, 5, 16}), 711, -1.0f, 1.0f);
  const Var output = layer.forward(Var::constant(input), 3);
  const auto expected = reference_layer(weights, "rg", rows_of(input, 0), false,
                                        4, config.linear_conv_kernel);
  LLM_CHECK_MSG(max_difference(output.value(), expected, 0) < 1.5e-6,
                "со сдвигом позиции расхождение с эталоном без сброса");
}

LLM_TEST(RgLru, StateCarriesSequenceSplitBitExactly) {
  const ModelConfig config = layer_config();
  llm::Rng rng(43);
  RgLru layer(config, &rng);
  std::vector<NamedParameter> params;
  layer.collect("rg", &params);
  randomize(&params, 720);
  llm::autograd::NoGradGuard no_grad;

  const int64_t seq = 9;
  const int64_t split = 4;
  const Tensor input =
      random_tensor(llm::Shape({2, seq, 16}), 721, -1.0f, 1.0f);
  const Var whole = layer.forward(Var::constant(input), 0);

  LinearState middle;
  const Var head = layer.forward(Var::constant(input.slice(1, 0, split)), 0,
                                 LinearState(), &middle);
  LLM_CHECK(middle.recurrent.shape() == llm::Shape({2, 16}));
  LLM_CHECK(middle.window.shape() == llm::Shape({2, 3, 16}));
  const Var tail =
      layer.forward(Var::constant(input.slice(1, split, seq - split)), split,
                    middle, nullptr);
  for (int64_t item = 0; item < 2; ++item) {
    for (int64_t t = 0; t < seq; ++t) {
      for (int64_t k = 0; k < 16; ++k) {
        const float actual = t < split ? head.value()(item, t, k)
                                       : tail.value()(item, t - split, k);
        LLM_CHECK_MSG(whole.value()(item, t, k) == actual,
                      "разрыв изменил результат в (" << item << ", " << t
                                                     << ", " << k << ")");
      }
    }
  }
}

LLM_TEST(RgLru, ModelCacheMatchesFullRecomputeBitExactly) {
  const ModelConfig config = model_config();
  llm::nn::Model model(config, 77);
  llm::autograd::NoGradGuard no_grad;
  llm::nn::KvCache cache(config, 1);
  const std::vector<int32_t> ids = {3, 7, 1, 12, 5, 9, 2, 14};
  int64_t compared = 0;
  for (int64_t t = 0; t < static_cast<int64_t>(ids.size()); ++t) {
    const std::vector<int32_t> one(1, ids[static_cast<std::size_t>(t)]);
    const Var cached = model.forward_last(one, 1, 1, t, &cache);
    const std::vector<int32_t> prefix(ids.begin(),
                                      ids.begin() + static_cast<long>(t) + 1);
    const Var full = model.forward_last(prefix, 1, t + 1, 0, nullptr);
    for (int64_t token = 0; token < config.vocab_size; ++token) {
      LLM_CHECK_MSG(cached.value()(0, token) == full.value()(0, token),
                    "кэш разошёлся с пересчётом на шаге " << t);
      ++compared;
    }
  }
  LLM_CHECK_EQ(compared, static_cast<int64_t>(ids.size()) * config.vocab_size);
}

LLM_TEST(RgLru, ParameterCountMatchesConfig) {
  const ModelConfig config = model_config();
  llm::nn::Model model(config, 78);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());

  // Свободные члены и ширина рекуррентности входят в счёт: без них число
  // разошлось бы.
  ModelConfig narrow = config;
  narrow.lru_width = 8;
  narrow.validate();
  llm::nn::Model narrow_model(narrow, 78);
  LLM_CHECK_EQ(narrow_model.parameter_count(), narrow.parameter_count());
  LLM_CHECK(narrow.parameter_count() != config.parameter_count());

  ModelConfig plain = config;
  plain.ffn_bias = false;
  plain.attention_out_bias = false;
  plain.validate();
  llm::nn::Model plain_model(plain, 78);
  LLM_CHECK_EQ(plain_model.parameter_count(), plain.parameter_count());
  LLM_CHECK(plain.parameter_count() < config.parameter_count());
}

LLM_TEST(RgLru, GradientsMatchNumerical) {
  const ModelConfig config = layer_config();
  llm::Rng rng(44);
  RgLru layer(config, &rng);
  std::vector<NamedParameter> params;
  layer.collect("rg", &params);
  randomize(&params, 730);

  const Tensor input = random_tensor(llm::Shape({1, 5, 16}), 731, -1.0f, 1.0f);
  const Tensor weights =
      random_tensor(llm::Shape({1, 5, 16}), 732, -1.0f, 1.0f);
  const auto loss = [&](const Var& x) {
    const Var out = layer.forward(x, 0);
    return llm::autograd::sum_all(
        llm::autograd::mul(out, Var::constant(weights)));
  };

  // Градиент по входу.
  Var x = Var::leaf(input.clone(), true, "x");
  loss(x).backward();
  Tensor analytic_x = x.grad().clone();

  double worst = 0.0;
  const auto numeric_input = [&](int64_t index) {
    Tensor plus = input.clone();
    Tensor minus = input.clone();
    plus.data()[index] += 1e-2f;
    minus.data()[index] -= 1e-2f;
    llm::autograd::NoGradGuard no_grad;
    const double up = loss(Var::constant(plus)).value().data()[0];
    const double down = loss(Var::constant(minus)).value().data()[0];
    return (up - down) / 2e-2;
  };
  double scale = 0.0;
  for (int64_t i = 0; i < input.numel(); ++i) {
    scale =
        std::max(scale, static_cast<double>(std::fabs(analytic_x.data()[i])));
  }
  for (int64_t i = 0; i < input.numel(); i += 7) {
    worst = std::max(worst, std::fabs(numeric_input(i) - analytic_x.data()[i]) /
                                (scale + 1e-6));
  }
  std::printf(
      "  RG-LRU, градиент по входу: наибольшая относительная ошибка %.3g\n",
      worst);
  LLM_CHECK_MSG(scale > 1e-3, "градиент по входу почти нулевой: " << scale);
  LLM_CHECK_MSG(worst < 1e-4, "градиент по входу: " << worst);

  // Градиенты параметров: по нескольку элементов каждого.
  double printed = 0.0;
  for (std::size_t p = 0; p < params.size(); ++p) {
    for (std::size_t q = 0; q < params.size(); ++q) {
      params[q].value->zero_grad();
    }
    Var xi = Var::constant(input);
    loss(xi).backward();
    Tensor& value = params[p].value->value();
    const Tensor analytic = params[p].value->grad().clone();
    double pscale = 0.0;
    for (int64_t i = 0; i < analytic.numel(); ++i) {
      pscale =
          std::max(pscale, static_cast<double>(std::fabs(analytic.data()[i])));
    }
    LLM_CHECK_MSG(pscale > 1e-4,
                  "градиент параметра " << params[p].name << " нулевой");
    double pworst = 0.0;
    const int64_t stride = std::max<int64_t>(1, value.numel() / 6);
    for (int64_t i = 0; i < value.numel(); i += stride) {
      const float keep = value.data()[i];
      value.data()[i] = keep + 1e-2f;
      double up;
      double down;
      {
        llm::autograd::NoGradGuard no_grad;
        up = loss(Var::constant(input)).value().data()[0];
        value.data()[i] = keep - 1e-2f;
        down = loss(Var::constant(input)).value().data()[0];
      }
      value.data()[i] = keep;
      const double numeric = (up - down) / 2e-2;
      pworst = std::max(
          pworst, std::fabs(numeric - analytic.data()[i]) / (pscale + 1e-6));
    }
    printed = std::max(printed, pworst);
    LLM_CHECK_MSG(pworst < 5e-4,
                  "градиент параметра " << params[p].name << ": " << pworst);
  }
  std::printf("  RG-LRU, градиенты параметров: наибольшая ошибка %.3g\n",
              printed);
}

LLM_TEST(RgLru, EmbeddingMultiplierRoundsToBfloat16) {
  // Корень из 2560 — 50.596; bfloat16 (старшие 16 бит float) даёт шаг 0.25 в
  // [32, 64), и ближайшее значение 50.5. Для 1000: корень 31.6228, шаг 0.125
  // в [16, 32), ближайшее 31.625. Для 16 корень 4 точен.
  ModelConfig config;
  config.scale_embeddings = true;
  config.d_model = 2560;
  LLM_CHECK(config.embedding_multiplier() > 50.59f);
  config.embedding_multiplier_bf16 = true;
  LLM_CHECK(config.embedding_multiplier() == 50.5f);
  config.d_model = 1000;
  LLM_CHECK(config.embedding_multiplier() == 31.625f);
  config.d_model = 16;
  LLM_CHECK(config.embedding_multiplier() == 4.0f);
  // Ровно посередине между двумя значениями bfloat16 — к чётному. Целые больше
  // 256 нужны девятый разряд: 257 лежит между 256 и 258, и чётная мантисса у
  // 256; 259 между 258 и 260, чётная у 260. Корни из квадратов точны.
  config.d_model = 257 * 257;
  LLM_CHECK(config.embedding_multiplier() == 256.0f);
  config.d_model = 259 * 259;
  LLM_CHECK(config.embedding_multiplier() == 260.0f);

  // Округление без самого множителя — бессмыслица, и описание отвергает её.
  ModelConfig bad;
  bad.embedding_multiplier_bf16 = true;
  LLM_EXPECT_THROWS(bad.validate());
}

LLM_TEST(RgLru, ConfigIsValidatedComparedAndSerialized) {
  const ModelConfig config = model_config();

  // Ширина должна делиться на число блоков; поля дельта-правила — нулевые;
  // вид без линейных слоёв — бессмыслица.
  ModelConfig bad = config;
  bad.lru_width = 10;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.linear_value_heads = 2;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.full_attention_period = 0;
  LLM_EXPECT_THROWS(bad.validate());
  bad = layer_config();
  bad.linear_kind = LinearKind::kDeltaRule;
  bad.lru_width = 16;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_experts = 2;
  bad.moe_experts_per_token = 1;
  bad.moe_hidden = 8;
  LLM_EXPECT_THROWS(bad.validate());

  // Описание модели называет новые признаки.
  const std::string text = config.to_string();
  for (const char* part :
       {"rglru=16", "out_bias", "ffn_bias", "embed_bf16", "conv=4"}) {
    LLM_CHECK_MSG(text.find(part) != std::string::npos,
                  "в описании " << text << " нет «" << part << "»");
  }

  // Каждое новое поле участвует в сравнении.
  ModelConfig other = config;
  other.ffn_bias = false;
  LLM_CHECK(!(other == config));
  other = config;
  other.attention_out_bias = false;
  LLM_CHECK(!(other == config));
  other = config;
  other.embedding_multiplier_bf16 = false;
  LLM_CHECK(!(other == config));
  other = config;
  other.lru_width = 8;
  LLM_CHECK(!(other == config));
  other = config;
  other.linear_kind = LinearKind::kDeltaRule;
  other.full_attention_period = 0;
  LLM_CHECK(!(other == config));
  LLM_CHECK(config == model_config());

  // Чекпоинт переносит поля и веса.
  llm::nn::Model model(config, 79);
  const std::string path = "/tmp/llm_rg_lru.llmw";
  llm::serialize::save_checkpoint(path, &model, 5);
  LLM_CHECK(llm::serialize::read_config(path) == config);
  llm::nn::Model loaded(config, 80);
  llm::serialize::load_checkpoint(path, &loaded);
  std::remove(path.c_str());
  llm::autograd::NoGradGuard no_grad;
  const std::vector<int32_t> ids = {1, 2, 3, 4, 5};
  const Var a = model.forward(ids, 1, 5);
  const Var b = loaded.forward(ids, 1, 5);
  for (int64_t i = 0; i < a.value().numel(); ++i) {
    LLM_CHECK_MSG(a.value().data()[i] == b.value().data()[i],
                  "после загрузки логиты расходятся");
  }
}

// ---------------------------------------------------------------------------
// Чтение файлов RecurrentGemma.
//
// Описание и имена тензоров выписаны здесь по modeling_recurrent_gemma.py и
// configuration_recurrent_gemma.py, а не берутся из кода импорта. Эталон — вся
// модель в double, написанная прямо по forward их классов, над тензорами в
// ИХ раскладке (матрицы «выход, вход»).

namespace {

using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;

// Малая модель: два рекуррентных слоя и слой внимания; hidden_size подобран
// так, чтобы округление корня до bfloat16 было видно: sqrt(24) = 4.8990, а
// bfloat16 даёт 4.90625.
std::string recurrent_gemma_config(
    const std::map<std::string, std::string>& overrides =
        std::map<std::string, std::string>()) {
  std::map<std::string, std::string> fields = {
      {"architectures", "[\"RecurrentGemmaForCausalLM\"]"},
      {"model_type", "\"recurrent_gemma\""},
      {"vocab_size", "16"},
      {"hidden_size", "24"},
      {"intermediate_size", "48"},
      {"num_hidden_layers", "3"},
      {"num_attention_heads", "3"},
      {"num_key_value_heads", "1"},
      {"attention_window_size", "5"},
      {"conv1d_width", "4"},
      {"logits_soft_cap", "30.0"},
      {"rms_norm_eps", "1e-06"},
      {"hidden_activation", "\"gelu_pytorch_tanh\""},
      {"rope_theta", "10000.0"},
      {"partial_rotary_factor", "0.5"},
      {"attention_bias", "false"},
      {"w_init_variance_scale", "0.01"},
      {"block_types", "[\"recurrent\",\"recurrent\",\"attention\"]"},
      {"tie_word_embeddings", "true"}};
  for (const auto& entry : overrides) fields[entry.first] = entry.second;
  std::string out = "{";
  bool first = true;
  for (const auto& entry : fields) {
    out += (first ? "" : ",") + std::string("\"") + entry.first +
           "\":" + entry.second;
    first = false;
  }
  return out + "}";
}

Tensor random_in(const llm::Shape& shape, std::uint64_t seed, float amp) {
  return random_tensor(shape, seed, -amp, amp);
}

// Файл в раскладке RecurrentGemma: имена и формы по их классам.
std::vector<NamedTensor> recurrent_gemma_file() {
  const int64_t d = 24;
  const int64_t width = 24;
  const int64_t heads = 3;
  const int64_t bw = width / heads;
  const int64_t hd = d / heads;
  const int64_t ffn = 24;
  std::uint64_t seed = 5000;
  std::vector<NamedTensor> out;
  const auto add = [&](const std::string& name, const llm::Shape& shape,
                       float amp) {
    NamedTensor tensor;
    tensor.name = name;
    tensor.value = random_in(shape, ++seed, amp);
    out.push_back(tensor);
  };
  add("model.embed_tokens.weight", llm::Shape({16, d}), 0.5f);
  for (int layer = 0; layer < 3; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    add(p + "temporal_pre_norm.weight", llm::Shape({d}), 0.3f);
    add(p + "channel_pre_norm.weight", llm::Shape({d}), 0.3f);
    const std::string b = p + "temporal_block.";
    if (layer < 2) {
      add(b + "linear_y.weight", llm::Shape({width, d}), 0.4f);
      add(b + "linear_y.bias", llm::Shape({width}), 0.2f);
      add(b + "linear_x.weight", llm::Shape({width, d}), 0.4f);
      add(b + "linear_x.bias", llm::Shape({width}), 0.2f);
      add(b + "linear_out.weight", llm::Shape({d, width}), 0.4f);
      add(b + "linear_out.bias", llm::Shape({d}), 0.2f);
      add(b + "conv_1d.weight", llm::Shape({width, 1, 4}), 0.5f);
      add(b + "conv_1d.bias", llm::Shape({width}), 0.2f);
      add(b + "rg_lru.input_gate_weight", llm::Shape({heads, bw, bw}), 0.5f);
      add(b + "rg_lru.input_gate_bias", llm::Shape({heads, bw}), 0.3f);
      add(b + "rg_lru.recurrent_gate_weight", llm::Shape({heads, bw, bw}),
          0.5f);
      add(b + "rg_lru.recurrent_gate_bias", llm::Shape({heads, bw}), 0.3f);
      NamedTensor param;
      param.name = b + "rg_lru.recurrent_param";
      param.value = random_tensor(llm::Shape({width}), ++seed, -4.0f, -2.0f);
      out.push_back(param);
    } else {
      add(b + "q_proj.weight", llm::Shape({heads * hd, d}), 0.4f);
      add(b + "k_proj.weight", llm::Shape({hd, d}), 0.4f);
      add(b + "v_proj.weight", llm::Shape({hd, d}), 0.4f);
      add(b + "o_proj.weight", llm::Shape({d, heads * hd}), 0.4f);
      add(b + "o_proj.bias", llm::Shape({d}), 0.2f);
    }
    const std::string m = p + "mlp_block.";
    add(m + "gate_proj.weight", llm::Shape({ffn, d}), 0.4f);
    add(m + "gate_proj.bias", llm::Shape({ffn}), 0.2f);
    add(m + "up_proj.weight", llm::Shape({ffn, d}), 0.4f);
    add(m + "up_proj.bias", llm::Shape({ffn}), 0.2f);
    add(m + "down_proj.weight", llm::Shape({d, ffn}), 0.4f);
    add(m + "down_proj.bias", llm::Shape({d}), 0.2f);
  }
  add("model.final_norm.weight", llm::Shape({d}), 0.3f);
  return out;
}

Tensor file_tensor(const std::vector<NamedTensor>& file,
                   const std::string& name) {
  for (std::size_t i = 0; i < file.size(); ++i) {
    if (file[i].name == name) return file[i].value;
  }
  LLM_CHECK_MSG(false, "в файле нет " << name);
  return file[0].value;
}

std::vector<double> rms_norm(const std::vector<double>& x, const Tensor& w) {
  double mean = 0.0;
  for (double v : x) mean += v * v;
  mean /= static_cast<double>(x.size());
  const double scale = 1.0 / std::sqrt(mean + 1e-6);
  std::vector<double> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    out[i] =
        x[i] * scale * (1.0 + static_cast<double>(w(static_cast<int64_t>(i))));
  }
  return out;
}

// Логиты всей модели в double, прямо по forward их классов. embed_scale —
// множитель входа (в тесте подставляется то число, которое должно получиться).
std::vector<std::vector<double>> reference_model(
    const std::vector<NamedTensor>& file, const std::vector<int32_t>& ids,
    double embed_scale) {
  const int64_t d = 24;
  const int64_t heads = 3;
  const int64_t hd = 8;
  const int64_t rotary = 4;
  const int64_t window = 5;
  const int64_t seq = static_cast<int64_t>(ids.size());
  const Tensor& embed = file_tensor(file, "model.embed_tokens.weight");

  std::vector<std::vector<double>> x(seq, std::vector<double>(d));
  for (int64_t t = 0; t < seq; ++t) {
    for (int64_t k = 0; k < d; ++k) {
      x[t][k] = static_cast<double>(embed(ids[t], k)) * embed_scale;
    }
  }
  for (int layer = 0; layer < 3; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    const std::string b = p + "temporal_block.";
    std::vector<std::vector<double>> normed(seq);
    for (int64_t t = 0; t < seq; ++t) {
      normed[t] =
          rms_norm(x[t], file_tensor(file, p + "temporal_pre_norm.weight"));
    }
    std::vector<std::vector<double>> mixed;
    if (layer < 2) {
      // Тензоры слоя переводятся в нашу раскладку (вход, выход) в самом
      // тесте и подаются эталону слоя.
      std::map<std::string, Tensor> own;
      const auto flip = [&](const std::string& name) {
        const Tensor& s = file_tensor(file, name);
        Tensor r = Tensor::zeros(llm::Shape({s.dim(1), s.dim(0)}));
        for (int64_t i = 0; i < s.dim(0); ++i)
          for (int64_t j = 0; j < s.dim(1); ++j) r(j, i) = s(i, j);
        return r;
      };
      own["rg.linear_y.weight"] = flip(b + "linear_y.weight");
      own["rg.linear_x.weight"] = flip(b + "linear_x.weight");
      own["rg.linear_out.weight"] = flip(b + "linear_out.weight");
      own["rg.linear_y.bias"] = file_tensor(file, b + "linear_y.bias");
      own["rg.linear_x.bias"] = file_tensor(file, b + "linear_x.bias");
      own["rg.linear_out.bias"] = file_tensor(file, b + "linear_out.bias");
      const Tensor& conv = file_tensor(file, b + "conv_1d.weight");
      Tensor squeezed = Tensor::zeros(llm::Shape({conv.dim(0), conv.dim(2)}));
      for (int64_t c = 0; c < conv.dim(0); ++c)
        for (int64_t k = 0; k < conv.dim(2); ++k)
          squeezed(c, k) = conv(c, 0, k);
      own["rg.conv"] = squeezed;
      own["rg.conv_bias"] = file_tensor(file, b + "conv_1d.bias");
      own["rg.input_gate"] = file_tensor(file, b + "rg_lru.input_gate_weight");
      own["rg.input_gate_bias"] =
          file_tensor(file, b + "rg_lru.input_gate_bias");
      own["rg.recurrent_gate"] =
          file_tensor(file, b + "rg_lru.recurrent_gate_weight");
      own["rg.recurrent_gate_bias"] =
          file_tensor(file, b + "rg_lru.recurrent_gate_bias");
      own["rg.recurrent_param"] =
          file_tensor(file, b + "rg_lru.recurrent_param");
      std::map<std::string, Tensor*> pointers;
      for (auto& entry : own) pointers[entry.first] = &entry.second;
      mixed = reference_layer(pointers, "rg", normed, true, 3, 4);
    } else {
      const auto project = [&](const std::string& name,
                               const std::vector<double>& v) {
        const Tensor& w = file_tensor(file, name);
        std::vector<double> o(static_cast<std::size_t>(w.dim(0)), 0.0);
        for (int64_t i = 0; i < w.dim(0); ++i)
          for (int64_t j = 0; j < w.dim(1); ++j) o[i] += w(i, j) * v[j];
        return o;
      };
      std::vector<std::vector<double>> q(seq), k(seq), v(seq);
      for (int64_t t = 0; t < seq; ++t) {
        q[t] = project(b + "q_proj.weight", normed[t]);
        k[t] = project(b + "k_proj.weight", normed[t]);
        v[t] = project(b + "v_proj.weight", normed[t]);
        // Поворот по rotate_half на первых rotary координатах каждой головы.
        const auto rotate = [&](std::vector<double>* vec, int64_t n_heads) {
          for (int64_t h = 0; h < n_heads; ++h) {
            double* head = vec->data() + h * hd;
            for (int64_t i = 0; i < rotary / 2; ++i) {
              const double frequency =
                  std::pow(10000.0, -2.0 * static_cast<double>(i) / rotary);
              const double angle = static_cast<double>(t) * frequency;
              const double a = head[i];
              const double c = head[i + rotary / 2];
              head[i] = a * std::cos(angle) - c * std::sin(angle);
              head[i + rotary / 2] = c * std::cos(angle) + a * std::sin(angle);
            }
          }
        };
        rotate(&q[t], heads);
        rotate(&k[t], 1);
      }
      mixed.assign(seq, std::vector<double>(d, 0.0));
      for (int64_t t = 0; t < seq; ++t) {
        std::vector<double> context(heads * hd, 0.0);
        for (int64_t h = 0; h < heads; ++h) {
          std::vector<double> score;
          std::vector<int64_t> keys;
          for (int64_t s = 0; s <= t; ++s) {
            if (s <= t - window) continue;  // окно: s > t - window
            double dot = 0.0;
            for (int64_t i = 0; i < hd; ++i) dot += q[t][h * hd + i] * k[s][i];
            score.push_back(dot / std::sqrt(static_cast<double>(hd)));
            keys.push_back(s);
          }
          double top = score[0];
          for (double sc : score) top = std::max(top, sc);
          double sum = 0.0;
          for (double& sc : score) sum += (sc = std::exp(sc - top));
          for (std::size_t n = 0; n < keys.size(); ++n)
            for (int64_t i = 0; i < hd; ++i)
              context[h * hd + i] += score[n] / sum * v[keys[n]][i];
        }
        mixed[t] = project(b + "o_proj.weight", context);
        const Tensor& bias = file_tensor(file, b + "o_proj.bias");
        for (int64_t i = 0; i < d; ++i) mixed[t][i] += bias(i);
      }
    }
    for (int64_t t = 0; t < seq; ++t)
      for (int64_t i = 0; i < d; ++i) x[t][i] += mixed[t][i];
    // FFN: gate, up, down со свободными членами.
    const std::string m = p + "mlp_block.";
    for (int64_t t = 0; t < seq; ++t) {
      const std::vector<double> in =
          rms_norm(x[t], file_tensor(file, p + "channel_pre_norm.weight"));
      const auto affine = [&](const std::string& name,
                              const std::vector<double>& v) {
        const Tensor& w = file_tensor(file, name + ".weight");
        const Tensor& bias = file_tensor(file, name + ".bias");
        std::vector<double> o(static_cast<std::size_t>(w.dim(0)));
        for (int64_t i = 0; i < w.dim(0); ++i) {
          double sum = bias(i);
          for (int64_t j = 0; j < w.dim(1); ++j) sum += w(i, j) * v[j];
          o[i] = sum;
        }
        return o;
      };
      std::vector<double> gate = affine(m + "gate_proj", in);
      const std::vector<double> up = affine(m + "up_proj", in);
      for (std::size_t i = 0; i < gate.size(); ++i)
        gate[i] = gelu_tanh(gate[i]) * up[i];
      const std::vector<double> down = affine(m + "down_proj", gate);
      for (int64_t i = 0; i < d; ++i) x[t][i] += down[i];
    }
  }
  std::vector<std::vector<double>> logits(seq, std::vector<double>(16));
  for (int64_t t = 0; t < seq; ++t) {
    const std::vector<double> h =
        rms_norm(x[t], file_tensor(file, "model.final_norm.weight"));
    for (int64_t v = 0; v < 16; ++v) {
      double sum = 0.0;
      for (int64_t k = 0; k < d; ++k) sum += h[k] * embed(v, k);
      logits[t][v] = 30.0 * std::tanh(sum / 30.0);
    }
  }
  return logits;
}

}  // namespace

LLM_TEST(RecurrentGemmaHf, ConfigIsReadWithClassDefaultsAndRefusals) {
  const HfConfig config =
      llm::serialize::parse_hf_config(recurrent_gemma_config(), "rg", 64);
  const ModelConfig& m = config.model;
  LLM_CHECK_EQ(m.d_model, static_cast<int64_t>(24));
  LLM_CHECK_EQ(m.ffn_hidden, static_cast<int64_t>(24));  // половина
  LLM_CHECK_EQ(m.n_heads, static_cast<int64_t>(3));
  LLM_CHECK_EQ(m.n_kv_heads, static_cast<int64_t>(1));
  LLM_CHECK_EQ(m.head_dim(), static_cast<int64_t>(8));
  LLM_CHECK_EQ(m.rope_rotary_dim, static_cast<int64_t>(4));
  LLM_CHECK_EQ(m.sliding_window, static_cast<int64_t>(5));
  LLM_CHECK_EQ(m.full_attention_period, static_cast<int64_t>(3));
  LLM_CHECK_EQ(m.linear_conv_kernel, static_cast<int64_t>(4));
  LLM_CHECK_EQ(m.lru_width, static_cast<int64_t>(0));  // = hidden_size
  LLM_CHECK(m.linear_kind == LinearKind::kRgLru);
  LLM_CHECK(m.ffn == llm::nn::FfnKind::kGeGlu && m.ffn_bias &&
            m.attention_out_bias && m.zero_centered_norm &&
            m.scale_embeddings && m.embedding_multiplier_bf16 &&
            !m.attention_qkv_bias && m.tie_embeddings);
  LLM_CHECK(m.final_logit_softcap == 30.0f);
  LLM_CHECK(m.layer_kind(0) == llm::nn::LayerKind::kLinearAttention);
  LLM_CHECK(m.layer_kind(2) == llm::nn::LayerKind::kAttention);

  // Умолчания класса: без большинства полей.
  const HfConfig bare = llm::serialize::parse_hf_config(
      "{\"model_type\":\"recurrent_gemma\",\"vocab_size\":16,"
      "\"hidden_size\":24,\"intermediate_size\":48,\"num_hidden_layers\":3,"
      "\"num_attention_heads\":3}",
      "bare", 64);
  LLM_CHECK(
      bare.model.sliding_window == 2048 && bare.model.linear_conv_kernel == 4 &&
      bare.model.final_logit_softcap == 30.0f && bare.model.n_kv_heads == 3 &&
      bare.model.rope_theta == 10000.0f && bare.model.rope_rotary_dim == 4 &&
      bare.model.full_attention_period == 3 && bare.tie_embeddings);

  // Ширина рекуррентности, отличная от hidden_size, сохраняется.
  const HfConfig wide = llm::serialize::parse_hf_config(
      recurrent_gemma_config({{"lru_width", "48"}}), "wide", 64);
  LLM_CHECK_EQ(wide.model.lru_width, static_cast<int64_t>(48));

  // Чередование блоков: только «рекуррентные..., внимание».
  const HfConfig two = llm::serialize::parse_hf_config(
      "{\"model_type\":\"recurrent_gemma\",\"vocab_size\":16,"
      "\"hidden_size\":24,\"intermediate_size\":48,\"num_hidden_layers\":4,"
      "\"num_attention_heads\":3,\"block_types\":[\"recurrent\","
      "\"attention\"]}",
      "two", 64);
  LLM_CHECK_EQ(two.model.full_attention_period, static_cast<int64_t>(2));
  const HfConfig only_attention = llm::serialize::parse_hf_config(
      "{\"model_type\":\"recurrent_gemma\",\"vocab_size\":16,"
      "\"hidden_size\":24,\"intermediate_size\":48,\"num_hidden_layers\":2,"
      "\"num_attention_heads\":3,\"block_types\":[\"attention\"]}",
      "att", 64);
  LLM_CHECK_EQ(only_attention.model.full_attention_period,
               static_cast<int64_t>(0));
  LLM_CHECK(only_attention.model.linear_kind == LinearKind::kDeltaRule);

  // Отказы: незнакомое поле, не та активация, внимание не последним, нечётная
  // половина FFN, другое растяжение, дропаут, неделимая ширина.
  const auto refused = [](const std::string& key, const std::string& value) {
    LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
        recurrent_gemma_config({{key, value}}), "bad", 64));
  };
  refused("mystery_field", "1");
  refused("hidden_activation", "\"relu\"");
  refused("block_types", "[\"attention\",\"recurrent\"]");
  refused("block_types", "[\"recurrent\",\"mamba\"]");
  // Внимание в середине группы: последний блок — внимание, но не единственный.
  refused("block_types", "[\"attention\",\"recurrent\",\"attention\"]");
  refused("rope_parameters", "{\"rope_type\":\"yarn\",\"rope_theta\":1.0}");
  refused("attention_dropout", "0.1");
  refused("lru_width", "25");
  // Нецелая доля отбрасывается вниз, как int() в их классе: 0.3 * 8 = 2.4 -> 2.
  LLM_CHECK_EQ(llm::serialize::parse_hf_config(
                   recurrent_gemma_config({{"partial_rotary_factor", "0.3"}}),
                   "partial", 64)
                   .model.rope_rotary_dim,
               static_cast<int64_t>(2));
  refused("partial_rotary_factor", "0.05");  // меньше двух координат
  // 0.6 * 8 = 4.8: вниз до четырёх, а не вверх до пяти (нечётно).
  LLM_CHECK_EQ(llm::serialize::parse_hf_config(
                   recurrent_gemma_config({{"partial_rotary_factor", "0.6"}}),
                   "partial", 64)
                   .model.rope_rotary_dim,
               static_cast<int64_t>(4));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"recurrent_gemma\",\"vocab_size\":16,"
      "\"hidden_size\":24,\"intermediate_size\":47,\"num_hidden_layers\":3,"
      "\"num_attention_heads\":3}",
      "odd", 64));
}

LLM_TEST(RecurrentGemmaHf, FileGivesTheSameLogitsAsTheIndependentReference) {
  const HfConfig config =
      llm::serialize::parse_hf_config(recurrent_gemma_config(), "rg", 64);
  const std::vector<NamedTensor> file = recurrent_gemma_file();
  const std::string path = "/tmp/llm_recurrent_gemma.safetensors";
  llm::serialize::write_safetensors(path, file);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);

  llm::nn::Model model(config.model, 3);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(loaded, config, &model);
  LLM_CHECK_MSG(report.unused.empty(),
                "не прочитано: " << (report.unused.empty() ? std::string()
                                                           : report.unused[0]));
  LLM_CHECK_EQ(report.tensors_used, static_cast<int64_t>(file.size()));

  const std::vector<int32_t> ids = {3, 7, 1, 12, 5, 9, 2, 14, 0, 6};
  const Var logits = model.forward(ids, 1, 10);
  // Множитель входа — 4.90625 (корень из 24, округлённый до bfloat16).
  const auto expected = reference_model(file, ids, 4.90625);
  double worst = 0.0;
  double signal = 0.0;
  for (int64_t t = 0; t < 10; ++t) {
    for (int64_t v = 0; v < 16; ++v) {
      worst =
          std::max(worst, std::fabs(logits.value()(0, t, v) - expected[t][v]));
      signal = std::max(signal, std::fabs(expected[t][v]));
    }
  }
  std::printf(
      "  RecurrentGemma против эталона: расхождение %.3g при размахе %.3g\n",
      worst, signal);
  LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");
  LLM_CHECK_MSG(worst < 1.5e-5, "расхождение с эталоном " << worst);

  // Страж от пустоты: с точным корнем эталон другой, и разница видна.
  const auto exact = reference_model(file, ids, std::sqrt(24.0));
  double gap = 0.0;
  for (int64_t t = 0; t < 10; ++t)
    for (int64_t v = 0; v < 16; ++v)
      gap = std::max(gap, std::fabs(exact[t][v] - expected[t][v]));
  LLM_CHECK_MSG(gap > 50.0 * worst && gap > 1e-4,
                "округление до bfloat16 не видно в эталоне: " << gap);

  // Модель, собранная не по этому описанию, отвергается до чтения весов.
  {
    ModelConfig other = config.model;
    other.lru_width = 48;
    other.validate();
    llm::nn::Model wrong(other, 3);
    LLM_EXPECT_THROWS(
        llm::serialize::import_hf_weights(loaded, config, &wrong));
  }
  // Набор признаков раскладки неполон — отказ: любой из них по отдельности.
  for (int missing = 0; missing < 3; ++missing) {
    ModelConfig other = config.model;
    if (missing == 0) other.zero_centered_norm = false;
    if (missing == 1) other.sliding_window = 0;
    if (missing == 2) other.attn_logit_softcap = 20.0f;
    other.validate();
    llm::nn::Model wrong(other, 3);
    LLM_EXPECT_THROWS(
        llm::serialize::import_hf_weights(loaded, config, &wrong));
  }

  // Запись в эту раскладку не поддержана и отказывает, а не пишет чужое.
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&model));
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config.model));
  std::remove(path.c_str());
}
