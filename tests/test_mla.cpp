// Внимание со скрытым представлением (MLA).
//
// Главная проверка — сравнение с ЭТАЛОНОМ, выписанным простыми циклами по
// тексту DeepseekV3Attention (modeling_deepseek_v3.py:334-470): запрос, скрытое
// представление, нормировки, поворот части с позицией парами соседних каналов,
// раскрытие в ключи и значения, оценка склейкой каналов (а не двумя слагаемыми,
// как в реализации), softmax с причинной маской, выходная проекция. Эталон не
// зовёт ни одной функции проекта, кроме чтения весов, поэтому сравнение ловит и
// порядок осей, и общий ключ с позицией, и нормировки.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;

llm::Tensor* find_weight(std::vector<llm::nn::NamedParameter>* params,
                         const std::string& name) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].name == name) {
      return &(*params)[i].value->value();
    }
  }
  LLM_CHECK_MSG(false, "параметра " << name << " нет среди собранных");
  return nullptr;
}

// Веса заметной величины: при начальном разбросе 0.02 выходы так малы, что
// сравнение проходило бы и у неверной формулы.
void fill(std::vector<llm::nn::NamedParameter>* params, const std::string& name,
          std::uint64_t seed, float factor) {
  llm::Tensor* target = find_weight(params, name);
  const llm::Tensor values = random_tensor(target->shape(), seed);
  for (int64_t i = 0; i < target->numel(); ++i) {
    target->data()[i] = values.data()[i] * factor;
  }
}

llm::nn::ModelConfig mla_config(int64_t q_rank) {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 12;
  config.n_layers = 1;
  config.n_heads = 3;
  config.n_kv_heads = 3;
  config.max_seq_len = 16;
  config.ffn_hidden = 16;
  config.rope_theta = 50.0f;
  config.mla_kv_rank = 5;
  config.mla_q_rank = q_rank;
  config.mla_nope_dim = 4;
  config.mla_rope_dim = 2;
  config.mla_value_dim = 3;
  config.validate();
  return config;
}

// x (rows, in) * w (in, out) в double.
std::vector<double> matmul(const std::vector<double>& x, int64_t rows,
                           int64_t inputs, const llm::Tensor& w) {
  const int64_t outputs = w.dim(1);
  std::vector<double> out(static_cast<std::size_t>(rows * outputs), 0.0);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t o = 0; o < outputs; ++o) {
      double sum = 0.0;
      for (int64_t i = 0; i < inputs; ++i) {
        sum += x[static_cast<std::size_t>(r * inputs + i)] *
               static_cast<double>(w(i, o));
      }
      out[static_cast<std::size_t>(r * outputs + o)] = sum;
    }
  }
  return out;
}

// RMSNorm строк длины width с весом.
std::vector<double> rms(const std::vector<double>& x, int64_t rows,
                        int64_t width, const llm::Tensor& weight, double eps,
                        bool zero_centered) {
  std::vector<double> out(x.size());
  for (int64_t r = 0; r < rows; ++r) {
    double sum = 0.0;
    for (int64_t i = 0; i < width; ++i) {
      const double v = x[static_cast<std::size_t>(r * width + i)];
      sum += v * v;
    }
    const double inverse =
        1.0 / std::sqrt(sum / static_cast<double>(width) + eps);
    for (int64_t i = 0; i < width; ++i) {
      const double w = weight.data()[i] + (zero_centered ? 1.0 : 0.0);
      out[static_cast<std::size_t>(r * width + i)] =
          x[static_cast<std::size_t>(r * width + i)] * inverse * w;
    }
  }
  return out;
}

// Поворот пар соседних каналов вектора длины width на позиции position.
void rotate(double* v, int64_t width, int64_t position, double theta) {
  for (int64_t pair = 0; pair < width / 2; ++pair) {
    const double angle = static_cast<double>(position) *
                         std::pow(theta, -2.0 * static_cast<double>(pair) /
                                             static_cast<double>(width));
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double a = v[2 * pair];
    const double b = v[2 * pair + 1];
    v[2 * pair] = a * c - b * s;
    v[2 * pair + 1] = a * s + b * c;
  }
}

// Эталон: вход (seq, d_model) одного примера, выход (seq, d_model).
std::vector<double> reference_mla(const llm::nn::ModelConfig& config,
                                  const std::vector<double>& x, int64_t seq,
                                  std::vector<llm::nn::NamedParameter>* params,
                                  const std::string& prefix) {
  const int64_t d = config.d_model;
  const int64_t heads = config.n_heads;
  const int64_t nope = config.mla_nope_dim;
  const int64_t rope = config.mla_rope_dim;
  const int64_t value = config.mla_value_dim;
  const int64_t rank = config.mla_kv_rank;
  const int64_t qk = nope + rope;
  const double eps = config.norm_eps;

  std::vector<double> q;
  if (config.mla_q_rank > 0) {
    std::vector<double> a =
        matmul(x, seq, d, *find_weight(params, prefix + ".q_down.weight"));
    a = rms(a, seq, config.mla_q_rank, *find_weight(params, prefix + ".q_norm"),
            eps, config.zero_centered_norm);
    q = matmul(a, seq, config.mla_q_rank,
               *find_weight(params, prefix + ".q_up.weight"));
  } else {
    q = matmul(x, seq, d, *find_weight(params, prefix + ".query.weight"));
  }
  const std::vector<double> ckv =
      matmul(x, seq, d, *find_weight(params, prefix + ".kv_down.weight"));
  std::vector<double> latent(static_cast<std::size_t>(seq * rank));
  std::vector<double> k_rot(static_cast<std::size_t>(seq * rope));
  for (int64_t t = 0; t < seq; ++t) {
    for (int64_t i = 0; i < rank; ++i) {
      latent[static_cast<std::size_t>(t * rank + i)] =
          ckv[static_cast<std::size_t>(t * (rank + rope) + i)];
    }
    for (int64_t i = 0; i < rope; ++i) {
      k_rot[static_cast<std::size_t>(t * rope + i)] =
          ckv[static_cast<std::size_t>(t * (rank + rope) + rank + i)];
    }
    rotate(&k_rot[static_cast<std::size_t>(t * rope)], rope, t,
           config.rope_theta);
  }
  latent = rms(latent, seq, rank, *find_weight(params, prefix + ".kv_norm"),
               eps, config.zero_centered_norm);
  const std::vector<double> expanded =
      matmul(latent, seq, rank, *find_weight(params, prefix + ".kv_up.weight"));

  // Запрос: у каждой головы qk каналов, первые nope — без позиции.
  for (int64_t t = 0; t < seq; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      rotate(&q[static_cast<std::size_t>(t * heads * qk + h * qk + nope)], rope,
             t, config.rope_theta);
    }
  }

  // Масштаб выписан здесь, а не взят у конфигурации: иначе проверка читала бы
  // то, что проверяет. У DeepSeek он равен qk_head_dim ** -0.5, умноженному
  // на множитель YaRN (modeling_deepseek_v3.py:391).
  const double scale = static_cast<double>(config.mla_score_multiplier) /
                       std::sqrt(static_cast<double>(qk));
  std::vector<double> joined(static_cast<std::size_t>(seq * heads * value),
                             0.0);
  for (int64_t h = 0; h < heads; ++h) {
    for (int64_t t = 0; t < seq; ++t) {
      std::vector<double> scores(static_cast<std::size_t>(t + 1));
      double peak = -1e300;
      for (int64_t s = 0; s <= t; ++s) {
        // Ключ головы h на позиции s — склейка (без позиции, с позицией).
        double dot = 0.0;
        for (int64_t i = 0; i < nope; ++i) {
          dot += q[static_cast<std::size_t>(t * heads * qk + h * qk + i)] *
                 expanded[static_cast<std::size_t>(s * heads * (nope + value) +
                                                   h * (nope + value) + i)];
        }
        for (int64_t i = 0; i < rope; ++i) {
          dot +=
              q[static_cast<std::size_t>(t * heads * qk + h * qk + nope + i)] *
              k_rot[static_cast<std::size_t>(s * rope + i)];
        }
        scores[static_cast<std::size_t>(s)] = dot * scale;
        peak = std::max(peak, scores[static_cast<std::size_t>(s)]);
      }
      double total = 0.0;
      for (int64_t s = 0; s <= t; ++s) {
        scores[static_cast<std::size_t>(s)] =
            std::exp(scores[static_cast<std::size_t>(s)] - peak);
        total += scores[static_cast<std::size_t>(s)];
      }
      for (int64_t s = 0; s <= t; ++s) {
        const double p = scores[static_cast<std::size_t>(s)] / total;
        for (int64_t i = 0; i < value; ++i) {
          joined[static_cast<std::size_t>(t * heads * value + h * value + i)] +=
              p *
              expanded[static_cast<std::size_t>(s * heads * (nope + value) +
                                                h * (nope + value) + nope + i)];
        }
      }
    }
  }
  return matmul(joined, seq, heads * value,
                *find_weight(params, prefix + ".output.weight"));
}

// Допуск: замеренное относительное расхождение с эталоном на четырёх
// конфигурациях — от 0.98e-7 до 1.5e-7 (округление float против double);
// допуск вчетверо выше.
void check_against_reference(const llm::nn::ModelConfig& config,
                             const char* what, double tolerance) {
  llm::Rng rng(31);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  std::uint64_t seed = 100;
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find("norm") != std::string::npos) {
      // Веса нормировок — разные числа вокруг единицы (или нуля при нулевом
      // центре): постоянный вектор не видел бы перепутанных каналов.
      llm::Tensor* w = &params[i].value->value();
      const llm::Tensor values = random_tensor(w->shape(), ++seed);
      for (int64_t k = 0; k < w->numel(); ++k) {
        w->data()[k] =
            (config.zero_centered_norm ? 0.0f : 1.0f) + 0.4f * values.data()[k];
      }
    } else {
      fill(&params, params[i].name, ++seed, 0.7f);
    }
  }

  const int64_t seq = 6;
  const llm::Tensor input =
      random_tensor(llm::Shape({1, seq, config.d_model}), 7, -1.5f, 1.5f);
  const llm::Tensor got = layer.forward(Var::constant(input), 0).value();
  std::vector<double> x(static_cast<std::size_t>(seq * config.d_model));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = input.data()[i];
  }
  const std::vector<double> want =
      reference_mla(config, x, seq, &params, "attn");

  double scale = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    scale = std::max(scale, std::fabs(want[i]));
  }
  LLM_CHECK_MSG(scale > 1e-2, what << ": эталон почти нулевой");
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    worst = std::max(worst, std::fabs(got.data()[i] - want[i]));
  }
  LLM_CHECK_MSG(worst < tolerance * scale,
                what << ": расхождение " << worst << " при масштабе " << scale);
}

}  // namespace

LLM_TEST(Mla, MatchesHandWrittenReference) {
  check_against_reference(mla_config(6), "со сжатым запросом", 6e-7);
  check_against_reference(mla_config(0), "с обычным запросом", 6e-7);

  llm::nn::ModelConfig multiplied = mla_config(6);
  multiplied.mla_score_multiplier = 1.7f;
  multiplied.validate();
  check_against_reference(multiplied, "с множителем масштаба", 6e-7);

  llm::nn::ModelConfig centred = mla_config(6);
  centred.zero_centered_norm = true;
  centred.validate();
  check_against_reference(centred, "с нулевым центром нормировок", 6e-7);
}

LLM_TEST(Mla, CachesTheLatentAndTheSharedPositionKeyNotPerHeadKeys) {
  // Выигрыш MLA — в размере кэша: на позицию хранится mla_kv_rank +
  // mla_rope_dim чисел, а не 2 * heads * head_dim, как у обычного внимания.
  // Проверяется по формам видов, которые отдаёт кэш.
  const llm::nn::ModelConfig config = mla_config(6);
  llm::nn::KvCache cache(config, 2);
  llm::Tensor latent = random_tensor(llm::Shape({2, 1, 3, 5}), 1);
  llm::Tensor rot = random_tensor(llm::Shape({2, 1, 3, 2}), 2);
  llm::Tensor latent_view;
  llm::Tensor rot_view;
  cache.append(0, latent, rot, &latent_view, &rot_view);
  LLM_CHECK(latent_view.shape() == llm::Shape({2, 1, 3, config.mla_kv_rank}));
  LLM_CHECK(rot_view.shape() == llm::Shape({2, 1, 3, config.mla_rope_dim}));

  const int64_t per_position = config.mla_kv_rank + config.mla_rope_dim;
  const int64_t ordinary =
      2 * config.n_heads * (config.mla_nope_dim + config.mla_rope_dim);
  LLM_CHECK_MSG(per_position < ordinary,
                "кэш MLA (" << per_position << ") не меньше обычного ("
                            << ordinary << ") — смысл потерян");

  // Чужая ширина отвергается: скрытое представление и ключ с позицией не
  // одной размерности, и перепутать их значило бы записать не туда.
  LLM_EXPECT_THROWS(cache.append(0, rot, latent, &latent_view, &rot_view));
}

LLM_TEST(Mla, PassesGradCheckThroughEveryProjection) {
  // Градиент по входу проходит через сжатие запроса, нормировки, срезы частей,
  // поворот, раскрытие, оценки и выходную проекцию: ошибка в обратном проходе
  // любого шага изменила бы его.
  llm::nn::ModelConfig config = mla_config(6);
  config.d_model = 6;
  config.n_heads = 2;
  config.n_kv_heads = 2;
  config.mla_kv_rank = 4;
  config.mla_q_rank = 3;
  config.mla_nope_dim = 2;
  config.mla_rope_dim = 2;
  config.mla_value_dim = 3;
  config.validate();
  llm::Rng rng(41);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  std::uint64_t seed = 300;
  for (std::size_t i = 0; i < params.size(); ++i) {
    fill(&params, params[i].name, ++seed, 0.8f);
  }
  const auto fn = [&](const std::vector<Var>& inputs) {
    return llm::testing::weighted_sum(layer.forward(inputs[0], 0), 77);
  };
  LLM_EXPECT_GRADCHECK(fn, std::vector<llm::Tensor>({random_tensor(
                               llm::Shape({1, 3, config.d_model}), 55)}));
}

LLM_TEST(Mla, ConfigIsValidatedAndPartOfIdentity) {
  const llm::nn::ModelConfig base = mla_config(6);
  llm::nn::ModelConfig plain = base;
  plain.mla_kv_rank = 0;
  plain.mla_q_rank = 0;
  plain.mla_nope_dim = 0;
  plain.mla_rope_dim = 0;
  plain.mla_value_dim = 0;
  plain.validate();
  LLM_CHECK(base != plain);

  const auto differs = [&](llm::nn::ModelConfig other) {
    other.validate();
    return other != base && !(other == base);
  };
  {
    llm::nn::ModelConfig c = base;
    c.mla_kv_rank = 7;
    LLM_CHECK(differs(c));
  }
  {
    llm::nn::ModelConfig c = base;
    c.mla_q_rank = 0;
    LLM_CHECK(differs(c));
  }
  {
    llm::nn::ModelConfig c = base;
    c.mla_nope_dim = 6;
    LLM_CHECK(differs(c));
  }
  {
    llm::nn::ModelConfig c = base;
    c.mla_rope_dim = 4;
    LLM_CHECK(differs(c));
  }
  {
    llm::nn::ModelConfig c = base;
    c.mla_value_dim = 5;
    LLM_CHECK(differs(c));
  }
  {
    llm::nn::ModelConfig c = base;
    c.mla_score_multiplier = 2.0f;
    LLM_CHECK(differs(c));
  }

  // Размерности без включения ни на что не влияют.
  llm::nn::ModelConfig orphan = plain;
  orphan.mla_nope_dim = 4;
  LLM_EXPECT_THROWS(orphan.validate());
  llm::nn::ModelConfig orphan_scale = plain;
  orphan_scale.mla_score_multiplier = 2.0f;
  LLM_EXPECT_THROWS(orphan_scale.validate());
  // Включение без размерностей, и нечётная часть с позицией.
  llm::nn::ModelConfig no_parts = base;
  no_parts.mla_nope_dim = 0;
  LLM_EXPECT_THROWS(no_parts.validate());
  llm::nn::ModelConfig odd = base;
  odd.mla_rope_dim = 3;
  LLM_EXPECT_THROWS(odd.validate());
  // Часть без позиции может быть нечётной, а сумма — тоже: чётность нужна
  // только повороту.
  llm::nn::ModelConfig odd_nope = base;
  odd_nope.mla_nope_dim = 3;
  odd_nope.validate();
  // Меньшее число голов ключей, самостоятельная размерность головы и
  // несовместимые развилки внимания отвергаются.
  llm::nn::ModelConfig grouped = base;
  grouped.n_kv_heads = 1;
  LLM_EXPECT_THROWS(grouped.validate());
  llm::nn::ModelConfig own_head = base;
  own_head.attention_head_dim = 8;
  LLM_EXPECT_THROWS(own_head.validate());
  llm::nn::ModelConfig qk = base;
  qk.qk_norm = true;
  LLM_EXPECT_THROWS(qk.validate());
  llm::nn::ModelConfig gate = base;
  gate.attention_output_gate = true;
  LLM_EXPECT_THROWS(gate.validate());
  llm::nn::ModelConfig bias = base;
  bias.attention_qkv_bias = true;
  LLM_EXPECT_THROWS(bias.validate());
  llm::nn::ModelConfig sinks = base;
  sinks.attention_sinks = true;
  LLM_EXPECT_THROWS(sinks.validate());
  llm::nn::ModelConfig window = base;
  window.sliding_window = 4;
  LLM_EXPECT_THROWS(window.validate());
  llm::nn::ModelConfig cap = base;
  cap.attn_logit_softcap = 30.0f;
  LLM_EXPECT_THROWS(cap.validate());
  llm::nn::ModelConfig learned = base;
  learned.position = llm::nn::PositionKind::kLearned;
  LLM_EXPECT_THROWS(learned.validate());
  llm::nn::ModelConfig bad_multiplier = base;
  bad_multiplier.mla_score_multiplier = 0.0f;
  LLM_EXPECT_THROWS(bad_multiplier.validate());
  llm::nn::ModelConfig inf_multiplier = base;
  inf_multiplier.mla_score_multiplier = std::numeric_limits<float>::infinity();
  LLM_EXPECT_THROWS(inf_multiplier.validate());
  base.validate();
}

LLM_TEST(Mla, RefusesAdaptersAndStaysUsableInInt8) {
  // Адаптеры LoRA описаны для проекций обычного внимания, и навесить их на
  // MLA молча значило бы обещать то, чего не проверяли.
  const llm::nn::ModelConfig config = mla_config(6);
  llm::nn::Model lora_model(config, 5);
  llm::nn::LoraConfig lora;
  lora.rank = 2;
  bool refused = false;
  try {
    lora_model.enable_lora(lora);
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("MLA") != std::string::npos;
  }
  LLM_CHECK_MSG(refused, "LoRA на MLA не отвергнута понятным сообщением");

  // Квантованные копии весов MLA считают рядом с float.
  llm::nn::Model model(config, 5);
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  std::uint64_t seed = 900;
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find("norm") == std::string::npos) {
      fill(&params, params[i].name, ++seed, 0.4f);
    }
  }
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor before = model.forward(ids, 1, 6).value().contiguous();
  LLM_CHECK(model.pack_int8() > 0);
  const llm::Tensor after = model.forward(ids, 1, 6).value().contiguous();
  double spread = 0.0;
  double worst = 0.0;
  for (int64_t i = 0; i < before.numel(); ++i) {
    spread = std::max(spread, static_cast<double>(std::fabs(before.data()[i])));
    worst = std::max(worst, static_cast<double>(
                                std::fabs(before.data()[i] - after.data()[i])));
  }
  LLM_CHECK_MSG(spread > 1e-2, "логиты почти нулевые — сверять нечего");
  LLM_CHECK_MSG(worst < 0.1 * spread,
                "квантование ушло далеко: " << worst << " при " << spread);
}

LLM_TEST(Mla, AbsorbedDecodeStepEqualsExpandedOneAndIsNotTheSamePath) {
  // Шаг генерации по кэшу идёт без раскрытия скрытого представления
  // (attend_absorbed), полный проход — с раскрытием. Они равны математически;
  // здесь это проверяется на крупных весах, где ошибка в срезе головы, в
  // порядке столбцов kv_up или в размножении по голове дала бы расхождение в
  // единицы, а не в 1e-7.
  for (int64_t q_rank : {6, 0}) {
    llm::nn::ModelConfig config = mla_config(q_rank);
    llm::Rng rng(52);
    llm::nn::LatentAttention layer(config, &rng);
    std::vector<llm::nn::NamedParameter> params;
    layer.collect("attn", &params);
    std::uint64_t seed = 500;
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name.find("norm") == std::string::npos) {
        fill(&params, params[i].name, ++seed, 0.8f);
      }
    }
    const int64_t seq = 7;
    const llm::Tensor input =
        random_tensor(llm::Shape({2, seq, config.d_model}), 8, -1.5f, 1.5f);

    const llm::autograd::NoGradGuard no_grad;
    const llm::Tensor full = layer.forward(Var::constant(input), 0).value();

    // Тот же вход по одной позиции через кэш: первая позиция и все остальные
    // идут по шагу в одну позицию, то есть по впитанному пути.
    llm::nn::KvCache cache(config, 2);
    double worst = 0.0;
    double scale = 0.0;
    for (int64_t t = 0; t < seq; ++t) {
      const llm::Tensor row = input.slice(1, t, 1).contiguous();
      const llm::Tensor step =
          layer.forward(Var::constant(row), t, &cache, 0).value().contiguous();
      cache.advance(1);
      for (int64_t item = 0; item < 2; ++item) {
        for (int64_t c = 0; c < config.d_model; ++c) {
          const double want = full(item, t, c);
          scale = std::max(scale, std::fabs(want));
          worst = std::max(worst, std::fabs(step(item, 0, c) - want));
        }
      }
    }
    LLM_CHECK_MSG(scale > 1e-2, "выход почти нулевой — сверять нечего");
    // Замеренное относительное расхождение: 1.6e-7 и 1.0e-7 (две конфигурации
    // запроса); допуск вчетверо выше.
    LLM_CHECK_MSG(worst < 6e-7 * scale,
                  "q_rank " << q_rank << ": шаг по кэшу расходится с полным "
                            << "проходом на " << worst << " при масштабе "
                            << scale);
  }
}

LLM_TEST(Mla, AbsorbedStepDoesNotDependOnThreadCount) {
  // Договор проекта: результат не зависит от числа потоков. Путь без раскрытия
  // делит работу по парам (пример, голова), и каждая пара считается одним
  // потоком в фиксированном порядке — проверка, что это так.
  const llm::nn::ModelConfig config = mla_config(6);
  llm::Rng rng(53);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  std::uint64_t seed = 700;
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find("norm") == std::string::npos) {
      fill(&params, params[i].name, ++seed, 0.8f);
    }
  }
  const llm::Tensor input =
      random_tensor(llm::Shape({3, 6, config.d_model}), 9, -1.5f, 1.5f);

  const auto run = [&]() {
    const llm::autograd::NoGradGuard no_grad;
    llm::nn::KvCache cache(config, 3);
    layer.forward(Var::constant(input.slice(1, 0, 5).contiguous()), 0, &cache,
                  0);
    cache.advance(5);
    return layer
        .forward(Var::constant(input.slice(1, 5, 1).contiguous()), 5, &cache, 0)
        .value()
        .contiguous();
  };
  llm::Tensor single;
  llm::Tensor many;
  {
    const llm::testing::WidthGuard guard(1);
    single = run();
  }
  {
    const llm::testing::WidthGuard guard(4);
    many = run();
  }
  bool nonzero = false;
  for (int64_t i = 0; i < single.numel(); ++i) {
    nonzero = nonzero || single.data()[i] != 0.0f;
    LLM_CHECK_MSG(single.data()[i] == many.data()[i], "элемент " << i);
  }
  LLM_CHECK_MSG(nonzero, "выход нулевой — сверять нечего");
}
