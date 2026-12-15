// M-RoPE (Qwen2-VL, Qwen2.5-VL, Qwen3-VL): позиции и поворот.
//
// Ожидаемое написано циклами и вручную по тексту modeling_qwen2_vl.py и
// modeling_qwen3_vl.py (transformers), а не через код слоя.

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
#include "nn/mrope.h"
#include "ops/rope.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::nn::MropeLayout;
using llm::nn::MropePositions;
using llm::nn::MropeSegment;
using llm::testing::random_tensor;

MropeSegment text(int64_t length) {
  MropeSegment s;
  s.length = length;
  return s;
}

MropeSegment image(int64_t t, int64_t h, int64_t w, double interval = 1.0) {
  MropeSegment s;
  s.vision = true;
  s.grid_t = t;
  s.grid_h = h;
  s.grid_w = w;
  s.time_interval = interval;
  return s;
}

// head_dim 12 -> 6 пар; куски 2+2+2.
llm::nn::ModelConfig mrope_config(bool interleaved) {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 48;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 16;
  config.ffn_hidden = 24;
  config.rope_theta = 30.0f;
  config.mrope_time = 2;
  config.mrope_height = 2;
  config.mrope_width = 2;
  config.mrope_interleaved = interleaved;
  config.validate();
  return config;
}

llm::nn::ModelConfig without_mrope(llm::nn::ModelConfig config) {
  config.mrope_time = 0;
  config.mrope_height = 0;
  config.mrope_width = 0;
  config.mrope_interleaved = false;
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

// Пара p головы вращается на pos[ось пары] * theta^(-2p/hd). Ось пары
// выписана здесь вручную по тексту трансформера, а не взята из кода.
void rotate_by_axes(double* v, int64_t head_dim, double theta,
                    const std::vector<int>& axis_of_pair, const int64_t* pos) {
  for (int64_t p = 0; p < head_dim / 2; ++p) {
    const double angle =
        static_cast<double>(pos[axis_of_pair[static_cast<std::size_t>(p)]]) *
        std::pow(theta, -2.0 * p / static_cast<double>(head_dim));
    const double a = v[2 * p];
    const double b = v[2 * p + 1];
    v[2 * p] = a * std::cos(angle) - b * std::sin(angle);
    v[2 * p + 1] = a * std::sin(angle) + b * std::cos(angle);
  }
}

llm::Tensor reference_layer(const llm::nn::ModelConfig& config,
                            std::vector<llm::nn::NamedParameter>* params,
                            const llm::Tensor& input,
                            const MropePositions& positions,
                            const std::vector<int>& axis_of_pair) {
  const int64_t batch = input.dim(0);
  const int64_t seq = input.dim(1);
  const int64_t hd = config.head_dim();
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
      const std::size_t at = static_cast<std::size_t>(t);
      q[at] = project(wq, x);
      k[at] = project(wk, x);
      v[at] = project(wv, x);
      const int64_t pos[3] = {positions.axis[0][at], positions.axis[1][at],
                              positions.axis[2][at]};
      for (int64_t h = 0; h < config.n_heads; ++h) {
        rotate_by_axes(&q[at][static_cast<std::size_t>(h * hd)], hd, theta,
                       axis_of_pair, pos);
      }
      for (int64_t h = 0; h < config.n_kv_heads; ++h) {
        rotate_by_axes(&k[at][static_cast<std::size_t>(h * hd)], hd, theta,
                       axis_of_pair, pos);
      }
    }
    for (int64_t i = 0; i < seq; ++i) {
      std::vector<double> concat(static_cast<std::size_t>(config.d_model), 0.0);
      for (int64_t h = 0; h < config.n_heads; ++h) {
        const int64_t kv = h / repeats;
        std::vector<double> score;
        for (int64_t j = 0; j <= i; ++j) {
          double dot = 0.0;
          for (int64_t d = 0; d < hd; ++d) {
            dot += q[static_cast<std::size_t>(i)]
                    [static_cast<std::size_t>(h * hd + d)] *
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

// Текст 2, картинка 1x2x2, текст 3: девять токенов, оси разведены.
std::vector<MropeSegment> sample_segments() {
  std::vector<MropeSegment> parts;
  parts.push_back(text(2));
  parts.push_back(image(1, 2, 2));
  parts.push_back(text(3));
  return parts;
}

}  // namespace

LLM_TEST(Mrope, LayoutMatchesHandComputedPositions) {
  // Выписано по get_vision_position_ids: T = start + шаг * кадр, H = start +
  // строка, W = start + столбец; после картинки счёт идёт с максимума + 1.
  const MropeLayout a = llm::nn::mrope_layout(sample_segments());
  const int64_t t[9] = {0, 1, 2, 2, 2, 2, 4, 5, 6};
  const int64_t h[9] = {0, 1, 2, 2, 3, 3, 4, 5, 6};
  const int64_t w[9] = {0, 1, 2, 3, 2, 3, 4, 5, 6};
  for (std::size_t i = 0; i < 9; ++i) {
    LLM_CHECK_EQ(a.positions.axis[0][i], t[i]);
    LLM_CHECK_EQ(a.positions.axis[1][i], h[i]);
    LLM_CHECK_EQ(a.positions.axis[2][i], w[i]);
  }
  // Токенов девять, следующая позиция 7: сдвиг -2.
  LLM_CHECK_EQ(a.delta, static_cast<int64_t>(-2));

  // Видео из двух кадров с шагом по времени 2.5: номера кадров 0 и 2 (целая
  // часть 2.5), плюс начало; ось времени уходит дальше осей H и W — и
  // продолжение текста идёт от максимума по ВСЕМ осям.
  std::vector<MropeSegment> parts;
  parts.push_back(text(1));
  parts.push_back(image(2, 1, 2, 2.5));
  parts.push_back(text(1));
  const MropeLayout b = llm::nn::mrope_layout(parts);
  const int64_t bt[6] = {0, 1, 1, 3, 3, 4};
  const int64_t bh[6] = {0, 1, 1, 1, 1, 4};
  const int64_t bw[6] = {0, 1, 2, 1, 2, 4};
  for (std::size_t i = 0; i < 6; ++i) {
    LLM_CHECK_EQ(b.positions.axis[0][i], bt[i]);
    LLM_CHECK_EQ(b.positions.axis[1][i], bh[i]);
    LLM_CHECK_EQ(b.positions.axis[2][i], bw[i]);
  }
  LLM_CHECK_EQ(b.delta, static_cast<int64_t>(5 - 6));

  // Чисто текст: оси равны номеру, сдвиг нулевой.
  std::vector<MropeSegment> only;
  only.push_back(text(4));
  const MropeLayout c = llm::nn::mrope_layout(only);
  LLM_CHECK_EQ(c.delta, static_cast<int64_t>(0));
  for (int axis = 0; axis < 3; ++axis) {
    for (int64_t i = 0; i < 4; ++i) {
      LLM_CHECK_EQ(c.positions.axis[axis][static_cast<std::size_t>(i)], i);
    }
  }
  const MropePositions step = llm::nn::mrope_text_positions(9, 2, -2);
  LLM_CHECK_EQ(step.axis[1][0], static_cast<int64_t>(7));
  LLM_CHECK_EQ(step.axis[2][1], static_cast<int64_t>(8));
  LLM_EXPECT_THROWS(llm::nn::mrope_layout({image(0, 1, 1)}));
}

LLM_TEST(Mrope, PairAxesFollowBothLayouts) {
  using llm::ops::mrope_pair_axes;
  // Подряд идущие куски: Qwen2-VL, freq.split(section), ось i % 3.
  const std::vector<int> a = mrope_pair_axes({2, 3, 3}, false, 8);
  const int want_a[8] = {0, 0, 1, 1, 1, 2, 2, 2};
  for (std::size_t i = 0; i < 8; ++i) {
    LLM_CHECK_EQ(a[i], want_a[i]);
  }
  // Перемежение Qwen3-VL: T, H, W, T, H, W...; пары 1,4,7.. до 3*section[1] у
  // H и 2,5,8.. до 3*section[2] у W, остальное T.
  const std::vector<int> b = mrope_pair_axes({3, 2, 2}, true, 7);
  const int want_b[7] = {0, 1, 2, 0, 1, 2, 0};
  for (std::size_t i = 0; i < 7; ++i) {
    LLM_CHECK_EQ(b[i], want_b[i]);
  }
  // Короткие куски H и W: за пределом 3*section пары остаются у T.
  const std::vector<int> c = mrope_pair_axes({5, 1, 1}, true, 7);
  const int want_c[7] = {0, 1, 2, 0, 0, 0, 0};
  for (std::size_t i = 0; i < 7; ++i) {
    LLM_CHECK_EQ(c[i], want_c[i]);
  }
  // Куски разной длины: граница у H считается по section[1], у W — по
  // section[2], и поменять их местами можно, только если они равны.
  const std::vector<int> d = mrope_pair_axes({4, 1, 2}, true, 7);
  const int want_d[7] = {0, 1, 2, 0, 0, 2, 0};
  for (std::size_t i = 0; i < 7; ++i) {
    LLM_CHECK_EQ(d[i], want_d[i]);
  }
  const std::vector<int> e = mrope_pair_axes({1, 3, 2}, false, 6);
  const int want_e[6] = {0, 1, 1, 1, 2, 2};
  for (std::size_t i = 0; i < 6; ++i) {
    LLM_CHECK_EQ(e[i], want_e[i]);
  }
  LLM_EXPECT_THROWS(mrope_pair_axes({2, 2, 2}, false, 7));
  LLM_EXPECT_THROWS(mrope_pair_axes({3, 3, 3}, false, 7));
  LLM_EXPECT_THROWS(mrope_pair_axes({2, 2}, false, 4));
  LLM_EXPECT_THROWS(mrope_pair_axes({4, -1, 3}, false, 6));
}

LLM_TEST(Mrope, RopeTableMatchesRopeOnConsecutivePositions) {
  const llm::Tensor input = random_tensor(llm::Shape({3, 5, 6}), 41);
  std::vector<int64_t> table;
  for (int64_t row = 0; row < 5; ++row) {
    for (int64_t pair = 0; pair < 3; ++pair) {
      table.push_back(4 + row);
    }
  }
  const llm::Tensor a = llm::ops::rope(input, 4, 50.0f).contiguous();
  const llm::Tensor b = llm::ops::rope_table(input, table, 50.0f).contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], "элемент " << i);
  }
  std::vector<int64_t> wrong(table.begin(), table.end() - 1);
  LLM_EXPECT_THROWS(llm::ops::rope_table(input, wrong, 50.0f));
}

LLM_TEST(Mrope, LayerMatchesFormulaWrittenWithLoops) {
  const MropeLayout layout = llm::nn::mrope_layout(sample_segments());
  // Оси пар выписаны вручную: шесть пар, куски по две.
  const std::vector<int> sectioned = {0, 0, 1, 1, 2, 2};
  const std::vector<int> interleaved = {0, 1, 2, 0, 1, 2};
  double worst_gap = 0.0;
  for (int variant = 0; variant < 2; ++variant) {
    const llm::nn::ModelConfig config = mrope_config(variant == 1);
    llm::Rng rng(97);
    llm::nn::Attention layer(config, &rng);
    std::vector<llm::nn::NamedParameter> params;
    layer.collect("attn", &params);
    fill_all(&params, 3000, 1.2f);
    const llm::Tensor input =
        random_tensor(llm::Shape({2, 9, config.d_model}), 42, -1.5f, 1.5f);
    const llm::autograd::NoGradGuard no_grad;
    const llm::Tensor got = layer
                                .forward(Var::constant(input), 0, nullptr, 0,
                                         nullptr, &layout.positions)
                                .value();
    const llm::Tensor want =
        reference_layer(config, &params, input, layout.positions,
                        variant == 1 ? interleaved : sectioned);
    const double gap = relative_gap(got, want);
    worst_gap = std::max(worst_gap, gap);
    // Раскладки не взаимозаменяемы: эталон соседней должен расходиться,
    // иначе тест не различил бы их.
    const llm::Tensor other =
        reference_layer(config, &params, input, layout.positions,
                        variant == 1 ? sectioned : interleaved);
    LLM_CHECK_MSG(relative_gap(got, other) > 1e-3,
                  "раскладки не различаются на этих данных");
  }
  std::fprintf(stderr, "  M-RoPE: слой против формулы %.3e\n", worst_gap);
  LLM_CHECK_MSG(worst_gap < 4.5e-6, "расходится на " << worst_gap);
}

LLM_TEST(Mrope, TextOnlyPositionsAreBitEqualToOrdinaryRope) {
  const llm::nn::ModelConfig config = mrope_config(false);
  const llm::nn::ModelConfig plain = without_mrope(config);
  llm::nn::Model with(config, 7070);
  llm::nn::Model without(plain, 7070);
  // Веса заметной величины: при начальном разбросе логиты почти равны
  // независимо от позиций, и сравнение ничего бы не различало.
  std::vector<llm::nn::NamedParameter> pa = with.parameters();
  std::vector<llm::nn::NamedParameter> pb = without.parameters();
  fill_all(&pa, 4000, 1.5f);
  fill_all(&pb, 4000, 1.5f);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6};
  const llm::Tensor base = without.forward(ids, 1, 9).value().contiguous();
  const MropePositions text_only = llm::nn::mrope_text_positions(0, 9, 0);
  const llm::Tensor a =
      with.forward(ids, 1, 9, 0, nullptr, nullptr, nullptr, &text_only)
          .value()
          .contiguous();
  const llm::Tensor b = with.forward(ids, 1, 9).value().contiguous();
  for (int64_t i = 0; i < base.numel(); ++i) {
    LLM_CHECK_MSG(base.data()[i] == a.data()[i], "с позициями, логит " << i);
    LLM_CHECK_MSG(base.data()[i] == b.data()[i], "без позиций, логит " << i);
  }
  // Разведённые оси меняют ответ — иначе предыдущая проверка была бы пустой.
  const MropeLayout layout = llm::nn::mrope_layout(sample_segments());
  const llm::Tensor c =
      with.forward(ids, 1, 9, 0, nullptr, nullptr, nullptr, &layout.positions)
          .value()
          .contiguous();
  LLM_CHECK(relative_gap(c, base) > 1e-3);
}

LLM_TEST(Mrope, CachedGenerationWithDeltaMatchesFullPass) {
  const llm::nn::ModelConfig config = mrope_config(true);
  llm::nn::Model model(config, 8181);
  std::vector<llm::nn::NamedParameter> weights = model.parameters();
  fill_all(&weights, 4100, 1.5f);
  const MropeLayout prompt = llm::nn::mrope_layout(sample_segments());
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6, 11, 12, 13};
  // Полный проход по 12 токенам: к девяти добавлен текст из трёх.
  std::vector<MropeSegment> longer = sample_segments();
  longer.back().length += 3;
  const MropeLayout all = llm::nn::mrope_layout(longer);
  LLM_CHECK_EQ(all.delta, prompt.delta);
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor full =
      model.forward(ids, 1, 12, 0, nullptr, nullptr, nullptr, &all.positions)
          .value()
          .contiguous();

  llm::nn::KvCache cache(config, 1);
  const std::vector<int32_t> head(ids.begin(), ids.begin() + 9);
  model.forward(head, 1, 9, 0, &cache, nullptr, nullptr, &prompt.positions);
  double worst = 0.0;
  for (int64_t n = 9; n < 12; ++n) {
    const MropePositions step =
        llm::nn::mrope_text_positions(n, 1, prompt.delta);
    const std::vector<int32_t> one(1, ids[static_cast<std::size_t>(n)]);
    const llm::Tensor logits =
        model.forward(one, 1, 1, n, &cache, nullptr, nullptr, &step)
            .value()
            .contiguous();
    for (int64_t c = 0; c < config.vocab_size; ++c) {
      worst = std::max(worst, static_cast<double>(
                                  std::fabs(logits(0, 0, c) - full(0, n, c))));
    }
  }
  std::fprintf(stderr, "  M-RoPE: кэш против полного прохода %.3e\n", worst);
  LLM_CHECK_MSG(worst < 1e-5, "расходится на " << worst);
}

LLM_TEST(Mrope, GradientsMatchFiniteDifferences) {
  const llm::nn::ModelConfig config = mrope_config(false);
  llm::Rng rng(98);
  llm::nn::Attention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 3100, 1.0f);
  const MropeLayout layout = llm::nn::mrope_layout(sample_segments());
  const llm::Tensor input =
      random_tensor(llm::Shape({1, 9, config.d_model}), 43, -1.0f, 1.0f);
  const auto fn = [&](const std::vector<Var>& in) {
    return llm::testing::weighted_sum(
        layer.forward(in[0], 0, nullptr, 0, nullptr, &layout.positions), 78);
  };
  LLM_EXPECT_GRADCHECK(fn, std::vector<llm::Tensor>({input}));
}

LLM_TEST(Mrope, ConfigValidationAndIdentity) {
  const llm::nn::ModelConfig base = mrope_config(false);
  LLM_CHECK(base.mrope());
  LLM_CHECK(base.to_string().find("mrope=2/2/2") != std::string::npos);
  llm::nn::ModelConfig other = base;
  LLM_CHECK(other == base);
  other.mrope_interleaved = true;
  LLM_CHECK(!(other == base));
  // Каждое поле порознь: сравнение, пропустившее одно, молчало бы о нём.
  other = base;
  other.mrope_time = 3;
  LLM_CHECK(!(other == base));
  other = base;
  other.mrope_height = 3;
  LLM_CHECK(!(other == base));
  other = base;
  other.mrope_width = 3;
  LLM_CHECK(!(other == base));

  const auto rejects = [](const llm::nn::ModelConfig& c) {
    LLM_EXPECT_THROWS(c.validate());
  };
  llm::nn::ModelConfig c = base;
  c.mrope_width = 3;  // сумма не равна числу пар
  rejects(c);
  c = base;
  c.mrope_time = -1;
  c.mrope_width = 5;
  rejects(c);
  c = base;
  c.position = llm::nn::PositionKind::kLearned;
  rejects(c);
  c = base;
  c.dca_chunk_size = 6;
  c.dca_local_size = 2;
  rejects(c);
  c = base;
  c.rope_rotary_dim = 8;
  rejects(c);
  c = base;
  c.mtp_depth = 1;
  rejects(c);
  c = without_mrope(base);
  c.mrope_interleaved = true;
  rejects(c);
}

LLM_TEST(Mrope, CheckpointKeepsConfigAndLogits) {
  for (int variant = 0; variant < 2; ++variant) {
    // Куски разной длины: поменянные местами при записи поля не совпали бы.
    llm::nn::ModelConfig config = mrope_config(variant == 1);
    config.mrope_time = 1;
    config.mrope_height = 2;
    config.mrope_width = 3;
    config.validate();
    llm::nn::Model source(config, 5151);
    const std::string path = "/tmp/llm_mrope_checkpoint.bin";
    llm::serialize::save_checkpoint(path, &source, 4);
    llm::nn::Model restored(config, 1);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &restored),
                 static_cast<int64_t>(4));
    LLM_CHECK(restored.config() == config);
    const MropeLayout layout = llm::nn::mrope_layout(sample_segments());
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6};
    const llm::Tensor a =
        source
            .forward(ids, 1, 9, 0, nullptr, nullptr, nullptr, &layout.positions)
            .value()
            .contiguous();
    const llm::Tensor b =
        restored
            .forward(ids, 1, 9, 0, nullptr, nullptr, nullptr, &layout.positions)
            .value()
            .contiguous();
    for (int64_t i = 0; i < a.numel(); ++i) {
      LLM_CHECK_MSG(a.data()[i] == b.data()[i], "логит " << i);
    }
    std::remove(path.c_str());
  }
}

// --- чтение текстовой части файлов моделей с изображениями ---

namespace {

// Плоская выкладка Qwen2-VL / Qwen2.5-VL: поля текста на верхнем уровне рядом
// с vision_config и номерами служебных токенов. Размеры малые; head_dim = 12,
// то есть шесть пар.
std::string flat_vl_config(const std::string& kind, const std::string& rope,
                           const std::string& extra) {
  return std::string(
             "{\"architectures\":[\"Qwen2VLForConditionalGeneration\"],"
             "\"model_type\":\"") +
         kind +
         "\",\"vocab_size\":16,\"hidden_size\":48,"
         "\"intermediate_size\":24,\"num_hidden_layers\":2,"
         "\"num_attention_heads\":4,\"num_key_value_heads\":2,"
         "\"hidden_act\":\"silu\",\"rms_norm_eps\":1e-06,"
         "\"max_position_embeddings\":32768,\"rope_theta\":1000000.0,"
         "\"use_sliding_window\":false,\"max_window_layers\":2,"
         "\"tie_word_embeddings\":false," +
         rope +
         ",\"vision_config\":{\"depth\":2,\"hidden_size\":16,\"embed_dim\":16,"
         "\"num_heads\":2,\"window_size\":56,\"fullatt_block_indexes\":[1]},"
         "\"image_token_id\":15,\"video_token_id\":14,"
         "\"vision_start_token_id\":13,\"vision_end_token_id\":12" +
         extra + "}";
}

const char* kRopeQwen2 =
    "\"rope_scaling\":{\"type\":\"mrope\",\"mrope_section\":[1,2,3]}";

// Вложенная выкладка Qwen3-VL: текст в text_config.
std::string nested_vl_config(const std::string& outer_extra) {
  return std::string(
             "{\"architectures\":[\"Qwen3VLForConditionalGeneration\"],"
             "\"model_type\":\"qwen3_vl\",\"image_token_id\":15,"
             "\"video_token_id\":14,\"vision_start_token_id\":13,"
             "\"vision_end_token_id\":12,\"tie_word_embeddings\":true,"
             "\"vision_config\":{\"depth\":2,\"deepstack_visual_indexes\":[0,1]"
             "},"
             "\"text_config\":{\"model_type\":\"qwen3_vl_text\","
             "\"vocab_size\":16,\"hidden_size\":48,\"intermediate_size\":24,"
             "\"num_hidden_layers\":2,\"num_attention_heads\":4,"
             "\"num_key_value_heads\":2,\"head_dim\":12,"
             "\"hidden_act\":\"silu\",\"rms_norm_eps\":1e-06,"
             "\"attention_bias\":false,\"max_position_embeddings\":32768,"
             "\"rope_parameters\":{\"rope_type\":\"default\","
             "\"rope_theta\":5000000.0,\"mrope_interleaved\":true,"
             "\"mrope_section\":[3,2,1]}}") +
         outer_extra + "}";
}

}  // namespace

LLM_TEST(MropeFiles, FlatLayoutIsReadAsTextWithSections) {
  for (const char* kind : {"qwen2_vl", "qwen2_5_vl"}) {
    const llm::serialize::HfConfig config = llm::serialize::parse_hf_config(
        flat_vl_config(kind, kRopeQwen2, ""), "vl", 16);
    LLM_CHECK(config.vision_wrapper);
    LLM_CHECK_EQ(config.model.mrope_time, static_cast<int64_t>(1));
    LLM_CHECK_EQ(config.model.mrope_height, static_cast<int64_t>(2));
    LLM_CHECK_EQ(config.model.mrope_width, static_cast<int64_t>(3));
    LLM_CHECK(!config.model.mrope_interleaved);
    LLM_CHECK(config.model.attention_qkv_bias);
    LLM_CHECK(!config.model.qk_norm);
    LLM_CHECK(config.model.rope_theta == 1000000.0f);
    LLM_CHECK(!config.tie_embeddings);
    LLM_CHECK_EQ(config.architecture,
                 std::string("Qwen2VLForConditionalGeneration"));
    // Поля изображений записаны как пропущенные, а не потеряны молча.
    LLM_CHECK(std::find(config.ignored.begin(), config.ignored.end(),
                        "vision_config") != config.ignored.end());
  }
}

LLM_TEST(MropeFiles, NestedLayoutIsReadWithInterleavingAndOuterTie) {
  const llm::serialize::HfConfig config =
      llm::serialize::parse_hf_config(nested_vl_config(""), "vl3", 16);
  LLM_CHECK(config.vision_wrapper);
  LLM_CHECK_EQ(config.model.mrope_time, static_cast<int64_t>(3));
  LLM_CHECK_EQ(config.model.mrope_height, static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.model.mrope_width, static_cast<int64_t>(1));
  // Перемежение — свойство кода Qwen3-VL и поля mrope_interleaved не требует.
  LLM_CHECK(config.model.mrope_interleaved);
  LLM_CHECK(config.model.qk_norm);
  LLM_CHECK(!config.model.attention_qkv_bias);
  LLM_CHECK(config.model.rope_theta == 5000000.0f);
  // tie_word_embeddings стоит снаружи text_config.
  LLM_CHECK(config.tie_embeddings);
  LLM_CHECK(config.model.tie_embeddings);
  LLM_CHECK_EQ(config.architecture,
               std::string("Qwen3VLForConditionalGeneration"));
}

LLM_TEST(MropeFiles, DefaultsRefusalsAndPlainFamilies) {
  // Без mrope_section и без rope_theta: умолчания кода. Голова 128 (1024/8),
  // 64 пары — ровно 16+24+24.
  const std::string tiny_head =
      "{\"model_type\":\"qwen2_5_vl\",\"vocab_size\":16,\"hidden_size\":1024,"
      "\"intermediate_size\":24,\"num_hidden_layers\":1,"
      "\"num_attention_heads\":8,\"num_key_value_heads\":2,"
      "\"rms_norm_eps\":1e-06,\"vision_config\":{}}";
  const llm::serialize::HfConfig defaults =
      llm::serialize::parse_hf_config(tiny_head, "vl", 16);
  LLM_CHECK_EQ(defaults.model.mrope_time, static_cast<int64_t>(16));
  LLM_CHECK_EQ(defaults.model.mrope_height, static_cast<int64_t>(24));
  LLM_CHECK_EQ(defaults.model.mrope_width, static_cast<int64_t>(24));
  LLM_CHECK(defaults.model.rope_theta == 1000000.0f);

  const auto parse = [](const std::string& text) {
    return llm::serialize::parse_hf_config(text, "vl", 16);
  };
  // Умолчания Qwen3-VL: [24, 20, 20], основание пятьсот тысяч, перемежение.
  const std::string qwen3_default =
      "{\"model_type\":\"qwen3_vl\",\"text_config\":{\"vocab_size\":16,"
      "\"hidden_size\":1024,\"intermediate_size\":24,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":8,"
      "\"num_key_value_heads\":2,\"head_dim\":128,"
      "\"rms_norm_eps\":1e-06},\"vision_config\":{}}";
  const llm::serialize::HfConfig q3 =
      llm::serialize::parse_hf_config(qwen3_default, "vl3", 16);
  LLM_CHECK_EQ(q3.model.mrope_time, static_cast<int64_t>(24));
  LLM_CHECK_EQ(q3.model.mrope_height, static_cast<int64_t>(20));
  LLM_CHECK_EQ(q3.model.mrope_width, static_cast<int64_t>(20));
  LLM_CHECK(q3.model.mrope_interleaved);
  LLM_CHECK(q3.model.rope_theta == 500000.0f);

  // Сумма кусков не равна числу пар (по умолчанию 64 против шести).
  LLM_EXPECT_THROWS(parse(flat_vl_config("qwen2_vl", "\"x\":1", "")));
  // Три числа обязательны.
  LLM_EXPECT_THROWS(parse(flat_vl_config(
      "qwen2_vl", "\"rope_scaling\":{\"mrope_section\":[3,3]}", "")));
  LLM_EXPECT_THROWS(parse(flat_vl_config(
      "qwen2_vl", "\"rope_scaling\":{\"mrope_section\":[1,2,1,2]}", "")));
  // Незнакомое поле верхнего уровня плоской выкладки и рядом с text_config.
  LLM_EXPECT_THROWS(
      parse(flat_vl_config("qwen2_vl", kRopeQwen2, ",\"mystery\":1")));
  LLM_EXPECT_THROWS(parse(nested_vl_config(",\"mystery\":1")));
  // Родственные типы, которых мы не читаем.
  LLM_EXPECT_THROWS(
      parse("{\"model_type\":\"qwen3_vl_moe\",\"vocab_size\":16,\"hidden_"
            "size\":48}"));
  // mrope_section у обычного qwen2 по-прежнему не принимается: поле осмысленно
  // только вместе с позициями изображений.
  const std::string plain =
      "{\"model_type\":\"qwen2\",\"vocab_size\":16,\"hidden_size\":48,"
      "\"intermediate_size\":24,\"num_hidden_layers\":2,"
      "\"num_attention_heads\":4,\"num_key_value_heads\":2,"
      "\"rms_norm_eps\":1e-06,\"rope_scaling\":{\"mrope_section\":[1,2,3]}}";
  LLM_EXPECT_THROWS(parse(plain));
  // Записать описание M-RoPE в config.json qwen2/qwen3 нельзя: ось позиции
  // потерялась бы.
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(mrope_config(false)));
}

LLM_TEST(MropeFiles, WeightsAreReadFromBothPrefixesAndVisionIsSkipped) {
  for (int kind = 0; kind < 2; ++kind) {
    const llm::serialize::HfConfig config =
        kind == 0
            ? llm::serialize::parse_hf_config(
                  flat_vl_config("qwen2_vl", kRopeQwen2, ""), "vl", 16)
            : llm::serialize::parse_hf_config(nested_vl_config(""), "vl3", 16);
    llm::nn::Model source(config.model, 9191);
    std::vector<llm::nn::NamedParameter> weights = source.parameters();
    fill_all(&weights, 5000, 1.5f);
    const MropeLayout layout = llm::nn::mrope_layout(sample_segments());
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6};
    const llm::Tensor before =
        source
            .forward(ids, 1, 9, 0, nullptr, nullptr, nullptr, &layout.positions)
            .value()
            .contiguous();
    const std::vector<llm::serialize::NamedTensor> plain =
        llm::serialize::export_hf_weights(&source);

    // Три вида одного файла: прежняя выкладка, нынешняя и их смесь не нужна —
    // смесь должна отвергаться.
    for (int layout_kind = 0; layout_kind < 3; ++layout_kind) {
      std::vector<llm::serialize::NamedTensor> file;
      for (std::size_t i = 0; i < plain.size(); ++i) {
        llm::serialize::NamedTensor tensor = plain[i];
        const bool inner = tensor.name.compare(0, 6, "model.") == 0;
        if (inner && layout_kind >= 1) {
          tensor.name = "model.language_model." + tensor.name.substr(6);
        }
        file.push_back(tensor);
      }
      const char* vision_names[2] = {
          layout_kind == 0 ? "visual.blocks.0.attn.qkv.weight"
                           : "model.visual.blocks.0.attn.qkv.weight",
          layout_kind == 0 ? "visual.merger.mlp.0.bias"
                           : "model.visual.merger.mlp.0.bias"};
      for (int v = 0; v < 2; ++v) {
        llm::serialize::NamedTensor tower;
        tower.name = vision_names[v];
        tower.value = llm::Tensor::zeros(llm::Shape({2, 3}));
        file.push_back(tower);
      }
      if (layout_kind == 2) {
        // Тот же тензор под обоими именами: какой настоящий — неизвестно.
        llm::serialize::NamedTensor twin = plain[0];
        file.push_back(twin);
      }
      const std::string path = "/tmp/llm_mrope_vl.safetensors";
      llm::serialize::write_safetensors(path, file);
      const llm::serialize::SafeTensors loaded =
          llm::serialize::SafeTensors::load(path);
      llm::nn::Model restored(config.model, 1);
      if (layout_kind == 2) {
        LLM_EXPECT_THROWS(
            llm::serialize::import_hf_weights(loaded, config, &restored));
        std::remove(path.c_str());
        continue;
      }
      const llm::serialize::HfImportReport report =
          llm::serialize::import_hf_weights(loaded, config, &restored);
      LLM_CHECK_EQ(report.vision_skipped, static_cast<int64_t>(2));
      LLM_CHECK_MSG(
          report.unused.empty(),
          "не прочитано: " << report.unused.size() << " тензоров, "
                           << (report.unused.empty() ? std::string()
                                                     : report.unused[0]));
      const llm::Tensor after = restored
                                    .forward(ids, 1, 9, 0, nullptr, nullptr,
                                             nullptr, &layout.positions)
                                    .value()
                                    .contiguous();
      for (int64_t i = 0; i < before.numel(); ++i) {
        LLM_CHECK_MSG(before.data()[i] == after.data()[i],
                      "логит " << i << ", выкладка " << layout_kind);
      }
      std::remove(path.c_str());
    }

    // Модели, расходящиеся с описанием только разметкой осей, тоже не
    // подходят: размеры весов те же, и молча загрузилось бы.
    for (int skew = 0; skew < 4; ++skew) {
      llm::nn::ModelConfig other = config.model;
      if (skew == 0) {
        other.mrope_interleaved = !other.mrope_interleaved;
      } else if (skew == 1) {
        std::swap(other.mrope_time, other.mrope_height);
      } else if (skew == 2) {
        std::swap(other.mrope_height, other.mrope_width);
      } else {
        std::swap(other.mrope_time, other.mrope_width);
      }
      if (skew > 0 && other == config.model) {
        continue;  // куски равны, перестановка ничего не меняет
      }
      other.validate();
      llm::nn::Model skewed(other, 1);
      const std::string skew_path = "/tmp/llm_mrope_vl3.safetensors";
      llm::serialize::write_safetensors(skew_path, plain);
      const llm::serialize::SafeTensors skew_file =
          llm::serialize::SafeTensors::load(skew_path);
      LLM_EXPECT_THROWS(
          llm::serialize::import_hf_weights(skew_file, config, &skewed));
      std::remove(skew_path.c_str());
    }

    // Модель, собранная без M-RoPE, к такому описанию не подходит.
    llm::nn::ModelConfig wrong = config.model;
    wrong.mrope_time = 0;
    wrong.mrope_height = 0;
    wrong.mrope_width = 0;
    wrong.mrope_interleaved = false;
    llm::nn::Model plain_model(wrong, 1);
    const std::string path = "/tmp/llm_mrope_vl2.safetensors";
    llm::serialize::write_safetensors(path, plain);
    const llm::serialize::SafeTensors loaded =
        llm::serialize::SafeTensors::load(path);
    LLM_EXPECT_THROWS(
        llm::serialize::import_hf_weights(loaded, config, &plain_model));
    std::remove(path.c_str());
  }
}
