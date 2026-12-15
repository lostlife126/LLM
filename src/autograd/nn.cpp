#include "autograd/nn.h"

#include <cmath>
#include <utility>
#include <vector>

#include "core/check.h"
#include "ops/causal_conv.h"
#include "ops/delta_rule.h"
#include "ops/diagonal_scan.h"
#include "ops/elementwise.h"
#include "ops/embedding.h"
#include "ops/loss.h"
#include "ops/nn.h"
#include "ops/rope.h"

namespace llm {
namespace autograd {
namespace {

bool tracking(const Var& a) { return grad_enabled() && a.requires_grad(); }

}  // namespace

Var rms_norm(const Var& input, const Var& weight, float eps,
             bool zero_centered) {
  Tensor value =
      ops::rms_norm(input.value(), weight.value(), eps, zero_centered);
  if (!grad_enabled() || (!input.requires_grad() && !weight.requires_grad())) {
    return Var::constant(std::move(value));
  }

  std::vector<NodePtr> parents;
  const NodePtr input_node = input.requires_grad() ? input.node() : nullptr;
  const NodePtr weight_node = weight.requires_grad() ? weight.node() : nullptr;
  if (input_node) {
    parents.push_back(input_node);
  }
  if (weight_node) {
    parents.push_back(weight_node);
  }

  const Tensor saved_input = input.value();
  const Tensor saved_weight = weight.value();

  return Var::from_op(std::move(value), "rms_norm", std::move(parents),
                      [input_node, weight_node, saved_input, saved_weight, eps,
                       zero_centered](const Tensor& grad) {
                        // Одно ядро отдаёт оба градиента сразу: они делят одну
                        // и ту же редукцию по строке, и считать её дважды было
                        // бы расточительно.
                        Tensor grad_input;
                        Tensor grad_weight;
                        ops::rms_norm_backward(grad, saved_input, saved_weight,
                                               eps, &grad_input, &grad_weight,
                                               zero_centered);
                        // std::move, а не копия. Перегрузка accumulate для
                        // временных значений забирает буфер вместо клонирования
                        // — ради этого она и заведена, — а здесь тензоры
                        // размером с активации и больше не нужны никому.
                        if (input_node) {
                          input_node->accumulate(std::move(grad_input));
                        }
                        if (weight_node) {
                          weight_node->accumulate(std::move(grad_weight));
                        }
                      });
}

Var layer_norm(const Var& input, const Var& weight, const Var& bias,
               float eps) {
  Tensor value =
      ops::layer_norm(input.value(), weight.value(), bias.value(), eps);
  if (!grad_enabled() || (!input.requires_grad() && !weight.requires_grad() &&
                          !bias.requires_grad())) {
    return Var::constant(std::move(value));
  }

  std::vector<NodePtr> parents;
  const NodePtr input_node = input.requires_grad() ? input.node() : nullptr;
  const NodePtr weight_node = weight.requires_grad() ? weight.node() : nullptr;
  const NodePtr bias_node = bias.requires_grad() ? bias.node() : nullptr;
  if (input_node) {
    parents.push_back(input_node);
  }
  if (weight_node) {
    parents.push_back(weight_node);
  }
  if (bias_node) {
    parents.push_back(bias_node);
  }

  const Tensor saved_input = input.value();
  const Tensor saved_weight = weight.value();

  return Var::from_op(std::move(value), "layer_norm", std::move(parents),
                      [input_node, weight_node, bias_node, saved_input,
                       saved_weight, eps](const Tensor& grad) {
                        Tensor grad_input;
                        Tensor grad_weight;
                        Tensor grad_bias;
                        ops::layer_norm_backward(grad, saved_input,
                                                 saved_weight, eps, &grad_input,
                                                 &grad_weight, &grad_bias);
                        if (input_node) {
                          input_node->accumulate(std::move(grad_input));
                        }
                        if (weight_node) {
                          weight_node->accumulate(std::move(grad_weight));
                        }
                        if (bias_node) {
                          bias_node->accumulate(std::move(grad_bias));
                        }
                      });
}

Var softmax(const Var& input) {
  Tensor value = ops::softmax(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  // Обратному проходу нужен выход, а не вход: пересчитывать softmax заново
  // дороже, чем сохранить готовый результат.
  const Tensor saved_output = value;
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "softmax", {node},
      [node, saved_output](const Tensor& grad) {
        node->accumulate(ops::softmax_backward(grad, saved_output));
      });
}

Var causal_conv1d(const Var& input, const Var& weight, const Tensor& state,
                  Tensor* final_state) {
  Tensor out =
      ops::causal_conv1d(input.value(), weight.value(), state, final_state);
  if (!grad_enabled() || (!input.requires_grad() && !weight.requires_grad())) {
    return Var::constant(std::move(out));
  }

  const NodePtr input_node = input.requires_grad() ? input.node() : nullptr;
  const NodePtr weight_node = weight.requires_grad() ? weight.node() : nullptr;
  std::vector<NodePtr> parents;
  if (input_node) {
    parents.push_back(input_node);
  }
  if (weight_node) {
    parents.push_back(weight_node);
  }

  const Tensor saved_input = input.value();
  const Tensor saved_weight = weight.value();
  const Tensor saved_state = state;

  return Var::from_op(std::move(out), "causal_conv1d", std::move(parents),
                      [input_node, weight_node, saved_input, saved_weight,
                       saved_state](const Tensor& grad) {
                        Tensor grad_input;
                        Tensor grad_weight;
                        ops::causal_conv1d_backward(
                            grad, saved_input, saved_weight, saved_state,
                            &grad_input, &grad_weight, nullptr);
                        if (input_node) {
                          input_node->accumulate(std::move(grad_input));
                        }
                        if (weight_node) {
                          weight_node->accumulate(std::move(grad_weight));
                        }
                      });
}

Var diagonal_scan(const Var& decay, const Var& input,
                  const Tensor& initial_state, Tensor* final_state) {
  Tensor out = ops::diagonal_scan(decay.value(), input.value(), initial_state,
                                  final_state);
  if (!grad_enabled() || (!decay.requires_grad() && !input.requires_grad())) {
    return Var::constant(std::move(out));
  }
  const NodePtr decay_node = decay.requires_grad() ? decay.node() : nullptr;
  const NodePtr input_node = input.requires_grad() ? input.node() : nullptr;
  std::vector<NodePtr> parents;
  if (decay_node) {
    parents.push_back(decay_node);
  }
  if (input_node) {
    parents.push_back(input_node);
  }
  const Tensor saved_decay = decay.value();
  const Tensor saved_input = input.value();
  const Tensor saved_state = initial_state;
  return Var::from_op(std::move(out), "diagonal_scan", std::move(parents),
                      [decay_node, input_node, saved_decay, saved_input,
                       saved_state](const Tensor& grad) {
                        Tensor grad_decay;
                        Tensor grad_input;
                        ops::diagonal_scan_backward(
                            grad, saved_decay, saved_input, saved_state,
                            &grad_decay, &grad_input, nullptr);
                        if (decay_node) {
                          decay_node->accumulate(std::move(grad_decay));
                        }
                        if (input_node) {
                          input_node->accumulate(std::move(grad_input));
                        }
                      });
}

Var sqrt_bounded(const Var& input) {
  Tensor value = ops::sqrt(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value().contiguous();
  const NodePtr node = input.node();
  return Var::from_op(std::move(value), "sqrt_bounded", {node},
                      [node, saved_input](const Tensor& grad) {
                        const Tensor g = grad.contiguous();
                        Tensor out = Tensor::uninitialized(saved_input.shape());
                        const float* x = saved_input.data();
                        const float* gd = g.data();
                        float* o = out.data();
                        for (int64_t i = 0; i < out.numel(); ++i) {
                          // Нижняя граница 4x — 1e-6 = 1 / 1000^2: при ней
                          // делитель равен 1 / 1000, то есть производная не
                          // выше 1000.
                          const float clipped =
                              4.0f * x[i] > 1e-6f ? 4.0f * x[i] : 1e-6f;
                          o[i] = gd[i] / std::sqrt(clipped);
                        }
                        node->accumulate(std::move(out));
                      });
}

namespace {

// Общая часть relu и clamp_min: значение max(x, minimum), а обратный проход
// пропускает градиент там, где аргумент выше границы (строго — для relu,
// нестрого — для clamp_min).
Var bounded_below(const Var& input, float minimum, bool inclusive,
                  const char* name) {
  const Tensor x = input.value().contiguous();
  Tensor out = Tensor::uninitialized(x.shape());
  for (int64_t i = 0; i < x.numel(); ++i) {
    out.data()[i] = x.data()[i] > minimum ? x.data()[i] : minimum;
  }
  if (!tracking(input)) {
    return Var::constant(std::move(out));
  }
  const NodePtr node = input.node();
  return Var::from_op(std::move(out), name, {node},
                      [node, x, minimum, inclusive](const Tensor& grad) {
                        const Tensor g = grad.contiguous();
                        Tensor result = Tensor::uninitialized(x.shape());
                        for (int64_t i = 0; i < x.numel(); ++i) {
                          const bool open = inclusive ? x.data()[i] >= minimum
                                                      : x.data()[i] > minimum;
                          result.data()[i] = open ? g.data()[i] : 0.0f;
                        }
                        node->accumulate(std::move(result));
                      });
}

}  // namespace

Var relu(const Var& input) { return bounded_below(input, 0.0f, false, "relu"); }

Var clamp_min(const Var& input, float minimum) {
  return bounded_below(input, minimum, true, "clamp_min");
}

Var gated_delta_rule(const Var& query, const Var& key, const Var& value,
                     const Var& decay, const Var& beta,
                     const Tensor& initial_state, Tensor* final_state) {
  Tensor out = ops::gated_delta_rule(query.value(), key.value(), value.value(),
                                     decay.value(), beta.value(), initial_state,
                                     final_state);
  const bool any_grad = query.requires_grad() || key.requires_grad() ||
                        value.requires_grad() || decay.requires_grad() ||
                        beta.requires_grad();
  if (!grad_enabled() || !any_grad) {
    return Var::constant(std::move(out));
  }

  const NodePtr query_node = query.requires_grad() ? query.node() : nullptr;
  const NodePtr key_node = key.requires_grad() ? key.node() : nullptr;
  const NodePtr value_node = value.requires_grad() ? value.node() : nullptr;
  const NodePtr decay_node = decay.requires_grad() ? decay.node() : nullptr;
  const NodePtr beta_node = beta.requires_grad() ? beta.node() : nullptr;

  std::vector<NodePtr> parents;
  if (query_node) {
    parents.push_back(query_node);
  }
  if (key_node) {
    parents.push_back(key_node);
  }
  if (value_node) {
    parents.push_back(value_node);
  }
  if (decay_node) {
    parents.push_back(decay_node);
  }
  if (beta_node) {
    parents.push_back(beta_node);
  }

  // Обратный проход считает все пять градиентов одним обходом: он всё равно
  // восстанавливает состояния прохода, и делать это пять раз было бы
  // расточительно. Поэтому сохраняются все входы, даже если градиент нужен
  // не каждому.
  const Tensor saved_query = query.value();
  const Tensor saved_key = key.value();
  const Tensor saved_value = value.value();
  const Tensor saved_decay = decay.value();
  const Tensor saved_beta = beta.value();
  const Tensor saved_state = initial_state;

  return Var::from_op(std::move(out), "gated_delta_rule", std::move(parents),
                      [query_node, key_node, value_node, decay_node, beta_node,
                       saved_query, saved_key, saved_value, saved_decay,
                       saved_beta, saved_state](const Tensor& grad) {
                        Tensor grad_query;
                        Tensor grad_key;
                        Tensor grad_value;
                        Tensor grad_decay;
                        Tensor grad_beta;
                        ops::gated_delta_rule_backward(
                            grad, saved_query, saved_key, saved_value,
                            saved_decay, saved_beta, saved_state, &grad_query,
                            &grad_key, &grad_value, &grad_decay, &grad_beta,
                            nullptr);
                        if (query_node) {
                          query_node->accumulate(std::move(grad_query));
                        }
                        if (key_node) {
                          key_node->accumulate(std::move(grad_key));
                        }
                        if (value_node) {
                          value_node->accumulate(std::move(grad_value));
                        }
                        if (decay_node) {
                          decay_node->accumulate(std::move(grad_decay));
                        }
                        if (beta_node) {
                          beta_node->accumulate(std::move(grad_beta));
                        }
                      });
}

Var exp_own(const Var& input) {
  Tensor value = ops::exp_own(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  // Сохраняется ВЫХОД: производная экспоненты — она сама.
  const Tensor saved_output = value;
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "exp_own", {node},
      [node, saved_output](const Tensor& grad) {
        node->accumulate(ops::exp_own_backward(grad, saved_output));
      });
}

Var softplus(const Var& input) {
  Tensor value = ops::softplus(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value();
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "softplus", {node},
      [node, saved_input](const Tensor& grad) {
        node->accumulate(ops::softplus_backward(grad, saved_input));
      });
}

Var l2_normalize(const Var& input, float eps) {
  Tensor value = ops::l2_normalize(input.value(), eps);
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value();
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "l2_normalize", {node},
      [node, saved_input, eps](const Tensor& grad) {
        node->accumulate(ops::l2_normalize_backward(grad, saved_input, eps));
      });
}

Var sigmoid(const Var& input) {
  Tensor value = ops::sigmoid(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value();
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "sigmoid", {node},
      [node, saved_input](const Tensor& grad) {
        node->accumulate(ops::sigmoid_backward(grad, saved_input));
      });
}

Var silu(const Var& input) {
  Tensor value = ops::silu(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value();
  const NodePtr node = input.node();
  return Var::from_op(std::move(value), "silu", {node},
                      [node, saved_input](const Tensor& grad) {
                        node->accumulate(ops::silu_backward(grad, saved_input));
                      });
}

Var gelu(const Var& input) {
  Tensor value = ops::gelu(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value();
  const NodePtr node = input.node();
  return Var::from_op(std::move(value), "gelu", {node},
                      [node, saved_input](const Tensor& grad) {
                        node->accumulate(ops::gelu_backward(grad, saved_input));
                      });
}

Var gelu_exact(const Var& input) {
  Tensor value = ops::gelu_exact(input.value());
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value();
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "gelu_exact", {node},
      [node, saved_input](const Tensor& grad) {
        node->accumulate(ops::gelu_exact_backward(grad, saved_input));
      });
}

Var softcap(const Var& input, float scale, float cap) {
  Tensor value = ops::softcap(input.value(), scale, cap);
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  // Выход, а не вход: тангенс в производную входит уже посчитанным, см.
  // ops/nn.h.
  const Tensor saved_output = value;
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "softcap", {node},
      [node, saved_output, scale, cap](const Tensor& grad) {
        node->accumulate(ops::softcap_backward(grad, saved_output, scale, cap));
      });
}

Var masked_softmax(const Var& scores, float scale, int64_t query_offset,
                   int64_t window, const Var& sinks,
                   const std::shared_ptr<const ops::AttentionReach>& reach) {
  const Tensor& sink_values = sinks.value();
  Tensor value = ops::masked_softmax(scores.value(), scale, query_offset,
                                     window, sink_values, reach.get());
  const bool track_scores = tracking(scores);
  const bool track_sinks = tracking(sinks);
  if (!track_scores && !track_sinks) {
    return Var::constant(std::move(value));
  }

  std::vector<NodePtr> parents;
  const NodePtr scores_node = track_scores ? scores.node() : nullptr;
  const NodePtr sinks_node = track_sinks ? sinks.node() : nullptr;
  if (scores_node) {
    parents.push_back(scores_node);
  }
  if (sinks_node) {
    parents.push_back(sinks_node);
  }

  // Как и обычному softmax, обратному проходу нужен выход, а не вход. Стокам
  // — тоже только выход: их собственные значения в производную не входят,
  // разбор в ops/nn.h.
  const Tensor saved_output = value;
  const int64_t sink_heads = sink_values.defined() ? sink_values.numel() : 0;
  return Var::from_op(std::move(value), "masked_softmax", std::move(parents),
                      [scores_node, sinks_node, saved_output, scale,
                       query_offset, sink_heads, reach](const Tensor& grad) {
                        Tensor sink_grad;
                        Tensor grad_scores = ops::masked_softmax_backward(
                            grad, saved_output, scale, query_offset, sink_heads,
                            sinks_node ? &sink_grad : nullptr, reach.get());
                        if (scores_node) {
                          scores_node->accumulate(std::move(grad_scores));
                        }
                        if (sinks_node) {
                          sinks_node->accumulate(std::move(sink_grad));
                        }
                      });
}

Var causal_mask(const Var& scores, int64_t query_offset, int64_t window) {
  Tensor value = ops::causal_mask(scores.value(), query_offset, window);
  if (!tracking(scores)) {
    return Var::constant(std::move(value));
  }
  const NodePtr node = scores.node();
  return Var::from_op(
      std::move(value), "causal_mask", {node},
      [node, query_offset, window](const Tensor& grad) {
        node->accumulate(ops::causal_mask_backward(grad, query_offset, window));
      });
}

Var embedding(const Var& weight, const std::vector<int32_t>& ids) {
  Tensor value = ops::embedding(weight.value(), ids);
  if (!tracking(weight)) {
    return Var::constant(std::move(value));
  }
  const NodePtr node = weight.node();
  const int64_t vocab = weight.shape().dim(0);
  return Var::from_op(
      std::move(value), "embedding", {node},
      [node, ids, vocab](const Tensor& grad) {
        node->accumulate(ops::embedding_backward(grad, ids, vocab));
      });
}

Var rope(const Var& input, int64_t position_offset, float theta,
         int64_t rotary_dim, Span<const double> frequencies, float magnitude) {
  Tensor value = ops::rope(input.value(), position_offset, theta, rotary_dim,
                           frequencies, magnitude);
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const NodePtr node = input.node();
  // Копия таблицы, а не вид на неё: лента переживает вызов, а буфер
  // вызывающего — не обязан.
  const std::vector<double> saved(frequencies.begin(), frequencies.end());
  return Var::from_op(std::move(value), "rope", {node},
                      [node, position_offset, theta, rotary_dim, saved,
                       magnitude](const Tensor& grad) {
                        node->accumulate(ops::rope_backward(
                            grad, position_offset, theta, rotary_dim,
                            make_span(saved), magnitude));
                      });
}

Var rope_at(const Var& input, const std::vector<int64_t>& positions,
            float theta, int64_t rotary_dim, Span<const double> frequencies,
            float magnitude) {
  Tensor value = ops::rope_at(input.value(), positions, theta, rotary_dim,
                              frequencies, magnitude);
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const NodePtr node = input.node();
  const std::vector<double> saved(frequencies.begin(), frequencies.end());
  return Var::from_op(
      std::move(value), "rope_at", {node},
      [node, positions, theta, rotary_dim, saved,
       magnitude](const Tensor& grad) {
        node->accumulate(ops::rope_backward_at(
            grad, positions, theta, rotary_dim, make_span(saved), magnitude));
      });
}

Var rope_table(const Var& input, const std::vector<int64_t>& table, float theta,
               int64_t rotary_dim, Span<const double> frequencies,
               float magnitude) {
  Tensor value = ops::rope_table(input.value(), table, theta, rotary_dim,
                                 frequencies, magnitude);
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const NodePtr node = input.node();
  const std::vector<double> saved(frequencies.begin(), frequencies.end());
  return Var::from_op(
      std::move(value), "rope_table", {node},
      [node, table, theta, rotary_dim, saved, magnitude](const Tensor& grad) {
        node->accumulate(ops::rope_backward_table(
            grad, table, theta, rotary_dim, make_span(saved), magnitude));
      });
}

Var z_loss(const Var& logits) {
  Tensor value = ops::z_loss(logits.value());
  if (!tracking(logits)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_logits = logits.value();
  const NodePtr node = logits.node();
  return Var::from_op(
      std::move(value), "z_loss", {node},
      [node, saved_logits](const Tensor& grad) {
        node->accumulate(ops::z_loss_backward(saved_logits, *grad.data()));
      });
}

Var cross_entropy(const Var& logits, const std::vector<int32_t>& targets) {
  Tensor value = ops::cross_entropy(logits.value(), targets);
  if (!tracking(logits)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_logits = logits.value();
  const NodePtr node = logits.node();
  return Var::from_op(std::move(value), "cross_entropy", {node},
                      [node, saved_logits, targets](const Tensor& grad) {
                        // Градиент приходит скаляром: обычно это
                        // единица-затравка, но если потери входят в составную
                        // величину — какой-то множитель.
                        const float scale = *grad.data();
                        Tensor contribution =
                            ops::cross_entropy_backward(saved_logits, targets);
                        if (scale != 1.0f) {
                          contribution = ops::mul_scalar(contribution, scale);
                        }
                        // std::move: тензор здесь размером (строки, словарь),
                        // у пресета tiny это тридцать два мегабайта, и копия
                        // делалась бы на каждом шаге обучения.
                        node->accumulate(std::move(contribution));
                      });
}

}  // namespace autograd
}  // namespace llm
