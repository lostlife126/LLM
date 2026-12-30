#include <cmath>

#include "autograd/nn.h"

#include "autograd/ops.h"
#include "core/check.h"
#include "ops/conv1d.h"
#include "ops/elementwise.h"
#include "ops/embedding.h"
#include "ops/gdn.h"
#include "ops/loss.h"
#include "ops/nn.h"
#include "ops/parallel.h"
#include "ops/rope.h"

namespace llm {
namespace autograd {
namespace {

bool tracking(const Var& a) { return grad_enabled() && a.requires_grad(); }

}  // namespace

Var rms_norm(const Var& input, const Var& weight, float eps) {
  Tensor value = ops::rms_norm(input.value(), weight.value(), eps);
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
                      [input_node, weight_node, saved_input, saved_weight,
                       eps](const Tensor& grad) {
                        // Одно ядро отдаёт оба градиента сразу: они делят одну
                        // и ту же редукцию по строке, и считать её дважды было
                        // бы расточительно.
                        Tensor grad_input;
                        Tensor grad_weight;
                        ops::rms_norm_backward(grad, saved_input, saved_weight,
                                               eps, &grad_input, &grad_weight);
                        if (input_node) {
                          input_node->accumulate(grad_input);
                        }
                        if (weight_node) {
                          weight_node->accumulate(grad_weight);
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
                          input_node->accumulate(grad_input);
                        }
                        if (weight_node) {
                          weight_node->accumulate(grad_weight);
                        }
                        if (bias_node) {
                          bias_node->accumulate(grad_bias);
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

Var masked_softmax(const Var& scores, float scale, int64_t query_offset,
                   int64_t window, float softcap) {
  const Tensor saved_input = scores.value();
  Tensor value =
      ops::masked_softmax(saved_input, scale, query_offset, window, softcap);
  if (!tracking(scores)) {
    return Var::constant(std::move(value));
  }
  // Как и обычному softmax, обратному проходу нужен выход, а не вход.
  const Tensor saved_output = value;
  const NodePtr node = scores.node();
  if (softcap > 0.0f) {
    // Производная tanh требует исходных оценок; захватываем их только когда
    // ограничение действительно включено.
    return Var::from_op(std::move(value), "masked_softmax", {node},
                        [node, saved_output, saved_input, scale, query_offset,
                         window, softcap](const Tensor& grad) {
                          node->accumulate(ops::masked_softmax_backward(
                              grad, saved_output, saved_input, scale,
                              query_offset, window, softcap));
                        });
  }
  return Var::from_op(std::move(value), "masked_softmax", {node},
                      [node, saved_output, scale, query_offset, window](
                          const Tensor& grad) {
                        node->accumulate(ops::masked_softmax_backward(
                            grad, saved_output, Tensor(), scale, query_offset,
                            window, 0.0f));
                      });
}

Var tanh_softcap(const Var& input, float cap) {
  Tensor value = ops::tanh_softcap(input.value(), cap);
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const Tensor saved_input = input.value();
  const NodePtr node = input.node();
  return Var::from_op(std::move(value), "tanh_softcap", {node},
                      [node, saved_input, cap](const Tensor& grad) {
                        node->accumulate(ops::tanh_softcap_backward(
                            grad, saved_input, cap));
                      });
}

Var causal_mask(const Var& scores, int64_t query_offset) {
  Tensor value = ops::causal_mask(scores.value(), query_offset);
  if (!tracking(scores)) {
    return Var::constant(std::move(value));
  }
  const NodePtr node = scores.node();
  return Var::from_op(
      std::move(value), "causal_mask", {node},
      [node, query_offset](const Tensor& grad) {
        node->accumulate(ops::causal_mask_backward(grad, query_offset));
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

namespace {

float stable_sigmoid(float x) {
  // Для x < 0 экспонента отрицательного аргумента не переполняется.
  if (x >= 0.0f) {
    return 1.0f / (1.0f + std::exp(-x));
  }
  const float e = std::exp(x);
  return e / (1.0f + e);
}

// Поэлементное отображение с градиентом grad * derivative(x, y). Отдельная
// операция, а не композиция exp/div/log: у композиции градиент при |x| > ~88
// даёт 0 * inf = NaN, хотя сами значения сигмоиды и softplus конечны.
template <typename Value, typename Derivative>
Var elementwise_op(const Var& input, const char* name, Value value_fn,
                   Derivative derivative_fn) {
  const Tensor dense = input.value().contiguous();
  Tensor out = Tensor::uninitialized(dense.shape());
  const float* source = dense.data();
  float* result = out.data();
  parallel_range(dense.numel(), ops::kElementGrain,
                      [&](int64_t begin, int64_t end) {
                        for (int64_t i = begin; i < end; ++i) {
                          result[i] = value_fn(source[i]);
                        }
                      });
  if (!tracking(input)) {
    return Var::constant(std::move(out));
  }
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(out), name, {node},
      [node, dense, derivative_fn](const Tensor& grad) {
        const Tensor grad_dense = grad.contiguous();
        Tensor result_grad = Tensor::uninitialized(dense.shape());
        const float* g = grad_dense.data();
        const float* x = dense.data();
        float* r = result_grad.data();
        parallel_range(dense.numel(), ops::kElementGrain,
                            [&](int64_t begin, int64_t end) {
                              for (int64_t i = begin; i < end; ++i) {
                                r[i] = g[i] * derivative_fn(x[i]);
                              }
                            });
        node->accumulate(result_grad);
      });
}

}  // namespace

Var sigmoid(const Var& input) {
  return elementwise_op(
      input, "sigmoid", [](float x) { return stable_sigmoid(x); },
      [](float x) {
        const float s = stable_sigmoid(x);
        return s * (1.0f - s);
      });
}

Var softplus(const Var& input) {
  // log(1 + exp(x)); выше порога 20 (как у torch.nn.functional.softplus) ответ
  // равен x с точностью до float. Производная — сигмоида.
  return elementwise_op(
      input, "softplus",
      [](float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); },
      [](float x) { return stable_sigmoid(x); });
}

Var rope(const Var& input, int64_t position_offset, float theta,
         const std::vector<float>* factors) {
  const std::vector<float> saved_factors =
      factors != nullptr ? *factors : std::vector<float>();
  const std::vector<float>* saved_ptr =
      factors != nullptr ? &saved_factors : nullptr;
  Tensor value = ops::rope(input.value(), position_offset, theta, saved_ptr);
  if (!tracking(input)) {
    return Var::constant(std::move(value));
  }
  const NodePtr node = input.node();
  return Var::from_op(
      std::move(value), "rope", {node},
      [node, position_offset, theta, saved_factors](const Tensor& grad) {
        const std::vector<float>* ptr =
            saved_factors.empty() ? nullptr : &saved_factors;
        node->accumulate(
            ops::rope_backward(grad, position_offset, theta, ptr));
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
                        node->accumulate(contribution);
                      });
}

GatedDeltaNetResult gated_delta_net(const Var& q, const Var& k, const Var& v,
                                    const Var& beta, const Var& g,
                                    const Var& initial_state, float scale) {
  const bool needs_grad =
      grad_enabled() &&
      (q.requires_grad() || k.requires_grad() || v.requires_grad() ||
       beta.requires_grad() || g.requires_grad() ||
       initial_state.requires_grad());
  const Tensor q_saved = q.value().contiguous();
  const Tensor k_saved = k.value().contiguous();
  const Tensor v_saved = v.value().contiguous();
  const Tensor beta_saved = beta.value().contiguous();
  const Tensor g_saved = g.value().contiguous();
  const Tensor init_saved = initial_state.value().contiguous();

  ops::GatedDeltaNetForward forward = ops::gated_delta_net_forward(
      q_saved, k_saved, v_saved, beta_saved, g_saved, init_saved, scale,
      needs_grad);
  Tensor final_state = std::move(forward.final_state);
  if (!needs_grad) {
    GatedDeltaNetResult result;
    result.output = Var::constant(std::move(forward.output));
    result.final_state = std::move(final_state);
    return result;
  }

  const NodePtr q_node = q.requires_grad() ? q.node() : nullptr;
  const NodePtr k_node = k.requires_grad() ? k.node() : nullptr;
  const NodePtr v_node = v.requires_grad() ? v.node() : nullptr;
  const NodePtr beta_node = beta.requires_grad() ? beta.node() : nullptr;
  const NodePtr g_node = g.requires_grad() ? g.node() : nullptr;
  const NodePtr init_node =
      initial_state.requires_grad() ? initial_state.node() : nullptr;
  std::vector<NodePtr> parents;
  if (q_node) parents.push_back(q_node);
  if (k_node) parents.push_back(k_node);
  if (v_node) parents.push_back(v_node);
  if (beta_node) parents.push_back(beta_node);
  if (g_node) parents.push_back(g_node);
  if (init_node) parents.push_back(init_node);

  Tensor saved_states = std::move(forward.states);
  Var output = Var::from_op(
      std::move(forward.output), "gated_delta_net", std::move(parents),
      [q_node, k_node, v_node, beta_node, g_node, init_node, q_saved,
       k_saved, v_saved, beta_saved, g_saved, init_saved, saved_states,
       scale](const Tensor& grad) {
        Tensor grad_q;
        Tensor grad_k;
        Tensor grad_v;
        Tensor grad_beta;
        Tensor grad_g;
        Tensor grad_init;
        ops::gated_delta_net_backward(
            grad, q_saved, k_saved, v_saved, beta_saved, g_saved, init_saved,
            saved_states, scale, &grad_q, &grad_k, &grad_v, &grad_beta,
            &grad_g, init_node ? &grad_init : nullptr);
        if (q_node) q_node->accumulate(std::move(grad_q));
        if (k_node) k_node->accumulate(std::move(grad_k));
        if (v_node) v_node->accumulate(std::move(grad_v));
        if (beta_node) beta_node->accumulate(std::move(grad_beta));
        if (g_node) g_node->accumulate(std::move(grad_g));
        if (init_node) init_node->accumulate(std::move(grad_init));
      });
  GatedDeltaNetResult result;
  result.output = std::move(output);
  result.final_state = std::move(final_state);
  return result;
}

CausalConv1dSiluResult causal_conv1d_silu(const Var& input, const Var& weight,
                                          const Tensor& initial_state,
                                          int64_t dilation) {
  const bool needs_grad =
      grad_enabled() && (input.requires_grad() || weight.requires_grad());
  const Tensor input_saved = input.value().contiguous();
  const Tensor weight_saved = weight.value().contiguous();
  const Tensor init_saved =
      initial_state.defined() ? initial_state.contiguous() : Tensor();

  ops::CausalConv1dSiluForward forward = ops::causal_conv1d_silu_forward(
      input_saved, weight_saved, init_saved, dilation);
  Tensor final_state = std::move(forward.final_state);
  if (!needs_grad) {
    CausalConv1dSiluResult result;
    result.output = Var::constant(std::move(forward.output));
    result.final_state = std::move(final_state);
    return result;
  }

  const NodePtr input_node = input.requires_grad() ? input.node() : nullptr;
  const NodePtr weight_node = weight.requires_grad() ? weight.node() : nullptr;
  std::vector<NodePtr> parents;
  if (input_node) parents.push_back(input_node);
  if (weight_node) parents.push_back(weight_node);

  Var output = Var::from_op(
      std::move(forward.output), "causal_conv1d_silu", std::move(parents),
      [input_node, weight_node, input_saved, weight_saved, init_saved,
       dilation](const Tensor& grad) {
        Tensor grad_input;
        Tensor grad_weight;
        ops::causal_conv1d_silu_backward(grad, input_saved, weight_saved,
                                         init_saved, &grad_input, &grad_weight,
                                         dilation);
        if (input_node) input_node->accumulate(std::move(grad_input));
        if (weight_node) weight_node->accumulate(std::move(grad_weight));
      });
  CausalConv1dSiluResult result;
  result.output = std::move(output);
  result.final_state = std::move(final_state);
  return result;
}

}  // namespace autograd
}  // namespace llm
