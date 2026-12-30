#include "ops/gdn.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/check.h"

namespace llm {
namespace ops {

namespace {

void check_inputs(const Tensor& q, const Tensor& k, const Tensor& v,
                  const Tensor& beta, const Tensor& g,
                  const Tensor& initial_state) {
  LLM_CHECK_MSG(q.rank() == 4 && k.rank() == 4 && v.rank() == 4,
                "GDN ожидает q/k/v ранга 4, получено " << q.shape() << ", "
                                                        << k.shape() << ", "
                                                        << v.shape());
  LLM_CHECK_EQ(k.shape(), q.shape());
  LLM_CHECK_EQ(v.dim(0), q.dim(0));
  LLM_CHECK_EQ(v.dim(1), q.dim(1));
  LLM_CHECK_EQ(v.dim(2), q.dim(2));
  LLM_CHECK_MSG(beta.rank() == 3 && g.rank() == 3,
                "GDN ожидает beta/g ранга 3");
  LLM_CHECK_EQ(beta.shape(), g.shape());
  LLM_CHECK_EQ(beta.dim(0), q.dim(0));
  LLM_CHECK_EQ(beta.dim(1), q.dim(1));
  LLM_CHECK_EQ(beta.dim(2), q.dim(2));
  LLM_CHECK_MSG(initial_state.rank() == 4,
                "GDN ожидает initial_state ранга 4");
  LLM_CHECK_EQ(initial_state.dim(0), q.dim(0));
  LLM_CHECK_EQ(initial_state.dim(1), q.dim(1));
  LLM_CHECK_EQ(initial_state.dim(2), q.dim(3));
  LLM_CHECK_EQ(initial_state.dim(3), v.dim(3));
}

}  // namespace

GatedDeltaNetForward gated_delta_net_forward(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& beta,
    const Tensor& g, const Tensor& initial_state, float scale,
    bool save_states) {
  check_inputs(q, k, v, beta, g, initial_state);
  const Tensor q_dense = q.contiguous();
  const Tensor k_dense = k.contiguous();
  const Tensor v_dense = v.contiguous();
  const Tensor beta_dense = beta.contiguous();
  const Tensor g_dense = g.contiguous();
  const Tensor init_dense = initial_state.contiguous();

  const int64_t batch = q.dim(0);
  const int64_t n_v = q.dim(1);
  const int64_t seq = q.dim(2);
  const int64_t kd = q.dim(3);
  const int64_t vd = v.dim(3);
  const int64_t state_size = kd * vd;

  GatedDeltaNetForward result;
  result.output = Tensor::zeros(Shape({batch, seq, n_v * vd}));
  result.final_state = Tensor::zeros(Shape({batch, n_v, kd, vd}));
  if (save_states) {
    result.states = Tensor::zeros(Shape({batch, n_v, seq, kd, vd}));
  }

  const float* qp = q_dense.data();
  const float* kp = k_dense.data();
  const float* vp = v_dense.data();
  const float* betap = beta_dense.data();
  const float* gp = g_dense.data();
  const float* initp = init_dense.data();
  float* outp = result.output.data();
  float* finalp = result.final_state.data();
  float* statesp = result.states.defined() ? result.states.data() : nullptr;

  std::vector<float> state(static_cast<std::size_t>(state_size));
  std::vector<float> delta(static_cast<std::size_t>(vd));
  std::vector<float> kv_mem(static_cast<std::size_t>(vd));

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < n_v; ++h) {
      const int64_t bh = b * n_v + h;
      for (int64_t i = 0; i < state_size; ++i) {
        state[static_cast<std::size_t>(i)] =
            initp[bh * state_size + i];
      }
      for (int64_t t = 0; t < seq; ++t) {
        const float decay = std::exp(gp[bh * seq + t]);
        const float beta_t = betap[bh * seq + t];
        const int64_t head_offset = (bh * seq + t) * kd;
        const int64_t v_offset = (bh * seq + t) * vd;
        const float* k_t = kp + head_offset;
        const float* q_t = qp + head_offset;
        const float* v_t = vp + v_offset;

        for (int64_t i = 0; i < state_size; ++i) {
          state[static_cast<std::size_t>(i)] *= decay;
        }
        for (int64_t d = 0; d < vd; ++d) {
          double sum = 0.0;
          for (int64_t kk = 0; kk < kd; ++kk) {
            sum += static_cast<double>(
                       state[static_cast<std::size_t>(kk * vd + d)]) *
                   k_t[kk];
          }
          kv_mem[static_cast<std::size_t>(d)] = static_cast<float>(sum);
          delta[static_cast<std::size_t>(d)] = static_cast<float>(
              static_cast<double>(beta_t) *
              (static_cast<double>(v_t[d]) - sum));
        }
        for (int64_t kk = 0; kk < kd; ++kk) {
          for (int64_t d = 0; d < vd; ++d) {
            state[static_cast<std::size_t>(kk * vd + d)] +=
                k_t[kk] * delta[static_cast<std::size_t>(d)];
          }
        }
        if (statesp != nullptr) {
          float* slot = statesp + (bh * seq + t) * state_size;
          for (int64_t i = 0; i < state_size; ++i) {
            slot[i] = state[static_cast<std::size_t>(i)];
          }
        }
        const int64_t out_offset = (b * seq + t) * (n_v * vd) + h * vd;
        for (int64_t d = 0; d < vd; ++d) {
          double sum = 0.0;
          for (int64_t kk = 0; kk < kd; ++kk) {
            sum += static_cast<double>(q_t[kk]) *
                   state[static_cast<std::size_t>(kk * vd + d)];
          }
          outp[out_offset + d] = static_cast<float>(sum) * scale;
        }
      }
      for (int64_t i = 0; i < state_size; ++i) {
        finalp[bh * state_size + i] = state[static_cast<std::size_t>(i)];
      }
    }
  }
  return result;
}

void gated_delta_net_backward(
    const Tensor& grad_output, const Tensor& q, const Tensor& k,
    const Tensor& v, const Tensor& beta, const Tensor& g,
    const Tensor& initial_state, const Tensor& states, float scale,
    Tensor* grad_q, Tensor* grad_k, Tensor* grad_v, Tensor* grad_beta,
    Tensor* grad_g, Tensor* grad_initial_state) {
  LLM_CHECK(grad_q != nullptr && grad_k != nullptr && grad_v != nullptr &&
            grad_beta != nullptr && grad_g != nullptr);
  check_inputs(q, k, v, beta, g, initial_state);
  const Tensor q_dense = q.contiguous();
  const Tensor k_dense = k.contiguous();
  const Tensor v_dense = v.contiguous();
  const Tensor beta_dense = beta.contiguous();
  const Tensor g_dense = g.contiguous();
  const Tensor init_dense = initial_state.contiguous();
  const Tensor grad_dense = grad_output.contiguous();
  const Tensor states_dense = states.contiguous();

  const int64_t batch = q.dim(0);
  const int64_t n_v = q.dim(1);
  const int64_t seq = q.dim(2);
  const int64_t kd = q.dim(3);
  const int64_t vd = v.dim(3);
  const int64_t state_size = kd * vd;
  LLM_CHECK_MSG(states.defined() &&
                    states.numel() == batch * n_v * seq * state_size,
                "GDN backward требует сохранённые состояния");
  LLM_CHECK_EQ(grad_output.numel(), batch * seq * n_v * vd);

  *grad_q = Tensor::zeros(q.shape());
  *grad_k = Tensor::zeros(k.shape());
  *grad_v = Tensor::zeros(v.shape());
  *grad_beta = Tensor::zeros(beta.shape());
  *grad_g = Tensor::zeros(g.shape());
  if (grad_initial_state != nullptr) {
    *grad_initial_state = Tensor::zeros(initial_state.shape());
  }

  const float* qp = q_dense.data();
  const float* kp = k_dense.data();
  const float* vp = v_dense.data();
  const float* betap = beta_dense.data();
  const float* gp = g_dense.data();
  const float* initp = init_dense.data();
  const float* statesp = states_dense.data();
  const float* gop = grad_dense.data();
  float* gqp = grad_q->data();
  float* gkp = grad_k->data();
  float* gvp = grad_v->data();
  float* gbetap = grad_beta->data();
  float* ggp = grad_g->data();
  float* ginitsp =
      grad_initial_state != nullptr ? grad_initial_state->data() : nullptr;

  std::vector<double> dS(static_cast<std::size_t>(state_size));
  std::vector<double> next_dS(static_cast<std::size_t>(state_size));
  std::vector<double> grad_A(static_cast<std::size_t>(state_size));
  std::vector<double> grad_delta(static_cast<std::size_t>(vd));
  std::vector<double> grad_kv(static_cast<std::size_t>(vd));
  std::vector<double> delta(static_cast<std::size_t>(vd));
  std::vector<double> kv_mem(static_cast<std::size_t>(vd));
  // Размер ключа у настоящих моделей 128 (Qwen3.5), поэтому не массив
  // фиксированной длины: прежний лимит 64 запрещал обучение таких слоёв.
  std::vector<double> q_grad_local(static_cast<std::size_t>(kd));

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < n_v; ++h) {
      const int64_t bh = b * n_v + h;
      for (int64_t i = 0; i < state_size; ++i) {
        dS[static_cast<std::size_t>(i)] = 0.0;
      }
      for (int64_t t = seq - 1; t >= 0; --t) {
        const int64_t state_prev_offset =
            t == 0 ? (bh * state_size)
                   : ((bh * seq + (t - 1)) * state_size);
        const float* s_prev = t == 0 ? initp + bh * state_size
                                     : statesp + state_prev_offset;
        const float* s_cur =
            statesp + (bh * seq + t) * state_size;
        const int64_t head_offset = (bh * seq + t) * kd;
        const int64_t v_offset = (bh * seq + t) * vd;
        const float* q_t = qp + head_offset;
        const float* k_t = kp + head_offset;
        const float* v_t = vp + v_offset;
        const float decay = std::exp(gp[bh * seq + t]);
        const float beta_t = betap[bh * seq + t];

        // A = decay * S_prev; kv_mem = k^T A; delta = beta*(v - kv_mem)
        for (int64_t d = 0; d < vd; ++d) {
          double sum = 0.0;
          for (int64_t kk = 0; kk < kd; ++kk) {
            const double a_value =
                static_cast<double>(decay) *
                static_cast<double>(s_prev[kk * vd + d]);
            sum += a_value * static_cast<double>(k_t[kk]);
          }
          kv_mem[static_cast<std::size_t>(d)] = sum;
          delta[static_cast<std::size_t>(d)] =
              static_cast<double>(beta_t) *
              (static_cast<double>(v_t[d]) - sum);
        }

        // Вклад выхода y_t = scale * q_t^T S_t в dS и grad_q.
        const int64_t out_offset = (b * seq + t) * (n_v * vd) + h * vd;
        std::fill(q_grad_local.begin(), q_grad_local.end(), 0.0);
        for (int64_t d = 0; d < vd; ++d) {
          const double dy = static_cast<double>(gop[out_offset + d]);
          for (int64_t kk = 0; kk < kd; ++kk) {
            const double st = static_cast<double>(s_cur[kk * vd + d]);
            q_grad_local[kk] += static_cast<double>(scale) * st * dy;
            dS[static_cast<std::size_t>(kk * vd + d)] +=
                static_cast<double>(scale) * q_t[kk] * dy;
          }
        }
        for (int64_t kk = 0; kk < kd; ++kk) {
          gqp[head_offset + kk] += static_cast<float>(q_grad_local[kk]);
        }

        // S_t = A + k_t * delta^T.
        for (int64_t i = 0; i < state_size; ++i) {
          grad_A[static_cast<std::size_t>(i)] = dS[static_cast<std::size_t>(i)];
        }
        for (int64_t d = 0; d < vd; ++d) {
          grad_delta[static_cast<std::size_t>(d)] = 0.0;
        }
        for (int64_t kk = 0; kk < kd; ++kk) {
          double gk_outer = 0.0;
          for (int64_t d = 0; d < vd; ++d) {
            const double ds = dS[static_cast<std::size_t>(kk * vd + d)];
            gk_outer += ds * delta[static_cast<std::size_t>(d)];
            grad_delta[static_cast<std::size_t>(d)] +=
                ds * static_cast<double>(k_t[kk]);
          }
          gkp[head_offset + kk] += static_cast<float>(gk_outer);
        }

        // delta = beta * (v - kv_mem).
        double grad_beta_value = 0.0;
        for (int64_t d = 0; d < vd; ++d) {
          const double gd = grad_delta[static_cast<std::size_t>(d)];
          gvp[v_offset + d] += static_cast<float>(
              static_cast<double>(beta_t) * gd);
          grad_beta_value +=
              gd * (static_cast<double>(v_t[d]) -
                    kv_mem[static_cast<std::size_t>(d)]);
          grad_kv[static_cast<std::size_t>(d)] =
              -static_cast<double>(beta_t) * gd;
        }
        gbetap[bh * seq + t] += static_cast<float>(grad_beta_value);

        // kv_mem = k^T A.
        for (int64_t kk = 0; kk < kd; ++kk) {
          double gk_kv = 0.0;
          for (int64_t d = 0; d < vd; ++d) {
            const double a_value =
                static_cast<double>(decay) *
                static_cast<double>(s_prev[kk * vd + d]);
            gk_kv += a_value * grad_kv[static_cast<std::size_t>(d)];
          }
          gkp[head_offset + kk] += static_cast<float>(gk_kv);
        }

        // A = decay * S_prev; decay = exp(g).
        double grad_decay = 0.0;
        for (int64_t kk = 0; kk < kd; ++kk) {
          for (int64_t d = 0; d < vd; ++d) {
            const int64_t i = kk * vd + d;
            const double total_grad_A =
                grad_A[static_cast<std::size_t>(i)] +
                static_cast<double>(k_t[kk]) *
                    grad_kv[static_cast<std::size_t>(d)];
            grad_decay +=
                total_grad_A * static_cast<double>(s_prev[i]);
            next_dS[static_cast<std::size_t>(i)] =
                static_cast<double>(decay) * total_grad_A;
          }
        }
        ggp[bh * seq + t] +=
            static_cast<float>(grad_decay * static_cast<double>(decay));
        dS.swap(next_dS);
      }
      if (ginitsp != nullptr) {
        for (int64_t i = 0; i < state_size; ++i) {
          ginitsp[bh * state_size + i] =
              static_cast<float>(dS[static_cast<std::size_t>(i)]);
        }
      }
    }
  }
}

}  // namespace ops
}  // namespace llm
