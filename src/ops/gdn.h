// Слитое ядро Gated DeltaNet: прямой и обратный проход по рекуррентному
// состоянию без построения тысяч мелких узлов autograd на каждый токен.
//
// Входы (уже после L2-нормы/раскрытия голов и активаций):
//   q, k: (batch, n_v, seq, key_dim)
//   v:    (batch, n_v, seq, value_dim)
//   beta, g: (batch, n_v, seq) — beta in (0,1), g = log(decay) <= 0
//   initial_state: (batch, n_v, key_dim, value_dim)
// Выход: (batch, seq, n_v * value_dim), финальное состояние и (опционально)
// сохранённые состояния после каждого токена для обратного прохода.

#ifndef LLM_OPS_GDN_H_
#define LLM_OPS_GDN_H_

#include "core/tensor.h"

namespace llm {
namespace ops {

struct GatedDeltaNetForward {
  Tensor output;
  Tensor final_state;
  Tensor states;  // (batch, n_v, seq, key_dim, value_dim) или пустой
};

GatedDeltaNetForward gated_delta_net_forward(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& beta,
    const Tensor& g, const Tensor& initial_state, float scale,
    bool save_states);

void gated_delta_net_backward(
    const Tensor& grad_output, const Tensor& q, const Tensor& k,
    const Tensor& v, const Tensor& beta, const Tensor& g,
    const Tensor& initial_state, const Tensor& states, float scale,
    Tensor* grad_q, Tensor* grad_k, Tensor* grad_v, Tensor* grad_beta,
    Tensor* grad_g, Tensor* grad_initial_state);

}  // namespace ops
}  // namespace llm

#endif  // LLM_OPS_GDN_H_
