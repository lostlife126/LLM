// Слитое ядро causal depthwise conv1d + SiLU для Gated DeltaNet (Qwen3.5).
//
// В модели эта свёртка раньше собиралась по токенам из мелких операций
// autograd (slice/mul/add/silu/cat на каждый шаг), что давало сотни узлов на
// слой. Здесь тот же расчёт выполняется одним прямым циклом и одним узлом
// ленты: веса w[c, k] применяются к расширенной последовательности
// x_ext = [initial_state (hist строк), input], где hist = kernel - 1:
//
//   acc[b, t, c] = sum_k w[c, k] * x_ext[b, t + k, c]
//   out[b, t, c] = silu(acc[b, t, c])
//
// final_state — последние hist строк x_ext (сырые значения до свёртки):
// именно их хранит KvCache для пошаговой генерации.

#ifndef LLM_OPS_CONV1D_H_
#define LLM_OPS_CONV1D_H_

#include "core/tensor.h"

namespace llm {
namespace ops {

struct CausalConv1dSiluForward {
  Tensor output;       // (batch, seq, channels)
  Tensor final_state;  // (batch, kernel - 1, channels)
};

// dilation > 1 (Qwen4 PLE: dilation = ngram_size): история хранит
// (kernel - 1) * dilation сырых значений, шаг k-го тапа равен dilation.
CausalConv1dSiluForward causal_conv1d_silu_forward(
    const Tensor& input, const Tensor& weight, const Tensor& initial_state,
    int64_t dilation = 1);

void causal_conv1d_silu_backward(const Tensor& grad_output,
                                 const Tensor& input, const Tensor& weight,
                                 const Tensor& initial_state,
                                 Tensor* grad_input, Tensor* grad_weight,
                                 int64_t dilation = 1);

}  // namespace ops
}  // namespace llm

#endif  // LLM_OPS_CONV1D_H_
