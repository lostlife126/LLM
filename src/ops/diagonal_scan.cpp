#include "ops/diagonal_scan.h"

#include <vector>

#include "core/check.h"
#include "ops/parallel.h"

namespace llm {
namespace ops {
namespace {

struct Shapes {
  int64_t batch = 0;
  int64_t seq = 0;
  int64_t width = 0;
};

Shapes check_shapes(const Tensor& decay, const Tensor& input,
                    const Tensor& initial_state) {
  LLM_CHECK_MSG(
      input.rank() == 3,
      "рекуррентность ждёт (батч, позиция, канал), получено " << input.shape());
  LLM_CHECK_MSG(decay.shape() == input.shape(),
                "множитель формы " << decay.shape() << " не совпал со входом "
                                   << input.shape());
  Shapes s;
  s.batch = input.dim(0);
  s.seq = input.dim(1);
  s.width = input.dim(2);
  // Отсутствие состояния — тензор нулевого ранга; numel у него единица, и
  // проверять по нему нельзя.
  if (initial_state.rank() != 0) {
    const Shape expected({s.batch, s.width});
    LLM_CHECK_MSG(initial_state.shape() == expected,
                  "начальное состояние формы " << initial_state.shape()
                                               << " вместо " << expected);
  }
  return s;
}

// Один шаг. Вынесен, чтобы прямой проход и пересчёт в обратном делали ровно
// одно и то же: расхождение в порядке действий дало бы расхождение в младших
// разрядах между значениями, которые обязаны совпасть.
inline float step(float decay, float state, float input) {
  return decay * state + input;
}

// h для всей последовательности. Возвращает тензор (batch, seq, width).
Tensor run_forward(const Shapes& s, const Tensor& decay, const Tensor& input,
                   const Tensor& initial_state) {
  Tensor out = Tensor::uninitialized(Shape({s.batch, s.seq, s.width}));
  if (out.numel() == 0) {
    return out;
  }
  const float* a = decay.data();
  const float* x = input.data();
  const float* h0 = initial_state.rank() != 0 ? initial_state.data() : nullptr;
  float* h = out.data();
  const int64_t seq = s.seq;
  const int64_t width = s.width;
  for_rows(s.batch * width, seq, [&](int64_t chain) {
    const int64_t item = chain / width;
    const int64_t channel = chain % width;
    float state = h0 != nullptr ? h0[item * width + channel] : 0.0f;
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t at = (item * seq + t) * width + channel;
      state = step(a[at], state, x[at]);
      h[at] = state;
    }
  });
  return out;
}

}  // namespace

Tensor diagonal_scan(const Tensor& decay, const Tensor& input,
                     const Tensor& initial_state, Tensor* final_state) {
  const Shapes s = check_shapes(decay, input, initial_state);
  const Tensor a = decay.contiguous();
  const Tensor x = input.contiguous();
  const Tensor h0 =
      initial_state.rank() != 0 ? initial_state.contiguous() : Tensor();
  Tensor out = run_forward(s, a, x, h0);
  if (final_state != nullptr) {
    *final_state = Tensor::zeros(Shape({s.batch, s.width}));
    float* last = final_state->data();
    for (int64_t item = 0; item < s.batch; ++item) {
      for (int64_t channel = 0; channel < s.width; ++channel) {
        if (s.seq > 0) {
          last[item * s.width + channel] =
              out.data()[(item * s.seq + s.seq - 1) * s.width + channel];
        } else if (h0.rank() != 0) {
          last[item * s.width + channel] = h0.data()[item * s.width + channel];
        }
      }
    }
  }
  return out;
}

void diagonal_scan_backward(const Tensor& grad_output, const Tensor& decay,
                            const Tensor& input, const Tensor& initial_state,
                            Tensor* grad_decay, Tensor* grad_input,
                            Tensor* grad_initial_state) {
  const Shapes s = check_shapes(decay, input, initial_state);
  LLM_CHECK_MSG(
      grad_output.shape() == input.shape(),
      "градиент формы " << grad_output.shape() << " вместо " << input.shape());
  LLM_CHECK(grad_decay != nullptr && grad_input != nullptr);
  const Tensor g = grad_output.contiguous();
  const Tensor a = decay.contiguous();
  const Tensor x = input.contiguous();
  const Tensor h0 =
      initial_state.rank() != 0 ? initial_state.contiguous() : Tensor();
  const Tensor h = run_forward(s, a, x, h0);

  *grad_decay = Tensor::zeros(input.shape());
  *grad_input = Tensor::zeros(input.shape());
  Tensor d0 = Tensor::zeros(Shape({s.batch, s.width}));
  if (s.batch * s.seq * s.width > 0) {
    const float* g_data = g.data();
    const float* a_data = a.data();
    const float* h_data = h.data();
    const float* h0_data = h0.rank() != 0 ? h0.data() : nullptr;
    float* da = grad_decay->data();
    float* dx = grad_input->data();
    float* dh0 = d0.data();
    const int64_t seq = s.seq;
    const int64_t width = s.width;
    for_rows(s.batch * width, seq, [&](int64_t chain) {
      const int64_t item = chain / width;
      const int64_t channel = chain % width;
      float carry = 0.0f;  // a[t+1] * dh[t+1]
      for (int64_t t = seq - 1; t >= 0; --t) {
        const int64_t at = (item * seq + t) * width + channel;
        const float total = g_data[at] + carry;
        dx[at] = total;
        const float previous =
            t > 0
                ? h_data[at - width]
                : (h0_data != nullptr ? h0_data[item * width + channel] : 0.0f);
        da[at] = total * previous;
        carry = a_data[at] * total;
      }
      dh0[item * width + channel] = carry;
    });
  }
  if (grad_initial_state != nullptr) {
    *grad_initial_state = d0;
  }
}

}  // namespace ops
}  // namespace llm
