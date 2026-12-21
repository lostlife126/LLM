#include "ops/conv1d.h"

#include <cmath>
#include <vector>

#include "core/check.h"

namespace llm {
namespace ops {

namespace {

void check_inputs(const Tensor& input, const Tensor& weight,
                  const Tensor& initial_state) {
  LLM_CHECK_MSG(input.rank() == 3,
                "conv1d ожидает input ранга 3 (batch, seq, channels), получено "
                    << input.shape());
  LLM_CHECK_MSG(weight.rank() == 2,
                "conv1d ожидает weight ранга 2 (channels, kernel), получено "
                    << weight.shape());
  LLM_CHECK_MSG(weight.dim(0) == input.dim(2),
                "conv1d: число каналов веса " << weight.dim(0)
                                              << " не совпало с input "
                                              << input.dim(2));
  LLM_CHECK_MSG(weight.dim(1) >= 1, "conv1d: ядро должно быть непустым");
  if (initial_state.defined()) {
    const int64_t hist = weight.dim(1) - 1;
    LLM_CHECK_MSG(initial_state.rank() == 3 &&
                      initial_state.dim(0) == input.dim(0) &&
                      initial_state.dim(1) == hist &&
                      initial_state.dim(2) == input.dim(2),
                  "conv1d: initial_state " << initial_state.shape()
                                           << " не совпал с (batch="
                                           << input.dim(0) << ", hist=" << hist
                                           << ", channels=" << input.dim(2)
                                           << ")");
  }
}

float sigmoid(float value) { return 1.0f / (1.0f + std::exp(-value)); }

}  // namespace

CausalConv1dSiluForward causal_conv1d_silu_forward(
    const Tensor& input, const Tensor& weight, const Tensor& initial_state) {
  check_inputs(input, weight, initial_state);
  const Tensor input_dense = input.contiguous();
  const Tensor weight_dense = weight.contiguous();
  const Tensor init_dense =
      initial_state.defined() ? initial_state.contiguous() : Tensor();

  const int64_t batch = input.dim(0);
  const int64_t seq = input.dim(1);
  const int64_t channels = input.dim(2);
  const int64_t kernel = weight.dim(1);
  const int64_t hist = kernel - 1;

  CausalConv1dSiluForward result;
  result.output = Tensor::zeros(Shape({batch, seq, channels}));
  result.final_state = Tensor::zeros(Shape({batch, hist, channels}));

  const float* xp = input_dense.data();
  const float* wp = weight_dense.data();
  const float* hp = init_dense.defined() ? init_dense.data() : nullptr;
  float* yp = result.output.data();
  float* fp = result.final_state.data();

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      for (int64_t c = 0; c < channels; ++c) {
        double acc = 0.0;
        const float* w = wp + c * kernel;
        for (int64_t k = 0; k < kernel; ++k) {
          const int64_t ext = t + k;
          const float xv =
              ext < hist
                  ? hp[(b * hist + ext) * channels + c]
                  : xp[(b * seq + (ext - hist)) * channels + c];
          acc += static_cast<double>(w[k]) * static_cast<double>(xv);
        }
        const float a = static_cast<float>(acc);
        yp[(b * seq + t) * channels + c] = a * sigmoid(a);
      }
    }
    // Последние hist строк расширенной последовательности.
    for (int64_t j = 0; j < hist; ++j) {
      const int64_t ext = seq + j;
      for (int64_t c = 0; c < channels; ++c) {
        fp[(b * hist + j) * channels + c] =
            ext < hist
                ? hp[(b * hist + ext) * channels + c]
                : xp[(b * seq + (ext - hist)) * channels + c];
      }
    }
  }
  return result;
}

void causal_conv1d_silu_backward(const Tensor& grad_output,
                                 const Tensor& input, const Tensor& weight,
                                 const Tensor& initial_state,
                                 Tensor* grad_input, Tensor* grad_weight) {
  LLM_CHECK(grad_input != nullptr && grad_weight != nullptr);
  check_inputs(input, weight, initial_state);
  const Tensor input_dense = input.contiguous();
  const Tensor weight_dense = weight.contiguous();
  const Tensor init_dense =
      initial_state.defined() ? initial_state.contiguous() : Tensor();
  const Tensor grad_dense = grad_output.contiguous();

  const int64_t batch = input.dim(0);
  const int64_t seq = input.dim(1);
  const int64_t channels = input.dim(2);
  const int64_t kernel = weight.dim(1);
  const int64_t hist = kernel - 1;
  LLM_CHECK_EQ(grad_output.shape(), input.shape());

  *grad_input = Tensor::zeros(input.shape());
  *grad_weight = Tensor::zeros(weight.shape());

  const float* xp = input_dense.data();
  const float* wp = weight_dense.data();
  const float* hp = init_dense.defined() ? init_dense.data() : nullptr;
  const float* gp = grad_dense.data();
  float* gxp = grad_input->data();
  float* gwp = grad_weight->data();

  // Двойное накопление по весу: сумма по токенам и батчу.
  std::vector<double> weight_grad(static_cast<std::size_t>(channels * kernel),
                                  0.0);

  const auto ext_value = [&](int64_t b, int64_t ext, int64_t c) -> float {
    return ext < hist ? hp[(b * hist + ext) * channels + c]
                      : xp[(b * seq + (ext - hist)) * channels + c];
  };

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      for (int64_t c = 0; c < channels; ++c) {
        const float* w = wp + c * kernel;
        double acc = 0.0;
        for (int64_t k = 0; k < kernel; ++k) {
          acc += static_cast<double>(w[k]) *
                 static_cast<double>(ext_value(b, t + k, c));
        }
        const float a = static_cast<float>(acc);
        const float s = sigmoid(a);
        // d/dx [x * s] = s + x * s * (1 - s)
        const float dy =
            gp[(b * seq + t) * channels + c] * (s + a * s * (1.0f - s));
        const double dy_d = static_cast<double>(dy);
        for (int64_t k = 0; k < kernel; ++k) {
          weight_grad[static_cast<std::size_t>(c * kernel + k)] +=
              dy_d * static_cast<double>(ext_value(b, t + k, c));
          const int64_t in_pos = t + k - hist;
          if (in_pos >= 0 && in_pos < seq) {
            gxp[(b * seq + in_pos) * channels + c] +=
                dy * w[k];
          }
        }
      }
    }
  }
  for (int64_t c = 0; c < channels; ++c) {
    for (int64_t k = 0; k < kernel; ++k) {
      gwp[c * kernel + k] =
          static_cast<float>(weight_grad[static_cast<std::size_t>(c * kernel + k)]);
    }
  }
}

}  // namespace ops
}  // namespace llm
