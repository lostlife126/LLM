#include "ops/causal_conv.h"

#include <vector>

#include "core/check.h"
#include "ops/parallel.h"

namespace llm {
namespace ops {
namespace {

struct Shapes {
  int64_t batch = 0;
  int64_t seq = 0;
  int64_t channels = 0;
  int64_t kernel = 0;
};

Shapes check_shapes(const Tensor& input, const Tensor& weight,
                    const Tensor& state) {
  LLM_CHECK_MSG(
      input.rank() == 3,
      "свёртка ждёт (батч, позиция, канал), получено " << input.shape());
  Shapes s;
  s.batch = input.dim(0);
  s.seq = input.dim(1);
  s.channels = input.dim(2);

  LLM_CHECK_MSG(weight.rank() == 2,
                "вес свёртки ждёт (канал, ядро), получено " << weight.shape());
  LLM_CHECK_MSG(weight.dim(0) == s.channels,
                "вес свёртки на " << weight.dim(0) << " каналов при входе на "
                                  << s.channels);
  s.kernel = weight.dim(1);
  LLM_CHECK_MSG(s.kernel >= 1, "ядро свёртки " << s.kernel << " пусто");

  // Состояние нулевого ранга означает «нет состояния»; почему именно ранг, а
  // не numel, разобрано в ops/delta_rule.h — у ранга нуль пустое произведение
  // осей равно единице.
  if (state.rank() != 0) {
    const Shape expected({s.batch, s.kernel - 1, s.channels});
    LLM_CHECK_MSG(state.shape() == expected, "состояние свёртки формы "
                                                 << state.shape() << " вместо "
                                                 << expected);
  }
  return s;
}

// Значение виртуальной последовательности: позиции от -(kernel - 1) до seq - 1.
// Отрицательные берутся из состояния, и если его нет — это нули.
inline float virtual_at(const float* input, const float* state, int64_t batch,
                        int64_t position, int64_t channel, const Shapes& s) {
  if (position >= 0) {
    return input[(batch * s.seq + position) * s.channels + channel];
  }
  if (state == nullptr) {
    return 0.0f;
  }
  const int64_t row = position + s.kernel - 1;
  return state[(batch * (s.kernel - 1) + row) * s.channels + channel];
}

}  // namespace

Tensor causal_conv1d(const Tensor& input, const Tensor& weight,
                     const Tensor& state, Tensor* final_state) {
  const Shapes s = check_shapes(input, weight, state);

  const Tensor x = input.contiguous();
  const Tensor w = weight.contiguous();
  const Tensor st = state.rank() != 0 ? state.contiguous() : Tensor();

  Tensor out = Tensor::uninitialized(input.shape());
  const float* x_data = x.numel() > 0 ? x.data() : nullptr;
  const float* w_data = w.data();
  const float* st_data = st.rank() != 0 ? st.data() : nullptr;
  float* out_data = out.numel() > 0 ? out.data() : nullptr;

  // Деление по каналам: они независимы, а порядок сложений внутри окна задан
  // обходом ядра и от числа потоков не зависит.
  for_rows(s.channels, s.batch * s.seq * s.kernel, [&](int64_t channel) {
    const float* kernel_row = w_data + channel * s.kernel;
    for (int64_t item = 0; item < s.batch; ++item) {
      for (int64_t t = 0; t < s.seq; ++t) {
        double sum = 0.0;
        for (int64_t j = 0; j < s.kernel; ++j) {
          // Последний вес умножает текущую позицию: при j = kernel - 1
          // смещение равно нулю.
          const int64_t position = t - (s.kernel - 1) + j;
          sum += static_cast<double>(kernel_row[j]) *
                 static_cast<double>(
                     virtual_at(x_data, st_data, item, position, channel, s));
        }
        out_data[(item * s.seq + t) * s.channels + channel] =
            static_cast<float>(sum);
      }
    }
  });

  if (final_state != nullptr) {
    *final_state =
        Tensor::uninitialized(Shape({s.batch, s.kernel - 1, s.channels}));
    float* target = final_state->numel() > 0 ? final_state->data() : nullptr;
    for (int64_t item = 0; item < s.batch; ++item) {
      for (int64_t row = 0; row < s.kernel - 1; ++row) {
        // Последние kernel - 1 позиций виртуальной последовательности. При
        // коротком входе сюда попадает и часть прежнего состояния.
        const int64_t position = s.seq - (s.kernel - 1) + row;
        for (int64_t channel = 0; channel < s.channels; ++channel) {
          target[(item * (s.kernel - 1) + row) * s.channels + channel] =
              virtual_at(x_data, st_data, item, position, channel, s);
        }
      }
    }
  }
  return out;
}

void causal_conv1d_backward(const Tensor& grad_output, const Tensor& input,
                            const Tensor& weight, const Tensor& state,
                            Tensor* grad_input, Tensor* grad_weight,
                            Tensor* grad_state) {
  LLM_CHECK(grad_input != nullptr && grad_weight != nullptr);
  const Shapes s = check_shapes(input, weight, state);
  LLM_CHECK_MSG(grad_output.shape() == input.shape(),
                "градиент выхода формы " << grad_output.shape() << " вместо "
                                         << input.shape());

  const Tensor g = grad_output.contiguous();
  const Tensor x = input.contiguous();
  const Tensor w = weight.contiguous();
  const Tensor st = state.rank() != 0 ? state.contiguous() : Tensor();

  *grad_input = Tensor::zeros(input.shape());
  *grad_weight = Tensor::zeros(weight.shape());
  if (grad_state != nullptr) {
    *grad_state = Tensor::zeros(Shape({s.batch, s.kernel - 1, s.channels}));
  }

  const float* g_data = g.numel() > 0 ? g.data() : nullptr;
  const float* x_data = x.numel() > 0 ? x.data() : nullptr;
  const float* w_data = w.data();
  const float* st_data = st.rank() != 0 ? st.data() : nullptr;
  float* dx_data = grad_input->numel() > 0 ? grad_input->data() : nullptr;
  float* dw_data = grad_weight->data();
  float* dst_data = grad_state != nullptr && grad_state->numel() > 0
                        ? grad_state->data()
                        : nullptr;

  // Деление опять по каналам, и это здесь не только про скорость: градиент
  // веса — сумма по всем позициям и всем примерам батча, и если бы каналы
  // делились между потоками иначе, накопители пришлось бы заводить отдельно.
  // Так каждый канал целиком достаётся одному потоку, и порядок сложений
  // задан обходом.
  for_rows(s.channels, s.batch * s.seq * s.kernel, [&](int64_t channel) {
    const float* kernel_row = w_data + channel * s.kernel;
    float* d_kernel_row = dw_data + channel * s.kernel;
    std::vector<double> weight_sums(static_cast<std::size_t>(s.kernel), 0.0);

    for (int64_t item = 0; item < s.batch; ++item) {
      for (int64_t t = 0; t < s.seq; ++t) {
        const double grad = static_cast<double>(
            g_data[(item * s.seq + t) * s.channels + channel]);
        for (int64_t j = 0; j < s.kernel; ++j) {
          const int64_t position = t - (s.kernel - 1) + j;
          // Градиент веса: сумма произведений выходного градиента на то
          // значение, которое этот вес умножал.
          weight_sums[static_cast<std::size_t>(j)] +=
              grad * static_cast<double>(virtual_at(x_data, st_data, item,
                                                    position, channel, s));
          // Градиент входа: тот же вес, но вклад идёт в позицию окна. Нули
          // дополнения градиента не получают — его там некому принять.
          const double contribution = grad * static_cast<double>(kernel_row[j]);
          if (position >= 0) {
            dx_data[(item * s.seq + position) * s.channels + channel] +=
                static_cast<float>(contribution);
          } else if (dst_data != nullptr) {
            const int64_t row = position + s.kernel - 1;
            dst_data[(item * (s.kernel - 1) + row) * s.channels + channel] +=
                static_cast<float>(contribution);
          }
        }
      }
    }
    for (int64_t j = 0; j < s.kernel; ++j) {
      d_kernel_row[j] =
          static_cast<float>(weight_sums[static_cast<std::size_t>(j)]);
    }
  });
}

}  // namespace ops
}  // namespace llm
