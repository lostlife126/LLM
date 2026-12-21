#include "ops/rope.h"

#include <cmath>
#include <vector>

#include "core/check.h"
#include "ops/parallel.h"

namespace llm {
namespace ops {
namespace {

Tensor apply_rotation(const Tensor& input, int64_t position_offset, float theta,
                      const std::vector<float>* factors, bool inverse) {
  LLM_CHECK_MSG(input.rank() >= 2, "RoPE нужны оси позиции и координаты");
  const int64_t head_dim = input.dim(-1);
  const int64_t sequence = input.dim(-2);
  LLM_CHECK_MSG(head_dim % 2 == 0,
                "размерность головы " << head_dim << " должна быть чётной");

  const Tensor dense = input.contiguous();
  const float* source = dense.data();
  Tensor out = Tensor::uninitialized(input.shape());
  float* result = out.data();

  const int64_t pairs = head_dim / 2;
  const int64_t blocks =
      sequence == 0 ? 0 : input.numel() / (sequence * head_dim);
  if (blocks == 0 || pairs == 0) {
    return out;
  }

  // Синусы и косинусы считаются один раз на (позицию, пару), а не на каждый
  // элемент.
  //
  // Это не микрооптимизация. Углы зависят только от позиции в
  // последовательности и номера пары координат, а блоков — batch * heads, то
  // есть шестьдесят четыре у пресета nano. Без таблицы pow, cos и sin
  // вызывались шестьдесят четыре раза на один и тот же угол; pow вообще
  // вызывался на каждый элемент, хотя частота зависит лишь от номера пары.
  if (factors != nullptr) {
    LLM_CHECK_MSG(static_cast<int64_t>(factors->size()) == pairs,
                  "множителей частот RoPE " << factors->size()
                                            << ", а пар координат " << pairs);
  }
  std::vector<float> cosines(static_cast<std::size_t>(sequence * pairs), 1.0f);
  std::vector<float> sines(cosines.size(), 0.0f);
  for (int64_t pair = 0; pair < pairs; ++pair) {
    double frequency = 0.0;
    bool rotate = true;
    if (factors != nullptr) {
      const float factor = (*factors)[static_cast<std::size_t>(pair)];
      if (factor > 1.0e10f) {
        rotate = false;
      }
    }
    if (rotate) {
      const double exponent =
          -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim);
      frequency = std::pow(static_cast<double>(theta), exponent);
      if (factors != nullptr) {
        const float factor = (*factors)[static_cast<std::size_t>(pair)];
        if (factor > 0.0f) {
          frequency /= static_cast<double>(factor);
        }
      }
    }
    for (int64_t step = 0; step < sequence; ++step) {
      const std::size_t index = static_cast<std::size_t>(step * pairs + pair);
      if (!rotate) {
        cosines[index] = 1.0f;
        sines[index] = 0.0f;
        continue;
      }
      const double angle =
          static_cast<double>(step + position_offset) * frequency;
      cosines[index] = static_cast<float>(std::cos(angle));
      sines[index] =
          static_cast<float>(inverse ? -std::sin(angle) : std::sin(angle));
    }
  }

  // Блоки независимы, и каждый из них — batch * heads штук; это и делит работу.
  for_rows(blocks, sequence * head_dim, [&](int64_t block) {
    for (int64_t step = 0; step < sequence; ++step) {
      const int64_t base = (block * sequence + step) * head_dim;
      const float* cosine_row = cosines.data() + step * pairs;
      const float* sine_row = sines.data() + step * pairs;
      for (int64_t pair = 0; pair < pairs; ++pair) {
        const float cosine = cosine_row[pair];
        const float sine = sine_row[pair];
        const float even = source[base + 2 * pair];
        const float odd = source[base + 2 * pair + 1];
        result[base + 2 * pair] = even * cosine - odd * sine;
        result[base + 2 * pair + 1] = even * sine + odd * cosine;
      }
    }
  });
  return out;
}

}  // namespace

Tensor rope(const Tensor& input, int64_t position_offset, float theta,
            const std::vector<float>* factors) {
  return apply_rotation(input, position_offset, theta, factors, false);
}

Tensor rope_backward(const Tensor& grad_output, int64_t position_offset,
                     float theta, const std::vector<float>* factors) {
  return apply_rotation(grad_output, position_offset, theta, factors, true);
}

}  // namespace ops
}  // namespace llm
