// Диагональная линейная рекуррентность (ядро RG-LRU) и корень с ограниченной
// производной.

#include <cmath>
#include <cstdint>
#include <vector>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "gradcheck.h"
#include "ops/diagonal_scan.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::testing::random_tensor;
using llm::testing::weighted_sum;

}  // namespace

LLM_TEST(DiagonalScan, HandComputedValues) {
  // Множители и входы — степени двойки: всё считается точно, и ожидаемое
  // выписано руками.
  //   h0 = 0
  //   h1 = 0.5 * 0 + 1       = 1
  //   h2 = 0.5 * 1 + 2       = 2.5
  //   h3 = 0.25 * 2.5 + 4    = 4.625
  const Tensor decay =
      Tensor::from_values(llm::Shape({1, 3, 1}), {0.5f, 0.5f, 0.25f});
  const Tensor input =
      Tensor::from_values(llm::Shape({1, 3, 1}), {1.0f, 2.0f, 4.0f});
  Tensor last;
  const Tensor out = llm::ops::diagonal_scan(decay, input, Tensor(), &last);
  LLM_CHECK(out(0, 0, 0) == 1.0f);
  LLM_CHECK(out(0, 1, 0) == 2.5f);
  LLM_CHECK(out(0, 2, 0) == 4.625f);
  LLM_CHECK(last.shape() == llm::Shape({1, 1}));
  LLM_CHECK(last(0, 0) == 4.625f);

  // Начальное состояние входит с первым множителем: h1 = 0.5 * 8 + 1.
  const Tensor start = Tensor::from_values(llm::Shape({1, 1}), {8.0f});
  const Tensor with_start =
      llm::ops::diagonal_scan(decay, input, start, nullptr);
  LLM_CHECK(with_start(0, 0, 0) == 5.0f);
  LLM_CHECK(with_start(0, 1, 0) == 4.5f);
}

LLM_TEST(DiagonalScan, MatchesNaiveLoopBitExactly) {
  const int64_t batch = 3;
  const int64_t seq = 9;
  const int64_t width = 5;
  const Tensor decay =
      random_tensor(llm::Shape({batch, seq, width}), 9301, 0.0f, 1.0f);
  const Tensor input =
      random_tensor(llm::Shape({batch, seq, width}), 9302, -1.0f, 1.0f);
  const Tensor start =
      random_tensor(llm::Shape({batch, width}), 9303, -1.0f, 1.0f);
  const Tensor out = llm::ops::diagonal_scan(decay, input, start, nullptr);
  for (int64_t item = 0; item < batch; ++item) {
    for (int64_t channel = 0; channel < width; ++channel) {
      float state = start(item, channel);
      for (int64_t t = 0; t < seq; ++t) {
        const float product = decay(item, t, channel) * state;
        state = product + input(item, t, channel);
        LLM_CHECK_MSG(
            out(item, t, channel) == state,
            "расхождение в (" << item << ", " << t << ", " << channel << ")");
      }
    }
  }
}

LLM_TEST(DiagonalScan, StateCarriesSequenceSplitBitExactly) {
  const int64_t batch = 2;
  const int64_t seq = 8;
  const int64_t width = 4;
  const int64_t split = 3;
  const Tensor decay =
      random_tensor(llm::Shape({batch, seq, width}), 9311, 0.0f, 1.0f);
  const Tensor input =
      random_tensor(llm::Shape({batch, seq, width}), 9312, -1.0f, 1.0f);
  const Tensor whole = llm::ops::diagonal_scan(decay, input, Tensor(), nullptr);

  Tensor middle;
  const Tensor head = llm::ops::diagonal_scan(
      decay.slice(1, 0, split), input.slice(1, 0, split), Tensor(), &middle);
  const Tensor tail = llm::ops::diagonal_scan(
      decay.slice(1, split, seq - split), input.slice(1, split, seq - split),
      middle, nullptr);
  for (int64_t item = 0; item < batch; ++item) {
    for (int64_t t = 0; t < seq; ++t) {
      for (int64_t channel = 0; channel < width; ++channel) {
        const float actual =
            t < split ? head(item, t, channel) : tail(item, t - split, channel);
        LLM_CHECK_MSG(whole(item, t, channel) == actual,
                      "разрыв изменил результат");
      }
    }
  }
}

LLM_TEST(DiagonalScan, EmptySequenceKeepsInitialState) {
  const Tensor decay = Tensor::zeros(llm::Shape({1, 0, 2}));
  const Tensor input = Tensor::zeros(llm::Shape({1, 0, 2}));
  const Tensor start = Tensor::from_values(llm::Shape({1, 2}), {3.0f, -4.0f});
  Tensor last;
  const Tensor out = llm::ops::diagonal_scan(decay, input, start, &last);
  LLM_CHECK_EQ(out.numel(), 0);
  LLM_CHECK(last(0, 0) == 3.0f && last(0, 1) == -4.0f);
  // Без состояния — нули.
  llm::ops::diagonal_scan(decay, input, Tensor(), &last);
  LLM_CHECK(last(0, 0) == 0.0f && last(0, 1) == 0.0f);
}

LLM_TEST(DiagonalScan, RejectsMismatchedShapes) {
  const Tensor input = Tensor::zeros(llm::Shape({1, 3, 2}));
  LLM_EXPECT_THROWS(llm::ops::diagonal_scan(
      Tensor::zeros(llm::Shape({1, 3, 3})), input, Tensor(), nullptr));
  LLM_EXPECT_THROWS(llm::ops::diagonal_scan(
      input, input, Tensor::zeros(llm::Shape({1, 3})), nullptr));
  LLM_EXPECT_THROWS(llm::ops::diagonal_scan(Tensor::zeros(llm::Shape({3, 2})),
                                            Tensor::zeros(llm::Shape({3, 2})),
                                            Tensor(), nullptr));
}

LLM_TEST(DiagonalScan, GradientsMatchNumerical) {
  const Tensor start = random_tensor(llm::Shape({2, 3}), 9323, -1.0f, 1.0f);
  const auto fn = [&](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::diagonal_scan(v[0], v[1], start), 9324);
  };
  const std::vector<Tensor> inputs = {
      random_tensor(llm::Shape({2, 5, 3}), 9321, 0.0f, 1.0f),
      random_tensor(llm::Shape({2, 5, 3}), 9322, -1.0f, 1.0f)};
  LLM_EXPECT_GRADCHECK(fn, inputs);
}

LLM_TEST(DiagonalScan, InitialStateGradientMatchesNumerical) {
  // Градиент по начальному состоянию в autograd не выходит (оно из кэша), но
  // ядро его считает — проверяется центральной разностью прямо на ядре.
  const int64_t seq = 4;
  const Tensor decay = random_tensor(llm::Shape({1, seq, 2}), 9331, 0.2f, 0.9f);
  const Tensor input =
      random_tensor(llm::Shape({1, seq, 2}), 9332, -1.0f, 1.0f);
  const Tensor start = random_tensor(llm::Shape({1, 2}), 9333, -1.0f, 1.0f);
  const Tensor weights =
      random_tensor(llm::Shape({1, seq, 2}), 9334, -1.0f, 1.0f);

  Tensor grad_decay;
  Tensor grad_input;
  Tensor grad_start;
  llm::ops::diagonal_scan_backward(weights, decay, input, start, &grad_decay,
                                   &grad_input, &grad_start);

  const auto loss = [&](const Tensor& s) {
    const Tensor out = llm::ops::diagonal_scan(decay, input, s, nullptr);
    double total = 0.0;
    for (int64_t t = 0; t < seq; ++t) {
      for (int64_t c = 0; c < 2; ++c) {
        total += static_cast<double>(out(0, t, c)) * weights(0, t, c);
      }
    }
    return total;
  };
  for (int64_t c = 0; c < 2; ++c) {
    Tensor plus = start.clone();
    Tensor minus = start.clone();
    plus(0, c) += 1e-2f;
    minus(0, c) -= 1e-2f;
    const double numeric = (loss(plus) - loss(minus)) / 2e-2;
    LLM_EXPECT_NEAR(grad_start(0, c), numeric, 2e-3);
  }
  // Непустота: градиент не нулевой.
  LLM_CHECK(std::fabs(grad_start(0, 0)) > 1e-3f);
}

LLM_TEST(SqrtBounded, ForwardIsSqrtAndGradientIsClipped) {
  const Tensor x =
      Tensor::from_values(llm::Shape({4}), {0.0f, 1e-7f, 0.25f, 4.0f});
  const Var input = Var::leaf(x, true, "x");
  const Var out = llm::autograd::sqrt_bounded(input);
  LLM_CHECK(out.value()(0) == 0.0f);
  LLM_CHECK(out.value()(2) == 0.5f);
  LLM_CHECK(out.value()(3) == 2.0f);
  llm::autograd::sum_all(out).backward();
  const Tensor& g = input.grad();
  // Обычная производная 1 / (2 sqrt x): 1 при x = 0.25 и 0.25 при x = 4.
  LLM_EXPECT_NEAR(g(2), 1.0, 1e-6);
  LLM_EXPECT_NEAR(g(3), 0.25, 1e-6);
  // У нуля и у 1e-7 (4x меньше 1e-6) производная срезана до 1000; у обычного
  // корня она была бы бесконечной и около 1581.
  LLM_EXPECT_NEAR(g(0), 1000.0, 1e-2);
  LLM_EXPECT_NEAR(g(1), 1000.0, 1e-2);
}
