// Причинная свёртка по времени.
//
// Главная проверка — WeightOrderPutsLastTapOnCurrentPosition: она закрепляет
// соответствие веса и позиции. Перепутать его легко, формы при этом совпадут,
// причинность сохранится, и модель будет смотреть окно, развёрнутое во
// времени.

#include <cmath>
#include <cstdint>
#include <vector>

#include "autograd/nn.h"
#include "gradcheck.h"
#include "ops/causal_conv.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;
using llm::testing::weighted_sum;

}  // namespace

LLM_TEST(CausalConv, WeightOrderPutsLastTapOnCurrentPosition) {
  // Ожидаемое выписано руками. Веса взяты степенями десяти намеренно: в сумме
  // сразу видно, какой вес на какую позицию попал, а при развёрнутом окне
  // числа отличались бы на порядки, а не в последнем знаке.
  //
  //   out[0] = 1000 * 2                       = 2000
  //   out[1] = 100 * 2 + 1000 * 3             = 3200
  //   out[2] = 10 * 2 + 100 * 3 + 1000 * 5    = 5320
  //
  // Позиции до начала — нули: их не было, и дополнение здесь не выбор, а
  // следствие причинности.
  const llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({1, 3, 1}), {2.0f, 3.0f, 5.0f});
  const llm::Tensor weight = llm::Tensor::from_values(
      llm::Shape({1, 4}), {1.0f, 10.0f, 100.0f, 1000.0f});

  const llm::Tensor out =
      llm::ops::causal_conv1d(input, weight, llm::Tensor(), nullptr);
  LLM_CHECK(out.shape() == input.shape());
  LLM_EXPECT_NEAR(out(0, 0, 0), 2000.0, 1e-3);
  LLM_EXPECT_NEAR(out(0, 1, 0), 3200.0, 1e-3);
  LLM_EXPECT_NEAR(out(0, 2, 0), 5320.0, 1e-3);
}

LLM_TEST(CausalConv, LaterPositionsDoNotAffectEarlierOutputs) {
  // Причинность, и проверяется она побитово: выход на позиции t не зависит от
  // того, что стоит позже. Это не «почти не зависит» — зависимости нет вовсе,
  // поэтому и сравнение строгое.
  const int64_t seq = 6;
  const int64_t channels = 3;
  const llm::Tensor weight =
      random_tensor(llm::Shape({channels, 4}), 9101, -1.0f, 1.0f);
  llm::Tensor input =
      random_tensor(llm::Shape({1, seq, channels}), 9102, -1.0f, 1.0f);

  const llm::Tensor before =
      llm::ops::causal_conv1d(input, weight, llm::Tensor(), nullptr);

  // Меняем последнюю позицию целиком.
  for (int64_t channel = 0; channel < channels; ++channel) {
    input(0, seq - 1, channel) += 7.5f;
  }
  const llm::Tensor after =
      llm::ops::causal_conv1d(input, weight, llm::Tensor(), nullptr);

  for (int64_t t = 0; t + 1 < seq; ++t) {
    for (int64_t channel = 0; channel < channels; ++channel) {
      LLM_CHECK_MSG(before(0, t, channel) == after(0, t, channel),
                    "выход на позиции " << t << " изменился от правки позиции "
                                        << seq - 1);
    }
  }
  // Непустота: сама последняя позиция обязана измениться, иначе проверка
  // прошла бы и у реализации, которая вход игнорирует.
  bool last_changed = false;
  for (int64_t channel = 0; channel < channels; ++channel) {
    if (before(0, seq - 1, channel) != after(0, seq - 1, channel)) {
      last_changed = true;
    }
  }
  LLM_CHECK_MSG(last_changed, "правка не изменила даже свою позицию");
}

LLM_TEST(CausalConv, StateCarriesSequenceSplitBitExactly) {
  // Состояние обязано нести окно через разрыв: проход по целой
  // последовательности и проход по двум половинам с передачей состояния дают
  // ПОБИТОВО одно и то же. Та же форма проверки, что у дельта-правила и у
  // KV-кэша против полного пересчёта, и она же закрывает путь генерации.
  const int64_t batch = 2;
  const int64_t seq = 7;
  const int64_t channels = 4;
  const int64_t split = 5;

  const llm::Tensor weight =
      random_tensor(llm::Shape({channels, 4}), 9111, -1.0f, 1.0f);
  const llm::Tensor input =
      random_tensor(llm::Shape({batch, seq, channels}), 9112, -1.0f, 1.0f);

  const llm::Tensor whole =
      llm::ops::causal_conv1d(input, weight, llm::Tensor(), nullptr);

  llm::Tensor middle_state;
  const llm::Tensor head_part = llm::ops::causal_conv1d(
      input.slice(1, 0, split), weight, llm::Tensor(), &middle_state);
  const llm::Tensor tail_part = llm::ops::causal_conv1d(
      input.slice(1, split, seq - split), weight, middle_state, nullptr);

  for (int64_t item = 0; item < batch; ++item) {
    for (int64_t t = 0; t < seq; ++t) {
      for (int64_t channel = 0; channel < channels; ++channel) {
        const float expected = whole(item, t, channel);
        const float actual = t < split ? head_part(item, t, channel)
                                       : tail_part(item, t - split, channel);
        LLM_CHECK_MSG(expected == actual, "разрыв изменил результат в ("
                                              << item << ", " << t << ", "
                                              << channel << ")");
      }
    }
  }
}

LLM_TEST(CausalConv, ShortInputKeepsPartOfOldState) {
  // Вход короче окна — обычный случай генерации по одному токену. Новое
  // состояние обязано сдвинуться на одну позицию: самое старое уходит, вход
  // становится самым новым. Если бы состояние считалось по одному входу, а не
  // по виртуальной последовательности, прежние позиции потерялись бы.
  const int64_t channels = 2;
  const llm::Tensor weight =
      random_tensor(llm::Shape({channels, 4}), 9121, -1.0f, 1.0f);
  const llm::Tensor state = llm::Tensor::from_values(
      llm::Shape({1, 3, channels}), {1.0f, -1.0f, 2.0f, -2.0f, 3.0f, -3.0f});
  const llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({1, 1, channels}), {4.0f, -4.0f});

  llm::Tensor final_state;
  llm::ops::causal_conv1d(input, weight, state, &final_state);
  LLM_CHECK(final_state.shape() == state.shape());

  // Ожидаемое: было {1, 2, 3}, стало {2, 3, 4} — по каждому каналу.
  const float expected[3][2] = {{2.0f, -2.0f}, {3.0f, -3.0f}, {4.0f, -4.0f}};
  for (int64_t row = 0; row < 3; ++row) {
    for (int64_t channel = 0; channel < channels; ++channel) {
      LLM_CHECK_MSG(
          final_state(0, row, channel) == expected[row][channel],
          "состояние сдвинулось неверно в (" << row << ", " << channel << ")");
    }
  }
}

LLM_TEST(CausalConv, StateGradientClosesTheSplit) {
  // Градиент по состоянию — то, без чего не собрать обратный проход по кускам:
  // куски передают состояние вперёд, а градиент обязан вернуться через ту же
  // границу назад.
  //
  // Проверка строится как и прямая: считаем градиент по целой
  // последовательности и по двум половинам, где градиент по состоянию первой
  // половины приходит из второй. Строки состояния — это позиции входа, поэтому
  // он складывается прямо в них.
  //
  // Без этой проверки градиент по состоянию оставался бы непроверенным вовсе:
  // обёртка автограда его не запрашивает, потому что состояние приходит из
  // кэша, а через кэш градиента нет.
  const int64_t seq = 7;
  const int64_t channels = 3;
  const int64_t kernel = 4;
  const int64_t split = 5;

  const llm::Tensor weight =
      random_tensor(llm::Shape({channels, kernel}), 9141, -1.0f, 1.0f);
  const llm::Tensor input =
      random_tensor(llm::Shape({1, seq, channels}), 9142, -1.0f, 1.0f);
  const llm::Tensor grad =
      random_tensor(llm::Shape({1, seq, channels}), 9143, -1.0f, 1.0f);

  llm::Tensor dx_whole;
  llm::Tensor dw_whole;
  llm::ops::causal_conv1d_backward(grad, input, weight, llm::Tensor(),
                                   &dx_whole, &dw_whole, nullptr);

  llm::Tensor middle_state;
  llm::ops::causal_conv1d(input.slice(1, 0, split), weight, llm::Tensor(),
                          &middle_state);

  llm::Tensor dx_tail;
  llm::Tensor dw_tail;
  llm::Tensor d_state;
  llm::ops::causal_conv1d_backward(grad.slice(1, split, seq - split),
                                   input.slice(1, split, seq - split), weight,
                                   middle_state, &dx_tail, &dw_tail, &d_state);

  llm::Tensor dx_head;
  llm::Tensor dw_head;
  llm::ops::causal_conv1d_backward(grad.slice(1, 0, split),
                                   input.slice(1, 0, split), weight,
                                   llm::Tensor(), &dx_head, &dw_head, nullptr);

  // Градиент по состоянию ложится на те позиции входа, из которых состояние и
  // составилось: последние kernel - 1 позиций первой половины.
  for (int64_t row = 0; row < kernel - 1; ++row) {
    const int64_t position = split - (kernel - 1) + row;
    for (int64_t channel = 0; channel < channels; ++channel) {
      dx_head(0, position, channel) += d_state(0, row, channel);
    }
  }

  for (int64_t t = 0; t < seq; ++t) {
    for (int64_t channel = 0; channel < channels; ++channel) {
      const double expected = dx_whole(0, t, channel);
      const double actual =
          t < split ? dx_head(0, t, channel) : dx_tail(0, t - split, channel);
      LLM_EXPECT_NEAR(actual, expected, 1e-6);
    }
  }
  for (int64_t channel = 0; channel < channels; ++channel) {
    for (int64_t j = 0; j < kernel; ++j) {
      LLM_EXPECT_NEAR(dw_head(channel, j) + dw_tail(channel, j),
                      dw_whole(channel, j), 1e-6);
    }
  }

  // Непустота: градиент по состоянию обязан быть не нулевым, иначе проверка
  // прошла бы и у реализации, которая его вовсе не считает.
  double state_norm = 0.0;
  for (int64_t i = 0; i < d_state.numel(); ++i) {
    state_norm += std::fabs(static_cast<double>(d_state.data()[i]));
  }
  LLM_CHECK_MSG(state_norm > 1e-4,
                "градиент по состоянию вышел нулевым — проверка ничего не "
                "различает");
}

LLM_TEST(CausalConv, RefusesMismatchedShapes) {
  const llm::Tensor input = llm::Tensor::zeros(llm::Shape({1, 3, 2}));
  const llm::Tensor weight = llm::Tensor::zeros(llm::Shape({2, 4}));
  // Вес на другое число каналов.
  LLM_EXPECT_THROWS(llm::ops::causal_conv1d(
      input, llm::Tensor::zeros(llm::Shape({3, 4})), llm::Tensor(), nullptr));
  // Состояние не на kernel - 1 позиций.
  LLM_EXPECT_THROWS(llm::ops::causal_conv1d(
      input, weight, llm::Tensor::zeros(llm::Shape({1, 2, 2})), nullptr));
  // Вход не трёхосный.
  LLM_EXPECT_THROWS(llm::ops::causal_conv1d(
      llm::Tensor::zeros(llm::Shape({3, 2})), weight, llm::Tensor(), nullptr));
}

LLM_TEST(CausalConv, GradFlowsToInputAndWeight) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::causal_conv1d(v[0], v[1]), 9131);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>(
              {random_tensor(llm::Shape({2, 5, 3}), 9132, -1.0f, 1.0f),
               random_tensor(llm::Shape({3, 4}), 9133, -1.0f, 1.0f)}));
}
