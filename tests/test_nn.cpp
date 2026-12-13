// Операции модели: слитые ядра и их обратный проход.
//
// Главная проверка здесь — не численная. Слитое ядро обязано совпадать со
// сборкой той же формулы из примитивов, значения которых уже проверены. Это
// сильнее численной разности: сравниваются точные величины, а не приближения.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/thread_pool.h"
#include "gradcheck.h"
#include "ops/elementwise.h"
#include "ops/embedding.h"
#include "ops/fast_exp.h"
#include "ops/loss.h"
#include "ops/nn.h"
#include "ops/rope.h"
#include "ops/row_reduce.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;
using llm::testing::weighted_sum;

const float kEps = 1e-5f;

// RMSNorm, собранная из примитивов: x / sqrt(mean(x^2) + eps) * w.
Var rms_norm_composed(const Var& input, const Var& weight, float eps) {
  const Var squares = llm::autograd::mul(input, input);
  const Var mean_square = llm::autograd::mean(squares, {-1}, true);
  const Var scale =
      llm::autograd::sqrt(llm::autograd::add_scalar(mean_square, eps));
  return llm::autograd::mul(llm::autograd::div(input, scale), weight);
}

// Softmax из примитивов. Без вычитания максимума — поэтому применима только к
// умеренным значениям, что для сверки и нужно.
Var softmax_composed(const Var& input) {
  const Var exponentials = llm::autograd::exp(input);
  const Var total = llm::autograd::sum(exponentials, {-1}, true);
  return llm::autograd::div(exponentials, total);
}

void expect_tensors_close(const llm::Tensor& actual,
                          const llm::Tensor& expected, double tolerance) {
  LLM_CHECK_MSG(actual.shape() == expected.shape(),
                "формы " << actual.shape() << " и " << expected.shape());
  const llm::Tensor a = actual.contiguous();
  const llm::Tensor b = expected.contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(
        std::fabs(a.data()[i] - b.data()[i]) <= tolerance,
        "элемент " << i << ": " << a.data()[i] << " против " << b.data()[i]);
  }
}

}  // namespace

LLM_TEST(Nn, RmsNormMatchesComposition) {
  const llm::Tensor input_data = random_tensor(llm::Shape({3, 8}), 41);
  const llm::Tensor weight_data = random_tensor(llm::Shape({8}), 42);

  Var fused_input = Var::leaf(input_data.clone(), true);
  Var fused_weight = Var::leaf(weight_data.clone(), true);
  Var fused = llm::autograd::rms_norm(fused_input, fused_weight, kEps);

  Var composed_input = Var::leaf(input_data.clone(), true);
  Var composed_weight = Var::leaf(weight_data.clone(), true);
  Var composed = rms_norm_composed(composed_input, composed_weight, kEps);

  expect_tensors_close(fused.value(), composed.value(), 1e-5);

  weighted_sum(fused, 43).backward();
  weighted_sum(composed, 43).backward();
  expect_tensors_close(fused_input.grad(), composed_input.grad(), 1e-4);
  expect_tensors_close(fused_weight.grad(), composed_weight.grad(), 1e-4);
}

LLM_TEST(Nn, SoftmaxMatchesComposition) {
  const llm::Tensor input_data = random_tensor(llm::Shape({4, 6}), 44);

  Var fused_input = Var::leaf(input_data.clone(), true);
  Var fused = llm::autograd::softmax(fused_input);

  Var composed_input = Var::leaf(input_data.clone(), true);
  Var composed = softmax_composed(composed_input);

  expect_tensors_close(fused.value(), composed.value(), 1e-6);

  weighted_sum(fused, 45).backward();
  weighted_sum(composed, 45).backward();
  expect_tensors_close(fused_input.grad(), composed_input.grad(), 1e-5);
}

LLM_TEST(Nn, SoftmaxIsNormalised) {
  const llm::Tensor result =
      llm::ops::softmax(random_tensor(llm::Shape({5, 7}), 46));
  for (int64_t row = 0; row < 5; ++row) {
    double total = 0.0;
    for (int64_t column = 0; column < 7; ++column) {
      LLM_CHECK(result(row, column) > 0.0f);
      total += result(row, column);
    }
    LLM_EXPECT_NEAR(total, 1.0, 1e-6);
  }
}

LLM_TEST(Nn, SoftmaxSurvivesHugeLogits) {
  // Без вычитания максимума exp(1000) даёт бесконечность, а деление
  // бесконечности на бесконечность — NaN.
  const llm::Tensor logits =
      llm::Tensor::from_values(llm::Shape({1, 3}), {1000.0f, 1001.0f, 999.0f});
  const llm::Tensor result = llm::ops::softmax(logits);
  double total = 0.0;
  for (int64_t i = 0; i < 3; ++i) {
    LLM_CHECK(std::isfinite(result(0, i)));
    total += result(0, i);
  }
  LLM_EXPECT_NEAR(total, 1.0, 1e-6);
  // Наибольший логит должен получить наибольшую вероятность.
  LLM_CHECK(result(0, 1) > result(0, 0));
  LLM_CHECK(result(0, 0) > result(0, 2));
}

LLM_TEST(Nn, SiluAndGeluValues) {
  const llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({3}), {-1.0f, 0.0f, 1.0f});
  const llm::Tensor silu_result = llm::ops::silu(input);
  // silu(0) = 0, silu(1) = sigmoid(1) = 0.73106
  LLM_EXPECT_NEAR(silu_result(1), 0.0, 1e-6);
  LLM_EXPECT_NEAR(silu_result(2), 0.7310586, 1e-7);
  // Слева silu уходит в ноль снизу, но не монотонно — у неё есть минимум.
  LLM_CHECK(silu_result(0) < 0.0f);

  const llm::Tensor gelu_result = llm::ops::gelu(input);
  LLM_EXPECT_NEAR(gelu_result(1), 0.0, 1e-6);
  LLM_EXPECT_NEAR(gelu_result(2), 0.8411920, 1e-6);
}

LLM_TEST(Nn, CausalMaskBlocksFuture) {
  const llm::Tensor scores = llm::Tensor::zeros(llm::Shape({3, 3}));
  const llm::Tensor masked = llm::ops::causal_mask(scores, 0);
  const llm::Tensor attention = llm::ops::softmax(masked);

  // Первый запрос видит только первый ключ.
  LLM_EXPECT_NEAR(attention(0, 0), 1.0, 1e-6);
  LLM_EXPECT_NEAR(attention(0, 1), 0.0, 0.0);
  LLM_EXPECT_NEAR(attention(0, 2), 0.0, 0.0);
  // Последний видит все три поровну.
  LLM_EXPECT_NEAR(attention(2, 0), 1.0 / 3.0, 1e-6);
  LLM_EXPECT_NEAR(attention(2, 2), 1.0 / 3.0, 1e-6);
  // Каждая строка остаётся распределением.
  for (int64_t row = 0; row < 3; ++row) {
    double total = 0.0;
    for (int64_t column = 0; column < 3; ++column) {
      total += attention(row, column);
    }
    LLM_EXPECT_NEAR(total, 1.0, 1e-6);
  }
}

LLM_TEST(Nn, CausalMaskWithOffset) {
  // Генерация с KV-кэшем: запрос один, а ключей уже четыре, и запрос стоит на
  // позиции 3 — значит видит все четыре.
  const llm::Tensor scores = llm::Tensor::zeros(llm::Shape({1, 4}));
  const llm::Tensor attention =
      llm::ops::softmax(llm::ops::causal_mask(scores, 3));
  for (int64_t key = 0; key < 4; ++key) {
    LLM_EXPECT_NEAR(attention(0, key), 0.25, 1e-6);
  }
  // А со смещением 1 — только два первых ключа.
  const llm::Tensor narrow =
      llm::ops::softmax(llm::ops::causal_mask(scores, 1));
  LLM_EXPECT_NEAR(narrow(0, 0), 0.5, 1e-6);
  LLM_EXPECT_NEAR(narrow(0, 2), 0.0, 0.0);
}

LLM_TEST(Nn, RopeEncodesRelativePosition) {
  // Определяющее свойство RoPE: после поворота скалярное произведение запроса
  // и ключа зависит только от РАЗНОСТИ их позиций. Именно из-за этого
  // относительное кодирование возникает из геометрии, без отдельных
  // параметров.
  const llm::Tensor query = random_tensor(llm::Shape({1, 8}), 47);
  const llm::Tensor key = random_tensor(llm::Shape({1, 8}), 48);
  const float theta = 10000.0f;

  const auto dot_at = [&](int64_t query_position, int64_t key_position) {
    const llm::Tensor rotated_query =
        llm::ops::rope(query, query_position, theta);
    const llm::Tensor rotated_key = llm::ops::rope(key, key_position, theta);
    double total = 0.0;
    for (int64_t i = 0; i < 8; ++i) {
      total += static_cast<double>(rotated_query(0, i)) * rotated_key(0, i);
    }
    return total;
  };

  // Разность позиций 2 — произведение обязано быть одним и тем же.
  const double reference = dot_at(2, 0);
  LLM_EXPECT_NEAR(dot_at(5, 3), reference, 1e-5);
  LLM_EXPECT_NEAR(dot_at(12, 10), reference, 1e-5);
  // А при другой разности — уже другим.
  LLM_CHECK(std::fabs(dot_at(3, 0) - reference) > 1e-3);
}

LLM_TEST(Nn, RopeOnEmptyTensorDoesNotDivideByZero) {
  // Форма (3, 0): размерность головы нулевая, а чётность при этом соблюдена,
  // так что проверка на чётность такой тензор пропускала. Дальше число
  // блоков считалось делением на sequence * head_dim, и получался не отказ с
  // сообщением, а SIGFPE.
  const llm::Tensor empty = llm::Tensor::zeros(llm::Shape({3, 0}));
  const llm::Tensor rotated = llm::ops::rope(empty, 0, 10000.0f);
  LLM_CHECK_EQ(rotated.numel(), static_cast<int64_t>(0));

  // И с другой стороны: нулевая длина последовательности.
  const llm::Tensor no_steps = llm::Tensor::zeros(llm::Shape({0, 4}));
  LLM_CHECK_EQ(llm::ops::rope(no_steps, 0, 10000.0f).numel(),
               static_cast<int64_t>(0));
}

LLM_TEST(Nn, RopePreservesLength) {
  // Поворот — ортогональное преобразование, длина вектора не меняется.
  const llm::Tensor input = random_tensor(llm::Shape({3, 8}), 49);
  const llm::Tensor rotated = llm::ops::rope(input, 7, 10000.0f);
  for (int64_t row = 0; row < 3; ++row) {
    double before = 0.0;
    double after = 0.0;
    for (int64_t i = 0; i < 8; ++i) {
      before += static_cast<double>(input(row, i)) * input(row, i);
      after += static_cast<double>(rotated(row, i)) * rotated(row, i);
    }
    LLM_EXPECT_NEAR(after, before, 1e-5);
  }
}

LLM_TEST(Nn, RopeAtPositionZeroIsIdentity) {
  // Поворот на нулевой угол ничего не меняет, поэтому первая позиция
  // последовательности всегда остаётся собой. Остальные — нет: предпоследняя
  // ось тензора и есть позиция.
  const llm::Tensor input = random_tensor(llm::Shape({3, 4}), 50);
  const llm::Tensor rotated = llm::ops::rope(input, 0, 10000.0f);

  for (int64_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(rotated(0, i), input(0, i), 1e-6);
  }
  bool later_positions_changed = false;
  for (int64_t step = 1; step < 3; ++step) {
    for (int64_t i = 0; i < 4; ++i) {
      if (std::fabs(rotated(step, i) - input(step, i)) > 1e-4f) {
        later_positions_changed = true;
      }
    }
  }
  LLM_CHECK(later_positions_changed);
}

LLM_TEST(Nn, RopeBackwardUndoesRotation) {
  const llm::Tensor input = random_tensor(llm::Shape({2, 6}), 51);
  const llm::Tensor rotated = llm::ops::rope(input, 4, 10000.0f);
  expect_tensors_close(llm::ops::rope_backward(rotated, 4, 10000.0f), input,
                       1e-5);
}

LLM_TEST(Nn, SoftplusMatchesLibraryWithinMeasuredTolerance) {
  // Логарифм здесь свой, без libm, поэтому со std::log сверяется ЗАМЕРОМ, а не
  // по вере. Допуск взят по нему: на двухстах тысячах точек отрезка [-40, 40]
  // наибольшее относительное расхождение вышло 1.14e-07, то есть один разряд
  // float (его эпсилон 1.19e-07). Допуск 1e-6 оставляет девятикратный запас.
  //
  // Первая версия давала здесь 1.2e-3, и виновата была не экспонента, а
  // сложение 1.0 + u при малом u: разбор стоит в own_log1p.
  const int64_t count = 801;
  llm::Tensor input = llm::Tensor::uninitialized(llm::Shape({count}));
  for (int64_t i = 0; i < count; ++i) {
    input.data()[i] =
        -40.0f + 80.0f * static_cast<float>(i) / static_cast<float>(count - 1);
  }
  const llm::Tensor out = llm::ops::softplus(input);

  double worst = 0.0;
  for (int64_t i = 0; i < count; ++i) {
    const double x = static_cast<double>(input.data()[i]);
    const double reference = x > 30.0 ? x : std::log1p(std::exp(x));
    const double got = static_cast<double>(out.data()[i]);
    const double relative =
        std::fabs(got - reference) / std::max(std::fabs(reference), 1e-30);
    if (relative > worst) {
      worst = relative;
    }
  }
  LLM_CHECK_MSG(worst < 1e-6, "softplus разошёлся со std на " << worst);

  // Непустота допуска: без неё проверка прошла бы и у реализации, которая
  // возвращает вход. Значение в нуле — log 2, и оно же показывает, что
  // считается именно softplus.
  const llm::Tensor zero = llm::Tensor::zeros(llm::Shape({1}));
  LLM_EXPECT_NEAR(llm::ops::softplus(zero).data()[0], std::log(2.0), 1e-7);
}

LLM_TEST(Nn, SoftplusApproachesItsAsymptotes) {
  // Слева softplus сливается с экспонентой, справа — с самим аргументом.
  // Проверяются обе асимптоты: на них держатся границы в реализации.
  llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({4}), {-35.0f, -12.0f, 12.0f, 35.0f});
  const llm::Tensor out = llm::ops::softplus(input);
  LLM_EXPECT_NEAR(out.data()[0], std::exp(-35.0), 1e-20);
  LLM_EXPECT_NEAR(out.data()[1], std::exp(-12.0), 1e-10);
  LLM_EXPECT_NEAR(out.data()[2], 12.0, 1e-4);
  LLM_CHECK_MSG(out.data()[3] == 35.0f,
                "справа от границы softplus обязан совпасть с аргументом "
                "ровно, получено "
                    << out.data()[3]);
  // И всюду строго положителен: он гладкая замена max(0, x), а не он сам.
  for (int64_t i = 0; i < 4; ++i) {
    LLM_CHECK_MSG(out.data()[i] > 0.0f, "softplus не положителен");
  }
}

LLM_TEST(Nn, L2NormalizeDividesBySumNotMean) {
  // Отличие от RMSNorm, и оно в sqrt(ширина) раз. Строка из единиц ширины 4
  // после L2 даёт по 0.5 на координату (норма единица), а RMSNorm оставила бы
  // единицы. Перепутать их значило бы изменить масштаб запросов и ключей
  // вдвое — модель заработала бы.
  const llm::Tensor ones = llm::Tensor::full(llm::Shape({1, 4}), 1.0f);
  const llm::Tensor normalized = llm::ops::l2_normalize(ones, 1e-12f);
  for (int64_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(normalized(0, i), 0.5, 1e-6);
  }

  // Общий случай: длина строки обязана стать единицей.
  const llm::Tensor input =
      random_tensor(llm::Shape({3, 6}), 8301, -2.0f, 2.0f);
  const llm::Tensor out = llm::ops::l2_normalize(input, 1e-12f);
  for (int64_t row = 0; row < 3; ++row) {
    double sum = 0.0;
    for (int64_t i = 0; i < 6; ++i) {
      sum += static_cast<double>(out(row, i)) * out(row, i);
    }
    LLM_EXPECT_NEAR(std::sqrt(sum), 1.0, 1e-6);
  }

  // Нулевой eps отвергается: нулевая строка дала бы бесконечность.
  LLM_EXPECT_THROWS(llm::ops::l2_normalize(input, 0.0f));
}

LLM_TEST(Nn, GradSoftplus) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::softplus(v[0]), 8311);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 8312)}));
}

LLM_TEST(Nn, GradL2Normalize) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::l2_normalize(v[0], 1e-6f), 8321);
  };
  LLM_EXPECT_GRADCHECK(fn, std::vector<llm::Tensor>({random_tensor(
                               llm::Shape({3, 5}), 8322, 0.3f, 1.5f)}));
}

LLM_TEST(Nn, ZeroCenteredNormShiftsWeightByOne) {
  // Соглашение с нулевым центром обязано считать то же, что обычное на
  // сдвинутом весе: множитель (1 + w) против множителя w'. Побитово, а не
  // приблизительно — сдвиг делается тем же сложением float.
  const llm::Tensor input = random_tensor(llm::Shape({4, 6}), 8201);
  const llm::Tensor weight = random_tensor(llm::Shape({6}), 8202);

  llm::Tensor shifted = llm::Tensor::uninitialized(llm::Shape({6}));
  for (int64_t i = 0; i < 6; ++i) {
    shifted(i) = 1.0f + weight(i);
  }

  const llm::Tensor centered =
      llm::ops::rms_norm(input, weight, 1e-5f, /*zero_centered=*/true);
  const llm::Tensor ordinary = llm::ops::rms_norm(input, shifted, 1e-5f);
  for (int64_t row = 0; row < 4; ++row) {
    for (int64_t i = 0; i < 6; ++i) {
      LLM_CHECK_MSG(centered(row, i) == ordinary(row, i),
                    "нулевой центр разошёлся со сдвинутым весом в ("
                        << row << ", " << i << "): " << centered(row, i)
                        << " против " << ordinary(row, i));
    }
  }

  // Непустота: без сдвига результат обязан отличаться, иначе проверка выше
  // прошла бы и у реализации, которая признак попросту игнорирует.
  const llm::Tensor unshifted = llm::ops::rms_norm(input, weight, 1e-5f);
  bool shift_matters = false;
  for (int64_t row = 0; row < 4; ++row) {
    for (int64_t i = 0; i < 6; ++i) {
      if (unshifted(row, i) != centered(row, i)) {
        shift_matters = true;
      }
    }
  }
  LLM_CHECK_MSG(shift_matters, "признак нулевого центра ничего не изменил");
}

LLM_TEST(Nn, ZeroCenteredNormWithZeroWeightIsPlainNormalization) {
  // Нулевой вес при нулевом центре обязан давать тождественный множитель —
  // ровно то, ради чего такой вес и инициализируется нулями. Сравнивается с
  // обычной нормировкой на единичном весе, побитово.
  const llm::Tensor input = random_tensor(llm::Shape({3, 8}), 8203);
  const llm::Tensor zeros = llm::Tensor::zeros(llm::Shape({8}));
  const llm::Tensor ones = llm::Tensor::full(llm::Shape({8}), 1.0f);

  const llm::Tensor centered =
      llm::ops::rms_norm(input, zeros, 1e-5f, /*zero_centered=*/true);
  const llm::Tensor ordinary = llm::ops::rms_norm(input, ones, 1e-5f);
  for (int64_t row = 0; row < 3; ++row) {
    for (int64_t i = 0; i < 8; ++i) {
      LLM_CHECK_MSG(centered(row, i) == ordinary(row, i),
                    "нулевой вес не дал тождественного множителя в ("
                        << row << ", " << i << ")");
    }
  }
}

LLM_TEST(Nn, RopePartialUsesNarrowFrequencyLadder) {
  // Решающая проверка частичного поворота. Повёрнутая часть обязана совпасть с
  // полным поворотом головы ТОГО ЖЕ размера, а не с началом поворота большой
  // головы: знаменатель показателя частоты — число поворачиваемых координат.
  // Если взять вместо него размерность головы, лестница частот окажется
  // другой, и ошибка не изменит ни формы, ни длины векторов — только результат.
  const llm::Tensor wide = random_tensor(llm::Shape({3, 8}), 8101);
  llm::Tensor narrow = llm::Tensor::uninitialized(llm::Shape({3, 4}));
  for (int64_t step = 0; step < 3; ++step) {
    for (int64_t i = 0; i < 4; ++i) {
      narrow(step, i) = wide(step, i);
    }
  }

  const llm::Tensor partial = llm::ops::rope(wide, 5, 10000.0f, 4);
  const llm::Tensor narrow_full = llm::ops::rope(narrow, 5, 10000.0f);
  for (int64_t step = 0; step < 3; ++step) {
    for (int64_t i = 0; i < 4; ++i) {
      // Побитово, а не приблизительно: арифметика там и там буквально одна и
      // та же, вплоть до порядка умножений.
      LLM_CHECK_MSG(partial(step, i) == narrow_full(step, i),
                    "частичный поворот разошёлся с полным поворотом узкой "
                    "головы в ("
                        << step << ", " << i << "): " << partial(step, i)
                        << " против " << narrow_full(step, i));
    }
  }

  // Непустота: лестница для узкой головы обязана ОТЛИЧАТЬСЯ от начала
  // лестницы для широкой, иначе проверка выше прошла бы и на неверном
  // знаменателе, ничего не доказав.
  const llm::Tensor wide_full = llm::ops::rope(wide, 5, 10000.0f, 8);
  bool ladders_differ = false;
  for (int64_t step = 0; step < 3; ++step) {
    for (int64_t i = 0; i < 4; ++i) {
      if (wide_full(step, i) != partial(step, i)) {
        ladders_differ = true;
      }
    }
  }
  LLM_CHECK_MSG(ladders_differ,
                "лестницы частот для узкой и широкой головы совпали — "
                "проверка знаменателя ничего не различает");
}

LLM_TEST(Nn, RopePartialLeavesTailBitExact) {
  // Непровёрнутый хвост обязан пройти насквозь побитово. Проверка не про
  // точность, а про то, что он вообще записан: результат создаётся через
  // uninitialized, и до частичного поворота это было безопасно ровно потому,
  // что записывались ВСЕ пары. Незаписанный хвост — это мусор из чужой
  // памяти, и он не падает.
  const llm::Tensor input = random_tensor(llm::Shape({4, 10}), 8102);
  const llm::Tensor rotated = llm::ops::rope(input, 3, 10000.0f, 4);
  for (int64_t step = 0; step < 4; ++step) {
    for (int64_t i = 4; i < 10; ++i) {
      LLM_CHECK_MSG(rotated(step, i) == input(step, i),
                    "хвост изменился в (" << step << ", " << i
                                          << "): " << rotated(step, i)
                                          << " вместо " << input(step, i));
    }
  }

  // Непустота: голова обязана измениться, иначе равенство хвоста выполнялось
  // бы и для тождественного преобразования.
  bool head_changed = false;
  for (int64_t step = 0; step < 4; ++step) {
    for (int64_t i = 0; i < 4; ++i) {
      if (rotated(step, i) != input(step, i)) {
        head_changed = true;
      }
    }
  }
  LLM_CHECK_MSG(head_changed, "повёрнутая часть не изменилась вовсе");
}

LLM_TEST(Nn, RopeFullRotaryDimEqualsDefault) {
  // Явно заданная полная голова обязана дать то же, что и ноль по умолчанию, —
  // побитово. Это и есть обещание совместимости: все прежние вызовы поворота
  // остались в точности теми же вычислениями.
  const llm::Tensor input = random_tensor(llm::Shape({2, 3, 6}), 8103);
  const llm::Tensor by_default = llm::ops::rope(input, 9, 10000.0f);
  const llm::Tensor explicit_full = llm::ops::rope(input, 9, 10000.0f, 6);
  LLM_CHECK_EQ(by_default.numel(), explicit_full.numel());
  for (int64_t i = 0; i < by_default.numel(); ++i) {
    LLM_CHECK_MSG(by_default.data()[i] == explicit_full.data()[i],
                  "полный поворот разошёлся с поворотом по умолчанию в "
                      << i << ": " << by_default.data()[i] << " против "
                      << explicit_full.data()[i]);
  }
}

LLM_TEST(Nn, RopeRejectsImpossibleRotaryDim) {
  const llm::Tensor input = random_tensor(llm::Shape({2, 8}), 8106);
  // Нечётное: поворот идёт парами, и непарная координата осталась бы без
  // напарника — молча.
  LLM_EXPECT_THROWS(llm::ops::rope(input, 0, 10000.0f, 3));
  // Больше головы: читать было бы нечего.
  LLM_EXPECT_THROWS(llm::ops::rope(input, 0, 10000.0f, 10));
  LLM_EXPECT_THROWS(llm::ops::rope(input, 0, 10000.0f, -2));
}

LLM_TEST(Nn, RopeBackwardUndoesPartialRotation) {
  // Обратный поворот обязан вернуть исходное целиком, вместе с хвостом:
  // у хвоста преобразование тождественное, и обратное к нему — тоже.
  const llm::Tensor input = random_tensor(llm::Shape({2, 10}), 8107);
  const llm::Tensor rotated = llm::ops::rope(input, 4, 10000.0f, 6);
  expect_tensors_close(llm::ops::rope_backward(rotated, 4, 10000.0f, 6), input,
                       1e-5);
}

LLM_TEST(Nn, EmbeddingSelectsRows) {
  const llm::Tensor table =
      llm::Tensor::from_values(llm::Shape({3, 2}), {1, 2, 3, 4, 5, 6});
  const llm::Tensor result = llm::ops::embedding(table, {2, 0, 2});
  LLM_CHECK(result.shape() == llm::Shape({3, 2}));
  LLM_EXPECT_NEAR(result(0, 0), 5.0, 1e-6);
  LLM_EXPECT_NEAR(result(1, 1), 2.0, 1e-6);
  LLM_EXPECT_NEAR(result(2, 0), 5.0, 1e-6);
}

LLM_TEST(Nn, EmbeddingRejectsOutOfRangeToken) {
  const llm::Tensor table = llm::Tensor::zeros(llm::Shape({3, 2}));
  LLM_EXPECT_THROWS(llm::ops::embedding(table, {3}));
  LLM_EXPECT_THROWS(llm::ops::embedding(table, {-1}));
}

LLM_TEST(Nn, EmbeddingGradientAccumulatesPerToken) {
  // Токен 1 встречается дважды, значит его строка должна собрать сумму двух
  // градиентов, а неиспользованный токен 0 — остаться нулевым.
  Var table = Var::leaf(llm::Tensor::zeros(llm::Shape({3, 2})), true);
  const std::vector<std::int32_t> ids = {1, 2, 1};
  llm::autograd::sum_all(llm::autograd::embedding(table, ids)).backward();

  LLM_EXPECT_NEAR(table.grad()(0, 0), 0.0, 1e-6);
  LLM_EXPECT_NEAR(table.grad()(1, 0), 2.0, 1e-6);
  LLM_EXPECT_NEAR(table.grad()(2, 0), 1.0, 1e-6);
}

LLM_TEST(Nn, CrossEntropyKnownValues) {
  // Одинаковые логиты — равномерное распределение, потери log(vocab).
  const llm::Tensor uniform = llm::Tensor::zeros(llm::Shape({1, 4}));
  LLM_EXPECT_NEAR(*llm::ops::cross_entropy(uniform, {0}).data(), std::log(4.0),
                  1e-6);

  // Уверенное правильное предсказание — потери около нуля.
  const llm::Tensor confident =
      llm::Tensor::from_values(llm::Shape({1, 3}), {20.0f, 0.0f, 0.0f});
  LLM_CHECK(*llm::ops::cross_entropy(confident, {0}).data() < 1e-6f);

  // Уверенное неправильное — потери велики.
  LLM_CHECK(*llm::ops::cross_entropy(confident, {1}).data() > 19.0f);
}

LLM_TEST(Nn, CrossEntropyGradientSumsToZero) {
  // Градиент по логитам — это (предсказание минус цель), а обе величины
  // распределения, поэтому сумма по словарю обязана быть нулём.
  const llm::Tensor logits = random_tensor(llm::Shape({4, 5}), 52);
  const std::vector<std::int32_t> targets = {0, 3, 2, 4};
  const llm::Tensor grad = llm::ops::cross_entropy_backward(logits, targets);
  for (int64_t row = 0; row < 4; ++row) {
    double total = 0.0;
    for (int64_t column = 0; column < 5; ++column) {
      total += grad(row, column);
    }
    LLM_EXPECT_NEAR(total, 0.0, 1e-6);
  }
}

LLM_TEST(Nn, LogZTracksShiftOfAllLogits) {
  // log Z — величина, слепая к предсказаниям и чувствительная к общему сдвигу.
  // Обе половины этого утверждения проверяются здесь, потому что телеметрия
  // нужна ровно за этим: увидеть дрейф, которого не видно по потерям.
  const llm::Tensor uniform = llm::Tensor::zeros(llm::Shape({1, 4}));
  LLM_EXPECT_NEAR(llm::ops::prediction_stats(uniform, {0}).log_z, std::log(4.0),
                  1e-6);

  // Сдвиг всех логитов строки на c двигает log Z ровно на c.
  const llm::Tensor shifted =
      llm::Tensor::from_values(llm::Shape({1, 4}), {7.0f, 7.0f, 7.0f, 7.0f});
  LLM_EXPECT_NEAR(llm::ops::prediction_stats(shifted, {0}).log_z,
                  std::log(4.0) + 7.0, 1e-6);

  // При этом ни потери, ни энтропия от сдвига не меняются: softmax его не
  // видит. Без телеметрии дрейф был бы невидим целиком.
  LLM_EXPECT_NEAR(*llm::ops::cross_entropy(shifted, {0}).data(),
                  *llm::ops::cross_entropy(uniform, {0}).data(), 1e-5);
  LLM_EXPECT_NEAR(llm::ops::prediction_stats(shifted, {0}).entropy,
                  llm::ops::prediction_stats(uniform, {0}).entropy, 1e-5);

  // Связь с самим штрафом: z_loss — это среднее по строкам от квадрата log Z.
  const llm::Tensor rows =
      llm::Tensor::from_values(llm::Shape({2, 2}), {5.0f, 5.0f, -3.0f, -3.0f});
  const double high = std::log(2.0) + 5.0;
  const double low = std::log(2.0) - 3.0;
  LLM_EXPECT_NEAR(*llm::ops::z_loss(rows).data(),
                  (high * high + low * low) / 2.0, 1e-4);
}

LLM_TEST(Nn, CrossEntropyRejectsMismatchedTargets) {
  const llm::Tensor logits = llm::Tensor::zeros(llm::Shape({2, 3}));
  LLM_EXPECT_THROWS(llm::ops::cross_entropy(logits, {0}));
  LLM_EXPECT_THROWS(llm::ops::cross_entropy(logits, {0, 3}));
}

LLM_TEST(Nn, EveryFunctionTakingTargetsChecksThem) {
  // Целью индексуется строка словаря, и раньше проверял это только
  // cross_entropy. У двух других выход за границу оставался незамеченным:
  // per_row_loss читала бы чужую память, а cross_entropy_backward в неё
  // ПИСАЛА — то есть портила бы соседний тензор, и проявилось бы это где
  // угодно, только не в этом файле.
  //
  // Проверяются обе стороны диапазона: отрицательная цель так же
  // индексирует, только в другую сторону.
  const llm::Tensor logits = llm::Tensor::zeros(llm::Shape({2, 3}));
  const std::vector<int32_t> too_big = {0, 3};
  const std::vector<int32_t> negative = {0, -1};
  const std::vector<int32_t> good = {0, 2};

  LLM_EXPECT_THROWS(llm::ops::cross_entropy(logits, too_big));
  LLM_EXPECT_THROWS(llm::ops::cross_entropy(logits, negative));
  LLM_EXPECT_THROWS(llm::ops::cross_entropy_backward(logits, too_big));
  LLM_EXPECT_THROWS(llm::ops::cross_entropy_backward(logits, negative));
  LLM_EXPECT_THROWS(llm::ops::per_row_loss(logits, too_big));
  LLM_EXPECT_THROWS(llm::ops::per_row_loss(logits, negative));
  LLM_EXPECT_THROWS(llm::ops::prediction_stats(logits, too_big));
  LLM_EXPECT_THROWS(llm::ops::prediction_stats(logits, negative));

  // И проверка не стала строже, чем надо: последняя законная цель проходит.
  LLM_CHECK_EQ(llm::ops::per_row_loss(logits, good).size(),
               static_cast<std::size_t>(2));
  LLM_CHECK_EQ(llm::ops::cross_entropy_backward(logits, good).dim(1),
               static_cast<int64_t>(3));
}

// --- Численная проверка градиентов ---

LLM_TEST(Nn, GradRmsNorm) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::rms_norm(v[0], v[1], kEps), 60);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({2, 6}), 61),
                                    random_tensor(llm::Shape({6}), 62)}));
}

LLM_TEST(Nn, GradSoftmax) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::softmax(v[0]), 63);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 64)}));
}

LLM_TEST(Nn, GradSilu) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::silu(v[0]), 65);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 4}), 66)}));
}

LLM_TEST(Nn, GradGelu) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::gelu(v[0]), 67);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 4}), 68)}));
}

LLM_TEST(Nn, GradRope) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::rope(v[0], 3, 10000.0f), 69);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({2, 4, 6}), 70)}));
}

LLM_TEST(Nn, GradSigmoid) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::sigmoid(v[0]), 8211);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 8212)}));
}

LLM_TEST(Nn, SigmoidMatchesSiluDividedByInput) {
  // Сигмоида сверяется с уже проверенной SiLU: silu(x) = x * sigmoid(x),
  // поэтому на входе без нулей отношение обязано дать сигмоиду. Сверка с
  // соседней операцией, а не с std::exp, умышленно — std::exp на пути модели
  // запрещён, и эталоном он быть не должен.
  const llm::Tensor input = random_tensor(llm::Shape({4, 7}), 8213, 0.5f, 3.0f);
  const llm::Tensor s = llm::ops::sigmoid(input);
  const llm::Tensor via_silu = llm::ops::silu(input);
  for (int64_t k = 0; k < input.numel(); ++k) {
    const float x = input.data()[k];
    LLM_CHECK(std::fabs(x) > 1e-3f);
    LLM_EXPECT_NEAR(s.data()[k], via_silu.data()[k] / x, 1e-6);
  }
  // Диапазон: сигмоида обязана лежать строго между нулём и единицей.
  for (int64_t k = 0; k < s.numel(); ++k) {
    LLM_CHECK_MSG(s.data()[k] > 0.0f && s.data()[k] < 1.0f,
                  "сигмоида вышла за (0, 1): " << s.data()[k]);
  }
}

LLM_TEST(Nn, GradZeroCenteredNorm) {
  // Градиент проверяется отдельно: по входу в формуле стоит (1 + w) вместо w,
  // а по весу формула та же — и вот это «та же» численная проверка как раз и
  // подтвердит, вместо того чтобы поверить рассуждению.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(
        llm::autograd::rms_norm(v[0], v[1], 1e-5f, /*zero_centered=*/true),
        8205);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 8206),
                                    random_tensor(llm::Shape({5}), 8207)}));
}

LLM_TEST(Nn, GradRopePartial) {
  // Градиент частичного поворота проверяется отдельно от полного: у хвоста
  // другая ветвь кода, и ошибка в ней не задела бы полный поворот вовсе.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::rope(v[0], 3, 10000.0f, 4), 8105);
  };
  LLM_EXPECT_GRADCHECK(fn, std::vector<llm::Tensor>(
                               {random_tensor(llm::Shape({2, 4, 8}), 8104)}));
}

LLM_TEST(Nn, GradMaskedSoftmax) {
  // Маску проверяем вместе с softmax: сама по себе она выдаёт минус
  // бесконечность, и численная разность на ней не определена.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(
        llm::autograd::softmax(llm::autograd::causal_mask(v[0], 0)), 71);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({4, 4}), 72)}));
}

LLM_TEST(Nn, GradEmbedding) {
  const std::vector<std::int32_t> ids = {2, 0, 2, 1};
  const auto fn = [&ids](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::embedding(v[0], ids), 73);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 4}), 74)}));
}

LLM_TEST(Nn, GradCrossEntropy) {
  const std::vector<std::int32_t> targets = {1, 3, 0};
  const auto fn = [&targets](const std::vector<Var>& v) {
    return llm::autograd::cross_entropy(v[0], targets);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 75)}));
}

LLM_TEST(Nn, GradThroughAttentionShapedChain) {
  // Цепочка той же формы, что и в настоящем внимании: оценки, маска, softmax,
  // взвешивание значений. Ошибка в стыке операций проявится здесь, даже если
  // каждая по отдельности верна.
  const auto fn = [](const std::vector<Var>& v) {
    const Var queries = llm::autograd::rope(v[0], 0, 10000.0f);
    const Var keys = llm::autograd::rope(v[1], 0, 10000.0f);
    const Var scores =
        llm::autograd::matmul(queries, llm::autograd::transpose(keys, -2, -1));
    const Var scaled = llm::autograd::mul_scalar(scores, 0.5f);
    const Var attention =
        llm::autograd::softmax(llm::autograd::causal_mask(scaled, 0));
    return weighted_sum(llm::autograd::matmul(attention, v[2]), 76);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({4, 4}), 77),
                                    random_tensor(llm::Shape({4, 4}), 78),
                                    random_tensor(llm::Shape({4, 3}), 79)}));
}

// Редукции по строке считаются с фиксированным числом накопителей именно
// затем, чтобы порядок сложения задавался исходником, а не шириной вектора и
// не числом потоков (см. ops/row_reduce.h). Свойство проверяется двумя
// способами, и первый важнее.
namespace {

using llm::testing::WidthGuard;

void expect_bitwise_equal(const char* what, const llm::Tensor& lhs,
                          const llm::Tensor& rhs) {
  LLM_CHECK_MSG(lhs.numel() == rhs.numel(), what << ": размеры разошлись, "
                                                 << lhs.numel() << " и "
                                                 << rhs.numel());
  for (int64_t i = 0; i < lhs.numel(); ++i) {
    LLM_CHECK_MSG(lhs.data()[i] == rhs.data()[i],
                  what << ": элемент " << i << " разошёлся, " << lhs.data()[i]
                       << " и " << rhs.data()[i]);
  }
}

}  // namespace

LLM_TEST(Nn, RowSumFollowsTheDeclaredOrder) {
  // Данные подобраны так, чтобы перегруппировка была видна. Это не
  // придирка, а условие осмысленности проверки: первая версия этого теста
  // брала обычную строку softmax и проходила даже когда число накопителей
  // меняли с восьми на четыре — сумма двухсот положительных чисел в двойной
  // точности к перегруппировке нечувствительна, и тест ничего не проверял.
  //
  // Здесь единица и дальше числа величиной 2^-53: каждое по отдельности при
  // прибавлении к единице пропадает без следа, а сложенные между собой —
  // нет. Поэтому последовательная сумма и сумма по восьми накопителям
  // расходятся, и это расхождение здесь же и проверяется.
  const int64_t width = 173;
  std::vector<float> row(static_cast<std::size_t>(width));
  row[0] = 1.0f;
  const float tiny = std::ldexp(1.0f, -53);
  for (int64_t i = 1; i < width; ++i) {
    row[static_cast<std::size_t>(i)] = tiny;
  }

  double serial = 0.0;
  for (int64_t i = 0; i < width; ++i) {
    serial += static_cast<double>(row[static_cast<std::size_t>(i)]);
  }

  double part[8] = {};
  int64_t i = 0;
  for (; i + 8 <= width; i += 8) {
    for (int j = 0; j < 8; ++j) {
      part[j] += static_cast<double>(row[static_cast<std::size_t>(i + j)]);
    }
  }
  for (int j = 0; i < width; ++i, ++j) {
    part[j] += static_cast<double>(row[static_cast<std::size_t>(i)]);
  }
  double declared = 0.0;
  for (int j = 0; j < 8; ++j) {
    declared += part[j];
  }

  LLM_CHECK_MSG(declared != serial,
                "данные не различают порядок суммирования, проверка пуста");
  LLM_CHECK_MSG(llm::ops::row_sum(row.data(), width) == declared,
                "row_sum разошёлся с заявленным порядком");
}

LLM_TEST(Nn, RowReductionsDoNotDependOnThreadCount) {
  // Размер взят выше порога деления работы (иначе многопоточная ветка просто
  // не включится и проверка окажется пустой).
  const llm::Tensor x = random_tensor(llm::Shape({256, 173}), 901);
  const llm::Tensor w = random_tensor(llm::Shape({173}), 902);
  const llm::Tensor g = random_tensor(llm::Shape({256, 173}), 903);

  llm::Tensor softmax_one;
  llm::Tensor norm_one;
  llm::Tensor softmax_back_one;
  {
    const WidthGuard guard(1);
    softmax_one = llm::ops::softmax(x);
    norm_one = llm::ops::rms_norm(x, w, kEps);
    softmax_back_one = llm::ops::softmax_backward(g, softmax_one);
  }
  {
    const WidthGuard guard(4);
    expect_bitwise_equal("softmax", softmax_one, llm::ops::softmax(x));
    expect_bitwise_equal("rms_norm", norm_one, llm::ops::rms_norm(x, w, kEps));
    expect_bitwise_equal("softmax_backward", softmax_back_one,
                         llm::ops::softmax_backward(g, softmax_one));
  }
}

LLM_TEST(Nn, MaskedSoftmaxMatchesTheSeparateChainBitwise) {
  // Слитая цепочка обязана совпадать с раздельной побитово, а не
  // приблизительно. Это и есть условие, при котором её можно ставить в модель,
  // не пересчитывая заново все числа обучения в README.
  //
  // Совпадение не случайно: закрытые позиции дают после экспоненты ровно нуль,
  // нуль не меняет ни максимум, ни сумму, а номер накопителя у элемента зависит
  // только от его индекса — значит укорочение строки не переставляет слагаемые.
  const float scale = 0.3125f;  // степень двойки не берём: округление важно
  for (int64_t offset = 0; offset <= 3; ++offset) {
    const llm::Tensor scores = random_tensor(llm::Shape({2, 13, 13}), 905);

    const llm::Tensor separate = llm::ops::softmax(
        llm::ops::causal_mask(llm::ops::mul_scalar(scores, scale), offset));
    const llm::Tensor fused = llm::ops::masked_softmax(scores, scale, offset);
    expect_bitwise_equal("masked_softmax", separate, fused);

    const llm::Tensor grad = random_tensor(llm::Shape({2, 13, 13}), 906);
    const llm::Tensor separate_back = llm::ops::mul_scalar(
        llm::ops::causal_mask_backward(
            llm::ops::softmax_backward(grad, separate), offset),
        scale);
    const llm::Tensor fused_back =
        llm::ops::masked_softmax_backward(grad, fused, scale, offset);
    expect_bitwise_equal("masked_softmax_backward", separate_back, fused_back);
  }
}

LLM_TEST(Nn, AttentionEntropyIsNormalisedToTheAvailableKeys) {
  // Энтропия внимания — диагностика, которая печатается при обучении, и
  // читать её можно только зная нормировку. Она делится на логарифм числа
  // ДОСТУПНЫХ запросу ключей, поэтому равномерное внимание даёт ровно
  // единицу на любой длине, а сосредоточенное — ноль. Основание логарифма при
  // такой нормировке сокращается, и это тоже стоит закрепить: иначе кто-нибудь
  // однажды «исправит» натуральный логарифм на двоичный в одном месте из двух.
  //
  // Прямой проверки у этой величины не было вовсе — только косвенная, через
  // сравнение двух прогонов в тестах вариантов.

  // Равномерное внимание по каузальной маске: запрос t видит t + 1 ключей.
  const int64_t length = 4;
  llm::Tensor uniform = llm::Tensor::zeros(llm::Shape({length, length}));
  for (int64_t query = 0; query < length; ++query) {
    const int64_t available = query + 1;
    for (int64_t key = 0; key < available; ++key) {
      uniform(query, key) = 1.0f / static_cast<float>(available);
    }
  }
  // Первая строка видит один ключ и в среднее не входит: энтропия там ноль по
  // построению, и делить было бы не на что.
  LLM_EXPECT_NEAR(llm::ops::attention_entropy(uniform, 0), 1.0, 1e-6);

  // Сосредоточенное внимание: вся масса на одном ключе.
  llm::Tensor sharp = llm::Tensor::zeros(llm::Shape({length, length}));
  for (int64_t query = 0; query < length; ++query) {
    sharp(query, 0) = 1.0f;
  }
  LLM_EXPECT_NEAR(llm::ops::attention_entropy(sharp, 0), 0.0, 1e-6);

  // Смещение позиций меняет число доступных ключей, а значит и нормировку.
  // Строка из двух равных половин при смещении 0 доступна только второму
  // запросу и даёт единицу; при смещении 2 доступны оба ключа обоим запросам.
  llm::Tensor pair = llm::Tensor::zeros(llm::Shape({2, 2}));
  pair(0, 0) = 0.5f;
  pair(0, 1) = 0.5f;
  pair(1, 0) = 0.5f;
  pair(1, 1) = 0.5f;
  LLM_EXPECT_NEAR(llm::ops::attention_entropy(pair, 2), 1.0, 1e-6);
}

LLM_TEST(Nn, EmptyTensorsDoNotDivideByZero) {
  // Число матриц считается как numel / (queries * keys), а пустым тензор
  // бывает ровно тогда, когда один из множителей нулевой. Получался не отказ с
  // сообщением, а SIGFPE. Соседняя attention_entropy эту проверку имела —
  // значит случай был продуман, но записан лишь в одном месте из пяти.
  //
  // Проверяются обе пустоты: ноль запросов и ноль ключей. Они разные: при нуле
  // запросов пуста ось, по которой идёт внешний цикл, при нуле ключей — та, по
  // которой считается маска.
  const llm::Shape shapes[2] = {llm::Shape({2, 0, 4}), llm::Shape({2, 3, 0})};
  for (int i = 0; i < 2; ++i) {
    const llm::Tensor scores = llm::Tensor::zeros(shapes[i]);
    LLM_CHECK_EQ(scores.numel(), static_cast<std::int64_t>(0));

    const llm::Tensor weights = llm::ops::masked_softmax(scores, 0.5f, 0);
    LLM_CHECK(weights.shape() == shapes[i]);

    const llm::Tensor back =
        llm::ops::masked_softmax_backward(scores, weights, 0.5f, 0);
    LLM_CHECK(back.shape() == shapes[i]);

    const llm::Tensor masked = llm::ops::causal_mask(scores, 0);
    LLM_CHECK(masked.shape() == shapes[i]);

    const llm::Tensor masked_back = llm::ops::causal_mask_backward(scores, 0);
    LLM_CHECK(masked_back.shape() == shapes[i]);

    // Здесь проверка была и раньше — пусть остаётся закреплённой.
    LLM_EXPECT_NEAR(llm::ops::attention_entropy(weights, 0), 0.0, 0.0);

    // И операции по последней оси на пустом входе.
    LLM_CHECK(llm::ops::softmax(scores).shape() == shapes[i]);
    LLM_CHECK(llm::ops::silu(scores).shape() == shapes[i]);
    LLM_CHECK(llm::ops::gelu(scores).shape() == shapes[i]);
    LLM_CHECK(llm::ops::rope(scores, 0, 10000.0f).shape() == shapes[i]);
  }
}

LLM_TEST(Nn, ElementwiseKernelsDoNotDependOnThreadCount) {
  // Прежняя проверка на независимость от числа потоков брала softmax,
  // rms_norm и softmax_backward — то есть операции, которые делятся ПО
  // СТРОКАМ. У строки границы заданы формой, и деление их не трогает.
  //
  // А silu и gelu делятся по ЭЛЕМЕНТАМ: parallel_range режет numel на куски,
  // и границы кусков зависят от числа потоков напрямую. Ядро сигмоиды обязано
  // считать хвост куска тем же кодом, что и середину, иначе результат поедет
  // от числа ядер. В комментарии к silu это написано, а проверено не было.
  //
  // Заодно закрыты остальные операции, до которых прежняя проверка не дошла:
  // обе нормировки в обратную сторону, маскированный softmax и функции потерь,
  // где сумма собирается по восьми частям.
  const llm::Tensor x = random_tensor(llm::Shape({256, 173}), 911);
  const llm::Tensor g = random_tensor(llm::Shape({256, 173}), 912);
  const llm::Tensor w = random_tensor(llm::Shape({173}), 913);
  const llm::Tensor b = random_tensor(llm::Shape({173}), 914);
  const llm::Tensor scores = random_tensor(llm::Shape({8, 64, 64}), 915);
  const llm::Tensor logits = random_tensor(llm::Shape({256, 173}), 916);
  std::vector<std::int32_t> targets(256);
  for (std::size_t i = 0; i < targets.size(); ++i) {
    targets[i] = static_cast<std::int32_t>((i * 37) % 173);
  }
  LLM_CHECK_GT(x.numel(), static_cast<std::int64_t>(1 << 14));

  llm::Tensor silu_one;
  llm::Tensor silu_back_one;
  llm::Tensor gelu_one;
  llm::Tensor gelu_back_one;
  llm::Tensor layer_one;
  llm::Tensor layer_dx_one;
  llm::Tensor layer_dw_one;
  llm::Tensor layer_db_one;
  llm::Tensor rms_dx_one;
  llm::Tensor rms_dw_one;
  llm::Tensor masked_one;
  llm::Tensor masked_back_one;
  llm::Tensor loss_one;
  llm::Tensor zloss_one;
  llm::Tensor softcap_one;
  llm::Tensor softcap_back_one;
  {
    const WidthGuard guard(1);
    silu_one = llm::ops::silu(x);
    silu_back_one = llm::ops::silu_backward(g, x);
    gelu_one = llm::ops::gelu(x);
    gelu_back_one = llm::ops::gelu_backward(g, x);
    layer_one = llm::ops::layer_norm(x, w, b, kEps);
    llm::ops::layer_norm_backward(g, x, w, kEps, &layer_dx_one, &layer_dw_one,
                                  &layer_db_one);
    llm::ops::rms_norm_backward(g, x, w, kEps, &rms_dx_one, &rms_dw_one);
    masked_one = llm::ops::masked_softmax(scores, 0.3125f, 0);
    masked_back_one =
        llm::ops::masked_softmax_backward(scores, masked_one, 0.3125f, 0);
    loss_one = llm::ops::cross_entropy(logits, targets);
    zloss_one = llm::ops::z_loss(logits);
    softcap_one = llm::ops::softcap(x, 0.3125f, 7.0f);
    softcap_back_one =
        llm::ops::softcap_backward(g, softcap_one, 0.3125f, 7.0f);
  }
  {
    const WidthGuard guard(4);
    expect_bitwise_equal("silu", silu_one, llm::ops::silu(x));
    expect_bitwise_equal("silu_backward", silu_back_one,
                         llm::ops::silu_backward(g, x));
    expect_bitwise_equal("gelu", gelu_one, llm::ops::gelu(x));
    expect_bitwise_equal("gelu_backward", gelu_back_one,
                         llm::ops::gelu_backward(g, x));
    expect_bitwise_equal("layer_norm", layer_one,
                         llm::ops::layer_norm(x, w, b, kEps));

    llm::Tensor dx;
    llm::Tensor dw;
    llm::Tensor db;
    llm::ops::layer_norm_backward(g, x, w, kEps, &dx, &dw, &db);
    expect_bitwise_equal("layer_norm_backward по входу", layer_dx_one, dx);
    expect_bitwise_equal("layer_norm_backward по весу", layer_dw_one, dw);
    expect_bitwise_equal("layer_norm_backward по сдвигу", layer_db_one, db);

    llm::Tensor rms_dx;
    llm::Tensor rms_dw;
    llm::ops::rms_norm_backward(g, x, w, kEps, &rms_dx, &rms_dw);
    expect_bitwise_equal("rms_norm_backward по входу", rms_dx_one, rms_dx);
    expect_bitwise_equal("rms_norm_backward по весу", rms_dw_one, rms_dw);

    expect_bitwise_equal("masked_softmax", masked_one,
                         llm::ops::masked_softmax(scores, 0.3125f, 0));
    expect_bitwise_equal(
        "masked_softmax_backward", masked_back_one,
        llm::ops::masked_softmax_backward(scores, masked_one, 0.3125f, 0));
    expect_bitwise_equal("cross_entropy", loss_one,
                         llm::ops::cross_entropy(logits, targets));
    expect_bitwise_equal("z_loss", zloss_one, llm::ops::z_loss(logits));
    // Ограничение логитов делится по элементам, и тангенс внутри куска
    // считается ядром сигмоиды — то есть у него ровно та же беда с границами
    // кусков, что у silu и gelu выше.
    expect_bitwise_equal("softcap", softcap_one,
                         llm::ops::softcap(x, 0.3125f, 7.0f));
    expect_bitwise_equal(
        "softcap_backward", softcap_back_one,
        llm::ops::softcap_backward(g, softcap_one, 0.3125f, 7.0f));
  }
}

LLM_TEST(Nn, SinkTakesMassAwayFromTheKeys) {
  // Эталон считается в double по независимой записи: p_j =
  // exp(l_j) / (exp(s) + sum exp(l_k)), где l — отмасштабированные оценки, а s
  // — сток. Сравнивается и каждая вероятность, и масса строки: именно масса
  // показывает, что сток попал в ЗНАМЕНАТЕЛЬ, а не просто прибавился куда-то.
  const int64_t queries = 5;
  const int64_t keys = 5;
  const llm::Tensor scores =
      random_tensor(llm::Shape({1, queries, keys}), 8801);
  const float scale = 0.5f;
  llm::Tensor sinks = llm::Tensor::zeros(llm::Shape({1}));
  sinks(0) = 0.7f;

  const llm::Tensor actual =
      llm::ops::masked_softmax(scores, scale, 0, 0, sinks);

  bool anything_taken = false;
  for (int64_t query = 0; query < queries; ++query) {
    const int64_t limit = query + 1;
    double total = std::exp(0.7);
    for (int64_t key = 0; key < limit; ++key) {
      total += std::exp(static_cast<double>(scores(0, query, key)) * scale);
    }
    double mass = 0.0;
    for (int64_t key = 0; key < limit; ++key) {
      const double expected =
          std::exp(static_cast<double>(scores(0, query, key)) * scale) / total;
      LLM_EXPECT_NEAR(actual(0, query, key), expected, 1e-6);
      mass += actual(0, query, key);
    }
    for (int64_t key = limit; key < keys; ++key) {
      LLM_CHECK_MSG(actual(0, query, key) == 0.0f,
                    "закрытая позиция " << key << " не нулевая");
    }
    // Масса строки обязана быть МЕНЬШЕ единицы — в этом весь приём.
    LLM_CHECK_MSG(mass < 0.999, "строка " << query << " в сумме дала " << mass
                                          << " — сток массы не забрал");
    if (mass < 0.9) {
      anything_taken = true;
    }
  }
  // Сторож: хотя бы у одной строки сток должен забрать заметную долю, иначе
  // проверка прошла бы и при почти нулевом его влиянии.
  LLM_CHECK_MSG(anything_taken,
                "сток нигде не забрал заметной доли — проверка вырождена");
}

LLM_TEST(Nn, SinkBelongsToItsHeadNotToItsBatchElement) {
  // Ось матриц — это (батч, головы), поэтому голова матрицы m равна
  // m % heads. Перепутать с m / heads значит выдать головам чужие стоки:
  // ничего не упадёт, а модель будет считать не то.
  //
  // Устройство проверки: два элемента батча по три головы, оценки у ВСЕХ
  // шести матриц одинаковые, а стоки у голов разные. Тогда масса строки
  // зависит только от головы, и матрицы обязаны разбиться на пары
  // (0, 3), (1, 4), (2, 5). При делении вместо остатка парами оказались бы
  // (0, 1, 2) и (3, 4, 5).
  const int64_t heads = 3;
  const int64_t queries = 4;
  const int64_t keys = 4;
  llm::Tensor scores =
      llm::Tensor::zeros(llm::Shape({2 * heads, queries, keys}));
  const llm::Tensor pattern = random_tensor(llm::Shape({queries, keys}), 8802);
  for (int64_t matrix = 0; matrix < 2 * heads; ++matrix) {
    for (int64_t query = 0; query < queries; ++query) {
      for (int64_t key = 0; key < keys; ++key) {
        scores(matrix, query, key) = pattern(query, key);
      }
    }
  }
  llm::Tensor sinks = llm::Tensor::zeros(llm::Shape({heads}));
  sinks(0) = -3.0f;  // почти не забирает
  sinks(1) = 0.0f;
  sinks(2) = 3.0f;  // забирает почти всё

  const llm::Tensor out = llm::ops::masked_softmax(scores, 1.0f, 0, 0, sinks);

  const auto row_mass = [&](int64_t matrix, int64_t query) {
    double mass = 0.0;
    for (int64_t key = 0; key < keys; ++key) {
      mass += out(matrix, query, key);
    }
    return mass;
  };
  for (int64_t query = 1; query < queries; ++query) {
    for (int64_t head = 0; head < heads; ++head) {
      LLM_EXPECT_NEAR(row_mass(head, query), row_mass(heads + head, query),
                      1e-6);
    }
    // И сторож: массы у разных голов обязаны РАЗЛИЧАТЬСЯ, иначе равенство
    // выше выполнялось бы при любой раскладке.
    LLM_CHECK_MSG(row_mass(0, query) - row_mass(2, query) > 0.3,
                  "массы голов 0 и 2 на строке "
                      << query << " почти совпали (" << row_mass(0, query)
                      << " и " << row_mass(2, query)
                      << ") — проверка не различает раскладки");
  }
}

LLM_TEST(Nn, AbsentSinkChangesNothingBitForBit) {
  // Договор: пустой тензор стоков обязан давать РОВНО прежние числа. Иначе
  // появление признака переписало бы все прежние прогоны, и сравнивать их
  // между собой стало бы нельзя. Слагаемое стока — точный нуль, и сумма в
  // double от него не меняется; проверяется это побитово, а не по близости.
  const llm::Tensor scores = random_tensor(llm::Shape({4, 16, 16}), 8803);
  const llm::Tensor without = llm::ops::masked_softmax(scores, 0.3125f, 0, 3);
  const llm::Tensor empty_sinks =
      llm::ops::masked_softmax(scores, 0.3125f, 0, 3, llm::Tensor());
  expect_bitwise_equal("пустой сток", without, empty_sinks);

  // И сторож непустоты: непустой сток числа менять ОБЯЗАН.
  llm::Tensor sinks = llm::Tensor::zeros(llm::Shape({4}));
  for (int64_t head = 0; head < 4; ++head) {
    sinks(head) = 0.5f;
  }
  const llm::Tensor with =
      llm::ops::masked_softmax(scores, 0.3125f, 0, 3, sinks);
  bool differs = false;
  for (int64_t i = 0; i < with.numel(); ++i) {
    if (with.data()[i] != without.data()[i]) {
      differs = true;
    }
  }
  LLM_CHECK_MSG(differs, "сток ничего не изменил — сравнивать нечего");
}

LLM_TEST(Nn, SinkGradientDoesNotDependOnThreadCount) {
  // Градиент стока — редукция ПО матрицам, а работа делится тоже по матрицам.
  // Складывать в общий накопитель значило бы зависимость порядка сложений от
  // числа потоков; здесь проверяется, что этого не произошло.
  const llm::Tensor scores = random_tensor(llm::Shape({64, 32, 32}), 8804);
  const llm::Tensor grad = random_tensor(llm::Shape({64, 32, 32}), 8805);
  llm::Tensor sinks = llm::Tensor::zeros(llm::Shape({8}));
  for (int64_t head = 0; head < 8; ++head) {
    sinks(head) = 0.1f * static_cast<float>(head) - 0.3f;
  }
  const llm::Tensor out = llm::ops::masked_softmax(scores, 0.25f, 0, 0, sinks);

  llm::Tensor one_thread;
  llm::Tensor dx_one;
  {
    const WidthGuard guard(1);
    dx_one =
        llm::ops::masked_softmax_backward(grad, out, 0.25f, 0, 8, &one_thread);
  }
  {
    const WidthGuard guard(4);
    llm::Tensor many;
    const llm::Tensor dx_many =
        llm::ops::masked_softmax_backward(grad, out, 0.25f, 0, 8, &many);
    expect_bitwise_equal("градиент стоков", one_thread, many);
    expect_bitwise_equal("градиент оценок при стоках", dx_one, dx_many);
  }
  bool anything_nonzero = false;
  for (int64_t head = 0; head < 8; ++head) {
    if (one_thread.data()[head] != 0.0f) {
      anything_nonzero = true;
    }
  }
  LLM_CHECK_MSG(anything_nonzero,
                "градиент стоков нулевой — сравнивать нечего");
}

LLM_TEST(Nn, GradMaskedSoftmaxWithSinks) {
  // Численная проверка обоих градиентов сразу: и по оценкам, и по стокам.
  // Градиент по стоку считается из одного только выхода, и численная проверка
  // — единственный способ увидеть, что выражение для него верное.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::masked_softmax(v[0], 0.5f, 0, 0, v[1]),
                        8806);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 4, 4}), 8807),
                                    random_tensor(llm::Shape({3}), 8808)}));
}

LLM_TEST(Nn, SoftcapIsTheFormulaItClaims) {
  // Эталон считается в double по независимой записи формулы: сначала масштаб,
  // потом деление на предел, потом тангенс, потом умножение назад. Проверяется
  // именно порядок множителей — забыть масштаб или разделить вместо умножения
  // здесь единственный способ увидеть.
  //
  // Порог снят, а не оценён: наибольшее расхождение при cap = 50 вышло
  // 8.9e-06, при cap = 3 — на порядок меньше. Берётся вдвое, то есть
  // 2e-05: он складывается из абсолютной погрешности тангенса (1.8e-07,
  // см. test_fast_exp) и множителя cap.
  const llm::Tensor x = random_tensor(llm::Shape({7, 29}), 7701);
  const float scales[] = {1.0f, 0.125f, 3.0f};
  const float caps[] = {50.0f, 30.0f, 3.0f, 0.25f};
  for (int s = 0; s < 3; ++s) {
    for (int c = 0; c < 4; ++c) {
      const llm::Tensor y = llm::ops::softcap(x, scales[s], caps[c]);
      bool anything_nonzero = false;
      for (std::int64_t i = 0; i < x.numel(); ++i) {
        const double raw = static_cast<double>(x.data()[i]) * scales[s];
        const double expected =
            caps[c] * std::tanh(raw / static_cast<double>(caps[c]));
        LLM_CHECK_MSG(std::fabs(y.data()[i] - expected) < 2e-5,
                      "масштаб " << scales[s] << ", предел " << caps[c]
                                 << ": вышло " << y.data()[i] << ", ожидалось "
                                 << expected);
        if (std::fabs(y.data()[i]) > 1e-6f) {
          anything_nonzero = true;
        }
      }
      LLM_CHECK_MSG(anything_nonzero, "выход нулевой — сравнивать нечего");
    }
  }
}

LLM_TEST(Nn, SoftcapNeverLetsALogitPastTheLimit) {
  // Смысл приёма в том, что за предел логит не выходит НИКОГДА, каким бы он ни
  // пришёл. Это свойство и проверяется — на величинах, которые без предела
  // уронили бы softmax в насыщение.
  llm::Tensor huge = llm::Tensor::zeros(llm::Shape({5, 8}));
  const float values[] = {0.0f, 1.0f, -1.0f, 1e3f, -1e3f, 1e8f, -1e8f, 3.4e38f};
  for (std::int64_t row = 0; row < 5; ++row) {
    for (std::int64_t i = 0; i < 8; ++i) {
      huge(row, i) = values[i] * static_cast<float>(row + 1);
    }
  }
  const float cap = 50.0f;
  const llm::Tensor y = llm::ops::softcap(huge, 1.0f, cap);
  bool anything_saturated = false;
  for (std::int64_t i = 0; i < y.numel(); ++i) {
    LLM_CHECK_MSG(
        std::fabs(y.data()[i]) <= cap,
        "логит " << huge.data()[i] << " вышел за предел: " << y.data()[i]);
    LLM_CHECK_MSG(y.data()[i] == y.data()[i],
                  "логит " << huge.data()[i] << " дал NaN");
    if (std::fabs(y.data()[i]) == cap) {
      anything_saturated = true;
    }
  }
  // Сторож непустоты: если ни один логит не дошёл до предела, проверка
  // «не больше предела» прошла бы и у тождественного преобразования.
  LLM_CHECK_MSG(anything_saturated,
                "ни один логит не дошёл до предела — проверять нечего");

  // Малые логиты предел почти не трогает: при x / cap порядка 1e-3 тангенс
  // отличается от аргумента на куб, то есть на 1e-9 относительно.
  llm::Tensor small = llm::Tensor::zeros(llm::Shape({4}));
  for (std::int64_t i = 0; i < 4; ++i) {
    small(i) = 0.01f * static_cast<float>(i + 1);
  }
  const llm::Tensor kept = llm::ops::softcap(small, 1.0f, cap);
  for (std::int64_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(kept.data()[i], small.data()[i], 1e-5);
  }
}

LLM_TEST(Nn, GradSoftcap) {
  // Градиент считается по ВЫХОДУ: производная равна (1 - (y / cap)^2) * scale.
  // Численная проверка идёт по входу, то есть сверяет и это выражение, и то,
  // что в него подставлен именно выход, а не вход.
  //
  // Предел взят малым нарочно: при большом пределе ограничение почти
  // тождественно, и неверная производная прошла бы проверку.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::softcap(v[0], 0.75f, 0.5f), 7702);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 7703)}));
}

LLM_TEST(Nn, GradLayerNormOnARowLongerThanTheAccumulators) {
  // Градиент LayerNorm проверяется численно в Variants.GradLayerNorm, но там
  // строка шириной 6 — короче восьми накопителей. Значит основной цикл
  // накопления в layer_norm_backward не выполняется НИ РАЗУ: условие
  // i + 8 <= width ложно сразу, и вся работа достаётся хвостовому циклу.
  //
  // Здесь ширина 19: основной цикл проходит дважды, хвост добирает три
  // элемента. Ошибка в раскладке по накопителям видна только так.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::layer_norm(v[0], v[1], v[2], kEps), 84);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({2, 19}), 85),
                                    random_tensor(llm::Shape({19}), 86),
                                    random_tensor(llm::Shape({19}), 87)}));
}

LLM_TEST(Nn, GradRmsNormOnARowLongerThanTheAccumulators) {
  // То же у RMSNorm: Nn.GradRmsNorm берёт ширину 6, и row_dot3 с
  // row_sum_squares там тоже идут одним хвостом. Ширина 19 включает основной
  // цикл.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::rms_norm(v[0], v[1], kEps), 88);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({2, 19}), 89),
                                    random_tensor(llm::Shape({19}), 90)}));
}

LLM_TEST(Nn, GradMaskedSoftmaxFusedPath) {
  // Слитый masked_softmax — то, что стоит в модели (см. nn/model.cpp), — не
  // проверялся численно ни разу. Проверялась раздельная цепочка causal_mask +
  // softmax и то, что слитая совпадает с ней побитово на уровне ops. Этого
  // почти достаточно, но обёртка автограда остаётся непроверенной: она
  // протаскивает масштаб и смещение запроса, и перепутанный аргумент здесь не
  // поймало бы ничто.
  //
  // Ширина 9 — больше восьми накопителей, чтобы основной цикл row_dot в
  // обратном проходе выполнялся, а не только хвост.
  const float scale = 0.3125f;
  const auto fn = [scale](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::masked_softmax(v[0], scale, 0), 91);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({2, 9, 9}), 92)}));
}

LLM_TEST(Nn, GradSoftmaxAndCrossEntropyOnLongerRows) {
  // У обоих обратный проход опирается на row_dot и row_sum, а прежние
  // проверки брали ширину 5 — меньше восьми накопителей, то есть основной
  // цикл там не выполнялся вовсе. Разница видна: та же поломка в основном
  // цикле LayerNorm прошла мимо проверки шириной 6 и была поймана только
  // шириной 19.
  {
    const auto fn = [](const std::vector<Var>& v) {
      return weighted_sum(llm::autograd::softmax(v[0]), 93);
    };
    LLM_EXPECT_GRADCHECK(
        fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 19}), 94)}));
  }
  {
    const std::vector<std::int32_t> targets = {11, 3, 17, 0};
    const auto fn = [&targets](const std::vector<Var>& v) {
      return llm::autograd::cross_entropy(v[0], targets);
    };
    LLM_EXPECT_GRADCHECK(
        fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({4, 19}), 95)}));
  }
}

LLM_TEST(Nn, SlidingWindowOpensExactlyTheLastWindowPositions) {
  // Граница окна. Их правило: ключ k виден при k > q - window и k <= q
  // (masking_utils.py:96 и 77), то есть открыто ровно window позиций, считая
  // себя. Ошибка на единицу здесь не падает и не выглядит странно — модель
  // смотрит чуть дальше или чуть ближе, чем обучена, — поэтому границы
  // выписаны руками, а не взяты из того же выражения, что в коде.
  const int64_t keys = 9;
  const llm::Tensor scores =
      llm::Tensor::full(llm::Shape({1, keys, keys}), 1.0f);

  const int64_t windows[] = {1, 2, 3, 9, 20};
  for (std::size_t w = 0; w < sizeof(windows) / sizeof(windows[0]); ++w) {
    const int64_t window = windows[w];
    const llm::Tensor masked = llm::ops::causal_mask(scores, 0, window);
    for (int64_t query = 0; query < keys; ++query) {
      for (int64_t key = 0; key < keys; ++key) {
        const bool expected = key <= query && key > query - window;
        const bool open = masked(0, query, key) == 1.0f;
        LLM_CHECK_MSG(open == expected,
                      "окно " << window << ": запрос " << query << ", ключ "
                              << key << " " << (open ? "открыт" : "закрыт")
                              << ", а должен быть "
                              << (expected ? "открыт" : "закрыт"));
      }
    }
  }

  // Со сдвигом запросов — так бывает при генерации с кэшем, когда запрос один,
  // а ключей уже много. Номер позиции запроса здесь query + offset.
  const int64_t offset = 5;
  const llm::Tensor one = llm::Tensor::full(llm::Shape({1, 1, keys}), 1.0f);
  const llm::Tensor shifted = llm::ops::causal_mask(one, offset, 3);
  for (int64_t key = 0; key < keys; ++key) {
    const bool expected = key <= offset && key > offset - 3;
    LLM_CHECK_MSG((shifted(0, 0, key) == 1.0f) == expected,
                  "со сдвигом " << offset << " ключ " << key << " не на месте");
  }

  // Ноль — вся история, и это отличается от окна во всю длину только тем, что
  // не зависит от длины.
  const llm::Tensor unlimited = llm::ops::causal_mask(scores, 0, 0);
  const llm::Tensor wide = llm::ops::causal_mask(scores, 0, keys);
  for (int64_t query = 0; query < keys; ++query) {
    for (int64_t key = 0; key < keys; ++key) {
      LLM_CHECK(unlimited(0, query, key) == wide(0, query, key));
    }
  }
}

LLM_TEST(Nn, MaskedSoftmaxWithWindowMatchesTheSeparateChainBitwise) {
  // Тот же договор, что и без окна: слитая цепочка обязана совпадать с
  // раздельной ПОБИТОВО. С окном это не даётся само — у слитой строка теперь
  // начинается не с нуля, а row_sum раскладывает элемент i в накопитель
  // i % kRowParts. Сложи она укороченную строку со сдвинутого указателя —
  // раскладка поменялась бы, а с ней последний разряд. Поэтому голова строки
  // зануляется, и сумма идёт с нуля; проверка здесь именно об этом.
  const float scale = 0.3125f;
  const int64_t windows[] = {1, 2, 5, 13};
  for (std::size_t w = 0; w < sizeof(windows) / sizeof(windows[0]); ++w) {
    const int64_t window = windows[w];
    // Формы согласованы со сдвигом: при offset запросу с номером q
    // соответствует позиция q + offset, и ключей обязано быть не меньше. Иначе
    // получилась бы строка без единого видимого ключа — случай, на который
    // побитового договора нет (разбор в ops/nn.h), и тест проверял бы не то.
    for (int64_t offset = 0; offset <= 3; ++offset) {
      const llm::Tensor scores = random_tensor(llm::Shape({2, 9, 13}), 907);
      const llm::Tensor separate = llm::ops::softmax(llm::ops::causal_mask(
          llm::ops::mul_scalar(scores, scale), offset, window));
      const llm::Tensor fused =
          llm::ops::masked_softmax(scores, scale, offset, window);
      expect_bitwise_equal("masked_softmax с окном", separate, fused);

      // Обратный проход окна не получает вовсе: на закрытых им позициях выход
      // нулевой, а производная softmax пропорциональна выходу. Сверка с
      // раздельной цепочкой — проверка именно этого рассуждения.
      const llm::Tensor grad = random_tensor(llm::Shape({2, 9, 13}), 908);
      const llm::Tensor separate_back = llm::ops::mul_scalar(
          llm::ops::causal_mask_backward(
              llm::ops::softmax_backward(grad, separate), offset, window),
          scale);
      const llm::Tensor fused_back =
          llm::ops::masked_softmax_backward(grad, fused, scale, offset);
      expect_bitwise_equal("masked_softmax_backward с окном", separate_back,
                           fused_back);
    }
  }
}

LLM_TEST(Nn, GradMaskedSoftmaxWithWindow) {
  // Численная проверка обратного прохода с окном. Нужна отдельно от побитовой
  // сверки выше: та сравнивает два наших пути между собой, и общая ошибка в
  // обоих сократилась бы.
  const auto fn = [](const std::vector<llm::autograd::Var>& v) {
    return llm::testing::weighted_sum(
        llm::autograd::masked_softmax(v[0], 0.5f, 0, 3), 909);
  };
  LLM_EXPECT_GRADCHECK(fn, std::vector<llm::Tensor>({random_tensor(
                               llm::Shape({2, 7, 7}), 910, -1.0f, 1.0f)}));
}

LLM_TEST(Nn, WindowBeyondTheKeysDoesNotWritePastTheRow) {
  // Окно может уехать целиком за пределы имеющихся ключей — так бывает, если
  // звать эти функции со сдвигом, которого в модели не бывает. Тогда видимых
  // позиций в строке нет ни одной.
  //
  // Проверка здесь не только про значения, но и про границы. Первая версия
  // границы окна не обрезалась по длине строки, и зануление головы писало ЗА
  // её пределы: у последней строки — за конец ВЫХОДНОГО тензора.
  //
  // Поймалось это сверкой значений с раздельной цепочкой, а подтвердилось
  // санитайзером: с убранной обрезкой он показывает heap-buffer-overflow на
  // том самом зануляющем цикле. То есть настоящий сторож здесь — сборка с
  // санитайзером, и держится проверка на том, что этот тест в ней прогоняется.
  // Сверять соседнюю память в самом тесте нечем: писать некуда, кроме
  // выходного тензора, который функция создаёт сама.
  const int64_t keys = 6;
  const int64_t queries = 4;
  llm::Tensor scores = llm::Tensor::full(llm::Shape({queries, keys}), 1.0f);

  // Сдвиг 20 при шести ключах и окне 2: видимых ключей нет ни у одного
  // запроса, потому что окно открывает позиции 19 и 20, а ключей всего шесть.
  const llm::Tensor out = llm::ops::masked_softmax(scores, 0.5f, 20, 2);
  LLM_CHECK(out.shape() == scores.shape());
  for (int64_t query = 0; query < queries; ++query) {
    for (int64_t key = 0; key < keys; ++key) {
      LLM_CHECK_MSG(out(query, key) == 0.0f, "строка без видимых ключей дала "
                                                 << out(query, key)
                                                 << " вместо нуля");
    }
  }

  // И то же через раздельную цепочку: она на такой строке даёт NaN, а не нули,
  // и это названное исключение из побитового договора (разбор в ops/nn.h). Тест
  // закрепляет именно расхождение, чтобы оно не выглядело однажды как ошибка.
  const llm::Tensor separate = llm::ops::softmax(
      llm::ops::causal_mask(llm::ops::mul_scalar(scores, 0.5f), 20, 2));
  bool any_nan = false;
  for (int64_t query = 0; query < queries; ++query) {
    for (int64_t key = 0; key < keys; ++key) {
      if (std::isnan(separate(query, key))) {
        any_nan = true;
      }
    }
  }
  LLM_CHECK_MSG(any_nan,
                "раздельная цепочка на строке без видимых ключей дала не NaN "
                "— значит исключение в ops/nn.h описано неверно");
}

// --- Растяжение позиций ---
//
// Ожидаемые числа посчитаны НЕЗАВИСИМО: их код расшифрован второй раз на
// python, по тем же строкам modeling_rope_utils.py, и числа ниже — его вывод.
// Сверка двух расшифровок ловит именно то, что здесь опасно: перепутанную
// границу, потерянное деление, не тот знак в пандусе. Размеры выбраны так,
// чтобы ожидаемое было круглым и читаемым: theta 10000 и восемь
// поворачиваемых координат дают частоты 1, 0.1, 0.01, 0.001.

LLM_TEST(Nn, RopeFrequenciesWithoutStretchRepeatTheLadder) {
  llm::ops::RopeStretch none;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 8, none);
  LLM_CHECK_EQ(table.size(), static_cast<std::size_t>(4));
  const double want[4] = {1.0, 0.1, 0.01, 0.001};
  for (std::size_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(table[i], want[i], 1e-12);
  }
  LLM_EXPECT_NEAR(llm::ops::rope_magnitude(none), 1.0, 1e-12);
}

LLM_TEST(Nn, RopeWithTableRepeatsTheKernelBitForBit) {
  // Таблица без растяжения обязана давать ПОБАЙТОВО то же, что ядро считает
  // само. Это и есть обещание, что появление растяжения не изменило ни одной
  // обученной модели: на пути без растяжения таблица не передаётся вовсе, но
  // если бы передалась — результат тот же.
  const llm::Tensor input = random_tensor(llm::Shape({2, 5, 8}), 7788);
  llm::ops::RopeStretch none;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 8, none);

  const llm::Tensor computed = llm::ops::rope(input, 3, 10000.0f, 0);
  const llm::Tensor tabled =
      llm::ops::rope(input, 3, 10000.0f, 0, llm::make_span(table), 1.0f);
  LLM_CHECK_EQ(computed.numel(), tabled.numel());
  bool any_nonzero = false;
  for (int64_t i = 0; i < computed.numel(); ++i) {
    any_nonzero = any_nonzero || computed.data()[i] != 0.0f;
    LLM_CHECK_MSG(computed.data()[i] == tabled.data()[i],
                  "элемент " << i << " разошёлся: " << computed.data()[i]
                             << " против " << tabled.data()[i]);
  }
  LLM_CHECK_MSG(any_nonzero, "сравнивались нули: проверка пуста");
}

LLM_TEST(Nn, RopeLinearStretchDividesEveryFrequency) {
  llm::ops::RopeStretch linear;
  linear.kind = llm::ops::RopeScaling::kLinear;
  linear.factor = 4.0f;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 8, linear);
  // Все четыре частоты поделены на четыре — без исключений, в этом и грубость
  // приёма.
  const double want[4] = {0.25, 0.025, 0.0025, 0.00025};
  for (std::size_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(table[i], want[i], 1e-12);
  }
  // Множителя у линейного растяжения нет.
  LLM_EXPECT_NEAR(llm::ops::rope_magnitude(linear), 1.0, 1e-12);
}

LLM_TEST(Nn, RopeYarnLeavesFastPairsAloneAndRampsTheRest) {
  // Главное свойство YaRN, и именно оно отличает его от линейного растяжения:
  // быстрые пары остаются как были, медленные делятся на factor, между ними
  // линейный переход. При этих размерах границы перехода выходят 1 и 3, то
  // есть пара 0 и пара 1 не меняются вовсе, пара 2 оказывается ровно
  // посередине, пара 3 поделена целиком.
  llm::ops::RopeStretch yarn;
  yarn.kind = llm::ops::RopeScaling::kYarn;
  yarn.factor = 4.0f;
  yarn.original_max_position = 2048;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 8, yarn);
  const double want[4] = {1.0, 0.1, 0.00625, 0.00025};
  for (std::size_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(table[i], want[i], 1e-12);
  }
  // Пара 2 — половина между 0.01 и 0.0025, и это видно прямо в числе:
  // 0.5 * 0.01 + 0.5 * 0.0025 = 0.00625.
  LLM_EXPECT_NEAR(table[2], 0.5 * 0.01 + 0.5 * 0.0025, 1e-12);
  // Множитель YaRN: 0.1 * ln(4) + 1.
  LLM_EXPECT_NEAR(llm::ops::rope_magnitude(yarn), 1.138629436, 1e-7);

  // При factor <= 1 множителя нет: так в их формуле.
  llm::ops::RopeStretch narrow = yarn;
  narrow.factor = 1.0f;
  LLM_EXPECT_NEAR(llm::ops::rope_magnitude(narrow), 1.0, 1e-12);

  // Заданный в файле множитель главнее выведенного.
  llm::ops::RopeStretch explicit_factor = yarn;
  explicit_factor.attention_factor = 1.5f;
  LLM_EXPECT_NEAR(llm::ops::rope_magnitude(explicit_factor), 1.5, 1e-12);
}

LLM_TEST(Nn, RopeYarnClampsTheUpperBoundByCoordinateNotByPair) {
  // Верхняя граница перехода обрезается по rotated - 1, а не по числу пар, и
  // это их выбор, выглядящий как путаница между номером координаты и номером
  // пары (modeling_rope_utils.py:422, min(high, dim - 1)).
  //
  // Проверка нужна отдельная, потому что на предыдущем наборе чисел две
  // обрезки неразличимы: там граница выходила ровно 3, а это и rotated - 1 за
  // вычетом лишнего, и число пар минус один. Здесь обученное окно 131072 —
  // настоящее длинное окно, — и граница выходит 5, то есть БОЛЬШЕ числа пар
  // минус один. Обрежь по парам, и четвёртая частота вышла бы 0.00025 вместо
  // 0.00075: ровно эту разницу и ловит проверка.
  llm::ops::RopeStretch yarn;
  yarn.kind = llm::ops::RopeScaling::kYarn;
  yarn.factor = 4.0f;
  yarn.original_max_position = 131072;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 8, yarn);
  const double want[4] = {1.0, 0.1, 0.01, 0.00075};
  for (std::size_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(table[i], want[i], 1e-12);
  }
  // Сторож: это НЕ то, что вышло бы при обрезке по числу пар.
  LLM_CHECK_MSG(std::fabs(table[3] - 0.00025) > 1e-9,
                "четвёртая частота совпала с обрезкой по парам — проверка "
                "ничего не различает");
}

LLM_TEST(Nn, RopeLlama3SmoothsByWavelength) {
  // У llama3 переход считается по ДЛИНЕ ВОЛНЫ пары, а не по её номеру.
  // При обученном окне 8192 и границах 1 и 4 длины волн выходят 8192 и 2048:
  // первые три пары быстрее второй границы и остаются как есть, а четвёртая
  // попадает в переход.
  llm::ops::RopeStretch llama;
  llama.kind = llm::ops::RopeScaling::kLlama3;
  llama.factor = 8.0f;
  llama.low_freq_factor = 1.0f;
  llama.high_freq_factor = 4.0f;
  llama.original_max_position = 8192;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 8, llama);
  const double want[4] = {1.0, 0.1, 0.01, 0.000213607544};
  for (std::size_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(table[i], want[i], 1e-9);
  }
  // Сторож непустоты: четвёртая пара действительно изменилась, а не совпала с
  // исходной частотой случайно.
  LLM_CHECK_MSG(table[3] < 0.001 * 0.9,
                "четвёртая пара не изменилась: " << table[3]);
  LLM_EXPECT_NEAR(llm::ops::rope_magnitude(llama), 1.0, 1e-12);
}

LLM_TEST(Nn, RopeMagnitudeScalesTheRotatedPartOnly) {
  // Множитель умножает повёрнутую часть и НЕ умножает хвост. При частичном
  // повороте это различимо, и перепутать легко: свернуть множитель в масштаб
  // внимания было бы тем же самым только при полном повороте.
  const llm::Tensor input = llm::Tensor::full(llm::Shape({1, 1, 6}), 1.0f);
  llm::ops::RopeStretch none;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 4, none);
  const llm::Tensor plain =
      llm::ops::rope(input, 1, 10000.0f, 4, llm::make_span(table), 1.0f);
  const llm::Tensor scaled =
      llm::ops::rope(input, 1, 10000.0f, 4, llm::make_span(table), 2.0f);

  for (int64_t i = 0; i < 4; ++i) {
    LLM_EXPECT_NEAR(scaled.data()[i], 2.0 * plain.data()[i], 1e-6);
  }
  // Хвост — без множителя, и он равен входу.
  for (int64_t i = 4; i < 6; ++i) {
    LLM_EXPECT_NEAR(scaled.data()[i], 1.0, 1e-6);
    LLM_EXPECT_NEAR(plain.data()[i], 1.0, 1e-6);
  }
}

LLM_TEST(Nn, RopeBackwardKeepsTheMagnitudeNotItsInverse) {
  // Обратный проход — транспонированное преобразование, а не обратное. У
  // поворота с множителем m транспонированное есть m * R^T, то есть множитель
  // ТОТ ЖЕ. Проверяется прямо: применить вперёд с множителем, потом назад с
  // ним же — выйдет исходное, умноженное на m^2, потому что R^T R = I.
  const llm::Tensor input = random_tensor(llm::Shape({1, 3, 4}), 4242);
  llm::ops::RopeStretch none;
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 4, none);
  const llm::Tensor forward =
      llm::ops::rope(input, 2, 10000.0f, 0, llm::make_span(table), 2.0f);
  const llm::Tensor back = llm::ops::rope_backward(forward, 2, 10000.0f, 0,
                                                   llm::make_span(table), 2.0f);
  for (int64_t i = 0; i < input.numel(); ++i) {
    LLM_EXPECT_NEAR(back.data()[i], 4.0 * input.data()[i], 1e-4);
  }
}

LLM_TEST(Nn, RopeFrequenciesRefuseWhatTheyCannotCompute) {
  llm::ops::RopeStretch yarn;
  yarn.kind = llm::ops::RopeScaling::kYarn;
  // Множитель не задан.
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 8, yarn));
  yarn.factor = 4.0f;
  // Обученное окно не задано, а от него зависит вся лестница.
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 8, yarn));

  llm::ops::RopeStretch llama;
  llama.kind = llm::ops::RopeScaling::kLlama3;
  llama.factor = 8.0f;
  llama.original_max_position = 8192;
  // Границы перехода не заданы.
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 8, llama));
  llama.low_freq_factor = 4.0f;
  llama.high_freq_factor = 4.0f;
  // Совпавшие границы делили бы на нуль.
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 8, llama));

  // Нечётное и нулевое число поворачиваемых координат.
  llm::ops::RopeStretch none;
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 7, none));
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 0, none));

  // И таблица не того размера — отказ в ядре.
  const llm::Tensor input = llm::Tensor::zeros(llm::Shape({1, 2, 8}));
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 4, none);
  LLM_EXPECT_THROWS(
      llm::ops::rope(input, 0, 10000.0f, 0, llm::make_span(table), 1.0f));
}
