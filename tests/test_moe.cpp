// Разреженный FFN: выбор строк, обратное рассеивание, роутер и эксперты.
//
// Проверки выстроены от примитивов к слою. Примитивы здесь важнее, чем
// кажется: именно они задают ПОРЯДОК суммирования вкладов экспертов, а
// сложение float не ассоциативно, и порядок, зависящий от того, как роутер
// разложил токены, тихо сделал бы результат невоспроизводимым.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "autograd/ops.h"
#include "data/dataset.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "ops/embedding.h"
#include "ops/top_k.h"
#include "testing.h"
#include "train/trainer.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;
using llm::testing::weighted_sum;

}  // namespace

LLM_TEST(Moe, TakeRowsSelectsRowsInTheOrderAsked) {
  // Ожидаемое выписано руками, а не получено той же операцией: иначе проверка
  // сравнивала бы реализацию с собой.
  const llm::Tensor input =
      llm::Tensor::from_values(llm::Shape({4, 2}), {1, 2, 3, 4, 5, 6, 7, 8});
  const Var out = llm::autograd::take_rows(Var::constant(input), {3, 0, 3, 1});

  LLM_CHECK(out.shape() == llm::Shape({4, 2}));
  const float want[8] = {7, 8, 1, 2, 7, 8, 3, 4};
  for (int64_t i = 0; i < 8; ++i) {
    LLM_EXPECT_NEAR(out.value().data()[i], want[i], 1e-6);
  }
}

LLM_TEST(Moe, TakeRowsRejectsRowOutsideTheInput) {
  const Var input = Var::constant(llm::Tensor::zeros(llm::Shape({3, 2})));
  LLM_EXPECT_THROWS(llm::autograd::take_rows(input, {3}));
  LLM_EXPECT_THROWS(llm::autograd::take_rows(input, {-1}));
  // Ранг отличный от двух: ширина строки была бы не определена.
  const Var cube = Var::constant(llm::Tensor::zeros(llm::Shape({2, 3, 2})));
  LLM_EXPECT_THROWS(llm::autograd::take_rows(cube, {0}));
}

LLM_TEST(Moe, TakeRowsGradientSumsOverEveryUseOfARow) {
  // Строка 1 выбрана дважды — ей достаётся сумма двух вкладов; строка 2 не
  // выбрана вовсе и обязана остаться нулевой.
  Var input = Var::leaf(llm::Tensor::zeros(llm::Shape({3, 2})), true);
  llm::autograd::sum_all(llm::autograd::take_rows(input, {1, 0, 1})).backward();

  LLM_EXPECT_NEAR(input.grad()(0, 0), 1.0, 1e-6);
  LLM_EXPECT_NEAR(input.grad()(1, 0), 2.0, 1e-6);
  LLM_EXPECT_NEAR(input.grad()(2, 0), 0.0, 1e-6);
}

LLM_TEST(Moe, CombineRowsScattersEveryPartIntoItsRows) {
  const Var first =
      Var::constant(llm::Tensor::from_values(llm::Shape({2, 2}), {1, 2, 3, 4}));
  const Var second = Var::constant(
      llm::Tensor::from_values(llm::Shape({2, 2}), {10, 20, 30, 40}));
  // Строка 0 получает вклад обеих частей, строка 2 — только второй, строка 1 —
  // ничей и обязана остаться нулевой.
  const Var out =
      llm::autograd::combine_rows({first, second}, {{0, 2}, {2, 0}}, 3);

  LLM_CHECK(out.shape() == llm::Shape({3, 2}));
  const float want[6] = {1 + 30, 2 + 40, 0, 0, 3 + 10, 4 + 20};
  for (int64_t i = 0; i < 6; ++i) {
    LLM_EXPECT_NEAR(out.value().data()[i], want[i], 1e-6);
  }
}

LLM_TEST(Moe, CombineRowsAddsPartsInTheOrderGiven) {
  // Порядок сложения виден только на числах, где он меняет результат.
  // 1e8 + 1 в float равно 1e8: единица младше последнего разряда. Поэтому
  // (1 + 1e8) - 1e8 даёт нуль, а при обратном порядке (-1e8 + 1e8) + 1 дало бы
  // единицу. Ожидаемое здесь — именно нуль, то есть порядок частей.
  const Var one =
      Var::constant(llm::Tensor::from_values(llm::Shape({1, 1}), {1.0f}));
  const Var big =
      Var::constant(llm::Tensor::from_values(llm::Shape({1, 1}), {1e8f}));
  const Var minus =
      Var::constant(llm::Tensor::from_values(llm::Shape({1, 1}), {-1e8f}));

  const Var ordered =
      llm::autograd::combine_rows({one, big, minus}, {{0}, {0}, {0}}, 1);
  LLM_CHECK_MSG(
      ordered.value().data()[0] == 0.0f,
      "порядок сложения частей не тот: получено " << ordered.value().data()[0]);

  // Сторож непустоты проверки: при обратном порядке результат ДРУГОЙ, то есть
  // числа выбраны так, что порядок вообще различим.
  const Var reversed =
      llm::autograd::combine_rows({minus, big, one}, {{0}, {0}, {0}}, 1);
  LLM_CHECK_MSG(reversed.value().data()[0] == 1.0f,
                "числа выбраны неудачно: порядок не влияет на результат");
}

LLM_TEST(Moe, CombineRowsRejectsPartsThatDoNotFit) {
  const Var part =
      Var::constant(llm::Tensor::from_values(llm::Shape({2, 2}), {1, 2, 3, 4}));
  const Var narrow =
      Var::constant(llm::Tensor::from_values(llm::Shape({2, 1}), {1, 2}));
  // Индексов меньше, чем строк в части.
  LLM_EXPECT_THROWS(llm::autograd::combine_rows({part}, {{0}}, 2));
  // Строка за пределами результата.
  LLM_EXPECT_THROWS(llm::autograd::combine_rows({part}, {{0, 2}}, 2));
  // Части разной ширины: складывать их в один тензор нельзя.
  LLM_EXPECT_THROWS(
      llm::autograd::combine_rows({part, narrow}, {{0, 1}, {0, 1}}, 2));
  // Списков индексов меньше, чем частей.
  LLM_EXPECT_THROWS(llm::autograd::combine_rows({part, part}, {{0, 1}}, 2));
  LLM_EXPECT_THROWS(llm::autograd::combine_rows({}, {}, 2));
}

LLM_TEST(Moe, CombineRowsGradientReachesEveryPart) {
  Var first = Var::leaf(llm::Tensor::zeros(llm::Shape({2, 2})), true);
  Var second = Var::leaf(llm::Tensor::zeros(llm::Shape({1, 2})), true);
  // Веса результата различны по строкам: иначе обратный проход, раздающий
  // всем одно и то же, прошёл бы проверку.
  const Var out =
      llm::autograd::combine_rows({first, second}, {{0, 2}, {1}}, 3);
  const llm::Tensor weights =
      llm::Tensor::from_values(llm::Shape({3, 2}), {1, 2, 3, 4, 5, 6});
  llm::autograd::sum_all(llm::autograd::mul(out, Var::constant(weights)))
      .backward();

  // Первая часть заняла строки 0 и 2, вторая — строку 1.
  LLM_EXPECT_NEAR(first.grad()(0, 0), 1.0, 1e-6);
  LLM_EXPECT_NEAR(first.grad()(0, 1), 2.0, 1e-6);
  LLM_EXPECT_NEAR(first.grad()(1, 0), 5.0, 1e-6);
  LLM_EXPECT_NEAR(first.grad()(1, 1), 6.0, 1e-6);
  LLM_EXPECT_NEAR(second.grad()(0, 0), 3.0, 1e-6);
  LLM_EXPECT_NEAR(second.grad()(0, 1), 4.0, 1e-6);
}

LLM_TEST(Moe, TakeRowsAndCombineRowsPassGradCheck) {
  // Один и тот же набор индексов в обе стороны: так проверяется и выбор, и
  // рассеивание, причём со строкой, выбранной дважды.
  const std::vector<std::int32_t> indices = {2, 0, 2, 1};
  const auto fn = [&indices](const std::vector<Var>& inputs) {
    const Var taken = llm::autograd::take_rows(inputs[0], indices);
    const Var scaled = llm::autograd::mul(taken, inputs[1]);
    return weighted_sum(llm::autograd::combine_rows({scaled}, {indices}, 3),
                        4211);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 7701),
                                    random_tensor(llm::Shape({4, 5}), 7702)}));
}

LLM_TEST(Moe, CombineRowsDoesNotDependOnThreadCount) {
  // Обещание проекта: результат не зависит от числа ядер. У рассеивания это
  // не само собой — деление идёт по столбцам именно затем, чтобы порядок
  // сложения внутри столбца остался порядком строк.
  std::vector<Var> parts;
  std::vector<std::vector<std::int32_t>> indices;
  const int64_t rows = 64;
  for (int part = 0; part < 6; ++part) {
    parts.push_back(Var::constant(
        random_tensor(llm::Shape({rows, 96}),
                      9100 + static_cast<std::uint64_t>(part), -1e4f, 1e4f)));
    std::vector<std::int32_t> list;
    for (int64_t row = 0; row < rows; ++row) {
      // Перекрытие частей по строкам обязательно: без него порядок сложения
      // ни на что не влиял бы и проверка была бы пустой.
      list.push_back(static_cast<std::int32_t>((row * 7 + part) % rows));
    }
    indices.push_back(list);
  }

  llm::Tensor single;
  {
    const llm::testing::WidthGuard guard(1);
    single = llm::autograd::combine_rows(parts, indices, rows).value();
  }
  llm::Tensor many;
  {
    const llm::testing::WidthGuard guard(4);
    many = llm::autograd::combine_rows(parts, indices, rows).value();
  }

  bool any_nonzero = false;
  for (int64_t i = 0; i < single.numel(); ++i) {
    any_nonzero = any_nonzero || single.data()[i] != 0.0f;
    LLM_CHECK_MSG(single.data()[i] == many.data()[i],
                  "элемент " << i << ": в один поток " << single.data()[i]
                             << ", в четыре " << many.data()[i]);
  }
  LLM_CHECK_MSG(any_nonzero, "сравнивались нули: проверка пуста");
}

LLM_TEST(Moe, AddRowsSumsOverlappingRowsInTheSameOrderAtAnyWidth) {
  // Деление по столбцам в add_rows заявлено ровно затем, чтобы порядок
  // сложения внутри строки не зависел от числа потоков. Проверить это можно
  // только там, где в одну строку цели попадает несколько слагаемых, причём
  // ДАЛЕКО друг от друга по номеру строки: при делении по строкам они
  // достались бы разным потокам.
  //
  // Каждая строка цели получает 1e8, 1, -1e8, 1 — именно в этом порядке. В
  // float это даёт ровно единицу: (1e8 + 1) = 1e8, (1e8 - 1e8) = 0, 0 + 1 = 1.
  // Почти любой другой порядок даёт другое число, поэтому ожидаемое выписано
  // как единица, а не получено той же операцией.
  //
  // Честно про предел: при делении по строкам здесь была бы ещё и гонка —
  // несколько потоков писали бы в одну ячейку. Её ловит сборка с TSan, а эта
  // проверка ловит порядок.
  const int64_t rows = 16;
  const int64_t groups = 4;
  const int64_t dim = 8;
  std::vector<float> values;
  const float pattern[4] = {1e8f, 1.0f, -1e8f, 1.0f};
  for (int64_t group = 0; group < groups; ++group) {
    for (int64_t row = 0; row < rows; ++row) {
      for (int64_t i = 0; i < dim; ++i) {
        values.push_back(pattern[group]);
      }
    }
  }
  const llm::Tensor source =
      llm::Tensor::from_values(llm::Shape({rows * groups, dim}), values);
  std::vector<std::int32_t> indices;
  for (int64_t group = 0; group < groups; ++group) {
    for (int64_t row = 0; row < rows; ++row) {
      indices.push_back(static_cast<std::int32_t>(row));
    }
  }

  const int widths[2] = {1, 4};
  for (int w = 0; w < 2; ++w) {
    const llm::testing::WidthGuard guard(widths[w]);
    llm::Tensor target = llm::Tensor::zeros(llm::Shape({rows, dim}));
    llm::ops::add_rows(source, indices, &target);
    for (int64_t i = 0; i < target.numel(); ++i) {
      LLM_CHECK_MSG(target.data()[i] == 1.0f,
                    "при ширине " << widths[w] << " элемент " << i << " дал "
                                  << target.data()[i] << " вместо 1");
    }
  }
}

LLM_TEST(Moe, AddRowsAccumulatesIntoWhatIsAlreadyThere) {
  // Ядро не обнуляет цель: именно на этом держится складывание выходов
  // нескольких экспертов в один тензор.
  llm::Tensor target =
      llm::Tensor::from_values(llm::Shape({2, 2}), {1, 1, 1, 1});
  const llm::Tensor rows =
      llm::Tensor::from_values(llm::Shape({1, 2}), {10, 20});
  llm::ops::add_rows(rows, {1}, &target);

  LLM_EXPECT_NEAR(target(0, 0), 1.0, 1e-6);
  LLM_EXPECT_NEAR(target(0, 1), 1.0, 1e-6);
  LLM_EXPECT_NEAR(target(1, 0), 11.0, 1e-6);
  LLM_EXPECT_NEAR(target(1, 1), 21.0, 1e-6);
}

LLM_TEST(Moe, AddRowsAddsRowsInTheOrderGiven) {
  // Внутри одного рассеивания порядок тоже задан — порядком строк. Видно это
  // только там, где в одну строку цели попадает несколько: у экспертов такого
  // не бывает (токен к одному эксперту попадает один раз), а вот у таблицы
  // эмбеддингов бывает постоянно — частый токен встречается в батче десятки
  // раз, и обратный проход складывает его градиенты именно здесь.
  //
  // Числа те же, что в проверке порядка частей: 1e8 + 1 в float равно 1e8,
  // поэтому (1 + 1e8) - 1e8 даёт нуль, а (-1e8 + 1e8) + 1 дало бы единицу.
  llm::Tensor target = llm::Tensor::zeros(llm::Shape({1, 1}));
  const llm::Tensor rows =
      llm::Tensor::from_values(llm::Shape({3, 1}), {1.0f, 1e8f, -1e8f});
  llm::ops::add_rows(rows, {0, 0, 0}, &target);
  LLM_CHECK_MSG(target.data()[0] == 0.0f,
                "порядок сложения строк не тот: получено " << target.data()[0]);

  // Сторож непустоты: при обратном порядке результат ДРУГОЙ.
  llm::Tensor reversed = llm::Tensor::zeros(llm::Shape({1, 1}));
  const llm::Tensor backwards =
      llm::Tensor::from_values(llm::Shape({3, 1}), {-1e8f, 1e8f, 1.0f});
  llm::ops::add_rows(backwards, {0, 0, 0}, &reversed);
  LLM_CHECK_MSG(reversed.data()[0] == 1.0f,
                "числа выбраны неудачно: порядок не влияет на результат");
}

LLM_TEST(Moe, AddRowsLeavesTheTargetAloneWhenAnIndexIsBad) {
  // Проверка индексов идёт до первой записи: иначе цель осталась бы
  // наполовину изменённой, и восстановить её было бы нечем.
  llm::Tensor target = llm::Tensor::zeros(llm::Shape({2, 2}));
  const llm::Tensor rows =
      llm::Tensor::from_values(llm::Shape({2, 2}), {1, 2, 3, 4});
  LLM_EXPECT_THROWS(llm::ops::add_rows(rows, {0, 5}, &target));
  for (int64_t i = 0; i < target.numel(); ++i) {
    LLM_CHECK_MSG(target.data()[i] == 0.0f,
                  "цель изменилась при негодном индексе");
  }
}

LLM_TEST(Moe, TopKReturnsBestColumnsInDescendingOrder) {
  // Ожидаемое выписано руками. Вторая строка намеренно другая, иначе ошибка в
  // смещении строки прошла бы незамеченной.
  const llm::Tensor scores = llm::Tensor::from_values(
      llm::Shape({2, 4}), {0.1f, 0.7f, 0.2f, 0.4f, 9.0f, 1.0f, 3.0f, 2.0f});
  std::vector<std::int32_t> indices;
  llm::ops::top_k_rows(scores, 3, &indices);

  LLM_CHECK_EQ(indices.size(), static_cast<std::size_t>(6));
  const std::int32_t want[6] = {1, 3, 2, 0, 2, 3};
  for (std::size_t i = 0; i < 6; ++i) {
    LLM_CHECK_MSG(indices[i] == want[i], "позиция " << i << " дала "
                                                    << indices[i] << " вместо "
                                                    << want[i]);
  }
}

LLM_TEST(Moe, TopKBreaksTiesByTheSmallerColumn) {
  // Равные значения — не выдумка: у роутера, заведённого нулями, равны все
  // вероятности сразу. Правило здесь своё — меньший номер раньше, — и оно
  // обязано быть проверено, потому что молча зависеть от порядка обхода
  // нельзя.
  const llm::Tensor all_equal = llm::Tensor::zeros(llm::Shape({1, 5}));
  std::vector<std::int32_t> indices;
  llm::ops::top_k_rows(all_equal, 3, &indices);
  for (std::size_t i = 0; i < 3; ++i) {
    LLM_CHECK_MSG(
        indices[i] == static_cast<std::int32_t>(i),
        "при полном равенстве позиция " << i << " дала " << indices[i]);
  }

  // Частичное равенство: два наибольших одинаковы, и раньше идёт меньший
  // номер; третьим — единственный следующий.
  const llm::Tensor partly =
      llm::Tensor::from_values(llm::Shape({1, 4}), {1.0f, 5.0f, 5.0f, 2.0f});
  llm::ops::top_k_rows(partly, 3, &indices);
  LLM_CHECK_EQ(indices[0], 1);
  LLM_CHECK_EQ(indices[1], 2);
  LLM_CHECK_EQ(indices[2], 3);
}

LLM_TEST(Moe, TopKRefusesImpossibleRequests) {
  const llm::Tensor scores = llm::Tensor::zeros(llm::Shape({2, 3}));
  std::vector<std::int32_t> indices;
  LLM_EXPECT_THROWS(llm::ops::top_k_rows(scores, 4, &indices));
  LLM_EXPECT_THROWS(llm::ops::top_k_rows(scores, 0, &indices));
  const llm::Tensor cube = llm::Tensor::zeros(llm::Shape({2, 3, 3}));
  LLM_EXPECT_THROWS(llm::ops::top_k_rows(cube, 1, &indices));
}

LLM_TEST(Moe, TopKDoesNotDependOnThreadCount) {
  const llm::Tensor scores =
      random_tensor(llm::Shape({200, 17}), 5151, -1.0f, 1.0f);
  std::vector<std::int32_t> single;
  std::vector<std::int32_t> many;
  {
    const llm::testing::WidthGuard guard(1);
    llm::ops::top_k_rows(scores, 4, &single);
  }
  {
    const llm::testing::WidthGuard guard(4);
    llm::ops::top_k_rows(scores, 4, &many);
  }
  LLM_CHECK_EQ(single.size(), many.size());
  bool any_nonzero = false;
  for (std::size_t i = 0; i < single.size(); ++i) {
    any_nonzero = any_nonzero || single[i] != 0;
    LLM_CHECK_MSG(single[i] == many[i], "позиция " << i << " разошлась");
  }
  LLM_CHECK_MSG(any_nonzero, "сравнивались нули: проверка пуста");
}

// --- Слой ---
//
// Главная проверка здесь — сравнение с ЭТАЛОНОМ, выписанным в тесте простыми
// циклами: softmax считается через std::exp, выбор лучших — перебором, выходы
// экспертов — тройными циклами по матрицам. Эталон не зовёт ни одной функции
// проекта, кроме чтения весов, поэтому сравнение с ним ловит и порядок
// операций (softmax до выбора, а не после), и нормировку, и вентиль общего
// эксперта.

namespace {

llm::autograd::Var* find_parameter(std::vector<llm::nn::NamedParameter>* params,
                                   const std::string& name) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].name == name) {
      return (*params)[i].value;
    }
  }
  LLM_CHECK_MSG(false, "параметра " << name << " нет среди собранных");
  return nullptr;
}

llm::Tensor* find_weight(std::vector<llm::nn::NamedParameter>* params,
                         const std::string& name) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].name == name) {
      return &(*params)[i].value->value();
    }
  }
  LLM_CHECK_MSG(false, "параметра " << name << " нет среди собранных");
  return nullptr;
}

// x (строк, входов) на w (входов, выходов) — тройным циклом, без ops::.
std::vector<float> reference_matmul(const std::vector<float>& x, int64_t rows,
                                    int64_t inputs, const llm::Tensor& w) {
  LLM_CHECK_EQ(w.dim(0), inputs);
  const int64_t outputs = w.dim(1);
  std::vector<float> out(static_cast<std::size_t>(rows * outputs), 0.0f);
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t output = 0; output < outputs; ++output) {
      double sum = 0.0;
      for (int64_t input = 0; input < inputs; ++input) {
        sum += static_cast<double>(
                   x[static_cast<std::size_t>(row * inputs + input)]) *
               static_cast<double>(w(input, output));
      }
      out[static_cast<std::size_t>(row * outputs + output)] =
          static_cast<float>(sum);
    }
  }
  return out;
}

double reference_silu(double v) { return v / (1.0 + std::exp(-v)); }

// Эталонный разреженный FFN. Возвращает (строк, d_model).
std::vector<double> reference_moe(const llm::nn::ModelConfig& config,
                                  const std::vector<float>& x, int64_t rows,
                                  std::vector<llm::nn::NamedParameter>* params,
                                  const std::string& prefix,
                                  std::vector<int>* used_experts) {
  const int64_t d_model = config.d_model;
  const int64_t experts = config.moe_experts;
  const int64_t k = config.moe_experts_per_token;

  const std::vector<float> logits =
      reference_matmul(x, rows, d_model,
                       *find_weight(params, prefix + ".router."
                                                     "weight"));

  std::vector<double> out(static_cast<std::size_t>(rows * d_model), 0.0);
  used_experts->assign(static_cast<std::size_t>(experts), 0);

  for (int64_t row = 0; row < rows; ++row) {
    // Softmax по всем экспертам.
    double maximum = -1e30;
    for (int64_t e = 0; e < experts; ++e) {
      const double v = logits[static_cast<std::size_t>(row * experts + e)];
      maximum = v > maximum ? v : maximum;
    }
    std::vector<double> probabilities(static_cast<std::size_t>(experts), 0.0);
    double total = 0.0;
    for (int64_t e = 0; e < experts; ++e) {
      probabilities[static_cast<std::size_t>(e)] = std::exp(
          logits[static_cast<std::size_t>(row * experts + e)] - maximum);
      total += probabilities[static_cast<std::size_t>(e)];
    }
    for (int64_t e = 0; e < experts; ++e) {
      probabilities[static_cast<std::size_t>(e)] /= total;
    }

    // Лучшие k перебором: при равенстве раньше меньший номер.
    std::vector<bool> taken(static_cast<std::size_t>(experts), false);
    std::vector<int64_t> picked;
    for (int64_t slot = 0; slot < k; ++slot) {
      int64_t best = -1;
      for (int64_t e = 0; e < experts; ++e) {
        if (taken[static_cast<std::size_t>(e)]) {
          continue;
        }
        if (best < 0 || probabilities[static_cast<std::size_t>(e)] >
                            probabilities[static_cast<std::size_t>(best)]) {
          best = e;
        }
      }
      taken[static_cast<std::size_t>(best)] = true;
      picked.push_back(best);
      (*used_experts)[static_cast<std::size_t>(best)] = 1;
    }

    double denominator = 1.0;
    if (config.moe_normalize_weights) {
      denominator = 0.0;
      for (std::size_t i = 0; i < picked.size(); ++i) {
        denominator += probabilities[static_cast<std::size_t>(picked[i])];
      }
    }

    // Эксперты складываются по возрастанию номера, как в реализации.
    std::vector<int64_t> ascending = picked;
    std::sort(ascending.begin(), ascending.end());
    const std::vector<float> row_input(
        x.begin() + static_cast<std::ptrdiff_t>(row * d_model),
        x.begin() + static_cast<std::ptrdiff_t>((row + 1) * d_model));

    for (std::size_t i = 0; i < ascending.size(); ++i) {
      const int64_t expert = ascending[i];
      std::ostringstream name;
      name << prefix << ".expert" << expert;
      const llm::Tensor* gate =
          find_weight(params, name.str() + ".gate.weight");
      const llm::Tensor* up = find_weight(params, name.str() + ".up.weight");
      const llm::Tensor* down =
          find_weight(params, name.str() + ".down.weight");

      const std::vector<float> g =
          reference_matmul(row_input, 1, d_model, *gate);
      const std::vector<float> u = reference_matmul(row_input, 1, d_model, *up);
      std::vector<float> hidden(g.size(), 0.0f);
      for (std::size_t j = 0; j < g.size(); ++j) {
        hidden[j] = static_cast<float>(reference_silu(g[j]) * u[j]);
      }
      const std::vector<float> y = reference_matmul(
          hidden, 1, static_cast<int64_t>(hidden.size()), *down);
      const double weight =
          probabilities[static_cast<std::size_t>(expert)] / denominator;
      for (int64_t c = 0; c < d_model; ++c) {
        out[static_cast<std::size_t>(row * d_model + c)] +=
            weight * y[static_cast<std::size_t>(c)];
      }
    }

    if (config.moe_shared_hidden != 0) {
      const std::vector<float> raw = reference_matmul(
          row_input, 1, d_model,
          *find_weight(params, prefix + ".shared_gate.weight"));
      const double vent = 1.0 / (1.0 + std::exp(-raw[0]));
      const std::vector<float> g = reference_matmul(
          row_input, 1, d_model,
          *find_weight(params, prefix + ".shared.gate.weight"));
      const std::vector<float> u =
          reference_matmul(row_input, 1, d_model,
                           *find_weight(params, prefix + ".shared.up.weight"));
      std::vector<float> hidden(g.size(), 0.0f);
      for (std::size_t j = 0; j < g.size(); ++j) {
        hidden[j] = static_cast<float>(reference_silu(g[j]) * u[j]);
      }
      const std::vector<float> y = reference_matmul(
          hidden, 1, static_cast<int64_t>(hidden.size()),
          *find_weight(params, prefix + ".shared.down.weight"));
      for (int64_t c = 0; c < d_model; ++c) {
        out[static_cast<std::size_t>(row * d_model + c)] +=
            vent * y[static_cast<std::size_t>(c)];
      }
    }
  }
  return out;
}

llm::nn::ModelConfig moe_layer_config() {
  llm::nn::ModelConfig config;
  config.vocab_size = 32;
  config.d_model = 8;
  config.n_layers = 2;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.max_seq_len = 8;
  config.ffn_hidden = 16;
  // Разброс больше обычного: веса здесь не обучаются, а сравниваются с
  // эталоном, и при init_std = 0.02 выход слоя оказывался порядка 1e-5 — то
  // есть сравнивались бы числа на границе точности float, где любое
  // расхождение можно списать на округление.
  config.init_std = 0.5f;
  // Экспертов заведомо больше, чем токенов может выбрать: 4 токена по 3
  // эксперта — это не больше 12 из 16, и хоть один точно останется
  // невыбранным. Без этого сторож разреженности оказался бы ложным.
  //
  // Экспертов на токен именно три, а не два, и это существенно для проверки
  // порядка сложения: двух слагаемых мало. Сложение float КОММУТАТИВНО —
  // a + b и b + a совпадают побайтово, — и порядок становится различим только
  // с третьего слагаемого, где перестаёт работать ассоциативность.
  config.moe_experts = 16;
  config.moe_experts_per_token = 3;
  config.moe_hidden = 6;
  config.moe_period = 1;
  config.validate();
  return config;
}

// Сверка слоя с эталоном при заданных развилках.
void check_against_reference(bool normalize, int64_t shared_hidden) {
  llm::nn::ModelConfig config = moe_layer_config();
  config.moe_normalize_weights = normalize;
  config.moe_shared_hidden = shared_hidden;
  config.validate();

  llm::Rng rng(4321);
  llm::nn::MoeMlp layer(config, &rng);

  const int64_t rows = 4;
  const llm::Tensor input =
      random_tensor(llm::Shape({rows, config.d_model}), 8801, -2.0f, 2.0f);
  const llm::Tensor got = layer.forward(Var::constant(input)).value();

  std::vector<llm::nn::NamedParameter> params;
  layer.collect("moe", &params);
  const std::vector<float> flat(input.data(), input.data() + input.numel());
  std::vector<int> used;
  const std::vector<double> want =
      reference_moe(config, flat, rows, &params, "moe", &used);

  LLM_CHECK(got.shape() == llm::Shape({rows, config.d_model}));
  double scale = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double magnitude = want[i] < 0 ? -want[i] : want[i];
    scale = magnitude > scale ? magnitude : scale;
  }
  // Сторож непустоты: эталон не нулевой, иначе сравнение ничего не значило бы.
  LLM_CHECK_MSG(scale > 1e-2, "эталон почти нулевой, сравнение пусто");
  for (std::size_t i = 0; i < want.size(); ++i) {
    LLM_CHECK_MSG(std::fabs(got.data()[i] - want[i]) < 2e-4 * scale,
                  "элемент " << i << " дал " << got.data()[i] << " вместо "
                             << want[i] << " (нормировка " << normalize
                             << ", общий эксперт " << shared_hidden << ")");
  }

  // Сторож разреженности: хоть один эксперт не выбран ни одним токеном, то
  // есть выбор действительно происходит. При k = экспертам этот сторож был бы
  // ложным, поэтому пресет выше берёт 2 из 5.
  int unused = 0;
  for (std::size_t i = 0; i < used.size(); ++i) {
    unused += used[i] == 0 ? 1 : 0;
  }
  LLM_CHECK_MSG(unused > 0,
                "все эксперты выбраны: проверка не отличает разреженный FFN "
                "от плотной смеси");
}

}  // namespace

LLM_TEST(Moe, TokenResultDoesNotDependOnItsNeighbours) {
  // Выходы экспертов складываются по возрастанию НОМЕРА эксперта. Порядок,
  // зависящий от данных — например, порядок первой встречи эксперта при
  // обходе токенов, — выглядел бы столь же разумно, но делал бы ответ для
  // токена зависимым от того, что ещё оказалось в батче. Сложение float не
  // ассоциативно, поэтому это не придирка.
  //
  // Проверяется перестановкой строк: тот же набор токенов, другой порядок.
  // Сравнение ПОБАЙТОВОЕ — расхождение от перестановки слагаемых живёт в
  // младших разрядах, и допуск его бы не заметил. Побайтовое равенство здесь
  // измерено, а не выведено: оно опирается ещё и на то, что строка результата
  // GEMM не зависит от положения строки в матрице при одной и той же её
  // высоте.
  llm::nn::ModelConfig config = moe_layer_config();
  llm::Rng rng(4321);
  llm::nn::MoeMlp layer(config, &rng);

  const int64_t rows = 4;
  const int64_t width = config.d_model;
  const llm::Tensor direct =
      random_tensor(llm::Shape({rows, width}), 3303, -2.0f, 2.0f);
  const int order[4] = {2, 0, 3, 1};
  llm::Tensor shuffled = llm::Tensor::uninitialized(llm::Shape({rows, width}));
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t column = 0; column < width; ++column) {
      shuffled.data()[row * width + column] = direct(order[row], column);
    }
  }

  const llm::Tensor got_direct = layer.forward(Var::constant(direct)).value();
  const llm::Tensor got_shuffled =
      layer.forward(Var::constant(shuffled)).value();

  bool any_nonzero = false;
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t column = 0; column < width; ++column) {
      const float want = got_direct.data()[order[row] * width + column];
      any_nonzero = any_nonzero || want != 0.0f;
      LLM_CHECK_MSG(got_shuffled.data()[row * width + column] == want,
                    "строка " << row << ", канал " << column << ": "
                              << got_shuffled.data()[row * width + column]
                              << " вместо " << want);
    }
  }
  LLM_CHECK_MSG(any_nonzero, "сравнивались нули: проверка пуста");
}

LLM_TEST(Moe, LayerPassesAnEmptyInputThrough) {
  // Пустой батч: токенов нет вовсе. Путь отдельный — выбор лучших и
  // рассеивание на нуле строк не определены, — и без него слой падал бы.
  llm::nn::ModelConfig config = moe_layer_config();
  llm::Rng rng(4321);
  llm::nn::MoeMlp layer(config, &rng);
  const llm::Tensor empty = llm::Tensor::zeros(llm::Shape({0, config.d_model}));
  const llm::Tensor got = layer.forward(Var::constant(empty)).value();
  LLM_CHECK(got.shape() == llm::Shape({0, config.d_model}));
}

LLM_TEST(Moe, LayerMatchesReferenceWithoutSharedExpert) {
  check_against_reference(false, 0);
}

LLM_TEST(Moe, LayerMatchesReferenceWithNormalizedWeights) {
  check_against_reference(true, 0);
}

LLM_TEST(Moe, LayerMatchesReferenceWithSharedExpert) {
  check_against_reference(false, 7);
  check_against_reference(true, 7);
}

// --- Балансировка ---

namespace {

llm::nn::ModelConfig balance_config() {
  llm::nn::ModelConfig config;
  config.vocab_size = 24;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 12;
  config.ffn_hidden = 24;
  config.moe_experts = 6;
  config.moe_experts_per_token = 2;
  config.moe_hidden = 8;
  config.moe_period = 1;
  config.validate();
  return config;
}

std::vector<std::int32_t> sequential_ids(int64_t count, int64_t vocab) {
  std::vector<std::int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(static_cast<std::int32_t>(i % vocab));
  }
  return ids;
}

std::vector<std::int32_t> random_ids(int64_t count, int64_t vocab,
                                     std::uint64_t seed) {
  llm::Rng rng(seed);
  std::vector<std::int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(static_cast<std::int32_t>(
        rng.index(static_cast<std::uint64_t>(vocab))));
  }
  return ids;
}

// Ставит вес роутера всех слоёв в заданные значения по столбцам.
void set_router_columns(llm::nn::Model* model,
                        const std::vector<float>& columns) {
  std::vector<llm::nn::NamedParameter> params = model->parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.size() < 13 ||
        params[i].name.compare(params[i].name.size() - 13, 13,
                               "router.weight") != 0) {
      continue;
    }
    llm::Tensor& weight = params[i].value->value();
    LLM_CHECK_EQ(weight.dim(1), static_cast<std::int64_t>(columns.size()));
    for (std::int64_t row = 0; row < weight.dim(0); ++row) {
      for (std::int64_t column = 0; column < weight.dim(1); ++column) {
        weight.data()[row * weight.dim(1) + column] =
            columns[static_cast<std::size_t>(column)];
      }
    }
  }
}

}  // namespace

LLM_TEST(Moe, BalanceEqualsExpertsPerTokenWhenRouterIsFlat) {
  // Плоский роутер: все логиты равны, значит все вероятности равны 1/E. Тогда
  // E * sum_e f_e * P_e = E * (1/E) * sum_e f_e = sum_e f_e = k, потому что
  // назначений ровно k на токен. Ожидаемое — буквально число экспертов на
  // токен, и это самое сильное утверждение, какое здесь можно выписать: оно
  // не зависит ни от данных, ни от того, кому что досталось.
  //
  // Заодно видно, почему чужая инициализация роутера нулями сама по себе
  // равновесия не создаёт: штраф при ней уже минимален, хотя назначения
  // достаются первым k экспертам и только им.
  const llm::nn::ModelConfig config = balance_config();
  llm::nn::Model model(config, 3);
  set_router_columns(&model, std::vector<float>(6, 0.0f));

  llm::nn::ForwardStats stats;
  const std::vector<std::int32_t> ids =
      sequential_ids(2 * 8, config.vocab_size);
  model.loss(ids, 2, 8, &stats);
  LLM_EXPECT_NEAR(stats.moe_balance,
                  static_cast<double>(config.moe_experts_per_token), 1e-5);
}

LLM_TEST(Moe, BalanceSpansFromExpertsPerTokenToExperts) {
  // Оба предела штрафа — на следе, собранном руками. Через модель такой след
  // не подстроишь: роутер линеен, логиты равны x * W, и знак у x от токена к
  // токену меняется, то есть «сделать эксперта 0 всегда лучшим» нельзя
  // никаким весом.
  const int64_t experts = 6;
  const int64_t tokens = 4;
  const int64_t chosen = 2;

  // Равновесие: вероятности равны 1/E, назначений ровно k на токен. Штраф
  // обязан дать k при ЛЮБОМ распределении назначений, потому что
  // E * (1/E) * sum_e f_e = sum_e f_e = k.
  {
    llm::nn::RouterTrace trace;
    llm::nn::RouterRecord record;
    record.probabilities = Var::constant(llm::Tensor::full(
        llm::Shape({tokens, experts}), 1.0f / static_cast<float>(experts)));
    record.assignments = llm::Tensor::zeros(llm::Shape({experts}));
    // Все назначения — первым двум экспертам: перекос полный, а штраф всё
    // равно минимальный, потому что вероятности ровные.
    record.assignments.data()[0] = static_cast<float>(tokens);
    record.assignments.data()[1] = static_cast<float>(tokens);
    trace.push_back(record);
    const double got = *llm::nn::router_balance(trace, experts).value().data();
    LLM_EXPECT_NEAR(got, static_cast<double>(chosen), 1e-5);
  }

  // Схлопывание: вся вероятность на тех же двух экспертах, по 1/k каждому, и
  // назначения тоже их. Тогда E * sum_e f_e * P_e = E * 2 * 1 * (1/2) = E.
  {
    llm::nn::RouterTrace trace;
    llm::nn::RouterRecord record;
    llm::Tensor probabilities =
        llm::Tensor::zeros(llm::Shape({tokens, experts}));
    for (int64_t token = 0; token < tokens; ++token) {
      probabilities.data()[token * experts + 0] = 0.5f;
      probabilities.data()[token * experts + 1] = 0.5f;
    }
    record.probabilities = Var::constant(probabilities);
    record.assignments = llm::Tensor::zeros(llm::Shape({experts}));
    record.assignments.data()[0] = static_cast<float>(tokens);
    record.assignments.data()[1] = static_cast<float>(tokens);
    trace.push_back(record);
    const double got = *llm::nn::router_balance(trace, experts).value().data();
    LLM_EXPECT_NEAR(got, static_cast<double>(experts), 1e-5);
  }
}

LLM_TEST(Moe, BalanceRisesWhenProbabilityFollowsTheLoad) {
  // Главное свойство штрафа: он растёт, когда вероятность собирается на тех же
  // экспертах, которым и так достаются токены. Проверяется на двух следах с
  // ОДИНАКОВЫМИ назначениями и разными вероятностями — так видно, что растёт
  // штраф именно от совпадения, а не от перекоса назначений.
  const int64_t experts = 4;
  const int64_t tokens = 2;

  llm::Tensor assignments = llm::Tensor::zeros(llm::Shape({experts}));
  assignments.data()[0] = static_cast<float>(tokens);  // f_0 = 1
  assignments.data()[1] = static_cast<float>(tokens);  // f_1 = 1

  const auto balance_for = [&](float heavy, float light) {
    llm::Tensor probabilities =
        llm::Tensor::zeros(llm::Shape({tokens, experts}));
    for (int64_t token = 0; token < tokens; ++token) {
      probabilities.data()[token * experts + 0] = heavy;
      probabilities.data()[token * experts + 1] = heavy;
      probabilities.data()[token * experts + 2] = light;
      probabilities.data()[token * experts + 3] = light;
    }
    llm::nn::RouterTrace trace;
    llm::nn::RouterRecord record;
    record.probabilities = Var::constant(probabilities);
    record.assignments = assignments;
    trace.push_back(record);
    return static_cast<double>(
        *llm::nn::router_balance(trace, experts).value().data());
  };

  const double even = balance_for(0.25f, 0.25f);
  const double following = balance_for(0.4f, 0.1f);
  const double opposing = balance_for(0.1f, 0.4f);

  // При ровных вероятностях — минимум: E * (1 + 1) * (1/E) = 2.
  LLM_EXPECT_NEAR(even, 2.0, 1e-5);
  LLM_CHECK_MSG(following > even,
                "вероятность, идущая за нагрузкой, не повысила штраф: "
                    << following << " против " << even);
  LLM_CHECK_MSG(opposing < even,
                "вероятность, идущая против нагрузки, не понизила штраф: "
                    << opposing << " против " << even);
}

LLM_TEST(Moe, BalanceAveragesOverLayers) {
  // Послойный штраф усредняется, а не складывается: иначе величина зависела бы
  // от числа разреженных слоёв, и коэффициент приходилось бы подбирать под
  // глубину. Проверяется двумя одинаковыми слоями — среднее обязано совпасть
  // с величиной одного.
  const int64_t experts = 4;
  const int64_t tokens = 2;
  llm::nn::RouterRecord record;
  llm::Tensor probabilities = llm::Tensor::zeros(llm::Shape({tokens, experts}));
  for (int64_t token = 0; token < tokens; ++token) {
    probabilities.data()[token * experts + 0] = 0.7f;
    probabilities.data()[token * experts + 1] = 0.1f;
    probabilities.data()[token * experts + 2] = 0.1f;
    probabilities.data()[token * experts + 3] = 0.1f;
  }
  record.probabilities = Var::constant(probabilities);
  record.assignments = llm::Tensor::zeros(llm::Shape({experts}));
  record.assignments.data()[0] = static_cast<float>(tokens);
  record.assignments.data()[3] = static_cast<float>(tokens);

  llm::nn::RouterTrace one;
  one.push_back(record);
  llm::nn::RouterTrace two;
  two.push_back(record);
  two.push_back(record);

  const double single = *llm::nn::router_balance(one, experts).value().data();
  const double doubled = *llm::nn::router_balance(two, experts).value().data();
  // Сторож непустоты: величина не нулевая, иначе равенство ничего не значит.
  LLM_CHECK_MSG(single > 1e-3, "штраф нулевой: сравнение пусто");
  LLM_EXPECT_NEAR(doubled, single, 1e-6);
}

LLM_TEST(Moe, BalanceCoefficientChangesTheLossAndTheGradient) {
  // Коэффициент обязан что-то делать. Проверяется двумя способами сразу:
  // потери с ним отличаются от потерь без него ровно на коэффициент, умноженный
  // на штраф, и градиент по весу роутера тоже отличается.
  llm::nn::ModelConfig plain = balance_config();
  llm::nn::ModelConfig penalized = balance_config();
  penalized.moe_balance_coef = 0.5f;
  penalized.validate();

  const std::vector<std::int32_t> ids = sequential_ids(2 * 8, plain.vocab_size);

  llm::nn::Model without(plain, 5);
  llm::nn::Model with(penalized, 5);

  llm::nn::ForwardStats stats_without;
  llm::nn::ForwardStats stats_with;
  llm::autograd::Var loss_without = without.loss(ids, 2, 8, &stats_without);
  llm::autograd::Var loss_with = with.loss(ids, 2, 8, &stats_with);

  // Веса у обеих моделей одинаковы — зерно одно, — поэтому штраф один и тот
  // же, а потери расходятся ровно на его долю.
  LLM_EXPECT_NEAR(stats_with.moe_balance, stats_without.moe_balance, 1e-6);
  LLM_EXPECT_NEAR(*loss_with.value().data() - *loss_without.value().data(),
                  0.5 * stats_without.moe_balance, 1e-4);

  // Градиент. У модели без штрафа он идёт к роутеру только через выход слоя, у
  // модели со штрафом — ещё и напрямую, и это обязано быть видно.
  loss_without.backward();
  loss_with.backward();
  std::vector<llm::nn::NamedParameter> params_without = without.parameters();
  std::vector<llm::nn::NamedParameter> params_with = with.parameters();
  const llm::Tensor& grad_without =
      find_parameter(&params_without, "block.0.moe.router.weight")->grad();
  const llm::Tensor& grad_with =
      find_parameter(&params_with, "block.0.moe.router.weight")->grad();
  LLM_CHECK(grad_without.defined());
  LLM_CHECK(grad_with.defined());
  bool differs = false;
  bool any_nonzero = false;
  for (std::int64_t i = 0; i < grad_with.numel(); ++i) {
    any_nonzero = any_nonzero || grad_with.data()[i] != 0.0f;
    differs = differs || grad_with.data()[i] != grad_without.data()[i];
  }
  LLM_CHECK_MSG(any_nonzero,
                "градиент по весу роутера нулевой: сравнение пусто");
  LLM_CHECK_MSG(differs, "штраф балансировки не изменил градиент роутера");
}

LLM_TEST(Moe, BalancePassesGradCheck) {
  // Градиент идёт по вероятностям и только по ним: назначения дискретны.
  const int64_t experts = 4;
  const int64_t tokens = 3;
  llm::Tensor assignments = llm::Tensor::zeros(llm::Shape({experts}));
  assignments.data()[0] = 2.0f;
  assignments.data()[1] = 1.0f;
  assignments.data()[3] = 3.0f;

  const auto fn = [&](const std::vector<Var>& inputs) {
    llm::nn::RouterTrace trace;
    llm::nn::RouterRecord record;
    record.probabilities = inputs[0];
    record.assignments = assignments;
    trace.push_back(record);
    return llm::nn::router_balance(trace, experts);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({tokens, experts}),
                                                  6161, 0.0f, 1.0f)}));
}

LLM_TEST(Moe, BalanceCoefficientActuallyBalances) {
  // Штраф обязан не просто считаться, а менять поведение. Обучение на одном
  // батче, 120 шагов, две модели с одним зерном и одними данными: без штрафа
  // роутер уезжает от равновесия, со штрафом остаётся при нём.
  //
  // Порог взят по замеру на пяти зёрнах, а не оценкой сверху. Без штрафа
  // баланс выходил 2.068, 2.075, 2.140, 2.101, 2.206; со штрафом — 1.999,
  // 1.995, 2.007, 1.999, 2.013. Наименьший разрыв — 0.069, поэтому порог 0.03
  // оставляет двукратный запас и при этом ловит исчезновение эффекта.
  //
  // Данные случайные, и это существенно. На последовательных токенах
  // (0, 1, 2, ...) задача выучивается сразу, роутер от равновесия не уезжает
  // вовсе — замер дал 1.9989 без всякого штрафа, — и сравнивать было бы нечего.
  llm::nn::ModelConfig plain = balance_config();
  llm::nn::ModelConfig penalized = balance_config();
  penalized.moe_balance_coef = 0.05f;
  penalized.validate();

  const std::vector<std::int32_t> ids = random_ids(4 * 8, plain.vocab_size, 12);
  const auto trained_balance = [&](const llm::nn::ModelConfig& config) {
    llm::nn::Model model(config, 7);
    llm::train::overfit_batch(&model, ids, 4, 8, 120, 3e-3f);
    llm::nn::ForwardStats stats;
    model.loss(ids, 4, 8, &stats);
    return static_cast<double>(stats.moe_balance);
  };

  const double without = trained_balance(plain);
  const double with = trained_balance(penalized);
  const double floor_value = static_cast<double>(plain.moe_experts_per_token);

  LLM_CHECK_MSG(without > floor_value + 0.03,
                "без штрафа баланс остался при равновесии (" << without
                                                             << "): проверка "
                                                                "пуста");
  LLM_CHECK_MSG(with < without - 0.03,
                "штраф не выровнял распределение: со штрафом "
                    << with << ", без него " << without);
}

LLM_TEST(Moe, NanoPresetDoesTheSameWorkPerTokenAsNano) {
  // То же правило подбора, что у пресета moe, и проверяется оно отдельно: два
  // пресета — две возможности ошибиться в множителях.
  const llm::nn::ModelConfig moe = llm::nn::ModelConfig::moe_nano();
  const llm::nn::ModelConfig nano = llm::nn::ModelConfig::nano();

  LLM_CHECK_MSG(moe.moe_experts_per_token * moe.moe_hidden == nano.ffn_hidden,
                "работа на токен разошлась: " << moe.moe_experts_per_token
                                              << " * " << moe.moe_hidden
                                              << " вместо " << nano.ffn_hidden);
  LLM_CHECK(moe.vocab_size == nano.vocab_size);
  LLM_CHECK(moe.d_model == nano.d_model);
  LLM_CHECK(moe.n_layers == nano.n_layers);
  LLM_CHECK(moe.n_heads == nano.n_heads);
  LLM_CHECK(moe.n_kv_heads == nano.n_kv_heads);
  LLM_CHECK(moe.max_seq_len == nano.max_seq_len);
  LLM_CHECK_MSG(moe.parameter_count() > 2 * nano.parameter_count(),
                "параметров у moe_nano " << moe.parameter_count() << " против "
                                         << nano.parameter_count()
                                         << " у nano");

  llm::nn::Model model(moe, 1);
  LLM_CHECK_MSG(model.parameter_count() == moe.parameter_count(),
                "по факту " << model.parameter_count() << ", по формуле "
                            << moe.parameter_count());
}

LLM_TEST(Moe, PresetDoesTheSameWorkPerTokenAsTiny) {
  // Пресет moe сравнивается с tiny по РАБОТЕ, а не по числу параметров: в этом
  // весь смысл разреженного FFN. Условие выписано как равенство произведения
  // ширине FFN у tiny — ошибись в одном из двух множителей, и сравнение молча
  // перестанет быть сравнением устройств.
  const llm::nn::ModelConfig moe = llm::nn::ModelConfig::moe();
  const llm::nn::ModelConfig tiny = llm::nn::ModelConfig::tiny();

  LLM_CHECK_MSG(moe.moe_experts_per_token * moe.moe_hidden == tiny.ffn_hidden,
                "работа на токен разошлась: " << moe.moe_experts_per_token
                                              << " * " << moe.moe_hidden
                                              << " вместо " << tiny.ffn_hidden);

  // Всё остальное у них совпадает: отличие ровно одно.
  LLM_CHECK(moe.vocab_size == tiny.vocab_size);
  LLM_CHECK(moe.d_model == tiny.d_model);
  LLM_CHECK(moe.n_layers == tiny.n_layers);
  LLM_CHECK(moe.n_heads == tiny.n_heads);
  LLM_CHECK(moe.n_kv_heads == tiny.n_kv_heads);
  LLM_CHECK(moe.max_seq_len == tiny.max_seq_len);

  // А параметров — в разы больше. Замер: 10 373 376 против 3 868 928, то есть
  // в 2.68 раза. Порог вдвое ловит и исчезновение разницы, и подмену пресета
  // плотным.
  LLM_CHECK_MSG(moe.parameter_count() > 2 * tiny.parameter_count(),
                "параметров у moe " << moe.parameter_count() << " против "
                                    << tiny.parameter_count() << " у tiny");

  // Формула против факта: у разреженного стека слагаемые другие, и ошибка в
  // формуле видна только сравнением с собранной моделью.
  llm::nn::Model model(moe, 1);
  LLM_CHECK_MSG(model.parameter_count() == moe.parameter_count(),
                "по факту " << model.parameter_count() << ", по формуле "
                            << moe.parameter_count());
}

LLM_TEST(Moe, HalfPrecisionForwardWorksForSparseFfn) {
  // Половинная разрядность применяется ко ВСЕМ линейным слоям, и у
  // разреженного FFN их много: роутер, по три на эксперта, три на общего
  // эксперта и его вентиль. Забытая проекция здесь не упала бы — она просто
  // считалась бы в обычной разрядности, — зато ошибка в форме при упаковке
  // падает, и этот путь иначе не проверяется ничем: сам по себе он включается
  // только в генерации.
  //
  // Честно про предел: забытую проекцию не ловит НИЧТО, и не из-за слабости
  // проверок. Упаковка обязана не менять значений — на весах, представимых в
  // половинной разрядности, упакованный и обычный путь дают одно и то же
  // побайтово, — поэтому по выходу её наличие неотличимо в принципе. То же
  // верно и для такой же проверки плотной модели в test_model.cpp.
  //
  // Сверка не побайтовая намеренно: веса здесь не округлены до представимых в
  // половинной разрядности, поэтому расхождение законно. Проверяется, что оно
  // мало — то есть что считается то же самое.
  llm::nn::ModelConfig config = balance_config();
  config.moe_shared_hidden = 12;
  config.validate();

  llm::nn::Model model(config, 31);
  const std::vector<std::int32_t> ids = random_ids(2 * 6, config.vocab_size, 5);
  const llm::Tensor before = model.forward(ids, 2, 6).value().contiguous();
  model.pack_half();
  const llm::Tensor after = model.forward(ids, 2, 6).value().contiguous();

  LLM_CHECK_EQ(before.numel(), after.numel());
  double scale = 0.0;
  double worst = 0.0;
  for (int64_t i = 0; i < before.numel(); ++i) {
    const double magnitude = std::fabs(before.data()[i]);
    scale = magnitude > scale ? magnitude : scale;
    const double difference =
        std::fabs(static_cast<double>(after.data()[i]) - before.data()[i]);
    worst = difference > worst ? difference : worst;
  }
  // Сторож непустоты: нулевые логиты сверялись бы сами с собой.
  LLM_CHECK_MSG(scale > 1e-3, "логиты почти нулевые: сверять нечего");
  LLM_CHECK_MSG(worst < 0.05 * scale, "половинная разрядность разошлась на "
                                          << worst << " при масштабе "
                                          << scale);
}

// --- Роутер DeepSeek-V3 ---------------------------------------------------
//
// Эталон выписан простыми циклами по тексту DeepseekV3TopkRouter
// (modeling_deepseek_v3.py:135-157): сигмоиды, выбор по оценкам со сдвигом,
// групповой отбор по сумме двух лучших, веса из оценок БЕЗ сдвига, деление на
// сумму плюс 1e-20, множитель. Выходы экспертов — как у эталона выше.

namespace {

struct SigmoidReference {
  std::vector<double> output;
  std::vector<int64_t> chosen;  // rows * k, в порядке убывания выбора
};

SigmoidReference reference_sigmoid_moe(
    const llm::nn::ModelConfig& config, const std::vector<float>& x,
    int64_t rows, std::vector<llm::nn::NamedParameter>* params,
    const std::string& prefix, bool use_bias, bool use_groups) {
  const int64_t d_model = config.d_model;
  const int64_t experts = config.moe_experts;
  const int64_t k = config.moe_experts_per_token;
  const std::vector<float> logits = reference_matmul(
      x, rows, d_model, *find_weight(params, prefix + ".router.weight"));
  const llm::Tensor* bias = find_weight(params, prefix + ".router_bias");

  SigmoidReference result;
  result.output.assign(static_cast<std::size_t>(rows * d_model), 0.0);
  for (int64_t row = 0; row < rows; ++row) {
    std::vector<double> scores(static_cast<std::size_t>(experts));
    std::vector<double> choice(static_cast<std::size_t>(experts));
    for (int64_t e = 0; e < experts; ++e) {
      const double logit = logits[static_cast<std::size_t>(row * experts + e)];
      scores[static_cast<std::size_t>(e)] = 1.0 / (1.0 + std::exp(-logit));
      choice[static_cast<std::size_t>(e)] =
          scores[static_cast<std::size_t>(e)] +
          (use_bias ? static_cast<double>(bias->data()[e]) : 0.0);
    }
    if (use_groups && config.moe_groups > 0) {
      const int64_t size = experts / config.moe_groups;
      std::vector<double> group_score(
          static_cast<std::size_t>(config.moe_groups));
      for (int64_t g = 0; g < config.moe_groups; ++g) {
        std::vector<double> members(
            choice.begin() + static_cast<std::ptrdiff_t>(g * size),
            choice.begin() + static_cast<std::ptrdiff_t>((g + 1) * size));
        std::sort(members.begin(), members.end(), std::greater<double>());
        group_score[static_cast<std::size_t>(g)] = members[0] + members[1];
      }
      std::vector<bool> passed(static_cast<std::size_t>(config.moe_groups),
                               false);
      for (int64_t slot = 0; slot < config.moe_top_groups; ++slot) {
        int64_t best = -1;
        for (int64_t g = 0; g < config.moe_groups; ++g) {
          if (passed[static_cast<std::size_t>(g)]) {
            continue;
          }
          if (best < 0 || group_score[static_cast<std::size_t>(g)] >
                              group_score[static_cast<std::size_t>(best)]) {
            best = g;
          }
        }
        passed[static_cast<std::size_t>(best)] = true;
      }
      for (int64_t e = 0; e < experts; ++e) {
        if (!passed[static_cast<std::size_t>(e / size)]) {
          choice[static_cast<std::size_t>(e)] = -1e30;
        }
      }
    }
    std::vector<bool> taken(static_cast<std::size_t>(experts), false);
    std::vector<int64_t> picked;
    for (int64_t slot = 0; slot < k; ++slot) {
      int64_t best = -1;
      for (int64_t e = 0; e < experts; ++e) {
        if (taken[static_cast<std::size_t>(e)]) {
          continue;
        }
        if (best < 0 || choice[static_cast<std::size_t>(e)] >
                            choice[static_cast<std::size_t>(best)]) {
          best = e;
        }
      }
      taken[static_cast<std::size_t>(best)] = true;
      picked.push_back(best);
      result.chosen.push_back(best);
    }

    double denominator = 1.0;
    if (config.moe_normalize_weights) {
      denominator = 1e-20;
      for (std::size_t i = 0; i < picked.size(); ++i) {
        denominator += scores[static_cast<std::size_t>(picked[i])];
      }
    }
    std::vector<int64_t> ascending = picked;
    std::sort(ascending.begin(), ascending.end());
    const std::vector<float> row_input(
        x.begin() + static_cast<std::ptrdiff_t>(row * d_model),
        x.begin() + static_cast<std::ptrdiff_t>((row + 1) * d_model));
    for (std::size_t i = 0; i < ascending.size(); ++i) {
      const int64_t expert = ascending[i];
      std::ostringstream name;
      name << prefix << ".expert" << expert;
      const std::vector<float> g =
          reference_matmul(row_input, 1, d_model,
                           *find_weight(params, name.str() + ".gate.weight"));
      const std::vector<float> u =
          reference_matmul(row_input, 1, d_model,
                           *find_weight(params, name.str() + ".up.weight"));
      std::vector<float> hidden(g.size(), 0.0f);
      for (std::size_t j = 0; j < g.size(); ++j) {
        hidden[j] = static_cast<float>(reference_silu(g[j]) * u[j]);
      }
      const std::vector<float> y =
          reference_matmul(hidden, 1, static_cast<int64_t>(hidden.size()),
                           *find_weight(params, name.str() + ".down.weight"));
      const double weight = scores[static_cast<std::size_t>(expert)] /
                            denominator * config.moe_routed_scale;
      for (int64_t c = 0; c < d_model; ++c) {
        result.output[static_cast<std::size_t>(row * d_model + c)] +=
            weight * y[static_cast<std::size_t>(c)];
      }
    }
    if (config.moe_shared_hidden != 0) {
      double gate = 1.0;
      if (config.moe_shared_gate) {
        const std::vector<float> raw = reference_matmul(
            row_input, 1, d_model,
            *find_weight(params, prefix + ".shared_gate.weight"));
        gate = 1.0 / (1.0 + std::exp(-raw[0]));
      }
      const std::vector<float> g = reference_matmul(
          row_input, 1, d_model,
          *find_weight(params, prefix + ".shared.gate.weight"));
      const std::vector<float> u =
          reference_matmul(row_input, 1, d_model,
                           *find_weight(params, prefix + ".shared.up.weight"));
      std::vector<float> hidden(g.size(), 0.0f);
      for (std::size_t j = 0; j < g.size(); ++j) {
        hidden[j] = static_cast<float>(reference_silu(g[j]) * u[j]);
      }
      const std::vector<float> y = reference_matmul(
          hidden, 1, static_cast<int64_t>(hidden.size()),
          *find_weight(params, prefix + ".shared.down.weight"));
      for (int64_t c = 0; c < d_model; ++c) {
        result.output[static_cast<std::size_t>(row * d_model + c)] +=
            gate * y[static_cast<std::size_t>(c)];
      }
    }
  }
  return result;
}

llm::nn::ModelConfig sigmoid_layer_config() {
  llm::nn::ModelConfig config = moe_layer_config();
  config.moe_sigmoid_router = true;
  config.validate();
  return config;
}

// Сдвиг, заметно перестраивающий выбор: значения порядка разброса оценок
// сигмоид, иначе выбор по оценкам и по оценкам со сдвигом совпал бы.
void fill_bias(std::vector<llm::nn::NamedParameter>* params,
               const std::string& prefix) {
  llm::Tensor* bias = find_weight(params, prefix + ".router_bias");
  for (int64_t e = 0; e < bias->numel(); ++e) {
    bias->data()[e] = 0.35f * std::sin(1.7f * static_cast<float>(e) + 0.4f);
  }
}

void check_sigmoid_against_reference(const llm::nn::ModelConfig& config,
                                     const char* what) {
  llm::Rng rng(515);
  llm::nn::MoeMlp layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("moe", &params);
  fill_bias(&params, "moe");

  const int64_t rows = 6;
  const llm::Tensor input =
      random_tensor(llm::Shape({rows, config.d_model}), 8802, -2.0f, 2.0f);
  const llm::Tensor got = layer.forward(Var::constant(input)).value();
  const std::vector<float> flat(input.data(), input.data() + input.numel());
  const SigmoidReference want =
      reference_sigmoid_moe(config, flat, rows, &params, "moe", true, true);

  double scale = 0.0;
  for (std::size_t i = 0; i < want.output.size(); ++i) {
    scale = std::max(scale, std::fabs(want.output[i]));
  }
  LLM_CHECK_MSG(scale > 1e-2, what << ": эталон почти нулевой");
  double worst = 0.0;
  for (std::size_t i = 0; i < want.output.size(); ++i) {
    worst = std::max(worst, std::fabs(got.data()[i] - want.output[i]));
  }
  LLM_CHECK_MSG(worst < 2e-4 * scale, what << ": расхождение с эталоном "
                                           << worst << " при масштабе "
                                           << scale);

  // Сторожа: сдвиг и группы вообще меняют выбор у этих данных. Иначе эталон с
  // ними и без них совпадал бы, и проверка не отличала бы слой, который их
  // игнорирует.
  const SigmoidReference no_bias =
      reference_sigmoid_moe(config, flat, rows, &params, "moe", false, true);
  LLM_CHECK_MSG(no_bias.chosen != want.chosen,
                what << ": сдвиг не меняет выбор — проверка пуста");
  if (config.moe_groups > 0) {
    const SigmoidReference no_groups =
        reference_sigmoid_moe(config, flat, rows, &params, "moe", true, false);
    LLM_CHECK_MSG(no_groups.chosen != want.chosen,
                  what << ": группы не меняют выбор — проверка пуста");
  }
}

}  // namespace

LLM_TEST(Moe, SigmoidRouterMatchesReference) {
  // Три слоя возрастающей сложности: чистые сигмоиды со сдвигом; с делением на
  // сумму и множителем; с группами и общим экспертом без вентиля. Каждый шаг
  // добавляет одну развилку, и расхождение указывает на неё.
  llm::nn::ModelConfig plain = sigmoid_layer_config();
  check_sigmoid_against_reference(plain, "сигмоиды и сдвиг");

  llm::nn::ModelConfig scaled = plain;
  scaled.moe_normalize_weights = true;
  scaled.moe_routed_scale = 2.5f;
  scaled.validate();
  check_sigmoid_against_reference(scaled, "деление на сумму и множитель");

  llm::nn::ModelConfig grouped = scaled;
  grouped.moe_groups = 4;
  grouped.moe_top_groups = 2;
  grouped.moe_shared_hidden = 12;
  grouped.moe_shared_gate = false;
  grouped.validate();
  check_sigmoid_against_reference(grouped,
                                  "группы и общий эксперт без вентиля");

  // Общий эксперт с вентилем при сигмоидном роутере — тоже законное сочетание
  // (вентиль не привязан к роутеру), и оно считается как у Qwen.
  llm::nn::ModelConfig gated = grouped;
  gated.moe_shared_gate = true;
  gated.validate();
  check_sigmoid_against_reference(gated, "общий эксперт с вентилем");
}

LLM_TEST(Moe, RouterBiasShiftsChoiceButNotWeights) {
  // Определяющее свойство метода без вспомогательных потерь: сдвиг влияет на
  // ВЫБОР и не входит в вес. Эксперту с огромным сдвигом токены достаются при
  // любых оценках, а вес его выхода остаётся оценкой без сдвига. Если бы вес
  // брался из оценок со сдвигом, выход раздувался бы вместе со сдвигом.
  llm::nn::ModelConfig config = sigmoid_layer_config();
  config.moe_experts_per_token = 1;
  config.validate();
  llm::Rng rng(616);
  llm::nn::MoeMlp layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("moe", &params);
  const llm::Tensor input =
      random_tensor(llm::Shape({3, config.d_model}), 8803, -2.0f, 2.0f);

  llm::Tensor* bias = find_weight(&params, "moe.router_bias");
  bias->data()[5] = 100.0f;
  const llm::Tensor with_bias = layer.forward(Var::constant(input)).value();
  bias->data()[5] = 1000.0f;
  const llm::Tensor with_more = layer.forward(Var::constant(input)).value();
  // Выбор тот же (эксперт 5 у всех), вес тот же — выход побитово тот же.
  for (int64_t i = 0; i < with_bias.numel(); ++i) {
    LLM_CHECK_MSG(with_bias.data()[i] == with_more.data()[i],
                  "сдвиг вошёл в вес: элемент " << i);
  }
  // Сторож: выход ненулевой, и эксперт 5 действительно выбран (иначе выбор
  // решали бы оценки, а не сдвиг).
  double magnitude = 0.0;
  for (int64_t i = 0; i < with_bias.numel(); ++i) {
    magnitude = std::max(magnitude,
                         static_cast<double>(std::fabs(with_bias.data()[i])));
  }
  LLM_CHECK(magnitude > 1e-3);
  const std::vector<float> flat(input.data(), input.data() + input.numel());
  const SigmoidReference want =
      reference_sigmoid_moe(config, flat, 3, &params, "moe", true, true);
  for (std::size_t i = 0; i < want.chosen.size(); ++i) {
    LLM_CHECK_EQ(want.chosen[i], static_cast<int64_t>(5));
  }
}

LLM_TEST(Moe, FirstDenseLayersAreDenseAndTheRestFollowThePeriod) {
  llm::nn::ModelConfig config = moe_layer_config();
  config.n_layers = 6;
  config.moe_period = 2;
  config.moe_first_dense = 3;
  config.validate();
  // Слои 0, 1, 2 плотные по границе; из остальных разреженные те, у которых
  // (номер + 1) делится на период: 3 и 5. Слой 1 разреженный по периоду, но
  // плотный по границе — граница сильнее.
  const bool expected[6] = {false, false, false, true, false, true};
  for (int64_t layer = 0; layer < 6; ++layer) {
    LLM_CHECK_MSG(config.layer_is_sparse(layer) == expected[layer],
                  "слой " << layer);
  }

  // Модель собрана ровно по этой раскладке: параметры слоёв называются по
  // виду FFN, и формула подсчёта совпадает с фактом.
  llm::nn::Model model(config, 3);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  for (int64_t layer = 0; layer < 6; ++layer) {
    bool has_router = false;
    bool has_dense = false;
    const std::string block = "block." + std::to_string(layer) + ".";
    for (std::size_t i = 0; i < params.size(); ++i) {
      has_router =
          has_router ||
          params[i].name.find(block + "moe.router.weight") != std::string::npos;
      has_dense = has_dense || params[i].name.find(block + "mlp.up.weight") !=
                                   std::string::npos;
    }
    LLM_CHECK_MSG(
        has_router == expected[layer] && has_dense == !expected[layer],
        "слой " << layer << ": роутер " << has_router << ", плотный "
                << has_dense);
  }

  // Граница не может отнять все разреженные слои, и без периода ей незачем
  // выходить за стек.
  llm::nn::ModelConfig none = config;
  none.moe_first_dense = 6;
  LLM_EXPECT_THROWS(none.validate());
  llm::nn::ModelConfig negative = config;
  negative.moe_first_dense = -1;
  LLM_EXPECT_THROWS(negative.validate());
  // Период 2 при 6 слоях и границе 5: подходит только слой 5.
  llm::nn::ModelConfig last_only = config;
  last_only.moe_first_dense = 5;
  last_only.validate();
  // Без экспертов граница ничего не значила бы.
  llm::nn::ModelConfig orphan;
  orphan.moe_first_dense = 1;
  LLM_EXPECT_THROWS(orphan.validate());
}

LLM_TEST(Moe, BiasRuleMovesOverloadedDownAndUnderloadedUp) {
  llm::nn::ModelConfig config = sigmoid_layer_config();
  config.moe_experts = 4;
  config.moe_experts_per_token = 2;
  config.validate();
  llm::Rng rng(717);
  llm::nn::MoeMlp layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("moe", &params);
  const llm::Tensor* bias = find_weight(&params, "moe.router_bias");

  // Нагрузки 10, 0, 5, 5: среднее пять. Перегруженный получает минус шаг,
  // недогруженный плюс, ровно среднее — остаётся на месте.
  layer.update_bias({10.0f, 0.0f, 5.0f, 5.0f}, 0.125f);
  LLM_CHECK_EQ(bias->data()[0], -0.125f);
  LLM_CHECK_EQ(bias->data()[1], 0.125f);
  LLM_CHECK_EQ(bias->data()[2], 0.0f);
  LLM_CHECK_EQ(bias->data()[3], 0.0f);
  // Второй вызов складывается с первым.
  layer.update_bias({10.0f, 0.0f, 5.0f, 5.0f}, 0.125f);
  LLM_CHECK_EQ(bias->data()[0], -0.25f);
  LLM_CHECK_EQ(bias->data()[1], 0.25f);
  // Неверное число назначений отвергается.
  LLM_EXPECT_THROWS(layer.update_bias({1.0f, 2.0f}, 0.1f));
}

namespace {

llm::nn::ModelConfig tiny_sigmoid_model_config() {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 8;
  config.n_layers = 2;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.max_seq_len = 8;
  config.ffn_hidden = 16;
  config.init_std = 0.3f;
  config.moe_experts = 8;
  config.moe_experts_per_token = 2;
  config.moe_hidden = 6;
  config.moe_period = 1;
  config.moe_sigmoid_router = true;
  config.moe_bias_rate = 0.02f;
  config.validate();
  return config;
}

std::vector<float> router_biases(llm::nn::Model* model) {
  std::vector<float> all;
  const std::vector<llm::nn::NamedParameter> params = model->parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find(".router_bias") != std::string::npos) {
      const llm::Tensor& value = params[i].value->value();
      all.insert(all.end(), value.data(), value.data() + value.numel());
    }
  }
  return all;
}

}  // namespace

LLM_TEST(Moe, BiasIsStateNotATrainableWeight) {
  // Сдвиг лежит в списке параметров (чекпоинт, подсчёт), но оптимизатор его не
  // видит: градиента у него нет по определению.
  const llm::nn::ModelConfig config = tiny_sigmoid_model_config();
  llm::nn::Model model(config, 5);
  int64_t in_all = 0;
  int64_t in_trainable = 0;
  const std::vector<llm::nn::NamedParameter> all = model.parameters();
  for (std::size_t i = 0; i < all.size(); ++i) {
    in_all += all[i].name.find(".router_bias") != std::string::npos ? 1 : 0;
  }
  const std::vector<llm::nn::NamedParameter> trainable =
      model.trainable_parameters();
  for (std::size_t i = 0; i < trainable.size(); ++i) {
    in_trainable +=
        trainable[i].name.find(".router_bias") != std::string::npos ? 1 : 0;
  }
  LLM_CHECK_EQ(in_all, config.n_layers);
  LLM_CHECK_EQ(in_trainable, static_cast<int64_t>(0));
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
}

LLM_TEST(Moe, TrainingPassesMoveTheBiasAndOtherPassesDoNot) {
  const llm::nn::ModelConfig config = tiny_sigmoid_model_config();
  const std::vector<std::int32_t> ids =
      sequential_ids(2 * 8, config.vocab_size);

  // Проход с градиентом накапливает назначения, а применение правила двигает
  // сдвиг.
  llm::nn::Model model(config, 5);
  const std::vector<float> before = router_biases(&model);
  model.loss(ids, 2, 8);
  LLM_CHECK(router_biases(&model) == before);  // само loss() сдвиг не трогает
  model.apply_router_bias_update();
  const std::vector<float> after = router_biases(&model);
  LLM_CHECK(after != before);
  // Шаг у каждого эксперта ровно ±rate или нуль.
  for (std::size_t i = 0; i < after.size(); ++i) {
    const float step = std::fabs(after[i] - before[i]);
    LLM_CHECK_MSG(step == 0.0f || step == config.moe_bias_rate,
                  "эксперт " << i << " сдвинулся на " << step);
  }
  // Повторный вызов без нового прохода ничего не накапливает.
  model.apply_router_bias_update();
  LLM_CHECK(router_biases(&model) == after);

  // Проход без градиента (проверка, вывод) сдвиг двигать не вправе.
  llm::nn::Model quiet(config, 5);
  {
    const llm::autograd::NoGradGuard no_grad;
    quiet.loss(ids, 2, 8);
  }
  quiet.apply_router_bias_update();
  LLM_CHECK(router_biases(&quiet) == before);

  // Нулевая скорость — сдвиг не обновляется вовсе.
  llm::nn::ModelConfig frozen_config = config;
  frozen_config.moe_bias_rate = 0.0f;
  frozen_config.validate();
  llm::nn::Model frozen(frozen_config, 5);
  frozen.loss(ids, 2, 8);
  frozen.apply_router_bias_update();
  LLM_CHECK(router_biases(&frozen) == before);
}

LLM_TEST(Moe, TrainerAppliesTheBiasRule) {
  // Правило запускает тренер после шага оптимизатора. Без вызова сдвиг остался
  // бы нулевым, а модель — без всякой балансировки.
  const llm::nn::ModelConfig config = tiny_sigmoid_model_config();
  llm::nn::Model model(config, 6);
  const std::vector<float> before = router_biases(&model);
  llm::train::overfit_batch(&model, sequential_ids(2 * 8, config.vocab_size), 2,
                            8, 5, 1e-3f);
  LLM_CHECK(router_biases(&model) != before);
}

LLM_TEST(Moe, BiasRuleActuallyBalancesTheLoad) {
  // Главное, ради чего правило заведено: нагрузка экспертов выравнивается без
  // единой вспомогательной потери. Весы роутера не учатся — двигается только
  // сдвиг, — и выравнивание целиком его заслуга.
  //
  // Числа замерены (одна конфигурация, один набор токенов; повторять их на
  // другом зерне смысла нет — это проверка механизма, а не оценка метода):
  // самый нагруженный эксперт получал в 1.688 раза больше среднего, самый
  // свободный — в 0.562; после пятидесяти применений правила — 1.062 и 0.938,
  // и дальше цифры не менялись до трёхсот. 1.0625 — это ровно единица
  // квантования: на 256 назначений приходится среднее 32, и тридцать четыре
  // назначения дают 1.0625.
  llm::nn::ModelConfig config;
  config.vocab_size = 64;
  config.d_model = 16;
  config.n_layers = 1;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.max_seq_len = 32;
  config.ffn_hidden = 16;
  config.init_std = 0.5f;
  config.moe_experts = 8;
  config.moe_experts_per_token = 2;
  config.moe_hidden = 8;
  config.moe_period = 1;
  config.moe_sigmoid_router = true;
  config.moe_bias_rate = 0.01f;
  config.validate();

  std::vector<std::int32_t> ids;
  llm::Rng rng(3);
  for (int i = 0; i < 4 * 32; ++i) {
    ids.push_back(static_cast<std::int32_t>(rng.index(64)));
  }
  const auto spread = [&](llm::nn::Model* model) {
    llm::nn::RouterTrace trace;
    const llm::autograd::NoGradGuard no_grad;
    model->forward(ids, 4, 32, 0, nullptr, nullptr, &trace);
    const llm::Tensor& load = trace[0].assignments;
    float biggest = 0.0f;
    float total = 0.0f;
    for (int e = 0; e < 8; ++e) {
      biggest = std::max(biggest, load.data()[e]);
      total += load.data()[e];
    }
    return biggest / (total / 8.0f);
  };

  llm::nn::Model model(config, 9);
  const float before = spread(&model);
  LLM_CHECK_MSG(before > 1.5f,
                "старт и так ровный (" << before << "): проверка пуста");
  for (int step = 0; step < 100; ++step) {
    model.loss(ids, 4, 32);
    model.apply_router_bias_update();
  }
  const float after = spread(&model);
  LLM_CHECK_MSG(after < 1.1f, "нагрузка не выровнялась: было "
                                  << before << ", стало " << after);

  // Контроль: без правила (скорость нуль) те же сто проходов нагрузку не
  // меняют.
  llm::nn::ModelConfig off = config;
  off.moe_bias_rate = 0.0f;
  off.validate();
  llm::nn::Model unchanged(off, 9);
  const float start = spread(&unchanged);
  for (int step = 0; step < 100; ++step) {
    unchanged.loss(ids, 4, 32);
    unchanged.apply_router_bias_update();
  }
  LLM_CHECK(spread(&unchanged) == start);
}

LLM_TEST(Moe, RouterFieldsAreValidatedAndPartOfConfigIdentity) {
  const llm::nn::ModelConfig base = moe_layer_config();
  llm::nn::ModelConfig sigmoid = base;
  sigmoid.moe_sigmoid_router = true;
  sigmoid.validate();

  // Каждое поле входит в сравнение конфигураций: иначе чекпоинт не от этой
  // модели принимался бы молча.
  const auto differs = [&](llm::nn::ModelConfig other) {
    other.validate();
    return other != base && !(other == base);
  };
  {
    llm::nn::ModelConfig c = base;
    c.moe_first_dense = 1;
    LLM_CHECK(differs(c));
  }
  LLM_CHECK(differs(sigmoid));
  {
    llm::nn::ModelConfig c = sigmoid;
    c.moe_groups = 4;
    c.moe_top_groups = 2;
    LLM_CHECK(c != sigmoid);
    // Каждое из двух чисел отдельно: при равном числе выбираемых групп
    // отличается только число групп, и наоборот.
    llm::nn::ModelConfig more_groups = c;
    more_groups.moe_groups = 8;
    more_groups.validate();
    LLM_CHECK(more_groups != c);
    llm::nn::ModelConfig more_chosen = c;
    more_chosen.moe_top_groups = 3;
    more_chosen.validate();
    LLM_CHECK(more_chosen != c);
  }
  {
    llm::nn::ModelConfig c = base;
    c.moe_routed_scale = 2.0f;
    LLM_CHECK(differs(c));
  }
  {
    llm::nn::ModelConfig c = sigmoid;
    c.moe_bias_rate = 0.5f;
    LLM_CHECK(c != sigmoid);
  }
  {
    llm::nn::ModelConfig c = base;
    c.moe_shared_hidden = 8;
    llm::nn::ModelConfig d = c;
    d.moe_shared_gate = false;
    LLM_CHECK(c != d);
  }

  // Отказы. Группы и скорость сдвига без сигмоидного роутера ничего не значат.
  // Группы с softmax-роутером законны (V2); а скорость сдвига — нет.
  llm::nn::ModelConfig groups_alone = base;
  groups_alone.moe_groups = 4;
  groups_alone.moe_top_groups = 2;
  groups_alone.validate();
  // Оценка группы по максимуму без групп ничего не значит и при экспертах, и
  // без них.
  llm::nn::ModelConfig max_alone = base;
  max_alone.moe_group_score_max = true;
  LLM_EXPECT_THROWS(max_alone.validate());
  llm::nn::ModelConfig max_without_experts;
  max_without_experts.moe_group_score_max = true;
  LLM_EXPECT_THROWS(max_without_experts.validate());
  // По максимуму группа из одного эксперта законна, по сумме двух лучших — нет.
  llm::nn::ModelConfig singles_max = groups_alone;
  singles_max.moe_groups = 16;
  singles_max.moe_top_groups = 4;
  singles_max.moe_group_score_max = true;
  singles_max.validate();
  llm::nn::ModelConfig singles_sum = singles_max;
  singles_sum.moe_group_score_max = false;
  LLM_EXPECT_THROWS(singles_sum.validate());
  // Признак входит в тождество конфигурации и в строку описания.
  LLM_CHECK(singles_max != singles_sum);
  LLM_CHECK(singles_max.to_string().find("group_max") != std::string::npos);
  LLM_CHECK(singles_sum.to_string().find("group_max") == std::string::npos);
  llm::nn::ModelConfig rate_alone = base;
  rate_alone.moe_bias_rate = 0.1f;
  LLM_EXPECT_THROWS(rate_alone.validate());
  // 16 экспертов на 5 групп не делятся.
  llm::nn::ModelConfig uneven = sigmoid;
  uneven.moe_groups = 5;
  uneven.moe_top_groups = 2;
  LLM_EXPECT_THROWS(uneven.validate());
  // Группа из одного эксперта: второго лучшего взять неоткуда.
  llm::nn::ModelConfig singles = sigmoid;
  singles.moe_groups = 16;
  singles.moe_top_groups = 4;
  LLM_EXPECT_THROWS(singles.validate());
  // Выбираемых групп больше, чем групп, и нуль выбираемых при группах.
  llm::nn::ModelConfig too_many = sigmoid;
  too_many.moe_groups = 4;
  too_many.moe_top_groups = 5;
  LLM_EXPECT_THROWS(too_many.validate());
  llm::nn::ModelConfig none_chosen = sigmoid;
  none_chosen.moe_groups = 4;
  none_chosen.moe_top_groups = 0;
  LLM_EXPECT_THROWS(none_chosen.validate());
  // В выбранных группах меньше экспертов, чем нужно выбрать: 8 групп по два
  // эксперта, одна группа — два эксперта при k = 3.
  llm::nn::ModelConfig starved = sigmoid;
  starved.moe_groups = 8;
  starved.moe_top_groups = 1;
  LLM_EXPECT_THROWS(starved.validate());
  // Число выбираемых групп без самих групп.
  llm::nn::ModelConfig orphan_top = sigmoid;
  orphan_top.moe_top_groups = 2;
  LLM_EXPECT_THROWS(orphan_top.validate());
  // Множитель весов: нуль, отрицательный, бесконечный.
  llm::nn::ModelConfig zero_scale = base;
  zero_scale.moe_routed_scale = 0.0f;
  LLM_EXPECT_THROWS(zero_scale.validate());
  llm::nn::ModelConfig negative_scale = base;
  negative_scale.moe_routed_scale = -1.0f;
  LLM_EXPECT_THROWS(negative_scale.validate());
  llm::nn::ModelConfig infinite_scale = base;
  infinite_scale.moe_routed_scale = std::numeric_limits<float>::infinity();
  LLM_EXPECT_THROWS(infinite_scale.validate());
  llm::nn::ModelConfig negative_rate = sigmoid;
  negative_rate.moe_bias_rate = -0.1f;
  LLM_EXPECT_THROWS(negative_rate.validate());
  // Вентиля у общего эксперта нет, а самого эксперта тоже.
  llm::nn::ModelConfig no_shared = base;
  no_shared.moe_shared_gate = false;
  LLM_EXPECT_THROWS(no_shared.validate());
  // Без экспертов любая из этих развилок ни на что не влияет.
  llm::nn::ModelConfig dense;
  dense.moe_sigmoid_router = true;
  LLM_EXPECT_THROWS(dense.validate());
  llm::nn::ModelConfig dense_scale;
  dense_scale.moe_routed_scale = 2.0f;
  LLM_EXPECT_THROWS(dense_scale.validate());
  // Сторож: сами базовые конфигурации законны.
  base.validate();
  sigmoid.validate();
}

LLM_TEST(Moe, MainTrainingLoopAppliesTheBiasRuleToo) {
  // Тренеров два цикла: overfit_batch (его проверяет тест выше) и основной, с
  // расписанием, проверочной выборкой и диагностикой. Правило сдвига обязано
  // стоять в обоих: забытое в основном оставило бы настоящие прогоны без
  // балансировки, а проверка на одном батче этого не заметила бы.
  llm::nn::ModelConfig config = tiny_sigmoid_model_config();
  llm::nn::Model model(config, 7);
  std::vector<std::int32_t> tokens;
  for (int repeat = 0; repeat < 200; ++repeat) {
    for (int i = 0; i < 7; ++i) {
      tokens.push_back((i * 3 + 1) % static_cast<int>(config.vocab_size));
    }
  }
  const llm::data::TokenDataset dataset(tokens, 0.1);
  llm::train::TrainConfig train_config;
  train_config.steps = 6;
  train_config.batch_size = 2;
  train_config.seq_len = 8;
  train_config.warmup_steps = 1;
  train_config.log_every = 0;
  train_config.verbose = false;

  const std::vector<float> before = router_biases(&model);
  llm::train::train(&model, dataset, train_config);
  LLM_CHECK(router_biases(&model) != before);
}
