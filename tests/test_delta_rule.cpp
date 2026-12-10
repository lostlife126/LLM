// Линейное внимание с гейтовым дельта-правилом.
//
// Проверки выстроены от определяющего свойства к частностям. Главная —
// DeltaRuleReadsBackExactlyWhatWasWritten: она отличает дельта-правило от
// обычного линейного внимания, и ошибка, превращающая одно в другое, видна
// только ей.

#include <cmath>
#include <cstdint>
#include <vector>

#include "autograd/nn.h"
#include "gradcheck.h"
#include "ops/delta_rule.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;
using llm::testing::weighted_sum;

// Тензор заданной формы из значений по порядку, чтобы ожидаемое можно было
// выписать руками.
llm::Tensor filled(const llm::Shape& shape, const std::vector<float>& values) {
  return llm::Tensor::from_values(shape, values);
}

llm::Tensor constant_tensor(const llm::Shape& shape, float value) {
  return llm::Tensor::full(shape, value);
}

}  // namespace

LLM_TEST(DeltaRule, ReadsBackExactlyWhatWasWritten) {
  // Определяющее свойство. Записывается ОШИБКА delta = (v - m) * beta, поэтому
  // при beta = 1 и ключе единичной длины чтение тем же ключом даёт ровно v:
  //
  //   o = k^T (A + k (x) delta) = m + (k^T k)(v - m) = m + (v - m) = v.
  //
  // Обычное линейное внимание, которое копит S += k (x) v, дало бы здесь
  // m + v — то есть прошлое, подмешанное к настоящему. Разница видна только
  // такой проверкой: формы совпадают, числа правдоподобны, и ни одна проверка
  // на градиент этого не заметит.
  const int64_t k_dim = 4;
  const int64_t v_dim = 3;
  const llm::Shape qk_shape({1, 1, 1, k_dim});
  const llm::Shape v_shape({1, 1, 1, v_dim});

  // Ключ единичной длины: 0.5 на четыре координаты даёт норму 1.
  const llm::Tensor key = constant_tensor(qk_shape, 0.5f);
  const llm::Tensor value = filled(v_shape, {0.25f, -1.5f, 3.0f});
  const llm::Tensor decay = constant_tensor(llm::Shape({1, 1, 1}), 1.0f);
  const llm::Tensor beta = constant_tensor(llm::Shape({1, 1, 1}), 1.0f);

  // Начальное состояние ненулевое: иначе m вышло бы нулём, и проверка не
  // отличала бы «записали ошибку» от «записали значение».
  llm::Tensor state =
      random_tensor(llm::Shape({1, 1, k_dim, v_dim}), 9001, -2.0f, 2.0f);

  const llm::Tensor out =
      llm::ops::gated_delta_rule(key, key, value, decay, beta, state, nullptr);
  for (int64_t j = 0; j < v_dim; ++j) {
    LLM_EXPECT_NEAR(out(0, 0, 0, j), value(0, 0, 0, j), 1e-6);
  }

  // Непустота: без начального состояния проверка выродилась бы в «ноль плюс
  // значение равно значению». Убедимся, что m действительно было не нулевым.
  double memory_norm = 0.0;
  for (int64_t j = 0; j < v_dim; ++j) {
    double sum = 0.0;
    for (int64_t i = 0; i < k_dim; ++i) {
      sum += static_cast<double>(state(0, 0, i, j)) * 0.5;
    }
    memory_norm += sum * sum;
  }
  LLM_CHECK_MSG(memory_norm > 1e-3,
                "состояние по этому ключу читалось почти нулём — проверка не "
                "отличает запись ошибки от записи значения");
}

LLM_TEST(DeltaRule, BetaZeroWritesNothingAndDecayForgets) {
  // При beta = 0 ошибка не записывается вовсе, и состояние только распадается.
  // Тогда выход равен q^T (S * d) — это проверяется прямым счётом.
  const int64_t k_dim = 3;
  const int64_t v_dim = 2;
  const float decay_value = 0.25f;

  const llm::Tensor query =
      random_tensor(llm::Shape({1, 1, 1, k_dim}), 9002, -1.0f, 1.0f);
  const llm::Tensor key =
      random_tensor(llm::Shape({1, 1, 1, k_dim}), 9003, -1.0f, 1.0f);
  const llm::Tensor value =
      random_tensor(llm::Shape({1, 1, 1, v_dim}), 9004, -1.0f, 1.0f);
  const llm::Tensor decay = constant_tensor(llm::Shape({1, 1, 1}), decay_value);
  const llm::Tensor beta = constant_tensor(llm::Shape({1, 1, 1}), 0.0f);
  const llm::Tensor state =
      random_tensor(llm::Shape({1, 1, k_dim, v_dim}), 9005, -2.0f, 2.0f);

  const llm::Tensor out = llm::ops::gated_delta_rule(query, key, value, decay,
                                                     beta, state, nullptr);
  for (int64_t j = 0; j < v_dim; ++j) {
    double expected = 0.0;
    for (int64_t i = 0; i < k_dim; ++i) {
      expected += static_cast<double>(state(0, 0, i, j)) *
                  static_cast<double>(decay_value) *
                  static_cast<double>(query(0, 0, 0, i));
    }
    LLM_EXPECT_NEAR(out(0, 0, 0, j), expected, 1e-6);
  }

  // Нулевой распад забывает прошлое целиком: при beta = 0 выход обязан стать
  // нулём, что бы ни лежало в состоянии.
  const llm::Tensor zero_decay = constant_tensor(llm::Shape({1, 1, 1}), 0.0f);
  const llm::Tensor forgotten = llm::ops::gated_delta_rule(
      query, key, value, zero_decay, beta, state, nullptr);
  for (int64_t j = 0; j < v_dim; ++j) {
    LLM_EXPECT_NEAR(forgotten(0, 0, 0, j), 0.0, 1e-7);
  }
}

LLM_TEST(DeltaRule, StateCarriesSequenceSplitBitExactly) {
  // Состояние обязано нести всё прошлое: проход по целой последовательности и
  // проход по двум её половинам с передачей состояния должны дать ПОБИТОВО
  // одно и то же. Это та же форма проверки, что KV-кэш против полного
  // пересчёта, и именно она закрывает путь генерации, где длина запроса равна
  // единице.
  const int64_t batch = 2;
  const int64_t heads = 2;
  const int64_t seq = 6;
  const int64_t k_dim = 3;
  const int64_t v_dim = 4;
  const int64_t split = 4;

  const llm::Tensor query =
      random_tensor(llm::Shape({batch, heads, seq, k_dim}), 9011, -1.0f, 1.0f);
  const llm::Tensor key =
      random_tensor(llm::Shape({batch, heads, seq, k_dim}), 9012, -1.0f, 1.0f);
  const llm::Tensor value =
      random_tensor(llm::Shape({batch, heads, seq, v_dim}), 9013, -1.0f, 1.0f);
  // Распад и beta обязаны лежать в своих диапазонах: распад в (0, 1], beta в
  // (0, 1). Случайные числа из отрезка [0.2, 0.9] оба условия выполняют.
  const llm::Tensor decay =
      random_tensor(llm::Shape({batch, heads, seq}), 9014, 0.2f, 0.9f);
  const llm::Tensor beta =
      random_tensor(llm::Shape({batch, heads, seq}), 9015, 0.2f, 0.9f);

  const llm::Tensor whole = llm::ops::gated_delta_rule(
      query, key, value, decay, beta, llm::Tensor(), nullptr);

  // Первая половина: берём состояние после неё.
  llm::Tensor middle_state;
  const llm::Tensor head_part = llm::ops::gated_delta_rule(
      query.slice(2, 0, split), key.slice(2, 0, split),
      value.slice(2, 0, split), decay.slice(2, 0, split),
      beta.slice(2, 0, split), llm::Tensor(), &middle_state);
  const llm::Tensor tail_part = llm::ops::gated_delta_rule(
      query.slice(2, split, seq - split), key.slice(2, split, seq - split),
      value.slice(2, split, seq - split), decay.slice(2, split, seq - split),
      beta.slice(2, split, seq - split), middle_state, nullptr);

  for (int64_t item = 0; item < batch; ++item) {
    for (int64_t head = 0; head < heads; ++head) {
      for (int64_t t = 0; t < seq; ++t) {
        for (int64_t j = 0; j < v_dim; ++j) {
          const float expected = whole(item, head, t, j);
          const float actual = t < split ? head_part(item, head, t, j)
                                         : tail_part(item, head, t - split, j);
          LLM_CHECK_MSG(expected == actual,
                        "разрыв последовательности изменил результат в ("
                            << item << ", " << head << ", " << t << ", " << j
                            << "): " << expected << " против " << actual);
        }
      }
    }
  }
}

LLM_TEST(DeltaRule, EmptySequenceKeepsStateAndProducesNothing) {
  // Пустая последовательность — не ошибка. Состояние обязано выйти равным
  // начальному, а не остаться мусором из uninitialized.
  const int64_t k_dim = 2;
  const int64_t v_dim = 3;
  const llm::Tensor state =
      random_tensor(llm::Shape({1, 1, k_dim, v_dim}), 9021, -1.0f, 1.0f);
  llm::Tensor final_state;
  const llm::Tensor out = llm::ops::gated_delta_rule(
      llm::Tensor::zeros(llm::Shape({1, 1, 0, k_dim})),
      llm::Tensor::zeros(llm::Shape({1, 1, 0, k_dim})),
      llm::Tensor::zeros(llm::Shape({1, 1, 0, v_dim})),
      llm::Tensor::zeros(llm::Shape({1, 1, 0})),
      llm::Tensor::zeros(llm::Shape({1, 1, 0})), state, &final_state);
  LLM_CHECK_EQ(out.numel(), static_cast<int64_t>(0));
  for (int64_t i = 0; i < k_dim; ++i) {
    for (int64_t j = 0; j < v_dim; ++j) {
      LLM_CHECK_EQ(final_state(0, 0, i, j), state(0, 0, i, j));
    }
  }
}

LLM_TEST(DeltaRule, RefusesMismatchedShapes) {
  const llm::Shape qk({1, 1, 2, 3});
  const llm::Shape vs({1, 1, 2, 4});
  const llm::Shape scalars({1, 1, 2});
  const llm::Tensor query = llm::Tensor::zeros(qk);
  const llm::Tensor value = llm::Tensor::zeros(vs);
  const llm::Tensor scalar = llm::Tensor::zeros(scalars);

  // Ключ другой формы: состояние строится по k_dim, и несовпадение здесь
  // означало бы чтение за пределами.
  LLM_EXPECT_THROWS(llm::ops::gated_delta_rule(
      query, llm::Tensor::zeros(llm::Shape({1, 1, 2, 5})), value, scalar,
      scalar, llm::Tensor(), nullptr));
  // Распад не на каждую позицию.
  LLM_EXPECT_THROWS(llm::ops::gated_delta_rule(
      query, query, value, llm::Tensor::zeros(llm::Shape({1, 1, 3})), scalar,
      llm::Tensor(), nullptr));
  // Начальное состояние не той формы: k_dim здесь 3, а не 2.
  LLM_EXPECT_THROWS(llm::ops::gated_delta_rule(
      query, query, value, scalar, scalar,
      llm::Tensor::zeros(llm::Shape({1, 1, 2, 4})), nullptr));
}

LLM_TEST(DeltaRule, GradFlowsToAllFiveInputs) {
  // Численная проверка всех пяти градиентов сразу. Обратный проход здесь
  // выведен руками, и это единственное, что подтверждает выкладку: у
  // градиента по ключу два источника, и пропуск второго дал бы почти
  // правильный ответ.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(
        llm::autograd::gated_delta_rule(v[0], v[1], v[2], v[3], v[4]), 9031);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>(
              {random_tensor(llm::Shape({1, 2, 3, 2}), 9032, -1.0f, 1.0f),
               random_tensor(llm::Shape({1, 2, 3, 2}), 9033, -1.0f, 1.0f),
               random_tensor(llm::Shape({1, 2, 3, 3}), 9034, -1.0f, 1.0f),
               random_tensor(llm::Shape({1, 2, 3}), 9035, 0.3f, 0.8f),
               random_tensor(llm::Shape({1, 2, 3}), 9036, 0.3f, 0.8f)}));
}

LLM_TEST(DeltaRule, GradFlowsThroughLongerSequence) {
  // Та же проверка на более длинной последовательности: ошибка в накоплении
  // градиента по состоянию назад по времени на трёх шагах может и не
  // проявиться, а на восьми проявится.
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(
        llm::autograd::gated_delta_rule(v[0], v[1], v[2], v[3], v[4]), 9041);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>(
              {random_tensor(llm::Shape({1, 1, 8, 3}), 9042, -1.0f, 1.0f),
               random_tensor(llm::Shape({1, 1, 8, 3}), 9043, -1.0f, 1.0f),
               random_tensor(llm::Shape({1, 1, 8, 2}), 9044, -1.0f, 1.0f),
               random_tensor(llm::Shape({1, 1, 8}), 9045, 0.3f, 0.8f),
               random_tensor(llm::Shape({1, 1, 8}), 9046, 0.3f, 0.8f)}));
}
