// Корпус, разобранный на токены, и выборка батчей.
//
// Корпус хранится одной длинной последовательностью токенов, а батч — это
// несколько случайных окон из неё. Так модель видит и границы предложений, и
// середину, и не привязывается к какой-то одной нарезке.
//
// Проверочная часть отрезается с конца сплошным куском, а не случайными
// окнами. Случайная выборка перемешала бы обучение и проверку: соседние окна
// перекрываются, и модель увидела бы проверочный текст при обучении.
//
// Если задана доля test_fraction, самым последним куском идёт ещё и тестовая
// часть: обучение | проверка (по ней отбирают решения) | тест (открывается один
// раз в конце). Без test_fraction разбиение прежнее: обучение | проверка.

#ifndef LLM_DATA_DATASET_H_
#define LLM_DATA_DATASET_H_

#include <cstdint>
#include <string>
#include <vector>

#include "core/random.h"
#include "tokenizer/bpe.h"

namespace llm {
namespace data {

class TokenDataset {
 public:
  TokenDataset(std::vector<int32_t> tokens, double validation_fraction,
               double test_fraction = 0.0);

  static TokenDataset from_text(StrView text, const Bpe& tokenizer,
                                double validation_fraction,
                                double test_fraction = 0.0);

  int64_t train_size() const { return split_; }
  int64_t validation_size() const { return validation_end_ - split_; }
  int64_t test_size() const {
    return static_cast<int64_t>(tokens_.size()) - validation_end_;
  }

  // Набор, у которого «проверочной» частью служит тестовая: так любую
  // оценку, написанную для проверочной части (evaluate, evaluate_detailed),
  // можно запустить на тесте без отдельной ветки кода. Тестовой части нет
  // (test_size() == 0) — ошибка.
  TokenDataset with_test_as_validation() const;
  int64_t total_size() const { return static_cast<int64_t>(tokens_.size()); }

  // batch окон длины seq, подряд в порядке (элемент батча, позиция).
  std::vector<int32_t> sample_batch(int64_t batch, int64_t seq, Rng* rng,
                                    bool validation) const;

  // Детерминированный проход по проверочной части: окно index-е по счёту.
  // Нужен, чтобы сравнение моделей шло на одних и тех же данных.
  std::vector<int32_t> validation_batch(int64_t batch, int64_t seq,
                                        int64_t index) const;

  int64_t validation_batch_count(int64_t batch, int64_t seq) const;

 private:
  // Метка, чтобы эта перегрузка не спорила с публичной (доли — double).
  struct RawSplit {};
  TokenDataset(RawSplit, std::vector<int32_t> tokens, int64_t split,
               int64_t validation_end);

  std::vector<int32_t> tokens_;
  int64_t split_;           // сколько токенов с начала отведено под обучение
  int64_t validation_end_;  // где кончается проверочная часть (дальше тест)
};

}  // namespace data
}  // namespace llm

#endif  // LLM_DATA_DATASET_H_
