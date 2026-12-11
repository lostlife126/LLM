#include "ops/top_k.h"

#include <algorithm>
#include <limits>

#include "core/check.h"
#include "ops/parallel.h"

namespace llm {
namespace ops {

void top_k_rows(const Tensor& scores, int64_t k,
                std::vector<int32_t>* indices) {
  LLM_CHECK_MSG(scores.rank() == 2, "выбор лучших определён для матрицы");
  LLM_CHECK(indices != nullptr);
  const int64_t rows = scores.dim(0);
  const int64_t columns = scores.dim(1);
  LLM_CHECK_MSG(k >= 1, "выбирать " << k << " наибольших нечего");
  LLM_CHECK_MSG(k <= columns, "выбрать " << k << " наибольших из " << columns
                                         << " столбцов нельзя");

  const Tensor dense = scores.contiguous();
  const float* data = dense.data();
  indices->assign(static_cast<std::size_t>(rows * k), 0);
  int32_t* out = indices->data();

  // Деление по строкам: строки друг от друга не зависят вовсе, и каждая пишет
  // только свои k ячеек. Порядок внутри строки задан правилом разрешения
  // равенств, то есть от деления не зависит.
  //
  // Зерно: работы на строку порядка k * столбцов.
  const int64_t grain =
      std::max<int64_t>(1, kElementGrain / std::max<int64_t>(k * columns, 1));
  parallel_range(rows, grain, [&](int64_t first, int64_t last) {
    // Отметки выбранного — по одной на столбец, свои у каждого потока.
    std::vector<bool> taken(static_cast<std::size_t>(columns), false);
    for (int64_t row = first; row < last; ++row) {
      const float* source = data + row * columns;
      std::fill(taken.begin(), taken.end(), false);
      for (int64_t slot = 0; slot < k; ++slot) {
        int64_t best = -1;
        float best_value = -std::numeric_limits<float>::infinity();
        for (int64_t column = 0; column < columns; ++column) {
          if (taken[static_cast<std::size_t>(column)]) {
            continue;
          }
          // Строго больше, а не больше или равно: при равенстве остаётся тот,
          // что встретился раньше, то есть с меньшим номером.
          if (best < 0 || source[column] > best_value) {
            best = column;
            best_value = source[column];
          }
        }
        // Выбрать нечего только при k больше числа столбцов, а это отвергнуто
        // выше; проверка оставлена как утверждение об инварианте.
        LLM_DCHECK(best >= 0);
        taken[static_cast<std::size_t>(best)] = true;
        out[row * k + slot] = static_cast<int32_t>(best);
      }
    }
  });
}

}  // namespace ops
}  // namespace llm
