#include "ops/embedding.h"

#include <algorithm>
#include <cstring>

#include "core/check.h"
#include "ops/parallel.h"

namespace llm {
namespace ops {

Tensor embedding(const Tensor& weight, const std::vector<int32_t>& ids) {
  LLM_CHECK_MSG(weight.rank() == 2, "таблица эмбеддингов должна быть матрицей");
  LLM_CHECK(weight.is_contiguous());
  const int64_t vocab = weight.dim(0);
  const int64_t dim = weight.dim(1);

  Tensor out =
      Tensor::uninitialized(Shape({static_cast<int64_t>(ids.size()), dim}));
  const float* table = weight.data();
  float* result = out.data();

  for (std::size_t position = 0; position < ids.size(); ++position) {
    const int64_t id = ids[position];
    LLM_CHECK_MSG(id >= 0 && id < vocab,
                  "токен " << id << " вне словаря размера " << vocab);
    std::memcpy(result + static_cast<int64_t>(position) * dim, table + id * dim,
                static_cast<std::size_t>(dim) * sizeof(float));
  }
  return out;
}

void add_rows(const Tensor& rows, const std::vector<int32_t>& indices,
              Tensor* out) {
  LLM_CHECK_MSG(rows.rank() == 2, "рассеиваемые строки должны быть матрицей");
  LLM_CHECK(out != nullptr);
  LLM_CHECK_MSG(out->rank() == 2, "цель рассеивания должна быть матрицей");
  LLM_CHECK(out->is_contiguous());
  LLM_CHECK_EQ(rows.dim(0), static_cast<int64_t>(indices.size()));
  LLM_CHECK_EQ(rows.dim(1), out->dim(1));

  const int64_t dim = out->dim(1);
  const int64_t total = out->dim(0);

  const Tensor dense = rows.contiguous();
  const float* source_data = dense.data();
  float* target_data = out->data();

  // Проверка всех индексов ДО записи: иначе выход за границы обнаружился бы
  // посреди накопления, и цель осталась бы частично изменённой.
  for (std::size_t position = 0; position < indices.size(); ++position) {
    LLM_CHECK_MSG(indices[position] >= 0 && indices[position] < total,
                  "строка " << indices[position] << " вне тензора из " << total
                            << " строк");
  }

  // Делится по столбцам, а не по строкам, и это единственное деление, которое
  // здесь работает. Два индекса могут оказаться одинаковыми, и тогда по
  // строкам потоки писали бы в одну и ту же строку цели. По столбцам ячейки у
  // потоков не пересекаются вовсе, а порядок сложения внутри столбца остаётся
  // порядком строк — то есть результат не зависит от числа ядер.
  // Зерно в столбцах: работы на столбец ровно столько, сколько строк.
  const int64_t grain = std::max<int64_t>(
      1, kElementGrain /
             std::max<int64_t>(static_cast<int64_t>(indices.size()), 1));
  parallel_range(dim, grain, [&](int64_t first, int64_t last) {
    for (std::size_t position = 0; position < indices.size(); ++position) {
      const float* source = source_data + static_cast<int64_t>(position) * dim;
      float* target = target_data + indices[position] * dim;
      for (int64_t i = first; i < last; ++i) {
        target[i] += source[i];
      }
    }
  });
}

Tensor embedding_backward(const Tensor& grad_output,
                          const std::vector<int32_t>& ids, int64_t vocab_size) {
  LLM_CHECK_MSG(grad_output.rank() == 2,
                "градиент эмбеддинга должен быть матрицей");
  LLM_CHECK_EQ(grad_output.dim(0), static_cast<int64_t>(ids.size()));

  Tensor out = Tensor::zeros(Shape({vocab_size, grad_output.dim(1)}));
  add_rows(grad_output, ids, &out);
  return out;
}

}  // namespace ops
}  // namespace llm
