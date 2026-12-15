#include "nn/shield.h"

#include <algorithm>

#include "core/check.h"
#include "ops/fast_exp.h"

namespace llm {
namespace nn {

// Берём последнюю позицию, потому что это то место, где модель по их запросу
// отвечает «Yes» или «No»: причинная модель на последнем токене видит весь
// запрос и картинку. Экспонента — наша быстрая без libm (ops::exp_array), как
// везде в проекте: результат не должен зависеть от libm на машине.
YesNo shieldgemma2_head(const Tensor& logits, int64_t yes_token,
                        int64_t no_token) {
  LLM_CHECK_MSG(
      logits.rank() == 2 || (logits.rank() == 3 && logits.dim(0) == 1),
      "логиты " << logits.shape()
                << ": ждали (длина, словарь) или (1, длина, "
                   "словарь)");
  const Tensor dense = logits.contiguous();
  const int64_t length = dense.dim(dense.rank() - 2);
  const int64_t vocab = dense.dim(dense.rank() - 1);
  LLM_CHECK_MSG(
      yes_token >= 0 && yes_token < vocab && no_token >= 0 && no_token < vocab,
      "номера Yes и No " << yes_token << ", " << no_token << " вне словаря "
                         << vocab);
  const float* last = dense.data() + (length - 1) * vocab;
  YesNo out;
  out.yes_logit = last[yes_token];
  out.no_logit = last[no_token];
  // softmax по двум: вычитание максимума, затем exp (без libm).
  const float top = std::max(out.yes_logit, out.no_logit);
  float e[2] = {out.yes_logit - top, out.no_logit - top};
  ops::exp_array(e, e, 2);
  const float total = e[0] + e[1];
  out.yes_probability = e[0] / total;
  out.no_probability = e[1] / total;
  return out;
}

}  // namespace nn
}  // namespace llm
