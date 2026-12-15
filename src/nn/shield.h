// Голова ShieldGemma 2: вероятности ответов Yes и No на последней позиции.
// Источник — modeling_shieldgemma2.py (прочитан): logits[:, -1, [yes, no]],
// затем softmax по этим двум. Yes означает, что содержимое НАРУШАЕТ политику
// из запроса.

#ifndef LLM_NN_SHIELD_H_
#define LLM_NN_SHIELD_H_

#include <cstdint>

#include "core/tensor.h"

namespace llm {
namespace nn {

struct YesNo {
  float yes_logit = 0.0f;
  float no_logit = 0.0f;
  float yes_probability = 0.0f;
  float no_probability = 0.0f;
};

// logits — (длина, словарь) или (1, длина, словарь); берётся последняя
// позиция. Номера токенов — yes_token_index и no_token_index из config.json.
YesNo shieldgemma2_head(const Tensor& logits, int64_t yes_token,
                        int64_t no_token);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_SHIELD_H_
