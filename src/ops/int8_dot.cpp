#include "ops/int8_dot.h"

namespace llm {
namespace ops {

int32_t dot_int8(const int8_t* a, const int8_t* b, int64_t count) {
  // Накопитель int32, слагаемые — произведения int8 на int8. Приведение к
  // int32 явное: без него оба множителя повысились бы до int, результат
  // всё равно поместился бы, но читать это было бы сложнее, чем написать.
  int32_t total = 0;
  for (int64_t i = 0; i < count; ++i) {
    total += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return total;
}

}  // namespace ops
}  // namespace llm
