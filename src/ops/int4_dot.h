// Скалярное произведение строки восьмиразрядных активаций на строку
// четырёхразрядных весов.
//
// Продолжение ops/int8_dot.h: тот же договор, те же выбор ядра во время работы
// и принудительный выбор для проверки. Здесь только отличия.
//
// --- Договор
//
// Блок из 32 произведений int8 на (код - 8), где код 0..15, то есть второй
// множитель от -8 до 7, суммируется в int32 и ТОЧЕН: по модулю не больше
// 32 * 128 * 8 = 32 768. Значит все ядра обязаны совпасть побитово по
// построению, а не по договорённости о порядке; внешняя сумма по блокам — как у
// int8: с плавающей точкой, по возрастанию номера, множитель блока всегда
// (scale_a * scale_b) * product.
//
// Ядра: скалярное (эталон) и AVX2. Ядра NEON нет: код под aarch64 без запусков
// на ней был бы непроверенным, а владелец просил запусков на aarch64 не
// делать. На такой машине работает скалярное.

#ifndef LLM_OPS_INT4_DOT_H_
#define LLM_OPS_INT4_DOT_H_

#include <cstdint>

namespace llm {
namespace ops {

// Сумма произведений count (не больше 32) значений активаций на (код - 8) блока
// весов; раскладка кодов — в core/int4.h. Эталонная скалярная реализация.
int32_t dot_int4_block(const int8_t* a, const uint8_t* packed, int64_t count);

using Int4DotRowFn = float (*)(const int8_t* a, const float* a_scales,
                               const uint8_t* b, const float* b_scales,
                               int64_t depth);

struct Int4Kernel {
  Int4DotRowFn dot_row = nullptr;
  const char* name = "";
};

struct Int4KernelChoice {
  Int4Kernel kernel;
  bool available = false;
};

const Int4Kernel& best_int4_kernel();
const Int4KernelChoice* all_int4_kernels(int* count);
void force_int4_kernel(const Int4Kernel* kernel);

}  // namespace ops
}  // namespace llm

#endif  // LLM_OPS_INT4_DOT_H_
