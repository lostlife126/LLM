#include "ops/int4_dot.h"

#include "core/check.h"
#include "core/cpu.h"
#include "core/int4.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define LLM_HAS_X86_SIMD 1
#else
#define LLM_HAS_X86_SIMD 0
#endif

namespace llm {
namespace ops {

int32_t dot_int4_block(const int8_t* a, const uint8_t* packed, int64_t count) {
  int32_t total = 0;
  for (int64_t j = 0; j < count; ++j) {
    const uint8_t byte = packed[j % kInt4BlockBytes];
    const int32_t code = j < kInt4BlockBytes ? (byte & 0x0F) : (byte >> 4);
    total += static_cast<int32_t>(a[j]) * (code - 8);
  }
  return total;
}

namespace {

inline int64_t block_length(int64_t block, int64_t depth) {
  const int64_t begin = block * kQuantBlock;
  return begin + kQuantBlock < depth ? kQuantBlock : depth - begin;
}

// Внешнее накопление блока: одно выражение на все ядра (разбор у int8).
inline float accumulate_block(float total, float a_scale, float b_scale,
                              int32_t product) {
  return total + a_scale * b_scale * static_cast<float>(product);
}

float scalar_dot_row(const int8_t* a, const float* a_scales, const uint8_t* b,
                     const float* b_scales, int64_t depth) {
  const int64_t blocks = quant_blocks(depth);
  float total = 0.0f;
  for (int64_t block = 0; block < blocks; ++block) {
    const int32_t product =
        dot_int4_block(a + block * kQuantBlock, b + block * kInt4BlockBytes,
                       block_length(block, depth));
    total = accumulate_block(total, a_scales[block], b_scales[block], product);
  }
  return total;
}

#if LLM_HAS_X86_SIMD

// --- AVX2 -------------------------------------------------------------------
//
// Шестнадцать байт весов: маска 0x0F даёт коды элементов 0..15, сдвиг на
// четыре разряда и та же маска — элементов 16..31. Вычитание восьми (vpsubb)
// переводит коды в числа от -8 до 7, vpmovsxbw расширяет их до шестнадцати
// разрядов, vpmaddwd перемножает с активациями и складывает пары в int32. Все
// шаги точны (произведение не больше 128 * 8 по модулю).
//
// Неполный последний блок идёт скалярным ядром: хвост бывает один на строку, и
// векторный путь для него потребовал бы маски загрузки ради нескольких
// наносекунд.

__attribute__((target("avx2,fma"))) inline int32_t avx2_block_dot(
    const int8_t* a, const uint8_t* packed) {
  const __m128i bytes =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m128i eight = _mm_set1_epi8(8);
  const __m128i low = _mm_sub_epi8(_mm_and_si128(bytes, mask), eight);
  const __m128i high =
      _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask), eight);
  const __m256i product_low = _mm256_madd_epi16(
      _mm256_cvtepi8_epi16(low), _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                     reinterpret_cast<const __m128i*>(a))));
  const __m256i product_high = _mm256_madd_epi16(
      _mm256_cvtepi8_epi16(high),
      _mm256_cvtepi8_epi16(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16))));
  const __m256i sum = _mm256_add_epi32(product_low, product_high);
  const __m128i halves = _mm_add_epi32(_mm256_castsi256_si128(sum),
                                       _mm256_extracti128_si256(sum, 1));
  const __m128i quarters =
      _mm_add_epi32(halves, _mm_shuffle_epi32(halves, _MM_SHUFFLE(1, 0, 3, 2)));
  const __m128i total = _mm_add_epi32(
      quarters, _mm_shuffle_epi32(quarters, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(total);
}

__attribute__((target("avx2,fma"))) float avx2_dot_row(const int8_t* a,
                                                       const float* a_scales,
                                                       const uint8_t* b,
                                                       const float* b_scales,
                                                       int64_t depth) {
  const int64_t blocks = quant_blocks(depth);
  float total = 0.0f;
  for (int64_t block = 0; block < blocks; ++block) {
    const int64_t length = block_length(block, depth);
    const int8_t* values = a + block * kQuantBlock;
    const uint8_t* codes = b + block * kInt4BlockBytes;
    const int32_t product = length == kQuantBlock
                                ? avx2_block_dot(values, codes)
                                : dot_int4_block(values, codes, length);
    total = accumulate_block(total, a_scales[block], b_scales[block], product);
  }
  return total;
}

#endif  // LLM_HAS_X86_SIMD

const Int4KernelChoice* build_table(int* count) {
  constexpr int kSlots = 1
#if LLM_HAS_X86_SIMD
                         + 1
#endif
      ;
  static Int4KernelChoice table[kSlots];
  static int size = 0;
  static bool ready = false;
  if (!ready) {
    const CpuFeatures& cpu = cpu_features();
    (void)cpu;
    table[size].kernel = Int4Kernel{&scalar_dot_row, "скалярное"};
    table[size].available = true;
    ++size;
#if LLM_HAS_X86_SIMD
    LLM_CHECK(size < kSlots);
    table[size].kernel = Int4Kernel{&avx2_dot_row, "AVX2"};
    table[size].available = cpu.has_avx2_fma();
    ++size;
#endif
    ready = true;
  }
  *count = size;
  return table;
}

const Int4Kernel* g_forced = nullptr;

}  // namespace

const Int4KernelChoice* all_int4_kernels(int* count) {
  LLM_CHECK(count != nullptr);
  return build_table(count);
}

void force_int4_kernel(const Int4Kernel* kernel) { g_forced = kernel; }

const Int4Kernel& best_int4_kernel() {
  if (g_forced != nullptr) {
    return *g_forced;
  }
  static const Int4Kernel chosen = []() {
    int count = 0;
    const Int4KernelChoice* table = build_table(&count);
    Int4Kernel best = table[0].kernel;
    for (int i = 0; i < count; ++i) {
      if (table[i].available) {
        best = table[i].kernel;
      }
    }
    return best;
  }();
  return chosen;
}

}  // namespace ops
}  // namespace llm
