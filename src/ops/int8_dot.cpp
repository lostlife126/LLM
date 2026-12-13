#include "ops/int8_dot.h"

#include "core/check.h"
#include "core/cpu.h"
#include "core/int8.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define LLM_HAS_X86_SIMD 1
#else
#define LLM_HAS_X86_SIMD 0
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#define LLM_HAS_NEON 1
#else
#define LLM_HAS_NEON 0
#endif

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

namespace {

// Длина блока с номером block в строке длины depth.
inline int64_t block_length(int64_t block, int64_t depth) {
  const int64_t begin = block * kQuantBlock;
  return begin + kQuantBlock < depth ? kQuantBlock : depth - begin;
}

// Внешнее накопление одного блока. Вынесено в одну функцию на ВСЕ ядра: тогда
// выражение, а с ним и округления, у них заведомо одни и те же, и расхождение
// между ядрами могло бы прийти только из целой суммы — а она точна.
inline float accumulate_block(float total, float a_scale, float b_scale,
                              int32_t product) {
  return total + a_scale * b_scale * static_cast<float>(product);
}

float scalar_dot_row(const int8_t* a, const float* a_scales, const int8_t* b,
                     const float* b_scales, int64_t depth) {
  const int64_t blocks = quant_blocks(depth);
  float total = 0.0f;
  for (int64_t block = 0; block < blocks; ++block) {
    const int64_t begin = block * kQuantBlock;
    const int32_t product =
        dot_int8(a + begin, b + begin, block_length(block, depth));
    total = accumulate_block(total, a_scales[block], b_scales[block], product);
  }
  return total;
}

#if LLM_HAS_X86_SIMD

// --- AVX2 -------------------------------------------------------------------
//
// Восемь разрядов расширяются до шестнадцати (vpmovsxbw), затем vpmaddwd
// перемножает пары и складывает соседние в int32. Оба шага точны: произведение
// двух чисел по модулю не больше 127 — это 16 129 — помещается в int16
// (предел 32 767), а сумма пары идёт уже в int32.
//
// Команды vpmaddubsw здесь нет. Она умножает беззнаковое на знаковое, а у нас
// оба операнда знаковые, то есть нужен приём: взять модуль одного и перенести
// его знак на другой. Приём работает — пара произведений 2 * 127 * 127 =
// 32 258 в int16 помещается, насыщения нет, — но это лишние команды
// перестановки знаков, и выиграют ли они у расширения, никто не измерял.
// Выбран простой путь vpmovsxbw + vpmaddwd: лишняя команда расширения на
// шестнадцать весов и ни одной ловушки со знаками.

__attribute__((target("avx2,fma"))) inline int32_t avx2_block_dot(
    const int8_t* a, const int8_t* b, int64_t length) {
  __m256i accumulator = _mm256_setzero_si256();
  int64_t i = 0;
  for (; i + 16 <= length; i += 16) {
    const __m256i wide_a = _mm256_cvtepi8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    const __m256i wide_b = _mm256_cvtepi8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    accumulator =
        _mm256_add_epi32(accumulator, _mm256_madd_epi16(wide_a, wide_b));
  }
  // Сумма восьми дорожек. Порядок сложения не важен: целые.
  const __m128i halves =
      _mm_add_epi32(_mm256_castsi256_si128(accumulator),
                    _mm256_extracti128_si256(accumulator, 1));
  const __m128i quarters =
      _mm_add_epi32(halves, _mm_shuffle_epi32(halves, _MM_SHUFFLE(1, 0, 3, 2)));
  const __m128i total = _mm_add_epi32(
      quarters, _mm_shuffle_epi32(quarters, _MM_SHUFFLE(2, 3, 0, 1)));
  int32_t result = _mm_cvtsi128_si32(total);
  // Хвост короче шестнадцати: скалярно. Целые, поэтому порядок безразличен, и
  // тот же код отрабатывает неполный последний блок строки.
  for (; i < length; ++i) {
    result += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return result;
}

__attribute__((target("avx2,fma"))) float avx2_dot_row(const int8_t* a,
                                                       const float* a_scales,
                                                       const int8_t* b,
                                                       const float* b_scales,
                                                       int64_t depth) {
  const int64_t blocks = quant_blocks(depth);
  float total = 0.0f;
  for (int64_t block = 0; block < blocks; ++block) {
    const int64_t begin = block * kQuantBlock;
    const int32_t product =
        avx2_block_dot(a + begin, b + begin, block_length(block, depth));
    total = accumulate_block(total, a_scales[block], b_scales[block], product);
  }
  return total;
}

#endif  // LLM_HAS_X86_SIMD

#if LLM_HAS_NEON

// --- NEON -------------------------------------------------------------------
//
// vmull_s8 даёт шестнадцатиразрядные произведения восьми пар (точно: не больше
// 127 * 127 = 16 129 по модулю, int16 вмещает до 32 767), vpadalq_s16
// складывает соседние пары и добавляет к накопителю int32. Команды SDOT,
// которая делает это за один шаг, здесь нет: она требует расширения dotprod,
// которое надо проверять во время работы отдельно, а базовый NEON есть на
// всякой aarch64.

inline int32_t neon_block_dot(const int8_t* a, const int8_t* b,
                              int64_t length) {
  int32x4_t accumulator = vdupq_n_s32(0);
  int64_t i = 0;
  for (; i + 16 <= length; i += 16) {
    const int8x16_t va = vld1q_s8(a + i);
    const int8x16_t vb = vld1q_s8(b + i);
    accumulator =
        vpadalq_s16(accumulator, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
    accumulator =
        vpadalq_s16(accumulator, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
  }
  int32_t result = vaddvq_s32(accumulator);
  for (; i < length; ++i) {
    result += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return result;
}

float neon_dot_row(const int8_t* a, const float* a_scales, const int8_t* b,
                   const float* b_scales, int64_t depth) {
  const int64_t blocks = quant_blocks(depth);
  float total = 0.0f;
  for (int64_t block = 0; block < blocks; ++block) {
    const int64_t begin = block * kQuantBlock;
    const int32_t product =
        neon_block_dot(a + begin, b + begin, block_length(block, depth));
    total = accumulate_block(total, a_scales[block], b_scales[block], product);
  }
  return total;
}

#endif  // LLM_HAS_NEON

const Int8KernelChoice* build_table(int* count) {
  constexpr int kSlots = 1  // скалярное есть всегда
#if LLM_HAS_NEON
                         + 1
#endif
#if LLM_HAS_X86_SIMD
                         + 1
#endif
      ;
  static Int8KernelChoice table[kSlots];
  static int size = 0;
  static bool ready = false;
  if (!ready) {
    // Признаки процессора нужны только векторным ветвям, а они есть не на
    // всякой архитектуре; без приведения сборка под ARM падает на
    // неиспользуемой переменной.
    const CpuFeatures& cpu = cpu_features();
    (void)cpu;

    // Порядок важен: выбирается последняя доступная, поэтому скалярное
    // стоит первым и автоматически не выбирается, когда есть векторное.
    LLM_CHECK(size < kSlots);
    table[size].kernel = Int8Kernel{&scalar_dot_row, "скалярное"};
    table[size].available = true;
    ++size;

#if LLM_HAS_NEON
    LLM_CHECK(size < kSlots);
    table[size].kernel = Int8Kernel{&neon_dot_row, "NEON"};
    table[size].available = cpu.has_neon();
    ++size;
#endif

#if LLM_HAS_X86_SIMD
    LLM_CHECK(size < kSlots);
    table[size].kernel = Int8Kernel{&avx2_dot_row, "AVX2"};
    table[size].available = cpu.has_avx2_fma();
    ++size;
#endif
    ready = true;
  }
  *count = size;
  return table;
}

const Int8Kernel* g_forced = nullptr;

}  // namespace

const Int8KernelChoice* all_int8_kernels(int* count) {
  LLM_CHECK(count != nullptr);
  return build_table(count);
}

void force_int8_kernel(const Int8Kernel* kernel) { g_forced = kernel; }

const Int8Kernel& best_int8_kernel() {
  if (g_forced != nullptr) {
    return *g_forced;
  }
  static const Int8Kernel chosen = []() {
    int count = 0;
    const Int8KernelChoice* table = build_table(&count);
    Int8Kernel best = table[0].kernel;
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
