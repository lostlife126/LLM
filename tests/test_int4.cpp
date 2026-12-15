// Хранение весов в четырёх разрядах с масштабом на блок.
//
// Две разные вещи, как и в test_int8.cpp: само квантование (сетка, раскладка
// кодов в байтах, ошибка восстановления) — свойства, которые считаются точно,
// и арифметика произведения — внутренняя сумма точна, поэтому ядра сверяются
// на равенство, а с float — по величине ошибки.
//
// Эталоны написаны в тесте «от смысла» (код элемента — по его месту в блоке,
// произведение — циклом), а не вызовом тех функций, которые проверяются.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/cpu.h"
#include "core/int4.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "ops/int4_dot.h"
#include "ops/matmul.h"
#include "serialize/checkpoint.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::nn::Linear;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::testing::random_tensor;
using llm::testing::WidthGuard;

// Квантование одной строки; возвращает байты кодов и масштабы.
void quantize(const std::vector<float>& source, std::vector<uint8_t>* packed,
              std::vector<float>* scales) {
  const int64_t count = static_cast<int64_t>(source.size());
  packed->assign(static_cast<std::size_t>(llm::int4_row_bytes(count)), 0);
  scales->assign(static_cast<std::size_t>(llm::quant_blocks(count)), 0.0f);
  llm::quantize_row_int4(source.data(), count, packed->data(), scales->data());
}

// Код элемента i по описанию раскладки: элемент j блока при j < 16 — младшая
// половина байта j, иначе старшая половина байта j - 16.
int code_by_layout(const std::vector<uint8_t>& packed, int64_t i) {
  const int64_t block = i / 32;
  const int64_t j = i % 32;
  const uint8_t byte = packed[static_cast<std::size_t>(block * 16 + j % 16)];
  return j < 16 ? (byte & 15) : (byte >> 4);
}

}  // namespace

LLM_TEST(Int4, BlockLayoutAndGridFollowTheDescription) {
  // Блок собран так, чтобы ожидаемое выписывалось руками. Масштаб 0.5, пик -4
  // (первый элемент): значения 0.5 * (c - 8), где код c идёт 0, 1, ..., 15, а
  // затем 15, 14, ..., 0. Пик наибольший по модулю (4 против 3.5) и
  // отрицателен, поэтому масштаб peak / -8 = 0.5 положителен.
  std::vector<float> block(32);
  std::vector<int> codes(32);
  for (int j = 0; j < 32; ++j) {
    codes[j] = j < 16 ? j : 31 - j;
    block[j] = 0.5f * static_cast<float>(codes[j] - 8);
  }
  std::vector<uint8_t> packed;
  std::vector<float> scales;
  quantize(block, &packed, &scales);
  LLM_CHECK_EQ(scales.size(), static_cast<std::size_t>(1));
  LLM_CHECK(scales[0] == 0.5f);
  // Байт j: код элемента j внизу, код элемента j + 16 наверху. Ожидаемое —
  // j | ((15 - j) << 4): элемент j + 16 имеет код 31 - (j + 16) = 15 - j.
  for (int j = 0; j < 16; ++j) {
    const int expected = j | ((15 - j) << 4);
    LLM_CHECK_MSG(packed[static_cast<std::size_t>(j)] == expected,
                  "байт " << j << ": " << static_cast<int>(packed[j])
                          << " вместо " << expected);
  }
  // Восстановление точное: значения лежат на сетке.
  std::vector<float> restored(32);
  llm::dequantize_row_int4(packed.data(), scales.data(), 32, restored.data());
  for (int j = 0; j < 32; ++j) {
    LLM_CHECK_MSG(restored[j] == block[j], "элемент " << j);
  }
}

LLM_TEST(Int4, PeakLandsOnCodeZeroWhateverItsSign) {
  // Наибольший по модулю элемент отображается ровно на код 0 (значение -8
  // шагов), и знак масштаба противоположен знаку пика: при положительном пике
  // масштаб отрицателен.
  llm::Rng rng(7001);
  for (int trial = 0; trial < 40; ++trial) {
    std::vector<float> block(32);
    for (float& v : block) v = rng.uniform(-3.0f, 3.0f);
    const bool positive = trial % 2 == 0;
    const int at = static_cast<int>(rng.index(32));
    block[at] = positive ? 5.0f : -5.0f;
    std::vector<uint8_t> packed;
    std::vector<float> scales;
    quantize(block, &packed, &scales);
    LLM_CHECK_MSG(code_by_layout(packed, at) == 0,
                  "пик " << block[at] << " не на коде 0");
    LLM_CHECK(positive ? scales[0] < 0.0f : scales[0] > 0.0f);
    LLM_CHECK(std::fabs(scales[0]) == 5.0f / 8.0f);
  }
}

LLM_TEST(Int4, RoundTripErrorStaysWithinAStepAndHalfAStepAlmostEverywhere) {
  // Ошибка не больше половины шага везде, кроме одного места: вес с модулем
  // пика и противоположным знаком даёт +8 шагов, а код 15 даёт только +7, и он
  // срезается на шаг. Проверяются оба предела; элементов с ошибкой больше
  // половины шага обязано быть немного, и все они — у верхнего среза.
  llm::Rng rng(7002);
  int64_t clipped = 0;
  int64_t total = 0;
  double worst_ratio = 0.0;
  for (int trial = 0; trial < 60; ++trial) {
    const int64_t count = 1 + static_cast<int64_t>(rng.index(200));
    std::vector<float> source(static_cast<std::size_t>(count));
    for (float& v : source) v = rng.uniform(-2.0f, 2.0f);
    std::vector<uint8_t> packed;
    std::vector<float> scales;
    quantize(source, &packed, &scales);
    std::vector<float> restored(source.size());
    llm::dequantize_row_int4(packed.data(), scales.data(), count,
                             restored.data());
    for (int64_t i = 0; i < count; ++i) {
      const double step = std::fabs(scales[static_cast<std::size_t>(i / 32)]);
      const double error =
          std::fabs(static_cast<double>(source[i]) - restored[i]);
      const double ratio = error / step;
      worst_ratio = std::max(worst_ratio, ratio);
      LLM_CHECK_MSG(ratio <= 1.0 + 1e-5, "ошибка " << ratio << " шага");
      if (ratio > 0.5 + 1e-5) {
        ++clipped;
        // Срез: код 15, значение на семь шагов выше нуля при истинных восьми.
        LLM_CHECK_MSG(code_by_layout(packed, i) == 15,
                      "ошибка больше полушага не у среза: " << ratio);
      }
      ++total;
    }
  }
  std::printf("  q4: наибольшая ошибка %.3f шага; срезано %lld из %lld\n",
              worst_ratio, static_cast<long long>(clipped),
              static_cast<long long>(total));
  // Страж от пустоты: срез реально встречается (пики противоположного знака
  // случайны), и ошибка заметно превышает половину шага там, где он есть.
  LLM_CHECK_MSG(clipped > 0 && worst_ratio > 0.55,
                "срез не встретился: проверка пуста");
}

LLM_TEST(Int4, ZeroBlockAndShortLastBlockHaveNeutralPadding) {
  // Блок из нулей: масштаб нуль, все коды 8; восстановление — точные нули.
  std::vector<float> zeros(32, 0.0f);
  std::vector<uint8_t> packed;
  std::vector<float> scales;
  quantize(zeros, &packed, &scales);
  LLM_CHECK(scales[0] == 0.0f);
  for (uint8_t byte : packed) LLM_CHECK_EQ(static_cast<int>(byte), 0x88);

  // Неполный последний блок: пять значений; недостающие половины байтов — код
  // 8. Первые пять элементов — младшие половины байтов 0..4.
  const std::vector<float> five = {1.0f, -2.0f, 0.5f, 0.0f, -0.25f};
  quantize(five, &packed, &scales);
  LLM_CHECK_EQ(packed.size(), static_cast<std::size_t>(16));
  for (int b = 0; b < 16; ++b) {
    const int high = packed[static_cast<std::size_t>(b)] >> 4;
    LLM_CHECK_MSG(high == 8,
                  "старшая половина байта " << b << " не нейтральна");
    if (b >= 5) {
      LLM_CHECK_MSG((packed[static_cast<std::size_t>(b)] & 15) == 8,
                    "младшая половина байта " << b << " не нейтральна");
    }
  }
  // Масштаб считается по пяти значениям, а не по блоку из тридцати двух:
  // пик -2, масштаб 0.25.
  LLM_CHECK(scales[0] == 0.25f);
}

LLM_TEST(Int4, WeightsAreStoredColumnByColumn) {
  // Матрица (depth, width) лежит столбцами подряд по глубине. Элемент (in, out)
  // проверяется по его месту: столбец out начинается с байта out * row_bytes,
  // блок in / 32 — со смещением 16 байт на блок.
  const int64_t depth = 70;
  const int64_t width = 5;
  const llm::Tensor weight =
      random_tensor(llm::Shape({depth, width}), 7003, -1.0f, 1.0f);
  const llm::Int4Weights packed = llm::quantize_weights_int4(weight);
  LLM_CHECK_EQ(packed.depth, depth);
  LLM_CHECK_EQ(packed.width, width);
  const int64_t row_bytes = 3 * 16;  // три блока: 32 + 32 + 6
  LLM_CHECK_EQ(static_cast<int64_t>(packed.values.size()), width * row_bytes);
  LLM_CHECK_EQ(static_cast<int64_t>(packed.scales.size()), width * 3);
  for (int64_t out = 0; out < width; ++out) {
    std::vector<float> column(static_cast<std::size_t>(depth));
    for (int64_t in = 0; in < depth; ++in) column[in] = weight(in, out);
    std::vector<uint8_t> expected;
    std::vector<float> scales;
    quantize(column, &expected, &scales);
    for (int64_t b = 0; b < row_bytes; ++b) {
      LLM_CHECK_MSG(
          packed.values[static_cast<std::size_t>(out * row_bytes + b)] ==
              expected[static_cast<std::size_t>(b)],
          "столбец " << out << ", байт " << b);
    }
    for (int64_t s = 0; s < 3; ++s) {
      LLM_CHECK(packed.scales[static_cast<std::size_t>(out * 3 + s)] ==
                scales[static_cast<std::size_t>(s)]);
    }
  }
  // Размер: 0.625 байта на вес при полных блоках.
  const llm::Int4Weights full = llm::quantize_weights_int4(
      random_tensor(llm::Shape({64, 8}), 7004, -1.0f, 1.0f));
  LLM_CHECK_EQ(full.bytes(), 8 * 64 / 2 + 8 * 2 * 4);
}

namespace {

// Эталон произведения блока: цикл по месту элемента, без обращения к ядрам.
int32_t reference_block(const std::vector<int8_t>& a, int64_t begin,
                        const std::vector<uint8_t>& packed, int64_t block,
                        int64_t length) {
  int32_t total = 0;
  for (int64_t j = 0; j < length; ++j) {
    const uint8_t byte = packed[static_cast<std::size_t>(block * 16 + j % 16)];
    const int code = j < 16 ? (byte & 15) : (byte >> 4);
    total += static_cast<int32_t>(a[static_cast<std::size_t>(begin + j)]) *
             (code - 8);
  }
  return total;
}

}  // namespace

LLM_TEST(Int4, EveryKernelAgreesBitForBitWithTheReferenceOnEveryLength) {
  llm::Rng rng(7005);
  int count = 0;
  const llm::ops::Int4KernelChoice* kernels =
      llm::ops::all_int4_kernels(&count);
  LLM_CHECK(count >= 1);
  int checked_kernels = 0;
  // Если процессор умеет AVX2, векторное ядро обязано быть в таблице и быть
  // выбранным: иначе сверка ниже прошла бы по одному скалярному.
  if (llm::cpu_features().has_avx2_fma()) {
    int available = 0;
    for (int k = 0; k < count; ++k) available += kernels[k].available ? 1 : 0;
    LLM_CHECK_EQ(available, 2);
    LLM_CHECK(std::string(llm::ops::best_int4_kernel().name) == "AVX2");
  }
  for (int64_t depth : {1, 5, 31, 32, 33, 64, 100, 257}) {
    std::vector<float> weights(static_cast<std::size_t>(depth));
    for (float& v : weights) v = rng.uniform(-1.0f, 1.0f);
    std::vector<uint8_t> packed;
    std::vector<float> w_scales;
    quantize(weights, &packed, &w_scales);
    std::vector<int8_t> a(static_cast<std::size_t>(depth));
    for (int8_t& v : a)
      v = static_cast<int8_t>(static_cast<int>(rng.index(255)) - 127);
    std::vector<float> a_scales(w_scales.size());
    for (float& s : a_scales) s = rng.uniform(0.01f, 0.5f);

    // Эталон: блоки по возрастанию, множитель — (scale_a * scale_b) * сумма.
    float expected = 0.0f;
    for (int64_t block = 0; block < llm::quant_blocks(depth); ++block) {
      const int64_t length = std::min<int64_t>(32, depth - block * 32);
      const int32_t product =
          reference_block(a, block * 32, packed, block, length);
      expected = expected + a_scales[block] * w_scales[block] *
                                static_cast<float>(product);
    }
    for (int k = 0; k < count; ++k) {
      if (!kernels[k].available) continue;
      const float actual = kernels[k].kernel.dot_row(
          a.data(), a_scales.data(), packed.data(), w_scales.data(), depth);
      LLM_CHECK_MSG(actual == expected,
                    "ядро " << kernels[k].kernel.name << ", глубина " << depth
                            << ": " << actual << " против " << expected);
      if (depth == 257) ++checked_kernels;
    }
  }
  LLM_CHECK(checked_kernels >= 1);
}

LLM_TEST(Int4, EveryKernelHandlesTheLargestPossibleBlockSum) {
  // Наибольшая по модулю сумма блока: активации -128... нет, квантованные
  // активации лежат в [-127, 127], веса -8..7. Наибольший модуль даёт 127 при
  // коде 0 (-8): 32 * 127 * 8 = 32 512. Целое точно, и все ядра обязаны дать
  // его же.
  std::vector<float> weights(32, -1.0f);
  weights[0] = 8.0f;  // пик +8: масштаб -1, остальные -1 -> код 8 + 1 = 9...
  // Нужны коды 0 у всех: пик -8 у каждого, поэтому значения все -8.
  for (float& v : weights) v = -8.0f;
  std::vector<uint8_t> packed;
  std::vector<float> w_scales;
  quantize(weights, &packed, &w_scales);
  for (int j = 0; j < 32; ++j) LLM_CHECK_EQ(code_by_layout(packed, j), 0);
  const std::vector<int8_t> a(32, 127);
  const std::vector<float> a_scales(1, 1.0f);
  int count = 0;
  const llm::ops::Int4KernelChoice* kernels =
      llm::ops::all_int4_kernels(&count);
  for (int k = 0; k < count; ++k) {
    if (!kernels[k].available) continue;
    const float actual = kernels[k].kernel.dot_row(
        a.data(), a_scales.data(), packed.data(), w_scales.data(), 32);
    // scale_b = -8 / -8 = 1, сумма 32 * 127 * (0 - 8).
    LLM_CHECK_MSG(actual == -32512.0f,
                  "ядро " << kernels[k].kernel.name << ": " << actual);
  }
}

LLM_TEST(Int4, MatmulFollowsTheContractItDeclares) {
  // Матричное произведение собирается в тесте из тех же частей по определению:
  // активации квантуются строкой (восемь разрядов), блоки идут по возрастанию.
  const int64_t m = 5;
  const int64_t k = 70;
  const int64_t n = 9;
  const llm::Tensor a = random_tensor(llm::Shape({m, k}), 7006, -2.0f, 2.0f);
  const llm::Tensor weight =
      random_tensor(llm::Shape({k, n}), 7007, -1.0f, 1.0f);
  const llm::Int4Weights packed = llm::quantize_weights_int4(weight);
  const llm::Tensor actual = llm::ops::matmul_int4(a, packed.matrix());
  LLM_CHECK(actual.shape() == llm::Shape({m, n}));

  const int64_t blocks = llm::quant_blocks(k);
  const int64_t row_bytes = llm::int4_row_bytes(k);
  double worst_float = 0.0;
  double spread = 0.0;
  for (int64_t row = 0; row < m; ++row) {
    std::vector<float> source(static_cast<std::size_t>(k));
    for (int64_t i = 0; i < k; ++i) source[i] = a(row, i);
    std::vector<int8_t> a_values(static_cast<std::size_t>(k));
    std::vector<float> a_scales(static_cast<std::size_t>(blocks));
    llm::quantize_row_int8(source.data(), k, a_values.data(), a_scales.data());
    for (int64_t column = 0; column < n; ++column) {
      std::vector<uint8_t> w_codes(
          packed.values.begin() + column * row_bytes,
          packed.values.begin() + (column + 1) * row_bytes);
      float expected = 0.0f;
      for (int64_t block = 0; block < blocks; ++block) {
        const int64_t length = std::min<int64_t>(32, k - block * 32);
        const int32_t product =
            reference_block(a_values, block * 32, w_codes, block, length);
        expected = expected + a_scales[block] *
                                  packed.scales[column * blocks + block] *
                                  static_cast<float>(product);
      }
      LLM_CHECK_MSG(actual(row, column) == expected,
                    "элемент (" << row << ", " << column << ")");
      // Близость к обычному произведению: по величине.
      double reference = 0.0;
      for (int64_t i = 0; i < k; ++i)
        reference += static_cast<double>(a(row, i)) * weight(i, column);
      worst_float = std::max(worst_float, std::fabs(reference - expected));
      spread = std::max(spread, std::fabs(reference));
    }
  }
  std::printf(
      "  matmul_int4 против float: наибольшее отклонение %.3g при размахе "
      "%.3g\n",
      worst_float, spread);
  LLM_CHECK_MSG(spread > 0.5, "результат мал для проверки");
  LLM_CHECK_MSG(worst_float < 0.2 * spread,
                "отклонение от float слишком велико");
}

LLM_TEST(Int4, MatmulIsBitIdenticalWhateverTheKernelAndThreadCount) {
  const llm::Tensor a = random_tensor(llm::Shape({3, 4, 96}), 7008);
  const llm::Tensor weight = random_tensor(llm::Shape({96, 40}), 7009);
  const llm::Int4Weights packed = llm::quantize_weights_int4(weight);
  llm::Tensor base;
  {
    const WidthGuard guard(1);
    int count = 0;
    const llm::ops::Int4KernelChoice* kernels =
        llm::ops::all_int4_kernels(&count);
    llm::ops::force_int4_kernel(&kernels[0].kernel);  // скалярное
    base = llm::ops::matmul_int4(a, packed.matrix());
    llm::ops::force_int4_kernel(nullptr);
  }
  LLM_CHECK(base.shape() == llm::Shape({3, 4, 40}));
  const WidthGuard guard(4);
  const llm::Tensor many = llm::ops::matmul_int4(a, packed.matrix());
  for (int64_t i = 0; i < base.numel(); ++i) {
    LLM_CHECK_MSG(base.data()[i] == many.data()[i], "элемент " << i);
  }
}

namespace {

double spread_of(const llm::Tensor& t) {
  float low = t.data()[0];
  float high = t.data()[0];
  for (int64_t i = 0; i < t.numel(); ++i) {
    low = std::min(low, t.data()[i]);
    high = std::max(high, t.data()[i]);
  }
  return static_cast<double>(high) - low;
}

double worst_difference(const llm::Tensor& a, const llm::Tensor& b) {
  double worst = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i) {
    worst = std::max(worst,
                     std::fabs(static_cast<double>(a.data()[i]) - b.data()[i]));
  }
  return worst;
}

bool bitwise_equal(const llm::Tensor& a, const llm::Tensor& b) {
  if (a.numel() != b.numel()) return false;
  for (int64_t i = 0; i < a.numel(); ++i)
    if (a.data()[i] != b.data()[i]) return false;
  return true;
}

}  // namespace

LLM_TEST(Int4Model, LinearUsesQuantizedPathOnlyForFewRowsAndDropsInt8) {
  // Порог записан числом, а не прочитан из константы (так сделано и у int8):
  // 2 — как у восьми разрядов, замер apps/bench_int4 его подтвердил.
  LLM_CHECK_EQ(llm::nn::kInt4MaxRows, static_cast<int64_t>(2));
  llm::Rng rng(7101);
  Linear plain(70, 9, 0.5f, &rng);
  Linear packed = plain;
  const int64_t bytes = packed.pack_int4();
  LLM_CHECK_EQ(bytes, 9 * 3 * 16 + 9 * 3 * 4);
  LLM_CHECK(packed.uses_int4() && !packed.uses_int8() && !plain.uses_int4());

  {
    const llm::autograd::NoGradGuard no_grad;
    for (int64_t rows = 1; rows <= 6; ++rows) {
      const llm::Tensor input = random_tensor(
          llm::Shape({rows, 70}), 7102 + static_cast<uint64_t>(rows));
      const llm::Tensor expected = plain.forward(Var::constant(input)).value();
      const llm::Tensor actual = packed.forward(Var::constant(input)).value();
      if (rows <= 2) {
        LLM_CHECK_MSG(
            !bitwise_equal(expected, actual),
            "при " << rows << " строках квантованный путь не включился");
        std::printf("  q4, Linear, %lld строк: отклонение %.3f размаха\n",
                    static_cast<long long>(rows),
                    worst_difference(expected, actual) / spread_of(expected));
        LLM_CHECK_MSG(
            worst_difference(expected, actual) < 0.35 * spread_of(expected),
            "при " << rows << " строках отклонение слишком велико");
      } else {
        LLM_CHECK_MSG(bitwise_equal(expected, actual),
                      "при " << rows << " строках квантованный путь включился");
      }
    }
  }

  // Лента включена (по умолчанию) — float, как у int8: градиент считается по
  // тем же числам, что и прямой проход.
  LLM_CHECK(llm::autograd::grad_enabled());
  const llm::Tensor input = random_tensor(llm::Shape({1, 70}), 7110);
  LLM_CHECK(bitwise_equal(plain.forward(Var::constant(input)).value(),
                          packed.forward(Var::constant(input)).value()));

  // pack_int8 вытесняет четырёхразрядную копию, и наоборот.
  packed.pack_int8();
  LLM_CHECK(packed.uses_int8() && !packed.uses_int4());
  packed.pack_int4();
  LLM_CHECK(packed.uses_int4() && !packed.uses_int8());
}

LLM_TEST(Int4Model, BiasIsAddedAfterTheQuantizedProduct) {
  llm::Rng rng(7120);
  Linear biased(48, 7, 0.5f, &rng, true);
  Linear packed = biased;
  packed.pack_int4();
  std::vector<llm::nn::NamedParameter> params;
  biased.collect("l", &params);
  llm::Tensor& bias = params.back().value->value();
  LLM_CHECK(params.back().name == "l.bias");
  for (int64_t i = 0; i < bias.numel(); ++i) bias.data()[i] = 0.5f * (i + 1);
  // collect() объявляет копии недействительными: пакуем заново после правки.
  packed = biased;
  packed.pack_int4();
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor input = random_tensor(llm::Shape({1, 48}), 7121);
  const llm::Tensor with_bias = packed.forward(Var::constant(input)).value();
  const llm::Tensor product = llm::ops::matmul_int4(input, [&]() {
    static llm::Int4Weights keep;
    std::vector<llm::nn::NamedParameter> all;
    biased.collect("l", &all);
    keep = llm::quantize_weights_int4(all[0].value->value());
    return keep.matrix();
  }());
  for (int64_t i = 0; i < with_bias.numel(); ++i) {
    LLM_CHECK_MSG(with_bias.data()[i] == product.data()[i] + bias.data()[i],
                  "элемент " << i);
  }
}

LLM_TEST(Int4Model, QuantizedCopyIsDroppedWhereTheWeightCanChange) {
  // Копия расходится с весом молча, поэтому сбрасывается везде, где вес может
  // измениться: при выдаче изменяемых ссылок (collect) и при вплавлении
  // адаптера. Тот же порядок событий, что у int8: упаковать, навесить адаптер,
  // вплавить.
  llm::Rng rng(7130);
  Linear layer(40, 6, 0.5f, &rng);
  layer.pack_int4();
  LLM_CHECK(layer.uses_int4());
  layer.enable_lora(4, 8.0f, &rng);
  LLM_CHECK_MSG(!layer.uses_int4(), "адаптер не отключил квантованный путь");
  layer.merge_lora();
  LLM_CHECK_MSG(!layer.uses_int4(),
                "после вплавления осталась копия, снятая до него");

  layer.pack_int4();
  LLM_CHECK(layer.uses_int4());
  std::vector<llm::nn::NamedParameter> kept;
  layer.collect("l", &kept, llm::nn::Prepared::kKeep);
  LLM_CHECK_MSG(layer.uses_int4(),
                "чтение параметров без изменений сбросило копию");
  std::vector<llm::nn::NamedParameter> released;
  layer.collect("l", &released);
  LLM_CHECK_MSG(!layer.uses_int4(),
                "выдача изменяемых ссылок не сбросила копию");
}

LLM_TEST(Int4Model, DecodingStaysCloseToFloatAndTiedHeadIsQuantised) {
  ModelConfig base;
  base.vocab_size = 96;
  base.d_model = 64;
  base.n_layers = 2;
  base.n_heads = 4;
  base.n_kv_heads = 2;
  base.max_seq_len = 32;
  base.ffn_hidden = 128;
  base.validate();
  ModelConfig untied = base;
  untied.tie_embeddings = false;
  untied.validate();
  ModelConfig biased = base;
  biased.qk_norm = true;
  biased.attention_qkv_bias = true;
  biased.validate();

  const ModelConfig configs[] = {base, untied, biased};
  double overall = 0.0;
  for (int c = 0; c < 3; ++c) {
    Model plain(configs[c], 100);
    Model packed(configs[c], 100);
    const int64_t bytes = packed.pack_int4();
    LLM_CHECK(bytes > 0);
    const llm::autograd::NoGradGuard no_grad;
    llm::nn::KvCache cache_plain(configs[c], 1);
    llm::nn::KvCache cache_packed(configs[c], 1);
    bool differs = false;
    for (int step = 0; step < 12; ++step) {
      const std::vector<int32_t> id(1, static_cast<int32_t>((step * 7) % 96));
      const llm::Tensor a =
          plain.forward_last(id, 1, 1, cache_plain.length(), &cache_plain)
              .value();
      const llm::Tensor b =
          packed.forward_last(id, 1, 1, cache_packed.length(), &cache_packed)
              .value();
      const double ratio = worst_difference(a, b) / spread_of(a);
      overall = std::max(overall, ratio);
      LLM_CHECK_MSG(ratio < 0.3, "конфигурация "
                                     << c << ", шаг " << step
                                     << ": логиты ушли от float: " << ratio);
      differs = differs || !bitwise_equal(a, b);
    }
    LLM_CHECK_MSG(differs,
                  "конфигурация " << c << ": квантованный путь не включился");
  }
  std::printf(
      "  q4, декодирование: наибольшее отклонение логита %.3f размаха\n",
      overall);
}

LLM_TEST(Int4Model, PackBytesAreSmallerThanInt8ByTheFactorItPromises) {
  ModelConfig config;
  config.vocab_size = 96;
  config.d_model = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 32;
  config.ffn_hidden = 128;
  config.validate();
  Model a(config, 5);
  Model b(config, 5);
  const int64_t four = a.pack_int4();
  const int64_t eight = b.pack_int8();
  std::printf("  q4: %lld байт против %lld у int8 (%.3f)\n",
              static_cast<long long>(four), static_cast<long long>(eight),
              static_cast<double>(four) / static_cast<double>(eight));
  // Глубины кратны 32: блок 20 байт против 36. Отношение ровно 20/36.
  LLM_CHECK_EQ(four * 36, eight * 20);
}

LLM_TEST(Int4Model, EveryKindOfLayerPacksTheSameMatricesAsInt8) {
  // Глубины всех матриц кратны 32, поэтому байты четырёх разрядов относятся к
  // байтам восьми ровно как 20 к 36, если упакован ТОТ ЖЕ набор матриц. Любая
  // забытая в цепочке pack_int4 проекция ломает равенство.
  std::vector<ModelConfig> configs;
  ModelConfig hybrid;
  hybrid.vocab_size = 64;
  hybrid.d_model = 32;
  hybrid.n_layers = 2;
  hybrid.n_heads = 2;
  hybrid.n_kv_heads = 1;
  hybrid.max_seq_len = 16;
  hybrid.ffn_hidden = 64;
  hybrid.full_attention_period = 2;
  hybrid.validate();
  configs.push_back(hybrid);
  ModelConfig recurrent = hybrid;
  recurrent.linear_kind = llm::nn::LinearKind::kRgLru;
  recurrent.validate();
  configs.push_back(recurrent);
  ModelConfig sparse = hybrid;
  sparse.full_attention_period = 0;
  sparse.moe_experts = 4;
  sparse.moe_experts_per_token = 2;
  sparse.moe_hidden = 32;
  sparse.moe_shared_hidden = 32;
  sparse.moe_period = 1;
  sparse.validate();
  configs.push_back(sparse);
  ModelConfig latent = hybrid;
  latent.full_attention_period = 0;
  latent.n_kv_heads = 2;
  latent.mla_kv_rank = 32;
  latent.mla_q_rank = 32;
  latent.mla_nope_dim = 16;
  latent.mla_rope_dim = 16;
  latent.mla_value_dim = 16;
  latent.validate();
  configs.push_back(latent);
  ModelConfig dense = hybrid;
  dense.full_attention_period = 0;
  configs.push_back(dense);

  for (std::size_t c = 0; c < configs.size(); ++c) {
    Model a(configs[c], 9);
    Model b(configs[c], 9);
    const int64_t four = a.pack_int4();
    const int64_t eight = b.pack_int8();
    LLM_CHECK_MSG(four * 36 == eight * 20,
                  "конфигурация " << c << ": " << four << " и " << eight
                                  << " байт не в отношении 20 к 36");
  }
}

LLM_TEST(Int4Model, TiedHeadIsQuantisedAndDroppedWhenWeightsAreHanded) {
  ModelConfig config;
  config.vocab_size = 96;
  config.d_model = 64;
  config.n_layers = 1;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 16;
  config.ffn_hidden = 128;
  config.validate();
  Model plain(config, 3);
  Model packed(config, 3);
  packed.pack_int4();

  // Выходная проекция при связанных эмбеддингах — квантованная таблица: логиты
  // побитово равны произведению на явно квантованную транспонированную
  // таблицу.
  llm::Tensor table;
  {
    std::vector<llm::nn::NamedParameter> params = plain.parameters();
    LLM_CHECK(params[0].name == "token_embedding");
    table = params[0].value->value();
  }
  const llm::Int4Weights head =
      llm::quantize_weights_int4(table.transpose(0, 1));
  const llm::Tensor hidden = random_tensor(llm::Shape({1, 1, 64}), 7201);
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor via_model =
      packed.output_logits(Var::constant(hidden)).value();
  const llm::Tensor expected = llm::ops::matmul_int4(hidden, head.matrix());
  LLM_CHECK(bitwise_equal(via_model, expected));
  LLM_CHECK(!bitwise_equal(via_model,
                           plain.output_logits(Var::constant(hidden)).value()));

  // Порог по строкам у выходной проекции: до двух строк — квантованная, с тремя
  // — float (число записано, а не прочитано из константы).
  const llm::Tensor three = random_tensor(llm::Shape({1, 3, 64}), 7202);
  LLM_CHECK(bitwise_equal(packed.output_logits(Var::constant(three)).value(),
                          plain.output_logits(Var::constant(three)).value()));
  const llm::Tensor two = random_tensor(llm::Shape({1, 2, 64}), 7203);
  LLM_CHECK(!bitwise_equal(packed.output_logits(Var::constant(two)).value(),
                           plain.output_logits(Var::constant(two)).value()));

  // Вес выдан наружу на изменение — копия объявлена недействительной, и
  // проекция снова считается по float.
  packed.parameters();
  LLM_CHECK(bitwise_equal(packed.output_logits(Var::constant(hidden)).value(),
                          plain.output_logits(Var::constant(hidden)).value()));
}

// --- WeightStorage::kInt4Only: матрицы только в четырёх разрядах ---

namespace {

ModelConfig four_bit_config(bool tied) {
  ModelConfig config;
  config.vocab_size = 96;
  config.d_model = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 32;
  config.ffn_hidden = 128;
  config.tie_embeddings = tied;
  config.validate();
  return config;
}

// Кладёт веса float-модели в слоты модели без float-матриц, как делает
// загрузчик: матрицы квантуются на лету.
void load_from(Model* target, Model* source) {
  std::vector<llm::nn::NamedParameter> slots = target->weight_slots();
  std::vector<llm::nn::NamedParameter> values = source->parameters();
  LLM_CHECK_EQ(slots.size(), values.size());
  for (std::size_t i = 0; i < slots.size(); ++i) {
    LLM_CHECK(slots[i].name == values[i].name);
    llm::nn::assign_weight(slots[i], values[i].value->value(), slots[i].name);
  }
  target->finish_loading();
}

}  // namespace

LLM_TEST(Int4Only, MatricesAreOnlyFourBitAndDecodeLikePackInt4) {
  for (int tied = 0; tied < 2; ++tied) {
    const ModelConfig config = four_bit_config(tied == 1);
    Model reference(config, 41);
    Model only(config, 42, llm::nn::WeightStorage::kInt4Only);
    LLM_CHECK(only.weights_quantized_only() && only.weights_four_bit());
    load_from(&only, &reference);

    // Слоты: у каждой матрицы четырёхразрядное хранилище и никакого float.
    int64_t matrices = 0;
    for (const llm::nn::NamedParameter& slot : only.weight_slots()) {
      if (slot.quantized4 != nullptr) {
        LLM_CHECK(slot.quantized == nullptr && slot.value == nullptr);
        ++matrices;
      } else {
        LLM_CHECK(slot.value != nullptr);
      }
    }
    // 2 слоя по 7 матриц и, у несвязанных эмбеддингов, голова.
    LLM_CHECK_EQ(matrices, static_cast<int64_t>(tied == 1 ? 14 : 15));
    only.finish_loading();

    // Те же числа, что у float-модели после pack_int4: хранилище побитово то
    // же, ядро то же. Один токен — строк не больше порога у обеих (у связанной
    // головы тоже).
    const int64_t packed_bytes = reference.pack_int4();
    const std::vector<int32_t> one = {7};
    const llm::autograd::NoGradGuard no_grad;
    const llm::Tensor want = reference.forward(one, 1, 1).value().contiguous();
    const llm::Tensor got = only.forward(one, 1, 1).value().contiguous();
    LLM_CHECK_MSG(bitwise_equal(want, got),
                  "tied=" << tied << ": логиты не совпали с pack_int4");
    // Вместимость: pack_int4 возвращает размер четырёхразрядных матриц и у
    // модели kInt4Only (она же единственная копия).
    LLM_CHECK_EQ(only.pack_int4(), packed_bytes);

    // Байты: матрицы 20 байт на 32 веса, остальное float.
    const llm::nn::Model::WeightBytes bytes = only.weight_bytes();
    LLM_CHECK_EQ(bytes.quantized_bytes, packed_bytes);
    LLM_CHECK_GT(bytes.float_bytes, static_cast<int64_t>(96 * 64 * 4 - 1));
  }
}

LLM_TEST(Int4Only, ManyRowsGoThroughRestoredWeightsAndAgreeWithFloatOfThem) {
  const ModelConfig config = four_bit_config(false);
  Model reference(config, 51);
  Model only(config, 52, llm::nn::WeightStorage::kInt4Only);
  load_from(&only, &reference);

  // Эталон — float-модель с теми же значениями, что восстанавливаются из
  // четырёх разрядов: матрицы заменяются на dequantize(quantize(w)).
  Model restored(config, 53);
  {
    std::vector<llm::nn::NamedParameter> from = reference.parameters();
    std::vector<llm::nn::NamedParameter> into = restored.parameters();
    for (std::size_t i = 0; i < from.size(); ++i) {
      const llm::Tensor& w = from[i].value->value();
      llm::Tensor& out = into[i].value->value();
      const bool matrix = w.rank() == 2 && w.dim(0) != config.vocab_size;
      if (!matrix) {
        std::copy(w.data(), w.data() + w.numel(), out.data());
        continue;
      }
      const llm::Int4Weights q = llm::quantize_weights_int4(w);
      const int64_t blocks = llm::quant_blocks(q.depth);
      std::vector<float> column(static_cast<std::size_t>(q.depth));
      for (int64_t o = 0; o < q.width; ++o) {
        llm::dequantize_row_int4(
            q.values.data() + o * llm::int4_row_bytes(q.depth),
            q.scales.data() + o * blocks, q.depth, column.data());
        for (int64_t k = 0; k < q.depth; ++k) {
          out(k, o) = column[static_cast<std::size_t>(k)];
        }
      }
    }
  }
  // Порог записан числом, а не прочитан из константы: 32 строки — целочисленный
  // путь, 34 — веса восстанавливаются кусками.
  LLM_CHECK_EQ(llm::nn::kInt4OnlyMaxRows, static_cast<int64_t>(32));
  const llm::autograd::NoGradGuard no_grad;
  const auto run = [&](Model* model, int64_t batch, int64_t seq) {
    std::vector<int32_t> ids;
    for (int64_t i = 0; i < batch * seq; ++i) {
      ids.push_back(static_cast<int32_t>(3 + i % 50));
    }
    return model->forward(ids, batch, seq).value().contiguous();
  };
  const llm::Tensor want = run(&restored, 2, 17);
  const llm::Tensor got = run(&only, 2, 17);
  // Измерено: расхождения нет вовсе. Куски GEMM по столбцам считают каждый
  // столбец тем же порядком суммирования, что и целая матрица.
  LLM_CHECK_MSG(bitwise_equal(want, got),
                "расхождение " << worst_difference(want, got));
  // На пороге включился целочисленный путь: результат уже не тот, что у float
  // от восстановленных весов (активации квантуются в восемь разрядов).
  LLM_CHECK(!bitwise_equal(run(&restored, 2, 16), run(&only, 2, 16)));
}

LLM_TEST(Int4Only, RefusesWhatNeedsFloatOrEightBitsAndReadsFloatCheckpoints) {
  const ModelConfig config = four_bit_config(false);
  Model reference(config, 61);
  Model only(config, 62, llm::nn::WeightStorage::kInt4Only);
  load_from(&only, &reference);
  LLM_EXPECT_THROWS(only.pack_int8());
  LLM_EXPECT_THROWS(only.parameters());
  LLM_EXPECT_THROWS(only.pack_half());
  // Градиента до весов нет.
  const std::vector<int32_t> ids = {1, 2};
  LLM_EXPECT_THROWS(only.forward(ids, 1, 2));

  // Чекпоинта .llmq у такой модели нет: записать нельзя, и квантованный файл в
  // неё не читается.
  const std::string eight_path = "/tmp/llm_int4only_eight.llmq";
  const std::string float_path = "/tmp/llm_int4only_float.llm";
  LLM_EXPECT_THROWS(
      llm::serialize::save_quantized_checkpoint(eight_path, &only, 0));
  Model eight(config, 63, llm::nn::WeightStorage::kInt8Only);
  load_from(&eight, &reference);
  llm::serialize::save_quantized_checkpoint(eight_path, &eight, 0);
  Model target(config, 64, llm::nn::WeightStorage::kInt4Only);
  LLM_EXPECT_THROWS(llm::serialize::load_checkpoint(eight_path, &target));

  // Обычный float-файл читается, матрицы квантуются в четыре разряда ровно как
  // при загрузке из весов.
  llm::serialize::save_checkpoint(float_path, &reference, 5);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(float_path, &target),
               static_cast<int64_t>(5));
  const std::vector<llm::nn::NamedParameter> a = only.weight_slots();
  const std::vector<llm::nn::NamedParameter> b = target.weight_slots();
  int64_t compared = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].quantized4 == nullptr) {
      continue;
    }
    LLM_CHECK(b[i].quantized4 != nullptr);
    LLM_CHECK_MSG(a[i].quantized4->values == b[i].quantized4->values &&
                      a[i].quantized4->scales == b[i].quantized4->scales,
                  a[i].name);
    ++compared;
  }
  LLM_CHECK_GT(compared, 14);
  std::remove(eight_path.c_str());
  std::remove(float_path.c_str());
}

LLM_TEST(Int4Only, TableInFourBitsIsRefusedBecauseNoModeProducesIt) {
  llm::Int4Weights storage;
  llm::nn::NamedParameter slot;
  slot.name = "table";
  slot.quantized4 = &storage;
  slot.depth = 32;
  slot.width = 4;
  slot.rows = true;
  LLM_EXPECT_THROWS(llm::nn::assign_weight(
      slot, llm::Tensor::zeros(llm::Shape({4, 32})), "тест"));
  // Обычный слот-матрица того же размера принимает.
  slot.rows = false;
  llm::nn::assign_weight(slot, llm::Tensor::zeros(llm::Shape({32, 4})), "тест");
  LLM_CHECK_EQ(storage.width, static_cast<int64_t>(4));
}
