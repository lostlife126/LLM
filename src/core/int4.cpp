#include "core/int4.h"

#include <cmath>

#include "core/check.h"

namespace llm {

void quantize_row_int4(const float* source, int64_t count, uint8_t* packed,
                       float* scales) {
  LLM_CHECK_MSG(count >= 0, "длина строки отрицательна: " << count);
  const int64_t blocks = quant_blocks(count);
  for (int64_t block = 0; block < blocks; ++block) {
    const int64_t begin = block * kQuantBlock;
    const int64_t length =
        begin + kQuantBlock < count ? kQuantBlock : count - begin;
    uint8_t* bytes = packed + block * kInt4BlockBytes;

    // Наибольшее по модулю значение со своим знаком. При равенстве модулей
    // побеждает первое: порядок обхода задан, и результат от него не зависит
    // ни от чего другого.
    float peak = 0.0f;
    for (int64_t i = 0; i < length; ++i) {
      if (std::fabs(source[begin + i]) > std::fabs(peak)) {
        peak = source[begin + i];
      }
    }

    // Все коды сначала 8 (нуль): так неполный блок получает нулевые хвостовые
    // половины, а блок из нулей — свои коды, без отдельной ветви записи.
    for (int64_t b = 0; b < kInt4BlockBytes; ++b) {
      bytes[b] = 0x88;
    }
    if (peak == 0.0f) {
      scales[block] = 0.0f;
      continue;
    }
    const float scale = peak / -8.0f;
    scales[block] = scale;
    const float inverse = -8.0f / peak;
    for (int64_t j = 0; j < length; ++j) {
      const float level = std::round(source[begin + j] * inverse) + 8.0f;
      // Зажим нужен с одной стороны: вес, противоположный пику по знаку и
      // равный ему по модулю, даёт 16 и срезается до 15. Нижняя сторона
      // недостижима (|x| <= |peak|, значит x * inverse >= -8 с точностью до
      // округления произведения), но граница стоит с обеих сторон: пусть
      // нарушенный инвариант станет срезом, а не записью за пределы
      // полубайта.
      const uint8_t code = static_cast<uint8_t>(
          level > 15.0f ? 15.0f : (level < 0.0f ? 0.0f : level));
      uint8_t& byte = bytes[j % kInt4BlockBytes];
      if (j < kInt4BlockBytes) {
        byte = static_cast<uint8_t>((byte & 0xF0) | code);
      } else {
        byte = static_cast<uint8_t>((byte & 0x0F) | (code << 4));
      }
    }
  }
}

void dequantize_row_int4(const uint8_t* packed, const float* scales,
                         int64_t count, float* out) {
  for (int64_t i = 0; i < count; ++i) {
    out[i] =
        static_cast<float>(int4_code(packed, i) - 8) * scales[i / kQuantBlock];
  }
}

Int4Weights quantize_weights_int4(const Tensor& weight) {
  LLM_CHECK_MSG(weight.rank() == 2,
                "квантование веса ожидает ранг 2, получено " << weight.shape());
  Int4Weights result;
  result.depth = weight.dim(0);
  result.width = weight.dim(1);
  const int64_t blocks = quant_blocks(result.depth);
  const int64_t row_bytes = int4_row_bytes(result.depth);
  result.values.assign(static_cast<std::size_t>(result.width * row_bytes), 0);
  result.scales.assign(static_cast<std::size_t>(result.width * blocks), 0.0f);
  // Столбец собирается во временную строку: чтение с шагом в целую строку
  // дорого, а квантование читает блок дважды (разбор у int8).
  std::vector<float> column(static_cast<std::size_t>(result.depth), 0.0f);
  for (int64_t out = 0; out < result.width; ++out) {
    for (int64_t in = 0; in < result.depth; ++in) {
      column[static_cast<std::size_t>(in)] = weight(in, out);
    }
    quantize_row_int4(column.data(), result.depth,
                      result.values.data() + out * row_bytes,
                      result.scales.data() + out * blocks);
  }
  return result;
}

}  // namespace llm
