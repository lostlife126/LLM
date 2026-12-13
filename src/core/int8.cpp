#include "core/int8.h"

#include <cmath>

#include "core/check.h"

namespace llm {

void quantize_row_int8(const float* source, int64_t count, int8_t* values,
                       float* scales) {
  LLM_CHECK_MSG(count >= 0, "длина строки отрицательна: " << count);
  const int64_t blocks = quant_blocks(count);
  for (int64_t block = 0; block < blocks; ++block) {
    const int64_t begin = block * kQuantBlock;
    const int64_t end =
        begin + kQuantBlock < count ? begin + kQuantBlock : count;

    float peak = 0.0f;
    for (int64_t i = begin; i < end; ++i) {
      const float magnitude = std::fabs(source[i]);
      if (magnitude > peak) {
        peak = magnitude;
      }
    }

    // Блок из одних нулей: масштаб нуль, значения нули. Делить было бы не на
    // что, а восстановление и так даст точные нули.
    if (peak == 0.0f) {
      scales[block] = 0.0f;
      for (int64_t i = begin; i < end; ++i) {
        values[i] = 0;
      }
      continue;
    }

    const float scale = peak / 127.0f;
    scales[block] = scale;
    // Умножается на обратное, а не делится: деление дороже умножения, а
    // разница в последнем разряде частного здесь ни на что не влияет —
    // результат всё равно округляется до целого.
    const float inverse = 127.0f / peak;
    for (int64_t i = begin; i < end; ++i) {
      const float level = std::round(source[i] * inverse);
      // Зажим недостижим, и сказать это честнее, чем оставить его выглядеть
      // рабочим. Для любого элемента блока |x| <= peak, а относительная
      // погрешность двух округлений (обратного и произведения) порядка 1e-7,
      // поэтому |x * inverse| не превосходит 127 плюс ничтожная доля, и
      // округление даёт 127, а не 128. Выйти за 127.5 произведение не может.
      // Строка остаётся сторожем на случай, если инвариант «масштаб посчитан
      // по этому же блоку» когда-нибудь нарушат: без неё это стало бы
      // переполнением int8, то есть тихой сменой знака. Тест на краю сетки
      // проверяет, что наибольший по модулю элемент попадает ровно на 127.
      const float clamped = level > 127.0f    ? 127.0f
                            : level < -127.0f ? -127.0f
                                              : level;
      values[i] = static_cast<int8_t>(clamped);
    }
  }
}

void dequantize_row_int8(const int8_t* values, const float* scales,
                         int64_t count, float* out) {
  const int64_t blocks = quant_blocks(count);
  for (int64_t block = 0; block < blocks; ++block) {
    const int64_t begin = block * kQuantBlock;
    const int64_t end =
        begin + kQuantBlock < count ? begin + kQuantBlock : count;
    const float scale = scales[block];
    for (int64_t i = begin; i < end; ++i) {
      out[i] = static_cast<float>(values[i]) * scale;
    }
  }
}

Int8Weights quantize_weights_int8(const Tensor& weight) {
  LLM_CHECK_MSG(weight.rank() == 2,
                "квантование веса ожидает ранг 2, получено " << weight.shape());
  Int8Weights result;
  result.depth = weight.dim(0);
  result.width = weight.dim(1);
  const int64_t blocks = quant_blocks(result.depth);
  result.values.assign(static_cast<std::size_t>(result.width * result.depth),
                       0);
  result.scales.assign(static_cast<std::size_t>(result.width * blocks), 0.0f);

  // Столбец собирается во временную строку, а потом квантуется целиком.
  // Квантовать прямо из тензора нельзя: квантование читает блок дважды —
  // сначала ищет максимум, потом делит, — а чтение с шагом в целую строку
  // дорого обходится и в первый раз, и во второй.
  std::vector<float> column(static_cast<std::size_t>(result.depth), 0.0f);
  for (int64_t out = 0; out < result.width; ++out) {
    for (int64_t in = 0; in < result.depth; ++in) {
      column[static_cast<std::size_t>(in)] = weight(in, out);
    }
    quantize_row_int8(column.data(), result.depth,
                      result.values.data() + out * result.depth,
                      result.scales.data() + out * blocks);
  }
  return result;
}

Int8Weights allocate_int8_weights(int64_t depth, int64_t width) {
  LLM_CHECK_MSG(depth >= 0 && width >= 0,
                "размеры хранилища отрицательны: " << depth << " x " << width);
  Int8Weights result;
  result.depth = depth;
  result.width = width;
  const int64_t blocks = quant_blocks(depth);
  result.values.assign(static_cast<std::size_t>(width * depth), 0);
  result.scales.assign(static_cast<std::size_t>(width * blocks), 0.0f);
  return result;
}

void quantize_rows_into(const Tensor& rows, int64_t first,
                        Int8Weights* target) {
  LLM_CHECK_MSG(
      rows.rank() == 2,
      "построчное квантование ожидает ранг 2, получено " << rows.shape());
  LLM_CHECK_MSG(rows.dim(1) == target->depth,
                "порция строк имеет длину " << rows.dim(1)
                                            << ", а хранилищу нужна глубина "
                                            << target->depth);
  LLM_CHECK_MSG(first >= 0 && first + rows.dim(0) <= target->width,
                "порция строк [" << first << ", " << first + rows.dim(0)
                                 << ") выходит за ширину хранилища "
                                 << target->width);
  const Tensor dense = rows.is_contiguous() ? rows : rows.contiguous();
  const int64_t blocks = quant_blocks(target->depth);
  for (int64_t row = 0; row < dense.dim(0); ++row) {
    const int64_t column = first + row;
    quantize_row_int8(dense.data() + row * target->depth, target->depth,
                      target->values.data() + column * target->depth,
                      target->scales.data() + column * blocks);
  }
}

Int8Weights quantize_rows_int8(const Tensor& rows) {
  LLM_CHECK_MSG(
      rows.rank() == 2,
      "построчное квантование ожидает ранг 2, получено " << rows.shape());
  Int8Weights result = allocate_int8_weights(rows.dim(1), rows.dim(0));
  quantize_rows_into(rows, 0, &result);
  return result;
}

}  // namespace llm
