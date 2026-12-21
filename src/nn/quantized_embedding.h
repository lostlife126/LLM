// Квантизованное хранение таблицы эмбеддингов (int8 / int4, per-row scale).
//
// Инженерная оптимизация памяти и размера чекпоинта для инференса/экспорта:
// таблица (vocab × d_model) хранится построчно в int8 или упакованном int4,
// для каждой строки хранится один float-scale. Деквантование возвращает
// обычный float Tensor для lookup/использования моделью. На обучение в fp32
// не влияет — число параметров и математика модели те же.
#ifndef LLM_NN_QUANTIZED_EMBEDDING_H_
#define LLM_NN_QUANTIZED_EMBEDDING_H_

#include <cstdint>
#include <vector>

#include "core/tensor.h"

namespace llm {
namespace nn {

class QuantizedEmbedding {
 public:
  QuantizedEmbedding() {}

  // table: (rows, cols), contiguous float32.
  static QuantizedEmbedding quantize_int8(const Tensor& table);
  static QuantizedEmbedding quantize_int4(const Tensor& table);

  // Восстанавливает таблицу float32 формы (rows, cols).
  Tensor dequantize() const;

  int64_t rows() const { return rows_; }
  int64_t cols() const { return cols_; }
  int bits() const { return bits_; }

  // Размер упакованных данных + per-row scales в байтах.
  int64_t bytes() const;

  // Сколько байт заняла бы исходная fp32-таблица.
  int64_t fp32_bytes() const {
    return rows_ * cols_ * static_cast<int64_t>(sizeof(float));
  }

 private:
  int64_t rows_ = 0;
  int64_t cols_ = 0;
  int bits_ = 0;
  // int8: rows*cols байт; int4: ceil(rows*cols/2) байт (две тетрады/байт).
  std::vector<uint8_t> packed_;
  std::vector<float> scales_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_QUANTIZED_EMBEDDING_H_
