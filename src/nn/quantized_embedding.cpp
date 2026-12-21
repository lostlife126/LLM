#include "nn/quantized_embedding.h"

#include <algorithm>
#include <cmath>

#include "core/check.h"

namespace llm {
namespace nn {

QuantizedEmbedding QuantizedEmbedding::quantize_int8(const Tensor& table) {
  LLM_CHECK_MSG(table.rank() == 2,
                "QuantizedEmbedding ждёт таблицу ранга 2, получено "
                    << table.shape());
  const Tensor dense = table.contiguous();
  QuantizedEmbedding result;
  result.rows_ = dense.shape().dim(0);
  result.cols_ = dense.shape().dim(1);
  result.bits_ = 8;
  result.scales_.resize(static_cast<std::size_t>(result.rows_));
  result.packed_.resize(static_cast<std::size_t>(result.rows_ * result.cols_));
  const float* src = dense.data();
  for (int64_t row = 0; row < result.rows_; ++row) {
    const float* row_ptr = src + row * result.cols_;
    float max_abs = 0.0f;
    for (int64_t col = 0; col < result.cols_; ++col) {
      max_abs = std::max(max_abs, std::fabs(row_ptr[col]));
    }
    const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
    result.scales_[static_cast<std::size_t>(row)] = scale;
    for (int64_t col = 0; col < result.cols_; ++col) {
      const long quantized =
          std::lround(row_ptr[col] / scale);
      const int clamped = static_cast<int>(std::max(-127L, std::min(127L, quantized)));
      result.packed_[static_cast<std::size_t>(row * result.cols_ + col)] =
          static_cast<uint8_t>(static_cast<int8_t>(clamped));
    }
  }
  return result;
}

QuantizedEmbedding QuantizedEmbedding::quantize_int4(const Tensor& table) {
  LLM_CHECK_MSG(table.rank() == 2,
                "QuantizedEmbedding ждёт таблицу ранга 2, получено "
                    << table.shape());
  const Tensor dense = table.contiguous();
  QuantizedEmbedding result;
  result.rows_ = dense.shape().dim(0);
  result.cols_ = dense.shape().dim(1);
  result.bits_ = 4;
  result.scales_.resize(static_cast<std::size_t>(result.rows_));
  const int64_t total = result.rows_ * result.cols_;
  result.packed_.assign(
      static_cast<std::size_t>((total + 1) / 2), static_cast<uint8_t>(0));
  const float* src = dense.data();
  for (int64_t row = 0; row < result.rows_; ++row) {
    const float* row_ptr = src + row * result.cols_;
    float max_abs = 0.0f;
    for (int64_t col = 0; col < result.cols_; ++col) {
      max_abs = std::max(max_abs, std::fabs(row_ptr[col]));
    }
    const float scale = max_abs > 0.0f ? max_abs / 7.0f : 1.0f;
    result.scales_[static_cast<std::size_t>(row)] = scale;
    for (int64_t col = 0; col < result.cols_; ++col) {
      const long quantized = std::lround(row_ptr[col] / scale);
      const int clamped = static_cast<int>(std::max(-7L, std::min(7L, quantized)));
      // Смещаем на 8: тетрада 1..15 (0 — зарезервировано, но допустимо).
      const uint8_t nibble = static_cast<uint8_t>(clamped + 8);
      const int64_t index = row * result.cols_ + col;
      const int64_t byte_index = index / 2;
      if ((index % 2) == 0) {
        result.packed_[static_cast<std::size_t>(byte_index)] |=
            static_cast<uint8_t>(nibble & 0x0F);
      } else {
        result.packed_[static_cast<std::size_t>(byte_index)] |=
            static_cast<uint8_t>((nibble & 0x0F) << 4);
      }
    }
  }
  return result;
}

Tensor QuantizedEmbedding::dequantize() const {
  LLM_CHECK_MSG(rows_ > 0 && cols_ > 0 && (bits_ == 8 || bits_ == 4),
                "QuantizedEmbedding не инициализирован");
  Tensor out = Tensor::uninitialized(Shape({rows_, cols_}));
  float* dst = out.data();
  for (int64_t row = 0; row < rows_; ++row) {
    const float scale = scales_[static_cast<std::size_t>(row)];
    float* row_out = dst + row * cols_;
    for (int64_t col = 0; col < cols_; ++col) {
      const int64_t index = row * cols_ + col;
      if (bits_ == 8) {
        const int8_t q =
            static_cast<int8_t>(packed_[static_cast<std::size_t>(index)]);
        row_out[col] = static_cast<float>(q) * scale;
      } else {
        const uint8_t byte =
            packed_[static_cast<std::size_t>(index / 2)];
        const uint8_t nibble =
            (index % 2) == 0 ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        row_out[col] = static_cast<float>(static_cast<int>(nibble) - 8) * scale;
      }
    }
  }
  return out;
}

int64_t QuantizedEmbedding::bytes() const {
  return static_cast<int64_t>(packed_.size()) +
         static_cast<int64_t>(scales_.size()) * static_cast<int64_t>(sizeof(float));
}

}  // namespace nn
}  // namespace llm
