// Блочные форматы квантования ggml (GGUF): разворачивание в float.
//
// Источники (прочитаны): ggml/src/ggml-common.h (структуры блоков) и
// ggml/src/ggml-quants.c (dequantize_row_*) из llama.cpp, а размеры блоков —
// GGML_QUANT_SIZES в gguf-py/gguf/constants.py. Читаются Q4_0, Q4_1, Q5_0,
// Q5_1, Q8_0 и K-кванты Q2_K..Q6_K, а также F32, F16, BF16. IQ-типы, TQ, MXFP4
// и прочие — отказ с именем.

#ifndef LLM_SERIALIZE_GGML_QUANTS_H_
#define LLM_SERIALIZE_GGML_QUANTS_H_

#include <cstdint>
#include <string>

#include "core/int4.h"

namespace llm {
namespace serialize {

// Номера типов — enum ggml_type (ggml.h; перечень в docs/gguf.md).
enum class GgmlType : uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ2K = 10,
  kQ3K = 11,
  kQ4K = 12,
  kQ5K = 13,
  kQ6K = 14,
  kBf16 = 30,
};

// Читается ли тип; false — для остальных (в том числе незнакомых номеров).
bool ggml_type_supported(uint32_t type);

// Имя для сообщений (или "тип N").
std::string ggml_type_name(uint32_t type);

// Значений в блоке и байт на блок (у F32/F16/BF16 блок — одно значение).
int64_t ggml_block_values(GgmlType type);
int64_t ggml_block_bytes(GgmlType type);

// Байт под count значений; count обязан делиться на размер блока.
int64_t ggml_row_bytes(GgmlType type, int64_t count);

// Разворачивает count значений из данных в out. Порядок значений — как в
// dequantize_row_*: подряд по строке.
void ggml_dequantize(GgmlType type, const uint8_t* data, int64_t count,
                     float* out);

// Блоки Q4_0 строк длины columns (кратной 32) — в четырёхразрядное хранилище
// core/int4.h БЕЗ пересчёта: байты кодов копируются как есть, масштаб блока из
// половинного приводится к float. Устройство блока у нас то же (половинки
// байта, значение (код - 8) * масштаб; см. core/int4.h и ветку kQ4_0 в
// ggml_dequantize), поэтому значения после копирования ровно те, что дало бы
// ggml_dequantize. Строка файла — столбец хранилища (глубина columns).
Int4Weights ggml_q4_0_to_int4(const uint8_t* data, int64_t rows,
                              int64_t columns);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_GGML_QUANTS_H_
