// Чтение файлов GGUF (формат llama.cpp / Ollama).
//
// Устройство файла:
//
//   заголовок: magic "GGUF", версия, число тензоров, число пар метаданных
//   метаданные: ключ -> типизированное значение (число, строка, массив, ...)
//   описания тензоров: имя, размерности, тип GGML, смещение от начала данных
//   выравнивание до general.alignment (по умолчанию 32)
//   данные тензоров — в сжатом/квантованном виде, как их хранит GGML
//
// Читатель отдаёт метаданные и описания тензоров без загрузки всего файла в
// память, а сам тензор деквантует в обычный float32-Tensor проекта. Размерности
// GGUF хранятся в порядке GGML (ne[0] — внутренняя, непрерывная ось); здесь они
// переворачиваются в форму нашего Tensor, у которой непрерывна последняя ось.
// Поэтому двумерный линейный вес GGUF (ne0=вход, ne1=выход) превращается в
// тензор формы (выход, вход) — ту же раскладку, что у safetensors HuggingFace.
//
// Поддержаны типы F32, F16, BF16, F64 и распространённые квантованные типы
// GGML: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
// Q8_K. Незнакомый или неподдержанный тип — отказ с именем тензора и номером
// типа, а не чтение мусора.

#ifndef LLM_SERIALIZE_GGUF_H_
#define LLM_SERIALIZE_GGUF_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/tensor.h"

namespace llm {
namespace serialize {

enum class GgufValueType : uint32_t {
  kUint8 = 0,
  kInt8 = 1,
  kUint16 = 2,
  kInt16 = 3,
  kUint32 = 4,
  kInt32 = 5,
  kFloat32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kUint64 = 10,
  kInt64 = 11,
  kFloat64 = 12,
};

enum class GgufType : uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kF64 = 28,
  kBF16 = 30,
};

// Имя типа GGML (для вывода); для незнакомого номера — "неизвестный(N)".
std::string gguf_type_name(GgufType type);

// Число элементов в одном блоке типа и размер блока в байтах. Для
// неподдержанных типов обе величины нулевые.
uint64_t gguf_block_elements(GgufType type);
uint64_t gguf_block_bytes(GgufType type);

struct GgufValue {
  GgufValueType type = GgufValueType::kUint8;
  bool boolean = false;
  int64_t signed_value = 0;
  uint64_t unsigned_value = 0;
  double float_value = 0.0;
  std::string string_value;
  std::vector<GgufValue> array_value;

  bool is_array() const { return type == GgufValueType::kArray; }
  bool is_string() const { return type == GgufValueType::kString; }

  size_t array_size() const { return array_value.size(); }
  const GgufValue& at(size_t index) const;

  bool as_bool() const;
  int64_t as_int64() const;
  uint64_t as_uint64() const;
  double as_double() const;
  const std::string& as_string() const;

  // Короткое представление для вывода (большие массивы обрезаются).
  std::string summary(size_t max_items = 8) const;
};

struct GgufTensorInfo {
  std::string name;
  // Размерности в порядке GGUF/GGML: dims[0] — непрерывная ось (ne0).
  std::vector<uint64_t> dims;
  GgufType type = GgufType::kF32;
  // Смещение от начала области данных (data_offset).
  uint64_t offset = 0;

  uint64_t numel() const;
  // Размер в файле в байтах; 0 для неподдержанного типа.
  uint64_t nbytes() const;
  // Форма нашего Tensor: размерности GGUF в обратном порядке.
  Shape shape() const;
};

class GgufFile {
 public:
  GgufFile() {}

  // Читает заголовок, метаданные и описания тензоров. Данные тензоров не
  // загружаются до вызова read_tensor.
  static GgufFile load(const std::string& path);

  uint32_t version() const { return version_; }
  uint64_t alignment() const { return alignment_; }
  uint64_t data_offset() const { return data_offset_; }
  uint64_t file_size() const { return file_size_; }
  const std::string& path() const { return path_; }

  const std::vector<std::pair<std::string, GgufValue>>& metadata() const {
    return metadata_;
  }
  bool has_metadata(const std::string& key) const;
  const GgufValue* find_metadata(const std::string& key) const;
  const GgufValue& metadata_at(const std::string& key) const;

  std::string get_string(const std::string& key) const;
  uint64_t get_uint(const std::string& key, uint64_t fallback) const;
  double get_number(const std::string& key, double fallback) const;
  bool get_bool(const std::string& key, bool fallback) const;

  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  bool has_tensor(const std::string& name) const;
  const GgufTensorInfo& tensor(const std::string& name) const;

  // Читает и деквантует тензор в float32-Tensor (форма — см. GgufTensorInfo).
  Tensor read_tensor(const std::string& name) const;

 private:
  std::string path_;
  uint32_t version_ = 0;
  uint64_t alignment_ = 32;
  uint64_t data_offset_ = 0;
  uint64_t file_size_ = 0;
  std::vector<std::pair<std::string, GgufValue>> metadata_;
  std::vector<GgufTensorInfo> tensors_;
};

// Деквантование сырых байтов блока(ов) в float32-Tensor заданной формы
// (форма — в нашем порядке, то есть размерности GGUF задом наперёд). Открыто
// ради тестов: ошибка в раскладке квантов даёт правдоподобные, но неверные
// веса, и проверять её надо на заведомо известных блоках.
Tensor dequantize_gguf_tensor(GgufType type, const std::vector<uint64_t>& dims,
                              const uint8_t* data, size_t size);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_GGUF_H_
