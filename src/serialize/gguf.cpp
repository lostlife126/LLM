#include "serialize/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#include "core/check.h"
#include "serialize/safetensors.h"

namespace llm {
namespace serialize {
namespace {

const uint32_t kGgufMagic = 0x46554747u;  // "GGUF" в little-endian

uint16_t load_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) |
         static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint32_t load_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t load_u64(const uint8_t* p) {
  return static_cast<uint64_t>(load_u32(p)) |
         (static_cast<uint64_t>(load_u32(p + 4)) << 32);
}

float load_f32(const uint8_t* p) {
  const uint32_t bits = load_u32(p);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

double load_f64(const uint8_t* p) {
  const uint64_t bits = load_u64(p);
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float load_f16(const uint8_t* p) { return f16_to_float(load_u16(p)); }

float load_bf16(const uint8_t* p) { return bf16_to_float(load_u16(p)); }

int8_t load_i8(const uint8_t* p) { return static_cast<int8_t>(p[0]); }

// Потоковый читатель GGUF. Порядок байтов в файле всегда little-endian,
// поэтому числа собираются побайтно, а не memcpy в структуру.
class StreamReader {
 public:
  StreamReader(std::ifstream* file, const std::string& path)
      : file_(file), path_(path) {}

  void bytes(uint8_t* out, size_t count, const char* what) {
    if (count == 0) {
      return;
    }
    file_->read(reinterpret_cast<char*>(out),
                static_cast<std::streamsize>(count));
    LLM_CHECK_MSG(static_cast<size_t>(file_->gcount()) == count,
                  path_ << ": файл оборвался при чтении " << what);
  }

  uint8_t u8(const char* what) {
    uint8_t b = 0;
    bytes(&b, 1, what);
    return b;
  }

  uint16_t u16(const char* what) {
    uint8_t b[2];
    bytes(b, sizeof(b), what);
    return load_u16(b);
  }

  uint32_t u32(const char* what) {
    uint8_t b[4];
    bytes(b, sizeof(b), what);
    return load_u32(b);
  }

  uint64_t u64(const char* what) {
    uint8_t b[8];
    bytes(b, sizeof(b), what);
    return load_u64(b);
  }

  std::string string(const char* what) {
    const uint64_t length = u64(what);
    LLM_CHECK_MSG(length <= (1ull << 28),
                  path_ << ": неправдоподобная длина строки " << length
                        << " в " << what);
    std::string text(static_cast<size_t>(length), '\0');
    if (length != 0) {
      bytes(reinterpret_cast<uint8_t*>(&text[0]), static_cast<size_t>(length),
            what);
    }
    return text;
  }

 private:
  std::ifstream* file_;
  std::string path_;
};

GgufValue read_scalar_value(StreamReader* reader, GgufValueType type) {
  GgufValue value;
  value.type = type;
  switch (type) {
    case GgufValueType::kUint8:
      value.unsigned_value = reader->u8("uint8");
      break;
    case GgufValueType::kInt8:
      value.signed_value = static_cast<int8_t>(reader->u8("int8"));
      break;
    case GgufValueType::kUint16:
      value.unsigned_value = reader->u16("uint16");
      break;
    case GgufValueType::kInt16:
      value.signed_value = static_cast<int16_t>(reader->u16("int16"));
      break;
    case GgufValueType::kUint32:
      value.unsigned_value = reader->u32("uint32");
      break;
    case GgufValueType::kInt32:
      value.signed_value = static_cast<int32_t>(reader->u32("int32"));
      break;
    case GgufValueType::kFloat32: {
      uint8_t b[4];
      reader->bytes(b, sizeof(b), "float32");
      value.float_value = load_f32(b);
      break;
    }
    case GgufValueType::kBool: {
      const uint8_t b = reader->u8("bool");
      LLM_CHECK_MSG(b <= 1, "bool в GGUF должен быть 0 или 1, получено "
                                << static_cast<int>(b));
      value.boolean = b != 0;
      break;
    }
    case GgufValueType::kString:
      value.string_value = reader->string("string");
      break;
    case GgufValueType::kUint64:
      value.unsigned_value = reader->u64("uint64");
      break;
    case GgufValueType::kInt64:
      value.signed_value = static_cast<int64_t>(reader->u64("int64"));
      break;
    case GgufValueType::kFloat64: {
      uint8_t b[8];
      reader->bytes(b, sizeof(b), "float64");
      value.float_value = load_f64(b);
      break;
    }
    case GgufValueType::kArray:
      LLM_CHECK_MSG(false, "вложенные массивы в метаданных GGUF не поддержаны");
      break;
  }
  return value;
}

GgufValue read_value(StreamReader* reader, uint32_t raw_type) {
  LLM_CHECK_MSG(raw_type <= static_cast<uint32_t>(GgufValueType::kFloat64),
                "неизвестный тип значения метаданных GGUF: " << raw_type);
  const GgufValueType type = static_cast<GgufValueType>(raw_type);
  if (type != GgufValueType::kArray) {
    return read_scalar_value(reader, type);
  }
  GgufValue array;
  array.type = GgufValueType::kArray;
  const uint32_t element_raw = reader->u32("тип элемента массива");
  LLM_CHECK_MSG(
      element_raw <= static_cast<uint32_t>(GgufValueType::kFloat64) &&
          element_raw != static_cast<uint32_t>(GgufValueType::kArray),
      "неизвестный тип элемента массива метаданных GGUF: " << element_raw);
  const GgufValueType element_type =
      static_cast<GgufValueType>(element_raw);
  const uint64_t count = reader->u64("длина массива");
  LLM_CHECK_MSG(count <= (1ull << 26),
                "неправдоподобная длина массива метаданных " << count);
  array.array_value.reserve(static_cast<size_t>(count));
  for (uint64_t i = 0; i < count; ++i) {
    array.array_value.push_back(read_scalar_value(reader, element_type));
  }
  return array;
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
  LLM_CHECK_MSG(alignment != 0, "выравнивание GGUF не может быть нулём");
  const uint64_t remainder = value % alignment;
  if (remainder == 0) {
    return value;
  }
  LLM_CHECK_MSG(value <= std::numeric_limits<uint64_t>::max() - alignment,
                "переполнение при выравнивании GGUF");
  return value + (alignment - remainder);
}

uint64_t dims_numel(const std::vector<uint64_t>& dims) {
  uint64_t total = 1;
  for (std::size_t i = 0; i < dims.size(); ++i) {
    const uint64_t d = dims[i];
    LLM_CHECK_MSG(d != 0, "нулевая размерность тензора GGUF");
    LLM_CHECK_MSG(total <= std::numeric_limits<uint64_t>::max() / d,
                  "переполнение произведения размерностей тензора GGUF");
    total *= d;
  }
  return total;
}

Shape reversed_shape(const std::vector<uint64_t>& dims) {
  std::vector<int64_t> out;
  out.reserve(dims.size());
  for (std::size_t i = dims.size(); i > 0; --i) {
    const uint64_t d = dims[i - 1];
    LLM_CHECK_MSG(d <= static_cast<uint64_t>(
                           std::numeric_limits<int64_t>::max()),
                  "размерность не влезает в int64_t");
    out.push_back(static_cast<int64_t>(d));
  }
  return Shape(out);
}

}  // namespace

const GgufValue& GgufValue::at(size_t index) const {
  LLM_CHECK_MSG(type == GgufValueType::kArray,
                "at() у не-массива метаданных");
  LLM_CHECK_MSG(index < array_value.size(),
                "индекс " << index << " вне массива размера "
                          << array_value.size());
  return array_value[index];
}

bool GgufValue::as_bool() const {
  LLM_CHECK_MSG(type == GgufValueType::kBool,
                "ожидалось булево значение GGUF");
  return boolean;
}

int64_t GgufValue::as_int64() const {
  switch (type) {
    case GgufValueType::kInt8:
    case GgufValueType::kInt16:
    case GgufValueType::kInt32:
    case GgufValueType::kInt64:
      return signed_value;
    case GgufValueType::kUint8:
    case GgufValueType::kUint16:
    case GgufValueType::kUint32:
    case GgufValueType::kUint64:
      LLM_CHECK_MSG(unsigned_value <=
                        static_cast<uint64_t>(
                            std::numeric_limits<int64_t>::max()),
                    "значение GGUF не влезает в int64_t");
      return static_cast<int64_t>(unsigned_value);
    default:
      LLM_CHECK_MSG(false, "ожидалось целое значение GGUF");
  }
  return 0;
}

uint64_t GgufValue::as_uint64() const {
  switch (type) {
    case GgufValueType::kUint8:
    case GgufValueType::kUint16:
    case GgufValueType::kUint32:
    case GgufValueType::kUint64:
      return unsigned_value;
    case GgufValueType::kInt8:
    case GgufValueType::kInt16:
    case GgufValueType::kInt32:
    case GgufValueType::kInt64:
      LLM_CHECK_MSG(signed_value >= 0,
                    "отрицательное значение GGUF там, где нужно беззнаковое");
      return static_cast<uint64_t>(signed_value);
    default:
      LLM_CHECK_MSG(false, "ожидалось целое значение GGUF");
  }
  return 0;
}

double GgufValue::as_double() const {
  switch (type) {
    case GgufValueType::kFloat32:
    case GgufValueType::kFloat64:
      return float_value;
    case GgufValueType::kInt8:
    case GgufValueType::kInt16:
    case GgufValueType::kInt32:
    case GgufValueType::kInt64:
      return static_cast<double>(signed_value);
    case GgufValueType::kUint8:
    case GgufValueType::kUint16:
    case GgufValueType::kUint32:
    case GgufValueType::kUint64:
      return static_cast<double>(unsigned_value);
    default:
      LLM_CHECK_MSG(false, "ожидалось числовое значение GGUF");
  }
  return 0.0;
}

const std::string& GgufValue::as_string() const {
  LLM_CHECK_MSG(type == GgufValueType::kString,
                "ожидалась строка GGUF");
  return string_value;
}

std::string GgufValue::summary(size_t max_items) const {
  std::ostringstream out;
  switch (type) {
    case GgufValueType::kBool:
      return boolean ? "true" : "false";
    case GgufValueType::kInt8:
    case GgufValueType::kInt16:
    case GgufValueType::kInt32:
    case GgufValueType::kInt64:
      out << signed_value;
      return out.str();
    case GgufValueType::kUint8:
    case GgufValueType::kUint16:
    case GgufValueType::kUint32:
    case GgufValueType::kUint64:
      out << unsigned_value;
      return out.str();
    case GgufValueType::kFloat32:
    case GgufValueType::kFloat64:
      out << float_value;
      return out.str();
    case GgufValueType::kString: {
      std::string text;
      const size_t limit = std::min<size_t>(string_value.size(), 48);
      for (size_t i = 0; i < limit; ++i) {
        const unsigned char c =
            static_cast<unsigned char>(string_value[i]);
        if (c >= 32 && c < 127) {
          text.push_back(static_cast<char>(c));
        } else if (c == '\n') {
          text += "\\n";
        } else if (c == '\t') {
          text += "\\t";
        } else {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\x%02X", c);
          text += buffer;
        }
      }
      if (string_value.size() > limit) {
        text += "...";
      }
      return "\"" + text + "\"";
    }
    case GgufValueType::kArray: {
      out << "[" << array_value.size() << ": ";
      const size_t shown = std::min(max_items, array_value.size());
      for (size_t i = 0; i < shown; ++i) {
        if (i != 0) {
          out << ", ";
        }
        out << array_value[i].summary(max_items);
      }
      if (array_value.size() > shown) {
        out << ", ...";
      }
      out << "]";
      return out.str();
    }
  }
  return "?";
}

uint64_t GgufTensorInfo::numel() const { return dims_numel(dims); }

uint64_t GgufTensorInfo::nbytes() const {
  const uint64_t block_elements = gguf_block_elements(type);
  const uint64_t block_bytes = gguf_block_bytes(type);
  if (block_elements == 0) {
    return 0;
  }
  const uint64_t count = numel();
  LLM_CHECK_MSG(count % block_elements == 0,
                "у тензора " << name << " число элементов " << count
                             << " не делится на размер блока квантования "
                             << block_elements);
  LLM_CHECK_MSG(count / block_elements <=
                    std::numeric_limits<uint64_t>::max() / block_bytes,
                "переполнение размера тензора " << name);
  return (count / block_elements) * block_bytes;
}

Shape GgufTensorInfo::shape() const { return reversed_shape(dims); }

std::string gguf_type_name(GgufType type) {
  switch (type) {
    case GgufType::kF32:
      return "F32";
    case GgufType::kF16:
      return "F16";
    case GgufType::kQ4_0:
      return "Q4_0";
    case GgufType::kQ4_1:
      return "Q4_1";
    case GgufType::kQ5_0:
      return "Q5_0";
    case GgufType::kQ5_1:
      return "Q5_1";
    case GgufType::kQ8_0:
      return "Q8_0";
    case GgufType::kQ8_1:
      return "Q8_1";
    case GgufType::kQ2_K:
      return "Q2_K";
    case GgufType::kQ3_K:
      return "Q3_K";
    case GgufType::kQ4_K:
      return "Q4_K";
    case GgufType::kQ5_K:
      return "Q5_K";
    case GgufType::kQ6_K:
      return "Q6_K";
    case GgufType::kQ8_K:
      return "Q8_K";
    case GgufType::kF64:
      return "F64";
    case GgufType::kBF16:
      return "BF16";
  }
  return "неизвестный(" +
         std::to_string(static_cast<uint32_t>(type)) + ")";
}

uint64_t gguf_block_elements(GgufType type) {
  switch (type) {
    case GgufType::kF32:
    case GgufType::kF16:
    case GgufType::kF64:
    case GgufType::kBF16:
      return 1;
    case GgufType::kQ4_0:
    case GgufType::kQ4_1:
    case GgufType::kQ5_0:
    case GgufType::kQ5_1:
    case GgufType::kQ8_0:
    case GgufType::kQ8_1:
      return 32;
    case GgufType::kQ2_K:
    case GgufType::kQ3_K:
    case GgufType::kQ4_K:
    case GgufType::kQ5_K:
    case GgufType::kQ6_K:
    case GgufType::kQ8_K:
      return 256;
  }
  return 0;
}

uint64_t gguf_block_bytes(GgufType type) {
  switch (type) {
    case GgufType::kF32:
      return 4;
    case GgufType::kF16:
    case GgufType::kBF16:
      return 2;
    case GgufType::kF64:
      return 8;
    case GgufType::kQ4_0:
      return 18;
    case GgufType::kQ4_1:
      return 20;
    case GgufType::kQ5_0:
      return 22;
    case GgufType::kQ5_1:
      return 24;
    case GgufType::kQ8_0:
      return 34;
    case GgufType::kQ8_1:
      return 36;
    case GgufType::kQ2_K:
      return 84;
    case GgufType::kQ3_K:
      return 110;
    case GgufType::kQ4_K:
      return 144;
    case GgufType::kQ5_K:
      return 176;
    case GgufType::kQ6_K:
      return 210;
    case GgufType::kQ8_K:
      return 292;
  }
  return 0;
}

Tensor dequantize_gguf_tensor(GgufType type, const std::vector<uint64_t>& dims,
                              const uint8_t* data, size_t size) {
  const uint64_t block_elements = gguf_block_elements(type);
  const uint64_t block_bytes = gguf_block_bytes(type);
  LLM_CHECK_MSG(block_elements != 0,
                "тип GGUF " << gguf_type_name(type) << " не поддержан");
  const uint64_t count = dims_numel(dims);
  LLM_CHECK_MSG(count % block_elements == 0,
                "число элементов " << count << " не делится на блок "
                                   << block_elements << " типа "
                                   << gguf_type_name(type));
  const uint64_t blocks = count / block_elements;
  LLM_CHECK_MSG(blocks <= std::numeric_limits<uint64_t>::max() / block_bytes,
                "переполнение размера данных GGUF");
  const uint64_t expected = blocks * block_bytes;
  LLM_CHECK_MSG(static_cast<uint64_t>(size) == expected,
                "размер данных " << size << " не равен ожидаемому " << expected
                                 << " для типа " << gguf_type_name(type));

  Tensor out = Tensor::uninitialized(reversed_shape(dims));
  float* y = out.data();

  if (type == GgufType::kF32) {
    for (uint64_t i = 0; i < count; ++i) {
      y[i] = load_f32(data + i * 4);
    }
    return out;
  }
  if (type == GgufType::kF16) {
    for (uint64_t i = 0; i < count; ++i) {
      y[i] = load_f16(data + i * 2);
    }
    return out;
  }
  if (type == GgufType::kBF16) {
    for (uint64_t i = 0; i < count; ++i) {
      y[i] = load_bf16(data + i * 2);
    }
    return out;
  }
  if (type == GgufType::kF64) {
    for (uint64_t i = 0; i < count; ++i) {
      y[i] = static_cast<float>(load_f64(data + i * 8));
    }
    return out;
  }

  for (uint64_t b = 0; b < blocks; ++b) {
    const uint8_t* p = data + b * block_bytes;
    float* dst = y + b * block_elements;
    switch (type) {
      case GgufType::kQ4_0: {
        const float d = load_f16(p);
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
          dst[j] = static_cast<float>((qs[j] & 0x0F) - 8) * d;
          dst[j + 16] = static_cast<float>((qs[j] >> 4) - 8) * d;
        }
        break;
      }
      case GgufType::kQ4_1: {
        const float d = load_f16(p);
        const float m = load_f16(p + 2);
        const uint8_t* qs = p + 4;
        for (int j = 0; j < 16; ++j) {
          dst[j] = static_cast<float>(qs[j] & 0x0F) * d + m;
          dst[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
        }
        break;
      }
      case GgufType::kQ5_0: {
        const float d = load_f16(p);
        const uint32_t qh = load_u32(p + 2);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
          const uint8_t xh0 =
              static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh1 =
              static_cast<uint8_t>(((qh >> (j + 12))) & 0x10u);
          const int x0 = static_cast<int>((qs[j] & 0x0F) | xh0) - 16;
          const int x1 = static_cast<int>((qs[j] >> 4) | xh1) - 16;
          dst[j] = static_cast<float>(x0) * d;
          dst[j + 16] = static_cast<float>(x1) * d;
        }
        break;
      }
      case GgufType::kQ5_1: {
        const float d = load_f16(p);
        const float m = load_f16(p + 2);
        const uint32_t qh = load_u32(p + 4);
        const uint8_t* qs = p + 8;
        for (int j = 0; j < 16; ++j) {
          const uint8_t xh0 =
              static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh1 =
              static_cast<uint8_t>(((qh >> (j + 12))) & 0x10u);
          const int x0 = static_cast<int>((qs[j] & 0x0F) | xh0);
          const int x1 = static_cast<int>((qs[j] >> 4) | xh1);
          dst[j] = static_cast<float>(x0) * d + m;
          dst[j + 16] = static_cast<float>(x1) * d + m;
        }
        break;
      }
      case GgufType::kQ8_0:
      case GgufType::kQ8_1: {
        const float d = load_f16(p);
        const uint8_t* qs = p + (type == GgufType::kQ8_0 ? 2 : 4);
        for (int j = 0; j < 32; ++j) {
          dst[j] = static_cast<float>(load_i8(qs + j)) * d;
        }
        break;
      }
      case GgufType::kQ2_K: {
        const float d = load_f16(p + 80);
        const float min = load_f16(p + 82);
        const uint8_t* scales = p;
        const uint8_t* qs = p + 16;
        int is = 0;
        float* cursor = dst;
        for (int n = 0; n < 256; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * static_cast<float>(sc & 0x0F);
            float ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
              *cursor++ =
                  dl * static_cast<float>((qs[l] >> shift) & 3) - ml;
            }
            sc = scales[is++];
            dl = d * static_cast<float>(sc & 0x0F);
            ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
              *cursor++ =
                  dl * static_cast<float>((qs[l + 16] >> shift) & 3) - ml;
            }
            shift += 2;
          }
          qs += 32;
        }
        break;
      }
      case GgufType::kQ3_K: {
        const float d_all = load_f16(p + 108);
        const uint8_t* hm = p;
        const uint8_t* qs = p + 32;
        const uint32_t a0 = load_u32(p + 96);
        const uint32_t a1 = load_u32(p + 100);
        const uint32_t tmp = load_u32(p + 104);
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        uint32_t aux[4];
        aux[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int8_t scales[16];
        for (int k = 0; k < 4; ++k) {
          for (int j = 0; j < 4; ++j) {
            scales[k * 4 + j] =
                static_cast<int8_t>((aux[k] >> (8 * j)) & 0xFFu);
          }
        }
        uint8_t m = 1;
        int is = 0;
        float* cursor = dst;
        for (int n = 0; n < 256; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(static_cast<int>(
                                 scales[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
              const float q = static_cast<float>((qs[l] >> shift) & 3) -
                              ((hm[l] & m) ? 0.0f : 4.0f);
              *cursor++ = dl * q;
            }
            dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) -
                                            32);
            for (int l = 0; l < 16; ++l) {
              const float q = static_cast<float>((qs[l + 16] >> shift) & 3) -
                              ((hm[l + 16] & m) ? 0.0f : 4.0f);
              *cursor++ = dl * q;
            }
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
          }
          qs += 32;
        }
        break;
      }
      case GgufType::kQ4_K:
      case GgufType::kQ5_K: {
        const float d = load_f16(p);
        const float min = load_f16(p + 2);
        const uint8_t* scales = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* ql =
            p + (type == GgufType::kQ4_K ? 16 : 48);
        const auto get_scale_min = [](int j, const uint8_t* q, uint8_t* sc,
                                      uint8_t* m) {
          if (j < 4) {
            *sc = q[j] & 63;
            *m = q[j + 4] & 63;
          } else {
            *sc = static_cast<uint8_t>((q[j + 4] & 0x0F) |
                                       ((q[j - 4] >> 6) << 4));
            *m = static_cast<uint8_t>((q[j + 4] >> 4) |
                                      ((q[j] >> 6) << 4));
          }
        };
        int is = 0;
        float* cursor = dst;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int j = 0; j < 256; j += 64) {
          uint8_t sc = 0;
          uint8_t m = 0;
          get_scale_min(is + 0, scales, &sc, &m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = min * static_cast<float>(m);
          get_scale_min(is + 1, scales, &sc, &m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = min * static_cast<float>(m);
          if (type == GgufType::kQ4_K) {
            for (int l = 0; l < 32; ++l) {
              *cursor++ = d1 * static_cast<float>(ql[l] & 0x0F) - m1;
            }
            for (int l = 0; l < 32; ++l) {
              *cursor++ = d2 * static_cast<float>(ql[l] >> 4) - m2;
            }
            ql += 32;
          } else {
            for (int l = 0; l < 32; ++l) {
              const float q = static_cast<float>(
                  (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
              *cursor++ = d1 * q - m1;
            }
            for (int l = 0; l < 32; ++l) {
              const float q = static_cast<float>(
                  (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0));
              *cursor++ = d2 * q - m2;
            }
            ql += 32;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
          }
          is += 2;
        }
        break;
      }
      case GgufType::kQ6_K: {
        const float d = load_f16(p + 208);
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
        float* cursor = dst;
        for (int n = 0; n < 256; n += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 =
                static_cast<int>((ql[l] & 0x0F) |
                                 (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 =
                static_cast<int>((ql[l + 32] & 0x0F) |
                                 (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 =
                static_cast<int>((ql[l] >> 4) |
                                 (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 =
                static_cast<int>((ql[l + 32] >> 4) |
                                 (((qh[l] >> 6) & 3) << 4)) - 32;
            cursor[l + 0] = d * static_cast<float>(sc[is + 0]) * q1;
            cursor[l + 32] = d * static_cast<float>(sc[is + 2]) * q2;
            cursor[l + 64] = d * static_cast<float>(sc[is + 4]) * q3;
            cursor[l + 96] = d * static_cast<float>(sc[is + 6]) * q4;
          }
          cursor += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
        break;
      }
      case GgufType::kQ8_K: {
        const float d = load_f32(p);
        const uint8_t* qs = p + 4;
        for (int j = 0; j < 256; ++j) {
          dst[j] = static_cast<float>(load_i8(qs + j)) * d;
        }
        break;
      }
      default:
        LLM_CHECK_MSG(false,
                      "тип GGUF " << gguf_type_name(type) << " не поддержан");
    }
  }
  return out;
}

GgufFile GgufFile::load(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть GGUF: " << path);
  file.seekg(0, std::ios::end);
  const std::streamoff end_pos = file.tellg();
  LLM_CHECK_MSG(end_pos >= 0, path << ": не удалось определить размер файла");
  file.seekg(0, std::ios::beg);

  GgufFile result;
  result.path_ = path;
  result.file_size_ = static_cast<uint64_t>(end_pos);
  StreamReader reader(&file, path);

  const uint32_t magic = reader.u32("magic");
  LLM_CHECK_MSG(magic == kGgufMagic,
                path << ": это не GGUF (magic 0x" << std::hex << magic
                     << std::dec << ")");
  result.version_ = reader.u32("версия");
  LLM_CHECK_MSG(result.version_ == 2 || result.version_ == 3,
                path << ": версия GGUF " << result.version_
                     << " не поддержана (умеем 2 и 3)");
  const uint64_t tensor_count = reader.u64("число тензоров");
  const uint64_t kv_count = reader.u64("число метаданных");
  LLM_CHECK_MSG(tensor_count <= (1ull << 24),
                path << ": неправдоподобное число тензоров " << tensor_count);
  LLM_CHECK_MSG(kv_count <= (1ull << 20),
                path << ": неправдоподобное число метаданных " << kv_count);

  result.metadata_.reserve(static_cast<size_t>(kv_count));
  for (uint64_t i = 0; i < kv_count; ++i) {
    const std::string key = reader.string("ключ метаданных");
    LLM_CHECK_MSG(result.find_metadata(key) == nullptr,
                  path << ": ключ метаданных \"" << key << "\" повторяется");
    const uint32_t raw_type = reader.u32("тип значения метаданных");
    GgufValue value = read_value(&reader, raw_type);
    result.metadata_.push_back(std::make_pair(key, std::move(value)));
  }

  result.alignment_ = 32;
  if (const GgufValue* alignment =
          result.find_metadata("general.alignment")) {
    result.alignment_ = alignment->as_uint64();
    LLM_CHECK_MSG(result.alignment_ > 0 && result.alignment_ <= (1ull << 20),
                  path << ": неподдерживаемое выравнивание GGUF "
                       << result.alignment_);
  }

  result.tensors_.reserve(static_cast<size_t>(tensor_count));
  for (uint64_t i = 0; i < tensor_count; ++i) {
    GgufTensorInfo info;
    info.name = reader.string("имя тензора");
    LLM_CHECK_MSG(!result.has_tensor(info.name),
                  path << ": тензор \"" << info.name << "\" повторяется");
    const uint32_t n_dims = reader.u32("число размерностей");
    LLM_CHECK_MSG(n_dims >= 1 && n_dims <= 8,
                  path << ": у тензора " << info.name << " ранг " << n_dims
                       << " вне диапазона 1..8");
    info.dims.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      info.dims[d] = reader.u64("размерность");
    }
    (void)info.numel();
    const uint32_t raw_type = reader.u32("тип тензора");
    info.type = static_cast<GgufType>(raw_type);
    info.offset = reader.u64("смещение тензора");
    result.tensors_.push_back(std::move(info));
  }

  const std::streamoff pos = file.tellg();
  LLM_CHECK_MSG(pos >= 0, path << ": не удалось определить смещение данных");
  result.data_offset_ =
      align_up(static_cast<uint64_t>(pos), result.alignment_);
  LLM_CHECK_MSG(result.data_offset_ <= result.file_size_,
                path << ": данные начинаются за концом файла");

  const uint64_t available = result.file_size_ - result.data_offset_;
  for (std::size_t i = 0; i < result.tensors_.size(); ++i) {
    const GgufTensorInfo& info = result.tensors_[i];
    const uint64_t bytes = info.nbytes();
    LLM_CHECK_MSG(info.offset <= available,
                  path << ": тензор " << info.name << " начинается за концом "
                       << "файла");
    LLM_CHECK_MSG(bytes <= available - info.offset,
                  path << ": тензор " << info.name << " выходит за конец "
                       << "файла");
  }
  return result;
}

bool GgufFile::has_metadata(const std::string& key) const {
  return find_metadata(key) != nullptr;
}

const GgufValue* GgufFile::find_metadata(const std::string& key) const {
  for (std::size_t i = 0; i < metadata_.size(); ++i) {
    if (metadata_[i].first == key) {
      return &metadata_[i].second;
    }
  }
  return nullptr;
}

const GgufValue& GgufFile::metadata_at(const std::string& key) const {
  const GgufValue* value = find_metadata(key);
  LLM_CHECK_MSG(value != nullptr,
                path_ << ": в метаданных нет ключа \"" << key << "\"");
  return *value;
}

std::string GgufFile::get_string(const std::string& key) const {
  return metadata_at(key).as_string();
}

uint64_t GgufFile::get_uint(const std::string& key, uint64_t fallback) const {
  const GgufValue* value = find_metadata(key);
  if (value == nullptr) {
    return fallback;
  }
  return value->as_uint64();
}

double GgufFile::get_number(const std::string& key, double fallback) const {
  const GgufValue* value = find_metadata(key);
  if (value == nullptr) {
    return fallback;
  }
  return value->as_double();
}

bool GgufFile::get_bool(const std::string& key, bool fallback) const {
  const GgufValue* value = find_metadata(key);
  if (value == nullptr) {
    return fallback;
  }
  return value->as_bool();
}

bool GgufFile::has_tensor(const std::string& name) const {
  for (std::size_t i = 0; i < tensors_.size(); ++i) {
    if (tensors_[i].name == name) {
      return true;
    }
  }
  return false;
}

const GgufTensorInfo& GgufFile::tensor(const std::string& name) const {
  for (std::size_t i = 0; i < tensors_.size(); ++i) {
    if (tensors_[i].name == name) {
      return tensors_[i];
    }
  }
  LLM_CHECK_MSG(false, path_ << ": в файле нет тензора \"" << name << "\"");
  return tensors_[0];
}

Tensor GgufFile::read_tensor(const std::string& name) const {
  const GgufTensorInfo& info = tensor(name);
  const uint64_t block_elements = gguf_block_elements(info.type);
  LLM_CHECK_MSG(block_elements != 0,
                path_ << ": тензор " << name << " имеет неподдержанный тип "
                      << gguf_type_name(info.type));
  const uint64_t nbytes = info.nbytes();
  LLM_CHECK_MSG(nbytes <=
                    static_cast<uint64_t>(std::numeric_limits<size_t>::max()),
                path_ << ": тензор " << name << " слишком велик для памяти");
  LLM_CHECK_MSG(data_offset_ + info.offset <= file_size_ &&
                    nbytes <= file_size_ - (data_offset_ + info.offset),
                path_ << ": тензор " << name << " выходит за файл");

  std::ifstream file(path_.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть GGUF: " << path_);
  file.seekg(static_cast<std::streamoff>(data_offset_ + info.offset),
             std::ios::beg);
  LLM_CHECK_MSG(file.good(), path_ << ": не удалось перейти к тензору "
                                   << name);
  std::vector<uint8_t> buffer(static_cast<size_t>(nbytes));
  if (nbytes != 0) {
    file.read(reinterpret_cast<char*>(buffer.data()),
              static_cast<std::streamsize>(nbytes));
    LLM_CHECK_MSG(static_cast<uint64_t>(file.gcount()) == nbytes,
                  path_ << ": файл оборвался на тензоре " << name);
  }
  return dequantize_gguf_tensor(info.type, info.dims, buffer.data(),
                                buffer.size());
}

}  // namespace serialize
}  // namespace llm
