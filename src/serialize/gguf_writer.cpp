#include "serialize/gguf_writer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#include "core/check.h"
#include "serialize/safetensors.h"

namespace llm {
namespace serialize {
namespace {

const uint32_t kGgufMagic = 0x46554747u;  // "GGUF" в little-endian
const uint32_t kGgufVersion = 3;
const uint64_t kAlignment = 32;

// Типы значений метаданных GGUF.
const uint32_t kTypeUint32 = 4;
const uint32_t kTypeInt32 = 5;
const uint32_t kTypeFloat32 = 6;
const uint32_t kTypeBool = 7;
const uint32_t kTypeString = 8;
const uint32_t kTypeArray = 9;

// Типы тензоров GGML.
const uint32_t kGgmlF32 = 0;
const uint32_t kGgmlF16 = 1;
const uint32_t kGgmlQ4_0 = 2;
const uint32_t kGgmlQ8_0 = 8;

void append_u32(std::string* out, uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out->push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
  }
}

void append_u64(std::string* out, uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out->push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
  }
}

void append_f32(std::string* out, float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  append_u32(out, bits);
}

void append_string(std::string* out, const std::string& value) {
  append_u64(out, value.size());
  out->append(value);
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
  const uint64_t remainder = value % alignment;
  if (remainder == 0) {
    return value;
  }
  return value + (alignment - remainder);
}

uint64_t numel_of(const std::vector<uint64_t>& dims) {
  uint64_t total = 1;
  for (std::size_t i = 0; i < dims.size(); ++i) {
    LLM_CHECK_MSG(dims[i] != 0, "нулевая размерность тензора GGUF");
    LLM_CHECK_MSG(total <= std::numeric_limits<uint64_t>::max() / dims[i],
                  "переполнение произведения размерностей тензора");
    total *= dims[i];
  }
  return total;
}

uint32_t ggml_type_of(GgufQuant quant) {
  switch (quant) {
    case GgufQuant::kF32:
      return kGgmlF32;
    case GgufQuant::kF16:
      return kGgmlF16;
    case GgufQuant::kQ8_0:
      return kGgmlQ8_0;
    case GgufQuant::kQ4_0:
      return kGgmlQ4_0;
  }
  return kGgmlF32;
}

// Преобразование float -> IEEE 754 binary16 с округлением к ближайшему
// чётному. Нужно для квантованных блоков (масштаб хранится как fp16) и для
// режима F16.
uint16_t float_to_half(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent == 0xFFu) {
    if (mantissa == 0) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint16_t payload = static_cast<uint16_t>(mantissa >> 13);
    if (payload == 0) {
      payload = 1;
    }
    return static_cast<uint16_t>(sign | 0x7C00u | payload);
  }
  int32_t half_exponent = static_cast<int32_t>(exponent) - 127 + 15;
  if (half_exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (half_exponent <= 0) {
    if (half_exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - half_exponent);
    uint32_t half_mantissa = mantissa >> shift;
    const uint32_t remainder = mantissa & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway ||
        (remainder == halfway && (half_mantissa & 1u) != 0)) {
      ++half_mantissa;
    }
    return static_cast<uint16_t>(sign | half_mantissa);
  }
  uint32_t half_mantissa = mantissa >> 13;
  const uint32_t remainder = mantissa & 0x1FFFu;
  if (remainder > 0x1000u ||
      (remainder == 0x1000u && (half_mantissa & 1u) != 0)) {
    ++half_mantissa;
    if (half_mantissa == 0x400u) {
      half_mantissa = 0;
      ++half_exponent;
      if (half_exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
      }
    }
  }
  return static_cast<uint16_t>(sign |
                               (static_cast<uint32_t>(half_exponent) << 10) |
                               half_mantissa);
}

int32_t round_nearest(float value) {
  return static_cast<int32_t>(value >= 0.0f ? value + 0.5f : value - 0.5f);
}

// Буферизованная запись байтов в файл с учётом абсолютной позиции.
class ByteWriter {
 public:
  explicit ByteWriter(std::ofstream* file) : file_(file) {}
  ~ByteWriter() { flush(); }

  void u8(uint8_t value) {
    const char c = static_cast<char>(value);
    write(&c, 1);
  }

  void u16(uint16_t value) {
    const char bytes[2] = {static_cast<char>(value & 0xFFu),
                           static_cast<char>((value >> 8) & 0xFFu)};
    write(bytes, 2);
  }

  void u32(uint32_t value) {
    char bytes[4];
    for (int i = 0; i < 4; ++i) {
      bytes[i] = static_cast<char>((value >> (8 * i)) & 0xFFu);
    }
    write(bytes, 4);
  }

  void u64(uint64_t value) {
    char bytes[8];
    for (int i = 0; i < 8; ++i) {
      bytes[i] = static_cast<char>((value >> (8 * i)) & 0xFFu);
    }
    write(bytes, 8);
  }

  void f32(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    u32(bits);
  }

  void raw(const char* data, std::size_t size) { write(data, size); }

  void string(const std::string& value) {
    u64(value.size());
    write(value.data(), value.size());
  }

  void zeros(uint64_t count) {
    static const char kZeros[64] = {0};
    while (count != 0) {
      const std::size_t chunk =
          count < sizeof(kZeros) ? static_cast<std::size_t>(count)
                                 : sizeof(kZeros);
      write(kZeros, chunk);
      count -= chunk;
    }
  }

  uint64_t position() const { return position_; }

  void flush() {
    if (!buffer_.empty()) {
      file_->write(buffer_.data(),
                   static_cast<std::streamsize>(buffer_.size()));
      buffer_.clear();
    }
  }

 private:
  static const std::size_t kBufferLimit = 1u << 16;

  void write(const char* data, std::size_t size) {
    if (size == 0) {
      return;
    }
    position_ += size;
    if (buffer_.size() + size > kBufferLimit) {
      flush();
    }
    if (size >= kBufferLimit) {
      file_->write(data, static_cast<std::streamsize>(size));
    } else {
      buffer_.append(data, size);
    }
  }

  std::ofstream* file_;
  std::string buffer_;
  uint64_t position_ = 0;
};

void write_q8_0_block(const float* source, ByteWriter* out) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    amax = std::max(amax, std::fabs(source[i]));
  }
  const uint16_t half_scale = float_to_half(amax / 127.0f);
  out->u16(half_scale);
  const float scale = f16_to_float(half_scale);
  const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
  for (int i = 0; i < 32; ++i) {
    int32_t q = round_nearest(source[i] * inverse);
    q = std::max(-127, std::min(127, q));
    out->u8(static_cast<uint8_t>(static_cast<int8_t>(q)));
  }
}

void write_q4_0_block(const float* source, ByteWriter* out) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    amax = std::max(amax, std::fabs(source[i]));
  }
  // Симметричный масштаб: представимы значения -7*d..+7*d (ниббл 1..15;
  // ниббл 0 соответствует -8*d и остаётся неиспользованным).
  const uint16_t half_scale = float_to_half(amax / 7.0f);
  out->u16(half_scale);
  const float scale = f16_to_float(half_scale);
  const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
  int q[32];
  for (int i = 0; i < 32; ++i) {
    int32_t value = round_nearest(source[i] * inverse);
    value = std::max(-8, std::min(7, value));
    q[i] = value + 8;
  }
  for (int j = 0; j < 16; ++j) {
    const uint8_t packed = static_cast<uint8_t>(
        (q[j] & 0x0F) | ((q[j + 16] & 0x0F) << 4));
    out->u8(packed);
  }
}

}  // namespace

const char* gguf_quant_name(GgufQuant quant) {
  switch (quant) {
    case GgufQuant::kF32:
      return "f32";
    case GgufQuant::kF16:
      return "f16";
    case GgufQuant::kQ8_0:
      return "q8_0";
    case GgufQuant::kQ4_0:
      return "q4_0";
  }
  return "f32";
}

GgufQuant parse_gguf_quant(const std::string& name) {
  if (name == "f32") {
    return GgufQuant::kF32;
  }
  if (name == "f16") {
    return GgufQuant::kF16;
  }
  if (name == "q8_0") {
    return GgufQuant::kQ8_0;
  }
  if (name == "q4_0") {
    return GgufQuant::kQ4_0;
  }
  LLM_CHECK_MSG(false, "неизвестное квантование GGUF \""
                           << name
                           << "\"; доступны f32, f16, q8_0, q4_0");
  return GgufQuant::kF32;
}

GgufWriter::GgufWriter(const std::string& path) : path_(path) {}
GgufWriter::~GgufWriter() {}

void GgufWriter::add_meta(const std::string& key, uint32_t type,
                          const std::string& payload) {
  for (std::size_t i = 0; i < metadata_.size(); ++i) {
    LLM_CHECK_MSG(metadata_[i].key != key,
                  "ключ метаданных \"" << key << "\" добавляется дважды");
  }
  Meta meta;
  meta.key = key;
  meta.type = type;
  meta.payload = payload;
  metadata_.push_back(meta);
}

void GgufWriter::add_u32(const std::string& key, uint32_t value) {
  std::string payload;
  append_u32(&payload, value);
  add_meta(key, kTypeUint32, payload);
}

void GgufWriter::add_f32(const std::string& key, float value) {
  std::string payload;
  append_f32(&payload, value);
  add_meta(key, kTypeFloat32, payload);
}

void GgufWriter::add_bool(const std::string& key, bool value) {
  std::string payload(1, value ? '\1' : '\0');
  add_meta(key, kTypeBool, payload);
}

void GgufWriter::add_string(const std::string& key, const std::string& value) {
  std::string payload;
  append_string(&payload, value);
  add_meta(key, kTypeString, payload);
}

void GgufWriter::add_string_array(const std::string& key,
                                  const std::vector<std::string>& values) {
  std::string payload;
  append_u32(&payload, kTypeString);
  append_u64(&payload, values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    append_string(&payload, values[i]);
  }
  add_meta(key, kTypeArray, payload);
}

void GgufWriter::add_i32_array(const std::string& key,
                               const std::vector<int32_t>& values) {
  std::string payload;
  append_u32(&payload, kTypeInt32);
  append_u64(&payload, values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    append_u32(&payload, static_cast<uint32_t>(values[i]));
  }
  add_meta(key, kTypeArray, payload);
}

void GgufWriter::add_bool_array(const std::string& key,
                                const std::vector<uint8_t>& values) {
  std::string payload;
  append_u32(&payload, kTypeBool);
  append_u64(&payload, values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    payload.push_back(values[i] != 0 ? '\1' : '\0');
  }
  add_meta(key, kTypeArray, payload);
}

void GgufWriter::add_tensor(const std::string& name,
                            const std::vector<uint64_t>& dims,
                            std::vector<float> values, GgufQuant quant) {
  LLM_CHECK_MSG(!finished_, "тензор " << name << " добавляется после finish()");
  LLM_CHECK_MSG(!name.empty(), "пустое имя тензора");
  for (std::size_t i = 0; i < tensors_.size(); ++i) {
    LLM_CHECK_MSG(tensors_[i].name != name,
                  "тензор \"" << name << "\" добавляется дважды");
  }
  LLM_CHECK_MSG(!dims.empty() && dims.size() <= 8,
                "у тензора " << name << " ранг " << dims.size()
                             << " вне диапазона 1..8");
  const uint64_t count = numel_of(dims);
  LLM_CHECK_MSG(static_cast<uint64_t>(values.size()) == count,
                "у тензора " << name << " значений " << values.size()
                             << ", а по dims " << count);
  const uint32_t ggml_type = ggml_type_of(quant);
  uint64_t nbytes = 0;
  if (quant == GgufQuant::kF32) {
    nbytes = count * 4;
  } else if (quant == GgufQuant::kF16) {
    nbytes = count * 2;
  } else {
    LLM_CHECK_MSG(dims[0] % 32 == 0,
                  "у тензора " << name << " dims[0]=" << dims[0]
                               << " не кратна 32 — квантование "
                               << gguf_quant_name(quant)
                               << " построчное; используйте f32 или f16");
    LLM_CHECK_MSG(count % 32 == 0,
                  "у тензора " << name << " число элементов " << count
                               << " не кратно 32");
    const uint64_t blocks = count / 32;
    nbytes = blocks * (quant == GgufQuant::kQ8_0 ? 34u : 18u);
  }

  Tensor tensor;
  tensor.name = name;
  tensor.dims = dims;
  tensor.values = std::move(values);
  tensor.type = ggml_type;
  tensor.quant = quant;
  tensor.nbytes = nbytes;
  tensor.offset = align_up(data_size_, kAlignment);
  data_size_ = tensor.offset + nbytes;
  tensors_.push_back(std::move(tensor));
}

void GgufWriter::finish() {
  LLM_CHECK_MSG(!finished_, "finish() уже вызывался");
  std::ofstream file(path_.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть для записи: " << path_);
  ByteWriter out(&file);

  out.u32(kGgufMagic);
  out.u32(kGgufVersion);
  out.u64(tensors_.size());
  out.u64(metadata_.size());

  for (std::size_t i = 0; i < metadata_.size(); ++i) {
    out.string(metadata_[i].key);
    out.u32(metadata_[i].type);
    out.raw(metadata_[i].payload.data(), metadata_[i].payload.size());
  }
  for (std::size_t i = 0; i < tensors_.size(); ++i) {
    const Tensor& tensor = tensors_[i];
    out.string(tensor.name);
    out.u32(static_cast<uint32_t>(tensor.dims.size()));
    for (std::size_t d = 0; d < tensor.dims.size(); ++d) {
      out.u64(tensor.dims[d]);
    }
    out.u32(tensor.type);
    out.u64(tensor.offset);
  }

  // Данные начинаются с выровненного смещения; используем выравнивание 32,
  // совпадающее с general.alignment, который пишет вызывающий.
  const uint64_t data_start = align_up(out.position(), kAlignment);
  out.zeros(data_start - out.position());
  const uint64_t data_begin = out.position();

  for (std::size_t i = 0; i < tensors_.size(); ++i) {
    const Tensor& tensor = tensors_[i];
    const uint64_t wanted = data_begin + tensor.offset;
    LLM_CHECK_MSG(out.position() <= wanted, "офсеты тензоров разъехались");
    out.zeros(wanted - out.position());

    const float* values = tensor.values.data();
    if (tensor.quant == GgufQuant::kF32) {
      for (std::size_t k = 0; k < tensor.values.size(); ++k) {
        out.f32(values[k]);
      }
    } else if (tensor.quant == GgufQuant::kF16) {
      for (std::size_t k = 0; k < tensor.values.size(); ++k) {
        out.u16(float_to_half(values[k]));
      }
    } else if (tensor.quant == GgufQuant::kQ8_0) {
      const std::size_t blocks = tensor.values.size() / 32;
      for (std::size_t b = 0; b < blocks; ++b) {
        write_q8_0_block(values + b * 32, &out);
      }
    } else {
      const std::size_t blocks = tensor.values.size() / 32;
      for (std::size_t b = 0; b < blocks; ++b) {
        write_q4_0_block(values + b * 32, &out);
      }
    }
    LLM_CHECK_MSG(out.position() == wanted + tensor.nbytes,
                  "размер записанного тензора " << tensor.name << " не сошёлся");
  }

  out.flush();
  // Ошибка записи (например, кончилось место) проявляется не при write, а
  // при сбросе буфера файла: без close() небольшой файл целиком лежит в
  // буфере, good() ещё истинно, а настоящая ошибка пропадает в деструкторе.
  file.close();
  LLM_CHECK_MSG(!file.fail(), "ошибка записи в " << path_);
  finished_ = true;
}

}  // namespace serialize
}  // namespace llm
