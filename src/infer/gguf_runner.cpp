#include "infer/gguf_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/check.h"
#include "core/thread_pool.h"
#include "serialize/gguf_import.h"
#include "serialize/safetensors.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace llm {
namespace infer {
namespace {

using serialize::GgufFile;
using serialize::GgufTensorInfo;
using serialize::GgufType;

// --- Отображение файла в память -------------------------------------------

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& text) {
  if (text.empty()) {
    return std::wstring();
  }
  const int needed = MultiByteToWideChar(
      CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
  LLM_CHECK_MSG(needed > 0, "не удалось преобразовать путь в UTF-16");
  std::wstring wide(static_cast<std::size_t>(needed), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                      &wide[0], needed);
  return wide;
}
#endif

class MappedFile {
 public:
  explicit MappedFile(const std::string& path) {
#ifdef _WIN32
    const std::wstring wide = utf8_to_wide(path);
    file_ = CreateFileW(wide.c_str(), GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                        nullptr);
    LLM_CHECK_MSG(file_ != INVALID_HANDLE_VALUE,
                  "не удалось открыть " << path << " (код "
                                        << GetLastError() << ")");
    LARGE_INTEGER length;
    LLM_CHECK_MSG(GetFileSizeEx(file_, &length) != 0,
                  "не удалось определить размер " << path);
    LLM_CHECK_MSG(length.QuadPart > 0, path << ": файл пуст");
    size_ = static_cast<uint64_t>(length.QuadPart);
    mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0,
                                  nullptr);
    LLM_CHECK_MSG(mapping_ != nullptr,
                  "не удалось отобразить " << path << " в память (код "
                                            << GetLastError() << ")");
    data_ = static_cast<const uint8_t*>(
        MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
    LLM_CHECK_MSG(data_ != nullptr,
                  "не удалось получить доступ к " << path << " (код "
                                                  << GetLastError() << ")");
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    LLM_CHECK_MSG(fd_ >= 0, "не удалось открыть " << path);
    struct stat info;
    LLM_CHECK_MSG(::fstat(fd_, &info) == 0,
                  "не удалось определить размер " << path);
    LLM_CHECK_MSG(info.st_size > 0, path << ": файл пуст");
    size_ = static_cast<uint64_t>(info.st_size);
    void* view = ::mmap(nullptr, static_cast<std::size_t>(size_), PROT_READ,
                        MAP_PRIVATE, fd_, 0);
    LLM_CHECK_MSG(view != MAP_FAILED,
                  "не удалось отобразить " << path << " в память");
    data_ = static_cast<const uint8_t*>(view);
#endif
  }

  ~MappedFile() {
#ifdef _WIN32
    if (data_ != nullptr) {
      UnmapViewOfFile(data_);
    }
    if (mapping_ != nullptr) {
      CloseHandle(mapping_);
    }
    if (file_ != INVALID_HANDLE_VALUE) {
      CloseHandle(file_);
    }
#else
    if (data_ != nullptr) {
      ::munmap(const_cast<uint8_t*>(data_),
               static_cast<std::size_t>(size_));
    }
    if (fd_ >= 0) {
      ::close(fd_);
    }
#endif
  }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const { return data_; }
  uint64_t size() const { return size_; }

 private:
  const uint8_t* data_ = nullptr;
  uint64_t size_ = 0;
#ifdef _WIN32
  HANDLE file_ = INVALID_HANDLE_VALUE;
  HANDLE mapping_ = nullptr;
#else
  int fd_ = -1;
#endif
};

// --- Чтение чисел в little-endian -----------------------------------------

uint16_t load_u16(const uint8_t* p) {
  return static_cast<uint16_t>(
      static_cast<uint16_t>(p[0]) |
      static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
}

uint32_t load_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

float load_f32(const uint8_t* p) {
  const uint32_t bits = load_u32(p);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float load_f16(const uint8_t* p) {
  return serialize::f16_to_float(load_u16(p));
}

float load_bf16(const uint8_t* p) {
  return serialize::bf16_to_float(load_u16(p));
}

bool is_supported_weight_type(GgufType type) {
  switch (type) {
    case GgufType::kF32:
    case GgufType::kF16:
    case GgufType::kBF16:
    case GgufType::kQ4_0:
    case GgufType::kQ8_0:
    case GgufType::kQ2_K:
    case GgufType::kQ3_K:
    case GgufType::kQ4_K:
    case GgufType::kQ5_K:
    case GgufType::kQ6_K:
    case GgufType::kQ8_K:
      return true;
    default:
      return false;
  }
}

// --- Сырой тензор ----------------------------------------------------------

struct RawTensor {
  const uint8_t* data = nullptr;
  GgufType type = GgufType::kF32;
  // Для матрицы in = ne0 (непрерывная ось, длина строки), out = ne1 (число
  // строк). Для вектора in = длина, out = 1.
  int64_t in = 0;
  int64_t out = 1;
  int64_t rank = 0;
  std::string name;
};

RawTensor make_raw_tensor(const MappedFile& map, const GgufFile& file,
                          const std::string& name, int64_t expected_rank) {
  LLM_CHECK_MSG(file.has_tensor(name),
                file.path() << ": в GGUF нет тензора \"" << name << "\"");
  const GgufTensorInfo& info = file.tensor(name);
  LLM_CHECK_MSG(static_cast<int64_t>(info.dims.size()) == expected_rank,
                "у тензора " << name << " ранг " << info.dims.size()
                             << ", ожидался " << expected_rank);
  const GgufType type = info.type;
  if (!is_supported_weight_type(type)) {
    LLM_CHECK_MSG(false,
                  file.path() << ": тип " << serialize::gguf_type_name(type)
                              << " тензора " << name
                              << " не поддержан квантованным проходом "
                                 "(поддержаны F32, F16, Q4_0, Q8_0, "
                                 "Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K)");
  }
  const uint64_t nbytes = info.nbytes();
  LLM_CHECK_MSG(file.data_offset() <= map.size(),
                file.path() << ": данные начинаются за концом файла");
  const uint64_t data_start = file.data_offset();
  LLM_CHECK_MSG(info.offset <= map.size() - data_start &&
                    nbytes <= map.size() - data_start - info.offset,
                file.path() << ": тензор " << name << " выходит за файл");

  RawTensor tensor;
  tensor.name = name;
  tensor.type = type;
  tensor.rank = expected_rank;
  tensor.data = map.data() + data_start + info.offset;
  tensor.in = static_cast<int64_t>(info.dims[0]);
  tensor.out =
      expected_rank == 2 ? static_cast<int64_t>(info.dims[1]) : 1;
  const int64_t block =
      static_cast<int64_t>(serialize::gguf_block_elements(type));
  if (block > 1) {
    LLM_CHECK_MSG(tensor.in % block == 0,
                  "у тензора " << name << " длина строки " << tensor.in
                               << " не кратна " << block
                               << " — построчный квантованный проход не "
                                  "поддержан");
  }
  return tensor;
}

void expect_matrix(const RawTensor& tensor, int64_t in, int64_t out) {
  LLM_CHECK_MSG(tensor.rank == 2 && tensor.in == in && tensor.out == out,
                "у тензора " << tensor.name << " форма (" << tensor.out
                             << ", " << tensor.in << "), а нужна (" << out
                             << ", " << in << ")");
}

void expect_vector(const RawTensor& tensor, int64_t length) {
  LLM_CHECK_MSG(tensor.rank == 1 && tensor.in == length,
                "у тензора " << tensor.name << " длина " << tensor.in
                             << ", а нужна " << length);
}

std::vector<float> read_vector(const RawTensor& tensor, int64_t length) {
  expect_vector(tensor, length);
  std::vector<float> out(static_cast<std::size_t>(length));
  if (tensor.type == GgufType::kF32) {
    for (int64_t i = 0; i < length; ++i) {
      out[static_cast<std::size_t>(i)] = load_f32(tensor.data + i * 4);
    }
  } else if (tensor.type == GgufType::kF16) {
    for (int64_t i = 0; i < length; ++i) {
      out[static_cast<std::size_t>(i)] = load_f16(tensor.data + i * 2);
    }
  } else if (tensor.type == GgufType::kBF16) {
    for (int64_t i = 0; i < length; ++i) {
      out[static_cast<std::size_t>(i)] = load_bf16(tensor.data + i * 2);
    }
  } else {
    LLM_CHECK_MSG(false, "нормировка " << tensor.name
                                       << " должна быть F32 или F16, а не "
                                       << serialize::gguf_type_name(tensor.type));
  }
  return out;
}

// --- Квантованные ядра -----------------------------------------------------

float dot_f32_row(const uint8_t* row, const float* x, int64_t n) {
  float sum = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    sum += x[i] * load_f32(row + i * 4);
  }
  return sum;
}

float dot_f16_row(const uint8_t* row, const float* x, int64_t n) {
  float sum = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    sum += x[i] * load_f16(row + i * 2);
  }
  return sum;
}

float dot_bf16_row(const uint8_t* row, const float* x, int64_t n) {
  float sum = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    sum += x[i] * load_bf16(row + i * 2);
  }
  return sum;
}

struct QuantizedActivation {
  std::vector<int8_t> values;
  std::vector<float> scales;
};

void quantize_activation(const float* x, int64_t n,
                         QuantizedActivation* out) {
  LLM_CHECK_MSG(n % 32 == 0,
                "длина входа " << n << " не кратна 32 для Q8-активации");
  const int64_t blocks = n / 32;
  out->values.resize(static_cast<std::size_t>(n));
  out->scales.resize(static_cast<std::size_t>(blocks));
  for (int64_t block = 0; block < blocks; ++block) {
    const float* src = x + block * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float value = std::fabs(src[i]);
      if (value > amax) {
        amax = value;
      }
    }
    const float scale = amax / 127.0f;
    out->scales[static_cast<std::size_t>(block)] = scale;
    const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
    int8_t* dst = out->values.data() + block * 32;
    for (int i = 0; i < 32; ++i) {
      const float scaled = src[i] * inverse;
      int32_t q =
          static_cast<int32_t>(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
      if (q > 127) {
        q = 127;
      }
      if (q < -127) {
        q = -127;
      }
      dst[i] = static_cast<int8_t>(q);
    }
  }
}

// Q4_0: блок 32 значения = fp16 d + 16 байт полубайтов. Как и в ggml, первый
// полубайт байта j — элемент j, второй — элемент j+16; квант = nibble - 8.
float dot_q4_0_row(const uint8_t* row, const QuantizedActivation& act,
                   int64_t blocks) {
  float total = 0.0f;
  const uint8_t* p = row;
  for (int64_t block = 0; block < blocks; ++block) {
    const float d = load_f16(p);
    const uint8_t* qs = p + 2;
    const int8_t* qa = act.values.data() + block * 32;
    int32_t dot = 0;
    for (int j = 0; j < 16; ++j) {
      const int w0 = static_cast<int>(qs[j] & 0x0F) - 8;
      const int w1 = static_cast<int>(qs[j] >> 4) - 8;
      dot += w0 * static_cast<int>(qa[j]) +
             w1 * static_cast<int>(qa[j + 16]);
    }
    total += d * act.scales[static_cast<std::size_t>(block)] *
             static_cast<float>(dot);
    p += 18;
  }
  return total;
}

// Q8_0: блок 32 значения = fp16 d + 32 int8.
float dot_q8_0_row(const uint8_t* row, const QuantizedActivation& act,
                   int64_t blocks) {
  float total = 0.0f;
  const uint8_t* p = row;
  for (int64_t block = 0; block < blocks; ++block) {
    const float d = load_f16(p);
    const int8_t* qw = reinterpret_cast<const int8_t*>(p + 2);
    const int8_t* qa = act.values.data() + block * 32;
    int32_t dot = 0;
    for (int j = 0; j < 32; ++j) {
      dot += static_cast<int>(qw[j]) * static_cast<int>(qa[j]);
    }
    total += d * act.scales[static_cast<std::size_t>(block)] *
             static_cast<float>(dot);
    p += 34;
  }
  return total;
}

// Деквант одного суперблока K-кванта (256 значений) в float. Формулы 1:1 с
// декодером serialize/gguf.cpp; нужны для Q2_K/Q3_K/Q4_K/Q5_K/Q8_K, которые
// встречаются в GGUF-моделях (Gemma 4, смешанные квантования llama.cpp).
void dequantize_k_block(GgufType type, const uint8_t* p, float* dst) {
  if (type == GgufType::kQ2_K) {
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
    return;
  }
  if (type == GgufType::kQ3_K) {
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
        float dl = d_all * static_cast<float>(
                               static_cast<int>(scales[is++]) - 32);
        for (int l = 0; l < 16; ++l) {
          const float q = static_cast<float>((qs[l] >> shift) & 3) -
                          ((hm[l] & m) ? 0.0f : 4.0f);
          *cursor++ = dl * q;
        }
        dl = d_all * static_cast<float>(
                         static_cast<int>(scales[is++]) - 32);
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
    return;
  }
  if (type == GgufType::kQ4_K || type == GgufType::kQ5_K) {
    const float d = load_f16(p);
    const float min = load_f16(p + 2);
    const uint8_t* scales = p + 4;
    const uint8_t* qh = p + 16;
    const uint8_t* ql = p + (type == GgufType::kQ4_K ? 16 : 48);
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
    return;
  }
  if (type == GgufType::kQ8_K) {
    const float d = load_f32(p);
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
    for (int i = 0; i < 256; ++i) {
      dst[i] = static_cast<float>(qs[i]) * d;
    }
    return;
  }
  LLM_CHECK_MSG(false, "тип K-кванта "
                           << serialize::gguf_type_name(type)
                           << " не поддержан деквантом");
}

// Q6_K: суперблок 256 значений = 210 байт: ql[128], qh[64], int8 scales[16],
// fp16 d. Раскладка ровно как в декодере serialize/gguf.cpp: четыре группы по
// 32 значения на каждую половину суперблока.
float dot_q6_k_row(const uint8_t* row, const float* x, int64_t blocks) {
  float total = 0.0f;
  const uint8_t* p = row;
  for (int64_t block = 0; block < blocks; ++block) {
    const float d = load_f16(p + 208);
    const uint8_t* ql_base = p;
    const uint8_t* qh_base = p + 128;
    const int8_t* sc_base = reinterpret_cast<const int8_t*>(p + 192);
    const float* xb = x + block * 256;
    float block_sum = 0.0f;
    for (int half = 0; half < 2; ++half) {
      const uint8_t* ql = ql_base + half * 64;
      const uint8_t* qh = qh_base + half * 32;
      const int8_t* sc = sc_base + half * 8;
      const float* xs = xb + half * 128;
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
        block_sum += static_cast<float>(sc[is + 0]) *
                     static_cast<float>(q1) * xs[l];
        block_sum += static_cast<float>(sc[is + 2]) *
                     static_cast<float>(q2) * xs[l + 32];
        block_sum += static_cast<float>(sc[is + 4]) *
                     static_cast<float>(q3) * xs[l + 64];
        block_sum += static_cast<float>(sc[is + 6]) *
                     static_cast<float>(q4) * xs[l + 96];
      }
    }
    total += d * block_sum;
    p += 210;
  }
  return total;
}

// y = W * x. W хранится как (out строк, in элементов): в GGUF ne0 = in —
// непрерывная ось, ne1 = out — число строк.
void matvec(const RawTensor& weight, const float* x, std::vector<float>* y) {
  const int64_t in = weight.in;
  const int64_t out = weight.out;
  y->assign(static_cast<std::size_t>(out), 0.0f);
  float* dst = y->data();

  if (weight.type == GgufType::kF32) {
    const int64_t row_bytes = in * 4;
    parallel_range(out, 1, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        dst[row] = dot_f32_row(weight.data + row * row_bytes, x, in);
      }
    });
    return;
  }
  if (weight.type == GgufType::kF16) {
    const int64_t row_bytes = in * 2;
    parallel_range(out, 1, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        dst[row] = dot_f16_row(weight.data + row * row_bytes, x, in);
      }
    });
    return;
  }
  if (weight.type == GgufType::kBF16) {
    const int64_t row_bytes = in * 2;
    parallel_range(out, 1, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        dst[row] = dot_bf16_row(weight.data + row * row_bytes, x, in);
      }
    });
    return;
  }

  if (weight.type == GgufType::kQ6_K) {
    // Q6_K считаем как float-произведение с деквантом на лету: у Gemma 2 это
    // таблица эмбеддингов (она же выходная проекция), блок 256 значений.
    const int64_t blocks = in / 256;
    const int64_t row_bytes = blocks * 210;
    parallel_range(out, 1, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        dst[row] = dot_q6_k_row(weight.data + row * row_bytes, x, blocks);
      }
    });
    return;
  }
  if (weight.type == GgufType::kQ2_K || weight.type == GgufType::kQ3_K ||
      weight.type == GgufType::kQ4_K || weight.type == GgufType::kQ5_K ||
      weight.type == GgufType::kQ8_K) {
    const int64_t blocks = in / 256;
    const int64_t block_bytes =
        static_cast<int64_t>(serialize::gguf_block_bytes(weight.type));
    const int64_t row_bytes = blocks * block_bytes;
    parallel_range(out, 1, [&](int64_t begin, int64_t end) {
      float block_values[256];
      for (int64_t row = begin; row < end; ++row) {
        const uint8_t* p = weight.data + row * row_bytes;
        float total = 0.0f;
        for (int64_t block = 0; block < blocks; ++block) {
          dequantize_k_block(weight.type, p + block * block_bytes,
                             block_values);
          const float* xb = x + block * 256;
          for (int i = 0; i < 256; ++i) {
            total += block_values[i] * xb[i];
          }
        }
        dst[row] = total;
      }
    });
    return;
  }

  QuantizedActivation act;
  quantize_activation(x, in, &act);
  const int64_t blocks = in / 32;
  if (weight.type == GgufType::kQ4_0) {
    const int64_t row_bytes = blocks * 18;
    parallel_range(out, 1, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        dst[row] =
            dot_q4_0_row(weight.data + row * row_bytes, act, blocks);
      }
    });
    return;
  }
  if (weight.type == GgufType::kQ8_0) {
    const int64_t row_bytes = blocks * 34;
    parallel_range(out, 1, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        dst[row] =
            dot_q8_0_row(weight.data + row * row_bytes, act, blocks);
      }
    });
    return;
  }
  LLM_CHECK_MSG(false, "тип веса " << serialize::gguf_type_name(weight.type)
                                   << " не поддержан");
}

// --- Прочие операции Gemma -------------------------------------------------

void rms_norm_gemma(const float* x, const float* weight, float eps, int64_t n,
                    float* y) {
  double sum_squares = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double value = static_cast<double>(x[i]);
    sum_squares += value * value;
  }
  const float scale = static_cast<float>(
      1.0 / std::sqrt(sum_squares / static_cast<double>(n) +
                      static_cast<double>(eps)));
  for (int64_t i = 0; i < n; ++i) {
    y[i] = x[i] * scale * weight[i];
  }
}

// RMSNorm без обучаемого веса (так нормируется V в Gemma 4).
void rms_norm_no_weight(const float* x, float eps, int64_t n, float* y) {
  double sum_squares = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double value = static_cast<double>(x[i]);
    sum_squares += value * value;
  }
  const float scale = static_cast<float>(
      1.0 / std::sqrt(sum_squares / static_cast<double>(n) +
                      static_cast<double>(eps)));
  for (int64_t i = 0; i < n; ++i) {
    y[i] = x[i] * scale;
  }
}

void read_embedding_row(const RawTensor& tensor, int32_t token,
                        std::vector<float>* out) {
  LLM_CHECK_MSG(token >= 0 && token < tensor.out,
                "токен " << token << " вне словаря размера " << tensor.out);
  const int64_t in = tensor.in;
  out->assign(static_cast<std::size_t>(in), 0.0f);
  float* dst = out->data();
  const uint64_t block_elements = serialize::gguf_block_elements(tensor.type);
  const uint64_t block_bytes = serialize::gguf_block_bytes(tensor.type);
  const int64_t blocks =
      in / static_cast<int64_t>(block_elements);
  const uint8_t* row =
      tensor.data + static_cast<uint64_t>(token) *
                        static_cast<uint64_t>(blocks) * block_bytes;
  if (tensor.type == GgufType::kF32) {
    for (int64_t i = 0; i < in; ++i) {
      dst[i] = load_f32(row + i * 4);
    }
    return;
  }
  if (tensor.type == GgufType::kF16) {
    for (int64_t i = 0; i < in; ++i) {
      dst[i] = load_f16(row + i * 2);
    }
    return;
  }
  if (tensor.type == GgufType::kBF16) {
    for (int64_t i = 0; i < in; ++i) {
      dst[i] = load_bf16(row + i * 2);
    }
    return;
  }
  if (tensor.type == GgufType::kQ8_0) {
    const uint8_t* p = row;
    for (int64_t block = 0; block < blocks; ++block) {
      const float d = load_f16(p);
      const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
      for (int j = 0; j < 32; ++j) {
        dst[block * 32 + j] = static_cast<float>(q[j]) * d;
      }
      p += 34;
    }
    return;
  }
  if (tensor.type == GgufType::kQ4_0) {
    const uint8_t* p = row;
    for (int64_t block = 0; block < blocks; ++block) {
      const float d = load_f16(p);
      const uint8_t* qs = p + 2;
      for (int j = 0; j < 16; ++j) {
        dst[block * 32 + j] =
            static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8) * d;
        dst[block * 32 + 16 + j] =
            static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
      }
      p += 18;
    }
    return;
  }
  if (tensor.type == GgufType::kQ2_K || tensor.type == GgufType::kQ3_K ||
      tensor.type == GgufType::kQ4_K || tensor.type == GgufType::kQ5_K ||
      tensor.type == GgufType::kQ8_K) {
    const uint8_t* p = row;
    for (int64_t block = 0; block < blocks; ++block) {
      dequantize_k_block(tensor.type,
                         p + block * static_cast<int64_t>(block_bytes),
                         dst + block * 256);
    }
    return;
  }
  if (tensor.type == GgufType::kQ6_K) {
    const uint8_t* p = row;
    for (int64_t block = 0; block < blocks; ++block) {
      const float d = load_f16(p + 208);
      const uint8_t* ql_base = p;
      const uint8_t* qh_base = p + 128;
      const int8_t* sc_base = reinterpret_cast<const int8_t*>(p + 192);
      float* block_out = dst + block * 256;
      for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = ql_base + half * 64;
        const uint8_t* qh = qh_base + half * 32;
        const int8_t* sc = sc_base + half * 8;
        float* out = block_out + half * 128;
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
          out[l] = d * static_cast<float>(sc[is + 0]) *
                   static_cast<float>(q1);
          out[l + 32] = d * static_cast<float>(sc[is + 2]) *
                        static_cast<float>(q2);
          out[l + 64] = d * static_cast<float>(sc[is + 4]) *
                        static_cast<float>(q3);
          out[l + 96] = d * static_cast<float>(sc[is + 6]) *
                        static_cast<float>(q4);
        }
      }
      p += 210;
    }
    return;
  }
  LLM_CHECK_MSG(false, "тип таблицы эмбеддингов "
                           << serialize::gguf_type_name(tensor.type)
                           << " не поддержан");
}

// RoPE для раскладки половинок (NEOX в ggml, Gemma): пара координат внутри
// головы — (pair, pair + head_dim/2); та же частота, что у соседних пар нашей
// nn::Model, поэтому после перестановки каналов результат совпадает.
void apply_rope_halves(float* values, int64_t heads, int64_t head_dim,
                       int64_t position, float theta) {
  const int64_t half = head_dim / 2;
  std::vector<float> cosines(static_cast<std::size_t>(half));
  std::vector<float> sines(static_cast<std::size_t>(half));
  for (int64_t pair = 0; pair < half; ++pair) {
    const double exponent =
        -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim);
    const double frequency = std::pow(static_cast<double>(theta), exponent);
    const double angle = static_cast<double>(position) * frequency;
    cosines[static_cast<std::size_t>(pair)] =
        static_cast<float>(std::cos(angle));
    sines[static_cast<std::size_t>(pair)] =
        static_cast<float>(std::sin(angle));
  }
  for (int64_t head = 0; head < heads; ++head) {
    float* v = values + head * head_dim;
    for (int64_t pair = 0; pair < half; ++pair) {
      const float x0 = v[pair];
      const float x1 = v[pair + half];
      const float c = cosines[static_cast<std::size_t>(pair)];
      const float s = sines[static_cast<std::size_t>(pair)];
      v[pair] = x0 * c - x1 * s;
      v[pair + half] = x0 * s + x1 * c;
    }
  }
}

// RoPE Gemma 4: у глобальных слоёв частичный поворот — факторы из
// rope_freqs.weight (1 — обычная частота, огромный фактор — пара не
// поворачивается, т.е. cos=1, sin=0). У SWA-слоёв factors == nullptr.
void apply_rope_halves_ext(float* values, int64_t heads, int64_t head_dim,
                           int64_t position, float theta,
                           const std::vector<float>* factors) {
  const int64_t half = head_dim / 2;
  if (factors != nullptr && !factors->empty()) {
    LLM_CHECK_EQ(static_cast<int64_t>(factors->size()), half);
  }
  std::vector<float> cosines(static_cast<std::size_t>(half));
  std::vector<float> sines(static_cast<std::size_t>(half));
  for (int64_t pair = 0; pair < half; ++pair) {
    const double exponent =
        -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim);
    double frequency = std::pow(static_cast<double>(theta), exponent);
    if (factors != nullptr && !factors->empty()) {
      const float factor = (*factors)[static_cast<std::size_t>(pair)];
      if (factor > 1e10f) {
        cosines[static_cast<std::size_t>(pair)] = 1.0f;
        sines[static_cast<std::size_t>(pair)] = 0.0f;
        continue;
      }
      if (factor > 0.0f) {
        frequency /= static_cast<double>(factor);
      }
    }
    const double angle = static_cast<double>(position) * frequency;
    cosines[static_cast<std::size_t>(pair)] =
        static_cast<float>(std::cos(angle));
    sines[static_cast<std::size_t>(pair)] =
        static_cast<float>(std::sin(angle));
  }
  for (int64_t head = 0; head < heads; ++head) {
    float* v = values + head * head_dim;
    for (int64_t pair = 0; pair < half; ++pair) {
      const float x0 = v[pair];
      const float x1 = v[pair + half];
      const float c = cosines[static_cast<std::size_t>(pair)];
      const float s = sines[static_cast<std::size_t>(pair)];
      v[pair] = x0 * c - x1 * s;
      v[pair + half] = x0 * s + x1 * c;
    }
  }
}

// RoPE для раскладки соседних пар (llama.cpp LLAMA_ROPE_TYPE_NORM, Llama и
// Mistral с general.architecture=llama): в GGUF веса Q/K уже переставлены
// конвертером под эту раскладку, поэтому пары координат — (2*pair, 2*pair+1).
void apply_rope_pairs_ext(float* values, int64_t heads, int64_t head_dim,
                          int64_t position, float theta,
                          const std::vector<float>* factors) {
  const int64_t pairs = head_dim / 2;
  if (factors != nullptr && !factors->empty()) {
    LLM_CHECK_EQ(static_cast<int64_t>(factors->size()), pairs);
  }
  std::vector<float> cosines(static_cast<std::size_t>(pairs));
  std::vector<float> sines(static_cast<std::size_t>(pairs));
  for (int64_t pair = 0; pair < pairs; ++pair) {
    const double exponent =
        -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim);
    double frequency = std::pow(static_cast<double>(theta), exponent);
    if (factors != nullptr && !factors->empty()) {
      const float factor = (*factors)[static_cast<std::size_t>(pair)];
      if (factor > 1e10f) {
        cosines[static_cast<std::size_t>(pair)] = 1.0f;
        sines[static_cast<std::size_t>(pair)] = 0.0f;
        continue;
      }
      if (factor > 0.0f) {
        frequency /= static_cast<double>(factor);
      }
    }
    const double angle = static_cast<double>(position) * frequency;
    cosines[static_cast<std::size_t>(pair)] =
        static_cast<float>(std::cos(angle));
    sines[static_cast<std::size_t>(pair)] =
        static_cast<float>(std::sin(angle));
  }
  for (int64_t head = 0; head < heads; ++head) {
    float* v = values + head * head_dim;
    for (int64_t pair = 0; pair < pairs; ++pair) {
      const float x0 = v[2 * pair];
      const float x1 = v[2 * pair + 1];
      const float c = cosines[static_cast<std::size_t>(pair)];
      const float s = sines[static_cast<std::size_t>(pair)];
      v[2 * pair] = x0 * c - x1 * s;
      v[2 * pair + 1] = x0 * s + x1 * c;
    }
  }
}

inline float gelu_tanh(float x) {
  const float coefficient = 0.7978845608028654f;
  const float cubic = 0.044715f;
  const float inner = coefficient * (x + cubic * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float silu(float x) {
  return x / (1.0f + std::exp(-x));
}

// --- Генератор случайных чисел и выбор токена ------------------------------

class SimpleRng {
 public:
  explicit SimpleRng(uint64_t seed)
      : state_(seed != 0 ? seed : 0x9E3779B97F4A7C15ull) {}

  float uniform() {
    state_ += 0x9E3779B97F4A7C15ull;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<float>(z >> 32) / 4294967296.0f;
  }

 private:
  uint64_t state_;
};

int32_t sample_token(const std::vector<float>& logits,
                     const GgufGenerateOptions& options, SimpleRng* rng) {
  const int64_t count = static_cast<int64_t>(logits.size());
  LLM_CHECK_MSG(count > 0, "пустые логиты");
  if (options.temperature <= 0.0f) {
    int64_t best = 0;
    float best_value = logits[0];
    for (int64_t i = 1; i < count; ++i) {
      if (logits[static_cast<std::size_t>(i)] > best_value) {
        best_value = logits[static_cast<std::size_t>(i)];
        best = i;
      }
    }
    return static_cast<int32_t>(best);
  }

  std::vector<std::pair<float, int32_t>> sorted;
  sorted.reserve(static_cast<std::size_t>(count));
  const float inverse_temperature = 1.0f / options.temperature;
  for (int64_t i = 0; i < count; ++i) {
    sorted.push_back(std::make_pair(
        logits[static_cast<std::size_t>(i)] * inverse_temperature,
        static_cast<int32_t>(i)));
  }
  int64_t k = options.top_k > 0
                  ? std::min<int64_t>(options.top_k, count)
                  : count;
  std::partial_sort(
      sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(k),
      sorted.end(),
      [](const std::pair<float, int32_t>& a,
         const std::pair<float, int32_t>& b) {
        if (a.first != b.first) {
          return a.first > b.first;
        }
        return a.second < b.second;
      });

  std::vector<float> probabilities(static_cast<std::size_t>(k));
  double sum = 0.0;
  const double maximum = static_cast<double>(sorted[0].first);
  for (int64_t i = 0; i < k; ++i) {
    const double value =
        std::exp(static_cast<double>(sorted[static_cast<std::size_t>(i)].first) -
                 maximum);
    probabilities[static_cast<std::size_t>(i)] = static_cast<float>(value);
    sum += value;
  }
  for (int64_t i = 0; i < k; ++i) {
    probabilities[static_cast<std::size_t>(i)] =
        static_cast<float>(probabilities[static_cast<std::size_t>(i)] / sum);
  }
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    double cumulative = 0.0;
    int64_t keep = 0;
    for (int64_t i = 0; i < k; ++i) {
      cumulative += probabilities[static_cast<std::size_t>(i)];
      keep = i + 1;
      if (cumulative >= static_cast<double>(options.top_p)) {
        break;
      }
    }
    double renorm = 0.0;
    for (int64_t i = 0; i < keep; ++i) {
      renorm += probabilities[static_cast<std::size_t>(i)];
    }
    if (renorm > 0.0) {
      for (int64_t i = 0; i < keep; ++i) {
        probabilities[static_cast<std::size_t>(i)] = static_cast<float>(
            static_cast<double>(probabilities[static_cast<std::size_t>(i)]) /
            renorm);
      }
    }
    k = keep;
  }
  const float r = rng->uniform();
  double cumulative = 0.0;
  for (int64_t i = 0; i < k; ++i) {
    cumulative += probabilities[static_cast<std::size_t>(i)];
    if (static_cast<double>(r) <= cumulative) {
      return sorted[static_cast<std::size_t>(i)].second;
    }
  }
  return sorted[static_cast<std::size_t>(k - 1)].second;
}

}  // namespace

// --- Реализация прохода ----------------------------------------------------

struct GgufGemmaRunner::Impl {
  struct Layer {
    RawTensor q;
    RawTensor k;
    RawTensor v;
    RawTensor o;
    RawTensor gate;
    RawTensor up;
    RawTensor down;
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> post_attn_norm;
    std::vector<float> post_ffn_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    // Bias проекций q/k/v (Qwen2/Qwen2.5); пусто, если attention_bias=false.
    std::vector<float> q_bias;
    std::vector<float> k_bias;
    std::vector<float> v_bias;
    // Bias FFN (mlp_bias); пусто, если mlp_bias=false.
    std::vector<float> gate_bias;
    std::vector<float> up_bias;
    std::vector<float> down_bias;
  };

  nn::ModelConfig config;
  // general.architecture=="llama" (Llama/Mistral): Q/K в GGUF уже в раскладке
  // соседних пар, RoPE — LLAMA_ROPE_TYPE_NORM. У Gemma/Qwen — половинки.
  bool rope_pairs = false;
  MappedFile file;
  RawTensor token_embedding;
  RawTensor output_weight;
  std::vector<float> final_norm;
  std::vector<Layer> layers;
  int64_t head_dim = 0;
  int64_t kv_dim = 0;
  int64_t heads_per_kv = 0;
  std::vector<float> k_cache;
  std::vector<float> v_cache;
  // Делители частот RoPE от rope_scaling; пусто — обычный RoPE.
  std::vector<float> rope_divisors;

  // --- Gemma 4 (E2B): PLE, shared KV, разные head_dim у SWA/global слоёв ---
  struct G4Layer {
    RawTensor q;
    RawTensor k;
    RawTensor v;
    RawTensor o;
    RawTensor gate;
    RawTensor up;
    RawTensor down;
    RawTensor inp_gate;
    RawTensor proj;
    std::vector<float> attn_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> post_attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> post_ffn_norm;
    std::vector<float> ple_post_norm;
    float out_scale = 1.0f;
    bool has_kv = false;
    bool is_swa = false;
    int64_t kv_source = -1;
    int64_t head_dim = 0;
    int64_t ffn_hidden = 0;
  };
  bool gemma4 = false;
  RawTensor g4_per_layer_embedding;
  RawTensor g4_model_proj;
  std::vector<float> g4_proj_norm;
  std::vector<float> g4_rope_freqs;
  int64_t g4_d_model = 0;
  int64_t g4_n_heads = 0;
  int64_t g4_n_kv_heads = 0;
  int64_t g4_ple_dim = 0;
  int64_t g4_sliding_window = 0;
  int64_t g4_head_dim_global = 0;
  int64_t g4_head_dim_swa = 0;
  float g4_eps = 0.0f;
  float g4_final_softcap = 0.0f;
  float g4_rope_theta_global = 0.0f;
  float g4_rope_theta_swa = 0.0f;
  std::vector<G4Layer> g4_layers;
  std::vector<std::vector<float>> g4_k_cache;
  std::vector<std::vector<float>> g4_v_cache;

  // --- Qwen3.5: гибрид Gated DeltaNet и full attention ---
  struct Q35Layer {
    bool recurrent = false;
    std::vector<float> attn_norm;
    std::vector<float> post_attn_norm;
    RawTensor ffn_gate;
    RawTensor ffn_up;
    RawTensor ffn_down;
    // linear attention (Gated DeltaNet)
    RawTensor qkv;
    RawTensor gate;
    std::vector<float> ssm_conv_weights;
    RawTensor ssm_alpha;
    RawTensor ssm_beta;
    RawTensor ssm_out;
    std::vector<float> ssm_dt;
    std::vector<float> ssm_a;
    std::vector<float> ssm_norm;
    // full attention
    RawTensor q;
    RawTensor k;
    RawTensor v;
    RawTensor o;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
  };
  bool qwen35 = false;
  std::vector<Q35Layer> q35_layers;
  int64_t q35_full_interval = 0;
  int64_t q35_conv_kernel = 0;
  int64_t q35_n_k_heads = 0;
  int64_t q35_n_v_heads = 0;
  int64_t q35_head_k_dim = 0;
  int64_t q35_head_v_dim = 0;
  int64_t q35_key_dim = 0;
  int64_t q35_value_dim = 0;
  int64_t q35_conv_dim = 0;
  int64_t q35_rope_dim = 0;
  float q35_eps = 0.0f;
  float q35_rope_theta = 0.0f;
  std::vector<std::vector<float>> q35_conv_state;
  std::vector<std::vector<float>> q35_ssm_state;

  void init_gemma4(const GgufFile& gguf, int64_t max_seq_len);
  std::vector<float> gemma4_forward_token(int32_t token, int64_t position);
  void init_qwen35(const GgufFile& gguf, int64_t max_seq_len);
  std::vector<float> qwen35_forward_token(int32_t token, int64_t position);

  Impl(const GgufFile& gguf, int64_t max_seq_len)
      : file(gguf.path()) {
    if (gguf.has_metadata("general.architecture") &&
        gguf.get_string("general.architecture") == "qwen35") {
      init_qwen35(gguf, max_seq_len);
      return;
    }
    if (gguf.has_metadata("general.architecture") &&
        gguf.get_string("general.architecture") == "gemma4") {
      init_gemma4(gguf, max_seq_len);
      return;
    }
    const serialize::GgufConfig parsed =
        serialize::read_gguf_config(gguf, max_seq_len);
    config = parsed.model;
    rope_pairs = gguf.has_metadata("general.architecture") &&
                 gguf.get_string("general.architecture") == "llama";
    if (config.uses_rope_scaling()) {
      rope_divisors = config.rope_scaling_divisors();
    }
    head_dim = config.head_dim();
    kv_dim = config.kv_dim();
    heads_per_kv = config.heads_per_kv();
    LLM_CHECK_MSG(kv_dim == config.n_kv_heads * head_dim && head_dim > 0,
                  "несогласованная форма внимания");

    token_embedding = make_raw_tensor(file, gguf, "token_embd.weight", 2);
    expect_matrix(token_embedding, config.d_model, config.vocab_size);
    if (config.tie_embeddings) {
      output_weight = token_embedding;
    } else {
      output_weight = make_raw_tensor(file, gguf, "output.weight", 2);
      expect_matrix(output_weight, config.d_model, config.vocab_size);
    }
    final_norm = read_vector(
        make_raw_tensor(file, gguf, "output_norm.weight", 1),
        config.d_model);

    layers.resize(static_cast<std::size_t>(config.n_layers));
    for (int64_t index = 0; index < config.n_layers; ++index) {
      Layer& layer = layers[static_cast<std::size_t>(index)];
      const std::string prefix = "blk." + std::to_string(index) + ".";
      layer.attn_norm = read_vector(
          make_raw_tensor(file, gguf, prefix + "attn_norm.weight", 1),
          config.d_model);
      layer.ffn_norm = read_vector(
          make_raw_tensor(file, gguf, prefix + "ffn_norm.weight", 1),
          config.d_model);
      if (config.sandwich_norm) {
        layer.post_attn_norm = read_vector(
            make_raw_tensor(file, gguf,
                            prefix + "post_attention_norm.weight", 1),
            config.d_model);
        layer.post_ffn_norm = read_vector(
            make_raw_tensor(file, gguf, prefix + "post_ffw_norm.weight", 1),
            config.d_model);
      }
      layer.q = make_raw_tensor(file, gguf, prefix + "attn_q.weight", 2);
      expect_matrix(layer.q, config.d_model, config.n_heads * head_dim);
      layer.k = make_raw_tensor(file, gguf, prefix + "attn_k.weight", 2);
      expect_matrix(layer.k, config.d_model, kv_dim);
      layer.v = make_raw_tensor(file, gguf, prefix + "attn_v.weight", 2);
      expect_matrix(layer.v, config.d_model, kv_dim);
      layer.o = make_raw_tensor(file, gguf, prefix + "attn_output.weight", 2);
      expect_matrix(layer.o, config.n_heads * head_dim, config.d_model);
      if (config.qk_norm) {
        layer.q_norm = read_vector(
            make_raw_tensor(file, gguf, prefix + "attn_q_norm.weight", 1),
            head_dim);
        layer.k_norm = read_vector(
            make_raw_tensor(file, gguf, prefix + "attn_k_norm.weight", 1),
            head_dim);
      }
      if (config.attention_bias) {
        layer.q_bias = read_vector(
            make_raw_tensor(file, gguf, prefix + "attn_q.bias", 1),
            config.n_heads * head_dim);
        layer.k_bias = read_vector(
            make_raw_tensor(file, gguf, prefix + "attn_k.bias", 1), kv_dim);
        layer.v_bias = read_vector(
            make_raw_tensor(file, gguf, prefix + "attn_v.bias", 1), kv_dim);
      }
      layer.gate = make_raw_tensor(file, gguf, prefix + "ffn_gate.weight", 2);
      expect_matrix(layer.gate, config.d_model, config.ffn_hidden);
      layer.up = make_raw_tensor(file, gguf, prefix + "ffn_up.weight", 2);
      expect_matrix(layer.up, config.d_model, config.ffn_hidden);
      layer.down = make_raw_tensor(file, gguf, prefix + "ffn_down.weight", 2);
      expect_matrix(layer.down, config.ffn_hidden, config.d_model);
      if (config.mlp_bias) {
        layer.gate_bias = read_vector(
            make_raw_tensor(file, gguf, prefix + "ffn_gate.bias", 1),
            config.ffn_hidden);
        layer.up_bias = read_vector(
            make_raw_tensor(file, gguf, prefix + "ffn_up.bias", 1),
            config.ffn_hidden);
        layer.down_bias = read_vector(
            make_raw_tensor(file, gguf, prefix + "ffn_down.bias", 1),
            config.d_model);
      }
    }

    const int64_t cache_elements = config.n_layers * config.n_kv_heads *
                                   config.max_seq_len * head_dim;
    LLM_CHECK_MSG(cache_elements > 0, "нулевой размер KV-кэша");
    k_cache.assign(static_cast<std::size_t>(cache_elements), 0.0f);
    v_cache.assign(static_cast<std::size_t>(cache_elements), 0.0f);
  }

  float* k_at(int64_t layer, int64_t kv_head, int64_t position) {
    const int64_t index =
        ((layer * config.n_kv_heads + kv_head) * config.max_seq_len +
         position) *
        head_dim;
    return k_cache.data() + index;
  }

  float* v_at(int64_t layer, int64_t kv_head, int64_t position) {
    const int64_t index =
        ((layer * config.n_kv_heads + kv_head) * config.max_seq_len +
         position) *
        head_dim;
    return v_cache.data() + index;
  }

  std::vector<float> forward_token(int32_t token, int64_t position) {
    if (qwen35) {
      return qwen35_forward_token(token, position);
    }
    if (gemma4) {
      return gemma4_forward_token(token, position);
    }
    LLM_CHECK_MSG(position >= 0 && position < config.max_seq_len,
                  "позиция " << position << " вне окна " << config.max_seq_len);
    LLM_CHECK_MSG(token >= 0 && token < token_embedding.out,
                  "токен " << token << " вне словаря "
                           << token_embedding.out);

    const int64_t d_model = config.d_model;
    const int64_t attn_dim = config.n_heads * head_dim;
    float scale = config.attn_scale_scalar > 0.0f
                      ? 1.0f / std::sqrt(config.attn_scale_scalar)
                      : 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (config.rope_attention_factor != 1.0f) {
      scale *= config.rope_attention_factor * config.rope_attention_factor;
    }

    std::vector<float> x;
    read_embedding_row(token_embedding, token, &x);
    if (config.scale_embeddings) {
      const float embedding_scale =
          std::sqrt(static_cast<float>(config.d_model));
      for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] *= embedding_scale;
      }
    }

    std::vector<float> normalized(static_cast<std::size_t>(d_model));
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attended(static_cast<std::size_t>(attn_dim));
    std::vector<float> projected(static_cast<std::size_t>(d_model));
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> down;

    for (int64_t layer_index = 0; layer_index < config.n_layers;
         ++layer_index) {
      Layer& layer = layers[static_cast<std::size_t>(layer_index)];

      rms_norm_gemma(x.data(), layer.attn_norm.data(), config.norm_eps,
                     d_model, normalized.data());
      matvec(layer.q, normalized.data(), &q);
      matvec(layer.k, normalized.data(), &k);
      matvec(layer.v, normalized.data(), &v);
      if (config.attention_bias) {
        // В GGUF bias лежит в том же порядке каналов, что и матрицы Q/K
        // (половинки NEOX), а RoPE ниже считается по половинкам — поэтому
        // смещение прибавляется как есть, без перестановки.
        for (std::size_t i = 0; i < q.size(); ++i) {
          q[i] += layer.q_bias[i];
        }
        for (std::size_t i = 0; i < k.size(); ++i) {
          k[i] += layer.k_bias[i];
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
          v[i] += layer.v_bias[i];
        }
      }

      if (config.qk_norm) {
        for (int64_t head = 0; head < config.n_heads; ++head) {
          float* q_head = q.data() + head * head_dim;
          rms_norm_gemma(q_head, layer.q_norm.data(), config.norm_eps,
                         head_dim, q_head);
        }
        for (int64_t head = 0; head < config.n_kv_heads; ++head) {
          float* k_head = k.data() + head * head_dim;
          rms_norm_gemma(k_head, layer.k_norm.data(), config.norm_eps,
                         head_dim, k_head);
        }
      }

      float rope_theta = config.rope_theta;
      if (config.rope_local_theta > 0.0f &&
          config.layer_is_sliding(layer_index)) {
        rope_theta = config.rope_local_theta;
      }
      const std::vector<float>* rope_factors =
          rope_divisors.empty() ? nullptr : &rope_divisors;
      if (rope_pairs) {
        apply_rope_pairs_ext(q.data(), config.n_heads, head_dim, position,
                             rope_theta, rope_factors);
        apply_rope_pairs_ext(k.data(), config.n_kv_heads, head_dim, position,
                             rope_theta, rope_factors);
      } else {
        apply_rope_halves_ext(q.data(), config.n_heads, head_dim, position,
                              rope_theta, rope_factors);
        apply_rope_halves_ext(k.data(), config.n_kv_heads, head_dim, position,
                              rope_theta, rope_factors);
      }

      for (int64_t head = 0; head < config.n_kv_heads; ++head) {
        std::copy(k.begin() + head * head_dim,
                  k.begin() + (head + 1) * head_dim,
                  k_at(layer_index, head, position));
        std::copy(v.begin() + head * head_dim,
                  v.begin() + (head + 1) * head_dim,
                  v_at(layer_index, head, position));
      }

      const int64_t window =
          config.layer_is_sliding(layer_index) ? config.sliding_window : 0;
      int64_t begin = 0;
      if (window > 0) {
        begin = position - window + 1;
        if (begin < 0) {
          begin = 0;
        }
      }
      const int64_t end = position + 1;
      std::vector<float> scores;
      std::vector<float> head_output(static_cast<std::size_t>(head_dim));

      for (int64_t head = 0; head < config.n_heads; ++head) {
        const int64_t kv_head = head / heads_per_kv;
        const float* query = q.data() + head * head_dim;
        const int64_t visible = end - begin;
        scores.resize(static_cast<std::size_t>(visible));
        float maximum = -std::numeric_limits<float>::infinity();
        for (int64_t t = begin; t < end; ++t) {
          const float* key = k_at(layer_index, kv_head, t);
          float dot = 0.0f;
          for (int64_t d = 0; d < head_dim; ++d) {
            dot += query[d] * key[d];
          }
          float value = dot * scale;
          if (config.attn_logit_softcapping > 0.0f) {
            const float cap = config.attn_logit_softcapping;
            value = cap * std::tanh(value / cap);
          }
          scores[static_cast<std::size_t>(t - begin)] = value;
          if (value > maximum) {
            maximum = value;
          }
        }
        double sum = 0.0;
        for (int64_t i = 0; i < visible; ++i) {
          const float e = static_cast<float>(std::exp(
              static_cast<double>(scores[static_cast<std::size_t>(i)]) -
              static_cast<double>(maximum)));
          scores[static_cast<std::size_t>(i)] = e;
          sum += e;
        }
        const float inverse =
            sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
        std::fill(head_output.begin(), head_output.end(), 0.0f);
        for (int64_t t = begin; t < end; ++t) {
          const float weight =
              scores[static_cast<std::size_t>(t - begin)] * inverse;
          const float* value = v_at(layer_index, kv_head, t);
          for (int64_t d = 0; d < head_dim; ++d) {
            head_output[static_cast<std::size_t>(d)] += weight * value[d];
          }
        }
        std::copy(head_output.begin(), head_output.end(),
                  attended.begin() + head * head_dim);
      }

      matvec(layer.o, attended.data(), &projected);
      if (config.sandwich_norm) {
        rms_norm_gemma(projected.data(), layer.post_attn_norm.data(),
                       config.norm_eps, d_model, projected.data());
      }
      for (int64_t i = 0; i < d_model; ++i) {
        x[static_cast<std::size_t>(i)] += projected[static_cast<std::size_t>(i)];
      }

      rms_norm_gemma(x.data(), layer.ffn_norm.data(), config.norm_eps,
                     d_model, normalized.data());
      matvec(layer.gate, normalized.data(), &gate);
      matvec(layer.up, normalized.data(), &up);
      if (config.mlp_bias) {
        for (std::size_t i = 0; i < gate.size(); ++i) {
          gate[i] += layer.gate_bias[i];
          up[i] += layer.up_bias[i];
        }
      }
      for (std::size_t i = 0; i < gate.size(); ++i) {
        if (config.ffn == nn::FfnKind::kSwiGlu) {
          gate[i] = silu(gate[i]) * up[i];
        } else {
          gate[i] = gelu_tanh(gate[i]) * up[i];
        }
      }
      matvec(layer.down, gate.data(), &down);
      if (config.mlp_bias) {
        for (std::size_t i = 0; i < down.size(); ++i) {
          down[i] += layer.down_bias[i];
        }
      }
      if (config.sandwich_norm) {
        rms_norm_gemma(down.data(), layer.post_ffn_norm.data(),
                       config.norm_eps, d_model, down.data());
      }
      for (int64_t i = 0; i < d_model; ++i) {
        x[static_cast<std::size_t>(i)] += down[static_cast<std::size_t>(i)];
      }
    }

    rms_norm_gemma(x.data(), final_norm.data(), config.norm_eps, d_model,
                   normalized.data());
    std::vector<float> logits;
    matvec(output_weight, normalized.data(), &logits);
    if (config.final_logit_softcapping > 0.0f) {
      const float cap = config.final_logit_softcapping;
      for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = cap * std::tanh(logits[i] / cap);
      }
    }
    return logits;
  }
};

void GgufGemmaRunner::Impl::init_gemma4(const GgufFile& gguf,
                                        int64_t max_seq_len) {
  gemma4 = true;
  const serialize::GgufConfig parsed =
      serialize::read_gguf_config(gguf, max_seq_len);
  config = parsed.model;
  g4_d_model = config.d_model;
  g4_n_heads = config.n_heads;
  g4_n_kv_heads = config.n_kv_heads;
  g4_eps = config.norm_eps;
  g4_rope_theta_global = config.rope_theta;
  g4_rope_theta_swa = config.rope_local_theta;
  g4_sliding_window = config.sliding_window;
  g4_final_softcap = config.final_logit_softcapping;
  const int64_t n_layers = config.n_layers;
  g4_head_dim_global = config.head_dim();
  g4_head_dim_swa =
      gguf.has_metadata("gemma4.attention.key_length_swa")
          ? static_cast<int64_t>(gguf.get_uint(
                "gemma4.attention.key_length_swa", g4_head_dim_global))
          : g4_head_dim_global;
  if (gguf.has_metadata("gemma4.attention.value_length_swa")) {
    LLM_CHECK_MSG(
        static_cast<int64_t>(gguf.get_uint(
            "gemma4.attention.value_length_swa", g4_head_dim_swa)) ==
            g4_head_dim_swa,
        "gemma4: разная размерность Q/K и V у SWA-слоёв не поддержана");
  }
  g4_ple_dim = static_cast<int64_t>(
      gguf.get_uint("gemma4.embedding_length_per_layer_input", 0));
  const int64_t shared_kv = static_cast<int64_t>(
      gguf.get_uint("gemma4.attention.shared_kv_layers", 0));
  LLM_CHECK_MSG(shared_kv >= 0 && shared_kv < n_layers,
                "gemma4: некорректное число shared_kv_layers " << shared_kv);
  const int64_t kv_from_start = n_layers - shared_kv;
  if (shared_kv > 0) {
    LLM_CHECK_MSG(kv_from_start >= 2,
                  "gemma4: shared_kv_layers оставляет меньше двух KV-слоёв");
  }

  std::vector<int64_t> ffn_sizes(static_cast<std::size_t>(n_layers),
                                 config.ffn_hidden);
  if (gguf.has_metadata("gemma4.feed_forward_length")) {
    const serialize::GgufValue& value =
        gguf.metadata_at("gemma4.feed_forward_length");
    if (value.is_array()) {
      LLM_CHECK_MSG(static_cast<int64_t>(value.array_size()) == n_layers,
                    "gemma4: feed_forward_length должен быть длины "
                        << n_layers);
      for (int64_t l = 0; l < n_layers; ++l) {
        ffn_sizes[static_cast<std::size_t>(l)] = static_cast<int64_t>(
            value.at(static_cast<std::size_t>(l)).as_uint64());
      }
    }
  }

  std::vector<bool> is_swa(static_cast<std::size_t>(n_layers), false);
  if (gguf.has_metadata("gemma4.attention.sliding_window_pattern")) {
    const serialize::GgufValue& value =
        gguf.metadata_at("gemma4.attention.sliding_window_pattern");
    if (value.is_array()) {
      LLM_CHECK_MSG(static_cast<int64_t>(value.array_size()) == n_layers,
                    "gemma4: sliding_window_pattern должен быть длины "
                        << n_layers);
      for (int64_t l = 0; l < n_layers; ++l) {
        const serialize::GgufValue& item =
            value.at(static_cast<std::size_t>(l));
        is_swa[static_cast<std::size_t>(l)] =
            item.type == serialize::GgufValueType::kBool
                ? item.as_bool()
                : (item.as_int64() != 0);
      }
    } else {
      for (int64_t l = 0; l < n_layers; ++l) {
        is_swa[static_cast<std::size_t>(l)] = config.layer_is_sliding(l);
      }
    }
  } else {
    for (int64_t l = 0; l < n_layers; ++l) {
      is_swa[static_cast<std::size_t>(l)] = config.layer_is_sliding(l);
    }
  }

  token_embedding = make_raw_tensor(file, gguf, "token_embd.weight", 2);
  expect_matrix(token_embedding, g4_d_model, config.vocab_size);
  if (gguf.has_tensor("output.weight")) {
    output_weight = make_raw_tensor(file, gguf, "output.weight", 2);
    expect_matrix(output_weight, g4_d_model, config.vocab_size);
  } else {
    output_weight = token_embedding;
  }
  final_norm = read_vector(
      make_raw_tensor(file, gguf, "output_norm.weight", 1), g4_d_model);

  if (g4_ple_dim > 0) {
    g4_per_layer_embedding =
        make_raw_tensor(file, gguf, "per_layer_token_embd.weight", 2);
    expect_matrix(g4_per_layer_embedding, g4_ple_dim * n_layers,
                  config.vocab_size);
    g4_model_proj =
        make_raw_tensor(file, gguf, "per_layer_model_proj.weight", 2);
    expect_matrix(g4_model_proj, g4_d_model, g4_ple_dim * n_layers);
    g4_proj_norm = read_vector(
        make_raw_tensor(file, gguf, "per_layer_proj_norm.weight", 1),
        g4_ple_dim);
  }
  if (gguf.has_tensor("rope_freqs.weight")) {
    g4_rope_freqs = read_vector(
        make_raw_tensor(file, gguf, "rope_freqs.weight", 1),
        g4_head_dim_global / 2);
  }

  g4_layers.resize(static_cast<std::size_t>(n_layers));
  g4_k_cache.resize(static_cast<std::size_t>(n_layers));
  g4_v_cache.resize(static_cast<std::size_t>(n_layers));
  for (int64_t l = 0; l < n_layers; ++l) {
    G4Layer& layer = g4_layers[static_cast<std::size_t>(l)];
    layer.is_swa = is_swa[static_cast<std::size_t>(l)];
    layer.head_dim = layer.is_swa ? g4_head_dim_swa : g4_head_dim_global;
    layer.ffn_hidden = ffn_sizes[static_cast<std::size_t>(l)];
    layer.has_kv = l < kv_from_start;
    layer.kv_source =
        layer.has_kv ? l : (kv_from_start - (layer.is_swa ? 2 : 1));
    if (!layer.has_kv) {
      LLM_CHECK_MSG(layer.kv_source >= 0 && layer.kv_source < l,
                    "gemma4: слой " << l << " ссылается на неверный KV-слой");
      LLM_CHECK_MSG(
          g4_layers[static_cast<std::size_t>(layer.kv_source)].head_dim ==
              layer.head_dim,
          "gemma4: у shared-KV слоя " << l
                                      << " head_dim не совпал с источником");
    }
    const std::string prefix = "blk." + std::to_string(l) + ".";
    layer.attn_norm = read_vector(
        make_raw_tensor(file, gguf, prefix + "attn_norm.weight", 1),
        g4_d_model);
    layer.q_norm = read_vector(
        make_raw_tensor(file, gguf, prefix + "attn_q_norm.weight", 1),
        layer.head_dim);
    layer.post_attn_norm = read_vector(
        make_raw_tensor(file, gguf, prefix + "post_attention_norm.weight", 1),
        g4_d_model);
    layer.ffn_norm = read_vector(
        make_raw_tensor(file, gguf, prefix + "ffn_norm.weight", 1), g4_d_model);
    layer.post_ffn_norm = read_vector(
        make_raw_tensor(file, gguf, prefix + "post_ffw_norm.weight", 1),
        g4_d_model);
    if (g4_ple_dim > 0) {
      layer.ple_post_norm = read_vector(
          make_raw_tensor(file, gguf, prefix + "post_norm.weight", 1),
          g4_d_model);
    }
    if (gguf.has_tensor(prefix + "layer_output_scale.weight")) {
      const std::vector<float> scale = read_vector(
          make_raw_tensor(file, gguf, prefix + "layer_output_scale.weight", 1),
          1);
      layer.out_scale = scale[0];
    } else {
      layer.out_scale = 1.0f;
    }
    layer.q = make_raw_tensor(file, gguf, prefix + "attn_q.weight", 2);
    expect_matrix(layer.q, g4_d_model, g4_n_heads * layer.head_dim);
    layer.o = make_raw_tensor(file, gguf, prefix + "attn_output.weight", 2);
    expect_matrix(layer.o, g4_n_heads * layer.head_dim, g4_d_model);
    if (layer.has_kv) {
      layer.k_norm = read_vector(
          make_raw_tensor(file, gguf, prefix + "attn_k_norm.weight", 1),
          layer.head_dim);
      layer.k = make_raw_tensor(file, gguf, prefix + "attn_k.weight", 2);
      expect_matrix(layer.k, g4_d_model, g4_n_kv_heads * layer.head_dim);
      if (gguf.has_tensor(prefix + "attn_v.weight")) {
        layer.v = make_raw_tensor(file, gguf, prefix + "attn_v.weight", 2);
        expect_matrix(layer.v, g4_d_model, g4_n_kv_heads * layer.head_dim);
      } else {
        layer.v = layer.k;
      }
      const int64_t cache_size =
          config.max_seq_len * g4_n_kv_heads * layer.head_dim;
      g4_k_cache[static_cast<std::size_t>(l)].assign(
          static_cast<std::size_t>(cache_size), 0.0f);
      g4_v_cache[static_cast<std::size_t>(l)].assign(
          static_cast<std::size_t>(cache_size), 0.0f);
    }
    layer.gate = make_raw_tensor(file, gguf, prefix + "ffn_gate.weight", 2);
    expect_matrix(layer.gate, g4_d_model, layer.ffn_hidden);
    layer.up = make_raw_tensor(file, gguf, prefix + "ffn_up.weight", 2);
    expect_matrix(layer.up, g4_d_model, layer.ffn_hidden);
    layer.down = make_raw_tensor(file, gguf, prefix + "ffn_down.weight", 2);
    expect_matrix(layer.down, layer.ffn_hidden, g4_d_model);
    if (g4_ple_dim > 0) {
      layer.inp_gate =
          make_raw_tensor(file, gguf, prefix + "inp_gate.weight", 2);
      expect_matrix(layer.inp_gate, g4_d_model, g4_ple_dim);
      layer.proj = make_raw_tensor(file, gguf, prefix + "proj.weight", 2);
      expect_matrix(layer.proj, g4_ple_dim, g4_d_model);
    }
  }
}

std::vector<float> GgufGemmaRunner::Impl::gemma4_forward_token(
    int32_t token, int64_t position) {
  LLM_CHECK_MSG(position >= 0 && position < config.max_seq_len,
                "позиция " << position << " вне окна " << config.max_seq_len);
  LLM_CHECK_MSG(token >= 0 && token < token_embedding.out,
                "токен " << token << " вне словаря " << token_embedding.out);
  const int64_t n_layers = static_cast<int64_t>(g4_layers.size());
  const int64_t d_model = g4_d_model;

  std::vector<float> x;
  read_embedding_row(token_embedding, token, &x);
  const float emb_scale = std::sqrt(static_cast<float>(d_model));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] *= emb_scale;
  }

  std::vector<std::vector<float>> ple_inputs;
  if (g4_ple_dim > 0) {
    std::vector<float> ple_token;
    read_embedding_row(g4_per_layer_embedding, token, &ple_token);
    const float token_scale =
        std::sqrt(static_cast<float>(g4_ple_dim)) / std::sqrt(2.0f);
    for (std::size_t i = 0; i < ple_token.size(); ++i) {
      ple_token[i] *= token_scale;
    }
    std::vector<float> projected;
    matvec(g4_model_proj, x.data(), &projected);
    const float inverse_sqrt2 = 1.0f / std::sqrt(2.0f);
    const float proj_eps = g4_eps * static_cast<float>(d_model);
    ple_inputs.resize(static_cast<std::size_t>(n_layers));
    std::vector<float> slice(static_cast<std::size_t>(g4_ple_dim));
    std::vector<float> ple_norm(static_cast<std::size_t>(g4_ple_dim));
    for (int64_t l = 0; l < n_layers; ++l) {
      const int64_t base = l * g4_ple_dim;
      for (int64_t j = 0; j < g4_ple_dim; ++j) {
        slice[static_cast<std::size_t>(j)] =
            projected[static_cast<std::size_t>(base + j)];
      }
      rms_norm_gemma(slice.data(), g4_proj_norm.data(), proj_eps, g4_ple_dim,
                     ple_norm.data());
      ple_inputs[static_cast<std::size_t>(l)].resize(
          static_cast<std::size_t>(g4_ple_dim));
      for (int64_t j = 0; j < g4_ple_dim; ++j) {
        ple_inputs[static_cast<std::size_t>(l)][static_cast<std::size_t>(j)] =
            ple_norm[static_cast<std::size_t>(j)] * inverse_sqrt2 +
            ple_token[static_cast<std::size_t>(base + j)];
      }
    }
  }

  const int64_t heads_per_kv = g4_n_heads / g4_n_kv_heads;
  std::vector<float> normalized(static_cast<std::size_t>(d_model));
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> attended;
  std::vector<float> attn_projected;
  std::vector<float> ffn_gate;
  std::vector<float> ffn_up;
  std::vector<float> ffn_down;
  std::vector<float> head_output;
  std::vector<float> scores;
  std::vector<float> ple_gate;
  std::vector<float> ple_projected;

  for (int64_t l = 0; l < n_layers; ++l) {
    G4Layer& layer = g4_layers[static_cast<std::size_t>(l)];
    const int64_t head_dim = layer.head_dim;

    rms_norm_gemma(x.data(), layer.attn_norm.data(), g4_eps, d_model,
                   normalized.data());
    matvec(layer.q, normalized.data(), &q);
    for (int64_t h = 0; h < g4_n_heads; ++h) {
      float* q_head = q.data() + h * head_dim;
      rms_norm_gemma(q_head, layer.q_norm.data(), g4_eps, head_dim, q_head);
    }
    const std::vector<float>* factors =
        (!layer.is_swa && !g4_rope_freqs.empty()) ? &g4_rope_freqs : nullptr;
    const float rope_theta =
        layer.is_swa ? g4_rope_theta_swa : g4_rope_theta_global;
    apply_rope_halves_ext(q.data(), g4_n_heads, head_dim, position, rope_theta,
                          factors);
    if (layer.has_kv) {
      matvec(layer.k, normalized.data(), &k);
      matvec(layer.v, normalized.data(), &v);
      for (int64_t h = 0; h < g4_n_kv_heads; ++h) {
        float* k_head = k.data() + h * head_dim;
        rms_norm_gemma(k_head, layer.k_norm.data(), g4_eps, head_dim, k_head);
        float* v_head = v.data() + h * head_dim;
        rms_norm_no_weight(v_head, g4_eps, head_dim, v_head);
      }
      apply_rope_halves_ext(k.data(), g4_n_kv_heads, head_dim, position,
                            rope_theta, factors);
      std::vector<float>& k_cache = g4_k_cache[static_cast<std::size_t>(l)];
      std::vector<float>& v_cache = g4_v_cache[static_cast<std::size_t>(l)];
      for (int64_t h = 0; h < g4_n_kv_heads; ++h) {
        const int64_t offset = (position * g4_n_kv_heads + h) * head_dim;
        for (int64_t d = 0; d < head_dim; ++d) {
          k_cache[static_cast<std::size_t>(offset + d)] =
              k[static_cast<std::size_t>(h * head_dim + d)];
          v_cache[static_cast<std::size_t>(offset + d)] =
              v[static_cast<std::size_t>(h * head_dim + d)];
        }
      }
    }

    const int64_t cache_layer = layer.has_kv ? l : layer.kv_source;
    const std::vector<float>& k_cache =
        g4_k_cache[static_cast<std::size_t>(cache_layer)];
    const std::vector<float>& v_cache =
        g4_v_cache[static_cast<std::size_t>(cache_layer)];
    int64_t begin = 0;
    if (layer.is_swa && g4_sliding_window > 0) {
      begin = position - g4_sliding_window + 1;
      if (begin < 0) {
        begin = 0;
      }
    }
    const int64_t end = position + 1;
    attended.assign(static_cast<std::size_t>(g4_n_heads * head_dim), 0.0f);
    head_output.assign(static_cast<std::size_t>(head_dim), 0.0f);
    for (int64_t h = 0; h < g4_n_heads; ++h) {
      const int64_t kv_head = h / heads_per_kv;
      const float* query = q.data() + h * head_dim;
      const int64_t visible = end - begin;
      scores.resize(static_cast<std::size_t>(visible));
      float maximum = -std::numeric_limits<float>::infinity();
      for (int64_t t = begin; t < end; ++t) {
        const float* key =
            k_cache.data() + (t * g4_n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (int64_t d = 0; d < head_dim; ++d) {
          dot += query[d] * key[d];
        }
        // Масштаб внимания Gemma 4 равен 1.0 (без 1/sqrt(head_dim)).
        scores[static_cast<std::size_t>(t - begin)] = dot;
        if (dot > maximum) {
          maximum = dot;
        }
      }
      double sum = 0.0;
      for (int64_t i = 0; i < visible; ++i) {
        const float e = static_cast<float>(std::exp(
            static_cast<double>(scores[static_cast<std::size_t>(i)]) -
            static_cast<double>(maximum)));
        scores[static_cast<std::size_t>(i)] = e;
        sum += e;
      }
      const float inverse = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
      std::fill(head_output.begin(), head_output.end(), 0.0f);
      for (int64_t t = begin; t < end; ++t) {
        const float weight =
            scores[static_cast<std::size_t>(t - begin)] * inverse;
        const float* value =
            v_cache.data() + (t * g4_n_kv_heads + kv_head) * head_dim;
        for (int64_t d = 0; d < head_dim; ++d) {
          head_output[static_cast<std::size_t>(d)] += weight * value[d];
        }
      }
      std::copy(head_output.begin(), head_output.end(),
                attended.begin() + h * head_dim);
    }
    matvec(layer.o, attended.data(), &attn_projected);
    rms_norm_gemma(attn_projected.data(), layer.post_attn_norm.data(), g4_eps,
                   d_model, normalized.data());
    for (int64_t i = 0; i < d_model; ++i) {
      x[static_cast<std::size_t>(i)] += normalized[static_cast<std::size_t>(i)];
    }

    rms_norm_gemma(x.data(), layer.ffn_norm.data(), g4_eps, d_model,
                   normalized.data());
    matvec(layer.gate, normalized.data(), &ffn_gate);
    matvec(layer.up, normalized.data(), &ffn_up);
    for (std::size_t i = 0; i < ffn_gate.size(); ++i) {
      ffn_gate[i] = gelu_tanh(ffn_gate[i]) * ffn_up[i];
    }
    matvec(layer.down, ffn_gate.data(), &ffn_down);
    rms_norm_gemma(ffn_down.data(), layer.post_ffn_norm.data(), g4_eps,
                   d_model, normalized.data());
    for (int64_t i = 0; i < d_model; ++i) {
      x[static_cast<std::size_t>(i)] += normalized[static_cast<std::size_t>(i)];
    }

    if (g4_ple_dim > 0) {
      const std::vector<float> pe_in = x;
      matvec(layer.inp_gate, x.data(), &ple_gate);
      const std::vector<float>& ple =
          ple_inputs[static_cast<std::size_t>(l)];
      for (std::size_t i = 0; i < ple_gate.size(); ++i) {
        ple_gate[i] = gelu_tanh(ple_gate[i]) * ple[i];
      }
      matvec(layer.proj, ple_gate.data(), &ple_projected);
      rms_norm_gemma(ple_projected.data(), layer.ple_post_norm.data(), g4_eps,
                     d_model, normalized.data());
      for (int64_t i = 0; i < d_model; ++i) {
        x[static_cast<std::size_t>(i)] =
            pe_in[static_cast<std::size_t>(i)] +
            normalized[static_cast<std::size_t>(i)];
      }
    }
    if (layer.out_scale != 1.0f) {
      for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] *= layer.out_scale;
      }
    }
  }

  rms_norm_gemma(x.data(), final_norm.data(), g4_eps, d_model,
                 normalized.data());
  std::vector<float> logits;
  matvec(output_weight, normalized.data(), &logits);
  if (g4_final_softcap > 0.0f) {
    for (std::size_t i = 0; i < logits.size(); ++i) {
      logits[i] =
          g4_final_softcap * std::tanh(logits[i] / g4_final_softcap);
    }
  }
  return logits;
}

void GgufGemmaRunner::Impl::init_qwen35(const GgufFile& gguf,
                                        int64_t max_seq_len) {
  qwen35 = true;
  const serialize::GgufConfig parsed =
      serialize::read_gguf_config(gguf, max_seq_len);
  config = parsed.model;
  head_dim = config.head_dim();
  kv_dim = config.kv_dim();
  heads_per_kv = config.heads_per_kv();
  q35_full_interval = parsed.qwen35_full_attention_interval;
  q35_conv_kernel = parsed.qwen35_ssm_conv_kernel;
  q35_n_k_heads = parsed.qwen35_ssm_group_count;
  q35_n_v_heads = parsed.qwen35_ssm_time_step_rank;
  q35_head_k_dim = parsed.qwen35_ssm_state_size;
  q35_head_v_dim = parsed.qwen35_ssm_inner_size / q35_n_v_heads;
  q35_rope_dim = parsed.qwen35_rope_dim;
  q35_eps = config.norm_eps;
  q35_rope_theta = config.rope_theta;
  LLM_CHECK_MSG(head_dim > 0 && q35_full_interval > 0 &&
                    q35_conv_kernel > 0 && q35_n_k_heads > 0 &&
                    q35_n_v_heads > 0 && q35_head_k_dim > 0 &&
                    q35_head_v_dim > 0,
                "qwen35: некорректные гиперпараметры");
  LLM_CHECK_MSG(q35_head_k_dim == q35_head_v_dim,
                "qwen35: state_size=" << q35_head_k_dim
                                      << " не равен размерности головы V "
                                      << q35_head_v_dim);
  LLM_CHECK_MSG(kv_dim == config.n_kv_heads * head_dim,
                "qwen35: несогласованная форма внимания");
  q35_key_dim = q35_head_k_dim * q35_n_k_heads;
  q35_value_dim = q35_head_v_dim * q35_n_v_heads;
  q35_conv_dim = 2 * q35_key_dim + q35_value_dim;

  token_embedding = make_raw_tensor(file, gguf, "token_embd.weight", 2);
  expect_matrix(token_embedding, config.d_model, config.vocab_size);
  if (config.tie_embeddings) {
    output_weight = token_embedding;
  } else {
    output_weight = make_raw_tensor(file, gguf, "output.weight", 2);
    expect_matrix(output_weight, config.d_model, config.vocab_size);
  }
  final_norm = read_vector(
      make_raw_tensor(file, gguf, "output_norm.weight", 1), config.d_model);

  const int64_t d_model = config.d_model;
  q35_layers.resize(static_cast<std::size_t>(config.n_layers));
  q35_conv_state.resize(static_cast<std::size_t>(config.n_layers));
  q35_ssm_state.resize(static_cast<std::size_t>(config.n_layers));
  for (int64_t index = 0; index < config.n_layers; ++index) {
    Q35Layer& layer = q35_layers[static_cast<std::size_t>(index)];
    const std::string prefix = "blk." + std::to_string(index) + ".";
    layer.recurrent =
        parsed.qwen35_recurrent_layers.empty()
            ? (((index + 1) % q35_full_interval) != 0)
            : (parsed.qwen35_recurrent_layers[static_cast<std::size_t>(index)] !=
               0);
    layer.attn_norm = read_vector(
        make_raw_tensor(file, gguf, prefix + "attn_norm.weight", 1), d_model);
    layer.post_attn_norm = read_vector(
        make_raw_tensor(file, gguf, prefix + "post_attention_norm.weight", 1),
        d_model);
    layer.ffn_gate =
        make_raw_tensor(file, gguf, prefix + "ffn_gate.weight", 2);
    expect_matrix(layer.ffn_gate, d_model, config.ffn_hidden);
    layer.ffn_up = make_raw_tensor(file, gguf, prefix + "ffn_up.weight", 2);
    expect_matrix(layer.ffn_up, d_model, config.ffn_hidden);
    layer.ffn_down =
        make_raw_tensor(file, gguf, prefix + "ffn_down.weight", 2);
    expect_matrix(layer.ffn_down, config.ffn_hidden, d_model);
    if (layer.recurrent) {
      layer.qkv = make_raw_tensor(file, gguf, prefix + "attn_qkv.weight", 2);
      expect_matrix(layer.qkv, d_model, q35_conv_dim);
      layer.gate =
          make_raw_tensor(file, gguf, prefix + "attn_gate.weight", 2);
      expect_matrix(layer.gate, d_model, q35_value_dim);
      const RawTensor conv =
          make_raw_tensor(file, gguf, prefix + "ssm_conv1d.weight", 2);
      expect_matrix(conv, q35_conv_kernel, q35_conv_dim);
      LLM_CHECK_MSG(conv.type == GgufType::kF32 ||
                        conv.type == GgufType::kF16 ||
                        conv.type == GgufType::kBF16,
                    "qwen35: ssm_conv1d.weight должен быть F32/F16/BF16");
      const int64_t conv_elems = q35_conv_kernel * q35_conv_dim;
      layer.ssm_conv_weights.resize(static_cast<std::size_t>(conv_elems));
      for (int64_t i = 0; i < conv_elems; ++i) {
        if (conv.type == GgufType::kF32) {
          layer.ssm_conv_weights[static_cast<std::size_t>(i)] =
              load_f32(conv.data + static_cast<std::size_t>(i) * 4);
        } else if (conv.type == GgufType::kF16) {
          layer.ssm_conv_weights[static_cast<std::size_t>(i)] =
              load_f16(conv.data + static_cast<std::size_t>(i) * 2);
        } else {
          layer.ssm_conv_weights[static_cast<std::size_t>(i)] =
              load_bf16(conv.data + static_cast<std::size_t>(i) * 2);
        }
      }
      layer.ssm_alpha =
          make_raw_tensor(file, gguf, prefix + "ssm_alpha.weight", 2);
      expect_matrix(layer.ssm_alpha, d_model, q35_n_v_heads);
      layer.ssm_beta =
          make_raw_tensor(file, gguf, prefix + "ssm_beta.weight", 2);
      expect_matrix(layer.ssm_beta, d_model, q35_n_v_heads);
      layer.ssm_out =
          make_raw_tensor(file, gguf, prefix + "ssm_out.weight", 2);
      expect_matrix(layer.ssm_out, q35_value_dim, d_model);
      layer.ssm_dt = read_vector(
          make_raw_tensor(file, gguf, prefix + "ssm_dt.bias", 1),
          q35_n_v_heads);
      layer.ssm_a = read_vector(
          make_raw_tensor(file, gguf, prefix + "ssm_a", 1), q35_n_v_heads);
      layer.ssm_norm = read_vector(
          make_raw_tensor(file, gguf, prefix + "ssm_norm.weight", 1),
          q35_head_v_dim);
      q35_conv_state[static_cast<std::size_t>(index)].assign(
          static_cast<std::size_t>((q35_conv_kernel - 1) * q35_conv_dim),
          0.0f);
      q35_ssm_state[static_cast<std::size_t>(index)].assign(
          static_cast<std::size_t>(q35_n_v_heads * q35_head_v_dim *
                                   q35_head_v_dim),
          0.0f);
    } else {
      layer.q = make_raw_tensor(file, gguf, prefix + "attn_q.weight", 2);
      expect_matrix(layer.q, d_model, config.n_heads * 2 * head_dim);
      layer.k = make_raw_tensor(file, gguf, prefix + "attn_k.weight", 2);
      expect_matrix(layer.k, d_model, kv_dim);
      layer.v = make_raw_tensor(file, gguf, prefix + "attn_v.weight", 2);
      expect_matrix(layer.v, d_model, kv_dim);
      layer.o = make_raw_tensor(file, gguf, prefix + "attn_output.weight", 2);
      expect_matrix(layer.o, config.n_heads * head_dim, d_model);
      layer.q_norm = read_vector(
          make_raw_tensor(file, gguf, prefix + "attn_q_norm.weight", 1),
          head_dim);
      layer.k_norm = read_vector(
          make_raw_tensor(file, gguf, prefix + "attn_k_norm.weight", 1),
          head_dim);
    }
  }

  const int64_t cache_elements =
      config.n_layers * config.n_kv_heads * config.max_seq_len * head_dim;
  LLM_CHECK_MSG(cache_elements > 0, "qwen35: нулевой размер KV-кэша");
  k_cache.assign(static_cast<std::size_t>(cache_elements), 0.0f);
  v_cache.assign(static_cast<std::size_t>(cache_elements), 0.0f);
}

std::vector<float> GgufGemmaRunner::Impl::qwen35_forward_token(
    int32_t token, int64_t position) {
  LLM_CHECK_MSG(position >= 0 && position < config.max_seq_len,
                "позиция " << position << " вне окна " << config.max_seq_len);
  LLM_CHECK_MSG(token >= 0 && token < token_embedding.out,
                "токен " << token << " вне словаря " << token_embedding.out);
  const int64_t d_model = config.d_model;
  const int64_t ffn_hidden = config.ffn_hidden;
  const int64_t n_heads = config.n_heads;
  const int64_t n_kv_heads = config.n_kv_heads;
  const float attn_scale =
      1.0f / std::sqrt(static_cast<float>(head_dim));

  const auto sigmoid = [](float x) {
    return 1.0f / (1.0f + std::exp(-x));
  };
  const auto softplus = [](float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
  };
  // Частичный RoPE Qwen3.5: половинки внутри первых rope_dim каналов головы
  // (как NEOX/IMROPE в llama.cpp), остальные каналы не трогаются.
  const auto rope_partial = [this](float* values, int64_t heads,
                                   int64_t hd, int64_t pos) {
    const int64_t half = q35_rope_dim / 2;
    std::vector<float> cosines(static_cast<std::size_t>(half));
    std::vector<float> sines(static_cast<std::size_t>(half));
    for (int64_t pair = 0; pair < half; ++pair) {
      const double exponent =
          -2.0 * static_cast<double>(pair) / static_cast<double>(q35_rope_dim);
      const double angle =
          static_cast<double>(pos) *
          std::pow(static_cast<double>(q35_rope_theta), exponent);
      cosines[static_cast<std::size_t>(pair)] =
          static_cast<float>(std::cos(angle));
      sines[static_cast<std::size_t>(pair)] =
          static_cast<float>(std::sin(angle));
    }
    for (int64_t head = 0; head < heads; ++head) {
      float* v = values + head * hd;
      for (int64_t pair = 0; pair < half; ++pair) {
        const float x0 = v[pair];
        const float x1 = v[pair + half];
        const float c = cosines[static_cast<std::size_t>(pair)];
        const float s = sines[static_cast<std::size_t>(pair)];
        v[pair] = x0 * c - x1 * s;
        v[pair + half] = x0 * s + x1 * c;
      }
    }
  };

  std::vector<float> x;
  read_embedding_row(token_embedding, token, &x);
  std::vector<float> normed(static_cast<std::size_t>(d_model));
  std::vector<float> attn_out(static_cast<std::size_t>(d_model));
  std::vector<float> ffn_gate_values;
  std::vector<float> ffn_up_values;
  std::vector<float> ffn_down_values;

  for (int64_t li = 0; li < config.n_layers; ++li) {
    const Q35Layer& layer = q35_layers[static_cast<std::size_t>(li)];
    rms_norm_gemma(x.data(), layer.attn_norm.data(), q35_eps, d_model,
                   normed.data());

    if (layer.recurrent) {
      std::vector<float> qkv;
      std::vector<float> z;
      std::vector<float> alpha_pre;
      std::vector<float> beta_pre;
      matvec(layer.qkv, normed.data(), &qkv);
      matvec(layer.gate, normed.data(), &z);
      matvec(layer.ssm_alpha, normed.data(), &alpha_pre);
      matvec(layer.ssm_beta, normed.data(), &beta_pre);

      // Свёртка по времени (kernel=4), затем SiLU.
      const int64_t hist = q35_conv_kernel - 1;
      std::vector<float>& cs = q35_conv_state[static_cast<std::size_t>(li)];
      std::vector<float> conv_out(static_cast<std::size_t>(q35_conv_dim));
      for (int64_t c = 0; c < q35_conv_dim; ++c) {
        float sum = 0.0f;
        for (int64_t k = 0; k < hist; ++k) {
          const float w = layer.ssm_conv_weights[static_cast<std::size_t>(
              c * q35_conv_kernel + k)];
          sum += w * cs[static_cast<std::size_t>(c * hist + k)];
        }
        const float w_last = layer.ssm_conv_weights[static_cast<std::size_t>(
            c * q35_conv_kernel + hist)];
        sum += w_last * qkv[static_cast<std::size_t>(c)];
        conv_out[static_cast<std::size_t>(c)] = silu(sum);
        for (int64_t k = 0; k + 1 < hist; ++k) {
          cs[static_cast<std::size_t>(c * hist + k)] =
              cs[static_cast<std::size_t>(c * hist + k + 1)];
        }
        if (hist > 0) {
          cs[static_cast<std::size_t>(c * hist + hist - 1)] =
              qkv[static_cast<std::size_t>(c)];
        }
      }

      // L2-норма q и k по головам: x / sqrt(sum(x^2) + eps).
      const auto l2_norm_head = [this](float* v, int64_t n) {
        double sum = 0.0;
        for (int64_t i = 0; i < n; ++i) {
          sum += static_cast<double>(v[i]) * static_cast<double>(v[i]);
        }
        const float scale =
            1.0f / static_cast<float>(std::sqrt(sum + static_cast<double>(q35_eps)));
        for (int64_t i = 0; i < n; ++i) {
          v[i] *= scale;
        }
      };
      float* q_conv = conv_out.data();
      float* k_conv = conv_out.data() + q35_key_dim;
      float* v_conv = conv_out.data() + 2 * q35_key_dim;
      for (int64_t h = 0; h < q35_n_k_heads; ++h) {
        l2_norm_head(q_conv + h * q35_head_k_dim, q35_head_k_dim);
        l2_norm_head(k_conv + h * q35_head_k_dim, q35_head_k_dim);
      }

      // Gated DeltaNet: состояние M[j*S+i] = S[i][j].
      const int64_t S = q35_head_v_dim;
      const float gdn_scale = 1.0f / std::sqrt(static_cast<float>(S));
      std::vector<float>& state = q35_ssm_state[static_cast<std::size_t>(li)];
      std::vector<float> gdn_out(static_cast<std::size_t>(q35_value_dim));
      std::vector<float> delta(static_cast<std::size_t>(S));
      for (int64_t h = 0; h < q35_n_v_heads; ++h) {
        const int64_t qk_head = h % q35_n_k_heads;
        const float* q = q_conv + qk_head * q35_head_k_dim;
        const float* k = k_conv + qk_head * q35_head_k_dim;
        const float* v = v_conv + h * q35_head_v_dim;
        float* M = state.data() + h * S * S;
        const float beta = sigmoid(beta_pre[static_cast<std::size_t>(h)]);
        const float gate = softplus(alpha_pre[static_cast<std::size_t>(h)] +
                                    layer.ssm_dt[static_cast<std::size_t>(h)]) *
                           layer.ssm_a[static_cast<std::size_t>(h)];
        const float decay = std::exp(gate);
        for (int64_t idx = 0; idx < S * S; ++idx) {
          M[idx] *= decay;
        }
        for (int64_t j = 0; j < S; ++j) {
          float sum = 0.0f;
          for (int64_t i = 0; i < S; ++i) {
            sum += M[j * S + i] * k[i];
          }
          delta[static_cast<std::size_t>(j)] =
              (v[j] - sum) * beta;
        }
        for (int64_t j = 0; j < S; ++j) {
          const float d = delta[static_cast<std::size_t>(j)];
          for (int64_t i = 0; i < S; ++i) {
            M[j * S + i] += d * k[i];
          }
        }
        float* out = gdn_out.data() + h * S;
        for (int64_t j = 0; j < S; ++j) {
          float sum = 0.0f;
          for (int64_t i = 0; i < S; ++i) {
            sum += M[j * S + i] * q[i];
          }
          out[j] = sum * gdn_scale;
        }
      }

      // Gated RMSNorm: norm(gdn_out, ssm_norm) * silu(z).
      std::vector<float> final_out(static_cast<std::size_t>(q35_value_dim));
      for (int64_t h = 0; h < q35_n_v_heads; ++h) {
        const float* in = gdn_out.data() + h * S;
        const float* z_head = z.data() + h * q35_head_v_dim;
        double sum = 0.0;
        for (int64_t j = 0; j < S; ++j) {
          sum += static_cast<double>(in[j]) * static_cast<double>(in[j]);
        }
        const float scale = static_cast<float>(
            1.0 / std::sqrt(sum / static_cast<double>(S) +
                            static_cast<double>(q35_eps)));
        for (int64_t j = 0; j < S; ++j) {
          const float normalized = in[j] * scale *
                                   layer.ssm_norm[static_cast<std::size_t>(j)];
          final_out[static_cast<std::size_t>(h * S + j)] =
              normalized * silu(z_head[j]);
        }
      }
      matvec(layer.ssm_out, final_out.data(), &attn_out);
    } else {
      std::vector<float> qfull;
      matvec(layer.q, normed.data(), &qfull);
      std::vector<float> kvec;
      std::vector<float> vvec;
      matvec(layer.k, normed.data(), &kvec);
      matvec(layer.v, normed.data(), &vvec);
      std::vector<float> q_heads(static_cast<std::size_t>(n_heads * head_dim));
      std::vector<float> gates(static_cast<std::size_t>(n_heads * head_dim));
      for (int64_t h = 0; h < n_heads; ++h) {
        for (int64_t d = 0; d < head_dim; ++d) {
          q_heads[static_cast<std::size_t>(h * head_dim + d)] =
              qfull[static_cast<std::size_t>((h * 2) * head_dim + d)];
          gates[static_cast<std::size_t>(h * head_dim + d)] =
              qfull[static_cast<std::size_t>((h * 2 + 1) * head_dim + d)];
        }
      }
      for (int64_t h = 0; h < n_heads; ++h) {
        rms_norm_gemma(q_heads.data() + h * head_dim, layer.q_norm.data(),
                       q35_eps, head_dim, q_heads.data() + h * head_dim);
      }
      for (int64_t h = 0; h < n_kv_heads; ++h) {
        rms_norm_gemma(kvec.data() + h * head_dim, layer.k_norm.data(),
                       q35_eps, head_dim, kvec.data() + h * head_dim);
      }
      rope_partial(q_heads.data(), n_heads, head_dim, position);
      rope_partial(kvec.data(), n_kv_heads, head_dim, position);
      for (int64_t h = 0; h < n_kv_heads; ++h) {
        std::copy(kvec.begin() + h * head_dim,
                  kvec.begin() + (h + 1) * head_dim,
                  k_at(li, h, position));
        std::copy(vvec.begin() + h * head_dim,
                  vvec.begin() + (h + 1) * head_dim,
                  v_at(li, h, position));
      }
      std::vector<float> attended(static_cast<std::size_t>(n_heads * head_dim));
      std::vector<float> scores;
      std::vector<float> head_out(static_cast<std::size_t>(head_dim));
      const int64_t end = position + 1;
      for (int64_t h = 0; h < n_heads; ++h) {
        const int64_t kv_head = h / heads_per_kv;
        const float* q = q_heads.data() + h * head_dim;
        scores.assign(static_cast<std::size_t>(end), 0.0f);
        float maximum = -std::numeric_limits<float>::infinity();
        for (int64_t t = 0; t < end; ++t) {
          const float* key = k_at(li, kv_head, t);
          float dot = 0.0f;
          for (int64_t d = 0; d < head_dim; ++d) {
            dot += q[d] * key[d];
          }
          const float score = dot * attn_scale;
          scores[static_cast<std::size_t>(t)] = score;
          if (score > maximum) {
            maximum = score;
          }
        }
        double sum = 0.0;
        for (int64_t t = 0; t < end; ++t) {
          const float e =
              std::exp(scores[static_cast<std::size_t>(t)] - maximum);
          scores[static_cast<std::size_t>(t)] = e;
          sum += static_cast<double>(e);
        }
        std::fill(head_out.begin(), head_out.end(), 0.0f);
        for (int64_t t = 0; t < end; ++t) {
          const float weight = static_cast<float>(
              static_cast<double>(scores[static_cast<std::size_t>(t)]) / sum);
          const float* value = v_at(li, kv_head, t);
          for (int64_t d = 0; d < head_dim; ++d) {
            head_out[static_cast<std::size_t>(d)] += weight * value[d];
          }
        }
        for (int64_t d = 0; d < head_dim; ++d) {
          attended[static_cast<std::size_t>(h * head_dim + d)] =
              head_out[static_cast<std::size_t>(d)] *
              sigmoid(gates[static_cast<std::size_t>(h * head_dim + d)]);
        }
      }
      matvec(layer.o, attended.data(), &attn_out);
    }

    for (int64_t i = 0; i < d_model; ++i) {
      x[static_cast<std::size_t>(i)] += attn_out[static_cast<std::size_t>(i)];
    }
    rms_norm_gemma(x.data(), layer.post_attn_norm.data(), q35_eps, d_model,
                   normed.data());
    matvec(layer.ffn_gate, normed.data(), &ffn_gate_values);
    matvec(layer.ffn_up, normed.data(), &ffn_up_values);
    for (int64_t i = 0; i < ffn_hidden; ++i) {
      ffn_gate_values[static_cast<std::size_t>(i)] =
          silu(ffn_gate_values[static_cast<std::size_t>(i)]) *
          ffn_up_values[static_cast<std::size_t>(i)];
    }
    matvec(layer.ffn_down, ffn_gate_values.data(), &ffn_down_values);
    for (int64_t i = 0; i < d_model; ++i) {
      x[static_cast<std::size_t>(i)] +=
          ffn_down_values[static_cast<std::size_t>(i)];
    }
  }

  rms_norm_gemma(x.data(), final_norm.data(), q35_eps, d_model,
                 normed.data());
  std::vector<float> logits;
  matvec(output_weight, normed.data(), &logits);
  return logits;
}

GgufGemmaRunner::GgufGemmaRunner() {}
GgufGemmaRunner::~GgufGemmaRunner() {}
GgufGemmaRunner::GgufGemmaRunner(GgufGemmaRunner&& other)
    : impl_(std::move(other.impl_)) {}
GgufGemmaRunner& GgufGemmaRunner::operator=(GgufGemmaRunner&& other) {
  impl_ = std::move(other.impl_);
  return *this;
}

GgufGemmaRunner GgufGemmaRunner::load(const GgufFile& file,
                                      int64_t max_seq_len) {
  GgufGemmaRunner runner;
  runner.impl_.reset(new Impl(file, max_seq_len));
  return runner;
}

const nn::ModelConfig& GgufGemmaRunner::config() const {
  LLM_CHECK_MSG(impl_ != nullptr, "раннер не загружен");
  return impl_->config;
}

std::vector<float> GgufGemmaRunner::forward_token(int32_t token,
                                                  int64_t position) {
  LLM_CHECK_MSG(impl_ != nullptr, "раннер не загружен");
  return impl_->forward_token(token, position);
}

void GgufGemmaRunner::reset() {
  LLM_CHECK_MSG(impl_ != nullptr, "раннер не загружен");
  std::fill(impl_->k_cache.begin(), impl_->k_cache.end(), 0.0f);
  std::fill(impl_->v_cache.begin(), impl_->v_cache.end(), 0.0f);
  for (std::size_t layer = 0; layer < impl_->g4_k_cache.size(); ++layer) {
    std::fill(impl_->g4_k_cache[layer].begin(),
              impl_->g4_k_cache[layer].end(), 0.0f);
    std::fill(impl_->g4_v_cache[layer].begin(),
              impl_->g4_v_cache[layer].end(), 0.0f);
  }
  for (std::size_t layer = 0; layer < impl_->q35_conv_state.size(); ++layer) {
    std::fill(impl_->q35_conv_state[layer].begin(),
              impl_->q35_conv_state[layer].end(), 0.0f);
    std::fill(impl_->q35_ssm_state[layer].begin(),
              impl_->q35_ssm_state[layer].end(), 0.0f);
  }
}

int64_t GgufGemmaRunner::vocab_size() const {
  return config().vocab_size;
}

GgufGenerateResult generate_tokens(GgufGemmaRunner* runner,
                                   const std::vector<int32_t>& prompt,
                                   const GgufGenerateOptions& options) {
  LLM_CHECK(runner != nullptr);
  LLM_CHECK_MSG(!prompt.empty(),
                "затравка пуста — модели нечего продолжать");
  LLM_CHECK_MSG(options.max_tokens >= 0,
                "число генерируемых токенов отрицательно");
  const nn::ModelConfig& config = runner->config();
  LLM_CHECK_MSG(static_cast<int64_t>(prompt.size()) <= config.max_seq_len,
                "затравка длиннее окна " << config.max_seq_len);

  GgufGenerateResult result;
  runner->reset();
  SimpleRng rng(options.seed);
  std::vector<float> logits;

  const std::chrono::steady_clock::time_point prompt_start =
      std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    logits = runner->forward_token(prompt[i], static_cast<int64_t>(i));
  }
  const std::chrono::steady_clock::time_point prompt_end =
      std::chrono::steady_clock::now();
  result.prompt_seconds =
      std::chrono::duration<double>(prompt_end - prompt_start).count();

  const std::chrono::steady_clock::time_point generate_start =
      std::chrono::steady_clock::now();
  while (static_cast<int64_t>(result.tokens.size()) < options.max_tokens) {
    const int32_t next = sample_token(logits, options, &rng);
    if (std::find(options.stop_tokens.begin(), options.stop_tokens.end(),
                  next) != options.stop_tokens.end()) {
      result.stopped_by_token = true;
      result.stop_token = next;
      break;
    }
    result.tokens.push_back(next);
    if (static_cast<int64_t>(result.tokens.size()) >= options.max_tokens) {
      result.stopped_by_limit = true;
      break;
    }
    const int64_t next_position =
        static_cast<int64_t>(prompt.size()) +
        static_cast<int64_t>(result.tokens.size()) - 1;
    if (next_position >= config.max_seq_len) {
      result.stopped_by_context = true;
      break;
    }
    logits = runner->forward_token(next, next_position);
  }
  const std::chrono::steady_clock::time_point generate_end =
      std::chrono::steady_clock::now();
  result.generate_seconds =
      std::chrono::duration<double>(generate_end - generate_start).count();
  return result;
}

}  // namespace infer
}  // namespace llm
