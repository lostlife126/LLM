// GGUF: контейнер, блочные форматы ggml и чтение модели.
//
// Файл и блоки собираются здесь заново — по структурам ggml-common.h и по
// правилам размещения из ggml-quants.c, — а ожидаемые числа берутся из
// исходных целых, которые записал сборщик. Проверяется, что чтение обратно
// записи, а не что оно повторяет собственный код.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "core/random.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "ops/rope.h"
#include "serialize/checkpoint.h"
#include "serialize/ggml_quants.h"
#include "serialize/gguf.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"
#include "tokenizer/hf_tokenizer.h"

namespace {

using llm::serialize::GgufFile;
using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::testing::random_tensor;

typedef std::vector<uint8_t> Bytes;

void put32(Bytes* out, uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out->push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put64(Bytes* out, uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out->push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put16(Bytes* out, uint16_t v) {
  out->push_back(static_cast<uint8_t>(v));
  out->push_back(static_cast<uint8_t>(v >> 8));
}
void put_string(Bytes* out, const std::string& s) {
  put64(out, s.size());
  out->insert(out->end(), s.begin(), s.end());
}

// Половина для точно представимого нормального значения (любого знака).
uint16_t half_bits(float v) {
  const bool negative = v < 0.0f;
  int exponent = 0;
  float mantissa = std::frexp(std::fabs(v), &exponent);  // [0.5, 1)
  mantissa *= 2.0f;
  exponent -= 1;  // m в [1, 2)
  const float fraction = (mantissa - 1.0f) * 1024.0f;
  LLM_CHECK_MSG(
      fraction == std::floor(fraction) && exponent >= -14 && exponent <= 15,
      "значение " << v << " не представимо точно в половине");
  return static_cast<uint16_t>((negative ? 0x8000 : 0) |
                               ((exponent + 15) << 10) |
                               static_cast<int>(fraction));
}

const float kScales[] = {0.5f, 0.25f, 0.125f, 0.0625f, 1.0f, 0.75f, 1.5f, 2.0f};

float pick_scale(llm::Rng* rng) { return kScales[rng->index(8)]; }

// --- сборщик файла GGUF ---

struct Meta {
  std::string key;
  Bytes encoded;  // тип и значение
};

Meta meta_u32(const std::string& key, uint32_t v) {
  Meta m;
  m.key = key;
  put32(&m.encoded, 4);
  put32(&m.encoded, v);
  return m;
}
Meta meta_f32(const std::string& key, float v) {
  Meta m;
  m.key = key;
  put32(&m.encoded, 6);
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  put32(&m.encoded, bits);
  return m;
}
Meta meta_str(const std::string& key, const std::string& v) {
  Meta m;
  m.key = key;
  put32(&m.encoded, 8);
  put_string(&m.encoded, v);
  return m;
}
Meta meta_str_array(const std::string& key, const std::vector<std::string>& v) {
  Meta m;
  m.key = key;
  put32(&m.encoded, 9);
  put32(&m.encoded, 8);
  put64(&m.encoded, v.size());
  for (std::size_t i = 0; i < v.size(); ++i) put_string(&m.encoded, v[i]);
  return m;
}

Meta meta_bool(const std::string& key, bool v) {
  Meta m;
  m.key = key;
  put32(&m.encoded, 7);
  m.encoded.push_back(v ? 1 : 0);
  return m;
}
Meta meta_i32_array(const std::string& key, const std::vector<int32_t>& v) {
  Meta m;
  m.key = key;
  put32(&m.encoded, 9);
  put32(&m.encoded, 5);
  put64(&m.encoded, v.size());
  for (std::size_t i = 0; i < v.size(); ++i)
    put32(&m.encoded, static_cast<uint32_t>(v[i]));
  return m;
}

struct TensorSpec {
  std::string name;
  std::vector<int64_t> dims;  // порядок файла: быстрое измерение первым
  uint32_t type = 0;
  Bytes data;
};

void write_gguf(const std::string& path, const std::vector<Meta>& metadata,
                const std::vector<TensorSpec>& tensors, uint64_t alignment,
                uint32_t version = 3) {
  Bytes out;
  out.push_back('G');
  out.push_back('G');
  out.push_back('U');
  out.push_back('F');
  put32(&out, version);
  put64(&out, tensors.size());
  put64(&out, metadata.size());
  for (std::size_t i = 0; i < metadata.size(); ++i) {
    put_string(&out, metadata[i].key);
    out.insert(out.end(), metadata[i].encoded.begin(),
               metadata[i].encoded.end());
  }
  uint64_t cursor = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    put_string(&out, tensors[i].name);
    put32(&out, static_cast<uint32_t>(tensors[i].dims.size()));
    for (std::size_t d = 0; d < tensors[i].dims.size(); ++d) {
      put64(&out, static_cast<uint64_t>(tensors[i].dims[d]));
    }
    put32(&out, tensors[i].type);
    put64(&out, cursor);
    cursor += tensors[i].data.size();
    cursor += (alignment - cursor % alignment) % alignment;
  }
  while (out.size() % alignment != 0) out.push_back(0);
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    out.insert(out.end(), tensors[i].data.begin(), tensors[i].data.end());
    while (out.size() % alignment != 0) out.push_back(0);
  }
  std::ofstream file(path.c_str(), std::ios::binary);
  file.write(reinterpret_cast<const char*>(out.data()),
             static_cast<std::streamsize>(out.size()));
}

// --- кодировщики блоков: по исходным целым и параметрам ---
//
// Каждый возвращает байты блока и ожидаемые значения в порядке элементов.
// Размещение выписано по структурам ggml-common.h и по тому, откуда
// dequantize_row_* берёт каждый элемент, но в обратную сторону: «элемент e
// лежит там-то», а не «из такого-то места получается такой-то элемент».

struct Block {
  Bytes bytes;
  std::vector<float> expected;
};

int rnd(llm::Rng* r, int n) { return static_cast<int>(r->index(n)); }

Block enc_q4_0(llm::Rng* r) {
  Block b;
  const float d = pick_scale(r);
  int q[32];
  for (int i = 0; i < 32; ++i) q[i] = rnd(r, 16);
  put16(&b.bytes, half_bits(d));
  for (int j = 0; j < 16; ++j) {
    b.bytes.push_back(static_cast<uint8_t>(q[j] | (q[j + 16] << 4)));
  }
  for (int i = 0; i < 32; ++i)
    b.expected.push_back(static_cast<float>(q[i] - 8) * d);
  return b;
}

Block enc_q4_1(llm::Rng* r) {
  Block b;
  const float d = pick_scale(r);
  const float m = (r->index(2) ? 1.0f : -1.0f) * pick_scale(r);
  int q[32];
  for (int i = 0; i < 32; ++i) q[i] = rnd(r, 16);
  put16(&b.bytes, half_bits(d));
  put16(&b.bytes, half_bits(m));
  for (int j = 0; j < 16; ++j) {
    b.bytes.push_back(static_cast<uint8_t>(q[j] | (q[j + 16] << 4)));
  }
  for (int i = 0; i < 32; ++i)
    b.expected.push_back(static_cast<float>(q[i]) * d + m);
  return b;
}

Block enc_q5(llm::Rng* r, bool with_min) {
  Block b;
  const float d = pick_scale(r);
  const float m = (r->index(2) ? 1.0f : -1.0f) * pick_scale(r);
  int q[32];
  for (int i = 0; i < 32; ++i) q[i] = rnd(r, 32);
  put16(&b.bytes, half_bits(d));
  if (with_min) put16(&b.bytes, half_bits(m));
  uint32_t qh = 0;
  for (int i = 0; i < 32; ++i) qh |= static_cast<uint32_t>(q[i] >> 4) << i;
  put32(&b.bytes, qh);
  for (int j = 0; j < 16; ++j) {
    b.bytes.push_back(
        static_cast<uint8_t>((q[j] & 15) | ((q[j + 16] & 15) << 4)));
  }
  for (int i = 0; i < 32; ++i) {
    b.expected.push_back(with_min ? static_cast<float>(q[i]) * d + m
                                  : static_cast<float>(q[i] - 16) * d);
  }
  return b;
}

Block enc_q8_0(llm::Rng* r) {
  Block b;
  const float d = pick_scale(r);
  put16(&b.bytes, half_bits(d));
  for (int i = 0; i < 32; ++i) {
    const int q = rnd(r, 256) - 128;
    b.bytes.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
    b.expected.push_back(static_cast<float>(q) * d);
  }
  return b;
}

// Общая геометрия Q2_K и Q3_K: элемент e лежит в байте qs[(e/128)*32 + e%32]
// на сдвиге 2 * ((e % 128) / 32), а подблок масштаба — e / 16.
Block enc_q2_k(llm::Rng* r) {
  Block b;
  const float d = pick_scale(r);
  const float dmin = pick_scale(r);
  int sc[16];
  int mn[16];
  for (int s = 0; s < 16; ++s) {
    sc[s] = rnd(r, 16);
    mn[s] = rnd(r, 16);
  }
  int q[256];
  Bytes qs(64, 0);
  for (int e = 0; e < 256; ++e) {
    q[e] = rnd(r, 4);
    qs[(e / 128) * 32 + e % 32] |=
        static_cast<uint8_t>(q[e] << (2 * ((e % 128) / 32)));
  }
  for (int s = 0; s < 16; ++s)
    b.bytes.push_back(static_cast<uint8_t>(sc[s] | (mn[s] << 4)));
  b.bytes.insert(b.bytes.end(), qs.begin(), qs.end());
  put16(&b.bytes, half_bits(d));
  put16(&b.bytes, half_bits(dmin));
  for (int e = 0; e < 256; ++e) {
    const float dl = d * static_cast<float>(sc[e / 16]);
    const float ml = dmin * static_cast<float>(mn[e / 16]);
    b.expected.push_back(dl * static_cast<float>(q[e]) - ml);
  }
  return b;
}

Block enc_q3_k(llm::Rng* r) {
  Block b;
  const float d = pick_scale(r);
  int s[16];
  for (int i = 0; i < 16; ++i) s[i] = rnd(r, 64);
  int q[256];
  Bytes hmask(32, 0);
  Bytes qs(64, 0);
  for (int e = 0; e < 256; ++e) {
    q[e] = rnd(r, 8) - 4;  // -4..3
    qs[(e / 128) * 32 + e % 32] |=
        static_cast<uint8_t>((q[e] & 3) << (2 * ((e % 128) / 32)));
    if (q[e] >= 0) {
      hmask[e % 32] |=
          static_cast<uint8_t>(1 << ((e / 128) * 4 + (e % 128) / 32));
    }
  }
  // Двенадцать байт шестибитных масштабов: младшие четыре бита в двух
  // четвёрках, старшие два — в третьей (разбор — по тексту
  // dequantize_row_q3_K).
  uint8_t raw[12];
  for (int i = 0; i < 4; ++i) {
    raw[i] = static_cast<uint8_t>((s[i] & 0xF) | ((s[i + 8] & 0xF) << 4));
    raw[4 + i] =
        static_cast<uint8_t>((s[4 + i] & 0xF) | ((s[12 + i] & 0xF) << 4));
    raw[8 + i] =
        static_cast<uint8_t>((s[i] >> 4) | ((s[4 + i] >> 4) << 2) |
                             ((s[8 + i] >> 4) << 4) | ((s[12 + i] >> 4) << 6));
  }
  b.bytes.insert(b.bytes.end(), hmask.begin(), hmask.end());
  b.bytes.insert(b.bytes.end(), qs.begin(), qs.end());
  b.bytes.insert(b.bytes.end(), raw, raw + 12);
  put16(&b.bytes, half_bits(d));
  for (int e = 0; e < 256; ++e) {
    const float dl = d * static_cast<float>(s[e / 16] - 32);
    b.expected.push_back(dl * static_cast<float>(q[e]));
  }
  return b;
}

// Двенадцать байт шестибитных масштабов и минимумов Q4_K/Q5_K.
void pack_scale_min(const int* sc, const int* mn, uint8_t* out) {
  for (int j = 0; j < 4; ++j) {
    out[j] = static_cast<uint8_t>(sc[j] | ((sc[j + 4] >> 4) << 6));
    out[j + 4] = static_cast<uint8_t>(mn[j] | ((mn[j + 4] >> 4) << 6));
  }
  for (int j = 4; j < 8; ++j) {
    out[j + 4] = static_cast<uint8_t>((sc[j] & 0xF) | ((mn[j] & 0xF) << 4));
  }
}

Block enc_q45_k(llm::Rng* r, bool five) {
  Block b;
  const float d = pick_scale(r);
  const float dmin = pick_scale(r);
  int sc[8];
  int mn[8];
  for (int s = 0; s < 8; ++s) {
    sc[s] = rnd(r, 64);
    mn[s] = rnd(r, 64);
  }
  int q[256];
  Bytes qs(128, 0);
  Bytes qh(32, 0);
  for (int e = 0; e < 256; ++e) {
    q[e] = rnd(r, five ? 32 : 16);
    const int chunk = e / 64;
    const int l = e % 32;
    const bool high_half = (e % 64) >= 32;
    qs[32 * chunk + l] |=
        static_cast<uint8_t>((q[e] & 15) << (high_half ? 4 : 0));
    if (five && (q[e] >> 4)) {
      qh[l] |= static_cast<uint8_t>(1 << (2 * chunk + (high_half ? 1 : 0)));
    }
  }
  put16(&b.bytes, half_bits(d));
  put16(&b.bytes, half_bits(dmin));
  uint8_t packed[12];
  pack_scale_min(sc, mn, packed);
  b.bytes.insert(b.bytes.end(), packed, packed + 12);
  if (five) b.bytes.insert(b.bytes.end(), qh.begin(), qh.end());
  b.bytes.insert(b.bytes.end(), qs.begin(), qs.end());
  for (int e = 0; e < 256; ++e) {
    const float d1 = d * static_cast<float>(sc[e / 32]);
    const float m1 = dmin * static_cast<float>(mn[e / 32]);
    b.expected.push_back(d1 * static_cast<float>(q[e]) - m1);
  }
  return b;
}

Block enc_q6_k(llm::Rng* r) {
  Block b;
  const float d = pick_scale(r);
  int sc[16];
  for (int i = 0; i < 16; ++i) sc[i] = rnd(r, 41) - 20;
  int q[256];
  Bytes ql(128, 0);
  Bytes qh(64, 0);
  for (int e = 0; e < 256; ++e) {
    q[e] = rnd(r, 64) - 32;
    const int v = q[e] + 32;
    const int n = e / 128;
    const int g = (e % 128) / 32;
    const int l = e % 32;
    ql[n * 64 + (g % 2) * 32 + l] |=
        static_cast<uint8_t>((v & 15) << (g >= 2 ? 4 : 0));
    qh[n * 32 + l] |= static_cast<uint8_t>((v >> 4) << (2 * g));
  }
  b.bytes.insert(b.bytes.end(), ql.begin(), ql.end());
  b.bytes.insert(b.bytes.end(), qh.begin(), qh.end());
  for (int i = 0; i < 16; ++i)
    b.bytes.push_back(static_cast<uint8_t>(static_cast<int8_t>(sc[i])));
  put16(&b.bytes, half_bits(d));
  for (int e = 0; e < 256; ++e) {
    const int n = e / 128;
    const int g = (e % 128) / 32;
    const int l = e % 32;
    b.expected.push_back(d * static_cast<float>(sc[n * 8 + l / 16 + 2 * g]) *
                         static_cast<float>(q[e]));
  }
  return b;
}

Block encode(uint32_t type, llm::Rng* r) {
  switch (type) {
    case 2:
      return enc_q4_0(r);
    case 3:
      return enc_q4_1(r);
    case 6:
      return enc_q5(r, false);
    case 7:
      return enc_q5(r, true);
    case 8:
      return enc_q8_0(r);
    case 10:
      return enc_q2_k(r);
    case 11:
      return enc_q3_k(r);
    case 12:
      return enc_q45_k(r, false);
    case 13:
      return enc_q45_k(r, true);
    case 14:
      return enc_q6_k(r);
  }
  LLM_CHECK_MSG(false, "нет кодировщика для типа " << type);
  return Block();
}

}  // namespace

LLM_TEST(Gguf, EveryBlockFormatIsTheInverseOfItsEncoder) {
  const uint32_t types[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14};
  for (std::size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
    llm::Rng rng(900 + types[t]);
    Bytes data;
    std::vector<float> expected;
    for (int block = 0; block < 4; ++block) {
      const Block b = encode(types[t], &rng);
      data.insert(data.end(), b.bytes.begin(), b.bytes.end());
      expected.insert(expected.end(), b.expected.begin(), b.expected.end());
    }
    const llm::serialize::GgmlType type =
        static_cast<llm::serialize::GgmlType>(types[t]);
    LLM_CHECK_EQ(static_cast<int64_t>(data.size()),
                 llm::serialize::ggml_row_bytes(
                     type, static_cast<int64_t>(expected.size())));
    std::vector<float> got(expected.size(), 12345.0f);
    llm::serialize::ggml_dequantize(
        type, data.data(), static_cast<int64_t>(expected.size()), got.data());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      LLM_CHECK_MSG(got[i] == expected[i],
                    llm::serialize::ggml_type_name(types[t])
                        << ", элемент " << i << ": " << got[i] << " против "
                        << expected[i]);
    }
  }
}

LLM_TEST(Gguf, TypeTableCoversSupportedTypesAndRefusesTheRest) {
  using llm::serialize::ggml_type_supported;
  for (uint32_t t :
       {0u, 1u, 2u, 3u, 6u, 7u, 8u, 10u, 11u, 12u, 13u, 14u, 30u}) {
    LLM_CHECK_MSG(ggml_type_supported(t), "тип " << t);
  }
  for (uint32_t t : {4u, 5u, 9u, 15u, 16u, 20u, 23u, 31u, 34u, 39u, 99u}) {
    LLM_CHECK_MSG(!ggml_type_supported(t), "тип " << t);
  }
  LLM_CHECK(llm::serialize::ggml_type_name(12) == "Q4_K");
  LLM_CHECK(llm::serialize::ggml_type_name(16) == "IQ2_XXS");
  using llm::serialize::GgmlType;
  // Размеры блоков по GGML_QUANT_SIZES.
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ4_0),
               static_cast<int64_t>(18));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ4_1),
               static_cast<int64_t>(20));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ5_0),
               static_cast<int64_t>(22));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ5_1),
               static_cast<int64_t>(24));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ8_0),
               static_cast<int64_t>(34));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ2K),
               static_cast<int64_t>(84));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ3K),
               static_cast<int64_t>(110));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ4K),
               static_cast<int64_t>(144));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ5K),
               static_cast<int64_t>(176));
  LLM_CHECK_EQ(llm::serialize::ggml_block_bytes(GgmlType::kQ6K),
               static_cast<int64_t>(210));
  LLM_EXPECT_THROWS(llm::serialize::ggml_row_bytes(GgmlType::kQ4_0, 33));
}

namespace {

Meta meta_raw(const std::string& key, uint32_t type, uint64_t value,
              int width) {
  Meta m;
  m.key = key;
  put32(&m.encoded, type);
  for (int i = 0; i < width; ++i) {
    m.encoded.push_back(static_cast<uint8_t>(value >> (8 * i)));
  }
  return m;
}

Bytes float_bytes(const llm::Tensor& t) {
  const llm::Tensor dense = t.contiguous();
  Bytes out;
  for (int64_t i = 0; i < dense.numel(); ++i) {
    uint32_t bits;
    std::memcpy(&bits, &dense.data()[i], 4);
    put32(&out, bits);
  }
  return out;
}

// Матрица (выход, вход) в Q8_0: масштаб блока — ближайшая степень двойки не
// меньше max|w| / 127 (точно представима в половине), q = round(w / d).
// Возвращает байты и то, во что матрица развернётся.
Bytes q8_0_bytes(const llm::Tensor& matrix, llm::Tensor* dequantized) {
  const llm::Tensor w = matrix.contiguous();
  const int64_t rows = w.dim(0);
  const int64_t columns = w.dim(1);
  LLM_CHECK(columns % 32 == 0);
  *dequantized = llm::Tensor::zeros(w.shape());
  Bytes out;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < columns / 32; ++b) {
      float top = 0.0f;
      for (int i = 0; i < 32; ++i) {
        top = std::max(top, std::fabs(w(r, b * 32 + i)));
      }
      float d = 1.0f / 1024.0f;
      while (d * 127.0f < top) {
        d *= 2.0f;
      }
      put16(&out, half_bits(d));
      for (int i = 0; i < 32; ++i) {
        const int q = static_cast<int>(std::lround(w(r, b * 32 + i) / d));
        const int clamped = std::max(-127, std::min(127, q));
        out.push_back(static_cast<uint8_t>(static_cast<int8_t>(clamped)));
        (*dequantized)(r, b * 32 + i) = static_cast<float>(clamped) * d;
      }
    }
  }
  return out;
}

// permute() из conversion/llama.py: (n_head, 2, rows/n_head/2, ...) с обменом
// осей 1 и 2 — из половинок HuggingFace в чередующиеся пары.
llm::Tensor convert_permute(const llm::Tensor& weights, int64_t n_head) {
  const llm::Tensor w = weights.contiguous();
  const int64_t rows = w.dim(0);
  const int64_t columns = w.rank() == 2 ? w.dim(1) : 1;
  const int64_t half = rows / n_head / 2;
  llm::Tensor out = llm::Tensor::zeros(w.shape());
  for (int64_t h = 0; h < n_head; ++h) {
    for (int64_t a = 0; a < 2; ++a) {
      for (int64_t j = 0; j < half; ++j) {
        const int64_t from = (h * 2 + a) * half + j;
        const int64_t to = (h * half + j) * 2 + a;
        for (int64_t c = 0; c < columns; ++c) {
          if (w.rank() == 2) {
            out(to, c) = w(from, c);
          } else {
            out.data()[to] = w.data()[from];
          }
        }
      }
    }
  }
  return out;
}

struct ArchCase {
  std::string arch;
  std::string json;
  bool tied;
};

std::string hf_json(const std::string& model_type, bool tied,
                    const std::string& extra) {
  return std::string("{\"model_type\":\"") + model_type +
         "\",\"vocab_size\":16,\"hidden_size\":32,\"intermediate_size\":64,"
         "\"num_hidden_layers\":2,\"num_attention_heads\":4,"
         "\"num_key_value_heads\":2,\"head_dim\":8,\"rms_norm_eps\":1e-05,"
         "\"rope_theta\":10000.0,\"max_position_embeddings\":64,"
         "\"tie_word_embeddings\":" +
         (tied ? "true" : "false") + extra + "}";
}

// Имя HuggingFace -> имя GGUF (таблица записана здесь, по constants.py).
std::string gguf_name(const std::string& hf) {
  if (hf == "model.embed_tokens.weight") return "token_embd.weight";
  if (hf == "model.norm.weight") return "output_norm.weight";
  if (hf == "lm_head.weight") return "output.weight";
  const std::string head = "model.layers.";
  LLM_CHECK_MSG(hf.compare(0, head.size(), head) == 0, hf);
  const std::size_t dot = hf.find('.', head.size());
  const std::string layer = hf.substr(head.size(), dot - head.size());
  const std::string rest = hf.substr(dot + 1);
  struct P {
    const char* hf;
    const char* gg;
  };
  const P table[] = {{"input_layernorm", "attn_norm"},
                     {"self_attn.q_proj", "attn_q"},
                     {"self_attn.k_proj", "attn_k"},
                     {"self_attn.v_proj", "attn_v"},
                     {"self_attn.o_proj", "attn_output"},
                     {"self_attn.q_norm", "attn_q_norm"},
                     {"self_attn.k_norm", "attn_k_norm"},
                     {"post_attention_layernorm", "ffn_norm"},
                     {"mlp.gate_proj", "ffn_gate"},
                     {"mlp.up_proj", "ffn_up"},
                     {"mlp.down_proj", "ffn_down"}};
  for (std::size_t i = 0; i < sizeof(table) / sizeof(table[0]); ++i) {
    for (const char* suffix : {".weight", ".bias"}) {
      if (rest == std::string(table[i].hf) + suffix) {
        return "blk." + layer + "." + table[i].gg + suffix;
      }
    }
  }
  LLM_CHECK_MSG(false, "нет имени GGUF для " << hf);
  return "";
}

std::vector<Meta> model_metadata(const std::string& arch, const HfConfig& hf,
                                 bool with_key_length) {
  std::vector<Meta> meta;
  meta.push_back(meta_str("general.architecture", arch));
  meta.push_back(meta_u32(arch + ".context_length", 64));
  meta.push_back(meta_u32(arch + ".embedding_length", 32));
  meta.push_back(meta_u32(arch + ".block_count", 2));
  meta.push_back(meta_u32(arch + ".feed_forward_length", 64));
  meta.push_back(meta_u32(arch + ".attention.head_count", 4));
  meta.push_back(meta_u32(arch + ".attention.head_count_kv", 2));
  meta.push_back(meta_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f));
  meta.push_back(meta_f32(arch + ".rope.freq_base", 10000.0f));
  meta.push_back(meta_u32(arch + ".rope.dimension_count", 8));
  if (with_key_length) {
    meta.push_back(meta_u32(arch + ".attention.key_length", 8));
  }
  meta.push_back(meta_u32("tokenizer.ggml.bos_token_id", 1));
  meta.push_back(meta_u32("tokenizer.ggml.eos_token_id", 2));
  (void)hf;
  return meta;
}

}  // namespace

LLM_TEST(Gguf, ContainerReadsMetadataTypesAlignmentAndTensorShapes) {
  const std::string path = "/tmp/llm_gguf_container.gguf";
  std::vector<Meta> meta;
  meta.push_back(meta_raw("t.u8", 0, 200, 1));
  meta.push_back(meta_raw("t.i8", 1, 0xFE, 1));
  meta.push_back(meta_raw("t.u16", 2, 60000, 2));
  meta.push_back(meta_raw("t.i16", 3, 0xFFFF, 2));
  meta.push_back(meta_raw("t.u32", 4, 4000000000u, 4));
  meta.push_back(meta_raw("t.i32", 5, 0xFFFFFFFFu, 4));
  meta.push_back(meta_raw("t.u64", 10, 123456789012ull, 8));
  meta.push_back(meta_raw("t.i64", 11, ~0ull, 8));
  meta.push_back(meta_f32("t.f32", 0.5f));
  meta.push_back(meta_raw("t.f64", 12, 0x3FF8000000000000ull, 8));  // 1.5
  meta.push_back(meta_raw("t.bool", 7, 1, 1));
  meta.push_back(meta_str("t.text", "привет"));
  meta.push_back(meta_str_array("t.list", {"a", "bb", ""}));
  meta.push_back(meta_u32("general.alignment", 64));
  TensorSpec matrix;
  matrix.name = "m";
  matrix.dims = {3, 2};  // три столбца, две строки
  matrix.type = 0;
  matrix.data =
      float_bytes(llm::Tensor::zeros(llm::Shape({2, 3})).contiguous());
  {
    llm::Tensor values = llm::Tensor::zeros(llm::Shape({2, 3}));
    for (int64_t i = 0; i < 6; ++i)
      values.data()[i] = static_cast<float>(i + 1);
    matrix.data = float_bytes(values);
  }
  TensorSpec vector_tensor;
  vector_tensor.name = "v";
  vector_tensor.dims = {4};
  vector_tensor.type = 0;
  vector_tensor.data = float_bytes(random_tensor(llm::Shape({4}), 3));
  write_gguf(path, meta, {matrix, vector_tensor}, 64);

  const GgufFile file = GgufFile::load(path);
  LLM_CHECK_EQ(file.integer("t.u8"), static_cast<int64_t>(200));
  LLM_CHECK_EQ(file.integer("t.i8"), static_cast<int64_t>(-2));
  LLM_CHECK_EQ(file.integer("t.u16"), static_cast<int64_t>(60000));
  LLM_CHECK_EQ(file.integer("t.i16"), static_cast<int64_t>(-1));
  LLM_CHECK_EQ(file.integer("t.u32"), static_cast<int64_t>(4000000000ll));
  LLM_CHECK_EQ(file.integer("t.i32"), static_cast<int64_t>(-1));
  LLM_CHECK_EQ(file.integer("t.u64"), static_cast<int64_t>(123456789012ll));
  LLM_CHECK_EQ(file.integer("t.i64"), static_cast<int64_t>(-1));
  LLM_CHECK(file.number("t.f32") == 0.5);
  LLM_CHECK(file.number("t.f64") == 1.5);
  LLM_CHECK(file.value("t.bool").flag);
  LLM_CHECK(file.text("t.text") == "привет");
  LLM_CHECK_EQ(file.value("t.list").items.size(), static_cast<std::size_t>(3));
  LLM_CHECK(file.value("t.list").items[1].text == "bb");
  LLM_EXPECT_THROWS(file.integer("t.text"));
  LLM_EXPECT_THROWS(file.text("t.u8"));
  LLM_EXPECT_THROWS(file.value("нет"));
  // Матрица: файл хранит (столбцы, строки), читается как (строки, столбцы).
  const llm::Tensor m = file.read("m");
  LLM_CHECK(m.shape() == llm::Shape({2, 3}));
  LLM_CHECK(m(0, 0) == 1.0f && m(0, 2) == 3.0f && m(1, 0) == 4.0f &&
            m(1, 2) == 6.0f);
  LLM_CHECK(file.read("v").shape() == llm::Shape({4}));
  // Объявленные формы тензоров набора в виде HuggingFace совпадают с формой
  // прочитанного.
  const llm::Tensor row = file.read_rows("m", 1, 1);
  LLM_CHECK(row(0, 1) == 5.0f);
  LLM_EXPECT_THROWS(file.read_rows("m", 1, 2));
  LLM_EXPECT_THROWS(file.read("нет"));
  std::remove(path.c_str());
}

LLM_TEST(Gguf, ContainerRefusesBrokenFiles) {
  const std::string path = "/tmp/llm_gguf_bad.gguf";
  TensorSpec t;
  t.name = "x";
  t.dims = {2};
  t.type = 0;
  t.data = float_bytes(random_tensor(llm::Shape({2}), 4));
  // Версия: читаются 2 и 3.
  write_gguf(path, {meta_str("general.architecture", "llama")}, {t}, 32, 2);
  GgufFile::load(path);
  write_gguf(path, {meta_str("general.architecture", "llama")}, {t}, 32, 1);
  LLM_EXPECT_THROWS(GgufFile::load(path));
  write_gguf(path, {meta_str("general.architecture", "llama")}, {t}, 32, 3);
  GgufFile::load(path);
  // Дубль ключа.
  write_gguf(path, {meta_u32("a", 1), meta_u32("a", 2)}, {t}, 32);
  LLM_EXPECT_THROWS(GgufFile::load(path));
  // Дубль тензора.
  write_gguf(path, {}, {t, t}, 32);
  LLM_EXPECT_THROWS(GgufFile::load(path));
  // Выравнивание не степень двойки.
  write_gguf(path, {meta_u32("general.alignment", 24)}, {t}, 32);
  LLM_EXPECT_THROWS(GgufFile::load(path));
  // Данные тензора за концом файла: обрезка хвоста.
  // Логическое значение, не равное нулю и единице.
  {
    Meta bad = meta_raw("t.bool", 7, 2, 1);
    write_gguf(path, {bad}, {t}, 32);
    LLM_EXPECT_THROWS(GgufFile::load(path));
  }
  write_gguf(path, {}, {t}, 32);
  {
    std::ifstream in(path.c_str(), std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
    content.resize(content.size() - 30);
    std::ofstream out(path.c_str(), std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
  }
  LLM_EXPECT_THROWS(GgufFile::load(path));
  // Не GGUF.
  {
    std::ofstream out(path.c_str(), std::ios::binary);
    out << "GGML\x03\x00\x00\x00 ничего";
  }
  LLM_EXPECT_THROWS(GgufFile::load(path));
  LLM_EXPECT_THROWS(GgufFile::load("/tmp/llm_gguf_нет_такого.gguf"));
  std::remove(path.c_str());
}

LLM_TEST(Gguf, QuantizedMatrixRowsMatchWholeReadAndUnsupportedTypesAreRefused) {
  const std::string path = "/tmp/llm_gguf_rows.gguf";
  const llm::Tensor source = random_tensor(llm::Shape({5, 64}), 8, -3.0f, 3.0f);
  llm::Tensor dequantized;
  TensorSpec q8;
  q8.name = "q";
  q8.dims = {64, 5};
  q8.type = 8;
  q8.data = q8_0_bytes(source, &dequantized);
  TensorSpec iq;
  iq.name = "iq";
  iq.dims = {256, 1};
  iq.type = 16;  // IQ2_XXS: блок 66 байт, мы такого не читаем
  iq.data = Bytes(66, 0);
  write_gguf(path, {}, {q8, iq}, 32);
  const GgufFile file = GgufFile::load(path);
  const llm::Tensor whole = file.read("q");
  for (int64_t i = 0; i < whole.numel(); ++i) {
    LLM_CHECK(whole.contiguous().data()[i] ==
              dequantized.contiguous().data()[i]);
  }
  const llm::Tensor part = file.read_rows("q", 2, 2);
  for (int64_t r = 0; r < 2; ++r) {
    for (int64_t c = 0; c < 64; ++c) {
      LLM_CHECK(part(r, c) == dequantized(2 + r, c));
    }
  }
  LLM_EXPECT_THROWS(file.read("iq"));
  // Число значений не кратно блоку — отказ и у самого разворачивания.
  {
    std::vector<float> out(40, 0.0f);
    const Bytes block(18 * 2, 0);
    LLM_EXPECT_THROWS(llm::serialize::ggml_dequantize(
        llm::serialize::GgmlType::kQ4_0, block.data(), 33, out.data()));
  }
  std::remove(path.c_str());
}

namespace {

struct Built {
  llm::nn::Model* source;
};

// Файл GGUF из HF-тензоров модели; quantize выбирает, какие матрицы идут в
// Q8_0 (и подменяются в близнеце на развёрнутые значения).
void build_gguf_from(const std::string& arch,
                     const std::vector<NamedTensor>& hf_tensors,
                     bool quantize_matrices, const std::string& path,
                     uint64_t alignment, std::vector<NamedTensor>* twin,
                     const std::vector<Meta>& meta,
                     const std::vector<TensorSpec>& extra = {}) {
  std::vector<TensorSpec> specs;
  for (std::size_t i = 0; i < hf_tensors.size(); ++i) {
    const NamedTensor& t = hf_tensors[i];
    NamedTensor twin_tensor = t;
    llm::Tensor value = t.value.contiguous();
    const bool is_q = t.name.find(".q_proj.") != std::string::npos;
    const bool is_k = t.name.find(".k_proj.") != std::string::npos;
    if (arch == "llama" && (is_q || is_k)) {
      // Файл хранит то, что получилось после permute() конвертера.
      value = convert_permute(value, is_q ? 4 : 2);
    }
    TensorSpec spec;
    spec.name = gguf_name(t.name);
    for (int axis = value.rank() - 1; axis >= 0; --axis) {
      spec.dims.push_back(value.dim(axis));
    }
    const bool matrix = value.rank() == 2 && value.dim(1) % 32 == 0 &&
                        t.name.find("embed") == std::string::npos;
    if (quantize_matrices && matrix) {
      llm::Tensor dequantized;
      spec.type = 8;
      spec.data = q8_0_bytes(value, &dequantized);
      // Близнец хранит развёрнутое в раскладке HuggingFace: развёрнутое
      // зеркалит записанное, а записанное — после permute(), поэтому для q и k
      // у llama близнец строится из развёрнутого обратной перестановкой.
      if (arch == "llama" && (is_q || is_k)) {
        // обратная перестановка: найти исходный порядок строк
        llm::Tensor restored = llm::Tensor::zeros(dequantized.shape());
        const int64_t n_head = is_q ? 4 : 2;
        const int64_t half = dequantized.dim(0) / n_head / 2;
        for (int64_t h = 0; h < n_head; ++h) {
          for (int64_t a = 0; a < 2; ++a) {
            for (int64_t j = 0; j < half; ++j) {
              const int64_t from = (h * 2 + a) * half + j;
              const int64_t to = (h * half + j) * 2 + a;
              for (int64_t c = 0; c < dequantized.dim(1); ++c) {
                restored(from, c) = dequantized(to, c);
              }
            }
          }
        }
        twin_tensor.value = restored;
      } else {
        twin_tensor.value = dequantized;
      }
    } else {
      spec.type = 0;
      spec.data = float_bytes(value);
    }
    specs.push_back(spec);
    twin->push_back(twin_tensor);
  }
  std::vector<Meta> all = meta;
  if (alignment != 32) {
    // Писатель обязан записать нестандартное выравнивание: читатель берёт
    // тридцать два, если ключа нет.
    all.push_back(
        meta_u32("general.alignment", static_cast<uint32_t>(alignment)));
  }
  specs.insert(specs.end(), extra.begin(), extra.end());
  write_gguf(path, all, specs, alignment);
}

}  // namespace

LLM_TEST(Gguf, FileReadsAsTheSameModelForEveryArchitecture) {
  struct Case {
    const char* arch;
    bool tied;
    bool key_length;
    const char* extra;
  };
  const Case cases[] = {{"llama", false, false, ""},
                        {"qwen2", true, false, ""},
                        {"qwen3", false, true, ""}};
  for (std::size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    const std::string arch = cases[c].arch;
    const HfConfig hf = llm::serialize::parse_hf_config(
        hf_json(arch, cases[c].tied, cases[c].extra), "hf", 64);
    llm::nn::Model source(hf.model, 7777 + c);
    std::vector<llm::nn::NamedParameter> weights = source.parameters();
    for (std::size_t i = 0; i < weights.size(); ++i) {
      llm::Tensor& t = weights[i].value->value();
      if (weights[i].name.find("norm") != std::string::npos) {
        continue;
      }
      const llm::Tensor values = random_tensor(t.shape(), 300 + i);
      for (int64_t k = 0; k < t.numel(); ++k)
        t.data()[k] = values.data()[k] * 0.9f;
    }
    const std::vector<NamedTensor> plain =
        llm::serialize::export_hf_weights(&source);
    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6};
    const llm::Tensor want = source.forward(ids, 1, 9).value().contiguous();

    for (int variant = 0; variant < 2; ++variant) {
      const std::string path = "/tmp/llm_gguf_model.gguf";
      std::vector<NamedTensor> twin;
      build_gguf_from(arch, plain, variant == 1, path, variant == 1 ? 64 : 32,
                      &twin, model_metadata(arch, hf, cases[c].key_length));
      const GgufFile file = GgufFile::load(path);
      const HfConfig config = llm::serialize::read_gguf_config(file, 64);
      // Описание из метаданных — то же, что из config.json (с точностью до
      // поля architecture).
      LLM_CHECK_MSG(config.model == hf.model, arch << ": описания различаются: "
                                                   << config.model.to_string()
                                                   << " и "
                                                   << hf.model.to_string());
      LLM_CHECK_EQ(config.tie_embeddings, cases[c].tied);
      LLM_CHECK_EQ(config.bos_token_id, static_cast<int64_t>(1));
      LLM_CHECK_EQ(config.eos_token_id, static_cast<int64_t>(2));
      llm::nn::Model restored(config.model, 1);
      const llm::serialize::SafeTensors view =
          llm::serialize::gguf_tensors(file, config);
      // Формы, под которыми набор показывает тензоры, — формы HuggingFace.
      for (std::size_t i = 0; i < plain.size(); ++i) {
        bool found = false;
        for (std::size_t k = 0; k < view.entries().size(); ++k) {
          if (view.entries()[k].name == plain[i].name) {
            found = true;
            std::vector<int64_t> want_shape;
            for (int axis = 0; axis < plain[i].value.rank(); ++axis) {
              want_shape.push_back(plain[i].value.dim(axis));
            }
            LLM_CHECK_MSG(view.entries()[k].shape == want_shape,
                          arch << ": форма " << plain[i].name);
          }
        }
        LLM_CHECK_MSG(found, arch << ": нет тензора " << plain[i].name);
      }
      const llm::serialize::HfImportReport report =
          llm::serialize::import_hf_weights(view, config, &restored);
      LLM_CHECK_MSG(report.unused.empty(),
                    arch << ": не прочитано " << report.unused.size() << ": "
                         << (report.unused.empty() ? "" : report.unused[0]));
      const llm::Tensor got = restored.forward(ids, 1, 9).value().contiguous();
      if (variant == 0) {
        for (int64_t i = 0; i < want.numel(); ++i) {
          LLM_CHECK_MSG(got.data()[i] == want.data()[i],
                        arch << ", F32, логит " << i);
        }
      } else {
        // Близнец: тот же HF-файл с развёрнутыми значениями Q8_0, прочитанный
        // обычным путём.
        const std::string twin_path = "/tmp/llm_gguf_twin.safetensors";
        llm::serialize::write_safetensors(twin_path, twin);
        const llm::serialize::SafeTensors twin_file =
            llm::serialize::SafeTensors::load(twin_path);
        llm::nn::Model reference(hf.model, 2);
        llm::serialize::import_hf_weights(twin_file, hf, &reference);
        const llm::Tensor ref =
            reference.forward(ids, 1, 9).value().contiguous();
        bool differs = false;
        for (int64_t i = 0; i < ref.numel(); ++i) {
          LLM_CHECK_MSG(got.data()[i] == ref.data()[i],
                        arch << ", Q8_0, логит " << i);
          differs = differs || got.data()[i] != want.data()[i];
        }
        LLM_CHECK_MSG(differs, "Q8_0 не отличается от исходной модели");
        std::remove(twin_path.c_str());
      }
      std::remove(path.c_str());
    }
  }
}

LLM_TEST(Gguf, ConfigRefusesWhatItCannotRead) {
  const std::string path = "/tmp/llm_gguf_cfg.gguf";
  const HfConfig hf =
      llm::serialize::parse_hf_config(hf_json("llama", false, ""), "hf", 64);
  TensorSpec embedding;
  embedding.name = "token_embd.weight";
  embedding.dims = {32, 16};
  embedding.type = 0;
  embedding.data = float_bytes(llm::Tensor::zeros(llm::Shape({16, 32})));
  const auto load = [&](std::vector<Meta> meta,
                        std::vector<TensorSpec> tensors = {}) {
    if (tensors.empty()) {
      tensors.push_back(embedding);
    }
    write_gguf(path, meta, tensors, 32);
    return llm::serialize::read_gguf_config(GgufFile::load(path), 64);
  };
  // Исходный набор читается.
  load(model_metadata("llama", hf, false));
  const auto with = [&](const Meta& extra, const std::string& arch = "llama") {
    std::vector<Meta> meta = model_metadata(arch, hf, false);
    meta.push_back(extra);
    return meta;
  };
  LLM_EXPECT_THROWS(load(model_metadata("gpt2", hf, false)));
  LLM_EXPECT_THROWS(load(with(meta_u32("llama.expert_count", 8))));
  LLM_EXPECT_THROWS(
      load(with(meta_u32("llama.attention.sliding_window", 4096))));
  LLM_EXPECT_THROWS(load(with(meta_u32("split.count", 2))));
  LLM_EXPECT_THROWS(load(with(meta_str("llama.rope.scaling.type", "yarn"))));
  // Линейное растяжение читается.
  {
    std::vector<Meta> meta = model_metadata("llama", hf, false);
    meta.push_back(meta_str("llama.rope.scaling.type", "linear"));
    meta.push_back(meta_f32("llama.rope.scaling.factor", 4.0f));
    const HfConfig scaled = load(meta);
    LLM_CHECK(scaled.model.rope_scaling_factor == 4.0f);
    LLM_CHECK(scaled.model.rope_scaling == llm::ops::RopeScaling::kLinear);
  }
  // Готовые множители частот (llama3): таблица читается в конфигурацию, а при
  // ошибках в ней — отказ.
  const auto table = [&](std::vector<float> values, int dims = 1) {
    TensorSpec spec;
    spec.name = "rope_freqs.weight";
    spec.dims = {static_cast<int64_t>(values.size())};
    if (dims == 2) {
      spec.dims = {static_cast<int64_t>(values.size()), 1};
    }
    spec.type = 0;
    llm::Tensor tensor =
        llm::Tensor::zeros(llm::Shape({static_cast<int64_t>(values.size())}));
    for (std::size_t i = 0; i < values.size(); ++i) {
      tensor.data()[i] = values[i];
    }
    spec.data = float_bytes(tensor);
    return spec;
  };
  {
    const HfConfig with_table = load(model_metadata("llama", hf, false),
                                     {embedding, table({1.f, 2.f, 4.f, 8.f})});
    LLM_CHECK(with_table.model.rope_scaling == llm::ops::RopeScaling::kFactors);
    LLM_CHECK_EQ(with_table.model.rope_divisors.size(),
                 static_cast<std::size_t>(4));
    LLM_CHECK(with_table.model.rope_divisors[3] == 8.0);
    // Лишние значения в конце (ggml требует не меньше n_dims / 2)
    // отбрасываются.
    LLM_CHECK_EQ(load(model_metadata("llama", hf, false),
                      {embedding, table({1.f, 2.f, 4.f, 8.f, 9.f, 9.f})})
                     .model.rope_divisors.size(),
                 static_cast<std::size_t>(4));
  }
  LLM_EXPECT_THROWS(load(model_metadata("llama", hf, false),
                         {embedding, table({1.f, 2.f, 4.f})}));  // мало
  LLM_EXPECT_THROWS(load(model_metadata("llama", hf, false),
                         {embedding, table({1.f, 0.f, 4.f, 8.f})}));
  LLM_EXPECT_THROWS(load(model_metadata("llama", hf, false),
                         {embedding, table({1.f, -2.f, 4.f, 8.f})}));
  LLM_EXPECT_THROWS(load(model_metadata("llama", hf, false),
                         {embedding, table({1.f, 2.f, 4.f, 8.f}, 2)}));
  {
    // Вместе с растяжением таблица не читается.
    std::vector<Meta> meta = model_metadata("llama", hf, false);
    meta.push_back(meta_str("llama.rope.scaling.type", "linear"));
    meta.push_back(meta_f32("llama.rope.scaling.factor", 2.0f));
    LLM_EXPECT_THROWS(load(meta, {embedding, table({1.f, 2.f, 4.f, 8.f})}));
  }
  // Нет матрицы эмбеддингов.
  TensorSpec other;
  other.name = "x";
  other.dims = {2};
  other.type = 0;
  other.data = float_bytes(llm::Tensor::zeros(llm::Shape({2})));
  LLM_EXPECT_THROWS(load(model_metadata("llama", hf, false), {other}));
  // Поворот части головы у llama: перестановка конвертера идёт по всей голове.
  {
    std::vector<Meta> meta = model_metadata("llama", hf, false);
    for (std::size_t i = 0; i < meta.size(); ++i) {
      if (meta[i].key == "llama.rope.dimension_count") {
        meta[i] = meta_u32("llama.rope.dimension_count", 4);
      }
    }
    LLM_EXPECT_THROWS(load(meta));
  }
  // Ширина эмбеддинга не равна embedding_length.
  {
    TensorSpec wrong = embedding;
    wrong.dims = {16, 16};
    wrong.data = float_bytes(llm::Tensor::zeros(llm::Shape({16, 16})));
    LLM_EXPECT_THROWS(load(model_metadata("llama", hf, false), {wrong}));
  }
  std::remove(path.c_str());
}

namespace {

// rope_freqs по conversion/llama.py (generate_extra_tensors), написано здесь
// заново: множитель на пару — единица у быстрых пар, factor у медленных и
// плавный переход между ними по длине волны.
std::vector<float> converter_rope_factors(double base, int64_t dim,
                                          double factor, double low_factor,
                                          double high_factor, double old_ctx) {
  std::vector<float> out;
  const double pi = 3.14159265358979323846;
  const double low_wavelen = old_ctx / low_factor;
  const double high_wavelen = old_ctx / high_factor;
  for (int64_t i = 0; i < dim / 2; ++i) {
    const double freq = 1.0 / std::pow(base, static_cast<double>(2 * i) /
                                                 static_cast<double>(dim));
    const double wavelen = 2.0 * pi / freq;
    if (wavelen < high_wavelen) {
      out.push_back(1.0f);
    } else if (wavelen > low_wavelen) {
      out.push_back(static_cast<float>(factor));
    } else {
      const double smooth =
          (old_ctx / wavelen - low_factor) / (high_factor - low_factor);
      out.push_back(
          static_cast<float>(1.0 / ((1.0 - smooth) / factor + smooth)));
    }
  }
  return out;
}

}  // namespace

LLM_TEST(Gguf, Llama31RopeFactorsGiveTheSameFrequenciesAsLlama3Scaling) {
  // Окно 64 выбрано так, чтобы у четырёх пар головы были все три области
  // llama3: быстрая (множитель 1), переходная и медленные (множитель factor).
  const std::string rope =
      ",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,"
      "\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,"
      "\"original_max_position_embeddings\":64}";
  const HfConfig hf =
      llm::serialize::parse_hf_config(hf_json("llama", false, rope), "hf", 64);
  LLM_CHECK(hf.model.rope_scaling == llm::ops::RopeScaling::kLlama3);
  const HfConfig plain_hf =
      llm::serialize::parse_hf_config(hf_json("llama", false, ""), "hf", 64);

  const std::vector<float> factors =
      converter_rope_factors(10000.0, 8, 8.0, 1.0, 4.0, 64.0);
  LLM_CHECK(factors[0] == 1.0f && factors[3] == 8.0f);
  LLM_CHECK(factors[1] > 1.0f && factors[1] < 8.0f);  // переходная область
  TensorSpec spec;
  spec.name = "rope_freqs.weight";
  spec.dims = {4};
  spec.type = 0;
  {
    llm::Tensor tensor = llm::Tensor::zeros(llm::Shape({4}));
    for (int i = 0; i < 4; ++i) tensor.data()[i] = factors[i];
    spec.data = float_bytes(tensor);
  }

  llm::nn::Model source(hf.model, 6161);
  std::vector<llm::nn::NamedParameter> weights = source.parameters();
  for (std::size_t i = 0; i < weights.size(); ++i) {
    llm::Tensor& w = weights[i].value->value();
    if (weights[i].name.find("norm") != std::string::npos) {
      continue;
    }
    const llm::Tensor values = random_tensor(w.shape(), 500 + i);
    for (int64_t k = 0; k < w.numel(); ++k)
      w.data()[k] = values.data()[k] * 1.5f;
  }
  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  std::vector<NamedTensor> twin;
  const std::string path = "/tmp/llm_gguf_llama31.gguf";
  build_gguf_from("llama", plain, false, path, 32, &twin,
                  model_metadata("llama", hf, false), {spec});
  const GgufFile file = GgufFile::load(path);
  const HfConfig config = llm::serialize::read_gguf_config(file, 64);
  LLM_CHECK(config.model.rope_scaling == llm::ops::RopeScaling::kFactors);

  // Частоты: таблица делителей против llama3-растяжения по параметрам.
  const std::vector<double> want = llm::ops::rope_frequencies(
      hf.model.rope_theta, hf.model.rotary_width(), hf.model.rope_stretch());
  const std::vector<double> got = llm::ops::rope_frequencies(
      config.model.rope_theta, config.model.rotary_width(),
      config.model.rope_stretch());
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    worst = std::max(worst, std::fabs(got[i] - want[i]) / want[i]);
  }
  std::fprintf(stderr, "  GGUF, rope_freqs против llama3: частоты %.3e\n",
               worst);
  // Допуск — по измерению (печатается выше): таблица хранится во float.
  LLM_CHECK_MSG(worst < 1.3e-8, "частоты расходятся на " << worst);

  // Модель из файла против модели из описания с llama3: логиты.
  llm::nn::Model restored(config.model, 1);
  const llm::serialize::SafeTensors view =
      llm::serialize::gguf_tensors(file, config);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(view, config, &restored);
  LLM_CHECK_MSG(
      report.unused.empty(),
      "не прочитано: " << (report.unused.empty() ? "" : report.unused[0]));
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6};
  const llm::Tensor a = source.forward(ids, 1, 9).value().contiguous();
  const llm::Tensor b = restored.forward(ids, 1, 9).value().contiguous();
  double gap = 0.0;
  double scale = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i) {
    gap = std::max(gap,
                   static_cast<double>(std::fabs(a.data()[i] - b.data()[i])));
    scale = std::max(scale, static_cast<double>(std::fabs(a.data()[i])));
  }
  std::fprintf(stderr, "  GGUF, Llama 3.1: логиты %.3e при размахе %.3f\n", gap,
               scale);
  LLM_CHECK_MSG(gap < 1e-6 * scale, "логиты расходятся на " << gap);

  // Без растяжения логиты другие: иначе проверка ничего не различала бы.
  llm::nn::Model unscaled(plain_hf.model, 3);
  std::vector<llm::nn::NamedParameter> up = unscaled.parameters();
  std::vector<llm::nn::NamedParameter> sp = source.parameters();
  for (std::size_t i = 0; i < up.size(); ++i) {
    up[i].value->value() = sp[i].value->value();
  }
  const llm::Tensor c = unscaled.forward(ids, 1, 9).value().contiguous();
  double different = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i) {
    different = std::max(
        different, static_cast<double>(std::fabs(a.data()[i] - c.data()[i])));
  }
  LLM_CHECK_MSG(different > 100.0 * gap && different > 1e-4 * scale,
                "растяжение не меняет логиты: " << different);
  std::remove(path.c_str());
}

LLM_TEST(Gguf, RopeDivisorsAreValidatedSerializedAndNotWrittenToHfConfig) {
  llm::nn::ModelConfig config =
      llm::serialize::parse_hf_config(hf_json("llama", false, ""), "hf", 64)
          .model;
  config.rope_scaling = llm::ops::RopeScaling::kFactors;
  config.rope_divisors = {1.0, 1.5, 4.0, 8.0};
  config.validate();
  LLM_CHECK(config.to_string().find("rope=table4") != std::string::npos);
  llm::nn::ModelConfig other = config;
  LLM_CHECK(other == config);
  other.rope_divisors[2] = 5.0;
  LLM_CHECK(!(other == config));

  // Проверки конфигурации.
  const auto rejects = [&](llm::nn::ModelConfig c) {
    LLM_EXPECT_THROWS(c.validate());
  };
  other = config;
  other.rope_divisors.pop_back();
  rejects(other);
  other = config;
  other.rope_divisors[1] = 0.0;
  rejects(other);
  other = config;
  other.rope_divisors[1] = std::nan("");
  rejects(other);
  // Числа приёма рядом с таблицей: каждое из семи порознь.
  for (int field = 0; field < 7; ++field) {
    other = config;
    if (field == 0) other.rope_scaling_factor = 2.0f;
    if (field == 1) other.rope_original_max_position = 64;
    if (field == 2) other.rope_beta_fast = 32.0f;
    if (field == 3) other.rope_beta_slow = 1.0f;
    if (field == 4) other.rope_attention_factor = 1.5f;
    if (field == 5) other.rope_low_freq_factor = 1.0f;
    if (field == 6) other.rope_high_freq_factor = 4.0f;
    rejects(other);
  }
  other = config;
  other.rope_scaling = llm::ops::RopeScaling::kNone;  // таблица без приёма
  rejects(other);
  other = config;
  other.rope_scaling = llm::ops::RopeScaling::kLinear;
  other.rope_scaling_factor = 2.0f;  // делители при другом приёме
  rejects(other);

  // Частоты: простое деление частоты пары на делитель.
  const std::vector<double> plain =
      llm::ops::rope_frequencies(10000.0f, 8, llm::ops::RopeStretch());
  const std::vector<double> table =
      llm::ops::rope_frequencies(10000.0f, 8, config.rope_stretch());
  for (std::size_t i = 0; i < 4; ++i) {
    LLM_CHECK(table[i] == plain[i] / config.rope_divisors[i]);
  }
  LLM_CHECK(llm::ops::rope_magnitude(config.rope_stretch()) == 1.0f);

  // Чекпоинт хранит таблицу и возвращает ту же модель.
  llm::nn::Model model(config, 77);
  const std::string path = "/tmp/llm_rope_table.bin";
  llm::serialize::save_checkpoint(path, &model, 2);
  llm::nn::Model restored(config, 1);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &restored),
               static_cast<int64_t>(2));
  LLM_CHECK(restored.config() == config);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const llm::Tensor a = model.forward(ids, 1, 6).value().contiguous();
  const llm::Tensor b = restored.forward(ids, 1, 6).value().contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], "логит " << i);
  }
  std::remove(path.c_str());

  // В config.json HuggingFace таблицу записать нечем — ни в ветке Llama и Qwen,
  // ни в ветке Gemma.
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));
  llm::nn::ModelConfig gemma =
      llm::serialize::parse_hf_config(
          "{\"model_type\":\"gemma\",\"vocab_size\":16,\"hidden_size\":32,"
          "\"intermediate_size\":64,\"num_hidden_layers\":2,"
          "\"num_attention_heads\":4,\"num_key_value_heads\":2,"
          "\"head_dim\":8,\"rms_norm_eps\":1e-06,\"rope_theta\":10000.0}",
          "g", 64)
          .model;
  LLM_CHECK(!gemma.qk_norm);
  gemma.rope_scaling = llm::ops::RopeScaling::kFactors;
  gemma.rope_divisors = {1.0, 1.5, 4.0, 8.0};
  gemma.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(gemma));
  gemma.rope_scaling = llm::ops::RopeScaling::kNone;
  gemma.rope_divisors.clear();
  gemma.validate();
  LLM_CHECK(!llm::serialize::hf_config_json(gemma).empty());

  // Само ядро частот тоже сверяет таблицу.
  llm::ops::RopeStretch stretch;
  stretch.kind = llm::ops::RopeScaling::kFactors;
  stretch.divisors = {1.0, 2.0, 4.0};  // пар четыре
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 8, stretch));
  stretch.divisors = {1.0, 2.0, 0.0, 4.0};
  LLM_EXPECT_THROWS(llm::ops::rope_frequencies(10000.0f, 8, stretch));
  stretch.divisors = {1.0, 2.0, 3.0, 4.0};
  LLM_CHECK_EQ(llm::ops::rope_frequencies(10000.0f, 8, stretch).size(),
               static_cast<std::size_t>(4));
}

// ---------------------------------------------------------------------------
// Токенизатор из метаданных.
//
// Эталон — tokenizer.json, записанный в тесте руками в том виде, в каком его
// пишет HuggingFace (пары слияний массивами, предтокенизатор Sequence из Split
// и ByteLevel, шаблон TemplateProcessing), и разобранный штатным
// HfTokenizer::parse. Выражения предтокенизаторов выписаны здесь же дословно,
// а не берутся из pretokenizer_pattern.

std::string utf8_of(uint32_t code) {
  std::string out;
  if (code < 0x80) {
    out.push_back(static_cast<char>(code));
  } else {
    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  }
  return out;
}

// Байтовый алфавит GPT-2: печатные байты — сами себя, остальные — подряд с
// U+0100.
std::string byte_char(int byte) {
  const bool printable = (byte >= 33 && byte <= 126) ||
                         (byte >= 161 && byte <= 172) || (byte >= 174);
  if (printable) return utf8_of(static_cast<uint32_t>(byte));
  int shifted = 0;
  for (int b = 0; b < byte; ++b) {
    const bool p = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    if (!p) ++shifted;
  }
  return utf8_of(static_cast<uint32_t>(256 + shifted));
}

std::string json_quote(const std::string& text) {
  std::string out = "\"";
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '"' || text[i] == '\\') out.push_back('\\');
    if (static_cast<unsigned char>(text[i]) < 0x20) {
      // Управляющий символ — \u00XX (в тесте их только два: табуляция и
      // перевод строки).
      out += text[i] == '\t' ? "\\u0009" : "\\u000a";
      continue;
    }
    out.push_back(text[i]);
  }
  return out + "\"";
}

struct TinyVocab {
  std::vector<std::string> tokens;
  std::vector<std::pair<std::string, std::string>> merges;
  std::vector<int32_t> types;
  int32_t id(const std::string& token) const {
    for (std::size_t i = 0; i < tokens.size(); ++i)
      if (tokens[i] == token) return static_cast<int32_t>(i);
    return -1;
  }
  void add(const std::string& token, int32_t type) {
    tokens.push_back(token);
    types.push_back(type);
  }
  void merge(const std::string& left, const std::string& right) {
    merges.push_back(std::make_pair(left, right));
    add(left + right, 1);
  }
};

TinyVocab tiny_vocab() {
  TinyVocab v;
  for (int b = 0; b < 256; ++b) v.add(byte_char(b), 1);
  v.merge("1", "2");
  v.merge("12", "3");
  v.merge("t", "h");
  v.merge("th", "e");
  v.add("ab", 1);  // слова нет в слияниях: его берёт только ignore_merges
  v.add("<|endoftext|>", 3);
  v.add("<|bos|>", 3);
  v.add("<unk>", 2);  // неизвестный: тоже вырезается из текста
  v.add("<|user|>", 4);
  v.add("<|tab\t|>", 4);  // управляющий символ внутри добавленного токена
  return v;
}

const char kLlama3Regex[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| "
    "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const char kQwen2Regex[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
    "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const char kGpt2Regex[] =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!"
    "\\S)|\\s+";

std::string reference_json(const TinyVocab& v, const std::string& regex,
                           bool ignore_merges, bool bos) {
  std::string out = "{\"model\":{\"type\":\"BPE\",\"ignore_merges\":";
  out += ignore_merges ? "true" : "false";
  out += ",\"vocab\":{";
  for (std::size_t i = 0; i < v.tokens.size(); ++i) {
    out += (i ? "," : "") + json_quote(v.tokens[i]) + ":" + std::to_string(i);
  }
  out += "},\"merges\":[";
  for (std::size_t i = 0; i < v.merges.size(); ++i) {
    out += (i ? "," : "") + std::string("[") + json_quote(v.merges[i].first) +
           "," + json_quote(v.merges[i].second) + "]";
  }
  out += "]},\"added_tokens\":[";
  bool first = true;
  for (std::size_t i = 0; i < v.tokens.size(); ++i) {
    if (v.types[i] == 1) continue;
    out += (first ? "" : ",") + std::string("{\"id\":") + std::to_string(i) +
           ",\"content\":" + json_quote(v.tokens[i]) +
           ",\"special\":" + (v.types[i] == 3 ? "true" : "false") + "}";
    first = false;
  }
  out +=
      "],\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
      "{\"type\":\"Split\",\"pattern\":{\"Regex\":" +
      json_quote(regex) +
      "},\"behavior\":\"Isolated\",\"invert\":false},"
      "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":"
      "false}]},\"decoder\":{\"type\":\"ByteLevel\"}";
  if (bos) {
    out +=
        ",\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":["
        "{\"SpecialToken\":{\"id\":\"<|bos|>\",\"type_id\":0}},"
        "{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}]}";
  }
  return out + "}";
}

std::vector<Meta> tokenizer_meta(const TinyVocab& v, const std::string& model,
                                 const std::string& pre) {
  std::vector<std::string> merge_lines;
  for (std::size_t i = 0; i < v.merges.size(); ++i) {
    merge_lines.push_back(v.merges[i].first + " " + v.merges[i].second);
  }
  std::vector<Meta> meta;
  meta.push_back(meta_str("general.architecture", "llama"));
  meta.push_back(meta_str("tokenizer.ggml.model", model));
  if (!pre.empty()) meta.push_back(meta_str("tokenizer.ggml.pre", pre));
  meta.push_back(meta_str_array("tokenizer.ggml.tokens", v.tokens));
  meta.push_back(meta_i32_array("tokenizer.ggml.token_type", v.types));
  meta.push_back(meta_str_array("tokenizer.ggml.merges", merge_lines));
  meta.push_back(meta_u32("tokenizer.ggml.bos_token_id",
                          static_cast<uint32_t>(v.id("<|bos|>"))));
  return meta;
}

llm::HfTokenizer tokenizer_from(const std::vector<Meta>& meta) {
  const std::string path = "/tmp/llm_gguf_tokenizer.gguf";
  write_gguf(path, meta, {}, 32);
  const GgufFile file = GgufFile::load(path);
  std::remove(path.c_str());
  return llm::HfTokenizer::parse(llm::serialize::gguf_tokenizer_json(file),
                                 "gguf");
}

LLM_TEST(Gguf, TokenizerMatchesTheHandWrittenTokenizerJson) {
  struct Case {
    const char* pre;
    const char* regex;
    bool ignore_merges;
    bool bos;  // умолчание add_bos у этого pre
  };
  const Case cases[] = {{"llama-bpe", kLlama3Regex, true, true},
                        {"llama3", kLlama3Regex, true, true},
                        {"qwen2", kQwen2Regex, false, false},
                        {"gpt-2", kGpt2Regex, false, false}};
  const TinyVocab v = tiny_vocab();
  const std::string texts[] = {"the 12345 ab abc",
                               "The  12 ab\n\n 3",
                               "<|user|>the<|endoftext|>12",
                               "ab<|tab\t|>ab",
                               "a<unk>b",
                               "",
                               "x1234y",
                               "ab",
                               "it's 99 THE",
                               "é 𝒳 … 0123456789",
                               "  \n  th"};

  for (std::size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    const llm::HfTokenizer reference = llm::HfTokenizer::parse(
        reference_json(v, cases[c].regex, cases[c].ignore_merges, cases[c].bos),
        "эталон");
    const llm::HfTokenizer read =
        tokenizer_from(tokenizer_meta(v, "gpt2", cases[c].pre));
    LLM_CHECK_EQ(read.vocab_size(), reference.vocab_size());
    LLM_CHECK(read.template_prefix() == reference.template_prefix());
    for (std::size_t i = 0; i < sizeof(texts) / sizeof(texts[0]); ++i) {
      const std::vector<int32_t> expected = reference.encode(texts[i]);
      LLM_CHECK_MSG(read.encode(texts[i]) == expected,
                    cases[c].pre << ": текст " << i << " разбит иначе");
      LLM_CHECK_EQ(read.decode(expected), texts[i]);
    }
  }
}

LLM_TEST(Gguf, TokenizerPreSelectsDigitsMergesAndStartToken) {
  // Эталонные номера выбраны по таблице в самом тесте, а не получены
  // разбором: если бы pre выбирал не то правило, они бы разошлись.
  const TinyVocab v = tiny_vocab();
  const int32_t d123 = v.id("123");
  const int32_t d4 = v.id("4");
  const int32_t d5 = v.id("5");
  const int32_t ab = v.id("ab");
  const int32_t a = v.id("a");
  const int32_t b = v.id("b");
  const int32_t d1 = v.id("1");
  const int32_t d2 = v.id("2");
  const int32_t d3 = v.id("3");
  const int32_t bos = v.id("<|bos|>");
  LLM_CHECK(d123 > 255 && ab > 255 && bos > 255);

  // llama3: три цифры в куске, ignore_merges берёт «ab» целиком, начало по
  // умолчанию ставится.
  const llm::HfTokenizer llama3 =
      tokenizer_from(tokenizer_meta(v, "gpt2", "llama-bpe"));
  LLM_CHECK((llama3.encode("12345") == std::vector<int32_t>{d123, d4, d5}));
  LLM_CHECK((llama3.encode("ab") == std::vector<int32_t>{ab}));
  LLM_CHECK((llama3.template_prefix() == std::vector<int32_t>{bos}));
  LLM_CHECK(llama3.ignore_merges());

  // qwen2: каждая цифра отдельно, слияние «12» по этой причине недостижимо,
  // «ab» собирается из букв, начала нет.
  const llm::HfTokenizer qwen2 =
      tokenizer_from(tokenizer_meta(v, "gpt2", "qwen2"));
  LLM_CHECK(
      (qwen2.encode("12345") == std::vector<int32_t>{d1, d2, d3, d4, d5}));
  LLM_CHECK((qwen2.encode("ab") == std::vector<int32_t>{a, b}));
  LLM_CHECK(qwen2.template_prefix().empty());
  LLM_CHECK(!qwen2.ignore_merges());

  // add_bos_token в файле побеждает умолчание в обе стороны.
  {
    std::vector<Meta> meta = tokenizer_meta(v, "gpt2", "llama-bpe");
    meta.push_back(meta_bool("tokenizer.ggml.add_bos_token", false));
    LLM_CHECK(tokenizer_from(meta).template_prefix().empty());
    meta = tokenizer_meta(v, "gpt2", "qwen2");
    meta.push_back(meta_bool("tokenizer.ggml.add_bos_token", true));
    LLM_CHECK(
        (tokenizer_from(meta).template_prefix() == std::vector<int32_t>{bos}));
  }

  // Управляющие и пользовательские токены вырезаются из текста.
  LLM_CHECK((qwen2.encode("<|user|><|endoftext|>") ==
             std::vector<int32_t>{v.id("<|user|>"), v.id("<|endoftext|>")}));
}

LLM_TEST(Gguf, TokenizerRefusesWhatItCannotReproduce) {
  const TinyVocab v = tiny_vocab();
  // Сторож: исходный набор читается.
  tokenizer_from(tokenizer_meta(v, "gpt2", "qwen2"));

  // SentencePiece-модель, незнакомый pre и отсутствие pre.
  LLM_EXPECT_THROWS(tokenizer_from(tokenizer_meta(v, "llama", "qwen2")));
  LLM_EXPECT_THROWS(tokenizer_from(tokenizer_meta(v, "gpt2", "tekken")));
  LLM_EXPECT_THROWS(tokenizer_from(tokenizer_meta(v, "gpt2", "")));

  // Повтор токена: в словаре JSON ключ один.
  {
    TinyVocab twice = v;
    twice.tokens[257] = twice.tokens[256];
    LLM_EXPECT_THROWS(tokenizer_from(tokenizer_meta(twice, "gpt2", "qwen2")));
  }
  // Слияние без пробела.
  {
    TinyVocab broken = v;
    broken.merges[0] = std::make_pair(std::string("1"), std::string(""));
    std::vector<Meta> meta = tokenizer_meta(broken, "gpt2", "qwen2");
    for (std::size_t i = 0; i < meta.size(); ++i) {
      if (meta[i].key == "tokenizer.ggml.merges") {
        meta[i] = meta_str_array("tokenizer.ggml.merges", {"nospace"});
      }
    }
    LLM_EXPECT_THROWS(tokenizer_from(meta));
  }
  // Типы токенов не той длины.
  {
    std::vector<Meta> meta = tokenizer_meta(v, "gpt2", "qwen2");
    for (std::size_t i = 0; i < meta.size(); ++i) {
      if (meta[i].key == "tokenizer.ggml.token_type") {
        meta[i] = meta_i32_array("tokenizer.ggml.token_type", {1, 1});
      }
    }
    LLM_EXPECT_THROWS(tokenizer_from(meta));
  }
  // Начало последовательности вне словаря.
  {
    std::vector<Meta> meta = tokenizer_meta(v, "gpt2", "qwen2");
    meta.push_back(meta_bool("tokenizer.ggml.add_bos_token", true));
    for (std::size_t i = 0; i < meta.size(); ++i) {
      if (meta[i].key == "tokenizer.ggml.bos_token_id") {
        meta[i] = meta_u32("tokenizer.ggml.bos_token_id", 100000);
      }
    }
    LLM_EXPECT_THROWS(tokenizer_from(meta));
  }
  // Файла без токенизатора.
  {
    std::vector<Meta> meta;
    meta.push_back(meta_str("general.architecture", "llama"));
    LLM_EXPECT_THROWS(tokenizer_from(meta));
  }
}

// --- Q4_0 -> q4 без прохода через float ---

namespace {

// Матрица (выход, вход) в Q4_0, собранная из целых кодов и масштабов, как
// пишет блок enc_q4_0 выше. peak_at_zero: в каждом блоке один элемент получает
// код 0 — как у квантователя llama.cpp, где наибольший по модулю вес всегда
// лежит на коде 0; без него блок может не содержать кода 0 вовсе, и тогда
// пересчёт нашим правилом даст другой масштаб, а чтение блоков как есть — нет.
// dequantized — что должно получиться при развёртывании.
Bytes q4_0_matrix(int64_t rows, int64_t columns, uint64_t seed,
                  bool peak_at_zero, llm::Tensor* dequantized) {
  llm::Rng rng(seed);
  *dequantized = llm::Tensor::zeros(llm::Shape({rows, columns}));
  Bytes out;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < columns / 32; ++b) {
      const float d = pick_scale(&rng) * (rng.index(2) == 0 ? 1.0f : -1.0f);
      int q[32];
      for (int i = 0; i < 32; ++i) {
        q[i] = (peak_at_zero ? 0 : 1) +
               static_cast<int>(rng.index(peak_at_zero ? 16 : 15));
      }
      if (peak_at_zero) {
        q[rng.index(32)] = 0;
      }
      put16(&out, half_bits(d));
      for (int j = 0; j < 16; ++j) {
        out.push_back(static_cast<uint8_t>(q[j] | (q[j + 16] << 4)));
      }
      for (int i = 0; i < 32; ++i) {
        (*dequantized)(r, b * 32 + i) = static_cast<float>(q[i] - 8) * d;
      }
    }
  }
  return out;
}

// Файл GGUF, где каждая матрица с кратной 32 длиной строки — Q4_0 со случайными
// блоками (в порядке файла: переставлять строки Q и K нужды нет, читатель
// отменяет перестановку сам, а ожидание берётся из float-модели, прочитавшей
// тот же файл), остальное — F32 из tensors.
void build_q4_gguf(const std::vector<NamedTensor>& tensors, bool peak_at_zero,
                   const std::string& path, const std::vector<Meta>& meta) {
  std::vector<TensorSpec> specs;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const llm::Tensor value = tensors[i].value.contiguous();
    TensorSpec spec;
    spec.name = gguf_name(tensors[i].name);
    for (int axis = value.rank() - 1; axis >= 0; --axis) {
      spec.dims.push_back(value.dim(axis));
    }
    if (value.rank() == 2 && value.dim(1) % 32 == 0) {
      llm::Tensor ignored;
      spec.type = 2;
      spec.data = q4_0_matrix(value.dim(0), value.dim(1), 9000 + i,
                              peak_at_zero, &ignored);
    } else {
      spec.type = 0;
      spec.data = float_bytes(value);
    }
    specs.push_back(spec);
  }
  write_gguf(path, meta, specs, 32);
}

struct ImportedPair {
  llm::nn::Model reference;  // float
  llm::nn::Model four;       // kInt4Only
  ImportedPair(const llm::nn::ModelConfig& config)
      : reference(config, 1),
        four(config, 2, llm::nn::WeightStorage::kInt4Only) {}
};

// Наибольшая разница логитов в долях разброса логитов модели-образца.
float logits_gap(llm::nn::Model* a, llm::nn::Model* b) {
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8, 6};
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor want = a->forward(ids, 1, 9).value().contiguous();
  const llm::Tensor got = b->forward(ids, 1, 9).value().contiguous();
  float low = want.data()[0];
  float high = want.data()[0];
  float gap = 0.0f;
  for (int64_t i = 0; i < want.numel(); ++i) {
    low = std::min(low, want.data()[i]);
    high = std::max(high, want.data()[i]);
    gap = std::max(gap, std::fabs(got.data()[i] - want.data()[i]));
  }
  return gap / (high - low);
}

const llm::nn::NamedParameter* slot_named(
    const std::vector<llm::nn::NamedParameter>& slots,
    const std::string& name) {
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].name == name) {
      return &slots[i];
    }
  }
  return nullptr;
}

}  // namespace

LLM_TEST(GgufQ4, BlocksReachTheModelAsTheyAreAndMatchRequantisedFloat) {
  struct Case {
    const char* arch;
    bool tied;
    bool key_length;
  };
  const Case cases[] = {
      {"llama", false, false}, {"qwen2", true, false}, {"qwen3", false, true}};
  int64_t compared = 0;
  for (std::size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    const std::string arch = cases[c].arch;
    const HfConfig hf = llm::serialize::parse_hf_config(
        hf_json(arch, cases[c].tied, ""), "hf", 64);
    llm::nn::Model source(hf.model, 5000 + c);
    const std::vector<NamedTensor> plain =
        llm::serialize::export_hf_weights(&source);
    const std::string path = "/tmp/llm_gguf_q4.gguf";
    build_q4_gguf(plain, true, path,
                  model_metadata(arch, hf, cases[c].key_length));
    const GgufFile file = GgufFile::load(path);
    const HfConfig config = llm::serialize::read_gguf_config(file, 64);
    const llm::serialize::SafeTensors view =
        llm::serialize::gguf_tensors(file, config);

    ImportedPair pair(config.model);
    LLM_CHECK(llm::serialize::import_hf_weights(view, config, &pair.reference)
                  .unused.empty());
    LLM_CHECK(llm::serialize::import_hf_weights(view, config, &pair.four)
                  .unused.empty());

    const std::vector<llm::nn::NamedParameter> reference =
        pair.reference.parameters();
    const std::vector<llm::nn::NamedParameter> slots = pair.four.weight_slots();
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].quantized4 == nullptr) {
        LLM_CHECK_MSG(slots[i].value != nullptr, slots[i].name);
        continue;
      }
      const llm::nn::NamedParameter* twin =
          slot_named(reference, slots[i].name);
      LLM_CHECK_MSG(twin != nullptr && twin->value != nullptr, slots[i].name);
      // Блоки Q4_0 с кодом 0 на пике: пересчёт нашим правилом даёт тот же
      // масштаб и те же коды, значит прямое копирование и «развернуть и
      // квантовать заново» совпадают побитово — у Q и K llama тоже, хотя там
      // строки идут через float и перестановку.
      const llm::Int4Weights expected =
          llm::quantize_weights_int4(twin->value->value());
      LLM_CHECK_MSG(slots[i].quantized4->values == expected.values &&
                        slots[i].quantized4->scales == expected.scales,
                    arch << ": " << slots[i].name
                         << " не совпал с квантованной float-копией");
      ++compared;
    }
    // Слоты действительно не float: иначе сравнение выше пусто.
    LLM_CHECK_GT(compared, static_cast<int64_t>(8 * (c + 1)));
    pair.four.finish_loading();
    const float gap = logits_gap(&pair.reference, &pair.four);
    // Измерено 0.011-0.021 разброса логитов: веса те же, расходятся только
    // активации, которые целочисленное ядро квантует в восемь разрядов.
    LLM_CHECK_MSG(gap < 0.08f, arch << ": логиты разошлись на " << gap);
    std::remove(path.c_str());
  }
}

LLM_TEST(GgufQ4,
         BlocksWithoutCodeZeroKeepTheirValuesWhichRequantisingWouldNot) {
  const HfConfig hf =
      llm::serialize::parse_hf_config(hf_json("qwen2", false, ""), "hf", 64);
  llm::nn::Model source(hf.model, 5100);
  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  const std::string path = "/tmp/llm_gguf_q4_nopeak.gguf";
  build_q4_gguf(plain, false, path, model_metadata("qwen2", hf, false));
  const GgufFile file = GgufFile::load(path);
  const HfConfig config = llm::serialize::read_gguf_config(file, 64);
  const llm::serialize::SafeTensors view =
      llm::serialize::gguf_tensors(file, config);
  ImportedPair pair(config.model);
  llm::serialize::import_hf_weights(view, config, &pair.reference);
  llm::serialize::import_hf_weights(view, config, &pair.four);
  const std::vector<llm::nn::NamedParameter> reference =
      pair.reference.parameters();
  const std::vector<llm::nn::NamedParameter> slots = pair.four.weight_slots();
  int64_t checked = 0;
  int64_t requantised_differs = 0;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].quantized4 == nullptr) {
      continue;
    }
    const llm::nn::NamedParameter* twin = slot_named(reference, slots[i].name);
    LLM_CHECK_MSG(twin != nullptr && twin->value != nullptr, slots[i].name);
    const llm::Tensor& want = twin->value->value();  // (вход, выход)
    const llm::Int4Weights& got = *slots[i].quantized4;
    LLM_CHECK_EQ(got.depth, want.dim(0));
    LLM_CHECK_EQ(got.width, want.dim(1));
    // Значения после разворачивания — ровно те, что дал ggml_dequantize: (код -
    // 8) * масштаб с одним и тем же умножением float.
    const int64_t blocks = llm::quant_blocks(got.depth);
    std::vector<float> column(static_cast<std::size_t>(got.depth));
    for (int64_t out = 0; out < got.width; ++out) {
      llm::dequantize_row_int4(
          got.values.data() + out * llm::int4_row_bytes(got.depth),
          got.scales.data() + out * blocks, got.depth, column.data());
      for (int64_t in = 0; in < got.depth; ++in) {
        LLM_CHECK_MSG(column[static_cast<std::size_t>(in)] == want(in, out),
                      slots[i].name << " (" << in << ", " << out << ")");
      }
    }
    const llm::Int4Weights again = llm::quantize_weights_int4(want);
    if (again.values != got.values || again.scales != got.scales) {
      ++requantised_differs;
    }
    ++checked;
  }
  LLM_CHECK_GT(checked, 8);
  // Страж от пустоты: без кода 0 пересчёт нашим правилом обязан отличаться
  // хоть где-то, иначе тест не отличает копирование блоков от пересчёта.
  LLM_CHECK_GT(requantised_differs, 0);
  std::remove(path.c_str());
}

LLM_TEST(GgufQ4, OnlyPlainQ4MatricesOfferBlocksAndRowRangesAgree) {
  const HfConfig hf =
      llm::serialize::parse_hf_config(hf_json("llama", false, ""), "hf", 64);
  llm::nn::Model source(hf.model, 5200);
  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  const std::string path = "/tmp/llm_gguf_q4_rows.gguf";
  build_q4_gguf(plain, true, path, model_metadata("llama", hf, false));
  const GgufFile file = GgufFile::load(path);
  const HfConfig config = llm::serialize::read_gguf_config(file, 64);
  const llm::serialize::SafeTensors view =
      llm::serialize::gguf_tensors(file, config);
  // Q и K llama: строки переставлены, блоки «как есть» были бы не в том
  // порядке, и их не предлагают.
  LLM_CHECK(!view.has_q4_rows("model.layers.0.self_attn.q_proj.weight"));
  LLM_CHECK(!view.has_q4_rows("model.layers.0.self_attn.k_proj.weight"));
  // Нормировка — F32, не блоки.
  LLM_CHECK(!view.has_q4_rows("model.layers.0.input_layernorm.weight"));
  LLM_CHECK(view.has_q4_rows("model.layers.0.self_attn.v_proj.weight"));
  LLM_CHECK(view.has_q4_rows("model.layers.1.mlp.down_proj.weight"));
  LLM_CHECK(view.has_q4_rows("model.embed_tokens.weight"));
  LLM_EXPECT_THROWS(
      view.read_q4_rows("model.layers.0.input_layernorm.weight", 0, 1));

  const std::string name = "model.layers.1.mlp.down_proj.weight";
  const llm::Tensor all = view.read(name);
  const llm::Int4Weights part = view.read_q4_rows(name, 5, 7);
  LLM_CHECK_EQ(part.width, 7);
  LLM_CHECK_EQ(part.depth, all.dim(1));
  const int64_t blocks = llm::quant_blocks(part.depth);
  std::vector<float> row(static_cast<std::size_t>(part.depth));
  for (int64_t r = 0; r < part.width; ++r) {
    llm::dequantize_row_int4(
        part.values.data() + r * llm::int4_row_bytes(part.depth),
        part.scales.data() + r * blocks, part.depth, row.data());
    for (int64_t k = 0; k < part.depth; ++k) {
      LLM_CHECK_MSG(row[static_cast<std::size_t>(k)] == all(5 + r, k),
                    "строка " << 5 + r << ", столбец " << k);
    }
  }
  LLM_EXPECT_THROWS(view.read_q4_rows(name, 30, 7));
  std::remove(path.c_str());
}

LLM_TEST(GgufQ4, OtherFormatsGoThroughFloatIntoFourBitsAndLoadedModelIsSmall) {
  const HfConfig hf =
      llm::serialize::parse_hf_config(hf_json("qwen2", false, ""), "hf", 64);
  llm::nn::Model source(hf.model, 5300);
  std::vector<llm::nn::NamedParameter> weights = source.parameters();
  for (std::size_t i = 0; i < weights.size(); ++i) {
    llm::Tensor& t = weights[i].value->value();
    if (weights[i].name.find("norm") != std::string::npos) {
      continue;
    }
    const llm::Tensor values = random_tensor(t.shape(), 400 + i);
    // Масштаб порядка init_std модели: с единичным разбросом весов ошибка
    // квантования растёт по слоям быстрее, и сравнение измеряло бы глубину
    // случайной сети, а не чтение.
    for (int64_t k = 0; k < t.numel(); ++k) {
      t.data()[k] = values.data()[k] * 0.1f;
    }
  }
  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  for (int variant = 0; variant < 2; ++variant) {
    const std::string path = "/tmp/llm_gguf_q4_other.gguf";
    std::vector<NamedTensor> twin;
    build_gguf_from("qwen2", plain, variant == 1, path, 32, &twin,
                    model_metadata("qwen2", hf, false));
    const GgufFile file = GgufFile::load(path);
    const HfConfig config = llm::serialize::read_gguf_config(file, 64);
    const llm::serialize::SafeTensors view =
        llm::serialize::gguf_tensors(file, config);
    ImportedPair pair(config.model);
    llm::serialize::import_hf_weights(view, config, &pair.reference);
    llm::serialize::import_hf_weights(view, config, &pair.four);
    const std::vector<llm::nn::NamedParameter> reference =
        pair.reference.parameters();
    const std::vector<llm::nn::NamedParameter> slots = pair.four.weight_slots();
    int64_t checked = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].quantized4 == nullptr) {
        continue;
      }
      const llm::nn::NamedParameter* twin_slot =
          slot_named(reference, slots[i].name);
      LLM_CHECK(twin_slot != nullptr && twin_slot->value != nullptr);
      // Блоков Q4_0 нет (F32, Q8_0): матрица квантуется нашим правилом, как
      // pack_int4 float-модели.
      const llm::Int4Weights expected =
          llm::quantize_weights_int4(twin_slot->value->value());
      LLM_CHECK_MSG(slots[i].quantized4->values == expected.values &&
                        slots[i].quantized4->scales == expected.scales,
                    "вариант " << variant << ": " << slots[i].name);
      ++checked;
    }
    LLM_CHECK_GT(checked, 8);
    pair.four.finish_loading();
    const float gap = logits_gap(&pair.reference, &pair.four);
    LLM_CHECK_MSG(gap < 0.3f, "вариант " << variant << ": расхождение " << gap);
    std::printf("[q4] из %s: расхождение %.4f\n", variant == 0 ? "F32" : "Q8_0",
                gap);
    // Размер: матрицы по 0.625 байта на вес, остальное float.
    const llm::nn::Model::WeightBytes bytes = pair.four.weight_bytes();
    int64_t matrix_values = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].quantized4 != nullptr) {
        matrix_values += slots[i].depth * slots[i].width;
      }
    }
    LLM_CHECK_EQ(bytes.quantized_bytes, matrix_values / 32 * 20);
    std::remove(path.c_str());
  }
}

namespace {

// Бюджет порции возвращается при выходе: упавший посередине тест не должен
// оставить крошечный бюджет следующим.
struct SmallChunks {
  explicit SmallChunks(int64_t values)
      : previous(llm::nn::set_weight_chunk_values(values)) {}
  ~SmallChunks() { llm::nn::set_weight_chunk_values(previous); }
  int64_t previous;
};

}  // namespace

LLM_TEST(GgufQ4, ChunkedLoadingFillsEveryColumnAndCountsTheChunks) {
  const HfConfig hf =
      llm::serialize::parse_hf_config(hf_json("qwen2", false, ""), "hf", 64);
  llm::nn::Model source(hf.model, 5400);
  std::vector<llm::nn::NamedParameter> weights = source.parameters();
  for (std::size_t i = 0; i < weights.size(); ++i) {
    llm::Tensor& t = weights[i].value->value();
    const llm::Tensor values = random_tensor(t.shape(), 500 + i);
    for (int64_t k = 0; k < t.numel(); ++k) t.data()[k] = values.data()[k];
  }
  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  // Три источника: блоки Q4_0 (идут блоками), Q8_0 и F32 (идут через float).
  for (int variant = 0; variant < 3; ++variant) {
    const std::string path = "/tmp/llm_gguf_q4_chunks.gguf";
    std::vector<NamedTensor> twin;
    if (variant == 0) {
      build_q4_gguf(plain, true, path, model_metadata("qwen2", hf, false));
    } else {
      build_gguf_from("qwen2", plain, variant == 1, path, 32, &twin,
                      model_metadata("qwen2", hf, false));
    }
    const GgufFile file = GgufFile::load(path);
    const HfConfig config = llm::serialize::read_gguf_config(file, 64);
    const llm::serialize::SafeTensors view =
        llm::serialize::gguf_tensors(file, config);

    llm::nn::Model whole(config.model, 1, llm::nn::WeightStorage::kInt4Only);
    llm::serialize::import_hf_weights(view, config, &whole);

    llm::nn::Model chunked(config.model, 2, llm::nn::WeightStorage::kInt4Only);
    std::vector<llm::nn::NamedParameter> slots = chunked.weight_slots();
    const std::string watched = "block.1.mlp.up.weight";
    const llm::nn::NamedParameter* up = slot_named(slots, watched);
    LLM_CHECK(up != nullptr && up->quantized4 != nullptr);
    const int64_t before = llm::nn::weight_chunks_received(watched);
    int64_t step = 0;
    {
      // Бюджет в 96 значений при глубине 64 — по строке за раз, при глубине
      // 128 — тоже по строке, при глубине 32 — по три.
      const SmallChunks guard(96);
      step = llm::nn::weight_rows_per_chunk(*up);
      llm::serialize::import_hf_weights(view, config, &chunked);
    }
    LLM_CHECK_MSG(step >= 1 && step < up->width,
                  "порция должна быть меньше матрицы");
    LLM_CHECK_EQ(llm::nn::weight_chunks_received(watched) - before,
                 (up->width + step - 1) / step);

    // Любое разбиение даёт то же хранилище, что и целая матрица.
    const std::vector<llm::nn::NamedParameter> a = whole.weight_slots();
    const std::vector<llm::nn::NamedParameter> b = chunked.weight_slots();
    int64_t compared = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i].quantized4 == nullptr) {
        continue;
      }
      LLM_CHECK_MSG(a[i].quantized4->values == b[i].quantized4->values &&
                        a[i].quantized4->scales == b[i].quantized4->scales,
                    "вариант " << variant << ": " << a[i].name);
      ++compared;
    }
    LLM_CHECK_GT(compared, 14);
    std::remove(path.c_str());
  }
}

LLM_TEST(GgufQ4, BlocksSurviveRenamingAndAreForgottenWhenTheTensorIsReplaced) {
  const HfConfig hf =
      llm::serialize::parse_hf_config(hf_json("qwen2", false, ""), "hf", 64);
  llm::nn::Model source(hf.model, 5500);
  const std::vector<NamedTensor> plain =
      llm::serialize::export_hf_weights(&source);
  const std::string path = "/tmp/llm_gguf_q4_names.gguf";
  build_q4_gguf(plain, true, path, model_metadata("qwen2", hf, false));
  const GgufFile file = GgufFile::load(path);
  const HfConfig config = llm::serialize::read_gguf_config(file, 64);
  const llm::serialize::SafeTensors view =
      llm::serialize::gguf_tensors(file, config);
  const std::string name = "model.layers.0.mlp.up_proj.weight";
  LLM_CHECK(view.has_q4_rows(name));

  // Переименование (приставка языковой части у моделей с изображениями): блоки
  // остаются доступны под новым именем и не под старым.
  const llm::serialize::SafeTensors renamed = view.with_names(
      [](const std::string& old) { return "model.language_model." + old; });
  LLM_CHECK(renamed.has_q4_rows("model.language_model." + name));
  LLM_CHECK(!renamed.has_q4_rows(name));
  const llm::Int4Weights direct = view.read_q4_rows(name, 2, 3);
  const llm::Int4Weights moved =
      renamed.read_q4_rows("model.language_model." + name, 2, 3);
  LLM_CHECK(direct.values == moved.values && direct.scales == moved.scales);

  // Подмена тензора вычисляемым с тем же именем: старые блоки к нему не
  // относятся, и без собственных строк у нового их быть не должно.
  llm::serialize::SafeTensors::Synthetic replacement;
  replacement.name = name;
  replacement.shape = view.entries()[0].shape;
  for (std::size_t i = 0; i < view.entries().size(); ++i) {
    if (view.entries()[i].name == name) {
      replacement.shape = view.entries()[i].shape;
    }
  }
  const llm::Tensor stand_in =
      llm::Tensor::zeros(llm::Shape(replacement.shape));
  replacement.make = [stand_in]() { return stand_in; };
  const llm::serialize::SafeTensors replaced =
      view.with_replaced({name}, {replacement});
  LLM_CHECK(!replaced.has_q4_rows(name));
  LLM_CHECK(replaced.has_q4_rows("model.layers.1.mlp.up_proj.weight"));

  // С собственным читателем блоков — он и используется.
  replacement.make_q4_rows = [](int64_t, int64_t count) {
    return llm::allocate_int4_weights(64, count);
  };
  const llm::serialize::SafeTensors with_own =
      view.with_replaced({name}, {replacement});
  LLM_CHECK(with_own.has_q4_rows(name));
  LLM_CHECK_EQ(with_own.read_q4_rows(name, 0, 5).width,
               static_cast<int64_t>(5));
  std::remove(path.c_str());
}
