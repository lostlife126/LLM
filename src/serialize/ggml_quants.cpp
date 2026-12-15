#include "serialize/ggml_quants.h"

#include <cstring>

#include "core/check.h"
#include "serialize/safetensors.h"

namespace llm {
namespace serialize {

namespace {

const int64_t kSuper = 256;  // QK_K

float half_at(const uint8_t* p) {
  const uint16_t bits =
      static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
  return f16_to_float(bits);
}

uint32_t word_at(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

// get_scale_min_k4 (ggml-quants.c:889): шесть бит масштаба и минимума под
// номером j из двенадцати байт.
void scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

}  // namespace

bool ggml_type_supported(uint32_t type) {
  switch (type) {
    case 0:
    case 1:
    case 2:
    case 3:
    case 6:
    case 7:
    case 8:
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
    case 30:
      return true;
    default:
      return false;
  }
}

std::string ggml_type_name(uint32_t type) {
  switch (type) {
    case 0:
      return "F32";
    case 1:
      return "F16";
    case 2:
      return "Q4_0";
    case 3:
      return "Q4_1";
    case 6:
      return "Q5_0";
    case 7:
      return "Q5_1";
    case 8:
      return "Q8_0";
    case 9:
      return "Q8_1";
    case 10:
      return "Q2_K";
    case 11:
      return "Q3_K";
    case 12:
      return "Q4_K";
    case 13:
      return "Q5_K";
    case 14:
      return "Q6_K";
    case 15:
      return "Q8_K";
    case 16:
      return "IQ2_XXS";
    case 17:
      return "IQ2_XS";
    case 18:
      return "IQ3_XXS";
    case 19:
      return "IQ1_S";
    case 20:
      return "IQ4_NL";
    case 21:
      return "IQ3_S";
    case 22:
      return "IQ2_S";
    case 23:
      return "IQ4_XS";
    case 30:
      return "BF16";
    default:
      return "тип " + std::to_string(type);
  }
}

int64_t ggml_block_values(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kF16:
    case GgmlType::kBf16:
      return 1;
    case GgmlType::kQ4_0:
    case GgmlType::kQ4_1:
    case GgmlType::kQ5_0:
    case GgmlType::kQ5_1:
    case GgmlType::kQ8_0:
      return 32;
    default:
      return kSuper;
  }
}

int64_t ggml_block_bytes(GgmlType type) {
  // GGML_QUANT_SIZES (gguf-py/gguf/constants.py:7970).
  switch (type) {
    case GgmlType::kF32:
      return 4;
    case GgmlType::kF16:
    case GgmlType::kBf16:
      return 2;
    case GgmlType::kQ4_0:
      return 2 + 16;
    case GgmlType::kQ4_1:
      return 2 + 2 + 16;
    case GgmlType::kQ5_0:
      return 2 + 4 + 16;
    case GgmlType::kQ5_1:
      return 2 + 2 + 4 + 16;
    case GgmlType::kQ8_0:
      return 2 + 32;
    case GgmlType::kQ2K:
      return 2 + 2 + kSuper / 16 + kSuper / 4;
    case GgmlType::kQ3K:
      return 2 + kSuper / 4 + kSuper / 8 + 12;
    case GgmlType::kQ4K:
      return 2 + 2 + kSuper / 2 + 12;
    case GgmlType::kQ5K:
      return 2 + 2 + kSuper / 2 + kSuper / 8 + 12;
    case GgmlType::kQ6K:
      return 2 + kSuper / 2 + kSuper / 4 + kSuper / 16;
  }
  return 0;
}

int64_t ggml_row_bytes(GgmlType type, int64_t count) {
  const int64_t block = ggml_block_values(type);
  LLM_CHECK_MSG(count % block == 0, "число значений "
                                        << count << " не кратно размеру блока "
                                        << block);
  return count / block * ggml_block_bytes(type);
}

void ggml_dequantize(GgmlType type, const uint8_t* data, int64_t count,
                     float* out) {
  const int64_t block = ggml_block_values(type);
  LLM_CHECK_MSG(count % block == 0, "число значений "
                                        << count << " не кратно размеру блока "
                                        << block);
  const int64_t blocks = count / block;
  const int64_t bytes = ggml_block_bytes(type);
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* x = data + b * bytes;
    float* y = out + b * block;
    switch (type) {
      case GgmlType::kF32: {
        float value;
        std::memcpy(&value, x, 4);
        y[0] = value;
        break;
      }
      case GgmlType::kF16:
        y[0] = half_at(x);
        break;
      case GgmlType::kBf16: {
        const uint16_t bits =
            static_cast<uint16_t>(x[0] | (static_cast<uint16_t>(x[1]) << 8));
        y[0] = bf16_to_float(bits);
        break;
      }
      case GgmlType::kQ4_0: {
        const float d = half_at(x);
        const uint8_t* qs = x + 2;
        for (int j = 0; j < 16; ++j) {
          y[j] = static_cast<float>((qs[j] & 0x0F) - 8) * d;
          y[j + 16] = static_cast<float>((qs[j] >> 4) - 8) * d;
        }
        break;
      }
      case GgmlType::kQ4_1: {
        const float d = half_at(x);
        const float m = half_at(x + 2);
        const uint8_t* qs = x + 4;
        for (int j = 0; j < 16; ++j) {
          y[j] = static_cast<float>(qs[j] & 0x0F) * d + m;
          y[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
        }
        break;
      }
      case GgmlType::kQ5_0: {
        const float d = half_at(x);
        const uint32_t qh = word_at(x + 2);
        const uint8_t* qs = x + 6;
        for (int j = 0; j < 16; ++j) {
          const uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
          const uint32_t xh_1 = ((qh >> (j + 12))) & 0x10;
          const int x0 = static_cast<int>((qs[j] & 0x0F) | xh_0) - 16;
          const int x1 = static_cast<int>((qs[j] >> 4) | xh_1) - 16;
          y[j] = static_cast<float>(x0) * d;
          y[j + 16] = static_cast<float>(x1) * d;
        }
        break;
      }
      case GgmlType::kQ5_1: {
        const float d = half_at(x);
        const float m = half_at(x + 2);
        const uint32_t qh = word_at(x + 4);
        const uint8_t* qs = x + 8;
        for (int j = 0; j < 16; ++j) {
          const uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
          const uint32_t xh_1 = ((qh >> (j + 12))) & 0x10;
          const int x0 = static_cast<int>((qs[j] & 0x0F) | xh_0);
          const int x1 = static_cast<int>((qs[j] >> 4) | xh_1);
          y[j] = static_cast<float>(x0) * d + m;
          y[j + 16] = static_cast<float>(x1) * d + m;
        }
        break;
      }
      case GgmlType::kQ8_0: {
        const float d = half_at(x);
        for (int j = 0; j < 32; ++j) {
          y[j] = static_cast<float>(static_cast<int8_t>(x[2 + j])) * d;
        }
        break;
      }
      case GgmlType::kQ2K: {
        // block_q2_K: scales[16], qs[64], d, dmin.
        const uint8_t* scales = x;
        const uint8_t* q = x + 16;
        const float d = half_at(x + 80);
        const float min = half_at(x + 82);
        int is = 0;
        float* out_ptr = y;
        for (int n = 0; n < 256; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * static_cast<float>(sc & 0xF);
            float ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
              *out_ptr++ = dl * static_cast<float>((q[l] >> shift) & 3) - ml;
            }
            sc = scales[is++];
            dl = d * static_cast<float>(sc & 0xF);
            ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
              *out_ptr++ =
                  dl * static_cast<float>((q[l + 16] >> shift) & 3) - ml;
            }
            shift += 2;
          }
          q += 32;
        }
        break;
      }
      case GgmlType::kQ3K: {
        // block_q3_K: hmask[32], qs[64], scales[12], d.
        const uint8_t* hm = x;
        const uint8_t* q = x + 32;
        const float d_all = half_at(x + 32 + 64 + 12);
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        uint32_t aux[4];
        aux[0] = word_at(x + 96);
        aux[1] = word_at(x + 100);
        aux[2] = word_at(x + 104);
        aux[3] = 0;
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int8_t scales[16];
        for (int i = 0; i < 4; ++i) {
          for (int k = 0; k < 4; ++k) {
            scales[4 * i + k] =
                static_cast<int8_t>((aux[i] >> (8 * k)) & 0xFFu);
          }
        }
        uint8_t m = 1;
        int is = 0;
        float* out_ptr = y;
        for (int n = 0; n < 256; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
              *out_ptr++ = dl * static_cast<float>(
                                    static_cast<int>((q[l + 0] >> shift) & 3) -
                                    ((hm[l + 0] & m) ? 0 : 4));
            }
            dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
              *out_ptr++ = dl * static_cast<float>(
                                    static_cast<int>((q[l + 16] >> shift) & 3) -
                                    ((hm[l + 16] & m) ? 0 : 4));
            }
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
          }
          q += 32;
        }
        break;
      }
      case GgmlType::kQ4K: {
        // block_q4_K: d, dmin, scales[12], qs[128].
        const float d = half_at(x);
        const float min = half_at(x + 2);
        const uint8_t* scales = x + 4;
        const uint8_t* q = x + 16;
        int is = 0;
        float* out_ptr = y;
        for (int j = 0; j < 256; j += 64) {
          int sc;
          int m;
          scale_min_k4(is + 0, scales, &sc, &m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = min * static_cast<float>(m);
          scale_min_k4(is + 1, scales, &sc, &m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = min * static_cast<float>(m);
          for (int l = 0; l < 32; ++l) {
            *out_ptr++ = d1 * static_cast<float>(q[l] & 0xF) - m1;
          }
          for (int l = 0; l < 32; ++l) {
            *out_ptr++ = d2 * static_cast<float>(q[l] >> 4) - m2;
          }
          q += 32;
          is += 2;
        }
        break;
      }
      case GgmlType::kQ5K: {
        // block_q5_K: d, dmin, scales[12], qh[32], qs[128].
        const float d = half_at(x);
        const float min = half_at(x + 2);
        const uint8_t* scales = x + 4;
        const uint8_t* qh = x + 16;
        const uint8_t* ql = x + 48;
        int is = 0;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        float* out_ptr = y;
        for (int j = 0; j < 256; j += 64) {
          int sc;
          int m;
          scale_min_k4(is + 0, scales, &sc, &m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = min * static_cast<float>(m);
          scale_min_k4(is + 1, scales, &sc, &m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = min * static_cast<float>(m);
          for (int l = 0; l < 32; ++l) {
            *out_ptr++ = d1 * static_cast<float>((ql[l] & 0xF) +
                                                 ((qh[l] & u1) ? 16 : 0)) -
                         m1;
          }
          for (int l = 0; l < 32; ++l) {
            *out_ptr++ = d2 * static_cast<float>((ql[l] >> 4) +
                                                 ((qh[l] & u2) ? 16 : 0)) -
                         m2;
          }
          ql += 32;
          is += 2;
          u1 = static_cast<uint8_t>(u1 << 2);
          u2 = static_cast<uint8_t>(u2 << 2);
        }
        break;
      }
      case GgmlType::kQ6K: {
        // block_q6_K: ql[128], qh[64], scales[16] (int8), d.
        const uint8_t* ql = x;
        const uint8_t* qh = x + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(x + 192);
        const float d = half_at(x + 208);
        float* out_ptr = y;
        for (int n = 0; n < 256; n += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l + 0] & 0xF) |
                                            (((qh[l] >> 0) & 3) << 4)) -
                           32;
            const int q2 = static_cast<int>((ql[l + 32] & 0xF) |
                                            (((qh[l] >> 2) & 3) << 4)) -
                           32;
            const int q3 =
                static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) -
                32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) |
                                            (((qh[l] >> 6) & 3) << 4)) -
                           32;
            out_ptr[l + 0] =
                d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            out_ptr[l + 32] =
                d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            out_ptr[l + 64] =
                d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            out_ptr[l + 96] =
                d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
          }
          out_ptr += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
        break;
      }
    }
  }
}

Int4Weights ggml_q4_0_to_int4(const uint8_t* data, int64_t rows,
                              int64_t columns) {
  LLM_CHECK_MSG(columns % kQuantBlock == 0,
                "Q4_0: длина строки " << columns << " не кратна " << kQuantBlock
                                      << " — это не блочный формат");
  const int64_t blocks = columns / kQuantBlock;
  Int4Weights out = allocate_int4_weights(columns, rows);
  for (int64_t block = 0; block < rows * blocks; ++block) {
    const uint8_t* source = data + block * ggml_block_bytes(GgmlType::kQ4_0);
    out.scales[static_cast<std::size_t>(block)] = half_at(source);
    std::memcpy(out.values.data() + block * kInt4BlockBytes, source + 2,
                static_cast<std::size_t>(kInt4BlockBytes));
  }
  return out;
}

}  // namespace serialize
}  // namespace llm
