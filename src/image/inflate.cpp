// zlib / deflate (RFC 1950, RFC 1951). Декодер по образцу puff: канонические
// коды Хаффмана читаются побитово по счётчикам длин — медленнее таблиц, но
// коротко и очевидно верно; картинки читаются раз при загрузке.

#include <cstring>

#include "core/check.h"
#include "image/image.h"

namespace llm {
namespace image {

namespace {

const int kMaxBits = 15;

struct Huffman {
  uint16_t count[kMaxBits + 1];  // сколько кодов каждой длины
  uint16_t symbol[320];  // символы по порядку кодов
};

struct BitReader {
  const uint8_t* data;
  std::size_t size;
  std::size_t position = 0;
  uint32_t buffer = 0;
  int have = 0;

  int bits(int need) {
    uint32_t value = buffer;
    while (have < need) {
      LLM_CHECK_MSG(position < size, "zlib: данные оборвались");
      value |= static_cast<uint32_t>(data[position++]) << have;
      have += 8;
    }
    buffer = need == 32 ? 0 : value >> need;
    have -= need;
    return static_cast<int>(value & ((1u << need) - 1));
  }
};

// Строит таблицу по длинам кодов; возвращает «недозаполненность» (0 — полный
// код, отрицательное — переполнен). Неполные коды допустимы только для одного
// кода расстояния и пустого набора — это проверяет вызывающий.
int construct(Huffman* h, const uint16_t* length, int n) {
  for (int len = 0; len <= kMaxBits; ++len) h->count[len] = 0;
  for (int s = 0; s < n; ++s) h->count[length[s]]++;
  if (h->count[0] == n) return 0;
  int left = 1;
  for (int len = 1; len <= kMaxBits; ++len) {
    left <<= 1;
    left -= h->count[len];
    if (left < 0) return left;
  }
  uint16_t offsets[kMaxBits + 1];
  offsets[1] = 0;
  for (int len = 1; len < kMaxBits; ++len)
    offsets[len + 1] = static_cast<uint16_t>(offsets[len] + h->count[len]);
  for (int s = 0; s < n; ++s) {
    if (length[s] != 0)
      h->symbol[offsets[length[s]]++] = static_cast<uint16_t>(s);
  }
  return left;
}

int decode_symbol(BitReader* in, const Huffman& h) {
  int code = 0;
  int first = 0;
  int index = 0;
  for (int len = 1; len <= kMaxBits; ++len) {
    code |= in->bits(1);
    const int count = h.count[len];
    if (code - count < first) return h.symbol[index + (code - first)];
    index += count;
    first += count;
    first <<= 1;
    code <<= 1;
  }
  LLM_CHECK_MSG(false, "zlib: недопустимый код Хаффмана");
  return -1;
}

const uint16_t kLengthBase[29] = {3,  4,  5,  6,   7,   8,   9,   10,  11, 13,
                                  15, 17, 19, 23,  27,  31,  35,  43,  51, 59,
                                  67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint16_t kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                   2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t kDistBase[30] = {
    1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
    33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
    1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const uint16_t kDistExtra[30] = {0, 0, 0,  0,  1,  1,  2,  2,  3,  3,
                                 4, 4, 5,  5,  6,  6,  7,  7,  8,  8,
                                 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

void codes(BitReader* in, std::vector<uint8_t>* out, std::size_t limit,
           const Huffman& lengths, const Huffman& distances) {
  for (;;) {
    int symbol = decode_symbol(in, lengths);
    if (symbol < 256) {
      LLM_CHECK_MSG(out->size() < limit, "zlib: данных больше ожидаемого");
      out->push_back(static_cast<uint8_t>(symbol));
    } else if (symbol == 256) {
      return;
    } else {
      symbol -= 257;
      LLM_CHECK_MSG(symbol < 29, "zlib: недопустимый код длины");
      const int length = kLengthBase[symbol] + in->bits(kLengthExtra[symbol]);
      const int dsym = decode_symbol(in, distances);
      LLM_CHECK_MSG(dsym < 30, "zlib: недопустимый код расстояния");
      const std::size_t distance = kDistBase[dsym] + in->bits(kDistExtra[dsym]);
      LLM_CHECK_MSG(distance <= out->size(), "zlib: расстояние за началом");
      LLM_CHECK_MSG(out->size() + static_cast<std::size_t>(length) <= limit,
                    "zlib: данных больше ожидаемого");
      for (int i = 0; i < length; ++i)
        out->push_back((*out)[out->size() - distance]);
    }
  }
}

uint32_t adler32(const std::vector<uint8_t>& data) {
  uint32_t a = 1;
  uint32_t b = 0;
  for (std::size_t i = 0; i < data.size(); ++i) {
    a = (a + data[i]) % 65521u;
    b = (b + a) % 65521u;
  }
  return (b << 16) | a;
}

}  // namespace

std::vector<uint8_t> zlib_inflate(const uint8_t* data, std::size_t size,
                                  std::size_t expected_size) {
  LLM_CHECK_MSG(size >= 6, "zlib: поток короче заголовка");
  const int cmf = data[0];
  const int flg = data[1];
  LLM_CHECK_MSG((cmf & 0x0F) == 8 && (cmf >> 4) <= 7,
                "zlib: способ сжатия не deflate");
  LLM_CHECK_MSG((cmf * 256 + flg) % 31 == 0, "zlib: заголовок не сходится");
  LLM_CHECK_MSG((flg & 0x20) == 0, "zlib: словарь не поддержан");
  BitReader in;
  in.data = data + 2;
  in.size = size - 2 - 4;  // последние четыре байта — Adler-32
  std::vector<uint8_t> out;
  out.reserve(expected_size);
  int last = 0;
  do {
    last = in.bits(1);
    const int type = in.bits(2);
    if (type == 0) {
      in.buffer = 0;  // выровнять на границу байта
      in.have = 0;
      LLM_CHECK_MSG(in.position + 4 <= in.size, "zlib: оборван блок stored");
      const std::size_t len =
          in.data[in.position] | (in.data[in.position + 1] << 8);
      const std::size_t nlen =
          in.data[in.position + 2] | (in.data[in.position + 3] << 8);
      in.position += 4;
      LLM_CHECK_MSG((len ^ 0xFFFF) == nlen, "zlib: длина stored не сходится");
      LLM_CHECK_MSG(in.position + len <= in.size, "zlib: оборван блок stored");
      LLM_CHECK_MSG(out.size() + len <= expected_size,
                    "zlib: данных больше ожидаемого");
      out.insert(out.end(), in.data + in.position, in.data + in.position + len);
      in.position += len;
    } else if (type == 1) {
      uint16_t lengths[288];
      int s = 0;
      for (; s < 144; ++s) lengths[s] = 8;
      for (; s < 256; ++s) lengths[s] = 9;
      for (; s < 280; ++s) lengths[s] = 7;
      for (; s < 288; ++s) lengths[s] = 8;
      Huffman lit;
      construct(&lit, lengths, 288);
      uint16_t dl[30];
      for (int i = 0; i < 30; ++i) dl[i] = 5;
      Huffman dist;
      construct(&dist, dl, 30);
      codes(&in, &out, expected_size, lit, dist);
    } else if (type == 2) {
      const int nlen = in.bits(5) + 257;
      const int ndist = in.bits(5) + 1;
      const int ncode = in.bits(4) + 4;
      LLM_CHECK_MSG(nlen <= 286 && ndist <= 30, "zlib: слишком много кодов");
      static const int order[19] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                                    11, 4,  12, 3, 13, 2, 14, 1, 15};
      uint16_t lengths[320];
      int index = 0;
      for (; index < ncode; ++index)
        lengths[order[index]] = static_cast<uint16_t>(in.bits(3));
      for (; index < 19; ++index) lengths[order[index]] = 0;
      Huffman lencode;
      LLM_CHECK_MSG(construct(&lencode, lengths, 19) == 0,
                    "zlib: набор длин не полон");
      index = 0;
      while (index < nlen + ndist) {
        int symbol = decode_symbol(&in, lencode);
        if (symbol < 16) {
          lengths[index++] = static_cast<uint16_t>(symbol);
        } else {
          int len = 0;
          int repeat = 0;
          if (symbol == 16) {
            LLM_CHECK_MSG(index > 0, "zlib: повтор без предыдущей длины");
            len = lengths[index - 1];
            repeat = 3 + in.bits(2);
          } else if (symbol == 17) {
            repeat = 3 + in.bits(3);
          } else {
            repeat = 11 + in.bits(7);
          }
          LLM_CHECK_MSG(index + repeat <= nlen + ndist,
                        "zlib: повтор длин за границей");
          while (repeat--) lengths[index++] = static_cast<uint16_t>(len);
        }
      }
      LLM_CHECK_MSG(lengths[256] != 0, "zlib: нет кода конца блока");
      Huffman lit;
      const int lit_left = construct(&lit, lengths, nlen);
      LLM_CHECK_MSG(lit_left == 0 || (nlen - lit.count[0] == 1),
                    "zlib: код литералов не полон");
      Huffman dist;
      const int dist_left = construct(&dist, lengths + nlen, ndist);
      LLM_CHECK_MSG(dist_left == 0 || (ndist - dist.count[0] == 1),
                    "zlib: код расстояний не полон");
      codes(&in, &out, expected_size, lit, dist);
    } else {
      LLM_CHECK_MSG(false, "zlib: недопустимый тип блока");
    }
  } while (!last);
  LLM_CHECK_MSG(
      out.size() == expected_size,
      "zlib: распаковано " << out.size() << " байт, ждали " << expected_size);
  const uint8_t* tail = data + size - 4;
  const uint32_t stored = (static_cast<uint32_t>(tail[0]) << 24) |
                          (static_cast<uint32_t>(tail[1]) << 16) |
                          (static_cast<uint32_t>(tail[2]) << 8) | tail[3];
  LLM_CHECK_MSG(stored == adler32(out), "zlib: контрольная сумма Adler-32");
  return out;
}

}  // namespace image
}  // namespace llm
