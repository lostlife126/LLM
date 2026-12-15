// JPEG: базовый (SOF0), расширенный последовательный (SOF1, 8 бит) и
// прогрессивный (SOF2) режимы с кодами Хаффмана. Сверено с libjpeg-turbo
// (прочитано): jdhuff.c / jdphuff.c — разбор потока (в том числе остатки EOB и
// уточнение коэффициентов), jidctint.c — целочисленное обратное ДКП «islow»,
// jdsample.c — «красивая» передискретизация цвета (треугольный фильтр у 2x1,
// 1x2 и 2x2, повтор у остальных), jdcolor.c — YCbCr -> RGB. Именно это даёт
// Pillow, поэтому и здесь пиксели должны совпадать с ним, а не «быть похожими».
//
// Не поддержано (отказ с сообщением): арифметическое кодирование, 12 бит,
// без потерь, иерархический режим, 2 и 4 компоненты (CMYK).

#include <algorithm>
#include <cstring>

#include "core/check.h"
#include "image/image.h"

namespace llm {
namespace image {

namespace {

// Порядок зигзага: kNatural[i] — позиция i-го по ходу зигзага коэффициента в
// блоке 8x8, записанном по строкам (jpeg_natural_order).
const int kNatural[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18,
                          11, 4,  5,  12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
                          13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43,
                          36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45,
                          38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

struct HuffTable {
  bool present = false;
  int counts[17] = {0};
  uint8_t symbols[256] = {0};
  int mincode[17] = {0};
  int maxcode[18] = {0};
  int valptr[17] = {0};

  void build() {
    int code = 0;
    int k = 0;
    for (int l = 1; l <= 16; ++l) {
      valptr[l] = k;
      mincode[l] = code;
      code += counts[l];
      k += counts[l];
      LLM_CHECK_MSG(code <= (1 << l), "JPEG: таблица Хаффмана переполнена");
      maxcode[l] = counts[l] ? code - 1 : -1;
      code <<= 1;
    }
    present = true;
  }
};

struct Component {
  int id = 0;
  int h = 1;
  int v = 1;
  int quant_id = 0;
  int dc_table = 0;
  int ac_table = 0;
  int width = 0;  // размер плоскости после прореживания (downsampled_width)
  int height = 0;
  int stride_blocks = 0;  // блоков в строке, с дополнением до целых MCU
  int rows_blocks = 0;
  bool latched = false;
  int quant[64] = {0};  // по строкам блока
  std::vector<int16_t> coef;
  int dc_pred = 0;
};

class BitReader {
 public:
  BitReader(const uint8_t* data, std::size_t size, std::size_t pos)
      : data_(data), size_(size), pos_(pos) {}

  int bit() {
    if (count_ == 0) {
      LLM_CHECK_MSG(pos_ < size_, "JPEG: данные оборвались");
      int byte = data_[pos_++];
      if (byte == 0xFF) {
        LLM_CHECK_MSG(pos_ < size_, "JPEG: данные оборвались");
        // Нулевой байт после FF — вставка, FF — часть данных; любой другой —
        // маркер, а он посреди кода недопустим.
        LLM_CHECK_MSG(data_[pos_] == 0, "JPEG: маркер внутри данных скана");
        ++pos_;
      }
      acc_ = byte;
      count_ = 8;
    }
    --count_;
    return (acc_ >> count_) & 1;
  }
  int bits(int n) {
    int v = 0;
    for (int i = 0; i < n; ++i) v = (v << 1) | bit();
    return v;
  }
  void align() { count_ = 0; }
  std::size_t position() const { return pos_; }
  void set_position(std::size_t p) {
    pos_ = p;
    count_ = 0;
  }
  const uint8_t* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  const uint8_t* data_;
  std::size_t size_;
  std::size_t pos_;
  int acc_ = 0;
  int count_ = 0;
};

int decode_symbol(BitReader* in, const HuffTable& t) {
  int code = in->bit();
  int l = 1;
  while (l <= 16 && (t.maxcode[l] < 0 || code > t.maxcode[l])) {
    code = (code << 1) | in->bit();
    ++l;
  }
  LLM_CHECK_MSG(l <= 16, "JPEG: недопустимый код Хаффмана");
  return t.symbols[t.valptr[l] + code - t.mincode[l]];
}

// HUFF_EXTEND: s бит значения v -> число со знаком.
int extend(int v, int s) { return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v; }

// Арифметический сдвиг вправо без опоры на поведение компилятора.
int64_t shift_right(int64_t x, int n) {
  return x >= 0 ? (x >> n) : ~((~x) >> n);
}
int64_t descale(int64_t x, int n) {
  return shift_right(x + (static_cast<int64_t>(1) << (n - 1)), n);
}

// Таблица range_limit после IDCT (prepare_range_limit_table): индекс — 10 бит.
uint8_t post_idct_limit(int64_t value) {
  const int index = static_cast<int>(value & 1023);
  if (index < 128) return static_cast<uint8_t>(index + 128);
  if (index < 512) return 255;
  if (index < 896) return 0;
  return static_cast<uint8_t>(index - 896);
}

// jpeg_idct_islow (jidctint.c, CONST_BITS 13, PASS1_BITS 2).
void idct_islow(const int16_t* coef, const int* quant, uint8_t* out,
                int out_stride) {
  const int kConst = 13;
  const int kPass1 = 2;
  const int64_t f0541 = 4433, f1847 = 15137, f0765 = 6270, f1175 = 9633,
                f0298 = 2446, f2053 = 16819, f3072 = 25172, f1501 = 12299,
                f0899 = 7373, f2562 = 20995, f1961 = 16069, f0390 = 3196;
  int64_t work[64];
  for (int c = 0; c < 8; ++c) {
    const int16_t* in = coef + c;
    const int* q = quant + c;
    int64_t* ws = work + c;
    if (in[8] == 0 && in[16] == 0 && in[24] == 0 && in[32] == 0 &&
        in[40] == 0 && in[48] == 0 && in[56] == 0) {
      const int64_t dc = static_cast<int64_t>(in[0]) * q[0] * (1 << kPass1);
      for (int r = 0; r < 8; ++r) ws[r * 8] = dc;
      continue;
    }
    int64_t z2 = static_cast<int64_t>(in[16]) * q[16];
    int64_t z3 = static_cast<int64_t>(in[48]) * q[48];
    int64_t z1 = (z2 + z3) * f0541;
    int64_t tmp2 = z1 + z3 * -f1847;
    int64_t tmp3 = z1 + z2 * f0765;
    z2 = static_cast<int64_t>(in[0]) * q[0];
    z3 = static_cast<int64_t>(in[32]) * q[32];
    int64_t tmp0 = (z2 + z3) * (1 << kConst);
    int64_t tmp1 = (z2 - z3) * (1 << kConst);
    const int64_t tmp10 = tmp0 + tmp3;
    const int64_t tmp13 = tmp0 - tmp3;
    const int64_t tmp11 = tmp1 + tmp2;
    const int64_t tmp12 = tmp1 - tmp2;
    tmp0 = static_cast<int64_t>(in[56]) * q[56];
    tmp1 = static_cast<int64_t>(in[40]) * q[40];
    tmp2 = static_cast<int64_t>(in[24]) * q[24];
    tmp3 = static_cast<int64_t>(in[8]) * q[8];
    z1 = tmp0 + tmp3;
    z2 = tmp1 + tmp2;
    z3 = tmp0 + tmp2;
    int64_t z4 = tmp1 + tmp3;
    const int64_t z5 = (z3 + z4) * f1175;
    tmp0 *= f0298;
    tmp1 *= f2053;
    tmp2 *= f3072;
    tmp3 *= f1501;
    z1 *= -f0899;
    z2 *= -f2562;
    z3 *= -f1961;
    z4 *= -f0390;
    z3 += z5;
    z4 += z5;
    tmp0 += z1 + z3;
    tmp1 += z2 + z4;
    tmp2 += z2 + z3;
    tmp3 += z1 + z4;
    ws[0] = descale(tmp10 + tmp3, kConst - kPass1);
    ws[56] = descale(tmp10 - tmp3, kConst - kPass1);
    ws[8] = descale(tmp11 + tmp2, kConst - kPass1);
    ws[48] = descale(tmp11 - tmp2, kConst - kPass1);
    ws[16] = descale(tmp12 + tmp1, kConst - kPass1);
    ws[40] = descale(tmp12 - tmp1, kConst - kPass1);
    ws[24] = descale(tmp13 + tmp0, kConst - kPass1);
    ws[32] = descale(tmp13 - tmp0, kConst - kPass1);
  }
  for (int r = 0; r < 8; ++r) {
    const int64_t* ws = work + r * 8;
    uint8_t* o = out + r * out_stride;
    if (ws[1] == 0 && ws[2] == 0 && ws[3] == 0 && ws[4] == 0 && ws[5] == 0 &&
        ws[6] == 0 && ws[7] == 0) {
      const uint8_t dc = post_idct_limit(descale(ws[0], kPass1 + 3));
      for (int i = 0; i < 8; ++i) o[i] = dc;
      continue;
    }
    int64_t z2 = ws[2];
    int64_t z3 = ws[6];
    int64_t z1 = (z2 + z3) * f0541;
    int64_t tmp2 = z1 + z3 * -f1847;
    int64_t tmp3 = z1 + z2 * f0765;
    int64_t tmp0 = (ws[0] + ws[4]) * (1 << kConst);
    int64_t tmp1 = (ws[0] - ws[4]) * (1 << kConst);
    const int64_t tmp10 = tmp0 + tmp3;
    const int64_t tmp13 = tmp0 - tmp3;
    const int64_t tmp11 = tmp1 + tmp2;
    const int64_t tmp12 = tmp1 - tmp2;
    tmp0 = ws[7];
    tmp1 = ws[5];
    tmp2 = ws[3];
    tmp3 = ws[1];
    z1 = tmp0 + tmp3;
    z2 = tmp1 + tmp2;
    z3 = tmp0 + tmp2;
    int64_t z4 = tmp1 + tmp3;
    const int64_t z5 = (z3 + z4) * f1175;
    tmp0 *= f0298;
    tmp1 *= f2053;
    tmp2 *= f3072;
    tmp3 *= f1501;
    z1 *= -f0899;
    z2 *= -f2562;
    z3 *= -f1961;
    z4 *= -f0390;
    z3 += z5;
    z4 += z5;
    tmp0 += z1 + z3;
    tmp1 += z2 + z4;
    tmp2 += z2 + z3;
    tmp3 += z1 + z4;
    const int shift = kConst + kPass1 + 3;
    o[0] = post_idct_limit(descale(tmp10 + tmp3, shift));
    o[7] = post_idct_limit(descale(tmp10 - tmp3, shift));
    o[1] = post_idct_limit(descale(tmp11 + tmp2, shift));
    o[6] = post_idct_limit(descale(tmp11 - tmp2, shift));
    o[2] = post_idct_limit(descale(tmp12 + tmp1, shift));
    o[5] = post_idct_limit(descale(tmp12 - tmp1, shift));
    o[3] = post_idct_limit(descale(tmp13 + tmp0, shift));
    o[4] = post_idct_limit(descale(tmp13 - tmp0, shift));
  }
}

struct Plane {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> data;
  uint8_t at(int y, int x) const {
    return data[static_cast<std::size_t>(y) * width + x];
  }
};

// Приведение плоскости компоненты к размеру картинки (jdsample.c).
Plane upsample(const Plane& in, int hs, int vs, int out_w, int out_h) {
  Plane out;
  out.width = out_w;
  out.height = out_h;
  out.data.assign(static_cast<std::size_t>(out_w) * out_h, 0);
  const int dw = in.width;
  const int dh = in.height;
  const auto clamp_row = [&](int r) {
    return r < 0 ? 0 : (r >= dh ? dh - 1 : r);
  };
  const auto put = [&](int y, int x, int value) {
    if (y < out_h && x < out_w)
      out.data[static_cast<std::size_t>(y) * out_w + x] =
          static_cast<uint8_t>(value);
  };
  if (hs == 1 && vs == 1) {
    for (int y = 0; y < out_h; ++y)
      for (int x = 0; x < out_w; ++x) put(y, x, in.at(y, x));
  } else if (hs == 2 && vs == 1 && dw > 2) {
    // h2v1_fancy_upsample: 3/4 ближнего + 1/4 дальнего, чередующееся
    // округление.
    for (int y = 0; y < out_h; ++y) {
      const int first = in.at(y, 0);
      put(y, 0, first);
      put(y, 1, (first * 3 + in.at(y, 1) + 2) >> 2);
      for (int x = 1; x < dw - 1; ++x) {
        const int v = in.at(y, x) * 3;
        put(y, 2 * x, (v + in.at(y, x - 1) + 1) >> 2);
        put(y, 2 * x + 1, (v + in.at(y, x + 1) + 2) >> 2);
      }
      const int last = in.at(y, dw - 1);
      put(y, 2 * (dw - 1), (last * 3 + in.at(y, dw - 2) + 1) >> 2);
      put(y, 2 * (dw - 1) + 1, last);
    }
  } else if (hs == 1 && vs == 2) {
    // h1v2_fancy_upsample.
    for (int oy = 0; oy < out_h; ++oy) {
      const int r = oy / 2;
      const int v = oy % 2;
      const int other = clamp_row(v == 0 ? r - 1 : r + 1);
      const int bias = v == 0 ? 1 : 2;
      for (int x = 0; x < out_w; ++x)
        put(oy, x, (in.at(r, x) * 3 + in.at(other, x) + bias) >> 2);
    }
  } else if (hs == 2 && vs == 2 && dw > 2) {
    // h2v2_fancy_upsample: 9/16, 3/16, 3/16, 1/16.
    for (int oy = 0; oy < out_h; ++oy) {
      const int r = oy / 2;
      const int v = oy % 2;
      const int other = clamp_row(v == 0 ? r - 1 : r + 1);
      const auto colsum = [&](int x) {
        return in.at(r, x) * 3 + in.at(other, x);
      };
      int last = 0;
      int thiscol = colsum(0);
      int next = colsum(1);
      put(oy, 0, (thiscol * 4 + 8) >> 4);
      put(oy, 1, (thiscol * 3 + next + 7) >> 4);
      last = thiscol;
      thiscol = next;
      for (int x = 1; x < dw - 1; ++x) {
        next = colsum(x + 1);
        put(oy, 2 * x, (thiscol * 3 + last + 8) >> 4);
        put(oy, 2 * x + 1, (thiscol * 3 + next + 7) >> 4);
        last = thiscol;
        thiscol = next;
      }
      put(oy, 2 * (dw - 1), (thiscol * 3 + last + 8) >> 4);
      put(oy, 2 * (dw - 1) + 1, (thiscol * 4 + 7) >> 4);
    }
  } else {
    // Повтор (h2v1_upsample, h2v2_upsample, int_upsample).
    for (int y = 0; y < out_h; ++y)
      for (int x = 0; x < out_w; ++x) put(y, x, in.at(y / vs, x / hs));
  }
  return out;
}

struct Decoder {
  const uint8_t* data;
  std::size_t size;
  std::size_t pos = 2;

  int width = 0;
  int height = 0;
  int max_h = 1;
  int max_v = 1;
  int mcus_x = 0;
  int mcus_y = 0;
  bool progressive = false;
  bool have_frame = false;
  bool saw_jfif = false;
  bool saw_adobe = false;
  int adobe_transform = 0;
  int restart_interval = 0;
  int quant[4][64];
  bool quant_present[4] = {false, false, false, false};
  HuffTable dc_tables[4];
  HuffTable ac_tables[4];
  std::vector<Component> comps;
  unsigned eob_run = 0;

  Decoder(const uint8_t* d, std::size_t s) : data(d), size(s) {
    std::memset(quant, 0, sizeof(quant));
  }

  int u8(std::size_t at) const {
    LLM_CHECK_MSG(at < size, "JPEG: данные оборвались");
    return data[at];
  }
  int u16(std::size_t at) const { return (u8(at) << 8) | u8(at + 1); }

  void parse_frame(std::size_t at, int length, int marker) {
    LLM_CHECK_MSG(!have_frame, "JPEG: два кадра в одном файле");
    LLM_CHECK_MSG(marker == 0xC0 || marker == 0xC1 || marker == 0xC2,
                  "JPEG: режим SOF" << (marker - 0xC0)
                                    << " не поддержан (нужен последовательный "
                                       "или прогрессивный Хаффман)");
    LLM_CHECK_MSG(length >= 8, "JPEG: короткий SOF");
    LLM_CHECK_MSG(u8(at) == 8,
                  "JPEG: глубина " << u8(at) << " бит не поддержана");
    height = u16(at + 1);
    width = u16(at + 3);
    const int n = u8(at + 5);
    LLM_CHECK_MSG(width >= 1 && height >= 1, "JPEG: размер "
                                                 << width << "x" << height
                                                 << " (DNL не поддержан)");
    LLM_CHECK_MSG(static_cast<int64_t>(width) * height <= (1 << 28),
                  "JPEG: слишком большая картинка");
    LLM_CHECK_MSG(n == 1 || n == 3,
                  "JPEG: компонент " << n << " (нужен 1 или 3)");
    LLM_CHECK_MSG(length == 6 + 3 * n, "JPEG: длина SOF");
    progressive = marker == 0xC2;
    comps.assign(static_cast<std::size_t>(n), Component());
    for (int i = 0; i < n; ++i) {
      Component& c = comps[static_cast<std::size_t>(i)];
      c.id = u8(at + 6 + 3 * i);
      c.h = u8(at + 7 + 3 * i) >> 4;
      c.v = u8(at + 7 + 3 * i) & 15;
      c.quant_id = u8(at + 8 + 3 * i);
      LLM_CHECK_MSG(
          c.h >= 1 && c.h <= 4 && c.v >= 1 && c.v <= 4 && c.quant_id <= 3,
          "JPEG: параметры компоненты");
      max_h = std::max(max_h, c.h);
      max_v = std::max(max_v, c.v);
    }
    mcus_x = (width + 8 * max_h - 1) / (8 * max_h);
    mcus_y = (height + 8 * max_v - 1) / (8 * max_v);
    for (Component& c : comps) {
      LLM_CHECK_MSG(max_h % c.h == 0 && max_v % c.v == 0,
                    "JPEG: дробная передискретизация не поддержана");
      c.width = (width * c.h + max_h - 1) / max_h;
      c.height = (height * c.v + max_v - 1) / max_v;
      c.stride_blocks = mcus_x * c.h;
      c.rows_blocks = mcus_y * c.v;
      c.coef.assign(
          static_cast<std::size_t>(c.stride_blocks) * c.rows_blocks * 64, 0);
    }
    have_frame = true;
  }

  void parse_dqt(std::size_t at, int length) {
    std::size_t end = at + static_cast<std::size_t>(length);
    while (at < end) {
      const int pq = u8(at) >> 4;
      const int tq = u8(at) & 15;
      LLM_CHECK_MSG(pq <= 1 && tq <= 3, "JPEG: DQT");
      ++at;
      for (int i = 0; i < 64; ++i) {
        quant[tq][kNatural[i]] = pq ? u16(at) : u8(at);
        at += pq ? 2 : 1;
      }
      quant_present[tq] = true;
    }
    LLM_CHECK_MSG(at == end, "JPEG: длина DQT");
  }

  void parse_dht(std::size_t at, int length) {
    std::size_t end = at + static_cast<std::size_t>(length);
    while (at < end) {
      const int tc = u8(at) >> 4;
      const int th = u8(at) & 15;
      LLM_CHECK_MSG(tc <= 1 && th <= 3, "JPEG: DHT");
      ++at;
      HuffTable t;
      int total = 0;
      for (int l = 1; l <= 16; ++l) {
        t.counts[l] = u8(at + l - 1);
        total += t.counts[l];
      }
      at += 16;
      LLM_CHECK_MSG(total <= 256, "JPEG: слишком много кодов в DHT");
      for (int i = 0; i < total; ++i)
        t.symbols[i] = static_cast<uint8_t>(u8(at + i));
      at += static_cast<std::size_t>(total);
      t.build();
      (tc == 0 ? dc_tables : ac_tables)[th] = t;
    }
    LLM_CHECK_MSG(at == end, "JPEG: длина DHT");
  }

  // --- разбор скана ---

  void block_baseline(BitReader* in, Component* c, int16_t* block) {
    const HuffTable& dc = dc_tables[c->dc_table];
    const HuffTable& ac = ac_tables[c->ac_table];
    LLM_CHECK_MSG(dc.present && ac.present, "JPEG: нет таблицы Хаффмана скана");
    int s = decode_symbol(in, dc);
    LLM_CHECK_MSG(s <= 16, "JPEG: размер DC");
    const int diff = s ? extend(in->bits(s), s) : 0;
    c->dc_pred += diff;
    block[0] = static_cast<int16_t>(c->dc_pred);
    for (int k = 1; k < 64; ++k) {
      const int rs = decode_symbol(in, ac);
      const int r = rs >> 4;
      s = rs & 15;
      if (s == 0) {
        if (r != 15) break;
        k += 15;
      } else {
        k += r;
        LLM_CHECK_MSG(k < 64, "JPEG: коэффициент за блоком");
        block[kNatural[k]] = static_cast<int16_t>(extend(in->bits(s), s));
      }
    }
  }

  void block_dc_first(BitReader* in, Component* c, int16_t* block, int al) {
    const HuffTable& dc = dc_tables[c->dc_table];
    LLM_CHECK_MSG(dc.present, "JPEG: нет таблицы DC");
    const int s = decode_symbol(in, dc);
    LLM_CHECK_MSG(s <= 16, "JPEG: размер DC");
    const int diff = s ? extend(in->bits(s), s) : 0;
    c->dc_pred += diff;
    block[0] = static_cast<int16_t>(c->dc_pred * (1 << al));
  }

  void block_dc_refine(BitReader* in, int16_t* block, int al) {
    if (in->bit()) block[0] = static_cast<int16_t>(block[0] | (1 << al));
  }

  void block_ac_first(BitReader* in, Component* c, int16_t* block, int ss,
                      int se, int al) {
    const HuffTable& ac = ac_tables[c->ac_table];
    LLM_CHECK_MSG(ac.present, "JPEG: нет таблицы AC");
    if (eob_run > 0) {
      --eob_run;
      return;
    }
    for (int k = ss; k <= se; ++k) {
      const int rs = decode_symbol(in, ac);
      int r = rs >> 4;
      const int s = rs & 15;
      if (s) {
        k += r;
        LLM_CHECK_MSG(k < 64, "JPEG: коэффициент за блоком");
        block[kNatural[k]] =
            static_cast<int16_t>(extend(in->bits(s), s) * (1 << al));
      } else if (r == 15) {
        k += 15;
      } else {
        eob_run = 1u << r;
        if (r) eob_run += static_cast<unsigned>(in->bits(r));
        --eob_run;
        break;
      }
    }
  }

  void block_ac_refine(BitReader* in, Component* c, int16_t* block, int ss,
                       int se, int al) {
    const HuffTable& ac = ac_tables[c->ac_table];
    LLM_CHECK_MSG(ac.present, "JPEG: нет таблицы AC");
    const int p1 = 1 << al;
    const int m1 = -(1 << al);
    int k = ss;
    const auto refine = [&](int16_t* coef) {
      if (in->bit()) {
        // У libjpeg здесь ещё проверка «бит уже поставлен» — она нужна только
        // при приостановке чтения и повторе блока; у нас чтение не прерывается.
        *coef = static_cast<int16_t>(*coef + (*coef >= 0 ? p1 : m1));
      }
    };
    if (eob_run == 0) {
      for (; k <= se; ++k) {
        const int rs = decode_symbol(in, ac);
        int r = rs >> 4;
        int s = rs & 15;
        if (s) {
          LLM_CHECK_MSG(s == 1, "JPEG: размер нового коэффициента не 1");
          s = in->bit() ? p1 : m1;
        } else if (r != 15) {
          eob_run = 1u << r;
          if (r) eob_run += static_cast<unsigned>(in->bits(r));
          break;
        }
        do {
          int16_t* coef = block + kNatural[k];
          if (*coef != 0) {
            refine(coef);
          } else {
            if (--r < 0) break;
          }
          ++k;
        } while (k <= se);
        if (s) {
          LLM_CHECK_MSG(k < 64, "JPEG: коэффициент за блоком");
          block[kNatural[k]] = static_cast<int16_t>(s);
        }
      }
    }
    if (eob_run > 0) {
      for (; k <= se; ++k) {
        int16_t* coef = block + kNatural[k];
        if (*coef != 0) refine(coef);
      }
      --eob_run;
    }
  }

  // Ищет маркер RSTn там, где его ждёт скан.
  void restart(BitReader* in, int* expected) {
    in->align();
    std::size_t p = in->position();
    LLM_CHECK_MSG(p < size && data[p] == 0xFF, "JPEG: ждали маркер RST");
    while (p < size && data[p] == 0xFF) ++p;
    LLM_CHECK_MSG(p < size && data[p] == 0xD0 + (*expected & 7),
                  "JPEG: не тот маркер RST");
    in->set_position(p + 1);
    *expected = (*expected + 1) & 7;
    for (Component& c : comps) c.dc_pred = 0;
    eob_run = 0;
  }

  void decode_scan(std::size_t at, int length) {
    LLM_CHECK_MSG(have_frame, "JPEG: SOS до SOF");
    const int n = u8(at);
    LLM_CHECK_MSG(
        n >= 1 && n <= static_cast<int>(comps.size()) && length == 4 + 2 * n,
        "JPEG: SOS");
    std::vector<Component*> scan;
    for (int i = 0; i < n; ++i) {
      const int id = u8(at + 1 + 2 * i);
      const int tables = u8(at + 2 + 2 * i);
      Component* found = nullptr;
      for (Component& c : comps)
        if (c.id == id) found = &c;
      LLM_CHECK_MSG(found != nullptr,
                    "JPEG: компонента " << id << " нет в кадре");
      found->dc_table = tables >> 4;
      found->ac_table = tables & 15;
      LLM_CHECK_MSG(found->dc_table <= 3 && found->ac_table <= 3, "JPEG: SOS");
      scan.push_back(found);
      if (!found->latched) {
        LLM_CHECK_MSG(quant_present[found->quant_id],
                      "JPEG: нет таблицы квантования " << found->quant_id);
        std::memcpy(found->quant, quant[found->quant_id], sizeof(found->quant));
        found->latched = true;
      }
    }
    const int ss = u8(at + 1 + 2 * n);
    const int se = u8(at + 2 + 2 * n);
    const int ah = u8(at + 3 + 2 * n) >> 4;
    const int al = u8(at + 3 + 2 * n) & 15;
    if (!progressive) {
      LLM_CHECK_MSG(ss == 0 && se == 63 && ah == 0 && al == 0, "JPEG: SOS");
    } else {
      LLM_CHECK_MSG(ss <= se && se <= 63 && al <= 13, "JPEG: SOS");
      if (ss == 0) {
        LLM_CHECK_MSG(se == 0, "JPEG: DC и AC в одном скане");
      } else {
        LLM_CHECK_MSG(n == 1, "JPEG: AC-скан с несколькими компонентами");
      }
    }
    for (Component* c : scan) c->dc_pred = 0;
    eob_run = 0;

    BitReader in(data, size, at + static_cast<std::size_t>(length));
    int mcus_row = 0;
    int mcus_col = 0;
    if (n == 1) {
      mcus_row = (scan[0]->width + 7) / 8;
      mcus_col = (scan[0]->height + 7) / 8;
    } else {
      mcus_row = mcus_x;
      mcus_col = mcus_y;
    }
    int to_go = restart_interval;
    int expected_rst = 0;
    for (int my = 0; my < mcus_col; ++my) {
      for (int mx = 0; mx < mcus_row; ++mx) {
        if (restart_interval) {
          if (to_go == 0) {
            restart(&in, &expected_rst);
            to_go = restart_interval;
          }
          --to_go;
        }
        for (Component* c : scan) {
          const int bh = n == 1 ? 1 : c->h;
          const int bv = n == 1 ? 1 : c->v;
          for (int v = 0; v < bv; ++v) {
            for (int h = 0; h < bh; ++h) {
              const int bx = n == 1 ? mx : mx * c->h + h;
              const int by = n == 1 ? my : my * c->v + v;
              int16_t* block =
                  &c->coef[(static_cast<std::size_t>(by) * c->stride_blocks +
                            bx) *
                           64];
              if (!progressive) {
                block_baseline(&in, c, block);
              } else if (ss == 0) {
                if (ah == 0)
                  block_dc_first(&in, c, block, al);
                else
                  block_dc_refine(&in, block, al);
              } else if (ah == 0) {
                block_ac_first(&in, c, block, ss, se, al);
              } else {
                block_ac_refine(&in, c, block, ss, se, al);
              }
            }
          }
        }
      }
    }
    pos = in.position();
  }

  void parse() {
    LLM_CHECK_MSG(size >= 4 && data[0] == 0xFF && data[1] == 0xD8,
                  "JPEG: нет SOI");
    bool scanned = false;
    for (;;) {
      // К следующему маркеру: пропустить мусор и добивку 0xFF.
      while (pos < size && data[pos] != 0xFF) ++pos;
      while (pos < size && data[pos] == 0xFF) ++pos;
      LLM_CHECK_MSG(pos < size, "JPEG: нет маркера EOI");
      const int marker = data[pos++];
      if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7)) continue;
      if (marker == 0xD8 || marker == 0x01) continue;
      if (marker == 0xD9) break;
      const int length = u16(pos);
      LLM_CHECK_MSG(
          length >= 2 && pos + static_cast<std::size_t>(length) <= size,
          "JPEG: длина сегмента");
      const std::size_t body = pos + 2;
      const int body_length = length - 2;
      if (marker == 0xE0 && body_length >= 5 &&
          std::memcmp(data + body, "JFIF", 5) == 0) {
        saw_jfif = true;
      } else if (marker == 0xEE && body_length >= 12 &&
                 std::memcmp(data + body, "Adobe", 5) == 0) {
        saw_adobe = true;
        adobe_transform = data[body + 11];
      } else if (marker == 0xDB) {
        parse_dqt(body, body_length);
      } else if (marker == 0xC4) {
        parse_dht(body, body_length);
      } else if (marker == 0xDD) {
        LLM_CHECK_MSG(body_length == 2, "JPEG: DRI");
        restart_interval = u16(body);
      } else if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 &&
                 marker != 0xC8 && marker != 0xCC) {
        parse_frame(body, body_length, marker);
      } else if (marker == 0xDA) {
        decode_scan(body, body_length);
        scanned = true;
        continue;  // pos уже за данными скана
      }
      pos += static_cast<std::size_t>(length);
    }
    LLM_CHECK_MSG(have_frame && scanned, "JPEG: нет кадра или данных");
  }

  Image reconstruct() {
    std::vector<Plane> planes;
    for (Component& c : comps) {
      LLM_CHECK_MSG(c.latched,
                    "JPEG: компонента не встретилась ни в одном скане");
      Plane full;
      full.width = c.stride_blocks * 8;
      full.height = c.rows_blocks * 8;
      full.data.assign(static_cast<std::size_t>(full.width) * full.height, 0);
      for (int by = 0; by < c.rows_blocks; ++by)
        for (int bx = 0; bx < c.stride_blocks; ++bx)
          idct_islow(
              &c.coef[(static_cast<std::size_t>(by) * c.stride_blocks + bx) *
                      64],
              c.quant,
              &full.data[static_cast<std::size_t>(by) * 8 * full.width +
                         bx * 8],
              full.width);
      // Обрезка до реального размера прореженной плоскости: за ним ничего не
      // читается (края повторяются, а не берут добивку).
      Plane cut;
      cut.width = c.width;
      cut.height = c.height;
      cut.data.resize(static_cast<std::size_t>(c.width) * c.height);
      for (int y = 0; y < c.height; ++y)
        std::memcpy(&cut.data[static_cast<std::size_t>(y) * c.width],
                    &full.data[static_cast<std::size_t>(y) * full.width],
                    static_cast<std::size_t>(c.width));
      planes.push_back(upsample(cut, max_h / c.h, max_v / c.v, width, height));
    }
    Image image;
    image.height = height;
    image.width = width;
    image.rgb.assign(static_cast<std::size_t>(width) * height * 3, 0);
    if (comps.size() == 1) {
      for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i)
        image.rgb[i * 3] = image.rgb[i * 3 + 1] = image.rgb[i * 3 + 2] =
            planes[0].data[i];
      return image;
    }
    // Цветовое пространство как в default_decompress_parms: JFIF — YCbCr; Adobe
    // говорит сам; иначе по идентификаторам компонент (R, G, B — RGB).
    bool ycc = true;
    if (saw_jfif) {
      ycc = true;
    } else if (saw_adobe) {
      ycc = adobe_transform != 0;
    } else if (comps[0].id == 'R' && comps[1].id == 'G' && comps[2].id == 'B') {
      ycc = false;
    }
    if (!ycc) {
      for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i)
        for (int c = 0; c < 3; ++c)
          image.rgb[i * 3 + c] = planes[static_cast<std::size_t>(c)].data[i];
      return image;
    }
    // build_ycc_rgb_table: 16 двоичных знаков.
    const int bits = 16;
    const int64_t half = static_cast<int64_t>(1) << (bits - 1);
    const auto fix = [&](double x) {
      return static_cast<int64_t>(x * static_cast<double>(1 << bits) + 0.5);
    };
    int cr_r[256];
    int cb_b[256];
    int64_t cr_g[256];
    int64_t cb_g[256];
    for (int i = 0, x = -128; i < 256; ++i, ++x) {
      cr_r[i] = static_cast<int>(shift_right(fix(1.40200) * x + half, bits));
      cb_b[i] = static_cast<int>(shift_right(fix(1.77200) * x + half, bits));
      cr_g[i] = -fix(0.71414) * x;
      cb_g[i] = -fix(0.34414) * x + half;
    }
    const auto limit = [](int v) {
      return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
    };
    for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i) {
      const int y = planes[0].data[i];
      const int cb = planes[1].data[i];
      const int cr = planes[2].data[i];
      image.rgb[i * 3] = limit(y + cr_r[cr]);
      image.rgb[i * 3 + 1] =
          limit(y + static_cast<int>(shift_right(cb_g[cb] + cr_g[cr], bits)));
      image.rgb[i * 3 + 2] = limit(y + cb_b[cb]);
    }
    return image;
  }
};

}  // namespace

Image decode_jpeg(const uint8_t* data, std::size_t size) {
  Decoder decoder(data, size);
  decoder.parse();
  return decoder.reconstruct();
}

}  // namespace image
}  // namespace llm
