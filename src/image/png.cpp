// PNG: чанки с проверкой CRC-32, склейка IDAT, zlib, обратные фильтры строк,
// Adam7, перевод в RGB. Альфа отбрасывается, как у Image.convert("RGB") в PIL
// (смешения с фоном нет), а глубины 1/2/4 у серого растягиваются на 0..255
// (множитель 255 / (2^d - 1): у PIL unpackL2/unpackL4).

#include <cstring>

#include "core/check.h"
#include "image/image.h"

namespace llm {
namespace image {

namespace {

uint32_t crc32(const uint8_t* data, std::size_t size) {
  static uint32_t table[256];
  static bool ready = false;
  if (!ready) {
    for (uint32_t n = 0; n < 256; ++n) {
      uint32_t c = n;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[n] = c;
    }
    ready = true;
  }
  uint32_t c = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < size; ++i)
    c = table[(c ^ data[i]) & 0xFF] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

uint32_t be32(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | p[3];
}

int paeth(int a, int b, int c) {
  const int p = a + b - c;
  const int pa = p > a ? p - a : a - p;
  const int pb = p > b ? p - b : b - p;
  const int pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

}  // namespace

Image decode_png(const uint8_t* data, std::size_t size) {
  static const uint8_t kSignature[8] = {0x89, 'P',  'N',  'G',
                                        0x0D, 0x0A, 0x1A, 0x0A};
  LLM_CHECK_MSG(size >= 8 && std::memcmp(data, kSignature, 8) == 0,
                "PNG: нет сигнатуры");
  std::size_t at = 8;
  int64_t width = 0;
  int64_t height = 0;
  int depth = 0;
  int color = 0;
  int interlace = 0;
  bool have_header = false;
  bool ended = false;
  std::vector<uint8_t> palette;
  std::vector<uint8_t> compressed;
  while (at + 12 <= size && !ended) {
    const uint32_t length = be32(data + at);
    LLM_CHECK_MSG(length <= size - at - 12, "PNG: чанк длиннее файла");
    const uint8_t* type = data + at + 4;
    const uint8_t* body = data + at + 8;
    LLM_CHECK_MSG(crc32(type, length + 4) == be32(body + length),
                  "PNG: контрольная сумма чанка "
                      << std::string(reinterpret_cast<const char*>(type), 4));
    const std::string name(reinterpret_cast<const char*>(type), 4);
    if (name == "IHDR") {
      LLM_CHECK_MSG(length == 13 && !have_header, "PNG: плохой IHDR");
      width = be32(body);
      height = be32(body + 4);
      depth = body[8];
      color = body[9];
      LLM_CHECK_MSG(body[10] == 0 && body[11] == 0,
                    "PNG: способ сжатия или фильтрации не 0");
      interlace = body[12];
      LLM_CHECK_MSG(interlace == 0 || interlace == 1, "PNG: чересстрочность");
      have_header = true;
      LLM_CHECK_MSG(width >= 1 && height >= 1 && width <= 65535 &&
                        height <= 65535 &&
                        width * height <= (static_cast<int64_t>(1) << 28),
                    "PNG: размер " << width << "x" << height);
      const bool depth_ok =
          (color == 0 && (depth == 1 || depth == 2 || depth == 4 ||
                          depth == 8 || depth == 16)) ||
          ((color == 2 || color == 4 || color == 6) &&
           (depth == 8 || depth == 16)) ||
          (color == 3 &&
           (depth == 1 || depth == 2 || depth == 4 || depth == 8));
      LLM_CHECK_MSG(depth_ok,
                    "PNG: тип цвета " << color << " с глубиной " << depth);
      LLM_CHECK_MSG(depth != 16, "PNG: глубина 16 бит не поддержана");
    } else if (name == "PLTE") {
      LLM_CHECK_MSG(length % 3 == 0 && length >= 3 && length <= 768,
                    "PNG: PLTE");
      palette.assign(body, body + length);
    } else if (name == "IDAT") {
      LLM_CHECK_MSG(have_header, "PNG: IDAT до IHDR");
      compressed.insert(compressed.end(), body, body + length);
    } else if (name == "IEND") {
      ended = true;
    } else {
      // Критичные (заглавная первая буква) незнакомые чанки читать нельзя.
      LLM_CHECK_MSG((type[0] & 0x20) != 0 || name == "tRNS",
                    "PNG: незнакомый критичный чанк " << name);
    }
    at += 12 + length;
  }
  LLM_CHECK_MSG(have_header && ended && !compressed.empty(),
                "PNG: нет IHDR, IDAT или IEND");
  LLM_CHECK_MSG(color != 3 || !palette.empty(), "PNG: нет палитры");

  int channels = 1;
  if (color == 2) channels = 3;
  if (color == 4) channels = 2;
  if (color == 6) channels = 4;
  const int bits_per_pixel = channels * depth;
  const int filter_bytes = bits_per_pixel >= 8 ? bits_per_pixel / 8 : 1;

  // Проходы: у обычного изображения один, у Adam7 семь.
  struct Pass {
    int x0, y0, dx, dy;
  };
  static const Pass kAdam7[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8},
                                 {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2},
                                 {0, 1, 1, 2}};
  static const Pass kPlain[1] = {{0, 0, 1, 1}};
  const Pass* passes = interlace ? kAdam7 : kPlain;
  const int pass_count = interlace ? 7 : 1;

  std::size_t expected = 0;
  for (int p = 0; p < pass_count; ++p) {
    const int64_t pw = (width - passes[p].x0 + passes[p].dx - 1) / passes[p].dx;
    const int64_t ph =
        (height - passes[p].y0 + passes[p].dy - 1) / passes[p].dy;
    if (pw <= 0 || ph <= 0) continue;
    expected += static_cast<std::size_t>(ph) *
                (1 + static_cast<std::size_t>((pw * bits_per_pixel + 7) / 8));
  }
  const std::vector<uint8_t> raw =
      zlib_inflate(compressed.data(), compressed.size(), expected);

  Image image;
  image.height = height;
  image.width = width;
  image.rgb.assign(static_cast<std::size_t>(height * width * 3), 0);

  std::size_t cursor = 0;
  for (int p = 0; p < pass_count; ++p) {
    const int64_t pw = (width - passes[p].x0 + passes[p].dx - 1) / passes[p].dx;
    const int64_t ph =
        (height - passes[p].y0 + passes[p].dy - 1) / passes[p].dy;
    if (pw <= 0 || ph <= 0) continue;
    const std::size_t stride =
        static_cast<std::size_t>((pw * bits_per_pixel + 7) / 8);
    std::vector<uint8_t> previous(stride, 0);
    std::vector<uint8_t> line(stride, 0);
    for (int64_t y = 0; y < ph; ++y) {
      const int filter = raw[cursor++];
      LLM_CHECK_MSG(filter <= 4, "PNG: тип фильтра строки " << filter);
      for (std::size_t i = 0; i < stride; ++i) {
        const int x = raw[cursor + i];
        const int a = i >= static_cast<std::size_t>(filter_bytes)
                          ? line[i - filter_bytes]
                          : 0;
        const int b = previous[i];
        const int c = i >= static_cast<std::size_t>(filter_bytes)
                          ? previous[i - filter_bytes]
                          : 0;
        int value = 0;
        switch (filter) {
          case 0:
            value = x;
            break;
          case 1:
            value = x + a;
            break;
          case 2:
            value = x + b;
            break;
          case 3:
            value = x + ((a + b) >> 1);
            break;
          default:
            value = x + paeth(a, b, c);
            break;
        }
        line[i] = static_cast<uint8_t>(value & 0xFF);
      }
      cursor += stride;
      for (int64_t x = 0; x < pw; ++x) {
        uint8_t r = 0;
        uint8_t g = 0;
        uint8_t b = 0;
        if (depth == 8) {
          const uint8_t* px = &line[static_cast<std::size_t>(x) * channels];
          if (color == 0 || color == 4) {
            r = g = b = px[0];
          } else if (color == 3) {
            const std::size_t k = static_cast<std::size_t>(px[0]) * 3;
            LLM_CHECK_MSG(k + 2 < palette.size(),
                          "PNG: индекс палитры вне PLTE");
            r = palette[k];
            g = palette[k + 1];
            b = palette[k + 2];
          } else {
            r = px[0];
            g = px[1];
            b = px[2];
          }
        } else {
          const int bit = static_cast<int>(x) * depth;
          const int shift = 8 - depth - (bit & 7);
          const int value =
              (line[static_cast<std::size_t>(bit >> 3)] >> shift) &
              ((1 << depth) - 1);
          if (color == 3) {
            const std::size_t k = static_cast<std::size_t>(value) * 3;
            LLM_CHECK_MSG(k + 2 < palette.size(),
                          "PNG: индекс палитры вне PLTE");
            r = palette[k];
            g = palette[k + 1];
            b = palette[k + 2];
          } else {
            r = g = b = static_cast<uint8_t>(value * 255 / ((1 << depth) - 1));
          }
        }
        const int64_t ox = passes[p].x0 + x * passes[p].dx;
        const int64_t oy = passes[p].y0 + y * passes[p].dy;
        uint8_t* o =
            &image.rgb[static_cast<std::size_t>((oy * width + ox) * 3)];
        o[0] = r;
        o[1] = g;
        o[2] = b;
      }
      previous = line;
    }
  }
  return image;
}

}  // namespace image
}  // namespace llm
