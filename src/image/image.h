// Картинка в памяти и её приведение к виду, который ждут зрительные башни.
//
// Image — всегда RGB, 8 бит на канал, строки подряд, внутри строки пиксели
// подряд (R, G, B). Ровно это отдаёт PIL после convert("RGB"), и ровно на этом
// работают процессоры изображений transformers (они сначала переводят в RGB).
//
// Источники (прочитаны): Resample.c из Pillow (ресайз), jidctint.c, jdsample.c,
// jdcolor.c, jdhuff.c, jdphuff.c из libjpeg-turbo (JPEG), спецификация PNG и
// RFC 1950/1951 (zlib). Числа повторяют именно эти реализации, потому что
// процессоры моделей обучены на выходе PIL, а не на «любом разумном» ресайзе.

#ifndef LLM_IMAGE_IMAGE_H_
#define LLM_IMAGE_IMAGE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.h"

namespace llm {
namespace image {

struct Image {
  int64_t height = 0;
  int64_t width = 0;
  std::vector<uint8_t> rgb;  // height * width * 3

  bool operator==(const Image& other) const {
    return height == other.height && width == other.width && rgb == other.rgb;
  }
};

// Ядро ресайза PIL: BILINEAR (resample=2) и BICUBIC (resample=3, a = -0.5).
enum class ResizeFilter { kBilinear, kBicubic };

// Image.resize((width, height), resample) из Pillow, без reducing_gap и box.
// Совпадает с Pillow бит в бит: коэффициенты в double, затем в целых с 22
// двоичными разрядами, два прохода (горизонталь, затем вертикаль — или
// наоборот при сильном сжатии по высоте), промежуточный результат округляется
// до восьми бит. При уменьшении ядро растягивается (сглаживание).
Image resize(const Image& source, int64_t height, int64_t width,
             ResizeFilter filter);

// Декодеры. Все отказывают на повреждённых или неподдержанных файлах с
// понятным сообщением, а не возвращают мусор.
//   PNG:  все цветовые типы, глубины 1, 2, 4, 8, чересстрочность Adam7; альфа
//         отбрасывается (как convert("RGB") у PIL), 16 бит не поддержаны.
//   JPEG: базовый и прогрессивный, Хаффман, 8 бит, 1 или 3 компоненты, любая
//         передискретизация цвета; арифметическое кодирование, 12 бит и CMYK не
//         поддержаны. Результат совпадает с libjpeg-turbo (IDCT islow,
//         «красивая» передискретизация, целочисленный YCbCr -> RGB).
Image decode_png(const uint8_t* data, std::size_t size);
Image decode_jpeg(const uint8_t* data, std::size_t size);
// Формат определяется по первым байтам.
Image decode_image(const uint8_t* data, std::size_t size);
Image load_image(const std::string& path);

// Картинка как (3, высота, ширина), значения 0..255 во float: так их принимают
// patchify_image / siglip_patchify / patchify_square.
Tensor to_chw_tensor(const Image& image);

// zlib (RFC 1950): все три вида блоков deflate, проверка Adler-32.
std::vector<uint8_t> zlib_inflate(const uint8_t* data, std::size_t size,
                                  std::size_t expected_size);

}  // namespace image
}  // namespace llm

#endif  // LLM_IMAGE_IMAGE_H_
