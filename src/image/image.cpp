#include "image/image.h"

#include <fstream>
#include <iterator>

#include "core/check.h"

namespace llm {
namespace image {

Tensor to_chw_tensor(const Image& image) {
  LLM_CHECK_MSG(image.height >= 1 && image.width >= 1 &&
                    image.rgb.size() == static_cast<std::size_t>(
                                            image.height * image.width * 3),
                "картинка " << image.height << "x" << image.width
                            << " неверного размера");
  Tensor out = Tensor::uninitialized(Shape({3, image.height, image.width}));
  const int64_t plane = image.height * image.width;
  for (int64_t i = 0; i < plane; ++i) {
    for (int64_t c = 0; c < 3; ++c) {
      out.data()[c * plane + i] =
          static_cast<float>(image.rgb[static_cast<std::size_t>(i * 3 + c)]);
    }
  }
  return out;
}

Image decode_image(const uint8_t* data, std::size_t size) {
  if (size >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' &&
      data[3] == 'G') {
    return decode_png(data, size);
  }
  if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8) {
    return decode_jpeg(data, size);
  }
  LLM_CHECK_MSG(false, "формат картинки не распознан: ни PNG, ни JPEG");
  return Image();
}

Image load_image(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
  return decode_image(bytes.data(), bytes.size());
}

}  // namespace image
}  // namespace llm
