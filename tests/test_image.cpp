// Картинки: ресайз как у Pillow, декодеры PNG и JPEG как у zlib и
// libjpeg-turbo. Ожидаемые пиксели получены настоящим Pillow
// (tests/data/make_image_fixtures.py), поэтому сверка идёт бит в бит, а не
// «похоже».

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "image/image.h"
#include "image_fixtures.h"
#include "nn/image_input.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::image::Image;
using llm::image::ResizeFilter;

std::vector<uint8_t> unhex(const char* text) {
  std::vector<uint8_t> out;
  const auto digit = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
  for (const char* p = text; p[0] != 0; p += 2)
    out.push_back(static_cast<uint8_t>(digit(p[0]) * 16 + digit(p[1])));
  return out;
}

Image from_hex(int64_t h, int64_t w, const char* text) {
  Image image;
  image.height = h;
  image.width = w;
  image.rgb = unhex(text);
  LLM_CHECK_EQ(static_cast<int64_t>(image.rgb.size()), h * w * 3);
  return image;
}

void expect_same(const Image& got, int64_t h, int64_t w, const char* want_hex,
                 const char* what) {
  LLM_CHECK_EQ(got.height, h);
  LLM_CHECK_EQ(got.width, w);
  const std::vector<uint8_t> want = unhex(want_hex);
  LLM_CHECK_EQ(static_cast<int64_t>(want.size()), h * w * 3);
  int64_t wrong = 0;
  int64_t first = -1;
  for (int64_t i = 0; i < h * w * 3; ++i) {
    if (got.rgb[static_cast<std::size_t>(i)] !=
        want[static_cast<std::size_t>(i)]) {
      if (first < 0) first = i;
      ++wrong;
    }
  }
  LLM_CHECK_MSG(wrong == 0,
                what << ": " << wrong << " байт не совпало, первый " << first);
}

bool varied(const std::vector<uint8_t>& rgb) {
  for (std::size_t i = 3; i < rgb.size(); ++i)
    if (rgb[i] != rgb[i % 3]) return true;
  return rgb.size() == 3;
}

}  // namespace

LLM_TEST(ImageResize, MatchesPillBitForBitUpDownAndMixed) {
  const Image source = from_hex(7, 5, kResizeSource);
  for (const ResizeCase& c : kResizeCases) {
    const Image got = llm::image::resize(
        source, c.height, c.width,
        c.filter == 0 ? ResizeFilter::kBilinear : ResizeFilter::kBicubic);
    expect_same(got, c.height, c.width, c.pixels,
                c.filter == 0 ? "билинейный" : "бикубический");
  }
  // Высокая картинка, сильно сжимаемая по высоте: вертикаль идёт первой, и
  // горизонтальный проход видит только нужные строки.
  const Image big = from_hex(31, 11, kResizeBigSource);
  expect_same(llm::image::resize(big, 4, 9, ResizeFilter::kBilinear), 4, 9,
              kResizeBigDownBilinear, "сжатие, билинейный");
  expect_same(llm::image::resize(big, 4, 9, ResizeFilter::kBicubic), 4, 9,
              kResizeBigDownBicubic, "сжатие, бикубический");
  expect_same(llm::image::resize(big, 50, 20, ResizeFilter::kBilinear), 50, 20,
              kResizeBigUpBilinear, "растяжение, билинейный");
  expect_same(llm::image::resize(big, 50, 20, ResizeFilter::kBicubic), 50, 20,
              kResizeBigUpBicubic, "растяжение, бикубический");
  LLM_EXPECT_THROWS(llm::image::resize(big, 0, 5, ResizeFilter::kBicubic));
  Image broken = big;
  broken.rgb.pop_back();
  LLM_EXPECT_THROWS(llm::image::resize(broken, 5, 5, ResizeFilter::kBicubic));
}

LLM_TEST(ImageResize, FiftyRandomShapesMatchPillBitForBit) {
  const Image source = from_hex(16, 16, kRandomResizeSource);
  int checked = 0;
  for (const RandomResize& c : kRandomResizes) {
    Image part;
    part.height = c.in_h;
    part.width = c.in_w;
    for (int y = 0; y < c.in_h; ++y)
      for (int x = 0; x < c.in_w * 3; ++x)
        part.rgb.push_back(
            source.rgb[static_cast<std::size_t>(y * 16 * 3 + x)]);
    expect_same(llm::image::resize(part, c.out_h, c.out_w,
                                   c.filter == 0 ? ResizeFilter::kBilinear
                                                 : ResizeFilter::kBicubic),
                c.out_h, c.out_w, c.pixels, "случайная форма");
    ++checked;
  }
  LLM_CHECK_EQ(checked, 50);
}

LLM_TEST(ImagePng, EveryColourTypeDepthFilterAndInterlaceMatchesPillBitForBit) {
  int checked = 0;
  for (const PngCase& c : kPngCases) {
    const std::vector<uint8_t> file = unhex(c.png);
    const Image got = llm::image::decode_png(file.data(), file.size());
    expect_same(got, c.height, c.width, c.rgb, c.name);
    // Страж: картинка не одноцветная, иначе сверка ничего бы не доказала.
    LLM_CHECK_MSG(varied(got.rgb), c.name);
    // Тот же файл через определение формата.
    LLM_CHECK(llm::image::decode_image(file.data(), file.size()) == got);
    ++checked;
  }
  LLM_CHECK_GT(checked, 19);
}

LLM_TEST(ImageJpeg, EverySubsamplingAndModeMatchesLibjpegTurboBitForBit) {
  int checked = 0;
  for (const JpegCase& c : kJpegCases) {
    const std::vector<uint8_t> file = unhex(c.jpeg);
    const Image got = llm::image::decode_jpeg(file.data(), file.size());
    expect_same(got, c.height, c.width, c.rgb, c.name);
    LLM_CHECK_MSG(varied(got.rgb), c.name);
    LLM_CHECK(llm::image::decode_image(file.data(), file.size()) == got);
    ++checked;
  }
  LLM_CHECK_GT(checked, 30);
}

LLM_TEST(ImageDecode, RefusesBrokenAndUnsupportedFiles) {
  const PngCase& png = kPngCases[0];
  const JpegCase& jpeg = kJpegCases[0];
  std::vector<uint8_t> bytes = unhex(png.png);
  // Не картинка, пустое, обрыв на любой длине.
  LLM_EXPECT_THROWS(llm::image::decode_image(bytes.data(), 0));
  const uint8_t text[] = {'G', 'I', 'F', '8', '9', 'a', 0, 0, 0, 0};
  LLM_EXPECT_THROWS(llm::image::decode_image(text, sizeof(text)));
  for (std::size_t cut = 0; cut < bytes.size(); cut += 7)
    LLM_EXPECT_THROWS(llm::image::decode_png(bytes.data(), cut));
  // Порча любого байта данных ловится контрольной суммой чанка.
  for (std::size_t at = 8; at < bytes.size(); at += 11) {
    std::vector<uint8_t> bad = bytes;
    bad[at] ^= 0x40;
    LLM_EXPECT_THROWS(llm::image::decode_png(bad.data(), bad.size()));
  }
  std::vector<uint8_t> j = unhex(jpeg.jpeg);
  for (std::size_t cut = 0; cut + 1 < j.size(); cut += 13)
    LLM_EXPECT_THROWS(llm::image::decode_jpeg(j.data(), cut));
  // Не поддержанное — отказ, а не мусор: SOF3 (без потерь), SOF9
  // (арифметический), 12 бит, четыре компоненты.
  for (int marker : {0xC3, 0xC9}) {
    std::vector<uint8_t> bad = j;
    for (std::size_t i = 2; i + 1 < bad.size(); ++i)
      if (bad[i] == 0xFF && bad[i + 1] == 0xC0)
        bad[i + 1] = static_cast<uint8_t>(marker);
    LLM_EXPECT_THROWS(llm::image::decode_jpeg(bad.data(), bad.size()));
  }
  for (std::size_t i = 2; i + 4 < j.size(); ++i) {
    if (j[i] == 0xFF && j[i + 1] == 0xC0) {
      std::vector<uint8_t> bad = j;
      bad[i + 4] = 12;  // точность
      LLM_EXPECT_THROWS(llm::image::decode_jpeg(bad.data(), bad.size()));
      bad = j;
      bad[i + 9] = 4;  // число компонент
      LLM_EXPECT_THROWS(llm::image::decode_jpeg(bad.data(), bad.size()));
      break;
    }
  }
  // 16 бит у PNG: собрать из готового файла ничего нельзя без пересчёта CRC,
  // поэтому пишется минимальный файл с этой глубиной.
  const auto be = [](std::vector<uint8_t>* out, uint32_t v) {
    for (int s = 24; s >= 0; s -= 8)
      out->push_back(static_cast<uint8_t>(v >> s));
  };
  std::vector<uint8_t> header = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  be(&header, 13);
  const std::size_t from = header.size();
  const uint8_t ihdr[17] = {'I', 'H', 'D', 'R', 0, 0, 0, 1, 0,
                            0,   0,   1,   16,  2, 0, 0, 0};
  header.insert(header.end(), ihdr, ihdr + 17);
  uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = from; i < header.size(); ++i) {
    crc ^= header[i];
    for (int k = 0; k < 8; ++k)
      crc = (crc & 1) ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
  }
  be(&header, crc ^ 0xFFFFFFFFu);
  LLM_EXPECT_THROWS(llm::image::decode_png(header.data(), header.size()));
}

LLM_TEST(ImageTensor, ChannelsFirstValuesStayInZeroTo255) {
  Image image;
  image.height = 2;
  image.width = 3;
  for (int i = 0; i < 18; ++i)
    image.rgb.push_back(static_cast<uint8_t>(10 * i + 3));
  const Tensor t = llm::image::to_chw_tensor(image);
  LLM_CHECK_EQ(t.dim(0), static_cast<int64_t>(3));
  LLM_CHECK_EQ(t.dim(1), static_cast<int64_t>(2));
  LLM_CHECK_EQ(t.dim(2), static_cast<int64_t>(3));
  for (int64_t c = 0; c < 3; ++c)
    for (int64_t y = 0; y < 2; ++y)
      for (int64_t x = 0; x < 3; ++x)
        LLM_CHECK(
            t.data()[(c * 2 + y) * 3 + x] ==
            static_cast<float>(
                image.rgb[static_cast<std::size_t>((y * 3 + x) * 3 + c)]));
  image.rgb.pop_back();
  LLM_EXPECT_THROWS(llm::image::to_chw_tensor(image));
}

namespace {

Image gradient(int64_t h, int64_t w) {
  Image image;
  image.height = h;
  image.width = w;
  for (int64_t y = 0; y < h; ++y)
    for (int64_t x = 0; x < w; ++x) {
      image.rgb.push_back(
          static_cast<uint8_t>((x * 255) / std::max<int64_t>(w - 1, 1)));
      image.rgb.push_back(
          static_cast<uint8_t>((y * 255) / std::max<int64_t>(h - 1, 1)));
      image.rgb.push_back(static_cast<uint8_t>(((x + y) * 13) & 255));
    }
  return image;
}

}  // namespace

LLM_TEST(ImageInput, Gemma3StretchesWithoutKeepingAspectAndNormalisesByHalf) {
  llm::nn::SiglipConfig config;
  config.hidden_size = 16;
  config.intermediate_size = 24;
  config.num_layers = 1;
  config.num_heads = 2;
  config.image_size = 8;
  config.patch_size = 2;
  config.text_hidden = 12;
  config.mm_tokens_per_image = 4;
  const Image source = gradient(5, 11);
  const Tensor patches = llm::nn::gemma3_prepare_image(source, config);
  LLM_CHECK_EQ(patches.dim(0), static_cast<int64_t>(16));
  LLM_CHECK_EQ(patches.dim(1), static_cast<int64_t>(12));
  // Независимо: билинейное растяжение в квадрат, затем (x / 255 - 0.5) / 0.5.
  const Image square =
      llm::image::resize(source, 8, 8, ResizeFilter::kBilinear);
  for (int64_t gy = 0; gy < 4; ++gy)
    for (int64_t gx = 0; gx < 4; ++gx)
      for (int64_t c = 0; c < 3; ++c)
        for (int64_t py = 0; py < 2; ++py)
          for (int64_t px = 0; px < 2; ++px) {
            const double raw = square.rgb[static_cast<std::size_t>(
                ((gy * 2 + py) * 8 + gx * 2 + px) * 3 + c)];
            const double want = (raw / 255.0 - 0.5) / 0.5;
            const double got =
                patches.data()[(gy * 4 + gx) * 12 + (c * 2 + py) * 2 + px];
            LLM_CHECK_MSG(std::fabs(got - want) < 1e-6, gy << " " << gx);
          }
}

LLM_TEST(ImageInput, DeepseekKeepsAspectPadsWithMeanBackgroundAndHasTwoScales) {
  llm::nn::DeepseekVlConfig config;
  config.hybrid = true;
  config.siglip.hidden_size = 16;
  config.siglip.intermediate_size = 24;
  config.siglip.num_layers = 1;
  config.siglip.num_heads = 2;
  config.siglip.image_size = 64;
  config.siglip.patch_size = 8;  // сетка 8 x 8
  config.siglip.text_hidden = 12;
  config.siglip.mm_tokens_per_image = 64;
  config.siglip.image_mean = {0.48145466f, 0.4578275f, 0.40821073f};
  config.siglip.image_std = {0.26862954f, 0.26130258f, 0.27577711f};
  config.sam.hidden_size = 16;
  config.sam.num_heads = 2;
  config.sam.num_layers = 3;
  config.sam.output_channels = 4;
  config.sam.mlp_dim = 20;
  config.sam.window_size = 4;
  config.sam.global_blocks = {1};
  config.sam.image_size = 128;
  config.sam.patch_size = 16;  // сетка 8 x 8
  // Широкая картинка 20 x 80: сторона 64 -> 16 x 64, сверху и снизу по 24
  // строк; сторона 128 -> 32 x 128, по 48. Меньше min_size = 14 сторона не
  // бывает, поэтому картинки нарочно не уже.
  // Добивка сверяется на двух картинках: широкой и совсем тонкой, у которой
  // сторона после растяжения упирается в min_size = 14.
  const auto verify = [&](const Image& source, int64_t fit_low, int64_t top_low,
                          int64_t fit_high, int64_t top_high) {
    const llm::nn::DeepseekVlPixels pixels =
        llm::nn::deepseek_vl_prepare_image(source, config);
    LLM_CHECK(pixels.has_high);
    LLM_CHECK_EQ(pixels.low.dim(0), static_cast<int64_t>(64));
    LLM_CHECK_EQ(pixels.low.dim(1), static_cast<int64_t>(192));
    LLM_CHECK_EQ(pixels.high.dim(0), static_cast<int64_t>(64));
    LLM_CHECK_EQ(pixels.high.dim(1), static_cast<int64_t>(768));
    // Добивка: int(mean * 255) = 122, 116, 104, затем те же x / 255, mean, std.
    const int background[3] = {122, 116, 104};
    const struct {
      const Tensor* pixels;
      int64_t side, patch, fit_h, top;
      const std::vector<float>* mean;
      const std::vector<float>* stddev;
      const char* name;
    } scales[2] = {
        {&pixels.low, 64, 8, fit_low, top_low, &config.siglip.image_mean,
         &config.siglip.image_std, "низкое"},
        {&pixels.high, 128, 16, fit_high, top_high, &config.high_res_mean,
         &config.high_res_std, "высокое"}};
    for (const auto& s : scales) {
      const Image fitted =
          llm::image::resize(source, s.fit_h, s.side, ResizeFilter::kBicubic);
      const int64_t grid = s.side / s.patch;
      const int64_t width = 3 * s.patch * s.patch;
      for (int64_t gy = 0; gy < grid; ++gy)
        for (int64_t gx = 0; gx < grid; ++gx)
          for (int64_t c = 0; c < 3; ++c)
            for (int64_t py = 0; py < s.patch; ++py)
              for (int64_t px = 0; px < s.patch; ++px) {
                const int64_t y = gy * s.patch + py;
                const int64_t x = gx * s.patch + px;
                const bool inside = y >= s.top && y < s.top + s.fit_h;
                const double raw =
                    inside ? fitted.rgb[static_cast<std::size_t>(
                                 ((y - s.top) * s.side + x) * 3 + c)]
                           : background[c];
                const double want =
                    (raw / 255.0 - (*s.mean)[static_cast<std::size_t>(c)]) /
                    (*s.stddev)[static_cast<std::size_t>(c)];
                const double got =
                    s.pixels->data()[(gy * grid + gx) * width +
                                     (c * s.patch + py) * s.patch + px];
                LLM_CHECK_MSG(std::fabs(got - want) < 1e-5,
                              s.name << " " << gy << " " << gx);
              }
    }
    return pixels;
  };
  const Image source = gradient(20, 80);
  const llm::nn::DeepseekVlPixels pixels = verify(source, 16, 24, 32, 48);
  verify(gradient(2, 128), 14, 25, 14, 57);
  // Простая версия: только низкое разрешение.
  config.hybrid = false;
  const llm::nn::DeepseekVlPixels plain =
      llm::nn::deepseek_vl_prepare_image(source, config);
  LLM_CHECK(!plain.has_high);
  for (int64_t i = 0; i < plain.low.numel(); ++i)
    LLM_CHECK(plain.low.data()[i] == pixels.low.data()[i]);
}

LLM_TEST(ImageInput, QwenResizesToMultiplesOfPatchTimesMergeWithinPixelBudget) {
  llm::nn::VisionConfig config;
  config.patch_size = 14;
  config.spatial_merge_size = 2;
  config.temporal_patch_size = 2;
  config.in_channels = 3;
  config.embed_dim = 16;
  config.num_heads = 2;
  config.depth = 1;
  config.hidden_size = 16;
  config.image_mean = {0.48145466f, 0.4578275f, 0.40821073f};
  config.image_std = {0.26862954f, 0.26130258f, 0.27577711f};
  const Image source = gradient(70, 130);
  llm::nn::VisionGrid grid;
  const Tensor patches = llm::nn::qwen_vl_prepare_image(
      source, config, llm::nn::kQwenMinPixels, llm::nn::kQwenMaxPixels, &grid);
  int64_t h = 0;
  int64_t w = 0;
  llm::nn::smart_resize(70, 130, 28, llm::nn::kQwenMinPixels,
                        llm::nn::kQwenMaxPixels, &h, &w);
  LLM_CHECK_EQ(h, static_cast<int64_t>(56));
  LLM_CHECK_EQ(w, static_cast<int64_t>(140));
  LLM_CHECK_EQ(patches.dim(0), (h / 14) * (w / 14));
  // Тот же вход, вручную: растяжение бикубическим и patchify_image.
  const Image fitted = llm::image::resize(source, h, w, ResizeFilter::kBicubic);
  llm::nn::VisionGrid want_grid;
  const Tensor want = llm::nn::patchify_image(llm::image::to_chw_tensor(fitted),
                                              config, &want_grid);
  LLM_CHECK(want.shape() == patches.shape());
  for (int64_t i = 0; i < want.numel(); ++i)
    LLM_CHECK_MSG(patches.data()[i] == want.data()[i], i);
  // Площадь выше предела — картинка уменьшается: 2000 x 2000 при бюджете 56 *
  // 56 * 4.
  llm::nn::VisionGrid small_grid;
  const Tensor squeezed = llm::nn::qwen_vl_prepare_image(
      gradient(200, 200), config, 56 * 56, 56 * 56 * 4, &small_grid);
  LLM_CHECK_LE(squeezed.dim(0) * 14 * 14, static_cast<int64_t>(56 * 56 * 4));
}

namespace {

uint32_t crc32_of(const std::vector<uint8_t>& bytes, std::size_t from) {
  uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = from; i < bytes.size(); ++i) {
    crc ^= bytes[i];
    for (int k = 0; k < 8; ++k)
      crc = (crc & 1) ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
  }
  return crc ^ 0xFFFFFFFFu;
}

void put32(std::vector<uint8_t>* out, uint32_t v) {
  for (int s = 24; s >= 0; s -= 8) out->push_back(static_cast<uint8_t>(v >> s));
}

struct Chunk {
  std::string type;
  std::vector<uint8_t> body;
};

std::vector<Chunk> split_png(const std::vector<uint8_t>& png) {
  std::vector<Chunk> chunks;
  std::size_t at = 8;
  while (at + 12 <= png.size()) {
    const uint32_t length = (static_cast<uint32_t>(png[at]) << 24) |
                            (png[at + 1] << 16) | (png[at + 2] << 8) |
                            png[at + 3];
    Chunk c;
    c.type.assign(reinterpret_cast<const char*>(&png[at + 4]), 4);
    c.body.assign(png.begin() + at + 8, png.begin() + at + 8 + length);
    chunks.push_back(c);
    at += 12 + length;
  }
  return chunks;
}

// Склейка чанков с ВЕРНЫМИ контрольными суммами: порча должна дойти до zlib и
// разбора строк, а не остановиться на CRC.
std::vector<uint8_t> join_png(const std::vector<Chunk>& chunks) {
  std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  for (const Chunk& c : chunks) {
    put32(&out, static_cast<uint32_t>(c.body.size()));
    const std::size_t from = out.size();
    out.insert(out.end(), c.type.begin(), c.type.end());
    out.insert(out.end(), c.body.begin(), c.body.end());
    put32(&out, crc32_of(out, from));
  }
  return out;
}

uint32_t adler(const std::vector<uint8_t>& data) {
  uint32_t a = 1;
  uint32_t b = 0;
  for (uint8_t v : data) {
    a = (a + v) % 65521u;
    b = (b + a) % 65521u;
  }
  return (b << 16) | a;
}

// zlib без сжатия: один блок stored (до 65535 байт).
std::vector<uint8_t> zlib_stored(const std::vector<uint8_t>& data) {
  std::vector<uint8_t> out = {0x78, 0x01, 0x01};
  const uint16_t len = static_cast<uint16_t>(data.size());
  out.push_back(len & 255);
  out.push_back(len >> 8);
  out.push_back((~len) & 255);
  out.push_back((~len >> 8) & 255);
  out.insert(out.end(), data.begin(), data.end());
  put32(&out, adler(data));
  return out;
}

std::vector<uint8_t> make_png(uint32_t w, uint32_t h, int depth, int color,
                              const std::vector<uint8_t>& raw,
                              const std::vector<uint8_t>& palette) {
  std::vector<Chunk> chunks;
  Chunk ihdr;
  ihdr.type = "IHDR";
  put32(&ihdr.body, w);
  put32(&ihdr.body, h);
  ihdr.body.push_back(static_cast<uint8_t>(depth));
  ihdr.body.push_back(static_cast<uint8_t>(color));
  ihdr.body.push_back(0);
  ihdr.body.push_back(0);
  ihdr.body.push_back(0);
  chunks.push_back(ihdr);
  if (!palette.empty()) {
    Chunk plte;
    plte.type = "PLTE";
    plte.body = palette;
    chunks.push_back(plte);
  }
  Chunk idat;
  idat.type = "IDAT";
  idat.body = zlib_stored(raw);
  chunks.push_back(idat);
  Chunk iend;
  iend.type = "IEND";
  chunks.push_back(iend);
  return join_png(chunks);
}

}  // namespace

LLM_TEST(ImagePng,
         CorruptStreamsWithValidChecksumsAreRefusedAndUnknownChunksHandled) {
  const std::vector<uint8_t> good = unhex(kPngCases[0].png);
  const Image reference = llm::image::decode_png(good.data(), good.size());
  std::vector<Chunk> chunks = split_png(good);
  std::size_t idat = 0;
  for (std::size_t i = 0; i < chunks.size(); ++i)
    if (chunks[i].type == "IDAT") idat = i;
  const auto decode = [&](const std::vector<Chunk>& c) {
    const std::vector<uint8_t> bytes = join_png(c);
    return llm::image::decode_png(bytes.data(), bytes.size());
  };
  // Склеенный заново файл читается так же — страж для всего ниже.
  LLM_CHECK(decode(chunks) == reference);
  {  // Adler-32.
    std::vector<Chunk> bad = chunks;
    bad[idat].body.back() ^= 1;
    LLM_EXPECT_THROWS(decode(bad));
  }
  {  // Заголовок zlib: контрольное число FLG.
    std::vector<Chunk> bad = chunks;
    bad[idat].body[1] = static_cast<uint8_t>(bad[idat].body[1] + 1);
    LLM_EXPECT_THROWS(decode(bad));
  }
  {  // Способ сжатия не deflate.
    std::vector<Chunk> bad = chunks;
    bad[idat].body[0] = 0x79;
    LLM_EXPECT_THROWS(decode(bad));
  }
  {  // Блок stored: NLEN не дополнение LEN (файл без сжатия, уровень 0).
    const std::vector<uint8_t> stored = unhex(kPngCases[1].png);
    std::vector<Chunk> c = split_png(stored);
    for (Chunk& chunk : c)
      if (chunk.type == "IDAT") {
        LLM_CHECK_EQ(static_cast<int>(chunk.body[2] & 7),
                     1);  // stored, последний
        chunk.body[5] ^= 0x10;
      }
    LLM_EXPECT_THROWS(decode(c));
  }
  {  // Незнакомый вспомогательный чанк пропускается, критичный — отказ.
    std::vector<Chunk> c = chunks;
    Chunk extra;
    extra.type = "abCd";
    extra.body = {1, 2, 3};
    c.insert(c.begin() + 1, extra);
    LLM_CHECK(decode(c) == reference);
    c[1].type = "ABCD";
    LLM_EXPECT_THROWS(decode(c));
  }
  {  // Отсутствует IEND или IDAT.
    std::vector<Chunk> c = chunks;
    c.pop_back();
    LLM_EXPECT_THROWS(decode(c));
    c = chunks;
    c.erase(c.begin() + static_cast<long>(idat));
    LLM_EXPECT_THROWS(decode(c));
  }
  // Без сжатия, руками: серый 8 бит 2 x 1 — и порча разбора строк.
  {
    const std::vector<uint8_t> raw = {0, 10, 200};
    const std::vector<uint8_t> png = make_png(2, 1, 8, 0, raw, {});
    const Image image = llm::image::decode_png(png.data(), png.size());
    LLM_CHECK_EQ(image.rgb[0], static_cast<uint8_t>(10));
    LLM_CHECK_EQ(image.rgb[3], static_cast<uint8_t>(200));
    const std::vector<uint8_t> bad_filter =
        make_png(2, 1, 8, 0, {7, 10, 200}, {});
    LLM_EXPECT_THROWS(
        llm::image::decode_png(bad_filter.data(), bad_filter.size()));
    // Индекс палитры за её пределами; палитры нет вовсе.
    const std::vector<uint8_t> palette = {1, 2, 3, 4, 5, 6};
    const std::vector<uint8_t> good_index =
        make_png(2, 1, 8, 3, {0, 0, 1}, palette);
    const Image coloured =
        llm::image::decode_png(good_index.data(), good_index.size());
    LLM_CHECK_EQ(coloured.rgb[3], static_cast<uint8_t>(4));
    LLM_CHECK_EQ(coloured.rgb[5], static_cast<uint8_t>(6));
    const std::vector<uint8_t> bad_index =
        make_png(2, 1, 8, 3, {0, 0, 2}, palette);
    LLM_EXPECT_THROWS(
        llm::image::decode_png(bad_index.data(), bad_index.size()));
    const std::vector<uint8_t> no_palette = make_png(2, 1, 8, 3, {0, 0, 1}, {});
    LLM_EXPECT_THROWS(
        llm::image::decode_png(no_palette.data(), no_palette.size()));
    // Данных меньше, чем нужно картинке.
    const std::vector<uint8_t> short_data = make_png(2, 2, 8, 0, raw, {});
    LLM_EXPECT_THROWS(
        llm::image::decode_png(short_data.data(), short_data.size()));
  }
}

namespace {

// Независимый от декодера писатель deflate с фиксированными кодами Хаффмана.
// Коды длины и расстояния выводятся из формул RFC 1951, а не из таблиц, поэтому
// неверная запись в таблице декодера здесь вылезет.
class FixedDeflate {
 public:
  FixedDeflate() {
    bits(1, 1);  // последний блок
    bits(1, 2);  // фиксированные коды
  }
  void literal(int v) {
    if (v < 144)
      code(0x30 + v, 8);
    else
      code(0x190 + (v - 144), 9);
  }
  void match(int length, int distance) {
    int symbol = 285;
    int extra_bits = 0;
    int extra_value = 0;
    if (length != 258) {
      for (int s = 257; s <= 284; ++s) {
        const int extra = s < 265 ? 0 : (s - 261) / 4;
        const int base = s < 265 ? s - 254 : ((4 + (s - 261) % 4) << extra) + 3;
        if (length >= base && length <= base + (1 << extra) - 1) {
          symbol = s;
          extra_bits = extra;
          extra_value = length - base;
        }
      }
    }
    if (symbol < 280)
      code(symbol - 256, 7);
    else
      code(0xC0 + (symbol - 280), 8);
    bits(static_cast<uint32_t>(extra_value), extra_bits);
    int dcode = 0;
    int dextra = 0;
    int dvalue = 0;
    for (int d = 0; d < 30; ++d) {
      const int e = d < 4 ? 0 : d / 2 - 1;
      const int base = d < 4 ? d + 1 : ((2 + (d & 1)) << e) + 1;
      if (distance >= base && distance <= base + (1 << e) - 1) {
        dcode = d;
        dextra = e;
        dvalue = distance - base;
      }
    }
    code(dcode, 5);
    bits(static_cast<uint32_t>(dvalue), dextra);
  }
  std::vector<uint8_t> finish() {
    code(0, 7);  // конец блока
    if (count_ > 0) out_.push_back(static_cast<uint8_t>(acc_));
    return out_;
  }

 private:
  void bits(uint32_t v, int n) {  // с младшего бита
    for (int i = 0; i < n; ++i) push((v >> i) & 1);
  }
  void code(int v, int n) {  // с старшего бита
    for (int i = n - 1; i >= 0; --i) push((v >> i) & 1);
  }
  void push(uint32_t bit) {
    acc_ |= bit << count_;
    if (++count_ == 8) {
      out_.push_back(static_cast<uint8_t>(acc_));
      acc_ = 0;
      count_ = 0;
    }
  }
  std::vector<uint8_t> out_;
  uint32_t acc_ = 0;
  int count_ = 0;
};

}  // namespace

LLM_TEST(ImageZlib, FixedBlocksCoverEveryLengthAndDistanceCode) {
  std::vector<uint8_t> expected;
  FixedDeflate writer;
  uint32_t state = 12345;
  for (int i = 0; i < 32768; ++i) {
    state = state * 1103515245u + 12345u;
    const int v = (state >> 16) & 255;
    writer.literal(v);
    expected.push_back(static_cast<uint8_t>(v));
  }
  const auto match = [&](int length, int distance) {
    writer.match(length, distance);
    for (int i = 0; i < length; ++i)
      expected.push_back(expected[expected.size() - distance]);
  };
  // Все длины от 3 до 258 с разными расстояниями.
  for (int length = 3; length <= 258; ++length)
    match(length, (length * 131) % 30000 + 1);
  // Оба края каждого кода расстояния, с разными длинами.
  int k = 0;
  for (int d = 0; d < 30; ++d) {
    const int e = d < 4 ? 0 : d / 2 - 1;
    const int base = d < 4 ? d + 1 : ((2 + (d & 1)) << e) + 1;
    match(3 + (k++ * 37) % 256, base);
    match(3 + (k++ * 37) % 256, base + (1 << e) - 1);
  }
  std::vector<uint8_t> stream = {0x78, 0x01};
  const std::vector<uint8_t> body = writer.finish();
  stream.insert(stream.end(), body.begin(), body.end());
  put32(&stream, adler(expected));
  const std::vector<uint8_t> got =
      llm::image::zlib_inflate(stream.data(), stream.size(), expected.size());
  LLM_CHECK(got == expected);
  // Размер ожидания обязан совпасть: и меньше, и больше — отказ.
  LLM_EXPECT_THROWS(llm::image::zlib_inflate(stream.data(), stream.size(),
                                             expected.size() - 1));
  LLM_EXPECT_THROWS(llm::image::zlib_inflate(stream.data(), stream.size(),
                                             expected.size() + 1));
  // Расстояние за началом выхода.
  FixedDeflate bad;
  bad.literal(1);
  bad.match(3, 2);
  std::vector<uint8_t> broken = {0x78, 0x01};
  const std::vector<uint8_t> bad_body = bad.finish();
  broken.insert(broken.end(), bad_body.begin(), bad_body.end());
  put32(&broken, 1);
  LLM_EXPECT_THROWS(llm::image::zlib_inflate(broken.data(), broken.size(), 4));
}
