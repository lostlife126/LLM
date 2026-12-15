#include <algorithm>
#include <cmath>

#include "core/check.h"
#include "image/image.h"

namespace llm {
namespace image {

namespace {

// 32 - 8 - 2: восемь бит результата и два запасных на переполнение (у ядра
// бывают отрицательные доли; сумма коэффициентов то меньше, то больше нуля).
const int kPrecisionBits = 22;

double bilinear_filter(double x) {
  if (x < 0.0) x = -x;
  return x < 1.0 ? 1.0 - x : 0.0;
}

// a = -0.5 (Resample.c: bicubic_filter).
double bicubic_filter(double x) {
  const double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

struct Coefficients {
  int ksize = 0;
  std::vector<int> bounds;  // (xmin, длина) на каждый выходной отсчёт
  std::vector<int> weights;  // ksize на отсчёт, уже в целых
};

// precompute_coeffs + normalize_coeffs_8bpc из Resample.c, область — весь вход.
Coefficients precompute(int in_size, int out_size, ResizeFilter filter) {
  const double support0 = filter == ResizeFilter::kBilinear ? 1.0 : 2.0;
  double filterscale = static_cast<double>(in_size) / out_size;
  const double scale = filterscale;
  if (filterscale < 1.0) filterscale = 1.0;
  const double support = support0 * filterscale;
  Coefficients c;
  c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  std::vector<double> kk(static_cast<std::size_t>(out_size) * c.ksize, 0.0);
  c.bounds.assign(static_cast<std::size_t>(out_size) * 2, 0);
  const double inv_filterscale = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    double ww = 0.0;
    // «Округление» у них — прибавить 0.5 и усечь; у отрицательных усечение к
    // нулю, но следом идёт обрезка снизу нулём, так что итог тот же.
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double* k = &kk[static_cast<std::size_t>(xx) * c.ksize];
    for (int x = 0; x < xmax; ++x) {
      const double arg = (x + xmin - center + 0.5) * inv_filterscale;
      const double w = filter == ResizeFilter::kBilinear ? bilinear_filter(arg)
                                                         : bicubic_filter(arg);
      k[x] = w;
      ww += w;
    }
    if (ww != 0.0) {
      for (int x = 0; x < xmax; ++x) k[x] /= ww;
    }
    c.bounds[static_cast<std::size_t>(xx) * 2] = xmin;
    c.bounds[static_cast<std::size_t>(xx) * 2 + 1] = xmax;
  }
  c.weights.assign(kk.size(), 0);
  for (std::size_t i = 0; i < kk.size(); ++i) {
    c.weights[i] = kk[i] < 0
                       ? static_cast<int>(-0.5 + kk[i] * (1 << kPrecisionBits))
                       : static_cast<int>(0.5 + kk[i] * (1 << kPrecisionBits));
  }
  return c;
}

// clip8_lookups[in >> 22]: сдвиг и обрезка до 0..255. Отрицательная сумма — это
// ноль, как бы она ни округлялась, поэтому сдвигается только неотрицательное.
uint8_t clip8(int64_t value) {
  if (value < 0) return 0;
  const int64_t shifted = value >> kPrecisionBits;
  return shifted > 255 ? 255 : static_cast<uint8_t>(shifted);
}

// Пиксели трёх каналов подряд; rows — число строк результата.
std::vector<uint8_t> pass_horizontal(const std::vector<uint8_t>& in,
                                     int in_width, int row_offset, int rows,
                                     int out_width, const Coefficients& c) {
  std::vector<uint8_t> out(static_cast<std::size_t>(rows) * out_width * 3, 0);
  for (int y = 0; y < rows; ++y) {
    const uint8_t* line =
        &in[static_cast<std::size_t>(y + row_offset) * in_width * 3];
    for (int x = 0; x < out_width; ++x) {
      const int xmin = c.bounds[static_cast<std::size_t>(x) * 2];
      const int xmax = c.bounds[static_cast<std::size_t>(x) * 2 + 1];
      const int* k = &c.weights[static_cast<std::size_t>(x) * c.ksize];
      int64_t s0 = static_cast<int64_t>(1) << (kPrecisionBits - 1);
      int64_t s1 = s0;
      int64_t s2 = s0;
      for (int i = 0; i < xmax; ++i) {
        const uint8_t* p = line + static_cast<std::size_t>(i + xmin) * 3;
        s0 += static_cast<int64_t>(p[0]) * k[i];
        s1 += static_cast<int64_t>(p[1]) * k[i];
        s2 += static_cast<int64_t>(p[2]) * k[i];
      }
      uint8_t* o = &out[(static_cast<std::size_t>(y) * out_width + x) * 3];
      o[0] = clip8(s0);
      o[1] = clip8(s1);
      o[2] = clip8(s2);
    }
  }
  return out;
}

std::vector<uint8_t> pass_vertical(const std::vector<uint8_t>& in, int width,
                                   int out_height, const Coefficients& c,
                                   const std::vector<int>& bounds) {
  std::vector<uint8_t> out(static_cast<std::size_t>(out_height) * width * 3, 0);
  for (int y = 0; y < out_height; ++y) {
    const int ymin = bounds[static_cast<std::size_t>(y) * 2];
    const int ymax = bounds[static_cast<std::size_t>(y) * 2 + 1];
    const int* k = &c.weights[static_cast<std::size_t>(y) * c.ksize];
    for (int x = 0; x < width; ++x) {
      int64_t s0 = static_cast<int64_t>(1) << (kPrecisionBits - 1);
      int64_t s1 = s0;
      int64_t s2 = s0;
      for (int i = 0; i < ymax; ++i) {
        const uint8_t* p =
            &in[(static_cast<std::size_t>(i + ymin) * width + x) * 3];
        s0 += static_cast<int64_t>(p[0]) * k[i];
        s1 += static_cast<int64_t>(p[1]) * k[i];
        s2 += static_cast<int64_t>(p[2]) * k[i];
      }
      uint8_t* o = &out[(static_cast<std::size_t>(y) * width + x) * 3];
      o[0] = clip8(s0);
      o[1] = clip8(s1);
      o[2] = clip8(s2);
    }
  }
  return out;
}

}  // namespace

Image resize(const Image& source, int64_t height, int64_t width,
             ResizeFilter filter) {
  LLM_CHECK_MSG(source.height >= 1 && source.width >= 1 &&
                    source.rgb.size() == static_cast<std::size_t>(
                                             source.height * source.width * 3),
                "картинка " << source.height << "x" << source.width
                            << " неверного размера");
  LLM_CHECK_MSG(
      height >= 1 && width >= 1 && height < (1 << 20) && width < (1 << 20),
      "размер результата " << height << "x" << width);
  const int in_h = static_cast<int>(source.height);
  const int in_w = static_cast<int>(source.width);
  const int out_h = static_cast<int>(height);
  const int out_w = static_cast<int>(width);
  const bool need_horizontal = out_w != in_w;
  const bool need_vertical = out_h != in_h;
  // Сильное сжатие по высоте — сначала вертикаль, чтобы горизонтальный проход
  // шёл по меньшему числу строк (ImagingResampleInner).
  const bool horizontal_first =
      !((in_h - out_h) > 0 && (in_h - out_h) > (in_w - out_w) * 2);

  Image result;
  result.height = out_h;
  result.width = out_w;
  if (!need_horizontal && !need_vertical) {
    result.rgb = source.rgb;
    return result;
  }
  Coefficients vertical;
  Coefficients horizontal;
  if ((need_horizontal && horizontal_first) || need_vertical) {
    vertical = precompute(in_h, out_h, filter);
  }
  std::vector<uint8_t> current = source.rgb;
  int current_height = in_h;
  int current_width = in_w;
  if (need_horizontal) horizontal = precompute(in_w, out_w, filter);
  if (horizontal_first) {
    if (need_horizontal) {
      // Горизонтальному проходу нужны лишь строки, которые видит вертикаль: от
      // первой до последней использованной. У билинейного и бикубического
      // ядер первая — всегда нулевая (центр первого отсчёта не дальше опоры),
      // поэтому сдвига границ, который есть у Pillow для других ядер, нет.
      LLM_CHECK(vertical.bounds[0] == 0);
      const int used =
          vertical.bounds[static_cast<std::size_t>(out_h) * 2 - 2] +
          vertical.bounds[static_cast<std::size_t>(out_h) * 2 - 1];
      current = pass_horizontal(current, in_w, 0, used, out_w, horizontal);
      current_height = used;
      current_width = out_w;
    }
    if (need_vertical) {
      current = pass_vertical(current, current_width, out_h, vertical,
                              vertical.bounds);
      current_height = out_h;
    }
  } else {
    if (need_vertical) {
      current = pass_vertical(current, current_width, out_h, vertical,
                              vertical.bounds);
      current_height = out_h;
    }
    if (need_horizontal) {
      current =
          pass_horizontal(current, in_w, 0, current_height, out_w, horizontal);
      current_width = out_w;
    }
  }
  result.rgb = current;
  return result;
}

}  // namespace image
}  // namespace llm
