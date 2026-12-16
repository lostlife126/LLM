#include "nn/qwen_video_input.h"

#include <algorithm>
#include <cmath>

#include "core/check.h"

namespace llm {
namespace nn {

namespace {

// Python round(): к ближайшему целому, половина — к чётному.
int64_t round_even(double v) { return static_cast<int64_t>(std::nearbyint(v)); }

// int(x * 1.05) у них: умножение во double и отбрасывание дробной части.
int64_t scaled_min(int64_t min_pixels) {
  return static_cast<int64_t>(static_cast<double>(min_pixels) * 1.05);
}

void validate_size(const QwenVideoSize& s) {
  LLM_CHECK_MSG(
      s.patch_size >= 1 && s.merge_size >= 1 && s.temporal_patch_size >= 1,
      "размеры патча " << s.patch_size << ", слияния " << s.merge_size
                       << ", времени " << s.temporal_patch_size);
  // resize: `not size.shortest_edge or not size.longest_edge` — отказ.
  LLM_CHECK_MSG(s.min_pixels > 0 && s.max_pixels > 0,
                "пределы площади " << s.min_pixels << ", " << s.max_pixels);
}

// smart_resize из video_processing_qwen3_vl.py (с числом кадров).
void qwen3_smart_resize(int64_t num_frames, int64_t height, int64_t width,
                        int64_t temporal_factor, int64_t factor,
                        int64_t min_pixels, int64_t max_pixels, int64_t* out_h,
                        int64_t* out_w) {
  LLM_CHECK_MSG(num_frames >= temporal_factor,
                "кадров " << num_frames << " меньше временного множителя "
                          << temporal_factor);
  LLM_CHECK_MSG(height >= 1 && width >= 1, "кадр " << height << "x" << width);
  if (height < factor || width < factor) {
    const double scale = std::max(static_cast<double>(factor) / height,
                                  static_cast<double>(factor) / width);
    height = static_cast<int64_t>(height * scale);
    width = static_cast<int64_t>(width * scale);
  }
  const int64_t longer = std::max(height, width);
  const int64_t shorter = std::min(height, width);
  LLM_CHECK_MSG(shorter >= 1 && static_cast<double>(longer) / shorter <= 200.0,
                "отношение сторон больше 200: " << longer << "/" << shorter);
  int64_t h_bar = round_even(static_cast<double>(height) / factor) * factor;
  int64_t w_bar = round_even(static_cast<double>(width) / factor) * factor;
  const int64_t t_bar =
      (num_frames + temporal_factor - 1) / temporal_factor * temporal_factor;
  if (t_bar * h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(static_cast<double>(t_bar) * height * width /
                                  static_cast<double>(max_pixels));
    h_bar = std::max<int64_t>(
        factor,
        static_cast<int64_t>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max<int64_t>(
        factor,
        static_cast<int64_t>(std::floor(width / beta / factor)) * factor);
  } else if (t_bar * h_bar * w_bar < min_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) /
                  (static_cast<double>(t_bar) * height * width));
    h_bar = static_cast<int64_t>(std::ceil(height * beta / factor)) * factor;
    w_bar = static_cast<int64_t>(std::ceil(width * beta / factor)) * factor;
  }
  *out_h = h_bar;
  *out_w = w_bar;
}

}  // namespace

void qwen_video_target_size(QwenVideoFamily family, int64_t num_frames,
                            int64_t height, int64_t width,
                            const QwenVideoSize& size, int64_t* out_height,
                            int64_t* out_width) {
  validate_size(size);
  LLM_CHECK_MSG(num_frames >= 1, "кадров " << num_frames);
  const int64_t factor = size.patch_size * size.merge_size;
  int64_t max_pixels = size.max_pixels;
  if (family == QwenVideoFamily::kQwen2) {
    if (size.cap_pixels_per_frame) {
      // total_pixels = int(max_video_tokens * factor^2 * 0.9); доля кадра —
      // total_pixels * temporal_factor // num_frames.
      const int64_t total = static_cast<int64_t>(
          static_cast<double>(size.max_video_tokens * factor * factor) * 0.9);
      max_pixels = std::max(
          std::min(max_pixels, total * size.temporal_patch_size / num_frames),
          scaled_min(size.min_pixels));
    }
    // smart_resize без числа кадров — та же функция, что у картинок.
    smart_resize(height, width, factor, size.min_pixels, max_pixels, out_height,
                 out_width);
    return;
  }
  if (size.cap_pixels_per_frame) {
    const int64_t frame_cap = size.max_video_tokens * factor * factor;
    const int64_t per_frame =
        std::max(std::min(frame_cap, size.max_pixels / num_frames),
                 scaled_min(size.min_pixels));
    max_pixels = per_frame * num_frames;
  }
  qwen3_smart_resize(num_frames, height, width, size.temporal_patch_size,
                     factor, size.min_pixels, max_pixels, out_height,
                     out_width);
}

int64_t qwen_video_patch_count(QwenVideoFamily family, int64_t num_frames,
                               int64_t height, int64_t width,
                               const QwenVideoSize& size) {
  QwenVideoSize used = size;
  // get_num_of_video_patches Qwen2-VL не знает про предел на кадр.
  if (family == QwenVideoFamily::kQwen2) used.cap_pixels_per_frame = false;
  int64_t h = 0, w = 0;
  qwen_video_target_size(family, num_frames, height, width, used, &h, &w);
  const int64_t tp = size.temporal_patch_size;
  const int64_t grid_t = (num_frames + tp - 1) / tp;
  return grid_t * (h / size.patch_size) * (w / size.patch_size);
}

std::vector<int64_t> qwen2_video_sample_indices(
    int64_t total_frames, double video_fps, int64_t num_frames, double fps,
    int64_t temporal_patch_size, int64_t min_frames, int64_t max_frames) {
  LLM_CHECK_MSG(
      total_frames >= 1 && temporal_patch_size >= 1,
      "кадров " << total_frames << ", временной патч " << temporal_patch_size);
  LLM_CHECK_MSG(!(fps > 0 && num_frames > 0),
                "num_frames и fps взаимно исключают друг друга");
  const double tp = static_cast<double>(temporal_patch_size);
  int64_t n = 0;
  bool have = false;
  if (num_frames > 0) {
    n = round_even(static_cast<double>(num_frames) / tp) * temporal_patch_size;
    have = true;
  } else if (fps > 0) {
    LLM_CHECK_MSG(video_fps > 0, "для выборки по fps нужна частота видео");
    const int64_t cap =
        static_cast<int64_t>(std::floor(
            static_cast<double>(std::min(max_frames, total_frames)) / tp)) *
        temporal_patch_size;
    double want = static_cast<double>(total_frames) / video_fps * fps;
    want = std::min(
        std::max(want, static_cast<double>(min_frames)),
        std::min(static_cast<double>(cap), static_cast<double>(total_frames)));
    n = static_cast<int64_t>(std::floor(want / tp)) * temporal_patch_size;
    have = true;
  }
  std::vector<int64_t> out;
  if (!have) {
    for (int64_t i = 0; i < total_frames; ++i) out.push_back(i);
    return out;
  }
  LLM_CHECK_MSG(n <= total_frames,
                "выбрано кадров " << n << " больше, чем " << total_frames);
  LLM_CHECK_MSG(n >= 1, "выбрано кадров " << n);
  // arange(0, total, total / n): число элементов — ceil(total / шаг) в double,
  // значение — i * шаг, затем float32 и int() (отбрасывание дробной части).
  const double step =
      static_cast<double>(total_frames) / static_cast<double>(n);
  const int64_t count =
      static_cast<int64_t>(std::ceil(static_cast<double>(total_frames) / step));
  for (int64_t i = 0; i < count; ++i)
    out.push_back(static_cast<int64_t>(static_cast<float>(i * step)));
  return out;
}

std::vector<int64_t> qwen3_video_sample_indices(int64_t total_frames,
                                                double video_fps,
                                                int64_t num_frames, double fps,
                                                int64_t min_frames,
                                                int64_t max_frames) {
  LLM_CHECK_MSG(total_frames >= 1, "кадров " << total_frames);
  LLM_CHECK_MSG(!(fps > 0 && num_frames > 0),
                "num_frames и fps взаимно исключают друг друга");
  int64_t n = num_frames;
  if (n <= 0 && fps > 0) {
    LLM_CHECK_MSG(video_fps > 0, "для выборки по fps нужна частота видео");
    n = static_cast<int64_t>(static_cast<double>(total_frames) / video_fps *
                             fps);
    n = std::min(std::min(std::max(n, min_frames), max_frames), total_frames);
  }
  if (n <= 0) n = std::min(std::max(total_frames, min_frames), max_frames);
  LLM_CHECK_MSG(n >= 1, "выбрано кадров " << n);
  // numpy.linspace(0, total - 1, n): шаг (stop - start) / (n - 1), последний
  // элемент равен stop точно; затем round() (половина — к чётному).
  std::vector<int64_t> out;
  const double stop = static_cast<double>(total_frames - 1);
  for (int64_t i = 0; i < n; ++i) {
    double y = 0.0;
    if (n > 1) {
      y = i == n - 1 ? stop : static_cast<double>(i) * (stop / (n - 1));
    }
    out.push_back(round_even(y));
  }
  return out;
}

Tensor qwen_vl_prepare_video(const std::vector<image::Image>& frames,
                             const VisionConfig& config, QwenVideoFamily family,
                             const QwenVideoSize& size, VisionGrid* grid) {
  config.validate();
  validate_size(size);
  LLM_CHECK_MSG(!frames.empty(), "видео без кадров");
  LLM_CHECK_MSG(config.patch_size == size.patch_size &&
                    config.spatial_merge_size == size.merge_size &&
                    config.temporal_patch_size == size.temporal_patch_size,
                "параметры башни и размера видео расходятся");
  LLM_CHECK_MSG(config.in_channels == 3 && config.image_mean.size() == 3 &&
                    config.image_std.size() == 3,
                "нужны три канала, среднее и разброс");
  for (const image::Image& f : frames) {
    LLM_CHECK_MSG(f.height == frames[0].height && f.width == frames[0].width,
                  "кадры разного размера");
  }
  const int64_t num_frames = static_cast<int64_t>(frames.size());
  int64_t height = 0, width = 0;
  qwen_video_target_size(family, num_frames, frames[0].height, frames[0].width,
                         size, &height, &width);
  std::vector<Tensor> chw;
  for (const image::Image& f : frames) {
    chw.push_back(image::to_chw_tensor(
        image::resize(f, height, width, image::ResizeFilter::kBicubic)));
  }
  const int64_t p = size.patch_size, m = size.merge_size,
                tp = size.temporal_patch_size;
  LLM_CHECK_MSG(height % (p * m) == 0 && width % (p * m) == 0,
                "размер " << height << "x" << width << " не кратен " << p * m);
  const int64_t gh = height / p, gw = width / p;
  const int64_t gt = (num_frames + tp - 1) / tp;
  const float* const mean = config.image_mean.data();
  const float* const stddev = config.image_std.data();
  Tensor out = Tensor::uninitialized(Shape({gt * gh * gw, config.patch_dim()}));
  int64_t row = 0;
  for (int64_t t = 0; t < gt; ++t) {
    for (int64_t by = 0; by < gh / m; ++by) {
      for (int64_t bx = 0; bx < gw / m; ++bx) {
        for (int64_t iy = 0; iy < m; ++iy) {
          for (int64_t ix = 0; ix < m; ++ix) {
            float* dst = out.data() + row * config.patch_dim();
            for (int64_t c = 0; c < 3; ++c) {
              for (int64_t k = 0; k < tp; ++k) {
                // Недостающие кадры — повтор последнего.
                const int64_t frame = std::min(t * tp + k, num_frames - 1);
                const float* src = chw[static_cast<size_t>(frame)].data();
                for (int64_t py = 0; py < p; ++py) {
                  for (int64_t px = 0; px < p; ++px) {
                    const int64_t y = (by * m + iy) * p + py;
                    const int64_t x = (bx * m + ix) * p + px;
                    const float value =
                        src[(c * height + y) * width + x] * (1.0f / 255.0f);
                    *dst++ = (value - mean[c]) / stddev[c];
                  }
                }
              }
            }
            ++row;
          }
        }
      }
    }
  }
  grid->t = gt;
  grid->h = gh;
  grid->w = gw;
  return out;
}

}  // namespace nn
}  // namespace llm
