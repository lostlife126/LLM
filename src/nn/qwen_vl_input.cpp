#include "nn/qwen_vl_input.h"

#include <cstdio>

#include "core/check.h"

namespace llm {
namespace nn {

namespace {

// Число токенов одной картинки или видео; merge_size > 0 проверяется здесь,
// чтобы деление на нуль не прошло молча.
int64_t checked_merge2(int64_t merge_size) {
  LLM_CHECK_MSG(!(merge_size <= 0), "qwen_vl: merge_size <= 0");
  return merge_size * merge_size;
}

std::string repeat(const std::string& s, int64_t n) {
  std::string out;
  out.reserve(s.size() * static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) out += s;
  return out;
}

// Находит все вхождения токена в тексте (без пересечений), слева направо.
std::vector<size_t> find_all(const std::string& text, const std::string& tok) {
  std::vector<size_t> pos;
  if (tok.empty()) return pos;
  size_t p = text.find(tok);
  while (p != std::string::npos) {
    pos.push_back(p);
    p = text.find(tok, p + tok.size());
  }
  return pos;
}

}  // namespace

int64_t qwen_vl_soft_tokens(const VisionGrid& grid, int64_t merge_size) {
  const int64_t m2 = checked_merge2(merge_size);
  LLM_CHECK_MSG(grid.t > 0 && grid.h > 0 && grid.w > 0,
                "qwen_vl_soft_tokens: пустая сетка");
  // В исходнике prod() // merge^2 молча округляет вниз; сетка, не кратная
  // слиянию, означала бы рассинхрон с башней, поэтому отказываем.
  LLM_CHECK_MSG(!(grid.patches() % m2 != 0),
                "qwen_vl_soft_tokens: число патчей не кратно merge_size^2");
  return grid.patches() / m2;
}

std::string qwen2_vl_replacement(const std::string& token,
                                 const VisionGrid& grid, int64_t merge_size) {
  return repeat(token, qwen_vl_soft_tokens(grid, merge_size));
}

std::vector<double> qwen3_vl_timestamps(std::vector<int64_t> frame_indices,
                                        double fps,
                                        int64_t temporal_patch_size) {
  LLM_CHECK_MSG(!(temporal_patch_size <= 0),
                "qwen3_vl_timestamps: temporal_patch_size <= 0");
  LLM_CHECK_MSG(!(frame_indices.empty()), "qwen3_vl_timestamps: нет кадров");
  // fps == None в исходнике заменяется на 24; решение о подстановке — за
  // вызывающим, здесь частота обязана быть положительной.
  LLM_CHECK_MSG(fps > 0, "qwen3_vl_timestamps: fps <= 0");
  while (static_cast<int64_t>(frame_indices.size()) % temporal_patch_size != 0)
    frame_indices.push_back(frame_indices.back());
  std::vector<double> ts;
  ts.reserve(frame_indices.size());
  for (int64_t idx : frame_indices)
    ts.push_back(static_cast<double>(idx) / fps);
  std::vector<double> out;
  for (size_t i = 0; i < ts.size();
       i += static_cast<size_t>(temporal_patch_size))
    out.push_back(
        (ts[i] + ts[i + static_cast<size_t>(temporal_patch_size) - 1]) / 2.0);
  return out;
}

std::string qwen3_vl_video_replacement(const std::string& video_token,
                                       const std::string& vision_start,
                                       const std::string& vision_end,
                                       const VisionGrid& grid,
                                       int64_t merge_size,
                                       const std::vector<double>& timestamps) {
  const int64_t m2 = checked_merge2(merge_size);
  LLM_CHECK_MSG(!(grid.t <= 0 || grid.h <= 0 || grid.w <= 0),
                "qwen3_vl_video_replacement: пустая сетка");
  LLM_CHECK_MSG(!((grid.h * grid.w) % m2 != 0),
                "qwen3_vl_video_replacement: h*w не кратно merge_size^2");
  LLM_CHECK_MSG(!(static_cast<int64_t>(timestamps.size()) != grid.t),
                "qwen3_vl_video_replacement: меток времени не по числу кадров");
  const int64_t frame_seqlen = grid.h * grid.w / m2;
  std::string out;
  for (int64_t f = 0; f < grid.t; ++f) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "<%.1f seconds>",
                  timestamps[static_cast<size_t>(f)]);
    out += buf;
    out += vision_start;
    out += repeat(video_token, frame_seqlen);
    out += vision_end;
  }
  return out;
}

std::string qwen3_vl_collapse_video_wrapper(const std::string& text,
                                            const std::string& vision_start,
                                            const std::string& video_token,
                                            const std::string& vision_end) {
  const std::string wrapped = vision_start + video_token + vision_end;
  if (wrapped.empty()) return text;
  std::string out;
  size_t from = 0;
  for (size_t p = text.find(wrapped); p != std::string::npos;
       p = text.find(wrapped, from)) {
    out.append(text, from, p - from);
    out += video_token;
    from = p + wrapped.size();
  }
  out.append(text, from, std::string::npos);
  return out;
}

std::string qwen_vl_expand_text(
    const std::string& text, const std::string& image_token,
    const std::vector<std::string>& image_replacements,
    const std::string& video_token,
    const std::vector<std::string>& video_replacements) {
  const std::vector<size_t> ip = find_all(text, image_token);
  const std::vector<size_t> vp = find_all(text, video_token);
  LLM_CHECK_MSG(ip.size() == image_replacements.size(),
                "qwen_vl_expand_text: заглушек картинки и замен разное число");
  LLM_CHECK_MSG(!(vp.size() != video_replacements.size()),
                "qwen_vl_expand_text: заглушек видео и замен разное число");
  // Слияние двух упорядоченных списков позиций: токены не пересекаются, если
  // один не является подстрокой другого; иначе порядок неоднозначен.
  std::string out;
  size_t from = 0, i = 0, v = 0;
  while (i < ip.size() || v < vp.size()) {
    const bool take_image = v == vp.size() || (i < ip.size() && ip[i] < vp[v]);
    const size_t p = take_image ? ip[i] : vp[v];
    LLM_CHECK_MSG(
        !(p < from),
        "qwen_vl_expand_text: заглушки картинки и видео пересекаются");
    out.append(text, from, p - from);
    if (take_image) {
      out += image_replacements[i];
      from = p + image_token.size();
      ++i;
    } else {
      out += video_replacements[v];
      from = p + video_token.size();
      ++v;
    }
  }
  out.append(text, from, std::string::npos);
  return out;
}

std::vector<MropeSegment> qwen_vl_mrope_segments(
    const std::vector<int32_t>& ids, int32_t image_token, int32_t video_token,
    const std::vector<VisionGrid>& image_grids,
    const std::vector<VisionGrid>& video_grids, int64_t merge_size,
    bool split_video_frames) {
  const int64_t m2 = checked_merge2(merge_size);
  LLM_CHECK_MSG(image_token != video_token,
                "токены картинки и видео совпадают: " << image_token);
  std::vector<VisionGrid> videos;
  for (const VisionGrid& g : video_grids) {
    if (!split_video_frames) {
      videos.push_back(g);
      continue;
    }
    LLM_CHECK_MSG(g.t > 0, "число кадров видео " << g.t);
    VisionGrid frame = g;
    frame.t = 1;
    for (int64_t f = 0; f < g.t; ++f) videos.push_back(frame);
  }
  std::vector<MropeSegment> out;
  size_t next_image = 0, next_video = 0;
  size_t i = 0;
  while (i < ids.size()) {
    const int type =
        ids[i] == image_token ? 1 : (ids[i] == video_token ? 2 : 0);
    size_t j = i;
    while (j < ids.size() &&
           (ids[j] == image_token ? 1 : (ids[j] == video_token ? 2 : 0)) ==
               type)
      ++j;
    MropeSegment seg;
    const int64_t run = static_cast<int64_t>(j - i);
    if (type == 0) {
      seg.length = run;
    } else {
      const std::vector<VisionGrid>& grids = type == 1 ? image_grids : videos;
      size_t& next = type == 1 ? next_image : next_video;
      LLM_CHECK_MSG(next < grids.size(),
                    "заглушек " << (type == 1 ? "картинок" : "видео")
                                << " больше, чем сеток");
      const VisionGrid& g = grids[next++];
      LLM_CHECK_MSG(g.t > 0 && g.h > 0 && g.w > 0 && g.h % merge_size == 0 &&
                        g.w % merge_size == 0,
                    "сетка " << g.t << "x" << g.h << "x" << g.w
                             << " не делится на слияние " << merge_size);
      LLM_CHECK_MSG(run == g.patches() / m2,
                    "кусок из " << run << " токенов не совпал с сеткой на "
                                << g.patches() / m2);
      seg.vision = true;
      seg.grid_t = g.t;
      seg.grid_h = g.h / merge_size;
      seg.grid_w = g.w / merge_size;
    }
    out.push_back(seg);
    i = j;
  }
  LLM_CHECK_MSG(
      next_image == image_grids.size(),
      "неиспользованных сеток картинок: " << image_grids.size() - next_image);
  LLM_CHECK_MSG(next_video == videos.size(),
                "неиспользованных сеток видео: " << videos.size() - next_video);
  return out;
}

}  // namespace nn
}  // namespace llm
