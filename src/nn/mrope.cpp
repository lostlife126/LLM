#include "nn/mrope.h"

#include <algorithm>

#include "core/check.h"

namespace llm {
namespace nn {

MropeLayout mrope_layout(const std::vector<MropeSegment>& segments) {
  MropeLayout layout;
  int64_t current = 0;  // current_pos у transformers
  int64_t tokens = 0;
  for (std::size_t i = 0; i < segments.size(); ++i) {
    const MropeSegment& part = segments[i];
    if (!part.vision) {
      LLM_CHECK_MSG(part.length >= 0, "длина текста " << part.length);
      for (int64_t k = 0; k < part.length; ++k) {
        for (int axis = 0; axis < 3; ++axis) {
          layout.positions.axis[axis].push_back(current + k);
        }
      }
      current += part.length;
      tokens += part.length;
      continue;
    }
    LLM_CHECK_MSG(part.grid_t > 0 && part.grid_h > 0 && part.grid_w > 0,
                  "сетка изображения " << part.grid_t << "x" << part.grid_h
                                       << "x" << part.grid_w << " пуста");
    int64_t top = current;
    for (int64_t t = 0; t < part.grid_t; ++t) {
      // (arange(T) * time_interval).long(): умножение во float, усечение к
      // нулю; позиции неотрицательны, поэтому это целая часть.
      const int64_t moment = static_cast<int64_t>(
          static_cast<float>(t) * static_cast<float>(part.time_interval));
      for (int64_t h = 0; h < part.grid_h; ++h) {
        for (int64_t w = 0; w < part.grid_w; ++w) {
          const int64_t time_pos = current + moment;
          const int64_t height_pos = current + h;
          const int64_t width_pos = current + w;
          layout.positions.axis[0].push_back(time_pos);
          layout.positions.axis[1].push_back(height_pos);
          layout.positions.axis[2].push_back(width_pos);
          top = std::max(top,
                         std::max(time_pos, std::max(height_pos, width_pos)));
          ++tokens;
        }
      }
    }
    current = top + 1;
  }
  layout.delta = tokens == 0 ? 0 : current - tokens;
  return layout;
}

MropePositions mrope_text_positions(int64_t first, int64_t length,
                                    int64_t delta) {
  LLM_CHECK_MSG(length >= 0, "длина блока " << length);
  MropePositions out;
  for (int axis = 0; axis < 3; ++axis) {
    for (int64_t i = 0; i < length; ++i) {
      out.axis[axis].push_back(first + delta + i);
    }
  }
  return out;
}

}  // namespace nn
}  // namespace llm
