// Сборка входа Gemma 4 (см. nn/gemma4_inputs.h).
#include "nn/gemma4_inputs.h"

#include "autograd/ops.h"
#include "core/check.h"

namespace llm {
namespace nn {

using autograd::Var;

ImageFeatures gemma4_multimodal_features(const std::vector<int32_t>& ids,
                                         const Gemma4Tokens& tokens,
                                         const Gemma4Media& media,
                                         int64_t text_hidden) {
  LLM_CHECK_MSG(tokens.image != tokens.video && tokens.image != tokens.audio &&
                    tokens.video != tokens.audio,
                "токены заглушек разных видов совпадают");
  std::vector<int32_t> image_places, video_places, audio_places;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const int32_t at = static_cast<int32_t>(i);
    if (ids[i] == tokens.image) {
      image_places.push_back(at);
    } else if (ids[i] == tokens.video) {
      video_places.push_back(at);
    } else if (ids[i] == tokens.audio) {
      audio_places.push_back(at);
    }
  }

  ImageFeatures out;
  std::vector<Var> parts;
  const auto put = [&](const char* what, const std::vector<int32_t>& places,
                       const Var* features) {
    if (places.empty()) {
      LLM_CHECK_MSG(
          features == nullptr,
          "признаки " << what << " есть, а мест для них в тексте нет");
      return;
    }
    LLM_CHECK_MSG(features != nullptr, "в тексте " << places.size() << " мест "
                                                   << what
                                                   << ", а признаков нет");
    LLM_CHECK_MSG(
        features->shape().rank() == 2 &&
            features->shape().dim(0) == static_cast<int64_t>(places.size()) &&
            features->shape().dim(1) == text_hidden,
        "признаков " << what << " " << features->shape() << " при "
                     << places.size() << " местах");
    out.positions.insert(out.positions.end(), places.begin(), places.end());
    parts.push_back(*features);
  };
  put("изображений", image_places, media.image_features);
  put("видео", video_places, media.video_features);

  // Звук: только настоящие кадры.
  Var audio_rows;
  const Var* audio = nullptr;
  if (media.audio_features != nullptr) {
    LLM_CHECK_MSG(media.audio_invalid != nullptr &&
                      static_cast<int64_t>(media.audio_invalid->size()) ==
                          media.audio_features->shape().dim(0),
                  "маска звука не совпадает по длине с признаками");
    std::vector<int32_t> valid;
    for (std::size_t t = 0; t < media.audio_invalid->size(); ++t) {
      if (!(*media.audio_invalid)[t]) valid.push_back(static_cast<int32_t>(t));
    }
    audio_rows = autograd::take_rows(*media.audio_features, valid);
    audio = &audio_rows;
  }
  put("звука", audio_places, audio);

  if (parts.empty()) {
    out.features = Var::constant(Tensor::zeros(Shape({0, text_hidden})));
  } else {
    out.features = parts.size() == 1 ? parts[0] : autograd::cat(parts, 0);
  }
  return out;
}

}  // namespace nn
}  // namespace llm
