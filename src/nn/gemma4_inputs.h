// Сборка входа Gemma 4 из текста, картинок, видео и звука: что кладётся на
// места токенов-заглушек.
//
// Источник (прочитан): modeling_gemma4.py, Gemma4Model.forward,
// get_placeholder_mask, get_image_features, get_video_features,
// get_audio_features.
//
// Порядок у них. Места токенов image_token_id, video_token_id и
// audio_token_id находятся по идентификаторам; на каждый вид места занимают
// признаки башни по порядку (masked_scatter), и число мест обязано равняться
// числу признаков. Признаки изображений и видео — строки после проектора
// embed_vision (кадры видео склеены подряд в порядке кадров); признаки звука —
// строки после embed_audio, но только настоящие кадры (audio_features[mask] у
// них). Токены границ (boi, eoi, boa, eoa) — обычные токены текста с обычной
// строкой таблицы. Результат — ImageFeatures для Model::forward_with_images;
// строка таблицы по слоям на этих местах — строка pad (см. Model).

#ifndef LLM_NN_GEMMA4_INPUTS_H_
#define LLM_NN_GEMMA4_INPUTS_H_

#include <cstdint>
#include <vector>

#include "autograd/node.h"
#include "nn/model.h"

namespace llm {
namespace nn {

struct Gemma4Tokens {
  int64_t image = 258880;
  int64_t video = 258884;
  int64_t audio = 258881;
};

// Признаки по видам; nullptr — такого вида во входе нет (мест в тексте для
// него тогда быть не должно). audio_invalid — маска заполнителей той же длины,
// что audio_features (её возвращает Gemma4AudioEncoder::encode).
struct Gemma4Media {
  const autograd::Var* image_features = nullptr;
  const autograd::Var* video_features = nullptr;
  const autograd::Var* audio_features = nullptr;
  const std::vector<char>* audio_invalid = nullptr;
};

ImageFeatures gemma4_multimodal_features(const std::vector<int32_t>& ids,
                                         const Gemma4Tokens& tokens,
                                         const Gemma4Media& media,
                                         int64_t text_hidden);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_GEMMA4_INPUTS_H_
