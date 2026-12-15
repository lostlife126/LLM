// Сборка входа Gemma 3n из текста, картинок и звука: что кладётся на места
// токенов-заглушек и токенов словарей модальностей.
//
// Источник (прочитан): modeling_gemma3n.py, Gemma3nModel.forward,
// get_placeholder_mask, get_image_features, get_audio_features.
//
// Порядок у них. (1) Токены из диапазона словаря зрения [vision.vocab_offset,
// audio.vocab_offset) заменяются жёсткой строкой embed_vision(id - offset);
// токены от audio.vocab_offset и выше — embed_audio(id - offset). (2) Места
// image_token_id (он сам лежит в диапазоне зрения) занимают мягкие признаки
// изображений, по порядку. (3) Мягкие признаки звука: строки заполнителей
// заменяются строкой жёсткого токена vocab_size - 1 словаря текста, затем
// признаки дополняются той же строкой до audio_soft_tokens_per_image; места
// audio_token_id занимают они. Число мест обязано равняться числу признаков.
// Результат — ImageFeatures: строки, подставляемые в эмбеддинги модели
// (Model::forward_with_images), позиции — плоские номера «батч, позиция».

#ifndef LLM_NN_GEMMA3N_INPUTS_H_
#define LLM_NN_GEMMA3N_INPUTS_H_

#include <cstdint>
#include <vector>

#include "autograd/node.h"
#include "nn/gemma3n_audio.h"
#include "nn/mobilenet_v5.h"
#include "nn/model.h"

namespace llm {
namespace nn {

struct Gemma3nTokens {
  int64_t image = 262145;
  int64_t audio = 262273;
  // Размер словаря текста: последний его токен — строка заполнителя звука.
  int64_t text_vocab = 262400;
  int64_t audio_soft_tokens = 188;
  // Границы словарей модальностей в номерах токенов (vocab_offset у
  // embed_vision и embed_audio).
  int64_t vision_offset = 262144;
  int64_t audio_offset = 262272;
};

// Мягкие признаки изображений (число_изображений * 256, text_hidden), уже
// после embed_soft: порядок изображений — порядок мест image_token_id.
// Звук: audio_features — (кадры, text_hidden) после embed_soft, audio_invalid —
// маска заполнителей той же длины (encode её возвращает).
struct Gemma3nMedia {
  const MobileNetV5Encoder* vision = nullptr;
  const autograd::Var* image_features = nullptr;
  const Gemma3nAudioEncoder* audio = nullptr;
  const autograd::Var* audio_features = nullptr;
  const std::vector<char>* audio_invalid = nullptr;
};

ImageFeatures gemma3n_multimodal_features(const std::vector<int32_t>& ids,
                                          const Gemma3nTokens& tokens,
                                          const Gemma3nMedia& media,
                                          int64_t text_hidden);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_GEMMA3N_INPUTS_H_
