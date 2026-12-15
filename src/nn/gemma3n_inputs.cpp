// Сборка входа Gemma 3n (порядок подстановки — в nn/gemma3n_inputs.h).
//
// Идея одна: пройти по токенам текста, разложить позиции на четыре кучки
// (места изображений, места звука, жёсткие токены словаря зрения, жёсткие
// токены словаря звука), для каждой кучки получить строки нужной ширины и
// отдать модели пары «позиция — строка». Порядок кучек внутри ImageFeatures
// не важен: модель подставляет строки по позициям.
#include "nn/gemma3n_inputs.h"

#include <algorithm>

#include "autograd/ops.h"
#include "core/check.h"

namespace llm {
namespace nn {

using autograd::Var;

ImageFeatures gemma3n_multimodal_features(const std::vector<int32_t>& ids,
                                          const Gemma3nTokens& tokens,
                                          const Gemma3nMedia& media,
                                          int64_t text_hidden) {
  const int64_t vision_offset = tokens.vision_offset;
  const int64_t audio_offset = tokens.audio_offset;
  const int64_t vision_size =
      media.vision != nullptr ? media.vision->config().vocab_size : 0;
  const int64_t audio_size =
      media.audio != nullptr ? media.audio->config().vocab_size : 0;
  LLM_CHECK_MSG(media.vision == nullptr ||
                    media.vision->config().vocab_offset == vision_offset,
                "vocab_offset проектора зрения не совпадает с границей");
  LLM_CHECK_MSG(media.audio == nullptr ||
                    media.audio->config().vocab_offset == audio_offset,
                "vocab_offset проектора звука не совпадает с границей");

  std::vector<int32_t> image_places, audio_places;
  std::vector<int32_t> vision_hard_places, vision_hard_ids;
  std::vector<int32_t> audio_hard_places, audio_hard_ids;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const int64_t id = ids[i];
    const int32_t at = static_cast<int32_t>(i);
    if (id == tokens.image) {
      image_places.push_back(at);
    } else if (id == tokens.audio) {
      audio_places.push_back(at);
    } else if (id >= vision_offset && id < audio_offset) {
      // Токен словаря зрения без своего проектора — отказ: у них его строку
      // даёт embed_vision, и молча оставить строку таблицы значило бы
      // подменить вход.
      LLM_CHECK_MSG(media.vision != nullptr,
                    "токен " << id << " из словаря зрения, а проектора нет");
      vision_hard_places.push_back(at);
      vision_hard_ids.push_back(static_cast<int32_t>(id - vision_offset));
    } else if (id >= audio_offset) {
      LLM_CHECK_MSG(media.audio != nullptr,
                    "токен " << id << " из словаря звука, а проектора нет");
      audio_hard_places.push_back(at);
      audio_hard_ids.push_back(static_cast<int32_t>(id - audio_offset));
    }
  }

  ImageFeatures out;
  std::vector<Var> parts;
  const auto put = [&](const std::vector<int32_t>& places, const Var& rows) {
    out.positions.insert(out.positions.end(), places.begin(), places.end());
    parts.push_back(rows);
  };

  if (!image_places.empty()) {
    LLM_CHECK_MSG(media.image_features != nullptr,
                  "в тексте " << image_places.size()
                              << " мест изображения, а признаков нет");
    const Var& f = *media.image_features;
    LLM_CHECK_MSG(
        f.shape().rank() == 2 &&
            f.shape().dim(0) == static_cast<int64_t>(image_places.size()) &&
            f.shape().dim(1) == text_hidden,
        "признаков изображения " << f.shape() << " при " << image_places.size()
                                 << " местах");
    put(image_places, f);
  } else {
    LLM_CHECK_MSG(media.image_features == nullptr,
                  "признаки изображения есть, а мест для них в тексте нет");
  }

  if (!audio_places.empty()) {
    LLM_CHECK_MSG(
        media.audio != nullptr && media.audio_features != nullptr &&
            media.audio_invalid != nullptr,
        "в тексте " << audio_places.size() << " мест звука, а признаков нет");
    const Var& f = *media.audio_features;
    const int64_t frames = f.shape().dim(0);
    LLM_CHECK_MSG(
        f.shape().rank() == 2 && f.shape().dim(1) == text_hidden &&
            static_cast<int64_t>(media.audio_invalid->size()) == frames &&
            frames <= tokens.audio_soft_tokens,
        "признаков звука " << f.shape() << " при маске из "
                           << media.audio_invalid->size() << " и лимите "
                           << tokens.audio_soft_tokens);
    // Строка заполнителя — жёсткий токен text_vocab - 1 (последний токен
    // словаря текста; в словаре звука он стоит в самом конце). Им у них
    // заменены кадры-заполнители и им же дополняется звук до лимита, чтобы
    // число мягких токенов в тексте не зависело от длины записи.
    const int64_t pad_id = tokens.text_vocab - 1 - audio_offset;
    LLM_CHECK_MSG(pad_id >= 0 && pad_id < audio_size,
                  "токен заполнителя звука " << pad_id << " вне словаря из "
                                             << audio_size);
    const Var pad = media.audio->embed_hard({static_cast<int32_t>(pad_id)});
    // Заменённые строки: где заполнитель, там pad; дополнение до лимита.
    Tensor valid = Tensor::zeros(Shape({frames, 1}));
    for (int64_t t = 0; t < frames; ++t)
      valid.data()[t] =
          (*media.audio_invalid)[static_cast<std::size_t>(t)] ? 0.0f : 1.0f;
    Tensor closed = Tensor::zeros(Shape({frames, 1}));
    for (int64_t t = 0; t < frames; ++t)
      closed.data()[t] = 1.0f - valid.data()[t];
    Var rows = autograd::add(autograd::mul(f, Var::constant(valid)),
                             autograd::mul(Var::constant(closed), pad));
    const int64_t extra = tokens.audio_soft_tokens - frames;
    if (extra > 0) {
      rows = autograd::cat(
          {rows, autograd::expand(pad, Shape({extra, text_hidden}))}, 0);
    }
    LLM_CHECK_MSG(
        rows.shape().dim(0) == static_cast<int64_t>(audio_places.size()),
        "мест звука " << audio_places.size() << ", признаков "
                      << rows.shape().dim(0));
    put(audio_places, rows);
  } else {
    LLM_CHECK_MSG(media.audio_features == nullptr,
                  "признаки звука есть, а мест для них в тексте нет");
  }

  if (!vision_hard_places.empty()) {
    LLM_CHECK_MSG(vision_hard_ids.empty() ||
                      (*std::max_element(vision_hard_ids.begin(),
                                         vision_hard_ids.end()) < vision_size),
                  "токен словаря зрения вне таблицы из " << vision_size);
    put(vision_hard_places, media.vision->embed_hard(vision_hard_ids));
  }
  if (!audio_hard_places.empty()) {
    LLM_CHECK_MSG(*std::max_element(audio_hard_ids.begin(),
                                    audio_hard_ids.end()) < audio_size,
                  "токен словаря звука вне таблицы из " << audio_size);
    put(audio_hard_places, media.audio->embed_hard(audio_hard_ids));
  }

  if (!parts.empty())
    out.features = parts.size() == 1 ? parts[0] : autograd::cat(parts, 0);
  return out;
}

}  // namespace nn
}  // namespace llm
