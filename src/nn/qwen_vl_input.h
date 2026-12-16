// Текст запроса Qwen-VL: сколько токенов-заглушек занимает картинка или видео
// и чем заглушка заменяется.
//
// Источники (прочитаны): processing_qwen2_vl.py (Qwen2VLProcessor:
// replace_image_token, replace_video_token), processing_qwen3_vl.py
// (Qwen3VLProcessor: replace_video_token, _calculate_timestamps,
// get_text_with_replacements), processing_utils.py
// (ProcessorMixin.get_text_with_replacements). Qwen2.5-VL берёт процессор
// Qwen2-VL. НЕ читались: шаблон чата (он ставит <|vision_start|> и
// <|vision_end|> вокруг заглушек), выбор кадров видео и метаданные (fps,
// индексы кадров), «помеченные» токены пользовательского ввода (_UNMARKED у
// них пропускает заглушки, набранные пользователем буквально; у нас такой
// пометки нет, и в тексте считаются все вхождения).
//
// Число токенов: t * h * w патчей сетки, делённое на merge^2 (слияние
// соседних патчей башней).
//
// Картинка и видео Qwen2-VL / Qwen2.5-VL: заглушка заменяется строкой из
// этого числа одинаковых токенов. Видео Qwen3-VL: на каждый кадр (t сетки)
// метка времени «<X.X seconds>», затем начало зрения, h * w / merge^2
// токенов видео и конец зрения; внешняя обёртка шаблона «начало, видео,
// конец» перед этим сворачивается в голый токен видео, чтобы вокруг всех
// кадров не оказалось лишней пары.
//
// Замена идёт слева направо: i-я по порядку заглушка изображения получает
// i-ю замену изображения, так же для видео; их число обязано сойтись с
// числом заглушек (у них лишние замены молча остаются, мы отказываем).

#ifndef LLM_NN_QWEN_VL_INPUT_H_
#define LLM_NN_QWEN_VL_INPUT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "nn/vision.h"

namespace llm {
namespace nn {

// t * h * w / merge^2; сетка обязана делиться на merge^2.
int64_t qwen_vl_soft_tokens(const VisionGrid& grid, int64_t merge_size);

// Qwen2-VL, Qwen2.5-VL: заглушка -> token * число токенов (и для картинки, и
// для видео).
std::string qwen2_vl_replacement(const std::string& token,
                                 const VisionGrid& grid, int64_t merge_size);

// Qwen3-VL, картинка — как у Qwen2-VL (qwen2_vl_replacement). Видео: метки
// времени кадров из индексов отсчётов, частоты кадров и размера временного
// патча (_calculate_timestamps): индексы дополняются последним до кратного
// temporal_patch_size, берётся среднее меток первого и последнего кадра
// каждого временного патча.
std::vector<double> qwen3_vl_timestamps(std::vector<int64_t> frame_indices,
                                        double fps,
                                        int64_t temporal_patch_size);

// Замена заглушки видео Qwen3-VL по сетке (t, h, w) и меткам времени по
// кадру (их ровно t).
std::string qwen3_vl_video_replacement(const std::string& video_token,
                                       const std::string& vision_start,
                                       const std::string& vision_end,
                                       const VisionGrid& grid,
                                       int64_t merge_size,
                                       const std::vector<double>& timestamps);

// Сворачивание «начало, видео, конец» шаблона в голый токен видео (только
// когда во входе есть видео).
std::string qwen3_vl_collapse_video_wrapper(const std::string& text,
                                            const std::string& vision_start,
                                            const std::string& video_token,
                                            const std::string& vision_end);

// Подстановка замен вместо заглушек слева направо.
std::string qwen_vl_expand_text(
    const std::string& text, const std::string& image_token,
    const std::vector<std::string>& image_replacements,
    const std::string& video_token,
    const std::vector<std::string>& video_replacements);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_QWEN_VL_INPUT_H_
