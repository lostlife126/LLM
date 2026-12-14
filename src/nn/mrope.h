// Позиции M-RoPE: три номера (время, высота, ширина) на каждый токен.
//
// Источники: get_rope_index и get_vision_position_ids из
// modeling_qwen2_vl.py, modeling_qwen2_5_vl.py и modeling_qwen3_vl.py
// (transformers, прочитаны). Сами векторы зрения мы не считаем: у нас нет
// зрительной башни, и эмбеддинги токенов изображения вызывающий подставляет
// сам. Здесь — только то, что относится к позициям.

#ifndef LLM_NN_MROPE_H_
#define LLM_NN_MROPE_H_

#include <cstdint>
#include <vector>

namespace llm {
namespace nn {

// Позиции строк ОДНОГО вызова модели по трём осям; у каждой оси столько
// значений, сколько позиций во входе вызова. Общие для всего батча: у строк
// батча с разной раскладкой изображений позиции разные, и такой батч считается
// по одной строке.
struct MropePositions {
  std::vector<int64_t> axis[3];  // время, высота, ширина
};

// Кусок входа: текст или одно изображение/видео. У изображения заданы размеры
// сетки В ТОКЕНАХ ПОСЛЕ слияния (get_rope_index делит grid_thw на
// spatial_merge_size; делит вызывающий). Токены идут по сетке: время, потом
// высота, потом ширина — как у meshgrid(indexing="ij") и reshape.
struct MropeSegment {
  bool vision = false;
  int64_t length = 0;  // текст: число токенов
  int64_t grid_t = 0;  // изображение: размеры сетки
  int64_t grid_h = 0;
  int64_t grid_w = 0;
  // Шаг по времени у видео Qwen2.5-VL: tokens_per_second * second_per_grid_t,
  // иначе 1. Номер по оси времени — целая часть произведения номера кадра на
  // шаг, как (arange(T) * time_interval).long().
  double time_interval = 1.0;
};

struct MropeLayout {
  MropePositions positions;
  // max(позиции) + 1 - число токенов: на столько позиция следующего токена
  // отличается от его номера в тексте (rope_deltas у transformers). При
  // генерации токен с абсолютным номером n получает n + delta по всем осям.
  int64_t delta = 0;
};

// Позиции входа из кусков. Текст получает три одинаковые оси, продолжающие
// счёт; изображение — T = start + шаг * кадр, H = start + строка, W = start +
// столбец, после него счёт продолжается с максимума по всем осям плюс один.
MropeLayout mrope_layout(const std::vector<MropeSegment>& segments);

// Позиции чисто текстового блока длиной length с абсолютным номером first и
// сдвигом delta: все три оси равны first + delta + i.
MropePositions mrope_text_positions(int64_t first, int64_t length,
                                    int64_t delta);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_MROPE_H_
