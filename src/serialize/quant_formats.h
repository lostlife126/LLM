// Чужие квантованные раскладки весов: GPTQ и AWQ (safetensors, упакованные
// int32). Читаются разворачиванием в обычную float-матрицу `<имя>.weight` формы
// (выход, вход) — той же, что у HF-файла без квантования, — поэтому дальше
// работает прежний импорт со всеми перестановками каналов.
//
// Источники: AutoGPTQ (`qlinear_cuda_old.py`: pack и torch-ветка forward),
// GPTQModel (`qlinear/torch.py`: _decode_248_weight, _decode_qzeros) и AutoAWQ
// (`awq/utils/packing_utils.py`: dequantize_gemm; `awq/modules/linear/gemm.py`:
// from_linear) — прочитаны. Файлов настоящих моделей у нас нет.

#ifndef LLM_SERIALIZE_QUANT_FORMATS_H_
#define LLM_SERIALIZE_QUANT_FORMATS_H_

#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "serialize/safetensors.h"

namespace llm {
namespace serialize {

enum class QuantMethod { kNone, kFp8, kGptq, kAwq };

// Что известно о квантовании из quantization_config.
struct QuantInfo {
  QuantMethod method = QuantMethod::kNone;
  int64_t bits = 0;
  // -1 у GPTQ означает «одна группа на весь вход»; у AWQ тоже.
  int64_t group_size = 0;
  // GPTQ: нули в файле хранятся уменьшенными на единицу (старый формат
  // checkpoint_format="gptq") и разворачиваются прибавлением единицы с
  // обрезкой по 2^bits - 1; при "gptq_v2" лежат как есть.
  bool zero_minus_one = true;
};

// GPTQ, 2/4/8 бит. qweight: (in * bits / 32, out), по 32 / bits значений
// входа в слове, младшие биты — раньше идущий вход; qzeros: (группы,
// out * bits / 32), по 32 / bits значений выхода в слове; scales: (группы,
// out); g_idx: группа каждого входа (пусто — подряд по group_size).
// Результат (out, in): scale[g][o] * (q - zero[g][o]).
Tensor dequantize_gptq(const std::vector<int32_t>& qweight, int64_t weight_rows,
                       int64_t out_features, const std::vector<int32_t>& qzeros,
                       int64_t groups, const Tensor& scales,
                       const std::vector<int32_t>& g_idx, int64_t bits,
                       int64_t group_size, bool zero_minus_one);

// AWQ GEMM, 4 бита. qweight: (in, out / 8): в слове восемь значений выхода, но
// не подряд — порядок нибблов [0, 2, 4, 6, 1, 3, 5, 7] (ниббл i слова col —
// столбец col * 8 + порядок[i]); qzeros: (группы, out / 8) так же; scales:
// (группы, out). Нуль не смещён. Результат (out, in).
Tensor dequantize_awq(const std::vector<int32_t>& qweight, int64_t in_features,
                      int64_t out_features, const std::vector<int32_t>& qzeros,
                      const Tensor& scales, int64_t group_size);

// Набор, где каждая тройка (четвёрка) `<имя>.qweight`, `.qzeros`, `.scales`
// (`.g_idx`) заменена вычисляемым float-тензором `<имя>.weight` формы
// (out, in). Остальные тензоры (нормировки, свободные члены, эмбеддинги) не
// тронуты.
SafeTensors quantized_view(const SafeTensors& file, const QuantInfo& info);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_QUANT_FORMATS_H_
