// Модель эмбеддингов предложений поверх энкодера: пулинг по токенам, плотные
// слои и нормировка. Так устроен EmbeddingGemma в формате sentence-transformers
// (modules.json: Transformer, Pooling, Dense, Dense, Normalize).
//
// Источники (прочитаны, sentence-transformers 3.4.1): models/Pooling.py (режимы
// cls, max, mean, mean_sqrt_len; маска внимания; clamp суммы маски снизу 1e-9),
// models/Dense.py (nn.Linear + активация, веса в model.safetensors под ключами
// linear.weight и linear.bias, активация — строкой класса), models/Normalize.py
// (F.normalize по p = 2), SentenceTransformer.py (порядок модулей из
// modules.json, у каждого поле path с каталогом). Режимы пулинга weightedmean и
// lasttoken не реализованы, и несколько режимов сразу — тоже (как они
// склеиваются, мы не читали): отказ с сообщением.
//
// Каждая последовательность считается ОДНА, без добивки: у нашего энкодера нет
// маски заполнителей, а лишних токенов в одиночной последовательности нет.

#ifndef LLM_NN_EMBEDDING_H_
#define LLM_NN_EMBEDDING_H_

#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "nn/model.h"

namespace llm {
namespace nn {

// Режимы пулинга sentence-transformers: среднее по токенам, среднее с делением
// на корень из длины (вместо длины), первый токен (CLS), максимум по каждому
// каналу. Каждому соответствует поле pooling_mode_* в 1_Pooling/config.json.
enum class PoolingMode { kMean, kMeanSqrtLen, kCls, kMax };

// Один шаг конвейера после энкодера: пулинг, плотный слой или нормировка.
// Полезные поля зависят от вида: у пулинга — pooling, у плотного слоя — weight,
// bias и активация, у нормировки — ничего (L2 по вектору).
struct EmbeddingStep {
  enum Kind { kPooling, kDense, kNormalize };
  Kind kind = kPooling;
  PoolingMode pooling = PoolingMode::kMean;
  // Dense: weight (in, out) в нашей раскладке; bias пуст без смещения.
  Tensor weight;
  Tensor bias;
  bool tanh_activation = false;
};

// Конвейер «последовательность токенов -> один вектор» для моделей
// эмбеддингов (EmbeddingGemma). Энкодер — наша Model с двунаправленным
// вниманием, всё остальное — список шагов в порядке modules.json. Класс
// ничего не обучает и не хранит энкодер: его передают при вызове, так что
// один конвейер подходит к любой модели с той же шириной.
class EmbeddingPipeline {
 public:
  // Каталог в формате sentence-transformers: modules.json и каталоги модулей.
  // Сам Transformer (первый модуль, path пустой) читается отдельно, как любая
  // модель; здесь только то, что идёт после него.
  static EmbeddingPipeline read(const std::string& directory);

  // Из готовых шагов (для тестов и ручной сборки).
  explicit EmbeddingPipeline(const std::vector<EmbeddingStep>& steps);

  const std::vector<EmbeddingStep>& steps() const { return steps_; }

  // Эмбеддинг одной последовательности: скрытые состояния энкодера
  // (после финальной нормировки), затем шаги по порядку.
  std::vector<float> embed(const Model& encoder,
                           const std::vector<int32_t>& ids) const;

  // То же, но от готовых скрытых состояний (длина, ширина).
  std::vector<float> apply(const Tensor& hidden) const;

 private:
  std::vector<EmbeddingStep> steps_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_EMBEDDING_H_
