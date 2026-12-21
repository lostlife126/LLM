// Квантованный инференс Gemma 1-4, Qwen2/Qwen2.5 и Qwen3 dense прямо по GGUF.
//
// Обычная nn::Model хранит все веса в float32, и для gemma:2b это около
// 10 ГБ — в память машины не помещается. Здесь веса не переводятся в float32:
// файл GGUF отображается в память (mmap), а умножение вектора на матрицу
// считается прямо по квантованным блокам Q4_0/Q8_0 и K-квантам: вектор-
// активация на время умножения квантуется в Q8_0 (int8 + масштаб на блок из
// 32 значений), затем считается целочисленное скалярное произведение с блоком
// веса, результат умножается на масштабы. Нормировки, RoPE, softmax и
// GELU/SiLU остаются в float32 — они дешёвые и в квантовании не нуждаются.
//
// Это отдельный лёгкий прямой проход без автограда и без слоёв nn::Model:
// эмбеддинг -> слои (нормировка, внимание с KV-кэшем, FFN) -> финальная
// нормировка -> логиты. Поддержаны Gemma 1-4 (сэндвич-нормировки, softcap,
// скользящее окно, QK-норма, две частоты RoPE; у Gemma 4 — PLE, shared KV,
// разные head_dim, частичный RoPE), Qwen2/Qwen2.5 dense (SwiGLU, bias у q/k/v,
// RoPE по половинкам, без масштаба эмбеддингов) и Qwen3 dense (SwiGLU,
// QK-норма по head_dim, RoPE по половинкам, без масштаба эмбеддингов). Для весов
// поддержаны типы F32, F16, BF16, Q4_0, Q8_0, Q6_K, Q2_K, Q3_K, Q4_K, Q5_K,
// Q8_K.
//
// Раскладка Q/K в GGUF Gemma, Qwen2/Qwen2.5 и Qwen3 — половинки (llama.cpp
// вращает их режимом NEOX), поэтому RoPE здесь считается по половинкам, без
// перестановки весов; bias q/k/v у Qwen2/Qwen2.5 прибавляется как есть. Веса
// нормировок Gemma 1-3 в GGUF уже содержат (1 + w) (llama.cpp прибавляет
// единицу при конвертации), поэтому умножаем на них как есть; у Gemma 4,
// Qwen2/Qwen2.5 и Qwen3 нормы обычные.

#ifndef LLM_INFER_GGUF_RUNNER_H_
#define LLM_INFER_GGUF_RUNNER_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "nn/config.h"
#include "serialize/gguf.h"

namespace llm {
namespace infer {

struct GgufGenerateOptions {
  int64_t max_tokens = 40;
  // 0 — жадный выбор (argmax); больше нуля — сэмплирование с температурой.
  float temperature = 0.0f;
  int32_t top_k = 40;
  float top_p = 0.95f;
  uint64_t seed = 2026;
  // Стоп-токены: генерация останавливается, не записывая их в ответ.
  std::vector<int32_t> stop_tokens;
};

struct GgufGenerateResult {
  std::vector<int32_t> tokens;
  double prompt_seconds = 0.0;
  double generate_seconds = 0.0;
  bool stopped_by_token = false;
  bool stopped_by_limit = false;
  bool stopped_by_context = false;
  int32_t stop_token = -1;
};

class GgufGemmaRunner {
 public:
  GgufGemmaRunner();
  ~GgufGemmaRunner();
  GgufGemmaRunner(GgufGemmaRunner&& other);
  GgufGemmaRunner& operator=(GgufGemmaRunner&& other);
  GgufGemmaRunner(const GgufGemmaRunner&) = delete;
  GgufGemmaRunner& operator=(const GgufGemmaRunner&) = delete;

  // file — уже загруженный GGUF (метаданные и описания тензоров); путь из
  // file.path() отображается в память для доступа к сырым весам.
  // max_seq_len задаёт окно и размер KV-кэша.
  static GgufGemmaRunner load(const serialize::GgufFile& file,
                              int64_t max_seq_len);

  const nn::ModelConfig& config() const;

  // Один токен на позиции position. После reset позиции идут подряд с нуля.
  // Возвращает логиты формы (vocab) для предсказания следующего токена.
  std::vector<float> forward_token(int32_t token, int64_t position);

  void reset();

  int64_t vocab_size() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Генерация по готовым токенам затравки. Затравка прогоняется целиком, затем
// до max_tokens или стоп-токена/конца окна. В tokens стоп-токен не попадает.
GgufGenerateResult generate_tokens(GgufGemmaRunner* runner,
                                   const std::vector<int32_t>& prompt,
                                   const GgufGenerateOptions& options);

}  // namespace infer
}  // namespace llm

#endif  // LLM_INFER_GGUF_RUNNER_H_
