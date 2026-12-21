// Импорт модели GGUF (llama.cpp / Ollama) в нашу модель.
//
// Три части, каждая со своей ловушкой.
//
// Конфигурация. Гиперпараметры Gemma 1-4, Qwen2/Qwen2.5 и Qwen3 dense лежат в
// метаданных с префиксом архитектуры (gemma.*, gemma2.*, gemma3.*, gemma4.*,
// qwen2.*, qwen3.*). Часть различий семейства в GGUF не записана отдельными
// ключами, а подразумевается архитектурой: число нормировок (сэндвич у
// Gemma 2/3/4), наличие QK-нормы (Gemma 3/4 и Qwen3), (1+w) в нормировках (у
// Gemma 4, Qwen2/Qwen2.5 и Qwen3 нормы обычные, без сдвига), SwiGLU у Qwen2/
// Qwen3, bias q/k/v у Qwen2/Qwen2.5. У Gemma 4 отдельно читаются массивы
// head_dim/FFN и шаблона окна, shared KV, PLE, V-норма без веса,
// layer_output_scale и множители частичного RoPE rope_freqs; у Qwen3 —
// head_dim (из attention.key_length или формы attn_q.weight).
//
// Веса. GGUF-матрицы хранятся в порядке GGML (ne0 — непрерывная ось), который
// после переворота осей читается как (выход, вход), а наши Linear хранят
// (вход, выход), поэтому матрицы транспонируются. Раскладка каналов Q/K в
// Gemma, Qwen2/Qwen2.5 и Qwen3 GGUF — половинки (llama.cpp крутит их режимом
// NEOX; на реальных Qwen3-0.6B и Qwen2.5-0.5B GGUF-строки совпадают с HF
// напрямую), а наша модель крутит соседние пары, поэтому к строкам Q/K и к
// bias q/k (по головам) применяется та же перестановка halves_to_pairs, что и
// при импорте HuggingFace; v bias не переставляется. Важное отличие от HF: в
// GGUF нормировки Gemma 1-3 уже сдвинуты на +1 при конвертации (llama.cpp
// складывает (1 + w) заранее), а наша модель хранит исходный w и прибавляет
// единицу в прямом проходе — поэтому из их весов нормировок вычитается 1; у
// Gemma 4, Qwen2/Qwen2.5 и Qwen3 нормы обычные, без сдвига.
//
// Токенизатор. Словарь Gemma в GGUF — это tokens + scores + token_type без
// списка слияний; порядок слияний восстанавливается из scores (см.
// HfTokenizer::from_gguf_vocab). У Qwen2/Qwen2.5/Qwen3 — gpt2-словарь с
// tokenizer.ggml.pre="qwen2"/"qwen3" (правило предтокенизации Qwen).

#ifndef LLM_SERIALIZE_GGUF_IMPORT_H_
#define LLM_SERIALIZE_GGUF_IMPORT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "nn/model.h"
#include "serialize/gguf.h"
#include "tokenizer/hf_tokenizer.h"

namespace llm {
namespace serialize {

struct GgufConfig {
  nn::ModelConfig model;
  std::string architecture;
  std::string name;
  // Специальные токены из метаданных tokenizer.ggml.*_token_id; -1, если нет.
  int32_t bos_token_id = -1;
  int32_t eos_token_id = -1;
  int32_t pad_token_id = -1;
  int32_t unk_token_id = -1;
  // Объявленный моделью контекст (может быть больше выбранного окна).
  int64_t context_length = 0;

  // Qwen3.5 (general.architecture = "qwen35"): гибрид Gated DeltaNet
  // (linear_attention) и full attention. Поля читаются из qwen35.* и
  // используются квантованным раннером; nn::Model этот гибрид не описывает.
  int64_t qwen35_full_attention_interval = 0;
  int64_t qwen35_ssm_conv_kernel = 0;
  int64_t qwen35_ssm_group_count = 0;
  int64_t qwen35_ssm_inner_size = 0;
  int64_t qwen35_ssm_state_size = 0;
  int64_t qwen35_ssm_time_step_rank = 0;
  int64_t qwen35_rope_dim = 0;
  // Необязательный явный список recurrent-слоёв (attention.recurrent_layers);
  // пустой — правило (layer + 1) % full_attention_interval != 0.
  std::vector<uint8_t> qwen35_recurrent_layers;
  // mRoPE-секции из rope.dimension_sections (для текста не меняют поворот,
  // но проверяются на согласованность с rope_dim).
  std::vector<int64_t> qwen35_rope_dimension_sections;
};

// Читает архитектуру и гиперпараметры GGUF в ModelConfig. Поддержаны
// general.architecture: gemma, gemma2, gemma3, gemma4, qwen2, qwen3.
// max_seq_len <= 0
// означает взять context_length из файла, иначе окно задаётся снаружи (как в
// import_hf).
GgufConfig read_gguf_config(const GgufFile& file, int64_t max_seq_len);

struct GgufImportReport {
  int64_t tensors_used = 0;
  int64_t values_copied = 0;
  // Тензоры файла, до которых мы не дотянулись. Пустой список — хороший
  // признак: значит, в файле не осталось ничего, о чём мы не знаем.
  std::vector<std::string> unused;
};

// Переносит веса GGUF в готовую модель. Модель обязана быть создана по
// конфигурации из read_gguf_config для того же файла.
GgufImportReport import_gguf_weights(const GgufFile& file, nn::Model* model);

// Токенизатор из метаданных tokenizer.ggml.* (SentencePiece Gemma, gemma4,
// байтовый BPE с правилами GPT-2/Qwen2).
HfTokenizer tokenizer_from_gguf(const GgufFile& file);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_GGUF_IMPORT_H_
