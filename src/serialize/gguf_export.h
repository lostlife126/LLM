// Экспорт обученной модели Gemma 1-4, Qwen2/Qwen2.5 или Qwen3 (.llmw) и
// нашего словаря .bpe в GGUF.
//
// Пишем ровно то, что читает serialize/gguf_import.* и infer/gguf_runner.*:
// архитектуру general.architecture = gemma / gemma2 / gemma3 / gemma4 / qwen2 /
// qwen3, гиперпараметры из ModelConfig, веса в раскладке GGUF и метаданные
// байтового BPE (tokenizer.ggml.model = "gpt2").
//
// Преобразования весов обратны импорту:
//   - матрицы Linear (вход, выход) транспонируются в GGML-раскладку
//     (выход, вход), где ne0 = вход — непрерывная ось;
//   - Q/K и (у Gemma 3/4 и Qwen3) q_norm/k_norm переводятся из наших соседних
//     пар обратно в половинки (pairs_to_halves): llama.cpp вращает их как NEOX;
//   - bias проекций q/k у Qwen2/Qwen2.5 переставляются по головам так же
//     (pairs_to_halves_heads), v bias пишется как есть;
//   - у Gemma 1-3 веса нормировок хранятся в GGUF как (1 + w), поэтому к нашим
//     w прибавляется единица; у Gemma 4, Qwen2/Qwen2.5 и Qwen3 нормы обычные,
//     без сдвига;
//   - token_embd.weight пишется как есть с dims [d_model, vocab];
//   - у Gemma 4 дополнительно пишутся per_layer_token_embd, per_layer_model_proj,
//     per_layer_proj_norm, rope_freqs, inp_gate/proj/post_norm и
//     layer_output_scale, а shared-KV слои не пишут собственные K/V.
//
// Словарь .bpe — байтовый BPE в стиле GPT-2. В GGUF он записывается как
// tokenizer.ggml.model = "gpt2": tokens в байтовом алфавите GPT-2, merges
// строками «левое правое», token_type (CONTROL для bos/eos/pad). Для
// совместимости со стандартным полем tokenizer.ggml.pre пишем "gpt-2", а
// точное правило нашего Bpe (kLlmBpe) помечаем отдельным ключом llm.bpe_pre:
// наш tokenizer_from_gguf читает его и режет текст ровно как обучение, а
// llama.cpp использует свой GPT-2 regex (на пунктуации и юникоде разбиение
// может отличаться).

#ifndef LLM_SERIALIZE_GGUF_EXPORT_H_
#define LLM_SERIALIZE_GGUF_EXPORT_H_

#include <cstdint>
#include <string>

#include "nn/model.h"
#include "serialize/gguf_writer.h"
#include "tokenizer/bpe.h"

namespace llm {
namespace serialize {

struct GgufExportInfo {
  std::string architecture;
  std::string quant;
  int64_t tensor_count = 0;
  int64_t vocab_size = 0;
  int64_t merge_count = 0;
  uint64_t file_bytes = 0;
};

// Экспорт модели Gemma 1/2/3/4, Qwen2/Qwen2.5 или Qwen3 и словаря
// токенизатора в файл GGUF.
// name — general.name (пустое означает "llm-<архитектура>").
GgufExportInfo export_gguf_model(nn::Model* model, const Bpe& tokenizer,
                                 const std::string& output_path,
                                 GgufQuant quant,
                                 const std::string& name = std::string());

// То же по путям: читает чекпоинт .llmw и словарь .bpe.
GgufExportInfo export_gguf(const std::string& checkpoint_path,
                           const std::string& vocab_path,
                           const std::string& output_path, GgufQuant quant,
                           const std::string& name = std::string());

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_GGUF_EXPORT_H_
