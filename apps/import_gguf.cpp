// Перенос модели GGUF (llama.cpp / Ollama) в наш чекпоинт .llmw.
//
// Запуск: import_gguf <модель.gguf> <выход.llmw> [окно]
//
// Окно по умолчанию 512 — как в import_hf: объявленный моделью контекст
// (у gemma-2b это 8192) раздувает KV-кэш, а на веса не влияет. Метаданные
// читаются без загрузки данных тензоров; веса читаются и деквантуются в
// float32 по одному тензору. Токенизатор при генерации берётся прямо из
// GGUF-файла (generate <модель.llmw> <модель.gguf> ...), поэтому отдельный
// tokenizer.json не нужен.

#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/check.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "serialize/gguf.h"
#include "serialize/gguf_import.h"
#include "tokenizer/hf_tokenizer.h"

namespace {

int run(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "использование: %s <модель.gguf> <выход.llmw> [окно]\n",
                 argv[0]);
    return 1;
  }
  const std::string input = argv[1];
  const std::string output = argv[2];
  const int64_t max_seq_len = argc > 3 ? std::atoll(argv[3]) : 512;

  const llm::serialize::GgufFile file =
      llm::serialize::GgufFile::load(input);
  const llm::serialize::GgufConfig config =
      llm::serialize::read_gguf_config(file, max_seq_len);

  std::printf("архитектура: %s\n", config.architecture.c_str());
  if (!config.name.empty()) {
    std::printf("имя: %s\n", config.name.c_str());
  }
  std::printf("форма: %s\n", config.model.to_string().c_str());
  std::printf("параметров: %lld\n",
              static_cast<long long>(config.model.parameter_count()));
  std::printf("тензоров в файле: %zu\n", file.tensors().size());
  std::fflush(stdout);

  // Токенизатор проверяем до загрузки весов: если метаданные словаря не те,
  // лучше узнать об этом сразу, а не после деквантования всей модели.
  const llm::HfTokenizer tokenizer =
      llm::serialize::tokenizer_from_gguf(file);
  std::printf("словарь: %lld токенов\n",
              static_cast<long long>(tokenizer.vocab_size()));
  LLM_CHECK_MSG(tokenizer.vocab_size() <= config.model.vocab_size,
                "в словаре " << tokenizer.vocab_size() << " токенов, а модель "
                              << "знает " << config.model.vocab_size);
  std::fflush(stdout);

  // Зерно не важно: все веса будут перезаписаны.
  llm::nn::Model model(config.model, 1);
  const llm::serialize::GgufImportReport report =
      llm::serialize::import_gguf_weights(file, &model);

  std::printf("перенесено тензоров: %lld, значений: %lld\n",
              static_cast<long long>(report.tensors_used),
              static_cast<long long>(report.values_copied));
  LLM_CHECK_MSG(report.values_copied == model.parameter_count(),
                "перенесено " << report.values_copied << " значений, а у "
                              << "модели " << model.parameter_count());

  if (!report.unused.empty()) {
    std::printf("тензоры файла, оставшиеся без применения (%zu):\n",
                report.unused.size());
    for (std::size_t i = 0; i < report.unused.size() && i < 16; ++i) {
      std::printf("  %s\n", report.unused[i].c_str());
    }
  }

  llm::serialize::save_checkpoint(output, &model, 0);
  std::printf("записано: %s\n", output.c_str());
  if (config.eos_token_id >= 0) {
    std::printf("токен конца текста: %lld\n",
                static_cast<long long>(config.eos_token_id));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const llm::CheckFailure& error) {
    std::fprintf(stderr, "\n%s\n", error.what());
    return 1;
  }
}
