// Обучение символьного BPE (как у Gemma) и запись tokenizer.json.
//
// Запуск:
//   char_bpe_train <корпус.txt> <tokenizer.json> [размер_словаря] [покрытие]
//
// После записи файл читается обратно тем же HfTokenizer, каким читаются
// чужие словари, и на нём считаются сжатие и точность обратного
// преобразования.

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "args.h"
#include "read_file.h"
#include "tokenizer/char_bpe.h"
#include "tokenizer/hf_tokenizer.h"

int main(int argc, char** argv) {
  const char* const usage =
      "<корпус.txt> <tokenizer.json> [размер_словаря] [покрытие]";
  if (argc < 3) {
    std::fprintf(stderr, "использование: %s %s\n", argv[0], usage);
    return 1;
  }
  bench::expect_at_most(argc, 5, usage);
  llm::CharBpeOptions options;
  options.vocab_size =
      argc > 3
          ? static_cast<int32_t>(bench::parse_int64(argv[3], "размер словаря"))
          : 1024;
  options.coverage = argc > 4 ? std::atof(argv[4]) : 0.9995;
  options.verbose = true;

  const std::string text = bench::read_file(argv[1]);
  std::printf("обучение на %zu байтах, цель %d токенов\n", text.size(),
              options.vocab_size);
  const llm::CharBpe trained = llm::train_char_bpe(text, options);
  const std::string json = trained.to_json();
  {
    std::ofstream file(argv[2], std::ios::binary);
    file << json;
    if (!file.good()) {
      std::fprintf(stderr, "не удалось записать %s\n", argv[2]);
      return 1;
    }
  }

  const llm::HfTokenizer tokenizer = llm::HfTokenizer::load(argv[2]);
  const std::vector<int32_t> ids = tokenizer.encode(text);
  std::printf("\nсловарь: %zu токенов, %zu слияний\n", trained.tokens.size(),
              trained.merges.size());
  std::printf(
      "текст: %zu байт -> %zu токенов, сжатие %.2fx\n", text.size(), ids.size(),
      static_cast<double>(text.size()) / static_cast<double>(ids.size()));
  std::printf("roundtrip: %s\n",
              tokenizer.decode(ids) == text ? "совпал" : "РАСХОЖДЕНИЕ");
  return 0;
}
