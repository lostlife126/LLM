// Выгрузка ОБУЧАЮЩИХ токенов корпуса: вход для внешних построителей
// инициализации (например, PPMI-эмбеддинга), которым нельзя видеть ни
// проверочную, ни тестовую часть.
//
// Запуск:
//   tokenize_dump <корпус.txt> <словарь.bpe> <выход.bin>
//
// Токенизация и граница обучающей части берутся из тех же TokenDataset и Bpe,
// что использует train (доля проверки 0.1, доля теста — LLM_TEST_FRACTION),
// поэтому расхождения с обучением быть не может. В файл пишутся только первые
// train_size() токенов, int32 little-endian; остальное в файл не попадает.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "core/check.h"
#include "data/dataset.h"
#include "read_file.h"
#include "tokenizer/bpe.h"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr,
                 "использование: %s <корпус.txt> <словарь.bpe> <выход.bin>\n",
                 argv[0]);
    return 1;
  }
  const llm::Bpe tokenizer = llm::Bpe::load(argv[2]);
  const std::string text = bench::read_file(argv[1]);
  const std::vector<int32_t> tokens = tokenizer.encode(text);
  const llm::data::TokenDataset dataset(tokens, 0.1,
                                        bench::env_test_fraction());
  const int64_t train = dataset.train_size();
  LLM_CHECK_MSG(train > 0 && train <= static_cast<int64_t>(tokens.size()),
                "некорректная граница обучающей части: " << train);
  std::ofstream out(argv[3], std::ios::binary);
  LLM_CHECK_MSG(out.good(), "не удалось открыть выходной файл: " << argv[3]);
  out.write(reinterpret_cast<const char*>(tokens.data()),
            static_cast<std::streamsize>(train * sizeof(int32_t)));
  out.close();
  LLM_CHECK_MSG(!out.fail(), "ошибка записи: " << argv[3]);
  std::printf("всего токенов %zu, обучающих %lld, проверочных %lld, "
              "тестовых %lld -> %s\n",
              tokens.size(), static_cast<long long>(train),
              static_cast<long long>(dataset.validation_size()),
              static_cast<long long>(dataset.test_size()), argv[3]);
  return 0;
}
