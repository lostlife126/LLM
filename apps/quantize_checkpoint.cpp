// Превращает float-чекпоинт (.llmw) в квантованный (.llmq).
//
// Запуск: quantize_checkpoint <вход.llmw> <выход.llmq> [int8-table]
//
// Необязательный int8-table квантует и таблицу эмбеддингов. По умолчанию она
// остаётся float: ошибка квантования на входе попадает во все слои, а не в
// один, и это измерено отдельно (см. README). Выбор записывается в файл, и
// читать его надо в модель с тем же режимом таблицы.
//
// Модель при этом собирается БЕЗ float-матриц: каждая матрица квантуется на
// лету, пока читается из входного файла, поэтому пик памяти — порядка размера
// результата, а не входа. Так можно получить квантованный файл на машине,
// которой не хватает памяти на модель во float.
//
// Конвертация необратима в том смысле, что float-вес из квантованного файла
// не восстановить, — и сам загрузчик не даст загрузить такой файл в обычную
// модель. Исходный файл эта программа не трогает.

#include <cstdio>
#include <string>

#include "args.h"
#include "core/check.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"

int main(int argc, char** argv) {
  const char* const usage = "<вход.llmw> <выход.llmq> [int8-table]";
  if (argc < 3) {
    std::fprintf(stderr, "использование: %s %s\n", argv[0], usage);
    return 1;
  }
  bench::expect_at_most(argc, 3, usage);
  const std::string input = argv[1];
  const std::string output = argv[2];
  bool with_table = false;
  if (argc > 3) {
    LLM_CHECK_MSG(
        std::string(argv[3]) == "int8-table",
        "третий аргумент '" << argv[3] << "' неизвестен: ожидалось int8-table");
    with_table = true;
  }
  LLM_CHECK_MSG(!llm::serialize::checkpoint_is_quantized(input),
                input << " уже квантованный чекпоинт: конвертировать нечего");

  const llm::nn::ModelConfig config = llm::serialize::read_config(input);
  llm::nn::Model model(config, 0,
                       with_table ? llm::nn::WeightStorage::kInt8WithTable
                                  : llm::nn::WeightStorage::kInt8Only);
  const int64_t step = llm::serialize::load_checkpoint(input, &model);
  llm::serialize::save_quantized_checkpoint(output, &model, step);

  const llm::nn::Model::WeightBytes bytes = model.weight_bytes();
  std::printf("модель: %s\n", config.to_string().c_str());
  std::printf("веса: float %.1f МБ + квантованные %.1f МБ\n",
              static_cast<double>(bytes.float_bytes) / 1048576.0,
              static_cast<double>(bytes.quantized_bytes) / 1048576.0);
  std::printf("записано: %s\n", output.c_str());
  return 0;
}
