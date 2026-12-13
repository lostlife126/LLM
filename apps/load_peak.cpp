// Сколько памяти нужно, чтобы ЗАГРУЗИТЬ модель, — и сколько она занимает потом.
//
// Квантованная копия рядом с float-весом (pack_int8) вместимости не прибавляет:
// модель, не помещающаяся в float, не поместилась бы и так. Режим kInt8Only
// грузит веса сразу в квантованный вид, и этот замер показывает, что он даёт
// на деле: пик памяти процесса за время загрузки.
//
// Пик читается из /proc/self/status (VmHWM) — это наибольший резидентный объём
// за всю жизнь процесса, а не текущий, и именно он решает, влезла ли модель.
// Только Linux; на другой системе приложение скажет, что пика не знает.
//
// Запуск: ./load_peak <чекпоинт.llmw|.llmq> [float|int8|int8-table]
//   float      — обычная загрузка (по умолчанию);
//   int8       — загрузка сразу в квантованный вид, таблица эмбеддингов float;
//   int8-table — то же, и таблица эмбеддингов квантована.
// Режимы надо запускать ОТДЕЛЬНЫМИ процессами: пик не уменьшается, и второй
// режим в том же процессе показал бы пик первого.

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "args.h"
#include "autograd/node.h"
#include "core/check.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"

namespace {

// Значение строки вида "VmHWM:   123456 kB" из /proc/self/status, в мегабайтах;
// минус единица, если прочитать не удалось.
double status_megabytes(const char* key) {
  std::ifstream status("/proc/self/status");
  std::string line;
  const std::size_t length = std::strlen(key);
  while (std::getline(status, line)) {
    if (line.compare(0, length, key) == 0) {
      return std::stod(line.substr(length + 1)) / 1024.0;
    }
  }
  return -1.0;
}

}  // namespace

int main(int argc, char** argv) {
  const char* const usage = "<чекпоинт.llmw|.llmq> [float|int8|int8-table]";
  if (argc < 2) {
    std::fprintf(stderr, "использование: %s %s\n", argv[0], usage);
    return 1;
  }
  bench::expect_at_most(argc, 2, usage);
  const std::string mode = argc > 2 ? argv[2] : "float";
  LLM_CHECK_MSG(mode == "float" || mode == "int8" || mode == "int8-table",
                "режим '" << mode
                          << "' неизвестен: ожидалось float, int8 или "
                             "int8-table");

  const llm::nn::ModelConfig config = llm::serialize::read_config(argv[1]);
  llm::nn::Model model(config, 0,
                       mode == "int8-table"
                           ? llm::nn::WeightStorage::kInt8WithTable
                           : (mode == "int8" ? llm::nn::WeightStorage::kInt8Only
                                             : llm::nn::WeightStorage::kFloat));
  llm::serialize::load_checkpoint(argv[1], &model);

  const llm::nn::Model::WeightBytes bytes = model.weight_bytes();
  std::printf("режим: %s\n", mode.c_str());
  std::printf("модель: %s\n", config.to_string().c_str());
  std::printf("веса в памяти: float %.1f МБ + квантованные %.1f МБ = %.1f МБ\n",
              static_cast<double>(bytes.float_bytes) / 1048576.0,
              static_cast<double>(bytes.quantized_bytes) / 1048576.0,
              static_cast<double>(bytes.float_bytes + bytes.quantized_bytes) /
                  1048576.0);
  const double peak = status_megabytes("VmHWM");
  const double now = status_megabytes("VmRSS");
  if (peak < 0.0) {
    std::printf("пик памяти процесса: не удалось узнать (нет /proc)\n");
  } else {
    std::printf("пик памяти процесса за загрузку: %.1f МБ (сейчас %.1f МБ)\n",
                peak, now);
  }
  return 0;
}
