// Число параметров пресета и подбор ffn_hidden под заданный бюджет.
//
// Запуск:
//   param_count <пресет[:ключ=значение,...]>            — печатает число параметров;
//   param_count <пресет[:...]> --match <целевое число>  — печатает спецификацию
//       с подобранным ffn_hidden, у которой число параметров ближе всего к цели.
//
// Нужен скринингу механизмов (tools/aurelia/screen.py): механизм, меняющий
// число параметров (GQA, ещё одна проекция), нельзя сравнивать с базой при
// другом бюджете, иначе выигрыш может оказаться просто лишними параметрами.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/check.h"
#include "nn/config.h"

namespace {

std::string with_ffn(const std::string& spec, int64_t ffn) {
  const char separator = spec.find(':') == std::string::npos ? ':' : ',';
  return spec + separator + "ffn_hidden=" + std::to_string(ffn);
}

int run_app(int argc, char** argv) {
  if (argc != 2 && !(argc == 4 && std::string(argv[2]) == "--match")) {
    std::fprintf(stderr,
                 "использование: param_count <спецификация> [--match <цель>]\n");
    return 2;
  }
  const std::string spec = argv[1];
  if (argc == 2) {
    std::printf("%lld\n", static_cast<long long>(
                              llm::nn::ModelConfig::by_name(spec)
                                  .parameter_count()));
    return 0;
  }
  const long long target = std::atoll(argv[3]);
  LLM_CHECK_MSG(target > 0, "цель должна быть положительным числом");
  // Число параметров растёт с ffn_hidden монотонно: ищем двоичным поиском
  // наименьшее значение, которое достигает цели, и берём ближайшее из двух.
  int64_t low = 1;
  int64_t high = 65536;
  while (low < high) {
    const int64_t mid = (low + high) / 2;
    if (llm::nn::ModelConfig::by_name(with_ffn(spec, mid)).parameter_count() >=
        target) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  int64_t best = low;
  if (low > 1) {
    const long long above =
        llm::nn::ModelConfig::by_name(with_ffn(spec, low)).parameter_count();
    const long long below =
        llm::nn::ModelConfig::by_name(with_ffn(spec, low - 1)).parameter_count();
    if (target - below < above - target) {
      best = low - 1;
    }
  }
  std::printf("%s\n", with_ffn(spec, best).c_str());
  std::fprintf(stderr, "параметров: %lld (цель %lld)\n",
               static_cast<long long>(
                   llm::nn::ModelConfig::by_name(with_ffn(spec, best))
                       .parameter_count()),
               target);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run_app(argc, argv);
  } catch (const llm::CheckFailure& error) {
    std::fprintf(stderr, "ошибка: %s\n", error.what());
    return 1;
  }
}
