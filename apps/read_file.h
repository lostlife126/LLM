// Чтение файла целиком — одно на все приложения.
//
// Было скопировано в пяти программах слово в слово.

#ifndef LLM_APPS_READ_FILE_H_
#define LLM_APPS_READ_FILE_H_

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace bench {

inline std::string read_file(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  if (!file.good()) {
    std::fprintf(stderr, "не удалось открыть %s\n", path.c_str());
    std::exit(1);
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

// Доля корпуса под тестовую часть из переменной окружения (по умолчанию 0:
// тестовой части нет и разбиение прежнее). Обучение и оценка обязаны брать
// одно и то же значение, иначе тест попадёт в обучение или съедет.
inline double env_test_fraction() {
  const char* text = std::getenv("LLM_TEST_FRACTION");
  if (text == nullptr || *text == '\0') {
    return 0.0;
  }
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !(value >= 0.0 && value < 0.5)) {
    std::fprintf(stderr, "LLM_TEST_FRACTION='%s': нужно число в [0, 0.5)\n",
                 text);
    std::exit(1);
  }
  return value;
}

}  // namespace bench

#endif  // LLM_APPS_READ_FILE_H_
