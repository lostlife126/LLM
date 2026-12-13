// Память процесса, как её видит ядро: резидентный объём сейчас и его наибольшее
// значение за всю жизнь процесса.
//
// Пик (VmHWM) — это то, что решает, влезла ли модель: он не уменьшается, и
// сумма размеров весов о нём ничего не говорит. Читается из /proc/self/status,
// поэтому только Linux; на другой системе обе функции возвращают минус единицу,
// и вызывающий обязан это показать, а не печатать нуль.

#ifndef LLM_APPS_PEAK_H_
#define LLM_APPS_PEAK_H_

#include <cstring>
#include <fstream>
#include <string>

namespace bench {

// Значение строки вида "VmHWM:   123456 kB" из /proc/self/status, в мегабайтах;
// минус единица, если прочитать не удалось.
inline double status_megabytes(const char* key) {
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

inline double peak_megabytes() { return status_megabytes("VmHWM"); }
inline double current_megabytes() { return status_megabytes("VmRSS"); }

}  // namespace bench

#endif  // LLM_APPS_PEAK_H_
