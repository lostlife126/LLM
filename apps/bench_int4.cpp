// Скорость четырёхразрядного умножения против float и восьми разрядов.
//
// Для каждой формы и числа строк m меряются: обычный matmul, matmul_int8,
// matmul_int4 (лучшее ядро) и matmul_dequantized для четырёх разрядов —
// восстановление весов кусками и обычный GEMM, путь модели kInt4Only выше
// порога. Из столбцов видно, где целочисленный путь перестаёт выигрывать: это
// и есть порог kInt4MaxRows (у обычной модели) и порог kInt8OnlyMaxRows (у
// модели без float-весов).
//
// Лучшее из нескольких повторов, как у bench_int8: чужая нагрузка может только
// удлинить замер.
//
// Запуск: ./bench_int4     (LLM_THREADS=1 ./bench_int4 — на одном потоке)

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>

#include "core/int4.h"
#include "core/int8.h"
#include "core/random.h"
#include "ops/int4_dot.h"
#include "ops/matmul.h"

namespace {

double best_milliseconds(int repeats, int calls,
                         const std::function<void()>& fn) {
  double best = 1e30;
  for (int r = 0; r < repeats; ++r) {
    const auto begin = std::chrono::steady_clock::now();
    for (int c = 0; c < calls; ++c) {
      fn();
    }
    const auto end = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(end - begin).count() / calls;
    if (ms < best) {
      best = ms;
    }
  }
  return best;
}

}  // namespace

int main() {
  struct Shape {
    int64_t k;
    int64_t n;
    const char* what;
  };
  const Shape shapes[] = {{256, 704, "FFN tiny"},
                          {256, 4096, "выход tiny"},
                          {384, 8192, "выход small"},
                          {2048, 2048, "квадрат 2048"}};
  const int64_t rows[] = {1, 2, 3, 4, 8, 16, 32, 64};

  std::printf("%-14s %5s | %9s | %9s | %9s | %9s | q4/float q4/q8\n", "форма",
              "m", "float мс", "q8 мс", "q4 мс", "q4восст мс");
  for (const Shape& shape : shapes) {
    llm::Rng rng(1);
    llm::Tensor w = llm::Tensor::zeros(llm::Shape({shape.k, shape.n}));
    for (int64_t i = 0; i < w.numel(); ++i) {
      w.data()[i] = rng.uniform(-0.1f, 0.1f);
    }
    const llm::Int8Weights q8 = llm::quantize_weights_int8(w);
    const llm::Int4Weights q4 = llm::quantize_weights_int4(w);
    for (const int64_t m : rows) {
      llm::Tensor a = llm::Tensor::zeros(llm::Shape({m, shape.k}));
      for (int64_t i = 0; i < a.numel(); ++i) {
        a.data()[i] = rng.uniform(-1.0f, 1.0f);
      }
      // Меньше вызовов на больших m: время одного вызова растёт.
      const int calls = m <= 4 ? 20 : (m <= 16 ? 8 : 3);
      const double plain =
          best_milliseconds(5, calls, [&] { llm::ops::matmul(a, w); });
      const double eight = best_milliseconds(
          5, calls, [&] { llm::ops::matmul_int8(a, q8.matrix()); });
      const double four = best_milliseconds(
          5, calls, [&] { llm::ops::matmul_int4(a, q4.matrix()); });
      const double restored = best_milliseconds(
          5, calls, [&] { llm::ops::matmul_dequantized(a, q4.matrix()); });
      std::printf(
          "%-14s %5lld | %9.4f | %9.4f | %9.4f | %9.4f | %6.2fx %6.2fx\n",
          shape.what, static_cast<long long>(m), plain, eight, four, restored,
          plain / four, eight / four);
    }
  }
  return 0;
}
