// Что даёт восьмиразрядное хранение весов с масштабом на блок.
//
// Измеряется настоящее умножение matmul_int8 против обычного matmul на тех же
// формах, на которых работает генерация и обучение. Ядра выбираются по
// таблице, поэтому одна строка замера показывает и скалярную реализацию, и
// векторную, — разрыв между ними отдельно полезен: он говорит, сколько
// выигрыша даёт сама арифметика, а сколько — экономия байт.
//
// Лучшее из нескольких повторов, а не среднее: машина общая, и чужая нагрузка
// может только удлинить замер, но не сократить его.
//
// Запуск: ./bench_int8     (LLM_THREADS=1 ./bench_int8 — на одном потоке)

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>

#include "core/int8.h"
#include "core/random.h"
#include "ops/int8_dot.h"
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
    int64_t m;
    int64_t k;
    int64_t n;
    const char* what;
  };
  const Shape shapes[] = {{1, 256, 704, "tiny: FFN, генерация"},
                          {1, 256, 4096, "tiny: выход, генерация"},
                          {1, 384, 8192, "small: выход, генерация"},
                          {16, 256, 704, "tiny: FFN, батч 16"}};

  int count = 0;
  const llm::ops::Int8KernelChoice* table = llm::ops::all_int8_kernels(&count);
  for (const Shape& shape : shapes) {
    llm::Rng rng(1);
    llm::Tensor a = llm::Tensor::zeros(llm::Shape({shape.m, shape.k}));
    for (int64_t i = 0; i < a.numel(); ++i) {
      a.data()[i] = rng.uniform(-1.0f, 1.0f);
    }
    llm::Tensor w = llm::Tensor::zeros(llm::Shape({shape.k, shape.n}));
    for (int64_t i = 0; i < w.numel(); ++i) {
      w.data()[i] = rng.uniform(-0.1f, 0.1f);
    }
    const llm::Int8Weights packed = llm::quantize_weights_int8(w);

    const int calls = 20;
    const double plain =
        best_milliseconds(5, calls, [&] { llm::ops::matmul(a, w); });
    std::printf("%-26s m=%2lld k=%4lld n=%5lld  float %.4f мс", shape.what,
                static_cast<long long>(shape.m),
                static_cast<long long>(shape.k),
                static_cast<long long>(shape.n), plain);
    for (int i = 0; i < count; ++i) {
      if (!table[i].available) {
        continue;
      }
      llm::ops::force_int8_kernel(&table[i].kernel);
      const double quantized = best_milliseconds(
          5, calls, [&] { llm::ops::matmul_int8(a, packed.matrix()); });
      std::printf("  | %s %.4f мс (%.2fx)", table[i].kernel.name, quantized,
                  plain / quantized);
    }
    llm::ops::force_int8_kernel(nullptr);
    std::printf("\n");
  }
  return 0;
}
