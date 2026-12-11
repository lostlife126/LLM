// Дифференцируемые операции над Var.
//
// Каждая функция здесь делает три вещи: считает значение ядром из ops/,
// собирает замыкание обратного прохода и заводит узел ленты. Если градиент не
// нужен — ни один вход его не требует или включён NoGradGuard — узел не
// создаётся, и Var становится обычным значением.
//
// Обратный проход выражен через те же ядра, что и прямой: производная
// произведения — снова произведение, производная суммы с растяжением — сумма
// по размноженным осям. Отдельные ядра для backward появляются только там, где
// это выигрыш по памяти или точности.

#ifndef LLM_AUTOGRAD_OPS_H_
#define LLM_AUTOGRAD_OPS_H_

#include <cstdint>
#include <vector>

#include "autograd/node.h"

namespace llm {
namespace autograd {

// --- Поэлементные, с растяжением по правилам numpy ---
Var add(const Var& a, const Var& b);
Var sub(const Var& a, const Var& b);
Var mul(const Var& a, const Var& b);
Var div(const Var& a, const Var& b);

Var add_scalar(const Var& input, float scalar);
Var mul_scalar(const Var& input, float scalar);
Var neg(const Var& input);
Var exp(const Var& input);
Var log(const Var& input);
Var sqrt(const Var& input);

// --- Редукции ---
Var sum(const Var& input, const std::vector<int>& axes, bool keepdim);
Var mean(const Var& input, const std::vector<int>& axes, bool keepdim);
Var sum_all(const Var& input);
Var mean_all(const Var& input);

// --- Матричное умножение ---
Var matmul(const Var& a, const Var& b);

// --- Изменение формы: значения те же, меняется только их описание ---
Var reshape(const Var& input, const Shape& shape);

// Растягивает оси размера 1 до нужного размера. Обратный проход — суммирование
// по размноженным осям: если элемент поучаствовал в ста позициях, обратно на
// него приходит сумма ста градиентов.
Var expand(const Var& input, const Shape& shape);
Var transpose(const Var& input, int axis_a, int axis_b);
Var permute(const Var& input, const std::vector<int>& order);
Var slice(const Var& input, int axis, int64_t start, int64_t count);
Var cat(const std::vector<Var>& parts, int axis);

// --- Выбор строк по индексам ---
//
// Нужны разреженному FFN: роутер направляет каждый токен к нескольким
// экспертам, и эксперт считает только свои токены. take_rows собирает его
// подматрицу, combine_rows складывает выходы всех экспертов обратно.

// out[m] = input[indices[m]]. Вход — матрица, результат той же ширины.
//
// Ядро здесь то же, что у таблицы эмбеддингов (ops::embedding): операция одна
// и та же, различается только смысл индексов — там токены, здесь номера
// строк. Отдельное имя затем, что на месте вызова видно, о чём речь.
Var take_rows(const Var& input, const std::vector<int32_t>& indices);

// Обратное рассеивание с накоплением: результат формы (rows, ширина частей),
// out[indices[p][m]] += parts[p][m].
//
// Одной операцией на все части, а не цепочкой сложений, именно из-за ленты: у
// цепочки в ней остался бы промежуточный тензор полного размера на каждую
// часть, то есть при 128 экспертах — 128 копий активаций слоя.
//
// Порядок сложения задан: части по порядку, внутри части — по порядку строк.
// Он не зависит ни от числа потоков, ни от того, в каком порядке роутер
// выбрал экспертов, и это существенно: суммирование float не ассоциативно, и
// без заданного порядка результат менялся бы от запуска к запуску.
Var combine_rows(const std::vector<Var>& parts,
                 const std::vector<std::vector<int32_t>>& indices,
                 int64_t rows);

}  // namespace autograd
}  // namespace llm

#endif  // LLM_AUTOGRAD_OPS_H_
