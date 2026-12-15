// Поэлементные операции.
//
// Бинарные операции растягивают аргументы по правилам numpy: оси
// выравниваются справа, ось размера 1 размножается. Растяжение выражается
// шагом 0 и не копирует данные.
//
// Здесь только прямой проход. Обратный собран в autograd/ops.cpp из этих же
// кирпичей: производная произведения — это снова произведение, производная
// экспоненты — она сама. Отдельные ядра для обратного прохода понадобились бы
// только там, где это выгодно по памяти или скорости — например, в softmax и
// cross_entropy.

#ifndef LLM_OPS_ELEMENTWISE_H_
#define LLM_OPS_ELEMENTWISE_H_

#include "core/tensor.h"

namespace llm {
namespace ops {

// Бинарные поэлементные операции с растяжением по правилам numpy: формы
// выравниваются справа, ось размера 1 растягивается. Результат — новый
// плотный тензор.
Tensor add(const Tensor& a, const Tensor& b);  // a + b
Tensor sub(const Tensor& a, const Tensor& b);  // a - b
Tensor mul(const Tensor& a, const Tensor& b);  // a * b
Tensor div(const Tensor& a, const Tensor& b);  // a / b

// Операции с числом: результат той же формы.
Tensor add_scalar(const Tensor& input, float scalar);  // x + scalar
Tensor mul_scalar(const Tensor& input, float scalar);  // x * scalar

// Одноместные: -x, e^x, ln x, sqrt x — std::exp, std::log и std::sqrt из
// libm. exp и log поэтому могут отличаться в последнем бите между системами;
// ядра softmax и активаций считают свою экспоненту без libm (ops::exp_array),
// и поэтому их результат от системы не зависит, а эти функции — для остального.
Tensor neg(const Tensor& input);
Tensor exp(const Tensor& input);
Tensor log(const Tensor& input);
Tensor sqrt(const Tensor& input);

// Копирует source в target на месте. Формы обязаны совпадать. В отличие от
// присваивания тензора, пишет сквозь вид: так заполняется кусок KV-кэша, не
// трогая остальное.
void copy_into(const Tensor& source, Tensor* target);

// Прибавляет source к target на месте. Формы обязаны совпадать; растяжения
// здесь нет намеренно — молчаливое растяжение при накоплении градиента
// скрывало бы ошибку в формах.
void add_into(const Tensor& source, Tensor* target);

}  // namespace ops
}  // namespace llm

#endif  // LLM_OPS_ELEMENTWISE_H_
