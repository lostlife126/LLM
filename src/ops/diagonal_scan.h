// Диагональная линейная рекуррентность: h[t] = a[t] * h[t-1] + x[t].
//
// Ядро слоя RG-LRU у RecurrentGemma (modeling_recurrent_gemma.py, класс
// RecurrentGemmaRglru, метод _rnn_scan; прочитан). Каналы между собой не
// смешиваются: у каждого свой скаляр состояния и своя цепочка. Отсюда и
// «диагональная» — матрица перехода диагональна. От дельта-правила
// (delta_rule.h) отличие в том, что состояние здесь вектор, а не матрица на
// голову, и ничего не читается и не исправляется: прошлое только затухает и
// складывается с новым.
//
// Множитель a и вход x приходят готовыми. Как их получить (гейты, экспонента,
// нормировка sqrt(1 - a^2)) — дело вызывающего: в самой рекуррентности только
// умножение и сложение, и для договора о побитовом совпадении это важно —
// экспонента остаётся снаружи, где она своя, а не из libm.
//
// Сброс на границе документа, который в чужой реализации делает reset по
// position_ids == 0, здесь не предусмотрен: вызывающий подставляет a = 0 в
// нужных позициях (тогда h[t] = x[t]) либо не передаёт начальное состояние.

#ifndef LLM_OPS_DIAGONAL_SCAN_H_
#define LLM_OPS_DIAGONAL_SCAN_H_

#include <cstdint>

#include "core/tensor.h"

namespace llm {
namespace ops {

// decay, input:   (batch, seq, width)
// initial_state:  (batch, width) либо тензор нулевого ранга — тогда нули
// Возвращает:     (batch, seq, width)
//
// final_state, если не nullptr, получает h после последнего шага — то, что
// уходит в кэш при генерации. При seq = 0 это начальное состояние.
//
// Порядок арифметики на каждом шаге один: h = a * h + x, два округления.
// Деление работы идёт только по независимым цепочкам (пример, канал), а по
// времени цепочка не делится, поэтому результат не зависит от числа потоков.
Tensor diagonal_scan(const Tensor& decay, const Tensor& input,
                     const Tensor& initial_state, Tensor* final_state);

// Обратный проход. Градиент по начальному состоянию возвращается, если
// grad_initial_state не nullptr.
//
// Состояния прямого прохода здесь пересчитываются тем же кодом, что и в
// diagonal_scan, то есть совпадают с ним побитово. Хранить их на ленте
// незачем: цепочка скалярная, и пересчёт стоит одного прохода по входу.
//
//   dh[t] = g[t] + a[t+1] * dh[t+1]
//   dx[t] = dh[t]            da[t] = dh[t] * h[t-1]      dh0 = a[0] * dh[0]
void diagonal_scan_backward(const Tensor& grad_output, const Tensor& decay,
                            const Tensor& input, const Tensor& initial_state,
                            Tensor* grad_decay, Tensor* grad_input,
                            Tensor* grad_initial_state);

}  // namespace ops
}  // namespace llm

#endif  // LLM_OPS_DIAGONAL_SCAN_H_
