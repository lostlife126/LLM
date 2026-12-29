// Нормировки и функции активации.
//
// В отличие от поэлементных операций, у этих обратный проход написан отдельным
// ядром, а не собран из примитивов. Причина в обоих случаях одна: и RMSNorm, и
// softmax содержат редукцию по последней оси, поэтому производная каждого
// элемента зависит от всей строки. Составить это из примитивов можно, но тогда
// на каждый вызов пришлось бы удерживать в памяти всю цепочку промежуточных
// тензоров, а вызывается это 2L раз за прямой проход.
//
// Правильность слитых ядер проверяется тем, что они обязаны совпадать со
// сборкой из примитивов — и по значению, и по градиентам (tests/test_nn.cpp).

#ifndef LLM_OPS_NN_H_
#define LLM_OPS_NN_H_

#include <cstdint>

#include "core/tensor.h"

namespace llm {
namespace ops {

// RMSNorm по последней оси: y_i = x_i / sqrt(mean(x^2) + eps) * w_i.
//
// В отличие от LayerNorm не вычитает среднее. Это не упрощение ради экономии:
// оказалось, что центрирование в трансформере ничего не даёт, а нормировка
// масштаба — даёт. Одна редукция вместо двух.
Tensor rms_norm(const Tensor& input, const Tensor& weight, float eps);

void rms_norm_backward(const Tensor& grad_output, const Tensor& input,
                       const Tensor& weight, float eps, Tensor* grad_input,
                       Tensor* grad_weight);

// LayerNorm по последней оси: y = (x - mean) / sqrt(var + eps) * w + b.
//
// Существует в проекте ради сравнения с RMSNorm. Отличий два: вычитается
// среднее (значит нужна вторая редукция по строке) и есть свободный член.
// Смысл сравнения в том, чтобы увидеть, даёт ли центрирование что-нибудь —
// современные модели от него отказались.
Tensor layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias,
                  float eps);

void layer_norm_backward(const Tensor& grad_output, const Tensor& input,
                         const Tensor& weight, float eps, Tensor* grad_input,
                         Tensor* grad_weight, Tensor* grad_bias);

// Softmax по последней оси. Вычитание максимума строки обязательно: без него
// exp переполняется уже на логитах порядка 90.
Tensor softmax(const Tensor& input);

// Обратный проход softmax: dx_i = y_i * (g_i - sum_j g_j y_j).
// Нужен выход, а не вход: сохранять y дешевле, чем пересчитывать.
Tensor softmax_backward(const Tensor& grad_output, const Tensor& output);

// SiLU (он же swish): x * sigmoid(x).
Tensor silu(const Tensor& input);
Tensor silu_backward(const Tensor& grad_output, const Tensor& input);

// GELU в приближении через tanh — то, что реально считают под именем GELU.
// Нужен для сравнения с SwiGLU в M7.
Tensor gelu(const Tensor& input);
Tensor gelu_backward(const Tensor& grad_output, const Tensor& input);

// --- Диагностические величины ---
//
// Считаются только по запросу: в обычном обучении лишние редукции не нужны.

// Средняя относительная энтропия строк матрицы внимания.
//
// Энтропия строки делится на максимально возможную для неё, то есть на
// логарифм числа доступных ей ключей. Единица означает равномерное внимание —
// голова ничего не выбирает; ноль — предельно сосредоточенное. Нормировка
// нужна потому, что ранние позиции видят меньше ключей, и без неё величина
// говорила бы о длине контекста, а не о поведении головы.
//
// weights: (матрицы, запросы, ключи) — выход softmax после каузальной маски.
// window > 0 ограничивает видимую часть строки скользящим окном.
float attention_entropy(const Tensor& weights, int64_t query_offset,
                        int64_t window = 0);

// Доля строго положительных значений. Для вентиля SwiGLU это доля открытых
// каналов.
float positive_fraction(const Tensor& input);

// Корень из среднего квадрата — масштаб активаций.
float root_mean_square(const Tensor& input);

// Максимум модуля и эксцесс (четвёртый стандартизованный момент минус 3).
// Нужны для контроля выбросов и готовности весов/активаций к квантованию.
float max_absolute(const Tensor& input);
float kurtosis(const Tensor& input);

// Доля элементов с модулем больше порога. Для вентилей FFN это доля
// насыщенных каналов: tanh/sigmoid перестают различать входы.
float saturated_fraction(const Tensor& input, float threshold);

// Среднее значение всех элементов. Нужно для статистик GDN (alpha/beta).
float mean_value(const Tensor& input);

// Подробная диагностика матрицы внимания по головам.
//
// weights: (батч * головы, запросы, ключи) — выход softmax после маски.
// heads задаёт, сколько из ведущих матриц относятся к головам одного примера;
// матрицы идут в порядке (пример, голова).
struct AttentionDiagnostics {
  // Средняя по головам нормированная энтропия, а также минимум, максимум и
  // медиана по головам. Единица — равномерное внимание.
  float entropy_mean = 0.0f;
  float entropy_min = 0.0f;
  float entropy_max = 0.0f;
  float entropy_median = 0.0f;
  // Доля голов, у которых средняя нормированная энтропия выше 0.95, то есть
  // голова почти не выбирает ключи.
  float dead_head_fraction = 0.0f;
  // Средняя позиционная дистанция «запрос минус ключ» в токенах.
  float distance_mean = 0.0f;
  // Средняя масса внимания на самый первый ключ (позиция 0), когда он виден.
  float sink_mass = 0.0f;
  // Средняя масса внимания на ключ, непосредственно предшествующий запросу.
  float prev_token_mass = 0.0f;
};

AttentionDiagnostics attention_diagnostics(const Tensor& weights,
                                           int64_t query_offset,
                                           int64_t window = 0,
                                           int64_t heads = 1);

// Каузальная маска на последние две оси (запросы x ключи): позиция запроса не
// должна видеть ключи из будущего. query_offset — номер первого запроса, он
// ненулевой при генерации с KV-кэшем, когда запрос один, а ключей уже много.
//
// Замаскированные позиции получают минус бесконечность: после exp это точный
// нуль, без подбора «достаточно большого» отрицательного числа.
Tensor causal_mask(const Tensor& scores, int64_t query_offset);

// Слитая цепочка внимания: softmax(маска(scores * scale)).
//
// Собрана в одну операцию не ради красоты. Порознь это шесть проходов по
// тензору размера (матрицы x запросы x ключи): умножение на скаляр, маска и
// четыре прохода самого softmax. Слитая версия делает четыре прохода и только
// по видимой части строки, а её у каузальной маски в среднем половина; два
// промежуточных тензора при этом не выделяются вовсе.
//
// Результат совпадает с раздельной цепочкой побитово, и это свойство, а не
// совпадение: закрытые позиции дают после экспоненты ровно нуль, нуль не
// меняет ни максимум, ни сумму — а сумма считается по накопителям, номер
// которых у элемента зависит только от его индекса, так что укорочение строки
// не переставляет слагаемые.
//
// window > 0 включает скользящее окно (Gemma 2/3): запрос видит не дальше
// window последних позиций. softcap > 0 применяет tanh-ограничение к оценкам
// до маски и softmax: softcap * tanh(scores * scale / softcap).
Tensor masked_softmax(const Tensor& scores, float scale, int64_t query_offset,
                      int64_t window = 0, float softcap = 0.0f,
                      bool bidirectional = false);

// Обратный проход слитой цепочки. Маска в нём не участвует: на закрытых
// позициях выход нулевой, а производная softmax пропорциональна выходу,
// поэтому там и так получается нуль.
Tensor masked_softmax_backward(const Tensor& grad_output, const Tensor& output,
                               float scale, int64_t query_offset);
// Полная версия: учитывает окно/softcap. scores нужен только при softcap > 0 —
// по нему считается производная tanh.
Tensor masked_softmax_backward(const Tensor& grad_output, const Tensor& output,
                               const Tensor& scores, float scale,
                               int64_t query_offset, int64_t window,
                               float softcap, bool bidirectional = false);
Tensor causal_mask_backward(const Tensor& grad_output, int64_t query_offset);

// Мягкое ограничение через tanh: cap * tanh(x / cap). Нужно для выходных
// логитов Gemma 2 (и на случай, если у Gemma 3 оно включено конфигом).
Tensor tanh_softcap(const Tensor& input, float cap);
Tensor tanh_softcap_backward(const Tensor& grad_output, const Tensor& input,
                             float cap);

}  // namespace ops
}  // namespace llm

#endif  // LLM_OPS_NN_H_
