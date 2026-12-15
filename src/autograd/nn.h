// Дифференцируемые операции модели.
//
// Отделены от autograd/ops.h по смыслу: там общематематические операции, здесь
// то, из чего собран именно трансформер. У большинства из них обратный проход
// сделан отдельным ядром в ops/, а не собран из примитивов, поэтому обвязка
// здесь тоньше — она только заводит узел и передаёт сохранённые значения.

#ifndef LLM_AUTOGRAD_NN_H_
#define LLM_AUTOGRAD_NN_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "autograd/node.h"
#include "core/span.h"

namespace llm {
namespace ops {
struct AttentionReach;
}  // namespace ops
namespace autograd {

// Нормировка по последней оси с обучаемым масштабом.
Var rms_norm(const Var& input, const Var& weight, float eps,
             bool zero_centered = false);

// Нормировка с центрированием и свободным членом — для сравнения с RMSNorm.
Var layer_norm(const Var& input, const Var& weight, const Var& bias, float eps);

Var softmax(const Var& input);
Var sigmoid(const Var& input);
Var softplus(const Var& input);

// Экспонента своим многочленом; ops::exp из elementwise.h идёт через libm и на
// пути модели не годится. Разбор — в ops/nn.h.
Var exp_own(const Var& input);

// Нормировка по L2 по последней оси; обучаемого веса у неё нет, поэтому и
// второго аргумента Var нет. Отличия от RMSNorm разобраны в ops/nn.h.
Var l2_normalize(const Var& input, float eps);

// Причинная свёртка по времени, по каналам; разбор — в ops/causal_conv.h.
// Состояние, как и у дельта-правила, передаётся тензором: оно из кэша, а через
// кэш градиента нет.
Var causal_conv1d(const Var& input, const Var& weight,
                  const Tensor& state = Tensor(),
                  Tensor* final_state = nullptr);

// Линейное внимание с гейтовым дельта-правилом; разбор правила — в
// ops/delta_rule.h.
//
// Начальное состояние передаётся тензором, а не Var, и это не упрощение:
// оно приходит из кэша, а через кэш градиент не идёт — ровно как у KV-кэша.
// final_state, если не nullptr, получает состояние после последнего шага.
Var gated_delta_rule(const Var& query, const Var& key, const Var& value,
                     const Var& decay, const Var& beta,
                     const Tensor& initial_state = Tensor(),
                     Tensor* final_state = nullptr);

// Диагональная линейная рекуррентность h[t] = a[t] * h[t-1] + x[t]; разбор — в
// ops/diagonal_scan.h. Начальное состояние, как и у дельта-правила, тензор, а
// не Var: оно из кэша, а через кэш градиента нет.
Var diagonal_scan(const Var& decay, const Var& input,
                  const Tensor& initial_state = Tensor(),
                  Tensor* final_state = nullptr);

// Квадратный корень с ограниченной производной. Значение — обычный корень, а
// обратный проход делит не на 2 sqrt(x), а на sqrt(max(4x, 1e-6)) — то есть
// производная не выше 1000. Так в чужой реализации (SqrtBoundDerivative,
// modeling_recurrent_gemma.py, _MAX_SQRT_GRADIENT = 1000) удерживается слой
// RG-LRU от NaN: у него аргумент 1 - a^2 уходит к нулю, когда множитель a
// подходит к единице, а у обычного корня производная там бесконечна.
Var sqrt_bounded(const Var& input);
// max(x, 0). Производная в нуле — нуль, как у torch.relu.
Var relu(const Var& input);

// max(x, minimum). Производная — единица там, где x >= minimum, как у
// torch.clamp(min=...): в самой границе градиент проходит.
Var clamp_min(const Var& input, float minimum);
Var silu(const Var& input);
Var gelu(const Var& input);
// GELU через erf (ops::gelu_exact), не через tanh.
Var gelu_exact(const Var& input);

// Мягкое ограничение логитов: cap * tanh(input * scale / cap). Разбор — в
// ops/nn.h. Обратному проходу нужен выход, а не вход, поэтому лента держит
// именно его.
Var softcap(const Var& input, float scale, float cap);

// Маска «не смотреть в будущее» на последние две оси.
Var causal_mask(const Var& scores, int64_t query_offset, int64_t window = 0);

// Слитая цепочка внимания: softmax(маска(scores * scale)). Совпадает с
// раздельной побитово — см. ops/nn.h.
// sinks — стоки внимания, один обучаемый скаляр на голову; пустой Var
// означает, что их нет. Разбор — в ops/nn.h.
//
// reach — двунаправленные блоки (ops::AttentionReach): запросы внутри блока
// видят ключи до его конца. Общий владелец, потому что обратному проходу
// таблица нужна и после возврата из прямого.
Var masked_softmax(
    const Var& scores, float scale, int64_t query_offset, int64_t window = 0,
    const Var& sinks = Var(),
    const std::shared_ptr<const ops::AttentionReach>& reach = nullptr);

// Выбор строк таблицы по индексам токенов. Результат: (ids.size(), dim).
Var embedding(const Var& weight, const std::vector<int32_t>& ids);

// Поворотное кодирование позиции. Обучаемых весов нет, но градиент через него
// проходит — и поворачивается обратно.
// frequencies — таблица частот при растяжении позиций; пустая означает
// «посчитать из theta». Таблица КОПИРУЕТСЯ в замыкание обратного прохода, а не
// запоминается видом: вид указывал бы на буфер вызывающего, а лента живёт до
// backward, то есть дольше вызова.
Var rope(const Var& input, int64_t position_offset, float theta,
         int64_t rotary_dim = 0,
         Span<const double> frequencies = Span<const double>(),
         float magnitude = 1.0f);

// Поворот M-RoPE с таблицей позиций пар: см. ops::rope_table.
Var rope_table(const Var& input, const std::vector<int64_t>& table, float theta,
               int64_t rotary_dim = 0,
               Span<const double> frequencies = Span<const double>(),
               float magnitude = 1.0f);

// Поворот с заданными позициями строк: см. ops::rope_at.
Var rope_at(const Var& input, const std::vector<int64_t>& positions,
            float theta, int64_t rotary_dim = 0,
            Span<const double> frequencies = Span<const double>(),
            float magnitude = 1.0f);

// Функция потерь: скаляр, от которого идёт обратный проход всего обучения.
Var cross_entropy(const Var& logits, const std::vector<int32_t>& targets);

// Вспомогательные потери, удерживающие логиты от дрейфа по абсолютной
// величине.
Var z_loss(const Var& logits);

}  // namespace autograd
}  // namespace llm

#endif  // LLM_AUTOGRAD_NN_H_
