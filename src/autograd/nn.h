// Дифференцируемые операции модели.
//
// Отделены от autograd/ops.h по смыслу: там общематематические операции, здесь
// то, из чего собран именно трансформер. У большинства из них обратный проход
// сделан отдельным ядром в ops/, а не собран из примитивов, поэтому обвязка
// здесь тоньше — она только заводит узел и передаёт сохранённые значения.

#ifndef LLM_AUTOGRAD_NN_H_
#define LLM_AUTOGRAD_NN_H_

#include <cstdint>
#include <vector>

#include "autograd/node.h"

namespace llm {
namespace autograd {

// Нормировка по последней оси с обучаемым масштабом.
Var rms_norm(const Var& input, const Var& weight, float eps);

// Нормировка с центрированием и свободным членом — для сравнения с RMSNorm.
Var layer_norm(const Var& input, const Var& weight, const Var& bias, float eps);

Var softmax(const Var& input);
Var silu(const Var& input);
Var gelu(const Var& input);
// Сигмоида и softplus собираются из примитивов: нужны Gated DeltaNet
// (beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias))).
Var sigmoid(const Var& input);
Var softplus(const Var& input);

// Слитый Gated DeltaNet: рекуррентное состояние по всей последовательности
// считается одним ядром (ops/gdn.cpp), а не тысячами мелких узлов autograd.
// q/k: (batch, n_v, seq, key_dim), v: (batch, n_v, seq, value_dim),
// beta/g: (batch, n_v, seq), initial_state: (batch, n_v, key_dim, value_dim).
// output: (batch, seq, n_v * value_dim); final_state — значение без графа
// (нужно для KV-кэша/диагностики).
struct GatedDeltaNetResult {
  Var output;
  Tensor final_state;
};

GatedDeltaNetResult gated_delta_net(const Var& q, const Var& k, const Var& v,
                                    const Var& beta, const Var& g,
                                    const Var& initial_state, float scale);

// Слитое causal depthwise conv1d + SiLU для Gated DeltaNet (Qwen3.5).
// input: (batch, seq, channels), weight: (channels, kernel),
// initial_state: (batch, kernel - 1, channels) или неопределённый (нули).
// output: (batch, seq, channels); final_state — последние kernel - 1 сырых
// значений расширенной последовательности (для KvCache), без графа.
struct CausalConv1dSiluResult {
  Var output;
  Tensor final_state;
};

CausalConv1dSiluResult causal_conv1d_silu(const Var& input, const Var& weight,
                                          const Tensor& initial_state,
                                          int64_t dilation = 1);

// Маска «не смотреть в будущее» на последние две оси.
Var causal_mask(const Var& scores, int64_t query_offset);

// Слитая цепочка внимания: softmax(маска(softcap(scores * scale))). Совпадает
// с раздельной побитово при window == 0 и softcap == 0 — см. ops/nn.h.
Var masked_softmax(const Var& scores, float scale, int64_t query_offset,
                   int64_t window = 0, float softcap = 0.0f,
                   bool bidirectional = false);

// Мягкое ограничение выходных логитов: cap * tanh(x / cap).
Var tanh_softcap(const Var& input, float cap);

// Выбор строк таблицы по индексам токенов. Результат: (ids.size(), dim).
Var embedding(const Var& weight, const std::vector<int32_t>& ids);

// Поворотное кодирование позиции. Обучаемых весов нет, но градиент через него
// проходит — и поворачивается обратно. factors — множители частот частичного
// RoPE (см. ops/rope.h), могут быть nullptr.
Var rope(const Var& input, int64_t position_offset, float theta,
         const std::vector<float>* factors = nullptr);

// Функция потерь: скаляр, от которого идёт обратный проход всего обучения.
Var cross_entropy(const Var& logits, const std::vector<int32_t>& targets);

// Вспомогательные потери, удерживающие логиты от дрейфа по абсолютной
// величине.
Var z_loss(const Var& logits);

}  // namespace autograd
}  // namespace llm

#endif  // LLM_AUTOGRAD_NN_H_
