#include "ops/delta_rule.h"

#include <algorithm>
#include <vector>

#include "core/check.h"
#include "ops/parallel.h"

namespace llm {
namespace ops {
namespace {

// Разбор и проверка форм. Вынесено сюда, потому что прямой и обратный проходы
// требуют одного и того же, а расхождение между их проверками означало бы, что
// одна из них врёт.
struct Shapes {
  int64_t batch = 0;
  int64_t heads = 0;
  int64_t seq = 0;
  int64_t k_dim = 0;
  int64_t v_dim = 0;
};

Shapes check_shapes(const Tensor& query, const Tensor& key, const Tensor& value,
                    const Tensor& decay, const Tensor& beta,
                    const Tensor& initial_state) {
  LLM_CHECK_MSG(query.rank() == 4,
                "запросы ждут (батч, головы, позиция, "
                "канал), получено "
                    << query.shape());
  Shapes s;
  s.batch = query.dim(0);
  s.heads = query.dim(1);
  s.seq = query.dim(2);
  s.k_dim = query.dim(3);

  LLM_CHECK_MSG(key.shape() == query.shape(),
                "ключи формы " << key.shape() << " не совпали с запросами "
                               << query.shape());
  LLM_CHECK_MSG(value.rank() == 4,
                "значения ждут четыре оси, получено " << value.shape());
  LLM_CHECK_MSG(value.dim(0) == s.batch && value.dim(1) == s.heads &&
                    value.dim(2) == s.seq,
                "значения формы " << value.shape() << " не совпали с запросами "
                                  << query.shape() << " по первым трём осям");
  s.v_dim = value.dim(3);

  const Shape scalar_shape({s.batch, s.heads, s.seq});
  LLM_CHECK_MSG(decay.shape() == scalar_shape,
                "распад формы " << decay.shape() << " вместо " << scalar_shape);
  LLM_CHECK_MSG(beta.shape() == scalar_shape,
                "beta формы " << beta.shape() << " вместо " << scalar_shape);

  // Отсутствие начального состояния — это тензор нулевого ранга, то есть
  // Tensor по умолчанию. Проверять numel нельзя: у ранга нуль произведение
  // осей пустое, а пустое произведение равно ЕДИНИЦЕ, и такой тензор прошёл бы
  // как заданный. На этом здесь уже попались.
  if (initial_state.rank() != 0) {
    const Shape state_shape({s.batch, s.heads, s.k_dim, s.v_dim});
    LLM_CHECK_MSG(initial_state.shape() == state_shape,
                  "начальное состояние формы " << initial_state.shape()
                                               << " вместо " << state_shape);
  }
  return s;
}

}  // namespace

Tensor gated_delta_rule(const Tensor& query, const Tensor& key,
                        const Tensor& value, const Tensor& decay,
                        const Tensor& beta, const Tensor& initial_state,
                        Tensor* final_state) {
  const Shapes s = check_shapes(query, key, value, decay, beta, initial_state);

  const Tensor q = query.contiguous();
  const Tensor k = key.contiguous();
  const Tensor v = value.contiguous();
  const Tensor d = decay.contiguous();
  const Tensor b = beta.contiguous();
  const Tensor s0 =
      initial_state.rank() != 0 ? initial_state.contiguous() : Tensor();

  Tensor out = Tensor::uninitialized(Shape({s.batch, s.heads, s.seq, s.v_dim}));
  const int64_t state_size = s.k_dim * s.v_dim;
  if (final_state != nullptr) {
    *final_state =
        Tensor::uninitialized(Shape({s.batch, s.heads, s.k_dim, s.v_dim}));
  }

  // Пустая последовательность — не ошибка, но и работы в ней нет. Состояние
  // при этом обязано выйти равным начальному, а не остаться мусором из
  // uninitialized.
  const float* q_data = s.seq > 0 ? q.data() : nullptr;
  const float* k_data = s.seq > 0 ? k.data() : nullptr;
  const float* v_data = s.seq > 0 ? v.data() : nullptr;
  const float* d_data = s.seq > 0 ? d.data() : nullptr;
  const float* b_data = s.seq > 0 ? b.data() : nullptr;
  float* out_data = out.numel() > 0 ? out.data() : nullptr;
  const float* s0_data = s0.rank() != 0 ? s0.data() : nullptr;
  float* final_data = final_state != nullptr ? final_state->data() : nullptr;

  for_rows(s.batch * s.heads, s.seq * state_size, [&](int64_t pair) {
    // Состояние у каждой пары своё и живёт только внутри обхода: делить его
    // между потоками нечем и не нужно.
    std::vector<float> state(static_cast<std::size_t>(state_size), 0.0f);
    if (s0_data != nullptr) {
      const float* source = s0_data + pair * state_size;
      for (int64_t i = 0; i < state_size; ++i) {
        state[static_cast<std::size_t>(i)] = source[i];
      }
    }
    std::vector<double> memory(static_cast<std::size_t>(s.v_dim), 0.0);
    std::vector<float> delta(static_cast<std::size_t>(s.v_dim), 0.0f);

    for (int64_t t = 0; t < s.seq; ++t) {
      const int64_t scalar_index = pair * s.seq + t;
      const float decay_t = d_data[scalar_index];
      const float beta_t = b_data[scalar_index];
      const float* q_row = q_data + (pair * s.seq + t) * s.k_dim;
      const float* k_row = k_data + (pair * s.seq + t) * s.k_dim;
      const float* v_row = v_data + (pair * s.seq + t) * s.v_dim;
      float* out_row = out_data + (pair * s.seq + t) * s.v_dim;

      for (int64_t i = 0; i < state_size; ++i) {
        state[static_cast<std::size_t>(i)] *= decay_t;
      }

      // Свёртки по k_dim считаются в double и округляются один раз. Порядок
      // задан обходом i по возрастанию, и от числа потоков он не зависит:
      // целая пара (пример, голова) достаётся одному потоку.
      for (int64_t j = 0; j < s.v_dim; ++j) {
        memory[static_cast<std::size_t>(j)] = 0.0;
      }
      for (int64_t i = 0; i < s.k_dim; ++i) {
        const double key_i = static_cast<double>(k_row[i]);
        const float* state_row = state.data() + i * s.v_dim;
        for (int64_t j = 0; j < s.v_dim; ++j) {
          memory[static_cast<std::size_t>(j)] +=
              static_cast<double>(state_row[j]) * key_i;
        }
      }

      for (int64_t j = 0; j < s.v_dim; ++j) {
        delta[static_cast<std::size_t>(j)] =
            static_cast<float>((static_cast<double>(v_row[j]) -
                                memory[static_cast<std::size_t>(j)]) *
                               static_cast<double>(beta_t));
      }
      for (int64_t i = 0; i < s.k_dim; ++i) {
        const float key_i = k_row[i];
        float* state_row = state.data() + i * s.v_dim;
        for (int64_t j = 0; j < s.v_dim; ++j) {
          state_row[j] += key_i * delta[static_cast<std::size_t>(j)];
        }
      }

      for (int64_t j = 0; j < s.v_dim; ++j) {
        memory[static_cast<std::size_t>(j)] = 0.0;
      }
      for (int64_t i = 0; i < s.k_dim; ++i) {
        const double query_i = static_cast<double>(q_row[i]);
        const float* state_row = state.data() + i * s.v_dim;
        for (int64_t j = 0; j < s.v_dim; ++j) {
          memory[static_cast<std::size_t>(j)] +=
              static_cast<double>(state_row[j]) * query_i;
        }
      }
      for (int64_t j = 0; j < s.v_dim; ++j) {
        out_row[j] = static_cast<float>(memory[static_cast<std::size_t>(j)]);
      }
    }

    if (final_data != nullptr) {
      float* target = final_data + pair * state_size;
      for (int64_t i = 0; i < state_size; ++i) {
        target[i] = state[static_cast<std::size_t>(i)];
      }
    }
  });
  return out;
}

void gated_delta_rule_backward(const Tensor& grad_output, const Tensor& query,
                               const Tensor& key, const Tensor& value,
                               const Tensor& decay, const Tensor& beta,
                               const Tensor& initial_state, Tensor* grad_query,
                               Tensor* grad_key, Tensor* grad_value,
                               Tensor* grad_decay, Tensor* grad_beta,
                               Tensor* grad_initial_state, int64_t chunk) {
  LLM_CHECK(grad_query != nullptr && grad_key != nullptr &&
            grad_value != nullptr && grad_decay != nullptr &&
            grad_beta != nullptr);
  const Shapes s = check_shapes(query, key, value, decay, beta, initial_state);
  LLM_CHECK_MSG(
      grad_output.shape() == Shape({s.batch, s.heads, s.seq, s.v_dim}),
      "градиент выхода формы " << grad_output.shape() << " не подходит");

  const Tensor g = grad_output.contiguous();
  const Tensor q = query.contiguous();
  const Tensor k = key.contiguous();
  const Tensor v = value.contiguous();
  const Tensor d = decay.contiguous();
  const Tensor b = beta.contiguous();
  const Tensor s0 =
      initial_state.rank() != 0 ? initial_state.contiguous() : Tensor();

  const int64_t state_size = s.k_dim * s.v_dim;
  *grad_query = Tensor::uninitialized(query.shape());
  *grad_key = Tensor::uninitialized(key.shape());
  *grad_value = Tensor::uninitialized(value.shape());
  *grad_decay = Tensor::uninitialized(decay.shape());
  *grad_beta = Tensor::uninitialized(beta.shape());
  if (grad_initial_state != nullptr) {
    *grad_initial_state =
        Tensor::zeros(Shape({s.batch, s.heads, s.k_dim, s.v_dim}));
  }

  const float* g_data = s.seq > 0 ? g.data() : nullptr;
  const float* q_data = s.seq > 0 ? q.data() : nullptr;
  const float* k_data = s.seq > 0 ? k.data() : nullptr;
  const float* v_data = s.seq > 0 ? v.data() : nullptr;
  const float* d_data = s.seq > 0 ? d.data() : nullptr;
  const float* b_data = s.seq > 0 ? b.data() : nullptr;
  const float* s0_data = s0.rank() != 0 ? s0.data() : nullptr;
  float* dq_data = s.seq > 0 ? grad_query->data() : nullptr;
  float* dk_data = s.seq > 0 ? grad_key->data() : nullptr;
  float* dv_data = s.seq > 0 ? grad_value->data() : nullptr;
  float* dd_data = s.seq > 0 ? grad_decay->data() : nullptr;
  float* db_data = s.seq > 0 ? grad_beta->data() : nullptr;
  float* ds0_data =
      grad_initial_state != nullptr ? grad_initial_state->data() : nullptr;

  // Размер куска. Ноль просит выбрать самим, и берётся корень из длины:
  // память это (seq / chunk + chunk) состояний, и минимум у неё там. Корень
  // считается перебором, а не через sqrt, чтобы не зависеть от округления.
  int64_t chunk_size = chunk;
  if (chunk_size <= 0) {
    chunk_size = 1;
    while (chunk_size * chunk_size < s.seq) {
      ++chunk_size;
    }
  }
  // Кусок длиннее прохода — это тот же один кусок, но окно под него незачем
  // заводить по запрошенной длине.
  if (s.seq > 0 && chunk_size > s.seq) {
    chunk_size = s.seq;
  }
  const int64_t chunks = s.seq > 0 ? (s.seq + chunk_size - 1) / chunk_size : 0;

  for_rows(s.batch * s.heads, s.seq * state_size, [&](int64_t pair) {
    std::vector<double> memory(static_cast<std::size_t>(s.v_dim), 0.0);
    std::vector<float> delta(static_cast<std::size_t>(s.v_dim), 0.0f);

    // Один шаг прямого прохода — ровно тот же, что в gated_delta_rule. Он
    // нужен в двух местах: когда снимаются опорные состояния и когда кусок
    // разворачивается заново. Общий код здесь не ради краткости: он и есть
    // обоснование того, что развёрнутое состояние совпадает с исходным
    // побитово. Два похожих куска кода такого обоснования не дают.
    const auto step = [&](const float* before, float* after, int64_t t) {
      const int64_t scalar_index = pair * s.seq + t;
      const float decay_t = d_data[scalar_index];
      const float beta_t = b_data[scalar_index];
      const float* k_row = k_data + scalar_index * s.k_dim;
      const float* v_row = v_data + scalar_index * s.v_dim;

      for (int64_t i = 0; i < state_size; ++i) {
        after[i] = before[i] * decay_t;
      }
      for (int64_t j = 0; j < s.v_dim; ++j) {
        memory[static_cast<std::size_t>(j)] = 0.0;
      }
      for (int64_t i = 0; i < s.k_dim; ++i) {
        const double key_i = static_cast<double>(k_row[i]);
        const float* row = after + i * s.v_dim;
        for (int64_t j = 0; j < s.v_dim; ++j) {
          memory[static_cast<std::size_t>(j)] +=
              static_cast<double>(row[j]) * key_i;
        }
      }
      for (int64_t j = 0; j < s.v_dim; ++j) {
        delta[static_cast<std::size_t>(j)] =
            static_cast<float>((static_cast<double>(v_row[j]) -
                                memory[static_cast<std::size_t>(j)]) *
                               static_cast<double>(beta_t));
      }
      for (int64_t i = 0; i < s.k_dim; ++i) {
        const float key_i = k_row[i];
        float* row = after + i * s.v_dim;
        for (int64_t j = 0; j < s.v_dim; ++j) {
          row[j] += key_i * delta[static_cast<std::size_t>(j)];
        }
      }
    };

    // Опорные состояния: checkpoints[c] — состояние ДО шага c * chunk_size.
    // Прямой проход здесь идёт целиком, но наружу из него остаётся каждое
    // chunk_size-е состояние, а не все.
    std::vector<float> checkpoints(
        static_cast<std::size_t>(chunks * state_size), 0.0f);
    {
      std::vector<float> rolling(static_cast<std::size_t>(state_size), 0.0f);
      std::vector<float> next(static_cast<std::size_t>(state_size), 0.0f);
      if (s0_data != nullptr) {
        const float* source = s0_data + pair * state_size;
        for (int64_t i = 0; i < state_size; ++i) {
          rolling[static_cast<std::size_t>(i)] = source[i];
        }
      }
      for (int64_t t = 0; t < s.seq; ++t) {
        if (t % chunk_size == 0) {
          float* target = checkpoints.data() + (t / chunk_size) * state_size;
          for (int64_t i = 0; i < state_size; ++i) {
            target[i] = rolling[static_cast<std::size_t>(i)];
          }
        }
        step(rolling.data(), next.data(), t);
        rolling.swap(next);
      }
    }

    // Окно разворота одного куска: window[i] — состояние ДО шага begin + i,
    // поэтому их chunk_size + 1.
    std::vector<float> window(
        static_cast<std::size_t>((chunk_size + 1) * state_size), 0.0f);

    // Обратный обход. adjoint — градиент по состоянию ПОСЛЕ шага t; после
    // последнего шага на состояние ничего не приходит, кроме выхода, поэтому
    // начинается он нулями. Градиент через конечное состояние не идёт: оно
    // уходит в кэш, а через кэш градиента нет — ровно как у KV-кэша.
    std::vector<double> adjoint(static_cast<std::size_t>(state_size), 0.0);
    std::vector<double> d_delta(static_cast<std::size_t>(s.v_dim), 0.0);
    std::vector<double> d_memory(static_cast<std::size_t>(s.v_dim), 0.0);

    for (int64_t c = chunks - 1; c >= 0; --c) {
      const int64_t begin = c * chunk_size;
      const int64_t end = std::min(begin + chunk_size, s.seq);

      // Кусок разворачивается заново из опорного состояния — и только теперь,
      // когда обратный обход до него дошёл.
      {
        const float* source = checkpoints.data() + c * state_size;
        for (int64_t i = 0; i < state_size; ++i) {
          window[static_cast<std::size_t>(i)] = source[i];
        }
        for (int64_t t = begin; t < end; ++t) {
          step(window.data() + (t - begin) * state_size,
               window.data() + (t - begin + 1) * state_size, t);
        }
      }

      for (int64_t t = end - 1; t >= begin; --t) {
        const int64_t scalar_index = pair * s.seq + t;
        const float decay_t = d_data[scalar_index];
        const float beta_t = b_data[scalar_index];
        const float* q_row = q_data + scalar_index * s.k_dim;
        const float* k_row = k_data + scalar_index * s.k_dim;
        const float* v_row = v_data + scalar_index * s.v_dim;
        const float* g_row = g_data + scalar_index * s.v_dim;
        const float* before = window.data() + (t - begin) * state_size;
        const float* after = window.data() + (t - begin + 1) * state_size;
        float* dq_row = dq_data + scalar_index * s.k_dim;
        float* dk_row = dk_data + scalar_index * s.k_dim;
        float* dv_row = dv_data + scalar_index * s.v_dim;

        // Градиент по запросу: выход есть q^T S, значит dq_i = sum_j S[i,j]
        // g_j. Состояние здесь — ПОСЛЕ шага, то есть то же, которым считался
        // выход.
        for (int64_t i = 0; i < s.k_dim; ++i) {
          double sum = 0.0;
          const float* row = after + i * s.v_dim;
          for (int64_t j = 0; j < s.v_dim; ++j) {
            sum += static_cast<double>(row[j]) * static_cast<double>(g_row[j]);
          }
          dq_row[i] = static_cast<float>(sum);
        }
        // Тот же выход даёт вклад в градиент по состоянию: dS[i,j] += q_i g_j.
        for (int64_t i = 0; i < s.k_dim; ++i) {
          const double query_i = static_cast<double>(q_row[i]);
          double* row = adjoint.data() + i * s.v_dim;
          for (int64_t j = 0; j < s.v_dim; ++j) {
            row[j] += query_i * static_cast<double>(g_row[j]);
          }
        }

        // m и delta восстанавливаются из состояния ДО шага: m = k^T (S * d).
        // Отдельного буфера под распавшееся состояние не нужно — множитель
        // выносится из суммы.
        for (int64_t j = 0; j < s.v_dim; ++j) {
          memory[static_cast<std::size_t>(j)] = 0.0;
        }
        for (int64_t i = 0; i < s.k_dim; ++i) {
          const double key_i = static_cast<double>(k_row[i]);
          const float* row = before + i * s.v_dim;
          for (int64_t j = 0; j < s.v_dim; ++j) {
            memory[static_cast<std::size_t>(j)] +=
                static_cast<double>(row[j]) * key_i;
          }
        }
        for (int64_t j = 0; j < s.v_dim; ++j) {
          memory[static_cast<std::size_t>(j)] *= static_cast<double>(decay_t);
          delta[static_cast<std::size_t>(j)] =
              static_cast<float>((static_cast<double>(v_row[j]) -
                                  memory[static_cast<std::size_t>(j)]) *
                                 static_cast<double>(beta_t));
        }

        // d_delta_j = sum_i k_i dS[i,j] — из внешнего произведения k (x) delta.
        for (int64_t j = 0; j < s.v_dim; ++j) {
          d_delta[static_cast<std::size_t>(j)] = 0.0;
        }
        for (int64_t i = 0; i < s.k_dim; ++i) {
          const double key_i = static_cast<double>(k_row[i]);
          const double* row = adjoint.data() + i * s.v_dim;
          for (int64_t j = 0; j < s.v_dim; ++j) {
            d_delta[static_cast<std::size_t>(j)] += key_i * row[j];
          }
        }

        // delta = (v - m) * beta: отсюда градиенты по значению, beta и m.
        double beta_sum = 0.0;
        for (int64_t j = 0; j < s.v_dim; ++j) {
          const double dd = d_delta[static_cast<std::size_t>(j)];
          dv_row[j] = static_cast<float>(static_cast<double>(beta_t) * dd);
          beta_sum += (static_cast<double>(v_row[j]) -
                       memory[static_cast<std::size_t>(j)]) *
                      dd;
          d_memory[static_cast<std::size_t>(j)] =
              -static_cast<double>(beta_t) * dd;
        }
        db_data[scalar_index] = static_cast<float>(beta_sum);

        // Градиент по ключу: два источника. Первый — внешнее произведение,
        // второй — m = k^T (S * d). Пропустить второй значило бы получить
        // почти правильный градиент, и численная проверка это ловит.
        for (int64_t i = 0; i < s.k_dim; ++i) {
          const double* adjoint_row = adjoint.data() + i * s.v_dim;
          const float* before_row = before + i * s.v_dim;
          double sum = 0.0;
          double through_memory = 0.0;
          for (int64_t j = 0; j < s.v_dim; ++j) {
            sum += adjoint_row[j] *
                   static_cast<double>(delta[static_cast<std::size_t>(j)]);
            through_memory += static_cast<double>(before_row[j]) *
                              d_memory[static_cast<std::size_t>(j)];
          }
          dk_row[i] = static_cast<float>(
              sum + through_memory * static_cast<double>(decay_t));
        }

        // Распавшееся состояние: градиент по нему складывается из прямого
        // вклада и вклада через m. Из него же получаются градиент по распаду и
        // градиент по состоянию предыдущего шага — одним проходом, потому что
        // первый нужен ДО умножения на распад, а второй ПОСЛЕ.
        double decay_sum = 0.0;
        for (int64_t i = 0; i < s.k_dim; ++i) {
          const double key_i = static_cast<double>(k_row[i]);
          double* adjoint_row = adjoint.data() + i * s.v_dim;
          const float* before_row = before + i * s.v_dim;
          for (int64_t j = 0; j < s.v_dim; ++j) {
            const double decayed =
                adjoint_row[j] + key_i * d_memory[static_cast<std::size_t>(j)];
            decay_sum += static_cast<double>(before_row[j]) * decayed;
            adjoint_row[j] = static_cast<double>(decay_t) * decayed;
          }
        }
        dd_data[scalar_index] = static_cast<float>(decay_sum);
      }
    }

    if (ds0_data != nullptr) {
      float* target = ds0_data + pair * state_size;
      for (int64_t i = 0; i < state_size; ++i) {
        target[i] = static_cast<float>(adjoint[static_cast<std::size_t>(i)]);
      }
    }
  });
}

}  // namespace ops
}  // namespace llm
