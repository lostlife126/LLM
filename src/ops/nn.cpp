#include "ops/nn.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "core/check.h"
#include "ops/fast_exp.h"
#include "ops/parallel.h"
#include "ops/row_reduce.h"

namespace llm {
namespace ops {
namespace {

// Число строк и длина строки для операций по последней оси.
void row_layout(const Tensor& tensor, int64_t* rows, int64_t* width) {
  LLM_CHECK_MSG(tensor.rank() >= 1,
                "операция по последней оси требует ранга >= 1");
  *width = tensor.dim(-1);
  *rows = *width == 0 ? 0 : tensor.numel() / *width;
}

const float* dense_data(const Tensor& tensor, Tensor* holder) {
  if (tensor.is_contiguous()) {
    return tensor.data();
  }
  *holder = tensor.contiguous();
  return holder->data();
}

// Множитель sqrt(2/pi) из приближения GELU.
const float kGeluCoefficient = 0.7978845608028654f;
const float kGeluCubic = 0.044715f;

}  // namespace

namespace {

// Сдвинутая копия веса для соглашения с нулевым центром.
//
// Копия, а не множитель прямо в формуле, по одной причине: дальше код остаётся
// буквально тем же, и путь по умолчанию считает ровно те же произведения в том
// же порядке. Подставлять «w или 1+w» внутрь внутреннего цикла значило бы
// менять выражение и там, где соглашение обычное, — а побитовое совпадение с
// прежним поведением здесь и есть то, чем правка проверяется.
const float* shift_weight(const float* weight, int64_t width,
                          bool zero_centered, std::vector<float>* holder) {
  if (!zero_centered) {
    return weight;
  }
  holder->resize(static_cast<std::size_t>(width));
  for (int64_t i = 0; i < width; ++i) {
    (*holder)[static_cast<std::size_t>(i)] = 1.0f + weight[i];
  }
  return holder->data();
}

}  // namespace

Tensor rms_norm(const Tensor& input, const Tensor& weight, float eps,
                bool zero_centered) {
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(input, &rows, &width);
  LLM_CHECK_MSG(weight.rank() == 1 && weight.dim(0) == width,
                "вес RMSNorm формы " << weight.shape()
                                     << " не подходит к входу "
                                     << input.shape());

  Tensor input_holder;
  Tensor weight_holder;
  const float* x = dense_data(input, &input_holder);
  std::vector<float> shifted;
  const float* w = shift_weight(dense_data(weight, &weight_holder), width,
                                zero_centered, &shifted);

  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  // Строки независимы: у каждой своя нормировка. Это и делит работу.
  for_rows(rows, width, [&](int64_t row) {
    const float* x_row = x + row * width;
    float* y_row = y + row * width;

    const double sum_squares = row_sum_squares(x_row, width);
    const float scale = static_cast<float>(
        1.0 / std::sqrt(sum_squares / static_cast<double>(width) + eps));

    for (int64_t i = 0; i < width; ++i) {
      y_row[i] = x_row[i] * scale * w[i];
    }
  });
  return out;
}

void rms_norm_backward(const Tensor& grad_output, const Tensor& input,
                       const Tensor& weight, float eps, Tensor* grad_input,
                       Tensor* grad_weight, bool zero_centered) {
  LLM_CHECK(grad_input != nullptr && grad_weight != nullptr);
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(input, &rows, &width);

  Tensor grad_holder;
  Tensor input_holder;
  Tensor weight_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  std::vector<float> shifted;
  const float* w = shift_weight(dense_data(weight, &weight_holder), width,
                                zero_centered, &shifted);

  // Градиент по входу заполняется целиком — каждая строка, каждый элемент, —
  // поэтому обнулять его незачем. Градиент веса, наоборот, накапливается по
  // частям и обязан начинаться с нуля.
  *grad_input = Tensor::uninitialized(input.shape());
  *grad_weight = Tensor::zeros(weight.shape());
  float* dx = grad_input->data();
  float* dw = grad_weight->data();

  // Градиент по входу считается строка за строкой и делится свободно, а
  // градиент веса — сумма по всем строкам, и её приходится собирать по
  // частям: у каждой части свой накопитель, иначе потоки писали бы в один и
  // тот же массив.
  std::vector<double> partial_dw(static_cast<std::size_t>(kSumParts * width),
                                 0.0);

  for_row_parts(rows, width, [&](int64_t part, int64_t first, int64_t last) {
    double* dw_part = partial_dw.data() + part * width;
    for (int64_t row = first; row < last; ++row) {
      const float* x_row = x + row * width;
      const float* g_row = g + row * width;
      float* dx_row = dx + row * width;

      const double sum_squares = row_sum_squares(x_row, width);
      const double mean_square = sum_squares / static_cast<double>(width);
      const double scale = 1.0 / std::sqrt(mean_square + eps);

      // Вес умножается на нормированный вход, поэтому его градиент — сумма по
      // всем строкам от g * x * scale.
      for (int64_t i = 0; i < width; ++i) {
        dw_part[i] += g_row[i] * static_cast<float>(x_row[i] * scale);
      }

      // Производная по входу. Пусть h_i = g_i * w_i — градиент по
      // нормированному значению. Тогда, поскольку нормировка зависит от всей
      // строки,
      //   dx_k = scale * h_k - x_k * scale^3 * (sum_i h_i x_i) / width.
      // Первое слагаемое — «прямой» вклад, второе — через общий множитель.
      const double dot = row_dot3(g_row, w, x_row, width);
      const double correction =
          dot * scale * scale * scale / static_cast<double>(width);

      for (int64_t k = 0; k < width; ++k) {
        const double direct = static_cast<double>(g_row[k]) * w[k] * scale;
        dx_row[k] = static_cast<float>(direct - x_row[k] * correction);
      }
    }
  });

  // Частичные суммы складываются в порядке номеров частей — всегда в одном и
  // том же, независимо от того, какой поток какую часть считал.
  for (int64_t part = 0; part < kSumParts; ++part) {
    const double* dw_part = partial_dw.data() + part * width;
    for (int64_t i = 0; i < width; ++i) {
      dw[i] += static_cast<float>(dw_part[i]);
    }
  }
}

Tensor layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias,
                  float eps) {
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(input, &rows, &width);
  LLM_CHECK_MSG(weight.rank() == 1 && weight.dim(0) == width,
                "вес LayerNorm формы " << weight.shape()
                                       << " не подходит к входу "
                                       << input.shape());
  LLM_CHECK_MSG(bias.rank() == 1 && bias.dim(0) == width,
                "свободный член формы " << bias.shape() << " не подходит");

  Tensor input_holder;
  Tensor weight_holder;
  Tensor bias_holder;
  const float* x = dense_data(input, &input_holder);
  const float* w = dense_data(weight, &weight_holder);
  const float* b = dense_data(bias, &bias_holder);

  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  for_rows(rows, width, [&](int64_t row) {
    const float* x_row = x + row * width;
    float* y_row = y + row * width;

    // Две редукции вместо одной у RMSNorm: сначала среднее, потом дисперсия
    // вокруг него.
    const double mean = row_sum(x_row, width) / static_cast<double>(width);
    const double sum_squares = row_sum_centered_squares(x_row, mean, width);
    const double scale =
        1.0 / std::sqrt(sum_squares / static_cast<double>(width) + eps);

    for (int64_t i = 0; i < width; ++i) {
      const double normalized = (static_cast<double>(x_row[i]) - mean) * scale;
      y_row[i] = static_cast<float>(normalized) * w[i] + b[i];
    }
  });
  return out;
}

void layer_norm_backward(const Tensor& grad_output, const Tensor& input,
                         const Tensor& weight, float eps, Tensor* grad_input,
                         Tensor* grad_weight, Tensor* grad_bias) {
  LLM_CHECK(grad_input != nullptr && grad_weight != nullptr &&
            grad_bias != nullptr);
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(input, &rows, &width);

  Tensor grad_holder;
  Tensor input_holder;
  Tensor weight_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  const float* w = dense_data(weight, &weight_holder);

  // По входу — заполняется целиком, обнулять незачем; по весу и свободному
  // члену — накапливается, начинать надо с нуля.
  *grad_input = Tensor::uninitialized(input.shape());
  *grad_weight = Tensor::zeros(weight.shape());
  *grad_bias = Tensor::zeros(weight.shape());
  float* dx = grad_input->data();
  float* dw = grad_weight->data();
  float* db = grad_bias->data();

  // Те же две суммы по строкам, что у RMSNorm, плюс свободный член. Порядок
  // суммирования фиксирован числом частей — см. for_row_parts.
  std::vector<double> partial_dw(static_cast<std::size_t>(kSumParts * width),
                                 0.0);
  std::vector<double> partial_db(static_cast<std::size_t>(kSumParts * width),
                                 0.0);

  for_row_parts(rows, width, [&](int64_t part, int64_t first, int64_t last) {
    double* dw_part = partial_dw.data() + part * width;
    double* db_part = partial_db.data() + part * width;
    for (int64_t row = first; row < last; ++row) {
      const float* x_row = x + row * width;
      const float* g_row = g + row * width;
      float* dx_row = dx + row * width;

      const double mean = row_sum(x_row, width) / static_cast<double>(width);
      const double sum_squares = row_sum_centered_squares(x_row, mean, width);
      const double scale =
          1.0 / std::sqrt(sum_squares / static_cast<double>(width) + eps);

      // Свободный член прибавляется как есть, поэтому его градиент — просто
      // сумма по строкам.
      // Градиенты веса и свободного члена и обе поправки по входу считаются
      // одним проходом: всем четырём нужно нормированное значение, а оно
      // стоит вычитания и умножения. Раньше проходов было три, и normalized
      // считалось трижды на каждый элемент.
      //
      // Накопителей по восемь у каждой из двух сумм — по той же причине, что
      // и везде: цепочка сложений иначе упирается в задержку, а порядок
      // остаётся заданным исходником. См. ops/row_reduce.h.
      double sum_h_parts[kRowParts] = {};
      double sum_hn_parts[kRowParts] = {};
      const auto accumulate = [&](int64_t i, int j) {
        const double normalized =
            (static_cast<double>(x_row[i]) - mean) * scale;
        const double h = static_cast<double>(g_row[i]) * w[i];
        db_part[i] += g_row[i];
        dw_part[i] += g_row[i] * static_cast<float>(normalized);
        sum_h_parts[j] += h;
        sum_hn_parts[j] += h * normalized;
      };
      int64_t i = 0;
      for (; i + kRowParts <= width; i += kRowParts) {
        for (int j = 0; j < kRowParts; ++j) {
          accumulate(i + j, j);
        }
      }
      for (int j = 0; i < width; ++i, ++j) {
        accumulate(i, j);
      }
      double sum_h = 0.0;
      double sum_h_normalized = 0.0;
      for (int j = 0; j < kRowParts; ++j) {
        sum_h += sum_h_parts[j];
        sum_h_normalized += sum_hn_parts[j];
      }
      const double mean_h = sum_h / static_cast<double>(width);
      const double mean_h_normalized =
          sum_h_normalized / static_cast<double>(width);

      for (int64_t k = 0; k < width; ++k) {
        const double h = static_cast<double>(g_row[k]) * w[k];
        const double normalized =
            (static_cast<double>(x_row[k]) - mean) * scale;
        dx_row[k] = static_cast<float>(
            scale * (h - mean_h - normalized * mean_h_normalized));
      }
    }
  });

  for (int64_t part = 0; part < kSumParts; ++part) {
    const double* dw_part = partial_dw.data() + part * width;
    const double* db_part = partial_db.data() + part * width;
    for (int64_t i = 0; i < width; ++i) {
      dw[i] += static_cast<float>(dw_part[i]);
      db[i] += static_cast<float>(db_part[i]);
    }
  }
}

Tensor softmax(const Tensor& input) {
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(input, &rows, &width);

  Tensor input_holder;
  const float* x = dense_data(input, &input_holder);

  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  for_rows(rows, width, [&](int64_t row) {
    const float* x_row = x + row * width;
    float* y_row = y + row * width;

    // Вычитание максимума не меняет результат математически, но без него exp
    // переполняется: логит 90 уже даёт бесконечность в float.
    const float maximum = row_max(x_row, width);

    // Экспонента считается массивом: поэлементный std::exp — вызов функции
    // из libm, через который автовекторизатор не переступает, и на нём одном
    // раньше уходила заметная часть шага обучения.
    exp_shifted(x_row, maximum, y_row, width);

    // Сумма — с фиксированным числом накопителей (см. ops/row_reduce.h).
    // Порядок задан исходником, а не шириной вектора, поэтому результат
    // одинаков на любом наборе инструкций.
    const float inverse = static_cast<float>(1.0 / row_sum(y_row, width));
    for (int64_t i = 0; i < width; ++i) {
      y_row[i] *= inverse;
    }
  });
  return out;
}

namespace {

bool is_visible(int64_t query, int64_t key, int64_t query_offset,
                int64_t window) {
  const int64_t position = query + query_offset;
  if (key > position) {
    return false;  // будущее
  }
  // Окно: видны последние window позиций, считая себя. Ноль — вся история.
  return window == 0 || key > position - window;
}

// Первый видимый ключ строки. Вынесено затем, чтобы слитная цепочка и
// раздельная считали границу ОДНИМ выражением: расхождение между ними как раз
// и есть та ошибка, которую ни одна из них по отдельности не покажет.
int64_t first_visible(int64_t position, int64_t window) {
  if (window == 0) {
    return 0;
  }
  const int64_t first = position - window + 1;
  return first > 0 ? first : 0;
}

}  // namespace

namespace {

void check_reach(const AttentionReach* reach, int64_t matrices,
                 int64_t queries) {
  if (reach == nullptr) {
    return;
  }
  LLM_CHECK_MSG(reach->batches >= 1 && matrices % reach->batches == 0,
                "число матриц оценок " << matrices
                                       << " не делится на число элементов "
                                          "батча "
                                       << reach->batches);
  LLM_CHECK_MSG(
      static_cast<int64_t>(reach->last.size()) == reach->batches * queries,
      "длина таблицы видимости " << reach->last.size() << ", ждали "
                                 << reach->batches << " x " << queries);
}

// Число видимых ключей запроса: диагональ плюс, если задано, продолжение до
// конца блока. Не меньше диагонали: блок только добавляет ключи.
int64_t reach_available(const AttentionReach* reach, int64_t matrix,
                        int64_t matrices, int64_t queries, int64_t query,
                        int64_t query_offset) {
  int64_t last = query + query_offset;
  if (reach != nullptr) {
    const int64_t batch = matrix / (matrices / reach->batches);
    const int64_t extra =
        reach->last[static_cast<std::size_t>(batch * queries + query)];
    if (extra > last) {
      last = extra;
    }
  }
  return last + 1;
}

}  // namespace

Tensor masked_softmax(const Tensor& scores, float scale, int64_t query_offset,
                      int64_t window, const Tensor& sinks,
                      const AttentionReach* reach) {
  LLM_CHECK_MSG(scores.rank() >= 2, "маске нужны оси запросов и ключей");
  const int64_t keys = scores.dim(-1);
  const int64_t queries = scores.dim(-2);

  const float* sink_data = nullptr;
  int64_t sink_heads = 0;
  if (sinks.defined() && sinks.numel() != 0) {
    LLM_CHECK_MSG(sinks.rank() == 1, "стоки внимания — один скаляр на голову");
    LLM_CHECK_MSG(sinks.is_contiguous(), "стоки внимания ожидаются сплошными");
    sink_data = sinks.data();
    sink_heads = sinks.numel();
  }

  Tensor out = Tensor::uninitialized(scores.shape());
  // Пустой тензор — не ошибка, но и работы с ним нет. Проверка стоит до
  // подсчёта матриц: делится там на queries * keys, а пустым тензор бывает
  // ровно тогда, когда один из множителей нулевой. Без неё получался не отказ
  // с сообщением, а SIGFPE. Соседняя attention_entropy эту проверку имеет —
  // здесь её просто забыли.
  if (scores.numel() == 0) {
    return out;
  }
  const int64_t matrices = scores.numel() / (queries * keys);
  check_reach(reach, matrices, queries);

  Tensor holder;
  const float* x = dense_data(scores, &holder);
  float* y = out.data();

  // Делится по матрицам, а не по строкам, и это не мелочь. Цена строки здесь
  // растёт с номером запроса: маска открывает ему всё больше ключей. Деление
  // подряд идущими кусками отдало бы последнему потоку семь шестнадцатых
  // работы вместо четырёх, и шестикратный выигрыш на операции почти целиком
  // съелся бы перекосом. У матриц профиль одинаковый, поэтому по ним делить
  // ровно.
  for_rows(matrices, queries * keys, [&](int64_t matrix) {
    // Голова этой матрицы. Ось матриц — (батч, головы), разбор в заголовке.
    const float sink =
        sink_data != nullptr ? sink_data[matrix % sink_heads] : 0.0f;
    for (int64_t query = 0; query < queries; ++query) {
      const int64_t row = matrix * queries + query;
      // Сколько ключей видит этот запрос: себя и всё прошлое, но не больше, чем
      // есть ключей.
      const int64_t available = reach_available(reach, matrix, matrices,
                                                queries, query, query_offset);
      const int64_t limit =
          available < keys ? (available > 0 ? available : 0) : keys;
      // Граница обрезается по limit, и это не перестраховка. Окно может
      // уехать целиком за пределы имеющихся ключей — тогда видимых позиций в
      // строке нет вовсе, а необрезанная граница оказалась бы БОЛЬШЕ длины
      // строки, и зануление головы писало бы за её пределы, в соседнюю.
      // Нашлось тестом, не рассуждением.
      const int64_t raw_first = first_visible(query + query_offset, window);
      const int64_t first = raw_first < limit ? raw_first : limit;
      const float* x_row = x + row * keys;
      float* y_row = y + row * keys;

      // Умножение на масштаб и поиск максимума — одним проходом. Масштаб
      // положителен, поэтому порядок «умножить, потом взять максимум» и
      // «взять максимум, потом умножить» дали бы одно и то же; выбран первый,
      // потому что умноженные значения всё равно нужны дальше.
      float maximum = -std::numeric_limits<float>::infinity();
      for (int64_t i = first; i < limit; ++i) {
        y_row[i] = x_row[i] * scale;
        if (y_row[i] > maximum) {
          maximum = y_row[i];
        }
      }
      // Сток входит в максимум наравне с оценками: у них максимум берётся по
      // объединённой строке (modeling_gpt_oss.py:246).
      //
      // На ответ это, как выяснилось, НЕ ВЛИЯЕТ, и сказать это честнее, чем
      // выдать строку за защиту от переполнения. Переполниться экспонента
      // стока может только при stock - max_оценок > 88; но тогда правильные
      // вероятности ключей меньше exp(-88), то есть сами по себе за пределами
      // float. Измерено: при стоке 200 и оценках порядка единицы обе версии
      // дают ровно нули. Строка остаётся потому, что вычитание максимума по
      // ВСЕЙ строке — это инвариант softmax, а не оптимизация, и в double или
      // в ином порядке действий разница была бы видна. Порча это
      // подтверждает: убери её — ни один тест не упадёт.
      float sink_exp = 0.0f;
      if (sink_data != nullptr) {
        if (sink > maximum) {
          maximum = sink;
        }
        // Своим же ядром, одним значением: так сток округляется там же, где
        // оценки, и строка остаётся сравнимой сама с собой.
        exp_shifted(&sink, maximum, &sink_exp, 1);
      }

      exp_shifted(y_row + first, maximum, y_row + first, limit - first);
      // Голова строки зануляется ДО суммирования, и суммирование идёт с нуля,
      // а не со сдвинутого указателя. Это не небрежность: row_sum раскладывает
      // элемент i в накопитель i % kRowParts (ops/row_reduce.h:43), и сдвиг
      // указателя поменял бы раскладку, то есть порядок сложений, то есть
      // последний разряд. А договор с раздельной цепочкой — побитовый.
      // Прибавление точного нуля сумму не меняет, поэтому выходит ровно то же
      // число.
      for (int64_t i = 0; i < first; ++i) {
        y_row[i] = 0.0f;
      }
      // Сток добавляется к сумме ПОСЛЕДНИМ, и это тот же порядок, в котором
      // он стоит у них последним столбцом. Без стока слагаемое равно точному
      // нулю, то есть сумма выходит та же до последнего разряда, и прежние
      // числа не поехали.
      const float inverse =
          static_cast<float>(1.0 / (row_sum(y_row, limit) + sink_exp));
      for (int64_t i = first; i < limit; ++i) {
        y_row[i] *= inverse;
      }
      // Закрытые позиции: раздельная цепочка ставит туда минус бесконечность и
      // получает после экспоненты нуль. Здесь нуль пишется сразу.
      for (int64_t i = limit; i < keys; ++i) {
        y_row[i] = 0.0f;
      }
    }
  });
  return out;
}

Tensor masked_softmax_backward(const Tensor& grad_output, const Tensor& output,
                               float scale, int64_t query_offset,
                               int64_t sink_heads, Tensor* sink_grad,
                               const AttentionReach* reach) {
  const int64_t keys = output.dim(-1);
  const int64_t queries = output.dim(-2);

  Tensor out = Tensor::uninitialized(output.shape());
  if (sink_grad != nullptr) {
    LLM_CHECK_MSG(sink_heads > 0, "градиенту стоков нужно число голов");
    *sink_grad = Tensor::zeros(Shape({sink_heads}));
  }
  if (output.numel() == 0) {  // см. masked_softmax
    return out;
  }
  const int64_t matrices = output.numel() / (queries * keys);
  check_reach(reach, matrices, queries);

  // Частичные суммы по матрицам, по одной на матрицу. Нужны потому, что
  // градиент стока — это редукция ПО матрицам и запросам, а делится работа по
  // матрицам: складывать в общий накопитель значило бы и гонку, и зависимость
  // порядка сложений от числа потоков. Здесь каждый поток пишет только свои
  // клетки, а свёртка идёт отдельным последовательным проходом по возрастанию
  // номера матрицы.
  std::vector<double> sink_parts;
  if (sink_grad != nullptr) {
    sink_parts.assign(static_cast<std::size_t>(matrices), 0.0);
  }

  Tensor grad_holder;
  Tensor output_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* y = dense_data(output, &output_holder);

  float* dx = out.data();

  // По матрицам, а не по строкам — по той же причине, что и в прямом проходе.
  for_rows(matrices, queries * keys, [&](int64_t matrix) {
    double sink_total = 0.0;
    for (int64_t query = 0; query < queries; ++query) {
      const int64_t row = matrix * queries + query;
      const int64_t available = reach_available(reach, matrix, matrices,
                                                queries, query, query_offset);
      const int64_t limit =
          available < keys ? (available > 0 ? available : 0) : keys;
      const float* g_row = g + row * keys;
      const float* y_row = y + row * keys;
      float* dx_row = dx + row * keys;

      const double dot = row_dot(g_row, y_row, limit);
      if (sink_grad != nullptr) {
        // q_sink * (g_sink - dot), где g_sink = 0, а q_sink — единица минус
        // масса строки. Масса считается тем же row_sum, что и в прямом
        // проходе, то есть тем же порядком сложений.
        const double mass = row_sum(y_row, limit);
        sink_total += -(1.0 - mass) * dot;
      }
      for (int64_t i = 0; i < limit; ++i) {
        // Порядок множителей важен: раздельная цепочка сначала считает
        // производную softmax, потом умножает её на масштаб. Другая расстановка
        // скобок дала бы другое последнее округление.
        dx_row[i] = y_row[i] * (g_row[i] - static_cast<float>(dot)) * scale;
      }
      for (int64_t i = limit; i < keys; ++i) {
        dx_row[i] = 0.0f;
      }
    }
    if (sink_grad != nullptr) {
      sink_parts[static_cast<std::size_t>(matrix)] = sink_total;
    }
  });
  if (sink_grad != nullptr) {
    // Свёртка в порядке возрастания номера матрицы — тот же порядок при любом
    // числе потоков. Голова матрицы m равна m % sink_heads: ось матриц это
    // (батч, головы), разбор в заголовке.
    std::vector<double> totals(static_cast<std::size_t>(sink_heads), 0.0);
    for (int64_t matrix = 0; matrix < matrices; ++matrix) {
      totals[static_cast<std::size_t>(matrix % sink_heads)] +=
          sink_parts[static_cast<std::size_t>(matrix)];
    }
    for (int64_t head = 0; head < sink_heads; ++head) {
      sink_grad->data()[head] =
          static_cast<float>(totals[static_cast<std::size_t>(head)]);
    }
  }
  return out;
}

Tensor softmax_backward(const Tensor& grad_output, const Tensor& output) {
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(output, &rows, &width);

  Tensor grad_holder;
  Tensor output_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* y = dense_data(output, &output_holder);

  Tensor out = Tensor::uninitialized(output.shape());
  float* dx = out.data();

  for_rows(rows, width, [&](int64_t row) {
    const float* g_row = g + row * width;
    const float* y_row = y + row * width;
    float* dx_row = dx + row * width;

    // Якобиан softmax плотный, но его действие на вектор сворачивается в одну
    // скалярную поправку: dx_i = y_i * (g_i - sum_j g_j y_j).
    const double dot = row_dot(g_row, y_row, width);
    for (int64_t i = 0; i < width; ++i) {
      dx_row[i] = y_row[i] * (g_row[i] - static_cast<float>(dot));
    }
  });
  return out;
}

Tensor silu(const Tensor& input) {
  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  // Сигмоида считается массивом прямо в результат, а потом домножается на
  // вход. Два прохода по памяти вместо одного — и всё равно втрое быстрее
  // поэлементного std::exp.
  //
  // Границы кусков на результат не влияют: ядро обрабатывает хвост куска тем
  // же кодом, что и середину, через временный буфер. Иначе результат зависел
  // бы от числа потоков, потому что куски режет parallel_range.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    sigmoid_array(x + begin, y + begin, end - begin);
    for (int64_t i = begin; i < end; ++i) {
      y[i] *= x[i];
    }
  });
  return out;
}

namespace {

// Натуральный логарифм положительного числа — свой, без libm.
//
// frexp разбирает представление точно: y = mantissa * 2^exponent, и округления
// в этом нет. Остаётся логарифм мантиссы, приведённой к [1, 2); он берётся
// рядом Гудермана: log(m) = 2 * atanh(t) при t = (m - 1) / (m + 1). На [1, 2)
// получается t из [0, 1/3), где ряд сходится быстро — отброшенный член
// t^15/15 не превышает 5e-9, то есть лежит далеко под точностью float.
double own_log(double y) {
  int exponent = 0;
  double mantissa = std::frexp(y, &exponent);  // [0.5, 1)
  mantissa *= 2.0;
  exponent -= 1;  // теперь мантисса в [1, 2)

  const double t = (mantissa - 1.0) / (mantissa + 1.0);
  const double square = t * t;
  double series = 1.0 / 13.0;
  series = series * square + 1.0 / 11.0;
  series = series * square + 1.0 / 9.0;
  series = series * square + 1.0 / 7.0;
  series = series * square + 1.0 / 5.0;
  series = series * square + 1.0 / 3.0;
  series = series * square + 1.0;
  // Константа выписана с запасом разрядов: в double их двадцать с лишним, и
  // обрезать её значило бы внести ошибку больше, чем у всего ряда.
  const double kLn2 = 0.69314718055994530942;
  return 2.0 * t * series + static_cast<double>(exponent) * kLn2;
}

// log(1 + u) для неотрицательного u, без потери точности при малом u.
//
// Прямое own_log(1.0 + u) годится только пока u сравнимо с единицей. При
// малом u сложение съедает его относительную точность: шаг double около
// единицы равен 2.2e-16, и при u порядка 1e-13 от самого u остаётся три
// значащие цифры. Это не теоретическое опасение — первая версия так и была
// написана, и замер показал относительное расхождение 1.2e-3 при x = -30,
// причём виновата оказалась не экспонента (она точна до 3e-8), а именно это
// сложение.
//
// Поэтому при малом u берётся ряд: log(1 + u) = u * (1 - u/2 + u^2/3 - ...).
// Отброшенный член даёт относительную ошибку порядка u^3/4, то есть при
// границе 1e-4 не более 2.5e-13.
double own_log1p(double u) {
  if (u < 1e-4) {
    return u * (1.0 - u * (1.0 / 2.0 - u * (1.0 / 3.0)));
  }
  return own_log(1.0 + u);
}

// Граница, за которой softplus совпадает со своей асимптотой в пределах float.
// При x = 30 поправка log(1 + exp(-x)) не превышает 1e-13, а шаг float около
// тридцати — порядка 2e-6, то есть поправка теряется при округлении.
const float kSoftplusLinear = 30.0f;

}  // namespace

Tensor exp_own(const Tensor& input) {
  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();
  // Границы кусков на результат не влияют: ядро обрабатывает хвост куска тем
  // же кодом, что и середину.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    exp_array(x + begin, y + begin, end - begin);
  });
  return out;
}

Tensor exp_own_backward(const Tensor& grad_output, const Tensor& output) {
  Tensor grad_holder;
  Tensor output_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* y = dense_data(output, &output_holder);
  Tensor out = Tensor::uninitialized(output.shape());
  float* dx = out.data();
  parallel_range(output.numel(), kElementGrain,
                 [&](int64_t begin, int64_t end) {
                   for (int64_t i = begin; i < end; ++i) {
                     dx[i] = g[i] * y[i];
                   }
                 });
  return out;
}

Tensor softplus(const Tensor& input) {
  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const float value = x[i];
      if (value > kSoftplusLinear) {
        y[i] = value;
      } else {
        // Нижней границы нет и не нужно: при малом u ряд в own_log1p сам
        // переходит в u, то есть в exp(x), и делает это без разрыва.
        const double u = static_cast<double>(exp_scalar(value));
        y[i] = static_cast<float>(own_log1p(u));
      }
    }
  });
  return out;
}

Tensor softplus_backward(const Tensor& grad_output, const Tensor& input) {
  Tensor grad_holder;
  Tensor input_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* dx = out.data();
  // Производная softplus — сигмоида. Пишется прямо в результат, он всё равно
  // будет перезаписан следующей строкой; тот же приём, что у silu рядом.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    sigmoid_array(x + begin, dx + begin, end - begin);
    for (int64_t i = begin; i < end; ++i) {
      dx[i] *= g[i];
    }
  });
  return out;
}

Tensor l2_normalize(const Tensor& input, float eps) {
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(input, &rows, &width);
  LLM_CHECK_MSG(eps > 0.0f, "eps нормировки по L2 " << eps
                                                    << " должен быть "
                                                       "положительным: при "
                                                       "нуле нулевая строка "
                                                       "даёт бесконечность");

  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  for_rows(rows, width, [&](int64_t row) {
    const float* x_row = x + row * width;
    float* y_row = y + row * width;
    // Сумма квадратов, а не их среднее: шириной здесь не делят. Порядок задан
    // обходом и от числа потоков не зависит — строка целиком достаётся одному.
    double sum = 0.0;
    for (int64_t i = 0; i < width; ++i) {
      sum += static_cast<double>(x_row[i]) * static_cast<double>(x_row[i]);
    }
    const float scale =
        static_cast<float>(1.0 / std::sqrt(sum + static_cast<double>(eps)));
    for (int64_t i = 0; i < width; ++i) {
      y_row[i] = x_row[i] * scale;
    }
  });
  return out;
}

Tensor l2_normalize_backward(const Tensor& grad_output, const Tensor& input,
                             float eps) {
  int64_t rows = 0;
  int64_t width = 0;
  row_layout(input, &rows, &width);

  Tensor grad_holder;
  Tensor input_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* dx = out.data();

  for_rows(rows, width, [&](int64_t row) {
    const float* x_row = x + row * width;
    const float* g_row = g + row * width;
    float* dx_row = dx + row * width;

    double sum = 0.0;
    double dot = 0.0;
    for (int64_t i = 0; i < width; ++i) {
      sum += static_cast<double>(x_row[i]) * static_cast<double>(x_row[i]);
      dot += static_cast<double>(g_row[i]) * static_cast<double>(x_row[i]);
    }
    const double norm = std::sqrt(sum + static_cast<double>(eps));
    const double inverse = 1.0 / norm;
    // y = x / s, значит dx_i = g_i / s - x_i * (sum_j g_j x_j) / s^3. Второе
    // слагаемое — через общий для строки множитель, как и у RMSNorm.
    const double correction = dot * inverse * inverse * inverse;
    for (int64_t i = 0; i < width; ++i) {
      dx_row[i] =
          static_cast<float>(static_cast<double>(g_row[i]) * inverse -
                             static_cast<double>(x_row[i]) * correction);
    }
  });
  return out;
}

Tensor sigmoid(const Tensor& input) {
  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  // Границы кусков на результат не влияют: ядро обрабатывает хвост куска тем
  // же кодом, что и середину. Иначе результат зависел бы от числа потоков —
  // куски режет parallel_range.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    sigmoid_array(x + begin, y + begin, end - begin);
  });
  return out;
}

Tensor sigmoid_backward(const Tensor& grad_output, const Tensor& input) {
  Tensor grad_holder;
  Tensor input_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* dx = out.data();
  // Сигмоида пишется прямо в результат: он всё равно будет перезаписан
  // следующей строкой. Тот же приём, что и в silu_backward рядом.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    sigmoid_array(x + begin, dx + begin, end - begin);
    for (int64_t i = begin; i < end; ++i) {
      const float s = dx[i];
      dx[i] = g[i] * s * (1.0f - s);
    }
  });
  return out;
}

Tensor silu_backward(const Tensor& grad_output, const Tensor& input) {
  Tensor grad_holder;
  Tensor input_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* dx = out.data();
  // Сигмоида пишется во временное место — в сам результат: он всё равно будет
  // перезаписан следующей строкой.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    sigmoid_array(x + begin, dx + begin, end - begin);
    for (int64_t i = begin; i < end; ++i) {
      const float s = dx[i];
      // d/dx [x * s(x)] = s + x * s * (1 - s)
      dx[i] = g[i] * (s + x[i] * s * (1.0f - s));
    }
  });
  return out;
}

Tensor gelu(const Tensor& input) {
  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();
  // Тангенс — свой (tanh_array), а не std::tanh из libm: libm у двух машин
  // вправе разойтись в последнем разряде, и GELU был единственным местом на
  // пути модели, где это так. Границы кусков на результат не влияют:
  // тангенс поэлементный, хвост куска считается тем же кодом, что и середина.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const float value = x[i];
      y[i] = kGeluCoefficient * (value + kGeluCubic * value * value * value);
    }
    tanh_array(y + begin, y + begin, end - begin);
    for (int64_t i = begin; i < end; ++i) {
      y[i] = 0.5f * x[i] * (1.0f + y[i]);
    }
  });
  return out;
}

namespace {

const double kLn2 = 0.69314718055994530942;
const double kSqrtPi = 1.77245385090551602730;

// exp(-a) для a >= 0 в double только сложением, умножением и делением, плюс
// ldexp (точный сдвиг порядка): приведение a = k ln2 + r, ряд Тейлора для
// e^-r при |r| <= ln2/2 (шестнадцати членов хватает с запасом до последнего
// разряда double). libm нет — результат не зависит от машины.
double exp_negative(double a) {
  if (a > 700.0) {
    return 0.0;
  }
  const double k = std::floor(a / kLn2 + 0.5);
  const double r = a - k * kLn2;
  double term = 1.0;
  double sum = 1.0;
  for (int n = 1; n <= 16; ++n) {
    term *= -r / n;
    sum += term;
  }
  return std::ldexp(sum, -static_cast<int>(k));
}

}  // namespace

double erfc_exact(double x) {
  if (x < 0.0) {
    return 2.0 - erfc_exact(-x);
  }
  if (x <= 2.0) {
    // Ряд Маклорена erf(x) = 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1)).
    // Знакопеременный: наибольший член при x = 2 порядка 3, то есть
    // абсолютная ошибка около 1e-15 — и это при erfc >= 4.6e-3, то есть
    // относительная не хуже 1e-12.
    const double square = x * x;
    double power = 1.0;  // (-1)^n x^(2n) / n!
    double sum = 0.0;
    for (int n = 0; n < 90; ++n) {
      sum += power / (2 * n + 1);
      power *= -square / (n + 1);
    }
    return 1.0 - 2.0 / kSqrtPi * x * sum;
  }
  // Непрерывная дробь erfc(x) = e^-x^2 / sqrt(pi) / (x + (1/2)/(x + (2/2)/(x +
  // (3/2)/(x + ...))))): при x > 3 сходится быстро, фиксированная глубина.
  double fraction = x;
  for (int k = 300; k >= 1; --k) {
    fraction = x + (0.5 * k) / fraction;
  }
  return exp_negative(x * x) / (kSqrtPi * fraction);
}

double erf_exact(double x) {
  return x < 0.0 ? erfc_exact(-x) - 1.0 : 1.0 - erfc_exact(x);
}

Tensor gelu_exact(const Tensor& input) {
  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();
  // Ф(x) = erfc(-x / sqrt(2)) / 2: через erfc, а не 1 + erf — при больших
  // отрицательных x вторая форма вычитает почти равные числа.
  const double inverse_sqrt2 = 0.70710678118654752440;
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const double value = x[i];
      y[i] =
          static_cast<float>(0.5 * value * erfc_exact(-value * inverse_sqrt2));
    }
  });
  return out;
}

Tensor gelu_exact_backward(const Tensor& grad_output, const Tensor& input) {
  Tensor grad_holder;
  Tensor input_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* dx = out.data();
  const double inverse_sqrt2 = 0.70710678118654752440;
  const double inverse_sqrt_2pi = 0.39894228040143267794;
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const double value = x[i];
      // d/dx [x Ф(x)] = Ф(x) + x phi(x).
      const double cdf = 0.5 * erfc_exact(-value * inverse_sqrt2);
      const double density =
          inverse_sqrt_2pi * exp_negative(0.5 * value * value);
      dx[i] = static_cast<float>(g[i] * (cdf + value * density));
    }
  });
  return out;
}

Tensor softcap(const Tensor& input, float scale, float cap) {
  LLM_CHECK_MSG(cap > 0.0f, "предел логитов должен быть положительным");
  Tensor holder;
  const float* x = dense_data(input, &holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* y = out.data();

  // Границы кусков на результат не влияют: тангенс поэлементный, и хвост куска
  // считается тем же кодом, что и середина. Иначе результат зависел бы от
  // числа потоков.
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      // Деление, а не умножение на обратное: у них деление
      // (modeling_gemma2.py:196), а обратное к 50 в float неточно, и
      // расхождение пошло бы в тангенс.
      y[i] = x[i] * scale / cap;
    }
    tanh_array(y + begin, y + begin, end - begin);
    for (int64_t i = begin; i < end; ++i) {
      y[i] *= cap;
    }
  });
  return out;
}

Tensor softcap_backward(const Tensor& grad_output, const Tensor& output,
                        float scale, float cap) {
  LLM_CHECK_MSG(cap > 0.0f, "предел логитов должен быть положительным");
  Tensor grad_holder;
  Tensor output_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* y = dense_data(output, &output_holder);
  Tensor out = Tensor::uninitialized(output.shape());
  float* dx = out.data();
  parallel_range(output.numel(), kElementGrain,
                 [&](int64_t begin, int64_t end) {
                   for (int64_t i = begin; i < end; ++i) {
                     const float t = y[i] / cap;
                     dx[i] = g[i] * (1.0f - t * t) * scale;
                   }
                 });
  return out;
}

Tensor gelu_backward(const Tensor& grad_output, const Tensor& input) {
  Tensor grad_holder;
  Tensor input_holder;
  const float* g = dense_data(grad_output, &grad_holder);
  const float* x = dense_data(input, &input_holder);
  Tensor out = Tensor::uninitialized(input.shape());
  float* dx = out.data();
  parallel_range(input.numel(), kElementGrain, [&](int64_t begin, int64_t end) {
    // Тангенс аргумента пишется во временное место — в сам результат: он всё
    // равно будет перезаписан следующим проходом (тот же приём, что в
    // silu_backward).
    for (int64_t i = begin; i < end; ++i) {
      const float value = x[i];
      dx[i] = kGeluCoefficient * (value + kGeluCubic * value * value * value);
    }
    tanh_array(dx + begin, dx + begin, end - begin);
    for (int64_t i = begin; i < end; ++i) {
      const float value = x[i];
      const float tanh_inner = dx[i];
      const float inner_derivative =
          kGeluCoefficient * (1.0f + 3.0f * kGeluCubic * value * value);
      dx[i] = g[i] * (0.5f * (1.0f + tanh_inner) +
                      0.5f * value * (1.0f - tanh_inner * tanh_inner) *
                          inner_derivative);
    }
  });
  return out;
}

float attention_entropy(const Tensor& weights, int64_t query_offset) {
  LLM_CHECK_MSG(weights.rank() >= 2, "матрице внимания нужны две оси");
  const int64_t keys = weights.dim(-1);
  const int64_t queries = weights.dim(-2);
  if (queries == 0 || keys == 0) {
    return 0.0f;
  }
  const int64_t matrices = weights.numel() / (queries * keys);

  Tensor holder;
  const float* data = dense_data(weights, &holder);

  double total = 0.0;
  int64_t counted = 0;
  for (int64_t matrix = 0; matrix < matrices; ++matrix) {
    for (int64_t query = 0; query < queries; ++query) {
      // Сколько ключей доступно этому запросу: он видит себя и всё прошлое.
      const int64_t available = query + query_offset + 1;
      const int64_t limit = available < keys ? available : keys;
      // Проверяется limit, а не available, и это не то же самое. Нормировка
      // ниже делит на log(limit), и при limit == 1 это делённый на нуль нуль,
      // то есть NaN во всей метрике. Условие на available закрывало бы это
      // лишь пока число ключей согласовано со смещением запроса — сейчас оно
      // согласовано, но полагаться на согласованность вызывающего здесь не на
      // что, а NaN в диагностике обнаруживается долго.
      if (limit < 2) {
        // Единственный доступный ключ — энтропия ноль по построению, и делить
        // было бы не на что.
        continue;
      }
      const float* row = data + (matrix * queries + query) * keys;
      double entropy = 0.0;
      for (int64_t key = 0; key < limit; ++key) {
        if (row[key] > 0.0f) {
          entropy -= static_cast<double>(row[key]) * std::log(row[key]);
        }
      }
      total += entropy / std::log(static_cast<double>(limit));
      ++counted;
    }
  }
  return counted == 0 ? 0.0f : static_cast<float>(total / counted);
}

float positive_fraction(const Tensor& input) {
  if (input.numel() == 0) {
    return 0.0f;
  }
  Tensor holder;
  const float* data = dense_data(input, &holder);
  int64_t positive = 0;
  for (int64_t i = 0; i < input.numel(); ++i) {
    if (data[i] > 0.0f) {
      ++positive;
    }
  }
  return static_cast<float>(static_cast<double>(positive) /
                            static_cast<double>(input.numel()));
}

float root_mean_square(const Tensor& input) {
  if (input.numel() == 0) {
    return 0.0f;
  }
  Tensor holder;
  const float* data = dense_data(input, &holder);
  const double total = row_sum_squares(data, input.numel());
  return static_cast<float>(
      std::sqrt(total / static_cast<double>(input.numel())));
}

namespace {

// Позиция (query, key) видна, если ключ не из будущего относительно запроса.
}  // namespace

Tensor causal_mask(const Tensor& scores, int64_t query_offset, int64_t window) {
  LLM_CHECK_MSG(scores.rank() >= 2, "маске нужны оси запросов и ключей");
  const int64_t keys = scores.dim(-1);
  const int64_t queries = scores.dim(-2);

  Tensor out = Tensor::uninitialized(scores.shape());
  if (scores.numel() == 0) {  // см. masked_softmax
    return out;
  }
  const int64_t matrices = scores.numel() / (queries * keys);

  Tensor holder;
  const float* input = dense_data(scores, &holder);
  float* output = out.data();

  const float blocked = -std::numeric_limits<float>::infinity();
  for_rows(matrices * queries, keys, [&](int64_t row) {
    const int64_t query = row % queries;
    const int64_t base = row * keys;
    for (int64_t key = 0; key < keys; ++key) {
      output[base + key] = is_visible(query, key, query_offset, window)
                               ? input[base + key]
                               : blocked;
    }
  });
  return out;
}

Tensor causal_mask_backward(const Tensor& grad_output, int64_t query_offset,
                            int64_t window) {
  const int64_t keys = grad_output.dim(-1);
  const int64_t queries = grad_output.dim(-2);

  Tensor out = Tensor::uninitialized(grad_output.shape());
  if (grad_output.numel() == 0) {  // см. masked_softmax
    return out;
  }
  const int64_t matrices = grad_output.numel() / (queries * keys);

  Tensor holder;
  const float* input = dense_data(grad_output, &holder);
  float* output = out.data();

  // Закрытые позиции на результат не влияли, значит их градиент — нуль.
  // Формально softmax и так обнулил бы его, но явный нуль надёжнее: он не
  // зависит от того, что стоит следующей операцией.
  for_rows(matrices * queries, keys, [&](int64_t row) {
    const int64_t query = row % queries;
    const int64_t base = row * keys;
    for (int64_t key = 0; key < keys; ++key) {
      output[base + key] = is_visible(query, key, query_offset, window)
                               ? input[base + key]
                               : 0.0f;
    }
  });
  return out;
}

}  // namespace ops
}  // namespace llm
