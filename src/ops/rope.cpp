#include "ops/rope.h"

#include <cmath>
#include <vector>

#include "core/check.h"
#include "ops/parallel.h"

namespace llm {
namespace ops {
namespace {

Tensor apply_rotation(const Tensor& input, int64_t position_offset, float theta,
                      int64_t rotary_dim, bool inverse,
                      Span<const double> frequencies, float magnitude,
                      const std::vector<int64_t>* positions = nullptr,
                      const std::vector<int64_t>* table = nullptr) {
  LLM_CHECK_MSG(input.rank() >= 2, "RoPE нужны оси позиции и координаты");
  const int64_t head_dim = input.dim(-1);
  const int64_t sequence = input.dim(-2);
  LLM_CHECK_MSG(head_dim % 2 == 0,
                "размерность головы " << head_dim << " должна быть чётной");

  // Ноль означает «вся голова»; смысл сигнального значения описан в rope.h.
  const int64_t rotated = rotary_dim == 0 ? head_dim : rotary_dim;
  // Ноль допустим, и это не послабление: при голове больше нуля он недостижим
  // — rotary_dim == 0 превращается в head_dim. Достижим он ровно у пустого
  // тензора формы (..., 0), где голова сама нулевая, а такой тензор здесь
  // законный вход. Запрет нуля отвергал бы его, и на этом уже ловились:
  // проверка пустого тензора ниже появилась после такого случая.
  LLM_CHECK_MSG(
      rotated >= 0 && rotated <= head_dim,
      "поворачиваемых координат " << rotated << " при голове " << head_dim);
  LLM_CHECK_MSG(rotated % 2 == 0, "поворачиваемых координат "
                                      << rotated
                                      << " должно быть чётное число: поворот "
                                         "идёт парами");

  const Tensor dense = input.contiguous();
  const float* source = dense.data();
  Tensor out = Tensor::uninitialized(input.shape());
  float* result = out.data();

  // Пустой тензор — не ошибка, но и работы с ним нет. Проверка стоит до
  // подсчёта блоков, потому что делится там на sequence * head_dim, а пустым
  // тензор бывает как раз тогда, когда один из множителей нулевой: у формы
  // (3, 0) чётность головы соблюдена, и деление уходило в ноль — не в отказ с
  // сообщением, а в SIGFPE.
  if (input.numel() == 0) {
    return out;
  }
  const int64_t pairs = rotated / 2;
  const int64_t blocks = input.numel() / (sequence * head_dim);
  LLM_CHECK_MSG(positions == nullptr ||
                    static_cast<int64_t>(positions->size()) == sequence,
                "позиций " << (positions != nullptr ? positions->size() : 0)
                           << " при " << sequence << " строках");
  LLM_CHECK_MSG(table == nullptr ||
                    static_cast<int64_t>(table->size()) == sequence * pairs,
                "в таблице позиций " << (table != nullptr ? table->size() : 0)
                                     << " значений, а строк " << sequence
                                     << " при " << pairs << " парах");
  LLM_CHECK_MSG(frequencies.empty() ||
                    frequencies.size() == static_cast<std::size_t>(pairs),
                "в таблице частот " << frequencies.size()
                                    << " значений, а пар координат " << pairs);

  // Синусы и косинусы считаются один раз на (позицию, пару), а не на каждый
  // элемент.
  //
  // Это не микрооптимизация. Углы зависят только от позиции в
  // последовательности и номера пары координат, а блоков — batch * heads, то
  // есть шестьдесят четыре у пресета nano. Без таблицы pow, cos и sin
  // вызывались шестьдесят четыре раза на один и тот же угол; pow вообще
  // вызывался на каждый элемент, хотя частота зависит лишь от номера пары.
  std::vector<float> cosines(static_cast<std::size_t>(sequence * pairs));
  std::vector<float> sines(cosines.size());
  for (int64_t pair = 0; pair < pairs; ++pair) {
    // Знаменатель — число поворачиваемых координат, а не размерность головы.
    // Разбор того, почему это не одно и то же, стоит в rope.h; при полном
    // повороте rotated равен head_dim, и выражение совпадает с прежним
    // побитово.
    //
    // Готовая таблица — это растяжение позиций: частоты там те же по смыслу,
    // но посчитаны не из одного theta. Выражение ниже оставлено на месте, а не
    // заменено вызовом rope_frequencies для всех случаев, ровно затем, чтобы
    // путь без растяжения остался побитово прежним: он и есть у всех обученных
    // до сих пор моделей.
    double frequency = 0.0;
    if (frequencies.empty()) {
      const double exponent =
          -2.0 * static_cast<double>(pair) / static_cast<double>(rotated);
      frequency = std::pow(static_cast<double>(theta), exponent);
    } else {
      frequency = frequencies[static_cast<std::size_t>(pair)];
    }
    for (int64_t step = 0; step < sequence; ++step) {
      // Свои позиции строк (двойное чанковое внимание) или подряд от сдвига.
      // У M-RoPE позиция своя у каждой ПАРЫ координат (ось T, H или W),
      // поэтому таблица важнее списка строк.
      int64_t position = step + position_offset;
      if (table != nullptr) {
        position = (*table)[static_cast<std::size_t>(step * pairs + pair)];
      } else if (positions != nullptr) {
        position = (*positions)[static_cast<std::size_t>(step)];
      }
      const double angle = static_cast<double>(position) * frequency;
      const std::size_t index = static_cast<std::size_t>(step * pairs + pair);
      // Множитель сворачивается в косинус с синусом — так же, как у них
      // (modeling_rope_utils.py: cos = emb.cos() * attention_scaling). При
      // единице умножение ничего не меняет даже в младших разрядах: умножение
      // float на 1.0f точно.
      cosines[index] = static_cast<float>(std::cos(angle)) * magnitude;
      sines[index] =
          static_cast<float>(inverse ? -std::sin(angle) : std::sin(angle)) *
          magnitude;
    }
  }

  // Блоки независимы, и каждый из них — batch * heads штук; это и делит работу.
  for_rows(blocks, sequence * head_dim, [&](int64_t block) {
    for (int64_t step = 0; step < sequence; ++step) {
      const int64_t base = (block * sequence + step) * head_dim;
      const float* cosine_row = cosines.data() + step * pairs;
      const float* sine_row = sines.data() + step * pairs;
      for (int64_t pair = 0; pair < pairs; ++pair) {
        const float cosine = cosine_row[pair];
        const float sine = sine_row[pair];
        const float even = source[base + 2 * pair];
        const float odd = source[base + 2 * pair + 1];
        result[base + 2 * pair] = even * cosine - odd * sine;
        result[base + 2 * pair + 1] = even * sine + odd * cosine;
      }
      // Непровёрнутый хвост копируется, и это обязательно, а не на всякий
      // случай: out создан через uninitialized, и до появления частичного
      // поворота это было безопасно ровно потому, что записывались ВСЕ пары.
      // Оставить хвост незаписанным значило бы отдать наружу мусор из
      // неинициализированной памяти — а он не падает, он меняет результат.
      for (int64_t i = rotated; i < head_dim; ++i) {
        result[base + i] = source[base + i];
      }
    }
  });
  return out;
}

}  // namespace

namespace {

// Частоты без растяжения — то же выражение, что в ядре.
double plain_frequency(float theta, int64_t rotated, int64_t pair) {
  const double exponent =
      -2.0 * static_cast<double>(pair) / static_cast<double>(rotated);
  return std::pow(static_cast<double>(theta), exponent);
}

// YaRN: номер пары, у которой длина волны даёт ровно rotations оборотов на
// обученном окне. Обратная формула из их кода (modeling_rope_utils.py:412-415).
double correction_dim(double rotations, int64_t rotated, double base,
                      double original_max_position) {
  const double two_pi = 6.283185307179586476925286766559;
  return static_cast<double>(rotated) *
         std::log(original_max_position / (rotations * two_pi)) /
         (2.0 * std::log(base));
}

}  // namespace

std::vector<double> rope_frequencies(float theta, int64_t rotated,
                                     const RopeStretch& stretch) {
  LLM_CHECK_MSG(rotated > 0 && rotated % 2 == 0, "поворачиваемых координат "
                                                     << rotated
                                                     << " должно быть чётное "
                                                        "положительное число");
  const int64_t pairs = rotated / 2;
  std::vector<double> out(static_cast<std::size_t>(pairs), 0.0);

  if (stretch.kind == RopeScaling::kNone) {
    for (int64_t pair = 0; pair < pairs; ++pair) {
      out[static_cast<std::size_t>(pair)] =
          plain_frequency(theta, rotated, pair);
    }
    return out;
  }

  if (stretch.kind == RopeScaling::kFactors) {
    LLM_CHECK_MSG(static_cast<int64_t>(stretch.divisors.size()) == pairs,
                  "делителей частоты " << stretch.divisors.size()
                                       << ", а пар координат " << pairs);
    for (int64_t pair = 0; pair < pairs; ++pair) {
      const double divisor = stretch.divisors[static_cast<std::size_t>(pair)];
      LLM_CHECK_MSG(std::isfinite(divisor) && divisor > 0.0,
                    "делитель частоты пары " << pair << " равен " << divisor);
      out[static_cast<std::size_t>(pair)] =
          plain_frequency(theta, rotated, pair) / divisor;
    }
    return out;
  }

  LLM_CHECK_MSG(stretch.factor > 0.0f, "множитель растяжения "
                                           << stretch.factor
                                           << " должен быть положительным");
  const double factor = static_cast<double>(stretch.factor);

  if (stretch.kind == RopeScaling::kLinear) {
    // Все частоты делятся на factor, без исключений (:187-189).
    for (int64_t pair = 0; pair < pairs; ++pair) {
      out[static_cast<std::size_t>(pair)] =
          plain_frequency(theta, rotated, pair) / factor;
    }
    return out;
  }

  LLM_CHECK_MSG(stretch.original_max_position > 0,
                "обученное окно " << stretch.original_max_position
                                  << " должно быть положительным: от него "
                                     "зависит вся лестница частот");
  const double original = static_cast<double>(stretch.original_max_position);

  if (stretch.kind == RopeScaling::kYarn) {
    // Нули раскрываются их значениями по умолчанию (:407-409).
    const double beta_fast = stretch.beta_fast != 0.0f
                                 ? static_cast<double>(stretch.beta_fast)
                                 : 32.0;
    const double beta_slow = stretch.beta_slow != 0.0f
                                 ? static_cast<double>(stretch.beta_slow)
                                 : 1.0;
    const double base = static_cast<double>(theta);

    // Границы перехода. Порядок аргументов именно такой: beta_fast даёт НИЖНЮЮ
    // границу, потому что больше оборотов — меньше номер пары.
    double low = std::floor(correction_dim(beta_fast, rotated, base, original));
    double high = std::ceil(correction_dim(beta_slow, rotated, base, original));
    low = low > 0.0 ? low : 0.0;
    // Верхняя граница обрезается по rotated - 1, а НЕ по числу пар, и это их
    // выбор (:422, min(high, dim - 1)). Выглядит как путаница между номером
    // координаты и номером пары, но воспроизводится то, что написано: иначе
    // наклон перехода вышел бы другим.
    const double limit = static_cast<double>(rotated - 1);
    high = high < limit ? high : limit;
    // Знаменатель нуль у них предотвращён сдвигом верхней границы (:429-431).
    if (low == high) {
      high += 0.001;
    }

    for (int64_t pair = 0; pair < pairs; ++pair) {
      const double extrapolation = plain_frequency(theta, rotated, pair);
      const double interpolation = extrapolation / factor;
      // Пандус считается по номеру ПАРЫ, хотя границы — в единицах
      // координаты; так в их коде (linear_ramp_factor(low, high, dim // 2)).
      const double ramp = (static_cast<double>(pair) - low) / (high - low);
      const double clamped = ramp < 0.0 ? 0.0 : (ramp > 1.0 ? 1.0 : ramp);
      // 1 - ramp — доля ЭКСТРАПОЛЯЦИИ: у быстрых пар (малый номер) она равна
      // единице, то есть частота остаётся прежней.
      const double share = 1.0 - clamped;
      out[static_cast<std::size_t>(pair)] =
          interpolation * (1.0 - share) + extrapolation * share;
    }
    return out;
  }

  LLM_CHECK(stretch.kind == RopeScaling::kLlama3);
  LLM_CHECK_MSG(
      stretch.low_freq_factor > 0.0f && stretch.high_freq_factor > 0.0f,
      "границы low_freq_factor "
          << stretch.low_freq_factor << " и high_freq_factor "
          << stretch.high_freq_factor << " должны быть положительными");
  LLM_CHECK_MSG(stretch.high_freq_factor != stretch.low_freq_factor,
                "границы low_freq_factor и high_freq_factor совпадают ("
                    << stretch.low_freq_factor
                    << "): переход между ними делил бы на нуль");
  {
    // Переход считается по ДЛИНЕ ВОЛНЫ пары, а не по её номеру (:667-679).
    const double low_factor = static_cast<double>(stretch.low_freq_factor);
    const double high_factor = static_cast<double>(stretch.high_freq_factor);
    const double low_wavelength = original / low_factor;
    const double high_wavelength = original / high_factor;
    const double two_pi = 6.283185307179586476925286766559;

    for (int64_t pair = 0; pair < pairs; ++pair) {
      const double frequency = plain_frequency(theta, rotated, pair);
      const double wavelength = two_pi / frequency;
      double result = frequency;
      if (wavelength > low_wavelength) {
        // Медленные пары: делятся на factor целиком.
        result = frequency / factor;
      } else if (wavelength >= high_wavelength) {
        // Середина: плавный переход. Умышленно повторяется их порядок —
        // сглаживание считается от УЖЕ поделённой частоты только в одном
        // слагаемом, и переписать это «понятнее» значило бы посчитать другое.
        const double smooth =
            (original / wavelength - low_factor) / (high_factor - low_factor);
        result = (1.0 - smooth) * frequency / factor + smooth * frequency;
      }
      // Быстрые пары (wavelength < high_wavelength) остаются как были.
      out[static_cast<std::size_t>(pair)] = result;
    }
  }
  return out;
}

float rope_magnitude(const RopeStretch& stretch) {
  if (stretch.kind != RopeScaling::kYarn) {
    return 1.0f;
  }
  if (stretch.attention_factor != 0.0f) {
    return stretch.attention_factor;
  }
  // Формула из статьи, как у них: 0.1 * log(factor) + 1, и единица при
  // factor <= 1 (modeling_rope_utils.py:346-350). Поля mscale и mscale_all_dim
  // здесь не участвуют — они есть только у DeepSeek, и чтение их отвергает.
  const double factor = static_cast<double>(stretch.factor);
  if (factor <= 1.0) {
    return 1.0f;
  }
  return static_cast<float>(0.1 * std::log(factor) + 1.0);
}

Tensor rope(const Tensor& input, int64_t position_offset, float theta,
            int64_t rotary_dim, Span<const double> frequencies,
            float magnitude) {
  return apply_rotation(input, position_offset, theta, rotary_dim, false,
                        frequencies, magnitude);
}

Tensor rope_backward(const Tensor& grad_output, int64_t position_offset,
                     float theta, int64_t rotary_dim,
                     Span<const double> frequencies, float magnitude) {
  return apply_rotation(grad_output, position_offset, theta, rotary_dim, true,
                        frequencies, magnitude);
}

Tensor rope_at(const Tensor& input, const std::vector<int64_t>& positions,
               float theta, int64_t rotary_dim, Span<const double> frequencies,
               float magnitude) {
  return apply_rotation(input, 0, theta, rotary_dim, false, frequencies,
                        magnitude, &positions);
}

Tensor rope_backward_at(const Tensor& grad_output,
                        const std::vector<int64_t>& positions, float theta,
                        int64_t rotary_dim, Span<const double> frequencies,
                        float magnitude) {
  return apply_rotation(grad_output, 0, theta, rotary_dim, true, frequencies,
                        magnitude, &positions);
}

Tensor rope_table(const Tensor& input, const std::vector<int64_t>& table,
                  float theta, int64_t rotary_dim,
                  Span<const double> frequencies, float magnitude) {
  return apply_rotation(input, 0, theta, rotary_dim, false, frequencies,
                        magnitude, nullptr, &table);
}

Tensor rope_backward_table(const Tensor& grad_output,
                           const std::vector<int64_t>& table, float theta,
                           int64_t rotary_dim, Span<const double> frequencies,
                           float magnitude) {
  return apply_rotation(grad_output, 0, theta, rotary_dim, true, frequencies,
                        magnitude, nullptr, &table);
}

std::vector<int> mrope_pair_axes(const std::vector<int64_t>& section,
                                 bool interleaved, int64_t pairs) {
  LLM_CHECK_MSG(section.size() == 3,
                "mrope_section из " << section.size() << " чисел, нужно три");
  int64_t total = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    LLM_CHECK_MSG(section[i] >= 0, "mrope_section[" << i << "] отрицательно");
    total += section[i];
  }
  LLM_CHECK_MSG(total == pairs, "сумма mrope_section " << total
                                                       << " не равна числу пар "
                                                       << pairs);
  std::vector<int> axes(static_cast<std::size_t>(pairs), 0);
  for (int64_t pair = 0; pair < pairs; ++pair) {
    int axis = 0;
    if (interleaved) {
      // modeling_qwen3_vl.py: сначала всё на оси T, затем оси H и W
      // перезаписывают пары 1, 4, 7, ... (до 3 * section[1]) и 2, 5, 8, ...
      // (до 3 * section[2]).
      if (pair % 3 == 1 && pair < 3 * section[1]) {
        axis = 1;
      } else if (pair % 3 == 2 && pair < 3 * section[2]) {
        axis = 2;
      }
    } else {
      // modeling_qwen2_vl.py: freq.split(mrope_section) и ось i % 3 у куска i,
      // то есть три подряд идущих куска T, H, W.
      axis = pair < section[0] ? 0 : (pair < section[0] + section[1] ? 1 : 2);
    }
    axes[static_cast<std::size_t>(pair)] = axis;
  }
  return axes;
}

std::vector<int64_t> mrope_table(
    const std::vector<int64_t> (&axis_positions)[3],
    const std::vector<int>& pair_axes) {
  const std::size_t rows = axis_positions[0].size();
  LLM_CHECK_MSG(
      axis_positions[1].size() == rows && axis_positions[2].size() == rows,
      "позиции трёх осей разной длины");
  const std::size_t pairs = pair_axes.size();
  std::vector<int64_t> table(rows * pairs);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t pair = 0; pair < pairs; ++pair) {
      table[row * pairs + pair] =
          axis_positions[static_cast<std::size_t>(pair_axes[pair])][row];
    }
  }
  return table;
}

}  // namespace ops
}  // namespace llm
