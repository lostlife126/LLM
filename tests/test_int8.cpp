// Хранение весов в восьми разрядах с масштабом на блок.
//
// Проверять здесь надо две разные вещи, и путать их нельзя.
//
// Первое — САМО КВАНТОВАНИЕ: попадание наибольшего значения на край сетки,
// величина ошибки восстановления, поведение неполного блока и нулевого блока,
// раскладка транспонированного хранилища. Это свойства, которые можно
// посчитать точно, и они проверяются точно.
//
// Второе — АРИФМЕТИКА целочисленного умножения. Здесь главное не близость к
// обычному matmul (она как раз приблизительная и названа числом), а то, что
// внутренняя сумма ТОЧНА: от неё и берётся побитовая воспроизводимость, на
// которой стоит весь проект. Поэтому сравнение с эталоном идёт на равенство,
// а сравнение с float-умножением — по величине ошибки.

#include <cmath>
#include <cstdint>
#include <vector>

#include "autograd/node.h"
#include "core/int8.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "ops/int8_dot.h"
#include "ops/matmul.h"
#include "testing.h"

namespace {

using llm::testing::random_tensor;
using llm::testing::WidthGuard;

// Квантование и восстановление одной строки; возвращает восстановленное.
std::vector<float> round_trip(const std::vector<float>& source) {
  const int64_t count = static_cast<int64_t>(source.size());
  std::vector<int8_t> values(static_cast<std::size_t>(count), 0);
  std::vector<float> scales(static_cast<std::size_t>(llm::quant_blocks(count)),
                            0.0f);
  llm::quantize_row_int8(source.data(), count, values.data(), scales.data());
  std::vector<float> restored(static_cast<std::size_t>(count), 0.0f);
  llm::dequantize_row_int8(values.data(), scales.data(), count,
                           restored.data());
  return restored;
}

// Возвращает автоматический выбор ядра при любом выходе из области видимости,
// в том числе через исключение: иначе упавшая проверка внутри перебора
// оставляла бы принудительный выбор включённым, и последующие тесты считались
// бы чужим ядром. Та же защита стоит у ядер экспоненты и микроядер GEMM.
class ForcedInt8Kernel {
 public:
  explicit ForcedInt8Kernel(const llm::ops::Int8Kernel& kernel) {
    llm::ops::force_int8_kernel(&kernel);
  }
  ~ForcedInt8Kernel() { llm::ops::force_int8_kernel(nullptr); }

  ForcedInt8Kernel(const ForcedInt8Kernel&) = delete;
  ForcedInt8Kernel& operator=(const ForcedInt8Kernel&) = delete;
};

}  // namespace

LLM_TEST(Int8, PeakOfEveryBlockLandsExactlyOnTheEdgeOfTheGrid) {
  // Наибольшее по модулю значение блока обязано попасть ровно на 127 — не на
  // 126 и не на 128. На 126 оно съехало бы, если бы масштаб считался с
  // запасом; 128 означало бы переполнение int8, то есть тихую смену знака.
  //
  // Проверяется это на случайных блоках, а не на подобранных: промах здесь
  // зависит от последних разрядов обратного масштаба, и подобранный пример
  // показал бы только подобранный случай.
  llm::Rng rng(9001);
  for (int attempt = 0; attempt < 200; ++attempt) {
    const int64_t count = 1 + attempt % 97;
    std::vector<float> source(static_cast<std::size_t>(count), 0.0f);
    const float magnitude = rng.uniform(1e-6f, 1e3f);
    for (int64_t i = 0; i < count; ++i) {
      source[static_cast<std::size_t>(i)] = rng.uniform(-magnitude, magnitude);
    }
    std::vector<int8_t> values(static_cast<std::size_t>(count), 0);
    std::vector<float> scales(
        static_cast<std::size_t>(llm::quant_blocks(count)), 0.0f);
    llm::quantize_row_int8(source.data(), count, values.data(), scales.data());

    const int64_t blocks = llm::quant_blocks(count);
    for (int64_t block = 0; block < blocks; ++block) {
      const int64_t begin = block * llm::kQuantBlock;
      const int64_t end =
          begin + llm::kQuantBlock < count ? begin + llm::kQuantBlock : count;
      int peak_level = 0;
      float peak_source = 0.0f;
      for (int64_t i = begin; i < end; ++i) {
        const int level = values[static_cast<std::size_t>(i)];
        if (level > peak_level || -level > peak_level) {
          peak_level = level < 0 ? -level : level;
        }
        const float magnitude_i =
            std::fabs(source[static_cast<std::size_t>(i)]);
        if (magnitude_i > peak_source) {
          peak_source = magnitude_i;
        }
      }
      LLM_CHECK_MSG(peak_level == 127,
                    "попытка " << attempt << ", блок " << block
                               << ": наибольший уровень " << peak_level
                               << " вместо 127 (наибольшее значение "
                               << peak_source << ")");
    }
  }
}

LLM_TEST(Int8, RoundTripErrorStaysWithinHalfALevel) {
  // Граница не выбрана, а следует из устройства: шаг сетки равен масштабу
  // блока, округление к ближайшему, значит ошибка не больше половины шага.
  // Проверяется она поблочно, с собственным масштабом каждого блока, — и
  // этим же проверяется, что масштаб блока применён к своему блоку.
  llm::Rng rng(9002);
  const int64_t count = 200;
  std::vector<float> source(static_cast<std::size_t>(count), 0.0f);
  for (int64_t i = 0; i < count; ++i) {
    source[static_cast<std::size_t>(i)] = rng.uniform(-0.05f, 0.05f);
  }
  std::vector<int8_t> values(static_cast<std::size_t>(count), 0);
  std::vector<float> scales(static_cast<std::size_t>(llm::quant_blocks(count)),
                            0.0f);
  llm::quantize_row_int8(source.data(), count, values.data(), scales.data());
  std::vector<float> restored(static_cast<std::size_t>(count), 0.0f);
  llm::dequantize_row_int8(values.data(), scales.data(), count,
                           restored.data());

  double worst_relative = 0.0;
  bool anything_nonzero = false;
  for (int64_t i = 0; i < count; ++i) {
    const int64_t block = i / llm::kQuantBlock;
    const double step = scales[static_cast<std::size_t>(block)];
    const double error = std::fabs(restored[static_cast<std::size_t>(i)] -
                                   source[static_cast<std::size_t>(i)]);
    // Допуск на само округление масштаба — отсюда 0.5 плюс малая доля.
    LLM_CHECK_MSG(error <= step * 0.5 + 1e-9,
                  "элемент " << i << ": ошибка " << error
                             << " больше половины шага " << step);
    const double magnitude = std::fabs(source[static_cast<std::size_t>(i)]);
    if (magnitude > 1e-6) {
      anything_nonzero = true;
      worst_relative = worst_relative > error / magnitude ? worst_relative
                                                          : error / magnitude;
    }
  }
  LLM_CHECK_MSG(anything_nonzero, "строка нулевая — проверять нечего");
  // Относительная ошибка на малых элементах велика по построению сетки, и
  // верхней границы у неё нет: элемент в тысячу раз меньше максимума блока
  // округляется в нуль. Число печатать незачем, но и обещать по нему нечего —
  // проверяется абсолютная граница выше.
}

LLM_TEST(Int8, ShortLastBlockKeepsItsOwnScale) {
  // Это проверка смысла блочного масштаба, а не его механики. Строка из двух
  // блоков: в первом значения порядка единицы, во втором — порядка тысячной.
  // При масштабе на всю строку второй блок получил бы два-три уровня из 127 и
  // потерял бы почти всё; при блочном у него своя сетка.
  //
  // Второй блок нарочно неполный (восемь значений из 32): заодно проверяется,
  // что масштаб неполного блока считается по его собственной длине, а не по
  // хвосту соседнего.
  std::vector<float> source(40, 0.0f);
  for (std::size_t i = 0; i < 32; ++i) {
    source[i] = 1.0f + 0.01f * static_cast<float>(i);
  }
  for (std::size_t i = 32; i < 40; ++i) {
    source[i] = 0.001f * (1.0f + 0.1f * static_cast<float>(i - 32));
  }
  const std::vector<float> restored = round_trip(source);

  for (std::size_t i = 32; i < 40; ++i) {
    const double error = std::fabs(restored[i] - source[i]);
    // Своя сетка второго блока: шаг около 0.0017 / 127, то есть ошибка на
    // три порядка меньше самих значений.
    LLM_CHECK_MSG(error < source[i] * 0.01,
                  "элемент " << i << ": ошибка " << error << " при значении "
                             << source[i] << " — похоже, масштаб общий");
  }

  // Сторож: при общем масштабе на всю строку второй блок действительно
  // потерялся бы. Считается это прямо здесь, одним масштабом по максимуму
  // строки, — иначе утверждение выше было бы предположением.
  const float whole_scale = 1.31f / 127.0f;  // максимум строки / 127
  for (std::size_t i = 32; i < 40; ++i) {
    const double level = std::round(source[i] / whole_scale);
    LLM_CHECK_MSG(level == 0.0, "общий масштаб не обнулил бы элемент "
                                    << i
                                    << " — сторож не "
                                       "работает");
  }
}

LLM_TEST(Int8, ZeroBlockStaysZeroWithoutDividingByIt) {
  // Блок из одних нулей: масштаб нуль, значения нули, восстановление — точные
  // нули. Без отдельной ветви здесь было бы деление на нуль, то есть NaN во
  // всём блоке.
  std::vector<float> source(64, 0.0f);
  for (std::size_t i = 32; i < 64; ++i) {
    source[i] = 0.5f;
  }
  std::vector<int8_t> values(64, 7);
  std::vector<float> scales(2, 7.0f);
  llm::quantize_row_int8(source.data(), 64, values.data(), scales.data());
  LLM_CHECK_EQ(scales[0], 0.0f);
  for (std::size_t i = 0; i < 32; ++i) {
    LLM_CHECK_EQ(static_cast<int>(values[i]), 0);
  }
  const std::vector<float> restored = round_trip(source);
  for (std::size_t i = 0; i < 32; ++i) {
    LLM_CHECK_MSG(restored[i] == 0.0f,
                  "нулевой блок дал " << restored[i] << " в элементе " << i);
  }
  // Сторож: второй блок обязан остаться ненулевым, иначе проверка прошла бы и
  // у квантования, обнуляющего всё подряд.
  LLM_CHECK_MSG(restored[40] > 0.4f,
                "ненулевой блок тоже обнулился: " << restored[40]);
}

LLM_TEST(Int8, WeightsAreStoredColumnByColumn) {
  // Раскладка: values[столбец * depth + глубина] отвечает weight(глубина,
  // столбец). Перепутать оси здесь — значит получить работоспособную модель,
  // считающую не то, и никакая проверка близости этого не заметит: матрица
  // того же размера.
  //
  // Поэтому значения подобраны так, что по числу видно и строку, и столбец:
  // weight(i, j) = (i + 1) + 100 * (j + 1), а масштабы блоков различаются на
  // порядки, чтобы перепутанная раскладка не могла случайно совпасть.
  const int64_t depth = 40;
  const int64_t width = 3;
  llm::Tensor weight = llm::Tensor::zeros(llm::Shape({depth, width}));
  for (int64_t in = 0; in < depth; ++in) {
    for (int64_t out = 0; out < width; ++out) {
      weight(in, out) =
          static_cast<float>(in + 1) + 100.0f * static_cast<float>(out + 1);
    }
  }

  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);
  LLM_CHECK_EQ(packed.depth, depth);
  LLM_CHECK_EQ(packed.width, width);
  LLM_CHECK_EQ(static_cast<int64_t>(packed.values.size()), depth * width);
  LLM_CHECK_EQ(static_cast<int64_t>(packed.scales.size()),
               width * llm::quant_blocks(depth));

  // Восстановление столбца обязано дать столбец исходной матрицы.
  const int64_t blocks = llm::quant_blocks(depth);
  std::vector<float> restored(static_cast<std::size_t>(depth), 0.0f);
  for (int64_t out = 0; out < width; ++out) {
    llm::dequantize_row_int8(packed.values.data() + out * depth,
                             packed.scales.data() + out * blocks, depth,
                             restored.data());
    for (int64_t in = 0; in < depth; ++in) {
      const float expected = weight(in, out);
      // Шаг сетки столбца — его максимум на 127; при значениях в сотнях это
      // единицы, поэтому допуск относительный.
      LLM_CHECK_MSG(std::fabs(restored[static_cast<std::size_t>(in)] -
                              expected) < expected * 0.01f,
                    "столбец " << out << ", глубина " << in << ": вышло "
                               << restored[static_cast<std::size_t>(in)]
                               << ", ожидалось " << expected);
    }
  }
}

LLM_TEST(Int8, DotIsExactWhateverTheValues) {
  // Целочисленная сумма обязана быть точной. Эталон считается в int64 — там
  // переполнения нет заведомо, — и сравнение идёт на равенство, а не на
  // близость: приблизительной целочисленная сумма не бывает.
  llm::Rng rng(9003);
  for (int attempt = 0; attempt < 100; ++attempt) {
    const int64_t count = 1 + attempt % 64;
    std::vector<int8_t> a(static_cast<std::size_t>(count), 0);
    std::vector<int8_t> b(static_cast<std::size_t>(count), 0);
    for (int64_t i = 0; i < count; ++i) {
      a[static_cast<std::size_t>(i)] =
          static_cast<int8_t>(static_cast<int>(rng.uniform(-127.4f, 127.4f)));
      b[static_cast<std::size_t>(i)] =
          static_cast<int8_t>(static_cast<int>(rng.uniform(-127.4f, 127.4f)));
    }
    int64_t expected = 0;
    for (int64_t i = 0; i < count; ++i) {
      expected += static_cast<int64_t>(a[static_cast<std::size_t>(i)]) *
                  static_cast<int64_t>(b[static_cast<std::size_t>(i)]);
    }
    const int32_t actual = llm::ops::dot_int8(a.data(), b.data(), count);
    LLM_CHECK_MSG(static_cast<int64_t>(actual) == expected,
                  "попытка " << attempt << ": вышло " << actual
                             << ", ожидалось " << expected);
  }

  // Край: полный блок из наибольших по модулю значений. Это наибольшая по
  // модулю сумма, какая здесь вообще возможна, и до предела int32 от неё ещё
  // четыре порядка — ровно то, на чём стоит договор о точности.
  std::vector<int8_t> peak(static_cast<std::size_t>(llm::kQuantBlock), 127);
  LLM_CHECK_EQ(llm::ops::dot_int8(peak.data(), peak.data(), llm::kQuantBlock),
               127 * 127 * static_cast<int32_t>(llm::kQuantBlock));
  std::vector<int8_t> negative(static_cast<std::size_t>(llm::kQuantBlock),
                               -127);
  LLM_CHECK_EQ(
      llm::ops::dot_int8(peak.data(), negative.data(), llm::kQuantBlock),
      -127 * 127 * static_cast<int32_t>(llm::kQuantBlock));
}

LLM_TEST(Int8, MatmulFollowsTheContractItDeclares) {
  // Эталон — независимая запись договора из ops/matmul.h: внутренняя сумма
  // целая, внешняя по блокам, масштабы перемножаются. Сравнение идёт с
  // допуском на порядок сложений внешней суммы (эталон считает в double), но
  // НЕ на арифметику блока: там равенство точное по построению.
  const int64_t m = 5;
  const int64_t k = 70;  // два полных блока и неполный третий
  const int64_t n = 4;
  const llm::Tensor a = random_tensor(llm::Shape({m, k}), 9004);
  const llm::Tensor weight = random_tensor(llm::Shape({k, n}), 9005);
  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);

  const llm::Tensor actual = llm::ops::matmul_int8(a, packed.matrix());
  LLM_CHECK(actual.shape() == llm::Shape({m, n}));

  const int64_t blocks = llm::quant_blocks(k);
  std::vector<int8_t> a_values(static_cast<std::size_t>(k), 0);
  std::vector<float> a_scales(static_cast<std::size_t>(blocks), 0.0f);
  bool anything_nonzero = false;
  for (int64_t row = 0; row < m; ++row) {
    std::vector<float> source(static_cast<std::size_t>(k), 0.0f);
    for (int64_t i = 0; i < k; ++i) {
      source[static_cast<std::size_t>(i)] = a(row, i);
    }
    llm::quantize_row_int8(source.data(), k, a_values.data(), a_scales.data());
    for (int64_t column = 0; column < n; ++column) {
      double total = 0.0;
      for (int64_t block = 0; block < blocks; ++block) {
        const int64_t begin = block * llm::kQuantBlock;
        const int64_t end =
            begin + llm::kQuantBlock < k ? begin + llm::kQuantBlock : k;
        int64_t product = 0;
        for (int64_t i = begin; i < end; ++i) {
          product +=
              static_cast<int64_t>(a_values[static_cast<std::size_t>(i)]) *
              static_cast<int64_t>(
                  packed.values[static_cast<std::size_t>(column * k + i)]);
        }
        total +=
            static_cast<double>(a_scales[static_cast<std::size_t>(block)]) *
            static_cast<double>(packed.scales[static_cast<std::size_t>(
                column * blocks + block)]) *
            static_cast<double>(product);
      }
      LLM_CHECK_MSG(std::fabs(actual(row, column) - total) < 1e-4,
                    "строка " << row << ", столбец " << column << ": вышло "
                              << actual(row, column) << ", эталон " << total);
      if (std::fabs(total) > 1e-3) {
        anything_nonzero = true;
      }
    }
  }
  LLM_CHECK_MSG(anything_nonzero, "эталон нулевой — сравнивать нечего");
}

LLM_TEST(Int8, MatmulSumsBlocksInIndexOrder) {
  // Внешняя сумма — с плавающей точкой, то есть НЕ ассоциативна, и порядок
  // блоков входит в договор. Проверка этого порядка написана после того, как
  // порча «сложить блоки в обратном порядке» не уронила ни одного теста:
  // сравнение с эталоном в double слишком грубое, чтобы увидеть перестановку.
  //
  // Устройство. Вклад блока делается точно вычислимым: в блоке ровно одно
  // ненулевое значение и у A, и у веса, в одной позиции. Тогда наибольший по
  // модулю элемент обоих блоков — он сам, оба попадают на 127, целое
  // произведение равно 127 * 127, а масштабы дают ровно |a| * |w| со знаком.
  //
  // Вклады подобраны так, что перестановка видна: 1, затем X, затем -X.
  // Вперёд: (1 + X) теряет единицу, дальше X - X даёт ровно нуль. Назад:
  // (-X + X) даёт нуль, и единица уцелевает. То есть правильный порядок даёт
  // 0, обратный — 1.
  //
  // Три блока, а не два: при двух слагаемых перестановка не наблюдаема вовсе
  // — сложение коммутативно. Та же ловушка уже ловила этот проект на порядке
  // суммирования экспертов.
  const int64_t k = 3 * llm::kQuantBlock;
  llm::Tensor a = llm::Tensor::zeros(llm::Shape({1, k}));
  llm::Tensor weight = llm::Tensor::zeros(llm::Shape({k, 1}));
  a(0, 0) = 1.0f;
  weight(0, 0) = 1.0f;
  a(0, llm::kQuantBlock) = 1e4f;
  weight(llm::kQuantBlock, 0) = 1e4f;
  a(0, 2 * llm::kQuantBlock) = 1e4f;
  weight(2 * llm::kQuantBlock, 0) = -1e4f;

  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);
  const llm::Tensor out = llm::ops::matmul_int8(a, packed.matrix());
  LLM_CHECK_MSG(out(0, 0) == 0.0f, "сумма по блокам дала "
                                       << out(0, 0)
                                       << " вместо нуля — блоки сложены не по "
                                          "возрастанию номера");

  // Сторож: перестановка обязана быть НАБЛЮДАЕМОЙ, иначе проверка выше
  // проходила бы при любом порядке. Считается это прямо здесь, теми же тремя
  // вкладами в обратном порядке.
  const int64_t blocks = llm::quant_blocks(k);
  std::vector<int8_t> a_values(static_cast<std::size_t>(k), 0);
  std::vector<float> a_scales(static_cast<std::size_t>(blocks), 0.0f);
  std::vector<float> row(static_cast<std::size_t>(k), 0.0f);
  for (int64_t i = 0; i < k; ++i) {
    row[static_cast<std::size_t>(i)] = a(0, i);
  }
  llm::quantize_row_int8(row.data(), k, a_values.data(), a_scales.data());
  float reversed = 0.0f;
  for (int64_t block = blocks - 1; block >= 0; --block) {
    const int64_t begin = block * llm::kQuantBlock;
    const int32_t product =
        llm::ops::dot_int8(a_values.data() + begin,
                           packed.values.data() + begin, llm::kQuantBlock);
    reversed += a_scales[static_cast<std::size_t>(block)] *
                packed.scales[static_cast<std::size_t>(block)] *
                static_cast<float>(product);
  }
  LLM_CHECK_MSG(reversed != 0.0f,
                "обратный порядок дал тот же нуль — проверка не различает "
                "порядки");
}

LLM_TEST(Int8, MatmulIsCloseToTheFloatOne) {
  // Насколько целочисленный путь расходится с обычным — это ЧИСЛО, а не
  // обещание. Порог снят измерением на четырёх формах (8x128x6, 1x256x64,
  // 16x64x32, 4x1024x8): наибольшее отклонение вышло от 0.27% до 0.35% от
  // размаха результата, причём с ростом глубины оно УБЫВАЕТ — ошибки блоков
  // независимы и частично гасят друг друга. Порог 0.8%, то есть с запасом
  // вдвое с лишним.
  //
  // Сравнение идёт с обычным matmul на ИСХОДНЫХ весах, а не на
  // восстановленных: вопрос в том, сколько теряет вся схема целиком, включая
  // квантование левой стороны.
  const int64_t m = 8;
  const int64_t k = 128;
  const int64_t n = 6;
  const llm::Tensor a = random_tensor(llm::Shape({m, k}), 9006);
  const llm::Tensor weight = random_tensor(llm::Shape({k, n}), 9007);
  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);

  const llm::Tensor exact = llm::ops::matmul(a, weight);
  const llm::Tensor approximate = llm::ops::matmul_int8(a, packed.matrix());

  float lowest = exact.data()[0];
  float highest = exact.data()[0];
  for (int64_t i = 0; i < exact.numel(); ++i) {
    lowest = exact.data()[i] < lowest ? exact.data()[i] : lowest;
    highest = exact.data()[i] > highest ? exact.data()[i] : highest;
  }
  const double spread = highest - lowest;
  LLM_CHECK_MSG(spread > 1.0, "размах результата мал — сравнивать нечего");

  double worst = 0.0;
  for (int64_t i = 0; i < exact.numel(); ++i) {
    const double error =
        std::fabs(approximate.data()[i] - exact.data()[i]) / spread;
    worst = worst > error ? worst : error;
  }
  LLM_CHECK_MSG(worst < 0.008,
                "расхождение с обычным умножением " << worst << " от размаха");
  // И сторож снизу: совпадать побитово они не могут, иначе квантование ничего
  // не делает.
  bool differs = false;
  for (int64_t i = 0; i < exact.numel(); ++i) {
    if (approximate.data()[i] != exact.data()[i]) {
      differs = true;
    }
  }
  LLM_CHECK_MSG(differs, "целочисленный путь совпал с float побитово");
}

LLM_TEST(Int8, MatmulDoesNotDependOnThreadCount) {
  // Побитово, а не по близости. Это главное свойство целочисленного пути:
  // внутри блока сумма точна, между блоками порядок задан исходником, и
  // делению по строкам менять нечего.
  const llm::Tensor a = random_tensor(llm::Shape({64, 96}), 9008);
  const llm::Tensor weight = random_tensor(llm::Shape({96, 48}), 9009);
  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);

  llm::Tensor one;
  {
    const WidthGuard guard(1);
    one = llm::ops::matmul_int8(a, packed.matrix());
  }
  {
    const WidthGuard guard(4);
    const llm::Tensor many = llm::ops::matmul_int8(a, packed.matrix());
    for (int64_t i = 0; i < one.numel(); ++i) {
      LLM_CHECK_MSG(one.data()[i] == many.data()[i],
                    "элемент " << i << " разошёлся: " << one.data()[i]
                               << " против " << many.data()[i]);
    }
  }
  bool anything_nonzero = false;
  for (int64_t i = 0; i < one.numel(); ++i) {
    if (one.data()[i] != 0.0f) {
      anything_nonzero = true;
    }
  }
  LLM_CHECK_MSG(anything_nonzero, "результат нулевой — сравнивать нечего");
}

LLM_TEST(Int8, StorageIsSmallerThanFloatByTheFactorItPromises) {
  // Размер — то, ради чего всё и затеяно, поэтому он проверяется числом, а не
  // «меньше, чем было». Блок из 32 весов стоит 32 байта значений и 4 байта
  // масштаба, то есть 1.125 байта на вес против четырёх.
  const int64_t depth = 256;  // кратно блоку: иначе неполный блок исказил бы
  const int64_t width = 10;
  const llm::Tensor weight = random_tensor(llm::Shape({depth, width}), 9010);
  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);

  const int64_t weights = depth * width;
  const int64_t blocks = width * llm::quant_blocks(depth);
  LLM_CHECK_EQ(packed.bytes(), weights + blocks * 4);
  const double per_weight =
      static_cast<double>(packed.bytes()) / static_cast<double>(weights);
  LLM_CHECK_MSG(std::fabs(per_weight - 1.125) < 1e-9,
                "на вес приходится " << per_weight << " байта вместо 1.125");
  const double float_bytes = 4.0 * static_cast<double>(weights);
  LLM_CHECK_MSG(std::fabs(float_bytes / static_cast<double>(packed.bytes()) -
                          3.5555) < 0.001,
                "сжатие вышло не 3.56 раза");
}

LLM_TEST(Int8, EveryKernelAgreesBitForBitOnEveryLengthAndValue) {
  // Главная проверка шага. Целая сумма точна, поэтому все ядра обязаны совпасть
  // между собой не «близко», а до бита, — и считается это на ВСЕХ длинах строки
  // от нуля до двух с лишним блоков, потому что ошибка живёт в хвостах: у AVX2
  // и NEON основной цикл берёт шестнадцать значений, и хвост короче
  // шестнадцати обрабатывается отдельным кодом, которого на кратных длинах
  // нет вовсе.
  //
  // Значения берутся из ПОЛНОГО диапазона int8, включая -128, которого
  // квантователь не выдаёт: точность ядра не должна зависеть от того, что
  // сегодня подаёт ему квантователь.
  int count = 0;
  const llm::ops::Int8KernelChoice* table = llm::ops::all_int8_kernels(&count);
  LLM_CHECK_MSG(count >= 2, "нет ни одного векторного ядра — сверять не с чем");

  llm::Rng rng(9101);
  int checked = 0;
  for (int depth = 0; depth <= 2 * static_cast<int>(llm::kQuantBlock) + 19;
       ++depth) {
    const int64_t blocks = llm::quant_blocks(depth);
    std::vector<int8_t> a(static_cast<std::size_t>(depth) + 1, 0);
    std::vector<int8_t> b(static_cast<std::size_t>(depth) + 1, 0);
    std::vector<float> a_scales(static_cast<std::size_t>(blocks) + 1, 0.0f);
    std::vector<float> b_scales(static_cast<std::size_t>(blocks) + 1, 0.0f);
    for (int i = 0; i < depth; ++i) {
      a[static_cast<std::size_t>(i)] =
          static_cast<int8_t>(static_cast<int>(rng.uniform(-128.0f, 127.99f)));
      b[static_cast<std::size_t>(i)] =
          static_cast<int8_t>(static_cast<int>(rng.uniform(-128.0f, 127.99f)));
    }
    for (int64_t block = 0; block < blocks; ++block) {
      a_scales[static_cast<std::size_t>(block)] = rng.uniform(1e-3f, 1.0f);
      b_scales[static_cast<std::size_t>(block)] = rng.uniform(1e-3f, 1.0f);
    }

    const float reference = table[0].kernel.dot_row(
        a.data(), a_scales.data(), b.data(), b_scales.data(), depth);
    for (int i = 1; i < count; ++i) {
      if (!table[i].available) {
        continue;
      }
      const float actual = table[i].kernel.dot_row(
          a.data(), a_scales.data(), b.data(), b_scales.data(), depth);
      LLM_CHECK_MSG(actual == reference, table[i].kernel.name
                                             << ", длина " << depth << ": "
                                             << actual << " против эталонного "
                                             << reference);
      ++checked;
    }
  }
  // Сторож: хотя бы одно векторное ядро реально участвовало в сверке, иначе
  // цикл выше проходил бы вхолостую на машине без AVX2 и без NEON.
  LLM_CHECK_MSG(checked > 0, "ни одно векторное ядро не было доступно");
}

LLM_TEST(Int8, EveryKernelHandlesTheLargestPossibleBlockSum) {
  // Край: два наибольших по модулю блока подряд. Сумма блока 516 128 с обоими
  // знаками — наибольшая по модулю, какая возможна при квантовании, и именно на
  // ней ядро с насыщением или с шестнадцатиразрядным накопителем дало бы
  // неверный ответ. Проверяется на равенство точному значению, посчитанному
  // здесь же в int64, а не на согласие ядер друг с другом: все они могли бы
  // одинаково ошибаться.
  const int64_t depth = 2 * llm::kQuantBlock;
  std::vector<int8_t> positive(static_cast<std::size_t>(depth), 127);
  std::vector<int8_t> negative(static_cast<std::size_t>(depth), -127);
  const float a_scales[2] = {1.0f, 1.0f};
  const float b_scales[2] = {1.0f, 1.0f};

  int count = 0;
  const llm::ops::Int8KernelChoice* table = llm::ops::all_int8_kernels(&count);
  const float per_block =
      127.0f * 127.0f * static_cast<float>(llm::kQuantBlock);
  for (int i = 0; i < count; ++i) {
    if (!table[i].available) {
      continue;
    }
    const float same = table[i].kernel.dot_row(
        positive.data(), a_scales, positive.data(), b_scales, depth);
    const float opposite = table[i].kernel.dot_row(
        positive.data(), a_scales, negative.data(), b_scales, depth);
    LLM_CHECK_MSG(same == 2.0f * per_block, table[i].kernel.name
                                                << ": " << same << " вместо "
                                                << 2.0f * per_block);
    LLM_CHECK_MSG(opposite == -2.0f * per_block,
                  table[i].kernel.name << ": " << opposite << " вместо "
                                       << -2.0f * per_block);
  }
}

LLM_TEST(Int8, EveryKernelSumsBlocksInIndexOrder) {
  // Порядок блоков — договор, и после переноса суммы внутрь ядер он живёт в
  // КАЖДОМ из них отдельно. Проверка прежняя — три вклада вида 1, X, -X, у
  // которых прямой порядок даёт нуль, а обратный единицу, — но теперь она
  // гоняется по таблице ядер, а не по одной функции умножения.
  const int64_t depth = 3 * llm::kQuantBlock;
  std::vector<int8_t> a(static_cast<std::size_t>(depth), 0);
  std::vector<int8_t> b(static_cast<std::size_t>(depth), 0);
  a[0] = 1;
  b[0] = 1;
  a[static_cast<std::size_t>(llm::kQuantBlock)] = 1;
  b[static_cast<std::size_t>(llm::kQuantBlock)] = 1;
  a[static_cast<std::size_t>(2 * llm::kQuantBlock)] = 1;
  b[static_cast<std::size_t>(2 * llm::kQuantBlock)] = -1;
  // Масштабы задают вклады: 1, 1e8, -1e8 (произведение целых везде единица).
  const float a_scales[3] = {1.0f, 1e8f, 1e8f};
  const float b_scales[3] = {1.0f, 1.0f, 1.0f};

  int count = 0;
  const llm::ops::Int8KernelChoice* table = llm::ops::all_int8_kernels(&count);
  for (int i = 0; i < count; ++i) {
    if (!table[i].available) {
      continue;
    }
    const float result =
        table[i].kernel.dot_row(a.data(), a_scales, b.data(), b_scales, depth);
    LLM_CHECK_MSG(result == 0.0f, table[i].kernel.name
                                      << ": сумма по блокам дала " << result
                                      << " вместо нуля");
  }
  // Сторож: обратный порядок обязан давать НЕ нуль, иначе проверка не
  // различает порядки. Считается здесь же, теми же числами.
  const float reversed = (-1e8f + 1e8f) + 1.0f;
  LLM_CHECK_MSG(reversed == 1.0f, "сторож порядка не различает перестановку");
}

LLM_TEST(Int8, MatmulIsBitIdenticalUnderEveryKernel) {
  // Сквозная сверка на уровне умножения матриц: результат обязан не зависеть от
  // выбранного ядра до бита. Это и есть то свойство, ради которого целые взяты.
  const llm::Tensor a = random_tensor(llm::Shape({7, 83}), 9102);
  const llm::Tensor weight = random_tensor(llm::Shape({83, 9}), 9103);
  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);

  int count = 0;
  const llm::ops::Int8KernelChoice* table = llm::ops::all_int8_kernels(&count);
  llm::Tensor reference;
  {
    const ForcedInt8Kernel forced(table[0].kernel);
    reference = llm::ops::matmul_int8(a, packed.matrix());
  }
  int checked = 0;
  for (int i = 1; i < count; ++i) {
    if (!table[i].available) {
      continue;
    }
    const ForcedInt8Kernel forced(table[i].kernel);
    const llm::Tensor actual = llm::ops::matmul_int8(a, packed.matrix());
    for (int64_t j = 0; j < reference.numel(); ++j) {
      LLM_CHECK_MSG(actual.data()[j] == reference.data()[j],
                    table[i].kernel.name << ", элемент " << j << ": "
                                         << actual.data()[j] << " против "
                                         << reference.data()[j]);
    }
    ++checked;
  }
  LLM_CHECK_MSG(checked > 0, "ни одно векторное ядро не было доступно");
}

LLM_TEST(Int8, BlockContributionIsScalesFirstThenProduct) {
  // Выражение вклада блока — часть договора: (scale_a * scale_b) * product, а
  // не scale_a * (scale_b * product). Для float это РАЗНЫЕ числа в последнем
  // разряде, и вклад общий для всех ядер через одну функцию, поэтому согласие
  // ядер между собой перегруппировку не увидит: ошибись она — ошиблись бы все
  // одинаково. Видит её только сравнение с буквальной записью договора.
  //
  // Строка из одного блока: итог равен вкладу этого блока, прибавленному к
  // нулю, то есть самому вкладу.
  llm::Rng rng(9104);
  int count = 0;
  const llm::ops::Int8KernelChoice* table = llm::ops::all_int8_kernels(&count);
  int groupings_differ = 0;
  for (int attempt = 0; attempt < 300; ++attempt) {
    std::vector<int8_t> a(static_cast<std::size_t>(llm::kQuantBlock), 0);
    std::vector<int8_t> b(static_cast<std::size_t>(llm::kQuantBlock), 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
      a[i] =
          static_cast<int8_t>(static_cast<int>(rng.uniform(-127.0f, 127.0f)));
      b[i] =
          static_cast<int8_t>(static_cast<int>(rng.uniform(-127.0f, 127.0f)));
    }
    const float scale_a = rng.uniform(1e-3f, 1.0f);
    const float scale_b = rng.uniform(1e-3f, 1.0f);
    const int32_t product =
        llm::ops::dot_int8(a.data(), b.data(), llm::kQuantBlock);
    const float expected = (scale_a * scale_b) * static_cast<float>(product);
    const float other = scale_a * (scale_b * static_cast<float>(product));
    if (expected != other) {
      ++groupings_differ;
    }
    for (int i = 0; i < count; ++i) {
      if (!table[i].available) {
        continue;
      }
      const float actual = table[i].kernel.dot_row(a.data(), &scale_a, b.data(),
                                                   &scale_b, llm::kQuantBlock);
      LLM_CHECK_MSG(actual == expected,
                    table[i].kernel.name << ", попытка " << attempt << ": "
                                         << actual << " вместо " << expected);
    }
  }
  // Сторож: другая группировка обязана была ДАВАТЬ другие числа хотя бы на
  // части попыток, иначе проверка выше не отличила бы одну от другой.
  LLM_CHECK_MSG(groupings_differ > 5,
                "группировки совпали на всех попытках — проверка не "
                "различает их");
}

// --- Подключение к модели ----------------------------------------------------

namespace {

using llm::autograd::Var;
using llm::nn::Linear;
using llm::nn::Model;
using llm::nn::ModelConfig;

// Размах значений тензора: разность наибольшего и наименьшего.
double spread_of(const llm::Tensor& tensor) {
  float low = tensor.data()[0];
  float high = tensor.data()[0];
  for (int64_t i = 0; i < tensor.numel(); ++i) {
    low = tensor.data()[i] < low ? tensor.data()[i] : low;
    high = tensor.data()[i] > high ? tensor.data()[i] : high;
  }
  return static_cast<double>(high) - static_cast<double>(low);
}

double worst_difference(const llm::Tensor& a, const llm::Tensor& b) {
  LLM_CHECK(a.numel() == b.numel());
  double worst = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i) {
    const double d = std::fabs(static_cast<double>(a.data()[i]) -
                               static_cast<double>(b.data()[i]));
    worst = worst > d ? worst : d;
  }
  return worst;
}

bool bitwise_equal(const llm::Tensor& a, const llm::Tensor& b) {
  if (a.numel() != b.numel()) {
    return false;
  }
  for (int64_t i = 0; i < a.numel(); ++i) {
    if (a.data()[i] != b.data()[i]) {
      return false;
    }
  }
  return true;
}

// Байты квантованной матрицы (depth, width): столбец за столбцом, масштаб на
// блок вдоль глубины.
int64_t matrix_bytes(int64_t depth, int64_t width) {
  return width * depth + width * llm::quant_blocks(depth) * 4;
}

}  // namespace

LLM_TEST(Int8Model, LinearUsesQuantizedPathOnlyForFewRows) {
  // Порог kInt8MaxRows = 2 измерен: целые выигрывают у float при m = 1 и 2 и
  // проигрывают с m = 4. Проверяется он с двух сторон. До порога результат
  // ОБЯЗАН отличаться от float (иначе квантованный путь не включился) и
  // лежать рядом с ним; выше порога — совпадать с float до бита (иначе
  // квантованный путь включился там, где он вдвое-вчетверо медленнее).
  //
  // Порог здесь записан ЧИСЛОМ, а не прочитан из kInt8MaxRows, и это не
  // небрежность. Первая версия теста читала константу и двигалась вместе с
  // ней: порча «порог 3 вместо 2» не уронила ничего, потому что проверка
  // сверяла код с самим собой. Число 2 — результат замера (m = 1 и 2
  // выигрывают на всех формах, m = 3 уже по-разному), и менять его значит
  // сначала перемерить, а потом менять и его, и эту строку.
  const int64_t measured_threshold = 2;
  LLM_CHECK_EQ(llm::nn::kInt8MaxRows, measured_threshold);

  llm::Rng rng(9201);
  Linear plain(70, 9, 0.5f, &rng);
  Linear packed = plain;  // копия до упаковки: те же веса
  const int64_t bytes = packed.pack_int8();
  LLM_CHECK_EQ(bytes, matrix_bytes(70, 9));
  LLM_CHECK(packed.uses_int8());
  LLM_CHECK(!plain.uses_int8());

  const llm::autograd::NoGradGuard no_grad;
  for (int64_t rows = 1; rows <= 8; ++rows) {
    const llm::Tensor input = random_tensor(llm::Shape({rows, 70}),
                                            9202 + static_cast<uint64_t>(rows));
    const llm::Tensor expected = plain.forward(Var::constant(input)).value();
    const llm::Tensor actual = packed.forward(Var::constant(input)).value();
    if (rows <= measured_threshold) {
      // Порог ПОВЕДЕНИЯ — по измерению: поэлементно 0.27-0.35% размаха, берём
      // 1%.
      LLM_CHECK_MSG(!bitwise_equal(expected, actual),
                    "при " << rows << " строках результат совпал с float до "
                           << "бита — квантованный путь не включился");
      LLM_CHECK_MSG(
          worst_difference(expected, actual) < 0.01 * spread_of(expected),
          "при " << rows << " строках отклонение слишком велико");
    } else {
      LLM_CHECK_MSG(bitwise_equal(expected, actual),
                    "при " << rows << " строках квантованный путь включился, "
                           << "хотя порог " << measured_threshold);
    }
  }
}

LLM_TEST(Int8Model, LinearStaysInFloatWhenTheTapeIsOn) {
  // Квантованный путь — только без градиента. С лентой идёт обучение, и вес
  // обязан читаться обычный: иначе градиент считался бы по одним числам, а
  // прямой проход по другим.
  llm::Rng rng(9203);
  Linear plain(70, 9, 0.5f, &rng);
  Linear packed = plain;
  packed.pack_int8();
  const llm::Tensor input = random_tensor(llm::Shape({1, 70}), 9204);
  LLM_CHECK(llm::autograd::grad_enabled());
  LLM_CHECK(bitwise_equal(plain.forward(Var::constant(input)).value(),
                          packed.forward(Var::constant(input)).value()));
}

LLM_TEST(Int8Model, BiasIsAddedAfterTheQuantizedProduct) {
  // Свободный член — float, и прибавляется он к квантованному произведению.
  // Значение взято заметным нарочно: забыть его значило бы ошибиться на пять
  // единиц, а допуск на сам квантованный путь — доли процента размаха.
  llm::Rng rng(9205);
  Linear plain(70, 9, 0.5f, &rng, /*with_bias=*/true);
  std::vector<llm::nn::NamedParameter> parameters;
  plain.collect("lin", &parameters);
  llm::Tensor* bias = nullptr;
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    if (parameters[i].name == "lin.bias") {
      bias = &parameters[i].value->value();
    }
  }
  LLM_CHECK_MSG(bias != nullptr, "свободный член не найден");
  for (int64_t i = 0; i < bias->numel(); ++i) {
    bias->data()[i] = 5.0f;
  }
  Linear packed = plain;
  packed.pack_int8();

  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor input = random_tensor(llm::Shape({1, 70}), 9206);
  const llm::Tensor expected = plain.forward(Var::constant(input)).value();
  const llm::Tensor actual = packed.forward(Var::constant(input)).value();
  LLM_CHECK_MSG(worst_difference(expected, actual) < 0.01 * spread_of(expected),
                "результат со свободным членом ушёл от float");
  LLM_CHECK_MSG(!bitwise_equal(expected, actual),
                "результат совпал до бита — квантованный путь не включился");
}

LLM_TEST(Int8Model, QuantizedRowDoesNotDependOnItsNeighbours) {
  // Внутри квантованного пути строка от соседей не зависит: каждая
  // квантуется отдельно, со своими масштабами. Это не мелочь — иначе ответ для
  // токена зависел бы от того, что считается рядом с ним.
  llm::Rng rng(9207);
  Linear packed(70, 9, 0.5f, &rng);
  packed.pack_int8();
  const llm::autograd::NoGradGuard no_grad;

  const llm::Tensor pair = random_tensor(llm::Shape({2, 70}), 9208);
  const llm::Tensor together = packed.forward(Var::constant(pair)).value();
  for (int64_t row = 0; row < 2; ++row) {
    llm::Tensor single = llm::Tensor::zeros(llm::Shape({1, 70}));
    for (int64_t i = 0; i < 70; ++i) {
      single(0, i) = pair(row, i);
    }
    const llm::Tensor alone = packed.forward(Var::constant(single)).value();
    for (int64_t j = 0; j < 9; ++j) {
      LLM_CHECK_MSG(alone(0, j) == together(row, j),
                    "строка " << row << ", столбец " << j
                              << ": результат зависит от соседа");
    }
  }
}

LLM_TEST(Int8Model, QuantizedCopyIsDroppedWhereTheWeightCanChange) {
  // Копия расходится с весом молча, поэтому сбрасывается везде, где вес может
  // измениться: при выдаче ссылок наружу (collect) и при вплавлении адаптера.
  // Тот же порядок событий уже ловил половинную разрядность — упаковать,
  // навесить адаптер, вплавить — и копия, снятая ДО вплавления, снова
  // оказывалась действующей.
  llm::Rng rng(9209);
  Linear layer(70, 9, 0.5f, &rng);

  layer.pack_int8();
  LLM_CHECK(layer.uses_int8());
  layer.enable_lora(4, 8.0f, &rng);
  LLM_CHECK_MSG(!layer.uses_int8(), "адаптер не отключил квантованный путь");
  layer.merge_lora();
  LLM_CHECK_MSG(!layer.uses_int8(),
                "после вплавления осталась копия, снятая до него");

  layer.pack_int8();
  LLM_CHECK(layer.uses_int8());
  std::vector<llm::nn::NamedParameter> kept;
  layer.collect("lin", &kept, llm::nn::Prepared::kKeep);
  LLM_CHECK_MSG(layer.uses_int8(),
                "чтение параметров без изменений сбросило "
                "копию");
  std::vector<llm::nn::NamedParameter> released;
  layer.collect("lin", &released);
  LLM_CHECK_MSG(!layer.uses_int8(),
                "выдача изменяемых ссылок не сбросила копию");
}

LLM_TEST(Int8Model, PackQuantisesExactlyTheMatricesItDeclares) {
  // Сколько байт заняла копия — это ТОЧНЫЙ список квантованных матриц. Проверка
  // сделана не на «больше нуля»: именно число и фиксирует, что роутер MoE и
  // вентиль общего эксперта, а в линейном внимании beta и decay остались в
  // float. Квантуй кто-то их по ошибке, число разошлось бы.
  const auto expected_for = [](const ModelConfig& config) {
    const int64_t d = config.d_model;
    // Выходная проекция — матрица (d_model, словарь) и при связанных
    // эмбеддингах (квантованная таблица), и при отдельной голове (Linear).
    int64_t total = matrix_bytes(d, config.vocab_size);
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      if (config.layer_kind(layer) == llm::nn::LayerKind::kAttention) {
        total += matrix_bytes(d, config.query_width()) +
                 2 * matrix_bytes(d, config.kv_dim()) +
                 matrix_bytes(config.attention_dim(), d);
      } else {
        total += matrix_bytes(d, config.linear_conv_dim()) +
                 matrix_bytes(d, config.linear_v_dim()) +
                 matrix_bytes(config.linear_v_dim(), d);
      }
      if (config.layer_is_sparse(layer)) {
        total += config.moe_experts * (2 * matrix_bytes(d, config.moe_hidden) +
                                       matrix_bytes(config.moe_hidden, d));
        if (config.moe_shared_hidden != 0) {
          total += 2 * matrix_bytes(d, config.moe_shared_hidden) +
                   matrix_bytes(config.moe_shared_hidden, d);
        }
      } else {
        total += 2 * matrix_bytes(d, config.ffn_hidden) +
                 matrix_bytes(config.ffn_hidden, d);
      }
    }
    return total;
  };

  ModelConfig dense;
  dense.vocab_size = 96;
  dense.d_model = 64;
  dense.n_layers = 2;
  dense.n_heads = 4;
  dense.n_kv_heads = 2;
  dense.max_seq_len = 32;
  dense.ffn_hidden = 128;
  dense.validate();

  ModelConfig untied = dense;
  untied.tie_embeddings = false;
  untied.validate();

  const ModelConfig sparse = ModelConfig::moe_nano();
  const ModelConfig hybrid = ModelConfig::qwen();
  LLM_CHECK_MSG(hybrid.full_attention_period != 0, "пресет не гибридный");
  LLM_CHECK_MSG(sparse.moe_experts != 0, "пресет не разреженный");

  // С общим экспертом: у moe_nano его нет, и без этой конфигурации ветка
  // общего эксперта не исполнялась бы вовсе — порча «общий эксперт не
  // квантуется» прошла бы незамеченной. На этом и попались.
  ModelConfig shared = sparse;
  shared.moe_shared_hidden = 64;
  shared.validate();

  const ModelConfig configs[] = {dense, untied, sparse, hybrid, shared};
  const char* const names[] = {"плотная", "без связанных эмбеддингов",
                               "разреженная", "гибридная",
                               "разреженная с общим экспертом"};
  for (int i = 0; i < 5; ++i) {
    Model model(configs[i], 77);
    const int64_t bytes = model.pack_int8();
    LLM_CHECK_MSG(bytes == expected_for(configs[i]),
                  names[i] << ": квантовано " << bytes << " байт, ожидалось "
                           << expected_for(configs[i]));
  }
}

LLM_TEST(Int8Model, DecodingStaysCloseToFloat) {
  // Декодирование по одному токену через кэш — тот путь, ради которого всё
  // затеяно. Порог снят измерением на пяти моделях со случайными весами: худшее
  // отклонение логита 0.47% размаха, берётся 1%. Модели со случайными весами
  // вообще-то не показатель — осмысленное число даёт обученный чекпоинт
  // (apps/quant_quality, README), — но тест на коррелированность с float
  // они проводят.
  //
  // Три конфигурации: связанные эмбеддинги (квантованная таблица), отдельная
  // голова (Linear) и свободные члены у проекций.
  ModelConfig base;
  base.vocab_size = 96;
  base.d_model = 64;
  base.n_layers = 2;
  base.n_heads = 4;
  base.n_kv_heads = 2;
  base.max_seq_len = 32;
  base.ffn_hidden = 128;
  base.validate();
  ModelConfig untied = base;
  untied.tie_embeddings = false;
  untied.validate();
  ModelConfig biased = base;
  biased.qk_norm = true;
  biased.attention_qkv_bias = true;
  biased.validate();

  const ModelConfig configs[] = {base, untied, biased};
  for (int c = 0; c < 3; ++c) {
    Model plain(configs[c], 100);
    Model packed(configs[c], 100);
    packed.pack_int8();
    const llm::autograd::NoGradGuard no_grad;
    llm::nn::KvCache cache_plain(configs[c], 1);
    llm::nn::KvCache cache_packed(configs[c], 1);
    bool anything_differs = false;
    for (int step = 0; step < 12; ++step) {
      const std::vector<int32_t> id(1, static_cast<int32_t>((step * 7) % 96));
      const llm::Tensor a =
          plain.forward_last(id, 1, 1, cache_plain.length(), &cache_plain)
              .value();
      const llm::Tensor b =
          packed.forward_last(id, 1, 1, cache_packed.length(), &cache_packed)
              .value();
      LLM_CHECK_MSG(
          worst_difference(a, b) < 0.01 * spread_of(a),
          "конфигурация " << c << ", шаг " << step << ": логиты ушли от float");
      anything_differs = anything_differs || !bitwise_equal(a, b);
    }
    LLM_CHECK_MSG(anything_differs,
                  "конфигурация " << c << ": логиты совпали с float до бита — "
                                  << "квантованный путь не включился");
  }
}

LLM_TEST(Int8Model, PromptPassStaysInFloat) {
  // Разбор затравки идёт пачкой, то есть строк больше порога, и обязан идти по
  // float: на квантованном он был бы в несколько раз медленнее. Проверяется
  // побитовым совпадением с моделью без квантования.
  ModelConfig config;
  config.vocab_size = 96;
  config.d_model = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 32;
  config.ffn_hidden = 128;
  config.validate();
  Model plain(config, 100);
  Model packed(config, 100);
  packed.pack_int8();

  const llm::autograd::NoGradGuard no_grad;
  const std::vector<int32_t> prompt = {3, 14, 15, 9, 26, 5};
  const llm::Tensor a = plain.forward_last(prompt, 1, 6, 0).value();
  const llm::Tensor b = packed.forward_last(prompt, 1, 6, 0).value();
  LLM_CHECK_MSG(bitwise_equal(a, b),
                "разбор затравки пошёл по квантованным весам");
}

LLM_TEST(Int8Model, DecodingIsBitIdenticalWhateverTheKernelAndThreadCount) {
  // Свойство, ради которого целые взяты: генерация на квантованных весах не
  // зависит ни от набора инструкций, ни от числа потоков, ДО БИТА — по всей
  // модели, а не на одном умножении. Проверяется на логитах всех шагов.
  ModelConfig config;
  config.vocab_size = 96;
  config.d_model = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 32;
  config.ffn_hidden = 128;
  config.validate();
  Model model(config, 100);
  model.pack_int8();

  const auto decode = [&](int width) {
    const WidthGuard guard(width);
    const llm::autograd::NoGradGuard no_grad;
    llm::nn::KvCache cache(config, 1);
    std::vector<float> all;
    for (int step = 0; step < 10; ++step) {
      const std::vector<int32_t> id(1, static_cast<int32_t>((step * 5) % 96));
      const llm::Tensor logits =
          model.forward_last(id, 1, 1, cache.length(), &cache).value();
      all.insert(all.end(), logits.data(), logits.data() + logits.numel());
    }
    return all;
  };

  int count = 0;
  const llm::ops::Int8KernelChoice* table = llm::ops::all_int8_kernels(&count);
  std::vector<float> reference;
  {
    const ForcedInt8Kernel forced(table[0].kernel);
    reference = decode(1);
  }
  bool anything_nonzero = false;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    anything_nonzero = anything_nonzero || reference[i] != 0.0f;
  }
  LLM_CHECK_MSG(anything_nonzero, "логиты нулевые — сравнивать нечего");

  int checked = 0;
  for (int i = 0; i < count; ++i) {
    if (!table[i].available) {
      continue;
    }
    for (int width = 1; width <= 4; width += 3) {
      const ForcedInt8Kernel forced(table[i].kernel);
      const std::vector<float> actual = decode(width);
      LLM_CHECK(actual.size() == reference.size());
      for (std::size_t j = 0; j < actual.size(); ++j) {
        LLM_CHECK_MSG(actual[j] == reference[j], table[i].kernel.name
                                                     << ", потоков " << width
                                                     << ", элемент " << j
                                                     << ": логит разошёлся");
      }
      ++checked;
    }
  }
  LLM_CHECK_MSG(checked >= 2, "сверено меньше двух сочетаний");
}

LLM_TEST(Int8Model, QuantisedEmbeddingTableServesTheOutputProjection) {
  // Квантованная таблица эмбеддингов обслуживает выходную проекцию при
  // связанных эмбеддингах, и сквозные проверки выше этого не видят: слои
  // квантованы тоже, и логиты отличаются от float и без таблицы.
  //
  // Поэтому слои здесь ОБНУЛЕНЫ: выходные проекции внимания и FFN нулевые, блок
  // прибавляет к остатку точный нуль, и логиты равны выходной проекции
  // нормированного эмбеддинга — и больше ничему. Тогда различие между float и
  // квантованной моделью может прийти только из таблицы.
  ModelConfig config;
  config.vocab_size = 96;
  config.d_model = 64;
  config.n_layers = 1;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 32;
  config.ffn_hidden = 128;
  config.init_std = 0.3f;
  config.validate();

  Model plain(config, 100);
  Model packed(config, 100);
  const auto zero_blocks = [](Model* model) {
    std::vector<llm::nn::NamedParameter> parameters = model->parameters();
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const std::string& name = parameters[i].name;
      if (name.find("attention.output") != std::string::npos ||
          name.find("mlp.down") != std::string::npos) {
        llm::Tensor& value = parameters[i].value->value();
        for (int64_t k = 0; k < value.numel(); ++k) {
          value.data()[k] = 0.0f;
        }
      }
    }
  };
  zero_blocks(&plain);
  zero_blocks(&packed);
  packed.pack_int8();

  const llm::autograd::NoGradGuard no_grad;
  const std::vector<int32_t> id(1, 7);
  const llm::Tensor expected = plain.forward_last(id, 1, 1, 0).value();
  const llm::Tensor actual = packed.forward_last(id, 1, 1, 0).value();
  LLM_CHECK_MSG(!bitwise_equal(expected, actual),
                "выход совпал с float до бита — таблица не квантована");
  LLM_CHECK_MSG(worst_difference(expected, actual) < 0.01 * spread_of(expected),
                "выход через квантованную таблицу ушёл от float");

  // И обратно: выдача изменяемых ссылок объявляет таблицу недействительной,
  // как и копии слоёв, — и модель снова считает по float до бита.
  packed.parameters();
  const llm::Tensor after = packed.forward_last(id, 1, 1, 0).value();
  LLM_CHECK_MSG(bitwise_equal(expected, after),
                "после parameters() таблица осталась квантованной");
}
