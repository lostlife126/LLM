// Что теряет генерация на квантованных весах — на ОБУЧЕННОМ чекпоинте.
//
// Модели со случайными весами для этого вопроса не годятся: у них нет ни
// осмысленных логитов, ни осмысленного «правильного» токена, и ошибка выходит
// иной, чем у обученной. Здесь берётся настоящий чекпоинт и те же проверочные
// токены, что видит обучение.
//
// Считается ровно тот путь, ради которого квантование заведено: декодирование
// ПО ОДНОМУ токену через KV-кэш. Обычный подсчёт потерь идёт пачкой, то есть по
// float (см. kInt8MaxRows в nn/model.h), и показал бы нулевую разницу, ничего
// не измерив. Метод — teacher forcing: на каждом шаге модели подаётся настоящий
// токен, а её предсказание следующего сравнивается с настоящим следующим.
//
// Сравниваются две копии одной модели: обычная и с квантованными весами.
//
// Запуск: ./quant_quality <чекпоинт.llmw> <словарь.bpe> <текст.txt> [окон]
//   окон — сколько проверочных окон взять (по умолчанию 4).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "args.h"
#include "autograd/node.h"
#include "core/check.h"
#include "data/dataset.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "tokenizer/bpe.h"

namespace {

std::string read_file(const std::string& path) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  LLM_CHECK_MSG(file != nullptr, "не удалось открыть " << path);
  std::string text;
  char buffer[65536];
  std::size_t count = 0;
  while ((count = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    text.append(buffer, count);
  }
  std::fclose(file);
  return text;
}

struct Decoded {
  // Логарифм вероятности настоящего следующего токена на каждом шаге.
  std::vector<double> log_probability;
  // Наибольший логит на каждом шаге и размах логитов — для оценки отклонения.
  std::vector<int32_t> argmax;
  std::vector<std::vector<float>> logits;
  double seconds = 0.0;
};

Decoded decode(const llm::nn::Model& model,
               const std::vector<std::vector<int32_t>>& windows) {
  Decoded result;
  const llm::autograd::NoGradGuard no_grad;
  llm::nn::KvCache cache(model.config(), 1);
  const auto begin = std::chrono::steady_clock::now();
  for (std::size_t w = 0; w < windows.size(); ++w) {
    cache.reset();
    const std::vector<int32_t>& window = windows[w];
    for (std::size_t t = 0; t + 1 < window.size(); ++t) {
      const std::vector<int32_t> step(1, window[t]);
      const llm::Tensor logits =
          model.forward_last(step, 1, 1, cache.length(), &cache).value();
      const int64_t vocab = logits.numel();
      // Логарифм softmax в double: это диагностика, а не путь модели.
      double maximum = logits.data()[0];
      int32_t best = 0;
      for (int64_t i = 1; i < vocab; ++i) {
        if (logits.data()[i] > maximum) {
          maximum = logits.data()[i];
          best = static_cast<int32_t>(i);
        }
      }
      double total = 0.0;
      for (int64_t i = 0; i < vocab; ++i) {
        total += std::exp(static_cast<double>(logits.data()[i]) - maximum);
      }
      const int32_t target = window[t + 1];
      result.log_probability.push_back(
          static_cast<double>(logits.data()[target]) - maximum -
          std::log(total));
      result.argmax.push_back(best);
      result.logits.push_back(
          std::vector<float>(logits.data(), logits.data() + vocab));
    }
  }
  result.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
          .count();
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  const char* const usage = "<чекпоинт.llmw> <словарь.bpe> <текст.txt> [окон]";
  if (argc < 4) {
    std::fprintf(stderr, "использование: %s %s\n", argv[0], usage);
    return 1;
  }
  bench::expect_at_most(argc, 4, usage);
  const int64_t window_count =
      argc > 4 ? bench::parse_positive_int64(argv[4], "число окон") : 4;

  const llm::nn::ModelConfig config = llm::serialize::read_config(argv[1]);
  const llm::Bpe tokenizer = llm::Bpe::load(argv[2]);
  const std::string text = read_file(argv[3]);
  const llm::data::TokenDataset dataset =
      llm::data::TokenDataset::from_text(text, tokenizer, 0.1);

  const int64_t seq = config.max_seq_len;
  const int64_t available = dataset.validation_batch_count(1, seq);
  LLM_CHECK_MSG(available > 0, "проверочная часть короче одного окна");
  const int64_t used = window_count < available ? window_count : available;
  std::vector<std::vector<int32_t>> windows;
  for (int64_t i = 0; i < used; ++i) {
    windows.push_back(dataset.validation_batch(1, seq, i));
  }

  llm::nn::Model plain(config, 0);
  llm::serialize::load_checkpoint(argv[1], &plain);
  plain.prepare_inference();
  llm::nn::Model quantized(config, 0);
  llm::serialize::load_checkpoint(argv[1], &quantized);
  const int64_t bytes = quantized.pack_int8();

  // Третья модель: без float-весов вовсе, и таблица эмбеддингов тоже
  // квантована. Это единственный способ узнать, чего стоит квантовать таблицу:
  // ошибка на входе попадает во все слои, и её цену нельзя вывести из цены
  // квантования отдельных матриц.
  llm::nn::Model tabled(config, 0, llm::nn::WeightStorage::kInt8WithTable);
  llm::serialize::load_checkpoint(argv[1], &tabled);

  // Четыре разряда: копия рядом с float-весом (pack_int4) и модель без
  // float-матриц (kInt4Only), в которую тот же float-чекпоинт читается с
  // квантованием на лету. Обе считают одним ядром и от одних и тех же весов;
  // разница между ними — только в таблице эмбеддингов у связанной головы и в
  // пороге строк, а при потокенном декодировании порогов не пересекают.
  llm::nn::Model four(config, 0);
  llm::serialize::load_checkpoint(argv[1], &four);
  const int64_t four_bytes = four.pack_int4();
  llm::nn::Model four_only(config, 0, llm::nn::WeightStorage::kInt4Only);
  llm::serialize::load_checkpoint(argv[1], &four_only);

  const Decoded a = decode(plain, windows);
  const Decoded b = decode(quantized, windows);
  const Decoded c = decode(tabled, windows);
  const Decoded d4 = decode(four, windows);
  const Decoded e4 = decode(four_only, windows);
  const std::size_t steps = a.log_probability.size();

  // Сравнение одной модели с обычной: разница потерь с парной стандартной
  // ошибкой, доля совпавших наибольших логитов и худшее отклонение логита.
  //
  // Ошибка РАЗНИЦЫ парная: на каждом шаге обе модели предсказывают один и тот
  // же токен, и сравнивать надо разности по шагам, а не две средних со своими
  // разбросами — иначе разброс самих токенов, на порядки больший, чем разница,
  // скрыл бы её. Без этого числа слова «в пределах шума» были бы ощущением, а
  // не измерением.
  struct Comparison {
    double loss = 0.0;
    double difference = 0.0;
    double standard_error = 0.0;
    std::size_t agree = 0;
    double worst = 0.0;
  };
  const auto compare = [&](const Decoded& other) {
    Comparison result;
    double base = 0.0;
    for (std::size_t i = 0; i < steps; ++i) {
      base -= a.log_probability[i];
      result.loss -= other.log_probability[i];
      result.agree += a.argmax[i] == other.argmax[i] ? 1 : 0;
      float low = a.logits[i][0];
      float high = a.logits[i][0];
      double error = 0.0;
      for (std::size_t j = 0; j < a.logits[i].size(); ++j) {
        low = std::fmin(low, a.logits[i][j]);
        high = std::fmax(high, a.logits[i][j]);
        error =
            std::fmax(error, std::fabs(a.logits[i][j] - other.logits[i][j]));
      }
      result.worst = std::fmax(result.worst, error / (high - low));
    }
    base /= static_cast<double>(steps);
    result.loss /= static_cast<double>(steps);
    result.difference = result.loss - base;
    double sum_squares = 0.0;
    for (std::size_t i = 0; i < steps; ++i) {
      const double d = -other.log_probability[i] + a.log_probability[i];
      sum_squares += (d - result.difference) * (d - result.difference);
    }
    result.standard_error =
        std::sqrt(sum_squares / static_cast<double>(steps - 1)) /
        std::sqrt(static_cast<double>(steps));
    return result;
  };
  double loss_plain = 0.0;
  for (std::size_t i = 0; i < steps; ++i) {
    loss_plain -= a.log_probability[i];
  }
  loss_plain /= static_cast<double>(steps);
  const Comparison with_copy = compare(b);
  const Comparison with_table = compare(c);
  const Comparison with_four = compare(d4);
  const Comparison with_four_only = compare(e4);

  std::printf("модель: %s\n", config.to_string().c_str());
  std::printf("проверочных окон %lld по %lld токенов, предсказаний %zu\n",
              static_cast<long long>(used), static_cast<long long>(seq), steps);
  std::printf("потери обычной модели: %.4f nat, перплексия %.2f\n", loss_plain,
              std::exp(loss_plain));
  const auto print = [&](const char* label, const Comparison& r) {
    std::printf(
        "%-26s разница потерь %+.4f (± %.4f)  argmax %5.1f%%  логит до "
        "%.2f%% размаха\n",
        label, r.difference, r.standard_error,
        100.0 * static_cast<double>(r.agree) / static_cast<double>(steps),
        100.0 * r.worst);
  };
  print("матрицы квантованы:", with_copy);
  print("и таблица квантована:", with_table);
  print("четыре разряда (q4):", with_four);
  print("q4 без float-матриц:", with_four_only);
  std::printf(
      "скорость:      обычные %.0f ток/с  квантованные %.0f ток/с (%.2fx)  "
      "с таблицей %.0f ток/с (%.2fx)\n",
      static_cast<double>(steps) / a.seconds,
      static_cast<double>(steps) / b.seconds, a.seconds / b.seconds,
      static_cast<double>(steps) / c.seconds, a.seconds / c.seconds);
  std::printf(
      "скорость q4:   копия %.0f ток/с (%.2fx)  без float-матриц %.0f ток/с "
      "(%.2fx); копии q4 заняли %lld байт\n",
      static_cast<double>(steps) / d4.seconds, a.seconds / d4.seconds,
      static_cast<double>(steps) / e4.seconds, a.seconds / e4.seconds,
      static_cast<long long>(four_bytes));
  const llm::nn::Model::WeightBytes table_bytes = tabled.weight_bytes();
  std::printf("квантованные копии весов заняли %lld байт сверх обычных\n",
              static_cast<long long>(bytes));
  std::printf(
      "модель без float-весов с таблицей: float %.1f МБ + квантованные %.1f "
      "МБ\n",
      static_cast<double>(table_bytes.float_bytes) / 1048576.0,
      static_cast<double>(table_bytes.quantized_bytes) / 1048576.0);
  return 0;
}
