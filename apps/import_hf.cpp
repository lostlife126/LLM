// Перенос модели HuggingFace в наш формат.
//
// Запуск: import_hf <каталог модели | файл.gguf> <выход.llmw | выход.llmq>
//                   [окно]
//                   [int8-table] [mtp=<глубина>] [mtp-loss=<вес>]
//
// Расширение выхода выбирает формат:
//   .llmw — float-чекпоинт (4 байта на вес). Модель собирается в памяти целиком
//           во float, то есть нужно столько оперативной памяти, сколько весит
//           модель в float.
//   .llmq — квантованный чекпоинт (1.125 байта на вес). Модель собирается БЕЗ
//           float-матриц: каждая матрица квантуется на лету, пока читается из
//           файла HuggingFace. Пик памяти — порядка размера самого результата,
//           и это единственный способ превратить модель, которая не помещается
//           в память во float, во что-то запускаемое.
//
// Каталог — тот, что лежит в репозитории модели: config.json рядом с
// model.safetensors. Окно по умолчанию 512; брать объявленное моделью
// (max_position_embeddings бывает и 131072) незачем — маска и KV-кэш растут
// квадратом длины, а на веса окно не влияет.
//
// Программа ничего не додумывает. Любое расхождение с тем, что мы умеем, —
// это отказ с указанием поля или тензора, а не попытка загрузить как выйдет:
// модель, собранная из неверно понятых весов, работает и выдаёт связный
// текст, и отличить его от правильного по виду нельзя.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "args.h"
#include "core/check.h"
#include "nn/model.h"
#include "peak.h"
#include "serialize/checkpoint.h"
#include "serialize/gguf.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"

namespace {

bool ends_with(const std::string& text, const std::string& suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool exists(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  return file.good();
}

std::string join(const std::string& directory, const std::string& name) {
  if (directory.empty()) {
    return name;
  }
  if (directory[directory.size() - 1] == '/') {
    return directory + name;
  }
  return directory + "/" + name;
}

}  // namespace

namespace {

int run(int argc, char** argv);

}  // namespace

// Отказ здесь — это не сбой, а предусмотренный исход: каталог может оказаться
// не тем, модель — другого семейства, поле в config.json — незнакомым. Поэтому
// исключение ловится и печатается как сообщение, а не как «terminate called
// after throwing», за которым его ещё надо разглядеть.
//
// Остальные программы проекта так не делают: там на входе наши же файлы, и
// необработанное исключение с трассировкой полезнее.
int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const llm::CheckFailure& error) {
    std::fprintf(stderr, "\n%s\n", error.what());
    return 1;
  }
}

namespace {

int run(int argc, char** argv) {
  const char* const usage =
      "<каталог модели|файл.gguf> <выход.llmw|выход.llmq> [окно] [int8-table] "
      "[mtp=<глубина>] [mtp-loss=<вес>]";
  if (argc < 3) {
    std::fprintf(stderr, "использование: %s %s\n", argv[0], usage);
    return 1;
  }
  bench::expect_at_most(argc, 6, usage);
  const std::string directory = argv[1];
  const std::string output = argv[2];
  const int64_t max_seq_len =
      argc > 3 ? bench::parse_positive_int64(argv[3], "длина контекста") : 512;

  // Файл GGUF (llama.cpp): описание и веса в одном файле. Читаются llama,
  // qwen2 и qwen3; веса разворачиваются из блочных форматов ggml при чтении.
  const bool from_gguf = ends_with(directory, ".gguf");
  const std::string config_path = join(directory, "config.json");
  LLM_CHECK_MSG(from_gguf || exists(config_path),
                "в " << directory
                     << " нет config.json — это не каталог модели HuggingFace");

  // Веса лежат либо одним файлом, либо несколькими с индексом рядом. Если
  // есть и то и другое, берётся одиночный файл: он полон сам по себе, а
  // индекс в таком каталоге обычно остался от прежней раскладки.
  const std::string weights_path = join(directory, "model.safetensors");
  const std::string index_path =
      join(directory, "model.safetensors.index.json");
  const bool single = !from_gguf && exists(weights_path);
  const bool sharded = !from_gguf && !single && exists(index_path);
  LLM_CHECK_MSG(from_gguf || single || sharded,
                "в " << directory
                     << " нет ни model.safetensors, ни "
                        "model.safetensors.index.json");

  // Необязательные аргументы после окна — по приставке, в любом порядке:
  // int8-table, mtp=<глубина>, mtp-loss=<вес>. Модули MTP включаются только по
  // просьбе: для вывода они не нужны, а вес их потери, без которого модель с
  // модулем не собирается, мы не выбираем за вызывающего (для одного вывода
  // подойдёт любое положительное число).
  bool with_table = false;
  int64_t mtp_depth = 0;
  double mtp_loss = 0.0;
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "int8-table") {
      with_table = true;
    } else if (arg.compare(0, 4, "mtp=") == 0) {
      mtp_depth = bench::parse_positive_int64(argv[i] + 4, "глубина MTP");
    } else if (arg.compare(0, 9, "mtp-loss=") == 0) {
      mtp_loss = bench::parse_double(argv[i] + 9, "вес потери MTP");
    } else {
      LLM_CHECK_MSG(false, "аргумент '" << arg
                                        << "' неизвестен: ожидалось "
                                           "int8-table, mtp=<глубина> или "
                                           "mtp-loss=<вес>");
    }
  }
  LLM_CHECK_MSG((mtp_depth > 0) == (mtp_loss > 0.0),
                "mtp= и mtp-loss= задаются вместе: вес потери нужен, чтобы "
                "модель с модулем вообще собралась");

  std::unique_ptr<llm::serialize::GgufFile> gguf;
  if (from_gguf) {
    gguf.reset(new llm::serialize::GgufFile(
        llm::serialize::GgufFile::load(directory)));
  }
  llm::serialize::HfConfig config =
      from_gguf ? llm::serialize::read_gguf_config(*gguf, max_seq_len)
                : llm::serialize::read_hf_config(config_path, max_seq_len);
  if (mtp_depth > 0) {
    llm::serialize::request_mtp(&config, mtp_depth,
                                static_cast<float>(mtp_loss));
  }

  std::printf("модель: %s\n", config.architecture.empty()
                                  ? "(архитектура не указана)"
                                  : config.architecture.c_str());
  std::printf("форма: %s\n", config.model.to_string().c_str());
  std::printf("параметров: %lld\n",
              static_cast<long long>(config.model.parameter_count()));
  if (!config.ignored.empty()) {
    std::printf("поля config.json, не влияющие на вычисление: %zu\n",
                config.ignored.size());
  }
  std::fflush(stdout);

  const llm::serialize::SafeTensors file =
      from_gguf
          ? llm::serialize::gguf_tensors(*gguf, config)
          : (single ? llm::serialize::SafeTensors::load(weights_path)
                    : llm::serialize::SafeTensors::load_sharded(index_path));
  if (file.files().size() > 1) {
    std::printf("файлов весов: %zu\n", file.files().size());
  }
  std::printf("тензоров: %zu\n", file.size());
  for (std::size_t i = 0; i < file.metadata().size(); ++i) {
    std::printf("  %s: %s\n", file.metadata()[i].first.c_str(),
                file.metadata()[i].second.c_str());
  }
  std::fflush(stdout);

  // Зерно не важно: все веса будут перезаписаны. Важно, что модель создаётся
  // по прочитанной конфигурации, а не по какой-нибудь похожей.
  const bool quantized_output = ends_with(output, ".llmq");
  // int8-table квантует и таблицу эмбеддингов; без него она float. Он имеет
  // смысл только для .llmq: float-файл квантованной таблицы не хранит.
  LLM_CHECK_MSG(!with_table || quantized_output,
                "int8-table имеет смысл только для выхода .llmq");
  llm::nn::Model model(
      config.model, 1,
      !quantized_output ? llm::nn::WeightStorage::kFloat
                        : (with_table ? llm::nn::WeightStorage::kInt8WithTable
                                      : llm::nn::WeightStorage::kInt8Only));
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, config, &model);

  std::printf("перенесено тензоров: %lld, значений: %lld\n",
              static_cast<long long>(report.tensors_used),
              static_cast<long long>(report.values_copied));
  LLM_CHECK_MSG(report.values_copied == model.parameter_count(),
                "перенесено " << report.values_copied
                              << " значений, а у модели "
                              << model.parameter_count());

  if (!report.unused.empty()) {
    // Не ошибка, но сказать надо. Обычно это lm_head.weight у модели со
    // связанными эмбеддингами или таблица частот RoPE, которую мы считаем
    // сами. Всё остальное — повод разобраться.
    std::printf("тензоры файла, оставшиеся без применения (%zu):\n",
                report.unused.size());
    for (std::size_t i = 0; i < report.unused.size() && i < 16; ++i) {
      std::printf("  %s\n", report.unused[i].c_str());
    }
  }

  if (quantized_output) {
    const llm::nn::Model::WeightBytes bytes = model.weight_bytes();
    std::printf("веса в памяти: float %.1f МБ + квантованные %.1f МБ\n",
                static_cast<double>(bytes.float_bytes) / 1048576.0,
                static_cast<double>(bytes.quantized_bytes) / 1048576.0);
    llm::serialize::save_quantized_checkpoint(output, &model, 0);
  } else {
    llm::serialize::save_checkpoint(output, &model, 0);
  }
  std::printf("записано: %s\n", output.c_str());
  // Пик памяти за весь импорт: он, а не размер модели, решает, хватит ли машине
  // памяти. Печатается всегда, потому что для этой программы он и есть
  // результат, ради которого режим .llmq существует.
  const double peak = bench::peak_megabytes();
  if (peak >= 0.0) {
    std::printf("пик памяти процесса за импорт: %.1f МБ\n", peak);
  }

  if (config.eos_token_id >= 0) {
    std::printf("токен конца текста: %lld\n",
                static_cast<long long>(config.eos_token_id));
  }
  return 0;
}

}  // namespace
