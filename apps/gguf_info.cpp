// Просмотр файла GGUF (llama.cpp / Ollama).
//
// Запуск:
//   gguf_info <файл.gguf> [--tensor <имя>] [--config [окно]]
//             [--encode "текст"] [--encode-file <файл>]
//
// Без ключей печатает заголовок, метаданные и список тензоров, не читая их
// данные. С --tensor читает и деквантует указанный тензор в float32 и печатает
// его форму и несколько первых значений. С --config разбирает метаданные в
// конфигурацию модели (окно по умолчанию 512, как у import_gguf). С --encode
// кодирует текст словарём из метаданных и печатает номера токенов и обратно
// декодированную строку — проверка токенизатора без загрузки весов.
// --encode-file делает то же для каждой строки UTF-8-файла (по одной текстовой
// строке на вход) за один разбор словаря; печатает строки "токены <номер>: ...".

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "core/check.h"
#include "serialize/gguf.h"
#include "serialize/gguf_import.h"
#include "tokenizer/hf_tokenizer.h"

namespace {

void print_usage(const char* program) {
  std::fprintf(stderr,
               "использование: %s <файл.gguf> [--tensor <имя>] "
               "[--config [окно]] [--encode \"текст\"] "
               "[--encode-file <файл>]\n",
               program);
}

int run(int argc, char** argv) {
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }
  const std::string path = argv[1];
  std::string tensor_name;
  std::string encode_text;
  std::string encode_file;
  bool do_encode = false;
  bool show_config = false;
  int64_t window = 512;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--tensor" && i + 1 < argc) {
      tensor_name = argv[++i];
    } else if (arg == "--encode" && i + 1 < argc) {
      do_encode = true;
      encode_text = argv[++i];
    } else if (arg == "--encode-file" && i + 1 < argc) {
      encode_file = argv[++i];
    } else if (arg == "--config") {
      show_config = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        window = std::atoll(argv[++i]);
        LLM_CHECK_MSG(window > 0, "окно должно быть положительным");
      }
    } else {
      print_usage(argv[0]);
      return 1;
    }
  }

  const llm::serialize::GgufFile file = llm::serialize::GgufFile::load(path);
  std::printf("файл: %s\n", path.c_str());
  std::printf("версия GGUF: %u, выравнивание: %llu, файл: %llu байт\n",
              file.version(),
              static_cast<unsigned long long>(file.alignment()),
              static_cast<unsigned long long>(file.file_size()));
  std::printf("данные начинаются со смещения %llu\n",
              static_cast<unsigned long long>(file.data_offset()));

  const std::vector<std::pair<std::string, llm::serialize::GgufValue>>&
      metadata = file.metadata();
  std::printf("\nметаданных: %zu\n", metadata.size());
  for (std::size_t i = 0; i < metadata.size(); ++i) {
    std::printf("  %s = %s\n", metadata[i].first.c_str(),
                metadata[i].second.summary().c_str());
  }

  const std::vector<llm::serialize::GgufTensorInfo>& tensors = file.tensors();
  std::printf("\nтензоров: %zu\n", tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const llm::serialize::GgufTensorInfo& info = tensors[i];
    std::printf("  %-40s %-8s dims=[", info.name.c_str(),
                llm::serialize::gguf_type_name(info.type).c_str());
    for (std::size_t d = 0; d < info.dims.size(); ++d) {
      std::printf("%s%llu", d == 0 ? "" : ",",
                  static_cast<unsigned long long>(info.dims[d]));
    }
    std::printf("] элементов=%llu байт=%llu\n",
                static_cast<unsigned long long>(info.numel()),
                static_cast<unsigned long long>(info.nbytes()));
  }

  if (!tensor_name.empty()) {
    const llm::serialize::GgufTensorInfo& info = file.tensor(tensor_name);
    std::printf("\nчтение тензора %s (%s)...\n", tensor_name.c_str(),
                llm::serialize::gguf_type_name(info.type).c_str());
    const llm::Tensor value = file.read_tensor(tensor_name);
    const llm::Tensor dense = value.contiguous();
    double min_value = dense.numel() > 0 ? dense.data()[0] : 0.0;
    double max_value = min_value;
    double sum = 0.0;
    for (int64_t k = 0; k < dense.numel(); ++k) {
      const double v = dense.data()[k];
      LLM_CHECK_MSG(std::isfinite(v) || std::isnan(v) || std::isinf(v),
                    "неожиданное значение");
      min_value = std::min(min_value, v);
      max_value = std::max(max_value, v);
      sum += v;
    }
    std::printf("форма: %s, min=%.6g, max=%.6g, mean=%.6g\n",
                dense.shape().to_string().c_str(), min_value, max_value,
                dense.numel() > 0 ? sum / static_cast<double>(dense.numel())
                                  : 0.0);
    const int64_t shown = std::min<int64_t>(dense.numel(), 8);
    std::printf("первые значения:");
    for (int64_t k = 0; k < shown; ++k) {
      std::printf(" %.6g", dense.data()[k]);
    }
    std::printf("\n");
  }

  if (show_config) {
    const llm::serialize::GgufConfig config =
        llm::serialize::read_gguf_config(file, window);
    std::printf("\nконфигурация модели:\n");
    std::printf("  архитектура: %s\n", config.architecture.c_str());
    if (!config.name.empty()) {
      std::printf("  имя: %s\n", config.name.c_str());
    }
    std::printf("  форма: %s\n", config.model.to_string().c_str());
    std::printf("  параметров: %lld\n",
                static_cast<long long>(config.model.parameter_count()));
    std::printf("  окно: %lld (объявлено моделью %lld)\n",
                static_cast<long long>(config.model.max_seq_len),
                static_cast<long long>(config.context_length));
    std::printf("  bos=%d eos=%d pad=%d unk=%d\n", config.bos_token_id,
                config.eos_token_id, config.pad_token_id, config.unk_token_id);
  }

  if (do_encode) {
    const llm::HfTokenizer tokenizer =
        llm::serialize::tokenizer_from_gguf(file);
    const std::vector<int32_t> ids = tokenizer.encode(encode_text);
    std::printf("\nтокенизатор: словарь %lld токенов\n",
                static_cast<long long>(tokenizer.vocab_size()));
    std::printf("кодирование (%zu байт):\n  токены:", encode_text.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::printf(" %d", ids[i]);
    }
    std::printf("\n  декодировано: %s\n", tokenizer.decode(ids).c_str());
  }

  if (!encode_file.empty()) {
    std::ifstream input(encode_file.c_str(), std::ios::binary);
    LLM_CHECK_MSG(input.good(),
                  "не удалось открыть файл для --encode-file: "
                      << encode_file);
    const llm::HfTokenizer tokenizer =
        llm::serialize::tokenizer_from_gguf(file);
    std::string line;
    std::size_t number = 0;
    while (std::getline(input, line)) {
      if (!line.empty() && line[line.size() - 1] == '\r') {
        line.erase(line.size() - 1);
      }
      const std::vector<int32_t> ids = tokenizer.encode(line);
      std::printf("токены %zu:", number);
      for (std::size_t i = 0; i < ids.size(); ++i) {
        std::printf(" %d", ids[i]);
      }
      std::printf("\n");
      ++number;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const llm::CheckFailure& error) {
    std::fprintf(stderr, "\n%s\n", error.what());
    return 1;
  }
}
