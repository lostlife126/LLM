// Экспорт обученной модели Gemma 1-4, Qwen2/Qwen2.5 или Qwen3 (.llmw) и .bpe.
//
// Запуск:
//   export_gguf <чекпоинт.llmw> <словарь.bpe> <выход.gguf>
//               [--quant f32|f16|q8_0|q4_0] [--name имя]
//
// По умолчанию квантование q8_0 (слои и эмбеддинги Q8_0; при q4_0 слои Q4_0,
// а эмбеддинги и выход — Q8_0). Полученный файл читается нашими
// gguf_info / import_gguf / gguf_generate, а словарь пишется как GGUF
// tokenizer.ggml.model = "gpt2" (байтовый BPE) — его понимает и llama.cpp,
// хотя точное правило нашего .bpe помечено отдельным ключом llm.bpe_pre и
// используется нашим токенизатором.

#include <cstdio>
#include <string>
#include <vector>

#include "core/check.h"
#include "serialize/gguf_export.h"
#include "serialize/gguf_writer.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

void print_usage(const char* program) {
  std::fprintf(stderr,
               "использование: %s <чекпоинт.llmw> <словарь.bpe> "
               "<выход.gguf> [--quant f32|f16|q8_0|q4_0] [--name имя]\n",
               program);
}

int run(const std::vector<std::string>& args) {
  if (args.size() < 4) {
    print_usage(args.empty() ? "export_gguf" : args[0].c_str());
    return 1;
  }
  std::vector<std::string> positional;
  llm::serialize::GgufQuant quant = llm::serialize::GgufQuant::kQ8_0;
  std::string name;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg == "--quant" && i + 1 < args.size()) {
      quant = llm::serialize::parse_gguf_quant(args[++i]);
    } else if (arg == "--name" && i + 1 < args.size()) {
      name = args[++i];
    } else if (arg == "--help" || arg == "-h") {
      print_usage(args[0].c_str());
      return 0;
    } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
      LLM_CHECK_MSG(false, "неизвестный ключ " << arg);
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() != 3) {
    print_usage(args[0].c_str());
    return 1;
  }

  const llm::serialize::GgufExportInfo info = llm::serialize::export_gguf(
      positional[0], positional[1], positional[2], quant, name);
  std::printf("экспортировано: %s\n", positional[2].c_str());
  std::printf("архитектура GGUF: %s\n", info.architecture.c_str());
  std::printf("квантование: %s\n", info.quant.c_str());
  std::printf("словарь: %lld токенов, %lld слияний (gpt2 BPE)\n",
              static_cast<long long>(info.vocab_size),
              static_cast<long long>(info.merge_count));
  std::printf("тензоров: %lld\n", static_cast<long long>(info.tensor_count));
  std::printf("размер файла: %llu байт\n",
              static_cast<unsigned long long>(info.file_bytes));
  return 0;
}

}  // namespace

#ifdef _WIN32
namespace {

std::string wide_to_utf8(const wchar_t* text) {
  if (text == nullptr) {
    return std::string();
  }
  const int needed =
      WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
  LLM_CHECK_MSG(needed > 0, "не удалось преобразовать аргумент в UTF-8");
  std::string out(static_cast<std::size_t>(needed), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text, -1, &out[0], needed, nullptr, nullptr);
  out.pop_back();
  return out;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  SetConsoleOutputCP(CP_UTF8);
  try {
    std::vector<std::string> args;
    args.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) {
      args.push_back(wide_to_utf8(argv[i]));
    }
    return run(args);
  } catch (const llm::CheckFailure& error) {
    std::fprintf(stderr, "\n%s\n", error.what());
    return 1;
  }
}
#else
int main(int argc, char** argv) {
  try {
    std::vector<std::string> args;
    args.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) {
      args.push_back(argv[i]);
    }
    return run(args);
  } catch (const llm::CheckFailure& error) {
    std::fprintf(stderr, "\n%s\n", error.what());
    return 1;
  }
}
#endif
