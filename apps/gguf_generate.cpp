// Генерация текста Gemma 1-4, Qwen2/Qwen2.5 и Qwen3 прямо по GGUF.
//
// Запуск:
//   gguf_generate <модель.gguf> [затравка] [макс.токенов] [температура]
//                 [окно] [--system текст] [--raw] [--threads N]
//
// Веса не переводятся в float32 и не пишутся в .llmw: файл отображается в
// память, а умножения считаются по квантованным блокам Q4_0/Q8_0 (вектор на
// время умножения квантуется в Q8_0). Поэтому gemma:2b помещается в память
// машины, где float32-чекпоинт (~10 ГБ) не помещается.
//
// По умолчанию затравка собирается в шаблон чата из метаданных GGUF
// (tokenizer.chat_template): у Gemma 1/2/3 это
//   <start_of_turn>user\n{затравка}<end_of_turn>\n<start_of_turn>model\n,
// у Gemma 4 — свой формат ходов, у Qwen2/Qwen2.5/Qwen3 — ChatML
//   <|im_start|>user\n{затравка}<|im_end|>\n<|im_start|>assistant\n;
// <bos> добавляется один раз (у SentencePiece-моделей). --system задаёт
// системное сообщение, --raw отключает шаблон и подаёт затравку как есть.
// Температура 0 (по умолчанию) — жадный выбор, детерминированный ответ;
// больше нуля — обычное сэмплирование top-k/top-p.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/thread_pool.h"
#include "infer/gguf_runner.h"
#include "serialize/gguf.h"
#include "serialize/gguf_import.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/hf_tokenizer.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

void print_usage(const char* program) {
  std::fprintf(
      stderr,
      "использование: %s <модель.gguf> [затравка] [макс.токенов] "
      "[температура] [окно] [--system текст] [--raw] [--threads N]\n"
      "  макс.токенов по умолчанию 40, температура 0 — жадный выбор,\n"
      "  окно по умолчанию 512 (размер KV-кэша и максимум длины),\n"
      "  --system — системное сообщение (Gemma 4 и ChatML/Qwen; Gemma 3\n"
      "  приклеивает его к первому вопросу),\n"
      "  --raw — не применять шаблон чата из GGUF и подать затравку как есть.\n",
      program);
}

int run(const std::vector<std::string>& args) {
  if (args.empty()) {
    print_usage("gguf_generate");
    return 1;
  }
  std::string path;
  std::string prompt_text = "Привет";
  int64_t max_tokens = 40;
  float temperature = 0.0f;
  int64_t window = 512;
  bool raw = false;
  std::string system_text;
  int threads = 0;
  std::vector<std::string> positional;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg == "--raw") {
      raw = true;
    } else if (arg == "--system") {
      LLM_CHECK_MSG(i + 1 < args.size(), "--system требует текст");
      system_text = args[++i];
    } else if (arg == "--threads" && i + 1 < args.size()) {
      threads = std::atoi(args[++i].c_str());
      LLM_CHECK_MSG(threads > 0, "--threads должно быть положительным");
    } else if (arg == "--help" || arg == "-h") {
      print_usage(args[0].c_str());
      return 0;
    } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
      LLM_CHECK_MSG(false, "неизвестный ключ " << arg);
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.empty()) {
    print_usage(args[0].c_str());
    return 1;
  }
  path = positional[0];
  if (positional.size() > 1) {
    prompt_text = positional[1];
  }
  if (positional.size() > 2) {
    max_tokens = std::atoll(positional[2].c_str());
  }
  if (positional.size() > 3) {
    temperature = static_cast<float>(std::atof(positional[3].c_str()));
  }
  if (positional.size() > 4) {
    window = std::atoll(positional[4].c_str());
  }
  LLM_CHECK_MSG(positional.size() <= 5, "слишком много позиционных аргументов");
  LLM_CHECK_MSG(max_tokens >= 0, "число токенов отрицательно");
  LLM_CHECK_MSG(temperature >= 0.0f, "температура отрицательна");
  LLM_CHECK_MSG(window > 0, "окно должно быть положительным");
  LLM_CHECK_MSG(!(raw && !system_text.empty()),
                "--system несовместим с --raw");
  if (threads > 0) {
    llm::set_parallel_width(threads);
  }

  const llm::serialize::GgufFile file = llm::serialize::GgufFile::load(path);
  const llm::serialize::GgufConfig gguf_config =
      llm::serialize::read_gguf_config(file, window);
  const llm::HfTokenizer tokenizer =
      llm::serialize::tokenizer_from_gguf(file);
  llm::infer::GgufGemmaRunner runner =
      llm::infer::GgufGemmaRunner::load(file, window);
  const llm::nn::ModelConfig& config = runner.config();

  const std::string name = file.has_metadata("general.name")
                               ? file.get_string("general.name")
                               : std::string("(без имени)");
  std::printf("модель: %s\n", name.c_str());
  std::printf("форма: %s\n", config.to_string().c_str());
  std::printf("вес: %llu байт (mmap по GGUF, без перевода в float32)\n",
              static_cast<unsigned long long>(file.file_size()));
  const int64_t kv_bytes = config.n_layers * 2 * config.n_kv_heads *
                           config.max_seq_len * config.head_dim() *
                           static_cast<int64_t>(sizeof(float));
  std::printf("KV-кэш: %.1f МБ, словарь: %lld токенов\n",
              static_cast<double>(kv_bytes) / (1024.0 * 1024.0),
              static_cast<long long>(tokenizer.vocab_size()));

  std::string prompt_input = prompt_text;
  std::string template_label;
  if (!raw) {
    const std::string bos_text = tokenizer.sentencepiece() ? "<bos>" : "";
    llm::ChatTemplate chat_template =
        file.has_metadata("tokenizer.chat_template")
            ? llm::ChatTemplate::from_gguf(file, bos_text)
            : ((gguf_config.architecture == "qwen3" ||
                gguf_config.architecture == "qwen2" ||
                gguf_config.architecture == "qwen35")
                   ? llm::ChatTemplate::chatml()
                   : llm::ChatTemplate::from_text(std::string(), bos_text));
    std::vector<llm::ChatMessage> messages;
    if (!system_text.empty()) {
      llm::ChatMessage system_message;
      system_message.role = "system";
      system_message.content = system_text;
      messages.push_back(system_message);
    }
    llm::ChatMessage user_message;
    user_message.role = "user";
    user_message.content = prompt_text;
    messages.push_back(user_message);
    prompt_input = chat_template.render(messages, true);
    template_label = chat_template.kind_name();
  }
  std::vector<int32_t> prompt_ids = tokenizer.encode(prompt_input);
  // SentencePiece-токенизатор Gemma ожидает <bos> в начале; наш байтовый
  // BPE (.bpe, GGUF tokenizer.ggml.model="gpt2") обучался без <bos>, поэтому
  // добавляем его только для SentencePiece.
  if (tokenizer.sentencepiece()) {
    const int32_t bos = gguf_config.bos_token_id >= 0
                            ? gguf_config.bos_token_id
                            : tokenizer.token_id("<bos>");
    if (bos >= 0 && (prompt_ids.empty() || prompt_ids[0] != bos)) {
      prompt_ids.insert(prompt_ids.begin(), bos);
    }
  }
  if (prompt_ids.empty()) {
    LLM_CHECK_MSG(false, "затравка дала пустой набор токенов");
  }
  if (!raw && !system_text.empty()) {
    std::printf("система: \"%s\"\n", system_text.c_str());
  }
  const std::string prompt_note =
      raw ? std::string() : " (шаблон чата " + template_label + ")";
  std::printf("затравка%s: \"%s\" -> %zu токенов\n", prompt_note.c_str(),
              prompt_text.c_str(), prompt_ids.size());
  std::fflush(stdout);

  llm::infer::GgufGenerateOptions options;
  options.max_tokens = max_tokens;
  options.temperature = temperature;
  options.top_k = 40;
  options.top_p = 0.95f;
  options.seed = 2026;
  const auto add_stop = [&options](int32_t id) {
    if (id >= 0 &&
        std::find(options.stop_tokens.begin(), options.stop_tokens.end(), id) ==
            options.stop_tokens.end()) {
      options.stop_tokens.push_back(id);
    }
  };
  add_stop(gguf_config.eos_token_id);
  add_stop(tokenizer.token_id("<eos>"));
  add_stop(tokenizer.token_id("<end_of_turn>"));
  add_stop(tokenizer.token_id("<start_of_turn>"));
  // Gemma 4: конец хода и начало служебного блока.
  add_stop(tokenizer.token_id(std::string("<turn") + "|>"));
  add_stop(tokenizer.token_id(std::string("<") + "|turn>"));
  // Qwen ChatML: конец хода и конец текста.
  add_stop(tokenizer.token_id(std::string("<") + "|im_end|>"));
  add_stop(tokenizer.token_id(std::string("<") + "|endoftext|>"));


  if (temperature <= 0.0f) {
    std::printf("генерация: до %lld токенов, жадный выбор\n",
                static_cast<long long>(max_tokens));
  } else {
    std::printf("генерация: до %lld токенов, температура %.2f, top-k 40, "
                "top-p 0.95\n",
                static_cast<long long>(max_tokens),
                static_cast<double>(temperature));
  }
  std::fflush(stdout);

  const llm::infer::GgufGenerateResult result =
      llm::infer::generate_tokens(&runner, prompt_ids, options);
  const std::string answer = tokenizer.decode(result.tokens);

  std::printf("\n--- ответ ---\n");
  if (!answer.empty()) {
    std::fwrite(answer.data(), 1, answer.size(), stdout);
  }
  std::printf("\n--- время ---\n");
  const double prompt_seconds = std::max(result.prompt_seconds, 1e-9);
  std::printf("затравка: %zu ток. за %.3f с (%.2f ток/с)\n",
              prompt_ids.size(), result.prompt_seconds,
              static_cast<double>(prompt_ids.size()) / prompt_seconds);
  if (!result.tokens.empty()) {
    const double generation_seconds = std::max(result.generate_seconds, 1e-9);
    std::printf("генерация: %zu ток. за %.3f с (%.1f мс/ток, %.2f ток/с)\n",
                result.tokens.size(), result.generate_seconds,
                1000.0 * result.generate_seconds /
                    static_cast<double>(result.tokens.size()),
                static_cast<double>(result.tokens.size()) /
                    generation_seconds);
  } else {
    std::printf("генерация: 0 ток.\n");
  }
  std::printf("всего: %.3f с\n",
              result.prompt_seconds + result.generate_seconds);
  if (result.stopped_by_token) {
    std::printf("остановка: стоп-токен %d (\"%s\")\n", result.stop_token,
                tokenizer.decode(std::vector<int32_t>(1, result.stop_token))
                    .c_str());
  } else if (result.stopped_by_limit) {
    std::printf("остановка: достигнут лимит токенов\n");
  } else if (result.stopped_by_context) {
    std::printf("остановка: заполнено окно\n");
  }
  std::fflush(stdout);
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
  out.pop_back();  // завершающий ноль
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
