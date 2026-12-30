// Дообучение низкоранговыми адаптерами.
//
// Берёт обученную модель, замораживает её веса, навешивает адаптеры и
// приспосабливает к новому корпусу. Для сравнения тот же прогон делается
// полным дообучением — чтобы разница в числе обучаемых параметров и в
// результате была видна, а не заявлена (ключ --lora-only отключает сравнение).
//
// Запуск:
//   finetune <чекпоинт.llmw> <словарь.bpe> <новый_корпус.txt> [шагов]
//            [--steps N] [--rank R] [--alpha A]
//            [--targets q,k,v,o,ffn|all] [--out файл.llmw]
//            [--gguf файл.gguf] [--quant f32|f16|q8_0|q4_0]
//            [--prompt "текст"] [--lora-only]
//
// После обучения LoRA адаптеры вплавляются в веса (merge_lora); итоговую
// модель можно сохранить в .llmw (--out) и/или экспортировать в GGUF (--gguf,
// архитектуры Gemma 1-4, Qwen2/Qwen2.5 и Qwen3). Без --out/--gguf программа,
// как и раньше, только
// показывает метрики и пример генерации.

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "read_file.h"
#include "core/check.h"
#include "data/dataset.h"
#include "infer/generate.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "serialize/gguf_export.h"
#include "serialize/gguf_writer.h"
#include "tokenizer/bpe.h"
#include "train/trainer.h"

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
      "использование: %s <чекпоинт.llmw> <словарь.bpe> <новый_корпус.txt> "
      "[шагов]\n"
      "  [--steps N] [--rank R] [--alpha A]\n"
      "  [--targets q,k,v,o,ffn|all] [--out файл.llmw]\n"
      "  [--gguf файл.gguf] [--quant f32|f16|q8_0|q4_0]\n"
      "  [--prompt \"текст\"] [--lora-only]\n",
      program);
}

std::string lower_ascii(const std::string& text) {
  std::string out = text;
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<char>(
        std::tolower(static_cast<unsigned char>(out[i])));
  }
  return out;
}

std::string trim_spaces(const std::string& text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end &&
         std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
    ++begin;
  }
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
    --end;
  }
  return text.substr(begin, end - begin);
}

// Разбор --targets: список проекций через запятую или плюс. Пустая строка —
// поведение LoraConfig по умолчанию (q+v).
void configure_targets(const std::string& spec, llm::nn::LoraConfig* lora) {
  lora->attention_query = false;
  lora->attention_key = false;
  lora->attention_value = false;
  lora->attention_output = false;
  lora->ffn = false;
  if (spec.empty()) {
    lora->attention_query = true;
    lora->attention_value = true;
    return;
  }
  bool any = false;
  std::size_t start = 0;
  while (start <= spec.size()) {
    std::size_t end = spec.find_first_of(",+", start);
    if (end == std::string::npos) {
      end = spec.size();
    }
    const std::string token = lower_ascii(trim_spaces(spec.substr(start, end - start)));
    if (!token.empty()) {
      if (token == "q" || token == "query") {
        lora->attention_query = true;
      } else if (token == "k" || token == "key") {
        lora->attention_key = true;
      } else if (token == "v" || token == "value") {
        lora->attention_value = true;
      } else if (token == "o" || token == "output") {
        lora->attention_output = true;
      } else if (token == "ffn" || token == "mlp") {
        lora->ffn = true;
      } else if (token == "all") {
        lora->attention_query = true;
        lora->attention_key = true;
        lora->attention_value = true;
        lora->attention_output = true;
        lora->ffn = true;
      } else {
        LLM_CHECK_MSG(false, "неизвестная цель адаптера \""
                                 << token
                                 << "\"; доступны q, k, v, o, ffn, all");
      }
      any = true;
    }
    if (end == spec.size()) {
      break;
    }
    start = end + 1;
  }
  LLM_CHECK_MSG(any, "в --targets не выбрано ни одной проекции");
}

std::string targets_string(const llm::nn::LoraConfig& lora) {
  std::string out;
  if (lora.attention_query) {
    out += out.empty() ? "q" : "+q";
  }
  if (lora.attention_key) {
    out += out.empty() ? "k" : "+k";
  }
  if (lora.attention_value) {
    out += out.empty() ? "v" : "+v";
  }
  if (lora.attention_output) {
    out += out.empty() ? "o" : "+o";
  }
  if (lora.ffn) {
    out += out.empty() ? "ffn" : "+ffn";
  }
  return out;
}

void show_sample(llm::nn::Model* model, const llm::Bpe& tokenizer,
                 const std::string& prompt_text) {
  llm::infer::GenerateConfig config;
  config.max_tokens = 60;
  config.sampler.temperature = 0.6f;
  config.sampler.top_k = 40;
  config.sampler.seed = 5;

  const std::vector<int32_t> prompt = tokenizer.encode(prompt_text);
  const llm::infer::GenerateResult result =
      llm::infer::generate(model, prompt, config);
  std::printf("    %s%s\n", prompt_text.c_str(),
              tokenizer.decode(result.tokens).c_str());
}

int run(const std::vector<std::string>& args) {
  if (args.empty()) {
    print_usage("finetune");
    return 1;
  }
  std::vector<std::string> positional;
  int64_t steps = 0;
  bool steps_set = false;
  int64_t rank = 8;
  float alpha = 16.0f;
  bool alpha_set = false;
  std::string targets;
  bool targets_set = false;
  std::string out_path;
  std::string gguf_path;
  llm::serialize::GgufQuant quant = llm::serialize::GgufQuant::kQ8_0;
  bool quant_set = false;
  std::string prompt = "void ";
  bool lora_only = false;

  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(args[0].c_str());
      return 0;
    } else if (arg == "--lora-only") {
      lora_only = true;
    } else if (arg == "--steps" && i + 1 < args.size()) {
      steps = std::atoll(args[++i].c_str());
      steps_set = true;
    } else if (arg == "--rank" && i + 1 < args.size()) {
      rank = std::atoll(args[++i].c_str());
    } else if (arg == "--alpha" && i + 1 < args.size()) {
      alpha = static_cast<float>(std::atof(args[++i].c_str()));
      alpha_set = true;
    } else if (arg == "--targets" && i + 1 < args.size()) {
      targets = args[++i];
      targets_set = true;
    } else if (arg == "--out" && i + 1 < args.size()) {
      out_path = args[++i];
    } else if (arg == "--gguf" && i + 1 < args.size()) {
      gguf_path = args[++i];
    } else if (arg == "--quant" && i + 1 < args.size()) {
      quant = llm::serialize::parse_gguf_quant(args[++i]);
      quant_set = true;
    } else if (arg == "--prompt" && i + 1 < args.size()) {
      prompt = args[++i];
    } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
      LLM_CHECK_MSG(false, "неизвестный или неполный ключ " << arg);
    } else {
      positional.push_back(arg);
    }
  }

  if (positional.size() < 3) {
    print_usage(args[0].c_str());
    return 1;
  }
  LLM_CHECK_MSG(positional.size() <= 4,
                "слишком много позиционных аргументов");
  const std::string checkpoint_path = positional[0];
  const std::string vocab_path = positional[1];
  const std::string target_path = positional[2];
  if (!steps_set && positional.size() > 3) {
    steps = std::atoll(positional[3].c_str());
    steps_set = true;
  }
  if (!steps_set) {
    steps = 500;
  }
  LLM_CHECK_MSG(steps > 0, "число шагов должно быть положительным");
  LLM_CHECK_MSG(rank > 0, "ранг LoRA должен быть положительным");
  if (!alpha_set) {
    alpha = 16.0f;
  }
  LLM_CHECK_MSG(alpha > 0.0f, "alpha LoRA должна быть положительной");
  LLM_CHECK_MSG(!quant_set || !gguf_path.empty(),
                "ключ --quant имеет смысл только вместе с --gguf");
  if (!out_path.empty()) {
    LLM_CHECK_MSG(out_path != checkpoint_path,
                  "нельзя сохранить результат поверх исходного чекпоинта: "
                  "укажите другой --out");
  }

  const llm::Bpe tokenizer = llm::Bpe::load(vocab_path);
  const llm::nn::ModelConfig config =
      llm::serialize::read_config(checkpoint_path);
  const llm::data::TokenDataset target = llm::data::TokenDataset::from_text(
      bench::read_file(target_path), tokenizer, 0.1);

  std::printf("модель: %s\n", config.to_string().c_str());
  std::printf("новый корпус: %lld обучающих токенов, %lld проверочных\n\n",
              static_cast<long long>(target.train_size()),
              static_cast<long long>(target.validation_size()));
  if (target.validation_batch_count(16, config.max_seq_len) == 0) {
    std::printf(
        "ВНИМАНИЕ: проверочная часть корпуса (%lld токенов) меньше одного "
        "батча %lld x %lld; проверочные потери ниже будут показаны как "
        "0.0000, это отсутствие данных, а не качество.\n",
        static_cast<long long>(target.validation_size()),
        static_cast<long long>(16), static_cast<long long>(config.max_seq_len));
  }

  // Отправная точка: обученная модель на чужом для неё корпусе.
  {
    llm::nn::Model model(config, 0);
    llm::serialize::load_checkpoint(checkpoint_path, &model);
    const float loss =
        llm::train::evaluate(&model, target, 16, config.max_seq_len, 16);
    std::printf("до дообучения: потери на новом корпусе %.4f\n", loss);
    std::printf("  что пишет:\n");
    show_sample(&model, tokenizer, prompt);
  }

  llm::nn::LoraConfig lora;
  lora.rank = rank;
  lora.alpha = alpha;
  if (targets_set) {
    configure_targets(targets, &lora);
  }

  llm::train::TrainConfig train_config;
  train_config.steps = steps;
  train_config.batch_size = 16;
  train_config.warmup_steps = steps / 20 + 1;
  train_config.log_every = 0;
  train_config.eval_batches = 16;
  train_config.verbose = false;

  // Дообучение адаптерами.
  {
    llm::nn::Model model(config, 0);
    llm::serialize::load_checkpoint(checkpoint_path, &model);

    model.enable_lora(lora);

    llm::train::TrainConfig lora_config = train_config;
    // Адаптерам нужна большая скорость: их вклад умножается на alpha / rank, а
    // сама матрица B стартует с нуля.
    lora_config.max_learning_rate = 3e-3f;
    const llm::train::TrainReport report =
        llm::train::train(&model, target, lora_config);

    std::printf(
        "\nLoRA (ранг %lld, alpha %.1f, цели %s): обучаемых %lld из %lld "
        "(%.2f%%), потери %.4f, %.1f мин\n",
        static_cast<long long>(lora.rank), static_cast<double>(lora.alpha),
        targets_string(lora).c_str(),
        static_cast<long long>(model.trainable_parameter_count()),
        static_cast<long long>(model.parameter_count()),
        100.0 * static_cast<double>(model.trainable_parameter_count()) /
            static_cast<double>(model.parameter_count()),
        report.final_validation_loss, report.seconds / 60.0);
    model.merge_lora();
    if (!out_path.empty()) {
      llm::serialize::save_checkpoint(out_path, &model, steps);
      std::printf("  сохранено: %s (шаг %lld)\n", out_path.c_str(),
                  static_cast<long long>(steps));
    }
    if (!gguf_path.empty()) {
      const llm::serialize::GgufExportInfo info =
          llm::serialize::export_gguf_model(&model, tokenizer, gguf_path,
                                            quant, std::string());
      std::printf(
          "  GGUF: %s (архитектура %s, квантование %s, тензоров %lld, "
          "%lld байт)\n",
          gguf_path.c_str(), info.architecture.c_str(), info.quant.c_str(),
          static_cast<long long>(info.tensor_count),
          static_cast<long long>(info.file_bytes));
    }
    if (out_path.empty() && gguf_path.empty()) {
      std::printf("  (результат не сохранён: укажите --out и/или --gguf)\n");
    }
    std::printf("  что пишет:\n");
    show_sample(&model, tokenizer, prompt);
  }

  if (lora_only) {
    return 0;
  }

  // Полное дообучение — для сравнения.
  {
    llm::nn::Model model(config, 0);
    llm::serialize::load_checkpoint(checkpoint_path, &model);

    llm::train::TrainConfig full_config = train_config;
    full_config.max_learning_rate = 3e-4f;
    const llm::train::TrainReport report =
        llm::train::train(&model, target, full_config);

    std::printf(
        "\nполное дообучение: обучаемых %lld (100%%), потери %.4f, "
        "%.1f мин\n",
        static_cast<long long>(model.trainable_parameter_count()),
        report.final_validation_loss, report.seconds / 60.0);
    std::printf("  что пишет:\n");
    show_sample(&model, tokenizer, prompt);
  }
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
