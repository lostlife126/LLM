// Оценка сохранённого чекпоинта на проверочной части корпуса без обучения.
//
// Нужна для протокольных проверок: позволяет заново измерить готовые
// чекпоинты (например, замороженного референса) на полной валидации
// (`eval_batches < 0`), не переобучая их и не меняя исходные файлы.
//
// Запуск:
//   eval_checkpoint <корпус.txt> <словарь.bpe> <чекпоинт.llmw>
//                   [батч=16] [seq=64] [eval_batches=-1] [out.json]

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "read_file.h"
#include "data/dataset.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "tokenizer/bpe.h"
#include "train/trainer.h"

namespace {

std::string json_escape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 8);
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c != '\r') {
      out.push_back(c);
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "использование: %s <корпус.txt> <словарь.bpe> "
                 "<чекпоинт.llmw> [батч=16] [seq=64] [eval_batches=-1] "
                 "[out.json]\n",
                 argv[0]);
    return 1;
  }
  const std::string corpus_path = argv[1];
  const std::string vocab_path = argv[2];
  const std::string checkpoint_path = argv[3];
  const int64_t batch = argc > 4 ? std::atoll(argv[4]) : 16;
  const int64_t seq = argc > 5 ? std::atoll(argv[5]) : 64;
  const int64_t eval_batches = argc > 6 ? std::atoll(argv[6]) : -1;
  const std::string out_path = argc > 7 ? argv[7] : std::string();

  const llm::Bpe tokenizer = llm::Bpe::load(vocab_path);
  const std::string text = bench::read_file(corpus_path);
  const llm::data::TokenDataset full =
      llm::data::TokenDataset::from_text(text, tokenizer, 0.1,
                                         bench::env_test_fraction());
  // LLM_EVAL_SPLIT=test оценивает отложенную тестовую часть. Её открывают
  // один раз в конце, когда все решения уже приняты по проверочной.
  const char* split_env = std::getenv("LLM_EVAL_SPLIT");
  const std::string split =
      split_env != nullptr && *split_env != '\0' ? split_env : "validation";
  if (split != "validation" && split != "test") {
    std::fprintf(stderr, "LLM_EVAL_SPLIT='%s': нужно validation или test\n",
                 split.c_str());
    return 1;
  }
  if (split == "test" && full.test_size() == 0) {
    std::fprintf(stderr,
                 "LLM_EVAL_SPLIT=test, но тестовой части нет: задайте "
                 "LLM_TEST_FRACTION так же, как при обучении\n");
    return 1;
  }
  const llm::data::TokenDataset dataset =
      split == "test" ? full.with_test_as_validation() : full;
  std::printf("split: %s\n", split.c_str());

  const llm::nn::ModelConfig config =
      llm::serialize::read_config(checkpoint_path);
  llm::nn::Model model(config, 0);
  const int64_t step = llm::serialize::load_checkpoint(checkpoint_path, &model);

  std::vector<int32_t> token_bytes(static_cast<std::size_t>(config.vocab_size));
  for (int32_t id = 0; id < config.vocab_size; ++id) {
    token_bytes[static_cast<std::size_t>(id)] =
        static_cast<int32_t>(tokenizer.token_bytes(id).size());
  }

  const llm::train::ValidationSummary summary = llm::train::evaluate_detailed(
      &model, dataset, batch, seq, eval_batches, token_bytes);
  if (summary.batches == 0) {
    std::fprintf(stderr,
                 "в проверочной части корпуса (%lld токенов) нет ни одного "
                 "батча %lld x %lld: оценивать нечего (иначе вышли бы потери "
                 "0 и ppl 1). Возьмите корпус побольше или меньшие batch/seq.\n",
                 static_cast<long long>(dataset.validation_size()),
                 static_cast<long long>(batch), static_cast<long long>(seq));
    return 1;
  }
  const float gain = summary.loss_by_quarter.size() == 4
                         ? summary.loss_by_quarter[0] - summary.loss_by_quarter[3]
                         : 0.0f;
  const double ppl = std::exp(static_cast<double>(summary.loss));

  std::printf("checkpoint: %s\n", checkpoint_path.c_str());
  std::printf("step: %lld\n", static_cast<long long>(step));
  std::printf("batches: %lld\n", static_cast<long long>(summary.batches));
  std::printf("tokens_evaluated: %lld\n",
              static_cast<long long>(summary.tokens));
  std::printf("loss: %.6f\n", summary.loss);
  std::printf("ppl: %.4f\n", ppl);
  std::printf("accuracy: %.5f\n", summary.accuracy);
  std::printf("top5_accuracy: %.5f\n", summary.top5_accuracy);
  std::printf("mrr: %.5f\n", summary.mrr);
  std::printf("bpb: %.5f\n", summary.bits_per_byte);
  std::printf("ece: %.5f\n", summary.ece);
  std::printf("context_gain: %.5f\n", gain);
  std::printf("seconds: %.2f\n", summary.seconds);

  if (!out_path.empty()) {
    std::ofstream out(out_path.c_str(), std::ios::binary);
    if (!out.good()) {
      std::fprintf(stderr, "не удалось открыть %s\n", out_path.c_str());
      return 1;
    }
    out.precision(9);
    out << "{\n";
    out << "  \"checkpoint\": \"" << json_escape(checkpoint_path) << "\",\n";
    out << "  \"split\": \"" << split << "\",\n";
    out << "  \"step\": " << step << ",\n";
    out << "  \"batches\": " << summary.batches << ",\n";
    out << "  \"tokens_evaluated\": " << summary.tokens << ",\n";
    out << "  \"loss\": " << summary.loss << ",\n";
    out << "  \"ppl\": " << ppl << ",\n";
    out << "  \"accuracy\": " << summary.accuracy << ",\n";
    out << "  \"top5_accuracy\": " << summary.top5_accuracy << ",\n";
    out << "  \"top10_accuracy\": " << summary.top10_accuracy << ",\n";
    out << "  \"mrr\": " << summary.mrr << ",\n";
    out << "  \"mean_rank\": " << summary.mean_rank << ",\n";
    out << "  \"bits_per_byte\": " << summary.bits_per_byte << ",\n";
    out << "  \"ece\": " << summary.ece << ",\n";
    out << "  \"brier\": " << summary.brier << ",\n";
    out << "  \"batch_loss_std\": " << summary.batch_loss_std << ",\n";
    out << "  \"ci95_low\": " << summary.ci95_low << ",\n";
    out << "  \"ci95_high\": " << summary.ci95_high << ",\n";
    out << "  \"context_gain\": " << gain << ",\n";
    out << "  \"seconds\": " << summary.seconds << "\n";
    out << "}\n";
  }
  return 0;
}
