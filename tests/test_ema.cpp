// Тесты EMA весов (Поляк-Руперт): математика warmup, выключенный режим
// бит-в-бит, финальный val/чекпоинт на усреднённых весах, детерминизм.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#include "core/random.h"
#include "serialize/checkpoint.h"
#include "testing.h"
#include "train/trainer.h"

namespace {

using llm::autograd::Var;
using llm::nn::Model;
using llm::nn::ModelConfig;

ModelConfig ema_test_config() {
  ModelConfig config;
  config.vocab_size = 24;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 12;
  config.ffn_hidden = 24;
  config.validate();
  return config;
}

std::vector<int32_t> ema_random_ids(int64_t count, int64_t vocab,
                                    std::uint64_t seed) {
  llm::Rng rng(seed);
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(
        static_cast<int32_t>(rng.index(static_cast<uint64_t>(vocab))));
  }
  return ids;
}

llm::data::TokenDataset ema_dataset(const ModelConfig& config, int mul,
                                    int add) {
  std::vector<int32_t> tokens;
  for (int repeat = 0; repeat < 300; ++repeat) {
    for (int i = 0; i < 7; ++i) {
      tokens.push_back((i * mul + add) % static_cast<int>(config.vocab_size));
    }
  }
  return llm::data::TokenDataset(tokens, 0.1);
}

llm::train::TrainConfig ema_base_config() {
  llm::train::TrainConfig config;
  config.steps = 24;
  config.batch_size = 4;
  config.seq_len = 8;
  config.warmup_steps = 3;
  config.max_learning_rate = 3e-3f;
  config.log_every = 0;
  config.diagnostics_every = 1;
  config.eval_batches = 2;
  config.verbose = false;
  return config;
}

}  // namespace

LLM_TEST(Train, EmaDecayWarmupAndEdges) {
  // β_t = min(β, 1 - 1/(t+1)): warmup даёт точное среднее итератов,
  // затем выходит на постоянное β; деления на ноль нет.
  LLM_CHECK_EQ(llm::train::ema_decay_at(0.995f, 0), 0.0f);
  LLM_EXPECT_NEAR(llm::train::ema_decay_at(0.995f, 1), 0.5, 1e-6);
  LLM_EXPECT_NEAR(llm::train::ema_decay_at(0.995f, 2), 2.0 / 3.0, 1e-6);
  float previous = llm::train::ema_decay_at(0.995f, 0);
  for (int64_t t = 1; t < 5000; ++t) {
    const float value = llm::train::ema_decay_at(0.995f, t);
    LLM_CHECK(std::isfinite(value));
    LLM_CHECK(value >= previous);
    LLM_CHECK(value <= 0.995f + 1e-7f);
    previous = value;
  }
  LLM_CHECK_EQ(llm::train::ema_decay_at(0.995f, 100000), 0.995f);
  LLM_CHECK_EQ(llm::train::ema_decay_at(0.0f, 100000), 0.0f);
  LLM_CHECK(std::isfinite(llm::train::ema_decay_at(0.999f, 0)));
  LLM_CHECK(llm::train::ema_decay_at(0.999f, 100000) < 1.0f);
}

LLM_TEST(Train, EmaDisabledMatchesBaselineBitForBit) {
  const std::string path_a = "test_ema_off_a.llmw";
  const std::string path_b = "test_ema_off_b.llmw";
  const ModelConfig config = ema_test_config();
  const llm::data::TokenDataset dataset = ema_dataset(config, 3, 1);

  llm::train::TrainConfig base = ema_base_config();
  base.steps = 16;
  base.warmup_steps = 2;
  base.diagnostics_every = 4;
  base.checkpoint_every = base.steps;

  llm::train::TrainConfig explicit_off = base;
  explicit_off.ema = false;
  explicit_off.checkpoint_path = path_a;
  llm::train::TrainConfig default_config = base;
  default_config.checkpoint_path = path_b;

  Model model_a(config, 91);
  Model model_b(config, 91);
  const llm::train::TrainReport report_a =
      llm::train::train(&model_a, dataset, explicit_off);
  const llm::train::TrainReport report_b =
      llm::train::train(&model_b, dataset, default_config);

  LLM_CHECK(!report_a.ema_enabled);
  LLM_CHECK_EQ(report_a.ema_updates, static_cast<int64_t>(0));
  LLM_CHECK_EQ(report_a.ema_distance_l2, 0.0);
  LLM_CHECK_EQ(report_a.ema_parameter_count, static_cast<int64_t>(0));
  LLM_CHECK_EQ(report_a.train_loss.size(), report_b.train_loss.size());
  for (std::size_t i = 0; i < report_a.train_loss.size(); ++i) {
    LLM_CHECK_EQ(report_a.train_loss[i], report_b.train_loss[i]);
    LLM_CHECK_EQ(report_a.grad_norm[i], report_b.grad_norm[i]);
    LLM_CHECK_EQ(report_a.update_ratio[i], report_b.update_ratio[i]);
  }
  LLM_CHECK_EQ(report_a.final_validation_loss,
               report_b.final_validation_loss);

  std::ifstream fa(path_a.c_str(), std::ios::binary);
  std::ifstream fb(path_b.c_str(), std::ios::binary);
  LLM_CHECK(fa.good() && fb.good());
  const std::vector<char> bytes_a((std::istreambuf_iterator<char>(fa)),
                                  std::istreambuf_iterator<char>());
  const std::vector<char> bytes_b((std::istreambuf_iterator<char>(fb)),
                                  std::istreambuf_iterator<char>());
  LLM_CHECK(!bytes_a.empty());
  LLM_CHECK(bytes_a == bytes_b);
  std::remove(path_a.c_str());
  std::remove(path_b.c_str());
}

LLM_TEST(Train, EmaFinalValidationUsesAveragedWeights) {
  const ModelConfig config = ema_test_config();
  const llm::data::TokenDataset dataset = ema_dataset(config, 5, 2);
  llm::train::TrainConfig base = ema_base_config();

  // β=0: θ̄ = θ на каждом шаге, финальный val совпадает с обычным.
  llm::train::TrainConfig zero = base;
  zero.ema = true;
  zero.ema_beta = 0.0f;
  Model model_zero(config, 51);
  const llm::train::TrainReport report_zero =
      llm::train::train(&model_zero, dataset, zero);
  Model model_plain(config, 51);
  const llm::train::TrainReport report_plain =
      llm::train::train(&model_plain, dataset, base);
  LLM_CHECK(report_zero.ema_enabled);
  LLM_CHECK_EQ(report_zero.ema_updates, static_cast<int64_t>(24));
  LLM_CHECK_EQ(report_zero.ema_distance_rms, 0.0);
  LLM_CHECK(std::isfinite(report_zero.final_validation_loss));
  LLM_EXPECT_NEAR(report_zero.final_validation_loss,
                  report_plain.final_validation_loss, 1e-6);
  LLM_EXPECT_NEAR(report_zero.ema_val_loss_ema,
                  report_zero.final_validation_loss, 1e-6);

  // ema_start = steps: обновлений нет, θ̄ = θ_0; финальный val — на
  // инициализации, а не на обученных весах.
  Model fresh(config, 53);
  const float initial_loss =
      llm::train::evaluate_detailed(&fresh, dataset, 4, 8, 2, {}).loss;
  llm::train::TrainConfig frozen = base;
  frozen.ema = true;
  frozen.ema_beta = 0.995f;
  frozen.ema_start = frozen.steps;
  Model model_frozen(config, 53);
  const llm::train::TrainReport report_frozen =
      llm::train::train(&model_frozen, dataset, frozen);
  LLM_CHECK_EQ(report_frozen.ema_updates, static_cast<int64_t>(0));
  LLM_CHECK(report_frozen.ema_distance_l2 > 0.0);
  LLM_EXPECT_NEAR(report_frozen.final_validation_loss, initial_loss, 1e-5);
  LLM_EXPECT_NEAR(report_frozen.ema_val_loss_ema,
                  report_frozen.final_validation_loss, 1e-6);
}

LLM_TEST(Train, EmaTrainWorksDeterministicAndCheckpointRoundtrip) {
  const std::string path_a = "test_ema_a.llmw";
  const std::string path_b = "test_ema_b.llmw";
  const ModelConfig config = ema_test_config();
  const llm::data::TokenDataset dataset = ema_dataset(config, 7, 3);

  llm::train::TrainConfig base = ema_base_config();
  base.steps = 30;
  base.warmup_steps = 4;
  base.diagnostics_every = 10;
  base.checkpoint_every = base.steps;
  base.ema = true;
  base.ema_beta = 0.95f;
  base.ema_start = 5;

  llm::train::TrainConfig first = base;
  first.checkpoint_path = path_a;
  llm::train::TrainConfig second = base;
  second.checkpoint_path = path_b;
  Model model_a(config, 61);
  Model model_b(config, 61);
  const llm::train::TrainReport report_a =
      llm::train::train(&model_a, dataset, first);
  const llm::train::TrainReport report_b =
      llm::train::train(&model_b, dataset, second);

  LLM_CHECK(report_a.ema_enabled);
  LLM_CHECK_EQ(report_a.ema_updates, static_cast<int64_t>(25));
  LLM_CHECK_EQ(report_a.ema_parameter_count,
               model_a.trainable_parameter_count());
  LLM_CHECK(std::isfinite(report_a.final_train_loss));
  LLM_CHECK(std::isfinite(report_a.final_validation_loss));
  LLM_CHECK(std::isfinite(report_a.ema_distance_l2));
  LLM_CHECK(report_a.ema_distance_l2 > 0.0);
  LLM_CHECK(report_a.ema_distance_rms > 0.0);
  LLM_CHECK(report_a.ema_distance_rel > 0.0);
  LLM_CHECK(report_a.ema_val_loss_ema == report_a.final_validation_loss);
  LLM_CHECK(std::isfinite(report_a.ema_val_loss_theta));
  LLM_CHECK(report_a.ema_val_loss_theta > 0.0f);
  // Последняя запись истории — уже на θ̄ (шаг 30), предыдущая — θ на шаге 20.
  LLM_CHECK_EQ(report_a.validation_history.back().step,
               static_cast<int64_t>(30));

  // Детерминизм с включённым EMA.
  LLM_CHECK_EQ(report_a.train_loss.size(), report_b.train_loss.size());
  for (std::size_t i = 0; i < report_a.train_loss.size(); ++i) {
    LLM_CHECK_EQ(report_a.train_loss[i], report_b.train_loss[i]);
    LLM_CHECK_EQ(report_a.grad_norm[i], report_b.grad_norm[i]);
  }
  LLM_CHECK_EQ(report_a.final_validation_loss,
               report_b.final_validation_loss);
  LLM_CHECK_EQ(report_a.ema_distance_l2, report_b.ema_distance_l2);
  LLM_CHECK_EQ(report_a.ema_distance_rms, report_b.ema_distance_rms);

  // Чекпоинт v22 хранит θ̄; eval на нём совпадает с финальным val,
  // а логиты после roundtrip совпадают с весами обученной модели (θ̄).
  const ModelConfig stored = llm::serialize::read_config(path_a);
  LLM_CHECK(stored == config);
  Model loaded(config, 999);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(path_a, &loaded),
               static_cast<int64_t>(30));
  const float reloaded = llm::train::evaluate(&loaded, dataset, 4, 8, 2);
  LLM_EXPECT_NEAR(reloaded, report_a.final_validation_loss, 1e-5);
  const std::vector<int32_t> ids = ema_random_ids(2 * 8, config.vocab_size, 77);
  const Var a = model_a.forward(ids, 2, 8);
  const Var b = loaded.forward(ids, 2, 8);
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(a.value().data()[i] == b.value().data()[i],
                  "EMA: логит " << i << " различается после roundtrip");
  }
  std::remove(path_a.c_str());
  std::remove(path_b.c_str());
}
