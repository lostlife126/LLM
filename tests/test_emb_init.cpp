// 70_spectral_ppmi_init: внешняя PPMI/SVD-инициализация tied token_embedding.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/random.h"
#include "data/dataset.h"
#include "nn/config.h"
#include "nn/emb_init.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "testing.h"
#include "train/trainer.h"

namespace {

// Версия формата чекпоинта обычной модели (без внешней инициализации): формат
// не должен зависеть от того, откуда взялись начальные веса. Номер не зашит в
// тест, чтобы очередное расширение формата не ломало проверку по делу.
uint32_t checkpoint_version_of_plain_model(const llm::nn::ModelConfig& config,
                                           const std::string& neighbour) {
  const std::string path = neighbour + ".plain";
  llm::nn::Model plain(config, 1);
  llm::serialize::save_checkpoint(path, &plain, 0);
  std::ifstream in(path.c_str(), std::ios::binary);
  LLM_CHECK(in.good());
  uint32_t magic = 0;
  uint32_t version = 0;
  in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char*>(&version), sizeof(version));
  LLM_CHECK(in.good());
  in.close();
  std::remove(path.c_str());
  return version;
}


using llm::autograd::Var;
using llm::nn::EmbInitStats;
using llm::nn::Model;
using llm::nn::ModelConfig;

ModelConfig emb_init_model_config() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 1;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 8;
  config.ffn_hidden = 32;
  config.validate();
  return config;
}

ModelConfig emb_init_train_config() {
  ModelConfig config;
  config.vocab_size = 32;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 12;
  config.ffn_hidden = 24;
  config.validate();
  return config;
}

std::vector<float> synth_values(int64_t vocab, int64_t dim) {
  std::vector<float> values(static_cast<std::size_t>(vocab * dim));
  for (int64_t i = 0; i < vocab * dim; ++i) {
    const double wave =
        std::sin(0.017 * static_cast<double>(i)) +
        0.3 * std::cos(0.113 * static_cast<double>(i));
    values[static_cast<std::size_t>(i)] =
        static_cast<float>(0.02 * wave);
  }
  return values;
}

void write_floats(const std::string& path, const std::vector<float>& values) {
  std::ofstream out(path.c_str(), std::ios::binary);
  LLM_CHECK(out.good());
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
  LLM_CHECK(out.good());
}

std::vector<int32_t> ids_for(int64_t count, int64_t vocab, uint64_t seed) {
  llm::Rng rng(seed);
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(static_cast<int32_t>(rng.index(static_cast<uint64_t>(vocab))));
  }
  return ids;
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value == nullptr ? "" : value);
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

// 96_a1: RAII для LLM_EMB_INIT_BLEND, чтобы тесты не оставляли env.
class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      had_old_ = true;
      old_ = old;
    }
    set_env_var(name, value);
  }
  ~ScopedEnvVar() {
    set_env_var(name_, had_old_ ? old_.c_str() : nullptr);
  }

 private:
  const char* name_;
  bool had_old_ = false;
  std::string old_;
};

ModelConfig emb_init_untied_config() {
  ModelConfig config = emb_init_model_config();
  config.tie_embeddings = false;
  config.validate();
  return config;
}

ModelConfig emb_init_untied_train_config() {
  ModelConfig config = emb_init_train_config();
  config.tie_embeddings = false;
  config.validate();
  return config;
}

double table_rms(const std::vector<float>& values) {
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double v = static_cast<double>(values[i]);
    sum_sq += v * v;
  }
  return std::sqrt(sum_sq / static_cast<double>(values.size()));
}

}  // namespace

LLM_TEST(Model, EmbInitDisabledMatchesSeedBaseline) {
  const ModelConfig config = emb_init_model_config();

  // Без LLM_EMB_INIT таблица обязана совпадать с прежней инициализацией от
  // seed: первые vocab*d_model значений Rng(seed) с N(0, init_std).
  Model model(config, 1234);
  const std::vector<float> values = model.token_embedding_values();
  LLM_CHECK_EQ(static_cast<int64_t>(values.size()),
               static_cast<int64_t>(config.vocab_size * config.d_model));
  llm::Rng rng(1234);
  for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
    const float expected = rng.normal(0.0f, config.init_std);
    LLM_CHECK_MSG(values[static_cast<std::size_t>(i)] == expected,
                  "token_embedding[" << i << "] отличается от baseline: "
                                     << values[static_cast<std::size_t>(i)]
                                     << " != " << expected);
  }

  Model other(config, 1234);
  LLM_CHECK(other.token_embedding_values() == values);
  const std::vector<int32_t> ids = ids_for(2 * 8, config.vocab_size, 5);
  const Var a = model.forward(ids, 2, 8);
  const Var b = other.forward(ids, 2, 8);
  LLM_CHECK_EQ(a.numel(), b.numel());
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK(a.value().data()[i] == b.value().data()[i]);
  }
}

LLM_TEST(Model, EmbInitLoadsExactValuesAndTiedPath) {
  const std::string path = "test_emb_init_synth.bin";
  const std::vector<float> values = synth_values(1024, 128);
  write_floats(path, values);

  const std::vector<float> loaded =
      llm::nn::load_emb_init_file(path, 1024, 128);
  LLM_CHECK_EQ(loaded.size(), values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    LLM_CHECK_MSG(loaded[i] == values[i], "загружено не то значение " << i);
  }

  const ModelConfig config = emb_init_model_config();
  Model model(config, 77);
  const std::vector<float> seed_values = model.token_embedding_values();
  EmbInitStats stats;
  llm::nn::apply_emb_init_from_file(&model, path, &stats);
  LLM_CHECK(stats.path == path);
  LLM_CHECK_EQ(stats.vocab_size, static_cast<int64_t>(1024));
  LLM_CHECK_EQ(stats.dim, static_cast<int64_t>(128));
  LLM_CHECK(stats.rms > 0.0);
  LLM_CHECK(stats.rms_seed > 0.0);
  LLM_CHECK(std::isfinite(stats.cosine_with_seed));
  LLM_CHECK(std::fabs(stats.cosine_with_seed) < 1.0);

  const std::vector<float> after = model.token_embedding_values();
  LLM_CHECK_EQ(after.size(), values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    LLM_CHECK_MSG(after[i] == values[i],
                  "эмбеддинг после загрузки не равен файлу: " << i);
  }
  LLM_CHECK(after != seed_values);

  // Tied-путь: отдельного lm_head нет, параметр token_embedding один.
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  LLM_CHECK(params[0].name == "token_embedding");
  LLM_CHECK_EQ(params[0].value->numel(),
               static_cast<int64_t>(config.vocab_size * config.d_model));
  for (std::size_t i = 0; i < params.size(); ++i) {
    LLM_CHECK_MSG(params[i].name != "lm_head.weight",
                  "при tie_embeddings не должно быть отдельного lm_head");
  }

  // Forward/backward конечны, градиент приходит в загруженную матрицу.
  const std::vector<int32_t> ids = ids_for(2 * 8, config.vocab_size, 9);
  Var loss = model.loss(ids, 2, 8);
  LLM_CHECK(std::isfinite(*loss.value().data()));
  loss.backward();
  const llm::Tensor& grad = params[0].value->grad();
  LLM_CHECK(grad.defined());
  LLM_CHECK_EQ(grad.numel(), params[0].value->numel());
  double grad_sq = 0.0;
  for (int64_t i = 0; i < grad.numel(); ++i) {
    const float g = grad.data()[i];
    LLM_CHECK(std::isfinite(g));
    grad_sq += static_cast<double>(g) * g;
  }
  LLM_CHECK(grad_sq > 0.0);

  // Детерминизм: та же модель/тот же файл -> те же логиты бит-в-бит.
  Model model2(config, 77);
  EmbInitStats stats2;
  llm::nn::apply_emb_init_from_file(&model2, path, &stats2);
  const Var logits1 = model.forward(ids, 2, 8);
  const Var logits2 = model2.forward(ids, 2, 8);
  LLM_CHECK_EQ(logits1.numel(), logits2.numel());
  for (int64_t i = 0; i < logits1.numel(); ++i) {
    LLM_CHECK(logits1.value().data()[i] == logits2.value().data()[i]);
  }

  std::remove(path.c_str());
}

LLM_TEST(Model, EmbInitRejectsBadFiles) {
  const std::string path_size = "test_emb_init_bad_size.bin";
  const std::string path_nan = "test_emb_init_bad_nan.bin";
  const std::string path_missing = "test_emb_init_does_not_exist.bin";

  // Неверный размер: 1024x127 вместо 1024x128.
  write_floats(path_size, std::vector<float>(1024 * 127, 0.01f));
  LLM_EXPECT_THROWS(llm::nn::load_emb_init_file(path_size, 1024, 128));
  {
    Model model(emb_init_model_config(), 5);
    LLM_EXPECT_THROWS(
        llm::nn::apply_emb_init_from_file(&model, path_size, nullptr));
  }

  // NaN в корректном по размеру файле.
  std::vector<float> nan_values(1024 * 128, 0.01f);
  nan_values[12345] = std::numeric_limits<float>::quiet_NaN();
  write_floats(path_nan, nan_values);
  LLM_EXPECT_THROWS(llm::nn::load_emb_init_file(path_nan, 1024, 128));
  {
    Model model(emb_init_model_config(), 5);
    LLM_EXPECT_THROWS(
        llm::nn::apply_emb_init_from_file(&model, path_nan, nullptr));
  }

  // Отсутствующий файл.
  LLM_EXPECT_THROWS(llm::nn::load_emb_init_file(path_missing, 1024, 128));

  // Применение файла 1024x128 к модели с другим vocab.
  const std::string path_ok = "test_emb_init_ok.bin";
  write_floats(path_ok, synth_values(1024, 128));
  {
    ModelConfig small = emb_init_train_config();
    Model model(small, 5);
    LLM_EXPECT_THROWS(
        llm::nn::apply_emb_init_from_file(&model, path_ok, nullptr));
  }

  std::remove(path_size.c_str());
  std::remove(path_nan.c_str());
  std::remove(path_ok.c_str());
}

LLM_TEST(Train, EmbInitTrainsDeterministicallyAndCheckpoints) {
  const ModelConfig config = emb_init_train_config();
  const std::string path = "test_emb_init_train.bin";
  const std::string ckpt = "test_emb_init_train.llmw";
  write_floats(path, synth_values(config.vocab_size, config.d_model));

  std::vector<int32_t> tokens;
  llm::Rng rng(13);
  for (int i = 0; i < 400; ++i) {
    tokens.push_back(static_cast<int32_t>(
        rng.index(static_cast<uint64_t>(config.vocab_size))));
  }
  const llm::data::TokenDataset dataset(tokens, 0.1);

  llm::train::TrainConfig train_config;
  train_config.steps = 25;
  train_config.batch_size = 4;
  train_config.seq_len = 8;
  train_config.warmup_steps = 3;
  train_config.max_learning_rate = 3e-3f;
  train_config.log_every = 0;
  train_config.verbose = false;
  train_config.diagnostics_every = 10;
  train_config.eval_batches = 2;

  Model model(config, 7);
  EmbInitStats stats;
  llm::nn::apply_emb_init_from_file(&model, path, &stats);
  const std::vector<float> initial = model.token_embedding_values();

  llm::train::TrainConfig save_config = train_config;
  save_config.checkpoint_every = train_config.steps;
  save_config.checkpoint_path = ckpt;
  save_config.keep_best = false;  // сохраняем последний шаг (25), не best
  const llm::train::TrainReport report =
      llm::train::train(&model, dataset, save_config);
  LLM_CHECK_EQ(report.train_loss.size(), static_cast<std::size_t>(25));
  for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
    LLM_CHECK(std::isfinite(report.train_loss[i]));
    LLM_CHECK(std::isfinite(report.grad_norm[i]));
  }
  LLM_CHECK(std::isfinite(report.final_validation_loss));
  const std::vector<float> trained = model.token_embedding_values();
  LLM_CHECK(trained != initial);

  // Формат чекпоинта остался v22, roundtrip сохраняет веса бит-в-бит.
  {
    std::ifstream in(ckpt.c_str(), std::ios::binary);
    LLM_CHECK(in.good());
    uint32_t magic = 0;
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    LLM_CHECK(in.good());
    LLM_CHECK_EQ(version, checkpoint_version_of_plain_model(config, ckpt));
  }
  LLM_CHECK(llm::serialize::read_config(ckpt) == config);
  Model loaded(config, 999);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(ckpt, &loaded),
               static_cast<int64_t>(25));
  LLM_CHECK(loaded.token_embedding_values() == trained);
  const std::vector<int32_t> ids = ids_for(2 * 8, config.vocab_size, 21);
  const Var a = model.forward(ids, 2, 8);
  const Var b = loaded.forward(ids, 2, 8);
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK(a.value().data()[i] == b.value().data()[i]);
  }

  // Детерминизм короткого обучения с включённым init.
  Model other(config, 7);
  EmbInitStats stats2;
  llm::nn::apply_emb_init_from_file(&other, path, &stats2);
  const llm::train::TrainReport report2 =
      llm::train::train(&other, dataset, train_config);
  LLM_CHECK_EQ(report2.train_loss.size(), report.train_loss.size());
  for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
    LLM_CHECK_MSG(report2.train_loss[i] == report.train_loss[i],
                  "train_loss расходится на шаге " << i);
    LLM_CHECK(report2.grad_norm[i] == report.grad_norm[i]);
  }

  std::remove(path.c_str());
  std::remove(ckpt.c_str());
  std::remove((ckpt + ".resume").c_str());
}

LLM_TEST(Model, EmbInitUntiedPresetAndBaseline) {
  // 104: untied-пресет qwen4 (tie_embeddings=false, отдельный lm_head).
  const ModelConfig preset = ModelConfig::qwen4();
  LLM_CHECK(!preset.tie_embeddings);
  LLM_CHECK_EQ(preset.n_layers, static_cast<int64_t>(4));
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1535648));
  LLM_CHECK(ModelConfig::by_name("qwen4") == preset);

  Model full(preset, 1234);
  LLM_CHECK_EQ(full.parameter_count(), preset.parameter_count());
  const std::vector<float> full_emb = full.token_embedding_values();
  const std::vector<float> full_head = full.lm_head_values();
  LLM_CHECK_EQ(full_emb.size(), full_head.size());
  LLM_CHECK(full_emb != full_head);
  LLM_CHECK(std::fabs(table_rms(full_emb) - 0.02) < 0.002);
  LLM_CHECK(std::fabs(table_rms(full_head) - 0.02) < 0.002);
  const std::vector<int32_t> full_ids = {1, 5, 17, 42};
  const Var full_logits = full.forward(full_ids, 1, 4);
  LLM_CHECK(full_logits.numel() > 0);
  for (int64_t i = 0; i < full_logits.numel(); ++i) {
    LLM_CHECK(std::isfinite(full_logits.value().data()[i]));
  }
}

LLM_TEST(Model, EmbInitUntiedAppliesToEmbeddingAndLmHead) {
  const std::string path = "test_emb_init_untied.bin";
  const std::vector<float> values = synth_values(1024, 128);
  write_floats(path, values);
  const ModelConfig config = emb_init_untied_config();
  const std::vector<int32_t> ids = ids_for(2 * 8, config.vocab_size, 11);

  ScopedEnvVar blend_guard("LLM_EMB_INIT_BLEND", nullptr);

  // Off-init (без env): обычный random, таблицы независимы и детерминированы.
  Model off(config, 1234);
  const std::vector<float> off_emb = off.token_embedding_values();
  const std::vector<float> off_head = off.lm_head_values();
  LLM_CHECK_EQ(off_emb.size(), values.size());
  LLM_CHECK_EQ(off_head.size(), values.size());
  LLM_CHECK(off_emb != off_head);
  LLM_CHECK(off_emb != values);
  LLM_CHECK(off_head != values);
  LLM_CHECK(std::fabs(table_rms(off_emb) - config.init_std) < 0.002);
  LLM_CHECK(std::fabs(table_rms(off_head) - config.init_std) < 0.002);
  Model off2(config, 1234);
  LLM_CHECK(off2.token_embedding_values() == off_emb);
  LLM_CHECK(off2.lm_head_values() == off_head);
  const Var off_logits_a = off.forward(ids, 2, 8);
  const Var off_logits_b = off2.forward(ids, 2, 8);
  for (int64_t i = 0; i < off_logits_a.numel(); ++i) {
    LLM_CHECK(std::isfinite(off_logits_a.value().data()[i]));
    LLM_CHECK(off_logits_a.value().data()[i] == off_logits_b.value().data()[i]);
  }

  // С env: и token_embedding_, и lm_head_ получают PPMI-матрицу.
  Model model(config, 1234);
  const std::vector<float> seed_head = model.lm_head_values();
  EmbInitStats stats;
  llm::nn::apply_emb_init_from_file(&model, path, &stats);
  LLM_CHECK(stats.blend == 1.0);
  LLM_CHECK(stats.rms == stats.rms_file);
  LLM_CHECK(model.token_embedding_values() == values);
  LLM_CHECK(off_emb != values);
  LLM_CHECK(seed_head != values);
  LLM_CHECK(model.lm_head_values() == values);

  // lm_head.weight хранится транспонированным: (d_model x vocab).
  const auto params = model.parameters();
  bool found_lm_head = false;
  for (std::size_t p = 0; p < params.size(); ++p) {
    if (params[p].name != "lm_head.weight") {
      continue;
    }
    found_lm_head = true;
    const llm::Tensor dense = params[p].value->value().contiguous();
    LLM_CHECK_EQ(static_cast<int64_t>(dense.numel()),
                 config.vocab_size * config.d_model);
    const float* data = dense.data();
    for (int64_t i = 0; i < config.d_model; ++i) {
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(
            data[i * config.vocab_size + v] ==
                values[static_cast<std::size_t>(v * config.d_model + i)],
            "lm_head.weight не транспонирован: i=" << i << " v=" << v);
      }
    }
  }
  LLM_CHECK(found_lm_head);

  const Var logits = model.forward(ids, 2, 8);
  LLM_CHECK(logits.numel() > 0);
  for (int64_t i = 0; i < logits.numel(); ++i) {
    LLM_CHECK(std::isfinite(logits.value().data()[i]));
  }

  // Детерминизм при том же seed/файле.
  Model model2(config, 1234);
  llm::nn::apply_emb_init_from_file(&model2, path, nullptr);
  LLM_CHECK(model2.token_embedding_values() == values);
  LLM_CHECK(model2.lm_head_values() == values);
  const Var logits2 = model2.forward(ids, 2, 8);
  for (int64_t i = 0; i < logits.numel(); ++i) {
    LLM_CHECK(logits.value().data()[i] == logits2.value().data()[i]);
  }

  std::remove(path.c_str());
}

LLM_TEST(Model, EmbInitBlendAxisDeterminismAndValidation) {
  const ModelConfig config = emb_init_model_config();
  const std::string path = "test_emb_init_blend.bin";
  std::vector<float> values = synth_values(1024, 128);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] *= 2.0f;
  }
  write_floats(path, values);

  Model seed_model(config, 1234);
  const std::vector<float> seed = seed_model.token_embedding_values();
  const double rms_file = table_rms(values);
  const double rms_seed = table_rms(seed);
  const double scale = rms_file / rms_seed;
  const std::vector<int32_t> ids = ids_for(2 * 8, config.vocab_size, 13);

  // alpha=1 (env не задан) — прежнее поведение бит-в-бит.
  std::vector<float> alpha_one;
  {
    ScopedEnvVar guard("LLM_EMB_INIT_BLEND", nullptr);
    Model model(config, 1234);
    EmbInitStats stats;
    llm::nn::apply_emb_init_from_file(&model, path, &stats);
    LLM_CHECK(model.token_embedding_values() == values);
    LLM_CHECK(stats.blend == 1.0);
    LLM_CHECK(stats.rms == stats.rms_file);
    LLM_CHECK(stats.rms_file > 0.0);
    alpha_one = model.token_embedding_values();
  }
  {
    ScopedEnvVar guard("LLM_EMB_INIT_BLEND", "1.0");
    Model model(config, 1234);
    EmbInitStats stats;
    llm::nn::apply_emb_init_from_file(&model, path, &stats);
    LLM_CHECK(model.token_embedding_values() == alpha_one);
    LLM_CHECK(stats.blend == 1.0);
  }

  // alpha=0 — seed_scaled (seed, отмасштабированный к RMS файла).
  {
    ScopedEnvVar guard("LLM_EMB_INIT_BLEND", "0.0");
    Model model(config, 1234);
    EmbInitStats stats;
    llm::nn::apply_emb_init_from_file(&model, path, &stats);
    const std::vector<float> after = model.token_embedding_values();
    LLM_CHECK_EQ(after.size(), seed.size());
    for (std::size_t i = 0; i < after.size(); ++i) {
      const float expected =
          static_cast<float>(static_cast<double>(seed[i]) * scale);
      LLM_CHECK_MSG(after[i] == expected,
                    "blend alpha=0 расходится с seed_scaled на i=" << i
                                                                   << ": "
                                                                   << after[i]
                                                                   << " != " << expected);
    }
    LLM_CHECK(std::fabs(table_rms(after) - rms_file) < 1e-6);
    LLM_CHECK(stats.blend == 0.0);
    LLM_CHECK(std::fabs(stats.cosine_with_seed - 1.0) < 1e-6);
  }

  // alpha=0.5 — среднее file и seed_scaled, детерминизм, forward конечен.
  {
    ScopedEnvVar guard("LLM_EMB_INIT_BLEND", "0.5");
    Model model(config, 1234);
    EmbInitStats stats;
    llm::nn::apply_emb_init_from_file(&model, path, &stats);
    const std::vector<float> after = model.token_embedding_values();
    LLM_CHECK_EQ(after.size(), values.size());
    for (std::size_t i = 0; i < after.size(); ++i) {
      const float expected = static_cast<float>(
          0.5 * static_cast<double>(values[i]) +
          0.5 * static_cast<double>(seed[i]) * scale);
      LLM_CHECK_MSG(after[i] == expected,
                    "blend alpha=0.5 расходится на i=" << i << ": " << after[i]
                                                       << " != " << expected);
    }
    LLM_CHECK(stats.blend == 0.5);
    // Среднее file и независимого seed_scaled имеет RMS ~0.707*rms_file;
    // stats.rms обязан совпадать с RMS применённой таблицы.
    LLM_CHECK(std::fabs(stats.rms - table_rms(after)) < 1e-9);
    LLM_CHECK(stats.rms > 0.5 * stats.rms_file);
    LLM_CHECK(stats.rms < 1.0 * stats.rms_file);
    Model other(config, 1234);
    llm::nn::apply_emb_init_from_file(&other, path, nullptr);
    LLM_CHECK(other.token_embedding_values() == after);
    const Var logits = model.forward(ids, 2, 8);
    LLM_CHECK(logits.numel() > 0);
    for (int64_t i = 0; i < logits.numel(); ++i) {
      LLM_CHECK(std::isfinite(logits.value().data()[i]));
    }
  }

  // Untied: тот же blend применяется и к lm_head (со своим seed).
  {
    ScopedEnvVar guard("LLM_EMB_INIT_BLEND", "0.5");
    const ModelConfig untied = emb_init_untied_config();
    Model model(untied, 1234);
    const std::vector<float> lm_seed = model.lm_head_values();
    const double lm_scale = rms_file / table_rms(lm_seed);
    llm::nn::apply_emb_init_from_file(&model, path, nullptr);
    const std::vector<float> lm_after = model.lm_head_values();
    LLM_CHECK_EQ(lm_after.size(), values.size());
    for (std::size_t i = 0; i < lm_after.size(); ++i) {
      const float expected = static_cast<float>(
          0.5 * static_cast<double>(values[i]) +
          0.5 * static_cast<double>(lm_seed[i]) * lm_scale);
      LLM_CHECK(lm_after[i] == expected);
    }
    LLM_CHECK(lm_after != model.token_embedding_values());
    const Var logits = model.forward(ids, 2, 8);
    for (int64_t i = 0; i < logits.numel(); ++i) {
      LLM_CHECK(std::isfinite(logits.value().data()[i]));
    }
  }

  // Некорректные значения LLM_EMB_INIT_BLEND отклоняются.
  const char* bad_values[] = {"abc", "-0.1", "1.5", "nan", "0.5x"};
  for (std::size_t b = 0; b < 5; ++b) {
    ScopedEnvVar guard("LLM_EMB_INIT_BLEND", bad_values[b]);
    Model model(config, 1234);
    LLM_EXPECT_THROWS(
        llm::nn::apply_emb_init_from_file(&model, path, nullptr));
  }

  std::remove(path.c_str());
}

LLM_TEST(Train, EmbInitUntiedTrainsDeterministicallyAndCheckpoints) {
  const ModelConfig config = emb_init_untied_train_config();
  const std::string path = "test_emb_init_untied_train.bin";
  const std::string ckpt = "test_emb_init_untied_train.llmw";
  write_floats(path, synth_values(config.vocab_size, config.d_model));
  ScopedEnvVar blend_guard("LLM_EMB_INIT_BLEND", nullptr);

  std::vector<int32_t> tokens;
  llm::Rng rng(17);
  for (int i = 0; i < 400; ++i) {
    tokens.push_back(static_cast<int32_t>(rng.index(
        static_cast<uint64_t>(config.vocab_size))));
  }
  const llm::data::TokenDataset dataset(tokens, 0.1);

  llm::train::TrainConfig train_config;
  train_config.steps = 6;
  train_config.batch_size = 2;
  train_config.seq_len = 8;
  train_config.warmup_steps = 2;
  train_config.max_learning_rate = 3e-3f;
  train_config.log_every = 0;
  train_config.verbose = false;
  train_config.diagnostics_every = 3;
  train_config.eval_batches = 1;

  Model model(config, 7);
  llm::nn::apply_emb_init_from_file(&model, path, nullptr);
  const std::vector<float> initial_emb = model.token_embedding_values();
  const std::vector<float> initial_head = model.lm_head_values();
  LLM_CHECK(initial_emb == initial_head);

  llm::train::TrainConfig save_config = train_config;
  save_config.checkpoint_every = train_config.steps;
  save_config.checkpoint_path = ckpt;
  save_config.keep_best = false;
  const llm::train::TrainReport report =
      llm::train::train(&model, dataset, save_config);
  LLM_CHECK_EQ(report.train_loss.size(), static_cast<std::size_t>(6));
  const std::vector<float> trained_emb = model.token_embedding_values();
  const std::vector<float> trained_head = model.lm_head_values();
  LLM_CHECK(trained_emb != initial_emb);
  LLM_CHECK(trained_head != initial_head);

  // Чекпоинт v22, roundtrip сохраняет обе таблицы и логиты бит-в-бит.
  {
    std::ifstream in(ckpt.c_str(), std::ios::binary);
    LLM_CHECK(in.good());
    uint32_t magic = 0;
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    LLM_CHECK(in.good());
    LLM_CHECK_EQ(version, checkpoint_version_of_plain_model(config, ckpt));
  }
  LLM_CHECK(llm::serialize::read_config(ckpt) == config);
  Model loaded(config, 999);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(ckpt, &loaded),
               static_cast<int>(6));
  LLM_CHECK(loaded.token_embedding_values() == trained_emb);
  LLM_CHECK(loaded.lm_head_values() == trained_head);
  const std::vector<int32_t> ids = ids_for(2 * 8, config.vocab_size, 29);
  const Var a = model.forward(ids, 2, 8);
  const Var b = loaded.forward(ids, 2, 8);
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK(a.value().data()[i] == b.value().data()[i]);
  }

  std::remove(path.c_str());
  std::remove(ckpt.c_str());
  std::remove((ckpt + ".resume").c_str());
}
