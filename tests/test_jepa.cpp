// 120_jepa: С‚РµСЃС‚С‹ env-gated JEPA aux-loss (РїРѕ СѓРјРѕР»С‡Р°РЅРёСЋ РІС‹РєР»СЋС‡РµРЅ).
// РџСЂРѕРІРµСЂСЏРµРј: off/lambda=0 Р±РёС‚-РІ-Р±РёС‚, РґРµС‚РµСЂРјРёРЅРёР·Рј, РєРѕРЅРµС‡РЅРѕСЃС‚СЊ/РЅРµРѕС‚СЂРёС†Р°С‚РµР»СЊРЅРѕСЃС‚СЊ
// РєРѕРјРїРѕРЅРµРЅС‚, stop-grad СѓС‡РёС‚РµР»СЏ, РЅРµРёР·РјРµРЅРЅРѕСЃС‚СЊ С„РѕСЂРјР°С‚Р° С‡РµРєРїРѕРёРЅС‚Р°/parameter_count.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/random.h"
#include "serialize/checkpoint.h"
#include "testing.h"
#include "train/trainer.h"

namespace {

using llm::autograd::Var;
using llm::nn::Model;
using llm::nn::ModelConfig;

ModelConfig jepa_test_config() {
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

std::vector<int32_t> jepa_random_ids(int64_t count, int64_t vocab,
                                     std::uint64_t seed) {
  llm::Rng rng(seed);
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(
        static_cast<int32_t>(rng.index(static_cast<uint64_t>(vocab))));
  }
  return ids;
}

llm::data::TokenDataset jepa_dataset(const ModelConfig& config, int mul,
                                     int add) {
  std::vector<int32_t> tokens;
  for (int repeat = 0; repeat < 300; ++repeat) {
    for (int i = 0; i < 7; ++i) {
      tokens.push_back((i * mul + add) % static_cast<int>(config.vocab_size));
    }
  }
  return llm::data::TokenDataset(tokens, 0.1);
}

llm::train::TrainConfig jepa_base_config() {
  llm::train::TrainConfig config;
  config.steps = 12;
  config.batch_size = 4;
  config.seq_len = 8;
  config.warmup_steps = 3;
  config.max_learning_rate = 3e-3f;
  config.log_every = 0;
  config.diagnostics_every = 6;
  config.eval_batches = 2;
  config.verbose = false;
  return config;
}

void jepa_remove_checkpoint(const char* base) {
  const std::string stem(base);
  std::remove(stem.c_str());
  std::remove((stem + ".metrics.json").c_str());
  std::remove((stem + ".history.csv").c_str());
  std::remove((stem + ".validation.csv").c_str());
  std::remove((stem + ".layers.csv").c_str());
}

}  // namespace

LLM_TEST(Jepa, JepaDisabledAndZeroLambdaBitForBit) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 3, 1);
  const llm::train::TrainConfig base = jepa_base_config();

  llm::train::TrainConfig off = base;
  off.checkpoint_path = "test_jepa_off.llmw";
  llm::train::TrainConfig zero = base;
  zero.jepa = true;
  zero.jepa_lambda = 0.0f;
  zero.checkpoint_path = "test_jepa_zero.llmw";

  Model model_off(config, 91);
  Model model_zero(config, 91);
  const int64_t params_before = model_off.parameter_count();
  const llm::train::TrainReport report_off =
      llm::train::train(&model_off, dataset, off);
  const llm::train::TrainReport report_zero =
      llm::train::train(&model_zero, dataset, zero);

  LLM_CHECK(!report_off.jepa_enabled);
  LLM_CHECK(!report_zero.jepa_enabled);
  LLM_CHECK_EQ(report_zero.jepa_steps, static_cast<int64_t>(0));
  LLM_CHECK_EQ(report_zero.jepa_predictor_parameters, static_cast<int64_t>(0));
  LLM_CHECK_EQ(report_off.train_loss.size(), report_zero.train_loss.size());
  for (std::size_t i = 0; i < report_off.train_loss.size(); ++i) {
    LLM_CHECK_EQ(report_off.train_loss[i], report_zero.train_loss[i]);
    LLM_CHECK_EQ(report_off.grad_norm[i], report_zero.grad_norm[i]);
  }
  LLM_CHECK_EQ(report_off.final_validation_loss,
               report_zero.final_validation_loss);
  LLM_CHECK_EQ(model_zero.parameter_count(), params_before);

  const std::vector<int32_t> ids =
      jepa_random_ids(2 * 8, config.vocab_size, 17);
  const Var a = model_off.forward(ids, 2, 8);
  const Var b = model_zero.forward(ids, 2, 8);
  LLM_CHECK_EQ(a.numel(), b.numel());
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_EQ(a.value().data()[i], b.value().data()[i]);
  }
  std::remove("test_jepa_off.llmw");
  std::remove("test_jepa_off.llmw.metrics.json");
  std::remove("test_jepa_off.llmw.history.csv");
  std::remove("test_jepa_off.llmw.validation.csv");
  std::remove("test_jepa_off.llmw.layers.csv");
  std::remove("test_jepa_zero.llmw");
  std::remove("test_jepa_zero.llmw.metrics.json");
  std::remove("test_jepa_zero.llmw.history.csv");
  std::remove("test_jepa_zero.llmw.validation.csv");
  std::remove("test_jepa_zero.llmw.layers.csv");
}

LLM_TEST(Jepa, JepaTrainDeterministicFiniteAndCheckpoint) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 5, 2);
  llm::train::TrainConfig cfg = jepa_base_config();
  cfg.jepa = true;
  cfg.jepa_lambda = 0.2f;
  cfg.jepa_k = 1;
  cfg.jepa_dim = 8;
  cfg.jepa_vicreg = 1.0f;
  cfg.jepa_ema_beta = 0.9f;

  llm::train::TrainConfig first = cfg;
  first.checkpoint_path = "test_jepa_a.llmw";
  llm::train::TrainConfig second = cfg;
  second.checkpoint_path = "test_jepa_b.llmw";

  Model model_a(config, 61);
  Model model_b(config, 61);
  const int64_t params = model_a.parameter_count();
  const llm::train::TrainReport report_a =
      llm::train::train(&model_a, dataset, first);
  const llm::train::TrainReport report_b =
      llm::train::train(&model_b, dataset, second);

  LLM_CHECK(report_a.jepa_enabled);
  LLM_CHECK_EQ(report_a.jepa_steps, cfg.steps);
  LLM_CHECK_EQ(report_a.jepa_k, static_cast<int64_t>(1));
  LLM_CHECK_EQ(report_a.jepa_dim, static_cast<int64_t>(8));
  const int64_t expected_predictor =
      2 * config.d_model * cfg.jepa_dim + cfg.jepa_dim + config.d_model;
  LLM_CHECK_EQ(report_a.jepa_predictor_parameters, expected_predictor);
  LLM_CHECK_EQ(model_a.parameter_count(), params);
  LLM_CHECK(std::isfinite(report_a.jepa_loss_mean));
  LLM_CHECK(std::isfinite(report_a.jepa_loss_final));
  LLM_CHECK(std::isfinite(report_a.jepa_inv_mean));
  LLM_CHECK(std::isfinite(report_a.jepa_var_mean));
  LLM_CHECK(std::isfinite(report_a.jepa_cov_mean));
  LLM_CHECK(report_a.jepa_inv_mean >= -1e-5f);
  LLM_CHECK(report_a.jepa_var_mean >= -1e-5f);
  LLM_CHECK(report_a.jepa_cov_mean >= -1e-5f);
  LLM_CHECK(report_a.jepa_loss_mean >= -1e-4f);
  for (std::size_t i = 0; i < report_a.jepa_loss.size(); ++i) {
    LLM_CHECK(std::isfinite(report_a.jepa_loss[i]));
    LLM_CHECK(report_a.jepa_loss[i] >= -1e-4f);
  }
  for (std::size_t i = 0; i < report_a.train_loss.size(); ++i) {
    LLM_CHECK_EQ(report_a.train_loss[i], report_b.train_loss[i]);
    LLM_CHECK_EQ(report_a.grad_norm[i], report_b.grad_norm[i]);
  }
  LLM_CHECK_EQ(report_a.jepa_loss.size(), report_b.jepa_loss.size());
  for (std::size_t i = 0; i < report_a.jepa_loss.size(); ++i) {
    LLM_CHECK_EQ(report_a.jepa_loss[i], report_b.jepa_loss[i]);
  }

  // Р§РµРєРїРѕРёРЅС‚ вЂ” С„РѕСЂРјР°С‚ РјРѕРґРµР»Рё Р±РµР· РїСЂРµРґРёРєС‚РѕСЂР°/JEPA-РїРѕР»РµР№; Р·Р°РіСЂСѓР¶Р°РµС‚СЃСЏ СЂРѕРІРЅРѕ.
  const ModelConfig stored = llm::serialize::read_config("test_jepa_a.llmw");
  LLM_CHECK(stored == config);
  Model loaded(config, 999);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint("test_jepa_a.llmw", &loaded),
               static_cast<int64_t>(cfg.steps));
  const std::vector<int32_t> ids =
      jepa_random_ids(2 * 8, config.vocab_size, 77);
  const Var a = model_a.forward(ids, 2, 8);
  const Var b = loaded.forward(ids, 2, 8);
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_EQ(a.value().data()[i], b.value().data()[i]);
  }
  std::remove("test_jepa_a.llmw");
  std::remove("test_jepa_a.llmw.metrics.json");
  std::remove("test_jepa_a.llmw.history.csv");
  std::remove("test_jepa_a.llmw.validation.csv");
  std::remove("test_jepa_a.llmw.layers.csv");
  std::remove("test_jepa_b.llmw");
  std::remove("test_jepa_b.llmw.metrics.json");
  std::remove("test_jepa_b.llmw.history.csv");
  std::remove("test_jepa_b.llmw.validation.csv");
  std::remove("test_jepa_b.llmw.layers.csv");
}

LLM_TEST(Jepa, JepaTeacherStopGradAndGradientFlow) {
  const ModelConfig config = jepa_test_config();
  Model model(config, 71);
  const std::vector<int32_t> ids =
      jepa_random_ids(2 * 8, config.vocab_size, 5);

  // РЈС‡РёС‚РµР»СЊ: forward Р±РµР· РіСЂР°С„Р° (NoGradGuard), РєР°Рє РІ trainer.
  Var teacher_hidden;
  {
    const llm::autograd::NoGradGuard no_grad;
    model.forward(ids, 2, 8, 0, nullptr, nullptr, nullptr, &teacher_hidden);
  }
  LLM_CHECK(!teacher_hidden.requires_grad());
  const llm::Tensor teacher_before = teacher_hidden.value().clone();

  // РџСЂРµРґРёРєС‚РѕСЂ вЂ” РѕР±С‹С‡РЅС‹Рµ РїР°СЂР°РјРµС‚СЂС‹-Р»РёСЃС‚СЊСЏ, РєР°Рє РІ trainer.
  llm::Rng rng(9);
  llm::nn::Linear fc1(config.d_model, 8, 0.1f, &rng, true);
  llm::nn::Linear fc2(8, config.d_model, 0.1f, &rng, true);
  std::vector<llm::nn::NamedParameter> predictor_params;
  fc1.collect("jepa.predictor.fc1", &predictor_params);
  fc2.collect("jepa.predictor.fc2", &predictor_params);

  Var student_hidden;
  Var loss = model.loss(ids, 2, 8, nullptr, &student_hidden);
  const int64_t rows = 2 * 8;
  const int64_t d = config.d_model;
  const Var p =
      fc2.forward(llm::autograd::silu(fc1.forward(student_hidden)));
  const Var p_flat = llm::autograd::reshape(p, llm::Shape({rows, d}));
  const Var z_flat = llm::autograd::reshape(
      Var::constant(teacher_before), llm::Shape({rows, d}));
  const Var p_sq =
      llm::autograd::sum(llm::autograd::mul(p_flat, p_flat), {1}, true);
  const Var z_sq =
      llm::autograd::sum(llm::autograd::mul(z_flat, z_flat), {1}, true);
  const Var p_hat = llm::autograd::div(
      p_flat, llm::autograd::sqrt(llm::autograd::add_scalar(p_sq, 1e-8f)));
  const Var z_hat = llm::autograd::div(
      z_flat, llm::autograd::sqrt(llm::autograd::add_scalar(z_sq, 1e-8f)));
  const Var cos_mean =
      llm::autograd::mean_all(llm::autograd::mul(p_hat, z_hat));
  const Var inv_loss =
      llm::autograd::add_scalar(llm::autograd::neg(cos_mean), 1.0f);
  LLM_CHECK(std::isfinite(*inv_loss.value().data()));
  LLM_CHECK(*inv_loss.value().data() >= -1e-5f);
  loss = llm::autograd::add(
      loss, llm::autograd::mul_scalar(inv_loss, 0.1f));
  loss.backward();
  LLM_CHECK(std::isfinite(*loss.value().data()));

  // Р“СЂР°РґРёРµРЅС‚ С‚РµС‡С‘С‚ РІ РїСЂРµРґРёРєС‚РѕСЂ Рё РІ СЃС‚СѓРґРµРЅС‚Р° (РјРѕРґРµР»СЊ), РєРѕРЅРµС‡РµРЅ.
  for (std::size_t i = 0; i < predictor_params.size(); ++i) {
    const llm::Tensor& grad = predictor_params[i].value->grad();
    LLM_CHECK(grad.defined());
    LLM_CHECK(std::isfinite(llm::train::AdamW::sum_squares(grad)));
  }
  std::vector<llm::nn::NamedParameter> model_params = model.parameters();
  bool model_has_grad = false;
  for (std::size_t i = 0; i < model_params.size(); ++i) {
    const llm::Tensor& grad = model_params[i].value->grad();
    if (grad.defined()) {
      model_has_grad = true;
      LLM_CHECK(std::isfinite(llm::train::AdamW::sum_squares(grad)));
    }
  }
  LLM_CHECK(model_has_grad);

  // РЈС‡РёС‚РµР»СЊ stop-grad: РµРіРѕ Р·РЅР°С‡РµРЅРёСЏ/РіСЂР°С„ РЅРµ РёР·РјРµРЅРёР»РёСЃСЊ РѕС‚ backward.
  LLM_CHECK(!teacher_hidden.requires_grad());
  LLM_CHECK(!teacher_hidden.node());
  LLM_CHECK_EQ(teacher_hidden.value().numel(), teacher_before.numel());
  for (int64_t i = 0; i < teacher_before.numel(); ++i) {
    LLM_CHECK_EQ(teacher_hidden.value().data()[i], teacher_before.data()[i]);
  }
}

LLM_TEST(Jepa, BidirectionalForwardDiffersAndMaskedPretrainFinite) {
  const ModelConfig config = jepa_test_config();
  const std::vector<int32_t> ids =
      jepa_random_ids(2 * 8, config.vocab_size, 31);
  Model model(config, 123);
  const Var causal = model.forward(ids, 2, 8, 0, nullptr, nullptr, nullptr,
                                   nullptr, false);
  const Var bidir = model.forward(ids, 2, 8, 0, nullptr, nullptr, nullptr,
                                  nullptr, true);
  LLM_CHECK_EQ(causal.numel(), bidir.numel());
  bool differs = false;
  for (int64_t i = 0; i < causal.numel(); ++i) {
    if (causal.value().data()[i] != bidir.value().data()[i]) {
      differs = true;
      break;
    }
  }
  LLM_CHECK(differs);

  const llm::data::TokenDataset dataset = jepa_dataset(config, 5, 3);
  llm::train::TrainConfig cfg = jepa_base_config();
  cfg.steps = 6;
  cfg.jepa = true;
  cfg.jepa_lambda = 1.0f;
  cfg.jepa_target = 2;
  cfg.jepa_pretrain_steps = 3;
  cfg.jepa_mask_blocks = 1;
  cfg.jepa_mask_len = 2;
  cfg.jepa_mask_id = 0;
  cfg.jepa_k = 1;
  cfg.jepa_dim = 8;
  cfg.jepa_vicreg = 1.0f;
  cfg.checkpoint_path = "test_jepa_masked_a.llmw";

  Model a(config, 55);
  Model b(config, 55);
  llm::train::TrainConfig cfg_b = cfg;
  cfg_b.checkpoint_path = "test_jepa_masked_b.llmw";
  const llm::train::TrainReport ra = llm::train::train(&a, dataset, cfg);
  const llm::train::TrainReport rb = llm::train::train(&b, dataset, cfg_b);
  LLM_CHECK(ra.jepa_enabled);
  LLM_CHECK_EQ(ra.jepa_steps, static_cast<int64_t>(3));
  LLM_CHECK_EQ(ra.jepa_target, static_cast<int64_t>(2));
  LLM_CHECK_EQ(ra.jepa_pretrain_steps, static_cast<int64_t>(3));
  LLM_CHECK(std::isfinite(ra.jepa_loss_mean));
  LLM_CHECK(ra.jepa_p_norm_mean > 0.0f);
  LLM_CHECK(ra.jepa_z_norm_mean > 0.0f);
  LLM_CHECK(ra.jepa_pred_grad_norm_mean > 0.0f);
  LLM_CHECK_EQ(ra.train_loss.size(), rb.train_loss.size());
  for (std::size_t i = 0; i < ra.train_loss.size(); ++i) {
    LLM_CHECK_EQ(ra.train_loss[i], rb.train_loss[i]);
  }
  // Чекпоинт после pretrain+finetune грузится и даёт те же causal-логиты.
  llm::serialize::load_checkpoint(cfg.checkpoint_path, &b);
  const Var out_a = a.forward(ids, 2, 8);
  const Var out_b = b.forward(ids, 2, 8);
  for (int64_t i = 0; i < out_a.numel(); ++i) {
    LLM_CHECK_EQ(out_a.value().data()[i], out_b.value().data()[i]);
  }
}

LLM_TEST(Jepa, MeanSpanSeparateLrAndVicregTargetStdFinite) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 4, 2);
  llm::train::TrainConfig cfg = jepa_base_config();
  cfg.steps = 6;
  cfg.jepa = true;
  cfg.jepa_lambda = 1.0f;
  cfg.jepa_target = 1;
  cfg.jepa_k = 2;
  cfg.jepa_dim = 8;
  cfg.jepa_lr_mult = 5.0f;
  cfg.jepa_loss_kind = 1;
  cfg.jepa_vicreg = 1.0f;
  cfg.jepa_vicreg_mode = 1;
  cfg.checkpoint_path = "test_jepa_span.llmw";
  Model model(config, 77);
  const llm::train::TrainReport r = llm::train::train(&model, dataset, cfg);
  LLM_CHECK(r.jepa_enabled);
  LLM_CHECK_EQ(r.jepa_steps, static_cast<int64_t>(6));
  LLM_CHECK_EQ(r.jepa_target, static_cast<int64_t>(1));
  LLM_CHECK(std::isfinite(r.jepa_loss_mean));
  LLM_CHECK(std::isfinite(r.jepa_inv_mean));
  LLM_CHECK(std::isfinite(r.jepa_var_mean));
  LLM_CHECK(std::isfinite(r.jepa_cov_mean));
  LLM_CHECK(r.jepa_p_norm_mean > 0.0f);
  LLM_CHECK(r.jepa_z_norm_mean > 0.0f);
  LLM_CHECK(r.jepa_pred_grad_norm_mean > 0.0f);
}

LLM_TEST(Jepa, ViewMaskedZeroLambdaBitForBit) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 3, 1);
  const llm::train::TrainConfig base = jepa_base_config();

  llm::train::TrainConfig off = base;
  off.checkpoint_path = "test_jepa_voff.llmw";
  llm::train::TrainConfig view0 = base;
  view0.jepa = true;
  view0.jepa_view = 1;
  view0.jepa_view_target = 1;
  view0.jepa_lambda = 0.0f;
  view0.checkpoint_path = "test_jepa_vzero.llmw";

  Model model_off(config, 91);
  Model model_view0(config, 91);
  const llm::train::TrainReport report_off =
      llm::train::train(&model_off, dataset, off);
  const llm::train::TrainReport report_view0 =
      llm::train::train(&model_view0, dataset, view0);

  LLM_CHECK(!report_off.jepa_enabled);
  LLM_CHECK(!report_view0.jepa_enabled);
  LLM_CHECK_EQ(report_view0.jepa_steps, static_cast<int64_t>(0));
  LLM_CHECK_EQ(report_off.train_loss.size(), report_view0.train_loss.size());
  for (std::size_t i = 0; i < report_off.train_loss.size(); ++i) {
    LLM_CHECK_EQ(report_off.train_loss[i], report_view0.train_loss[i]);
    LLM_CHECK_EQ(report_off.grad_norm[i], report_view0.grad_norm[i]);
  }
  LLM_CHECK_EQ(report_off.final_validation_loss,
               report_view0.final_validation_loss);
  jepa_remove_checkpoint("test_jepa_voff.llmw");
  jepa_remove_checkpoint("test_jepa_vzero.llmw");
}

LLM_TEST(Jepa, LambdaRampAndStopWindow) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 4, 2);
  llm::train::TrainConfig cfg = jepa_base_config();
  cfg.steps = 8;
  cfg.jepa = true;
  cfg.jepa_lambda = 0.5f;
  cfg.jepa_lambda_ramp = 4;
  cfg.jepa_stop = 6;
  cfg.jepa_target = 1;
  cfg.jepa_k = 2;
  cfg.jepa_dim = 8;
  cfg.jepa_lr_mult = 5.0f;
  cfg.jepa_loss_kind = 1;
  cfg.jepa_vicreg = 0.0f;
  cfg.checkpoint_path = "test_jepa_ramp_a.llmw";

  llm::train::TrainConfig cfg_b = cfg;
  cfg_b.checkpoint_path = "test_jepa_ramp_b.llmw";
  Model a(config, 88);
  Model b(config, 88);
  const llm::train::TrainReport ra = llm::train::train(&a, dataset, cfg);
  const llm::train::TrainReport rb = llm::train::train(&b, dataset, cfg_b);

  LLM_CHECK(ra.jepa_enabled);
  LLM_CHECK_EQ(ra.jepa_steps, static_cast<int64_t>(6));
  LLM_CHECK_EQ(ra.jepa_lambda_ramp, static_cast<int64_t>(4));
  LLM_CHECK_EQ(ra.jepa_stop, static_cast<int64_t>(6));
  // lambda_eff = 0.5 * [1/4, 2/4, 3/4, 4/4, 4/4, 4/4]; среднее = 0.375.
  LLM_CHECK(std::fabs(ra.jepa_lambda_eff_mean - 0.375f) < 1e-5f);
  LLM_CHECK(std::isfinite(ra.jepa_loss_mean));
  LLM_CHECK(ra.jepa_loss.size() == static_cast<std::size_t>(6));
  LLM_CHECK_EQ(ra.train_loss.size(), rb.train_loss.size());
  for (std::size_t i = 0; i < ra.train_loss.size(); ++i) {
    LLM_CHECK_EQ(ra.train_loss[i], rb.train_loss[i]);
    LLM_CHECK_EQ(ra.grad_norm[i], rb.grad_norm[i]);
  }
  jepa_remove_checkpoint("test_jepa_ramp_a.llmw");
  jepa_remove_checkpoint("test_jepa_ramp_b.llmw");
}

LLM_TEST(Jepa, MaskedViewSelfFiniteDeterministicAndCheckpoint) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 4, 3);
  llm::train::TrainConfig cfg = jepa_base_config();
  cfg.steps = 6;
  cfg.jepa = true;
  cfg.jepa_lambda = 0.1f;
  cfg.jepa_lambda_ramp = 0;
  cfg.jepa_stop = 0;
  cfg.jepa_view = 1;
  cfg.jepa_view_target = 1;  // self: 2 forward, без EMA-учителя
  cfg.jepa_dim = 8;
  cfg.jepa_lr_mult = 5.0f;
  cfg.jepa_loss_kind = 1;
  cfg.jepa_vicreg = 0.0f;
  cfg.jepa_mask_blocks = 1;
  cfg.jepa_mask_len = 2;
  cfg.jepa_mask_id = 0;
  cfg.checkpoint_path = "test_jepa_view_self_a.llmw";

  llm::train::TrainConfig cfg_b = cfg;
  cfg_b.checkpoint_path = "test_jepa_view_self_b.llmw";
  Model a(config, 67);
  Model b(config, 67);
  const llm::train::TrainReport ra = llm::train::train(&a, dataset, cfg);
  const llm::train::TrainReport rb = llm::train::train(&b, dataset, cfg_b);
  LLM_CHECK(ra.jepa_enabled);
  LLM_CHECK_EQ(ra.jepa_view, static_cast<int64_t>(1));
  LLM_CHECK_EQ(ra.jepa_view_target, static_cast<int64_t>(1));
  LLM_CHECK_EQ(ra.jepa_steps, static_cast<int64_t>(6));
  LLM_CHECK(std::isfinite(ra.jepa_loss_mean));
  LLM_CHECK(ra.jepa_p_norm_mean > 0.0f);
  LLM_CHECK(ra.jepa_z_norm_mean > 0.0f);
  LLM_CHECK(ra.jepa_pred_grad_norm_mean > 0.0f);
  LLM_CHECK_EQ(ra.train_loss.size(), rb.train_loss.size());
  for (std::size_t i = 0; i < ra.train_loss.size(); ++i) {
    LLM_CHECK_EQ(ra.train_loss[i], rb.train_loss[i]);
    LLM_CHECK_EQ(ra.grad_norm[i], rb.grad_norm[i]);
  }
  // Чекпоинт хранит только модель; после загрузки forward совпадает.
  Model loaded(config, 999);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(cfg.checkpoint_path, &loaded),
               static_cast<int64_t>(cfg.steps));
  const std::vector<int32_t> ids =
      jepa_random_ids(2 * 8, config.vocab_size, 41);
  const Var x = a.forward(ids, 2, 8);
  const Var y = loaded.forward(ids, 2, 8);
  for (int64_t i = 0; i < x.numel(); ++i) {
    LLM_CHECK_EQ(x.value().data()[i], y.value().data()[i]);
  }
  jepa_remove_checkpoint("test_jepa_view_self_a.llmw");
  jepa_remove_checkpoint("test_jepa_view_self_b.llmw");
}

LLM_TEST(Jepa, MaskedViewEmaFinite) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 4, 1);
  llm::train::TrainConfig cfg = jepa_base_config();
  cfg.steps = 5;
  cfg.jepa = true;
  cfg.jepa_lambda = 0.1f;
  cfg.jepa_view = 1;
  cfg.jepa_view_target = 0;  // ema
  cfg.jepa_dim = 8;
  cfg.jepa_lr_mult = 5.0f;
  cfg.jepa_loss_kind = 1;
  cfg.jepa_vicreg = 0.0f;
  cfg.jepa_mask_blocks = 1;
  cfg.jepa_mask_len = 2;
  cfg.jepa_mask_id = 0;
  cfg.checkpoint_path = "test_jepa_view_ema.llmw";
  Model model(config, 73);
  const llm::train::TrainReport r = llm::train::train(&model, dataset, cfg);
  LLM_CHECK(r.jepa_enabled);
  LLM_CHECK_EQ(r.jepa_view, static_cast<int64_t>(1));
  LLM_CHECK_EQ(r.jepa_view_target, static_cast<int64_t>(0));
  LLM_CHECK_EQ(r.jepa_steps, static_cast<int64_t>(5));
  LLM_CHECK(std::isfinite(r.jepa_loss_mean));
  LLM_CHECK(r.jepa_p_norm_mean > 0.0f);
  LLM_CHECK(r.jepa_z_norm_mean > 0.0f);
  LLM_CHECK(r.jepa_pred_grad_norm_mean > 0.0f);
  jepa_remove_checkpoint("test_jepa_view_ema.llmw");
}

LLM_TEST(Jepa, InfoNceLossFinite) {
  const ModelConfig config = jepa_test_config();
  const llm::data::TokenDataset dataset = jepa_dataset(config, 4, 2);
  llm::train::TrainConfig cfg = jepa_base_config();
  cfg.steps = 4;
  cfg.jepa = true;
  cfg.jepa_lambda = 0.1f;
  cfg.jepa_target = 1;
  cfg.jepa_k = 2;
  cfg.jepa_dim = 8;
  cfg.jepa_lr_mult = 5.0f;
  cfg.jepa_loss_kind = 2;
  cfg.jepa_temperature = 0.1f;
  cfg.jepa_vicreg = 0.0f;
  cfg.checkpoint_path = "test_jepa_infonce.llmw";
  Model model(config, 51);
  const llm::train::TrainReport r = llm::train::train(&model, dataset, cfg);
  LLM_CHECK(r.jepa_enabled);
  LLM_CHECK_EQ(r.jepa_loss_kind, static_cast<int64_t>(2));
  LLM_CHECK_EQ(r.jepa_steps, static_cast<int64_t>(4));
  LLM_CHECK(std::isfinite(r.jepa_loss_mean));
  LLM_CHECK(r.jepa_loss_mean >= 0.0f);
  LLM_CHECK(r.jepa_p_norm_mean > 0.0f);
  LLM_CHECK(r.jepa_z_norm_mean > 0.0f);
  LLM_CHECK(r.jepa_pred_grad_norm_mean > 0.0f);
  jepa_remove_checkpoint("test_jepa_infonce.llmw");
}
