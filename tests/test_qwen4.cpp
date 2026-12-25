// Qwen4 core (этап 1): конфиг, инициализация, golden-сверка с Python-
// эталоном, градиенты, KV-кэш, чекпоинт (v24 + чтение v22).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "autograd/nn.h"
#include "core/random.h"
#include "nn/config.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::Tensor;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::nn::NormKind;
using llm::nn::OutputGateAct;
using llm::nn::PositionKind;
using llm::nn::FfnKind;

// Та же конфигурация, что в qwen4_core_golden.py.
ModelConfig golden_config() {
  ModelConfig c;
  c.vocab_size = 11;
  c.d_model = 8;
  c.n_layers = 2;
  c.n_heads = 2;
  c.n_kv_heads = 1;
  c.max_seq_len = 8;
  c.ffn_hidden = 12;
  c.rope_theta = 1.0e7f;
  c.norm_eps = 1.0e-6f;
  c.norm = NormKind::kGemmaRmsNorm;
  c.position = PositionKind::kRope;
  c.ffn = FfnKind::kSwiGlu;
  c.qk_norm = true;
  c.attn_output_gate = true;
  c.tie_embeddings = false;
  c.head_dim_override = 16;
  c.partial_rope_dim = 4;
  c.full_attention_interval = 2;
  c.layer_linear_attention = {1, 0};
  c.linear_conv_kernel = 3;
  c.linear_key_head_dim = 4;
  c.linear_value_head_dim = 4;
  c.linear_num_key_heads = 2;
  c.linear_num_value_heads = 4;
  c.linear_output_gate = OutputGateAct::kSigmoid;
  c.n_routed_experts = 4;
  c.top_k_experts = 2;
  c.n_shared_experts = 1;
  c.moe_ffn_hidden = 6;
  c.shared_expert_hidden = 6;
  c.moe_shared_sigmoid_gate = true;
  c.moe_norm_topk_prob = true;
  c.moe_aux_loss_coef = 0.001f;
  c.moe_routed_scale = 1.0f;
  c.moe_aux_loss_global = true;
  c.validate();
  return c;
}

uint64_t fnv1a64(const std::string& text) {
  uint64_t hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < text.size(); ++i) {
    hash ^= static_cast<unsigned char>(text[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

// Детерминированное заполнение параметров (то же в Python-эталоне).
void fill_lcg(std::vector<llm::nn::NamedParameter>* params) {
  for (std::size_t p = 0; p < params->size(); ++p) {
    Tensor& value = (*params)[p].value->value();
    uint32_t state =
        static_cast<uint32_t>(fnv1a64((*params)[p].name) & 0xffffffffu);
    float* data = value.data();
    for (int64_t i = 0; i < value.numel(); ++i) {
      state = state * 1664525u + 1013904223u;
      const uint32_t top = (state >> 8) & 0xffffffu;
      const float u = static_cast<float>(top) / 16777216.0f;
      data[i] = (u * 2.0f - 1.0f) * 0.25f;
    }
  }
}

double tensor_sum_abs(const Tensor& t) {
  double sum = 0.0;
  for (int64_t i = 0; i < t.numel(); ++i) {
    sum += std::fabs(static_cast<double>(t.data()[i]));
  }
  return sum;
}

// Эталон из qwen4_core_golden.py (ids = {1, 3, 7, 2}, batch=1, seq=4).
static const double kGoldenLogits[44] = {
    0.046284712, -0.383457426, -0.194290468, -0.344356933, 0.125501952,
    -0.391052144, -0.069560108, 0.005649153, -0.692739018, 0.187952499,
    -0.072066873, 0.099882779, -0.112673211, 0.166514617, 0.028471698,
    -0.172269659, 0.326256056, 0.546561012, 0.794162589, -0.440013373,
    0.430997849, 0.021719524, -0.587421872, 0.059161100, -0.149980452,
    0.061846816, 0.172724712, 0.241355646, -0.055387113, 0.132663623,
    -0.160892338, 0.832986540, -0.337303423, 0.803726359, 0.223356588,
    0.190448680, -0.226289067, 0.250521625, 0.312585015, 0.408768263,
    0.444588864, 0.137417738, -0.079665222, 0.004383952};
static const double kGoldenLoss = 2.354246668;

const Tensor* find_param_tensor(
    const std::vector<llm::nn::NamedParameter>& params,
    const std::string& name) {
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name == name) {
      return &params[i].value->value();
    }
  }
  return nullptr;
}

}  // namespace

LLM_TEST(Qwen4, ConfigValidateAndParams) {
  const ModelConfig config = golden_config();
  LLM_CHECK(config.has_qwen35_features());
  LLM_CHECK(config.has_qwen4_features());
  LLM_CHECK(!config.has_gemma4_features());
  LLM_CHECK(config.moe_shared_sigmoid_gate);
  LLM_CHECK(config.moe_norm_topk_prob);
  LLM_CHECK(config.moe_aux_loss_global);
  LLM_CHECK_EQ(config.shared_expert_hidden, static_cast<int64_t>(6));
  LLM_CHECK(config.linear_output_gate == OutputGateAct::kSigmoid);

  const std::string text = config.to_string();
  LLM_CHECK(text.find("norm=gemma_rms") != std::string::npos);
  LLM_CHECK(text.find("shared_sigmoid_gate") != std::string::npos);
  LLM_CHECK(text.find("norm_topk") != std::string::npos);
  LLM_CHECK(text.find("aux_global") != std::string::npos);
  LLM_CHECK(text.find("linear_gate=sigmoid") != std::string::npos);
  LLM_CHECK(text.find("untied") != std::string::npos);

  Model model(config, 1);
  LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                "Qwen4 core: по факту " << model.parameter_count()
                                        << ", по формуле "
                                        << config.parameter_count());

  // Новые поля участвуют в operator==.
  ModelConfig changed = config;
  changed.moe_norm_topk_prob = false;
  LLM_CHECK(config != changed);
  changed = config;
  changed.moe_shared_sigmoid_gate = false;
  LLM_CHECK(config != changed);
  changed = config;
  changed.shared_expert_hidden = 0;
  LLM_CHECK(config != changed);
  changed = config;
  changed.linear_output_gate = OutputGateAct::kSilu;
  LLM_CHECK(config != changed);
  changed = config;
  changed.moe_aux_loss_global = false;
  LLM_CHECK(config != changed);

  // Негативные проверки validate().
  ModelConfig bad = config;
  bad.moe_norm_topk_prob = false;  // Qwen4-режим требует true
  LLM_EXPECT_THROWS(bad.validate());

  bad = config;
  bad.moe_sigmoid_score = true;
  LLM_EXPECT_THROWS(bad.validate());

  bad = config;
  bad.linear_output_gate = OutputGateAct::kSilu;
  LLM_EXPECT_THROWS(bad.validate());

  bad = config;
  bad.shared_expert_hidden = 7;
  LLM_EXPECT_THROWS(bad.validate());

  bad = config;
  bad.linear_value_head_dim = 8;
  LLM_EXPECT_THROWS(bad.validate());

  // MoE + hybrid без Qwen4-признаков по-прежнему запрещено.
  bad = config;
  bad.moe_shared_sigmoid_gate = false;
  bad.moe_norm_topk_prob = false;
  bad.moe_aux_loss_global = false;
  bad.linear_output_gate = OutputGateAct::kSilu;
  bad.shared_expert_hidden = 0;
  bad.norm = NormKind::kRmsNorm;
  LLM_CHECK(!bad.has_qwen4_features());
  LLM_EXPECT_THROWS(bad.validate());

  // Новые MoE-поля без MoE запрещены.
  ModelConfig dense = ModelConfig::nano();
  dense.moe_shared_sigmoid_gate = true;
  LLM_EXPECT_THROWS(dense.validate());
}

LLM_TEST(Qwen4, ExistingPresetsStayNeutral) {
  const ModelConfig presets[] = {
      ModelConfig::nano(),      ModelConfig::tiny(),
      ModelConfig::small(),     ModelConfig::gemma1(),
      ModelConfig::gemma2(),    ModelConfig::gemma3(),
      ModelConfig::gemma4(),    ModelConfig::qwen2(),
      ModelConfig::qwen3(),     ModelConfig::qwen35(),
      ModelConfig::tessera(),   ModelConfig::tessera_long(),
      ModelConfig::tessera_hybrid(), ModelConfig::tessera_shared(),
      ModelConfig::tessera_wide(), ModelConfig::tessera_wide_hd64(),
      ModelConfig::tessera_8l_wide_hd64(),
      ModelConfig::tessera_4l_wide_hd64(),
      ModelConfig::tessera_wide_shared(),
      ModelConfig::tessera_wide_hybrid(),
      ModelConfig::deepseek_mla(), ModelConfig::deepseek_v2(),
      ModelConfig::deepseek_v3(), ModelConfig::mistral_dense(),
      ModelConfig::mistral_dense_tied()};
  const std::size_t n = sizeof(presets) / sizeof(presets[0]);
  for (std::size_t i = 0; i < n; ++i) {
    presets[i].validate();
    LLM_CHECK_MSG(!presets[i].has_qwen4_features(),
                  presets[i].to_string() << ": Qwen4-флаг включён по умолчанию");
    LLM_CHECK(!presets[i].moe_shared_sigmoid_gate);
    LLM_CHECK(!presets[i].moe_norm_topk_prob);
    LLM_CHECK_EQ(presets[i].shared_expert_hidden, static_cast<int64_t>(0));
    LLM_CHECK(!presets[i].moe_aux_loss_global);
    LLM_CHECK(presets[i].linear_output_gate == OutputGateAct::kSilu);
    const std::string text = presets[i].to_string();
    LLM_CHECK(text.find("shared_sigmoid_gate") == std::string::npos);
    LLM_CHECK(text.find("norm_topk") == std::string::npos);
    LLM_CHECK(text.find("linear_gate=sigmoid") == std::string::npos);
  }
}

LLM_TEST(Qwen4, OverridesParseNewFields) {
  const std::string spec =
      "qwen35:norm=gemma_rmsnorm,tie_embeddings=false,"
      "linear_num_value_heads=4,linear_output_gate=sigmoid,"
      "n_routed_experts=4,top_k_experts=2,n_shared_experts=1,"
      "moe_ffn_hidden=24,shared_expert_hidden=24,"
      "moe_shared_sigmoid_gate=true,moe_norm_topk_prob=true,"
      "moe_aux_loss_global=true,moe_aux_loss_coef=0.001";
  const ModelConfig config = ModelConfig::by_name(spec);
  LLM_CHECK(config.norm == NormKind::kGemmaRmsNorm);
  LLM_CHECK(!config.tie_embeddings);
  LLM_CHECK(config.has_qwen4_features());
  LLM_CHECK(config.uses_moe());
  LLM_CHECK_EQ(config.linear_num_value_heads, static_cast<int64_t>(4));
  LLM_CHECK(config.moe_shared_sigmoid_gate);
  LLM_CHECK(config.moe_norm_topk_prob);
  LLM_CHECK(config.moe_aux_loss_global);
  LLM_CHECK_EQ(config.shared_expert_hidden, static_cast<int64_t>(24));
  LLM_CHECK(config.linear_output_gate == OutputGateAct::kSigmoid);

  Model model(config, 5);
  LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                "override-пресет: по факту " << model.parameter_count()
                                             << ", по формуле "
                                             << config.parameter_count());

  // Старый MoE-пресет принимает совместимый режим aux без Qwen4-режима.
  ModelConfig v2 = ModelConfig::by_name("deepseek_v2:moe_aux_loss_global=true");
  LLM_CHECK(v2.moe_aux_loss_global);
  LLM_CHECK(!v2.has_qwen4_features());
  v2.validate();

  // Алиас design-имени moe_shared_gate.
  ModelConfig alias = ModelConfig::by_name(
      "qwen35:norm=gemma_rmsnorm,tie_embeddings=false,"
      "linear_num_value_heads=4,linear_output_gate=sigmoid,"
      "n_routed_experts=4,top_k_experts=2,n_shared_experts=1,"
      "moe_ffn_hidden=24,moe_shared_gate=true,moe_norm_topk_prob=true");
  LLM_CHECK(alias.moe_shared_sigmoid_gate);
  alias.validate();
}

LLM_TEST(Qwen4, InitWeightsMatchHF) {
  const ModelConfig config = golden_config();
  Model model(config, 9);
  const std::vector<llm::nn::NamedParameter> params = model.parameters();

  const Tensor* attn_norm =
      find_param_tensor(params, "block.0.attention_norm.weight");
  LLM_CHECK(attn_norm != nullptr);
  for (int64_t i = 0; i < attn_norm->numel(); ++i) {
    LLM_CHECK_EQ(attn_norm->data()[i], 0.0f);  // (1 + w), w стартует с нуля
  }
  const Tensor* final_norm = find_param_tensor(params, "final_norm.weight");
  LLM_CHECK(final_norm != nullptr);
  for (int64_t i = 0; i < final_norm->numel(); ++i) {
    LLM_CHECK_EQ(final_norm->data()[i], 0.0f);
  }
  const Tensor* q_norm =
      find_param_tensor(params, "block.1.attention.query_norm");
  const Tensor* k_norm =
      find_param_tensor(params, "block.1.attention.key_norm");
  LLM_CHECK(q_norm != nullptr && k_norm != nullptr);
  LLM_CHECK_EQ(q_norm->dim(0), config.head_dim());
  for (int64_t i = 0; i < q_norm->numel(); ++i) {
    LLM_CHECK_EQ(q_norm->data()[i], 0.0f);
    LLM_CHECK_EQ(k_norm->data()[i], 0.0f);
  }

  const Tensor* gdn_norm =
      find_param_tensor(params, "block.0.linear_attention.norm.weight");
  const Tensor* dt_bias =
      find_param_tensor(params, "block.0.linear_attention.dt_bias");
  const Tensor* a_log =
      find_param_tensor(params, "block.0.linear_attention.a_log");
  LLM_CHECK(gdn_norm != nullptr && dt_bias != nullptr && a_log != nullptr);
  LLM_CHECK_EQ(gdn_norm->numel(), config.linear_value_head_dim);
  for (int64_t i = 0; i < gdn_norm->numel(); ++i) {
    LLM_CHECK_EQ(gdn_norm->data()[i], 1.0f);  // RMSNormGated: ones, не 1+w
  }
  for (int64_t i = 0; i < dt_bias->numel(); ++i) {
    LLM_CHECK_EQ(dt_bias->data()[i], 1.0f);
  }
  const double a_lo = std::log(0.01);
  const double a_hi = std::log(16.0);
  for (int64_t i = 0; i < a_log->numel(); ++i) {
    const double v = static_cast<double>(a_log->data()[i]);
    LLM_CHECK(v >= a_lo - 1e-6 && v <= a_hi + 1e-6);
  }

  const Tensor* shared_gate =
      find_param_tensor(params, "block.0.moe.shared_gate.weight");
  LLM_CHECK(shared_gate != nullptr);
  LLM_CHECK_EQ(shared_gate->dim(0), config.d_model);
  LLM_CHECK_EQ(shared_gate->dim(1), static_cast<int64_t>(1));
  LLM_CHECK(find_param_tensor(params, "lm_head.weight") != nullptr);
  LLM_CHECK(find_param_tensor(params, "block.1.attention.query.weight") !=
            nullptr);
  const Tensor* query =
      find_param_tensor(params, "block.1.attention.query.weight");
  LLM_CHECK_EQ(query->dim(1),
               config.n_heads * config.head_dim() * 2);
}

LLM_TEST(Qwen4, GoldensMatchPythonReference) {
  const ModelConfig config = golden_config();
  Model model(config, 123);
  fill_lcg(&model.parameters());  // параметры изменяются на месте

  const std::vector<int32_t> ids = {1, 3, 7, 2};
  const Var logits = model.forward(ids, 1, 4);
  const Tensor dense = logits.value().contiguous();
  LLM_CHECK_EQ(dense.numel(), static_cast<int64_t>(44));
  for (int64_t i = 0; i < dense.numel(); ++i) {
    LLM_EXPECT_NEAR(dense.data()[i], kGoldenLogits[i], 2e-4);
  }

  const Var loss = model.loss(ids, 1, 4);
  LLM_EXPECT_NEAR(*loss.value().data(), kGoldenLoss, 2e-4);

  // Детерминизм: ещё один проход и вторая модель с теми же весами.
  const Tensor again = model.forward(ids, 1, 4).value().contiguous();
  for (int64_t i = 0; i < dense.numel(); ++i) {
    LLM_CHECK_EQ(again.data()[i], dense.data()[i]);
  }
  Model twin(config, 999);
  fill_lcg(&twin.parameters());
  const Tensor twin_logits = twin.forward(ids, 1, 4).value().contiguous();
  for (int64_t i = 0; i < dense.numel(); ++i) {
    LLM_CHECK_EQ(twin_logits.data()[i], dense.data()[i]);
  }
}

LLM_TEST(Qwen4, BackwardFiniteAndAuxGlobalDiffers) {
  const ModelConfig config = golden_config();
  Model model(config, 17);
  const std::vector<int32_t> ids = {1, 3, 7, 2};
  Var loss = model.loss(ids, 1, 4);
  loss.backward();

  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  bool saw_shared_gate = false;
  bool saw_a_log = false;
  for (std::size_t i = 0; i < params.size(); ++i) {
    const Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    LLM_CHECK(grad.shape() == params[i].value->value().shape());
    for (int64_t k = 0; k < grad.numel(); ++k) {
      LLM_CHECK_MSG(std::isfinite(static_cast<double>(grad.data()[k])),
                    "нефинитный градиент у " << params[i].name);
    }
    if (params[i].name == "block.0.moe.shared_gate.weight") {
      saw_shared_gate = tensor_sum_abs(grad) > 0.0;
    }
    if (params[i].name == "block.0.linear_attention.a_log") {
      saw_a_log = tensor_sum_abs(grad) > 0.0;
    }
  }
  LLM_CHECK(saw_shared_gate);
  LLM_CHECK(saw_a_log);

  // Глобальный aux-loss реально влияет на потерю.
  ModelConfig no_aux = config;
  no_aux.moe_aux_loss_coef = 0.0f;
  no_aux.validate();
  Model model_no_aux(no_aux, 17);
  const double l1 = *model.loss(ids, 1, 4).value().data();
  const double l0 = *model_no_aux.loss(ids, 1, 4).value().data();
  LLM_CHECK_MSG(l1 > l0 && l1 - l0 < 0.05, "aux-loss не повлиял: " << l1
                                                                  << " vs "
                                                                  << l0);
}

LLM_TEST(Qwen4, KvCacheMatchesFullForward) {
  const ModelConfig config = golden_config();
  Model model(config, 43);
  const std::vector<int32_t> ids = {1, 3, 7, 2};
  const Tensor full = model.forward(ids, 1, 4).value().contiguous();

  llm::nn::KvCache cache(config, 1);
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < 4; ++pos) {
    const Tensor step =
        model
            .forward(std::vector<int32_t>(
                         1, ids[static_cast<std::size_t>(pos)]),
                     1, 1, pos, &cache)
            .value()
            .contiguous();
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v],
                      full.data()[pos * config.vocab_size + v], 1e-3);
    }
  }
}

LLM_TEST(Qwen4, CheckpointRoundTripV24AndOldV22) {
  const std::string path = "test_qwen4_v24.llmw";
  const std::string old_path = "test_qwen4_v22.llmw";
  const ModelConfig config = golden_config();
  {
    Model saved(config, 31);
    llm::serialize::save_checkpoint(path, &saved, 77);
    LLM_CHECK(llm::serialize::read_config(path) == config);
    const std::vector<int32_t> ids = {1, 3, 7, 2};
    const Tensor a = saved.forward(ids, 1, 4).value().contiguous();
    Model loaded(config, 555);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &loaded),
                 static_cast<int64_t>(77));
    const Tensor b = loaded.forward(ids, 1, 4).value().contiguous();
    for (int64_t i = 0; i < a.numel(); ++i) {
      LLM_CHECK_EQ(a.data()[i], b.data()[i]);
    }
  }
  // Проверяем, что в заголовке версия 24.
  {
    std::ifstream in(path.c_str(), std::ios::binary);
    uint32_t magic = 0;
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&magic), 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    LLM_CHECK_EQ(magic, 0x574d4c4cu);
    LLM_CHECK_EQ(version, 24u);
  }

  // Старый формат v22: qwen35-чекпоинт без новых полей читается с дефолтами.
  {
    const ModelConfig base = ModelConfig::qwen35();
    Model saved(base, 41);
    const std::string v24_path = "test_qwen4_base_v24.llmw";
    llm::serialize::save_checkpoint(v24_path, &saved, 5);
    std::ifstream in(v24_path.c_str(), std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    std::string bytes = buffer.str();
    in.close();
    std::remove(v24_path.c_str());

    // Конфиг qwen35 в v24 занимает 507 байт, последние 12 — поля v24.
    const std::size_t config_end = 16 + 507;
    LLM_CHECK_GT(bytes.size(), config_end + 12);
    LLM_CHECK_MSG(bytes[config_end + 0] == 5 && bytes[config_end + 1] == 0 &&
                      bytes[config_end + 2] == 0 && bytes[config_end + 3] == 0,
                  "смещение конца конфигурации изменилось");
    bytes[4] = 22;  // версия v22
    bytes[5] = 0;
    bytes[6] = 0;
    bytes[7] = 0;
    bytes.erase(config_end - 12, 12);
    {
      std::ofstream out(old_path.c_str(), std::ios::binary);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    const ModelConfig old_config = llm::serialize::read_config(old_path);
    LLM_CHECK(old_config == base);  // новые поля — дефолтные
    LLM_CHECK(!old_config.has_qwen4_features());
    Model loaded(base, 999);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(old_path, &loaded),
                 static_cast<int64_t>(5));
    const std::vector<int32_t> ids = {1, 2, 3, 4};
    const Tensor a = saved.forward(ids, 1, 4).value().contiguous();
    const Tensor b = loaded.forward(ids, 1, 4).value().contiguous();
    for (int64_t i = 0; i < a.numel(); ++i) {
      LLM_CHECK_EQ(a.data()[i], b.data()[i]);
    }
  }
  std::remove(path.c_str());
  std::remove(old_path.c_str());
}
