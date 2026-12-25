// Qwen4 core (этап 1): конфиг, инициализация, golden-сверка с Python-
// эталоном, градиенты, KV-кэш, чекпоинт (v24 + чтение v22).

#include <algorithm>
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

// Та же конфигурация + HC, что в qwen4_hc_golden.py.
ModelConfig hc_golden_config() {
  ModelConfig c = golden_config();
  c.hc_count = 4;
  c.hc_lowrank = 4;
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

// Эталон из qwen4_hc_golden.py (HC: hc_count=4, hc_lowrank=4, ids = {1,3,7,2}).
static const double kHcGoldenLogits[44] = {
    0.05948176375726733,   -0.21488901509256364, -0.10207285338668043,
    -0.1834421219289111,    0.0917278127653984,  -0.20045118427609473,
    -0.030328843319057015, -0.043415261676040436, -0.3237453033166457,
    0.05295110732291679,   -0.039273779785215936, -0.0972285911481379,
    -0.022513864014523065,  0.0959562595019927,   0.11352087053282295,
    -0.13473430820710083,   0.15898998645800438,  0.23448014074743323,
    0.3360335620783117,    -0.051154631381111385, 0.19634458997449508,
    0.03435685657263595,   -0.41578379609116417,  0.07191784884763663,
    -0.08339230231175758,   0.07471002889883155,  0.09158328505373468,
    -0.004076820058269866, -0.11548517871814962, -0.049008582447391875,
    0.10855214253080732,    0.30358496956702646, -0.14152133162925506,
    0.38115517629470475,    0.11176933224255757,  0.061614983633140386,
    -0.16715973044744187,   0.2498738604443222,   0.12058724755846173,
    0.19408305846779453,    0.1990850338598784,   0.14579326565727868,
    0.05107540880231364,   -0.05194389138914405};
static const double kHcGoldenLoss = 2.380793763340525;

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
    LLM_CHECK(!presets[i].uses_hc());
    LLM_CHECK_EQ(presets[i].hc_count, static_cast<int64_t>(0));
    LLM_CHECK_EQ(presets[i].hc_lowrank, static_cast<int64_t>(0));
    const std::string text = presets[i].to_string();
    LLM_CHECK(text.find("shared_sigmoid_gate") == std::string::npos);
    LLM_CHECK(text.find("norm_topk") == std::string::npos);
    LLM_CHECK(text.find("linear_gate=sigmoid") == std::string::npos);
    LLM_CHECK(text.find("hc=") == std::string::npos);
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
    const std::size_t config_end = 16 + 523;
    LLM_CHECK_GT(bytes.size(), config_end + 28);
    LLM_CHECK_MSG(bytes[config_end + 0] == 5 && bytes[config_end + 1] == 0 &&
                      bytes[config_end + 2] == 0 && bytes[config_end + 3] == 0,
                  "смещение конца конфигурации изменилось");
    bytes[4] = 22;  // версия v22
    bytes[5] = 0;
    bytes[6] = 0;
    bytes[7] = 0;
    bytes.erase(config_end - 28, 28);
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

LLM_TEST(Qwen4, HcConfigValidateAndParams) {
  const ModelConfig config = hc_golden_config();
  LLM_CHECK(config.uses_hc());
  LLM_CHECK(config.has_qwen4_features());
  LLM_CHECK_EQ(config.hc_count, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.hc_lowrank, static_cast<int64_t>(4));
  LLM_CHECK(!golden_config().uses_hc());

  const std::string text = config.to_string();
  LLM_CHECK(text.find("hc=4/lr4") != std::string::npos);
  LLM_CHECK(config.to_string().find("params=") != std::string::npos);

  Model model(config, 1);
  LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                "Qwen4 HC: по факту " << model.parameter_count()
                                     << ", по расчёту "
                                     << config.parameter_count());

  ModelConfig changed = config;
  changed.hc_count = 3;
  LLM_CHECK(config != changed);
  changed = config;
  changed.hc_lowrank = 2;
  LLM_CHECK(config != changed);

  // Негативные проверки validate().
  ModelConfig bad = config;
  bad.hc_lowrank = 0;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.hc_count = 1;  // hc_lowrank задан без HC
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.hc_count = -1;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.hc_lowrank = -1;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.cross_memory_rank = 4;
  bad.cross_memory_source_layer = 0;
  bad.cross_memory_target_layer = 1;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.mla_kv_rank = 16;
  bad.mla_rope_dim = 4;
  bad.n_kv_heads = bad.n_heads;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_dim = 4;
  LLM_EXPECT_THROWS(bad.validate());

  // hc_count=0/1 без hc_lowrank — старый путь, Qwen4 core остаётся валиден.
  bad = config;
  bad.hc_count = 0;
  bad.hc_lowrank = 0;
  LLM_CHECK(!bad.uses_hc());
  LLM_CHECK(bad.has_qwen4_features());
  bad.validate();
  bad = config;
  bad.hc_count = 1;
  bad.hc_lowrank = 0;
  LLM_CHECK(!bad.uses_hc());
  bad.validate();

  // Override-парсер.
  const ModelConfig parsed = ModelConfig::by_name(
      "qwen35:norm=gemma_rmsnorm,tie_embeddings=false,"
      "linear_num_value_heads=4,linear_output_gate=sigmoid,"
      "n_routed_experts=4,top_k_experts=2,n_shared_experts=1,"
      "moe_ffn_hidden=24,shared_expert_hidden=24,"
      "moe_shared_sigmoid_gate=true,moe_norm_topk_prob=true,"
      "moe_aux_loss_global=true,moe_aux_loss_coef=0.001,"
      "hc_count=4,hc_lowrank=8");
  LLM_CHECK(parsed.uses_hc());
  LLM_CHECK_EQ(parsed.hc_count, static_cast<int64_t>(4));
  LLM_CHECK_EQ(parsed.hc_lowrank, static_cast<int64_t>(8));
  Model parsed_model(parsed, 5);
  LLM_CHECK_EQ(parsed_model.parameter_count(), parsed.parameter_count());
}

LLM_TEST(Qwen4, HcInitWeightsAndInjection) {
  const ModelConfig config = hc_golden_config();
  Model model(config, 9);
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  const int64_t hc_dim = config.hc_count * config.d_model;

  // В HC-режиме отдельных pre-норм слоёв и final_norm нет.
  LLM_CHECK(find_param_tensor(params, "block.0.attention_norm.weight") ==
            nullptr);
  LLM_CHECK(find_param_tensor(params, "block.0.mlp_norm.weight") == nullptr);
  LLM_CHECK(find_param_tensor(params, "final_norm.weight") == nullptr);

  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const std::string modules[2] = {".attn_hyper_connection",
                                    ".mlp_hyper_connection"};
    for (int m = 0; m < 2; ++m) {
      const std::string base =
          "block." + std::to_string(layer) + modules[m];
      const Tensor* norm = find_param_tensor(params, base + ".hc_norm.weight");
      const Tensor* down =
          find_param_tensor(params, base + ".input_mix_weight_down.weight");
      const Tensor* up =
          find_param_tensor(params, base + ".input_mix_weight_up.weight");
      const Tensor* inject =
          find_param_tensor(params, base + ".block_inject_weight.weight");
      LLM_CHECK(norm != nullptr && down != nullptr && up != nullptr &&
                inject != nullptr);
      LLM_CHECK_EQ(norm->numel(), hc_dim);
      for (int64_t i = 0; i < norm->numel(); ++i) {
        LLM_CHECK_EQ(norm->data()[i], 0.0f);  // (1 + w), w стартует с нуля
      }
      LLM_CHECK_EQ(down->dim(0), hc_dim);
      LLM_CHECK_EQ(down->dim(1), config.hc_lowrank);
      LLM_CHECK_EQ(up->dim(0), config.hc_lowrank);
      LLM_CHECK_EQ(up->dim(1), hc_dim);
      LLM_CHECK_EQ(inject->dim(0), hc_dim);
      LLM_CHECK_EQ(inject->dim(1), config.hc_count);
      LLM_CHECK(tensor_sum_abs(*inject) > 0.0);
    }
  }
  const Tensor* mix_norm =
      find_param_tensor(params, "hyper_connection_mixer.hc_norm.weight");
  const Tensor* mix_down = find_param_tensor(
      params, "hyper_connection_mixer.input_mix_weight_down.weight");
  const Tensor* mix_up = find_param_tensor(
      params, "hyper_connection_mixer.input_mix_weight_up.weight");
  LLM_CHECK(mix_norm != nullptr && mix_down != nullptr && mix_up != nullptr);
  LLM_CHECK_EQ(mix_norm->numel(), hc_dim);
  for (int64_t i = 0; i < mix_norm->numel(); ++i) {
    LLM_CHECK_EQ(mix_norm->data()[i], 0.0f);
  }
  LLM_CHECK(find_param_tensor(
                params,
                "hyper_connection_mixer.block_inject_weight.weight") ==
            nullptr);

  // 2 * sigmoid(0) = 1.0: при нулевом block_inject_weight веса инъекции
  // ровно 1.0 (старт HF до обучения: bias нет, логиты ~0).
  {
    llm::Rng rng(77);
    llm::nn::GatedResidual residual(config, true, &rng);
    std::vector<llm::nn::NamedParameter> gr_params;
    residual.collect("gr", &gr_params);
    for (std::size_t i = 0; i < gr_params.size(); ++i) {
      if (gr_params[i].name == "gr.block_inject_weight.weight") {
        Tensor& values = gr_params[i].value->value();
        for (int64_t k = 0; k < values.numel(); ++k) {
          values.data()[k] = 0.0f;
        }
      }
    }
    const Var input = Var::constant(
        Tensor::full(llm::Shape({1, 2, hc_dim}), 0.5f));
    Var res;
    Var inj;
    const Var mixed = residual.forward_combine(input, &res, &inj);
    LLM_CHECK_EQ(mixed.shape().dim(2), config.d_model);
    LLM_CHECK_EQ(inj.shape().dim(2), config.hc_count);
    for (int64_t i = 0; i < inj.value().numel(); ++i) {
      LLM_EXPECT_NEAR(inj.value().data()[i], 1.0f, 1e-6f);
    }
  }

  // Детерминизм инициализации по seed.
  Model twin(config, 9);
  const std::vector<llm::nn::NamedParameter> twin_params =
      twin.parameters();
  LLM_CHECK_EQ(twin_params.size(), params.size());
  for (std::size_t i = 0; i < params.size(); ++i) {
    LLM_CHECK(params[i].name == twin_params[i].name);
    LLM_CHECK_EQ(params[i].value->numel(), twin_params[i].value->numel());
    const Tensor a = params[i].value->value().contiguous();
    const Tensor b = twin_params[i].value->value().contiguous();
    for (int64_t k = 0; k < a.numel(); ++k) {
      LLM_CHECK_EQ(a.data()[k], b.data()[k]);
    }
  }
}

LLM_TEST(Qwen4, HcGoldensMatchPythonReference) {
  const ModelConfig config = hc_golden_config();
  Model model(config, 123);
  fill_lcg(&model.parameters());

  const std::vector<int32_t> ids = {1, 3, 7, 2};
  const Var logits = model.forward(ids, 1, 4);
  const Tensor dense = logits.value().contiguous();
  LLM_CHECK_EQ(dense.numel(), static_cast<int64_t>(44));
  for (int64_t i = 0; i < dense.numel(); ++i) {
    LLM_EXPECT_NEAR(dense.data()[i], kHcGoldenLogits[i], 2e-4);
  }
  const Var loss = model.loss(ids, 1, 4);
  LLM_EXPECT_NEAR(*loss.value().data(), kHcGoldenLoss, 2e-4);

  // Детерминизм прохода и второй модели с теми же весами.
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

  // KV-кэш: пошаговый forward_last совпадает с полным forward.
  llm::nn::KvCache cache(config, 1);
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < 4; ++pos) {
    const Tensor step =
        model
            .forward_last(std::vector<int32_t>{ids[static_cast<std::size_t>(pos)]},
                          1, 1, pos, &cache)
            .value()
            .contiguous();
    LLM_CHECK_EQ(step.numel(), config.vocab_size);
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], dense.data()[pos * config.vocab_size + v],
                      2e-4);
    }
  }
}

LLM_TEST(Qwen4, HcBackwardFiniteAndNumeric) {
  const ModelConfig config = hc_golden_config();
  Model model(config, 17);
  fill_lcg(&model.parameters());
  const std::vector<int32_t> ids = {1, 3, 7, 2};
  Var loss = model.loss(ids, 1, 4);
  loss.backward();

  std::vector<llm::nn::NamedParameter> params = model.parameters();
  bool saw_down = false;
  bool saw_up = false;
  bool saw_inject = false;
  bool saw_norm = false;
  bool saw_mixer_norm = false;
  for (std::size_t i = 0; i < params.size(); ++i) {
    const Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    for (int64_t k = 0; k < grad.numel(); ++k) {
      LLM_CHECK_MSG(std::isfinite(static_cast<double>(grad.data()[k])),
                    "нефинитный градиент у " << params[i].name);
    }
    if (params[i].name ==
        "block.0.attn_hyper_connection.input_mix_weight_down.weight") {
      saw_down = tensor_sum_abs(grad) > 0.0;
    }
    if (params[i].name ==
        "block.0.attn_hyper_connection.input_mix_weight_up.weight") {
      saw_up = tensor_sum_abs(grad) > 0.0;
    }
    if (params[i].name ==
        "block.0.attn_hyper_connection.block_inject_weight.weight") {
      saw_inject = tensor_sum_abs(grad) > 0.0;
    }
    if (params[i].name == "block.0.attn_hyper_connection.hc_norm.weight") {
      saw_norm = tensor_sum_abs(grad) > 0.0;
    }
    if (params[i].name == "hyper_connection_mixer.hc_norm.weight") {
      saw_mixer_norm = tensor_sum_abs(grad) > 0.0;
    }
    params[i].value->zero_grad();
  }
  LLM_CHECK(saw_down && saw_up && saw_inject && saw_norm && saw_mixer_norm);

  // Численная сверка градиентов HC-параметров (analytic уже в zero_grad).
  const std::vector<std::string> target_names = {
      "block.0.attn_hyper_connection.hc_norm.weight",
      "block.0.attn_hyper_connection.input_mix_weight_down.weight",
      "block.0.attn_hyper_connection.input_mix_weight_up.weight",
      "block.0.attn_hyper_connection.block_inject_weight.weight",
      "block.1.mlp_hyper_connection.hc_norm.weight",
      "hyper_connection_mixer.input_mix_weight_down.weight",
      "hyper_connection_mixer.hc_norm.weight"};
  const float step = 1e-2f;
  int checked = 0;
  for (std::size_t t = 0; t < target_names.size(); ++t) {
    std::size_t param_index = params.size();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == target_names[t]) {
        param_index = i;
        break;
      }
    }
    LLM_CHECK(param_index < params.size());
    llm::nn::NamedParameter& parameter = params[param_index];
    Tensor& values = parameter.value->value();
    for (int64_t index = 0; index < values.numel(); index += 7) {
      // Аналитический градиент заново (после zero_grad).
      Var l = model.loss(ids, 1, 4);
      l.backward();
      const float analytic = parameter.value->grad().data()[index];
      for (std::size_t p = 0; p < params.size(); ++p) {
        params[p].value->zero_grad();
      }

      const float original = values.data()[index];
      double plus = 0.0;
      double minus = 0.0;
      {
        llm::autograd::NoGradGuard no_grad;
        values.data()[index] = original + step;
        plus = *model.loss(ids, 1, 4).value().data();
        values.data()[index] = original - step;
        minus = *model.loss(ids, 1, 4).value().data();
        values.data()[index] = original;
      }
      const double numeric =
          (plus - minus) / (2.0 * static_cast<double>(step));
      const double scale =
          std::max(1.0, std::fabs(static_cast<double>(analytic)));
      const double error =
          std::fabs(numeric - static_cast<double>(analytic)) / scale;
      LLM_CHECK_MSG(error < 5e-3,
                    "HC gradcheck " << parameter.name << "[" << index
                                    << "]: analytic=" << analytic
                                    << " numeric=" << numeric
                                    << " error=" << error);
      ++checked;
    }
  }
  LLM_CHECK(checked > 0);
}

LLM_TEST(Qwen4, HcCheckpointRoundTripV24) {
  const ModelConfig config = hc_golden_config();
  const std::string path = "test_qwen4_hc_v24.llmw";
  const std::string old_path = "test_qwen4_hc_old.llmw";
  const std::vector<int32_t> ids = {1, 3, 7, 2};
  {
    Model saved(config, 77);
    fill_lcg(&saved.parameters());
    llm::serialize::save_checkpoint(path, &saved, 33);
    const Tensor a = saved.forward(ids, 1, 4).value().contiguous();
    const ModelConfig loaded_config = llm::serialize::read_config(path);
    LLM_CHECK(loaded_config == config);
    LLM_CHECK(loaded_config.uses_hc());
    LLM_CHECK_EQ(loaded_config.hc_count, static_cast<int64_t>(4));
    LLM_CHECK_EQ(loaded_config.hc_lowrank, static_cast<int64_t>(4));
    Model loaded(config, 555);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &loaded),
                 static_cast<int64_t>(33));
    const Tensor b = loaded.forward(ids, 1, 4).value().contiguous();
    LLM_CHECK_EQ(a.numel(), b.numel());
    for (int64_t i = 0; i < a.numel(); ++i) {
      LLM_CHECK_EQ(a.data()[i], b.data()[i]);
    }
    std::ifstream in(path.c_str(), std::ios::binary);
    uint32_t magic = 0;
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&magic), 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    LLM_CHECK_EQ(magic, 0x574d4c4cu);
    LLM_CHECK_EQ(version, 24u);
  }
  std::remove(path.c_str());
  std::remove(old_path.c_str());
}
