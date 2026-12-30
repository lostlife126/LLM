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

// Та же конфигурация + HC + PLE, что в qwen4_ple_golden.py.
ModelConfig ple_golden_config() {
  ModelConfig c = hc_golden_config();
  c.ple_layer_ids = {1};  // 1-based -> слой 0 (linear_attention/GDN)
  c.ngram_size = 3;
  c.heads_per_ngram = 2;
  c.ple_embed_dim = 8;
  c.ngram_vocab_size_base = 11;
  c.ngram_vocab_divisor = 16;
  c.ple_conv_kernel_size = 4;
  c.ple_seed = 1234;
  c.ple_eos_token_id = 5;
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
void fill_lcg(std::vector<llm::nn::NamedParameter>* params);

// Параметры модели берутся в именованный вектор: адрес временного значения
// брать нельзя (MSVC это допускает, остальные компиляторы — нет).
void fill_lcg(llm::nn::Model* model) {
  std::vector<llm::nn::NamedParameter> params = model->parameters();
  fill_lcg(&params);
}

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

// Эталон из qwen4_ple_golden.py (HC+PLE: ple_layer_ids={1}, ids =
// {1,3,5,7,2,3,5,9}, EOS=5, loss = 2.4599353328715385).
static const double kPleGoldenLogits[88] = {
    0.1117190606156068, -0.12227298226599374, -0.14150730700278258,
    -0.15224758915233819, 0.2035929826840655, -0.17185332956508712,
    -0.025403440749000555, -0.051540685770465708, -0.25386779809261556,
    0.0052267059847462957, -0.13476829899781065, -0.062080280691697708,
    -0.039043813427536281, 0.10941268347271348, 0.1276099629545436,
    -0.13247801026323769, 0.1979180651111441, 0.23101912779427394,
    0.24473264367250028, 0.015281188421760432, 0.12368582672013119,
    0.049460102144164249, -0.046286775079899561, -0.28549336310776957,
    0.20232432464660655, -0.17756073948317036, -0.29926602456751261,
    -0.22035721688972143, 0.013206659795323089, -0.1298808471975938,
    -0.15599354919454417, -0.33420522420224463, 0.37950292644954126,
    -0.43484047386583674, 0.10077068148495, -0.11071559509252256,
    0.093849506058998375, 0.03990785597339757, -0.10611838712137996,
    -0.20302864726658029, -0.06731100384768339, 0.12818477525633071,
    0.2710665527101136, -0.11017104633752679, 0.083028381695470208,
    0.07743685835340014, -0.033865704514725953, -0.078160516837120206,
    0.14197164408318591, 0.02553980867982162, 0.069254269895455675,
    0.25881259286383212, 0.052742373598963554, 0.3549736152166133,
    -0.082781900572494196, -0.12501322945955992, 0.025392413594836447,
    0.033730393674044991, 0.19576820450155322, -0.13356919832678774,
    0.16423741605443995, 0.1692952209219423, 0.28583755457622495,
    -0.047142548561386215, 0.17784905211346408, -0.02817841743008213,
    -0.10779977385271826, -0.20682523500779826, 0.16919024336864824,
    -0.19450100882169025, -0.19378080733720202, -0.25149365944837354,
    -0.017735729118929757, -0.12691071533430082, -0.099709192787250447,
    -0.29043408180100172, 0.30539303627583064, -0.14618938120740646,
    0.086648970572310094, -0.14547940593807254, 0.17166848365471019,
    -0.097556797025950173, -0.17847155754910621, -0.1984172115309922,
    -0.036579854799929729, -0.062344353965013852, -0.054456247637216411,
    -0.064168519386953102};
static const double kPleGoldenLoss = 2.4599353328715385;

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
  // Эталонные parameter_count и FNV1a64(to_string()) на момент этапа 4:
  // старые пресеты обязаны оставаться бит-в-бит прежними.
  const int64_t expected_params[] = {
      869504,  3868928, 12587904, 869504,   870528,  1535872, 863754,
      214080,  262976,  229948,   262976,   362438,  229948,  331584,
      1240582, 1535878, 1537160,  1536132,  1534918, 1534712, 1535968,
      1530592, 1538320, 1535616,  1535872};
  const uint64_t expected_hash[] = {
      12216021122813147090ULL, 5821762568553978712ULL,
      4011785449642197000ULL,  12506403624810698374ULL,
      6621114125071453961ULL,  16839441092542292622ULL,
      466644236267325744ULL,   581367980214122042ULL,
      9146177868885136659ULL,  8378408704024258132ULL,
      9146177868885136659ULL,  10107205985534427222ULL,
      8378408704024258132ULL,  7190745186901330824ULL,
      3801455204348258182ULL,  5289127855142098885ULL,
      3328778924143923475ULL,  7921750356578292549ULL,
      9976379942377895043ULL,  6186074337969020253ULL,
      838531730468931899ULL,   5366115404650149773ULL,
      2984516058021551265ULL,  14662713732926990077ULL,
      14969005020139650224ULL};
  static_assert(sizeof(expected_params) / sizeof(expected_params[0]) ==
                    sizeof(presets) / sizeof(presets[0]),
                "список эталонов старых пресетов рассинхронизирован");
  static_assert(sizeof(expected_hash) / sizeof(expected_hash[0]) ==
                    sizeof(presets) / sizeof(presets[0]),
                "список хэшей старых пресетов рассинхронизирован");
  const std::size_t n = sizeof(presets) / sizeof(presets[0]);
  for (std::size_t i = 0; i < n; ++i) {
    presets[i].validate();
    LLM_CHECK_EQ(presets[i].parameter_count(), expected_params[i]);
    LLM_CHECK_EQ(fnv1a64(presets[i].to_string()), expected_hash[i]);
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
    LLM_CHECK(!presets[i].uses_qwen4_ple());
    LLM_CHECK(presets[i].ple_layer_ids.empty());
    LLM_CHECK_EQ(presets[i].ple_embed_dim, static_cast<int64_t>(0));
    LLM_CHECK_EQ(presets[i].ple_conv_kernel_size, static_cast<int64_t>(4));
    LLM_CHECK_EQ(presets[i].ngram_size, static_cast<int64_t>(3));
    LLM_CHECK_EQ(presets[i].heads_per_ngram, static_cast<int64_t>(8));
    LLM_CHECK_EQ(presets[i].ngram_vocab_size_base,
                 static_cast<int64_t>(20000000));
    LLM_CHECK_EQ(presets[i].ngram_vocab_divisor, static_cast<int64_t>(128));
    LLM_CHECK_EQ(presets[i].ple_seed, static_cast<int64_t>(1234));
    LLM_CHECK_EQ(presets[i].ple_eos_token_id, static_cast<int64_t>(257));
    const std::string text = presets[i].to_string();
    LLM_CHECK(text.find("shared_sigmoid_gate") == std::string::npos);
    LLM_CHECK(text.find("norm_topk") == std::string::npos);
    LLM_CHECK(text.find("linear_gate=sigmoid") == std::string::npos);
    LLM_CHECK(text.find("hc=") == std::string::npos);
    LLM_CHECK(text.find("ple_ngram=") == std::string::npos);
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
  fill_lcg(&model);  // параметры изменяются на месте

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
  fill_lcg(&twin);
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
  // Проверяем, что в заголовке версия 25.
  {
    std::ifstream in(path.c_str(), std::ios::binary);
    uint32_t magic = 0;
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&magic), 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    LLM_CHECK_EQ(magic, 0x574d4c4cu);
    LLM_CHECK_EQ(version, 25u);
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
    // v24 этапа 3: 523 (этапы 1-2) + 68 (PLE) = 591 байт.
    // Плюс один байт v25 (value_residual) в конце конфигурации.
    const std::size_t v24_fields = 28 + 68 + 1;
    const std::size_t config_end = 16 + 523 + 68 + 1;
    LLM_CHECK_GT(bytes.size(), config_end + v24_fields);
    LLM_CHECK_MSG(bytes[config_end + 0] == 5 && bytes[config_end + 1] == 0 &&
                      bytes[config_end + 2] == 0 && bytes[config_end + 3] == 0,
                  "смещение конца конфигурации изменилось");
    bytes[4] = 22;  // версия v22
    bytes[5] = 0;
    bytes[6] = 0;
    bytes[7] = 0;
    bytes.erase(config_end - v24_fields, v24_fields);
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
  fill_lcg(&model);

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
  fill_lcg(&twin);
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
  fill_lcg(&model);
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
    fill_lcg(&saved);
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
    LLM_CHECK_EQ(version, 25u);
  }
  std::remove(path.c_str());
  std::remove(old_path.c_str());
}

LLM_TEST(Qwen4, PleConfigValidateAndParams) {
  const ModelConfig config = ple_golden_config();
  LLM_CHECK(config.uses_qwen4_ple());
  LLM_CHECK(config.uses_hc());
  LLM_CHECK(config.has_qwen4_features());
  LLM_CHECK_EQ(config.ngram_heads(), static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.ngram_head_dim(), static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.qwen4_ple_embed_dim(), static_cast<int64_t>(8));
  LLM_CHECK_EQ(config.qwen4_ple_conv_state_len(), static_cast<int64_t>(9));
  LLM_CHECK_EQ(config.qwen4_ple_layer_index(0), static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.qwen4_ple_layer_index(1), static_cast<int64_t>(-1));
  LLM_CHECK_EQ(config.qwen4_ple_padded_vocab(0), static_cast<int64_t>(64));

  (void)config.validate();
  std::vector<int64_t> sizes;
  std::vector<int64_t> offsets;
  config.ngram_head_layout(0, &sizes, &offsets);
  LLM_CHECK_EQ(sizes.size(), static_cast<std::size_t>(4));
  LLM_CHECK_EQ(sizes[0], static_cast<int64_t>(11));
  LLM_CHECK_EQ(sizes[1], static_cast<int64_t>(13));
  LLM_CHECK_EQ(sizes[2], static_cast<int64_t>(17));
  LLM_CHECK_EQ(sizes[3], static_cast<int64_t>(19));
  LLM_CHECK_EQ(offsets[0], static_cast<int64_t>(0));
  LLM_CHECK_EQ(offsets[1], static_cast<int64_t>(11));
  LLM_CHECK_EQ(offsets[2], static_cast<int64_t>(24));
  LLM_CHECK_EQ(offsets[3], static_cast<int64_t>(41));
  const std::vector<uint64_t> mult = config.ngram_layer_multipliers(0);
  LLM_CHECK_EQ(mult.size(), static_cast<std::size_t>(3));
  LLM_CHECK(mult[0] == 73077407744147129ULL);
  LLM_CHECK(mult[1] == 749479866669413493ULL);
  LLM_CHECK(mult[2] == 395950012578265759ULL);
  for (std::size_t i = 0; i < mult.size(); ++i) {
    LLM_CHECK((mult[i] & 1ULL) == 1ULL);
  }

  const std::string text = config.to_string();
  LLM_CHECK(text.find("ple_ngram=3x2/dim8/base11/k4/eos5@1") !=
            std::string::npos);

  Model model(config, 1);
  LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                "Qwen4 PLE: по факту " << model.parameter_count()
                                       << ", по конфигу "
                                       << config.parameter_count());

  ModelConfig changed = config;
  changed.ple_seed = 1235;
  LLM_CHECK(config != changed);
  changed = config;
  changed.ple_layer_ids = {1, 2};
  LLM_CHECK(config != changed);
  changed = config;
  changed.ple_eos_token_id = -1;
  LLM_CHECK(config != changed);
  changed = config;
  changed.ngram_vocab_size_base = 12;
  LLM_CHECK(config != changed);

  // Ограничения validate().
  ModelConfig bad = config;
  bad.hc_count = 0;
  bad.hc_lowrank = 0;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_layer_ids = {2};  // слой 1 (0-based) — full attention
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_layer_ids = {0};
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_layer_ids = {3};
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_layer_ids = {1, 1};
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_embed_dim = 6;  // не делится на ngram_heads=4
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_eos_token_id = 11;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_eos_token_id = -2;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_eos_token_id = -1;
  bad.validate();  // сброс на EOS отключён — допустимо
  bad = config;
  bad.ngram_size = 1;
  LLM_EXPECT_THROWS(bad.validate());

  // Override-парсер новых полей (список слоёв через '+').
  const ModelConfig parsed = ModelConfig::by_name(
      "qwen35:norm=gemma_rmsnorm,tie_embeddings=false,"
      "linear_num_value_heads=4,linear_output_gate=sigmoid,"
      "n_routed_experts=4,top_k_experts=2,n_shared_experts=1,"
      "moe_ffn_hidden=24,shared_expert_hidden=24,"
      "moe_shared_sigmoid_gate=true,moe_norm_topk_prob=true,"
      "moe_aux_loss_global=true,moe_aux_loss_coef=0.001,"
      "hc_count=4,hc_lowrank=8,ple_layer_ids=1,ngram_size=3,"
      "heads_per_ngram=2,ple_embed_dim=8,ngram_vocab_size_base=11,"
      "ngram_vocab_divisor=16,ple_conv_kernel_size=4,ple_seed=1234,"
      "ple_eos_token_id=5");
  LLM_CHECK(parsed.uses_qwen4_ple());
  LLM_CHECK_EQ(parsed.ple_layer_ids.size(), static_cast<std::size_t>(1));
  LLM_CHECK_EQ(parsed.ple_layer_ids[0], static_cast<int64_t>(1));
  LLM_CHECK_EQ(parsed.ngram_size, static_cast<int64_t>(3));
  LLM_CHECK_EQ(parsed.heads_per_ngram, static_cast<int64_t>(2));
  LLM_CHECK_EQ(parsed.ple_embed_dim, static_cast<int64_t>(8));
  LLM_CHECK_EQ(parsed.ngram_vocab_size_base, static_cast<int64_t>(11));
  LLM_CHECK_EQ(parsed.ngram_vocab_divisor, static_cast<int64_t>(16));
  LLM_CHECK_EQ(parsed.ple_conv_kernel_size, static_cast<int64_t>(4));
  LLM_CHECK_EQ(parsed.ple_seed, static_cast<int64_t>(1234));
  LLM_CHECK_EQ(parsed.ple_eos_token_id, static_cast<int64_t>(5));
  Model parsed_model(parsed, 5);
  LLM_CHECK_EQ(parsed_model.parameter_count(), parsed.parameter_count());
}

LLM_TEST(Qwen4, PleInitWeightsShapes) {
  const ModelConfig config = ple_golden_config();
  Model model(config, 9);
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  const Tensor* table = find_param_tensor(
      params, "block.0.ple.ple_embedding.ngram_embedding.weight");
  const Tensor* key_proj =
      find_param_tensor(params, "block.0.ple.key_proj.weight");
  const Tensor* value_proj =
      find_param_tensor(params, "block.0.ple.value_proj.weight");
  const Tensor* norm_key =
      find_param_tensor(params, "block.0.ple.norm_key.weight");
  const Tensor* norm_query =
      find_param_tensor(params, "block.0.ple.norm_query.weight");
  const Tensor* norm_conv =
      find_param_tensor(params, "block.0.ple.norm_conv.weight");
  const Tensor* conv =
      find_param_tensor(params, "block.0.ple.conv1d.weight");
  LLM_CHECK(table != nullptr && key_proj != nullptr &&
            value_proj != nullptr && norm_key != nullptr &&
            norm_query != nullptr && norm_conv != nullptr && conv != nullptr);
  LLM_CHECK_EQ(table->dim(0), static_cast<int64_t>(64));
  LLM_CHECK_EQ(table->dim(1), static_cast<int64_t>(2));
  LLM_CHECK_EQ(key_proj->dim(0), static_cast<int64_t>(8));
  LLM_CHECK_EQ(key_proj->dim(1), static_cast<int64_t>(32));
  LLM_CHECK_EQ(value_proj->dim(0), static_cast<int64_t>(8));
  LLM_CHECK_EQ(value_proj->dim(1), static_cast<int64_t>(8));
  LLM_CHECK_EQ(norm_key->numel(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(norm_query->numel(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(norm_conv->numel(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(conv->dim(0), static_cast<int64_t>(32));
  LLM_CHECK_EQ(conv->dim(1), static_cast<int64_t>(4));
  LLM_CHECK(tensor_sum_abs(*table) > 0.0);
  LLM_CHECK(tensor_sum_abs(*key_proj) > 0.0);
  LLM_CHECK(tensor_sum_abs(*value_proj) > 0.0);
  for (int64_t i = 0; i < norm_key->numel(); ++i) {
    LLM_CHECK_EQ(norm_key->data()[i], 0.0f);
    LLM_CHECK_EQ(norm_query->data()[i], 0.0f);
    LLM_CHECK_EQ(norm_conv->data()[i], 0.0f);
  }
  for (int64_t i = 0; i < conv->numel(); ++i) {
    LLM_CHECK_EQ(conv->data()[i], 0.0f);
  }
  LLM_CHECK(find_param_tensor(params, "block.1.ple.key_proj.weight") ==
            nullptr);
  LLM_CHECK(find_param_tensor(
                params, "block.1.ple.ple_embedding.ngram_embedding.weight") ==
            nullptr);

  Model twin(config, 9);
  const std::vector<llm::nn::NamedParameter> twin_params = twin.parameters();
  LLM_CHECK_EQ(twin_params.size(), params.size());
  for (std::size_t i = 0; i < params.size(); ++i) {
    const Tensor a = params[i].value->value().contiguous();
    const Tensor b = twin_params[i].value->value().contiguous();
    LLM_CHECK_EQ(a.numel(), b.numel());
    for (int64_t k = 0; k < a.numel(); ++k) {
      LLM_CHECK_EQ(a.data()[k], b.data()[k]);
    }
  }
}

LLM_TEST(Qwen4, PleGoldensMatchPythonReference) {
  const ModelConfig config = ple_golden_config();
  Model model(config, 123);
  fill_lcg(&model);
  const std::vector<int32_t> ids = {1, 3, 5, 7, 2, 3, 5, 9};
  const Var logits = model.forward(ids, 1, 8);
  const Tensor dense = logits.value().contiguous();
  LLM_CHECK_EQ(dense.numel(), static_cast<int64_t>(88));
  for (int64_t i = 0; i < dense.numel(); ++i) {
    LLM_EXPECT_NEAR(dense.data()[i], kPleGoldenLogits[i], 2e-4);
  }
  Var loss = model.loss(ids, 1, 8);
  LLM_EXPECT_NEAR(*loss.value().data(), kPleGoldenLoss, 2e-4);

  const Tensor again = model.forward(ids, 1, 8).value().contiguous();
  for (int64_t i = 0; i < dense.numel(); ++i) {
    LLM_CHECK_EQ(dense.data()[i], again.data()[i]);
  }

  ModelConfig no_reset_config = config;
  no_reset_config.ple_eos_token_id = -1;
  no_reset_config.validate();
  Model no_reset(no_reset_config, 123);
  fill_lcg(&no_reset);
  const Tensor other = no_reset.forward(ids, 1, 8).value().contiguous();
  double max_diff = 0.0;
  for (int64_t i = 0; i < dense.numel(); ++i) {
    max_diff = std::max(max_diff,
                        std::fabs(static_cast<double>(dense.data()[i]) -
                                  static_cast<double>(other.data()[i])));
  }
  LLM_CHECK_MSG(max_diff > 1e-4, "EOS-сброс не изменил логиты");

  std::vector<int32_t> batch_ids = ids;
  batch_ids.insert(batch_ids.end(), ids.begin(), ids.end());
  const Tensor batched = model.forward(batch_ids, 2, 8).value().contiguous();
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t i = 0; i < 88; ++i) {
      LLM_EXPECT_NEAR(batched.data()[b * 88 + i], dense.data()[i], 2e-4);
    }
  }
}

LLM_TEST(Qwen4, PleBackwardFiniteAndNumeric) {
  const ModelConfig config = ple_golden_config();
  Model model(config, 123);
  fill_lcg(&model);
  const std::vector<int32_t> ids = {1, 3, 5, 7, 2, 3, 5, 9};
  Var loss = model.loss(ids, 1, 8);
  loss.backward();

  std::vector<llm::nn::NamedParameter> params = model.parameters();
  bool saw_table = false;
  bool saw_key = false;
  bool saw_value = false;
  bool saw_norm_key = false;
  bool saw_norm_query = false;
  bool saw_norm_conv = false;
  bool saw_conv = false;
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find(".ple.") == std::string::npos) {
      continue;
    }
    const Tensor grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    for (int64_t k = 0; k < grad.numel(); ++k) {
      LLM_CHECK_MSG(std::isfinite(static_cast<double>(grad.data()[k])),
                    "нефинитный градиент у " << params[i].name);
    }
    const double sum = tensor_sum_abs(grad);
    if (params[i].name ==
        "block.0.ple.ple_embedding.ngram_embedding.weight") {
      saw_table = sum > 0.0;
    } else if (params[i].name == "block.0.ple.key_proj.weight") {
      saw_key = sum > 0.0;
    } else if (params[i].name == "block.0.ple.value_proj.weight") {
      saw_value = sum > 0.0;
    } else if (params[i].name == "block.0.ple.norm_key.weight") {
      saw_norm_key = sum > 0.0;
    } else if (params[i].name == "block.0.ple.norm_query.weight") {
      saw_norm_query = sum > 0.0;
    } else if (params[i].name == "block.0.ple.norm_conv.weight") {
      saw_norm_conv = sum > 0.0;
    } else if (params[i].name == "block.0.ple.conv1d.weight") {
      saw_conv = sum > 0.0;
    }
    params[i].value->zero_grad();
  }
  LLM_CHECK(saw_table && saw_key && saw_value && saw_norm_key &&
            saw_norm_query && saw_norm_conv && saw_conv);

  const std::vector<std::string> target_names = {
      "block.0.ple.ple_embedding.ngram_embedding.weight",
      "block.0.ple.key_proj.weight",
      "block.0.ple.value_proj.weight",
      "block.0.ple.norm_key.weight",
      "block.0.ple.norm_query.weight",
      "block.0.ple.norm_conv.weight",
      "block.0.ple.conv1d.weight"};
  const float step = 1e-2f;
  int checked = 0;
  for (std::size_t t = 0; t < target_names.size(); ++t) {
    Var l = model.loss(ids, 1, 8);
    l.backward();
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
    const Tensor grad = parameter.value->grad();
    std::vector<int64_t> indices;
    if (target_names[t].find("ngram_embedding") != std::string::npos) {
      int64_t best0 = -1, best1 = -1, best2 = -1;
      float v0 = -1.0f, v1 = -1.0f, v2 = -1.0f;
      for (int64_t i = 0; i < grad.numel(); ++i) {
        const float a = std::fabs(grad.data()[i]);
        if (a > v0) {
          v2 = v1; best2 = best1;
          v1 = v0; best1 = best0;
          v0 = a; best0 = i;
        } else if (a > v1) {
          v2 = v1; best2 = best1;
          v1 = a; best1 = i;
        } else if (a > v2) {
          v2 = a; best2 = i;
        }
      }
      if (best0 >= 0) indices.push_back(best0);
      if (best1 >= 0 && best1 != best0) indices.push_back(best1);
      if (best2 >= 0 && best2 != best0 && best2 != best1) {
        indices.push_back(best2);
      }
    } else {
      indices.push_back(0);
      if (grad.numel() > 2) indices.push_back(grad.numel() / 2);
      if (grad.numel() > 1) indices.push_back(grad.numel() - 1);
    }
    for (std::size_t idx = 0; idx < indices.size(); ++idx) {
      const int64_t index = indices[idx];
      const float analytic = grad.data()[index];
      for (std::size_t p = 0; p < params.size(); ++p) {
        params[p].value->zero_grad();
      }
      const float original = values.data()[index];
      double plus = 0.0;
      double minus = 0.0;
      {
        llm::autograd::NoGradGuard no_grad;
        values.data()[index] = original + step;
        plus = *model.loss(ids, 1, 8).value().data();
        values.data()[index] = original - step;
        minus = *model.loss(ids, 1, 8).value().data();
        values.data()[index] = original;
      }
      const double numeric =
          (plus - minus) / (2.0 * static_cast<double>(step));
      const double scale =
          std::max(1.0, std::fabs(static_cast<double>(analytic)));
      const double error =
          std::fabs(numeric - static_cast<double>(analytic)) / scale;
      LLM_CHECK_MSG(error < 5e-3,
                    "PLE gradcheck " << parameter.name << "[" << index
                                     << "]: analytic=" << analytic
                                     << " numeric=" << numeric
                                     << " error=" << error);
      ++checked;
    }
  }
  LLM_CHECK(checked > 0);
}

LLM_TEST(Qwen4, PleKvCacheMatchesFullForward) {
  const ModelConfig config = ple_golden_config();
  Model model(config, 123);
  fill_lcg(&model);
  const std::vector<int32_t> ids = {1, 3, 5, 7, 2, 3, 5, 9};
  llm::autograd::NoGradGuard no_grad;
  const Tensor full = model.forward(ids, 1, 8).value().contiguous();

  llm::nn::KvCache cache(config, 1);
  for (int64_t pos = 0; pos < 8; ++pos) {
    const Tensor step =
        model.forward({ids[static_cast<std::size_t>(pos)]}, 1, 1, pos, &cache)
            .value()
            .contiguous();
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], full.data()[pos * config.vocab_size + v],
                      2e-4);
    }
  }

  llm::nn::KvCache cache2(config, 1);
  const std::vector<int32_t> prefill = {1, 3, 5};
  const Tensor pre =
      model.forward(prefill, 1, 3, 0, &cache2).value().contiguous();
  for (int64_t pos = 0; pos < 3; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(pre.data()[pos * config.vocab_size + v],
                      full.data()[pos * config.vocab_size + v], 2e-4);
    }
  }
  for (int64_t pos = 3; pos < 8; ++pos) {
    const Tensor step =
        model.forward({ids[static_cast<std::size_t>(pos)]}, 1, 1, pos, &cache2)
            .value()
            .contiguous();
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], full.data()[pos * config.vocab_size + v],
                      2e-4);
    }
  }
}

LLM_TEST(Qwen4, PleCheckpointRoundTripV24) {
  const ModelConfig config = ple_golden_config();
  const std::string path = "test_qwen4_ple_v24.llmw";
  const std::vector<int32_t> ids = {1, 3, 5, 7, 2, 3, 5, 9};
  {
    Model saved(config, 77);
    fill_lcg(&saved);
    llm::serialize::save_checkpoint(path, &saved, 33);
    const Tensor a = saved.forward(ids, 1, 8).value().contiguous();
    const ModelConfig loaded_config = llm::serialize::read_config(path);
    LLM_CHECK(loaded_config == config);
    LLM_CHECK(loaded_config.uses_qwen4_ple());
    LLM_CHECK_EQ(loaded_config.ple_layer_ids.size(),
                 static_cast<std::size_t>(1));
    LLM_CHECK_EQ(loaded_config.ple_layer_ids[0], static_cast<int64_t>(1));
    LLM_CHECK_EQ(loaded_config.ngram_vocab_size_base,
                 static_cast<int64_t>(11));
    LLM_CHECK_EQ(loaded_config.ple_eos_token_id, static_cast<int64_t>(5));
    Model loaded(config, 555);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &loaded),
                 static_cast<int64_t>(33));
    const Tensor b = loaded.forward(ids, 1, 8).value().contiguous();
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
    LLM_CHECK_EQ(version, 25u);
  }
  std::remove(path.c_str());
}

namespace {

// Группировка параметров пресета qwen4 по компонентам (для сверки бюджета).
enum class Qwen4Group {
  kEmbed,
  kGdn,
  kFullAttn,
  kMoe,
  kHc,
  kPle,
  kOther,
};

Qwen4Group classify_qwen4_param(const std::string& name) {
  if (name == "token_embedding" || name.rfind("lm_head.", 0) == 0) {
    return Qwen4Group::kEmbed;
  }
  if (name.find(".linear_attention.") != std::string::npos) {
    return Qwen4Group::kGdn;
  }
  if (name.find(".attention.") != std::string::npos) {
    return Qwen4Group::kFullAttn;
  }
  if (name.find(".moe.") != std::string::npos) {
    return Qwen4Group::kMoe;
  }
  if (name.find(".attn_hyper_connection.") != std::string::npos ||
      name.find(".mlp_hyper_connection.") != std::string::npos ||
      name.rfind("hyper_connection_mixer.", 0) == 0) {
    return Qwen4Group::kHc;
  }
  if (name.find(".ple.") != std::string::npos) {
    return Qwen4Group::kPle;
  }
  return Qwen4Group::kOther;
}

}  // namespace

LLM_TEST(Qwen4, PresetConfigValidateAndParams) {
  const ModelConfig config = ModelConfig::qwen4();
  config.validate();
  LLM_CHECK(config.has_qwen4_features());
  LLM_CHECK(config.has_qwen35_features());
  LLM_CHECK(config.uses_hc());
  LLM_CHECK(config.uses_moe());
  LLM_CHECK(config.uses_qwen4_ple());

  LLM_CHECK_EQ(config.vocab_size, static_cast<int64_t>(1024));
  LLM_CHECK_EQ(config.max_seq_len, static_cast<int64_t>(64));
  LLM_CHECK_EQ(config.d_model, static_cast<int64_t>(128));
  LLM_CHECK_EQ(config.n_layers, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.n_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.n_kv_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.head_dim(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.partial_rope_dim, static_cast<int64_t>(8));
  LLM_CHECK(config.rope_theta == 10000000.0f);
  LLM_CHECK(config.norm_eps == 1e-6f);
  LLM_CHECK(config.norm == NormKind::kGemmaRmsNorm);
  LLM_CHECK(config.position == PositionKind::kRope);
  LLM_CHECK(config.ffn == FfnKind::kSwiGlu);
  LLM_CHECK(config.qk_norm);
  LLM_CHECK(config.attn_output_gate);
  LLM_CHECK(!config.attention_bias);
  LLM_CHECK(!config.tie_embeddings);

  LLM_CHECK_EQ(config.full_attention_interval, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.layer_linear_attention.size(),
               static_cast<std::size_t>(4));
  LLM_CHECK_EQ(config.layer_linear_attention[0], static_cast<int64_t>(1));
  LLM_CHECK_EQ(config.layer_linear_attention[1], static_cast<int64_t>(1));
  LLM_CHECK_EQ(config.layer_linear_attention[2], static_cast<int64_t>(1));
  LLM_CHECK_EQ(config.layer_linear_attention[3], static_cast<int64_t>(0));
  LLM_CHECK(config.layer_is_linear_attention(0));
  LLM_CHECK(config.layer_is_linear_attention(1));
  LLM_CHECK(config.layer_is_linear_attention(2));
  LLM_CHECK(!config.layer_is_linear_attention(3));
  LLM_CHECK_EQ(config.linear_conv_kernel, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.linear_key_head_dim, static_cast<int64_t>(16));
  LLM_CHECK_EQ(config.linear_value_head_dim, static_cast<int64_t>(16));
  LLM_CHECK_EQ(config.linear_num_key_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.linear_num_value_heads, static_cast<int64_t>(8));
  LLM_CHECK(config.linear_output_gate == OutputGateAct::kSigmoid);

  LLM_CHECK_EQ(config.n_routed_experts, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.top_k_experts, static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.n_shared_experts, static_cast<int64_t>(1));
  LLM_CHECK_EQ(config.moe_ffn_hidden, static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.shared_expert_hidden, static_cast<int64_t>(32));
  LLM_CHECK(!config.moe_sigmoid_score);
  LLM_CHECK(config.moe_norm_topk_prob);
  LLM_CHECK(config.moe_shared_sigmoid_gate);
  LLM_CHECK(config.moe_aux_loss_global);
  LLM_CHECK(config.moe_aux_loss_coef == 0.001f);
  LLM_CHECK(config.moe_routed_scale == 1.0f);
  LLM_CHECK(config.moe_balance_bias_gamma == 0.0f);

  LLM_CHECK_EQ(config.hc_count, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.hc_lowrank, static_cast<int64_t>(16));

  LLM_CHECK_EQ(config.ple_layer_ids.size(), static_cast<std::size_t>(1));
  LLM_CHECK_EQ(config.ple_layer_ids[0], static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.ple_embed_dim, static_cast<int64_t>(128));
  LLM_CHECK_EQ(config.ple_conv_kernel_size, static_cast<int64_t>(4));
  LLM_CHECK_EQ(config.ngram_size, static_cast<int64_t>(3));
  LLM_CHECK_EQ(config.heads_per_ngram, static_cast<int64_t>(8));
  LLM_CHECK_EQ(config.ngram_vocab_size_base, static_cast<int64_t>(3804));
  LLM_CHECK_EQ(config.ngram_vocab_divisor, static_cast<int64_t>(512));
  LLM_CHECK_EQ(config.ple_seed, static_cast<int64_t>(1234));
  LLM_CHECK_EQ(config.ple_eos_token_id, static_cast<int64_t>(257));
  LLM_CHECK_EQ(config.ngram_heads(), static_cast<int64_t>(16));
  LLM_CHECK_EQ(config.ngram_head_dim(), static_cast<int64_t>(8));
  LLM_CHECK_EQ(config.qwen4_ple_layer_index(0), static_cast<int64_t>(-1));
  LLM_CHECK_EQ(config.qwen4_ple_layer_index(1), static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.qwen4_ple_layer_index(3), static_cast<int64_t>(-1));
  LLM_CHECK_EQ(config.qwen4_ple_padded_vocab(0), static_cast<int64_t>(62464));
  std::vector<int64_t> sizes;
  std::vector<int64_t> offsets;
  config.ngram_head_layout(0, &sizes, &offsets);
  LLM_CHECK_EQ(sizes.size(), static_cast<std::size_t>(16));
  LLM_CHECK_EQ(sizes.front(), static_cast<int64_t>(3821));
  LLM_CHECK_EQ(sizes.back(), static_cast<int64_t>(3929));
  LLM_CHECK_EQ(offsets.front(), static_cast<int64_t>(0));
  LLM_CHECK_EQ(offsets.back(), static_cast<int64_t>(58115));
  LLM_CHECK_EQ(config.parameter_count(), static_cast<int64_t>(1535648));

  LLM_CHECK(ModelConfig::by_name("qwen4") == config);
  LLM_CHECK(ModelConfig::by_name("qwen-4") == config);
  const std::string text = config.to_string();
  LLM_CHECK(text.find("moe=4/top2/shared1(h=32)") != std::string::npos);
  LLM_CHECK(text.find("shared_sigmoid_gate") != std::string::npos);
  LLM_CHECK(text.find("norm_topk") != std::string::npos);
  LLM_CHECK(text.find("aux_global") != std::string::npos);
  LLM_CHECK(text.find("hc=4/lr16") != std::string::npos);
  LLM_CHECK(text.find("ple_ngram=3x8/dim128/base3804/k4/eos257@2") !=
            std::string::npos);
  LLM_CHECK(text.find("linear_gate=sigmoid") != std::string::npos);
  LLM_CHECK(text.find("untied") != std::string::npos);

  Model model(config, 1);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  int64_t group_sums[7] = {0, 0, 0, 0, 0, 0, 0};
  for (std::size_t i = 0; i < params.size(); ++i) {
    const std::size_t g =
        static_cast<std::size_t>(classify_qwen4_param(params[i].name));
    group_sums[g] += params[i].value->value().numel();
  }
  LLM_CHECK_EQ(group_sums[static_cast<int>(Qwen4Group::kEmbed)],
               static_cast<int64_t>(262144));
  LLM_CHECK_EQ(group_sums[static_cast<int>(Qwen4Group::kGdn)],
               static_cast<int64_t>(205920));
  LLM_CHECK_EQ(group_sums[static_cast<int>(Qwen4Group::kFullAttn)],
               static_cast<int64_t>(65600));
  LLM_CHECK_EQ(group_sums[static_cast<int>(Qwen4Group::kMoe)],
               static_cast<int64_t>(248320));
  LLM_CHECK_EQ(group_sums[static_cast<int>(Qwen4Group::kHc)],
               static_cast<int64_t>(168448));
  LLM_CHECK_EQ(group_sums[static_cast<int>(Qwen4Group::kPle)],
               static_cast<int64_t>(585216));
  LLM_CHECK_EQ(group_sums[static_cast<int>(Qwen4Group::kOther)],
               static_cast<int64_t>(0));
  LLM_CHECK_EQ(group_sums[0] + group_sums[1] + group_sums[2] + group_sums[3] +
                   group_sums[4] + group_sums[5] + group_sums[6],
               config.parameter_count());
}

LLM_TEST(Qwen4, PresetInitDeterministicForwardBackward) {
  const ModelConfig config = ModelConfig::qwen4();
  Model a(config, 123);
  Model b(config, 123);
  LLM_CHECK_EQ(a.parameter_count(), config.parameter_count());
  std::vector<llm::nn::NamedParameter> pa = a.parameters();
  std::vector<llm::nn::NamedParameter> pb = b.parameters();
  LLM_CHECK_EQ(pa.size(), pb.size());
  for (std::size_t i = 0; i < pa.size(); ++i) {
    LLM_CHECK_EQ(pa[i].name, pb[i].name);
    Tensor& va = pa[i].value->value();
    Tensor& vb = pb[i].value->value();
    LLM_CHECK_EQ(va.numel(), vb.numel());
    for (int64_t k = 0; k < va.numel(); ++k) {
      LLM_CHECK_EQ(va.data()[k], vb.data()[k]);
    }
  }
  Model c(config, 124);
  std::vector<llm::nn::NamedParameter> pc = c.parameters();
  bool differs = false;
  for (std::size_t i = 0; i < pa.size() && !differs; ++i) {
    Tensor& va = pa[i].value->value();
    Tensor& vc = pc[i].value->value();
    for (int64_t k = 0; k < va.numel(); ++k) {
      if (va.data()[k] != vc.data()[k]) {
        differs = true;
        break;
      }
    }
  }
  LLM_CHECK_MSG(differs, "инициализация qwen4 не зависит от seed");

  const std::vector<int32_t> ids = {3, 17, 257, 100, 255, 0, 512, 9};
  Tensor logits;
  {
    llm::autograd::NoGradGuard no_grad;
    logits = a.forward(ids, 1, 8).value().contiguous();
    LLM_CHECK_EQ(logits.shape().dim(0), static_cast<int64_t>(1));
    LLM_CHECK_EQ(logits.shape().dim(1), static_cast<int64_t>(8));
    LLM_CHECK_EQ(logits.shape().dim(2), static_cast<int64_t>(1024));
    for (int64_t i = 0; i < logits.numel(); ++i) {
      LLM_CHECK(std::isfinite(static_cast<double>(logits.data()[i])));
    }
    const Tensor again = a.forward(ids, 1, 8).value().contiguous();
    for (int64_t i = 0; i < logits.numel(); ++i) {
      LLM_CHECK_EQ(logits.data()[i], again.data()[i]);
    }
  }

  Var loss = a.loss(ids, 1, 8);
  const float loss_value = *loss.value().data();
  LLM_CHECK(std::isfinite(static_cast<double>(loss_value)));
  loss.backward();
  double group_grad_abs[7] = {0, 0, 0, 0, 0, 0, 0};
  for (std::size_t i = 0; i < pa.size(); ++i) {
    const Tensor grad = pa[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << pa[i].name);
    LLM_CHECK_EQ(grad.numel(), pa[i].value->value().numel());
    double local_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "нефинитный градиент у " << pa[i].name);
      local_abs += std::fabs(g);
    }
    group_grad_abs[static_cast<std::size_t>(classify_qwen4_param(pa[i].name))] +=
        local_abs;
  }
  for (int g = 0; g < 7; ++g) {
    if (g == static_cast<int>(Qwen4Group::kOther)) {
      continue;
    }
    LLM_CHECK_MSG(group_grad_abs[g] > 0.0,
                  "нулевой суммарный градиент в группе " << g);
  }
}

LLM_TEST(Qwen4, PresetCheckpointRoundTripV24) {
  const ModelConfig config = ModelConfig::qwen4();
  const std::string path = "test_qwen4_preset_v24.llmw";
  const std::vector<int32_t> ids = {3, 17, 257, 9};
  {
    Model saved(config, 77);
    fill_lcg(&saved);
    llm::serialize::save_checkpoint(path, &saved, 12);
    const Tensor a = saved.forward(ids, 1, 4).value().contiguous();
    const ModelConfig loaded_config = llm::serialize::read_config(path);
    LLM_CHECK(loaded_config == config);
    LLM_CHECK(loaded_config == ModelConfig::qwen4());
    LLM_CHECK(loaded_config.has_qwen4_features());
    LLM_CHECK(loaded_config.uses_hc());
    LLM_CHECK(loaded_config.uses_qwen4_ple());
    LLM_CHECK_EQ(loaded_config.ngram_vocab_size_base,
                 static_cast<int64_t>(3804));
    LLM_CHECK_EQ(loaded_config.ple_layer_ids.size(),
                 static_cast<std::size_t>(1));
    LLM_CHECK_EQ(loaded_config.ple_layer_ids[0], static_cast<int64_t>(2));
    Model loaded(config, 555);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &loaded),
                 static_cast<int64_t>(12));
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
    LLM_CHECK_EQ(version, 25u);
  }
  std::remove(path.c_str());
}
