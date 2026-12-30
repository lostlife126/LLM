#include "serialize/hf_config.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "core/check.h"
#include "serialize/json.h"

namespace llm {
namespace serialize {
namespace {

// Поля, которые ничего не меняют в вычислении: сведения о том, чем модель
// выложена, что с ней делать дальше и как её обучали. Список явный, потому что
// смысл проверки в обратном — всё, чего здесь нет, обязано быть разобрано или
// остановить загрузку.
const char* const kHarmlessFields[] = {
    "architectures",
    "attention_dropout",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "unk_token_id",
    "initializer_range",  // только для обучения с нуля
    "pretraining_tp",     // разбиение при обучении, на веса не влияет
    "torch_dtype",        // тип в файле берётся из самого файла
    "transformers_version",
    "use_cache",          // относится к реализации, не к модели
    "_name_or_path",
    "model_type",         // проверяется отдельно
    "max_position_embeddings",  // окно задаём мы, см. заголовок
    "is_llama_config",    // помета SmolLM
    "rope_interleaved",   // проверяется отдельно
    "mlp_bias",           // проверяется отдельно
    "attention_bias",     // проверяется отдельно
    "head_dim",           // проверяется отдельно
    "tie_word_embeddings",
    "hidden_act",         // проверяется отдельно
    "hidden_activation",  // проверяется отдельно (Gemma)
    "rope_scaling",       // проверяется отдельно
    "cache_implementation",  // подсказка кэша в transformers, на веса не влияет
    "unsloth_version",    // метка зеркала модели
    "unsloth_fixed",      // метка зеркала модели
};

bool is_harmless(const std::string& name) {
  const std::size_t count =
      sizeof(kHarmlessFields) / sizeof(kHarmlessFields[0]);
  for (std::size_t i = 0; i < count; ++i) {
    if (name == kHarmlessFields[i]) {
      return true;
    }
  }
  // Служебные поля transformers начинаются с подчёркивания.
  return !name.empty() && name[0] == '_';
}

bool truthy(const JsonValue& value) {
  if (value.is_bool()) {
    return value.boolean();
  }
  if (value.is_number()) {
    return value.number() != 0.0;
  }
  return false;
}

bool number_at(const JsonValue& root, const char* name, double* out) {
  if (!root.has(name)) {
    return false;
  }
  const JsonValue value = root.field(name);
  if (!value.is_number()) {
    return false;
  }
  *out = value.number();
  return true;
}

double number_or(const JsonValue& root, const char* name, double fallback) {
  double value = fallback;
  if (number_at(root, name, &value)) {
    return value;
  }
  return fallback;
}

// Мягкое ограничение в config.json: отсутствие поля означает значение по
// умолчанию, явный null — выключено.
double softcap_field(const JsonValue& root, const char* name,
                     double fallback) {
  if (!root.has(name)) {
    return fallback;
  }
  const JsonValue value = root.field(name);
  if (value.is_null()) {
    return 0.0;
  }
  LLM_CHECK_MSG(value.is_number(), "поле " << name << " должно быть числом");
  return value.number();
}

void check_rope_type_default(const JsonValue& value, const std::string& origin,
                             const char* name) {
  if (!value.is_object() || !value.has("rope_type")) {
    return;
  }
  const std::string rope_type = value.field("rope_type").text();
  LLM_CHECK_MSG(rope_type == "default" || rope_type.empty(),
                origin << ": " << name << " задаёт rope_type=\"" << rope_type
                       << "\", а поддерживается только обычный RoPE");
}

// layer_types должен в точности совпадать с чередованием
// sliding_attention/full_attention по sliding_window_pattern.
void check_layer_types(const JsonValue& layer_types, int64_t n_layers,
                       int64_t pattern, const std::string& origin) {
  LLM_CHECK_MSG(layer_types.is_array(), origin << ": layer_types не массив");
  LLM_CHECK_MSG(static_cast<int64_t>(layer_types.size()) == n_layers,
                origin << ": layer_types длиной " << layer_types.size()
                       << ", а слоёв " << n_layers);
  LLM_CHECK_MSG(pattern > 0, origin << ": layer_types без периода слоёв");
  for (int64_t i = 0; i < n_layers; ++i) {
    const std::string actual = layer_types.at(static_cast<std::size_t>(i)).text();
    const std::string expected = ((i + 1) % pattern) != 0
                                     ? "sliding_attention"
                                     : "full_attention";
    LLM_CHECK_MSG(actual == expected,
                  origin << ": layer_types[" << i << "]=\"" << actual
                         << "\", а по sliding_window_pattern=" << pattern
                         << " ожидается \"" << expected << "\"");
  }
}

void read_rope_parameters(const JsonValue& rope, const std::string& origin,
                          const char* name, double* theta) {
  check_rope_type_default(rope, origin, name);
  if (rope.has("rope_theta") && rope.field("rope_theta").is_number()) {
    *theta = rope.field("rope_theta").number();
  }
}

// Общие для всех семейств поля формы. Возвращает заполненный config.
void read_common_shape(const JsonValue& root, const std::string& origin,
                       nn::ModelConfig* model) {
  model->vocab_size = root.field("vocab_size").integer();
  model->d_model = root.field("hidden_size").integer();
  model->n_layers = root.field("num_hidden_layers").integer();
  model->n_heads = root.field("num_attention_heads").integer();
  if (root.has("num_key_value_heads")) {
    model->n_kv_heads = root.field("num_key_value_heads").integer();
  } else {
    model->n_kv_heads = model->n_heads;
  }
  model->ffn_hidden = root.field("intermediate_size").integer();
  model->norm_eps = static_cast<float>(root.field("rms_norm_eps").number());
  (void)origin;
}

void read_tokens(const JsonValue& root, HfConfig* result) {
  if (root.has("bos_token_id") && root.field("bos_token_id").is_number()) {
    result->bos_token_id = root.field("bos_token_id").integer();
  }
  if (root.has("eos_token_id")) {
    const JsonValue eos = root.field("eos_token_id");
    if (eos.is_number()) {
      result->eos_token_id = eos.integer();
    } else if (eos.is_array() && eos.size() > 0 && eos.at(0).is_number()) {
      result->eos_token_id = eos.at(0).integer();
    }
  }
}

void parse_rope_scaling(const JsonValue& fields, const std::string& origin,
                        nn::ModelConfig* model);

void parse_gemma_config(const JsonValue& root, const std::string& origin,
                        const std::string& model_type, HfConfig* result) {
  nn::ModelConfig& model = result->model;
  const bool gemma2 = model_type == "gemma2";
  const bool gemma3 = model_type == "gemma3_text" || model_type == "gemma3";

  read_common_shape(root, origin, &model);
  read_tokens(root, result);

  // У Gemma формат совмещённый: часть конфигов хранит hidden_activation,
  // часть — legacy hidden_act; оба допустимы и означают GeGLU с GELU в
  // tanh-приближении («gelu» — старое имя того же приближения).
  std::string activation = "gelu_pytorch_tanh";
  if (root.has("hidden_activation") && !root.field("hidden_activation").is_null()) {
    activation = root.field("hidden_activation").text();
  } else if (root.has("hidden_act") && !root.field("hidden_act").is_null()) {
    activation = root.field("hidden_act").text();
  }
  LLM_CHECK_MSG(activation == "gelu_pytorch_tanh" || activation == "gelu",
                origin << ": активация \"" << activation
                       << "\" не поддержана; у Gemma ожидается GeGLU "
                          "(gelu_pytorch_tanh)");

  model.norm = nn::NormKind::kGemmaRmsNorm;
  model.position = nn::PositionKind::kRope;
  model.ffn = nn::FfnKind::kGeGlu;
  model.post_norm = false;
  model.z_loss_coef = 0.0f;
  model.scale_embeddings = true;
  model.sandwich_norm = gemma2 || gemma3;
  model.qk_norm = gemma3;

  // У Gemma по умолчанию эмбеддинги связаны; поле может отсутствовать.
  result->tie_embeddings =
      !root.has("tie_word_embeddings") ||
      truthy(root.field("tie_word_embeddings"));
  model.tie_embeddings = result->tie_embeddings;

  if (root.has("head_dim") && root.field("head_dim").is_number()) {
    const int64_t declared = root.field("head_dim").integer();
    LLM_CHECK_MSG(declared > 0, origin << ": head_dim должен быть положительным");
    LLM_CHECK_MSG(declared % 2 == 0,
                  origin << ": head_dim=" << declared << " нечётен");
    // Ноль в ModelConfig означает «выводить делением»; храним override
    // только когда он действительно отличается.
    if (declared != model.d_model / model.n_heads) {
      model.head_dim_override = declared;
    }
  }
  LLM_CHECK_MSG(model.head_dim() > 0 && model.head_dim() % 2 == 0,
                origin << ": размерность головы " << model.head_dim()
                       << " не подходит для RoPE");

  LLM_CHECK_MSG(
      !root.has("use_bidirectional_attention") ||
          !truthy(root.field("use_bidirectional_attention")),
      origin << ": use_bidirectional_attention=true не поддержан — мы "
                "считаем только каузальное внимание");

  // --- RoPE ---
  double rope_theta = gemma3 ? 1000000.0 : 10000.0;
  double rope_local_theta = gemma3 ? 10000.0 : 0.0;
  if (root.has("rope_parameters") && root.field("rope_parameters").is_object()) {
    const JsonValue rp = root.field("rope_parameters");
    if (gemma3 && (rp.has("full_attention") || rp.has("sliding_attention"))) {
      double global = 1000000.0;
      double local = 10000.0;
      if (rp.has("full_attention") && !rp.field("full_attention").is_null()) {
        read_rope_parameters(rp.field("full_attention"), origin,
                             "rope_parameters.full_attention", &global);
      }
      if (rp.has("sliding_attention") &&
          !rp.field("sliding_attention").is_null()) {
        read_rope_parameters(rp.field("sliding_attention"), origin,
                             "rope_parameters.sliding_attention", &local);
      }
      rope_theta = global;
      rope_local_theta = local;
    } else {
      double global = rope_theta;
      read_rope_parameters(rp, origin, "rope_parameters", &global);
      rope_theta = global;
    }
  } else {
    rope_theta = number_or(root, "rope_theta", rope_theta);
    if (gemma3) {
      rope_local_theta =
          number_or(root, "rope_local_base_freq", rope_local_theta);
    }
  }
  model.rope_theta = static_cast<float>(rope_theta);
  model.rope_local_theta = static_cast<float>(rope_local_theta);

  // Gemma 3 4B и крупнее: rope_scaling {linear, factor 8} у глобальных слоёв
  // (у локальных, с rope_local_base_freq, растяжения нет — см.
  // layer_has_local_rope). Раньше такой config.json отвергался целиком.
  if (gemma3) {
    parse_rope_scaling(root, origin, &model);
  }

  // --- мягкие ограничения и масштаб внимания ---
  if (gemma2 || gemma3) {
    const double attn_cap = gemma2
                                ? softcap_field(root, "attn_logit_softcapping", 50.0)
                                : softcap_field(root, "attn_logit_softcapping", 0.0);
    const double final_cap =
        gemma2 ? softcap_field(root, "final_logit_softcapping", 30.0)
               : softcap_field(root, "final_logit_softcapping", 0.0);
    LLM_CHECK_MSG(attn_cap >= 0.0 && final_cap >= 0.0,
                  origin << ": отрицательное мягкое ограничение");
    model.attn_logit_softcapping = static_cast<float>(attn_cap);
    model.final_logit_softcapping = static_cast<float>(final_cap);
  } else {
    model.attn_logit_softcapping = 0.0f;
    model.final_logit_softcapping = 0.0f;
  }

  if (gemma2 || gemma3) {
    double scalar = 256.0;
    if (root.has("query_pre_attn_scalar") &&
        root.field("query_pre_attn_scalar").is_number()) {
      scalar = root.field("query_pre_attn_scalar").number();
    }
    LLM_CHECK_MSG(scalar > 0.0, origin << ": query_pre_attn_scalar <= 0");
    model.attn_scale_scalar = static_cast<float>(scalar);
  } else {
    model.attn_scale_scalar = 0.0f;
  }

  // --- скользящее окно ---
  if (gemma2 || gemma3) {
    const double default_window = gemma2 ? 4096.0 : 4096.0;
    double window = default_window;
    if (root.has("sliding_window")) {
      const JsonValue sw = root.field("sliding_window");
      if (sw.is_null()) {
        window = 0.0;
      } else {
        LLM_CHECK_MSG(sw.is_number(), origin << ": sliding_window не число");
        window = sw.number();
      }
    }
    if (window > 0.0) {
      int64_t pattern = gemma2 ? 2 : 6;
      if (root.has("sliding_window_pattern") &&
          root.field("sliding_window_pattern").is_number()) {
        pattern = root.field("sliding_window_pattern").integer();
      } else if (gemma3 && root.has("_sliding_window_pattern") &&
                 root.field("_sliding_window_pattern").is_number()) {
        pattern = root.field("_sliding_window_pattern").integer();
      }
      LLM_CHECK_MSG(pattern > 0, origin << ": sliding_window_pattern <= 0");
      model.sliding_window = static_cast<int64_t>(window);
      model.sliding_window_pattern = pattern;
    } else {
      model.sliding_window = 0;
      model.sliding_window_pattern = 0;
    }
    if (root.has("layer_types") && !root.field("layer_types").is_null()) {
      LLM_CHECK_MSG(model.sliding_window_pattern > 0,
                    origin << ": заданы layer_types, но окно выключено");
      check_layer_types(root.field("layer_types"), model.n_layers,
                        model.sliding_window_pattern, origin);
    }
  } else {
    model.sliding_window = 0;
    model.sliding_window_pattern = 0;
  }
}

// rope_scaling в config.json: linear, yarn и правило Llama 3. Остальные виды
// (dynamic, longrope, mrope, su и т.п.) отвергаются: без точной формулы они
// дали бы правдоподобно выглядящий, но неверный поворот позиций.
void parse_rope_scaling(const JsonValue& fields, const std::string& origin,
                        nn::ModelConfig* model) {
  if (!fields.has("rope_scaling")) {
    return;
  }
  const JsonValue rs = fields.field("rope_scaling");
  if (rs.is_null()) {
    return;
  }
  LLM_CHECK_MSG(rs.is_object(),
                origin << ": rope_scaling должен быть объектом или null");
  std::string type;
  if (rs.has("rope_type") && !rs.field("rope_type").is_null()) {
    LLM_CHECK_MSG(rs.field("rope_type").is_string(),
                  origin << ": rope_scaling.rope_type не строка");
    type = rs.field("rope_type").text();
  } else if (rs.has("type") && !rs.field("type").is_null()) {
    LLM_CHECK_MSG(rs.field("type").is_string(),
                  origin << ": rope_scaling.type не строка");
    type = rs.field("type").text();
  }
  const char* const allowed[] = {
      "rope_type", "type", "factor", "original_max_position_embeddings",
      "beta_fast", "beta_slow", "attention_factor", "mscale",
      "mscale_all_dim", "low_freq_factor", "high_freq_factor", "truncate",
  };
  for (std::size_t i = 0; i < rs.size(); ++i) {
    const std::string key = rs.key_at(i);
    bool known = false;
    for (std::size_t k = 0; k < sizeof(allowed) / sizeof(allowed[0]); ++k) {
      if (key == allowed[k]) {
        known = true;
        break;
      }
    }
    LLM_CHECK_MSG(known, origin << ": в rope_scaling незнакомое поле \"" << key
                                << "\"");
  }
  if (type.empty() || type == "default" || type == "none") {
    return;
  }
  LLM_CHECK_MSG(rs.has("factor") && rs.field("factor").is_number(),
                origin << ": rope_scaling без числового factor");
  const double factor = rs.field("factor").number();
  LLM_CHECK_MSG(factor > 0.0, origin << ": rope_scaling.factor <= 0");
  model->rope_scaling_factor = static_cast<float>(factor);
  auto require_int = [&](const char* name) -> int64_t {
    LLM_CHECK_MSG(rs.has(name) && rs.field(name).is_number(),
                  origin << ": rope_scaling." << name << " не задан числом");
    const int64_t value = rs.field(name).integer();
    LLM_CHECK_MSG(value > 0, origin << ": rope_scaling." << name << " <= 0");
    return value;
  };
  if (type == "linear") {
    model->rope_scaling = nn::ModelConfig::RopeScalingKind::kLinear;
    if (rs.has("original_max_position_embeddings") &&
        !rs.field("original_max_position_embeddings").is_null()) {
      model->rope_scaling_original_max =
          static_cast<int64_t>(rs.field("original_max_position_embeddings").number());
    }
    return;
  }
  if (type == "yarn") {
    // HF: truncate по умолчанию true; неточный вариант не повторяем.
    if (rs.has("truncate") && !rs.field("truncate").is_null()) {
      LLM_CHECK_MSG(truthy(rs.field("truncate")),
                    origin << ": rope_scaling yarn с truncate=false не поддержан");
    }
    model->rope_scaling = nn::ModelConfig::RopeScalingKind::kYarn;
    model->rope_scaling_original_max =
        require_int("original_max_position_embeddings");
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    if (rs.has("beta_fast") && !rs.field("beta_fast").is_null()) {
      LLM_CHECK_MSG(rs.field("beta_fast").is_number(),
                    origin << ": rope_scaling.beta_fast не число");
      beta_fast = rs.field("beta_fast").number();
    }
    if (rs.has("beta_slow") && !rs.field("beta_slow").is_null()) {
      LLM_CHECK_MSG(rs.field("beta_slow").is_number(),
                    origin << ": rope_scaling.beta_slow не число");
      beta_slow = rs.field("beta_slow").number();
    }
    LLM_CHECK_MSG(beta_fast > 0.0 && beta_slow > 0.0,
                  origin << ": rope_scaling.beta_fast/beta_slow <= 0");
    model->rope_beta_fast = static_cast<float>(beta_fast);
    model->rope_beta_slow = static_cast<float>(beta_slow);
    double attention_factor = 0.0;
    if (rs.has("attention_factor") && !rs.field("attention_factor").is_null()) {
      LLM_CHECK_MSG(rs.field("attention_factor").is_number(),
                    origin << ": rope_scaling.attention_factor не число");
      attention_factor = rs.field("attention_factor").number();
    } else {
      const double mscale = rs.has("mscale") && rs.field("mscale").is_number()
                                ? rs.field("mscale").number()
                                : 0.0;
      const double all_dim =
          rs.has("mscale_all_dim") && rs.field("mscale_all_dim").is_number()
              ? rs.field("mscale_all_dim").number()
              : 0.0;
      const auto yarn_mscale = [&](double scale) {
        return 0.1 * scale * std::log(factor) + 1.0;
      };
      if (mscale > 0.0 && all_dim > 0.0) {
        attention_factor = yarn_mscale(mscale) / yarn_mscale(all_dim);
      } else {
        attention_factor = yarn_mscale(1.0);
      }
    }
    LLM_CHECK_MSG(attention_factor > 0.0,
                  origin << ": rope_scaling.attention_factor <= 0");
    model->rope_attention_factor = static_cast<float>(attention_factor);
    return;
  }
  if (type == "llama3") {
    model->rope_scaling = nn::ModelConfig::RopeScalingKind::kLlama3;
    model->rope_scaling_original_max =
        require_int("original_max_position_embeddings");
    LLM_CHECK_MSG(rs.has("low_freq_factor") && rs.field("low_freq_factor").is_number(),
                  origin << ": rope_scaling.low_freq_factor не задан");
    LLM_CHECK_MSG(rs.has("high_freq_factor") && rs.field("high_freq_factor").is_number(),
                  origin << ": rope_scaling.high_freq_factor не задан");
    const double low = rs.field("low_freq_factor").number();
    const double high = rs.field("high_freq_factor").number();
    LLM_CHECK_MSG(low > 0.0 && high > 0.0 && high != low,
                  origin << ": rope_scaling llama3: неверные low/high_freq_factor");
    model->rope_low_freq_factor = static_cast<float>(low);
    model->rope_high_freq_factor = static_cast<float>(high);
    model->rope_attention_factor = 1.0f;
    return;
  }
  LLM_CHECK_MSG(false, origin << ": rope_scaling.rope_type=\"" << type
                              << "\" не поддержан (умеем linear, yarn, llama3)");
}

}  // namespace

HfConfig parse_hf_config(const std::string& text, const std::string& origin,
                         int64_t max_seq_len) {
  const JsonDocument document = JsonDocument::parse(text);
  const JsonValue root = document.root();
  LLM_CHECK_MSG(root.is_object(), origin << ": config.json не объект");

  HfConfig result;
  nn::ModelConfig& model = result.model;

  const std::string model_type =
      root.has("model_type") ? root.field("model_type").text() : std::string();
  result.model_type = model_type;

  const bool llama = model_type == "llama";
  const bool qwen2 = model_type == "qwen2";
  const bool qwen3 = model_type == "qwen3";
  const bool qwen35 =
      model_type == "qwen3_5" || model_type == "qwen3_5_text";
  const bool gemma = model_type == "gemma";
  const bool gemma2 = model_type == "gemma2";
  const bool gemma3 = model_type == "gemma3_text" || model_type == "gemma3";
  LLM_CHECK_MSG(
      llama || qwen2 || qwen3 || qwen35 || gemma || gemma2 || gemma3,
      origin << ": model_type=\"" << model_type
             << "\", а прочитать мы умеем только llama, qwen2, qwen3, "
                "qwen3_5/qwen3_5_text, gemma, gemma2 и gemma3_text/gemma3");

  // Мультимодальная Gemma 3 и Qwen3.5 хранят текстовую часть во вложенном
  // text_config.
  JsonValue fields = root;
  if (model_type == "gemma3" && root.has("text_config") &&
      root.field("text_config").is_object()) {
    fields = root.field("text_config");
    const std::string inner_type =
        fields.has("model_type") ? fields.field("model_type").text()
                                 : std::string("gemma3_text");
    LLM_CHECK_MSG(inner_type == "gemma3_text" || inner_type == "gemma3",
                  origin << ": text_config.model_type=\"" << inner_type
                         << "\", ожидалась gemma3_text");
  }
  if (model_type == "qwen3_5") {
    LLM_CHECK_MSG(root.has("text_config") &&
                      root.field("text_config").is_object(),
                  origin << ": qwen3_5 без объекта text_config");
    fields = root.field("text_config");
    const std::string inner_type =
        fields.has("model_type") ? fields.field("model_type").text()
                                 : std::string("qwen3_5_text");
    LLM_CHECK_MSG(inner_type == "qwen3_5_text" || inner_type == "qwen3_5",
                  origin << ": text_config.model_type=\"" << inner_type
                         << "\", ожидалась qwen3_5_text");
  }

  if (root.has("architectures")) {
    const JsonValue architectures = root.field("architectures");
    if (architectures.is_array() && architectures.size() > 0) {
      result.architecture = architectures.at(0).text();
    }
  }

  if (llama || qwen2 || qwen3 || qwen35) {
    read_common_shape(fields, origin, &model);
    model.rope_theta =
        fields.has("rope_theta")
            ? static_cast<float>(fields.field("rope_theta").number())
            : ((qwen2 || qwen3 || qwen35) ? 1000000.0f : 10000.0f);
    if (qwen35) {
      bool tie = false;  // HF Qwen3_5(Text)Config: tie_word_embeddings=False
      if (fields.has("tie_word_embeddings")) {
        tie = truthy(fields.field("tie_word_embeddings"));
      } else if (root.has("tie_word_embeddings")) {
        tie = truthy(root.field("tie_word_embeddings"));
      }
      result.tie_embeddings = tie;
      read_tokens(root, &result);
      read_tokens(fields, &result);
    } else {
      result.tie_embeddings = fields.has("tie_word_embeddings") &&
                              truthy(fields.field("tie_word_embeddings"));
      read_tokens(fields, &result);
    }
    model.tie_embeddings = result.tie_embeddings;
    model.norm = nn::NormKind::kRmsNorm;
    model.position = nn::PositionKind::kRope;
    model.ffn = nn::FfnKind::kSwiGlu;
    model.post_norm = false;
    model.qk_norm = qwen3 || qwen35;
    model.z_loss_coef = 0.0f;
    model.mlp_bias = fields.has("mlp_bias") && truthy(fields.field("mlp_bias"));
    if (qwen35) {
      model.attention_bias = fields.has("attention_bias") &&
                             truthy(fields.field("attention_bias"));
      if (fields.has("mlp_only_layers") && fields.field("mlp_only_layers").is_array()) {
        LLM_CHECK_MSG(fields.field("mlp_only_layers").size() == 0,
                      origin << ": mlp_only_layers не пуст — не поддержано");
      }
      if (fields.has("head_dim") && fields.field("head_dim").is_number()) {
        const int64_t declared = fields.field("head_dim").integer();
        LLM_CHECK_MSG(declared > 0 && declared % 2 == 0,
                      origin << ": head_dim=" << declared
                             << " (нужна положительная чётная размерность)");
        if (model.d_model % model.n_heads != 0 ||
            declared != model.d_model / model.n_heads) {
          model.head_dim_override = declared;
        }
      }
      double rope_theta = model.rope_theta;
      double partial_factor = 0.25;
      if (fields.has("rope_parameters") &&
          fields.field("rope_parameters").is_object()) {
        const JsonValue rp = fields.field("rope_parameters");
        if (rp.has("rope_type") && !rp.field("rope_type").is_null()) {
          const std::string rope_type = rp.field("rope_type").text();
          LLM_CHECK_MSG(rope_type == "default" || rope_type.empty(),
                        origin << ": rope_parameters.rope_type=\""
                               << rope_type
                               << "\" не поддержан (нужен default)");
        }
        if (rp.has("rope_theta") && rp.field("rope_theta").is_number()) {
          rope_theta = rp.field("rope_theta").number();
        }
        if (rp.has("partial_rotary_factor") &&
            rp.field("partial_rotary_factor").is_number()) {
          partial_factor = rp.field("partial_rotary_factor").number();
        }
      } else if (fields.has("rope_theta") &&
                 fields.field("rope_theta").is_number()) {
        rope_theta = fields.field("rope_theta").number();
      }
      LLM_CHECK_MSG(rope_theta > 0.0, origin << ": rope_theta <= 0");
      LLM_CHECK_MSG(partial_factor > 0.0 && partial_factor <= 1.0,
                    origin << ": partial_rotary_factor вне (0, 1]");
      model.rope_theta = static_cast<float>(rope_theta);
      model.partial_rope_dim =
          static_cast<int64_t>(static_cast<double>(model.head_dim()) *
                               partial_factor);
      LLM_CHECK_MSG(model.partial_rope_dim > 0 &&
                        model.partial_rope_dim <= model.head_dim() &&
                        model.partial_rope_dim % 2 == 0,
                    origin << ": partial_rotary_factor даёт "
                           << model.partial_rope_dim << " при head_dim="
                           << model.head_dim());
      int64_t interval = 4;
      if (fields.has("full_attention_interval")) {
        LLM_CHECK_MSG(fields.field("full_attention_interval").is_number(),
                      origin << ": full_attention_interval не число");
        interval = fields.field("full_attention_interval").integer();
      }
      LLM_CHECK_MSG(interval > 0, origin << ": full_attention_interval <= 0");
      model.full_attention_interval = interval;
      if (fields.has("layer_types") && !fields.field("layer_types").is_null()) {
        const JsonValue types = fields.field("layer_types");
        LLM_CHECK_MSG(types.is_array() &&
                          static_cast<int64_t>(types.size()) == model.n_layers,
                      origin << ": layer_types должен быть массивом длины "
                             << model.n_layers);
        model.layer_linear_attention.assign(
            static_cast<std::size_t>(model.n_layers), 0);
        for (int64_t layer = 0; layer < model.n_layers; ++layer) {
          LLM_CHECK_MSG(types.at(static_cast<std::size_t>(layer)).is_string(),
                        origin << ": layer_types[" << layer << "] не строка");
          const std::string kind =
              types.at(static_cast<std::size_t>(layer)).text();
          if (kind == "linear_attention") {
            model.layer_linear_attention[static_cast<std::size_t>(layer)] = 1;
          } else {
            LLM_CHECK_MSG(kind == "full_attention",
                          origin << ": неизвестный layer_types[" << layer
                                 << "]=\"" << kind << "\"");
          }
        }
      } else {
        model.layer_linear_attention.assign(
            static_cast<std::size_t>(model.n_layers), 0);
        for (int64_t layer = 0; layer < model.n_layers; ++layer) {
          model.layer_linear_attention[static_cast<std::size_t>(layer)] =
              ((layer + 1) % interval) != 0 ? 1 : 0;
        }
      }
      const auto read_positive_int = [&](const char* name,
                                         int64_t fallback) -> int64_t {
        if (!fields.has(name)) {
          return fallback;
        }
        LLM_CHECK_MSG(fields.field(name).is_number(),
                      origin << ": " << name << " не число");
        const int64_t value = fields.field(name).integer();
        LLM_CHECK_MSG(value > 0, origin << ": " << name << " <= 0");
        return value;
      };
      model.linear_conv_kernel =
          read_positive_int("linear_conv_kernel_dim", 4);
      model.linear_key_head_dim =
          read_positive_int("linear_key_head_dim", 128);
      model.linear_value_head_dim =
          read_positive_int("linear_value_head_dim", 128);
      model.linear_num_key_heads =
          read_positive_int("linear_num_key_heads", 16);
      model.linear_num_value_heads =
          read_positive_int("linear_num_value_heads", 32);
      model.attn_output_gate =
          !fields.has("attn_output_gate") ||
          truthy(fields.field("attn_output_gate"));
    }
    parse_rope_scaling(fields, origin, &model);
    if (qwen2) {
      // Qwen2/Qwen2.5: bias у q/k/v зашит в HF-архитектуре (в config.json
      // поля attention_bias обычно нет), QK-нормы нет.
      model.attention_bias = true;
      LLM_CHECK_MSG(
          !fields.has("attention_bias") ||
              truthy(fields.field("attention_bias")),
          origin << ": Qwen2 использует bias у q/k/v; attention_bias=false "
                    "не поддержан");
      if (fields.has("head_dim") && fields.field("head_dim").is_number()) {
        const int64_t declared = fields.field("head_dim").integer();
        LLM_CHECK_MSG(declared > 0 && declared % 2 == 0,
                      origin << ": head_dim=" << declared
                             << " (нужна положительная чётная размерность)");
        if (model.d_model % model.n_heads != 0 ||
            declared != model.d_model / model.n_heads) {
          model.head_dim_override = declared;
        }
      }
      const bool use_sliding =
          fields.has("use_sliding_window") &&
          truthy(fields.field("use_sliding_window"));
      if (use_sliding) {
        // HF Qwen2: скользящее окно включается только при
        // use_sliding_window=true; локальными становятся слои i >=
        // max_window_layers (или по явному layer_types).
        LLM_CHECK_MSG(fields.has("sliding_window") &&
                          fields.field("sliding_window").is_number(),
                      origin << ": use_sliding_window=true, но sliding_window "
                                "не задан числом");
        const int64_t window = fields.field("sliding_window").integer();
        LLM_CHECK_MSG(window > 0, origin << ": sliding_window <= 0");
        std::vector<uint8_t> sliding(static_cast<std::size_t>(model.n_layers), 0);
        bool any_sliding = false;
        if (fields.has("layer_types") && !fields.field("layer_types").is_null()) {
          const JsonValue layer_types = fields.field("layer_types");
          LLM_CHECK_MSG(layer_types.is_array() &&
                            static_cast<int64_t>(layer_types.size()) ==
                                model.n_layers,
                        origin << ": layer_types должен быть массивом длины "
                               << model.n_layers);
          for (int64_t layer = 0; layer < model.n_layers; ++layer) {
            LLM_CHECK_MSG(layer_types.at(static_cast<std::size_t>(layer)).is_string(),
                          origin << ": layer_types[" << layer << "] не строка");
            const std::string kind =
                layer_types.at(static_cast<std::size_t>(layer)).text();
            if (kind == "sliding_attention") {
              sliding[static_cast<std::size_t>(layer)] = 1;
              any_sliding = true;
            } else {
              LLM_CHECK_MSG(kind == "full_attention",
                            origin << ": неизвестный layer_types[" << layer
                                   << "]=\"" << kind << "\"");
            }
          }
        } else {
          int64_t max_window_layers = 28;  // как в Qwen2Config transformers
          if (fields.has("max_window_layers")) {
            LLM_CHECK_MSG(fields.field("max_window_layers").is_number(),
                          origin << ": max_window_layers не число");
            max_window_layers = fields.field("max_window_layers").integer();
          }
          LLM_CHECK_MSG(max_window_layers >= 0,
                        origin << ": max_window_layers < 0");
          for (int64_t layer = max_window_layers; layer < model.n_layers;
               ++layer) {
            sliding[static_cast<std::size_t>(layer)] = 1;
            any_sliding = true;
          }
        }
        if (any_sliding) {
          model.sliding_window = window;
          model.layer_sliding = sliding;
        } else {
          model.sliding_window = 0;
          model.layer_sliding.clear();
        }
      }
      // sliding_window в Qwen2.5 задан (32768), но use_sliding_window=false:
      // окно не включается, значение игнорируется.
    }
    if (qwen3) {
      // Qwen3: явный head_dim (может не совпадать с d_model / n_heads) и
      // QK-норма по размерности головы. Внимание полное, окна нет.
      if (fields.has("head_dim") && fields.field("head_dim").is_number()) {
        const int64_t declared = fields.field("head_dim").integer();
        LLM_CHECK_MSG(declared > 0 && declared % 2 == 0,
                      origin << ": head_dim=" << declared
                             << " (нужна положительная чётная размерность)");
        if (model.d_model % model.n_heads != 0 ||
            declared != model.d_model / model.n_heads) {
          model.head_dim_override = declared;
        }
      }
      LLM_CHECK_MSG(
          !fields.has("use_sliding_window") ||
              !truthy(fields.field("use_sliding_window")),
          origin << ": use_sliding_window=true — скользящее окно Qwen не "
                    "поддержано (Qwen3 dense использует полное внимание)");
      if (fields.has("sliding_window")) {
        const JsonValue sw = fields.field("sliding_window");
        LLM_CHECK_MSG(sw.is_null(),
                      origin << ": sliding_window задан; скользящее окно "
                                "Qwen не поддержано");
      }
    }
    if (qwen35) {
      LLM_CHECK_MSG(!fields.has("use_sliding_window") ||
                        !truthy(fields.field("use_sliding_window")),
                    origin << ": Qwen3.5 не использует скользящее окно");
      LLM_CHECK_MSG(!fields.has("sliding_window") ||
                        fields.field("sliding_window").is_null(),
                    origin << ": Qwen3.5 не использует скользящее окно");
    }
  } else {
    parse_gemma_config(fields, origin, model_type, &result);
  }

  LLM_CHECK_MSG(max_seq_len > 0, "окно должно быть положительным");
  model.max_seq_len = max_seq_len;

  // --- общие проверки формы ---
  LLM_CHECK_MSG(model.n_heads > 0 &&
                    (model.d_model % model.n_heads == 0 ||
                     model.head_dim_override > 0),
                origin << ": hidden_size " << model.d_model
                       << " не делится на num_attention_heads "
                       << model.n_heads);
  LLM_CHECK_MSG(model.n_kv_heads > 0 && model.n_heads % model.n_kv_heads == 0,
                origin << ": num_attention_heads " << model.n_heads
                       << " не делится на num_key_value_heads "
                       << model.n_kv_heads);
  LLM_CHECK_MSG(model.head_dim() % 2 == 0,
                origin << ": размерность головы " << model.head_dim()
                       << " нечётна, RoPE так не работает");

  LLM_CHECK_MSG(
      !fields.has("attention_bias") || !truthy(fields.field("attention_bias")) ||
          (qwen2 && model.attention_bias),
      origin << ": attention_bias=true поддерживается только для "
                "Qwen2/Qwen2.5");
  LLM_CHECK_MSG(
      !fields.has("mlp_bias") || !truthy(fields.field("mlp_bias")) ||
          model.mlp_bias,
      origin << ": mlp_bias=true поддержан только для Llama/Qwen2/Qwen3");
  LLM_CHECK_MSG(
      !fields.has("rope_scaling") || fields.field("rope_scaling").is_null() ||
          model.uses_rope_scaling(),
      origin << ": rope_scaling поддержан только для Llama/Qwen2/Qwen3 "
                "(linear, yarn, llama3)");

  if (llama || qwen2 || qwen3 || qwen35) {
    const std::string activation = fields.has("hidden_act")
                                       ? fields.field("hidden_act").text()
                                       : std::string("silu");
    LLM_CHECK_MSG(
        activation == "silu" || activation == "swish",
        origin << ": hidden_act=\"" << activation
               << "\", а у нас SwiGLU с silu");
    // rope_interleaved — то самое различие в раскладке каналов, из-за
    // которого веса запросов и ключей приходится переставлять. Llama в
    // transformers считает половинками; если модель объявляет чередование,
    // перестановка не нужна, и наш импорт дал бы неверный результат.
    LLM_CHECK_MSG(
        !fields.has("rope_interleaved") ||
            !truthy(fields.field("rope_interleaved")),
        origin << ": rope_interleaved=true — такая модель хранит "
                  "каналы головы уже в нашем порядке, и перестановка "
                  "при импорте её испортит");
    (void)gemma;
    (void)gemma2;
    (void)gemma3;
    // У Llama размерность головы выводится делением, представить иную
    // нельзя; у Qwen3 head_dim задаётся явно и уже разобран выше.
    if (llama && fields.has("head_dim") && fields.field("head_dim").is_number()) {
      const int64_t declared = fields.field("head_dim").integer();
      LLM_CHECK_MSG(declared == model.head_dim(),
                    origin << ": head_dim=" << declared
                           << ", а у нас он выводится делением и равен "
                           << model.head_dim());
    }
  }

  // --- всё остальное ---
  // Для Gemma список полей, которые мы сознательно прочитали или проверили,
  // шире; для Llama всё лишнее по-прежнему ошибка.
  const char* const kGemmaFields[] = {
      "hidden_activation", "head_dim", "query_pre_attn_scalar",
      "sliding_window", "sliding_window_pattern", "layer_types",
      "attn_logit_softcapping", "final_logit_softcapping",
      "rope_local_base_freq", "rope_parameters",
      "use_bidirectional_attention",
  };
  const char* const kGemma3RootFields[] = {
      "text_config", "vision_config", "mm_tokens_per_image",
      "boi_token_index", "eoi_token_index", "image_token_index",
      "image_soft_token_index", "vision_soft_tokens_per_image",
  };
  const char* const kQwenFields[] = {
      "use_sliding_window", "sliding_window", "max_window_layers",
      "layer_types",
  };
  const char* const kQwen35Fields[] = {
      "attention_bias", "attn_output_gate", "dtype",
      "full_attention_interval", "head_dim", "hidden_act",
      "layer_types", "linear_conv_kernel_dim", "linear_key_head_dim",
      "linear_num_key_heads", "linear_num_value_heads",
      "linear_value_head_dim", "mlp_only_layers", "mtp_num_hidden_layers",
      "mtp_use_dedicated_embeddings", "mamba_ssm_dtype", "rope_parameters",
      "use_sliding_window", "sliding_window",
  };
  const char* const kQwen35RootFields[] = {
      "text_config", "vision_config", "image_token_id", "video_token_id",
      "vision_start_token_id", "vision_end_token_id",
  };

  const auto check_unknown = [&](const JsonValue& container,
                                 const std::string& container_origin,
                                 bool allow_gemma_fields,
                                 bool allow_gemma3_root,
                                 bool allow_qwen_fields,
                                 bool allow_qwen35_fields,
                                 bool allow_qwen35_root) {
    for (std::size_t i = 0; i < container.size(); ++i) {
      const std::string name = container.key_at(i);
      if (name == "vocab_size" || name == "hidden_size" ||
          name == "num_hidden_layers" || name == "num_attention_heads" ||
          name == "num_key_value_heads" || name == "intermediate_size" ||
          name == "rms_norm_eps" || name == "rope_theta") {
        continue;
      }
      if (name == "tie_word_embeddings" || name == "bos_token_id" ||
          name == "eos_token_id" || name == "pad_token_id" ||
          name == "model_type") {
        continue;
      }
      if (allow_gemma_fields) {
        bool known = false;
        const std::size_t count =
            sizeof(kGemmaFields) / sizeof(kGemmaFields[0]);
        for (std::size_t k = 0; k < count; ++k) {
          if (name == kGemmaFields[k]) {
            known = true;
            break;
          }
        }
        if (known) {
          result.ignored.push_back(name);
          continue;
        }
      }
      if (allow_gemma3_root) {
        bool known = false;
        const std::size_t count =
            sizeof(kGemma3RootFields) / sizeof(kGemma3RootFields[0]);
        for (std::size_t k = 0; k < count; ++k) {
          if (name == kGemma3RootFields[k]) {
            known = true;
            break;
          }
        }
        if (known) {
          result.ignored.push_back(name);
          continue;
        }
      }
      if (allow_qwen_fields) {
        bool known = false;
        const std::size_t count = sizeof(kQwenFields) / sizeof(kQwenFields[0]);
        for (std::size_t k = 0; k < count; ++k) {
          if (name == kQwenFields[k]) {
            known = true;
            break;
          }
        }
        if (known) {
          result.ignored.push_back(name);
          continue;
        }
      }
      const auto matches_list = [&](const char* const* list,
                                    std::size_t count) {
        for (std::size_t k = 0; k < count; ++k) {
          if (name == list[k]) {
            return true;
          }
        }
        return false;
      };
      if (allow_qwen35_fields &&
          matches_list(kQwen35Fields,
                       sizeof(kQwen35Fields) / sizeof(kQwen35Fields[0]))) {
        result.ignored.push_back(name);
        continue;
      }
      if (allow_qwen35_root &&
          matches_list(kQwen35RootFields,
                       sizeof(kQwen35RootFields) / sizeof(kQwen35RootFields[0]))) {
        result.ignored.push_back(name);
        continue;
      }
      if (is_harmless(name)) {
        result.ignored.push_back(name);
        continue;
      }
      LLM_CHECK_MSG(false,
                    container_origin << ": в config.json поле \"" << name
                                     << "\", смысл которого нам неизвестен. "
                                        "Пропустить его молча нельзя: если оно "
                                        "меняет вычисление, модель загрузится и "
                                        "будет выдавать связный мусор");
    }
  };

  if (llama) {
    check_unknown(fields, origin, false, false, false, false, false);
  } else if (qwen2 || qwen3) {
    check_unknown(fields, origin, false, false, true, false, false);
  } else if (qwen35) {
    if (model_type == "qwen3_5") {
      check_unknown(root, origin, false, false, false, false, true);
      check_unknown(fields, origin + ".text_config", false, false, false,
                    true, false);
    } else {
      check_unknown(fields, origin, false, false, false, true, false);
    }
  } else if (model_type == "gemma3") {
    check_unknown(root, origin, false, true, false, false, false);
    check_unknown(fields, origin + ".text_config", true, false, false, false,
                  false);
  } else {
    check_unknown(fields, origin, true, false, false, false, false);
  }

  if (qwen35) {
    model.validate();
  }
  return result;
}

HfConfig read_hf_config(const std::string& path, int64_t max_seq_len) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return parse_hf_config(buffer.str(), path, max_seq_len);
}

}  // namespace serialize
}  // namespace llm
