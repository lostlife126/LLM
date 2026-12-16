#include "serialize/hf_config.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "core/check.h"
#include "serialize/json.h"

namespace llm {
namespace serialize {
namespace {

// Семейство модели. Развилки задаются именно им, а не полями файла: в
// config.json нет поля «нормировка с нулевым центром» или «вентиль на выходе
// внимания» — это свойства семейства, и узнать их можно только по model_type.
// Отсюда и цена ошибки в этом месте: веса встанут, модель заработает, а
// считать будет не то.
// Разреженный FFN идёт сюда отдельным признаком, а не четвёртым-пятым-шестым
// значением перечисления. Причина в том, что он и есть отдельное решение:
// Qwen3-MoE — это Qwen3 с разреженным FFN и ничем больше (то же внимание, те
// же нормировки, modeling_qwen3_moe.py:126-150 против modeling_qwen3.py), а
// Qwen3.5-MoE — Qwen3.5 с ним же. Заведи их отдельными семействами, и каждую
// развилку пришлось бы перечислять дважды, причём забытое перечисление молча
// дало бы модель с чужими нормировками.
//
// Gemma — три семейства, а не одно, потому что их развилки реально разные:
// у первой нормировок две и внимание обычное, у второй их четыре (сэндвич),
// мягкие пределы логитов и окно через слой, у третьей к этому добавлены
// нормировка запросов с ключами, окно «пять из шести» и своё основание поворота
// у слоёв с окном, а пределов по умолчанию нет.
enum class Family { kLlama, kQwen2, kQwen3, kQwen35, kGemma, kGemma2, kGemma3 };

// Поля, которые ничего не меняют в вычислении: сведения о том, чем модель
// выложена, что с ней делать дальше и как её обучали. Список явный, потому что
// смысл проверки в обратном — всё, чего здесь нет, обязано быть прочитано или
// остановить загрузку.
//
// Поля, которые разбор читает или проверяет, здесь НЕ перечислены: они
// отмечаются прочитанными по ходу. Разница важна. Семейства читают разное, и
// поле линейного внимания у модели, объявившей себя Llama, означает, что она
// не Llama, — попади оно в этот список, оно бы прошло молча.
const char* const kHarmlessFields[] = {
    "attention_dropout",
    "pad_token_id",
    "unk_token_id",
    "initializer_range",  // только для обучения с нуля
    "pretraining_tp",  // разбиение при обучении, на веса не влияет
    "torch_dtype",  // тип в файле берётся из самого файла
    "dtype",                 // новое имя того же поля
    "transformers_version",  //
    "use_cache",  // относится к реализации, не к модели
    "_name_or_path",    //
    "is_llama_config",  // помета SmolLM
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

bool given(const JsonValue& value) {
  return value.defined() && !value.is_null();
}

// И truthy, и given получают ручку поля, которого в файле может не быть.
// Неопределённая ручка — это именно «поля нет», а не ошибка: отсутствующий
// флаг означает выключенный флаг.
bool truthy(const JsonValue& value) {
  if (!given(value)) {
    return false;
  }
  if (value.is_bool()) {
    return value.boolean();
  }
  if (value.is_number()) {
    return value.number() != 0.0;
  }
  return false;
}

// Поля поворота живут в двух местах: в новых конфигурациях внутри
// rope_parameters, в старых — на верхнем уровне. Их собственный разбор
// переносит верхние внутрь (standardize_rope_params в
// transformers/modeling_rope_utils.py:823), то есть читать нужно оба вида, и
// вложенное главнее.
JsonValue rope_parameter(const JsonValue& nested, const JsonValue& root,
                         const char* name) {
  if (nested.defined() && nested.is_object()) {
    const JsonValue inner = nested.find(name);
    if (given(inner)) {
      return inner;
    }
  }
  return root.find(name);
}

// --- DeepSeek ---
//
// Читается отдельной функцией, а не ещё одним значением Family. Причина та же,
// что у Gemma, только резче: у DeepSeek другое внимание (со скрытым
// представлением), другие имена полей (kv_lora_rank, n_routed_experts,
// first_k_dense_replace), и общий разбор Llama-подобных семейств, весь
// построенный на развилках по семейству, пришлось бы пересекать на каждом шагу.
// Отдельная функция читает только то, что у DeepSeek есть, а всё остальное
// останавливает загрузку по тому же правилу «неизвестное поле — отказ».
//
// Источники: configuration_deepseek_v2.py, configuration_deepseek_v3.py,
// modeling_deepseek_v2.py, modeling_deepseek_v3.py (transformers),
// modeling_rope_utils.py. Поля, которые встречаются в выложенных
// config.json, но в этих классах не объявлены (moe_layer_freq, ep_size,
// aux_loss_alpha, seq_aux, scoring_func, topk_method у V3,
// num_nextn_predict_layers, quantization_config), названы здесь по памяти о
// выложенных файлах, самих файлов у нас нет; ошибка в памяти даст отказ с
// именем поля, а не молчаливую подмену.
double yarn_mscale(double scale, double mscale) {
  // yarn_get_mscale, modeling_rope_utils.py:344-348.
  return scale <= 1.0 ? 1.0 : 0.1 * mscale * std::log(scale) + 1.0;
}

// Квантование весов в quantization_config: fp8 (блочные масштабы DeepSeek),
// GPTQ и AWQ (упакованные целые). Незнакомое в описании — отказ: если поле
// меняет вычисление, модель загрузилась бы и выдавала связный мусор.
void parse_quantization(const JsonValue& quantization,
                        const std::string& origin, HfConfig* result) {
  if (!given(quantization)) {
    return;
  }
  LLM_CHECK_MSG(quantization.is_object(),
                origin << ": quantization_config не объект");
  const std::string method = quantization.field("quant_method").text();
  const auto known = [&](const char* const* names, std::size_t count) {
    for (std::size_t i = 0; i < quantization.size(); ++i) {
      const std::string key = quantization.key_at(i);
      bool ok = false;
      for (std::size_t j = 0; j < count; ++j) {
        ok = ok || key == names[j];
      }
      LLM_CHECK_MSG(ok, origin << ": в quantization_config поле \"" << key
                               << "\", которого мы не разбираем");
    }
  };

  if (method == "gptq" || method == "awq") {
    const bool awq = method == "awq";
    // Поля, которые вычисление не меняют: либо задают способ обучения
    // квантования (sym, damp_percent, ...), либо видны по самим тензорам
    // (desc_act: порядок групп лежит в g_idx; lm_head: голова квантована, если
    // в файле есть её qweight; modules_to_not_convert: такие модули просто
    // без qweight).
    static const char* const kGptqKeys[] = {"quant_method",
                                            "bits",
                                            "group_size",
                                            "desc_act",
                                            "sym",
                                            "true_sequential",
                                            "damp_percent",
                                            "damp_auto_increment",
                                            "static_groups",
                                            "lm_head",
                                            "model_name_or_path",
                                            "model_file_base_name",
                                            "checkpoint_format",
                                            "format",
                                            "pack_dtype",
                                            "meta",
                                            "mse",
                                            "uri",
                                            "dynamic",
                                            "is_marlin_format",
                                            "tokenizer",
                                            "use_cuda_fp16",
                                            "block_name_to_quantize",
                                            "modules_in_block_to_quantize",
                                            "quant_type",
                                            "backend",
                                            "device"};
    static const char* const kAwqKeys[] = {
        "quant_method",   "bits",    "group_size",
        "zero_point",     "version", "modules_to_not_convert",
        "backend",        "do_fuse", "fuse_max_seq_len",
        "exllama_config", "w_bit",   "q_group_size"};
    if (awq) {
      known(kAwqKeys, sizeof(kAwqKeys) / sizeof(kAwqKeys[0]));
    } else {
      known(kGptqKeys, sizeof(kGptqKeys) / sizeof(kGptqKeys[0]));
    }
    QuantInfo& info = result->quant;
    info.method = awq ? QuantMethod::kAwq : QuantMethod::kGptq;
    const JsonValue bits = quantization.find("bits");
    const JsonValue size = quantization.find("group_size");
    info.bits = given(bits) ? bits.integer() : (awq ? 4 : 0);
    info.group_size = given(size) ? size.integer() : 128;
    LLM_CHECK_MSG(info.bits > 0, origin << ": в quantization_config нет bits");
    LLM_CHECK_MSG(info.group_size == -1 || info.group_size > 0,
                  origin << ": group_size=" << info.group_size);
    if (awq) {
      LLM_CHECK_MSG(info.bits == 4,
                    origin << ": AWQ в " << info.bits << " бит; читается 4");
      const JsonValue version = quantization.find("version");
      LLM_CHECK_MSG(!given(version) || version.text() == "gemm",
                    origin << ": version=\"" << version.text()
                           << "\": у AWQ читается раскладка GEMM; GEMV, "
                              "Marlin и прочие упакованы иначе");
      const JsonValue zero_point = quantization.find("zero_point");
      LLM_CHECK_MSG(!given(zero_point) || truthy(zero_point),
                    origin << ": zero_point=false: AWQ без нулей не читается");
      LLM_CHECK_MSG(!truthy(quantization.find("do_fuse")),
                    origin << ": do_fuse — слияние модулей при выводе, а не "
                              "формат; в файле его быть не должно");
      LLM_CHECK_MSG(!given(quantization.find("exllama_config")),
                    origin << ": exllama_config: упаковка Exllama другая");
      const JsonValue backend = quantization.find("backend");
      LLM_CHECK_MSG(!given(backend) || backend.text() == "autoawq",
                    origin << ": backend=\"" << backend.text()
                           << "\", а читается раскладка AutoAWQ");
      info.zero_minus_one = false;
    } else {
      LLM_CHECK_MSG(info.bits == 2 || info.bits == 4 || info.bits == 8,
                    origin << ": GPTQ в " << info.bits
                           << " бит; читаются 2, "
                              "4 и 8");
      const JsonValue pack = quantization.find("pack_dtype");
      LLM_CHECK_MSG(
          !given(pack) || pack.text() == "int32",
          origin << ": pack_dtype=\"" << pack.text() << "\", а читается int32");
      LLM_CHECK_MSG(!truthy(quantization.find("is_marlin_format")),
                    origin << ": формат Marlin упакован иначе");
      const JsonValue dynamic = quantization.find("dynamic");
      LLM_CHECK_MSG(!given(dynamic),
                    origin << ": dynamic — свои bits и group_size у отдельных "
                              "модулей; мы читаем одни на все");
      // Смещение нулей. Старый формат (checkpoint_format="gptq", он же
      // умолчание) хранит нули уменьшенными на единицу
      // (qlinear_cuda_old.py: «zeros -= 1» при упаковке и «zeros + 1» при
      // разворачивании); "gptq_v2" хранит как есть. Что v2 именно такой, взято
      // из torch-ветки GPTQModel, где при разворачивании прибавления нет;
      // функцию преобразования v1 -> v2 мы не читали.
      const JsonValue ck = quantization.find("checkpoint_format");
      const JsonValue fm = quantization.find("format");
      std::string format = "gptq";
      if (given(ck)) {
        format = ck.text();
      }
      if (given(fm)) {
        LLM_CHECK_MSG(!given(ck) || fm.text() == format,
                      origin << ": checkpoint_format и format расходятся");
        format = fm.text();
      }
      LLM_CHECK_MSG(
          format == "gptq" || format == "gptq_v2",
          origin << ": формат \"" << format << "\": читаются gptq и gptq_v2");
      info.zero_minus_one = format == "gptq";
    }
    return;
  }

  // fp8 (DeepSeek): формат выложенных файлов V3 известен по памяти, а не по
  // исходнику: веса E4M3, к каждой матрице — тензор <имя>_scale_inv формы
  // (ceil(строк / B0), ceil(столбцов / B1)), и значение равно fp8 * scale_inv.
  //
  // activation_scheme="dynamic" говорит о том, что при выводе у них квантуются
  // и активации. Мы считаем активации в float, и расхождение с настоящим
  // выводом будет порядка шага решётки E4M3 на активациях; оно в README
  // названо, а не скрыто.
  static const char* const kFp8Keys[] = {
      "quant_method", "fmt", "activation_scheme", "weight_block_size"};
  known(kFp8Keys, sizeof(kFp8Keys) / sizeof(kFp8Keys[0]));
  LLM_CHECK_MSG(method == "fp8", origin << ": quant_method=\"" << method
                                        << "\", а читаются fp8, gptq и awq");
  const JsonValue format = quantization.find("fmt");
  LLM_CHECK_MSG(
      !given(format) || format.text() == "e4m3",
      origin << ": fmt=\"" << format.text() << "\", а читается только e4m3");
  const JsonValue scheme = quantization.find("activation_scheme");
  LLM_CHECK_MSG(!given(scheme) || scheme.text() == "dynamic",
                origin << ": activation_scheme=\"" << scheme.text()
                       << "\", а известен только dynamic");
  const JsonValue block = quantization.find("weight_block_size");
  LLM_CHECK_MSG(given(block) && block.is_array() && block.size() == 2 &&
                    block.at(0).integer() > 0 && block.at(1).integer() > 0,
                origin << ": weight_block_size должен быть парой "
                          "положительных чисел; масштаб на тензор целиком или "
                          "на строку мы не читаем");
  result->quant.method = QuantMethod::kFp8;
  result->fp8_block_rows = block.at(0).integer();
  result->fp8_block_cols = block.at(1).integer();
}

HfConfig parse_deepseek(const JsonValue& root, const std::string& origin,
                        int64_t max_seq_len, bool v3, bool v32) {
  HfConfig result;
  nn::ModelConfig& model = result.model;
  std::vector<std::string> consumed;
  consumed.push_back("model_type");
  const auto take = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.find(name);
  };
  const auto require = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.field(name);
  };
  const auto integer_or = [&take](const char* name,
                                  int64_t fallback) -> int64_t {
    const JsonValue value = take(name);
    return given(value) ? value.integer() : fallback;
  };

  const JsonValue architectures = take("architectures");
  if (architectures.defined() && architectures.is_array() &&
      architectures.size() > 0) {
    result.architecture = architectures.at(0).text();
  }

  model.vocab_size = require("vocab_size").integer();
  model.d_model = require("hidden_size").integer();
  model.n_layers = require("num_hidden_layers").integer();
  model.n_heads = require("num_attention_heads").integer();
  model.ffn_hidden = require("intermediate_size").integer();
  const JsonValue eps = take("rms_norm_eps");
  model.norm_eps = given(eps) ? static_cast<float>(eps.number()) : 1e-6f;
  // Нормировки сжатого запроса и скрытого ключа у них создаются без eps и
  // потому всегда с 1e-6 (DeepseekV3RMSNorm(self.q_lora_rank),
  // modeling_deepseek_v3.py), а у остальных нормировок eps берётся из файла. У
  // нас eps один на модель, и расходятся они только если файл просит иное.
  LLM_CHECK_MSG(model.norm_eps == 1e-6f,
                origin << ": rms_norm_eps=" << model.norm_eps
                       << ", а нормировки q_a_layernorm и kv_a_layernorm у "
                          "них всегда с 1e-6, и один eps на модель этого не "
                          "выражает");

  // Голов ключей и значений у MLA столько же, сколько голов запросов: сжатие
  // идёт по скрытому представлению, а не по числу голов. Поле есть в файле, и
  // иное значение означало бы групповое внимание поверх MLA, которого нет ни
  // в одном их выпуске.
  const JsonValue kv_heads = take("num_key_value_heads");
  LLM_CHECK_MSG(!given(kv_heads) || kv_heads.integer() == model.n_heads,
                origin << ": num_key_value_heads=" << kv_heads.integer()
                       << " при " << model.n_heads
                       << " головах запросов. MLA с меньшим числом голов "
                          "ключей у нас не выражается");
  model.n_kv_heads = model.n_heads;

  const JsonValue tied = take("tie_word_embeddings");
  result.tie_embeddings = truthy(tied);
  model.tie_embeddings = result.tie_embeddings;
  const JsonValue bos = take("bos_token_id");
  if (bos.defined() && bos.is_number()) {
    result.bos_token_id = bos.integer();
  }
  const JsonValue eos = take("eos_token_id");
  if (eos.defined() && eos.is_number()) {
    result.eos_token_id = eos.integer();
  }

  model.norm = nn::NormKind::kRmsNorm;
  model.position = nn::PositionKind::kRope;
  model.ffn = nn::FfnKind::kSwiGlu;
  model.post_norm = false;
  model.z_loss_coef = 0.0f;
  LLM_CHECK_MSG(max_seq_len > 0, "окно должно быть положительным");
  model.max_seq_len = max_seq_len;

  const JsonValue activation = take("hidden_act");
  LLM_CHECK_MSG(!given(activation) || activation.text() == "silu" ||
                    activation.text() == "swish",
                origin << ": hidden_act=\"" << activation.text()
                       << "\", а у нас SwiGLU с silu");
  LLM_CHECK_MSG(!truthy(take("attention_bias")),
                origin << ": attention_bias=true. У MLA свободные члены "
                          "стоят у q_a_proj, kv_a_proj_with_mqa и o_proj "
                          "(modeling_deepseek_v3.py), а у нас у MLA их нет");
  LLM_CHECK_MSG(!truthy(take("mlp_bias")),
                origin << ": mlp_bias=true, а у нас линейные слои без "
                          "свободных членов");

  // --- MLA ---

  model.mla_kv_rank = integer_or("kv_lora_rank", 512);
  const JsonValue q_rank = take("q_lora_rank");
  // Явный null — «запрос без сжатия»; отсутствие поля — значение по умолчанию
  // класса (1536), и различать их нужно: configuration_deepseek_v3.py объявляет
  // int | None = 1536.
  model.mla_q_rank = root.find("q_lora_rank").defined()
                         ? (given(q_rank) ? q_rank.integer() : 0)
                         : 1536;
  // У V3.2 сжатие запроса обязательно: индексатор берёт на вход сжатый запрос
  // (DeepseekV32Attention создаёт q_a_proj без условий).
  LLM_CHECK_MSG(!v32 || model.mla_q_rank > 0,
                origin << ": q_lora_rank=null у V3.2: индексатор DSA берёт на "
                          "вход сжатый запрос");
  model.mla_nope_dim = integer_or("qk_nope_head_dim", 128);
  model.mla_rope_dim = integer_or("qk_rope_head_dim", 64);
  model.mla_value_dim = integer_or("v_head_dim", 128);
  const JsonValue head_dim = take("head_dim");
  LLM_CHECK_MSG(!given(head_dim) || head_dim.integer() == model.mla_rope_dim,
                origin << ": head_dim=" << head_dim.integer()
                       << ", а в их классе он равен qk_rope_head_dim="
                       << model.mla_rope_dim
                       << " (configuration_deepseek_v3.py, __post_init__)");
  if (v32) {
    // Разреженное внимание DSA (DeepseekV32Indexer; значения по умолчанию
    // класса: 64 головы, голова 128, 2048 позиций).
    model.dsa_heads = integer_or("index_n_heads", 64);
    model.dsa_head_dim = integer_or("index_head_dim", 128);
    model.dsa_topk = integer_or("index_topk", 2048);
    LLM_CHECK_MSG(model.dsa_topk > 0,
                  origin << ": index_topk=" << model.dsa_topk
                         << ", а у V3.2 внимание всегда разреженное");
    // Списки типов слоёв в их классе выводятся из других полей, и
    // расходиться с ними они не вправе: у нас схема одна.
    const JsonValue layer_types = take("layer_types");
    if (given(layer_types)) {
      LLM_CHECK_MSG(
          layer_types.is_array() &&
              static_cast<int64_t>(layer_types.size()) == model.n_layers,
          origin << ": layer_types не список длины " << model.n_layers);
      for (std::size_t i = 0; i < layer_types.size(); ++i) {
        LLM_CHECK_MSG(layer_types.at(i).text() == "indexed_attention",
                      origin << ": layer_types[" << i << "]=\""
                             << layer_types.at(i).text()
                             << "\", а у V3.2 каждый слой — "
                                "indexed_attention");
      }
    }
  }
  if (v3 && !v32) {
    const JsonValue interleave = take("rope_interleave");
    LLM_CHECK_MSG(!given(interleave) || truthy(interleave),
                  origin << ": rope_interleave=false. Каналы поворота лежат "
                            "половинками, и перестановка весов при чтении "
                            "для MLA не написана");
  }

  // --- разреженный FFN ---

  const int64_t experts = integer_or("n_routed_experts", v3 ? 256 : 64);
  const int64_t shared = integer_or("n_shared_experts", v3 ? 1 : 2);
  const int64_t expert_width =
      integer_or("moe_intermediate_size", v3 ? 2048 : 1407);
  const int64_t first_dense = integer_or("first_k_dense_replace", v3 ? 3 : 0);
  const JsonValue per_token = take("num_experts_per_tok");
  LLM_CHECK_MSG(v3 || given(per_token),
                origin << ": нет num_experts_per_tok (у DeepseekV2Config "
                          "значения по умолчанию нет)");
  const int64_t chosen = given(per_token) ? per_token.integer() : 8;
  const JsonValue scale = take("routed_scaling_factor");
  const double routed_scale = given(scale) ? scale.number() : (v3 ? 2.5 : 1.0);
  const JsonValue layer_freq = take("moe_layer_freq");
  LLM_CHECK_MSG(!given(layer_freq) || layer_freq.integer() == 1,
                origin << ": moe_layer_freq=" << layer_freq.integer()
                       << ", а у нас разреженные все слои после плотных");
  LLM_CHECK_MSG(experts > 0 && first_dense < model.n_layers,
                origin << ": " << experts << " экспертов и " << first_dense
                       << " плотных слоёв из " << model.n_layers
                       << " — разреженных слоёв нет, а «эксперты есть, но ни "
                          "в одном слое» у нас не выражается");

  const JsonValue method = take("topk_method");
  const JsonValue scoring = take("scoring_func");
  const JsonValue n_group = take("n_group");
  const JsonValue top_group = take("topk_group");
  if (v3) {
    // noaux_tc — их единственный способ у V3 (DeepseekV3TopkRouter не читает
    // поле вовсе); сигмоида — функция оценки.
    LLM_CHECK_MSG(!given(method) || method.text() == "noaux_tc",
                  origin << ": topk_method=\"" << method.text()
                         << "\", а у V3 один способ — noaux_tc");
    LLM_CHECK_MSG(!given(scoring) || scoring.text() == "sigmoid",
                  origin << ": scoring_func=\"" << scoring.text()
                         << "\", а у V3 оценки — сигмоиды");
    model.moe_sigmoid_router = true;
    const JsonValue normalize = take("norm_topk_prob");
    model.moe_normalize_weights = given(normalize) ? truthy(normalize) : true;
    const int64_t groups = given(n_group) ? n_group.integer() : 8;
    const int64_t kept = given(top_group) ? top_group.integer() : 4;
    LLM_CHECK_MSG(groups >= 1 && kept >= 1 && kept <= groups,
                  origin << ": n_group=" << groups << ", topk_group=" << kept);
    if (groups > 1) {
      model.moe_groups = groups;
      model.moe_top_groups = kept;
    } else {
      LLM_CHECK_MSG(kept == 1,
                    origin << ": topk_group=" << kept << " при одной группе");
    }
  } else {
    // V2: softmax по всем экспертам и top-k, без деления на сумму
    // (DeepseekV2TopkRouter, modeling_deepseek_v2.py:98-117). Два способа:
    // greedy — просто top-k; group_limited_greedy — сначала лучшие группы по
    // МАКСИМУМУ оценки в группе (у V3 — сумма двух лучших), потом top-k внутри
    // них.
    const bool limited =
        given(method) && method.text() == "group_limited_greedy";
    LLM_CHECK_MSG(
        !given(method) || method.text() == "greedy" || limited,
        origin << ": topk_method=\"" << method.text()
               << "\", а у V2 известны greedy и group_limited_greedy");
    LLM_CHECK_MSG(!given(scoring) || scoring.text() == "softmax",
                  origin << ": scoring_func=\"" << scoring.text() << "\"");
    if (limited) {
      // У класса V2 n_group и topk_group по умолчанию None, и для группового
      // способа они обязательны.
      LLM_CHECK_MSG(given(n_group) && given(top_group),
                    origin << ": group_limited_greedy без n_group и "
                              "topk_group");
      const int64_t groups = n_group.integer();
      const int64_t kept = top_group.integer();
      LLM_CHECK_MSG(
          groups >= 1 && kept >= 1 && kept <= groups,
          origin << ": n_group=" << groups << ", topk_group=" << kept);
      if (groups > 1) {
        model.moe_groups = groups;
        model.moe_top_groups = kept;
        model.moe_group_score_max = true;
      } else {
        LLM_CHECK_MSG(kept == 1,
                      origin << ": topk_group=" << kept << " при одной группе");
      }
    }
    // При greedy n_group и topk_group ничего не значат: код V2 их там не читает
    // (modeling_deepseek_v2.py:102-103). norm_topk_prob V2 не читает вовсе.
    take("norm_topk_prob");
    model.moe_normalize_weights = false;
  }
  // Общий эксперт у DeepSeek складывается без вентиля (V2 и V3). Если общих
  // экспертов нет, вентилю не к чему относиться, и остаётся значение по
  // умолчанию.
  model.moe_shared_gate = shared == 0;
  model.moe_experts = experts;
  model.moe_experts_per_token = chosen;
  model.moe_hidden = expert_width;
  model.moe_shared_hidden = shared * expert_width;
  model.moe_period = 1;
  model.moe_first_dense = first_dense;
  if (v32) {
    // mlp_layer_types — «dense» первых first_k_dense_replace слоёв и «sparse»
    // остальных (configuration_deepseek_v32.py, __post_init__); иной список
    // выражается нашей схемой только если совпадает с ней.
    const JsonValue types = take("mlp_layer_types");
    if (given(types)) {
      LLM_CHECK_MSG(
          types.is_array() &&
              static_cast<int64_t>(types.size()) == model.n_layers,
          origin << ": mlp_layer_types не список длины " << model.n_layers);
      for (std::size_t i = 0; i < types.size(); ++i) {
        const std::string expected =
            static_cast<int64_t>(i) < first_dense ? "dense" : "sparse";
        LLM_CHECK_MSG(types.at(i).text() == expected,
                      origin << ": mlp_layer_types[" << i << "]=\""
                             << types.at(i).text() << "\", а при "
                             << "first_k_dense_replace=" << first_dense
                             << " ожидалось \"" << expected << "\"");
      }
    }
  }
  model.moe_routed_scale = static_cast<float>(routed_scale);

  // Поля, которые у выложенных файлов есть, а вычисления не меняют: обучение
  // роутера (aux_loss_alpha, seq_aux) и разнесение по устройствам (ep_size).
  // Число модулей MTP тоже здесь: слой MTP лежит в файле после основных (у V3 —
  // номер 61), и этим импортом он не читается; он попадёт в report.unused.
  take("output_router_logits");
  take("aux_loss_alpha");
  take("seq_aux");
  take("ep_size");
  // Число модулей MTP: поле зовётся num_nextn_predict_layers в файлах и
  // num_mtp_layers в классе (configuration_deepseek_v3.py, attribute_map);
  // умолчание класса V3 — один модуль.
  const JsonValue nextn = take("num_nextn_predict_layers");
  const JsonValue mtp_layers = take("num_mtp_layers");
  LLM_CHECK_MSG(!given(nextn) || !given(mtp_layers) ||
                    nextn.integer() == mtp_layers.integer(),
                origin << ": num_nextn_predict_layers и num_mtp_layers — два "
                          "имени одного числа, и они разошлись");
  result.mtp_modules_in_file =
      given(nextn)
          ? nextn.integer()
          : (given(mtp_layers) ? mtp_layers.integer() : (v3 && !v32 ? 1 : 0));
  LLM_CHECK_MSG(result.mtp_modules_in_file >= 0,
                origin << ": число модулей MTP отрицательно");

  // --- поворот и растяжение (YaRN) ---

  const JsonValue parameters = take("rope_parameters");
  const JsonValue scaling_object = take("rope_scaling");
  LLM_CHECK_MSG(!(given(parameters) && given(scaling_object)),
                origin << ": заданы и rope_parameters, и rope_scaling");
  const JsonValue rope = given(parameters) ? parameters : scaling_object;
  const JsonValue window = take("max_position_embeddings");
  consumed.push_back("rope_theta");

  std::string rope_type = "default";
  if (given(rope)) {
    LLM_CHECK_MSG(rope.is_object(), origin << ": описание поворота не объект");
    for (std::size_t i = 0; i < rope.size(); ++i) {
      const std::string name = rope.key_at(i);
      const bool known =
          name == "rope_theta" || name == "rope_type" || name == "type" ||
          name == "factor" || name == "original_max_position_embeddings" ||
          name == "beta_fast" || name == "beta_slow" || name == "mscale" ||
          name == "mscale_all_dim" || name == "attention_factor" ||
          name == "truncate" || name == "partial_rotary_factor";
      LLM_CHECK_MSG(known, origin << ": в описании поворота поле \"" << name
                                  << "\", которого мы не разбираем");
    }
    const JsonValue kind = rope.find("rope_type");
    const JsonValue old_kind = rope.find("type");
    if (given(kind)) {
      rope_type = kind.text();
    } else if (given(old_kind)) {
      rope_type = old_kind.text();
    }
    const JsonValue partial = rope.find("partial_rotary_factor");
    LLM_CHECK_MSG(!given(partial) || partial.number() == 1.0,
                  origin << ": partial_rotary_factor у MLA: поворачивается "
                            "вся часть qk_rope_head_dim");
  }
  const JsonValue theta = rope_parameter(rope, root, "rope_theta");
  model.rope_theta =
      given(theta) ? static_cast<float>(theta.number()) : 10000.0f;

  if (rope_type != "default") {
    LLM_CHECK_MSG(rope_type == "yarn",
                  origin << ": rope_type=\"" << rope_type
                         << "\", а у DeepSeek мы читаем только yarn");
    const JsonValue factor = rope.find("factor");
    LLM_CHECK_MSG(given(factor), origin << ": при yarn не задан factor");
    model.rope_scaling = ops::RopeScaling::kYarn;
    model.rope_scaling_factor = static_cast<float>(factor.number());
    LLM_CHECK_MSG(model.rope_scaling_factor > 0.0f,
                  origin << ": factor=" << model.rope_scaling_factor);
    const JsonValue trained = rope.find("original_max_position_embeddings");
    if (given(trained)) {
      model.rope_original_max_position = trained.integer();
    } else {
      LLM_CHECK_MSG(given(window),
                    origin << ": нет ни original_max_position_embeddings, ни "
                              "max_position_embeddings");
      model.rope_original_max_position = window.integer();
    }
    LLM_CHECK_MSG(
        model.rope_original_max_position > 0,
        origin << ": обученное окно " << model.rope_original_max_position);
    const JsonValue truncate = rope.find("truncate");
    LLM_CHECK_MSG(!given(truncate) || truncate.boolean(),
                  origin << ": truncate=false");
    const JsonValue beta_fast = rope.find("beta_fast");
    const JsonValue beta_slow = rope.find("beta_slow");
    if (given(beta_fast)) {
      model.rope_beta_fast = static_cast<float>(beta_fast.number());
    }
    if (given(beta_slow)) {
      model.rope_beta_slow = static_cast<float>(beta_slow.number());
    }

    // Множитель на cos и sin повёрнутой части. Свой attention_factor, если он
    // задан; иначе, когда заданы оба mscale и mscale_all_dim, — отношение их
    // yarn_get_mscale (modeling_rope_utils.py:437-447); иначе нуль, то есть
    // наш вывод по умолчанию из factor, он же yarn_get_mscale(factor).
    const JsonValue attention = rope.find("attention_factor");
    const JsonValue mscale = rope.find("mscale");
    const JsonValue mscale_all = rope.find("mscale_all_dim");
    const double f = factor.number();
    if (given(attention)) {
      model.rope_attention_factor = static_cast<float>(attention.number());
    } else if (truthy(mscale) && truthy(mscale_all)) {
      model.rope_attention_factor =
          static_cast<float>(yarn_mscale(f, mscale.number()) /
                             yarn_mscale(f, mscale_all.number()));
    }
    // Отдельный множитель на масштаб внимания по ВСЕМ каналам запроса и ключа,
    // а не только повёрнутым: yarn_apply_mscale,
    // modeling_rope_utils.py:353-365.
    if (truthy(mscale_all)) {
      const double m = yarn_mscale(f, mscale_all.number());
      model.mla_score_multiplier = static_cast<float>(m * m);
    }
  } else if (given(rope)) {
    const char* const stretch_fields[] = {
        "factor",           "original_max_position_embeddings",
        "beta_fast",        "beta_slow",
        "mscale",           "mscale_all_dim",
        "attention_factor", "truncate"};
    for (std::size_t i = 0; i < sizeof(stretch_fields) / sizeof(char*); ++i) {
      LLM_CHECK_MSG(!given(rope.find(stretch_fields[i])),
                    origin << ": задано поле \"" << stretch_fields[i]
                           << "\", но растяжение не выбрано");
    }
  }

  // Квантование весов FP8. Формат выложенных файлов V3 известен по памяти, а
  // не по исходнику: веса E4M3, к каждой матрице — тензор <имя>_scale_inv
  // формы (ceil(строк / B0), ceil(столбцов / B1)), и значение равно
  // fp8 * scale_inv. Незнакомое в описании — отказ, а не догадка.
  //
  // activation_scheme="dynamic" говорит о том, что при выводе у них
  // квантуются и активации. Мы считаем активации в float, и расхождение с
  // настоящим выводом будет порядка шага решётки E4M3 на активациях; оно в
  // README названо, а не скрыто.
  parse_quantization(take("quantization_config"), origin, &result);

  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    if (std::find(consumed.begin(), consumed.end(), name) != consumed.end()) {
      continue;
    }
    if (is_harmless(name)) {
      result.ignored.push_back(name);
      continue;
    }
    LLM_CHECK_MSG(false,
                  origin << ": в config.json поле \"" << name
                         << "\", смысл которого нам неизвестен. Пропустить "
                            "его молча нельзя: если оно меняет вычисление, "
                            "модель загрузится и будет выдавать связный мусор");
  }
  model.validate();
  return result;
}

// --- RecurrentGemma ---
//
// Читается отдельной функцией, по той же причине, что и DeepSeek: у класса свои
// имена полей (lru_width, attention_window_size, conv1d_width, block_types,
// logits_soft_cap), и общий разбор, построенный на развилках по семейству,
// пришлось бы пересекать на каждом шагу. Источник — configuration_ и
// modeling_recurrent_gemma.py (прочитаны); config.json настоящих выпусков у нас
// нет, поэтому набор полей и их умолчания взяты из класса, а не из файла.
HfConfig parse_recurrent_gemma(const JsonValue& root, const std::string& origin,
                               int64_t max_seq_len) {
  HfConfig result;
  nn::ModelConfig& model = result.model;
  std::vector<std::string> consumed;
  consumed.push_back("model_type");
  const auto take = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.find(name);
  };
  const auto require = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.field(name);
  };

  const JsonValue architectures = take("architectures");
  if (architectures.defined() && architectures.is_array() &&
      architectures.size() > 0) {
    result.architecture = architectures.at(0).text();
  }

  model.vocab_size = require("vocab_size").integer();
  model.d_model = require("hidden_size").integer();
  model.n_layers = require("num_hidden_layers").integer();
  model.n_heads = require("num_attention_heads").integer();
  // FFN: в классе intermediate_size хранится удвоенным, а каждая из трёх
  // матриц берёт половину (RecurrentGemmaMlp: intermediate_size // 2).
  const int64_t intermediate = require("intermediate_size").integer();
  LLM_CHECK_MSG(intermediate > 0 && intermediate % 2 == 0,
                origin << ": intermediate_size=" << intermediate
                       << ": у RecurrentGemma ширина FFN — его половина");
  model.ffn_hidden = intermediate / 2;
  const JsonValue eps = take("rms_norm_eps");
  model.norm_eps = given(eps) ? static_cast<float>(eps.number()) : 1e-6f;

  const JsonValue kv_heads = take("num_key_value_heads");
  model.n_kv_heads = given(kv_heads) ? kv_heads.integer() : model.n_heads;
  LLM_CHECK_MSG(model.n_kv_heads > 0 && model.n_kv_heads <= model.n_heads &&
                    model.n_heads % model.n_kv_heads == 0,
                origin << ": num_key_value_heads=" << model.n_kv_heads
                       << " при " << model.n_heads << " головах");
  LLM_CHECK_MSG(model.n_heads > 0 && model.d_model % model.n_heads == 0,
                origin << ": hidden_size=" << model.d_model
                       << " не делится на число голов " << model.n_heads
                       << " (head_dim = hidden_size // heads)");

  const JsonValue activation = take("hidden_activation");
  LLM_CHECK_MSG(!given(activation) || activation.text() == "gelu_pytorch_tanh",
                origin << ": hidden_activation=\"" << activation.text()
                       << "\", а у нас GELU через тангенс");
  const JsonValue tied = take("tie_word_embeddings");
  result.tie_embeddings = given(tied) ? truthy(tied) : true;
  model.tie_embeddings = result.tie_embeddings;
  const JsonValue bos = take("bos_token_id");
  if (bos.defined() && bos.is_number()) {
    result.bos_token_id = bos.integer();
  }
  const JsonValue eos = take("eos_token_id");
  if (eos.defined() && eos.is_number()) {
    result.eos_token_id = eos.integer();
  }
  take("pad_token_id");
  take("use_cache");
  // Вес инициализации — для обучения с нуля, на загруженные веса не влияет.
  take("w_init_variance_scale");
  const JsonValue dropout = take("attention_dropout");
  LLM_CHECK_MSG(!given(dropout) || dropout.number() == 0.0,
                origin << ": attention_dropout=" << dropout.number()
                       << ": дропаут внимания — приём обучения, а не вывода");

  // Устройство, общее для всего класса.
  model.norm = nn::NormKind::kRmsNorm;
  model.zero_centered_norm = true;  // (1 + вес), RecurrentGemmaRMSNorm
  model.position = nn::PositionKind::kRope;
  model.ffn = nn::FfnKind::kGeGlu;
  model.ffn_bias = true;
  model.post_norm = false;
  model.scale_embeddings = true;
  model.embedding_multiplier_bf16 = true;
  model.attention_out_bias = true;  // o_proj с bias=True
  model.z_loss_coef = 0.0f;
  const JsonValue attention_bias = take("attention_bias");
  model.attention_qkv_bias = truthy(attention_bias);
  const JsonValue cap = take("logits_soft_cap");
  model.final_logit_softcap =
      given(cap) ? static_cast<float>(cap.number()) : 30.0f;
  LLM_CHECK_MSG(max_seq_len > 0, "окно должно быть положительным");
  model.max_seq_len = max_seq_len;

  // Окно внимания: у всех слоёв внимания одно.
  const JsonValue window = take("attention_window_size");
  model.sliding_window = given(window) ? window.integer() : 2048;
  LLM_CHECK_MSG(model.sliding_window > 0,
                origin << ": attention_window_size=" << model.sliding_window);

  // Рекуррентная часть.
  model.linear_kind = nn::LinearKind::kRgLru;
  const JsonValue lru = take("lru_width");
  const int64_t lru_width = given(lru) ? lru.integer() : model.d_model;
  // Ширина, равная hidden_size, записывается нулём — как и в самом классе
  // (None означает hidden_size); два написания одного и того же расходились бы
  // в сравнении конфигураций.
  model.lru_width = lru_width == model.d_model ? 0 : lru_width;
  const JsonValue conv = take("conv1d_width");
  model.linear_conv_kernel = given(conv) ? conv.integer() : 4;

  // Чередование блоков. У нас схема — период: последний слой каждой группы —
  // внимание, остальные рекуррентные ((layer + 1) % period == 0). Список
  // block_types у них повторяется по кругу ((block_types * 100)[:layers]),
  // то есть слой i берёт block_types[i % длина]; значит, схеме отвечают
  // списки «рекуррентные... внимание» и список из одного внимания.
  const JsonValue types = take("block_types");
  std::vector<std::string> pattern;
  if (given(types)) {
    LLM_CHECK_MSG(types.is_array() && types.size() > 0,
                  origin << ": block_types не непустой список");
    for (std::size_t i = 0; i < types.size(); ++i) {
      pattern.push_back(types.at(i).text());
    }
  } else {
    pattern = {"recurrent", "recurrent", "attention"};
  }
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    LLM_CHECK_MSG(pattern[i] == "recurrent" || pattern[i] == "attention",
                  origin << ": block_types[" << i << "]=\"" << pattern[i]
                         << "\"; известны recurrent и attention");
    LLM_CHECK_MSG(pattern[i] == "recurrent" || i + 1 == pattern.size(),
                  origin << ": block_types: внимание не последним в группе. "
                            "Наша схема — период, где внимание стоит "
                            "последним, и иной порядок ею не выражается");
  }
  if (pattern.size() == 1 && pattern[0] == "attention") {
    model.full_attention_period = 0;
    model.linear_kind = nn::LinearKind::kDeltaRule;
    model.lru_width = 0;
  } else {
    LLM_CHECK_MSG(pattern.back() == "attention",
                  origin << ": block_types без внимания в конце группы");
    model.full_attention_period = static_cast<int64_t>(pattern.size());
  }

  // Поворот: частичный, половинами; тип только обычный.
  const JsonValue parameters = take("rope_parameters");
  consumed.push_back("rope_theta");
  consumed.push_back("partial_rotary_factor");
  if (given(parameters)) {
    LLM_CHECK_MSG(parameters.is_object(),
                  origin << ": rope_parameters не объект");
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const std::string name = parameters.key_at(i);
      LLM_CHECK_MSG(name == "rope_theta" || name == "rope_type" ||
                        name == "partial_rotary_factor",
                    origin << ": в rope_parameters поле \"" << name
                           << "\", которого мы не разбираем");
    }
    const JsonValue kind = parameters.find("rope_type");
    LLM_CHECK_MSG(!given(kind) || kind.text() == "default",
                  origin << ": rope_type=\"" << kind.text()
                         << "\"; у RecurrentGemma поворот только обычный");
  }
  const JsonValue theta = rope_parameter(parameters, root, "rope_theta");
  model.rope_theta =
      given(theta) ? static_cast<float>(theta.number()) : 10000.0f;
  const JsonValue partial =
      rope_parameter(parameters, root, "partial_rotary_factor");
  const double factor = given(partial) ? partial.number() : 0.5;
  LLM_CHECK_MSG(factor > 0.0 && factor <= 1.0,
                origin << ": partial_rotary_factor=" << factor);
  const double rotated = factor * static_cast<double>(model.head_dim());
  const int64_t rotary = static_cast<int64_t>(rotated);  // int(...) у них
  LLM_CHECK_MSG(rotary > 0 && rotary % 2 == 0,
                origin << ": поворачиваемых координат " << rotary
                       << " при размерности головы " << model.head_dim());
  model.rope_rotary_dim = rotary == model.head_dim() ? 0 : rotary;

  parse_quantization(take("quantization_config"), origin, &result);

  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    if (std::find(consumed.begin(), consumed.end(), name) != consumed.end()) {
      continue;
    }
    if (is_harmless(name)) {
      result.ignored.push_back(name);
      continue;
    }
    LLM_CHECK_MSG(false,
                  origin << ": в config.json поле \"" << name
                         << "\", смысл которого нам неизвестен. Пропустить "
                            "его молча нельзя: если оно меняет вычисление, "
                            "модель загрузится и будет выдавать связный мусор");
  }
  model.validate();
  return result;
}

// vision_config SigLIP (configuration_siglip.py, прочитан): поля в
// SiglipConfig, умолчания — класса. Общее для Gemma 3 и DeepSeek-VL.
void parse_siglip_json(const JsonValue& vision, const std::string& origin,
                       nn::SiglipConfig* s, std::vector<std::string>* ignored) {
  LLM_CHECK_MSG(vision.is_object(), origin << ": vision_config не объект");
  for (std::size_t i = 0; i < vision.size(); ++i) {
    const std::string name = vision.key_at(i);
    const JsonValue value = vision.value_at(i);
    if (name == "hidden_size")
      s->hidden_size = value.integer();
    else if (name == "intermediate_size")
      s->intermediate_size = value.integer();
    else if (name == "num_hidden_layers")
      s->num_layers = value.integer();
    else if (name == "num_attention_heads")
      s->num_heads = value.integer();
    else if (name == "num_channels")
      s->channels = value.integer();
    else if (name == "image_size")
      s->image_size = value.integer();
    else if (name == "patch_size")
      s->patch_size = value.integer();
    else if (name == "layer_norm_eps")
      s->layer_norm_eps = value.number();
    else if (name == "hidden_act") {
      const std::string act = value.text();
      if (act == "gelu_pytorch_tanh" || act == "gelu_new")
        s->activation = nn::VisionActivation::kGeluTanh;
      else if (act == "gelu")
        s->activation = nn::VisionActivation::kGelu;
      else if (act == "quick_gelu")
        s->activation = nn::VisionActivation::kQuickGelu;
      else if (act == "silu")
        s->activation = nn::VisionActivation::kSilu;
      else
        LLM_CHECK_MSG(false, origin << ": vision_config.hidden_act \"" << act
                                    << "\" мы не считаем");
    } else {
      // model_type, vision_use_head (голова пулинга Gemma 3 не нужна),
      // attention_dropout и прочее, что на вычисление не влияет.
      ignored->push_back("vision_config." + name);
    }
  }
}

// --- T5Gemma ---
//
// Источники (прочитаны): configuration_t5gemma.py, modeling_t5gemma.py.
// T5GemmaConfig держит два T5GemmaModuleConfig — encoder и decoder. Поля модуля
// — те же, что у Gemma2Config и с теми же умолчаниями, плюс is_decoder,
// dropout_rate и cross_attention_hidden_size (выставляется декодеру из ширины
// энкодера). Поэтому модуль читается как Gemma 2 — разбором того же кода, а
// различия накладываются сверху.

void append_json_text(const JsonValue& value, std::string* out) {
  switch (value.kind()) {
    case JsonKind::kNull:
      *out += "null";
      return;
    case JsonKind::kBool:
      *out += value.boolean() ? "true" : "false";
      return;
    case JsonKind::kNumber: {
      const double x = value.number();
      char buffer[64];
      if (x == static_cast<double>(static_cast<long long>(x)) &&
          std::fabs(x) < 1e15) {
        std::snprintf(buffer, sizeof(buffer), "%lld",
                      static_cast<long long>(x));
      } else {
        std::snprintf(buffer, sizeof(buffer), "%.17g", x);
      }
      *out += buffer;
      return;
    }
    case JsonKind::kString: {
      *out += '"';
      const std::string s = value.text();
      for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"' || c == '\\') {
          *out += '\\';
          *out += static_cast<char>(c);
        } else if (c < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
          *out += buffer;
        } else {
          *out += static_cast<char>(c);
        }
      }
      *out += '"';
      return;
    }
    case JsonKind::kArray:
      *out += '[';
      for (std::size_t i = 0; i < value.size(); ++i) {
        if (i != 0) *out += ',';
        append_json_text(value.at(i), out);
      }
      *out += ']';
      return;
    case JsonKind::kObject:
      *out += '{';
      for (std::size_t i = 0; i < value.size(); ++i) {
        if (i != 0) *out += ',';
        *out += '"' + value.key_at(i) + "\":";
        append_json_text(value.value_at(i), out);
      }
      *out += '}';
      return;
  }
}

HfConfig parse_t5gemma(const JsonValue& root, const std::string& origin,
                       int64_t max_seq_len) {
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    const bool known =
        name == "model_type" || name == "architectures" || name == "encoder" ||
        name == "decoder" || name == "is_encoder_decoder" ||
        name == "dropout_rate" || name == "classifier_dropout_rate" ||
        name == "attention_dropout" || name == "tie_word_embeddings" ||
        name == "vocab_size" || name == "quantization_config" ||
        name == "initializer_range" || name == "bos_token_id" ||
        name == "eos_token_id" || is_harmless(name);
    LLM_CHECK_MSG(known, origin << ": у t5gemma поле \"" << name
                                << "\", которого мы не разбираем");
  }
  // Умолчания модуля — Gemma 2 (configuration_t5gemma.py).
  const char* const defaults =
      "\"vocab_size\":256000,\"hidden_size\":2304,"
      "\"intermediate_size\":9216,\"num_hidden_layers\":26,"
      "\"num_attention_heads\":8,\"num_key_value_heads\":4,"
      "\"head_dim\":256,\"hidden_activation\":\"gelu_pytorch_tanh\","
      "\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-6";
  int64_t encoder_width = 0;
  int64_t declared_cross = -1;
  const auto module_text = [&](const char* field, bool decoder) {
    const JsonValue module = root.find(field);
    if (given(module)) {
      LLM_CHECK_MSG(module.is_object(),
                    origin << ": " << field << " не объект");
    }
    // model_type — первым: у каждого умолчания тогда есть запятая спереди, и
    // замена по ",\"имя\":" находит и самое первое из них (раньше первое
    // умолчание, vocab_size, не заменялось, а дописывалось вторым ключом, и
    // побеждало умолчание).
    std::string text = std::string("{\"model_type\":\"gemma2\",") + defaults;
    if (given(module)) {
      for (std::size_t i = 0; i < module.size(); ++i) {
        const std::string name = module.key_at(i);
        const JsonValue value = module.value_at(i);
        if (name == "model_type" || name == "is_decoder" ||
            name == "dropout_rate" || name == "tie_word_embeddings") {
          continue;
        }
        if (name == "cross_attention_hidden_size") {
          if (decoder && given(value)) declared_cross = value.integer();
          continue;
        }
        // Поле, уже взятое из умолчаний, заменяется: дубликат ключа разбор
        // бы не принял.
        const std::string needle = ",\"" + name + "\":";
        std::size_t at = text.find(needle);
        std::string field_text = "\"" + name + "\":";
        append_json_text(value, &field_text);
        if (at != std::string::npos) {
          // Конец старого значения — до следующей запятой верхнего уровня:
          // умолчания простые (числа и строки без запятых внутри).
          std::size_t end = text.find(',', at + 1);
          if (end == std::string::npos) end = text.size();
          text.replace(at + 1, end - at - 1, field_text);
        } else {
          text += "," + field_text;
        }
      }
    }
    text += "}";
    return text;
  };
  const std::string encoder_json = module_text("encoder", false);
  const std::string decoder_json = module_text("decoder", true);
  HfConfig encoder =
      parse_hf_config(encoder_json, origin + " (энкодер)", max_seq_len);
  HfConfig result =
      parse_hf_config(decoder_json, origin + " (декодер)", max_seq_len);
  encoder_width = encoder.model.d_model;
  LLM_CHECK_MSG(declared_cross < 0 || declared_cross == encoder_width,
                origin << ": cross_attention_hidden_size " << declared_cross
                       << " не равен ширине энкодера " << encoder_width);
  // Энкодер двунаправленный; окно — радиус целиком (|q - k| <= sliding_window,
  // sliding_window_bidirectional_overlay), без деления пополам, как у Gemma 3.
  // Наше окно — число ключей позади, то есть радиус + 1.
  nn::ModelConfig enc = encoder.model;
  enc.bidirectional_attention = true;
  if (enc.sliding_window > 0) {
    enc.sliding_window += 1;
  }
  enc.tie_embeddings = true;
  enc.validate();
  const JsonValue tie = root.find("tie_word_embeddings");
  result.tie_embeddings = given(tie) ? truthy(tie) : true;
  result.model.tie_embeddings = result.tie_embeddings;
  result.model.cross_attention_width = encoder_width;
  result.model.validate();
  result.t5gemma = true;
  result.encoder_model = enc;
  for (std::size_t i = 0; i < encoder.ignored.size(); ++i) {
    result.ignored.push_back("encoder." + encoder.ignored[i]);
  }
  return result;
}

// --- T5Gemma 2 ---
//
// Источники (прочитаны): configuration_t5gemma2.py, modeling_t5gemma2.py.
// Модули (текст энкодера и декодер) — Gemma 3 (gemma3_text) с умолчаниями
// T5Gemma2TextConfig; различия накладываются сверху: энкодер двунаправленный с
// асимметричным окном, декодер читает память слитым вниманием.
HfConfig parse_t5gemma2(const JsonValue& root, const std::string& origin,
                        int64_t max_seq_len) {
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    const bool known =
        name == "model_type" || name == "architectures" || name == "encoder" ||
        name == "decoder" || name == "is_encoder_decoder" ||
        name == "dropout_rate" || name == "classifier_dropout_rate" ||
        name == "attention_dropout" || name == "tie_word_embeddings" ||
        name == "vocab_size" || name == "quantization_config" ||
        name == "initializer_range" || name == "bos_token_id" ||
        name == "eos_token_id" || name == "pad_token_id" ||
        name == "image_token_index" || name == "image_token_id" ||
        name == "eoi_token_index" || name == "eoi_token_id" ||
        is_harmless(name);
    LLM_CHECK_MSG(known, origin << ": у t5gemma2 поле \"" << name
                                << "\", которого мы не разбираем");
  }
  const JsonValue is_ed = root.find("is_encoder_decoder");
  LLM_CHECK_MSG(!given(is_ed) || truthy(is_ed),
                origin << ": T5Gemma 2 только энкодер-декодер");
  // Умолчания T5Gemma2TextConfig и T5Gemma2DecoderConfig совпадают.
  const char* const defaults =
      "\"vocab_size\":262208,\"hidden_size\":2304,"
      "\"intermediate_size\":9216,\"num_hidden_layers\":26,"
      "\"num_attention_heads\":8,\"num_key_value_heads\":4,"
      "\"head_dim\":256,\"hidden_activation\":\"gelu_pytorch_tanh\","
      "\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-6,"
      "\"query_pre_attn_scalar\":256,\"sliding_window\":4096,"
      "\"tie_word_embeddings\":true,\"attention_bias\":false,"
      "\"bos_token_id\":2,\"eos_token_id\":1,\"pad_token_id\":0";
  const auto module_text = [&](const JsonValue& module) {
    // model_type — первым: у каждого умолчания тогда есть запятая спереди, и
    // замена по ",\"имя\":" находит и самое первое из них.
    std::string text =
        std::string("{\"model_type\":\"gemma3_text\",") + defaults;
    if (given(module)) {
      LLM_CHECK_MSG(module.is_object(),
                    origin << ": описание модуля не объект");
      for (std::size_t i = 0; i < module.size(); ++i) {
        const std::string name = module.key_at(i);
        if (name == "model_type" || name == "is_decoder" ||
            name == "dropout_rate" || name == "tie_word_embeddings") {
          continue;
        }
        const std::string needle = ",\"" + name + "\":";
        std::string field_text = "\"" + name + "\":";
        append_json_text(module.value_at(i), &field_text);
        const std::size_t at = text.find(needle);
        if (at != std::string::npos) {
          std::size_t end = text.find(',', at + 1);
          if (end == std::string::npos) end = text.size();
          text.replace(at + 1, end - at - 1, field_text);
        } else {
          text += "," + field_text;
        }
      }
    }
    return text + "}";
  };
  const JsonValue encoder_json = root.find("encoder");
  const JsonValue decoder_json = root.find("decoder");
  JsonValue text_json;
  JsonValue vision_json;
  int64_t boi = 255999;
  int64_t eoi = 256000;
  int64_t mm_tokens = 256;
  if (given(encoder_json)) {
    LLM_CHECK_MSG(encoder_json.is_object(), origin << ": encoder не объект");
    for (std::size_t i = 0; i < encoder_json.size(); ++i) {
      const std::string name = encoder_json.key_at(i);
      const bool known =
          name == "model_type" || name == "text_config" ||
          name == "vision_config" || name == "mm_tokens_per_image" ||
          name == "boi_token_index" || name == "eoi_token_index" ||
          name == "image_token_index" || name == "initializer_range" ||
          name == "tie_word_embeddings" || is_harmless(name);
      LLM_CHECK_MSG(known, origin << ": у encoder поле \"" << name
                                  << "\", которого мы не разбираем");
    }
    text_json = encoder_json.find("text_config");
    vision_json = encoder_json.find("vision_config");
    const JsonValue b = encoder_json.find("boi_token_index");
    const JsonValue e = encoder_json.find("eoi_token_index");
    const JsonValue m = encoder_json.find("mm_tokens_per_image");
    if (given(b)) boi = b.integer();
    if (given(e)) eoi = e.integer();
    if (given(m)) mm_tokens = m.integer();
  }
  // Заглушка изображения — поле верхнего уровня (умолчание 256001): собственное
  // поле энкодера в __post_init__ им перезаписывается.
  const JsonValue top_image = root.find("image_token_index");
  const JsonValue top_image_id = root.find("image_token_id");
  const int64_t image_token =
      given(top_image)
          ? top_image.integer()
          : (given(top_image_id) ? top_image_id.integer() : 256001);

  HfConfig encoder = parse_hf_config(module_text(text_json),
                                     origin + " (энкодер)", max_seq_len);
  HfConfig result = parse_hf_config(module_text(decoder_json),
                                    origin + " (декодер)", max_seq_len);
  LLM_CHECK_MSG(encoder.model.d_model == result.model.d_model,
                origin << ": ширина энкодера " << encoder.model.d_model
                       << " и декодера " << result.model.d_model
                       << " различны: T5Gemma 2 такого не допускает");
  LLM_CHECK_MSG(encoder.model.vocab_size == result.model.vocab_size,
                origin << ": словари энкодера и декодера различны");

  // Окно энкодера — sliding_window_mask_function(W, is_causal=False): позади
  // (W + 1) // 2 ключей вместе с собой, впереди W // 2. Наше окно — число
  // видимых позади; передний радиус при чётном W на единицу больше.
  // Предел логитов внимания (attn_logit_softcapping) в T5Gemma 2 читается
  // конфигом, но в вызов внимания не передаётся (softcap=None по умолчанию во
  // всех трёх вызовах, modeling_t5gemma2.py), так что на вычисление не влияет.
  // Предел финальных логитов — влияет, и разбор Gemma 3 его уже взял.
  encoder.model.attn_logit_softcap = 0.0f;
  result.model.attn_logit_softcap = 0.0f;
  nn::ModelConfig enc = encoder.model;
  enc.bidirectional_attention = true;
  if (enc.sliding_window > 0) {
    const int64_t w = enc.sliding_window;
    enc.sliding_window = (w + 1) / 2;
    enc.bidirectional_extra_right = w % 2 == 0;
  }
  enc.tie_embeddings = true;
  enc.eoi_token = eoi;
  enc.validate();

  const JsonValue tie = root.find("tie_word_embeddings");
  result.tie_embeddings = given(tie) ? truthy(tie) : true;
  result.model.tie_embeddings = result.tie_embeddings;
  result.model.cross_attention_width = result.model.d_model;
  result.model.cross_merged = true;
  result.model.eoi_token = eoi;
  result.model.validate();
  result.t5gemma2 = true;
  result.encoder_model = enc;
  result.image_token_id = image_token;
  result.vision_start_token_id = boi;
  result.vision_end_token_id = eoi;
  if (given(vision_json)) {
    nn::SiglipConfig& s = result.siglip;
    parse_siglip_json(vision_json, origin, &s, &result.ignored);
    s.mm_tokens_per_image = mm_tokens;
    s.text_hidden = result.model.d_model;
    s.validate();
    result.has_siglip = true;
  }
  for (std::size_t i = 0; i < encoder.ignored.size(); ++i) {
    result.ignored.push_back("encoder." + encoder.ignored[i]);
  }
  return result;
}

// Период схемы «полный слой — последний в группе» по layer_types; без списка —
// fallback (у класса по умолчанию: пять у Gemma 3n, шесть у Gemma 4). Список,
// не укладывающийся в такую схему, отвергается: молча читать его как период
// значило бы описать другую модель.
int64_t period_from_layer_types(const JsonValue& types, int64_t n_layers,
                                int64_t fallback, const std::string& origin) {
  if (!given(types)) {
    return fallback;
  }
  LLM_CHECK_MSG(
      types.is_array() && static_cast<int64_t>(types.size()) == n_layers,
      origin << ": layer_types не список длины " << n_layers);
  int64_t period = 0;
  for (std::size_t i = 0; i < types.size() && period == 0; ++i) {
    if (types.at(i).text() == "full_attention") {
      period = static_cast<int64_t>(i) + 1;
    }
  }
  LLM_CHECK_MSG(period > 0, origin << ": layer_types без полного внимания");
  for (std::size_t i = 0; i < types.size(); ++i) {
    const bool full = (static_cast<int64_t>(i) + 1) % period == 0;
    LLM_CHECK_MSG(
        types.at(i).text() == (full ? "full_attention" : "sliding_attention"),
        origin << ": layer_types[" << i << "]=\"" << types.at(i).text()
               << "\" не укладывается в схему «полный слой — последний в "
                  "группе из "
               << period << "»");
  }
  return period;
}

// --- Gemma 3n ---
//
// Читается текстовая часть. Файлы выложены как многомодальная модель
// (model_type "gemma3n": text_config рядом с vision_config и audio_config), и
// веса текста лежат под model.language_model.; зрительная и звуковая башни и
// их эмбеддеры нам не нужны и читаются как невостребованные. Источник —
// configuration_gemma3n.py (прочитан); config.json настоящих выпусков у нас
// нет, поэтому набор полей и умолчания взяты из класса.
HfConfig parse_gemma3n(const JsonValue& file_root, const std::string& origin,
                       int64_t max_seq_len) {
  HfConfig result;
  nn::ModelConfig& model = result.model;
  JsonValue root = file_root;
  const JsonValue outer_type = file_root.find("model_type");
  const bool wrapper = outer_type.defined() && outer_type.is_string() &&
                       outer_type.text() == "gemma3n";
  if (wrapper) {
    root = file_root.find("text_config");
    LLM_CHECK_MSG(given(root) && root.is_object(),
                  origin << ": у gemma3n нет text_config");
    result.vision_wrapper = true;
    for (std::size_t i = 0; i < file_root.size(); ++i) {
      const std::string name = file_root.key_at(i);
      const bool known =
          name == "model_type" || name == "architectures" ||
          name == "text_config" || name == "vision_config" ||
          name == "audio_config" || name == "audio_soft_tokens_per_image" ||
          name == "vision_soft_tokens_per_image" || name == "boi_token_id" ||
          name == "eoi_token_id" || name == "image_token_id" ||
          name == "boa_token_id" || name == "eoa_token_id" ||
          name == "audio_token_id" || name == "initializer_range" ||
          name == "tie_word_embeddings" || name == "use_cache" ||
          name == "quantization_config" || is_harmless(name);
      LLM_CHECK_MSG(known, origin << ": рядом с text_config поле \"" << name
                                  << "\", которого мы не разбираем");
    }
    const JsonValue architectures = file_root.find("architectures");
    if (architectures.defined() && architectures.is_array() &&
        architectures.size() > 0) {
      result.architecture = architectures.at(0).text();
    }
  }

  std::vector<std::string> consumed;
  consumed.push_back("model_type");
  const auto take = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.find(name);
  };
  const auto integer_or = [&take](const char* name,
                                  int64_t fallback) -> int64_t {
    const JsonValue value = take(name);
    return given(value) ? value.integer() : fallback;
  };
  const JsonValue inner_type = root.find("model_type");
  LLM_CHECK_MSG(!given(inner_type) || inner_type.text() == "gemma3n_text",
                origin << ": model_type текста \"" << inner_type.text()
                       << "\", а ждали gemma3n_text");

  model.vocab_size = integer_or("vocab_size", 262400);
  model.d_model = integer_or("hidden_size", 2048);
  model.n_layers = integer_or("num_hidden_layers", 35);
  model.n_heads = integer_or("num_attention_heads", 8);
  model.n_kv_heads = integer_or("num_key_value_heads", 2);
  LLM_CHECK_MSG(model.n_heads > 0 && model.d_model % model.n_heads == 0,
                origin << ": hidden_size=" << model.d_model
                       << " не делится на число голов " << model.n_heads);
  const int64_t head_dim = integer_or("head_dim", 256);
  model.attention_head_dim =
      head_dim == model.d_model / model.n_heads ? 0 : head_dim;
  const JsonValue eps = take("rms_norm_eps");
  model.norm_eps = given(eps) ? static_cast<float>(eps.number()) : 1e-6f;

  // Ширина FFN: число или список по слоям. Равномерный список записывается как
  // число — два написания одного и того же расходились бы в сравнении.
  const JsonValue width = take("intermediate_size");
  if (given(width) && width.is_array()) {
    LLM_CHECK_MSG(static_cast<int64_t>(width.size()) == model.n_layers,
                  origin << ": intermediate_size — список из " << width.size()
                         << " значений при " << model.n_layers << " слоях");
    bool uniform = true;
    for (std::size_t i = 0; i < width.size(); ++i) {
      model.ffn_hidden_layers.push_back(width.at(i).integer());
      uniform = uniform && width.at(i).integer() == width.at(0).integer();
    }
    model.ffn_hidden = width.at(0).integer();
    if (uniform) {
      model.ffn_hidden_layers.clear();
    }
  } else {
    model.ffn_hidden = given(width) ? width.integer() : 16384;
  }

  const JsonValue activation = take("hidden_activation");
  LLM_CHECK_MSG(!given(activation) || activation.text() == "gelu_pytorch_tanh",
                origin << ": hidden_activation=\"" << activation.text()
                       << "\", а у нас GELU через тангенс");
  LLM_CHECK_MSG(!truthy(take("attention_bias")),
                origin << ": attention_bias=true: у Gemma 3n свободных "
                          "членов у проекций внимания нет");
  const JsonValue dropout = take("attention_dropout");
  LLM_CHECK_MSG(!given(dropout) || dropout.number() == 0.0,
                origin << ": attention_dropout — приём обучения, а не вывода");
  take("initializer_range");
  take("use_cache");
  take("pad_token_id");
  const JsonValue bos = take("bos_token_id");
  if (bos.defined() && bos.is_number()) {
    result.bos_token_id = bos.integer();
  }
  const JsonValue eos = take("eos_token_id");
  if (eos.defined() && eos.is_number()) {
    result.eos_token_id = eos.integer();
  }
  take("max_position_embeddings");
  const JsonValue tied = take("tie_word_embeddings");
  result.tie_embeddings = given(tied) ? truthy(tied) : true;
  model.tie_embeddings = result.tie_embeddings;

  // Устройство, общее для всего класса.
  model.norm = nn::NormKind::kRmsNorm;
  model.zero_centered_norm = false;  // вес — множитель, а не (1 + вес)
  model.position = nn::PositionKind::kRope;
  model.ffn = nn::FfnKind::kGeGlu;
  model.post_norm = false;
  model.sandwich_norm = true;
  model.qk_norm = true;
  model.value_norm = true;
  model.scale_embeddings = true;
  // Оценки внимания без масштаба: у них self.scaling = 1.0 (знаменатель 1).
  model.query_pre_attn_scalar = 1.0f;
  model.z_loss_coef = 0.0f;
  LLM_CHECK_MSG(max_seq_len > 0, "окно должно быть положительным");
  model.max_seq_len = max_seq_len;
  const JsonValue cap = take("final_logit_softcapping");
  const bool cap_listed = root.find("final_logit_softcapping").defined();
  model.final_logit_softcap =
      cap_listed ? (given(cap) ? static_cast<float>(cap.number()) : 0.0f)
                 : 30.0f;

  // Слои с окном и без: наша схема — период, где полным оказывается последний
  // слой группы ((layer + 1) % period == 0); у класса по умолчанию период пять.
  model.sliding_window = integer_or("sliding_window", 512);
  LLM_CHECK_MSG(model.sliding_window > 0,
                origin << ": sliding_window=" << model.sliding_window);
  const int64_t period =
      period_from_layer_types(take("layer_types"), model.n_layers, 5, origin);
  model.sliding_window_period = period;

  // Поворот: свои основания у слоёв с окном и без. Новая запись — словарь по
  // видам слоёв; старая — rope_theta (полные) и rope_local_base_freq (окно).
  const JsonValue parameters = take("rope_parameters");
  const JsonValue legacy_scaling = take("rope_scaling");
  LLM_CHECK_MSG(!given(legacy_scaling),
                origin << ": rope_scaling: растяжение позиций у Gemma 3n мы не "
                          "читаем");
  double global_theta = 1000000.0;
  double local_theta = 10000.0;
  consumed.push_back("rope_theta");
  consumed.push_back("rope_local_base_freq");
  if (given(parameters)) {
    LLM_CHECK_MSG(parameters.is_object(),
                  origin << ": rope_parameters не объект");
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const std::string name = parameters.key_at(i);
      LLM_CHECK_MSG(name == "full_attention" || name == "sliding_attention",
                    origin << ": в rope_parameters вид слоёв \"" << name
                           << "\", которого мы не разбираем");
      const JsonValue entry = parameters.value_at(i);
      if (!given(entry)) {
        continue;
      }
      for (std::size_t j = 0; j < entry.size(); ++j) {
        const std::string key = entry.key_at(j);
        LLM_CHECK_MSG(key == "rope_type" || key == "rope_theta",
                      origin << ": в rope_parameters." << name << " поле \""
                             << key << "\", которого мы не разбираем");
      }
      const JsonValue kind = entry.find("rope_type");
      LLM_CHECK_MSG(!given(kind) || kind.text() == "default",
                    origin << ": rope_type=\"" << kind.text() << "\" у слоёв "
                           << name << ": растяжение не " << "читается");
      const JsonValue theta = entry.find("rope_theta");
      if (given(theta)) {
        (name == "full_attention" ? global_theta : local_theta) =
            theta.number();
      }
    }
  }
  const JsonValue flat_global = root.find("rope_theta");
  if (given(flat_global)) {
    global_theta = flat_global.number();
  }
  const JsonValue flat_local = root.find("rope_local_base_freq");
  if (given(flat_local)) {
    local_theta = flat_local.number();
  }
  model.rope_theta = static_cast<float>(global_theta);
  model.rope_local_theta = static_cast<float>(local_theta);

  // AltUp, LAuReL, вход по слоям, общий KV.
  model.altup_inputs = integer_or("altup_num_inputs", 4);
  LLM_CHECK_MSG(integer_or("altup_active_idx", 0) == 0,
                origin << ": altup_active_idx не нуль: слой прибавляет вклад к "
                          "потокам с первого, и иной активный поток описывал "
                          "бы другую модель");
  take("altup_coef_clip");  // срез коэффициентов — только при обучении
  const JsonValue correct_scale = take("altup_correct_scale");
  model.altup_correct_scale =
      given(correct_scale) ? truthy(correct_scale) : true;
  model.laurel_rank = integer_or("laurel_rank", 64);
  model.per_layer_dim = integer_or("hidden_size_per_layer_input", 256);
  model.per_layer_vocab = integer_or("vocab_size_per_layer_input", 262144);
  model.kv_shared_layers = integer_or("num_kv_shared_layers", 15);

  // Доля разреженности активации по слоям: число на все, список или умолчание
  // класса (первые десять слоёв — 0.95, если слоёв больше десяти).
  const JsonValue sparsity = take("activation_sparsity_pattern");
  std::vector<float> pattern;
  if (given(sparsity) && sparsity.is_array()) {
    LLM_CHECK_MSG(static_cast<int64_t>(sparsity.size()) == model.n_layers,
                  origin << ": activation_sparsity_pattern из "
                         << sparsity.size() << " значений при "
                         << model.n_layers << " слоях");
    for (std::size_t i = 0; i < sparsity.size(); ++i) {
      pattern.push_back(static_cast<float>(sparsity.at(i).number()));
    }
  } else if (given(sparsity)) {
    pattern.assign(static_cast<std::size_t>(model.n_layers),
                   static_cast<float>(sparsity.number()));
  } else {
    const int64_t sparse_layers = model.n_layers > 10 ? 10 : 0;
    for (int64_t i = 0; i < model.n_layers; ++i) {
      pattern.push_back(i < sparse_layers ? 0.95f : 0.0f);
    }
  }
  bool any_sparse = false;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    any_sparse = any_sparse || pattern[i] > 0.0f;
  }
  if (any_sparse) {
    model.activation_sparsity = pattern;
  }

  parse_quantization(take("quantization_config"), origin, &result);
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    if (std::find(consumed.begin(), consumed.end(), name) != consumed.end()) {
      continue;
    }
    if (is_harmless(name)) {
      result.ignored.push_back(name);
      continue;
    }
    LLM_CHECK_MSG(false,
                  origin << ": в config.json поле \"" << name
                         << "\", смысл которого нам неизвестен. Пропустить "
                            "его молча нельзя: если оно меняет вычисление, "
                            "модель загрузится и будет выдавать связный мусор");
  }
  model.validate();
  return result;
}

// --- Gemma 4 ---
//
// Описание зрительной башни: vision_config с полями Gemma4VisionConfig
// (configuration_gemma4.py, прочитан); пропущенные поля берут умолчания класса.
// Неизвестное поле — отказ: оно могло бы менять вычисление.
void parse_gemma4_vision(const JsonValue& vision, const std::string& origin,
                         HfConfig* result) {
  LLM_CHECK_MSG(vision.is_object(), origin << ": vision_config не объект");
  nn::Gemma4VisionConfig& c = result->gemma4_vision;
  c = nn::Gemma4VisionConfig();
  const auto integer = [&](const char* name, int64_t* target) {
    const JsonValue value = vision.find(name);
    if (given(value)) *target = value.integer();
  };
  const auto flag = [&](const char* name, bool* target) {
    const JsonValue value = vision.find(name);
    if (given(value)) *target = truthy(value);
  };
  integer("hidden_size", &c.hidden_size);
  integer("intermediate_size", &c.intermediate_size);
  integer("num_hidden_layers", &c.num_hidden_layers);
  integer("num_attention_heads", &c.num_attention_heads);
  integer("num_key_value_heads", &c.num_key_value_heads);
  integer("head_dim", &c.head_dim);
  integer("pooling_kernel_size", &c.pooling_kernel_size);
  integer("patch_size", &c.patch_size);
  integer("position_embedding_size", &c.position_embedding_size);
  flag("use_clipped_linears", &c.use_clipped_linears);
  flag("standardize", &c.standardize);
  const JsonValue eps = vision.find("rms_norm_eps");
  if (given(eps)) c.rms_norm_eps = static_cast<float>(eps.number());
  const JsonValue activation = vision.find("hidden_activation");
  LLM_CHECK_MSG(!given(activation) || activation.text() == "gelu_pytorch_tanh",
                origin << ": vision_config.hidden_activation=\""
                       << activation.text()
                       << "\", а у нас GELU через тангенс");
  const JsonValue rope = vision.find("rope_parameters");
  if (given(rope)) {
    LLM_CHECK_MSG(rope.is_object(), origin << ": rope_parameters башни");
    for (std::size_t i = 0; i < rope.size(); ++i) {
      const std::string key = rope.key_at(i);
      LLM_CHECK_MSG(key == "rope_type" || key == "rope_theta",
                    origin << ": в rope_parameters башни поле \"" << key
                           << "\", которого мы не разбираем");
    }
    const JsonValue kind = rope.find("rope_type");
    LLM_CHECK_MSG(!given(kind) || kind.text() == "axial",
                  origin << ": rope_type башни \"" << kind.text()
                         << "\": читается только axial");
    const JsonValue theta = rope.find("rope_theta");
    if (given(theta)) c.rope_theta = static_cast<float>(theta.number());
  }
  LLM_CHECK_MSG(!truthy(vision.find("attention_bias")),
                origin << ": vision_config.attention_bias=true: свободных "
                          "членов у проекций башни у нас нет");
  const JsonValue dropout = vision.find("attention_dropout");
  LLM_CHECK_MSG(!given(dropout) || dropout.number() == 0.0,
                origin << ": vision_config.attention_dropout — приём обучения");
  static const char* const handled[] = {"model_type",
                                        "hidden_size",
                                        "intermediate_size",
                                        "num_hidden_layers",
                                        "num_attention_heads",
                                        "num_key_value_heads",
                                        "head_dim",
                                        "pooling_kernel_size",
                                        "patch_size",
                                        "position_embedding_size",
                                        "use_clipped_linears",
                                        "standardize",
                                        "rms_norm_eps",
                                        "hidden_activation",
                                        "rope_parameters",
                                        "attention_bias",
                                        "attention_dropout",
                                        "max_position_embeddings",
                                        "initializer_range"};
  for (std::size_t i = 0; i < vision.size(); ++i) {
    const std::string name = vision.key_at(i);
    bool known = is_harmless(name);
    for (const char* h : handled) known = known || name == h;
    LLM_CHECK_MSG(known, origin << ": в vision_config поле \"" << name
                                << "\", смысл которого нам неизвестен");
  }
  result->has_gemma4_vision = true;
}

// Описание звуковой башни: audio_config с полями Gemma4AudioConfig
// (configuration_gemma4.py, прочитан); пропущенные поля берут умолчания класса.
void parse_gemma4_audio(const JsonValue& audio, const std::string& origin,
                        HfConfig* result) {
  LLM_CHECK_MSG(audio.is_object(), origin << ": audio_config не объект");
  nn::Gemma4AudioConfig& c = result->gemma4_audio;
  c = nn::Gemma4AudioConfig();
  const auto integer = [&](const char* name, int64_t* target) {
    const JsonValue value = audio.find(name);
    if (given(value)) *target = value.integer();
  };
  const auto real = [&](const char* name, float* target) {
    const JsonValue value = audio.find(name);
    if (given(value)) *target = static_cast<float>(value.number());
  };
  integer("hidden_size", &c.hidden_size);
  integer("num_hidden_layers", &c.num_hidden_layers);
  integer("num_attention_heads", &c.num_attention_heads);
  integer("conv_kernel_size", &c.conv_kernel_size);
  integer("attention_chunk_size", &c.attention_chunk_size);
  integer("attention_context_left", &c.attention_context_left);
  integer("attention_context_right", &c.attention_context_right);
  integer("output_proj_dims", &c.output_proj_dims);
  real("residual_weight", &c.residual_weight);
  real("attention_logit_cap", &c.attention_logit_cap);
  real("attention_invalid_logits_value", &c.attention_invalid_logits_value);
  real("rms_norm_eps", &c.rms_norm_eps);
  real("gradient_clipping", &c.gradient_clipping);
  const JsonValue clipped = audio.find("use_clipped_linears");
  if (given(clipped)) c.use_clipped_linears = truthy(clipped);
  const JsonValue channels = audio.find("subsampling_conv_channels");
  if (given(channels)) {
    LLM_CHECK_MSG(channels.is_array() && channels.size() == 2,
                  origin << ": subsampling_conv_channels не список из двух");
    c.subsampling_conv_channels[0] = channels.at(0).integer();
    c.subsampling_conv_channels[1] = channels.at(1).integer();
  }
  const JsonValue activation = audio.find("hidden_act");
  LLM_CHECK_MSG(!given(activation) || activation.text() == "silu",
                origin << ": audio_config.hidden_act=\"" << activation.text()
                       << "\", а у нас SiLU");
  static const char* const handled[] = {"model_type",
                                        "hidden_size",
                                        "num_hidden_layers",
                                        "num_attention_heads",
                                        "hidden_act",
                                        "subsampling_conv_channels",
                                        "conv_kernel_size",
                                        "residual_weight",
                                        "attention_chunk_size",
                                        "attention_context_left",
                                        "attention_context_right",
                                        "attention_logit_cap",
                                        "attention_invalid_logits_value",
                                        "use_clipped_linears",
                                        "rms_norm_eps",
                                        "gradient_clipping",
                                        "output_proj_dims",
                                        "initializer_range"};
  for (std::size_t i = 0; i < audio.size(); ++i) {
    const std::string name = audio.key_at(i);
    bool known = is_harmless(name);
    for (const char* h : handled) known = known || name == h;
    LLM_CHECK_MSG(known, origin << ": в audio_config поле \"" << name
                                << "\", смысл которого нам неизвестен");
  }
  result->has_gemma4_audio = true;
}

// --- Gemma 4 (текст, плотные варианты) ---
//
// Источник — configuration_gemma4.py и modeling_gemma4.py (прочитаны);
// config.json настоящих выпусков у нас нет, набор полей и умолчания взяты из
// класса. Многомодальный файл (model_type "gemma4": text_config рядом с
// vision_config и audio_config) читается по текстовой части, веса башен
// остаются невостребованными. Разреженный вариант (enable_moe_block) читается;
// use_bidirectional_attention = "all" читается как режим энкодера.
HfConfig parse_gemma4(const JsonValue& file_root, const std::string& origin,
                      int64_t max_seq_len) {
  HfConfig result;
  nn::ModelConfig& model = result.model;
  JsonValue root = file_root;
  const JsonValue outer_type = file_root.find("model_type");
  const bool wrapper = outer_type.defined() && outer_type.is_string() &&
                       outer_type.text() == "gemma4";
  JsonValue outer_tied;
  if (wrapper) {
    root = file_root.find("text_config");
    LLM_CHECK_MSG(given(root) && root.is_object(),
                  origin << ": у gemma4 нет text_config");
    result.vision_wrapper = true;
    for (std::size_t i = 0; i < file_root.size(); ++i) {
      const std::string name = file_root.key_at(i);
      const bool known = name == "model_type" || name == "architectures" ||
                         name == "text_config" || name == "vision_config" ||
                         name == "audio_config" || name == "boi_token_id" ||
                         name == "eoi_token_id" || name == "image_token_id" ||
                         name == "video_token_id" || name == "boa_token_id" ||
                         name == "eoa_token_index" ||
                         name == "audio_token_id" ||
                         name == "initializer_range" ||
                         name == "tie_word_embeddings" || name == "use_cache" ||
                         name == "quantization_config" || is_harmless(name);
      LLM_CHECK_MSG(known, origin << ": рядом с text_config поле \"" << name
                                  << "\", которого мы не разбираем");
    }
    const JsonValue architectures = file_root.find("architectures");
    if (architectures.defined() && architectures.is_array() &&
        architectures.size() > 0) {
      result.architecture = architectures.at(0).text();
    }
    outer_tied = file_root.find("tie_word_embeddings");
    const auto token = [&](const char* name) {
      const JsonValue value = file_root.find(name);
      return given(value) ? value.integer() : static_cast<int64_t>(-1);
    };
    result.image_token_id = token("image_token_id");
    result.video_token_id = token("video_token_id");
    result.vision_start_token_id = token("boi_token_id");
    result.vision_end_token_id = token("eoi_token_id");
    result.audio_token_id = token("audio_token_id");
    result.audio_start_token_id = token("boa_token_id");
    result.audio_end_token_id = token("eoa_token_index");
    const JsonValue vision = file_root.find("vision_config");
    if (given(vision)) {
      parse_gemma4_vision(vision, origin, &result);
    }
    const JsonValue audio = file_root.find("audio_config");
    if (given(audio)) {
      parse_gemma4_audio(audio, origin, &result);
    }
  }

  std::vector<std::string> consumed;
  consumed.push_back("model_type");
  const auto take = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.find(name);
  };
  const auto integer_or = [&take](const char* name,
                                  int64_t fallback) -> int64_t {
    const JsonValue value = take(name);
    return given(value) ? value.integer() : fallback;
  };
  if (!wrapper) {
    // Файл gemma4_text сам несёт architectures (у многомодального оно на
    // внешнем уровне и прочитано выше).
    const JsonValue architectures = take("architectures");
    if (architectures.defined() && architectures.is_array() &&
        architectures.size() > 0) {
      result.architecture = architectures.at(0).text();
    }
  }
  const JsonValue inner_type = root.find("model_type");
  LLM_CHECK_MSG(!given(inner_type) || inner_type.text() == "gemma4_text",
                origin << ": model_type текста \"" << inner_type.text()
                       << "\", а ждали gemma4_text");

  model.vocab_size = integer_or("vocab_size", 262144);
  model.d_model = integer_or("hidden_size", 2304);
  model.n_layers = integer_or("num_hidden_layers", 30);
  model.n_heads = integer_or("num_attention_heads", 8);
  model.n_kv_heads = integer_or("num_key_value_heads", 4);
  model.attention_head_dim = integer_or("head_dim", 256);
  model.ffn_hidden = integer_or("intermediate_size", 9216);
  const JsonValue eps = take("rms_norm_eps");
  model.norm_eps = given(eps) ? static_cast<float>(eps.number()) : 1e-6f;

  const JsonValue activation = take("hidden_activation");
  LLM_CHECK_MSG(!given(activation) || activation.text() == "gelu_pytorch_tanh",
                origin << ": hidden_activation=\"" << activation.text()
                       << "\", а у нас GELU через тангенс");
  LLM_CHECK_MSG(!truthy(take("attention_bias")),
                origin << ": attention_bias=true: у Gemma 4 свободных членов у "
                          "проекций внимания нет");
  const JsonValue dropout = take("attention_dropout");
  LLM_CHECK_MSG(!given(dropout) || dropout.number() == 0.0,
                origin << ": attention_dropout — приём обучения, а не вывода");
  const bool moe = truthy(take("enable_moe_block"));
  // "vision": блоки изображения двунаправленны на слоях с окном. "all": весь
  // вход двунаправленный (режим энкодера,
  // ModelConfig::bidirectional_attention), окно пересчитывается ниже вместе с
  // чтением sliding_window.
  const JsonValue bidirectional = take("use_bidirectional_attention");
  LLM_CHECK_MSG(!given(bidirectional) || bidirectional.text() == "vision" ||
                    bidirectional.text() == "all",
                origin << ": use_bidirectional_attention=\""
                       << bidirectional.text()
                       << "\": читается только null, \"vision\" и \"all\"");
  model.vision_blocks_windowed =
      given(bidirectional) && bidirectional.text() == "vision";
  model.bidirectional_attention =
      given(bidirectional) && bidirectional.text() == "all";
  const JsonValue experts = take("num_experts");
  const JsonValue top_k = take("top_k_experts");
  const JsonValue expert_width = take("moe_intermediate_size");
  if (moe) {
    // Умолчаний у этих полей в классе нет (None), и без них слой не построить.
    LLM_CHECK_MSG(given(experts) && given(top_k) && given(expert_width),
                  origin << ": enable_moe_block без num_experts, "
                            "top_k_experts или moe_intermediate_size");
    model.moe_experts = experts.integer();
    model.moe_experts_per_token = top_k.integer();
    model.moe_hidden = expert_width.integer();
    model.moe_period = 1;
    model.moe_normalize_weights = true;
    model.moe_gemma4 = true;
  } else {
    LLM_CHECK_MSG(!given(experts) && !given(top_k) && !given(expert_width),
                  origin << ": поля экспертов без enable_moe_block");
  }
  take("initializer_range");
  take("use_cache");
  // pad_token_id задаёт строку таблицы по слоям на месте токенов башен; у нас
  // она одна — нулевая (умолчание класса), и иной id описывал бы другую
  // модель.
  const JsonValue pad = take("pad_token_id");
  LLM_CHECK_MSG(!given(pad) || pad.integer() == 0,
                origin << ": pad_token_id=" << pad.integer()
                       << ": строка таблицы по слоям на месте токенов башен у "
                          "нас всегда нулевая");
  const JsonValue bos = take("bos_token_id");
  if (bos.defined() && bos.is_number()) {
    result.bos_token_id = bos.integer();
  }
  const JsonValue eos = take("eos_token_id");
  if (eos.defined() && eos.is_number()) {
    result.eos_token_id = eos.integer();
  }
  take("max_position_embeddings");
  const JsonValue tied = take("tie_word_embeddings");
  result.tie_embeddings = given(tied)         ? truthy(tied)
                          : given(outer_tied) ? truthy(outer_tied)
                                              : true;
  model.tie_embeddings = result.tie_embeddings;

  // Устройство, общее для всего класса (Gemma4TextDecoderLayer).
  model.norm = nn::NormKind::kRmsNorm;
  model.zero_centered_norm = false;  // вес — множитель, а не (1 + вес)
  model.position = nn::PositionKind::kRope;
  model.ffn = nn::FfnKind::kGeGlu;
  model.post_norm = false;
  model.sandwich_norm = true;
  model.qk_norm = true;
  model.value_norm = true;
  model.scale_embeddings = true;
  model.query_pre_attn_scalar = 1.0f;  // scaling = 1.0
  model.z_loss_coef = 0.0f;
  model.layer_scalar = true;
  LLM_CHECK_MSG(max_seq_len > 0, "окно должно быть положительным");
  model.max_seq_len = max_seq_len;
  const JsonValue cap = take("final_logit_softcapping");
  model.final_logit_softcap =
      given(cap) ? static_cast<float>(cap.number()) : 0.0f;

  // Слои: у класса по умолчанию период шесть (5:1), и последний слой всегда
  // полный. Наша схема — «полный слой последний в группе», поэтому число слоёв
  // без списка обязано делиться на период, иначе принудительно полный
  // последний слой в неё не уложился бы.
  model.sliding_window = integer_or("sliding_window", 512);
  LLM_CHECK_MSG(model.sliding_window > 0,
                origin << ": sliding_window=" << model.sliding_window);
  if (model.bidirectional_attention) {
    // Gemma4TextConfig.__post_init__ (прочитан): при "all" класс заменяет
    // окно на sliding_window // 2 + 1, а create_bidirectional_sliding_window_
    // mask берёт его радиусом r: |q - k| <= r. Наше окно — число видимых
    // ключей позади, то есть r + 1 (см. ModelConfig::bidirectional_attention).
    model.sliding_window = model.sliding_window / 2 + 2;
  }
  const JsonValue types = take("layer_types");
  model.sliding_window_period =
      period_from_layer_types(types, model.n_layers, 6, origin);
  LLM_CHECK_MSG(given(types) || model.n_layers % 6 == 0,
                origin << ": без layer_types число слоёв " << model.n_layers
                       << " не делится на 6, и принудительно полный последний "
                          "слой не укладывается в нашу схему");
  if (given(types)) {
    LLM_CHECK_MSG(
        types.at(types.size() - 1).text() == "full_attention",
        origin << ": последний слой не полный: класс принудительно делает его "
                  "полным, и файл с иным описывал бы другую модель");
  }

  // Глобальные слои: голова global_head_dim, число голов ключей
  // num_global_key_value_heads (только при attention_k_eq_v, как в классе).
  model.global_head_dim = integer_or("global_head_dim", 512);
  model.attention_k_eq_v = truthy(take("attention_k_eq_v"));
  const JsonValue global_kv = take("num_global_key_value_heads");
  model.global_kv_heads =
      (model.attention_k_eq_v && given(global_kv)) ? global_kv.integer() : 0;
  // per_layer_config (HeterogeneousConfigMixin, прочитан): разреженный список
  // «номер слоя -> переопределения полей». Gemma 4 читает из него только
  // head_dim и num_key_value_heads слоя (Gemma4TextAttention), а поворот берёт
  // конфиг ВИДА слоя и отказывает, если у слоёв одного вида переопределения
  // разные. Поэтому понимаем ровно это: head_dim и num_key_value_heads,
  // одинаковые у всех слоёв одного вида. Заданный per_layer_config заменяет
  // собой global_head_dim и num_global_key_value_heads (класс не строит их
  // переопределения, если список есть).
  const JsonValue layer_overrides = take("per_layer_config");
  if (given(layer_overrides)) {
    LLM_CHECK_MSG(layer_overrides.is_object(),
                  origin << ": per_layer_config не объект");
    std::vector<int64_t> heads(static_cast<std::size_t>(model.n_layers),
                               model.attention_head_dim);
    std::vector<int64_t> kv(static_cast<std::size_t>(model.n_layers),
                            model.n_kv_heads);
    for (std::size_t i = 0; i < layer_overrides.size(); ++i) {
      const std::string key = layer_overrides.key_at(i);
      LLM_CHECK_MSG(
          !key.empty() &&
              key.find_first_not_of("0123456789") == std::string::npos,
          origin << ": per_layer_config: ключ \"" << key << "\" не номер слоя");
      const int64_t layer = std::stoll(key);
      LLM_CHECK_MSG(layer < model.n_layers,
                    origin << ": per_layer_config: слой " << layer << " вне 0.."
                           << model.n_layers);
      const JsonValue entry = layer_overrides.value_at(i);
      LLM_CHECK_MSG(entry.is_object(),
                    origin << ": per_layer_config[" << key << "] не объект");
      for (std::size_t f = 0; f < entry.size(); ++f) {
        const std::string field = entry.key_at(f);
        const JsonValue value = entry.value_at(f);
        if (field == "head_dim") {
          heads[static_cast<std::size_t>(layer)] = value.integer();
        } else if (field == "num_key_value_heads") {
          kv[static_cast<std::size_t>(layer)] = value.integer();
        } else {
          // skip: [] — «ничего не пропускать»; всё остальное Gemma 4 не
          // читает по слоям (MLP берёт глобальное значение).
          LLM_CHECK_MSG(
              field == "skip" && value.is_array() && value.size() == 0,
              origin << ": per_layer_config[" << key << "]." << field
                     << ": по слоям читаются только head_dim и "
                        "num_key_value_heads");
        }
      }
    }
    int64_t sliding_heads = 0, sliding_kv = 0, full_heads = 0, full_kv = 0;
    for (int64_t layer = 0; layer < model.n_layers; ++layer) {
      const std::size_t at = static_cast<std::size_t>(layer);
      int64_t& want_heads =
          model.layer_is_global(layer) ? full_heads : sliding_heads;
      int64_t& want_kv = model.layer_is_global(layer) ? full_kv : sliding_kv;
      if (want_heads == 0) {
        want_heads = heads[at];
        want_kv = kv[at];
      }
      LLM_CHECK_MSG(want_heads == heads[at] && want_kv == kv[at],
                    origin << ": per_layer_config: у слоёв одного вида "
                              "разные переопределения (слой "
                           << layer << "), а поворот берёт конфиг вида слоя");
    }
    if (sliding_heads != 0) {
      model.attention_head_dim = sliding_heads;
      model.n_kv_heads = sliding_kv;
    }
    if (sliding_heads == 0) {
      // Слоёв с окном нет: общие значения — значения полных слоёв.
      model.attention_head_dim = full_heads;
      model.n_kv_heads = full_kv;
    }
    // Значение, равное общему, — не переопределение (0 у нас значит «как у
    // остальных»): так список, записанный явно, читается в ту же
    // конфигурацию, что и поля global_head_dim при том же смысле.
    model.global_head_dim =
        full_heads == model.attention_head_dim ? 0 : full_heads;
    model.global_kv_heads = full_kv == model.n_kv_heads ? 0 : full_kv;
  }

  // Поворот по видам слоёв: окно — обычный (по умолчанию основание 1e4), полные
  // — «proportional» с долей поворачиваемых измерений (по умолчанию 0.25, 1e6).
  const JsonValue parameters = take("rope_parameters");
  double global_theta = 1000000.0;
  double local_theta = 10000.0;
  double fraction = 0.25;
  bool proportional = true;
  if (given(parameters)) {
    LLM_CHECK_MSG(parameters.is_object(),
                  origin << ": rope_parameters не объект");
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const std::string name = parameters.key_at(i);
      LLM_CHECK_MSG(name == "full_attention" || name == "sliding_attention",
                    origin << ": в rope_parameters вид слоёв \"" << name
                           << "\", которого мы не разбираем");
      const JsonValue entry = parameters.value_at(i);
      if (!given(entry)) {
        continue;
      }
      const bool full = name == "full_attention";
      for (std::size_t j = 0; j < entry.size(); ++j) {
        const std::string key = entry.key_at(j);
        LLM_CHECK_MSG(key == "rope_type" || key == "rope_theta" ||
                          (full && key == "partial_rotary_factor"),
                      origin << ": в rope_parameters." << name << " поле \""
                             << key << "\", которого мы не разбираем");
      }
      const JsonValue kind = entry.find("rope_type");
      if (given(kind)) {
        const std::string text = kind.text();
        LLM_CHECK_MSG(text == "default" || (full && text == "proportional"),
                      origin << ": rope_type=\"" << text << "\" у слоёв "
                             << name << ": такое растяжение не читается");
        if (full) {
          proportional = text == "proportional";
        }
      } else if (full) {
        // Без rope_type у полных слоёв остаётся умолчание класса.
        proportional = true;
      }
      const JsonValue theta = entry.find("rope_theta");
      if (given(theta)) {
        (full ? global_theta : local_theta) = theta.number();
      }
      const JsonValue part = entry.find("partial_rotary_factor");
      if (given(part)) {
        fraction = part.number();
        LLM_CHECK_MSG(proportional || fraction == 1.0,
                      origin << ": partial_rotary_factor без proportional");
      }
    }
  }
  model.rope_theta = static_cast<float>(global_theta);
  model.rope_local_theta = static_cast<float>(local_theta);
  model.rope_global_fraction =
      proportional ? static_cast<float>(fraction) : 0.0f;

  // Вход по слою: нулевой hidden_size_per_layer_input отключает его целиком.
  model.per_layer_dim = integer_or("hidden_size_per_layer_input", 256);
  model.per_layer_vocab = integer_or("vocab_size_per_layer_input", 262144);
  model.ple_residual = model.per_layer_dim > 0;
  if (!model.ple_residual) {
    model.per_layer_vocab = 0;
  }

  // Общий KV и вдвое более широкий FFN у слоёв, берущих чужие ключи.
  model.kv_shared_layers = integer_or("num_kv_shared_layers", 0);
  LLM_CHECK_MSG(
      model.kv_shared_layers >= 0 && model.kv_shared_layers < model.n_layers,
      origin << ": num_kv_shared_layers=" << model.kv_shared_layers);
  if (truthy(take("use_double_wide_mlp")) && model.kv_shared_layers > 0) {
    for (int64_t layer = 0; layer < model.n_layers; ++layer) {
      model.ffn_hidden_layers.push_back(layer >= model.n_layers -
                                                     model.kv_shared_layers
                                            ? 2 * model.ffn_hidden
                                            : model.ffn_hidden);
    }
  }

  parse_quantization(take("quantization_config"), origin, &result);
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    if (std::find(consumed.begin(), consumed.end(), name) != consumed.end()) {
      continue;
    }
    if (is_harmless(name)) {
      result.ignored.push_back(name);
      continue;
    }
    LLM_CHECK_MSG(false,
                  origin << ": в config.json поле \"" << name
                         << "\", смысл которого нам неизвестен. Пропустить "
                            "его молча нельзя: если оно меняет вычисление, "
                            "модель загрузится и будет выдавать связный мусор");
  }
  model.validate();
  if (result.has_gemma4_vision) {
    result.gemma4_vision.text_hidden = model.d_model;
    result.gemma4_vision.validate();
  }
  if (result.has_gemma4_audio) {
    result.gemma4_audio.text_hidden = model.d_model;
    result.gemma4_audio.validate();
  }
  return result;
}

}  // namespace

HfConfig parse_hf_config(const std::string& text, const std::string& origin,
                         int64_t max_seq_len) {
  const JsonDocument document = JsonDocument::parse(text);
  const JsonValue file_root = document.root();
  LLM_CHECK_MSG(file_root.is_object(), origin << ": config.json не объект");

  // Модели с изображениями (Qwen2-VL, Qwen2.5-VL, Qwen3-VL): читается только
  // текстовая часть. Её поля лежат либо в поле text_config (нынешняя выкладка
  // и Qwen3-VL), либо прямо на верхнем уровне рядом с vision_config (файлы
  // Qwen2-VL и Qwen2.5-VL прежней выкладки): Qwen2VLConfig при text_config
  // отсутствующем сам собирает его из плоских полей
  // (configuration_qwen2_vl.py:169-177). Дальше root — это описание ТЕКСТА.
  const JsonValue outer_type = file_root.find("model_type");
  const std::string outer_name =
      (outer_type.defined() && outer_type.is_string()) ? outer_type.text()
                                                       : std::string();
  if (outer_name == "gemma3n" || outer_name == "gemma3n_text") {
    return parse_gemma3n(file_root, origin, max_seq_len);
  }
  if (outer_name == "gemma4" || outer_name == "gemma4_text") {
    return parse_gemma4(file_root, origin, max_seq_len);
  }
  if (outer_name == "t5gemma") {
    return parse_t5gemma(file_root, origin, max_seq_len);
  }
  if (outer_name == "t5gemma2") {
    return parse_t5gemma2(file_root, origin, max_seq_len);
  }
  const bool vl = outer_name == "qwen2_vl" || outer_name == "qwen2_5_vl" ||
                  outer_name == "qwen3_vl" || outer_name == "qwen3_vl_moe";
  // Qwen3-VL-MoE (configuration_qwen3_vl_moe.py, прочитан): та же башня и тот
  // же M-RoPE с перемежением, что у Qwen3-VL, а текст — Qwen3-MoE без общего
  // эксперта и с нормировкой весов роутера всегда.
  const bool q3_vl_family =
      outer_name == "qwen3_vl" || outer_name == "qwen3_vl_moe";
  // Многомодальная Gemma 3: текст — в text_config (Gemma3TextConfig), рядом
  // SigLIP и проектор. Умолчания полей текста — класса, а не нули: в
  // config.json настоящих выпусков перечислено лишь то, что отличается от них.
  const bool shield = outer_name == "shieldgemma2";
  const bool g3 = outer_name == "gemma3" || shield;
  // Gemma3TextConfig (configuration_gemma3.py, прочитан): умолчания полей.
  const JsonDocument g3_defaults = JsonDocument::parse(
      "{\"vocab_size\":262208,\"hidden_size\":2304,\"intermediate_size\":9216,"
      "\"num_hidden_layers\":26,\"num_attention_heads\":8,"
      "\"num_key_value_heads\":4,\"head_dim\":256,"
      "\"hidden_activation\":\"gelu_pytorch_tanh\","
      "\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-6,"
      "\"query_pre_attn_scalar\":256,\"sliding_window\":4096,"
      "\"tie_word_embeddings\":true,\"attention_bias\":false,"
      "\"bos_token_id\":2,\"eos_token_id\":1,\"pad_token_id\":0}");
  // DeepSeek-VL: текст — Llama, text_config с умолчаниями LlamaConfig
  // (configuration_llama.py, прочитан); рядом SigLIP, у гибридной ещё SAM.
  const bool dsvl =
      outer_name == "deepseek_vl" || outer_name == "deepseek_vl_hybrid";
  const JsonDocument llama_defaults = JsonDocument::parse(
      "{\"vocab_size\":32000,\"hidden_size\":4096,"
      "\"intermediate_size\":11008,\"num_hidden_layers\":32,"
      "\"num_attention_heads\":32,\"hidden_act\":\"silu\","
      "\"max_position_embeddings\":2048,\"rms_norm_eps\":1e-6,"
      "\"bos_token_id\":1,\"eos_token_id\":2,"
      "\"attention_bias\":false}");
  // PaliGemma: текст — Gemma или Gemma 2 (text_config.model_type, умолчание
  // gemma), рядом SigLIP. Умолчания подконфигов — классов плюс
  // sub_configs_defaults из configuration_paligemma.py (прочитан): 2048,
  // 18 слоёв, FFN 16384, 8 голов, 1 голова ключей, словарь 257152. Как у них
  // эти значения сливаются с классовыми, мы не читали — берём классовые,
  // поверх них эти.
  const bool pg = outer_name == "paligemma";
  if (pg) {
    const JsonValue peek = file_root.find("text_config");
    const JsonValue peek_type =
        peek.is_object() ? peek.find("model_type") : JsonValue();
    const std::string text_type =
        given(peek_type) ? peek_type.text() : std::string("gemma");
    LLM_CHECK_MSG(text_type == "gemma" || text_type == "gemma2",
                  origin << ": текст PaliGemma — " << text_type
                         << ", а читаем gemma и gemma2");
  }
  const JsonDocument pg_defaults = JsonDocument::parse(
      "{\"vocab_size\":257152,\"hidden_size\":2048,"
      "\"intermediate_size\":16384,\"num_hidden_layers\":18,"
      "\"num_attention_heads\":8,\"num_key_value_heads\":1,"
      "\"head_dim\":256,\"max_position_embeddings\":8192,"
      "\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":true,"
      "\"attention_bias\":false}");
  JsonValue root = file_root;
  bool nested_text = false;
  if (pg) {
    root = file_root.find("text_config");
    LLM_CHECK_MSG(given(root) && root.is_object(),
                  origin << ": у paligemma нет text_config");
    nested_text = true;
    for (std::size_t i = 0; i < file_root.size(); ++i) {
      const std::string name = file_root.key_at(i);
      const bool known = name == "model_type" || name == "architectures" ||
                         name == "text_config" || name == "vision_config" ||
                         name == "image_token_index" ||
                         name == "image_token_id" || name == "vocab_size" ||
                         name == "projection_dim" || name == "hidden_size" ||
                         name == "tie_word_embeddings" ||
                         name == "quantization_config" ||
                         name == "initializer_range" || is_harmless(name);
      LLM_CHECK_MSG(known, origin << ": рядом с text_config поле \"" << name
                                  << "\", которого мы не разбираем");
    }
  }
  if (dsvl) {
    root = file_root.find("text_config");
    LLM_CHECK_MSG(given(root) && root.is_object(),
                  origin << ": у " << outer_name << " нет text_config");
    nested_text = true;
    for (std::size_t i = 0; i < file_root.size(); ++i) {
      const std::string name = file_root.key_at(i);
      const bool known =
          name == "model_type" || name == "architectures" ||
          name == "text_config" || name == "vision_config" ||
          name == "high_res_vision_config" || name == "image_token_id" ||
          name == "tie_word_embeddings" || name == "quantization_config" ||
          name == "initializer_range" || is_harmless(name);
      LLM_CHECK_MSG(known, origin << ": рядом с text_config поле \"" << name
                                  << "\", которого мы не разбираем");
    }
  }
  if (g3) {
    root = file_root.find("text_config");
    LLM_CHECK_MSG(
        given(root) && root.is_object(),
        origin << ": это описание многомодальной Gemma 3, а в нём нет "
                  "text_config; у текстового выпуска (1B) "
                  "model_type=\"gemma3_text\"");
    nested_text = true;
    for (std::size_t i = 0; i < file_root.size(); ++i) {
      const std::string name = file_root.key_at(i);
      const bool known =
          name == "model_type" || name == "architectures" ||
          name == "text_config" || name == "vision_config" ||
          name == "mm_tokens_per_image" || name == "boi_token_index" ||
          name == "eoi_token_index" || name == "image_token_index" ||
          name == "boi_token_id" || name == "eoi_token_id" ||
          name == "image_token_id" || name == "initializer_range" ||
          name == "tie_word_embeddings" || name == "quantization_config" ||
          (shield && (name == "yes_token_index" || name == "no_token_index")) ||
          is_harmless(name);
      LLM_CHECK_MSG(known, origin << ": рядом с text_config поле \"" << name
                                  << "\", которого мы не разбираем");
    }
  }
  if (vl && given(file_root.find("text_config"))) {
    root = file_root.find("text_config");
    LLM_CHECK_MSG(root.is_object(), origin << ": text_config не объект");
    nested_text = true;
    // Рядом с text_config допустимо только известное: незнакомое поле верхнего
    // уровня могло бы менять вычисление, и пропустить его молча нельзя.
    for (std::size_t i = 0; i < file_root.size(); ++i) {
      const std::string name = file_root.key_at(i);
      const bool known =
          name == "model_type" || name == "architectures" ||
          name == "text_config" || name == "vision_config" ||
          name == "image_token_id" || name == "video_token_id" ||
          name == "vision_start_token_id" || name == "vision_end_token_id" ||
          name == "vision_token_id" || name == "tie_word_embeddings" ||
          name == "quantization_config" || is_harmless(name);
      LLM_CHECK_MSG(known, origin << ": рядом с text_config поле \"" << name
                                  << "\", которого мы не разбираем");
    }
  }

  HfConfig result;
  result.vision_wrapper = vl || g3 || dsvl || pg;
  if (pg) {
    // SiglipVisionConfig с умолчаниями PaliGemma (sub_configs_defaults): 1152,
    // 4096, патч 14, кадр 224, 27 слоёв, 16 голов; проектор — один Linear
    // (hidden башни -> projection_dim) над каждым патчем.
    nn::SiglipConfig& s = result.siglip;
    s.hidden_size = 1152;
    s.intermediate_size = 4096;
    s.patch_size = 14;
    s.image_size = 224;
    s.num_layers = 27;
    s.num_heads = 16;
    s.linear_projector = true;
    const JsonValue vision = file_root.find("vision_config");
    if (given(vision)) parse_siglip_json(vision, origin, &s, &result.ignored);
    const JsonValue token = file_root.find("image_token_index");
    const JsonValue token_id = file_root.find("image_token_id");
    result.image_token_id =
        given(token) ? token.integer()
                     : (given(token_id) ? token_id.integer() : 256000);
    const JsonValue projection = file_root.find("projection_dim");
    s.text_hidden = given(projection) ? projection.integer() : 2048;
    s.mm_tokens_per_image = s.patches();
    const int64_t text_width =
        root.find("hidden_size").defined()
            ? root.find("hidden_size").integer()
            : pg_defaults.root().find("hidden_size").integer();
    LLM_CHECK_MSG(s.text_hidden == text_width,
                  origin << ": projection_dim " << s.text_hidden
                         << " не равен ширине текста " << text_width
                         << ": признаки изображения не легли бы на токены");
    s.validate();
    result.has_siglip = true;
  }
  if (dsvl) {
    nn::DeepseekVlConfig& d = result.deepseek_vl;
    d.hybrid = outer_name == "deepseek_vl_hybrid";
    const JsonValue token = file_root.find("image_token_id");
    result.image_token_id = given(token) ? token.integer() : 100015;
    const JsonValue vision = file_root.find("vision_config");
    LLM_CHECK_MSG(given(vision),
                  origin << ": у " << outer_name << " нет vision_config");
    parse_siglip_json(vision, origin, &d.siglip, &result.ignored);
    // Пулинга нет: токенов столько же, сколько патчей; нормировка — CLIP
    // (image_processing_deepseek_vl.py).
    d.siglip.mm_tokens_per_image = d.siglip.patches();
    d.siglip.image_mean = {0.48145466f, 0.4578275f, 0.40821073f};
    d.siglip.image_std = {0.26862954f, 0.26130258f, 0.27577711f};
    d.siglip.text_hidden =
        root.find("hidden_size").defined()
            ? root.find("hidden_size").integer()
            : llama_defaults.root().find("hidden_size").integer();
    if (d.hybrid) {
      const JsonValue high = file_root.find("high_res_vision_config");
      // SamVisionConfig (configuration_sam.py, прочитан): умолчания класса.
      if (given(high)) {
        LLM_CHECK_MSG(high.is_object(),
                      origin << ": high_res_vision_config не объект");
        nn::SamConfig& s = d.sam;
        bool mlp_dim_given = false;
        double mlp_ratio = 4.0;
        for (std::size_t i = 0; i < high.size(); ++i) {
          const std::string name = high.key_at(i);
          const JsonValue value = high.value_at(i);
          if (name == "hidden_size")
            s.hidden_size = value.integer();
          else if (name == "output_channels")
            s.output_channels = value.integer();
          else if (name == "num_hidden_layers")
            s.num_layers = value.integer();
          else if (name == "num_attention_heads")
            s.num_heads = value.integer();
          else if (name == "num_channels")
            s.channels = value.integer();
          else if (name == "image_size")
            s.image_size = value.integer();
          else if (name == "patch_size")
            s.patch_size = value.integer();
          else if (name == "layer_norm_eps")
            s.layer_norm_eps = static_cast<float>(value.number());
          else if (name == "window_size")
            s.window_size = value.integer();
          else if (name == "mlp_ratio")
            mlp_ratio = value.number();
          else if (name == "mlp_dim") {
            if (given(value)) {
              s.mlp_dim = value.integer();
              mlp_dim_given = true;
            }
          } else if (name == "global_attn_indexes") {
            s.global_blocks.clear();
            for (std::size_t k = 0; k < value.size(); ++k)
              s.global_blocks.push_back(value.at(k).integer());
          } else if (name == "hidden_act") {
            LLM_CHECK_MSG(value.text() == "gelu",
                          origin << ": high_res_vision_config.hidden_act \""
                                 << value.text() << "\" мы не считаем");
          } else if ((name == "use_rel_pos" || name == "use_abs_pos" ||
                      name == "qkv_bias") &&
                     value.is_bool()) {
            // Без позиций и без смещения qkv это другая SAM.
            LLM_CHECK_MSG(value.boolean(), origin << ": high_res_vision_config."
                                                  << name
                                                  << " = false мы не считаем");
          } else {
            result.ignored.push_back("high_res_vision_config." + name);
          }
        }
        if (!mlp_dim_given) {
          s.mlp_dim = static_cast<int64_t>(static_cast<double>(s.hidden_size) *
                                           mlp_ratio);
        }
      }
    }
    d.validate();
    result.has_deepseek_vl = true;
  }
  if (g3) {
    // Служебные токены лежат под прежними (…_index) или новыми (…_id) именами.
    const auto token = [&](const char* index_name, const char* id_name,
                           int64_t fallback) {
      const JsonValue a = file_root.find(index_name);
      const JsonValue b = file_root.find(id_name);
      return given(a) ? a.integer() : (given(b) ? b.integer() : fallback);
    };
    result.image_token_id =
        token("image_token_index", "image_token_id", 262144);
    result.vision_start_token_id =
        token("boi_token_index", "boi_token_id", 255999);
    result.vision_end_token_id =
        token("eoi_token_index", "eoi_token_id", 256000);
    const JsonValue vision = file_root.find("vision_config");
    nn::SiglipConfig& s = result.siglip;
    // SiglipVisionConfig (configuration_siglip.py, прочитан): умолчания класса.
    if (given(vision)) {
      parse_siglip_json(vision, origin, &s, &result.ignored);
    }
    const JsonValue tokens = file_root.find("mm_tokens_per_image");
    if (given(tokens)) {
      s.mm_tokens_per_image = tokens.integer();
    }
    s.text_hidden = root.find("hidden_size").defined()
                        ? root.find("hidden_size").integer()
                        : g3_defaults.root().find("hidden_size").integer();
    s.validate();
    result.has_siglip = given(vision);
    if (shield) {
      result.shieldgemma2 = true;
      const JsonValue yes = file_root.find("yes_token_index");
      const JsonValue no = file_root.find("no_token_index");
      if (given(yes)) result.yes_token_index = yes.integer();
      if (given(no)) result.no_token_index = no.integer();
      LLM_CHECK_MSG(result.yes_token_index >= 0 && result.no_token_index >= 0 &&
                        result.yes_token_index != result.no_token_index,
                    origin << ": yes_token_index и no_token_index обязаны быть "
                              "разными неотрицательными номерами");
    }
  }
  if (vl) {
    const char* const token_fields[4] = {"image_token_id", "video_token_id",
                                         "vision_start_token_id",
                                         "vision_end_token_id"};
    int64_t* const token_targets[4] = {
        &result.image_token_id, &result.video_token_id,
        &result.vision_start_token_id, &result.vision_end_token_id};
    for (int i = 0; i < 4; ++i) {
      const JsonValue value = file_root.find(token_fields[i]);
      if (given(value)) {
        *token_targets[i] = value.integer();
      }
    }
  }
  const bool vision_q3 =
      outer_name == "qwen3_vl" || outer_name == "qwen3_vl_moe";
  // У Qwen2.5-VL и Qwen3-VL hidden_size в vision_config — ширина БАШНИ, а
  // ширина языковой модели — out_hidden_size.
  const bool vision_25 = outer_name == "qwen2_5_vl" || vision_q3;
  const JsonValue vision_json = (outer_name == "qwen2_vl" || vision_25)
                                    ? file_root.find("vision_config")
                                    : JsonValue();
  if (given(vision_json)) {
    LLM_CHECK_MSG(vision_json.is_object(),
                  origin << ": vision_config не объект");
    nn::VisionConfig& v = result.vision;
    if (vision_q3) {
      // Qwen3VLVisionConfig (configuration_qwen3_vl.py): свои умолчания.
      v.family = nn::VisionFamily::kQwen3Vl;
      v.activation = nn::VisionActivation::kGeluTanh;
      v.depth = 27;
      v.embed_dim = 1152;
      v.hidden_size = 3584;
      v.intermediate_size = 4304;
      v.patch_size = 16;
    } else if (vision_25) {
      // Qwen2_5_VLVisionConfig (configuration_qwen2_5_vl.py): у башни свои
      // умолчания, и ширина башни зовётся hidden_size, а ширина языковой модели
      // — out_hidden_size.
      v.family = nn::VisionFamily::kQwen25Vl;
      v.activation = nn::VisionActivation::kSilu;
      v.embed_dim = 3584;
      v.hidden_size = 3584;
    }
    // Имена полей — Qwen2VLVisionConfig (configuration_qwen2_vl.py:33-44);
    // in_chans и spatial_patch_size — прежние названия in_channels и
    // patch_size в файлах Qwen2-VL, лежащих рядом с новыми.
    for (std::size_t i = 0; i < vision_json.size(); ++i) {
      const std::string name = vision_json.key_at(i);
      const JsonValue value = vision_json.value_at(i);
      if (name == "depth")
        v.depth = value.integer();
      else if (name == "embed_dim")
        v.embed_dim = value.integer();
      else if (name == "hidden_size") {
        // Qwen2-VL: ширина языковой модели; Qwen2.5-VL: ширина башни.
        (vision_25 ? v.embed_dim : v.hidden_size) = value.integer();
      } else if (name == "out_hidden_size" && vision_25)
        v.hidden_size = value.integer();
      else if (name == "intermediate_size" && vision_25)
        v.intermediate_size = value.integer();
      else if (name == "num_position_embeddings" && vision_q3)
        v.num_position_embeddings = value.integer();
      else if (name == "deepstack_visual_indexes" && vision_q3) {
        v.deepstack_indexes.clear();
        for (std::size_t k = 0; k < value.size(); ++k) {
          v.deepstack_indexes.push_back(value.at(k).integer());
        }
      } else if (name == "window_size" && vision_25 && !vision_q3)
        v.window_size = value.integer();
      else if (name == "fullatt_block_indexes" && vision_25 && !vision_q3) {
        v.fullatt_blocks.clear();
        for (std::size_t k = 0; k < value.size(); ++k) {
          v.fullatt_blocks.push_back(value.at(k).integer());
        }
      } else if (name == "num_heads")
        v.num_heads = value.integer();
      else if (name == "mlp_ratio")
        v.mlp_ratio = value.integer();
      else if (name == "in_channels" || name == "in_chans")
        v.in_channels = value.integer();
      else if (name == "patch_size" || name == "spatial_patch_size")
        v.patch_size = value.integer();
      else if (name == "spatial_merge_size")
        v.spatial_merge_size = value.integer();
      else if (name == "temporal_patch_size")
        v.temporal_patch_size = value.integer();
      else if (name == "hidden_act") {
        const std::string act = value.text();
        if (act == "quick_gelu")
          v.activation = nn::VisionActivation::kQuickGelu;
        else if (act == "gelu")
          v.activation = nn::VisionActivation::kGelu;
        else if (act == "gelu_pytorch_tanh" || act == "gelu_new")
          v.activation = nn::VisionActivation::kGeluTanh;
        else if (act == "silu")
          v.activation = nn::VisionActivation::kSilu;
        else
          LLM_CHECK_MSG(false, origin << ": vision_config.hidden_act \"" << act
                                      << "\" мы не считаем");
      } else if (name == "rope_parameters" && value.is_object()) {
        const JsonValue theta = value.find("rope_theta");
        if (given(theta)) v.rope_theta = theta.number();
      } else {
        // model_type, initializer_range, dtype и прочее, что на вычисление не
        // влияет.
        result.ignored.push_back("vision_config." + name);
      }
    }
    v.validate();
    result.has_vision = true;
  }
  nn::ModelConfig& model = result.model;

  // Прочитанные поля собираются по ходу, а не выписаны списком в конце:
  // список пришлось бы держать в согласии с чтением вручную, и расхождение
  // прошло бы молча. Имя попадает сюда и тогда, когда поля в файле нет: это
  // отметка «этому семейству такое поле известно».
  std::vector<std::string> consumed;
  // У многомодальной Gemma 3 отсутствующее поле текста берётся из умолчаний
  // Gemma3TextConfig.
  const auto take = [&root, &consumed, g3, dsvl, pg, &g3_defaults,
                     &llama_defaults,
                     &pg_defaults](const char* name) -> JsonValue {
    consumed.push_back(name);
    const JsonValue found = root.find(name);
    if (g3 && !found.defined()) {
      return g3_defaults.root().find(name);
    }
    if (dsvl && !found.defined()) {
      return llama_defaults.root().find(name);
    }
    if (pg && !found.defined()) {
      return pg_defaults.root().find(name);
    }
    return found;
  };
  // Для обязательных полей — field, а не find: отсутствие обязано называть
  // имя. «Обращение к неопределённому значению» вместо «нет поля
  // hidden_size» отличается ровно тем, что по второму видно, что делать.
  const auto require = [&root, &consumed, g3, dsvl, pg, &g3_defaults,
                        &llama_defaults,
                        &pg_defaults](const char* name) -> JsonValue {
    consumed.push_back(name);
    if (g3 && !root.find(name).defined()) {
      return g3_defaults.root().field(name);
    }
    if (dsvl && !root.find(name).defined()) {
      return llama_defaults.root().field(name);
    }
    if (pg && !root.find(name).defined()) {
      return pg_defaults.root().field(name);
    }
    return root.field(name);
  };

  // --- семейство ---

  const JsonValue type_field = take("model_type");
  // У text_config Gemma 3 model_type может отсутствовать: тип по умолчанию у
  // подконфига — gemma3_text.
  const std::string model_type =
      vl ? outer_name
         : (g3 ? (root.find("model_type").defined()
                      ? root.find("model_type").text()
                      : std::string("gemma3_text"))
               : (dsvl ? (root.find("model_type").defined()
                              ? root.find("model_type").text()
                              : std::string("llama"))
                       : (pg ? (root.find("model_type").defined()
                                    ? root.find("model_type").text()
                                    : std::string("gemma"))
                             : (type_field.defined() ? type_field.text()
                                                     : std::string()))));

  LLM_CHECK_MSG(
      model_type != "qwen3_5",
      origin << ": это описание многомодальной модели. Текстовая часть лежит "
                "в поле text_config, а рядом с ней зрительная башня, которой "
                "у нас нет вовсе; веса текстовой части названы с приставкой "
                "model.language_model. (visual и language_model внутри "
                "Qwen3_5Model, modeling_qwen3_5.py:1383), и этим импортом их "
                "не прочитать. Нужен текстовый выпуск модели, у него "
                "model_type=\"qwen3_5_text\"");

  LLM_CHECK_MSG(
      model_type != "qwen3_5_moe",
      origin << ": это описание многомодальной модели с разреженным FFN. "
                "Текстовая часть лежит в поле text_config, и её model_type — "
                "\"qwen3_5_moe_text\"; рядом с ней зрительная башня, которой "
                "у нас нет вовсе");

  LLM_CHECK_MSG(
      model_type != "gemma3",
      origin << ": это описание многомодальной Gemma 3. Текстовая часть лежит "
                "в поле text_config, а рядом с ней зрительная башня "
                "(SigLIP), которой у нас нет; у текстового выпуска (например, "
                "1B) model_type=\"gemma3_text\"");

  if (model_type == "deepseek_v2" || model_type == "deepseek_v3" ||
      model_type == "deepseek_v32") {
    return parse_deepseek(root, origin, max_seq_len,
                          model_type != "deepseek_v2",
                          model_type == "deepseek_v32");
  }

  if (model_type == "recurrent_gemma") {
    return parse_recurrent_gemma(root, origin, max_seq_len);
  }

  Family family = Family::kLlama;
  // Разреженный ли FFN. Признак отдельный; разбор у объявления Family.
  bool moe = false;
  // Qwen3-Next: вычисление Qwen3.5 (гибрид линейного и полного внимания с
  // вентилем), но поля описания у класса другие: как у Qwen2-MoE (шаг
  // разреженных слоёв, норма весов роутера, список плотных слоёв), и
  // проекции линейного слоя в файле слиты. Сравнение двух modeling-файлов
  // показало, что классы внимания, нормировок и дельта-правила совпадают
  // построчно.
  bool next = false;
  if (model_type == "llama") {
    family = Family::kLlama;
  } else if (model_type == "qwen2") {
    // Qwen2.5 — это те же классы: отдельного model_type у неё нет, и каталога
    // qwen2_5 в transformers нет вовсе для текстовой модели.
    family = Family::kQwen2;
  } else if (model_type == "qwen3") {
    family = Family::kQwen3;
  } else if (model_type == "qwen3_next") {
    family = Family::kQwen35;
    moe = true;
    next = true;
  } else if (model_type == "qwen3_5_text") {
    family = Family::kQwen35;
  } else if (model_type == "qwen2_moe") {
    family = Family::kQwen2;
    moe = true;
  } else if (model_type == "qwen3_moe") {
    family = Family::kQwen3;
    moe = true;
  } else if (model_type == "qwen3_5_moe_text") {
    family = Family::kQwen35;
    moe = true;
  } else if (model_type == "qwen2_vl" || model_type == "qwen2_5_vl") {
    // Текст Qwen2-VL и Qwen2.5-VL — те же классы, что у Qwen2
    // (Qwen2VLTextConfig: свободные члены у проекций, окно по
    // max_window_layers).
    family = Family::kQwen2;
  } else if (model_type == "qwen3_vl") {
    family = Family::kQwen3;
  } else if (model_type == "qwen3_vl_moe") {
    family = Family::kQwen3;
    moe = true;
  } else if (model_type == "gemma") {
    family = Family::kGemma;
  } else if (model_type == "gemma2" || model_type == "vaultgemma") {
    // VaultGemma — Gemma 2 без нормировок после подслоёв (класс и умолчания
    // те же, разница только в блоке: modeling_vaultgemma.py, прочитан).
    family = Family::kGemma2;
  } else if (model_type == "gemma3_text") {
    family = Family::kGemma3;
  } else {
    LLM_CHECK_MSG(
        false,
        origin
            << ": model_type=\"" << model_type
            << "\", а прочитать мы умеем \"llama\", \"qwen2\" "
               "(это же и Qwen2.5), \"qwen3\", "
               "\"qwen3_5_text\" и разреженные \"qwen2_moe\", "
               "\"qwen3_moe\", \"qwen3_5_moe_text\", \"qwen3_next\", а также "
               "\"gemma\", \"gemma2\" и \"gemma3_text\", а также "
               "\"deepseek_v2\" и \"deepseek_v3\". "
               "Другие семейства отличаются не только именами "
               "весов, и принять их по имени значило бы "
               "собрать не ту модель");
  }

  const JsonValue architectures =
      nested_text ? file_root.find("architectures") : take("architectures");
  if (architectures.defined() && architectures.is_array() &&
      architectures.size() > 0) {
    result.architecture = architectures.at(0).text();
  }
  if (vl) {
    // Поля изображений на верхнем уровне плоской выкладки: к тексту они не
    // относятся, и записываются как пропущенные.
    const char* const vision_fields[] = {
        "vision_config",         "image_token_id",      "video_token_id",
        "vision_start_token_id", "vision_end_token_id", "vision_token_id"};
    for (std::size_t i = 0;
         i < sizeof(vision_fields) / sizeof(vision_fields[0]); ++i) {
      consumed.push_back(vision_fields[i]);
      if (given(root.find(vision_fields[i]))) {
        result.ignored.push_back(vision_fields[i]);
      }
    }
  }

  // --- общая форма ---

  model.vocab_size = require("vocab_size").integer();
  model.d_model = require("hidden_size").integer();
  model.n_layers = require("num_hidden_layers").integer();
  model.n_heads = require("num_attention_heads").integer();
  const JsonValue kv_heads = take("num_key_value_heads");
  model.n_kv_heads = given(kv_heads) ? kv_heads.integer() : model.n_heads;
  // У Qwen3.5-MoE поля intermediate_size нет вовсе: плотных слоёв там не
  // бывает, разреженный каждый (modeling_qwen3_5_moe.py:1046), и ширине
  // плотного FFN в их описании просто нет места. Заполняется она ниже,
  // шириной эксперта; здесь поле не отмечается прочитанным намеренно — если
  // оно в файле есть, общая проверка в конце его отвергнет, и это правильно:
  // в описании этого семейства его быть не может.
  if (next) {
    // Ширина плотного FFN нужна слоям вне шага разреженных; умолчание класса
    // (configuration_qwen3_next.py) — 5632.
    const JsonValue dense_width = take("intermediate_size");
    model.ffn_hidden = given(dense_width) ? dense_width.integer() : 5632;
  } else if (!(family == Family::kQwen35 && moe)) {
    model.ffn_hidden = require("intermediate_size").integer();
  }
  model.norm_eps = static_cast<float>(require("rms_norm_eps").number());

  const JsonValue tied = take("tie_word_embeddings");
  // У Gemma связанные эмбеддинги — значение по умолчанию их класса
  // (configuration_gemma.py, tie_word_embeddings: bool = True), и в файле поле
  // часто опущено; у Llama и Qwen по умолчанию нет. Отсутствие поля поэтому
  // значит разное, и «нет — значит ложь» для Gemma дало бы голову, которой в
  // файле весов нет.
  const bool gemma = family == Family::kGemma || family == Family::kGemma2 ||
                     family == Family::kGemma3;
  // У моделей с изображениями поле бывает и снаружи text_config (там его ищет
  // нынешний transformers), и внутри (прежние сохранения): связаны, если так
  // сказано хотя бы в одном из мест (configuration_qwen2_vl.py:184-188).
  const JsonValue outer_tied =
      nested_text ? file_root.find("tie_word_embeddings") : JsonValue();
  result.tie_embeddings = given(tied) ? truthy(tied) : gemma;
  if (given(outer_tied) && truthy(outer_tied)) {
    result.tie_embeddings = true;
  }
  if (dsvl || pg) {
    // Связь решает поле ВНЕШНЕГО класса (DeepseekVLConfig и PaliGemmaConfig:
    // tie_word_embeddings = True по умолчанию), а не text_config.
    result.tie_embeddings = given(outer_tied) ? truthy(outer_tied) : true;
  }
  model.tie_embeddings = result.tie_embeddings;

  // Модули MTP у Qwen3.5: их число задаёт поле mtp_num_hidden_layers, а в
  // transformers его нет вовсе (оба класса пропускают ключи mtp.* при загрузке:
  // modeling_qwen3_5.py:998, 1739). Поле и умолчание — по vLLM
  // (qwen3_5_mtp.py: getattr(config, "mtp_num_hidden_layers", 1)); сами файлы
  // Qwen3.5 мы не видели. Без поля считается один модуль, и есть ли он в файле
  // на самом деле, выясняет чтение весов по тензорам. Включаются модули не
  // здесь, а по просьбе — request_mtp.
  // Двойное чанковое внимание (Qwen2.5-1M и 1M-выпуски Qwen3): поле
  // dual_chunk_attention_config, которое transformers не читает вовсе
  // (modeling_qwen2.py DCA не содержит); семантика — по vLLM v0.10.0
  // (dual_chunk_flash_attn.py, DualChunkRotaryEmbedding: chunk_size и
  // local_size с умолчаниями 8192 и 1024). Поле принимается только у семейств,
  // где оно бывает: у остальных оно остаётся непрочитанным и отвергается как
  // незнакомое, чтобы файл не прошёл молча с другим вниманием.
  if (family == Family::kQwen2 || family == Family::kQwen3) {
    const JsonValue dual = take("dual_chunk_attention_config");
    if (given(dual)) {
      LLM_CHECK_MSG(dual.is_object(),
                    origin << ": dual_chunk_attention_config не объект");
      for (std::size_t i = 0; i < dual.size(); ++i) {
        const std::string name = dual.key_at(i);
        LLM_CHECK_MSG(name == "chunk_size" || name == "local_size" ||
                          name == "original_max_position_embeddings" ||
                          name == "sparse_attention_config" ||
                          name == "sparse_attention_enabled" ||
                          name == "sparse_attention_threshold" ||
                          name == "sparse_attention_last_q",
                      origin << ": в dual_chunk_attention_config поле \""
                             << name << "\", которого мы не разбираем");
      }
      const JsonValue chunk = dual.find("chunk_size");
      const JsonValue local = dual.find("local_size");
      model.dca_chunk_size = given(chunk) ? chunk.integer() : 8192;
      model.dca_local_size = given(local) ? local.integer() : 1024;
      LLM_CHECK_MSG(model.dca_chunk_size > 0,
                    origin << ": chunk_size=" << model.dca_chunk_size
                           << " в dual_chunk_attention_config");
      // Множитель по логарифму длины (original_max_position_embeddings > 0)
      // у vLLM применяется и к ключам при записи в кэш, и к масштабу оценок, и
      // к запросам при генерации по-разному; воспроизвести его, не имея их
      // отчёта, нельзя, и файл с ним отвергается.
      const JsonValue original = dual.find("original_max_position_embeddings");
      LLM_CHECK_MSG(
          !given(original) || original.integer() == 0,
          origin << ": original_max_position_embeddings=" << original.integer()
                 << " в dual_chunk_attention_config: логарифмический "
                    "масштаб длины у vLLM действует и на ключи в "
                    "кэше, и на оценки, и на запросы по-разному, и "
                    "мы его не воспроизводим");
      // Разреженное внимание поверх DCA включается у vLLM самим наличием
      // sparse_attention_config, если не сказано обратное; оно приближает
      // плотное, и результат у него другой.
      const JsonValue sparse_config = dual.find("sparse_attention_config");
      const JsonValue sparse_flag = dual.find("sparse_attention_enabled");
      const bool sparse =
          given(sparse_flag) ? truthy(sparse_flag) : given(sparse_config);
      LLM_CHECK_MSG(!sparse, origin
                                 << ": в dual_chunk_attention_config включено "
                                    "разреженное внимание (MInference); мы "
                                    "воспроизводим только плотное");
    }
  }

  result.fused_linear_projections = next;
  // Квантование GPTQ/AWQ. У моделей с изображениями поле бывает и снаружи
  // text_config.
  parse_quantization(nested_text ? file_root.find("quantization_config")
                                 : take("quantization_config"),
                     origin, &result);
  if (family == Family::kQwen35) {
    // Число модулей: у Qwen3.5 поле зовётся mtp_num_hidden_layers, у
    // Qwen3-Next — num_nextn_predict_layers (vLLM, qwen3_next_mtp.py:
    // getattr(config, "num_nextn_predict_layers", 1)); в классах transformers
    // обоих полей нет, они читаются только ради числа модулей в файле, а
    // чужое для семейства имя по-прежнему отвергается как неизвестное.
    const JsonValue mtp_layers =
        take(next ? "num_nextn_predict_layers" : "mtp_num_hidden_layers");
    result.mtp_modules_in_file = given(mtp_layers) ? mtp_layers.integer() : 1;
    LLM_CHECK_MSG(result.mtp_modules_in_file >= 0,
                  origin << ": число модулей MTP отрицательно");
  }

  const JsonValue bos = take("bos_token_id");
  if (bos.defined() && bos.is_number()) {
    result.bos_token_id = bos.integer();
  }
  const JsonValue eos = take("eos_token_id");
  if (eos.defined() && eos.is_number()) {
    result.eos_token_id = eos.integer();
  }

  // Развилки, общие у обоих семейств. Записаны явно, чтобы было видно, с чем
  // именно сверяется импорт весов.
  model.norm = nn::NormKind::kRmsNorm;
  model.position = nn::PositionKind::kRope;
  model.ffn = nn::FfnKind::kSwiGlu;
  model.post_norm = false;
  model.z_loss_coef = 0.0f;

  LLM_CHECK_MSG(max_seq_len > 0, "окно должно быть положительным");
  model.max_seq_len = max_seq_len;

  // --- развилки семейства ---

  // Развилки, которых в файле нет вовсе: они следуют из одного слова
  // model_type. Здесь же видно, чем Qwen3 отличается от Qwen3.5, и отличие
  // тонкое.
  //
  // Нормировка запросов и ключей по размерности головы есть у ОБОИХ:
  // Qwen3Attention (modeling_qwen3.py:229-230) и Qwen3_5Attention
  // (modeling_qwen3_5.py:848).
  //
  // А вот нулевой центр веса — только у Qwen3.5. У Qwen3 нормировка обычная,
  // weight * x с весом от единицы (modeling_qwen3.py:56 и 64); у Qwen3.5
  // множителем служит (1 + weight) при весе от нуля (modeling_qwen3_5.py:921
  // и 930). Перепутать это значит получить модель, у которой все нормировки
  // умножают примерно на единицу вместо нужного — она заработает и будет
  // считать не то.
  //
  // Вентиль на выходе внимания — тоже только у Qwen3.5 (894): у Qwen3
  // проекция запросов обычной ширины.
  model.qk_norm = family == Family::kQwen3 || family == Family::kQwen35 ||
                  family == Family::kGemma3;
  // Нулевой центр веса — и у Qwen3.5, и у всех трёх Gemma: множитель (1 + вес)
  // при весе от нуля (modeling_gemma.py:64-79).
  model.zero_centered_norm = family == Family::kQwen35 || gemma;
  model.attention_output_gate = family == Family::kQwen35;

  // Свободные члены у проекций запроса, ключа и значения. У Qwen2 они зашиты
  // в код (modeling_qwen2.py:181-183), поля конфигурации для них нет вовсе —
  // отсюда и признак по семейству. Выходной проекции это не касается: там
  // bias=False (184).
  model.attention_qkv_bias = family == Family::kQwen2;
  if (family == Family::kQwen2 && moe) {
    // А у Qwen2-MoE это именно ПОЛЕ, qkv_bias, со значением по умолчанию
    // «истина» (configuration_qwen2_moe.py:101), и проекции его читают
    // (modeling_qwen2_moe.py:222-224). Отличие от Qwen2 тонкое — там та же
    // истина, но зашитая в код, — и ошибиться здесь значит получить модель, у
    // которой либо не хватает свободных членов, либо они лишние.
    const JsonValue qkv = take("qkv_bias");
    model.attention_qkv_bias = given(qkv) ? truthy(qkv) : true;
  }

  const bool qwen_like = !gemma && family != Family::kLlama;
  if (qwen_like) {
    // Скользящее окно внимания. Включается флагом, и тогда слои начиная с
    // max_window_layers становятся скользящими
    // (configuration_qwen3.py:86-96; у Qwen2 ровно то же, 87-93).
    const JsonValue sliding_on = take("use_sliding_window");
    const JsonValue sliding = take("sliding_window");
    const JsonValue window_layers = take("max_window_layers");

    // Число окна само по себе безвредно, пока окно выключено: их разбор
    // обнуляет его в этом случае (configuration_qwen3.py:86). Но если флага
    // нет, а число есть, решать за автора мы не станем.
    LLM_CHECK_MSG(!given(sliding) || sliding_on.defined(),
                  origin << ": задано sliding_window, но нет "
                            "use_sliding_window — непонятно, включено окно "
                            "или нет, а гадать здесь нельзя");

    if (truthy(sliding_on)) {
      LLM_CHECK_MSG(given(sliding),
                    origin << ": use_sliding_window=true, а размера окна нет");
      model.sliding_window = sliding.integer();
      LLM_CHECK_MSG(model.sliding_window > 0, origin << ": окно "
                                                     << model.sliding_window
                                                     << " не положительно");

      // Схема «какие слои скользящие» у трёх семейств РАЗНАЯ, и это тот
      // случай, когда одинаковые поля означают разное.
      LLM_CHECK_MSG(
          !(family == Family::kQwen2 && moe),
          origin << ": у Qwen2-MoE скользящими объявляются слои с ЧЁТНЫМ "
                    "номером, и только до max_window_layers: условие "
                    "(i + 1) % 2 и i < max_window_layers "
                    "(configuration_qwen2_moe.py:86-93). Наша схема — «окно у "
                    "слоёв начиная с такого-то», и через слой она не "
                    "выражается вовсе. Подогнать молча нельзя: модель смотрела "
                    "бы в окно не теми слоями");

      if (family == Family::kQwen3 && moe) {
        // У Qwen3-MoE окно включается на ВСЕ слои сразу: маска выбирается
        // одним условием на модель, config.sliding_window is None
        // (modeling_qwen3_moe.py:473), и поля max_window_layers их класс не
        // объявляет вовсе. Значит первых слоёв полного внимания ноль.
        LLM_CHECK_MSG(
            !given(window_layers) || window_layers.integer() == 0,
            origin << ": задано max_window_layers="
                   << (given(window_layers) ? window_layers.integer() : 0)
                   << ", но у Qwen3-MoE этого поля нет в описании и их код его "
                      "не читает: окно включается на все слои сразу. Принять "
                      "файл значило бы собрать модель не с той схемой слоёв, "
                      "чем задумано автором файла");
        model.full_attention_layers = 0;
      } else {
        // Их значение по умолчанию — 28 (configuration_qwen3.py:59).
        const int64_t first_sliding =
            given(window_layers) ? window_layers.integer() : 28;
        LLM_CHECK_MSG(first_sliding >= 0, origin << ": max_window_layers "
                                                 << first_sliding
                                                 << " отрицательно");
        if (first_sliding >= model.n_layers) {
          // Скользящих слоёв не осталось ни одного, то есть окна фактически
          // нет. Их разбор в этом случае выдаёт список целиком из
          // full_attention, и мы записываем то же одним способом: нулём. Иначе
          // у «окна нет» оказалось бы два написания.
          model.sliding_window = 0;
        } else {
          model.full_attention_layers = first_sliding;
        }
      }
    }
  }

  if (qwen_like) {
    // Схема слоёв. В файле она списком по слоям, у нас периодом, и перевод
    // здесь не из удобства: период обязан описывать ровно тот же набор слоёв,
    // иначе линейные и полные слои поменяются местами, веса встанут на чужие
    // слои и модель заработает, считая не то.
    const JsonValue types = take("layer_types");
    const std::string kFull = "full_attention";
    const std::string kLinear = "linear_attention";
    const std::string kSliding = "sliding_attention";
    // full_attention_interval — поле только Qwen3.5: у Qwen3 схемы с
    // линейными слоями не бывает вовсе, и имя этого поля у модели,
    // объявившей себя qwen3, означало бы, что она не qwen3.
    const JsonValue interval = family == Family::kQwen35
                                   ? take("full_attention_interval")
                                   : JsonValue();
    // У Qwen3 линейных слоёв не бывает, поэтому и вид слоя такой невозможен.
    // Проверка не лишняя: список приходит из файла, а не из их класса.
    const bool linear_allowed = family == Family::kQwen35;
    if (given(types)) {
      LLM_CHECK_MSG(types.is_array(), origin << ": layer_types не массив");
      LLM_CHECK_MSG(static_cast<int64_t>(types.size()) == model.n_layers,
                    origin << ": в layer_types " << types.size()
                           << " слоёв, а объявлено " << model.n_layers);
      int64_t linear_count = 0;
      for (std::size_t i = 0; i < types.size(); ++i) {
        const std::string kind = types.at(i).text();
        LLM_CHECK_MSG(
            kind == kFull || kind == kSliding ||
                (kind == kLinear && linear_allowed),
            origin << ": слой " << i << " объявлен как \"" << kind
                   << "\", а такого вида смешивания позиций у нас "
                      "нет"
                   << (kind == kLinear ? " для этого семейства — линейные слои "
                                         "бывают только у qwen3_5_text"
                                       : ""));
        if (kind == kLinear) {
          ++linear_count;
        }
      }
      if (linear_count == 0) {
        model.full_attention_period = 0;
      } else {
        // Полным у нас выбирается ПОСЛЕДНИЙ слой группы, поэтому период равен
        // номеру первого полного слоя плюс один.
        int64_t period = 0;
        for (std::size_t i = 0; i < types.size() && period == 0; ++i) {
          if (types.at(i).text() == kFull) {
            period = static_cast<int64_t>(i) + 1;
          }
        }
        LLM_CHECK_MSG(period != 0,
                      origin << ": в layer_types нет ни одного слоя полного "
                                "внимания, а наша схема period такого не "
                                "выражает — полным у нас всегда оказывается "
                                "последний слой группы");
        for (int64_t layer = 0; layer < model.n_layers; ++layer) {
          const bool full_here = (layer + 1) % period == 0;
          const std::string kind =
              types.at(static_cast<std::size_t>(layer)).text();
          LLM_CHECK_MSG(full_here == (kind != kLinear),
                        origin << ": layer_types не описывается периодом. При "
                                  "периоде "
                               << period << " слой " << layer << " должен был "
                               << (full_here ? "быть полным" : "быть линейным")
                               << ", а объявлен как \"" << kind
                               << "\". Схема вида «последний слой "
                                  "принудительно полный» одним периодом не "
                                  "выражается, и подогнать её молча нельзя");
        }
        model.full_attention_period = period;
      }

      // Скользящие слои сверяются со схемой окна отдельно от периода: это
      // независимое решение, и список обязан совпасть с ним на каждом слое.
      // Сверка стоит именно здесь, после чтения окна: иначе «слой скользящий»
      // и «слой в окне» могли бы разойтись, а разница видна только в ответах.
      for (int64_t layer = 0; layer < model.n_layers; ++layer) {
        const std::string kind =
            types.at(static_cast<std::size_t>(layer)).text();
        const bool sliding_here = model.layer_window(layer) != 0;
        LLM_CHECK_MSG(sliding_here == (kind == kSliding),
                      origin << ": слой " << layer << " объявлен как \"" << kind
                             << "\", а по окну он должен быть "
                             << (sliding_here ? "скользящим" : "неоконным")
                             << ". Окно " << model.sliding_window
                             << ", первых слоёв полного внимания "
                             << model.full_attention_layers);
      }
    } else if (given(interval)) {
      model.full_attention_period = interval.integer();
    } else if (family == Family::kQwen35) {
      // Их значение по умолчанию: __post_init__ берёт
      // full_attention_interval = 4, если layer_types не задан
      // (configuration_qwen3_5.py:112). Это не догадка, а то же число.
      model.full_attention_period = 4;
    } else {
      // У Qwen3 значение по умолчанию другое: все слои полного внимания
      // (configuration_qwen3.py:90-96, при выключенном окне). Это ноль.
      model.full_attention_period = 0;
    }

    if (family == Family::kQwen35) {
      // Размерности линейного внимания. Значения по умолчанию взяты из их же
      // класса (configuration_qwen3_5.py:100-104): полагаться на них
      // приходится только для файла, где поля опущены, а веса в таком случае
      // всё равно не сойдутся по форме — то есть ошибка будет видна.
      const JsonValue k_heads = take("linear_num_key_heads");
      const JsonValue v_heads = take("linear_num_value_heads");
      const JsonValue k_head_dim = take("linear_key_head_dim");
      const JsonValue v_head_dim = take("linear_value_head_dim");
      const JsonValue conv_kernel = take("linear_conv_kernel_dim");
      model.linear_key_heads = given(k_heads) ? k_heads.integer() : 16;
      model.linear_value_heads = given(v_heads) ? v_heads.integer() : 32;
      model.linear_key_head_dim =
          given(k_head_dim) ? k_head_dim.integer() : 128;
      model.linear_value_head_dim =
          given(v_head_dim) ? v_head_dim.integer() : 128;
      model.linear_conv_kernel = given(conv_kernel) ? conv_kernel.integer() : 4;
    }
  }

  // --- Gemma ---

  // Масштаб оценок внимания; приводится к нашему виду после чтения размерности
  // головы (там же, где проверяется ширина), поэтому здесь только читается.
  double query_scalar = 0.0;
  // Окно скользящих слоёв и схема «какие слои полные», выводимая из списка.
  if (gemma) {
    model.ffn = nn::FfnKind::kGeGlu;
    model.scale_embeddings = true;
    model.sandwich_norm =
        family != Family::kGemma && model_type != "vaultgemma";

    // Бидирекциональное внимание — режим энкодера (EmbeddingGemma): у нас
    // маска каузальная, и молча принять файл значило бы считать не то.
    const JsonValue bidirectional = take("use_bidirectional_attention");
    model.bidirectional_attention = truthy(bidirectional);
    if (pg) {
      // У PaliGemma флаг в text_config стоит «истиной» по умолчанию, но маска
      // у неё своя — префикс изображения и запроса видит себя целиком, а ответ
      // причинно (modeling_paligemma.py: create_causal_mask с
      // block_sequence_ids); флаг маски текстовой модели не определяет.
      model.bidirectional_attention = false;
      take("num_image_tokens");
      take("is_encoder_decoder");
    }

    if (family != Family::kGemma) {
      // Значения по умолчанию — их класса (configuration_gemma2.py:86-93,
      // configuration_gemma3.py:92-98). Различать «поля нет» и «поле null»
      // обязательно: первое даёт значение по умолчанию, второе — «выключено».
      const JsonValue scalar = take("query_pre_attn_scalar");
      query_scalar = given(scalar) ? scalar.number() : 256.0;
      LLM_CHECK_MSG(query_scalar > 0.0,
                    origin << ": query_pre_attn_scalar=" << query_scalar
                           << " не положительно");

      const JsonValue attn_cap = take("attn_logit_softcapping");
      const JsonValue final_cap = take("final_logit_softcapping");
      const bool is_gemma2 = family == Family::kGemma2;
      // У Gemma 2 пределы по умолчанию 50 и 30, у Gemma 3 — нет вовсе.
      const double attn_default = is_gemma2 ? 50.0 : 0.0;
      const double final_default = is_gemma2 ? 30.0 : 0.0;
      const double attn_value =
          attn_cap.defined() ? (given(attn_cap) ? attn_cap.number() : 0.0)
                             : attn_default;
      const double final_value =
          final_cap.defined() ? (given(final_cap) ? final_cap.number() : 0.0)
                              : final_default;
      LLM_CHECK_MSG(attn_value >= 0.0 && final_value >= 0.0,
                    origin << ": предел логитов отрицателен");
      model.attn_logit_softcap = static_cast<float>(attn_value);
      model.final_logit_softcap = static_cast<float>(final_value);

      // Окно. Число по умолчанию 4096; null — окна нет.
      const JsonValue window = take("sliding_window");
      const int64_t window_size =
          window.defined() ? (given(window) ? window.integer() : 0) : 4096;
      LLM_CHECK_MSG(window_size >= 0,
                    origin << ": окно " << window_size << " отрицательно");
      const JsonValue layer_types = take("layer_types");
      // Старые конфигурации Gemma 3 задают схему целым числом: каждый
      // pattern-й слой полный (configuration_gemma3.py:~110-116).
      const JsonValue pattern = take("sliding_window_pattern");

      // Какие слои скользящие, по их правилам. Список главнее; без него —
      // схема по умолчанию класса.
      std::vector<bool> sliding(static_cast<std::size_t>(model.n_layers));
      if (given(layer_types)) {
        LLM_CHECK_MSG(
            layer_types.is_array() &&
                static_cast<int64_t>(layer_types.size()) == model.n_layers,
            origin << ": layer_types не массив из " << model.n_layers
                   << " элементов");
        for (std::size_t i = 0; i < layer_types.size(); ++i) {
          const std::string kind = layer_types.at(i).text();
          LLM_CHECK_MSG(kind == "sliding_attention" || kind == "full_attention",
                        origin << ": слой " << i << " объявлен как \"" << kind
                               << "\", а у Gemma бывают только "
                                  "sliding_attention и full_attention");
          sliding[i] = kind == "sliding_attention";
        }
      } else {
        const int64_t every =
            is_gemma2 ? 2 : (given(pattern) ? pattern.integer() : 6);
        LLM_CHECK_MSG(every >= 1, origin << ": sliding_window_pattern " << every
                                         << " не положительно");
        for (int64_t i = 0; i < model.n_layers; ++i) {
          sliding[static_cast<std::size_t>(i)] = ((i + 1) % every) != 0;
        }
      }

      int64_t sliding_count = 0;
      for (std::size_t i = 0; i < sliding.size(); ++i) {
        sliding_count += sliding[i] ? 1 : 0;
      }
      if (window_size == 0 || sliding_count == 0) {
        // Окна нет ни в одном слое. Список, объявляющий скользящие слои при
        // отсутствующем окне, противоречив: окна у них нет. Как их маска
        // поступает с таким файлом, не читалось, и гадать мы не станем —
        // молчаливо принять «без окна» значило бы, возможно, принять не то,
        // что задумал автор.
        LLM_CHECK_MSG(sliding_count == 0 || window_size > 0,
                      origin << ": есть скользящие слои, а окно не задано");
        model.sliding_window = 0;
      } else {
        // Наша схема — «каждый period-й слой полный»: период равен номеру
        // первого полного слоя плюс один, и весь список обязан совпасть с ним.
        int64_t period = 0;
        for (std::size_t i = 0; i < sliding.size() && period == 0; ++i) {
          if (!sliding[i]) {
            period = static_cast<int64_t>(i) + 1;
          }
        }
        LLM_CHECK_MSG(period >= 2,
                      origin << ": в списке слоёв нет ни одного полного слоя, "
                                "либо полный первый. Наша схема окна — «каждый "
                                "period-й слой полный» с period от двух до "
                                "числа слоёв, и такой список ею не "
                                "выражается: полным у нас всегда оказывается "
                                "последний слой группы");
        for (int64_t layer = 0; layer < model.n_layers; ++layer) {
          const bool full_here = (layer + 1) % period == 0;
          LLM_CHECK_MSG(full_here == !sliding[static_cast<std::size_t>(layer)],
                        origin
                            << ": схема слоёв не описывается периодом. При "
                               "периоде "
                            << period << " слой " << layer << " должен был "
                            << (full_here ? "быть полным" : "быть скользящим")
                            << ", и подогнать список молча нельзя");
        }
        // Двунаправленный режим: в config.json лежит удвоенный радиус, а сам
        // радиус r = window // 2 (configuration_gemma3.py, __post_init__); наше
        // окно — это r + 1 (см. ModelConfig::bidirectional_attention).
        model.sliding_window =
            model.bidirectional_attention ? window_size / 2 + 1 : window_size;
        model.sliding_window_period = period;
      }
    } else {
      // Gemma 1: у её класса нет ни окна, ни пределов, ни масштаба внимания.
      // Полей этих в файле быть не должно, и общая проверка в конце отвергнет
      // их как неизвестные.
    }
  }

  // --- разреженный FFN ---

  if (moe) {
    // Числа по умолчанию — их, по одному набору на семейство
    // (configuration_qwen2_moe.py:68-77, configuration_qwen3_moe.py:70-77,
    // configuration_qwen3_5_moe.py:105-110). Полагаться на них приходится
    // только для файла, где поля опущены, а веса в таком случае всё равно не
    // сойдутся по форме — то есть ошибка будет видна, а не молчалива.
    const bool qwen2_moe = family == Family::kQwen2;
    const bool qwen35_moe = family == Family::kQwen35 && !next;
    LLM_CHECK_MSG(family != Family::kLlama,
                  origin << ": разреженного FFN у Llama не бывает");

    const JsonValue experts = take("num_experts");
    // То же число у Qwen3-MoE законно и под именем num_local_experts: в их
    // классе стоит attribute_map, и обращение к num_experts перенаправляется
    // на него (configuration_qwen3_moe.py:26-28, механизм —
    // __getattribute__ в configuration_utils.py:664-667). Значит в файле
    // встречается любое из двух имён: выложенные ранее модели пользуются
    // первым, а запись нынешней версии transformers даёт второе.
    const JsonValue local_experts =
        family == Family::kQwen3 ? take("num_local_experts") : JsonValue();
    if (given(experts) && given(local_experts)) {
      LLM_CHECK_MSG(experts.integer() == local_experts.integer(),
                    origin << ": num_experts=" << experts.integer()
                           << " и num_local_experts=" << local_experts.integer()
                           << " — это два имени одного числа, и они "
                              "разошлись");
    }
    // Умолчания Qwen3VLMoeTextConfig — 60 экспертов, 4 на токен, ширина 1408.
    const bool q3vlmoe = model_type == "qwen3_vl_moe";
    const int64_t default_experts =
        next ? 512 : (qwen2_moe || q3vlmoe ? 60 : (qwen35_moe ? 256 : 128));
    if (given(experts)) {
      model.moe_experts = experts.integer();
    } else if (given(local_experts)) {
      model.moe_experts = local_experts.integer();
    } else {
      model.moe_experts = default_experts;
    }
    LLM_CHECK_MSG(model.moe_experts > 0,
                  origin << ": экспертов " << model.moe_experts
                         << ". У семейства с разреженным FFN это означало бы "
                            "слой без FFN вовсе: их код собирает разреженный "
                            "блок без всяких условий");

    const JsonValue per_token = take("num_experts_per_tok");
    model.moe_experts_per_token =
        given(per_token) ? per_token.integer()
                         : (next ? 10 : (qwen2_moe || q3vlmoe ? 4 : 8));

    const JsonValue expert_width = take("moe_intermediate_size");
    const int64_t default_width =
        next ? 512 : (qwen2_moe || q3vlmoe ? 1408 : (qwen35_moe ? 512 : 768));
    model.moe_hidden =
        given(expert_width) ? expert_width.integer() : default_width;

    // Общий эксперт. У Qwen2-MoE и Qwen3.5-MoE он есть ВСЕГДА: это поле их
    // класса с ненулевым значением по умолчанию, и блок заводит его без
    // условий (modeling_qwen2_moe.py:337, modeling_qwen3_5_moe.py:1000). А у
    // Qwen3-MoE его нет вовсе — в их блоке только роутер и эксперты
    // (modeling_qwen3_moe.py:271-275), — и поля такого их класс не объявляет.
    if (qwen2_moe || qwen35_moe || next) {
      const JsonValue shared = take("shared_expert_intermediate_size");
      model.moe_shared_hidden =
          given(shared) ? shared.integer() : (qwen2_moe ? 5632 : 512);
      LLM_CHECK_MSG(model.moe_shared_hidden > 0,
                    origin << ": ширина общего эксперта "
                           << model.moe_shared_hidden
                           << ". У этого семейства общий эксперт есть всегда, "
                              "и нулевой ширины у него не бывает");
    }

    if (qwen35_moe) {
      // Разреженный слой у Qwen3.5-MoE каждый: блок заводится без условий
      // (modeling_qwen3_5_moe.py:1046), и поля decoder_sparse_step их класс не
      // объявляет.
      model.moe_period = 1;
      // Деление весов на их сумму там тоже без условий
      // (modeling_qwen3_5_moe.py:988), и поля norm_topk_prob нет.
      model.moe_normalize_weights = true;
      // Плотных слоёв нет, и ширина плотного FFN ни на что не влияет. Чтобы у
      // неё было ОДНО написание, а не произвольное число, она берётся равной
      // ширине эксперта. Обратная запись требует того же равенства — иначе
      // круговая проверка разошлась бы на поле, которого в их описании нет.
      model.ffn_hidden = model.moe_hidden;
    } else {
      const JsonValue step = take("decoder_sparse_step");
      model.moe_period = given(step) ? step.integer() : 1;
      LLM_CHECK_MSG(model.moe_period >= 1,
                    origin << ": decoder_sparse_step=" << model.moe_period
                           << ", а их выбор слоя — (i + 1) % step == 0, то "
                              "есть шаг обязан быть положительным");
      LLM_CHECK_MSG(model.moe_period <= model.n_layers,
                    origin << ": decoder_sparse_step=" << model.moe_period
                           << " при " << model.n_layers
                           << " слоях не оставляет ни одного разреженного "
                              "слоя. У них это законно — модель выходит "
                              "плотной, — а у нас «эксперты есть, но ни в "
                              "одном слое» не выражается");

      // У Qwen3-VL-MoE деление весов на их сумму стоит в роутере без условий
      // (modeling_qwen3_vl_moe.py, Qwen3VLMoeTextTopKRouter), и поля
      // norm_topk_prob их класс не объявляет — в файле оно неизвестно.
      const JsonValue norm_topk =
          q3vlmoe ? JsonValue() : take("norm_topk_prob");
      // Умолчание класса Qwen3-Next — истина (configuration_qwen3_next.py),
      // у Qwen2-MoE и Qwen3-MoE — ложь.
      model.moe_normalize_weights =
          q3vlmoe ? true : (given(norm_topk) ? truthy(norm_topk) : next);

      // Список слоёв, которым разреженный FFN не достаётся, несмотря на шаг
      // (modeling_qwen3_moe.py:310-315). Пустой список — их значение по
      // умолчанию, и он ничего не меняет.
      const JsonValue only_dense = take("mlp_only_layers");
      if (given(only_dense)) {
        LLM_CHECK_MSG(only_dense.is_array(),
                      origin << ": mlp_only_layers не массив");
        // Список вида 0..k-1 — это наше «плотные первые k слоёв»
        // (moe_first_dense): правило у них то же, слой плотный, если его
        // номер в списке (modeling_qwen2_moe.py:358,
        // modeling_qwen3_moe.py:310). Любой другой список — исключения из
        // середины стека, и одной границей он не выражается.
        const int64_t listed = static_cast<int64_t>(only_dense.size());
        std::vector<bool> present(static_cast<std::size_t>(listed), false);
        for (std::size_t i = 0; i < only_dense.size(); ++i) {
          const int64_t layer = only_dense.at(i).integer();
          LLM_CHECK_MSG(layer >= 0 && layer < listed &&
                            !present[static_cast<std::size_t>(layer)],
                        origin << ": mlp_only_layers содержит слой " << layer
                               << ", а список не есть 0..k-1 для k=" << listed
                               << ". Это исключения из шага, и наша схема "
                                  "выражает только плотные ПЕРВЫЕ слои — "
                                  "подогнать другой список молча нельзя");
          present[static_cast<std::size_t>(layer)] = true;
        }
        model.moe_first_dense = listed;
      }
    }

    // Коэффициент вспомогательных потерь балансировки. Действует он у них
    // только при включённом output_router_logits: без него вспомогательное
    // слагаемое к потерям не добавляется вовсе, то есть коэффициент ни на что
    // не влияет. Поэтому читаются оба поля, и нулю коэффициента соответствует
    // выключенный признак.
    const JsonValue router_logits = take("output_router_logits");
    const JsonValue aux = take("router_aux_loss_coef");
    if (truthy(router_logits)) {
      model.moe_balance_coef =
          given(aux) ? static_cast<float>(aux.number()) : 0.001f;
      LLM_CHECK_MSG(model.moe_balance_coef >= 0.0f,
                    origin << ": router_aux_loss_coef="
                           << model.moe_balance_coef << " отрицателен");
    }
  }

  // --- поворот ---

  // Описание поворота живёт в одном объекте под двумя именами:
  // rope_parameters — нынешнее, rope_scaling — прежнее. У них это буквально
  // одно и то же поле: rope_scaling объявлено свойством, читающим и пишущим
  // rope_parameters (configuration_utils.py:726-735). Поэтому читаются оба, а
  // файл с ОБОИМИ отвергается: какое из них настоящее, решать не нам.
  const JsonValue parameters = take("rope_parameters");
  const JsonValue scaling_object = take("rope_scaling");
  LLM_CHECK_MSG(!(given(parameters) && given(scaling_object)),
                origin << ": заданы и rope_parameters, и rope_scaling. У них "
                          "это одно и то же поле под двумя именами, и какое "
                          "из двух описаний настоящее — не нам решать");
  const JsonValue rope_raw = given(parameters) ? parameters : scaling_object;

  // У Gemma 3 описание поворота бывает вложенным по ТИПУ СЛОЯ: полное внимание
  // и скользящее вращаются по-разному (configuration_gemma3.py:~130-165). Тогда
  // растяжение и основание глобальных слоёв лежат в full_attention, а основание
  // локальных — в sliding_attention. Плоский вид (rope_theta и
  // rope_local_base_freq сверху) — прежний, и читаются оба.
  const bool nested_rope = family == Family::kGemma3 && given(rope_raw) &&
                           rope_raw.is_object() &&
                           (given(rope_raw.find("full_attention")) ||
                            given(rope_raw.find("sliding_attention")));
  const JsonValue rope_object =
      nested_rope ? rope_raw.find("full_attention") : rope_raw;
  const JsonValue local_object =
      nested_rope ? rope_raw.find("sliding_attention") : JsonValue();
  if (nested_rope) {
    for (std::size_t i = 0; i < rope_raw.size(); ++i) {
      const std::string name = rope_raw.key_at(i);
      LLM_CHECK_MSG(name == "full_attention" || name == "sliding_attention",
                    origin << ": в rope_parameters рядом с типами слоёв поле \""
                           << name << "\"");
    }
  }
  if (family == Family::kGemma3) {
    consumed.push_back("rope_local_base_freq");
  }
  consumed.push_back("rope_theta");
  consumed.push_back("partial_rotary_factor");

  // Обученное окно нужно растяжению, и берётся оно из файла, а НЕ из нашего
  // max_seq_len: наше окно задаётся снаружи и бывает короче. Их разбор при
  // отсутствии поля original_max_position_embeddings подставляет сюда именно
  // max_position_embeddings (modeling_rope_utils.py:852-858).
  const JsonValue declared_window = take("max_position_embeddings");

  std::string rope_type = "default";
  if (given(rope_object)) {
    LLM_CHECK_MSG(rope_object.is_object(),
                  origin << ": описание поворота не объект");
    // Внутри порядок тот же, что снаружи: всё, чего мы не разбираем,
    // останавливает загрузку.
    for (std::size_t i = 0; i < rope_object.size(); ++i) {
      const std::string name = rope_object.key_at(i);
      const bool known =
          name == "rope_theta" || name == "rope_type" || name == "type" ||
          name == "partial_rotary_factor" || name == "factor" ||
          name == "original_max_position_embeddings" || name == "beta_fast" ||
          name == "beta_slow" || name == "attention_factor" ||
          name == "low_freq_factor" || name == "high_freq_factor" ||
          name == "truncate" ||
          (vl && (name == "mrope_section" || name == "mrope_interleaved"));
      LLM_CHECK_MSG(known, origin << ": в описании поворота поле \"" << name
                                  << "\", которого мы не разбираем. Если это "
                                     "растяжение позиций, то без него модель "
                                     "на длинных входах поведёт себя не так, "
                                     "как задумано");
    }
    // Имя приёма у них бывает под двумя ключами: rope_type — нынешний, type —
    // прежний (modeling_rope_utils.py:842).
    const JsonValue kind = rope_object.find("rope_type");
    const JsonValue old_kind = rope_object.find("type");
    if (given(kind)) {
      rope_type = kind.text();
    } else if (given(old_kind)) {
      rope_type = old_kind.text();
    }
    // «mrope» у Qwen2-VL — прежнее имя обычного приёма с тремя осями позиции
    // (configuration_qwen2_vl.py:130-131: mrope превращается в default).
    if (vl && rope_type == "mrope") {
      rope_type = "default";
    }

    // Числа растяжения при обычном повороте ни на что не влияют: их код их
    // не читает вовсе. Молча пропустить их значило бы принять файл, автор
    // которого рассчитывал на растяжение, и отдать ему модель без него.
    if (rope_type == "default") {
      const char* const stretch_fields[] = {
          "factor",           "original_max_position_embeddings",
          "beta_fast",        "beta_slow",
          "attention_factor", "low_freq_factor",
          "high_freq_factor", "truncate"};
      const std::size_t count =
          sizeof(stretch_fields) / sizeof(stretch_fields[0]);
      for (std::size_t i = 0; i < count; ++i) {
        LLM_CHECK_MSG(!given(rope_object.find(stretch_fields[i])),
                      origin << ": задано поле \"" << stretch_fields[i]
                             << "\", но приём растяжения не выбран — "
                                "rope_type остался обычным, и число ни на что "
                                "не влияет");
      }
    }

    const JsonValue truncate = rope_object.find("truncate");
    LLM_CHECK_MSG(!given(truncate) || truncate.boolean(),
                  origin << ": truncate=false. Это отказ от округления границ "
                            "перехода у YaRN, и у нас границы округляются "
                            "всегда — как в их коде по умолчанию");
  }

  const JsonValue theta = rope_parameter(rope_object, root, "rope_theta");
  // Значение по умолчанию у Gemma 3 — миллион для глобальных слоёв
  // (configuration_gemma3.py, default_theta), у остальных семейств — десять
  // тысяч.
  // Значения по умолчанию, когда в файле основания нет: Gemma 3 и текст
  // Qwen2-VL / Qwen2.5-VL — миллион (default_theta в их конфигурациях), текст
  // Qwen3-VL — пятьсот тысяч, остальные — десять тысяч.
  float default_theta = 10000.0f;
  if (family == Family::kGemma3 || (vl && family == Family::kQwen2)) {
    default_theta = 1000000.0f;
  } else if (vl) {
    default_theta = 500000.0f;
  }
  model.rope_theta =
      given(theta) ? static_cast<float>(theta.number()) : default_theta;

  // M-RoPE: куски пар координат по осям времени, высоты и ширины. Без
  // mrope_section в файле действует умолчание кода: [16, 24, 24] у Qwen2-VL и
  // Qwen2.5-VL, [24, 20, 20] у Qwen3-VL (modeling_*_vl.py: rotary_embedding,
  // config.rope_parameters.get("mrope_section", ...)). Перемежение — свойство
  // кода Qwen3-VL, а не поля: recomposition_frequencies там не читает
  // mrope_interleaved, поэтому у семейства оно включено всегда, у прочих
  // выключено, и значение в файле на это не влияет.
  if (vl) {
    int64_t section[3] = {16, 24, 24};
    if (q3_vl_family) {
      section[0] = 24;
      section[1] = 20;
      section[2] = 20;
    }
    const JsonValue given_section =
        given(rope_object) ? rope_object.find("mrope_section") : JsonValue();
    if (given(given_section)) {
      LLM_CHECK_MSG(given_section.is_array() && given_section.size() == 3,
                    origin << ": mrope_section должен быть тремя числами");
      for (std::size_t i = 0; i < 3; ++i) {
        section[i] = given_section.at(i).integer();
      }
    }
    model.mrope_time = section[0];
    model.mrope_height = section[1];
    model.mrope_width = section[2];
    model.mrope_interleaved = q3_vl_family;
  }

  // Основание слоёв со скользящим окном (Gemma 3). Значение по умолчанию —
  // десять тысяч (rope_local_base_freq, configuration_gemma3.py:154). Если окна
  // нет, применять его не к чему, и поле остаётся нулевым. Совпавшее с общим
  // основанием записывается нулём: у «то же самое» должно быть одно написание.
  if (family == Family::kGemma3 && model.sliding_window > 0) {
    JsonValue local_theta = root.find("rope_local_base_freq");
    if (nested_rope && given(local_object)) {
      LLM_CHECK_MSG(local_object.is_object(),
                    origin << ": sliding_attention не объект");
      for (std::size_t i = 0; i < local_object.size(); ++i) {
        const std::string name = local_object.key_at(i);
        LLM_CHECK_MSG(name == "rope_theta" || name == "rope_type",
                      origin << ": у скользящих слоёв поле \"" << name
                             << "\" поворота, которого мы не разбираем");
      }
      const JsonValue local_kind = local_object.find("rope_type");
      LLM_CHECK_MSG(!given(local_kind) || local_kind.text() == "default",
                    origin << ": у скользящих слоёв rope_type=\""
                           << local_kind.text()
                           << "\", а растяжения у локальных слоёв мы не "
                              "выражаем");
      const JsonValue nested_theta = local_object.find("rope_theta");
      if (given(nested_theta)) {
        local_theta = nested_theta;
      }
    }
    const float local = given(local_theta)
                            ? static_cast<float>(local_theta.number())
                            : 10000.0f;
    // Нулём записывается только то, что действительно «как у всех». Если
    // есть растяжение, оно у локальных слоёв отсутствует, и совпавшее число
    // основания само по себе ничего не говорит: основание остаётся заданным.
    // Решается после чтения растяжения, ниже.
    model.rope_local_theta = local;
  }

  // Частичный поворот: позицию несёт лишь часть координат головы. Знаменатель
  // лестницы частот у нас — число ПОВОРАЧИВАЕМЫХ координат, а не размерность
  // головы (ops/rope.cpp), и это то место, где ошибка даёт работающую модель
  // с неправильными ответами.
  const JsonValue partial =
      rope_parameter(rope_object, root, "partial_rotary_factor");
  // Четверть — значение по умолчанию только у Qwen3.5
  // (configuration_qwen3_5.py:110, setdefault в __post_init__). У Qwen3 и у
  // Llama поворот полный, если в файле не сказано иное.
  double factor = family == Family::kQwen35 ? 0.25 : 1.0;
  if (given(partial)) {
    factor = partial.number();
  }
  LLM_CHECK_MSG(
      factor > 0.0 && factor <= 1.0,
      origin << ": partial_rotary_factor=" << factor << " вне (0, 1]");

  // --- растяжение позиций ---

  if (rope_type != "default") {
    // Приёмы, которых у нас нет, называются по отдельности: по сообщению
    // должно быть видно, чего именно не хватает, а не «что-то не то».
    LLM_CHECK_MSG(rope_type != "dynamic",
                  origin << ": rope_type=\"dynamic\". У них основание поворота "
                            "зависит от ТЕКУЩЕЙ длины последовательности и "
                            "пересчитывается по ходу генерации "
                            "(modeling_rope_utils.py:329-342), то есть "
                            "постоянной таблицы частот не существует. У нас "
                            "таблица считается один раз, и подогнать это молча "
                            "нельзя");
    LLM_CHECK_MSG(rope_type != "longrope",
                  origin << ": rope_type=\"longrope\". Там множитель задаётся "
                            "списком на каждую пару координат отдельно, а у "
                            "нас растяжение описывается числами, а не "
                            "списком");
    LLM_CHECK_MSG(
        rope_type == "linear" || rope_type == "yarn" || rope_type == "llama3",
        origin << ": rope_type=\"" << rope_type
               << "\", а растягивать позиции мы умеем тремя "
                  "способами: \"linear\", \"yarn\" и \"llama3\"");

    LLM_CHECK_MSG(model.position == nn::PositionKind::kRope,
                  origin << ": задано растяжение позиций, но поворот не выбран "
                            "способом кодирования позиции");

    const JsonValue factor = rope_object.find("factor");
    LLM_CHECK_MSG(given(factor), origin << ": при rope_type=\"" << rope_type
                                        << "\" не задан factor");
    model.rope_scaling_factor = static_cast<float>(factor.number());
    LLM_CHECK_MSG(model.rope_scaling_factor > 0.0f,
                  origin << ": factor=" << model.rope_scaling_factor
                         << " должен быть положительным");

    if (rope_type == "linear") {
      model.rope_scaling = ops::RopeScaling::kLinear;
      // Линейному приёму ничего, кроме множителя, не нужно, и поля прочих
      // приёмов у него означают, что приём другой.
      LLM_CHECK_MSG(!given(rope_object.find("beta_fast")) &&
                        !given(rope_object.find("beta_slow")) &&
                        !given(rope_object.find("attention_factor")) &&
                        !given(rope_object.find("low_freq_factor")) &&
                        !given(rope_object.find("high_freq_factor")),
                    origin << ": при rope_type=\"linear\" заданы поля других "
                              "приёмов — они ни на что не влияют");
    } else {
      // Обученное окно: сначала своё поле, потом max_position_embeddings —
      // ровно так подставляют они (modeling_rope_utils.py:852-858).
      const JsonValue trained =
          rope_object.find("original_max_position_embeddings");
      if (given(trained)) {
        model.rope_original_max_position = trained.integer();
      } else {
        LLM_CHECK_MSG(given(declared_window),
                      origin << ": при rope_type=\"" << rope_type
                             << "\" нет ни original_max_position_embeddings, "
                                "ни max_position_embeddings, а обученное окно "
                                "нужно: от него зависит вся лестница частот");
        model.rope_original_max_position = declared_window.integer();
      }
      LLM_CHECK_MSG(model.rope_original_max_position > 0,
                    origin << ": обученное окно "
                           << model.rope_original_max_position
                           << " должно быть положительным");
    }

    if (rope_type == "yarn") {
      model.rope_scaling = ops::RopeScaling::kYarn;
      const JsonValue beta_fast = rope_object.find("beta_fast");
      const JsonValue beta_slow = rope_object.find("beta_slow");
      const JsonValue attention = rope_object.find("attention_factor");
      if (given(beta_fast)) {
        model.rope_beta_fast = static_cast<float>(beta_fast.number());
      }
      if (given(beta_slow)) {
        model.rope_beta_slow = static_cast<float>(beta_slow.number());
      }
      if (given(attention)) {
        model.rope_attention_factor = static_cast<float>(attention.number());
      }
      LLM_CHECK_MSG(!given(rope_object.find("low_freq_factor")) &&
                        !given(rope_object.find("high_freq_factor")),
                    origin << ": при rope_type=\"yarn\" заданы границы "
                              "low_freq_factor и high_freq_factor — это числа "
                              "llama3, и здесь они ни на что не влияют");
    }

    if (rope_type == "llama3") {
      model.rope_scaling = ops::RopeScaling::kLlama3;
      const JsonValue low = rope_object.find("low_freq_factor");
      const JsonValue high = rope_object.find("high_freq_factor");
      LLM_CHECK_MSG(given(low) && given(high),
                    origin << ": при rope_type=\"llama3\" нужны обе границы, "
                              "low_freq_factor и high_freq_factor");
      model.rope_low_freq_factor = static_cast<float>(low.number());
      model.rope_high_freq_factor = static_cast<float>(high.number());
      LLM_CHECK_MSG(!given(rope_object.find("beta_fast")) &&
                        !given(rope_object.find("beta_slow")) &&
                        !given(rope_object.find("attention_factor")),
                    origin << ": при rope_type=\"llama3\" заданы числа YaRN — "
                              "здесь они ни на что не влияют");
    }
  }

  if (model.rope_local_theta == model.rope_theta &&
      model.rope_scaling == ops::RopeScaling::kNone) {
    model.rope_local_theta = 0.0f;
  }

  // --- то, чего мы не умеем: отказ с указанием поля ---

  const JsonValue activation_field = take("hidden_act");
  const JsonValue gemma_activation_field = take("hidden_activation");
  if (gemma) {
    // У Gemma вентиль — GELU через тангенс. Поле зовётся hidden_act у первой и
    // hidden_activation у остальных; исторически в файлах первой стоит просто
    // "gelu", и их же код читает это как тот же тангенс
    // (configuration_gemma.py, __post_init__: «legacy value»). Точный GELU
    // через erf у нас не реализован, и принять его под видом приближения
    // значило бы считать не то.
    std::string name = "gelu_pytorch_tanh";
    if (given(gemma_activation_field)) {
      name = gemma_activation_field.text();
    } else if (given(activation_field)) {
      name = activation_field.text();
    }
    LLM_CHECK_MSG(name == "gelu_pytorch_tanh" || name == "gelu",
                  origin << ": активация \"" << name
                         << "\", а у нас GeGLU с GELU через тангенс");
  } else {
    const std::string activation =
        given(activation_field) ? activation_field.text() : std::string("silu");
    LLM_CHECK_MSG(activation == "silu" || activation == "swish",
                  origin << ": hidden_act=\"" << activation
                         << "\", а у нас SwiGLU с silu");
  }

  const JsonValue attention_bias = take("attention_bias");
  LLM_CHECK_MSG(
      !truthy(attention_bias),
      origin << ": attention_bias=true. Это поле у Llama и Qwen3 включает "
                "свободные члены у ВСЕХ ЧЕТЫРЁХ проекций внимания, выходную "
                "включительно (modeling_llama.py:219-228), а у нас есть "
                "только набор Qwen2 — у запроса, ключа и значения. Два разных "
                "набора одним признаком не выражаются: модель собралась бы, "
                "веса встали бы, а выходная проекция считала бы со сдвигом, "
                "которого у неё быть не должно");
  const JsonValue mlp_bias = take("mlp_bias");
  LLM_CHECK_MSG(
      !truthy(mlp_bias),
      origin << ": mlp_bias=true, а у нас линейные слои без свободных членов");

  // rope_interleaved — то самое различие в раскладке каналов, из-за которого
  // веса запросов и ключей приходится переставлять. Llama в transformers
  // считает половинками; если модель объявляет чередование, перестановка не
  // нужна, и наш импорт дал бы неверный результат.
  const JsonValue interleaved = take("rope_interleaved");
  LLM_CHECK_MSG(!truthy(interleaved),
                origin << ": rope_interleaved=true — такая модель хранит "
                          "каналы головы уже в нашем порядке, и перестановка "
                          "при импорте её испортит");

  // Размерность головы. У Llama её в файле обычно нет, и тогда она выводится
  // делением; у Qwen3 и дальше это самостоятельное поле
  // (configuration_qwen3.py:67), и совпадения с делением там может не быть.
  LLM_CHECK_MSG(model.n_heads > 0, origin << ": num_attention_heads "
                                          << model.n_heads
                                          << " должно быть положительным");
  const JsonValue head_dim = take("head_dim");
  if (gemma || (head_dim.defined() && head_dim.is_number())) {
    // У Gemma размерность головы — поле класса со значением по умолчанию 256
    // (configuration_gemma.py), а не результат деления, и без поля берётся оно.
    const int64_t declared =
        head_dim.defined() && head_dim.is_number() ? head_dim.integer() : 256;
    LLM_CHECK_MSG(declared > 0, origin << ": head_dim=" << declared);
    // Если объявленное совпадает с делением, поле остаётся нулевым: у него
    // одно сигнальное значение для «вывести делением», и два написания одного
    // и того же расходились бы молча.
    const bool same_as_division = model.d_model % model.n_heads == 0 &&
                                  declared == model.d_model / model.n_heads;
    model.attention_head_dim = same_as_division ? 0 : declared;
  } else {
    LLM_CHECK_MSG(model.d_model % model.n_heads == 0,
                  origin << ": hidden_size " << model.d_model
                         << " не делится на num_attention_heads "
                         << model.n_heads << ", а head_dim в файле не задан");
  }
  LLM_CHECK_MSG(model.n_kv_heads > 0 && model.n_heads % model.n_kv_heads == 0,
                origin << ": num_attention_heads " << model.n_heads
                       << " не делится на num_key_value_heads "
                       << model.n_kv_heads);
  LLM_CHECK_MSG(model.head_dim() % 2 == 0,
                origin << ": размерность головы " << model.head_dim()
                       << " нечётна, RoPE так не работает");

  // Масштаб оценок внимания. Совпавший с размерностью головы записывается
  // нулём: у «как обычно» одно написание, и поле из файла Gemma, где оно
  // всегда есть, иначе расходилось бы с нашим при каждом сравнении.
  if (query_scalar > 0.0) {
    model.query_pre_attn_scalar =
        query_scalar == static_cast<double>(model.head_dim())
            ? 0.0f
            : static_cast<float>(query_scalar);
  }
  // Частичного поворота у Gemma нет: ни поля в их классе, ни кода под него.
  LLM_CHECK_MSG(!gemma || factor == 1.0,
                origin << ": partial_rotary_factor=" << factor
                       << ", а у Gemma поворот всегда полный");

  // Доля считается от размерности головы, поэтому проверяется после неё.
  const double rotated = factor * static_cast<double>(model.head_dim());
  const int64_t rotary = static_cast<int64_t>(rotated + 0.5);
  LLM_CHECK_MSG(std::fabs(rotated - static_cast<double>(rotary)) < 1e-6,
                origin << ": partial_rotary_factor=" << factor
                       << " при размерности головы " << model.head_dim()
                       << " не даёт целого числа поворачиваемых координат ("
                       << rotated << ")");
  LLM_CHECK_MSG(rotary % 2 == 0, origin << ": поворачиваемых координат "
                                        << rotary
                                        << " нечётно, а поворот идёт парами");
  // Полный поворот записывается нулём, а не числом координат: у поля одно
  // сигнальное значение для «всей головы», и два написания одного и того же
  // расходились бы молча — например, при сравнении конфигураций.
  model.rope_rotary_dim = rotary == model.head_dim() ? 0 : rotary;

  // --- всё остальное ---

  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    if (std::find(consumed.begin(), consumed.end(), name) != consumed.end()) {
      continue;
    }
    if (is_harmless(name)) {
      result.ignored.push_back(name);
      continue;
    }
    LLM_CHECK_MSG(false,
                  origin << ": в config.json поле \"" << name
                         << "\", смысл которого нам неизвестен. Пропустить "
                            "его молча нельзя: если оно меняет вычисление, "
                            "модель загрузится и будет выдавать связный мусор");
  }

  return result;
}

void request_mtp(HfConfig* config, int64_t depth, float loss_coef) {
  LLM_CHECK(config != nullptr);
  LLM_CHECK_MSG(depth >= 1 && depth <= config->mtp_modules_in_file,
                "запрошено модулей MTP: " << depth << ", а в файле объявлено "
                                          << config->mtp_modules_in_file);
  LLM_CHECK_MSG(loss_coef > 0.0f && std::isfinite(loss_coef),
                "вес потери MTP " << loss_coef << " должен быть положительным");
  // У Qwen3-Next блок модуля — слой с номером внутри модуля (в vLLM
  // Qwen3NextDecoderLayer берёт его из префикса mtp.layers.N), и разреженным
  // он оказывается по правилу «(N + 1) % шаг == 0 и N не в списке плотных». У
  // нас блок модуля берёт тип FFN у слоя с номером n_layers + глубина - 1, и
  // эти правила совпадают лишь при шаге один и без плотных первых слоёв.
  LLM_CHECK_MSG(
      !config->fused_linear_projections ||
          (config->model.moe_period == 1 && config->model.moe_first_dense == 0),
      "модуль MTP Qwen3-Next при decoder_sparse_step="
          << config->model.moe_period << " и плотных первых слоях "
          << config->model.moe_first_dense
          << ": его FFN выбирается по номеру внутри модуля, а у нас "
             "по номеру слоя, и мы такого не выражаем");
  config->model.mtp_depth = depth;
  config->model.mtp_loss_coef = loss_coef;
  config->model.validate();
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
