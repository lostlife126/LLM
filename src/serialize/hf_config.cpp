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

// Семейство модели. Развилки задаются именно им, а не полями файла: в
// config.json нет поля «нормировка с нулевым центром» или «вентиль на выходе
// внимания» — это свойства семейства, и узнать их можно только по model_type.
// Отсюда и цена ошибки в этом месте: веса встанут, модель заработает, а
// считать будет не то.
enum class Family { kLlama, kQwen2, kQwen3, kQwen35 };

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
    "_name_or_path",            //
    "max_position_embeddings",  // окно задаём мы, см. заголовок
    "is_llama_config",          // помета SmolLM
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
JsonValue rope_parameter(const JsonValue& root, const char* name) {
  const JsonValue nested = root.find("rope_parameters");
  if (nested.defined() && nested.is_object()) {
    const JsonValue inner = nested.find(name);
    if (given(inner)) {
      return inner;
    }
  }
  return root.find(name);
}

}  // namespace

HfConfig parse_hf_config(const std::string& text, const std::string& origin,
                         int64_t max_seq_len) {
  const JsonDocument document = JsonDocument::parse(text);
  const JsonValue root = document.root();
  LLM_CHECK_MSG(root.is_object(), origin << ": config.json не объект");

  HfConfig result;
  nn::ModelConfig& model = result.model;

  // Прочитанные поля собираются по ходу, а не выписаны списком в конце:
  // список пришлось бы держать в согласии с чтением вручную, и расхождение
  // прошло бы молча. Имя попадает сюда и тогда, когда поля в файле нет: это
  // отметка «этому семейству такое поле известно».
  std::vector<std::string> consumed;
  const auto take = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.find(name);
  };
  // Для обязательных полей — field, а не find: отсутствие обязано называть
  // имя. «Обращение к неопределённому значению» вместо «нет поля
  // hidden_size» отличается ровно тем, что по второму видно, что делать.
  const auto require = [&root, &consumed](const char* name) -> JsonValue {
    consumed.push_back(name);
    return root.field(name);
  };

  // --- семейство ---

  const JsonValue type_field = take("model_type");
  const std::string model_type =
      type_field.defined() ? type_field.text() : std::string();

  LLM_CHECK_MSG(
      model_type != "qwen3_5",
      origin << ": это описание многомодальной модели. Текстовая часть лежит "
                "в поле text_config, а рядом с ней зрительная башня, которой "
                "у нас нет вовсе; веса текстовой части названы с приставкой "
                "model.language_model. (visual и language_model внутри "
                "Qwen3_5Model, modeling_qwen3_5.py:1383), и этим импортом их "
                "не прочитать. Нужен текстовый выпуск модели, у него "
                "model_type=\"qwen3_5_text\"");

  Family family = Family::kLlama;
  if (model_type == "llama") {
    family = Family::kLlama;
  } else if (model_type == "qwen2") {
    // Qwen2.5 — это те же классы: отдельного model_type у неё нет, и каталога
    // qwen2_5 в transformers нет вовсе для текстовой модели.
    family = Family::kQwen2;
  } else if (model_type == "qwen3") {
    family = Family::kQwen3;
  } else if (model_type == "qwen3_5_text") {
    family = Family::kQwen35;
  } else {
    LLM_CHECK_MSG(false,
                  origin << ": model_type=\"" << model_type
                         << "\", а прочитать мы умеем \"llama\", \"qwen2\" "
                            "(это же и Qwen2.5), \"qwen3\" и "
                            "\"qwen3_5_text\". Другие семейства отличаются не "
                            "только именами весов: например, у Gemma "
                            "нормировка умножает на (1 + вес)");
  }

  const JsonValue architectures = take("architectures");
  if (architectures.defined() && architectures.is_array() &&
      architectures.size() > 0) {
    result.architecture = architectures.at(0).text();
  }

  // --- общая форма ---

  model.vocab_size = require("vocab_size").integer();
  model.d_model = require("hidden_size").integer();
  model.n_layers = require("num_hidden_layers").integer();
  model.n_heads = require("num_attention_heads").integer();
  const JsonValue kv_heads = take("num_key_value_heads");
  model.n_kv_heads = given(kv_heads) ? kv_heads.integer() : model.n_heads;
  model.ffn_hidden = require("intermediate_size").integer();
  model.norm_eps = static_cast<float>(require("rms_norm_eps").number());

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
  model.qk_norm = family == Family::kQwen3 || family == Family::kQwen35;
  model.zero_centered_norm = family == Family::kQwen35;
  model.attention_output_gate = family == Family::kQwen35;

  // Свободные члены у проекций запроса, ключа и значения. У Qwen2 они зашиты
  // в код (modeling_qwen2.py:181-183), поля конфигурации для них нет вовсе —
  // отсюда и признак по семейству. Выходной проекции это не касается: там
  // bias=False (184).
  model.attention_qkv_bias = family == Family::kQwen2;

  if (family != Family::kLlama) {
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
      // Их значение по умолчанию — 28 (configuration_qwen3.py:59).
      const int64_t first_sliding =
          given(window_layers) ? window_layers.integer() : 28;
      LLM_CHECK_MSG(first_sliding >= 0, origin << ": max_window_layers "
                                               << first_sliding
                                               << " отрицательно");
      if (first_sliding >= model.n_layers) {
        // Скользящих слоёв не осталось ни одного, то есть окна фактически нет.
        // Их разбор в этом случае выдаёт список целиком из full_attention, и мы
        // записываем то же одним способом: нулём. Иначе у «окна нет»
        // оказалось бы два написания.
        model.sliding_window = 0;
      } else {
        model.full_attention_layers = first_sliding;
      }
    }
  }

  if (family != Family::kLlama) {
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

  // --- поворот ---

  const JsonValue parameters = take("rope_parameters");
  consumed.push_back("rope_theta");
  consumed.push_back("partial_rotary_factor");
  if (given(parameters)) {
    LLM_CHECK_MSG(parameters.is_object(),
                  origin << ": rope_parameters не объект");
    // Внутри rope_parameters порядок тот же, что снаружи: всё, чего мы не
    // разбираем, останавливает загрузку. Растяжение позиций живёт именно
    // здесь, и пропустить его молча значило бы получить модель, которая на
    // длинном входе ведёт себя не так, как задумана.
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const std::string name = parameters.key_at(i);
      LLM_CHECK_MSG(name == "rope_theta" || name == "rope_type" ||
                        name == "partial_rotary_factor",
                    origin << ": в rope_parameters поле \"" << name
                           << "\", которого мы не разбираем. Если это "
                              "растяжение позиций, то без него модель на "
                              "длинных входах поведёт себя не так, как "
                              "задумано");
    }
    const JsonValue rope_type = parameters.find("rope_type");
    if (given(rope_type)) {
      LLM_CHECK_MSG(rope_type.text() == "default",
                    origin << ": rope_type=\"" << rope_type.text()
                           << "\", а у нас только обычный поворот");
    }
  }

  const JsonValue theta = rope_parameter(root, "rope_theta");
  model.rope_theta =
      given(theta) ? static_cast<float>(theta.number()) : 10000.0f;

  // Частичный поворот: позицию несёт лишь часть координат головы. Знаменатель
  // лестницы частот у нас — число ПОВОРАЧИВАЕМЫХ координат, а не размерность
  // головы (ops/rope.cpp), и это то место, где ошибка даёт работающую модель
  // с неправильными ответами.
  const JsonValue partial = rope_parameter(root, "partial_rotary_factor");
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

  // --- то, чего мы не умеем: отказ с указанием поля ---

  const JsonValue activation_field = take("hidden_act");
  const std::string activation =
      given(activation_field) ? activation_field.text() : std::string("silu");
  LLM_CHECK_MSG(
      activation == "silu" || activation == "swish",
      origin << ": hidden_act=\"" << activation << "\", а у нас SwiGLU с silu");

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

  const JsonValue scaling = take("rope_scaling");
  LLM_CHECK_MSG(!given(scaling),
                origin << ": задано rope_scaling. Это растяжение позиций ради "
                          "длинного контекста, и без него модель на длинных "
                          "входах поведёт себя не так, как задумано");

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
  if (head_dim.defined() && head_dim.is_number()) {
    const int64_t declared = head_dim.integer();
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

HfConfig read_hf_config(const std::string& path, int64_t max_seq_len) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return parse_hf_config(buffer.str(), path, max_seq_len);
}

}  // namespace serialize
}  // namespace llm
