// Архитектурные варианты: каждый обязан быть работающей моделью, а не просто
// компилироваться.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/int8.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "ops/loss.h"
#include "ops/nn.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_import.h"
#include "testing.h"
#include "train/trainer.h"

namespace {

using llm::autograd::Var;
using llm::nn::FfnKind;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::nn::NormKind;
using llm::nn::PositionKind;
using llm::testing::random_tensor;
using llm::testing::weighted_sum;

ModelConfig base_config() {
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

// Все интересные варианты, каждый отличается от базового ровно одним
// решением: иначе замер отвечал бы на вопрос о комбинации, а не о решении.
std::vector<ModelConfig> all_variants() {
  std::vector<ModelConfig> variants;
  variants.push_back(base_config());

  ModelConfig layer_norm = base_config();
  layer_norm.norm = NormKind::kLayerNorm;
  variants.push_back(layer_norm);

  ModelConfig post = base_config();
  post.post_norm = true;
  variants.push_back(post);

  ModelConfig gelu = base_config();
  gelu.ffn = FfnKind::kGeluMlp;
  gelu.ffn_hidden = base_config().ffn_hidden_matching(FfnKind::kGeluMlp);
  variants.push_back(gelu);

  ModelConfig learned = base_config();
  learned.position = PositionKind::kLearned;
  variants.push_back(learned);

  ModelConfig none = base_config();
  none.position = PositionKind::kNone;
  variants.push_back(none);

  ModelConfig mha = base_config();
  mha.n_kv_heads = mha.n_heads;
  variants.push_back(mha);

  ModelConfig mqa = base_config();
  mqa.n_kv_heads = 1;
  variants.push_back(mqa);

  ModelConfig untied = base_config();
  untied.tie_embeddings = false;
  variants.push_back(untied);

  ModelConfig qk = base_config();
  qk.qk_norm = true;
  variants.push_back(qk);

  ModelConfig z = base_config();
  z.z_loss_coef = 1e-4f;
  variants.push_back(z);

  ModelConfig centered = base_config();
  centered.zero_centered_norm = true;
  variants.push_back(centered);

  ModelConfig attn_gate = base_config();
  attn_gate.attention_output_gate = true;
  variants.push_back(attn_gate);

  // Самостоятельная размерность головы, в обе стороны от деления. У базовой
  // конфигурации d_model 16 на 4 головы, то есть делением выходит 4.
  //
  // Нужны оба направления. При большей размерности внимание отдаёт БОЛЬШЕ
  // каналов, чем d_model, при меньшей — меньше, и выходная проекция
  // перестаёт быть квадратной в обе стороны. Ошибка в её форме при
  // квадратной матрице молчит, а здесь обязана проявиться.
  ModelConfig wide_head = base_config();
  wide_head.attention_head_dim = 8;
  variants.push_back(wide_head);

  ModelConfig narrow_head = base_config();
  narrow_head.attention_head_dim = 2;
  variants.push_back(narrow_head);

  ModelConfig qkv_bias = base_config();
  qkv_bias.attention_qkv_bias = true;
  variants.push_back(qkv_bias);

  ModelConfig windowed = base_config();
  windowed.sliding_window = 3;
  windowed.full_attention_layers = 1;
  variants.push_back(windowed);

  // Разреженный FFN — три варианта, а не один. Нормировка весов роутера и
  // общий эксперт меняют разные вещи: первая — только числа, второй — ещё и
  // набор весов, поэтому через чекпоинт и подсчёт параметров они проходят
  // по-разному.
  ModelConfig moe = base_config();
  moe.moe_experts = 4;
  moe.moe_experts_per_token = 2;
  moe.moe_hidden = 8;
  moe.moe_period = 1;
  variants.push_back(moe);

  ModelConfig moe_renorm = moe;
  moe_renorm.moe_normalize_weights = true;
  variants.push_back(moe_renorm);

  // Период два: разреженным становится только второй слой из двух, то есть в
  // стеке оказываются оба вида FFN сразу. Общий эксперт здесь же — так
  // проверяется и разнородность стека, и его веса.
  ModelConfig moe_mixed = moe;
  moe_mixed.moe_period = 2;
  moe_mixed.moe_shared_hidden = 6;
  variants.push_back(moe_mixed);

  // Развилки роутера DeepSeek-V3, по одной. Сигмоидный роутер добавляет сдвиг
  // (параметр без градиента), и через подсчёт параметров и чекпоинт он
  // проходит отдельно от остальных; групповой выбор и множитель весов весов не
  // добавляют, но меняют ответы.
  ModelConfig moe_sigmoid = moe;
  moe_sigmoid.moe_sigmoid_router = true;
  moe_sigmoid.moe_normalize_weights = true;
  moe_sigmoid.moe_groups = 2;
  moe_sigmoid.moe_top_groups = 1;
  moe_sigmoid.moe_routed_scale = 2.5f;
  moe_sigmoid.moe_bias_rate = 0.01f;
  variants.push_back(moe_sigmoid);

  // Групповой выбор V2: softmax-роутер, оценка группы — максимум. Группа из
  // одного эксперта здесь законна, и берётся именно она (четыре группы по
  // одному эксперту): сумму двух лучших такая конфигурация не пропустила бы.
  ModelConfig moe_group_max = moe;
  moe_group_max.moe_groups = 4;
  moe_group_max.moe_top_groups = 3;
  moe_group_max.moe_group_score_max = true;
  moe_group_max.moe_routed_scale = 2.0f;
  variants.push_back(moe_group_max);

  // Плотный первый слой при периоде один: в стеке оба вида FFN, но по другой
  // причине, чем у периода два.
  ModelConfig moe_first_dense = moe;
  moe_first_dense.moe_first_dense = 1;
  variants.push_back(moe_first_dense);

  // Общий эксперт без сигмоидного вентиля (DeepSeek): вентиль — отдельный
  // тензор, и без него набор весов другой.
  ModelConfig moe_ungated = moe_mixed;
  moe_ungated.moe_shared_gate = false;
  variants.push_back(moe_ungated);

  // MLA: два варианта запроса — через сжатие и обычной проекцией. Число
  // параметров и набор весов у них разные, и через подсчёт и чекпоинт они
  // проходят каждый по-своему. Размерности нарочно все разные (часть без
  // позиции 4, с позицией 2, значение 5, скрытое 6, запрос 8): равные скрыли
  // бы перепутанные оси.
  ModelConfig mla = base_config();
  mla.n_kv_heads = mla.n_heads;
  mla.mla_kv_rank = 6;
  mla.mla_q_rank = 8;
  mla.mla_nope_dim = 4;
  mla.mla_rope_dim = 2;
  mla.mla_value_dim = 5;
  variants.push_back(mla);

  // DSA: индексатор поверх MLA со сжатием запроса. Две позиции из шести
  // (обучающие окна 6 и 8) — разреженность видна. Голова индексатора шире
  // части с позицией (4 против 2): остаток идёт без поворота.
  ModelConfig mla_dsa = mla;
  mla_dsa.dsa_topk = 2;
  mla_dsa.dsa_heads = 3;
  mla_dsa.dsa_head_dim = 4;
  variants.push_back(mla_dsa);

  ModelConfig mla_direct = mla;
  mla_direct.mla_q_rank = 0;
  mla_direct.mla_score_multiplier = 1.3f;
  variants.push_back(mla_direct);

  // Предсказание нескольких токенов: один и два модуля. Окно базовой
  // конфигурации (12) покрывает глубину + 2, а обучающие тесты берут окна 6
  // и 8.
  ModelConfig mtp_one = base_config();
  mtp_one.mtp_depth = 1;
  mtp_one.mtp_loss_coef = 0.3f;
  variants.push_back(mtp_one);

  ModelConfig mtp_two = base_config();
  mtp_two.mtp_depth = 2;
  mtp_two.mtp_loss_coef = 0.5f;
  mtp_two.tie_embeddings = false;
  variants.push_back(mtp_two);

  // Растяжение позиций — три приёма. Весов оно не добавляет вовсе, зато меняет
  // ответы, поэтому через подсчёт параметров и чекпоинт все три обязаны
  // проходить.
  ModelConfig rope_linear = base_config();
  rope_linear.rope_scaling = llm::ops::RopeScaling::kLinear;
  rope_linear.rope_scaling_factor = 4.0f;
  variants.push_back(rope_linear);

  ModelConfig rope_yarn = base_config();
  rope_yarn.rope_scaling = llm::ops::RopeScaling::kYarn;
  rope_yarn.rope_scaling_factor = 4.0f;
  rope_yarn.rope_original_max_position = 2048;
  rope_yarn.rope_beta_fast = 16.0f;
  rope_yarn.rope_attention_factor = 1.25f;
  variants.push_back(rope_yarn);

  // Сэндвич-нормировка: на слой четыре нормировки вместо двух. Подсчёт
  // параметров и чекпоинт обязаны это видеть.
  ModelConfig sandwich = base_config();
  sandwich.sandwich_norm = true;
  variants.push_back(sandwich);

  // Мягкие пределы логитов — по отдельному варианту на каждый: они стоят в
  // разных местах модели (внимание против выходной проекции), и общий вариант
  // отвечал бы сразу на два вопроса. Значения взяты по умолчанию от Gemma 2,
  // но пределы здесь нарочно малы: при начальном разбросе 0.02 предел 50
  // ничего не ограничивал бы, и через градиенты прошёл бы любой код.
  ModelConfig attention_cap = base_config();
  attention_cap.attn_logit_softcap = 0.5f;
  variants.push_back(attention_cap);

  // У предела выходных логитов значение не такое малое, и это не прихоть.
  // Ограниченные логиты ограничивают и достижимую уверенность: при пределе cap
  // и словаре V наилучшая возможная потеря равна log(1 + (V - 1) * e^(-2cap)).
  // При cap = 0.5 и V = 24 это 2.25, то есть проверка на переобучение одного
  // батча (порог 0.2) не могла бы пройти в принципе — и не прошла, выдав
  // 2.285. При cap = 8 пол равен 2.6e-06, то есть не мешает.
  ModelConfig logit_cap = base_config();
  logit_cap.final_logit_softcap = 8.0f;
  variants.push_back(logit_cap);

  ModelConfig sinks = base_config();
  sinks.attention_sinks = true;
  variants.push_back(sinks);

  // Вторая схема окна: каждый второй слой полный. От первой схемы она
  // отличается набором слоёв, а не числами, поэтому через чекпоинт и подсчёт
  // параметров обязана проходить отдельно.
  ModelConfig window_period = base_config();
  window_period.sliding_window = 3;
  window_period.sliding_window_period = 2;
  variants.push_back(window_period);

  // Механизмы Gemma 1-3, каждый отдельно от остальных.
  ModelConfig geglu = base_config();
  geglu.ffn = FfnKind::kGeGlu;
  variants.push_back(geglu);

  ModelConfig embed_scale = base_config();
  embed_scale.scale_embeddings = true;
  variants.push_back(embed_scale);

  // Знаменатель масштаба внимания не равен ни размерности головы (4), ни
  // степени двойки: иначе ошибка масштаба на степень двойки пряталась бы в
  // точной арифметике.
  ModelConfig score_scalar = base_config();
  score_scalar.query_pre_attn_scalar = 7.0f;
  variants.push_back(score_scalar);

  ModelConfig local_rope = base_config();
  local_rope.sliding_window = 3;
  local_rope.sliding_window_period = 2;
  local_rope.rope_local_theta = 100.0f;
  variants.push_back(local_rope);

  ModelConfig rope_llama3 = base_config();
  rope_llama3.rope_scaling = llm::ops::RopeScaling::kLlama3;
  rope_llama3.rope_scaling_factor = 8.0f;
  rope_llama3.rope_original_max_position = 8192;
  rope_llama3.rope_low_freq_factor = 1.0f;
  rope_llama3.rope_high_freq_factor = 4.0f;
  variants.push_back(rope_llama3);
  return variants;
}

// Батч с выучиваемой закономерностью: арифметическая прогрессия по модулю.
std::vector<int32_t> periodic_task(int period, int shift) {
  std::vector<int32_t> ids;
  for (int item = 0; item < 2; ++item) {
    for (int i = 0; i < 8; ++i) {
      ids.push_back(static_cast<int32_t>((i * period + shift + item) % 11));
    }
  }
  return ids;
}

std::vector<int32_t> random_ids(int64_t count, int64_t vocab,
                                std::uint64_t seed) {
  llm::Rng rng(seed);
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(
        static_cast<int32_t>(rng.index(static_cast<uint64_t>(vocab))));
  }
  return ids;
}

}  // namespace

LLM_TEST(Variants, ParameterCountMatchesFormula) {
  const std::vector<ModelConfig> variants = all_variants();
  for (std::size_t i = 0; i < variants.size(); ++i) {
    Model model(variants[i], 1);
    LLM_CHECK_MSG(model.parameter_count() == variants[i].parameter_count(),
                  "вариант " << variants[i].to_string() << ": по факту "
                             << model.parameter_count() << ", по формуле "
                             << variants[i].parameter_count());
  }
}

LLM_TEST(Variants, EveryVariantIsCausal) {
  // Каузальность — свойство не одной конфигурации, а всех. Пост-нормировка и
  // отсутствие позиционного кодирования затрагивают поток данных, и проверить
  // их отдельно стоит.
  const std::vector<ModelConfig> variants = all_variants();
  for (std::size_t v = 0; v < variants.size(); ++v) {
    Model model(variants[v], 11);
    const int64_t seq = 8;
    const std::vector<int32_t> ids = random_ids(seq, variants[v].vocab_size, 3);
    const Var original = model.forward(ids, 1, seq);

    for (int64_t changed = 1; changed < seq; ++changed) {
      std::vector<int32_t> modified = ids;
      modified[static_cast<std::size_t>(changed)] =
          (modified[static_cast<std::size_t>(changed)] + 1) %
          static_cast<int32_t>(variants[v].vocab_size);
      const Var altered = model.forward(modified, 1, seq);

      for (int64_t position = 0; position < changed; ++position) {
        for (int64_t token = 0; token < variants[v].vocab_size; ++token) {
          LLM_CHECK_MSG(original.value()(0, position, token) ==
                            altered.value()(0, position, token),
                        variants[v].to_string()
                            << ": изменение на позиции " << changed
                            << " повлияло на логит позиции " << position);
        }
      }
    }
  }
}

LLM_TEST(Variants, EveryVariantGetsGradientsEverywhere) {
  const std::vector<ModelConfig> variants = all_variants();
  for (std::size_t v = 0; v < variants.size(); ++v) {
    Model model(variants[v], 13);
    model.loss(random_ids(2 * 6, variants[v].vocab_size, 4), 2, 6).backward();

    const std::vector<llm::nn::NamedParameter> parameters = model.parameters();
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      // Два исключения. Сдвиг роутера на сигмоидах — состояние, а не
      // обучаемый вес. Веса индексатора DSA — тоже: выбор позиций дискретен, и
      // потеря, которой их учат, не написана. Градиент до них не идёт по
      // определению. Исключения узкие: любой другой параметр без градиента —
      // ошибка.
      if (!parameters[i].value->requires_grad()) {
        LLM_CHECK_MSG(
            parameters[i].name.find(".router_bias") != std::string::npos ||
                parameters[i].name.find(".indexer.") != std::string::npos,
            variants[v].to_string() << ": параметр " << parameters[i].name
                                    << " не требует градиента");
        continue;
      }
      LLM_CHECK_MSG(parameters[i].value->grad().defined(),
                    variants[v].to_string()
                        << ": параметр " << parameters[i].name
                        << " не получил градиента");
    }
  }
}

LLM_TEST(Variants, EveryVariantStartsNearUniform) {
  const std::vector<ModelConfig> variants = all_variants();
  for (std::size_t v = 0; v < variants.size(); ++v) {
    Model model(variants[v], 17);
    const Var loss =
        model.loss(random_ids(4 * 8, variants[v].vocab_size, 5), 4, 8);
    // У MTP к потере основной модели прибавляется вес * средняя потеря
    // модулей, и на старте та тоже около log(vocab): всего (1 + вес) * log.
    const double expected =
        std::log(static_cast<double>(variants[v].vocab_size)) *
        (1.0 + (variants[v].mtp_depth > 0 ? variants[v].mtp_loss_coef : 0.0));
    LLM_CHECK_MSG(std::fabs(*loss.value().data() - expected) < 0.2,
                  variants[v].to_string()
                      << ": начальные потери " << *loss.value().data()
                      << " вместо " << expected);
  }
}

LLM_TEST(Variants, EveryVariantOverfitsSingleBatch) {
  // Если вариант не способен запомнить один батч, дальше его измерять
  // бессмысленно.
  const std::vector<ModelConfig> variants = all_variants();
  for (std::size_t v = 0; v < variants.size(); ++v) {
    Model model(variants[v], 19);
    const std::vector<float> history = llm::train::overfit_batch(
        &model, random_ids(2 * 8, variants[v].vocab_size, 6), 2, 8, 200, 3e-3f);
    LLM_CHECK_MSG(history.back() < 0.2f, variants[v].to_string()
                                             << ": потери упали только с "
                                             << history.front() << " до "
                                             << history.back());
  }
}

LLM_TEST(Variants, ParameterMatchedFfnHasSameSize) {
  // Сравнение SwiGLU с обычным FFN должно быть о устройстве, а не о размере.
  const ModelConfig swiglu = base_config();
  ModelConfig gelu = base_config();
  gelu.ffn = FfnKind::kGeluMlp;
  gelu.ffn_hidden = swiglu.ffn_hidden_matching(FfnKind::kGeluMlp);

  // Ширина 24 у SwiGLU даёт 36 у двухматричного варианта — делится нацело,
  // значит числа параметров обязаны совпасть в точности.
  LLM_CHECK_EQ(gelu.ffn_hidden, static_cast<std::int64_t>(36));
  LLM_CHECK_MSG(swiglu.parameter_count() == gelu.parameter_count(),
                "параметры разошлись: " << swiglu.parameter_count() << " и "
                                        << gelu.parameter_count());

  // То же на настоящем пресете: 352 у SwiGLU против 528.
  const ModelConfig nano = ModelConfig::nano();
  ModelConfig nano_gelu = nano;
  nano_gelu.ffn = FfnKind::kGeluMlp;
  nano_gelu.ffn_hidden = nano.ffn_hidden_matching(FfnKind::kGeluMlp);
  LLM_CHECK_EQ(nano_gelu.ffn_hidden, static_cast<std::int64_t>(528));
  LLM_CHECK_EQ(nano_gelu.parameter_count(), nano.parameter_count());
}

LLM_TEST(Variants, LearnedPositionsActuallyDependOnPosition) {
  // Один и тот же токен на разных позициях обязан давать разные логиты —
  // иначе таблица позиций ни на что не влияет.
  ModelConfig config = base_config();
  config.position = PositionKind::kLearned;
  Model model(config, 23);

  const std::vector<int32_t> same(4, 5);
  const Var logits = model.forward(same, 1, 4);
  bool positions_differ = false;
  for (int64_t token = 0; token < config.vocab_size; ++token) {
    if (logits.value()(0, 0, token) != logits.value()(0, 3, token)) {
      positions_differ = true;
    }
  }
  LLM_CHECK(positions_differ);
}

LLM_TEST(Variants, WithoutPositionsOnlyMaskOrdersTokens) {
  // Без позиционного кодирования внимание симметрично, и единственный
  // источник порядка — каузальная маска. Следствие: первая позиция видит
  // только себя, поэтому её логиты зависят лишь от своего токена и совпадают
  // при любом продолжении.
  ModelConfig config = base_config();
  config.position = PositionKind::kNone;
  Model model(config, 29);

  std::vector<int32_t> first = random_ids(5, config.vocab_size, 7);
  std::vector<int32_t> second = random_ids(5, config.vocab_size, 8);
  second[0] = first[0];

  const Var a = model.forward(first, 1, 5);
  const Var b = model.forward(second, 1, 5);
  for (int64_t token = 0; token < config.vocab_size; ++token) {
    LLM_CHECK(a.value()(0, 0, token) == b.value()(0, 0, token));
  }
}

LLM_TEST(Variants, CheckpointRoundtripForEveryVariant) {
  const std::string path = "test_variant.llmw";
  const std::vector<ModelConfig> variants = all_variants();
  for (std::size_t v = 0; v < variants.size(); ++v) {
    Model saved(variants[v], 31);
    llm::serialize::save_checkpoint(path, &saved, 5);
    LLM_CHECK(llm::serialize::read_config(path) == variants[v]);

    Model loaded(variants[v], 999);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &loaded),
                 static_cast<std::int64_t>(5));

    const std::vector<int32_t> ids = random_ids(6, variants[v].vocab_size, 9);
    const Var a = saved.forward(ids, 1, 6);
    const Var b = loaded.forward(ids, 1, 6);
    for (int64_t position = 0; position < 6; ++position) {
      for (int64_t token = 0; token < variants[v].vocab_size; ++token) {
        LLM_CHECK_MSG(
            a.value()(0, position, token) == b.value()(0, position, token),
            variants[v].to_string() << ": логиты разошлись после "
                                       "загрузки чекпоинта");
      }
    }
  }
  std::remove(path.c_str());
}

LLM_TEST(Variants, QkNormMakesScoresScaleInvariant) {
  // Определяющее свойство QK-нормы.
  //
  // Нормировка делит вектор на его собственную длину, поэтому умножение всей
  // матрицы проекции на константу не меняет нормированный результат вообще.
  // Значит внимание перестаёт зависеть от того, насколько велики веса
  // запросов — а именно их неограниченный рост и насыщает softmax по ходу
  // обучения.
  //
  // Проверяется так: увеличиваем веса запросов и ключей в сто раз и смотрим
  // на энтропию внимания. С нормировкой она обязана остаться прежней, без неё
  // — измениться сильно.
  //
  // Множитель большой намеренно. Оценка внимания — произведение запроса на
  // ключ, поэтому она растёт как квадрат множителя, а при инициализации с
  // разбросом 0.02 оценки настолько малы, что десятикратный рост softmax
  // ещё даже не замечает.
  for (int mode = 0; mode < 2; ++mode) {
    ModelConfig config = base_config();
    config.qk_norm = mode == 1;

    Model model(config, 61);
    const std::vector<int32_t> ids = random_ids(8, config.vocab_size, 21);

    llm::nn::ForwardStats before;
    model.loss(ids, 1, 8, &before);

    std::vector<llm::nn::NamedParameter> parameters = model.parameters();
    int scaled = 0;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      if (parameters[i].name == "block.0.attention.query.weight" ||
          parameters[i].name == "block.0.attention.key.weight") {
        llm::Tensor& weight = parameters[i].value->value();
        for (int64_t e = 0; e < weight.numel(); ++e) {
          weight.data()[e] *= 100.0f;
        }
        ++scaled;
      }
    }
    LLM_CHECK_EQ(scaled, 2);

    llm::nn::ForwardStats after;
    model.loss(ids, 1, 8, &after);

    const double change =
        std::fabs(after.attention_entropy[0] - before.attention_entropy[0]);
    if (mode == 1) {
      // Инвариантность математически точная, но не побитовая: деление на
      // стократно выросший масштаб теряет младшие разряды float. Измеренное
      // расхождение — 8.7e-4, порог взят с запасом.
      LLM_CHECK_MSG(change < 5e-3,
                    "с QK-нормой энтропия внимания изменилась на "
                        << change << " при масштабировании весов");
    } else {
      // Без нормировки энтропия обрушивается с 0.99999 до 0.023: softmax
      // насытился полностью, и внимание из равномерного стало выбирать один
      // ключ. Ровно это и происходит по ходу обучения, когда веса растут.
      LLM_CHECK_MSG(change > 0.5,
                    "без QK-нормы энтропия внимания почти не изменилась ("
                        << change << ") — проверка ничего не проверяет");
    }
  }
}

LLM_TEST(Variants, QkNormAddsTwoVectorsPerLayer) {
  ModelConfig plain = base_config();
  ModelConfig normed = base_config();
  normed.qk_norm = true;

  Model plain_model(plain, 63);
  Model normed_model(normed, 63);
  // По одному вектору длины head_dim на запросы и ключи в каждом слое.
  LLM_CHECK_EQ(normed_model.parameter_count() - plain_model.parameter_count(),
               2 * plain.head_dim() * plain.n_layers);
  LLM_CHECK_EQ(normed_model.parameter_count(), normed.parameter_count());
}

// Ищет параметр по имени; отсутствие — ошибка теста, а не повод вернуть ноль.
llm::Tensor* find_weight(std::vector<llm::nn::NamedParameter>* parameters,
                         const std::string& name) {
  for (std::size_t i = 0; i < parameters->size(); ++i) {
    if ((*parameters)[i].name == name) {
      return &(*parameters)[i].value->value();
    }
  }
  LLM_CHECK_MSG(false, "параметр " << name << " не найден");
  return nullptr;
}

// Небольшой гибридный стек: слой 0 линейного внимания, слой 1 обычного.
ModelConfig hybrid_config() {
  ModelConfig config = base_config();
  config.n_layers = 2;
  config.full_attention_period = 2;
  config.validate();
  return config;
}

LLM_TEST(Variants, HybridStackCountsParametersExactly) {
  // Подсчёт по конфигурации обязан совпасть с настоящим числом весов. В
  // разнородном стеке это уже не умножение на число слоёв, а сумма по слоям, и
  // ошибка в слагаемом линейного слоя иначе ничем бы себя не выдала: модель
  // собралась бы и обучалась.
  const ModelConfig config = hybrid_config();
  Model model(config, 991);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());

  // Непустота: гибридный стек обязан отличаться по числу весов от однородного,
  // иначе проверка прошла бы и при подсчёте «как будто все слои обычные».
  ModelConfig uniform = base_config();
  uniform.n_layers = 2;
  Model uniform_model(uniform, 991);
  LLM_CHECK_MSG(model.parameter_count() != uniform_model.parameter_count(),
                "гибридный стек совпал по числу весов с однородным — "
                "подсчёт ничего не различает");
}

LLM_TEST(Variants, HybridStackTrains) {
  // Градиент обязан дойти до всех весов линейного слоя: свёртки, четырёх
  // проекций, сдвига под softplus, логарифма скорости и веса нормировки.
  // Проверяется это тем же способом, что и для прочих вариантов, — потери
  // обязаны упасть.
  const ModelConfig config = hybrid_config();
  const std::vector<int32_t> ids = periodic_task(3, 0);

  Model model(config, 77);
  const double before =
      static_cast<double>(*model.loss(ids, 2, 8).value().data());
  llm::train::overfit_batch(&model, ids, 2, 8, 60, 3e-3f);
  const double after =
      static_cast<double>(*model.loss(ids, 2, 8).value().data());

  LLM_CHECK_MSG(after < before * 0.7, "гибридный стек не обучается: было "
                                          << before << ", стало " << after);
}

LLM_TEST(Variants, GatedNormKeepsPlainWeightUnderZeroCenter) {
  // У вентильной нормировки внутри линейного слоя соглашение ДРУГОЕ: множителем
  // служит сам вес, а не (1 + вес). Поэтому её вес стартует с единицы даже
  // тогда, когда у прочих нормировок модели включён нулевой центр.
  //
  // Одно общее правило здесь дало бы множитель два вместо единицы — выход слоя
  // удвоился бы, модель осталась бы работоспособной, и заметить это было бы
  // нечем. Проверка смотрит стартовое значение, потому что именно оно это
  // различает.
  ModelConfig config = hybrid_config();
  config.zero_centered_norm = true;
  config.validate();
  Model model(config, 303);

  int64_t checked = 0;
  const std::vector<llm::nn::NamedParameter> parameters = model.parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const std::string& name = parameters[i].name;
    const llm::Tensor& value = parameters[i].value->value();
    if (name.find("linear_attention.norm") != std::string::npos) {
      for (int64_t k = 0; k < value.numel(); ++k) {
        LLM_CHECK_MSG(value.data()[k] == 1.0f,
                      "вес вентильной нормировки начинается не с единицы: "
                          << value.data()[k]);
      }
      ++checked;
    } else if (name.find("attention_norm") != std::string::npos ||
               name.find("mlp_norm") != std::string::npos) {
      // А у обычных нормировок при нулевом центре — ноль, как и положено.
      for (int64_t k = 0; k < value.numel(); ++k) {
        LLM_CHECK_MSG(value.data()[k] == 0.0f,
                      "вес обычной нормировки при нулевом центре начинается "
                      "не с нуля: "
                          << value.data()[k]);
      }
    }
  }
  // Непустота: вес вентильной нормировки обязан найтись, иначе цикл не
  // проверил ничего.
  LLM_CHECK_MSG(checked > 0,
                "вес вентильной нормировки не найден среди параметров");
}

LLM_TEST(Variants, HybridStackCacheMatchesFullRecompute) {
  // Главная проверка кэша состояния: генерация по одному токену с кэшем
  // обязана дать ПОБИТОВО то же, что полный пересчёт всего префикса на каждом
  // шаге. Та же форма проверки, что у KV-кэша, и здесь она закрывает сразу
  // две части состояния — матрицу дельта-правила и окно свёртки.
  //
  // Расхождение даже в последнем бите означало бы ошибку: кэш не приближает
  // вычисление, он лишь избавляет от его повторения.
  const ModelConfig config = hybrid_config();
  Model model(config, 55);
  llm::autograd::NoGradGuard no_grad;
  llm::nn::KvCache cache(config, 1);

  const std::vector<int32_t> ids = periodic_task(3, 0);
  const int64_t steps = 6;
  int64_t compared = 0;

  for (int64_t t = 0; t < steps; ++t) {
    const std::vector<int32_t> one(1, ids[static_cast<std::size_t>(t)]);
    const Var cached = model.forward_last(one, 1, 1, t, &cache);
    const std::vector<int32_t> prefix(ids.begin(),
                                      ids.begin() + static_cast<long>(t) + 1);
    const Var full = model.forward_last(prefix, 1, t + 1, 0, nullptr);
    LLM_CHECK(cached.value().shape() == full.value().shape());
    for (int64_t token = 0; token < config.vocab_size; ++token) {
      LLM_CHECK_MSG(cached.value()(0, token) == full.value()(0, token),
                    "кэш разошёлся с пересчётом на шаге "
                        << t << ", токен " << token << ": "
                        << cached.value()(0, token) << " против "
                        << full.value()(0, token));
      ++compared;
    }
  }
  // Сколько значений реально сверено: без счётчика проверка пуста при нулевом
  // числе шагов — формы сошлись бы как пустые, и цикл не выполнился бы.
  LLM_CHECK_EQ(compared, steps * config.vocab_size);
}

LLM_TEST(Variants, CacheRefusesSlotOfTheWrongKind) {
  // Слоты в кэше выделяются по виду слоя, и обращение к чужому отказывает.
  // Без этой проверки слой, прочитавший чужой слот, считал бы правдоподобную
  // чушь: формы у состояния и у ключей разные, но пустой тензор прошёл бы как
  // «состояния нет», то есть как нули.
  const ModelConfig config = hybrid_config();  // слой 0 линейный, слой 1 нет
  llm::nn::KvCache cache(config, 1);

  // У линейного слоя ключей и значений нет.
  const llm::Tensor keys = llm::Tensor::zeros(
      llm::Shape({1, config.n_kv_heads, 1, config.head_dim()}));
  llm::Tensor keys_view;
  llm::Tensor values_view;
  LLM_EXPECT_THROWS(cache.append(0, keys, keys, &keys_view, &values_view));

  // А у слоя обычного внимания нет состояния.
  LLM_EXPECT_THROWS(cache.linear_state(1));
  LLM_EXPECT_THROWS(cache.store_linear_state(1, llm::nn::LinearState()));

  // Непустота: правильные обращения обязаны проходить, иначе проверка ловила
  // бы что угодно.
  cache.append(1, keys, keys, &keys_view, &values_view);
  cache.linear_state(0);
}

LLM_TEST(Variants, HybridCacheResetClearsState) {
  // Сброс обязан обнулить состояние линейного слоя. У ключей со значениями
  // обнулять нечего — читается только записанный префикс, — а состояние
  // читается целиком, и оставленное от прошлого запроса подмешалось бы в
  // новый.
  const ModelConfig config = hybrid_config();
  Model model(config, 56);
  llm::autograd::NoGradGuard no_grad;

  const std::vector<int32_t> first(1, 3);
  const std::vector<int32_t> second(1, 7);

  llm::nn::KvCache fresh(config, 1);
  const Var expected = model.forward_last(second, 1, 1, 0, &fresh);

  llm::nn::KvCache used(config, 1);
  model.forward_last(first, 1, 1, 0, &used);
  used.reset();
  const Var after_reset = model.forward_last(second, 1, 1, 0, &used);

  for (int64_t token = 0; token < config.vocab_size; ++token) {
    LLM_CHECK_MSG(
        after_reset.value()(0, token) == expected.value()(0, token),
        "после сброса результат отличается от чистого кэша, токен " << token);
  }
}

LLM_TEST(Variants, FullAttentionPeriodPicksLastLayerOfEachGroup) {
  // Полным выбирается ПОСЛЕДНИЙ слой группы: (layer + 1) % period == 0.
  //
  // Это и есть содержательная часть разнородного стека, которую можно
  // проверить до появления самого линейного внимания. Развилка решается
  // арифметикой, а ошибка в ней — выбор первого слоя группы вместо последнего
  // — поставила бы веса чужих слоёв на свои места: модель собралась бы и
  // заработала.
  ModelConfig config = base_config();
  config.n_layers = 8;
  config.full_attention_period = 4;

  // Ожидаемое выписано руками: линейные везде, кроме слоёв 3 и 7.
  const bool full[8] = {false, false, false, true, false, false, false, true};
  for (int64_t layer = 0; layer < 8; ++layer) {
    const bool is_full =
        config.layer_kind(layer) == llm::nn::LayerKind::kAttention;
    LLM_CHECK_MSG(is_full == full[layer],
                  "слой " << layer << ": ожидалось "
                          << (full[layer] ? "полное" : "линейное")
                          << " внимание");
  }

  // Ноль означает, что все слои обычные, — поведение по умолчанию.
  ModelConfig uniform = base_config();
  uniform.n_layers = 8;
  for (int64_t layer = 0; layer < 8; ++layer) {
    LLM_CHECK(uniform.layer_kind(layer) == llm::nn::LayerKind::kAttention);
  }
}

LLM_TEST(Variants, FullAttentionPeriodRefusesImpossibleSchemes) {
  // Единица означала бы то же, что ноль: (layer + 1) % 1 == 0 верно всегда.
  // Два написания одного и того же расходятся молча — например, в сравнении
  // конфигураций.
  {
    ModelConfig config = base_config();
    config.full_attention_period = 1;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    ModelConfig config = base_config();
    config.full_attention_period = -2;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Период больше числа слоёв не оставил бы ни одного слоя обычного
    // внимания.
    ModelConfig config = base_config();
    config.n_layers = 2;
    config.full_attention_period = 4;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Голов значений должно быть кратно числу голов ключей: иначе размножать
    // запрос и ключ нечем.
    ModelConfig config = base_config();
    config.n_layers = 4;
    config.full_attention_period = 2;
    config.linear_key_heads = 3;
    config.linear_value_heads = 4;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Пустое окно свёртки.
    ModelConfig config = base_config();
    config.n_layers = 4;
    config.full_attention_period = 2;
    config.linear_conv_kernel = 0;
    LLM_EXPECT_THROWS(config.validate());
  }
}

LLM_TEST(Variants, FullAttentionPeriodIsPartOfConfigIdentity) {
  // Период меняет устройство стека целиком, поэтому выпадение его из сравнения
  // конфигураций означало бы, что load_checkpoint принимает снимок с другой
  // архитектурой. Здесь, в отличие от признаков-bool, сторож sizeof сработал:
  // поле целое, и размер структуры изменился.
  ModelConfig uniform = base_config();
  uniform.n_layers = 4;
  ModelConfig hybrid = uniform;
  hybrid.full_attention_period = 2;
  LLM_CHECK(!(uniform == hybrid));
  LLM_CHECK(uniform != hybrid);
}

LLM_TEST(Variants, AttentionGateCountsExtraQueryHalf) {
  // Вентиль удваивает проекцию запросов и больше ничего к числу параметров не
  // добавляет: ровно d_model * n_heads * head_dim на слой.
  ModelConfig plain = base_config();
  ModelConfig gated = plain;
  gated.attention_output_gate = true;

  Model plain_model(plain, 61);
  Model gated_model(gated, 61);

  const int64_t extra =
      plain.d_model * plain.n_heads * plain.head_dim() * plain.n_layers;
  LLM_CHECK_EQ(gated_model.parameter_count() - plain_model.parameter_count(),
               extra);
  // Подсчёт по конфигурации обязан совпасть с настоящим числом весов: иначе
  // одно из двух врёт, и неизвестно которое.
  LLM_CHECK_EQ(gated_model.parameter_count(), gated.parameter_count());
}

LLM_TEST(Variants, AttentionGateUsesSecondHalfOfEachHead) {
  // Решающая проверка раскладки проекции запросов.
  //
  // Обнуляем ВТОРУЮ половину каждой головы. Тогда вентиль — сигмоида нуля, то
  // есть ровно одна вторая, и выход внимания обязан стать половиной от
  // невентильного при тех же прочих весах. Половина в двоичной записи точна,
  // поэтому сравнение строгое по сути, а допуск оставлен только на порядок
  // суммирования в выходной проекции.
  //
  // Проверка различает именно половины. Если бы вентилем считалась первая,
  // обнуление второй убило бы сами запросы, и результат был бы не половиной, а
  // ничем на него не похожим. А если бы деление шло не по головам, а по всей
  // проекции целиком, запросы одних голов достались бы вентилям других.
  ModelConfig gated = base_config();
  gated.attention_output_gate = true;
  const ModelConfig plain = base_config();

  const int64_t heads = plain.n_heads;
  const int64_t hd = plain.head_dim();
  const int64_t d_model = plain.d_model;

  llm::Rng rng_a(31);
  llm::Rng rng_b(31);
  llm::nn::Attention with_gate(gated, &rng_a);
  llm::nn::Attention without(plain, &rng_b);

  std::vector<llm::nn::NamedParameter> gated_parameters;
  std::vector<llm::nn::NamedParameter> plain_parameters;
  with_gate.collect("attention", &gated_parameters);
  without.collect("attention", &plain_parameters);

  // Веса двух объектов разошлись бы сами: вентильная проекция тянет из
  // генератора вдвое больше чисел, и всё, что рисуется после неё, сдвигается.
  // Поэтому прочие веса копируются, а не берутся «из того же зерна».
  const char* const shared[] = {"attention.key.weight",
                                "attention.value.weight",
                                "attention.output.weight"};
  for (int i = 0; i < 3; ++i) {
    const llm::Tensor* from = find_weight(&gated_parameters, shared[i]);
    llm::Tensor* to = find_weight(&plain_parameters, shared[i]);
    LLM_CHECK(from->shape() == to->shape());
    for (int64_t k = 0; k < from->numel(); ++k) {
      to->data()[k] = from->data()[k];
    }
  }

  llm::Tensor* gated_query =
      find_weight(&gated_parameters, "attention.query.weight");
  llm::Tensor* plain_query =
      find_weight(&plain_parameters, "attention.query.weight");
  LLM_CHECK_EQ(gated_query->dim(1), 2 * heads * hd);
  LLM_CHECK_EQ(plain_query->dim(1), heads * hd);

  for (int64_t row = 0; row < d_model; ++row) {
    for (int64_t head = 0; head < heads; ++head) {
      for (int64_t i = 0; i < hd; ++i) {
        // Первая половина головы — сам запрос: её переносим в невентильную
        // проекцию, чтобы запросы у двух объектов совпали.
        (*plain_query)(row, head* hd + i) =
            (*gated_query)(row, head * 2 * hd + i);
        // Вторая половина — вентиль: её обнуляем, чтобы сигмоида дала 1/2.
        (*gated_query)(row, head * 2 * hd + hd + i) = 0.0f;
      }
    }
  }

  const llm::Tensor input = random_tensor(llm::Shape({1, 4, d_model}), 8301);
  const Var a = with_gate.forward(Var::constant(input), 0);
  const Var b = without.forward(Var::constant(input), 0);
  LLM_CHECK(a.value().shape() == b.value().shape());

  bool anything_nonzero = false;
  for (int64_t k = 0; k < a.value().numel(); ++k) {
    const float gated_value = a.value().data()[k];
    const float plain_value = b.value().data()[k];
    LLM_EXPECT_NEAR(gated_value, 0.5f * plain_value, 1e-5);
    if (std::fabs(plain_value) > 1e-4f) {
      anything_nonzero = true;
    }
  }
  // Непустота: невентильный выход обязан быть не нулевым, иначе равенство
  // «половина нуля есть нуль» прошло бы само собой.
  LLM_CHECK_MSG(anything_nonzero,
                "невентильный выход вышел нулевым — "
                "сравнивать не с чем");
}

LLM_TEST(Variants, AttentionGateAppliedBeforeOutputProjection) {
  // Проверка ПОРЯДКА: вентиль стоит до выходной проекции, а не после.
  //
  // Предыдущая проверка этого не различает, и это свойство, а не упущение:
  // выходная проекция линейна и без свободного члена, поэтому РАВНОМЕРНЫЙ
  // вентиль проходит через неё одинаково в любом порядке. Различает только
  // неравномерный.
  //
  // Устройство проверки. Вентиль делается почти ступенькой: у головы 0 он
  // большой положительный, у остальных — большой отрицательный, то есть
  // сигмоида даёт практически единицу и практически нуль. Тогда «вентиль до
  // проекции» равен проекции от выхода, где каналы всех голов, кроме нулевой,
  // занулены, — а это то же самое, что обнулить соответствующие СТРОКИ
  // выходной проекции и вентиль не включать вовсе. Вот с этим и сверяемся.
  //
  // Чтобы вентиль не зависел от данных, первый канал входа сделан единицей, а
  // вес вентиля ненулевым только в этой строке.
  ModelConfig gated = base_config();
  gated.attention_output_gate = true;
  const ModelConfig plain = base_config();

  const int64_t heads = plain.n_heads;
  const int64_t hd = plain.head_dim();
  const int64_t d_model = plain.d_model;

  llm::Rng rng_a(53);
  llm::Rng rng_b(53);
  llm::nn::Attention with_gate(gated, &rng_a);
  llm::nn::Attention reference(plain, &rng_b);

  std::vector<llm::nn::NamedParameter> gated_parameters;
  std::vector<llm::nn::NamedParameter> plain_parameters;
  with_gate.collect("attention", &gated_parameters);
  reference.collect("attention", &plain_parameters);

  const char* const shared[] = {"attention.key.weight",
                                "attention.value.weight"};
  for (int i = 0; i < 2; ++i) {
    const llm::Tensor* from = find_weight(&gated_parameters, shared[i]);
    llm::Tensor* to = find_weight(&plain_parameters, shared[i]);
    for (int64_t k = 0; k < from->numel(); ++k) {
      to->data()[k] = from->data()[k];
    }
  }

  llm::Tensor* gated_query =
      find_weight(&gated_parameters, "attention.query.weight");
  llm::Tensor* plain_query =
      find_weight(&plain_parameters, "attention.query.weight");
  const float kBig = 30.0f;  // sigmoid(30) и sigmoid(-30) неотличимы от 1 и 0
  for (int64_t row = 0; row < d_model; ++row) {
    for (int64_t head = 0; head < heads; ++head) {
      for (int64_t i = 0; i < hd; ++i) {
        (*plain_query)(row, head* hd + i) =
            (*gated_query)(row, head * 2 * hd + i);
        // Вентиль берётся только из первого канала входа, который равен
        // единице.
        const float gate_weight = row == 0 ? (head == 0 ? kBig : -kBig) : 0.0f;
        (*gated_query)(row, head * 2 * hd + hd + i) = gate_weight;
      }
    }
  }

  // Выходная проекция: у эталона обнуляются строки тех каналов, которые вентиль
  // закрывает. Строка веса — это входной канал, потому что вес лежит как
  // (вход, выход).
  llm::Tensor* gated_output =
      find_weight(&gated_parameters, "attention.output.weight");
  llm::Tensor* plain_output =
      find_weight(&plain_parameters, "attention.output.weight");
  for (int64_t channel = 0; channel < d_model; ++channel) {
    const bool open = channel < hd;  // каналы головы 0
    for (int64_t column = 0; column < d_model; ++column) {
      (*plain_output)(channel, column) =
          open ? (*gated_output)(channel, column) : 0.0f;
    }
  }

  llm::Tensor input = random_tensor(llm::Shape({1, 4, d_model}), 8302);
  for (int64_t step = 0; step < 4; ++step) {
    input(0, step, 0) = 1.0f;
  }

  const Var a = with_gate.forward(Var::constant(input), 0);
  const Var b = reference.forward(Var::constant(input), 0);
  LLM_CHECK(a.value().shape() == b.value().shape());

  bool anything_nonzero = false;
  for (int64_t k = 0; k < a.value().numel(); ++k) {
    LLM_EXPECT_NEAR(a.value().data()[k], b.value().data()[k], 1e-5);
    if (std::fabs(b.value().data()[k]) > 1e-4f) {
      anything_nonzero = true;
    }
  }
  // Непустота: эталон обязан быть не нулевым, иначе сходятся два нуля.
  LLM_CHECK_MSG(anything_nonzero, "эталон вышел нулевым — сравнивать нечего");
}

LLM_TEST(Variants, AttentionSinkWithHugeValueTurnsTheHeadOff) {
  // Самое наглядное свойство стока: при большом стоке вся масса строки уходит
  // в него, вероятности ключей обращаются почти в нуль, и внимание отдаёт
  // почти нуль. То есть голове РАЗРЕШЕНО не смотреть никуда — ради этого приём
  // и сделан.
  //
  // Проверяется этим вся обвязка сразу: что скаляр дошёл до ядра, что он попал
  // в знаменатель и что его столбец из выхода выброшен. Если бы столбец стока
  // оставался в выходе, выход был бы не нулевым, а содержал бы единицу в
  // лишней позиции.
  ModelConfig config = base_config();
  config.attention_sinks = true;
  config.validate();

  llm::Rng rng(8811);
  llm::nn::Attention attention(config, &rng);
  std::vector<llm::nn::NamedParameter> parameters;
  attention.collect("attention", &parameters);
  llm::Tensor* sinks = find_weight(&parameters, "attention.sinks");
  LLM_CHECK_EQ(sinks->numel(), config.n_heads);

  const llm::Tensor input =
      random_tensor(llm::Shape({1, 6, config.d_model}), 8812);

  for (int64_t head = 0; head < config.n_heads; ++head) {
    sinks->data()[head] = -30.0f;
  }
  const Var open = attention.forward(Var::constant(input), 0);
  for (int64_t head = 0; head < config.n_heads; ++head) {
    sinks->data()[head] = 30.0f;
  }
  const Var shut = attention.forward(Var::constant(input), 0);

  bool open_is_nonzero = false;
  for (int64_t k = 0; k < shut.value().numel(); ++k) {
    // exp(-30) против суммы единиц — масса ключей меньше 1e-12, и выход
    // внимания оказывается нулём в пределах float.
    LLM_CHECK_MSG(std::fabs(shut.value().data()[k]) < 1e-6f,
                  "при большом стоке выход внимания не нулевой: "
                      << shut.value().data()[k]);
    if (std::fabs(open.value().data()[k]) > 1e-3f) {
      open_is_nonzero = true;
    }
  }
  // Сторож непустоты: при малом стоке выход обязан быть НЕ нулевым, иначе
  // проверка выше проходила бы у внимания, которое всегда отдаёт нуль.
  LLM_CHECK_MSG(open_is_nonzero,
                "при малом стоке выход тоже нулевой — проверять нечего");
}

LLM_TEST(Variants, SinksAddOneScalarPerQueryHead) {
  // Параметров ровно по числу голов ЗАПРОСОВ на каждый слой внимания — не
  // ключей и не kv. Проверяется и формула подсчёта, и то, что параметр
  // действительно собран: подсчёт, расходящийся со списком, означает либо
  // потерянный в чекпоинте тензор, либо посчитанный дважды.
  ModelConfig plain = base_config();
  ModelConfig with_sinks = plain;
  with_sinks.attention_sinks = true;
  with_sinks.validate();
  LLM_CHECK_EQ(with_sinks.parameter_count() - plain.parameter_count(),
               plain.n_heads * plain.n_layers);
  // Головы ключей вдвое меньше голов запросов — иначе равенство выше не
  // различало бы эти два числа.
  LLM_CHECK(plain.n_kv_heads != plain.n_heads);

  Model model(with_sinks, 61);
  LLM_CHECK_EQ(model.parameter_count(), with_sinks.parameter_count());
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  int64_t found = 0;
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find(".sinks") != std::string::npos) {
      LLM_CHECK_EQ(params[i].value->value().numel(), with_sinks.n_heads);
      ++found;
    }
  }
  LLM_CHECK_EQ(found, with_sinks.n_layers);
}

LLM_TEST(Variants, SinksArePartOfConfigIdentityAndRefusedByForeignLayout) {
  // Признак меняет ЧИСЛО параметров, поэтому выпадение его из сравнения
  // конфигураций означало бы принятый молча чекпоинт не от этой модели.
  // Сторож sizeof его не поймал — bool лёг в зазор выравнивания, размер
  // остался 288.
  ModelConfig plain = base_config();
  ModelConfig with_sinks = plain;
  with_sinks.attention_sinks = true;
  LLM_CHECK(!(plain == with_sinks));
  LLM_CHECK(plain != with_sinks);

  // Чужая раскладка отвергает: лишнего тензора на слой в ней нет, и чужой код
  // нормировал бы строку внимания на единицу.
  with_sinks.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(with_sinks));
  LLM_CHECK(!llm::serialize::hf_config_json(plain).empty());
}

LLM_TEST(Variants, AttentionSoftcapMatchesAHandWrittenReference) {
  // Полный пересчёт внимания с мягким пределом по независимой записи формулы.
  // Только так видно ВСЮ обвязку сразу: что масштаб ушёл в ограничение, что
  // предел стоит до маски, и что сам предел тот, который задан.
  //
  // Условия выбраны так, чтобы эталон был коротким: одна голова, позиции без
  // поворота, нормировки запросов с ключами нет. Иначе в эталон пришлось бы
  // переписать ещё и RoPE, и проверка перестала бы говорить про предел.
  ModelConfig config = base_config();
  config.n_heads = 1;
  config.n_kv_heads = 1;
  config.position = PositionKind::kNone;
  const float cap = 1.5f;
  config.attn_logit_softcap = cap;
  config.validate();

  const int64_t d_model = config.d_model;
  const int64_t hd = config.head_dim();
  const int64_t seq = 5;

  llm::Rng rng(7711);
  llm::nn::Attention attention(config, &rng);
  std::vector<llm::nn::NamedParameter> parameters;
  attention.collect("attention", &parameters);
  const llm::Tensor* wq = find_weight(&parameters, "attention.query.weight");
  const llm::Tensor* wk = find_weight(&parameters, "attention.key.weight");
  const llm::Tensor* wv = find_weight(&parameters, "attention.value.weight");
  const llm::Tensor* wo = find_weight(&parameters, "attention.output.weight");

  // Вход делается заметно большим: при начальном разбросе 0.02 оценки
  // внимания сами по себе малы, предел их не трогал бы вовсе, и проверка
  // прошла бы и у кода без предела. Множитель подобран так, чтобы ограничение
  // работало — ниже стоит сторож, который это проверяет.
  llm::Tensor input = random_tensor(llm::Shape({1, seq, d_model}), 7712);
  for (int64_t k = 0; k < input.numel(); ++k) {
    input.data()[k] *= 60.0f;
  }

  const Var actual = attention.forward(Var::constant(input), 0);

  // --- эталон, в double ---
  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  std::vector<std::vector<double>> q(seq, std::vector<double>(hd, 0.0));
  std::vector<std::vector<double>> key(seq, std::vector<double>(hd, 0.0));
  std::vector<std::vector<double>> value(seq, std::vector<double>(hd, 0.0));
  for (int64_t position = 0; position < seq; ++position) {
    for (int64_t out = 0; out < hd; ++out) {
      for (int64_t in = 0; in < d_model; ++in) {
        const double x = input(0, position, in);
        q[position][out] += x * (*wq)(in, out);
        key[position][out] += x * (*wk)(in, out);
        value[position][out] += x * (*wv)(in, out);
      }
    }
  }

  bool anything_capped = false;
  std::vector<std::vector<double>> mixed(seq, std::vector<double>(hd, 0.0));
  for (int64_t i = 0; i < seq; ++i) {
    // Оценки, масштаб, предел — в этом порядке. Маска идёт ПОСЛЕ: строка
    // обрывается на j > i, и ограниченные значения закрытых позиций в сумму
    // не входят вовсе.
    std::vector<double> logit(i + 1, 0.0);
    for (int64_t j = 0; j <= i; ++j) {
      double dot = 0.0;
      for (int64_t d = 0; d < hd; ++d) {
        dot += q[i][d] * key[j][d];
      }
      const double scaled = dot * scale;
      logit[j] = cap * std::tanh(scaled / cap);
      if (std::fabs(scaled) > 2.0 * cap) {
        anything_capped = true;
      }
    }
    double maximum = logit[0];
    for (int64_t j = 1; j <= i; ++j) {
      maximum = std::max(maximum, logit[j]);
    }
    double total = 0.0;
    for (int64_t j = 0; j <= i; ++j) {
      logit[j] = std::exp(logit[j] - maximum);
      total += logit[j];
    }
    for (int64_t j = 0; j <= i; ++j) {
      const double weight = logit[j] / total;
      for (int64_t d = 0; d < hd; ++d) {
        mixed[i][d] += weight * value[j][d];
      }
    }
  }
  // Сторож: ограничение обязано было сработать, иначе сверяются два почти
  // линейных преобразования и предел здесь ни при чём.
  LLM_CHECK_MSG(anything_capped,
                "ни одна оценка не вышла за предел — проверка вырождена");

  // Порог снят: наибольшее расхождение с эталоном вышло 2.6e-05 — это
  // абсолютная погрешность своего тангенса (1.8e-07), умноженная на предел и
  // прошедшая через softmax и две матрицы.
  bool anything_nonzero = false;
  for (int64_t position = 0; position < seq; ++position) {
    for (int64_t out = 0; out < d_model; ++out) {
      double expected = 0.0;
      for (int64_t d = 0; d < hd; ++d) {
        expected += mixed[position][d] * (*wo)(d, out);
      }
      LLM_CHECK_MSG(
          std::fabs(actual.value()(0, position, out) - expected) < 1e-4,
          "позиция " << position << ", канал " << out << ": вышло "
                     << actual.value()(0, position, out) << ", эталон "
                     << expected);
      if (std::fabs(expected) > 1e-3) {
        anything_nonzero = true;
      }
    }
  }
  LLM_CHECK_MSG(anything_nonzero, "эталон вышел нулевым — сравнивать нечего");
}

LLM_TEST(Variants, AttentionSoftcapScalesBeforeTheLimitNotAfter) {
  // Отдельная проверка ПОРЯДКА, и она нужна помимо эталона выше: та сверяет
  // числа целиком, а эта называет свойство, из-за которого порядок
  // существенен.
  //
  // Устройство. Предел применяется к УЖЕ отмасштабированным оценкам, поэтому
  // выход ограничения лежит в (-cap, cap) независимо от размерности головы, а
  // выход внимания после softmax — это выпуклая комбинация значений. Если же
  // масштаб применить ПОСЛЕ предела, ограниченные логиты окажутся в
  // (-cap * scale, cap * scale), то есть при head_dim = 16 в четыре раза
  // теснее, softmax станет почти равномерным, и выход поедет к среднему
  // значений.
  //
  // Различить это можно так: при большом входе и малом пределе правильный
  // порядок даёт ПОЧТИ ОДНОЗНАЧНЫЙ выбор там, где разница оценок велика, а
  // неправильный — почти равномерный. Мерой служит относительная энтропия
  // внимания из телеметрии: она у правильного порядка заметно меньше.
  ModelConfig config = base_config();
  config.n_heads = 1;
  config.n_kv_heads = 1;
  config.position = PositionKind::kNone;
  config.attn_logit_softcap = 4.0f;
  config.validate();

  llm::Rng rng(7721);
  llm::nn::Attention attention(config, &rng);
  llm::Tensor input = random_tensor(llm::Shape({1, 8, config.d_model}), 7722);
  for (int64_t k = 0; k < input.numel(); ++k) {
    input.data()[k] *= 60.0f;
  }
  llm::nn::ForwardStats stats;
  attention.forward(Var::constant(input), 0, nullptr, 0, &stats);
  LLM_CHECK(!stats.attention_entropy.empty());
  const float entropy = stats.attention_entropy[0];

  // Порог снят измерением обоих порядков: при правильном относительная
  // энтропия вышла 0.5467, при масштабе после предела — 0.8460. Граница
  // посередине.
  LLM_CHECK_MSG(entropy < 0.70f, "относительная энтропия внимания "
                                     << entropy
                                     << " — ограничение "
                                        "применено не к "
                                        "отмасштабированным "
                                        "оценкам");
}

LLM_TEST(Variants, FinalSoftcapSquashesEveryLogitBeforeTheLoss) {
  // Предел выходных логитов проверяется двумя способами сразу.
  //
  // Первый: ни один логит не выходит за предел. Сторож непустоты к нему —
  // та же модель без предела, у которой логиты за эту границу выходят.
  //
  // Второй, и он сильнее: при пределе, стремящемся к нулю, все логиты
  // обращаются в почти нуль, то есть предсказание становится равномерным, а
  // потеря — логарифмом размера словаря. Это точное число, и оно показывает,
  // что предел применён ДО потери, а не после или мимо.
  ModelConfig capped = base_config();
  capped.final_logit_softcap = 2.0f;
  capped.validate();
  ModelConfig plain = base_config();

  const std::vector<int32_t> ids = random_ids(6, plain.vocab_size, 7731);

  Model with_cap(capped, 44);
  Model without(plain, 44);
  // Таблица эмбеддингов разгоняется, иначе логиты малы сами по себе и предел
  // 2.0 не трогал бы ничего.
  const auto scatter = [](Model* model) {
    std::vector<llm::nn::NamedParameter> params = model->parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      llm::Tensor& value = params[i].value->value();
      for (int64_t k = 0; k < value.numel(); ++k) {
        value.data()[k] *= 30.0f;
      }
    }
  };
  scatter(&with_cap);
  scatter(&without);

  const Var capped_logits = with_cap.forward(ids, 1, 6);
  const Var plain_logits = without.forward(ids, 1, 6);
  bool anything_past_the_limit = false;
  for (int64_t k = 0; k < capped_logits.value().numel(); ++k) {
    LLM_CHECK_MSG(
        std::fabs(capped_logits.value().data()[k]) <= 2.0f,
        "логит " << capped_logits.value().data()[k] << " вышел за предел");
    if (std::fabs(plain_logits.value().data()[k]) > 2.0f) {
      anything_past_the_limit = true;
    }
  }
  // Сторож: без предела логиты обязаны за него выходить, иначе проверка
  // прошла бы и у кода, который предел не применяет вовсе.
  LLM_CHECK_MSG(anything_past_the_limit,
                "без предела логиты и так уложились в него — проверять нечего");

  // Предел, стремящийся к нулю: потеря обязана стать логарифмом словаря.
  ModelConfig flattened = base_config();
  flattened.final_logit_softcap = 1e-6f;
  flattened.validate();
  Model flat(flattened, 44);
  scatter(&flat);
  const Var loss = flat.loss(ids, 1, 6);
  const double uniform = std::log(static_cast<double>(flattened.vocab_size));
  LLM_EXPECT_NEAR(loss.value().data()[0], uniform, 1e-4);
}

LLM_TEST(Variants, SoftcapIsPartOfConfigIdentityAndRefusals) {
  // Пределы два, и каждый проверяется отдельно: в сравнении конфигураций они
  // лежат двумя слагаемыми, и выпадение любого из них делает чекпоинт с
  // другим пределом принятым молча. Сторож sizeof тут бесполезен —
  // размер изменился, но от выпадения слагаемого он не защищает.
  ModelConfig plain = base_config();

  ModelConfig attention_capped = plain;
  attention_capped.attn_logit_softcap = 50.0f;
  LLM_CHECK(!(plain == attention_capped));
  LLM_CHECK(plain != attention_capped);

  ModelConfig final_capped = plain;
  final_capped.final_logit_softcap = 30.0f;
  LLM_CHECK(!(plain == final_capped));
  LLM_CHECK(plain != final_capped);

  // И два разных предела — тоже разные конфигурации, по каждому полю
  // отдельно.
  ModelConfig other_attention = attention_capped;
  other_attention.attn_logit_softcap = 20.0f;
  LLM_CHECK(attention_capped != other_attention);
  ModelConfig other_final = final_capped;
  other_final.final_logit_softcap = 20.0f;
  LLM_CHECK(final_capped != other_final);

  // Отрицательный предел отвергается: тангенс нечётен, и знак предела молча
  // ничего не менял бы.
  ModelConfig negative = plain;
  negative.attn_logit_softcap = -50.0f;
  LLM_EXPECT_THROWS(negative.validate());
  ModelConfig negative_final = plain;
  negative_final.final_logit_softcap = -1.0f;
  LLM_EXPECT_THROWS(negative_final.validate());

  // Бесконечный — тоже: cap * tanh(x / cap) при бесконечном пределе даёт
  // 0 * inf, то есть NaN на всех логитах сразу.
  ModelConfig infinite = plain;
  infinite.attn_logit_softcap = std::numeric_limits<float>::infinity();
  LLM_EXPECT_THROWS(infinite.validate());
  ModelConfig infinite_final = plain;
  infinite_final.final_logit_softcap = std::numeric_limits<float>::infinity();
  LLM_EXPECT_THROWS(infinite_final.validate());
}

LLM_TEST(Variants, SoftcapIsRefusedByForeignLayout) {
  // Пределы — поля Gemma 2, и в описании llama или qwen их негде назвать.
  // Молча потерять предел значило бы отдать модель, которая у чужого кода
  // считает логиты без ограничения.
  ModelConfig attention_capped = base_config();
  attention_capped.attn_logit_softcap = 50.0f;
  attention_capped.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(attention_capped));

  ModelConfig final_capped = base_config();
  final_capped.final_logit_softcap = 30.0f;
  final_capped.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(final_capped));

  // Сторож непустоты: без пределов та же конфигурация записывается.
  LLM_CHECK(!llm::serialize::hf_config_json(base_config()).empty());
}

LLM_TEST(Variants, AttentionGateIsPartOfConfigIdentity) {
  // Признак меняет ФОРМУ проекции запросов, поэтому выпадение его из сравнения
  // конфигураций страшнее прочих: load_checkpoint принял бы снимок, у которого
  // проекция вдвое шире или вдвое уже. Сторож sizeof его не поймал — пятый
  // bool лёг в зазор выравнивания.
  ModelConfig plain = base_config();
  ModelConfig gated = plain;
  gated.attention_output_gate = true;
  LLM_CHECK(!(plain == gated));
  LLM_CHECK(plain != gated);
}

LLM_TEST(Variants, ZeroCenteredNormStartsAsIdentity) {
  // Две модели с одним зерном: одна с обычным весом нормировки, другая с
  // нулевым центром. На старте обе нормировки тождественны — единица против
  // (1 + 0), — поэтому логиты обязаны совпасть ПОБИТОВО.
  //
  // Проверка сильнее, чем кажется. Она разом ловит перепутанное стартовое
  // значение (ноль вместо единицы или наоборот), забытый признак в любом из
  // трёх мест, где нормировка вызывается, и сдвиг потока случайных чисел:
  // Tensor::full генератор не трогает, и если бы тронул, веса разошлись бы.
  ModelConfig ordinary = base_config();
  ordinary.qk_norm = true;

  ModelConfig centered = ordinary;
  centered.zero_centered_norm = true;

  Model plain(ordinary, 4242);
  Model shifted(centered, 4242);

  const std::vector<int32_t> ids = periodic_task(3, 0);
  const Var a = plain.forward(ids, 2, 8);
  const Var b = shifted.forward(ids, 2, 8);
  LLM_CHECK(a.value().shape() == b.value().shape());
  for (int64_t position = 0; position < 2 * 8; ++position) {
    const int64_t item = position / 8;
    const int64_t step = position % 8;
    for (int64_t token = 0; token < ordinary.vocab_size; ++token) {
      LLM_CHECK_MSG(
          a.value()(item, step, token) == b.value()(item, step, token),
          "логиты разошлись в (" << item << ", " << step << ", " << token
                                 << "): " << a.value()(item, step, token)
                                 << " против " << b.value()(item, step, token));
    }
  }
}

LLM_TEST(Variants, ZeroCenteredNormWeightsStartAtZero) {
  // Стартовое значение веса — наблюдаемый факт, а не намерение: при нулевом
  // центре он обязан быть нулём, иначе модель начинает с удвоенного масштаба
  // на каждой нормировке и ничем этого не выдаёт.
  ModelConfig config = base_config();
  config.qk_norm = true;
  config.zero_centered_norm = true;
  Model model(config, 77);

  int64_t norms_seen = 0;
  const std::vector<llm::nn::NamedParameter> parameters = model.parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const std::string& name = parameters[i].name;
    const bool is_norm = name.find("norm") != std::string::npos;
    if (!is_norm) {
      continue;
    }
    ++norms_seen;
    const llm::Tensor& value = parameters[i].value->value();
    for (int64_t k = 0; k < value.numel(); ++k) {
      LLM_CHECK_MSG(
          value.data()[k] == 0.0f,
          "вес " << name << " начинается не с нуля: " << value.data()[k]);
    }
  }
  // Непустота: имена нормировок обязаны найтись, иначе цикл не проверил
  // ничего и тест прошёл бы на модели вообще без нормировок.
  LLM_CHECK_MSG(
      norms_seen >= 2 * config.n_layers,
      "нашлось всего " << norms_seen << " весов нормировок — проверять нечего");
}

LLM_TEST(Variants, ZeroCenteredNormIsPartOfConfigIdentity) {
  // Признак обязан участвовать в сравнении конфигураций. Проверка стоит
  // отдельным тестом, потому что сторож sizeof(ModelConfig) этого поля НЕ
  // поймал: четвёртый bool лёг в зазор выравнивания, размер не изменился, и
  // сборка не остановилась. Если бы признак выпал из operator==,
  // load_checkpoint принял бы чужой снимок: формы и имена весов сошлись бы
  // полностью.
  ModelConfig ordinary = base_config();
  ModelConfig centered = ordinary;
  centered.zero_centered_norm = true;
  LLM_CHECK(!(ordinary == centered));
  LLM_CHECK(ordinary != centered);
}

LLM_TEST(Variants, ZeroCenteredNormRejectedWithLayerNorm) {
  // У LayerNorm свободный член есть и так, и признак там не делал бы ничего —
  // то есть молча ничего. Такое принимать нельзя.
  ModelConfig config = base_config();
  config.norm = llm::nn::NormKind::kLayerNorm;
  config.zero_centered_norm = true;
  LLM_EXPECT_THROWS(config.validate());
}

LLM_TEST(Variants, ZLossKeepsLogitsNearZero) {
  // Softmax не меняется от добавления константы ко всем логитам строки,
  // поэтому без штрафа они свободно уезжают от нуля целой группой. Штраф
  // возвращает их обратно, почти не трогая разности — то есть предсказания.
  const std::vector<int32_t> ids = periodic_task(3, 0);

  float drift[2] = {0.0f, 0.0f};
  for (int mode = 0; mode < 2; ++mode) {
    ModelConfig config = base_config();
    config.z_loss_coef = mode == 1 ? 1e-2f : 0.0f;

    Model model(config, 67);
    llm::train::overfit_batch(&model, ids, 2, 8, 150, 3e-3f);

    // Логарифм суммы экспонент — это и есть то, что штрафуется.
    const Var logits = model.forward(ids, 2, 8);
    const llm::Tensor flat = logits.value().contiguous().reshape(
        llm::Shape({2 * 8, config.vocab_size}));
    drift[mode] = *llm::ops::z_loss(flat).data();
  }

  // Проверка на непустоту: без штрафа дрейф обязан быть заметным, иначе
  // сравнивать нечего и следующее условие выполнялось бы само собой.
  LLM_CHECK_MSG(drift[0] > 5.0f, "без штрафа логиты почти не уехали ("
                                     << drift[0]
                                     << ") — сравнивать с чем-то нечего");

  // Порог по величине, а не только по направлению. Условие drift[1] < drift[0]
  // проверяет знак разности и больше ничего: ослабление штрафа в сто раз —
  // скажем, лишний множитель там, где коэффициент применяется, при неизменной
  // формуле градиента — направление сохраняет, и такая правка проходила мимо
  // всего набора тестов. Проверено порчей, а не рассуждением.
  //
  // Множитель 0.7 подобран замером: отношение здесь 0.449 (41.7 против 18.7),
  // так что запас до порога полуторакратный, а стократное ослабление, дающее
  // отношение около единицы, ловится.
  LLM_CHECK_MSG(drift[1] < drift[0] * 0.7f,
                "штраф ослабил дрейф логитов слишком мало: без него "
                    << drift[0] << ", с ним " << drift[1] << ", отношение "
                    << drift[1] / drift[0]);
}

LLM_TEST(Variants, ZLossDoesNotRuinPredictions) {
  // Штраф обязан двигать логиты как группу, а не менять их разности: иначе он
  // мешал бы обучению, а не помогал.
  const std::vector<int32_t> ids = periodic_task(3, 0);
  ModelConfig config = base_config();
  config.z_loss_coef = 1e-3f;

  Model model(config, 71);
  const std::vector<float> history =
      llm::train::overfit_batch(&model, ids, 2, 8, 200, 3e-3f);
  LLM_CHECK_MSG(history.back() < 0.2f, "со штрафом модель перестала обучаться: "
                                           << history.front() << " -> "
                                           << history.back());
}

LLM_TEST(Variants, GradZLoss) {
  const auto fn = [](const std::vector<Var>& v) {
    return llm::autograd::z_loss(v[0]);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 5}), 90)}));
}

LLM_TEST(Variants, GradLayerNorm) {
  const auto fn = [](const std::vector<Var>& v) {
    return weighted_sum(llm::autograd::layer_norm(v[0], v[1], v[2], 1e-5f), 80);
  };
  LLM_EXPECT_GRADCHECK(
      fn, std::vector<llm::Tensor>({random_tensor(llm::Shape({3, 6}), 81),
                                    random_tensor(llm::Shape({6}), 82),
                                    random_tensor(llm::Shape({6}), 83)}));
}

LLM_TEST(Variants, LayerNormCentersAndScales) {
  // После LayerNorm с единичным весом и нулевым сдвигом каждая строка обязана
  // иметь нулевое среднее и единичную дисперсию — это и отличает её от
  // RMSNorm, которая среднее не трогает.
  const llm::Tensor input = random_tensor(llm::Shape({4, 16}), 84, -3.0f, 5.0f);
  const llm::Tensor weight = llm::Tensor::full(llm::Shape({16}), 1.0f);
  const llm::Tensor bias = llm::Tensor::zeros(llm::Shape({16}));
  const llm::Tensor result = llm::ops::layer_norm(input, weight, bias, 1e-6f);

  for (int64_t row = 0; row < 4; ++row) {
    double sum = 0.0;
    double sum_squares = 0.0;
    for (int64_t i = 0; i < 16; ++i) {
      sum += result(row, i);
      sum_squares += static_cast<double>(result(row, i)) * result(row, i);
    }
    LLM_EXPECT_NEAR(sum / 16.0, 0.0, 1e-6);
    LLM_EXPECT_NEAR(sum_squares / 16.0, 1.0, 1e-5);
  }
}

LLM_TEST(Variants, QwenPresetIsComparableToTinyAndKeepsTheirRatios) {
  // Пресет в архитектуре Qwen3.5. Проверяется два разных утверждения, и оба
  // важны.
  //
  // Первое: он сравним с tiny. Если размеры разойдутся, сравнение двух
  // прогонов начнёт отвечать сразу на два вопроса — что даёт архитектура и
  // что даёт размер, — и разделить их будет нечем.
  //
  // Второе: соотношения размерностей линейного внимания воспроизводят их, а
  // не переписаны числами. У Qwen3.5 при d_model 4096 стоит 16 голов ключей
  // по 128 и 32 головы значений по 128 (configuration_qwen3_5.py:100-104),
  // то есть голов ключей столько же, сколько голов внимания, голов значений
  // вдвое больше, размерность головы вдвое меньше, k_dim это половина
  // d_model, а v_dim — целое d_model. Проверка записана соотношениями именно
  // поэтому: по ней видно, откуда взялись числа.
  const ModelConfig qwen = ModelConfig::by_name("qwen");
  const ModelConfig tiny = ModelConfig::tiny();
  qwen.validate();

  LLM_CHECK(qwen == ModelConfig::qwen());

  // Сравнимость: всё, кроме ширины FFN, совпадает.
  LLM_CHECK_EQ(qwen.vocab_size, tiny.vocab_size);
  LLM_CHECK_EQ(qwen.d_model, tiny.d_model);
  LLM_CHECK_EQ(qwen.n_layers, tiny.n_layers);
  LLM_CHECK_EQ(qwen.n_heads, tiny.n_heads);
  LLM_CHECK_EQ(qwen.n_kv_heads, tiny.n_kv_heads);
  LLM_CHECK_EQ(qwen.max_seq_len, tiny.max_seq_len);
  LLM_CHECK_EQ(qwen.tie_embeddings, tiny.tie_embeddings);

  const int64_t difference = qwen.parameter_count() - tiny.parameter_count();
  const double relative =
      static_cast<double>(difference < 0 ? -difference : difference) /
      static_cast<double>(tiny.parameter_count());
  LLM_CHECK_MSG(relative < 0.01, "параметров у qwen "
                                     << qwen.parameter_count() << ", у tiny "
                                     << tiny.parameter_count()
                                     << " — расхождение " << relative * 100.0
                                     << "%, сравнивать нельзя");
  // Сторож непустоты: ширина FFN обязана ОТЛИЧАТЬСЯ, иначе совпадение числа
  // параметров означало бы, что линейные слои ничего лишнего не стоят, — то
  // есть что развилки не включены.
  LLM_CHECK_MSG(qwen.ffn_hidden != tiny.ffn_hidden,
                "ширина FFN совпала с tiny: лишняя стоимость линейных слоёв "
                "ничем не оплачена");

  // Развилки семейства.
  LLM_CHECK(qwen.qk_norm);
  LLM_CHECK(qwen.zero_centered_norm);
  LLM_CHECK(qwen.attention_output_gate);
  LLM_CHECK_EQ(qwen.full_attention_period, static_cast<int64_t>(4));

  // Схема слоёв: полным оказывается последний слой группы.
  LLM_CHECK(qwen.layer_kind(0) == llm::nn::LayerKind::kLinearAttention);
  LLM_CHECK(qwen.layer_kind(1) == llm::nn::LayerKind::kLinearAttention);
  LLM_CHECK(qwen.layer_kind(2) == llm::nn::LayerKind::kLinearAttention);
  LLM_CHECK(qwen.layer_kind(3) == llm::nn::LayerKind::kAttention);

  // Соотношения, прочитанные у них.
  LLM_CHECK_EQ(qwen.linear_k_heads(), qwen.n_heads);
  LLM_CHECK_EQ(qwen.linear_v_heads(), 2 * qwen.n_heads);
  LLM_CHECK_EQ(qwen.linear_k_head_dim(), qwen.head_dim() / 2);
  LLM_CHECK_EQ(qwen.linear_v_head_dim(), qwen.head_dim() / 2);
  LLM_CHECK_EQ(qwen.linear_k_dim(), qwen.d_model / 2);
  LLM_CHECK_EQ(qwen.linear_v_dim(), qwen.d_model);
  // Четверть размерности головы — их partial_rotary_factor.
  LLM_CHECK_EQ(qwen.rope_rotary_dim, qwen.head_dim() / 4);
  LLM_CHECK_EQ(qwen.linear_conv_kernel, static_cast<int64_t>(4));

  // И он работает: прямой проход даёт конечные логиты нужной формы.
  Model model(qwen, 4242);
  const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8};
  const llm::Tensor logits = model.forward(ids, 2, 4).value();
  LLM_CHECK(logits.shape() == llm::Shape({2, 4, qwen.vocab_size}));
  for (int64_t i = 0; i < logits.numel(); ++i) {
    LLM_CHECK_MSG(std::isfinite(logits.data()[i]),
                  "логит " << i << " не конечен");
  }
}

LLM_TEST(Variants, HeadDimIsIndependentOfModelWidth) {
  // Размерность головы задаётся самостоятельно, и тогда n_heads * head_dim не
  // совпадает с d_model. Проверяется именно это следствие: выходная проекция
  // внимания перестаёт быть КВАДРАТНОЙ — вход у неё n_heads * head_dim, выход
  // d_model.
  //
  // Это и есть место, где ошибка молчит при совпадении: у Llama обе стороны
  // равны d_model, и перепутать вход с выходом нельзя. Стоит их развести — и
  // проверка размеров заговорит, но только если перепутали; а если взяли
  // d_model с обеих сторон, модель просто не соберётся. Поэтому здесь
  // проверяется не отказ, а ЧИСЛО параметров: оно единственное отличает
  // «посчитали по n_heads * head_dim» от «посчитали по d_model».
  ModelConfig derived = base_config();  // d_model 16, 4 головы, то есть 4
  LLM_CHECK_EQ(derived.head_dim(), static_cast<int64_t>(4));
  LLM_CHECK_EQ(derived.attention_dim(), derived.d_model);

  ModelConfig wide = derived;
  wide.attention_head_dim = 8;
  wide.validate();
  LLM_CHECK_EQ(wide.head_dim(), static_cast<int64_t>(8));
  LLM_CHECK_EQ(wide.attention_dim(), static_cast<int64_t>(32));
  LLM_CHECK(wide.attention_dim() != wide.d_model);

  // Подсчёт по конфигурации обязан совпасть с настоящим числом весов. Если бы
  // выходная проекция осталась d_model x d_model, разошлись бы именно здесь.
  Model wide_model(wide, 11);
  LLM_CHECK_EQ(wide_model.parameter_count(), wide.parameter_count());

  Model derived_model(derived, 11);
  LLM_CHECK_EQ(derived_model.parameter_count(), derived.parameter_count());

  // Прирост считается руками: на каждый слой проекции Q, K, V и O становятся
  // шире вдвое, потому что размерность головы вдвое больше.
  const int64_t d = derived.d_model;
  const int64_t grew =
      derived.n_layers * (d * (wide.attention_dim() - derived.attention_dim()) +
                          2 * d * (wide.kv_dim() - derived.kv_dim()) +
                          d * (wide.attention_dim() - derived.attention_dim()));
  LLM_CHECK_EQ(wide_model.parameter_count() - derived_model.parameter_count(),
               grew);

  // И в другую сторону: меньше деления.
  ModelConfig narrow = derived;
  narrow.attention_head_dim = 2;
  narrow.validate();
  LLM_CHECK_EQ(narrow.attention_dim(), static_cast<int64_t>(8));
  Model narrow_model(narrow, 11);
  LLM_CHECK_EQ(narrow_model.parameter_count(), narrow.parameter_count());
  LLM_CHECK(narrow_model.parameter_count() < derived_model.parameter_count());
}

LLM_TEST(Variants, HeadDimIsPartOfConfigIdentity) {
  // Размерность головы меняет формы всех проекций внимания, поэтому выпадение
  // её из сравнения конфигураций означало бы, что load_checkpoint примет
  // снимок с другой архитектурой. Сторож sizeof здесь сработал — поле целое.
  ModelConfig derived = base_config();
  ModelConfig explicit_same = derived;
  // То же число, но записанное явно. Сравнение обязано их РАЗЛИЧАТЬ: иначе
  // сигнальный ноль перестал бы быть единственным написанием, и два равных по
  // смыслу описания молча разошлись бы в сериализации.
  explicit_same.attention_head_dim = derived.head_dim();
  LLM_CHECK(!(derived == explicit_same));

  ModelConfig other = derived;
  other.attention_head_dim = 8;
  LLM_CHECK(!(derived == other));
  LLM_CHECK(derived != other);
}

LLM_TEST(Variants, HeadDimRefusesWhatCannotWork) {
  // Нечётная размерность головы: RoPE поворачивает пары координат.
  ModelConfig odd = base_config();
  odd.attention_head_dim = 3;
  LLM_EXPECT_THROWS(odd.validate());

  ModelConfig negative = base_config();
  negative.attention_head_dim = -4;
  LLM_EXPECT_THROWS(negative.validate());

  // А вот d_model, не делящийся на число голов, при явной размерности головы
  // законен: деление там больше ни при чём. Прежде это отвергалось, и
  // правильно отвергалось — пока размерность головы выводилась делением.
  ModelConfig indivisible = base_config();
  indivisible.d_model = 18;
  indivisible.ffn_hidden = 24;
  LLM_EXPECT_THROWS(indivisible.validate());  // без явной размерности — отказ
  indivisible.attention_head_dim = 4;
  indivisible.validate();  // с ней — работает
  Model model(indivisible, 5);
  LLM_CHECK_EQ(model.parameter_count(), indivisible.parameter_count());
}

LLM_TEST(Variants, QkvBiasAddsExactlyThreeVectorsPerLayer) {
  // Свободные члены стоят у запроса, ключа и значения — и только у них.
  // Выходная проекция и FFN без них: так устроены Qwen2 и Qwen2.5
  // (modeling_qwen2.py:181-184, у o_proj там bias=False).
  //
  // Проверяется числом параметров: прирост обязан быть ровно
  // query_width() + 2 * kv_dim() на каждый слой внимания. Попади свободный
  // член ещё и к выходной проекции, прирост вышел бы больше на d_model.
  ModelConfig plain = base_config();
  ModelConfig biased = plain;
  biased.attention_qkv_bias = true;

  Model plain_model(plain, 61);
  Model biased_model(biased, 61);

  const int64_t extra =
      plain.n_layers * (plain.query_width() + 2 * plain.kv_dim());
  LLM_CHECK_EQ(biased_model.parameter_count() - plain_model.parameter_count(),
               extra);
  // Подсчёт по конфигурации обязан совпасть с настоящим числом весов.
  LLM_CHECK_EQ(biased_model.parameter_count(), biased.parameter_count());

  // И с вентилем на выходе внимания: проекция запросов двойная, значит и
  // свободный член у неё двойной.
  ModelConfig gated = biased;
  gated.attention_output_gate = true;
  Model gated_model(gated, 61);
  LLM_CHECK_EQ(gated_model.parameter_count(), gated.parameter_count());
  LLM_CHECK_EQ(gated.query_width(), 2 * plain.query_width());
}

LLM_TEST(Variants, QkvBiasDoesNotTouchTheRandomStream) {
  // Свободные члены начинаются нулями и случайных чисел не тратят. Это не
  // мелочь: иначе включение признака сдвинуло бы поток rng, и ВСЕ прочие веса
  // модели оказались бы другими — сравнение двух вариантов перестало бы
  // отвечать на вопрос о признаке.
  ModelConfig plain = base_config();
  ModelConfig biased = plain;
  biased.attention_qkv_bias = true;

  Model plain_model(plain, 777);
  Model biased_model(biased, 777);

  std::vector<llm::nn::NamedParameter> plain_params = plain_model.parameters();
  std::vector<llm::nn::NamedParameter> biased_params =
      biased_model.parameters();

  int64_t compared = 0;
  int64_t biases = 0;
  for (std::size_t i = 0; i < biased_params.size(); ++i) {
    const std::string& name = biased_params[i].name;
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".bias") == 0) {
      // Свободные члены — нулевые.
      const llm::Tensor& value = biased_params[i].value->value();
      for (int64_t j = 0; j < value.numel(); ++j) {
        LLM_CHECK_MSG(value.data()[j] == 0.0f, name << " начинается не с нуля");
      }
      ++biases;
      continue;
    }
    // Прочие веса обязаны совпасть ПОБИТОВО с моделью без свободных членов.
    bool found = false;
    for (std::size_t j = 0; j < plain_params.size(); ++j) {
      if (plain_params[j].name != name) {
        continue;
      }
      found = true;
      const llm::Tensor& a = plain_params[j].value->value();
      const llm::Tensor& b = biased_params[i].value->value();
      LLM_CHECK_EQ(a.numel(), b.numel());
      for (int64_t k = 0; k < a.numel(); ++k) {
        LLM_CHECK_MSG(a.data()[k] == b.data()[k],
                      name << ": вес " << k
                           << " разошёлся, значит поток "
                              "случайных чисел сдвинулся");
      }
      ++compared;
      break;
    }
    LLM_CHECK_MSG(found,
                  "в модели без свободных членов нет параметра " << name);
  }
  // Сторожи непустоты: сверять было что, и свободные члены действительно
  // появились.
  LLM_CHECK_MSG(compared > 5, "сверено всего " << compared << " параметров");
  LLM_CHECK_EQ(biases, 3 * base_config().n_layers);
}

LLM_TEST(Variants, QkvBiasIsPartOfConfigIdentity) {
  // Свободные члены меняют набор весов, поэтому выпадение признака из
  // сравнения конфигураций означало бы, что load_checkpoint примет снимок с
  // другим набором. Сторож sizeof здесь сработал — на этом признаке зазор
  // выравнивания кончился, и размер структуры изменился.
  ModelConfig plain = base_config();
  ModelConfig biased = plain;
  biased.attention_qkv_bias = true;
  LLM_CHECK(!(plain == biased));
  LLM_CHECK(plain != biased);
}

LLM_TEST(Variants, QkvBiasShiftsTheOutput) {
  // Свободный член обязан РАБОТАТЬ, а не просто лежать в параметрах. Проверка
  // прямая: с нулевыми членами модель считает в точности как модель без них, а
  // стоит одному из них стать ненулевым — выход меняется.
  ModelConfig plain = base_config();
  ModelConfig biased = plain;
  biased.attention_qkv_bias = true;

  Model plain_model(plain, 909);
  Model biased_model(biased, 909);
  const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8};

  const llm::Tensor before =
      plain_model.forward(ids, 1, 8).value().contiguous();
  const llm::Tensor zeroed =
      biased_model.forward(ids, 1, 8).value().contiguous();
  // Нулевые свободные члены ничего не меняют, и побитово: прибавление нуля
  // точно в плавающей арифметике.
  LLM_CHECK_EQ(before.numel(), zeroed.numel());
  for (int64_t i = 0; i < before.numel(); ++i) {
    LLM_CHECK_MSG(before.data()[i] == zeroed.data()[i],
                  "нулевой свободный член изменил логит " << i);
  }

  // Теперь ненулевой — выход обязан измениться.
  std::vector<llm::nn::NamedParameter> params = biased_model.parameters();
  bool touched = false;
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name == "block.0.attention.value.bias") {
      llm::Tensor& value = params[i].value->value();
      LLM_CHECK(value.numel() > 0);
      value.data()[0] = 0.5f;
      touched = true;
    }
  }
  LLM_CHECK_MSG(touched, "не нашлось свободного члена проекции значений");

  const llm::Tensor after =
      biased_model.forward(ids, 1, 8).value().contiguous();
  float largest = 0.0f;
  for (int64_t i = 0; i < before.numel(); ++i) {
    largest = std::max(largest, std::fabs(after.data()[i] - before.data()[i]));
  }
  LLM_CHECK_MSG(largest > 1e-4f,
                "ненулевой свободный член не изменил выход (наибольшее "
                "расхождение "
                    << largest
                    << ") — значит он не участвует в "
                       "вычислении");
}

LLM_TEST(Variants, SlidingWindowSchemeFollowsTheirRule) {
  // Схема окна: первые full_attention_layers слоёв смотрят во всю историю,
  // остальные в окно. Правило взято у них — "sliding_attention" при
  // i >= max_window_layers (configuration_qwen2.py:87-93), — и выбор
  // неочевидный: локальными оказываются ПОЗДНИЕ слои, а не ранние. Поэтому
  // границы здесь выписаны руками.
  ModelConfig config = base_config();
  config.n_layers = 5;
  config.sliding_window = 7;
  config.full_attention_layers = 2;
  config.validate();

  LLM_CHECK_EQ(config.layer_window(0), static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.layer_window(1), static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.layer_window(2), static_cast<int64_t>(7));
  LLM_CHECK_EQ(config.layer_window(3), static_cast<int64_t>(7));
  LLM_CHECK_EQ(config.layer_window(4), static_cast<int64_t>(7));

  // Без окна все слои смотрят во всю историю, сколько бы ни стояло в другом
  // поле — но такая пара и не проходит проверку, см. ниже.
  ModelConfig plain = base_config();
  LLM_CHECK_EQ(plain.layer_window(0), static_cast<int64_t>(0));
  LLM_CHECK_EQ(plain.layer_window(plain.n_layers - 1), static_cast<int64_t>(0));

  // Ноль слоёв полного внимания — все слои в окне, это законно.
  ModelConfig all_windowed = base_config();
  all_windowed.sliding_window = 3;
  all_windowed.validate();
  LLM_CHECK_EQ(all_windowed.layer_window(0), static_cast<int64_t>(3));
}

LLM_TEST(Variants, SlidingWindowRefusesTwoSpellingsOfTheSameThing) {
  // Окно без скользящих слоёв и слои без окна — два написания отсутствия окна,
  // и расходятся они молча: сравнение конфигураций сочло бы такие описания
  // разными, а считают они одно и то же.
  ModelConfig layers_without_window = base_config();
  layers_without_window.full_attention_layers = 1;
  LLM_EXPECT_THROWS(layers_without_window.validate());

  ModelConfig window_without_layers = base_config();
  window_without_layers.sliding_window = 4;
  window_without_layers.full_attention_layers =
      window_without_layers.n_layers;  // скользящих не осталось
  LLM_EXPECT_THROWS(window_without_layers.validate());

  ModelConfig negative = base_config();
  negative.sliding_window = -1;
  LLM_EXPECT_THROWS(negative.validate());

  // Сторож непустоты: законная пара проходит.
  ModelConfig fine = base_config();
  fine.sliding_window = 4;
  fine.full_attention_layers = fine.n_layers - 1;
  fine.validate();
}

LLM_TEST(Variants, SlidingWindowIsPartOfConfigIdentity) {
  // Окно меняет вычисление, не меняя ни одного веса. Выпади оно из сравнения
  // конфигураций — load_checkpoint принял бы снимок модели, обученной с другим
  // полем зрения, и ошибка была бы видна только по качеству текста.
  // Поля различаются ПО ОДНОМУ за раз. Первая версия этого теста меняла сразу
  // оба, и выпадение размера окна из сравнения проходило молча: конфигурации
  // всё равно расходились по числу слоёв полного внимания.
  ModelConfig narrow = base_config();
  narrow.sliding_window = 2;
  narrow.full_attention_layers = 1;
  narrow.validate();

  ModelConfig wide = narrow;
  wide.sliding_window = 3;  // отличается ТОЛЬКО размер окна
  wide.validate();
  LLM_CHECK_MSG(!(narrow == wide),
                "конфигурации с разным размером окна сочтены равными");
  LLM_CHECK(narrow != wide);

  ModelConfig other_layers = narrow;
  other_layers.full_attention_layers = 0;  // отличается ТОЛЬКО число слоёв
  other_layers.validate();
  LLM_CHECK_MSG(!(narrow == other_layers),
                "конфигурации с разной схемой слоёв сочтены равными");

  // И отсутствие окна от его наличия тоже отличается.
  ModelConfig plain = base_config();
  ModelConfig any_window = plain;
  any_window.sliding_window = 2;
  any_window.validate();
  LLM_CHECK(!(plain == any_window));
}

LLM_TEST(Variants, SlidingWindowActuallyNarrowsTheField) {
  // Окно обязано РАБОТАТЬ: при окне в одну позицию запрос видит только себя, и
  // выход слоя внимания перестаёт зависеть от предыдущих токенов. Проверяется
  // это сравнением двух прогонов, различающихся только началом входа.
  ModelConfig config = base_config();
  config.n_layers = 1;  // один слой: иначе прошлое придёт через остаточный путь
  config.sliding_window = 1;
  config.full_attention_layers = 0;
  config.validate();

  Model model(config, 404);
  const std::vector<int32_t> first = {1, 2, 3, 4};
  const std::vector<int32_t> second = {5, 6, 7, 4};  // тот же последний токен

  const llm::Tensor a = model.forward(first, 1, 4).value().contiguous();
  const llm::Tensor b = model.forward(second, 1, 4).value().contiguous();

  // Логиты последней позиции обязаны совпасть побитово: внимание видит только
  // её саму, а FFN и нормировки поэлементны по позиции.
  const int64_t vocab = config.vocab_size;
  for (int64_t i = 0; i < vocab; ++i) {
    LLM_CHECK_MSG(
        a.data()[3 * vocab + i] == b.data()[3 * vocab + i],
        "при окне в одну позицию логит " << i << " зависит от прошлого");
  }
  // Сторож непустоты: предыдущие позиции при этом РАЗНЫЕ, то есть входы
  // действительно различались.
  bool differ = false;
  for (int64_t i = 0; i < vocab; ++i) {
    if (a.data()[i] != b.data()[i]) {
      differ = true;
    }
  }
  LLM_CHECK_MSG(differ, "входы не различались — проверка пуста");

  // И без окна та же пара логитов обязана РАЗОЙТИСЬ, иначе проверка выше
  // ничего не различает.
  ModelConfig unlimited = config;
  unlimited.sliding_window = 0;
  unlimited.full_attention_layers = 0;
  Model open_model(unlimited, 404);
  const llm::Tensor c = open_model.forward(first, 1, 4).value().contiguous();
  const llm::Tensor d = open_model.forward(second, 1, 4).value().contiguous();
  bool last_differs = false;
  for (int64_t i = 0; i < vocab; ++i) {
    if (c.data()[3 * vocab + i] != d.data()[3 * vocab + i]) {
      last_differs = true;
    }
  }
  LLM_CHECK_MSG(last_differs,
                "без окна последняя позиция тоже не зависит от прошлого — "
                "значит внимание не работает вовсе");
}

LLM_TEST(Variants, EachLayerTakesItsOwnWindow) {
  // Окно у каждого слоя своё, и это надо проверять выходом, а не схемой: сама
  // схема проверена выше, но ничто не мешало бы слою спросить окно не для
  // своего номера. Такая ошибка не меняет ни формы, ни числа параметров — все
  // прочие проверки её пропускают, и порча это подтвердила.
  //
  // Три конфигурации с ОДНИМИ весами (окно случайных чисел не тратит):
  // все слои в окне, первый слой во всю историю, и окна нет вовсе. Выходы
  // обязаны различаться все три.
  ModelConfig all_windowed = base_config();
  all_windowed.n_layers = 2;
  all_windowed.sliding_window = 2;
  all_windowed.full_attention_layers = 0;
  all_windowed.validate();

  ModelConfig first_full = all_windowed;
  first_full.full_attention_layers = 1;
  first_full.validate();

  ModelConfig unlimited = base_config();
  unlimited.n_layers = 2;
  unlimited.validate();

  const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8};
  Model a(all_windowed, 515);
  Model b(first_full, 515);
  Model c(unlimited, 515);
  const llm::Tensor x = a.forward(ids, 1, 8).value().contiguous();
  const llm::Tensor y = b.forward(ids, 1, 8).value().contiguous();
  const llm::Tensor z = c.forward(ids, 1, 8).value().contiguous();

  const auto differ = [](const llm::Tensor& p, const llm::Tensor& q) {
    for (int64_t i = 0; i < p.numel(); ++i) {
      if (p.data()[i] != q.data()[i]) {
        return true;
      }
    }
    return false;
  };
  LLM_CHECK_MSG(differ(x, y),
                "«все слои в окне» и «первый во всю историю» дали одно и то "
                "же — значит слой берёт окно не от своего номера");
  LLM_CHECK_MSG(differ(y, z),
                "«первый во всю историю» и «окна нет» дали одно и то же");
  LLM_CHECK_MSG(differ(x, z), "«все в окне» и «окна нет» дали одно и то же");

  // И сторож того, что веса у всех трёх совпадают: иначе различия выше могли
  // бы объясняться разными весами, а не окном.
  LLM_CHECK_EQ(a.parameter_count(), b.parameter_count());
  std::vector<llm::nn::NamedParameter> pa = a.parameters();
  std::vector<llm::nn::NamedParameter> pb = b.parameters();
  LLM_CHECK_EQ(pa.size(), pb.size());
  for (std::size_t i = 0; i < pa.size(); ++i) {
    const llm::Tensor& u = pa[i].value->value();
    const llm::Tensor& v = pb[i].value->value();
    for (int64_t j = 0; j < u.numel(); ++j) {
      LLM_CHECK_MSG(u.data()[j] == v.data()[j],
                    pa[i].name << ": веса разошлись, окно потратило "
                                  "случайные числа");
    }
  }
}

LLM_TEST(Variants, SparseFfnIsPartOfConfigIdentity) {
  // У разреженного FFN шесть полей, и каждое обязано участвовать в сравнении
  // конфигураций. Сторож размера структуры тут не помощник: пять полей целые
  // и размер изменили, а шестое — bool, и он лёг в зазор выравнивания, то
  // есть добавился БЕЗ изменения размера. Поэтому поля различаются по одному
  // за раз, и каждое — своей проверкой.
  ModelConfig base = base_config();
  base.moe_experts = 4;
  base.moe_experts_per_token = 2;
  base.moe_hidden = 8;
  base.moe_period = 1;
  base.validate();

  // Плотный FFN от разреженного отличается.
  LLM_CHECK_MSG(!(base_config() == base),
                "плотный и разреженный FFN сочтены равными");

  {
    ModelConfig other = base;
    other.moe_experts = 8;
    other.validate();
    LLM_CHECK_MSG(!(base == other), "разное число экспертов сочтено равным");
  }
  {
    ModelConfig other = base;
    other.moe_experts_per_token = 3;
    other.validate();
    LLM_CHECK_MSG(!(base == other),
                  "разное число экспертов на токен сочтено равным");
  }
  {
    ModelConfig other = base;
    other.moe_hidden = 16;
    other.validate();
    LLM_CHECK_MSG(!(base == other), "разная ширина эксперта сочтена равной");
  }
  {
    ModelConfig other = base;
    other.moe_shared_hidden = 8;
    other.validate();
    LLM_CHECK_MSG(!(base == other),
                  "наличие общего эксперта сочтено тем же, что его отсутствие");
  }
  {
    ModelConfig other = base;
    other.moe_period = 2;
    other.validate();
    LLM_CHECK_MSG(!(base == other),
                  "разный период разреженных слоёв сочтён равным");
  }
  {
    ModelConfig other = base;
    other.moe_normalize_weights = true;
    other.validate();
    LLM_CHECK_MSG(!(base == other),
                  "нормировка весов роутера сочтена тем же, что её отсутствие");
  }
}

LLM_TEST(Variants, SparsePeriodPicksLastLayerOfEachGroup) {
  // Схема выбора слоёв — та же, что у периода полного внимания:
  // (layer + 1) % period == 0. При обратном выборе (layer % period == 0)
  // разреженным оказался бы ПЕРВЫЙ слой группы, веса встали бы на другие
  // слои, и модель заработала бы, считая не то.
  //
  // Проверяется по именам собранных параметров: у разреженного слоя есть
  // роутер, у плотного его нет. Это надёжнее подсчёта параметров — тот мог бы
  // совпасть случайно.
  ModelConfig config = base_config();
  config.n_layers = 4;
  config.moe_experts = 3;
  config.moe_experts_per_token = 1;
  config.moe_hidden = 8;
  config.moe_period = 2;
  config.validate();

  LLM_CHECK(!config.layer_is_sparse(0));
  LLM_CHECK(config.layer_is_sparse(1));
  LLM_CHECK(!config.layer_is_sparse(2));
  LLM_CHECK(config.layer_is_sparse(3));

  Model model(config, 5);
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  bool router[4] = {false, false, false, false};
  bool dense[4] = {false, false, false, false};
  for (std::size_t i = 0; i < params.size(); ++i) {
    for (int layer = 0; layer < 4; ++layer) {
      std::ostringstream prefix;
      prefix << "block." << layer << ".";
      if (params[i].name.compare(0, prefix.str().size(), prefix.str()) != 0) {
        continue;
      }
      if (params[i].name == prefix.str() + "moe.router.weight") {
        router[layer] = true;
      }
      if (params[i].name == prefix.str() + "mlp.up.weight") {
        dense[layer] = true;
      }
    }
  }
  for (int layer = 0; layer < 4; ++layer) {
    const bool sparse = layer % 2 == 1;
    LLM_CHECK_MSG(router[layer] == sparse,
                  "слой " << layer << ": роутер " << router[layer]
                          << ", а ожидалось " << sparse);
    LLM_CHECK_MSG(dense[layer] == !sparse,
                  "слой " << layer << ": плотный FFN " << dense[layer]
                          << ", а ожидалось " << !sparse);
  }
}

LLM_TEST(Variants, SparseFfnRefusesImpossibleSchemes) {
  {
    // Период без экспертов ни на что не влияет.
    ModelConfig config = base_config();
    config.moe_period = 2;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Ширина эксперта без экспертов — то же самое.
    ModelConfig config = base_config();
    config.moe_hidden = 8;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Нормировка весов роутера без экспертов — тоже.
    ModelConfig config = base_config();
    config.moe_normalize_weights = true;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Общий эксперт без экспертов — тоже. Отдельной проверкой, потому что он
    // мог бы показаться осмысленным и сам по себе: это же обычный FFN.
    ModelConfig config = base_config();
    config.moe_shared_hidden = 8;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Эксперты без периода не попали бы ни в один слой.
    ModelConfig config = base_config();
    config.moe_experts = 4;
    config.moe_experts_per_token = 2;
    config.moe_hidden = 8;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Период больше числа слоёв не оставил бы ни одного разреженного.
    ModelConfig config = base_config();
    config.n_layers = 2;
    config.moe_experts = 4;
    config.moe_experts_per_token = 2;
    config.moe_hidden = 8;
    config.moe_period = 3;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Экспертов на токен больше, чем экспертов всего.
    ModelConfig config = base_config();
    config.moe_experts = 4;
    config.moe_experts_per_token = 5;
    config.moe_hidden = 8;
    config.moe_period = 1;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Ни одного эксперта на токен.
    ModelConfig config = base_config();
    config.moe_experts = 4;
    config.moe_experts_per_token = 0;
    config.moe_hidden = 8;
    config.moe_period = 1;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Пустая ширина эксперта.
    ModelConfig config = base_config();
    config.moe_experts = 4;
    config.moe_experts_per_token = 2;
    config.moe_hidden = 0;
    config.moe_period = 1;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Отрицательное число экспертов.
    ModelConfig config = base_config();
    config.moe_experts = -1;
    LLM_EXPECT_THROWS(config.validate());
  }
}

LLM_TEST(Variants, SparseFfnTrainsOnlyAttentionAndSharedExpertAdapters) {
  // У разреженного слоя адаптеры получают внимание и общий эксперт (если
  // включён ffn); роутер и маршрутизируемые эксперты остаются замороженными.
  // Молча пропустить слой вовсе значило бы дообучать модель, часть которой не
  // дообучается, и узнать об этом было бы неоткуда.
  ModelConfig config = base_config();
  config.moe_experts = 4;
  config.moe_experts_per_token = 2;
  config.moe_hidden = 8;
  config.moe_shared_hidden = 8;
  config.moe_period = 1;
  config.validate();
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15};

  const auto names_of = [](Model& m) {
    std::vector<std::string> names;
    const std::vector<llm::nn::NamedParameter> t = m.trainable_parameters();
    for (const llm::nn::NamedParameter& p : t) names.push_back(p.name);
    return names;
  };
  const auto count = [](const std::vector<std::string>& names,
                        const std::string& part) {
    int64_t n = 0;
    for (const std::string& name : names)
      if (name.find(part) != std::string::npos) ++n;
    return n;
  };

  // Только внимание: ни общего эксперта, ни экспертов, ни роутера.
  {
    Model model(config, 7);
    const llm::autograd::Var before = model.forward(ids, 1, 6);
    llm::nn::LoraConfig lora;
    lora.rank = 2;
    lora.alpha = 2.0f;
    model.enable_lora(lora);
    const llm::autograd::Var after = model.forward(ids, 1, 6);
    for (int64_t i = 0; i < before.value().numel(); ++i)
      LLM_CHECK(before.value().data()[i] == after.value().data()[i]);
    const std::vector<std::string> names = names_of(model);
    LLM_CHECK(!names.empty());
    for (const std::string& name : names)
      LLM_CHECK_MSG(name.find("lora_") != std::string::npos,
                    "обучаемым остался не адаптер: " << name);
    LLM_CHECK_EQ(count(names, ".shared."), static_cast<int64_t>(0));
  }
  // С ffn: адаптеры и у общего эксперта (3 матрицы на слой, по два адаптера),
  // но не у экспертов и не у роутера.
  Model model(config, 7);
  llm::nn::LoraConfig lora;
  lora.rank = 2;
  lora.alpha = 2.0f;
  lora.ffn = true;
  model.enable_lora(lora);
  const std::vector<std::string> names = names_of(model);
  for (const std::string& name : names)
    LLM_CHECK_MSG(name.find("lora_") != std::string::npos,
                  "обучаемым остался не адаптер: " << name);
  LLM_CHECK_EQ(count(names, ".shared."),
               static_cast<int64_t>(config.n_layers * 3 * 2));
  LLM_CHECK_EQ(count(names, "experts"), static_cast<int64_t>(0));
  LLM_CHECK_EQ(count(names, "router"), static_cast<int64_t>(0));

  // Без общего эксперта разреженный слой с ffn тоже принимает адаптеры (на
  // внимании), а общего эксперта, которого нет, не трогают.
  {
    ModelConfig lean = config;
    lean.moe_shared_hidden = 0;
    lean.validate();
    Model lean_model(lean, 7);
    lean_model.enable_lora(lora);
    const std::vector<std::string> lean_names = names_of(lean_model);
    LLM_CHECK(!lean_names.empty());
    LLM_CHECK_EQ(count(lean_names, ".shared."), static_cast<int64_t>(0));
  }

  // Вплавление: с ненулевыми B выход до и после совпадает, а адаптеров нет.
  const std::vector<llm::nn::NamedParameter> trainable =
      model.trainable_parameters();
  uint32_t state = 12345u;
  for (const llm::nn::NamedParameter& p : trainable) {
    if (p.name.find("lora_b") == std::string::npos) continue;
    float* data = p.value->value().data();
    for (int64_t i = 0; i < p.value->value().numel(); ++i) {
      state = state * 1664525u + 1013904223u;
      data[i] = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.2f;
    }
  }
  const llm::autograd::Var adapted = model.forward(ids, 1, 6);
  Model plain(config, 7);
  const llm::autograd::Var base = plain.forward(ids, 1, 6);
  double moved = 0.0;
  for (int64_t i = 0; i < base.value().numel(); ++i)
    moved = std::max(moved,
                     static_cast<double>(std::fabs(adapted.value().data()[i] -
                                                   base.value().data()[i])));
  LLM_CHECK_MSG(moved > 1e-3, "адаптеры не влияют на выход: " << moved);
  model.merge_lora();
  const llm::autograd::Var merged = model.forward(ids, 1, 6);
  double worst = 0.0;
  for (int64_t i = 0; i < adapted.value().numel(); ++i)
    worst = std::max(worst,
                     static_cast<double>(std::fabs(adapted.value().data()[i] -
                                                   merged.value().data()[i])));
  LLM_CHECK_MSG(worst < 1e-5, "вплавление изменило выход: " << worst);
  // Адаптеры растворены в весах: обучаемого не осталось нигде, в том числе у
  // общего эксперта.
  LLM_CHECK_EQ(count(names_of(model), "lora_"), static_cast<int64_t>(0));
}

LLM_TEST(Variants, RopeScalingIsPartOfConfigIdentity) {
  // Растяжение не добавляет ни одного веса: чекпоинт модели с ним и без него
  // совпадает по всем формам и именам. Выпади любое из восьми полей из
  // сравнения конфигураций — load_checkpoint принял бы снимок модели с другой
  // лестницей частот, и ошибка была бы видна только по качеству текста на
  // длинном входе.
  //
  // Поля различаются ПО ОДНОМУ за раз: это единственный способ проверить
  // участие каждого.
  ModelConfig plain = base_config();
  plain.validate();

  ModelConfig yarn = base_config();
  yarn.rope_scaling = llm::ops::RopeScaling::kYarn;
  yarn.rope_scaling_factor = 4.0f;
  yarn.rope_original_max_position = 2048;
  yarn.validate();
  LLM_CHECK_MSG(!(plain == yarn),
                "модель с растяжением и без него сочтены равными");

  {
    ModelConfig other = yarn;
    other.rope_scaling = llm::ops::RopeScaling::kLinear;
    // У линейного приёма своих чисел нет, поэтому обученное окно убирается:
    // иначе конфигурация не прошла бы проверку.
    other.rope_original_max_position = 0;
    other.validate();
    LLM_CHECK_MSG(!(yarn == other), "разные приёмы сочтены равными");
  }
  {
    ModelConfig other = yarn;
    other.rope_scaling_factor = 8.0f;
    other.validate();
    LLM_CHECK_MSG(!(yarn == other), "разный множитель сочтён равным");
  }
  {
    ModelConfig other = yarn;
    other.rope_original_max_position = 4096;
    other.validate();
    LLM_CHECK_MSG(!(yarn == other), "разное обученное окно сочтено равным");
  }
  {
    ModelConfig other = yarn;
    other.rope_beta_fast = 16.0f;
    other.validate();
    LLM_CHECK_MSG(!(yarn == other), "разная граница beta_fast сочтена равной");
  }
  {
    ModelConfig other = yarn;
    other.rope_beta_slow = 2.0f;
    other.validate();
    LLM_CHECK_MSG(!(yarn == other), "разная граница beta_slow сочтена равной");
  }
  {
    ModelConfig other = yarn;
    other.rope_attention_factor = 1.5f;
    other.validate();
    LLM_CHECK_MSG(!(yarn == other), "разный множитель YaRN сочтён равным");
  }

  ModelConfig llama3 = base_config();
  llama3.rope_scaling = llm::ops::RopeScaling::kLlama3;
  llama3.rope_scaling_factor = 8.0f;
  llama3.rope_original_max_position = 8192;
  llama3.rope_low_freq_factor = 1.0f;
  llama3.rope_high_freq_factor = 4.0f;
  llama3.validate();
  {
    ModelConfig other = llama3;
    other.rope_low_freq_factor = 2.0f;
    other.validate();
    LLM_CHECK_MSG(!(llama3 == other),
                  "разная граница low_freq_factor сочтена равной");
  }
  {
    ModelConfig other = llama3;
    other.rope_high_freq_factor = 8.0f;
    other.validate();
    LLM_CHECK_MSG(!(llama3 == other),
                  "разная граница high_freq_factor сочтена равной");
  }
}

LLM_TEST(Variants, RopeScalingRefusesNumbersThatAffectNothing) {
  {
    // Числа без приёма.
    ModelConfig config = base_config();
    config.rope_scaling_factor = 4.0f;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    ModelConfig config = base_config();
    config.rope_original_max_position = 2048;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Приём без множителя.
    ModelConfig config = base_config();
    config.rope_scaling = llm::ops::RopeScaling::kLinear;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Линейному приёму обученное окно не нужно.
    ModelConfig config = base_config();
    config.rope_scaling = llm::ops::RopeScaling::kLinear;
    config.rope_scaling_factor = 4.0f;
    config.rope_original_max_position = 2048;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // YaRN без обученного окна не посчитается.
    ModelConfig config = base_config();
    config.rope_scaling = llm::ops::RopeScaling::kYarn;
    config.rope_scaling_factor = 4.0f;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Границы llama3 у YaRN ни на что не влияют.
    ModelConfig config = base_config();
    config.rope_scaling = llm::ops::RopeScaling::kYarn;
    config.rope_scaling_factor = 4.0f;
    config.rope_original_max_position = 2048;
    config.rope_low_freq_factor = 1.0f;
    config.rope_high_freq_factor = 4.0f;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // И наоборот: числа YaRN у llama3.
    ModelConfig config = base_config();
    config.rope_scaling = llm::ops::RopeScaling::kLlama3;
    config.rope_scaling_factor = 8.0f;
    config.rope_original_max_position = 8192;
    config.rope_low_freq_factor = 1.0f;
    config.rope_high_freq_factor = 4.0f;
    config.rope_beta_fast = 32.0f;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // llama3 без границ.
    ModelConfig config = base_config();
    config.rope_scaling = llm::ops::RopeScaling::kLlama3;
    config.rope_scaling_factor = 8.0f;
    config.rope_original_max_position = 8192;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Растяжение без поворота: растягивать нечего.
    ModelConfig config = base_config();
    config.position = PositionKind::kLearned;
    config.rope_scaling = llm::ops::RopeScaling::kLinear;
    config.rope_scaling_factor = 4.0f;
    LLM_EXPECT_THROWS(config.validate());
  }
}

LLM_TEST(Variants, WindowPeriodPicksEveryNthLayerAsFull) {
  // Схем окна две, и выражают они РАЗНЫЕ наборы слоёв. Проверяется это прямо:
  // при четырёх слоях «первые два полных» дают полными слои 0 и 1, а «каждый
  // второй полный» — слои 1 и 3. Перепутать схемы значит оставить слои с чужим
  // полем зрения: формы те же, веса встанут, а ответы будут другими.
  ModelConfig prefix = base_config();
  prefix.n_layers = 4;
  prefix.sliding_window = 3;
  prefix.full_attention_layers = 2;
  prefix.validate();
  LLM_CHECK_EQ(prefix.layer_window(0), static_cast<int64_t>(0));
  LLM_CHECK_EQ(prefix.layer_window(1), static_cast<int64_t>(0));
  LLM_CHECK_EQ(prefix.layer_window(2), static_cast<int64_t>(3));
  LLM_CHECK_EQ(prefix.layer_window(3), static_cast<int64_t>(3));

  ModelConfig periodic = base_config();
  periodic.n_layers = 4;
  periodic.sliding_window = 3;
  periodic.sliding_window_period = 2;
  periodic.validate();
  // Полным оказывается ПОСЛЕДНИЙ слой каждой группы — то же условие, что у
  // них: (i + 1) % pattern == 0 (configuration_gemma2.py:94-97).
  LLM_CHECK_EQ(periodic.layer_window(0), static_cast<int64_t>(3));
  LLM_CHECK_EQ(periodic.layer_window(1), static_cast<int64_t>(0));
  LLM_CHECK_EQ(periodic.layer_window(2), static_cast<int64_t>(3));
  LLM_CHECK_EQ(periodic.layer_window(3), static_cast<int64_t>(0));

  // Период шесть, как у Gemma 3: при шести слоях полным будет только
  // последний.
  ModelConfig gemma3_like = base_config();
  gemma3_like.n_layers = 6;
  gemma3_like.sliding_window = 2;
  gemma3_like.sliding_window_period = 6;
  gemma3_like.validate();
  for (int64_t layer = 0; layer < 5; ++layer) {
    LLM_CHECK_MSG(gemma3_like.layer_window(layer) == 2,
                  "слой " << layer << " должен быть скользящим");
  }
  LLM_CHECK_EQ(gemma3_like.layer_window(5), static_cast<int64_t>(0));
}

LLM_TEST(Variants, WindowPeriodIsPartOfConfigIdentityAndRefusesNonsense) {
  // Четыре слоя, а не два: иначе период четыре не прошёл бы проверку, и
  // сравнить две схемы при прочих равных было бы нечем.
  ModelConfig periodic = base_config();
  periodic.n_layers = 4;
  periodic.sliding_window = 3;
  periodic.sliding_window_period = 2;
  periodic.validate();

  // Различие ровно в ОДНОМ поле: два периода при прочих равных. Первая версия
  // этой проверки сравнивала схему с периодом и схему с числом первых полных
  // слоёв — там различались два поля сразу, и выпадение периода из сравнения
  // проходило молча. На той же ловушке проект попадался со скользящим окном.
  ModelConfig other_period = periodic;
  other_period.sliding_window_period = 4;
  other_period.validate();
  LLM_CHECK_MSG(!(periodic == other_period),
                "конфигурации с разным периодом окна сочтены равными");

  // И схема с периодом отличается от схемы с числом первых полных слоёв.
  ModelConfig prefix = base_config();
  prefix.n_layers = 4;
  prefix.sliding_window = 3;
  prefix.full_attention_layers = 1;
  prefix.validate();
  LLM_CHECK_MSG(!(periodic == prefix), "две схемы окна сочтены равными");

  {
    // Период без окна ни на что не влияет.
    ModelConfig config = base_config();
    config.sliding_window_period = 2;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Обе схемы сразу: по записи не видно, какая действует.
    ModelConfig config = base_config();
    config.sliding_window = 3;
    config.sliding_window_period = 2;
    config.full_attention_layers = 1;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Период единица означал бы, что полны все слои, то есть окна нет.
    ModelConfig config = base_config();
    config.sliding_window = 3;
    config.sliding_window_period = 1;
    LLM_EXPECT_THROWS(config.validate());
  }
  {
    // Период больше числа слоёв не оставил бы ни одного полного.
    ModelConfig config = base_config();
    config.n_layers = 2;
    config.sliding_window = 3;
    config.sliding_window_period = 3;
    LLM_EXPECT_THROWS(config.validate());
  }
}

LLM_TEST(Variants, WindowPeriodIsRefusedByForeignLayout) {
  // Чего чужое описание не выражает, то и записывать нельзя. У qwen2 и qwen3
  // поле одно — max_window_layers, то есть «первые N полных»; схема Gemma
  // выражается у них списком layer_types, а наше чтение этого списка выводит
  // из него только первую схему. Пока это так, запись отказывается: иначе мы
  // записали бы файл, который сами не прочитаем.
  // Нормировка запросов с ключами здесь обязательна: без неё набор развилок
  // указывает на Llama, у которой окна не бывает вовсе, и отказ случился бы по
  // другой причине. На этом и попались при первом написании проверки.
  ModelConfig config = base_config();
  config.qk_norm = true;
  config.sliding_window = 3;
  config.sliding_window_period = 2;
  config.validate();
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config));

  // Сторож непустоты: первая схема при тех же развилках записывается.
  ModelConfig prefix = base_config();
  prefix.qk_norm = true;
  prefix.sliding_window = 3;
  prefix.full_attention_layers = 1;
  prefix.validate();
  llm::serialize::hf_config_json(prefix);
}

LLM_TEST(Variants, SandwichNormAddsTwoNormsPerLayer) {
  // Признак добавляет по две нормировки на слой, и видно это по именам
  // собранных параметров. Проверка по именам, а не по их числу: совпасть по
  // числу можно случайно, а имя означает конкретное место в слое.
  ModelConfig config = base_config();
  config.n_layers = 2;
  config.sandwich_norm = true;
  config.validate();

  Model model(config, 5);
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  const char* const expected[4] = {
      "block.0.attention_post_norm.weight", "block.0.mlp_post_norm.weight",
      "block.1.attention_post_norm.weight", "block.1.mlp_post_norm.weight"};
  for (int i = 0; i < 4; ++i) {
    bool found = false;
    for (std::size_t j = 0; j < params.size(); ++j) {
      found = found || params[j].name == expected[i];
    }
    LLM_CHECK_MSG(found, "нет параметра " << expected[i]);
  }

  // А без признака их быть не должно.
  ModelConfig plain = base_config();
  plain.n_layers = 2;
  plain.validate();
  Model without(plain, 5);
  const std::vector<llm::nn::NamedParameter> plain_params =
      without.parameters();
  for (std::size_t j = 0; j < plain_params.size(); ++j) {
    LLM_CHECK_MSG(
        plain_params[j].name.find("post_norm") == std::string::npos,
        "у модели без сэндвича оказалась нормировка " << plain_params[j].name);
  }

  // Разница в числе параметров — ровно четыре вектора длины d_model на две
  // нормировки в каждом из двух слоёв.
  LLM_CHECK_EQ(config.parameter_count() - plain.parameter_count(),
               4 * plain.d_model);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
}

LLM_TEST(Variants, SandwichNormNormalisesSublayerOutputNotTheSum) {
  // Сэндвич — ТРЕТЬЕ расположение, а не вариант пост-нормировки:
  //   pre:      x + f(norm(x))
  //   post:     norm(x + f(x))
  //   sandwich: x + norm(f(norm(x)))
  // Проверяется это свойством, которое их различает. У пост-нормировки выход
  // слоя нормирован ЦЕЛИКОМ, то есть его RMS близок к единице при любом
  // входе. У сэндвича нормирована только поправка, и остаточный поток проходит
  // насквозь — значит выход тем больше, чем больше вход.
  ModelConfig sandwich = base_config();
  sandwich.n_layers = 1;
  sandwich.sandwich_norm = true;
  sandwich.validate();

  ModelConfig post = base_config();
  post.n_layers = 1;
  post.post_norm = true;
  post.validate();

  const int64_t seq = 4;
  const std::vector<int32_t> ids = random_ids(seq, sandwich.vocab_size, 9);

  // Масштаб входа задаётся таблицей эмбеддингов. Множитель тысяча, а не
  // десять: нормированная поправка приходит в остаток с RMS около единицы, а
  // при init_std = 0.02 десятикратный вход даёт всего 0.2 — то есть поправка
  // перевесила бы вход, и различить расположения стало бы нечем. На этом
  // первая версия проверки и не прошла.
  const auto residual_scale = [&ids](const ModelConfig& config) {
    Model model(config, 31);
    std::vector<llm::nn::NamedParameter> params = model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name != "token_embedding") {
        continue;
      }
      llm::Tensor& table = params[i].value->value();
      for (int64_t j = 0; j < table.numel(); ++j) {
        table.data()[j] *= 1000.0f;
      }
    }
    llm::nn::ForwardStats stats;
    model.forward(ids, 1, seq, 0, nullptr, &stats);
    LLM_CHECK(!stats.residual_rms.empty());
    return stats.residual_rms[0];
  };

  const float sandwich_rms = residual_scale(sandwich);
  const float post_rms = residual_scale(post);
  // У пост-нормировки выход слоя нормирован, и RMS у него около единицы при
  // любом входе. У сэндвича он пропорционален входу, то есть много больше.
  LLM_CHECK_MSG(post_rms < 2.0f, "пост-нормировка дала RMS остатка "
                                     << post_rms
                                     << ", а она нормирует выход целиком");
  LLM_CHECK_MSG(sandwich_rms > 5.0f * post_rms,
                "сэндвич дал RMS остатка " << sandwich_rms << " против "
                                           << post_rms
                                           << " у пост-нормировки: похоже, он "
                                              "нормирует сумму, а не поправку");
}

LLM_TEST(Variants, SandwichNormIsPartOfConfigIdentityAndRefusals) {
  ModelConfig plain = base_config();
  plain.validate();
  ModelConfig sandwich = base_config();
  sandwich.sandwich_norm = true;
  sandwich.validate();
  LLM_CHECK_MSG(!(plain == sandwich),
                "сэндвич-нормировка сочтена тем же, что её отсутствие");

  {
    // Сэндвич и пост-нормировка вместе не описаны ни у кого.
    ModelConfig config = base_config();
    config.sandwich_norm = true;
    config.post_norm = true;
    LLM_EXPECT_THROWS(config.validate());
  }

  // В чужое описание сэндвич не записывается: там на слой две нормировки.
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(sandwich));
  // Сторож непустоты: без сэндвича та же конфигурация записывается.
  llm::serialize::hf_config_json(plain);
}

namespace {

// Тензор, умноженный на число: нужен, чтобы веса были заметной величины. При
// начальном разбросе 0.02 выходы подслоёв так малы, что сравнение с эталоном
// проходило бы и у неверной формулы.
llm::Tensor scaled_random(const llm::Shape& shape, std::uint32_t seed,
                          float factor) {
  llm::Tensor tensor = random_tensor(shape, seed);
  for (int64_t i = 0; i < tensor.numel(); ++i) {
    tensor.data()[i] *= factor;
  }
  return tensor;
}

void assign_all(std::vector<llm::nn::NamedParameter>* parameters,
                const std::string& name, const llm::Tensor& value) {
  llm::Tensor* target = find_weight(parameters, name);
  LLM_CHECK_EQ(target->numel(), value.numel());
  for (int64_t i = 0; i < value.numel(); ++i) {
    target->data()[i] = value.data()[i];
  }
}

}  // namespace

LLM_TEST(Variants, GegluMatchesAHandWrittenReferenceAndDiffersFromSwiglu) {
  // Эталон — независимая запись формулы в double: down(gelu_tanh(x Wg) * (x
  // Wu)). GELU здесь — приближение через тангенс, как у Gemma
  // (gelu_pytorch_tanh, modeling_gemma.py:93).
  ModelConfig config = base_config();
  config.ffn = FfnKind::kGeGlu;
  config.validate();
  const int64_t d = config.d_model;
  const int64_t h = config.ffn_hidden;

  llm::Rng rng(71);
  llm::nn::Mlp mlp(config, &rng);
  std::vector<llm::nn::NamedParameter> parameters;
  mlp.collect("mlp", &parameters);
  const llm::Tensor gate = scaled_random(llm::Shape({d, h}), 72, 0.6f);
  const llm::Tensor up = scaled_random(llm::Shape({d, h}), 73, 0.6f);
  const llm::Tensor down = scaled_random(llm::Shape({h, d}), 74, 0.6f);
  assign_all(&parameters, "mlp.gate.weight", gate);
  assign_all(&parameters, "mlp.up.weight", up);
  assign_all(&parameters, "mlp.down.weight", down);

  const llm::Tensor input = random_tensor(llm::Shape({1, 5, d}), 75);
  const Var output = mlp.forward(Var::constant(input));

  bool anything_nonzero = false;
  double worst = 0.0;
  for (int64_t row = 0; row < 5; ++row) {
    std::vector<double> hidden(static_cast<std::size_t>(h), 0.0);
    for (int64_t j = 0; j < h; ++j) {
      double g = 0.0;
      double u = 0.0;
      for (int64_t k = 0; k < d; ++k) {
        g += static_cast<double>(input(0, row, k)) * gate(k, j);
        u += static_cast<double>(input(0, row, k)) * up(k, j);
      }
      const double inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
      hidden[static_cast<std::size_t>(j)] =
          0.5 * g * (1.0 + std::tanh(inner)) * u;
    }
    for (int64_t c = 0; c < d; ++c) {
      double expected = 0.0;
      for (int64_t j = 0; j < h; ++j) {
        expected += hidden[static_cast<std::size_t>(j)] * down(j, c);
      }
      worst = std::max(worst, std::fabs(expected - output.value()(0, row, c)));
      anything_nonzero = anything_nonzero || std::fabs(expected) > 1e-2;
    }
  }
  LLM_CHECK_MSG(anything_nonzero, "эталон нулевой — сравнивать нечего");
  // Допуск: замеренное расхождение 2.4e-7, допуск в четыре раза выше.
  LLM_CHECK_MSG(worst < 1e-6, "GeGLU разошёлся с эталоном на " << worst);

  // И не SwiGLU: те же веса, другая активация вентиля, ответ обязан отличаться.
  ModelConfig swiglu = config;
  swiglu.ffn = FfnKind::kSwiGlu;
  llm::Rng rng2(71);
  llm::nn::Mlp other(swiglu, &rng2);
  std::vector<llm::nn::NamedParameter> other_parameters;
  other.collect("mlp", &other_parameters);
  assign_all(&other_parameters, "mlp.gate.weight", gate);
  assign_all(&other_parameters, "mlp.up.weight", up);
  assign_all(&other_parameters, "mlp.down.weight", down);
  const Var other_output = other.forward(Var::constant(input));
  double difference = 0.0;
  for (int64_t i = 0; i < output.value().numel(); ++i) {
    difference = std::max(
        difference,
        static_cast<double>(std::fabs(output.value().data()[i] -
                                      other_output.value().data()[i])));
  }
  LLM_CHECK_MSG(difference > 1e-2,
                "GeGLU и SwiGLU дали один ответ: вентиль не различается");
}

LLM_TEST(Variants, GeluRunsOnOwnTanhWithinMeasuredError) {
  // GELU больше не зовёт libm: тангенс свой (tanh_array), как у мягких
  // пределов. Ошибка относительно double-эталона замерена на 200001 точке от
  // -10 до 10: 5.2e-7 на значение и 2.0e-6 на производную (при значениях
  // до десяти это порядок ошибки округления float). Допуски вдвое выше замера.
  const int64_t n = 20001;
  llm::Tensor x = llm::Tensor::uninitialized(llm::Shape({n}));
  for (int64_t i = 0; i < n; ++i) {
    x.data()[i] = -10.0f + 20.0f * static_cast<float>(i) / (n - 1);
  }
  const llm::Tensor y = llm::ops::gelu(x);
  const llm::Tensor ones = llm::Tensor::full(llm::Shape({n}), 1.0f);
  const llm::Tensor dy = llm::ops::gelu_backward(ones, x);
  double worst_value = 0.0;
  double worst_derivative = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double v = x.data()[i];
    const double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
    const double t = std::tanh(inner);
    const double value = 0.5 * v * (1.0 + t);
    const double derivative =
        0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * 0.7978845608028654 *
                              (1.0 + 3.0 * 0.044715 * v * v);
    worst_value = std::max(worst_value, std::fabs(value - y.data()[i]));
    worst_derivative =
        std::max(worst_derivative, std::fabs(derivative - dy.data()[i]));
  }
  LLM_CHECK_MSG(worst_value < 1.1e-6, "значение GELU: " << worst_value);
  LLM_CHECK_MSG(worst_derivative < 4e-6,
                "производная GELU: " << worst_derivative);
  // Сторож: функция не вырожденная (в нуле нуль, на плюс десяти около десяти).
  LLM_CHECK(std::fabs(y.data()[n - 1] - 10.0f) < 1e-3f);
  LLM_CHECK(std::fabs(y.data()[0]) < 1e-3f);
}

LLM_TEST(Variants, EmbeddingMultiplierIsAppliedOnInputOnlyNotOnTheTiedOutput) {
  // Множитель sqrt(d_model) стоит на выборке из таблицы и НЕ стоит на выходной
  // проекции при связанных эмбеддингах: у Gemma lm_head — обычный линейный слой
  // на той же таблице. d_model = 20: корень не степень двойки, то есть
  // множитель нельзя угадать точной арифметикой.
  ModelConfig config = base_config();
  config.d_model = 20;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.scale_embeddings = true;
  config.validate();
  Model model(config, 91);
  std::vector<llm::nn::NamedParameter> parameters = model.parameters();
  llm::Tensor* table = find_weight(&parameters, "token_embedding");
  const llm::Tensor values = random_tensor(table->shape(), 92);
  for (int64_t i = 0; i < values.numel(); ++i) {
    table->data()[i] = values.data()[i];
  }

  const std::vector<int32_t> ids = {3, 17, 0, 9};
  const Var embedded = model.embed(ids, 1, 4);
  const float multiplier = static_cast<float>(std::sqrt(20.0));
  LLM_CHECK(multiplier > 4.47f && multiplier < 4.48f);
  for (int64_t position = 0; position < 4; ++position) {
    for (int64_t k = 0; k < 20; ++k) {
      LLM_CHECK_MSG(
          embedded.value()(0, position, k) ==
              (*table)(ids[static_cast<std::size_t>(position)], k) * multiplier,
          "позиция " << position << ", канал " << k);
    }
  }

  // Выходная проекция: логит токена v — скалярное произведение скрытого
  // вектора со СТРОКОЙ таблицы v, без множителя.
  const llm::Tensor hidden_values = random_tensor(llm::Shape({1, 2, 20}), 93);
  const Var logits = model.project_logits(Var::constant(hidden_values));
  double worst = 0.0;
  for (int64_t position = 0; position < 2; ++position) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      double expected = 0.0;
      for (int64_t k = 0; k < 20; ++k) {
        expected +=
            static_cast<double>(hidden_values(0, position, k)) * (*table)(v, k);
      }
      worst =
          std::max(worst, std::fabs(expected - logits.value()(0, position, v)));
    }
  }
  // Замеренное расхождение 3.9e-7 (округление float на сумме из двадцати
  // слагаемых порядка единицы); допуск вчетверо выше.
  LLM_CHECK_MSG(worst < 1.6e-6,
                "логиты разошлись с эталоном без множителя на " << worst);
}

LLM_TEST(Variants, EmbeddingMultiplierAlsoAppliesToAQuantisedTable) {
  // Квантованная таблица (режим kInt8WithTable) восстанавливает строку своим
  // путём, и множитель обязан стоять и там: иначе Gemma в этом режиме
  // получала бы эмбеддинги в sqrt(d_model) раз меньше.
  ModelConfig config = base_config();
  config.d_model = 20;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.scale_embeddings = true;
  config.validate();
  Model model(config, 94, llm::nn::WeightStorage::kInt8WithTable);
  const llm::Tensor table =
      random_tensor(llm::Shape({config.vocab_size, config.d_model}), 95);
  const std::vector<llm::nn::NamedParameter> slots = model.weight_slots();
  bool found = false;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].name == "token_embedding") {
      llm::nn::assign_weight(slots[i], table, "таблица");
      found = true;
    }
  }
  LLM_CHECK(found);

  const llm::Int8Weights quantised = llm::quantize_rows_int8(table);
  const std::vector<int32_t> ids = {5, 11};
  const llm::autograd::NoGradGuard no_grad;
  const Var embedded = model.embed(ids, 1, 2);
  const float multiplier = static_cast<float>(std::sqrt(20.0));
  const int64_t blocks = llm::quant_blocks(20);
  for (int64_t position = 0; position < 2; ++position) {
    std::vector<float> row(20, 0.0f);
    const int64_t id = ids[static_cast<std::size_t>(position)];
    llm::dequantize_row_int8(quantised.values.data() + id * 20,
                             quantised.scales.data() + id * blocks, 20,
                             row.data());
    for (int64_t k = 0; k < 20; ++k) {
      LLM_CHECK_MSG(embedded.value()(0, position, k) ==
                        row[static_cast<std::size_t>(k)] * multiplier,
                    "позиция " << position << ", канал " << k);
    }
  }
}

LLM_TEST(Variants, ScoreScalarReplacesTheHeadDimInTheAttentionScale) {
  // Эталон без знания о нашем коде: оценка q·k делится на sqrt(s). Если у
  // обычного внимания (знаменатель head_dim) умножить веса запросов на
  // sqrt(head_dim / s), оценки выйдут ровно те же. Позиция и нормировки
  // отключены, чтобы ничто, кроме масштаба, не делало два пути разными.
  ModelConfig plain = base_config();
  plain.position = PositionKind::kNone;
  plain.validate();
  ModelConfig scalar = plain;
  scalar.query_pre_attn_scalar = 7.0f;
  scalar.validate();
  LLM_CHECK_EQ(plain.head_dim(), static_cast<int64_t>(4));

  llm::Rng rng_a(81);
  llm::nn::Attention with_scalar(scalar, &rng_a);
  llm::Rng rng_b(81);
  llm::nn::Attention baseline(plain, &rng_b);
  std::vector<llm::nn::NamedParameter> a_params;
  std::vector<llm::nn::NamedParameter> b_params;
  with_scalar.collect("attention", &a_params);
  baseline.collect("attention", &b_params);

  const int64_t d = plain.d_model;
  const llm::Tensor query =
      scaled_random(llm::Shape({d, plain.query_width()}), 82, 0.5f);
  const llm::Tensor key =
      scaled_random(llm::Shape({d, plain.kv_dim()}), 83, 0.5f);
  const llm::Tensor value =
      scaled_random(llm::Shape({d, plain.kv_dim()}), 84, 0.5f);
  const llm::Tensor out =
      scaled_random(llm::Shape({plain.attention_dim(), d}), 85, 0.5f);
  // Растянутые веса запросов — НОВЫЙ тензор: копия Tensor делит память с
  // исходным, и умножение «на месте» растянуло бы и оригинал.
  const float stretch = std::sqrt(4.0f / 7.0f);
  const llm::Tensor query_stretched =
      scaled_random(llm::Shape({d, plain.query_width()}), 82, 0.5f * stretch);
  assign_all(&a_params, "attention.query.weight", query);
  assign_all(&a_params, "attention.key.weight", key);
  assign_all(&a_params, "attention.value.weight", value);
  assign_all(&a_params, "attention.output.weight", out);
  assign_all(&b_params, "attention.query.weight", query_stretched);
  assign_all(&b_params, "attention.key.weight", key);
  assign_all(&b_params, "attention.value.weight", value);
  assign_all(&b_params, "attention.output.weight", out);

  const llm::Tensor input = random_tensor(llm::Shape({1, 6, d}), 86);
  const Var a = with_scalar.forward(Var::constant(input), 0);
  const Var b = baseline.forward(Var::constant(input), 0);
  // Сторож: без подмены весов (то есть с масштабом по head_dim) ответ другой.
  llm::Rng rng_c(81);
  llm::nn::Attention untouched(plain, &rng_c);
  std::vector<llm::nn::NamedParameter> c_params;
  untouched.collect("attention", &c_params);
  assign_all(&c_params, "attention.query.weight", query);
  assign_all(&c_params, "attention.key.weight", key);
  assign_all(&c_params, "attention.value.weight", value);
  assign_all(&c_params, "attention.output.weight", out);
  const Var c = untouched.forward(Var::constant(input), 0);

  double worst = 0.0;
  double against_plain = 0.0;
  for (int64_t i = 0; i < a.value().numel(); ++i) {
    worst = std::max(worst, static_cast<double>(std::fabs(
                                a.value().data()[i] - b.value().data()[i])));
    against_plain = std::max(
        against_plain, static_cast<double>(std::fabs(a.value().data()[i] -
                                                     c.value().data()[i])));
  }
  // Замеренное расхождение 2.4e-7; допуск вчетверо выше.
  LLM_CHECK_MSG(worst < 1e-6,
                "масштаб внимания разошёлся с эталоном на " << worst);
  LLM_CHECK_MSG(against_plain > 1e-3,
                "ответ не отличается от масштаба по head_dim — проверка пуста");
}

LLM_TEST(Variants, LocalRopeThetaAppliesToWindowedLayersOnlyAndWithoutStretch) {
  // Слой 0 при периоде окна 2 — со скользящим окном, слой 1 — полный. Локальное
  // основание обязано действовать на слой 0 и не действовать на слой 1, а
  // растяжение — наоборот: только на слой 1.
  ModelConfig base = base_config();
  base.sliding_window = 3;
  base.sliding_window_period = 2;
  base.validate();
  LLM_CHECK(base.layer_window(0) != 0 && base.layer_window(1) == 0);

  const auto make = [&](float theta, float local, bool stretched) {
    ModelConfig config = base;
    config.rope_theta = theta;
    config.rope_local_theta = local;
    if (stretched) {
      config.rope_scaling = llm::ops::RopeScaling::kLinear;
      config.rope_scaling_factor = 4.0f;
    }
    config.validate();
    return config;
  };
  const auto run = [&](const ModelConfig& config, int64_t layer) {
    llm::Rng rng(87);
    llm::nn::Attention attention(config, &rng);
    std::vector<llm::nn::NamedParameter> parameters;
    attention.collect("attention", &parameters);
    // Веса заметной величины: при начальном разбросе 0.02 оценки почти
    // одинаковы, и поворот на них не виден.
    assign_all(&parameters, "attention.query.weight",
               scaled_random(llm::Shape({config.d_model, config.query_width()}),
                             88, 1.0f));
    assign_all(
        &parameters, "attention.key.weight",
        scaled_random(llm::Shape({config.d_model, config.kv_dim()}), 89, 1.0f));
    const llm::Tensor input =
        random_tensor(llm::Shape({1, 8, config.d_model}), 90);
    return attention.forward(Var::constant(input), 0, nullptr, layer).value();
  };
  const auto same = [](const llm::Tensor& a, const llm::Tensor& b) {
    for (int64_t i = 0; i < a.numel(); ++i) {
      if (a.data()[i] != b.data()[i]) {
        return false;
      }
    }
    return true;
  };

  // Окно: основание 50 из локального поля == основание 50 как общее.
  LLM_CHECK(same(run(make(10000.0f, 50.0f, false), 0),
                 run(make(50.0f, 0.0f, false), 0)));
  // Сторож: основание вообще что-то меняет.
  LLM_CHECK(!same(run(make(10000.0f, 0.0f, false), 0),
                  run(make(50.0f, 0.0f, false), 0)));
  // Полный слой локального основания не видит.
  LLM_CHECK(same(run(make(10000.0f, 50.0f, false), 1),
                 run(make(10000.0f, 0.0f, false), 1)));
  // Растяжение: слой с окном его не получает, полный получает.
  LLM_CHECK(same(run(make(10000.0f, 50.0f, true), 0),
                 run(make(50.0f, 0.0f, false), 0)));
  LLM_CHECK(same(run(make(10000.0f, 50.0f, true), 1),
                 run(make(10000.0f, 0.0f, true), 1)));
  // Сторож растяжения: на полном слое оно что-то меняет.
  LLM_CHECK(!same(run(make(10000.0f, 0.0f, true), 1),
                  run(make(10000.0f, 0.0f, false), 1)));
}

LLM_TEST(Variants, GemmaFieldsArePartOfConfigIdentityAndAreValidated) {
  // Поля попадают в сравнение конфигураций: иначе чекпоинт не от этой модели
  // принимался бы молча. sizeof их не поймает — часть легла в отступ.
  const ModelConfig plain = base_config();
  ModelConfig a = plain;
  a.scale_embeddings = true;
  ModelConfig b = plain;
  b.query_pre_attn_scalar = 7.0f;
  ModelConfig c = plain;
  c.sliding_window = 3;
  ModelConfig c_local = c;
  c_local.rope_local_theta = 50.0f;
  ModelConfig d = plain;
  d.ffn = FfnKind::kGeGlu;
  LLM_CHECK(a != plain && b != plain && c_local != c && d != plain);
  LLM_CHECK(d != [&] {
    ModelConfig swiglu = plain;
    swiglu.ffn = FfnKind::kSwiGlu;
    return swiglu;
  }());

  ModelConfig negative = plain;
  negative.query_pre_attn_scalar = -1.0f;
  LLM_EXPECT_THROWS(negative.validate());
  ModelConfig infinite = plain;
  infinite.query_pre_attn_scalar = std::numeric_limits<float>::infinity();
  LLM_EXPECT_THROWS(infinite.validate());
  ModelConfig negative_theta = c;
  negative_theta.rope_local_theta = -5.0f;
  LLM_EXPECT_THROWS(negative_theta.validate());
  // Локальное основание без окна применять не к чему.
  ModelConfig orphan = plain;
  orphan.rope_local_theta = 50.0f;
  LLM_EXPECT_THROWS(orphan.validate());
}

LLM_TEST(Variants, GemmaFieldsSurviveACheckpointRoundTrip) {
  ModelConfig config = base_config();
  config.ffn = FfnKind::kGeGlu;
  config.scale_embeddings = true;
  config.query_pre_attn_scalar = 7.0f;
  config.sliding_window = 3;
  config.sliding_window_period = 2;
  config.rope_local_theta = 50.0f;
  config.validate();
  const std::string path = "/tmp/llm_gemma_fields.llmw";
  Model model(config, 96);
  llm::serialize::save_checkpoint(path, &model, 3);
  LLM_CHECK(llm::serialize::read_config(path) == config);
  std::remove(path.c_str());
}
