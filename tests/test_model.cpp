// Сборка модели: конфигурация, формы, каузальность, градиенты.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/random.h"
#include "nn/config.h"
#include "nn/model.h"
#include "nn/quantized_embedding.h"
#include "serialize/checkpoint.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::nn::Model;
using llm::nn::ModelConfig;

// Самая маленькая осмысленная конфигурация: тесты должны идти быстро, а все
// архитектурные развилки — присутствовать. Головы ключей вдвое реже голов
// запросов, поэтому GQA задействован.
ModelConfig test_config() {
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

LLM_TEST(Model, PresetsAreConsistent) {
  const ModelConfig presets[] = {ModelConfig::nano(), ModelConfig::tiny(),
                                 ModelConfig::small()};
  for (std::size_t i = 0; i < 3; ++i) {
    presets[i].validate();
    LLM_CHECK_EQ(presets[i].d_model % presets[i].n_heads,
                 static_cast<int64_t>(0));
    LLM_CHECK_EQ(presets[i].head_dim() % 2, static_cast<int64_t>(0));
  }
}

LLM_TEST(Model, ValidateRejectsBadConfig) {
  ModelConfig config = test_config();
  config.n_heads = 5;  // d_model на него не делится
  LLM_EXPECT_THROWS(config.validate());

  config = test_config();
  config.n_kv_heads = 3;  // число голов запросов на него не делится
  LLM_EXPECT_THROWS(config.validate());

  config = test_config();
  config.d_model = 4;
  config.n_heads = 4;  // размерность головы получилась бы нечётной для RoPE
  LLM_EXPECT_THROWS(config.validate());
}

LLM_TEST(Model, ParameterCountMatchesFormula) {
  // Формула в конфигурации и фактический набор параметров обязаны сходиться:
  // расхождение означало бы, что какой-то вес не попадает в оптимизатор.
  const ModelConfig presets[] = {test_config(), ModelConfig::nano(),
                                 ModelConfig::tiny()};
  for (std::size_t i = 0; i < 3; ++i) {
    Model model(presets[i], 1);
    LLM_CHECK_MSG(model.parameter_count() == presets[i].parameter_count(),
                  "пресет " << i << ": по факту " << model.parameter_count()
                            << ", по формуле " << presets[i].parameter_count());
  }
}

LLM_TEST(Model, NanoPresetSizeIsAsDocumented) {
  // Цифра из README: пресет nano — около 0.87 миллиона параметров.
  const ModelConfig config = ModelConfig::nano();
  LLM_CHECK_GT(config.parameter_count(), static_cast<int64_t>(800000));
  LLM_CHECK_LT(config.parameter_count(), static_cast<int64_t>(950000));
}

LLM_TEST(Model, ForwardShapes) {
  const ModelConfig config = test_config();
  Model model(config, 7);
  const int64_t batch = 3;
  const int64_t seq = 5;

  const Var logits =
      model.forward(random_ids(batch * seq, config.vocab_size, 1), batch, seq);
  LLM_CHECK(logits.shape() == llm::Shape({batch, seq, config.vocab_size}));
}

LLM_TEST(Model, ForwardRejectsWrongTokenCount) {
  Model model(test_config(), 7);
  LLM_EXPECT_THROWS(model.forward(std::vector<int32_t>(7, 0), 2, 5));
}

LLM_TEST(Model, ForwardRejectsTooLongSequence) {
  const ModelConfig config = test_config();
  Model model(config, 7);
  const int64_t too_long = config.max_seq_len + 1;
  LLM_EXPECT_THROWS(
      model.forward(random_ids(too_long, config.vocab_size, 2), 1, too_long));
}

LLM_TEST(Model, IsCausal) {
  // Главный тест модели.
  //
  // Изменение токена на позиции t не имеет права повлиять на логиты позиций
  // раньше t. Одной проверкой покрывается сразу многое: правильность маски,
  // правильность осей в RoPE, правильность перестановок голов и то, что
  // умножение запросов на ключи идёт в нужную сторону. Почти любая ошибка в
  // форме внимания ломает именно это свойство.
  //
  // Сравнение точное, а не с допуском. Закрытые позиции получают ровно нуль
  // после экспоненты минус бесконечности, а умножение на нуль даёт нуль
  // независимо от того, что изменилось: результат обязан совпасть побитово.
  const ModelConfig config = test_config();
  Model model(config, 11);
  const int64_t seq = 8;

  std::vector<int32_t> ids = random_ids(seq, config.vocab_size, 3);
  const Var original = model.forward(ids, 1, seq);

  for (int64_t changed = 1; changed < seq; ++changed) {
    std::vector<int32_t> modified = ids;
    modified[static_cast<std::size_t>(changed)] =
        (modified[static_cast<std::size_t>(changed)] + 1) %
        static_cast<int32_t>(config.vocab_size);
    const Var altered = model.forward(modified, 1, seq);

    for (int64_t position = 0; position < changed; ++position) {
      for (int64_t token = 0; token < config.vocab_size; ++token) {
        LLM_CHECK_MSG(original.value()(0, position, token) ==
                          altered.value()(0, position, token),
                      "изменение токена на позиции "
                          << changed << " повлияло на логит позиции "
                          << position << ", токен " << token);
      }
    }

    // И наоборот: на саму изменённую позицию влияние обязано быть.
    bool changed_something = false;
    for (int64_t token = 0; token < config.vocab_size; ++token) {
      if (original.value()(0, changed, token) !=
          altered.value()(0, changed, token)) {
        changed_something = true;
      }
    }
    LLM_CHECK_MSG(changed_something, "изменение токена на позиции "
                                         << changed
                                         << " ни на что не повлияло");
  }
}

LLM_TEST(Model, BatchItemsAreIndependent) {
  // Элементы батча не должны видеть друг друга. Ошибка в свёртке осей батча и
  // голов проявилась бы именно так.
  const ModelConfig config = test_config();
  Model model(config, 13);
  const int64_t seq = 6;

  const std::vector<int32_t> first = random_ids(seq, config.vocab_size, 4);
  const std::vector<int32_t> second = random_ids(seq, config.vocab_size, 5);

  std::vector<int32_t> together = first;
  together.insert(together.end(), second.begin(), second.end());

  const Var batched = model.forward(together, 2, seq);
  const Var alone = model.forward(first, 1, seq);

  for (int64_t position = 0; position < seq; ++position) {
    for (int64_t token = 0; token < config.vocab_size; ++token) {
      LLM_CHECK_MSG(batched.value()(0, position, token) ==
                        alone.value()(0, position, token),
                    "элемент батча зависит от соседа на позиции " << position);
    }
  }
}

LLM_TEST(Model, RepeatKvMapsQueryHeadToItsKvHead) {
  // Раскладка голов: голова запроса h обязана пользоваться головой ключей
  // h / repeats. Заполняем каждую голову ключей её номером и смотрим, что
  // получилось после размножения.
  const int64_t batch = 1;
  const int64_t kv_heads = 3;
  const int64_t repeats = 2;
  const int64_t seq = 2;
  const int64_t head_dim = 2;

  llm::Tensor source =
      llm::Tensor::zeros(llm::Shape({batch, kv_heads, seq, head_dim}));
  for (int64_t head = 0; head < kv_heads; ++head) {
    for (int64_t step = 0; step < seq; ++step) {
      for (int64_t channel = 0; channel < head_dim; ++channel) {
        source(0, head, step, channel) = static_cast<float>(head);
      }
    }
  }

  const Var repeated = llm::nn::repeat_kv(Var::constant(source), batch,
                                          kv_heads, repeats, seq, head_dim);
  LLM_CHECK(repeated.shape() ==
            llm::Shape({batch, kv_heads * repeats, seq, head_dim}));

  for (int64_t head = 0; head < kv_heads * repeats; ++head) {
    LLM_EXPECT_NEAR(repeated.value()(0, head, 0, 0),
                    static_cast<double>(head / repeats), 1e-6);
  }
}

LLM_TEST(Model, InitialLossIsNearUniform) {
  // Необученная модель ничего не знает и обязана предсказывать почти
  // равномерно, то есть потери около log(vocab_size). Заметное отклонение
  // означало бы, что инициализация выбивает логиты из рабочего диапазона
  // ещё до всякого обучения.
  const ModelConfig config = test_config();
  Model model(config, 17);
  const int64_t batch = 4;
  const int64_t seq = 8;

  const Var loss =
      model.loss(random_ids(batch * seq, config.vocab_size, 6), batch, seq);
  const double expected = std::log(static_cast<double>(config.vocab_size));
  LLM_EXPECT_NEAR(*loss.value().data(), expected, 0.15);
}

LLM_TEST(Model, InitialLossIsNearUniformForLargerVocab) {
  // То же на пресете с настоящим словарём: поправка инициализации выходных
  // проекций на глубину должна работать и там.
  ModelConfig config = ModelConfig::nano();
  config.max_seq_len = 16;
  Model model(config, 19);

  const Var loss = model.loss(random_ids(2 * 16, config.vocab_size, 7), 2, 16);
  LLM_EXPECT_NEAR(*loss.value().data(),
                  std::log(static_cast<double>(config.vocab_size)), 0.2);
}

LLM_TEST(Model, IsDeterministic) {
  const ModelConfig config = test_config();
  const std::vector<int32_t> ids = random_ids(6, config.vocab_size, 8);

  Model first(config, 23);
  Model second(config, 23);
  const Var a = first.forward(ids, 1, 6);
  const Var b = second.forward(ids, 1, 6);

  for (int64_t position = 0; position < 6; ++position) {
    for (int64_t token = 0; token < config.vocab_size; ++token) {
      LLM_CHECK(a.value()(0, position, token) == b.value()(0, position, token));
    }
  }
}

LLM_TEST(Model, EveryParameterReceivesGradient) {
  // Параметр без градиента означает, что он не участвует в вычислении потерь —
  // то есть либо забыт в прямом проходе, либо лишний.
  const ModelConfig config = test_config();
  Model model(config, 29);
  model.loss(random_ids(2 * 6, config.vocab_size, 9), 2, 6).backward();

  const std::vector<llm::nn::NamedParameter> parameters = model.parameters();
  LLM_CHECK_GT(parameters.size(), static_cast<std::size_t>(10));
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    LLM_CHECK_MSG(parameters[i].value->grad().defined(),
                  "параметр " << parameters[i].name << " не получил градиента");
    LLM_CHECK_MSG(
        parameters[i].value->grad().shape() == parameters[i].value->shape(),
        "у параметра " << parameters[i].name << " форма градиента "
                       << parameters[i].value->grad().shape() << " вместо "
                       << parameters[i].value->shape());
  }
}

LLM_TEST(Model, ParameterNamesAreUnique) {
  Model model(test_config(), 31);
  const std::vector<llm::nn::NamedParameter> parameters = model.parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    for (std::size_t j = i + 1; j < parameters.size(); ++j) {
      LLM_CHECK_MSG(parameters[i].name != parameters[j].name,
                    "имя параметра повторяется: " << parameters[i].name);
    }
  }
}

LLM_TEST(Model, TiedEmbeddingGetsGradientFromBothPaths) {
  // При связанных эмбеддингах одна матрица работает и на входе, и на выходе.
  // Её градиент обязан собрать вклады обоих путей — на этом проверяется, что
  // накопление в ленте действительно складывает, а не замещает.
  ModelConfig tied = test_config();
  ModelConfig untied = test_config();
  untied.tie_embeddings = false;

  Model tied_model(tied, 37);
  Model untied_model(untied, 37);

  const std::vector<int32_t> ids = random_ids(2 * 6, tied.vocab_size, 10);
  tied_model.loss(ids, 2, 6).backward();
  untied_model.loss(ids, 2, 6).backward();

  // У несвязанной модели таблица эмбеддингов получает градиент только от
  // поиска строк, и он заметно отличается от связанного случая.
  const std::vector<llm::nn::NamedParameter> tied_parameters =
      tied_model.parameters();
  const std::vector<llm::nn::NamedParameter> untied_parameters =
      untied_model.parameters();
  LLM_CHECK(tied_parameters[0].name == "token_embedding");
  LLM_CHECK(untied_parameters[0].name == "token_embedding");

  // В несвязанной модели строка неиспользованного токена остаётся без
  // градиента, в связанной — нет: она участвует в выходной проекции для
  // каждой позиции.
  bool found_difference = false;
  for (int64_t token = 0; token < tied.vocab_size; ++token) {
    if (std::fabs(tied_parameters[0].value->grad()(token, 0) -
                  untied_parameters[0].value->grad()(token, 0)) > 1e-8f) {
      found_difference = true;
    }
  }
  LLM_CHECK(found_difference);
  LLM_CHECK_EQ(untied_parameters.size(), tied_parameters.size() + 1);
}

LLM_TEST(Model, GradientsMatchNumericDifference) {
  // Сквозная численная проверка всей модели: возмущаем отдельные элементы
  // настоящих параметров и сравниваем изменение потерь с тем, что выдал
  // обратный проход.
  //
  // Проверяется не какая-то одна операция, а вся цепочка целиком, включая
  // связывание эмбеддингов, размножение голов и остаточные соединения.
  // Элементы выбираются случайно: перебирать все параметры дорого, а
  // выборки хватает, чтобы поймать систематическую ошибку.
  const ModelConfig config = test_config();
  Model model(config, 41);
  const int64_t batch = 2;
  const int64_t seq = 6;
  const std::vector<int32_t> ids =
      random_ids(batch * seq, config.vocab_size, 11);

  model.loss(ids, batch, seq).backward();

  std::vector<llm::nn::NamedParameter> parameters = model.parameters();
  llm::Rng rng(4711);
  const float step = 1e-2f;

  double worst = 0.0;
  int checked = 0;
  for (int trial = 0; trial < 60; ++trial) {
    llm::nn::NamedParameter& parameter = parameters[static_cast<std::size_t>(
        rng.index(static_cast<uint64_t>(parameters.size())))];
    llm::Tensor& values = parameter.value->value();
    const int64_t index =
        static_cast<int64_t>(rng.index(static_cast<uint64_t>(values.numel())));

    const float analytic = parameter.value->grad().data()[index];
    const float original = values.data()[index];

    llm::autograd::NoGradGuard no_grad;
    values.data()[index] = original + step;
    const double plus = *model.loss(ids, batch, seq).value().data();
    values.data()[index] = original - step;
    const double minus = *model.loss(ids, batch, seq).value().data();
    values.data()[index] = original;

    const double numeric = (plus - minus) / (2.0 * static_cast<double>(step));
    const double scale =
        std::max(1.0, std::fabs(static_cast<double>(analytic)));
    const double error =
        std::fabs(numeric - static_cast<double>(analytic)) / scale;

    worst = std::max(worst, error);
    ++checked;
    LLM_CHECK_MSG(error < 5e-3, "параметр " << parameter.name << ", элемент "
                                            << index << ": обратный проход дал "
                                            << analytic << ", численная оценка "
                                            << numeric << ", расхождение "
                                            << error);
  }
  LLM_CHECK_EQ(checked, 60);
}

// Масштабирование частот RoPE (у Gemma 3 4B и крупнее — linear, фактор 8) в
// transformers задано по виду слоя: оно у глобальных слоёв, а у скользящих с
// локальным основанием RoPE обычный. Единственный слой пресета gemma3 — окно
// (локальный): масштабирование не должно менять ни одного бита, а без
// локального основания (слой в том же месте, но частота общая) — обязано.
LLM_TEST(Model, RopeScalingSkipsLocalSlidingLayers) {
  const auto logits_of = [](const ModelConfig& config) {
    Model model(config, 11);
    const std::vector<int32_t> ids = {5, 9, 3, 7, 1, 8, 2, 6};
    const Var out = model.forward(ids, 1, 8);
    std::vector<float> values(static_cast<std::size_t>(out.numel()));
    for (int64_t i = 0; i < out.numel(); ++i) {
      values[static_cast<std::size_t>(i)] = out.value().data()[i];
    }
    return values;
  };
  ModelConfig plain = ModelConfig::gemma3();
  plain.n_layers = 1;  // слой 0 при периоде 6 — скользящий
  plain.validate();
  LLM_CHECK(plain.layer_is_sliding(0));
  LLM_CHECK(plain.layer_has_local_rope(0));
  ModelConfig scaled = plain;
  scaled.rope_scaling = ModelConfig::RopeScalingKind::kLinear;
  scaled.rope_scaling_factor = 8.0f;
  scaled.validate();
  const std::vector<float> base = logits_of(plain);
  const std::vector<float> local = logits_of(scaled);
  LLM_CHECK_EQ(base.size(), local.size());
  for (std::size_t i = 0; i < base.size(); ++i) {
    LLM_CHECK_MSG(base[i] == local[i],
                  "масштабирование RoPE изменило локальный слой, позиция " << i);
  }

  // Страж от пустоты: тот же слой без локального основания масштабируется.
  ModelConfig shared_theta = plain;
  shared_theta.rope_local_theta = 0.0f;
  shared_theta.validate();
  LLM_CHECK(!shared_theta.layer_has_local_rope(0));
  ModelConfig shared_scaled = shared_theta;
  shared_scaled.rope_scaling = ModelConfig::RopeScalingKind::kLinear;
  shared_scaled.rope_scaling_factor = 8.0f;
  shared_scaled.validate();
  const std::vector<float> a = logits_of(shared_theta);
  const std::vector<float> b = logits_of(shared_scaled);
  double largest = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    largest = std::max(largest, static_cast<double>(std::fabs(a[i] - b[i])));
  }
  LLM_CHECK_MSG(largest > 1e-4,
                "масштабирование RoPE не видно на глобальном слое: "
                    << largest);

  // Глобальный слой пресета (номер 5 при периоде 6) масштабируется.
  ModelConfig global_only = ModelConfig::gemma3();
  global_only.sliding_window = 0;  // все слои глобальные
  global_only.sliding_window_pattern = 0;
  global_only.n_layers = 1;
  global_only.validate();
  ModelConfig global_scaled = global_only;
  global_scaled.rope_scaling = ModelConfig::RopeScalingKind::kLinear;
  global_scaled.rope_scaling_factor = 8.0f;
  global_scaled.validate();
  const std::vector<float> g0 = logits_of(global_only);
  const std::vector<float> g1 = logits_of(global_scaled);
  double global_gap = 0.0;
  for (std::size_t i = 0; i < g0.size(); ++i) {
    global_gap =
        std::max(global_gap, static_cast<double>(std::fabs(g0[i] - g1[i])));
  }
  LLM_CHECK_MSG(global_gap > 1e-4,
                "масштабирование не действует на глобальный слой: "
                    << global_gap);
}

LLM_TEST(Model, GemmaPresetsAreConsistentAndRun) {
  const ModelConfig presets[] = {ModelConfig::gemma1(), ModelConfig::gemma2(),
                                 ModelConfig::gemma3(), ModelConfig::gemma4()};
  for (std::size_t i = 0; i < 4; ++i) {
    presets[i].validate();
    LLM_CHECK(presets[i].norm == llm::nn::NormKind::kGemmaRmsNorm ||
              presets[i].norm == llm::nn::NormKind::kRmsNorm);
    LLM_CHECK(presets[i].ffn == llm::nn::FfnKind::kGeGlu);
    LLM_CHECK(presets[i].scale_embeddings);
    Model model(presets[i], 7);
    LLM_CHECK_MSG(model.parameter_count() == presets[i].parameter_count(),
                  "пресет gemma " << i << ": по факту "
                                  << model.parameter_count() << ", по формуле "
                                  << presets[i].parameter_count());
    const std::vector<int32_t> ids = {1, 2, 3, 4};
    const Var logits = model.forward(ids, 1, 4);
    LLM_CHECK_EQ(logits.shape().rank(), 3);
    LLM_CHECK_EQ(logits.shape().dim(2), presets[i].vocab_size);
    for (int64_t k = 0; k < logits.numel(); ++k) {
      LLM_CHECK(std::isfinite(static_cast<double>(logits.value().data()[k])));
    }

    // У Gemma 1-3 масштабы нормировок стартуют с нуля: эффективный множитель
    // (1 + w) на старте равен единице. У Gemma 4 обычный RMSNorm с весом 1.
    const float expected_norm_start =
        presets[i].norm == llm::nn::NormKind::kGemmaRmsNorm ? 0.0f : 1.0f;
    const std::vector<llm::nn::NamedParameter> params = model.parameters();
    for (std::size_t p = 0; p < params.size(); ++p) {
      if (params[p].name == "block.0.attention_norm.weight") {
        for (int64_t k = 0; k < params[p].value->value().numel(); ++k) {
          LLM_CHECK_EQ(params[p].value->value().data()[k],
                       expected_norm_start);
        }
      }
      if (params[p].name == "block.0.attention.query_norm") {
        for (int64_t k = 0; k < params[p].value->value().numel(); ++k) {
          LLM_CHECK_EQ(params[p].value->value().data()[k],
                       expected_norm_start);
        }
      }
    }
  }

  const ModelConfig& g1 = presets[0];
  LLM_CHECK(!g1.sandwich_norm);
  LLM_CHECK(!g1.qk_norm);
  LLM_CHECK_EQ(g1.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK_EQ(g1.attn_logit_softcapping, 0.0f);

  const ModelConfig& g2 = presets[1];
  LLM_CHECK(g2.sandwich_norm);
  LLM_CHECK(!g2.qk_norm);
  LLM_CHECK(g2.attn_logit_softcapping > 0.0f);
  LLM_CHECK(g2.final_logit_softcapping > 0.0f);
  LLM_CHECK(g2.layer_is_sliding(0));
  LLM_CHECK(!g2.layer_is_sliding(1));

  const ModelConfig& g3 = presets[2];
  LLM_CHECK(g3.qk_norm);
  LLM_CHECK(g3.sandwich_norm);
  LLM_CHECK_EQ(g3.head_dim(), static_cast<int64_t>(64));
  LLM_CHECK(g3.rope_local_theta > 0.0f);
  for (int64_t layer = 0; layer < 5; ++layer) {
    LLM_CHECK(g3.layer_is_sliding(layer));
  }
  LLM_CHECK(!g3.layer_is_sliding(5));

  const ModelConfig& g4 = presets[3];
  LLM_CHECK(g4.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(g4.sandwich_norm);
  LLM_CHECK(g4.qk_norm);
  LLM_CHECK(g4.v_norm);
  LLM_CHECK(g4.layer_output_scale);
  LLM_CHECK_EQ(g4.ple_dim, static_cast<int64_t>(32));
  LLM_CHECK_EQ(g4.shared_kv_layers, static_cast<int64_t>(5));
  LLM_CHECK_EQ(g4.head_dim(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(g4.layer_head_dim_at(0), static_cast<int64_t>(16));
  LLM_CHECK_EQ(g4.layer_head_dim_at(4), static_cast<int64_t>(32));
  LLM_CHECK_EQ(g4.layer_ffn_hidden_at(0), static_cast<int64_t>(128));
  LLM_CHECK_EQ(g4.layer_ffn_hidden_at(4), static_cast<int64_t>(256));
  LLM_CHECK(g4.layer_is_sliding(0));
  LLM_CHECK(!g4.layer_is_sliding(4));
  LLM_CHECK(g4.layer_has_kv(3));
  LLM_CHECK(!g4.layer_has_kv(5));
  LLM_CHECK_EQ(g4.layer_kv_source(5), static_cast<int64_t>(3));
  LLM_CHECK_EQ(g4.layer_kv_source(9), static_cast<int64_t>(4));
  LLM_CHECK_EQ(g4.rope_freqs.size(), static_cast<std::size_t>(16));
  LLM_CHECK_EQ(g4.rope_freqs[0], 1.0f);
  LLM_CHECK(g4.rope_freqs[15] > 1.0e10f);
}

LLM_TEST(Model, Gemma4ForwardMatchesKvCache) {
  ModelConfig config = ModelConfig::gemma4();
  config.vocab_size = 32;
  config.max_seq_len = 32;
  config.validate();
  Model model(config, 23);
  // Длина больше скользящего окна Gemma 4 (16): проверяем и кольцевой кэш,
  // и shared-слои, читающие локальный слой-источник.
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 24; ++i) {
    ids.push_back(static_cast<int32_t>((i * 7 + 3) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  llm::nn::KvCache cache(config, 1);
  // KV-кэш штатно работает без построения ленты autograd.
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < seq; ++pos) {
    const llm::Tensor step =
        model.forward(
                 std::vector<int32_t>(1, ids[static_cast<std::size_t>(pos)]),
                 1, 1, pos, &cache)
            .value()
            .contiguous();
    const float* expected = full.data() + pos * config.vocab_size;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], expected[v], 1e-3);
    }
  }
}

LLM_TEST(Model, Qwen3PresetIsConsistentAndRuns) {
  const ModelConfig config = ModelConfig::qwen3();
  config.validate();
  LLM_CHECK(config.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(config.ffn == llm::nn::FfnKind::kSwiGlu);
  LLM_CHECK(config.qk_norm);
  LLM_CHECK(!config.scale_embeddings);
  LLM_CHECK(!config.sandwich_norm);
  LLM_CHECK_EQ(config.head_dim_override, static_cast<int64_t>(32));
  LLM_CHECK_EQ(config.head_dim(), static_cast<int64_t>(32));
  // d_model / n_heads = 16, a head_dim Qwen3 задаёт отдельно.
  LLM_CHECK_EQ(config.d_model / config.n_heads, static_cast<int64_t>(16));
  LLM_EXPECT_NEAR(config.rope_theta, 1000000.0, 1e-3);

  Model model(config, 13);
  LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                "пресет qwen3: по факту " << model.parameter_count()
                                          << ", по формуле "
                                          << config.parameter_count());
  const std::vector<int32_t> ids = {1, 2, 3, 4};
  const Var logits = model.forward(ids, 1, 4);
  LLM_CHECK_EQ(logits.shape().rank(), 3);
  LLM_CHECK_EQ(logits.shape().dim(2), config.vocab_size);
  for (int64_t k = 0; k < logits.numel(); ++k) {
    LLM_CHECK(std::isfinite(static_cast<double>(logits.value().data()[k])));
  }

  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  bool saw_query_norm = false;
  bool saw_key_norm = false;
  for (std::size_t p = 0; p < params.size(); ++p) {
    if (params[p].name == "block.0.attention.query_norm") {
      saw_query_norm = true;
      const int64_t count = params[p].value->value().numel();
      LLM_CHECK_EQ(count, static_cast<int64_t>(32));
      for (int64_t k = 0; k < count; ++k) {
        LLM_CHECK_EQ(params[p].value->value().data()[k], 1.0f);
      }
    }
    if (params[p].name == "block.0.attention.key_norm") {
      saw_key_norm = true;
    }
  }
  LLM_CHECK(saw_query_norm);
  LLM_CHECK(saw_key_norm);
}

LLM_TEST(Model, Qwen3ForwardMatchesKvCache) {
  ModelConfig config = ModelConfig::qwen3();
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 31);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  llm::nn::KvCache cache(config, 1);
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < seq; ++pos) {
    const llm::Tensor step =
        model.forward(
                 std::vector<int32_t>(1, ids[static_cast<std::size_t>(pos)]),
                 1, 1, pos, &cache)
            .value()
            .contiguous();
    const float* expected = full.data() + pos * config.vocab_size;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], expected[v], 1e-3);
    }
  }
}

LLM_TEST(Model, Qwen2PresetIsConsistentAndRuns) {
  const ModelConfig config = ModelConfig::qwen2();
  config.validate();
  LLM_CHECK(config.norm == llm::nn::NormKind::kRmsNorm);
  LLM_CHECK(config.ffn == llm::nn::FfnKind::kSwiGlu);
  LLM_CHECK(config.attention_bias);
  LLM_CHECK(!config.qk_norm);
  LLM_CHECK(!config.scale_embeddings);
  LLM_CHECK(!config.sandwich_norm);
  LLM_CHECK_EQ(config.head_dim_override, static_cast<int64_t>(0));
  LLM_CHECK_EQ(config.head_dim(), static_cast<int64_t>(16));
  LLM_EXPECT_NEAR(config.rope_theta, 1000000.0, 1e-3);

  Model model(config, 17);
  LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                "пресет qwen2: по факту " << model.parameter_count()
                                          << ", по формуле "
                                          << config.parameter_count());
  const std::vector<int32_t> ids = {1, 2, 3, 4};
  const Var logits = model.forward(ids, 1, 4);
  LLM_CHECK_EQ(logits.shape().rank(), 3);
  LLM_CHECK_EQ(logits.shape().dim(2), config.vocab_size);
  for (int64_t k = 0; k < logits.numel(); ++k) {
    LLM_CHECK(std::isfinite(static_cast<double>(logits.value().data()[k])));
  }

  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  bool saw_q_bias = false;
  bool saw_k_bias = false;
  bool saw_v_bias = false;
  for (std::size_t p = 0; p < params.size(); ++p) {
    if (params[p].name == "block.0.attention.query.bias") {
      saw_q_bias = true;
      LLM_CHECK_EQ(params[p].value->value().numel(),
                   config.n_heads * config.head_dim());
      for (int64_t k = 0; k < params[p].value->value().numel(); ++k) {
        LLM_CHECK_EQ(params[p].value->value().data()[k], 0.0f);
      }
    }
    if (params[p].name == "block.0.attention.key.bias") {
      saw_k_bias = true;
      LLM_CHECK_EQ(params[p].value->value().numel(),
                   config.n_kv_heads * config.head_dim());
    }
    if (params[p].name == "block.0.attention.value.bias") {
      saw_v_bias = true;
      LLM_CHECK_EQ(params[p].value->value().numel(),
                   config.n_kv_heads * config.head_dim());
    }
  }
  LLM_CHECK(saw_q_bias);
  LLM_CHECK(saw_k_bias);
  LLM_CHECK(saw_v_bias);
}

LLM_TEST(Model, Qwen2ForwardMatchesKvCache) {
  ModelConfig config = ModelConfig::qwen2();
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 37);
  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  llm::nn::KvCache cache(config, 1);
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < seq; ++pos) {
    const llm::Tensor step =
        model.forward(
                 std::vector<int32_t>(1, ids[static_cast<std::size_t>(pos)]),
                 1, 1, pos, &cache)
            .value()
            .contiguous();
    const float* expected = full.data() + pos * config.vocab_size;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], expected[v], 1e-3);
    }
  }
}

LLM_TEST(Model, Qwen35PresetRunsAndMatchesKvCache) {
  ModelConfig config = ModelConfig::qwen35();
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  LLM_CHECK(config.has_qwen35_features());
  LLM_CHECK(config.layer_is_linear_attention(0));
  LLM_CHECK(config.layer_is_linear_attention(2));
  LLM_CHECK(!config.layer_is_linear_attention(3));
  LLM_CHECK(config.qk_norm);
  LLM_CHECK(config.attn_output_gate);
  LLM_CHECK_EQ(config.partial_rope_dim, static_cast<int64_t>(8));

  Model model(config, 43);
  LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                "пресет qwen35: по факту " << model.parameter_count()
                                           << ", по формуле "
                                           << config.parameter_count());
  bool saw_linear_attn = false;
  bool saw_full_attn = false;
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name == "block.0.linear_attention.a_log") {
      saw_linear_attn = true;
    }
    if (params[i].name == "block.3.attention.query.weight") {
      saw_full_attn = true;
      LLM_CHECK_EQ(params[i].value->value().dim(1),
                   config.n_heads * 2 * config.head_dim());
    }
  }
  LLM_CHECK(saw_linear_attn);
  LLM_CHECK(saw_full_attn);

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2};
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }

  llm::nn::KvCache cache(config, 1);
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < seq; ++pos) {
    const llm::Tensor step =
        model.forward(
                 std::vector<int32_t>(1, ids[static_cast<std::size_t>(pos)]),
                 1, 1, pos, &cache)
            .value()
            .contiguous();
    const float* expected = full.data() + pos * config.vocab_size;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], expected[v], 1e-3);
    }
  }
  cache.reset();
  LLM_CHECK_EQ(cache.length(), static_cast<int64_t>(0));
  const llm::Tensor again =
      model.forward(ids, 1, seq, 0, &cache).value().contiguous();
  for (int64_t i = 0; i < again.numel(); ++i) {
    LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
  }
}

LLM_TEST(Model, TesseraPresetsAreConsistentAndRun) {
  const ModelConfig presets[] = {
      ModelConfig::tessera(), ModelConfig::tessera_long(),
      ModelConfig::tessera_hybrid(), ModelConfig::tessera_shared(),
      ModelConfig::tessera_wide(), ModelConfig::tessera_wide_hd64()};
  for (std::size_t i = 0; i < 6; ++i) {
    const ModelConfig& config = presets[i];
    config.validate();
    LLM_CHECK(config.norm == llm::nn::NormKind::kRmsNorm);
    LLM_CHECK(config.position == llm::nn::PositionKind::kRope);
    LLM_CHECK(config.ffn == llm::nn::FfnKind::kSwiGlu);
    LLM_CHECK(config.qk_norm);
    // После 01_vnorm_off V-норма отключена во всех Tessera-пресетах.
    LLM_CHECK(!config.v_norm);
    LLM_CHECK(config.tie_embeddings);
    LLM_CHECK(!config.attention_bias && !config.mlp_bias);
    LLM_CHECK_EQ(config.attn_logit_softcapping, 0.0f);
    LLM_CHECK_EQ(config.final_logit_softcapping, 0.0f);
    Model model(config, 101 + static_cast<int>(i));
    LLM_CHECK_MSG(model.parameter_count() == config.parameter_count(),
                  "tessera " << i << ": по факту " << model.parameter_count()
                             << ", по формуле " << config.parameter_count());
    const std::vector<int32_t> ids = {1, 2, 3, 4};
    const Var logits = model.forward(ids, 1, 4);
    LLM_CHECK_EQ(logits.shape().rank(), 3);
    LLM_CHECK_EQ(logits.shape().dim(2), config.vocab_size);
    for (int64_t k = 0; k < logits.numel(); ++k) {
      LLM_CHECK(std::isfinite(static_cast<double>(logits.value().data()[k])));
    }
  }

  const ModelConfig& core = presets[0];
  LLM_CHECK(!core.v_norm);
  LLM_CHECK_EQ(core.rope_theta, 1000000.0f);
  LLM_CHECK_EQ(core.n_heads / core.n_kv_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(core.head_dim(), static_cast<int64_t>(32));

  const ModelConfig& long_config = presets[1];
  LLM_CHECK(long_config.layer_is_sliding(0));
  LLM_CHECK(!long_config.layer_is_sliding(5));
  LLM_CHECK_EQ(long_config.rope_theta_at(0), 10000.0f);
  LLM_CHECK_EQ(long_config.rope_theta_at(5), 1000000.0f);
  LLM_CHECK_EQ(long_config.partial_rope_dim_at(0), static_cast<int64_t>(0));
  LLM_CHECK_EQ(long_config.partial_rope_dim_at(5), static_cast<int64_t>(8));
  LLM_CHECK(long_config.layer_output_scale);

  const ModelConfig& hybrid = presets[2];
  LLM_CHECK(hybrid.has_qwen35_features());
  LLM_CHECK(hybrid.layer_is_linear_attention(0));
  LLM_CHECK(!hybrid.layer_is_linear_attention(3));
  LLM_CHECK(hybrid.attn_output_gate);
  LLM_CHECK_EQ(hybrid.partial_rope_dim, static_cast<int64_t>(8));

  // Закреплённые чемпионы: long/shared получили sandwich_norm; добавлены
  // именованные wide-пресеты (11_wide_long_sandwich / 12_wide_long_hd64).
  LLM_CHECK(long_config.sandwich_norm);
  LLM_CHECK_EQ(long_config.parameter_count(), static_cast<int64_t>(362438));

  const ModelConfig& shared = presets[3];
  LLM_CHECK(shared.layer_has_kv(0));
  LLM_CHECK(shared.layer_has_kv(1));
  LLM_CHECK(!shared.layer_has_kv(2));
  LLM_CHECK_EQ(shared.layer_kv_source(2), static_cast<int64_t>(0));
  LLM_CHECK_EQ(shared.layer_kv_source(4), static_cast<int64_t>(1));
  LLM_CHECK_EQ(shared.shared_kv_rank, static_cast<int64_t>(4));
  LLM_CHECK(shared.sandwich_norm);
  LLM_CHECK_EQ(shared.parameter_count(), static_cast<int64_t>(331584));

  const ModelConfig& wide = presets[4];
  LLM_CHECK(wide.sandwich_norm);
  LLM_CHECK_EQ(wide.d_model, static_cast<int64_t>(128));
  LLM_CHECK_EQ(wide.ffn_hidden, static_cast<int64_t>(352));
  LLM_CHECK_EQ(wide.n_layers, static_cast<int64_t>(6));
  LLM_CHECK_EQ(wide.head_dim(), static_cast<int64_t>(32));
  LLM_CHECK_EQ(wide.parameter_count(), static_cast<int64_t>(1240582));

  const ModelConfig& wide_hd64 = presets[5];
  LLM_CHECK_EQ(wide_hd64.head_dim(), static_cast<int64_t>(64));
  LLM_CHECK_EQ(wide_hd64.parameter_count(), static_cast<int64_t>(1535878));
  LLM_CHECK_EQ(wide_hd64.sandwich_norm, true);

  // GeGLU остаётся переключаемой опцией FFN.
  ModelConfig geglu = ModelConfig::tessera();
  geglu.ffn = llm::nn::FfnKind::kGeGlu;
  geglu.validate();
  Model geglu_model(geglu, 17);
  LLM_CHECK_EQ(geglu_model.parameter_count(), geglu.parameter_count());
}

LLM_TEST(Model, TesseraForwardMatchesKvCache) {
  const ModelConfig presets[] = {
      ModelConfig::tessera(), ModelConfig::tessera_long(),
      ModelConfig::tessera_hybrid(), ModelConfig::tessera_shared()};
  for (std::size_t index = 0; index < 4; ++index) {
    ModelConfig config = presets[index];
    config.vocab_size = 32;
    config.max_seq_len = 32;
    config.validate();
    Model model(config, 23 + static_cast<int>(index));
    // 20 > окна 16 у tessera_long — проверяем кольцевой кэш.
    std::vector<int32_t> ids;
    for (int64_t i = 0; i < 20; ++i) {
      ids.push_back(static_cast<int32_t>((i * 5 + 2) % 31 + 1));
    }
    const int64_t seq = static_cast<int64_t>(ids.size());
    const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
    for (int64_t i = 0; i < full.numel(); ++i) {
      LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
    }
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1, ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(
            std::fabs(step.data()[v] - expected[v]) < 1e-3f,
            "tessera " << index << " pos " << pos << " v " << v << ": "
                       << step.data()[v] << " vs " << expected[v]);
      }
    }
    cache.reset();
    LLM_CHECK_EQ(cache.length(), static_cast<int64_t>(0));
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
}

LLM_TEST(Model, DeepSeekMlaPresetAndKvCacheMatches) {
  const ModelConfig preset = ModelConfig::deepseek_mla();
  LLM_CHECK(preset.uses_mla());
  LLM_CHECK_EQ(preset.mla_kv_rank, static_cast<int64_t>(16));
  LLM_CHECK_EQ(preset.mla_rope_dim, static_cast<int64_t>(16));
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1535968));
  LLM_CHECK(ModelConfig::by_name("deepseek_mla") == preset);
  {
    Model preset_model(preset, 41);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool has_mla_params = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name.find("mla_") != std::string::npos) {
        has_mla_params = true;
      }
      LLM_CHECK_MSG(params[i].name.find(".key.weight") == std::string::npos,
                    "у MLA не должно быть обычного key.weight: "
                        << params[i].name);
    }
    LLM_CHECK(has_mla_params);
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 32;
  config.validate();
  Model model(config, 42);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 20; ++i) {
    ids.push_back(static_cast<int32_t>((i * 5 + 2) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  llm::nn::KvCache cache(config, 1);
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < seq; ++pos) {
    const llm::Tensor step =
        model
            .forward(std::vector<int32_t>(1, ids[static_cast<std::size_t>(pos)]),
                     1, 1, pos, &cache)
            .value()
            .contiguous();
    const float* expected = full.data() + pos * config.vocab_size;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_CHECK_MSG(
          std::fabs(step.data()[v] - expected[v]) < 1e-3f,
          "MLA pos " << pos << " v " << v << ": " << step.data()[v]
                     << " vs " << expected[v]);
    }
  }
  cache.reset();
  const llm::Tensor again =
      model.forward(ids, 1, seq, 0, &cache).value().contiguous();
  for (int64_t i = 0; i < again.numel(); ++i) {
    LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
  }
}

LLM_TEST(Model, DeepSeekMlaBackwardIsFinite) {
  ModelConfig config = ModelConfig::deepseek_mla();
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 43);
  const std::vector<int32_t> ids = random_ids(2 * 8, config.vocab_size, 44);
  Var loss = model.loss(ids, 2, 8);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  const std::vector<llm::nn::NamedParameter> parameters = model.parameters();
  bool saw_mla_grad = false;
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const llm::Tensor& grad = parameters[i].value->grad();
    LLM_CHECK_MSG(grad.defined(),
                  "MLA: параметр " << parameters[i].name
                                   << " не получил градиента");
    LLM_CHECK(grad.shape() == parameters[i].value->shape());
    double sum_abs = 0.0;
    for (int64_t index = 0; index < grad.numel(); ++index) {
      const double value = static_cast<double>(grad.data()[index]);
      LLM_CHECK_MSG(std::isfinite(value),
                    "MLA: не-конечный градиент у параметра "
                        << parameters[i].name << "[" << index << "]");
      sum_abs += std::fabs(value);
    }
    if (parameters[i].name.find("mla_") != std::string::npos &&
        sum_abs > 0.0) {
      saw_mla_grad = true;
    }
  }
  LLM_CHECK(saw_mla_grad);
}

LLM_TEST(Model, DeepSeekMlaValidationRejectsBadConfigs) {
  const ModelConfig base = ModelConfig::deepseek_mla();
  base.validate();
  {
    ModelConfig bad = base;
    bad.mla_rope_dim = 15;
    LLM_EXPECT_THROWS(bad.validate());
  }
  {
    ModelConfig bad = base;
    bad.mla_kv_rank = 0;
    bad.mla_rope_dim = 16;
    LLM_EXPECT_THROWS(bad.validate());
  }
  {
    ModelConfig bad = base;
    bad.n_kv_heads = 2;
    LLM_EXPECT_THROWS(bad.validate());
  }
  {
    ModelConfig bad = base;
    bad.qk_norm = true;
    LLM_EXPECT_THROWS(bad.validate());
  }
  {
    ModelConfig bad = base;
    bad.sliding_window = 16;
    bad.sliding_window_pattern = 2;
    LLM_EXPECT_THROWS(bad.validate());
  }
}

// Роутер с единичной матрицей весов: при d_model == n_routed_experts логиты
// равны самому входу, и ожидания считаются руками без знания раскладки весов.
llm::nn::MoEFeedForward make_identity_router_moe(const ModelConfig& config) {
  llm::Rng rng(5);
  llm::nn::MoEFeedForward moe(config, 0, &rng);
  std::vector<llm::nn::NamedParameter> params;
  moe.collect("moe", &params);
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name == "moe.router.weight") {
      llm::Tensor& weight = params[i].value->value();
      const int64_t n = config.d_model;
      LLM_CHECK_EQ(weight.numel(), n * n);
      float* data = weight.data();
      for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
          data[r * n + c] = r == c ? 1.0f : 0.0f;
        }
      }
    }
  }
  return moe;
}

ModelConfig tiny_moe_config(int64_t top_k) {
  ModelConfig config = test_config();
  config.d_model = 4;
  config.n_heads = 2;
  config.n_kv_heads = 1;
  config.ffn_hidden = 8;
  config.n_routed_experts = 4;
  config.top_k_experts = top_k;
  config.moe_ffn_hidden = 8;
  return config;
}

// softmax-роутер без norm_topk_prob: вес выбранного эксперта — сырая
// вероятность softmax (как в HF DeepSeek-V2 / Qwen-MoE), а не единица после
// деления на сумму top-k. Sigmoid-роутер при том же флаге по-прежнему делит.
LLM_TEST(Model, MoeSoftmaxGatesStayRawWithoutNormTopk) {
  const std::vector<float> values = {0.5f, 2.0f, -1.0f, 0.0f,
                                     1.0f, -0.5f, 0.25f, 3.0f};
  const llm::Tensor input_tensor =
      llm::Tensor::from_values(llm::Shape({1, 2, 4}), values);
  ModelConfig normalized = tiny_moe_config(1);
  normalized.moe_norm_topk_prob = true;
  ModelConfig raw = tiny_moe_config(1);
  raw.moe_norm_topk_prob = false;
  const llm::Tensor with_norm =
      make_identity_router_moe(normalized)
          .forward(Var::constant(input_tensor))
          .value()
          .contiguous();
  const llm::Tensor without_norm =
      make_identity_router_moe(raw)
          .forward(Var::constant(input_tensor))
          .value()
          .contiguous();
  for (int64_t t = 0; t < 2; ++t) {
    double sum = 0.0;
    float maximum = values[static_cast<std::size_t>(t * 4)];
    for (int64_t e = 0; e < 4; ++e) {
      maximum = std::max(maximum, values[static_cast<std::size_t>(t * 4 + e)]);
    }
    for (int64_t e = 0; e < 4; ++e) {
      sum += std::exp(
          static_cast<double>(values[static_cast<std::size_t>(t * 4 + e)]) -
          maximum);
    }
    const float top_probability = static_cast<float>(1.0 / sum);
    for (int64_t d = 0; d < 4; ++d) {
      const float expected = top_probability * with_norm.data()[t * 4 + d];
      LLM_CHECK_MSG(std::fabs(without_norm.data()[t * 4 + d] - expected) <
                        1e-5f,
                    "токен " << t << " канал " << d << ": "
                             << without_norm.data()[t * 4 + d] << " vs "
                             << expected);
    }
  }
  // Охрана: sigmoid-роутер при norm=false нормирует (иначе веса не
  // ограничены), то есть совпадает с norm=true.
  ModelConfig sigmoid_raw = tiny_moe_config(1);
  sigmoid_raw.moe_sigmoid_score = true;
  ModelConfig sigmoid_norm = sigmoid_raw;
  sigmoid_norm.moe_norm_topk_prob = true;
  const llm::Tensor a = make_identity_router_moe(sigmoid_raw)
                            .forward(Var::constant(input_tensor))
                            .value()
                            .contiguous();
  const llm::Tensor b = make_identity_router_moe(sigmoid_norm)
                            .forward(Var::constant(input_tensor))
                            .value()
                            .contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(std::fabs(a.data()[i] - b.data()[i]) < 1e-4f,
                  "sigmoid i=" << i << ": " << a.data()[i] << " vs "
                               << b.data()[i]);
  }
}

// Aux-loss по слоям — формула DeepSeek-V2: coef * E/K * Σ_e (hits_e/T) * P_e.
LLM_TEST(Model, MoePerLayerAuxLossFollowsDeepSeekV2) {
  const std::vector<float> values = {0.5f, 2.0f, -1.0f, 0.0f,
                                     1.0f, -0.5f, 0.25f, 3.0f};
  ModelConfig config = tiny_moe_config(2);
  config.moe_aux_loss_coef = 0.1f;
  const llm::nn::MoEFeedForward moe = make_identity_router_moe(config);
  std::vector<Var> aux;
  moe.forward(Var::constant(llm::Tensor::from_values(llm::Shape({1, 2, 4}),
                                                      values)),
              nullptr, &aux);
  LLM_CHECK_EQ(static_cast<int64_t>(aux.size()), static_cast<int64_t>(1));
  std::vector<double> mean_probs(4, 0.0);
  std::vector<double> hits(4, 0.0);
  for (int64_t t = 0; t < 2; ++t) {
    double sum = 0.0;
    std::vector<double> p(4);
    for (int64_t e = 0; e < 4; ++e) {
      p[static_cast<std::size_t>(e)] =
          std::exp(static_cast<double>(values[static_cast<std::size_t>(t * 4 + e)]));
      sum += p[static_cast<std::size_t>(e)];
    }
    std::vector<int> order = {0, 1, 2, 3};
    std::sort(order.begin(), order.end(), [&](int x, int y) {
      return p[static_cast<std::size_t>(x)] > p[static_cast<std::size_t>(y)];
    });
    for (int64_t e = 0; e < 4; ++e) {
      mean_probs[static_cast<std::size_t>(e)] +=
          p[static_cast<std::size_t>(e)] / sum / 2.0;
    }
    hits[static_cast<std::size_t>(order[0])] += 1.0;
    hits[static_cast<std::size_t>(order[1])] += 1.0;
  }
  double expected = 0.0;
  for (std::size_t e = 0; e < 4; ++e) {
    expected += hits[e] / 2.0 * mean_probs[e];
  }
  expected *= 0.1 * 4.0 / 2.0;
  const float actual = *aux[0].value().data();
  LLM_CHECK_MSG(std::fabs(static_cast<double>(actual) - expected) < 1e-5,
                "aux " << actual << " vs " << expected);
}

// Источник shared KV — последний KV-слой того же типа (HF kv_sharing_modes),
// а не фиксированные from-2 / from-1: здесь последний KV-слой (5) локальный.
LLM_TEST(Model, SharedKvSourceIsLastLayerOfSameType) {
  ModelConfig config = ModelConfig::gemma4();
  // Слои: 0-3 локальные, 4 глобальный, 5 локальный | 6-8 локальные, 9 глобальный.
  config.shared_kv_layers = 4;
  config.validate();
  LLM_CHECK_EQ(config.layer_kv_source(2), static_cast<int64_t>(2));
  LLM_CHECK_EQ(config.layer_kv_source(6), static_cast<int64_t>(5));
  LLM_CHECK_EQ(config.layer_kv_source(7), static_cast<int64_t>(5));
  LLM_CHECK_EQ(config.layer_kv_source(8), static_cast<int64_t>(5));
  LLM_CHECK_EQ(config.layer_kv_source(9), static_cast<int64_t>(4));
  // Стандартное расположение (последний KV-слой глобальный) не изменилось.
  const ModelConfig standard = ModelConfig::gemma4();
  LLM_CHECK_EQ(standard.layer_kv_source(5), static_cast<int64_t>(3));
  LLM_CHECK_EQ(standard.layer_kv_source(9), static_cast<int64_t>(4));
  llm::nn::Model model(config, 3);
  const std::vector<int32_t> ids = random_ids(6, config.vocab_size, 17);
  const llm::Tensor logits = model.forward(ids, 1, 6).value().contiguous();
  for (int64_t i = 0; i < logits.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(logits.data()[i])));
  }
}

LLM_TEST(Model, DeepSeekMoePresetsWork) {
  const ModelConfig v2 = ModelConfig::deepseek_v2();
  const ModelConfig v3 = ModelConfig::deepseek_v3();
  LLM_CHECK(v2.uses_mla() && v2.uses_moe());
  LLM_CHECK(v3.uses_mla() && v3.uses_moe());
  LLM_CHECK_EQ(v2.parameter_count(), static_cast<int64_t>(1530592));
  LLM_CHECK_EQ(v3.parameter_count(), static_cast<int64_t>(1538320));
  LLM_CHECK_EQ(v3.mtp_depth, static_cast<int64_t>(1));
  LLM_CHECK_EQ(v2.mtp_depth, static_cast<int64_t>(0));
  LLM_CHECK_EQ(v2.moe_balance_bias_gamma, 0.0f);
  LLM_CHECK_EQ(v3.moe_balance_bias_gamma, 0.001f);
  LLM_CHECK(ModelConfig::by_name("deepseek_v2") == v2);
  LLM_CHECK(ModelConfig::by_name("deepseek_v3") == v3);
  LLM_CHECK_EQ(v2.n_routed_experts, static_cast<int64_t>(8));
  LLM_CHECK_EQ(v2.top_k_experts, static_cast<int64_t>(2));
  LLM_CHECK_EQ(v2.n_shared_experts, static_cast<int64_t>(2));
  LLM_CHECK_EQ(v3.n_shared_experts, static_cast<int64_t>(1));
  LLM_CHECK(v3.moe_sigmoid_score);
  LLM_CHECK(!v2.moe_sigmoid_score);

  const ModelConfig presets[] = {v2, v3};
  for (std::size_t index = 0; index < 2; ++index) {
    const ModelConfig& preset = presets[index];
    Model preset_model(preset, 61 + static_cast<int>(index));
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_router = false;
    bool saw_expert = false;
    bool saw_shared = false;
    bool saw_balance_bias = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      const std::string& name = params[i].name;
      LLM_CHECK_MSG(name.find(".mlp.") == std::string::npos,
                    "у MoE не должно быть dense mlp: " << name);
      if (name.find(".moe.router.weight") != std::string::npos) {
        saw_router = true;
      }
      if (name.find(".moe.experts.7.") != std::string::npos) {
        saw_expert = true;
      }
      if (name.find(".moe.shared.") != std::string::npos) {
        saw_shared = true;
      }
      if (name.find(".moe.balance_bias") != std::string::npos) {
        saw_balance_bias = true;
        LLM_CHECK(!params[i].value->requires_grad());
      }
    }
    LLM_CHECK(saw_router);
    LLM_CHECK(saw_expert);
    LLM_CHECK(saw_shared);
    LLM_CHECK_EQ(saw_balance_bias, index == 1);

    ModelConfig config = preset;
    config.vocab_size = 32;
    config.max_seq_len = 16;
    config.validate();
    Model model(config, 71 + static_cast<int>(index));
    LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
    std::vector<int32_t> ids;
    for (int64_t i = 0; i < 10; ++i) {
      ids.push_back(static_cast<int32_t>((i * 7 + 3) % 31 + 1));
    }
    const int64_t seq = static_cast<int64_t>(ids.size());
    const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
    for (int64_t i = 0; i < full.numel(); ++i) {
      LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
    }
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(
            std::fabs(step.data()[v] - expected[v]) < 1e-3f,
            "MoE " << index << " pos " << pos << " v " << v << ": "
                   << step.data()[v] << " vs " << expected[v]);
      }
    }
  }

  // Backward через MoE (включая aux-loss у V2): все градиенты конечны,
  // router/experts/shared и MLA получают градиенты.
  for (std::size_t index = 0; index < 2; ++index) {
    ModelConfig config = presets[index];
    config.vocab_size = 32;
    config.max_seq_len = 16;
    config.validate();
    Model model(config, 81 + static_cast<int>(index));
    const std::vector<int32_t> ids = random_ids(2 * 8, config.vocab_size, 91);
    Var loss = model.loss(ids, 2, 8);
    LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
    loss.backward();
    const std::vector<llm::nn::NamedParameter> params = model.parameters();
    bool saw_moe_grad = false;
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (!params[i].value->requires_grad()) {
        // balance_bias — non-trainable буфер, градиента у него нет.
        LLM_CHECK(params[i].name.find(".moe.balance_bias") !=
                  std::string::npos);
        continue;
      }
      const llm::Tensor& grad = params[i].value->grad();
      LLM_CHECK_MSG(grad.defined(),
                    "MoE: параметр " << params[i].name
                                     << " не получил градиента");
      LLM_CHECK(grad.shape() == params[i].value->shape());
      double sum_abs = 0.0;
      for (int64_t k = 0; k < grad.numel(); ++k) {
        const double value = static_cast<double>(grad.data()[k]);
        LLM_CHECK_MSG(std::isfinite(value),
                      "MoE: не-конечный градиент у " << params[i].name);
        sum_abs += std::fabs(value);
      }
      if (params[i].name.find(".moe.") != std::string::npos &&
          sum_abs > 0.0) {
        saw_moe_grad = true;
      }
    }
    LLM_CHECK(saw_moe_grad);
    if (presets[index].moe_balance_bias_gamma > 0.0f) {
      model.update_moe_balance_bias();
      const std::vector<llm::nn::NamedParameter> after = model.parameters();
      bool saw_updated_bias = false;
      for (std::size_t i = 0; i < after.size(); ++i) {
        if (after[i].name.find(".moe.balance_bias") == std::string::npos) {
          continue;
        }
        const llm::Tensor& bias = after[i].value->value();
        LLM_CHECK_EQ(bias.numel(), presets[index].n_routed_experts);
        for (int64_t k = 0; k < bias.numel(); ++k) {
          const double value = static_cast<double>(bias.data()[k]);
          LLM_CHECK(std::isfinite(value));
          LLM_CHECK(std::fabs(value) <=
                    presets[index].moe_balance_bias_gamma * 1.001f);
          if (std::fabs(value) > 0.0) {
            saw_updated_bias = true;
          }
        }
      }
      LLM_CHECK(saw_updated_bias);
    }
  }
}

LLM_TEST(Model, StructuralBudgetPresetsAreConsistent) {
  struct Case {
    const char* name;
    ModelConfig config;
    int64_t params;
  };
  const Case cases[] = {
      {"tessera_8l_wide_hd64", ModelConfig::tessera_8l_wide_hd64(), 1537160},
      {"tessera_4l_wide_hd64", ModelConfig::tessera_4l_wide_hd64(), 1536132},
      {"tessera_wide_shared", ModelConfig::tessera_wide_shared(), 1534918},
      {"tessera_wide_hybrid", ModelConfig::tessera_wide_hybrid(), 1534712},
      {"qwen4", ModelConfig::qwen4(), 1535648},
  };
  for (std::size_t index = 0;
       index < sizeof(cases) / sizeof(cases[0]); ++index) {
    const ModelConfig& preset = cases[index].config;
    LLM_CHECK_MSG(preset.parameter_count() == cases[index].params,
                  cases[index].name << ": params=" << preset.parameter_count()
                                    << ", ожидалось " << cases[index].params);
    LLM_CHECK(ModelConfig::by_name(cases[index].name) == preset);
    Model model(preset, 101 + static_cast<int>(index));
    LLM_CHECK_EQ(model.parameter_count(), preset.parameter_count());
  }
  LLM_CHECK_EQ(ModelConfig::tessera_8l_wide_hd64().n_layers,
               static_cast<int64_t>(8));
  LLM_CHECK_EQ(ModelConfig::tessera_4l_wide_hd64().n_layers,
               static_cast<int64_t>(4));
  LLM_CHECK_EQ(ModelConfig::tessera_wide_hybrid().n_layers,
               static_cast<int64_t>(8));
  LLM_CHECK_EQ(ModelConfig::tessera_wide_shared().shared_kv_rank,
               static_cast<int64_t>(4));
  // GeGLU-абляция сохраняет число параметров Tessera wide_hd64.
  const ModelConfig geglu = ModelConfig::by_name("tessera_wide_hd64:ffn=geglu");
  LLM_CHECK_EQ(geglu.parameter_count(),
               ModelConfig::tessera_wide_hd64().parameter_count());
  // GQA 2→4 с компенсацией ffn_hidden=267.
  const ModelConfig gqa =
      ModelConfig::by_name("tessera_wide_hd64:n_kv_heads=4,ffn_hidden=267");
  LLM_CHECK_EQ(gqa.parameter_count(), static_cast<int64_t>(1536646));
}

LLM_TEST(Model, MistralDensePresetAndKvCacheMatches) {
  const ModelConfig preset = ModelConfig::mistral_dense();
  LLM_CHECK(!preset.uses_mla() && !preset.uses_moe());
  LLM_CHECK(!preset.tie_embeddings);
  LLM_CHECK_EQ(preset.n_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(preset.n_kv_heads, static_cast<int64_t>(2));
  LLM_CHECK_EQ(preset.head_dim(), static_cast<int64_t>(64));
  LLM_CHECK_EQ(preset.ffn_hidden, static_cast<int64_t>(296));
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1535616));
  LLM_CHECK(ModelConfig::by_name("mistral_dense") == preset);
  LLM_CHECK(ModelConfig::by_name("mistral") == preset);
  {
    Model preset_model(preset, 51);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
  }
  const ModelConfig tied = ModelConfig::mistral_dense_tied();
  LLM_CHECK(tied.tie_embeddings);
  LLM_CHECK_EQ(tied.ffn_hidden, static_cast<int64_t>(353));
  LLM_CHECK_EQ(tied.parameter_count(), static_cast<int64_t>(1535872));
  LLM_CHECK(ModelConfig::by_name("mistral_dense_tied") == tied);
  LLM_CHECK(ModelConfig::by_name("mistral_tied") == tied);
  {
    Model tied_model(tied, 53);
    LLM_CHECK_EQ(tied_model.parameter_count(), tied.parameter_count());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 52);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 7 + 5) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  llm::nn::KvCache cache(config, 1);
  llm::autograd::NoGradGuard no_grad;
  for (int64_t pos = 0; pos < seq; ++pos) {
    const llm::Tensor step =
        model
            .forward(std::vector<int32_t>(1, ids[static_cast<std::size_t>(pos)]),
                     1, 1, pos, &cache)
            .value()
            .contiguous();
    const float* expected = full.data() + pos * config.vocab_size;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                    "mistral pos " << pos << " v " << v << ": "
                                   << step.data()[v] << " vs " << expected[v]);
    }
  }
}

LLM_TEST(Model, LowRankTiedEmbeddingsWork) {
  const ModelConfig config = ModelConfig::by_name(
      "tessera_4l_wide_hd64:embedding_rank=64,ffn_hidden=694");
  LLM_CHECK(config.tie_embeddings);
  LLM_CHECK_EQ(config.embedding_rank, static_cast<int64_t>(64));
  LLM_CHECK_EQ(config.parameter_count(), static_cast<int64_t>(1535620));
  {
    Model model(config, 55);
    LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
    const std::vector<llm::nn::NamedParameter> params = model.parameters();
    bool saw_low = false;
    bool saw_proj = false;
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "token_embedding") {
        saw_low = params[i].value->value().shape().dim(0) == 1024 &&
                  params[i].value->value().shape().dim(1) == 64;
      }
      if (params[i].name == "token_embedding_proj") {
        saw_proj = params[i].value->value().shape().dim(0) == 128 &&
                   params[i].value->value().shape().dim(1) == 64;
      }
    }
    LLM_CHECK(saw_low);
    LLM_CHECK(saw_proj);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.embedding_rank = 32;
    bad.tie_embeddings = false;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig too_big = ModelConfig::tessera_4l_wide_hd64();
    too_big.embedding_rank = 129;
    LLM_EXPECT_THROWS(too_big.validate());
  }

  ModelConfig small = ModelConfig::by_name(
      "tessera_4l_wide_hd64:embedding_rank=32,ffn_hidden=718");
  small.vocab_size = 32;
  small.max_seq_len = 16;
  small.validate();
  Model model(small, 56);
  LLM_CHECK_EQ(model.parameter_count(), small.parameter_count());
  const std::vector<int32_t> ids = random_ids(2 * 8, small.vocab_size, 57);
  Var loss = model.loss(ids, 2, 8);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_low_grad = false;
  bool saw_proj_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    LLM_CHECK(grad.shape() == params[i].value->shape());
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK(std::isfinite(g));
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "token_embedding") {
      saw_low_grad = sum_abs > 0.0;
    }
    if (params[i].name == "token_embedding_proj") {
      saw_proj_grad = sum_abs > 0.0;
    }
  }
  LLM_CHECK(saw_low_grad);
  LLM_CHECK(saw_proj_grad);
}

LLM_TEST(Model, CrossLayerMemoryWorks) {
  const ModelConfig preset = ModelConfig::by_name(
      "tessera_4l_wide_hd64:ffn_hidden=649,cross_memory_rank=32,"
      "cross_memory_source_layer=1,cross_memory_target_layer=3");
  LLM_CHECK(preset.uses_cross_memory());
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1536133));
  {
    Model preset_model(preset, 61);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_write = false;
    bool saw_query = false;
    bool saw_out = false;
    bool saw_gate = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "cross_memory_write.weight") saw_write = true;
      if (params[i].name == "cross_memory_query.weight") saw_query = true;
      if (params[i].name == "cross_memory_out.weight") saw_out = true;
      if (params[i].name == "cross_memory_gate") saw_gate = true;
    }
    LLM_CHECK(saw_write && saw_query && saw_out && saw_gate);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.cross_memory_rank = 32;
    bad.cross_memory_source_layer = 1;
    bad.cross_memory_target_layer = 1;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig bad2 = ModelConfig::tessera_4l_wide_hd64();
    bad2.cross_memory_source_layer = 1;
    LLM_EXPECT_THROWS(bad2.validate());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 62);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 7 + 3) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  // Причинность: изменение последнего токена не меняет логиты раньше него.
  std::vector<int32_t> changed = ids;
  changed.back() = (changed.back() + 1) % config.vocab_size;
  const llm::Tensor changed_out =
      model.forward(changed, 1, seq).value().contiguous();
  for (int64_t pos = 0; pos + 1 < seq; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const float a = full.data()[pos * config.vocab_size + v];
      const float b = changed_out.data()[pos * config.vocab_size + v];
      LLM_CHECK_MSG(std::fabs(a - b) < 1e-4f,
                    "cross-memory causality pos " << pos << " v " << v
                                                  << ": " << a << " vs " << b);
    }
  }
  // Пошаговый KV-кэш с банком памяти совпадает с полным forward.
  {
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                      "cross-memory cache pos " << pos << " v " << v << ": "
                                                << step.data()[v] << " vs "
                                                << expected[v]);
      }
    }
    LLM_CHECK(cache.kv_bytes() > static_cast<int64_t>(16 * 32 * 4));
    cache.reset();
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
  // Backward: памяти-банк и гейт получают конечные градиенты.
  llm::autograd::Var loss = model.loss(ids, 1, seq);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_write_grad = false;
  bool saw_gate_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "не-конечный градиент у " << params[i].name);
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "cross_memory_write.weight" && sum_abs > 0.0) {
      saw_write_grad = true;
    }
    if (params[i].name == "cross_memory_gate" && sum_abs > 0.0) {
      saw_gate_grad = true;
    }
  }
  LLM_CHECK(saw_write_grad);
  LLM_CHECK(saw_gate_grad);
}

LLM_TEST(Model, EventMemoryWorks) {
  const ModelConfig preset = ModelConfig::by_name(
      "tessera_4l_wide_hd64:ffn_hidden=652,event_memory_rank=16,"
      "event_memory_layer=1");
  LLM_CHECK(preset.uses_event_memory());
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1536645));
  {
    Model preset_model(preset, 63);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_key = false;
    bool saw_value = false;
    bool saw_query = false;
    bool saw_out = false;
    bool saw_gate = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "event_memory_key.weight") saw_key = true;
      if (params[i].name == "event_memory_value.weight") saw_value = true;
      if (params[i].name == "event_memory_query.weight") saw_query = true;
      if (params[i].name == "event_memory_out.weight") saw_out = true;
      if (params[i].name == "event_memory_read_gate") saw_gate = true;
    }
    LLM_CHECK(saw_key && saw_value && saw_query && saw_out && saw_gate);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.event_memory_rank = 16;
    bad.event_memory_layer = 4;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig bad2 = ModelConfig::tessera_4l_wide_hd64();
    bad2.event_memory_layer = 1;
    LLM_EXPECT_THROWS(bad2.validate());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 64);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 5 + 7) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  // Причинность: будущий токен не влияет на прошлые логиты.
  std::vector<int32_t> changed = ids;
  changed.back() = (changed.back() + 1) % config.vocab_size;
  const llm::Tensor changed_out =
      model.forward(changed, 1, seq).value().contiguous();
  for (int64_t pos = 0; pos + 1 < seq; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const float a = full.data()[pos * config.vocab_size + v];
      const float b = changed_out.data()[pos * config.vocab_size + v];
      LLM_CHECK_MSG(std::fabs(a - b) < 1e-4f,
                    "event-memory causality pos " << pos << " v " << v
                                                  << ": " << a << " vs " << b);
    }
  }
  {
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                      "event-memory cache pos " << pos << " v " << v << ": "
                                                << step.data()[v] << " vs "
                                                << expected[v]);
      }
    }
    LLM_CHECK(cache.kv_bytes() > static_cast<int64_t>(16 * 16 * 4));
    cache.reset();
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
  llm::autograd::Var loss = model.loss(ids, 1, seq);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_key_grad = false;
  bool saw_gate_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "не-конечный градиент у " << params[i].name);
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "event_memory_key.weight" && sum_abs > 0.0) {
      saw_key_grad = true;
    }
    if (params[i].name == "event_memory_read_gate" && sum_abs > 0.0) {
      saw_gate_grad = true;
    }
  }
  LLM_CHECK(saw_key_grad);
  LLM_CHECK(saw_gate_grad);
}

LLM_TEST(Model, SegmentationWorks) {
  const ModelConfig preset = ModelConfig::by_name(
      "tessera_4l_wide_hd64:ffn_hidden=654,segment_rank=16,segment_layer=1");
  LLM_CHECK(preset.uses_segmentation());
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1535879));
  {
    Model preset_model(preset, 65);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_fine = false;
    bool saw_coarse = false;
    bool saw_down = false;
    bool saw_up = false;
    bool saw_gate = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "segment_fine_gate.weight") saw_fine = true;
      if (params[i].name == "segment_coarse_gate.weight") saw_coarse = true;
      if (params[i].name == "segment_down.weight") saw_down = true;
      if (params[i].name == "segment_up.weight") saw_up = true;
      if (params[i].name == "segment_read_gate") saw_gate = true;
    }
    LLM_CHECK(saw_fine && saw_coarse && saw_down && saw_up && saw_gate);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.segment_rank = 16;
    bad.segment_layer = 4;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig bad2 = ModelConfig::tessera_4l_wide_hd64();
    bad2.segment_layer = 1;
    LLM_EXPECT_THROWS(bad2.validate());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 66);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 3 + 9) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  std::vector<int32_t> changed = ids;
  changed.back() = (changed.back() + 1) % config.vocab_size;
  const llm::Tensor changed_out =
      model.forward(changed, 1, seq).value().contiguous();
  for (int64_t pos = 0; pos + 1 < seq; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const float a = full.data()[pos * config.vocab_size + v];
      const float b = changed_out.data()[pos * config.vocab_size + v];
      LLM_CHECK_MSG(std::fabs(a - b) < 1e-4f,
                    "segmentation causality pos " << pos << " v " << v
                                                  << ": " << a << " vs " << b);
    }
  }
  {
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                      "segmentation cache pos " << pos << " v " << v << ": "
                                                << step.data()[v] << " vs "
                                                << expected[v]);
      }
    }
    LLM_CHECK(cache.kv_bytes() > static_cast<int64_t>(16 * 16 * 4));
    cache.reset();
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
  llm::autograd::Var loss = model.loss(ids, 1, seq);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_gate_grad = false;
  bool saw_read_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "не-конечный градиент у " << params[i].name);
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "segment_fine_gate.weight" && sum_abs > 0.0) {
      saw_gate_grad = true;
    }
    if (params[i].name == "segment_read_gate" && sum_abs > 0.0) {
      saw_read_grad = true;
    }
  }
  LLM_CHECK(saw_gate_grad);
  LLM_CHECK(saw_read_grad);
}

LLM_TEST(Model, QuantizedEmbeddingStorageWorks) {
  const int64_t rows = 8;
  const int64_t cols = 16;
  std::vector<float> values(static_cast<std::size_t>(rows * cols));
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      values[static_cast<std::size_t>(r * cols + c)] =
          (r == 0) ? 0.0f
                   : (static_cast<float>((r * 13 + c * 7) % 29) - 14.0f) * 0.125f;
    }
  }
  const llm::Tensor table =
      llm::Tensor::from_values(llm::Shape({rows, cols}), values);
  const llm::nn::QuantizedEmbedding q8 =
      llm::nn::QuantizedEmbedding::quantize_int8(table);
  LLM_CHECK_EQ(q8.bits(), 8);
  LLM_CHECK_EQ(q8.rows(), rows);
  LLM_CHECK_EQ(q8.cols(), cols);
  LLM_CHECK(q8.bytes() < q8.fp32_bytes());
  const llm::Tensor d8 = q8.dequantize().contiguous();
  LLM_CHECK(d8.shape() == table.shape());
  for (int64_t r = 0; r < rows; ++r) {
    float max_abs = 0.0f;
    for (int64_t c = 0; c < cols; ++c) {
      const float v = values[static_cast<std::size_t>(r * cols + c)];
      max_abs = std::max(max_abs, std::fabs(v));
      if (r == 0) {
        LLM_CHECK(d8.data()[r * cols + c] == 0.0f);
      }
    }
    const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
    for (int64_t c = 0; c < cols; ++c) {
      const float ref = values[static_cast<std::size_t>(r * cols + c)];
      const float got = d8.data()[r * cols + c];
      LLM_CHECK_MSG(std::fabs(got - ref) <= scale * 0.5f + 1e-5f,
                    "int8 emb error row " << r << " col " << c << ": "
                                          << got << " vs " << ref);
    }
  }

  const llm::nn::QuantizedEmbedding q4 =
      llm::nn::QuantizedEmbedding::quantize_int4(table);
  LLM_CHECK_EQ(q4.bits(), 4);
  LLM_CHECK(q4.bytes() < q8.bytes());
  LLM_CHECK(q4.bytes() < q4.fp32_bytes());
  const llm::Tensor d4 = q4.dequantize().contiguous();
  LLM_CHECK(d4.shape() == table.shape());
  for (int64_t r = 0; r < rows; ++r) {
    float max_abs = 0.0f;
    for (int64_t c = 0; c < cols; ++c) {
      max_abs = std::max(
          max_abs, std::fabs(values[static_cast<std::size_t>(r * cols + c)]));
    }
    const float scale = max_abs > 0.0f ? max_abs / 7.0f : 1.0f;
    for (int64_t c = 0; c < cols; ++c) {
      const float ref = values[static_cast<std::size_t>(r * cols + c)];
      const float got = d4.data()[r * cols + c];
      LLM_CHECK_MSG(std::fabs(got - ref) <= scale * 0.5f + 1e-5f,
                    "int4 emb error row " << r << " col " << c << ": "
                                          << got << " vs " << ref);
    }
  }
  // Грубая оценка экономии: int8 ~= 1x + scales, int4 ~= 0.5x + scales.
  LLM_CHECK(q8.bytes() <= rows * cols + rows * 4);
  LLM_CHECK(q4.bytes() <= (rows * cols + 1) / 2 + rows * 4);
}

LLM_TEST(Model, PhasorAttentionWorks) {
  const ModelConfig preset = ModelConfig::by_name(
      "tessera_4l_wide_hd64:ffn_hidden=646,phasor_rank=16,phasor_layer=1");
  LLM_CHECK(preset.uses_phasor_attention());
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1535621));
  {
    Model preset_model(preset, 67);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_q = false;
    bool saw_k = false;
    bool saw_v = false;
    bool saw_out = false;
    bool saw_gate = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "phasor_q.weight") saw_q = true;
      if (params[i].name == "phasor_k.weight") saw_k = true;
      if (params[i].name == "phasor_v.weight") saw_v = true;
      if (params[i].name == "phasor_out.weight") saw_out = true;
      if (params[i].name == "phasor_read_gate") saw_gate = true;
    }
    LLM_CHECK(saw_q && saw_k && saw_v && saw_out && saw_gate);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.phasor_rank = 16;
    bad.phasor_layer = 4;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig bad2 = ModelConfig::tessera_4l_wide_hd64();
    bad2.phasor_layer = 1;
    LLM_EXPECT_THROWS(bad2.validate());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 68);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 11 + 1) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  std::vector<int32_t> changed = ids;
  changed.back() = (changed.back() + 1) % config.vocab_size;
  const llm::Tensor changed_out =
      model.forward(changed, 1, seq).value().contiguous();
  for (int64_t pos = 0; pos + 1 < seq; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const float a = full.data()[pos * config.vocab_size + v];
      const float b = changed_out.data()[pos * config.vocab_size + v];
      LLM_CHECK_MSG(std::fabs(a - b) < 1e-4f,
                    "phasor causality pos " << pos << " v " << v << ": "
                                            << a << " vs " << b);
    }
  }
  {
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                      "phasor cache pos " << pos << " v " << v << ": "
                                          << step.data()[v] << " vs "
                                          << expected[v]);
      }
    }
    LLM_CHECK(cache.kv_bytes() > static_cast<int64_t>(16 * 16 * 4));
    cache.reset();
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
  llm::autograd::Var loss = model.loss(ids, 1, seq);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_q_grad = false;
  bool saw_gate_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "не-конечный градиент у " << params[i].name);
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "phasor_q.weight" && sum_abs > 0.0) {
      saw_q_grad = true;
    }
    if (params[i].name == "phasor_read_gate" && sum_abs > 0.0) {
      saw_gate_grad = true;
    }
  }
  LLM_CHECK(saw_q_grad);
  LLM_CHECK(saw_gate_grad);
}

LLM_TEST(Model, ContextToWeightsWorks) {
  const ModelConfig preset = ModelConfig::by_name(
      "tessera_4l_wide_hd64:ffn_hidden=652,hyper_rank=16,hyper_layer=1");
  LLM_CHECK(preset.uses_context_hypernet());
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1536645));
  {
    Model preset_model(preset, 69);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_net = false;
    bool saw_key = false;
    bool saw_up = false;
    bool saw_gate = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "hyper_net.weight") saw_net = true;
      if (params[i].name == "hyper_key.weight") saw_key = true;
      if (params[i].name == "hyper_up.weight") saw_up = true;
      if (params[i].name == "hyper_read_gate") saw_gate = true;
    }
    LLM_CHECK(saw_net && saw_key && saw_up && saw_gate);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.hyper_rank = 16;
    bad.hyper_layer = 4;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig bad2 = ModelConfig::tessera_4l_wide_hd64();
    bad2.hyper_layer = 1;
    LLM_EXPECT_THROWS(bad2.validate());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 70);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 9 + 4) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  std::vector<int32_t> changed = ids;
  changed.back() = (changed.back() + 1) % config.vocab_size;
  const llm::Tensor changed_out =
      model.forward(changed, 1, seq).value().contiguous();
  for (int64_t pos = 0; pos + 1 < seq; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const float a = full.data()[pos * config.vocab_size + v];
      const float b = changed_out.data()[pos * config.vocab_size + v];
      LLM_CHECK_MSG(std::fabs(a - b) < 1e-4f,
                    "hyper causality pos " << pos << " v " << v << ": "
                                           << a << " vs " << b);
    }
  }
  {
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                      "hyper cache pos " << pos << " v " << v << ": "
                                         << step.data()[v] << " vs "
                                         << expected[v]);
      }
    }
    ModelConfig plain = config;
    plain.hyper_rank = 0;
    plain.hyper_layer = -1;
    plain.validate();
    llm::nn::KvCache without_hyper(plain, 1);
    LLM_CHECK_EQ(cache.kv_bytes(),
                 without_hyper.kv_bytes() +
                     static_cast<int64_t>(1 * 1 * config.d_model * 4));
    cache.reset();
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
  llm::autograd::Var loss = model.loss(ids, 1, seq);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_net_grad = false;
  bool saw_gate_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "не-конечный градиент у " << params[i].name);
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "hyper_net.weight" && sum_abs > 0.0) {
      saw_net_grad = true;
    }
    if (params[i].name == "hyper_read_gate" && sum_abs > 0.0) {
      saw_gate_grad = true;
    }
  }
  LLM_CHECK(saw_net_grad);
  LLM_CHECK(saw_gate_grad);
}

LLM_TEST(Model, LatentBranchingWorks) {
  const ModelConfig preset = ModelConfig::by_name(
      "tessera_4l_wide_hd64:ffn_hidden=654,branch_count=4,"
      "branch_rank=8,branch_layer=1");
  LLM_CHECK(preset.uses_latent_branching());
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1536718));
  {
    Model preset_model(preset, 71);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_proj = false;
    bool saw_mix = false;
    bool saw_arbiter = false;
    bool saw_up = false;
    bool saw_gate = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "branch_proj.weight") saw_proj = true;
      if (params[i].name == "branch_mix.weight") saw_mix = true;
      if (params[i].name == "branch_arbiter.weight") saw_arbiter = true;
      if (params[i].name == "branch_up.weight") saw_up = true;
      if (params[i].name == "branch_read_gate") saw_gate = true;
    }
    LLM_CHECK(saw_proj && saw_mix && saw_arbiter && saw_up && saw_gate);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.branch_count = 4;
    bad.branch_rank = 8;
    bad.branch_layer = 4;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig bad2 = ModelConfig::tessera_4l_wide_hd64();
    bad2.branch_count = 1;
    bad2.branch_rank = 8;
    bad2.branch_layer = 1;
    LLM_EXPECT_THROWS(bad2.validate());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 72);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 13 + 6) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  std::vector<int32_t> changed = ids;
  changed.back() = (changed.back() + 1) % config.vocab_size;
  const llm::Tensor changed_out =
      model.forward(changed, 1, seq).value().contiguous();
  for (int64_t pos = 0; pos + 1 < seq; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const float a = full.data()[pos * config.vocab_size + v];
      const float b = changed_out.data()[pos * config.vocab_size + v];
      LLM_CHECK_MSG(std::fabs(a - b) < 1e-4f,
                    "branch causality pos " << pos << " v " << v << ": "
                                            << a << " vs " << b);
    }
  }
  {
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                      "branch cache pos " << pos << " v " << v << ": "
                                          << step.data()[v] << " vs "
                                          << expected[v]);
      }
    }
    cache.reset();
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
  llm::autograd::Var loss = model.loss(ids, 1, seq);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_proj_grad = false;
  bool saw_gate_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "не-конечный градиент у " << params[i].name);
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "branch_proj.weight" && sum_abs > 0.0) {
      saw_proj_grad = true;
    }
    if (params[i].name == "branch_read_gate" && sum_abs > 0.0) {
      saw_gate_grad = true;
    }
  }
  LLM_CHECK(saw_proj_grad);
  LLM_CHECK(saw_gate_grad);
}

LLM_TEST(Model, RegisterFileWorks) {
  const ModelConfig preset = ModelConfig::by_name(
      "tessera_4l_wide_hd64:ffn_hidden=655,register_count=4,"
      "register_rank=8,register_layer=1");
  LLM_CHECK(preset.uses_register_file());
  LLM_CHECK_EQ(preset.parameter_count(), static_cast<int64_t>(1535621));
  {
    Model preset_model(preset, 73);
    LLM_CHECK_EQ(preset_model.parameter_count(), preset.parameter_count());
    bool saw_in = false;
    bool saw_gate = false;
    bool saw_out = false;
    bool saw_read = false;
    const std::vector<llm::nn::NamedParameter> params =
        preset_model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == "register_in.weight") saw_in = true;
      if (params[i].name == "register_gate.weight") saw_gate = true;
      if (params[i].name == "register_out.weight") saw_out = true;
      if (params[i].name == "register_read_gate") saw_read = true;
    }
    LLM_CHECK(saw_in && saw_gate && saw_out && saw_read);
  }
  {
    ModelConfig bad = ModelConfig::tessera_4l_wide_hd64();
    bad.register_count = 4;
    bad.register_rank = 8;
    bad.register_layer = 4;
    LLM_EXPECT_THROWS(bad.validate());
    ModelConfig bad2 = ModelConfig::tessera_4l_wide_hd64();
    bad2.register_count = 4;
    bad2.register_rank = 8;
    bad2.register_layer = 1;
    bad2.register_count = 1;
    LLM_EXPECT_THROWS(bad2.validate());
  }

  ModelConfig config = preset;
  config.vocab_size = 32;
  config.max_seq_len = 16;
  config.validate();
  Model model(config, 74);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < 10; ++i) {
    ids.push_back(static_cast<int32_t>((i * 15 + 2) % 31 + 1));
  }
  const int64_t seq = static_cast<int64_t>(ids.size());
  const llm::Tensor full = model.forward(ids, 1, seq).value().contiguous();
  for (int64_t i = 0; i < full.numel(); ++i) {
    LLM_CHECK(std::isfinite(static_cast<double>(full.data()[i])));
  }
  std::vector<int32_t> changed = ids;
  changed.back() = (changed.back() + 1) % config.vocab_size;
  const llm::Tensor changed_out =
      model.forward(changed, 1, seq).value().contiguous();
  for (int64_t pos = 0; pos + 1 < seq; ++pos) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      const float a = full.data()[pos * config.vocab_size + v];
      const float b = changed_out.data()[pos * config.vocab_size + v];
      LLM_CHECK_MSG(std::fabs(a - b) < 1e-4f,
                    "register causality pos " << pos << " v " << v << ": "
                                              << a << " vs " << b);
    }
  }
  {
    llm::nn::KvCache cache(config, 1);
    llm::autograd::NoGradGuard no_grad;
    for (int64_t pos = 0; pos < seq; ++pos) {
      const llm::Tensor step =
          model
              .forward(std::vector<int32_t>(1,
                                            ids[static_cast<std::size_t>(pos)]),
                       1, 1, pos, &cache)
              .value()
              .contiguous();
      const float* expected = full.data() + pos * config.vocab_size;
      for (int64_t v = 0; v < config.vocab_size; ++v) {
        LLM_CHECK_MSG(std::fabs(step.data()[v] - expected[v]) < 1e-3f,
                      "register cache pos " << pos << " v " << v << ": "
                                            << step.data()[v] << " vs "
                                            << expected[v]);
      }
    }
    ModelConfig plain = config;
    plain.register_count = 0;
    plain.register_rank = 0;
    plain.register_layer = -1;
    plain.validate();
    llm::nn::KvCache without_register(plain, 1);
    LLM_CHECK_EQ(cache.kv_bytes(),
                 without_register.kv_bytes() +
                     static_cast<int64_t>(1 * 4 * 8 * 4));
    cache.reset();
    const llm::Tensor again =
        model.forward(ids, 1, seq, 0, &cache).value().contiguous();
    for (int64_t i = 0; i < again.numel(); ++i) {
      LLM_EXPECT_NEAR(again.data()[i], full.data()[i], 1e-3);
    }
  }
  llm::autograd::Var loss = model.loss(ids, 1, seq);
  LLM_CHECK(std::isfinite(static_cast<double>(*loss.value().data())));
  loss.backward();
  bool saw_in_grad = false;
  bool saw_gate_grad = false;
  const std::vector<llm::nn::NamedParameter> params = model.trainable_parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    const llm::Tensor& grad = params[i].value->grad();
    LLM_CHECK_MSG(grad.defined(), "нет градиента у " << params[i].name);
    double sum_abs = 0.0;
    for (int64_t k = 0; k < grad.numel(); ++k) {
      const double g = static_cast<double>(grad.data()[k]);
      LLM_CHECK_MSG(std::isfinite(g),
                    "не-конечный градиент у " << params[i].name);
      sum_abs += std::fabs(g);
    }
    if (params[i].name == "register_in.weight" && sum_abs > 0.0) {
      saw_in_grad = true;
    }
    if (params[i].name == "register_read_gate" && sum_abs > 0.0) {
      saw_gate_grad = true;
    }
  }
  LLM_CHECK(saw_in_grad);
  LLM_CHECK(saw_gate_grad);
}

LLM_TEST(Model, TesseraSharedKvHasLowRankAdapters) {
  const ModelConfig config = ModelConfig::tessera_shared();
  Model model(config, 31);
  const std::vector<llm::nn::NamedParameter> params = model.parameters();
  int64_t adapter_tensors = 0;
  int64_t shared_key_value = 0;
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find("shared_key_") != std::string::npos ||
        params[i].name.find("shared_value_") != std::string::npos) {
      ++adapter_tensors;
    }
    if (params[i].name == "block.2.attention.key.weight" ||
        params[i].name == "block.2.attention.value.weight") {
      ++shared_key_value;
    }
  }
  LLM_CHECK_EQ(adapter_tensors, static_cast<int64_t>(16));
  LLM_CHECK_EQ(shared_key_value, static_cast<int64_t>(0));
}

LLM_TEST(Model, PresetOverridesAllowTesseraExperiments) {
  // Производные эксперименты задаются строкой preset:key=value,... — это
  // позволяет менять флаги без добавления отдельного имени пресета, а полный
  // конфиг всё равно попадает в metrics.json.
  const ModelConfig base = ModelConfig::tessera();
  const ModelConfig plain = ModelConfig::by_name("tessera");
  LLM_CHECK(plain == base);

  const ModelConfig vnorm_off = ModelConfig::by_name("tessera:v_norm=false");
  LLM_CHECK(!vnorm_off.v_norm);
  LLM_CHECK_MSG(vnorm_off == ModelConfig::qwen3(),
                "tessera:v_norm=false должен в точности совпадать с qwen3");

  const ModelConfig combo = ModelConfig::by_name(
      "tessera:v_norm=false, sandwich_norm=true");
  LLM_CHECK(!combo.v_norm);
  LLM_CHECK(combo.sandwich_norm);
  // Сэндвич-нормы добавляют по две нормировки на слой, поэтому параметров
  // становится больше, а вот отключение V-нормы размер не меняет.
  LLM_CHECK_EQ(vnorm_off.parameter_count(), base.parameter_count());
  LLM_CHECK_GT(combo.parameter_count(), base.parameter_count());

  // Именованные пресеты-чемпионы совпадают со своими override-рецептами.
  const ModelConfig long_cfg = ModelConfig::by_name("tessera_long");
  LLM_CHECK(long_cfg.sandwich_norm);
  LLM_CHECK_EQ(long_cfg.parameter_count(), static_cast<int64_t>(362438));
  const ModelConfig shared_cfg = ModelConfig::by_name("tessera_shared");
  LLM_CHECK(shared_cfg.sandwich_norm);
  LLM_CHECK_EQ(shared_cfg.parameter_count(), static_cast<int64_t>(331584));
  const ModelConfig wide_cfg = ModelConfig::by_name("tessera_wide");
  LLM_CHECK(wide_cfg == ModelConfig::by_name(
                           "tessera_long:d_model=128,ffn_hidden=352"));
  LLM_CHECK_EQ(wide_cfg.parameter_count(), static_cast<int64_t>(1240582));
  const ModelConfig wide_hd64_cfg = ModelConfig::by_name("tessera_wide_hd64");
  LLM_CHECK(wide_hd64_cfg ==
            ModelConfig::by_name("tessera_wide:head_dim_override=64"));
  LLM_CHECK_EQ(wide_hd64_cfg.parameter_count(), static_cast<int64_t>(1535878));

  LLM_EXPECT_THROWS(ModelConfig::by_name("tessera:unknown_option=1"));
  LLM_EXPECT_THROWS(ModelConfig::by_name("tessera:v_norm=maybe"));
  LLM_EXPECT_THROWS(ModelConfig::by_name("tessera:v_norm"));
}

LLM_TEST(Model, TesseraValidationChecksNewFields) {
  ModelConfig config = ModelConfig::tessera();
  config.layer_rope_theta.assign(4, 10000.0f);
  config.layer_rope_theta[0] = -1.0f;
  LLM_EXPECT_THROWS(config.validate());

  config = ModelConfig::tessera();
  config.layer_partial_rope_dim = {0, 0, 0, 31};
  LLM_EXPECT_THROWS(config.validate());

  config = ModelConfig::tessera();
  config.layer_kv_sources = {-1, 0, 1, 0};
  LLM_EXPECT_THROWS(config.validate());

  config = ModelConfig::tessera();
  config.n_layers = 2;
  config.layer_kv_sources = {-1, 0};
  config.shared_kv_rank = 4;
  config.validate();
}

// Частичный RoPE слоя с собственным основанием (layer_rope_theta): множители
// частот считались от общего rope_theta, и у глобального слоя пресета
// tessera_long (основание 1e6, повёрнута четверть головы) углы выходили
// неверными. Модель с основанием слоя 1e6 должна совпасть с моделью, у
// которой те же 1e6 заданы общим rope_theta.
LLM_TEST(Model, PartialRopeUsesLayerTheta) {
  ModelConfig per_layer = ModelConfig::tessera_long();
  per_layer.layer_rope_theta.assign(
      static_cast<std::size_t>(per_layer.n_layers), 1000000.0f);
  per_layer.rope_theta = 10000.0f;
  ModelConfig shared = per_layer;
  shared.layer_rope_theta.clear();
  shared.rope_theta = 1000000.0f;
  Model first(per_layer, 5);
  Model second(shared, 5);
  const int64_t seq = 12;
  const std::vector<int32_t> ids = random_ids(seq, per_layer.vocab_size, 3);
  const llm::Tensor a = first.forward(ids, 1, seq).value().contiguous();
  const llm::Tensor b = second.forward(ids, 1, seq).value().contiguous();
  LLM_CHECK_EQ(a.numel(), b.numel());
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_EXPECT_NEAR(a.data()[i], b.data()[i], 1e-4);
  }
}

// Сравнение конфигураций обязано видеть каждое поле: проверки «конфиг прошёл
// круг через файл без потерь» опираются на operator==, и забытое поле
// (здесь — mlp_bias) делало бы потерю невидимой.
LLM_TEST(Model, ConfigEqualityNoticesMlpBias) {
  llm::nn::ModelConfig a = llm::nn::ModelConfig::tiny();
  llm::nn::ModelConfig b = a;
  LLM_CHECK(a == b);
  b.mlp_bias = !a.mlp_bias;
  LLM_CHECK(a != b);
}

LLM_TEST(Model, BarePresetIsAPlainTransformerAtGemma3Budget) {
  // Точка отсчёта Aurelia: ничего лишнего. Если сюда незаметно попадёт
  // QK-норма, окно или другой механизм, вклад механизмов станет считаться от
  // неверной базы.
  const ModelConfig bare = ModelConfig::by_name("bare");
  LLM_CHECK(bare == ModelConfig::bare());
  LLM_CHECK_EQ(bare.n_kv_heads, bare.n_heads);
  LLM_CHECK(!bare.qk_norm);
  LLM_CHECK(!bare.sandwich_norm);
  LLM_CHECK(!bare.post_norm);
  LLM_CHECK(bare.tie_embeddings);
  LLM_CHECK_EQ(bare.sliding_window, static_cast<int64_t>(0));
  LLM_CHECK(!bare.uses_experimental_modules());
  LLM_CHECK_EQ(bare.parameter_count(), static_cast<int64_t>(1535104));
  // Бюджет gemma3 (1 535 872) отличается меньше чем на 0.1%.
  const int64_t reference = ModelConfig::by_name("gemma3").parameter_count();
  LLM_CHECK_LT(std::abs(bare.parameter_count() - reference) * 1000, reference);
  Model model(bare, 5);
  LLM_CHECK_EQ(model.parameter_count(), bare.parameter_count());
}

LLM_TEST(Model, GlobalLayerOverridesTouchOnlyGlobalLayers) {
  // global_theta и global_rope_dim относятся к слоям без окна: в схеме
  // «3 локальных + 1 глобальный» это только последний слой.
  const ModelConfig config = ModelConfig::by_name(
      "bare:n_layers=4,sliding_window=16,sliding_window_pattern=4,"
      "head_dim_override=64,global_theta=1000000,global_rope_dim=8");
  for (int64_t layer = 0; layer < 3; ++layer) {
    LLM_CHECK(config.layer_is_sliding(layer));
    LLM_EXPECT_NEAR(config.rope_theta_at(layer), 10000.0, 1e-3);
    LLM_CHECK_EQ(config.partial_rope_dim_at(layer), static_cast<int64_t>(0));
  }
  LLM_CHECK(!config.layer_is_sliding(3));
  LLM_EXPECT_NEAR(config.rope_theta_at(3), 1000000.0, 1.0);
  LLM_CHECK_EQ(config.partial_rope_dim_at(3), static_cast<int64_t>(8));
  // Без ключей ничего не меняется.
  const ModelConfig plain = ModelConfig::by_name(
      "bare:n_layers=4,sliding_window=16,sliding_window_pattern=4");
  LLM_CHECK(plain.layer_rope_theta.empty());
  LLM_CHECK(plain.layer_partial_rope_dim.empty());
  LLM_EXPECT_THROWS(ModelConfig::by_name("bare:global_theta=0"));
}

LLM_TEST(Model, GateRopeAndHyperConnectionsWorkOutsideQwen35) {
  // Выходной гейт внимания, скалярный частичный RoPE и hyper-connections
  // раньше требовали остальных признаков Qwen3.5/Qwen4 (Gated DeltaNet,
  // сэндвич-норм не было и т.д.), и на обычном трансформере их нельзя было
  // включить. Теперь работают сами по себе; число параметров по формуле
  // конфигурации обязано совпадать с реальным.
  const ModelConfig base = ModelConfig::by_name("bare:n_layers=2");
  const std::vector<std::string> specs = {
      "bare:n_layers=2,attn_output_gate=true",
      "bare:n_layers=2,partial_rope_dim=16",
      "bare:n_layers=2,norm=gemma,hc_count=2,hc_lowrank=8"};
  const int64_t seq = 6;
  const std::vector<int32_t> ids = random_ids(seq, base.vocab_size, 11);
  Model plain(base, 3);
  const llm::Tensor reference = plain.forward(ids, 1, seq).value().contiguous();
  for (const std::string& spec : specs) {
    const ModelConfig config = ModelConfig::by_name(spec);
    LLM_CHECK(!config.has_qwen35_features());
    Model model(config, 3);
    LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
    const llm::Tensor logits = model.forward(ids, 1, seq).value().contiguous();
    double difference = 0.0;
    for (int64_t i = 0; i < logits.numel(); ++i) {
      LLM_CHECK(std::isfinite(logits.data()[i]));
      difference += std::abs(logits.data()[i] - reference.data()[i]);
    }
    // Механизм действительно что-то меняет, а не молча выключен.
    LLM_CHECK_GT(difference, 1e-6);
  }
  // Без них конфигурация экспортируема, с гейтом или частичным RoPE — нет.
  LLM_CHECK(ModelConfig::by_name(specs[0]).uses_unexportable_attention());
  LLM_CHECK(ModelConfig::by_name(specs[1]).uses_unexportable_attention());
  LLM_CHECK(!base.uses_unexportable_attention());
}

namespace {

ModelConfig value_residual_config(bool enabled) {
  return ModelConfig::by_name(
      std::string("bare:d_model=32,n_heads=2,n_kv_heads=2,n_layers=3,"
                  "ffn_hidden=48,vocab_size=64,max_seq_len=16,value_residual=") +
      (enabled ? "true" : "false"));
}

llm::nn::NamedParameter* find_parameter(
    std::vector<llm::nn::NamedParameter>* params, const std::string& name) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].name == name) {
      return &(*params)[i];
    }
  }
  return nullptr;
}

}  // namespace

LLM_TEST(Model, ValueResidualAddsTwoScalarsPerLayerAfterTheFirst) {
  const ModelConfig config = value_residual_config(true);
  const ModelConfig plain = value_residual_config(false);
  LLM_CHECK_EQ(config.parameter_count() - plain.parameter_count(),
               static_cast<int64_t>(2 * (config.n_layers - 1)));
  Model model(config, 3);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  LLM_CHECK(find_parameter(&params, "block.0.attention.value_mix") == nullptr);
  llm::nn::NamedParameter* mix =
      find_parameter(&params, "block.1.attention.value_mix");
  LLM_CHECK(mix != nullptr);
  // Старт: поровну своих значений и значений первого слоя.
  LLM_CHECK_EQ(mix->value->value().numel(), static_cast<int64_t>(2));
  LLM_CHECK_EQ(mix->value->value().data()[0], 0.5f);
  LLM_CHECK_EQ(mix->value->value().data()[1], 0.5f);
  // Однослойная модель и несовместимые режимы отвергаются.
  LLM_EXPECT_THROWS(ModelConfig::by_name("bare:n_layers=1,value_residual=true"));
  LLM_EXPECT_THROWS(
      ModelConfig::by_name("bare:value_residual=true,shared_kv_layers=2"));
}

LLM_TEST(Model, ValueResidualWithMixOneZeroEqualsPlainModel) {
  // При a=1, b=0 смесь возвращает собственные значения слоя, и модель обязана
  // совпасть с обычной на тех же весах. Это ловит ошибку в порядке или
  // форме подмешивания, а не только «что-то изменилось».
  const ModelConfig config = value_residual_config(true);
  Model with(config, 5);
  Model plain(value_residual_config(false), 99);
  std::vector<llm::nn::NamedParameter> from = with.parameters();
  std::vector<llm::nn::NamedParameter> to = plain.parameters();
  for (std::size_t i = 0; i < from.size(); ++i) {
    llm::nn::NamedParameter* mirror = find_parameter(&to, from[i].name);
    if (mirror == nullptr) {
      // Единственные «лишние» параметры — смеси: ставим a=1, b=0.
      LLM_CHECK(from[i].name.find("value_mix") != std::string::npos);
      from[i].value->value().data()[0] = 1.0f;
      from[i].value->value().data()[1] = 0.0f;
      continue;
    }
    LLM_CHECK_EQ(mirror->value->value().numel(), from[i].value->value().numel());
    for (int64_t k = 0; k < from[i].value->value().numel(); ++k) {
      mirror->value->value().data()[k] = from[i].value->value().data()[k];
    }
  }
  const std::vector<int32_t> ids = random_ids(8, config.vocab_size, 21);
  const llm::Tensor a = with.forward(ids, 1, 8).value().contiguous();
  const llm::Tensor b = plain.forward(ids, 1, 8).value().contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_EXPECT_NEAR(a.data()[i], b.data()[i], 1e-5);
  }
  // А при a=0, b=1 слои >= 1 читают значения первого: выход меняется.
  for (std::size_t i = 0; i < from.size(); ++i) {
    if (from[i].name.find("value_mix") != std::string::npos) {
      from[i].value->value().data()[0] = 0.0f;
      from[i].value->value().data()[1] = 1.0f;
    }
  }
  const llm::Tensor c = with.forward(ids, 1, 8).value().contiguous();
  double difference = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i) {
    difference += std::abs(a.data()[i] - c.data()[i]);
  }
  LLM_CHECK_GT(difference, 1e-4);
}

LLM_TEST(Model, ValueResidualGradientsMatchFiniteDifferences) {
  const ModelConfig config = value_residual_config(true);
  Model model(config, 7);
  const std::vector<int32_t> ids = random_ids(6, config.vocab_size, 4);
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  // Смеси двух слоёв и веса значений первого слоя: градиент последних идёт и
  // по собственному пути слоя 0, и через подмешивание в слои 1 и 2.
  const std::vector<std::string> targets = {
      "block.1.attention.value_mix", "block.2.attention.value_mix",
      "block.0.attention.value.weight"};
  const float step = 1e-2f;
  int checked = 0;
  for (std::size_t t = 0; t < targets.size(); ++t) {
    llm::nn::NamedParameter* parameter = find_parameter(&params, targets[t]);
    LLM_CHECK(parameter != nullptr);
    llm::Tensor& values = parameter->value->value();
    for (int64_t index = 0; index < values.numel(); index += 11) {
      for (std::size_t p = 0; p < params.size(); ++p) {
        params[p].value->zero_grad();
      }
      Var loss = model.loss(ids, 1, 6);
      loss.backward();
      const float analytic = parameter->value->grad().data()[index];
      const float original = values.data()[index];
      double plus = 0.0;
      double minus = 0.0;
      {
        llm::autograd::NoGradGuard no_grad;
        values.data()[index] = original + step;
        plus = *model.loss(ids, 1, 6).value().data();
        values.data()[index] = original - step;
        minus = *model.loss(ids, 1, 6).value().data();
        values.data()[index] = original;
      }
      const double numeric = (plus - minus) / (2.0 * step);
      const double scale = std::max(1e-2, std::fabs(numeric));
      LLM_CHECK_MSG(std::fabs(numeric - analytic) / scale < 2e-2,
                    "градиент " << targets[t] << "[" << index << "]: analytic="
                                << analytic << " numeric=" << numeric);
      ++checked;
    }
  }
  LLM_CHECK_GT(checked, 4);
}

LLM_TEST(Model, ValueResidualKvCacheMatchesFullForward) {
  // В кэш попадают уже смешанные значения, а значения первого слоя берутся для
  // новых токенов заново: пошаговая генерация обязана совпасть с полным проходом.
  const ModelConfig config = value_residual_config(true);
  Model model(config, 13);
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  // Не 0.5/0.5 по умолчанию: чтобы смесь заметно влияла.
  for (std::size_t i = 0; i < params.size(); ++i) {
    if (params[i].name.find("value_mix") != std::string::npos) {
      params[i].value->value().data()[0] = 0.3f;
      params[i].value->value().data()[1] = 0.9f;
    }
  }
  const std::vector<int32_t> ids = random_ids(7, config.vocab_size, 9);
  llm::autograd::NoGradGuard no_grad;
  const llm::Tensor full = model.forward(ids, 1, 7).value().contiguous();
  llm::nn::KvCache cache(config, 1);
  for (int64_t pos = 0; pos < 7; ++pos) {
    const llm::Tensor step =
        model.forward({ids[static_cast<std::size_t>(pos)]}, 1, 1, pos, &cache)
            .value()
            .contiguous();
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      LLM_EXPECT_NEAR(step.data()[v], full.data()[pos * config.vocab_size + v],
                      2e-4);
    }
  }
}

LLM_TEST(Model, ValueResidualSurvivesCheckpointAndIsNotExportable) {
  const ModelConfig config = value_residual_config(true);
  const std::string path = "test_value_residual.llmw";
  Model saved(config, 17);
  std::vector<llm::nn::NamedParameter> params = saved.parameters();
  find_parameter(&params, "block.1.attention.value_mix")->value->value().data()[0] =
      0.125f;
  llm::serialize::save_checkpoint(path, &saved, 3);
  LLM_CHECK(llm::serialize::read_config(path) == config);
  Model loaded(config, 1);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &loaded),
               static_cast<int64_t>(3));
  std::remove(path.c_str());
  std::vector<llm::nn::NamedParameter> again = loaded.parameters();
  LLM_CHECK_EQ(find_parameter(&again, "block.1.attention.value_mix")
                   ->value->value()
                   .data()[0],
               0.125f);
  LLM_CHECK(config.uses_unexportable_attention());
}

LLM_TEST(Model, Gemma4ParScalesWidthAndStaysAtBareBudgetOfSecondScale) {
  // Масштаб 1 — прежний пресет без изменений.
  LLM_CHECK(ModelConfig::gemma4_par(1, 109) == ModelConfig::gemma4_par());
  const ModelConfig par = ModelConfig::by_name("gemma4_par2");
  LLM_CHECK_EQ(par.d_model, static_cast<int64_t>(256));
  LLM_CHECK_EQ(par.n_layers, static_cast<int64_t>(10));
  // Головы и число пар частичного RoPE выросли вдвое, структура осталась.
  for (int64_t layer = 0; layer < par.n_layers; ++layer) {
    const bool global = (layer + 1) % 5 == 0;
    LLM_CHECK_EQ(par.layer_is_sliding(layer), !global);
    LLM_CHECK_EQ(par.layer_head_dim_at(layer),
                 static_cast<int64_t>(global ? 128 : 64));
    LLM_CHECK_EQ(par.layer_ffn_hidden_at(layer),
                 static_cast<int64_t>(global ? 734 : 367));
  }
  LLM_CHECK_EQ(static_cast<int64_t>(par.rope_freqs.size()),
               static_cast<int64_t>(64));
  for (std::size_t i = 0; i < par.rope_freqs.size(); ++i) {
    LLM_CHECK_EQ(par.rope_freqs[i] == 1.0f, i < 16);
  }
  // Бюджет bare второго масштаба (5 999 360) с точностью 0.1%; gemma3 и
  // qwen3_par второго масштаба — тоже.
  const int64_t reference =
      ModelConfig::by_name("bare:d_model=256,n_heads=8,n_kv_heads=8,"
                           "ffn_hidden=903")
          .parameter_count();
  LLM_CHECK_EQ(reference, static_cast<int64_t>(5999360));
  const std::vector<ModelConfig> others = {
      par,
      ModelConfig::by_name("gemma3:d_model=256,n_heads=8,n_kv_heads=4,"
                           "head_dim_override=64,ffn_hidden=732"),
      ModelConfig::by_name("qwen3:d_model=256,n_layers=6,n_heads=8,"
                           "n_kv_heads=4,head_dim_override=64,"
                           "ffn_hidden=732")};
  for (const ModelConfig& other : others) {
    LLM_CHECK_LT(std::abs(other.parameter_count() - reference) * 1000,
                 reference);
  }
  Model model(par, 5);
  LLM_CHECK_EQ(model.parameter_count(), par.parameter_count());
  const std::vector<int32_t> ids = random_ids(8, par.vocab_size, 2);
  const llm::Tensor logits = model.forward(ids, 1, 8).value().contiguous();
  for (int64_t i = 0; i < logits.numel(); ++i) {
    LLM_CHECK(std::isfinite(logits.data()[i]));
  }
}

LLM_TEST(Model, Gemma4ParPresetKeepsGemma4MechanismsAtBareBudget) {
  const ModelConfig par = ModelConfig::by_name("gemma4_par");
  LLM_CHECK(par == ModelConfig::gemma4_par());
  // Механизмы Gemma 4 на месте.
  LLM_CHECK(par.sandwich_norm && par.qk_norm && par.v_norm &&
            par.layer_output_scale && par.scale_embeddings);
  LLM_CHECK_GT(par.shared_kv_layers, static_cast<int64_t>(0));
  LLM_CHECK_GT(par.ple_dim, static_cast<int64_t>(0));
  LLM_CHECK_EQ(par.n_layers, static_cast<int64_t>(10));
  // Шаблон [4 локальных, 1 глобальный] x2; у глобальных слоёв голова и FFN шире.
  for (int64_t layer = 0; layer < par.n_layers; ++layer) {
    const bool global = (layer + 1) % 5 == 0;
    LLM_CHECK_EQ(par.layer_is_sliding(layer), !global);
    LLM_CHECK_EQ(par.layer_head_dim_at(layer),
                 static_cast<int64_t>(global ? 64 : 32));
    LLM_CHECK_EQ(par.layer_ffn_hidden_at(layer),
                 static_cast<int64_t>(global ? 218 : 109));
  }
  // Бюджет bare (1 535 104) с точностью 0.2%.
  const int64_t reference = ModelConfig::bare().parameter_count();
  LLM_CHECK_LT(std::abs(par.parameter_count() - reference) * 500, reference);
  Model model(par, 5);
  LLM_CHECK_EQ(model.parameter_count(), par.parameter_count());
  const std::vector<int32_t> ids = random_ids(8, par.vocab_size, 2);
  const llm::Tensor logits = model.forward(ids, 1, 8).value().contiguous();
  for (int64_t i = 0; i < logits.numel(); ++i) {
    LLM_CHECK(std::isfinite(logits.data()[i]));
  }
}
