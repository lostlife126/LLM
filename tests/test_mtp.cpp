// Предсказание нескольких токенов (MTP).
//
// Главный риск здесь — выравнивание: на сколько позиций сдвинуты токены,
// подмешиваемые в модуль, и цели потери. Сдвиг на единицу не падает и не
// портит обучение заметно, он делает модуль предсказателем чего-то другого.
// Эталон выравнивания выписан в тесте своими индексами и сверяется с потерей
// модели, а причинность — отдельной проверкой: что глубина видит, а чего нет.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "testing.h"
#include "train/trainer.h"

namespace {

using llm::autograd::Var;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::testing::random_tensor;

ModelConfig mtp_config(int64_t depth) {
  ModelConfig config;
  config.vocab_size = 20;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 2;
  config.n_kv_heads = 2;
  config.max_seq_len = 16;
  config.ffn_hidden = 24;
  config.init_std = 0.3f;
  config.mtp_depth = depth;
  config.mtp_loss_coef = 0.4f;
  config.validate();
  return config;
}

std::vector<int32_t> tokens(int64_t count, int64_t vocab, std::uint64_t seed) {
  llm::Rng rng(seed);
  std::vector<int32_t> ids;
  for (int64_t i = 0; i < count; ++i) {
    ids.push_back(
        static_cast<int32_t>(rng.index(static_cast<uint64_t>(vocab))));
  }
  return ids;
}

// Перекрёстная энтропия строк логитов против целей, в double и своими руками.
double reference_cross_entropy(const llm::Tensor& logits,
                               const std::vector<int32_t>& targets,
                               int64_t rows, int64_t vocab) {
  double total = 0.0;
  for (int64_t row = 0; row < rows; ++row) {
    double peak = -1e300;
    for (int64_t v = 0; v < vocab; ++v) {
      peak =
          std::max(peak, static_cast<double>(logits.data()[row * vocab + v]));
    }
    double sum = 0.0;
    for (int64_t v = 0; v < vocab; ++v) {
      sum +=
          std::exp(static_cast<double>(logits.data()[row * vocab + v]) - peak);
    }
    total +=
        peak + std::log(sum) -
        static_cast<double>(
            logits
                .data()[row * vocab + targets[static_cast<std::size_t>(row)]]);
  }
  return total / static_cast<double>(rows);
}

}  // namespace

LLM_TEST(Mtp, LossAlignmentMatchesHandWrittenIndices) {
  // Потеря глубины k — энтропия предсказания токена i + k + 1 по состоянию
  // позиции i, с токеном i + k в модуле. Здесь это пересчитано заново из
  // публичных частей модели со СВОИМИ индексами и сверено с тем, что отдаёт
  // loss().
  const int64_t batch = 2;
  const int64_t seq = 9;
  for (int64_t depth : {1, 2}) {
    const ModelConfig config = mtp_config(depth);
    Model model(config, 71);
    const std::vector<int32_t> ids = tokens(batch * seq, config.vocab_size, 5);

    llm::nn::ForwardStats stats;
    const Var total = model.loss(ids, batch, seq, &stats);

    const llm::autograd::NoGradGuard no_grad;
    Var previous = model.hidden_states(ids, batch, seq);
    double mean_mtp = 0.0;
    for (int64_t k = 1; k <= depth; ++k) {
      const int64_t length = seq - 1 - k;
      // Вручную: токены, которые подмешиваются, и цели.
      std::vector<int32_t> mixed;
      std::vector<int32_t> aims;
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t i = 0; i < length; ++i) {
          mixed.push_back(ids[static_cast<std::size_t>(b * seq + (i + k))]);
          aims.push_back(ids[static_cast<std::size_t>(b * seq + (i + k + 1))]);
        }
      }
      const Var cut = llm::autograd::slice(previous, 1, 0, length);
      previous = model.mtp_hidden(k, cut, mixed, batch, length);
      const llm::Tensor logits =
          model.output_logits(previous).value().contiguous();
      mean_mtp += reference_cross_entropy(logits, aims, batch * length,
                                          config.vocab_size);
    }
    mean_mtp /= static_cast<double>(depth);

    // Замеренное расхождение — округление float: до 7.0e-8 у потери модулей и
    // до 1.5e-7 у полной; допуск вчетверо выше наибольшего.
    LLM_CHECK_MSG(std::fabs(stats.mtp_cross_entropy - mean_mtp) < 6e-7,
                  "глубина " << depth << ": потеря MTP "
                             << stats.mtp_cross_entropy << " против эталона "
                             << mean_mtp);
    const double expected_total =
        stats.cross_entropy + config.mtp_loss_coef * mean_mtp;
    LLM_CHECK_MSG(std::fabs(*total.value().data() - expected_total) < 6e-7,
                  "глубина " << depth << ": полная потеря "
                             << *total.value().data() << " против "
                             << expected_total);
    // Сторож: модуль вообще что-то добавил.
    LLM_CHECK(mean_mtp > 1.0);
  }
}

LLM_TEST(Mtp, DepthSeesTheNextTokenButNotThePastTheTarget) {
  // Модуль глубины один в позиции i получает эмбеддинг токена i + 1 и состояние
  // позиции i, которое само причинно. Значит логит модуля в позиции i зависит
  // от токенов 0..i+1 и НЕ зависит от i + 2 и дальше. Если выравнивание
  // сдвинуто на единицу в любую сторону, одна из двух проверок падает.
  const ModelConfig config = mtp_config(1);
  Model model(config, 72);
  const int64_t seq = 8;
  const int64_t at = 3;
  const std::vector<int32_t> base = tokens(seq, config.vocab_size, 6);

  const auto module_logits = [&](const std::vector<int32_t>& ids) {
    const llm::autograd::NoGradGuard no_grad;
    const Var hidden = model.hidden_states(ids, 1, seq);
    const int64_t length = seq - 2;
    std::vector<int32_t> mixed(ids.begin() + 1, ids.begin() + 1 + length);
    const Var module = model.mtp_hidden(
        1, llm::autograd::slice(hidden, 1, 0, length), mixed, 1, length);
    return model.output_logits(module).value().contiguous();
  };
  const llm::Tensor reference = module_logits(base);
  const auto differs = [&](const llm::Tensor& other) {
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      if (other.data()[at * config.vocab_size + v] !=
          reference.data()[at * config.vocab_size + v]) {
        return true;
      }
    }
    return false;
  };
  const auto change = [&](int64_t index) {
    std::vector<int32_t> ids = base;
    ids[static_cast<std::size_t>(index)] =
        (ids[static_cast<std::size_t>(index)] + 1) %
        static_cast<int32_t>(config.vocab_size);
    return module_logits(ids);
  };
  // Видит: сам токен позиции, следующий токен (его эмбеддинг в модуле).
  LLM_CHECK_MSG(differs(change(at)), "модуль не видит токена своей позиции");
  LLM_CHECK_MSG(differs(change(at + 1)),
                "модуль не видит следующего токена — выравнивание сдвинуто");
  // Не видит: токен через один, а дальше тем более.
  LLM_CHECK_MSG(!differs(change(at + 2)),
                "модуль видит токен i + 2 — подсмотрена цель");
  LLM_CHECK_MSG(!differs(change(at + 3)), "модуль видит токен i + 3");
}

LLM_TEST(Mtp, ModulesAddParametersWithTheirOwnNames) {
  const ModelConfig config = mtp_config(2);
  Model model(config, 73);
  LLM_CHECK_EQ(model.parameter_count(), config.parameter_count());
  ModelConfig plain = config;
  plain.mtp_depth = 0;
  plain.mtp_loss_coef = 0.0f;
  plain.validate();
  LLM_CHECK(config.parameter_count() > plain.parameter_count());
  // Модели без модулей получают те же веса при том же зерне: модули заводятся
  // последними и не сдвигают случайные числа основной модели.
  Model without(plain, 73);
  std::vector<llm::nn::NamedParameter> a = model.parameters();
  std::vector<llm::nn::NamedParameter> b = without.parameters();
  int64_t shared = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    LLM_CHECK_EQ(a[i].name, b[i].name);
    const llm::Tensor& x = a[i].value->value();
    const llm::Tensor& y = b[i].value->value();
    for (int64_t k = 0; k < x.numel(); ++k) {
      LLM_CHECK_MSG(x.data()[k] == y.data()[k],
                    a[i].name << ", элемент " << k << " разошёлся");
    }
    ++shared;
  }
  LLM_CHECK(shared > 10);
  int64_t module_params = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    module_params += a[i].name.rfind("mtp", 0) == 0 ? 1 : 0;
  }
  LLM_CHECK(module_params > 0);
  bool first = false;
  bool second = false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    first = first || a[i].name == "mtp1.from_embedding.weight";
    second = second || a[i].name == "mtp2.out_norm.weight";
  }
  LLM_CHECK(first && second);
}

LLM_TEST(Mtp, LossReachesTheTrunkAndTheSharedEmbedding) {
  // Сигнал модулей обязан доходить до основной модели и до общей таблицы
  // эмбеддингов — иначе они учились бы вхолостую. Сравнивается градиент модели
  // с MTP и той же модели без него (веса основной части совпадают, см. выше).
  const int64_t batch = 2;
  const int64_t seq = 7;
  const ModelConfig with_config = mtp_config(1);
  ModelConfig without_config = with_config;
  without_config.mtp_depth = 0;
  without_config.mtp_loss_coef = 0.0f;
  without_config.validate();
  Model with(with_config, 74);
  Model without(without_config, 74);
  const std::vector<int32_t> ids =
      tokens(batch * seq, with_config.vocab_size, 7);
  with.loss(ids, batch, seq).backward();
  without.loss(ids, batch, seq).backward();

  const auto grad_of = [](Model* model, const std::string& name) {
    const std::vector<llm::nn::NamedParameter> params = model->parameters();
    for (std::size_t i = 0; i < params.size(); ++i) {
      if (params[i].name == name) {
        return params[i].value->grad();
      }
    }
    LLM_CHECK_MSG(false, "нет параметра " << name);
    return llm::Tensor();
  };
  for (const char* name : {"token_embedding", "block.0.attention.query.weight",
                           "block.1.mlp.down.weight"}) {
    const llm::Tensor a = grad_of(&with, name);
    const llm::Tensor b = grad_of(&without, name);
    double difference = 0.0;
    double magnitude = 0.0;
    for (int64_t i = 0; i < a.numel(); ++i) {
      difference += std::fabs(a.data()[i] - b.data()[i]);
      magnitude += std::fabs(b.data()[i]);
    }
    LLM_CHECK_MSG(difference > 1e-3 * magnitude,
                  name << ": градиент не изменился от модулей (" << difference
                       << " при " << magnitude << ")");
  }
}

LLM_TEST(Mtp, ModulesLearnToLookAhead) {
  // На узоре, где токен i + 2 однозначно следует из токена i + 1, модуль
  // обязан выучить предсказание «через один» — иначе обучение MTP бесполезно.
  // Узор — арифметическая прогрессия по модулю словаря: токен определяет
  // следующий, а значит и следующий за ним.
  ModelConfig config = mtp_config(1);
  config.init_std = 0.1f;
  config.validate();
  Model model(config, 75);
  std::vector<int32_t> ids;
  for (int item = 0; item < 2; ++item) {
    for (int i = 0; i < 8; ++i) {
      ids.push_back(
          static_cast<int32_t>((item * 3 + i * 7) % config.vocab_size));
    }
  }
  llm::nn::ForwardStats before;
  model.loss(ids, 2, 8, &before);
  llm::train::overfit_batch(&model, ids, 2, 8, 200, 3e-3f);
  llm::nn::ForwardStats after;
  model.loss(ids, 2, 8, &after);
  LLM_CHECK_MSG(after.mtp_cross_entropy < 0.25f * before.mtp_cross_entropy,
                "потеря MTP упала только с " << before.mtp_cross_entropy
                                             << " до "
                                             << after.mtp_cross_entropy);
  LLM_CHECK(after.cross_entropy < 0.25f * before.cross_entropy);
}

LLM_TEST(Mtp, ConfigIsValidatedAndPartOfIdentity) {
  const ModelConfig base = mtp_config(1);
  ModelConfig plain = base;
  plain.mtp_depth = 0;
  plain.mtp_loss_coef = 0.0f;
  plain.validate();
  LLM_CHECK(base != plain);
  ModelConfig other_depth = mtp_config(2);
  LLM_CHECK(other_depth != base);
  ModelConfig other_coef = base;
  other_coef.mtp_loss_coef = 0.9f;
  LLM_CHECK(other_coef != base);

  ModelConfig orphan_coef = plain;
  orphan_coef.mtp_loss_coef = 0.3f;
  LLM_EXPECT_THROWS(orphan_coef.validate());
  ModelConfig no_coef = base;
  no_coef.mtp_loss_coef = 0.0f;
  LLM_EXPECT_THROWS(no_coef.validate());
  ModelConfig negative_depth = base;
  negative_depth.mtp_depth = -1;
  LLM_EXPECT_THROWS(negative_depth.validate());
  ModelConfig negative_coef = base;
  negative_coef.mtp_loss_coef = -0.1f;
  LLM_EXPECT_THROWS(negative_coef.validate());
  ModelConfig infinite_coef = base;
  infinite_coef.mtp_loss_coef = std::numeric_limits<float>::infinity();
  LLM_EXPECT_THROWS(infinite_coef.validate());
  ModelConfig short_window = mtp_config(3);
  short_window.max_seq_len = 4;
  LLM_EXPECT_THROWS(short_window.validate());
  short_window.max_seq_len = 5;
  short_window.validate();

  // Окно обучения короче глубины + 2: у дальнего модуля нет ни одной цели.
  Model model(mtp_config(2), 76);
  const std::vector<int32_t> ids = tokens(3, 20, 8);
  LLM_EXPECT_THROWS(model.loss(ids, 1, 3));
  const std::vector<int32_t> enough = tokens(4, 20, 8);
  model.loss(enough, 1, 4);

  // Адаптеры LoRA с модулями не сочетаются.
  llm::nn::LoraConfig lora;
  lora.rank = 2;
  Model with_modules(base, 77);
  LLM_EXPECT_THROWS(with_modules.enable_lora(lora));
}
