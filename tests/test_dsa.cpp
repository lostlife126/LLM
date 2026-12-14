// Разреженное внимание DSA (индексатор поверх MLA): поведение слоя.
//
// Согласие с формулами transformers проверяется в test_deepseek_import.cpp на
// весах в их раскладке. Здесь — свойства самого слоя: кэш, причинность,
// предельные случаи, отказы.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/diagnostics.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::testing::random_tensor;

llm::Tensor* find_weight(std::vector<llm::nn::NamedParameter>* params,
                         const std::string& name) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    if ((*params)[i].name == name) {
      return &(*params)[i].value->value();
    }
  }
  return nullptr;
}

llm::nn::ModelConfig dsa_config(int64_t topk) {
  llm::nn::ModelConfig config;
  config.vocab_size = 16;
  config.d_model = 12;
  config.n_layers = 1;
  config.n_heads = 3;
  config.n_kv_heads = 3;
  config.max_seq_len = 16;
  config.ffn_hidden = 16;
  config.rope_theta = 50.0f;
  config.mla_kv_rank = 5;
  config.mla_q_rank = 6;
  config.mla_nope_dim = 4;
  config.mla_rope_dim = 2;
  config.mla_value_dim = 3;
  config.dsa_topk = topk;
  config.dsa_heads = topk > 0 ? 3 : 0;
  config.dsa_head_dim = topk > 0 ? 6 : 0;  // шире части с позицией
  config.validate();
  return config;
}

// Веса заметной величины, кроме нормировок: при начальном разбросе выходы так
// малы, что сравнение проходило бы и у неверной формулы.
void fill_all(std::vector<llm::nn::NamedParameter>* params, std::uint64_t seed,
              float factor) {
  for (std::size_t i = 0; i < params->size(); ++i) {
    llm::nn::NamedParameter& p = (*params)[i];
    llm::Tensor& target = p.value->value();
    if (p.name.find("norm") != std::string::npos) {
      continue;
    }
    const llm::Tensor values = random_tensor(target.shape(), ++seed);
    for (int64_t k = 0; k < target.numel(); ++k) {
      target.data()[k] = values.data()[k] * factor;
    }
  }
}

}  // namespace

LLM_TEST(Dsa, CachedStepsMatchFullPassIncludingChunkedPrefill) {
  const llm::nn::ModelConfig config = dsa_config(3);
  llm::Rng rng(81);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 900, 0.8f);
  const int64_t seq = 9;
  const llm::Tensor input =
      random_tensor(llm::Shape({2, seq, config.d_model}), 18, -1.5f, 1.5f);

  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor full = layer.forward(Var::constant(input), 0).value();

  // Два способа разложить тот же вход: целиком по одной позиции и порцией в
  // пять позиций с дальнейшими шагами. Порция идёт путём с раскрытием, шаги —
  // впитанным, и ключи индексатора в обоих случаях берутся из кэша.
  const int64_t chunk_sizes[2][2] = {{1, 1}, {5, 1}};
  double worst = 0.0;
  double scale = 0.0;
  for (int variant = 0; variant < 2; ++variant) {
    llm::nn::KvCache cache(config, 2);
    int64_t done = 0;
    bool first = true;
    while (done < seq) {
      const int64_t take =
          first ? chunk_sizes[variant][0] : chunk_sizes[variant][1];
      first = false;
      const llm::Tensor part = input.slice(1, done, take).contiguous();
      const llm::Tensor out =
          layer.forward(Var::constant(part), done, &cache, 0)
              .value()
              .contiguous();
      cache.advance(take);
      for (int64_t item = 0; item < 2; ++item) {
        for (int64_t t = 0; t < take; ++t) {
          for (int64_t c = 0; c < config.d_model; ++c) {
            const double want = full(item, done + t, c);
            scale = std::max(scale, std::fabs(want));
            worst = std::max(worst, std::fabs(out(item, t, c) - want));
          }
        }
      }
      done += take;
    }
  }
  LLM_CHECK_MSG(scale > 1e-2, "выход почти нулевой — сверять нечего");
  std::fprintf(stderr, "  DSA: кэш против полного прохода %.3e\n",
               worst / scale);
  // Допуск взят измерением (печатается выше): вчетверо выше замеренного.
  LLM_CHECK_MSG(worst < 8e-7 * scale, "расходится на " << worst / scale);
}

LLM_TEST(Dsa, TopkCoveringEverythingIsBitEqualToDenseAttention) {
  const llm::nn::ModelConfig sparse = dsa_config(64);
  llm::nn::ModelConfig dense = sparse;
  dense.dsa_topk = 0;
  dense.dsa_heads = 0;
  dense.dsa_head_dim = 0;
  dense.validate();
  llm::Rng rng_a(82);
  llm::Rng rng_b(83);
  llm::nn::LatentAttention with_indexer(sparse, &rng_a);
  llm::nn::LatentAttention without(dense, &rng_b);
  std::vector<llm::nn::NamedParameter> a;
  std::vector<llm::nn::NamedParameter> b;
  with_indexer.collect("attn", &a);
  without.collect("attn", &b);
  fill_all(&a, 1000, 0.8f);
  int64_t copied = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    llm::Tensor* from = find_weight(&a, b[i].name);
    LLM_CHECK_MSG(from != nullptr, b[i].name);
    b[i].value->value() = *from;
    ++copied;
  }
  LLM_CHECK(copied > 5);
  const llm::Tensor input =
      random_tensor(llm::Shape({2, 7, sparse.d_model}), 19, -1.5f, 1.5f);
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor x =
      with_indexer.forward(Var::constant(input), 0).value().contiguous();
  const llm::Tensor y =
      without.forward(Var::constant(input), 0).value().contiguous();
  bool nonzero = false;
  for (int64_t i = 0; i < x.numel(); ++i) {
    nonzero = nonzero || x.data()[i] != 0.0f;
    LLM_CHECK_MSG(x.data()[i] == y.data()[i], "элемент " << i);
  }
  LLM_CHECK(nonzero);
}

LLM_TEST(Dsa, FewerSelectedPositionsMeanMoreConcentratedAttention) {
  // attention_entropy — энтропия строки, поделённая на логарифм числа видимых
  // ей ключей: нуль — всё внимание в одной позиции, единица — равномерное. С
  // одной выбранной позицией внимание сосредоточено целиком (ноль), с каждой
  // следующей среднее значение растёт, а при запасе позиций совпадает с
  // плотным вниманием.
  const int64_t seq = 9;
  std::vector<double> entropy;
  for (int64_t k : {1, 2, 3, 64}) {
    const llm::nn::ModelConfig config = dsa_config(k);
    llm::Rng rng(84);
    llm::nn::LatentAttention layer(config, &rng);
    std::vector<llm::nn::NamedParameter> params;
    layer.collect("attn", &params);
    fill_all(&params, 1100, 0.8f);
    const llm::Tensor input =
        random_tensor(llm::Shape({2, seq, config.d_model}), 20, -1.5f, 1.5f);
    const llm::autograd::NoGradGuard no_grad;
    llm::nn::ForwardStats stats;
    layer.forward(Var::constant(input), 0, nullptr, 0, &stats);
    LLM_CHECK(stats.attention_entropy.size() == 1);
    entropy.push_back(stats.attention_entropy[0]);
  }
  std::fprintf(stderr,
               "  DSA, энтропия при k=1,2,3,много: %.4f %.4f %.4f %.4f\n",
               entropy[0], entropy[1], entropy[2], entropy[3]);
  LLM_CHECK_MSG(entropy[0] < 1e-6, "при одной позиции " << entropy[0]);
  LLM_CHECK(entropy[0] < entropy[1] && entropy[1] < entropy[2] &&
            entropy[2] < entropy[3]);
  LLM_CHECK_MSG(entropy[3] > 0.3,
                "плотное внимание почти не рассредоточено: " << entropy[3]);
}

LLM_TEST(Dsa, EqualIndexerScoresGoToTheEarlierPositions) {
  // Нулевая проекция весов голов обнуляет все оценки индексатора: равенство
  // везде. Правило разрешения — меньший номер позиции, поэтому запрос видит
  // позиции 0 и 1 (при topk = 2) и никаких других. Проверяется отзывчивостью:
  // правка входа в позиции 3 не должна менять выход в позиции 6, правка в
  // позиции 1 — должна.
  const llm::nn::ModelConfig config = dsa_config(2);
  llm::Rng rng(89);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 1500, 0.8f);
  llm::Tensor* zero = find_weight(&params, "attn.indexer.weights_proj.weight");
  LLM_CHECK(zero != nullptr);
  for (int64_t i = 0; i < zero->numel(); ++i) {
    zero->data()[i] = 0.0f;
  }
  const llm::Tensor input =
      random_tensor(llm::Shape({1, 8, config.d_model}), 24, -1.5f, 1.5f);
  const llm::autograd::NoGradGuard no_grad;
  const auto last = [&](int64_t position) {
    llm::Tensor changed = input;
    changed =
        random_tensor(llm::Shape({1, 8, config.d_model}), 24, -1.5f, 1.5f);
    for (int64_t c = 0; c < config.d_model; ++c) {
      changed.data()[position * config.d_model + c] += 2.0f;
    }
    return layer.forward(Var::constant(changed), 0).value().contiguous();
  };
  const llm::Tensor base =
      layer.forward(Var::constant(input), 0).value().contiguous();
  const llm::Tensor via_unselected = last(3);
  const llm::Tensor via_selected = last(1);
  double unselected = 0.0;
  double selected = 0.0;
  for (int64_t c = 0; c < config.d_model; ++c) {
    unselected = std::max(
        unselected, static_cast<double>(
                        std::fabs(base(0, 6, c) - via_unselected(0, 6, c))));
    selected = std::max(
        selected,
        static_cast<double>(std::fabs(base(0, 6, c) - via_selected(0, 6, c))));
  }
  LLM_CHECK_MSG(unselected == 0.0,
                "позиция 3 повлияла на выход: " << unselected);
  LLM_CHECK_MSG(selected > 1e-3, "позиция 1 не повлияла: " << selected);
}

LLM_TEST(Dsa, FutureTokensDoNotChangeEarlierOutputs) {
  const llm::nn::ModelConfig config = dsa_config(2);
  llm::Rng rng(85);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 1200, 0.8f);
  llm::Tensor input =
      random_tensor(llm::Shape({1, 8, config.d_model}), 21, -1.5f, 1.5f);
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor before =
      layer.forward(Var::constant(input), 0).value().contiguous();
  for (int64_t c = 0; c < config.d_model; ++c) {
    input.data()[7 * config.d_model + c] += 3.0f;
  }
  const llm::Tensor after =
      layer.forward(Var::constant(input), 0).value().contiguous();
  for (int64_t t = 0; t < 7; ++t) {
    for (int64_t c = 0; c < config.d_model; ++c) {
      LLM_CHECK_MSG(before(0, t, c) == after(0, t, c), "позиция " << t);
    }
  }
  // Сторож: последняя позиция при этом изменилась.
  double moved = 0.0;
  for (int64_t c = 0; c < config.d_model; ++c) {
    moved = std::max(moved, static_cast<double>(
                                std::fabs(before(0, 7, c) - after(0, 7, c))));
  }
  LLM_CHECK(moved > 1e-3);
}

LLM_TEST(Dsa, RolledBackCacheDoesNotLeakRejectedIndexerKeys) {
  // Спекулятивная генерация: на проверку дописаны две позиции, затем кэш
  // откатывается и туда пишутся другие. Ключи индексатора откатываются
  // вместе с остальными, и позиции после отката видят только живое.
  const llm::nn::ModelConfig config = dsa_config(2);
  llm::Rng rng(86);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 1300, 0.8f);
  const llm::Tensor first_run =
      random_tensor(llm::Shape({1, 7, config.d_model}), 22, -1.5f, 1.5f);
  llm::Tensor second_run = first_run;
  for (int64_t t = 5; t < 7; ++t) {
    for (int64_t c = 0; c < config.d_model; ++c) {
      second_run.data()[t * config.d_model + c] += 2.0f;
    }
  }
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor want =
      layer.forward(Var::constant(second_run), 0).value().contiguous();

  llm::nn::KvCache cache(config, 1);
  layer.forward(Var::constant(first_run.slice(1, 0, 5).contiguous()), 0, &cache,
                0);
  cache.advance(5);
  layer.forward(Var::constant(first_run.slice(1, 5, 2).contiguous()), 5, &cache,
                0);
  cache.advance(2);
  cache.truncate(5);
  const llm::Tensor got =
      layer
          .forward(Var::constant(second_run.slice(1, 5, 2).contiguous()), 5,
                   &cache, 0)
          .value()
          .contiguous();
  double scale = 0.0;
  double worst = 0.0;
  for (int64_t t = 0; t < 2; ++t) {
    for (int64_t c = 0; c < config.d_model; ++c) {
      scale =
          std::max(scale, static_cast<double>(std::fabs(want(0, 5 + t, c))));
      worst = std::max(worst, static_cast<double>(
                                  std::fabs(got(0, t, c) - want(0, 5 + t, c))));
    }
  }
  LLM_CHECK(scale > 1e-2);
  LLM_CHECK_MSG(worst < 8e-7 * scale, "расходится на " << worst / scale);
}

LLM_TEST(Dsa, ResultDoesNotDependOnThreadCount) {
  const llm::nn::ModelConfig config = dsa_config(3);
  llm::Rng rng(87);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  fill_all(&params, 1400, 0.8f);
  const llm::Tensor input =
      random_tensor(llm::Shape({3, 9, config.d_model}), 23, -1.5f, 1.5f);
  const auto run = [&]() {
    const llm::autograd::NoGradGuard no_grad;
    llm::nn::KvCache cache(config, 3);
    layer.forward(Var::constant(input.slice(1, 0, 6).contiguous()), 0, &cache,
                  0);
    cache.advance(6);
    const llm::Tensor step =
        layer
            .forward(Var::constant(input.slice(1, 6, 1).contiguous()), 6,
                     &cache, 0)
            .value()
            .contiguous();
    const llm::Tensor all =
        layer.forward(Var::constant(input), 0).value().contiguous();
    return std::make_pair(step, all);
  };
  std::pair<llm::Tensor, llm::Tensor> one;
  std::pair<llm::Tensor, llm::Tensor> many;
  {
    const llm::testing::WidthGuard guard(1);
    one = run();
  }
  {
    const llm::testing::WidthGuard guard(4);
    many = run();
  }
  for (int64_t i = 0; i < one.first.numel(); ++i) {
    LLM_CHECK_MSG(one.first.data()[i] == many.first.data()[i], "шаг " << i);
  }
  for (int64_t i = 0; i < one.second.numel(); ++i) {
    LLM_CHECK_MSG(one.second.data()[i] == many.second.data()[i],
                  "проход " << i);
  }
  LLM_CHECK(one.second.data()[0] != 0.0f);
}

LLM_TEST(Dsa, ConfigIsValidatedAndPartOfIdentity) {
  const llm::nn::ModelConfig base = dsa_config(3);
  llm::nn::ModelConfig c = base;
  c.validate();

  // Без MLA индексатору не к чему.
  llm::nn::ModelConfig plain;
  plain.dsa_topk = 3;
  plain.dsa_heads = 2;
  plain.dsa_head_dim = 4;
  LLM_EXPECT_THROWS(plain.validate());
  // Без сжатия запроса у индексатора нет входа.
  c = base;
  c.mla_q_rank = 0;
  LLM_EXPECT_THROWS(c.validate());
  // Головы и размерность обязательны.
  c = base;
  c.dsa_heads = 0;
  LLM_EXPECT_THROWS(c.validate());
  c = base;
  c.dsa_head_dim = 0;
  LLM_EXPECT_THROWS(c.validate());
  // Голова уже части с позицией: поворачивать нечего.
  c = base;
  c.dsa_head_dim = 1;
  LLM_EXPECT_THROWS(c.validate());
  // Размерности без включения ничего не значат.
  c = base;
  c.dsa_topk = 0;
  LLM_EXPECT_THROWS(c.validate());
  c = base;
  c.dsa_topk = -1;
  LLM_EXPECT_THROWS(c.validate());

  // Часть тождества конфигурации.
  c = base;
  c.dsa_topk = 4;
  LLM_CHECK(c != base);
  c = base;
  c.dsa_heads = 2;
  LLM_CHECK(c != base);
  c = base;
  c.dsa_head_dim = 8;
  LLM_CHECK(c != base);
  LLM_CHECK(base.to_string().find("dsa=3/3x6") != std::string::npos);
  LLM_CHECK(dsa_config(0).to_string().find("dsa=") == std::string::npos);

  // Число параметров растёт ровно на веса индексатора.
  const llm::nn::ModelConfig off = [&]() {
    llm::nn::ModelConfig d = base;
    d.dsa_topk = 0;
    d.dsa_heads = 0;
    d.dsa_head_dim = 0;
    return d;
  }();
  const int64_t extra = base.mla_q_rank * 3 * 6  // wq_b
                        + base.d_model * 6       // wk
                        + 2 * 6                  // вес и сдвиг k_norm
                        + base.d_model * 3;      // weights_proj
  LLM_CHECK_EQ(base.parameter_count() - off.parameter_count(),
               extra * base.n_layers);
}

LLM_TEST(Dsa, IndexerWeightsAreNotTrainableButAreSaved) {
  const llm::nn::ModelConfig config = dsa_config(2);
  llm::Rng rng(88);
  llm::nn::LatentAttention layer(config, &rng);
  std::vector<llm::nn::NamedParameter> params;
  layer.collect("attn", &params);
  int64_t indexer = 0;
  for (std::size_t i = 0; i < params.size(); ++i) {
    const bool is_indexer =
        params[i].name.find(".indexer.") != std::string::npos;
    indexer += is_indexer ? 1 : 0;
    LLM_CHECK_MSG(params[i].value->requires_grad() == !is_indexer,
                  params[i].name);
  }
  // wq_b, wk, вес и сдвиг нормировки, weights_proj.
  LLM_CHECK_EQ(indexer, 5);
}

LLM_TEST(Dsa, CacheKeepsIndexerKeysOnlyWhenEnabled) {
  llm::nn::KvCache cache(dsa_config(3), 2);
  llm::Tensor keys = random_tensor(llm::Shape({2, 4, 6}), 3);
  llm::Tensor view;
  cache.append_index(0, keys, &view);
  LLM_CHECK(view.shape() == llm::Shape({2, 4, 6}));
  // Чужая ширина отвергается.
  LLM_EXPECT_THROWS(
      cache.append_index(0, random_tensor(llm::Shape({2, 4, 5}), 4), &view));
  // Без DSA ключей индексатора нет вовсе.
  llm::nn::ModelConfig off = dsa_config(0);
  off.dsa_heads = 0;
  off.dsa_head_dim = 0;
  llm::nn::KvCache bare(off, 2);
  LLM_EXPECT_THROWS(bare.append_index(0, keys, &view));
}

LLM_TEST(Dsa, ModelWithoutFloatWeightsStillRunsTheIndexer) {
  // В модели без float-весов (kInt8Only) большие матрицы квантованы, а лёгкий
  // индексатор остаётся float: он ничего не весит, а его оценки решают выбор.
  // Шаги по кэшу и полный проход ОДНОЙ такой модели обязаны совпадать: у неё
  // нет float-веса kv_up, оба пути идут с раскрытием, и расхождение могло бы
  // дать только индексатор. (С моделью, у которой float-вес есть, она не
  // совпадёт и без DSA: у той шаг идёт впитанным путём по неквантованному
  // kv_up — разница в ошибку квантования, это известно по MLA.)
  llm::nn::ModelConfig config = dsa_config(2);
  config.max_seq_len = 12;
  llm::nn::Model source(config, 5);
  {
    std::vector<llm::nn::NamedParameter> all = source.parameters();
    fill_all(&all, 1600, 0.8f);
  }
  const std::string path = "/tmp/llm_dsa_int8_only.llmw";
  llm::serialize::save_checkpoint(path, &source, 0);
  llm::nn::Model only(config, 0, llm::nn::WeightStorage::kInt8Only);
  llm::serialize::load_checkpoint(path, &only);

  const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 11, 4};
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor full = only.forward(ids, 1, 8).value().contiguous();
  llm::nn::KvCache cache(config, 1);
  llm::Tensor step;
  for (int64_t t = 0; t < 8; ++t) {
    // Модель сама двигает длину кэша.
    step = only.forward_last(
                   std::vector<int32_t>(1, ids[static_cast<std::size_t>(t)]), 1,
                   1, cache.length(), &cache)
               .value()
               .contiguous();
  }
  double spread = 0.0;
  double worst = 0.0;
  for (int64_t v = 0; v < config.vocab_size; ++v) {
    spread = std::max(spread, static_cast<double>(std::fabs(full(0, 7, v))));
    worst = std::max(
        worst, static_cast<double>(std::fabs(step(0, v) - full(0, 7, v))));
  }
  std::fprintf(stderr,
               "  DSA, int8-only: шаг по кэшу против полного прохода %.3e\n",
               worst / spread);
  LLM_CHECK(spread > 1e-3);
  // Целочисленное умножение квантует активации со своим масштабом на вызов:
  // на строке из одной позиции и на восьми он разный, отсюда шум порядка
  // 4e-3 (замерено выше, как у PromptPassIsCloseToFloat). Допуск вчетверо выше;
  // выбор другой позиции дал бы расхождение порядка единицы.
  LLM_CHECK_MSG(worst < 1.7e-2 * spread, worst / spread);
  std::remove(path.c_str());
}
