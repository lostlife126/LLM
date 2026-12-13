// Спекулятивная генерация по черновикам модуля MTP.
//
// Главное свойство — совпадение с обычной жадной генерацией: принимается только
// то, что основная модель выбрала бы сама. Проверяется на двух моделях,
// которые ходят по разным ветвям: с необученными модулями черновики почти
// всегда отвергаются (ветвь отката кэша), с обученными — подтверждаются (ветвь
// двух токенов за проход).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/random.h"
#include "infer/generate.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "testing.h"
#include "train/trainer.h"

namespace {

using llm::infer::GenerateConfig;
using llm::infer::GenerateResult;
using llm::infer::SpeculativeStats;
using llm::nn::Model;
using llm::nn::ModelConfig;

ModelConfig spec_config() {
  ModelConfig config;
  config.vocab_size = 20;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 2;
  config.n_kv_heads = 2;
  config.max_seq_len = 48;
  config.ffn_hidden = 24;
  config.init_std = 0.1f;
  config.mtp_depth = 1;
  config.mtp_loss_coef = 0.5f;
  config.validate();
  return config;
}

GenerateConfig greedy(int64_t tokens) {
  GenerateConfig config;
  config.max_tokens = tokens;
  config.sampler.temperature = 0.0f;
  return config;
}

// Узор, где следующий токен однозначно следует из предыдущего: после обучения
// и основная модель, и модуль глубины один его угадывают.
std::vector<int32_t> pattern_ids(int64_t vocab) {
  std::vector<int32_t> ids;
  for (int item = 0; item < 4; ++item) {
    for (int i = 0; i < 16; ++i) {
      ids.push_back(static_cast<int32_t>((item * 3 + i * 7) % vocab));
    }
  }
  return ids;
}

}  // namespace

LLM_TEST(Speculative, MatchesPlainGreedyWithUntrainedModules) {
  // Модули не обучены, и черновики почти всегда неверны: путь отката кэша
  // проходит на каждом цикле. Любая ошибка в откате (забытая запись черновика
  // в основном кэше, лишнее скрытое состояние) дала бы расхождение текста.
  const ModelConfig config = spec_config();
  Model model(config, 91);
  for (std::uint64_t seed : {1, 2, 3}) {
    llm::Rng rng(seed);
    std::vector<int32_t> prompt;
    for (int i = 0; i < 5; ++i) {
      prompt.push_back(static_cast<int32_t>(rng.index(20)));
    }
    const GenerateConfig request = greedy(24);
    const GenerateResult plain = llm::infer::generate(&model, prompt, request);
    SpeculativeStats stats;
    const GenerateResult fast =
        llm::infer::generate_speculative(&model, prompt, request, &stats);
    LLM_CHECK_MSG(plain.tokens == fast.tokens,
                  "затравка " << seed << ": текст разошёлся");
    LLM_CHECK_EQ(static_cast<int64_t>(fast.tokens.size()), request.max_tokens);
    // Сторож: ветвь отката действительно проходила.
    LLM_CHECK_MSG(stats.drafted > 0 && stats.accepted < stats.drafted,
                  "отвергнутых черновиков нет — проверка не про откат");
  }
}

LLM_TEST(Speculative, MatchesPlainGreedyAndSavesPassesWithTrainedModules) {
  // После обучения на узоре черновики подтверждаются: два токена за проход.
  const ModelConfig config = spec_config();
  Model model(config, 92);
  const std::vector<int32_t> ids = pattern_ids(config.vocab_size);
  llm::train::overfit_batch(&model, ids, 4, 16, 250, 3e-3f);

  const std::vector<int32_t> prompt(ids.begin(), ids.begin() + 6);
  const GenerateConfig request = greedy(30);
  const GenerateResult plain = llm::infer::generate(&model, prompt, request);
  SpeculativeStats stats;
  const GenerateResult fast =
      llm::infer::generate_speculative(&model, prompt, request, &stats);
  LLM_CHECK(plain.tokens == fast.tokens);
  LLM_CHECK_MSG(stats.accepted > 0, "ни один черновик не подтвердился");
  // Выигрыш в проходах основной модели: подтверждение даёт второй токен даром,
  // поэтому проходов меньше, чем токенов.
  LLM_CHECK_MSG(stats.cycles < static_cast<int64_t>(fast.tokens.size()),
                "проходов " << stats.cycles << " при " << fast.tokens.size()
                            << " токенах");
  // Сторож: основная модель обучена (иначе совпадение ничего не значило бы).
  llm::nn::ForwardStats trained;
  model.loss(ids, 4, 16, &trained);
  LLM_CHECK(trained.top1_accuracy > 0.9f);
}

LLM_TEST(Speculative, StopsLikePlainGenerationAtTokensContextAndStopToken) {
  const ModelConfig config = spec_config();
  Model model(config, 93);
  const std::vector<int32_t> prompt = {1, 2, 3, 4};

  // Окно: затравка почти заполняет контекст, остановка по заполнению.
  std::vector<int32_t> long_prompt(config.max_seq_len - 3, 5);
  const GenerateConfig request = greedy(40);
  const GenerateResult plain =
      llm::infer::generate(&model, long_prompt, request);
  const GenerateResult fast =
      llm::infer::generate_speculative(&model, long_prompt, request);
  LLM_CHECK(plain.tokens == fast.tokens);
  LLM_CHECK(plain.stop_reason == fast.stop_reason);
  LLM_CHECK(fast.stop_reason == llm::infer::StopReason::kContextFull);

  // Стоп-токен: тот, что обычная генерация выдаёт четвёртым.
  const GenerateResult free_run =
      llm::infer::generate(&model, prompt, greedy(12));
  GenerateConfig stopping = greedy(12);
  stopping.stop_token = free_run.tokens[3];
  const GenerateResult plain_stop =
      llm::infer::generate(&model, prompt, stopping);
  const GenerateResult fast_stop =
      llm::infer::generate_speculative(&model, prompt, stopping);
  LLM_CHECK(plain_stop.tokens == fast_stop.tokens);
  LLM_CHECK(fast_stop.stop_reason == llm::infer::StopReason::kStopToken);
  LLM_CHECK(fast_stop.tokens.size() <= 4);

  // Лимит токенов, нечётный: цикл не должен выдать лишний.
  for (int64_t limit : {1, 2, 3, 7}) {
    const GenerateResult a =
        llm::infer::generate(&model, prompt, greedy(limit));
    const GenerateResult b =
        llm::infer::generate_speculative(&model, prompt, greedy(limit));
    LLM_CHECK_MSG(
        a.tokens == b.tokens && static_cast<int64_t>(b.tokens.size()) == limit,
        "лимит " << limit);
  }
}

LLM_TEST(Speculative, RefusesWhatItCannotVerify) {
  const std::vector<int32_t> prompt = {1, 2, 3};
  // Нет модулей.
  ModelConfig plain = spec_config();
  plain.mtp_depth = 0;
  plain.mtp_loss_coef = 0.0f;
  plain.validate();
  Model without(plain, 1);
  LLM_EXPECT_THROWS(
      llm::infer::generate_speculative(&without, prompt, greedy(4)));

  Model model(spec_config(), 2);
  // Случайный выбор и штраф за повторы проверять разом по двум логитам нельзя.
  GenerateConfig sampled = greedy(4);
  sampled.sampler.temperature = 0.8f;
  LLM_EXPECT_THROWS(llm::infer::generate_speculative(&model, prompt, sampled));
  GenerateConfig penalised = greedy(4);
  penalised.sampler.repetition_penalty = 1.2f;
  LLM_EXPECT_THROWS(
      llm::infer::generate_speculative(&model, prompt, penalised));

  // Линейные слои: состояние не откатывается.
  ModelConfig hybrid = spec_config();
  hybrid.full_attention_period = 2;
  hybrid.validate();
  Model linear(hybrid, 3);
  LLM_EXPECT_THROWS(
      llm::infer::generate_speculative(&linear, prompt, greedy(4)));

  LLM_EXPECT_THROWS(llm::infer::generate_speculative(
      &model, std::vector<int32_t>(), greedy(4)));
}

LLM_TEST(Speculative, CacheRollsBackAndKeepsModuleLengthsApart) {
  const ModelConfig config = spec_config();
  llm::nn::KvCache cache(config, 1);
  LLM_CHECK_EQ(cache.module_length(1), static_cast<int64_t>(0));
  cache.advance(5);
  cache.truncate(3);
  LLM_CHECK_EQ(cache.length(), static_cast<int64_t>(3));
  LLM_EXPECT_THROWS(cache.truncate(4));  // только назад
  cache.advance_module(1, 4);
  LLM_CHECK_EQ(cache.module_length(1), static_cast<int64_t>(4));
  LLM_CHECK_EQ(cache.length(), static_cast<int64_t>(3));  // независимы
  cache.truncate_module(1, 2);
  LLM_CHECK_EQ(cache.module_length(1), static_cast<int64_t>(2));
  LLM_EXPECT_THROWS(cache.truncate_module(1, 3));
  LLM_EXPECT_THROWS(cache.module_length(2));
  cache.reset();
  LLM_CHECK_EQ(cache.module_length(1), static_cast<int64_t>(0));

  // Запись в слот модуля идёт с ЕГО длины, а не с длины основного кэша.
  llm::Tensor keys = llm::Tensor::full(llm::Shape({1, 2, 3, 8}), 1.0f);
  llm::Tensor values = llm::Tensor::full(llm::Shape({1, 2, 3, 8}), 2.0f);
  llm::Tensor key_view;
  llm::Tensor value_view;
  cache.advance(10);
  cache.append(config.n_layers, keys, values, &key_view, &value_view);
  LLM_CHECK_EQ(key_view.shape().dim(2), static_cast<int64_t>(3));
  cache.advance_module(1, 3);
  cache.append(config.n_layers, keys, values, &key_view, &value_view);
  LLM_CHECK_EQ(key_view.shape().dim(2), static_cast<int64_t>(6));
}

namespace {

// Сверка каждого черновика с модулем, пересчитанным с нуля без кэша.
void check_drafts_against_scratch(Model* model, const ModelConfig& config,
                                  const std::vector<int32_t>& prompt,
                                  int64_t tokens, SpeculativeStats* stats) {
  const GenerateResult run =
      llm::infer::generate_speculative(model, prompt, greedy(tokens), stats);
  LLM_CHECK(stats->drafted > 5);
  LLM_CHECK_EQ(stats->draft_positions.size(), stats->draft_tokens.size());
  std::vector<int32_t> text = prompt;
  text.insert(text.end(), run.tokens.begin(), run.tokens.end());
  const llm::autograd::NoGradGuard no_grad;
  for (std::size_t i = 0; i < stats->draft_tokens.size(); ++i) {
    // Токен на позиции p выбран основной моделью; черновик — предсказание
    // токена p + 2 по состоянию позиции p и токену p + 1.
    const int64_t p = stats->draft_positions[i] - 1;
    const std::vector<int32_t> head(text.begin(), text.begin() + p + 1);
    const llm::Tensor hidden =
        model->hidden_states(head, 1, p + 1).value().contiguous();
    const std::vector<int32_t> shifted(text.begin() + 1, text.begin() + p + 2);
    const llm::Tensor module =
        model
            ->mtp_hidden(1, llm::autograd::Var::constant(hidden), shifted, 1,
                         p + 1)
            .value()
            .contiguous();
    const llm::Tensor logits =
        model->output_logits(llm::autograd::Var::constant(module))
            .value()
            .contiguous();
    int64_t best = 0;
    for (int64_t v = 1; v < config.vocab_size; ++v) {
      if (logits.data()[p * config.vocab_size + v] >
          logits.data()[p * config.vocab_size + best]) {
        best = v;
      }
    }
    // Сами логиты, а не только выбранный токен: обученная модель угадывает
    // токен по последнему слову, и потерянный в истории ключ выбор не меняет,
    // зато логиты сдвигает. Замер: кэш и пересчёт с нуля дают логиты ПОБИТОВО
    // равные (расхождение ровно нуль на всех черновиках обоих тестов) — так же,
    // как у обычной проверки кэша.
    double worst = 0.0;
    for (int64_t v = 0; v < config.vocab_size; ++v) {
      worst = std::max(
          worst, static_cast<double>(std::fabs(
                     logits.data()[p * config.vocab_size + v] -
                     stats->draft_logits[i][static_cast<std::size_t>(v)])));
    }
    LLM_CHECK_MSG(worst == 0.0,
                  "черновик " << i << ": логиты разошлись на " << worst);
    LLM_CHECK_MSG(best == stats->draft_tokens[i],
                  "черновик " << i << " после позиции "
                              << stats->draft_positions[i] << ": модуль с нуля "
                              << "предлагает " << best << ", а в генерации "
                              << stats->draft_tokens[i]);
  }
}

}  // namespace

LLM_TEST(Speculative, DraftsEqualTheModuleRunFromScratchAfterRejections) {
  // Текст на выходе от качества черновиков не зависит: принимается только то,
  // что выбрала бы основная модель. Поэтому ошибка в самом модуле — не тот
  // токен подмешан, не то смещение позиции, лишнее скрытое состояние после
  // отката — тестом на совпадение текста не видна. Здесь каждый черновик
  // сверяется с тем, что модуль предложил бы при пересчёте всей
  // последовательности с нуля без кэша.
  //
  // Разброс весов заметно больше, чем в других тестах: при малом черновики у
  // необученной модели почти не зависят от состояния, и сдвиг состояния на одну
  // позицию их не менял бы — проверка была бы слепа к тому, что и проверяет.
  ModelConfig config = spec_config();
  config.init_std = 0.6f;
  config.validate();
  Model model(config, 94);
  SpeculativeStats stats;
  check_drafts_against_scratch(&model, config, {3, 7, 1, 9, 4, 4}, 26, &stats);
  // Сторож: почти всё отвергается (ветвь отката), и черновики разнообразны.
  LLM_CHECK(stats.accepted * 2 < stats.drafted);
  std::vector<int32_t> distinct = stats.draft_tokens;
  std::sort(distinct.begin(), distinct.end());
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  LLM_CHECK_MSG(distinct.size() >= 4,
                "черновиков разных видов всего " << distinct.size());
}

LLM_TEST(Speculative, DraftsEqualTheModuleRunFromScratchAfterAcceptances) {
  // То же на обученной модели: подтверждённые черновики оставляют кэш модуля
  // отстающим на одну позицию, и без догона на следующем цикле вход модуля был
  // бы не тем.
  const ModelConfig config = spec_config();
  Model model(config, 92);
  const std::vector<int32_t> ids = pattern_ids(config.vocab_size);
  llm::train::overfit_batch(&model, ids, 4, 16, 250, 3e-3f);
  SpeculativeStats stats;
  check_drafts_against_scratch(
      &model, config, std::vector<int32_t>(ids.begin(), ids.begin() + 6), 30,
      &stats);
  LLM_CHECK_MSG(stats.accepted * 2 > stats.drafted,
                "подтверждений мало (" << stats.accepted << " из "
                                       << stats.drafted
                                       << "): ветвь догона не проходит");
}
