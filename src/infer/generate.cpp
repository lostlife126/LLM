#include "infer/generate.h"

#include <chrono>

#include "core/check.h"

namespace llm {
namespace infer {
namespace {

using Clock = std::chrono::steady_clock;
using autograd::Var;

std::vector<float> to_vector(const Tensor& logits) {
  const Tensor dense = logits.contiguous();
  const float* data = dense.data();
  return std::vector<float>(data, data + dense.numel());
}

}  // namespace

GenerateResult generate(nn::Model* model, const std::vector<int32_t>& prompt,
                        const GenerateConfig& config,
                        const TokenCallback& on_token, bool record_logits) {
  LLM_CHECK(model != nullptr);
  LLM_CHECK_MSG(!prompt.empty(), "затравка не может быть пустой");
  const int64_t context = model->config().max_seq_len;
  LLM_CHECK_MSG(static_cast<int64_t>(prompt.size()) < context,
                "затравка длиной " << prompt.size() << " не оставляет места в "
                                   << context);

  // Лента при генерации не нужна и только съедала бы память, удерживая все
  // промежуточные значения.
  autograd::NoGradGuard no_grad;

  GenerateResult result;
  std::vector<int32_t> tokens = prompt;
  Sampler sampler(config.sampler);
  const Clock::time_point start = Clock::now();

  nn::KvCache cache(model->config(), 1);
  nn::KvCache* cache_pointer = config.use_cache ? &cache : nullptr;

  // Затравка прогоняется одним куском: на ней кэш заполняется сразу за один
  // проход, а не по токену.
  autograd::Var logits = model->forward_last(
      tokens, 1, static_cast<int64_t>(tokens.size()), 0, cache_pointer);

  for (int64_t generated = 0; generated < config.max_tokens; ++generated) {
    std::vector<float> values = to_vector(logits.value());
    if (record_logits) {
      result.step_logits.push_back(values);
    }

    const int32_t token = sampler.sample(&values, tokens);
    tokens.push_back(token);
    result.tokens.push_back(token);
    if (on_token) {
      on_token(token);
    }

    if (config.stop_token >= 0 && token == config.stop_token) {
      result.stop_reason = StopReason::kStopToken;
      break;
    }
    if (static_cast<int64_t>(tokens.size()) >= context) {
      result.stop_reason = StopReason::kContextFull;
      break;
    }
    if (generated + 1 == config.max_tokens) {
      break;  // следующий прямой проход был бы холостым
    }

    if (config.use_cache) {
      // В кэше уже лежит всё до этого токена, поэтому в модель идёт он один.
      const std::vector<int32_t> step(1, token);
      logits = model->forward_last(step, 1, 1, cache.length(), cache_pointer);
    } else {
      logits = model->forward_last(
          tokens, 1, static_cast<int64_t>(tokens.size()), 0, nullptr);
    }
  }

  result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
  return result;
}

GenerateResult generate_speculative(nn::Model* model,
                                    const std::vector<int32_t>& prompt,
                                    const GenerateConfig& config,
                                    SpeculativeStats* stats,
                                    const TokenCallback& on_token) {
  LLM_CHECK(model != nullptr);
  const nn::ModelConfig& shape = model->config();
  LLM_CHECK_MSG(shape.mtp_depth >= 1,
                "у модели нет модулей MTP: черновиков взять неоткуда");
  LLM_CHECK_MSG(shape.full_attention_period == 0,
                "у модели есть линейные слои: их состояние не откатывается, и "
                "отвергнутый черновик нельзя забыть");
  LLM_CHECK_MSG(config.sampler.temperature == 0.0f,
                "спекулятивная генерация здесь только жадная (температура 0): "
                "для случайного выбора нужна проверка по распределению");
  LLM_CHECK_MSG(config.sampler.repetition_penalty == 1.0f,
                "штраф за повторы зависит от принятых токенов, и проверка двух "
                "логитов разом его не учла бы");
  LLM_CHECK_MSG(!prompt.empty(), "затравка не может быть пустой");
  const int64_t context = shape.max_seq_len;
  LLM_CHECK_MSG(static_cast<int64_t>(prompt.size()) < context,
                "затравка длиной " << prompt.size() << " не оставляет места в "
                                   << context);

  autograd::NoGradGuard no_grad;
  GenerateResult result;
  std::vector<int32_t> tokens = prompt;
  Sampler sampler(config.sampler);
  const Clock::time_point start = Clock::now();
  const int64_t d = shape.d_model;
  const int64_t vocab = shape.vocab_size;

  nn::KvCache cache(shape, 1);

  // Скрытые состояния основной модели по позициям — модуль MTP берёт их же. Они
  // нужны, пока модуль не дописал свой кэш до этой позиции.
  std::vector<float> hiddens;
  const auto remember = [&](const Tensor& rows, int64_t first, int64_t count) {
    const Tensor dense = rows.contiguous();
    hiddens.insert(hiddens.end(), dense.data() + first * d,
                   dense.data() + (first + count) * d);
  };
  const auto rows_of = [&](int64_t first, int64_t count) {
    return Tensor::from_values(
        Shape({1, count, d}),
        std::vector<float>(hiddens.begin() + first * d,
                           hiddens.begin() + (first + count) * d));
  };
  const auto logits_row = [&](const Tensor& logits, int64_t row) {
    const Tensor dense = logits.contiguous();
    return std::vector<float>(dense.data() + row * vocab,
                              dense.data() + (row + 1) * vocab);
  };

  // Затравка одним куском. Из её скрытых состояний сразу достраивается кэш
  // модуля: позиция j смотрит на токен j + 1, а он известен для всех j, кроме
  // последней.
  const int64_t prompt_length = static_cast<int64_t>(tokens.size());
  const Tensor prompt_hidden =
      model->hidden_states(tokens, 1, prompt_length, 0, &cache).value();
  remember(prompt_hidden, 0, prompt_length);
  std::vector<float> next_logits =
      logits_row(model->output_logits(Var::constant(prompt_hidden)).value(),
                 prompt_length - 1);
  if (prompt_length > 1) {
    const std::vector<int32_t> shifted(tokens.begin() + 1, tokens.end());
    model->mtp_hidden(1, Var::constant(rows_of(0, prompt_length - 1)), shifted,
                      1, prompt_length - 1, 0, &cache);
    cache.advance_module(1, prompt_length - 1);
  }

  // Принять токен: тот же порядок проверок остановки, что у generate.
  bool finished = false;
  int64_t generated = 0;
  const auto commit = [&](int32_t token) {
    tokens.push_back(token);
    result.tokens.push_back(token);
    ++generated;
    if (on_token) {
      on_token(token);
    }
    if (config.stop_token >= 0 && token == config.stop_token) {
      result.stop_reason = StopReason::kStopToken;
      finished = true;
    } else if (static_cast<int64_t>(tokens.size()) >= context) {
      result.stop_reason = StopReason::kContextFull;
      finished = true;
    } else if (generated >= config.max_tokens) {
      finished = true;
    }
  };

  while (!finished && generated < config.max_tokens) {
    std::vector<float> values = next_logits;
    const int32_t chosen = sampler.sample(&values, tokens);
    commit(chosen);
    if (finished) {
      break;
    }

    // Позиций в основном кэше — все принятые токены, кроме только что
    // выбранного.
    const int64_t processed = cache.length();
    // Для проверки нужно два места: токен и черновик. Без них — обычный шаг.
    const bool room = processed + 2 <= context;
    int32_t draft = -1;
    std::vector<float> draft_logits;
    if (room) {
      // Кэш модуля догоняет основную модель: позиции от его длины до последней
      // обработанной. Токен позиции j для него — токен j + 1, и он уже принят.
      const int64_t last = processed - 1;
      const int64_t behind = cache.module_length(1);
      if (behind < last) {
        const std::vector<int32_t> shifted(tokens.begin() + behind + 1,
                                           tokens.begin() + last + 1);
        model->mtp_hidden(1, Var::constant(rows_of(behind, last - behind)),
                          shifted, 1, last - behind, behind, &cache);
        cache.advance_module(1, last - behind);
      }
      // Позиция last: настоящее состояние и только что выбранный токен.
      const std::vector<int32_t> pending(1, chosen);
      const Var module = model->mtp_hidden(1, Var::constant(rows_of(last, 1)),
                                           pending, 1, 1, last, &cache);
      cache.advance_module(1, 1);
      std::vector<float> draft_values =
          logits_row(model->output_logits(module).value(), 0);
      draft_logits = draft_values;
      Sampler greedy(config.sampler);
      draft = greedy.sample(&draft_values, tokens);
    }

    std::vector<int32_t> step(1, chosen);
    if (draft >= 0) {
      step.push_back(draft);
    }
    const int64_t count = static_cast<int64_t>(step.size());
    const Tensor hidden =
        model->hidden_states(step, 1, count, processed, &cache).value();
    const Tensor logits = model->output_logits(Var::constant(hidden)).value();
    remember(hidden, 0, count);
    if (stats != nullptr) {
      ++stats->cycles;
    }

    if (draft < 0) {
      next_logits = logits_row(logits, 0);
      continue;
    }
    if (stats != nullptr) {
      ++stats->drafted;
      stats->draft_positions.push_back(static_cast<int64_t>(tokens.size()) - 1);
      stats->draft_tokens.push_back(draft);
      stats->draft_logits.push_back(draft_logits);
    }
    std::vector<float> after_chosen = logits_row(logits, 0);
    std::vector<float> check = after_chosen;
    const int32_t own = sampler.sample(&check, tokens);
    if (own == draft) {
      if (stats != nullptr) {
        ++stats->accepted;
      }
      commit(draft);
      next_logits = logits_row(logits, 1);
    } else {
      // Черновик не подтвердился: его запись в основном кэше забывается, а
      // скрытое состояние его позиции — тоже. Кэш модуля не трогаем: запись
      // позиции last сделана с настоящим токеном и верна.
      cache.truncate(processed + 1);
      hiddens.resize(static_cast<std::size_t>((processed + 1) * d));
      next_logits = after_chosen;
    }
  }

  result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
  return result;
}

}  // namespace infer
}  // namespace llm
