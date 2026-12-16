#include "nn/config.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>

#include "core/check.h"

namespace llm {
namespace nn {

void ModelConfig::validate() const {
  LLM_CHECK_GT(vocab_size, static_cast<int64_t>(0));
  LLM_CHECK_GT(d_model, static_cast<int64_t>(0));
  LLM_CHECK_GT(n_layers, static_cast<int64_t>(0));
  LLM_CHECK_GT(n_heads, static_cast<int64_t>(0));
  LLM_CHECK_GT(n_kv_heads, static_cast<int64_t>(0));
  LLM_CHECK_GT(max_seq_len, static_cast<int64_t>(0));
  LLM_CHECK_GT(ffn_hidden, static_cast<int64_t>(0));
  LLM_CHECK_MSG(dropout >= 0.0f && dropout < 1.0f,
                "вероятность дропаута " << dropout
                                        << " должна быть в [0, 1); единица "
                                           "занулила бы оба подслоя целиком");

  // Делимость нужна только там, где размерность головы выводится делением.
  // При заданной явно она ни на что не влияет: голов может быть столько, что
  // n_heads * head_dim не совпадёт с d_model вовсе, и это законно.
  LLM_CHECK_MSG(attention_head_dim >= 0,
                "размерность головы " << attention_head_dim << " отрицательна");
  if (attention_head_dim == 0) {
    LLM_CHECK_MSG(d_model % n_heads == 0,
                  "d_model "
                      << d_model << " не делится на число голов " << n_heads
                      << "; задайте attention_head_dim, если так и задумано");
  }
  LLM_CHECK_MSG(n_heads % n_kv_heads == 0,
                "голов запросов " << n_heads
                                  << " должно быть кратно числу голов ключей "
                                  << n_kv_heads);
  // RoPE поворачивает пары координат, поэтому размерность головы обязана быть
  // чётной. У MLA поворачивается не вся голова, а отдельная часть mla_rope_dim:
  // чётность требуется от неё, а сумма с частью без позиции может быть любой.
  if (!mla()) {
    LLM_CHECK_MSG(head_dim() % 2 == 0,
                  "размерность головы " << head_dim() << " должна быть чётной");
  }

  // MTP: глубина без веса потери и вес без глубины — два способа написать «MTP
  // включён» так, что он ничего не делает или ничего не учит.
  LLM_CHECK_MSG(mtp_depth >= 0, "глубина MTP " << mtp_depth << " отрицательна");
  LLM_CHECK_MSG(
      std::isfinite(mtp_loss_coef) && mtp_loss_coef >= 0.0f,
      "вес потери MTP " << mtp_loss_coef << " отрицателен или не конечен");
  if (mtp_depth == 0) {
    LLM_CHECK_MSG(mtp_loss_coef == 0.0f,
                  "задан вес потери MTP " << mtp_loss_coef
                                          << ", а модулей нет (mtp_depth = 0)");
  } else {
    LLM_CHECK_MSG(mtp_loss_coef > 0.0f,
                  "модулей MTP " << mtp_depth
                                 << ", а вес их потери нулевой: они ничему "
                                    "не учились бы");
    // Модуль k смотрит на k токенов вперёд, а целью берёт токен i + k + 1 из
    // окна: для самой короткой потери нужна хотя бы одна позиция.
    LLM_CHECK_MSG(max_seq_len >= mtp_depth + 2,
                  "окно " << max_seq_len << " слишком мало для глубины MTP "
                          << mtp_depth << ": нужно не меньше "
                          << mtp_depth + 2);
  }

  // Внимание со скрытым представлением. Проверяется в обе стороны, как и
  // разреженный FFN: поля без включения ни на что не влияют, а включение без
  // размерностей не посчитается.
  LLM_CHECK_MSG(mla_kv_rank >= 0 && mla_q_rank >= 0 && mla_nope_dim >= 0 &&
                    mla_rope_dim >= 0 && mla_value_dim >= 0,
                "размерность MLA отрицательна");
  if (!mla()) {
    LLM_CHECK_MSG(mla_q_rank == 0 && mla_nope_dim == 0 && mla_rope_dim == 0 &&
                      mla_value_dim == 0 && mla_score_multiplier == 1.0f,
                  "заданы размерности MLA, но скрытого представления нет "
                  "(mla_kv_rank = 0) — они ни на что не влияют");
    LLM_CHECK_MSG(dsa_topk == 0 && dsa_heads == 0 && dsa_head_dim == 0,
                  "задано разреженное внимание DSA, но скрытого "
                  "представления нет — индексатор работает только с MLA");
  } else {
    LLM_CHECK_MSG(mla_nope_dim > 0 && mla_rope_dim > 0 && mla_value_dim > 0,
                  "у MLA части запроса "
                      << mla_nope_dim << " + " << mla_rope_dim << " и значения "
                      << mla_value_dim << " должны быть положительны");
    LLM_CHECK_MSG(mla_rope_dim % 2 == 0,
                  "часть с позицией " << mla_rope_dim
                                      << " должна быть чётной: поворот идёт "
                                         "парами");
    LLM_CHECK_MSG(
        mla_score_multiplier > 0.0f && std::isfinite(mla_score_multiplier),
        "множитель масштаба MLA " << mla_score_multiplier
                                  << " не положителен или не конечен");
    LLM_CHECK_MSG(dsa_topk >= 0 && dsa_heads >= 0 && dsa_head_dim >= 0,
                  "размерность индексатора DSA отрицательна");
    if (dsa()) {
      LLM_CHECK_MSG(
          dsa_heads > 0 && dsa_head_dim > 0,
          "DSA включено (dsa_topk = " << dsa_topk << "), а голов индексатора "
                                      << dsa_heads << " или размерность головы "
                                      << dsa_head_dim << " не положительны");
      LLM_CHECK_MSG(mla_q_rank > 0,
                    "индексатор DSA берёт на вход сжатый запрос, а у MLA его "
                    "нет (mla_q_rank = 0)");
      LLM_CHECK_MSG(dsa_head_dim >= mla_rope_dim,
                    "голова индексатора " << dsa_head_dim
                                          << " уже части с позицией "
                                          << mla_rope_dim
                                          << ": поворот идёт по её первым "
                                             "каналам");
    } else {
      LLM_CHECK_MSG(dsa_heads == 0 && dsa_head_dim == 0,
                    "заданы размерности индексатора DSA, но dsa_topk = 0 — "
                    "они ни на что не влияют");
    }
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "MLA несёт позицию отдельной частью с поворотом, а способ "
                  "кодирования позиции другой");
    LLM_CHECK_MSG(n_kv_heads == n_heads,
                  "у MLA ключи и значения у каждой головы свои (из общего "
                  "скрытого представления), и меньшего числа голов ключей не "
                  "бывает: "
                      << n_kv_heads << " при " << n_heads);
    LLM_CHECK_MSG(attention_head_dim == 0,
                  "размерность головы у MLA задаётся частями, а не полем "
                  "attention_head_dim");
    LLM_CHECK_MSG(!qk_norm && !attention_output_gate && !attention_qkv_bias &&
                      !attention_out_bias && !attention_sinks &&
                      sliding_window == 0 && full_attention_period == 0 &&
                      rope_rotary_dim == 0 && attn_logit_softcap == 0.0f &&
                      rope_local_theta == 0.0f,
                  "MLA не сочетается с нормировкой запросов и ключей, "
                  "вентилем на выходе, свободными членами, стоками, окном, "
                  "линейными слоями, частичным поворотом, мягким пределом "
                  "внимания и локальным основанием: у DeepSeek их нет, и "
                  "молча считать их у нас значило бы выдумывать");
  }

  // Вещественные величины проверяются по той же причине, что и целые: ошибка в
  // них не падает, а даёт NaN где-то в середине прямого прохода, и искать его
  // придётся от конца к началу.
  //
  // Строго больше нуля именно у eps: нормировка делит на корень из суммы
  // квадратов плюс eps, и при нулевом eps строка из одних нулей даёт
  // бесконечность. У основания поворота — тоже: степень с нулевым или
  // отрицательным основанием не определена на дробных показателях, а они здесь
  // как раз дробные.
  LLM_CHECK_MSG(norm_eps > 0.0f, "eps нормировки "
                                     << norm_eps
                                     << " должен быть положительным: при нуле "
                                        "нулевая строка даёт бесконечность");
  LLM_CHECK_MSG(rope_theta > 0.0f, "основание поворота "
                                       << rope_theta
                                       << " должно быть положительным");

  // Период полного внимания.
  //
  // Единица отвергается не из придирчивости: (layer + 1) % 1 == 0 верно всегда,
  // то есть единица означала бы то же, что ноль. Два написания одного и того же
  // расходятся молча — например, в сравнении конфигураций.
  LLM_CHECK_MSG(full_attention_period != 1,
                "период полного внимания 1 означает то же, что 0 — все слои "
                "обычные; оставьте 0, чтобы это было написано однозначно");
  LLM_CHECK_MSG(full_attention_period >= 0, "период полного внимания "
                                                << full_attention_period
                                                << " отрицателен");
  // Вид линейных слоёв без самих линейных слоёв — поле, которое ничего не
  // значит, и два написания одной модели расходились бы в сравнении.
  LLM_CHECK_MSG(full_attention_period != 0 ||
                    (linear_kind == LinearKind::kDeltaRule && lru_width == 0),
                "вид линейных слоёв или ширина рекуррентности заданы, а "
                "линейных слоёв нет (период полного внимания 0)");
  LLM_CHECK_MSG(!embedding_multiplier_bf16 || scale_embeddings,
                "округление множителя эмбеддингов до bfloat16 задано, а "
                "множителя нет (scale_embeddings выключено)");
  validate_gemma3n();
  LLM_CHECK_MSG(global_head_dim >= 0 && global_kv_heads >= 0 &&
                    rope_global_fraction >= 0.0f &&
                    rope_global_fraction <= 1.0f,
                "особенности глобальных слоёв: размерность головы "
                    << global_head_dim << ", голов ключей " << global_kv_heads
                    << ", доля поворота " << rope_global_fraction);
  LLM_CHECK_MSG(
      !has_global_overrides() || (sliding_window > 0 && !mla()),
      "особенности глобальных слоёв (global_*, k = v, пропорциональный "
      "поворот) осмысленны только при скользящем окне у остальных "
      "слоёв");
  LLM_CHECK_MSG(
      global_head_dim == 0 || global_head_dim % 2 == 0,
      "размерность головы глобальных слоёв " << global_head_dim << " нечётна");
  LLM_CHECK_MSG(global_kv_heads == 0 || n_heads % global_kv_heads == 0,
                "голов запросов " << n_heads << " не делится на голов ключей "
                                  << global_kv_heads << " у глобальных слоёв");
  LLM_CHECK_MSG(!bidirectional_attention ||
                    (!mla() && !dca() && full_attention_period == 0 &&
                     !gemma3n() && mtp_depth == 0 && !attention_sinks),
                "двунаправленное внимание описано для обычного внимания: со "
                "скрытым представлением, двойным чанковым, линейными слоями, "
                "стоками, Gemma 3n и MTP его не проверяли");
  LLM_CHECK_MSG(cross_attention_width >= 0,
                "ширина памяти перекрёстного внимания отрицательна");
  LLM_CHECK_MSG(!cross_merged || cross_attention(),
                "слитое перекрёстное внимание задано без ширины памяти");
  LLM_CHECK_MSG(!cross_merged || (cross_attention_width == d_model && qk_norm &&
                                  !value_norm && !attention_output_gate &&
                                  attn_logit_softcap == 0.0f),
                "слитое перекрёстное внимание: ширина памяти равна d_model "
                "(общая проекция ключей), ключи памяти нормируются (qk_norm), "
                "без нормировки значений, вентиля и предела логитов внимания");
  LLM_CHECK_MSG(!bidirectional_extra_right || bidirectional_attention,
                "правая добавка окна задана без двунаправленного внимания");
  LLM_CHECK_MSG(eoi_token >= -1 && eoi_token < vocab_size,
                "номер токена eoi " << eoi_token << " вне словаря");
  LLM_CHECK_MSG(
      !cross_attention() ||
          (sandwich_norm && !mla() && !dca() && full_attention_period == 0 &&
           !gemma3n() && mtp_depth == 0 && !attention_sinks &&
           moe_experts == 0 && !mrope() && !bidirectional_attention),
      "перекрёстное внимание описано для декодера Gemma-стиля: "
      "сэндвич-нормировка, обычное причинное внимание и плотный FFN; "
      "со скрытым представлением, DCA, линейными слоями, стоками, "
      "Gemma 3n, MTP, экспертами и M-RoPE его не проверяли");
  LLM_CHECK_MSG(!ffn_bias || moe_experts == 0,
                "свободные члены FFN описаны для плотного FFN; у экспертов их "
                "не проверяли");
  if (full_attention_period != 0) {
    LLM_CHECK_MSG(full_attention_period <= n_layers,
                  "период полного внимания "
                      << full_attention_period << " больше числа слоёв "
                      << n_layers
                      << ": ни одного слоя обычного внимания не "
                         "осталось бы");
    // Размерности линейного внимания проверяются только там, где линейные
    // слои есть: иначе значения по умолчанию пришлось бы держать осмысленными
    // для любой модели, в том числе такой, где они ни на что не влияют.
    if (linear_kind == LinearKind::kRgLru) {
      // У RG-LRU головы ключей и значений не существуют: поля дельта-правила
      // должны быть нулевыми, иначе они молча ничего бы не значили.
      LLM_CHECK_MSG(linear_key_heads == 0 && linear_value_heads == 0 &&
                        linear_key_head_dim == 0 && linear_value_head_dim == 0,
                    "у RG-LRU нет голов ключей и значений: поля линейного "
                    "внимания дельта-правила должны быть нулевыми");
      LLM_CHECK_MSG(lru_width >= 0,
                    "ширина рекуррентности " << lru_width << " отрицательна");
      LLM_CHECK_MSG(rg_lru_width() % n_heads == 0,
                    "ширина рекуррентности "
                        << rg_lru_width() << " не делится на число блоков "
                        << n_heads << ": гейты блочно-диагональные");
      LLM_CHECK_MSG(!mla(), "RG-LRU не сочетается с MLA");
    } else {
      LLM_CHECK_MSG(lru_width == 0, "ширина рекуррентности задана ("
                                        << lru_width
                                        << "), а линейные слои не RG-LRU");
    }
    LLM_CHECK_MSG(linear_kind == LinearKind::kRgLru ||
                      (linear_k_heads() > 0 && linear_v_heads() > 0),
                  "голов линейного внимания: ключей "
                      << linear_k_heads() << ", значений " << linear_v_heads());
    LLM_CHECK_MSG(linear_kind == LinearKind::kRgLru ||
                      linear_v_heads() % linear_k_heads() == 0,
                  "голов значений " << linear_v_heads()
                                    << " должно быть кратно числу голов "
                                       "ключей "
                                    << linear_k_heads());
    LLM_CHECK_MSG(linear_kind == LinearKind::kRgLru ||
                      (linear_k_head_dim() > 0 && linear_v_head_dim() > 0),
                  "размерности голов линейного внимания: ключа "
                      << linear_k_head_dim() << ", значения "
                      << linear_v_head_dim());
    LLM_CHECK_MSG(linear_conv_kernel >= 1,
                  "окно свёртки " << linear_conv_kernel << " пусто");
  }

  LLM_CHECK_MSG(std::isfinite(dsa_loss_coef) && dsa_loss_coef >= 0.0f,
                "вес потери индексатора " << dsa_loss_coef
                                          << " отрицателен или не конечен");
  LLM_CHECK_MSG(dsa_loss_coef == 0.0f || dsa(), "задан вес потери индексатора "
                                                    << dsa_loss_coef
                                                    << ", а DSA не включено");

  // Двойное чанковое внимание. Проверяется в обе стороны; сочетания, которых у
  // Qwen2.5-1M не бывает и которые мы не проверяли, отвергаются.
  LLM_CHECK_MSG(
      dca_chunk_size >= 0 && dca_local_size >= 0,
      "размеры DCA отрицательны: " << dca_chunk_size << ", " << dca_local_size);
  if (dca()) {
    LLM_CHECK_MSG(dca_chunk_size > dca_local_size,
                  "чанк DCA " << dca_chunk_size << " не больше локального окна "
                              << dca_local_size
                              << ": длина чанка L = чанк - окно должна быть "
                                 "положительной");
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "DCA переписывает номера позиций поворота, а способ "
                  "кодирования позиции другой");
    LLM_CHECK_MSG(!mla() && full_attention_period == 0 && sliding_window == 0 &&
                      !attention_sinks && attn_logit_softcap == 0.0f &&
                      rope_local_theta == 0.0f && mtp_depth == 0,
                  "DCA проверено только на обычном полном внимании: без MLA, "
                  "линейных слоёв, скользящего окна, стоков, мягкого предела "
                  "оценок, своего основания поворота и модулей MTP");
  } else {
    LLM_CHECK_MSG(dca_local_size == 0, "задано локальное окно DCA "
                                           << dca_local_size
                                           << ", но размер чанка нулевой "
                                              "— оно ни на что не влияет");
  }

  // M-RoPE: три куска пар координат.
  LLM_CHECK_MSG(mrope_time >= 0 && mrope_height >= 0 && mrope_width >= 0,
                "куски M-RoPE отрицательны: " << mrope_time << ", "
                                              << mrope_height << ", "
                                              << mrope_width);
  if (mrope()) {
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "M-RoPE — вариант поворота, а способ кодирования позиции "
                  "другой");
    LLM_CHECK_MSG(mrope_time + mrope_height + mrope_width == head_dim() / 2,
                  "куски M-RoPE " << mrope_time << "+" << mrope_height << "+"
                                  << mrope_width << " дают не "
                                  << head_dim() / 2 << " пар координат головы");
    LLM_CHECK_MSG(rope_rotary_dim == 0 || rope_rotary_dim == head_dim(),
                  "M-RoPE у Qwen-VL вращает всю голову; частичный поворот не "
                  "проверялся");
    LLM_CHECK_MSG(
        !mla() && !dca() && rope_local_theta == 0.0f && mtp_depth == 0,
        "M-RoPE проверено только на обычном внимании: без MLA, DCA, "
        "своего основания поворота и модулей MTP");
  } else {
    LLM_CHECK_MSG(!mrope_interleaved,
                  "задана перемежающаяся раскладка M-RoPE, но кусков нет");
  }

  // Скользящее окно. Два написания одного и того же — окно без скользящих
  // слоёв и слои без окна — расходятся молча, поэтому отвергаются оба.
  LLM_CHECK_MSG(sliding_window >= 0,
                "окно внимания " << sliding_window << " отрицательно");
  LLM_CHECK_MSG(sliding_window_period >= 0, "период полного внимания при окне "
                                                << sliding_window_period
                                                << " отрицателен");
  LLM_CHECK_MSG(full_attention_layers >= 0, "слоёв полного внимания "
                                                << full_attention_layers
                                                << " отрицательно");
  if (sliding_window == 0) {
    LLM_CHECK_MSG(full_attention_layers == 0 && sliding_window_period == 0,
                  "задана схема слоёв окна, но окна нет — "
                  "числа ни на что не влияют");
  } else if (sliding_window_period != 0) {
    // Схемы две, и они исключают друг друга: число первых полных слоёв при
    // периоде ни на что не влияет, а два написания одного и того же
    // расходятся молча.
    LLM_CHECK_MSG(full_attention_layers == 0,
                  "заданы обе схемы окна сразу: период "
                      << sliding_window_period << " и первых полных слоёв "
                      << full_attention_layers
                      << ". Это разные схемы, и какая из них действует, по "
                         "записи было бы не видно");
    LLM_CHECK_MSG(sliding_window_period >= 2,
                  "период полного внимания при окне "
                      << sliding_window_period
                      << ": единица означала бы, что полны ВСЕ слои, то есть "
                         "окна нет вовсе, а это пишется нулём окна");
    LLM_CHECK_MSG(sliding_window_period <= n_layers,
                  "период полного внимания при окне "
                      << sliding_window_period << " больше числа слоёв "
                      << n_layers << ": ни одного полного слоя не осталось бы");
  } else {
    LLM_CHECK_MSG(full_attention_layers < n_layers,
                  "первых слоёв полного внимания " << full_attention_layers
                                                   << " при " << n_layers
                                                   << " слоях: ни одного "
                                                      "скользящего не "
                                                      "осталось, и это то же, "
                                                      "что отсутствие окна");
  }

  // Разреженный FFN. Проверяется в обе стороны: число без слоёв и слои без
  // числа — два способа написать одно и то же, и расходятся они молча.
  LLM_CHECK_MSG(moe_experts >= 0,
                "экспертов " << moe_experts << " отрицательное число");
  LLM_CHECK_MSG(moe_period >= 0,
                "период разреженных слоёв " << moe_period << " отрицателен");
  if (moe_experts == 0) {
    LLM_CHECK_MSG(moe_period == 0,
                  "задан период разреженных слоёв "
                      << moe_period
                      << ", но экспертов нет — период ни на что не влияет");
    LLM_CHECK_MSG(moe_experts_per_token == 0 && moe_hidden == 0 &&
                      moe_shared_hidden == 0 && !moe_normalize_weights &&
                      moe_balance_coef == 0.0f && moe_first_dense == 0 &&
                      !moe_sigmoid_router && moe_groups == 0 &&
                      moe_top_groups == 0 && !moe_group_score_max &&
                      moe_routed_scale == 1.0f && moe_bias_rate == 0.0f &&
                      moe_shared_gate && !moe_gemma4,
                  "заданы размеры или развилки разреженного FFN, но экспертов "
                  "нет — они ни на что не влияют");
  } else {
    LLM_CHECK_MSG(moe_period >= 1,
                  "экспертов " << moe_experts
                               << ", но период разреженных слоёв нулевой: ни "
                                  "одного разреженного слоя не вышло бы");
    LLM_CHECK_MSG(moe_period <= n_layers,
                  "период разреженных слоёв "
                      << moe_period << " больше числа слоёв " << n_layers
                      << ": ни одного разреженного слоя не осталось бы");
    LLM_CHECK_MSG(moe_experts_per_token >= 1, "экспертов на токен "
                                                  << moe_experts_per_token
                                                  << ": ни одного не выбрано");
    LLM_CHECK_MSG(moe_experts_per_token <= moe_experts,
                  "экспертов на токен " << moe_experts_per_token
                                        << " больше, чем экспертов всего "
                                        << moe_experts);
    LLM_CHECK_MSG(moe_hidden > 0, "ширина эксперта " << moe_hidden << " пуста");
    LLM_CHECK_MSG(moe_shared_hidden >= 0, "ширина общего эксперта "
                                              << moe_shared_hidden
                                              << " отрицательна");
    LLM_CHECK_MSG(moe_balance_coef >= 0.0f,
                  "коэффициент балансировки "
                      << moe_balance_coef
                      << " отрицателен: штраф стал бы поощрением");
    LLM_CHECK_MSG(std::isfinite(moe_balance_coef),
                  "коэффициент балансировки не конечен: " << moe_balance_coef);

    // Плотные первые слои: хотя бы один слой обязан остаться разреженным, иначе
    // эксперты заведены, а ни в один слой не попали (тот же довод, что у
    // периода).
    LLM_CHECK_MSG(moe_first_dense >= 0 && moe_first_dense < n_layers,
                  "плотных первых слоёв " << moe_first_dense << " при "
                                          << n_layers << " слоях");
    bool any_sparse = false;
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      any_sparse = any_sparse || layer_is_sparse(layer);
    }
    LLM_CHECK_MSG(any_sparse, "при плотных первых слоях "
                                  << moe_first_dense << " и периоде "
                                  << moe_period
                                  << " ни один слой не остаётся "
                                     "разреженным");

    // Сигмоидный роутер и всё, что к нему привязано: группы, сдвиг. Без
    // сигмоидного роутера эти поля ничего бы не значили, и молча их
    // принять значило бы принять модель, которая считает не то.
    LLM_CHECK_MSG(
        moe_groups >= 0 && moe_top_groups >= 0,
        "числа групп отрицательны: " << moe_groups << ", " << moe_top_groups);
    LLM_CHECK_MSG(moe_sigmoid_router || moe_bias_rate == 0.0f,
                  "скорость сдвига задана, а роутера на сигмоидах нет — сдвиг "
                  "есть только у него");
    LLM_CHECK_MSG(moe_groups > 0 || !moe_group_score_max,
                  "оценка группы по максимуму задана, а групп нет — она ни на "
                  "что не влияет");
    if (moe_groups == 0) {
      LLM_CHECK_MSG(moe_top_groups == 0, "задано число выбираемых групп "
                                             << moe_top_groups
                                             << " при нуле групп");
    } else {
      LLM_CHECK_MSG(moe_experts % moe_groups == 0,
                    "экспертов " << moe_experts << " не делится на число групп "
                                 << moe_groups);
      const int64_t group_size = moe_experts / moe_groups;
      // Оценка группы — сумма двух лучших оценок в ней: в группе из одного
      // эксперта второй взять неоткуда. По максимуму второй не нужен.
      LLM_CHECK_MSG(moe_group_score_max || group_size >= 2,
                    "в группе " << group_size
                                << " эксперт: оценка группы — сумма "
                                   "двух лучших, и второго нет");
      LLM_CHECK_MSG(moe_top_groups >= 1 && moe_top_groups <= moe_groups,
                    "выбираемых групп " << moe_top_groups << " при "
                                        << moe_groups << " группах");
      LLM_CHECK_MSG(moe_top_groups * group_size >= moe_experts_per_token,
                    "в выбранных группах " << moe_top_groups * group_size
                                           << " экспертов, а выбрать нужно "
                                           << moe_experts_per_token);
    }
    LLM_CHECK_MSG(moe_routed_scale > 0.0f && std::isfinite(moe_routed_scale),
                  "множитель весов экспертов " << moe_routed_scale
                                               << " не положителен или не "
                                                  "конечен");
    LLM_CHECK_MSG(moe_bias_rate >= 0.0f && std::isfinite(moe_bias_rate),
                  "скорость сдвига роутера " << moe_bias_rate
                                             << " отрицательна или не конечна");
    LLM_CHECK_MSG(
        !moe_gemma4 ||
            (moe_normalize_weights && !moe_sigmoid_router && moe_groups == 0 &&
             moe_routed_scale == 1.0f && moe_shared_hidden == 0 &&
             moe_period == 1 && moe_first_dense == 0),
        "разреженный слой Gemma 4: softmax-роутер с нормировкой "
        "весов, без групп, множителя, общего эксперта и плотных "
        "первых слоёв, эксперты в каждом слое");
    LLM_CHECK_MSG(moe_shared_gate || moe_shared_hidden > 0,
                  "у общего эксперта нет вентиля, но и самого общего эксперта "
                  "нет — признак ни на что не влияет");
  }

  // Сэндвич и пост-нормировка — два разных расположения, и вместе они не
  // встречаются ни у кого: пост-нормировка нормирует СУММУ, сэндвич —
  // выход подслоя до сложения. Разбор у поля.
  LLM_CHECK_MSG(!(sandwich_norm && post_norm),
                "заданы сразу сэндвич-нормировка и пост-нормировка: это два "
                "разных расположения, и что должно получиться из их "
                "сочетания, не описано ни у кого");

  // Нулевой центр осмыслен только у RMSNorm: у LayerNorm свободный член есть
  // и так, и признак там не делал бы ничего — то есть молча ничего.
  LLM_CHECK_MSG(!zero_centered_norm || norm == NormKind::kRmsNorm,
                "нулевой центр веса нормировки задан при LayerNorm, где он ни "
                "на что не влияет");

  // Растяжение позиций. Проверяется в обе стороны: число без приёма ни на что
  // не влияет, приём без своих чисел не посчитается.
  if (rope_scaling == ops::RopeScaling::kNone) {
    LLM_CHECK_MSG(
        rope_scaling_factor == 0.0f && rope_original_max_position == 0 &&
            rope_beta_fast == 0.0f && rope_beta_slow == 0.0f &&
            rope_attention_factor == 0.0f && rope_low_freq_factor == 0.0f &&
            rope_high_freq_factor == 0.0f && rope_divisors.empty(),
        "заданы числа растяжения позиций, но приём не выбран — они "
        "ни на что не влияют");
  } else if (rope_scaling == ops::RopeScaling::kFactors) {
    LLM_CHECK_MSG(position == PositionKind::kRope && !mla(),
                  "таблица делителей частоты относится к обычному повороту: "
                  "при MLA частоты считаются по части с позицией");
    LLM_CHECK_MSG(
        rope_scaling_factor == 0.0f && rope_original_max_position == 0 &&
            rope_beta_fast == 0.0f && rope_beta_slow == 0.0f &&
            rope_attention_factor == 0.0f && rope_low_freq_factor == 0.0f &&
            rope_high_freq_factor == 0.0f,
        "у таблицы делителей нет параметров приёма: числа "
        "растяжения заданы рядом с ней и ни на что не влияют");
    LLM_CHECK_MSG(
        static_cast<int64_t>(rope_divisors.size()) == rotary_width() / 2,
        "делителей частоты " << rope_divisors.size() << ", а пар координат "
                             << rotary_width() / 2);
    for (std::size_t i = 0; i < rope_divisors.size(); ++i) {
      LLM_CHECK_MSG(
          std::isfinite(rope_divisors[i]) && rope_divisors[i] > 0.0,
          "делитель частоты пары " << i << " равен " << rope_divisors[i]);
    }
  } else {
    LLM_CHECK_MSG(rope_divisors.empty(),
                  "заданы делители частоты, но приём — не таблица делителей");
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "растяжение позиций задано, но поворот не выбран способом "
                  "кодирования позиции — растягивать нечего");
    LLM_CHECK_MSG(rope_scaling_factor > 0.0f,
                  "множитель растяжения " << rope_scaling_factor
                                          << " должен быть положительным");
    LLM_CHECK_MSG(std::isfinite(rope_scaling_factor),
                  "множитель растяжения не конечен");
    // Линейному приёму обученное окно не нужно вовсе: он делит все частоты
    // поровну. Числа YaRN и llama3 ему тоже не нужны.
    if (rope_scaling == ops::RopeScaling::kLinear) {
      LLM_CHECK_MSG(
          rope_original_max_position == 0 && rope_beta_fast == 0.0f &&
              rope_beta_slow == 0.0f && rope_attention_factor == 0.0f &&
              rope_low_freq_factor == 0.0f && rope_high_freq_factor == 0.0f,
          "линейному растяжению нужен только множитель, а заданы "
          "ещё числа — они ни на что не влияют");
    } else {
      LLM_CHECK_MSG(rope_original_max_position > 0,
                    "обученное окно " << rope_original_max_position
                                      << " должно быть положительным: от него "
                                         "зависит вся лестница частот");
    }
    if (rope_scaling == ops::RopeScaling::kYarn) {
      LLM_CHECK_MSG(rope_beta_fast >= 0.0f && rope_beta_slow >= 0.0f &&
                        rope_attention_factor >= 0.0f,
                    "числа YaRN отрицательны");
      LLM_CHECK_MSG(
          rope_low_freq_factor == 0.0f && rope_high_freq_factor == 0.0f,
          "у YaRN нет границ low_freq_factor и high_freq_factor — "
          "это числа llama3, и здесь они ни на что не влияют");
    }
    if (rope_scaling == ops::RopeScaling::kLlama3) {
      LLM_CHECK_MSG(rope_low_freq_factor > 0.0f && rope_high_freq_factor > 0.0f,
                    "границы llama3 " << rope_low_freq_factor << " и "
                                      << rope_high_freq_factor
                                      << " должны быть положительными");
      LLM_CHECK_MSG(rope_low_freq_factor != rope_high_freq_factor,
                    "границы llama3 совпадают: переход между ними делил бы на "
                    "нуль");
      LLM_CHECK_MSG(rope_beta_fast == 0.0f && rope_beta_slow == 0.0f &&
                        rope_attention_factor == 0.0f,
                    "у llama3 нет ни границ в оборотах, ни множителя — это "
                    "числа YaRN, и здесь они ни на что не влияют");
    }
  }

  // Частичный поворот проверяется здесь, а не в ядре: ядру видна только форма
  // тензора, и оно не знает, что поворот вообще выбран развилкой позиций.
  if (rope_rotary_dim != 0) {
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "задано " << rope_rotary_dim
                            << " поворачиваемых координат, но поворот не "
                               "выбран способом кодирования позиции — число "
                               "ни на что не повлияло бы");
    LLM_CHECK_MSG(rope_rotary_dim > 0 && rope_rotary_dim <= head_dim(),
                  "поворачиваемых координат " << rope_rotary_dim
                                              << " при размерности головы "
                                              << head_dim());
    LLM_CHECK_MSG(rope_rotary_dim % 2 == 0, "поворачиваемых координат "
                                                << rope_rotary_dim
                                                << " должно быть чётное число: "
                                                   "поворот идёт парами");
  }
  // Ноль допустим: это вырожденная, но осмысленная инициализация нулями.
  LLM_CHECK_MSG(init_std >= 0.0f,
                "разброс инициализации " << init_std << " отрицателен");
  LLM_CHECK_MSG(z_loss_coef >= 0.0f, "коэффициент z-loss "
                                         << z_loss_coef
                                         << " отрицателен: штраф стал бы "
                                            "поощрением");

  // Конечность проверяется отдельно, потому что сравнения выше её не
  // проверяют. NaN они ловят — с ним ложно любое сравнение, — а вот плюс
  // бесконечность проходит их все: она и больше нуля, и не меньше нуля.
  //
  // Прийти она может. Разбор JSON теперь отвергает литералы, не помещающиеся
  // в double, и разбор аргументов отвергает «inf» — но чекпоинт читает числа
  // сырыми байтами, и достаточно испорченного файла. Дальше это не падает:
  // при бесконечном rope_theta все частоты, кроме нулевой пары, обращаются в
  // нуль, то есть поворот позиций тихо выключается; при бесконечном norm_eps
  // нормировка делит на бесконечность и отдаёт нули. Ни то, ни другое не
  // выдаёт себя ничем, кроме результата.
  LLM_CHECK_MSG(std::isfinite(norm_eps),
                "eps нормировки не конечен: " << norm_eps);
  LLM_CHECK_MSG(std::isfinite(rope_theta),
                "основание поворота не конечно: " << rope_theta);
  LLM_CHECK_MSG(std::isfinite(init_std),
                "разброс инициализации не конечен: " << init_std);
  LLM_CHECK_MSG(std::isfinite(z_loss_coef),
                "коэффициент z-loss не конечен: " << z_loss_coef);
  // Пределы логитов: ноль выключает, отрицательный бессмыслен — тангенс
  // нечётен, и cap * tanh(x / cap) при отрицательном cap даёт то же, что при
  // положительном, то есть знак молча ничего не менял бы. Бесконечность тоже
  // отвергается: cap * tanh(x / cap) при бесконечном cap даёт 0 * inf, то
  // есть NaN на всех логитах сразу.
  LLM_CHECK_MSG(attn_logit_softcap >= 0.0f, "предел логитов внимания "
                                                << attn_logit_softcap
                                                << " отрицателен");
  LLM_CHECK_MSG(final_logit_softcap >= 0.0f, "предел выходных логитов "
                                                 << final_logit_softcap
                                                 << " отрицателен");
  // Масштаб внимания и локальное основание: ноль выключает, отрицательное и
  // бесконечное бессмысленны. Нуль в знаменателе не страшен — он означает
  // «по умолчанию», — а вот отрицательный дал бы корень из отрицательного,
  // то есть NaN во всех оценках.
  LLM_CHECK_MSG(
      query_pre_attn_scalar >= 0.0f && std::isfinite(query_pre_attn_scalar),
      "query_pre_attn_scalar " << query_pre_attn_scalar
                               << " отрицателен или не конечен");
  LLM_CHECK_MSG(rope_local_theta >= 0.0f && std::isfinite(rope_local_theta),
                "локальное основание поворота "
                    << rope_local_theta << " отрицательно или не конечно");
  // Локальное основание относится к слоям с окном; без окна оно не относилось
  // бы ни к одному слою и молча ничего не значило бы.
  LLM_CHECK_MSG(rope_local_theta == 0.0f || sliding_window > 0,
                "задано локальное основание поворота, а скользящего окна нет: "
                "применять его не к чему");
  LLM_CHECK_MSG(std::isfinite(attn_logit_softcap),
                "предел логитов внимания не конечен: " << attn_logit_softcap);
  LLM_CHECK_MSG(std::isfinite(final_logit_softcap),
                "предел выходных логитов не конечен: " << final_logit_softcap);
  // Дропаут ограничен сверху единицей, то есть бесконечность отсечена
  // проверкой выше. Названа здесь для полноты списка вещественных полей.
}

float ModelConfig::attention_scale() const {
  // Выражение то же, что стояло в слое внимания: при умолчании результат
  // совпадает с прежним до бита.
  const float denominator = query_pre_attn_scalar > 0.0f
                                ? query_pre_attn_scalar
                                : static_cast<float>(head_dim());
  const float scale = 1.0f / std::sqrt(denominator);
  // Поправка YaRN у MLA. Единица умножением не меняет ничего, и всё же
  // условие стоит: прежние модели обязаны считать ровно то, что считали.
  return mla_score_multiplier != 1.0f ? scale * mla_score_multiplier : scale;
}

int64_t ModelConfig::kv_source_layer(int64_t layer) const {
  LLM_CHECK_MSG(layer_shares_kv(layer),
                "слой " << layer << " не берёт чужих ключей и значений");
  const bool windowed = layer_window(layer) != 0;
  for (int64_t source = n_layers - kv_shared_layers - 1; source >= 0;
       --source) {
    if ((layer_window(source) != 0) == windowed) {
      return source;
    }
  }
  LLM_CHECK_MSG(false, "для слоя " << layer
                                   << " нет слоя с тем же видом внимания до "
                                      "границы общего KV");
  return -1;
}

ModelConfig ModelConfig::for_layer(int64_t layer) const {
  ModelConfig out = *this;
  if (!layer_is_global(layer) || !has_global_overrides()) {
    out.attention_k_eq_v = false;
    return out;
  }
  if (global_head_dim != 0) {
    out.attention_head_dim = global_head_dim;
  }
  if (global_kv_heads != 0) {
    out.n_kv_heads = global_kv_heads;
  }
  if (rope_global_fraction > 0.0f) {
    // int(доля * head_dim // 2) пар вращаются (_compute_proportional_rope_
    // parameters), то есть первые 2 * пар координат нашей раскладки.
    const int64_t angles =
        static_cast<int64_t>(static_cast<double>(rope_global_fraction) *
                             static_cast<double>(out.head_dim()) / 2.0);
    out.rope_rotary_dim = 2 * angles;
  }
  return out;
}

void ModelConfig::validate_gemma3n() const {
  if (ple_residual || layer_scalar) {
    // Gemma 4 без AltUp. Вход по слою у неё необязателен (у старших выпусков
    // hidden_size_per_layer_input равен нулю), множитель выхода слоя — всегда.
    LLM_CHECK_MSG(altup_inputs == 0 && !altup_correct_scale && laurel_rank == 0,
                  "Gemma 4 не сочетается с AltUp и LAuReL");
    if (ple_residual) {
      LLM_CHECK_MSG(per_layer_dim > 0 && per_layer_vocab > 0,
                    "Gemma 4: размерность входа по слою и словарь его таблицы "
                    "обязаны быть положительны, получено "
                        << per_layer_dim << ", " << per_layer_vocab);
    } else {
      LLM_CHECK_MSG(per_layer_dim == 0 && per_layer_vocab == 0,
                    "размерности входа по слою заданы без ple_residual");
    }
    LLM_CHECK_MSG(
        sandwich_norm && qk_norm && value_norm && !zero_centered_norm &&
            scale_embeddings && position == PositionKind::kRope &&
            ffn == FfnKind::kGeGlu && norm == NormKind::kRmsNorm && !post_norm,
        "Gemma 4: сэндвич-нормировка, нормировки запроса, ключа и "
        "значения, обычный вес, множитель входа, поворот и GeGLU — "
        "набор развилок класса");
    LLM_CHECK_MSG(
        !mla() && !dca() && !mrope() && !dsa() && mtp_depth == 0 &&
            (moe_experts > 0) == moe_gemma4 && full_attention_period == 0 &&
            !attention_output_gate && !attention_sinks && !ffn_bias &&
            !attention_out_bias && !attention_qkv_bias && !gemma3n() &&
            rope_scaling == ops::RopeScaling::kNone && !cross_attention(),
        "Gemma 4 (плотная) не сочетается с MLA, DCA, M-RoPE, DSA, "
        "MTP, экспертами, линейными слоями, вентилем, стоками, "
        "свободными членами, AltUp и перекрёстным вниманием");
    // "all" делает двунаправленным весь вход, "vision" — только блоки
    // изображения: это два разных режима, вместе они не бывают.
    LLM_CHECK_MSG(!(bidirectional_attention && vision_blocks_windowed),
                  "Gemma 4: use_bidirectional_attention — либо \"all\", "
                  "либо \"vision\"");
    LLM_CHECK_MSG(!vision_blocks_windowed || sliding_window > 0,
                  "блоки изображения только на слоях с окном осмысленны лишь "
                  "при скользящем окне");
    LLM_CHECK_MSG(kv_shared_layers >= 0 && kv_shared_layers < n_layers,
                  "слоёв с общим KV " << kv_shared_layers << " при " << n_layers
                                      << " слоях");
    LLM_CHECK_MSG(
        ffn_hidden_layers.empty() ||
            static_cast<int64_t>(ffn_hidden_layers.size()) == n_layers,
        "ширин FFN по слоям " << ffn_hidden_layers.size() << " при " << n_layers
                              << " слоях");
    return;
  }
  LLM_CHECK_MSG(!moe_gemma4 && !vision_blocks_windowed,
                "поля Gemma 4 заданы вне слоя Gemma 4");
  if (altup_inputs == 0) {
    // Без AltUp ни одно из полей Gemma 3n не имеет смысла, и ненулевое было
    // бы полем, которое молча ничего не значит.
    LLM_CHECK_MSG(!altup_correct_scale && laurel_rank == 0 &&
                      per_layer_dim == 0 && per_layer_vocab == 0 &&
                      kv_shared_layers == 0 && !value_norm &&
                      ffn_hidden_layers.empty() && activation_sparsity.empty(),
                  "заданы поля Gemma 3n при altup_inputs = 0");
    return;
  }
  LLM_CHECK_MSG(altup_inputs >= 2,
                "потоков AltUp " << altup_inputs << ": нужно хотя бы два");
  LLM_CHECK_MSG(laurel_rank > 0 && per_layer_dim > 0 && per_layer_vocab > 0,
                "Gemma 3n: ранг LAuReL, размерность входа по слоям и словарь "
                "таблицы по слоям обязаны быть положительны, получено "
                    << laurel_rank << ", " << per_layer_dim << ", "
                    << per_layer_vocab);
  LLM_CHECK_MSG(sandwich_norm && qk_norm && value_norm && !zero_centered_norm &&
                    scale_embeddings && position == PositionKind::kRope &&
                    ffn == FfnKind::kGeGlu && norm == NormKind::kRmsNorm &&
                    !post_norm,
                "Gemma 3n: сэндвич-нормировка, нормировки запроса, ключа и "
                "значения, обычный (не нулевого центра) вес, множитель входа, "
                "поворот и GeGLU — набор развилок класса");
  LLM_CHECK_MSG(!mla() && !dca() && !mrope() && !dsa() && mtp_depth == 0 &&
                    moe_experts == 0 && full_attention_period == 0 &&
                    !attention_output_gate && !attention_sinks && !ffn_bias &&
                    !attention_out_bias && !attention_qkv_bias &&
                    attn_logit_softcap == 0.0f &&
                    rope_scaling == ops::RopeScaling::kNone,
                "Gemma 3n не сочетается с MLA, DCA, M-RoPE, DSA, MTP, "
                "экспертами, линейными слоями, вентилем и стоками внимания, "
                "свободными членами и пределом оценок: у неё их нет");
  LLM_CHECK_MSG(kv_shared_layers >= 0 && kv_shared_layers < n_layers,
                "слоёв с общим KV " << kv_shared_layers << " при " << n_layers
                                    << " слоях");
  LLM_CHECK_MSG(ffn_hidden_layers.empty() ||
                    static_cast<int64_t>(ffn_hidden_layers.size()) == n_layers,
                "ширин FFN по слоям " << ffn_hidden_layers.size() << " при "
                                      << n_layers << " слоях");
  for (std::size_t i = 0; i < ffn_hidden_layers.size(); ++i) {
    LLM_CHECK_MSG(ffn_hidden_layers[i] > 0,
                  "ширина FFN слоя " << i << " равна " << ffn_hidden_layers[i]);
  }
  LLM_CHECK_MSG(
      activation_sparsity.empty() ||
          static_cast<int64_t>(activation_sparsity.size()) == n_layers,
      "долей разреженности по слоям " << activation_sparsity.size() << " при "
                                      << n_layers << " слоях");
  for (std::size_t i = 0; i < activation_sparsity.size(); ++i) {
    LLM_CHECK_MSG(
        activation_sparsity[i] >= 0.0f && activation_sparsity[i] < 1.0f,
        "доля разреженности слоя " << i << " равна " << activation_sparsity[i]
                                   << ", а нужна из [0, 1)");
  }
  for (int64_t layer = 0; layer < n_layers; ++layer) {
    if (layer_shares_kv(layer)) {
      kv_source_layer(layer);  // проверка наличия источника
    }
  }
}

namespace {

// float -> bfloat16 -> float, округление к ближайшему чётному. bfloat16 — это
// старшие 16 бит float, поэтому округление — сложение с поправкой и обрезка.
float round_to_bfloat16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  bits = (bits + rounding) & 0xFFFF0000u;
  std::memcpy(&value, &bits, sizeof(bits));
  return value;
}

}  // namespace

float ModelConfig::embedding_multiplier() const {
  // Корень берётся от double и один раз округляется до float: так Python у них
  // считает hidden_size ** 0.5, и sqrt по стандарту IEEE точно округлён на
  // любой машине, то есть множитель не зависит от платформы.
  if (!scale_embeddings) {
    return 1.0f;
  }
  const float root =
      static_cast<float>(std::sqrt(static_cast<double>(d_model)));
  return embedding_multiplier_bf16 ? round_to_bfloat16(root) : root;
}

int64_t ModelConfig::ffn_hidden_matching(FfnKind other) const {
  // Хотим, чтобы d * target * h_new совпало с d * current * h_current: иначе
  // сравнивались бы не устройства FFN, а размеры моделей.
  //
  // Округления здесь нет намеренно. Выравнивание ширины ничего не даёт — наш
  // GEMM одинаково работает с любыми размерами, — а вот округление до
  // кратного 32 легко съедает всю точность подгонки: 36 превратилось бы в 64,
  // то есть модель выросла бы в полтора раза, и сравнение перестало бы быть
  // сравнением устройств.
  const int64_t current = ffn_matrix_count();
  const int64_t target = other == FfnKind::kGeluMlp ? 2 : 3;
  // Деление с округлением к ближайшему: точное совпадение получается, когда
  // ширина делится нацело, что верно для всех пресетов проекта.
  return (ffn_hidden * current + target / 2) / target;
}

int64_t ModelConfig::parameter_count() const {
  int64_t total = vocab_size * d_model;  // таблица эмбеддингов
  if (!tie_embeddings) {
    total += vocab_size * d_model;  // отдельная выходная проекция
  }
  if (position == PositionKind::kLearned) {
    total += max_seq_len * d_model;  // таблица позиций
  }
  if (eoi_token >= 0) {
    total += d_model;  // eoi_embedding
  }

  const int64_t latent_attention =
      mla() ? (mla_q_rank > 0
                   // q_a_proj, вес q_a_layernorm и q_b_proj
                   ? d_model * mla_q_rank + mla_q_rank +
                         mla_q_rank * n_heads * head_dim()
                   : d_model * n_heads *
                         head_dim())  // q_proj
                                      // kv_a_proj_with_mqa, вес kv_a_layernorm
                                      // и kv_b_proj
                  + d_model * (mla_kv_rank + mla_rope_dim) + mla_kv_rank +
                  mla_kv_rank * n_heads * (mla_nope_dim + mla_value_dim) +
                  mla_output_dim() * d_model  // o_proj
                  // Индексатор DSA: wq_b, wk, вес и сдвиг k_norm, weights_proj.
                  + (dsa() ? mla_q_rank * dsa_heads * dsa_head_dim +
                                 d_model * dsa_head_dim + 2 * dsa_head_dim +
                                 d_model * dsa_heads
                           : 0)
            : 0;
  // Веса внимания одного слоя по ЕГО конфигурации (у глобальных слоёв Gemma 4
  // другая размерность головы и, возможно, нет проекции значений).
  const auto attention_of = [&](const ModelConfig& c) {
    return mla() ? latent_attention
                 : d_model * c.query_width()  // Q, при вентиле двойная
                       + d_model * c.kv_dim()                             // K
                       + (c.attention_k_eq_v ? 0 : d_model * c.kv_dim())  // V
                       + c.attention_dim() * d_model                      // O
                       // Свободные члены — у первых трёх, а у выходной
                       // проекции только по отдельному признаку.
                       + (attention_qkv_bias ? c.query_width() + 2 * c.kv_dim()
                                             : 0) +
                       (attention_out_bias ? d_model : 0);
  };
  const int64_t attention = attention_of(*this);
  // Линейное внимание: четыре входные проекции, выходная, ядро свёртки и три
  // мелких вектора. QK-нормы у него нет — запрос и ключ нормируются по L2, а у
  // этого обучаемых весов не бывает.
  const int64_t v_heads = linear_v_heads();
  const int64_t width = rg_lru_width();
  const int64_t block = rg_lru_block_width();
  // RG-LRU: две входные ветви и выходная проекция (все со свободным членом),
  // свёртка со свободным членом, два блочно-диагональных гейта (вес и сдвиг) и
  // параметр скорости забывания.
  const int64_t rg_lru = linear_kind == LinearKind::kRgLru
                             ? 2 * (d_model * width + width) +
                                   (width * d_model + d_model) +
                                   width * linear_conv_kernel + width +
                                   2 * (n_heads * block * block + width) + width
                             : 0;
  const int64_t linear =
      linear_kind == LinearKind::kRgLru
          ? rg_lru
          : d_model * linear_conv_dim()  // запрос, ключ, значение
                + d_model * linear_v_dim()  // вентиль выхода
                + d_model * v_heads         // beta
                + d_model * v_heads         // распад
                + linear_v_dim() * d_model  // выходная проекция
                + linear_conv_dim() * linear_conv_kernel +
                v_heads                 // сдвиг под softplus
                + v_heads               // логарифм скорости
                + linear_v_head_dim();  // вес нормировки

  // Свободные члены FFN: у каждой из матриц «вверх» — на ffn_hidden, у «вниз» —
  // на d_model.
  const auto dense_ffn_weights = [&](int64_t width) {
    return ffn_matrix_count() * d_model * width +
           (ffn_bias ? (ffn_matrix_count() - 1) * width + d_model : 0);
  };
  const int64_t ffn_weights = dense_ffn_weights(ffn_hidden);
  const int64_t sparse_ffn_weights = moe_parameter_count();
  const int64_t block_norms = norms_per_layer() * norm_parameter_count();

  // Сумма по слоям, а не умножение: в разнородном стеке слагаемые разные.
  for (int64_t layer = 0; layer < n_layers; ++layer) {
    total += block_norms;
    if (cross_separate()) {
      // q (d x запросы), k и v (ширина памяти x ключи), выход и две нормировки.
      total += d_model * query_width() + 2 * cross_attention_width * kv_dim() +
               attention_dim() * d_model + 2 * norm_parameter_count();
    }
    total += layer_is_sparse(layer)
                 ? sparse_ffn_weights
                 : dense_ffn_weights(layer_ffn_hidden(layer));
    if (moe_gemma4 && layer_is_sparse(layer)) {
      // Плотный FFN рядом с экспертами и три добавочные нормировки.
      total += dense_ffn_weights(layer_ffn_hidden(layer)) +
               3 * norm_parameter_count();
    }
    if (layer_kind(layer) == LayerKind::kAttention) {
      const ModelConfig lc = for_layer(layer);
      total += attention_of(lc) + lc.qk_norm_parameter_count() +
               sink_parameter_count();
      if (layer_shares_kv(layer)) {
        // Слой берёт чужие ключи и значения: ни их проекций, ни нормировки
        // ключа у него нет (у нормировки значения весов нет вовсе).
        total -= (lc.attention_k_eq_v ? 1 : 2) * d_model * lc.kv_dim() +
                 lc.head_dim();
      }
    } else {
      total += linear;
    }
    if (ple_residual) {
      total += 2 * d_model * per_layer_dim + d_model;  // вход по слою
    }
    if (layer_scalar) {
      total += 1;  // множитель выхода слоя
    }
    if (gemma3n()) {
      const int64_t a = altup_inputs;
      total += d_model  // масштаб исправленного выхода
               + a * a      // коэффициенты поправки
               + a * a * a  // коэффициенты предсказания
               + d_model * a + d_model  // роутер и его нормировка
               + 2 * d_model * laurel_rank + d_model  // LAuReL и его норма
               + 2 * d_model * per_layer_dim + d_model;  // вход по слою
    }
  }
  if (ple_residual) {
    total += per_layer_vocab * n_layers * per_layer_dim  // таблица по слоям
             + d_model * n_layers * per_layer_dim  // проекция эмбеддинга
             + per_layer_dim;  // норма проекции
  }
  if (gemma3n()) {
    total += per_layer_vocab * n_layers * per_layer_dim  // таблица по слоям
             + d_model * n_layers * per_layer_dim  // проекция эмбеддинга
             + per_layer_dim  // норма проекции
             + 2 * (altup_inputs - 1) * d_model * d_model;  // вход и выход
  }
  total += norm_parameter_count();  // финальная нормировка

  // Модули MTP: две нормировки, две матрицы d x d (вклад эмбеддинга и
  // предыдущего состояния — вместе матрица d x 2d), полный блок обычного
  // внимания с FFN по тому же правилу слоёв, что у основных (номер слоя
  // продолжает счёт), и нормировка перед общей головой.
  for (int64_t depth = 0; depth < mtp_depth; ++depth) {
    const int64_t layer = n_layers + depth;
    total += 2 * norm_parameter_count() + 2 * d_model * d_model;
    total += block_norms;
    total += layer_is_sparse(layer) ? sparse_ffn_weights : ffn_weights;
    total += attention + qk_norm_parameter_count() + sink_parameter_count();
    total += norm_parameter_count();
  }
  return total;
}

std::string ModelConfig::to_string() const {
  std::ostringstream oss;
  oss << "vocab=" << vocab_size << " d_model=" << d_model
      << " layers=" << n_layers << " heads=" << n_heads << "/" << n_kv_heads
      << " head_dim=" << head_dim() << " ffn=" << ffn_hidden
      << " ctx=" << max_seq_len;
  oss << " norm=" << (norm == NormKind::kRmsNorm ? "rms" : "layer");
  oss << (post_norm ? "/post" : (sandwich_norm ? "/sandwich" : "/pre"));
  oss << " pos=";
  if (position == PositionKind::kRope) {
    oss << "rope";
  } else if (position == PositionKind::kLearned) {
    oss << "learned";
  } else {
    oss << "none";
  }
  oss << " ffn_kind="
      << (ffn == FfnKind::kSwiGlu
              ? "swiglu"
              : (ffn == FfnKind::kGeGlu ? "geglu" : "gelu"));
  if (rope_rotary_dim != 0) {
    oss << " rotary=" << rope_rotary_dim;
  }
  if (zero_centered_norm) {
    oss << " norm1+w";
  }
  if (attention_output_gate) {
    oss << " attn_gate";
  }
  if (attention_sinks) {
    oss << " sinks";
  }
  if (dca()) {
    oss << " dca=" << dca_chunk_size << "/" << dca_local_size;
  }
  if (mrope()) {
    oss << " mrope=" << mrope_time << "/" << mrope_height << "/" << mrope_width
        << (mrope_interleaved ? "i" : "");
  }
  if (full_attention_period != 0) {
    oss << " full_every=" << full_attention_period;
    oss << " lin=" << linear_k_heads() << "/" << linear_v_heads() << "x"
        << linear_k_head_dim() << "/" << linear_v_head_dim()
        << " conv=" << linear_conv_kernel;
    if (linear_kind == LinearKind::kRgLru) {
      oss << " rglru=" << rg_lru_width();
    }
  }
  if (qk_norm) {
    oss << " qk_norm";
  }
  if (attention_qkv_bias) {
    oss << " qkv_bias";
  }
  if (attention_out_bias) {
    oss << " out_bias";
  }
  if (ffn_bias) {
    oss << " ffn_bias";
  }
  if (embedding_multiplier_bf16) {
    oss << " embed_bf16";
  }
  if (bidirectional_attention) {
    oss << " bidirectional";
  }
  if (cross_attention()) {
    oss << " cross=" << cross_attention_width;
    if (cross_merged) {
      oss << " merged";
    }
  }
  if (bidirectional_extra_right) {
    oss << " right+1";
  }
  if (eoi_token >= 0) {
    oss << " eoi=" << eoi_token;
  }
  if (ple_residual) {
    oss << " ple=" << per_layer_dim << "x" << per_layer_vocab;
  }
  if (layer_scalar) {
    oss << " layer_scalar";
  }
  if (global_head_dim != 0 || global_kv_heads != 0) {
    oss << " global=" << (global_kv_heads != 0 ? global_kv_heads : n_kv_heads)
        << "x" << (global_head_dim != 0 ? global_head_dim : head_dim());
  }
  if (attention_k_eq_v) {
    oss << " k=v";
  }
  if (moe_gemma4) {
    oss << " moe_gemma4";
  }
  if (vision_blocks_windowed) {
    oss << " vision_blocks_windowed";
  }
  if (rope_global_fraction > 0.0f) {
    oss << " rope_global=" << rope_global_fraction;
  }
  if (gemma3n()) {
    oss << " altup=" << altup_inputs << " laurel=" << laurel_rank
        << " per_layer=" << per_layer_dim << "x" << per_layer_vocab;
    if (kv_shared_layers != 0) {
      oss << " kv_shared=" << kv_shared_layers;
    }
  }
  if (sliding_window != 0) {
    oss << " window=" << sliding_window;
    if (sliding_window_period != 0) {
      // Не "full_every": так уже подписан период ЛИНЕЙНЫХ слоёв, и две разные
      // схемы под одной подписью читались бы как одна.
      oss << " every=" << sliding_window_period;
    } else {
      oss << " after=" << full_attention_layers;
    }
  }
  if (rope_scaling != ops::RopeScaling::kNone) {
    oss << " rope=";
    if (rope_scaling == ops::RopeScaling::kLinear) {
      oss << "linear";
    } else if (rope_scaling == ops::RopeScaling::kYarn) {
      oss << "yarn";
    } else if (rope_scaling == ops::RopeScaling::kFactors) {
      oss << "table" << rope_divisors.size();
    } else {
      oss << "llama3";
    }
    if (rope_scaling != ops::RopeScaling::kFactors) {
      oss << "x" << rope_scaling_factor;
    }
    if (rope_original_max_position != 0) {
      oss << " trained=" << rope_original_max_position;
    }
  }
  if (moe_experts != 0) {
    oss << " moe=" << moe_experts_per_token << "/" << moe_experts << "x"
        << moe_hidden << " every=" << moe_period;
    if (moe_shared_hidden != 0) {
      oss << " shared=" << moe_shared_hidden;
    }
    if (moe_normalize_weights) {
      oss << " renorm";
    }
    if (moe_first_dense != 0) {
      oss << " dense_first=" << moe_first_dense;
    }
    if (moe_sigmoid_router) {
      oss << " sigmoid";
      if (moe_bias_rate > 0.0f) {
        oss << " bias_rate=" << moe_bias_rate;
      }
    }
    if (moe_groups != 0) {
      oss << " groups=" << moe_top_groups << "/" << moe_groups;
      if (moe_group_score_max) {
        oss << " group_max";
      }
    }
    if (moe_routed_scale != 1.0f) {
      oss << " routed_scale=" << moe_routed_scale;
    }
    if (!moe_shared_gate) {
      oss << " shared_ungated";
    }
    if (moe_balance_coef > 0.0f) {
      oss << " balance=" << moe_balance_coef;
    }
  }
  if (z_loss_coef > 0.0f) {
    oss << " z_loss=" << z_loss_coef;
  }
  if (scale_embeddings) {
    oss << " embed_scale";
  }
  if (mtp_depth != 0) {
    oss << " mtp=" << mtp_depth << "x" << mtp_loss_coef;
  }
  if (mla()) {
    oss << " mla=" << mla_kv_rank << "/" << mla_q_rank
        << " nope=" << mla_nope_dim << " rope=" << mla_rope_dim
        << " v=" << mla_value_dim;
    if (mla_score_multiplier != 1.0f) {
      oss << " mscale2=" << mla_score_multiplier;
    }
    if (dsa()) {
      oss << " dsa=" << dsa_topk << "/" << dsa_heads << "x" << dsa_head_dim;
      if (dsa_loss_coef > 0.0f) {
        oss << " dsa_loss=" << dsa_loss_coef;
      }
    }
  }
  if (query_pre_attn_scalar > 0.0f) {
    oss << " q_scalar=" << query_pre_attn_scalar;
  }
  if (rope_local_theta > 0.0f) {
    oss << " local_theta=" << rope_local_theta;
  }
  if (attn_logit_softcap > 0.0f) {
    oss << " attn_cap=" << attn_logit_softcap;
  }
  if (final_logit_softcap > 0.0f) {
    oss << " logit_cap=" << final_logit_softcap;
  }
  if (dropout > 0.0f) {
    oss << " dropout=" << dropout;
  }
  oss << (tie_embeddings ? " tied" : " untied");
  oss << " params=" << parameter_count();
  return oss.str();
}

ModelConfig ModelConfig::ablation() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 96;
  config.n_layers = 3;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 256;
  config.validate();
  return config;
}

ModelConfig ModelConfig::nano() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 352;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tiny() {
  ModelConfig config;
  config.vocab_size = 4096;
  config.d_model = 256;
  config.n_layers = 4;
  config.n_heads = 8;
  config.n_kv_heads = 2;
  config.max_seq_len = 128;
  config.ffn_hidden = 704;
  config.validate();
  return config;
}

ModelConfig ModelConfig::qwen() {
  ModelConfig config;
  // Всё до развилок — как у tiny, чтобы сравнение отвечало на один вопрос.
  config.vocab_size = 4096;
  config.d_model = 256;
  config.n_layers = 4;
  config.n_heads = 8;
  config.n_kv_heads = 2;
  config.max_seq_len = 128;
  // Единственное отличие в размерах: ширина FFN. Ею оплачена лишняя
  // стоимость линейных слоёв, см. разбор в заголовке.
  config.ffn_hidden = 576;

  config.qk_norm = true;
  config.zero_centered_norm = true;
  config.attention_output_gate = true;
  // Каждый четвёртый слой — полного внимания, как у них. При четырёх слоях
  // это один полный и три линейных.
  config.full_attention_period = 4;
  // Четверть размерности головы, как у них (partial_rotary_factor = 0.25).
  config.rope_rotary_dim = 8;

  // Соотношения размерностей линейного внимания воспроизводят их, а не
  // переписывают числа. У Qwen3.5 при d_model 4096 выходит 16 голов ключей по
  // 128 и 32 головы значений по 128, то есть k_dim = d_model / 2 и
  // v_dim = d_model, а голов ключей столько же, сколько голов внимания.
  // Здесь то же: 8 голов ключей и 16 голов значений по 16 каналов, k_dim 128
  // при d_model 256.
  config.linear_key_heads = 8;
  config.linear_value_heads = 16;
  config.linear_key_head_dim = 16;
  config.linear_value_head_dim = 16;
  config.linear_conv_kernel = 4;

  config.validate();
  return config;
}

ModelConfig ModelConfig::small() {
  ModelConfig config;
  config.vocab_size = 8192;
  config.d_model = 384;
  config.n_layers = 6;
  config.n_heads = 6;
  config.n_kv_heads = 2;
  config.max_seq_len = 256;
  config.ffn_hidden = 1024;
  config.validate();
  return config;
}

bool operator==(const ModelConfig& lhs, const ModelConfig& rhs) {
  return lhs.vocab_size == rhs.vocab_size && lhs.d_model == rhs.d_model &&
         lhs.n_layers == rhs.n_layers && lhs.n_heads == rhs.n_heads &&
         lhs.n_kv_heads == rhs.n_kv_heads &&
         lhs.attention_head_dim == rhs.attention_head_dim &&
         lhs.max_seq_len == rhs.max_seq_len &&
         lhs.ffn_hidden == rhs.ffn_hidden && lhs.rope_theta == rhs.rope_theta &&
         lhs.rope_rotary_dim == rhs.rope_rotary_dim &&
         lhs.norm_eps == rhs.norm_eps && lhs.init_std == rhs.init_std &&
         lhs.tie_embeddings == rhs.tie_embeddings && lhs.norm == rhs.norm &&
         lhs.position == rhs.position && lhs.ffn == rhs.ffn &&
         lhs.post_norm == rhs.post_norm &&
         lhs.sandwich_norm == rhs.sandwich_norm && lhs.qk_norm == rhs.qk_norm &&
         lhs.z_loss_coef == rhs.z_loss_coef &&
         lhs.attn_logit_softcap == rhs.attn_logit_softcap &&
         lhs.final_logit_softcap == rhs.final_logit_softcap &&
         lhs.scale_embeddings == rhs.scale_embeddings &&
         lhs.query_pre_attn_scalar == rhs.query_pre_attn_scalar &&
         lhs.rope_local_theta == rhs.rope_local_theta &&
         lhs.dropout == rhs.dropout &&
         lhs.zero_centered_norm == rhs.zero_centered_norm &&
         lhs.attention_output_gate == rhs.attention_output_gate &&
         lhs.attention_sinks == rhs.attention_sinks &&
         lhs.attention_qkv_bias == rhs.attention_qkv_bias &&
         lhs.attention_out_bias == rhs.attention_out_bias &&
         lhs.ffn_bias == rhs.ffn_bias &&
         lhs.embedding_multiplier_bf16 == rhs.embedding_multiplier_bf16 &&
         lhs.bidirectional_attention == rhs.bidirectional_attention &&
         lhs.cross_attention_width == rhs.cross_attention_width &&
         lhs.cross_merged == rhs.cross_merged &&
         lhs.bidirectional_extra_right == rhs.bidirectional_extra_right &&
         lhs.eoi_token == rhs.eoi_token &&
         lhs.ple_residual == rhs.ple_residual &&
         lhs.layer_scalar == rhs.layer_scalar &&
         lhs.global_head_dim == rhs.global_head_dim &&
         lhs.global_kv_heads == rhs.global_kv_heads &&
         lhs.attention_k_eq_v == rhs.attention_k_eq_v &&
         lhs.moe_gemma4 == rhs.moe_gemma4 &&
         lhs.vision_blocks_windowed == rhs.vision_blocks_windowed &&
         lhs.rope_global_fraction == rhs.rope_global_fraction &&
         lhs.linear_kind == rhs.linear_kind && lhs.lru_width == rhs.lru_width &&
         lhs.altup_inputs == rhs.altup_inputs &&
         lhs.altup_correct_scale == rhs.altup_correct_scale &&
         lhs.laurel_rank == rhs.laurel_rank &&
         lhs.per_layer_dim == rhs.per_layer_dim &&
         lhs.per_layer_vocab == rhs.per_layer_vocab &&
         lhs.kv_shared_layers == rhs.kv_shared_layers &&
         lhs.value_norm == rhs.value_norm &&
         lhs.ffn_hidden_layers == rhs.ffn_hidden_layers &&
         lhs.activation_sparsity == rhs.activation_sparsity &&
         lhs.sliding_window == rhs.sliding_window &&
         lhs.full_attention_layers == rhs.full_attention_layers &&
         lhs.sliding_window_period == rhs.sliding_window_period &&
         lhs.full_attention_period == rhs.full_attention_period &&
         lhs.linear_key_heads == rhs.linear_key_heads &&
         lhs.linear_value_heads == rhs.linear_value_heads &&
         lhs.linear_key_head_dim == rhs.linear_key_head_dim &&
         lhs.linear_value_head_dim == rhs.linear_value_head_dim &&
         lhs.linear_conv_kernel == rhs.linear_conv_kernel &&
         lhs.moe_experts == rhs.moe_experts &&
         lhs.moe_experts_per_token == rhs.moe_experts_per_token &&
         lhs.moe_hidden == rhs.moe_hidden &&
         lhs.moe_shared_hidden == rhs.moe_shared_hidden &&
         lhs.moe_period == rhs.moe_period &&
         lhs.moe_normalize_weights == rhs.moe_normalize_weights &&
         lhs.moe_first_dense == rhs.moe_first_dense &&
         lhs.moe_sigmoid_router == rhs.moe_sigmoid_router &&
         lhs.moe_groups == rhs.moe_groups &&
         lhs.moe_top_groups == rhs.moe_top_groups &&
         lhs.moe_group_score_max == rhs.moe_group_score_max &&
         lhs.moe_routed_scale == rhs.moe_routed_scale &&
         lhs.moe_bias_rate == rhs.moe_bias_rate &&
         lhs.moe_shared_gate == rhs.moe_shared_gate &&
         lhs.mtp_depth == rhs.mtp_depth &&
         lhs.mtp_loss_coef == rhs.mtp_loss_coef &&
         lhs.mla_kv_rank == rhs.mla_kv_rank &&
         lhs.mla_q_rank == rhs.mla_q_rank &&
         lhs.mla_nope_dim == rhs.mla_nope_dim &&
         lhs.mla_rope_dim == rhs.mla_rope_dim &&
         lhs.mla_value_dim == rhs.mla_value_dim &&
         lhs.mla_score_multiplier == rhs.mla_score_multiplier &&
         lhs.dca_chunk_size == rhs.dca_chunk_size &&
         lhs.dca_local_size == rhs.dca_local_size &&
         lhs.mrope_time == rhs.mrope_time &&
         lhs.mrope_height == rhs.mrope_height &&
         lhs.mrope_width == rhs.mrope_width &&
         lhs.mrope_interleaved == rhs.mrope_interleaved &&
         lhs.dsa_topk == rhs.dsa_topk && lhs.dsa_heads == rhs.dsa_heads &&
         lhs.dsa_head_dim == rhs.dsa_head_dim &&
         lhs.dsa_loss_coef == rhs.dsa_loss_coef &&
         lhs.moe_balance_coef == rhs.moe_balance_coef &&
         lhs.rope_scaling == rhs.rope_scaling &&
         lhs.rope_scaling_factor == rhs.rope_scaling_factor &&
         lhs.rope_original_max_position == rhs.rope_original_max_position &&
         lhs.rope_beta_fast == rhs.rope_beta_fast &&
         lhs.rope_beta_slow == rhs.rope_beta_slow &&
         lhs.rope_attention_factor == rhs.rope_attention_factor &&
         lhs.rope_low_freq_factor == rhs.rope_low_freq_factor &&
         lhs.rope_high_freq_factor == rhs.rope_high_freq_factor &&
         lhs.rope_divisors == rhs.rope_divisors;
}

bool operator!=(const ModelConfig& lhs, const ModelConfig& rhs) {
  return !(lhs == rhs);
}

ModelConfig ModelConfig::moe() {
  ModelConfig config;
  // Всё до разреженного FFN — как у tiny, чтобы сравнение отвечало на один
  // вопрос.
  config.vocab_size = 4096;
  config.d_model = 256;
  config.n_layers = 4;
  config.n_heads = 8;
  config.n_kv_heads = 2;
  config.max_seq_len = 128;

  // Ширина плотного FFN. Плотных слоёв в этом пресете нет вовсе — период
  // единица, разреженные все, — поэтому число ни на что не влияет. Оставлено
  // как у tiny намеренно: так сравнение конфигураций показывает именно
  // отличие по разреженному FFN. Та же избыточность есть и у них:
  // intermediate_size стоит в конфигурации Qwen3-MoE
  // (configuration_qwen3_moe.py:103) и при decoder_sparse_step = 1 тоже не
  // используется ни одним слоем.
  config.ffn_hidden = 704;

  config.moe_experts = 16;
  config.moe_experts_per_token = 4;
  // 4 * 176 = 704, ровно ширина FFN у tiny.
  config.moe_hidden = 176;
  config.moe_period = 1;

  // Нормировка весов включена, и это НЕ то, что по умолчанию у Qwen3-MoE
  // (norm_topk_prob там ложь, configuration_qwen3_moe.py:109). Довод свой:
  // без неё веса четырёх выбранных из шестнадцати в сумме дают около четверти,
  // то есть выход слоя систематически вчетверо меньше входа, и остаточному
  // потоку достаётся почти ничего. У Qwen3.5-MoE деление стоит в коде всегда
  // (modeling_qwen3_5_moe.py:988) — то есть выбор между двумя их же
  // выпусками, а не выдумка.
  config.moe_normalize_weights = true;

  // Честно про предел: записать этот пресет в чужом формате нельзя, и это не
  // упущение. Прочих развилок у него нет вовсе — он tiny плюс разреженный
  // FFN, — а такой набор означает Llama, у которой разреженного FFN не бывает.
  // Запись отвергается с этим объяснением. Чтобы пресет записывался, пришлось
  // бы включить ему нормировку запросов с ключами (тогда это Qwen3-MoE), то
  // есть добавить второе отличие от tiny — и сравнение отвечало бы сразу на
  // два вопроса.
  //
  // Коэффициент балансировки — их, router_aux_loss_coef = 0.001
  // (configuration_qwen3_moe.py:111). Своим замером он не подбирался: на
  // игрушечной модели заметный эффект давал 0.05, но переносить это число на
  // пресет не на чем — нужен прогон обучения, а не рассуждение.
  config.moe_balance_coef = 0.001f;

  config.validate();
  return config;
}

ModelConfig ModelConfig::moe_nano() {
  ModelConfig config;
  // Всё до разреженного FFN — как у nano.
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 352;

  config.moe_experts = 16;
  config.moe_experts_per_token = 4;
  // 4 * 88 = 352, ровно ширина FFN у nano.
  config.moe_hidden = 88;
  config.moe_period = 1;
  config.moe_normalize_weights = true;
  config.moe_balance_coef = 0.001f;

  config.validate();
  return config;
}

ModelConfig ModelConfig::by_name(const std::string& name) {
  if (name == "ablation") {
    return ablation();
  }
  if (name == "nano") {
    return nano();
  }
  if (name == "tiny") {
    return tiny();
  }
  if (name == "small") {
    return small();
  }
  if (name == "qwen") {
    return qwen();
  }
  if (name == "moe") {
    return moe();
  }
  if (name == "moe_nano") {
    return moe_nano();
  }
  LLM_CHECK_MSG(false, "неизвестный пресет '"
                           << name
                           << "', доступны: ablation, nano, tiny, small, "
                              "qwen");
  return nano();
}

}  // namespace nn
}  // namespace llm
