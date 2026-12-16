#include "serialize/hf_import.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "core/check.h"

namespace llm {
namespace serialize {
namespace {

std::string layer_prefix(int64_t layer) {
  std::ostringstream out;
  out << "model.layers." << layer << ".";
  return out.str();
}

// Транспонирование (rows, columns) -> (columns, rows).
//
// Отдельной функцией, а не через наши виды с перестановкой осей: результат
// должен быть плотным, потому что дальше он копируется в веса побайтно.
Tensor transpose_matrix(const Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 2);
  const int64_t rows = input.dim(0);
  const int64_t columns = input.dim(1);
  Tensor out = Tensor::uninitialized(Shape({columns, rows}));
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t column = 0; column < columns; ++column) {
      out(column, row) = input(row, column);
    }
  }
  return out;
}

// Кладёт тензор в слот модели. Слот либо float (значение копируется), либо
// квантованная матрица (значение квантуется на лету) — разбор в
// nn::assign_weight. Источник приходит уже в нашей раскладке, поэтому для
// квантованного слота это ровно (вход, выход), как нужно квантователю.
void copy_into(const Tensor& source, const nn::NamedParameter* destination,
               const std::string& name, int64_t* values_copied) {
  nn::assign_weight(*destination, source, name);
  *values_copied += source.numel();
}

// Форма тензора в файле; отказ, если такого тензора нет.
std::vector<int64_t> shape_in_file(const SafeTensors& file,
                                   const std::string& name) {
  for (std::size_t i = 0; i < file.entries().size(); ++i) {
    if (file.entries()[i].name == name) {
      return file.entries()[i].shape;
    }
  }
  LLM_CHECK_MSG(false, "в файле нет тензора " << name);
  return std::vector<int64_t>();
}

// Переносит матрицу HF (строки, столбцы) = (width, depth) в квантованный слот
// порциями строк, не держа её float-копию целиком. Годится и таблице (слот
// rows), и линейному весу (выход, вход), который у нас хранится столбцом по
// глубине, то есть строка файла и есть столбец хранилища — транспонировать не
// нужно. Результат побитово равен квантованию целой матрицы (см.
// nn::assign_weight_rows).
//
// Форму файла сверяем сами: порции проверяют только длину строки, а лишние или
// недостающие строки при порционном чтении иначе остались бы незамеченными —
// недостающие дали бы нулевые столбцы без единого сообщения.
void stream_rows_into(const SafeTensors& file, const std::string& from,
                      const nn::NamedParameter* slot, int64_t* values_copied) {
  const SafeTensorEntry* found = nullptr;
  for (std::size_t i = 0; i < file.entries().size(); ++i) {
    if (file.entries()[i].name == from) {
      found = &file.entries()[i];
    }
  }
  LLM_CHECK_MSG(found != nullptr, "в файле нет тензора " << from);
  LLM_CHECK_MSG(found->shape.size() == 2 && found->shape[0] == slot->width &&
                    found->shape[1] == slot->depth,
                from << ": форма в файле не (" << slot->width << ", "
                     << slot->depth << ") — слоту " << slot->name);
  nn::begin_weight_rows(*slot);
  const int64_t step = nn::weight_rows_per_chunk(*slot);
  for (int64_t first = 0; first < slot->width; first += step) {
    const int64_t count = std::min(step, slot->width - first);
    // Слот в четырёх разрядах и тензор, у которого готовые блоки того же
    // устройства (Q4_0 в GGUF): блоки кладутся как есть, без разворачивания
    // во float и обратного квантования. Остальное — через float.
    if (slot->quantized4 != nullptr && file.has_q4_rows(from)) {
      nn::assign_int4_columns(*slot, first,
                              file.read_q4_rows(from, first, count), from);
    } else {
      nn::assign_weight_rows(*slot, first, file.read_rows(from, first, count),
                             from);
    }
  }
  *values_copied += slot->width * slot->depth;
}

// Разворачивает FP8: значение, умноженное на масштаб своего блока. Блок —
// block_rows × block_cols элементов матрицы «выход × вход», крайние блоки
// могут быть неполными, поэтому число масштабов считается округлением вверх.
// Форма тензора масштабов сверяется точно: лишняя или недостающая строка
// масштабов означала бы, что блок взят не тот.
Tensor dequantize_blocks(const Tensor& values, const Tensor& scales,
                         int64_t block_rows, int64_t block_cols,
                         const std::string& name) {
  LLM_CHECK_MSG(values.rank() == 2,
                name << ": FP8 с блочными масштабами ожидается у матрицы");
  const int64_t rows = values.dim(0);
  const int64_t columns = values.dim(1);
  const int64_t grid_rows = (rows + block_rows - 1) / block_rows;
  const int64_t grid_columns = (columns + block_cols - 1) / block_cols;
  LLM_CHECK_MSG(scales.rank() == 2 && scales.dim(0) == grid_rows &&
                    scales.dim(1) == grid_columns,
                name << "_scale_inv: форма в файле не (" << grid_rows << ", "
                     << grid_columns << ") для матрицы " << rows << "x"
                     << columns << " и блока " << block_rows << "x"
                     << block_cols);
  Tensor out = Tensor::uninitialized(Shape({rows, columns}));
  const Tensor dense_values = values.contiguous();
  const Tensor dense_scales = scales.contiguous();
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < columns; ++c) {
      out.data()[r * columns + c] =
          dense_values.data()[r * columns + c] *
          dense_scales.data()[(r / block_rows) * grid_columns + c / block_cols];
    }
  }
  return out;
}

// Ищет параметр модели по имени. Имена у нас складываются из префиксов, и
// опечатка в префиксе дала бы «параметр не найден» на ровном месте, поэтому
// сообщение показывает, что вообще есть.
const nn::NamedParameter* find_parameter(
    std::vector<nn::NamedParameter>* parameters, const std::string& name) {
  for (std::size_t i = 0; i < parameters->size(); ++i) {
    if ((*parameters)[i].name == name) {
      return &(*parameters)[i];
    }
  }
  std::ostringstream available;
  for (std::size_t i = 0; i < parameters->size() && i < 6; ++i) {
    available << (i == 0 ? "" : ", ") << (*parameters)[i].name;
  }
  LLM_CHECK_MSG(false, "в модели нет параметра "
                           << name << "; есть: " << available.str() << ", ...");
  return nullptr;
}

}  // namespace

// Проверка общая для обеих перестановок: что вообще можно переставлять.
void check_permutation_shape(const Tensor& input, int64_t heads,
                             int64_t head_stride, int64_t rotary_dim) {
  LLM_CHECK_EQ(input.rank(), 2);
  LLM_CHECK_EQ(input.dim(0), heads * head_stride);
  // Нечётное число поворачиваемых каналов — не «почти то же самое». Половина
  // при делении округлится вниз, последний канал не запишется ни разу, и в
  // результате останется мусор из неинициализированной памяти: перестановка
  // молча выдаст правдоподобные веса с одной испорченной строкой на голову.
  LLM_CHECK_MSG(rotary_dim > 0 && rotary_dim % 2 == 0,
                "поворачиваемых каналов " << rotary_dim
                                          << " должно быть чётное "
                                             "положительное число");
  LLM_CHECK_MSG(rotary_dim <= head_stride,
                "поворачиваемых каналов " << rotary_dim << " при шаге головы "
                                          << head_stride);
}

// Перестановка каналов внутри каждой головы: половинки -> соседние пары.
//
// Вход — матрица (heads * head_stride, in_features) в раскладке transformers,
// то есть до транспонирования. Строка — это выходной канал, и переставляются
// именно строки.
//
// head_stride — сколько строк приходится на одну голову, а rotary_dim —
// сколько первых из них поворачивает RoPE. Остальные строки головы копируются
// как есть, и это одно правило закрывает сразу два случая:
//
//   * частичный поворот, где позицию несёт лишь часть координаты головы;
//   * двойная проекция запросов, где за запросом головы идёт её вентиль —
//     вентиль не поворачивается вовсе, и порядок его каналов у нас и у них
//     один и тот же.
//
// Копирование обязательно, а не на всякий случай: результат создаётся через
// uninitialized, и при head_stride больше rotary_dim незаписанные строки
// вышли бы наружу мусором. Та же ловушка, что и у частичного поворота в
// ops/rope.cpp, и тот же способ не попасться.
Tensor halves_to_pairs(const Tensor& input, int64_t heads, int64_t head_stride,
                       int64_t rotary_dim) {
  check_permutation_shape(input, heads, head_stride, rotary_dim);
  const int64_t width = input.dim(1);
  const int64_t half = rotary_dim / 2;

  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * head_stride;
    for (int64_t pair = 0; pair < half; ++pair) {
      for (int64_t column = 0; column < width; ++column) {
        // Наш канал 2*pair — их канал pair; наш 2*pair+1 — их pair + half.
        out(base + 2 * pair, column) = input(base + pair, column);
        out(base + 2 * pair + 1, column) = input(base + half + pair, column);
      }
    }
    for (int64_t row = rotary_dim; row < head_stride; ++row) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + row, column) = input(base + row, column);
      }
    }
  }
  return out;
}

// Обратная перестановка: соседние пары -> половинки. Параметры те же, и
// непровёрнутые строки головы так же копируются как есть.
Tensor pairs_to_halves(const Tensor& input, int64_t heads, int64_t head_stride,
                       int64_t rotary_dim) {
  check_permutation_shape(input, heads, head_stride, rotary_dim);
  const int64_t width = input.dim(1);
  const int64_t half = rotary_dim / 2;

  Tensor out = Tensor::uninitialized(input.shape());
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t base = head * head_stride;
    for (int64_t pair = 0; pair < half; ++pair) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + pair, column) = input(base + 2 * pair, column);
        out(base + half + pair, column) = input(base + 2 * pair + 1, column);
      }
    }
    for (int64_t row = rotary_dim; row < head_stride; ++row) {
      for (int64_t column = 0; column < width; ++column) {
        out(base + row, column) = input(base + row, column);
      }
    }
  }
  return out;
}

namespace {

// Развилки, которые раскладка чужого файла вообще описывает, и семейство, в
// котором она это делает.
//
// Проверка общая у чтения и записи. Разойдясь, они дали бы модель, которая
// записывается одним набором имён, а читается другим, — и круговая проверка,
// на которой здесь всё держится, перестала бы что-либо значить.
enum class Layout {
  kLlama,
  kQwen2,
  kQwen3,
  kQwen35,
  kGemma,
  kGemma2,
  kGemma3,
  kRecurrentGemma,
  kGemma3n,
  kGemma4,
  kVaultGemma
};

bool is_gemma(Layout layout) {
  return layout == Layout::kGemma || layout == Layout::kGemma2 ||
         layout == Layout::kGemma3;
}

// Развилки, которых в чужом config.json нет вовсе, выбираются одним словом
// model_type — то есть набором, а не по отдельности. Поэтому раскладка
// определяется перечислением ИМЕНО наборов, а не проверкой каждого признака
// сам по себе: признак, включённый в одиночку, чужой файл не выражает никак.
//
// Первая версия этой проверки требовала, чтобы при любом из трёх признаков
// были включены все три. Это оказалось слишком узко: у Qwen3 нормировка
// запросов с ключами есть (modeling_qwen3.py:229-230), а нулевого центра и
// вентиля нет — и запись такой модели отказывала, хотя сама модель
// совершенно законна. Отсюда третий набор.
// Скользящее окно есть в описании только у Qwen2 и Qwen3: ни LlamaConfig, ни
// Qwen3_5TextConfig полей use_sliding_window и max_window_layers не объявляют.
// Записать окно в их файл нечем, и молча потерять его нельзя — модель смотрела
// бы во всю историю вместо окна.
Layout check_window(const nn::ModelConfig& shape, Layout layout,
                    const char* what) {
  if (shape.sliding_window == 0) {
    return layout;
  }
  LLM_CHECK_MSG(layout == Layout::kQwen2 || layout == Layout::kQwen3,
                what << ": скользящее окно внимания выразимо только в "
                        "описании qwen2 и qwen3, а набор прочих развилок "
                        "указывает на другое семейство");
  // Схема «каждый period-й слой полный» — чужая, но не их: так устроены
  // Gemma 2 и Gemma 3, а в описании qwen2 и qwen3 для неё нет поля. Выразима
  // она у них СПИСКОМ layer_types, но наше чтение этого списка выводит из него
  // только схему «первые N полных» и такой список отвергает. Пока это так,
  // запись тоже отказывается: иначе мы записали бы файл, который сами и не
  // прочитаем.
  LLM_CHECK_MSG(shape.sliding_window_period == 0,
                what << ": схема окна «каждый " << shape.sliding_window_period
                     << "-й слой полный» в описании qwen2 и qwen3 не "
                        "выражается — там поле max_window_layers, то есть "
                        "«первые N полных». Выводить эту схему из списка "
                        "layer_types наше чтение пока не умеет");
  return layout;
}

// Разреженный FFN: что из его развилок чужое описание ВЫРАЖАЕТ.
//
// Здесь не косметика, а три жёстких соответствия, и каждое следует из их
// кода, а не из вкуса:
//
//   * общий эксперт у Qwen2-MoE и Qwen3.5-MoE есть ВСЕГДА — блок заводит его
//     без условий (modeling_qwen2_moe.py:337, modeling_qwen3_5_moe.py:1000),
//     и ширина его в их описании поле с ненулевым значением по умолчанию;
//   * у Qwen3-MoE его нет вовсе: в блоке только роутер и эксперты
//     (modeling_qwen3_moe.py:271-275);
//   * у Qwen3.5-MoE разреженный слой каждый и деление весов роутера на их
//     сумму безусловно (там же, :1046 и :988), а полей decoder_sparse_step и
//     norm_topk_prob их класс не объявляет.
//
// Записать нашу модель, нарушающую любое из них, означало бы файл, который
// при чтении даёт ДРУГУЮ модель. Форма при этом сойдётся не всегда, а вот
// нормировка весов роутера — величина, от которой формы не зависят вовсе.
void check_moe(const nn::ModelConfig& shape, Layout layout, const char* what) {
  if (shape.moe_experts == 0) {
    return;
  }
  LLM_CHECK_MSG(layout != Layout::kLlama,
                what << ": разреженного FFN у Llama не бывает, и записать его "
                        "в её описание нечем");
  // Роутер на сигмоидах со сдвигом, группы, множитель весов, скорость сдвига и
  // общий эксперт без вентиля — DeepSeek, а у семейств Qwen для них нет ни
  // полей, ни тензоров: прочитав такой файл, чужой код посчитал бы другой
  // роутер. Читаем DeepSeek мы пока не умеем: у него другое внимание (MLA).
  LLM_CHECK_MSG(!shape.moe_sigmoid_router && shape.moe_groups == 0 &&
                    shape.moe_top_groups == 0 && !shape.moe_group_score_max &&
                    shape.moe_routed_scale == 1.0f &&
                    shape.moe_bias_rate == 0.0f && shape.moe_shared_gate,
                what << ": сигмоидный роутер со сдвигом, групповой выбор, "
                        "множитель весов и общий эксперт без вентиля — "
                        "особенности DeepSeek; в описаниях Qwen для них нет "
                        "полей");
  // Плотные первые слои у Qwen3.5-MoE невозможны: разреженный слой там каждый
  // и без условий (modeling_qwen3_5_moe.py:1046), списка mlp_only_layers их
  // класс не объявляет.
  LLM_CHECK_MSG(shape.moe_first_dense == 0 || layout != Layout::kQwen35,
                what << ": у Qwen3.5-MoE разреженный слой каждый, и плотных "
                        "первых слоёв его описание не знает");
  const bool shared = shape.moe_shared_hidden != 0;
  if (layout == Layout::kQwen3) {
    LLM_CHECK_MSG(!shared,
                  what << ": у Qwen3-MoE общего эксперта нет вовсе, а у этой "
                          "модели он шириной "
                       << shape.moe_shared_hidden
                       << ". Набор прочих развилок указывает именно на "
                          "Qwen3-MoE (одна нормировка запросов с ключами), и "
                          "записать общего эксперта в её описание нечем");
  } else {
    LLM_CHECK_MSG(shared,
                  what << ": у этого семейства общий эксперт есть всегда, а у "
                          "модели его нет. Прочитав такой файл обратно, мы "
                          "получили бы модель с общим экспертом — то есть не "
                          "ту, которую записывали");
  }
  if (layout == Layout::kQwen2) {
    // Скользящее окно у Qwen2-MoE устроено иначе, чем у Qwen2: скользящими
    // объявляются слои с ЧЁТНЫМ номером и только до max_window_layers
    // (configuration_qwen2_moe.py:86-93). Нашей схемой «окно у слоёв начиная
    // с такого-то» это не выражается, и чтение такой файл отвергает — значит
    // и записывать его нельзя.
    LLM_CHECK_MSG(
        shape.sliding_window == 0,
        what << ": у Qwen2-MoE скользящими объявляются слои через "
                "один, а наша схема — «начиная с такого-то». Записать "
                "окно в описание этого семейства нечем");
  }
  if (layout == Layout::kQwen3) {
    // А у Qwen3-MoE окно включается на все слои сразу, и поля
    // max_window_layers их класс не объявляет (modeling_qwen3_moe.py:473).
    LLM_CHECK_MSG(shape.sliding_window == 0 || shape.full_attention_layers == 0,
                  what << ": у Qwen3-MoE окно включается на ВСЕ слои сразу, а "
                          "у этой модели первых слоёв полного внимания "
                       << shape.full_attention_layers
                       << ". Записать такую схему в описание этого семейства "
                          "нечем");
  }
  if (layout == Layout::kQwen35) {
    LLM_CHECK_MSG(shape.moe_period == 1,
                  what << ": у Qwen3.5-MoE разреженный слой каждый, а у этой "
                          "модели период "
                       << shape.moe_period
                       << ". Поля decoder_sparse_step их описание не знает");
    LLM_CHECK_MSG(shape.moe_normalize_weights,
                  what << ": у Qwen3.5-MoE веса роутера делятся на свою сумму "
                          "всегда, а у этой модели нормировки нет. Поля "
                          "norm_topk_prob их описание не знает, то есть "
                          "выключить её в файле нечем");
    LLM_CHECK_MSG(shape.ffn_hidden == shape.moe_hidden,
                  what << ": у Qwen3.5-MoE нет поля intermediate_size — "
                          "плотных слоёв там не бывает. Чтение берёт ширину "
                          "плотного FFN равной ширине эксперта, поэтому "
                          "записать модель, у которой они разные ("
                       << shape.ffn_hidden << " и " << shape.moe_hidden
                       << "), значило бы прочитать обратно другую");
  }
}

// Окно и разреженный FFN — независимые решения, и проверяются они по
// отдельности. Собрано в одну обёртку затем, чтобы ни один выход из
// check_layout не оказался без одной из двух проверок.
Layout check_rest(const nn::ModelConfig& shape, Layout layout,
                  const char* what) {
  check_window(shape, layout, what);
  check_moe(shape, layout, what);
  return layout;
}

// VaultGemma (modeling_vaultgemma.py, прочитан): блок Gemma 2 БЕЗ двух
// нормировок после подслоёв — остаются input_layernorm и
// pre_feedforward_layernorm, а пределы логитов, окно через слой и масштаб
// внимания те же. В нашей модели это «не сэндвич, но есть что-то из развилок
// Gemma 2»; у первой Gemma ни одной из них нет.
bool is_vaultgemma(const nn::ModelConfig& shape) {
  return shape.ffn == nn::FfnKind::kGeGlu && !shape.sandwich_norm &&
         (shape.attn_logit_softcap != 0.0f ||
          shape.final_logit_softcap != 0.0f || shape.sliding_window != 0 ||
          shape.query_pre_attn_scalar != 0.0f);
}

// Раскладка Gemma. Три семейства различаются НАБОРОМ развилок, и перечислены
// именно наборы — по той же причине, что у Qwen: в чужом файле признаков нет,
// их выбирает одно слово model_type.
//
//   gemma   — две нормировки на слой, обычное внимание, ни окна, ни пределов;
//   gemma2  — сэндвич (четыре нормировки), свой масштаб внимания, мягкие
//             пределы логитов, окно через слой;
//   gemma3  — то же плюс нормировка запросов с ключами и своё основание
//             поворота у слоёв с окном.
//
// У всех трёх вентиль GELU, нулевой центр веса нормировок и множитель
// эмбеддингов: без любого из них раскладка — не Gemma, и записывать её нечем.
Layout check_gemma(const nn::ModelConfig& shape, const char* what) {
  LLM_CHECK_MSG(shape.norm == nn::NormKind::kRmsNorm &&
                    shape.position == nn::PositionKind::kRope &&
                    !shape.post_norm && shape.zero_centered_norm &&
                    shape.scale_embeddings,
                what << ": GeGLU у Gemma идёт вместе с RMS-нормировкой, "
                        "поворотом, нормировкой с нулевым центром веса и "
                        "множителем эмбеддингов; без любого из них набор "
                        "развилок не Gemma");
  LLM_CHECK_MSG(!shape.attention_output_gate && !shape.attention_qkv_bias &&
                    !shape.attention_sinks &&
                    shape.full_attention_period == 0 &&
                    shape.moe_experts == 0 && shape.rope_rotary_dim == 0,
                what << ": вентиль на выходе внимания, свободные члены у "
                        "проекций, стоки, линейные слои, разреженный FFN и "
                        "частичный поворот в описании Gemma не выражаются");
  LLM_CHECK_MSG(shape.full_attention_layers == 0,
                what << ": у Gemma окно задаётся периодом, а не числом первых "
                        "слоёв полного внимания");
  LLM_CHECK_MSG(shape.sliding_window == 0 || shape.sliding_window_period != 0,
                what << ": у Gemma скользящие слои чередуются с полными, а "
                        "схемы «первые N полных» в их описании нет");

  if (is_vaultgemma(shape)) {
    LLM_CHECK_MSG(!shape.qk_norm && shape.rope_local_theta == 0.0f,
                  what << ": VaultGemma — блок Gemma 2: нормировки запросов с "
                          "ключами и локального основания поворота у неё нет");
    return Layout::kVaultGemma;
  }
  if (!shape.sandwich_norm) {
    // Первая Gemma.
    LLM_CHECK_MSG(!shape.qk_norm && shape.attn_logit_softcap == 0.0f &&
                      shape.final_logit_softcap == 0.0f &&
                      shape.sliding_window == 0 &&
                      shape.query_pre_attn_scalar == 0.0f &&
                      shape.rope_local_theta == 0.0f,
                  what << ": без сэндвич-нормировки это первая Gemma, а у неё "
                          "нет ни нормировки запросов с ключами, ни пределов "
                          "логитов, ни окна, ни своего масштаба внимания, ни "
                          "локального основания поворота");
    return Layout::kGemma;
  }
  // Растяжение у Gemma 3 относится к слоям без окна, а у слоёв с окном его
  // нет. Наше «без локального основания» означало бы растяжение на ВСЕХ слоях,
  // то есть другую модель, поэтому при растяжении и окне основание задаётся
  // явно (пусть даже равным общему).
  LLM_CHECK_MSG(shape.rope_scaling == ops::RopeScaling::kNone ||
                    shape.sliding_window == 0 || shape.rope_local_theta > 0.0f,
                what << ": при растяжении позиций и скользящем окне "
                        "растяжение у Gemma 3 касается только слоёв без "
                        "окна, и локальное основание обязано быть задано");
  if (!shape.qk_norm) {
    LLM_CHECK_MSG(shape.rope_local_theta == 0.0f,
                  what << ": локальное основание поворота — особенность Gemma "
                          "3, а без нормировки запросов с ключами это Gemma 2");
    return Layout::kGemma2;
  }
  return Layout::kGemma3;
}

// RecurrentGemma (Griffin): набор развилок, который выражает только этот класс.
// Читается и только читается: описание и веса в его раскладку мы не пишем
// (имена тензоров и config.json выписаны для чтения, круговой проверки у них
// нет).
Layout check_recurrent_gemma(const nn::ModelConfig& shape, const char* what) {
  LLM_CHECK_MSG(shape.norm == nn::NormKind::kRmsNorm &&
                    shape.position == nn::PositionKind::kRope &&
                    shape.ffn == nn::FfnKind::kGeGlu && !shape.post_norm &&
                    !shape.sandwich_norm && shape.zero_centered_norm &&
                    shape.scale_embeddings && shape.embedding_multiplier_bf16 &&
                    shape.ffn_bias && shape.attention_out_bias,
                what << ": у RecurrentGemma RMS-нормировка с нулевым центром, "
                        "GeGLU со свободными членами, свободный член у "
                        "выходной проекции внимания и множитель эмбеддингов, "
                        "округлённый до bfloat16; без любого из них набор "
                        "развилок не RecurrentGemma");
  LLM_CHECK_MSG(!shape.qk_norm && !shape.attention_output_gate &&
                    !shape.attention_sinks && !shape.mla() && !shape.dca() &&
                    !shape.mrope() && shape.moe_experts == 0 &&
                    shape.mtp_depth == 0 && shape.attn_logit_softcap == 0.0f &&
                    shape.rope_local_theta == 0.0f &&
                    shape.query_pre_attn_scalar == 0.0f &&
                    shape.rope_scaling == ops::RopeScaling::kNone,
                what << ": нормировка запросов с ключами, вентиль внимания, "
                        "стоки, MLA, DCA, M-RoPE, эксперты, MTP, предел оценок "
                        "внимания, свой масштаб, локальное основание и "
                        "растяжение позиций в описании RecurrentGemma "
                        "не выражаются");
  LLM_CHECK_MSG(shape.sliding_window > 0 && shape.sliding_window_period == 0 &&
                    shape.full_attention_layers == 0,
                what << ": у RecurrentGemma окно одно на все слои внимания");
  LLM_CHECK_MSG(shape.full_attention_period == 0
                    ? shape.linear_kind == nn::LinearKind::kDeltaRule
                    : shape.linear_kind == nn::LinearKind::kRgLru,
                what << ": рекуррентные слои RecurrentGemma — RG-LRU, и "
                        "других у неё нет");
  return Layout::kRecurrentGemma;
}

// Gemma 3n: раскладка только на чтение. Набор развилок задаёт сама
// конфигурация (validate); здесь — то, что нужно именно чтению.
Layout check_gemma3n(const nn::ModelConfig& shape, const char* what) {
  LLM_CHECK_MSG(shape.sliding_window > 0 && shape.sliding_window_period > 0 &&
                    shape.full_attention_layers == 0 &&
                    shape.rope_local_theta > 0.0f,
                what << ": у Gemma 3n окно задаётся периодом, и у слоёв с "
                        "окном своё основание поворота");
  return Layout::kGemma3n;
}

// Gemma 4 (плотные варианты и с экспертами). Набор развилок
// проверяет сама конфигурация (validate_gemma3n); здесь — то, что нужно
// чтению: окно задаётся периодом, у слоёв с окном своё основание поворота.
Layout check_gemma4(const nn::ModelConfig& shape, const char* what) {
  LLM_CHECK_MSG(shape.sliding_window > 0 && shape.sliding_window_period > 0 &&
                    shape.full_attention_layers == 0 &&
                    shape.rope_local_theta > 0.0f,
                what << ": у Gemma 4 окно задаётся периодом, и у слоёв с окном "
                        "своё основание поворота");
  return Layout::kGemma4;
}

Layout check_layout_core(const nn::ModelConfig& shape, const char* what) {
  if (shape.ple_residual || shape.layer_scalar) {
    return check_gemma4(shape, what);
  }
  if (shape.gemma3n()) {
    return check_gemma3n(shape, what);
  }
  // Признаки RecurrentGemma идут набором: любой из них — это её раскладка, а
  // полнота набора проверяется там.
  if (shape.ffn_bias || shape.attention_out_bias ||
      shape.embedding_multiplier_bf16 ||
      shape.linear_kind == nn::LinearKind::kRgLru) {
    return check_recurrent_gemma(shape, what);
  }
  // GeGLU — признак Gemma; все остальные раскладки читают только SwiGLU.
  if (shape.ffn == nn::FfnKind::kGeGlu) {
    return check_gemma(shape, what);
  }
  LLM_CHECK_MSG(shape.norm == nn::NormKind::kRmsNorm &&
                    shape.position == nn::PositionKind::kRope &&
                    shape.ffn == nn::FfnKind::kSwiGlu && !shape.post_norm,
                what << ": чужая раскладка описывает только RMS-нормировку, "
                        "поворот позиций, SwiGLU и нормировку ПЕРЕД подслоем");
  // Внимание со скрытым представлением — DeepSeek, а чтения и записи его
  // описания у нас пока нет: имена тензоров и раскладка отличаются от всех
  // выразимых семейств, и притвориться Llama значило бы описать другую
  // модель.
  LLM_CHECK_MSG(!shape.mla(),
                what << ": внимание со скрытым представлением (MLA) в чужой "
                        "раскладке пока не выражается");
  // Множитель эмбеддингов, масштаб внимания и локальное основание поворота —
  // особенности Gemma. Их семейства читаются отдельной раскладкой (check_gemma
  // выше), а в описании llama и qwen для них нет полей: молча отбросить их
  // значило бы записать другую модель.
  LLM_CHECK_MSG(!shape.scale_embeddings &&
                    shape.query_pre_attn_scalar == 0.0f &&
                    shape.rope_local_theta == 0.0f,
                what << ": множитель эмбеддингов, свой масштаб внимания и "
                        "локальное основание поворота — особенности Gemma, и "
                        "в описании llama и qwen их нет: молча отбросить их "
                        "значило бы описать другую модель");
  // Сэндвич — расположение Gemma 2 и 3. Дело не только в имени: у Gemma на
  // слой четыре нормировки, и post_attention_layernorm означает у неё ДРУГОЕ
  // место, чем у Llama (там это нормировка перед FFN). Записать сэндвич в
  // описание llama или qwen значило бы разложить четыре нормировки по именам,
  // рассчитанным на две.
  LLM_CHECK_MSG(!shape.sandwich_norm,
                what << ": сэндвич-нормировка — расположение Gemma, и в "
                        "описании llama и qwen она не выражается: там на слой "
                        "две нормировки, а у сэндвича четыре");
  // Пределы логитов — поля attn_logit_softcapping и final_logit_softcapping
  // класса Gemma2Config (configuration_gemma2.py:89-90). Ни у LlamaConfig, ни
  // у классов Qwen их нет, и чужой код, прочитав такой файл, посчитает
  // логиты без предела: модель заработает и будет отвечать не то. Молча
  // потерять предел хуже, чем отказать.
  LLM_CHECK_MSG(
      shape.attn_logit_softcap == 0.0f && shape.final_logit_softcap == 0.0f,
      what << ": мягкие пределы логитов — поля Gemma 2, и в "
              "описании llama и qwen их негде назвать");
  // Стоки — параметр GPT-OSS, и дело тут не в поле описания, а в ВЕСАХ: на
  // каждый слой внимания приходится лишний тензор sinks, которого в раскладке
  // llama и qwen нет. Чужой код его просто не прочитает, а строка матрицы
  // внимания у него будет нормирована на единицу — то есть модель посчитает
  // не то, что считали мы.
  LLM_CHECK_MSG(!shape.attention_sinks,
                what << ": стоки внимания — параметр GPT-OSS, и в раскладке "
                        "llama и qwen для них нет ни поля, ни тензора");

  const bool linear = shape.full_attention_period != 0;

  // Свободные члены у проекций — признак только Qwen2 и Qwen2.5, и ни с чем
  // другим он не сочетается: у Qwen3 и Qwen3.5 их нет вовсе
  // (configuration_qwen3.py:75, attention_bias = False).
  if (shape.attention_qkv_bias) {
    LLM_CHECK_MSG(!shape.qk_norm && !shape.zero_centered_norm &&
                      !shape.attention_output_gate && !linear,
                  what << ": свободные члены у проекций бывают у Qwen2 и "
                          "Qwen2.5, а там нет ни нормировки запросов с "
                          "ключами, ни нулевого центра веса, ни вентиля на "
                          "выходе внимания, ни линейных слоёв. Такого "
                          "сочетания чужая раскладка не выражает");
    return check_rest(shape, Layout::kQwen2, what);
  }

  // Llama: ни одного из признаков и никаких линейных слоёв.
  if (!shape.qk_norm && !shape.zero_centered_norm &&
      !shape.attention_output_gate && !linear) {
    return check_rest(shape, Layout::kLlama, what);
  }
  // Qwen3: только нормировка запросов с ключами. Нормировка там обычная, с
  // весом от единицы, и линейных слоёв не бывает.
  if (shape.qk_norm && !shape.zero_centered_norm &&
      !shape.attention_output_gate && !linear) {
    return check_rest(shape, Layout::kQwen3, what);
  }
  // Qwen3.5: все три признака. Линейные слои при этом могут быть, а могут и
  // не быть — схема слоёв записывается отдельно, списком.
  if (shape.qk_norm && shape.zero_centered_norm &&
      shape.attention_output_gate) {
    return check_rest(shape, Layout::kQwen35, what);
  }

  LLM_CHECK_MSG(
      false,
      what << ": набор развилок чужая раскладка не выражает. Нормировка "
              "запросов с ключами "
           << (shape.qk_norm ? "есть" : "нет") << ", нулевой центр веса "
           << (shape.zero_centered_norm ? "есть" : "нет")
           << ", вентиль на "
              "выходе внимания "
           << (shape.attention_output_gate ? "есть" : "нет")
           << ", линейные слои " << (linear ? "есть" : "нет")
           << ". Эти признаки в чужом файле не записаны и следуют из одного "
              "слова model_type, то есть наборами: пусто — llama, свободные "
              "члены у проекций — qwen2, одна нормировка запросов — qwen3, "
              "все три — qwen3_5_text. Прочие наборы записать нечем, и "
              "прочитав такой файл, мы получили бы не ту модель, которую "
              "записывали");
  return Layout::kLlama;
}

// Раскладка модели и допустимость модулей MTP в ней. Модули MTP читаются и
// пишутся только у Qwen3.5 (под префиксом mtp, как у vLLM: qwen3_5_mtp.py) и у
// DeepSeek в отдельной раскладке MLA; у остальных семейств им негде лежать, а
// молча выбросить их значило бы отдать модель без того, что она обучала.
Layout check_layout(const nn::ModelConfig& shape, const char* what) {
  const Layout layout = check_layout_core(shape, what);
  LLM_CHECK_MSG(shape.dca_chunk_size == 0 || layout == Layout::kQwen2 ||
                    layout == Layout::kQwen3,
                what << ": двойное чанковое внимание записывается только в "
                        "описании qwen2 и qwen3 (dual_chunk_attention_config); "
                        "у прочих семейств для него нет поля");
  LLM_CHECK_MSG(shape.mtp_depth == 0 || layout == Layout::kQwen35,
                what << ": модули MTP в чужой раскладке выражаются только у "
                        "Qwen3.5 (и у DeepSeek, отдельно): у прочих "
                        "семейств для них нет ни поля, ни тензоров");
  return layout;
}

// Сколько первых координат головы поворачивается. Ноль в поле означает всю
// голову, и раскрыть его нужно здесь: перестановке нужно конкретное число.
int64_t rotary_width(const nn::ModelConfig& shape) {
  return shape.rope_rotary_dim != 0 ? shape.rope_rotary_dim : shape.head_dim();
}

// Сколько строк матрицы запросов приходится на одну голову. При вентиле на
// выходе внимания за запросом головы идёт её вентиль, то есть вдвое больше.
int64_t query_stride(const nn::ModelConfig& shape) {
  return shape.head_dim() * (shape.attention_output_gate ? 2 : 1);
}

// Вес свёрстки по времени: у них Conv1d с группами по числу каналов, и вес
// лежит как (каналы, 1, окно) — средняя ось это in_channels / groups, то есть
// единица. У нас (каналы, окно).
//
// Порядок отводов при этом НЕ переворачивается, и это проверено чтением обеих
// сторон: Conv1d в torch считает корреляцию, при padding = kernel - 1 и срезе
// первых seq выходов позиция выходит t - (kernel - 1) + j, то есть последний
// отвод умножает текущую позицию. У нас ровно та же формула
// (ops/causal_conv.cpp:89).
Tensor conv_to_rows(const Tensor& input, const std::string& name) {
  LLM_CHECK_MSG(input.rank() == 3 && input.dim(1) == 1,
                "у " << name << " форма " << input.shape()
                     << ", а ждали (каналы, 1, окно)");
  return input.contiguous().reshape(Shape({input.dim(0), input.dim(2)}));
}

Tensor rows_to_conv(const Tensor& input) {
  LLM_CHECK_EQ(input.rank(), 2);
  return input.contiguous().reshape(Shape({input.dim(0), 1, input.dim(1)}));
}

// Вектор, индексированный выходным каналом, переставляется ТАК ЖЕ, как строки
// самой проекции. Это не перестраховка, и таких векторов два вида.
//
// Вес нормировки запросов или ключей: нормировка поэлементная, элемент веса с
// номером i умножает канал головы с номером i. Строки проекции мы
// переставили, значит каналы нашего запроса лежат в другом порядке, чем у
// них, — и неперестановленный вес умножал бы не те каналы. Масштаб нормировки
// от перестановки при этом НЕ зависит (сумма квадратов одна и та же), поэтому
// ошибка здесь ничего видимого не ломает: модель работает и считает не то.
//
// Свободный член проекции: он прибавляется к выходному каналу с тем же
// номером, то есть ровно так же зависит от порядка каналов. Ловушка тут та же
// и столь же тихая: формы сойдутся при любой перестановке.
//
// И тот и другой случай круговая проверка НЕ ловит: перестановка идёт одной и
// той же функцией при записи и при чтении, и её пропуск сокращается. Поэтому
// на оба стоят отдельные проверки против ожидаемого, выписанного в тесте.
Tensor permute_channel_vector(const Tensor& input, int64_t heads,
                              int64_t head_stride, int64_t rotary,
                              bool to_pairs) {
  LLM_CHECK_EQ(input.rank(), 1);
  const int64_t width = input.dim(0);
  LLM_CHECK_EQ(width, heads * head_stride);
  const Tensor column = input.contiguous().reshape(Shape({width, 1}));
  const Tensor moved =
      to_pairs ? halves_to_pairs(column, heads, head_stride, rotary)
               : pairs_to_halves(column, heads, head_stride, rotary);
  return moved.contiguous().reshape(Shape({width}));
}

// Вес нормировки: он один на все головы и вентиля не касается — у них
// нормировка стоит ПОСЛЕ разделения на запрос и вентиль
// (modeling_qwen3_5.py:863-868). Отсюда одна голова шагом во всю длину.
Tensor permute_norm_weight(const Tensor& input, int64_t rotary, bool to_pairs) {
  return permute_channel_vector(input, 1, input.dim(0), rotary, to_pairs);
}

// Строки матрицы в заданном порядке: строка i результата — строка rows[i]
// исходной. Нужна слитым проекциям Qwen3-Next, где выходные каналы перемешаны
// по группам.
Tensor gather_rows(const Tensor& input, const std::vector<int64_t>& rows,
                   const std::string& name) {
  LLM_CHECK_MSG(input.rank() == 2, name << ": ждали матрицу");
  const int64_t columns = input.dim(1);
  const Tensor source = input.contiguous();
  Tensor out = Tensor::uninitialized(
      Shape({static_cast<int64_t>(rows.size()), columns}));
  for (std::size_t i = 0; i < rows.size(); ++i) {
    LLM_CHECK_MSG(rows[i] >= 0 && rows[i] < input.dim(0),
                  name << ": строка " << rows[i] << " вне матрицы из "
                       << input.dim(0) << " строк");
    for (int64_t c = 0; c < columns; ++c) {
      out(static_cast<int64_t>(i), c) = source(rows[i], c);
    }
  }
  return out;
}

// Имена чужой стороны. Собраны в одном месте не ради краткости: приставка
// слоя линейного внимания у них другая, чем у полного, и перепутать их значит
// получить «нет такого тензора» в лучшем случае и чужой тензор в худшем.
struct LinearNames {
  const char* theirs;
  const char* ours;
};

const LinearNames kLinearTransposed[] = {
    {"in_proj_qkv.weight", "qkv.weight"}, {"in_proj_z.weight", "gate.weight"},
    {"in_proj_b.weight", "beta.weight"},  {"in_proj_a.weight", "decay.weight"},
    {"out_proj.weight", "output.weight"},
};

const LinearNames kLinearPlain[] = {
    {"dt_bias", "decay_bias"},
    {"A_log", "decay_log"},
    {"norm.weight", "norm"},
};

// Три матрицы FFN. Имена одни и те же у плотного слоя, у эксперта и у общего
// эксперта — различаются только приставки, — поэтому выписаны однажды.
const LinearNames kFfnMatrices[] = {
    {"gate_proj.weight", "gate.weight"},
    {"up_proj.weight", "up.weight"},
    {"down_proj.weight", "down.weight"},
};

// Приставка эксперта с номером expert у них.
std::string expert_prefix(int64_t expert) {
  std::ostringstream out;
  out << "experts." << expert << ".";
  return out.str();
}

// И у нас.
std::string our_expert_prefix(int64_t expert) {
  std::ostringstream out;
  out << "expert" << expert << ".";
  return out.str();
}

}  // namespace

namespace {

bool starts_with(const std::string& text, const char* prefix) {
  return text.compare(0, std::string(prefix).size(), prefix) == 0;
}

bool is_vision_tensor(const std::string& name) {
  // Зрительные и звуковые башни: Qwen-VL держит visual, Gemma 3n — свои башни
  // и эмбеддеры мультимодальных токенов рядом с языковой моделью.
  return starts_with(name, "visual.") || starts_with(name, "model.visual.") ||
         starts_with(name, "model.vision_tower.") ||
         starts_with(name, "model.model.vision_tower.") ||
         starts_with(name, "model.model.multi_modal_projector.") ||
         starts_with(name, "vision_tower.") ||
         starts_with(name, "multi_modal_projector.") ||
         starts_with(name, "model.multi_modal_projector.") ||
         starts_with(name, "model.audio_tower.") ||
         starts_with(name, "model.embed_vision.") ||
         starts_with(name, "model.embed_audio.") ||
         // DeepSeek-VL: SigLIP, выравниватель и (у гибридной) SAM.
         starts_with(name, "model.vision_model.") ||
         starts_with(name, "model.aligner.") ||
         starts_with(name, "model.high_res_vision_") ||
         // Прежняя выкладка — без model. у башен.
         starts_with(name, "vision_model.") || starts_with(name, "aligner.") ||
         starts_with(name, "high_res_vision_");
}

}  // namespace

HfImportReport import_hf_weights(const SafeTensors& file,
                                 const HfConfig& config, nn::Model* model) {
  LLM_CHECK(model != nullptr);
  if (config.quant.method == QuantMethod::kGptq ||
      config.quant.method == QuantMethod::kAwq) {
    // Упакованные целые GPTQ/AWQ: вместо каждой тройки qweight/qzeros/scales
    // читатель видит обычную матрицу <имя>.weight (формы «выход, вход»),
    // которая разворачивается при чтении, по одной за раз.
    const SafeTensors view = quantized_view(file, config.quant);
    HfConfig plain = config;
    plain.quant = QuantInfo();
    return import_hf_weights(view, plain, model);
  }
  if (!file.has("model.embed_tokens.weight") &&
      file.has("embed_tokens.weight")) {
    // Базовая модель без головы (Gemma3TextModel у EmbeddingGemma, LlamaModel):
    // transformers сохраняет её без приставки model., и tied-эмбеддинг у неё
    // единственный. Приставка возвращается, голова lm_head имя не меняет.
    const SafeTensors view =
        file.with_names([](const std::string& name) -> std::string {
          return starts_with(name, "lm_head.") ? name : "model." + name;
        });
    return import_hf_weights(view, config, model);
  }
  if (config.vision_wrapper) {
    // Файл модели с изображениями. Текстовая часть названа
    // model.language_model.X (выкладка нынешнего transformers: Qwen2VLModel
    // держит visual и language_model, modeling_qwen2_vl.py:835-836) либо
    // model.X (прежние файлы; их приводит к новому виду правило
    // Qwen2VLForConditionalGeneration в conversion_mapping.py: «^model(?!\.(
    // language_model|visual))» -> model.language_model). Рядом лежат visual.* /
    // model.visual.* — зрительная башня, которой у нас нет. Головы lm_head
    // имя в обеих выкладках одно.
    const SafeTensors view =
        file.with_names([](const std::string& name) -> std::string {
          // ShieldGemma 2: ShieldGemma2ForImageClassification держит
          // Gemma3ForConditionalGeneration в поле model, поэтому у всех имён
          // ещё одно model. спереди (modeling_shieldgemma2.py, прочитан).
          if (starts_with(name, "model.model.language_model.")) {
            return "model." +
                   name.substr(
                       std::string("model.model.language_model.").size());
          }
          if (starts_with(name, "model.lm_head.")) {
            return "lm_head." +
                   name.substr(std::string("model.lm_head.").size());
          }
          if (starts_with(name, "model.language_model.")) {
            return "model." +
                   name.substr(std::string("model.language_model.").size());
          }
          // Прежняя выкладка многомодальной Gemma 3: текст — вложенный
          // Gemma3ForCausalLM под language_model. (model.X и lm_head.X внутри).
          if (starts_with(name, "language_model.model.")) {
            return "model." +
                   name.substr(std::string("language_model.model.").size());
          }
          if (starts_with(name, "language_model.lm_head.")) {
            return "lm_head." +
                   name.substr(std::string("language_model.lm_head.").size());
          }
          return name;
        });
    HfConfig plain = config;
    plain.vision_wrapper = false;
    HfImportReport report = import_hf_weights(view, plain, model);
    std::vector<std::string> rest;
    for (std::size_t i = 0; i < report.unused.size(); ++i) {
      if (is_vision_tensor(report.unused[i])) {
        ++report.vision_skipped;
      } else {
        rest.push_back(report.unused[i]);
      }
    }
    report.unused = rest;
    return report;
  }
  const nn::ModelConfig& shape = model->config();
  // У DeepSeek своя раскладка имён (внимание со скрытым представлением), и
  // общая проверка семейств её отвергает: она описывает только выразимое в
  // обе стороны, а запись DeepSeek не написана. Чтение — отдельно.
  if (config.fused_linear_projections) {
    // Qwen3-Next: модель та же, что у Qwen3.5 (признаки те же), но описание
    // другое — с шагом разреженных слоёв, нормой весов роутера и широким
    // плотным FFN, — и общая проверка «набор признаков = семейство» её
    // отвергла бы. Здесь проверяется только то, что читать умеем.
    LLM_CHECK_MSG(
        shape.qk_norm && shape.zero_centered_norm &&
            shape.attention_output_gate && shape.full_attention_period != 0 &&
            !shape.mla() && !shape.dca() && !shape.mrope() &&
            shape.sliding_window == 0 && !shape.moe_sigmoid_router &&
            shape.moe_groups == 0 && shape.moe_shared_hidden > 0 &&
            shape.moe_shared_gate,
        "чтение весов: модель не того вида, что Qwen3-Next (нужны вентиль, "
        "нулевой центр, линейные слои и общий эксперт с вентилем, без MLA, "
        "DCA и окна)");
    LLM_CHECK_MSG(shape.linear_v_heads() % shape.linear_k_heads() == 0,
                  "чтение весов: голов значений "
                      << shape.linear_v_heads() << " не кратно голов ключей "
                      << shape.linear_k_heads()
                      << ": проекции Qwen3-Next слиты по группам ключей");
  } else if (!shape.mla()) {
    check_layout(shape, "чтение весов");
  }
  LLM_CHECK_MSG(shape.vocab_size == config.model.vocab_size &&
                    shape.d_model == config.model.d_model &&
                    shape.n_layers == config.model.n_layers &&
                    shape.n_heads == config.model.n_heads &&
                    shape.n_kv_heads == config.model.n_kv_heads &&
                    shape.ffn_hidden == config.model.ffn_hidden,
                "модель создана не по тому config.json");
  // Развилки сверяются отдельно от размеров, и это не перестраховка. Модель,
  // собранная без вентиля, и описание, в котором вентиль есть, совпадут по
  // всем размерам, кроме ширины проекции запросов, — а она как раз и
  // не сверяется выше.
  LLM_CHECK_MSG(
      shape.qk_norm == config.model.qk_norm &&
          shape.zero_centered_norm == config.model.zero_centered_norm &&
          shape.attention_output_gate == config.model.attention_output_gate &&
          shape.full_attention_period == config.model.full_attention_period &&
          shape.rope_rotary_dim == config.model.rope_rotary_dim &&
          shape.attention_qkv_bias == config.model.attention_qkv_bias &&
          shape.altup_inputs == config.model.altup_inputs &&
          shape.altup_correct_scale == config.model.altup_correct_scale &&
          shape.laurel_rank == config.model.laurel_rank &&
          shape.per_layer_dim == config.model.per_layer_dim &&
          shape.per_layer_vocab == config.model.per_layer_vocab &&
          shape.kv_shared_layers == config.model.kv_shared_layers &&
          shape.value_norm == config.model.value_norm &&
          shape.ffn_hidden_layers == config.model.ffn_hidden_layers &&
          shape.activation_sparsity == config.model.activation_sparsity &&
          shape.attention_out_bias == config.model.attention_out_bias &&
          shape.ffn_bias == config.model.ffn_bias &&
          shape.embedding_multiplier_bf16 ==
              config.model.embedding_multiplier_bf16 &&
          shape.linear_kind == config.model.linear_kind &&
          shape.lru_width == config.model.lru_width &&
          shape.sliding_window == config.model.sliding_window &&
          shape.full_attention_layers == config.model.full_attention_layers &&
          shape.moe_experts == config.model.moe_experts &&
          shape.moe_experts_per_token == config.model.moe_experts_per_token &&
          shape.moe_hidden == config.model.moe_hidden &&
          shape.moe_shared_hidden == config.model.moe_shared_hidden &&
          shape.moe_period == config.model.moe_period &&
          shape.moe_normalize_weights == config.model.moe_normalize_weights &&
          shape.mtp_depth == config.model.mtp_depth &&
          shape.dca_chunk_size == config.model.dca_chunk_size &&
          shape.dca_local_size == config.model.dca_local_size &&
          shape.mrope_time == config.model.mrope_time &&
          shape.mrope_height == config.model.mrope_height &&
          shape.mrope_width == config.model.mrope_width &&
          shape.mrope_interleaved == config.model.mrope_interleaved &&
          shape.moe_first_dense == config.model.moe_first_dense &&
          shape.moe_sigmoid_router == config.model.moe_sigmoid_router &&
          shape.moe_groups == config.model.moe_groups &&
          shape.moe_top_groups == config.model.moe_top_groups &&
          shape.moe_group_score_max == config.model.moe_group_score_max &&
          shape.moe_routed_scale == config.model.moe_routed_scale &&
          shape.moe_shared_gate == config.model.moe_shared_gate &&
          shape.mla_kv_rank == config.model.mla_kv_rank &&
          shape.mla_q_rank == config.model.mla_q_rank &&
          shape.mla_nope_dim == config.model.mla_nope_dim &&
          shape.mla_rope_dim == config.model.mla_rope_dim &&
          shape.mla_value_dim == config.model.mla_value_dim &&
          shape.mla_score_multiplier == config.model.mla_score_multiplier &&
          shape.dsa_topk == config.model.dsa_topk &&
          shape.dsa_heads == config.model.dsa_heads &&
          shape.dsa_head_dim == config.model.dsa_head_dim,
      "модель собрана с другими развилками, чем описано в "
      "config.json");
  if (shape.full_attention_period != 0) {
    LLM_CHECK_MSG(
        shape.linear_k_heads() == config.model.linear_k_heads() &&
            shape.linear_v_heads() == config.model.linear_v_heads() &&
            shape.linear_k_head_dim() == config.model.linear_k_head_dim() &&
            shape.linear_v_head_dim() == config.model.linear_v_head_dim() &&
            shape.linear_conv_kernel == config.model.linear_conv_kernel,
        "размерности линейного внимания в модели и в config.json расходятся");
  }

  // Блочные масштабы FP8. Тензор в файле, помеченный F8_E4M3, — это значения
  // без масштаба, и настоящий вес — значение, умноженное на масштаб своего
  // блока из тензора <имя>_scale_inv формы (ceil(строк / B0), ceil(столбцов /
  // B1)). Раскладка известна по памяти о файлах DeepSeek, исходник их
  // собственного разворачивания (weight_dequant) мы не читали. Масштаб лежит
  // тем же именем с суффиксом, а не рядом по номеру, поэтому его отсутствие —
  // отказ с именем, а не чтение чужого тензора.
  const bool blocks_known =
      config.fp8_block_rows > 0 && config.fp8_block_cols > 0;

  // Слоты, а не parameters(): у модели kInt8Only float-весов нет, и каждая
  // линейная матрица, прочитанная ниже, квантуется сразу, не успев стать
  // float-копией модели.
  std::vector<nn::NamedParameter> parameters = model->weight_slots();
  HfImportReport report;
  std::vector<std::string> used;

  // Голова и число повёрнутых координат — свои у каждого слоя Gemma 4
  // (глобальные слои шире), поэтому это переменные, которые import_block
  // выставляет на слой; лямбды ниже читают их по ссылке.
  int64_t head_dim = shape.head_dim();
  int64_t rotary = rotary_width(shape);

  // Два способа переноса, которыми описывается почти всё: с
  // транспонированием (линейный слой) и как есть (вектор или таблица строк).
  // Тензор в float, с развёрнутыми блочными масштабами, если он в FP8. Масштабы
  // отмечаются использованными, чтобы не попасть в report.unused.
  const auto is_fp8 = [&](const std::string& name) {
    return file.dtype(name) == SafeDtype::kF8E4M3;
  };
  const auto read_float = [&](const std::string& name) -> Tensor {
    const Tensor value = file.read(name);
    if (!is_fp8(name)) {
      return value;
    }
    LLM_CHECK_MSG(blocks_known,
                  name << ": тензор в F8_E4M3, а в config.json нет "
                          "quantization_config с weight_block_size — чем "
                          "умножать, неизвестно");
    const std::string scale_name = name + "_scale_inv";
    LLM_CHECK_MSG(file.has(scale_name),
                  name << ": тензор в F8_E4M3, а масштабов " << scale_name
                       << " в файле нет");
    used.push_back(scale_name);
    return dequantize_blocks(value, file.read(scale_name),
                             config.fp8_block_rows, config.fp8_block_cols,
                             name);
  };
  const auto transposed = [&](const std::string& from, const std::string& to) {
    const nn::NamedParameter* slot = find_parameter(&parameters, to);
    // Порционное чтение строк масштабов не знает, поэтому FP8 идёт целиком.
    if (slot->is_quantized() && !slot->rows && !is_fp8(from)) {
      stream_rows_into(file, from, slot, &report.values_copied);
      used.push_back(from);
      return;
    }
    const Tensor value = read_float(from);
    copy_into(transpose_matrix(value), slot, from, &report.values_copied);
    used.push_back(from);
  };
  const auto plain = [&](const std::string& from, const std::string& to) {
    const nn::NamedParameter* slot = find_parameter(&parameters, to);
    if (slot->is_quantized() && slot->rows && !is_fp8(from)) {
      stream_rows_into(file, from, slot, &report.values_copied);
      used.push_back(from);
      return;
    }
    const Tensor value = read_float(from);
    copy_into(value, slot, from, &report.values_copied);
    used.push_back(from);
  };
  // Перестановка каналов, потом транспонирование. Порядок важен: перестановка
  // описана в терминах строк исходной матрицы, то есть выходных каналов.
  const auto rotated = [&](const std::string& from, const std::string& to,
                           int64_t heads, int64_t stride) {
    const nn::NamedParameter* target = find_parameter(&parameters, to);
    if (target->quantized4 != nullptr && !target->rows &&
        file.has_q4_rows(from)) {
      // Строки файла — выходные каналы — это столбцы четырёхразрядного
      // хранилища, а перестановка каналов переставляет их целиком: блоки
      // остаются нетронутыми. Номера строк-источников получаются той же
      // halves_to_pairs, что и для float, применённой к столбцу номеров.
      const int64_t count = target->width;
      LLM_CHECK_MSG(shape_in_file(file, from) ==
                        std::vector<int64_t>({count, target->depth}),
                    from << ": форма в файле не (" << count << ", "
                         << target->depth << ") — слоту " << target->name);
      Tensor numbers = Tensor::uninitialized(Shape({count, 1}));
      for (int64_t i = 0; i < count; ++i) {
        numbers(i, 0) = static_cast<float>(i);
      }
      const Tensor source_rows =
          halves_to_pairs(numbers, heads, stride, rotary);
      const Int4Weights whole = file.read_q4_rows(from, 0, count);
      const int64_t row_bytes = int4_row_bytes(whole.depth);
      const int64_t blocks = quant_blocks(whole.depth);
      Int4Weights ordered = allocate_int4_weights(whole.depth, whole.width);
      for (int64_t i = 0; i < count; ++i) {
        const int64_t from_row = static_cast<int64_t>(source_rows(i, 0));
        std::copy(whole.values.begin() + from_row * row_bytes,
                  whole.values.begin() + (from_row + 1) * row_bytes,
                  ordered.values.begin() + i * row_bytes);
        std::copy(whole.scales.begin() + from_row * blocks,
                  whole.scales.begin() + (from_row + 1) * blocks,
                  ordered.scales.begin() + i * blocks);
      }
      nn::begin_weight_rows(*target);
      nn::assign_int4_columns(*target, 0, ordered, from);
      report.values_copied += count * target->depth;
      used.push_back(from);
      return;
    }
    const Tensor value = file.read(from);
    copy_into(transpose_matrix(halves_to_pairs(value, heads, stride, rotary)),
              find_parameter(&parameters, to), from, &report.values_copied);
    used.push_back(from);
  };

  // Эмбеддинги: (vocab, hidden) у них, (vocab, d_model) у нас — совпадает.
  // Это единственная матрица, которую не надо транспонировать: она не
  // линейный слой, а таблица строк.
  plain("model.embed_tokens.weight", "token_embedding");

  // Эксперты тремя-четырьмя 3-мерными тензорами без суффикса .weight:
  // gate_up_proj (эксперты, 2 * ширина, d) — вентиль первой половиной строк,
  // «вверх» второй (chunk(2)), down_proj (эксперты, d, ширина); у нас —
  // отдельные Mlp.
  const auto import_fused_experts = [&](const std::string& fused_name,
                                        const std::string& down_name,
                                        const std::string& to) {
    const int64_t count = shape.moe_experts;
    const int64_t width = shape.moe_hidden;
    const int64_t d = shape.d_model;
    const Tensor fused = read_float(fused_name).contiguous();
    const Tensor down = read_float(down_name).contiguous();
    LLM_CHECK_MSG(fused.rank() == 3 && fused.dim(0) == count &&
                      fused.dim(1) == 2 * width && fused.dim(2) == d,
                  fused_name << ": форма " << fused.shape() << ", а ждали ("
                             << count << ", " << 2 * width << ", " << d << ")");
    LLM_CHECK_MSG(down.rank() == 3 && down.dim(0) == count &&
                      down.dim(1) == d && down.dim(2) == width,
                  down_name << ": форма " << down.shape() << ", а ждали ("
                            << count << ", " << d << ", " << width << ")");
    for (int64_t expert = 0; expert < count; ++expert) {
      Tensor gate = Tensor::uninitialized(Shape({d, width}));
      Tensor up = Tensor::uninitialized(Shape({d, width}));
      Tensor out = Tensor::uninitialized(Shape({width, d}));
      for (int64_t i = 0; i < width; ++i) {
        for (int64_t j = 0; j < d; ++j) {
          gate(j, i) = fused(expert, i, j);
          up(j, i) = fused(expert, width + i, j);
          out(i, j) = down(expert, j, i);
        }
      }
      const std::string one = to + our_expert_prefix(expert);
      copy_into(gate, find_parameter(&parameters, one + "gate.weight"),
                fused_name, &report.values_copied);
      copy_into(up, find_parameter(&parameters, one + "up.weight"), fused_name,
                &report.values_copied);
      copy_into(out, find_parameter(&parameters, one + "down.weight"),
                down_name, &report.values_copied);
    }
    used.push_back(fused_name);
    used.push_back(down_name);
  };

  // Блок слоя: нормировки, внимание, FFN. Вынесен в функцию, потому что тот же
  // набор тензоров лежит и у основных слоёв, и у блока модуля MTP — под другим
  // префиксом и с другим номером слоя для выбора плотного/разреженного FFN.
  const auto import_block = [&](const std::string& source,
                                const std::string& target, nn::LayerKind kind,
                                bool sparse, int64_t layer_index) {
    // Слой Gemma 3n с общим KV ключей и значений в модели не имеет; в файле
    // их тензоры лежат, и остаются невостребованными (report.unused).
    const bool borrows_kv =
        layer_index >= 0 && shape.layer_shares_kv(layer_index);
    // Конфигурация слоя: у глобальных слоёв Gemma 4 своя голова и свои головы
    // ключей. Перестановка «половинки -> пары» у них всегда на всю голову, даже
    // при повороте части координат: у HF пара канала i — канал i + D/2, а
    // частичный («proportional») поворот лишь обнуляет частоты хвоста.
    const nn::ModelConfig layer_shape =
        layer_index >= 0 ? shape.for_layer(layer_index) : shape;
    head_dim = layer_shape.head_dim();
    rotary = (shape.rope_global_fraction > 0.0f && layer_index >= 0 &&
              shape.layer_is_global(layer_index))
                 ? head_dim
                 : rotary_width(layer_shape);
    // У RecurrentGemma другие имена (temporal_pre_norm, temporal_block,
    // channel_pre_norm, mlp_block, final_norm): modeling_recurrent_gemma.py,
    // RecurrentGemmaDecoderLayer. Признак один на всю модель.
    const bool rg = shape.ffn_bias;
    // Нормировки подслоёв стоят у слоя любого вида и зовутся одинаково.
    plain(source + (rg ? "temporal_pre_norm.weight" : "input_layernorm.weight"),
          target + "attention_norm.weight");

    if (kind == nn::LayerKind::kLinearAttention && rg) {
      // Рекуррентный блок: RecurrentGemmaRecurrentBlock и RecurrentGemmaRglru.
      // Матрицы линейных слоёв лежат как (выход, вход) и транспонируются;
      // свёртка — Conv1d по каналам, вес (каналы, 1, окно), как у линейного
      // внимания; гейты — (блоки, вход, выход) и совпадают с нашими как есть
      // (baddbmm(bias, x, weight) у них, matmul(x, weight) у нас).
      const std::string from = source + "temporal_block.";
      const std::string to = target + "recurrent.";
      const char* const projections[3] = {"linear_y", "linear_x", "linear_out"};
      for (int i = 0; i < 3; ++i) {
        transposed(from + projections[i] + ".weight",
                   to + projections[i] + ".weight");
        plain(from + projections[i] + ".bias", to + projections[i] + ".bias");
      }
      const std::string conv = from + "conv_1d.weight";
      copy_into(conv_to_rows(file.read(conv), conv),
                find_parameter(&parameters, to + "conv"), conv,
                &report.values_copied);
      used.push_back(conv);
      plain(from + "conv_1d.bias", to + "conv_bias");
      const char* const gates[5][2] = {
          {"rg_lru.input_gate_weight", "input_gate"},
          {"rg_lru.input_gate_bias", "input_gate_bias"},
          {"rg_lru.recurrent_gate_weight", "recurrent_gate"},
          {"rg_lru.recurrent_gate_bias", "recurrent_gate_bias"},
          {"rg_lru.recurrent_param", "recurrent_param"}};
      for (int i = 0; i < 5; ++i) {
        plain(from + gates[i][0], to + gates[i][1]);
      }
    } else if (kind == nn::LayerKind::kLinearAttention) {
      const std::string from = source + "linear_attn.";
      const std::string to = target + "linear_attention.";
      if (config.fused_linear_projections) {
        // Слитые проекции Qwen3-Next. fix_query_key_value_ordering
        // (modeling_qwen3_next.py:~690): выход in_proj_qkvz режется на группы
        // по числу голов ключей, в группе подряд идут q (head_k_dim), k
        // (head_k_dim), v и z (по голов-значений/групп * head_v_dim каждый);
        // in_proj_ba — на те же группы, в каждой b, затем a (по
        // голов-значений/групп). Наши матрицы раздельные: qkv — все q, все k,
        // все v подряд, как у Qwen3.5, и отдельно z, b, a, с головами в
        // естественном порядке (группа * голов-в-группе + номер).
        const int64_t groups = shape.linear_k_heads();
        const int64_t per_group = shape.linear_v_heads() / groups;
        const int64_t dk = shape.linear_k_head_dim();
        const int64_t dv = shape.linear_v_head_dim();
        const int64_t block = 2 * dk + 2 * per_group * dv;
        std::vector<int64_t> qkv_rows;
        std::vector<int64_t> z_rows;
        for (int64_t g = 0; g < groups; ++g) {
          for (int64_t i = 0; i < dk; ++i) {
            qkv_rows.push_back(g * block + i);
          }
        }
        for (int64_t g = 0; g < groups; ++g) {
          for (int64_t i = 0; i < dk; ++i) {
            qkv_rows.push_back(g * block + dk + i);
          }
        }
        for (int64_t g = 0; g < groups; ++g) {
          for (int64_t i = 0; i < per_group * dv; ++i) {
            qkv_rows.push_back(g * block + 2 * dk + i);
            z_rows.push_back(g * block + 2 * dk + per_group * dv + i);
          }
        }
        std::vector<int64_t> beta_rows;
        std::vector<int64_t> decay_rows;
        for (int64_t g = 0; g < groups; ++g) {
          for (int64_t j = 0; j < per_group; ++j) {
            beta_rows.push_back(g * 2 * per_group + j);
            decay_rows.push_back(g * 2 * per_group + per_group + j);
          }
        }
        const std::string qkvz = from + "in_proj_qkvz.weight";
        const std::string ba = from + "in_proj_ba.weight";
        const Tensor qkvz_value = read_float(qkvz);
        const Tensor ba_value = read_float(ba);
        LLM_CHECK_MSG(
            qkvz_value.rank() == 2 && qkvz_value.dim(0) == groups * block &&
                ba_value.rank() == 2 &&
                ba_value.dim(0) == groups * 2 * per_group,
            from << ": слитые проекции формы " << qkvz_value.shape() << " и "
                 << ba_value.shape() << ", а по размерностям линейного "
                 << "внимания ждали " << groups * block << " и "
                 << groups * 2 * per_group << " строк");
        const struct {
          const Tensor* source;
          const std::string* name;
          const std::vector<int64_t>* rows;
          const char* ours;
        } pieces[4] = {{&qkvz_value, &qkvz, &qkv_rows, "qkv.weight"},
                       {&qkvz_value, &qkvz, &z_rows, "gate.weight"},
                       {&ba_value, &ba, &beta_rows, "beta.weight"},
                       {&ba_value, &ba, &decay_rows, "decay.weight"}};
        for (int i = 0; i < 4; ++i) {
          copy_into(transpose_matrix(gather_rows(
                        *pieces[i].source, *pieces[i].rows, *pieces[i].name)),
                    find_parameter(&parameters, to + pieces[i].ours),
                    *pieces[i].name, &report.values_copied);
        }
        used.push_back(qkvz);
        used.push_back(ba);
        transposed(from + "out_proj.weight", to + "output.weight");
      } else {
        for (std::size_t i = 0;
             i < sizeof(kLinearTransposed) / sizeof(kLinearTransposed[0]);
             ++i) {
          transposed(from + kLinearTransposed[i].theirs,
                     to + kLinearTransposed[i].ours);
        }
      }
      for (std::size_t i = 0;
           i < sizeof(kLinearPlain) / sizeof(kLinearPlain[0]); ++i) {
        plain(from + kLinearPlain[i].theirs, to + kLinearPlain[i].ours);
      }
      // Свёртка по времени: единственное место, где форма не просто
      // транспонируется.
      const std::string conv = from + "conv1d.weight";
      copy_into(conv_to_rows(file.read(conv), conv),
                find_parameter(&parameters, to + "conv"), conv,
                &report.values_copied);
      used.push_back(conv);
    } else if (shape.mla()) {
      // Имена и порядок — modeling_deepseek_v3.py:~330-370
      // (DeepseekV3Attention). Перестановки каналов поворота не нужно:
      // чередование пар у них то же, что у нас (см. mla_* в ModelConfig), а
      // оценка зависит только от скалярного произведения, которое не меняется
      // от того, как переложены каналы поворота, пока они переложены у запроса
      // и ключа одинаково.
      const std::string from = source + "self_attn.";
      const std::string to = target + "attention.";
      if (shape.mla_q_rank > 0) {
        transposed(from + "q_a_proj.weight", to + "q_down.weight");
        plain(from + "q_a_layernorm.weight", to + "q_norm");
        transposed(from + "q_b_proj.weight", to + "q_up.weight");
      } else {
        transposed(from + "q_proj.weight", to + "query.weight");
      }
      transposed(from + "kv_a_proj_with_mqa.weight", to + "kv_down.weight");
      plain(from + "kv_a_layernorm.weight", to + "kv_norm");
      transposed(from + "kv_b_proj.weight", to + "kv_up.weight");
      transposed(from + "o_proj.weight", to + "output.weight");
      if (shape.dsa()) {
        // Индексатор DSA (DeepseekV32Indexer). Поворот у него «половинками»,
        // как у Llama, а наше ядро вращает соседние пары, поэтому первые
        // mla_rope_dim каналов каждой головы переставляются теми же функциями,
        // что и у Qwen, — в проекциях запроса и ключа и в весе со сдвигом
        // k_norm. Перестановка каналов не меняет ни скалярных произведений,
        // ни статистики LayerNorm, поэтому оценки остаются теми же.
        const int64_t rope = shape.mla_rope_dim;
        const std::string idx = from + "indexer.";
        const std::string idx_to = to + "indexer.";
        copy_into(transpose_matrix(halves_to_pairs(
                      read_float(idx + "wq_b.weight"), shape.dsa_heads,
                      shape.dsa_head_dim, rope)),
                  find_parameter(&parameters, idx_to + "wq_b.weight"),
                  idx + "wq_b.weight", &report.values_copied);
        used.push_back(idx + "wq_b.weight");
        copy_into(
            transpose_matrix(halves_to_pairs(read_float(idx + "wk.weight"), 1,
                                             shape.dsa_head_dim, rope)),
            find_parameter(&parameters, idx_to + "wk.weight"),
            idx + "wk.weight", &report.values_copied);
        used.push_back(idx + "wk.weight");
        const char* const norm_parts[2] = {"k_norm.weight", "k_norm.bias"};
        for (int part = 0; part < 2; ++part) {
          copy_into(permute_norm_weight(file.read(idx + norm_parts[part]), rope,
                                        true),
                    find_parameter(&parameters, idx_to + norm_parts[part]),
                    idx + norm_parts[part], &report.values_copied);
          used.push_back(idx + norm_parts[part]);
        }
        transposed(idx + "weights_proj.weight", idx_to + "weights_proj.weight");
      }
    } else {
      const std::string from = source + (rg ? "temporal_block." : "self_attn.");
      const std::string to = target + "attention.";
      // Запросы и ключи поворачиваются, значения и выходная проекция нет.
      rotated(from + "q_proj.weight", to + "query.weight", shape.n_heads,
              query_stride(layer_shape));
      if (!borrows_kv) {
        rotated(from + "k_proj.weight", to + "key.weight",
                layer_shape.n_kv_heads, head_dim);
        if (!layer_shape.attention_k_eq_v) {
          transposed(from + "v_proj.weight", to + "value.weight");
        }
      }
      if (layer_shape.attention_k_eq_v) {
        // Значение — выход k_proj до нормировки. У нас строки ключа
        // переставлены (половинки -> пары), а значит, переставлены и каналы
        // значения, и вход выходной проекции обязан быть переставлен так же:
        // наш канал j значения — канал pi(j) их значения. Перестановка строк
        // транспонированной матрицы — та же halves_to_pairs, по головам
        // запросов (значение повторяется на группу). У слоя с чужим KV
        // значения те же, что у слоя-источника, и перестановка та же.
        const std::string o_name = from + "o_proj.weight";
        copy_into(halves_to_pairs(transpose_matrix(read_float(o_name)),
                                  shape.n_heads, head_dim, head_dim),
                  find_parameter(&parameters, to + "output.weight"), o_name,
                  &report.values_copied);
        used.push_back(o_name);
      } else {
        transposed(from + "o_proj.weight", to + "output.weight");
      }
      if (shape.attention_out_bias) {
        plain(from + "o_proj.bias", to + "output.bias");
      }
      if (shape.attention_qkv_bias) {
        // Свободные члены запроса и ключа переставляются вместе со своими
        // строками, а у значения — нет: значения не вращаются вовсе, и
        // перестановка там испортила бы веса.
        const std::string q_bias = from + "q_proj.bias";
        copy_into(permute_channel_vector(file.read(q_bias), shape.n_heads,
                                         query_stride(shape), rotary, true),
                  find_parameter(&parameters, to + "query.bias"), q_bias,
                  &report.values_copied);
        used.push_back(q_bias);

        const std::string k_bias = from + "k_proj.bias";
        copy_into(permute_channel_vector(file.read(k_bias), shape.n_kv_heads,
                                         head_dim, rotary, true),
                  find_parameter(&parameters, to + "key.bias"), k_bias,
                  &report.values_copied);
        used.push_back(k_bias);

        plain(from + "v_proj.bias", to + "value.bias");
      }
      if (shape.qk_norm) {
        // Веса нормировок — векторы длины head_dim, и переставляются они
        // вместе со строками проекций; разбор стоит у permute_norm_weight.
        const std::string norms[2][2] = {
            {from + "q_norm.weight", to + "query_norm"},
            {from + "k_norm.weight", to + "key_norm"},
        };
        for (int i = 0; i < (borrows_kv ? 1 : 2); ++i) {
          copy_into(permute_norm_weight(file.read(norms[i][0]), rotary, true),
                    find_parameter(&parameters, norms[i][1]), norms[i][0],
                    &report.values_copied);
          used.push_back(norms[i][0]);
        }
      }
    }

    if (shape.sandwich_norm) {
      // У сэндвича (Gemma 2 и 3) имя post_attention_layernorm означает
      // нормировку ПОСЛЕ внимания, а нормировка перед FFN зовётся
      // pre_feedforward_layernorm — не то, что у Llama, где то же имя стоит
      // перед FFN. Подробности — в ModelConfig::sandwich_norm.
      plain(source + "post_attention_layernorm.weight",
            target + "attention_post_norm.weight");
      plain(source + "pre_feedforward_layernorm.weight",
            target + "mlp_norm.weight");
      plain(source + "post_feedforward_layernorm.weight",
            target + "mlp_post_norm.weight");
    } else {
      // У VaultGemma нормировка перед FFN зовётся так же, как у Gemma 2.
      plain(source + (rg ? "channel_pre_norm.weight"
                         : (is_vaultgemma(shape)
                                ? "pre_feedforward_layernorm.weight"
                                : "post_attention_layernorm.weight")),
            target + "mlp_norm.weight");
    }

    // FFN не зависит от вида смешивания позиций, но зависит от того,
    // разреженный он у этого слоя или плотный. В разнородном стеке бывают оба,
    // и имена у них разные: плотный лежит прямо в mlp, а у разреженного под
    // mlp оказываются роутер, эксперты и общий эксперт.
    const std::string mlp_from = source + (rg ? "mlp_block." : "mlp.");
    if (sparse && !shape.moe_gemma4) {
      const std::string mlp_to = target + "moe.";
      // Роутер у них зовётся gate, и это ловушка: gate_proj внутри эксперта —
      // совсем другая матрица, вентиль SwiGLU. Здесь именно роутер, матрица
      // (экспертов, d_model).
      transposed(mlp_from + "gate.weight", mlp_to + "router.weight");
      if (file.has(mlp_from + "experts.gate_up_proj")) {
        // Слитая выкладка (Qwen3-VL-MoE нынешнего transformers).
        import_fused_experts(mlp_from + "experts.gate_up_proj",
                             mlp_from + "experts.down_proj", mlp_to);
      } else {
        for (int64_t expert = 0; expert < shape.moe_experts; ++expert) {
          const std::string from = mlp_from + expert_prefix(expert);
          const std::string to = mlp_to + our_expert_prefix(expert);
          for (std::size_t i = 0;
               i < sizeof(kFfnMatrices) / sizeof(kFfnMatrices[0]); ++i) {
            transposed(from + kFfnMatrices[i].theirs,
                       to + kFfnMatrices[i].ours);
          }
        }
      }
      if (shape.moe_sigmoid_router) {
        // Сдвиг выбора экспертов (e_score_correction_bias): вектор длины
        // «экспертов», лежит рядом с весом роутера, у нас — router_bias.
        plain(mlp_from + "gate.e_score_correction_bias",
              mlp_to + "router_bias");
      }
      if (shape.moe_shared_hidden != 0) {
        // У DeepSeek общий эксперт во множественном числе (shared_experts) и
        // без вентиля; у Qwen — в единственном и с сигмоидным вентилем.
        const std::string shared_name =
            shape.mla() ? "shared_experts." : "shared_expert.";
        for (std::size_t i = 0;
             i < sizeof(kFfnMatrices) / sizeof(kFfnMatrices[0]); ++i) {
          transposed(mlp_from + shared_name + kFfnMatrices[i].theirs,
                     mlp_to + "shared." + kFfnMatrices[i].ours);
        }
        if (shape.moe_shared_gate) {
          // Сигмоидный вентиль общего эксперта: одно число на токен, матрица
          // (1, d_model) у них. Имя отличается от общего эксперта одной точкой,
          // и перепутать их легко — у нас разбор этого стоит у MoeMlp::collect.
          transposed(mlp_from + "shared_expert_gate.weight",
                     mlp_to + "shared_gate.weight");
        }
      }
    } else {
      for (std::size_t i = 0;
           i < sizeof(kFfnMatrices) / sizeof(kFfnMatrices[0]); ++i) {
        transposed(mlp_from + kFfnMatrices[i].theirs,
                   target + "mlp." + kFfnMatrices[i].ours);
        if (shape.ffn_bias) {
          // Свободный член лежит рядом: gate_proj.weight -> gate_proj.bias.
          const std::string theirs = kFfnMatrices[i].theirs;
          const std::string ours = kFfnMatrices[i].ours;
          plain(mlp_from + theirs.substr(0, theirs.size() - 6) + "bias",
                target + "mlp." + ours.substr(0, ours.size() - 6) + "bias");
        }
      }
    }

    if (sparse && shape.moe_gemma4) {
      // Блок экспертов Gemma 4 рядом с плотным FFN (Gemma4TextRouter,
      // Gemma4TextExperts): роутер — nn.Linear и два вектора; эксперты лежат
      // тремя-четырьмя 3-мерными тензорами без суффикса .weight: gate_up_proj
      // (эксперты, 2 * ширина, d) — вентиль первой половиной строк, «вверх»
      // второй (chunk(2)), down_proj (эксперты, d, ширина).
      const std::string to = target + "moe.";
      transposed(source + "router.proj.weight", to + "router.weight");
      plain(source + "router.scale", to + "router_scale");
      plain(source + "router.per_expert_scale", to + "expert_scale");
      plain(source + "post_feedforward_layernorm_1.weight",
            target + "mlp_post_norm_1.weight");
      plain(source + "pre_feedforward_layernorm_2.weight",
            target + "moe_pre_norm.weight");
      plain(source + "post_feedforward_layernorm_2.weight",
            target + "moe_post_norm.weight");
      import_fused_experts(source + "experts.gate_up_proj",
                           source + "experts.down_proj", to);
    }

    if (shape.ple_residual) {
      // Хвост слоя Gemma 4 (Gemma4TextDecoderLayer): вентиль, проекция и
      // нормировка входа по слою.
      transposed(source + "per_layer_input_gate.weight",
                 target + "per_layer_input_gate.weight");
      transposed(source + "per_layer_projection.weight",
                 target + "per_layer_projection.weight");
      plain(source + "post_per_layer_input_norm.weight",
            target + "post_per_layer_input_norm.weight");
    }
    if (shape.layer_scalar) {
      plain(source + "layer_scalar", target + "layer_scalar");
    }
    if (shape.gemma3n()) {
      // AltUp, LAuReL и вход по слою (Gemma3nTextDecoderLayer): имена класса.
      // Матрицы лежат как (выход, вход) и транспонируются, нормировки и масштаб
      // — как есть.
      const std::string to = target + "gemma3n.";
      plain(source + "altup.correct_output_scale", to + "correct_output_scale");
      transposed(source + "altup.correction_coefs.weight",
                 to + "correction.weight");
      transposed(source + "altup.prediction_coefs.weight",
                 to + "prediction.weight");
      transposed(source + "altup.modality_router.weight", to + "router.weight");
      plain(source + "altup.router_norm.weight", to + "router_norm.weight");
      transposed(source + "laurel.linear_left.weight",
                 to + "laurel_left.weight");
      transposed(source + "laurel.linear_right.weight",
                 to + "laurel_right.weight");
      plain(source + "laurel.post_laurel_norm.weight",
            to + "laurel_norm.weight");
      transposed(source + "per_layer_input_gate.weight",
                 to + "input_gate.weight");
      transposed(source + "per_layer_projection.weight",
                 to + "projection.weight");
      plain(source + "post_per_layer_input_norm.weight",
            to + "post_norm.weight");
    }
  };

  for (int64_t layer = 0; layer < shape.n_layers; ++layer) {
    std::ostringstream ours;
    ours << "block." << layer << ".";
    import_block(layer_prefix(layer), ours.str(), shape.layer_kind(layer),
                 shape.layer_is_sparse(layer), layer);
  }

  // Модули MTP (DeepSeek-V3 и Qwen3.5): у DeepSeek слой с номером n_layers +
  // глубина - 1, и весь он
  // лежит в файле под этим номером. Состав — по vLLM (deepseek_mtp.py:71-139 и
  // _rewrite_spec_layer_name): enorm, hnorm, eh_proj (d x 2d, эмбеддинг
  // первым), блок слоя, shared_head.norm. Сам исходник DeepSeek мы не читали.
  for (int64_t depth = 1; depth <= shape.mtp_depth; ++depth) {
    // Две раскладки. DeepSeek: слой с номером n_layers + глубина - 1 несёт и
    // блок, и свои нормировки со склейкой. Qwen3.5 (qwen3_5_mtp.py): блок лежит
    // под mtp.layers.<глубина - 1>, а склейка fc и три нормировки у модулей
    // ОБЩИЕ — один набор на все глубины; у нас у каждого модуля свой, и общий
    // набор читается в каждый.
    const bool deepseek = shape.mla();
    const int64_t source_layer = shape.n_layers + depth - 1;
    const std::string source =
        deepseek ? layer_prefix(source_layer)
                 : "mtp.layers." + std::to_string(depth - 1) + ".";
    const std::string head = deepseek ? source : std::string("mtp.");
    const std::string target = "mtp" + std::to_string(depth) + ".";
    plain(head + (deepseek ? "enorm.weight" : "pre_fc_norm_embedding.weight"),
          target + "embed_norm.weight");
    plain(head + (deepseek ? "hnorm.weight" : "pre_fc_norm_hidden.weight"),
          target + "hidden_norm.weight");
    plain(head + (deepseek ? "shared_head.norm.weight" : "norm.weight"),
          target + "out_norm.weight");

    // eh_proj — одна матрица (d, 2d) на склейке [эмбеддинг, состояние]. У нас
    // две матрицы d x d, сумма результатов которых равна ей (см. MtpModule), и
    // хранятся они (вход, выход): каждая половина столбцов файла — это
    // транспонированная наша.
    const std::string joined_name =
        head + (deepseek ? "eh_proj.weight" : "fc.weight");
    const Tensor joined = read_float(joined_name).contiguous();
    const int64_t d = shape.d_model;
    LLM_CHECK_MSG(
        joined.rank() == 2 && joined.dim(0) == d && joined.dim(1) == 2 * d,
        joined_name << ": форма в файле не (" << d << ", " << 2 * d << ")");
    const char* const halves[2] = {"from_embedding.weight",
                                   "from_hidden.weight"};
    for (int64_t half = 0; half < 2; ++half) {
      Tensor ours_half = Tensor::uninitialized(Shape({d, d}));
      for (int64_t out_channel = 0; out_channel < d; ++out_channel) {
        for (int64_t in_channel = 0; in_channel < d; ++in_channel) {
          ours_half.data()[in_channel * d + out_channel] =
              joined.data()[out_channel * 2 * d + half * d + in_channel];
        }
      }
      copy_into(ours_half, find_parameter(&parameters, target + halves[half]),
                joined_name, &report.values_copied);
    }
    used.push_back(joined_name);

    import_block(source, target + "block.", nn::LayerKind::kAttention,
                 shape.layer_is_sparse(source_layer), -1);

    // Своя таблица эмбеддингов и своя голова у слоя в файле есть, а у нас они
    // общие с основной моделью (так задумано и у DeepSeek, и в нашем модуле).
    // Совпадение проверяется, а не предполагается: расходящаяся копия значила
    // бы, что модуль обучен на другой голове, и подмена её общей — тихая
    // потеря.
    if (!deepseek) {
      continue;  // у Qwen своей таблицы и головы у модуля нет
    }
    const auto must_equal_main = [&](const std::string& copy,
                                     const std::string& main_name) {
      if (!file.has(copy)) {
        return;
      }
      const Tensor a = read_float(copy).contiguous();
      const Tensor b = read_float(main_name).contiguous();
      bool same = a.shape() == b.shape();
      for (int64_t i = 0; same && i < a.numel(); ++i) {
        same = a.data()[i] == b.data()[i];
      }
      LLM_CHECK_MSG(same, copy << " не совпадает с " << main_name
                               << ": у нас таблица и голова общие с основной "
                                  "моделью, и расходящуюся копию выразить "
                                  "нечем");
      used.push_back(copy);
    };
    must_equal_main(source + "embed_tokens.weight",
                    "model.embed_tokens.weight");
    must_equal_main(
        source + "shared_head.head.weight",
        config.tie_embeddings ? "model.embed_tokens.weight" : "lm_head.weight");
  }

  plain(shape.ffn_bias ? "model.final_norm.weight" : "model.norm.weight",
        "final_norm.weight");
  if (shape.per_layer_dim > 0) {
    // Входы по слоям (Gemma3nTextModel и Gemma4TextModel).
    plain("model.embed_tokens_per_layer.weight", "per_layer_table");
    transposed("model.per_layer_model_projection.weight",
               "per_layer_projection.weight");
    plain("model.per_layer_projection_norm.weight", "per_layer_norm");
  }
  if (shape.gemma3n()) {
    // Проекции потоков AltUp.
    for (int64_t i = 0; i + 1 < shape.altup_inputs; ++i) {
      transposed("model.altup_projections." + std::to_string(i) + ".weight",
                 "altup_in." + std::to_string(i) + ".weight");
      transposed(
          "model.altup_unembed_projections." + std::to_string(i) + ".weight",
          "altup_out." + std::to_string(i) + ".weight");
    }
  }

  if (!config.tie_embeddings) {
    transposed("lm_head.weight", "lm_head.weight");
  }

  report.tensors_used = static_cast<int64_t>(used.size());
  model->finish_loading();

  // Чего не тронули. Обычно это lm_head.weight у модели со связанными
  // эмбеддингами, записанный на всякий случай, либо rotary_emb.inv_freq —
  // таблица частот, которую мы считаем сами. Всё прочее означает, что в
  // модели есть что-то, чего мы не заметили, и об этом надо знать.
  const std::vector<std::string> all = file.names();
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (std::find(used.begin(), used.end(), all[i]) == used.end()) {
      report.unused.push_back(all[i]);
    }
  }
  return report;
}

std::vector<NamedTensor> export_hf_weights(nn::Model* model) {
  LLM_CHECK(model != nullptr);
  const nn::ModelConfig& shape = model->config();
  const Layout written = check_layout(shape, "запись весов");
  LLM_CHECK_MSG(
      written != Layout::kRecurrentGemma && written != Layout::kGemma3n &&
          written != Layout::kVaultGemma,
      "запись весов: раскладки RecurrentGemma, Gemma 3n и VaultGemma мы только "
      "читаем");
  const bool gemma4 = written == Layout::kGemma4;
  LLM_CHECK_MSG(shape.mtp_depth <= 1, "запись весов: модулей MTP "
                                          << shape.mtp_depth
                                          << ", а у Qwen3.5 склейка fc и "
                                             "нормировки общие на все модули, "
                                             "и у нас у каждого свои — "
                                             "записать несколько нечем");

  std::vector<nn::NamedParameter> parameters = model->parameters();
  // Голова и число повёрнутых координат — свои у каждого слоя Gemma 4 (см.
  // import_block при чтении), поэтому это переменные, которые export_block
  // выставляет на слой.
  int64_t head_dim = shape.head_dim();
  int64_t rotary = rotary_width(shape);
  std::vector<NamedTensor> out;

  auto take = [&parameters](const std::string& name) -> Tensor {
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      if (parameters[i].name == name) {
        return parameters[i].value->value();
      }
    }
    LLM_CHECK_MSG(false, "в модели нет параметра " << name);
    return Tensor();
  };

  // Те же три способа, что при чтении, обращённые.
  const auto transposed = [&](const std::string& ours,
                              const std::string& theirs) {
    NamedTensor item;
    item.name = theirs;
    item.value = transpose_matrix(take(ours));
    out.push_back(item);
  };
  const auto plain = [&](const std::string& ours, const std::string& theirs) {
    NamedTensor item;
    item.name = theirs;
    item.value = take(ours).contiguous();
    out.push_back(item);
  };
  const auto rotated = [&](const std::string& ours, const std::string& theirs,
                           int64_t heads, int64_t stride) {
    NamedTensor item;
    item.name = theirs;
    item.value =
        pairs_to_halves(transpose_matrix(take(ours)), heads, stride, rotary);
    out.push_back(item);
  };

  plain("token_embedding", "model.embed_tokens.weight");

  // Блок слоя; тот же набор тензоров лежит и у основных слоёв, и у блока модуля
  // MTP (см. одноимённую функцию при чтении).
  const auto export_block = [&](const std::string& destination,
                                const std::string& source, nn::LayerKind kind,
                                bool sparse, int64_t layer_index) {
    // Слой с общим KV у Gemma 4 ключей, значений и нормировки ключа не имеет:
    // в классе этих модулей у такого слоя нет (Gemma4TextAttention), и писать
    // нечего. Конфигурация слоя — как при чтении.
    const bool borrows_kv =
        gemma4 && layer_index >= 0 && shape.layer_shares_kv(layer_index);
    const nn::ModelConfig layer_shape =
        gemma4 && layer_index >= 0 ? shape.for_layer(layer_index) : shape;
    if (gemma4 && layer_index >= 0) {
      head_dim = layer_shape.head_dim();
      rotary = (shape.rope_global_fraction > 0.0f &&
                shape.layer_is_global(layer_index))
                   ? head_dim
                   : rotary_width(layer_shape);
    }
    plain(source + "attention_norm.weight",
          destination + "input_layernorm.weight");

    if (kind == nn::LayerKind::kLinearAttention) {
      const std::string from = source + "linear_attention.";
      const std::string to = destination + "linear_attn.";
      for (std::size_t i = 0;
           i < sizeof(kLinearTransposed) / sizeof(kLinearTransposed[0]); ++i) {
        transposed(from + kLinearTransposed[i].ours,
                   to + kLinearTransposed[i].theirs);
      }
      for (std::size_t i = 0;
           i < sizeof(kLinearPlain) / sizeof(kLinearPlain[0]); ++i) {
        plain(from + kLinearPlain[i].ours, to + kLinearPlain[i].theirs);
      }
      NamedTensor conv;
      conv.name = to + "conv1d.weight";
      conv.value = rows_to_conv(take(from + "conv"));
      out.push_back(conv);
    } else {
      const std::string from = source + "attention.";
      const std::string to = destination + "self_attn.";
      rotated(from + "query.weight", to + "q_proj.weight", shape.n_heads,
              query_stride(layer_shape));
      if (!borrows_kv) {
        rotated(from + "key.weight", to + "k_proj.weight",
                layer_shape.n_kv_heads, head_dim);
        if (!layer_shape.attention_k_eq_v) {
          transposed(from + "value.weight", to + "v_proj.weight");
        }
      }
      if (layer_shape.attention_k_eq_v) {
        // Обратное тому, что делает чтение: значение — выход k_proj до
        // нормировки, и вход выходной проекции переставляется так же, как
        // строки ключа (halves_to_pairs там, pairs_to_halves здесь).
        NamedTensor item;
        item.name = to + "o_proj.weight";
        item.value = transpose_matrix(pairs_to_halves(
            take(from + "output.weight"), shape.n_heads, head_dim, head_dim));
        out.push_back(item);
      } else {
        transposed(from + "output.weight", to + "o_proj.weight");
      }
      if (shape.attention_qkv_bias) {
        NamedTensor q_bias;
        q_bias.name = to + "q_proj.bias";
        q_bias.value =
            permute_channel_vector(take(from + "query.bias"), shape.n_heads,
                                   query_stride(shape), rotary, false);
        out.push_back(q_bias);

        NamedTensor k_bias;
        k_bias.name = to + "k_proj.bias";
        k_bias.value = permute_channel_vector(
            take(from + "key.bias"), shape.n_kv_heads, head_dim, rotary, false);
        out.push_back(k_bias);

        plain(from + "value.bias", to + "v_proj.bias");
      }
      if (shape.qk_norm) {
        const std::string norms[2][2] = {
            {from + "query_norm", to + "q_norm.weight"},
            {from + "key_norm", to + "k_norm.weight"},
        };
        for (int i = 0; i < (borrows_kv ? 1 : 2); ++i) {
          NamedTensor item;
          item.name = norms[i][1];
          item.value = permute_norm_weight(take(norms[i][0]), rotary, false);
          out.push_back(item);
        }
      }
    }

    if (shape.sandwich_norm) {
      plain(source + "attention_post_norm.weight",
            destination + "post_attention_layernorm.weight");
      plain(source + "mlp_norm.weight",
            destination + "pre_feedforward_layernorm.weight");
      plain(source + "mlp_post_norm.weight",
            destination + "post_feedforward_layernorm.weight");
    } else {
      plain(source + "mlp_norm.weight",
            destination + "post_attention_layernorm.weight");
    }

    const std::string mlp_to = destination + "mlp.";
    if (sparse && !shape.moe_gemma4) {
      const std::string mlp_from = source + "moe.";
      transposed(mlp_from + "router.weight", mlp_to + "gate.weight");
      for (int64_t expert = 0; expert < shape.moe_experts; ++expert) {
        const std::string from = mlp_from + our_expert_prefix(expert);
        const std::string to = mlp_to + expert_prefix(expert);
        for (std::size_t i = 0;
             i < sizeof(kFfnMatrices) / sizeof(kFfnMatrices[0]); ++i) {
          transposed(from + kFfnMatrices[i].ours, to + kFfnMatrices[i].theirs);
        }
      }
      if (shape.moe_shared_hidden != 0) {
        for (std::size_t i = 0;
             i < sizeof(kFfnMatrices) / sizeof(kFfnMatrices[0]); ++i) {
          transposed(mlp_from + "shared." + kFfnMatrices[i].ours,
                     mlp_to + "shared_expert." + kFfnMatrices[i].theirs);
        }
        transposed(mlp_from + "shared_gate.weight",
                   mlp_to + "shared_expert_gate.weight");
      }
    } else {
      for (std::size_t i = 0;
           i < sizeof(kFfnMatrices) / sizeof(kFfnMatrices[0]); ++i) {
        transposed(source + "mlp." + kFfnMatrices[i].ours,
                   mlp_to + kFfnMatrices[i].theirs);
      }
    }

    if (sparse && shape.moe_gemma4) {
      // Блок экспертов Gemma 4 рядом с плотным FFN — обратное чтению: роутер,
      // два вектора, три нормировки и эксперты двумя 3-мерными тензорами.
      const std::string from = source + "moe.";
      transposed(from + "router.weight", destination + "router.proj.weight");
      plain(from + "router_scale", destination + "router.scale");
      plain(from + "expert_scale", destination + "router.per_expert_scale");
      plain(source + "mlp_post_norm_1.weight",
            destination + "post_feedforward_layernorm_1.weight");
      plain(source + "moe_pre_norm.weight",
            destination + "pre_feedforward_layernorm_2.weight");
      plain(source + "moe_post_norm.weight",
            destination + "post_feedforward_layernorm_2.weight");
      const int64_t count = shape.moe_experts;
      const int64_t width = shape.moe_hidden;
      const int64_t d = shape.d_model;
      Tensor fused = Tensor::uninitialized(Shape({count, 2 * width, d}));
      Tensor down = Tensor::uninitialized(Shape({count, d, width}));
      for (int64_t expert = 0; expert < count; ++expert) {
        const std::string one = from + our_expert_prefix(expert);
        const Tensor gate = take(one + "gate.weight").contiguous();
        const Tensor up = take(one + "up.weight").contiguous();
        const Tensor ours_down = take(one + "down.weight").contiguous();
        for (int64_t i = 0; i < width; ++i) {
          for (int64_t j = 0; j < d; ++j) {
            fused(expert, i, j) = gate(j, i);
            fused(expert, width + i, j) = up(j, i);
            down(expert, j, i) = ours_down(i, j);
          }
        }
      }
      NamedTensor fused_item;
      fused_item.name = destination + "experts.gate_up_proj";
      fused_item.value = fused;
      out.push_back(fused_item);
      NamedTensor down_item;
      down_item.name = destination + "experts.down_proj";
      down_item.value = down;
      out.push_back(down_item);
    }

    if (shape.ple_residual) {
      // Хвост слоя Gemma 4: вентиль, проекция и нормировка входа по слою.
      transposed(source + "per_layer_input_gate.weight",
                 destination + "per_layer_input_gate.weight");
      transposed(source + "per_layer_projection.weight",
                 destination + "per_layer_projection.weight");
      plain(source + "post_per_layer_input_norm.weight",
            destination + "post_per_layer_input_norm.weight");
    }
    if (shape.layer_scalar) {
      plain(source + "layer_scalar", destination + "layer_scalar");
    }
  };

  for (int64_t layer = 0; layer < shape.n_layers; ++layer) {
    std::ostringstream ours;
    ours << "block." << layer << ".";
    export_block(layer_prefix(layer), ours.str(), shape.layer_kind(layer),
                 shape.layer_is_sparse(layer), layer);
  }

  // Модуль MTP Qwen3.5 (qwen3_5_mtp.py): fc (d, 2d) на склейке [эмбеддинг,
  // состояние], три нормировки и один блок полного внимания под
  // mtp.layers.0. Обратное тому, что делает чтение.
  if (shape.mtp_depth == 1) {
    const std::string target = "mtp1.";
    plain(target + "embed_norm.weight", "mtp.pre_fc_norm_embedding.weight");
    plain(target + "hidden_norm.weight", "mtp.pre_fc_norm_hidden.weight");
    plain(target + "out_norm.weight", "mtp.norm.weight");
    const int64_t d = shape.d_model;
    const Tensor from_embedding = take(target + "from_embedding.weight");
    const Tensor from_hidden = take(target + "from_hidden.weight");
    NamedTensor joined;
    joined.name = "mtp.fc.weight";
    joined.value = Tensor::uninitialized(Shape({d, 2 * d}));
    for (int64_t out_channel = 0; out_channel < d; ++out_channel) {
      for (int64_t in_channel = 0; in_channel < d; ++in_channel) {
        joined.value.data()[out_channel * 2 * d + in_channel] =
            from_embedding.contiguous().data()[in_channel * d + out_channel];
        joined.value.data()[out_channel * 2 * d + d + in_channel] =
            from_hidden.contiguous().data()[in_channel * d + out_channel];
      }
    }
    out.push_back(joined);
    export_block("mtp.layers.0.", target + "block.", nn::LayerKind::kAttention,
                 shape.layer_is_sparse(shape.n_layers), -1);
  }

  plain("final_norm.weight", "model.norm.weight");
  if (shape.per_layer_dim > 0) {
    // Входы по слоям (Gemma4TextModel), обратное чтению.
    plain("per_layer_table", "model.embed_tokens_per_layer.weight");
    transposed("per_layer_projection.weight",
               "model.per_layer_model_projection.weight");
    plain("per_layer_norm", "model.per_layer_projection_norm.weight");
  }

  if (!shape.tie_embeddings) {
    transposed("lm_head.weight", "lm_head.weight");
  }
  return out;
}

namespace {

// Запись float, которая читается обратно тем же числом.
//
// По умолчанию ostream печатает шесть значащих цифр, и для 1e-5 или 10000
// этого хватает с запасом. Но hf_config_json — половина круговой проверки:
// модель записывается в чужом формате, читается обратно и обязана дать те же
// логиты до последнего бита. Значение вроде theta = 1234567 напечаталось бы
// как 1.23457e+06 и вернулось бы другим числом — а расхождение в theta даёт
// работающую модель с неправильными ответами, о чём сказано в заголовке.
//
// Цифры добавляются по одной, пока число не начнёт читаться обратно точно.
// Девяти хватает любому float, но обычно хватает и шести, так что привычная
// запись остаётся привычной: «1e-05», а не «1.00000001e-05».
std::string exact_float(float value) {
  for (int digits = 6; digits <= 9; ++digits) {
    std::ostringstream out;
    out << std::setprecision(digits) << value;
    const std::string text = out.str();
    if (static_cast<float>(std::strtod(text.c_str(), nullptr)) == value) {
      return text;
    }
  }
  std::ostringstream out;
  out << std::setprecision(9) << value;
  return out.str();
}

// Растяжение позиций вложенным объектом rope_parameters — то же, что пишет
// ветка Qwen и Llama; вынесено, чтобы Gemma не копировала этот кусок.
void write_rope_parameters(std::ostringstream& out,
                           const nn::ModelConfig& config) {
  if (config.rope_scaling == ops::RopeScaling::kNone) {
    return;
  }
  LLM_CHECK_MSG(config.rope_scaling != ops::RopeScaling::kFactors,
                "описание модели: таблица делителей частоты (rope_freqs GGUF) "
                "в config.json не записывается — у HuggingFace для неё нет "
                "поля, а параметры llama3 по ней не восстановить");
  out << "  \"rope_parameters\": {\"rope_type\": \"";
  if (config.rope_scaling == ops::RopeScaling::kLinear) {
    out << "linear";
  } else if (config.rope_scaling == ops::RopeScaling::kYarn) {
    out << "yarn";
  } else {
    out << "llama3";
  }
  out << "\", \"factor\": " << exact_float(config.rope_scaling_factor);
  if (config.rope_original_max_position != 0) {
    out << ", \"original_max_position_embeddings\": "
        << config.rope_original_max_position;
  }
  if (config.rope_beta_fast != 0.0f) {
    out << ", \"beta_fast\": " << exact_float(config.rope_beta_fast);
  }
  if (config.rope_beta_slow != 0.0f) {
    out << ", \"beta_slow\": " << exact_float(config.rope_beta_slow);
  }
  if (config.rope_attention_factor != 0.0f) {
    out << ", \"attention_factor\": "
        << exact_float(config.rope_attention_factor);
  }
  if (config.rope_low_freq_factor != 0.0f) {
    out << ", \"low_freq_factor\": "
        << exact_float(config.rope_low_freq_factor);
  }
  if (config.rope_high_freq_factor != 0.0f) {
    out << ", \"high_freq_factor\": "
        << exact_float(config.rope_high_freq_factor);
  }
  out << "},\n";
}

// Описание Gemma. Отдельной функцией, а не ветками общей: набор полей у неё
// другой почти целиком (нет mlp_bias, зато есть пределы, масштаб внимания и
// схема слоёв), и перемешивать это с Qwen значило бы на каждом поле гадать,
// чьё оно.
//
// Поля, у которых «нет в файле» и «null» читаются по-разному, пишутся
// ЯВНО: пределы логитов у Gemma 2 без поля означают 50 и 30
// (configuration_gemma2.py), и модель без пределов, записанная пропуском,
// вернулась бы с ними.
std::string gemma_config_json(const nn::ModelConfig& config, Layout layout) {
  const bool second = layout != Layout::kGemma;
  const bool third = layout == Layout::kGemma3;
  const char* architecture =
      layout == Layout::kGemma
          ? "GemmaForCausalLM"
          : (third ? "Gemma3ForCausalLM" : "Gemma2ForCausalLM");
  const char* type_name =
      layout == Layout::kGemma ? "gemma" : (third ? "gemma3_text" : "gemma2");
  const bool windowed = config.sliding_window != 0;

  std::ostringstream out;
  out << "{\n";
  out << "  \"architectures\": [\"" << architecture << "\"],\n";
  if (second) {
    out << "  \"attn_logit_softcapping\": ";
    if (config.attn_logit_softcap > 0.0f) {
      out << exact_float(config.attn_logit_softcap);
    } else {
      out << "null";
    }
    out << ",\n";
  }
  out << "  \"attention_bias\": false,\n";
  if (second) {
    out << "  \"final_logit_softcapping\": ";
    if (config.final_logit_softcap > 0.0f) {
      out << exact_float(config.final_logit_softcap);
    } else {
      out << "null";
    }
    out << ",\n";
  }
  // Размерность головы пишется всегда: у Gemma это поле класса со значением
  // по умолчанию 256, и вывод делением у них не принят.
  out << "  \"head_dim\": " << config.head_dim() << ",\n";
  out << "  \"" << (second ? "hidden_activation" : "hidden_act")
      << "\": \"gelu_pytorch_tanh\",\n";
  out << "  \"hidden_size\": " << config.d_model << ",\n";
  out << "  \"intermediate_size\": " << config.ffn_hidden << ",\n";
  if (second) {
    out << "  \"layer_types\": [";
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      out << (layer == 0 ? "" : ", ") << "\""
          << (config.layer_window(layer) != 0 ? "sliding_attention"
                                              : "full_attention")
          << "\"";
    }
    out << "],\n";
  }
  out << "  \"max_position_embeddings\": " << config.max_seq_len << ",\n";
  out << "  \"model_type\": \"" << type_name << "\",\n";
  out << "  \"num_attention_heads\": " << config.n_heads << ",\n";
  out << "  \"num_hidden_layers\": " << config.n_layers << ",\n";
  out << "  \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
  if (second) {
    // Ноль у нас — «по размерности головы»; у них поле всегда число.
    const float scalar = config.query_pre_attn_scalar > 0.0f
                             ? config.query_pre_attn_scalar
                             : static_cast<float>(config.head_dim());
    out << "  \"query_pre_attn_scalar\": " << exact_float(scalar) << ",\n";
  }
  out << "  \"rms_norm_eps\": " << exact_float(config.norm_eps) << ",\n";
  if (third && windowed) {
    // Локальное основание пишется всегда, когда есть окно: без поля чтение
    // взяло бы десять тысяч, и модель с другим общим основанием вернулась бы
    // с чужим. Нулю у нас соответствует «то же, что общее».
    const float local = config.rope_local_theta > 0.0f ? config.rope_local_theta
                                                       : config.rope_theta;
    out << "  \"rope_local_base_freq\": " << exact_float(local) << ",\n";
  }
  write_rope_parameters(out, config);
  out << "  \"rope_theta\": " << exact_float(config.rope_theta) << ",\n";
  if (second) {
    out << "  \"sliding_window\": ";
    if (windowed) {
      out << config.sliding_window;
    } else {
      out << "null";
    }
    out << ",\n";
  }
  out << "  \"tie_word_embeddings\": "
      << (config.tie_embeddings ? "true" : "false") << ",\n";
  out << "  \"vocab_size\": " << config.vocab_size << "\n";
  out << "}\n";
  return out.str();
}

// Описание Gemma 4 (gemma4_text), обратное parse_gemma4. Всё, что в классе
// имеет умолчание, пишется явно: пропущенное поле читалось бы умолчанием
// класса, и модель с другим значением вернулась бы с чужим.
//
// Головы глобальных слоёв пишутся явным per_layer_config, а не полями
// global_head_dim / num_global_key_value_heads: класс строит из этих полей
// список сам, но число голов ключей берёт из них только при attention_k_eq_v,
// и без списка выразить глобальные головы при k != v было бы нечем.
std::string gemma4_config_json(const nn::ModelConfig& config) {
  LLM_CHECK_MSG(config.sliding_window > 0 && config.sliding_window_period > 0,
                "описание Gemma 4: без окна слоёв по схеме не получить");
  LLM_CHECK_MSG(config.layer_is_global(config.n_layers - 1),
                "описание Gemma 4: последний слой обязан быть полным (класс "
                "принудительно делает его таким)");
  LLM_CHECK_MSG(
      !(config.bidirectional_attention && config.vision_blocks_windowed),
      "описание Gemma 4: \"all\" и \"vision\" вместе не бывают");
  // Широкий FFN — только у слоёв с общим KV (use_double_wide_mlp).
  bool double_wide = false;
  if (!config.ffn_hidden_layers.empty()) {
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      const int64_t expected = config.layer_shares_kv(layer)
                                   ? 2 * config.ffn_hidden
                                   : config.ffn_hidden;
      LLM_CHECK_MSG(
          config.ffn_hidden_layers[static_cast<std::size_t>(layer)] == expected,
          "описание Gemma 4: ширина FFN слоя "
              << layer
              << " не укладывается в use_double_wide_mlp (вдвое "
                 "шире только у слоёв с общим KV)");
    }
    double_wide = config.kv_shared_layers > 0;
  }
  // Радиус двунаправленного окна: файл хранит sliding_window, из которого класс
  // делает sliding_window // 2 + 1; наше окно — радиус + 1.
  int64_t window = config.sliding_window;
  if (config.bidirectional_attention) {
    LLM_CHECK_MSG(window >= 3, "описание Gemma 4: окно двунаправленного режима "
                                   << window << " мало");
    window = 2 * (window - 2);
  }
  std::ostringstream out;
  out << "{\n";
  out << "  \"architectures\": [\"Gemma4ForCausalLM\"],\n";
  out << "  \"attention_bias\": false,\n";
  out << "  \"attention_dropout\": 0.0,\n";
  out << "  \"attention_k_eq_v\": "
      << (config.attention_k_eq_v ? "true" : "false") << ",\n";
  out << "  \"enable_moe_block\": " << (config.moe_gemma4 ? "true" : "false")
      << ",\n";
  out << "  \"final_logit_softcapping\": ";
  if (config.final_logit_softcap > 0.0f) {
    out << exact_float(config.final_logit_softcap);
  } else {
    out << "null";
  }
  out << ",\n";
  out << "  \"head_dim\": " << config.head_dim() << ",\n";
  out << "  \"hidden_activation\": \"gelu_pytorch_tanh\",\n";
  out << "  \"hidden_size\": " << config.d_model << ",\n";
  out << "  \"hidden_size_per_layer_input\": "
      << (config.ple_residual ? config.per_layer_dim : 0) << ",\n";
  out << "  \"intermediate_size\": " << config.ffn_hidden << ",\n";
  out << "  \"layer_types\": [";
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    out << (layer == 0 ? "" : ", ") << "\""
        << (config.layer_window(layer) != 0 ? "sliding_attention"
                                            : "full_attention")
        << "\"";
  }
  out << "],\n";
  out << "  \"max_position_embeddings\": " << config.max_seq_len << ",\n";
  out << "  \"model_type\": \"gemma4_text\",\n";
  if (config.moe_gemma4) {
    out << "  \"moe_intermediate_size\": " << config.moe_hidden << ",\n";
    out << "  \"num_experts\": " << config.moe_experts << ",\n";
  }
  out << "  \"num_attention_heads\": " << config.n_heads << ",\n";
  out << "  \"num_hidden_layers\": " << config.n_layers << ",\n";
  out << "  \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
  out << "  \"num_kv_shared_layers\": " << config.kv_shared_layers << ",\n";
  // per_layer_config: головы полных слоёв (если они отличаются) записаны для
  // каждого такого слоя; пустой список — «у всех слоёв значения класса».
  out << "  \"per_layer_config\": {";
  if (config.has_global_overrides() &&
      (config.global_head_dim != 0 || config.global_kv_heads != 0)) {
    bool first = true;
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      if (!config.layer_is_global(layer)) {
        continue;
      }
      out << (first ? "" : ", ") << "\"" << layer << "\": {\"head_dim\": "
          << (config.global_head_dim != 0 ? config.global_head_dim
                                          : config.head_dim())
          << ", \"num_key_value_heads\": "
          << (config.global_kv_heads != 0 ? config.global_kv_heads
                                          : config.n_kv_heads)
          << "}";
      first = false;
    }
  }
  out << "},\n";
  out << "  \"rms_norm_eps\": " << exact_float(config.norm_eps) << ",\n";
  out << "  \"rope_parameters\": {\"sliding_attention\": {\"rope_type\": "
         "\"default\", \"rope_theta\": "
      << exact_float(config.rope_local_theta)
      << "}, \"full_attention\": {\"rope_type\": \""
      << (config.rope_global_fraction > 0.0f ? "proportional" : "default")
      << "\"";
  if (config.rope_global_fraction > 0.0f) {
    out << ", \"partial_rotary_factor\": "
        << exact_float(config.rope_global_fraction);
  }
  out << ", \"rope_theta\": " << exact_float(config.rope_theta) << "}},\n";
  out << "  \"sliding_window\": " << window << ",\n";
  out << "  \"tie_word_embeddings\": "
      << (config.tie_embeddings ? "true" : "false") << ",\n";
  if (config.moe_gemma4) {
    out << "  \"top_k_experts\": " << config.moe_experts_per_token << ",\n";
  }
  out << "  \"use_bidirectional_attention\": ";
  if (config.bidirectional_attention) {
    out << "\"all\"";
  } else if (config.vision_blocks_windowed) {
    out << "\"vision\"";
  } else {
    out << "null";
  }
  out << ",\n";
  out << "  \"use_double_wide_mlp\": " << (double_wide ? "true" : "false")
      << ",\n";
  out << "  \"vocab_size\": " << config.vocab_size << ",\n";
  out << "  \"vocab_size_per_layer_input\": "
      << (config.ple_residual ? config.per_layer_vocab : 0) << "\n";
  out << "}\n";
  return out.str();
}

}  // namespace

std::string hf_config_json(const nn::ModelConfig& config) {
  // Семейство решается теми же развилками, что и при записи весов: имена
  // тензоров и model_type обязаны описывать одну и ту же модель, иначе
  // круговая проверка сверяла бы несопоставимое.
  const Layout layout = check_layout(config, "описание модели");
  LLM_CHECK_MSG(layout != Layout::kRecurrentGemma &&
                    layout != Layout::kGemma3n && layout != Layout::kVaultGemma,
                "описание модели: config.json RecurrentGemma, Gemma 3n и "
                "VaultGemma мы только читаем");
  LLM_CHECK_MSG(!config.mrope(),
                "описание модели: M-RoPE записывается в config.json моделей "
                "с изображениями (qwen2_vl, qwen3_vl), а их описания мы не "
                "пишем — только читаем; писать его в описание qwen2 или qwen3 "
                "значило бы потерять разведённые оси позиций");
  LLM_CHECK_MSG(config.mtp_depth <= 1,
                "описание модели: модулей MTP "
                    << config.mtp_depth
                    << ", а записать можно один (см. export_hf_weights)");
  if (is_gemma(layout)) {
    return gemma_config_json(config, layout);
  }
  if (layout == Layout::kGemma4) {
    return gemma4_config_json(config);
  }
  // Qwen3 и Qwen3.5 отличаются набором развилок, но почти всем остальным
  // похожи: имена весов те же, head_dim объявляется полем, mlp_bias их классы
  // не объявляют. Поэтому где можно — одно условие на оба семейства.
  const bool qwen = layout != Layout::kLlama;
  const bool hybrid = layout == Layout::kQwen35;
  const bool moe = config.moe_experts != 0;
  // Поля окна объявлены у Qwen2, Qwen3 и Qwen3-MoE; у Qwen3.5 их нет, и его
  // конфигурация с окном до сюда не доходит — её отвергает check_layout. У
  // Qwen2-MoE поля есть, но схема другая, через слой, и такая конфигурация до
  // сюда тоже не доходит.
  const bool windowed =
      (layout == Layout::kQwen2 && !moe) || layout == Layout::kQwen3;
  // А вот max_window_layers есть только у плотных выпусков: у Qwen3-MoE окно
  // включается на все слои сразу, и поля этого их класс не объявляет
  // (configuration_qwen3_moe.py:53-80). Число первых полных слоёв там обязано
  // быть нулевым, за этим следит check_moe.
  const bool window_layers_field = windowed && !moe;
  // Список видов слоёв объявлен у Qwen2, Qwen3, Qwen3.5 и Qwen2-MoE, а вот
  // Qwen3MoeConfig его не объявляет (configuration_qwen3_moe.py:53-80): схема
  // слоёв там одна на всю модель. Поля, которого в их описании нет, здесь не
  // появляется — по тому же доводу, что и с mlp_bias.
  const bool layer_list = qwen && !(layout == Layout::kQwen3 && moe);

  const char* architecture = "LlamaForCausalLM";
  const char* type_name = "llama";
  if (layout == Layout::kQwen2) {
    architecture = moe ? "Qwen2MoeForCausalLM" : "Qwen2ForCausalLM";
    type_name = moe ? "qwen2_moe" : "qwen2";
  } else if (layout == Layout::kQwen3) {
    architecture = moe ? "Qwen3MoeForCausalLM" : "Qwen3ForCausalLM";
    type_name = moe ? "qwen3_moe" : "qwen3";
  } else if (layout == Layout::kQwen35) {
    architecture = moe ? "Qwen3_5MoeForCausalLM" : "Qwen3_5ForCausalLM";
    type_name = moe ? "qwen3_5_moe_text" : "qwen3_5_text";
  }

  std::ostringstream out;
  out << "{\n";
  out << "  \"architectures\": [\"" << architecture << "\"],\n";
  if (config.dca()) {
    out << "  \"dual_chunk_attention_config\": {\"chunk_size\": "
        << config.dca_chunk_size
        << ", \"local_size\": " << config.dca_local_size << "},\n";
  }
  if (layout != Layout::kQwen2) {
    // Поля attention_bias класс Qwen2Config не объявляет вовсе
    // (configuration_qwen2.py:60-80): свободные члены там зашиты в код, а не
    // включаются полем. По той же причине, что и с mlp_bias, поля, которого
    // нет в их описании, здесь не появляется.
    out << "  \"attention_bias\": false,\n";
  }
  if (moe && !hybrid) {
    // Шага и нормировки весов роутера нет только у Qwen3.5-MoE: там
    // разреженный слой каждый, а деление безусловно.
    out << "  \"decoder_sparse_step\": " << config.moe_period << ",\n";
  }
  if (qwen || config.attention_head_dim != 0) {
    // Их классы Qwen объявляют head_dim отдельным полем — для них он
    // записывается всегда, чтобы файл выглядел как настоящий. А если
    // размерность головы задана у нас явно, записать её ОБЯЗАТЕЛЬНО при любом
    // семействе: без неё чтение вывело бы делением другое число, и круговая
    // проверка разошлась бы на формах весов.
    out << "  \"head_dim\": " << config.head_dim() << ",\n";
  }
  out << "  \"hidden_act\": \"silu\",\n";
  out << "  \"hidden_size\": " << config.d_model << ",\n";
  if (!(hybrid && moe)) {
    // У Qwen3.5-MoE этого поля нет вовсе: плотных слоёв там не бывает.
    // Равенство ширин проверяет check_moe, поэтому ничего не теряется.
    out << "  \"intermediate_size\": " << config.ffn_hidden << ",\n";
  }
  if (layer_list) {
    // Схема слоёв записывается списком по слоям: период — наша запись, и
    // снаружи её никто не понимает. Правило то же, что у них: полным
    // оказывается ПОСЛЕДНИЙ слой каждой группы. У Qwen3 список выходит целиком
    // из полных слоёв, и записывается он всё равно — так выглядит их
    // настоящий файл (configuration_qwen3.py:90-96).
    out << "  \"layer_types\": [";
    for (int64_t layer = 0; layer < config.n_layers; ++layer) {
      const bool attention =
          config.layer_kind(layer) == nn::LayerKind::kAttention;
      const char* kind = "linear_attention";
      if (attention) {
        kind = config.layer_window(layer) != 0 ? "sliding_attention"
                                               : "full_attention";
      }
      out << (layer == 0 ? "" : ", ") << "\"" << kind << "\"";
    }
    out << "],\n";
  }
  if (hybrid) {
    out << "  \"linear_conv_kernel_dim\": " << config.linear_conv_kernel
        << ",\n";
    out << "  \"linear_key_head_dim\": " << config.linear_k_head_dim() << ",\n";
    out << "  \"linear_num_key_heads\": " << config.linear_k_heads() << ",\n";
    out << "  \"linear_num_value_heads\": " << config.linear_v_heads() << ",\n";
    out << "  \"linear_value_head_dim\": " << config.linear_v_head_dim()
        << ",\n";
  }
  if (window_layers_field && config.sliding_window != 0) {
    out << "  \"max_window_layers\": " << config.full_attention_layers << ",\n";
  }
  out << "  \"max_position_embeddings\": " << config.max_seq_len << ",\n";
  if (moe) {
    out << "  \"moe_intermediate_size\": " << config.moe_hidden << ",\n";
  }
  if (!qwen) {
    // mlp_bias не объявляют ни Qwen3_5TextConfig
    // (configuration_qwen3_5.py:81-104), ни Qwen3Config
    // (configuration_qwen3.py:41-64), а объявлены они как @strict. Чем
    // @strict отвечает на лишнее поле, я не проверял — их исходник в этой
    // части не читал, — поэтому поля, которого в их описании нет, здесь
    // просто не появляется.
    out << "  \"mlp_bias\": false,\n";
  }
  if (moe && config.moe_first_dense != 0) {
    // Плотные первые слои — список 0..k-1 (разбор у moe_first_dense). Пустой
    // список — значение по умолчанию, и его не пишем.
    out << "  \"mlp_only_layers\": [";
    for (int64_t layer = 0; layer < config.moe_first_dense; ++layer) {
      out << (layer == 0 ? "" : ", ") << layer;
    }
    out << "],\n";
  }
  out << "  \"model_type\": \"" << type_name << "\",\n";
  if (layout == Layout::kQwen35 && config.mtp_depth > 0) {
    // Число модулей: поле зовётся так у vLLM (qwen3_5_mtp.py:
    // getattr(config, "mtp_num_hidden_layers", 1)); в классе transformers его
    // нет вовсе, и этого вида записи мы исходником класса не подтвердили.
    out << "  \"mtp_num_hidden_layers\": " << config.mtp_depth << ",\n";
  }
  if (moe && !hybrid) {
    out << "  \"norm_topk_prob\": "
        << (config.moe_normalize_weights ? "true" : "false") << ",\n";
  }
  out << "  \"num_attention_heads\": " << config.n_heads << ",\n";
  if (moe) {
    out << "  \"num_experts\": " << config.moe_experts << ",\n";
    out << "  \"num_experts_per_tok\": " << config.moe_experts_per_token
        << ",\n";
  }
  out << "  \"num_hidden_layers\": " << config.n_layers << ",\n";
  out << "  \"num_key_value_heads\": " << config.n_kv_heads << ",\n";
  if (moe) {
    // Признак и коэффициент пишутся парой: у них коэффициент действует только
    // при включённом признаке, и нулю коэффициента соответствует выключенный
    // признак. Так величина возвращается чтением той же самой.
    out << "  \"output_router_logits\": "
        << (config.moe_balance_coef > 0.0f ? "true" : "false") << ",\n";
  }
  if (config.rope_rotary_dim != 0) {
    // Доля, а не число координат: так это записано у них. Обратно она
    // умножается на размерность головы, и exact_float следит за тем, чтобы
    // напечатанное читалось тем же числом.
    const float factor = static_cast<float>(config.rope_rotary_dim) /
                         static_cast<float>(config.head_dim());
    out << "  \"partial_rotary_factor\": " << exact_float(factor) << ",\n";
  }
  if (layout == Layout::kQwen2 && moe) {
    // У Qwen2-MoE свободные члены у проекций включаются ПОЛЕМ, а не зашиты в
    // код, как у Qwen2 (configuration_qwen2_moe.py:101). Пишется оно всегда:
    // их значение по умолчанию — истина, и модель без свободных членов без
    // этого поля прочиталась бы обратно с ними.
    out << "  \"qkv_bias\": " << (config.attention_qkv_bias ? "true" : "false")
        << ",\n";
  }
  out << "  \"rms_norm_eps\": " << exact_float(config.norm_eps) << ",\n";
  LLM_CHECK_MSG(config.rope_scaling != ops::RopeScaling::kFactors,
                "описание модели: таблица делителей частоты (rope_freqs GGUF) "
                "в config.json не записывается — у HuggingFace для неё нет "
                "поля, а параметры llama3 по ней не восстановить");
  if (config.rope_scaling != ops::RopeScaling::kNone) {
    // Растяжение пишется вложенным объектом — иначе его числа не отличить от
    // полей верхнего уровня. Имя rope_parameters, а не rope_scaling: у них это
    // одно и то же поле, но нынешняя версия transformers записывает первое, а
    // второе объявлено устаревшим (configuration_utils.py:730-735). Читаем мы
    // оба.
    //
    // Поворот theta при этом остаётся снаружи, рядом с прочими полями: наш
    // разбор ищет его сначала внутри объекта, потом снаружи, а их разбор
    // переносит внутрь сам.
    out << "  \"rope_parameters\": {\"rope_type\": \"";
    if (config.rope_scaling == ops::RopeScaling::kLinear) {
      out << "linear";
    } else if (config.rope_scaling == ops::RopeScaling::kYarn) {
      out << "yarn";
    } else {
      out << "llama3";
    }
    out << "\", \"factor\": " << exact_float(config.rope_scaling_factor);
    if (config.rope_original_max_position != 0) {
      out << ", \"original_max_position_embeddings\": "
          << config.rope_original_max_position;
    }
    // Нули не пишутся: у них это «поле опущено», и значение по умолчанию
    // подставляется при чтении. Напиши нуль — и прочитался бы нуль как
    // заданное число, а он не значит ничего осмысленного.
    if (config.rope_beta_fast != 0.0f) {
      out << ", \"beta_fast\": " << exact_float(config.rope_beta_fast);
    }
    if (config.rope_beta_slow != 0.0f) {
      out << ", \"beta_slow\": " << exact_float(config.rope_beta_slow);
    }
    if (config.rope_attention_factor != 0.0f) {
      out << ", \"attention_factor\": "
          << exact_float(config.rope_attention_factor);
    }
    if (config.rope_low_freq_factor != 0.0f) {
      out << ", \"low_freq_factor\": "
          << exact_float(config.rope_low_freq_factor);
    }
    if (config.rope_high_freq_factor != 0.0f) {
      out << ", \"high_freq_factor\": "
          << exact_float(config.rope_high_freq_factor);
    }
    out << "},\n";
  }
  out << "  \"rope_theta\": " << exact_float(config.rope_theta) << ",\n";
  if (moe) {
    out << "  \"router_aux_loss_coef\": "
        << exact_float(config.moe_balance_coef) << ",\n";
  }
  if (windowed && config.sliding_window != 0) {
    // Пишутся оба поля, и флаг обязателен: по их разбору число без флага
    // ничего не значит (configuration_qwen3.py:86), а наше чтение такую пару
    // отвергает, чтобы не гадать за автора.
    out << "  \"sliding_window\": " << config.sliding_window << ",\n";
  }
  if (moe && config.moe_shared_hidden != 0) {
    out << "  \"shared_expert_intermediate_size\": " << config.moe_shared_hidden
        << ",\n";
  }
  out << "  \"tie_word_embeddings\": "
      << (config.tie_embeddings ? "true" : "false") << ",\n";
  if (windowed && config.sliding_window != 0) {
    out << "  \"use_sliding_window\": true,\n";
  }
  out << "  \"vocab_size\": " << config.vocab_size << "\n";
  out << "}\n";
  return out.str();
}

void write_safetensors(const std::string& path,
                       const std::vector<NamedTensor>& tensors) {
  std::ostringstream header;
  header << "{";
  uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& value = tensors[i].value;
    const bool integer = !tensors[i].integer_shape.empty();
    if (i != 0) {
      header << ",";
    }
    header << "\"" << tensors[i].name << "\":{\"dtype\":\""
           << (integer ? "I32" : "F32") << "\",\"shape\":[";
    int64_t count = 1;
    if (integer) {
      for (std::size_t axis = 0; axis < tensors[i].integer_shape.size();
           ++axis) {
        header << (axis == 0 ? "" : ",") << tensors[i].integer_shape[axis];
        count *= tensors[i].integer_shape[axis];
      }
      LLM_CHECK_MSG(count == static_cast<int64_t>(tensors[i].integers.size()),
                    tensors[i].name << ": форма и число целых расходятся");
    } else {
      for (int axis = 0; axis < value.rank(); ++axis) {
        header << (axis == 0 ? "" : ",") << value.dim(axis);
      }
      count = value.numel();
    }
    const uint64_t bytes = static_cast<uint64_t>(count) * 4;
    header << "],\"data_offsets\":[" << offset << "," << offset + bytes << "]}";
    offset += bytes;
  }
  header << "}";

  // Заголовок дополняется пробелами так, чтобы данные начинались со
  // смещения, кратного восьми.
  //
  // Нашему читателю это безразлично: он берёт данные по смещению и копирует
  // их. Но файл, который мы называем safetensors, читают и другие, а читатель,
  // отображающий файл в память, обращается к массиву float прямо в отображении
  // — и на невыровненном начале спотыкается тем сильнее, чем шире у него
  // команда загрузки.
  //
  // Честно про источник: что именно делает эталонная реализация, здесь не
  // проверено — её исходник не читался. Довод другой и самодостаточный:
  // выравнивание ничего не стоит, ничего не ломает и снимает целый класс
  // чужих отказов. Пробелы законны внутри JSON, и то, что наш разбор их
  // переживает, проверено тестом рядом.
  std::string header_text = header.str();
  const std::size_t padding = (8 - ((header_text.size() + 8) % 8)) % 8;
  header_text.append(padding, ' ');

  std::ofstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось создать " << path);

  const uint64_t length = header_text.size();
  char bytes[8];
  for (int i = 0; i < 8; ++i) {
    bytes[i] = static_cast<char>((length >> (8 * i)) & 0xFFu);
  }
  file.write(bytes, 8);
  file.write(header_text.data(),
             static_cast<std::streamsize>(header_text.size()));

  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (!tensors[i].integer_shape.empty()) {
      for (std::size_t k = 0; k < tensors[i].integers.size(); ++k) {
        const uint32_t word = static_cast<uint32_t>(tensors[i].integers[k]);
        const char le[4] = {static_cast<char>(word & 0xFFu),
                            static_cast<char>((word >> 8) & 0xFFu),
                            static_cast<char>((word >> 16) & 0xFFu),
                            static_cast<char>((word >> 24) & 0xFFu)};
        file.write(le, 4);
      }
      continue;
    }
    const Tensor dense = tensors[i].value.contiguous();
    file.write(reinterpret_cast<const char*>(dense.data()),
               static_cast<std::streamsize>(dense.numel() * sizeof(float)));
  }
  LLM_CHECK_MSG(file.good(), "запись " << path << " не удалась");
}

namespace {

// Читает один параметр башни: сводит ядро свёртки в матрицу и транспонирует
// матрицы (выход, вход) в нашу раскладку. Форма проверяется точно.
void load_vision_parameter(const SafeTensors& file, const std::string& name,
                           const nn::VisionParameter& p) {
  LLM_CHECK_MSG(file.has(name), "в файле нет тензора " << name);
  Tensor value = file.read(name);
  if (p.conv_taps) {
    // (Cout, Cin, kh, kw) -> (kh * kw * Cin, Cout), строка в порядке (ky, kx,
    // канал): так её умножает im2col.
    LLM_CHECK_MSG(value.rank() == 4,
                  name << ": ждали ранг 4 у свёртки, а " << value.rank());
    const Tensor dense = value.contiguous();
    const int64_t cout = dense.dim(0);
    const int64_t cin = dense.dim(1);
    const int64_t kh = dense.dim(2);
    const int64_t kw = dense.dim(3);
    Tensor out = Tensor::uninitialized(Shape({kh * kw * cin, cout}));
    for (int64_t o = 0; o < cout; ++o)
      for (int64_t c = 0; c < cin; ++c)
        for (int64_t y = 0; y < kh; ++y)
          for (int64_t x = 0; x < kw; ++x)
            out.data()[((y * kw + x) * cin + c) * cout + o] =
                dense.data()[((o * cin + c) * kh + y) * kw + x];
    value = out;
  }
  if (p.depthwise_taps) {
    LLM_CHECK_MSG(value.rank() == 4 && value.dim(1) == 1,
                  name << ": ждали (C, 1, kh, kw) у depthwise-свёртки, а "
                       << value.shape());
    const Tensor dense = value.contiguous();
    const int64_t channels = dense.dim(0);
    const int64_t taps = dense.dim(2) * dense.dim(3);
    Tensor out = Tensor::uninitialized(Shape({taps, channels}));
    for (int64_t c = 0; c < channels; ++c)
      for (int64_t t = 0; t < taps; ++t)
        out.data()[t * channels + c] = dense.data()[c * taps + t];
    value = out;
  }
  if (p.merge_leading) {
    const int64_t last = value.dim(value.rank() - 1);
    value = value.contiguous().reshape(Shape({value.numel() / last, last}));
  }
  if (p.flatten) {
    // (E, C, [T,] P, P) -> (E, C * [T *] P * P): порядок осей патча тот же,
    // что выдаёт patchify_image / siglip_patchify.
    LLM_CHECK_MSG(value.rank() == p.source_rank, name << ": ждали ранг "
                                                      << p.source_rank << ", а "
                                                      << value.rank());
    value = value.contiguous().reshape(
        Shape({value.dim(0), value.numel() / value.dim(0)}));
  }
  if (p.transpose) {
    LLM_CHECK_MSG(value.rank() == 2, name << ": ждали матрицу");
    value = transpose_matrix(value);
  }
  Tensor& target = p.value->value();
  if (value.numel() == 1 && target.numel() == 1) {
    // Скаляры (границы Gemma4ClippableLinear) в файле — нуль осей, у нас
    // тензор из одного числа.
    value = value.contiguous().reshape(target.shape());
  }
  LLM_CHECK_MSG(value.shape() == target.shape(),
                name << ": форма " << value.shape() << ", а башне нужна "
                     << target.shape());
  const Tensor dense = value.contiguous();
  std::copy(dense.data(), dense.data() + dense.numel(), target.data());
}

}  // namespace

HfImportReport import_t5gemma_weights(const SafeTensors& file,
                                      const HfConfig& config,
                                      nn::Model* encoder, nn::Model* decoder) {
  LLM_CHECK(encoder != nullptr && decoder != nullptr);
  LLM_CHECK_MSG(config.t5gemma,
                "описание модели — не T5Gemma: у него нет энкодера");
  const std::string enc_prefix = "model.encoder.";
  const std::string dec_prefix = "model.decoder.";
  // Имена слоёв Gemma 2 в нашем читателе: input_layernorm — перед
  // самовниманием, post_attention_layernorm — после него.
  const auto self_names = [](std::string rest) {
    const std::string pre = "pre_self_attn_layernorm";
    const std::string post = "post_self_attn_layernorm";
    std::size_t at = rest.find(pre);
    if (at != std::string::npos) {
      rest.replace(at, pre.size(), "input_layernorm");
    } else if ((at = rest.find(post)) != std::string::npos) {
      rest.replace(at, post.size(), "post_attention_layernorm");
    }
    return rest;
  };
  const SafeTensors encoder_view =
      file.with_names([&](const std::string& name) -> std::string {
        if (name.compare(0, enc_prefix.size(), enc_prefix) == 0) {
          return "model." + self_names(name.substr(enc_prefix.size()));
        }
        return "other." + name;
      });
  const SafeTensors decoder_view =
      file.with_names([&](const std::string& name) -> std::string {
        if (name.compare(0, dec_prefix.size(), dec_prefix) == 0) {
          const std::string rest = name.substr(dec_prefix.size());
          if (rest.find("cross_attn") != std::string::npos ||
              rest.find("_cross_attn_layernorm") != std::string::npos) {
            return "cross." + rest;
          }
          return "model." + self_names(rest);
        }
        if (name == "lm_head.out_proj.weight") {
          return "lm_head.weight";
        }
        return "other." + name;
      });

  HfConfig enc_config;
  enc_config.model = config.encoder_model;
  enc_config.tie_embeddings = true;
  HfConfig dec_config = config;
  dec_config.t5gemma = false;

  HfImportReport report;
  const HfImportReport enc_report =
      import_hf_weights(encoder_view, enc_config, encoder);
  // Декодер со своими перекрёстными тензорами: общий читатель их не знает, и
  // они читаются ниже; пока модель считается Gemma 2 без них.
  nn::ModelConfig plain_decoder = decoder->config();
  const HfImportReport dec_report =
      import_hf_weights(decoder_view, dec_config, decoder);

  std::vector<nn::NamedParameter> parameters = decoder->parameters();
  int64_t cross_used = 0;
  const std::vector<std::string> pieces = {"q", "k", "v", "o"};
  const char* const ours[4] = {"query", "key", "value", "output"};
  std::vector<std::string> cross_names;
  for (int64_t layer = 0; layer < plain_decoder.n_layers; ++layer) {
    const std::string from =
        dec_prefix + "layers." + std::to_string(layer) + ".";
    const std::string to = "block." + std::to_string(layer) + ".";
    for (int i = 0; i < 4; ++i) {
      const std::string name =
          from + "cross_attn." + pieces[i] + "_proj.weight";
      const nn::NamedParameter* slot = find_parameter(
          &parameters, to + "cross_attention." + ours[i] + ".weight");
      copy_into(transpose_matrix(file.read(name)), slot, name,
                &report.values_copied);
      cross_names.push_back(name);
      ++cross_used;
    }
    const std::pair<std::string, std::string> norms[2] = {
        {from + "pre_cross_attn_layernorm.weight", to + "cross_norm.weight"},
        {from + "post_cross_attn_layernorm.weight",
         to + "cross_post_norm.weight"}};
    for (int i = 0; i < 2; ++i) {
      const nn::NamedParameter* slot =
          find_parameter(&parameters, norms[i].second);
      copy_into(file.read(norms[i].first), slot, norms[i].first,
                &report.values_copied);
      cross_names.push_back(norms[i].first);
      ++cross_used;
    }
  }
  report.values_copied += enc_report.values_copied + dec_report.values_copied;
  report.tensors_used =
      enc_report.tensors_used + dec_report.tensors_used + cross_used;
  const auto leftover = [&](const std::vector<std::string>& names) {
    for (std::size_t i = 0; i < names.size(); ++i) {
      const std::string& n = names[i];
      if (n.compare(0, 6, "other.") == 0 || n.compare(0, 6, "cross.") == 0) {
        continue;
      }
      report.unused.push_back(n);
    }
  };
  // Не прочитанное энкодером — всё, что названо «other.» (то есть не его) и
  // не вошло в список; не прочитанное декодером — свои «model.*». Тензор файла
  // считается лишним, если его не взял ни тот, ни другой.
  leftover(enc_report.unused);
  leftover(dec_report.unused);
  return report;
}

HfImportReport import_t5gemma2_weights(const SafeTensors& file,
                                       const HfConfig& config,
                                       nn::Model* encoder, nn::Model* decoder,
                                       nn::SiglipEncoder* tower) {
  LLM_CHECK(encoder != nullptr && decoder != nullptr);
  LLM_CHECK_MSG(config.t5gemma2, "описание модели — не T5Gemma 2");
  LLM_CHECK_MSG(!config.has_siglip || tower != nullptr,
                "у описания есть башня SigLIP, а приёмника для неё не дали");
  const std::string enc_prefix = "model.encoder.text_model.";
  const std::string dec_prefix = "model.decoder.";
  const std::string embed = "embed_tokens.weight";
  const std::string eoi = "embed_tokens.eoi_embedding";
  const bool has_enc_embed = file.has(enc_prefix + embed);
  const bool has_dec_embed = file.has(dec_prefix + embed);
  LLM_CHECK_MSG(has_enc_embed || has_dec_embed,
                "в файле нет таблицы эмбеддингов ни у энкодера, ни у "
                "декодера");
  const auto self_names = [](std::string rest) {
    const std::string pre = "pre_self_attn_layernorm";
    const std::string post = "post_self_attn_layernorm";
    std::size_t at = rest.find(pre);
    if (at != std::string::npos) {
      rest.replace(at, pre.size(), "input_layernorm");
    } else if ((at = rest.find(post)) != std::string::npos) {
      rest.replace(at, post.size(), "post_attention_layernorm");
    }
    return rest;
  };
  const SafeTensors encoder_view =
      file.with_names([&](const std::string& name) -> std::string {
        if (name.compare(0, enc_prefix.size(), enc_prefix) == 0) {
          const std::string rest = name.substr(enc_prefix.size());
          if (rest == eoi) return "other." + name;
          return "model." + self_names(rest);
        }
        if (!has_enc_embed && name == dec_prefix + embed) {
          return "model." + embed;
        }
        return "other." + name;
      });
  const SafeTensors decoder_view =
      file.with_names([&](const std::string& name) -> std::string {
        if (name.compare(0, dec_prefix.size(), dec_prefix) == 0) {
          const std::string rest = name.substr(dec_prefix.size());
          if (rest == eoi) return "other." + name;
          return "model." + self_names(rest);
        }
        if (!has_dec_embed && name == enc_prefix + embed) {
          return "model." + embed;
        }
        if (name == "lm_head.out_proj.weight") {
          return "lm_head.weight";
        }
        return "other." + name;
      });

  HfConfig enc_config;
  enc_config.model = config.encoder_model;
  enc_config.tie_embeddings = true;
  HfConfig dec_config = config;
  dec_config.t5gemma2 = false;

  const HfImportReport enc_report =
      import_hf_weights(encoder_view, enc_config, encoder);
  const HfImportReport dec_report =
      import_hf_weights(decoder_view, dec_config, decoder);

  HfImportReport report;
  report.values_copied = enc_report.values_copied + dec_report.values_copied;
  report.tensors_used = enc_report.tensors_used + dec_report.tensors_used;

  // eoi_embedding: у модели он один параметр, а в файле может быть любая из
  // двух копий.
  const std::string enc_eoi = enc_prefix + eoi;
  const std::string dec_eoi = dec_prefix + eoi;
  LLM_CHECK_MSG(file.has(enc_eoi) || file.has(dec_eoi),
                "в файле нет eoi_embedding ни у энкодера, ни у декодера");
  nn::Model* const models[2] = {encoder, decoder};
  for (int i = 0; i < 2; ++i) {
    std::vector<nn::NamedParameter> parameters = models[i]->parameters();
    const std::string& name =
        (i == 0 ? (file.has(enc_eoi) ? enc_eoi : dec_eoi)
                : (file.has(dec_eoi) ? dec_eoi : enc_eoi));
    copy_into(file.read(name), find_parameter(&parameters, "eoi_embedding"),
              name, &report.values_copied);
    ++report.tensors_used;
  }

  if (tower != nullptr) {
    const std::string vision = "model.encoder.";
    const SafeTensors vision_view =
        file.with_names([&](const std::string& name) -> std::string {
          if (name.compare(0, vision.size(), vision) == 0) {
            const std::string rest = name.substr(vision.size());
            if (rest.compare(0, 13, "vision_tower.") == 0 ||
                rest.compare(0, 21, "multi_modal_projector") == 0) {
              return "model." + rest;
            }
          }
          return "other." + name;
        });
    report.tensors_used += import_siglip_weights(vision_view, tower);
  }

  const auto leftover = [&](const std::vector<std::string>& names) {
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (names[i].compare(0, 6, "other.") != 0) {
        report.unused.push_back(names[i]);
      }
    }
  };
  leftover(enc_report.unused);
  leftover(dec_report.unused);
  return report;
}

int64_t import_deepseek_vl_weights(const SafeTensors& file,
                                   nn::DeepseekVlEncoder* encoder) {
  LLM_CHECK(encoder != nullptr);
  // Приставка модели: model. у нынешней выкладки, без неё у прежней.
  std::string root = "model.";
  if (!file.has("model.aligner." + std::string(encoder->config().hybrid
                                                   ? "vision_proj.weight"
                                                   : "linear1.weight"))) {
    root = "";
  }
  const char* const tower_options[2] = {"vision_model.vision_model.",
                                        "vision_model."};
  std::string tower;
  bool found = false;
  for (int i = 0; i < 2 && !found; ++i) {
    if (file.has(root + tower_options[i] +
                 "embeddings.patch_embedding.weight")) {
      tower = root + tower_options[i];
      found = true;
    }
  }
  LLM_CHECK_MSG(found,
                "в файле нет башни SigLIP (" << root << "vision_model.*)");
  int64_t used = 0;
  std::vector<nn::VisionParameter> low = encoder->siglip().tower_parameters();
  for (std::size_t i = 0; i < low.size(); ++i) {
    low[i].source_rank = 4;
    load_vision_parameter(file, tower + low[i].name, low[i]);
    ++used;
  }
  const std::vector<nn::VisionParameter> aligner =
      encoder->aligner_parameters();
  for (std::size_t i = 0; i < aligner.size(); ++i) {
    load_vision_parameter(file, root + aligner[i].name, aligner[i]);
    ++used;
  }
  const std::vector<nn::VisionParameter> high = encoder->high_res_parameters();
  for (std::size_t i = 0; i < high.size(); ++i) {
    load_vision_parameter(file, root + high[i].name, high[i]);
    ++used;
  }
  return used;
}

int64_t import_siglip_weights(const SafeTensors& file,
                              nn::SiglipEncoder* tower) {
  LLM_CHECK(tower != nullptr);
  // Приставка башни: прежняя выкладка держит SiglipVisionModel с вложенным
  // vision_model, нынешняя — без него; поверх — model. у нынешней обёртки
  // Gemma3Model. Выбирается по тензору-метке, а не «что найдётся».
  const char* const tower_options[6] = {
      "vision_tower.vision_model.",
      "model.vision_tower.vision_model.",
      "model.vision_tower.",
      "vision_tower.",
      "model.model.vision_tower.vision_model.",
      "model.model.vision_tower."};
  std::string prefix;
  for (int i = 0; i < 6 && prefix.empty(); ++i) {
    if (file.has(std::string(tower_options[i]) +
                 "embeddings.patch_embedding.weight")) {
      prefix = tower_options[i];
    }
  }
  LLM_CHECK_MSG(!prefix.empty(),
                "в файле нет весов башни SigLIP (vision_tower.*)");
  const char* const projector_options[3] = {
      "multi_modal_projector.", "model.multi_modal_projector.",
      "model.model.multi_modal_projector."};
  std::string projector;
  for (int i = 0; i < 3 && projector.empty(); ++i) {
    if (file.has(std::string(projector_options[i]) +
                 (tower->config().linear_projector
                      ? "linear.weight"
                      : "mm_input_projection_weight"))) {
      projector = projector_options[i];
    }
  }
  LLM_CHECK_MSG(!projector.empty(),
                "в файле нет проектора (multi_modal_projector.*)");
  int64_t used = 0;
  std::vector<nn::VisionParameter> parameters = tower->tower_parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    parameters[i].source_rank = 4;
    load_vision_parameter(file, prefix + parameters[i].name, parameters[i]);
    ++used;
  }
  const std::vector<nn::VisionParameter> heads = tower->projector_parameters();
  for (std::size_t i = 0; i < heads.size(); ++i) {
    load_vision_parameter(file, projector + heads[i].name, heads[i]);
    ++used;
  }
  return used;
}

int64_t import_gemma3n_audio_weights(const SafeTensors& file,
                                     nn::Gemma3nAudioEncoder* encoder) {
  LLM_CHECK(encoder != nullptr);
  int64_t used = 0;
  const std::vector<nn::VisionParameter> tower = encoder->tower_parameters();
  for (std::size_t i = 0; i < tower.size(); ++i) {
    load_vision_parameter(file, "model.audio_tower." + tower[i].name, tower[i]);
    ++used;
  }
  const std::vector<nn::VisionParameter> embedder =
      encoder->embedder_parameters();
  for (std::size_t i = 0; i < embedder.size(); ++i) {
    load_vision_parameter(file, "model.embed_audio." + embedder[i].name,
                          embedder[i]);
    ++used;
  }
  return used;
}

int64_t import_gemma4_audio_weights(const SafeTensors& file,
                                    nn::Gemma4AudioEncoder* encoder) {
  LLM_CHECK(encoder != nullptr);
  int64_t used = 0;
  const std::vector<nn::VisionParameter> tower = encoder->tower_parameters();
  for (std::size_t i = 0; i < tower.size(); ++i) {
    load_vision_parameter(file, "model.audio_tower." + tower[i].name, tower[i]);
    ++used;
  }
  const std::vector<nn::VisionParameter> embedder =
      encoder->embedder_parameters();
  for (std::size_t i = 0; i < embedder.size(); ++i) {
    load_vision_parameter(file, "model.embed_audio." + embedder[i].name,
                          embedder[i]);
    ++used;
  }
  return used;
}

int64_t import_gemma4_vision_weights(const SafeTensors& file,
                                     nn::Gemma4VisionEncoder* encoder) {
  LLM_CHECK(encoder != nullptr);
  int64_t used = 0;
  const std::vector<nn::VisionParameter> tower = encoder->tower_parameters();
  for (std::size_t i = 0; i < tower.size(); ++i) {
    load_vision_parameter(file, "model.vision_tower." + tower[i].name,
                          tower[i]);
    ++used;
  }
  const std::vector<nn::VisionParameter> embedder =
      encoder->embedder_parameters();
  for (std::size_t i = 0; i < embedder.size(); ++i) {
    load_vision_parameter(file, "model.embed_vision." + embedder[i].name,
                          embedder[i]);
    ++used;
  }
  return used;
}

int64_t import_gemma3n_vision_weights(const SafeTensors& file,
                                      nn::MobileNetV5Encoder* encoder) {
  LLM_CHECK(encoder != nullptr);
  // Приставка башни: model.vision_tower.timm_model. у нынешней выкладки,
  // vision_tower.timm_model. — у прежней; выбирается по тензору-метке.
  const char* const options[2] = {"model.vision_tower.timm_model.",
                                  "vision_tower.timm_model."};
  std::string tower_prefix;
  for (int i = 0; i < 2 && tower_prefix.empty(); ++i)
    if (file.has(std::string(options[i]) + "conv_stem.conv.weight"))
      tower_prefix = options[i];
  LLM_CHECK_MSG(!tower_prefix.empty(),
                "в файле нет башни MobileNetV5 (vision_tower.timm_model.*)");
  const std::string embed_prefix = tower_prefix.compare(0, 6, "model.") == 0
                                       ? "model.embed_vision."
                                       : "embed_vision.";
  int64_t used = 0;
  const std::vector<nn::VisionParameter> tower = encoder->tower_parameters();
  for (std::size_t i = 0; i < tower.size(); ++i) {
    load_vision_parameter(file, tower_prefix + tower[i].name, tower[i]);
    ++used;
  }
  const std::vector<nn::VisionParameter> embedder =
      encoder->embedder_parameters();
  for (std::size_t i = 0; i < embedder.size(); ++i) {
    load_vision_parameter(file, embed_prefix + embedder[i].name, embedder[i]);
    ++used;
  }
  return used;
}

int64_t import_vision_weights(const SafeTensors& file,
                              nn::VisionEncoder* tower) {
  LLM_CHECK(tower != nullptr);
  // Приставка одна на весь файл: смешанных выкладок не бывает, а выбрать
  // тензор «откуда придётся» значило бы читать чужой.
  std::string prefix;
  const char* const options[2] = {"visual.", "model.visual."};
  for (int i = 0; i < 2 && prefix.empty(); ++i) {
    if (file.has(std::string(options[i]) + "patch_embed.proj.weight")) {
      prefix = options[i];
    }
  }
  LLM_CHECK_MSG(!prefix.empty(),
                "в файле нет весов зрительной башни (visual.patch_embed."
                "proj.weight или model.visual.patch_embed.proj.weight)");
  int64_t used = 0;
  const std::vector<nn::VisionParameter> parameters = tower->parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    load_vision_parameter(file, prefix + parameters[i].name, parameters[i]);
    ++used;
  }
  return used;
}

}  // namespace serialize
}  // namespace llm
