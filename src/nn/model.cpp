#include "nn/model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"
#include "core/thread_pool.h"
#include "nn/dropout.h"
#include "ops/elementwise.h"
#include "ops/loss.h"
#include "ops/matmul.h"
#include "ops/nn.h"
#include "ops/top_k.h"

namespace llm {
namespace nn {
namespace {

using autograd::Var;

Tensor normal_tensor(const Shape& shape, float stddev, Rng* rng) {
  Tensor tensor = Tensor::uninitialized(shape);
  Span<float> values = tensor.flat();
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = rng->normal(0.0f, stddev);
  }
  return tensor;
}

// Веса выходных проекций инициализируются меньшими, чем остальные.
//
// Каждый слой добавляет в остаточный поток два вклада — от внимания и от FFN.
// Без поправки дисперсия потока растёт пропорционально глубине, и к последнему
// слою активации выходят из рабочего диапазона. Деление на sqrt(2 * n_layers)
// держит дисперсию примерно постоянной по глубине.
float residual_init_std(const ModelConfig& config) {
  return config.init_std /
         std::sqrt(2.0f * static_cast<float>(config.n_layers));
}

}  // namespace

// Штраф балансировки из Switch Transformer: E * sum_e f_e * P_e.
//
//   f_e — доля назначений, попавших к эксперту e: сколько токенов он получил,
//         делённое на число токенов. Сумма f_e по экспертам равна числу
//         экспертов на токен, а не единице, — так в их реализации
//         (modeling_qwen3_moe.py:555-560), где счётчик не делится на k.
//   P_e — средняя по токенам вероятность, которую роутер выдал эксперту e.
//         Сумма по экспертам равна единице.
//
// Градиент идёт только через P_e: назначения дискретны. При ровных
// вероятностях величина равна k при любых назначениях — E * (1/E) * sum f_e, —
// а перекос её повышает: вероятность растёт как раз у тех экспертов, которым и
// так достаётся больше токенов. Строгой нижней границей k не является: на
// обученной модели замер давал 1.9945 при k = 2.
//
// Отличие от их кода названо честно: они складывают счётчики и вероятности по
// ВСЕМ слоям и делят на общее число строк, то есть штрафуют сводную
// статистику стека (там же, :542-573). Здесь штраф считается послойно и
// усредняется. Это строже: сводная статистика может оказаться ровной при
// перекосе в каждом отдельном слое, и за таким перекосом их штраф не следит.
// Величина при равновесии у обоих одна и та же — k, — поэтому коэффициент
// переносится без пересчёта.
Var router_balance(const RouterTrace& trace, int64_t experts) {
  LLM_CHECK(!trace.empty());
  Var total;
  for (std::size_t layer = 0; layer < trace.size(); ++layer) {
    const RouterRecord& record = trace[layer];
    const int64_t tokens = record.probabilities.shape().dim(0);
    LLM_CHECK_GT(tokens, static_cast<int64_t>(0));
    LLM_CHECK_EQ(record.assignments.numel(), experts);

    Tensor fractions = Tensor::uninitialized(Shape({experts}));
    for (int64_t expert = 0; expert < experts; ++expert) {
      fractions.data()[expert] =
          record.assignments.data()[expert] / static_cast<float>(tokens);
    }
    const Var mean_probability =
        autograd::mean(record.probabilities, std::vector<int>({0}), false);
    const Var term = autograd::sum_all(
        autograd::mul(mean_probability, Var::constant(std::move(fractions))));
    total = layer == 0 ? term : autograd::add(total, term);
  }
  // Множитель E из определения и деление на число слоёв из усреднения.
  return autograd::mul_scalar(
      total, static_cast<float>(experts) / static_cast<float>(trace.size()));
}

namespace {}  // namespace

Norm::Norm(const ModelConfig& config, Rng* rng)
    : kind_(config.norm),
      eps_(config.norm_eps),
      zero_centered_(config.zero_centered_norm) {
  // Генератор не используется: нормировка стартует с тождественного
  // преобразования, а не со случайных весов. Аргумент оставлен ради
  // единообразия с остальными слоями.
  (void)rng;
  // Стартовое значение зависит от соглашения, и это не вкусовщина: нормировка
  // обязана начинаться с тождественного преобразования. При обычном весе это
  // единица, при нулевом центре — ноль, потому что множителем служит (1 + w).
  // Перепутать здесь значило бы начать обучение с удвоенного или нулевого
  // масштаба на каждой нормировке.
  weight_ = Var::leaf(Tensor::full(Shape({config.d_model}),
                                   config.zero_centered_norm ? 0.0f : 1.0f),
                      true, "norm.weight");
  if (kind_ == NormKind::kLayerNorm) {
    bias_ =
        Var::leaf(Tensor::zeros(Shape({config.d_model})), true, "norm.bias");
  }
}

Var Norm::forward(const Var& input) const {
  if (kind_ == NormKind::kLayerNorm) {
    return autograd::layer_norm(input, weight_, bias_, eps_);
  }
  return autograd::rms_norm(input, weight_, eps_, zero_centered_);
}

void Norm::freeze() {
  weight_ = Var::constant(weight_.value());
  if (kind_ == NormKind::kLayerNorm) {
    bias_ = Var::constant(bias_.value());
  }
}

void Norm::collect(const std::string& prefix,
                   std::vector<NamedParameter>* out) {
  NamedParameter weight;
  weight.name = prefix + ".weight";
  weight.value = &weight_;
  out->push_back(weight);
  if (kind_ == NormKind::kLayerNorm) {
    NamedParameter bias;
    bias.name = prefix + ".bias";
    bias.value = &bias_;
    out->push_back(bias);
  }
}

Linear::Linear(int64_t in_features, int64_t out_features, float init_std,
               Rng* rng, bool with_bias, WeightStorage storage)
    : has_bias_(with_bias),
      quantized_only_(storage_is_quantized(storage)),
      four_bit_(storage_is_four_bit(storage)),
      in_features_(in_features),
      out_features_(out_features) {
  // Float-вес заводится только в обычном режиме. В kInt8Only его нет вовсе, и
  // это не оптимизация, а смысл режима: матрица в float не должна появиться в
  // памяти ни на мгновение, иначе модель, у которой она не помещается, не
  // загрузится. Свободный член ниже — малый вектор, он остаётся float.
  if (!quantized_only_) {
    weight_ = Var::leaf(
        normal_tensor(Shape({in_features, out_features}), init_std, rng), true,
        "linear.weight");
  }
  if (has_bias_) {
    // Нулями, а не случайно. У torch.nn.Linear свободный член разыгрывается
    // равномерно, но здесь он либо перезапишется чужими весами при импорте,
    // либо обучается с нуля — и во втором случае нулевой старт означает, что
    // слой начинается ровно линейным, без произвольного сдвига. Заодно это
    // НЕ ТРАТИТ случайных чисел: поток rng остаётся тем же, что у слоя без
    // свободного члена, и веса модели от появления этого признака не
    // меняются.
    bias_ =
        Var::leaf(Tensor::zeros(Shape({out_features})), true, "linear.bias");
  }
}

void Linear::drop_half() {
  // shrink_to_fit, а не только clear: у крупной модели копия занимает
  // мегабайты, и держать их после того, как они стали недействительны, значит
  // просто терять память.
  half_.clear();
  std::vector<Half>().swap(half_);
}

void Linear::pack_half() {
  LLM_CHECK_MSG(!quantized_only_,
                "у слоя нет float-веса (режим kInt8Only): половинную копию "
                "делать не из чего");
  const Tensor& value = weight_.value();
  half_.resize(static_cast<std::size_t>(value.numel()));
  const Tensor dense = value.is_contiguous() ? value : value.contiguous();
  floats_to_half(dense.data(), half_.data(), dense.numel());
}

int64_t Linear::pack_int8() {
  // В режиме kInt4Only единственная копия лежит в четырёх разрядах, и
  // поднять её в восемь значило бы выдумать точность, которой нет.
  LLM_CHECK_MSG(!four_bit_,
                "у слоя вес только в четырёх разрядах (режим kInt4Only): "
                "в восемь разрядов его не вернуть");
  // В режиме kInt8Only вес УЖЕ квантован, и квантовать больше нечего.
  if (quantized_only_) {
    return int8_.bytes();
  }
  drop_int4();
  int8_ = quantize_weights_int8(weight_.value());
  return int8_.bytes();
}

int64_t Linear::pack_int4() {
  // В режиме kInt4Only вес УЖЕ в четырёх разрядах: квантовать нечего, копия
  // одна, и она же считает.
  if (four_bit_) {
    return int4_.bytes();
  }
  LLM_CHECK_MSG(!quantized_only_,
                "у слоя нет float-веса (режим kInt8Only): в четыре разряда "
                "квантовать нечего");
  drop_int8();
  int4_ = quantize_weights_int4(weight_.value());
  return int4_.bytes();
}

void Linear::drop_int4() {
  // В режиме kInt4Only это единственная копия веса (как drop_int8 у kInt8Only).
  if (four_bit_) {
    return;
  }
  int4_.values.clear();
  int4_.scales.clear();
  std::vector<uint8_t>().swap(int4_.values);
  std::vector<float>().swap(int4_.scales);
}

void Linear::drop_int8() {
  // В режиме kInt8Only квантованная матрица — единственная копия веса, и
  // сбросить её значило бы уничтожить сам вес. Поэтому там не делается ничего.
  if (quantized_only_) {
    return;
  }
  // Как и у drop_half: память отдаётся, а не только забывается.
  int8_.values.clear();
  int8_.scales.clear();
  std::vector<int8_t>().swap(int8_.values);
  std::vector<float>().swap(int8_.scales);
}

Var Linear::forward_quantized_only(const Var& input) const {
  LLM_CHECK_MSG(!autograd::grad_enabled(),
                "у слоя нет float-веса (режим kInt8Only), градиент до него "
                "считать не к чему: модель с такими весами работает только "
                "внутри NoGradGuard");
  LLM_CHECK_MSG(four_bit_ ? !int4_.values.empty() : !int8_.values.empty(),
                "веса слоя не загружены: модель в режиме kInt8Only/kInt4Only "
                "нужно заполнить через weight_slots() и вызвать "
                "finish_loading()");
  const Tensor& x = input.value();
  LLM_CHECK_MSG(x.rank() >= 2 && x.dim(-1) == in_features_,
                "вход " << x.shape() << " не подходит слою на " << in_features_
                        << " входов");
  const int64_t rows = x.numel() / in_features_;
  Tensor result;
  if (four_bit_) {
    if (rows <= kInt4OnlyMaxRows && x.rank() <= 3) {
      result = ops::matmul_int4(x, int4_.matrix());
    } else {
      LLM_CHECK_MSG(x.rank() <= 3, "ранг входа больше трёх не поддержан");
      result = ops::matmul_dequantized(x, int4_.matrix());
    }
  } else if (rows <= kInt8OnlyMaxRows && x.rank() <= 3) {
    result = ops::matmul_int8(x, int8_.matrix());
  } else {
    // Строк больше порога: целочисленный проход медленнее восстановления
    // весов (kInt8OnlyMaxRows), а float-веса нет. Веса восстанавливаются
    // кусками и идут в обычный GEMM.
    LLM_CHECK_MSG(x.rank() <= 3, "ранг входа больше трёх не поддержан");
    result = ops::matmul_dequantized(x, int8_.matrix());
  }
  const Var quantized = Var::constant(std::move(result));
  return has_bias_ ? autograd::add(quantized, bias_) : quantized;
}

Var Linear::forward(const Var& input) const {
  if (quantized_only_) {
    return forward_quantized_only(input);
  }
  // Квантованный путь — только на прямом проходе без градиента и только при
  // малом числе строк: на большом он медленнее обычного (kInt8MaxRows).
  // Ранг больше трёх matmul_int8 не принимает, и такие входы идут по обычному
  // пути, а не падают.
  if (uses_int4() && !autograd::grad_enabled() && input.shape().rank() <= 3 &&
      input.shape().rank() >= 2) {
    const int64_t width = input.shape().dim(input.shape().rank() - 1);
    const int64_t rows = width == 0 ? 0 : input.value().numel() / width;
    if (rows <= kInt4MaxRows) {
      const Var quantized =
          Var::constant(ops::matmul_int4(input.value(), int4_.matrix()));
      return has_bias_ ? autograd::add(quantized, bias_) : quantized;
    }
  }
  if (uses_int8() && !autograd::grad_enabled() && input.shape().rank() <= 3 &&
      input.shape().rank() >= 2) {
    const int64_t width = input.shape().dim(input.shape().rank() - 1);
    const int64_t rows = width == 0 ? 0 : input.value().numel() / width;
    if (rows <= kInt8MaxRows) {
      const Var quantized =
          Var::constant(ops::matmul_int8(input.value(), int8_.matrix()));
      return has_bias_ ? autograd::add(quantized, bias_) : quantized;
    }
  }
  if (uses_half() && !autograd::grad_enabled()) {
    // Лента здесь не строится, и это не упрощение ради краткости: половинная
    // разрядность применяется там, где градиента нет вовсе. Если построение
    // ленты включено, значит идёт обучение, и путь ниже — обычный.
    ops::HalfMatrix matrix;
    matrix.values = half_.data();
    matrix.rows = weight_.shape().dim(0);
    matrix.columns = weight_.shape().dim(1);
    const Var half_result =
        Var::constant(ops::matmul_half(input.value(), matrix));
    return has_bias_ ? autograd::add(half_result, bias_) : half_result;
  }
  // Порядок сложений задан и существен: сначала свободный член, потом
  // адаптер. Складываются три числа, а в плавающей арифметике (a + b) + c и
  // (a + c) + b — разные результаты, и разойдись здесь порядок между версиями,
  // вес чекпоинта остался бы прежним, а ответы изменились бы.
  const Var plain = autograd::matmul(input, weight_);
  const Var base = has_bias_ ? autograd::add(plain, bias_) : plain;
  if (!has_lora_) {
    return base;
  }
  // Порядок умножения существен: (x * A) * B требует двух умножений на узкие
  // матрицы, а (A * B) сначала построило бы полную матрицу размера
  // вход x выход — то есть ровно ту экономию, ради которой всё затевалось, и
  // потеряло бы.
  const Var adapter =
      autograd::matmul(autograd::matmul(input, lora_a_), lora_b_);
  return autograd::add(base, autograd::mul_scalar(adapter, lora_scale_));
}

void Linear::freeze() {
  // Значение остаётся, узел графа исчезает: градиент до веса больше не
  // доходит, и оптимизатор его не увидит. У слоя в режиме kInt8Only
  // градиента к весу нет изначально.
  if (!quantized_only_) {
    weight_ = Var::constant(weight_.value());
  }
  if (has_bias_) {
    bias_ = Var::constant(bias_.value());
  }
}

void Linear::enable_lora(int64_t rank, float alpha, Rng* rng) {
  LLM_CHECK_MSG(!quantized_only_,
                "у слоя нет float-веса (режим kInt8Only): адаптер LoRA "
                "вплавлять не во что");
  LLM_CHECK_GT(rank, static_cast<int64_t>(0));
  const int64_t in_features = weight_.shape().dim(0);
  const int64_t out_features = weight_.shape().dim(1);
  LLM_CHECK_MSG(rank < in_features && rank < out_features,
                "ранг " << rank << " не меньше размеров матрицы "
                        << weight_.shape() << " — экономии не будет");

  lora_a_ = Var::leaf(normal_tensor(Shape({in_features, rank}), 0.02f, rng),
                      true, "lora_a");
  // B начинается с нуля: пока она нулевая, адаптер не даёт вклада, и модель в
  // начале дообучения в точности совпадает с исходной.
  lora_b_ =
      Var::leaf(Tensor::zeros(Shape({rank, out_features})), true, "lora_b");
  lora_scale_ = alpha / static_cast<float>(rank);
  has_lora_ = true;
}

void Linear::merge_lora() {
  if (!has_lora_) {
    return;
  }
  // W += scale * A * B. После этого адаптер не нужен: он растворён в весе.
  const Tensor product = ops::matmul(lora_a_.value(), lora_b_.value());
  const Tensor scaled = ops::mul_scalar(product, lora_scale_);
  Tensor updated = weight_.value();
  ops::add_into(scaled, &updated);

  const bool trainable = weight_.requires_grad();
  weight_ = trainable ? Var::leaf(updated, true, "linear.weight")
                      : Var::constant(updated);
  lora_a_ = Var();
  lora_b_ = Var();
  lora_scale_ = 0.0f;
  has_lora_ = false;
  drop_half();
  drop_int8();
  drop_int4();
}

void Linear::collect(const std::string& prefix,
                     std::vector<NamedParameter>* out, Prepared prepared) {
  // Копия половинной разрядности сбрасывается здесь, и это не перестраховка.
  // Наружу отдаются ИЗМЕНЯЕМЫЕ ссылки на вес: так их берёт и оптимизатор, и
  // загрузка чекпоинта, и импорт чужой модели. После этого копия может
  // расходиться с весом, а расхождение это молчаливое — прямой проход считал
  // бы по старым весам и ничего бы не сказал.
  //
  // Нашлось разбором, а не падением. Последовательность «упаковать, навесить
  // адаптер, вплавить его» включала половинную разрядность обратно — вплавление
  // ставит has_lora_ в ложь, и признак uses_half снова становился истиной, — но
  // уже на копии, снятой до вплавления.
  //
  // Исключение ровно одно, и оно объявляется вызывающим: подсчёт параметров
  // ссылки только читает, менять ими нечего, и сбрасывать из-за подсчёта
  // рабочую копию значило бы замедлять модель фактом печати её размера.
  if (prepared == Prepared::kRelease) {
    drop_half();
    drop_int8();
    drop_int4();
  }

  NamedParameter parameter;
  parameter.name = prefix + ".weight";
  if (quantized_only_) {
    // Слот квантованной матрицы: наружу отдаётся не float-тензор (его нет), а
    // место, куда загрузчик положит квантованное.
    if (four_bit_) {
      parameter.quantized4 = &int4_;
    } else {
      parameter.quantized = &int8_;
    }
    parameter.depth = in_features_;
    parameter.width = out_features_;
  } else {
    parameter.value = &weight_;
  }
  out->push_back(parameter);

  if (has_bias_) {
    NamedParameter bias;
    bias.name = prefix + ".bias";
    bias.value = &bias_;
    out->push_back(bias);
  }

  if (has_lora_) {
    NamedParameter a;
    a.name = prefix + ".lora_a";
    a.value = &lora_a_;
    out->push_back(a);

    NamedParameter b;
    b.name = prefix + ".lora_b";
    b.value = &lora_b_;
    out->push_back(b);
  }
}

Attention::Attention(const ModelConfig& model_config, Rng* rng,
                     WeightStorage storage, bool shares_kv, int64_t layer)
    // Внимание видит конфигурацию СВОЕГО слоя: у глобальных слоёв Gemma 4 в ней
    // уже своя размерность головы, свои головы ключей и повёрнутая часть
    // (ModelConfig::for_layer), и дальше везде читается обычное head_dim().
    : config_(model_config.for_layer(layer)), shares_kv_(shares_kv) {
  const ModelConfig& config = config_;
  const int64_t d_model = config.d_model;
  // Свободные члены — у этих трёх и только у них; разбор в ModelConfig.
  const bool bias = config.attention_qkv_bias;
  query_ = Linear(d_model, config.query_width(), config.init_std, rng, bias,
                  storage);
  // Слой с общим KV ключей и значений не считает, и проекций у него нет.
  if (!shares_kv_) {
    key_ =
        Linear(d_model, config.kv_dim(), config.init_std, rng, bias, storage);
    // При k = v проекции значений нет: значения берутся из проекции ключей.
    if (!config.attention_k_eq_v) {
      value_ =
          Linear(d_model, config.kv_dim(), config.init_std, rng, bias, storage);
    }
  }
  if (config.value_norm) {
    value_norm_ = Var::constant(Tensor::full(Shape({config.head_dim()}), 1.0f));
  }
  // Вход выходной проекции — то, что отдаёт внимание, а не d_model. У Llama
  // это одно и то же, а при самостоятельной размерности головы — нет.
  output_ = Linear(config.attention_dim(), d_model, residual_init_std(config),
                   rng, config.attention_out_bias, storage);

  // Таблица частот заводится только при растяжении: пустая означает, что ядро
  // посчитает частоты само, тем же выражением, что и всегда.
  if (config.rope_scaling != ops::RopeScaling::kNone) {
    rope_frequencies_ = ops::rope_frequencies(
        config.rope_theta, config.rotary_width(), config.rope_stretch());
    rope_magnitude_ = ops::rope_magnitude(config.rope_stretch());
  } else if (config.rope_global_fraction > 0.0f &&
             config.layer_is_global(layer)) {
    // «Пропорциональный» поворот (rope_type = "proportional"): частота пары i
    // — theta^(-2i / head_dim) со знаменателем ПОЛНОЙ головы, хотя вращается
    // лишь доля пар (первые rotary_dim / 2 в нашей раскладке; остальные у них
    // получают нулевую частоту, то есть не вращаются). Обычное ядро взяло бы
    // знаменателем rotary_dim, и частоты вышли бы другими.
    const int64_t pairs = config.rotary_width() / 2;
    const double hd = static_cast<double>(config.head_dim());
    rope_frequencies_.resize(static_cast<std::size_t>(pairs));
    for (int64_t i = 0; i < pairs; ++i) {
      rope_frequencies_[static_cast<std::size_t>(i)] =
          1.0 / std::pow(static_cast<double>(config.rope_theta),
                         2.0 * static_cast<double>(i) / hd);
    }
  }

  if (config.qk_norm) {
    // Масштабы начинаются с тождественного преобразования: на старте
    // нормировка только делит на длину и ничего больше не меняет. При обычном
    // весе это единица, при нулевом центре — ноль; разбор в Norm::Norm.
    const float start = config.zero_centered_norm ? 0.0f : 1.0f;
    query_norm_ = Var::leaf(Tensor::full(Shape({config.head_dim()}), start),
                            true, "query_norm");
    if (!shares_kv_) {
      key_norm_ = Var::leaf(Tensor::full(Shape({config.head_dim()}), start),
                            true, "key_norm");
    }
  }

  // Стоки заводятся последними, то есть случайные числа тратятся после всех
  // проекций. Разброс тот же, что у весов, — так у них
  // (modeling_gpt_oss.py:405). Нулём ставить было бы НЕ «выключено»: нуль в
  // логитах означает экспоненту единица, и сток всё равно забирал бы свою
  // долю массы.
  if (config.attention_sinks) {
    sinks_ =
        Var::leaf(normal_tensor(Shape({config.n_heads}), config.init_std, rng),
                  true, "sinks");
  }
}

Var Attention::split_heads(const Var& input, int64_t batch, int64_t seq,
                           int64_t heads) const {
  // (b, t, heads * hd) -> (b, heads, t, hd).
  //
  // Головы — это просто разбиение выходной размерности одной проекции, а не
  // отдельные матрицы. Перестановка нужна, чтобы позиция оказалась
  // предпоследней осью: этого требуют и RoPE, и умножение запросов на ключи.
  const Var reshaped =
      autograd::reshape(input, Shape({batch, seq, heads, config_.head_dim()}));
  return autograd::permute(reshaped, {0, 2, 1, 3});
}

Var repeat_kv(const Var& input, int64_t batch, int64_t kv_heads,
              int64_t repeats, int64_t seq, int64_t head_dim) {
  if (repeats == 1) {
    return input;  // обычное многоголовое внимание, размножать нечего
  }
  // Голова ключей повторяется подряд: голова запроса h пользуется головой
  // ключей h / repeats. Альтернативная раскладка (циклическая, h % kv_heads)
  // при обучении с нуля равноценна, но с чужими весами несовместима.
  const Var wide =
      autograd::reshape(input, Shape({batch, kv_heads, 1, seq, head_dim}));
  const Var repeated =
      autograd::expand(wide, Shape({batch, kv_heads, repeats, seq, head_dim}));
  return autograd::reshape(repeated,
                           Shape({batch, kv_heads * repeats, seq, head_dim}));
}

Var Attention::forward(const Var& input, int64_t position_offset,
                       KvCache* cache, int64_t layer, ForwardStats* stats,
                       const MropePositions* mrope, const SharedKv* reuse,
                       SharedKv* store, const AttentionReachPtr& reach,
                       const CrossMemory* memory) const {
  LLM_CHECK_MSG(
      input.shape().rank() == 3,
      "внимание ждёт (батч, позиция, канал), получено " << input.shape());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t heads = config_.n_heads;
  const int64_t head_dim = config_.head_dim();

  Var queries;
  Var output_gate;
  if (config_.attention_output_gate) {
    // Проекция запросов отдаёт по две размерности головы на каждую голову:
    // сначала сам запрос, потом вентиль. Поэтому форма (b, t, heads, 2 * hd), и
    // срез по последней оси делит их, не перемешивая головы между собой.
    //
    // Раскладка именно такая, а не «сначала все запросы, потом все вентили».
    // Разница не в удобстве: при неверном прочтении запросы одной головы
    // досталились бы вентилю другой, модель осталась бы работоспособной и
    // считала бы не то.
    const Var paired = autograd::reshape(
        query_.forward(input), Shape({batch, seq, heads, 2 * head_dim}));
    queries = autograd::permute(autograd::slice(paired, 3, 0, head_dim),
                                {0, 2, 1, 3});
    output_gate =
        autograd::reshape(autograd::slice(paired, 3, head_dim, head_dim),
                          Shape({batch, seq, heads * head_dim}));
  } else {
    queries = split_heads(query_.forward(input), batch, seq, heads);
  }
  const bool reusing = reuse != nullptr;
  LLM_CHECK_MSG(
      reusing == shares_kv_,
      "слой " << layer
              << (shares_kv_ ? " берёт чужие ключи и значения, а источник "
                               "не передан"
                             : " считает свои ключи и значения, а ему "
                               "передан источник"));
  Var keys;
  Var values;
  if (!reusing) {
    keys = split_heads(key_.forward(input), batch, seq, config_.n_kv_heads);
    // При k = v значения — та же проекция ключей ДО нормировки ключа (ниже
    // keys переприсваивается нормированным, а values остаётся прежним).
    values = config_.attention_k_eq_v
                 ? keys
                 : split_heads(value_.forward(input), batch, seq,
                               config_.n_kv_heads);
  }

  if (config_.qk_norm) {
    // Нормировка идёт по размерности головы и до поворота. Порядок важен:
    // поворот сохраняет длину, а масштаб нормировки — нет, и переставив их
    // местами, мы получили бы другое преобразование.
    //
    // Смысл в том, что после нормировки длина запроса и ключа ограничена, и
    // скалярное произведение не может уехать настолько, чтобы softmax
    // насытился, а градиент через него исчез.
    queries = autograd::rms_norm(queries, query_norm_, config_.norm_eps,
                                 config_.zero_centered_norm);
    if (!reusing) {
      keys = autograd::rms_norm(keys, key_norm_, config_.norm_eps,
                                config_.zero_centered_norm);
    }
  }
  if (config_.value_norm && !reusing) {
    // Нормировка значений без веса: только деление на среднеквадратичное.
    values = autograd::rms_norm(values, value_norm_, config_.norm_eps, false);
  }

  // Поворот применяется к запросам и ключам, но не к значениям: позиция должна
  // влиять на то, куда смотреть, а не на то, что оттуда взять.
  //
  // При других способах кодирования позиции внимание остаётся полностью
  // симметричным по позициям, и порядок задаётся только каузальной маской.
  // Двойное чанковое внимание: ключи вращаются по номеру внутри чанка, а
  // запрос — тремя способами (в свой чанк, в предыдущий, в более старые), и
  // оценки трёх видов склеиваются ниже. Какие виды нужны, зависит от того,
  // доходят ли запросы до второго и третьего чанка: до тех пор внимание
  // обычное, и лишних вычислений нет.
  const bool dual_chunks =
      config_.dca() && config_.position == PositionKind::kRope;
  const int64_t chunk_len = dual_chunks ? config_.dca_chunk_length() : 1;
  const int64_t last_query = position_offset + seq - 1;
  const bool need_successive = dual_chunks && last_query / chunk_len >= 1;
  const bool need_inter = dual_chunks && last_query / chunk_len >= 2;
  Var queries_successive;
  Var queries_inter;
  if (dual_chunks) {
    const int64_t chunk = config_.dca_chunk_size;
    std::vector<int64_t> key_positions(static_cast<std::size_t>(seq));
    std::vector<int64_t> own(key_positions.size());
    std::vector<int64_t> successive(key_positions.size());
    std::vector<int64_t> inter(key_positions.size());
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t inside = (position_offset + t) % chunk_len;
      const std::size_t at = static_cast<std::size_t>(t);
      key_positions[at] = inside;
      own[at] = inside;
      successive[at] = std::min(inside + chunk_len, chunk);
      inter[at] = std::min(2 * chunk_len - 1, chunk);
    }
    const Span<const double> frequencies = make_span(rope_frequencies_);
    const float theta = config_.rope_theta;
    keys =
        autograd::rope_at(keys, key_positions, theta, config_.rope_rotary_dim,
                          frequencies, rope_magnitude_);
    const Var plain = queries;
    queries = autograd::rope_at(plain, own, theta, config_.rope_rotary_dim,
                                frequencies, rope_magnitude_);
    if (need_successive) {
      queries_successive =
          autograd::rope_at(plain, successive, theta, config_.rope_rotary_dim,
                            frequencies, rope_magnitude_);
    }
    if (need_inter) {
      queries_inter =
          autograd::rope_at(plain, inter, theta, config_.rope_rotary_dim,
                            frequencies, rope_magnitude_);
    }
  } else if (config_.position == PositionKind::kRope && mrope != nullptr &&
             config_.mrope()) {
    // M-RoPE: у каждой пары координат своя позиция с одной из трёх осей.
    // Ключи в кэше хранятся уже повёрнутыми по своим позициям, поэтому позиции
    // нужны только токенам этого вызова.
    for (int axis = 0; axis < 3; ++axis) {
      LLM_CHECK_MSG(static_cast<int64_t>(mrope->axis[axis].size()) == seq,
                    "позиций оси " << axis << ": " << mrope->axis[axis].size()
                                   << " при " << seq << " токенах");
    }
    const std::vector<int> pair_axes = ops::mrope_pair_axes(
        {config_.mrope_time, config_.mrope_height, config_.mrope_width},
        config_.mrope_interleaved, head_dim / 2);
    const std::vector<int64_t> table = ops::mrope_table(mrope->axis, pair_axes);
    const Span<const double> frequencies = make_span(rope_frequencies_);
    queries = autograd::rope_table(queries, table, config_.rope_theta,
                                   config_.rope_rotary_dim, frequencies,
                                   rope_magnitude_);
    keys = autograd::rope_table(keys, table, config_.rope_theta,
                                config_.rope_rotary_dim, frequencies,
                                rope_magnitude_);
  } else if (config_.position == PositionKind::kRope) {
    // Слой с окном при заданном локальном основании вращается со своим
    // основанием и БЕЗ растяжения: растяжение у Gemma 3 относится к глобальным
    // слоям (разбор — у rope_local_theta). Пустая таблица частот означает, что
    // ядро посчитает их само из основания.
    const bool local = config_.layer_uses_local_rope(layer);
    const Span<const double> frequencies =
        local ? Span<const double>() : make_span(rope_frequencies_);
    const float magnitude = local ? 1.0f : rope_magnitude_;
    const float theta = config_.layer_rope_theta(layer);
    queries = autograd::rope(queries, position_offset, theta,
                             config_.rope_rotary_dim, frequencies, magnitude);
    if (!reusing) {
      keys = autograd::rope(keys, position_offset, theta,
                            config_.rope_rotary_dim, frequencies, magnitude);
    }
  }

  // Ключей и значений может быть больше, чем запросов: при генерации запрос
  // один, а ключи накоплены за весь предыдущий текст.
  int64_t key_length = seq;
  if (reusing) {
    // Чужие ключи и значения уже полной длины (вместе с кэшем), повёрнутые и
    // нормированные слоем-источником; в кэш этого слоя они не пишутся.
    LLM_CHECK_MSG(reuse->defined,
                  "слой " << layer << ": источник общего KV ещё не посчитан");
    keys = reuse->keys;
    values = reuse->values;
    key_length = keys.shape().dim(2);
  } else if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "KV-кэш несовместим с построением ленты: градиент через "
                  "сохранённые ключи не идёт");
    Tensor cached_keys;
    Tensor cached_values;
    cache->append(layer, keys.value(), values.value(), &cached_keys,
                  &cached_values);
    keys = Var::constant(cached_keys);
    values = Var::constant(cached_values);
    key_length = cached_keys.shape().dim(2);
  }
  if (store != nullptr) {
    store->keys = keys;
    store->values = values;
    store->defined = true;
  }

  // Слитое перекрёстное внимание (T5Gemma 2, T5Gemma2MergedAttention): ключи
  // и значения памяти считаются ЭТИМИ ЖЕ проекциями. Ключи памяти проходят
  // нормировку ключей, но не поворот: позиции в энкодере уже учтены его
  // собственным поворотом. Значения — без нормировки. Приписываются после
  // своих: [свои; память].
  const int64_t self_length = key_length;
  int64_t cross_length = 0;
  if (config_.cross_merged) {
    LLM_CHECK_MSG(memory != nullptr && !reusing &&
                      memory->states.value().defined() &&
                      memory->states.shape().rank() == 3 &&
                      memory->states.shape().dim(0) == batch &&
                      memory->states.shape().dim(2) == config_.d_model,
                  "слитому вниманию нужна память энкодера (батч, длина, "
                      << config_.d_model << ")");
    cross_length = memory->states.shape().dim(1);
    Var cross_keys;
    Var cross_values;
    const bool cacheable = !autograd::grad_enabled();
    if (cacheable && layer < static_cast<int64_t>(memory->cache.size()) &&
        memory->cache[static_cast<std::size_t>(layer)].defined) {
      cross_keys = memory->cache[static_cast<std::size_t>(layer)].keys;
      cross_values = memory->cache[static_cast<std::size_t>(layer)].values;
    } else {
      cross_keys = autograd::rms_norm(
          split_heads(key_.forward(memory->states), batch, cross_length,
                      config_.n_kv_heads),
          key_norm_, config_.norm_eps, config_.zero_centered_norm);
      cross_values = split_heads(value_.forward(memory->states), batch,
                                 cross_length, config_.n_kv_heads);
      if (cacheable) {
        if (static_cast<int64_t>(memory->cache.size()) <= layer) {
          memory->cache.resize(static_cast<std::size_t>(layer) + 1);
        }
        SharedKv& slot = memory->cache[static_cast<std::size_t>(layer)];
        slot.keys = cross_keys;
        slot.values = cross_values;
        slot.defined = true;
      }
    }
    keys = autograd::cat({keys, cross_keys}, 2);
    values = autograd::cat({values, cross_values}, 2);
    key_length += cross_length;
  } else {
    LLM_CHECK_MSG(memory == nullptr,
                  "память передана слою без слитого перекрёстного внимания");
  }

  keys = repeat_kv(keys, batch, config_.n_kv_heads, config_.heads_per_kv(),
                   key_length, head_dim);
  values = repeat_kv(values, batch, config_.n_kv_heads, config_.heads_per_kv(),
                     key_length, head_dim);

  // Умножение матриц работает по последним двум осям, поэтому батч и головы
  // сворачиваются в одну ось: голова — такой же независимый пример, как
  // элемент батча.
  queries = autograd::reshape(queries, Shape({batch * heads, seq, head_dim}));
  if (need_successive) {
    queries_successive = autograd::reshape(
        queries_successive, Shape({batch * heads, seq, head_dim}));
  }
  if (need_inter) {
    queries_inter =
        autograd::reshape(queries_inter, Shape({batch * heads, seq, head_dim}));
  }
  keys = autograd::reshape(keys, Shape({batch * heads, key_length, head_dim}));
  values =
      autograd::reshape(values, Shape({batch * heads, key_length, head_dim}));

  // Деление на корень из размерности головы удерживает дисперсию оценок
  // около единицы. Без него при большой размерности softmax насыщается,
  // превращаясь в почти детерминированный выбор, и градиент исчезает.
  // У Gemma знаменатель — query_pre_attn_scalar, а не размерность головы;
  // разбор в ModelConfig::attention_scale.
  const float scale = config_.attention_scale();

  Var scores = autograd::matmul(queries, autograd::transpose(keys, -2, -1));
  if (need_successive) {
    // Оценки трёх видов берутся каждая на своих ключах: свой чанк, предыдущий
    // и все прежние. Маски — нули и единицы; будущие ключи закрывает
    // каузальная маска softmax, и что в них стоит, не важно.
    Tensor own_mask = Tensor::zeros(Shape({batch * heads, seq, key_length}));
    Tensor successive_mask =
        Tensor::zeros(Shape({batch * heads, seq, key_length}));
    Tensor inter_mask = Tensor::zeros(Shape({batch * heads, seq, key_length}));
    for (int64_t matrix = 0; matrix < batch * heads; ++matrix) {
      for (int64_t t = 0; t < seq; ++t) {
        const int64_t query_chunk = (position_offset + t) / chunk_len;
        float* own_row = own_mask.data() + (matrix * seq + t) * key_length;
        float* successive_row =
            successive_mask.data() + (matrix * seq + t) * key_length;
        float* inter_row = inter_mask.data() + (matrix * seq + t) * key_length;
        for (int64_t j = 0; j < key_length; ++j) {
          const int64_t key_chunk = j / chunk_len;
          if (key_chunk == query_chunk) {
            own_row[j] = 1.0f;
          } else if (key_chunk == query_chunk - 1) {
            successive_row[j] = 1.0f;
          } else if (key_chunk < query_chunk - 1) {
            inter_row[j] = 1.0f;
          }
        }
      }
    }
    const Var transposed_keys = autograd::transpose(keys, -2, -1);
    scores = autograd::mul(scores, Var::constant(std::move(own_mask)));
    scores = autograd::add(
        scores,
        autograd::mul(autograd::matmul(queries_successive, transposed_keys),
                      Var::constant(std::move(successive_mask))));
    if (need_inter) {
      scores = autograd::add(
          scores,
          autograd::mul(autograd::matmul(queries_inter, transposed_keys),
                        Var::constant(std::move(inter_mask))));
    }
  }

  // Мягкий предел логитов внимания, если он задан. Масштаб при этом УХОДИТ в
  // ограничение, а softmax получает единицу: у Gemma 2 порядок именно такой —
  // сначала деление на корень из размерности головы, потом предел
  // (modeling_gemma2.py:194-198). Умножить на масштаб после предела значило бы
  // ограничить не то, что ограничивают они: предел стоял бы на
  // неотмасштабированных оценках и при head_dim = 64 срабатывал бы в восемь
  // раз позже.
  float softmax_scale = scale;
  if (config_.attn_logit_softcap > 0.0f) {
    scores = autograd::softcap(scores, scale, config_.attn_logit_softcap);
    softmax_scale = 1.0f;
  }

  // Масштаб, маска и softmax — одной операцией. Порознь это шесть проходов по
  // тензору оценок, слитно четыре и только по видимой половине строки.
  // Результат совпадает с раздельной цепочкой побитово, и это проверяется
  // тестом: иначе замена потребовала бы пересчитать все числа обучения.
  // Окно у слоя своё: первые слои смотрят во всю историю, остальные в окно.
  // Разбор схемы — в ModelConfig::layer_window.
  //
  // Маска приходит сюда ПОСЛЕ предела, и это не случайность расстановки:
  // ограничить замаскированные оценки значило бы превратить минус
  // бесконечность в -cap, то есть открыть закрытую позицию. Слитый softmax
  // закрытые позиции не считает вовсе, поэтому порядок соблюдён сам собой —
  // но назвать это стоит, потому что при раздельной цепочке порядок пришлось
  // бы выдерживать руками.
  Var weights;
  if (config_.cross_merged) {
    // Видимое множество уже не отрезок (окно, а за ним вся память), поэтому
    // слитое ядро не годится: маска явная, прибавляется после масштаба.
    // Свой ключ j виден запросу на позиции p, если j <= p и (окна нет или
    // p - j < окно); память видна целиком (encoder_attention_mask нет).
    const int64_t window = config_.layer_window(layer);
    Tensor mask = Tensor::zeros(Shape({1, seq, key_length}));
    const float closed = -std::numeric_limits<float>::infinity();
    for (int64_t t = 0; t < seq; ++t) {
      const int64_t p = position_offset + t;
      float* row = mask.data() + t * key_length;
      for (int64_t j = 0; j < self_length; ++j) {
        if (j > p || (window > 0 && p - j >= window)) {
          row[j] = closed;
        }
      }
    }
    weights = autograd::softmax(
        autograd::add(autograd::mul_scalar(scores, softmax_scale),
                      Var::constant(std::move(mask))));
  } else {
    weights =
        autograd::masked_softmax(scores, softmax_scale, position_offset,
                                 config_.layer_window(layer), sinks_, reach);
  }
  if (stats != nullptr && !config_.cross_merged) {
    stats->attention_entropy.push_back(
        ops::attention_entropy(weights.value(), position_offset));
  }
  Var result = autograd::matmul(weights, values);

  result = autograd::reshape(result, Shape({batch, heads, seq, head_dim}));
  result = autograd::permute(result, {0, 2, 1, 3});
  result = autograd::reshape(result, Shape({batch, seq, heads * head_dim}));
  if (config_.attention_output_gate) {
    // Вентиль стоит ДО выходной проекции: он решает, сколько выхода внимания
    // пропустить, а не правит уже спроецированное.
    result = autograd::mul(result, autograd::sigmoid(output_gate));
  }
  return output_.forward(result);
}

void Attention::enable_lora(const LoraConfig& config, Rng* rng) {
  if (config.attention_query) {
    query_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_key && !shares_kv_) {
    key_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_value && has_value_projection()) {
    value_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_output) {
    output_.enable_lora(config.rank, config.alpha, rng);
  }
}

void Attention::merge_lora() {
  query_.merge_lora();
  if (!shares_kv_) {
    key_.merge_lora();
  }
  if (has_value_projection()) {
    value_.merge_lora();
  }
  output_.merge_lora();
}

void Attention::freeze() {
  if (config_.qk_norm) {
    query_norm_ = Var::constant(query_norm_.value());
    if (!shares_kv_) {
      key_norm_ = Var::constant(key_norm_.value());
    }
  }
  if (config_.attention_sinks) {
    sinks_ = Var::constant(sinks_.value());
  }
  query_.freeze();
  if (!shares_kv_) {
    key_.freeze();
  }
  if (has_value_projection()) {
    value_.freeze();
  }
  output_.freeze();
}

void Attention::pack_half() {
  query_.pack_half();
  if (!shares_kv_) {
    key_.pack_half();
  }
  if (has_value_projection()) {
    value_.pack_half();
  }
  output_.pack_half();
}

int64_t Attention::pack_int8() {
  return query_.pack_int8() + (shares_kv_ ? 0 : key_.pack_int8()) +
         (has_value_projection() ? value_.pack_int8() : 0) +
         output_.pack_int8();
}

int64_t Attention::pack_int4() {
  // Те же матрицы, что у pack_int8 (разбор — там).
  return query_.pack_int4() + (shares_kv_ ? 0 : key_.pack_int4()) +
         (has_value_projection() ? value_.pack_int4() : 0) +
         output_.pack_int4();
}

void Attention::collect(const std::string& prefix,
                        std::vector<NamedParameter>* out, Prepared prepared) {
  if (config_.qk_norm) {
    NamedParameter query_norm;
    query_norm.name = prefix + ".query_norm";
    query_norm.value = &query_norm_;
    out->push_back(query_norm);

    if (!shares_kv_) {
      NamedParameter key_norm;
      key_norm.name = prefix + ".key_norm";
      key_norm.value = &key_norm_;
      out->push_back(key_norm);
    }
  }
  if (config_.attention_sinks) {
    NamedParameter sinks;
    sinks.name = prefix + ".sinks";
    sinks.value = &sinks_;
    out->push_back(sinks);
  }
  query_.collect(prefix + ".query", out, prepared);
  if (!shares_kv_) {
    key_.collect(prefix + ".key", out, prepared);
  }
  if (has_value_projection()) {
    value_.collect(prefix + ".value", out, prepared);
  }
  output_.collect(prefix + ".output", out, prepared);
}

CrossAttention::CrossAttention(const ModelConfig& config, Rng* rng,
                               WeightStorage storage)
    : config_(config) {
  LLM_CHECK_MSG(config.cross_attention(),
                "перекрёстное внимание без ширины памяти");
  query_ = Linear(config.d_model, config.query_width(), config.init_std, rng,
                  false, storage);
  key_ = Linear(config.cross_attention_width, config.kv_dim(), config.init_std,
                rng, false, storage);
  value_ = Linear(config.cross_attention_width, config.kv_dim(),
                  config.init_std, rng, false, storage);
  output_ = Linear(config.attention_dim(), config.d_model,
                   residual_init_std(config), rng, false, storage);
}

void CrossAttention::collect(const std::string& prefix,
                             std::vector<NamedParameter>* out,
                             Prepared prepared) {
  query_.collect(prefix + ".query", out, prepared);
  key_.collect(prefix + ".key", out, prepared);
  value_.collect(prefix + ".value", out, prepared);
  output_.collect(prefix + ".output", out, prepared);
}

void CrossAttention::freeze() {
  query_.freeze();
  key_.freeze();
  value_.freeze();
  output_.freeze();
}

Var CrossAttention::forward(const Var& input, const CrossMemory& memory,
                            int64_t layer) const {
  LLM_CHECK_MSG(input.shape().rank() == 3,
                "перекрёстное внимание ждёт (батч, позиция, канал), получено "
                    << input.shape());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t heads = config_.n_heads;
  const int64_t kv_heads = config_.n_kv_heads;
  const int64_t head_dim = config_.head_dim();
  LLM_CHECK_MSG(
      memory.states.value().defined() && memory.states.shape().rank() == 3 &&
          memory.states.shape().dim(0) == batch &&
          memory.states.shape().dim(2) == config_.cross_attention_width,
      "память энкодера " << (memory.states.value().defined()
                                 ? memory.states.shape()
                                 : Shape({0}))
                         << ", ждали (" << batch << ", длина, "
                         << config_.cross_attention_width << ")");
  const int64_t length = memory.states.shape().dim(1);

  const auto split = [&](const Var& x, int64_t n, int64_t h) {
    return autograd::permute(
        autograd::reshape(x, Shape({batch, n, h, head_dim})), {0, 2, 1, 3});
  };
  Var queries = split(query_.forward(input), seq, heads);
  Var keys;
  Var values;
  const bool cacheable = !autograd::grad_enabled();
  if (cacheable && layer < static_cast<int64_t>(memory.cache.size()) &&
      memory.cache[static_cast<std::size_t>(layer)].defined) {
    keys = memory.cache[static_cast<std::size_t>(layer)].keys;
    values = memory.cache[static_cast<std::size_t>(layer)].values;
  } else {
    keys = split(key_.forward(memory.states), length, kv_heads);
    values = split(value_.forward(memory.states), length, kv_heads);
    if (cacheable) {
      if (static_cast<int64_t>(memory.cache.size()) <= layer) {
        memory.cache.resize(static_cast<std::size_t>(layer) + 1);
      }
      SharedKv& slot = memory.cache[static_cast<std::size_t>(layer)];
      slot.keys = keys;
      slot.values = values;
      slot.defined = true;
    }
  }
  keys = repeat_kv(keys, batch, kv_heads, config_.heads_per_kv(), length,
                   head_dim);
  values = repeat_kv(values, batch, kv_heads, config_.heads_per_kv(), length,
                     head_dim);
  queries = autograd::reshape(queries, Shape({batch * heads, seq, head_dim}));
  keys = autograd::reshape(keys, Shape({batch * heads, length, head_dim}));
  values = autograd::reshape(values, Shape({batch * heads, length, head_dim}));

  // Масштаб и предел логитов — те же, что у самовнимания (как у них:
  // T5GemmaCrossAttention берёт scaling и softcap из той же конфигурации);
  // маски нет, память видна целиком.
  const float scale = config_.attention_scale();
  Var scores = autograd::matmul(queries, autograd::transpose(keys, -2, -1));
  float softmax_scale = scale;
  if (config_.attn_logit_softcap > 0.0f) {
    scores = autograd::softcap(scores, scale, config_.attn_logit_softcap);
    softmax_scale = 1.0f;
  }
  const Var weights =
      autograd::softmax(autograd::mul_scalar(scores, softmax_scale));
  Var result = autograd::matmul(weights, values);
  result = autograd::reshape(result, Shape({batch, heads, seq, head_dim}));
  result = autograd::permute(result, {0, 2, 1, 3});
  result = autograd::reshape(result, Shape({batch, seq, heads * head_dim}));
  return output_.forward(result);
}

LatentAttention::LatentAttention(const ModelConfig& config, Rng* rng,
                                 WeightStorage storage)
    : config_(config) {
  LLM_CHECK_MSG(config.mla(), "LatentAttention при выключенном MLA");
  const int64_t d_model = config.d_model;
  const int64_t heads = config.n_heads;
  const int64_t qk = config.head_dim();  // часть без позиции + часть с позицией
  // Нормировка скрытых представлений начинается с тождественного преобразования
  // (разбор — у Norm::Norm): при обычном весе это единица, при нулевом центре —
  // ноль.
  const float norm_start = config.zero_centered_norm ? 0.0f : 1.0f;

  if (config.mla_q_rank > 0) {
    q_down_ = Linear(d_model, config.mla_q_rank, config.init_std, rng, false,
                     storage);
    q_norm_ = Var::leaf(Tensor::full(Shape({config.mla_q_rank}), norm_start),
                        true, "q_norm");
    q_up_ = Linear(config.mla_q_rank, heads * qk, config.init_std, rng, false,
                   storage);
  } else {
    query_ = Linear(d_model, heads * qk, config.init_std, rng, false, storage);
  }
  // Один выход сразу и скрытое представление, и ключ с позицией: у них так же
  // (kv_a_proj_with_mqa), и это одна матрица, а не две.
  kv_down_ = Linear(d_model, config.mla_kv_rank + config.mla_rope_dim,
                    config.init_std, rng, false, storage);
  kv_norm_ = Var::leaf(Tensor::full(Shape({config.mla_kv_rank}), norm_start),
                       true, "kv_norm");
  kv_up_ = Linear(config.mla_kv_rank,
                  heads * (config.mla_nope_dim + config.mla_value_dim),
                  config.init_std, rng, false, storage);
  output_ = Linear(config.mla_output_dim(), d_model, residual_init_std(config),
                   rng, false, storage);
  if (config.dsa()) {
    // Всегда во float, даже при квантованном хранении остальных весов: это
    // лёгкий индексатор, а не большие матрицы, ради которых квантуют.
    index_q_ = Linear(config.mla_q_rank, config.dsa_heads * config.dsa_head_dim,
                      config.init_std, rng, false, WeightStorage::kFloat);
    index_k_ = Linear(d_model, config.dsa_head_dim, config.init_std, rng, false,
                      WeightStorage::kFloat);
    index_weights_ = Linear(d_model, config.dsa_heads, config.init_std, rng,
                            false, WeightStorage::kFloat);
    const Tensor norm_weight = Tensor::full(Shape({config.dsa_head_dim}), 1.0f);
    const Tensor norm_bias = Tensor::zeros(Shape({config.dsa_head_dim}));
    if (config.dsa_loss_coef > 0.0f) {
      // Индексатор учится потерей KL: веса обучаемы вместе с нормировкой ключа.
      index_norm_weight_ = Var::leaf(norm_weight, true, "index_norm_weight");
      index_norm_bias_ = Var::leaf(norm_bias, true, "index_norm_bias");
    } else {
      index_norm_weight_ = Var::constant(norm_weight);
      index_norm_bias_ = Var::constant(norm_bias);
      index_q_.freeze();
      index_k_.freeze();
      index_weights_.freeze();
    }
  }

  // Частоты считаются для ЧАСТИ С ПОЗИЦИЕЙ: поворачивается она одна, и
  // знаменатель лестницы частот — её ширина, а не размерность головы.
  if (config.rope_scaling != ops::RopeScaling::kNone) {
    rope_frequencies_ = ops::rope_frequencies(
        config.rope_theta, config.mla_rope_dim, config.rope_stretch());
    rope_magnitude_ = ops::rope_magnitude(config.rope_stretch());
  }
}

Var LatentAttention::forward(const Var& input, int64_t position_offset,
                             KvCache* cache, int64_t layer, ForwardStats* stats,
                             IndexTrace* index_trace) const {
  LLM_CHECK_MSG(
      input.shape().rank() == 3,
      "внимание ждёт (батч, позиция, канал), получено " << input.shape());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t heads = config_.n_heads;
  const int64_t nope = config_.mla_nope_dim;
  const int64_t rope_dim = config_.mla_rope_dim;
  const int64_t value_dim = config_.mla_value_dim;
  const int64_t rank = config_.mla_kv_rank;
  const int64_t qk = config_.head_dim();

  // --- запрос ---
  Var q_flat;
  Var q_resid;  // сжатый запрос после нормировки: он же вход индексатора DSA
  if (config_.mla_q_rank > 0) {
    q_resid = autograd::rms_norm(q_down_.forward(input), q_norm_,
                                 config_.norm_eps, config_.zero_centered_norm);
    q_flat = q_up_.forward(q_resid);
  } else {
    q_flat = query_.forward(input);
  }
  // (b, t, heads * qk) -> (b, heads, t, qk), и там делится на две части.
  const Var q_all = autograd::permute(
      autograd::reshape(q_flat, Shape({batch, seq, heads, qk})), {0, 2, 1, 3});
  const Var q_nope = autograd::slice(q_all, 3, 0, nope);
  Var q_rot = autograd::slice(q_all, 3, nope, rope_dim);

  // --- ключ ---
  const Var compressed = kv_down_.forward(input);
  const Var latent_raw = autograd::slice(compressed, 2, 0, rank);
  const Var k_rot_raw = autograd::slice(compressed, 2, rank, rope_dim);
  const Var latent = autograd::rms_norm(latent_raw, kv_norm_, config_.norm_eps,
                                        config_.zero_centered_norm);
  // Ключ с позицией один на все головы: «голова» здесь единственная.
  Var k_rot = autograd::reshape(k_rot_raw, Shape({batch, 1, seq, rope_dim}));

  // Поворот — только части с позицией. Чередование каналов у DeepSeek (пары
  // соседних) совпадает с нашим, поэтому поворот прямой.
  const Span<const double> frequencies = make_span(rope_frequencies_);
  q_rot = autograd::rope(q_rot, position_offset, config_.rope_theta, 0,
                         frequencies, rope_magnitude_);
  k_rot = autograd::rope(k_rot, position_offset, config_.rope_theta, 0,
                         frequencies, rope_magnitude_);

  // --- кэш ---
  Var latent_all = autograd::reshape(latent, Shape({batch, 1, seq, rank}));
  Var k_rot_all = k_rot;
  int64_t key_length = seq;
  if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "KV-кэш несовместим с построением ленты: градиент через "
                  "сохранённые ключи не идёт");
    Tensor cached_latent;
    Tensor cached_rot;
    cache->append(layer, latent_all.value(), k_rot.value(), &cached_latent,
                  &cached_rot);
    latent_all = Var::constant(cached_latent);
    k_rot_all = Var::constant(cached_rot);
    key_length = cached_latent.shape().dim(2);
  }

  // Выбор позиций индексатором DSA: добавка к оценкам каждой головы. Ключи
  // индексатора дописываются в кэш здесь же, после основных ключей того же
  // слоя.
  // Плотный разогрев выбора не делает, но ключи индексатора в кэш не идут
  // тоже: кэша при обучении индексатора нет.
  const bool selecting = config_.dsa() && !dense_;
  Var index_bias;
  if (selecting) {
    index_bias = Var::constant(
        index_selection(input, q_resid, position_offset, cache, layer));
  }

  // Шаг генерации по кэшу: одна позиция запроса, ключи — все накопленные.
  // Раскрывать скрытое представление всех T позиций ради одного запроса —
  // именно то, чего MLA придумано избегать: матрицу раскрытия переносят на
  // сторону запроса (см. attend_absorbed). Результат равен раскрытому до
  // округления, но не побитово, поэтому путь включается только там, где
  // раскрытие дороже: на одной позиции с кэшем и при float-весе.
  if (cache != nullptr && seq == 1 && kv_up_.dense_weight() != nullptr) {
    return attend_absorbed(q_nope, q_rot, latent_all, k_rot_all,
                           position_offset, selecting ? &index_bias : nullptr,
                           stats);
  }

  // --- раскрытие скрытого представления в ключи и значения голов ---
  const Var expanded = kv_up_.forward(
      autograd::reshape(latent_all, Shape({batch, key_length, rank})));
  const Var per_head = autograd::permute(
      autograd::reshape(expanded,
                        Shape({batch, key_length, heads, nope + value_dim})),
      {0, 2, 1, 3});
  const Var k_nope = autograd::slice(per_head, 3, 0, nope);
  const Var values = autograd::slice(per_head, 3, nope, value_dim);

  // --- оценки: часть без позиции + часть с позицией ---
  const Var scores_nope = autograd::matmul(
      autograd::reshape(q_nope, Shape({batch * heads, seq, nope})),
      autograd::transpose(
          autograd::reshape(k_nope, Shape({batch * heads, key_length, nope})),
          -2, -1));
  // Ключ с позицией общий: запросы всех голов одного примера складываются в
  // одну ось строк, и одно умножение даёт оценки всех голов сразу.
  const Var scores_rot = autograd::reshape(
      autograd::matmul(
          autograd::reshape(q_rot, Shape({batch, heads * seq, rope_dim})),
          autograd::transpose(
              autograd::reshape(k_rot_all,
                                Shape({batch, key_length, rope_dim})),
              -2, -1)),
      Shape({batch * heads, seq, key_length}));
  Var scores = autograd::add(scores_nope, scores_rot);
  if (selecting) {
    scores = autograd::add(scores, index_bias);
  }

  const Var weights = autograd::masked_softmax(
      scores, config_.attention_scale(), position_offset, 0, Var());
  if (stats != nullptr) {
    stats->attention_entropy.push_back(
        ops::attention_entropy(weights.value(), position_offset));
  }
  if (index_trace != nullptr && config_.dsa() && config_.dsa_loss_coef > 0.0f &&
      cache == nullptr) {
    const Tensor selection = selecting ? index_bias.value() : Tensor();
    index_trace->records.push_back(index_loss(
        input, q_resid, weights.value(), selecting ? &selection : nullptr,
        position_offset, index_trace->detailed));
  }
  Var result = autograd::matmul(
      weights,
      autograd::reshape(values, Shape({batch * heads, key_length, value_dim})));
  result = autograd::reshape(result, Shape({batch, heads, seq, value_dim}));
  result = autograd::permute(result, {0, 2, 1, 3});
  result = autograd::reshape(result, Shape({batch, seq, heads * value_dim}));
  return output_.forward(result);
}

IndexRecord LatentAttention::index_loss(const Var& input, const Var& q_resid,
                                        const Tensor& attention,
                                        const Tensor* selection,
                                        int64_t position_offset,
                                        bool detailed) const {
  // Входы индексатора отрезаны от графа основной модели: сигнал ему даёт
  // только эта потеря (отчёт V3.2-Exp, 2.1). Целевое распределение — тоже
  // постоянное.
  const Var x = Var::constant(input.value());
  const Var qr = Var::constant(q_resid.value());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t heads = config_.dsa_heads;
  const int64_t dim = config_.dsa_head_dim;
  const int64_t rope_dim = config_.mla_rope_dim;
  const int64_t key_length = seq;  // обучение идёт без кэша

  // Те же проекции и тот же поворот первых mla_rope_dim каналов, что у выбора
  // (index_selection), но на ленте.
  const Var q = autograd::permute(
      autograd::reshape(index_q_.forward(qr), Shape({batch, seq, heads, dim})),
      {0, 2, 1, 3});  // (b, heads, s, dim)
  const Var k = autograd::layer_norm(index_k_.forward(x), index_norm_weight_,
                                     index_norm_bias_, 1e-6f);  // (b, s, dim)
  const Var w = index_weights_.forward(x);                      // (b, s, heads)

  const Span<const double> frequencies = make_span(rope_frequencies_);
  const Var q_rot =
      autograd::rope(autograd::slice(q, 3, 0, rope_dim), position_offset,
                     config_.rope_theta, 0, frequencies, rope_magnitude_);
  const Var k_rot = autograd::rope(
      autograd::reshape(autograd::slice(k, 2, 0, rope_dim),
                        Shape({batch, 1, seq, rope_dim})),
      position_offset, config_.rope_theta, 0, frequencies, rope_magnitude_);
  Var dots = autograd::matmul(
      autograd::reshape(q_rot, Shape({batch, heads * seq, rope_dim})),
      autograd::transpose(
          autograd::reshape(k_rot, Shape({batch, seq, rope_dim})), -2, -1));
  if (dim > rope_dim) {
    const int64_t rest = dim - rope_dim;
    dots = autograd::add(
        dots, autograd::matmul(
                  autograd::reshape(autograd::slice(q, 3, rope_dim, rest),
                                    Shape({batch, heads * seq, rest})),
                  autograd::transpose(autograd::slice(k, 2, rope_dim, rest), -2,
                                      -1)));
  }  // (b, heads * s, key)

  // ReLU: произведение со своей же индикаторной маской (постоянной), и
  // производная получается 0/1 — в нуле, как принято, нулевая.
  Tensor positive = Tensor::uninitialized(dots.value().shape());
  {
    const Tensor values = dots.value().contiguous();
    for (int64_t i = 0; i < values.numel(); ++i) {
      positive.data()[i] = values.data()[i] > 0.0f ? 1.0f : 0.0f;
    }
  }
  const Var activated = autograd::mul(dots, Var::constant(std::move(positive)));

  // I[b, s, t] = sum_h w[b, s, h] * relu_h[b, s, t], с множителями
  // dim^-0.5 (под ReLU) и heads^-0.5 (на вес головы): оба положительны, и
  // порядок позиций не меняют, но задают температуру softmax (источник —
  // transformers, DeepseekV32Indexer, и inference/model.py).
  const Var by_row = autograd::reshape(
      autograd::permute(
          autograd::reshape(activated, Shape({batch, heads, seq, key_length})),
          {0, 2, 1, 3}),
      Shape({batch * seq, heads, key_length}));
  const Var mixed = autograd::matmul(
      autograd::reshape(w, Shape({batch * seq, 1, heads})), by_row);
  const float scale =
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)) /
                         std::sqrt(static_cast<double>(heads)));
  const Var scores = autograd::mul_scalar(
      autograd::reshape(mixed, Shape({batch, seq, key_length})), scale);

  // Допустимые позиции строки: видимые, а при выборе ещё и выбранные.
  Tensor allowed = Tensor::zeros(Shape({batch, seq, key_length}));
  Tensor penalty = Tensor::zeros(Shape({batch, seq, key_length}));
  Tensor keep_log = Tensor::zeros(Shape({batch, seq, key_length}));
  const Tensor chosen =
      selection != nullptr ? selection->contiguous() : Tensor();
  const Tensor attn = attention.contiguous();
  const int64_t attn_heads = config_.n_heads;
  Tensor target = Tensor::zeros(Shape({batch, seq, key_length}));
  double entropy_term = 0.0;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t s = 0; s < seq; ++s) {
      const int64_t visible = std::min(key_length, position_offset + s + 1);
      const int64_t row = (b * seq + s) * key_length;
      for (int64_t t = 0; t < key_length; ++t) {
        bool ok = t < visible;
        if (ok && selection != nullptr) {
          // Выбор у всех голов один и тот же: берётся первая.
          ok = chosen.data()[((b * attn_heads) * seq + s) * key_length + t] ==
               0.0f;
        }
        allowed.data()[row + t] = ok ? 1.0f : 0.0f;
        penalty.data()[row + t] = ok ? 0.0f : -1e30f;
        keep_log.data()[row + t] = ok ? 0.0f : 1.0f;
      }
      // Целевое: сумма вероятностей по головам, нормированная по позициям.
      // Каждая голова даёт строку единичной суммы, так что нормировка — деление
      // на число голов; но делится на фактическую сумму, как в отчёте.
      double total = 0.0;
      for (int64_t t = 0; t < key_length; ++t) {
        double sum = 0.0;
        for (int64_t h = 0; h < attn_heads; ++h) {
          sum += attn.data()[((b * attn_heads + h) * seq + s) * key_length + t];
        }
        target.data()[row + t] = static_cast<float>(sum);
        total += sum;
      }
      for (int64_t t = 0; t < key_length; ++t) {
        const double p = total > 0.0 ? target.data()[row + t] / total : 0.0;
        target.data()[row + t] = static_cast<float>(p);
        if (p > 0.0) {
          entropy_term += p * std::log(p);
        }
      }
    }
  }

  // KL(p || softmax(I)) = sum p log p - sum p log softmax(I); вне допустимых
  // позиций p = 0, а к softmax добавляется единица под логарифмом, чтобы
  // log(0) * 0 не дал NaN (на значение не влияет: p там нуль).
  const Var masked = autograd::add(scores, Var::constant(std::move(penalty)));
  const Var probabilities = autograd::softmax(masked);
  const Var log_q = autograd::log(
      autograd::add(probabilities, Var::constant(std::move(keep_log))));
  const Var cross =
      autograd::sum_all(autograd::mul(Var::constant(target), log_q));
  const float rows = static_cast<float>(batch * seq);
  Tensor entropy_tensor = Tensor::zeros(Shape({1}));
  entropy_tensor.data()[0] = static_cast<float>(entropy_term);
  const Var kl = autograd::mul_scalar(
      autograd::sub(Var::constant(entropy_tensor), cross), 1.0f / rows);

  IndexRecord record;
  record.loss = autograd::reshape(kl, Shape({}));
  if (detailed) {
    record.scores = scores.value().contiguous();
    record.allowed = allowed;
    record.target = target;
    record.q_resid = q_resid.value().contiguous();
    record.attention = attn;
  }
  return record;
}

Tensor LatentAttention::index_selection(const Var& input, const Var& q_resid,
                                        int64_t position_offset, KvCache* cache,
                                        int64_t layer) const {
  // Весь расчёт без ленты: выбор дискретен, и до весов индексатора градиент
  // не идёт.
  const autograd::NoGradGuard no_grad;
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t heads = config_.dsa_heads;
  const int64_t dim = config_.dsa_head_dim;
  const int64_t rope_dim = config_.mla_rope_dim;

  const Tensor q_all = index_q_.forward(q_resid).value().contiguous();
  const Tensor k_all =
      autograd::layer_norm(index_k_.forward(input), index_norm_weight_,
                           index_norm_bias_, 1e-6f)
          .value()
          .contiguous();  // (b, s, dim)
  const Tensor w_all = index_weights_.forward(input).value().contiguous();

  // Поворот первых mla_rope_dim каналов головы. Ядро вращает пары соседних
  // каналов; чужие веса переставлены при чтении так, чтобы это совпало с их
  // «половинками» (см. hf_import), поэтому здесь поворот прямой, тем же ядром
  // и теми же частотами, что и у основного внимания.
  Tensor q_rot = Tensor::uninitialized(Shape({batch, heads, seq, rope_dim}));
  Tensor k_rot = Tensor::uninitialized(Shape({batch, 1, seq, rope_dim}));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t s = 0; s < seq; ++s) {
      for (int64_t h = 0; h < heads; ++h) {
        const float* from = q_all.data() + ((b * seq + s) * heads + h) * dim;
        float* to = q_rot.data() + ((b * heads + h) * seq + s) * rope_dim;
        for (int64_t i = 0; i < rope_dim; ++i) {
          to[i] = from[i];
        }
      }
      const float* from = k_all.data() + (b * seq + s) * dim;
      float* to = k_rot.data() + (b * seq + s) * rope_dim;
      for (int64_t i = 0; i < rope_dim; ++i) {
        to[i] = from[i];
      }
    }
  }
  const Span<const double> frequencies = make_span(rope_frequencies_);
  q_rot = ops::rope(q_rot, position_offset, config_.rope_theta, 0, frequencies,
                    rope_magnitude_)
              .contiguous();
  k_rot = ops::rope(k_rot, position_offset, config_.rope_theta, 0, frequencies,
                    rope_magnitude_)
              .contiguous();
  Tensor q_final = Tensor::uninitialized(Shape({batch, seq, heads, dim}));
  Tensor k_final = Tensor::uninitialized(Shape({batch, seq, dim}));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t s = 0; s < seq; ++s) {
      for (int64_t h = 0; h < heads; ++h) {
        const float* rotated =
            q_rot.data() + ((b * heads + h) * seq + s) * rope_dim;
        const float* original =
            q_all.data() + ((b * seq + s) * heads + h) * dim;
        float* to = q_final.data() + ((b * seq + s) * heads + h) * dim;
        for (int64_t i = 0; i < dim; ++i) {
          to[i] = i < rope_dim ? rotated[i] : original[i];
        }
      }
      const float* rotated = k_rot.data() + (b * seq + s) * rope_dim;
      const float* original = k_all.data() + (b * seq + s) * dim;
      float* to = k_final.data() + (b * seq + s) * dim;
      for (int64_t i = 0; i < dim; ++i) {
        to[i] = i < rope_dim ? rotated[i] : original[i];
      }
    }
  }

  Tensor keys = k_final;
  if (cache != nullptr) {
    cache->append_index(layer, k_final, &keys);
  }
  const Tensor key_view = keys.contiguous();  // (b, key_length, dim)
  const int64_t key_length = key_view.dim(1);

  // В источнике оценка умножается на dim^-0.5 (под ReLU) и на heads^-0.5 (на
  // вес головы). Оба множителя положительны и одинаковы для всех позиций
  // строки, поэтому порядок позиций, то есть выбор лучших, от них не зависит —
  // единственное, для чего оценка здесь нужна. Они опущены; порча, убирающая
  // их, тестов и не может поймать, и это не недосмотр (тест согласия с
  // формулами transformers их содержит).
  const float kHidden = -1e30f;
  Tensor bias =
      Tensor::uninitialized(Shape({batch * config_.n_heads, seq, key_length}));
  std::fill(bias.data(), bias.data() + bias.numel(), kHidden);

  // Строки независимы, поэтому деление по ним даёт один и тот же результат при
  // любом числе потоков.
  parallel_range(batch * seq, 1, [&](int64_t first, int64_t last) {
    std::vector<float> score;
    std::vector<int64_t> order;
    for (int64_t row = first; row < last; ++row) {
      const int64_t b = row / seq;
      const int64_t s = row % seq;
      const int64_t visible = std::min(key_length, position_offset + s + 1);
      score.assign(static_cast<std::size_t>(visible), 0.0f);
      for (int64_t t = 0; t < visible; ++t) {
        const float* key = key_view.data() + (b * key_length + t) * dim;
        float total = 0.0f;
        for (int64_t h = 0; h < heads; ++h) {
          const float* query = q_final.data() + (row * heads + h) * dim;
          float dot = 0.0f;
          for (int64_t i = 0; i < dim; ++i) {
            dot += query[i] * key[i];
          }
          const float activated = dot > 0.0f ? dot : 0.0f;
          total += w_all.data()[row * heads + h] * activated;
        }
        score[static_cast<std::size_t>(t)] = total;
      }
      order.resize(static_cast<std::size_t>(visible));
      for (int64_t t = 0; t < visible; ++t) {
        order[static_cast<std::size_t>(t)] = t;
      }
      const int64_t keep = std::min(config_.dsa_topk, visible);
      // Равенства разрешаются меньшим номером позиции, как у остальных
      // выборов лучших у нас.
      std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                        [&](int64_t a, int64_t c) {
                          const float x = score[static_cast<std::size_t>(a)];
                          const float y = score[static_cast<std::size_t>(c)];
                          return x != y ? x > y : a < c;
                        });
      for (int64_t head = 0; head < config_.n_heads; ++head) {
        float* out =
            bias.data() + ((b * config_.n_heads + head) * seq + s) * key_length;
        for (int64_t j = 0; j < keep; ++j) {
          out[order[static_cast<std::size_t>(j)]] = 0.0f;
        }
      }
    }
  });
  return bias;
}

Var LatentAttention::attend_absorbed(const Var& q_nope, const Var& q_rot,
                                     const Var& latent_all,
                                     const Var& k_rot_all,
                                     int64_t position_offset,
                                     const Var* index_bias,
                                     ForwardStats* stats) const {
  const int64_t batch = q_nope.shape().dim(0);
  const int64_t heads = config_.n_heads;
  const int64_t nope = config_.mla_nope_dim;
  const int64_t rope_dim = config_.mla_rope_dim;
  const int64_t value_dim = config_.mla_value_dim;
  const int64_t rank = config_.mla_kv_rank;
  const int64_t key_length = latent_all.shape().dim(2);
  const int64_t stride = nope + value_dim;  // ширина одной головы в kv_up

  // Матрица раскрытия kv_up — (rank, heads * (nope + value)): для головы h её
  // столбцы [h * stride, h * stride + nope) дают ключ без позиции, а следующие
  // value_dim — значение. Оценка без позиции
  //
  //   q · (W_k^T c) = (W_k q) · c,
  //
  // то есть вместо ключа каждой головы для каждой позиции считается ОДИН вектор
  // длины rank на голову запроса, а оценки — скалярные произведения со скрытым
  // представлением, которое и так лежит в кэше. Так же значение: сумма
  // p_t * (W_v c_t) равна W_v * (сумма p_t * c_t).
  const Tensor weight = kv_up_.dense_weight()->contiguous();
  const Tensor nope_query = q_nope.value().contiguous();  // (b, heads, 1, nope)

  Tensor absorbed = Tensor::uninitialized(Shape({batch, heads, rank}));
  parallel_range(batch * heads, 1, [&](int64_t first, int64_t last) {
    for (int64_t pair = first; pair < last; ++pair) {
      const int64_t head = pair % heads;
      const float* query = nope_query.data() + pair * nope;
      float* out = absorbed.data() + pair * rank;
      for (int64_t c = 0; c < rank; ++c) {
        const float* row = weight.data() + c * heads * stride + head * stride;
        float sum = 0.0f;
        for (int64_t j = 0; j < nope; ++j) {
          sum += query[j] * row[j];
        }
        out[c] = sum;
      }
    }
  });

  const Var latents =
      autograd::reshape(latent_all, Shape({batch, key_length, rank}));
  const Var scores_nope = autograd::matmul(
      Var::constant(std::move(absorbed)), autograd::transpose(latents, -2, -1));
  const Var scores_rot = autograd::matmul(
      autograd::reshape(q_rot, Shape({batch, heads, rope_dim})),
      autograd::transpose(
          autograd::reshape(k_rot_all, Shape({batch, key_length, rope_dim})),
          -2, -1));
  Var scores = autograd::reshape(autograd::add(scores_nope, scores_rot),
                                 Shape({batch * heads, 1, key_length}));
  if (index_bias != nullptr) {
    scores = autograd::add(scores, *index_bias);
  }
  const Var weights = autograd::masked_softmax(
      scores, config_.attention_scale(), position_offset, 0, Var());
  if (stats != nullptr) {
    stats->attention_entropy.push_back(
        ops::attention_entropy(weights.value(), position_offset));
  }

  // Взвешенная сумма СКРЫТЫХ представлений, а не значений.
  const Tensor mixed =
      autograd::matmul(
          autograd::reshape(weights, Shape({batch, heads, key_length})),
          latents)
          .value()
          .contiguous();  // (b, heads, rank)

  Tensor joined = Tensor::zeros(Shape({batch, 1, heads * value_dim}));
  parallel_range(batch * heads, 1, [&](int64_t first, int64_t last) {
    for (int64_t pair = first; pair < last; ++pair) {
      const int64_t head = pair % heads;
      const int64_t item = pair / heads;
      const float* latent = mixed.data() + pair * rank;
      float* out = joined.data() + item * heads * value_dim + head * value_dim;
      // Строка за строкой: по строке матрицы читаются подряд значения
      // головы, а накопление идёт в маленький вектор выхода.
      for (int64_t c = 0; c < rank; ++c) {
        const float* row =
            weight.data() + c * heads * stride + head * stride + nope;
        const float coefficient = latent[c];
        for (int64_t i = 0; i < value_dim; ++i) {
          out[i] += coefficient * row[i];
        }
      }
    }
  });
  return output_.forward(Var::constant(std::move(joined)));
}

void LatentAttention::freeze() {
  if (config_.mla_q_rank > 0) {
    q_norm_ = Var::constant(q_norm_.value());
    q_down_.freeze();
    q_up_.freeze();
  } else {
    query_.freeze();
  }
  kv_norm_ = Var::constant(kv_norm_.value());
  kv_down_.freeze();
  kv_up_.freeze();
  output_.freeze();
  if (config_.dsa()) {
    // Индексатор, если он обучаем, замораживается вместе с остальным: иначе
    // у дообучения «всё заморожено» остались бы обучаемые веса.
    index_q_.freeze();
    index_k_.freeze();
    index_weights_.freeze();
    index_norm_weight_ = Var::constant(index_norm_weight_.value());
    index_norm_bias_ = Var::constant(index_norm_bias_.value());
  }
}

void LatentAttention::pack_half() {
  if (config_.mla_q_rank > 0) {
    q_down_.pack_half();
    q_up_.pack_half();
  } else {
    query_.pack_half();
  }
  kv_down_.pack_half();
  kv_up_.pack_half();
  output_.pack_half();
}

int64_t LatentAttention::pack_int8() {
  int64_t bytes =
      kv_down_.pack_int8() + kv_up_.pack_int8() + output_.pack_int8();
  if (config_.mla_q_rank > 0) {
    bytes += q_down_.pack_int8() + q_up_.pack_int8();
  } else {
    bytes += query_.pack_int8();
  }
  return bytes;
}

int64_t LatentAttention::pack_int4() {
  // Те же матрицы, что у pack_int8 (разбор — там).
  int64_t bytes =
      kv_down_.pack_int4() + kv_up_.pack_int4() + output_.pack_int4();
  if (config_.mla_q_rank > 0) {
    bytes += q_down_.pack_int4() + q_up_.pack_int4();
  } else {
    bytes += query_.pack_int4();
  }
  return bytes;
}

void LatentAttention::collect(const std::string& prefix,
                              std::vector<NamedParameter>* out,
                              Prepared prepared) {
  if (config_.mla_q_rank > 0) {
    q_down_.collect(prefix + ".q_down", out, prepared);
    NamedParameter q_norm;
    q_norm.name = prefix + ".q_norm";
    q_norm.value = &q_norm_;
    out->push_back(q_norm);
    q_up_.collect(prefix + ".q_up", out, prepared);
  } else {
    query_.collect(prefix + ".query", out, prepared);
  }
  kv_down_.collect(prefix + ".kv_down", out, prepared);
  NamedParameter kv_norm;
  kv_norm.name = prefix + ".kv_norm";
  kv_norm.value = &kv_norm_;
  out->push_back(kv_norm);
  kv_up_.collect(prefix + ".kv_up", out, prepared);
  output_.collect(prefix + ".output", out, prepared);
  if (config_.dsa()) {
    index_q_.collect(prefix + ".indexer.wq_b", out, prepared);
    index_k_.collect(prefix + ".indexer.wk", out, prepared);
    NamedParameter norm_weight;
    norm_weight.name = prefix + ".indexer.k_norm.weight";
    norm_weight.value = &index_norm_weight_;
    out->push_back(norm_weight);
    NamedParameter norm_bias;
    norm_bias.name = prefix + ".indexer.k_norm.bias";
    norm_bias.value = &index_norm_bias_;
    out->push_back(norm_bias);
    index_weights_.collect(prefix + ".indexer.weights_proj", out, prepared);
  }
}

namespace {

// Квантиль стандартного нормального закона (обратная функция распределения).
//
// Нужна один раз на слой, ради порога разреженности активации (у них —
// torch.distributions.Normal(0, 1).icdf). Начальное приближение — рациональное
// Эклама, затем два шага Галлея по erfc. libm здесь допустим: это постоянная,
// вычисляемая при построении модели и округляемая до float; расхождение двух
// libm в последнем разряде double до float не доходит.
double normal_quantile(double p) {
  LLM_CHECK_MSG(p > 0.0 && p < 1.0, "квантиль при p = " << p);
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                             -2.759285104469687e+02, 1.383577518672690e+02,
                             -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                             -1.556989798598866e+02, 6.680131188771972e+01,
                             -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                             -2.400758277161838e+00, -2.549732539343734e+00,
                             4.374664141464968e+00,  2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                             2.445134137142996e+00, 3.754408661907416e+00};
  const double low = 0.02425;
  double x;
  if (p < low) {
    const double q = std::sqrt(-2.0 * std::log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  } else if (p <= 1.0 - low) {
    const double q = p - 0.5;
    const double r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) *
        q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  } else {
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  for (int step = 0; step < 2; ++step) {
    const double error = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;
    const double u = error * std::sqrt(2.0 * M_PI) * std::exp(x * x / 2.0);
    x = x - u / (1.0 + x * u / 2.0);
  }
  return x;
}

}  // namespace

Mlp::Mlp(const ModelConfig& config, Rng* rng, int64_t hidden,
         WeightStorage storage, float sparsity)
    : kind_(config.ffn), sparsity_(sparsity) {
  if (sparsity_ > 0.0f) {
    cutoff_multiplier_ =
        static_cast<float>(normal_quantile(static_cast<double>(sparsity_)));
  }
  const int64_t width = hidden != 0 ? hidden : config.ffn_hidden;
  LLM_CHECK_MSG(width > 0, "ширина FFN " << width << " пуста");
  if (gated()) {
    gate_ = Linear(config.d_model, width, config.init_std, rng, config.ffn_bias,
                   storage);
  }
  up_ = Linear(config.d_model, width, config.init_std, rng, config.ffn_bias,
               storage);
  down_ = Linear(width, config.d_model, residual_init_std(config), rng,
                 config.ffn_bias, storage);
}

Var Mlp::forward(const Var& input, ForwardStats* stats) const {
  if (gated()) {
    // Вентиль решает, какие каналы пропустить дальше, и решение зависит от
    // входа. У обычного FFN такого выбора нет: активация применяется к
    // каждому каналу одинаково.
    Var raw_gate = gate_.forward(input);
    if (sparsity_ > 0.0f) {
      // Гауссов порог (Gemma3nTextMLP._gaussian_topk): по последней оси берутся
      // среднее и среднеквадратичное отклонение (без поправки на выборку),
      // порог — среднее + отклонение * квантиль, а ниже порога вентиль
      // обнуляется. Остаётся relu(x - порог); GELU применится уже к нему.
      const std::vector<int> last = {static_cast<int>(raw_gate.shape().rank()) -
                                     1};
      const Var mean = autograd::mean(raw_gate, last, true);
      const Var centered = autograd::sub(raw_gate, mean);
      const Var deviation = autograd::sqrt(
          autograd::mean(autograd::mul(centered, centered), last, true));
      const Var cutoff = autograd::add(
          mean, autograd::mul_scalar(deviation, cutoff_multiplier_));
      raw_gate = autograd::relu(autograd::sub(raw_gate, cutoff));
    }
    if (stats != nullptr) {
      // Доля каналов, которые вентиль пропускает дальше. Схлопывание к нулю
      // или к единице означало бы, что вентиль перестал выбирать и FFN
      // выродился в обычный.
      stats->gate_open_fraction.push_back(
          ops::positive_fraction(raw_gate.value()));
    }
    // Активация вентиля — единственное, чем SwiGLU отличается от GeGLU.
    const Var gate = kind_ == FfnKind::kGeGlu ? autograd::gelu(raw_gate)
                                              : autograd::silu(raw_gate);
    const Var up = up_.forward(input);
    return down_.forward(autograd::mul(gate, up));
  }
  return down_.forward(autograd::gelu(up_.forward(input)));
}

void Mlp::enable_lora(const LoraConfig& config, Rng* rng) {
  if (!config.ffn) {
    return;
  }
  if (gated()) {
    gate_.enable_lora(config.rank, config.alpha, rng);
  }
  up_.enable_lora(config.rank, config.alpha, rng);
  down_.enable_lora(config.rank, config.alpha, rng);
}

void Mlp::merge_lora() {
  if (gated()) {
    gate_.merge_lora();
  }
  up_.merge_lora();
  down_.merge_lora();
}

void Mlp::freeze() {
  if (gated()) {
    gate_.freeze();
  }
  up_.freeze();
  down_.freeze();
}

void Mlp::pack_half() {
  if (gated()) {
    gate_.pack_half();
  }
  up_.pack_half();
  down_.pack_half();
}

int64_t Mlp::pack_int8() {
  int64_t bytes = 0;
  if (gated()) {
    bytes += gate_.pack_int8();
  }
  return bytes + up_.pack_int8() + down_.pack_int8();
}

int64_t Mlp::pack_int4() {
  // Те же матрицы, что у pack_int8 (разбор — там).
  int64_t bytes = 0;
  if (gated()) {
    bytes += gate_.pack_int4();
  }
  return bytes + up_.pack_int4() + down_.pack_int4();
}

void Mlp::collect(const std::string& prefix, std::vector<NamedParameter>* out,
                  Prepared prepared) {
  if (gated()) {
    gate_.collect(prefix + ".gate", out, prepared);
  }
  up_.collect(prefix + ".up", out, prepared);
  down_.collect(prefix + ".down", out, prepared);
}

namespace {

// eps нормировки по L2 запросов и ключей. Отдельная константа, а не
// config.norm_eps: та стоит в нормировках остаточного потока, и связывать два
// разных решения одним числом значило бы, что правка одного молча меняет
// другое.
const float kLinearL2Eps = 1e-6f;

// Границы начального логарифма скорости забывания.
//
// Выписаны константами намеренно. У чужой реализации это log от равномерной
// величины на [0.01, 16], но std::log развёл бы машины уже на инициализации:
// начальные веса определяют весь прогон. Поэтому равномерное берётся сразу в
// логарифмической шкале — распределение выходит другое (логарифмически
// равномерное вместо равномерного), и это даже ближе к смыслу: скорости
// забывания у голов расходятся геометрически, а не линейно. При импорте
// значение приходит из файла, и начальное не играет роли.
const float kDecayLogLow = -4.605170186f;  // log(0.01)
const float kDecayLogHigh = 2.772588722f;  // log(16)

}  // namespace

LinearAttention::LinearAttention(const ModelConfig& config, Rng* rng,
                                 WeightStorage storage)
    : config_(config) {
  const int64_t d_model = config.d_model;
  const int64_t v_heads = config.linear_v_heads();

  qkv_ = Linear(d_model, config.linear_conv_dim(), config.init_std, rng, false,
                storage);
  gate_ = Linear(d_model, config.linear_v_dim(), config.init_std, rng, false,
                 storage);
  // beta и decay остаются float и в режиме kInt8Only: они и при pack_int8 не
  // квантуются, причины там же. По байтам это ничто.
  beta_ = Linear(d_model, v_heads, config.init_std, rng);
  decay_ = Linear(d_model, v_heads, config.init_std, rng);
  output_ = Linear(config.linear_v_dim(), d_model, residual_init_std(config),
                   rng, false, storage);

  conv_weight_ = Var::leaf(normal_tensor(Shape({config.linear_conv_dim(),
                                                config.linear_conv_kernel}),
                                         config.init_std, rng),
                           true, "linear.conv");

  // Сдвиг под softplus начинается с единицы: тогда распад на старте заметно
  // меньше единицы, и состояние не копит прошлое без границы.
  decay_bias_ = Var::leaf(Tensor::full(Shape({v_heads}), 1.0f), true,
                          "linear.decay_bias");

  Tensor decay_log = Tensor::uninitialized(Shape({v_heads}));
  for (int64_t head = 0; head < v_heads; ++head) {
    decay_log.data()[head] = rng->uniform(kDecayLogLow, kDecayLogHigh);
  }
  decay_log_ = Var::leaf(decay_log, true, "linear.decay_log");

  // Вес вентильной нормировки начинается с ЕДИНИЦЫ, а не с нуля, даже когда
  // zero_centered_norm включён. Это не недосмотр: у вентильной нормировки
  // соглашение другое — множителем служит сам вес. Одно общее правило здесь
  // дало бы нулевой множитель и зарезало бы весь выход слоя.
  norm_weight_ =
      Var::leaf(Tensor::full(Shape({config.linear_v_head_dim()}), 1.0f), true,
                "linear.norm");
}

Var LinearAttention::forward(const Var& input, const LinearState& state,
                             LinearState* final_state) const {
  LLM_CHECK_MSG(input.shape().rank() == 3,
                "линейное внимание ждёт (батч, позиция, канал), получено "
                    << input.shape());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t k_heads = config_.linear_k_heads();
  const int64_t v_heads = config_.linear_v_heads();
  const int64_t k_head_dim = config_.linear_k_head_dim();
  const int64_t v_head_dim = config_.linear_v_head_dim();
  const int64_t k_dim = config_.linear_k_dim();
  const int64_t v_dim = config_.linear_v_dim();

  // Свёртка по времени и активация: запрос, ключ и значение проходят её
  // вместе, одной проекцией и одним ядром на канал.
  // Состояние свёртки — это её ВХОД, последние kernel - 1 позиций, поэтому
  // забирается оно до активации, а не после.
  Tensor* window_out = final_state != nullptr ? &final_state->window : nullptr;
  const Var mixed = autograd::silu(autograd::causal_conv1d(
      qkv_.forward(input), conv_weight_, state.window, window_out));

  // Срез по последней оси: сначала запрос, потом ключ, потом значение. Порядок
  // тот же, что у чужой проекции, и менять его нельзя — веса встали бы не на
  // свои места.
  const auto to_heads = [&](const Var& flat, int64_t heads, int64_t dim) {
    return autograd::permute(
        autograd::reshape(flat, Shape({batch, seq, heads, dim})), {0, 2, 1, 3});
  };
  Var query =
      to_heads(autograd::slice(mixed, 2, 0, k_dim), k_heads, k_head_dim);
  Var key =
      to_heads(autograd::slice(mixed, 2, k_dim, k_dim), k_heads, k_head_dim);
  const Var value = to_heads(autograd::slice(mixed, 2, 2 * k_dim, v_dim),
                             v_heads, v_head_dim);

  // Голов значений больше, чем голов ключей: запрос и ключ размножаются
  // подряд, тем же repeat_kv, что и у GQA. Чередование там уже закреплено
  // тестом, и оно совпадает с чужим repeat_interleave.
  const int64_t repeats = config_.linear_heads_per_key();
  query = repeat_kv(query, batch, k_heads, repeats, seq, k_head_dim);
  key = repeat_kv(key, batch, k_heads, repeats, seq, k_head_dim);

  // Нормировка по L2 держит длины запроса и ключа в единице: на этом стоит
  // определяющее свойство дельта-правила — чтение по тому же ключу возвращает
  // записанное. Деление запроса на корень из размерности головы — то же
  // масштабирование, что у обычного внимания, только здесь оно применяется к
  // запросу заранее, а не к оценкам.
  query =
      autograd::mul_scalar(autograd::l2_normalize(query, kLinearL2Eps),
                           1.0f / std::sqrt(static_cast<float>(k_head_dim)));
  key = autograd::l2_normalize(key, kLinearL2Eps);

  // beta: насколько решительно записывается поправка. Сигмоида держит её в
  // (0, 1).
  const Var beta =
      autograd::permute(autograd::sigmoid(beta_.forward(input)), {0, 2, 1});

  // Множитель распада: d = exp(-exp(A_log) * softplus(a + dt_bias)).
  // Показатель неположителен, поэтому d лежит в (0, 1] — прошлое забывается,
  // а не усиливается. Экспонента здесь своя: ops::exp через libm на пути
  // модели развёл бы машины.
  const Var raw_decay =
      autograd::add(decay_.forward(input),
                    autograd::reshape(decay_bias_, Shape({1, 1, v_heads})));
  const Var rate =
      autograd::reshape(autograd::exp_own(decay_log_), Shape({1, 1, v_heads}));
  const Var decay = autograd::permute(
      autograd::exp_own(
          autograd::neg(autograd::mul(rate, autograd::softplus(raw_decay)))),
      {0, 2, 1});

  Tensor* recurrent_out =
      final_state != nullptr ? &final_state->recurrent : nullptr;
  const Var mixed_state = autograd::gated_delta_rule(
      query, key, value, decay, beta, state.recurrent, recurrent_out);

  // Обратно к (батч, позиция, голова, канал): вентильная нормировка идёт по
  // последней оси, то есть по размерности головы значений.
  const Var by_head = autograd::permute(mixed_state, {0, 2, 1, 3});
  const Var gate = autograd::reshape(gate_.forward(input),
                                     Shape({batch, seq, v_heads, v_head_dim}));
  // Вентильная нормировка: нормировать, умножить на вес, умножить на silu
  // вентиля. Отдельной операции для этого не нужно — она ровно эта цепочка, и
  // вес здесь обычный, от единицы, а не с нулевым центром.
  const Var normalized =
      autograd::mul(autograd::rms_norm(by_head, norm_weight_, config_.norm_eps),
                    autograd::silu(gate));

  return output_.forward(
      autograd::reshape(normalized, Shape({batch, seq, v_dim})));
}

void LinearAttention::collect(const std::string& prefix,
                              std::vector<NamedParameter>* out,
                              Prepared prepared) {
  qkv_.collect(prefix + ".qkv", out, prepared);
  gate_.collect(prefix + ".gate", out, prepared);
  beta_.collect(prefix + ".beta", out, prepared);
  decay_.collect(prefix + ".decay", out, prepared);
  output_.collect(prefix + ".output", out, prepared);

  NamedParameter conv;
  conv.name = prefix + ".conv";
  conv.value = &conv_weight_;
  out->push_back(conv);

  NamedParameter bias;
  bias.name = prefix + ".decay_bias";
  bias.value = &decay_bias_;
  out->push_back(bias);

  NamedParameter rate;
  rate.name = prefix + ".decay_log";
  rate.value = &decay_log_;
  out->push_back(rate);

  NamedParameter norm;
  norm.name = prefix + ".norm";
  norm.value = &norm_weight_;
  out->push_back(norm);
}

void LinearAttention::freeze() {
  qkv_.freeze();
  gate_.freeze();
  beta_.freeze();
  decay_.freeze();
  output_.freeze();
  conv_weight_ = Var::constant(conv_weight_.value());
  decay_bias_ = Var::constant(decay_bias_.value());
  decay_log_ = Var::constant(decay_log_.value());
  norm_weight_ = Var::constant(norm_weight_.value());
}

void LinearAttention::pack_half() {
  qkv_.pack_half();
  gate_.pack_half();
  beta_.pack_half();
  decay_.pack_half();
  output_.pack_half();
}

int64_t LinearAttention::pack_int8() {
  // beta_ и decay_ НЕ квантуются, и причин две. По байтам это ничто: по одному
  // столбцу на голову значений. А по смыслу они питают рекуррентное правило
  // обновления — decay идёт под softplus и экспоненту в коэффициент забывания,
  // beta задаёт силу записи, и шум в них копится по всей длине
  // последовательности, а не по одному слою. ЧУВСТВИТЕЛЬНОСТЬ Я НЕ ИЗМЕРЯЛ: это
  // осторожность, а не результат. Квантовать их, чтобы выяснить, — одна строка.
  return qkv_.pack_int8() + gate_.pack_int8() + output_.pack_int8();
}

int64_t LinearAttention::pack_int4() {
  // Те же матрицы, что у pack_int8 (разбор — там).
  return qkv_.pack_int4() + gate_.pack_int4() + output_.pack_int4();
}

namespace {

// Начальное значение параметра скорости забывания RG-LRU. У чужой реализации
// оно получается из равномерного u на [0.9^2, 0.999^2] как log(u^(-1/2) - 1)
// (_init_weights, RecurrentGemmaRglru), но log и степень через libm развели бы
// машины уже на инициализации — а начальные веса определяют весь прогон. Как
// и у дельта-правила, равномерное берётся сразу в шкале параметра, между двумя
// константами, посчитанными заранее: log(0.999^-1 - 1) и log(0.9^-1 - 1) при
// u = 0.999^2 + 1e-8 и 0.9^2 + 1e-8. Распределение выходит чуть другое, а
// диапазон забывания тот же: от 0.9 до 0.999 на шаг при нулевом гейте.
const float kRgParamLow = -6.906759789f;
const float kRgParamHigh = -2.197224639f;

}  // namespace

RgLru::RgLru(const ModelConfig& config, Rng* rng, WeightStorage storage)
    : config_(config) {
  const int64_t d_model = config.d_model;
  const int64_t width = config.rg_lru_width();
  const int64_t blocks = config.n_heads;
  const int64_t block = config.rg_lru_block_width();

  linear_y_ = Linear(d_model, width, config.init_std, rng, true, storage);
  linear_x_ = Linear(d_model, width, config.init_std, rng, true, storage);
  linear_out_ =
      Linear(width, d_model, residual_init_std(config), rng, true, storage);
  conv_weight_ =
      Var::leaf(normal_tensor(Shape({width, config.linear_conv_kernel}),
                              config.init_std, rng),
                true, "rg_lru.conv");
  conv_bias_ =
      Var::leaf(Tensor::zeros(Shape({width})), true, "rg_lru.conv_bias");
  input_gate_weight_ = Var::leaf(
      normal_tensor(Shape({blocks, block, block}), config.init_std, rng), true,
      "rg_lru.input_gate");
  input_gate_bias_ = Var::leaf(Tensor::zeros(Shape({blocks, block})), true,
                               "rg_lru.input_gate_bias");
  recurrent_gate_weight_ = Var::leaf(
      normal_tensor(Shape({blocks, block, block}), config.init_std, rng), true,
      "rg_lru.recurrent_gate");
  recurrent_gate_bias_ = Var::leaf(Tensor::zeros(Shape({blocks, block})), true,
                                   "rg_lru.recurrent_gate_bias");
  Tensor param = Tensor::uninitialized(Shape({width}));
  for (int64_t channel = 0; channel < width; ++channel) {
    param.data()[channel] = rng->uniform(kRgParamLow, kRgParamHigh);
  }
  recurrent_param_ = Var::leaf(param, true, "rg_lru.recurrent_param");
}

Var RgLru::forward(const Var& input, int64_t position_offset,
                   const LinearState& state, LinearState* final_state) const {
  LLM_CHECK_MSG(
      input.shape().rank() == 3,
      "RG-LRU ждёт (батч, позиция, канал), получено " << input.shape());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t width = config_.rg_lru_width();
  const int64_t blocks = config_.n_heads;
  const int64_t block = config_.rg_lru_block_width();

  // Ветвь y: проекция и GELU.
  const Var y_branch = autograd::gelu(linear_y_.forward(input));

  // Ветвь x: проекция и причинная свёртка со свободным членом. Состояние
  // свёртки — её ВХОД, поэтому окно забирается до свёртки.
  Tensor* window_out = final_state != nullptr ? &final_state->window : nullptr;
  const Var convolved = autograd::add(
      autograd::causal_conv1d(linear_x_.forward(input), conv_weight_,
                              state.window, window_out),
      autograd::reshape(conv_bias_, Shape({1, 1, width})));

  // Блочно-диагональный гейт: (b, t, W) -> (блоки, b*t, блок), матрица на
  // каждый блок, обратно.
  const Var by_block = autograd::permute(
      autograd::reshape(convolved, Shape({batch * seq, blocks, block})),
      {1, 0, 2});
  const auto gate = [&](const Var& weight, const Var& bias) {
    const Var product =
        autograd::add(autograd::matmul(by_block, weight),
                      autograd::reshape(bias, Shape({blocks, 1, block})));
    return autograd::sigmoid(autograd::reshape(
        autograd::permute(product, {1, 0, 2}), Shape({batch, seq, width})));
  };
  const Var input_gate = gate(input_gate_weight_, input_gate_bias_);
  const Var recurrent_gate = gate(recurrent_gate_weight_, recurrent_gate_bias_);

  // a = exp(-8 * r * softplus(p)); экспонента своя, как у дельта-правила.
  const Var log_decay = autograd::mul_scalar(
      autograd::mul(recurrent_gate,
                    autograd::softplus(autograd::reshape(
                        recurrent_param_, Shape({1, 1, width})))),
      -8.0f);
  Var decay = autograd::exp_own(log_decay);
  const Var decay_square =
      autograd::exp_own(autograd::mul_scalar(log_decay, 2.0f));

  // Множитель sqrt(1 - a^2) с ограниченной производной.
  Var multiplier = autograd::sqrt_bounded(
      autograd::add_scalar(autograd::neg(decay_square), 1.0f));

  // Сброс на позиции ноль: там a = 0 (состояние не переносится), а множитель
  // равен единице. Вне позиции ноль маска — единица, и ничего не меняется.
  if (position_offset == 0 && seq > 0) {
    Tensor keep = Tensor::full(Shape({1, seq, 1}), 1.0f);
    keep.data()[0] = 0.0f;
    Tensor reset = Tensor::zeros(Shape({1, seq, 1}));
    reset.data()[0] = 1.0f;
    decay = autograd::mul(decay, Var::constant(keep));
    multiplier = autograd::add(autograd::mul(multiplier, Var::constant(keep)),
                               Var::constant(reset));
  }

  const Var normalized =
      autograd::mul(autograd::mul(convolved, input_gate), multiplier);
  Tensor* recurrent_out =
      final_state != nullptr ? &final_state->recurrent : nullptr;
  const Var hidden = autograd::diagonal_scan(decay, normalized, state.recurrent,
                                             recurrent_out);
  return linear_out_.forward(autograd::mul(hidden, y_branch));
}

void RgLru::collect(const std::string& prefix, std::vector<NamedParameter>* out,
                    Prepared prepared) {
  linear_y_.collect(prefix + ".linear_y", out, prepared);
  linear_x_.collect(prefix + ".linear_x", out, prepared);
  linear_out_.collect(prefix + ".linear_out", out, prepared);
  const auto add = [&](const char* name, Var* value) {
    NamedParameter parameter;
    parameter.name = prefix + name;
    parameter.value = value;
    out->push_back(parameter);
  };
  add(".conv", &conv_weight_);
  add(".conv_bias", &conv_bias_);
  add(".input_gate", &input_gate_weight_);
  add(".input_gate_bias", &input_gate_bias_);
  add(".recurrent_gate", &recurrent_gate_weight_);
  add(".recurrent_gate_bias", &recurrent_gate_bias_);
  add(".recurrent_param", &recurrent_param_);
}

void RgLru::freeze() {
  linear_y_.freeze();
  linear_x_.freeze();
  linear_out_.freeze();
  conv_weight_ = Var::constant(conv_weight_.value());
  conv_bias_ = Var::constant(conv_bias_.value());
  input_gate_weight_ = Var::constant(input_gate_weight_.value());
  input_gate_bias_ = Var::constant(input_gate_bias_.value());
  recurrent_gate_weight_ = Var::constant(recurrent_gate_weight_.value());
  recurrent_gate_bias_ = Var::constant(recurrent_gate_bias_.value());
  recurrent_param_ = Var::constant(recurrent_param_.value());
}

void RgLru::pack_half() {
  linear_y_.pack_half();
  linear_x_.pack_half();
  linear_out_.pack_half();
}

int64_t RgLru::pack_int8() {
  // Гейты и параметр забывания не квантуются: это те же рекуррентные
  // коэффициенты, что у дельта-правила, и шум в них копится по всей длине.
  // Чувствительность не измерялась.
  return linear_y_.pack_int8() + linear_x_.pack_int8() +
         linear_out_.pack_int8();
}

int64_t RgLru::pack_int4() {
  // Те же матрицы, что у pack_int8 (разбор — там).
  return linear_y_.pack_int4() + linear_x_.pack_int4() +
         linear_out_.pack_int4();
}

namespace {

// Что видит выбор лучших у роутера: оценка плюс сдвиг эксперта (его нет у
// softmax-роутера — тогда bias не определён), а при групповом выборе — ещё и
// обнулённые (минус бесконечность) эксперты тех групп, которые не прошли.
// Порядок и формулы — DeepseekV3TopkRouter (modeling_deepseek_v3.py:135-152):
//
//   выбор            = оценки + сдвиг
//   оценка группы    = сумма двух лучших значений выбора внутри группы
//   прошедшие группы = top-groups по оценке группы
//   эксперты вне прошедших групп получают минус бесконечность.
//
// У DeepSeek-V2 (group_limited_greedy, modeling_deepseek_v2.py:104-115) оценка
// группы — наибольшая оценка в ней (group_by_max), а эксперты вне прошедших
// групп получают нуль, а не минус бесконечность. Разницы нет: оценки softmax
// положительны, а в прошедших группах экспертов хватает (проверяет validate),
// так что вне групп никто не окажется выше внутри.
//
// Равенства разрешаются меньшим номером, как везде у нас (ops::top_k_rows): у
// чужого torch.topk правило не читалось, и воспроизводимость нам важнее
// совпадения на равенстве, которого у настоящих весов практически не бывает.
Tensor router_selection(const Tensor& scores, const Tensor& bias,
                        int64_t groups, int64_t top_groups, bool group_by_max) {
  const int64_t tokens = scores.dim(0);
  const int64_t experts = scores.dim(1);
  const Tensor dense = scores.contiguous();
  Tensor selection = Tensor::uninitialized(Shape({tokens, experts}));
  for (int64_t token = 0; token < tokens; ++token) {
    for (int64_t expert = 0; expert < experts; ++expert) {
      selection.data()[token * experts + expert] =
          dense.data()[token * experts + expert] +
          (bias.defined() ? bias.data()[expert] : 0.0f);
    }
  }
  if (groups == 0) {
    return selection;
  }

  const int64_t size = experts / groups;
  Tensor group_scores = Tensor::uninitialized(Shape({tokens, groups}));
  for (int64_t token = 0; token < tokens; ++token) {
    for (int64_t group = 0; group < groups; ++group) {
      float first = -std::numeric_limits<float>::infinity();
      float second = first;
      for (int64_t member = 0; member < size; ++member) {
        const float value =
            selection.data()[token * experts + group * size + member];
        if (value > first) {
          second = first;
          first = value;
        } else if (value > second) {
          second = value;
        }
      }
      group_scores.data()[token * groups + group] =
          group_by_max ? first : first + second;
    }
  }
  std::vector<std::int32_t> passed;
  ops::top_k_rows(group_scores, top_groups, &passed);
  for (int64_t token = 0; token < tokens; ++token) {
    std::vector<bool> allowed(static_cast<std::size_t>(groups), false);
    for (int64_t slot = 0; slot < top_groups; ++slot) {
      allowed[static_cast<std::size_t>(
          passed[static_cast<std::size_t>(token * top_groups + slot)])] = true;
    }
    for (int64_t expert = 0; expert < experts; ++expert) {
      if (!allowed[static_cast<std::size_t>(expert / size)]) {
        selection.data()[token * experts + expert] =
            -std::numeric_limits<float>::infinity();
      }
    }
  }
  return selection;
}

}  // namespace

MoeMlp::MoeMlp(const ModelConfig& config, Rng* rng, WeightStorage storage)
    : config_(config) {
  LLM_CHECK_GT(config.moe_experts, static_cast<int64_t>(0));

  // Роутер — одна матрица без свободного члена: у них это nn.Parameter, а не
  // Linear (modeling_qwen3_moe.py:257), то есть свободного члена там нет.
  //
  // Инициализация РАЗНАЯ, и это сознательно. У них вес роутера заводится
  // нулями (там же), то есть на первом шаге все вероятности равны буквально, и
  // выбор лучших k достаётся первым k экспертам у КАЖДОГО токена. Для
  // дообучения готовой модели это безразлично — вес всё равно придёт из файла,
  // — а обучение с нуля такой старт замедляет: остальные эксперты не получают
  // ни одного токена, пока балансировка не разведёт логиты. Обычный разброс
  // init_std разводит их сразу, и ничего не ломает: при загрузке чужих весов
  // инициализация всё равно затирается.
  router_ = Linear(config.d_model, config.moe_experts, config.init_std, rng);
  if (config.moe_gemma4) {
    router_scale_ = Var::leaf(Tensor::full(Shape({config.d_model}), 1.0f), true,
                              "router_scale");
    expert_scale_ = Var::leaf(Tensor::full(Shape({config.moe_experts}), 1.0f),
                              true, "expert_scale");
  }
  if (config.moe_sigmoid_router) {
    // Нулевой сдвиг — старт без предпочтений. Постоянный узел: градиент до него
    // не идёт, и оптимизатор его не берёт.
    bias_ = Var::constant(Tensor::zeros(Shape({config.moe_experts})));
  }

  experts_.reserve(static_cast<std::size_t>(config.moe_experts));
  for (int64_t expert = 0; expert < config.moe_experts; ++expert) {
    experts_.push_back(Mlp(config, rng, config.moe_hidden, storage));
  }

  if (config.moe_shared_hidden != 0) {
    shared_ = Mlp(config, rng, config.moe_shared_hidden, storage);
    if (config.moe_shared_gate) {
      // Вентиль общего эксперта — одно число на токен. У DeepSeek его нет.
      shared_gate_ = Linear(config.d_model, 1, config.init_std, rng);
    }
  }
}

Var MoeMlp::forward(const Var& input, ForwardStats* stats, RouterTrace* trace,
                    const Var* router_input) const {
  // Диагностика вентилей SwiGLU экспертам не передаётся намеренно: в ней по
  // одному значению на слой, а здесь слоёв-экспертов много, и k значений от
  // одного слоя смешались бы с значениями остальных.
  (void)stats;

  const Shape shape = input.shape();
  const int64_t width = shape.dim(shape.rank() - 1);
  LLM_CHECK_EQ(width, config_.d_model);
  const int64_t tokens = input.value().numel() / width;
  if (tokens == 0) {
    // Следа тоже не остаётся: записать сюда тензор на нуле строк значило бы
    // отдать потерям балансировки деление на нуль.

    // Пустой вход: ни одного токена роутеру не досталось. Тождество здесь
    // верно — результат той же формы и так пуст.
    return input;
  }

  const int64_t experts = config_.moe_experts;
  const int64_t chosen = config_.moe_experts_per_token;
  const Var flat = autograd::reshape(input, Shape({tokens, width}));

  // Softmax по ВСЕМ экспертам, и только потом выбор лучших. Порядок их
  // (modeling_qwen3_moe.py:262-264): веса выбранных в сумме дают меньше
  // единицы, и ровно это потом правит (или не правит) moe_normalize_weights.
  //
  // Честно про этот порядок: на САМ ВЫБОР он не влияет вовсе. Softmax строго
  // монотонен, поэтому k наибольших вероятностей — это те же k наибольших
  // логитов, и правило разрешения равенств у них тоже одно. Порядок меняет
  // только ВЕСА, и выбор здесь сделан ради сходства с их кодом, а не ради
  // другого результата.
  Var routed = flat;
  if (config_.moe_gemma4) {
    // Gemma4TextRouter: нормировка без веса, вектор scale и множитель d^-0.5.
    // Нормируется остаток (router_input), а не вход экспертов.
    const Var source =
        router_input != nullptr
            ? autograd::reshape(*router_input, Shape({tokens, width}))
            : flat;
    const Var unit =
        Var::constant(Tensor::full(Shape({config_.d_model}), 1.0f));
    routed = autograd::mul_scalar(
        autograd::mul(
            autograd::rms_norm(source, unit, config_.norm_eps),
            autograd::reshape(router_scale_, Shape({1, config_.d_model}))),
        1.0f / std::sqrt(static_cast<float>(config_.d_model)));
  }
  const Var logits = router_.forward(routed);
  // Роутер на сигмоидах (DeepSeek-V3) даёт независимые оценки вместо
  // конкурирующих вероятностей; всё, что ниже называется probabilities, в этом
  // случае — оценки, а не распределение. Выбор идёт по оценкам со сдвигом, а в
  // вес сдвиг не входит.
  const bool sigmoid_router = config_.moe_sigmoid_router;
  const Var probabilities =
      sigmoid_router ? autograd::sigmoid(logits) : autograd::softmax(logits);

  std::vector<std::int32_t> choice;
  if (sigmoid_router || config_.moe_groups > 0) {
    // У softmax-роутера сдвига нет: пустой тензор вместо него.
    ops::top_k_rows(router_selection(probabilities.value(),
                                     sigmoid_router ? bias_.value() : Tensor(),
                                     config_.moe_groups, config_.moe_top_groups,
                                     config_.moe_group_score_max),
                    chosen, &choice);
  } else {
    ops::top_k_rows(probabilities.value(), chosen, &choice);
  }

  // Кому что досталось. Маска выбранного заводится ТОЛЬКО при нормировке, и
  // это не экономия на спичках: ниже вес каждого эксперта достаётся выбором
  // ячейки, то есть невыбранных вероятностей слой не касается вовсе — ни на
  // прямом проходе, ни на обратном. Единственное место, где нужны именно
  // нули на месте невыбранных, — это ЗНАМЕНАТЕЛЬ нормировки: сумма по всей
  // строке обязана быть суммой выбранных, а не единицей.
  std::vector<std::vector<std::int32_t>> expert_rows(
      static_cast<std::size_t>(experts));
  std::vector<std::vector<std::int32_t>> expert_cells(
      static_cast<std::size_t>(experts));
  Tensor mask;
  if (config_.moe_normalize_weights) {
    mask = Tensor::zeros(Shape({tokens, experts}));
  }
  for (int64_t token = 0; token < tokens; ++token) {
    for (int64_t slot = 0; slot < chosen; ++slot) {
      const int64_t expert =
          choice[static_cast<std::size_t>(token * chosen + slot)];
      if (mask.defined()) {
        mask.data()[token * experts + expert] = 1.0f;
      }
      expert_rows[static_cast<std::size_t>(expert)].push_back(
          static_cast<std::int32_t>(token));
      // Номер ячейки веса в развёрнутом виде: так вес эксперта достаётся тем
      // же выбором строк, без вырезания столбца.
      expert_cells[static_cast<std::size_t>(expert)].push_back(
          static_cast<std::int32_t>(token * experts + expert));
    }
  }

  // Выбор дискретный, и градиента у него нет: маска — постоянная. Умножение на
  // неё и есть обратный проход выбора, до невыбранных вероятностей градиент не
  // доходит. У softmax, однако, он размазывается по всем логитам сразу,
  // поэтому вес роутера получает градиент целиком, а не только выбранными
  // столбцами.
  Var weights = probabilities;
  if (config_.moe_normalize_weights) {
    weights = autograd::mul(probabilities, Var::constant(std::move(mask)));
    Var denominator = autograd::sum(weights, std::vector<int>({1}), true);
    if (sigmoid_router) {
      // 1e-20 в знаменателе у них стоит всегда (modeling_deepseek_v3.py:155);
      // у softmax-роутера сумма выбранных не бывает нулём, и там прежняя
      // формула остаётся без добавки — чтобы прежние модели считали ровно то
      // же.
      denominator = autograd::add_scalar(denominator, 1e-20f);
    }
    weights = autograd::div(weights, denominator);
  }
  if (config_.moe_gemma4) {
    // Масштаб эксперта множит вес выбранного после нормировки (у невыбранных
    // вес не читается вовсе).
    weights = autograd::mul(
        weights,
        autograd::reshape(expert_scale_, Shape({1, config_.moe_experts})));
  }
  if (config_.moe_routed_scale != 1.0f) {
    weights = autograd::mul_scalar(weights, config_.moe_routed_scale);
  }
  const Var flat_weights =
      autograd::reshape(weights, Shape({tokens * experts, 1}));

  // Каждый эксперт считает только свои токены. Эксперты обходятся по
  // возрастанию номера, и в этом же порядке их выходы складываются — порядок
  // задан, иначе результат зависел бы от того, как роутер разложил токены.
  std::vector<Var> parts;
  std::vector<std::vector<std::int32_t>> parts_rows;
  for (int64_t expert = 0; expert < experts; ++expert) {
    const std::vector<std::int32_t>& rows =
        expert_rows[static_cast<std::size_t>(expert)];
    if (rows.empty()) {
      continue;
    }
    const Var mine = autograd::take_rows(flat, rows);
    const Var computed =
        experts_[static_cast<std::size_t>(expert)].forward(mine, nullptr);
    const Var weight = autograd::take_rows(
        flat_weights, expert_cells[static_cast<std::size_t>(expert)]);
    parts.push_back(autograd::mul(computed, weight));
    parts_rows.push_back(rows);
  }
  Var combined = autograd::combine_rows(parts, parts_rows, tokens);

  if (trace != nullptr) {
    // Числа назначений считаются здесь, а не из маски: маска заводится только
    // при нормировке, а след нужен независимо от неё.
    RouterRecord record;
    // Штраф балансировки Switch устроен на распределении по экспертам. Оценки
    // сигмоид распределением не являются, и в след они идут нормированными на
    // сумму по экспертам — как у вспомогательной потери DeepSeek-V3 (там
    // s' = s / sum s). Остаётся различие: у них потеря считается по
    // последовательности, у нас — по всему батчу.
    record.probabilities =
        sigmoid_router
            ? autograd::div(
                  probabilities,
                  autograd::sum(probabilities, std::vector<int>({1}), true))
            : probabilities;
    record.assignments = Tensor::zeros(Shape({experts}));
    for (int64_t expert = 0; expert < experts; ++expert) {
      record.assignments.data()[expert] = static_cast<float>(
          expert_rows[static_cast<std::size_t>(expert)].size());
    }
    trace->push_back(record);
  }

  if (config_.moe_shared_hidden != 0) {
    // Общий эксперт считает КАЖДЫЙ токен. У Qwen его выход умножается на
    // сигмоиду отдельного вентиля — по одному числу на токен
    // (modeling_qwen3_5_moe.py:1008); у DeepSeek складывается как есть
    // (modeling_deepseek_v3.py:222).
    Var shared = shared_.forward(flat, nullptr);
    if (config_.moe_shared_gate) {
      shared =
          autograd::mul(autograd::sigmoid(shared_gate_.forward(flat)), shared);
    }
    combined = autograd::add(combined, shared);
  }

  return autograd::reshape(combined, shape);
}

void MoeMlp::freeze() {
  router_.freeze();
  if (config_.moe_gemma4) {
    router_scale_ = Var::constant(router_scale_.value());
    expert_scale_ = Var::constant(expert_scale_.value());
  }
  for (std::size_t expert = 0; expert < experts_.size(); ++expert) {
    experts_[expert].freeze();
  }
  if (config_.moe_shared_hidden != 0) {
    shared_.freeze();
    if (config_.moe_shared_gate) {
      shared_gate_.freeze();
    }
  }
}

void MoeMlp::enable_lora(const LoraConfig& config, Rng* rng) {
  if (config_.moe_shared_hidden != 0) {
    shared_.enable_lora(config, rng);  // сам смотрит на config.ffn
  }
}

void MoeMlp::merge_lora() {
  if (config_.moe_shared_hidden != 0) {
    shared_.merge_lora();
  }
}

void MoeMlp::pack_half() {
  router_.pack_half();
  for (std::size_t expert = 0; expert < experts_.size(); ++expert) {
    experts_[expert].pack_half();
  }
  if (config_.moe_shared_hidden != 0) {
    shared_.pack_half();
    if (config_.moe_shared_gate) {
      shared_gate_.pack_half();
    }
  }
}

int64_t MoeMlp::pack_int8() {
  // Роутер и вентиль общего эксперта НЕ квантуются. По байтам это
  // (d_model x экспертов) и (d_model x 1) — пустяк. А по смыслу роутер выбирает
  // экспертов ДИСКРЕТНО: шум в логитах, который в обычном слое сдвинул бы
  // выход на долю процента, здесь способен перевернуть выбор top-k и отправить
  // токен к другому эксперту целиком. ЧАСТОТУ ТАКИХ ПЕРЕВОРОТОВ Я НЕ ИЗМЕРЯЛ:
  // это осторожность, а не результат.
  int64_t bytes = 0;
  for (std::size_t expert = 0; expert < experts_.size(); ++expert) {
    bytes += experts_[expert].pack_int8();
  }
  if (config_.moe_shared_hidden != 0) {
    bytes += shared_.pack_int8();
  }
  return bytes;
}

int64_t MoeMlp::pack_int4() {
  // Те же матрицы, что у pack_int8 (разбор — там).
  int64_t bytes = 0;
  for (std::size_t expert = 0; expert < experts_.size(); ++expert) {
    bytes += experts_[expert].pack_int4();
  }
  if (config_.moe_shared_hidden != 0) {
    bytes += shared_.pack_int4();
  }
  return bytes;
}

void MoeMlp::collect(const std::string& prefix,
                     std::vector<NamedParameter>* out, Prepared prepared) {
  router_.collect(prefix + ".router", out, prepared);
  if (config_.moe_gemma4) {
    NamedParameter scale;
    scale.name = prefix + ".router_scale";
    scale.value = &router_scale_;
    out->push_back(scale);
    NamedParameter per_expert;
    per_expert.name = prefix + ".expert_scale";
    per_expert.value = &expert_scale_;
    out->push_back(per_expert);
  }
  for (std::size_t expert = 0; expert < experts_.size(); ++expert) {
    std::ostringstream name;
    name << prefix << ".expert" << expert;
    experts_[expert].collect(name.str(), out, prepared);
  }
  if (config_.moe_shared_hidden != 0) {
    // Внимание к именам: ".shared.gate" — это вентиль SwiGLU ВНУТРИ общего
    // эксперта, а ".shared_gate" — сигмоидный вентиль, решающий, сколько его
    // выхода пропустить. Разница в одной точке, а величины совершенно разные:
    // первая формы (d_model, ширина эксперта), вторая — (d_model, 1).
    shared_.collect(prefix + ".shared", out, prepared);
    if (config_.moe_shared_gate) {
      shared_gate_.collect(prefix + ".shared_gate", out, prepared);
    }
  }
  if (config_.moe_sigmoid_router) {
    // Сдвиг — постоянный узел: в список параметров он входит (чекпоинт и
    // подсчёт), а в обучаемые — нет.
    NamedParameter bias;
    bias.name = prefix + ".router_bias";
    bias.value = &bias_;
    out->push_back(bias);
  }
}

void MoeMlp::update_bias(const std::vector<float>& assignments, float rate) {
  LLM_CHECK_MSG(config_.moe_sigmoid_router,
                "сдвиг есть только у роутера на сигмоидах");
  LLM_CHECK_EQ(static_cast<int64_t>(assignments.size()), config_.moe_experts);
  double total = 0.0;
  for (std::size_t expert = 0; expert < assignments.size(); ++expert) {
    total += assignments[expert];
  }
  const double mean = total / static_cast<double>(config_.moe_experts);
  float* bias = bias_.value().data();
  for (std::size_t expert = 0; expert < assignments.size(); ++expert) {
    const double load = assignments[expert];
    // Меньше среднего — сдвиг вверх, больше — вниз, ровно среднее — на месте.
    const float direction = load < mean ? 1.0f : (load > mean ? -1.0f : 0.0f);
    bias[expert] += rate * direction;
  }
}

Gemma3nLayer::Gemma3nLayer(const ModelConfig& config, Rng* rng)
    : config_(config) {
  const int64_t d = config.d_model;
  const int64_t a = config.altup_inputs;
  const int64_t r = config.laurel_rank;
  const int64_t p = config.per_layer_dim;
  // Масштаб исправленного выхода начинается с нуля (так у них, и из файла он
  // всё равно приходит готовым); всё остальное — обычные веса, а нормировки —
  // с единичным весом.
  correct_output_scale_ =
      Var::leaf(Tensor::zeros(Shape({d})), true, "altup.correct_output_scale");
  correction_ = Linear(a, a, config.init_std, rng);
  prediction_ = Linear(a, a * a, config.init_std, rng);
  router_ = Linear(d, a, config.init_std, rng);
  router_norm_ = Norm(config, rng);
  laurel_left_ = Linear(d, r, config.init_std, rng);
  laurel_right_ = Linear(r, d, config.init_std, rng);
  laurel_norm_ = Norm(config, rng);
  input_gate_ = Linear(d, p, config.init_std, rng);
  projection_ = Linear(p, d, config.init_std, rng);
  post_norm_ = Norm(config, rng);
}

Var Gemma3nLayer::modalities(const Var& x) const {
  // Нормировка, множитель 1/d, проекция, тангенс. Тангенс — частный случай
  // мягкого предела (cap * tanh(x * scale / cap) при обоих, равных единице), и
  // своя реализация ядра у него уже есть, без libm.
  const Var routed = router_.forward(autograd::mul_scalar(
      router_norm_.forward(x), 1.0f / static_cast<float>(config_.d_model)));
  return autograd::softcap(routed, 1.0f, 1.0f);
}

std::vector<Var> Gemma3nLayer::predict(const std::vector<Var>& streams) const {
  const int64_t a = config_.altup_inputs;
  LLM_CHECK_MSG(static_cast<int64_t>(streams.size()) == a,
                "потоков " << streams.size() << " вместо " << a);
  // Коэффициенты предсказания: плоский выход проекции (b, t, a * a) — это
  // матрица a x a по строкам, строка p собирает предсказание потока p из всех
  // потоков (в их коде это reshape, permute и matmul, и по смыслу — то же).
  const Var coefficients = prediction_.forward(modalities(streams[0]));
  std::vector<Var> predictions;
  for (int64_t p = 0; p < a; ++p) {
    Var sum;
    for (int64_t q = 0; q < a; ++q) {
      const Var term =
          autograd::mul(streams[static_cast<std::size_t>(q)],
                        autograd::slice(coefficients, 2, p * a + q, 1));
      sum = q == 0 ? term : autograd::add(sum, term);
    }
    // Исходный поток прибавляется ПОСЛЕ суммы, а не в начале: так у них
    // (predictions += hidden_states после matmul).
    predictions.push_back(
        autograd::add(sum, streams[static_cast<std::size_t>(p)]));
  }
  return predictions;
}

std::vector<Var> Gemma3nLayer::correct(const std::vector<Var>& predictions,
                                       const Var& activated) const {
  const int64_t a = config_.altup_inputs;
  const Var innovation = autograd::sub(activated, predictions[0]);
  // Коэффициенты поправки: проекция плюс единица, по одному на поток.
  const Var coefficients =
      autograd::add_scalar(correction_.forward(modalities(activated)), 1.0f);
  std::vector<Var> corrected;
  for (int64_t p = 0; p < a; ++p) {
    corrected.push_back(autograd::add(
        autograd::mul(innovation, autograd::slice(coefficients, 2, p, 1)),
        predictions[static_cast<std::size_t>(p)]));
  }
  return corrected;
}

Var Gemma3nLayer::scale_output(const Var& corrected) const {
  return autograd::mul(
      corrected,
      autograd::reshape(correct_output_scale_, Shape({1, 1, config_.d_model})));
}

Var Gemma3nLayer::laurel(const Var& normed) const {
  return autograd::add(normed, laurel_norm_.forward(laurel_right_.forward(
                                   laurel_left_.forward(normed))));
}

Var Gemma3nLayer::per_layer(const Var& first,
                            const Var& per_layer_input) const {
  const Var gated = autograd::mul(autograd::gelu(input_gate_.forward(first)),
                                  per_layer_input);
  return post_norm_.forward(projection_.forward(gated));
}

void Gemma3nLayer::collect(const std::string& prefix,
                           std::vector<NamedParameter>* out,
                           Prepared prepared) {
  NamedParameter scale;
  scale.name = prefix + ".correct_output_scale";
  scale.value = &correct_output_scale_;
  out->push_back(scale);
  correction_.collect(prefix + ".correction", out, prepared);
  prediction_.collect(prefix + ".prediction", out, prepared);
  router_.collect(prefix + ".router", out, prepared);
  router_norm_.collect(prefix + ".router_norm", out);
  laurel_left_.collect(prefix + ".laurel_left", out, prepared);
  laurel_right_.collect(prefix + ".laurel_right", out, prepared);
  laurel_norm_.collect(prefix + ".laurel_norm", out);
  input_gate_.collect(prefix + ".input_gate", out, prepared);
  projection_.collect(prefix + ".projection", out, prepared);
  post_norm_.collect(prefix + ".post_norm", out);
}

void Gemma3nLayer::freeze() {
  correct_output_scale_ = Var::constant(correct_output_scale_.value());
  correction_.freeze();
  prediction_.freeze();
  router_.freeze();
  router_norm_.freeze();
  laurel_left_.freeze();
  laurel_right_.freeze();
  laurel_norm_.freeze();
  input_gate_.freeze();
  projection_.freeze();
  post_norm_.freeze();
}

Block::Block(const ModelConfig& config, LayerKind kind, bool sparse, Rng* rng,
             WeightStorage storage, int64_t layer)
    : config_(config),
      kind_(kind),
      attention_norm_(config, rng),
      mlp_norm_(config, rng),
      sparse_(sparse) {
  if (config.sandwich_norm) {
    // Генератора нормировка не тратит (разбор у Norm::Norm), поэтому вторая
    // пара не сдвигает поток случайных чисел: модель с сэндвичем и без него
    // получают одни и те же веса у всех прочих слоёв.
    attention_post_norm_ = Norm(config, rng);
    mlp_post_norm_ = Norm(config, rng);
    if (config.cross_separate()) {
      cross_norm_ = Norm(config, rng);
      cross_post_norm_ = Norm(config, rng);
    }
  }
  // Генератор тратится только на тот вид смешивания, который выбран. Это не
  // экономия: веса рисуются подряд, и если бы заводились оба, поток
  // случайных чисел зависел бы от существования неиспользуемого слоя — то
  // есть модель с линейным слоем и модель без него расходились бы в весах
  // FFN, стоящего ПОСЛЕ.
  if (kind_ == LayerKind::kLinearAttention) {
    if (config.linear_kind == LinearKind::kRgLru) {
      rg_lru_ = RgLru(config, rng, storage);
    } else {
      linear_attention_ = LinearAttention(config, rng, storage);
    }
  } else if (config.mla()) {
    latent_attention_ = LatentAttention(config, rng, storage);
  } else {
    attention_ =
        Attention(config, rng, storage, config.layer_shares_kv(layer), layer);
  }
  if (config.cross_separate()) {
    cross_attention_ = CrossAttention(config, rng, storage);
  }
  // Та же причина, что и у смешивания позиций: веса рисуются подряд, и если
  // заводить оба вида FFN, поток случайных чисел зависел бы от существования
  // неиспользуемого слоя.
  if (sparse_) {
    moe_mlp_ = MoeMlp(config, rng, storage);
  }
  if (!sparse_ || config.moe_gemma4) {
    // Ширина и разреженность по слоям — только у Gemma 3n; у остальных списки
    // пусты, и ширина берётся из ffn_hidden, как и раньше.
    mlp_ = Mlp(
        config, rng,
        config.ffn_hidden_layers.empty() ? 0 : config.layer_ffn_hidden(layer),
        storage,
        config.activation_sparsity.empty()
            ? 0.0f
            : config.layer_activation_sparsity(layer));
  }
  if (config.gemma3n()) {
    gemma3n_ = Gemma3nLayer(config, rng);
  }
  if (sparse_ && config.moe_gemma4) {
    mlp_post_norm_1_ = Norm(config, rng);
    moe_pre_norm_ = Norm(config, rng);
    moe_post_norm_ = Norm(config, rng);
  }
  if (config.ple_residual) {
    // Хвост слоя Gemma 4 (Gemma4TextDecoderLayer): вентиль d -> p, проекция
    // p -> d без смещений и нормировка поверх; заводится последним, чтобы не
    // сдвигать веса остальных слоёв.
    ple_gate_ = Linear(config.d_model, config.per_layer_dim, config.init_std,
                       rng, false);
    ple_projection_ = Linear(config.per_layer_dim, config.d_model,
                             config.init_std, rng, false);
    ple_norm_ = Norm(config, rng);
  }
  if (config.layer_scalar) {
    layer_scalar_ =
        Var::leaf(Tensor::full(Shape({1}), 1.0f), true, "layer_scalar");
  }
}

void Block::forward_streams(std::vector<Var>* streams,
                            const Var& per_layer_input, int64_t position_offset,
                            KvCache* cache, int64_t layer, ForwardStats* stats,
                            SharedKvSlots* shared) const {
  LLM_CHECK_MSG(config_.gemma3n() && shared != nullptr,
                "потоки AltUp есть только у модели Gemma 3n");
  // Порядок — хвост Gemma3nTextDecoderLayer.forward (modeling_gemma3n.py).
  const std::vector<Var> predictions = gemma3n_.predict(*streams);
  const Var& active = predictions[0];
  const Var normed = attention_norm_.forward(active);
  const Var laurel = gemma3n_.laurel(normed);

  // Ключи и значения: свои считаются и, если кто-то берёт чужие, отдаются в
  // слот своего вида внимания (последний слой вида до границы и остаётся
  // источником); слой за границей читает слот и своих не считает.
  SharedKv* slot =
      config_.layer_window(layer) != 0 ? &shared->windowed : &shared->full;
  const bool reuse = config_.layer_shares_kv(layer);
  const Var attended = attention_.forward(
      normed, position_offset, cache, layer, stats, nullptr,
      reuse ? slot : nullptr,
      (!reuse && config_.kv_shared_layers > 0) ? slot : nullptr);
  const Var gated =
      autograd::add(active, attention_post_norm_.forward(attended));
  const Var attention_laurel =
      autograd::mul_scalar(autograd::add(gated, laurel), 0.70710678118654752f);

  const Var transformed = mlp_post_norm_.forward(
      feed_forward(mlp_norm_.forward(attention_laurel), stats, nullptr));
  const Var output = autograd::add(attention_laurel, transformed);

  std::vector<Var> corrected = gemma3n_.correct(predictions, output);
  Var first = corrected[0];
  if (config_.altup_correct_scale) {
    first = gemma3n_.scale_output(first);
  }
  // Вклад входа по слою прибавляется ко всем потокам, кроме активного.
  const Var extra = gemma3n_.per_layer(first, per_layer_input);
  for (std::size_t i = 1; i < corrected.size(); ++i) {
    corrected[i] = autograd::add(corrected[i], extra);
  }
  *streams = corrected;
}

// Прямой проход FFN слоя — плотного или разреженного.
Var Block::feed_forward(const Var& input, ForwardStats* stats,
                        RouterTrace* trace, const Var* residual) const {
  if (sparse_ && config_.moe_gemma4) {
    // Gemma4TextDecoderLayer: плотная ветка идёт от нормированного остатка
    // (input), ветка экспертов — от остатка с другой нормировкой, роутер видит
    // сам остаток. Выходы веток нормируются каждый своей нормировкой и
    // складываются; общая нормировка слоя стоит уже снаружи.
    LLM_CHECK_MSG(residual != nullptr,
                  "слою Gemma 4 с экспертами нужен остаток");
    const Var dense = mlp_post_norm_1_.forward(mlp_.forward(input, stats));
    const Var experts = moe_post_norm_.forward(moe_mlp_.forward(
        moe_pre_norm_.forward(*residual), nullptr, trace, residual));
    return autograd::add(dense, experts);
  }
  return sparse_ ? moe_mlp_.forward(input, stats, trace)
                 : mlp_.forward(input, stats);
}

Var Block::mix(const Var& input, int64_t position_offset, KvCache* cache,
               int64_t layer, ForwardStats* stats, const MropePositions* mrope,
               IndexTrace* index_trace, const AttentionReachPtr& reach,
               const CrossMemory* memory, SharedKvSlots* shared) const {
  if (kind_ == LayerKind::kLinearAttention) {
    // Смещение позиции линейному слою не нужно: позицию несёт порядок обхода
    // рекуррентности, а не поворот.
    (void)layer;
    (void)stats;
    const bool rg = config_.linear_kind == LinearKind::kRgLru;
    if (cache == nullptr) {
      // Без кэша проход идёт с начала последовательности. Смещение позиции
      // RG-LRU нужно ради сброса на позиции ноль, дельта-правилу — нет.
      return rg ? rg_lru_.forward(input, position_offset)
                : linear_attention_.forward(input);
    }
    // С кэшем слою достаётся только новый блок позиций, а всё прошлое
    // приходит состоянием: матрицей дельта-правила и окном свёртки. Сдвиг
    // длины кэша здесь не делается — его делает advance, один раз после всех
    // слоёв, ровно как у ключей со значениями.
    LinearState next;
    const Var output = rg ? rg_lru_.forward(input, position_offset,
                                            cache->linear_state(layer), &next)
                          : linear_attention_.forward(
                                input, cache->linear_state(layer), &next);
    cache->store_linear_state(layer, next);
    return output;
  }
  if (config_.mla()) {
    return latent_attention_.forward(input, position_offset, cache, layer,
                                     stats, index_trace);
  }
  // Общий KV у Gemma 4 устроен как у Gemma 3n: слой-источник кладёт ключи и
  // значения в слот своего вида внимания, последующие слои их читают.
  SharedKv* slot = nullptr;
  bool reuse = false;
  if (shared != nullptr) {
    slot = config_.layer_window(layer) != 0 ? &shared->windowed : &shared->full;
    reuse = config_.layer_shares_kv(layer);
  }
  return attention_.forward(
      input, position_offset, cache, layer, stats, mrope,
      reuse ? slot : nullptr,
      (shared != nullptr && !reuse && config_.kv_shared_layers > 0) ? slot
                                                                    : nullptr,
      reach, config_.cross_merged ? memory : nullptr);
}

Var Block::forward(const Var& input, int64_t position_offset, KvCache* cache,
                   int64_t layer, ForwardStats* stats, RouterTrace* trace,
                   const MropePositions* mrope, IndexTrace* index_trace,
                   const AttentionReachPtr& reach, const CrossMemory* memory,
                   const Var* per_layer_input, SharedKvSlots* shared) const {
  LLM_CHECK_MSG(!config_.gemma3n(),
                "слой Gemma 3n работает с потоками AltUp: forward_streams");
  LLM_CHECK_MSG((per_layer_input != nullptr) == config_.ple_residual,
                (config_.ple_residual ? "слою с входом по слою нужен этот вход"
                                      : "вход по слою передан слою без него"));
  LLM_CHECK_MSG(config_.kv_shared_layers == 0 || shared != nullptr,
                "слою с общим KV нужны слоты источников");
  LLM_CHECK_MSG((memory != nullptr) == config_.cross_attention(),
                (config_.cross_attention()
                     ? "декодеру с перекрёстным вниманием нужна память "
                       "энкодера"
                     : "память энкодера передана модели без перекрёстного "
                       "внимания"));
  Var output;
  if (config_.post_norm) {
    // Нормируется уже сумма остатка и подслоя, то есть нормировка стоит на
    // пути остатка.
    const Var attended =
        dropout(mix(input, position_offset, cache, layer, stats, mrope,
                    index_trace, reach, memory, shared),
                config_.dropout);
    const Var after_attention =
        attention_norm_.forward(autograd::add(input, attended));
    const Var transformed =
        dropout(feed_forward(after_attention, stats, trace), config_.dropout);
    output = mlp_norm_.forward(autograd::add(after_attention, transformed));
  } else {
    // Пре-нормировка: путь остатка от выхода к входу — чистое сложение.
    // Дропаут стоит на выходе подслоя, до сложения с остатком. Это
    // общепринятое место: путь остатка остаётся чистым, а зануляется только
    // поправка, которую подслой к нему добавляет.
    //
    // При сэндвиче между подслоем и дропаутом встаёт вторая нормировка.
    // Порядок «подслой, нормировка, дропаут» — наш выбор: у Gemma дропаута нет
    // вовсе, и подсказки взять негде. Довод тот же, что и без сэндвича:
    // зануляется та поправка, которая идёт в остаток, то есть уже
    // нормированная.
    Var attended = mix(attention_norm_.forward(input), position_offset, cache,
                       layer, stats, mrope, index_trace, reach, memory, shared);
    if (config_.sandwich_norm) {
      attended = attention_post_norm_.forward(attended);
    }
    Var after_attention =
        autograd::add(input, dropout(attended, config_.dropout));
    if (config_.cross_separate()) {
      // Подслой между самовниманием и FFN (T5GemmaDecoderLayer): нормировка,
      // перекрёстное внимание, нормировка, остаток.
      Var crossed = cross_attention_.forward(
          cross_norm_.forward(after_attention), *memory, layer);
      crossed = cross_post_norm_.forward(crossed);
      after_attention =
          autograd::add(after_attention, dropout(crossed, config_.dropout));
    }
    Var transformed = feed_forward(mlp_norm_.forward(after_attention), stats,
                                   trace, &after_attention);
    if (config_.sandwich_norm) {
      transformed = mlp_post_norm_.forward(transformed);
    }
    output =
        autograd::add(after_attention, dropout(transformed, config_.dropout));
  }

  if (config_.ple_residual) {
    // Хвост слоя Gemma 4: вклад входа по слою идёт в остаток самого слоя
    // (у Gemma 3n он шёл в побочные потоки AltUp).
    const Var gated = autograd::mul(autograd::gelu(ple_gate_.forward(output)),
                                    *per_layer_input);
    output = autograd::add(output,
                           ple_norm_.forward(ple_projection_.forward(gated)));
  }
  if (config_.layer_scalar) {
    // Буфер layer_scalar умножает выход слоя целиком, после хвоста.
    output = autograd::mul(output, layer_scalar_);
  }

  if (stats != nullptr) {
    // Масштаб остаточного потока на выходе слоя. Рост в разы по глубине
    // означает, что поправка на инициализацию выходных проекций не
    // справляется.
    stats->residual_rms.push_back(ops::root_mean_square(output.value()));
  }
  return output;
}

void Block::enable_lora(const LoraConfig& config, Rng* rng) {
  LLM_CHECK_MSG(!config_.gemma3n(),
                "дообучение адаптерами для слоёв Gemma 3n не описано");
  LLM_CHECK_MSG(!config_.cross_attention(),
                "дообучение адаптерами для перекрёстного внимания не описано");
  // Адаптеры описаны для проекций обычного внимания и плотного FFN; у
  // линейного слоя другие проекции, и натягивать на них те же имена значило
  // бы обещать то, чего не проверяли.
  LLM_CHECK_MSG(kind_ == LayerKind::kAttention,
                "дообучение адаптерами для слоёв линейного внимания не "
                "описано");
  LLM_CHECK_MSG(!config_.mla(),
                "дообучение адаптерами для MLA не описано: LoraConfig "
                "называет проекции обычного внимания");
  attention_.enable_lora(config, rng);
  // Разреженный слой: адаптеры получают только плотные части FFN (общий
  // эксперт и, у Gemma 4, плотная ветка рядом с экспертами). Роутер и
  // маршрутизируемые эксперты остаются замороженными: у каждого эксперта
  // своя тройка матриц, адаптеры на них умножили бы число параметров на число
  // экспертов и потребовали бы отдельной проверки.
  if (sparse_) {
    moe_mlp_.enable_lora(config, rng);
  }
  if (!sparse_ || config_.moe_gemma4) {
    mlp_.enable_lora(config, rng);
  }
}

void Block::merge_lora() {
  LLM_CHECK_MSG(!config_.mla(), "у MLA адаптеров нет, вплавлять нечего");
  attention_.merge_lora();
  if (sparse_) {
    moe_mlp_.merge_lora();
  }
  if (!sparse_ || config_.moe_gemma4) {
    mlp_.merge_lora();
  }
}

void Block::freeze() {
  if (config_.gemma3n()) {
    gemma3n_.freeze();
  }
  attention_norm_.freeze();
  mlp_norm_.freeze();
  if (config_.sandwich_norm) {
    attention_post_norm_.freeze();
    mlp_post_norm_.freeze();
  }
  if (config_.ple_residual) {
    ple_gate_.freeze();
    ple_projection_.freeze();
    ple_norm_.freeze();
  }
  if (config_.layer_scalar) {
    layer_scalar_ = Var::constant(layer_scalar_.value());
  }
  if (config_.cross_separate()) {
    cross_norm_.freeze();
    cross_post_norm_.freeze();
    cross_attention_.freeze();
  }
  if (kind_ == LayerKind::kLinearAttention) {
    if (config_.linear_kind == LinearKind::kRgLru) {
      rg_lru_.freeze();
    } else {
      linear_attention_.freeze();
    }
  } else if (config_.mla()) {
    latent_attention_.freeze();
  } else {
    attention_.freeze();
  }
  if (sparse_) {
    moe_mlp_.freeze();
  }
  if (!sparse_ || config_.moe_gemma4) {
    mlp_.freeze();
  }
  if (sparse_ && config_.moe_gemma4) {
    mlp_post_norm_1_.freeze();
    moe_pre_norm_.freeze();
    moe_post_norm_.freeze();
  }
}

void Block::update_router_bias(const std::vector<float>& assignments,
                               float rate) {
  LLM_CHECK_MSG(sparse_, "сдвиг роутера есть только у разреженного слоя");
  moe_mlp_.update_bias(assignments, rate);
}

void Block::pack_half() {
  LLM_CHECK_MSG(!config_.cross_attention(),
                "упаковка весов для перекрёстного внимания не описана");
  if (kind_ == LayerKind::kLinearAttention) {
    if (config_.linear_kind == LinearKind::kRgLru) {
      rg_lru_.pack_half();
    } else {
      linear_attention_.pack_half();
    }
  } else if (config_.mla()) {
    latent_attention_.pack_half();
  } else {
    attention_.pack_half();
  }
  if (sparse_) {
    moe_mlp_.pack_half();
  }
  if (!sparse_ || config_.moe_gemma4) {
    mlp_.pack_half();
  }
}

int64_t Block::pack_int8() {
  LLM_CHECK_MSG(!config_.cross_attention(),
                "упаковка весов для перекрёстного внимания не описана");
  int64_t bytes = kind_ == LayerKind::kLinearAttention
                      ? (config_.linear_kind == LinearKind::kRgLru
                             ? rg_lru_.pack_int8()
                             : linear_attention_.pack_int8())
                      : (config_.mla() ? latent_attention_.pack_int8()
                                       : attention_.pack_int8());
  bytes += sparse_ ? moe_mlp_.pack_int8() : 0;
  bytes += (!sparse_ || config_.moe_gemma4) ? mlp_.pack_int8() : 0;
  return bytes;
}

int64_t Block::pack_int4() {
  LLM_CHECK_MSG(!config_.cross_attention(),
                "упаковка весов для перекрёстного внимания не описана");
  // Те же матрицы, что у pack_int8 (разбор — там).
  int64_t bytes = kind_ == LayerKind::kLinearAttention
                      ? (config_.linear_kind == LinearKind::kRgLru
                             ? rg_lru_.pack_int4()
                             : linear_attention_.pack_int4())
                      : (config_.mla() ? latent_attention_.pack_int4()
                                       : attention_.pack_int4());
  bytes += sparse_ ? moe_mlp_.pack_int4() : 0;
  bytes += (!sparse_ || config_.moe_gemma4) ? mlp_.pack_int4() : 0;
  return bytes;
}

void Block::collect(const std::string& prefix, std::vector<NamedParameter>* out,
                    Prepared prepared) {
  attention_norm_.collect(prefix + ".attention_norm", out);
  if (config_.sandwich_norm) {
    attention_post_norm_.collect(prefix + ".attention_post_norm", out);
  }
  if (kind_ == LayerKind::kLinearAttention) {
    if (config_.linear_kind == LinearKind::kRgLru) {
      rg_lru_.collect(prefix + ".recurrent", out, prepared);
    } else {
      linear_attention_.collect(prefix + ".linear_attention", out, prepared);
    }
  } else if (config_.mla()) {
    latent_attention_.collect(prefix + ".attention", out, prepared);
  } else {
    attention_.collect(prefix + ".attention", out, prepared);
  }
  if (config_.cross_separate()) {
    cross_norm_.collect(prefix + ".cross_norm", out);
    cross_attention_.collect(prefix + ".cross_attention", out, prepared);
    cross_post_norm_.collect(prefix + ".cross_post_norm", out);
  }
  mlp_norm_.collect(prefix + ".mlp_norm", out);
  if (config_.sandwich_norm) {
    mlp_post_norm_.collect(prefix + ".mlp_post_norm", out);
  }
  if (sparse_) {
    moe_mlp_.collect(prefix + ".moe", out, prepared);
  }
  if (!sparse_ || config_.moe_gemma4) {
    mlp_.collect(prefix + ".mlp", out, prepared);
  }
  if (sparse_ && config_.moe_gemma4) {
    mlp_post_norm_1_.collect(prefix + ".mlp_post_norm_1", out);
    moe_pre_norm_.collect(prefix + ".moe_pre_norm", out);
    moe_post_norm_.collect(prefix + ".moe_post_norm", out);
  }
  if (config_.gemma3n()) {
    gemma3n_.collect(prefix + ".gemma3n", out, prepared);
  }
  if (config_.ple_residual) {
    ple_gate_.collect(prefix + ".per_layer_input_gate", out, prepared);
    ple_projection_.collect(prefix + ".per_layer_projection", out, prepared);
    ple_norm_.collect(prefix + ".post_per_layer_input_norm", out);
  }
  if (config_.layer_scalar) {
    NamedParameter scalar;
    scalar.name = prefix + ".layer_scalar";
    scalar.value = &layer_scalar_;
    out->push_back(scalar);
  }
}

Model::Model(const ModelConfig& config, uint64_t seed, WeightStorage storage)
    : config_(config), storage_(storage) {
  config_.validate();
  Rng rng(seed);

  // В режиме kInt8WithTable float-таблицы нет: она заполняется через слот и
  // живёт только квантованной (token_table_).
  if (storage != WeightStorage::kInt8WithTable) {
    token_embedding_ =
        Var::leaf(normal_tensor(Shape({config.vocab_size, config.d_model}),
                                config.init_std, &rng),
                  true, "token_embedding");
  }

  if (config.position == PositionKind::kLearned) {
    position_embedding_ =
        Var::leaf(normal_tensor(Shape({config.max_seq_len, config.d_model}),
                                config.init_std, &rng),
                  true, "position_embedding");
  }

  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    blocks_.push_back(Block(config, config.layer_kind(layer),
                            config.layer_is_sparse(layer), &rng, storage,
                            layer));
  }

  final_norm_ = Norm(config, &rng);

  if (!config.tie_embeddings) {
    lm_head_ = Linear(config.d_model, config.vocab_size, config.init_std, &rng,
                      false, storage);
  }

  if (config.per_layer_dim > 0) {
    // Вход по слоям (общий у Gemma 3n и Gemma 4) и проекции потоков AltUp;
    // заводятся после слоёв и головы, чтобы прочие веса от них не зависели.
    const int64_t width = config.n_layers * config.per_layer_dim;
    // В режиме kInt8WithTable float-таблицы нет, как и у таблицы эмбеддингов.
    if (storage != WeightStorage::kInt8WithTable) {
      per_layer_table_ =
          Var::leaf(normal_tensor(Shape({config.per_layer_vocab, width}),
                                  config.init_std, &rng),
                    true, "per_layer_table");
    }
    per_layer_projection_ =
        Linear(config.d_model, width, config.init_std, &rng, false);
    per_layer_norm_ =
        Var::leaf(Tensor::full(Shape({config.per_layer_dim}), 1.0f), true,
                  "per_layer_norm");
  }
  if (config.gemma3n()) {
    for (int64_t i = 1; i < config.altup_inputs; ++i) {
      altup_in_.push_back(
          Linear(config.d_model, config.d_model, config.init_std, &rng));
    }
    for (int64_t i = 1; i < config.altup_inputs; ++i) {
      altup_out_.push_back(
          Linear(config.d_model, config.d_model, config.init_std, &rng));
    }
  }

  // Модули MTP заводятся ПОСЛЕ всего остального: случайные числа тратятся в
  // конце, и модель без них получает те же веса, что и всегда. Блок модуля —
  // обычное внимание с FFN по правилу слоёв, номер слоя продолжает счёт
  // основных (у DeepSeek-V3 модуль идёт слоем с номером n_layers).
  for (int64_t depth = 0; depth < config.mtp_depth; ++depth) {
    MtpModule module;
    module.embed_norm = Norm(config, &rng);
    module.hidden_norm = Norm(config, &rng);
    module.from_embedding = Linear(config.d_model, config.d_model,
                                   config.init_std, &rng, false, storage);
    module.from_hidden = Linear(config.d_model, config.d_model, config.init_std,
                                &rng, false, storage);
    module.block =
        Block(config, LayerKind::kAttention,
              config.layer_is_sparse(config.n_layers + depth), &rng, storage);
    module.out_norm = Norm(config, &rng);
    mtp_.push_back(module);
  }

  // Строка eoi — последней: случайные числа тратятся после всего, и модель без
  // неё получает прежние веса. Начало — как у таблицы эмбеддингов, но уже
  // масштабированной не будет: вектор подставляется как есть.
  if (config.eoi_token >= 0) {
    eoi_embedding_ =
        Var::leaf(normal_tensor(Shape({config.d_model}), config.init_std, &rng),
                  true, "eoi_embedding");
  }
}

Var Model::embed(const std::vector<int32_t>& ids, int64_t batch,
                 int64_t seq) const {
  const Var rows = embed_rows(ids, batch, seq);
  if (config_.eoi_token < 0) {
    return rows;
  }
  // T5Gemma2TextScaledWordEmbedding: строки токена eoi заменяются обучаемым
  // вектором уже ПОСЛЕ масштаба sqrt(d_model), то есть без него.
  Tensor keep = Tensor::full(Shape({batch, seq, 1}), 1.0f);
  Tensor pick = Tensor::zeros(Shape({batch, seq, 1}));
  bool any = false;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] == config_.eoi_token) {
      keep.data()[i] = 0.0f;
      pick.data()[i] = 1.0f;
      any = true;
    }
  }
  if (!any) {
    return rows;
  }
  return autograd::add(
      autograd::mul(rows, Var::constant(std::move(keep))),
      autograd::mul(Var::constant(std::move(pick)), eoi_embedding_));
}

Var Model::embed_rows(const std::vector<int32_t>& ids, int64_t batch,
                      int64_t seq) const {
  // Множитель входа (Gemma): единица для остальных, и тогда умножения нет
  // вовсе, чтобы прежние модели считали ровно то же, что считали.
  const float multiplier = config_.embedding_multiplier();
  if (!table_quantized()) {
    const Var looked_up =
        autograd::reshape(autograd::embedding(token_embedding_, ids),
                          Shape({batch, seq, config_.d_model}));
    return config_.scale_embeddings
               ? autograd::mul_scalar(looked_up, multiplier)
               : looked_up;
  }
  LLM_CHECK_MSG(!autograd::grad_enabled(),
                "у модели нет float-таблицы эмбеддингов (режим "
                "kInt8WithTable), градиент до неё считать не к чему: модель "
                "работает только внутри NoGradGuard");
  LLM_CHECK_MSG(!token_table_.values.empty(),
                "таблица эмбеддингов не загружена: модель нужно заполнить "
                "через weight_slots() и вызвать finish_loading()");
  const int64_t d = config_.d_model;
  const int64_t blocks = quant_blocks(d);
  Tensor out = Tensor::uninitialized(Shape({batch, seq, d}));
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const int64_t id = ids[i];
    LLM_CHECK_MSG(id >= 0 && id < config_.vocab_size,
                  "токен " << id << " вне словаря из " << config_.vocab_size);
    // Строка восстанавливается, а не копируется: одно умножение на значение.
    // Строка таблицы — столбец хранилища, и лежит она подряд по глубине.
    dequantize_row_int8(token_table_.values.data() + id * d,
                        token_table_.scales.data() + id * blocks, d,
                        out.data() + static_cast<int64_t>(i) * d);
  }
  if (config_.scale_embeddings) {
    float* values = out.data();
    for (int64_t i = 0; i < out.numel(); ++i) {
      values[i] *= multiplier;
    }
  }
  return Var::constant(std::move(out));
}

Var Model::forward(const std::vector<int32_t>& ids, int64_t batch, int64_t seq,
                   int64_t position_offset, KvCache* cache, ForwardStats* stats,
                   RouterTrace* trace, const MropePositions* mrope,
                   const CrossMemory* memory) const {
  return output_logits(hidden_states(ids, batch, seq, position_offset, cache,
                                     stats, trace, mrope, nullptr, nullptr,
                                     memory));
}

Var Model::forward_with_images(const std::vector<int32_t>& ids, int64_t batch,
                               int64_t seq, const ImageFeatures& images,
                               int64_t position_offset, KvCache* cache,
                               const MropePositions* mrope) const {
  return output_logits(hidden_states(ids, batch, seq, position_offset, cache,
                                     nullptr, nullptr, mrope, nullptr,
                                     &images));
}

Var Model::hidden_states(const std::vector<int32_t>& ids, int64_t batch,
                         int64_t seq, int64_t position_offset, KvCache* cache,
                         ForwardStats* stats, RouterTrace* trace,
                         const MropePositions* mrope, IndexTrace* index_trace,
                         const ImageFeatures* images,
                         const CrossMemory* memory) const {
  LLM_CHECK_MSG(static_cast<int64_t>(ids.size()) == batch * seq,
                "передано " << ids.size() << " токенов при батче " << batch
                            << " и длине " << seq);
  LLM_CHECK_MSG(position_offset + seq <= config_.max_seq_len,
                "позиции до " << position_offset + seq
                              << " выходят за контекст "
                              << config_.max_seq_len);

  if (config_.gemma3n()) {
    return hidden_states_gemma3n(ids, batch, seq, position_offset, cache, stats,
                                 images);
  }

  // Эмбеддинги отдают (batch * seq, d_model) — форму с батчем восстанавливаем
  // сами, чтобы слой эмбеддингов не знал про батчи.
  Var hidden = embed(ids, batch, seq);
  AttentionReachPtr reach;
  AttentionReachPtr local_reach;  // слои с окном при двунаправленном внимании
  if (config_.bidirectional_attention) {
    LLM_CHECK_MSG(position_offset == 0 && cache == nullptr,
                  "двунаправленное внимание считает вход целиком с нулевой "
                  "позиции: ни кэша, ни смещения");
    // Изображения энкодера T5Gemma 2 только подменяют строки входа; видимость
    // и так двунаправленная, поэтому блоки изображения и префикс (они
    // переписали бы таблицу видимости) здесь не нужны и не допускаются.
    LLM_CHECK_MSG(images == nullptr || (!images->bidirectional_blocks &&
                                        images->prefix_lengths.empty()),
                  "у двунаправленного энкодера блоки изображения и префикс "
                  "лишние: видимость и так полная");
    // Полные слои видят весь вход; слои с окном — не дальше radius вперёд
    // (окно r + 1 позади и верхняя граница q + r дают [q - r, q + r]).
    std::shared_ptr<ops::AttentionReach> full =
        std::make_shared<ops::AttentionReach>();
    full->batches = batch;
    full->last.assign(static_cast<std::size_t>(batch * seq),
                      static_cast<int32_t>(seq - 1));
    reach = full;
    if (config_.sliding_window > 0) {
      std::shared_ptr<ops::AttentionReach> local =
          std::make_shared<ops::AttentionReach>();
      local->batches = batch;
      local->last.resize(static_cast<std::size_t>(batch * seq));
      const int64_t radius = config_.sliding_window - 1 +
                             (config_.bidirectional_extra_right ? 1 : 0);
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t q = 0; q < seq; ++q) {
          local->last[static_cast<std::size_t>(b * seq + q)] =
              static_cast<int32_t>(std::min(seq - 1, q + radius));
        }
      }
      local_reach = local;
    }
  }
  if (images != nullptr) {
    const int64_t rows = batch * seq;
    const int64_t m = static_cast<int64_t>(images->positions.size());
    LLM_CHECK_MSG(images->features.shape().rank() == 2 &&
                      images->features.shape().dim(0) == m &&
                      images->features.shape().dim(1) == config_.d_model,
                  "векторов изображения " << images->features.shape()
                                          << ", ждали (" << m << ", "
                                          << config_.d_model << ")");
    std::vector<char> replaced(static_cast<std::size_t>(rows), 0);
    for (int64_t i = 0; i < m; ++i) {
      const int64_t at = images->positions[static_cast<std::size_t>(i)];
      LLM_CHECK_MSG(at >= 0 && at < rows, "позиция изображения "
                                              << at << " вне входа из " << rows
                                              << " строк");
      LLM_CHECK_MSG(!replaced[static_cast<std::size_t>(at)],
                    "позиция изображения " << at << " повторена");
      replaced[static_cast<std::size_t>(at)] = 1;
    }
    if (!images->prefix_lengths.empty()) {
      LLM_CHECK_MSG(!images->bidirectional_blocks,
                    "блоки изображения Gemma 3 и префикс PaliGemma вместе "
                    "включать нельзя");
      LLM_CHECK_MSG(
          static_cast<int64_t>(images->prefix_lengths.size()) == batch,
          "длин префикса " << images->prefix_lengths.size() << " при батче "
                           << batch);
      LLM_CHECK_MSG(
          position_offset == 0 && (cache == nullptr || cache->length() == 0),
          "двунаправленный префикс считается только на входе с нуля "
          "(смещение 0, кэш пуст): весь префикс обязан лежать в одном "
          "вызове");
      std::shared_ptr<ops::AttentionReach> made =
          std::make_shared<ops::AttentionReach>();
      made->batches = batch;
      made->last.assign(static_cast<std::size_t>(rows), 0);
      for (int64_t b = 0; b < batch; ++b) {
        const int64_t prefix =
            images->prefix_lengths[static_cast<std::size_t>(b)];
        LLM_CHECK_MSG(prefix >= 0 && prefix <= seq,
                      "длина префикса " << prefix << " вне 0.." << seq);
        for (int64_t s = 0; s < seq; ++s) {
          // Внутри префикса — до его конца; в суффиксе — до себя.
          made->last[static_cast<std::size_t>(b * seq + s)] =
              static_cast<int32_t>(s < prefix ? prefix - 1 : s);
        }
      }
      reach = made;
    }
    LLM_CHECK_MSG(
        !(images->bidirectional_blocks &&
          (config_.ple_residual || config_.layer_scalar) &&
          !config_.vision_blocks_windowed),
        "у Gemma 4 блоки изображения двунаправленны только при "
        "use_bidirectional_attention = \"vision\" (на слоях с окном): "
        "включённые иначе они описали бы другую модель");
    if (images->bidirectional_blocks) {
      LLM_CHECK_MSG(
          position_offset == 0 && (cache == nullptr || cache->length() == 0),
          "двунаправленные блоки изображения считаются только на "
          "входе с нуля (смещение 0, кэш пуст): блок обязан целиком "
          "лежать в одном вызове");
      std::shared_ptr<ops::AttentionReach> made =
          std::make_shared<ops::AttentionReach>();
      made->batches = batch;
      made->last.assign(static_cast<std::size_t>(rows), 0);
      for (int64_t b = 0; b < batch; ++b) {
        int64_t s = 0;
        while (s < seq) {
          const int64_t row = b * seq + s;
          if (!replaced[static_cast<std::size_t>(row)]) {
            made->last[static_cast<std::size_t>(row)] = static_cast<int32_t>(s);
            ++s;
            continue;
          }
          // Цепочка подряд идущих позиций изображения: все её токены видят
          // ключи до конца цепочки.
          int64_t end = s;
          while (end + 1 < seq &&
                 replaced[static_cast<std::size_t>(b * seq + end + 1)]) {
            ++end;
          }
          for (int64_t k = s; k <= end; ++k) {
            made->last[static_cast<std::size_t>(b * seq + k)] =
                static_cast<int32_t>(end);
          }
          s = end + 1;
        }
      }
      reach = made;
    }
    std::vector<int32_t> kept;
    for (int64_t i = 0; i < rows; ++i) {
      if (!replaced[static_cast<std::size_t>(i)]) {
        kept.push_back(static_cast<int32_t>(i));
      }
    }
    LLM_CHECK_MSG(
        static_cast<int64_t>(images->deepstack.size()) <= config_.n_layers,
        "уровней DeepStack " << images->deepstack.size()
                             << " больше слоёв модели " << config_.n_layers);
    for (std::size_t i = 0; i < images->deepstack.size(); ++i) {
      LLM_CHECK_MSG(images->deepstack[i].shape() == images->features.shape(),
                    "уровень DeepStack " << i << " формы "
                                         << images->deepstack[i].shape()
                                         << ", а векторов изображения "
                                         << images->features.shape());
    }
    const Var flat = autograd::reshape(hidden, Shape({rows, config_.d_model}));
    hidden = autograd::reshape(
        autograd::combine_rows(
            {autograd::take_rows(flat, kept), images->features},
            {kept, images->positions}, rows),
        Shape({batch, seq, config_.d_model}));
  }

  if (config_.position == PositionKind::kLearned) {
    // Обучаемая позиция прибавляется к эмбеддингу токена один раз, на входе.
    // В отличие от RoPE она одна на все слои и на весь вектор, а не действует
    // на запросы и ключи отдельно в каждом слое.
    std::vector<int32_t> positions;
    positions.reserve(static_cast<std::size_t>(seq));
    for (int64_t step = 0; step < seq; ++step) {
      positions.push_back(static_cast<int32_t>(position_offset + step));
    }
    const Var encoded =
        autograd::reshape(autograd::embedding(position_embedding_, positions),
                          Shape({1, seq, config_.d_model}));
    // Растяжение по батчу: позиция одна и та же для всех примеров.
    hidden = autograd::add(hidden, encoded);
  }

  // Вход по слою Gemma 4 считается из эмбеддинга после подстановки строк
  // изображения; слоты общего KV — на весь проход.
  Var per_layer;
  Var per_layer_slice;
  if (config_.ple_residual) {
    // Строка таблицы по слоям на месте подставленного признака — строка
    // токена заполнителя pad (id 0, умолчание класса): Gemma4Model.forward
    // заменяет id мультимодальных токенов на pad_token_id до таблицы. Проекция
    // эмбеддинга, напротив, берёт уже подставленные строки.
    std::vector<int32_t> table_ids = ids;
    if (images != nullptr) {
      for (std::size_t i = 0; i < images->positions.size(); ++i) {
        table_ids[static_cast<std::size_t>(images->positions[i])] = 0;
      }
    }
    per_layer = per_layer_inputs(table_ids, hidden, batch, seq);
  }
  SharedKvSlots shared_kv;
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    if (config_.ple_residual) {
      per_layer_slice = autograd::reshape(
          autograd::slice(per_layer, 2, static_cast<int64_t>(layer), 1),
          Shape({batch, seq, config_.per_layer_dim}));
    }
    const bool windowed_layer =
        config_.layer_window(static_cast<int64_t>(layer)) != 0;
    hidden = blocks_[layer].forward(
        hidden, position_offset, cache, static_cast<int64_t>(layer), stats,
        trace, mrope, index_trace,
        config_.bidirectional_attention && windowed_layer
            ? local_reach
            : (config_.vision_blocks_windowed && !windowed_layer ? nullptr
                                                                 : reach),
        memory, config_.ple_residual ? &per_layer_slice : nullptr, &shared_kv);
    // DeepStack: после первых слоёв к строкам изображения прибавляются
    // признаки промежуточных слоёв башни.
    if (images != nullptr && layer < images->deepstack.size()) {
      const int64_t rows = batch * seq;
      const Var spread =
          autograd::reshape(autograd::combine_rows({images->deepstack[layer]},
                                                   {images->positions}, rows),
                            Shape({batch, seq, config_.d_model}));
      hidden = autograd::add(hidden, spread);
    }
  }
  // Длина кэша сдвигается один раз, после всех слоёв: они дописывают один и
  // тот же блок позиций, и сдвиг внутри цикла сбил бы отсчёт для следующего
  // слоя.
  if (cache != nullptr) {
    cache->advance(seq);
  }
  return final_norm_.forward(hidden);
}

Var Model::per_layer_inputs(const std::vector<int32_t>& ids,
                            const Var& embedded, int64_t batch,
                            int64_t seq) const {
  const int64_t d = config_.d_model;
  const int64_t layers = config_.n_layers;
  const int64_t width = config_.per_layer_dim;
  // Входы по слоям (get_per_layer_inputs, project_per_layer_inputs): токен вне
  // словаря таблицы берёт строку нуль; таблица умножается на корень из ширины
  // входа, проекция эмбеддинга — на d^-0.5 и нормируется по ширине входа.
  std::vector<int32_t> table_ids = ids;
  for (std::size_t i = 0; i < table_ids.size(); ++i) {
    if (table_ids[i] < 0 || table_ids[i] >= config_.per_layer_vocab) {
      table_ids[i] = 0;
    }
  }
  Var rows;
  if (table_quantized()) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "у модели нет float-таблицы входов по слоям (режим "
                  "kInt8WithTable), градиент до неё считать не к чему");
    LLM_CHECK_MSG(!per_layer_table_q_.values.empty(),
                  "таблица входов по слоям не загружена: модель нужно "
                  "заполнить через weight_slots() и вызвать "
                  "finish_loading()");
    const int64_t depth = layers * width;
    const int64_t blocks = quant_blocks(depth);
    Tensor out = Tensor::uninitialized(
        Shape({static_cast<int64_t>(table_ids.size()), depth}));
    for (std::size_t i = 0; i < table_ids.size(); ++i) {
      const int64_t id = table_ids[i];
      dequantize_row_int8(per_layer_table_q_.values.data() + id * depth,
                          per_layer_table_q_.scales.data() + id * blocks, depth,
                          out.data() + static_cast<int64_t>(i) * depth);
    }
    rows = Var::constant(std::move(out));
  } else {
    rows = autograd::embedding(per_layer_table_, table_ids);
  }
  const Var from_table = autograd::reshape(
      autograd::mul_scalar(rows, std::sqrt(static_cast<float>(width))),
      Shape({batch, seq, layers, width}));
  const Var projected = autograd::rms_norm(
      autograd::reshape(
          autograd::mul_scalar(per_layer_projection_.forward(embedded),
                               1.0f / std::sqrt(static_cast<float>(d))),
          Shape({batch, seq, layers, width})),
      per_layer_norm_, config_.norm_eps, false);
  const Var per_layer = autograd::mul_scalar(
      autograd::add(projected, from_table), 0.70710678118654752f);
  return per_layer;
}

Var Model::hidden_states_gemma3n(const std::vector<int32_t>& ids, int64_t batch,
                                 int64_t seq, int64_t position_offset,
                                 KvCache* cache, ForwardStats* stats,
                                 const ImageFeatures* images) const {
  const int64_t d = config_.d_model;
  const int64_t layers = config_.n_layers;
  const int64_t width = config_.per_layer_dim;
  Var embedded = embed(ids, batch, seq);

  // Мягкие токены башен (modeling_gemma3n.py, Gemma3nModel.forward): строки
  // эмбеддинга на местах заглушек заменяются признаками изображения или звука
  // (masked_scatter), и это происходит ДО входов по слоям и потоков AltUp —
  // проекция входа по слоям берёт уже подставленные строки. Строки токенов
  // словарей модальностей (в том числе eoi, id 262144) вызывающий кладёт сюда
  // же, посчитав их жёстким путём проектора. Видимость остаётся причинной: у
  // Gemma 3n двунаправленных блоков изображения нет. Входы по слоям на этих
  // позициях берут строку нуль, как и у них (id вне словаря таблицы).
  if (images != nullptr) {
    LLM_CHECK_MSG(!images->bidirectional_blocks &&
                      images->prefix_lengths.empty() &&
                      images->deepstack.empty(),
                  "у Gemma 3n видимость токенов башен причинная: блоки, "
                  "префикс и DeepStack не применяются");
    const int64_t rows = batch * seq;
    const int64_t m = static_cast<int64_t>(images->positions.size());
    LLM_CHECK_MSG(images->features.shape().rank() == 2 &&
                      images->features.shape().dim(0) == m &&
                      images->features.shape().dim(1) == d,
                  "векторов башни " << images->features.shape() << ", ждали ("
                                    << m << ", " << d << ")");
    std::vector<char> replaced(static_cast<std::size_t>(rows), 0);
    for (int64_t i = 0; i < m; ++i) {
      const int64_t at = images->positions[static_cast<std::size_t>(i)];
      LLM_CHECK_MSG(at >= 0 && at < rows, "позиция токена башни "
                                              << at << " вне входа из " << rows
                                              << " строк");
      LLM_CHECK_MSG(!replaced[static_cast<std::size_t>(at)],
                    "позиция токена башни " << at << " повторена");
      replaced[static_cast<std::size_t>(at)] = 1;
    }
    std::vector<int32_t> kept;
    for (int64_t i = 0; i < rows; ++i)
      if (!replaced[static_cast<std::size_t>(i)])
        kept.push_back(static_cast<int32_t>(i));
    const Var flat = autograd::reshape(embedded, Shape({rows, d}));
    embedded = autograd::reshape(
        autograd::combine_rows(
            {autograd::take_rows(flat, kept), images->features},
            {kept, images->positions}, rows),
        Shape({batch, seq, d}));
  }

  const Var per_layer = per_layer_inputs(ids, embedded, batch, seq);

  // Потоки AltUp: нулевой — эмбеддинг, остальные — его проекции, приведённые к
  // той же среднеквадратичной величине.
  const std::vector<int> last = {2};
  const auto magnitude = [&last](const Var& x) {
    return autograd::sqrt(autograd::mean(autograd::mul(x, x), last, true));
  };
  const auto rescaled = [&](const Var& projection, const Var& target) {
    const Var actual = autograd::sqrt(autograd::clamp_min(
        autograd::mean(autograd::mul(projection, projection), last, true),
        1e-5f));
    return autograd::div(autograd::mul(projection, target), actual);
  };
  std::vector<Var> streams;
  streams.push_back(embedded);
  const Var target = magnitude(embedded);
  for (std::size_t i = 0; i < altup_in_.size(); ++i) {
    streams.push_back(rescaled(altup_in_[i].forward(embedded), target));
  }

  SharedKvSlots shared;
  for (int64_t layer = 0; layer < layers; ++layer) {
    const Var layer_input = autograd::reshape(
        autograd::slice(per_layer, 2, layer, 1), Shape({batch, seq, width}));
    blocks_[static_cast<std::size_t>(layer)].forward_streams(
        &streams, layer_input, position_offset, cache, layer, stats, &shared);
  }
  if (cache != nullptr) {
    cache->advance(seq);
  }

  // Потоки обратно в один: проекции на выходе, та же величина, среднее.
  const Var out_target = magnitude(streams[0]);
  Var total = streams[0];
  for (std::size_t i = 0; i < altup_out_.size(); ++i) {
    total = autograd::add(
        total, rescaled(altup_out_[i].forward(streams[i + 1]), out_target));
  }
  const Var mean = autograd::mul_scalar(
      total, 1.0f / static_cast<float>(config_.altup_inputs));
  return final_norm_.forward(mean);
}

Var Model::output_logits(const Var& hidden) const {
  const Var logits = project_logits(hidden);
  if (config_.final_logit_softcap > 0.0f) {
    // Предел выходных логитов стоит ПОСЛЕ проекции и до всего остального: и
    // потеря, и z-loss, и сэмплирование видят уже ограниченные логиты
    // (modeling_gemma2.py:520-523 — там он тоже сразу за lm_head и до
    // loss_function). Масштаба у выходных логитов нет, поэтому единица.
    return autograd::softcap(logits, 1.0f, config_.final_logit_softcap);
  }
  return logits;
}

Var Model::mtp_hidden(int64_t depth, const Var& previous,
                      const std::vector<int32_t>& ids, int64_t batch,
                      int64_t seq, int64_t position_offset, KvCache* cache,
                      IndexTrace* index_trace) const {
  LLM_CHECK_MSG(depth >= 1 && depth <= static_cast<int64_t>(mtp_.size()),
                "модуль MTP " << depth << " вне 1.." << mtp_.size());
  LLM_CHECK_MSG(static_cast<int64_t>(ids.size()) == batch * seq,
                "передано " << ids.size() << " токенов при батче " << batch
                            << " и длине " << seq);
  LLM_CHECK_MSG(previous.shape() == Shape({batch, seq, config_.d_model}),
                "предыдущее состояние формы "
                    << previous.shape() << ", а " << "ждали (" << batch << ", "
                    << seq << ", " << config_.d_model << ")");
  const MtpModule& module = mtp_[static_cast<std::size_t>(depth - 1)];
  // Эмбеддинг токена и предыдущее состояние нормируются каждый своей
  // нормировкой, проецируются и складываются. Это та же матрица d x 2d на
  // склейке, только без самой склейки.
  const Var from_token = module.from_embedding.forward(
      module.embed_norm.forward(embed(ids, batch, seq)));
  const Var from_state =
      module.from_hidden.forward(module.hidden_norm.forward(previous));
  // Блок продолжает нумерацию слоёв: от номера зависят окно и основание
  // поворота, а не только имена параметров.
  const Var mixed = module.block.forward(
      autograd::add(from_token, from_state), position_offset, cache,
      config_.n_layers + depth - 1, nullptr, nullptr, nullptr, index_trace);
  return module.out_norm.forward(mixed);
}

Var Model::project_logits(const Var& hidden) const {
  if (config_.tie_embeddings && table_quantized()) {
    // Квантованная таблица — она же выходная проекция: строка таблицы это
    // столбец выходного веса, и хранилище одно. Float-таблицы нет, поэтому
    // порог здесь тот же, что у слоя без float-веса (kInt8OnlyMaxRows): при
    // большем числе строк веса восстанавливаются кусками.
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "у модели нет float-таблицы эмбеддингов: градиент через "
                  "выходную проекцию считать не к чему");
    LLM_CHECK_MSG(hidden.shape().rank() >= 2 && hidden.shape().rank() <= 3,
                  "ранг входа выходной проекции должен быть 2 или 3");
    const int64_t rows = hidden.value().numel() / config_.d_model;
    return Var::constant(
        rows <= kInt8OnlyMaxRows
            ? ops::matmul_int8(hidden.value(), token_table_.matrix())
            : ops::matmul_dequantized(hidden.value(), token_table_.matrix()));
  }
  if (config_.tie_embeddings) {
    // Квантованный путь — при малом числе строк, как у Linear::forward.
    if (!int4_embedding_.values.empty() && !autograd::grad_enabled() &&
        hidden.shape().rank() >= 2 && hidden.shape().rank() <= 3) {
      const int64_t rows = hidden.value().numel() / config_.d_model;
      if (rows <= kInt4MaxRows) {
        return Var::constant(
            ops::matmul_int4(hidden.value(), int4_embedding_.matrix()));
      }
    }
    if (!int8_embedding_.values.empty() && !autograd::grad_enabled() &&
        hidden.shape().rank() >= 2 && hidden.shape().rank() <= 3) {
      const int64_t rows = hidden.value().numel() / config_.d_model;
      if (rows <= kInt8MaxRows) {
        return Var::constant(
            ops::matmul_int8(hidden.value(), int8_embedding_.matrix()));
      }
    }
    if (!half_embedding_transposed_.empty() && !autograd::grad_enabled()) {
      ops::HalfMatrix matrix;
      matrix.values = half_embedding_transposed_.data();
      matrix.rows = config_.d_model;
      matrix.columns = config_.vocab_size;
      return Var::constant(ops::matmul_half(hidden.value(), matrix));
    }
    if (embedding_transposed_.value().defined() && !autograd::grad_enabled()) {
      // Та же величина, но таблица уже переложена: умножение идёт без
      // упаковки с перестановкой, которая иначе повторялась бы на каждый
      // токен. Порядок накопления по глубине тот же, результат совпадает
      // побитово.
      return autograd::matmul(hidden, embedding_transposed_);
    }
    // Та же матрица, что и на входе, только транспонированная. Строка таблицы
    // задаёт и representation токена на входе, и направление, близость к
    // которому даёт высокий логит на выходе.
    return autograd::matmul(hidden,
                            autograd::transpose(token_embedding_, 0, 1));
  }
  return lm_head_.forward(hidden);
}

Var Model::forward_last(const std::vector<int32_t>& ids, int64_t batch,
                        int64_t seq, int64_t position_offset, KvCache* cache,
                        const MropePositions* mrope) const {
  const Var logits =
      forward(ids, batch, seq, position_offset, cache, nullptr, nullptr, mrope);
  // Генерации нужна только последняя позиция. Остальные логиты посчитаны зря
  // лишь при обработке затравки; на шаге генерации позиция и так одна.
  const Var last = autograd::slice(logits, 1, seq - 1, 1);
  return autograd::reshape(last, Shape({batch, config_.vocab_size}));
}

Var Model::loss(const std::vector<int32_t>& ids, int64_t batch, int64_t seq,
                ForwardStats* stats) const {
  LLM_CHECK_MSG(seq >= 2,
                "для предсказания следующего токена нужно хотя бы два");

  // След роутеров нужен штрафу балансировки, а при диагностике — ещё и
  // отчёту: по его величине видно, пользуется ли модель всеми экспертами.
  // Вне этих двух случаев он не собирается: это тензор (токенов, экспертов) на
  // каждый разреженный слой, и держать его в ленте даром незачем.
  RouterTrace trace;
  // Правило сдвига роутера тоже берёт числа назначений из следа, но только на
  // обучающем проходе: проверка и вывод сдвиг двигать не вправе.
  const bool track_loads = config_.moe_sigmoid_router &&
                           config_.moe_bias_rate > 0.0f &&
                           autograd::grad_enabled();
  const bool want_trace =
      config_.moe_experts != 0 &&
      (config_.moe_balance_coef > 0.0f || stats != nullptr || track_loads);
  // Потеря индексатора DSA: собирается вместе с основной, если задан её вес.
  IndexTrace index_trace;
  const bool want_index = config_.dsa() && config_.dsa_loss_coef > 0.0f &&
                          (autograd::grad_enabled() || stats != nullptr);
  const Var hidden = hidden_states(ids, batch, seq, 0, nullptr, stats,
                                   want_trace ? &trace : nullptr, nullptr,
                                   want_index ? &index_trace : nullptr);
  const Var logits = output_logits(hidden);
  // Последняя позиция отбрасывается: следующего токена для неё в окне нет.
  const Var predictions = autograd::slice(logits, 1, 0, seq - 1);
  const Var flat = autograd::reshape(
      predictions, Shape({batch * (seq - 1), config_.vocab_size}));

  std::vector<int32_t> targets;
  targets.reserve(static_cast<std::size_t>(batch * (seq - 1)));
  for (int64_t item = 0; item < batch; ++item) {
    for (int64_t position = 1; position < seq; ++position) {
      targets.push_back(ids[static_cast<std::size_t>(item * seq + position)]);
    }
  }
  if (stats != nullptr) {
    const ops::PredictionStats prediction =
        ops::prediction_stats(flat.value(), targets);
    stats->top1_accuracy = prediction.top1_accuracy;
    stats->prediction_entropy = prediction.entropy;
    stats->log_z = prediction.log_z;

    // Разбивка потерь по четвертям окна. Строки идут в порядке
    // (элемент батча, позиция), поэтому позиция строки — это остаток от
    // деления на длину окна без последней позиции.
    const std::vector<float> rows = ops::per_row_loss(flat.value(), targets);
    const int64_t window = seq - 1;
    std::vector<double> sums(4, 0.0);
    std::vector<int64_t> counts(4, 0);
    for (std::size_t row = 0; row < rows.size(); ++row) {
      const int64_t position = static_cast<int64_t>(row) % window;
      int64_t quarter = position * 4 / window;
      quarter = quarter > 3 ? 3 : quarter;
      sums[static_cast<std::size_t>(quarter)] += rows[row];
      counts[static_cast<std::size_t>(quarter)] += 1;
    }
    stats->loss_by_quarter.clear();
    for (std::size_t i = 0; i < 4; ++i) {
      stats->loss_by_quarter.push_back(
          counts[i] == 0
              ? 0.0f
              : static_cast<float>(sums[i] / static_cast<double>(counts[i])));
    }
  }
  const Var cross_entropy = autograd::cross_entropy(flat, targets);
  if (stats != nullptr) {
    stats->cross_entropy = *cross_entropy.value().data();
  }

  Var total = cross_entropy;
  if (config_.z_loss_coef > 0.0f) {
    // Оптимизируется сумма, а отчитываемся по чистой перекрёстной энтропии:
    // сравнивать прогоны надо по одной и той же величине.
    total = autograd::add(total, autograd::mul_scalar(autograd::z_loss(flat),
                                                      config_.z_loss_coef));
  }

  // Модули MTP: потеря глубины k — перекрёстная энтропия предсказания токена
  // i + k + 1 по состоянию позиции i, где в модуль подмешан настоящий токен
  // i + k. В окне из seq токенов основная модель берёт позиции 0..seq-2, а
  // глубина k — только 0..seq-2-k: цель i + k + 1 обязана лежать в окне. Длина
  // каждой следующей глубины на один короче, и предыдущее состояние
  // обрезается до неё.
  if (!mtp_.empty()) {
    LLM_CHECK_MSG(seq >= config_.mtp_depth + 2,
                  "окно " << seq << " короче глубины MTP " << config_.mtp_depth
                          << " + 2: у самого дальнего модуля не осталось бы "
                             "ни одной цели");
    Var previous = hidden;
    Var mtp_total;
    for (int64_t depth = 1; depth <= config_.mtp_depth; ++depth) {
      const int64_t length = seq - 1 - depth;
      std::vector<int32_t> shifted;
      std::vector<int32_t> aims;
      shifted.reserve(static_cast<std::size_t>(batch * length));
      aims.reserve(static_cast<std::size_t>(batch * length));
      for (int64_t item = 0; item < batch; ++item) {
        for (int64_t position = 0; position < length; ++position) {
          shifted.push_back(
              ids[static_cast<std::size_t>(item * seq + position + depth)]);
          aims.push_back(
              ids[static_cast<std::size_t>(item * seq + position + depth + 1)]);
        }
      }
      const Var cut = autograd::slice(previous, 1, 0, length);
      previous = mtp_hidden(depth, cut, shifted, batch, length, 0, nullptr,
                            want_index ? &index_trace : nullptr);
      const Var depth_logits = output_logits(previous);
      const Var depth_loss = autograd::cross_entropy(
          autograd::reshape(depth_logits,
                            Shape({batch * length, config_.vocab_size})),
          aims);
      mtp_total =
          depth == 1 ? depth_loss : autograd::add(mtp_total, depth_loss);
    }
    const float mean_scale = 1.0f / static_cast<float>(config_.mtp_depth);
    if (stats != nullptr) {
      stats->mtp_cross_entropy = *mtp_total.value().data() * mean_scale;
    }
    total = autograd::add(
        total,
        autograd::mul_scalar(mtp_total, config_.mtp_loss_coef * mean_scale));
  }

  // Индексатор DSA: средняя по слоям потеря KL. При разогреве — единственная
  // потеря модели; на второй стадии она прибавляется к языковой, и поскольку
  // входы индексатора и цель отрезаны от графа, а выбор дискретен, её
  // градиент достаётся одному индексатору, а градиент языковой потери — одной
  // основной модели.
  if (!index_trace.records.empty()) {
    Var kl_sum = index_trace.records[0].loss;
    for (std::size_t i = 1; i < index_trace.records.size(); ++i) {
      kl_sum = autograd::add(kl_sum, index_trace.records[i].loss);
    }
    const float mean_scale =
        1.0f / static_cast<float>(index_trace.records.size());
    if (stats != nullptr) {
      stats->index_kl = *kl_sum.value().data() * mean_scale;
    }
    const Var weighted =
        autograd::mul_scalar(kl_sum, config_.dsa_loss_coef * mean_scale);
    total = dsa_warmup_ ? weighted : autograd::add(total, weighted);
  }

  if (track_loads && !trace.empty()) {
    if (pending_loads_.size() != trace.size()) {
      pending_loads_.assign(
          trace.size(),
          std::vector<float>(static_cast<std::size_t>(config_.moe_experts),
                             0.0f));
    }
    for (std::size_t layer = 0; layer < trace.size(); ++layer) {
      for (int64_t expert = 0; expert < config_.moe_experts; ++expert) {
        pending_loads_[layer][static_cast<std::size_t>(expert)] +=
            trace[layer].assignments.data()[expert];
      }
    }
  }

  if (!trace.empty() && (config_.moe_balance_coef > 0.0f || stats != nullptr)) {
    const Var balance = router_balance(trace, config_.moe_experts);
    if (stats != nullptr) {
      stats->moe_balance = *balance.value().data();
    }
    if (config_.moe_balance_coef > 0.0f) {
      total = autograd::add(
          total, autograd::mul_scalar(balance, config_.moe_balance_coef));
    }
  }
  return total;
}

void Model::prepare_inference() {
  if (!config_.tie_embeddings) {
    return;  // выходная проекция и так лежит как надо
  }
  // У модели kInt8Only это была бы вторая float-копия таблицы эмбеддингов — а
  // экономия памяти и есть смысл режима. Строки больше порога идут по
  // непереложенной таблице, чуть медленнее.
  if (weights_quantized_only()) {
    return;
  }
  const Tensor& table = token_embedding_.value();
  const Tensor dense = table.is_contiguous() ? table : table.contiguous();
  const int64_t vocab = dense.dim(0);
  const int64_t width = dense.dim(1);

  Tensor transposed = Tensor::uninitialized(Shape({width, vocab}));
  float* destination = transposed.data();
  const float* values = dense.data();
  for (int64_t row = 0; row < vocab; ++row) {
    for (int64_t column = 0; column < width; ++column) {
      destination[column * vocab + row] = values[row * width + column];
    }
  }
  embedding_transposed_ = Var::constant(std::move(transposed));
}

void Model::pack_half() {
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    blocks_[i].pack_half();
  }
  if (!config_.tie_embeddings) {
    lm_head_.pack_half();
    return;
  }

  // Перекладывание с транспонированием. Стоит один проход по таблице, а
  // взамен выходная проекция считается тем же ядром, что и все остальные
  // умножения, — без отдельного пути для транспонированного B.
  const Tensor& table = token_embedding_.value();
  const Tensor dense = table.is_contiguous() ? table : table.contiguous();
  const int64_t vocab = dense.dim(0);
  const int64_t width = dense.dim(1);
  half_embedding_transposed_.resize(static_cast<std::size_t>(vocab * width));
  const float* values = dense.data();
  for (int64_t row = 0; row < vocab; ++row) {
    for (int64_t column = 0; column < width; ++column) {
      half_embedding_transposed_[static_cast<std::size_t>(column * vocab +
                                                          row)] =
          half_from_float(values[row * width + column]);
    }
  }
}

int64_t Model::pack_int8() {
  int64_t bytes = 0;
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    bytes += blocks_[i].pack_int8();
  }
  if (!config_.tie_embeddings) {
    return bytes + lm_head_.pack_int8();
  }
  // В режиме kInt8WithTable таблица уже квантована и сама служит выходной
  // проекцией: делать нечего.
  if (table_quantized()) {
    return bytes;
  }
  // Таблица (словарь, d_model) — это выходной вес (d_model, словарь),
  // транспонированный. Транспонированный ВИД читается по индексам, и
  // квантователь собирает из него столбцы без отдельной копии.
  int4_embedding_ = Int4Weights();  // обе копии сразу не держатся
  int8_embedding_ =
      quantize_weights_int8(token_embedding_.value().transpose(0, 1));
  return bytes + int8_embedding_.bytes();
}

int64_t Model::pack_int4() {
  LLM_CHECK_MSG(!weights_quantized_only() || weights_four_bit(),
                "у модели нет float-весов (режим kInt8Only): в четыре разряда "
                "квантовать нечего");
  int64_t bytes = 0;
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    bytes += blocks_[i].pack_int4();
  }
  if (!config_.tie_embeddings) {
    return bytes + lm_head_.pack_int4();
  }
  // У модели kInt4Only выходная проекция уже собрана finish_loading.
  if (weights_four_bit()) {
    return bytes + int4_embedding_.bytes();
  }
  // Выходная проекция при связанных эмбеддингах — транспонированная таблица;
  // как и у pack_int8, квантуется транспонированный вид без перекладывания.
  int8_embedding_ = Int8Weights();
  int4_embedding_ =
      quantize_weights_int4(token_embedding_.value().transpose(0, 1));
  return bytes + int4_embedding_.bytes();
}

std::vector<NamedParameter> Model::weight_slots() {
  // Те же соображения, что у Linear::collect: наружу уходят изменяемые ссылки,
  // значит подготовленные для инференса копии больше не обязаны совпадать с
  // весами. Переложенная таблица эмбеддингов сбрасывается здесь, копии
  // линейных слоёв — внутри их collect.
  embedding_transposed_ = autograd::Var();
  std::vector<Half>().swap(half_embedding_transposed_);
  int8_embedding_ = Int8Weights();
  int4_embedding_ = Int4Weights();
  return collect_parameters(Prepared::kRelease);
}

std::vector<NamedParameter> Model::parameters() {
  LLM_CHECK_MSG(
      !weights_quantized_only(),
      "у модели нет float-весов (режим kInt8Only): отдавать наружу на "
      "изменение нечего, а обучение, экспорт и LoRA без них "
      "невозможны. Загрузчикам предназначен weight_slots()");
  return weight_slots();
}

void Model::finish_loading() {
  // В режиме kInt8WithTable квантованная таблица загружена прямо в слот и она
  // же — выходная проекция: достраивать нечего.
  if (!weights_quantized_only() || !config_.tie_embeddings ||
      table_quantized()) {
    return;
  }
  // Квантованная выходная проекция — из таблицы эмбеддингов, которая при
  // загрузке пришла float: она нужна и как таблица строк на входе, там
  // квантованной её использовать нельзя. Строка таблицы — столбец выходного
  // веса, поэтому квантуется транспонированный вид без перекладывания.
  if (weights_four_bit()) {
    int4_embedding_ =
        quantize_weights_int4(token_embedding_.value().transpose(0, 1));
    return;
  }
  int8_embedding_ =
      quantize_weights_int8(token_embedding_.value().transpose(0, 1));
}

Model::WeightBytes Model::weight_bytes() {
  WeightBytes bytes;
  const std::vector<NamedParameter> all = collect_parameters(Prepared::kKeep);
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].quantized != nullptr) {
      bytes.quantized_bytes += all[i].quantized->bytes();
    } else if (all[i].quantized4 != nullptr) {
      bytes.quantized_bytes += all[i].quantized4->bytes();
    } else {
      bytes.float_bytes += all[i].value->numel() * 4;
    }
  }
  // Квантованная выходная проекция при связанных эмбеддингах — отдельная копия
  // таблицы, и она тоже занимает память.
  bytes.quantized_bytes += int8_embedding_.bytes() + int4_embedding_.bytes();
  return bytes;
}

std::vector<NamedParameter> Model::collect_parameters(Prepared prepared) {
  std::vector<NamedParameter> result;

  NamedParameter embedding;
  embedding.name = "token_embedding";
  if (table_quantized()) {
    // Слот квантованной таблицы: источник приходит построчно (словарь,
    // d_model), строка — столбец хранилища.
    embedding.quantized = &token_table_;
    embedding.depth = config_.d_model;
    embedding.width = config_.vocab_size;
    embedding.rows = true;
  } else {
    embedding.value = &token_embedding_;
  }
  result.push_back(embedding);

  if (config_.eoi_token >= 0) {
    NamedParameter eoi;
    eoi.name = "eoi_embedding";
    eoi.value = &eoi_embedding_;
    result.push_back(eoi);
  }

  if (config_.position == PositionKind::kLearned) {
    NamedParameter positions;
    positions.name = "position_embedding";
    positions.value = &position_embedding_;
    result.push_back(positions);
  }

  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    std::ostringstream prefix;
    prefix << "block." << layer;
    blocks_[layer].collect(prefix.str(), &result, prepared);
  }

  final_norm_.collect("final_norm", &result);

  if (!config_.tie_embeddings) {
    lm_head_.collect("lm_head", &result, prepared);
  }
  if (config_.per_layer_dim > 0) {
    NamedParameter table;
    table.name = "per_layer_table";
    if (table_quantized()) {
      // Слот квантованной таблицы: источник приходит построчно (словарь,
      // n_layers * per_layer_dim), строка — столбец хранилища.
      table.quantized = &per_layer_table_q_;
      table.depth = config_.n_layers * config_.per_layer_dim;
      table.width = config_.per_layer_vocab;
      table.rows = true;
    } else {
      table.value = &per_layer_table_;
    }
    result.push_back(table);
    per_layer_projection_.collect("per_layer_projection", &result, prepared);
    NamedParameter norm;
    norm.name = "per_layer_norm";
    norm.value = &per_layer_norm_;
    result.push_back(norm);
  }
  if (config_.gemma3n()) {
    for (std::size_t i = 0; i < altup_in_.size(); ++i) {
      altup_in_[i].collect("altup_in." + std::to_string(i), &result, prepared);
    }
    for (std::size_t i = 0; i < altup_out_.size(); ++i) {
      altup_out_[i].collect("altup_out." + std::to_string(i), &result,
                            prepared);
    }
  }
  for (std::size_t depth = 0; depth < mtp_.size(); ++depth) {
    const std::string prefix = "mtp" + std::to_string(depth + 1);
    mtp_[depth].embed_norm.collect(prefix + ".embed_norm", &result);
    mtp_[depth].hidden_norm.collect(prefix + ".hidden_norm", &result);
    mtp_[depth].from_embedding.collect(prefix + ".from_embedding", &result,
                                       prepared);
    mtp_[depth].from_hidden.collect(prefix + ".from_hidden", &result, prepared);
    mtp_[depth].block.collect(prefix + ".block", &result, prepared);
    mtp_[depth].out_norm.collect(prefix + ".out_norm", &result);
  }
  return result;
}

void Model::enable_lora(const LoraConfig& config) {
  LLM_CHECK_MSG(!weights_quantized_only(),
                "у модели нет float-весов (режим kInt8Only/kInt8WithTable): "
                "адаптеры LoRA вплавлять не во что");
  LLM_CHECK_MSG(mtp_.empty(),
                "дообучение адаптерами для модели с модулями MTP не описано: "
                "модули остались бы обучаемыми вне адаптеров");
  Rng rng(config.seed);

  // Сначала замораживается всё, потом навешиваются адаптеры. Порядок важен:
  // иначе заморозка накрыла бы и только что созданные матрицы адаптера.
  token_embedding_ = Var::constant(token_embedding_.value());
  if (config_.eoi_token >= 0) {
    eoi_embedding_ = Var::constant(eoi_embedding_.value());
  }
  if (config_.position == PositionKind::kLearned) {
    position_embedding_ = Var::constant(position_embedding_.value());
  }
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].freeze();
  }
  final_norm_.freeze();
  if (!config_.tie_embeddings) {
    lm_head_.freeze();
  }
  if (config_.per_layer_dim > 0) {
    // Таблица и проекция входов по слоям (Gemma 4) — базовые веса, а не
    // адаптеры: без заморозки они остались бы обучаемыми.
    per_layer_table_ = Var::constant(per_layer_table_.value());
    per_layer_projection_.freeze();
    per_layer_norm_ = Var::constant(per_layer_norm_.value());
  }

  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].enable_lora(config, &rng);
  }
}

void Model::set_dsa_warmup(bool warmup) {
  if (warmup) {
    LLM_CHECK_MSG(config_.dsa() && config_.dsa_loss_coef > 0.0f,
                  "разогрев индексатора требует DSA и положительного веса "
                  "потери индексатора");
  }
  dsa_warmup_ = warmup;
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].set_dsa_dense(warmup);
  }
  for (std::size_t i = 0; i < mtp_.size(); ++i) {
    mtp_[i].block.set_dsa_dense(warmup);
  }
}

std::vector<NamedParameter> Model::indexer_parameters() {
  std::vector<NamedParameter> all = parameters();
  std::vector<NamedParameter> chosen;
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].name.find(".indexer.") != std::string::npos &&
        all[i].value != nullptr && all[i].value->requires_grad()) {
      chosen.push_back(all[i]);
    }
  }
  return chosen;
}

void Model::apply_router_bias_update() {
  if (pending_loads_.empty()) {
    return;
  }
  std::size_t index = 0;
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    if (!blocks_[layer].sparse()) {
      continue;
    }
    LLM_CHECK_MSG(index < pending_loads_.size(),
                  "накопленных назначений меньше, чем разреженных слоёв");
    blocks_[layer].update_router_bias(pending_loads_[index],
                                      config_.moe_bias_rate);
    ++index;
  }
  LLM_CHECK_EQ(index, pending_loads_.size());
  pending_loads_.clear();
}

void Model::merge_lora() {
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].merge_lora();
  }
}

std::vector<NamedParameter> Model::trainable_parameters() {
  std::vector<NamedParameter> all = parameters();
  std::vector<NamedParameter> trainable;
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].value->requires_grad()) {
      trainable.push_back(all[i]);
    }
  }
  return trainable;
}

int64_t Model::trainable_parameter_count() {
  int64_t total = 0;
  // Не через trainable_parameters: подсчёт ничего не меняет, а тот обход
  // отдаёт ссылки на изменение и потому отзывает подготовленные копии.
  const std::vector<NamedParameter> all = collect_parameters(Prepared::kKeep);
  for (std::size_t i = 0; i < all.size(); ++i) {
    // У квантованного слота value нет: обучать такую матрицу нечем.
    if (all[i].value != nullptr && all[i].value->requires_grad()) {
      total += all[i].value->numel();
    }
  }
  return total;
}

int64_t Model::prepared_table_bytes() const {
  int64_t bytes = static_cast<int64_t>(half_embedding_transposed_.size()) * 2;
  if (embedding_transposed_.value().defined()) {
    bytes += embedding_transposed_.value().numel() * 4;
  }
  return bytes;
}

int64_t Model::parameter_count() {
  int64_t total = 0;
  // kKeep: подсчёт складывает размеры и больше ничего не делает, а значит не
  // имеет права отзывать подготовленные копии. apps/generate печатает размер
  // модели прямо посреди замера скорости.
  const std::vector<NamedParameter> all = collect_parameters(Prepared::kKeep);
  for (std::size_t i = 0; i < all.size(); ++i) {
    total += slot_numel(all[i]);
  }
  return total;
}

int64_t slot_numel(const NamedParameter& slot) {
  return slot.is_quantized() ? slot.depth * slot.width : slot.value->numel();
}

void assign_weight(const NamedParameter& slot, const Tensor& source,
                   const std::string& what) {
  if (slot.is_quantized()) {
    // Квантуется на лету: float-копия матрицы живёт ровно столько, сколько
    // этот вызов, и новой не заводится.
    const bool four = slot.quantized4 != nullptr;
    if (slot.rows) {
      // Таблица эмбеддингов в четырёх разрядах не бывает: у kInt4Only она
      // float (строки на входе квантованными не читаются), и такой слот
      // появился бы только по ошибке.
      LLM_CHECK_MSG(!four, "слот " << slot.name
                                   << ": таблица в четырёх разрядах не "
                                      "поддерживается");
      LLM_CHECK_MSG(source.rank() == 2 && source.dim(0) == slot.width &&
                        source.dim(1) == slot.depth,
                    what << ": форма " << source.shape() << ", а слоту "
                         << slot.name << " нужна (" << slot.width << ", "
                         << slot.depth << ") — по строке на столбец");
      *slot.quantized = quantize_rows_int8(source);
      return;
    }
    LLM_CHECK_MSG(source.rank() == 2 && source.dim(0) == slot.depth &&
                      source.dim(1) == slot.width,
                  what << ": форма " << source.shape() << ", а слоту "
                       << slot.name << " нужна (" << slot.depth << ", "
                       << slot.width << ")");
    if (four) {
      *slot.quantized4 = quantize_weights_int4(source);
    } else {
      *slot.quantized = quantize_weights_int8(source);
    }
    return;
  }
  Tensor& target = slot.value->value();
  LLM_CHECK_MSG(source.rank() == target.rank(),
                what << ": ранг " << source.rank() << ", а слоту " << slot.name
                     << " нужен " << target.rank());
  for (int axis = 0; axis < source.rank(); ++axis) {
    LLM_CHECK_MSG(source.dim(axis) == target.dim(axis),
                  what << ": ось " << axis << " равна " << source.dim(axis)
                       << ", а слоту " << slot.name << " нужна "
                       << target.dim(axis));
  }
  const Tensor dense = source.contiguous();
  std::copy(dense.data(), dense.data() + dense.numel(), target.data());
}

namespace {

int64_t g_weight_chunk_values = int64_t(1) << 20;

std::map<std::string, int64_t>& chunk_counters() {
  static std::map<std::string, int64_t> counters;
  return counters;
}

void check_streamable(const NamedParameter& slot, const char* caller) {
  LLM_CHECK_MSG(slot.is_quantized(),
                caller << ": слот " << slot.name << " не квантованный");
}

}  // namespace

int64_t set_weight_chunk_values(int64_t values) {
  LLM_CHECK_MSG(values >= 1,
                "бюджет порции должен быть положительным: " << values);
  const int64_t previous = g_weight_chunk_values;
  g_weight_chunk_values = values;
  return previous;
}

int64_t weight_chunks_received(const std::string& slot_name) {
  const std::map<std::string, int64_t>& counters = chunk_counters();
  const std::map<std::string, int64_t>::const_iterator found =
      counters.find(slot_name);
  return found == counters.end() ? 0 : found->second;
}

int64_t weight_rows_per_chunk(const NamedParameter& slot) {
  check_streamable(slot, "weight_rows_per_chunk");
  const int64_t depth = slot.depth > 0 ? slot.depth : 1;
  const int64_t rows = g_weight_chunk_values / depth;
  return rows < 1 ? 1 : rows;
}

void begin_weight_rows(const NamedParameter& slot) {
  check_streamable(slot, "begin_weight_rows");
  if (slot.quantized4 != nullptr) {
    *slot.quantized4 = allocate_int4_weights(slot.depth, slot.width);
  } else {
    *slot.quantized = allocate_int8_weights(slot.depth, slot.width);
  }
}

void assign_weight_rows(const NamedParameter& slot, int64_t first_row,
                        const Tensor& chunk, const std::string& what) {
  check_streamable(slot, "assign_weight_rows");
  LLM_CHECK_MSG(chunk.rank() == 2 && chunk.dim(1) == slot.depth,
                what << ": порция формы " << chunk.shape() << ", а слоту "
                     << slot.name << " нужны строки длины " << slot.depth);
  // Хранилище должно быть заведено begin_weight_rows под ту же форму: иначе
  // порция легла бы в чужой или пустой буфер.
  if (slot.quantized4 != nullptr) {
    LLM_CHECK_MSG(
        slot.quantized4->depth == slot.depth &&
            slot.quantized4->width == slot.width &&
            static_cast<int64_t>(slot.quantized4->values.size()) ==
                slot.width * int4_row_bytes(slot.depth),
        what << ": слот " << slot.name << " не подготовлен begin_weight_rows");
    quantize_rows_into(chunk, first_row, slot.quantized4);
    ++chunk_counters()[slot.name];
    return;
  }
  LLM_CHECK_MSG(
      slot.quantized->depth == slot.depth &&
          slot.quantized->width == slot.width &&
          static_cast<int64_t>(slot.quantized->values.size()) ==
              slot.depth * slot.width,
      what << ": слот " << slot.name << " не подготовлен begin_weight_rows");
  quantize_rows_into(chunk, first_row, slot.quantized);
  ++chunk_counters()[slot.name];
}

void assign_int4_columns(const NamedParameter& slot, int64_t first_column,
                         const Int4Weights& chunk, const std::string& what) {
  LLM_CHECK_MSG(slot.quantized4 != nullptr,
                what << ": слот " << slot.name
                     << " не в четырёх разрядах: готовые блоки Q4_0 класть "
                        "некуда");
  LLM_CHECK_MSG(chunk.depth == slot.depth,
                what << ": порция глубины " << chunk.depth << ", а слоту "
                     << slot.name << " нужна " << slot.depth);
  LLM_CHECK_MSG(
      slot.quantized4->depth == slot.depth &&
          slot.quantized4->width == slot.width &&
          static_cast<int64_t>(slot.quantized4->values.size()) ==
              slot.width * int4_row_bytes(slot.depth),
      what << ": слот " << slot.name << " не подготовлен begin_weight_rows");
  copy_int4_columns(chunk, first_column, slot.quantized4);
  ++chunk_counters()[slot.name];
}

}  // namespace nn
}  // namespace llm
