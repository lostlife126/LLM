// Модель: Llama-style трансформер.
//
//   tok_emb -> L x [ x += attn(rms_norm(x)) ; x += ffn(rms_norm(x)) ]
//           -> rms_norm -> lm_head
//
// Все слои — обычные структуры, а не иерархия с виртуальными методами.
// Полиморфизм здесь ничего не даёт: набор слоёв фиксирован и известен на
// этапе компиляции, а виртуальные вызовы только спрятали бы поток данных.
//
// Параметры собираются с именами. Имя нужно и оптимизатору (чтобы различать
// веса и нормировки), и чекпоинтам, и отладке: увидеть, у какого именно
// параметра взорвался градиент, гораздо полезнее, чем увидеть его номер.

#ifndef LLM_NN_MODEL_H_
#define LLM_NN_MODEL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/half.h"
#include "core/int4.h"
#include "core/int8.h"
#include "core/random.h"
#include "nn/config.h"
#include "nn/diagnostics.h"
#include "nn/kv_cache.h"
#include "nn/lora.h"
#include "nn/mrope.h"

namespace llm {
namespace nn {

// Как хранятся большие матрицы весов линейных слоёв.
//
//   kFloat     — обычно: float-вес, из которого при желании делаются копии для
//                инференса (pack_half, pack_int8). Единственный режим, в
//                котором модель можно обучать, дообучать и экспортировать.
//   kInt8Only  — float-веса НЕ СУЩЕСТВУЮТ. Матрица хранится только квантованной
//                (core/int8.h), и это единственный способ вместить модель,
//                float-копия которой не лезет в память: pack_int8 кладёт
//                квантованную копию РЯДОМ с float-весом и памяти не экономит.
//
// Режим kInt8Only — для инференса, и всё, что требует float-веса, в нём
// ОТКАЗЫВАЕТ с сообщением: обучение (нет градиента к чему считать), LoRA,
// pack_half, parameters() и экспорт (нечего отдавать наружу на изменение).
// Загрузка весов идёт через weight_slots(): там каждая квантуемая матрица
// квантуется на лету при чтении, и float-копия не возникает ни на одно
// мгновение дольше, чем нужно, чтобы её квантовать.
enum class WeightStorage {
  kFloat,
  kInt8Only,
  // То же, и таблица эмбеддингов тоже квантована. Отдельным режимом, потому что
  // у неё цена другая: ошибка квантования на ВХОДЕ попадает во все слои, а не
  // в один. Её цена измерена и записана в README; по умолчанию таблица float.
  kInt8WithTable,
};

// Режим без float-матриц? Любой, кроме обычного.
inline bool storage_is_quantized(WeightStorage storage) {
  return storage != WeightStorage::kFloat;
}

// Слот параметра: куда класть загруженный вес.
//
// Ровно одно из двух: value (обычный параметр, float) или quantized (матрица,
// живущая только квантованной; тогда value == nullptr, а форма — это
// (depth, width) логической матрицы (вход, выход)).
struct NamedParameter {
  std::string name;
  autograd::Var* value = nullptr;
  Int8Weights* quantized = nullptr;
  int64_t depth = 0;  // только для quantized
  int64_t width = 0;  // только для quantized
  // Только для quantized: источник приходит построчно, то есть как матрица
  // (width, depth), строка которой — столбец хранилища. Так лежит таблица
  // эмбеддингов (словарь, d_model), и транспонировать её для квантования не
  // нужно.
  bool rows = false;
};

// Кладёт тензор в слот. Для float-слота это копирование, для квантованного —
// квантование: тензор обязан быть матрицей (вход, выход) в НАШЕЙ раскладке.
// Проверка формы одна на оба случая и сообщает имя, потому что расхождение
// оси здесь — самая частая ошибка импорта.
void assign_weight(const NamedParameter& slot, const Tensor& source,
                   const std::string& what);

// Размер слота в числе значений — и у float-параметра, и у квантованного.
int64_t slot_numel(const NamedParameter& slot);

// Порционная загрузка квантованного слота из источника, который приходит
// построчно как матрица (width, depth): строка источника — столбец хранилища.
// Так лежит таблица эмбеддингов и так лежит вес HF-линейного слоя (выход,
// вход). Зачем: assign_weight требует весь источник в памяти разом, а для
// таблицы большого словаря это сотни мегабайт float, которые живут лишь на
// время квантования, но задают ПИК загрузки. Порциями держится только кусок.
//
// Порядок вызовов: begin_weight_rows один раз (выделяет хранилище нулями),
// затем assign_weight_rows для порций, вместе покрывающих все строки. Покрытие
// вызывающий обязан обеспечить сам: непокрытые столбцы остались бы нулями, и
// модель молча потеряла бы часть слов. Результат побитово равен assign_weight
// от всей матрицы при любом разбиении на порции.
void begin_weight_rows(const NamedParameter& slot);
void assign_weight_rows(const NamedParameter& slot, int64_t first_row,
                        const Tensor& chunk, const std::string& what);

// Сколько строк слота читать за раз, чтобы порция float занимала порядка
// бюджета (по умолчанию 4 МБ). Не меньше одной строки.
int64_t weight_rows_per_chunk(const NamedParameter& slot);

// Бюджет порции в числе float-значений. Нужен тестам: на крошечной таблице
// порция иначе всегда равнялась бы всей таблице, и разбиение не
// проверялось бы вовсе. Возвращает прежнее значение.
int64_t set_weight_chunk_values(int64_t values);

// Сколько порций за всё время принял слот с этим именем через
// assign_weight_rows. Нужно тестам: порционная и целая загрузка дают одни и те
// же байты — так и задумано, — и без счётчика порча «слот читается целиком»
// не отличалась бы от исправной ни по какому результату, а отличалась бы
// только пиком памяти, которого тест не видит.
int64_t weight_chunks_received(const std::string& slot_name);

// Что роутер разреженного слоя решил на этом прямом проходе.
//
// Нужно вспомогательным потерям балансировки — и только им. Обычный прямой
// проход эти величины не собирает: держать в ленте по тензору
// (токенов, экспертов) на каждый разреженный слой имеет смысл лишь тогда,
// когда через него пойдёт градиент.
//
// Две величины, а не одна, потому что они разной природы. Вероятности —
// узел графа: по ним градиент идёт к весу роутера, и именно через них штраф
// действует. Числа назначений — постоянные: выбор лучших k дискретен, и
// производной у него нет вовсе.
struct RouterRecord {
  autograd::Var probabilities;  // (токенов, экспертов)
  Tensor assignments;  // (экспертов,) — сколько токенов досталось каждому
};

using RouterTrace = std::vector<RouterRecord>;

// След индексатора DSA за один проход: потеря каждого слоя с индексатором.
// Подробности (оценки, допустимые позиции, целевое распределение, вход
// индексатора) собираются только при detailed — они нужны проверкам, а при
// обучении занимали бы память впустую.
struct IndexRecord {
  autograd::Var loss;  // скаляр: KL, усреднённый по строкам
  Tensor scores;  // (batch, seq, key) оценки индексатора с множителем
  Tensor allowed;  // (batch, seq, key): 1 у позиций, на которых сравнение
  Tensor target;  // (batch, seq, key) целевое p, нули вне допустимых
  Tensor q_resid;  // (batch, seq, q_rank) вход индексатора (значение)
  Tensor attention;  // (batch * heads, seq, key) вероятности основного внимания
};

struct IndexTrace {
  bool detailed = false;
  std::vector<IndexRecord> records;
};

// Штраф балансировки экспертов из Switch Transformer: E * sum_e f_e * P_e,
// усреднённый по разреженным слоям. Разбор — в теле; коротко: f_e — доля
// назначений, доставшихся эксперту e, P_e — средняя вероятность, которую ему
// выдал роутер, и градиент идёт только через вторую.
//
// Снаружи она ради проверок: на собранном руками следе видно и значение при
// равновесии, и значение при схлопывании, а через модель такой след не
// подстроишь — роутер линеен, и логиты зависят от входа.
autograd::Var router_balance(const RouterTrace& trace, int64_t experts);

// Что делать при обходе параметров с копиями, подготовленными для инференса.
//
// Обход отдаёт наружу ИЗМЕНЯЕМЫЕ ссылки на веса, и получивший их волен вес
// поменять — так работают и оптимизатор, и загрузка чекпоинта, и импорт чужой
// модели. После этого подготовленная копия молча расходится с весом, поэтому
// обход по умолчанию объявляет её недействительной.
//
// Но не всякий обход что-то меняет: подсчёт параметров складывает их размеры и
// больше ничего с ними не делает. Отзывать копию из-за подсчёта значило бы,
// что печать размера модели незаметно возвращает её в обычную разрядность, —
// а печатается размер как раз рядом с замером скорости, то есть замер мерил бы
// не то, что показывает.
enum class Prepared {
  kRelease,  // копия может разойтись с весом — объявить её недействительной
  kKeep,  // обход только читает — копия остаётся в силе
};

// Нормировка, скрывающая выбор между RMSNorm и LayerNorm.
//
// Вынесена в отдельный класс именно ради сравнения: слоям всё равно, чем
// нормировать, а у LayerNorm есть свободный член, которого у RMSNorm нет, и
// без этой обёртки развилка расползлась бы по всем местам, где стоит
// нормировка.
class Norm {
 public:
  Norm() {}
  explicit Norm(const ModelConfig& config, Rng* rng);

  autograd::Var forward(const autograd::Var& input) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);

  // При дообучении адаптерами масштабы нормировок обычно тоже замораживают:
  // их мало, но менять их значит менять поведение модели глобально, а не
  // точечно.
  void freeze();

 private:
  NormKind kind_ = NormKind::kRmsNorm;
  float eps_ = 1e-5f;
  // Вес означает поправку к единице, а не множитель; разбор в ops/nn.h.
  bool zero_centered_ = false;
  autograd::Var weight_;
  autograd::Var bias_;  // существует только у LayerNorm
};

// Линейный слой, по умолчанию без свободного члена.
//
// Веса хранятся как (вход, выход), а не (выход, вход), как в PyTorch. Тогда
// прямой проход — это просто x * W, без транспонирования на каждом вызове.
//
// Свободный член заводится по требованию и нужен ровно одному семейству:
// у Qwen2 и Qwen2.5 он стоит у проекций запроса, ключа и значения
// (modeling_qwen2.py:181-183), причём зашит в код, а не включается полем
// конфигурации. У выходной проекции его там нет, у FFN тоже. По умолчанию
// его нет и здесь: так устроены Llama, Qwen3 и Qwen3.5, и лишний нулевой
// вектор на каждую проекцию был бы и памятью, и лишним узлом в ленте.
//
// Форма свободного члена — (выход,), и складывается он размножением по
// ведущим осям: правила совместимости форм выравнивают справа
// (core/shape.cpp:67).
//
// Умеет нести низкоранговый адаптер (LoRA). Идея: вместо того чтобы двигать
// всю матрицу весов, к ней прибавляется произведение двух узких матриц
// A (вход x r) и B (r x выход). При r в несколько единиц обучаемых параметров
// становится в десятки раз меньше, а исходные веса не меняются вовсе — их
// можно держать в одном экземпляре и навешивать разные адаптеры под разные
// задачи.
// Наибольшее число строк входа, при котором прямой проход идёт по квантованным
// весам. Порог ИЗМЕРЕН, а не назначен: целочисленное умножение выигрывает у
// float при m = 1 на всех формах (2.1-3.2 раза), при m = 2 — тоже (1.0-1.7),
// при m = 3 уже по-разному, а с m = 4 проигрывает везде, до 3-4 раз при m = 16.
// Причина в устройстве прохода — по одному скалярному произведению на элемент,
// без плиток в регистрах, — и разобрана в README.
//
// Следствие, которое надо знать заранее: ответ для токена зависит от того, шёл
// ли он в проход с малым числом строк или с большим. Разбор затравки пачкой
// идёт по float, а генерация по одному токену — по квантованным весам, и
// совпадать побитово они не обязаны. Внутри квантованного пути строка от
// соседей не зависит: каждая квантуется отдельно.
constexpr int64_t kInt8MaxRows = 2;

// То же для слоя в режиме kInt8Only, где float-веса НЕТ, и альтернатива
// целочисленному проходу — не float-GEMM по готовым весам, а восстановление
// матрицы кусками с последующим GEMM (ops::matmul_dequantized). Восстановление
// стоит k * n на вызов и от числа строк не зависит, поэтому перелом сильно
// позже: отношение времени целых ко времени восстановления на четырёх формах
// (256x704, 256x4096, 384x8192, 2048x2048), два прогона, при m = 1 равно
// 0.01-0.07 (целые быстрее в 15-100 раз), при m = 16 — 0.16-1.26, при m = 32 —
// 0.26-1.58, при m = 64 — 0.5-2.5. Восстановление догоняет целые в диапазоне
// m = 16-128 в зависимости от формы.
//
// 16 — наибольшее m, при котором целые выигрывают или идут вничью на всех
// четырёх формах. Это ПОРОГ ПО ЗАМЕРУ НА ОДНОЙ МАШИНЕ с четырьмя потоками; на
// другой он сдвинется, и пересчитывать его надо там же, где решается вопрос.
constexpr int64_t kInt8OnlyMaxRows = 16;

// Порог по числу строк для четырёхразрядного прохода: ниже или равно —
// целочисленный путь, выше — float. ПРОВИЗОРНОЕ значение: взято равным
// kInt8MaxRows, потому что ядро устроено так же (по скалярному произведению на
// элемент, без плиток). Измерено оно не было — замеры длятся дольше пары минут
// и ждут отдельного согласования.
constexpr int64_t kInt4MaxRows = kInt8MaxRows;

class Linear {
 public:
  Linear() {}
  // storage = kInt8Only: float-веса нет, матрица создаётся пустой и должна
  // быть загружена через assign_weight. Случайных чисел при этом не тратится —
  // а значит, ничего, что было бы разыграно дальше по потоку, не сдвигается
  // относительно float-модели только потому, что этот слой не разыгрывался.
  // Сами значения при загрузке всё равно перезаписываются.
  Linear(int64_t in_features, int64_t out_features, float init_std, Rng* rng,
         bool with_bias = false, WeightStorage storage = WeightStorage::kFloat);

  bool has_bias() const { return has_bias_; }

  // Обычный float-вес (вход, выход) для тех, кому нужны его столбцы напрямую, а
  // не произведение: так MLA «впитывает» раскрытие скрытого представления в
  // запрос и выход. Пустой указатель, если веса в float нет (режим kInt8Only)
  // или на нём висит адаптер LoRA: читать тогда нечего или читать нельзя.
  const Tensor* dense_weight() const {
    return quantized_only_ || has_lora_ ? nullptr : &weight_.value();
  }

  // Хранится ли матрица только квантованной. См. WeightStorage.
  bool quantized_only() const { return quantized_only_; }

  autograd::Var forward(const autograd::Var& input) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);

  // Замораживает базовый вес: он остаётся значением, но перестаёт быть узлом
  // графа, и градиент до него не доходит.
  void freeze();

  // Навешивает адаптер ранга rank. Масштаб вклада — alpha / rank: так смена
  // ранга не требует заново подбирать скорость обучения.
  void enable_lora(int64_t rank, float alpha, Rng* rng);

  bool has_lora() const { return has_lora_; }

  // Вплавляет адаптер в базовый вес и убирает его. Нужно перед выкладыванием
  // модели: после слияния инференс идёт без всяких дополнительных умножений,
  // как будто адаптера и не было.
  void merge_lora();

  // Переводит вес в половинную разрядность для инференса.
  //
  // Копия, а не замена: обычный вес остаётся на месте. Так устроено потому,
  // что половинная разрядность применяется только на прямом проходе без
  // градиента — по замеру сходимости обучение в ней требует эталонных весов в
  // fp32, то есть смысла заменять нет. Заодно остаётся возможность сравнить
  // два прохода на одной модели, чем и пользуется проверка.
  //
  // Расход — половина размера веса сверх уже занятого. Для инференса это можно
  // было бы убрать, освободив fp32, но тогда модель перестала бы быть
  // обучаемой, а такой односторонний переход лучше делать явно и не здесь.
  //
  // Сколько это даёт. Замер генерации, четыре потока, лучшее из трёх, обе
  // стороны с prepare_inference:
  //
  //              x86 (Xeon, AVX-512)        Raspberry Pi 5 (NEON)
  //   nano    3181 -> 3735 ток/с  1.17x     586 -> 969 ток/с  1.65x
  //   tiny     907 ->  948        1.05x     103 -> 247        2.40x
  //   small    110 ->  231        2.10x      21 ->  57        2.79x
  //
  // Расхождение между машинами велико и объяснимо. Выигрыш здесь — от вдвое
  // меньшего чтения, а значит он появляется там, где машина в чтение упёрлась.
  // Xeon на пресетах поменьше ещё не упёрся, Pi упёрся на всех. Сверх того
  // половинная разрядность вдвое сокращает ШАГ между строками матрицы, а не
  // только объём, и на ARM это стоит отдельных денег: обычная разрядность на
  // широкой матрице выдаёт там 0.65 ГБ/с, то есть впятеро меньше, чем машина
  // умеет.
  //
  // Обратная сторона той же причины: на узких матрицах, целиком помещающихся в
  // кэш, экономить нечего, и на ARM половинная разрядность проигрывает около
  // десяти процентов — две команды FCVTL на каждые восемь весов идут через те
  // же конвейеры, что и умножение с накоплением.
  void pack_half();

  // Пользуется ли прямой проход половинной разрядностью прямо сейчас.
  // Адаптер LoRA её отключает: он живёт в обычной разрядности, и складывать
  // его с базой, посчитанной иначе, значило бы получить третий результат,
  // не равный ни одному из двух.
  bool uses_half() const { return !half_.empty() && !has_lora_; }

  // Квантует вес в восемь разрядов с масштабом на блок для инференса и
  // возвращает, сколько байт заняла копия. Разбор формата — в core/int8.h.
  //
  // Копия, а не замена, по тем же причинам, что у pack_half: обычный вес
  // остаётся на месте. ЭТО ЗНАЧИТ, ЧТО ПАМЯТИ МОДЕЛЬ ЗАНИМАЕТ БОЛЬШЕ, А НЕ
  // МЕНЬШЕ: сверх float-веса лежит ещё 1.125 байта на вес. Шаг даёт скорость
  // генерации, а не вместимость; чтобы модель в 4 млрд параметров поместилась
  // в память, float-веса надо не держать вовсе, а для этого нужна загрузка
  // сразу в квантованный вид — отдельная работа.
  int64_t pack_int8();
  int64_t pack_int4();

  // Пользуется ли прямой проход квантованным весом прямо сейчас. Адаптер LoRA
  // отключает его по той же причине, что и половинную разрядность: он живёт в
  // обычной разрядности, и складывать его с базой, посчитанной иначе, значило
  // бы получить третий результат, не равный ни одному из двух.
  bool uses_int8() const { return !int8_.values.empty() && !has_lora_; }

  // Квантует вес в четыре разряда (core/int4.h) для инференса и возвращает,
  // сколько байт заняла копия: 0.625 байта на вес. Копия рядом с float-весом, а
  // не вместо него, как у pack_int8, и по тем же причинам: даёт скорость, а не
  // вместимость. Заменяет восьмиразрядную копию, если она была: обе сразу
  // слой не держит, чтобы не было вопроса, какая из них считает.
  // В режиме kInt8Only float-веса нет, и квантовать в четыре разряда нечего.
  bool uses_int4() const { return !int4_.values.empty() && !has_lora_; }
  void drop_int4();

  // Объявляет квантованную копию недействительной. Зовётся всюду, где вес
  // может измениться.
  void drop_int8();

  // Объявляет копию половинной разрядности недействительной. Зовётся всюду,
  // где вес может измениться.
  void drop_half();

 private:
  autograd::Var forward_quantized_only(const autograd::Var& input) const;

  autograd::Var weight_;
  autograd::Var bias_;
  autograd::Var lora_a_;
  autograd::Var lora_b_;
  float lora_scale_ = 0.0f;
  bool has_lora_ = false;
  bool has_bias_ = false;
  // Только квантованный вес: float-матрицы нет, weight_ пуст. Форма логической
  // матрицы (вход, выход) хранится отдельно, потому что узнать её больше не
  // откуда.
  bool quantized_only_ = false;
  int64_t in_features_ = 0;
  int64_t out_features_ = 0;
  std::vector<Half> half_;
  Int8Weights int8_;
  Int4Weights int4_;
};

// Размножение голов ключей и значений для GQA.
//
// Вынесено из класса и открыто ради тестов: раскладка голов — это то место,
// где легко ошибиться незаметно. Обе возможные раскладки дают работающую
// модель, обученную с нуля, но соответствие между головами запросов и ключей
// у них разное.
//
// input: (batch, kv_heads, seq, head_dim) -> (batch, kv_heads * repeats, seq,
// head_dim), где голова запроса h пользуется головой ключей h / repeats.
autograd::Var repeat_kv(const autograd::Var& input, int64_t batch,
                        int64_t kv_heads, int64_t repeats, int64_t seq,
                        int64_t head_dim);

// Ключи и значения слоя внимания (batch, kv_heads, длина, head_dim) — то, что
// слои Gemma 3n с общим KV берут у слоя-источника. Ключи повёрнуты, значения
// нормированы, а длина — полная, вместе с кэшем.
struct SharedKv {
  autograd::Var keys;
  autograd::Var values;
  bool defined = false;
};

// Источники общего KV по виду внимания: со скользящим окном и без.
struct SharedKvSlots {
  SharedKv windowed;
  SharedKv full;
};

class Attention {
 public:
  Attention() {}
  // shares_kv — слой не считает ключи и значения, а берёт чужие (Gemma 3n):
  // проекций и нормировки ключа у него нет.
  Attention(const ModelConfig& config, Rng* rng,
            WeightStorage storage = WeightStorage::kFloat,
            bool shares_kv = false);

  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();

  // position_offset — абсолютная позиция первого запроса. При обучении нуль,
  // при генерации с KV-кэшем равен длине уже накопленного контекста.
  //
  // cache задаётся только при генерации: тогда input содержит лишь новые
  // позиции, а ключи и значения всех прошлых берутся из кэша. Градиент через
  // кэш не идёт, поэтому этот путь допустим только с выключенной лентой.
  //
  // mrope — позиции трёх осей M-RoPE для позиций этого вызова (см. nn/mrope.h);
  // без них слой считает обычный поворот, то есть текст. Нужен только при
  // config.mrope().
  //
  // reuse — чужие ключи и значения: тогда свои не считаются и в кэш не
  // пишутся. store — куда отдать свои (после кэша) для таких слоёв.
  autograd::Var forward(const autograd::Var& input, int64_t position_offset,
                        KvCache* cache = nullptr, int64_t layer = 0,
                        ForwardStats* stats = nullptr,
                        const MropePositions* mrope = nullptr,
                        const SharedKv* reuse = nullptr,
                        SharedKv* store = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);

  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

 private:
  autograd::Var split_heads(const autograd::Var& input, int64_t batch,
                            int64_t seq, int64_t heads) const;

  ModelConfig config_;
  Linear query_;
  Linear key_;
  Linear value_;
  Linear output_;
  // Масштабы нормировки запросов и ключей; существуют только при qk_norm.
  autograd::Var query_norm_;
  autograd::Var key_norm_;
  // Нормировка значений без обучаемого веса (Gemma 3n): единичный вес,
  // постоянный узел. Параметров у неё нет.
  autograd::Var value_norm_;
  bool shares_kv_ = false;
  // Стоки внимания, по скаляру на голову; существуют только при
  // attention_sinks. Пустой Var означает, что их нет — ядро softmax понимает
  // это само.
  autograd::Var sinks_;
  // Таблица частот поворота и множитель повёрнутой части.
  //
  // Считается один раз в конструкторе, а не на каждый прямой проход, и это не
  // микроэкономия: у YaRN в таблице логарифмы и возведение в степень на каждую
  // пару, а зовётся поворот дважды на слой на каждый токен. Пустая таблица
  // означает «растяжения нет» — тогда ядро считает частоту само, и результат
  // побитово тот же, что до появления растяжения.
  std::vector<double> rope_frequencies_;
  float rope_magnitude_ = 1.0f;
};

// FFN: либо SwiGLU, либо обычный двухматричный слой с GELU.
//
// У SwiGLU три матрицы: вентиль silu(gate(x)) умножается на up(x)
// поэлементно, то есть сеть сама решает, какие каналы пропустить дальше, а
// какие подавить, и решение зависит от входа. У варианта с GELU две матрицы и
// никакого вентиля — так было в исходном трансформере.
//
// Чтобы сравнение было о устройстве, а не о размере, ширину второго варианта
// берут в полтора раза больше: тогда числа параметров совпадают.
class Mlp {
 public:
  Mlp() {}
  // hidden — ширина скрытого слоя; ноль означает «взять config.ffn_hidden».
  // Явная ширина нужна разреженному FFN: эксперты там узкие, а общий эксперт
  // шириной со свой собственный, и обе ширины — поля конфигурации, не
  // совпадающие с ffn_hidden. То же сигнальное значение, что у полей
  // конфигурации с нулём.
  //
  // sparsity — доля разреженности активации вентиля (Gemma 3n): значения ниже
  // гауссова порога среднее + std * icdf(sparsity) обнуляются до GELU. Ноль —
  // порога нет.
  Mlp(const ModelConfig& config, Rng* rng, int64_t hidden = 0,
      WeightStorage storage = WeightStorage::kFloat, float sparsity = 0.0f);

  autograd::Var forward(const autograd::Var& input,
                        ForwardStats* stats = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);

  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();

  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

 private:
  // Есть ли вентиль: у SwiGLU и GeGLU да.
  bool gated() const { return kind_ != FfnKind::kGeluMlp; }

  FfnKind kind_ = FfnKind::kSwiGlu;
  float sparsity_ = 0.0f;
  float cutoff_multiplier_ = 0.0f;  // icdf(sparsity) нормального закона
  Linear gate_;  // существует только у вентильных видов
  Linear up_;
  Linear down_;
};

// Блок трансформера.
//
// Пре-нормировка: нормируется вход подслоя, а к результату прибавляется
// НЕнормированный остаток. Пост-нормировка: нормируется уже сумма.
//
// Порядок существен. При пост-нормировке нормировка стоит на пути остатка, и
// градиент на каждом слое проходит через неё. При пре-нормировке путь остатка
// от выхода до входа — чистое сложение, и градиент доходит до первого слоя без
// искажений. Насколько это важно на четырёх слоях — вопрос к замеру, а не к
// рассуждению.
// Внимание со скрытым представлением (MLA). Разбор идеи — у mla_kv_rank в
// ModelConfig.
//
// Прямой проход устроен так:
//
//   запрос:  q = q_up(norm(q_down(x)))  или  q = query(x)
//            делится по головам на часть без позиции и часть с позицией;
//   ключ:    (скрытое, с_позицией) = kv_down(x); скрытое проходит нормировку;
//            ключ с позицией ОДИН на все головы, поворачивается как и запрос;
//   кэш:     скрытое и ключ с позицией — это и есть содержимое кэша;
//   раскрытие: kv_up(скрытое) даёт на каждую голову ключ без позиции и
//   значение; оценка:  q_без_позиции · k_без_позиции + q_с_позицией ·
//   k_с_позицией; выход:   softmax(оценка * масштаб) * значения, затем выходная
//   проекция.
//
// Оценка записана двумя слагаемыми, а не склейкой каналов: результат тот же, а
// копировать ключ с позицией по головам не нужно.
//
// Дообучения адаптерами здесь нет: LoraConfig описывает проекции обычного
// внимания, и натягивать их имена на эти значило бы обещать то, чего не
// проверяли.
class LatentAttention {
 public:
  LatentAttention() {}
  LatentAttention(const ModelConfig& config, Rng* rng,
                  WeightStorage storage = WeightStorage::kFloat);

  // index_trace: если задан, а вес потери индексатора положителен и кэша нет,
  // слой добавляет в него потерю своего индексатора.
  autograd::Var forward(const autograd::Var& input, int64_t position_offset,
                        KvCache* cache = nullptr, int64_t layer = 0,
                        ForwardStats* stats = nullptr,
                        IndexTrace* index_trace = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);

  void freeze();
  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

  // Плотное внимание вместо выбора индексатором (разогрев индексатора).
  void set_dense(bool dense) { dense_ = dense; }

 private:
  // Потеря индексатора по основному вниманию. attention — вероятности
  // основного внимания (batch * heads, seq, key); selection — добавка
  // выбора (нуль/большое отрицательное) либо nullptr при плотном внимании.
  IndexRecord index_loss(const autograd::Var& input,
                         const autograd::Var& q_resid, const Tensor& attention,
                         const Tensor* selection, int64_t position_offset,
                         bool detailed) const;

  // Шаг генерации по кэшу БЕЗ раскрытия скрытого представления: матрица
  // раскрытия впитывается в запрос и в выход, и вместо ключей и значений всех
  // накопленных позиций (T * rank * heads * (nope + value) умножений на шаг)
  // считается T * heads * rank. Подробности — в реализации.
  autograd::Var attend_absorbed(const autograd::Var& q_nope,
                                const autograd::Var& q_rot,
                                const autograd::Var& latent_all,
                                const autograd::Var& k_rot_all,
                                int64_t position_offset,
                                const autograd::Var* index_bias,
                                ForwardStats* stats) const;

  // Индексатор DSA: какие из накопленных позиций видит каждый запрос.
  // Возвращает добавку к оценкам формы (batch * heads, seq, key_length): нуль у
  // выбранных позиций и большое отрицательное число у остальных. Ключи
  // индексатора идут в кэш, если он есть. Без градиента: выбор дискретен.
  Tensor index_selection(const autograd::Var& input,
                         const autograd::Var& q_resid, int64_t position_offset,
                         KvCache* cache, int64_t layer) const;

  ModelConfig config_;
  // Запрос идёт либо одной проекцией (query_), либо через сжатие
  // (q_down_, q_norm_, q_up_) — по mla_q_rank.
  Linear query_;
  Linear q_down_;
  Linear q_up_;
  autograd::Var q_norm_;
  Linear kv_down_;
  autograd::Var kv_norm_;
  Linear kv_up_;
  Linear output_;
  // Индексатор DSA (пусты без dsa_topk). Постоянные узлы, пока вес потери
  // индексатора нулевой; при положительном — обучаемые (см. dsa_loss_coef).
  // Сам выбор дискретен и градиента не пропускает: индексатор учит только
  // потеря KL.
  Linear index_q_;
  Linear index_k_;
  Linear index_weights_;
  autograd::Var index_norm_weight_;
  autograd::Var index_norm_bias_;
  bool dense_ = false;
  // Частоты поворота части с позицией: у неё своя ширина (mla_rope_dim), и
  // таблица считается для неё, а не для всей головы.
  std::vector<double> rope_frequencies_;
  float rope_magnitude_ = 1.0f;
};

// Линейное внимание с гейтовым дельта-правилом.
//
// Устройство: одна проекция отдаёт запрос, ключ и значение сразу, они вместе
// проходят причинную свёртку по времени с активацией, потом нормируются по L2
// и уходят в рекуррентность. Три отдельные проекции дают вентиль выхода,
// beta и распад.
//
// Размерности здесь СВОИ: голов значений может быть больше, чем голов ключей,
// и размерность головы не связана с размерностью головы обычного внимания.
// Разбор — в nn/config.h.
//
// Дообучения адаптерами у этого слоя нет: LoraConfig описывает проекции
// обычного внимания, и натягивать их имена на другие проекции значило бы
// обещать то, чего не проверяли.
class LinearAttention {
 public:
  LinearAttention() {}
  LinearAttention(const ModelConfig& config, Rng* rng,
                  WeightStorage storage = WeightStorage::kFloat);

  // state — состояние, с которого начинать; пустое означает нули. final_state,
  // если не nullptr, получает состояние после последней позиции. При обучении
  // оба не нужны: проход идёт по всей последовательности сразу.
  autograd::Var forward(const autograd::Var& input,
                        const LinearState& state = LinearState(),
                        LinearState* final_state = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);
  void freeze();
  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

 private:
  ModelConfig config_;
  Linear qkv_;  // запрос, ключ и значение одной проекцией
  Linear gate_;  // вентиль выхода, он же z у вентильной нормировки
  Linear beta_;  // по одному числу на голову значений
  Linear decay_;  // то же, под softplus
  Linear output_;
  autograd::Var conv_weight_;  // (ширина свёртки, окно)
  autograd::Var decay_bias_;  // сдвиг под softplus, по голове значений
  autograd::Var decay_log_;  // логарифм скорости забывания, по голове
  autograd::Var norm_weight_;  // вес вентильной нормировки
};

// Рекуррентный блок RG-LRU (Griffin, RecurrentGemma).
//
// Две ветви от одного входа. Ветвь y — линейная проекция и GELU. Ветвь x —
// линейная проекция, короткая причинная свёртка по времени (со свободным
// членом) и рекуррентность RG-LRU: состояние — вектор ширины lru_width, у
// каждого канала свой множитель забывания a, зависящий от входа через
// блочно-диагональный гейт. Выход — ветвь x, умноженная на ветвь y, и
// выходная проекция.
//
//   r = сигмоида(гейт_r(x))        i = сигмоида(гейт_i(x))
//   a = exp(-8 * r * softplus(p))  (p — обучаемый параметр на канал)
//   h[t] = a[t] * h[t-1] + sqrt(1 - a[t]^2) * (i[t] * x[t])
//
// Множитель sqrt(1 - a^2) держит дисперсию состояния: чем дольше помнится
// прошлое, тем меньше впускается нового. На первой позиции документа (позиция
// ноль) и то и другое сброшено: a = 0, множитель 1 — состояние равно входу.
// Гейты блочно-диагональные: каналы делятся на n_heads блоков, и каждый блок
// смешивает только свои каналы своей матрицей.
//
// Источник — modeling_recurrent_gemma.py (RecurrentGemmaRglru,
// RecurrentGemmaRecurrentBlock; прочитан). Дообучения адаптерами нет, как и у
// LinearAttention.
class RgLru {
 public:
  RgLru() {}
  RgLru(const ModelConfig& config, Rng* rng,
        WeightStorage storage = WeightStorage::kFloat);

  // position_offset нужен ради сброса: на позиции ноль состояние не
  // переносится. state и final_state — как у LinearAttention; recurrent здесь
  // (batch, ширина).
  autograd::Var forward(const autograd::Var& input, int64_t position_offset,
                        const LinearState& state = LinearState(),
                        LinearState* final_state = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);
  void freeze();
  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

 private:
  ModelConfig config_;
  Linear linear_y_;
  Linear linear_x_;
  Linear linear_out_;
  autograd::Var conv_weight_;  // (ширина, окно)
  autograd::Var conv_bias_;    // (ширина)
  // Гейты: (блоки, блок, блок), матрица «вход, выход» на каждый блок — так же
  // лежит у чужой реализации (baddbmm с весом (блоки, вход, выход)).
  autograd::Var input_gate_weight_;
  autograd::Var input_gate_bias_;  // (блоки, блок)
  autograd::Var recurrent_gate_weight_;
  autograd::Var recurrent_gate_bias_;
  autograd::Var recurrent_param_;  // (ширина)
};

// Разреженный FFN: роутер, эксперты и, если он есть, общий эксперт.
//
// Устройство. Роутер — это одна матрица (d_model, экспертов) без свободного
// члена. По её выходу берётся softmax по ВСЕМ экспертам, и только потом из
// полученных вероятностей выбираются k наибольших. Порядок именно такой, и он
// существен: softmax после выбора дал бы веса, в сумме равные единице всегда,
// а здесь сумма меньше единицы и тем меньше, чем больше экспертов осталось за
// бортом. Их softmax стоит до выбора (modeling_qwen3_moe.py:259-268), и
// поведение воспроизводится их, а не то, которое кажется разумным.
//
// Выход слоя — сумма выходов выбранных экспертов, взвешенная их
// вероятностями, плюс — при непустой ширине — выход общего эксперта,
// умноженный на сигмоиду его вентиля.
//
// Как считается. Токены, попавшие к одному эксперту, собираются в подматрицу
// (take_rows), эксперт считает только её, результат рассеивается обратно
// (combine_rows). Работы выходит столько, сколько у k плотных FFN, а не у
// всех экспертов, — в этом весь смысл устройства.
//
// Дообучения адаптерами здесь нет по той же причине, что и у линейного
// внимания: LoraConfig описывает проекции плотного FFN, и натягивать их имена
// на экспертов значило бы обещать то, чего не проверяли.
class MoeMlp {
 public:
  MoeMlp() {}
  MoeMlp(const ModelConfig& config, Rng* rng,
         WeightStorage storage = WeightStorage::kFloat);

  autograd::Var forward(const autograd::Var& input,
                        ForwardStats* stats = nullptr,
                        RouterTrace* trace = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);

  void freeze();
  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

  // Правило сдвига роутера по числам назначений за период (экспертов штук):
  // тот, кому токенов досталось меньше среднего, получает прибавку rate, тот,
  // кому больше, — убавку. Среднее — сумма назначений на число экспертов.
  // Ровно среднее не меняет сдвиг вовсе (знак нуля — нуль). Действует только
  // при сигмоидном роутере; иначе сдвига нет.
  void update_bias(const std::vector<float>& assignments, float rate);

 private:
  ModelConfig config_;
  Linear router_;
  // Сдвиг роутера на сигмоидах: вектор по экспертам, добавляется к оценкам
  // ТОЛЬКО при выборе. Это состояние, а не обучаемый вес: постоянный узел, до
  // которого градиент не идёт и которого оптимизатор не видит.
  autograd::Var bias_;
  std::vector<Mlp> experts_;
  // Общий эксперт и его вентиль существуют только при непустой ширине; вентиль
  // — только при moe_shared_gate.
  Mlp shared_;
  Linear shared_gate_;
};

// Добавки слоя Gemma 3n к обычному блоку: AltUp, LAuReL и вход по слою.
//
// Источник — modeling_gemma3n.py (Gemma3nTextAltUp, Gemma3nTextLaurelBlock и
// хвост Gemma3nTextDecoderLayer.forward; прочитаны).
//
// AltUp. Остаточный поток — altup_inputs векторов. predict даёт предсказание
// каждого потока: p[i] = h[i] + сумма по j из C[i][j] * h[j], где матрица C
// (altup_inputs x altup_inputs) считается из активного потока роутером
// (нормировка, множитель 1/d, проекция, tanh) и проекцией prediction_coefs.
// correct после слоя поправляет предсказания разностью между выходом слоя и
// предсказанием активного потока: c[i] = p[i] + (1 + k[i]) * (выход - p[0]),
// где k — проекция correction_coefs от тех же модальностей.
class Gemma3nLayer {
 public:
  Gemma3nLayer() {}
  Gemma3nLayer(const ModelConfig& config, Rng* rng);

  std::vector<autograd::Var> predict(
      const std::vector<autograd::Var>& streams) const;
  std::vector<autograd::Var> correct(
      const std::vector<autograd::Var>& predictions,
      const autograd::Var& activated) const;
  // Исправленный активный поток, умноженный на обучаемый масштаб.
  autograd::Var scale_output(const autograd::Var& corrected) const;
  // LAuReL: x + норма(правая(левая(x))).
  autograd::Var laurel(const autograd::Var& normed) const;
  // Вход по слою: gate -> GELU -> умножение на вход слоя -> проекция -> норма.
  autograd::Var per_layer(const autograd::Var& first,
                          const autograd::Var& per_layer_input) const;

  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);
  void freeze();

 private:
  autograd::Var modalities(const autograd::Var& x) const;

  ModelConfig config_;
  autograd::Var correct_output_scale_;
  Linear correction_;
  Linear prediction_;
  Linear router_;
  Norm router_norm_;
  Linear laurel_left_;
  Linear laurel_right_;
  Norm laurel_norm_;
  Linear input_gate_;
  Linear projection_;
  Norm post_norm_;
};

class Block {
 public:
  Block() {}
  // kind — чем слой смешивает позиции, sparse — разреженный ли у него FFN.
  // Оба передаются отдельно от конфигурации, потому что это свойства СЛОЯ, а
  // не модели: в разнородном стеке слои разные, а конфигурация одна.
  //
  // layer — номер слоя: от него зависят ширина FFN, разреженность активации и
  // общий KV у Gemma 3n.
  Block(const ModelConfig& config, LayerKind kind, bool sparse, Rng* rng,
        WeightStorage storage = WeightStorage::kFloat, int64_t layer = 0);

  // Слой Gemma 3n: потоки AltUp на входе и на выходе, а не один вектор.
  // per_layer_input — вход этого слоя размерности per_layer_dim; shared —
  // источники общего KV, общие на все слои одного прохода.
  void forward_streams(std::vector<autograd::Var>* streams,
                       const autograd::Var& per_layer_input,
                       int64_t position_offset, KvCache* cache, int64_t layer,
                       ForwardStats* stats, SharedKvSlots* shared) const;

  autograd::Var forward(const autograd::Var& input, int64_t position_offset,
                        KvCache* cache = nullptr, int64_t layer = 0,
                        ForwardStats* stats = nullptr,
                        RouterTrace* trace = nullptr,
                        const MropePositions* mrope = nullptr,
                        IndexTrace* index_trace = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out,
               Prepared prepared = Prepared::kRelease);

  // Плотное внимание у слоя с индексатором: разогрев индексатора.
  void set_dsa_dense(bool dense) { latent_attention_.set_dense(dense); }

  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();

  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

  // Правило сдвига роутера, см. MoeMlp::update_bias. Слой плотный — ничего не
  // делает, и ответ «разреженный ли он» вызывающему известен заранее.
  void update_router_bias(const std::vector<float>& assignments, float rate);
  bool sparse() const { return sparse_; }

 private:
  // Смешивание позиций: обычное внимание или линейное, по виду слоя.
  autograd::Var mix(const autograd::Var& input, int64_t position_offset,
                    KvCache* cache, int64_t layer, ForwardStats* stats,
                    const MropePositions* mrope, IndexTrace* index_trace) const;

  // FFN слоя: плотный или разреженный.
  autograd::Var feed_forward(const autograd::Var& input, ForwardStats* stats,
                             RouterTrace* trace) const;

  ModelConfig config_;
  LayerKind kind_ = LayerKind::kAttention;
  Norm attention_norm_;
  Norm mlp_norm_;
  // Вторые нормировки сэндвича: стоят ПОСЛЕ подслоя, до сложения с остатком.
  // Заводятся только при sandwich_norm; у остальных моделей остаются пустыми и
  // в параметры не попадают.
  Norm attention_post_norm_;
  Norm mlp_post_norm_;
  // Заведены оба, но веса получает только тот, чей вид выбран: у второго
  // проекции остаются пустыми и в параметры не попадают. Так проще, чем
  // указатель с владением, а памяти пустой слой не занимает.
  Attention attention_;
  LatentAttention latent_attention_;
  LinearAttention linear_attention_;
  RgLru rg_lru_;
  Gemma3nLayer gemma3n_;
  // Как и у смешивания позиций: заведены оба, веса получает только тот, чей
  // вид выбран для этого слоя.
  Mlp mlp_;
  MoeMlp moe_mlp_;
  bool sparse_ = false;
};

// Модуль предсказания нескольких токенов. Состав и порядок — у mtp_depth в
// ModelConfig. Вклад эмбеддинга и вклад предыдущего состояния — две матрицы
// d x d: сумма их результатов равна одной матрице d x 2d на склейке (у vLLM это
// eh_proj, эмбеддинг первым), а склейки как операции у нас нет.
struct MtpModule {
  Norm embed_norm;
  Norm hidden_norm;
  Linear from_embedding;
  Linear from_hidden;
  Block block;
  Norm out_norm;
};

class Model {
 public:
  Model(const ModelConfig& config, uint64_t seed,
        WeightStorage storage = WeightStorage::kFloat);

  // Хранятся ли большие матрицы только квантованными. См. WeightStorage.
  bool weights_quantized_only() const { return storage_is_quantized(storage_); }

  // Квантована ли таблица эмбеддингов (kInt8WithTable). Тогда float-таблицы нет
  // вовсе: строки на входе восстанавливаются из квантованного хранилища, а при
  // связанных эмбеддингах оно же служит выходной проекцией — второй копии нет.
  bool table_quantized() const {
    return storage_ == WeightStorage::kInt8WithTable;
  }

  // Строки таблицы для токенов: (batch, seq, d_model). Открыто, потому что в
  // режиме kInt8WithTable это не просто выборка строк, а восстановление, и
  // проверять его надо отдельно от остальной модели.
  autograd::Var embed(const std::vector<int32_t>& ids, int64_t batch,
                      int64_t seq) const;

  // Выходная проекция: из скрытого состояния в логиты словаря. Путей у неё
  // несколько — связанные эмбеддинги в нескольких раскладках, квантованная
  // таблица и отдельная голова, — а мягкий предел логитов нужен один и поверх
  // любого. Открыта ради проверки: порог числа строк у квантованной таблицы
  // живёт именно здесь, и изнутри модели его не видно.
  autograd::Var project_logits(const autograd::Var& hidden) const;

  const ModelConfig& config() const { return config_; }

  // Скрытое состояние основной модели ПОСЛЕ последней нормировки, до выходной
  // проекции: (batch, seq, d_model). Это и есть «предыдущее состояние» для
  // первого модуля MTP.
  autograd::Var hidden_states(const std::vector<int32_t>& ids, int64_t batch,
                              int64_t seq, int64_t position_offset = 0,
                              KvCache* cache = nullptr,
                              ForwardStats* stats = nullptr,
                              RouterTrace* trace = nullptr,
                              const MropePositions* mrope = nullptr,
                              IndexTrace* index_trace = nullptr) const;

  // Разогрев индексатора DSA: внимание плотное, а потеря — одна потеря
  // индексатора (языковая в сумму не входит). Основная модель при этом не
  // получает градиента вовсе: входы индексатора от её графа отрезаны. Выбирать
  // параметры для оптимизатора надо через indexer_parameters(). Требует
  // dsa_loss_coef > 0.
  void set_dsa_warmup(bool warmup);
  bool dsa_warmup() const { return dsa_warmup_; }

  // Параметры индексаторов (имена содержат «.indexer.»): то, что учит разогрев
  // и вторая стадия.
  std::vector<NamedParameter> indexer_parameters();

  // Выходная проекция с мягким пределом логитов, если он задан: то, что стоит
  // между скрытым состоянием и логитами и у основной модели, и у модулей MTP.
  autograd::Var output_logits(const autograd::Var& hidden) const;

  // Модуль MTP номер depth (с единицы). previous — скрытое состояние
  // предыдущей глубины, ids — токены, чьи эмбеддинги подмешиваются: в позиции
  // i это токен, стоящий в тексте на depth позиций правее позиции, о которой
  // говорит previous. Обе величины одной длины seq; результат — скрытое
  // состояние этой глубины после нормировки, (batch, seq, d_model).
  // Вызывающий отвечает за выравнивание: именно оно — главное место ошибки.
  //
  // position_offset и cache нужны только генерации: модуль ведёт СВОЙ кэш
  // (слот n_layers + depth - 1 общего KvCache) и считает позиции от его длины,
  // которая не равна длине основного кэша. Без них — как при обучении, с нуля.
  autograd::Var mtp_hidden(int64_t depth, const autograd::Var& previous,
                           const std::vector<int32_t>& ids, int64_t batch,
                           int64_t seq, int64_t position_offset = 0,
                           KvCache* cache = nullptr,
                           IndexTrace* index_trace = nullptr) const;

  // ids — batch * seq идентификаторов в порядке (батч, позиция).
  // Возвращает логиты формы (batch, seq, vocab).
  autograd::Var forward(const std::vector<int32_t>& ids, int64_t batch,
                        int64_t seq, int64_t position_offset = 0,
                        KvCache* cache = nullptr, ForwardStats* stats = nullptr,
                        RouterTrace* trace = nullptr,
                        const MropePositions* mrope = nullptr) const;

  // Логиты только последней позиции — то, что нужно генерации. Форма
  // (batch, vocab).
  autograd::Var forward_last(const std::vector<int32_t>& ids, int64_t batch,
                             int64_t seq, int64_t position_offset = 0,
                             KvCache* cache = nullptr,
                             const MropePositions* mrope = nullptr) const;

  // Потери на предсказании следующего токена: каждая позиция предсказывает
  // следующую, последняя отбрасывается — ей нечего предсказывать.
  autograd::Var loss(const std::vector<int32_t>& ids, int64_t batch,
                     int64_t seq, ForwardStats* stats = nullptr) const;

  // Все параметры: и обучаемые, и замороженные. Чекпоинту нужны все.
  //
  // У модели kInt8Only отказывает: float-весов у неё нет, и отдавать наружу на
  // изменение нечего. Для неё есть weight_slots().
  std::vector<NamedParameter> parameters();

  // То же, но с квантованными слотами: у слота либо value, либо quantized. Это
  // вход загрузчиков — чекпоинта и импорта чужой модели. Подготовленные для
  // инференса копии объявляет недействительными ровно как parameters(): слот
  // отдаётся на изменение.
  //
  // После записи в слоты загрузчик обязан вызвать finish_loading().
  std::vector<NamedParameter> weight_slots();

  // Достраивает то, что получается из загруженных весов: у модели kInt8Only при
  // связанных эмбеддингах — квантованную выходную проекцию из таблицы. У
  // обычной модели ничего не делает.
  void finish_loading();

  int64_t parameter_count();

  // Сколько байт занимают веса в памяти прямо сейчас: float-параметры отдельно,
  // квантованные матрицы отдельно. Нужно замеру вместимости — той цели, ради
  // которой режим kInt8Only и заведён. Копии для инференса (половинная,
  // квантованная рядом с float) сюда НЕ входят: это счёт самих весов.
  struct WeightBytes {
    int64_t float_bytes = 0;
    int64_t quantized_bytes = 0;
  };
  WeightBytes weight_bytes();

  // Сколько байт занимают копии ТАБЛИЦЫ ЭМБЕДДИНГОВ, подготовленные для
  // инференса: переложенная float и половинная. Это не веса, а их дубликаты, и
  // у модели kInt8Only эта величина обязана оставаться нулём — вторая
  // float-копия таблицы была бы ровно той памятью, ради экономии которой режим
  // заведён.
  int64_t prepared_table_bytes() const;

  // Только те, до которых доходит градиент. Оптимизатор берёт их: заводить
  // моменты Адама на замороженный вес — чистая трата памяти.
  std::vector<NamedParameter> trainable_parameters();
  int64_t trainable_parameter_count();

  // Переводит модель в режим дообучения адаптерами: базовые веса
  // замораживаются, на выбранные проекции навешиваются адаптеры.
  void enable_lora(const LoraConfig& config);

  // Вплавляет все адаптеры в базовые веса.
  void merge_lora();

  // Применяет правило сдвига роутера (moe_bias_rate) к числам назначений,
  // накопленным обучающими проходами с прошлого вызова, и обнуляет накопленное.
  // Зовётся тренером после шага оптимизатора. Ничего не делает, если сдвиг не
  // обновляется (moe_bias_rate = 0) или накоплений нет.
  //
  // Накопление идёт внутри loss() и только при включённом градиенте: проход по
  // проверочной выборке или вывод сдвиг не двигают. Это единственное место, где
  // loss() меняет состояние модели, и оно названо отдельной функцией именно
  // ради этого.
  void apply_router_bias_update();

  // Переводит веса всех линейных слоёв в половинную разрядность для инференса.
  //
  // Действует только на прямой проход без градиента: обучение после этого
  // идёт как прежде, в обычной разрядности. Так и задумано — по замеру
  // сходимости веса в половинной разрядности обучение выдерживает хуже, чем
  // активации, и эталонная копия в fp32 нужна всё равно.
  //
  // При связанных эмбеддингах таблица токенов работает и выходной проекцией,
  // причём транспонированной. Транспонированная копия готовится здесь же, один
  // раз: gemm_half_b транспонирования не умеет, а при однократной подготовке
  // проще переложить, чем учить.
  void pack_half();
  int64_t pack_int8();
  int64_t pack_int4();

  // Подготовка к инференсу в обычной разрядности.
  //
  // Нужна из-за связанных эмбеддингов. Выходная проекция при них — это та же
  // таблица токенов, только транспонированная, а умножение на транспонированную
  // матрицу проходит через упаковку с перестановкой. Упаковка эта не
  // кэшируется и делается заново на каждый токен: для пресета small это
  // перекладывание двенадцати мегабайт на каждое слово.
  //
  // Замер на x86, форма выходной проекции, m = 1:
  //
  //   nano  128 x 1024    0.023 мс -> 0.061 мс   2.6 раза
  //   tiny  256 x 4096    0.074 мс -> 0.777 мс  10.5 раза
  //   small 384 x 8192    0.232 мс -> 2.521 мс  10.9 раза
  //
  // Здесь таблица перекладывается один раз. Численно это ничего не меняет —
  // упаковка переставляет значения, но порядок накопления по глубине у обоих
  // путей один и тот же, и результаты совпадают побитово. Проверено.
  //
  // Расход — ещё одна таблица эмбеддингов в памяти. Поэтому вызывать явно, а
  // не втихую при первом проходе: обучению это не нужно, а памяти стоит.
  //
  // Выигрыш машинно-зависим, и это стоит знать. На x86 генерация пресета tiny
  // ускорилась вдвое (453 -> 907 токенов/с), на Raspberry Pi 5 — ни на сколько
  // (20.2 -> 20.6 у small), а у nano там вышло на восемь процентов хуже.
  //
  // Причина в том, что у упаковки с перестановкой есть второе свойство: она
  // дорога, но после неё ядро читает панель ПОДРЯД. Готовая транспонированная
  // таблица упаковку убирает — и ядро читает матрицу с шагом в целую строку,
  // до 32 килобайт. На x86 разница между «подряд» и «с шагом» невелика, и
  // экономия на упаковке побеждает; на ARM шаг дорог, и размен обнуляется.
  //
  // Это не повод убирать подготовку: побитово результат тот же, на одной
  // машине выигрыш большой, на другой его нет. Но правильное решение лежит
  // дальше — хранить таблицу сразу в раскладке упакованной панели, и тогда не
  // будет ни перекладывания на каждый токен, ни чтения с шагом.
  void prepare_inference();

 private:
  // Общий обход параметров. Наружу он уходит двумя дверями: parameters(), где
  // ссылки отдаются на изменение, и подсчёт, где они только читаются, — отсюда
  // и признак.
  std::vector<NamedParameter> collect_parameters(Prepared prepared);

  ModelConfig config_;
  WeightStorage storage_ = WeightStorage::kFloat;
  autograd::Var token_embedding_;
  autograd::Var position_embedding_;  // только при обучаемых позициях
  std::vector<Block> blocks_;
  // Модули MTP; пусто при mtp_depth = 0.
  std::vector<MtpModule> mtp_;
  // Числа назначений экспертам по разреженным слоям (по порядку слоёв),
  // накопленные обучающими проходами. Изменяемое, потому что loss() — const, а
  // накапливать надо в нём: так тренеру не нужно знать про след роутера.
  mutable std::vector<std::vector<float>> pending_loads_;
  // Разогрев индексатора DSA: потеря модели — одна потеря индексатора.
  bool dsa_warmup_ = false;
  Norm final_norm_;
  Linear lm_head_;  // не используется при связанных эмбеддингах

  // Gemma 3n: таблица входов по слоям (словарь, n_layers * per_layer_dim),
  // проекция обычного эмбеддинга в тот же вид, вес её нормировки и проекции
  // потоков AltUp на входе и на выходе (по altup_inputs - 1 штуке).
  autograd::Var per_layer_table_;
  Linear per_layer_projection_;
  autograd::Var per_layer_norm_;
  std::vector<Linear> altup_in_;
  std::vector<Linear> altup_out_;

  // Прямой проход слоёв Gemma 3n: потоки AltUp вместо одного вектора.
  autograd::Var hidden_states_gemma3n(const std::vector<int32_t>& ids,
                                      int64_t batch, int64_t seq,
                                      int64_t position_offset, KvCache* cache,
                                      ForwardStats* stats) const;

  // Таблица эмбеддингов, уложенная транспонированной и в половинной
  // разрядности: d_model строк, vocab столбцов. Пуста, пока pack_half не
  // вызван или эмбеддинги не связаны.
  std::vector<Half> half_embedding_transposed_;

  // Таблица эмбеддингов, квантованная для выходной проекции. Строка таблицы
  // здесь — это СТОЛБЕЦ выходного веса, поэтому квантуется она без
  // перекладывания: столбец за столбцом подряд по глубине — это ровно то, как
  // лежит квантованный вес. Пуста, пока pack_int8 не вызван или эмбеддинги не
  // связаны.
  Int8Weights int8_embedding_;
  Int4Weights int4_embedding_;

  // Таблица эмбеддингов в режиме kInt8WithTable: строка таблицы — столбец
  // хранилища (глубина d_model, ширина — словарь). Она же выходная проекция при
  // связанных эмбеддингах. В отличие от int8_embedding_, это САМИ ВЕСА, а не
  // подготовленная копия, и обход слотов её не сбрасывает.
  Int8Weights token_table_;

  // Она же в обычной разрядности. Не определена, пока prepare_inference не
  // вызван или эмбеддинги не связаны.
  autograd::Var embedding_transposed_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_MODEL_H_
