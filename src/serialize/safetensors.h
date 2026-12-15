// Чтение safetensors — формата, в котором сегодня выкладывают веса моделей.
//
// Устройство файла предельно простое, и в этом его смысл. Прежние форматы
// (pickle у PyTorch) при загрузке выполняли произвольный код: чтобы прочитать
// чужие веса, приходилось доверять чужому файлу. Здесь читать нечего, кроме
// чисел:
//
//   8 байт      длина заголовка, little-endian
//   заголовок   JSON: имя тензора -> {dtype, shape, data_offsets}
//   данные      тензоры подряд, смещения считаются от конца заголовка
//
// Никакого сжатия, никакого выравнивания внутри, никакого порядка: тензоры
// лежат в том порядке, в каком их записали.
//
// Большие модели выкладывают НЕСКОЛЬКИМИ файлами, а рядом кладут индекс
// model.safetensors.index.json вида {"metadata": {...}, "weight_map": {имя
// тензора -> имя файла}}. Имена файлов там короткие, без каталога: их пишет
// os.path.basename (transformers/modeling_utils.py:3619). Набор таких файлов
// читается как один — различие видно только в том, из какого файла взят
// тензор.
//
// Что здесь проверяется сверх разбора: что смещения не выходят за файл, что
// длина куска отвечает форме и типу, и что куски не налезают друг на друга.
// Пропустить любую из этих проверок значит прочитать соседний тензор вместо
// нужного и получить модель, которая работает и выдаёт связный мусор — самая
// дорогая в отладке разновидность ошибки.

#ifndef LLM_SERIALIZE_SAFETENSORS_H_
#define LLM_SERIALIZE_SAFETENSORS_H_

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/int4.h"
#include "core/tensor.h"

namespace llm {
namespace serialize {

// Типы, которые встречаются в файлах языковых моделей. Всё остальное —
// отказ с указанием типа: молча прочитать int8 как float значит получить
// мусор вместо весов.
enum class SafeDtype {
  kF32,
  kF16,
  kBf16,
  // float8_e4m3fn: один байт на значение, формат E4M3 без бесконечности (см.
  // core/fp8.h). Сам по себе число без масштаба; блочные масштабы лежат в
  // отдельных тензорах (у DeepSeek — <имя>_scale_inv), и применять их — дело
  // читателя модели, а не этого файла.
  kF8E4M3,
  // int32: упакованные веса GPTQ и AWQ. Читаются только как целые
  // (read_int32): через float они потеряли бы биты выше двадцать четвёртого.
  kI32,
};

struct SafeTensorEntry {
  std::string name;
  SafeDtype dtype = SafeDtype::kF32;
  std::vector<int64_t> shape;
  // Смещения от начала области данных СВОЕГО файла, а не от начала файла и
  // не от начала набора.
  uint64_t begin = 0;
  uint64_t end = 0;
  // Номер файла в files(). У одиночного файла всегда ноль.
  std::size_t file = 0;
  // Вычисляемый тензор (см. SafeTensors::with_replaced): в файле его нет.
  bool synthetic = false;

  // Число элементов: произведение формы.
  int64_t numel() const;
};

// Читает заголовки, но НЕ данные: сами тензоры достаются из файла по одному,
// когда их просят.
//
// Прежде файл читался целиком, и для одиночного файла это было допустимо.
// С несколькими файлами — уже нет: пик вышел бы равен сумме всех частей, и
// сверх него ещё столько же под веса в одинарной точности, в которую они
// переписываются. Чтение по требованию снимает и то, и другое: в памяти
// одновременно живёт один тензор, а не вся модель дважды.
//
// Цена — открытие файла на каждый тензор. Их сотни, и рядом с копированием
// мегабайтов это ничего не стоит.
class SafeTensors {
 public:
  // Один файл.
  static SafeTensors load(const std::string& path);

  // Набор файлов по индексу. Файлы берутся рядом с самим индексом, и имя из
  // weight_map обязано быть простым именем: значение с косой чертой или «..»
  // заставило бы нас открыть файл вне каталога модели, а весь смысл этого
  // формата в том, что чужому файлу не нужно доверять.
  static SafeTensors load_sharded(const std::string& index_path);

  // Копия набора с переименованными тензорами: данные остаются в тех же
  // файлах, меняются только имена. Нужна читателю файлов, где текстовая
  // часть лежит под приставкой (model.language_model. у моделей с
  // изображениями). Два тензора, получивших одно имя, — отказ: какой из двух
  // настоящий, решать не нам.
  SafeTensors with_names(
      const std::function<std::string(const std::string&)>& rename) const;

  // Вычисляемый тензор: имя, форма (float) и способ получить значение. Нужен
  // квантованным форматам: вместо упакованных qweight/qzeros/scales читатель
  // модели видит обычную матрицу `<имя>.weight`.
  struct Synthetic {
    std::string name;
    std::vector<int64_t> shape;
    std::function<Tensor()> make;
    // Необязательно: сразу count строк, начиная с first (для матриц, которые
    // умеют отдавать строки без целого тензора, — таблица эмбеддингов GGUF).
    std::function<Tensor(int64_t, int64_t)> make_rows;
    // Необязательно: те же строки, но уже в четырёх разрядах (core/int4.h) —
    // столбцы хранилища глубины «число столбцов матрицы». Есть у тензоров,
    // которые в файле и так лежат блоками того же устройства (Q4_0 в GGUF):
    // загрузчику в q4 их не нужно разворачивать в float и квантовать заново.
    std::function<Int4Weights(int64_t, int64_t)> make_q4_rows;
  };

  // Набор из одних вычисляемых тензоров: файла за ним нет.
  static SafeTensors from_synthetic(const std::string& label,
                                    const std::vector<Synthetic>& added);

  // Копия набора, где перечисленные тензоры скрыты, а перечисленные вычисляемые
  // добавлены. Скрытый тензор по-прежнему доступен самим вычисляемым (они
  // захватывают исходный набор). Отказ, если скрываемого нет или имя
  // вычисляемого уже занято.
  SafeTensors with_replaced(const std::vector<std::string>& hidden,
                            const std::vector<Synthetic>& added) const;

  // Целочисленный тензор (I32) как есть, по элементам в порядке файла.
  std::vector<int32_t> read_int32(const std::string& name) const;

  // Файлы, из которых собран набор, в том порядке, в каком они открывались.
  const std::vector<std::string>& files() const { return paths_; }

  const std::vector<SafeTensorEntry>& entries() const { return entries_; }
  std::size_t size() const { return entries_.size(); }

  // Есть ли тензор с таким именем в наборе (линейный поиск по заголовкам).
  bool has(const std::string& name) const;

  // Тип тензора в файле. Нужен читателю модели, которому от него зависит,
  // применять ли блочные масштабы.
  SafeDtype dtype(const std::string& name) const;

  // Имена всех тензоров — для сообщения об ошибке, когда нужного нет.
  std::vector<std::string> names() const;

  // Читает тензор по имени, преобразуя к float32.
  //
  // Форма берётся из файла. Одномерные и двумерные тензоры — всё, что бывает
  // в трансформере без свёрток, но ограничения на ранг здесь нет.
  Tensor read(const std::string& name) const;

  // Читает count строк двумерного тензора, начиная с first_row, как матрицу
  // (count, столбцов). Тем же преобразованием к float32, что и read, поэтому
  // склейка порций побитово равна read целиком. Нужна загрузке в квантованный
  // слот: таблица эмбеддингов не обязана жить в памяти float целиком.
  Tensor read_rows(const std::string& name, int64_t first_row,
                   int64_t count) const;

  // Есть ли у тензора готовые четырёхразрядные строки (см. Synthetic).
  bool has_q4_rows(const std::string& name) const;

  // count строк с first_row, как столбцы четырёхразрядного хранилища глубины
  // «число столбцов матрицы». Отказ, если has_q4_rows(name) ложно.
  Int4Weights read_q4_rows(const std::string& name, int64_t first_row,
                           int64_t count) const;

  // Метаданные из поля __metadata__, если оно есть. Туда кладут формат
  // («pt») и иногда происхождение модели; для загрузки не нужны, но в
  // сообщении об ошибке помогают понять, что за файл подсунули.
  const std::vector<std::pair<std::string, std::string>>& metadata() const {
    return metadata_;
  }

 private:
  // Где в файле начинаются данные и сколько их. Нужно обоим: и проверке
  // смещений при разборе заголовка, и чтению тензора потом.
  struct Source {
    uint64_t data_begin = 0;
    uint64_t data_bytes = 0;
  };

  // Разбирает заголовок одного файла и добавляет его тензоры к набору.
  void append_file(const std::string& path);

  // Запись о тензоре по имени; нет такого — исключение с первыми восемью
  // именами из файла.
  const SafeTensorEntry& entry(const std::string& name) const;

  // Читает count значений тензора, начиная с first-го, в destination как float.
  // Общее тело read и read_rows: преобразование dtype и проверка обрыва файла
  // живут в одном месте.
  void fill(const SafeTensorEntry& found, int64_t first, int64_t count,
            float* destination) const;

  // Чем набор называть в сообщениях: путь одиночного файла либо путь индекса.
  std::string label_;
  std::vector<std::string> paths_;
  std::vector<Source> sources_;
  std::vector<SafeTensorEntry> entries_;
  std::vector<std::pair<std::string, std::string>> metadata_;
  // Вычисляемые тензоры по именам; их записи в entries_ помечены synthetic.
  std::map<std::string, std::function<Tensor()>> makers_;
  std::map<std::string, std::function<Tensor(int64_t, int64_t)>> row_makers_;
  std::map<std::string, std::function<Int4Weights(int64_t, int64_t)>>
      q4_makers_;
};

// Преобразования половинной точности. Вынесены наружу ради тестов: ошибка
// здесь портит все веса разом и притом незаметно — числа остаются
// правдоподобными.
// bfloat16 -> float: старшие 16 бит float32, расширение без округления.
float bf16_to_float(uint16_t bits);
// IEEE half -> float, включая субнормальные, бесконечности и NaN.
float f16_to_float(uint16_t bits);

// Размер одного элемента типа в файле в байтах.
std::size_t dtype_size(SafeDtype dtype);
// Имя типа, как оно написано в заголовке файла (для сообщений об ошибках).
const char* dtype_name(SafeDtype dtype);

}  // namespace serialize
}  // namespace llm

#endif  // LLM_SERIALIZE_SAFETENSORS_H_
