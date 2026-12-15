#include "serialize/safetensors.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#include "core/check.h"
#include "core/fp8.h"
#include "serialize/json.h"

namespace llm {
namespace serialize {
namespace {

// Предел на длину заголовка. Заголовок — это список тензоров; даже у модели с
// тысячами тензоров он не доходит до мегабайта. Проверка нужна не от жадности,
// а чтобы поданный по ошибке чужой файл не заставил выделить память по
// случайным восьми байтам.
const uint64_t kMaxHeaderBytes = 64u * 1024u * 1024u;

bool machine_is_little_endian() {
  const uint32_t probe = 1;
  unsigned char bytes[4];
  std::memcpy(bytes, &probe, sizeof(probe));
  return bytes[0] == 1;
}

uint64_t read_u64_le(const char* bytes) {
  uint64_t value = 0;
  for (int i = 7; i >= 0; --i) {
    value = (value << 8) |
            static_cast<uint64_t>(static_cast<unsigned char>(bytes[i]));
  }
  return value;
}

SafeDtype parse_dtype(const std::string& name, const std::string& tensor) {
  if (name == "F32") {
    return SafeDtype::kF32;
  }
  if (name == "F16") {
    return SafeDtype::kF16;
  }
  if (name == "BF16") {
    return SafeDtype::kBf16;
  }
  if (name == "F8_E4M3") {
    return SafeDtype::kF8E4M3;
  }
  if (name == "I32") {
    return SafeDtype::kI32;
  }
  // Отдельным сообщением, а не общим «не поддерживается»: увидеть, что веса
  // лежат в I8 или F8_E5M2, — это сразу понять, что модель квантованная иначе,
  // а не гадать, почему файл не читается.
  LLM_CHECK_MSG(false, "тензор " << tensor << ": тип " << name
                                 << " не поддерживается, нужен F32, F16, "
                                    "BF16, F8_E4M3 или I32");
  return SafeDtype::kF32;
}

}  // namespace

std::size_t dtype_size(SafeDtype dtype) {
  if (dtype == SafeDtype::kF8E4M3) {
    return 1u;
  }
  return dtype == SafeDtype::kF32 || dtype == SafeDtype::kI32 ? 4u : 2u;
}

const char* dtype_name(SafeDtype dtype) {
  switch (dtype) {
    case SafeDtype::kF32:
      return "F32";
    case SafeDtype::kF16:
      return "F16";
    case SafeDtype::kBf16:
      return "BF16";
    case SafeDtype::kF8E4M3:
      return "F8_E4M3";
    case SafeDtype::kI32:
      return "I32";
  }
  return "?";
}

float bf16_to_float(uint16_t bits) {
  // bfloat16 — это старшие шестнадцать бит float32, и больше ничего. Ни
  // бесконечности, ни нули, ни NaN особого обращения не требуют: у них те же
  // поля, только мантисса короче.
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

float f16_to_float(uint16_t bits) {
  // IEEE half: знак 1 бит, порядок 5, мантисса 10. Смещение порядка 15
  // против 127 у float32, отсюда +112 в нормальном случае.
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exponent = (static_cast<uint32_t>(bits) >> 10) & 0x1Fu;
  const uint32_t mantissa = static_cast<uint32_t>(bits) & 0x3FFu;

  uint32_t wide = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      wide = sign;  // ±0
    } else {
      // Субнормальное половинной точности — вполне нормальное в одинарной:
      // разряда хватает. Нормализация сдвигает мантиссу до неявной единицы,
      // уменьшая порядок на каждый шаг.
      uint32_t normalized_exponent = 127u - 15u + 1u;
      uint32_t normalized_mantissa = mantissa;
      while ((normalized_mantissa & 0x400u) == 0) {
        normalized_mantissa <<= 1;
        --normalized_exponent;
      }
      normalized_mantissa &= 0x3FFu;
      wide = sign | (normalized_exponent << 23) | (normalized_mantissa << 13);
    }
  } else if (exponent == 0x1Fu) {
    wide = sign | 0x7F800000u | (mantissa << 13);  // бесконечность или NaN
  } else {
    wide = sign | ((exponent + 112u) << 23) | (mantissa << 13);
  }

  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

int64_t SafeTensorEntry::numel() const {
  int64_t total = 1;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    total *= shape[i];
  }
  return total;
}

namespace {

// Простое имя файла: без каталогов и без возврата наверх. Индекс — чужой
// файл, и имя вида "../../etc/passwd" заставило бы нас открыть что угодно.
// Весь смысл safetensors в том, что чужому файлу доверять не нужно, и
// проверять здесь дешевле, чем объяснять потом.
bool is_plain_file_name(const std::string& name) {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  return name.find('/') == std::string::npos &&
         name.find('\\') == std::string::npos;
}

std::string directory_of(const std::string& path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

}  // namespace

void SafeTensors::append_file(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);

  char length_bytes[8];
  file.read(length_bytes, 8);
  LLM_CHECK_MSG(file.gcount() == 8,
                path << " короче восьми байт — это не safetensors");
  const uint64_t header_bytes = read_u64_le(length_bytes);
  LLM_CHECK_MSG(header_bytes <= kMaxHeaderBytes,
                path << ": заголовок объявлен длиной " << header_bytes
                     << " байт — это не похоже на safetensors");

  std::string header(static_cast<std::size_t>(header_bytes), '\0');
  if (header_bytes != 0) {
    file.read(&header[0], static_cast<std::streamsize>(header_bytes));
    LLM_CHECK_MSG(static_cast<uint64_t>(file.gcount()) == header_bytes,
                  path << ": файл оборвался на заголовке");
  }

  // Область данных — весь остаток файла. Сами данные не читаются: нужны
  // только её начало и длина, начало — чтобы потом искать тензор, длина —
  // чтобы проверить смещения.
  const std::streampos data_begin = file.tellg();
  file.seekg(0, std::ios::end);
  const std::streampos data_end = file.tellg();
  LLM_CHECK_MSG(data_begin >= 0 && data_end >= data_begin,
                path << ": не удалось измерить длину файла");

  Source source;
  source.data_begin = static_cast<uint64_t>(data_begin);
  source.data_bytes = static_cast<uint64_t>(data_end - data_begin);
  const std::size_t index = sources_.size();
  sources_.push_back(source);
  paths_.push_back(path);

  const JsonDocument document = JsonDocument::parse(header);
  const JsonValue root = document.root();
  LLM_CHECK_MSG(root.is_object(), path << ": заголовок не объект");

  const std::size_t first_entry = entries_.size();
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string name = root.key_at(i);
    const JsonValue value = root.value_at(i);

    if (name == "__metadata__") {
      LLM_CHECK_MSG(value.is_object(), path << ": __metadata__ не объект");
      for (std::size_t j = 0; j < value.size(); ++j) {
        const JsonValue item = value.value_at(j);
        if (item.is_string()) {
          metadata_.push_back(std::make_pair(value.key_at(j), item.text()));
        }
      }
      continue;
    }

    LLM_CHECK_MSG(value.is_object(),
                  path << ": описание тензора " << name << " не объект");

    // Одно имя в двух файлах — испорченный набор. Взять любой из двух значило
    // бы молча выбрать, какой весами считать, а разойтись они могут как
    // угодно.
    LLM_CHECK_MSG(!has(name), "тензор " << name << " есть и в " << path
                                        << ", и в другом файле набора");

    SafeTensorEntry entry;
    entry.name = name;
    entry.file = index;
    entry.dtype = parse_dtype(value.field("dtype").text(), name);

    const JsonValue shape = value.field("shape");
    LLM_CHECK_MSG(shape.is_array(),
                  path << ": форма тензора " << name << " не массив");
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
      const int64_t extent = shape.at(axis).integer();
      LLM_CHECK_MSG(extent >= 0,
                    path << ": отрицательная размерность у " << name);
      entry.shape.push_back(extent);
    }

    const JsonValue offsets = value.field("data_offsets");
    LLM_CHECK_MSG(
        offsets.is_array() && offsets.size() == 2,
        path << ": data_offsets у " << name << " должны быть парой чисел");
    const int64_t begin = offsets.at(0).integer();
    const int64_t end = offsets.at(1).integer();
    LLM_CHECK_MSG(begin >= 0 && end >= begin,
                  path << ": испорченные смещения у " << name);
    entry.begin = static_cast<uint64_t>(begin);
    entry.end = static_cast<uint64_t>(end);

    // Три проверки, без которых чтение даёт связный мусор вместо отказа:
    // кусок обязан лежать внутри СВОЕГО файла и по длине отвечать форме и
    // типу.
    LLM_CHECK_MSG(entry.end <= source.data_bytes,
                  path << ": тензор " << name << " выходит за конец файла ("
                       << entry.end << " > " << source.data_bytes << ")");
    const uint64_t expected =
        static_cast<uint64_t>(entry.numel()) * dtype_size(entry.dtype);
    LLM_CHECK_MSG(entry.end - entry.begin == expected,
                  path << ": у тензора " << name << " кусок в "
                       << (entry.end - entry.begin) << " байт, а форма и тип "
                       << dtype_name(entry.dtype) << " требуют " << expected);

    entries_.push_back(entry);
  }

  // Перекрытие кусков стандарт запрещает, и проверить это дёшево. Заголовок,
  // в котором два тензора указывают на одну память, — верный признак, что файл
  // собран неправильно, и узнать об этом лучше сразу. Сравниваются только
  // тензоры одного файла: смещения у каждого файла свои.
  std::vector<const SafeTensorEntry*> ordered;
  for (std::size_t i = first_entry; i < entries_.size(); ++i) {
    if (entries_[i].end > entries_[i].begin) {
      ordered.push_back(&entries_[i]);
    }
  }
  std::sort(ordered.begin(), ordered.end(),
            [](const SafeTensorEntry* a, const SafeTensorEntry* b) {
              return a->begin < b->begin;
            });
  for (std::size_t i = 1; i < ordered.size(); ++i) {
    LLM_CHECK_MSG(ordered[i]->begin >= ordered[i - 1]->end,
                  path << ": тензоры " << ordered[i - 1]->name << " и "
                       << ordered[i]->name << " перекрываются");
  }
}

SafeTensors SafeTensors::load(const std::string& path) {
  LLM_CHECK_MSG(machine_is_little_endian(),
                "safetensors — формат little-endian, а машина другая; "
                "преобразование не написано намеренно, чтобы не выдавать "
                "непроверенный результат за верный");

  SafeTensors result;
  result.label_ = path;
  result.append_file(path);
  return result;
}

SafeTensors SafeTensors::load_sharded(const std::string& index_path) {
  LLM_CHECK_MSG(machine_is_little_endian(),
                "safetensors — формат little-endian, а машина другая; "
                "преобразование не написано намеренно, чтобы не выдавать "
                "непроверенный результат за верный");

  std::ifstream index(index_path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(index.good(), "не удалось открыть " << index_path);
  std::ostringstream buffer;
  buffer << index.rdbuf();

  const JsonDocument document = JsonDocument::parse(buffer.str());
  const JsonValue root = document.root();
  LLM_CHECK_MSG(root.is_object(), index_path << ": индекс не объект");
  const JsonValue map = root.field("weight_map");
  LLM_CHECK_MSG(map.is_object(), index_path << ": weight_map не объект");
  LLM_CHECK_MSG(map.size() > 0, index_path << ": weight_map пуст");

  // Поле metadata индекса сознательно не проверяется. Там лежит, среди
  // прочего, total_size, и сверить его было бы заманчиво — но пишет его
  // huggingface_hub, чей исходник я не читал, а разные их же сценарии
  // преобразования считают это число по-разному (где-то как сумму
  // numel * размер типа, где-то как число параметров на два). Отказ по
  // несовпадению отверг бы исправные файлы, а проверки, которые на самом
  // деле защищают от чтения мусора, — смещения, длины и перекрытия — идут
  // по каждому файлу и от этого числа не зависят.

  SafeTensors result;
  result.label_ = index_path;
  const std::string directory = directory_of(index_path);

  // Файлы открываются в порядке первого появления, и каждый один раз.
  std::vector<std::string> wanted;
  for (std::size_t i = 0; i < map.size(); ++i) {
    const JsonValue value = map.value_at(i);
    LLM_CHECK_MSG(value.is_string(), index_path << ": в weight_map у тензора "
                                                << map.key_at(i)
                                                << " не имя файла");
    const std::string name = value.text();
    LLM_CHECK_MSG(is_plain_file_name(name),
                  index_path << ": в weight_map указан файл \"" << name
                             << "\" — ждали простое имя рядом с индексом");
    if (std::find(wanted.begin(), wanted.end(), name) == wanted.end()) {
      wanted.push_back(name);
    }
  }
  for (std::size_t i = 0; i < wanted.size(); ++i) {
    result.append_file(directory + wanted[i]);
  }

  // Индекс сверяется с файлами в обе стороны: каждый обещанный тензор обязан
  // найтись, и найтись ИМЕННО в том файле, который обещан. Второе важнее, чем
  // кажется: разойдясь, индекс и файлы дали бы чтение не того тензора, а имя
  // при этом совпало бы.
  for (std::size_t i = 0; i < map.size(); ++i) {
    const std::string name = map.key_at(i);
    LLM_CHECK_MSG(result.has(name), index_path << ": тензор " << name
                                               << " обещан индексом, но ни в "
                                                  "одном файле его нет");
    const std::string promised = directory + map.value_at(i).text();
    const std::string actual = result.paths_[result.entry(name).file];
    LLM_CHECK_MSG(actual == promised, index_path << ": тензор " << name
                                                 << " обещан в " << promised
                                                 << ", а лежит в " << actual);
  }

  return result;
}

SafeDtype SafeTensors::dtype(const std::string& name) const {
  return entry(name).dtype;
}

SafeTensors SafeTensors::with_names(
    const std::function<std::string(const std::string&)>& rename) const {
  SafeTensors copy = *this;
  copy.makers_.clear();
  copy.row_makers_.clear();
  copy.q4_makers_.clear();
  for (std::size_t i = 0; i < copy.entries_.size(); ++i) {
    copy.entries_[i].name = rename(entries_[i].name);
    const std::map<std::string, std::function<Tensor()>>::const_iterator made =
        makers_.find(entries_[i].name);
    if (made != makers_.end()) {
      copy.makers_[copy.entries_[i].name] = made->second;
    }
    const std::map<std::string,
                   std::function<Tensor(int64_t, int64_t)>>::const_iterator
        rows_made = row_makers_.find(entries_[i].name);
    if (rows_made != row_makers_.end()) {
      copy.row_makers_[copy.entries_[i].name] = rows_made->second;
    }
    const std::map<std::string,
                   std::function<Int4Weights(int64_t, int64_t)>>::const_iterator
        q4_made = q4_makers_.find(entries_[i].name);
    if (q4_made != q4_makers_.end()) {
      copy.q4_makers_[copy.entries_[i].name] = q4_made->second;
    }
  }
  for (std::size_t i = 0; i < copy.entries_.size(); ++i) {
    for (std::size_t j = i + 1; j < copy.entries_.size(); ++j) {
      LLM_CHECK_MSG(copy.entries_[i].name != copy.entries_[j].name,
                    label_ << ": после переименования тензоры \""
                           << entries_[i].name << "\" и \"" << entries_[j].name
                           << "\" названы одинаково \"" << copy.entries_[i].name
                           << "\"");
    }
  }
  return copy;
}

bool SafeTensors::has(const std::string& name) const {
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    if (entries_[i].name == name) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> SafeTensors::names() const {
  std::vector<std::string> result;
  result.reserve(entries_.size());
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    result.push_back(entries_[i].name);
  }
  return result;
}

const SafeTensorEntry& SafeTensors::entry(const std::string& name) const {
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    if (entries_[i].name == name) {
      return entries_[i];
    }
  }
  // Имя тензора — первое, что расходится между реализациями, поэтому в
  // сообщении полезно видеть, что в файле есть на самом деле. Всё перечислять
  // незачем: у большой модели это сотни строк.
  std::ostringstream available;
  for (std::size_t i = 0; i < entries_.size() && i < 8; ++i) {
    available << (i == 0 ? "" : ", ") << entries_[i].name;
  }
  if (entries_.size() > 8) {
    available << ", ... (всего " << entries_.size() << ")";
  }
  LLM_CHECK_MSG(false, "в " << label_ << " нет тензора " << name
                            << "; есть: " << available.str());
  return entries_[0];
}

void SafeTensors::fill(const SafeTensorEntry& found, int64_t first,
                       int64_t count, float* destination) const {
  if (count == 0) {
    // У пустого тензора и указатель на данные, и смещение в файле могут быть
    // любыми, и читать нечего. Прежде здесь была ловушка с memcpy от нулевого
    // указателя, которую поймал санитайзер.
    return;
  }

  LLM_CHECK_MSG(found.dtype != SafeDtype::kI32,
                "тензор " << found.name
                          << " целочисленный (I32): float-значение потеряло бы "
                             "биты, читать его надо через read_int32");
  const std::string& path = paths_[found.file];
  const Source& source = sources_[found.file];
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  const int64_t element_bytes = static_cast<int64_t>(dtype_size(found.dtype));
  file.seekg(static_cast<std::streamoff>(source.data_begin + found.begin +
                                         first * element_bytes));
  LLM_CHECK_MSG(file.good(),
                path << ": не удалось перейти к тензору " << found.name);

  if (found.dtype == SafeDtype::kF32) {
    // Прямо в тензор, без промежуточного буфера. Прежде здесь был memcpy из
    // файла, прочитанного целиком, и к нему стояла оговорка про выравнивание:
    // кусок в файле выровнен быть не обязан, поэтому приводить его указатель
    // к float нельзя. Чтение в готовую память этот вопрос снимает вовсе —
    // istream::read принимает char*, а память тензора выровнена под float.
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
    file.read(reinterpret_cast<char*>(destination),
              static_cast<std::streamsize>(bytes));
    LLM_CHECK_MSG(static_cast<std::size_t>(file.gcount()) == bytes,
                  path << ": файл оборвался на тензоре " << found.name);
    return;
  }

  if (found.dtype == SafeDtype::kF8E4M3) {
    // По байту на значение, кусками по той же причине, что и половинная
    // точность ниже. Преобразование точное: каждое значение E4M3 есть float.
    const int64_t kChunkBytes = 1 << 16;
    std::vector<unsigned char> raw(static_cast<std::size_t>(kChunkBytes));
    int64_t done = 0;
    while (done < count) {
      const int64_t take = std::min(kChunkBytes, count - done);
      file.read(reinterpret_cast<char*>(raw.data()),
                static_cast<std::streamsize>(take));
      LLM_CHECK_MSG(file.gcount() == take,
                    path << ": файл оборвался на тензоре " << found.name);
      for (int64_t i = 0; i < take; ++i) {
        destination[done + i] =
            from_fp8(raw[static_cast<std::size_t>(i)], kFp8E4M3);
      }
      done += take;
    }
    return;
  }

  // Половинная точность читается кусками: иначе под сырые байты понадобился
  // бы буфер размером во весь тензор, а у таблицы эмбеддингов большой модели
  // это гигабайты — ровно та память, ради экономии которой чтение и сделано
  // по требованию.
  const int64_t kChunkValues = 1 << 16;
  std::vector<char> buffer(static_cast<std::size_t>(kChunkValues) * 2);
  int64_t done = 0;
  while (done < count) {
    const int64_t take = std::min(kChunkValues, count - done);
    const std::size_t bytes = static_cast<std::size_t>(take) * 2;
    file.read(buffer.data(), static_cast<std::streamsize>(bytes));
    LLM_CHECK_MSG(static_cast<std::size_t>(file.gcount()) == bytes,
                  path << ": файл оборвался на тензоре " << found.name);
    for (int64_t i = 0; i < take; ++i) {
      uint16_t bits;
      std::memcpy(&bits, buffer.data() + i * 2, sizeof(bits));
      destination[done + i] = found.dtype == SafeDtype::kF16
                                  ? f16_to_float(bits)
                                  : bf16_to_float(bits);
    }
    done += take;
  }
}

std::vector<int32_t> SafeTensors::read_int32(const std::string& name) const {
  const SafeTensorEntry& found = entry(name);
  LLM_CHECK_MSG(found.dtype == SafeDtype::kI32 && !found.synthetic,
                "тензор " << name << " не I32");
  const int64_t count = found.numel();
  std::vector<int32_t> out(static_cast<std::size_t>(count));
  if (count == 0) {
    return out;
  }
  const Source& source = sources_[found.file];
  std::ifstream file(paths_[found.file].c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << paths_[found.file]);
  file.seekg(static_cast<std::streamoff>(source.data_begin + found.begin));
  const std::size_t bytes = static_cast<std::size_t>(count) * 4;
  // Порядок байт файла — младший первым; читается побайтно, а не приведением
  // указателя: кусок в файле выровнен быть не обязан.
  std::vector<unsigned char> raw(bytes);
  file.read(reinterpret_cast<char*>(raw.data()),
            static_cast<std::streamsize>(bytes));
  LLM_CHECK_MSG(static_cast<std::size_t>(file.gcount()) == bytes,
                paths_[found.file] << ": файл оборвался на тензоре " << name);
  for (int64_t i = 0; i < count; ++i) {
    const uint32_t value =
        static_cast<uint32_t>(raw[static_cast<std::size_t>(4 * i)]) |
        (static_cast<uint32_t>(raw[static_cast<std::size_t>(4 * i + 1)]) << 8) |
        (static_cast<uint32_t>(raw[static_cast<std::size_t>(4 * i + 2)])
         << 16) |
        (static_cast<uint32_t>(raw[static_cast<std::size_t>(4 * i + 3)]) << 24);
    out[static_cast<std::size_t>(i)] = static_cast<int32_t>(value);
  }
  return out;
}

SafeTensors SafeTensors::with_replaced(
    const std::vector<std::string>& hidden,
    const std::vector<Synthetic>& added) const {
  SafeTensors copy = *this;
  for (std::size_t i = 0; i < hidden.size(); ++i) {
    bool found = false;
    for (std::size_t j = 0; j < copy.entries_.size(); ++j) {
      if (copy.entries_[j].name == hidden[i]) {
        copy.entries_.erase(copy.entries_.begin() +
                            static_cast<std::ptrdiff_t>(j));
        found = true;
        break;
      }
    }
    LLM_CHECK_MSG(found,
                  label_ << ": скрываемого тензора " << hidden[i] << " нет");
  }
  for (std::size_t i = 0; i < added.size(); ++i) {
    LLM_CHECK_MSG(!copy.has(added[i].name),
                  label_ << ": имя " << added[i].name << " уже занято");
    SafeTensorEntry made;
    made.name = added[i].name;
    made.dtype = SafeDtype::kF32;
    made.shape = added[i].shape;
    made.synthetic = true;
    copy.entries_.push_back(made);
    copy.makers_[added[i].name] = added[i].make;
    // Строчные читатели скрытого тензора с тем же именем к новому не относятся.
    copy.row_makers_.erase(added[i].name);
    copy.q4_makers_.erase(added[i].name);
    if (added[i].make_rows) {
      copy.row_makers_[added[i].name] = added[i].make_rows;
    }
    if (added[i].make_q4_rows) {
      copy.q4_makers_[added[i].name] = added[i].make_q4_rows;
    }
  }
  return copy;
}

SafeTensors SafeTensors::from_synthetic(const std::string& label,
                                        const std::vector<Synthetic>& added) {
  SafeTensors empty;
  empty.label_ = label;
  return empty.with_replaced({}, added);
}

Tensor SafeTensors::read(const std::string& name) const {
  const std::map<std::string, std::function<Tensor()>>::const_iterator made =
      makers_.find(name);
  if (made != makers_.end()) {
    return made->second();
  }
  const SafeTensorEntry& found = entry(name);
  Tensor out = Tensor::uninitialized(Shape(found.shape));
  fill(found, 0, found.numel(), out.data());
  return out;
}

bool SafeTensors::has_q4_rows(const std::string& name) const {
  return q4_makers_.find(name) != q4_makers_.end();
}

Int4Weights SafeTensors::read_q4_rows(const std::string& name,
                                      int64_t first_row, int64_t count) const {
  const SafeTensorEntry& found = entry(name);
  const std::map<std::string,
                 std::function<Int4Weights(int64_t, int64_t)>>::const_iterator
      maker = q4_makers_.find(name);
  LLM_CHECK_MSG(maker != q4_makers_.end(),
                "у тензора " << name << " нет готовых четырёхразрядных строк");
  LLM_CHECK_MSG(found.shape.size() == 2 && first_row >= 0 && count >= 0 &&
                    first_row + count <= found.shape[0],
                "тензор " << name << ": строки вне матрицы");
  return maker->second(first_row, count);
}

Tensor SafeTensors::read_rows(const std::string& name, int64_t first_row,
                              int64_t count) const {
  const SafeTensorEntry& found = entry(name);
  if (found.synthetic) {
    const std::map<std::string,
                   std::function<Tensor(int64_t, int64_t)>>::const_iterator
        rows_maker = row_makers_.find(name);
    if (rows_maker != row_makers_.end()) {
      LLM_CHECK_MSG(found.shape.size() == 2 && first_row >= 0 && count >= 0 &&
                        first_row + count <= found.shape[0],
                    "тензор " << name << ": строки вне матрицы");
      return rows_maker->second(first_row, count);
    }
    // Вычисляемый тензор целиком, затем нужные строки: порционного пути у него
    // нет, и память, в которую он целиком уложился бы, тратится ровно на одну
    // матрицу.
    const Tensor whole = read(name);
    LLM_CHECK_MSG(whole.rank() == 2 && first_row >= 0 && count >= 0 &&
                      first_row + count <= whole.dim(0),
                  "тензор " << name << ": строки вне матрицы");
    return whole.slice(0, first_row, count).contiguous();
  }
  LLM_CHECK_MSG(found.shape.size() == 2,
                "тензор " << name << " не матрица: читать строки нельзя");
  const int64_t rows = found.shape[0];
  const int64_t columns = found.shape[1];
  LLM_CHECK_MSG(first_row >= 0 && count >= 0 && first_row + count <= rows,
                "тензор " << name << ": строки [" << first_row << ", "
                          << first_row + count << ") вне 0.." << rows);
  Tensor out = Tensor::uninitialized(Shape({count, columns}));
  fill(found, first_row * columns, count * columns, out.data());
  return out;
}

}  // namespace serialize
}  // namespace llm
