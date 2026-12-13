// Чтение safetensors.
//
// Файлы для проверок собираются прямо здесь, байт за байтом. Так проверяется
// не только чтение правильного файла, но и отказ от испорченного — а именно
// это главное: тензор, прочитанный по неверному смещению, даёт не ошибку, а
// правдоподобные числа.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "serialize/safetensors.h"
#include "testing.h"

using llm::serialize::SafeTensors;

namespace {

// Путь во временном каталоге. Имя включает номер, чтобы тесты не мешали друг
// другу, если однажды пойдут не по очереди.
std::string temp_path(int number) {
  return "/tmp/llm_safetensors_test_" + std::to_string(number) + ".bin";
}

void write_file(const std::string& path, const std::string& header,
                const std::string& data) {
  std::ofstream file(path.c_str(), std::ios::binary);
  const uint64_t length = header.size();
  char bytes[8];
  for (int i = 0; i < 8; ++i) {
    bytes[i] = static_cast<char>((length >> (8 * i)) & 0xFFu);
  }
  file.write(bytes, 8);
  file.write(header.data(), static_cast<std::streamsize>(header.size()));
  file.write(data.data(), static_cast<std::streamsize>(data.size()));
}

std::string float_bytes(const std::vector<float>& values) {
  std::string out(values.size() * sizeof(float), '\0');
  if (!values.empty()) {
    std::memcpy(&out[0], values.data(), out.size());
  }
  return out;
}

std::string u16_bytes(const std::vector<uint16_t>& values) {
  std::string out(values.size() * 2, '\0');
  for (std::size_t i = 0; i < values.size(); ++i) {
    out[2 * i] = static_cast<char>(values[i] & 0xFFu);
    out[2 * i + 1] = static_cast<char>((values[i] >> 8) & 0xFFu);
  }
  return out;
}

}  // namespace

LLM_TEST(Safetensors, ReadsFloat32) {
  const std::string path = temp_path(1);
  const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  write_file(path,
             "{\"weight\":{\"dtype\":\"F32\",\"shape\":[2,3],"
             "\"data_offsets\":[0,24]}}",
             float_bytes(values));

  const SafeTensors file = SafeTensors::load(path);
  LLM_CHECK_EQ(file.size(), static_cast<std::size_t>(1));
  LLM_CHECK(file.has("weight"));
  LLM_CHECK(!file.has("bias"));

  const llm::Tensor tensor = file.read("weight");
  LLM_CHECK_EQ(tensor.rank(), 2);
  LLM_CHECK_EQ(tensor.dim(0), static_cast<int64_t>(2));
  LLM_CHECK_EQ(tensor.dim(1), static_cast<int64_t>(3));
  for (int64_t row = 0; row < 2; ++row) {
    for (int64_t column = 0; column < 3; ++column) {
      LLM_EXPECT_NEAR(tensor(row, column),
                      static_cast<double>(
                          values[static_cast<std::size_t>(row * 3 + column)]),
                      0.0);
    }
  }
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, ReadsSeveralTensorsAndMetadata) {
  const std::string path = temp_path(2);
  const std::vector<float> values = {1.0f, 2.0f, 3.0f};
  write_file(path,
             "{\"__metadata__\":{\"format\":\"pt\"},"
             "\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
             "\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}",
             float_bytes(values));

  const SafeTensors file = SafeTensors::load(path);
  // __metadata__ не тензор и в список попасть не должен.
  LLM_CHECK_EQ(file.size(), static_cast<std::size_t>(2));
  LLM_CHECK_EQ(file.metadata().size(), static_cast<std::size_t>(1));
  LLM_CHECK_EQ(file.metadata()[0].first, std::string("format"));
  LLM_CHECK_EQ(file.metadata()[0].second, std::string("pt"));

  LLM_EXPECT_NEAR(file.read("a")(1), 2.0, 0.0);
  LLM_EXPECT_NEAR(file.read("b")(0), 3.0, 0.0);
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, Bf16IsTopHalfOfFloat32) {
  // bfloat16 — это ровно старшие шестнадцать бит float32. Проверка на
  // известных величинах, а не на круговом преобразовании: иначе ошибка,
  // симметричная в обе стороны, осталась бы незамеченной.
  LLM_EXPECT_NEAR(llm::serialize::bf16_to_float(0x3F80), 1.0, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::bf16_to_float(0xBF80), -1.0, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::bf16_to_float(0x0000), 0.0, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::bf16_to_float(0x4049), 3.140625, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::bf16_to_float(0x4000), 2.0, 0.0);

  // Бесконечность обязана остаться бесконечностью: у весов её быть не должно,
  // но если она там есть, лучше это увидеть, чем получить большое число.
  LLM_CHECK(std::isinf(llm::serialize::bf16_to_float(0x7F80)));
  LLM_CHECK(std::isnan(llm::serialize::bf16_to_float(0x7FC0)));
}

LLM_TEST(Safetensors, F16KnownValues) {
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0x3C00), 1.0, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0xC000), -2.0, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0x0000), 0.0, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0x3555), 0.333251953125, 0.0);

  // Наименьшее нормальное: 2^-14.
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0x0400), 6.103515625e-05, 0.0);

  // Субнормальные — отдельная ветвь, и именно её легче всего написать
  // неправильно: в half они денормализованы, а в float вполне нормальны.
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0x0200), 3.0517578125e-05, 0.0);
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0x0001), 5.9604644775390625e-08,
                  0.0);
  LLM_EXPECT_NEAR(llm::serialize::f16_to_float(0x8001), -5.9604644775390625e-08,
                  0.0);

  LLM_CHECK(std::isinf(llm::serialize::f16_to_float(0x7C00)));
  LLM_CHECK(std::isnan(llm::serialize::f16_to_float(0x7E00)));
}

LLM_TEST(Safetensors, ReadsHalfPrecisionTensors) {
  const std::string path = temp_path(3);
  write_file(path,
             "{\"h\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]},"
             "\"b\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[4,8]}}",
             u16_bytes({0x3C00, 0xC000, 0x3F80, 0x4000}));

  const SafeTensors file = SafeTensors::load(path);
  const llm::Tensor half = file.read("h");
  LLM_EXPECT_NEAR(half(0), 1.0, 0.0);
  LLM_EXPECT_NEAR(half(1), -2.0, 0.0);

  const llm::Tensor brain = file.read("b");
  LLM_EXPECT_NEAR(brain(0), 1.0, 0.0);
  LLM_EXPECT_NEAR(brain(1), 2.0, 0.0);
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, RejectsLengthNotMatchingShape) {
  // Самая опасная разновидность порчи: заголовок разбирается, форма
  // правдоподобна, но кусок другого размера. Без проверки прочиталась бы
  // соседняя память.
  const std::string path = temp_path(4);
  write_file(path,
             "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,3],"
             "\"data_offsets\":[0,20]}}",
             float_bytes({1.0f, 2.0f, 3.0f, 4.0f, 5.0f}));
  LLM_EXPECT_THROWS(SafeTensors::load(path));
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, RejectsOffsetsPastEnd) {
  const std::string path = temp_path(5);
  write_file(path,
             "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],"
             "\"data_offsets\":[0,16]}}",
             float_bytes({1.0f, 2.0f}));
  LLM_EXPECT_THROWS(SafeTensors::load(path));
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, RejectsOverlappingTensors) {
  const std::string path = temp_path(6);
  write_file(path,
             "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
             "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}",
             float_bytes({1.0f, 2.0f, 3.0f}));
  LLM_EXPECT_THROWS(SafeTensors::load(path));
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, RejectsUnsupportedDtype) {
  // Квантованная модель обязана отвергаться с внятным сообщением, а не
  // читаться как попало.
  const std::string path = temp_path(7);
  write_file(path,
             "{\"w\":{\"dtype\":\"I8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
             std::string(4, '\x01'));
  LLM_EXPECT_THROWS(SafeTensors::load(path));
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, RejectsNonsenseFiles) {
  const std::string path = temp_path(8);

  // Слишком короткий файл.
  {
    std::ofstream file(path.c_str(), std::ios::binary);
    file.write("abc", 3);
  }
  LLM_EXPECT_THROWS(SafeTensors::load(path));

  // Длина заголовка правдоподобна, а самого заголовка нет.
  {
    std::ofstream file(path.c_str(), std::ios::binary);
    const char bytes[8] = {0x40, 0, 0, 0, 0, 0, 0, 0};
    file.write(bytes, 8);
  }
  LLM_EXPECT_THROWS(SafeTensors::load(path));

  // Заголовок не JSON.
  write_file(path, "не json", std::string());
  LLM_EXPECT_THROWS(SafeTensors::load(path));

  // Заголовок — JSON, но не объект.
  write_file(path, "[1,2,3]", std::string());
  LLM_EXPECT_THROWS(SafeTensors::load(path));

  // Нет обязательного поля.
  write_file(path, "{\"w\":{\"dtype\":\"F32\",\"shape\":[1]}}",
             float_bytes({1.0f}));
  LLM_EXPECT_THROWS(SafeTensors::load(path));

  std::remove(path.c_str());
  LLM_EXPECT_THROWS(SafeTensors::load("/tmp/этого файла нет.bin"));
}

LLM_TEST(Safetensors, MissingTensorNamesWhatIsThere) {
  // Имена тензоров — первое, что расходится между реализациями. Сообщение
  // обязано показывать, что в файле есть на самом деле, иначе отладка
  // превращается в угадывание.
  const std::string path = temp_path(9);
  write_file(path,
             "{\"model.embed_tokens.weight\":{\"dtype\":\"F32\","
             "\"shape\":[1],\"data_offsets\":[0,4]}}",
             float_bytes({1.0f}));
  const SafeTensors file = SafeTensors::load(path);

  bool threw = false;
  try {
    file.read("embed_tokens.weight");
  } catch (const llm::CheckFailure& error) {
    threw = true;
    const std::string message = error.what();
    LLM_CHECK(message.find("model.embed_tokens.weight") != std::string::npos);
  }
  LLM_CHECK(threw);
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, EmptyTensorIsAllowed) {
  // Нулевая размерность законна и встречается: так выглядит, например,
  // отсутствующий свободный член, записанный на всякий случай.
  const std::string path = temp_path(10);
  write_file(path,
             "{\"w\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}",
             std::string());
  const SafeTensors file = SafeTensors::load(path);
  LLM_CHECK_EQ(file.read("w").dim(0), static_cast<int64_t>(0));
  std::remove(path.c_str());
}

namespace {

// Части набора кладутся прямо в /tmp, а не в отдельный каталог: имя файла в
// индексе — простое, и каталог у индекса с частями получается один и тот же.
// Создавать каталог стандартными средствами C++14 нечем, а заводить для этого
// системный вызов ради теста не стоит.
std::string shard_path(const std::string& name) { return "/tmp/" + name; }

void write_index(const std::string& path, const std::string& weight_map) {
  std::ofstream file(path.c_str(), std::ios::binary);
  const std::string text =
      "{\"metadata\":{\"total_size\":48},\"weight_map\":" + weight_map + "}";
  file.write(text.data(), static_cast<std::streamsize>(text.size()));
}

}  // namespace

LLM_TEST(Safetensors, ReadsSetOfFilesByIndex) {
  // Две части с ОДИНАКОВОЙ раскладкой и разными числами. Так проверяется не
  // только то, что набор собрался, но и то, что тензор читается из своего
  // файла: при путанице смещения совпали бы, формы совпали бы, а числа
  // оказались бы чужими — и правдоподобными.
  const std::string first = shard_path("llm_set_part_a.safetensors");
  const std::string second = shard_path("llm_set_part_b.safetensors");
  const std::string index = shard_path("llm_set.index.json");

  const std::string header =
      "{\"left\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
      "\"right\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,16]}}";
  const std::string other =
      "{\"third\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
      "\"fourth\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,16]}}";
  write_file(first, header, float_bytes({1.0f, 2.0f, 3.0f, 4.0f}));
  write_file(second, other, float_bytes({10.0f, 20.0f, 30.0f, 40.0f}));
  write_index(index,
              "{\"left\":\"llm_set_part_a.safetensors\","
              "\"right\":\"llm_set_part_a.safetensors\","
              "\"third\":\"llm_set_part_b.safetensors\","
              "\"fourth\":\"llm_set_part_b.safetensors\"}");

  const SafeTensors set = SafeTensors::load_sharded(index);
  LLM_CHECK_EQ(set.files().size(), static_cast<std::size_t>(2));
  LLM_CHECK_EQ(set.size(), static_cast<std::size_t>(4));
  LLM_CHECK(set.has("left"));
  LLM_CHECK(set.has("fourth"));
  LLM_CHECK(!set.has("fifth"));

  LLM_EXPECT_NEAR(set.read("left")(0), 1.0, 0.0);
  LLM_EXPECT_NEAR(set.read("left")(1), 2.0, 0.0);
  LLM_EXPECT_NEAR(set.read("right")(0), 3.0, 0.0);
  // Тензор второй части лежит по тем же смещениям, что "left" в первой:
  // чтение не из того файла дало бы здесь 1 и 2.
  LLM_EXPECT_NEAR(set.read("third")(0), 10.0, 0.0);
  LLM_EXPECT_NEAR(set.read("third")(1), 20.0, 0.0);
  LLM_EXPECT_NEAR(set.read("fourth")(1), 40.0, 0.0);

  std::remove(first.c_str());
  std::remove(second.c_str());
  std::remove(index.c_str());
}

LLM_TEST(Safetensors, RejectsIndexThatDisagreesWithTheFiles) {
  const std::string first = shard_path("llm_bad_part_a.safetensors");
  const std::string second = shard_path("llm_bad_part_b.safetensors");
  const std::string index = shard_path("llm_bad.index.json");
  write_file(first,
             "{\"alpha\":{\"dtype\":\"F32\",\"shape\":[2],"
             "\"data_offsets\":[0,8]}}",
             float_bytes({1.0f, 2.0f}));
  write_file(second,
             "{\"beta\":{\"dtype\":\"F32\",\"shape\":[2],"
             "\"data_offsets\":[0,8]}}",
             float_bytes({3.0f, 4.0f}));

  // Сторож непустоты: верный индекс обязан читаться, иначе отказы ниже
  // срабатывали бы по любой причине.
  write_index(index,
              "{\"alpha\":\"llm_bad_part_a.safetensors\","
              "\"beta\":\"llm_bad_part_b.safetensors\"}");
  SafeTensors::load_sharded(index);

  // Индекс врёт о том, в каком файле тензор. Самое опасное расхождение:
  // имя нашлось бы, и прочитался бы не тот тензор.
  write_index(index,
              "{\"alpha\":\"llm_bad_part_b.safetensors\","
              "\"beta\":\"llm_bad_part_a.safetensors\"}");
  LLM_EXPECT_THROWS(SafeTensors::load_sharded(index));

  // Индекс обещает тензор, которого нет ни в одном файле.
  write_index(index,
              "{\"alpha\":\"llm_bad_part_a.safetensors\","
              "\"gamma\":\"llm_bad_part_b.safetensors\"}");
  LLM_EXPECT_THROWS(SafeTensors::load_sharded(index));

  // Имя файла с путём: нас заставляют открыть файл вне каталога модели.
  //
  // Путь выбран так, что он СУЩЕСТВУЕТ: "/tmp/" плюс "../tmp/..." ведёт к тому
  // же файлу. Иначе отказ случился бы просто потому, что файла нет, и проверка
  // имени оставалась бы непроверенной — первая версия этого теста ровно так и
  // проходила, а снятие проверки имени ничего не роняло.
  write_index(index, "{\"alpha\":\"../tmp/llm_bad_part_a.safetensors\"}");
  LLM_EXPECT_THROWS(SafeTensors::load_sharded(index));

  // Пустой weight_map и отсутствие weight_map вовсе.
  write_index(index, "{}");
  LLM_EXPECT_THROWS(SafeTensors::load_sharded(index));
  {
    std::ofstream file(index.c_str(), std::ios::binary);
    const std::string text = "{\"metadata\":{}}";
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
  }
  LLM_EXPECT_THROWS(SafeTensors::load_sharded(index));

  std::remove(first.c_str());
  std::remove(second.c_str());
  std::remove(index.c_str());
}

LLM_TEST(Safetensors, RejectsOneNameInTwoFiles) {
  // Одно имя в двух частях — испорченный набор. Взять любое из двух значило бы
  // молча решить, что считать весами, а разойтись они могут как угодно.
  //
  // Набор устроен так, чтобы неверен был ТОЛЬКО повтор: индекс согласован с
  // файлами, каждый обещанный тензор лежит там, где обещан, и обе части
  // открываются. Первая версия этого теста обещала индексом тензор, которого
  // в файле не было, и падала на сверке индекса — то есть проверяла не то, и
  // снятие проверки на повтор проходило молча.
  const std::string first = shard_path("llm_dup_part_a.safetensors");
  const std::string second = shard_path("llm_dup_part_b.safetensors");
  const std::string index = shard_path("llm_dup.index.json");
  write_file(first,
             "{\"same\":{\"dtype\":\"F32\",\"shape\":[2],"
             "\"data_offsets\":[0,8]}}",
             float_bytes({1.0f, 2.0f}));
  // Во второй части то же имя И ещё одно, которым индекс её и затягивает.
  write_file(second,
             "{\"same\":{\"dtype\":\"F32\",\"shape\":[2],"
             "\"data_offsets\":[0,8]},"
             "\"extra\":{\"dtype\":\"F32\",\"shape\":[2],"
             "\"data_offsets\":[8,16]}}",
             float_bytes({3.0f, 4.0f, 5.0f, 6.0f}));
  write_index(index,
              "{\"same\":\"llm_dup_part_a.safetensors\","
              "\"extra\":\"llm_dup_part_b.safetensors\"}");
  LLM_EXPECT_THROWS(SafeTensors::load_sharded(index));

  // Сторож непустоты: без повтора тот же набор читается. Иначе отказ выше мог
  // бы случиться по любой другой причине.
  write_file(second,
             "{\"extra\":{\"dtype\":\"F32\",\"shape\":[2],"
             "\"data_offsets\":[0,8]}}",
             float_bytes({5.0f, 6.0f}));
  const SafeTensors set = SafeTensors::load_sharded(index);
  LLM_CHECK_EQ(set.size(), static_cast<std::size_t>(2));
  LLM_EXPECT_NEAR(set.read("extra")(0), 5.0, 0.0);

  std::remove(first.c_str());
  std::remove(second.c_str());
  std::remove(index.c_str());
}

LLM_TEST(Safetensors, HalfPrecisionLongerThanOneChunkReadsWhole) {
  // Половинная точность читается из файла кусками, и граница куска — то
  // место, где ошибка на единицу даёт тензор, у которого верна только
  // середина. Длина взята больше одного куска, и проверяются именно края
  // кусков, а не только начало с концом.
  const int64_t chunk = 1 << 16;
  const int64_t count = chunk + 1000;
  std::vector<uint16_t> bits(static_cast<std::size_t>(count));
  for (int64_t i = 0; i < count; ++i) {
    // bfloat16 — старшие шестнадцать бит float32. Биты подобраны так, чтобы
    // каждое значение отличалось от соседних: иначе перепутанные куски
    // совпали бы.
    float value = static_cast<float>(i) * 0.25f + 1.0f;
    uint32_t wide;
    std::memcpy(&wide, &value, sizeof(wide));
    bits[static_cast<std::size_t>(i)] = static_cast<uint16_t>(wide >> 16);
  }

  const std::string path = temp_path(40);
  std::ostringstream header;
  header << "{\"big\":{\"dtype\":\"BF16\",\"shape\":[" << count
         << "],\"data_offsets\":[0," << count * 2 << "]}}";
  write_file(path, header.str(), u16_bytes(bits));

  const SafeTensors file = SafeTensors::load(path);
  const llm::Tensor tensor = file.read("big");
  LLM_CHECK_EQ(tensor.numel(), count);

  const int64_t probes[] = {0,     1,         chunk - 2, chunk - 1,
                            chunk, chunk + 1, count - 1};
  for (std::size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); ++i) {
    const int64_t at = probes[i];
    const float expected =
        llm::serialize::bf16_to_float(bits[static_cast<std::size_t>(at)]);
    LLM_CHECK_MSG(tensor.data()[at] == expected,
                  "значение " << at << " прочиталось как " << tensor.data()[at]
                              << " вместо " << expected);
  }
  // И целиком, чтобы середина куска тоже была проверена.
  for (int64_t i = 0; i < count; ++i) {
    LLM_CHECK_MSG(tensor.data()[i] == llm::serialize::bf16_to_float(
                                          bits[static_cast<std::size_t>(i)]),
                  "значение " << i << " разошлось");
  }
  std::remove(path.c_str());
}

LLM_TEST(Safetensors, ReadRowsEqualsASliceOfTheWholeTensorBitForBit) {
  // Порция строк обязана совпасть с тем же куском целого тензора до бита, для
  // каждого из трёх типов. Три тензора лежат в файле подряд, и у второго и
  // третьего смещение не нулевое: ошибка в сдвиге на первую строку или в
  // размере элемента (4 байта у F32, 2 у половинных) прочла бы соседа.
  //
  // Размер последнего тензора — 300 x 300 = 90000 значений, больше куска
  // преобразования в 65536: порция через границу куска тоже проверяется.
  const int64_t rows = 7;
  const int64_t columns = 5;
  const int64_t big = 300;
  std::vector<float> f32(static_cast<std::size_t>(rows * columns));
  std::vector<uint16_t> f16(f32.size());
  std::vector<uint16_t> wide(static_cast<std::size_t>(big * big));
  for (std::size_t i = 0; i < f32.size(); ++i) {
    f32[i] = 0.25f * static_cast<float>(i) - 3.0f;
    // Конечные половинные числа: порядок 0x3C00 (единица) плюс разброс.
    f16[i] = static_cast<uint16_t>(0x3C00u + i * 37u);
  }
  for (std::size_t i = 0; i < wide.size(); ++i) {
    wide[i] = static_cast<uint16_t>(0x3F80u + (i * 11u) % 0x300u);
  }
  const int64_t f32_end = static_cast<int64_t>(f32.size()) * 4;
  const int64_t f16_end = f32_end + static_cast<int64_t>(f16.size()) * 2;
  const int64_t wide_end = f16_end + static_cast<int64_t>(wide.size()) * 2;
  std::ostringstream header;
  header << "{\"a\":{\"dtype\":\"F32\",\"shape\":[" << rows << "," << columns
         << "],\"data_offsets\":[0," << f32_end << "]},"
         << "\"b\":{\"dtype\":\"F16\",\"shape\":[" << rows << "," << columns
         << "],\"data_offsets\":[" << f32_end << "," << f16_end << "]},"
         << "\"c\":{\"dtype\":\"BF16\",\"shape\":[" << big << "," << big
         << "],\"data_offsets\":[" << f16_end << "," << wide_end << "]},"
         << "\"v\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":["
         << wide_end << "," << wide_end + 4 << "]}}";
  const std::string path = temp_path(41);
  write_file(path, header.str(),
             float_bytes(f32) + u16_bytes(f16) + u16_bytes(wide) +
                 float_bytes(std::vector<float>(1, 1.0f)));

  const SafeTensors file = SafeTensors::load(path);
  const char* const names[] = {"a", "b", "c"};
  const int64_t sizes[] = {rows, rows, big};
  const int64_t widths[] = {columns, columns, big};
  for (int which = 0; which < 3; ++which) {
    const llm::Tensor whole = file.read(names[which]);
    const int64_t n = sizes[which];
    const int64_t w = widths[which];
    // Начало, середина, последняя строка, пустая порция, всё целиком.
    const int64_t cases[][2] = {{0, 1}, {1, 3}, {n - 1, 1}, {2, 0}, {0, n}};
    for (std::size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
      const int64_t first = cases[c][0];
      const int64_t count = cases[c][1];
      const llm::Tensor part = file.read_rows(names[which], first, count);
      LLM_CHECK_EQ(part.rank(), 2);
      LLM_CHECK_EQ(part.dim(0), count);
      LLM_CHECK_EQ(part.dim(1), w);
      LLM_CHECK_MSG(
          count == 0 || std::memcmp(part.data(), whole.data() + first * w,
                                    static_cast<std::size_t>(count * w) *
                                        sizeof(float)) == 0,
          names[which] << ": строки [" << first << ", " << first + count
                       << ") разошлись с целым");
    }
    // Сторож: у целого тензора значения различны, иначе любой сдвиг дал бы то
    // же самое.
    LLM_CHECK_MSG(
        whole.data()[0] != whole.data()[w] ||
            whole.data()[1] != whole.data()[w + 1],
        names[which] << ": соседние строки одинаковы — сверять нечего");
  }

  // Что читать нельзя: строки за концом, отрицательное начало, одномерный.
  bool refused = false;
  try {
    file.read_rows("a", rows - 1, 2);
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("вне 0..") != std::string::npos;
  }
  LLM_CHECK_MSG(refused, "порция за концом тензора не отвергнута");
  refused = false;
  try {
    file.read_rows("a", -1, 1);
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("вне 0..") != std::string::npos;
  }
  LLM_CHECK_MSG(refused, "отрицательное начало не отвергнуто");
  refused = false;
  try {
    file.read_rows("v", 0, 1);
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("не матрица") != std::string::npos;
  }
  LLM_CHECK_MSG(refused, "одномерный тензор прочитан построчно");
  std::remove(path.c_str());
}
