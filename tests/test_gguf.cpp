// Чтение GGUF: заголовок, метаданные, описания тензоров и деквантование.
//
// Файлы строятся прямо в тесте из заведомо известных байтов — так проверяется
// не «файл открылся», а точные значения после деквантования и точные смещения.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "core/check.h"
#include "serialize/gguf.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::testing::TempFile;
using llm::serialize::GgufFile;
using llm::serialize::GgufTensorInfo;
using llm::serialize::GgufType;

void append_u16(std::string* out, uint16_t value) {
  out->push_back(static_cast<char>(value & 0xFFu));
  out->push_back(static_cast<char>((value >> 8) & 0xFFu));
}

void append_u32(std::string* out, uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out->push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
  }
}

void append_u64(std::string* out, uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out->push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
  }
}

void append_f32(std::string* out, float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  append_u32(out, bits);
}

void append_string(std::string* out, const std::string& value) {
  append_u64(out, value.size());
  out->append(value);
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

struct TensorDesc {
  std::string name;
  std::vector<uint64_t> dims;
  GgufType type;
  uint64_t offset;
};

std::string build_test_gguf(const std::string& path) {
  // Данные тензоров.
  std::string f32_data;
  for (int i = 1; i <= 6; ++i) {
    append_f32(&f32_data, static_cast<float>(i));
  }

  std::string f16_data;
  append_u16(&f16_data, 0x3C00);  // 1.0
  append_u16(&f16_data, 0xC000);  // -2.0
  append_u16(&f16_data, 0x3800);  // 0.5
  append_u16(&f16_data, 0x0000);  // 0.0

  std::string bf16_data;
  append_u16(&bf16_data, 0x3F80);  // 1.0
  append_u16(&bf16_data, 0x4000);  // 2.0

  // Q4_0: d=0.5, qs[0]=0x7F (низ 15, верх 7), остальные байты 0x88.
  std::string q40_data(18, '\0');
  q40_data[0] = static_cast<char>(0x00);
  q40_data[1] = static_cast<char>(0x38);  // 0x3800 = 0.5
  q40_data[2] = static_cast<char>(0x7F);
  for (int i = 3; i < 18; ++i) {
    q40_data[static_cast<std::size_t>(i)] = static_cast<char>(0x88);
  }

  // Q6_K: d=1.0, scales=1, ql=qh=0 -> все элементы -32.
  std::string q6k_data(210, '\0');
  for (int i = 192; i < 208; ++i) {
    q6k_data[static_cast<std::size_t>(i)] = 1;
  }
  q6k_data[208] = static_cast<char>(0x00);
  q6k_data[209] = static_cast<char>(0x3C);  // 0x3C00 = 1.0

  // Q4_K: d=1.0, dmin=0, scale[0]=1, qs[0..3]=0x21,0x43,0x65,0x87.
  std::string q4k_data(144, '\0');
  q4k_data[0] = static_cast<char>(0x00);
  q4k_data[1] = static_cast<char>(0x3C);
  q4k_data[4] = 1;
  q4k_data[16] = static_cast<char>(0x21);
  q4k_data[17] = static_cast<char>(0x43);
  q4k_data[18] = static_cast<char>(0x65);
  q4k_data[19] = static_cast<char>(0x87);

  std::vector<TensorDesc> tensors;
  std::string data_section;
  const auto add_tensor = [&](const std::string& name,
                              const std::vector<uint64_t>& dims, GgufType type,
                              const std::string& bytes) {
    uint64_t offset = align_up(data_section.size(), 32);
    data_section.resize(static_cast<std::size_t>(offset), '\0');
    data_section += bytes;
    TensorDesc desc;
    desc.name = name;
    desc.dims = dims;
    desc.type = type;
    desc.offset = offset;
    tensors.push_back(desc);
  };
  add_tensor("f32", std::vector<uint64_t>{2, 3}, GgufType::kF32, f32_data);
  add_tensor("f16", std::vector<uint64_t>{4}, GgufType::kF16, f16_data);
  add_tensor("bf16", std::vector<uint64_t>{2}, GgufType::kBF16, bf16_data);
  add_tensor("q40", std::vector<uint64_t>{32}, GgufType::kQ4_0, q40_data);
  add_tensor("q6k", std::vector<uint64_t>{256}, GgufType::kQ6_K, q6k_data);
  add_tensor("q4k", std::vector<uint64_t>{256}, GgufType::kQ4_K, q4k_data);

  std::string head;
  append_u32(&head, 0x46554747u);
  append_u32(&head, 3);  // версия
  append_u64(&head, tensors.size());
  append_u64(&head, 7);  // число пар метаданных

  // general.architecture = "gemma"
  append_string(&head, "general.architecture");
  append_u32(&head, 8);
  append_string(&head, "gemma");
  // general.alignment = 32
  append_string(&head, "general.alignment");
  append_u32(&head, 4);
  append_u32(&head, 32);
  // test.bool = true
  append_string(&head, "test.bool");
  append_u32(&head, 7);
  head.push_back(1);
  // test.u64 = 0x1122334455667788
  append_string(&head, "test.u64");
  append_u32(&head, 10);
  append_u64(&head, 0x1122334455667788ull);
  // test.f32 = 1.5
  append_string(&head, "test.f32");
  append_u32(&head, 6);
  append_f32(&head, 1.5f);
  // test.array = [7, 8, 9] (uint32)
  append_string(&head, "test.array");
  append_u32(&head, 9);
  append_u32(&head, 4);
  append_u64(&head, 3);
  append_u32(&head, 7);
  append_u32(&head, 8);
  append_u32(&head, 9);
  // test.strings = ["a", "b"]
  append_string(&head, "test.strings");
  append_u32(&head, 9);
  append_u32(&head, 8);
  append_u64(&head, 2);
  append_string(&head, "a");
  append_string(&head, "b");

  for (std::size_t i = 0; i < tensors.size(); ++i) {
    append_string(&head, tensors[i].name);
    append_u32(&head, static_cast<uint32_t>(tensors[i].dims.size()));
    for (std::size_t d = 0; d < tensors[i].dims.size(); ++d) {
      append_u64(&head, tensors[i].dims[d]);
    }
    append_u32(&head, static_cast<uint32_t>(tensors[i].type));
    append_u64(&head, tensors[i].offset);
  }

  const uint64_t data_start = align_up(head.size(), 32);
  std::string file = head;
  file.resize(static_cast<std::size_t>(data_start), '\0');
  file += data_section;

  std::ofstream out(path.c_str(), std::ios::binary);
  LLM_CHECK(out.good());
  out.write(file.data(), static_cast<std::streamsize>(file.size()));
  LLM_CHECK(out.good());
  return path;
}

std::string write_bytes(const std::string& path, const std::string& bytes) {
  std::ofstream out(path.c_str(), std::ios::binary);
  LLM_CHECK(out.good());
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  LLM_CHECK(out.good());
  return path;
}

}  // namespace

LLM_TEST(Gguf, ReadsHeaderMetadataAndTensorInfo) {
  const std::string path = build_test_gguf("test_gguf_tiny.gguf");
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);
  LLM_CHECK_EQ(file.version(), static_cast<uint32_t>(3));
  LLM_CHECK_EQ(file.alignment(), static_cast<uint64_t>(32));
  LLM_CHECK_EQ(file.data_offset() % 32, static_cast<uint64_t>(0));
  LLM_CHECK_EQ(file.get_string("general.architecture"), std::string("gemma"));
  LLM_CHECK_EQ(file.get_uint("general.alignment", 0),
               static_cast<uint64_t>(32));
  LLM_CHECK(file.get_bool("test.bool", false));
  LLM_CHECK_EQ(file.get_uint("test.u64", 0), 0x1122334455667788ull);
  LLM_EXPECT_NEAR(file.get_number("test.f32", 0.0), 1.5, 1e-6);
  LLM_CHECK_EQ(file.get_uint("нет.такого", 42), static_cast<uint64_t>(42));
  LLM_EXPECT_THROWS(file.metadata_at("нет.такого"));

  const llm::serialize::GgufValue& array = file.metadata_at("test.array");
  LLM_CHECK(array.is_array());
  LLM_CHECK_EQ(array.array_size(), static_cast<size_t>(3));
  LLM_CHECK_EQ(array.at(0).as_uint64(), static_cast<uint64_t>(7));
  LLM_CHECK_EQ(array.at(2).as_uint64(), static_cast<uint64_t>(9));
  const llm::serialize::GgufValue& strings = file.metadata_at("test.strings");
  LLM_CHECK_EQ(strings.at(0).as_string(), std::string("a"));
  LLM_CHECK_EQ(strings.at(1).as_string(), std::string("b"));
  LLM_EXPECT_THROWS(array.at(3));

  LLM_CHECK_EQ(file.tensors().size(), static_cast<size_t>(6));
  LLM_CHECK(file.has_tensor("f32"));
  LLM_CHECK(!file.has_tensor("нет"));
  const GgufTensorInfo& f32 = file.tensor("f32");
  LLM_CHECK_EQ(f32.type == GgufType::kF32 ? 1 : 0, 1);
  LLM_CHECK(f32.shape() == llm::Shape({3, 2}));
  LLM_CHECK_EQ(f32.numel(), static_cast<uint64_t>(6));
  LLM_CHECK_EQ(f32.nbytes(), static_cast<uint64_t>(24));
  LLM_CHECK_EQ(file.tensor("q40").nbytes(), static_cast<uint64_t>(18));
  LLM_CHECK_EQ(file.tensor("q6k").nbytes(), static_cast<uint64_t>(210));
  LLM_CHECK_EQ(file.tensor("q4k").nbytes(), static_cast<uint64_t>(144));
}

LLM_TEST(Gguf, DequantizesFloatAndQuadTypes) {
  const std::string path = build_test_gguf("test_gguf_tiny.gguf");
  const TempFile cleanup(path);
  const GgufFile file = GgufFile::load(path);

  const Tensor f32 = file.read_tensor("f32");
  LLM_CHECK(f32.shape() == llm::Shape({3, 2}));
  for (int i = 0; i < 6; ++i) {
    LLM_CHECK_EQ(f32.data()[i], static_cast<float>(i + 1));
  }

  const Tensor f16 = file.read_tensor("f16");
  LLM_EXPECT_NEAR(f16.data()[0], 1.0, 0.0);
  LLM_EXPECT_NEAR(f16.data()[1], -2.0, 0.0);
  LLM_EXPECT_NEAR(f16.data()[2], 0.5, 0.0);
  LLM_EXPECT_NEAR(f16.data()[3], 0.0, 0.0);

  const Tensor bf16 = file.read_tensor("bf16");
  LLM_EXPECT_NEAR(bf16.data()[0], 1.0, 0.0);
  LLM_EXPECT_NEAR(bf16.data()[1], 2.0, 0.0);

  // Q4_0: j=0 даёт 15-8=7 -> 3.5 и 7-8=-1 -> -0.5; остальные нули.
  const Tensor q40 = file.read_tensor("q40");
  LLM_EXPECT_NEAR(q40.data()[0], 3.5, 1e-6);
  LLM_EXPECT_NEAR(q40.data()[16], -0.5, 1e-6);
  LLM_EXPECT_NEAR(q40.data()[1], 0.0, 0.0);
  LLM_EXPECT_NEAR(q40.data()[31], 0.0, 0.0);

  const Tensor q6k = file.read_tensor("q6k");
  LLM_CHECK_EQ(q6k.numel(), static_cast<int64_t>(256));
  for (int64_t i = 0; i < 256; ++i) {
    LLM_EXPECT_NEAR(q6k.data()[i], -32.0, 1e-6);
  }

  // Q4_K: первая группа из 32 значений имеет scale=1, min=0; младшие
  // полубайты первых четырёх байтов дают 1,3,5,7, дальше нули.
  const Tensor q4k = file.read_tensor("q4k");
  LLM_EXPECT_NEAR(q4k.data()[0], 1.0, 1e-6);
  LLM_EXPECT_NEAR(q4k.data()[1], 3.0, 1e-6);
  LLM_EXPECT_NEAR(q4k.data()[2], 5.0, 1e-6);
  LLM_EXPECT_NEAR(q4k.data()[3], 7.0, 1e-6);
  LLM_EXPECT_NEAR(q4k.data()[4], 0.0, 1e-6);
  LLM_EXPECT_NEAR(q4k.data()[32], 0.0, 1e-6);
  LLM_EXPECT_NEAR(q4k.data()[255], 0.0, 1e-6);
}

LLM_TEST(Gguf, RejectsBrokenFilesAndUnsupportedTypes) {
  LLM_EXPECT_THROWS(GgufFile::load("test_gguf_missing_file.gguf"));
  const std::string bad_magic =
      write_bytes("test_gguf_bad_magic.gguf", std::string("NOPE1234"));
  const TempFile bad_magic_cleanup(bad_magic);
  LLM_EXPECT_THROWS(GgufFile::load(bad_magic));

  std::string bad_version;
  append_u32(&bad_version, 0x46554747u);
  append_u32(&bad_version, 99);
  append_u64(&bad_version, 0);
  append_u64(&bad_version, 0);
  const std::string version_path =
      write_bytes("test_gguf_bad_version.gguf", bad_version);
  const TempFile version_cleanup(version_path);
  LLM_EXPECT_THROWS(GgufFile::load(version_path));

  // Неподдержанный тип тензора: файл читается, но сам тензор — отказ.
  std::string unknown;
  append_u32(&unknown, 0x46554747u);
  append_u32(&unknown, 3);
  append_u64(&unknown, 1);  // один тензор
  append_u64(&unknown, 0);  // метаданных нет
  append_string(&unknown, "bad");
  append_u32(&unknown, 1);
  append_u64(&unknown, 32);
  append_u32(&unknown, 99);  // неизвестный тип GGML
  append_u64(&unknown, 0);
  unknown.resize(static_cast<std::size_t>(align_up(unknown.size(), 32)), '\0');
  const std::string unknown_path =
      write_bytes("test_gguf_unknown_type.gguf", unknown);
  const TempFile unknown_cleanup(unknown_path);
  const GgufFile file = GgufFile::load(unknown_path);
  LLM_EXPECT_THROWS(file.read_tensor("bad"));
  LLM_EXPECT_THROWS(file.tensor("нет"));

  const uint8_t bytes[4] = {0, 0, 0, 0};
  LLM_EXPECT_THROWS(llm::serialize::dequantize_gguf_tensor(
      GgufType::kF32, std::vector<uint64_t>{2}, bytes, sizeof(bytes)));
  LLM_EXPECT_THROWS(llm::serialize::dequantize_gguf_tensor(
      static_cast<GgufType>(99), std::vector<uint64_t>{1}, bytes,
      sizeof(bytes)));
}
