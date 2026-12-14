// Предтокенизация: разбиение перед слияниями BPE.
//
// Проверять это надо въедливо. Ошибка здесь не проявляется ни падением, ни
// бессмыслицей: получатся другие номера токенов, модель увидит не тот текст и
// ответит связно и мимо. А границы кусков задаются не «здравым смыслом», а
// довольно причудливым регулярным выражением с откатами, и именно его
// причуды надо воспроизвести.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "serialize/json.h"
#include "testing.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/unicode_tables.h"
#include "tokenizer/utf8.h"

namespace {

std::vector<std::string> split(const std::string& text,
                               llm::PretokenizeRule rule) {
  const std::vector<llm::StrView> pieces = llm::pretokenize(text, rule);
  std::vector<std::string> out;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    out.push_back(pieces[i].to_string());
  }
  return out;
}

void expect_split(const std::string& text, llm::PretokenizeRule rule,
                  const std::vector<std::string>& expected) {
  const std::vector<std::string> actual = split(text, rule);
  std::string shown;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    shown += (i == 0 ? "" : " | ") + actual[i];
  }
  LLM_CHECK_MSG(actual.size() == expected.size(),
                "кусков " << actual.size() << ", ожидалось " << expected.size()
                          << ": " << shown);
  for (std::size_t i = 0; i < actual.size(); ++i) {
    LLM_CHECK_MSG(actual[i] == expected[i],
                  "кусок " << i << ": '" << actual[i] << "' вместо '"
                           << expected[i] << "' (всё: " << shown << ")");
  }
}

const llm::PretokenizeRule kGpt2 = llm::PretokenizeRule::kGpt2;
const llm::PretokenizeRule kGpt4 = llm::PretokenizeRule::kGpt4;
const llm::PretokenizeRule kQwen3 = llm::PretokenizeRule::kQwen3;

}  // namespace

LLM_TEST(Pretokenize, PiecesCoverTheWholeInput) {
  // Куски обязаны склеиваться обратно в исходную строку. Без этого любая
  // другая проверка бессмысленна: потерянный байт не восстановить.
  const std::string text =
      "Mixed 123 text, с кириллицей\tи\nпереводами\n\nстрок  и  пробелами.  ";
  const llm::PretokenizeRule rules[3] = {kGpt2, kGpt4, kQwen3};
  for (int i = 0; i < 3; ++i) {
    const std::vector<std::string> pieces = split(text, rules[i]);
    std::string joined;
    for (std::size_t j = 0; j < pieces.size(); ++j) {
      LLM_CHECK_MSG(!pieces[j].empty(), "пустой кусок ломает цикл разбора");
      joined += pieces[j];
    }
    LLM_CHECK_EQ(joined, text);
  }
}

LLM_TEST(Pretokenize, SpaceSticksToTheFollowingWord) {
  // Самая известная особенность байт-левел BPE: пробел уходит вместе со
  // следующим словом, а не с предыдущим. Отсюда и «Ġ» в чужих словарях.
  expect_split("Hello world", kGpt2, {"Hello", " world"});
  expect_split("Hello world", kGpt4, {"Hello", " world"});
}

LLM_TEST(Pretokenize, RunOfSpacesLeavesOneForTheWord) {
  // Два пробела подряд: первый уходит отдельным куском, второй достаётся
  // слову. Так работает ветвь \s+(?!\S) с откатом на один символ.
  expect_split("Hello  world", kGpt2, {"Hello", " ", " world"});
  expect_split("a    b", kGpt2, {"a", "   ", " b"});
  expect_split("a    b", kGpt4, {"a", "   ", " b"});

  // В конце текста откатываться не от чего, и пробелы берутся целиком.
  expect_split("a  ", kGpt2, {"a", "  "});
}

LLM_TEST(Pretokenize, NumbersAreCutByThreeOnlyInGpt4) {
  // Отличие, заметно улучшающее арифметику: длинное число перестаёт быть
  // одним непрозрачным токеном.
  expect_split("1234567", kGpt2, {"1234567"});
  expect_split("1234567", kGpt4, {"123", "456", "7"});
  expect_split("42", kGpt4, {"42"});
}

LLM_TEST(Pretokenize, Contractions) {
  expect_split("don't", kGpt2, {"don", "'t"});
  expect_split("we're", kGpt2, {"we", "'re"});
  expect_split("I'll", kGpt4, {"I", "'ll"});

  // GPT-4 узнаёт сокращения независимо от регистра, GPT-2 — нет. Это не
  // придирка: от этого зависят номера токенов на любом тексте с заглавными.
  expect_split("DON'T", kGpt4, {"DON", "'T"});
  expect_split("DON'T", kGpt2, {"DON", "'", "T"});
}

LLM_TEST(Pretokenize, PunctuationBeforeWordIsAttachedOnlyInGpt4) {
  // У GPT-4 перед словом может уйти любой одиночный символ, не только
  // пробел, — отсюда «(word» одним куском.
  expect_split("(word)", kGpt4, {"(word", ")"});
  expect_split("(word)", kGpt2, {"(", "word", ")"});

  // Но пробел плюс скобка остаются вместе, а слово отделяется: одиночный
  // необязательный символ уже потрачен на пробел.
  expect_split(" (word", kGpt4, {" (", "word"});
}

LLM_TEST(Pretokenize, NewlinesAreTheirOwnPieceInGpt4) {
  // У GPT-4 перевод строки обрабатывается отдельной ветвью, у GPT-2 попадает
  // в общий разряд пробелов и дробится на части.
  expect_split("a\n\nb", kGpt4, {"a", "\n\n", "b"});
  expect_split("a\n\nb", kGpt2, {"a", "\n", "\n", "b"});

  // Пробелы перед переводом строки прилипают к нему, а не к следующей строке.
  expect_split("a  \n  b", kGpt4, {"a", "  \n", " ", " b"});
}

LLM_TEST(Pretokenize, NonAsciiLettersAreLetters) {
  // Ради этого и понадобилась таблица категорий: без неё кириллица попала бы
  // в разряд «прочих символов» и разбилась бы совсем иначе.
  expect_split("привет мир", kGpt2, {"привет", " мир"});
  expect_split("日本語", kGpt2, {"日本語"});
  expect_split("Ünïcödé", kGpt2, {"Ünïcödé"});

  // Проверка на то, что таблица вообще про то, про что надо.
  LLM_CHECK(llm::is_unicode_letter(0x043F));  // п
  LLM_CHECK(llm::is_unicode_letter(0x65E5));  // 日
  LLM_CHECK(!llm::is_unicode_letter('1'));
  LLM_CHECK(llm::is_unicode_number('7'));
  LLM_CHECK(llm::is_unicode_number(0x0666));  // арабо-индийская шестёрка
  LLM_CHECK(!llm::is_unicode_number(0x043F));
  LLM_CHECK(!llm::is_unicode_letter(' '));
}

LLM_TEST(Pretokenize, BrokenUtf8DoesNotHangOrCrash) {
  // Текст приходит снаружи и правильным UTF-8 быть не обязан. Требование
  // простое: разбор двигается вперёд и ничего не теряет.
  const std::string broken =
      std::string("ab\xC3") + "\x28" + "cd\xFF\xFE" + "e";
  const llm::PretokenizeRule rules[3] = {kGpt2, kGpt4, kQwen3};
  for (int i = 0; i < 3; ++i) {
    const std::vector<std::string> pieces = split(broken, rules[i]);
    std::string joined;
    for (std::size_t j = 0; j < pieces.size(); ++j) {
      LLM_CHECK(!pieces[j].empty());
      joined += pieces[j];
    }
    LLM_CHECK_EQ(joined, broken);
  }
}

LLM_TEST(Pretokenize, Utf8Decoding) {
  const std::string text = "aж日\xF0\x9F\x98\x80";
  llm::Utf8Char ch = llm::decode_utf8(text.data(), text.size());
  LLM_CHECK_EQ(ch.code, static_cast<uint32_t>('a'));
  LLM_CHECK_EQ(ch.bytes, 1);

  ch = llm::decode_utf8(text.data() + 1, text.size() - 1);
  LLM_CHECK_EQ(ch.code, static_cast<uint32_t>(0x0436));
  LLM_CHECK_EQ(ch.bytes, 2);

  ch = llm::decode_utf8(text.data() + 3, text.size() - 3);
  LLM_CHECK_EQ(ch.code, static_cast<uint32_t>(0x65E5));
  LLM_CHECK_EQ(ch.bytes, 3);

  ch = llm::decode_utf8(text.data() + 6, text.size() - 6);
  LLM_CHECK_EQ(ch.code, static_cast<uint32_t>(0x1F600));
  LLM_CHECK_EQ(ch.bytes, 4);

  // Избыточно длинная запись нуля, суррогат и обрубленная последовательность
  // — всё это не символы, и каждая обязана дать ровно один байт, чтобы разбор
  // двигался.
  const std::string overlong = "\xC0\x80";
  ch = llm::decode_utf8(overlong.data(), overlong.size());
  LLM_CHECK(!ch.valid);
  LLM_CHECK_EQ(ch.bytes, 1);

  const std::string surrogate = "\xED\xA0\x80";
  ch = llm::decode_utf8(surrogate.data(), surrogate.size());
  LLM_CHECK(!ch.valid);
  LLM_CHECK_EQ(ch.bytes, 1);

  const std::string truncated = "\xE6\x97";
  ch = llm::decode_utf8(truncated.data(), truncated.size());
  LLM_CHECK(!ch.valid);
  LLM_CHECK_EQ(ch.bytes, 1);
}

LLM_TEST(Pretokenize, RecognizesKnownPatternsAndRefusesOthers) {
  llm::PretokenizeRule rule = kGpt4;
  LLM_CHECK(llm::recognize_pretokenizer(
      llm::pretokenizer_pattern(llm::PretokenizeRule::kGpt2), &rule));
  LLM_CHECK(rule == llm::PretokenizeRule::kGpt2);

  LLM_CHECK(llm::recognize_pretokenizer(
      llm::pretokenizer_pattern(llm::PretokenizeRule::kGpt4), &rule));
  LLM_CHECK(rule == llm::PretokenizeRule::kGpt4);

  // Похожее, но другое выражение узнавать нельзя: разбиение получится своё,
  // и заметить это будет нечем.
  LLM_CHECK(!llm::recognize_pretokenizer("'s|'t| ?\\p{L}+", &rule));
  LLM_CHECK(!llm::recognize_pretokenizer("", &rule));
}

LLM_TEST(Pretokenize, EmptyInput) {
  LLM_CHECK_EQ(split("", kGpt2).size(), static_cast<std::size_t>(0));
  LLM_CHECK_EQ(split("", kGpt4).size(), static_cast<std::size_t>(0));
}

LLM_TEST(Pretokenize, BrokenUtf8GoesToOtherSymbols) {
  // Обрезанный посередине буквы текст. «аб» — это D0 B0 D0 B1, и без
  // последнего байта хвостовой D0 остаётся сам по себе.
  //
  // Соблазн есть спросить разряд у того, что вернул разбор: у D0 кодовая
  // точка получится 0x00D0, а это буква Ð. Тогда мусор приклеился бы к слову,
  // и граница куска зависела бы от того, какой именно байт уцелел. Байт 0xA0
  // тем же путём ушёл бы в пробелы, а 0xB2 — в цифры.
  const std::string cut = "\xD0\xB0\xD0";
  expect_split(cut, kGpt2, {"\xD0\xB0", "\xD0"});
  expect_split(cut, kGpt4, {"\xD0\xB0", "\xD0"});

  // Тот же байт между буквами: у GPT-2 он обязан отделиться с обеих сторон,
  // потому что необязательный ведущий символ там — только пробел.
  expect_split(
      "a\xD0"
      "b",
      kGpt2, {"a", "\xD0", "b"});
  // Байт, который иначе сошёл бы за пробел.
  expect_split(
      "a\xA0"
      "b",
      kGpt2, {"a", "\xA0", "b"});
  // И за цифру: 0xB2 — это верхний индекс «два».
  expect_split(
      "a\xB2"
      "b",
      kGpt2, {"a", "\xB2", "b"});

  // Годная последовательность разбирается как прежде — проверка на valid
  // касается только мусора.
  expect_split("аб", kGpt2, {"аб"});
  // Неразрывный пробел — настоящий пробельный символ, а не «прочий», и в
  // образце GPT-2 к слову прилипает только обычный пробел, поэтому он уходит
  // отдельным куском.
  expect_split("а\xC2\xA0\xD0\xB1", kGpt2, {"а", "\xC2\xA0", "б"});
}

LLM_TEST(Pretokenize, Utf8RoundTripsForEveryCodePoint) {
  // append_utf8 не проверялся ни одним тестом, хотя через него проходит вся
  // побайтовая азбука токенизатора: hf_tokenizer собирает ею символы из
  // байтов, и ошибка там сдвинула бы токенизацию целиком.
  //
  // Перебор здесь возможен, а значит обязателен — как у fp16 и fp8. Все
  // кодовые точки от нуля до 0x10FFFF, кроме суррогатов: записать и прочитать
  // обратно, сверив и саму точку, и длину записи.
  int64_t checked = 0;
  int64_t skipped = 0;
  for (uint32_t code = 0; code <= 0x10FFFFu; ++code) {
    if (code >= 0xD800u && code <= 0xDFFFu) {
      ++skipped;  // суррогаты в UTF-8 не записываются
      continue;
    }
    std::string encoded;
    llm::append_utf8(code, &encoded);

    const int expected_bytes =
        code < 0x80u ? 1 : (code < 0x800u ? 2 : (code < 0x10000u ? 3 : 4));
    LLM_CHECK_MSG(static_cast<int>(encoded.size()) == expected_bytes,
                  "точка " << code << " записана в " << encoded.size()
                           << " байт вместо " << expected_bytes);

    const llm::Utf8Char back = llm::decode_utf8(encoded.data(), encoded.size());
    LLM_CHECK_MSG(back.valid, "точка " << code << " не прочиталась обратно");
    LLM_CHECK_MSG(back.code == code,
                  "точка " << code << " вернулась как " << back.code);
    LLM_CHECK_MSG(back.bytes == expected_bytes,
                  "точка " << code << ": прочитано " << back.bytes
                           << " байт вместо " << expected_bytes);
    ++checked;
  }
  // Проверка самой проверки: суррогатов ровно 2048, остальное пройдено.
  LLM_CHECK_EQ(skipped, static_cast<int64_t>(2048));
  LLM_CHECK_EQ(checked, static_cast<int64_t>(0x110000 - 2048));
}

LLM_TEST(Pretokenize, JsonEscapeDecodingAgreesWithAppendUtf8) {
  // В json.cpp лежит своя копия append_utf8 — та же логика, записанная второй
  // раз. Пока они совпадают, но совпадение это ничем не закреплено, и
  // расхождение проявилось бы не падением, а разными байтами в именах токенов
  // при чтении чужого токенизатора.
  //
  // Точки подобраны по границам длины записи и вокруг них, плюс пара из
  // дополнительных плоскостей, которые в JSON приходят суррогатной парой.
  const uint32_t codes[] = {0x00u,    0x41u,    0x7Fu,    0x80u,
                            0x7FFu,   0x800u,   0x0416u,  0xFFFFu,
                            0x10000u, 0x1F600u, 0x10FFFFu};

  for (std::size_t i = 0; i < sizeof(codes) / sizeof(codes[0]); ++i) {
    const uint32_t code = codes[i];
    std::string expected;
    llm::append_utf8(code, &expected);

    // Собираем JSON-строку с \u-экранированием. Вне основной плоскости это
    // суррогатная пара — так устроен сам формат.
    std::string escaped = "\"";
    char buffer[16];
    if (code < 0x10000u) {
      std::snprintf(buffer, sizeof(buffer), "\\u%04X", code);
      escaped += buffer;
    } else {
      const uint32_t rest = code - 0x10000u;
      std::snprintf(buffer, sizeof(buffer), "\\u%04X", 0xD800u + (rest >> 10));
      escaped += buffer;
      std::snprintf(buffer, sizeof(buffer), "\\u%04X",
                    0xDC00u + (rest & 0x3FFu));
      escaped += buffer;
    }
    escaped += "\"";

    const llm::serialize::JsonDocument document =
        llm::serialize::JsonDocument::parse(escaped);
    LLM_CHECK(document.root().is_string());
    LLM_CHECK_MSG(
        document.root().text() == expected,
        "точка " << code << ": разбор JSON и append_utf8 дали разные байты");
  }
}

LLM_TEST(Pretokenize, UnicodeTablesMatchTheDatabaseByCount) {
  // Таблицы букв и цифр ищутся двоичным поиском, а он верен ровно при одном
  // условии: диапазоны отсортированы и не пересекаются. Условие записано в
  // комментарии и не проверялось ничем. Нарушь его — поиск начнёт молча
  // возвращать «не буква» на настоящих буквах, а это сдвинет границы кусков,
  // то есть номера всех токенов.
  //
  // Проверено внешней сверкой: перебор всех кодовых точек до 0x10FFFF против
  // unicodedata из Python версии 14.0.0 — той же базы, из которой таблицы
  // сгенерированы, — дал ноль расхождений и по буквам, и по цифрам.
  //
  // Постоянной проверкой оставлен счёт: Python в тестах нет, а число точек
  // ловит почти любую порчу таблицы — выпавший диапазон, переставленные
  // границы, съехавшую сортировку. Перебор идёт за доли секунды.
  int64_t letters = 0;
  int64_t numbers = 0;
  int64_t marks = 0;
  for (uint32_t code = 0; code <= 0x10FFFFu; ++code) {
    if (llm::is_unicode_letter(code)) {
      ++letters;
    }
    if (llm::is_unicode_number(code)) {
      ++numbers;
    }
    if (llm::is_unicode_mark(code)) {
      ++marks;
    }
  }
  LLM_CHECK_MSG(letters == 131756,
                "букв в таблице " << letters << " вместо 131756");
  LLM_CHECK_MSG(numbers == 1791,
                "цифр в таблице " << numbers << " вместо 1791");
  LLM_CHECK_MSG(marks == 2408,
                "комбинирующих знаков в таблице " << marks << " вместо 2408");

  // Разряды не пересекаются: ни один знак не буква и не цифра. Иначе порядок
  // проверок в разборе значил бы больше, чем сами разряды.
  for (uint32_t code = 0; code <= 0x10FFFFu; ++code) {
    if (llm::is_unicode_mark(code)) {
      LLM_CHECK_MSG(
          !llm::is_unicode_letter(code) && !llm::is_unicode_number(code),
          "кодовая точка " << code
                           << " отнесена и к знакам, и к буквам или цифрам");
    }
  }

  // И несколько точек по именам, чтобы при расхождении было видно не только
  // «число не то», но и где искать: по одной из каждой части таблицы.
  LLM_CHECK(llm::is_unicode_letter('A'));  // латиница, начало таблицы
  LLM_CHECK(llm::is_unicode_letter(0x0416u));  // кириллица Ж
  LLM_CHECK(llm::is_unicode_letter(0x4E2Du));  // китайский 中, середина
  LLM_CHECK(llm::is_unicode_letter(0x1E921u));  // адлам, конец таблицы
  LLM_CHECK(llm::is_unicode_number('7'));
  LLM_CHECK(llm::is_unicode_number(0x0669u));  // арабо-индийская девятка
  LLM_CHECK(llm::is_unicode_number(0x1FBF9u));  // сегментная девятка, конец
  LLM_CHECK(llm::is_unicode_mark(0x0301u));  // акут, начало таблицы знаков
  LLM_CHECK(llm::is_unicode_mark(0x064Eu));  // арабская фатха
  LLM_CHECK(llm::is_unicode_mark(0x0E49u));  // тайский тон
  LLM_CHECK(llm::is_unicode_mark(0xE0100u));  // селектор начертания, конец
  LLM_CHECK(!llm::is_unicode_mark('a'));
  LLM_CHECK(!llm::is_unicode_mark(' '));

  // И отрицательные: пробел, знак, эмодзи и незанятая точка буквами не бывают.
  LLM_CHECK(!llm::is_unicode_letter(' '));
  LLM_CHECK(!llm::is_unicode_letter('!'));
  LLM_CHECK(!llm::is_unicode_letter(0x1F600u));
  LLM_CHECK(!llm::is_unicode_letter(0x0378u));  // не назначена
  LLM_CHECK(!llm::is_unicode_number('x'));
}

// Пробельный разряд — это свойство Unicode White_Space целиком.
//
// Набор был выписан «по тем, что встречаются в текстах», и в нём не хватало
// одной точки: U+1680, огамического пробела. Библиотека регулярных выражений
// эталонного токенизатора понимает \s как White_Space, и эта точка туда
// входит. Пропущенная, она уходила в разряд прочих символов — то есть
// склеивалась с соседней пунктуацией в один кусок вместо того, чтобы стоять
// отдельно. Другие куски — другие номера токенов.
LLM_TEST(Pretokenize, EveryWhiteSpaceCodePointCountsAsSpace) {
  // Весь White_Space, по одной точке из каждого куска списка.
  const uint32_t spaces[] = {
      0x09u,   0x0Au,   0x0Bu,   0x0Cu,   0x0Du,   0x20u,   0x85u,   0xA0u,
      0x1680u, 0x2000u, 0x200Au, 0x2028u, 0x2029u, 0x202Fu, 0x205Fu, 0x3000u};
  // Цепочка из двух пробелов между буквами: первый уходит своим куском, а
  // второй достаётся следующему слову. «Прочий символ» вместо пробела дал бы
  // здесь один склеенный кусок из обоих.
  for (std::size_t i = 0; i < sizeof(spaces) / sizeof(spaces[0]); ++i) {
    std::string space;
    llm::append_utf8(spaces[i], &space);
    const std::string text = "a" + space + space + "b";
    char name[32];
    std::snprintf(name, sizeof(name), "U+%04X", spaces[i]);

    // В образце GPT-2 к слову прилипает только ОБЫЧНЫЙ пробел: там в
    // выражении стоит литеральный ' ', а не пробельный класс. Остальные
    // пробелы уходят двумя отдельными кусками.
    const std::vector<std::string> gpt2 = split(text, kGpt2);
    if (spaces[i] == 0x20u) {
      LLM_CHECK_MSG(gpt2.size() == 3, name << " в GPT-2 дал " << gpt2.size()
                                           << " кусков вместо 3");
      LLM_CHECK_MSG(gpt2[1] == space && gpt2[2] == space + "b",
                    name << " в GPT-2 разбился не так");
    } else {
      LLM_CHECK_MSG(gpt2.size() == 4, name << " в GPT-2 дал " << gpt2.size()
                                           << " кусков вместо 4");
      LLM_CHECK_MSG(gpt2[1] == space && gpt2[2] == space,
                    name << " в GPT-2 склеился с соседями");
    }

    // В образце GPT-4 второй пробел прилипает к слову: класс перед \p{L}+ там
    // принимает любой символ, кроме перевода строки, буквы и цифры.
    const std::vector<std::string> gpt4 = split(text, kGpt4);
    const bool newline = spaces[i] == 0x0Au || spaces[i] == 0x0Du;
    if (!newline) {
      LLM_CHECK_MSG(gpt4.size() == 3, name << " в GPT-4 дал " << gpt4.size()
                                           << " кусков вместо 3");
      LLM_CHECK_MSG(gpt4[1] == space && gpt4[2] == space + "b",
                    name << " в GPT-4 разбился не так: '" << gpt4[1] << "' | '"
                         << gpt4[2] << "'");
    } else {
      // Перевод строки в GPT-4 идёт отдельной ветвью \s*[\r\n]+ и к слову не
      // прилипает: класс перед \p{L}+ его как раз исключает.
      LLM_CHECK_MSG(gpt4.size() == 3, name << " в GPT-4 дал " << gpt4.size()
                                           << " кусков вместо 3");
      LLM_CHECK_MSG(gpt4[1] == space + space && gpt4[2] == "b",
                    name << " в GPT-4 разбился не так: '" << gpt4[1] << "' | '"
                         << gpt4[2] << "'");
    }
  }

  // U+200B пробелом не является, что бы ни говорило его название.
  std::string zero_width;
  llm::append_utf8(0x200Bu, &zero_width);
  expect_split("a" + zero_width + "b", kGpt2, {"a", zero_width, "b"});
}

LLM_TEST(Pretokenize, QwenPatternIsItsOwnRule) {
  // Образец Qwen выписан дословно из их исходника
  // (tokenization_qwen3_5.py:25, PRETOKENIZE_REGEX) и обязан опознаваться
  // своим правилом, а НЕ правилом GPT-4. Второе важнее первого: образцы
  // похожи, отличий три, и каждое меняет номера токенов — то есть подмена
  // одного другим ничем себя не выдала бы.
  const std::string qwen =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|"
      "\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|"
      "\\s+";

  llm::PretokenizeRule rule = kGpt2;
  LLM_CHECK(llm::recognize_pretokenizer(qwen, &rule));
  LLM_CHECK_MSG(rule == kQwen3, "образец Qwen опознан не своим правилом");

  // Запись правила отдаётся наружу той же строкой, какой пришла: по ней
  // составляется сообщение об отказе, и расхождение сбивало бы с толку.
  LLM_CHECK_EQ(std::string(llm::pretokenizer_pattern(kQwen3)), qwen);

  // Два прежних образца по-прежнему опознаются своими правилами.
  LLM_CHECK(
      llm::recognize_pretokenizer(llm::pretokenizer_pattern(kGpt2), &rule));
  LLM_CHECK(rule == kGpt2);
  LLM_CHECK(
      llm::recognize_pretokenizer(llm::pretokenizer_pattern(kGpt4), &rule));
  LLM_CHECK(rule == kGpt4);

  // А незнакомое выражение — по-прежнему отказ. Взято похожее на образец
  // Qwen, с одним изменённым местом: именно такое и опасно принять за своё.
  std::string almost = qwen;
  const std::size_t at = almost.find("\\p{N}| ?");
  LLM_CHECK(at != std::string::npos);
  almost.replace(at, 6, "\\p{N}{1,2}");
  LLM_CHECK(!llm::recognize_pretokenizer(almost, &rule));
}

LLM_TEST(Pretokenize, QwenSplitsWhereItsPatternDiffersFromGpt4) {
  // Три отличия образца Qwen от образца GPT-4, каждое своим случаем, и рядом
  // с каждым разбиение по GPT-4 — чтобы видно было, что правило не подменено
  // соседним.
  //
  // Ожидаемые разбиения получены ВНЕШНЕЙ сверкой, а не выписаны по
  // рассуждению: их выражение переведено в классы, которые понимает штатный
  // модуль re (\p{L}, \p{M}, \p{N} заменены наборами диапазонов из
  // unicodedata, \s — набором White_Space), и разбиение считал движок Python
  // вместе со всеми откатами и жадностью. Сверка шла на 4053 случаях на
  // каждое правило — отобранные вручную плюс случайный корпус из точек,
  // стоящих на границах разрядов, — и дала ноль расхождений. Заодно она
  // прогналась на правиле GPT-4, где реализация проверена давно: это
  // подтверждает, что верна сама сверка.
  //
  // Постоянной проверкой оставлен этот набор: Python в тестах нет.

  // Отличие первое: \p{N} вместо \p{N}{1,3} — каждая цифра отдельно.
  expect_split("1234567", kQwen3, {"1", "2", "3", "4", "5", "6", "7"});
  expect_split("1234567", kGpt4, {"123", "456", "7"});
  expect_split(" year 2024 and 10", kQwen3,
               {" year", " ", "2", "0", "2", "4", " and", " ", "1", "0"});
  expect_split(" year 2024 and 10", kGpt4,
               {" year", " ", "202", "4", " and", " ", "10"});

  // Отличие второе: [\p{L}\p{M}]+ — комбинирующий знак идёт с буквой.
  // U+0301 — акут. Строка "a" + акут + "b" у Qwen один кусок, у GPT-4 два.
  //
  // Литерал разорван нарочно: "\xCC\x81b" компилятор прочитал бы как ОДНУ
  // шестнадцатеричную последовательность \x81b, потому что b — тоже
  // шестнадцатеричная цифра. С -Werror это ошибка сборки, без него было бы
  // молча не то.
  const std::string acute = "\xCC\x81";
  expect_split("a" + acute + "b", kQwen3, {"a" + acute + "b"});
  expect_split("a" + acute + "b", kGpt4, {"a", acute + "b"});

  // То же на настоящем письме: арабское слово с огласовками. У GPT-4 оно
  // рассыпается на пять кусков, у Qwen остаётся одним — вот зачем им это
  // отличие.
  const std::string arabic =
      "\xD8\xB9\xD9\x8E\xD8\xB1\xD9\x8E\xD8\xA8\xD9\x90\xD9\x8A\xD9\x91";
  expect_split(arabic, kQwen3, {arabic});
  expect_split(arabic, kGpt4,
               {"\xD8\xB9", "\xD9\x8E\xD8\xB1", "\xD9\x8E\xD8\xA8",
                "\xD9\x90\xD9\x8A", "\xD9\x91"});

  // И тайское слово с тоном.
  const std::string thai = "\xE0\xB8\x81\xE0\xB9\x89\xE0\xB8\xB2\xE0\xB8\xA7";
  expect_split(thai, kQwen3, {thai});
  expect_split(thai, kGpt4,
               {"\xE0\xB8\x81", "\xE0\xB9\x89\xE0\xB8\xB2\xE0\xB8\xA7"});

  // Отличие третье: разряд прочих символов исключает знаки. "e" + акут,
  // затем "!" + акут. У Qwen знак уходит к букве, а второй — к восклицанию по
  // необязательному ведущему символу; у GPT-4 знак «прочий», и первый кусок
  // остаётся одной буквой.
  expect_split("e\xCC\x81!\xCC\x81", kQwen3, {"e\xCC\x81", "!\xCC\x81"});
  expect_split("e\xCC\x81!\xCC\x81", kGpt4, {"e", "\xCC\x81!\xCC\x81"});

  // И случай, который отличает ТОЛЬКО третье отличие, то есть исключение
  // знаков из разряда прочих символов. Нужен он потому, что без него порча
  // «знаки остались прочими» проходила молча: почти всюду знак успевает уйти
  // в буквенную ветвь раньше. Здесь не успевает — перед ним два знака
  // пунктуации, и буквенная ветвь на них не срабатывает ни с ведущим
  // символом, ни без него.
  expect_split("!!" + acute, kQwen3, {"!!", acute});
  expect_split("!!" + acute, kGpt4, {"!!" + acute});
  expect_split("!!" + acute + acute + "!", kQwen3, {"!!", acute + acute, "!"});
  expect_split("!!" + acute + acute + "!", kGpt4, {"!!" + acute + acute + "!"});

  // Составленное «é» (U+00E9) — буква, а не буква со знаком, и разбиение у
  // двух записей одного слова поэтому разное. Это и есть то, что лечит NFC,
  // которой у нас нет: разбиение зависит от записи, а не только от смысла.
  expect_split("caf\xC3\xA9 cafe\xCC\x81", kQwen3,
               {"caf\xC3\xA9", " cafe\xCC\x81"});
  expect_split("caf\xC3\xA9 cafe\xCC\x81", kGpt4,
               {"caf\xC3\xA9", " cafe", "\xCC\x81"});

  // Сокращения и пробельные ветви у Qwen те же, что у GPT-4: общий хвост
  // выражения один и тот же, и это тоже стоит закрепить.
  expect_split("don't  stop\n\n", kQwen3, {"don", "'t", " ", " stop", "\n\n"});
  expect_split("don't  stop\n\n", kGpt4, {"don", "'t", " ", " stop", "\n\n"});
}

LLM_TEST(Pretokenize, Qwen2PatternIsItsOwnRule) {
  // Образец Qwen2 выписан здесь дословно (так он записан в комментарии к
  // LLAMA_VOCAB_PRE_TYPE_QWEN2 в llama-vocab.cpp) и обязан опознаваться своим
  // правилом, а не GPT-4 и не Qwen3.
  const std::string qwen2 =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
      "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  llm::PretokenizeRule rule = kGpt2;
  LLM_CHECK(llm::recognize_pretokenizer(qwen2, &rule));
  LLM_CHECK(rule == llm::PretokenizeRule::kQwen2);
  LLM_CHECK_EQ(std::string(llm::pretokenizer_pattern(rule)), qwen2);

  // От GPT-4 — цифры по одной; больше ничем. Тексты без цифр режутся так же.
  expect_split("1234567", llm::PretokenizeRule::kQwen2,
               {"1", "2", "3", "4", "5", "6", "7"});
  expect_split("x 42y", llm::PretokenizeRule::kQwen2,
               {"x", " ", "4", "2", "y"});
  const std::string plain = "It's  a (test)\n\n  of   things.";
  LLM_CHECK(split(plain, llm::PretokenizeRule::kQwen2) == split(plain, kGpt4));
}
