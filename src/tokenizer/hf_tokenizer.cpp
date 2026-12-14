#include "tokenizer/hf_tokenizer.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

#include "core/check.h"
#include "serialize/json.h"
#include "tokenizer/utf8.h"

namespace llm {
namespace {

using serialize::JsonDocument;
using serialize::JsonValue;

// Разделитель в ключе пары. Взят символ, которого в байтовом алфавите нет:
// алфавит состоит из печатных знаков и точек выше U+0100, а пробел в нём
// отображён в «Ġ». Значит пробел как разделитель однозначен.
const char kPairSeparator = ' ';

std::string pair_key(const std::string& left, const std::string& right) {
  return left + kPairSeparator + right;
}

bool field_is_empty(const JsonValue& parent, StrView name) {
  const JsonValue value = parent.find(name);
  if (!value.defined() || value.is_null()) {
    return true;
  }
  return value.is_string() && value.text().empty();
}

// «▁» (U+2581) — то, во что нормализатор превращает пробел.
const char* const kSpaceMark = "\xE2\x96\x81";

// Строка шаблона вида {"String": "x"} или просто "x".
bool pattern_string(const JsonValue& pattern, std::string* out) {
  if (!pattern.defined() || !pattern.is_object() || !pattern.has("String")) {
    return false;
  }
  const JsonValue value = pattern.field("String");
  if (!value.is_string()) {
    return false;
  }
  *out = value.text();
  return true;
}

// Нормализатор Replace(" " -> "▁"), и только он.
bool is_space_replace(const JsonValue& item) {
  if (!item.defined() || !item.is_object() ||
      item.field("type").text() != "Replace") {
    return false;
  }
  std::string from;
  return pattern_string(item.field("pattern"), &from) && from == " " &&
         item.field("content").text() == kSpaceMark;
}

// Декодерный Replace("▁" -> " ").
bool is_mark_replace(const JsonValue& item) {
  if (!item.defined() || !item.is_object() ||
      item.field("type").text() != "Replace") {
    return false;
  }
  std::string from;
  return pattern_string(item.field("pattern"), &from) && from == kSpaceMark &&
         item.field("content").text() == " ";
}

int hex_digit(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  return -1;
}

// «<0xXX>» -> байт, иначе -1.
int byte_of_token(const std::string& token) {
  if (token.size() != 6 || token.compare(0, 3, "<0x") != 0 || token[5] != '>') {
    return -1;
  }
  const int high = hex_digit(token[3]);
  const int low = hex_digit(token[4]);
  return high < 0 || low < 0 ? -1 : high * 16 + low;
}

}  // namespace

void HfTokenizer::build_byte_alphabet() {
  // Правило из GPT-2: печатные знаки отображаются сами в себя, остальные —
  // в кодовые точки начиная с U+0100 по порядку. Печатными считаются
  // '!'..'~', 0xA1..0xAC и 0xAE..0xFF.
  bool printable[256];
  for (int i = 0; i < 256; ++i) {
    printable[i] = false;
  }
  for (int i = '!'; i <= '~'; ++i) {
    printable[i] = true;
  }
  for (int i = 0xA1; i <= 0xAC; ++i) {
    printable[i] = true;
  }
  for (int i = 0xAE; i <= 0xFF; ++i) {
    printable[i] = true;
  }

  uint32_t next = 256;
  for (int i = 0; i < 256; ++i) {
    byte_to_code_[i] = printable[i] ? static_cast<uint32_t>(i) : next++;
    code_to_byte_[byte_to_code_[i]] = i;
  }
}

HfTokenizer HfTokenizer::parse(const std::string& text,
                               const std::string& origin) {
  const JsonDocument document = JsonDocument::parse(text);
  const JsonValue root = document.root();
  LLM_CHECK_MSG(root.is_object(), origin << ": tokenizer.json не объект");

  HfTokenizer out;
  out.build_byte_alphabet();

  // --- модель ---

  const JsonValue model = root.field("model");
  LLM_CHECK_MSG(model.field("type").text() == "BPE",
                origin << ": model.type=\"" << model.field("type").text()
                       << "\", а мы умеем только BPE");

  // Всё, что меняет разбор и чего у нас нет, — отказ. Молча пропустить
  // byte_fallback или суффикс конца слова значит разбить текст иначе, чем
  // разбивал автор модели.
  out.sentencepiece_ = model.has("byte_fallback") &&
                       model.field("byte_fallback").is_bool() &&
                       model.field("byte_fallback").boolean();
  LLM_CHECK_MSG(out.sentencepiece_ || field_is_empty(model, "unk_token"),
                origin << ": задан unk_token; при байтовом алфавите он не "
                          "нужен, и его наличие означает другой разбор");
  LLM_CHECK_MSG(field_is_empty(model, "continuing_subword_prefix"),
                origin << ": задан continuing_subword_prefix");
  LLM_CHECK_MSG(field_is_empty(model, "end_of_word_suffix"),
                origin << ": задан end_of_word_suffix");
  LLM_CHECK_MSG(!model.has("dropout") || model.field("dropout").is_null(),
                origin << ": задан dropout — он вносит случайность в разбор");
  if (out.sentencepiece_) {
    LLM_CHECK_MSG(!field_is_empty(model, "unk_token"),
                  origin << ": byte_fallback без unk_token: символ, для "
                            "которого нет всех байтовых токенов, некуда "
                            "отправить");
    out.unk_token_ = model.field("unk_token").text();
    out.fuse_unk_ = model.has("fuse_unk") &&
                    model.field("fuse_unk").is_bool() &&
                    model.field("fuse_unk").boolean();
  }

  out.ignore_merges_ = model.has("ignore_merges") &&
                       model.field("ignore_merges").is_bool() &&
                       model.field("ignore_merges").boolean();

  const JsonValue vocab = model.field("vocab");
  LLM_CHECK_MSG(vocab.is_object(), origin << ": model.vocab не объект");

  // Номер токена — это индекс в таблице, которую мы сейчас заведём, и брать
  // его из файла как есть нельзя по двум причинам.
  //
  // Первая: в JSON целое доходит до 2^53, а таблица индексируется int32_t.
  // Номер 4294967296 при простом приведении обращался в ноль — и это не
  // отказ, а другой словарь: токен молча занимал чужое место, проверка на
  // повтор ничего не замечала, и модель получала номера, которых не видела.
  //
  // Вторая: длина таблицы — наибольший номер плюс один, и номер в два
  // миллиарда (в int32_t он помещается) просил бы под неё 68 ГБ, то есть
  // отказ приходил бы из аллокатора, без единого слова о файле. Предел ниже
  // взят не круглым числом, а от самого файла: словарь в tokenizer.json
  // плотный, номера идут подряд от нуля, и запас в шестнадцать раз
  // отличает редкий словарь от испорченного.
  const int64_t id_limit = 16 * static_cast<int64_t>(vocab.size()) + 1024;

  int32_t highest = -1;
  std::vector<std::pair<int32_t, std::string>> entries;
  entries.reserve(vocab.size());
  for (std::size_t i = 0; i < vocab.size(); ++i) {
    const int64_t raw = vocab.value_at(i).integer();
    LLM_CHECK_MSG(raw >= 0 && raw < id_limit,
                  origin << ": номер токена " << raw << " при словаре из "
                         << vocab.size() << " записей");
    const int32_t id = static_cast<int32_t>(raw);
    entries.push_back(std::make_pair(id, vocab.key_at(i)));
    highest = id > highest ? id : highest;
  }
  out.id_to_token_.assign(static_cast<std::size_t>(highest + 1), std::string());
  std::vector<bool> filled(static_cast<std::size_t>(highest + 1), false);
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const std::size_t id = static_cast<std::size_t>(entries[i].first);
    LLM_CHECK_MSG(!filled[id],
                  origin << ": номер " << entries[i].first << " занят дважды");
    out.id_to_token_[id] = entries[i].second;
    filled[id] = true;
    out.token_to_id_[entries[i].second] = entries[i].first;
  }

  // --- слияния ---

  const JsonValue merges = model.field("merges");
  LLM_CHECK_MSG(merges.is_array(), origin << ": model.merges не массив");
  for (std::size_t i = 0; i < merges.size(); ++i) {
    const JsonValue item = merges.at(i);
    std::string left;
    std::string right;
    if (item.is_string()) {
      // Старая запись: «левое правое» одной строкой.
      const std::string line = item.text();
      const std::size_t space = line.find(' ');
      LLM_CHECK_MSG(space != std::string::npos,
                    origin << ": слияние без пробела: " << line);
      left = line.substr(0, space);
      right = line.substr(space + 1);
    } else {
      // Новая запись: пара строк.
      LLM_CHECK_MSG(item.is_array() && item.size() == 2,
                    origin << ": слияние не пара");
      left = item.at(0).text();
      right = item.at(1).text();
    }
    // Ранг — это номер в списке, и дубликаты значения не меняют: побеждает
    // первое вхождение, как в эталонной реализации.
    const std::string key = pair_key(left, right);
    if (out.merge_rank_.find(key) == out.merge_rank_.end()) {
      out.merge_rank_[key] = static_cast<int32_t>(i);
    }
  }

  // --- добавленные токены ---

  if (root.has("added_tokens")) {
    const JsonValue added = root.field("added_tokens");
    LLM_CHECK_MSG(added.is_array(), origin << ": added_tokens не массив");
    for (std::size_t i = 0; i < added.size(); ++i) {
      const JsonValue item = added.at(i);
      HfAddedToken token;
      // Тот же предел, что и у словаря: добавленные токены тоже расширяют
      // таблицу, и расширяют её как раз до своего номера.
      const int64_t raw = item.field("id").integer();
      LLM_CHECK_MSG(raw >= 0 && raw < id_limit,
                    origin << ": добавленный токен с номером " << raw
                           << " при словаре из " << vocab.size() << " записей");
      token.id = static_cast<int32_t>(raw);
      token.content = item.field("content").text();
      token.special = item.has("special") && item.field("special").is_bool() &&
                      item.field("special").boolean();
      out.added_tokens_.push_back(token);

      // Добавленные токены могут отсутствовать в словаре модели — тогда их
      // надо знать отдельно, иначе decode вернёт пустоту.
      if (static_cast<std::size_t>(token.id) >= out.id_to_token_.size()) {
        out.id_to_token_.resize(static_cast<std::size_t>(token.id) + 1);
      }
      if (out.id_to_token_[static_cast<std::size_t>(token.id)].empty()) {
        out.id_to_token_[static_cast<std::size_t>(token.id)] = token.content;
      }
    }
    // Длинные вперёд: при пересекающихся записях выигрывать должна длинная,
    // иначе «<|endoftext|>» распадётся на «<|end» и остаток.
    //
    // Устойчивая сортировка: на разбор порядок среди записей одной длины не
    // влияет (две разные записи одной длины не могут совпасть в одном месте),
    // но added_tokens() отдаётся наружу, и пусть он не зависит от того, чья
    // это стандартная библиотека.
    std::stable_sort(out.added_tokens_.begin(), out.added_tokens_.end(),
                     [](const HfAddedToken& a, const HfAddedToken& b) {
                       return a.content.size() > b.content.size();
                     });
  }

  if (out.sentencepiece_) {
    for (int b = 0; b < 256; ++b) {
      static const char* const kDigits = "0123456789ABCDEF";
      std::string name = "<0x";
      name.push_back(kDigits[b / 16]);
      name.push_back(kDigits[b % 16]);
      name.push_back('>');
      if (out.token_to_id_.find(name) != out.token_to_id_.end()) {
        out.byte_token_[b] = name;
      }
    }
    LLM_CHECK_MSG(
        out.token_id(out.unk_token_) >= 0,
        origin << ": unk_token " << out.unk_token_ << " нет в словаре");
    out.read_sentencepiece_stages(root, origin);
    out.read_post_processor(root, origin, true);
    return out;
  }

  // --- нормализация ---
  //
  // Поле normalizer задаёт преобразование текста ДО разбиения. До сих пор оно
  // не читалось вовсе, и это была настоящая дыра, а не недоделка: файл с
  // нормализатором загружался молча и токенизировал иначе, чем у автора. У
  // Qwen3.5, например, стоит NFC (их tokenization_qwen3_5.py:68).
  //
  // Молчание здесь хуже отказа ровно по той причине, что изложена в заголовке
  // pretokenize.h. Текст с разложенными символами — «é» как «e» и
  // комбинирующий акут — дал бы другие номера токенов, а выглядел бы как
  // обычный текст: ни падения, ни бессмыслицы, только ответ не по делу.
  //
  // Нормализации у нас нет никакой, поэтому отвергается любая. Когда
  // появится NFC, здесь встанет её имя, а не общее разрешение: остальные
  // (NFD, NFKC, Lowercase, Replace) — разные преобразования.
  const JsonValue normalizer = root.find("normalizer");
  if (normalizer.defined() && !normalizer.is_null()) {
    const JsonValue type = normalizer.find("type");
    const std::string name =
        type.defined() && type.is_string() ? type.text() : "(без типа)";
    LLM_CHECK_MSG(false, origin
                             << ": задан нормализатор " << name
                             << ", а мы текст не нормализуем вовсе. Пропустить "
                                "это молча нельзя: нормализация меняет номера "
                                "токенов на части текстов, и модель получит не "
                                "тот вход, ничем этого не выдав");
  }

  // --- предтокенизатор ---

  const JsonValue pre = root.find("pre_tokenizer");
  LLM_CHECK_MSG(pre.defined() && !pre.is_null(),
                origin << ": нет pre_tokenizer, а от него зависит разбиение");

  const std::string kind = pre.field("type").text();
  bool recognized = false;
  if (kind == "ByteLevel") {
    // Классический GPT-2: сам ByteLevel применяет своё выражение.
    const bool uses_regex =
        !pre.has("use_regex") || pre.field("use_regex").boolean();
    LLM_CHECK_MSG(uses_regex,
                  origin << ": ByteLevel без use_regex и без Split — текст "
                            "не разбивается вовсе, и такого мы не видели");
    out.rule_ = PretokenizeRule::kGpt2;
    recognized = true;
    out.add_prefix_space_ =
        pre.has("add_prefix_space") && pre.field("add_prefix_space").boolean();
  } else if (kind == "Sequence") {
    const JsonValue list = pre.field("pretokenizers");
    LLM_CHECK_MSG(list.is_array(), origin << ": pretokenizers не массив");
    for (std::size_t i = 0; i < list.size(); ++i) {
      const JsonValue item = list.at(i);
      const std::string item_kind = item.field("type").text();
      if (item_kind == "Split") {
        const JsonValue pattern = item.field("pattern");
        LLM_CHECK_MSG(pattern.has("Regex"),
                      origin << ": Split не по регулярному выражению");
        const std::string expression = pattern.field("Regex").text();
        LLM_CHECK_MSG(
            recognize_pretokenizer(expression, &out.rule_),
            origin << ": незнакомый образец разбиения.\n  " << expression
                   << "\nРазбирать произвольные выражения мы не умеем: "
                      "написать половину движка значит завести собственный "
                      "набор расхождений с эталоном, а неверное разбиение "
                      "ничем себя не выдаёт. Известны два образца:\n  "
                   << pretokenizer_pattern(PretokenizeRule::kGpt2) << "\n  "
                   << pretokenizer_pattern(PretokenizeRule::kGpt4));
        recognized = true;
      } else if (item_kind == "ByteLevel") {
        out.add_prefix_space_ = item.has("add_prefix_space") &&
                                item.field("add_prefix_space").boolean();
      } else {
        LLM_CHECK_MSG(false,
                      origin << ": в Sequence неизвестный шаг " << item_kind);
      }
    }
  } else {
    LLM_CHECK_MSG(false,
                  origin << ": pre_tokenizer типа " << kind << " не знаком");
  }
  LLM_CHECK_MSG(recognized, origin << ": не удалось определить разбиение");

  // --- декодер ---

  if (root.has("decoder") && !root.field("decoder").is_null()) {
    const JsonValue decoder = root.field("decoder");
    const std::string decoder_kind = decoder.field("type").text();
    LLM_CHECK_MSG(decoder_kind == "ByteLevel" || decoder_kind == "Sequence",
                  origin << ": декодер типа " << decoder_kind
                         << " не знаком; при байтовом алфавите ожидается "
                            "ByteLevel");
  }

  out.read_post_processor(root, origin, false);
  return out;
}

void HfTokenizer::read_sentencepiece_stages(const JsonValue& root,
                                            const std::string& origin) {
  // Особые токены вырезаются из СЫРОГО текста, а нормализатор работает уже
  // на промежутках. Токен, помеченный normalized, в эталоне ищется в
  // нормализованном тексте; пока в его записи нет ни пробела, ни «▁», оба
  // поиска совпадают. Остальное — отказ, а не молчаливое расхождение.
  const JsonValue added = root.find("added_tokens");
  if (added.defined() && added.is_array()) {
    for (std::size_t i = 0; i < added.size(); ++i) {
      const JsonValue item = added.at(i);
      const char* const flags[] = {"lstrip", "rstrip", "single_word"};
      for (std::size_t f = 0; f < 3; ++f) {
        LLM_CHECK_MSG(!item.has(flags[f]) || !item.field(flags[f]).is_bool() ||
                          !item.field(flags[f]).boolean(),
                      origin << ": у добавленного токена "
                             << item.field("content").text() << " задан "
                             << flags[f] << ", а мы его не разбираем");
      }
      const std::string content = item.field("content").text();
      const bool normalized = item.has("normalized") &&
                              item.field("normalized").is_bool() &&
                              item.field("normalized").boolean();
      LLM_CHECK_MSG(
          !normalized || (content.find(' ') == std::string::npos &&
                          content.find(kSpaceMark) == std::string::npos),
          origin << ": добавленный токен \"" << content
                 << "\" нормализуемый и содержит пробел или «▁»");
    }
  }

  const JsonValue normalizer = root.find("normalizer");
  bool normalizer_ok = false;
  if (normalizer.defined() && normalizer.is_object()) {
    if (is_space_replace(normalizer)) {
      normalizer_ok = true;
    } else if (normalizer.field("type").text() == "Sequence") {
      const JsonValue list = normalizer.field("normalizers");
      normalizer_ok = list.is_array() && list.size() > 0;
      for (std::size_t i = 0; normalizer_ok && i < list.size(); ++i) {
        normalizer_ok = is_space_replace(list.at(i));
      }
    }
  }
  LLM_CHECK_MSG(normalizer_ok,
                origin << ": в символьном режиме ожидается нормализатор "
                          "Replace(\" \" -> \"▁\") и никакой другой; всё "
                          "иное разбивает текст иначе");

  // Split по пробелу после такого нормализатора — пустая операция: пробелов
  // в тексте уже нет. Принимается ровно эта форма (или её отсутствие).
  const JsonValue pre = root.find("pre_tokenizer");
  if (pre.defined() && !pre.is_null()) {
    std::string separator;
    const bool ok = pre.is_object() && pre.field("type").text() == "Split" &&
                    pattern_string(pre.field("pattern"), &separator) &&
                    separator == " " &&
                    pre.field("behavior").text() == "MergedWithPrevious" &&
                    !(pre.has("invert") && pre.field("invert").is_bool() &&
                      pre.field("invert").boolean());
    LLM_CHECK_MSG(ok, origin << ": pre_tokenizer этого вида в символьном "
                                "режиме не знаком");
  }

  // Декодер: «▁» -> пробел, затем байтовые токены в текст. Fuse только
  // склеивает строки, и на результат не влияет.
  const JsonValue decoder = root.find("decoder");
  bool saw_replace = false;
  bool saw_bytes = false;
  bool decoder_ok = decoder.defined() && decoder.is_object() &&
                    decoder.field("type").text() == "Sequence";
  if (decoder_ok) {
    const JsonValue list = decoder.field("decoders");
    decoder_ok = list.is_array();
    for (std::size_t i = 0; decoder_ok && i < list.size(); ++i) {
      const JsonValue item = list.at(i);
      const std::string kind = item.field("type").text();
      if (is_mark_replace(item)) {
        saw_replace = true;
      } else if (kind == "ByteFallback") {
        saw_bytes = true;
      } else if (kind != "Fuse") {
        decoder_ok = false;
      }
    }
  }
  LLM_CHECK_MSG(decoder_ok && saw_replace && saw_bytes,
                origin << ": в символьном режиме ожидается декодер "
                          "Sequence[Replace(\"▁\" -> \" \"), ByteFallback, "
                          "Fuse]");
}

void HfTokenizer::read_post_processor(const JsonValue& root,
                                      const std::string& origin, bool strict) {
  const JsonValue post = root.find("post_processor");
  if (!post.defined() || post.is_null()) {
    return;
  }
  // Шаблон «особые токены, затем $A» — единственная форма, которую мы
  // понимаем. Всё остальное (пары последовательностей, суффиксы) модель
  // получила бы на входе, а мы бы об этом не знали.
  bool ok = post.is_object() &&
            post.field("type").text() == "TemplateProcessing" &&
            post.field("single").is_array();
  std::vector<int32_t> prefix;
  if (ok) {
    const JsonValue single = post.field("single");
    bool saw_sequence = false;
    for (std::size_t i = 0; ok && i < single.size(); ++i) {
      const JsonValue item = single.at(i);
      if (item.has("Sequence")) {
        ok = !saw_sequence && item.field("Sequence").field("id").text() == "A";
        saw_sequence = true;
      } else if (item.has("SpecialToken") && !saw_sequence) {
        const std::string name = item.field("SpecialToken").field("id").text();
        int32_t id = token_id(name);
        for (std::size_t a = 0; id < 0 && a < added_tokens_.size(); ++a) {
          if (added_tokens_[a].content == name) {
            id = added_tokens_[a].id;
          }
        }
        ok = id >= 0;
        prefix.push_back(id);
      } else {
        ok = false;
      }
    }
    ok = ok && saw_sequence;
  }
  LLM_CHECK_MSG(ok || !strict,
                origin << ": post_processor такого вида не знаком");
  if (ok) {
    template_prefix_ = prefix;
  }
}

HfTokenizer HfTokenizer::load(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return parse(buffer.str(), path);
}

int32_t HfTokenizer::token_id(const std::string& content) const {
  const std::unordered_map<std::string, int32_t>::const_iterator found =
      token_to_id_.find(content);
  return found == token_to_id_.end() ? -1 : found->second;
}

const std::string& HfTokenizer::token_text(int32_t id) const {
  LLM_CHECK_MSG(
      id >= 0 && static_cast<std::size_t>(id) < id_to_token_.size(),
      "номер токена " << id << " вне словаря размера " << id_to_token_.size());
  return id_to_token_[static_cast<std::size_t>(id)];
}

void HfTokenizer::apply_merges(std::vector<std::string>* symbols) const {
  // Всегда применяется пара с наименьшим рангом из имеющихся, а не первая
  // слева. Порядок здесь не украшение: он и определяет, во что сложится
  // слово.
  while (symbols->size() > 1) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    std::size_t best_at = 0;
    bool found = false;

    for (std::size_t i = 0; i + 1 < symbols->size(); ++i) {
      const std::unordered_map<std::string, int32_t>::const_iterator rank =
          merge_rank_.find(pair_key((*symbols)[i], (*symbols)[i + 1]));
      if (rank != merge_rank_.end() && rank->second < best_rank) {
        best_rank = rank->second;
        best_at = i;
        found = true;
      }
    }
    if (!found) {
      return;
    }

    // Выбранная пара заменяется ВЕЗДЕ за один проход, слева направо и без
    // перекрытий, а не в одном месте с новым поиском минимума.
    //
    // Результат от этого не меняется, и это не предположение. Слияние ранга r
    // порождает токен, который в словаре появился на шаге r, поэтому входить
    // он может только в слияния более поздние: минимум ранга по ходу работы
    // не убывает. Новых вхождений самой пары замена тоже не создаёт — новые
    // соседства идут по склейке, а она ни одной из половин не равна. Значит
    // проход по всем вхождениям и есть то, что дала бы замена по одному.
    //
    // У этого рассуждения есть посылка, и её стоит назвать вслух: список
    // слияний получен обучением BPE, то есть склейка стоит в нём ПОЗЖЕ обеих
    // своих половин. Список, собранный руками и это нарушающий, — скажем, с
    // парой (ab, c) рангом ноль при (a, b) рангом пять — сделал бы минимум
    // убывающим, и тогда замена по одному пошла бы другим путём. Эталонная
    // реализация держится на том же свойстве: она разбирает очередь по
    // наименьшему рангу и тоже полагается на его неубывание. То есть с
    // настоящим файлом расхождения нет, а с подделанным его нет и у эталона.
    //
    // Меняется цена. По одному вхождению за поиск получался квадрат от длины
    // куска, и на куске из 8000 пробелов — а такой даёт любая строка из одних
    // пробелов, правило \s+ её не режет — разбор занимал 1.45 с при шести
    // токенах на выходе; вдвое длиннее кусок — вчетверо дольше разбор.
    // С проходом целиком тот же кусок разбирается за 0.002 с, и время растёт
    // уже линейно: 256000 пробелов — 0.051 с вместо примерно получаса.
    const std::string left = (*symbols)[best_at];
    const std::string right = (*symbols)[best_at + 1];
    std::vector<std::string> merged;
    merged.reserve(symbols->size());
    std::size_t i = 0;
    while (i < symbols->size()) {
      if (i + 1 < symbols->size() && (*symbols)[i] == left &&
          (*symbols)[i + 1] == right) {
        merged.push_back(left + right);
        i += 2;
      } else {
        merged.push_back((*symbols)[i]);
        ++i;
      }
    }
    symbols->swap(merged);
  }
}

std::vector<int32_t> HfTokenizer::encode(StrView text) const {
  std::vector<int32_t> out;
  if (text.empty()) {
    return out;
  }

  // Особые токены вырезаются до всего остального: в слияниях они не
  // участвуют. Поиск идёт по самой длинной записи вперёд, поэтому вложенные
  // записи не дробят друг друга.
  const std::string source = text.to_string();

  std::vector<std::pair<std::size_t, std::size_t>> specials;  // начало, длина
  std::vector<int32_t> special_ids;
  for (std::size_t at = 0; at < source.size();) {
    bool matched = false;
    for (std::size_t i = 0; i < added_tokens_.size(); ++i) {
      const std::string& content = added_tokens_[i].content;
      if (!content.empty() &&
          source.compare(at, content.size(), content) == 0) {
        specials.push_back(std::make_pair(at, content.size()));
        special_ids.push_back(added_tokens_[i].id);
        at += content.size();
        matched = true;
        break;
      }
    }
    if (!matched) {
      ++at;
    }
  }

  std::size_t position = 0;
  for (std::size_t i = 0; i <= specials.size(); ++i) {
    const std::size_t stop =
        i < specials.size() ? specials[i].first : source.size();
    if (stop > position) {
      // Ведущий пробел добавляется каждому обычному промежутку, а не тексту
      // целиком. Так устроен эталон: особые токены вырезаются первыми, и
      // предтокенизатор запускается на каждом оставшемся куске отдельно —
      // значит и add_prefix_space срабатывает на каждом. Разница видна, как
      // только особый токен стоит не в начале: у «hello<|endoftext|>hello»
      // второе «hello» тоже обязано получить пробел.
      std::string piece(source, position, stop - position);
      if (sentencepiece_) {
        encode_sentencepiece(piece, &out);
      } else {
        if (add_prefix_space_ && piece[0] != ' ') {
          piece.insert(piece.begin(), ' ');
        }
        const StrView segment(piece.data(), piece.size());
        const std::vector<StrView> chunks = pretokenize(segment, rule_);
        for (std::size_t c = 0; c < chunks.size(); ++c) {
          // Каждый байт куска — отдельный символ байтового алфавита.
          std::vector<std::string> symbols;
          symbols.reserve(chunks[c].size());
          for (std::size_t b = 0; b < chunks[c].size(); ++b) {
            const unsigned char byte = static_cast<unsigned char>(chunks[c][b]);
            std::string symbol;
            append_utf8(byte_to_code_[byte], &symbol);
            symbols.push_back(symbol);
          }
          // ignore_merges: кусок, целиком лежащий в словаре, — готовый токен.
          // Без этого признака тот же кусок собирается слияниями и обычно
          // даёт тот же номер, но не обязан: список слияний может не доводить
          // до него (у словарей, переведённых из tiktoken, так бывает).
          if (ignore_merges_) {
            std::string whole;
            for (std::size_t s = 0; s < symbols.size(); ++s) {
              whole += symbols[s];
            }
            const int32_t id = token_id(whole);
            if (id >= 0) {
              out.push_back(id);
              continue;
            }
          }
          apply_merges(&symbols);

          for (std::size_t s = 0; s < symbols.size(); ++s) {
            const int32_t id = token_id(symbols[s]);
            // При байтовом алфавите каждый одиночный байт обязан быть в
            // словаре, поэтому недостижимо. Но если словарь неполный, лучше
            // сказать об этом, чем подставить произвольный номер.
            LLM_CHECK_MSG(id >= 0,
                          "в словаре нет токена '" << symbols[s] << "'");
            out.push_back(id);
          }
        }
      }
    }
    if (i < specials.size()) {
      out.push_back(special_ids[i]);
      position = specials[i].first + specials[i].second;
    }
  }
  return out;
}

void HfTokenizer::apply_merges_queue(std::vector<std::string>* symbols) const {
  const std::size_t n = symbols->size();
  if (n < 2) {
    return;
  }
  // Односвязный список по индексам и очередь пар. Запись в очереди может
  // устареть, когда соседи слились; вместо удаления записей каждому узлу
  // ведётся номер версии, и устаревшая запись при извлечении просто
  // отбрасывается. Достаточно двух проверок. Левый узел мог умереть,
  // поглощённый своим левым соседом. У правого мог измениться символ, когда он
  // сам поглотил следующего. Больше записи устаревать нечем: правый узел
  // умирает только внутри слияния, которое и извлекло эту запись, а левый
  // меняет символ, лишь поглотив правого.
  const std::size_t kNone = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> next(n);
  std::vector<std::size_t> prev(n);
  std::vector<uint32_t> version(n, 0);
  std::vector<bool> alive(n, true);
  for (std::size_t i = 0; i < n; ++i) {
    next[i] = i + 1 < n ? i + 1 : kNone;
    prev[i] = i > 0 ? i - 1 : kNone;
  }

  struct Entry {
    int32_t rank;
    std::size_t left;
    std::size_t right;
    uint32_t right_version;
  };
  // Меньший ранг первым; при равных — левее: так «aaa» с парой (a, a)
  // превращается в «aa»+«a», а не в «a»+«aa».
  struct Later {
    bool operator()(const Entry& a, const Entry& b) const {
      return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
    }
  };
  std::priority_queue<Entry, std::vector<Entry>, Later> queue;

  struct Pusher {
    const HfTokenizer* self;
    std::vector<std::string>* symbols;
    std::vector<uint32_t>* version;
    std::priority_queue<Entry, std::vector<Entry>, Later>* queue;
    void operator()(std::size_t left, std::size_t right) const {
      const std::unordered_map<std::string, int32_t>::const_iterator rank =
          self->merge_rank_.find(pair_key((*symbols)[left], (*symbols)[right]));
      if (rank != self->merge_rank_.end()) {
        Entry entry;
        entry.rank = rank->second;
        entry.left = left;
        entry.right = right;
        entry.right_version = (*version)[right];
        queue->push(entry);
      }
    }
  };
  const Pusher push = {this, symbols, &version, &queue};
  for (std::size_t i = 0; i + 1 < n; ++i) {
    push(i, i + 1);
  }

  while (!queue.empty()) {
    const Entry entry = queue.top();
    queue.pop();
    if (!alive[entry.left] || version[entry.right] != entry.right_version) {
      continue;
    }
    (*symbols)[entry.left] += (*symbols)[entry.right];
    ++version[entry.left];
    alive[entry.right] = false;
    next[entry.left] = next[entry.right];
    if (next[entry.right] != kNone) {
      prev[next[entry.right]] = entry.left;
    }
    if (prev[entry.left] != kNone) {
      push(prev[entry.left], entry.left);
    }
    if (next[entry.left] != kNone) {
      push(entry.left, next[entry.left]);
    }
  }

  std::vector<std::string> result;
  for (std::size_t i = 0; i != kNone; i = next[i]) {
    result.push_back((*symbols)[i]);
  }
  symbols->swap(result);
}

void HfTokenizer::encode_sentencepiece(const std::string& piece,
                                       std::vector<int32_t>* out) const {
  std::string text;
  text.reserve(piece.size());
  for (std::size_t i = 0; i < piece.size(); ++i) {
    if (piece[i] == ' ') {
      text += kSpaceMark;
    } else {
      text.push_back(piece[i]);
    }
  }

  // Начальные символы. Символ из словаря берётся как есть, остальной
  // раскладывается на байты-токены; если какого-то байтового токена в словаре
  // нет — на unk, причём подряд идущие unk сливаются в один при fuse_unk.
  // Порядок «сначала словарь, потом байты, потом unk» и слияние unk взяты из
  // описания полей, а не из кода tokenizers (он не читался).
  std::vector<std::string> symbols;
  bool previous_unknown = false;
  for (std::size_t at = 0; at < text.size();) {
    const Utf8Char ch = decode_utf8(text.data() + at, text.size() - at);
    const std::string glyph(text, at, static_cast<std::size_t>(ch.bytes));
    at += static_cast<std::size_t>(ch.bytes);
    if (ch.valid && token_to_id_.find(glyph) != token_to_id_.end()) {
      symbols.push_back(glyph);
      previous_unknown = false;
      continue;
    }
    bool all_bytes = true;
    for (std::size_t b = 0; b < glyph.size(); ++b) {
      all_bytes = all_bytes &&
                  !byte_token_[static_cast<unsigned char>(glyph[b])].empty();
    }
    if (all_bytes) {
      for (std::size_t b = 0; b < glyph.size(); ++b) {
        symbols.push_back(byte_token_[static_cast<unsigned char>(glyph[b])]);
      }
      previous_unknown = false;
    } else if (!(fuse_unk_ && previous_unknown)) {
      symbols.push_back(unk_token_);
      previous_unknown = true;
    }
  }

  apply_merges_queue(&symbols);
  for (std::size_t s = 0; s < symbols.size(); ++s) {
    const int32_t id = token_id(symbols[s]);
    LLM_CHECK_MSG(id >= 0, "в словаре нет токена '" << symbols[s] << "'");
    out->push_back(id);
  }
}

std::string HfTokenizer::decode_sentencepiece(
    const std::vector<int32_t>& ids) const {
  std::string out;
  std::string run;  // подряд идущие байтовые токены
  const auto flush = [&out, &run]() {
    if (run.empty()) {
      return;
    }
    // Байты, составившие верный UTF-8, превращаются в текст. Неверный ряд —
    // по «�» на каждый байт ряда. Это угадано, а не прочитано: код
    // ByteFallback в tokenizers не открывался.
    bool valid = true;
    for (std::size_t at = 0; valid && at < run.size();) {
      const Utf8Char ch = decode_utf8(run.data() + at, run.size() - at);
      valid = ch.valid;
      at += static_cast<std::size_t>(ch.bytes);
    }
    if (valid) {
      out += run;
    } else {
      for (std::size_t i = 0; i < run.size(); ++i) {
        out += "\xEF\xBF\xBD";
      }
    }
    run.clear();
  };
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const std::string& token = token_text(ids[i]);
    const int byte = byte_of_token(token);
    if (byte >= 0) {
      run.push_back(static_cast<char>(byte));
      continue;
    }
    flush();
    for (std::size_t at = 0; at < token.size();) {
      if (token.compare(at, 3, kSpaceMark) == 0) {
        out.push_back(' ');
        at += 3;
      } else {
        out.push_back(token[at]);
        ++at;
      }
    }
  }
  flush();
  return out;
}

std::string HfTokenizer::decode(const std::vector<int32_t>& ids) const {
  if (sentencepiece_) {
    return decode_sentencepiece(ids);
  }
  std::string joined;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    joined += token_text(ids[i]);
  }

  // Обратное отображение алфавита: каждая кодовая точка — один байт.
  std::string out;
  std::size_t at = 0;
  while (at < joined.size()) {
    const Utf8Char ch = decode_utf8(joined.data() + at, joined.size() - at);
    const std::unordered_map<uint32_t, int>::const_iterator found =
        code_to_byte_.find(ch.code);
    if (found != code_to_byte_.end()) {
      out.push_back(static_cast<char>(found->second));
    } else {
      // Символ не из алфавита — так выглядят особые токены, записанные
      // обычным текстом. Отдаём как есть.
      out.append(joined, at, static_cast<std::size_t>(ch.bytes));
    }
    at += static_cast<std::size_t>(ch.bytes);
  }
  return out;
}

}  // namespace llm
