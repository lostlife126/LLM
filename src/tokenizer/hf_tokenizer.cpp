#include "tokenizer/hf_tokenizer.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>

#include "core/check.h"
#include "serialize/json.h"
#include "tokenizer/unicode_nfc.h"
#include "tokenizer/utf8.h"

namespace llm {
namespace {

using serialize::JsonDocument;
using serialize::JsonValue;

// Разделитель в ключе пары. Ноль не встречается ни в байтовом алфавите GPT-2,
// ни в кусках SentencePiece-словарей, поэтому склейка пары однозначна.
const char kPairSeparator = '\0';

// Символ «▁» (U+2581) — замена пробела в SentencePiece-словарях.
const char kMetaSpace[] = "\xE2\x96\x81";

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

// «<0xAB>» -> 171. Нужно и для декодирования байтовых токенов, и для
// байтового отката при кодировании.
bool parse_byte_token(const std::string& text, int* value) {
  if (text.size() != 6 || text.compare(0, 3, "<0x") != 0 ||
      text[text.size() - 1] != '>') {
    return false;
  }
  int result = 0;
  for (int i = 3; i < 5; ++i) {
    const char c = text[static_cast<std::size_t>(i)];
    int digit = -1;
    if (c >= '0' && c <= '9') {
      digit = c - '0';
    } else if (c >= 'A' && c <= 'F') {
      digit = c - 'A' + 10;
    } else if (c >= 'a' && c <= 'f') {
      digit = c - 'a' + 10;
    }
    if (digit < 0) {
      return false;
    }
    result = result * 16 + digit;
  }
  *value = result;
  return true;
}

std::string byte_token_text(int byte) {
  static const char kHex[] = "0123456789ABCDEF";
  std::string out = "<0x";
  out.push_back(kHex[(byte >> 4) & 0xF]);
  out.push_back(kHex[byte & 0xF]);
  out.push_back('>');
  return out;
}

bool pattern_is_string(const JsonValue& pattern, const std::string& expected) {
  return pattern.is_object() && pattern.has("String") &&
         pattern.field("String").is_string() &&
         pattern.field("String").text() == expected;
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

  const bool byte_fallback =
      model.has("byte_fallback") && model.field("byte_fallback").is_bool() &&
      model.field("byte_fallback").boolean();
  out.sentencepiece_ = byte_fallback;

  if (!out.sentencepiece_) {
    // Всё, что меняет разбор и чего у нас нет, — отказ. Молча пропустить
    // суффикс конца слова значит разбить текст иначе, чем разбивал автор
    // модели.
    LLM_CHECK_MSG(field_is_empty(model, "unk_token"),
                  origin << ": задан unk_token; при байтовом алфавите он не "
                            "нужен, и его наличие означает другой разбор");
    LLM_CHECK_MSG(field_is_empty(model, "continuing_subword_prefix"),
                  origin << ": задан continuing_subword_prefix");
    LLM_CHECK_MSG(field_is_empty(model, "end_of_word_suffix"),
                  origin << ": задан end_of_word_suffix");
    LLM_CHECK_MSG(!model.has("dropout") || model.field("dropout").is_null(),
                  origin << ": задан dropout — он вносит случайность в разбор");
  } else {
    // Словарь Gemma: SentencePiece BPE с byte_fallback и «▁» вместо пробела.
    // unk_token здесь есть, а неизвестный символ раскладывается в байтовые
    // токены <0xXX>.
    LLM_CHECK_MSG(!field_is_empty(model, "unk_token"),
                  origin << ": при byte_fallback нужен unk_token");
    out.unk_token_ = model.field("unk_token").text();
    LLM_CHECK_MSG(field_is_empty(model, "continuing_subword_prefix"),
                  origin << ": задан continuing_subword_prefix");
    LLM_CHECK_MSG(field_is_empty(model, "end_of_word_suffix"),
                  origin << ": задан end_of_word_suffix");
    LLM_CHECK_MSG(!model.has("dropout") || model.field("dropout").is_null(),
                  origin << ": задан dropout — он вносит случайность в разбор");
    LLM_CHECK_MSG(
        !model.has("ignore_merges") || !model.field("ignore_merges").boolean(),
        origin << ": ignore_merges=true не поддержан");
  }

  const JsonValue vocab = model.field("vocab");
  LLM_CHECK_MSG(vocab.is_object(), origin << ": model.vocab не объект");

  int32_t highest = -1;
  std::vector<std::pair<int32_t, std::string>> entries;
  entries.reserve(vocab.size());
  for (std::size_t i = 0; i < vocab.size(); ++i) {
    const int32_t id = static_cast<int32_t>(vocab.value_at(i).integer());
    LLM_CHECK_MSG(id >= 0, origin << ": отрицательный номер токена " << id);
    entries.push_back(std::make_pair(id, vocab.key_at(i)));
    highest = id > highest ? id : highest;
  }
  out.vocab_size_ = static_cast<int64_t>(highest) + 1;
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
  if (out.sentencepiece_) {
    const int32_t unk = out.token_id(out.unk_token_);
    LLM_CHECK_MSG(unk >= 0,
                  origin << ": unk_token '" << out.unk_token_
                         << "' отсутствует в словаре");
    out.unk_id_ = unk;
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
      token.id = static_cast<int32_t>(item.field("id").integer());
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
    std::sort(out.added_tokens_.begin(), out.added_tokens_.end(),
              [](const HfAddedToken& a, const HfAddedToken& b) {
                return a.content.size() > b.content.size();
              });
  }

  // --- нормализатор ---

  const JsonValue normalizer = root.find("normalizer");
  if (out.sentencepiece_) {
    LLM_CHECK_MSG(normalizer.defined() && normalizer.is_object(),
                  origin << ": у SentencePiece-словаря должен быть normalizer");
    const std::string ntype = normalizer.field("type").text();
    if (ntype == "Replace") {
      LLM_CHECK_MSG(pattern_is_string(normalizer.field("pattern"), " ") &&
                        normalizer.field("content").text() == kMetaSpace,
                    origin << ": normalizer Replace ожидался как \" \" -> \"▁\"");
      out.replace_space_meta_ = true;
    } else if (ntype == "Sequence") {
      const JsonValue items = normalizer.field("normalizers");
      LLM_CHECK_MSG(items.is_array(), origin << ": normalizers не массив");
      for (std::size_t i = 0; i < items.size(); ++i) {
        const JsonValue item = items.at(i);
        const std::string kind = item.field("type").text();
        if (kind == "Replace") {
          LLM_CHECK_MSG(pattern_is_string(item.field("pattern"), " ") &&
                            item.field("content").text() == kMetaSpace,
                        origin << ": normalizer Replace ожидался как \" \" -> "
                                  "\"▁\"");
          out.replace_space_meta_ = true;
        } else if (kind == "Prepend") {
          LLM_CHECK_MSG(item.field("prepend").text() == kMetaSpace,
                        origin << ": Prepend ожидался с \"▁\"");
          out.prepend_meta_ = true;
        } else {
          LLM_CHECK_MSG(false,
                        origin << ": неизвестный normalizer в Sequence: " << kind);
        }
      }
    } else {
      LLM_CHECK_MSG(false, origin << ": normalizer типа " << ntype
                                    << " не знаком");
    }
    LLM_CHECK_MSG(out.replace_space_meta_, origin << ": нормализатор не заменяет пробел на «▁»");
  } else if (normalizer.defined() && !normalizer.is_null()) {
    // У Qwen tokenizer.json стоит normalizer NFC. Полной таблицы NFC в
    // проекте нет; для уже составленного текста NFC — тождество, а вход с
    // комбинирующими метками отвергается в encode.
    LLM_CHECK_MSG(normalizer.is_object() && normalizer.has("type") &&
                      normalizer.field("type").text() == "NFC",
                  origin << ": байтовый BPE умеет только normalizer NFC "
                            "(как у Qwen)");
    out.needs_nfc_ = true;
  }

  // --- предтокенизатор ---

  const JsonValue pre = root.find("pre_tokenizer");
  if (out.sentencepiece_) {
    // У Gemma 1 pre_tokenizer отсутствует, у Gemma 2/3 это Split по пробелу с
    // приклеиванием к предыдущему куску. После замены пробелов на «▁» он
    // ничего не режет, поэтому важен только как проверка, что перед нами та
    // самая схема.
    if (pre.defined() && !pre.is_null()) {
      const std::string kind = pre.field("type").text();
      if (kind == "Split") {
        LLM_CHECK_MSG(pattern_is_string(pre.field("pattern"), " "),
                      origin << ": Split ожидался по строке-пробелу");
        LLM_CHECK_MSG(pre.field("behavior").text() == "MergedWithPrevious",
                      origin << ": Split ожидался MergedWithPrevious");
        LLM_CHECK_MSG(!pre.has("invert") || !pre.field("invert").boolean(),
                      origin << ": Split с invert=true не поддержан");
      } else if (kind == "Sequence") {
        const JsonValue list = pre.field("pretokenizers");
        LLM_CHECK_MSG(list.is_array(), origin << ": pretokenizers не массив");
        for (std::size_t i = 0; i < list.size(); ++i) {
          const JsonValue item = list.at(i);
          LLM_CHECK_MSG(item.field("type").text() == "Split" &&
                            pattern_is_string(item.field("pattern"), " ") &&
                            item.field("behavior").text() ==
                                "MergedWithPrevious" &&
                            (!item.has("invert") ||
                             !item.field("invert").boolean()),
                        origin << ": неожиданный шаг предтокенизатора Gemma");
        }
      } else {
        LLM_CHECK_MSG(false, origin << ": pre_tokenizer типа " << kind
                                      << " не знаком для Gemma");
      }
    }
  } else {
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
                        "ничем себя не выдаёт. Известны четыре образца:\n  "
                     << pretokenizer_pattern(PretokenizeRule::kGpt2) << "\n  "
                     << pretokenizer_pattern(PretokenizeRule::kGpt4) << "\n  "
                     << pretokenizer_pattern(PretokenizeRule::kQwen2) << "\n  "
                     << pretokenizer_pattern(PretokenizeRule::kQwen35));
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
  }

  // --- декодер ---

  if (out.sentencepiece_) {
    LLM_CHECK_MSG(root.has("decoder") && root.field("decoder").is_object(),
                  origin << ": у SentencePiece-словаря должен быть decoder");
    const JsonValue decoder = root.field("decoder");
    LLM_CHECK_MSG(decoder.field("type").text() == "Sequence",
                  origin << ": декодер Gemma ожидался Sequence");
    const JsonValue list = decoder.field("decoders");
    LLM_CHECK_MSG(list.is_array() && list.size() == 3,
                  origin << ": декодер Gemma ожидался из трёх шагов");
    const JsonValue replace = list.at(0);
    LLM_CHECK_MSG(replace.field("type").text() == "Replace" &&
                      pattern_is_string(replace.field("pattern"),
                                        kMetaSpace) &&
                      replace.field("content").text() == " ",
                  origin << ": декодер Gemma: Replace \"▁\" -> \" \"");
    LLM_CHECK_MSG(list.at(1).field("type").text() == "ByteFallback",
                  origin << ": декодер Gemma: ByteFallback");
    LLM_CHECK_MSG(list.at(2).field("type").text() == "Fuse",
                  origin << ": декодер Gemma: Fuse");
  } else if (root.has("decoder") && !root.field("decoder").is_null()) {
    const JsonValue decoder = root.field("decoder");
    const std::string decoder_kind = decoder.field("type").text();
    LLM_CHECK_MSG(decoder_kind == "ByteLevel" || decoder_kind == "Sequence",
                  origin << ": декодер типа " << decoder_kind
                         << " не знаком; при байтовом алфавите ожидается "
                            "ByteLevel");
  }

  return out;
}

HfTokenizer HfTokenizer::load(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return parse(buffer.str(), path);
}

HfTokenizer HfTokenizer::from_gguf_vocab(
    const std::vector<std::string>& tokens,
    const std::vector<float>& scores,
    const std::vector<int32_t>& token_types, int32_t unk_id) {
  LLM_CHECK_MSG(!tokens.empty(), "в словаре GGUF нет токенов");
  LLM_CHECK_MSG(scores.size() == tokens.size(),
                "в GGUF " << tokens.size() << " токенов, а оценок "
                          << scores.size());
  LLM_CHECK_MSG(token_types.size() == tokens.size(),
                "в GGUF " << tokens.size() << " токенов, а типов "
                          << token_types.size());

  HfTokenizer out;
  out.build_byte_alphabet();
  // Gemma: SentencePiece BPE с byte_fallback и заменой пробела на «▁».
  out.sentencepiece_ = true;
  out.replace_space_meta_ = true;
  out.prepend_meta_ = false;
  out.vocab_size_ = static_cast<int64_t>(tokens.size());
  out.id_to_token_ = tokens;
  out.token_to_id_.reserve(tokens.size() * 2 + 1);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    const std::unordered_map<std::string, int32_t>::const_iterator found =
        out.token_to_id_.find(tokens[i]);
    LLM_CHECK_MSG(found == out.token_to_id_.end(),
                  "токен \"" << tokens[i] << "\" повторяется в словаре GGUF: "
                             << "номера " << found->second << " и " << id);
    out.token_to_id_[tokens[i]] = id;
  }

  if (unk_id >= 0 && static_cast<std::size_t>(unk_id) < tokens.size()) {
    out.unk_id_ = unk_id;
    out.unk_token_ = tokens[static_cast<std::size_t>(unk_id)];
  } else {
    out.unk_id_ = out.token_id("<unk>");
    if (out.unk_id_ >= 0) {
      out.unk_token_ =
          tokens[static_cast<std::size_t>(out.unk_id_)];
    }
  }

  // Особые токены: по типам GGUF — unknown (2), control (3) и user defined (4).
  // Они не участвуют в слияниях и вырезаются из текста до нормализации.
  //
  // У Gemma в старых GGUF (например, у ollama gemma:2b) служебные токены
  // <mask>, <start_of_turn>, </code> и т.п. размечены как обычные (тип 1), хотя
  // в tokenizer.json они лежат в added_tokens: все номера до первого байтового
  // токена <0xXX>. Байтовый токен в Gemma идёт сразу после служебного блока,
  // поэтому этот диапазон добавляем к особым токенам — иначе «<start_of_turn>»
  // развалился бы на куски и затравка чата не совпала бы с эталоном.
  std::size_t first_byte = tokens.size();
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    int byte_value = 0;
    if (token_types[i] == 6 || parse_byte_token(tokens[i], &byte_value)) {
      first_byte = i;
      break;
    }
  }
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const int32_t type = token_types[i];
    const bool special_type = type == 2 || type == 3 || type == 4;
    const bool leading_added = i < first_byte && !tokens[i].empty();
    if (special_type || leading_added) {
      HfAddedToken token;
      token.id = static_cast<int32_t>(i);
      token.content = tokens[i];
      token.special = type == 2 || type == 3;
      out.added_tokens_.push_back(token);
    }
  }
  // Длинные вперёд: при пересекающихся записях выигрывает длинная.
  std::sort(out.added_tokens_.begin(), out.added_tokens_.end(),
            [](const HfAddedToken& a, const HfAddedToken& b) {
              return a.content.size() > b.content.size();
            });

  // В GGUF SentencePiece-словаря нет списка слияний. У llama.cpp порядок
  // задаётся оценкой (score) итогового куска: сливается пара, дающая кусок с
  // наибольшей оценкой, при равных оценках — самая левая пара. Восстанавливаем
  // ту же таблицу рангов: для каждого словарного токена, который раскладывается
  // на два словарных куска, ранг определяется оценкой этого токена.
  // Меньший ранг — более раннее слияние, поэтому оценка идёт по убыванию.
  std::vector<std::pair<std::string, float>> candidates;
  candidates.reserve(tokens.size());
  for (std::size_t id = 0; id < tokens.size(); ++id) {
    const std::string& text = tokens[id];
    if (text.size() < 2) {
      continue;
    }
    for (std::size_t split = 1; split < text.size(); ++split) {
      const unsigned char next = static_cast<unsigned char>(text[split]);
      if ((next & 0xC0u) == 0x80u) {
        // Разрез посреди символа UTF-8 не может быть парой кусков словаря.
        continue;
      }
      const std::string left = text.substr(0, split);
      const std::string right = text.substr(split);
      if (out.token_to_id_.find(left) == out.token_to_id_.end() ||
          out.token_to_id_.find(right) == out.token_to_id_.end()) {
        continue;
      }
      candidates.push_back(
          std::make_pair(pair_key(left, right), scores[id]));
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const std::pair<std::string, float>& a,
               const std::pair<std::string, float>& b) {
              if (a.second != b.second) {
                return a.second > b.second;
              }
              return a.first < b.first;
            });
  out.merge_rank_.reserve(candidates.size() * 2 + 1);
  int32_t rank = -1;
  float previous_score = 0.0f;
  bool has_previous = false;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (!has_previous || candidates[i].second != previous_score) {
      ++rank;
      previous_score = candidates[i].second;
      has_previous = true;
    }
    out.merge_rank_[candidates[i].first] = rank;
  }
  return out;
}

HfTokenizer HfTokenizer::from_gguf_bpe(
    const std::vector<std::string>& tokens,
    const std::vector<std::string>& merges,
    const std::vector<int32_t>& token_types, PretokenizeRule rule) {
  LLM_CHECK_MSG(!tokens.empty(), "в словаре GGUF нет токенов");
  LLM_CHECK_MSG(token_types.size() == tokens.size(),
                "в GGUF " << tokens.size() << " токенов, а типов "
                          << token_types.size());
  HfTokenizer out;
  out.build_byte_alphabet();
  out.sentencepiece_ = false;
  out.rule_ = rule;
  out.add_prefix_space_ = false;
  out.vocab_size_ = static_cast<int64_t>(tokens.size());
  out.id_to_token_ = tokens;
  out.token_to_id_.reserve(tokens.size() * 2 + 1);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    const std::unordered_map<std::string, int32_t>::const_iterator found =
        out.token_to_id_.find(tokens[i]);
    LLM_CHECK_MSG(found == out.token_to_id_.end(),
                  "токен \"" << tokens[i] << "\" повторяется в словаре GGUF: "
                             << "номера " << found->second << " и " << id);
    out.token_to_id_[tokens[i]] = id;
  }

  // Особые токены: по типам GGUF — unknown (2), control (3) и user defined (4).
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const int32_t type = token_types[i];
    if (type == 2 || type == 3 || type == 4) {
      HfAddedToken token;
      token.id = static_cast<int32_t>(i);
      token.content = tokens[i];
      token.special = type == 2 || type == 3;
      out.added_tokens_.push_back(token);
    }
  }
  std::sort(out.added_tokens_.begin(), out.added_tokens_.end(),
            [](const HfAddedToken& a, const HfAddedToken& b) {
              return a.content.size() > b.content.size();
            });

  // Слияния: строки «левое правое» в байтовом алфавите GPT-2. Пробел в самой
  // записи — только разделитель: байт пробела в этом алфавите записан как
  // «Ġ» (U+0120), поэтому лишних пробелов внутри половин нет.
  out.merge_rank_.reserve(merges.size() * 2 + 1);
  for (std::size_t i = 0; i < merges.size(); ++i) {
    const std::string& line = merges[i];
    const std::size_t space = line.find(' ');
    LLM_CHECK_MSG(space != std::string::npos && space > 0 &&
                      space + 1 < line.size(),
                  "некорректная запись слияния GGUF: \"" << line << "\"");
    const std::string left = line.substr(0, space);
    const std::string right = line.substr(space + 1);
    const std::string key = pair_key(left, right);
    if (out.merge_rank_.find(key) == out.merge_rank_.end()) {
      out.merge_rank_[key] = static_cast<int32_t>(i);
    }
  }
  return out;
}

HfTokenizer HfTokenizer::from_gguf_gemma4(
    const std::vector<std::string>& tokens,
    const std::vector<std::string>& merges,
    const std::vector<int32_t>& token_types, int32_t unk_id) {
  LLM_CHECK_MSG(!tokens.empty(), "в словаре GGUF нет токенов");
  LLM_CHECK_MSG(token_types.size() == tokens.size(),
                "в GGUF " << tokens.size() << " токенов, а типов "
                          << token_types.size());
  HfTokenizer out;
  out.build_byte_alphabet();
  out.sentencepiece_ = true;
  out.replace_space_meta_ = true;
  out.prepend_meta_ = false;
  out.vocab_size_ = static_cast<int64_t>(tokens.size());
  out.id_to_token_ = tokens;
  out.token_to_id_.reserve(tokens.size() * 2 + 1);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    const std::unordered_map<std::string, int32_t>::const_iterator found =
        out.token_to_id_.find(tokens[i]);
    LLM_CHECK_MSG(found == out.token_to_id_.end(),
                  "токен \"" << tokens[i] << "\" повторяется в словаре GGUF: "
                             << "номера " << found->second << " и " << id);
    out.token_to_id_[tokens[i]] = id;
  }
  // У Gemma 4 типы токенов размечены аккуратно (control/user-defined/byte),
  // поэтому эвристику «всё до первого байтового токена» не применяем.
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const int32_t type = token_types[i];
    if (type == 2 || type == 3 || type == 4) {
      HfAddedToken token;
      token.id = static_cast<int32_t>(i);
      token.content = tokens[i];
      token.special = type == 2 || type == 3;
      out.added_tokens_.push_back(token);
    }
  }
  std::sort(out.added_tokens_.begin(), out.added_tokens_.end(),
            [](const HfAddedToken& a, const HfAddedToken& b) {
              return a.content.size() > b.content.size();
            });
  if (unk_id >= 0 && static_cast<std::size_t>(unk_id) < tokens.size()) {
    out.unk_id_ = unk_id;
    out.unk_token_ = tokens[static_cast<std::size_t>(unk_id)];
  } else {
    out.unk_id_ = out.token_id("<unk>");
    if (out.unk_id_ >= 0) {
      out.unk_token_ = tokens[static_cast<std::size_t>(out.unk_id_)];
    }
  }
  // Слияния Gemma 4 — строки «левое правое» в сырой UTF-8-записи токенов
  // SentencePiece (пробел-байт уже заменён на «▁», так что ASCII-пробел в
  // строке — только разделитель).
  out.merge_rank_.reserve(merges.size() * 2 + 1);
  for (std::size_t i = 0; i < merges.size(); ++i) {
    const std::string& line = merges[i];
    const std::size_t space = line.find(' ');
    LLM_CHECK_MSG(space != std::string::npos && space > 0 &&
                      space + 1 < line.size(),
                  "некорректная запись слияния Gemma 4: \"" << line << "\"");
    const std::string left = line.substr(0, space);
    const std::string right = line.substr(space + 1);
    const std::string key = pair_key(left, right);
    if (out.merge_rank_.find(key) == out.merge_rank_.end()) {
      out.merge_rank_[key] = static_cast<int32_t>(i);
    }
  }
  return out;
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
    (*symbols)[best_at] += (*symbols)[best_at + 1];
    symbols->erase(symbols->begin() + static_cast<std::ptrdiff_t>(best_at) + 1);
  }
}

void HfTokenizer::encode_sentencepiece_segment(
    const std::string& segment, std::vector<int32_t>* out) const {
  // Нормализатор Gemma заменяет каждый ASCII-пробел на «▁» (U+2581).
  std::string normalized;
  normalized.reserve(segment.size() + 8);
  if (prepend_meta_) {
    normalized += kMetaSpace;
  }
  for (std::size_t i = 0; i < segment.size(); ++i) {
    if (replace_space_meta_ && segment[i] == ' ') {
      normalized += kMetaSpace;
    } else {
      normalized.push_back(segment[i]);
    }
  }

  // BPE работает по символам Unicode, а не по байтам: в словаре Gemma лежат
  // куски вроде «при», и разрезать их на байты до слияний нельзя.
  std::vector<std::string> symbols;
  for (std::size_t at = 0; at < normalized.size();) {
    const Utf8Char ch =
        decode_utf8(normalized.data() + at, normalized.size() - at);
    std::size_t bytes = static_cast<std::size_t>(ch.bytes);
    if (bytes == 0 || at + bytes > normalized.size()) {
      bytes = 1;
    }
    symbols.push_back(normalized.substr(at, bytes));
    at += bytes;
  }
  apply_merges(&symbols);

  for (std::size_t i = 0; i < symbols.size(); ++i) {
    const int32_t id = token_id(symbols[i]);
    if (id >= 0) {
      out->push_back(id);
      continue;
    }
    // Byte fallback: неизвестный кусок раскладывается в байтовые токены
    // <0xXX>. Если такого токена в урезанном словаре нет — берём unk.
    for (std::size_t b = 0; b < symbols[i].size(); ++b) {
      const int byte = static_cast<unsigned char>(symbols[i][b]);
      const int32_t byte_id = token_id(byte_token_text(byte));
      if (byte_id >= 0) {
        out->push_back(byte_id);
      } else {
        LLM_CHECK_MSG(unk_id_ >= 0,
                      "в словаре нет ни символа, ни байтового токена, ни unk");
        out->push_back(unk_id_);
      }
    }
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
  std::string source = text.to_string();
  if (needs_nfc_) {
    source = normalize_nfc(source);
  }
  if (!sentencepiece_ && add_prefix_space_ && !source.empty() &&
      source[0] != ' ') {
    source = " " + source;
  }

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
      if (sentencepiece_) {
        encode_sentencepiece_segment(
            source.substr(position, stop - position), &out);
      } else {
        const StrView segment(source.data() + position, stop - position);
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
          apply_merges(&symbols);

          for (std::size_t s = 0; s < symbols.size(); ++s) {
            const int32_t id = token_id(symbols[s]);
            // При байтовом алфавите каждый одиночный байт обязан быть в
            // словаре, поэтому недостижимо. Но если словарь неполный, лучше
            // сказать об этом, чем подставить произвольный номер.
            LLM_CHECK_MSG(id >= 0, "в словаре нет токена '" << symbols[s] << "'");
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

std::string HfTokenizer::decode(const std::vector<int32_t>& ids) const {
  if (sentencepiece_) {
    // Декодер Gemma: Replace «▁» -> " ", ByteFallback, Fuse.
    std::string out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const std::string& text = token_text(ids[i]);
      int byte = -1;
      if (parse_byte_token(text, &byte)) {
        out.push_back(static_cast<char>(byte));
        continue;
      }
      for (std::size_t at = 0; at < text.size();) {
        if (at + 3 <= text.size() &&
            static_cast<unsigned char>(text[at]) == 0xE2 &&
            static_cast<unsigned char>(text[at + 1]) == 0x96 &&
            static_cast<unsigned char>(text[at + 2]) == 0x81) {
          out.push_back(' ');
          at += 3;
        } else {
          out.push_back(text[at]);
          ++at;
        }
      }
    }
    return out;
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
