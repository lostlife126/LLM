// Токенизатор чужой модели: чтение tokenizer.json.
//
// Свой BPE у нас есть, и устроен он так же. Отдельный класс нужен потому, что
// совпадать обязано не устройство, а результат: модель обучалась на конкретных
// номерах токенов, и подать ей текст, разбитый чуть иначе, — всё равно что
// подать другой текст.
//
// Три части, каждая со своей ловушкой.
//
// Байтовый алфавит. Байты не могут быть ключами в JSON, поэтому каждый из 256
// отображается в печатный символ: пробел становится «Ġ», перевод строки —
// «Ċ». Отображение не произвольное, а то самое, из GPT-2, и считается оно
// здесь по тому же правилу, а не таблицей: правило короче таблицы и не
// содержит опечаток.
//
// Слияния. Пар в файле десятки тысяч, и важен их порядок: ранг пары — это её
// номер в списке. Применяются они не по одному разу слева направо, а всегда
// самая ранняя из возможных, пока возможные не кончатся.
//
// Второе устройство — SentencePiece-подобное (Gemma, Llama 1/2). Там нет
// байтового алфавита: текст делится на символы Unicode, пробел заменяется на
// «▁», слияния идут по всему тексту целиком, а символ, которого нет в словаре,
// раскладывается на байты-токены «<0xXX>» (byte_fallback). Режим включается
// признаком byte_fallback в файле, и всё, что в нём не распознано, — отказ,
// как и в байтовом режиме. Исходник Rust-библиотеки tokenizers (на ней и
// получены эти файлы) мы не читали: поведение выведено из описания полей в
// tokenization_gemma.py и из самих файлов, а места, где оно угадано, помечены
// в hf_tokenizer.cpp.
//
// Особые токены. <|endoftext|> и подобные не участвуют в слияниях вовсе: текст
// сначала режется по ним, и только промежутки идут через обычный разбор.
// Иначе «<|endoftext|>» в тексте превратилось бы в десяток обычных токенов.

#ifndef LLM_TOKENIZER_HF_TOKENIZER_H_
#define LLM_TOKENIZER_HF_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/str_view.h"
#include "serialize/json.h"
#include "tokenizer/pretokenize.h"

namespace llm {

struct HfAddedToken {
  int32_t id = -1;
  std::string content;
  bool special = false;
};

class HfTokenizer {
 public:
  // Читает tokenizer.json формата HuggingFace (BPE либо символьный режим).
  // Незнакомая модель, нормализатор или предтокенизатор — отказ с указанием,
  // а не молчаливое «похоже»: иное разбиение текста — другой вход модели.
  static HfTokenizer load(const std::string& path);
  // То же из готового текста; origin идёт в сообщения об ошибках.
  static HfTokenizer parse(const std::string& text, const std::string& origin);

  // Текст -> номера токенов. Особые токены сами не добавляются: шаблон
  // начала последовательности у каждой модели свой, и подставлять его молча
  // значит менять вход модели без спроса.
  std::vector<int32_t> encode(StrView text) const;

  // Номера -> текст. Обратное преобразование точное: байт-левел BPE ничего не
  // теряет, поэтому decode(encode(x)) == x для любого x.
  std::string decode(const std::vector<int32_t>& ids) const;

  // Число токенов, включая добавленные (added_tokens).
  int64_t vocab_size() const {
    return static_cast<int64_t>(id_to_token_.size());
  }

  // Номер токена по его записи в словаре (в байтовом алфавите). -1, если нет.
  int32_t token_id(const std::string& content) const;

  // Запись токена — для отладки и для печати по одному токену за раз.
  const std::string& token_text(int32_t id) const;

  PretokenizeRule rule() const { return rule_; }
  bool add_prefix_space() const { return add_prefix_space_; }
  // Добавленные токены из файла (<bos>, <pad> и подобные), с признаком special.
  const std::vector<HfAddedToken>& added_tokens() const {
    return added_tokens_;
  }

  // Символьный (SentencePiece-подобный) режим, а не байтовый.
  bool sentencepiece() const { return sentencepiece_; }

  // Признак ignore_merges: кусок после предтокенизации, целиком лежащий в
  // словаре, берётся готовым токеном без слияний. У Llama 3 он включён.
  bool ignore_merges() const { return ignore_merges_; }

  // Номера, которые шаблон post_processor ставит перед одной
  // последовательностью (у Gemma — <bos>). encode() их не добавляет, но
  // вызывающий должен знать, что модель ждёт их на входе.
  const std::vector<int32_t>& template_prefix() const {
    return template_prefix_;
  }

 private:
  // Строит таблицу «байт -> символ» байтового BPE из GPT-2: печатные байты
  // отображаются в себя, остальные — в символы с U+0100 по порядку.
  void build_byte_alphabet();

  // Всё, что в tokenizer.json лежит вокруг модели, для символьного режима:
  // нормализатор, предтокенизатор, декодер. Незнакомое — отказ.
  void read_sentencepiece_stages(const serialize::JsonValue& root,
                                 const std::string& origin);

  // Шаблон post_processor. В строгом режиме незнакомая форма — отказ, в
  // нестрогом (байтовый режим, где это поле раньше не читалось вовсе)
  // просто остаётся пустой префикс.
  void read_post_processor(const serialize::JsonValue& root,
                           const std::string& origin, bool strict);

  void encode_sentencepiece(const std::string& piece,
                            std::vector<int32_t>* out) const;
  // Обратное преобразование символьного режима: записи токенов склеиваются,
  // подряд идущие байтовые токены собираются в UTF-8 (неверный ряд — по «�»
  // на байт; как делает так их код, мы не читали).
  std::string decode_sentencepiece(const std::vector<int32_t>& ids) const;

  // Слияния по очереди приоритетов: кусок здесь — весь текст, и квадратичный
  // перебор байтового режима на нём не годится.
  void apply_merges_queue(std::vector<std::string>* symbols) const;

  // Применяет слияния к одному куску, уже переведённому в байтовый алфавит.
  void apply_merges(std::vector<std::string>* symbols) const;

  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  // Ранг пары: чем меньше, тем раньше применяется.
  std::unordered_map<std::string, int32_t> merge_rank_;

  std::vector<HfAddedToken> added_tokens_;

  // byte -> кодовая точка и обратно.
  uint32_t byte_to_code_[256];
  std::unordered_map<uint32_t, int> code_to_byte_;

  bool sentencepiece_ = false;
  bool ignore_merges_ = false;
  bool fuse_unk_ = false;
  std::string unk_token_;
  // «<0xXX>» для каждого байта; пусто, если такого токена в словаре нет.
  std::string byte_token_[256];
  std::vector<int32_t> template_prefix_;

  PretokenizeRule rule_ = PretokenizeRule::kGpt2;
  bool add_prefix_space_ = false;
};

}  // namespace llm

#endif  // LLM_TOKENIZER_HF_TOKENIZER_H_
