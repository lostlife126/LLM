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
#include "tokenizer/pretokenize.h"

namespace llm {

struct HfAddedToken {
  int32_t id = -1;
  std::string content;
  bool special = false;
};

class HfTokenizer {
 public:
  static HfTokenizer load(const std::string& path);
  static HfTokenizer parse(const std::string& text, const std::string& origin);

  // Токенизатор Gemma из метаданных GGUF: tokens[id], scores[id] (оценка
  // SentencePiece, по ней восстанавливается порядок слияний), token_types[id]
  // (типы GGUF: 2 unknown, 3 control, 4 user defined, 5 unused, 6 byte) и
  // unk_id. Нужен, чтобы запускать GGUF-модель без tokenizer.json.
  static HfTokenizer from_gguf_vocab(const std::vector<std::string>& tokens,
                                     const std::vector<float>& scores,
                                     const std::vector<int32_t>& token_types,
                                     int32_t unk_id);

  // Словарь обычного байтового BPE из метаданных GGUF (model="gpt2"):
  // tokens[id] — записи в байтовом алфавите GPT-2, merges — строки
  // «левое правое» в том же алфавите, token_types — типы GGUF, rule — правило
  // предтокенизации (для нашего .bpe это PretokenizeRule::kLlmBpe).
  static HfTokenizer from_gguf_bpe(const std::vector<std::string>& tokens,
                                   const std::vector<std::string>& merges,
                                   const std::vector<int32_t>& token_types,
                                   PretokenizeRule rule);

  // Словарь Gemma 4 (tokenizer.ggml.model = "gemma4"): SentencePiece-подобные
  // токены с «▁» и байтовым откатом <0xXX>, но слияния заданы списком merges
  // (как в байтовом BPE), а не оценками scores.
  static HfTokenizer from_gguf_gemma4(const std::vector<std::string>& tokens,
                                      const std::vector<std::string>& merges,
                                      const std::vector<int32_t>& token_types,
                                      int32_t unk_id);

  // Текст -> номера токенов. Особые токены сами не добавляются: шаблон
  // начала последовательности у каждой модели свой, и подставлять его молча
  // значит менять вход модели без спроса.
  std::vector<int32_t> encode(StrView text) const;

  // Номера -> текст. Обратное преобразование точное: байт-левел BPE ничего не
  // теряет, поэтому decode(encode(x)) == x для любого x.
  std::string decode(const std::vector<int32_t>& ids) const;

  int64_t vocab_size() const { return vocab_size_; }

  // Номер токена по его записи в словаре (в байтовом алфавите). -1, если нет.
  int32_t token_id(const std::string& content) const;

  // Запись токена — для отладки и для печати по одному токену за раз.
  const std::string& token_text(int32_t id) const;

  PretokenizeRule rule() const { return rule_; }
  bool add_prefix_space() const { return add_prefix_space_; }
  // Словарь семейства Gemma (SentencePiece BPE с byte_fallback и «▁» вместо
  // пробела) против обычного байтового BPE в алфавите GPT-2.
  bool sentencepiece() const { return sentencepiece_; }
  const std::vector<HfAddedToken>& added_tokens() const {
    return added_tokens_;
  }

 private:
  void build_byte_alphabet();

  // Применяет слияния к одному куску, уже переведённому в байтовый алфавит
  // (или, для SentencePiece-словаря, к последовательности символов).
  void apply_merges(std::vector<std::string>* symbols) const;

  // Кодирует один отрезок текста между особыми токенами в режиме Gemma.
  void encode_sentencepiece_segment(const std::string& segment,
                                    std::vector<int32_t>* out) const;

  std::vector<std::string> id_to_token_;
  // Размер словаря модели (по model.vocab), без добавленных токенов сверх
  // него: у Gemma 3 образ <image_soft_token> имеет номер 262144 при словаре
  // модели 262144, и он не должен раздувать проверку совместимости словаря.
  int64_t vocab_size_ = 0;
  std::unordered_map<std::string, int32_t> token_to_id_;
  // Ранг пары: чем меньше, тем раньше применяется.
  std::unordered_map<std::string, int32_t> merge_rank_;

  std::vector<HfAddedToken> added_tokens_;

  // byte -> кодовая точка и обратно.
  uint32_t byte_to_code_[256];
  std::unordered_map<uint32_t, int> code_to_byte_;

  PretokenizeRule rule_ = PretokenizeRule::kGpt2;
  bool add_prefix_space_ = false;
  // normalizer NFC (Qwen): вход нормализуется полностью (unicode_nfc.*).
  bool needs_nfc_ = false;

  // --- Режим SentencePiece (Gemma) ---
  bool sentencepiece_ = false;
  bool replace_space_meta_ = false;  // normalizer: " " -> "▁"
  bool prepend_meta_ = false;        // normalizer: Prepend "▁"
  std::string unk_token_;
  int32_t unk_id_ = -1;
};

}  // namespace llm

#endif  // LLM_TOKENIZER_HF_TOKENIZER_H_
