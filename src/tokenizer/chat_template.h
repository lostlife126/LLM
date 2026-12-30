// Шаблон чата: сборка промпта из сообщений диалога.
//
// Модели Gemma 1–4 и Qwen2/Qwen2.5/Qwen3 обучены не на «сыром» тексте, а на диалоге со
// служебными токенами. У Gemma 1–3 ход выглядит так:
//   <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
// а у Gemma 4 — так:
//   <|turn>user\n...<turn|>\n<|turn>model\n
// у Qwen (ChatML) — так:
//   <|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
// Шаблон задаётся в метаданных GGUF (tokenizer.chat_template, Jinja2) или
// хранится в tokenizer_config.json у HuggingFace. Полноценный интерпретатор
// Jinja2 в проект не тянем (это отдельный язык и отдельная зависимость);
// здесь распознаются канонические шаблоны Gemma 1–4 и ChatML и собирается
// ровно та строка, которую даёт соответствующий шаблон. Неизвестный шаблон —
// отказ с подсказкой, а не молчаливая подмена.

#ifndef LLM_TOKENIZER_CHAT_TEMPLATE_H_
#define LLM_TOKENIZER_CHAT_TEMPLATE_H_

#include <string>
#include <vector>

namespace llm {

namespace serialize {
class GgufFile;
}

struct ChatMessage {
  std::string role;     // system, developer, user, assistant
  std::string content;
};

enum class ChatTemplateKind {
  kGemmaTurns,  // Gemma 1/2/3: <start_of_turn>role\n...<end_of_turn>\n
  kGemma4,      // Gemma 4: <|turn>role\n...<turn|>\n
  kChatML,      // Qwen ChatML: <|im_start|>role\n...<|im_end|>\n
};

class ChatTemplate {
 public:
  // Пустой текст — канонический шаблон Gemma 1/2/3 без системного сообщения.
  static ChatTemplate from_text(const std::string& template_text,
                                const std::string& bos_token);
  // Шаблон из метаданных GGUF; если ключа tokenizer.chat_template нет —
  // шаблон Gemma по умолчанию.
  static ChatTemplate from_gguf(const serialize::GgufFile& file,
                                const std::string& bos_token);
  // Канонический ChatML (Qwen) без шаблона в метаданных.
  static ChatTemplate chatml();

  ChatTemplateKind kind() const { return kind_; }
  // Короткое имя для печати: "Gemma 1/2/3", "Gemma 4" или "ChatML (Qwen)".
  const char* kind_name() const;
  bool supports_system() const { return supports_system_; }

  // Собирает промпт. У Gemma роль assistant выводится как model, у ChatML —
  // как assistant. При add_generation_prompt=true в конец добавляется
  // открытие хода модели.
  std::string render(const std::vector<ChatMessage>& messages,
                     bool add_generation_prompt) const;

 private:
  ChatTemplateKind kind_ = ChatTemplateKind::kGemmaTurns;
  bool supports_system_ = false;
  // Gemma 3 приклеивает системное сообщение к первому ходу пользователя
  // (переменная first_user_prefix в шаблоне); у Gemma 2 система запрещена.
  bool gemma3_system_prefix_ = false;
  // ChatML: системное сообщение по умолчанию, когда первое сообщение не
  // system (шаблон Qwen2.5: "You are Qwen, created by Alibaba Cloud..."). Пусто
  // — не добавлять (Qwen3 и далее).
  std::string chatml_default_system_;
  std::string bos_token_;
};

}  // namespace llm

#endif  // LLM_TOKENIZER_CHAT_TEMPLATE_H_
