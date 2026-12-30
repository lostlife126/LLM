#include "tokenizer/chat_template.h"

#include <cstddef>
#include <string>
#include <vector>

#include "core/check.h"
#include "serialize/gguf.h"

namespace llm {
namespace {

// Служебные токены собираются из кусочков, чтобы исходник не содержал
// последовательностей вида "<|...>" целиком.
std::string g4_turn_open() { return std::string("<") + "|turn>"; }
std::string g4_turn_close() { return std::string("<turn") + "|>"; }
std::string g4_channel_open() { return std::string("<") + "|channel>"; }
std::string g4_channel_close() { return std::string("<channel") + "|>"; }
std::string chatml_start() { return std::string("<") + "|im_start|>"; }
std::string chatml_end() { return std::string("<") + "|im_end|>"; }

bool contains(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

bool is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

// Аналог фильтра trim в Jinja2 для обычного текста.
std::string trim(const std::string& text) {
  std::size_t begin = 0;
  while (begin < text.size() && is_space(text[begin])) {
    ++begin;
  }
  std::size_t end = text.size();
  while (end > begin && is_space(text[end - 1])) {
    --end;
  }
  return text.substr(begin, end - begin);
}

// Макрос strip_thinking из шаблона Gemma 4: текст режется по закрывающему
// маркеру канала мысли; если в куске есть открывающий маркер, кусок
// обрезается до него; результат обрезается по краям.
std::string strip_thinking(const std::string& text) {
  const std::string open = g4_channel_open();
  const std::string close = g4_channel_close();
  std::string result;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t end = text.find(close, start);
    const std::string part = end == std::string::npos
                                 ? text.substr(start)
                                 : text.substr(start, end - start);
    const std::size_t open_at = part.find(open);
    result += open_at == std::string::npos ? part : part.substr(0, open_at);
    if (end == std::string::npos) {
      break;
    }
    start = end + close.size();
  }
  return trim(result);
}

std::string render_gemma4(const std::vector<ChatMessage>& messages,
                          bool add_generation_prompt,
                          const std::string& bos_token) {
  const std::string open = g4_turn_open();
  const std::string close = g4_turn_close();
  std::string out = bos_token;
  std::size_t first = 0;
  // Шаблон Gemma 4 выделяет первое system/developer сообщение в отдельный
  // системный блок и всегда пишет роль system.
  if (!messages.empty() && (messages[0].role == "system" ||
                            messages[0].role == "developer")) {
    out += open + "system\n" + trim(messages[0].content) + close + "\n";
    first = 1;
  }
  // ns.prev_non_tool_role в шаблоне Gemma 4: нужен, чтобы склеивать подряд
  // идущие реплики ассистента в один ход модели.
  std::string previous_role;
  for (std::size_t i = first; i < messages.size(); ++i) {
    const ChatMessage& message = messages[i];
    LLM_CHECK_MSG(message.role != "tool",
                  "сообщения с ролью tool шаблоном Gemma 4 не поддержаны");
    LLM_CHECK_MSG(message.role == "system" || message.role == "developer" ||
                      message.role == "user" || message.role == "assistant",
                  "неизвестная роль сообщения: \"" << message.role << "\"");
    const std::string role =
        message.role == "assistant" ? std::string("model") : message.role;
    const bool continue_same_model_turn =
        role == "model" && previous_role == "assistant";
    if (!continue_same_model_turn) {
      out += open + role + "\n";
    }
    if (role == "model") {
      out += strip_thinking(message.content);
    } else {
      out += trim(message.content);
    }
    // Ход закрывается, если следующее не-tool сообщение не продолжает ответ
    // модели (то есть не assistant).
    bool continues_into_next = false;
    if (role == "model") {
      for (std::size_t j = i + 1; j < messages.size(); ++j) {
        if (messages[j].role != "tool") {
          continues_into_next = messages[j].role == "assistant";
          break;
        }
      }
    }
    if (!continues_into_next) {
      out += close + "\n";
    }
    previous_role = message.role;
  }
  if (add_generation_prompt) {
    out += open + "model\n";
  }
  return out;
}

std::string render_gemma_turns(const std::vector<ChatMessage>& messages,
                               bool add_generation_prompt,
                               const std::string& bos_token,
                               bool system_prefix_supported) {
  std::string out = bos_token;
  std::size_t first = 0;
  std::string prefix;
  if (!messages.empty() && messages[0].role == "system") {
    LLM_CHECK_MSG(system_prefix_supported,
                  "шаблон Gemma 2 не поддерживает системное сообщение");
    prefix = messages[0].content + "\n\n";
    first = 1;
  }
  for (std::size_t i = first; i < messages.size(); ++i) {
    const ChatMessage& message = messages[i];
    const std::size_t index = i - first;
    const bool is_user = message.role == "user";
    const bool is_assistant = message.role == "assistant";
    LLM_CHECK_MSG(is_user || is_assistant,
                  "роль \"" << message.role
                            << "\" не поддержана шаблоном Gemma 1/2/3");
    const bool expect_user = (index % 2 == 0);
    LLM_CHECK_MSG(is_user == expect_user,
                  "шаблон Gemma 1/2/3 требует чередования user/assistant; "
                  "на позиции "
                      << index << " роль " << message.role);
    const std::string role = is_assistant ? "model" : "user";
    out += "<start_of_turn>" + role + "\n";
    if (index == 0) {
      out += prefix;
    }
    out += trim(message.content);
    out += "<end_of_turn>\n";
  }
  if (add_generation_prompt) {
    out += "<start_of_turn>model\n";
  }
  return out;
}

// Шаблон Qwen3: у ответов ассистента до последнего вопроса пользователя
// остаётся только текст после последнего </think> без ведущих переводов строки
// (рассуждение в историю не попадает). У шаблонов без <think> это ничего не
// меняет.
std::string strip_think_history(const std::string& content) {
  const std::string close = "</think>";
  const std::size_t at = content.rfind(close);
  if (at == std::string::npos) {
    return content;
  }
  std::size_t begin = at + close.size();
  while (begin < content.size() && content[begin] == '\n') {
    ++begin;
  }
  return content.substr(begin);
}

std::string render_chatml(const std::vector<ChatMessage>& messages,
                          bool add_generation_prompt,
                          const std::string& default_system) {
  const std::string start = chatml_start();
  const std::string end = chatml_end();
  std::string out;
  const bool has_system = !messages.empty() &&
                          (messages[0].role == "system" ||
                           messages[0].role == "developer");
  if (!has_system && !default_system.empty()) {
    out += start + "system\n" + default_system + end + "\n";
  }
  std::size_t last_query = messages.size();
  for (std::size_t i = messages.size(); i-- > 0;) {
    if (messages[i].role == "user") {
      last_query = i;
      break;
    }
  }
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const ChatMessage& message = messages[i];
    LLM_CHECK_MSG(message.role == "system" || message.role == "developer" ||
                      message.role == "user" || message.role == "assistant",
                  "неизвестная роль сообщения: \"" << message.role << "\"");
    const std::string role =
        message.role == "developer" ? std::string("system") : message.role;
    const bool historical_answer =
        message.role == "assistant" && i < last_query;
    out += start + role + "\n" +
           (historical_answer ? strip_think_history(message.content)
                              : message.content) +
           end + "\n";
  }
  if (add_generation_prompt) {
    out += start + "assistant\n";
  }
  return out;
}

}  // namespace

ChatTemplate ChatTemplate::from_text(const std::string& template_text,
                                     const std::string& bos_token) {
  ChatTemplate out;
  out.bos_token_ = bos_token;
  if (template_text.empty()) {
    out.kind_ = ChatTemplateKind::kGemmaTurns;
    out.supports_system_ = false;
    out.gemma3_system_prefix_ = false;
    return out;
  }
  if (contains(template_text, g4_turn_open()) &&
      contains(template_text, g4_turn_close())) {
    out.kind_ = ChatTemplateKind::kGemma4;
    out.supports_system_ = true;
    return out;
  }
  if (contains(template_text, "<start_of_turn>") &&
      contains(template_text, "<end_of_turn>")) {
    out.kind_ = ChatTemplateKind::kGemmaTurns;
    out.gemma3_system_prefix_ = contains(template_text, "first_user_prefix");
    out.supports_system_ = out.gemma3_system_prefix_;
    return out;
  }
  if (contains(template_text, chatml_start()) &&
      contains(template_text, chatml_end())) {
    out.kind_ = ChatTemplateKind::kChatML;
    out.supports_system_ = true;
    const std::string qwen25 =
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    if (contains(template_text, qwen25)) {
      out.chatml_default_system_ = qwen25;
    }
    return out;
  }
  LLM_CHECK_MSG(false,
                "шаблон чата из GGUF не распознан: поддержаны канонические "
                "шаблоны Gemma 1-4 и ChatML (Qwen); используйте --raw, чтобы "
                "не применять шаблон");
  return out;
}

ChatTemplate ChatTemplate::chatml() {
  ChatTemplate out;
  out.kind_ = ChatTemplateKind::kChatML;
  out.supports_system_ = true;
  return out;
}

ChatTemplate ChatTemplate::from_gguf(const serialize::GgufFile& file,
                                     const std::string& bos_token) {
  if (!file.has_metadata("tokenizer.chat_template")) {
    return from_text(std::string(), bos_token);
  }
  const serialize::GgufValue& value =
      file.metadata_at("tokenizer.chat_template");
  std::string text;
  if (value.is_string()) {
    text = value.as_string();
  } else if (value.is_array()) {
    LLM_CHECK_MSG(value.array_size() > 0,
                  file.path() << ": пустой массив tokenizer.chat_template");
    const serialize::GgufValue& first = value.at(0);
    LLM_CHECK_MSG(first.is_string(),
                  file.path() << ": элемент tokenizer.chat_template не строка");
    text = first.as_string();
  } else {
    LLM_CHECK_MSG(false, file.path()
                             << ": tokenizer.chat_template не строка и не "
                                "массив строк");
  }
  return from_text(text, bos_token);
}

const char* ChatTemplate::kind_name() const {
  switch (kind_) {
    case ChatTemplateKind::kGemmaTurns:
      return "Gemma 1/2/3";
    case ChatTemplateKind::kGemma4:
      return "Gemma 4";
    case ChatTemplateKind::kChatML:
      return "ChatML (Qwen)";
  }
  return "?";
}

std::string ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt) const {
  if (kind_ == ChatTemplateKind::kChatML) {
    return render_chatml(messages, add_generation_prompt,
                         chatml_default_system_);
  }
  if (kind_ == ChatTemplateKind::kGemma4) {
    return render_gemma4(messages, add_generation_prompt, bos_token_);
  }
  return render_gemma_turns(messages, add_generation_prompt, bos_token_,
                            gemma3_system_prefix_);
}

}  // namespace llm
