#include "chat_template.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace gufo::models::mistral5_nano::text {

namespace {

using ext::ChatMessage;
using ext::ChatRole;

// Python's repr() of a finite double: the shortest digits that read back,
// fixed notation for 1e-4 <= |v| < 1e16, otherwise d.ddde+XX.
std::string FloatRepr(double value) {
  if (std::isnan(value)) return "NaN";
  if (std::isinf(value)) return value < 0 ? "-Infinity" : "Infinity";
  char buf[40];
  const auto res = std::to_chars(buf, buf + sizeof(buf), std::fabs(value),
                                 std::chars_format::scientific);
  const std::string_view sci(buf, static_cast<std::size_t>(res.ptr - buf));
  const std::size_t e = sci.find('e');
  std::string digits;
  for (const char c : sci.substr(0, e)) {
    if (c != '.') digits.push_back(c);
  }
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  const int exp10 = std::atoi(std::string(sci.substr(e + 1)).c_str());
  const int n = static_cast<int>(digits.size());
  const int point = exp10 + 1;
  std::string out = std::signbit(value) ? "-" : "";
  if (point > -4 && point <= 16) {
    if (point <= 0) {
      out += "0." + std::string(static_cast<std::size_t>(-point), '0') + digits;
    } else if (point >= n) {
      out += digits + std::string(static_cast<std::size_t>(point - n), '0') +
             ".0";
    } else {
      out += digits.substr(0, static_cast<std::size_t>(point)) + "." +
             digits.substr(static_cast<std::size_t>(point));
    }
  } else {
    char tail[16];
    std::snprintf(tail, sizeof(tail), "e%c%02d", exp10 < 0 ? '-' : '+',
                  std::abs(exp10));
    out += digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + tail;
  }
  return out;
}

// A JSON number token as the template engine prints it after reading it the
// way llama.cpp does: an integer that fits 64 bits stays an integer, anything
// else is a double.
std::string NumberText(const std::string& token) {
  if (token.find_first_of(".eE") == std::string::npos) {
    const bool negative = !token.empty() && token.front() == '-';
    const char* begin = token.data();
    const char* end = begin + token.size();
    if (negative) {
      std::int64_t v = 0;
      const auto r = std::from_chars(begin, end, v);
      if (r.ec == std::errc() && r.ptr == end) return std::to_string(v);
    } else {
      std::uint64_t v = 0;
      const auto r = std::from_chars(begin, end, v);
      if (r.ec == std::errc() && r.ptr == end) return std::to_string(v);
    }
  }
  return FloatRepr(std::strtod(token.c_str(), nullptr));
}

void WriteString(std::string_view text, std::string* out) {
  out->push_back('"');
  for (const char c : text) {
    switch (c) {
      case '"': *out += "\\\""; break;
      case '\\': *out += "\\\\"; break;
      case '\b': *out += "\\b"; break;
      case '\f': *out += "\\f"; break;
      case '\n': *out += "\\n"; break;
      case '\r': *out += "\\r"; break;
      case '\t': *out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x",
                        static_cast<unsigned char>(c));
          *out += buf;
        } else {
          out->push_back(c);
        }
    }
  }
  out->push_back('"');
}

// NOLINTNEXTLINE(misc-no-recursion)
void WriteValue(const json::Value& value, std::string* out) {
  switch (value.type()) {
    case json::Value::Type::kNull: *out += "null"; break;
    case json::Value::Type::kBool: *out += value.as_bool() ? "true" : "false"; break;
    case json::Value::Type::kNumber:
      *out += NumberText(value.dump(json::Value::Numbers::kAsParsed));
      break;
    case json::Value::Type::kString: WriteString(value.str(), out); break;
    case json::Value::Type::kArray: {
      out->push_back('[');
      bool first = true;
      for (const auto& item : value.items()) {
        if (!first) *out += ", ";
        first = false;
        WriteValue(item, out);
      }
      out->push_back(']');
      break;
    }
    case json::Value::Type::kObject: {
      out->push_back('{');
      bool first = true;
      for (const auto& [key, member] : value.members()) {
        if (!first) *out += ", ";
        first = false;
        WriteString(key, out);
        *out += ": ";
        WriteValue(member, out);
      }
      out->push_back('}');
      break;
    }
  }
}

json::Value ParseJson(std::string_view text, std::string_view what) {
  try {
    return json::parse(text);
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string(what) + " is not JSON: " +
                                e.what());
  }
}

// Jinja truthiness of a JSON value (`x or default`).
bool Truthy(const json::Value& value) {
  switch (value.type()) {
    case json::Value::Type::kNull: return false;
    case json::Value::Type::kBool: return value.as_bool();
    case json::Value::Type::kNumber: return value.as_double() != 0.0;
    case json::Value::Type::kString: return !value.str().empty();
    default: return !value.empty();
  }
}

ChatRole RoleOf(const ChatMessage& message) {
  return message.role == ChatRole::kDeveloper ? ChatRole::kSystem
                                              : message.role;
}

std::string ToolListJson(const std::vector<ext::ChatTool>& tools) {
  std::string out = "[";
  for (std::size_t i = 0; i < tools.size(); ++i) {
    const auto& tool = tools[i];
    if (i != 0) out += ", ";
    out += "{\"type\": \"function\", \"function\": {\"name\": ";
    WriteString(tool.name, &out);
    out += ", \"description\": ";
    WriteString(tool.description, &out);
    out += ", \"parameters\": ";
    const std::string_view parameters =
        tool.parameters_json.empty() ? std::string_view("{}")
                                     : std::string_view(tool.parameters_json);
    const json::Value value = ParseJson(parameters, "tool parameters");
    if (Truthy(value)) {
      WriteValue(value, &out);
    } else {
      out += "{}";
    }
    out += "}}";
  }
  out += "]";
  return out;
}

std::string CallArgumentsJson(const ChatMessage::ToolCall& call) {
  if (call.partial_arguments) {
    // A string is written as it is; an empty one becomes an empty object.
    return call.partial_arguments->empty() ? "{}" : *call.partial_arguments;
  }
  std::string out = "{";
  for (std::size_t i = 0; i < call.arguments.size(); ++i) {
    const auto& argument = call.arguments[i];
    if (i != 0) out += ", ";
    WriteString(argument.name, &out);
    out += ": ";
    if (argument.is_string) {
      WriteString(argument.value, &out);
    } else {
      WriteValue(ParseJson(argument.value, "tool call argument"), &out);
    }
  }
  out += "}";
  return out;
}

}  // namespace

std::string TemplateJson(std::string_view text) {
  std::string out;
  WriteValue(ParseJson(text, "value"), &out);
  return out;
}

std::string TemplateJsonString(std::string_view text) {
  std::string out;
  WriteString(text, &out);
  return out;
}

std::string_view ReasoningEffortName(const ReasoningOptions& reasoning) {
  if (reasoning.effort) {
    switch (*reasoning.effort) {
      case ReasoningEffort::kMinimal:
      case ReasoningEffort::kLow: return "low";
      case ReasoningEffort::kMedium:
      case ReasoningEffort::kHigh: return "high";
      case ReasoningEffort::kXHigh:
      case ReasoningEffort::kMax: return "max";
    }
  }
  if (reasoning.enabled && !*reasoning.enabled) return "low";
  return "high";
}

std::optional<ChatTemplate> ChatTemplate::Create(const Tokenizer& tokenizer,
                                                 std::string* error) {
  ChatTemplate t;
  t.tokenizer_ = &tokenizer;
  t.bos_ = tokenizer.bos_id();
  t.eos_ = tokenizer.eos_id();
  const std::pair<std::int32_t*, std::string_view> wanted[] = {
      {&t.inst_, "[INST]"},
      {&t.inst_end_, "[/INST]"},
      {&t.system_, "[SYSTEM_PROMPT]"},
      {&t.system_end_, "[/SYSTEM_PROMPT]"},
      {&t.tools_, "[AVAILABLE_TOOLS]"},
      {&t.tools_end_, "[/AVAILABLE_TOOLS]"},
      {&t.tool_calls_, "[TOOL_CALLS]"},
      {&t.args_, "[ARGS]"},
      {&t.results_, "[TOOL_RESULTS]"},
      {&t.results_end_, "[/TOOL_RESULTS]"},
      {&t.think_, "[THINK]"},
      {&t.think_end_, "[/THINK]"},
      {&t.settings_, "[MODEL_SETTINGS]"},
      {&t.settings_end_, "[/MODEL_SETTINGS]"},
  };
  for (const auto& [slot, name] : wanted) {
    *slot = tokenizer.Find(name);
    if (*slot < 0 || !tokenizer.IsControl(*slot)) {
      if (error) *error = "control token " + std::string(name) + " is missing";
      return std::nullopt;
    }
  }
  t.newline_ = tokenizer.Find("\n");
  t.img_ = tokenizer.Find("[IMG]");
  t.img_break_ = tokenizer.Find("[IMG_BREAK]");
  t.img_end_ = tokenizer.Find("[IMG_END]");
  if (t.bos_ < 0 || t.eos_ < 0) {
    if (error) *error = "BOS or EOS token is missing";
    return std::nullopt;
  }
  return t;
}

std::vector<std::int32_t> ChatTemplate::Render(
    const ext::ChatRequest& request, const RenderOptions& options) const {
  std::vector<std::int32_t> out;
  const auto plain = [&](std::string_view text) {
    if (text.empty()) return;
    const auto ids = tokenizer_->Tokenize(text, /*add_special=*/false,
                                          /*parse_special=*/false);
    out.insert(out.end(), ids.begin(), ids.end());
  };

  const auto& messages = request.messages;
  std::size_t last_user = messages.size();
  for (std::size_t i = 0; i < messages.size(); ++i) {
    if (!messages[i].images.empty() &&
        (options.images == nullptr || img_ < 0 || img_break_ < 0 || img_end_ < 0)) {
      throw std::invalid_argument("model does not support image input");
    }
    if (RoleOf(messages[i]) == ChatRole::kUser) last_user = i;
  }
  const bool keep_thoughts = request.reasoning.preserve_thinking.value_or(true);
  std::size_t next_image = 0;

  // The template's `content` macro. `text` says whether the role group
  // already holds text that the next text must be separated from.
  const auto content = [&](const ChatMessage& message, bool thoughts,
                           bool* text) {
    const std::string body = message.content + message.framing_suffix;
    bool separate = *text;
    const auto write_text = [&](std::string_view piece) {
      if (piece.empty()) return;
      if (separate) plain("\n\n");
      separate = false;
      plain(piece);
      *text = true;
    };
    const auto write_thought = [&](std::string_view piece) {
      if (piece.empty() || !thoughts) return;
      out.push_back(think_);
      plain(piece);
      out.push_back(think_end_);
      separate = false;
      *text = false;
    };
    if (!message.images.empty()) {
      // Text up to each image's offset, then the image's tokens in place.
      std::vector<const ChatMessage::ImagePart*> order;
      for (const auto& image : message.images) order.push_back(&image);
      std::stable_sort(order.begin(), order.end(),
                       [](const auto* a, const auto* b) { return a->offset < b->offset; });
      std::size_t from = 0;
      for (const auto* image : order) {
        const std::size_t at = std::min(std::max(image->offset, from),
                                        message.content.size());
        write_text(std::string_view(body).substr(from, at - from));
        from = at;
        if (next_image >= options.images->size())
          throw std::invalid_argument("image without a token grid");
        const ImageGrid& grid = (*options.images)[next_image++];
        if (grid.across == 0 || grid.down == 0)
          throw std::invalid_argument("image with an empty token grid");
        if (options.image_first != nullptr)
          options.image_first->push_back(out.size());
        for (std::size_t y = 0; y < grid.down; ++y) {
          out.insert(out.end(), grid.across, img_);
          out.push_back(y + 1 == grid.down ? img_end_ : img_break_);
        }
        separate = false;
        *text = false;
      }
      write_text(std::string_view(body).substr(from));
      return;
    }
    if (message.parts.empty() || message.role != ChatRole::kAssistant) {
      if (message.role == ChatRole::kAssistant) write_thought(message.thought);
      write_text(body);
      return;
    }
    // Parts in the client's order; neighbouring text parts are one text.
    std::size_t text_at = 0, thought_at = 0, text_from = 0;
    for (const auto& part : message.parts) {
      if (part.thought) {
        write_text(std::string_view(body).substr(text_from, text_at - text_from));
        text_from = text_at;
        const std::size_t end = std::min(part.end, message.thought.size());
        write_thought(std::string_view(message.thought)
                          .substr(thought_at, end - std::min(thought_at, end)));
        thought_at = end;
      } else {
        text_at = std::min(std::max(part.end, text_at), message.content.size());
      }
    }
    write_text(std::string_view(body).substr(text_from));
  };

  out.push_back(bos_);
  bool first_user = true;
  bool text = false;
  std::vector<const ChatMessage::ToolCall*> calls;
  std::vector<const ChatMessage*> results;
  const auto write_result = [&](const ChatMessage& result) {
    out.push_back(results_);
    bool fresh = false;
    content(result, false, &fresh);
    out.push_back(results_end_);
  };

  for (std::size_t i = 0; i < messages.size(); ++i) {
    const ChatMessage& message = messages[i];
    const ChatRole role = RoleOf(message);
    const bool first = i == 0 || RoleOf(messages[i - 1]) != role;
    const bool last =
        i + 1 == messages.size() || RoleOf(messages[i + 1]) != role;
    if (first || role == ChatRole::kSystem) text = false;
    switch (role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        out.push_back(system_);
        content(message, false, &text);
        out.push_back(system_end_);
        break;
      case ChatRole::kUser:
        if (first_user) {
          first_user = false;
          // tool_choice "none": the tools are left out, so the prompt holds no
          // [AVAILABLE_TOOLS] and the runner bars [TOOL_CALLS].
          if (!request.tools.empty() &&
              request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
            out.push_back(tools_);
            plain(ToolListJson(request.tools));
            out.push_back(tools_end_);
          }
          out.push_back(settings_);
          plain("{\"reasoning_effort\": \"" +
                std::string(ReasoningEffortName(request.reasoning)) + "\"}");
          out.push_back(settings_end_);
        }
        if (first) out.push_back(inst_);
        content(message, false, &text);
        if (last) out.push_back(inst_end_);
        break;
      case ChatRole::kAssistant: {
        const bool thoughts =
            keep_thoughts || last_user == messages.size() || i > last_user;
        content(message, thoughts, &text);
        if (first) calls.clear();
        for (const auto& call : message.tool_calls) calls.push_back(&call);
        if (last) {
          for (const auto* call : calls) {
            out.push_back(tool_calls_);
            plain(call->name);
            out.push_back(args_);
            plain(CallArgumentsJson(*call));
            // Not after the call an open final message leaves to be continued.
            if (options.call_close && newline_ >= 0 &&
                (i + 1 != messages.size() || options.close_final_assistant))
              out.push_back(newline_);
          }
          if (i + 1 != messages.size() || options.close_final_assistant) {
            out.push_back(eos_);
          }
        }
        break;
      }
      case ChatRole::kTool:
        results.push_back(&message);
        if (last) {
          // Results in the order of the calls they answer, then the rest.
          for (const auto* call : calls) {
            if (call->id.empty()) continue;
            for (const auto* result : results) {
              if (result->tool_call_id == call->id) write_result(*result);
            }
          }
          for (const auto* result : results) {
            bool answered = false;
            for (const auto* call : calls) {
              answered = answered || (!result->tool_call_id.empty() &&
                                      call->id == result->tool_call_id);
            }
            if (!answered) write_result(*result);
          }
          results.clear();
          calls.clear();
        }
        break;
    }
  }
  return out;
}

}  // namespace gufo::models::mistral5_nano::text
