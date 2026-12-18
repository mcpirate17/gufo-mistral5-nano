// Chat rendering of Mistral 5 Nano: a chat request straight to token ids.
//
// Behavioural reference: the template stored in the GGUF (the same bytes as
// llama.cpp's models/templates/mistralai-NemoChonk.jinja), rendered and
// tokenized as llama-server does. Control tokens are written by id and request
// text is tokenized without control-token parsing, so text that spells a
// control token stays text.
//
// Departures from llama.cpp, all deliberate:
//  - the tool list is tokenized as plain text; llama.cpp parses control-token
//    text inside it, because the template builds it around literal strings;
//  - a `developer` message renders as a system message (the template raises);
//  - a final assistant message is left open for the model to continue unless
//    RenderOptions::close_final_assistant is set (the template closes it
//    unless the message carries `prefix`);
//  - an empty thought part is skipped;
//  - images are rejected: the vision path is not ported.
// The template's `json_schema` setting is not rendered (llama.cpp never sets
// it either).
#ifndef MISTRAL5_NANO_CHAT_TEMPLATE_HPP_
#define MISTRAL5_NANO_CHAT_TEMPLATE_HPP_

#include <gufo/ext/text.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer.hpp"

namespace gufo::models::mistral5_nano::text {

/// `text` (one JSON value) as the template's `tojson` writes it: Python's
/// json.dumps(ensure_ascii=False) spelling, member order kept, integers as
/// integers and other numbers as Python's repr of the double. Throws
/// std::invalid_argument for text that is not JSON.
[[nodiscard]] std::string TemplateJson(std::string_view text);

/// A string as a JSON string literal in the same spelling.
[[nodiscard]] std::string TemplateJsonString(std::string_view text);

/// The model's reasoning effort for a request: `low`, `high` or `max`.
/// minimal/low -> low, medium/high -> high, xhigh/max -> max; reasoning
/// switched off -> low (the model has no setting without reasoning); nothing
/// requested -> high, the template's default.
[[nodiscard]] std::string_view ReasoningEffortName(
    const ReasoningOptions& reasoning);

struct RenderOptions {
  /// End a final assistant message with EOS, as the template does for a
  /// message without `prefix`.
  bool close_final_assistant{false};
};

class ChatTemplate {
 public:
  /// Looks up the control tokens in `tokenizer`, which must outlive the
  /// template. Empty with `*error` set when one is missing.
  [[nodiscard]] static std::optional<ChatTemplate> Create(
      const Tokenizer& tokenizer, std::string* error);

  /// Token ids of `request`, starting with BOS. Throws std::invalid_argument
  /// for a request the model cannot take (images, malformed tool JSON).
  [[nodiscard]] std::vector<std::int32_t> Render(
      const ext::ChatRequest& request, const RenderOptions& options = {}) const;

 private:
  ChatTemplate() = default;

  const Tokenizer* tokenizer_{nullptr};
  std::int32_t bos_{-1}, eos_{-1};
  std::int32_t inst_{-1}, inst_end_{-1};
  std::int32_t system_{-1}, system_end_{-1};
  std::int32_t tools_{-1}, tools_end_{-1};
  std::int32_t tool_calls_{-1}, args_{-1};
  std::int32_t results_{-1}, results_end_{-1};
  std::int32_t think_{-1}, think_end_{-1};
  std::int32_t settings_{-1}, settings_end_{-1};
};

}  // namespace gufo::models::mistral5_nano::text

#endif  // MISTRAL5_NANO_CHAT_TEMPLATE_HPP_
