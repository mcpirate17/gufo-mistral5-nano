// Reading Mistral 5 Nano's generated text back: reasoning, content and tool
// calls.
//
// The model writes
//   [THINK] reasoning [/THINK] content [TOOL_CALLS]name[ARGS]{json} ...
// where every bracketed marker is one control token. Reasoning may also end
// at the first [TOOL_CALLS], and further [THINK]...[/THINK] blocks may follow
// content. Behavioural reference: llama.cpp's parser for this template
// (common/parsers/ministral3.cpp).
//
// These functions work on decoded text, so they see a marker wherever its
// spelling appears; telling a control token from the same characters written
// as ordinary text is the decoder's job.
#ifndef MISTRAL5_NANO_CHAT_OUTPUT_HPP_
#define MISTRAL5_NANO_CHAT_OUTPUT_HPP_

#include <gufo/ext/text.hpp>

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::mistral5_nano::text {

inline constexpr std::string_view kThinkOpen = "[THINK]";
inline constexpr std::string_view kThinkClose = "[/THINK]";
inline constexpr std::string_view kToolCallsOpen = "[TOOL_CALLS]";
inline constexpr std::string_view kToolArgs = "[ARGS]";
/// What the call grammar puts after a call's JSON object (see ToolSyntax()).
inline constexpr std::string_view kToolCallClose = "\n";
inline constexpr std::string_view kToolDialectId = "mistral5-nano";

/// Control tokens of the reasoning block, for TextModelRunner::
/// ReasoningBudgetTags().
[[nodiscard]] ext::ReasoningTags ReasoningTags(
    std::string_view open = kThinkOpen, std::string_view close = kThinkClose);
/// Literal reasoning framing, for TextModelRunner::ReasoningDelimiters().
[[nodiscard]] ext::ReasoningMarkup ReasoningDelimiters(
    std::string_view open = kThinkOpen, std::string_view close = kThinkClose);

/// ext::ToolDialect::scan_tool_calls for `MARKER name [ARGS] {json}` calls.
/// `text` starts at the first marker. Appends every call in order and the
/// byte range of each complete one; text outside the ranges is content. A
/// call is complete once its JSON value has closed and valid when that value
/// is an object. With `partial` the text may end inside a call: the
/// unfinished call is appended with the arguments already closed and, in
/// `unfinished`, a string argument still open; a call already known to be
/// malformed is not appended.
void ScanToolCalls(std::string_view text,
                   std::span<const std::string_view> markers,
                   std::vector<ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial);

/// The grammar description of a call opened by `open`.
[[nodiscard]] sampling::JsonConstraint::ToolSyntax ToolSyntax(
    std::string_view open);

/// The dialect for calls the runner streams with `open` in place of the
/// [TOOL_CALLS] token. The host (extension API 0.3.113) only takes markers
/// that contain '<', which [TOOL_CALLS] does not: a runner has to stream the
/// token under another spelling to use the host's parser and grammar.
/// `open` must outlive the registration.
[[nodiscard]] ext::ToolDialect MakeToolDialect(std::string_view open);

struct OutputToolCall {
  std::string name;
  /// The argument text as written (a JSON object when `valid`).
  std::string arguments;
  bool complete{false};
  bool valid{false};
};

struct ParsedOutput {
  std::string reasoning;
  std::string content;
  std::vector<OutputToolCall> tool_calls;
  /// The text ended inside a reasoning block.
  bool reasoning_open{false};
};

/// Splits generated text. With `partial` the text may still grow: a trailing
/// fragment that could become a marker is held back, so reasoning, content,
/// the call list and each call's arguments only ever grow as text is added.
/// Without it the text is final: an unterminated reasoning block is all
/// reasoning and a call whose JSON never closed is reported incomplete.
[[nodiscard]] ParsedOutput ParseOutput(std::string_view text, bool partial);

}  // namespace gufo::models::mistral5_nano::text

#endif  // MISTRAL5_NANO_CHAT_OUTPUT_HPP_
