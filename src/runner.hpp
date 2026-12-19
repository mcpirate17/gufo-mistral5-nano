#ifndef MISTRAL5_NANO_RUNNER_HPP_
#define MISTRAL5_NANO_RUNNER_HPP_

#include <gufo/ext/text.hpp>

#include <memory>
#include <string>

namespace gufo::models::mistral5_nano {

/// The spellings the runner streams for the control tokens the host parses.
/// Each carries U+E000 (private use), which the runner keeps out of ordinary
/// generated text: the same characters written as text, such as a quoted
/// "[THINK]", are then never a marker. The host only takes tool markers that
/// contain '<' (see chat_output.hpp). [ARGS] keeps its spelling: it only
/// means something inside a call's header, which a real [TOOL_CALLS] opens.
inline constexpr std::string_view kSentinel = "\xEE\x80\x80";
inline constexpr std::string_view kStreamedToolCalls =
    "<\xEE\x80\x80[TOOL_CALLS]>";
inline constexpr std::string_view kStreamedThinkOpen = "\xEE\x80\x80[THINK]";
inline constexpr std::string_view kStreamedThinkClose =
    "\xEE\x80\x80[/THINK]";

/// The serving runner: sessions for `gufo serve` and `gufo chat` on the
/// engine, with the component cache's checkpoints.
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_RUNNER_HPP_
