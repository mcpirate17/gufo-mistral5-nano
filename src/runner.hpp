#ifndef MISTRAL5_NANO_RUNNER_HPP_
#define MISTRAL5_NANO_RUNNER_HPP_

#include <gufo/ext/text.hpp>

#include <memory>
#include <string>

namespace gufo::models::mistral5_nano {

/// The spelling the runner streams for the [TOOL_CALLS] control token. The
/// host only takes tool markers that contain '<' (see chat_output.hpp).
inline constexpr std::string_view kStreamedToolCalls = "<[TOOL_CALLS]>";

/// The serving runner: sessions for `gufo serve` and `gufo chat` on the
/// engine, with the component cache's checkpoints.
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_RUNNER_HPP_
