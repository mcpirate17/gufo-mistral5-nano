#ifndef MISTRAL5_NANO_DRIVERS_HPP_
#define MISTRAL5_NANO_DRIVERS_HPP_

#include <gufo/ext/text.hpp>

#include <chrono>
#include <memory>
#include <optional>

namespace gufo::models::mistral5_nano {

/// Mistral's recommended sampling: temperature 1.0, top_p 1.0, min_p 0.005.
[[nodiscard]] std::optional<sampling::TextSamplingDefaults> SamplingDefaults(
    const core::GgufReader& reader);

/// `gufo prompt` on the reference engine.
int RunPrompt(const ext::TextPromptOptions& options,
              const core::GgufReader& reader,
              std::chrono::steady_clock::time_point load_start);

/// `gufo bench` on the reference engine: prompt processing and generation
/// throughput, one session.
int RunBenchmark(const ext::TextBenchOptions& options,
                 const std::shared_ptr<const core::GgufReader>& reader,
                 std::chrono::steady_clock::time_point load_start);

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_DRIVERS_HPP_
