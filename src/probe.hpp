#ifndef MISTRAL5_NANO_PROBE_HPP_
#define MISTRAL5_NANO_PROBE_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

namespace gufo::models::mistral5_nano {

/// A `nemochonk` backbone GGUF. The vision sidecar is an artifact of its
/// backbone, not a model of its own, so it does not match.
[[nodiscard]] bool ProbeGguf(const core::GgufReader& reader);
/// `model_root` is the backbone GGUF.
[[nodiscard]] bool Probe(std::string_view model_root);

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_PROBE_HPP_
