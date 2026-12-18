#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::mistral5_nano {

bool ProbeGguf(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture").value_or("") ==
         "nemochonk";
}

bool Probe(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    // MXFP4 expert tensors (type 39) are unknown to the core reader.
    const auto reader = core::GgufReader::OpenFile(
        path.string(), &error, {.allow_unsized_tensors = true});
    return reader != nullptr && ProbeGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::mistral5_nano
