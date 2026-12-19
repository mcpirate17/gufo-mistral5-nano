// Mistral 5 Nano's vision tower and projector on the GPU: the mmproj GGUF
// (clip, projector type `pixtral`). A ViT with RMS norms, 2-D rotary
// positions and SwiGLU feed-forwards, then a 2x2 patch merger and a two-layer
// projector into the language model's embedding space. Behavioural reference:
// llama.cpp tools/mtmd/models/pixtral.cpp and mtmd-graph.cpp (build_vit,
// build_rope_2d) at 3ea58b123; tests/vision_check.cpp compares the rows with
// its CPU output.
#ifndef MISTRAL5_NANO_VISION_HPP_
#define MISTRAL5_NANO_VISION_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "vision_image.hpp"

namespace gufo::models::mistral5_nano::vision {

/// Language-model input rows of one image on the device: tokens_x * tokens_y
/// image rows in reading order with an [IMG_BREAK] row after every image row
/// but the last. [IMG_END] is an ordinary token and not part of this.
class ImageRows {
 public:
  ~ImageRows();
  ImageRows(const ImageRows&) = delete;
  ImageRows& operator=(const ImageRows&) = delete;
  [[nodiscard]] const float* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
  [[nodiscard]] std::size_t width() const noexcept { return width_; }

 private:
  friend class Encoder;
  ImageRows() = default;
  float* data_{nullptr};
  std::size_t rows_{0};
  std::size_t width_{0};
};

class Encoder {
 public:
  /// Reads and uploads the mmproj at `path`. Empty with `*error` set when the
  /// file is not this model's vision tower or the device refuses.
  [[nodiscard]] static std::unique_ptr<Encoder> Load(const std::string& path,
                                                     std::string* error);
  ~Encoder();

  [[nodiscard]] const ImageRules& rules() const noexcept;
  /// Width of a language-model row (3072).
  [[nodiscard]] std::size_t width() const noexcept;
  /// Device bytes the weights hold.
  [[nodiscard]] std::size_t weight_bytes() const noexcept;
  /// Device bytes one Encode of `plan` allocates and frees again.
  [[nodiscard]] std::size_t ScratchBytes(const ImagePlan& plan) const noexcept;

  /// Encodes `pixels` (PrepareImage's output for `plan`). Calls are serialized
  /// inside. Throws std::runtime_error on a device failure.
  [[nodiscard]] std::shared_ptr<const ImageRows> Encode(
      const ImagePlan& plan, std::span<const float> pixels);

  /// Copies device rows to the host, for checks.
  void CopyOut(const ImageRows& rows, std::vector<float>* out) const;

 private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::mistral5_nano::vision

#endif  // MISTRAL5_NANO_VISION_HPP_
