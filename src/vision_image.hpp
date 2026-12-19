// CPU-side image preparation for Mistral 5 Nano's vision tower (the mmproj
// GGUF, projector type `pixtral`): target size, resampling and normalisation.
// Follows llama.cpp tools/mtmd (mtmd_image_preprocessor_longest_edge with the
// `bicubic_opencv` resize) at 3ea58b123, so the pixels the tower sees are the
// ones llama.cpp gives it.
#ifndef MISTRAL5_NANO_VISION_IMAGE_HPP_
#define MISTRAL5_NANO_VISION_IMAGE_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::mistral5_nano::vision {

/// What the mmproj metadata says about image preparation.
struct ImageRules {
  int patch{14};
  int merge{2};
  /// Longest side after the first resize, in pixels (`preproc_image_size`).
  int longest_edge{1540};
  /// Most image rows (merged patches) per image. The model itself takes up to
  /// (longest_edge / (patch * merge))^2 = 3025; 2116 (46 x 46) is llama.cpp's
  /// default cap on the encoder's cost, kept here so both give the same grid.
  int max_tokens{2116};
  float mean[3]{0.48145467F, 0.45782751F, 0.40821072F};
  float std[3]{0.26862955F, 0.26130259F, 0.27577710F};
};

/// The grid one image becomes.
struct ImagePlan {
  int width{0};   // resized pixels, a multiple of patch * merge
  int height{0};
  int patches_x{0};  // width / patch
  int patches_y{0};
  int tokens_x{0};  // patches_x / merge: language-model rows per image row
  int tokens_y{0};
  /// Language-model rows the image takes: tokens_x * tokens_y image rows, one
  /// [IMG_BREAK] row after every image row but the last, and [IMG_END].
  [[nodiscard]] std::size_t rows() const {
    return static_cast<std::size_t>(tokens_x) * tokens_y + tokens_y;
  }
};

/// The plan for a source image of `width` x `height` pixels: sides above the
/// longest edge scale down (round half to even), then each side rounds up to
/// a multiple of patch * merge. Smaller images are not enlarged beyond that
/// rounding. Zero-sized plan for an empty image.
[[nodiscard]] ImagePlan PlanImage(const ImageRules& rules, int width, int height);

/// `rgb` (width * height * 3 bytes, row-major) resized to the plan with
/// OpenCV's bicubic filter (a = -0.75, no antialiasing, no clipping) and
/// normalised: (v / 255 - mean) / std. Row-major, interleaved RGB floats.
[[nodiscard]] std::vector<float> PrepareImage(const ImageRules& rules,
                                              const ImagePlan& plan,
                                              std::span<const std::uint8_t> rgb,
                                              int width, int height);

}  // namespace gufo::models::mistral5_nano::vision

#endif  // MISTRAL5_NANO_VISION_IMAGE_HPP_
