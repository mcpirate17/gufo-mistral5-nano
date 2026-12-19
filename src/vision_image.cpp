#include "vision_image.hpp"

#include <algorithm>
#include <cmath>

namespace gufo::models::mistral5_nano::vision {
namespace {

struct Filter {
  int index[4];
  float weight[4];
};

// cv2.INTER_CUBIC taps for resizing `in` samples to `out`.
std::vector<Filter> Filters(int in, int out) {
  std::vector<Filter> result(static_cast<std::size_t>(out));
  const double scale = static_cast<double>(in) / out;
  constexpr float a = -0.75F;
  for (int i = 0; i < out; ++i) {
    const float pos = static_cast<float>((i + 0.5) * scale - 0.5);
    const int base = static_cast<int>(std::floor(pos));
    const float x = pos - static_cast<float>(base);
    const float y = 1.0F - x;
    Filter& f = result[static_cast<std::size_t>(i)];
    for (int j = 0; j < 4; ++j)
      f.index[j] = std::max(0, std::min(base + j - 1, in - 1));
    f.weight[0] = a * x * y * y;
    f.weight[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
    f.weight[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
    f.weight[3] = 1 - f.weight[0] - f.weight[1] - f.weight[2];
  }
  return result;
}

int CeilTo(float x, int factor) {
  return static_cast<int>(std::ceil(x / static_cast<float>(factor))) * factor;
}

}  // namespace

ImagePlan PlanImage(const ImageRules& rules, int width, int height) {
  ImagePlan plan;
  if (width <= 0 || height <= 0)
    return plan;
  const int align = rules.patch * rules.merge;
  const double ratio =
      static_cast<double>(std::max(width, height)) / rules.longest_edge;
  if (ratio > 1.0) {
    width = std::max(1, static_cast<int>(std::nearbyint(width / ratio)));
    height = std::max(1, static_cast<int>(std::nearbyint(height / ratio)));
  }
  const int longest = std::min(rules.longest_edge, std::max(width, height));
  const float scale = std::min(static_cast<float>(longest) / static_cast<float>(width),
                               static_cast<float>(longest) / static_cast<float>(height));
  int w = CeilTo(static_cast<float>(width) * scale, align);
  int h = CeilTo(static_cast<float>(height) * scale, align);
  const int per_side = (rules.longest_edge + align - 1) / align;
  const long long max_pixels =
      std::min<long long>(static_cast<long long>(per_side) * per_side,
                          rules.max_tokens) * align * align;
  if (static_cast<long long>(w) * h > max_pixels) {
    const float beta = std::sqrt(static_cast<float>(height) *
                                 static_cast<float>(width) /
                                 static_cast<float>(max_pixels));
    h = std::max(align, static_cast<int>(std::floor(static_cast<float>(height) / beta /
                                                    static_cast<float>(align))) * align);
    w = std::max(align, static_cast<int>(std::floor(static_cast<float>(width) / beta /
                                                    static_cast<float>(align))) * align);
  }
  if (static_cast<long long>(w) * h > max_pixels) {
    int& long_edge = w > h ? w : h;
    const int short_edge = w > h ? h : w;
    long_edge = std::max(
        align, static_cast<int>(max_pixels / short_edge / align * align));
  }
  plan.width = w;
  plan.height = h;
  plan.patches_x = w / rules.patch;
  plan.patches_y = h / rules.patch;
  plan.tokens_x = plan.patches_x / rules.merge;
  plan.tokens_y = plan.patches_y / rules.merge;
  return plan;
}

std::vector<float> PrepareImage(const ImageRules& rules, const ImagePlan& plan,
                                std::span<const std::uint8_t> rgb, int width,
                                int height) {
  std::vector<float> out(static_cast<std::size_t>(plan.width) * plan.height * 3);
  const auto normalise = [&](float v, int c) {
    return (v / 255.0F - rules.mean[c]) / rules.std[c];
  };
  if (plan.width == width && plan.height == height) {
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = normalise(static_cast<float>(rgb[i]), static_cast<int>(i % 3));
    return out;
  }
  const auto cols = Filters(width, plan.width);
  const auto rows = Filters(height, plan.height);
  std::size_t at = 0;
  for (const Filter& row : rows) {
    for (const Filter& col : cols) {
      float sum[3] = {};
      for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
          const std::uint8_t* pixel =
              rgb.data() + (static_cast<std::size_t>(row.index[j]) * width +
                            col.index[i]) * 3;
          const float w = col.weight[i] * row.weight[j];
          for (int c = 0; c < 3; ++c)
            sum[c] += static_cast<float>(pixel[c]) * w;
        }
      }
      for (int c = 0; c < 3; ++c)
        out[at++] = normalise(sum[c], c);
    }
  }
  return out;
}

}  // namespace gufo::models::mistral5_nano::vision
