// Row scans and token selection shared by the serving runner and the drivers.
#include "select.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>

#include <immintrin.h>

namespace gufo::models::mistral5_nano {
namespace {

RowScan ScanRowScalar(const float* p, std::size_t n, RowScan scan) {
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t bits;
    std::memcpy(&bits, p + i, sizeof(bits));
    scan.nonfinite = scan.nonfinite || (bits & 0x7fffffffU) > 0x7f800000U ||
                     bits == 0x7f800000U;
    scan.maximum = p[i] > scan.maximum ? p[i] : scan.maximum;
  }
  return scan;
}

#if defined(__x86_64__)
__attribute__((target("avx2"))) RowScan ScanRowAvx2(const float* p, std::size_t n) {
  __m256 best = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  __m256i bad = _mm256_setzero_si256();
  const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);
  const __m256i infinity = _mm256_set1_epi32(0x7f800000);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(p + i);
    best = _mm256_max_ps(v, best);  // keeps `best` when v is NaN
    const __m256i bits = _mm256_castps_si256(v);
    bad = _mm256_or_si256(
        bad, _mm256_or_si256(
                 _mm256_cmpgt_epi32(_mm256_and_si256(bits, magnitude), infinity),
                 _mm256_cmpeq_epi32(bits, infinity)));
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, best);
  RowScan scan;
  for (const float v : lanes)
    scan.maximum = v > scan.maximum ? v : scan.maximum;
  scan.nonfinite = _mm256_testz_si256(bad, bad) == 0;
  return ScanRowScalar(p + i, n - i, scan);
}

// Appends, in order, the entries of the row that are >= floor.
__attribute__((target("avx2"))) void CollectAvx2(
    const float* p, std::size_t n, float floor,
    std::vector<sampling::TokenId>* ids, std::vector<float>* values) {
  const __m256 f = _mm256_set1_ps(floor);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    auto mask = static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i), f, _CMP_GE_OQ)));
    while (mask != 0) {
      const auto k = static_cast<std::size_t>(__builtin_ctz(mask));
      mask &= mask - 1;
      ids->push_back(static_cast<sampling::TokenId>(i + k));
      values->push_back(p[i + k]);
    }
  }
  for (; i < n; ++i) {
    if (p[i] >= floor) {
      ids->push_back(static_cast<sampling::TokenId>(i));
      values->push_back(p[i]);
    }
  }
}
#endif

}  // namespace

RowScan ScanRow(const std::vector<float>& row) {

#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx2"))
    return ScanRowAvx2(row.data(), row.size());
#endif
  return ScanRowScalar(row.data(), row.size(), {});
}

void CollectAtLeast(const std::vector<float>& row, float floor,
                    std::vector<sampling::TokenId>* ids,
                    std::vector<float>* values) {
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx2")) {
    CollectAvx2(row.data(), row.size(), floor, ids, values);
    return;
  }
#endif
  for (std::size_t i = 0; i < row.size(); ++i) {
    if (row[i] >= floor) {
      ids->push_back(static_cast<sampling::TokenId>(i));
      values->push_back(row[i]);
    }
  }
}

// The token the sampler draws from `logits`. With plain temperature and
// min-p sampling (Nano's defaults) the sampler only keeps tokens within
// temperature * ln(min_p) of the best logit, sums their weights in token
// order and walks them in token order, so it draws the same token, from the
// same random number, when it is given just those tokens in that order. A
// row of 262,144 logits then costs two passes here instead of the sampler's
// exponentials, sums and divisions over all of them. Every other
// configuration, and any state that fixes the next token, takes the whole
// row.
sampling::TokenId SelectToken(const std::vector<float>& logits,
                              sampling::SamplerState& sampler) {
  const sampling::SamplingConfig& c = sampler.config();
  const bool compact =
      c.temperature > 0.0F && c.top_k == 0 && c.top_p == 1.0F &&
      c.min_p > 0.0F && c.min_p < 1.0F && c.min_keep <= 1 &&
      !c.penalties_enabled() && sampler.penalties().empty() &&
      !sampler.HasConstraint() && !sampler.ForcedToken() &&
      !sampler.SaveDrawState().pending &&
      std::getenv("NANO_FULL_ROW_SAMPLING") == nullptr;
  if (!compact)
    return sampler.Sample(logits);
  const float maximum = ScanRow(logits).maximum;
  // The sampler's threshold, less a margin: a token just under the
  // threshold gets a zero weight there, which changes nothing.
  const double threshold = static_cast<double>(maximum) +
                           static_cast<double>(c.temperature) *
                               std::log(static_cast<double>(c.min_p));
  const auto floor = static_cast<float>(threshold - 1.0e-2);
  if (!(maximum <= std::numeric_limits<float>::max()) || !(floor < maximum))
    return sampler.Sample(logits);
  thread_local std::vector<sampling::TokenId> kept_ids_;
  thread_local std::vector<float> kept_logits_;
  kept_ids_.clear();
  kept_logits_.clear();
  // +inf was excluded above; NaN fails the comparison, as the sampler skips
  // it.
  CollectAtLeast(logits, floor, &kept_ids_, &kept_logits_);
  const auto index = static_cast<std::size_t>(sampler.Sample(kept_logits_));
  return kept_ids_.at(index);
}

}  // namespace gufo::models::mistral5_nano
