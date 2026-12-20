// The lightning indexer's scores for a chunk of prompt tokens.
#ifndef MISTRAL5_NANO_INDEX_SCORE_HPP_
#define MISTRAL5_NANO_INDEX_SCORE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::mistral5_nano {

/// Keys one wave of IndexScoreKernel scores.
constexpr int kIndexKeysPerWave = 4;

// score[t][j] = sum_h relu(q[t][h] . key[j]) * weight[t][h] * scale for the keys
// token t sees. One wave per kIndexKeysPerWave keys, one lane per token of a
// group of 32; `qt` is [head * dim + c][token]. A lane loads each query value
// once for the wave's keys, which is what makes this about twice as fast as a
// wave per key; every score is still its own chain of products in column
// order, so the values do not depend on the grouping (forward_check
// --index-bench compares them with the wave-per-key kernel bit for bit).
// Tokens that see no more than `window` keys need no scores and are skipped
// (`first_token`). Launch with blocks of whole waves:
// x = ceil(keys / (waves * kIndexKeysPerWave)), y = ceil(tokens / 32).
static __global__ void IndexScoreKernel(const float* qt, int q_stride, const float* keys,
                                        const float* weights, float* scores,
                                        int score_stride, int past, int n_tokens,
                                        int first_token, int heads, int dim, float scale) {
  constexpr int kKeys = kIndexKeysPerWave;
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const int j0 =
      static_cast<int>(blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U)) * kKeys;
  const int t = first_token + static_cast<int>(blockIdx.y) * 32 + lane;
  if (t >= n_tokens || j0 > past + t)
    return;
  // Keys past the last one are not written; they read the last key.
  const int last = past + n_tokens - 1;
  const float* kp[kKeys];
#pragma unroll
  for (int i = 0; i < kKeys; ++i)
    kp[i] = keys + static_cast<std::size_t>(j0 + i <= last ? j0 + i : last) * dim;
  float score[kKeys];
#pragma unroll
  for (int i = 0; i < kKeys; ++i)
    score[i] = 0.0F;
  for (int h = 0; h < heads; ++h) {
    const float* qp = qt + static_cast<std::size_t>(h) * dim * q_stride + t;
    float a[kKeys];
#pragma unroll
    for (int i = 0; i < kKeys; ++i)
      a[i] = 0.0F;
    for (int c = 0; c < dim; ++c) {
      const float q = qp[static_cast<std::size_t>(c) * q_stride];
#pragma unroll
      for (int i = 0; i < kKeys; ++i)
        a[i] = __builtin_fmaf(q, kp[i][c], a[i]);
    }
    const float w = weights[static_cast<std::size_t>(t) * heads + h];
#pragma unroll
    for (int i = 0; i < kKeys; ++i)
      score[i] += (a[i] > 0.0F ? a[i] : 0.0F) * w;
  }
#pragma unroll
  for (int i = 0; i < kKeys; ++i)
    if (j0 + i <= past + t)
      scores[static_cast<std::size_t>(t) * score_stride + j0 + i] = score[i] * scale;
}

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_INDEX_SCORE_HPP_
