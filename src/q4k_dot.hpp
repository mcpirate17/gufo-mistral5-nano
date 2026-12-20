// The Q4_K row dot for decoding one token: one wave per row, a block of rows
// sharing the sums of x.
//
// Gufo's row dot (QuantWarpSub16Dot) gives a lane one 16-value group at a time
// and adds, per group, scale * (q . x) - minimum * sum(x). The sum of x over a
// group does not depend on the row, so here a block of rows forms those sums
// once (Q4KXSums) and each row reads them. The products and every sum are
// taken in Gufo's order, so the results are bit-equal to Gufo's; the
// microbenchmark (forward_check --gemv-bench) checks that on random rows and
// gives the rates: about 215 GB/s against 200 at 3072 columns, with 16 rows
// (512 threads) per block.
#ifndef MISTRAL5_NANO_Q4K_DOT_HPP_
#define MISTRAL5_NANO_Q4K_DOT_HPP_

#include <hip/hip_runtime.h>

#include <gufo/ext/families/qwen/kernels/prefill_quant_gemm.hpp>

#include <cstddef>
#include <cstdint>

namespace gufo::models::mistral5_nano {

/// Most 16-value groups a row may have (16384 columns).
constexpr int kQ4KMaxSubs = 1024;

/// Fills xs[s] = x[16 s] + ... + x[16 s + 15], added in that order, for the
/// groups of `cols` columns. Call from every thread of the block, then
/// __syncthreads().
__device__ __forceinline__ void Q4KXSums(const float* __restrict__ x, int cols,
                                         float* xs) {
  const int subs = cols / 16;
  for (int s = static_cast<int>(threadIdx.x); s < subs; s += static_cast<int>(blockDim.x)) {
    const float* xb = x + s * 16;
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      sum += xb[i];
    xs[s] = sum;
  }
}

/// The dot of row `row` of a Q4_K matrix of `cols` columns with x, given
/// Q4KXSums' xs. Call from every lane of one wave; all lanes get the sum.
__device__ __forceinline__ float Q4KRowDot(const void* __restrict__ a, std::size_t row,
                                           const float* __restrict__ x, int cols,
                                           const float* xs, std::size_t lane) {
  const char* rp = static_cast<const char*>(a) +
                   row * (static_cast<std::size_t>(cols) / 256 * sizeof(::gufo::hip::Q4KBlock));
  const std::size_t subs = static_cast<std::size_t>(cols) / 16;
  float sumf = 0.0F;
  ::gufo::hip::QuantSub16 sub;
  for (std::size_t sb = lane; sb < subs; sb += 32) {
    ::gufo::hip::DecodeQuantSub16(::gufo::core::GgmlType::kQ4_K, rp, sb, sub);
    const float* xb = x + (sb * 16);
    float dot = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      dot += static_cast<float>(sub.q[j]) * xb[j];
    sumf += (sub.scale * dot) - (sub.offset * xs[sb]);
  }
  for (int off = 16; off > 0; off >>= 1)
    sumf += __shfl_xor(sumf, off);
  return sumf;
}

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_Q4K_DOT_HPP_
