// Kernel microbenchmarks that need no model: Gufo's quantized row dot against
// q4k_dot.hpp's on matrices too large for any cache, and the indexer scores
// of index_score.hpp against a wave per key.
#include "gemv_bench.hpp"

#include <hip/hip_runtime.h>

#include <gufo/ext/families/qwen/kernels/prefill_quant_gemm.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "index_score.hpp"
#include "q4k_dot.hpp"

namespace gufo::models::mistral5_nano {
namespace {

__launch_bounds__(128, 4) __global__ void BaseKernel(const void* a, int gtype,
                                                    const float* x, float* y,
                                                    std::size_t rows, int cols) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * 4U + (threadIdx.x >> 5U);
  if (row >= rows)
    return;
  const float sum = ::gufo::hip::QuantWarpBlockDot(
      static_cast<::gufo::core::GgmlType>(gtype), a, row, x,
      static_cast<std::size_t>(cols), lane, 0, 1);
  if (lane == 0)
    y[row] = sum;
}

// The engine's Q4_K row dot (q4k_dot.hpp), WAVES rows per block.
template <int WAVES>
__global__ void SharedXsumKernel(const void* a, const float* x, float* y,
                                 std::size_t rows, int cols) {
  __shared__ float xs[kQ4KMaxSubs];
  Q4KXSums(x, cols, xs);
  __syncthreads();
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * WAVES + (threadIdx.x >> 5U);
  if (row >= rows)
    return;
  const float sum = Q4KRowDot(a, row, x, cols, xs, lane);
  if (lane == 0)
    y[row] = sum;
}

// The bytes alone: what the memory can deliver to this launch shape.
__launch_bounds__(128, 4) __global__ void ReadKernel(const void* a, float* y,
                                                    std::size_t rows,
                                                    std::size_t row_bytes) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * 4U + (threadIdx.x >> 5U);
  if (row >= rows)
    return;
  const std::uint8_t* p = static_cast<const std::uint8_t*>(a) + row * row_bytes;
  std::uint32_t acc = 0;
  for (std::size_t at = lane * 16; at + 16 <= row_bytes; at += 32 * 16) {
    std::uint32_t w[4];
    __builtin_memcpy(w, p + at, 16);
    acc += w[0] ^ w[1] ^ w[2] ^ w[3];
  }
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off);
  if (lane == 0)
    y[row] = static_cast<float>(acc & 0xFFFFU);
}

// --- indexer scores (prefill) ---
// The reference for IndexScoreKernel (index_score.hpp): one wave per key, one
// lane per token.
__global__ void IdxBase(const float* qt, int q_stride, const float* keys,
                        const float* weights, float* scores, int score_stride,
                        int past, int n_tokens, int first_token, int heads, int dim,
                        float scale) {
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const int j = static_cast<int>(blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U));
  const int t = first_token + static_cast<int>(blockIdx.y) * 32 + lane;
  if (t >= n_tokens || j > past + t)
    return;
  const float* kp = keys + static_cast<std::size_t>(j) * dim;
  float score = 0.0F;
  for (int h = 0; h < heads; ++h) {
    const float* qp = qt + static_cast<std::size_t>(h) * dim * q_stride + t;
    float a = 0.0F;
    for (int c = 0; c < dim; ++c)
      a = __builtin_fmaf(qp[static_cast<std::size_t>(c) * q_stride], kp[c], a);
    score += (a > 0.0F ? a : 0.0F) * weights[static_cast<std::size_t>(t) * heads + h];
  }
  scores[static_cast<std::size_t>(t) * score_stride + j] = score * scale;
}

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "gemv bench: %s failed: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

}  // namespace

int GemvBench(double gib, int cols) {
  using ::gufo::core::GgmlType;
  struct Format { const char* name; GgmlType type; std::size_t block; };
  const Format formats[] = {{"Q4_K", GgmlType::kQ4_K, 144}, {"Q6_K", GgmlType::kQ6_K, 210}};
  std::vector<float> hx(static_cast<std::size_t>(cols));
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (float& v : hx)
    v = normal(rng);
  float* x = nullptr;
  Check(hipMalloc(reinterpret_cast<void**>(&x), hx.size() * sizeof(float)), "x");
  Check(hipMemcpy(x, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "x copy");
  for (const Format& f : formats) {
    const std::size_t row_bytes = static_cast<std::size_t>(cols) / 256 * f.block;
    const std::size_t rows = static_cast<std::size_t>(gib * 1073741824.0) / row_bytes / 4 * 4;
    const std::size_t bytes = rows * row_bytes;
    std::vector<std::uint8_t> host(bytes);
    // Random bytes, then finite scales: every 2^20th row is unique enough.
    std::mt19937_64 fill(11);
    for (std::size_t i = 0; i + 8 <= bytes; i += 8) {
      const std::uint64_t v = fill();
      std::memcpy(host.data() + i, &v, 8);
    }
    for (std::size_t b = 0; b < bytes / f.block; ++b) {
      std::uint8_t* blk = host.data() + b * f.block;
      const _Float16 d = static_cast<_Float16>(0.001F + 0.0001F * static_cast<float>(b % 37));
      const _Float16 dmin = static_cast<_Float16>(0.002F + 0.0001F * static_cast<float>(b % 11));
      if (f.type == GgmlType::kQ4_K) {
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
      } else {
        std::memcpy(blk + 208, &d, 2);  // block_q6_K ends with d
      }
    }
    void* a = nullptr;
    float *y0 = nullptr, *y1 = nullptr;
    Check(hipMalloc(&a, bytes), "a");
    Check(hipMalloc(reinterpret_cast<void**>(&y0), rows * sizeof(float)), "y0");
    Check(hipMalloc(reinterpret_cast<void**>(&y1), rows * sizeof(float)), "y1");
    Check(hipMemcpy(a, host.data(), bytes, hipMemcpyHostToDevice), "a copy");
    const dim3 grid(static_cast<unsigned>((rows + 3) / 4)), block(128);
    const auto time = [&](auto&& launch) {
      double best = 1e30;
      for (int rep = 0; rep < 5; ++rep) {
        Check(hipDeviceSynchronize(), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        launch();
        Check(hipDeviceSynchronize(), "sync");
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      return static_cast<double>(bytes) / best / 1e9;
    };
    const double read = time([&] { ReadKernel<<<grid, block>>>(a, y1, rows, row_bytes); });
    const double base = time([&] {
      BaseKernel<<<grid, block>>>(a, static_cast<int>(f.type), x, y0, rows, cols);
    });
    std::printf("%s rows %zu x %d (%.2f GiB): bytes only %.1f GB/s, Gufo row dot %.1f GB/s",
                f.name, rows, cols, static_cast<double>(bytes) / 1073741824.0, read, base);
    if (f.type == GgmlType::kQ4_K) {
      std::vector<float> h0(rows), h1(rows);
      Check(hipMemcpy(h0.data(), y0, rows * sizeof(float), hipMemcpyDeviceToHost), "y0 out");
      double worst = 0;
      std::size_t same = 0;
      for (int waves : {8, 16, 32}) {
        const dim3 g2(static_cast<unsigned>((rows + waves - 1) / waves)), b2(waves * 32);
        const double shared = time([&] {
          if (waves == 4)
            SharedXsumKernel<4><<<g2, b2>>>(a, x, y1, rows, cols);
          else if (waves == 8)
            SharedXsumKernel<8><<<g2, b2>>>(a, x, y1, rows, cols);
          else if (waves == 16)
            SharedXsumKernel<16><<<g2, b2>>>(a, x, y1, rows, cols);
          else
            SharedXsumKernel<32><<<g2, b2>>>(a, x, y1, rows, cols);
        });
        Check(hipMemcpy(h1.data(), y1, rows * sizeof(float), hipMemcpyDeviceToHost), "y1 out");
        same = 0;
        worst = 0;
        for (std::size_t r = 0; r < rows; ++r) {
          worst = std::max(worst, static_cast<double>(std::fabs(h0[r] - h1[r])));
          same += h0[r] == h1[r] ? 1 : 0;
        }
        std::printf("\n  Q4KRowDot, %d rows per block: %.1f GB/s (max diff %.3e, %zu of %zu rows bit-equal)",
                    waves, shared, worst, same, rows);
      }
    }
    std::printf("\n");
    (void)hipFree(a);
    (void)hipFree(y0);
    (void)hipFree(y1);
  }
  (void)hipFree(x);
  return 0;
}

int IndexBench(int past, int n_tokens) {
  const int heads = 4, dim = 128, qw = heads * dim, q_stride = 2048;
  const int total = past + n_tokens;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0F, 1.0F);
  std::vector<float> hq(static_cast<std::size_t>(qw) * q_stride), hk(static_cast<std::size_t>(total) * dim),
      hw(static_cast<std::size_t>(n_tokens) * heads);
  for (float& v : hq) v = nd(rng) * 0.3F;
  for (float& v : hk) v = nd(rng);
  for (float& v : hw) v = nd(rng);
  float *q = nullptr, *k = nullptr, *w = nullptr, *s0 = nullptr, *s1 = nullptr;
  const std::size_t sbytes = static_cast<std::size_t>(n_tokens) * total * sizeof(float);
  Check(hipMalloc(reinterpret_cast<void**>(&q), hq.size() * 4), "q");
  Check(hipMalloc(reinterpret_cast<void**>(&k), hk.size() * 4), "k");
  Check(hipMalloc(reinterpret_cast<void**>(&w), hw.size() * 4), "w");
  Check(hipMalloc(reinterpret_cast<void**>(&s0), sbytes), "s0");
  Check(hipMalloc(reinterpret_cast<void**>(&s1), sbytes), "s1");
  Check(hipMemcpy(q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice), "q copy");
  Check(hipMemcpy(k, hk.data(), hk.size() * 4, hipMemcpyHostToDevice), "k copy");
  Check(hipMemcpy(w, hw.data(), hw.size() * 4, hipMemcpyHostToDevice), "w copy");
  Check(hipMemset(s0, 0, sbytes), "s0 zero");
  Check(hipMemset(s1, 0, sbytes), "s1 zero");
  const float scale = 1.0F / std::sqrt(static_cast<float>(qw));
  const auto time = [&](auto&& launch) {
    launch();
    Check(hipDeviceSynchronize(), "sync");
    double best = 1e9;
    for (int r = 0; r < 4; ++r) {
      const auto a = std::chrono::steady_clock::now();
      launch();
      Check(hipDeviceSynchronize(), "sync");
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
    }
    return best * 1e3;
  };
  const unsigned ty = static_cast<unsigned>((n_tokens + 31) / 32);
  const double base = time([&] {
    IdxBase<<<dim3(static_cast<unsigned>((total + 7) / 8), ty), dim3(256)>>>(
        q, q_stride, k, w, s0, total, past, n_tokens, 0, heads, dim, scale);
  });
  std::printf("indexer scores, %d tokens over %d keys: a wave per key %.1f ms a layer (%.3f ms/token over 9 layers)\n",
              n_tokens, total, base, base * 9 / n_tokens);
  std::vector<float> h0(static_cast<std::size_t>(n_tokens) * total), h1(h0.size());
  Check(hipMemcpy(h0.data(), s0, sbytes, hipMemcpyDeviceToHost), "s0 out");
  const unsigned gx = static_cast<unsigned>((total + 8 * kIndexKeysPerWave - 1) / (8 * kIndexKeysPerWave));
  const double ms = time([&] {
    IndexScoreKernel<<<dim3(gx, ty), dim3(256)>>>(q, q_stride, k, w, s1, total, past, n_tokens, 0,
                                                  heads, dim, scale);
  });
  Check(hipMemcpy(h1.data(), s1, sbytes, hipMemcpyDeviceToHost), "s1 out");
  const bool same = std::memcmp(h0.data(), h1.data(), sbytes) == 0;
  std::printf("  IndexScoreKernel, %d keys per wave: %.1f ms (%.2fx), %s\n", kIndexKeysPerWave, ms,
              base / ms, same ? "bit-equal" : "DIFFERENT");
  Check(hipFree(q), "free");
  Check(hipFree(k), "free");
  Check(hipFree(w), "free");
  Check(hipFree(s0), "free");
  Check(hipFree(s1), "free");
  return same ? 0 : 1;
}

}  // namespace gufo::models::mistral5_nano
