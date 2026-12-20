// Reference GPU engine for Mistral 5 Nano: weight upload, kernels and one plain
// forward pass. Every step follows tools/reference/nano_ref.py; the layer
// outputs of both are compared by tests/forward_check.cpp.
#include "engine.hpp"

#include <hip/hip_runtime.h>

#include <gufo/ext/families/qwen/kernels/prefill_quant_gemm.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "q4k_dot.hpp"

namespace gufo::models::mistral5_nano {
namespace {

// ---- Device formats ----------------------------------------------------------

// Storage of a dense matrix on the device. Quantized matrices (Q8_0, Q4_K,
// Q6_K) stay in their GGUF blocks, which Gufo's quantized GEMV and GEMM
// kernels read directly.
enum MatFormat : int {
  kF32 = 0,     // float
  kF16 = 1,     // half
  kBF16 = 3,    // upper half of a float
  kNative = 2,  // GGUF blocks of type `gtype`
};

struct DevMat {
  int fmt{kF32};
  int rows{0};
  int cols{0};
  int gtype{0};
  void* q{nullptr};
};

// Routed experts, MXFP4: per 32 values one exponent byte and 16 bytes of
// 4-bit codes, stored as two arrays.
struct DevExperts {
  std::uint8_t* nib{nullptr};
  std::uint8_t* ex{nullptr};
  int stride{0};  // bytes between rows of `nib`
  int rows{0};
  int cols{0};
  int count{0};
};

constexpr int kWideBlock = 256;
// Bytes added between rows of expert codes; see UploadExperts.
constexpr int kExpertRowPad = 64;

// ---- Device helpers ----------------------------------------------------------

__device__ inline float BitsToFloat(std::uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}

__device__ inline float Sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ inline float ReluSqr(float x) {
  const float clamped = 16.0F * tanhf(x * (1.0F / 16.0F));
  const float r = clamped > 0.0F ? clamped : 0.0F;
  return r * r;
}

// MXFP4 code to twice its E2M1 value: 0,1,2,3,4,6,8,12 and their negatives.
__device__ inline float Fp4Value(std::uint32_t code) {
  const std::uint32_t m = code & 7U;
  const std::uint32_t mag = m < 4U ? m : (2U + (m & 1U)) << ((m >> 1U) - 1U);
  const float value = static_cast<float>(mag);
  return (code & 8U) != 0U ? -value : value;
}

__device__ inline std::uint32_t Load32(const std::uint8_t* p) {
  std::uint32_t value;
  __builtin_memcpy(&value, p, sizeof(value));
  return value;
}

// Half of the E8M0 scale, matching GGML_E8M0_TO_FP32_HALF.
__device__ inline float E8m0Half(std::uint32_t e) {
  return BitsToFloat(e < 2U ? (0x00200000U << e) : ((e - 1U) << 23U));
}

// Sums acc[0..n) into acc[0]; n is the (power of two) block size and every
// thread has written acc[tid].
#define NANO_REDUCE_SUM(acc, n)                      \
  for (int step_ = (n) >> 1; step_ > 0; step_ >>= 1) { \
    __syncthreads();                                 \
    if (tid < step_)                                 \
      acc[tid] += acc[tid + step_];                  \
  }                                                  \
  __syncthreads();

// ---- Kernels -----------------------------------------------------------------

// y[t][row] = W[row] . x[t] for float matrices; one wave per row and group of
// NT tokens, lane l taking columns l, l + 32, ... Each (row, t) sum runs in the
// same order whatever the grouping.
template <int FMT, int NT>
__global__ void GemmKernel(const void* q, int rows, int cols, const float* x,
                           int xstride, float* y, int ystride, int n_tokens) {
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const std::size_t row = blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U);
  if (row >= static_cast<std::size_t>(rows))
    return;
  int ts[NT];
  const float* xs[NT];
  float acc[NT];
  for (int n = 0; n < NT; ++n) {
    const int t = static_cast<int>(blockIdx.y) * NT + n;
    ts[n] = t < n_tokens ? t : n_tokens - 1;
    xs[n] = x + static_cast<std::size_t>(ts[n]) * xstride;
    acc[n] = 0.0F;
  }
  // Eight consecutive columns per lane and step (cols is a multiple of 8).
  for (int c = lane * 8; c < cols; c += 256) {
    float w[8];
    if (FMT == kF32) {
      const float* p = static_cast<const float*>(q) + row * cols + c;
      for (int i = 0; i < 8; ++i)
        w[i] = p[i];
    } else if (FMT == kBF16) {
      const std::uint16_t* p = static_cast<const std::uint16_t*>(q) + row * cols + c;
      for (int i = 0; i < 8; ++i)
        w[i] = BitsToFloat(static_cast<std::uint32_t>(p[i]) << 16U);
    } else {
      const _Float16* p = static_cast<const _Float16*>(q) + row * cols + c;
      for (int i = 0; i < 8; ++i)
        w[i] = static_cast<float>(p[i]);
    }
    for (int n = 0; n < NT; ++n) {
      const float* xp = xs[n] + c;
      float a = acc[n];
      for (int i = 0; i < 8; ++i)
        a = __builtin_fmaf(w[i], xp[i], a);
      acc[n] = a;
    }
  }
  for (int n = 0; n < NT; ++n) {
    float sum = acc[n];
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off);
    if (lane == 0)
      y[static_cast<std::size_t>(ts[n]) * ystride + row] = sum;
  }
}

// Several matrix-vector products in one launch, for decoding one token: a wave
// takes one row of one job, and a block of kGemvWaves rows belongs to one job.
// Each row's sum is the one the separate launches compute (Gufo's quantized
// row dot, its Q8_0 row arithmetic, or GemmKernel's float row), so the results
// do not change; only the launches do.
//
// Q4_K rows, most of the weights a token reads, take Q4KRowDot (q4k_dot.hpp):
// Gufo's arithmetic with the sums of x formed once per block of rows, bit-equal
// and about 8% faster.
enum GemvKind : int { kJobKQuant = 0, kJobQ8 = 1, kJobF32 = 2, kJobF16 = 3, kJobBF16 = 4, kJobQ4K = 5 };
struct GemvJob {
  const void* a;
  const float* x;
  float* y;
  int rows;
  int cols;
  int kind;
  int gtype;
  int blocks;
};
constexpr int kMaxGemvJobs = 4;
constexpr int kGemvWaves = 16;
constexpr int kGemvMaxSubs = kQ4KMaxSubs;
struct GemvJobs {
  GemvJob job[kMaxGemvJobs];
  int count;
};

__global__ void MultiGemvKernel(GemvJobs jobs) {
  __shared__ float xs[kGemvMaxSubs];
  const std::size_t lane = threadIdx.x & 31U;
  int blk = static_cast<int>(blockIdx.x);
  int j = 0;
  while (j < jobs.count && blk >= jobs.job[j].blocks) {
    blk -= jobs.job[j].blocks;
    ++j;
  }
  if (j >= jobs.count)
    return;
  const void* a = jobs.job[j].a;
  const float* x = jobs.job[j].x;
  const int cols = jobs.job[j].cols;
  const int kind = jobs.job[j].kind;
  if (kind == kJobQ4K) {
    Q4KXSums(x, cols, xs);
    __syncthreads();
  }
  const std::size_t row = static_cast<std::size_t>(blk) * kGemvWaves + (threadIdx.x >> 5U);
  if (row >= static_cast<std::size_t>(jobs.job[j].rows))
    return;
  float sum = 0.0F;
  if (kind == kJobQ4K) {
    sum = Q4KRowDot(a, row, x, cols, xs, lane);
  } else if (kind == kJobKQuant) {
    sum = ::gufo::hip::QuantWarpBlockDot(
        static_cast<::gufo::core::GgmlType>(jobs.job[j].gtype), a, row, x,
        static_cast<std::size_t>(cols), lane, 0, 1);
  } else if (kind == kJobQ8) {
    const std::size_t num_blocks = static_cast<std::size_t>(cols) / ::gufo::hip::kQ8_0BlockSize;
    const auto* blocks = static_cast<const ::gufo::hip::Q8_0Block*>(a) + row * num_blocks;
    for (std::size_t b = lane; b < num_blocks; b += 32) {
      const float* xb = x + b * ::gufo::hip::kQ8_0BlockSize;
      const ::gufo::hip::Q8_0Block& w = blocks[b];
      const float d = __half2float(w.d);
      float dot = 0.0F;
#pragma unroll
      for (int i = 0; i < 32; ++i)
        dot += static_cast<float>(w.qs[i]) * xb[i];
      sum += d * dot;
    }
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off);
  } else {
    for (int c = static_cast<int>(lane) * 8; c < cols; c += 256) {
      float w[8];
      if (kind == kJobF32) {
        const float* p = static_cast<const float*>(a) + row * cols + c;
        for (int i = 0; i < 8; ++i)
          w[i] = p[i];
      } else if (kind == kJobBF16) {
        const std::uint16_t* p = static_cast<const std::uint16_t*>(a) + row * cols + c;
        for (int i = 0; i < 8; ++i)
          w[i] = BitsToFloat(static_cast<std::uint32_t>(p[i]) << 16U);
      } else {
        const _Float16* p = static_cast<const _Float16*>(a) + row * cols + c;
        for (int i = 0; i < 8; ++i)
          w[i] = static_cast<float>(p[i]);
      }
      const float* xp = x + c;
      for (int i = 0; i < 8; ++i)
        sum = __builtin_fmaf(w[i], xp[i], sum);
    }
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off);
  }
  if (lane == 0)
    jobs.job[j].y[row] = sum;
}

// streams[t][s] = embedding row of token t, for every stream. kNative is Q8_0.
template <int FMT>
__global__ void EmbedKernel(const void* q, int cols,
                            const std::uint32_t* tokens, float* streams,
                            int n_stream, int n_tokens) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index >= static_cast<std::size_t>(n_tokens) * cols)
    return;
  const std::size_t t = index / cols;
  const std::size_t e = index % cols;
  const std::size_t row = tokens[t];
  float value;
  if (FMT == kF32) {
    value = static_cast<const float*>(q)[row * cols + e];
  } else if (FMT == kF16) {
    value = static_cast<float>(static_cast<const _Float16*>(q)[row * cols + e]);
  } else {
    const std::uint8_t* block = static_cast<const std::uint8_t*>(q) +
                                (row * (cols / 32) + e / 32) * 34;
    _Float16 d;
    __builtin_memcpy(&d, block, sizeof(d));
    value = static_cast<float>(static_cast<std::int8_t>(block[2 + e % 32])) *
            static_cast<float>(d);
  }
  for (int s = 0; s < n_stream; ++s)
    streams[(t * n_stream + s) * cols + e] = value;
}

// streams[first + t][s] = rows[t], for every stream.
__global__ void InputRowsKernel(const float* rows, float* streams, int cols,
                                int n_stream, int first, int count) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index >= static_cast<std::size_t>(count) * cols)
    return;
  const std::size_t t = index / cols;
  const std::size_t e = index % cols;
  const float value = rows[index];
  for (int s = 0; s < n_stream; ++s)
    streams[((first + t) * n_stream + s) * cols + e] = value;
}

// One pass over a token's streams in two launches. StreamStepKernel, a block
// per 256 values of a token, applies an optional write
//   streams[r] = sum_s mix[r][s] * streams[s] + w[r] * (update + update2)
// and up to two reads
//   out_k = sum_s read_k[s] * streams[s],
// leaving each block's sum of squares in `partial` [token][read][block];
// StreamNormKernel then scales the reads to rms_norm(out_k) * norm_k. One
// block for the whole token would keep the pass on a single compute unit.
__global__ void StreamStepKernel(float* streams, const float* mix, const float* w,
                                 const float* update, const float* update2,
                                 const float* rw0, float* ro0, const float* rw1,
                                 float* ro1, float* partial, int width,
                                 int n_stream) {
  __shared__ float acc[2][kWideBlock];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.y;
  const std::size_t e = blockIdx.x * static_cast<std::size_t>(kWideBlock) + tid;
  const int blocks = width / kWideBlock;
  float val[8];
  for (int s = 0; s < n_stream; ++s)
    val[s] = streams[(t * n_stream + s) * width + e];
  if (update != nullptr) {
    float u = update[t * width + e];
    if (update2 != nullptr)
      u += update2[t * width + e];
    float next[8];
    for (int r = 0; r < n_stream; ++r) {
      float value = w[r] * u;
      for (int s = 0; s < n_stream; ++s)
        value += mix[r * n_stream + s] * val[s];
      next[r] = value;
      streams[(t * n_stream + r) * width + e] = value;
    }
    for (int s = 0; s < n_stream; ++s)
      val[s] = next[s];
  }
  float squares0 = 0.0F;
  float squares1 = 0.0F;
  if (ro0 != nullptr) {
    float value = 0.0F;
    for (int s = 0; s < n_stream; ++s)
      value += rw0[s] * val[s];
    ro0[t * width + e] = value;
    squares0 = value * value;
  }
  if (ro1 != nullptr) {
    float value = 0.0F;
    for (int s = 0; s < n_stream; ++s)
      value += rw1[s] * val[s];
    ro1[t * width + e] = value;
    squares1 = value * value;
  }
  acc[0][tid] = squares0;
  acc[1][tid] = squares1;
  for (int step = kWideBlock >> 1; step > 0; step >>= 1) {
    __syncthreads();
    if (tid < step) {
      acc[0][tid] += acc[0][tid + step];
      acc[1][tid] += acc[1][tid + step];
    }
  }
  __syncthreads();
  if (tid == 0) {
    partial[(t * 2 + 0) * blocks + blockIdx.x] = acc[0][0];
    partial[(t * 2 + 1) * blocks + blockIdx.x] = acc[1][0];
  }
}

__global__ void StreamNormKernel(const float* partial, const float* rn0,
                                 float* ro0, const float* rn1, float* ro1,
                                 float eps, int width) {
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.y;
  const std::size_t e = blockIdx.x * static_cast<std::size_t>(kWideBlock) + tid;
  const int blocks = width / kWideBlock;
  float total0 = 0.0F;
  float total1 = 0.0F;
  for (int b = 0; b < blocks; ++b) {
    total0 += partial[(t * 2 + 0) * blocks + b];
    total1 += partial[(t * 2 + 1) * blocks + b];
  }
  if (ro0 != nullptr) {
    ro0[t * width + e] *=
        1.0F / sqrtf(total0 / static_cast<float>(width) + eps) * rn0[e];
  }
  if (ro1 != nullptr) {
    ro1[t * width + e] *=
        1.0F / sqrtf(total1 / static_cast<float>(width) + eps) * rn1[e];
  }
}

__global__ void ReluSqrKernel(float* x, std::size_t n) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index < n)
    x[index] = ReluSqr(x[index]);
}

// Causal convolution over time with SiLU: `history` holds the three inputs
// before this chunk, oldest first.
__global__ void ConvKernel(const float* history, const float* input,
                           int stride, const float* kernel, float* out,
                           int channels, int taps, int n_tokens) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index >= static_cast<std::size_t>(n_tokens) * channels)
    return;
  const int t = static_cast<int>(index / channels);
  const std::size_t c = index % channels;
  float sum = 0.0F;
  for (int k = 0; k < taps; ++k) {
    const int r = t + k - (taps - 1);
    const float value = r < 0 ? history[(r + taps - 1) * static_cast<std::size_t>(channels) + c]
                              : input[r * static_cast<std::size_t>(stride) + c];
    sum = __builtin_fmaf(value, kernel[c * taps + k], sum);
  }
  out[index] = sum * Sigmoid(sum);
}

// ConvKernel, ConvHistoryKernel and L2NormKernel for one token in one launch:
// a block per 128 channels, each thread convolving its channel, shifting that
// channel's history in place and, in the first `vectors` blocks (the queries
// and keys), joining the block's L2 normalization. Every sum runs in the
// order of the three kernels, so the results are theirs bit for bit.
__global__ void DeltaFrontKernel(float* history, const float* input,
                                 const float* kernel, float* out, int channels,
                                 int taps, int vectors, float eps) {
  __shared__ float acc[128];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t c = blockIdx.x * static_cast<std::size_t>(128) + tid;
  const int keep = taps - 1;
  const float x = input[c];
  float sum = 0.0F;
  float h[8];
  for (int k = 0; k < keep; ++k) {
    h[k] = history[k * static_cast<std::size_t>(channels) + c];
    sum = __builtin_fmaf(h[k], kernel[c * taps + k], sum);
  }
  sum = __builtin_fmaf(x, kernel[c * taps + keep], sum);
  for (int k = 0; k + 1 < keep; ++k)
    history[k * static_cast<std::size_t>(channels) + c] = h[k + 1];
  history[(keep - 1) * static_cast<std::size_t>(channels) + c] = x;
  const float value = sum * Sigmoid(sum);
  if (static_cast<int>(blockIdx.x) >= vectors) {
    out[c] = value;
    return;
  }
  acc[tid] = value * value;
  NANO_REDUCE_SUM(acc, 128)
  out[c] = value / sqrtf(acc[0] + eps);
}

// The history after this chunk: the last taps-1 rows of [history; input].
__global__ void ConvHistoryKernel(const float* history, const float* input,
                                  int stride, float* next, int channels,
                                  int taps, int n_tokens) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const int keep = taps - 1;
  if (index >= static_cast<std::size_t>(keep) * channels)
    return;
  const int j = static_cast<int>(index / channels);
  const std::size_t c = index % channels;
  const int r = n_tokens - keep + j;
  next[index] = r < 0 ? history[(r + keep) * static_cast<std::size_t>(channels) + c]
                      : input[r * static_cast<std::size_t>(stride) + c];
}

// In-place L2 normalization of `vectors` consecutive vectors of `width`
// (= block size) per token, starting at x[t * stride].
__global__ void L2NormKernel(float* x, int stride, int vectors, int width,
                             float eps) {
  __shared__ float acc[128];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.x / vectors;
  const std::size_t v = blockIdx.x % vectors;
  float* p = x + t * static_cast<std::size_t>(stride) + v * width;
  const float value = p[tid];
  acc[tid] = value * value;
  NANO_REDUCE_SUM(acc, 128)
  p[tid] = value / sqrtf(acc[0] + eps);
}

// Gated delta rule over the chunk. Rows of the state evolve independently;
// four adjacent lanes share one row, each keeping a quarter of it in
// registers. `mixed` holds, per token, the normalized queries [h][d], the
// normalized keys [r][h][d] and the values [r][h][v].
//
// With kGate (one token, v = 64 so a block is one group) the kernel also
// applies DeltaGateKernel: out = rms_norm_per_group(out * silu(gate)) * norm,
// summed in that kernel's order.
template <bool kGate>
__global__ void DeltaStepKernel(const float* mixed, const float* beta_raw,
                                const float* alpha_raw, int gate_stride,
                                const float* dt_bias,
                                const float* a, float* state, float* out,
                                int n_tokens, int channels, int h, int v, int r,
                                const float* gate, const float* norm, float eps) {
  constexpr int kD = 128;
  constexpr int kSeg = 32;
  __shared__ float acc[64];
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int row = index >> 2;
  const int seg = index & 3;
  if (row >= h * v)
    return;
  const int head = row / v;
  const int j = row % v;
  float* sp = state + static_cast<std::size_t>(row) * kD + seg * kSeg;
  float s[kSeg];
  for (int i = 0; i < kSeg; ++i)
    s[i] = sp[i];
  const float inv = 1.0F / sqrtf(static_cast<float>(kD));
  for (int t = 0; t < n_tokens; ++t) {
    const float* m = mixed + static_cast<std::size_t>(t) * channels;
    const float x = alpha_raw[t * gate_stride + head] + dt_bias[head];
    const float softplus = x > 20.0F ? x : logf(1.0F + expf(x));
    const float decay = expf(softplus * a[head]);
    for (int i = 0; i < kSeg; ++i)
      s[i] *= decay;
    for (int u = 0; u < r; ++u) {
      const float* key = m + h * kD + (u * h + head) * kD + seg * kSeg;
      float predicted = 0.0F;
      for (int i = 0; i < kSeg; ++i)
        predicted = __builtin_fmaf(s[i], key[i], predicted);
      predicted += __shfl_xor(predicted, 1);
      predicted += __shfl_xor(predicted, 2);
      const float value = m[h * kD * (1 + r) + (u * h + head) * v + j];
      const float delta =
          (value - predicted) * Sigmoid(beta_raw[t * gate_stride + u * h + head]);
      for (int i = 0; i < kSeg; ++i)
        s[i] = __builtin_fmaf(delta, key[i], s[i]);
    }
    const float* query = m + head * kD + seg * kSeg;
    float read = 0.0F;
    for (int i = 0; i < kSeg; ++i)
      read = __builtin_fmaf(s[i], query[i], read);
    read += __shfl_xor(read, 1);
    read += __shfl_xor(read, 2);
    if (!kGate) {
      if (seg == 0)
        out[static_cast<std::size_t>(t) * h * v + row] = read * inv;
      continue;
    }
    float value = 0.0F;
    if (seg == 0) {
      const float g = gate[head * v + j];
      value = (read * inv) * g * Sigmoid(g);
      acc[j] = value * value;
    }
    for (int step = 32; step > 0; step >>= 1) {
      __syncthreads();
      if (seg == 0 && j < step)
        acc[j] += acc[j + step];
    }
    __syncthreads();
    if (seg == 0) {
      out[static_cast<std::size_t>(t) * h * v + row] =
          value / sqrtf(acc[0] / static_cast<float>(v) + eps) * norm[head * v + j];
    }
    __syncthreads();
  }
  for (int i = 0; i < kSeg; ++i)
    sp[i] = s[i];
}

// out = rms_norm_per_group(out * silu(gate)) * norm; one block per
// (token, group), block size = values per group (64).
__global__ void DeltaGateKernel(float* out, const float* gate, int stride,
                                const float* norm, float eps, int h, int v) {
  __shared__ float acc[64];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.x / h;
  const std::size_t head = blockIdx.x % h;
  const std::size_t at = (t * h + head) * v + tid;
  const float g = gate[t * static_cast<std::size_t>(stride) + head * v + tid];
  const float value = out[at] * g * Sigmoid(g);
  acc[tid] = value * value;
  NANO_REDUCE_SUM(acc, 64)
  out[at] = value / sqrtf(acc[0] / static_cast<float>(v) + eps) *
            norm[head * v + tid];
}

// Multi-query attention over the cached keys and values, causal within the
// chunk, in three kernels. Scores: one wave per key and token computes the
// scaled dot products with every head's query, lane l taking eight columns.
//
// A token sees at most `window` keys (the indexer's top-k). While no more keys
// than that are visible to it, slot p of its score row is key p; past that the
// slots are the keys `sel` lists for it, in ascending order.
__global__ void AttnScoreKernel(const float* q, const float* keys, float* scores,
                                int score_stride, int past, int heads,
                                float scale, const int* sel, int window) {
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const int slot = static_cast<int>(blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U));
  const std::size_t t = blockIdx.y;
  const int visible = past + static_cast<int>(t) + 1;
  if (slot >= (visible < window ? visible : window))
    return;
  const int j = visible > window ? sel[t * static_cast<std::size_t>(window) + slot] : slot;
  float w[8];
  const float* kp = keys + static_cast<std::size_t>(j) * kWideBlock + lane * 8;
  for (int i = 0; i < 8; ++i)
    w[i] = kp[i];
  for (int h = 0; h < heads; ++h) {
    const float* xp = q + (t * heads + h) * kWideBlock + lane * 8;
    float a = 0.0F;
    for (int i = 0; i < 8; ++i)
      a = __builtin_fmaf(w[i], xp[i], a);
    for (int off = 16; off > 0; off >>= 1)
      a += __shfl_xor(a, off);
    if (lane == 0)
      scores[(t * heads + h) * static_cast<std::size_t>(score_stride) + slot] = a * scale;
  }
}

// Scores to unnormalized softmax weights and their sum; one block per
// (head, token).
__global__ void AttnSoftmaxKernel(float* scores, int score_stride, float* totals,
                                  int past, int heads, int window) {
  __shared__ float acc[kWideBlock];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t head = blockIdx.x;
  const std::size_t t = blockIdx.y;
  const int visible = past + static_cast<int>(t) + 1;
  const int n = visible < window ? visible : window;
  float* sc = scores + (t * heads + head) * static_cast<std::size_t>(score_stride);
  float best = -3.0e38F;
  for (int j = tid; j < n; j += kWideBlock)
    best = sc[j] > best ? sc[j] : best;
  acc[tid] = best;
  for (int step = kWideBlock >> 1; step > 0; step >>= 1) {
    __syncthreads();
    if (tid < step)
      acc[tid] = acc[tid] > acc[tid + step] ? acc[tid] : acc[tid + step];
  }
  __syncthreads();
  best = acc[0];
  __syncthreads();
  float total = 0.0F;
  for (int j = tid; j < n; j += kWideBlock) {
    const float e = expf(sc[j] - best);
    sc[j] = e;
    total += e;
  }
  acc[tid] = total;
  NANO_REDUCE_SUM(acc, kWideBlock)
  if (tid == 0)
    totals[t * heads + head] = acc[0];
}

// out[t][head] = sum_j weight[t][head][j] * values[j] / total; one block per
// token, one thread per value column, the weights of 32 keys at a time staged
// in shared memory so the values are read once for all heads.
__global__ void AttnMixKernel(const float* scores, int score_stride,
                              const float* totals, const float* values,
                              float* out, int past, int heads, const int* sel,
                              int window) {
  constexpr int kTile = 32;
  constexpr int kH = 16;
  __shared__ float s_p[kH][kTile];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.x;
  const int visible = past + static_cast<int>(t) + 1;
  const int n = visible < window ? visible : window;
  const int* list = visible > window ? sel + t * static_cast<std::size_t>(window) : nullptr;
  float acc[kH];
#pragma unroll
  for (int h = 0; h < kH; ++h)
    acc[h] = 0.0F;
  for (int j0 = 0; j0 < n; j0 += kTile) {
    for (int u = 0; u < 2; ++u) {
      const int index = tid * 2 + u;
      const int h = index / kTile;
      const int j = j0 + index % kTile;
      s_p[h][index % kTile] =
          (h < heads && j < n)
              ? scores[(t * heads + h) * static_cast<std::size_t>(score_stride) + j]
              : 0.0F;
    }
    __syncthreads();
    // Each tile is summed on its own and then added, the order
    // AttnMixTileKernel and AttnMixSumKernel reproduce.
    float part[kH];
#pragma unroll
    for (int h = 0; h < kH; ++h)
      part[h] = 0.0F;
    for (int jj = 0; jj < kTile; ++jj) {
      const int slot = j0 + jj < n ? j0 + jj : n - 1;
      const int j = list != nullptr ? list[slot] : slot;
      const float v = values[static_cast<std::size_t>(j) * kWideBlock + tid];
#pragma unroll
      for (int h = 0; h < kH; ++h)
        part[h] = __builtin_fmaf(s_p[h][jj], v, part[h]);
    }
#pragma unroll
    for (int h = 0; h < kH; ++h)
      acc[h] += part[h];
    __syncthreads();
  }
  for (int h = 0; h < heads; ++h)
    out[(t * heads + h) * kWideBlock + tid] = acc[h] / totals[t * heads + h];
}

// AttnMixKernel for one token with a block per tile of 32 keys, for decoding:
// the tiles' sums go to `partial` [tile][head][column] and AttnMixSumKernel adds
// them in tile order, which gives AttnMixKernel's result bit for bit.
__global__ void AttnMixTileKernel(const float* scores, int score_stride,
                                  const float* values, float* partial, int n,
                                  int heads, const int* list) {
  constexpr int kTile = 32;
  constexpr int kH = 16;
  __shared__ float s_p[kH][kTile];
  const int tid = static_cast<int>(threadIdx.x);
  const int j0 = static_cast<int>(blockIdx.x) * kTile;
  for (int u = 0; u < 2; ++u) {
    const int index = tid * 2 + u;
    const int h = index / kTile;
    const int j = j0 + index % kTile;
    s_p[h][index % kTile] =
        (h < heads && j < n)
            ? scores[h * static_cast<std::size_t>(score_stride) + j]
            : 0.0F;
  }
  __syncthreads();
  float part[kH];
#pragma unroll
  for (int h = 0; h < kH; ++h)
    part[h] = 0.0F;
  for (int jj = 0; jj < kTile; ++jj) {
    const int slot = j0 + jj < n ? j0 + jj : n - 1;
    const int j = list != nullptr ? list[slot] : slot;
    const float v = values[static_cast<std::size_t>(j) * kWideBlock + tid];
#pragma unroll
    for (int h = 0; h < kH; ++h)
      part[h] = __builtin_fmaf(s_p[h][jj], v, part[h]);
  }
  for (int h = 0; h < heads; ++h)
    partial[(blockIdx.x * static_cast<std::size_t>(heads) + h) * kWideBlock + tid] = part[h];
}

__global__ void AttnMixSumKernel(const float* partial, const float* totals,
                                 float* out, int tiles, int heads) {
  const int tid = static_cast<int>(threadIdx.x);
  const int h = static_cast<int>(blockIdx.x);
  float acc = 0.0F;
  for (int tile = 0; tile < tiles; ++tile)
    acc += partial[(static_cast<std::size_t>(tile) * heads + h) * kWideBlock + tid];
  out[h * kWideBlock + tid] = acc / totals[h];
}

// ---- Lightning indexer --------------------------------------------------------

// out[t] = LayerNorm(x[t]) * w + b over `width` values; one block per token.
__global__ void LayerNormKernel(const float* x, int xstride, float* out,
                                int ostride, const float* w, const float* b,
                                int width, float eps) {
  __shared__ float acc[kWideBlock];
  const int tid = static_cast<int>(threadIdx.x);
  const float* row = x + static_cast<std::size_t>(blockIdx.x) * xstride;
  float sum = 0.0F;
  for (int i = tid; i < width; i += kWideBlock)
    sum += row[i];
  acc[tid] = sum;
  NANO_REDUCE_SUM(acc, kWideBlock)
  const float mean = acc[0] / static_cast<float>(width);
  __syncthreads();
  float sq = 0.0F;
  for (int i = tid; i < width; i += kWideBlock) {
    const float d = row[i] - mean;
    sq += d * d;
  }
  acc[tid] = sq;
  NANO_REDUCE_SUM(acc, kWideBlock)
  const float inv = 1.0F / sqrtf(acc[0] / static_cast<float>(width) + eps);
  float* o = out + static_cast<std::size_t>(blockIdx.x) * ostride;
  for (int i = tid; i < width; i += kWideBlock)
    o[i] = (row[i] - mean) * inv * w[i] + b[i];
}

// in [t][width] to out [width][stride], so that neighbouring tokens are
// neighbouring floats.
__global__ void TransposeKernel(const float* in, int in_stride, float* out,
                                int out_stride, int width, int n_tokens) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= static_cast<std::size_t>(width) * n_tokens)
    return;
  const std::size_t t = i % n_tokens;
  const std::size_t c = i / n_tokens;
  out[c * out_stride + t] = in[t * in_stride + c];
}

// score[t][j] = sum_h relu(q[t][h] . key[j]) * weight[t][h] * scale for the keys
// token t sees. One wave per key, one lane per token of a group of 32; `qt` is
// [head * dim + c][token]. Tokens that see no more than `window` keys need no
// scores and are skipped.
__global__ void IndexScoreKernel(const float* qt, int q_stride, const float* keys,
                                 const float* weights, float* scores,
                                 int score_stride, int past, int n_tokens,
                                 int first_token, int heads, int dim, float scale) {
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

// The same scores for the float path, where few tokens arrive at a time: one
// wave per key and token, the lanes sharing each dot product. `q` is
// [token][head * dim + c].
__global__ void IndexScoreWaveKernel(const float* q, const float* keys,
                                     const float* weights, float* scores,
                                     int score_stride, int past, int first_token,
                                     int heads, int dim, float scale) {
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const int j = static_cast<int>(blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U));
  const int t = first_token + static_cast<int>(blockIdx.y);
  if (j > past + t)
    return;
  const int per_lane = dim / 32;
  const float* kp = keys + static_cast<std::size_t>(j) * dim + lane * per_lane;
  const float* qp = q + static_cast<std::size_t>(t) * heads * dim + lane * per_lane;
  float score = 0.0F;
  for (int h = 0; h < heads; ++h) {
    float a = 0.0F;
    for (int c = 0; c < per_lane; ++c)
      a = __builtin_fmaf(qp[h * dim + c], kp[c], a);
    for (int off = 16; off > 0; off >>= 1)
      a += __shfl_xor(a, off);
    score += (a > 0.0F ? a : 0.0F) * weights[static_cast<std::size_t>(t) * heads + h];
  }
  if (lane == 0)
    scores[static_cast<std::size_t>(t) * score_stride + j] = score * scale;
}

__device__ inline std::uint32_t ScoreKey(float value) {
  std::uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x80000000U) != 0U ? ~bits : bits | 0x80000000U;
}

// The `window` best-scored keys of each token that sees more than that, as
// ascending key indices; equal scores go to the lower index. One block of
// kSelectBlock threads per token: a three-digit radix select finds the score
// of rank `window`, then the keys above it and the first equal ones are
// written in order. Nothing here runs longer than a few hundred steps on one
// thread: the bins are searched by groups of eight, the segment offsets by
// groups of 32.
constexpr int kSelectBlock = 1024;
__global__ void IndexSelectKernel(const float* scores, int score_stride, int* sel,
                                  int past, int first_token, int window) {
  constexpr int kBins = 2048;
  constexpr int kGroup = 8;
  constexpr int kGroups = kBins / kGroup;
  __shared__ int hist[kBins];
  __shared__ int part[kGroups];
  __shared__ int seg_gt[kSelectBlock];
  __shared__ int seg_eq[kSelectBlock];
  __shared__ int wave_gt[kSelectBlock / 32];
  __shared__ int wave_eq[kSelectBlock / 32];
  __shared__ std::uint32_t s_prefix;
  __shared__ int s_need;
  const int tid = static_cast<int>(threadIdx.x);
  const int t = first_token + static_cast<int>(blockIdx.x);
  const int n = past + t + 1;
  if (n <= window)
    return;
  const float* row = scores + static_cast<std::size_t>(t) * score_stride;
  if (tid == 0) {
    s_prefix = 0U;
    s_need = window;
  }
  // Digits of 11, 11 and 10 bits, most significant first.
  const int shifts[3] = {21, 10, 0};
  const int widths[3] = {11, 11, 10};
  for (int pass = 0; pass < 3; ++pass) {
    for (int b = tid; b < kBins; b += kSelectBlock)
      hist[b] = 0;
    __syncthreads();
    const std::uint32_t prefix = s_prefix;
    const int shift = shifts[pass];
    const int upper = shift + widths[pass];
    const std::uint32_t mask = (1U << widths[pass]) - 1U;
    for (int j = tid; j < n; j += kSelectBlock) {
      const std::uint32_t key = ScoreKey(row[j]);
      if (upper >= 32 || (key >> upper) == prefix)
        atomicAdd(&hist[(key >> shift) & mask], 1);
    }
    __syncthreads();
    if (tid < kGroups) {
      int sum = 0;
      for (int i = 0; i < kGroup; ++i)
        sum += hist[tid * kGroup + i];
      part[tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
      // The highest bin whose count, added to those above it, reaches `need`
      // (bin 0 when none does): first its group, then the bin.
      int need = s_need;
      int group = kGroups - 1;
      for (; group > 0; --group) {
        if (part[group] >= need)
          break;
        need -= part[group];
      }
      int bin = group * kGroup + kGroup - 1;
      for (; bin > group * kGroup; --bin) {
        if (hist[bin] >= need)
          break;
        need -= hist[bin];
      }
      s_need = need;
      s_prefix = (prefix << widths[pass]) | static_cast<std::uint32_t>(bin);
    }
    __syncthreads();
  }
  const std::uint32_t threshold = s_prefix;
  const int need_eq = s_need;
  const int seg = (n + kSelectBlock - 1) / kSelectBlock;
  const int begin = tid * seg < n ? tid * seg : n;
  const int end = begin + seg < n ? begin + seg : n;
  int gt = 0;
  int eq = 0;
  for (int j = begin; j < end; ++j) {
    const std::uint32_t key = ScoreKey(row[j]);
    gt += key > threshold ? 1 : 0;
    eq += key == threshold ? 1 : 0;
  }
  seg_gt[tid] = gt;
  seg_eq[tid] = eq;
  __syncthreads();
  // Exclusive prefix sums over the segments: within each group of 32, then
  // over the groups.
  const int wave = tid >> 5;
  if ((tid & 31) == 0) {
    int sum_gt = 0;
    int sum_eq = 0;
    for (int i = tid; i < tid + 32; ++i) {
      const int g = seg_gt[i];
      const int e = seg_eq[i];
      seg_gt[i] = sum_gt;
      seg_eq[i] = sum_eq;
      sum_gt += g;
      sum_eq += e;
    }
    wave_gt[wave] = sum_gt;
    wave_eq[wave] = sum_eq;
  }
  __syncthreads();
  if (tid == 0) {
    int sum_gt = 0;
    int sum_eq = 0;
    for (int i = 0; i < kSelectBlock / 32; ++i) {
      const int g = wave_gt[i];
      const int e = wave_eq[i];
      wave_gt[i] = sum_gt;
      wave_eq[i] = sum_eq;
      sum_gt += g;
      sum_eq += e;
    }
  }
  __syncthreads();
  int rank = seg_eq[tid] + wave_eq[wave];
  int at = seg_gt[tid] + wave_gt[wave] + (rank < need_eq ? rank : need_eq);
  int* out = sel + static_cast<std::size_t>(t) * window;
  for (int j = begin; j < end; ++j) {
    const std::uint32_t key = ScoreKey(row[j]);
    if (key > threshold) {
      out[at++] = j;
    } else if (key == threshold) {
      if (rank < need_eq)
        out[at++] = j;
      ++rank;
    }
  }
}

// Sigmoid routing with a score-space bias: the top `used` experts by
// probability + bias, in that order, and their probabilities; equal scores go
// to the lower expert. A block ranks kRouteBlock experts of a token against
// all of them, so the comparisons spread over the device. ExpertCombineKernel
// turns the probabilities into weights.
constexpr int kRouteBlock = 64;
__global__ void RouteKernel(const float* logits, const float* bias, int* ids,
                            float* chosen, int experts, int used) {
  __shared__ float select[1024];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.y;
  for (int j = tid; j < experts; j += kRouteBlock)
    select[j] = Sigmoid(logits[t * experts + j]) + bias[j];
  __syncthreads();
  const int me = static_cast<int>(blockIdx.x) * kRouteBlock + tid;
  const float mine = select[me];
  int rank = 0;
  for (int j = 0; j < experts; ++j) {
    const float other = select[j];
    rank += (other > mine || (other == mine && j < me)) ? 1 : 0;
  }
  if (rank < used) {
    ids[t * used + rank] = me;
    chosen[t * used + rank] = Sigmoid(logits[t * experts + me]);
  }
}

// Routed expert products, one wave per output row: lane l takes the 32-value
// blocks l, l + 32, ... of the row and the wave sums the lanes. An item is one
// expert applied to NT slots (slot = token * used + k); short items repeat a
// slot. Every (slot, row) sum runs in the same order whatever the grouping, so
// the result does not depend on how slots are grouped into items.
//   kUp:  hidden[slot][row] = relu_sqr(up[expert][row] . x[token(slot)])
//   else: out[slot][row]    = down[expert][row] . x[slot]
template <int NT, bool kUp>
__global__ void ExpertKernel(const std::uint8_t* nib, const std::uint8_t* ex,
                             const int* item_expert, const int* item_slots,
                             const float* x, float* out, int used, int rows,
                             int cols, int stride) {
  // The up product has few blocks per row, so there a wave takes four rows
  // (eight lanes each); the down product gives a row the whole wave.
  constexpr int kLanes = kUp ? 8 : 32;
  // The sixteen code values, looked up instead of computed per weight.
  __shared__ float s_value[16];
  if (threadIdx.x < 16)
    s_value[threadIdx.x] = Fp4Value(threadIdx.x);
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x) % kLanes;
  const int row = static_cast<int>(blockIdx.x * (blockDim.x / kLanes) +
                                   threadIdx.x / kLanes);
  if (row >= rows)
    return;
  const std::size_t item = blockIdx.y;
  const std::size_t base = static_cast<std::size_t>(item_expert[item]) * rows + row;
  const std::uint8_t* codes = nib + base * stride;
  const std::uint8_t* exps = ex + base * (cols / 32);
  const float* xs[NT];
  int slots[NT];
  float acc[NT];
  for (int n = 0; n < NT; ++n) {
    slots[n] = item_slots[item * NT + n];
    xs[n] = x + static_cast<std::size_t>(kUp ? slots[n] / used : slots[n]) * cols;
    acc[n] = 0.0F;
  }
  for (int b = lane; b < cols / 32; b += kLanes) {
    const std::uint32_t words[4] = {
        Load32(codes + b * 16), Load32(codes + b * 16 + 4),
        Load32(codes + b * 16 + 8), Load32(codes + b * 16 + 12)};
    const float scale = E8m0Half(exps[b]);
    float part[NT];
    for (int n = 0; n < NT; ++n)
      part[n] = 0.0F;
    // Four consecutive values at a time: values 0-7 and 8-15 are the low
    // nibbles of the first and second eight bytes, 16-31 the high nibbles.
    for (int q = 0; q < 8; ++q) {
      const std::uint32_t word = words[((q >> 1) & 1) * 2 + (q & 1)] >> (q >= 4 ? 4 : 0);
      const float w0 = s_value[word & 15U];
      const float w1 = s_value[(word >> 8U) & 15U];
      const float w2 = s_value[(word >> 16U) & 15U];
      const float w3 = s_value[(word >> 24U) & 15U];
      for (int n = 0; n < NT; ++n) {
        const float4 xv = *reinterpret_cast<const float4*>(xs[n] + b * 32 + q * 4);
        float p = part[n];
        p = __builtin_fmaf(w0, xv.x, p);
        p = __builtin_fmaf(w1, xv.y, p);
        p = __builtin_fmaf(w2, xv.z, p);
        p = __builtin_fmaf(w3, xv.w, p);
        part[n] = p;
      }
    }
    for (int n = 0; n < NT; ++n)
      acc[n] = __builtin_fmaf(part[n], scale, acc[n]);
  }
  for (int n = 0; n < NT; ++n) {
    float sum = acc[n];
    for (int off = kLanes >> 1; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off);
    if (lane == 0) {
      out[static_cast<std::size_t>(slots[n]) * rows + row] =
          kUp ? ReluSqr(sum) : sum;
    }
  }
}

// ---- 8-bit expert route (batched path) -----------------------------------------

using I32x4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using I32x8 = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// Four MXFP4 codes, one per byte, to four int8 (twice the E2M1 value).
__device__ inline std::uint32_t Fp4Bytes(std::uint32_t w) {
  const std::uint32_t low2 = w & 0x03030303U;
  const std::uint32_t b2 = (0x02020202U + (w & 0x01010101U)) << 1U;
  const std::uint32_t wide = ((w >> 1U) & 0x01010101U) * 0xFFU;
  const std::uint32_t big = b2 + (b2 & wide);
  const std::uint32_t high = ((w >> 2U) & 0x01010101U) * 0xFFU;
  const std::uint32_t mag = (big & high) | (low2 & ~high);
  const std::uint32_t sign = ((w >> 3U) & 0x01010101U) * 0xFFU;
  const std::uint32_t neg = (0x80808080U - mag) ^ 0x80808080U;
  return (neg & sign) | (mag & ~sign);
}

// Rows of `cols` floats to int8 with one scale per 32 values: q = round(x / d),
// d = max|x| / 127. One wave per block of 32 values.
__global__ void QuantRowsKernel(const float* x, std::int8_t* q, float* d,
                                std::size_t blocks) {
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const std::size_t blk =
      blockIdx.x * static_cast<std::size_t>(blockDim.x >> 5U) + (threadIdx.x >> 5U);
  if (blk >= blocks)
    return;
  const float v = x[blk * 32 + lane];
  float amax = fabsf(v);
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor(amax, off));
  const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
  q[blk * 32 + lane] = static_cast<std::int8_t>(__builtin_rintf(v * inv));
  if (lane == 0)
    d[blk] = amax * (1.0F / 127.0F);
}

#ifndef NANO_DOWN_BK
#define NANO_DOWN_BK 16
#endif
// Slot tiles (16 slots each) one expert item may carry.
constexpr int kExpertTiles = 4;

// Routed expert products on 8-bit activations with the integer matrix
// instruction. A wave takes 32 rows of one expert and up to kExpertTiles tiles
// of 16 slots, 32 columns at a time: the lower lanes decode the first 16 rows,
// the upper lanes the next 16, and each decoded tile is multiplied by every
// slot tile. The integer sums are exact and are scaled by (weight block scale
// * activation block scale) into float sums in column order, so a (slot, row)
// result does not depend on how slots are grouped.
//   kUp:  out[slot][row] = relu_sqr(up[expert][row] . x[token(slot)])
//   else: out[slot][row] = down[expert][row] . x[slot]
template <bool kUp>
__global__ void ExpertWmmaKernel(const std::uint8_t* nib, const std::uint8_t* ex,
                                 const int* item_expert, const int* item_tiles,
                                 const int* item_slots, const std::int8_t* xq,
                                 const float* xd, float* out, int used, int rows,
                                 int cols, int stride, std::int8_t* out_q,
                                 float* out_d) {
  constexpr int kNB = kExpertTiles;
  // Column blocks staged at a time. The down product has 128 of them and
  // fewer rows to spread over, so it stages more per barrier.
  constexpr int kBK = kUp ? 8 : NANO_DOWN_BK;
  // The item's activations, staged once per block for its eight waves.
  __shared__ I32x4 s_b[kBK][kNB * 16][2];
  __shared__ float s_dx[kBK][kNB * 16];
  __shared__ float s_dw[8][2][16];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int r0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 32;
  const std::size_t item = blockIdx.y;
  const int nt = item_tiles[item];
  const int nb = cols / 32;
  // Staging role: thread (slot, part) copies two column blocks (64 bytes).
  const int st_slot = tid >> 2;
  const int st_part = tid & 3;
  const bool st_live = st_slot < nt * 16;
  const int st_id = item_slots[item * (kNB * 16) + (st_live ? st_slot : 0)];
  const std::size_t st_row = static_cast<std::size_t>(kUp ? st_id / used : st_id);
  const std::int8_t* st_x = xq + st_row * cols;
  const float* st_d = xd + st_row * nb;
  int slots[kNB];
  float acc[2][kNB][8];
#pragma unroll
  for (int n = 0; n < kNB; ++n) {
    slots[n] = item_slots[(item * kNB + (n < nt ? n : 0)) * 16 + sub];
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      acc[0][n][l] = 0.0F;
      acc[1][n][l] = 0.0F;
    }
  }
  const std::size_t base =
      static_cast<std::size_t>(item_expert[item]) * rows + r0 + half * 16 + sub;
  const std::uint8_t* codes = nib + base * stride;
  const std::uint8_t* exps = ex + base * nb;
  // The scale of row r of a tile sits at slot r / 2 (even r) or 8 + r / 2, so
  // a lane reads the eight rows it accumulates as two float4.
  const int dslot = (sub & 1) != 0 ? 8 + (sub >> 1) : (sub >> 1);
  for (int kb0 = 0; kb0 < nb; kb0 += kBK) {
    if (st_live) {
#pragma unroll
      for (int m = 0; m < kBK; m += 8) {
        const int at = m + 2 * st_part;
        const int kb = kb0 + at;
        I32x4 v[4];
        __builtin_memcpy(v, st_x + kb * 32, 64);
        s_b[at][st_slot][0] = v[0];
        s_b[at][st_slot][1] = v[1];
        s_b[at + 1][st_slot][0] = v[2];
        s_b[at + 1][st_slot][1] = v[3];
        s_dx[at][st_slot] = st_d[kb];
        s_dx[at + 1][st_slot] = st_d[kb + 1];
      }
    }
    __syncthreads();
    for (int k = 0; k < kBK; ++k) {
      const std::uint8_t* c = codes + (kb0 + k) * 16;
      I32x4 a0[2];
      I32x4 a1[2];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t w = Load32(c + j * 4);
        const int lo = static_cast<int>(Fp4Bytes(w & 0x0F0F0F0FU));
        const int hi = static_cast<int>(Fp4Bytes((w >> 4U) & 0x0F0F0F0FU));
        const int other_lo = __shfl_xor(lo, 16);
        const int other_hi = __shfl_xor(hi, 16);
        a0[0][j] = half != 0 ? other_lo : lo;
        a0[1][j] = half != 0 ? lo : other_lo;
        a1[0][j] = half != 0 ? other_hi : hi;
        a1[1][j] = half != 0 ? hi : other_hi;
      }
      s_dw[wave][half][dslot] = E8m0Half(exps[kb0 + k]);
      __builtin_amdgcn_wave_barrier();
      float dw[2][8];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float4 lo = *reinterpret_cast<const float4*>(&s_dw[wave][i][half * 8]);
        const float4 hi =
            *reinterpret_cast<const float4*>(&s_dw[wave][i][half * 8 + 4]);
        dw[i][0] = lo.x; dw[i][1] = lo.y; dw[i][2] = lo.z; dw[i][3] = lo.w;
        dw[i][4] = hi.x; dw[i][5] = hi.y; dw[i][6] = hi.z; dw[i][7] = hi.w;
      }
#pragma unroll
      for (int n = 0; n < kNB; ++n) {
        if (n < nt) {
          const I32x4 b0 = s_b[k][n * 16 + sub][0];
          const I32x4 b1 = s_b[k][n * 16 + sub][1];
          const float dx = s_dx[k][n * 16 + sub];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            I32x8 sum{};
            sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[i], true, b0,
                                                             sum, true);
            sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[i], true, b1,
                                                             sum, true);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              acc[i][n][l] = __builtin_fmaf(
                  dw[i][l] * dx, static_cast<float>(sum[l]), acc[i][n][l]);
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
    __syncthreads();
  }
  if (out_q != nullptr) {
    // The wave's 32 rows are one activation block of the next product: the
    // values go out as int8 with the block's scale, as QuantRowsKernel would
    // make them from the float rows.
#pragma unroll
    for (int n = 0; n < kNB; ++n) {
      if (n < nt) {
        float v[2][8];
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            v[i][l] = kUp ? ReluSqr(acc[i][n][l]) : acc[i][n][l];
            amax = fmaxf(amax, fabsf(v[i][l]));
          }
        }
        amax = fmaxf(amax, __shfl_xor(amax, 16));
        const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
        const std::size_t slot = static_cast<std::size_t>(slots[n]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int row = r0 + i * 16 + 2 * l + half;
            out_q[slot * rows + row] =
                static_cast<std::int8_t>(__builtin_rintf(v[i][l] * inv));
          }
        }
        if (half == 0)
          out_d[slot * (rows / 32) + r0 / 32] = amax * (1.0F / 127.0F);
      }
    }
    return;
  }
#pragma unroll
  for (int n = 0; n < kNB; ++n) {
    if (n < nt) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int row = r0 + i * 16 + 2 * l + half;
          out[static_cast<std::size_t>(slots[n]) * rows + row] =
              kUp ? ReluSqr(acc[i][n][l]) : acc[i][n][l];
        }
      }
    }
  }
}

// out[t] = rms_norm(sum_k weight(t, k) * partial[t][k]) * norm; one block per
// token.
__global__ void ExpertCombineKernel(const float* partial, const float* chosen,
                                    const float* norm, float eps, float* out,
                                    int used, int rows, float weight_scale,
                                    int normalize) {
  __shared__ float acc[kWideBlock];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.x;
  // The experts' weights: their probabilities, normalized when the model
  // says so, times its scale.
  float weights[32];
  float total = 0.0F;
  for (int j = 0; j < used; ++j)
    total += chosen[t * used + j];
  const float denom = total > 6.103515625e-5F ? total : 6.103515625e-5F;
  for (int j = 0; j < used; ++j) {
    const float p = chosen[t * used + j];
    weights[j] = normalize != 0 ? p / denom * weight_scale : p * weight_scale;
  }
  float squares = 0.0F;
  for (int row = tid; row < rows; row += kWideBlock) {
    float value = 0.0F;
    for (int k = 0; k < used; ++k)
      value += weights[k] * partial[(t * used + k) * rows + row];
    out[t * rows + row] = value;
    squares += value * value;
  }
  acc[tid] = squares;
  NANO_REDUCE_SUM(acc, kWideBlock)
  const float scale = 1.0F / sqrtf(acc[0] / static_cast<float>(rows) + eps);
  for (int row = tid; row < rows; row += kWideBlock)
    out[t * rows + row] *= scale * norm[row];
}

// ---- Host helpers ------------------------------------------------------------

constexpr std::uint16_t kTypeF32 = 0;
constexpr std::uint16_t kTypeF16 = 1;
constexpr std::uint16_t kTypeQ8_0 = 8;
constexpr std::uint16_t kTypeQ4_K = 12;
constexpr std::uint16_t kTypeQ6_K = 14;
constexpr std::uint16_t kTypeBF16 = 30;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string("HIP error in ") + what + ": " +
                             hipGetErrorString(status));
  }
}
#define NANO_HIP(call) Check((call), #call)

float HalfToFloat(std::uint16_t bits) {
  _Float16 value;
  std::memcpy(&value, &bits, sizeof(value));
  return static_cast<float>(value);
}

float Bf16ToFloat(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16U;
  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

std::uint16_t Load16(const std::uint8_t* p) {
  std::uint16_t value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

template <typename Fn>
void ParallelFor(std::size_t n, Fn&& fn) {
  const std::size_t workers =
      std::min<std::size_t>(n, std::min(8U, std::thread::hardware_concurrency()));
  if (workers <= 1) {
    for (std::size_t i = 0; i < n; ++i)
      fn(i);
    return;
  }
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> threads;
  for (std::size_t w = 0; w < workers; ++w) {
    threads.emplace_back([&] {
      for (std::size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1))
        fn(i);
    });
  }
  for (auto& thread : threads)
    thread.join();
}

unsigned Blocks(std::size_t n, unsigned block) {
  return static_cast<unsigned>((n + block - 1) / block);
}

}  // namespace

// ---- Engine state -------------------------------------------------------------

struct LayerWeights {
  // Hyper-connections.
  float* attn_read{nullptr};
  float* attn_write{nullptr};
  float* attn_mix{nullptr};
  float* ffn_read{nullptr};
  float* ffn_write{nullptr};
  float* ffn_mix{nullptr};
  float* moe_read{nullptr};
  float* attn_norm{nullptr};
  float* ffn_norm{nullptr};
  float* pre_exp_norm{nullptr};
  // Mixer.
  DevMat wq, wk, wv, wo;
  // Lightning indexer (attention layers).
  DevMat idx_k, idx_q, idx_proj;
  float* idx_qn_w{nullptr};
  float* idx_qn_b{nullptr};
  float* idx_kn_w{nullptr};
  float* idx_kn_b{nullptr};
  DevMat qkv;  // delta net: q, k, v and the output gate stacked
  DevMat ab;   // delta net: beta and alpha stacked
  float* conv{nullptr};
  float* ssm_a{nullptr};
  float* ssm_dt{nullptr};
  float* ssm_norm{nullptr};
  // Feed-forward.
  DevMat ffn_up, ffn_down;
  DevMat gate_inp, latent_down, latent_up, up_shexp, down_shexp;
  float* probs_bias{nullptr};
  float* routed_norm{nullptr};
  DevExperts up_exps, down_exps;
};

struct Engine::Session::State {
  std::vector<float*> history;  // per layer: [taps - 1][channels]
  std::vector<float*> delta;    // per layer: [h][v][d]
  std::vector<float*> keys;     // per layer: [context][key width]
  std::vector<float*> values;
  std::vector<float*> index;    // per layer: [context][indexer key width]
  std::vector<void*> owned;
  std::size_t position{0};
  ~State() {
    for (void* p : owned)
      (void)hipFree(p);
  }
};

Engine::Session::Session(std::unique_ptr<State> s) : state(std::move(s)) {}
Engine::Session::~Session() = default;

// Stage timing, enabled by NANO_PROFILE=1: each mark synchronizes the device
// and charges the time since the previous mark to one stage.
enum Stage : int {
  kStStream, kStGdnProj, kStGdnConv, kStGdnAB, kStGdnStep, kStGdnGate, kStGdnOut,
  kStAttnProj, kStIndexQ, kStIndexScore, kStIndexer, kStAttnScore, kStAttnSoft, kStAttnMix, kStDense, kStRoute,
  kStLatentDown, kStLatentUp, kStExpGroup, kStExpUp, kStExpQuant, kStExpDown,
  kStExpCombine, kStShared, kStLogits, kStHost, kStCount
};
const char* const kStageNames[kStCount] = {
    "stream read/write", "gdn projections", "gdn conv+norm", "gdn alpha/beta",
    "gdn recurrence", "gdn gate+norm", "gdn output", "attention projections",
    "indexer query", "indexer scores", "indexer select", "attention scores", "attention softmax", "attention mix", "dense ffn",
    "moe router", "moe latent down", "moe latent up", "moe group slots",
    "moe experts up", "moe quantize", "moe experts down (float: both)", "moe combine",
    "moe shared expert", "logits", "host copies"};

struct Profile {
  bool on{std::getenv("NANO_PROFILE") != nullptr};
  double seconds[2][kStCount]{};
  std::size_t tokens[2]{};
  std::chrono::steady_clock::time_point last;
  int mode{0};
  void Begin(int n_tokens) {
    if (!on) return;
    mode = n_tokens > 1 ? 1 : 0;
    tokens[mode] += static_cast<std::size_t>(n_tokens);
    (void)hipDeviceSynchronize();
    last = std::chrono::steady_clock::now();
  }
  void Mark(Stage stage) {
    if (!on) return;
    (void)hipDeviceSynchronize();
    const auto now = std::chrono::steady_clock::now();
    seconds[mode][stage] += std::chrono::duration<double>(now - last).count();
    last = now;
  }
  void Print() const {
    if (!on) return;
    for (int m = 0; m < 2; ++m) {
      if (tokens[m] == 0) continue;
      double total = 0.0;
      for (double s : seconds[m]) total += s;
      std::fprintf(stderr, "[nano profile] %s: %zu tokens, %.3f ms/token (%.1f tok/s with sync)\n",
                   m == 0 ? "decode" : "prefill", tokens[m],
                   1e3 * total / static_cast<double>(tokens[m]),
                   static_cast<double>(tokens[m]) / total);
      for (int i = 0; i < kStCount; ++i)
        std::fprintf(stderr, "[nano profile]   %-22s %8.3f ms/token %5.1f%%\n",
                     kStageNames[i], 1e3 * seconds[m][i] / static_cast<double>(tokens[m]),
                     100.0 * seconds[m][i] / total);
    }
  }
};

struct Engine::Impl {
  mutable Profile prof;
  NanoConfig config;
  EngineOptions options;
  std::vector<void*> owned;
  std::size_t weight_bytes{0};

  DevMat embedding;
  DevMat output;
  float* head_read{nullptr};
  float* output_norm{nullptr};
  std::vector<LayerWeights> layers;

  // Dimensions.
  int width{0};
  int streams{0};
  int groups{0}, key{0}, value{0}, updates{0}, taps{0}, channels{0};
  int heads{0}, head_width{0};
  int window{0};  // keys a token attends to at most: the indexer's top-k
  int idx_heads{0}, idx_dim{0};
  int experts{0}, used{0}, latent{0}, expert_hidden{0};

  // Scratch for one chunk.
  mutable std::mutex mutex;
  std::uint32_t* tokens{nullptr};
  float* stream{nullptr};
  float* cur{nullptr};
  // Sums of squares per block of the stream reads: [token][read][block].
  float* stream_part{nullptr};
  float* routed{nullptr};
  float* update{nullptr};
  float* update2{nullptr};
  float* wide_a{nullptr};  // [chunk][max(channels, dense hidden)]
  float* wide_b{nullptr};
  float* history_next{nullptr};
  float* beta{nullptr};  // [chunk][beta, alpha]
  float* delta_out{nullptr};
  float* attn_q{nullptr};
  float* attn_out{nullptr};
  float* scores{nullptr};
  float* attn_tot{nullptr};
  float* attn_part{nullptr};   // [tile][head][column], one token
  float* idx_tmp{nullptr};     // [chunk][indexer q width]
  float* idx_qt{nullptr};      // [indexer q width][chunk]
  float* idx_w{nullptr};       // [chunk][indexer heads]
  float* idx_scores{nullptr};  // [chunk][context]
  int* idx_sel{nullptr};       // [chunk][window]
  float* route_logits{nullptr};
  int* route_ids{nullptr};
  float* route_weights{nullptr};  // the chosen experts' probabilities
  float* latent_in{nullptr};
  float* latent_out{nullptr};
  float* expert_h{nullptr};
  float* expert_part{nullptr};
  // Batched path.
  static constexpr int kBatchPad = 16;
  bool batched{false};
  bool multi_gemv{std::getenv("NANO_NO_MULTI_GEMV") == nullptr};
  // NANO_NO_Q4K_DOT=1: Q4_K rows through Gufo's row dot (same sums).
  bool q4k_dot{std::getenv("NANO_NO_Q4K_DOT") == nullptr};
  int bpad{0};
  // The stream the forward pass launches on; null is the default stream.
  hipStream_t queue{nullptr};
  void* q8buf{nullptr};
  float* kv_tmp{nullptr};
  std::int8_t* eq8{nullptr};  // expert activations, 8-bit
  float* eqd{nullptr};        // their block scales
  std::int8_t* hq8{nullptr};  // expert hidden activations, 8-bit
  float* hqd{nullptr};
  int* item_expert{nullptr};
  int* item_slots{nullptr};
  int* item_tiles{nullptr};
  mutable std::vector<int> host_ids, host_order, host_count, host_cursor,
      host_item_expert, host_item_tiles, host_item_slots;
  int* slot_identity{nullptr};
  float* logits{nullptr};
  std::size_t logits_rows{0};

  ~Impl() {
    prof.Print();
    for (void* p : owned)
      (void)hipFree(p);
  }

  template <typename T>
  T* Alloc(std::size_t count, bool weight = false) {
    void* p = nullptr;
    NANO_HIP(hipMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(T)));
    owned.push_back(p);
    if (weight) {
      weight_bytes += count * sizeof(T);
    } else {
      // Scratch starts finite: the batched path reads rows it never wrote.
      NANO_HIP(hipMemset(p, 0, std::max<std::size_t>(count, 1) * sizeof(T)));
    }
    return static_cast<T*>(p);
  }

  template <typename T>
  T* Upload(const std::vector<T>& host) {
    T* p = Alloc<T>(host.size(), true);
    NANO_HIP(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                       hipMemcpyHostToDevice));
    return p;
  }

  const TensorEntry& Need(const ModelLayout& layout, const std::string& name) {
    const TensorEntry* entry = layout.Find(name);
    if (entry == nullptr)
      throw std::runtime_error("tensor " + name + " is missing");
    return *entry;
  }

  // A small float tensor (vectors, the 3x3 mixes, the conv kernel).
  float* UploadFloats(const ModelLayout& layout, const std::string& name) {
    const TensorEntry& t = Need(layout, name);
    std::vector<float> host(t.elements);
    const auto* raw = static_cast<const std::uint8_t*>(t.data);
    if (t.type == kTypeF32) {
      std::memcpy(host.data(), raw, t.elements * sizeof(float));
    } else if (t.type == kTypeF16) {
      for (std::size_t i = 0; i < t.elements; ++i)
        host[i] = HalfToFloat(Load16(raw + 2 * i));
    } else if (t.type == kTypeBF16) {
      for (std::size_t i = 0; i < t.elements; ++i)
        host[i] = Bf16ToFloat(Load16(raw + 2 * i));
    } else {
      throw std::runtime_error("tensor " + name + ": expected float storage");
    }
    return Upload(host);
  }

  // A small matrix as floats whatever its storage, so both paths multiply by
  // it the same way.
  DevMat UploadSmallMat(const ModelLayout& layout, const std::string& name) {
    const TensorEntry& t = Need(layout, name);
    if (t.shape.size() != 2)
      throw std::runtime_error("tensor " + name + ": expected a matrix");
    DevMat m;
    m.fmt = kF32;
    m.cols = static_cast<int>(t.shape[0]);
    m.rows = static_cast<int>(t.shape[1]);
    std::vector<float> host(t.elements);
    const auto* raw = static_cast<const std::uint8_t*>(t.data);
    if (t.type == kTypeF32) {
      std::memcpy(host.data(), raw, t.elements * sizeof(float));
    } else if (t.type == kTypeF16 || t.type == kTypeBF16) {
      for (std::size_t i = 0; i < t.elements; ++i)
        host[i] = t.type == kTypeF16 ? HalfToFloat(Load16(raw + 2 * i))
                                     : Bf16ToFloat(Load16(raw + 2 * i));
    } else if (t.type == kTypeQ8_0 && t.elements % 32 == 0) {
      for (std::size_t b = 0; b < t.elements / 32; ++b) {
        const std::uint8_t* block = raw + b * 34;
        const float d = HalfToFloat(Load16(block));
        for (int i = 0; i < 32; ++i)
          host[b * 32 + i] = d * static_cast<float>(static_cast<std::int8_t>(block[2 + i]));
      }
    } else {
      throw std::runtime_error("tensor " + name + ": storage type " +
                               std::string(GgmlTypeName(t.type)) +
                               " is not supported for a small matrix");
    }
    m.q = Upload(host);
    return m;
  }

  DevMat UploadMat(const ModelLayout& layout, const std::string& name) {
    const TensorEntry& t = Need(layout, name);
    if (t.shape.empty() || t.shape.size() > 2)
      throw std::runtime_error("tensor " + name + " is not a matrix");
    DevMat m;
    m.cols = static_cast<int>(t.shape[0]);
    m.rows = t.shape.size() > 1 ? static_cast<int>(t.shape[1]) : 1;
    const std::size_t n = t.elements;
    const auto* raw = static_cast<const std::uint8_t*>(t.data);
    switch (t.type) {
      case kTypeF32: {
        // A matrix converted from BF16 keeps 16 significant bits; storing
        // those halves the bytes read per token and changes no value.
        bool narrow = n >= 65536;
        for (std::size_t i = 0; narrow && i < n; ++i) {
          std::uint32_t bits;
          std::memcpy(&bits, raw + 4 * i, 4);
          narrow = (bits & 0xFFFFU) == 0;
        }
        if (narrow) {
          m.fmt = kBF16;
          std::vector<std::uint16_t> host(n);
          for (std::size_t i = 0; i < n; ++i)
            host[i] = Load16(raw + 4 * i + 2);
          m.q = Upload(host);
          break;
        }
        m.fmt = kF32;
        float* p = Alloc<float>(n, true);
        NANO_HIP(hipMemcpy(p, raw, n * sizeof(float), hipMemcpyHostToDevice));
        m.q = p;
        break;
      }
      case kTypeF16:
      case kTypeBF16: {
        m.fmt = kF16;
        std::vector<_Float16> host(n);
        if (t.type == kTypeF16) {
          std::memcpy(host.data(), raw, n * 2);
        } else {
          ParallelFor((n + 65535) / 65536, [&](std::size_t chunk) {
            const std::size_t end = std::min(n, (chunk + 1) * 65536);
            for (std::size_t i = chunk * 65536; i < end; ++i)
              host[i] = static_cast<_Float16>(Bf16ToFloat(Load16(raw + 2 * i)));
          });
        }
        m.q = Upload(host);
        break;
      }
      case kTypeQ8_0:
      case kTypeQ4_K:
      case kTypeQ6_K: {
        if (m.cols % (t.type == kTypeQ8_0 ? 32 : 256) != 0)
          throw std::runtime_error("tensor " + name + ": row not block aligned");
        m.fmt = kNative;
        m.gtype = t.type;
        auto* p = Alloc<std::uint8_t>(t.size_bytes, true);
        NANO_HIP(hipMemcpy(p, raw, t.size_bytes, hipMemcpyHostToDevice));
        m.q = p;
        break;
      }
      default:
        throw std::runtime_error("tensor " + name + ": storage type " +
                                 std::string(GgmlTypeName(t.type)) +
                                 " is not supported by the engine");
    }
    return m;
  }

  // Several quantized matrices over the same input, stacked row-wise into one.
  DevMat UploadStacked(const ModelLayout& layout,
                       const std::vector<std::string>& names) {
    DevMat m;
    std::size_t bytes = 0;
    for (const std::string& name : names) {
      const TensorEntry& t = Need(layout, name);
      const bool quant =
          t.type == kTypeQ8_0 || t.type == kTypeQ4_K || t.type == kTypeQ6_K;
      const int cols = static_cast<int>(t.shape[0]);
      if (!quant || t.shape.size() != 2 || (m.rows != 0 && (t.type != m.gtype || cols != m.cols)) ||
          cols % (t.type == kTypeQ8_0 ? 32 : 256) != 0) {
        throw std::runtime_error("tensor " + name +
                                 ": cannot be stacked with its siblings");
      }
      m.fmt = kNative;
      m.gtype = t.type;
      m.cols = cols;
      m.rows += static_cast<int>(t.shape[1]);
      bytes += t.size_bytes;
    }
    auto* p = Alloc<std::uint8_t>(bytes, true);
    std::size_t at = 0;
    for (const std::string& name : names) {
      const TensorEntry& t = Need(layout, name);
      NANO_HIP(hipMemcpy(p + at, t.data, t.size_bytes, hipMemcpyHostToDevice));
      at += t.size_bytes;
    }
    m.q = p;
    return m;
  }

  DevExperts UploadExperts(const ModelLayout& layout, const std::string& name) {
    const TensorEntry& t = Need(layout, name);
    if (t.type != kGgmlTypeMxfp4 || t.shape.size() != 3)
      throw std::runtime_error("tensor " + name + ": expected stacked MXFP4 experts");
    DevExperts e;
    e.cols = static_cast<int>(t.shape[0]);
    e.rows = static_cast<int>(t.shape[1]);
    e.count = static_cast<int>(t.shape[2]);
    if (e.cols % 32 != 0)
      throw std::runtime_error("tensor " + name + ": row not block aligned");
    const std::size_t blocks = t.elements / 32;
    const std::size_t per_row = static_cast<std::size_t>(e.cols) / 32;
    const std::size_t n_rows = blocks / per_row;
    // Rows a multiple of 1 KiB long would all fall into the same cache sets
    // when a wave reads 32 of them side by side, so they are spaced out.
    e.stride = e.cols / 2 + ((e.cols / 2) % 1024 == 0 ? kExpertRowPad : 0);
    std::vector<std::uint8_t> nib(n_rows * static_cast<std::size_t>(e.stride));
    std::vector<std::uint8_t> ex(blocks);
    const auto* raw = static_cast<const std::uint8_t*>(t.data);
    const std::size_t rows_per_expert = static_cast<std::size_t>(e.rows);
    ParallelFor(static_cast<std::size_t>(e.count), [&](std::size_t expert) {
      for (std::size_t r = expert * rows_per_expert; r < (expert + 1) * rows_per_expert; ++r) {
        for (std::size_t k = 0; k < per_row; ++k) {
          const std::size_t b = r * per_row + k;
          const std::uint8_t* block = raw + b * kMxfp4BlockBytes;
          ex[b] = block[0];
          std::memcpy(nib.data() + r * e.stride + k * 16, block + 1, 16);
        }
      }
    });
    e.nib = Upload(nib);
    e.ex = Upload(ex);
    return e;
  }

  void Load(const ModelLayout& layout) {
    const NanoConfig& c = config;
    width = static_cast<int>(c.embedding_length);
    streams = static_cast<int>(c.stream_count);
    groups = static_cast<int>(c.ssm_group_count);
    key = static_cast<int>(c.ssm_state_size);
    value = static_cast<int>(c.ssm_inner_size / c.ssm_group_count);
    updates = static_cast<int>(c.ssm_update_count);
    taps = static_cast<int>(c.ssm_conv_kernel);
    channels = groups * (key + updates * (key + value));
    heads = static_cast<int>(c.head_count);
    head_width = static_cast<int>(c.key_length);
    experts = static_cast<int>(c.expert_count);
    used = static_cast<int>(c.expert_used_count);
    latent = static_cast<int>(c.moe_latent_size);

    if (options.max_context == 0 || options.max_context > c.context_length)
      throw std::runtime_error("max_context must be 1.." + std::to_string(c.context_length));
    window = static_cast<int>(options.indexer_top_k != 0 ? options.indexer_top_k
                                                         : c.indexer_top_k);
    window = std::min(window, static_cast<int>(options.max_context));
    idx_heads = static_cast<int>(c.indexer_head_count);
    idx_dim = static_cast<int>(c.indexer_key_length);
    if (idx_dim > kWideBlock || idx_dim % 32 != 0 || idx_heads > 16)
      throw std::runtime_error("indexer dimensions are outside the engine's kernels");
    if (streams > 8 || key != 128 || value != 64 || head_width != kWideBlock ||
        c.value_length != c.key_length || heads > 16 || experts > 1024 ||
        experts % kRouteBlock != 0 || used > 32 ||
        c.router_bias_space != "score" || c.expert_gating_func != 2 ||
        latent % 32 != 0 || width % kWideBlock != 0) {
      throw std::runtime_error("model dimensions are outside the engine's kernels");
    }

    const auto begin = std::chrono::steady_clock::now();
    embedding = UploadMat(layout, "token_embd.weight");
    if (embedding.fmt == kNative && embedding.gtype != kTypeQ8_0)
      throw std::runtime_error("token_embd.weight: only float and Q8_0 are supported");
    output = UploadMat(layout, "output.weight");
    head_read = UploadFloats(layout, "hc_head_read.weight");
    output_norm = UploadFloats(layout, "output_norm.weight");

    layers.resize(c.trunk_layers);
    for (std::uint32_t il = 0; il < c.trunk_layers; ++il) {
      const LayerSpec& spec = c.layers[il];
      LayerWeights& l = layers[il];
      const std::string p = "blk." + std::to_string(il) + ".";
      l.attn_read = UploadFloats(layout, p + "hc_attn_read.weight");
      l.attn_write = UploadFloats(layout, p + "hc_attn_write.weight");
      l.attn_mix = UploadFloats(layout, p + "hc_attn_mix.weight");
      l.attn_norm = UploadFloats(layout, p + "attn_norm.weight");
      l.wo = UploadMat(layout, p + "attn_output.weight");
      if (spec.mixer != MixerKind::kDeltaNet) {
        l.wq = UploadMat(layout, p + "attn_q.weight");
        l.wk = UploadMat(layout, p + "attn_k.weight");
        l.wv = UploadMat(layout, p + "attn_v.weight");
        l.idx_k = UploadMat(layout, p + "indexer.attn_k.weight");
        l.idx_q = UploadMat(layout, p + "indexer.attn_q_b.weight");
        l.idx_proj = UploadSmallMat(layout, p + "indexer.proj.weight");
        l.idx_qn_w = UploadFloats(layout, p + "indexer.q_norm.weight");
        l.idx_qn_b = UploadFloats(layout, p + "indexer.q_norm.bias");
        l.idx_kn_w = UploadFloats(layout, p + "indexer.k_norm.weight");
        l.idx_kn_b = UploadFloats(layout, p + "indexer.k_norm.bias");
        if (l.idx_k.rows != idx_dim || l.idx_q.rows != idx_dim * idx_heads ||
            l.idx_proj.rows != idx_heads) {
          throw std::runtime_error("layer " + std::to_string(il) +
                                   ": indexer projections have the wrong size");
        }
      } else {
        l.qkv = UploadStacked(layout, {p + "attn_q.weight", p + "attn_k.weight",
                                       p + "attn_v.weight", p + "attn_gate.weight"});
        l.ab = UploadStacked(layout, {p + "ssm_beta.weight", p + "ssm_alpha.weight"});
        if (l.qkv.rows != channels + groups * value ||
            l.ab.rows != (updates + 1) * groups) {
          throw std::runtime_error("layer " + std::to_string(il) +
                                   ": delta-net projections have the wrong size");
        }
        l.conv = UploadFloats(layout, p + "ssm_conv1d.weight");
        l.ssm_a = UploadFloats(layout, p + "ssm_a.weight");
        l.ssm_dt = UploadFloats(layout, p + "ssm_dt.bias");
        l.ssm_norm = UploadFloats(layout, p + "ssm_norm.weight");
      }
      if (spec.ffn != FfnKind::kNone) {
        l.ffn_read = UploadFloats(layout, p + "hc_ffn_read.weight");
        l.ffn_write = UploadFloats(layout, p + "hc_ffn_write.weight");
        l.ffn_mix = UploadFloats(layout, p + "hc_ffn_mix.weight");
        l.ffn_norm = UploadFloats(layout, p + "ffn_norm.weight");
      }
      if (spec.ffn == FfnKind::kDense) {
        l.ffn_up = UploadMat(layout, p + "ffn_up.weight");
        l.ffn_down = UploadMat(layout, p + "ffn_down.weight");
      } else if (spec.ffn == FfnKind::kMoe) {
        l.moe_read = UploadFloats(layout, p + "hc_moe_read.weight");
        l.pre_exp_norm = UploadFloats(layout, p + "ffn_pre_exp_norm.weight");
        l.gate_inp = UploadMat(layout, p + "ffn_gate_inp.weight");
        l.probs_bias = UploadFloats(layout, p + "exp_probs_b.bias");
        l.latent_down = UploadMat(layout, p + "ffn_latent_down.weight");
        l.latent_up = UploadMat(layout, p + "ffn_latent_up.weight");
        l.routed_norm = UploadFloats(layout, p + "ffn_routed_norm.weight");
        l.up_shexp = UploadMat(layout, p + "ffn_up_shexp.weight");
        l.down_shexp = UploadMat(layout, p + "ffn_down_shexp.weight");
        l.up_exps = UploadExperts(layout, p + "ffn_up_exps.weight");
        l.down_exps = UploadExperts(layout, p + "ffn_down_exps.weight");
        expert_hidden = std::max(expert_hidden, l.up_exps.rows);
        if (l.up_exps.cols != latent || l.down_exps.rows != latent ||
            l.down_exps.cols != l.up_exps.rows || l.up_exps.count != experts ||
            l.up_exps.cols / 32 > 32 || l.down_exps.cols / 32 > 128 ||
            l.up_exps.rows % 256 != 0 || l.down_exps.rows % 256 != 0 ||
            l.up_exps.cols % 256 != 0 || l.down_exps.cols % 256 != 0) {
          throw std::runtime_error("layer " + std::to_string(il) +
                                   ": expert shape is outside the kernels");
        }
      }
      if (options.verbose && (il % 8 == 7 || il + 1 == c.trunk_layers)) {
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
        std::fprintf(stderr, "[nano] uploaded %u/%u layers, %.1f GiB, %.0f s\n",
                     il + 1, c.trunk_layers,
                     static_cast<double>(weight_bytes) / (1024.0 * 1024.0 * 1024.0), s);
      }
    }

    // Scratch.
    // Rows for a whole padded batch, so the batched GEMM may write its padding.
    const std::size_t chunk =
        (options.chunk_tokens + kBatchPad - 1) / kBatchPad * kBatchPad;
    std::size_t wide = static_cast<std::size_t>(channels) + groups * value;
    for (const LayerSpec& spec : c.layers)
      wide = std::max<std::size_t>(wide, spec.ffn_length);
    wide = std::max<std::size_t>(wide, static_cast<std::size_t>(heads) * head_width);
    tokens = Alloc<std::uint32_t>(chunk);
    stream = Alloc<float>(chunk * streams * width);
    cur = Alloc<float>(chunk * width);
    stream_part = Alloc<float>(chunk * 2 * static_cast<std::size_t>(width / kWideBlock));
    routed = Alloc<float>(chunk * width);
    update = Alloc<float>(chunk * width);
    update2 = Alloc<float>(chunk * width);
    wide_a = Alloc<float>(chunk * wide);
    wide_b = Alloc<float>(chunk * wide);
    history_next = Alloc<float>(static_cast<std::size_t>(taps - 1) * channels);
    beta = Alloc<float>(chunk * (updates + 1) * groups);
    delta_out = Alloc<float>(chunk * groups * value);
    attn_q = Alloc<float>(chunk * heads * head_width);
    attn_out = Alloc<float>(chunk * heads * head_width);
    scores = Alloc<float>(chunk * heads * window);
    attn_tot = Alloc<float>(chunk * heads);
    attn_part = Alloc<float>(static_cast<std::size_t>(window + 31) / 32 * heads * kWideBlock);
    idx_tmp = Alloc<float>(chunk * std::max(idx_dim * idx_heads, 1));
    if (options.max_context > static_cast<std::uint32_t>(window)) {
      idx_qt = Alloc<float>(chunk * idx_dim * idx_heads);
      idx_w = Alloc<float>(chunk * idx_heads);
      idx_scores = Alloc<float>(chunk * options.max_context);
      idx_sel = Alloc<int>(chunk * window);
    }
    route_logits = Alloc<float>(chunk * experts);
    route_ids = Alloc<int>(chunk * used);
    route_weights = Alloc<float>(chunk * used);
    latent_in = Alloc<float>(chunk * latent);
    latent_out = Alloc<float>(chunk * latent);
    expert_h = Alloc<float>(chunk * used * std::max(expert_hidden, 1));
    expert_part = Alloc<float>(chunk * used * latent);
    q8buf = Alloc<std::uint8_t>(
        ::gufo::hip::QuantizedActivationBytes(chunk, wide) + 4096);
    kv_tmp = Alloc<float>(2 * chunk * head_width);
    {
      const std::size_t per_slot = static_cast<std::size_t>(std::max(expert_hidden, latent));
      eq8 = Alloc<std::int8_t>(chunk * static_cast<std::size_t>(latent));
      eqd = Alloc<float>(chunk * static_cast<std::size_t>(latent) / 32);
      hq8 = Alloc<std::int8_t>(chunk * used * per_slot);
      hqd = Alloc<float>(chunk * used * per_slot / 32);
    }
    item_expert = Alloc<int>(chunk * used + experts);
    item_tiles = Alloc<int>(chunk * used + experts);
    item_slots = Alloc<int>(chunk * used + static_cast<std::size_t>(experts) * kExpertTiles * 16);
    {
      std::vector<int> ids(chunk * used);
      for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<int>(i);
      slot_identity = Alloc<int>(ids.size());
      NANO_HIP(hipMemcpy(slot_identity, ids.data(), ids.size() * sizeof(int),
                         hipMemcpyHostToDevice));
    }
    logits = Alloc<float>(c.vocab_size);
    logits_rows = 1;
  }

  // ---- Launch helpers ----
  void Gemm(const DevMat& m, const float* x, int xstride, float* y, int ystride,
            int n_tokens) const {
    if (m.fmt == kNative && n_tokens == 1 && multi_gemv && q4k_dot &&
        m.gtype == static_cast<int>(::gufo::core::GgmlType::kQ4_K) &&
        m.cols <= kGemvMaxSubs * 16) {
      MultiGemv({{&m, x, y}});
      return;
    }
    if (m.fmt == kNative) {
      for (int t = 0; t < n_tokens; ++t) {
        ::gufo::hip::LaunchQ8KBlockGEMV(
            m.q, static_cast<::gufo::core::GgmlType>(m.gtype),
            x + static_cast<std::size_t>(t) * xstride,
            y + static_cast<std::size_t>(t) * ystride,
            static_cast<std::size_t>(m.rows), static_cast<std::size_t>(m.cols),
            queue);
      }
      return;
    }
    const dim3 block(256);
    const unsigned row_blocks = Blocks(static_cast<std::size_t>(m.rows), 8);
    // Tokens per wave: the weights of a row are read once per group. Every
    // (row, token) sum runs in the same order whatever the group size.
    const int group = n_tokens == 1 ? 1 : (n_tokens < 16 ? 4 : 16);
    const dim3 grid(row_blocks,
                    Blocks(static_cast<std::size_t>(n_tokens), static_cast<unsigned>(group)));
#define NANO_GEMM(FMT, NT)                                                   \
  GemmKernel<FMT, NT><<<grid, block, 0, queue>>>(m.q, m.rows, m.cols, x, xstride, y, \
                                       ystride, n_tokens)
#define NANO_GEMM_FMT(FMT)   \
  if (group == 1) {          \
    NANO_GEMM(FMT, 1);       \
  } else if (group == 4) {   \
    NANO_GEMM(FMT, 4);       \
  } else {                   \
    NANO_GEMM(FMT, 16);      \
  }
    if (m.fmt == kF32) {
      NANO_GEMM_FMT(kF32)
    } else if (m.fmt == kBF16) {
      NANO_GEMM_FMT(kBF16)
    } else {
      NANO_GEMM_FMT(kF16)
    }
#undef NANO_GEMM_FMT
#undef NANO_GEMM
  }

  struct GemvArg {
    const DevMat* m;
    const float* x;
    float* y;
  };
  // One launch for several products of one token (see MultiGemvKernel).
  void MultiGemv(std::initializer_list<GemvArg> args) const {
    GemvJobs jobs{};
    unsigned blocks = 0;
    for (const GemvArg& arg : args) {
      GemvJob& job = jobs.job[jobs.count++];
      job.a = arg.m->q;
      job.x = arg.x;
      job.y = arg.y;
      job.rows = arg.m->rows;
      job.cols = arg.m->cols;
      job.gtype = arg.m->gtype;
      if (arg.m->fmt == kNative) {
        const auto type = static_cast<::gufo::core::GgmlType>(arg.m->gtype);
        job.kind = type == ::gufo::core::GgmlType::kQ8_0
                       ? kJobQ8
                       : (type == ::gufo::core::GgmlType::kQ4_K && q4k_dot &&
                          arg.m->cols <= kGemvMaxSubs * 16
                              ? kJobQ4K : kJobKQuant);
      } else {
        job.kind = arg.m->fmt == kF32 ? kJobF32 : (arg.m->fmt == kBF16 ? kJobBF16 : kJobF16);
      }
      job.blocks = static_cast<int>(Blocks(static_cast<std::size_t>(arg.m->rows), kGemvWaves));
      blocks += static_cast<unsigned>(job.blocks);
    }
    MultiGemvKernel<<<dim3(blocks), dim3(kGemvWaves * 32), 0, queue>>>(jobs);
  }

  // Applies the write of `upd` (+ `upd2`) through (mix, w), when upd is not
  // null, and then the reads layer `next` starts with: its mixer input and,
  // before a routed feed-forward, the router input. Past the last layer the
  // read is the output head's.
  void StreamStep(const float* mix, const float* w, const float* upd,
                  const float* upd2, std::size_t next, int n_tokens) const {
    const float* rw0 = head_read;
    const float* rn0 = output_norm;
    const float* rw1 = nullptr;
    const float* rn1 = nullptr;
    float* ro1 = nullptr;
    if (next < layers.size()) {
      const LayerWeights& l = layers[next];
      rw0 = l.attn_read;
      rn0 = l.attn_norm;
      if (config.layers[next].ffn == FfnKind::kMoe) {
        rw1 = l.moe_read;
        rn1 = l.pre_exp_norm;
        ro1 = routed;
      }
    }
    const dim3 grid(static_cast<unsigned>(width / kWideBlock),
                    static_cast<unsigned>(n_tokens));
    hipLaunchKernelGGL(StreamStepKernel, grid, dim3(kWideBlock), 0, queue, stream,
                       mix, w, upd, upd2, rw0, cur, rw1, ro1, stream_part, width,
                       streams);
    hipLaunchKernelGGL(StreamNormKernel, grid, dim3(kWideBlock), 0, queue,
                       stream_part, rn0, cur, rn1, ro1, config.rms_norm_epsilon,
                       width);
  }

  // The write of the mixer's update and the read of the feed-forward input.
  void StreamMid(const LayerWeights& l, int n_tokens) const {
    const dim3 grid(static_cast<unsigned>(width / kWideBlock),
                    static_cast<unsigned>(n_tokens));
    hipLaunchKernelGGL(StreamStepKernel, grid, dim3(kWideBlock), 0, queue, stream,
                       l.attn_mix, l.attn_write, update, nullptr, l.ffn_read, cur,
                       nullptr, nullptr, stream_part, width, streams);
    hipLaunchKernelGGL(StreamNormKernel, grid, dim3(kWideBlock), 0, queue,
                       stream_part, l.ffn_norm, cur, nullptr, nullptr,
                       config.rms_norm_epsilon, width);
  }

  void ReluSquare(float* x, std::size_t n) const {
    hipLaunchKernelGGL(ReluSqrKernel, dim3(Blocks(n, 256)), dim3(256), 0, queue,
                       x, n);
  }

  // The batched path: activations quantized to 8 bits per 32-value block, then
  // Gufo's WMMA GEMM over the padded batch. `x` is [bpad][cols], `y` is
  // [bpad][rows]; rows past n_tokens hold stale but finite values.
  void Quantize(const float* x, int cols) const {
    ::gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(
        x, q8buf, static_cast<std::size_t>(bpad), static_cast<std::size_t>(cols),
        queue);
  }

  // y[t] = m . x[t] with x [.][cols] and y [.][rows]. On the batched path
  // `fresh` says x is not the input quantized last.
  void Mul(const DevMat& m, const float* x, float* y, int n_tokens,
           bool fresh) const {
    if (!batched || m.fmt != kNative) {
      Gemm(m, x, m.cols, y, m.rows, n_tokens);
      return;
    }
    if (fresh)
      Quantize(x, m.cols);
    ::gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
        static_cast<::gufo::core::GgmlType>(m.gtype), m.q, q8buf, y,
        static_cast<std::size_t>(bpad), static_cast<std::size_t>(m.rows),
        static_cast<std::size_t>(m.cols), queue);
  }

  void DeltaNet(const LayerWeights& l, Session::State& st, int il,
                int n_tokens) const {
    // q, k, v and the output gate side by side.
    const int stride = l.qkv.rows;
    const int gate_stride = l.ab.rows;
    const bool one = !batched && n_tokens == 1 && multi_gemv;
    if (one) {
      MultiGemv({{&l.qkv, cur, wide_a}, {&l.ab, cur, beta}});
    } else {
      Mul(l.qkv, cur, wide_a, n_tokens, true);
    }
    prof.Mark(kStGdnProj);
    const std::size_t n = static_cast<std::size_t>(n_tokens) * channels;
    const int vectors = groups * (1 + updates);
    // One token: the three steps in one launch, and the gate with the step.
    const bool fused = n_tokens == 1 && key == 128 && value == 64 &&
                       channels % 128 == 0 && taps <= 8;
    if (fused) {
      hipLaunchKernelGGL(DeltaFrontKernel,
                         dim3(static_cast<unsigned>(channels / 128)), dim3(128), 0,
                         queue, st.history[il], wide_a, l.conv, wide_b, channels,
                         taps, vectors, 1e-6F);
    } else {
      hipLaunchKernelGGL(ConvKernel, dim3(Blocks(n, 256)), dim3(256), 0, queue,
                         st.history[il], wide_a, stride, l.conv, wide_b, channels,
                         taps, n_tokens);
      const std::size_t hist = static_cast<std::size_t>(taps - 1) * channels;
      hipLaunchKernelGGL(ConvHistoryKernel, dim3(Blocks(hist, 256)), dim3(256), 0,
                         queue, st.history[il], wide_a, stride, history_next,
                         channels, taps, n_tokens);
      NANO_HIP(hipMemcpyAsync(st.history[il], history_next, hist * sizeof(float),
                              hipMemcpyDeviceToDevice, queue));
      hipLaunchKernelGGL(L2NormKernel,
                         dim3(static_cast<unsigned>(n_tokens * vectors)), dim3(128),
                         0, queue, wide_b, channels, vectors, key, 1e-6F);
    }
    prof.Mark(kStGdnConv);
    // `cur` is still the input quantized last on the batched path.
    if (!one)
      Mul(l.ab, cur, beta, n_tokens, false);
    prof.Mark(kStGdnAB);
    const dim3 step_grid(Blocks(static_cast<std::size_t>(groups) * value * 4, 256));
    if (fused) {
      DeltaStepKernel<true><<<step_grid, dim3(256), 0, queue>>>(
          wide_b, beta, beta + static_cast<std::size_t>(updates) * groups,
          gate_stride, l.ssm_dt, l.ssm_a, st.delta[il], delta_out, n_tokens,
          channels, groups, value, updates, wide_a + channels, l.ssm_norm,
          config.rms_norm_epsilon);
      prof.Mark(kStGdnStep);
    } else {
      DeltaStepKernel<false><<<step_grid, dim3(256), 0, queue>>>(
          wide_b, beta, beta + static_cast<std::size_t>(updates) * groups,
          gate_stride, l.ssm_dt, l.ssm_a, st.delta[il], delta_out, n_tokens,
          channels, groups, value, updates, nullptr, nullptr, 0.0F);
      prof.Mark(kStGdnStep);
      hipLaunchKernelGGL(DeltaGateKernel,
                         dim3(static_cast<unsigned>(n_tokens * groups)), dim3(64), 0,
                         queue, delta_out, wide_a + channels, stride, l.ssm_norm,
                         config.rms_norm_epsilon, groups, value);
    }
    prof.Mark(kStGdnGate);
    Mul(l.wo, delta_out, update, n_tokens, true);
    prof.Mark(kStGdnOut);
  }

  void Attention(const LayerWeights& l, Session::State& st, int il,
                 int n_tokens) const {
    const int past = static_cast<int>(st.position);
    float* keys = st.keys[il] + static_cast<std::size_t>(past) * head_width;
    float* values = st.values[il] + static_cast<std::size_t>(past) * head_width;
    const bool one = !batched && n_tokens == 1 && multi_gemv;
    if (one) {
      MultiGemv({{&l.wq, cur, attn_q}, {&l.wk, cur, keys}, {&l.wv, cur, values},
                 {&l.idx_k, cur, idx_tmp}});
    } else {
    Mul(l.wq, cur, attn_q, n_tokens, true);
    if (batched) {
      // The cache has no room for the padded rows.
      const std::size_t bytes =
          static_cast<std::size_t>(n_tokens) * head_width * sizeof(float);
      Mul(l.wk, cur, kv_tmp, n_tokens, false);
      NANO_HIP(hipMemcpyAsync(keys, kv_tmp, bytes, hipMemcpyDeviceToDevice, queue));
      Mul(l.wv, cur, kv_tmp + static_cast<std::size_t>(bpad) * head_width, n_tokens,
          false);
      NANO_HIP(hipMemcpyAsync(values,
                              kv_tmp + static_cast<std::size_t>(bpad) * head_width,
                              bytes, hipMemcpyDeviceToDevice, queue));
    } else {
      Mul(l.wk, cur, keys, n_tokens, false);
      Mul(l.wv, cur, values, n_tokens, false);
    }
    // Indexer keys of the new tokens: LayerNorm(indexer k . x). `cur` is still
    // the input quantized last on the batched path.
    Mul(l.idx_k, cur, idx_tmp, n_tokens, false);
    }
    hipLaunchKernelGGL(LayerNormKernel, dim3(static_cast<unsigned>(n_tokens)),
                       dim3(kWideBlock), 0, queue, idx_tmp, idx_dim,
                       st.index[il] + static_cast<std::size_t>(past) * idx_dim,
                       idx_dim, l.idx_kn_w, l.idx_kn_b, idx_dim,
                       config.layer_norm_epsilon);
    prof.Mark(kStAttnProj);
    // Tokens that see more than `window` keys attend to the indexer's choice.
    const int first_indexed = std::max(0, window - past);
    const int* sel = nullptr;
    if (first_indexed < n_tokens) {
      const int qw = idx_dim * idx_heads;
      Gemm(l.idx_proj, cur, width, idx_w, idx_heads, n_tokens);
      hipLaunchKernelGGL(LayerNormKernel, dim3(static_cast<unsigned>(n_tokens)),
                         dim3(kWideBlock), 0, queue, cur, width, wide_a, width,
                         l.idx_qn_w, l.idx_qn_b, width, config.layer_norm_epsilon);
      Mul(l.idx_q, wide_a, idx_tmp, n_tokens, true);
      prof.Mark(kStIndexQ);
      const int stride = static_cast<int>(options.max_context);
      const float idx_scale = 1.0F / std::sqrt(static_cast<float>(qw));
      if (batched) {
        const int q_stride = static_cast<int>(
            (options.chunk_tokens + kBatchPad - 1) / kBatchPad * kBatchPad);
        hipLaunchKernelGGL(TransposeKernel,
                           dim3(Blocks(static_cast<std::size_t>(n_tokens) * qw, 256)),
                           dim3(256), 0, queue, idx_tmp, qw, idx_qt, q_stride, qw,
                           n_tokens);
        hipLaunchKernelGGL(
            IndexScoreKernel,
            dim3(Blocks(static_cast<std::size_t>(past + n_tokens), 8),
                 Blocks(static_cast<std::size_t>(n_tokens - first_indexed), 32)),
            dim3(256), 0, queue, idx_qt, q_stride, st.index[il], idx_w,
            idx_scores, stride, past, n_tokens, first_indexed, idx_heads, idx_dim,
            idx_scale);
      } else {
        hipLaunchKernelGGL(
            IndexScoreWaveKernel,
            dim3(Blocks(static_cast<std::size_t>(past + n_tokens), 8),
                 static_cast<unsigned>(n_tokens - first_indexed)),
            dim3(256), 0, queue, idx_tmp, st.index[il], idx_w, idx_scores,
            stride, past, first_indexed, idx_heads, idx_dim, idx_scale);
      }
      prof.Mark(kStIndexScore);
      hipLaunchKernelGGL(IndexSelectKernel,
                         dim3(static_cast<unsigned>(n_tokens - first_indexed)),
                         dim3(kSelectBlock), 0, queue, idx_scores, stride, idx_sel,
                         past, first_indexed, window);
      sel = idx_sel;
      prof.Mark(kStIndexer);
    }
    const int stride = window;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_width));
    hipLaunchKernelGGL(AttnScoreKernel,
                       dim3(Blocks(static_cast<std::size_t>(
                                       std::min(past + n_tokens, window)), 8),
                            static_cast<unsigned>(n_tokens)),
                       dim3(256), 0, queue, attn_q, st.keys[il], scores, stride,
                       past, heads, scale, sel, window);
    prof.Mark(kStAttnScore);
    hipLaunchKernelGGL(AttnSoftmaxKernel,
                       dim3(static_cast<unsigned>(heads),
                            static_cast<unsigned>(n_tokens)),
                       dim3(kWideBlock), 0, queue, scores, stride, attn_tot, past,
                       heads, window);
    prof.Mark(kStAttnSoft);
    if (n_tokens == 1) {
      // One token: a block per tile of keys instead of one block for all.
      const int n = std::min(past + 1, window);
      const int tiles = (n + 31) / 32;
      hipLaunchKernelGGL(AttnMixTileKernel, dim3(static_cast<unsigned>(tiles)),
                         dim3(kWideBlock), 0, queue, scores, stride,
                         st.values[il], attn_part, n, heads,
                         past + 1 > window ? sel : nullptr);
      hipLaunchKernelGGL(AttnMixSumKernel, dim3(static_cast<unsigned>(heads)),
                         dim3(kWideBlock), 0, queue, attn_part, attn_tot,
                         attn_out, tiles, heads);
    } else {
      hipLaunchKernelGGL(AttnMixKernel, dim3(static_cast<unsigned>(n_tokens)),
                         dim3(kWideBlock), 0, queue, scores, stride, attn_tot,
                         st.values[il], attn_out, past, heads, sel, window);
    }
    prof.Mark(kStAttnMix);
    Mul(l.wo, attn_out, update, n_tokens, true);
    prof.Mark(kStAttnProj);
  }

  // Groups the chunk's slots by expert into items of up to kExpertTiles tiles
  // of 16 slots, so one read of an expert's weights serves many tokens; a
  // short tile repeats the item's first slot. Returns the item count.
  int GroupSlots(int n_tokens) const {
    constexpr int kCap = kExpertTiles * 16;
    const std::size_t slots = static_cast<std::size_t>(n_tokens) * used;
    host_ids.resize(slots);
    NANO_HIP(hipMemcpy(host_ids.data(), route_ids, slots * sizeof(int),
                       hipMemcpyDeviceToHost));
    host_order.resize(slots);
    host_count.assign(static_cast<std::size_t>(experts) + 1, 0);
    for (std::size_t i = 0; i < slots; ++i)
      ++host_count[static_cast<std::size_t>(host_ids[i]) + 1];
    for (int e = 0; e < experts; ++e)
      host_count[e + 1] += host_count[e];
    host_cursor.assign(host_count.begin(), host_count.end() - 1);
    for (std::size_t i = 0; i < slots; ++i) {
      host_order[static_cast<std::size_t>(host_cursor[host_ids[i]]++)] =
          static_cast<int>(i);
    }
    host_item_expert.clear();
    host_item_tiles.clear();
    host_item_slots.clear();
    for (int e = 0; e < experts; ++e) {
      for (int at = host_count[e]; at < host_count[e + 1]; at += kCap) {
        const int have = std::min(kCap, host_count[e + 1] - at);
        host_item_expert.push_back(e);
        host_item_tiles.push_back((have + 15) / 16);
        for (int n = 0; n < kCap; ++n) {
          const int index = n < have ? at + n : at;
          host_item_slots.push_back(host_order[static_cast<std::size_t>(index)]);
        }
      }
    }
    NANO_HIP(hipMemcpy(item_expert, host_item_expert.data(),
                       host_item_expert.size() * sizeof(int), hipMemcpyHostToDevice));
    NANO_HIP(hipMemcpy(item_tiles, host_item_tiles.data(),
                       host_item_tiles.size() * sizeof(int), hipMemcpyHostToDevice));
    NANO_HIP(hipMemcpy(item_slots, host_item_slots.data(),
                       host_item_slots.size() * sizeof(int), hipMemcpyHostToDevice));
    return static_cast<int>(host_item_expert.size());
  }

  void Moe(const LayerWeights& l, int n_tokens) const {
    const bool one = !batched && n_tokens == 1 && multi_gemv;
    if (one) {
      MultiGemv({{&l.gate_inp, routed, route_logits}, {&l.latent_down, routed, latent_in},
                 {&l.up_shexp, cur, wide_a}});
    } else {
      Gemm(l.gate_inp, routed, width, route_logits, experts, n_tokens);
    }
    hipLaunchKernelGGL(RouteKernel,
                       dim3(static_cast<unsigned>(experts / kRouteBlock),
                            static_cast<unsigned>(n_tokens)),
                       dim3(kRouteBlock), 0, queue, route_logits, l.probs_bias,
                       route_ids, route_weights, experts, used);
    prof.Mark(kStRoute);
    if (!one)
      Mul(l.latent_down, routed, latent_in, n_tokens, true);
    prof.Mark(kStLatentDown);
    const int hidden = l.up_exps.rows;
    if (batched) {
      const auto items = static_cast<unsigned>(GroupSlots(n_tokens));
      prof.Mark(kStExpGroup);
      const std::size_t slots = static_cast<std::size_t>(n_tokens) * used;
      const std::size_t in_blocks = static_cast<std::size_t>(n_tokens) * (latent / 32);
      hipLaunchKernelGGL(QuantRowsKernel, dim3(Blocks(in_blocks, 8)), dim3(256), 0,
                         queue, latent_in, eq8, eqd, in_blocks);
      ExpertWmmaKernel<true><<<dim3(Blocks(hidden, 256), items), dim3(256), 0, queue>>>(
          l.up_exps.nib, l.up_exps.ex, item_expert, item_tiles, item_slots, eq8,
          eqd, expert_h, used, hidden, latent, l.up_exps.stride, hq8, hqd);
      prof.Mark(kStExpUp);
      (void)slots;
      ExpertWmmaKernel<false><<<dim3(Blocks(latent, 256), items), dim3(256), 0, queue>>>(
          l.down_exps.nib, l.down_exps.ex, item_expert, item_tiles, item_slots, hq8,
          hqd, expert_part, used, latent, hidden, l.down_exps.stride, nullptr,
          nullptr);
      prof.Mark(kStExpDown);
    } else {
      const auto slots = static_cast<unsigned>(n_tokens * used);
      ExpertKernel<1, true><<<dim3(Blocks(hidden, 32), slots), dim3(256), 0, queue>>>(
          l.up_exps.nib, l.up_exps.ex, route_ids, slot_identity, latent_in,
          expert_h, used, hidden, latent, l.up_exps.stride);
      ExpertKernel<1, false><<<dim3(Blocks(latent, 8), slots), dim3(256), 0, queue>>>(
          l.down_exps.nib, l.down_exps.ex, route_ids, slot_identity, expert_h,
          expert_part, used, latent, hidden, l.down_exps.stride);
      prof.Mark(kStExpDown);
    }
    hipLaunchKernelGGL(ExpertCombineKernel, dim3(static_cast<unsigned>(n_tokens)),
                       dim3(kWideBlock), 0, queue, expert_part, route_weights,
                       l.routed_norm, config.rms_norm_epsilon, latent_out, used,
                       latent, config.expert_weights_scale,
                       config.expert_weights_norm ? 1 : 0);
    prof.Mark(kStExpCombine);
    // Shared full-width expert; the stream write adds `update2` to the routed
    // result.
    const int shared = l.up_shexp.rows;
    if (one) {
      ReluSquare(wide_a, static_cast<std::size_t>(shared));
      MultiGemv({{&l.latent_up, latent_out, update}, {&l.down_shexp, wide_a, update2}});
      prof.Mark(kStShared);
      return;
    }
    Mul(l.latent_up, latent_out, update, n_tokens, true);
    prof.Mark(kStLatentUp);
    Mul(l.up_shexp, cur, wide_a, n_tokens, true);
    ReluSquare(wide_a, static_cast<std::size_t>(n_tokens) * shared);
    Mul(l.down_shexp, wide_a, update2, n_tokens, true);
    prof.Mark(kStShared);
  }

  void Chunk(Session::State& st, const std::uint32_t* host_tokens, int n_tokens,
             std::size_t first_token, bool all_logits, float* host_logits,
             const LayerObserver* observer, std::vector<float>* observed,
             bool use_batched, std::span<const Engine::InputRows> inputs = {}) {
    batched = use_batched;
    bpad = (n_tokens + kBatchPad - 1) / kBatchPad * kBatchPad;
    prof.Begin(n_tokens);
    NANO_HIP(hipMemcpy(tokens, host_tokens, n_tokens * sizeof(std::uint32_t),
                       hipMemcpyHostToDevice));
    const std::size_t n = static_cast<std::size_t>(n_tokens) * width;
    const auto body = [&] {
    {
      const dim3 grid(Blocks(n, 256));
      const dim3 block(256);
      const DevMat& m = embedding;
      if (m.fmt == kF32) {
        hipLaunchKernelGGL(EmbedKernel<kF32>, grid, block, 0, queue, m.q, m.cols,
                           tokens, stream, streams, n_tokens);
      } else if (m.fmt == kF16) {
        hipLaunchKernelGGL(EmbedKernel<kF16>, grid, block, 0, queue, m.q, m.cols,
                           tokens, stream, streams, n_tokens);
      } else {
        hipLaunchKernelGGL(EmbedKernel<kNative>, grid, block, 0, queue, m.q,
                           m.cols, tokens, stream, streams, n_tokens);
      }
      // Image rows over their placeholder tokens; `first_token` is where this
      // chunk starts in the call's tokens.
      for (const Engine::InputRows& in : inputs) {
        const std::size_t begin = std::max(in.first, first_token);
        const std::size_t end =
            std::min(in.first + in.count, first_token + static_cast<std::size_t>(n_tokens));
        if (begin >= end)
          continue;
        const std::size_t count = end - begin;
        hipLaunchKernelGGL(InputRowsKernel, dim3(Blocks(count * width, 256)), block,
                           0, queue, in.rows + (begin - in.first) * width, stream,
                           static_cast<int>(width), streams,
                           static_cast<int>(begin - first_token),
                           static_cast<int>(count));
      }
    }
    StreamStep(nullptr, nullptr, nullptr, nullptr, 0, n_tokens);
    for (std::size_t il = 0; il < layers.size(); ++il) {
      const LayerSpec& spec = config.layers[il];
      const LayerWeights& l = layers[il];
      prof.Mark(kStStream);
      if (spec.mixer == MixerKind::kDeltaNet) {
        DeltaNet(l, st, static_cast<int>(il), n_tokens);
      } else {
        Attention(l, st, static_cast<int>(il), n_tokens);
      }
      // Each write also reads what comes next: the feed-forward input, or the
      // next layer's inputs.
      if (spec.ffn == FfnKind::kNone) {
        StreamStep(l.attn_mix, l.attn_write, update, nullptr, il + 1, n_tokens);
      } else {
        StreamMid(l, n_tokens);
        prof.Mark(kStStream);
        if (spec.ffn == FfnKind::kMoe) {
          Moe(l, n_tokens);
          StreamStep(l.ffn_mix, l.ffn_write, update, update2, il + 1, n_tokens);
        } else {
          const int hidden = l.ffn_up.rows;
          Mul(l.ffn_up, cur, wide_a, n_tokens, true);
          ReluSquare(wide_a, static_cast<std::size_t>(n_tokens) * hidden);
          Mul(l.ffn_down, wide_a, update, n_tokens, true);
          prof.Mark(kStDense);
          StreamStep(l.ffn_mix, l.ffn_write, update, nullptr, il + 1, n_tokens);
        }
      }
      prof.Mark(kStStream);
      if (observer != nullptr && *observer) {
        observed->resize(n * streams);
        NANO_HIP(hipMemcpy(observed->data(), stream,
                           observed->size() * sizeof(float),
                           hipMemcpyDeviceToHost));
        (*observer)(static_cast<int>(il), first_token,
                    static_cast<std::size_t>(n_tokens), *observed);
      }
    }
    };
    body();
    st.position += static_cast<std::size_t>(n_tokens);
    if (host_logits == nullptr) {
      NANO_HIP(hipDeviceSynchronize());
      return;
    }
    // `cur` holds the output head's read from the last stream step.
    const std::size_t vocab = config.vocab_size;
    if (all_logits) {
      if (logits_rows < static_cast<std::size_t>(n_tokens)) {
        logits = Alloc<float>(options.chunk_tokens * vocab);
        logits_rows = options.chunk_tokens;
      }
      Gemm(output, cur, width, logits, static_cast<int>(vocab), n_tokens);
      NANO_HIP(hipMemcpy(host_logits, logits, n_tokens * vocab * sizeof(float),
                         hipMemcpyDeviceToHost));
    } else {
      Gemm(output, cur + static_cast<std::size_t>(n_tokens - 1) * width, width,
           logits, static_cast<int>(vocab), 1);
      prof.Mark(kStLogits);
      NANO_HIP(hipMemcpy(host_logits, logits, vocab * sizeof(float),
                         hipMemcpyDeviceToHost));
      prof.Mark(kStHost);
    }
  }
};

// ---- Public interface ---------------------------------------------------------

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(const ModelLayout& layout,
                                       const EngineOptions& options,
                                       std::string* error) {
  try {
    auto impl = std::make_unique<Impl>();
    impl->config = layout.config;
    impl->options = options;
    if (impl->options.chunk_tokens == 0)
      impl->options.chunk_tokens = 1;
    impl->Load(layout);
    NANO_HIP(hipDeviceSynchronize());
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return nullptr;
  }
}

std::unique_ptr<Engine::Session> Engine::NewSession() const {
  const Impl& m = *impl_;
  auto st = std::make_unique<Session::State>();
  const std::size_t n_layer = m.layers.size();
  st->history.assign(n_layer, nullptr);
  st->delta.assign(n_layer, nullptr);
  st->keys.assign(n_layer, nullptr);
  st->values.assign(n_layer, nullptr);
  st->index.assign(n_layer, nullptr);
  const auto alloc = [&](std::size_t floats) {
    void* p = nullptr;
    NANO_HIP(hipMalloc(&p, floats * sizeof(float)));
    st->owned.push_back(p);
    return static_cast<float*>(p);
  };
  for (std::size_t il = 0; il < n_layer; ++il) {
    if (m.config.layers[il].mixer == MixerKind::kDeltaNet) {
      st->history[il] = alloc(static_cast<std::size_t>(m.taps - 1) * m.channels);
      st->delta[il] = alloc(static_cast<std::size_t>(m.groups) * m.value * m.key);
    } else {
      const std::size_t n =
          static_cast<std::size_t>(m.options.max_context) * m.head_width;
      st->keys[il] = alloc(n);
      st->values[il] = alloc(n);
      st->index[il] = alloc(static_cast<std::size_t>(m.options.max_context) * m.idx_dim);
    }
  }
  auto session = std::make_unique<Session>(std::move(st));
  Reset(*session);
  return session;
}

void Engine::Reset(Session& session) const {
  const Impl& m = *impl_;
  Session::State& st = *session.state;
  for (std::size_t il = 0; il < m.layers.size(); ++il) {
    if (st.history[il] != nullptr) {
      NANO_HIP(hipMemset(st.history[il], 0,
                         static_cast<std::size_t>(m.taps - 1) * m.channels *
                             sizeof(float)));
      NANO_HIP(hipMemset(st.delta[il], 0,
                         static_cast<std::size_t>(m.groups) * m.value * m.key *
                             sizeof(float)));
    }
  }
  st.position = 0;
}

std::size_t Engine::Position(const Session& session) const {
  return session.state->position;
}

void Engine::Forward(Session& session, std::span<const std::uint32_t> tokens,
                     bool all_logits, std::vector<float>* logits,
                     const LayerObserver* observer, Path path,
                     std::span<const InputRows> inputs) const {
  Impl& m = *impl_;
  const std::lock_guard<std::mutex> lock(m.mutex);
  Session::State& st = *session.state;
  if (tokens.empty())
    throw std::runtime_error("forward pass without tokens");
  if (st.position + tokens.size() > m.options.max_context) {
    throw std::runtime_error(
        "context is full: " + std::to_string(st.position + tokens.size()) +
        " tokens exceed the session's " + std::to_string(m.options.max_context));
  }
  for (const std::uint32_t token : tokens) {
    if (token >= m.config.vocab_size)
      throw std::runtime_error("token outside the vocabulary");
  }
  std::size_t covered = 0;
  for (const InputRows& in : inputs) {
    if (in.rows == nullptr || in.first < covered || in.count > tokens.size() ||
        in.first > tokens.size() - in.count)
      throw std::runtime_error("input rows outside the tokens or out of order");
    covered = in.first + in.count;
  }
  const std::size_t vocab = m.config.vocab_size;
  if (logits != nullptr)
    logits->resize((all_logits ? tokens.size() : 1) * vocab);
  std::vector<float> observed;
  const std::size_t chunk = m.options.chunk_tokens;
  for (std::size_t at = 0; at < tokens.size(); at += chunk) {
    const std::size_t n = std::min(chunk, tokens.size() - at);
    const bool last = at + n == tokens.size();
    float* out = nullptr;
    if (logits != nullptr) {
      if (all_logits) {
        out = logits->data() + at * vocab;
      } else if (last) {
        out = logits->data();
      }
    }
    m.Chunk(st, tokens.data() + at, static_cast<int>(n), at, all_logits, out,
            observer, &observed, path == Path::kBatched, inputs);
  }
}

std::size_t Engine::Width() const { return impl_->width; }

Engine::SessionBuffers Engine::Buffers(Session& session) const {
  const Impl& m = *impl_;
  Session::State& st = *session.state;
  SessionBuffers b;
  const std::size_t row = static_cast<std::size_t>(m.head_width) * sizeof(float);
  for (std::size_t il = 0; il < m.layers.size(); ++il) {
    if (st.history[il] != nullptr) {
      b.recurrent.push_back({st.history[il], static_cast<std::size_t>(m.taps - 1) *
                                                 m.channels * sizeof(float)});
      b.recurrent.push_back({st.delta[il], static_cast<std::size_t>(m.groups) *
                                               m.value * m.key * sizeof(float)});
    } else {
      b.rows.push_back({st.keys[il], row});
      b.rows.push_back({st.values[il], row});
      b.rows.push_back({st.index[il], static_cast<std::size_t>(m.idx_dim) * sizeof(float)});
    }
  }
  return b;
}

void Engine::SetPosition(Session& session, std::size_t position) const {
  if (position > impl_->options.max_context)
    throw std::runtime_error("position beyond the session's context");
  session.state->position = position;
}

void Engine::Synchronize() const { NANO_HIP(hipDeviceSynchronize()); }

void Engine::CopyBytes(void* destination, const void* source,
                       std::size_t bytes) const {
  if (bytes == 0)
    return;
  NANO_HIP(hipMemcpy(destination, source, bytes, hipMemcpyDefault));
}

std::size_t Engine::FreeDeviceBytes() {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  return hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess ? free_bytes : 0;
}

std::size_t Engine::session_bytes() const {
  const Impl& m = *impl_;
  std::size_t bytes = 0;
  for (const LayerSpec& spec : m.config.layers) {
    if (&spec - m.config.layers.data() >= static_cast<std::ptrdiff_t>(m.layers.size()))
      break;
    if (spec.mixer == MixerKind::kDeltaNet) {
      bytes += (static_cast<std::size_t>(m.taps - 1) * m.channels +
                static_cast<std::size_t>(m.groups) * m.value * m.key) * sizeof(float);
    } else {
      bytes += static_cast<std::size_t>(m.options.max_context) *
               (2 * m.head_width + m.idx_dim) * sizeof(float);
    }
  }
  return bytes;
}

std::uint32_t Engine::attention_window() const {
  return static_cast<std::uint32_t>(impl_->window);
}

const NanoConfig& Engine::config() const { return impl_->config; }
std::uint32_t Engine::max_context() const { return impl_->options.max_context; }
std::size_t Engine::weight_bytes() const { return impl_->weight_bytes; }

}  // namespace gufo::models::mistral5_nano
