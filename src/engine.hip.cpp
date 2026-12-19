// Reference GPU engine for Mistral 5 Nano: weight upload, kernels and one plain
// forward pass. Every step follows tools/reference/nano_ref.py; the layer
// outputs of both are compared by tests/forward_check.cpp.
#include "engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace gufo::models::mistral5_nano {
namespace {

// ---- Device formats ----------------------------------------------------------

// Storage of a dense matrix on the device. Quantized GGML types are unpacked
// once at load into layouts a kernel reads without bit fiddling; the decoded
// values are exactly those of GGML's dequantization.
enum MatFormat : int {
  kF32 = 0,  // float
  kF16 = 1,  // half
  kI8 = 2,   // int8 values, one float scale per `sub` elements (Q8_0, Q6_K)
  kN4 = 3,   // 4-bit values, float scale and offset per 32 elements (Q4_K)
};

struct DevMat {
  int fmt{kF32};
  int rows{0};
  int cols{0};
  int sub{32};
  void* q{nullptr};
  float* scale{nullptr};
  float* offset{nullptr};
};

// Routed experts, MXFP4: per 32 values one exponent byte and 16 bytes of
// 4-bit codes, stored as two arrays.
struct DevExperts {
  std::uint8_t* nib{nullptr};
  std::uint8_t* ex{nullptr};
  int rows{0};
  int cols{0};
  int count{0};
};

constexpr int kGemmBlock = 64;
constexpr int kWideBlock = 256;

// ---- Device helpers ----------------------------------------------------------

__device__ inline float BitsToFloat(std::uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}

__device__ inline std::uint64_t Load64(const std::uint8_t* p) {
  std::uint64_t value;
  __builtin_memcpy(&value, p, sizeof(value));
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
  const float mag = static_cast<float>(
      (0x0C08060403020100ULL >> (8U * (code & 7U))) & 0xFFU);
  return (code & 8U) != 0U ? -mag : mag;
}

// Half of the E8M0 scale, matching GGML_E8M0_TO_FP32_HALF.
__device__ inline float E8m0Half(std::uint32_t e) {
  return BitsToFloat(e < 2U ? (0x00200000U << e) : ((e - 1U) << 23U));
}

// Dot product of one 32-value MXFP4 block with x, before the block scale.
__device__ inline float Fp4BlockDot(const std::uint8_t* codes, const float* x) {
  const std::uint64_t lo = Load64(codes);
  const std::uint64_t hi = Load64(codes + 8);
  float sum = 0.0F;
  for (int j = 0; j < 8; ++j) {
    const auto a = static_cast<std::uint32_t>(lo >> (8 * j)) & 0xFFU;
    const auto b = static_cast<std::uint32_t>(hi >> (8 * j)) & 0xFFU;
    sum += Fp4Value(a & 15U) * x[j] + Fp4Value(a >> 4U) * x[16 + j];
    sum += Fp4Value(b & 15U) * x[8 + j] + Fp4Value(b >> 4U) * x[24 + j];
  }
  return sum;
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

// y[t][row] = W[row] . x[t]; one block per (row, t).
template <int FMT>
__global__ void GemmKernel(const void* q, const float* scale,
                           const float* offset, int sub, int cols,
                           const float* x, int xstride, float* y, int ystride) {
  __shared__ float acc[kGemmBlock];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t row = blockIdx.x;
  const std::size_t t = blockIdx.y;
  const float* xr = x + t * static_cast<std::size_t>(xstride);
  float sum = 0.0F;
  for (int c = tid * 32; c < cols; c += kGemmBlock * 32) {
    const int end = c + 32 < cols ? c + 32 : cols;
    if (FMT == kF32) {
      const float* w = static_cast<const float*>(q) + row * cols;
      for (int i = c; i < end; ++i)
        sum += w[i] * xr[i];
    } else if (FMT == kF16) {
      const _Float16* w = static_cast<const _Float16*>(q) + row * cols;
      for (int i = c; i < end; ++i)
        sum += static_cast<float>(w[i]) * xr[i];
    } else if (FMT == kI8) {
      const std::int8_t* w = static_cast<const std::int8_t*>(q) + row * cols;
      const float* s = scale + row * static_cast<std::size_t>(cols / sub);
      for (int b = c; b < end; b += sub) {
        float part = 0.0F;
        for (int i = b; i < b + sub; ++i)
          part += static_cast<float>(w[i]) * xr[i];
        sum += part * s[b / sub];
      }
    } else {
      const std::uint8_t* w =
          static_cast<const std::uint8_t*>(q) + row * (cols / 2) + c / 2;
      const std::size_t block = row * static_cast<std::size_t>(cols / 32) + c / 32;
      const std::uint64_t lo = Load64(w);
      const std::uint64_t hi = Load64(w + 8);
      float dot = 0.0F;
      float total = 0.0F;
      for (int j = 0; j < 8; ++j) {
        const auto a = static_cast<std::uint32_t>(lo >> (8 * j)) & 0xFFU;
        const auto b = static_cast<std::uint32_t>(hi >> (8 * j)) & 0xFFU;
        const float x0 = xr[c + 2 * j];
        const float x1 = xr[c + 2 * j + 1];
        const float x2 = xr[c + 16 + 2 * j];
        const float x3 = xr[c + 16 + 2 * j + 1];
        dot += static_cast<float>(a & 15U) * x0 + static_cast<float>(a >> 4U) * x1 +
               static_cast<float>(b & 15U) * x2 + static_cast<float>(b >> 4U) * x3;
        total += x0 + x1 + x2 + x3;
      }
      sum += scale[block] * dot - offset[block] * total;
    }
  }
  acc[tid] = sum;
  NANO_REDUCE_SUM(acc, kGemmBlock)
  if (tid == 0)
    y[t * static_cast<std::size_t>(ystride) + row] = acc[0];
}

// streams[t][s] = embedding row of token t, for every stream.
template <int FMT>
__global__ void EmbedKernel(const void* q, const float* scale, int sub, int cols,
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
    value = static_cast<float>(static_cast<const std::int8_t*>(q)[row * cols + e]) *
            scale[row * static_cast<std::size_t>(cols / sub) + e / sub];
  }
  for (int s = 0; s < n_stream; ++s)
    streams[(t * n_stream + s) * cols + e] = value;
}

// out[t] = rms_norm(sum_s w[s] * streams[t][s]) * norm; one block per token.
__global__ void StreamReadKernel(const float* streams, const float* w,
                                 const float* norm, float eps, float* out,
                                 int width, int n_stream) {
  __shared__ float acc[kWideBlock];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.x;
  float squares = 0.0F;
  for (int e = tid; e < width; e += kWideBlock) {
    float value = 0.0F;
    for (int s = 0; s < n_stream; ++s)
      value += w[s] * streams[(t * n_stream + s) * width + e];
    out[t * width + e] = value;
    squares += value * value;
  }
  acc[tid] = squares;
  NANO_REDUCE_SUM(acc, kWideBlock)
  const float scale = 1.0F / sqrtf(acc[0] / static_cast<float>(width) + eps);
  for (int e = tid; e < width; e += kWideBlock)
    out[t * width + e] *= scale * norm[e];
}

// streams[t][r] = sum_s mix[r][s] * streams[t][s] + w[r] * update[t].
__global__ void StreamWriteKernel(float* streams, const float* mix,
                                  const float* w, const float* update, int width,
                                  int n_stream, int n_tokens) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index >= static_cast<std::size_t>(n_tokens) * width)
    return;
  const std::size_t t = index / width;
  const std::size_t e = index % width;
  float old[8];
  for (int s = 0; s < n_stream; ++s)
    old[s] = streams[(t * n_stream + s) * width + e];
  const float u = update[index];
  for (int r = 0; r < n_stream; ++r) {
    float value = w[r] * u;
    for (int s = 0; s < n_stream; ++s)
      value += mix[r * n_stream + s] * old[s];
    streams[(t * n_stream + r) * width + e] = value;
  }
}

// x[row] = rms_norm(x[row]) * w; one block per row.
__global__ void RmsNormKernel(float* x, const float* w, float eps, int width) {
  __shared__ float acc[kWideBlock];
  const int tid = static_cast<int>(threadIdx.x);
  float* row = x + blockIdx.x * static_cast<std::size_t>(width);
  float squares = 0.0F;
  for (int e = tid; e < width; e += kWideBlock)
    squares += row[e] * row[e];
  acc[tid] = squares;
  NANO_REDUCE_SUM(acc, kWideBlock)
  const float scale = 1.0F / sqrtf(acc[0] / static_cast<float>(width) + eps);
  for (int e = tid; e < width; e += kWideBlock)
    row[e] *= scale * w[e];
}

__global__ void ReluSqrKernel(float* x, std::size_t n) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index < n)
    x[index] = ReluSqr(x[index]);
}

__global__ void AddKernel(float* a, const float* b, std::size_t n) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index < n)
    a[index] += b[index];
}

// Causal convolution over time with SiLU: `history` holds the three inputs
// before this chunk, oldest first.
__global__ void ConvKernel(const float* history, const float* input,
                           const float* kernel, float* out, int channels,
                           int taps, int n_tokens) {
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
                              : input[r * static_cast<std::size_t>(channels) + c];
    sum += value * kernel[c * taps + k];
  }
  out[index] = sum * Sigmoid(sum);
}

// The history after this chunk: the last taps-1 rows of [history; input].
__global__ void ConvHistoryKernel(const float* history, const float* input,
                                  float* next, int channels, int taps,
                                  int n_tokens) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const int keep = taps - 1;
  if (index >= static_cast<std::size_t>(keep) * channels)
    return;
  const int j = static_cast<int>(index / channels);
  const std::size_t c = index % channels;
  const int r = n_tokens - keep + j;
  next[index] = r < 0 ? history[(r + keep) * static_cast<std::size_t>(channels) + c]
                      : input[r * static_cast<std::size_t>(channels) + c];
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

// Gated delta rule over the chunk; one thread per (group, value row), since
// rows of the state evolve independently. `mixed` holds, per token, the
// normalized queries [h][d], the normalized keys [r][h][d] and the values
// [r][h][v].
__global__ void DeltaStepKernel(const float* mixed, const float* beta_raw,
                                const float* alpha_raw, const float* dt_bias,
                                const float* a, float* state, float* out,
                                int n_tokens, int channels, int h, int d, int v,
                                int r) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= h * v)
    return;
  const int head = index / v;
  const int j = index % v;
  float* s = state + static_cast<std::size_t>(index) * d;
  const float inv = 1.0F / sqrtf(static_cast<float>(d));
  for (int t = 0; t < n_tokens; ++t) {
    const float* m = mixed + static_cast<std::size_t>(t) * channels;
    const float x = alpha_raw[t * h + head] + dt_bias[head];
    const float softplus = x > 20.0F ? x : logf(1.0F + expf(x));
    const float decay = expf(softplus * a[head]);
    for (int i = 0; i < d; ++i)
      s[i] *= decay;
    for (int u = 0; u < r; ++u) {
      const float* key = m + h * d + (u * h + head) * d;
      float predicted = 0.0F;
      for (int i = 0; i < d; ++i)
        predicted += s[i] * key[i];
      const float value = m[h * d * (1 + r) + (u * h + head) * v + j];
      const float delta =
          (value - predicted) * Sigmoid(beta_raw[t * r * h + u * h + head]);
      for (int i = 0; i < d; ++i)
        s[i] += delta * key[i];
    }
    const float* query = m + head * d;
    float read = 0.0F;
    for (int i = 0; i < d; ++i)
      read += s[i] * query[i];
    out[static_cast<std::size_t>(t) * h * v + index] = read * inv;
  }
}

// out = rms_norm_per_group(out * silu(gate)) * norm; one block per
// (token, group), block size = values per group (64).
__global__ void DeltaGateKernel(float* out, const float* gate, const float* norm,
                                float eps, int h, int v) {
  __shared__ float acc[64];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.x / h;
  const std::size_t head = blockIdx.x % h;
  const std::size_t at = (t * h + head) * v + tid;
  const float g = gate[at];
  const float value = out[at] * g * Sigmoid(g);
  acc[tid] = value * value;
  NANO_REDUCE_SUM(acc, 64)
  out[at] = value / sqrtf(acc[0] / static_cast<float>(v) + eps) *
            norm[head * v + tid];
}

// Multi-query attention over the cached keys and values, causal within the
// chunk; one block per (head, token), block size = head width (256).
__global__ void AttentionKernel(const float* q, const float* keys,
                                const float* values, float* scores,
                                int score_stride, float* out, int past, int heads,
                                int width, float scale) {
  __shared__ float acc[kWideBlock];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t head = blockIdx.x;
  const std::size_t t = blockIdx.y;
  const int n = past + static_cast<int>(t) + 1;
  const float* query = q + (t * heads + head) * width;
  float* sc = scores + (t * heads + head) * static_cast<std::size_t>(score_stride);
  float best = -3.0e38F;
  for (int j = tid; j < n; j += kWideBlock) {
    const float* key = keys + static_cast<std::size_t>(j) * width;
    float dot = 0.0F;
    for (int i = 0; i < width; ++i)
      dot += query[i] * key[i];
    dot *= scale;
    sc[j] = dot;
    best = dot > best ? dot : best;
  }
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
  total = acc[0];
  float value = 0.0F;
  for (int j = 0; j < n; ++j)
    value += sc[j] * values[static_cast<std::size_t>(j) * width + tid];
  out[(t * heads + head) * width + tid] = value / total;
}

// Sigmoid routing with a score-space bias: the top `used` experts by
// probability + bias, weighted by their normalized probability. One block per
// token, one thread per expert.
__global__ void RouteKernel(const float* logits, const float* bias, int* ids,
                            float* weights, int experts, int used, float scale,
                            int normalize) {
  __shared__ float select[1024];
  __shared__ float chosen[32];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t t = blockIdx.x;
  const float p = Sigmoid(logits[t * experts + tid]);
  const float mine = p + bias[tid];
  select[tid] = mine;
  __syncthreads();
  int rank = 0;
  for (int j = 0; j < experts; ++j) {
    const float other = select[j];
    rank += (other > mine || (other == mine && j < tid)) ? 1 : 0;
  }
  if (rank < used) {
    ids[t * used + rank] = tid;
    chosen[rank] = p;
  }
  __syncthreads();
  if (tid < used) {
    float total = 0.0F;
    for (int j = 0; j < used; ++j)
      total += chosen[j];
    const float denom = total > 6.103515625e-5F ? total : 6.103515625e-5F;
    weights[t * used + tid] =
        normalize != 0 ? chosen[tid] / denom * scale : chosen[tid] * scale;
  }
}

// hidden[t][k][row] = relu_sqr(up[expert(t, k)][row] . x[t]); one block per
// (row, t * used + k).
__global__ void ExpertUpKernel(const std::uint8_t* nib, const std::uint8_t* ex,
                               const int* ids, const float* x, float* hidden,
                               int used, int rows, int cols) {
  __shared__ float acc[32];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t row = blockIdx.x;
  const std::size_t slot = blockIdx.y;
  const std::size_t t = slot / used;
  const std::size_t base = static_cast<std::size_t>(ids[slot]) * rows + row;
  const std::uint8_t* codes = nib + base * (cols / 2);
  const std::uint8_t* exps = ex + base * (cols / 32);
  const float* xr = x + t * cols;
  float sum = 0.0F;
  for (int b = tid; b < cols / 32; b += 32)
    sum += Fp4BlockDot(codes + b * 16, xr + b * 32) * E8m0Half(exps[b]);
  acc[tid] = sum;
  NANO_REDUCE_SUM(acc, 32)
  if (tid == 0)
    hidden[slot * rows + row] = ReluSqr(acc[0]);
}

// out[t][row] = sum_k weight(t, k) * down[expert(t, k)][row] . hidden[t][k];
// one block per (row, t).
__global__ void ExpertDownKernel(const std::uint8_t* nib, const std::uint8_t* ex,
                                 const int* ids, const float* weights,
                                 const float* hidden, float* out, int used,
                                 int rows, int cols) {
  __shared__ float acc[128];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t row = blockIdx.x;
  const std::size_t t = blockIdx.y;
  float sum = 0.0F;
  for (int k = 0; k < used; ++k) {
    const std::size_t slot = t * used + k;
    const std::size_t base = static_cast<std::size_t>(ids[slot]) * rows + row;
    const std::uint8_t* codes = nib + base * (cols / 2);
    const std::uint8_t* exps = ex + base * (cols / 32);
    const float* h = hidden + slot * cols;
    float part = 0.0F;
    for (int b = tid; b < cols / 32; b += 128)
      part += Fp4BlockDot(codes + b * 16, h + b * 32) * E8m0Half(exps[b]);
    sum += weights[slot] * part;
  }
  acc[tid] = sum;
  NANO_REDUCE_SUM(acc, 128)
  if (tid == 0)
    out[t * rows + row] = acc[0];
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
  DevMat wq, wk, wv, wo, wg;
  DevMat alpha, beta;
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
  std::vector<void*> owned;
  std::size_t position{0};
  ~State() {
    for (void* p : owned)
      (void)hipFree(p);
  }
};

Engine::Session::Session(std::unique_ptr<State> s) : state(std::move(s)) {}
Engine::Session::~Session() = default;

struct Engine::Impl {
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
  int experts{0}, used{0}, latent{0}, expert_hidden{0};

  // Scratch for one chunk.
  mutable std::mutex mutex;
  std::uint32_t* tokens{nullptr};
  float* stream{nullptr};
  float* cur{nullptr};
  float* routed{nullptr};
  float* update{nullptr};
  float* update2{nullptr};
  float* wide_a{nullptr};  // [chunk][max(channels, dense hidden)]
  float* wide_b{nullptr};
  float* history_next{nullptr};
  float* beta{nullptr};
  float* alpha{nullptr};
  float* gate{nullptr};
  float* delta_out{nullptr};
  float* attn_q{nullptr};
  float* attn_out{nullptr};
  float* scores{nullptr};
  float* route_logits{nullptr};
  int* route_ids{nullptr};
  float* route_weights{nullptr};
  float* latent_in{nullptr};
  float* latent_out{nullptr};
  float* expert_h{nullptr};
  float* logits{nullptr};
  std::size_t logits_rows{0};

  ~Impl() {
    for (void* p : owned)
      (void)hipFree(p);
  }

  template <typename T>
  T* Alloc(std::size_t count, bool weight = false) {
    void* p = nullptr;
    NANO_HIP(hipMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(T)));
    owned.push_back(p);
    if (weight)
      weight_bytes += count * sizeof(T);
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
      case kTypeQ8_0: {
        if (m.cols % 32 != 0)
          throw std::runtime_error("tensor " + name + ": Q8_0 row not block aligned");
        m.fmt = kI8;
        m.sub = 32;
        const std::size_t blocks = n / 32;
        std::vector<std::int8_t> q(n);
        std::vector<float> scale(blocks);
        ParallelFor((blocks + 4095) / 4096, [&](std::size_t chunk) {
          const std::size_t end = std::min(blocks, (chunk + 1) * 4096);
          for (std::size_t b = chunk * 4096; b < end; ++b) {
            const std::uint8_t* block = raw + b * 34;
            scale[b] = HalfToFloat(Load16(block));
            std::memcpy(q.data() + b * 32, block + 2, 32);
          }
        });
        m.q = Upload(q);
        m.scale = Upload(scale);
        break;
      }
      case kTypeQ6_K: {
        if (m.cols % 256 != 0)
          throw std::runtime_error("tensor " + name + ": Q6_K row not block aligned");
        m.fmt = kI8;
        m.sub = 16;
        const std::size_t blocks = n / 256;
        std::vector<std::int8_t> q(n);
        std::vector<float> scale(n / 16);
        ParallelFor((blocks + 1023) / 1024, [&](std::size_t chunk) {
          const std::size_t end = std::min(blocks, (chunk + 1) * 1024);
          for (std::size_t b = chunk * 1024; b < end; ++b) {
            const std::uint8_t* block = raw + b * 210;
            const std::uint8_t* ql = block;
            const std::uint8_t* qh = block + 128;
            const auto* sc = reinterpret_cast<const std::int8_t*>(block + 192);
            const float d = HalfToFloat(Load16(block + 208));
            std::int8_t* y = q.data() + b * 256;
            for (int i = 0; i < 16; ++i)
              scale[b * 16 + i] = d * static_cast<float>(sc[i]);
            for (int half = 0; half < 2; ++half) {
              for (int l = 0; l < 32; ++l) {
                y[l] = static_cast<std::int8_t>(
                    ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                y[l + 32] = static_cast<std::int8_t>(
                    ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                y[l + 64] = static_cast<std::int8_t>(
                    ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                y[l + 96] = static_cast<std::int8_t>(
                    ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
              }
              y += 128;
              ql += 64;
              qh += 32;
            }
          }
        });
        m.q = Upload(q);
        m.scale = Upload(scale);
        break;
      }
      case kTypeQ4_K: {
        if (m.cols % 256 != 0)
          throw std::runtime_error("tensor " + name + ": Q4_K row not block aligned");
        m.fmt = kN4;
        const std::size_t blocks = n / 256;
        std::vector<std::uint8_t> q(n / 2);
        std::vector<float> scale(n / 32);
        std::vector<float> offset(n / 32);
        ParallelFor((blocks + 1023) / 1024, [&](std::size_t chunk) {
          const std::size_t end = std::min(blocks, (chunk + 1) * 1024);
          for (std::size_t b = chunk * 1024; b < end; ++b) {
            const std::uint8_t* block = raw + b * 144;
            const float d = HalfToFloat(Load16(block));
            const float dmin = HalfToFloat(Load16(block + 2));
            const std::uint8_t* s = block + 4;
            const std::uint8_t* qs = block + 16;
            for (int j = 0; j < 8; ++j) {
              std::uint8_t sc;
              std::uint8_t mn;
              if (j < 4) {
                sc = s[j] & 63;
                mn = s[j + 4] & 63;
              } else {
                sc = static_cast<std::uint8_t>((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4));
                mn = static_cast<std::uint8_t>((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
              }
              scale[b * 8 + j] = d * static_cast<float>(sc);
              offset[b * 8 + j] = dmin * static_cast<float>(mn);
              const std::uint8_t* src = qs + (j / 2) * 32;
              std::uint8_t* dst = q.data() + (b * 256 + j * 32) / 2;
              for (int l = 0; l < 16; ++l) {
                const std::uint8_t lo = (j & 1) ? (src[2 * l] >> 4) : (src[2 * l] & 0xF);
                const std::uint8_t hi =
                    (j & 1) ? (src[2 * l + 1] >> 4) : (src[2 * l + 1] & 0xF);
                dst[l] = static_cast<std::uint8_t>(lo | (hi << 4));
              }
            }
          }
        });
        m.q = Upload(q);
        m.scale = Upload(scale);
        m.offset = Upload(offset);
        break;
      }
      default:
        throw std::runtime_error("tensor " + name + ": storage type " +
                                 std::string(GgmlTypeName(t.type)) +
                                 " is not supported by the engine");
    }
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
    const std::size_t per_expert = blocks / static_cast<std::size_t>(e.count);
    std::vector<std::uint8_t> nib(blocks * 16);
    std::vector<std::uint8_t> ex(blocks);
    const auto* raw = static_cast<const std::uint8_t*>(t.data);
    ParallelFor(static_cast<std::size_t>(e.count), [&](std::size_t expert) {
      for (std::size_t b = expert * per_expert; b < (expert + 1) * per_expert; ++b) {
        const std::uint8_t* block = raw + b * kMxfp4BlockBytes;
        ex[b] = block[0];
        std::memcpy(nib.data() + b * 16, block + 1, 16);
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

    if (options.max_context == 0 || options.max_context > c.indexer_top_k) {
      throw std::runtime_error(
          "the reference engine has no lightning indexer: max_context must be "
          "1.." + std::to_string(c.indexer_top_k));
    }
    if (streams > 8 || key != 128 || value != 64 || head_width != kWideBlock ||
        c.value_length != c.key_length || experts > 1024 || used > 32 ||
        c.router_bias_space != "score" || c.expert_gating_func != 2 ||
        latent % 32 != 0 || width % 32 != 0) {
      throw std::runtime_error("model dimensions are outside the engine's kernels");
    }

    const auto begin = std::chrono::steady_clock::now();
    embedding = UploadMat(layout, "token_embd.weight");
    if (embedding.fmt == kN4)
      throw std::runtime_error("token_embd.weight: 4-bit storage is not supported");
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
      l.wq = UploadMat(layout, p + "attn_q.weight");
      l.wk = UploadMat(layout, p + "attn_k.weight");
      l.wv = UploadMat(layout, p + "attn_v.weight");
      l.wo = UploadMat(layout, p + "attn_output.weight");
      if (spec.mixer == MixerKind::kDeltaNet) {
        l.wg = UploadMat(layout, p + "attn_gate.weight");
        l.alpha = UploadMat(layout, p + "ssm_alpha.weight");
        l.beta = UploadMat(layout, p + "ssm_beta.weight");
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
            l.up_exps.cols / 32 > 32 || l.down_exps.cols / 32 > 128) {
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
    const std::size_t chunk = options.chunk_tokens;
    std::size_t wide = static_cast<std::size_t>(channels);
    for (const LayerSpec& spec : c.layers)
      wide = std::max<std::size_t>(wide, spec.ffn_length);
    wide = std::max<std::size_t>(wide, static_cast<std::size_t>(heads) * head_width);
    tokens = Alloc<std::uint32_t>(chunk);
    stream = Alloc<float>(chunk * streams * width);
    cur = Alloc<float>(chunk * width);
    routed = Alloc<float>(chunk * width);
    update = Alloc<float>(chunk * width);
    update2 = Alloc<float>(chunk * width);
    wide_a = Alloc<float>(chunk * wide);
    wide_b = Alloc<float>(chunk * wide);
    history_next = Alloc<float>(static_cast<std::size_t>(taps - 1) * channels);
    beta = Alloc<float>(chunk * updates * groups);
    alpha = Alloc<float>(chunk * groups);
    gate = Alloc<float>(chunk * groups * value);
    delta_out = Alloc<float>(chunk * groups * value);
    attn_q = Alloc<float>(chunk * heads * head_width);
    attn_out = Alloc<float>(chunk * heads * head_width);
    scores = Alloc<float>(chunk * heads * options.max_context);
    route_logits = Alloc<float>(chunk * experts);
    route_ids = Alloc<int>(chunk * used);
    route_weights = Alloc<float>(chunk * used);
    latent_in = Alloc<float>(chunk * latent);
    latent_out = Alloc<float>(chunk * latent);
    expert_h = Alloc<float>(chunk * used * std::max(expert_hidden, 1));
    logits = Alloc<float>(c.vocab_size);
    logits_rows = 1;
  }

  // ---- Launch helpers ----
  void Gemm(const DevMat& m, const float* x, int xstride, float* y, int ystride,
            int n_tokens) const {
    const dim3 grid(static_cast<unsigned>(m.rows), static_cast<unsigned>(n_tokens));
    const dim3 block(kGemmBlock);
    switch (m.fmt) {
      case kF32:
        hipLaunchKernelGGL(GemmKernel<kF32>, grid, block, 0, nullptr, m.q, m.scale,
                           m.offset, m.sub, m.cols, x, xstride, y, ystride);
        break;
      case kF16:
        hipLaunchKernelGGL(GemmKernel<kF16>, grid, block, 0, nullptr, m.q, m.scale,
                           m.offset, m.sub, m.cols, x, xstride, y, ystride);
        break;
      case kI8:
        hipLaunchKernelGGL(GemmKernel<kI8>, grid, block, 0, nullptr, m.q, m.scale,
                           m.offset, m.sub, m.cols, x, xstride, y, ystride);
        break;
      default:
        hipLaunchKernelGGL(GemmKernel<kN4>, grid, block, 0, nullptr, m.q, m.scale,
                           m.offset, m.sub, m.cols, x, xstride, y, ystride);
        break;
    }
  }

  void Read(const float* w, const float* norm, float* out, int n_tokens) const {
    hipLaunchKernelGGL(StreamReadKernel, dim3(static_cast<unsigned>(n_tokens)),
                       dim3(kWideBlock), 0, nullptr, stream, w, norm,
                       config.rms_norm_epsilon, out, width, streams);
  }

  void Write(const float* mix, const float* w, const float* upd,
             int n_tokens) const {
    const std::size_t n = static_cast<std::size_t>(n_tokens) * width;
    hipLaunchKernelGGL(StreamWriteKernel, dim3(Blocks(n, 256)), dim3(256), 0,
                       nullptr, stream, mix, w, upd, width, streams, n_tokens);
  }

  void ReluSquare(float* x, std::size_t n) const {
    hipLaunchKernelGGL(ReluSqrKernel, dim3(Blocks(n, 256)), dim3(256), 0, nullptr,
                       x, n);
  }

  void DeltaNet(const LayerWeights& l, Session::State& st, int il,
                int n_tokens) const {
    const int hd = groups * key;
    // q, k, v side by side.
    Gemm(l.wq, cur, width, wide_a, channels, n_tokens);
    Gemm(l.wk, cur, width, wide_a + hd, channels, n_tokens);
    Gemm(l.wv, cur, width, wide_a + hd * (1 + updates), channels, n_tokens);
    const std::size_t n = static_cast<std::size_t>(n_tokens) * channels;
    hipLaunchKernelGGL(ConvKernel, dim3(Blocks(n, 256)), dim3(256), 0, nullptr,
                       st.history[il], wide_a, l.conv, wide_b, channels, taps,
                       n_tokens);
    const std::size_t hist = static_cast<std::size_t>(taps - 1) * channels;
    hipLaunchKernelGGL(ConvHistoryKernel, dim3(Blocks(hist, 256)), dim3(256), 0,
                       nullptr, st.history[il], wide_a, history_next, channels,
                       taps, n_tokens);
    NANO_HIP(hipMemcpyAsync(st.history[il], history_next, hist * sizeof(float),
                            hipMemcpyDeviceToDevice, nullptr));
    const int vectors = groups * (1 + updates);
    hipLaunchKernelGGL(L2NormKernel,
                       dim3(static_cast<unsigned>(n_tokens * vectors)), dim3(128),
                       0, nullptr, wide_b, channels, vectors, key, 1e-6F);
    Gemm(l.beta, cur, width, beta, updates * groups, n_tokens);
    Gemm(l.alpha, cur, width, alpha, groups, n_tokens);
    Gemm(l.wg, cur, width, gate, groups * value, n_tokens);
    hipLaunchKernelGGL(DeltaStepKernel,
                       dim3(Blocks(static_cast<std::size_t>(groups) * value, 64)),
                       dim3(64), 0, nullptr, wide_b, beta, alpha, l.ssm_dt,
                       l.ssm_a, st.delta[il], delta_out, n_tokens, channels,
                       groups, key, value, updates);
    hipLaunchKernelGGL(DeltaGateKernel,
                       dim3(static_cast<unsigned>(n_tokens * groups)), dim3(64), 0,
                       nullptr, delta_out, gate, l.ssm_norm,
                       config.rms_norm_epsilon, groups, value);
    Gemm(l.wo, delta_out, groups * value, update, width, n_tokens);
  }

  void Attention(const LayerWeights& l, Session::State& st, int il,
                 int n_tokens) const {
    const int past = static_cast<int>(st.position);
    Gemm(l.wq, cur, width, attn_q, heads * head_width, n_tokens);
    Gemm(l.wk, cur, width, st.keys[il] + static_cast<std::size_t>(past) * head_width,
         head_width, n_tokens);
    Gemm(l.wv, cur, width,
         st.values[il] + static_cast<std::size_t>(past) * head_width, head_width,
         n_tokens);
    hipLaunchKernelGGL(AttentionKernel,
                       dim3(static_cast<unsigned>(heads),
                            static_cast<unsigned>(n_tokens)),
                       dim3(kWideBlock), 0, nullptr, attn_q, st.keys[il],
                       st.values[il], scores,
                       static_cast<int>(options.max_context), attn_out, past,
                       heads, head_width,
                       1.0F / std::sqrt(static_cast<float>(head_width)));
    Gemm(l.wo, attn_out, heads * head_width, update, width, n_tokens);
  }

  void Moe(const LayerWeights& l, int n_tokens) const {
    Gemm(l.gate_inp, routed, width, route_logits, experts, n_tokens);
    hipLaunchKernelGGL(RouteKernel, dim3(static_cast<unsigned>(n_tokens)),
                       dim3(static_cast<unsigned>(experts)), 0, nullptr,
                       route_logits, l.probs_bias, route_ids, route_weights,
                       experts, used, config.expert_weights_scale,
                       config.expert_weights_norm ? 1 : 0);
    Gemm(l.latent_down, routed, width, latent_in, latent, n_tokens);
    const int hidden = l.up_exps.rows;
    hipLaunchKernelGGL(ExpertUpKernel,
                       dim3(static_cast<unsigned>(hidden),
                            static_cast<unsigned>(n_tokens * used)),
                       dim3(32), 0, nullptr, l.up_exps.nib, l.up_exps.ex,
                       route_ids, latent_in, expert_h, used, hidden, latent);
    hipLaunchKernelGGL(ExpertDownKernel,
                       dim3(static_cast<unsigned>(latent),
                            static_cast<unsigned>(n_tokens)),
                       dim3(128), 0, nullptr, l.down_exps.nib, l.down_exps.ex,
                       route_ids, route_weights, expert_h, latent_out, used,
                       latent, hidden);
    hipLaunchKernelGGL(RmsNormKernel, dim3(static_cast<unsigned>(n_tokens)),
                       dim3(kWideBlock), 0, nullptr, latent_out, l.routed_norm,
                       config.rms_norm_epsilon, latent);
    Gemm(l.latent_up, latent_out, latent, update, width, n_tokens);
    // Shared full-width expert.
    const int shared = l.up_shexp.rows;
    Gemm(l.up_shexp, cur, width, wide_a, shared, n_tokens);
    ReluSquare(wide_a, static_cast<std::size_t>(n_tokens) * shared);
    Gemm(l.down_shexp, wide_a, shared, update2, width, n_tokens);
    const std::size_t n = static_cast<std::size_t>(n_tokens) * width;
    hipLaunchKernelGGL(AddKernel, dim3(Blocks(n, 256)), dim3(256), 0, nullptr,
                       update, update2, n);
  }

  void Chunk(Session::State& st, const std::uint32_t* host_tokens, int n_tokens,
             std::size_t first_token, bool all_logits, float* host_logits,
             const LayerObserver* observer, std::vector<float>* observed) {
    NANO_HIP(hipMemcpy(tokens, host_tokens, n_tokens * sizeof(std::uint32_t),
                       hipMemcpyHostToDevice));
    const std::size_t n = static_cast<std::size_t>(n_tokens) * width;
    {
      const dim3 grid(Blocks(n, 256));
      const dim3 block(256);
      const DevMat& m = embedding;
      if (m.fmt == kF32) {
        hipLaunchKernelGGL(EmbedKernel<kF32>, grid, block, 0, nullptr, m.q,
                           m.scale, m.sub, m.cols, tokens, stream, streams,
                           n_tokens);
      } else if (m.fmt == kF16) {
        hipLaunchKernelGGL(EmbedKernel<kF16>, grid, block, 0, nullptr, m.q,
                           m.scale, m.sub, m.cols, tokens, stream, streams,
                           n_tokens);
      } else {
        hipLaunchKernelGGL(EmbedKernel<kI8>, grid, block, 0, nullptr, m.q,
                           m.scale, m.sub, m.cols, tokens, stream, streams,
                           n_tokens);
      }
    }
    for (std::size_t il = 0; il < layers.size(); ++il) {
      const LayerSpec& spec = config.layers[il];
      const LayerWeights& l = layers[il];
      Read(l.attn_read, l.attn_norm, cur, n_tokens);
      if (spec.ffn == FfnKind::kMoe)
        Read(l.moe_read, l.pre_exp_norm, routed, n_tokens);
      if (spec.mixer == MixerKind::kDeltaNet) {
        DeltaNet(l, st, static_cast<int>(il), n_tokens);
      } else {
        Attention(l, st, static_cast<int>(il), n_tokens);
      }
      Write(l.attn_mix, l.attn_write, update, n_tokens);
      if (spec.ffn != FfnKind::kNone) {
        Read(l.ffn_read, l.ffn_norm, cur, n_tokens);
        if (spec.ffn == FfnKind::kMoe) {
          Moe(l, n_tokens);
        } else {
          const int hidden = l.ffn_up.rows;
          Gemm(l.ffn_up, cur, width, wide_a, hidden, n_tokens);
          ReluSquare(wide_a, static_cast<std::size_t>(n_tokens) * hidden);
          Gemm(l.ffn_down, wide_a, hidden, update, width, n_tokens);
        }
        Write(l.ffn_mix, l.ffn_write, update, n_tokens);
      }
      if (observer != nullptr && *observer) {
        observed->resize(n * streams);
        NANO_HIP(hipMemcpy(observed->data(), stream,
                           observed->size() * sizeof(float),
                           hipMemcpyDeviceToHost));
        (*observer)(static_cast<int>(il), first_token,
                    static_cast<std::size_t>(n_tokens), *observed);
      }
    }
    st.position += static_cast<std::size_t>(n_tokens);
    if (host_logits == nullptr) {
      NANO_HIP(hipDeviceSynchronize());
      return;
    }
    Read(head_read, output_norm, cur, n_tokens);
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
      NANO_HIP(hipMemcpy(host_logits, logits, vocab * sizeof(float),
                         hipMemcpyDeviceToHost));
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
                     const LayerObserver* observer) const {
  Impl& m = *impl_;
  const std::lock_guard<std::mutex> lock(m.mutex);
  Session::State& st = *session.state;
  if (tokens.empty())
    throw std::runtime_error("forward pass without tokens");
  if (st.position + tokens.size() > m.options.max_context) {
    throw std::runtime_error(
        "context is full: " + std::to_string(st.position + tokens.size()) +
        " tokens exceed the engine's " + std::to_string(m.options.max_context) +
        " (longer contexts need the lightning indexer)");
  }
  for (const std::uint32_t token : tokens) {
    if (token >= m.config.vocab_size)
      throw std::runtime_error("token outside the vocabulary");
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
            observer, &observed);
  }
}

const NanoConfig& Engine::config() const { return impl_->config; }
std::uint32_t Engine::max_context() const { return impl_->options.max_context; }
std::size_t Engine::weight_bytes() const { return impl_->weight_bytes; }

}  // namespace gufo::models::mistral5_nano
