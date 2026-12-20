// Mistral 5 Nano vision tower: weight upload, kernels and the forward pass.
// See vision.hpp. Activations are float; the BF16 matrices are multiplied by
// hipBLASLt with their input rounded to BF16 (the weights' own precision) and
// float accumulation, the attention products by hipBLAS in float. Pixels and
// the patch kernel are rounded to half floats, and so are queries, keys and
// values, because llama.cpp's CPU path does: the tower amplifies rounding
// differences, and matching them is what makes its rows comparable.
#include "vision.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <gufo/ext/gguf_reader.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#include "lt_gemm.hpp"

namespace gufo::models::mistral5_nano::vision {
namespace {

constexpr int kHeads = 16;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("vision: ") + what + ": " +
                             hipGetErrorString(e));
}
void CheckBlas(hipblasStatus_t s, const char* what) {
  if (s != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("vision: hipBLAS ") + what + " failed");
}
#define VIS_HIP(call) Check((call), #call)

__device__ __forceinline__ std::uint16_t ToBf16(float x) {
  std::uint32_t u = __float_as_uint(x);
  u += 0x7FFFU + ((u >> 16) & 1U);  // round to nearest, ties to even
  return static_cast<std::uint16_t>(u >> 16);
}

// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w.
__global__ void RmsNormKernel(const float* x, const float* w, float* y,
                              int rows, int cols, float eps) {
  const int r = blockIdx.x;
  if (r >= rows)
    return;
  const float* row = x + static_cast<std::size_t>(r) * cols;
  __shared__ float partial[256];
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    sum += row[c] * row[c];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(step))
      partial[threadIdx.x] += partial[threadIdx.x + step];
    __syncthreads();
  }
  const float scale = 1.0F / sqrtf(partial[0] / static_cast<float>(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    y[static_cast<std::size_t>(r) * cols + c] = row[c] * scale * w[c];
  }
}

// heads[h][n][d] = x[n][h * d_head + d], rotated by the patch's row and column
// when `rope`: the first half of a head turns with the row, the second with
// the column, on interleaved frequencies (llama.cpp build_rope_2d).
__global__ void SplitHeadsKernel(const float* x, float* heads, int n_pos,
                                 int n_head, int d_head, int patches_x, int rope,
                                 float freq_base) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const int pairs = d_head / 2;
  if (index >= static_cast<std::size_t>(n_pos) * n_head * pairs)
    return;
  const int pair = static_cast<int>(index % pairs);
  const int h = static_cast<int>((index / pairs) % n_head);
  const int n = static_cast<int>(index / (static_cast<std::size_t>(pairs) * n_head));
  const float* src = x + (static_cast<std::size_t>(n) * n_head + h) * d_head + 2 * pair;
  float* dst = heads + (static_cast<std::size_t>(h) * n_pos + n) * d_head + 2 * pair;
  float a = src[0], b = src[1];
  if (rope) {
    const int half = pairs / 2;  // pairs per half of the head
    const bool second = pair >= half;
    const int i = second ? pair - half : pair;
    const float pos = static_cast<float>(second ? n % patches_x : n / patches_x);
    const float n_dims = static_cast<float>(d_head / 2);
    float theta = pos * powf(freq_base, -2.0F * static_cast<float>(i) / n_dims);
    if (second)
      theta *= powf(freq_base, -2.0F / static_cast<float>(d_head));
    const float c = cosf(theta), s = sinf(theta);
    const float ra = a * c - b * s;
    const float rb = a * s + b * c;
    a = ra;
    b = rb;
  }
  // llama.cpp's attention reads queries, keys and values as half floats.
  dst[0] = static_cast<float>(static_cast<_Float16>(a));
  dst[1] = static_cast<float>(static_cast<_Float16>(b));
}

// Half-float head layouts for the hipBLASLt attention products: the rotation
// of SplitHeadsKernel, then heads[h][n][d] (`transpose` 0) or heads[h][d][n].
__global__ void SplitHeadsHalfKernel(const float* x, _Float16* heads, int n_pos,
                                     int n_head, int d_head, int patches_x,
                                     int rope, int transpose, float freq_base) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const int pairs = d_head / 2;
  if (index >= static_cast<std::size_t>(n_pos) * n_head * pairs)
    return;
  const int pair = static_cast<int>(index % pairs);
  const int h = static_cast<int>((index / pairs) % n_head);
  const int n = static_cast<int>(index / (static_cast<std::size_t>(pairs) * n_head));
  const float* src = x + (static_cast<std::size_t>(n) * n_head + h) * d_head + 2 * pair;
  float a = src[0], b = src[1];
  if (rope) {
    const int half = pairs / 2;
    const bool second = pair >= half;
    const int i = second ? pair - half : pair;
    const float pos = static_cast<float>(second ? n % patches_x : n / patches_x);
    const float n_dims = static_cast<float>(d_head / 2);
    float theta = pos * powf(freq_base, -2.0F * static_cast<float>(i) / n_dims);
    if (second)
      theta *= powf(freq_base, -2.0F / static_cast<float>(d_head));
    const float c = cosf(theta), s = sinf(theta);
    const float ra = a * c - b * s;
    const float rb = a * s + b * c;
    a = ra;
    b = rb;
  }
  const std::size_t head = static_cast<std::size_t>(h) * n_pos * d_head;
  if (transpose) {
    heads[head + static_cast<std::size_t>(2 * pair) * n_pos + n] = static_cast<_Float16>(a);
    heads[head + static_cast<std::size_t>(2 * pair + 1) * n_pos + n] = static_cast<_Float16>(b);
  } else {
    heads[head + static_cast<std::size_t>(n) * d_head + 2 * pair] = static_cast<_Float16>(a);
    heads[head + static_cast<std::size_t>(n) * d_head + 2 * pair + 1] = static_cast<_Float16>(b);
  }
}

// out[r] = softmax(scale * p[r]) * gain as half floats. The gain (a power of
// two the caller divides out again) keeps small probabilities above the half
// floats' subnormal range. Reading and writing the rows is what this costs
// (about 140 GB/s on a 92x92 patch grid), so the exponential is simply taken
// twice instead of being stored.
__global__ void SoftmaxHalfKernel(const float* p, _Float16* out, std::size_t rows,
                                  int cols, float scale, float gain) {
  const std::size_t r = blockIdx.x;
  if (r >= rows)
    return;
  const float* row = p + r * cols;
  _Float16* dst = out + r * cols;
  __shared__ float partial[256];
  float best = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    best = fmaxf(best, row[c]);
  partial[threadIdx.x] = best;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(step))
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + step]);
    __syncthreads();
  }
  best = partial[0];
  __syncthreads();
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    sum += expf((row[c] - best) * scale);
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(step))
      partial[threadIdx.x] += partial[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = gain / partial[0];
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    dst[c] = static_cast<_Float16>(expf((row[c] - best) * scale) * inv);
}

// In place: p[r] = softmax(scale * p[r]) for rows of `cols` scores.
__global__ void SoftmaxKernel(float* p, std::size_t rows, int cols, float scale) {
  const std::size_t r = blockIdx.x;
  if (r >= rows)
    return;
  float* row = p + r * cols;
  __shared__ float partial[256];
  float best = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    best = fmaxf(best, row[c]);
  partial[threadIdx.x] = best;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(step))
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + step]);
    __syncthreads();
  }
  best = partial[0];
  __syncthreads();
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float e = expf((row[c] - best) * scale);
    row[c] = e;
    sum += e;
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(step))
      partial[threadIdx.x] += partial[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = 1.0F / partial[0];
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    row[c] *= inv;
}

// out[n][h * d_head + d] = heads[h][n][d].
__global__ void MergeHeadsKernel(const float* heads, float* out,
                                 int n_pos, int n_head, int d_head) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t width = static_cast<std::size_t>(n_head) * d_head;
  if (index >= static_cast<std::size_t>(n_pos) * width)
    return;
  const std::size_t n = index / width;
  const std::size_t e = index % width;
  const std::size_t h = e / d_head, d = e % d_head;
  out[index] = heads[(h * n_pos + n) * d_head + d];
}

__global__ void AddKernel(float* x, const float* y, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count)
    x[i] += y[i];
}

// gate = silu(gate) * up.
__global__ void SwigluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count)
    return;
  const float g = gate[i];
  gate[i] = g / (1.0F + expf(-g)) * up[i];
}

// x = gelu(x): exact (erf) or, with `tanh_form`, ggml's tanh form.
__global__ void GeluKernel(float* x, std::size_t count, int tanh_form) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count)
    return;
  const float v = x[i];
  const float y =
      tanh_form
          ? 0.5F * v * (1.0F + tanhf(0.79788456080286535588F * v *
                                     (1.0F + 0.044715F * v * v)))
          : 0.5F * v * (1.0F + erff(v * 0.70710678118654752440F));
  x[i] = y;
}

// torch unfold with a merge x merge window: out[t][c * m * m + ky * m + kx] =
// x[(m * ty + ky) * patches_x + m * tx + kx][c].
__global__ void UnfoldKernel(const float* x, float* out, int patches_x,
                             int tokens_x, int tokens, int cols, int merge) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t wide = static_cast<std::size_t>(cols) * merge * merge;
  if (index >= static_cast<std::size_t>(tokens) * wide)
    return;
  const std::size_t t = index / wide;
  const std::size_t f = index % wide;
  const int c = static_cast<int>(f / (merge * merge));
  const int ky = static_cast<int>(f % (merge * merge)) / merge;
  const int kx = static_cast<int>(f % merge);
  const int ty = static_cast<int>(t) / tokens_x, tx = static_cast<int>(t) % tokens_x;
  const std::size_t src =
      static_cast<std::size_t>(merge * ty + ky) * patches_x + merge * tx + kx;
  out[index] = x[src * cols + c];
}

// rows[ty * (tokens_x + 1) + tx] = y[ty * tokens_x + tx]; the row after each
// image row but the last is `brk`.
__global__ void ArrangeKernel(const float* y, const float* brk, float* rows,
                              int tokens_x, int tokens_y, int width) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t n_rows =
      static_cast<std::size_t>(tokens_x) * tokens_y + tokens_y - 1;
  if (index >= n_rows * width)
    return;
  const std::size_t r = index / width, e = index % width;
  const std::size_t ty = r / (tokens_x + 1), tx = r % (tokens_x + 1);
  rows[index] = tx == static_cast<std::size_t>(tokens_x)
                    ? brk[e]
                    : y[(ty * tokens_x + tx) * width + e];
}

__global__ void ToBf16Kernel(const float* x, std::uint16_t* out16,
                             std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count)
    out16[i] = ToBf16(x[i]);
}

// llama.cpp runs the patch convolution on half floats, pixels and kernel
// both; rounding them the same way keeps the first layer's input the same.
float RoundToHalf(float x) { return static_cast<float>(static_cast<_Float16>(x)); }

unsigned Blocks(std::size_t count, unsigned per) {
  return static_cast<unsigned>((count + per - 1) / per);
}

template <typename T>
struct Buffer {
  T* p{nullptr};
  Buffer() = default;
  explicit Buffer(std::size_t count) {
    VIS_HIP(hipMalloc(reinterpret_cast<void**>(&p),
                      std::max<std::size_t>(count, 1) * sizeof(T)));
  }
  ~Buffer() {
    if (p != nullptr)
      (void)hipFree(p);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept : p(o.p) { o.p = nullptr; }
  Buffer& operator=(Buffer&& o) noexcept {
    std::swap(p, o.p);
    return *this;
  }
};

// A BF16 matrix as stored, or widened to float (NANO_VISION_F32).
struct Mat {
  Buffer<std::uint16_t> b16;
  Buffer<float> f32;
};

struct Layer {
  Mat q, k, v, out, gate, up, down;
  Buffer<float> ln1, ln2;
};

}  // namespace

ImageRows::~ImageRows() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

struct Encoder::Impl {
  ImageRules rules;
  int embd{0}, ffn{0}, heads{kHeads}, proj{0};
  float eps{1e-5F}, freq_base{10000.0F};
  bool tanh_gelu{std::getenv("NANO_VISION_GELU_ERF") == nullptr};
  bool wide{std::getenv("NANO_VISION_F32") != nullptr};
  // Attention products through hipBLASLt on half floats (the queries, keys and
  // values are half floats already); NANO_VISION_ATTN_F32=1 keeps hipBLAS sgemm.
  bool half_attn{std::getenv("NANO_VISION_ATTN_F32") == nullptr &&
                 std::getenv("NANO_VISION_F32") == nullptr};
  bool profile{std::getenv("NANO_VISION_PROFILE") != nullptr};
  std::size_t weight_bytes{0};
  std::vector<Layer> layers;
  Buffer<float> patch_w, pre_ln, input_norm, merger, img_break;
  Mat mm1, mm2;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  LtGemm lt;
  std::mutex mutex;

  ~Impl() {
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  const core::GgufTensorInfo& Need(const core::GgufReader& reader,
                                   const std::string& name,
                                   core::GgmlType type,
                                   std::initializer_list<std::uint64_t> shape) {
    const core::GgufTensorInfo* t = reader.FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("mmproj lacks tensor " + name);
    if (t->type != type || t->dimensions.size() != shape.size() ||
        !std::equal(shape.begin(), shape.end(), t->dimensions.begin()))
      throw std::runtime_error("mmproj tensor " + name +
                               " has an unexpected type or shape");
    return *t;
  }
  template <typename T>
  Buffer<T> Upload(const core::GgufTensorInfo& t) {
    const std::size_t count = t.ElementCount();
    if (t.size_bytes < count * sizeof(T))
      throw std::runtime_error("mmproj tensor " + std::string(t.name) +
                               " is truncated");
    Buffer<T> b(count);
    VIS_HIP(hipMemcpy(b.p, t.data, count * sizeof(T), hipMemcpyHostToDevice));
    weight_bytes += count * sizeof(T);
    return b;
  }

  Mat UploadMat(const core::GgufTensorInfo& t) {
    Mat m;
    if (!wide) {
      m.b16 = Upload<std::uint16_t>(t);
      return m;
    }
    const std::size_t count = t.ElementCount();
    if (t.size_bytes < count * sizeof(std::uint16_t))
      throw std::runtime_error("mmproj tensor " + std::string(t.name) +
                               " is truncated");
    std::vector<std::uint32_t> host(count);
    const auto* src = static_cast<const std::uint16_t*>(t.data);
    for (std::size_t i = 0; i < count; ++i)
      host[i] = static_cast<std::uint32_t>(src[i]) << 16;
    m.f32 = Buffer<float>(count);
    VIS_HIP(hipMemcpy(m.f32.p, host.data(), count * sizeof(float),
                      hipMemcpyHostToDevice));
    weight_bytes += count * sizeof(float);
    return m;
  }

  void Load(const core::GgufReader& reader) {
    const auto u32 = [&](std::string_view key) {
      const auto v = reader.GetMetadataUint32(key);
      if (!v)
        throw std::runtime_error("mmproj lacks " + std::string(key));
      return static_cast<int>(*v);
    };
    if (reader.GetMetadataString("clip.projector_type").value_or("") != "pixtral")
      throw std::runtime_error("mmproj is not a pixtral projector");
    embd = u32("clip.vision.embedding_length");
    ffn = u32("clip.vision.feed_forward_length");
    proj = u32("clip.vision.projection_dim");
    const int blocks = u32("clip.vision.block_count");
    rules.patch = u32("clip.vision.patch_size");
    rules.merge = u32("clip.vision.spatial_merge_size");
    rules.longest_edge = u32("clip.vision.preproc_image_size");
    if (u32("clip.vision.attention.head_count") != kHeads || embd % kHeads != 0 ||
        (embd / kHeads) % 4 != 0)
      throw std::runtime_error("mmproj has an unexpected head layout");
    if (const auto e = reader.GetMetadataFloat32(
            "clip.vision.attention.layer_norm_epsilon"))
      eps = *e;
    if (const auto b = reader.GetMetadataFloat32("clip.rope.freq_base"))
      freq_base = *b;
    if (reader.GetMetadataString("clip.vision.image_resize_algo").value_or("") !=
        "bicubic_opencv")
      throw std::runtime_error("mmproj names an unsupported resize filter");
    if (!reader.GetMetadataBool("clip.use_silu").value_or(false))
      throw std::runtime_error("mmproj does not use SiLU feed-forwards");
    if (const char* cap = std::getenv("NANO_IMAGE_MAX_TOKENS")) {
      const int per_side = (rules.longest_edge + rules.patch * rules.merge - 1) /
                           (rules.patch * rules.merge);
      rules.max_tokens = std::clamp(std::atoi(cap), 1, per_side * per_side);
    }
    using T = core::GgmlType;
    const auto e = static_cast<std::uint64_t>(embd);
    const auto f = static_cast<std::uint64_t>(ffn);
    const auto p = static_cast<std::uint64_t>(proj);
    const auto ps = static_cast<std::uint64_t>(rules.patch);
    const auto mm = static_cast<std::uint64_t>(rules.merge * rules.merge);
    {
      const core::GgufTensorInfo& t =
          Need(reader, "v.patch_embd.weight", T::kF32, {ps, ps, 3, e});
      const std::size_t count = t.ElementCount();
      if (t.size_bytes < count * sizeof(float))
        throw std::runtime_error("mmproj tensor v.patch_embd.weight is truncated");
      std::vector<float> host(count);
      std::memcpy(host.data(), t.data, count * sizeof(float));
      for (float& v : host)
        v = RoundToHalf(v);
      patch_w = Buffer<float>(count);
      VIS_HIP(hipMemcpy(patch_w.p, host.data(), count * sizeof(float),
                        hipMemcpyHostToDevice));
      weight_bytes += count * sizeof(float);
    }
    pre_ln = Upload<float>(Need(reader, "v.pre_ln.weight", T::kF32, {e}));
    input_norm = Upload<float>(Need(reader, "mm.input_norm.weight", T::kF32, {e}));
    merger = Upload<float>(Need(reader, "mm.patch_merger.weight", T::kF32, {e * mm, e}));
    img_break = Upload<float>(Need(reader, "v.token_embd.img_break", T::kF32, {p}));
    mm1 = UploadMat(Need(reader, "mm.1.weight", T::kBF16, {e, p}));
    mm2 = UploadMat(Need(reader, "mm.2.weight", T::kBF16, {p, p}));
    for (const char* bias : {"mm.1.bias", "mm.2.bias", "v.patch_embd.bias",
                             "v.post_ln.weight", "v.position_embd.weight"}) {
      if (reader.HasTensor(bias))
        throw std::runtime_error(std::string("mmproj has an unsupported tensor ") + bias);
    }
    layers.resize(static_cast<std::size_t>(blocks));
    for (int il = 0; il < blocks; ++il) {
      const std::string b = "v.blk." + std::to_string(il) + ".";
      Layer& l = layers[static_cast<std::size_t>(il)];
      l.ln1 = Upload<float>(Need(reader, b + "ln1.weight", T::kF32, {e}));
      l.ln2 = Upload<float>(Need(reader, b + "ln2.weight", T::kF32, {e}));
      l.q = UploadMat(Need(reader, b + "attn_q.weight", T::kBF16, {e, e}));
      l.k = UploadMat(Need(reader, b + "attn_k.weight", T::kBF16, {e, e}));
      l.v = UploadMat(Need(reader, b + "attn_v.weight", T::kBF16, {e, e}));
      l.out = UploadMat(Need(reader, b + "attn_out.weight", T::kBF16, {e, e}));
      l.gate = UploadMat(Need(reader, b + "ffn_gate.weight", T::kBF16, {e, f}));
      l.up = UploadMat(Need(reader, b + "ffn_up.weight", T::kBF16, {e, f}));
      l.down = UploadMat(Need(reader, b + "ffn_down.weight", T::kBF16, {f, e}));
      for (const char* bias : {"attn_q.bias", "attn_k.bias", "attn_v.bias",
                               "attn_out.bias", "ffn_up.bias", "ffn_down.bias",
                               "ln1.bias", "ln2.bias"}) {
        if (reader.HasTensor(b + bias))
          throw std::runtime_error("mmproj has an unsupported tensor " + b + bias);
      }
    }
    VIS_HIP(hipStreamCreate(&stream));
    CheckBlas(hipblasCreate(&blas), "create");
    CheckBlas(hipblasSetStream(blas, stream), "set stream");
  }

  // y[rows][m] = x[rows][k] * w[m][k]^T. With stored BF16 weights the input
  // is rounded to BF16 into `x16` first.
  void Gemm(const Mat& w, const float* x, std::uint16_t* x16, float* y,
            std::size_t rows, std::size_t m, std::size_t k, bool reuse16 = false) {
    if (wide) {
      GemmF32(w.f32.p, x, y, rows, m, k);
      return;
    }
    if (!reuse16)
      hipLaunchKernelGGL(ToBf16Kernel, dim3(Blocks(rows * k, 256)), dim3(256), 0,
                         stream, x, x16, rows * k);
    if (!lt.RunBf16(w.b16.p, x16, y, rows, m, k, stream))
      throw std::runtime_error("vision: hipBLASLt has no BF16 plan for " +
                               std::to_string(rows) + "x" + std::to_string(k) +
                               " -> " + std::to_string(m));
  }
  // y[rows][m] = x[rows][k] * w[m][k]^T, all float.
  void GemmF32(const float* w, const float* x, float* y, std::size_t rows,
               std::size_t m, std::size_t k) {
    const float one = 1.0F, zero = 0.0F;
    CheckBlas(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(m),
                           static_cast<int>(rows), static_cast<int>(k), &one, w,
                           static_cast<int>(k), x, static_cast<int>(k), &zero, y,
                           static_cast<int>(m)),
              "sgemm");
  }

  // NANO_VISION_TRACE=DIR: device floats to DIR/<name>.bin, named after the
  // llama.cpp graph nodes tools/vision/llama_mm_ref.cpp traces.
  void Trace(const std::string& name, const float* device, std::size_t count) {
    const char* dir = std::getenv("NANO_VISION_TRACE");
    if (dir == nullptr)
      return;
    VIS_HIP(hipStreamSynchronize(stream));
    std::vector<float> host(count);
    VIS_HIP(hipMemcpy(host.data(), device, count * sizeof(float),
                      hipMemcpyDeviceToHost));
    if (std::FILE* out = std::fopen((std::string(dir) + "/" + name + ".bin").c_str(), "wb")) {
      std::fwrite(host.data(), sizeof(float), count, out);
      std::fclose(out);
    }
  }

  std::size_t Scratch(const ImagePlan& plan) const {
    const std::size_t n = static_cast<std::size_t>(plan.patches_x) * plan.patches_y;
    const std::size_t e = static_cast<std::size_t>(embd);
    const std::size_t per_head = n * n * sizeof(float);
    const std::size_t batch = half_attn ? 1 : HeadBatch(n);
    return n * e * (6 * sizeof(float) + sizeof(std::uint16_t)) +  // x, q, k, v
           n * e * 4 * sizeof(float) +                            // head layouts
           n * static_cast<std::size_t>(ffn) * (2 * sizeof(float) + sizeof(std::uint16_t)) +
           batch * per_head + (half_attn ? per_head / 2 : 0);
  }
  // Heads whose score matrices are computed together (at most 2 GiB).
  static std::size_t HeadBatch(std::size_t n) {
    const std::size_t per_head = std::max<std::size_t>(n * n * sizeof(float), 1);
    return std::clamp<std::size_t>((2ULL << 30) / per_head, 1, kHeads);
  }

  std::shared_ptr<const ImageRows> Encode(const ImagePlan& plan,
                                          std::span<const float> pixels,
                                          ImageRows* out_rows) {
    const std::lock_guard<std::mutex> lock(mutex);
    const int px = plan.patches_x, py = plan.patches_y;
    const std::size_t n = static_cast<std::size_t>(px) * py;
    const std::size_t e = static_cast<std::size_t>(embd);
    const std::size_t f = static_cast<std::size_t>(ffn);
    const int d_head = embd / heads;
    if (n == 0 || pixels.size() != static_cast<std::size_t>(plan.width) * plan.height * 3)
      throw std::runtime_error("vision: image does not match its plan");
    const auto launch1 = [&](std::size_t count) { return dim3(Blocks(count, 256)); };
    const dim3 block(256);

    // Patches as rows of (channel, y, x), the order of the convolution kernel.
    const int ps = rules.patch;
    const std::size_t patch_len = static_cast<std::size_t>(ps) * ps * 3;
    std::vector<float> host(n * patch_len);
    for (int y = 0; y < py; ++y) {
      for (int x = 0; x < px; ++x) {
        float* row = host.data() + (static_cast<std::size_t>(y) * px + x) * patch_len;
        for (int c = 0; c < 3; ++c) {
          for (int ky = 0; ky < ps; ++ky) {
            const float* src = pixels.data() +
                               (static_cast<std::size_t>(y * ps + ky) * plan.width +
                                static_cast<std::size_t>(x) * ps) * 3 + c;
            for (int kx = 0; kx < ps; ++kx)
              row[(static_cast<std::size_t>(c) * ps + ky) * ps + kx] =
                  RoundToHalf(src[kx * 3]);
          }
        }
      }
    }
    Buffer<float> patches(n * patch_len);
    VIS_HIP(hipMemcpyAsync(patches.p, host.data(), host.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream));
    Buffer<float> x(n * e), nx(n * e), tmp(n * e), q(n * e), k(n * e), v(n * e);
    Buffer<float> qh(half_attn ? 1 : n * e), kh(half_attn ? 1 : n * e),
        vh(half_attn ? 1 : n * e), oh(n * e);
    Buffer<_Float16> qh16(half_attn ? n * e : 1), kh16(half_attn ? n * e : 1),
        vt16(half_attn ? n * e : 1), p16(half_attn ? n * n : 1);
    Buffer<std::uint16_t> x16(n * e), act16(n * f);
    Buffer<float> gate(n * f), up(n * f);
    const std::size_t head_batch = half_attn ? 1 : HeadBatch(n);
    Buffer<float> scores(head_batch * n * n);
    double t_proj = 0, t_attn = 0, t_ffn = 0, t_score = 0, t_soft = 0, t_val = 0;
    auto t_last = std::chrono::steady_clock::now();
    const auto lap = [&](double* into) {
      if (!profile)
        return;
      VIS_HIP(hipStreamSynchronize(stream));
      const auto now = std::chrono::steady_clock::now();
      *into += std::chrono::duration<double>(now - t_last).count();
      t_last = now;
    };

    GemmF32(patch_w.p, patches.p, tmp.p, n, e, patch_len);
    const dim3 per_row(static_cast<unsigned>(n));
    hipLaunchKernelGGL(RmsNormKernel, per_row, block, 0, stream, tmp.p, pre_ln.p,
                       x.p, static_cast<int>(n), embd, eps);
    Trace("pre_ln", x.p, n * e);
    int il = 0;
    const float scale = 1.0F / std::sqrt(static_cast<float>(d_head));
    const float one = 1.0F, zero = 0.0F;
    const std::size_t pairs = n * e / 2;
    for (const Layer& l : layers) {
      hipLaunchKernelGGL(RmsNormKernel, per_row, block, 0, stream, x.p, l.ln1.p,
                         nx.p, static_cast<int>(n), embd, eps);
      Gemm(l.q, nx.p, x16.p, q.p, n, e, e);
      if (il == 0)
        Trace("Qcur-0", q.p, n * e);
      Gemm(l.k, nx.p, x16.p, k.p, n, e, e, true);
      Gemm(l.v, nx.p, x16.p, v.p, n, e, e, true);
      lap(&t_proj);
      const std::size_t head_span = n * static_cast<std::size_t>(d_head);
      if (half_attn) {
        hipLaunchKernelGGL(SplitHeadsHalfKernel, launch1(pairs), block, 0, stream,
                           q.p, qh16.p, static_cast<int>(n), heads, d_head, px, 1,
                           0, freq_base);
        hipLaunchKernelGGL(SplitHeadsHalfKernel, launch1(pairs), block, 0, stream,
                           k.p, kh16.p, static_cast<int>(n), heads, d_head, px, 1,
                           0, freq_base);
        hipLaunchKernelGGL(SplitHeadsHalfKernel, launch1(pairs), block, 0, stream,
                           v.p, vt16.p, static_cast<int>(n), heads, d_head, px, 0,
                           1, freq_base);
        const float gain = 1024.0F;
        for (std::size_t h = 0; h < static_cast<std::size_t>(heads); ++h) {
          // scores[q][key] = q . key, then out[q] = sum of p[q][key] value[key].
          if (!lt.RunF16(kh16.p + h * head_span, qh16.p + h * head_span, scores.p,
                         n, n, static_cast<std::size_t>(d_head), 1.0F, stream))
            throw std::runtime_error("vision: hipBLASLt has no half-float plan "
                                     "for the attention scores");
          lap(&t_score);
          hipLaunchKernelGGL(SoftmaxHalfKernel, dim3(static_cast<unsigned>(n)),
                             block, 0, stream, scores.p, p16.p, n,
                             static_cast<int>(n), scale, gain);
          lap(&t_soft);
          if (!lt.RunF16(vt16.p + h * head_span, p16.p, oh.p + h * head_span, n,
                         static_cast<std::size_t>(d_head), n, 1.0F / gain, stream))
            throw std::runtime_error("vision: hipBLASLt has no half-float plan "
                                     "for the attention values");
          lap(&t_val);
        }
      } else {
      hipLaunchKernelGGL(SplitHeadsKernel, launch1(pairs), block, 0, stream, q.p,
                         qh.p, static_cast<int>(n), heads, d_head, px, 1, freq_base);
      hipLaunchKernelGGL(SplitHeadsKernel, launch1(pairs), block, 0, stream, k.p,
                         kh.p, static_cast<int>(n), heads, d_head, px, 1, freq_base);
      hipLaunchKernelGGL(SplitHeadsKernel, launch1(pairs), block, 0, stream, v.p,
                         vh.p, static_cast<int>(n), heads, d_head, px, 0, freq_base);
      for (std::size_t h0 = 0; h0 < static_cast<std::size_t>(heads); h0 += head_batch) {
        const int count = static_cast<int>(
            std::min<std::size_t>(head_batch, static_cast<std::size_t>(heads) - h0));
        // scores[q][key] = q . key: column-major K^T Q with tokens as columns.
        CheckBlas(hipblasSgemmStridedBatched(
                      blas, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(n),
                      static_cast<int>(n), d_head, &one, kh.p + h0 * head_span,
                      d_head, static_cast<long long>(head_span),
                      qh.p + h0 * head_span, d_head,
                      static_cast<long long>(head_span), &zero, scores.p,
                      static_cast<int>(n), static_cast<long long>(n * n), count),
                  "scores");
        hipLaunchKernelGGL(SoftmaxKernel,
                           dim3(static_cast<unsigned>(static_cast<std::size_t>(count) * n)),
                           block, 0, stream, scores.p,
                           static_cast<std::size_t>(count) * n, static_cast<int>(n),
                           scale);
        // out[q] = sum over keys of p[q][key] * value[key].
        CheckBlas(hipblasSgemmStridedBatched(
                      blas, HIPBLAS_OP_N, HIPBLAS_OP_N, d_head, static_cast<int>(n),
                      static_cast<int>(n), &one, vh.p + h0 * head_span, d_head,
                      static_cast<long long>(head_span), scores.p,
                      static_cast<int>(n), static_cast<long long>(n * n), &zero,
                      oh.p + h0 * head_span, d_head,
                      static_cast<long long>(head_span), count),
                  "values");
      }
      }
      lap(&t_attn);
      hipLaunchKernelGGL(MergeHeadsKernel, launch1(n * e), block, 0, stream, oh.p,
                         nx.p, static_cast<int>(n), heads, d_head);
      Gemm(l.out, nx.p, x16.p, tmp.p, n, e, e);
      if (il == 0)
        Trace("attn_out-0", tmp.p, n * e);
      hipLaunchKernelGGL(AddKernel, launch1(n * e), block, 0, stream, x.p, tmp.p,
                         n * e);
      hipLaunchKernelGGL(RmsNormKernel, per_row, block, 0, stream, x.p, l.ln2.p,
                         nx.p, static_cast<int>(n), embd, eps);
      Gemm(l.gate, nx.p, x16.p, gate.p, n, f, e);
      Gemm(l.up, nx.p, x16.p, up.p, n, f, e, true);
      hipLaunchKernelGGL(SwigluKernel, launch1(n * f), block, 0, stream, gate.p,
                         up.p, n * f);
      Gemm(l.down, gate.p, act16.p, tmp.p, n, e, f);
      if (il == 0)
        Trace("ffn_out-0", tmp.p, n * e);
      hipLaunchKernelGGL(AddKernel, launch1(n * e), block, 0, stream, x.p, tmp.p,
                         n * e);
      Trace("layer_out-" + std::to_string(il), x.p, n * e);
      lap(&t_ffn);
      ++il;
    }

    // Patch merger and projector.
    const int merge = rules.merge;
    const int tx = plan.tokens_x, ty = plan.tokens_y;
    const std::size_t tokens = static_cast<std::size_t>(tx) * ty;
    const std::size_t wide_row = e * static_cast<std::size_t>(merge) * merge;
    const std::size_t p = static_cast<std::size_t>(proj);
    hipLaunchKernelGGL(RmsNormKernel, per_row, block, 0, stream, x.p,
                       input_norm.p, tmp.p, static_cast<int>(n), embd, eps);
    Buffer<float> unfolded(tokens * wide_row), merged(tokens * e),
        hidden(tokens * p), projected(tokens * p);
    Buffer<std::uint16_t> m16(tokens * std::max(e, p));
    hipLaunchKernelGGL(UnfoldKernel, launch1(tokens * wide_row), block, 0, stream,
                       tmp.p, unfolded.p, px, tx, static_cast<int>(tokens), embd,
                       merge);
    GemmF32(merger.p, unfolded.p, merged.p, tokens, e, wide_row);
    Gemm(mm1, merged.p, m16.p, hidden.p, tokens, p, e);
    hipLaunchKernelGGL(GeluKernel, launch1(tokens * p), block, 0, stream,
                       hidden.p, tokens * p, tanh_gelu ? 1 : 0);
    Gemm(mm2, hidden.p, m16.p, projected.p, tokens, p, p);

    const std::size_t n_rows = tokens + static_cast<std::size_t>(ty) - 1;
    VIS_HIP(hipMalloc(reinterpret_cast<void**>(&out_rows->data_),
                      n_rows * p * sizeof(float)));
    out_rows->rows_ = n_rows;
    out_rows->width_ = p;
    std::shared_ptr<const ImageRows> result(out_rows);
    hipLaunchKernelGGL(ArrangeKernel, launch1(n_rows * p), block, 0, stream,
                       projected.p, img_break.p, out_rows->data_, tx, ty,
                       static_cast<int>(p));
    VIS_HIP(hipStreamSynchronize(stream));
    if (profile)
      std::fprintf(stderr, "[nano vision profile] %zu patches: projections %.3f s, "
                   "attention %.3f s (scores %.3f, softmax %.3f, values %.3f), out+ffn %.3f s\n",
                   n, t_proj, t_attn + t_score + t_soft + t_val, t_score, t_soft, t_val, t_ffn);
    return result;
  }
};

Encoder::Encoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Encoder::~Encoder() = default;

std::unique_ptr<Encoder> Encoder::Load(const std::string& path,
                                       std::string* error) {
  try {
    std::string why;
    const auto reader = core::GgufReader::OpenFile(path, &why);
    if (!reader)
      throw std::runtime_error("cannot open " + path + ": " + why);
    auto impl = std::make_unique<Impl>();
    impl->Load(*reader);
    return std::unique_ptr<Encoder>(new Encoder(std::move(impl)));
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return nullptr;
  }
}

const ImageRules& Encoder::rules() const noexcept { return impl_->rules; }
std::size_t Encoder::width() const noexcept {
  return static_cast<std::size_t>(impl_->proj);
}
std::size_t Encoder::weight_bytes() const noexcept { return impl_->weight_bytes; }
std::size_t Encoder::ScratchBytes(const ImagePlan& plan) const noexcept {
  return impl_->Scratch(plan);
}

std::shared_ptr<const ImageRows> Encoder::Encode(const ImagePlan& plan,
                                                 std::span<const float> pixels) {
  return impl_->Encode(plan, pixels, new ImageRows());
}

void Encoder::CopyOut(const ImageRows& rows, std::vector<float>* out) const {
  out->resize(rows.rows() * rows.width());
  VIS_HIP(hipMemcpy(out->data(), rows.data(), out->size() * sizeof(float),
                    hipMemcpyDeviceToHost));
}

}  // namespace gufo::models::mistral5_nano::vision
