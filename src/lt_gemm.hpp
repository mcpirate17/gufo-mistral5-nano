// Copied from Gufo (MIT), src/models/deepseek41flash/vision/lt_gemm.{hpp,hip}, with the
// namespace changed.
// Cached hipBLASLt BF16 GEMM plans for the vision encoder: the heuristic path
// of Gufo's Qwen HipblasLtGemm (src/families/qwen/kernels/hipblaslt_gemm.hip),
// with the same rank selection and no plan database, tuning or telemetry.
#ifndef MISTRAL5_NANO_LT_GEMM_HPP_
#define MISTRAL5_NANO_LT_GEMM_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <memory>

namespace gufo::models::mistral5_nano::vision {

class LtGemm {
public:
  LtGemm();
  ~LtGemm();
  LtGemm(const LtGemm&) = delete;
  LtGemm& operator=(const LtGemm&) = delete;

  /// Computes Y[B, M] = X_bf16[B, K] * A_bf16[M, K]^T. False when hipBLASLt has
  /// no supported plan; the caller falls back to hipBLAS.
  [[nodiscard]] bool RunBf16(const void* a_bf16, const void* x_bf16, float* y,
                             std::size_t batch_size, std::size_t m,
                             std::size_t k, hipStream_t stream);

  /// Y[B, M] = alpha * X[B, K] * A[M, K]^T with both inputs IEEE half floats
  /// and float sums (the encoder's attention products). False when hipBLASLt
  /// has no supported plan.
  [[nodiscard]] bool RunF16(const void* a_f16, const void* x_f16, float* y,
                            std::size_t batch_size, std::size_t m,
                            std::size_t k, float alpha, hipStream_t stream);

private:
  [[nodiscard]] bool Run(const void* a, const void* x, float* y,
                         std::size_t batch_size, std::size_t m, std::size_t k,
                         float alpha, int half, hipStream_t stream);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::mistral5_nano::vision

#endif  // MISTRAL5_NANO_LT_GEMM_HPP_
