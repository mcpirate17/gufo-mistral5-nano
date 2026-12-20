// Row-dot microbenchmark for quantized matrix-vector products (no model needed).
#ifndef MISTRAL5_NANO_GEMV_BENCH_HPP_
#define MISTRAL5_NANO_GEMV_BENCH_HPP_
namespace gufo::models::mistral5_nano {
/// Times row-dot kernels over `gib` GiB of random Q4_K (and Q6_K) rows of
/// `cols` columns and prints GB/s and how far each variant's sums are from
/// Gufo's. Returns 0.
int GemvBench(double gib, int cols);
/// Times the prefill indexer-score kernels for `n_tokens` tokens after `past`
/// keys and checks the variants against the engine's. Returns 0.
int IndexBench(int past, int n_tokens);
}
#endif
