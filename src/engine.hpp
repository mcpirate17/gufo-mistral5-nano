#ifndef MISTRAL5_NANO_ENGINE_HPP_
#define MISTRAL5_NANO_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "model.hpp"

namespace gufo::models::mistral5_nano {

struct EngineOptions {
  /// Tokens a session may hold, up to the model's context length.
  std::uint32_t max_context{2048};
  /// Keys a token attends to at most; zero keeps the model's indexer top-k.
  /// Smaller values are for tests of the indexer on short prompts.
  std::uint32_t indexer_top_k{0};
  /// Tokens one forward pass processes at a time.
  std::uint32_t chunk_tokens{128};
  bool verbose{false};
};

/// Called after each trunk layer with the residual streams of the tokens of
/// the current chunk, laid out [token][stream][embedding].
using LayerObserver = std::function<void(
    int layer, std::size_t first_token, std::size_t tokens,
    std::span<const float> streams)>;

/// The GPU engine: weights on the device and one forward pass that serves both
/// prompt processing and token-by-token decoding. Path::kExact agrees with
/// tools/reference/nano_ref.py to float rounding; Path::kBatched trades that
/// for speed on prompts.
class Engine {
public:
  struct Impl;
  /// Recurrent state, KV cache and position of one token sequence.
  class Session {
  public:
    ~Session();
    struct State;
    explicit Session(std::unique_ptr<State> state);
    std::unique_ptr<State> state;
  };

  /// Uploads the trunk's weights. Empty with `*error` set on failure. The
  /// layout's mapping is only read during this call.
  [[nodiscard]] static std::unique_ptr<Engine> Create(
      const ModelLayout& layout, const EngineOptions& options,
      std::string* error);
  ~Engine();

  /// How a forward pass multiplies by the quantized matrices.
  enum class Path {
    /// Float activations throughout; follows tools/reference/nano_ref.py to
    /// float rounding. Used for decoding.
    kExact,
    /// Activations quantized to 8 bits per 32-value block and multiplied in
    /// batches padded to a multiple of 16 tokens, the routed experts included.
    /// A token's result does not depend on the chunking, but differs from
    /// kExact by the quantization.
    kBatched,
  };

  [[nodiscard]] std::unique_ptr<Session> NewSession() const;
  void Reset(Session& session) const;
  [[nodiscard]] std::size_t Position(const Session& session) const;

  /// Input rows that replace token embeddings: `count` device rows of the
  /// model's width at `rows` stand in for tokens[first, first + count). The
  /// tokens there are placeholders and still have to be in the vocabulary.
  struct InputRows {
    std::size_t first{0};
    std::size_t count{0};
    const float* rows{nullptr};
  };

  /// Appends `tokens` to the session and returns logits: one row for the last
  /// token, or one row per token with `all_logits`. `inputs` (image rows) must
  /// be sorted, disjoint and inside `tokens`. Throws std::runtime_error on a
  /// device failure, a token outside the vocabulary or a full context.
  void Forward(Session& session, std::span<const std::uint32_t> tokens,
               bool all_logits, std::vector<float>* logits,
               const LayerObserver* observer = nullptr,
               Path path = Path::kExact,
               std::span<const InputRows> inputs = {}) const;
  /// Width of an input row.
  [[nodiscard]] std::size_t Width() const;

  /// A session's device buffers, for checkpoints. Row buffers hold one row per
  /// token and are valid up to the session's position; recurrent blocks are
  /// valid as a whole, at that position only.
  struct SessionBuffers {
    struct Rows {
      void* data{nullptr};
      std::size_t row_bytes{0};
    };
    struct Block {
      void* data{nullptr};
      std::size_t bytes{0};
    };
    /// Attention layers in order, each: keys, values, indexer keys.
    std::vector<Rows> rows;
    /// Delta-net layers in order, each: convolution history, state.
    std::vector<Block> recurrent;
  };
  [[nodiscard]] SessionBuffers Buffers(Session& session) const;
  /// Declares the buffers hold the state after `position` tokens.
  void SetPosition(Session& session, std::size_t position) const;
  /// Waits for the device.
  void Synchronize() const;
  /// Copies between host memory and a session buffer, in either direction,
  /// and waits for the copy.
  void CopyBytes(void* destination, const void* source, std::size_t bytes) const;
  /// Device memory free right now, or zero when it cannot be queried.
  [[nodiscard]] static std::size_t FreeDeviceBytes();
  /// Device bytes one session holds.
  [[nodiscard]] std::size_t session_bytes() const;
  /// Keys a token attends to at most.
  [[nodiscard]] std::uint32_t attention_window() const;

  [[nodiscard]] const NanoConfig& config() const;
  [[nodiscard]] std::uint32_t max_context() const;
  /// Device bytes held by the weights.
  [[nodiscard]] std::size_t weight_bytes() const;

private:
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_ENGINE_HPP_
