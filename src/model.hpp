#ifndef MISTRAL5_NANO_MODEL_HPP_
#define MISTRAL5_NANO_MODEL_HPP_

#include <gufo/ext/gguf_reader.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::mistral5_nano {

/// GGML storage type of the routed expert tensors. Core's `GgmlType` does not
/// name it, so the reader reports those tensors unsized.
inline constexpr std::uint16_t kGgmlTypeMxfp4 = 39;
/// One MXFP4 block: a shared exponent byte and 32 packed 4-bit values.
inline constexpr std::size_t kMxfp4BlockElements = 32;
inline constexpr std::size_t kMxfp4BlockBytes = 17;

/// Token mixer of a layer.
enum class MixerKind : std::uint8_t {
  kAttention,  // multi-query attention with a lightning indexer
  kDeltaNet,   // gated delta net (recurrent)
};

/// Feed-forward block of a layer.
enum class FfnKind : std::uint8_t {
  kNone,
  kDense,  // full-width ReLU^2 MLP
  kMoe,    // latent routed experts plus one shared full-width expert
};

[[nodiscard]] std::string_view ToString(MixerKind kind) noexcept;
[[nodiscard]] std::string_view ToString(FfnKind kind) noexcept;

struct LayerSpec {
  MixerKind mixer{MixerKind::kDeltaNet};
  FfnKind ffn{FfnKind::kNone};
  /// Next-token-prediction (MTP) layer: follows the trunk, carries the
  /// `nextn.*` tensors and no hyper-connection tensors.
  bool mtp{false};
  /// Width of the dense MLP, or of one expert's hidden layer; 0 for kNone.
  std::uint32_t ffn_length{0};
};

/// Ids of the tokens the runtime addresses by role.
struct TokenIds {
  std::uint32_t bos{0};
  std::uint32_t eos{0};
  std::uint32_t unknown{0};
  std::uint32_t padding{0};
  std::uint32_t inst_begin{0};          // [INST]
  std::uint32_t inst_end{0};            // [/INST]
  std::uint32_t system_begin{0};        // [SYSTEM_PROMPT]
  std::uint32_t system_end{0};          // [/SYSTEM_PROMPT]
  std::uint32_t available_tools_begin{0};
  std::uint32_t available_tools_end{0};
  std::uint32_t tool_results_begin{0};
  std::uint32_t tool_results_end{0};
  std::uint32_t tool_calls{0};          // [TOOL_CALLS]
  std::uint32_t tool_content{0};        // [TOOL_CONTENT]
  std::uint32_t args{0};                // [ARGS]
  std::uint32_t call_id{0};             // [CALL_ID]
  std::uint32_t think_begin{0};         // [THINK]
  std::uint32_t think_end{0};           // [/THINK]
  std::uint32_t model_settings_begin{0};
  std::uint32_t model_settings_end{0};
  std::uint32_t image{0};               // [IMG]
  std::uint32_t image_break{0};
  std::uint32_t image_end{0};
};

/// Hyperparameters read from the `nemochonk.*` and `tokenizer.*` metadata.
struct NanoConfig {
  std::uint32_t block_count{0};  // trunk + MTP layers
  std::uint32_t trunk_layers{0};
  std::uint32_t mtp_layers{0};
  std::uint32_t context_length{0};
  std::uint32_t embedding_length{0};
  std::uint32_t vocab_size{0};
  std::uint32_t stream_count{0};  // hyper-connection residual streams
  float rms_norm_epsilon{0.0F};
  float layer_norm_epsilon{0.0F};  // indexer LayerNorms

  // Attention layers.
  std::uint32_t head_count{0};
  std::uint32_t key_length{0};
  std::uint32_t value_length{0};
  std::uint32_t indexer_head_count{0};
  std::uint32_t indexer_key_length{0};
  std::uint32_t indexer_top_k{0};

  // Gated delta net layers.
  std::uint32_t ssm_group_count{0};
  std::uint32_t ssm_state_size{0};  // key width per group
  std::uint32_t ssm_inner_size{0};  // value width summed over groups
  std::uint32_t ssm_conv_kernel{0};
  /// State updates per token, derived from the tensor shapes.
  std::uint32_t ssm_update_count{0};

  // Routed experts.
  std::uint32_t expert_count{0};
  std::uint32_t expert_used_count{0};
  std::uint32_t expert_shared_count{0};
  std::uint32_t moe_latent_size{0};
  float expert_weights_scale{0.0F};
  bool expert_weights_norm{false};
  std::uint32_t expert_gating_func{0};  // 2 = sigmoid
  std::string router_bias_space;

  std::vector<LayerSpec> layers;  // block_count entries
  /// KV heads per layer; 0 on gated delta net layers.
  std::vector<std::uint32_t> head_count_kv;

  std::string tokenizer_model;
  std::string tokenizer_pre;
  bool add_bos{false};
  bool add_eos{false};
  TokenIds tokens;
};

/// One tensor the forward pass reads, validated against the config.
struct TensorEntry {
  std::string name;
  std::vector<std::uint64_t> shape;  // GGUF order, trailing 1s stripped
  std::uint16_t type{0};             // raw GGML type id
  std::uint64_t elements{0};
  std::size_t size_bytes{0};  // encoded bytes, without alignment padding
  const void* data{nullptr};  // borrowed from the reader's mapping
  int layer{-1};              // -1 for model-level tensors
};

/// The validated description of a `nemochonk` GGUF. Borrows the reader's
/// mapping: the reader must outlive it.
struct ModelLayout {
  NanoConfig config;
  std::vector<TensorEntry> tensors;
  std::unordered_map<std::string, std::size_t> index;
  /// Tensors in the file the forward pass does not read.
  std::vector<std::string> unclaimed;

  [[nodiscard]] const TensorEntry* Find(std::string_view name) const;
  [[nodiscard]] const TensorEntry* Find(int layer,
                                        std::string_view suffix) const;
};

[[nodiscard]] std::string_view GgmlTypeName(std::uint16_t type) noexcept;

/// Encoded bytes of `elements` values of `type`, MXFP4 included; 0 when the
/// type is unsupported or the count is not block aligned.
[[nodiscard]] std::size_t TensorBytes(std::uint16_t type,
                                      std::uint64_t elements) noexcept;

/// Reads and validates the hyperparameters. Empty with `*error` set on a
/// missing or inconsistent key.
[[nodiscard]] std::optional<NanoConfig> ReadConfig(
    const core::GgufReader& reader, std::string* error);

/// Reads the config and binds every tensor the forward pass needs, checking
/// its shape, storage type and extent. Empty with `*error` naming the first
/// missing or malformed tensor. The reader must have been opened with
/// `allow_unsized_tensors`.
[[nodiscard]] std::optional<ModelLayout> LoadLayout(
    const core::GgufReader& reader, std::string* error);

}  // namespace gufo::models::mistral5_nano

#endif  // MISTRAL5_NANO_MODEL_HPP_
