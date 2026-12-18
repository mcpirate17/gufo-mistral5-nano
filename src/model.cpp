#include "model.hpp"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <unordered_set>
#include <utility>
#include <variant>

namespace gufo::models::mistral5_nano {
namespace {

constexpr std::string_view kPrefix = "mistral5-nano: ";

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::string(kPrefix) + std::move(message);
  }
  return false;
}

std::string ShapeText(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      text += ", ";
    }
    text += std::to_string(shape[i]);
  }
  return text + "]";
}

bool ReadU32(const core::GgufReader& reader, std::string_view key,
             std::uint32_t* out, std::string* error) {
  const auto value = reader.GetMetadataUint32(key);
  if (!value) {
    return Fail(error, "missing or non-integer metadata " + std::string(key));
  }
  *out = *value;
  return true;
}

bool ReadPositiveU32(const core::GgufReader& reader, std::string_view key,
                     std::uint32_t* out, std::string* error) {
  if (!ReadU32(reader, key, out, error)) {
    return false;
  }
  if (*out == 0) {
    return Fail(error, "metadata " + std::string(key) + " is zero");
  }
  return true;
}

bool ReadF32(const core::GgufReader& reader, std::string_view key, float* out,
             std::string* error) {
  const auto value = reader.GetMetadataFloat32(key);
  if (!value) {
    return Fail(error, "missing or non-float metadata " + std::string(key));
  }
  *out = *value;
  return true;
}

bool ReadBool(const core::GgufReader& reader, std::string_view key, bool* out,
              std::string* error) {
  const auto value = reader.GetMetadataBool(key);
  if (!value) {
    return Fail(error, "missing or non-bool metadata " + std::string(key));
  }
  *out = *value;
  return true;
}

bool ReadString(const core::GgufReader& reader, std::string_view key,
                std::string* out, std::string* error) {
  const auto value = reader.GetMetadataString(key);
  if (!value) {
    return Fail(error, "missing or non-string metadata " + std::string(key));
  }
  *out = std::string(*value);
  return true;
}

/// A per-layer integer array of exactly `count` non-negative entries.
bool ReadLayerArray(const core::GgufReader& reader, std::string_view key,
                    std::size_t count, std::vector<std::uint32_t>* out,
                    std::string* error) {
  const auto* entry = reader.FindMetadata(key);
  if (entry == nullptr) {
    return Fail(error, "missing metadata " + std::string(key));
  }
  out->clear();
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint32_t>::max();
  if (const auto* values =
          std::get_if<std::vector<std::uint64_t>>(&entry->value)) {
    for (const auto value : *values) {
      if (value > kMax) {
        return Fail(error, "metadata " + std::string(key) + " out of range");
      }
      out->push_back(static_cast<std::uint32_t>(value));
    }
  } else if (const auto* values =
                 std::get_if<std::vector<std::int64_t>>(&entry->value)) {
    for (const auto value : *values) {
      if (value < 0 || static_cast<std::uint64_t>(value) > kMax) {
        return Fail(error, "metadata " + std::string(key) + " out of range");
      }
      out->push_back(static_cast<std::uint32_t>(value));
    }
  } else {
    return Fail(error,
                "metadata " + std::string(key) + " is not an integer array");
  }
  if (out->size() != count) {
    return Fail(error, "metadata " + std::string(key) + " has " +
                           std::to_string(out->size()) + " entries, expected " +
                           std::to_string(count));
  }
  return true;
}

bool ReadTokens(const core::GgufReader& reader, NanoConfig* config,
                std::string* error) {
  TokenIds& ids = config->tokens;
  if (!ReadU32(reader, "tokenizer.ggml.bos_token_id", &ids.bos, error) ||
      !ReadU32(reader, "tokenizer.ggml.eos_token_id", &ids.eos, error) ||
      !ReadU32(reader, "tokenizer.ggml.unknown_token_id", &ids.unknown,
               error) ||
      !ReadU32(reader, "tokenizer.ggml.padding_token_id", &ids.padding,
               error)) {
    return false;
  }
  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  if (tokens.size() != config->vocab_size) {
    return Fail(error,
                "tokenizer.ggml.tokens has " + std::to_string(tokens.size()) +
                    " entries, vocab_size is " +
                    std::to_string(config->vocab_size));
  }
  for (const auto id : {ids.bos, ids.eos, ids.unknown, ids.padding}) {
    if (id >= tokens.size()) {
      return Fail(error, "special token id " + std::to_string(id) +
                             " is outside the vocabulary");
    }
  }
  const std::pair<std::string_view, std::uint32_t*> named[] = {
      {"[INST]", &ids.inst_begin},
      {"[/INST]", &ids.inst_end},
      {"[SYSTEM_PROMPT]", &ids.system_begin},
      {"[/SYSTEM_PROMPT]", &ids.system_end},
      {"[AVAILABLE_TOOLS]", &ids.available_tools_begin},
      {"[/AVAILABLE_TOOLS]", &ids.available_tools_end},
      {"[TOOL_RESULTS]", &ids.tool_results_begin},
      {"[/TOOL_RESULTS]", &ids.tool_results_end},
      {"[TOOL_CALLS]", &ids.tool_calls},
      {"[TOOL_CONTENT]", &ids.tool_content},
      {"[ARGS]", &ids.args},
      {"[CALL_ID]", &ids.call_id},
      {"[THINK]", &ids.think_begin},
      {"[/THINK]", &ids.think_end},
      {"[MODEL_SETTINGS]", &ids.model_settings_begin},
      {"[/MODEL_SETTINGS]", &ids.model_settings_end},
      {"[IMG]", &ids.image},
      {"[IMG_BREAK]", &ids.image_break},
      {"[IMG_END]", &ids.image_end},
  };
  // Control tokens sit at the start of the vocabulary; scan a bounded prefix.
  const std::size_t scan = std::min<std::size_t>(tokens.size(), 1000);
  for (const auto& [text, slot] : named) {
    const auto begin = tokens.begin();
    const auto found = std::find(begin, begin + static_cast<long>(scan), text);
    if (found == begin + static_cast<long>(scan)) {
      return Fail(error,
                  "control token " + std::string(text) + " not in vocabulary");
    }
    *slot = static_cast<std::uint32_t>(found - begin);
  }
  return true;
}

/// Strips trailing 1s: the file pads every tensor to four dimensions.
std::vector<std::uint64_t> Squeeze(std::vector<std::uint64_t> shape) {
  while (shape.size() > 1 && shape.back() == 1) {
    shape.pop_back();
  }
  return shape;
}

bool IsFloatType(std::uint16_t type) {
  return type == static_cast<std::uint16_t>(core::GgmlType::kF32) ||
         type == static_cast<std::uint16_t>(core::GgmlType::kF16) ||
         type == static_cast<std::uint16_t>(core::GgmlType::kBF16);
}

class Binder {
public:
  Binder(const core::GgufReader& reader, ModelLayout* layout,
         std::string* error)
      : reader_(reader), layout_(layout), error_(error) {}

  /// Binds `name`, which must have exactly `shape`. `float_only` rejects
  /// quantized storage (norm weights, biases and other small vectors).
  bool Bind(int layer, const std::string& name,
            std::vector<std::uint64_t> shape, bool float_only = false) {
    const auto* info = reader_.FindTensor(name);
    if (info == nullptr) {
      return Fail(error_, "missing tensor " + name + " (expected shape " +
                              ShapeText(shape) + ")");
    }
    auto found = Squeeze(info->dimensions);
    if (found != Squeeze(shape)) {
      return Fail(error_, "tensor " + name + ": expected shape " +
                              ShapeText(Squeeze(shape)) + ", found " +
                              ShapeText(found));
    }
    const auto type = static_cast<std::uint16_t>(info->type);
    const std::uint64_t elements = info->ElementCount();
    const std::size_t bytes = TensorBytes(type, elements);
    if (bytes == 0) {
      return Fail(error_, "tensor " + name + ": unsupported storage type " +
                              std::string(GgmlTypeName(type)) + " (" +
                              std::to_string(type) + ") for " +
                              std::to_string(elements) + " elements");
    }
    if (float_only && !IsFloatType(type)) {
      return Fail(error_, "tensor " + name + ": expected float storage, found " +
                              std::string(GgmlTypeName(type)));
    }
    // Sized tensors carry core's own byte count. Unsized ones carry the bytes
    // the file reserves, which include alignment padding.
    const bool extent_ok = info->sized
                               ? info->size_bytes == bytes
                               : info->size_bytes >= bytes &&
                                     info->size_bytes - bytes <
                                         reader_.GetAlignment();
    if (!extent_ok || info->data == nullptr) {
      return Fail(error_, "tensor " + name + ": " + std::to_string(bytes) +
                              " encoded bytes do not match the " +
                              std::to_string(info->size_bytes) +
                              " bytes in the file");
    }
    if (!layout_->index.emplace(name, layout_->tensors.size()).second) {
      return Fail(error_, "tensor " + name + " bound twice");
    }
    layout_->tensors.push_back({.name = name,
                                .shape = std::move(found),
                                .type = type,
                                .elements = elements,
                                .size_bytes = bytes,
                                .data = info->data,
                                .layer = layer});
    return true;
  }

  bool BindLayer(int layer, std::string_view suffix,
                 std::vector<std::uint64_t> shape, bool float_only = false) {
    return Bind(layer,
                "blk." + std::to_string(layer) + "." + std::string(suffix),
                std::move(shape), float_only);
  }

private:
  const core::GgufReader& reader_;
  ModelLayout* layout_;
  std::string* error_;
};

/// The gated delta net's update count is not in the metadata: `ssm_beta`
/// holds one gate per group and update.
bool DeriveUpdateCount(const core::GgufReader& reader, NanoConfig* config,
                       std::string* error) {
  for (std::size_t i = 0; i < config->layers.size(); ++i) {
    if (config->layers[i].mixer != MixerKind::kDeltaNet) {
      continue;
    }
    const std::string name = "blk." + std::to_string(i) + ".ssm_beta.weight";
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      return Fail(error, "missing tensor " + name);
    }
    const auto shape = Squeeze(info->dimensions);
    if (shape.size() != 2 || shape[1] == 0 ||
        shape[1] % config->ssm_group_count != 0) {
      return Fail(error, "tensor " + name + ": shape " + ShapeText(shape) +
                             " is not [embedding, groups * updates]");
    }
    config->ssm_update_count =
        static_cast<std::uint32_t>(shape[1] / config->ssm_group_count);
    return true;
  }
  return true;  // no gated delta net layers
}

bool BindModel(const core::GgufReader& reader, ModelLayout* layout,
               std::string* error) {
  const NanoConfig& c = layout->config;
  Binder b(reader, layout, error);
  const std::uint64_t d = c.embedding_length;
  const std::uint64_t streams = c.stream_count;

  if (!b.Bind(-1, "token_embd.weight", {d, c.vocab_size}) ||
      !b.Bind(-1, "output_norm.weight", {d}, true) ||
      !b.Bind(-1, "output.weight", {d, c.vocab_size}) ||
      !b.Bind(-1, "hc_head_read.weight", {streams}, true)) {
    return false;
  }

  const std::uint64_t groups = c.ssm_group_count;
  const std::uint64_t updates = c.ssm_update_count;
  const std::uint64_t gdn_q = groups * c.ssm_state_size;
  const std::uint64_t gdn_k = gdn_q * updates;
  const std::uint64_t gdn_v = std::uint64_t{c.ssm_inner_size} * updates;
  const std::uint64_t experts = c.expert_count;
  const std::uint64_t latent = c.moe_latent_size;

  for (int i = 0; i < static_cast<int>(c.layers.size()); ++i) {
    const LayerSpec& layer = c.layers[static_cast<std::size_t>(i)];
    if (!b.BindLayer(i, "attn_norm.weight", {d}, true)) {
      return false;
    }
    if (layer.mixer == MixerKind::kAttention) {
      const std::uint64_t kv = c.head_count_kv[static_cast<std::size_t>(i)];
      const std::uint64_t index_key = c.indexer_key_length;
      if (!b.BindLayer(i, "attn_q.weight", {d, c.head_count * c.key_length}) ||
          !b.BindLayer(i, "attn_k.weight", {d, kv * c.key_length}) ||
          !b.BindLayer(i, "attn_v.weight", {d, kv * c.value_length}) ||
          !b.BindLayer(i, "attn_output.weight",
                       {std::uint64_t{c.head_count} * c.value_length, d}) ||
          !b.BindLayer(i, "indexer.attn_q_b.weight",
                       {d, c.indexer_head_count * index_key}) ||
          !b.BindLayer(i, "indexer.attn_k.weight", {d, index_key}) ||
          !b.BindLayer(i, "indexer.proj.weight", {d, c.indexer_head_count}) ||
          !b.BindLayer(i, "indexer.q_norm.weight", {d}, true) ||
          !b.BindLayer(i, "indexer.q_norm.bias", {d}, true) ||
          !b.BindLayer(i, "indexer.k_norm.weight", {index_key}, true) ||
          !b.BindLayer(i, "indexer.k_norm.bias", {index_key}, true)) {
        return false;
      }
    } else {
      if (!b.BindLayer(i, "attn_q.weight", {d, gdn_q}) ||
          !b.BindLayer(i, "attn_k.weight", {d, gdn_k}) ||
          !b.BindLayer(i, "attn_v.weight", {d, gdn_v}) ||
          !b.BindLayer(i, "attn_gate.weight", {d, c.ssm_inner_size}) ||
          !b.BindLayer(i, "attn_output.weight", {c.ssm_inner_size, d}) ||
          !b.BindLayer(i, "ssm_conv1d.weight",
                       {c.ssm_conv_kernel, gdn_q + gdn_k + gdn_v}, true) ||
          !b.BindLayer(i, "ssm_alpha.weight", {d, groups}) ||
          !b.BindLayer(i, "ssm_beta.weight", {d, groups * updates}) ||
          !b.BindLayer(i, "ssm_a.weight", {groups}, true) ||
          !b.BindLayer(i, "ssm_dt.bias", {groups}, true) ||
          !b.BindLayer(i, "ssm_norm.weight", {c.ssm_inner_size}, true)) {
        return false;
      }
    }

    if (layer.ffn == FfnKind::kDense) {
      if (!b.BindLayer(i, "ffn_norm.weight", {d}, true) ||
          !b.BindLayer(i, "ffn_up.weight", {d, layer.ffn_length}) ||
          !b.BindLayer(i, "ffn_down.weight", {layer.ffn_length, d})) {
        return false;
      }
    } else if (layer.ffn == FfnKind::kMoe) {
      const std::uint64_t hidden = layer.ffn_length;
      if (!b.BindLayer(i, "ffn_norm.weight", {d}, true) ||
          !b.BindLayer(i, "ffn_pre_exp_norm.weight", {d}, true) ||
          !b.BindLayer(i, "ffn_gate_inp.weight", {d, experts}) ||
          !b.BindLayer(i, "exp_probs_b.bias", {experts}, true) ||
          !b.BindLayer(i, "ffn_latent_down.weight", {d, latent}) ||
          !b.BindLayer(i, "ffn_up_exps.weight", {latent, hidden, experts}) ||
          !b.BindLayer(i, "ffn_down_exps.weight", {hidden, latent, experts}) ||
          !b.BindLayer(i, "ffn_routed_norm.weight", {latent}, true) ||
          !b.BindLayer(i, "ffn_latent_up.weight", {latent, d}) ||
          !b.BindLayer(i, "ffn_up_shexp.weight", {d, hidden}) ||
          !b.BindLayer(i, "ffn_down_shexp.weight", {hidden, d})) {
        return false;
      }
    }

    if (layer.mtp) {
      if (!b.BindLayer(i, "nextn.eh_proj.weight", {2 * d, d}) ||
          !b.BindLayer(i, "nextn.enorm.weight", {d}, true) ||
          !b.BindLayer(i, "nextn.hnorm.weight", {d}, true) ||
          !b.BindLayer(i, "nextn.shared_head_norm.weight", {d}, true)) {
        return false;
      }
      continue;  // the MTP layer runs on a single stream
    }
    if (!b.BindLayer(i, "hc_attn_read.weight", {streams}, true) ||
        !b.BindLayer(i, "hc_attn_write.weight", {streams}, true) ||
        !b.BindLayer(i, "hc_attn_mix.weight", {streams, streams}, true)) {
      return false;
    }
    if (layer.ffn != FfnKind::kNone &&
        (!b.BindLayer(i, "hc_ffn_read.weight", {streams}, true) ||
         !b.BindLayer(i, "hc_ffn_write.weight", {streams}, true) ||
         !b.BindLayer(i, "hc_ffn_mix.weight", {streams, streams}, true))) {
      return false;
    }
    if (layer.ffn == FfnKind::kMoe &&
        !b.BindLayer(i, "hc_moe_read.weight", {streams}, true)) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::string_view ToString(MixerKind kind) noexcept {
  return kind == MixerKind::kAttention ? "attention" : "delta-net";
}

std::string_view ToString(FfnKind kind) noexcept {
  switch (kind) {
    case FfnKind::kNone:
      return "none";
    case FfnKind::kDense:
      return "dense";
    case FfnKind::kMoe:
      return "moe";
  }
  return "unknown";
}

std::string_view GgmlTypeName(std::uint16_t type) noexcept {
  if (type == kGgmlTypeMxfp4) {
    return "MXFP4";
  }
  return core::ToString(static_cast<core::GgmlType>(type));
}

std::size_t TensorBytes(std::uint16_t type, std::uint64_t elements) noexcept {
  if (elements == 0 || elements > std::numeric_limits<std::size_t>::max() / 4) {
    return 0;
  }
  if (type == kGgmlTypeMxfp4) {
    if (elements % kMxfp4BlockElements != 0) {
      return 0;
    }
    return static_cast<std::size_t>(elements / kMxfp4BlockElements) *
           kMxfp4BlockBytes;
  }
  return core::EncodedSizeBytes(static_cast<core::GgmlType>(type),
                                static_cast<std::size_t>(elements));
}

const TensorEntry* ModelLayout::Find(std::string_view name) const {
  const auto found = index.find(std::string(name));
  return found == index.end() ? nullptr : &tensors[found->second];
}

const TensorEntry* ModelLayout::Find(int layer, std::string_view suffix) const {
  return Find("blk." + std::to_string(layer) + "." + std::string(suffix));
}

std::optional<NanoConfig> ReadConfig(const core::GgufReader& reader,
                                     std::string* error) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "nemochonk") {
    Fail(error, "general.architecture is not nemochonk");
    return std::nullopt;
  }
  NanoConfig c;
  std::uint32_t kernel = 0;
  const bool scalars =
      ReadPositiveU32(reader, "nemochonk.block_count", &c.block_count,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.context_length", &c.context_length,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.embedding_length",
                      &c.embedding_length, error) &&
      ReadPositiveU32(reader, "nemochonk.vocab_size", &c.vocab_size, error) &&
      ReadPositiveU32(reader, "nemochonk.hyper_connection.count",
                      &c.stream_count, error) &&
      ReadU32(reader, "nemochonk.nextn_predict_layers", &c.mtp_layers,
              error) &&
      ReadF32(reader, "nemochonk.attention.layer_norm_rms_epsilon",
              &c.rms_norm_epsilon, error) &&
      ReadF32(reader, "nemochonk.attention.layer_norm_epsilon",
              &c.layer_norm_epsilon, error) &&
      ReadPositiveU32(reader, "nemochonk.attention.head_count", &c.head_count,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.attention.key_length", &c.key_length,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.attention.value_length",
                      &c.value_length, error) &&
      ReadPositiveU32(reader, "nemochonk.attention.indexer.head_count",
                      &c.indexer_head_count, error) &&
      ReadPositiveU32(reader, "nemochonk.attention.indexer.key_length",
                      &c.indexer_key_length, error) &&
      ReadPositiveU32(reader, "nemochonk.attention.indexer.top_k",
                      &c.indexer_top_k, error) &&
      ReadPositiveU32(reader, "nemochonk.ssm.group_count", &c.ssm_group_count,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.ssm.state_size", &c.ssm_state_size,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.ssm.inner_size", &c.ssm_inner_size,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.ssm.conv_kernel", &kernel, error) &&
      ReadPositiveU32(reader, "nemochonk.expert_count", &c.expert_count,
                      error) &&
      ReadPositiveU32(reader, "nemochonk.expert_used_count",
                      &c.expert_used_count, error) &&
      ReadU32(reader, "nemochonk.expert_shared_count", &c.expert_shared_count,
              error) &&
      ReadPositiveU32(reader, "nemochonk.moe_latent_size", &c.moe_latent_size,
                      error) &&
      ReadF32(reader, "nemochonk.expert_weights_scale",
              &c.expert_weights_scale, error) &&
      ReadBool(reader, "nemochonk.expert_weights_norm", &c.expert_weights_norm,
               error) &&
      ReadU32(reader, "nemochonk.expert_gating_func", &c.expert_gating_func,
              error) &&
      ReadString(reader, "nemochonk.router_bias_space", &c.router_bias_space,
                 error) &&
      ReadString(reader, "tokenizer.ggml.model", &c.tokenizer_model, error) &&
      ReadString(reader, "tokenizer.ggml.pre", &c.tokenizer_pre, error);
  if (!scalars) {
    return std::nullopt;
  }
  c.ssm_conv_kernel = kernel;
  c.add_bos = reader.GetMetadataBool("tokenizer.ggml.add_bos_token")
                  .value_or(false);
  c.add_eos = reader.GetMetadataBool("tokenizer.ggml.add_eos_token")
                  .value_or(false);

  const auto reject = [&](std::string message) {
    Fail(error, std::move(message));
    return std::optional<NanoConfig>();
  };
  if (c.mtp_layers >= c.block_count) {
    return reject("nextn_predict_layers leaves no trunk layer");
  }
  c.trunk_layers = c.block_count - c.mtp_layers;
  if (c.expert_used_count > c.expert_count) {
    return reject("expert_used_count exceeds expert_count");
  }
  if (c.expert_shared_count != 1) {
    return reject("expert_shared_count " +
                  std::to_string(c.expert_shared_count) +
                  " is unsupported (expected 1)");
  }
  if (c.expert_gating_func != 2) {
    return reject("expert_gating_func " +
                  std::to_string(c.expert_gating_func) +
                  " is unsupported (expected 2, sigmoid)");
  }
  if (c.router_bias_space != "score") {
    return reject("router_bias_space " + c.router_bias_space +
                  " is unsupported (expected score)");
  }
  if (c.ssm_inner_size % c.ssm_group_count != 0) {
    return reject("ssm.inner_size is not a multiple of ssm.group_count");
  }
  if (c.tokenizer_model != "gpt2" || c.tokenizer_pre != "tekken-num3") {
    return reject("unsupported tokenizer " + c.tokenizer_model + "/" +
                  c.tokenizer_pre + " (expected gpt2/tekken-num3)");
  }

  std::vector<std::uint32_t> dense;
  std::vector<std::uint32_t> expert;
  if (!ReadLayerArray(reader, "nemochonk.attention.head_count_kv",
                      c.block_count, &c.head_count_kv, error) ||
      !ReadLayerArray(reader, "nemochonk.feed_forward_length", c.block_count,
                      &dense, error) ||
      !ReadLayerArray(reader, "nemochonk.expert_feed_forward_length",
                      c.block_count, &expert, error)) {
    return std::nullopt;
  }
  c.layers.resize(c.block_count);
  for (std::size_t i = 0; i < c.layers.size(); ++i) {
    LayerSpec& layer = c.layers[i];
    layer.mixer = c.head_count_kv[i] > 0 ? MixerKind::kAttention
                                         : MixerKind::kDeltaNet;
    if (c.head_count_kv[i] > c.head_count) {
      return reject("layer " + std::to_string(i) +
                    ": head_count_kv exceeds head_count");
    }
    if (dense[i] > 0 && expert[i] > 0) {
      return reject("layer " + std::to_string(i) +
                    " declares both a dense and an expert feed-forward");
    }
    if (dense[i] > 0) {
      layer.ffn = FfnKind::kDense;
      layer.ffn_length = dense[i];
    } else if (expert[i] > 0) {
      layer.ffn = FfnKind::kMoe;
      layer.ffn_length = expert[i];
    }
    layer.mtp = i >= c.trunk_layers;
  }
  if (!DeriveUpdateCount(reader, &c, error) || !ReadTokens(reader, &c, error)) {
    return std::nullopt;
  }
  return c;
}

std::optional<ModelLayout> LoadLayout(const core::GgufReader& reader,
                                      std::string* error) {
  auto config = ReadConfig(reader, error);
  if (!config) {
    return std::nullopt;
  }
  ModelLayout layout;
  layout.config = std::move(*config);
  layout.tensors.reserve(reader.GetTensorCount());
  if (!BindModel(reader, &layout, error)) {
    return std::nullopt;
  }
  for (const auto& info : reader.GetTensors()) {
    if (!layout.index.contains(std::string(info.name))) {
      layout.unclaimed.emplace_back(info.name);
    }
  }
  return layout;
}

}  // namespace gufo::models::mistral5_nano
