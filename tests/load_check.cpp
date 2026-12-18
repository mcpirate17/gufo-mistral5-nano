// Loader check for the Mistral 5 Nano extension.
//
//   mistral5_nano_load_check [MODEL.gguf]
//
// Always runs the loader against a miniature synthetic `nemochonk` GGUF and
// its broken variants. With a model path (argument or MISTRAL5_NANO_MODEL) it
// also loads the real file, checks the published architecture and prints a
// summary that tools/check/gguf_summary.py reproduces from the gguf Python
// reader.
#include <gufo/ext/gguf_reader.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "model.hpp"

namespace {

namespace nano = gufo::models::mistral5_nano;

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

// ---- Synthetic GGUF ------------------------------------------------------

using Bytes = std::vector<std::uint8_t>;

template <typename T>
void Put(Bytes& out, T value) {
  const auto* raw = reinterpret_cast<const std::uint8_t*>(&value);
  out.insert(out.end(), raw, raw + sizeof(T));
}

void PutString(Bytes& out, const std::string& text) {
  Put<std::uint64_t>(out, text.size());
  out.insert(out.end(), text.begin(), text.end());
}

Bytes U32(std::uint32_t value) {
  Bytes out;
  Put<std::uint32_t>(out, 4);
  Put(out, value);
  return out;
}
Bytes F32(float value) {
  Bytes out;
  Put<std::uint32_t>(out, 6);
  Put(out, value);
  return out;
}
Bytes Bool(bool value) {
  Bytes out;
  Put<std::uint32_t>(out, 7);
  Put<std::uint8_t>(out, value ? 1 : 0);
  return out;
}
Bytes Str(const std::string& value) {
  Bytes out;
  Put<std::uint32_t>(out, 8);
  PutString(out, value);
  return out;
}
Bytes I32Array(const std::vector<std::int32_t>& values) {
  Bytes out;
  Put<std::uint32_t>(out, 9);
  Put<std::uint32_t>(out, 5);
  Put<std::uint64_t>(out, values.size());
  for (const auto value : values)
    Put(out, value);
  return out;
}
Bytes StrArray(const std::vector<std::string>& values) {
  Bytes out;
  Put<std::uint32_t>(out, 9);
  Put<std::uint32_t>(out, 8);
  Put<std::uint64_t>(out, values.size());
  for (const auto& value : values)
    PutString(out, value);
  return out;
}

struct Tensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type{0};
};

struct Model {
  std::vector<std::pair<std::string, Bytes>> metadata;
  std::vector<Tensor> tensors;

  void Erase(const std::string& key) {
    std::erase_if(metadata, [&](const auto& kv) { return kv.first == key; });
  }
  void Set(const std::string& key, Bytes value) {
    for (auto& kv : metadata)
      if (kv.first == key)
        kv.second = std::move(value);
  }
  Tensor& At(const std::string& name) {
    for (auto& tensor : tensors)
      if (tensor.name == name)
        return tensor;
    std::fprintf(stderr, "test bug: no tensor %s\n", name.c_str());
    std::abort();
  }
  void Drop(const std::string& name) {
    std::erase_if(tensors, [&](const Tensor& t) { return t.name == name; });
  }

  [[nodiscard]] Bytes Encode() const {
    Bytes out;
    Put<std::uint32_t>(out, 0x46554747);  // "GGUF"
    Put<std::uint32_t>(out, 3);
    Put<std::uint64_t>(out, tensors.size());
    Put<std::uint64_t>(out, metadata.size());
    for (const auto& [key, value] : metadata) {
      PutString(out, key);
      out.insert(out.end(), value.begin(), value.end());
    }
    std::uint64_t offset = 0;
    for (const auto& tensor : tensors) {
      PutString(out, tensor.name);
      Put<std::uint32_t>(out, static_cast<std::uint32_t>(tensor.dims.size()));
      std::uint64_t elements = 1;
      for (const auto dim : tensor.dims) {
        Put(out, dim);
        elements *= dim;
      }
      Put(out, tensor.type);
      Put(out, offset);
      const std::uint64_t bytes =
          tensor.type == nano::kGgmlTypeMxfp4 ? elements / 32 * 17
          : tensor.type == 1                  ? elements * 2
                                              : elements * 4;
      offset += (bytes + 31) / 32 * 32;
    }
    out.resize((out.size() + 31) / 32 * 32);
    out.resize(out.size() + offset);
    return out;
  }
};

// Three layers: gated delta net + dense MLP, attention + routed experts, and
// an MTP attention layer.
Model TinyModel() {
  constexpr std::uint64_t d = 32, vocab = 40, s = 3;
  constexpr std::uint64_t heads = 2, key = 8, groups = 2, state = 8, inner = 8;
  constexpr std::uint64_t updates = 3, experts = 4, latent = 8, hidden = 16;
  constexpr std::uint64_t index_heads = 2, index_key = 8, dense = 64;
  Model m;
  std::vector<std::string> tokens = {
      "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]",
      "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
      "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]",
      "[PREFIX]", "[MIDDLE]", "[SUFFIX]", "[SYSTEM_PROMPT]",
      "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]"};
  while (tokens.size() < vocab)
    tokens.push_back("<SPECIAL_" + std::to_string(tokens.size()) + ">");
  tokens[32] = "[ARGS]";
  tokens[33] = "[CALL_ID]";
  tokens[34] = "[THINK]";
  tokens[35] = "[/THINK]";
  tokens[36] = "[MODEL_SETTINGS]";
  tokens[37] = "[/MODEL_SETTINGS]";
  m.metadata = {
      {"general.architecture", Str("nemochonk")},
      {"nemochonk.block_count", U32(3)},
      {"nemochonk.context_length", U32(4096)},
      {"nemochonk.embedding_length", U32(d)},
      {"nemochonk.vocab_size", U32(vocab)},
      {"nemochonk.hyper_connection.count", U32(s)},
      {"nemochonk.nextn_predict_layers", U32(1)},
      {"nemochonk.attention.layer_norm_rms_epsilon", F32(1e-5F)},
      {"nemochonk.attention.layer_norm_epsilon", F32(1e-6F)},
      {"nemochonk.attention.head_count", U32(heads)},
      {"nemochonk.attention.head_count_kv", I32Array({0, 1, 1})},
      {"nemochonk.attention.key_length", U32(key)},
      {"nemochonk.attention.value_length", U32(key)},
      {"nemochonk.attention.indexer.head_count", U32(index_heads)},
      {"nemochonk.attention.indexer.key_length", U32(index_key)},
      {"nemochonk.attention.indexer.top_k", U32(16)},
      {"nemochonk.ssm.group_count", U32(groups)},
      {"nemochonk.ssm.state_size", U32(state)},
      {"nemochonk.ssm.inner_size", U32(inner)},
      {"nemochonk.ssm.conv_kernel", U32(4)},
      {"nemochonk.feed_forward_length", I32Array({dense, 0, 0})},
      {"nemochonk.expert_feed_forward_length", I32Array({0, hidden, hidden})},
      {"nemochonk.expert_count", U32(experts)},
      {"nemochonk.expert_used_count", U32(2)},
      {"nemochonk.expert_shared_count", U32(1)},
      {"nemochonk.moe_latent_size", U32(latent)},
      {"nemochonk.expert_weights_scale", F32(3.16F)},
      {"nemochonk.expert_weights_norm", Bool(true)},
      {"nemochonk.expert_gating_func", U32(2)},
      {"nemochonk.router_bias_space", Str("score")},
      {"tokenizer.ggml.model", Str("gpt2")},
      {"tokenizer.ggml.pre", Str("tekken-num3")},
      {"tokenizer.ggml.tokens", StrArray(tokens)},
      {"tokenizer.ggml.bos_token_id", U32(1)},
      {"tokenizer.ggml.eos_token_id", U32(2)},
      {"tokenizer.ggml.unknown_token_id", U32(0)},
      {"tokenizer.ggml.padding_token_id", U32(11)},
      {"tokenizer.ggml.add_bos_token", Bool(true)},
  };
  const auto add = [&](std::string name, std::vector<std::uint64_t> dims,
                       std::uint32_t type = 0) {
    m.tensors.push_back({std::move(name), std::move(dims), type});
  };
  const auto attention = [&](const std::string& p) {
    add(p + "attn_q.weight", {d, heads * key});
    add(p + "attn_k.weight", {d, key});
    add(p + "attn_v.weight", {d, key});
    add(p + "attn_output.weight", {heads * key, d});
    add(p + "indexer.attn_q_b.weight", {d, index_heads * index_key});
    add(p + "indexer.attn_k.weight", {d, index_key});
    add(p + "indexer.proj.weight", {d, index_heads});
    add(p + "indexer.q_norm.weight", {d});
    add(p + "indexer.q_norm.bias", {d});
    add(p + "indexer.k_norm.weight", {index_key});
    add(p + "indexer.k_norm.bias", {index_key});
  };
  const auto moe = [&](const std::string& p) {
    add(p + "ffn_norm.weight", {d});
    add(p + "ffn_pre_exp_norm.weight", {d});
    add(p + "ffn_gate_inp.weight", {d, experts});
    add(p + "exp_probs_b.bias", {experts});
    add(p + "ffn_latent_down.weight", {d, latent});
    add(p + "ffn_up_exps.weight", {latent, hidden, experts},
        nano::kGgmlTypeMxfp4);
    add(p + "ffn_down_exps.weight", {hidden, latent, experts},
        nano::kGgmlTypeMxfp4);
    add(p + "ffn_routed_norm.weight", {latent});
    add(p + "ffn_latent_up.weight", {latent, d});
    add(p + "ffn_up_shexp.weight", {d, hidden});
    add(p + "ffn_down_shexp.weight", {hidden, d});
  };
  add("token_embd.weight", {d, vocab});
  add("output_norm.weight", {d});
  add("output.weight", {d, vocab});
  add("hc_head_read.weight", {s});

  const std::uint64_t q = groups * state;
  add("blk.0.attn_norm.weight", {d});
  add("blk.0.attn_q.weight", {d, q});
  add("blk.0.attn_k.weight", {d, q * updates});
  add("blk.0.attn_v.weight", {d, inner * updates});
  add("blk.0.attn_gate.weight", {d, inner});
  add("blk.0.attn_output.weight", {inner, d});
  add("blk.0.ssm_conv1d.weight", {4, q + q * updates + inner * updates});
  add("blk.0.ssm_alpha.weight", {d, groups});
  add("blk.0.ssm_beta.weight", {d, groups * updates});
  add("blk.0.ssm_a.weight", {groups});
  add("blk.0.ssm_dt.bias", {groups});
  add("blk.0.ssm_norm.weight", {inner});
  add("blk.0.ffn_norm.weight", {d});
  add("blk.0.ffn_up.weight", {d, dense});
  add("blk.0.ffn_down.weight", {dense, d});
  add("blk.0.hc_attn_read.weight", {s});
  add("blk.0.hc_attn_write.weight", {s});
  add("blk.0.hc_attn_mix.weight", {s, s}, 1);
  add("blk.0.hc_ffn_read.weight", {s});
  add("blk.0.hc_ffn_write.weight", {s});
  add("blk.0.hc_ffn_mix.weight", {s, s}, 1);

  add("blk.1.attn_norm.weight", {d});
  attention("blk.1.");
  moe("blk.1.");
  add("blk.1.hc_attn_read.weight", {s});
  add("blk.1.hc_attn_write.weight", {s});
  add("blk.1.hc_attn_mix.weight", {s, s}, 1);
  add("blk.1.hc_ffn_read.weight", {s});
  add("blk.1.hc_ffn_write.weight", {s});
  add("blk.1.hc_ffn_mix.weight", {s, s}, 1);
  add("blk.1.hc_moe_read.weight", {s});

  add("blk.2.attn_norm.weight", {d});
  attention("blk.2.");
  moe("blk.2.");
  add("blk.2.nextn.eh_proj.weight", {2 * d, d});
  add("blk.2.nextn.enorm.weight", {d});
  add("blk.2.nextn.hnorm.weight", {d});
  add("blk.2.nextn.shared_head_norm.weight", {d});
  return m;
}

struct Loaded {
  Bytes image;
  std::unique_ptr<gufo::core::GgufReader> reader;
  std::optional<nano::ModelLayout> layout;
  std::string error;
};

Loaded Load(const Model& model) {
  Loaded out;
  out.image = model.Encode();
  out.reader = gufo::core::GgufReader::OpenMemory(
      out.image.data(), out.image.size(), &out.error,
      {.allow_unsized_tensors = true});
  if (out.reader != nullptr)
    out.layout = nano::LoadLayout(*out.reader, &out.error);
  return out;
}

void ExpectRejected(const std::string& what,
                    const std::function<void(Model&)>& mutate,
                    const std::string& needle) {
  Model model = TinyModel();
  mutate(model);
  const Loaded loaded = Load(model);
  Expect(!loaded.layout.has_value(), what + ": accepted");
  Expect(loaded.error.find(needle) != std::string::npos,
         what + ": error \"" + loaded.error + "\" lacks \"" + needle + "\"");
}

void SyntheticChecks() {
  {
    const Model model = TinyModel();
    const Loaded loaded = Load(model);
    Expect(loaded.layout.has_value(), "tiny model loads: " + loaded.error);
    if (loaded.layout) {
      const auto& layout = *loaded.layout;
      const auto& c = layout.config;
      Expect(layout.tensors.size() == model.tensors.size(),
             "tiny model binds every tensor");
      Expect(layout.unclaimed.empty(), "tiny model leaves nothing unclaimed");
      Expect(c.trunk_layers == 2 && c.mtp_layers == 1, "tiny layer split");
      Expect(c.ssm_update_count == 3, "tiny update count");
      Expect(c.layers[0].mixer == nano::MixerKind::kDeltaNet &&
                 c.layers[0].ffn == nano::FfnKind::kDense &&
                 c.layers[1].mixer == nano::MixerKind::kAttention &&
                 c.layers[1].ffn == nano::FfnKind::kMoe && c.layers[2].mtp,
             "tiny layer kinds");
      Expect(c.tokens.think_begin == 34 && c.tokens.args == 32 &&
                 c.tokens.tool_calls == 9 && c.tokens.inst_end == 4,
             "tiny control tokens");
      const auto* experts = layout.Find(1, "ffn_up_exps.weight");
      Expect(experts != nullptr && experts->type == nano::kGgmlTypeMxfp4 &&
                 experts->size_bytes == 8 * 16 * 4 / 32 * 17,
             "tiny MXFP4 expert size");
    }
  }
  ExpectRejected(
      "wrong architecture",
      [](Model& m) { m.Set("general.architecture", Str("llama")); },
      "general.architecture");
  ExpectRejected(
      "missing metadata",
      [](Model& m) { m.Erase("nemochonk.moe_latent_size"); },
      "nemochonk.moe_latent_size");
  ExpectRejected(
      "short layer array",
      [](Model& m) {
        m.Set("nemochonk.attention.head_count_kv", I32Array({0, 1}));
      },
      "head_count_kv has 2 entries, expected 3");
  ExpectRejected(
      "unsupported gating",
      [](Model& m) { m.Set("nemochonk.expert_gating_func", U32(1)); },
      "expert_gating_func");
  ExpectRejected(
      "missing control token",
      [](Model& m) {
        auto tokens = std::vector<std::string>(40, "x");
        m.Set("tokenizer.ggml.tokens", StrArray(tokens));
      },
      "control token [INST]");
  ExpectRejected(
      "missing tensor",
      [](Model& m) { m.Drop("blk.1.indexer.proj.weight"); },
      "missing tensor blk.1.indexer.proj.weight");
  ExpectRejected(
      "missing stream tensor",
      [](Model& m) { m.Drop("blk.1.hc_moe_read.weight"); },
      "missing tensor blk.1.hc_moe_read.weight");
  ExpectRejected(
      "mis-shaped tensor",
      [](Model& m) { m.At("blk.0.attn_k.weight").dims = {32, 32}; },
      "tensor blk.0.attn_k.weight: expected shape [32, 48], found [32, 32]");
  ExpectRejected(
      "transposed tensor",
      [](Model& m) { m.At("blk.1.ffn_latent_up.weight").dims = {32, 8}; },
      "tensor blk.1.ffn_latent_up.weight: expected shape [8, 32]");
  ExpectRejected(
      "mis-shaped experts",
      [](Model& m) { m.At("blk.2.ffn_down_exps.weight").dims = {16, 8, 2}; },
      "tensor blk.2.ffn_down_exps.weight: expected shape [16, 8, 4]");
  ExpectRejected(
      "inconsistent update count",
      [](Model& m) { m.At("blk.0.ssm_beta.weight").dims = {32, 5}; },
      "blk.0.ssm_beta.weight");
  {
    // A tensor the forward pass does not read is reported, not rejected.
    Model model = TinyModel();
    model.tensors.push_back({"blk.0.extra.weight", {32}, 0});
    const Loaded loaded = Load(model);
    Expect(loaded.layout && loaded.layout->unclaimed.size() == 1 &&
               loaded.layout->unclaimed[0] == "blk.0.extra.weight",
           "extra tensor is reported unclaimed: " + loaded.error);
  }
  Expect(nano::TensorBytes(nano::kGgmlTypeMxfp4, 64) == 34, "MXFP4 two blocks");
  Expect(nano::TensorBytes(nano::kGgmlTypeMxfp4, 33) == 0,
         "MXFP4 rejects a partial block");
}

// ---- Real model ----------------------------------------------------------

std::string Join(const std::vector<int>& values) {
  std::string out;
  for (const auto value : values)
    out += (out.empty() ? "" : ",") + std::to_string(value);
  return out;
}

int RealModel(const char* path) {
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(
      path, &error, {.allow_unsized_tensors = true});
  if (reader == nullptr) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto layout = nano::LoadLayout(*reader, &error);
  if (!layout) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  const auto& c = layout->config;
  std::vector<int> attention, dense, none, moe;
  for (int i = 0; i < static_cast<int>(c.trunk_layers); ++i) {
    const auto& layer = c.layers[static_cast<std::size_t>(i)];
    if (layer.mixer == nano::MixerKind::kAttention)
      attention.push_back(i);
    (layer.ffn == nano::FfnKind::kDense  ? dense
     : layer.ffn == nano::FfnKind::kNone ? none
                                         : moe)
        .push_back(i);
  }
  std::printf("layers trunk=%u mtp=%u embd=%u vocab=%u streams=%u ctx=%u\n",
              c.trunk_layers, c.mtp_layers, c.embedding_length, c.vocab_size,
              c.stream_count, c.context_length);
  std::printf("attention layers: %s\n", Join(attention).c_str());
  std::printf("ffn dense: %s\nffn none: %s\nffn moe: %zu layers\n",
              Join(dense).c_str(), Join(none).c_str(), moe.size());
  std::printf(
      "attention heads=%u key=%u value=%u indexer=%ux%u top_k=%u\n",
      c.head_count, c.key_length, c.value_length, c.indexer_head_count,
      c.indexer_key_length, c.indexer_top_k);
  std::printf("delta-net groups=%u state=%u inner=%u kernel=%u updates=%u\n",
              c.ssm_group_count, c.ssm_state_size, c.ssm_inner_size,
              c.ssm_conv_kernel, c.ssm_update_count);
  std::printf("experts=%u used=%u shared=%u latent=%u scale=%.2f norm=%d\n",
              c.expert_count, c.expert_used_count, c.expert_shared_count,
              c.moe_latent_size, static_cast<double>(c.expert_weights_scale),
              c.expert_weights_norm ? 1 : 0);
  std::printf("tokens bos=%u eos=%u inst=%u/%u tool_calls=%u args=%u "
              "think=%u/%u settings=%u/%u\n",
              c.tokens.bos, c.tokens.eos, c.tokens.inst_begin,
              c.tokens.inst_end, c.tokens.tool_calls, c.tokens.args,
              c.tokens.think_begin, c.tokens.think_end,
              c.tokens.model_settings_begin, c.tokens.model_settings_end);

  // Architecture facts recorded in docs/PLAN.md.
  const std::vector<int> want_attention = {3, 7, 12, 17, 22, 27, 32, 36};
  const std::vector<int> want_dense = {0, 1, 38, 39};
  const std::vector<int> want_none = {2, 6, 11, 16, 21, 26, 31, 35};
  Expect(c.trunk_layers == 40 && c.mtp_layers == 1, "40 trunk + 1 MTP layer");
  Expect(c.embedding_length == 3072 && c.vocab_size == 262144, "width, vocab");
  Expect(c.stream_count == 3, "3 streams");
  Expect(attention == want_attention, "attention layer positions");
  Expect(c.layers[40].mixer == nano::MixerKind::kAttention &&
             c.layers[40].ffn == nano::FfnKind::kMoe,
         "MTP layer is attention + MoE");
  Expect(dense == want_dense && none == want_none && moe.size() == 28,
         "feed-forward kinds");
  Expect(c.layers[0].ffn_length == 12288 && c.layers[3].ffn_length == 4096,
         "feed-forward widths");
  Expect(c.head_count == 16 && c.key_length == 256 && c.value_length == 256,
         "attention geometry");
  for (const int i : want_attention)
    Expect(c.head_count_kv[static_cast<std::size_t>(i)] == 1, "one KV head");
  Expect(c.indexer_head_count == 4 && c.indexer_key_length == 128 &&
             c.indexer_top_k == 2048,
         "indexer geometry");
  Expect(c.ssm_group_count == 24 && c.ssm_state_size == 128 &&
             c.ssm_inner_size == 24 * 64 && c.ssm_conv_kernel == 4 &&
             c.ssm_update_count == 3,
         "delta net geometry");
  Expect(c.expert_count == 512 && c.expert_used_count == 10 &&
             c.moe_latent_size == 768 && c.expert_weights_norm,
         "expert geometry");
  Expect(c.rms_norm_epsilon > 0.99e-5F && c.rms_norm_epsilon < 1.01e-5F,
         "RMS epsilon 1e-5");
  Expect(c.tokens.bos == 1 && c.tokens.eos == 2 && c.tokens.inst_begin == 3 &&
             c.tokens.inst_end == 4 && c.tokens.tool_calls == 9 &&
             c.tokens.args == 32 && c.tokens.think_begin == 34 &&
             c.tokens.think_end == 35 && c.tokens.model_settings_begin == 36 &&
             c.tokens.model_settings_end == 37,
         "control token ids");
  Expect(layout->unclaimed.empty(), "every tensor in the file is bound");
  for (const auto& name : layout->unclaimed)
    std::fprintf(stderr, "  unclaimed: %s\n", name.c_str());

  struct Total {
    std::uint64_t count{0};
    std::uint64_t bytes{0};
  };
  std::map<std::string, Total> by_type;
  std::uint64_t total = 0;
  for (const auto& tensor : layout->tensors) {
    auto& slot = by_type[std::string(nano::GgmlTypeName(tensor.type))];
    ++slot.count;
    slot.bytes += tensor.size_bytes;
    total += tensor.size_bytes;
  }
  // The lines below are the cross-check contract with gguf_summary.py.
  std::printf("tensors %zu\n", layout->tensors.size());
  for (const auto& [name, slot] : by_type)
    std::printf("type %s %llu %llu\n", name.c_str(),
                static_cast<unsigned long long>(slot.count),
                static_cast<unsigned long long>(slot.bytes));
  std::printf("total %llu\n", static_cast<unsigned long long>(total));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  SyntheticChecks();
  const char* path = argc > 1 ? argv[1] : std::getenv("MISTRAL5_NANO_MODEL");
  if (path != nullptr && *path != '\0' && RealModel(path) != 0)
    ++failures;
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("ok%s\n", path == nullptr ? " (synthetic only)" : "");
  return 0;
}
