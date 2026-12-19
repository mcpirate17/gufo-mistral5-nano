// Serving runner for Mistral 5 Nano: the engine's sessions behind Gufo's text
// runner contract, and the component-cache adapter that checkpoints them.
//
// A session's state is, per attention layer, three append-row buffers (keys,
// values and lightning-indexer keys, one row per token) and, per delta-net
// layer, a convolution history and a recurrent state that are valid only at
// the session's exact position. The cache therefore sees:
//   1  metadata   private, 64 bytes
//   2  logits     private, the frontier's logits
//   3  recurrent  private, every delta-net layer's history and state
//   4.. rows      append rows, three per attention layer
// A recurrent state cannot be rolled back, so a prompt continues a session
// only from its frontier or from a checkpoint the cache kept.
//
// Structure follows Gufo's in-tree Inkling 2 adapter (src/models/inkling2/
// cache_adapter.cpp, MIT); every copy here is synchronous.
#include "runner.hpp"

#include <gufo/ext/adapter.hpp>
#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/image.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <cmath>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "chat_output.hpp"
#include "chat_template.hpp"
#include "engine.hpp"
#include "model.hpp"
#include "select.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"
#include "vision_image.hpp"

namespace gufo::models::mistral5_nano {
namespace {

namespace g = gufo::ext;
using cache::Rows;
using cache::TransferResult;

constexpr std::string_view kStateAbi = "mistral5-nano-hip-state-v2";
constexpr std::string_view kModelId = "mistral5-nano";
constexpr Rows kRowsPerChunk = 256;
// Tokens of one prefill pass: the engine's chunk.
constexpr std::size_t kPassTokens = 2048;
// Context of a session when the caller names none; the model's own (1M
// tokens) would take 21 GiB of state per session.
constexpr std::uint32_t kDefaultContext = 65536;

struct StateMeta {
  static constexpr std::uint32_t kVersion = 2;
  std::uint32_t version{kVersion};
  std::uint32_t logits_valid{0};
  std::uint64_t position{0};
  // OutputTrack of the tokens up to `position`.
  std::uint8_t tools_seen{0};
  std::uint8_t think_open{0};
  std::uint8_t reserved[46]{};
};
static_assert(sizeof(StateMeta) == 64);

enum class Part : std::uint8_t { kMeta, kLogits, kRecurrent, kRows };

struct Component {
  cache::ComponentDescriptor descriptor;
  Part part;
  std::size_t buffer{0};  // kRows: index into SessionBuffers::rows
};

class DoneSignal final : public cache::CompletionSignal {
 public:
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] TransferResult Wait() noexcept override {
    return TransferResult::kSucceeded;
  }
};

cache::Completion Done() {
  return cache::Completion(std::make_unique<DoneSignal>());
}

bool Covered(std::vector<std::pair<std::size_t, std::size_t>> ranges,
             std::size_t first, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = first;
  for (const auto& [a, b] : ranges) {
    if (a > frontier)
      return false;
    frontier = std::max(frontier, b);
  }
  return frontier >= end;
}

class NanoAdapter;

/// One image of a request: its pixels, prepared for the tower, and, once a
/// prefill reaches it, its rows.
struct ImageEntry {
  vision::ImagePlan plan;
  std::vector<float> pixels;  // PrepareImage's output
  std::array<std::uint8_t, 32> digest{};  // of the plan and the source pixels
  std::size_t first{0};  // prompt index of the first row's token
  std::size_t count{0};  // rows from the tower: [IMG] and [IMG_BREAK] tokens
  std::mutex mutex;
  std::shared_ptr<const vision::ImageRows> rows;  // under `mutex`
};

/// What a request with images tells the runner beyond its tokens. Structure
/// follows Gufo's in-tree Inkling 2 runner (src/models/inkling2/runner.cpp,
/// MIT).
struct NanoPromptContext final : g::TextPromptContext {
  std::vector<std::shared_ptr<ImageEntry>> images;
  std::string vision_identity;
  /// Image rows sit at token positions.
  [[nodiscard]] bool TokenizationIndependent() const override { return false; }
  /// Cache identity: SHA-256 over the tower's identity and, per image, its
  /// position, row count and pixels. A boundary at or before image k's first
  /// row keeps the identity of the images before it.
  void IdentifyImages() {
    cache_prefixes.clear();
    crypto::Sha256Hasher running;
    const auto feed = [&](const void* p, std::size_t n) {
      running.Update({static_cast<const std::uint8_t*>(p), n});
    };
    feed(vision_identity.data(), vision_identity.size());
    for (const auto& e : images) {
      const auto before = running.Digest();
      cache_prefixes.push_back(
          {e->first, e == images.front() ? std::vector<std::uint8_t>{}
                                         : std::vector<std::uint8_t>(
                                               before.begin(), before.end())});
      const std::uint64_t pos[2] = {e->first, e->count};
      feed(pos, sizeof pos);
      feed(e->digest.data(), e->digest.size());
    }
    const auto full = running.Finish();
    cache_identity.assign(full.begin(), full.end());
  }
  /// Images before `common` stay and images after the seam move with the
  /// text; an image inside the rewritten span keeps the rendered tokens (its
  /// rows are two kinds of token, which FindPlaceholderRun does not match).
  [[nodiscard]] std::shared_ptr<const g::TextPromptContext> Realigned(
      std::span<const g::TextRunnerToken>, std::size_t common, std::size_t seam,
      std::size_t aligned_seam) const override {
    auto out = std::make_shared<NanoPromptContext>();
    out->vision_identity = vision_identity;
    for (const auto& e : images) {
      if (e->first + e->count <= common) {
        out->images.push_back(e);
      } else if (e->first >= seam) {
        auto moved = std::make_shared<ImageEntry>();
        moved->plan = e->plan;
        moved->pixels = e->pixels;
        moved->digest = e->digest;
        moved->count = e->count;
        moved->first = e->first - seam + aligned_seam;
        {
          const std::lock_guard lock(e->mutex);
          moved->rows = e->rows;
        }
        out->images.push_back(std::move(moved));
      } else {
        return nullptr;
      }
    }
    if (!out->images.empty())
      out->IdentifyImages();
    return out;
  }
};

/// One execution slot: a session, its frontier logits and the state of a
/// restore in progress.
class NanoSlot final : public cache::Slot {
 public:
  NanoSlot(NanoAdapter& adapter, cache::MutationGuard& guard,
           std::unique_ptr<Engine::Session> session);
  ~NanoSlot() override;
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }
  /// Announces a write of rows [first, end) to the cache.
  void BeforeWrite(Rows first, Rows end);

  std::unique_ptr<Engine::Session> session;
  Engine::SessionBuffers buffers;
  /// Logits after the session's last token; empty when unknown.
  std::vector<float> logits;
  /// Where the generated text stands in a tool call: 0 outside, 1 in the
  /// header, 2 in the JSON arguments, 3 after the object closed, 4 after the
  /// call's closing literal.
  struct CallTrack {
    int phase{0};
    int depth{0};
    bool in_string{false};
    bool escape{false};
  } call;
  /// What the tokens up to the session's position say about which control
  /// tokens may come next: whether the prompt declared tools
  /// ([AVAILABLE_TOOLS]) and whether a [THINK] block is open. Unlike `call`
  /// this belongs to the position, so checkpoints carry it.
  struct OutputTrack {
    bool tools_seen{false};
    bool think_open{false};
  } track;
  /// The last two bytes of ordinary text this request generated (SelectNext
  /// keeps U+E000 out of it).
  std::array<unsigned char, 2> tail{0, 0};
  /// The current request's images (SetPromptContext); null without any.
  std::shared_ptr<const NanoPromptContext> prompt;

 private:
  friend class NanoAdapter;
  void ReleaseAll() noexcept;
  NanoAdapter& adapter_;
  cache::MutationGuard& guard_;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::mutex restore_mutex;
  std::vector<cache::ComponentPosition> expected;
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> coverage;
  StateMeta meta{};
  std::vector<float> restored_logits;
};

class NanoAdapter final : public cache::Adapter {
 public:
  NanoAdapter(std::shared_ptr<Engine> engine, cache::Identity identity,
              bool durable)
      : engine_(std::move(engine)),
        identity_(std::move(identity)),
        durable_(durable) {
    if (identity_.empty())
      throw std::invalid_argument("mistral5-nano cache identity must not be empty");
    const auto session = engine_->NewSession();
    const auto buffers = engine_->Buffers(*session);
    const auto add = [&](Part part, std::size_t row, std::size_t state,
                         std::size_t buffer) {
      cache::ComponentDescriptor d;
      d.id = {static_cast<std::uint32_t>(components_.size() + 1)};
      d.layout_version = 1;
      d.kind = row != 0 ? cache::ComponentKind::kAppendRows
                        : cache::ComponentKind::kPrivateState;
      d.row_bytes = row;
      d.rows_per_chunk = row != 0 ? kRowsPerChunk : 0;
      d.state_bytes = state;
      components_.push_back({d, part, buffer});
      descriptors_.push_back(d);
    };
    vocab_ = engine_->config().vocab_size;
    for (const auto& block : buffers.recurrent)
      recurrent_bytes_ += block.bytes;
    add(Part::kMeta, 0, sizeof(StateMeta), 0);
    add(Part::kLogits, 0, vocab_ * sizeof(float), 0);
    add(Part::kRecurrent, 0, recurrent_bytes_, 0);
    for (std::size_t i = 0; i < buffers.rows.size(); ++i)
      add(Part::kRows, buffers.rows[i].row_bytes, 0, i);
  }

  [[nodiscard]] NanoSlot& AsSlot(cache::Slot& slot) const {
    auto* s = dynamic_cast<NanoSlot*>(&slot);
    if (s == nullptr || &s->adapter_ != this)
      throw std::invalid_argument("slot belongs to another mistral5-nano adapter");
    return *s;
  }
  [[nodiscard]] Engine& engine() const { return *engine_; }
  [[nodiscard]] std::span<const Component> components() const {
    return components_;
  }
  [[nodiscard]] std::size_t private_bytes() const {
    return sizeof(StateMeta) + vocab_ * sizeof(float) + recurrent_bytes_;
  }

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram) const override {
    // One class of 64 KiB pages over 90% of the budget, as the in-tree
    // continuation layouts do.
    constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
    const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
    if (budget <= header)
      return {};
    const auto blocks = (budget - header) / (page + per_block);
    if (blocks == 0)
      return {};
    return {{page, blocks, header + blocks * per_block}};
  }
  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = durable_};
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return descriptors_;
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override {
    return std::make_unique<NanoSlot>(*this, guard, engine_->NewSession());
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    auto& s = AsSlot(const_cast<cache::Slot&>(slot));
    if (!s.IsValid())
      throw std::logic_error("cannot query an invalid mistral5-nano slot");
    return PositionsAt(engine_->Position(*s.session));
  }
  [[nodiscard]] std::vector<Rows> PlanPrefill(const cache::Slot& slot,
                                              Rows first,
                                              Rows end) const override {
    auto& s = AsSlot(const_cast<cache::Slot&>(slot));
    if (!s.IsValid() || first > end || end > engine_->max_context())
      throw std::invalid_argument("invalid mistral5-nano prefill plan");
    std::vector<Rows> plan;
    while (first < end) {
      first += std::min<Rows>(end - first, kPassTokens);
      plan.push_back(first);
    }
    return plan;
  }

  void BeginRestore(cache::Slot& slot,
                    std::span<const cache::ComponentPosition> positions) override {
    auto& s = AsSlot(slot);
    if (s.restoring || s.failed)
      throw std::logic_error("mistral5-nano slot is not ready for a restore");
    if (positions.size() != descriptors_.size())
      throw std::invalid_argument("incomplete mistral5-nano restore positions");
    std::vector<cache::ComponentPosition> ordered;
    ordered.reserve(descriptors_.size());
    for (const auto& d : descriptors_) {
      if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
        throw std::invalid_argument("missing or duplicate mistral5-nano frontier");
      ordered.push_back(
          *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
    }
    const Rows target = ordered.front().valid_rows;
    if (target > engine_->max_context())
      throw std::invalid_argument("mistral5-nano frontier exceeds the context");
    if (ordered != PositionsAt(target))
      throw std::invalid_argument("inconsistent mistral5-nano component frontiers");
    // Guard every range that will be replaced while the old state is readable.
    for (const auto& c : components_) {
      if (c.part == Part::kRows)
        s.guard_.BeforeOverwrite(c.descriptor.id, 0, engine_->max_context());
    }
    engine_->Synchronize();
    s.expected = std::move(ordered);
    s.coverage.assign(descriptors_.size(), {});
    s.meta = StateMeta{};
    s.meta.version = 0;  // unset until the metadata component is loaded
    s.restored_logits.assign(vocab_, 0.0F);
    s.logits.clear();
    s.restoring = true;
  }

  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot& slot,
                                                 cache::ComponentId id,
                                                 std::span<std::byte> bytes,
                                                 cache::Stream& stream) override {
    if (bytes.size() != ComponentAt(id).descriptor.state_bytes)
      throw std::invalid_argument("incorrect mistral5-nano private buffer");
    return CapturePrivatePiece(slot, id, 0, bytes, stream);
  }
  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> out, cache::Stream&) override {
    auto& s = AsSlot(const_cast<cache::Slot&>(slot));
    if (!s.IsValid())
      throw std::logic_error("cannot read an invalid mistral5-nano slot");
    const Component& c = ComponentAt(id);
    const std::size_t total = c.descriptor.state_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || out.size() > total - offset)
      throw std::invalid_argument("invalid mistral5-nano private capture range");
    if (out.empty())
      return Done();
    engine_->Synchronize();
    switch (c.part) {
      case Part::kMeta: {
        StateMeta m;
        m.position = engine_->Position(*s.session);
        m.logits_valid = s.logits.size() == vocab_ ? 1U : 0U;
        m.tools_seen = s.track.tools_seen ? 1 : 0;
        m.think_open = s.track.think_open ? 1 : 0;
        std::memcpy(out.data(), reinterpret_cast<const std::byte*>(&m) + offset,
                    out.size());
        break;
      }
      case Part::kLogits:
        if (s.logits.size() == vocab_) {
          std::memcpy(out.data(),
                      reinterpret_cast<const std::byte*>(s.logits.data()) + offset,
                      out.size());
        } else {
          std::memset(out.data(), 0, out.size());
        }
        break;
      case Part::kRecurrent:
        Recurrent(s, offset, out.size(), [&](void* device, std::size_t at,
                                             std::size_t n) {
          engine_->CopyBytes(out.data() + at, device, n);
        });
        break;
      default:
        throw std::invalid_argument("component is not private state");
    }
    return Done();
  }
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot& slot,
                                              cache::ComponentId id, Rows first,
                                              Rows end, std::span<std::byte> bytes,
                                              cache::Stream&) override {
    auto& s = AsSlot(const_cast<cache::Slot&>(slot));
    if (!s.IsValid())
      throw std::logic_error("cannot read an invalid mistral5-nano slot");
    const Component& c = ComponentAt(id);
    if (c.part != Part::kRows)
      throw std::invalid_argument("component has no rows");
    const std::size_t row = c.descriptor.row_bytes;
    if (first > end || end > engine_->Position(*s.session) ||
        bytes.size() != (end - first) * row)
      throw std::invalid_argument("invalid mistral5-nano row capture");
    if (first == end)
      return Done();
    engine_->Synchronize();
    engine_->CopyBytes(bytes.data(),
                       static_cast<const std::byte*>(s.buffers.rows[c.buffer].data) +
                           first * row,
                       bytes.size());
    return Done();
  }
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot& slot,
                                             cache::ComponentId id, Rows first,
                                             Rows end,
                                             std::span<const std::byte> bytes,
                                             cache::Stream&) override {
    auto& s = AsSlot(slot);
    if (!s.restoring || s.failed)
      throw std::logic_error("mistral5-nano load requires an unfailed restore");
    try {
      const Component& c = ComponentAt(id);
      if (c.part != Part::kRows)
        throw std::invalid_argument("component has no rows");
      const std::size_t row = c.descriptor.row_bytes;
      const Rows valid = s.expected[id.value - 1].valid_rows;
      if (first > end || end > valid || bytes.size() != (end - first) * row)
        throw std::invalid_argument("invalid mistral5-nano row restore");
      if (first == end)
        return Done();
      engine_->CopyBytes(
          static_cast<std::byte*>(s.buffers.rows[c.buffer].data) + first * row,
          bytes.data(), bytes.size());
      const std::lock_guard lock(s.restore_mutex);
      s.coverage[id.value - 1].emplace_back(first, end);
      return Done();
    } catch (...) {
      s.failed = true;
      throw;
    }
  }
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot,
                                              cache::ComponentId id,
                                              std::span<const std::byte> bytes,
                                              cache::Stream& stream) override {
    auto& s = AsSlot(slot);
    if (!s.restoring || s.failed)
      throw std::logic_error("mistral5-nano load requires an unfailed restore");
    if (bytes.size() != ComponentAt(id).descriptor.state_bytes) {
      s.failed = true;
      throw std::invalid_argument("incorrect mistral5-nano private buffer size");
    }
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream&) override {
    auto& s = AsSlot(slot);
    if (!s.restoring || s.failed)
      throw std::logic_error("mistral5-nano load requires an unfailed restore");
    try {
      const Component& c = ComponentAt(id);
      const std::size_t total = c.descriptor.state_bytes;
      if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
          offset > total || bytes.size() > total - offset)
        throw std::invalid_argument("invalid mistral5-nano private piece");
      switch (c.part) {
        case Part::kMeta:
          std::memcpy(reinterpret_cast<std::byte*>(&s.meta) + offset, bytes.data(),
                      bytes.size());
          break;
        case Part::kLogits:
          std::memcpy(
              reinterpret_cast<std::byte*>(s.restored_logits.data()) + offset,
              bytes.data(), bytes.size());
          break;
        case Part::kRecurrent:
          Recurrent(s, offset, bytes.size(), [&](void* device, std::size_t at,
                                                 std::size_t n) {
            engine_->CopyBytes(device, bytes.data() + at, n);
          });
          break;
        default:
          throw std::invalid_argument("component is not private state");
      }
      if (!bytes.empty()) {
        const std::lock_guard lock(s.restore_mutex);
        s.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
      }
      return Done();
    } catch (...) {
      s.failed = true;
      throw;
    }
  }
  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& s = AsSlot(slot);
    if (!s.restoring)
      throw std::logic_error("mistral5-nano validation requires an active restore");
    const auto refuse = [&] {
      s.failed = true;
      return false;
    };
    if (s.failed || positions.size() != s.expected.size())
      return refuse();
    for (std::size_t i = 0; i < s.expected.size(); ++i) {
      if (std::ranges::count(positions, s.expected[i]) != 1)
        return refuse();
      const auto& d = descriptors_[i];
      const std::size_t end =
          d.kind == cache::ComponentKind::kPrivateState
              ? d.state_bytes
              : static_cast<std::size_t>(s.expected[i].valid_rows);
      if (end != 0 && !Covered(s.coverage[i], 0, end))
        return refuse();
    }
    const std::size_t target = s.expected.front().valid_rows;
    if (s.meta.version != StateMeta::kVersion || s.meta.position != target ||
        s.meta.logits_valid > 1 || s.meta.tools_seen > 1 ||
        s.meta.think_open > 1)
      return refuse();
    // A restored frontier starts a request: nothing of the call the slot's
    // last request generated applies to it.
    s.call = {};
    s.track = {s.meta.tools_seen != 0, s.meta.think_open != 0};
    engine_->Synchronize();
    engine_->SetPosition(*s.session, target);
    if (s.meta.logits_valid != 0) {
      s.logits = std::move(s.restored_logits);
    } else {
      s.logits.clear();
    }
    s.restored_logits = {};
    s.restoring = false;
    s.coverage.clear();
    s.expected.clear();
    return true;
  }
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    try {
      auto& s = AsSlot(slot);
      s.ReleaseAll();
      engine_->Synchronize();
      engine_->Reset(*s.session);
      s.logits.clear();
      s.call = {};
      s.track = {};
      s.failed = false;
      s.restoring = false;
      s.expected.clear();
      s.coverage.clear();
      s.guard_.AfterReset();
      return true;
    } catch (...) {
      return false;
    }
  }

 private:
  friend class NanoSlot;
  [[nodiscard]] const Component& ComponentAt(cache::ComponentId id) const {
    if (id.value == 0 || id.value > components_.size())
      throw std::invalid_argument("invalid mistral5-nano component id");
    return components_[id.value - 1];
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> PositionsAt(
      Rows position) const {
    std::vector<cache::ComponentPosition> p;
    p.reserve(components_.size());
    for (const auto& c : components_)
      p.push_back({c.descriptor.id, position});
    return p;
  }
  // Calls `copy(device pointer, offset into the piece, bytes)` for every part
  // of the recurrent blocks that [offset, offset + size) covers.
  template <typename Copy>
  void Recurrent(NanoSlot& s, std::size_t offset, std::size_t size,
                 Copy&& copy) const {
    std::size_t begin = 0;
    for (const auto& block : s.buffers.recurrent) {
      const std::size_t end = begin + block.bytes;
      const std::size_t lo = std::max(begin, offset);
      const std::size_t hi = std::min(end, offset + size);
      if (lo < hi) {
        copy(static_cast<std::byte*>(block.data) + (lo - begin), lo - offset,
             hi - lo);
      }
      begin = end;
    }
  }

  std::shared_ptr<Engine> engine_;
  cache::Identity identity_;
  bool durable_;
  std::size_t vocab_{0};
  std::size_t recurrent_bytes_{0};
  std::vector<Component> components_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

NanoSlot::NanoSlot(NanoAdapter& adapter, cache::MutationGuard& guard,
                   std::unique_ptr<Engine::Session> s)
    : session(std::move(s)),
      buffers(adapter.engine().Buffers(*session)),
      adapter_(adapter),
      guard_(guard) {}

NanoSlot::~NanoSlot() { ReleaseAll(); }

void NanoSlot::BeforeWrite(Rows first, Rows end) {
  if (restoring || failed)
    throw std::logic_error("mistral5-nano slot is not ready for execution");
  for (const auto& c : adapter_.components()) {
    if (c.part == Part::kRows)
      guard_.BeforeOverwrite(c.descriptor.id, first, end);
  }
}

void NanoSlot::ReleaseAll() noexcept {
  const Rows rows = adapter_.engine().max_context();
  for (const auto& c : adapter_.components()) {
    if (c.part == Part::kRows)
      guard_.BeforeRelease(c.descriptor.id, 0, rows);
  }
}

class NanoState final : public g::TextRunnerState {
 public:
  NanoState(NanoSlot& slot, cache::Adapter& adapter)
      : slot_(&slot), adapter_(&adapter) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  [[nodiscard]] NanoSlot& slot() const { return *slot_; }

 private:
  NanoSlot* slot_;
  cache::Adapter* adapter_;
};

NanoState& Require(g::TextRunnerState& state) {
  auto* nano = dynamic_cast<NanoState*>(&state);
  if (nano == nullptr)
    throw std::invalid_argument("state belongs to another runner");
  return *nano;
}
const NanoState& Require(const g::TextRunnerState& state) {
  const auto* nano = dynamic_cast<const NanoState*>(&state);
  if (nano == nullptr)
    throw std::invalid_argument("state belongs to another runner");
  return *nano;
}

// Host-side time per decoded token, printed every 512 tokens when
// NANO_PROFILE is set: selection (the sampler), the forward pass, the checks
// around it, and the time outside the runner between two tokens.
struct RunnerProfile {
  enum { kSelect, kForward, kChecks, kOutside, kGuard, kCount };
  bool on{std::getenv("NANO_RUNNER_PROFILE") != nullptr};
  double seconds[kCount]{};
  std::size_t tokens{0};
  std::chrono::steady_clock::time_point last{};
  bool have_last{false};
  static std::chrono::steady_clock::time_point Now() {
    return std::chrono::steady_clock::now();
  }
  void Add(int what, std::chrono::steady_clock::time_point from) {
    seconds[what] += std::chrono::duration<double>(Now() - from).count();
  }
  void Enter() {
    if (on && have_last)
      Add(kOutside, last);
  }
  void Leave() {
    if (on) {
      last = Now();
      have_last = true;
    }
  }
  void Token() {
    if (!on || ++tokens % 512 != 0)
      return;
    const double n = 512.0;
    std::fprintf(stderr,
                 "[nano runner profile] per token: select %.3f ms, forward %.3f ms, "
                 "checks %.3f ms, cache guard %.3f ms, outside %.3f ms\n",
                 1e3 * seconds[kSelect] / n, 1e3 * seconds[kForward] / n,
                 1e3 * seconds[kChecks] / n, 1e3 * seconds[kGuard] / n,
                 1e3 * seconds[kOutside] / n);
    for (double& v : seconds)
      v = 0.0;
  }
};

class NanoRunner final : public g::HipTextModelRunner {
 public:
  NanoRunner(std::shared_ptr<Engine> engine, text::Tokenizer tokenizer,
             std::uint32_t max_context, cache::Identity identity, bool durable,
             std::unique_ptr<vision::Encoder> vision, std::string vision_identity)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        max_context_(max_context),
        identity_(std::move(identity)),
        durable_(durable),
        vision_(std::move(vision)),
        vision_identity_(std::move(vision_identity)) {
    if (vision_ && vision_->width() != engine_->Width())
      throw std::runtime_error("the mmproj's rows do not fit this model");
    std::string error;
    chat_ = text::ChatTemplate::Create(tokenizer_, &error);
    if (!chat_)
      throw std::runtime_error(error);
    tool_calls_ = tokenizer_.Find(text::kToolCallsOpen);
    tool_args_ = tokenizer_.Find(text::kToolArgs);
    call_close_ = tokenizer_.Find(text::kToolCallClose);
    think_ = tokenizer_.Find(text::kThinkOpen);
    think_close_ = tokenizer_.Find(text::kThinkClose);
    inst_ = tokenizer_.Find("[INST]");
    inst_close_ = tokenizer_.Find("[/INST]");
    available_tools_ = tokenizer_.Find("[AVAILABLE_TOOLS]");
    if (tool_calls_ < 0 || think_ < 0 || think_close_ < 0)
      throw std::runtime_error("the tokenizer lacks the tool or reasoning tokens");
    // Control tokens the model's own output never holds: everything but the
    // end of the turn, the reasoning pair and the call pair, whose turn
    // depends on the state (see SelectNext).
    for (std::size_t id = 0; id < tokenizer_.size(); ++id) {
      const auto t = static_cast<std::int32_t>(id);
      if (tokenizer_.IsControl(t) && t != tokenizer_.eos_id() && t != think_ &&
          t != think_close_ && t != tool_calls_ && t != tool_args_)
        never_generated_.push_back(t);
      // Ordinary tokens that could write U+E000 (EE 80 80), alone or with
      // the bytes before them: see SelectNext.
      if (!tokenizer_.IsControl(t)) {
        const std::string_view piece = tokenizer_.Piece(t, false);
        if (piece.find(kSentinel) != std::string_view::npos)
          sentinel_whole_.push_back(t);
        if (piece.starts_with("\x80"))
          sentinel_after2_.push_back(t);
        if (piece.starts_with("\x80\x80"))
          sentinel_after1_.push_back(t);
      }
    }
  }

  [[nodiscard]] g::TextRunnerDescriptor Descriptor() const override {
    g::TextRunnerDescriptor d;
    d.model_id = std::string(kModelId);
    d.state_abi = std::string(kStateAbi);
    d.max_context = max_context_;
    d.capabilities.supports_vision = vision_ != nullptr;
    d.capabilities.incremental_prefill = true;
    d.capabilities.final_token_advance_required = false;
    d.capabilities.incremental_text_is_exact = true;
    d.capabilities.prefix_reuse = true;
    sampling::TextSamplingValues v;
    v.temperature = 1.0F;
    v.top_k = 0;
    v.top_p = 1.0F;
    v.min_p = 0.005F;
    d.sampling_defaults = sampling::TextSamplingDefaults{v, v, v};
    d.scheduling = g::TextSchedulingProfile{.pass_tokens = kPassTokens,
                                            .max_layer_groups = 1,
                                            .max_yield_decode_width = 1};
    return d;
  }
  [[nodiscard]] g::TextRunnerResourceClaim ResourceClaim() const override {
    g::TextRunnerResourceClaim c;
    c.resident_weights_bytes =
        engine_->weight_bytes() + (vision_ ? vision_->weight_bytes() : 0);
    c.per_request_state_bytes =
        engine_->session_bytes() + engine_->config().vocab_size * sizeof(float);
    // The tower's buffers for the largest image it takes, freed after each.
    c.temporary_scratch_bytes = 0;
    if (vision_) {
      const vision::ImageRules& rules = vision_->rules();
      const int side = rules.longest_edge * 4;
      c.temporary_scratch_bytes =
          vision_->ScratchBytes(vision::PlanImage(rules, side, side));
    }
    if (const std::size_t free_bytes = Engine::FreeDeviceBytes(); free_bytes != 0)
      c.state_capacity_bytes = free_bytes;
    c.retained_snapshot_capacity_bytes = g::HostSnapshotBudgetBytes();
    c.retained_snapshot_ceiling_bytes = g::HostSnapshotCeilingBytes();
    c.requires_device_runtime_lock = true;
    return c;
  }
  [[nodiscard]] std::vector<g::TextExecutionPlan> SupportedPlans()
      const override {
    return {{.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_.size(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              PieceOf(static_cast<std::int32_t>(id)),
              static_cast<std::int32_t>(id) == tokenizer_.eos_id()};
        });
  }
  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(text::kToolDialectId);
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return text::ReasoningTags(kStreamedThinkOpen, kStreamedThinkClose);
  }
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return text::ReasoningDelimiters(kStreamedThinkOpen, kStreamedThinkClose);
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_.size());
  }

  // Raw text maps control-token spellings to their tokens and gets no BOS:
  // the host also tokenizes the reasoning tags this way.
  [[nodiscard]] std::vector<g::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    // The streamed spellings (runner.hpp) map back to their tokens.
    if (text.find(kSentinel) != std::string_view::npos) {
      std::string plain(text);
      for (std::size_t at = 0;
           (at = plain.find(kStreamedToolCalls, at)) != std::string::npos;)
        plain.replace(at, kStreamedToolCalls.size(), text::kToolCallsOpen);
      for (std::size_t at = 0;
           (at = plain.find(kSentinel, at)) != std::string::npos;)
        plain.erase(at, kSentinel.size());
      const auto ids = tokenizer_.Tokenize(plain, false, true);
      return {ids.begin(), ids.end()};
    }
    const auto ids = tokenizer_.Tokenize(text, false, true);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<g::TextRunnerToken>>
  RenderAndTokenize(const g::ChatRequest& request) const override {
    text::RenderOptions options;
    options.call_close = close_calls_;
    const auto ids = chat_->Render(request, options);
    if (ids.empty())
      return std::nullopt;
    return std::vector<g::TextRunnerToken>(ids.begin(), ids.end());
  }
  [[nodiscard]] std::string Decode(
      std::span<const g::TextRunnerToken> tokens) const override {
    std::string out;
    for (const g::TextRunnerToken token : tokens)
      out += PieceOf(static_cast<std::int32_t>(token));
    return out;
  }

  // Images: each is decoded and resized here (its grid sets how many tokens
  // the template writes) and encoded when a prefill reaches it.
  [[nodiscard]] std::optional<g::TextPreparedPrompt> PreparePrompt(
      const g::ChatRequest& request) const override {
    std::vector<std::shared_ptr<ImageEntry>> images;
    std::vector<text::ImageGrid> grids;
    for (const auto& message : request.messages) {
      for (const auto& part : message.images) {
        if (!vision_)
          throw std::invalid_argument(
              "image input requires the model's mmproj (--mmproj)");
        if (!part.bytes || part.bytes->empty())
          throw std::invalid_argument("empty image");
        core::Image decoded;
        try {
          decoded = core::DecodeImage(*part.bytes);
        } catch (const std::exception& e) {
          throw std::invalid_argument(std::string("image decode failed: ") +
                                      e.what());
        }
        // detail: low caps the longer side at 504 pixels (at most 18 x 18
        // image rows).
        vision::ImageRules rules = vision_->rules();
        if (part.detail == g::ChatMessage::ImageDetail::kLow)
          rules.longest_edge = std::min(rules.longest_edge, 504);
        auto entry = std::make_shared<ImageEntry>();
        const int w = static_cast<int>(decoded.width);
        const int h = static_cast<int>(decoded.height);
        entry->plan = vision::PlanImage(rules, w, h);
        if (entry->plan.tokens_x <= 0 || entry->plan.tokens_y <= 0)
          throw std::invalid_argument("image has no pixels");
        entry->pixels = vision::PrepareImage(rules, entry->plan, decoded.pixels, w, h);
        entry->count = entry->plan.rows() - 1;
        crypto::Sha256Hasher hash;
        const std::uint64_t dims[4] = {
            decoded.width, decoded.height,
            static_cast<std::uint64_t>(entry->plan.width),
            static_cast<std::uint64_t>(entry->plan.height)};
        hash.Update({reinterpret_cast<const std::uint8_t*>(dims), sizeof dims});
        hash.Update(decoded.pixels);
        entry->digest = hash.Finish();
        grids.push_back({static_cast<std::size_t>(entry->plan.tokens_x),
                         static_cast<std::size_t>(entry->plan.tokens_y)});
        images.push_back(std::move(entry));
      }
    }
    if (images.empty()) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens)
        return std::nullopt;
      return g::TextPreparedPrompt{std::move(*tokens), {}};
    }
    std::vector<std::size_t> first;
    text::RenderOptions options;
    options.call_close = close_calls_;
    options.images = &grids;
    options.image_first = &first;
    const auto ids = chat_->Render(request, options);
    if (ids.empty())
      return std::nullopt;
    if (first.size() != images.size())
      throw std::logic_error("image placeholders lost");
    auto context = std::make_shared<NanoPromptContext>();
    for (std::size_t i = 0; i < images.size(); ++i)
      images[i]->first = first[i];
    context->images = std::move(images);
    context->vision_identity = vision_identity_;
    context->IdentifyImages();
    return g::TextPreparedPrompt{
        std::vector<g::TextRunnerToken>(ids.begin(), ids.end()),
        std::move(context)};
  }
  /// Counts without GPU work: images are decoded for their grids, never
  /// encoded. (The base class counts through its own PreparePrompt, which
  /// refuses images.)
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const g::ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }

  // Called for every request, before and after any restore: the request
  // starts outside a tool call whatever the slot's last request generated.
  // (A request whose whole prompt is a cached frontier never reaches Prefill;
  // without this it inherited the previous request's "after a call" state and
  // could only select [TOOL_CALLS] or the end of the turn.)
  void SetPromptContext(
      g::TextRunnerState& state,
      std::shared_ptr<const g::TextPromptContext> context) const override {
    const auto* c = dynamic_cast<const NanoPromptContext*>(context.get());
    if (context != nullptr && c == nullptr)
      throw std::invalid_argument("model does not support this prompt context");
    NanoSlot& slot = Require(state).slot();
    slot.call = {};
    slot.tail = {0, 0};
    slot.prompt = c != nullptr
                      ? std::static_pointer_cast<const NanoPromptContext>(context)
                      : nullptr;
  }

  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return MakeResources(ledger, std::nullopt);
  }
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(cache::ResourceLedger& ledger,
                                           std::size_t,
                                           std::size_t sessions) const override {
    return MakeResources(ledger, gufo::hip::PlanComponentTransfers(sessions));
  }
  [[nodiscard]] std::unique_ptr<g::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& nano = dynamic_cast<NanoAdapter&>(adapter);
    return std::make_unique<NanoState>(nano.AsSlot(slot), adapter);
  }
  void ReconcileComponentState(g::TextRunnerState& state,
                               std::size_t position) const override {
    if (engine_->Position(*Require(state).slot().session) != position)
      throw std::logic_error(
          "mistral5-nano restored position does not match the cache frontier");
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const g::TextRunnerState& state) const override {
    return !Require(state).slot().logits.empty();
  }

  [[nodiscard]] g::TextPrefillStep Prefill(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    NanoSlot& slot = Require(state).slot();
    if (offset != engine_->Position(*slot.session))
      throw std::logic_error(
          "mistral5-nano prefill offset does not match the session position");
    if (offset >= prompt.size())
      throw std::logic_error("mistral5-nano prefill has no input");
    const std::size_t consumed = std::min<std::size_t>(
        {prompt.size() - offset, std::max<std::size_t>(max_input_tokens, 1),
         kPassTokens});
    slot.BeforeWrite(offset, offset + consumed);
    slot.logits.clear();
    slot.call = {};
    std::vector<float> logits;
    try {
      // Image rows this pass covers, encoded on first use. `keep` holds them
      // until the pass has read them.
      std::vector<Engine::InputRows> inputs;
      std::vector<std::shared_ptr<const vision::ImageRows>> keep;
      if (slot.prompt) {
        for (const auto& e : slot.prompt->images) {
          const std::size_t begin = std::max(e->first, offset);
          const std::size_t end = std::min(e->first + e->count, offset + consumed);
          if (begin >= end)
            continue;
          auto rows = RowsOf(*e);
          inputs.push_back({begin - offset, end - begin,
                            rows->data() + (begin - e->first) * rows->width()});
          keep.push_back(std::move(rows));
        }
      }
      engine_->Forward(*slot.session, prompt.subspan(offset, consumed), false,
                       &logits, nullptr, Engine::Path::kBatched, inputs);
    } catch (...) {
      state.Invalidate();
      throw;
    }
    for (const g::TextRunnerToken token : prompt.subspan(offset, consumed))
      Track(slot.track, static_cast<std::int32_t>(token));
    CheckFinite(state, logits);
    slot.logits = std::move(logits);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }
  [[nodiscard]] g::TextDecodeSelection SelectNext(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    NanoSlot& slot = Require(state).slot();
    if (engine_->Position(*slot.session) >= max_context_)
      return {.stop = true, .token = {}, .piece = {}, .logprobs = {}};
    if (slot.logits.empty())
      throw std::runtime_error("mistral5-nano token selection has no logits");
    profile_.Enter();
    const auto begin = RunnerProfile::Now();
    // Mistral's format ends a call with its JSON object: what may follow is
    // another call or the end of the turn, as in llama.cpp's grammar for this
    // template. The host's call grammar adds a closing newline and then
    // admits text, which the model, having never seen that newline, sometimes
    // writes. Past the object only the closing literal, [TOOL_CALLS] and EOS
    // stay selectable, and past the literal only the last two (from the row
    // before the literal, see Advance).
    const std::vector<float>* row = &slot.logits;
    if (slot.call.phase >= 3 && !sampler.ForcedToken() && guard_calls_) {
      thread_local std::vector<float> masked;
      masked.assign(slot.logits.size(), -std::numeric_limits<float>::infinity());
      const auto keep = [&](std::int32_t id) {
        if (id >= 0 && static_cast<std::size_t>(id) < masked.size())
          masked[static_cast<std::size_t>(id)] = slot.logits[static_cast<std::size_t>(id)];
      };
      keep(tokenizer_.eos_id());
      keep(tool_calls_);
      if (slot.call.phase == 3)
        keep(call_close_);
      row = &masked;
    }
    // Control tokens that cannot come next are not selectable (a token the
    // host forces, such as the end of a reasoning budget, is its business):
    // prompt framing never; [TOOL_CALLS] only when the prompt declared tools;
    // [ARGS] only in a call's header; [THINK] and [/THINK] only where a block
    // can open or close. Their logits are put back after the draw, so the row
    // a checkpoint keeps is the model's.
    thread_local std::vector<std::pair<std::int32_t, float>> barred;
    barred.clear();
    if (!sampler.ForcedToken() && row == &slot.logits && guard_control_) {
      const auto bar = [&](std::int32_t id) {
        if (id < 0 || static_cast<std::size_t>(id) >= slot.logits.size())
          return;
        float& v = slot.logits[static_cast<std::size_t>(id)];
        barred.emplace_back(id, v);
        v = -std::numeric_limits<float>::infinity();
      };
      for (const std::int32_t id : never_generated_)
        bar(id);
      if (!slot.track.tools_seen || slot.call.phase == 1 ||
          slot.call.phase == 2)
        bar(tool_calls_);
      if (slot.call.phase != 1)
        bar(tool_args_);
      const bool in_call = slot.call.phase == 1 || slot.call.phase == 2;
      if (slot.track.think_open || in_call)
        bar(think_);
      if (!slot.track.think_open || in_call)
        bar(think_close_);
      // U+E000 marks the streamed control spellings (runner.hpp); ordinary
      // text never writes it, so a quoted "[THINK]" stays text.
      for (const std::int32_t id : sentinel_whole_)
        bar(id);
      if (slot.tail[1] == 0xEE)
        for (const std::int32_t id : sentinel_after1_)
          bar(id);
      if (slot.tail[0] == 0xEE && slot.tail[1] == 0x80)
        for (const std::int32_t id : sentinel_after2_)
          bar(id);
    }
    const auto token = SelectToken(*row, sampler);
    const bool stop = state.stop_at_eos() &&
                      static_cast<std::int32_t>(token) == tokenizer_.eos_id();
    auto logprobs = sampling::CollectLogprobs(slot.logits, token,
                                              sampler.config().logprobs);
    for (const auto& [id, v] : barred)
      slot.logits[static_cast<std::size_t>(id)] = v;
    if (profile_.on)
      profile_.Add(RunnerProfile::kSelect, begin);
    profile_.Leave();
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{}
                          : PieceOf(static_cast<std::int32_t>(token)),
            .logprobs = std::move(logprobs)};
  }
  [[nodiscard]] std::optional<g::TextDecodeSelection> PreviewFirstToken(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  void Advance(g::TextRunnerState& state,
               g::TextRunnerToken token) const override {
    NanoSlot& slot = Require(state).slot();
    profile_.Enter();
    auto begin = RunnerProfile::Now();
    const std::size_t position = engine_->Position(*slot.session);
    slot.BeforeWrite(position, position + 1);
    if (profile_.on) {
      profile_.Add(RunnerProfile::kGuard, begin);
      begin = RunnerProfile::Now();
    }
    // The token after a call's JSON object is the host grammar's closing
    // literal, which the model never saw in training: the next token is
    // chosen from the row before it, the one the model's own format ends on.
    const bool keep_row = slot.call.phase == 3 && guard_calls_;
    std::vector<float> before_close;
    if (keep_row)
      before_close = slot.logits;
    TrackCall(slot.call, static_cast<std::int32_t>(token));
    Track(slot.track, static_cast<std::int32_t>(token));
    if (tokenizer_.IsControl(static_cast<std::int32_t>(token))) {
      slot.tail = {0, 0};
    } else {
      for (const char c : tokenizer_.Piece(static_cast<std::int32_t>(token), false))
        slot.tail = {slot.tail[1], static_cast<unsigned char>(c)};
    }
    // The row is reused: the pass overwrites all of it.
    std::vector<float> logits = std::move(slot.logits);
    slot.logits.clear();
    const std::uint32_t one[] = {token};
    if (profile_.on) {
      profile_.Add(RunnerProfile::kChecks, begin);
      begin = RunnerProfile::Now();
    }
    try {
      engine_->Forward(*slot.session, one, false, &logits);
    } catch (...) {
      state.Invalidate();
      throw;
    }
    if (profile_.on) {
      profile_.Add(RunnerProfile::kForward, begin);
      begin = RunnerProfile::Now();
    }
    CheckFinite(state, logits);
    slot.logits = keep_row ? std::move(before_close) : std::move(logits);
    if (profile_.on)
      profile_.Add(RunnerProfile::kChecks, begin);
    profile_.Token();
    profile_.Leave();
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const g::TextRunnerState& state) const override {
    return engine_->Position(*Require(state).slot().session);
  }

 private:
  // Follows a prompt or generated token: tools are declared once, before the
  // first user turn; a reasoning block is open from [THINK] to [/THINK], a
  // call or the end of the turn.
  void Track(NanoSlot::OutputTrack& track, std::int32_t token) const {
    if (token == available_tools_) {
      track.tools_seen = true;
    } else if (token == think_) {
      track.think_open = true;
    } else if (token == think_close_ || token == tool_calls_ ||
               token == tokenizer_.eos_id() || token == inst_ ||
               token == inst_close_) {
      track.think_open = false;
    }
  }
  // Follows a generated token through `[TOOL_CALLS] name [ARGS] {json}`.
  void TrackCall(NanoSlot::CallTrack& call, std::int32_t token) const {
    if (token == tool_calls_) {
      call = {};
      call.phase = 1;
      return;
    }
    switch (call.phase) {
      case 1:
        if (token == tool_args_) {
          call = {};
          call.phase = 2;
        }
        return;
      case 2: {
        const std::string_view piece = tokenizer_.Piece(token, false);
        for (std::size_t i = 0; i < piece.size(); ++i) {
          const char c = piece[i];
          if (call.in_string) {
            if (call.escape) {
              call.escape = false;
            } else if (c == '\\') {
              call.escape = true;
            } else if (c == '"') {
              call.in_string = false;
            }
          } else if (c == '"') {
            call.in_string = true;
          } else if (c == '{' || c == '[') {
            ++call.depth;
          } else if ((c == '}' || c == ']') && --call.depth <= 0) {
            // Bytes after the object in the same token are the closing
            // literal (or text the grammar let through).
            call.phase = i + 1 < piece.size() ? 4 : 3;
            return;
          }
        }
        return;
      }
      case 3:
        call.phase = 4;
        return;
      default:
        return;
    }
  }
  // A token's text. Control tokens keep their spelling, except [TOOL_CALLS],
  // which the host can only take as a marker containing '<'.
  [[nodiscard]] std::string PieceOf(std::int32_t id) const {
    if (id == tool_calls_)
      return std::string(kStreamedToolCalls);
    if (id == think_)
      return std::string(kStreamedThinkOpen);
    if (id == think_close_)
      return std::string(kStreamedThinkClose);
    if (id < 0 || static_cast<std::size_t>(id) >= tokenizer_.size())
      return {};
    return std::string(tokenizer_.Piece(id, true));
  }
  static void CheckFinite(g::TextRunnerState& state,
                          const std::vector<float>& logits) {
    // The largest logit is finite unless the pass diverged: no NaN, no +inf.
    if (logits.empty() || ScanRow(logits).nonfinite) {
      state.Invalidate();
      throw sampling::NonfiniteLogits("mistral5-nano produced nonfinite logits");
    }
  }
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources> MakeResources(
      cache::ResourceLedger& ledger,
      std::optional<gufo::hip::ComponentTransferPlan> transfers) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return g::HostSnapshotCeilingBytes(); };
    hooks.warn = [](std::string_view m) {
      std::fprintf(stderr, "[mistral5-nano cache] %.*s\n",
                   static_cast<int>(m.size()), m.data());
    };
    hooks.info = hooks.warn;
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<NanoAdapter>(engine_, identity_, durable_), ledger,
        std::move(hooks));
  }

  // The image's rows: from the entry, from the few most recent images, or
  // from the tower.
  [[nodiscard]] std::shared_ptr<const vision::ImageRows> RowsOf(
      ImageEntry& e) const {
    const std::lock_guard lock(e.mutex);
    if (e.rows)
      return e.rows;
    {
      const std::lock_guard recent(recent_mutex_);
      for (const auto& [digest, rows] : recent_) {
        if (digest == e.digest) {
          e.rows = rows;
          break;
        }
      }
    }
    if (!e.rows) {
      const auto begin = std::chrono::steady_clock::now();
      e.rows = vision_->Encode(e.plan, e.pixels);
      if (e.rows->rows() != e.count)
        throw std::logic_error("image rows do not match their tokens");
      if (std::getenv("NANO_VISION_LOG") != nullptr) {
        std::fprintf(stderr, "[nano vision] %dx%d pixels, %zu rows, %.2f s\n",
                     e.plan.width, e.plan.height, e.count,
                     std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - begin).count());
      }
      const std::lock_guard recent(recent_mutex_);
      recent_.emplace_front(e.digest, e.rows);
      if (recent_.size() > kRecentImages)
        recent_.pop_back();
    }
    return e.rows;
  }

  static constexpr std::size_t kRecentImages = 8;
  std::shared_ptr<Engine> engine_;
  mutable RunnerProfile profile_;
  text::Tokenizer tokenizer_;
  std::optional<text::ChatTemplate> chat_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  bool durable_;
  std::unique_ptr<vision::Encoder> vision_;
  std::string vision_identity_;
  mutable std::mutex recent_mutex_;
  mutable std::deque<std::pair<std::array<std::uint8_t, 32>,
                               std::shared_ptr<const vision::ImageRows>>> recent_;
  std::int32_t tool_calls_{-1};
  std::int32_t tool_args_{-1};
  std::int32_t call_close_{-1};
  // NANO_FREE_AFTER_CALL=1 lets text follow a call, to show what the guard
  // in SelectNext removes.
  bool guard_calls_{std::getenv("NANO_FREE_AFTER_CALL") == nullptr};
  /// Assistant history is rendered with the newline the call grammar puts
  /// after each generated call (RenderOptions::call_close), so a replayed
  /// turn reads as it was generated. NANO_TEMPLATE_CALLS=1: as the template.
  bool close_calls_{std::getenv("NANO_TEMPLATE_CALLS") == nullptr};
  std::int32_t think_{-1};
  std::int32_t think_close_{-1};
  std::int32_t available_tools_{-1};
  std::int32_t inst_{-1};
  std::int32_t inst_close_{-1};
  std::vector<std::int32_t> never_generated_;
  /// Ordinary tokens holding U+E000, starting with 80 80, starting with 80.
  std::vector<std::int32_t> sentinel_whole_, sentinel_after1_, sentinel_after2_;
  // NANO_FREE_CONTROL=1 leaves every control token selectable, to show what
  // the bar in SelectNext removes.
  bool guard_control_{std::getenv("NANO_FREE_CONTROL") == nullptr};
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error != nullptr)
      *error = "mistral5-nano: " + why;
    return nullptr;
  };
  try {
    if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled)
      return fail("drafting is not ported yet; run without a speculative backend");
    if (options.lora.Requested())
      return fail("LoRA adapters are not supported");
    std::shared_ptr<const core::GgufReader> reader = options.reader;
    std::string why;
    if (!reader) {
      core::GgufOpenOptions open;
      open.allow_unsized_tensors = true;
      std::shared_ptr<core::GgufReader> opened =
          core::GgufReader::OpenFile(options.model_path, &why, open);
      if (!opened)
        return fail("cannot open " + options.model_path + ": " + why);
      reader = std::move(opened);
    }
    const auto layout = LoadLayout(*reader, &why);
    if (!layout)
      return fail(why);
    auto tokenizer = text::Tokenizer::Load(*reader, &why);
    if (!tokenizer)
      return fail("tokenizer: " + why);
    EngineOptions engine_options;
    engine_options.max_context =
        options.max_context != 0
            ? std::min(options.max_context, layout->config.context_length)
            : std::min(layout->config.context_length, kDefaultContext);
    engine_options.chunk_tokens = kPassTokens;
    std::shared_ptr<Engine> engine = Engine::Create(*layout, engine_options, &why);
    if (!engine)
      return fail(why);

    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (!options.disk_cache.directory.empty() && fingerprint.empty())
      fingerprint = core::GgufIdentityHex(*reader);
    std::ostringstream id;
    id << "schema=mistral5-nano-component-cache-v1\n";
    if (!fingerprint.empty()) {
      id << "artifact_id=" << ext::kGgufIdentityScheme << ':' << fingerprint
         << '\n';
    } else {
      id << "artifact_id=process:" << options.model_path << ':'
         << static_cast<const void*>(engine.get()) << '\n';
    }
    id << "state_abi=" << kStateAbi << '\n'
       << "context_tokens=" << engine->max_context() << '\n'
       << "attention_window=" << engine->attention_window() << '\n'
       << "prefill=batched-q8-activations-v1\n";
    const std::string canonical = id.str();
    // The vision tower (--mmproj). Its identity, which image cache keys start
    // with, names the file by size and the grid rule.
    std::unique_ptr<vision::Encoder> tower;
    std::string tower_identity;
    if (!options.vision_model_path.empty()) {
      tower = vision::Encoder::Load(options.vision_model_path, &why);
      if (!tower)
        return fail("mmproj: " + why);
      std::error_code ec;
      const auto size = std::filesystem::file_size(options.vision_model_path, ec);
      std::ostringstream v;
      v << "mistral5-nano-vision-v1:bytes=" << (ec ? 0 : size)
        << ":max_tokens=" << tower->rules().max_tokens;
      tower_identity = v.str();
    }
    return std::make_shared<NanoRunner>(
        std::move(engine), std::move(*tokenizer), engine_options.max_context,
        cache::Identity(canonical.begin(), canonical.end()),
        !fingerprint.empty(), std::move(tower), std::move(tower_identity));
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace gufo::models::mistral5_nano
