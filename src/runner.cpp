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
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host_budget.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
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
#include "tokenizer.hpp"

namespace gufo::models::mistral5_nano {
namespace {

namespace g = gufo::ext;
using cache::Rows;
using cache::TransferResult;

constexpr std::string_view kStateAbi = "mistral5-nano-hip-state-v1";
constexpr std::string_view kModelId = "mistral5-nano";
constexpr Rows kRowsPerChunk = 256;
// Tokens of one prefill pass: the engine's chunk.
constexpr std::size_t kPassTokens = 2048;
// Context of a session when the caller names none; the model's own (1M
// tokens) would take 21 GiB of state per session.
constexpr std::uint32_t kDefaultContext = 65536;

struct StateMeta {
  static constexpr std::uint32_t kVersion = 1;
  std::uint32_t version{kVersion};
  std::uint32_t logits_valid{0};
  std::uint64_t position{0};
  std::uint8_t reserved[48]{};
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
        s.meta.logits_valid > 1)
      return refuse();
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

// One pass over a logit row: its largest value (NaN ignored) and whether it
// holds a NaN or +inf.
struct RowScan {
  float maximum{-std::numeric_limits<float>::infinity()};
  bool nonfinite{false};
};

RowScan ScanRowScalar(const float* p, std::size_t n, RowScan scan) {
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t bits;
    std::memcpy(&bits, p + i, sizeof(bits));
    scan.nonfinite = scan.nonfinite || (bits & 0x7fffffffU) > 0x7f800000U ||
                     bits == 0x7f800000U;
    scan.maximum = p[i] > scan.maximum ? p[i] : scan.maximum;
  }
  return scan;
}

#if defined(__x86_64__)
__attribute__((target("avx2"))) RowScan ScanRowAvx2(const float* p, std::size_t n) {
  __m256 best = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  __m256i bad = _mm256_setzero_si256();
  const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);
  const __m256i infinity = _mm256_set1_epi32(0x7f800000);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(p + i);
    best = _mm256_max_ps(v, best);  // keeps `best` when v is NaN
    const __m256i bits = _mm256_castps_si256(v);
    bad = _mm256_or_si256(
        bad, _mm256_or_si256(
                 _mm256_cmpgt_epi32(_mm256_and_si256(bits, magnitude), infinity),
                 _mm256_cmpeq_epi32(bits, infinity)));
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, best);
  RowScan scan;
  for (const float v : lanes)
    scan.maximum = v > scan.maximum ? v : scan.maximum;
  scan.nonfinite = _mm256_testz_si256(bad, bad) == 0;
  return ScanRowScalar(p + i, n - i, scan);
}

// Appends, in order, the entries of the row that are >= floor.
__attribute__((target("avx2"))) void CollectAvx2(
    const float* p, std::size_t n, float floor,
    std::vector<g::TextRunnerToken>* ids, std::vector<float>* values) {
  const __m256 f = _mm256_set1_ps(floor);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    auto mask = static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i), f, _CMP_GE_OQ)));
    while (mask != 0) {
      const auto k = static_cast<std::size_t>(__builtin_ctz(mask));
      mask &= mask - 1;
      ids->push_back(static_cast<g::TextRunnerToken>(i + k));
      values->push_back(p[i + k]);
    }
  }
  for (; i < n; ++i) {
    if (p[i] >= floor) {
      ids->push_back(static_cast<g::TextRunnerToken>(i));
      values->push_back(p[i]);
    }
  }
}
#endif

RowScan ScanRow(const std::vector<float>& row) {
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx2"))
    return ScanRowAvx2(row.data(), row.size());
#endif
  return ScanRowScalar(row.data(), row.size(), {});
}

void CollectAtLeast(const std::vector<float>& row, float floor,
                    std::vector<g::TextRunnerToken>* ids,
                    std::vector<float>* values) {
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx2")) {
    CollectAvx2(row.data(), row.size(), floor, ids, values);
    return;
  }
#endif
  for (std::size_t i = 0; i < row.size(); ++i) {
    if (row[i] >= floor) {
      ids->push_back(static_cast<g::TextRunnerToken>(i));
      values->push_back(row[i]);
    }
  }
}

class NanoRunner final : public g::HipTextModelRunner {
 public:
  NanoRunner(std::shared_ptr<Engine> engine, text::Tokenizer tokenizer,
             std::uint32_t max_context, cache::Identity identity, bool durable)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        max_context_(max_context),
        identity_(std::move(identity)),
        durable_(durable) {
    std::string error;
    chat_ = text::ChatTemplate::Create(tokenizer_, &error);
    if (!chat_)
      throw std::runtime_error(error);
    tool_calls_ = tokenizer_.Find(text::kToolCallsOpen);
    think_ = tokenizer_.Find(text::kThinkOpen);
    if (tool_calls_ < 0 || think_ < 0)
      throw std::runtime_error("the tokenizer lacks the tool or reasoning tokens");
  }

  [[nodiscard]] g::TextRunnerDescriptor Descriptor() const override {
    g::TextRunnerDescriptor d;
    d.model_id = std::string(kModelId);
    d.state_abi = std::string(kStateAbi);
    d.max_context = max_context_;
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
    c.resident_weights_bytes = engine_->weight_bytes();
    c.per_request_state_bytes =
        engine_->session_bytes() + engine_->config().vocab_size * sizeof(float);
    c.temporary_scratch_bytes = 0;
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
    return text::ReasoningTags();
  }
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return text::ReasoningDelimiters();
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_.size());
  }

  // Raw text maps control-token spellings to their tokens and gets no BOS:
  // the host also tokenizes the reasoning tags this way.
  [[nodiscard]] std::vector<g::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto ids = tokenizer_.Tokenize(text, false, true);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<g::TextRunnerToken>>
  RenderAndTokenize(const g::ChatRequest& request) const override {
    const auto ids = chat_->Render(request);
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
    std::vector<float> logits;
    try {
      engine_->Forward(*slot.session, prompt.subspan(offset, consumed), false,
                       &logits, nullptr, Engine::Path::kBatched);
    } catch (...) {
      state.Invalidate();
      throw;
    }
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
    const auto token = Select(slot.logits, sampler);
    const bool stop = state.stop_at_eos() &&
                      static_cast<std::int32_t>(token) == tokenizer_.eos_id();
    if (profile_.on)
      profile_.Add(RunnerProfile::kSelect, begin);
    profile_.Leave();
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{}
                          : PieceOf(static_cast<std::int32_t>(token)),
            .logprobs = sampling::CollectLogprobs(slot.logits, token,
                                                  sampler.config().logprobs)};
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
    slot.logits = std::move(logits);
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
  // A token's text. Control tokens keep their spelling, except [TOOL_CALLS],
  // which the host can only take as a marker containing '<'.
  [[nodiscard]] std::string PieceOf(std::int32_t id) const {
    if (id == tool_calls_)
      return std::string(kStreamedToolCalls);
    if (id < 0 || static_cast<std::size_t>(id) >= tokenizer_.size())
      return {};
    return std::string(tokenizer_.Piece(id, true));
  }
  // The token the sampler draws from `logits`. With plain temperature and
  // min-p sampling (Nano's defaults) the sampler only keeps tokens within
  // temperature * ln(min_p) of the best logit, sums their weights in token
  // order and walks them in token order, so it draws the same token, from the
  // same random number, when it is given just those tokens in that order. A
  // row of 262,144 logits then costs two passes here instead of the sampler's
  // exponentials, sums and divisions over all of them. Every other
  // configuration, and any state that fixes the next token, takes the whole
  // row.
  [[nodiscard]] g::TextRunnerToken Select(const std::vector<float>& logits,
                                          sampling::SamplerState& sampler) const {
    const sampling::SamplingConfig& c = sampler.config();
    const bool compact =
        c.temperature > 0.0F && c.top_k == 0 && c.top_p == 1.0F &&
        c.min_p > 0.0F && c.min_p < 1.0F && c.min_keep <= 1 &&
        !c.penalties_enabled() && sampler.penalties().empty() &&
        !sampler.HasConstraint() && !sampler.ForcedToken() &&
        !sampler.SaveDrawState().pending &&
        std::getenv("NANO_FULL_ROW_SAMPLING") == nullptr;
    if (!compact)
      return static_cast<g::TextRunnerToken>(sampler.Sample(logits));
    const float maximum = ScanRow(logits).maximum;
    // The sampler's threshold, less a margin: a token just under the
    // threshold gets a zero weight there, which changes nothing.
    const double threshold = static_cast<double>(maximum) +
                             static_cast<double>(c.temperature) *
                                 std::log(static_cast<double>(c.min_p));
    const auto floor = static_cast<float>(threshold - 1.0e-2);
    if (!(maximum <= std::numeric_limits<float>::max()) || !(floor < maximum))
      return static_cast<g::TextRunnerToken>(sampler.Sample(logits));
    thread_local std::vector<g::TextRunnerToken> kept_ids_;
    thread_local std::vector<float> kept_logits_;
    kept_ids_.clear();
    kept_logits_.clear();
    // +inf was excluded above; NaN fails the comparison, as the sampler skips
    // it.
    CollectAtLeast(logits, floor, &kept_ids_, &kept_logits_);
    const auto index = static_cast<std::size_t>(sampler.Sample(kept_logits_));
    return kept_ids_.at(index);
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

  std::shared_ptr<Engine> engine_;
  mutable RunnerProfile profile_;
  text::Tokenizer tokenizer_;
  std::optional<text::ChatTemplate> chat_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  bool durable_;
  std::int32_t tool_calls_{-1};
  std::int32_t think_{-1};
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
    if (!options.vision_model_path.empty())
      return fail("image input is not ported yet; run without --mmproj");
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
    return std::make_shared<NanoRunner>(
        std::move(engine), std::move(*tokenizer), engine_options.max_context,
        cache::Identity(canonical.begin(), canonical.end()),
        !fingerprint.empty());
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace gufo::models::mistral5_nano
