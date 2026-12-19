# Port plan: Mistral 5 Nano (NemoChonk Nano 95B-A7B) on Gufo

Reference: llama.cpp 3ea58b123 `src/models/nemochonk.cpp`. Gufo base: main c8c2f019
(ext API 0.3.113). Target: Strix Halo gfx1151.

Baseline to beat (llama.cpp HIP, dense weights requantized to Q4_K, experts MXFP4):
decode 37 tok/s (35 at 15K context), prefill 540 tok/s.

## Architecture facts

- 40 trunk layers + 1 MTP layer, width 3072, vocab 262144, no RoPE anywhere.
- 3 static residual streams: per sublayer a read vector, write vector and diagonal mix.
- Layer mixers: attention (A) at 3, 7, 12, 17, 22, 27, 32, 36 and 40 (MTP); gated delta
  net (G) elsewhere. A: 16 query heads, 1 KV head, head 256, scale 1/sqrt(256), plus a
  per-token indexer (4 heads x 128, top-k 2048) that only matters beyond 2048 tokens.
  G: 24 groups, state 128x128 (values padded 64 -> 128), 3 updates per token (decay on the
  first, read on the last), conv kernel 4 + SiLU, L2-normalised q and k.
- FFN: dense ReLU^2 12288 at 0, 1, 38, 39; none at 2, 6, 11, 16, 21, 26, 31, 35; MoE
  elsewhere (512 experts, top 10, sigmoid gate with score-space bias, weights normalised
  then x3.16; experts run in a 768 latent: latent_down -> up 4096 -> relu^2 -> down ->
  RMS norm -> latent_up; one shared full-width expert). relu^2 is relu(16 tanh(x/16))^2.
- Tokenizer: byte-level BPE, pre-tokenizer `tekken-num3`. Chat: Mistral control tokens.

## Milestones

- [x] M0 scaffold: manifest, probe, provider registration; builds out of tree.
- [x] M1 oracle: `tools/oracle/llama_dump.cpp` dumps llama.cpp per-layer stream state and logits;
      `tools/reference/nano_ref.py` is an independent NumPy forward read from the GGUF and
      is the specification (it can save its own layer outputs and logits). llama.cpp is the
      looser reference: on the 46-token prompt its HIP dump differs from the NumPy forward
      by 0.3% at layer 0 and up to 5% later (top-1 agreement 45/46), its CPU-only dump by
      0.8% at layer 0 and up to 18% at layer 39 (44/46), and the two llama.cpp dumps differ
      from each other by up to 21% (43/46). So the gap is not the GPU path, as first
      assumed; the likely cause is llama.cpp quantizing activations in its quantized matmul
      on both backends (not confirmed in its source).
- [~] M2 loader. Done: `src/model.{hpp,cpp}` reads the `nemochonk.*`/tokenizer metadata into
      `NanoConfig` (per-layer mixer and FFN kind, control token ids; the delta net's update
      count is derived from `ssm_beta`) and binds all 1075 tensors into `ModelLayout` with
      shape, type and byte size (MXFP4 = 17 bytes per 32 values), naming the first missing
      or mis-shaped tensor. `mistral5_nano_load_check` covers a synthetic model and 12
      broken variants, and on the real file checks the facts above; its tensor count and
      bytes per type equal the gguf Python reader's (`tools/check/gguf_summary.py`) for
      both the dense-Q4K and the original BF16 file. Not done: upload to device (moves to
      M3 with the first kernels), and storage types are not yet restricted per tensor
      beyond "small vectors are float".
- [x] M3 reference forward on GPU (`src/engine.{hpp,hip.cpp}`): weights uploaded in 13 s
      (48.9 GiB; Q4_K, Q6_K and Q8_0 unpacked to exact 4-bit/8-bit layouts, experts MXFP4),
      plain kernels, one forward pass for prompt chunks and single tokens, recurrent state
      and KV cache per session. `mistral5_nano_forward_check` on the 46-token prompt: every
      layer within 2.1e-6 (relative to the layer's largest value) of the NumPy forward,
      logits within 5.8e-5, top-1 46/46; chunks of 7 and token-by-token reproduce the
      one-pass last row exactly. Against llama.cpp's CPU dump it shows the same gap as the
      NumPy forward (44/46). `gufo prompt` and `gufo bench` run on it through drivers
      (`src/drivers.cpp`): decode 23 tok/s, prompt 44-46 tok/s on the dense-Q4K file, both
      below llama.cpp (37 and 540); see M5 and M6 for the current numbers. Limits: contexts up to 2048 tokens (no indexer; larger
      is refused), no MTP layer, no vision, one session at a time in the drivers, and the
      indexer's `layer_norm_epsilon` use was read in llama.cpp's source, not exercised.
- [~] M4 runner contract: tokenizer, raw-prompt bench (`gufo bench`), state for one session.
      Tokenizer done (`src/tokenizer.{hpp,cpp}`, `src/unicode_classes.*`): text to ids
      with control-token parsing, ids to bytes. It follows llama.cpp, not Mistral's own
      tokenizer: 314,376 reference lines (104,792 strings x 3 flag sets, 10.2M tokens:
      code, digit runs, white space, mixed scripts, random code points, invalid UTF-8,
      control-token mixes) match llama.cpp 3ea58b123 exactly, ids and rendered bytes, and
      the oracle prompt gives the 46 ids in `oracle/p1/tokens.txt`. Known limits: llama.cpp
      tells letter case apart for ASCII only, so its splits can differ from Mistral's
      tokenizer on non-ASCII mixed-case words (not measured against mistral-common);
      special tokens of equal length that overlap are claimed lowest id first, where
      llama.cpp's order is unspecified (no such pair in this vocabulary was looked for).
      `gufo bench` and `gufo prompt` drivers done (M3), with UTF-8 holdback in the prompt
      driver. Not done: the serving runner (`create` is null): its
      `Tokenize`/`RenderAndTokenize`/`Decode`, `ReasoningBudgetTags` and the cache adapter
      it must bind (M8), so `gufo serve` and `gufo chat` do not work yet.
- [~] M5 batched prefill. Target 3000 tok/s; measured 352 tok/s at 512 tokens and 295 at
      2048 (`gufo bench`, dense-Q4K file; llama.cpp about 540), up from 44-46. Done:
      `Engine::Path::kBatched` quantizes activations to 8 bits per 32-value block and runs
      Gufo's WMMA GEMM (`gufo::qwen_family`, experimental) on the Q4_K/Q6_K/Q8_0 matrices
      over batches padded to 128 tokens; routed experts are grouped by expert on the host
      and multiplied in float, one lane per output row; the delta rule keeps its state in
      registers. The batched path differs from the exact one by the activation
      quantization: on the 46-token prompt the worst layer is 5.8e-2 from the NumPy
      forward (relative to the layer's largest value), logits within 2.6, top-1 45/46,
      which is llama.cpp's range. It is bit-identical under chunking (46 tokens in chunks
      of 7, 40 and 1; 600 tokens in chunks of 600, 200 and 7, which covers the three
      expert item sizes). Remaining time at 2048 tokens: routed experts 43% (float; an
      8-bit WMMA route for MXFP4 is not written), attention core 34% (one block per head
      and token, scanning all keys), delta recurrence 11%. The quantized matrices
      together are under 10%.
- [~] M6 decode tuning. Target above 45 tok/s; measured 38.8 tok/s (128 tokens) and 37.7
      (600), up from 23 and level with llama.cpp's 37.2. Done: quantized matrices stay in
      their GGUF blocks (less memory per token than the unpacked layouts, and the output
      head went from 7.8 to 2.8 ms) and use Gufo's wave-per-row quantized GEMV; q, k and v
      of a delta-net layer are one stacked matrix; float matrices and the MXFP4 experts
      have wave-per-row kernels. Not done: fusing the small per-layer kernels (stream
      reads and writes, convolution, norms: about 4 ms of 26 per token are launches of
      tiny kernels), a faster expert kernel (6.9 ms per token), a HIP graph for the token
      step. Decoding stays on the exact path, still within 2.5e-6 per layer of the NumPy
      forward. `NANO_PROFILE=1` prints the per-stage split (it synchronizes after every
      stage, which costs about 10%).
- [~] M7 chat template, tool dialect, reasoning tags, sampling defaults; `gufo serve`.
      Chat rendering done (`src/chat_template.{hpp,cpp}`): a `ChatRequest` straight to ids
      (system/developer, user, assistant with thoughts and tool calls, tool results, tool
      list, reasoning effort in `[MODEL_SETTINGS]`). The template in the GGUF is byte-equal
      to llama.cpp's `mistralai-NemoChonk.jinja`; rendered and tokenized by llama.cpp
      3ea58b123's own engine (input marking on, vocabulary only) it gives the same ids on
      6,044 of 6,044 conversations (2.29M tokens). Three further cases differ on purpose:
      llama.cpp parses control-token text inside the tool list and inside argument names
      when no argument value is a string, and wraps integers above 2^63; the extension
      does none of these. Other choices, not in the reference: `developer` renders as
      system, a final assistant message stays open, `preserve_thinking: false` drops
      thoughts before the last user turn, effort minimal/low -> low, medium/high -> high,
      xhigh/max -> max, reasoning off -> low.
      Output side done as functions (`src/chat_output.{hpp,cpp}`): reasoning tags and
      markup, `ParseOutput` (reasoning / content / calls, with a partial mode whose results
      only grow) and `ScanToolCalls` in the host's `ToolDialect` shape, checked on fixed
      cases and a fuzz over every prefix of 24,000 outputs.
      Not done: nothing is registered or wired, because there is no runner. The host
      (API 0.3.113) refuses a tool marker without '<', so `[TOOL_CALLS]` cannot be a
      dialect marker: the runner has to stream that token under another spelling (the check
      registers `<[TOOL_CALLS]>` and compiles an argument grammar with it; the call
      envelope grammar and the host parsers are untested). The parsers read decoded text,
      so a control token and the same characters written as text look alike until the
      runner's `Decode` separates them. `json_schema` in `[MODEL_SETTINGS]` is not
      rendered (llama.cpp never sets it; its content is unknown). Images are rejected.
      Rendering was not compared with mistral-common. Sampling defaults are registered
      (temperature 1.0, top_p 1.0, min_p 0.005). `gufo serve` is not done.
- [ ] M8 indexer + masked attention beyond 2048 tokens; continuation cache adapter.
- [ ] M9 MTP drafts; vision.

## Rules

Includes only `<gufo/ext/...>`; links only the public extension targets. Code copied from
other Gufo extensions keeps its notice. Layered prefill must match unsplit prefill bit
for bit. Optimisations that work become the default.
