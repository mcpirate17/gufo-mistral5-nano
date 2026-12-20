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
      below llama.cpp (37 and 540); see M5 and M6 for the current numbers. Limits: no MTP layer, one session at a time in the drivers (vision: M9). Long contexts: M8.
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
      driver. The serving runner is `src/runner.{hpp,cpp}` (M7, M8).
- [~] M5 batched prefill. Target 3000 tok/s; measured 877 +- 1 tok/s at 512 tokens and
      1083 +- 37 at 2048 (`gufo bench`, dense-Q4K file, three repetitions; llama.cpp about
      540), 167 at 28 tokens; with context, 2048 tokens at depth 4096: 911, 16,384: 796,
      61,000: 523. Round four (from 806, 994 and 868 / 751 / 501): the routed experts' up
      product writes its hidden rows as int8 with their block scales (a wave's 32 rows are
      one activation block of the down product), so the float rows, 335 MB per layer and
      2048-token chunk, are neither written nor read back and the quantize launch is gone;
      the down product stages 16 column blocks per barrier instead of 8 (0.21 to 0.18 ms
      per token). Both give the same values as before. Earlier rounds measured 814 and
      1017, and before those 352 and 295. Done:
      `Engine::Path::kBatched` quantizes activations to 8 bits per 32-value block and runs
      Gufo's WMMA GEMM (`gufo::qwen_family`, experimental) on the Q4_K/Q6_K/Q8_0 matrices
      over batches padded to 16 tokens (the delta net's beta and alpha included). Routed
      experts go through the same 8-bit route in the extension's own kernel: slots are
      grouped by expert on the host into items of up to 64 slots, a wave decodes 32 rows of
      MXFP4 codes to int8 once and multiplies them by every 16-slot tile of the item with
      the integer matrix instruction, the item's activations staged in shared memory;
      rows of expert codes 2 KiB long are stored 64 bytes apart, because 32 of them read
      side by side fell into the same cache sets (that alone took the down product from
      0.34 to 0.20 ms per token). Attention is three kernels (scores per key and token for
      all heads, softmax, value mix with the weights staged per 32 keys), which read keys
      and values once per token instead of once per head. The drivers read prompts in
      chunks of up to 2048 tokens, so an expert's weights are decoded once for about 40
      slots. The batched path differs from the exact one by the activation quantization:
      on the 46-token prompt the worst layer is 5.3e-2 from the NumPy forward (relative to
      the layer's largest value), logits within 2.7, top-1 44/46, which is llama.cpp's
      range. It is bit-identical under chunking (46 tokens in chunks of 7, 40 and 1; 600
      tokens in chunks of 200, 100, 33, 17, 7 and 1). Generation gate: five prompts of 346
      to 1596 tokens, 64 tokens generated at temperature 0 after a batched prefill
      against the same after an exact prefill (`NANO_PREFILL=exact`): 2 of 5 identical,
      the others part at generated token 8, 16 and 29; the batched path of the previous
      round gave 1 of 5 (7, 8, 16, 37). So a batched prefill can change a greedy
      continuation within a few tokens; whether that costs answer quality was not
      measured. Remaining time at 2048 tokens (1.03 ms per token with stage sync): routed
      experts 37% (up 0.14, down 0.21, quantize 0.03 ms; reading every expert once per
      chunk is about 0.1 ms of that), delta-net projections 14%, delta recurrence 9%,
      attention 9%, shared expert 6%, stream steps 5%, router 5%. Not done: a recurrence that stages a token's keys in shared
      memory; cheaper MXFP4 decode (negative zero removed at upload, upper lanes unused).
- [~] M6 decode tuning. Target above 45 tok/s; measured 46.4 tok/s (128 tokens) and 46.2
      (600) with `gufo bench`, greedy (43.5 and 42.6 before this round; 38.8 and 37.7
      before the round ahead of it); llama.cpp gives 37.2. With context (2048-token
      prompt / 128 tokens): depth 4096: 868 / 44.6 tok/s; 16,384: 751 / 43.9; 61,000:
      501 / 41.5 (decode was 40.0, 39.4 and 36.9). Prompt: 806 +- 4 at 512 tokens (three
      repetitions; an earlier 765 +- 49 was noise), 994 +- 34 at 2048, 164 at 28.
      Served, with sampling (`~/ds4-halo/eval/run_eval.py`, 24 coding tasks, 1 sample,
      cap 49,152, temperature 1.0 / top_p 1.0 / min_p 0.005): 24/24, 70,484 completion
      tokens in 26.6 minutes, 44.2 tok/s overall, 43.8 to 46.6 per request (the same
      eval before this round: 24/24, 80,448 tokens, 35.5 min, 37.7 tok/s; llama.cpp's
      two samples: 33.7 and 36.2 tok/s).
      Done earlier: quantized matrices stay in their GGUF blocks and use Gufo's
      wave-per-row quantized GEMV; q, k, v and the output gate of a delta-net layer are
      one stacked matrix, beta and alpha another; the router matrix, whose F32 values all
      have 16 zero low bits, is stored as their upper halves (exact, half the bytes); the
      float expert kernel looks code values up in shared memory.
      Done this round:
      - Sampling (runner): with plain temperature and min-p sampling the sampler is
        handed only the tokens min-p can keep, in token order, which draws the same
        token from the same random number (checked: a seeded 1600-token request gives
        the same text with `NANO_FULL_ROW_SAMPLING=1`); the row scan and the finite
        check are one AVX2 pass each. Host time per token fell from about 1.5 ms to 0.2.
        Any other sampler configuration, a grammar, penalties, or a forced or deferred
        token still takes the whole row.
      - A stream step is two launches, twelve blocks each (write and reads, then the
        norm scale), instead of one block per token: one block kept the pass on a single
        compute unit and cost about 1.5 ms per token. The sums of squares now add up in
        a different order, so results move at float rounding (exact path against the
        NumPy forward: 2.9e-6 on the 46-token prompt, 9.2e-6 on the first 8 layers of the
        3000-token one, from 2.4e-6 and 3.9e-6).
      - One token's delta-net convolution, history shift and L2 norms are one launch,
        and its recurrence applies the output gate (4 launches fewer per layer, same
        sums in the same order: chunked and token-by-token runs still agree bit for bit).
      - The indexer's top-k select searches its histogram by groups of bins and uses
        1024 threads; it took 0.84 ms per token at depth 4096 (1.2 at 30,000) and takes
        0.24. Same selection.
      - Router ranking runs in eight blocks and the combine kernel forms the weights
        (same values; no measurable gain, kept).
      Tried and dropped: a HIP graph for the token step (19.8 ms against 19.7 direct for
      the trunk, so host launch cost is not what limits decoding); the shared expert's
      activation inside the combine kernel (no gain); the shared expert on a second HIP
      stream (slower).
      Decoding stays on the exact path and reads about 3.55 GB of weights per token; at
      the 232 GB/s the output head reaches that is 15.3 ms, against 21.6 ms measured. Per
      token at depth 4096 (with stage sync, 26.3 ms): delta-net projections 5.5, routed
      experts 4.7, output head 2.8, shared expert 2.8, stream steps 1.4, router 1.3,
      dense layers 1.0, attention projections 1.0, indexer 0.7. What is left is spread
      over many launches of 10 to 20 microseconds; kernels that put a token's work in one
      block (expert combine, LayerNorm) or few (the recurrence, 24) are the first
      candidates. Not done: attention q/k/v stacked. A smaller output head (it is Q6_K,
      0.66 GB per token) would be a change to the model file and its quality, not to the
      port. `NANO_PROFILE=1` prints the per-stage split (it synchronizes after every
      stage, which costs about 10%).
      MTP drafts (M9), assessed and not built: a draft costs the MTP layer plus the
      output head (about 0.73 GB) and a two-token verification reads the dense weights
      once and the experts twice (about 4.5 GB), so a cycle is about 5.2 GB against 3.55
      for a plain token and pays off only above 47% acceptance (+9% at 60%, +16% at 70%).
      llama.cpp accepted 33 to 57% of drafted tokens on this model and was slower with
      drafts (30 to 36 tok/s against 37.2). It would also need exact two-token GEMV
      kernels. Not recommended now.
      Round four (decode): 47.3 tok/s at 128 tokens and 47.2 at 600, greedy; with
      temperature 1.0 and min-p 0.005, 46.7 and 46.6 (the drivers now sample compact rows
      as the runner does, `src/select.cpp`; whole rows gave 43.8). With context (three
      repetitions): depth 4096: 45.3; 16,384: 44.6; 61,000: 42.0. Served eval (same command as
      before, label `-r4final`): 24/24, 69,072 completion tokens in 25.6 minutes, 45.0
      tok/s overall, 42.3 to 45.9 per request (round three: 44.2; llama.cpp 33.7 and 36.2).
      Done: when one token is decoded, the products of a layer that are ready together go
      out as one launch (`MultiGemvKernel`, a wave per row of any of up to four matrices):
      a delta-net layer's stacked q/k/v/gate with its beta/alpha; an attention layer's q,
      k, v and indexer key; a routed layer's router, latent-down and shared-up, and later
      its latent-up and shared-down. Rows are computed by the same code as before (Gufo's
      quantized row dot, its Q8_0 row sum, the float row), so chunked, token-by-token and
      one-pass runs still agree bit for bit; 143 fewer launches per token gave 2.2%
      (46.2 to 47.2), about 3 microseconds each.
      Measured this round, and why the earlier estimate of the floor was too low: a
      launch that does nothing costs 2.2 microseconds, so the roughly 450 launches left
      are about 1 ms. Gufo's Q4_K row dot reaches 191 GB/s on a delta-net projection
      stack (32 MB) and 200 with four stacks in one launch, 160 on a 7 MB matrix (191
      with four), against 228 for the Q6_K output head: Q4_K holds more weights per byte
      and is not purely bandwidth-bound. At those rates the 3.55 GB a token reads take
      about 17.5 ms, not 15.3, against 21.2 ms measured; the rest is the kernels that
      read no weights (stream steps, delta-net steps, attention and indexer scoring at
      depth, expert combine: about 2.5 ms) and launch cost. A faster exact Q4_K row dot
      was the next real gain: see the efficiency round.
- [~] M7 chat template, tool dialect, reasoning tags, sampling defaults; `gufo serve`.
      Tool calls end the turn (round four). Mistral's format ends a call with its JSON
      object, and llama.cpp's grammar for this template admits only further calls after
      one; the host's call grammar needs a closing literal (a newline) and then admits
      text. The model, which never saw that newline, wrote text after it: with the guard
      off (`NANO_FREE_AFTER_CALL=1`), 30 of 40 requests returned content beside the call
      (code fences, a repeated JSON object, `</invoke>`), 2 ran to the token cap and 5
      returned the wrong number of calls. The runner now follows the generated call
      (header, JSON depth, closing literal); once the object has closed only the closing
      literal, `[TOOL_CALLS]` and EOS can be selected, and the token after the literal is
      chosen from the logits before it, the position the model's own format ends on.
      `tools/chat/toolcall_test.py`: 40 of 40 requests (30 single over five tools, 10
      asking for two or three parallel calls, half streamed) return the expected number
      of calls with valid JSON arguments and finish reason `tool_calls`; none has content
      after a call (one has a sentence before its calls, which the format allows). Not
      tried: `tool_choice` required or a named tool, a response format beside tools.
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
      Wired through the runner (`src/runner.cpp`, `create` set): `gufo serve` answers
      chat completions, plain and streamed, with reasoning split from content. The host
      (API 0.3.113) refuses a tool marker without '<', so the runner streams the
      `[TOOL_CALLS]` token as `<[TOOL_CALLS]>` and registers that as the dialect marker;
      the host's call grammar also needs a closing literal, which is one newline after
      the JSON object (the model's own format has none, so it writes one extra token).
      Checked through the OpenAI-style API at temperature 0: get_weather for Boston
      returns the name and `{"city":"Boston"}` with finish_reason tool_calls, streamed
      too, and the turn after a tool result answers from it. `reasoning_effort` low and
      high render different `[MODEL_SETTINGS]` (63 and 130 reasoning tokens on one
      question). Not solved: the host parsers read decoded text, so the characters
      `[THINK]` or `<[TOOL_CALLS]>` written by the model as plain text are taken for the
      control token. Tool choice `required`, parallel calls, `response_format` and
      `gufo chat` were not tried. `json_schema` in `[MODEL_SETTINGS]` is not
      rendered (llama.cpp never sets it; its content is unknown). Images are rejected.
      Rendering was not compared with mistral-common. Sampling defaults are registered
      (temperature 1.0, top_p 1.0, min_p 0.005).
- [~] M8 indexer + masked attention beyond 2048 tokens; continuation cache adapter.
      Indexer done on both paths: every token's 128-wide index key is stored per
      attention layer (LayerNorm eps 1e-6); a token that sees more than 2048 keys scores
      them (4 heads, relu, per-token head weights) and attends to the 2048 best, ties to
      the lower position (llama.cpp leaves ties unspecified). Selection is a three-pass
      radix select on the GPU. Checks against `tools/reference/nano_ref.py`, which has the
      same indexer: (a) window forced to 16 keys (`NANO_TOPK=16`) on the 46-token prompt,
      all 40 layers and logits: worst layer 2.6e-6, logits 4.9e-5, top-1 46/46; (b) the
      real 2048 window on a 3000-token prompt, first 8 layers only (attention layers 3
      and 7; the NumPy run took 69 minutes), every pass of 512 rows: worst 3.9e-6, in
      layer 7 rows 2048..2560. Logits and layers 8 to 39 were not compared at the real
      window, and no llama.cpp dump was made for a long prompt. The batched path on the
      same prompt is within 1.2e-2 of the reference over those 8 layers and picks the
      exact path's top token on 2933 of 3000 rows. Chunking stays bit-identical with the
      indexer active (16-key window).
      Context is no longer capped: default 65,536 tokens per session when none is given
      (21 KiB of state per token, so 1.3 GiB), up to the model's 1,048,576 if asked.
      Tested: `gufo bench` at depth 61,000 + 2048; through `gufo serve --context 131072`
      a 103,770-token prompt that asked for a code on line 2 and for entry 4000 of 5200,
      both answered correctly. Nothing longer was run.
      Speed with context (`gufo bench`, 2048-token prompt / 128 tokens): depth 4096:
      855 / 40.0 tok/s; 16,384: 742 / 39.4; 61,000: 500 / 36.9. Served: 15.7K-token
      prompt 836 tok/s, 37.3K 671-738, 103.8K 520, then 33.7 tok/s decode. Decoding one
      token mixes values in one block per 32 keys (first version: one block, 7 ms per
      token of 34 at depth 4096). The select was tuned in M6; the scores read every index
      key (0.2 ms per token at depth 4096, 0.7 at 30,000).
      Cache adapter and runner done (`src/runner.cpp`): components are a small header,
      the logits, the recurrent state (delta-net histories and states, by piece) and per
      attention layer three row stores (keys, values, index keys). Copies are
      synchronous device copies; rows are never borrowed; serial plan only, so
      `--sessions N` runs requests one at a time on the GPU. Seen working: a second turn
      prefilled 7 tokens after reusing 463 (`reuse: live`), a tool-result turn reused 86
      from the RAM cache. Disk cache: see the efficiency round. Not tried: several
      sessions, cancellation mid-pass.
      End to end: `~/ds4-halo/eval/run_eval.py`, 24 coding tasks, 1 sample, cap 49,152,
      temperature 1.0 / top_p 1.0 / min_p 0.005: 24/24, 77,345 completion tokens, 40.3
      minutes (32.0 tok/s overall; llama.cpp's two samples: 24/24 each, 62,494 tokens in
      30.9 min and 73,848 in 34.0 min, 33.7 and 36.2 tok/s). That run predates the
      one-token value mix above, when decode at depth fell to about 30 tok/s. Current
      numbers, with context too, are under M6.
- [x] Control tokens in served output (found after go-live): a request with no tools
      answered with `[TOOL_CALLS]` and its reasoning as content. Cause: the runner's
      tool-call tracker was cleared only in `Prefill`, and a request whose whole prompt
      is a cached frontier (`prefill_tokens: 0`) never prefills. After a request that
      ended in a tool call the after-call guard was still on, so the first token could
      only be `[TOOL_CALLS]` or the end. The model itself did not want that token: on
      the failing prompt the first-token log-probabilities are `[THINK]` -0.0,
      `[TOOL_CALLS]` -15.05. Before: tool request then the cached prompt, 3 of 3
      leaked; 30 no-tool requests with no tool request before them, 0. Fixes: the
      tracker is cleared in `SetPromptContext`, which the host calls for every request;
      the session records whether the prompt offered tools and whether a `[THINK]` is
      open (in the state, ABI v2); and control tokens that are not valid where the
      output stands are never selectable: all but the end, `[THINK]`, `[/THINK]`,
      `[TOOL_CALLS]` and `[ARGS]` always, `[TOOL_CALLS]` without tools in the prompt,
      `[ARGS]` outside a call name, `[THINK]`/`[/THINK]` by nesting. After: 110
      no-tool requests on the production server with a tool request before every fifth
      (91 served from a cached frontier), 0 leaks, 22 of 22 tool calls; the 40-request
      tool test as before (39 clean, 1 with a sentence before the calls).
- [x] M8 hardening (2026-12-19; `tools/chat/choice_test.py`, `tools/agent/agent_session.py`,
      `tools/vision/format_test.py`, all against the production server through the proxy).
      - `tool_choice: none` with tools listed: before, 0 of 6 clean (the call came out as
        content, `<[TOOL_CALLS]>name[ARGS]{...}`). The template now leaves the tools out
        of the prompt under `none`, which also bars `[TOOL_CALLS]`: 10 of 10. `required`,
        a named tool, `response_format` `json_object` and `json_schema`, and a schema
        beside tools needed nothing (the host's grammars): 10 of 10 each, before and
        after. The same choices through `/v1/messages`: 10 of 10 (4 of 6 before, both
        failures `none`).
      - Marker text as ordinary text: the host finds reasoning and calls by their text,
        so an answer that quoted `[THINK]` or `<[TOOL_CALLS]>` was split there (1 of 6
        clean; several ran to the token cap). The runner now spells the three control
        tokens with a private-use character (U+E000) in what it hands the host
        (`runner.hpp`), maps the spelling back in `Tokenize`, and never selects ordinary
        tokens that would complete that character, so only a control token can produce
        a marker. Quoting the markers in an answer: 10 of 10; inside tool-call
        arguments: 10 of 10 (4 of 6 before); a prompt that itself contains the
        private-use spelling: no call or marker comes out of it (the model then answers,
        refuses or uses a tool it was given, which is its choice).
      - Agent sessions (Anthropic API, streamed, five tools run in a bubblewrap sandbox
        on a generated Python project; three tasks: fix two bugs, add a feature across
        three files, refactor a module): all three completed in every run (4 runs of
        the refactor, 3 of the feature, 2 of the fix; the project's tests and hidden
        acceptance tests pass), 6 to 18 turns and 13 to 29 calls a task, up to 15,192
        generated tokens and 21,608 tokens of context in one task; 0 malformed calls,
        0 text after a call, 0 marker leaks, 0 empty answers, 0 stalls; 40.6 to 42.6
        tok/s. Found: after a turn of several calls the next prompt was read again from
        the checkpoint at the previous prompt's end (2 to 6 thousand tokens, a few
        seconds), because the host's call grammar makes the model write a newline after
        each call and the template writes none, so the replayed turn differed from the
        generated one at the first call's end. The served prompt now writes that newline
        after each call of an assistant message in history (`RenderOptions::call_close`;
        `NANO_TEMPLATE_CALLS=1` renders as the template does). After: every turn of the
        three tasks continues the live state and reads only the new results (8 to 15
        tokens after a small result). The served prompt therefore differs from
        llama.cpp's rendering by those newlines; `mistral5_nano_chat_check` compares
        the template rendering as before. Not explained: twice, on the old build, the
        turn after two checkpoint restores in a row restored a much earlier checkpoint
        (738 tokens instead of 2,154); replays of the same conversation did not
        reproduce it, and the path is no longer taken in these sessions.
      - Images (`format_test.py`): JPEG (baseline, progressive, grey), WebP (lossy,
        lossless, alpha), PNG with alpha and with a palette, an EXIF-rotated JPEG, four
        images in one message, three images compared, an image in a late turn, and
        three 3840x2160 photographs: 16 of 16 in OpenAI format, 14 of 14 in Anthropic
        format. The disk cache is not enabled for this model on the production server, so it
        was not tested with images.
      - Large-image time: a 3840x2160 picture (1735 rows) takes 8.6 to 10.8 s first
        time, of which the tower is 6.9 to 9.0 s and the rest decoding, resizing and
        reading 1,753 tokens; 879 rows 2.2 s, 463 rows 0.85 s. The time grows faster
        than the row count: the float attention products (hipBLAS SGEMM, 6,820
        positions squared per head and block) dominate. Left as is: the faster route is
        half-precision attention, which changes the rounding the tower is compared
        with llama.cpp under. A repeated image costs nothing (rows kept, prefix cached).
      - On the deployed build: 24-task coding evaluation through the proxy 24 of 24,
        61,398 tokens, 22.8 minutes, 44.8 tok/s; forward checks including the
        3000-token one, chat check (6,047 conversations, 0 mismatches) and the
        40-request tool test (39 clean, 1 with a sentence before the calls) as before.
- [x] Efficiency round (2026-12-19, commits 4077599, 2024251, 6a05060; `gufo bench`
      numbers with production stopped, served numbers on the test or production server):
      - Continuation cache. Gufo's RAM cache was already on (automatic size, up to
        32 GiB); serving now names its limits: `--cache-ram-bytes` 12 GiB and
        `--cache-disk` 4 GiB, 72 h (`~/ds4-halo/scripts/run-nano-gufo.sh`). Measured with
        `tools/cache/interleave_test.py` (three conversations of 10.3K, 20.6K and 30.9K
        tokens taking turns): every later turn resumed from RAM, 14 tokens re-read,
        restore 6 to 13 ms, time to first token 140 to 164 ms, 12 of 12 answers right;
        with an image in each: 9 of 9, restore at most 12.5 ms. A snapshot is 23.5 MB
        per 1,000 tokens (244 MB at 10.3K, 668 MB at 31K), the same on disk. After a
        server restart both conversations resumed from disk with nothing re-read
        (restore 62 ms at 10K, 105 ms at 20K) and the disk limit held. Not explained:
        on production one image run re-read 176 to 209 tokens on its second turns
        (resumed from the end of the prompt instead of the end of the reply); the same
        test on the test server re-read 14.
      - Vision tower attention on half floats (`RunF16` in `src/lt_gemm.*`,
        `SplitHeadsHalfKernel`, `SoftmaxHalfKernel`): q, k and v were already rounded to
        half floats, so scores and values now go through hipBLASLt on half inputs with
        float sums, and the probabilities are stored as halves scaled by 1024. A
        2000x2000 image encodes in 5.3 s (11.3 before), 1600x900 in 3.8 s (7.2), 800x600
        in 0.8 s (1.3); scratch 1.56 GiB (3.03). Against llama.cpp's rows on the 12
        images: lowest median cosine 0.9963 (0.9977 before), lowest mean 0.9914
        (0.9916), relative error 1.6% to 13.8% (2.1% to 14.6%). Served: 12/12 and 16/16
        on both APIs, including three 3840x2160 photographs. What is left of a large
        encode is the softmax (1.5 of 3.4 s of attention), bound by memory traffic: two
        other forms of it were slower. `NANO_VISION_ATTN_F32=1` keeps the float
        products; `NANO_VISION_PROFILE=1` prints the stages.
      - Q4_K row dot for one token (`src/q4k_dot.hpp`): the sums of x that Gufo's row
        dot forms per row are formed once per block of 16 rows. Bit-equal to Gufo's on
        random rows (`forward_check --gemv-bench`): 215 GB/s against 200 at 3072
        columns, 220 against 213 at 12288, 163 against 150 at 768; reading the bytes
        alone gives 239. A second form (a lane reading 16 bytes once for both nibble
        groups) was slower (157) and is not kept. tg600 47.9 to 48.8 tok/s, tg128 48.6
        to 49.4; `NANO_NO_Q4K_DOT=1` gives Gufo's row dot.
      - Indexer scores of a chunk (`src/index_score.hpp`): four keys per wave, so a
        lane loads a query value once for four keys; each score is the same chain of
        products (`forward_check --index-bench`: bit-equal, 2.05 to 2.10 times faster).
        pp2048 at 16,384 tokens of depth 794 to 873 tok/s, at 61,000 521 to 653; a
        served 37,296-token prompt 761 to 847 tok/s.
      - Numbers after the round: pp512 between 650 and 910 from run to run with one
        binary (the earlier 877 was one run), pp2048 1076 +- 37, tg128 48.7, tg600 48.6; depth 4,096: 945 /
        46.5; 16,384: 873 / 45.5; 61,000: 653 / 42.3 to 43.2. Decode profile at short
        context (with sync, 23.6 ms): delta-net projections 5.5, experts 4.7, logits
        2.85, router 2.5, shared expert 1.7, stream 1.4, dense 1.0, delta-net output
        0.9, attention projections 0.9, recurrence 0.66, combine 0.53, conv 0.47.
        Prompt profile at 2048 (1.06 ms a token): experts down 0.21 and up 0.14,
        delta-net projections 0.16, recurrence 0.10, shared expert 0.09, attention
        scores 0.07, conv 0.06, stream 0.06, router 0.05.
      - Measured and left alone. Decode at depth: the indexer's scores for one token
        read every index key (281 MB a token at 61,000, 1.3 ms, at the memory's rate);
        halving that needs half-float keys, which can change which 2048 keys are
        chosen, so it is not done. `gufo bench` cannot run at 100,000 tokens of depth
        (its context is 65,536). Not done: the recurrence staging and MXFP4 decode
        changes named under M5, more fusing of kernels that read no weights.
      - Smaller files, measured and not adopted (llama.cpp `llama-perplexity`, 12
        chunks of 1024 tokens of code and prose, against the original file with BF16
        dense weights; the file in use first):
        dense Q4_K + head Q6_K (53.29 GB): KL 0.0315, same top token 91.0%,
        perplexity x1.018. Head Q4_K instead (53.08 GB): KL 0.0361, 90.0%, x1.025;
        tg600 50.3 against 48.6. Dense Q3_K (52.84 GB): KL 0.134, 84.2%, x1.101; the
        engine has no Q3_K kernels. Dense Q5_K (53.71 GB): KL 0.0131, 93.9%, x1.004;
        no Q5_K kernels either. The experts (MXFP4) are 46.2 of the 49.6 GiB, so the dense
        weights decide little of the size and much of the agreement. The candidates
        were deleted.
      - End to end on the deployed build (6a05060, through the proxy): the 24 coding
        tasks 24/24, 58,390 completion tokens in 20.9 minutes of task time
        (46.5 tok/s; 44.8 before the round).
- [ ] M9 MTP drafts (assessed under M6, not built).
- [x] M9 vision: image input through the mmproj (`--mmproj`, projector type `pixtral`):
      a 30-block ViT (width 2048, 16 heads, RMS norms, 2-D rotary positions, SwiGLU),
      2x2 patch merger, two-layer projector, 3.14 GiB on the GPU as stored (BF16).
      `src/vision_image.cpp` plans the grid and resizes on the CPU as llama.cpp's mtmd
      does (longest side 1540, sides up to multiples of 28, OpenCV bicubic, at most
      2116 image rows, llama.cpp's default cap; `NANO_IMAGE_MAX_TOKENS` raises it to
      the model's 3025); `src/vision.hip.cpp` runs the tower: BF16 matrices through
      hipBLASLt with inputs rounded to BF16, attention through hipBLAS. The rounding
      follows llama.cpp's CPU path on purpose (half floats in the patch convolution
      and for queries, keys and values; BF16 inputs to every BF16 matrix), so that the
      two can be compared. The engine takes input rows in place of token embeddings
      (`Engine::InputRows`); the runner decodes and resizes in `PreparePrompt`,
      encodes when a prefill first reaches the image, keeps the rows of the last 8
      images, and gives the cache an identity over pixels and positions, so a prefix
      is reused only with the same image in the same place. The template writes an
      image in place: per image row its `[IMG]` tokens, `[IMG_BREAK]` between rows,
      `[IMG_END]` last. `detail: low` caps the longer side at 504 pixels.
      Measured (12 synthetic images, 40x40 to 2000x2000, `tools/vision`):
      - Grids and row counts equal llama.cpp's on all 12 (5 to 2161 rows), and the
        served prompt token counts equal llama-server's on all 12 (31 to 2189).
      - Rows against llama.cpp's CPU rows (`mistral5_nano_vision_check`): median row
        cosine 0.9977 (the 5-row image) to 0.99999, mean 0.9916 to 0.9998, relative
        error 2.1% to 14.7%; 0 to 5.3% of an image's rows fall below cosine 0.97
        (worst single row 0.16). That is the tower, not this port: the first block
        agrees to 1e-4 and the difference grows from block to block, and llama.cpp
        against itself with flash attention off (keys and values float instead of
        half) differs more on 11 of the 12: relative error 5.8% to 17.4%, 0 to 9.1%
        of rows below 0.97. With float weights and no rounding (`NANO_VISION_F32=1`,
        6.2 GiB) the port is no closer. The check passes on median >= 0.995 and
        mean >= 0.98.
      - End to end (`tools/vision/image_test.py`, temperature 0): 12 of 12 answered
        correctly (text, numbers, code, shapes, colours, a chart, a 1600x900
        screenshot) in OpenAI and in Anthropic format; llama.cpp with the same mmproj
        also 12 of 12, 10 answers word for word the same. Also seen: two images in one
        message, a follow-up turn reusing the image prefix (259 cached tokens), five
        same-sized images of different colours not confused by the cache, an
        undecodable image refused with 400.
      - Cost: encode 0.05 s (4 rows) to 0.5 s (300 rows), 1.3 s (659), 7.2 s (1735),
        10.6 s (2161: the score matrices dominate); scratch up to 3.0 GiB while
        encoding, freed after. GPU memory in use after load at 131,072 context:
        64.3 GiB. Text is unchanged: `gufo bench` tg600 47.2, pp2048 1086 tok/s;
        forward checks and the 40-request tool test as before.
      Not done: images inside a rewritten span of a realigned prompt keep the
      rendered tokens. Large images: see the efficiency round (M8 hardening has the
      earlier measurements and the format tests).

## Rules

Includes only `<gufo/ext/...>`; links only the public extension targets. Code copied from
other Gufo extensions keeps its notice. Layered prefill must match unsplit prefill bit
for bit. Optimisations that work become the default.
