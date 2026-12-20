# AGENTS.md

Gufo source extension for Mistral 5 Nano (provider `mistral5-nano`). Status and
milestones: [docs/PLAN.md](docs/PLAN.md).

## Build

From a Gufo checkout at the base revision named in docs/PLAN.md:

```sh
EXTRA_CMAKE="-DGUFO_EXTENSIONS=<list>;mistral5_nano -DGUFO_EXTENSION_DIRS=/path/to/this/repo" \
  ./build-halo.sh build/nano
```

Code includes Gufo only through `<gufo/ext/...>`. Conventional Commits, single-line
messages, scope `mistral5-nano`.

## Checks

`mistral5_nano_load_check [MODEL.gguf]` (CPU only) needs `-DBUILD_TESTING=ON`; build it
alone with `cmake --build <dir> --target mistral5_nano_load_check`. Without a model it
runs the synthetic loader cases; with one it also prints the tensor summary that
`tools/check/gguf_summary.py GGUF_PY_DIR MODEL.gguf` must reproduce.

`mistral5_nano_tokenizer_check [MODEL.gguf REF.tsv]` (CPU only, same build flag) runs fixed
pre-tokenizer cases, then compares with llama.cpp when given a reference file. To make one,
with LLAMA a llama.cpp checkout that has a CPU-only `build-cpu` (no GPU backend):

```sh
python3 tools/tokenizer/make_corpus.py corpus.txt [FILE ...]
g++ -std=c++17 -I LLAMA/include -I LLAMA/ggml/include tools/tokenizer/llama_tok_ref.cpp \
  -L LLAMA/build-cpu/bin -lllama -Wl,-rpath,LLAMA/build-cpu/bin -o llama_tok_ref
./llama_tok_ref MODEL.gguf corpus.txt ref.tsv   # loads the vocabulary only
```

`mistral5_nano_chat_check [MODEL.gguf CONVS.json REF.tsv]` (CPU only, same build flag) runs
the JSON spelling, output parser and tool dialect cases and their fuzz, then compares chat
renderings with llama.cpp when given a reference:

```sh
python3 tools/chat/make_conversations.py convs.json [N_RANDOM [SEED]]
g++ -std=c++17 -O1 -I LLAMA/include -I LLAMA/ggml/include -I LLAMA/common -I LLAMA/vendor \
  tools/chat/llama_chat_ref.cpp LLAMA/common/jinja/{lexer,parser,runtime,string,value}.cpp \
  LLAMA/common/{unicode,json}.cpp -L LLAMA/build-cpu/bin -lllama -lggml-base \
  -Wl,-rpath,LLAMA/build-cpu/bin -o llama_chat_ref
./llama_chat_ref MODEL.gguf convs.json ref.tsv [TEMPLATE.jinja]   # vocabulary only
```

`mistral5_nano_forward_check MODEL.gguf REF_DIR [LLAMA_DIR]` (GPU, same build flag) compares
the engine's layer outputs and logits with the NumPy forward and, optionally, a llama.cpp
dump. REF_DIR needs `tokens.txt` and the files `tools/reference/nano_ref.py GGUF_PY_DIR
MODEL.gguf DUMP_DIR 40 REF_DIR` saves (about 17 minutes on CPU); DUMP_DIR is a
`tools/oracle/llama_dump.cpp` dump. It then
runs the batched path (`Engine::Path::kBatched`, quantized activations): looser agreement
with the NumPy forward, and bit-identical results under every chunking it tries.

`NANO_TOPK=N` gives the engine (in the forward check) and `tools/reference/nano_ref.py` an
attention window of N keys instead of the model's 2048, so the 46-token prompt exercises
the lightning indexer in every attention layer; `NANO_CTX=N` sets the check's context. The
reference only needs `tokens.txt` in its DUMP_DIR; layers a llama.cpp dump lacks are not
compared.

`gufo serve ... llm --model MODEL.gguf --context N` runs the serving runner
(`src/runner.cpp`): sessions on the engine behind the component cache. Without
`--context` a session holds 65,536 tokens (the model's 1M would take 21 GiB each).

`NANO_PREFILL=exact gufo prompt ...` reads the prompt on the float path instead of the
batched one, and `NANO_TOKENS_OUT=FILE` writes the generated token ids: together they show
where a batched prefill changes a greedy continuation (docs/PLAN.md, M5).

`NANO_PROFILE=1` makes the engine print time per stage for decode and prompt processing
when it is destroyed (`gufo bench` and `gufo prompt` both do). `NANO_RUNNER_PROFILE=1`
makes the serving runner print, every 512 decoded tokens, the host time per token spent
selecting, in the forward pass, in its checks, in the cache guard and outside the runner.
`NANO_FULL_ROW_SAMPLING=1` makes the runner hand the sampler the whole logit row instead
of the tokens min-p can keep; with a seed the two give the same text, which is the check
for that shortcut (`gufo bench` and `gufo prompt` take the same shortcut, `src/select.cpp`).
`NANO_NO_MULTI_GEMV=1` decodes with one launch per projection instead of one per group
(same results). `NANO_NO_Q4K_DOT=1` decodes Q4_K rows with Gufo's row dot instead of
`src/q4k_dot.hpp` (same results). `mistral5_nano_forward_check --gemv-bench [GIB [COLS]]`
and `--index-bench [PAST [TOKENS]]` need no model: they time the Q4_K row dot and the
indexer-score kernel (`src/index_score.hpp`) against the forms they replaced and check
that the results are bit-equal; run them after touching either header. `NANO_FREE_AFTER_CALL=1` lets the runner sample freely after a tool call,
which shows what its guard removes; `NANO_FREE_CONTROL=1` likewise lifts the rule that
control tokens invalid where the output stands are never selectable; `tools/chat/toolcall_test.py [URL]` sends 40 tool
requests (single, parallel, streamed) to a running server and counts calls, malformed
arguments and content beside a call. `tools/chat/choice_test.py [URL] [MODEL] [--n N]
[--only GROUPS]` covers `tool_choice` (none, required, a named tool), response formats
alone and beside tools, the same through `/v1/messages`, and answers that quote the
control markers as text. `NANO_TEMPLATE_CALLS=1` renders assistant tool calls in history
exactly as the template does, without the newline the runner otherwise writes after each
(the one the call grammar makes the model generate, so that a replayed turn continues
the cached state). `tools/agent/agent_session.py BASE_URL MODEL WORK_DIR [--metrics CMD]`
drives a model through three coding tasks with tools run in a bubblewrap sandbox (no
network) and reports completion, malformed calls, marker text and per-turn cache reuse. The device target links
`gufo::qwen_family` for Gufo's quantized GEMV and WMMA GEMM, an experimental surface.

`gufo serve ... llm --model MODEL.gguf --mmproj MMPROJ.gguf` adds image input
(`src/vision_image.cpp`, `src/vision.hip.cpp`, `src/lt_gemm.*` copied from Gufo).
`mistral5_nano_vision_check MMPROJ.gguf REF_DIR IMAGE.ppm...` (GPU, loads only the tower)
compares its rows with llama.cpp's CPU rows; make the images and the reference with

```sh
python3 tools/vision/make_images.py IMG_DIR          # needs Pillow; PNG, PPM, cases.json
g++ -std=c++17 -O1 -I LLAMA/include -I LLAMA/ggml/include -I LLAMA/tools/mtmd \
  tools/vision/llama_mm_ref.cpp -L LLAMA/build-cpu/bin -lmtmd -lllama -lggml -lggml-base \
  -Wl,-rpath,LLAMA/build-cpu/bin -o llama_mm_ref    # build-cpu needs -DLLAMA_BUILD_TOOLS=ON
MM_WIDTH=3072 ./llama_mm_ref MODEL.gguf MMPROJ.gguf REF_DIR IMG_DIR/*.ppm
```

`MM_NO_FLASH=1` makes a second reference (plain attention) that shows how far llama.cpp
moves under rounding alone; `MM_TRACE=DIR` and the port's `NANO_VISION_TRACE=DIR` write
the same intermediate nodes for a block-by-block comparison. `NANO_VISION_F32=1` runs the
tower with float weights and no input rounding, `NANO_VISION_GELU_ERF=1` uses the exact
GELU in the projector instead of llama.cpp's tanh form, `NANO_IMAGE_MAX_TOKENS=N` changes
the cap on image rows (default 2116), `NANO_VISION_LOG=1` prints each encode.
`NANO_VISION_ATTN_F32=1` runs the tower's attention products on floats instead of half
floats (the default, checked by `mistral5_nano_vision_check`), `NANO_VISION_PROFILE=1`
prints an encode's time per stage.
`tools/vision/image_test.py URL IMG_DIR [openai|anthropic]` asks a running server one
question per image and checks the answers. `tools/vision/format_test.py URL
[openai|anthropic] [PHOTO=word|word ...]` does the same for image formats it generates
(JPEG, WebP, PNG with alpha or a palette, EXIF rotation, several images, a late turn).

`tools/cache/interleave_test.py URL [N_CONV [TURNS [images]]]` alternates the turns of
several long conversations on a running server and prints, per turn, what the
continuation cache reused and how long the restore took. Serve with explicit limits
(`--cache-ram-bytes`, `--cache-disk DIR --cache-disk-bytes N`): a snapshot is 23.5 MB per
1,000 tokens.

Conversations marked `expect_difference` must differ from llama.cpp; the reasons are in
`src/chat_template.hpp`.

`src/unicode_classes.cpp` is generated from llama.cpp's Unicode tables by
`tools/tokenizer/gen_unicode_classes.cpp`; regenerate it instead of editing it.
