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
(same results). `NANO_FREE_AFTER_CALL=1` lets the runner sample freely after a tool call,
which shows what its guard removes; `NANO_FREE_CONTROL=1` likewise lifts the rule that
control tokens invalid where the output stands are never selectable; `tools/chat/toolcall_test.py [URL]` sends 40 tool
requests (single, parallel, streamed) to a running server and counts calls, malformed
arguments and content beside a call. The device target links
`gufo::qwen_family` for Gufo's quantized GEMV and WMMA GEMM, an experimental surface.

Conversations marked `expect_difference` must differ from llama.cpp; the reasons are in
`src/chat_template.hpp`.

`src/unicode_classes.cpp` is generated from llama.cpp's Unicode tables by
`tools/tokenizer/gen_unicode_classes.cpp`; regenerate it instead of editing it.
