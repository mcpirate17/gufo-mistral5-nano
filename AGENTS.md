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
