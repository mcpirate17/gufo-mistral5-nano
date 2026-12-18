#!/usr/bin/env python3
"""Tensor count and encoded bytes by storage type, from the gguf Python reader.

    gguf_summary.py GGUF_PY_DIR MODEL.gguf

Prints the same `tensors` / `type` / `total` lines as
`mistral5_nano_load_check MODEL.gguf`, as an independent check of the
extension's tensor table (MXFP4 sizes included).
"""
import collections
import sys

sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader  # noqa: E402

reader = GGUFReader(sys.argv[2])
count = collections.Counter()
size = collections.Counter()
for tensor in reader.tensors:
    name = tensor.tensor_type.name
    count[name] += 1
    size[name] += int(tensor.n_bytes)
print(f"tensors {len(reader.tensors)}")
for name in sorted(count):
    print(f"type {name} {count[name]} {size[name]}")
print(f"total {sum(size.values())}")
