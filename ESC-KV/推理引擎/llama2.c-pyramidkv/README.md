# llama2.c-pyramidkv

This directory contains a llama2.c-based implementation of PyramidKV-style
KV-cache allocation.

## Upstream base

The baseline project is Andrej Karpathy's `llama2.c`, distributed under the MIT
license. This cleaned release keeps the upstream license file and removes local
Git history.

## Main implementation files

- `run.c`: baseline-style inference path.
- `runq.c`: quantized or modified inference path with PyramidKV-style cache
  allocation.
- `kv_cache_manager.c` and `kv_cache_manager.h`: KV-cache budget and eviction
  logic.

## Build and run

```bash
make run
./run path/to/model.bin
./runq path/to/model.bin
```

For optimized builds, inspect `Makefile` and set compiler flags for the target
machine.

## Model assets

No checkpoint or tokenizer binary is included. Generate or download model assets
according to the upstream llama2.c workflow and the applicable model license.

## Citation

Cite the associated research paper, llama2.c, and PyramidKV. A draft citation
entry is included in the repository-level `CITATION.cff`.
