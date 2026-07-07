# llama3.2.c-pyramidkv

This directory contains a Llama 3.2 C implementation with PyramidKV-style
KV-cache allocation.

## Upstream base

This code is derived from `llama3.2.c`, which adapts llama2.c-style inference to
the Llama 3.2 model family. The original upstream README is preserved as
`README_UPSTREAM.md`.

## Main implementation files

- `run.c`: baseline-style Llama 3.2 inference path.
- `runq.c`: modified inference path with PyramidKV-style cache allocation.
- `kv_cache_manager.c` and `kv_cache_manager.h`: KV-cache budget and eviction
  logic.

## Build and run

Install PCRE development headers, then build:

```bash
make run
./run path/to/model.bin
./runq path/to/model.bin
```

For optimized builds, inspect `Makefile` and adjust compiler flags for your
target machine.

## Model assets

No Llama 3.2 checkpoint or tokenizer asset is included. Obtain model files from
the official provider under the applicable license, then export or convert them
locally.

## Citation

Cite the associated research paper, llama3.2.c, llama2.c, and PyramidKV. A draft
citation entry is included in the repository-level `CITATION.cff`.
