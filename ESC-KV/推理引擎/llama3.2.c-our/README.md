# llama3.2.c-our

This directory contains the Llama 3.2 C implementation of the proposed KV-cache
method.

## Upstream base

This code is derived from `llama3.2.c`, which adapts llama2.c-style inference to
the Llama 3.2 model family. The original upstream README is preserved as
`README_UPSTREAM.md`.

## Main implementation files

- `run.c`: baseline-style Llama 3.2 inference path.
- `runq.c`: modified inference path for the proposed method.
- `kv_cache_manager.c` and `kv_cache_manager.h`: core KV-cache management logic.
- `semantic_kv_manager.c`, `semantic_kv_manager.h`, and
  `semantic_kv_manager_optimized.c`: semantic KV-cache selection and optimized
  implementation.
- `rvv_memops.h`: optional RISC-V vector helper routines.

## Build and run

Install PCRE development headers, then build:

```bash
make run
./run path/to/model.bin
./runq path/to/model.bin
```

The OpenMP/RISC-V optimized targets in `Makefile` may require architecture
specific compiler flags. Review and adjust them before running on a new machine.

## Model assets

No Llama 3.2 checkpoint or tokenizer asset is included. Obtain model files from
the official provider under the applicable license, then export or convert them
locally.

## Citation

Cite the associated research paper and the upstream llama3.2.c / llama2.c
projects. If this method is compared against H2O, PyramidKV, or ClusterKV, cite
those papers as well. A draft citation file is included at the repository root.
