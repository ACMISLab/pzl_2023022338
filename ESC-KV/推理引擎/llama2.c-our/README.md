# llama2.c-our

This directory contains the llama2.c-based implementation of the proposed
KV-cache method.

## Upstream base

This directory is derived from Andrej Karpathy's `llama2.c`. The cleaned
release copy includes `LICENSE`, which preserves the upstream MIT license notice
and adds a project-author notice for local modifications. Review the
project-author name before final publication.

## Main implementation files

- `run.c`: baseline-style inference path.
- `runq.c`: modified inference path for the proposed method.
- `kv_cache_manager.c` and `kv_cache_manager.h`: core KV-cache management logic.
- `semantic_kv_manager.c`, `semantic_kv_manager.h`, and
  `semantic_kv_manager_optimized.c`: semantic KV-cache selection and optimized
  implementation.
- `rvv_memops.h`: optional RISC-V vector helper routines.

## Build and run

```bash
make run
./run path/to/model.bin
./runq path/to/model.bin
```

The OpenMP/RISC-V optimized targets in `Makefile` may require architecture
specific compiler flags. Review and adjust them before running on a new machine.

## Model assets

No checkpoint or tokenizer binary is included. Generate or download model assets
according to the upstream llama2.c workflow and the applicable model license.

## Citation

Cite the associated research paper and the upstream llama2.c project. If this
method is compared against H2O, PyramidKV, or ClusterKV, cite those papers as
well. A draft citation file is included at the repository root.
