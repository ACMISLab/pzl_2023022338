# llama2.c-clusterkv

This directory contains a llama2.c-based implementation of ClusterKV-style
KV-cache management.

## Upstream base

The baseline project is Andrej Karpathy's `llama2.c`, distributed under the MIT
license. This cleaned release keeps the upstream license file and removes local
Git history.

## Main implementation files

- `run.c`: baseline-style inference path.
- `runq.c`: quantized or modified inference path with KV-cache management.
- `kv_cache_manager.c` and `kv_cache_manager.h`: KV-cache management logic.
- `clusterkv_ops.c` and `clusterkv_ops.h`: ClusterKV-style operations.

## Build and run

```bash
make run
./run path/to/model.bin
./runq path/to/model.bin
```

For optimized RISC-V/OpenMP builds, inspect the `runomp` target in `Makefile`
and set compiler flags for your hardware.

## Model assets

No checkpoint or tokenizer binary is included. Generate or download model assets
according to the upstream llama2.c workflow and the applicable model license.

## Citation

Cite the associated research paper, llama2.c, and ClusterKV. A draft citation
entry is included in the repository-level `CITATION.cff`.
