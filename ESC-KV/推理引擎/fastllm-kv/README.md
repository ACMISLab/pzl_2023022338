# fastllm-kv

This directory contains the cleaned fastllm-based KV-cache research source tree.
It is intended for source release and reproducibility, not as a binary package.

## Upstream base

This code is derived from fastllm, which is distributed under Apache-2.0. The
original upstream README is preserved as `README_UPSTREAM.md` for build and
usage details inherited from fastllm.

## Release cleanup

The cleaned release copy excludes local build directories, generated CMake
metadata, compiled binaries, shared libraries, local absolute paths from build
products, model files, tokenizer assets, and the upstream WeChat QR image.

## Build outline

```bash
cmake -S . -B build
cmake --build build --config Release
```

Adjust CMake options according to the target backend and hardware. Do not commit
the generated `build/` directory.

## Model assets

Model weights, converted `.flm` files, and tokenizer assets are not included.
Use official model providers or documented conversion scripts, and keep local
model paths outside the repository.

## Citation and attribution

When using this directory, cite the associated research paper, fastllm, and any
model or dataset used in experiments. See the repository-level `CITATION.cff`
for a draft citation list.
