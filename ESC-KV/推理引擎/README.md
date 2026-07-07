# KV Cache Optimization Research Code

This directory is a cleaned GitHub release candidate assembled from local
research source trees. It keeps source code and documentation, and intentionally
excludes local history, build products, temporary experiment files, and model
assets that should not be published as source code.

## Repository layout

- `fastllm-kv/`: fastllm-based KV-cache research code.
- `llama.cpp-b4977-kv/`: llama.cpp-based KV-cache research code.
- `llama2.c-clusterkv/`: llama2.c implementation of ClusterKV-style KV-cache
  management.
- `llama2.c-H2O/`: llama2.c implementation of H2O-style KV-cache eviction.
- `llama2.c-our/`: llama2.c implementation of the proposed method.
- `llama2.c-pyramidkv/`: llama2.c implementation of PyramidKV-style KV-cache
  allocation.
- `llama3.2.c-clusterkv/`: Llama 3.2 C implementation with ClusterKV-style
  KV-cache management.
- `llama3.2.c-H2O/`: Llama 3.2 C implementation with H2O-style KV-cache
  eviction.
- `llama3.2.c-our/`: Llama 3.2 C implementation of the proposed method.
- `llama3.2.c-pyramidkv/`: Llama 3.2 C implementation with PyramidKV-style
  KV-cache allocation.

## What is excluded from this release copy

The release copy excludes:

- nested `.git` directories and local Git logs;
- CMake/build directories and generated build metadata;
- compiled binaries and object files, including `run`, `runq`, `*.exe`, `*.o`,
  `*.dll`, `*.so`, and similar artifacts;
- timestamped backup files such as `*.bak.*`;
- local model assets and tokenizer binaries such as `*.bin`, `*.model`,
  `*.gguf`, `*.safetensors`, and checkpoints;
- inherited GitHub Actions workflow directories that may trigger upstream CI or
  release automation in a new repository.

The original local source directories were not modified when this release copy
was created.

## Reproducibility notes

Each method directory contains its own `README.md` with the intended upstream
base, the main changed files, and a minimal build/run outline. Model checkpoints
and tokenizers are not included. Users should obtain model files from the
official provider under the applicable license, then pass local paths to the
build or export scripts.

For the compact `llama*.c-*` implementations, the common workflow is:

```bash
make run
./run path/to/model.bin
./runq path/to/model.bin
```

Some Llama 3.2 variants require PCRE development headers because the tokenizer
uses regex splitting. Optimized targets may require OpenMP, RISC-V vector
extensions, or architecture-specific compiler flags; see the local `Makefile`
inside each directory.

## Citation

See `CITATION.cff` for a draft citation file. Before a public archival release,
replace the TODO entry for this repository with the final paper title, authors,
venue, DOI, and version tag.

## Licensing and third-party code

This repository contains code derived from multiple upstream projects. Keep the
upstream license files and document the modification scope when publishing:

- fastllm is distributed under Apache-2.0.
- llama.cpp and llama2.c are distributed under MIT-style licenses.
- Llama model weights and tokenizer assets are governed by Meta's Llama license
  terms and are not redistributed here.

See `THIRD_PARTY_NOTICES.md` for the per-directory license map. The
`llama2.c-our/` directory now includes an MIT license file that preserves the
upstream llama2.c copyright notice and adds a project-author notice for the
local modifications. Review the project-author name before final publication.

## Pre-publication checklist

- Confirm that every method README matches the final paper terminology.
- Fill in the TODO fields in `CITATION.cff`.
- Review the project-author notice in `llama2.c-our/LICENSE`.
- Re-run the privacy and artifact scan before pushing to GitHub.
