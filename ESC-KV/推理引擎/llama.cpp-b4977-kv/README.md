# llama.cpp-b4977-kv

This directory contains the cleaned llama.cpp-based KV-cache research source
tree.

## Upstream base

This code is derived from llama.cpp / ggml, distributed under the MIT license.
The original upstream README is preserved as `README_UPSTREAM.md`.

## Release cleanup

The cleaned release copy excludes `build/`, generated CMake files, compiled
binaries, local machine identifiers from CMake cache files, and binary model or
vocabulary assets. Inherited GitHub Actions workflow files were also removed so
that a new repository does not accidentally run upstream CI or release jobs.

## Build outline

```bash
cmake -S . -B build
cmake --build build --config Release
```

See `README_UPSTREAM.md` and the local `docs/` directory for upstream llama.cpp
usage. Keep generated build outputs out of version control.

## Model assets

No GGUF model files or tokenizer binaries are included in this cleaned release
copy. Users should obtain model assets from official sources and follow the
license terms of the model provider.

## Citation and attribution

When using this directory, cite the associated research paper, llama.cpp / ggml,
and the model provider. See the repository-level `CITATION.cff`.
