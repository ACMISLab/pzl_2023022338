# Third-Party Notices

This repository is a cleaned research-code release assembled from several
upstream projects and local method implementations. It is not a single-license
monorepo. Each subdirectory keeps its own upstream license file where one is
available.

## Directory license map

| Directory | Upstream base | License status |
| --- | --- | --- |
| `fastllm-kv/` | fastllm | Apache License 2.0. See `fastllm-kv/LICENSE`. |
| `llama.cpp-b4977-kv/` | llama.cpp / ggml | MIT. See `llama.cpp-b4977-kv/LICENSE`. |
| `llama2.c-clusterkv/` | llama2.c | MIT. See `llama2.c-clusterkv/LICENSE`. |
| `llama2.c-H2O/` | llama2.c | MIT. See `llama2.c-H2O/LICENSE`. |
| `llama2.c-our/` | llama2.c-derived local implementation | MIT. See `llama2.c-our/LICENSE`. |
| `llama2.c-pyramidkv/` | llama2.c | MIT. See `llama2.c-pyramidkv/LICENSE`. |
| `llama3.2.c-clusterkv/` | llama3.2.c, derived from llama2.c | MIT. See `llama3.2.c-clusterkv/LICENSE`. |
| `llama3.2.c-H2O/` | llama3.2.c, derived from llama2.c | MIT. See `llama3.2.c-H2O/LICENSE`. |
| `llama3.2.c-our/` | llama3.2.c, derived from llama2.c | MIT. See `llama3.2.c-our/LICENSE`. |
| `llama3.2.c-pyramidkv/` | llama3.2.c, derived from llama2.c | MIT. See `llama3.2.c-pyramidkv/LICENSE`. |

## Upstream projects

- fastllm: `https://github.com/ztxz16/fastllm`
- llama.cpp: `https://github.com/ggml-org/llama.cpp`
- llama2.c: `https://github.com/karpathy/llama2.c`
- llama3.2.c: `https://github.com/Dylan-Harden3/llama3.2.c`

The upstream README files that were present in the local source trees are kept
as `README_UPSTREAM.md` in the relevant cleaned subdirectories.

## Research methods and papers

The H2O, PyramidKV, and ClusterKV directories are method implementations or
comparative baselines. Cite the corresponding papers when reporting results.
Draft citation metadata is provided in `CITATION.cff`.

If future revisions copy code directly from an official implementation of H2O,
PyramidKV, ClusterKV, or another method, add that implementation's license and
copyright notice here before publishing.

## Model and tokenizer assets

This release copy intentionally does not redistribute model weights, converted
checkpoints, GGUF files, tokenizer binaries, or Meta Llama tokenizer assets.
Users must obtain model assets from the official providers and comply with the
applicable model license and acceptable-use terms.

## Maintainer checklist

- Keep upstream license files in their subdirectories.
- Do not label the whole repository as a single MIT or Apache-2.0 package
  without preserving the per-directory license map above.
- Before archival release, replace placeholder paper metadata in `CITATION.cff`
  with the accepted paper's final metadata.
