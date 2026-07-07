#pragma once

#include "llama.h"

#include <cstdint>

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int      n_threads;       // number of threads to use for generation
    int      n_threads_batch; // number of threads to use for batch processing

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float defrag_thold;

    // Dynamic KV cache eviction / selection
    bool     kv_dyn;
    uint32_t kv_dyn_max;
    uint32_t kv_dyn_recent;
    uint32_t kv_dyn_sink;
    uint32_t kv_dyn_query;
    float    kv_dyn_decay;
    int32_t  kv_dyn_attn_layer;
    float    kv_dyn_keep_ratio;
    uint32_t kv_dyn_decode_interval;

    uint32_t kv_dyn_branch_threshold;
    uint32_t kv_dyn_branch1_extra;
    uint32_t kv_dyn_branch3_max;
    float    kv_dyn_branch1_keep_ratio;
    float    kv_dyn_branch3_keep_ratio;

    float    kv_dyn_entropy_min_ratio;
    float    kv_dyn_entropy_decay;

    bool     kv_dyn_decode_only;
    bool     kv_dyn_auto;
    bool     kv_dyn_entropy;
    bool     kv_dyn_prefill_attn;
    bool     kv_dyn_runq_full;

    bool embeddings;
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool no_perf;
    bool warmup;

    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
};
