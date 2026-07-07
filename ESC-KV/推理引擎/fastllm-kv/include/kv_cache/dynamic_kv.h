#ifndef FASTLLM_KV_CACHE_DYNAMIC_KV_H
#define FASTLLM_KV_CACHE_DYNAMIC_KV_H

#include "fastllm.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace fastllm {

// ESC-KV-style dynamic KV-cache strategy:
// - Prefill: (1) cache last (instruction + recent window) queries
//           (2) compute per-layer attention entropy (normalized)
//           (3) K-means clustering on non-protected prompt keys
//           (4) pyramid base budget + entropy/global-normalized budget allocation
//           (5) refined cluster selection (query->cluster, query->token for last partial cluster)
// - Decode: hybrid eviction (cluster-quota selection) driven by time-decayed attention weights

struct DynamicKVTokenData {
    float accumulated_weight = 0.0f;
    float access_frequency = 0.0f;
    float attention_trend = 0.0f;
    float prev_attention = 0.0f;
};

struct DynamicKVCluster {
    // Cluster center in flattened KV space [n_kv_heads * head_dim].
    std::vector<float> center;
    // Token indices (during prefill: absolute prompt positions; during decode eviction: cache indices).
    std::vector<int> token_indices;
};

struct DynamicKVConfig {
    bool enabled = false;

    // SemanticPyramidKV: maximum budget for shallow layer (layer 0). Other layers get a pyramid-scaled base budget.
    int semantic_base_budget = 1024;

    // Recent tokens to hard-keep in decode eviction.
    int window_size = 64;

    // First N tokens are included in the prompt-protected prefix.
    int sink_tokens = 16;

    // Instruction tokens at the end of the prompt are part of the prompt-protected set.
    // In llama2.c this is dynamically detected from the prompt text.
    // 0 => auto-detect in basellm (fallback to 64 if unknown).
    int instruction_length = 0;

    // Time-decay used in accumulated attention update.
    float decode_attention_decay_lambda = 0.98f;

    // ===== Prefill clustering + budget allocation (defaults match runq.c) =====
    float entropy_alpha = 0.3f;          // budget sensitivity to entropy ratio (H_l/H_mean)^alpha
    float min_layer_budget_ratio = 0.1f; // minimum per-layer budget ratio (relative to semantic_base_budget)
    int max_kmeans_iterations = 30;
    float kmeans_tolerance = 1e-4f;
    int prefill_k_selection_mode = 2;       // 0: elbow (slow), 1: heuristic fixed-k, 2: entropy-adaptive fixed-k
    int prefill_target_cluster_size = 32;   // S_base
    int prefill_kmeans_n_init = 3;          // multiple restarts, keep best WCSS
    float cluster_importance_beta = 0.7f;   // instruction vs recent query mixing weight (beta)
    float cluster_variance_gamma = 0.5f;    // intra-cluster variance penalty weight

    // Enable prefill compression and decode eviction.
    bool enable_prefill_compression = true;
    bool enable_decode_eviction = true;
};

struct DynamicKVLayerState {
    int base_budget = 0;       // B_l^base (pyramid)
    int budget = 0;            // B_l (after entropy correction)
    int max_capacity = 0;      // B_l + 2W (expansion capacity)
    int last_eviction_pos = -1;
    float layer_decay_factor = 1.0f;

    float average_attention_entropy = 0.0f; // normalized [0,1]
    float cluster_intra_variance = 0.0f;    // prefill cluster compactness for budget redistribution

    // Prefill query cache: last (instruction_length + window_size) query vectors for this layer.
    // Layout: [prefill_query_len, query_dim] where query_dim = n_heads * head_dim.
    std::vector<float> prefill_queries;
    int prefill_query_len = 0;

    // Prefill clustering state (cluster centers + token lists).
    std::vector<DynamicKVCluster> clusters;

    // Decode eviction workspace buffers (reused to avoid per-eviction allocations).
    std::vector<float> ws_token_scores;
    std::vector<uint8_t> ws_selected_mask;
    std::vector<int> ws_selected_history;
    std::vector<int> ws_cluster_counts;
    std::vector<float> ws_cluster_importance;
    std::vector<int> ws_cluster_quota;
    std::vector<float> ws_cluster_sums;

    std::vector<DynamicKVTokenData> token_data;
    std::vector<int> token_positions; // cache_index -> original absolute position
};

struct DynamicKVState {
    DynamicKVConfig cfg;

    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int query_dim = 0; // n_heads * head_dim
    int kv_dim = 0;    // n_kv_heads * head_dim

    bool decode_started = false;
    int prompt_length = 0; // absolute length at end of prefill (before compression)
    int current_pos = 0;   // absolute position (from positionIds)

    std::vector<DynamicKVLayerState> layers;
};

// Per-session DynamicKVState registry keyed by KV-cache Data::cacheUid (layer-0 key cacheUid is used as session id).
// This is required for fastllm's multi-handle concurrency where KV caches live in ResponseContext objects.
std::shared_ptr<DynamicKVState> DynamicKVGetOrCreateState(long long session_id);
void DynamicKVEraseState(long long session_id);

DynamicKVConfig DynamicKVConfigFromGeneration(const GenerationConfig &gen);

// Initialize or refresh per-layer budgets/capacities based on model shape and generation config.
void DynamicKVEnsureInitialized(DynamicKVState &state,
                                const DynamicKVConfig &cfg,
                                int n_layers,
                                int n_heads,
                                int n_kv_heads,
                                int head_dim);

// Prefill: cache last (instruction + window) query vectors for this layer (batch==1).
// `q` must be on CPU and shaped as [n_heads, seqlen, head_dim] (after RoPE + permute + reshape in llama.cpp).
void DynamicKVCachePrefillQueries(DynamicKVState &state,
                                 int layer,
                                 const Data &q);

// Prefill: compute entropy/budgets, run clustering+selection, and compact KV for all layers.
// This should be called once after the prefill forward (maxLen > 1, batch==1).
void DynamicKVFinalizePrefill(DynamicKVState &state,
                             std::vector<std::pair<Data, Data>> &pastKeyValues);

// Same as above but for fastllm batched forward path (vector of pointers).
void DynamicKVFinalizePrefill(DynamicKVState &state,
                             std::vector<std::pair<Data *, Data *>> &pastKeyValues);

// Decode: update token_data from per-head attention weights (q_len == 1). `att` is [n_heads, k_len].
void DynamicKVUpdateFromDecodeAttention(DynamicKVState &state,
                                       int layer,
                                       const float *att,
                                       int k_len);

// Decode: if length reaches trigger (B + W), evict to B (keep sink + top scored history + recent window).
// Eviction is done in-place within existing KV buffers (no reallocation).
bool DynamicKVEvictDecodeLayerIfNeeded(DynamicKVState &state,
                                      int layer,
                                      Data &pastKey,
                                      Data &pastValue);

} // namespace fastllm

#endif // FASTLLM_KV_CACHE_DYNAMIC_KV_H
