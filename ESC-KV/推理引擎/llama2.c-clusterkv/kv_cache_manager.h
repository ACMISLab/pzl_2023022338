#ifndef KV_CACHE_MANAGER_H
#define KV_CACHE_MANAGER_H

#include <stddef.h>

/**
 * H2O (Heavy Hitters + Recent) KV cache manager (Real Drop / physical deletion).
 *
 * Key properties (matching the reference implementation in the provided doc):
 * - Per-layer, per-head accumulated attention score table: (n_heads, seq_len)
 * - When cached length exceeds cache_size, evict per-head with Heavy-Hitter + Recent
 * - Physically compact K/V (gather) so the next step uses a shorter KV cache
 */

typedef struct {
    int hh_size;         // heavy hitters budget (tokens), per-head top-k from history
    int recent_size;     // recent budget (tokens), always keep last recent_size tokens
    int cache_size;      // hh_size + recent_size
} H2OConfig;

typedef struct {
    int tokens_in_use;     // current cached tokens (may be cache_size+1 before eviction)
    float *hh_scores;      // accumulated attention scores (n_heads * allocated_capacity)

    // scratch buffers to avoid per-step malloc/free in eviction
    int *work_indices;     // allocated_capacity
    int *keep_indices;     // allocated_capacity

    int eviction_count;    // per-layer eviction counter (for debug throttling)
} H2OLayerCache;

/**
 * ClusterKV (K-means clustering based) KV cache manager.
 *
 * Key properties:
 * - Per-layer clustering of keys using K-means algorithm
 * - Token selection based on cluster similarity to current query
 * - Combines sink tokens + cluster-selected + window tokens
 * - Periodic cluster updates during decode phase
 */

typedef struct {
    int sink;               // sink tokens (always keep first N tokens)
    int prefill_nlist;      // number of clusters for prefill phase
    int niter;              // K-means iteration count
    int token_budget;       // total token budget for decode
    int window;             // window size (always keep recent N tokens)
    int window_nlist;       // number of clusters for window tokens
    int offload;            // enable CPU offload (not implemented yet)
} ClusterKVConfig;

typedef struct {
    int tokens_in_use;      // current cached tokens
    int num_clusters;       // current number of clusters
    int max_clusters;       // max clusters (prefill_nlist + window_nlist incremental)

    // Clustering metadata: [n_heads * num_clusters * head_size]
    float *centroids;       // cluster centers

    // Per-cluster info: [n_heads * max_clusters]
    int *cluster_size;      // size of each cluster
    int *cluster_size_ps;   // prefix sum of cluster sizes

    // Token organization: [n_heads * seq_len]
    int *cluster_key_indices;  // sorted token indices by cluster label

    // Decode phase selection: [n_heads * max_clusters]
    int *neigh_c;           // neighbor cluster indices
    int *neigh_c_size;      // number of neighbor clusters per head

    // Selected tokens: [n_heads * token_budget]
    int *sel_token_indices; // final selected token indices
} ClusterKVLayerCache;

typedef struct {
    // H2O configuration and state (keep original field names for backward compatibility)
    H2OConfig config;               // H2O configuration
    H2OLayerCache *layers;          // per-layer H2O cache state

    // ClusterKV configuration and state
    int use_clusterkv;              // 1 for ClusterKV, 0 for H2O
    ClusterKVConfig config_clusterkv;  // ClusterKV configuration
    ClusterKVLayerCache *layers_clusterkv;  // per-layer ClusterKV cache state

    // Shared KV storage (used by both H2O and ClusterKV)
    // Flattened layout: [layer][head][token][head_size]
    float *key_cache;
    float *value_cache;

    int n_layers;
    int n_heads;
    int seq_len;                // model max context length
    int head_size;              // per-head dimension

    int allocated_capacity;     // per-layer token capacity (<= seq_len)
    size_t layer_stride;        // floats per layer in key_cache/value_cache
    size_t head_stride;         // floats per head in key_cache/value_cache
    int is_initialized;
} KVCacheManager;

void kv_cache_manager_init(
    KVCacheManager *manager,
    int n_layers,
    int n_heads,
    int seq_len,
    int head_size,
    int min_capacity
);

void kv_cache_manager_free(KVCacheManager *manager);
void kv_cache_manager_reset(KVCacheManager *manager);
void kv_cache_manager_resize(KVCacheManager *manager, int new_capacity);

H2OLayerCache* kv_cache_manager_get_layer(KVCacheManager *manager, int layer);
float* kv_cache_manager_get_key_cache(KVCacheManager *manager, int layer, int head);
float* kv_cache_manager_get_value_cache(KVCacheManager *manager, int layer, int head);

void kv_cache_manager_update_h2o_scores(
    KVCacheManager *manager,
    int layer,
    int head,
    const float *att,
    int len,
    int num_new_tokens
);

void kv_cache_manager_apply_h2o(
    KVCacheManager *manager,
    int layer
);

// ============================================================================
// ClusterKV specific functions
// ============================================================================

void kv_cache_manager_init_clusterkv(
    KVCacheManager *manager,
    int n_layers,
    int n_heads,
    int seq_len,
    int head_size,
    int sink,
    int prefill_nlist,
    int niter,
    int token_budget,
    int window,
    int window_nlist,
    int offload
);

void kv_cache_manager_free_clusterkv(KVCacheManager *manager);
void kv_cache_manager_reset_clusterkv(KVCacheManager *manager);

ClusterKVLayerCache* kv_cache_manager_get_clusterkv_layer(
    KVCacheManager *manager,
    int layer
);

#endif // KV_CACHE_MANAGER_H
