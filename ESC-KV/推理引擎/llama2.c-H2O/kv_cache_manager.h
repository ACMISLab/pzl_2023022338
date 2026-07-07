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

typedef struct {
    H2OConfig config;

    H2OLayerCache *layers;      // per-layer KV state

    // Flattened KV storage (per-head, RealDrop-compatible):
    // [layer][head][token][head_size]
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

#endif // KV_CACHE_MANAGER_H
