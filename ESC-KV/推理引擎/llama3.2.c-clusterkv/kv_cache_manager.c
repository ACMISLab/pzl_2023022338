#include "kv_cache_manager.h"
#include "clusterkv_ops.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int clamp_int(int value, int min_value, int max_value) {
    if (value < min_value) return min_value;
    if (value > max_value) return max_value;
    return value;
}

static void compute_h2o_sizes(KVCacheManager *manager, int min_capacity) {
    int seq_len = manager->seq_len;
    if (seq_len < 1) seq_len = 1;

    int hh_size = manager->config.hh_size;
    int recent_size = manager->config.recent_size;

    if (hh_size < 0) hh_size = 0;
    if (recent_size < 1) recent_size = 1;

    // Ensure budgets fit within seq_len
    if (recent_size > seq_len) recent_size = seq_len;
    if (hh_size > seq_len - recent_size) hh_size = seq_len - recent_size;

    int cache_size = hh_size + recent_size;
    cache_size = clamp_int(cache_size, 1, seq_len);

    // If cache_size reaches seq_len, no eviction is needed and we must not exceed seq_len.
    int allocated_capacity = (cache_size < seq_len) ? (cache_size + 1) : seq_len;
    if (min_capacity < 0) min_capacity = 0;
    if (min_capacity > 0) {
        int bounded = clamp_int(min_capacity, 1, seq_len);
        if (bounded > allocated_capacity) allocated_capacity = bounded;
    }

    manager->config.hh_size = hh_size;
    manager->config.recent_size = recent_size;
    manager->config.cache_size = cache_size;
    manager->allocated_capacity = allocated_capacity;

    manager->head_stride = (size_t)manager->allocated_capacity * (size_t)manager->head_size;
    manager->layer_stride = (size_t)manager->n_heads * manager->head_stride;
}

void kv_cache_manager_init(
    KVCacheManager *manager,
    int n_layers,
    int n_heads,
    int seq_len,
    int head_size,
    int min_capacity)
{
    if (!manager) return;

    manager->n_layers = n_layers;
    manager->n_heads = n_heads;
    manager->seq_len = seq_len;
    manager->head_size = head_size;

    // Default H2O budgets (can be overridden by setting manager->config before init)
    if (manager->config.hh_size == 0 && manager->config.recent_size == 0) {
        manager->config.hh_size = 128;
        manager->config.recent_size = 64;
    }

    compute_h2o_sizes(manager, min_capacity);

    manager->layers = (H2OLayerCache *)calloc((size_t)n_layers, sizeof(H2OLayerCache));
    if (!manager->layers) {
        fprintf(stderr, "Failed to allocate KVCacheManager layer metadata\n");
        exit(EXIT_FAILURE);
    }

    // Per-layer score buffers
    for (int l = 0; l < n_layers; l++) {
        manager->layers[l].tokens_in_use = 0;
        manager->layers[l].eviction_count = 0;
        manager->layers[l].hh_scores = (float *)calloc(
            (size_t)manager->n_heads * (size_t)manager->allocated_capacity, sizeof(float));
        manager->layers[l].work_indices = (int *)malloc((size_t)manager->allocated_capacity * sizeof(int));
        manager->layers[l].keep_indices = (int *)malloc((size_t)manager->allocated_capacity * sizeof(int));
        if (!manager->layers[l].hh_scores || !manager->layers[l].work_indices || !manager->layers[l].keep_indices) {
            fprintf(stderr, "Failed to allocate H2O layer buffers for layer %d\n", l);
            exit(EXIT_FAILURE);
        }
    }

    // Flattened KV storage: [layer][head][token][head_size]
    size_t total_floats = (size_t)n_layers * manager->layer_stride;

    manager->key_cache = (float *)calloc(total_floats, sizeof(float));
    manager->value_cache = (float *)calloc(total_floats, sizeof(float));
    if (!manager->key_cache || !manager->value_cache) {
        fprintf(stderr, "Failed to allocate H2O KV cache: %zu floats (%.2f MB)\n",
                total_floats, (double)total_floats * sizeof(float) / (1024.0 * 1024.0));
        exit(EXIT_FAILURE);
    }

    fprintf(stderr,
            "[H2O][DEBUG] KV cache allocated: layers=%d, heads=%d, cap=%d, head_size=%d, total=%.2f MB (hh=%d, recent=%d, cache=%d)\n",
            n_layers,
            n_heads,
            manager->allocated_capacity,
            head_size,
            (double)total_floats * sizeof(float) / (1024.0 * 1024.0),
            manager->config.hh_size,
            manager->config.recent_size,
            manager->config.cache_size);

    manager->is_initialized = 1;
}

void kv_cache_manager_resize(KVCacheManager *manager, int new_capacity) {
    if (!manager || !manager->is_initialized) return;

    int old_capacity = manager->allocated_capacity;
    int bounded = clamp_int(new_capacity, 1, manager->seq_len);
    if (bounded == old_capacity) return;

    // Ensure we never shrink below currently used tokens in any layer.
    int max_tokens_in_use = 0;
    for (int l = 0; l < manager->n_layers; l++) {
        if (manager->layers[l].tokens_in_use > max_tokens_in_use) {
            max_tokens_in_use = manager->layers[l].tokens_in_use;
        }
    }
    if (bounded < max_tokens_in_use) bounded = max_tokens_in_use;

    size_t new_head_stride = (size_t)bounded * (size_t)manager->head_size;
    size_t new_layer_stride = (size_t)manager->n_heads * new_head_stride;
    size_t total_floats = (size_t)manager->n_layers * new_layer_stride;

    float *new_keys = (float *)calloc(total_floats, sizeof(float));
    float *new_vals = (float *)calloc(total_floats, sizeof(float));
    if (!new_keys || !new_vals) {
        free(new_keys);
        free(new_vals);
        fprintf(stderr, "Failed to resize H2O KV cache to cap=%d\n", bounded);
        exit(EXIT_FAILURE);
    }

    // Copy KV content (per layer/head, first tokens_in_use tokens).
    for (int l = 0; l < manager->n_layers; l++) {
        int tokens = manager->layers[l].tokens_in_use;
        for (int h = 0; h < manager->n_heads; h++) {
            float *src_k = manager->key_cache + (size_t)l * manager->layer_stride + (size_t)h * manager->head_stride;
            float *src_v = manager->value_cache + (size_t)l * manager->layer_stride + (size_t)h * manager->head_stride;
            float *dst_k = new_keys + (size_t)l * new_layer_stride + (size_t)h * new_head_stride;
            float *dst_v = new_vals + (size_t)l * new_layer_stride + (size_t)h * new_head_stride;
            memcpy(dst_k, src_k, (size_t)tokens * (size_t)manager->head_size * sizeof(float));
            memcpy(dst_v, src_v, (size_t)tokens * (size_t)manager->head_size * sizeof(float));
        }
    }

    // Resize per-layer buffers (scores + indices).
    for (int l = 0; l < manager->n_layers; l++) {
        H2OLayerCache *st = &manager->layers[l];
        int tokens = st->tokens_in_use;

        float *new_scores = (float *)calloc((size_t)manager->n_heads * (size_t)bounded, sizeof(float));
        int *new_work = (int *)malloc((size_t)bounded * sizeof(int));
        int *new_keep = (int *)malloc((size_t)bounded * sizeof(int));
        if (!new_scores || !new_work || !new_keep) {
            free(new_scores);
            free(new_work);
            free(new_keep);
            fprintf(stderr, "Failed to resize H2O layer buffers (layer=%d, cap=%d)\n", l, bounded);
            exit(EXIT_FAILURE);
        }

        for (int h = 0; h < manager->n_heads; h++) {
            float *src = st->hh_scores + (size_t)h * (size_t)old_capacity;
            float *dst = new_scores + (size_t)h * (size_t)bounded;
            memcpy(dst, src, (size_t)tokens * sizeof(float));
        }

        free(st->hh_scores);
        free(st->work_indices);
        free(st->keep_indices);
        st->hh_scores = new_scores;
        st->work_indices = new_work;
        st->keep_indices = new_keep;
    }

    free(manager->key_cache);
    free(manager->value_cache);
    manager->key_cache = new_keys;
    manager->value_cache = new_vals;

    manager->allocated_capacity = bounded;
    manager->head_stride = new_head_stride;
    manager->layer_stride = new_layer_stride;
}

void kv_cache_manager_free(KVCacheManager *manager) {
    if (!manager) return;

    if (manager->layers) {
        for (int l = 0; l < manager->n_layers; l++) {
            free(manager->layers[l].hh_scores);
            manager->layers[l].hh_scores = NULL;
            free(manager->layers[l].work_indices);
            manager->layers[l].work_indices = NULL;
            free(manager->layers[l].keep_indices);
            manager->layers[l].keep_indices = NULL;
        }
        free(manager->layers);
        manager->layers = NULL;
    }

    free(manager->key_cache);
    manager->key_cache = NULL;

    free(manager->value_cache);
    manager->value_cache = NULL;

    manager->is_initialized = 0;
}

void kv_cache_manager_reset(KVCacheManager *manager) {
    if (!manager) return;
    if (!manager->layers) return;

    for (int l = 0; l < manager->n_layers; l++) {
        manager->layers[l].tokens_in_use = 0;
        manager->layers[l].eviction_count = 0;
        if (manager->layers[l].hh_scores) {
            memset(
                manager->layers[l].hh_scores,
                0,
                (size_t)manager->n_heads * (size_t)manager->allocated_capacity * sizeof(float));
        }
    }
}

H2OLayerCache* kv_cache_manager_get_layer(KVCacheManager *manager, int layer) {
    if (!manager || !manager->layers) return NULL;
    if (layer < 0 || layer >= manager->n_layers) return NULL;
    return &manager->layers[layer];
}

float* kv_cache_manager_get_key_cache(KVCacheManager *manager, int layer, int head) {
    if (!manager || !manager->key_cache) return NULL;
    if (layer < 0 || layer >= manager->n_layers) return NULL;
    if (head < 0 || head >= manager->n_heads) return NULL;
    return manager->key_cache + (size_t)layer * manager->layer_stride + (size_t)head * manager->head_stride;
}

float* kv_cache_manager_get_value_cache(KVCacheManager *manager, int layer, int head) {
    if (!manager || !manager->value_cache) return NULL;
    if (layer < 0 || layer >= manager->n_layers) return NULL;
    if (head < 0 || head >= manager->n_heads) return NULL;
    return manager->value_cache + (size_t)layer * manager->layer_stride + (size_t)head * manager->head_stride;
}

void kv_cache_manager_update_h2o_scores(
    KVCacheManager *manager,
    int layer,
    int head,
    const float *att,
    int len,
    int num_new_tokens)
{
    if (!manager || !att) return;
    if (layer < 0 || layer >= manager->n_layers) return;
    if (head < 0 || head >= manager->n_heads) return;

    H2OLayerCache *st = &manager->layers[layer];
    if (!st->hh_scores) return;

    if (len > manager->allocated_capacity) len = manager->allocated_capacity;
    if (num_new_tokens < 1) num_new_tokens = 1;
    if (num_new_tokens > len) num_new_tokens = len;

    float *scores = st->hh_scores + (size_t)head * (size_t)manager->allocated_capacity;
    int old_len = len - num_new_tokens;
    if (old_len < 0) old_len = 0;

    // Match the reference logic:
    // new_scores[:, :-num_new_tokens] += old_scores; new_scores[:, -num_new_tokens:] = attn
    for (int i = 0; i < old_len; i++) {
        scores[i] += att[i];
    }
    for (int i = old_len; i < len; i++) {
        scores[i] = att[i];
    }
}

static void sort_indices_by_score_desc_stable(const float *scores, int *indices, int n) {
    // Simple O(n^2) sort; n is at most allocated_capacity (typically cache_size+1).
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            float si = scores[indices[i]];
            float sj = scores[indices[j]];
            if (sj > si || (sj == si && indices[j] < indices[i])) {
                int tmp = indices[i];
                indices[i] = indices[j];
                indices[j] = tmp;
            }
        }
    }
}

static void sort_int_asc(int *arr, int n) {
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (arr[j] < arr[i]) {
                int tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
            }
        }
    }
}

void kv_cache_manager_apply_h2o(
    KVCacheManager *manager,
    int layer)
{
    if (!manager || !manager->layers) return;
    if (layer < 0 || layer >= manager->n_layers) return;

    H2OLayerCache *st = &manager->layers[layer];
    int total_tokens = st->tokens_in_use;
    int cache_size = manager->config.cache_size;
    if (total_tokens <= cache_size) return;

    int hh_size = manager->config.hh_size;
    int recent_size = manager->config.recent_size;

    if (recent_size > total_tokens) recent_size = total_tokens;
    int history_tokens = total_tokens - recent_size;
    if (history_tokens < 0) history_tokens = 0;
    if (hh_size > history_tokens) hh_size = history_tokens;

    int keep_total = hh_size + recent_size;
    if (keep_total <= 0) return;

    if (!st->work_indices || !st->keep_indices) return;

    for (int h = 0; h < manager->n_heads; h++) {
        float *scores = st->hh_scores + (size_t)h * (size_t)manager->allocated_capacity;

        // Select heavy hitters from history [0, history_tokens)
        for (int i = 0; i < history_tokens; i++) {
            st->work_indices[i] = i;
        }
        sort_indices_by_score_desc_stable(scores, st->work_indices, history_tokens);

        int write = 0;
        for (int i = 0; i < hh_size; i++) {
            st->keep_indices[write++] = st->work_indices[i];
        }
        for (int i = total_tokens - recent_size; i < total_tokens; i++) {
            st->keep_indices[write++] = i;
        }

        // Keep chronological order
        sort_int_asc(st->keep_indices, keep_total);

        float *head_keys = kv_cache_manager_get_key_cache(manager, layer, h);
        float *head_vals = kv_cache_manager_get_value_cache(manager, layer, h);
        if (!head_keys || !head_vals) return;

        // In-place compaction is safe because keep_indices is sorted and src >= dest always holds.
        for (int dest = 0; dest < keep_total; dest++) {
            int src = st->keep_indices[dest];
            if (src != dest) {
                memcpy(head_keys + (size_t)dest * (size_t)manager->head_size,
                       head_keys + (size_t)src * (size_t)manager->head_size,
                       (size_t)manager->head_size * sizeof(float));
                memcpy(head_vals + (size_t)dest * (size_t)manager->head_size,
                       head_vals + (size_t)src * (size_t)manager->head_size,
                       (size_t)manager->head_size * sizeof(float));
            }
            scores[dest] = scores[src];
        }

        if (keep_total < manager->allocated_capacity) {
            memset(scores + keep_total, 0, (size_t)(manager->allocated_capacity - keep_total) * sizeof(float));
        }
    }

    st->tokens_in_use = keep_total;
}

// ============================================================================
// ClusterKV Implementation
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
    int offload)
{
    if (!manager) return;

    // Set ClusterKV flag and configuration
    manager->use_clusterkv = 1;
    manager->config_clusterkv.sink = sink;
    manager->config_clusterkv.prefill_nlist = prefill_nlist;
    manager->config_clusterkv.niter = niter;
    manager->config_clusterkv.token_budget = token_budget;
    manager->config_clusterkv.window = window;
    manager->config_clusterkv.window_nlist = window_nlist;
    manager->config_clusterkv.offload = offload;

    // Store basic dimensions
    manager->n_layers = n_layers;
    manager->n_heads = n_heads;
    manager->seq_len = seq_len;
    manager->head_size = head_size;

    // Calculate max clusters (prefill + window incremental updates)
    int max_clusters = prefill_nlist + window_nlist;

    // Allocate per-layer ClusterKV metadata
    manager->layers_clusterkv = (ClusterKVLayerCache *)calloc(
        (size_t)n_layers, sizeof(ClusterKVLayerCache));
    if (!manager->layers_clusterkv) {
        fprintf(stderr, "Failed to allocate ClusterKV layer metadata\n");
        exit(EXIT_FAILURE);
    }

    // Initialize each layer
    for (int l = 0; l < n_layers; l++) {
        ClusterKVLayerCache *layer = &manager->layers_clusterkv[l];

        layer->tokens_in_use = 0;
        layer->num_clusters = 0;
        layer->max_clusters = max_clusters;

        // Allocate cluster centroids: [n_heads, max_clusters, head_size]
        size_t centroids_size = (size_t)n_heads * (size_t)max_clusters * (size_t)head_size;
        layer->centroids = (float *)calloc(centroids_size, sizeof(float));

        // Allocate cluster sizes: [n_heads, max_clusters]
        layer->cluster_size = (int *)calloc(
            (size_t)n_heads * (size_t)max_clusters, sizeof(int));
        layer->cluster_size_ps = (int *)calloc(
            (size_t)n_heads * (size_t)max_clusters, sizeof(int));

        // Allocate token indices: [n_heads, seq_len]
        layer->cluster_key_indices = (int *)calloc(
            (size_t)n_heads * (size_t)seq_len, sizeof(int));

        // Allocate neighbor cluster and selection buffers
        layer->neigh_c = (int *)calloc(
            (size_t)n_heads * (size_t)max_clusters, sizeof(int));
        layer->neigh_c_size = (int *)calloc(n_heads, sizeof(int));
        layer->sel_token_indices = (int *)calloc(
            (size_t)n_heads * (size_t)token_budget, sizeof(int));

        // Check allocation
        if (!layer->centroids || !layer->cluster_size || !layer->cluster_size_ps ||
            !layer->cluster_key_indices || !layer->neigh_c || !layer->neigh_c_size ||
            !layer->sel_token_indices) {
            fprintf(stderr, "Failed to allocate ClusterKV buffers for layer %d\n", l);
            exit(EXIT_FAILURE);
        }
    }

    // Allocate shared KV cache
    // Layout: [n_layers][n_heads][allocated_capacity][head_size]
    // Fixed capacity for ClusterKV to avoid excessive memory allocation
    manager->allocated_capacity = 15000;
    manager->head_stride = (size_t)manager->allocated_capacity * (size_t)head_size;
    manager->layer_stride = (size_t)n_heads * manager->head_stride;

    size_t total_floats = (size_t)n_layers * manager->layer_stride;

    manager->key_cache = (float *)calloc(total_floats, sizeof(float));
    manager->value_cache = (float *)calloc(total_floats, sizeof(float));

    if (!manager->key_cache || !manager->value_cache) {
        fprintf(stderr, "Failed to allocate ClusterKV KV cache: %zu floats (%.2f MB)\n",
                total_floats, (double)total_floats * sizeof(float) / (1024.0 * 1024.0));
        exit(EXIT_FAILURE);
    }

    fprintf(stderr,
            "[ClusterKV][DEBUG] KV cache initialized: layers=%d, heads=%d, seq_len=%d, "
            "head_size=%d, total=%.2f MB (sink=%d, prefill_nlist=%d, token_budget=%d, window=%d)\n",
            n_layers, n_heads, seq_len, head_size,
            (double)total_floats * sizeof(float) / (1024.0 * 1024.0),
            sink, prefill_nlist, token_budget, window);

    manager->is_initialized = 1;
}

void kv_cache_manager_free_clusterkv(KVCacheManager *manager)
{
    if (!manager || !manager->use_clusterkv) return;

    // Free per-layer buffers
    if (manager->layers_clusterkv) {
        for (int l = 0; l < manager->n_layers; l++) {
            ClusterKVLayerCache *layer = &manager->layers_clusterkv[l];

            free(layer->centroids);
            layer->centroids = NULL;

            free(layer->cluster_size);
            layer->cluster_size = NULL;

            free(layer->cluster_size_ps);
            layer->cluster_size_ps = NULL;

            free(layer->cluster_key_indices);
            layer->cluster_key_indices = NULL;

            free(layer->neigh_c);
            layer->neigh_c = NULL;

            free(layer->neigh_c_size);
            layer->neigh_c_size = NULL;

            free(layer->sel_token_indices);
            layer->sel_token_indices = NULL;
        }

        free(manager->layers_clusterkv);
        manager->layers_clusterkv = NULL;
    }

    // Free shared KV cache
    free(manager->key_cache);
    manager->key_cache = NULL;

    free(manager->value_cache);
    manager->value_cache = NULL;

    manager->is_initialized = 0;
}

void kv_cache_manager_reset_clusterkv(KVCacheManager *manager)
{
    if (!manager || !manager->use_clusterkv) return;
    if (!manager->layers_clusterkv) return;

    for (int l = 0; l < manager->n_layers; l++) {
        ClusterKVLayerCache *layer = &manager->layers_clusterkv[l];

        layer->tokens_in_use = 0;
        layer->num_clusters = 0;

        // Reset clustering data
        if (layer->centroids) {
            memset(layer->centroids, 0,
                   (size_t)manager->n_heads * (size_t)layer->max_clusters *
                   (size_t)manager->head_size * sizeof(float));
        }

        if (layer->cluster_size) {
            memset(layer->cluster_size, 0,
                   (size_t)manager->n_heads * (size_t)layer->max_clusters * sizeof(int));
        }

        if (layer->cluster_size_ps) {
            memset(layer->cluster_size_ps, 0,
                   (size_t)manager->n_heads * (size_t)layer->max_clusters * sizeof(int));
        }

        if (layer->cluster_key_indices) {
            memset(layer->cluster_key_indices, 0,
                   (size_t)manager->n_heads * (size_t)manager->seq_len * sizeof(int));
        }

        if (layer->neigh_c_size) {
            memset(layer->neigh_c_size, 0, (size_t)manager->n_heads * sizeof(int));
        }
    }

    // Reset shared KV cache
    if (manager->key_cache) {
        memset(manager->key_cache, 0,
               (size_t)manager->n_layers * manager->layer_stride * sizeof(float));
    }

    if (manager->value_cache) {
        memset(manager->value_cache, 0,
               (size_t)manager->n_layers * manager->layer_stride * sizeof(float));
    }
}

ClusterKVLayerCache* kv_cache_manager_get_clusterkv_layer(
    KVCacheManager *manager,
    int layer)
{
    if (!manager || !manager->layers_clusterkv) return NULL;
    if (layer < 0 || layer >= manager->n_layers) return NULL;
    return &manager->layers_clusterkv[layer];
}
