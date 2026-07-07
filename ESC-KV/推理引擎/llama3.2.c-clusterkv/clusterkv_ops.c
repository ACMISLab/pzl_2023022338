#include "clusterkv_ops.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// ============================================================================
// Vector operations
// ============================================================================

float vec_norm(const float *v, int dim) {
    float norm = 0.0f;
    for (int i = 0; i < dim; i++) {
        norm += v[i] * v[i];
    }
    return sqrtf(norm);
}

void vec_normalize(float *v, int dim) {
    float norm = vec_norm(v, dim);
    if (norm < 1e-8f) {
        // Zero vector, skip normalization
        return;
    }
    for (int i = 0; i < dim; i++) {
        v[i] /= norm;
    }
}

float vec_cosine_sim(const float *v1, const float *v2, int dim) {
    float sim = 0.0f;
    for (int i = 0; i < dim; i++) {
        sim += v1[i] * v2[i];
    }
    return sim;
}

float vec_dot(const float *v1, const float *v2, int dim) {
    float dot = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot += v1[i] * v2[i];
    }
    return dot;
}

// ============================================================================
// K-means clustering implementation
// ============================================================================

// Helper: Normalize all centroids in-place
void normalize_all_centroids(
    float *centroids,
    int n_kv_heads,
    int head_size,
    int nlist)
{
    for (int h = 0; h < n_kv_heads; h++) {
        for (int c = 0; c < nlist; c++) {
            float *cent = centroids + (h * nlist + c) * head_size;
            vec_normalize(cent, head_size);
        }
    }
}

// Optimized version: assumes keys are already normalized
void clusterkv_assign_labels_and_count(
    const float *keys_norm,      // IMPORTANT: must be normalized!
    int seq_len,
    int n_kv_heads,
    int head_size,
    const float *centroids,
    int nlist,
    int *labels,
    int *cluster_size)
{
    // Allocate temporary buffer for normalized centroids only
    float *centroids_norm = (float *)malloc(nlist * n_kv_heads * head_size * sizeof(float));

    if (!centroids_norm) {
        fprintf(stderr, "Failed to allocate memory for centroid normalization\n");
        return;
    }

    // Copy and normalize centroids
    memcpy(centroids_norm, centroids, nlist * n_kv_heads * head_size * sizeof(float));
    normalize_all_centroids(centroids_norm, n_kv_heads, head_size, nlist);

    // Reset cluster sizes
    memset(cluster_size, 0, n_kv_heads * nlist * sizeof(int));

    // Assign labels based on maximum cosine similarity
    // keys_norm is already normalized, so we can use it directly
    for (int h = 0; h < n_kv_heads; h++) {
        for (int i = 0; i < seq_len; i++) {
            const float *key = keys_norm + (i * n_kv_heads + h) * head_size;
            int best_cluster = 0;
            float best_sim = -2.0f;

            for (int c = 0; c < nlist; c++) {
                const float *cent = centroids_norm + (h * nlist + c) * head_size;
                float sim = vec_cosine_sim(key, cent, head_size);
                if (sim > best_sim) {
                    best_sim = sim;
                    best_cluster = c;
                }
            }

            labels[h * seq_len + i] = best_cluster;
            cluster_size[h * nlist + best_cluster]++;
        }
    }

    free(centroids_norm);
}

void clusterkv_update_centroids(
    const float *keys,
    int seq_len,
    int n_kv_heads,
    int head_size,
    const int *labels,
    int nlist,
    float *centroids)
{
    // Reset centroids to zero
    memset(centroids, 0, n_kv_heads * nlist * head_size * sizeof(float));

    // Accumulate keys into centroids
    int *cluster_count = (int *)calloc(n_kv_heads * nlist, sizeof(int));
    if (!cluster_count) {
        fprintf(stderr, "Failed to allocate cluster_count\n");
        return;
    }

    for (int h = 0; h < n_kv_heads; h++) {
        for (int i = 0; i < seq_len; i++) {
            int cluster = labels[h * seq_len + i];
            const float *key = keys + (i * n_kv_heads + h) * head_size;
            float *cent = centroids + (h * nlist + cluster) * head_size;

            for (int d = 0; d < head_size; d++) {
                cent[d] += key[d];
            }
            cluster_count[h * nlist + cluster]++;
        }
    }

    // Average to get final centroids
    for (int h = 0; h < n_kv_heads; h++) {
        for (int c = 0; c < nlist; c++) {
            int count = cluster_count[h * nlist + c];
            if (count > 0) {
                float *cent = centroids + (h * nlist + c) * head_size;
                for (int d = 0; d < head_size; d++) {
                    cent[d] /= count;
                }
            }
        }
    }

    free(cluster_count);
}

// Comparison function for sorting indices
static int compare_labels(const void *a, const void *b, void *arg) {
    const int *labels = (const int *)arg;
    int idx_a = *(const int *)a;
    int idx_b = *(const int *)b;

    int label_a = labels[idx_a];
    int label_b = labels[idx_b];

    if (label_a != label_b) {
        return label_a - label_b;
    }
    return idx_a - idx_b;  // Stable sort
}

void clusterkv_build_clusters(
    KVCacheManager *manager,
    int layer_idx,
    const float *keys,
    int seq_len,
    int key_offset,
    int nlist,
    int niter)
{
    if (!manager || !manager->use_clusterkv) return;
    if (layer_idx < 0 || layer_idx >= manager->n_layers) return;
    if (seq_len <= 0 || nlist <= 0) return;

    ClusterKVLayerCache *layer = &manager->layers_clusterkv[layer_idx];
    int n_kv_heads = manager->n_heads;  // Simplified: assuming n_kv_heads == n_heads
    int head_size = manager->head_size;
    int old_clusters = layer->num_clusters;

    if (old_clusters >= layer->max_clusters) return;
    if (nlist > layer->max_clusters - old_clusters) {
        nlist = layer->max_clusters - old_clusters;
    }
    if (nlist > seq_len) {
        nlist = seq_len;
    }
    if (nlist <= 0) return;

    int old_token_count = 0;
    if (old_clusters > 0) {
        old_token_count = layer->cluster_size_ps[old_clusters - 1];
        if (old_token_count >= manager->seq_len) return;
        if (seq_len > manager->seq_len - old_token_count) {
            seq_len = manager->seq_len - old_token_count;
        }
        if (nlist > seq_len) {
            nlist = seq_len;
        }
        if (seq_len <= 0 || nlist <= 0) return;
    }

    // Allocate temporary buffers
    float *centroids = (float *)malloc(n_kv_heads * nlist * head_size * sizeof(float));
    int *labels = (int *)malloc(n_kv_heads * seq_len * sizeof(int));
    int *cluster_size = (int *)malloc(n_kv_heads * nlist * sizeof(int));
    float *keys_norm = (float *)malloc(seq_len * n_kv_heads * head_size * sizeof(float));

    if (!centroids || !labels || !cluster_size || !keys_norm) {
        fprintf(stderr, "Failed to allocate clustering buffers\n");
        free(centroids);
        free(labels);
        free(cluster_size);
        free(keys_norm);
        return;
    }

    // OPTIMIZATION: Normalize keys ONCE before K-means loop
    // This avoids re-normalizing keys in every iteration (5x speedup)
    memcpy(keys_norm, keys, seq_len * n_kv_heads * head_size * sizeof(float));
    for (int h = 0; h < n_kv_heads; h++) {
        for (int i = 0; i < seq_len; i++) {
            float *key = keys_norm + (i * n_kv_heads + h) * head_size;
            vec_normalize(key, head_size);
        }
    }

    // Step 1: Random initialization of centroids
    // For simplicity, use first nlist keys as initial centroids
    for (int h = 0; h < n_kv_heads; h++) {
        for (int c = 0; c < nlist && c < seq_len; c++) {
            const float *src = keys + (c * n_kv_heads + h) * head_size;
            float *dst = centroids + (h * nlist + c) * head_size;
            memcpy(dst, src, head_size * sizeof(float));
        }
    }

    // Step 2: K-means iterations
    // Now using pre-normalized keys_norm, only centroids are normalized each iteration
    for (int iter = 0; iter < niter; iter++) {
        // Assign labels (using normalized keys)
        clusterkv_assign_labels_and_count(
            keys_norm, seq_len, n_kv_heads, head_size,
            centroids, nlist,
            labels, cluster_size);

        // Update centroids (using original keys for accurate centroid calculation)
        clusterkv_update_centroids(
            keys, seq_len, n_kv_heads, head_size,
            labels, nlist, centroids);
    }

    // Step 3: Final label assignment
    clusterkv_assign_labels_and_count(
        keys_norm, seq_len, n_kv_heads, head_size,
        centroids, nlist,
        labels, cluster_size);

    // Step 4: Calculate prefix sum
    int *cluster_size_ps = (int *)malloc(n_kv_heads * nlist * sizeof(int));
    if (!cluster_size_ps) {
        fprintf(stderr, "Failed to allocate cluster_size_ps\n");
        free(centroids);
        free(labels);
        free(cluster_size);
        free(keys_norm);
        return;
    }

    for (int h = 0; h < n_kv_heads; h++) {
        int sum = 0;
        for (int c = 0; c < nlist; c++) {
            sum += cluster_size[h * nlist + c];
            cluster_size_ps[h * nlist + c] = sum;
        }
    }

    // Step 5: Sort token indices by cluster label
    int *token_indices = (int *)malloc(seq_len * sizeof(int));
    if (!token_indices) {
        fprintf(stderr, "Failed to allocate token_indices\n");
        free(centroids);
        free(labels);
        free(cluster_size);
        free(cluster_size_ps);
        free(keys_norm);
        return;
    }

    for (int h = 0; h < n_kv_heads; h++) {
        // Initialize indices
        for (int i = 0; i < seq_len; i++) {
            token_indices[i] = i;
        }

        // Simple bubble sort by label (stable)
        for (int i = 0; i < seq_len - 1; i++) {
            for (int j = i + 1; j < seq_len; j++) {
                int li = labels[h * seq_len + token_indices[i]];
                int lj = labels[h * seq_len + token_indices[j]];
                if (lj < li || (lj == li && token_indices[j] < token_indices[i])) {
                    int tmp = token_indices[i];
                    token_indices[i] = token_indices[j];
                    token_indices[j] = tmp;
                }
            }
        }

        int dst_base = (old_clusters > 0) ?
            layer->cluster_size_ps[h * layer->max_clusters + old_clusters - 1] : 0;

        // Apply key_offset and save to layer
        for (int i = 0; i < seq_len; i++) {
            layer->cluster_key_indices[h * manager->seq_len + dst_base + i] =
                token_indices[i] + key_offset;
        }
    }

    // Step 6: Update layer metadata
    // First time clustering: allocate new
    if (layer->num_clusters == 0) {
        for (int h = 0; h < n_kv_heads; h++) {
            memcpy(layer->centroids + (h * layer->max_clusters) * head_size,
                   centroids + (h * nlist) * head_size,
                   nlist * head_size * sizeof(float));
            memcpy(layer->cluster_size + h * layer->max_clusters,
                   cluster_size + h * nlist,
                   nlist * sizeof(int));
            memcpy(layer->cluster_size_ps + h * layer->max_clusters,
                   cluster_size_ps + h * nlist,
                   nlist * sizeof(int));
        }
        layer->num_clusters = nlist;
    } else {
        // Incremental clustering: append new clusters
        int new_total = old_clusters + nlist;

        for (int h = 0; h < n_kv_heads; h++) {
            memcpy(layer->centroids + (h * layer->max_clusters + old_clusters) * head_size,
                   centroids + (h * nlist) * head_size,
                   nlist * head_size * sizeof(float));
            memcpy(layer->cluster_size + h * layer->max_clusters + old_clusters,
                   cluster_size + h * nlist,
                   nlist * sizeof(int));

            int prev_total = (old_clusters > 0) ?
                layer->cluster_size_ps[h * layer->max_clusters + old_clusters - 1] : 0;
            for (int c = 0; c < nlist; c++) {
                layer->cluster_size_ps[h * layer->max_clusters + old_clusters + c] =
                    prev_total + cluster_size_ps[h * nlist + c];
            }
        }

        layer->num_clusters = new_total;
    }

    free(centroids);
    free(labels);
    free(cluster_size);
    free(cluster_size_ps);
    free(token_indices);
    free(keys_norm);  // Free pre-normalized keys buffer
}

// ============================================================================
// Token selection implementation
// ============================================================================

void clusterkv_update_sel_indices(
    KVCacheManager *manager,
    int layer_idx,
    const float *query)
{
    if (!manager || !manager->use_clusterkv) return;
    if (layer_idx < 0 || layer_idx >= manager->n_layers) return;

    ClusterKVLayerCache *layer = &manager->layers_clusterkv[layer_idx];
    int n_heads = manager->n_heads;
    int head_size = manager->head_size;
    int num_clusters = layer->num_clusters;
    int token_budget = manager->config_clusterkv.token_budget;

    if (num_clusters == 0 || token_budget <= 0) {
        for (int h = 0; h < n_heads; h++) {
            layer->neigh_c_size[h] = 0;
        }
        return;
    }

    // For each head, compute similarity to all cluster centroids
    for (int h = 0; h < n_heads; h++) {
        const float *q = query + h * head_size;

        // Normalize query
        float *q_norm = (float *)malloc(head_size * sizeof(float));
        if (!q_norm) {
            layer->neigh_c_size[h] = 0;
            continue;
        }
        memcpy(q_norm, q, head_size * sizeof(float));
        vec_normalize(q_norm, head_size);

        float *sims = (float *)malloc(num_clusters * sizeof(float));
        float *cent_norm = (float *)malloc(head_size * sizeof(float));
        int *cluster_order = (int *)malloc(num_clusters * sizeof(int));
        if (!sims || !cent_norm || !cluster_order) {
            free(sims);
            free(cent_norm);
            free(cluster_order);
            free(q_norm);
            layer->neigh_c_size[h] = 0;
            continue;
        }

        for (int c = 0; c < num_clusters; c++) {
            const float *cent = layer->centroids + (h * layer->max_clusters + c) * head_size;
            memcpy(cent_norm, cent, head_size * sizeof(float));
            vec_normalize(cent_norm, head_size);
            sims[c] = vec_cosine_sim(q_norm, cent_norm, head_size);
            cluster_order[c] = c;
        }

        for (int i = 0; i < num_clusters - 1; i++) {
            int best = i;
            for (int j = i + 1; j < num_clusters; j++) {
                int cand = cluster_order[j];
                int curr = cluster_order[best];
                if (sims[cand] > sims[curr] ||
                    (sims[cand] == sims[curr] && cand < curr)) {
                    best = j;
                }
            }
            if (best != i) {
                int tmp = cluster_order[i];
                cluster_order[i] = cluster_order[best];
                cluster_order[best] = tmp;
            }
        }

        int write = 0;
        for (int rank = 0; rank < num_clusters && write < token_budget; rank++) {
            int c = cluster_order[rank];
            layer->neigh_c[h * layer->max_clusters + rank] = c;
            int start = (c == 0) ? 0 : layer->cluster_size_ps[h * layer->max_clusters + c - 1];
            int end = layer->cluster_size_ps[h * layer->max_clusters + c];
            if (start < 0) start = 0;
            if (end > manager->seq_len) end = manager->seq_len;
            if (end < start) continue;

            for (int i = start; i < end && write < token_budget; i++) {
                int token_idx = layer->cluster_key_indices[h * manager->seq_len + i];
                layer->sel_token_indices[h * token_budget + write++] = token_idx;
            }
        }

        layer->neigh_c_size[h] = write;

        free(sims);
        free(cent_norm);
        free(cluster_order);
        free(q_norm);
    }
}
