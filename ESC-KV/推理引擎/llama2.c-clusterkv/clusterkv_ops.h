#ifndef CLUSTERKV_OPS_H
#define CLUSTERKV_OPS_H

#include "kv_cache_manager.h"

/**
 * ClusterKV operations: K-means clustering and token selection
 *
 * Based on ClusterKV paper implementation:
 * - K-means clustering with cosine similarity
 * - Token selection based on query-cluster similarity
 * - Incremental cluster updates during decode
 */

// ============================================================================
// K-means clustering functions
// ============================================================================

/**
 * Build K-means clusters for a layer
 *
 * @param manager KV cache manager
 * @param layer_idx Layer index
 * @param keys Input keys [seq_len, n_kv_heads, head_size]
 * @param seq_len Number of tokens to cluster
 * @param key_offset Offset for cluster indices (used for incremental clustering)
 * @param nlist Number of clusters to create
 * @param niter Number of K-means iterations
 */
void clusterkv_build_clusters(
    KVCacheManager *manager,
    int layer_idx,
    const float *keys,
    int seq_len,
    int key_offset,
    int nlist,
    int niter
);

/**
 * Assign labels to keys based on centroids
 *
 * @param keys Input keys [seq_len, n_kv_heads, head_size]
 * @param seq_len Number of tokens
 * @param n_kv_heads Number of KV heads
 * @param head_size Dimension per head
 * @param centroids Cluster centers [n_kv_heads, nlist, head_size]
 * @param nlist Number of clusters
 * @param labels Output labels [n_kv_heads, seq_len]
 * @param cluster_size Output cluster sizes [n_kv_heads, nlist]
 */
void clusterkv_assign_labels_and_count(
    const float *keys,
    int seq_len,
    int n_kv_heads,
    int head_size,
    const float *centroids,
    int nlist,
    int *labels,
    int *cluster_size
);

/**
 * Update K-means centroids based on current labels
 *
 * @param keys Input keys [seq_len, n_kv_heads, head_size]
 * @param seq_len Number of tokens
 * @param n_kv_heads Number of KV heads
 * @param head_size Dimension per head
 * @param labels Cluster labels [n_kv_heads, seq_len]
 * @param nlist Number of clusters
 * @param centroids Output centroids [n_kv_heads, nlist, head_size]
 */
void clusterkv_update_centroids(
    const float *keys,
    int seq_len,
    int n_kv_heads,
    int head_size,
    const int *labels,
    int nlist,
    float *centroids
);

// ============================================================================
// Token selection functions
// ============================================================================

/**
 * Update selected token indices based on current query
 *
 * @param manager KV cache manager
 * @param layer_idx Layer index
 * @param query Current query [n_heads, head_size]
 */
void clusterkv_update_sel_indices(
    KVCacheManager *manager,
    int layer_idx,
    const float *query
);

// ============================================================================
// Helper functions (vector operations)
// ============================================================================

/**
 * Calculate L2 norm of a vector
 */
float vec_norm(const float *v, int dim);

/**
 * Normalize a vector in-place
 */
void vec_normalize(float *v, int dim);

/**
 * Calculate cosine similarity (assuming both vectors are normalized)
 */
float vec_cosine_sim(const float *v1, const float *v2, int dim);

/**
 * Calculate dot product
 */
float vec_dot(const float *v1, const float *v2, int dim);

#endif // CLUSTERKV_OPS_H
