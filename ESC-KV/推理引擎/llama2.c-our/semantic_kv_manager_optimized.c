/* Optimized Semantic KV Manager - Simplified Query-Aware Version
 *
 * Core Strategy:
 * 1. Compute Query-ClusterCenter attention for cluster-level selection (robust)
 * 2. Complete selection of high-attention clusters
 * 3. Fine-grained Query-Token attention for the last partial cluster
 * 4. Clean and efficient - no complex multi-dimensional scoring
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "kv_cache_manager.h"
#include "semantic_kv_manager.h"

#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// Helper Structures
// ============================================================================

typedef struct {
    int cluster_id;
    float attention;
} ClusterRank;

typedef struct {
    int token_idx;
    float attention;
} TokenRank;

// ============================================================================
// Early Layer Simple Selection
// ============================================================================

/**
 * Select most recent tokens from a [start, end) range.
 * Used as a fast, deterministic fallback when clustering/query scores are unavailable.
 */
static int select_recent_tokens_in_range(
    int start_idx,
    int end_idx,
    int budget,
    int *selected_tokens
) {
    if (!selected_tokens || budget <= 0) return 0;
    if (end_idx <= start_idx) return 0;

    int available = end_idx - start_idx;
    if (budget > available) budget = available;

    int begin = end_idx - budget;
    for (int i = 0; i < budget; i++) {
        selected_tokens[i] = begin + i;
    }

    return budget;
}

// ============================================================================
// Query-Cluster Attention Computation
// ============================================================================

static inline const float* query_cache_get_vec(
    const LayerCachePolicy *policy,
    int q_idx,
    int query_dim
) {
    int cap = policy->query_cache_capacity;
    if (cap <= 0) {
        return policy->temp_query_cache + q_idx * query_dim;
    }
    int phys = (policy->query_cache_head + q_idx) % cap;
    return policy->temp_query_cache + phys * query_dim;
}

/**
 * Compute attention between Query tokens and Cluster centers
 * Returns: array of cluster attention scores
 */
static float* compute_cluster_query_attention(
    LayerCachePolicy *policy,
    LayerClusteringState *clustering,
    int kv_dim,
    int n_heads,
    int n_kv_heads,
    int instruction_query_len,
    int recent_query_len,
    float beta,
    float variance_gamma
) {
    if (!policy->temp_query_cache || policy->query_cache_size == 0) {
        return NULL;
    }

    int num_clusters = clustering->num_clusters;
    if (num_clusters <= 0) {
        return NULL;
    }
    int total_query_len = policy->query_cache_size;
    int query_dim = kv_dim * n_heads / n_kv_heads;
    int head_dim = kv_dim / n_kv_heads;

    if (instruction_query_len < 0) instruction_query_len = 0;
    if (instruction_query_len > total_query_len) instruction_query_len = total_query_len;
    if (recent_query_len < 0) recent_query_len = 0;
    if (recent_query_len > total_query_len - instruction_query_len) {
        recent_query_len = total_query_len - instruction_query_len;
    }
    if (instruction_query_len == 0 && recent_query_len == 0) {
        return NULL;
    }

    if (beta < 0.0f) beta = 0.0f;
    if (beta > 1.0f) beta = 1.0f;
    if (variance_gamma < 0.0f) variance_gamma = 0.0f;

    int inst_start = total_query_len - instruction_query_len;
    int inst_end = total_query_len;
    int recent_end = inst_start;
    int recent_start = inst_start - recent_query_len;

    float w_inst = (instruction_query_len > 0) ? beta : 0.0f;
    float w_recent = (recent_query_len > 0) ? (1.0f - beta) : 0.0f;
    float w_sum = w_inst + w_recent;
    if (w_sum > 1e-9f) {
        w_inst /= w_sum;
        w_recent /= w_sum;
    }

    float *cluster_attention = (float*)calloc(num_clusters, sizeof(float));
    if (!cluster_attention) return NULL;

    float scale = 1.0f / sqrtf((float)head_dim);

    float *cluster_variance = NULL;
    if (variance_gamma > 1e-9f) {
        cluster_variance = (float*)calloc(num_clusters, sizeof(float));
        if (!cluster_variance) {
            free(cluster_attention);
            return NULL;
        }
    }

    float var_sum = 0.0f;
    int var_count = 0;

    // For each cluster
    for (int c = 0; c < num_clusters; c++) {
        TokenCluster *cluster = &clustering->clusters[c];
        if (!cluster->cluster_center || cluster->num_tokens == 0) {
            cluster_attention[c] = 0.0f;
            continue;
        }

        float inst_total_attention = 0.0f;
        float recent_total_attention = 0.0f;

        // Instruction queries: last N queries
        for (int q_idx = inst_start; q_idx < inst_end; q_idx++) {
            const float *query_vec = query_cache_get_vec(policy, q_idx, query_dim);

            // Multi-head attention
            float head_sum = 0.0f;
            for (int h = 0; h < n_heads; h++) {
                int kv_head = h / (n_heads / n_kv_heads);

                const float *q_head = query_vec + h * head_dim;
                const float *k_head = cluster->cluster_center + kv_head * head_dim;

                // Q · K / sqrt(d)
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += q_head[d] * k_head[d];
                }
                score *= scale;

                head_sum += expf(score);
            }

            inst_total_attention += head_sum / n_heads;
        }

        // Recent-window queries: the window immediately before instruction
        for (int q_idx = recent_start; q_idx < recent_end; q_idx++) {
            const float *query_vec = query_cache_get_vec(policy, q_idx, query_dim);

            float head_sum = 0.0f;
            for (int h = 0; h < n_heads; h++) {
                int kv_head = h / (n_heads / n_kv_heads);

                const float *q_head = query_vec + h * head_dim;
                const float *k_head = cluster->cluster_center + kv_head * head_dim;

                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += q_head[d] * k_head[d];
                }
                score *= scale;

                head_sum += expf(score);
            }

            recent_total_attention += head_sum / n_heads;
        }

        float imp_inst = (instruction_query_len > 0) ?
            (inst_total_attention / (float)instruction_query_len) : 0.0f;
        float imp_recent = (recent_query_len > 0) ?
            (recent_total_attention / (float)recent_query_len) : 0.0f;

        cluster_attention[c] = w_inst * imp_inst + w_recent * imp_recent;

        if (cluster_variance) {
            float cluster_var = 0.0f;
            for (int i = 0; i < cluster->num_tokens; i++) {
                int t_idx = cluster->token_indices[i];
                const float *key = policy->temp_key_cache + t_idx * kv_dim;

                float dist_sq = 0.0f;
                for (int d = 0; d < kv_dim; d++) {
                    float diff = key[d] - cluster->cluster_center[d];
                    dist_sq += diff * diff;
                }
                cluster_var += dist_sq;
            }

            cluster_var /= (float)cluster->num_tokens;
            cluster_variance[c] = cluster_var;
            var_sum += cluster_var;
            var_count++;
        }
    }

    // Intra-cluster variance penalty
    if (cluster_variance && var_count > 0) {
        float avg_var = var_sum / (float)var_count;
        float denom = avg_var + 1e-9f;

        for (int c = 0; c < num_clusters; c++) {
            TokenCluster *cluster = &clustering->clusters[c];
            if (cluster->num_tokens == 0) continue;

            float ratio = cluster_variance[c] / denom;
            float penalty = 1.0f / (1.0f + variance_gamma * ratio);
            cluster_attention[c] *= penalty;
        }
    }

    // Normalize (sum to 1)
    float total = 0.0f;
    for (int c = 0; c < num_clusters; c++) {
        total += cluster_attention[c];
    }
    if (total > 1e-9f) {
        for (int c = 0; c < num_clusters; c++) {
            cluster_attention[c] /= total;
        }
    }

    free(cluster_variance);
    return cluster_attention;
}

// ============================================================================
// Query-Token Attention Computation (for last cluster)
// ============================================================================

/**
 * Compute attention between Query tokens and individual tokens in a cluster
 * Returns: array of TokenRank structures sorted by attention (descending)
 */
static TokenRank* compute_token_query_attention(
    LayerCachePolicy *policy,
    TokenCluster *cluster,
    int kv_dim,
    int n_heads,
    int n_kv_heads,
    int *out_count
) {
    if (!policy->temp_query_cache || policy->query_cache_size == 0) {
        *out_count = 0;
        return NULL;
    }

    int num_tokens = cluster->num_tokens;
    int query_len = policy->query_cache_size;
    int query_dim = kv_dim * n_heads / n_kv_heads;
    int head_dim = kv_dim / n_kv_heads;

    TokenRank *token_ranks = (TokenRank*)malloc(num_tokens * sizeof(TokenRank));
    if (!token_ranks) {
        *out_count = 0;
        return NULL;
    }

    float scale = 1.0f / sqrtf((float)head_dim);

    // For each token in cluster
    for (int i = 0; i < num_tokens; i++) {
        int t_idx = cluster->token_indices[i];
        const float *token_key = policy->temp_key_cache + t_idx * kv_dim;

        float total_attention = 0.0f;

        // For each Query vector
        for (int q_idx = 0; q_idx < query_len; q_idx++) {
            const float *query_vec = query_cache_get_vec(policy, q_idx, query_dim);

            // Multi-head attention
            float head_sum = 0.0f;
            for (int h = 0; h < n_heads; h++) {
                int kv_head = h / (n_heads / n_kv_heads);

                const float *q_head = query_vec + h * head_dim;
                const float *k_head = token_key + kv_head * head_dim;

                // Q · K / sqrt(d)
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += q_head[d] * k_head[d];
                }
                score *= scale;

                head_sum += expf(score);
            }

            total_attention += head_sum / n_heads;
        }

        token_ranks[i].token_idx = t_idx;
        token_ranks[i].attention = total_attention / query_len;
    }

    // Sort by attention (descending)
    for (int i = 0; i < num_tokens - 1; i++) {
        for (int j = i + 1; j < num_tokens; j++) {
            if (token_ranks[j].attention > token_ranks[i].attention) {
                TokenRank temp = token_ranks[i];
                token_ranks[i] = token_ranks[j];
                token_ranks[j] = temp;
            }
        }
    }

    *out_count = num_tokens;
    return token_ranks;
}

// ============================================================================
// Main Token Selection Function
// ============================================================================

/**
 * Simplified cluster-aware token selection:
 * 1. Compute Query-ClusterCenter attention
 * 2. Sort clusters by attention
 * 3. Complete selection of high-attention clusters
 * 4. Fine-grained Query-Token selection for last partial cluster
 */
int semantic_kv_refined_cluster_selection_optimized(
    KVCacheManager *manager,
    int layer,
    SemanticKVConfig *config,
    int budget,
    int *selected_tokens
) {
    LayerCachePolicy *policy = &manager->policies[layer];
    LayerClusteringState *clustering = policy->clustering;

    if (!clustering || !policy->temp_key_cache) {
        fprintf(stderr, "[ERROR] No clustering data for layer %d\n", layer);
        return 0;
    }

    int prompt_len = policy->tokens_in_use;
    int kv_dim = manager->kv_dim;
    int n_heads = manager->n_heads;
    int n_kv_heads = manager->n_kv_heads;

    // IMPORTANT:
    // - Prefill clustering excludes sink tokens (first 16) and query tokens (last N)
    // - The caller (runq.c) already reserves sink + query tokens unconditionally
    // Therefore this function must ONLY select tokens from the clustered middle range
    // and MUST NOT write beyond `budget` entries in `selected_tokens`.

    // Derive clustered range [cluster_start, cluster_end)
    int num_sink = clustering->num_sink_tokens > 0 ? clustering->num_sink_tokens : 16;
    if (num_sink > prompt_len) num_sink = prompt_len;

    int query_len = manager->instruction_token_length;
    if (query_len <= 0) query_len = 64;  // Fallback default (must match clustering exclusion)
    if (query_len > prompt_len - num_sink) query_len = prompt_len - num_sink;

    int cluster_start = num_sink;
    int cluster_end = prompt_len - query_len;
    if (cluster_end < cluster_start) cluster_end = cluster_start;

    int cluster_len = cluster_end - cluster_start;
    if (budget > cluster_len) budget = cluster_len;
    if (budget <= 0) return 0;

    // ===== Fast path for early layers =====
    if (layer <= 1) {
        return select_recent_tokens_in_range(cluster_start, cluster_end, budget, selected_tokens);
    }

    int keep_count = 0;
    int remaining_budget = budget;

    // ===== Step 2: Compute Cluster-Query Attention =====
    int total_q = policy->query_cache_size;
    int instruction_q_len = manager->instruction_token_length;
    if (instruction_q_len <= 0) instruction_q_len = 64;
    if (instruction_q_len > total_q) instruction_q_len = total_q;

    int recent_q_len = (config && config->window_size > 0) ? config->window_size : 64;
    if (recent_q_len > total_q - instruction_q_len) recent_q_len = total_q - instruction_q_len;
    if (recent_q_len < 0) recent_q_len = 0;

    float beta = config ? config->cluster_importance_beta : 0.7f;
    float variance_gamma = config ? config->cluster_variance_gamma : 0.5f;

    float *cluster_attention = compute_cluster_query_attention(
        policy, clustering, kv_dim, n_heads, n_kv_heads,
        instruction_q_len, recent_q_len, beta, variance_gamma
    );

    if (!cluster_attention) {
        // Fallback: select recent tokens
        return select_recent_tokens_in_range(cluster_start, cluster_end, budget, selected_tokens);
    }

    // ===== Step 3: Sort Clusters by Attention =====
    int num_clusters = clustering->num_clusters;
    ClusterRank *cluster_ranks = (ClusterRank*)malloc(num_clusters * sizeof(ClusterRank));

    if (!cluster_ranks) {
        // Memory allocation failed, fallback to recent tokens
        free(cluster_attention);
        return select_recent_tokens_in_range(cluster_start, cluster_end, budget, selected_tokens);
    }

    for (int c = 0; c < num_clusters; c++) {
        cluster_ranks[c].cluster_id = c;
        cluster_ranks[c].attention = cluster_attention[c];
    }

    // Sort descending
    for (int i = 0; i < num_clusters - 1; i++) {
        for (int j = i + 1; j < num_clusters; j++) {
            if (cluster_ranks[j].attention > cluster_ranks[i].attention) {
                ClusterRank temp = cluster_ranks[i];
                cluster_ranks[i] = cluster_ranks[j];
                cluster_ranks[j] = temp;
            }
        }
    }

    // ===== Step 4: Select Tokens from Clusters =====
    for (int rank = 0; rank < num_clusters; rank++) {
        int c = cluster_ranks[rank].cluster_id;
        TokenCluster *cluster = &clustering->clusters[c];

        if (cluster->num_tokens == 0) continue;

        // Check if we can select entire cluster
        if (cluster->num_tokens <= remaining_budget) {
            // Complete selection of this cluster
            for (int i = 0; i < cluster->num_tokens; i++) {
                int t_idx = cluster->token_indices[i];
                if (keep_count < budget) {
                    selected_tokens[keep_count++] = t_idx;
                    remaining_budget--;
                } else {
                    break;
                }
            }
        } else {
            // ===== Last cluster: Fine-grained Query-Token selection =====
            int token_count;
            TokenRank *token_ranks = compute_token_query_attention(
                policy, cluster, kv_dim, n_heads, n_kv_heads, &token_count
            );

            if (token_ranks) {
                // Select top remaining_budget tokens by attention
                for (int i = 0; i < token_count && remaining_budget > 0; i++) {
                    int t_idx = token_ranks[i].token_idx;
                    if (keep_count < budget) {
                        selected_tokens[keep_count++] = t_idx;
                        remaining_budget--;
                    } else {
                        break;
                    }
                }

                free(token_ranks);
            }

            break;  // Budget exhausted
        }

        if (remaining_budget <= 0) break;
    }

    // ===== Step 5: Sort Selected Tokens by Index =====
    for (int i = 0; i < keep_count - 1; i++) {
        for (int j = i + 1; j < keep_count; j++) {
            if (selected_tokens[j] < selected_tokens[i]) {
                int temp = selected_tokens[i];
                selected_tokens[i] = selected_tokens[j];
                selected_tokens[j] = temp;
            }
        }
    }

    // Cleanup
    free(cluster_attention);
    free(cluster_ranks);

    return keep_count;
}
