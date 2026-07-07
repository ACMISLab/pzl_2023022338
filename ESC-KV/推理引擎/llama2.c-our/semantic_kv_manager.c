#include "semantic_kv_manager.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

// ============================================================================
// Configuration Initialization
// ============================================================================

void semantic_kv_config_init(SemanticKVConfig *config) {
    if (!config) return;

    // Multi-dimensional scoring weights (Query-Aware - NEW)
    config->weight_attention = 0.25f;        // Attention: still important but reduced
    config->weight_diversity = 0.20f;        // Diversity: prevents over-concentration
    config->weight_position = 0.10f;         // Position: minimal weight
    config->weight_query_relevance = 0.45f;  // Query relevance: PRIMARY for QA tasks

    // Query-aware parameters (NEW)
    // CRITICAL FIX: Increase query_length to capture full question context
    // For QA tasks, the question + surrounding context is critical
    // Increase from 50 to 128 to ensure complete question is preserved
    config->query_length = 128;              // Extended: last 128 tokens as query context
    config->enable_query_aware = 1;          // Enable by default

    // Enhanced strategy parameters (NEW)
    config->enable_enhanced_strategy = 1;    // Enable by default
    config->zscore_threshold = 1.5f;         // LOWERED from 2.0 to 1.5: less aggressive filtering
    config->context_window_size = 5;         // INCREASED from 2 to 5: preserve more context
    config->protected_budget_ratio = 0.6f;   // INCREASED from 0.4 to 0.6: protect more tokens

    // Clustering parameters (inherited from existing config)
    config->enable_semantic_pyramid = 1;
    config->cluster_alpha = 0.15f;
    config->max_kmeans_iterations = 30;
    config->kmeans_tolerance = 1e-4f;
    config->min_cluster_size = 4;

    // Budget parameters
    config->semantic_base_budget = 256;      // Restored to 256
    config->min_layer_budget_ratio = 0.1f;

    // Window parameters
    config->window_size = 64;

    // Robust cluster selection defaults
    config->cluster_importance_beta = 0.7f;
    config->cluster_variance_gamma = 0.5f;
}

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Compute Shannon entropy of a probability distribution
 * H = -Σ p_i * log2(p_i)
 */
float semantic_kv_compute_shannon_entropy(float *probs, int length) {
    if (!probs || length <= 0) return 0.0f;

    float entropy = 0.0f;
    for (int i = 0; i < length; i++) {
        if (probs[i] > 1e-9f) {  // Avoid log(0)
            entropy -= probs[i] * log2f(probs[i]);
        }
    }
    return entropy;
}

/**
 * Sort token scores by final_score (descending order)
 * Uses simple bubble sort (can be optimized with qsort if needed)
 */
void semantic_kv_sort_token_scores(TokenScore *scores, int num_tokens) {
    if (!scores || num_tokens <= 1) return;

    for (int i = 0; i < num_tokens - 1; i++) {
        for (int j = i + 1; j < num_tokens; j++) {
            if (scores[j].final_score > scores[i].final_score) {
                // Swap
                TokenScore temp = scores[i];
                scores[i] = scores[j];
                scores[j] = temp;
            }
        }
    }
}

// ============================================================================
// Dimension 1: Attention Score
// ============================================================================

/**
 * Compute attention-based importance for a token
 *
 * This uses the aggregated_attention_scores accumulated during prefill:
 * - Each token's score = sum of attention weights it received from all queries
 * - Higher score = token was attended more frequently/strongly
 *
 * @return Normalized attention score [0, 1]
 */
float semantic_kv_compute_attention_score(
    KVCacheManager *manager,
    int layer,
    int token_idx,
    int num_tokens
) {
    if (!manager || layer < 0 || layer >= manager->n_layers) {
        return 0.0f;
    }

    LayerCachePolicy *policy = &manager->policies[layer];

    // Check if aggregated attention scores are available
    if (!policy->aggregated_attention_scores) {
        fprintf(stderr, "[WARNING] Layer %d: aggregated_attention_scores not available\n", layer);
        return 0.0f;
    }

    if (token_idx < 0 || token_idx >= num_tokens) {
        return 0.0f;
    }

    // Get raw attention score for this token
    float raw_score = policy->aggregated_attention_scores[token_idx];

    // Normalize by finding max score in this layer
    float max_score = 0.0f;
    for (int i = 0; i < num_tokens; i++) {
        if (policy->aggregated_attention_scores[i] > max_score) {
            max_score = policy->aggregated_attention_scores[i];
        }
    }

    // Avoid division by zero
    if (max_score < 1e-9f) {
        return 0.0f;
    }

    return raw_score / max_score;  // Normalized to [0, 1]
}

// ============================================================================
// Dimension 2: Diversity Score
// ============================================================================

/**
 * Compute diversity score for a token within its cluster
 *
 * Intuition:
 * - Token close to cluster center: low diversity (redundant, can be represented by others)
 * - Token far from cluster center: high diversity (unique, should be kept)
 *
 * Formula: diversity = 1 - (distance_to_center / avg_distance_in_cluster)
 *
 * @return Diversity score [0, 1]
 */
float semantic_kv_compute_diversity_score(
    KVCacheManager *manager,
    int layer,
    int token_idx,
    int kv_dim
) {
    if (!manager || layer < 0 || layer >= manager->n_layers) {
        return 0.5f;  // Default: medium diversity
    }

    LayerCachePolicy *policy = &manager->policies[layer];

    // Check if clustering is available
    if (!policy->clustering || !policy->temp_key_cache) {
        return 0.5f;  // Default if no clustering
    }

    LayerClusteringState *clustering = policy->clustering;

    // Find which cluster this token belongs to
    int cluster_id = -1;
    for (int c = 0; c < clustering->num_clusters; c++) {
        TokenCluster *cluster = &clustering->clusters[c];
        for (int i = 0; i < cluster->num_tokens; i++) {
            if (cluster->token_indices[i] == token_idx) {
                cluster_id = c;
                break;
            }
        }
        if (cluster_id >= 0) break;
    }

    if (cluster_id < 0) {
        return 0.5f;  // Token not in any cluster (shouldn't happen)
    }

    TokenCluster *cluster = &clustering->clusters[cluster_id];
    float *cluster_center = cluster->cluster_center;
    float *token_key = policy->temp_key_cache + token_idx * kv_dim;

    // Compute distance from token to cluster center (Euclidean)
    float dist_to_center = 0.0f;
    for (int d = 0; d < kv_dim; d++) {
        float diff = token_key[d] - cluster_center[d];
        dist_to_center += diff * diff;
    }
    dist_to_center = sqrtf(dist_to_center);

    // Compute average distance of all tokens in cluster to center
    float avg_dist = 0.0f;
    for (int i = 0; i < cluster->num_tokens; i++) {
        int t_idx = cluster->token_indices[i];
        float *t_key = policy->temp_key_cache + t_idx * kv_dim;

        float dist = 0.0f;
        for (int d = 0; d < kv_dim; d++) {
            float diff = t_key[d] - cluster_center[d];
            dist += diff * diff;
        }
        avg_dist += sqrtf(dist);
    }
    avg_dist /= (float)cluster->num_tokens;

    // Avoid division by zero
    if (avg_dist < 1e-9f) {
        return 0.5f;
    }

    // Diversity score: farther from center = higher diversity
    // If token is at center: diversity = 0
    // If token is 2x avg distance: diversity = 1
    float diversity = dist_to_center / avg_dist;

    // Clamp to [0, 1]
    if (diversity > 1.0f) diversity = 1.0f;
    if (diversity < 0.0f) diversity = 0.0f;

    return diversity;
}

// ============================================================================
// Dimension 3: Position Score
// ============================================================================

/**
 * Compute position-based importance score
 *
 * Recent tokens are generally more important for generation
 * Uses exponential decay: score = exp(-beta * (current_pos - token_pos))
 *
 * @param beta Decay rate (default: 0.01 for slow decay)
 * @return Position score [0, 1]
 */
float semantic_kv_compute_position_score(
    int token_idx,
    int current_pos,
    float beta
) {
    if (current_pos <= 0) {
        return 1.0f;  // All tokens equally recent
    }

    // Exponential decay
    int distance = current_pos - token_idx;
    float score = expf(-beta * (float)distance);

    return score;  // Already in [0, 1]
}

// ============================================================================
// Multi-dimensional Token Scoring
// ============================================================================

/**
 * Compute multi-dimensional score for all tokens in a layer
 *
 * Combines three dimensions:
 * 1. Attention weight (how much this token was attended)
 * 2. Diversity (how unique this token is within its cluster)
 * 3. Position (how recent this token is)
 *
 * Final score = w1*attention + w2*diversity + w3*position
 */
int semantic_kv_compute_token_scores(
    KVCacheManager *manager,
    int layer,
    SemanticKVConfig *config,
    TokenScore *token_scores,  // Pre-allocated
    int num_tokens
) {
    if (!manager || !config || !token_scores || num_tokens <= 0) {
        return -1;
    }

    LayerCachePolicy *policy = &manager->policies[layer];
    int kv_dim = manager->kv_dim;

    // Position decay parameter (can be tuned)
    float beta = 0.01f;  // Slow decay: even distant tokens get non-zero scores

    for (int t = 0; t < num_tokens; t++) {
        token_scores[t].token_idx = t;

        // Dimension 1: Attention score
        token_scores[t].attention_score = semantic_kv_compute_attention_score(
            manager, layer, t, num_tokens
        );

        // Dimension 2: Diversity score
        token_scores[t].diversity_score = semantic_kv_compute_diversity_score(
            manager, layer, t, kv_dim
        );

        // Dimension 3: Position score
        token_scores[t].position_score = semantic_kv_compute_position_score(
            t, num_tokens, beta
        );

        // Combined score (weighted sum)
        token_scores[t].final_score =
            config->weight_attention * token_scores[t].attention_score +
            config->weight_diversity * token_scores[t].diversity_score +
            config->weight_position * token_scores[t].position_score;
    }

    return 0;  // Success
}

// ============================================================================
// Refined Cluster-based Token Selection
// ============================================================================

/**
 * Refined cluster selection with fine-grained token ranking
 *
 * Algorithm:
 * 1. Sort clusters by importance (same as before)
 * 2. For each cluster:
 *    - If entire cluster fits budget: keep all tokens
 *    - If cluster exceeds budget: rank tokens by multi-dimensional score,
 *      keep top-k tokens (not just tokens closest to center!)
 *
 * This is the KEY INNOVATION: intra-cluster selection based on multi-dimensional scoring
 */
int semantic_kv_refined_cluster_selection(
    KVCacheManager *manager,
    int layer,
    SemanticKVConfig *config,
    int budget,
    int *selected_tokens  // Output: pre-allocated array of size budget
) {
    if (!manager || !config || !selected_tokens || budget <= 0) {
        return -1;
    }

    LayerCachePolicy *policy = &manager->policies[layer];

    if (!policy->clustering) {
        fprintf(stderr, "[ERROR] Layer %d: clustering not available\n", layer);
        return -1;
    }

    LayerClusteringState *clustering = policy->clustering;
    int num_clusters = clustering->num_clusters;
    int kv_dim = manager->kv_dim;
    int prompt_len = policy->tokens_in_use;

    // ===== Step 1: Compute multi-dimensional scores for all tokens =====
    TokenScore *all_token_scores = (TokenScore*)malloc(prompt_len * sizeof(TokenScore));
    if (!all_token_scores) {
        fprintf(stderr, "[ERROR] Failed to allocate token_scores\n");
        return -1;
    }

    int result = semantic_kv_compute_token_scores(
        manager, layer, config,
        all_token_scores, prompt_len
    );

    if (result != 0) {
        free(all_token_scores);
        return -1;
    }

    // ===== Step 2: Compute cluster importance (instruction attention) =====
    // Use last 20 tokens as instruction (same as original method)
    int instruction_alpha = 20;
    if (prompt_len < 20) {
        instruction_alpha = prompt_len / 3;
        if (instruction_alpha < 1) instruction_alpha = 1;
    }
    int instruction_start = prompt_len - instruction_alpha;
    if (instruction_start < 0) instruction_start = 0;

    float *cluster_scores = (float*)malloc(num_clusters * sizeof(float));
    if (!cluster_scores) {
        free(all_token_scores);
        return -1;
    }

    for (int c = 0; c < num_clusters; c++) {
        TokenCluster *cluster = &clustering->clusters[c];
        float *cluster_center = cluster->cluster_center;

        float total_attention = 0.0f;
        int attention_count = 0;

        // Compute instruction attention to cluster center
        for (int inst_pos = instruction_start; inst_pos < prompt_len; inst_pos++) {
            float *instruction_key = policy->temp_key_cache + inst_pos * kv_dim;

            // Dot product
            float dot_product = 0.0f;
            for (int d = 0; d < kv_dim; d++) {
                dot_product += instruction_key[d] * cluster_center[d];
            }

            total_attention += dot_product;
            attention_count++;
        }

        cluster_scores[c] = (attention_count > 0) ?
            total_attention / (float)attention_count : 0.0f;
    }

    // ===== Step 3: Sort clusters by importance (descending) =====
    int *cluster_order = (int*)malloc(num_clusters * sizeof(int));
    if (!cluster_order) {
        free(all_token_scores);
        free(cluster_scores);
        return -1;
    }

    for (int c = 0; c < num_clusters; c++) {
        cluster_order[c] = c;
    }

    // Simple bubble sort
    for (int i = 0; i < num_clusters - 1; i++) {
        for (int j = i + 1; j < num_clusters; j++) {
            if (cluster_scores[cluster_order[j]] > cluster_scores[cluster_order[i]]) {
                int temp = cluster_order[i];
                cluster_order[i] = cluster_order[j];
                cluster_order[j] = temp;
            }
        }
    }

    // ===== Step 4: Refined greedy selection =====
    int keep_count = 0;

    for (int c_idx = 0; c_idx < num_clusters && keep_count < budget; c_idx++) {
        int c = cluster_order[c_idx];
        TokenCluster *cluster = &clustering->clusters[c];
        int cluster_size = cluster->num_tokens;
        int tokens_can_add = budget - keep_count;

        if (tokens_can_add <= 0) break;

        if (cluster_size <= tokens_can_add) {
            // ===== Case A: Entire cluster fits within budget =====
            for (int i = 0; i < cluster_size; i++) {
                selected_tokens[keep_count++] = cluster->token_indices[i];
            }
        } else {
            // ===== Case B: Cluster exceeds budget - REFINED SELECTION =====
            // *** KEY INNOVATION: Use multi-dimensional scores, not just distance to center ***

            // Create array of token scores for this cluster
            TokenScore *cluster_token_scores = (TokenScore*)malloc(cluster_size * sizeof(TokenScore));
            if (!cluster_token_scores) continue;  // Skip this cluster on allocation failure

            // Copy scores for tokens in this cluster
            for (int i = 0; i < cluster_size; i++) {
                int token_idx = cluster->token_indices[i];
                cluster_token_scores[i] = all_token_scores[token_idx];
            }

            // Sort by multi-dimensional score (descending)
            semantic_kv_sort_token_scores(cluster_token_scores, cluster_size);

            // Select top-k tokens based on multi-dimensional score
            int to_select = tokens_can_add;
            for (int i = 0; i < to_select && i < cluster_size; i++) {
                selected_tokens[keep_count++] = cluster_token_scores[i].token_idx;
            }

            free(cluster_token_scores);
            break;  // Budget exhausted
        }
    }

    // Cleanup
    free(all_token_scores);
    free(cluster_scores);
    free(cluster_order);

    return keep_count;  // Return number of tokens selected
}

// ============================================================================
// Print Layer Statistics (for debugging)
// ============================================================================

void semantic_kv_print_layer_stats(LayerStatistics *layer_stats, int n_layers) {
    if (!layer_stats) return;

    fprintf(stderr, "\n===== Layer Budget Statistics =====\n");
    fprintf(stderr, "Layer | Entropy  | Complexity | Base Budget | Adjusted Budget\n");
    fprintf(stderr, "------|----------|------------|-------------|----------------\n");

    for (int l = 0; l < n_layers; l++) {
        fprintf(stderr, "%5d | %8.4f | %10.4f | %11d | %15d\n",
                l,
                layer_stats[l].attention_entropy,
                layer_stats[l].complexity_score,
                layer_stats[l].base_budget,
                layer_stats[l].adjusted_budget);
    }
    fprintf(stderr, "=======================================\n\n");
}

// ============================================================================
// Entropy-Aware Dynamic Budget Allocation (Stage 2)
// ============================================================================

/**
 * Apply entropy-aware budget allocation to all layers
 *
 * Formula: B_l = B_l^base * (H_l / H_mean)^alpha
 *
 * Where:
 * - B_l^base: Base pyramid budget (already computed)
 * - H_l: Average attention entropy for layer l
 * - H_mean: Mean entropy across all layers
 * - alpha: Sensitivity parameter (default: 0.5)
 *
 * High-entropy layers (complex semantics) receive MORE budget
 * Low-entropy layers (focused attention) receive LESS budget
 *
 * @param manager KV cache manager
 * @param alpha Entropy sensitivity parameter (typically 0.3-0.7)
 */
void semantic_kv_apply_entropy_aware_budget(
    KVCacheManager *manager,
    float alpha
) {
    if (!manager || manager->n_layers <= 0) return;

    int L = manager->n_layers;
    float total_entropy = 0.0f;
    int valid_layers = 0;
    float max_variance = 0.0f;
    int global_target = 0;
    int prompt_len = manager->prompt_length;

    if (alpha <= 0.0f) alpha = 0.5f;
    if (prompt_len <= 0 && L > 0) {
        prompt_len = manager->policies[0].tokens_in_use;
    }
    int protected_count = kv_cache_manager_prompt_protect_count(manager, prompt_len);

    for (int l = 0; l < L; l++) {
        LayerCachePolicy *policy = &manager->policies[l];
        float H_l = policy->average_attention_entropy;
        if (H_l > 1e-9f) {
            total_entropy += H_l;
            valid_layers++;
        }
        if (policy->clustering && policy->clustering->complexity.intra_variance > max_variance) {
            max_variance = policy->clustering->complexity.intra_variance;
        }
        if (policy->base_threshold > 0) {
            global_target += policy->base_threshold;
        }
    }

    if (global_target <= 0) {
        global_target = manager->config.semantic_base_budget * L;
    }

    float H_mean = (valid_layers > 0) ? (total_entropy / (float)valid_layers) : 1.0f;
    if (H_mean < 1e-9f) H_mean = 1.0f;

    float *candidate = (float*)calloc((size_t)L, sizeof(float));
    float *priority = (float*)calloc((size_t)L, sizeof(float));
    int *budget = (int*)calloc((size_t)L, sizeof(int));
    int *min_budget = (int*)calloc((size_t)L, sizeof(int));
    int *max_budget = (int*)calloc((size_t)L, sizeof(int));

    if (!candidate || !priority || !budget || !min_budget || !max_budget) {
        for (int l = 0; l < L; l++) {
            LayerCachePolicy *policy = &manager->policies[l];
            if (!policy->clustering) continue;
            int fallback = policy->base_threshold;
            if (fallback < protected_count) fallback = protected_count;
            if (fallback < 20) fallback = 20;
            if (prompt_len > 0 && fallback > prompt_len) fallback = prompt_len;
            policy->clustering->semantic_budget = fallback;
        }
        free(candidate);
        free(priority);
        free(budget);
        free(min_budget);
        free(max_budget);
        return;
    }

    float candidate_sum = 0.0f;
    int sum_min = 0;

    for (int l = 0; l < L; l++) {
        LayerCachePolicy *policy = &manager->policies[l];
        int base_budget = policy->base_threshold;
        if (base_budget <= 0) base_budget = manager->config.semantic_base_budget;
        float H_l = policy->average_attention_entropy;
        float entropy_ratio = (H_l > 1e-9f) ? (H_l / H_mean) : 1.0f;
        if (entropy_ratio < 0.05f) entropy_ratio = 0.05f;
        candidate[l] = (float)base_budget * powf(entropy_ratio, alpha);
        if (candidate[l] < 1.0f) candidate[l] = (float)base_budget;
        candidate_sum += candidate[l];

        min_budget[l] = (int)((float)manager->config.semantic_base_budget *
                              manager->config.min_layer_budget_ratio);
        if (min_budget[l] < 20) min_budget[l] = 20;
        if (min_budget[l] < protected_count) min_budget[l] = protected_count;
        if (prompt_len > 0 && min_budget[l] > prompt_len) min_budget[l] = prompt_len;

        max_budget[l] = manager->config.semantic_base_budget * 2;
        if (max_budget[l] <= 0) max_budget[l] = base_budget * 2;
        if (prompt_len > 0 && max_budget[l] > prompt_len) max_budget[l] = prompt_len;
        if (max_budget[l] < min_budget[l]) max_budget[l] = min_budget[l];

        float variance_ratio = 0.0f;
        if (policy->clustering && max_variance > 1e-9f) {
            variance_ratio = policy->clustering->complexity.intra_variance / max_variance;
        }
        priority[l] = entropy_ratio + variance_ratio;
        sum_min += min_budget[l];
    }

    if (global_target < sum_min) {
        global_target = sum_min;
    }

    float scale = (candidate_sum > 1e-9f) ? ((float)global_target / candidate_sum) : 1.0f;
    int total_budget = 0;
    for (int l = 0; l < L; l++) {
        int b = (int)floorf(candidate[l] * scale + 0.5f);
        if (b < min_budget[l]) b = min_budget[l];
        if (b > max_budget[l]) b = max_budget[l];
        budget[l] = b;
        total_budget += b;
    }

    while (total_budget > global_target) {
        int worst = -1;
        float worst_priority = 1e30f;
        for (int l = 0; l < L; l++) {
            if (budget[l] <= min_budget[l]) continue;
            if (priority[l] < worst_priority) {
                worst_priority = priority[l];
                worst = l;
            }
        }
        if (worst < 0) break;
        int delta = total_budget - global_target;
        int reducible = budget[worst] - min_budget[worst];
        if (delta > reducible) delta = reducible;
        budget[worst] -= delta;
        total_budget -= delta;
    }

    while (total_budget < global_target) {
        int best = -1;
        float best_priority = -1.0f;
        for (int l = 0; l < L; l++) {
            if (budget[l] >= max_budget[l]) continue;
            if (priority[l] > best_priority) {
                best_priority = priority[l];
                best = l;
            }
        }
        if (best < 0) break;
        int delta = global_target - total_budget;
        int capacity = max_budget[best] - budget[best];
        if (delta > capacity) delta = capacity;
        budget[best] += delta;
        total_budget += delta;
    }

    for (int l = 0; l < L; l++) {
        LayerCachePolicy *policy = &manager->policies[l];
        if (policy->clustering) {
            policy->clustering->semantic_budget = budget[l];
        }
    }

    free(candidate);
    free(priority);
    free(budget);
    free(min_budget);
    free(max_budget);
}

/**
 * Hybrid budget allocation: combine pyramid + entropy + complexity
 *
 * Three-stage allocation:
 * 1. Base pyramid: B_base (shallow layers get more)
 * 2. Entropy correction: adjust based on attention patterns
 * 3. Complexity refinement (optional): MLP-based final adjustment
 *
 * @param manager KV cache manager
 * @param entropy_alpha Entropy sensitivity (0.3-0.7)
 * @param use_complexity Whether to apply MLP complexity correction
 */
void semantic_kv_hybrid_budget_allocation(
    KVCacheManager *manager,
    float entropy_alpha,
    int use_complexity
) {
    (void)use_complexity;
    if (!manager) return;

    // This pass already combines pyramid base budgets, entropy scaling,
    // prompt-protected lower bounds, and remaining-capacity redistribution by
    // entropy plus intra-cluster variance.
    semantic_kv_apply_entropy_aware_budget(manager, entropy_alpha);
}
