#ifndef SEMANTIC_KV_MANAGER_H
#define SEMANTIC_KV_MANAGER_H

#include "kv_cache_manager.h"

// ============================================================================
// SemanticPyramidKV Manager - Multi-dimensional Token Scoring
// ============================================================================
// This module implements an enhanced KV cache management strategy that:
// 1. Uses multi-dimensional scoring (attention + diversity + position)
// 2. Performs fine-grained token selection within clusters
// 3. Adapts budget allocation based on layer entropy
//
// Author: Refactored from runq.c
// Date: 2026-01-16
// ============================================================================

// ============================================================================
// Configuration Structure
// ============================================================================

typedef struct {
    // Multi-dimensional scoring weights
    float weight_attention;      // Weight for attention score (default: 0.25)
    float weight_diversity;      // Weight for diversity score (default: 0.20)
    float weight_position;       // Weight for position score (default: 0.10)
    float weight_query_relevance; // Weight for query relevance (default: 0.45)

    // Query-aware parameters
    int query_length;            // Number of tokens treated as query (default: 50)
    int enable_query_aware;      // Enable query-aware scoring (default: 1)

    // Enhanced strategy parameters (NEW)
    int enable_enhanced_strategy;  // Enable enhanced token selection (default: 1)
    float zscore_threshold;        // Z-score threshold for critical tokens (default: 2.0)
    int context_window_size;       // Context expansion window (default: 2)
    float protected_budget_ratio;  // Max ratio for protected tokens (default: 0.4)

    // Clustering parameters
    int enable_semantic_pyramid;  // Enable SemanticPyramidKV
    float cluster_alpha;          // Cluster adjustment parameter
    int max_kmeans_iterations;    // Maximum K-means iterations
    float kmeans_tolerance;       // Convergence tolerance
    int min_cluster_size;         // Minimum cluster size

    // Budget parameters
    int semantic_base_budget;     // Base budget for layer 0
    float min_layer_budget_ratio; // Minimum budget ratio

    // Window parameters
    int window_size;              // Sliding window size

    // Robust cluster selection (NEW)
    // Importance(c) = beta * Imp_instruction(c) + (1-beta) * Imp_recent_window(c)
    float cluster_importance_beta;   // Mixing coefficient beta (default: 0.7)
    float cluster_variance_gamma;    // Intra-cluster variance penalty strength (default: 0.5)
} SemanticKVConfig;

// ============================================================================
// Token Scoring Structure
// ============================================================================

typedef struct {
    int token_idx;               // Token index in sequence
    float attention_score;       // Attention weight score
    float diversity_score;       // Semantic diversity score
    float position_score;        // Position decay score
    float query_relevance_score; // Query relevance score (NEW)
    float final_score;           // Combined score
} TokenScore;

// ============================================================================
// Layer Statistics Structure (for entropy-based budget allocation)
// ============================================================================

typedef struct {
    float attention_entropy;     // Shannon entropy of attention distribution
    float complexity_score;      // Overall complexity score
    int base_budget;             // Base pyramid budget
    int adjusted_budget;         // Entropy-adjusted budget
} LayerStatistics;

// ============================================================================
// Main API Functions
// ============================================================================

/**
 * Initialize SemanticKV configuration with default values
 */
void semantic_kv_config_init(SemanticKVConfig *config);

/**
 * Phase 1: Prefill Processing
 * Performs clustering and token selection during prefill phase
 *
 * @param manager KV cache manager
 * @param config SemanticKV configuration
 * @param kv_dim Key/value dimension
 * @param prompt_len Prompt length
 * @return 0 on success, -1 on error
 */
int semantic_kv_prefill_process(
    KVCacheManager *manager,
    SemanticKVConfig *config,
    int kv_dim,
    int prompt_len
);

/**
 * Phase 2: Decode Processing
 * Performs incremental clustering and eviction during decode phase
 *
 * @param manager KV cache manager
 * @param config SemanticKV configuration
 * @param layer Layer index
 * @param kv_dim Key/value dimension
 * @param current_pos Current position
 * @return 0 on success, -1 on error
 */
int semantic_kv_decode_process(
    KVCacheManager *manager,
    SemanticKVConfig *config,
    int layer,
    int kv_dim,
    int current_pos
);

// ============================================================================
// Entropy-Aware Dynamic Budget Allocation (Stage 2)
// ============================================================================

/**
 * Apply entropy-aware budget allocation to all layers
 * Formula: B_l = B_l^base * (H_l / H_mean)^alpha
 *
 * High-entropy layers (complex attention patterns) receive MORE budget
 * Low-entropy layers (focused attention) receive LESS budget
 *
 * @param manager KV cache manager
 * @param alpha Entropy sensitivity parameter (0.3-0.7, default: 0.5)
 */
void semantic_kv_apply_entropy_aware_budget(
    KVCacheManager *manager,
    float alpha
);

/**
 * Hybrid budget allocation: pyramid + entropy + complexity
 *
 * Three-stage allocation:
 * 1. Base pyramid: B_base (shallow layers get more)
 * 2. Entropy correction: adjust based on attention entropy
 * 3. Complexity refinement (optional): MLP-based final adjustment
 *
 * @param manager KV cache manager
 * @param entropy_alpha Entropy sensitivity (0.3-0.7)
 * @param use_complexity Whether to apply MLP complexity correction (0 or 1)
 */
void semantic_kv_hybrid_budget_allocation(
    KVCacheManager *manager,
    float entropy_alpha,
    int use_complexity
);

// ============================================================================
// Optimized Selection Functions (Performance Critical)
// ============================================================================

/**
 * Optimized refined cluster selection with performance improvements:
 * 1. Precomputed cluster statistics (avg_distance)
 * 2. Early layer fast path (layers 0-1)
 * 3. Parallel token scoring with OpenMP
 * 4. Lazy diversity computation
 *
 * Expected 3-5x speedup over original implementation
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param config SemanticKV configuration
 * @param budget Target number of tokens to keep
 * @param selected_tokens Output array of selected token indices
 * @return Number of tokens selected
 */
int semantic_kv_refined_cluster_selection_optimized(
    KVCacheManager *manager,
    int layer,
    SemanticKVConfig *config,
    int budget,
    int *selected_tokens
);

// ============================================================================
// Budget Allocation Functions
// ============================================================================

/**
 * Compute entropy-aware dynamic budget for all layers
 * Formula: B_l = B_l^base * entropy_factor(H_l)
 *
 * @param manager KV cache manager
 * @param config SemanticKV configuration
 * @param layer_stats Layer statistics (output)
 * @return Total budget allocated
 */
int semantic_kv_compute_dynamic_budget(
    KVCacheManager *manager,
    SemanticKVConfig *config,
    LayerStatistics *layer_stats  // Array of size n_layers
);

/**
 * Apply pyramid-based base budget
 * Formula: B_l^base = B_max * (L - l + 1) / (L + 1)
 */
void semantic_kv_compute_base_pyramid_budget(
    KVCacheManager *manager,
    int max_budget,
    LayerStatistics *layer_stats
);

/**
 * Apply entropy-based correction to budget
 * Formula: B_l = B_l^base * (H_l / H_mean)
 */
void semantic_kv_apply_entropy_correction(
    KVCacheManager *manager,
    LayerStatistics *layer_stats
);

// ============================================================================
// Token Scoring Functions
// ============================================================================

/**
 * Compute multi-dimensional score for all tokens in a layer
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param config SemanticKV configuration
 * @param token_scores Output token scores (allocated by caller)
 * @param num_tokens Number of tokens
 * @return 0 on success
 */
int semantic_kv_compute_token_scores(
    KVCacheManager *manager,
    int layer,
    SemanticKVConfig *config,
    TokenScore *token_scores,  // Pre-allocated array
    int num_tokens
);

/**
 * Dimension 1: Compute attention-based importance
 * Score = average attention weight across all queries
 */
float semantic_kv_compute_attention_score(
    KVCacheManager *manager,
    int layer,
    int token_idx,
    int num_tokens
);

/**
 * Dimension 2: Compute diversity score
 * Score = 1 - (distance_to_center / average_distance_in_cluster)
 * Higher score = more unique/diverse token
 */
float semantic_kv_compute_diversity_score(
    KVCacheManager *manager,
    int layer,
    int token_idx,
    int kv_dim
);

/**
 * Dimension 3: Compute position decay score
 * Score = exp(-beta * (current_pos - token_pos))
 * Recent tokens have higher scores
 */
float semantic_kv_compute_position_score(
    int token_idx,
    int current_pos,
    float beta  // Decay rate
);

// ============================================================================
// Token Selection Functions
// ============================================================================

/**
 * Select important tokens based on multi-dimensional scores
 * Replaces simple greedy cluster selection with fine-grained token-level selection
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param config SemanticKV configuration
 * @param token_scores Token scores (sorted by final_score descending)
 * @param budget Target budget
 * @param selected_tokens Output: selected token indices
 * @return Number of tokens selected
 */
int semantic_kv_select_tokens(
    KVCacheManager *manager,
    int layer,
    SemanticKVConfig *config,
    TokenScore *token_scores,
    int num_tokens,
    int budget,
    int *selected_tokens  // Pre-allocated array of size budget
);

/**
 * Refined cluster-based selection
 * For each cluster: rank tokens by multi-dimensional score, select top-k
 */
int semantic_kv_refined_cluster_selection(
    KVCacheManager *manager,
    int layer,
    SemanticKVConfig *config,
    int budget,
    int *selected_tokens
);

// ============================================================================
// Clustering Functions
// ============================================================================

/**
 * Perform budget-aware clustering for a single layer during prefill
 */
int semantic_kv_prefill_clustering(
    KVCacheManager *manager,
    int layer,
    float *key_vectors,
    int kv_dim,
    int seq_len,
    float avg_entropy
);

/**
 * Incremental clustering during decode phase
 */
int semantic_kv_incremental_clustering(
    KVCacheManager *manager,
    int layer,
    float *key_vectors,
    int current_pos,
    int kv_dim
);

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Compute Shannon entropy of attention distribution
 */
float semantic_kv_compute_shannon_entropy(
    float *attention_weights,
    int length
);

/**
 * Sort token scores by final_score (descending)
 */
void semantic_kv_sort_token_scores(
    TokenScore *scores,
    int num_tokens
);

/**
 * Print layer statistics for debugging
 */
void semantic_kv_print_layer_stats(
    LayerStatistics *layer_stats,
    int n_layers
);

#endif // SEMANTIC_KV_MANAGER_H
