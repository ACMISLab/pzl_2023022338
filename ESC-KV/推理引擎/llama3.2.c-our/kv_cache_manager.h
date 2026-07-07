#ifndef KV_CACHE_MANAGER_H
#define KV_CACHE_MANAGER_H

#include <stdint.h>
#include <stddef.h>

/* ========== Aligned Allocation Helpers ========== */

// Use these helpers when allocating buffers that will be freed by KVCacheManager.
// This avoids mismatched alloc/free on Windows where _aligned_malloc must pair with _aligned_free.
void *kv_cache_manager_aligned_alloc(size_t size);
void kv_cache_manager_aligned_free(void *ptr);

/* ========== Core Data Structures ========== */

/**
 * Global eviction configuration - centralized policy parameters
 * Can be adjusted without changing core logic
 */
typedef struct {
    int recent_token_keep;           // Number of recent tokens to always keep
    int cross_layer_protect_layers;  // Number of layers to protect from eviction
    float cross_layer_percentile;    // Top percentile to protect across layers
    float low_attention_ratio;       // Threshold for marking token as low attention

    // ========== Branch Selection Parameters ==========
    int branch_threshold;            // Threshold for branch selection: q_len < threshold → Branch 1 (default: 256)
    int window_size;                 // Sliding window size (default: 64)

    // ========== Branch 1 (Short Sequence) Parameters ==========
    float branch1_retention_ratio;   // Retention ratio for Branch 1 eviction (default: 0.80, i.e. 80%)
    int branch1_extra_capacity;      // Extra capacity for decode phase in Branch 1 (default: 100)

    // ========== Branch 3 (Long Sequence) Parameters ==========
    int max_capacity_prompt;         // Maximum capacity base value (deprecated, use scheme2_base_capacity)
    int scheme2_base_capacity;       // Base capacity for Scheme 2 allocation (default: 2048)
    int beta;                        // Pyramid steepness control (default: 20)

    // ========== Sparsity-Guided Allocation Parameters (Scheme 2) ==========
    float sparsity_threshold;        // Sparsity detection threshold (default: 0.005, below is considered zero)
    float smoothness_constraint;     // Adjacent layer capacity difference constraint (default: 0.20, i.e. 20%)
    int min_layer_capacity;          // Minimum layer capacity (default: 64)

    // ========== Sparsity Collection Optimization Parameters ==========
    float sparsity_sample_ratio;     // Token sampling ratio for sparsity collection (default: 0.5, 0.0-1.0)
    int sparsity_sample_interval;    // Sample every N heads (default: 1, 1=all heads, 2=every 2nd head)

    // ========== Entropy-Guided Allocation Parameters ==========
    int enable_entropy_guided_allocation;  // Enable/disable entropy-guided allocation (default: 1)
    float min_entropy_capacity_ratio;      // Minimum capacity ratio per layer (default: 0.2)
    float entropy_recent_token_ratio;      // Recent window占容量比例 (default: 0.2)
    float entropy_sink_token_ratio;        // Sink token占容量比例 (default: 0.1)

    // ========== SemanticPyramidKV Configuration ==========
    int enable_semantic_pyramid_kv;       // 0=disabled (default), 1=enabled
    float cluster_alpha;                   // α for C_l = ⌈α·N·H_l/H̄⌉ (default: 0.15)
    int max_kmeans_iterations;             // Max K-means iterations (default: 30)
    float kmeans_tolerance;                // K-means convergence tolerance (default: 1e-4)
    int min_cluster_size;                  // Minimum cluster size (default: 4)
    int semantic_base_budget;              // Base budget for semantic allocation (default: 2048)
    float min_layer_budget_ratio;          // Min budget ratio per layer (default: 0.1)

    // ========== SemanticPyramidKV Prefill Clustering Speed/Quality Tradeoff ==========
    // 0 = Elbow search (slow, data-driven)
    // 1 = heuristic fixed-k (fast): k ~= ceil(N / prefill_target_cluster_size)
    // 2 = entropy-adaptive fixed-k (fast): adjust target_cluster_size by layer entropy ratio
    int prefill_k_selection_mode;
    // Heuristic fixed-k target: average tokens per cluster (default: 32)
    int prefill_target_cluster_size;
    // K-means restarts for fixed-k modes (>=1). Best objective is selected.
    int prefill_kmeans_n_init;

    // ========== SemanticPyramidKV Decode Maintenance ==========
    // If disabled, hybrid eviction skips rebuilding token->cluster mapping after compaction.
    // This is safe when only kv_cache_manager_hybrid_eviction() is used for decode,
    // and cluster-aware eviction / incremental clustering are not used.
    int decode_rebuild_cluster_mapping;    // 0=skip for speed (default), 1=rebuild mapping

    // ========== Decode Attention Accumulation ==========
    // Time-decayed accumulation: Score_t = Score_{t-1} * lambda + Attn_t
    // 1.0 disables decay.
    float decode_attention_decay_lambda;   // (default: 0.98)
} EvictionGlobalConfig;

/* ========== SemanticPyramidKV Data Structures ========== */

/**
 * SemanticPyramidKV: Token cluster representation
 */
typedef struct TokenCluster {
    int cluster_id;
    int *token_indices;
    int num_tokens;
    int capacity;
    float *cluster_center;
    float intra_variance;
    float importance_score;
    float redundancy_score;
    float eviction_priority;
} TokenCluster;

/**
 * SemanticPyramidKV: Semantic complexity features (4D)
 */
typedef struct SemanticComplexityFeatures {
    float intra_variance;
    float inter_distance;
    float attention_entropy;
    float cluster_uniformity;
    float complexity_score;
} SemanticComplexityFeatures;

/**
 * SemanticPyramidKV: Per-layer clustering state
 */
typedef struct LayerClusteringState {
    TokenCluster *clusters;
    int num_clusters;
    int cluster_capacity;
    int *token_to_cluster;
    int adaptive_num_clusters;
    float alpha;
    int num_sink_tokens;
    int *sink_token_indices;
    SemanticComplexityFeatures complexity;
    float base_budget;
    int semantic_budget;

    // ===== Incremental clustering fields (decode phase) =====
    int prefill_num_clusters;              // Number of clusters from prefill phase
    int max_clusters;                      // Max total clusters (prefill + window incremental)
    int window_size;                       // Window size for incremental clustering (default: 64)
    int window_nlist;                      // Number of clusters per incremental update (default: 8)
    int last_incremental_update_pos;       // Position of last incremental clustering update
    int incremental_clustering_enabled;    // Flag: 1=enabled, 0=disabled
    int decode_eviction_trigger;           // Threshold (B + W) for unified eviction during decode
} LayerClusteringState;

/**
 * AoS Optimization: Token-level attention metadata
 * Combines 4 separate arrays into a single structure for better cache locality
 *
 * Memory layout per token: 16 bytes (4 floats × 4 bytes)
 * Cache line utilization: 64-byte cache line holds 4 complete token records
 *
 * This structure improves RVV efficiency by:
 * - Reducing number of independent memory accesses
 * - Improving cache line utilization from 6% → 100%
 * - Enabling strided vector load/store operations
 * - Reducing L1/L2 cache miss rate by 2-3×
 */
typedef struct {
    float accumulated_weight;   // H2O accumulated attention weight
    float access_frequency;     // Number of times this token was accessed
    float attention_trend;      // Attention trend (moving average for predictive value)
    float prev_attention;       // Previous attention score (for trend calculation)
} TokenAttentionData;  // Total: 16 bytes, optimized alignment

/**
 * Hybrid decode eviction workspace (per layer)
 * Reused across eviction triggers to avoid repeated malloc/calloc/free.
 */
typedef struct {
    // Per-history token buffers (size: history_len)
    float *token_scores;
    uint8_t *selected_mask;
    int token_capacity;

    // Selected history indices (size: keep_history)
    int *selected_history;
    int selected_capacity;

    // Per-cluster buffers (size: num_clusters, cluster_sums: num_clusters * kv_dim)
    int *cluster_counts;
    float *cluster_importance;
    float *cluster_sums;
    int *cluster_quota;
    int cluster_capacity;
    int cluster_sums_capacity_clusters;
    int cluster_sums_kv_dim;  // kv_dim used for cluster_sums allocation
} HybridEvictionWorkspace;

/**
 * Per-layer runtime policy state
 * Tracks sparsity and dynamically adjusted cache limits
 */
typedef struct {
    float sparsity_score;        // Current sparsity score for this layer (0.0-1.0)
    float prev_sparsity_score;   // Previous sparsity score (for trend calculation)
    int max_capacity;            // Maximum KV capacity for this layer
    int tokens_in_use;           // Number of tokens currently stored
    float importance_weight;     // Weight for importance calculation
    int n_heads;                 // Number of attention heads in this layer
    float *head_weights;         // Per-head importance weights (array of size n_heads)
    int base_threshold;          // Initial retention threshold for eviction (70%/50%/20%)
    int current_threshold;       // Dynamically adjusted retention threshold

    // Pooling and window parameters
    int window_size;             // Recent token window to always protect (hard protection)
    float pooling_alpha;         // Pooling smoothing parameter (0-1, attention weight)
    float pooling_beta;          // Pooling decay parameter (position importance)
    int sequence_length;         // Current sequence length in this layer's KV cache
    float* attention_scores;     // Attention weights for tokens (for pooling)
    int* token_indices;          // Token index mapping

    // Temporary buffers for long prompt prefill
    float *temp_key_cache;       // Temporary key cache for full prompt (long sequence prefill)
    float *temp_value_cache;     // Temporary value cache for full prompt (long sequence prefill)
    float *temp_query_cache;     // Temporary query cache for last N queries (for compression)
    int query_cache_size;        // Current size of query cache (up to query_cache_capacity)
    int query_cache_capacity;    // Allocated capacity of query cache (128 for prefill, 64 for decode)
    int query_cache_head;        // Ring buffer head (oldest query index) for temp_query_cache
    int use_temp_buffer;         // Flag: whether using temporary buffer (1) or final cache (0)
    int prefill_completed;       // Flag: prefill phase completed (1) or still in prefill (0)

    // Dynamic memory management for decode phase
    int allocated_capacity;      // Total allocated token capacity (including window)

    // ===== PyramidAlign: Decode phase selection fields =====
    int layer_group;             // Layer group: 0=shallow, 1=middle, 2=deep
    float layer_decay_factor;    // Layer Decay Factor (LDF) for H2O weighting

    // AoS Optimization: Combine 4 separate arrays into structure array
    TokenAttentionData *token_data;  // Token attention metadata [seq_len] - AoS optimized

    float *token_scores;         // Token evaluation scores [seq_len] (allocated on demand)
    int *token_positions;        // Original positions of tokens (for age calculation) [seq_len]
    int last_eviction_pos;       // Last position when eviction was triggered
    int eviction_check_interval; // Check interval for this layer group (25/50/100)

    // ===== Sparsity-Guided Allocation (方案2) =====
    float accumulated_sparsity;  // Accumulated sparsity during prefill (for averaging)
    int sparsity_sample_count;   // Number of samples (forward steps in prefill)
    float final_layer_sparsity;  // Final average sparsity after prefill

    // ===== Entropy-Guided Allocation =====
    float average_attention_entropy;    // Average attention entropy across heads (normalized [0,1])
    int entropy_allocated_capacity;     // KV capacity allocated based on entropy
    float *aggregated_attention_scores; // [seq_len] Aggregated attention scores across all heads
    int prefill_seq_len;                // Prefill sequence length

    // Legacy pointers (DEPRECATED: Remove after full migration)
    // These are kept temporarily for backward compatibility during transition
    #ifdef LEGACY_ARRAY_ACCESS
    float *accumulated_weights;  // DEPRECATED: use token_data[i].accumulated_weight
    float *access_frequency;     // DEPRECATED: use token_data[i].access_frequency
    float *attention_trend;      // DEPRECATED: use token_data[i].attention_trend
    float *prev_attention;       // DEPRECATED: use token_data[i].prev_attention
    #endif

    int trend_history_size;      // Number of steps used for trend calculation (default: 3)

    // ===== SemanticPyramidKV: Clustering State =====
    LayerClusteringState *clustering;  // NULL if clustering disabled
    int enable_clustering;             // 1=enabled, 0=disabled

    // ===== SemanticPyramidKV: Hybrid decode eviction workspace =====
    HybridEvictionWorkspace hybrid_ws;
} LayerCachePolicy;

/* ========== AoS Access Macros: Backward Compatibility Layer ========== */

/**
 * AoS Access Macros: Provide backward-compatible access to token attention data
 *
 * These macros allow existing code to access token attention fields without modification.
 * They work with both direct field access and pointer arithmetic.
 *
 * Usage examples:
 *   Old style (SoA): policy->accumulated_weights[t]
 *   New style (AoS): policy->token_data[t].accumulated_weight
 *   Via macro:      TOKEN_ACCUMULATED_WEIGHT(policy, t)
 *
 * Benefit: Allows gradual migration from SoA to AoS structure layout
 */

/**
 * Direct field access macros - safe to use in expressions and assignments
 * @param policy: LayerCachePolicy* pointer
 * @param idx: token index
 */
#define TOKEN_ACCUMULATED_WEIGHT(policy, idx) \
    ((policy)->token_data[(idx)].accumulated_weight)

#define TOKEN_ACCESS_FREQUENCY(policy, idx) \
    ((policy)->token_data[(idx)].access_frequency)

#define TOKEN_ATTENTION_TREND(policy, idx) \
    ((policy)->token_data[(idx)].attention_trend)

#define TOKEN_PREV_ATTENTION(policy, idx) \
    ((policy)->token_data[(idx)].prev_attention)

/**
 * Pointer access macros - for RVV strided load/store operations
 * Returns pointer to the specific field within the AoS structure
 * @param policy: LayerCachePolicy* pointer
 * @param idx: token index
 *
 * Example RVV usage:
 *   vfloat32m1_t vacc = __riscv_vlse32_v_f32m1(
 *       TOKEN_ACCUMULATED_WEIGHT_PTR(policy, 0),  // Base pointer
 *       16,                                         // Stride in bytes (sizeof TokenAttentionData)
 *       vl
 *   );
 */
#define TOKEN_ACCUMULATED_WEIGHT_PTR(policy, idx) \
    (&(policy)->token_data[(idx)].accumulated_weight)

#define TOKEN_ACCESS_FREQUENCY_PTR(policy, idx) \
    (&(policy)->token_data[(idx)].access_frequency)

#define TOKEN_ATTENTION_TREND_PTR(policy, idx) \
    (&(policy)->token_data[(idx)].attention_trend)

#define TOKEN_PREV_ATTENTION_PTR(policy, idx) \
    (&(policy)->token_data[(idx)].prev_attention)

/**
 * Batch access macros - for efficient RVV operations on entire structures
 * Returns pointer to the entire TokenAttentionData structure
 * Useful for: vsse32_v_f32m1 (strided store), vle32_v_f32m1 (strided load)
 */
#define TOKEN_DATA_PTR(policy, idx) \
    (&(policy)->token_data[(idx)])

#define TOKEN_DATA_OFFSET_BYTES(policy, idx) \
    (sizeof(TokenAttentionData) * (idx))

/* ========== End AoS Access Macros ========== */

/**
 * Attention head sparsity statistics
 * Tracks non-zero ratios and rolling averages per head
 */
typedef struct {
    float nonzero_ratio;     // Ratio of non-zero attention values
    float rolling_avg;       // Rolling average of sparsity across time steps
} AttentionHeadStat;

/**
 * Token protection flags using bit fields
 * Marks special tokens that should be protected from eviction
 */
typedef struct {
    uint8_t is_prompt   : 1;   // Token is from the prompt (instruction)
    uint8_t is_recent   : 1;   // Token is in recent window
    uint8_t cross_layer : 1;   // Token is protected by cross-layer policy
} TokenProtectionFlags;

/**
 * Per-token attention metadata
 * Used for sorting and selecting eviction candidates
 */
typedef struct {
    int token_id;                // Token ID/position in sequence
    int position;                // Position in sequence
    float attention_score;       // Aggregate attention score
    float min_head_score;        // Minimum score across all heads
    float eviction_score;        // Final eviction score used for candidate ranking
    TokenProtectionFlags flags;  // Protection information
} TokenAttentionMeta;

/**
 * Single layer's eviction workspace
 * Temporary buffers to avoid repeated allocation/deallocation
 */
typedef struct {
    TokenAttentionMeta *tokens;      // Token metadata array (size: seq_len)
    int *sorted_indices;             // Sorted indices for eviction (size: seq_len)
    int required_evictions;          // Number of tokens to evict
} LayerEvictionWorkspace;

/**
 * Central KV Cache Manager
 * Manages all KV cache memory and eviction policies
 * Replaces the original key_cache and value_cache allocation
 */
typedef struct {
    EvictionGlobalConfig config;     // Global configuration

    // Per-layer state
    LayerCachePolicy *policies;      // Array of size n_layers
    AttentionHeadStat *head_stats;   // Array of size n_layers * n_kv_heads
    LayerEvictionWorkspace *workspace; // Array of size n_layers

    // KV cache storage (owned by manager)
    float *key_cache;                // Flattened storage for all layers' KV
    float *value_cache;              // Flattened storage for all layers' KV
    int *layer_kv_offsets;           // Per-layer offset into key_cache/value_cache (in elements, not bytes)

    // Dimensions
    int n_layers;                    // Number of layers
    int n_heads;                     // Number of query heads
    int n_kv_heads;                  // Number of KV heads
    int seq_len;                     // Maximum sequence length
    int kv_dim;                      // KV dimension per head (n_kv_heads * head_size)

    // State tracking
    int current_pos;                 // Current position in sequence
    int prompt_length;               // Length of initial prompt
    int is_prompt_phase;             // Flag for prompt phase vs decoding phase

    // Scheme 2: Sparsity-guided allocation threshold
    int threshold_1;                 // First threshold = max_capacity_prompt (e.g., 2048)

    // Initialization state (for lazy initialization)
    int is_initialized;              // 0 = not initialized, 1 = initialized

    // ===== PyramidAlign: Decode phase selection state =====
    int branch_mode;                 // Current branch mode: 1=no compression, 2=light, 3=pyramid
    int decode_phase_started;        // Flag: 0=prefill, 1=decode started

    // ===== Branch 1 Adaptive Layered Eviction (Scheme 3) =====
    int branch1_adaptive_layered_eviction;  // 0=disabled, 1=enabled (default: 1)
    int branch1_tokens_generated;           // Number of tokens generated in decode phase

    // ===== Dynamic Instruction Token Length =====
    // Used to build the prompt-protected set together with prompt prefix and
    // the context immediately before the user instruction/query.
    int instruction_token_length;           // Number of tokens in the instruction part (default: 0 = disabled)
} KVCacheManager;

/**
 * Return whether an original prompt position belongs to the prompt-protected set.
 * The set keeps prompt prefix/system area, user instruction/query tail, and the
 * local context before the query when no explicit chat-template spans are known.
 */
int kv_cache_manager_is_prompt_protected(
    KVCacheManager *manager,
    int original_pos,
    int prompt_len);

/**
 * Count tokens in the prompt-protected set for the current prompt.
 */
int kv_cache_manager_prompt_protect_count(
    KVCacheManager *manager,
    int prompt_len);

/* ========== Initialization and Cleanup ========== */

/**
 * Initialize KV cache manager with transformer configuration
 * Allocates all KV cache memory internally using PyramidKV dynamic allocation
 *
 * @param manager KV cache manager
 * @param n_layers Number of layers
 * @param n_heads Number of query heads
 * @param n_kv_heads Number of KV heads
 * @param seq_len Maximum sequence length
 * @param kv_dim KV dimension
 * @param q_len Actual input sequence length (for PyramidKV calculation)
 */
void kv_cache_manager_init(
    KVCacheManager *manager,
    int n_layers,
    int n_heads,
    int n_kv_heads,
    int seq_len,
    int kv_dim,
    int q_len
);

/**
 * Set eviction strategy parameters
 */
void kv_cache_manager_set_config(
    KVCacheManager *manager,
    int recent_token_keep,
    int cross_layer_protect_layers,
    float cross_layer_percentile,
    float low_attention_ratio
);

/**
 * Initialize layer-wise eviction thresholds
 * Should be called once after kv_cache_manager_init()
 */
void kv_cache_manager_init_layer_thresholds(KVCacheManager *manager);

/**
 * Adjust layer threshold dynamically based on sparsity trend
 * Should be called before eviction selection
 */
void kv_cache_manager_adjust_threshold(
    KVCacheManager *manager,
    int layer
);

/**
 * Compute eviction score for a single token
 * Lower score = should evict first
 * Now includes position decay to preserve recent tokens
 *
 * @param attention_score Aggregated attention score (0-1)
 * @param min_head_score Minimum attention across all heads (0-1)
 * @param current_pos Current position in sequence
 * @param token_pos Position of the token being scored
 * @return Eviction score (lower = higher priority for eviction)
 */
float kv_cache_manager_compute_token_score(
    float attention_score,
    float min_head_score,
    int current_pos,
    int token_pos
);

/**
 * Compute weighted attention considering head sparsity
 */
float kv_cache_manager_compute_weighted_attention(
    float *att_scores,
    float *head_weights,
    int n_heads
);

/**
 * Reinitialize KV cache manager with new input length
 * Clears old allocation and reallocates based on new q_len
 * Used when actual prompt length is known (e.g., in generate function)
 */
void kv_cache_manager_reinit(
    KVCacheManager *manager,
    int q_len
);

/**
 * Free all allocated resources
 */
void kv_cache_manager_free(KVCacheManager *manager);

/* ========== Runtime Operations ========== */

/**
 * Update sparsity statistics for a given layer based on attention values
 * Call this after softmax in the attention computation
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param head Head index (single head)
 * @param pos Current position in sequence
 * @param attention_scores Attention scores for this head (length: pos+1)
 * @param head_size Dimension of each attention head (unused but kept for future use)
 */
void kv_cache_manager_update_head_sparsity(
    KVCacheManager *manager,
    int layer,
    int head,
    int pos,
    float *attention_scores,
    int head_size
);

/**
 * Mark tokens with protection flags
 * @param manager KV cache manager
 * @param layer Layer index
 * @param pos Current position
 * @param is_prompt Whether this is from prompt phase
 */
void kv_cache_manager_mark_token_protection(
    KVCacheManager *manager,
    int layer,
    int pos,
    int is_prompt
);

/**
 * Calculate importance weight for a layer based on sparsity
 * Higher sparsity = lower importance = more eviction candidates
 */
void kv_cache_manager_calculate_importance(
    KVCacheManager *manager,
    int layer
);

/**
 * Select tokens to evict for a given layer
 * Returns indices of tokens to evict
 */
int kv_cache_manager_select_eviction_targets(
    KVCacheManager *manager,
    int layer,
    int *eviction_indices
);

/**
 * Compact KV cache by removing selected tokens and shifting remaining ones
 */
void kv_cache_manager_compact(
    KVCacheManager *manager,
    int layer,
    int *eviction_indices,
    int num_evictions
);

/**
 * Reset state for new sequence
 */
void kv_cache_manager_reset(
    KVCacheManager *manager,
    int prompt_length
);

/* ========== Utility Functions ========== */

/**
 * Get current statistics for a layer
 */
LayerCachePolicy* kv_cache_manager_get_policy(
    KVCacheManager *manager,
    int layer
);

/**
 * Get sparsity statistics for a specific head
 */
AttentionHeadStat* kv_cache_manager_get_head_stat(
    KVCacheManager *manager,
    int layer,
    int head
);

/**
 * Get pointer to key cache for a specific layer
 * Returns pointer to key_cache[layer][0][0]
 */
float* kv_cache_manager_get_key_cache(
    KVCacheManager *manager,
    int layer
);

/**
 * Get pointer to value cache for a specific layer
 * Returns pointer to value_cache[layer][0][0]
 */
float* kv_cache_manager_get_value_cache(
    KVCacheManager *manager,
    int layer
);

/**
 * Advance position counter (call at end of each forward pass)
 */
void kv_cache_manager_advance_pos(
    KVCacheManager *manager
);

/**
 * Check if in prompt phase
 */
int kv_cache_manager_is_prompt_phase(
    KVCacheManager *manager
);

/**
 * Execute complete KV eviction policy workflow
 * Steps:
 * 1. Check if sequence exceeds threshold
 * 2. Calculate attention weights between current query and all historical keys
 * 3. Apply pooling smoothing to attention scores
 * 4. Select important KVs to keep
 * 5. Compress history KVs and concatenate with recent window
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param current_query Current query vector for attention calculation
 * @param historical_keys Historical keys (can be NULL if attention_scores already filled)
 */
void execute_kv_eviction_policy(
    KVCacheManager *manager,
    int layer,
    float *current_query,
    float *historical_keys
);

/**
 * Perform complete KV cache eviction for a layer if needed
 * Combines threshold adjustment, candidate selection, and compaction in one call
 * This is a convenience function to simplify the integration in forward()
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param current_pos Current position in sequence
 * @return Number of tokens evicted (0 if no eviction was needed)
 */
int kv_cache_manager_evict_if_needed(
    KVCacheManager *manager,
    int layer,
    int current_pos
);

/**
 * Perform KV cache eviction and finalization for prefill phase
 * Steps:
 * 1. Allocate temporary buffer for full prompt KV
 * 2. Calculate attention and select tokens to keep based on importance
 * 3. Compact selected KV tokens + recent window
 * 4. Copy result to final KV cache
 * 5. Free temporary buffer
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param kv_dim KV dimension
 * @param keep_tokens Number of tokens to keep after eviction
 * @param temp_key_cache Temporary key cache buffer (size: prompt_length * kv_dim)
 * @param temp_value_cache Temporary value cache buffer (size: prompt_length * kv_dim)
 * @return Final number of tokens kept (including window)
 */
int kv_cache_manager_prefill_with_eviction(
    KVCacheManager *manager,
    int layer,
    int kv_dim,
    int keep_tokens,
    float *temp_key_cache,
    float *temp_value_cache
);

/**
 * Expand KV cache for a specific layer during decode phase
 * Allocates larger buffers, copies existing KV data, updates pointers, and frees old memory
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param kv_dim KV dimension
 * @param expansion_size Number of tokens to add (typically 10)
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_expand_layer_kv(
    KVCacheManager *manager,
    int layer,
    int kv_dim,
    int expansion_size
);

/**
 * Expand KV cache for ALL layers simultaneously during decode phase
 * All layers expand by the same expansion_size (important for decode phase)
 * This is more efficient than calling expand_layer_kv() multiple times
 * as it performs a single memory reallocation with correct offset updates
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @param expansion_size Number of tokens to add to each layer (typically 50)
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_expand_all_layers_kv(
    KVCacheManager *manager,
    int kv_dim,
    int expansion_size
);

/**
 * Recalculate all layer_kv_offsets based on current allocated_capacity values
 * This must be called after eviction completes to ensure offsets match capacities
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 */
void kv_cache_manager_rebuild_offsets(KVCacheManager *manager, int kv_dim);

/**
 * Allocate KV cache for Branch 1: No compression
 * All layers use full prompt length capacity
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @param prompt_length Prompt length (capacity for all layers)
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_allocate_branch1(
    KVCacheManager *manager,
    int kv_dim,
    int prompt_length
);

/**
 * Allocate KV cache for Branch 3: PyramidKV compression
 * Each layer uses different capacity based on PyramidKV formula
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_allocate_branch3(
    KVCacheManager *manager,
    int kv_dim
);

/**
 * Allocate KV cache for Branch 3 with Sparsity-Guided Allocation (Scheme 2)
 * Each layer's capacity is determined by measured attention sparsity
 * instead of the fixed PyramidKV formula
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_allocate_branch3_adaptive(
    KVCacheManager *manager,
    int kv_dim
);

/**
 * PyramidKV compression strategy (Branch 3)
 * Each layer uses different capacity based on PyramidKV formula
 * Shallow layers keep more tokens, deep layers keep fewer
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @param prompt_length Original prompt length
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_pyramid_compression(
    KVCacheManager *manager,
    int kv_dim,
    int prompt_length
);

/* ========== Eviction Strategy Functions ========== */

/**
 * Compute attention weights between recent queries and all historical keys
 * Step 1 of eviction strategy
 */
void compute_attention_weights_for_eviction(
    float *query_states,
    float *key_states,
    int seq_len,
    int kv_dim,
    int window_size,
    float *attention_weights
);

/**
 * Apply avg_pool1d smoothing to attention weights
 * Step 2 of eviction strategy
 */
void apply_avg_pool1d_smoothing(
    float *raw_scores,
    int seq_len,
    int kernel_size,
    float *smoothed_scores
);

/**
 * Select top-K important tokens from history
 * Step 3 of eviction strategy
 */
void topk_select_tokens(
    float *importance_scores,
    int seq_len,
    int window_size,
    int max_keep,
    int *selected_indices,
    int *num_selected
);

/**
 * Gather selected KV tokens and concatenate with recent window
 * Step 4 of eviction strategy
 */
void gather_and_concatenate_kv(
    float *key_cache,
    float *value_cache,
    int seq_len,
    int kv_dim,
    int *selected_indices,
    int num_selected,
    float *output_key_cache,
    float *output_value_cache
);

/**
 * Complete eviction strategy: compute importance and select tokens to keep
 * Integrates all 4 steps of the eviction process
 */
int kv_cache_manager_apply_eviction_strategy(
    KVCacheManager *manager,
    int layer,
    float *query_states,
    int seq_len
);

/* ========== PyramidAlign: Decode Phase Selection ========== */

/**
 * Compute Layer Decay Factor (LDF) for a given layer
 * LDF = sqrt(max_capacity[l] / max_capacity_avg)
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @return Layer decay factor
 */
float compute_layer_decay_factor(
    KVCacheManager *manager,
    int layer
);

/**
 * Update accumulated attention weights for decode phase (H2O with LDF)
 * Called after softmax in forward pass for each head
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param head Head index
 * @param attention_scores Attention scores after softmax [max_att_pos+1]
 * @param max_att_pos Maximum attention position (tokens_in_use - 1)
 */
void update_accumulated_weights_decode(
    KVCacheManager *manager,
    int layer,
    int head,
    float *attention_scores,
    int max_att_pos
);

/**
 * Update accumulated attention weights for decode phase (H2O with time decay)
 * Called once per decode step per layer (after all heads computed).
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param layer_attention_scores Attention scores for all heads [n_heads][att_stride]
 * @param n_heads Number of attention heads
 * @param att_stride Stride between heads (typically transformer seq_len)
 * @param max_att_pos Maximum attention position (tokens_in_use - 1)
 */
void update_accumulated_weights_decode_step(
    KVCacheManager *manager,
    int layer,
    const float *layer_attention_scores,
    int n_heads,
    int att_stride,
    int max_att_pos
);

/**
 * Calculate token score for eviction selection
 * Score = α*accumulated_weight + β*recent_bonus + γ*protection_bonus - δ*layer_penalty
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param token_idx Token index
 * @param current_pos Current decode position
 * @return Token score (higher = keep, lower = evict)
 */
float calculate_token_score(
    KVCacheManager *manager,
    int layer,
    int token_idx,
    int current_pos
);

/**
 * Trigger layered eviction for a specific layer
 * Performs selection based on PyramidAlign strategy
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param kv_dim KV dimension
 * @return Number of tokens evicted (0 if no eviction)
 */
int trigger_layered_eviction(
    KVCacheManager *manager,
    int layer,
    int kv_dim
);

/**
 * Initialize PyramidAlign decode phase structures
 * Called during kv_cache_manager_init
 *
 * @param manager KV cache manager
 */
void pyramidalign_init(
    KVCacheManager *manager
);

/**
 * Free PyramidAlign decode phase structures
 * Called during kv_cache_manager_free
 *
 * @param manager KV cache manager
 */
void pyramidalign_free(
    KVCacheManager *manager
);

/**
 * Initialize token positions after prefill completes
 * Sets position[i] = i for all current tokens
 *
 * @param manager KV cache manager
 */
void pyramidalign_init_token_positions(
    KVCacheManager *manager
);

/* ========== Entropy-Guided KV Cache Allocation ========== */

/**
 * Calculate Shannon entropy of an attention distribution
 * H = -Σ p(i) * log2(p(i))
 *
 * @param attention_scores Attention distribution after softmax [seq_len]
 * @param seq_len Sequence length
 * @return Shannon entropy (unnormalized)
 */
float calculate_shannon_entropy(float *attention_scores, int seq_len);

/**
 * Update layer entropy statistics during prefill
 * Computes average entropy and aggregated attention scores across all heads
 *
 * @param policy Layer cache policy
 * @param layer_attention_scores Attention scores for all heads [n_heads][att_stride]
 * @param n_heads Number of attention heads
 * @param seq_len Current sequence position
 * @param att_stride Stride between heads in layer_attention_scores (typically transformer seq_len)
 */
void update_layer_entropy_statistics(
    LayerCachePolicy *policy,
    float *layer_attention_scores,
    int n_heads,
    int seq_len,
    int att_stride
);

/**
 * Get layer importance score based on entropy
 * Higher entropy = more diverse attention = needs more KV capacity
 *
 * @param policy Layer cache policy
 * @return Importance score (unnormalized)
 */
float get_layer_importance_score(LayerCachePolicy *policy);

/**
 * Allocate KV capacity for each layer based on attention entropy
 * After prefill completes, before decode starts
 *
 * @param manager KV cache manager
 * @param total_budget Total KV capacity budget (in tokens)
 */
void allocate_kv_capacity_by_entropy(KVCacheManager *manager, int total_budget);

/**
 * Select top-k important tokens for a layer based on aggregated attention scores
 * All heads share the same token set
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param k Number of tokens to keep
 */
void select_important_tokens_for_layer(KVCacheManager *manager, int layer, int k);

/* ========== SemanticPyramidKV Functions ========== */

/**
 * Compute adaptive cluster number for a layer
 * Formula: C_l = ⌈α·N·(H_l/H̄)⌉
 */
int compute_adaptive_num_clusters(
    float layer_entropy,
    float avg_entropy,
    int seq_len,
    float alpha,
    int min_cluster_size);

/**
 * K-means clustering using cosine distance
 */
int kmeans_clustering(
    float *key_vectors,
    int seq_len,
    int kv_dim,
    int num_clusters,
    int *cluster_assignments,
    float *cluster_centers,
    int max_iterations,
    float tolerance);

/**
 * Prefill phase: Complete clustering of all prompt tokens
 */
int prefill_clustering(
    KVCacheManager *manager,
    int layer,
    float *key_vectors,
    int kv_dim,
    int seq_len,
    float avg_entropy);

/**
 * Compute base pyramid budget for all layers
 * Formula: B_l^base = B · (L-l+1) / Σ_{i=1}^L i
 */
void compute_base_pyramid_budget(
    KVCacheManager *manager,
    int total_budget);

/**
 * Apply semantic complexity correction to budgets
 * Formula: B_l = ⌊B_l^base · (s_l / s̄) · γ_l⌋
 */
void apply_semantic_complexity_correction(KVCacheManager *manager);

/**
 * Two-stage semantic aware eviction
 * Stage 1: Cluster-level eviction
 * Stage 2: Intra-cluster token-level eviction
 */
int semantic_pyramid_eviction(
    KVCacheManager *manager,
    int layer,
    float *current_query,
    float *key_vectors,
    int kv_dim);

/**
 * Compute MLP complexity score from 4D features
 */
float mlp_compute_complexity_score(SemanticComplexityFeatures *features);

/* ========== Incremental Clustering (Decode Phase) ========== */

/**
 * Initialize incremental clustering for decode phase
 * Called once when entering decode phase (per layer)
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param window_size Size of sliding window for incremental clustering (default: 64)
 * @param window_nlist Number of clusters per incremental update (default: 8)
 * @return 0 on success, -1 on failure
 */
int semantic_pyramid_init_incremental_clustering(
    KVCacheManager *manager,
    int layer,
    int window_size,
    int window_nlist,
    int start_pos  // Current position at end of prefill (prompt length)
);

/**
 * Perform incremental clustering during decode phase
 * Called every window_size tokens to update clustering of recent tokens
 *
 * Key features:
 * - Only clusters the last window_size tokens
 * - Appends new clusters to existing cluster list (incremental)
 * - Preserves existing prefill clusters
 * - Updates token_to_cluster mapping for new tokens
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param key_vectors All historical key vectors [current_seq_len, kv_dim]
 * @param current_seq_len Total current sequence length
 * @param kv_dim KV dimension
 * @return Number of new clusters added, or -1 on failure
 */
int semantic_pyramid_incremental_clustering(
    KVCacheManager *manager,
    int layer,
    float *key_vectors,
    int current_seq_len,
    int kv_dim
);

/**
 * Check if incremental clustering should be triggered for a layer
 * Called at the end of each decode step
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param current_seq_len Current total sequence length
 * @return 1 if should trigger, 0 otherwise
 */
int should_trigger_incremental_clustering(
    KVCacheManager *manager,
    int layer,
    int current_seq_len
);

/**
 * Single-layer decode eviction with 95% attention coverage
 * Triggered during decode phase when tokens_in_use >= decode_eviction_trigger
 *
 * Strategy:
 * 1. Compute attention weights from recent queries to all keys
 * 2. Aggregate to get importance scores per token
 * 3. Apply avgpool smoothing
 * 4. Sort tokens by importance (descending)
 * 5. Find minimum tokens to cover 95% of total attention
 * 6. Apply constraints: min=window_size, max=max_capacity
 * 7. Compact cache to keep selected tokens
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param kv_dim KV dimension
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_single_layer_eviction(
    KVCacheManager *manager,
    int layer,
    int kv_dim
);

/**
 * Hybrid decode eviction: Long-term Semantic (clusters) + Sliding Window
 *
 * Keeps:
 *  - Sliding Window: last W tokens (hard keep)
 *  - Long-term Semantic: (B - W) tokens selected with cluster-aware scoring
 *
 * Also updates cluster centers by merging the aged-out window tokens into existing clusters.
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param kv_dim KV dimension
 * @param current_pos Current decode position (global token index)
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_hybrid_eviction(
    KVCacheManager *manager,
    int layer,
    int kv_dim,
    int current_pos
);

/**
 * Cluster-aware decode eviction using prefill clustering information
 * P0 optimization: Cluster-Center Attention for faster eviction
 *
 * Strategy:
 * 1. Compute attention from recent queries to cluster centers (O(W×C×D) instead of O(W×N×D))
 * 2. Allocate per-cluster quota based on cluster attention scores
 * 3. Within each cluster: fine-grained token selection by (distance_to_center + recency)
 * 4. Compact cache to keep selected tokens
 *
 * Speedup: ~25x faster than token-by-token attention (assuming C << N)
 *
 * @param manager KV cache manager
 * @param layer Layer index
 * @param kv_dim KV dimension
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_cluster_aware_eviction(
    KVCacheManager *manager,
    int layer,
    int kv_dim
);

#endif // KV_CACHE_MANAGER_H
