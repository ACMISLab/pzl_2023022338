#ifndef KV_CACHE_MANAGER_H
#define KV_CACHE_MANAGER_H

#include <stdint.h>
#include <stddef.h>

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

    // PyramidKV parameters for dynamic layer-wise KV cache allocation
    int max_capacity_prompt;         // Maximum capacity base value (default: 2048)
    int window_size;                 // Sliding window size (default: 64)
    int beta;                        // Pyramid steepness control (default: 20)
} EvictionGlobalConfig;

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
    float *temp_query_cache;     // Temporary query cache for last window_size queries (for compression)
    int query_cache_size;        // Current size of query cache (up to window_size)
    int use_temp_buffer;         // Flag: whether using temporary buffer (1) or final cache (0)
    int prefill_completed;       // Flag: prefill phase completed (1) or still in prefill (0)

    // Dynamic memory management for decode phase
    int allocated_capacity;      // Total allocated token capacity (including window)
} LayerCachePolicy;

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

    // PyramidKV calculation cache (computed once during init based on q_len)
    int pyramid_max_num;             // Maximum retention tokens (shallow layers)
    int pyramid_min_num;             // Minimum retention tokens (deep layers)
    int pyramid_step;                // Capacity step between adjacent layers
    int threshold_1;                 // First threshold = max_capacity_prompt (e.g., 2048)
    int threshold_2;                 // Second threshold = (max_capacity_prompt - window_size) * 2 (e.g., 3968)

    // Initialization state (for lazy initialization)
    int is_initialized;              // 0 = not initialized, 1 = initialized
} KVCacheManager;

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
 * Allocate KV cache for Branch 2: Light compression
 * All layers use the same fixed capacity: threshold_1
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_allocate_branch2(
    KVCacheManager *manager,
    int kv_dim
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
 * Light compression strategy (Branch 2)
 * All layers use the same fixed capacity: max_capacity_prompt
 * Compresses KV cache from temp buffers to final cache
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @param prompt_length Original prompt length
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_light_compression(
    KVCacheManager *manager,
    int kv_dim,
    int prompt_length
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

#endif // KV_CACHE_MANAGER_H
