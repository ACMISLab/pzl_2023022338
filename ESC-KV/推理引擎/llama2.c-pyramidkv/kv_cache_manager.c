#include "kv_cache_manager.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ========== Initialization ========== */

void kv_cache_manager_init(
    KVCacheManager *manager,
    int n_layers,
    int n_heads,
    int n_kv_heads,
    int seq_len,
    int kv_dim,
    int q_len)
{
    if (!manager) return;

    manager->n_layers = n_layers;
    manager->n_heads = n_heads;
    manager->n_kv_heads = n_kv_heads;
    manager->seq_len = seq_len;
    manager->kv_dim = kv_dim;
    manager->current_pos = 0;
    manager->prompt_length = 0;
    manager->is_prompt_phase = 1;

    // Initialize default PyramidKV parameters
    // These can be overridden with kv_cache_manager_set_config
    manager->config.max_capacity_prompt = 1024;
    manager->config.window_size = 64;
    manager->config.beta = 20;

    // Allocate per-layer policies first to determine per-layer sizes
    manager->policies = (LayerCachePolicy *)malloc(n_layers * sizeof(LayerCachePolicy));
    manager->head_stats = (AttentionHeadStat *)malloc(n_layers * n_kv_heads * sizeof(AttentionHeadStat));
    manager->workspace = (LayerEvictionWorkspace *)malloc(n_layers * sizeof(LayerEvictionWorkspace));
    manager->layer_kv_offsets = (int *)malloc(n_layers * sizeof(int));

    if (!manager->policies || !manager->head_stats || !manager->workspace || !manager->layer_kv_offsets) {
        fprintf(stderr, "Failed to allocate KV cache manager memory\n");
        exit(EXIT_FAILURE);
    }

    // Calculate PyramidKV parameters based on input length
    // Reference: pyramidkv_utils.py formula
    // Step 1: Calculate min_num (minimum tokens to keep in deep layers)
    int M = manager->config.max_capacity_prompt;  // 2048
    int W = manager->config.window_size;          // 64
    int beta = manager->config.beta;              // 20

    int min_num = (M - W) / beta;  // (2048-64)/20 = 99

    // Step 2: Calculate max_num (maximum tokens to keep in shallow layers)
    int max_num = (M - W) * 2 - min_num;  // (2048-64)*2 - 99 = 3869

    // Step 3: Dynamic adjustment based on input sequence length
    // Trigger condition: if calculated max_num >= q_len - window_size
    // This means the theoretical max capacity exceeds the actual input length
    if (max_num >= q_len - W) {
        // Dynamic adjustment needed: reduce parameters proportionally
        // Update max_num to match input length constraint
        max_num = q_len - W;

        // Recalculate min_num based on original formula but adapted for new max_num
        // min_num = (max_capacity_prompt - window_size) * 2 - max_num
        min_num = (M - W) * 2 - max_num;

        // Ensure min_num is positive
        if (min_num < 1) {
            min_num = 1;
        }

        // Ensure max_num >= min_num after adjustment
        if (max_num < min_num) {
            max_num = min_num;
        }
    }

    // Step 4: Calculate step size between layers
    // steps = (max_num - min_num) / (num_layers - 1)
    int steps = (max_num - min_num) / (n_layers - 1);
    if (steps < 1) steps = 1;  // Ensure at least 1

    // Cache these values for per-layer calculations
    manager->pyramid_max_num = max_num;
    manager->pyramid_min_num = min_num;
    manager->pyramid_step = steps;

    // Calculate thresholds for adaptive compression
    manager->threshold_1 = M;                    // max_capacity_prompt (2048)
    manager->threshold_2 = (M - W) * 2;          // (2048 - 64) * 2 = 3968

    // ========== DO NOT ALLOCATE KV CACHE YET ==========
    // KV cache allocation will be done later based on compression mode
    // Only initialize pointers to NULL
    manager->key_cache = NULL;
    manager->value_cache = NULL;

    // Initialize per-layer data with PyramidKV capacities (only metadata, no cache allocation)
    for (int l = 0; l < n_layers; l++) {
        LayerCachePolicy *policy = &manager->policies[l];
        policy->sparsity_score = 0.0f;
        policy->prev_sparsity_score = 0.0f;

        // Calculate PyramidKV capacity for this layer
        int layer_capacity = max_num - l * steps;
        if (layer_capacity < min_num) layer_capacity = min_num;
        if (layer_capacity < 1) layer_capacity = 1;

        // max_capacity is without window; final KV length will be capacity + window
        policy->max_capacity = layer_capacity;
        policy->tokens_in_use = 0;
        policy->importance_weight = 1.0f;
        policy->n_heads = n_kv_heads;
        policy->use_temp_buffer = 0;
        policy->prefill_completed = 0;

        // Initialize allocated capacity for decode phase
        int final_kv_length = layer_capacity + W;
        policy->allocated_capacity = final_kv_length;

        // For PyramidKV, base_threshold is the same as max_capacity (no fixed ratio needed)
        policy->base_threshold = layer_capacity;
        policy->current_threshold = policy->base_threshold;

        // Allocate head weights
        policy->head_weights = (float *)calloc(n_kv_heads, sizeof(float));
        for (int h = 0; h < n_kv_heads; h++) {
            policy->head_weights[h] = 1.0f / n_kv_heads;  // Equal weights initially
        }

        // Initialize pooling and window parameters
        policy->window_size = W;  // Window size from PyramidKV config
        policy->sequence_length = 0;

        // Set layer-specific pooling parameters based on layer position
        int threshold_third = n_layers / 3;
        if (l < threshold_third) {
            // Bottom layers: keep more historical information
            policy->pooling_alpha = 0.8f;  // More weight on original attention scores
            policy->pooling_beta = 0.95f;  // Slower decay of position importance
        } else if (l < 2 * threshold_third) {
            // Middle layers: balanced approach
            policy->pooling_alpha = 0.6f;
            policy->pooling_beta = 0.9f;
        } else {
            // Top layers: prioritize recent tokens
            policy->pooling_alpha = 0.4f;  // More weight on position decay
            policy->pooling_beta = 0.85f;  // Faster decay of position importance
        }

        // Initialize temporary buffer pointers to NULL (will allocate in branches)
        policy->temp_key_cache = NULL;
        policy->temp_value_cache = NULL;

        // Allocate attention scores and token indices arrays
        // Size should be large enough for temporary storage during attention computation
        int max_seq_len = layer_capacity + W;
        policy->attention_scores = (float *)calloc(max_seq_len, sizeof(float));
        policy->token_indices = (int *)calloc(max_seq_len, sizeof(int));

        if (!policy->attention_scores || !policy->token_indices) {
            fprintf(stderr, "Failed to allocate attention scores/indices for layer %d\n", l);
            exit(EXIT_FAILURE);
        }

        // Initialize workspace with layer-specific size (using calloc to zero-initialize)
        int workspace_size = layer_capacity + W;
        manager->workspace[l].tokens = (TokenAttentionMeta *)calloc(workspace_size, sizeof(TokenAttentionMeta));
        manager->workspace[l].sorted_indices = (int *)calloc(workspace_size, sizeof(int));
        manager->workspace[l].required_evictions = 0;

        if (!manager->workspace[l].tokens || !manager->workspace[l].sorted_indices) {
            fprintf(stderr, "Failed to allocate workspace for layer %d\n", l);
            exit(EXIT_FAILURE);
        }
    }

    // Initialize head statistics
    for (int l = 0; l < n_layers; l++) {
        for (int h = 0; h < n_kv_heads; h++) {
            AttentionHeadStat *stat = &manager->head_stats[l * n_kv_heads + h];
            stat->nonzero_ratio = 1.0f;
            stat->rolling_avg = 1.0f;
        }
    }

    // Set default config
    // For PyramidKV: use max_num as base for recent token keeping
    int recent_token_keep = max_num / 4;  // Keep 1/4 of max as recent window
    if (recent_token_keep < W) recent_token_keep = W;  // At least window size
    kv_cache_manager_set_config(manager, recent_token_keep, 2, 0.8f, 0.1f);
}


void kv_cache_manager_set_config(
    KVCacheManager *manager,
    int recent_token_keep,
    int cross_layer_protect_layers,
    float cross_layer_percentile,
    float low_attention_ratio)
{
    if (!manager) return;

    manager->config.recent_token_keep = recent_token_keep;
    manager->config.cross_layer_protect_layers = cross_layer_protect_layers;
    manager->config.cross_layer_percentile = cross_layer_percentile;
    manager->config.low_attention_ratio = low_attention_ratio;
}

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
    int token_pos)
{
    if (attention_score < 0.0f) attention_score = 0.0f;
    if (min_head_score < 0.0f) min_head_score = 0.0f;

    // Base score: average of two attention factors
    // High scores = keep, Low scores = evict
    float base_score = (attention_score + min_head_score) / 2.0f;

    // ========== 方案 D：加入位置衰减（推荐优化）==========
    // 最近的 token 应该被保留（距离当前位置越远越容易淘汰）
    float position_weight = 1.0f;

    if (current_pos > 0) {
        // 计算 token 与当前位置的距离
        int distance = current_pos - token_pos;

        // 距离越远，权重越低
        // 距离 = 0（当前token）→ weight = 1.0
        // 距离 = current_pos（最早token）→ weight = 0.0
        position_weight = 1.0f - (float)distance / (float)current_pos;

        // 保证最小权重，防止极端情况
        if (position_weight < 0.1f) {
            position_weight = 0.1f;
        }
    }

    // 应用位置权重
    float score = base_score * position_weight;

    return score;
}

/**
 * Compute weighted attention considering head sparsity
 * Lower sparsity (smaller head_weight) → higher contribution weight
 *
 * @param att_scores Attention scores for this token across all heads
 * @param head_weights Per-head importance weights (0.5-1.0)
 * @param n_heads Number of heads
 * @return Weighted attention score
 */
/**
 * Calculate attention weights between query and all historical keys
 * Computes dot-product attention and applies softmax normalization
 */
void calculate_attention_weights(
    float *query,
    float *keys,
    int num_keys,
    int kv_dim,
    float *scores)
{
    if (!query || !keys || !scores || num_keys <= 0 || kv_dim <= 0) return;

    // Compute dot-product attention for each key
    float max_score = -1e9f;
    for (int i = 0; i < num_keys; i++) {
        float score = 0.0f;
        // Dot product: query · key[i]
        for (int d = 0; d < kv_dim; d++) {
            score += query[d] * keys[i * kv_dim + d];
        }
        // Apply scaling factor
        score = score / sqrtf((float)kv_dim);

        if (score > max_score) {
            max_score = score;
        }
        scores[i] = score;
    }

    // Apply softmax for numerical stability
    float sum = 0.0f;
    for (int i = 0; i < num_keys; i++) {
        scores[i] = expf(scores[i] - max_score);
        sum += scores[i];
    }

    // Normalize probabilities
    if (sum > 1e-9f) {
        for (int i = 0; i < num_keys; i++) {
            scores[i] /= sum;
        }
    }
}

float kv_cache_manager_compute_weighted_attention(
    float *att_scores,
    float *head_weights,
    int n_heads)
{
    if (!att_scores || !head_weights || n_heads <= 0) return 0.0f;

    float weighted_sum = 0.0f;

    for (int h = 0; h < n_heads; h++) {
        // Inverse weighting: sparse heads (low head_weight) get higher weight
        // head_weight range: [0.5, 1.0]
        // inverse_weight range: [1.0, 1.5]
        float inverse_weight = 2.0f - head_weights[h];

        weighted_sum += att_scores[h] * inverse_weight;
    }

    return weighted_sum / n_heads;
}

// Forward declaration
void apply_pooling_smoothing(
    LayerCachePolicy *policy,
    float *raw_scores,
    int num_tokens,
    float *smoothed_scores);

/**
 * Complete eviction policy workflow
 * Steps:
 * 1. Check if sequence exceeds threshold
 * 2. Calculate attention weights between current query and all historical keys
 * 3. Apply pooling smoothing to attention scores
 * 4. Select important KVs to keep
 * 5. Compress history KVs and concatenate with recent window
 */
void execute_kv_eviction_policy(
    KVCacheManager *manager,
    int layer,
    float *current_query,
    float *historical_keys)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return;

    LayerCachePolicy *policy = &manager->policies[layer];
    int kv_dim = manager->kv_dim;

    // 步骤 1：检查是否超过最大容量
    // 只有当 tokens_in_use >= max_capacity 时才需要淘汰
    if (policy->tokens_in_use < policy->max_capacity) {
        return;  // 还未达到最大容量，无需淘汰
    }

    // 步骤 2：计算最近 query 与所有历史 key 的注意力权重
    if (!policy->attention_scores) {
        return;  // 未分配注意力分数数组
    }

    // 使用已有的计算好的注意力分数（来自forward中的注意力计算）
    // 或者在这里重新计算（如果 historical_keys 提供了）
    // calculate_attention_weights(current_query, historical_keys,
    //                            policy->tokens_in_use, kv_dim,
    //                            policy->attention_scores);

    // 步骤 3：应用池化操作平滑注意力分数
    float smoothed_scores[policy->tokens_in_use];
    apply_pooling_smoothing(policy, policy->attention_scores,
                           policy->tokens_in_use, smoothed_scores);

    // 步骤 4：选择最重要的 KV 对
    // 分成两部分：
    //   - Part A: 最近的 window_size 个 token（始终保留）
    //   - Part B: 历史 token 中选择最重要的

    int window_start = policy->tokens_in_use - policy->window_size;
    if (window_start < 0) {
        window_start = 0;
    }

    // 计算需要从历史中保留多少个 token
    // 总容量 = 历史保留数 + 窗口大小
    // 历史保留数 = max_capacity - window_size
    int history_size = window_start;  // 历史部分的 token 数
    int keep_from_history = policy->max_capacity - policy->window_size;

    // 确保不超过历史实际数量
    if (keep_from_history > history_size) {
        keep_from_history = history_size;
    }

    // 确保至少保留一个（如果有的话）
    if (history_size > 0 && keep_from_history == 0) {
        keep_from_history = 1;
    }

    // 从历史中选择分数最高的 token
    int history_candidates[history_size];
    float history_scores[history_size];
    int num_history = 0;

    for (int t = 0; t < window_start; t++) {
        history_candidates[num_history] = t;
        history_scores[num_history] = smoothed_scores[t];
        num_history++;
    }

    // 排序：保留分数最高的 token（降序）
    for (int i = 0; i < num_history - 1; i++) {
        for (int j = i + 1; j < num_history; j++) {
            if (history_scores[j] > history_scores[i]) {
                // 交换索引
                int tmp_idx = history_candidates[i];
                history_candidates[i] = history_candidates[j];
                history_candidates[j] = tmp_idx;
                // 交换分数
                float tmp_score = history_scores[i];
                history_scores[i] = history_scores[j];
                history_scores[j] = tmp_score;
            }
        }
    }

    // 步骤 5：压缩历史 KV 并与最近窗口拼接
    // 需要重新排列 KV 缓存：
    //   新顺序 = [保留的历史 KV] + [最近窗口的 KV]

    int loff = manager->layer_kv_offsets[layer];
    float *layer_keys = manager->key_cache + loff;
    float *layer_values = manager->value_cache + loff;

    // 临时缓存用于重新排列
    float *temp_keys = (float *)malloc(policy->tokens_in_use * kv_dim * sizeof(float));
    float *temp_values = (float *)malloc(policy->tokens_in_use * kv_dim * sizeof(float));

    if (!temp_keys || !temp_values) {
        if (temp_keys) free(temp_keys);
        if (temp_values) free(temp_values);
        return;
    }

    int new_pos = 0;

    // 首先复制保留的历史 token
    for (int i = 0; i < keep_from_history && i < num_history; i++) {
        int old_idx = history_candidates[i];
        memcpy(temp_keys + new_pos * kv_dim,
               layer_keys + old_idx * kv_dim,
               kv_dim * sizeof(float));
        memcpy(temp_values + new_pos * kv_dim,
               layer_values + old_idx * kv_dim,
               kv_dim * sizeof(float));
        new_pos++;
    }

    // 然后复制最近窗口的 token
    for (int t = window_start; t < policy->tokens_in_use; t++) {
        memcpy(temp_keys + new_pos * kv_dim,
               layer_keys + t * kv_dim,
               kv_dim * sizeof(float));
        memcpy(temp_values + new_pos * kv_dim,
               layer_values + t * kv_dim,
               kv_dim * sizeof(float));
        new_pos++;
    }

    // 将临时缓存复制回原位置
    memcpy(layer_keys, temp_keys, new_pos * kv_dim * sizeof(float));
    memcpy(layer_values, temp_values, new_pos * kv_dim * sizeof(float));

    // 更新 token 计数和序列长度
    policy->tokens_in_use = new_pos;
    policy->sequence_length = new_pos;

    // 清理临时缓存
    free(temp_keys);
    free(temp_values);
}

/**
 * Apply pooling smoothing to attention scores
 * Combines attention weights with position decay to determine token importance
 */
void apply_pooling_smoothing(
    LayerCachePolicy *policy,
    float *raw_scores,
    int num_tokens,
    float *smoothed_scores)
{
    if (!policy || !raw_scores || !smoothed_scores || num_tokens <= 0) return;

    float alpha = policy->pooling_alpha;
    float beta = policy->pooling_beta;

    for (int i = 0; i < num_tokens; i++) {
        // Calculate position decay weight (exponential decay from end)
        float distance_factor = powf(beta, (float)(num_tokens - 1 - i));

        // Combine raw attention score with position decay
        // alpha controls the balance:
        // - Higher alpha: weight on raw attention scores (especially for bottom layers)
        // - Lower alpha: weight on position decay (especially for top layers)
        smoothed_scores[i] = alpha * raw_scores[i] + (1.0f - alpha) * distance_factor;

        // Protect tokens in recent window - give them maximum importance
        if (i >= num_tokens - policy->window_size) {
            smoothed_scores[i] = 1.0f;  // Maximum importance for recent tokens
        }
    }
}

/**
 * Adjust layer threshold dynamically based on sparsity trend
 * Called when eviction is needed, before selecting candidates
 */
void kv_cache_manager_adjust_threshold(
    KVCacheManager *manager,
    int layer)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) {
        return;
    }

    LayerCachePolicy *policy = &manager->policies[layer];

    // Calculate sparsity change
    float sparsity_delta = policy->sparsity_score - policy->prev_sparsity_score;

    // Update previous sparsity for next iteration
    policy->prev_sparsity_score = policy->sparsity_score;

    // Adjust threshold based on sparsity trend
    float adjustment_factor = 1.0f;

    if (sparsity_delta > 0.01f) {
        // Becoming more sparse (less attention needed)
        // Increase retention ratio by 5% (more aggressive eviction)
        adjustment_factor = 0.95f;  // Reduce threshold = evict more
    } else if (sparsity_delta < -0.01f) {
        // Becoming more dense (more attention needed)
        // Decrease retention ratio by 5% (keep more tokens)
        adjustment_factor = 1.05f;  // Increase threshold = evict less
    }

    // Apply adjustment
    policy->current_threshold = (int)(policy->base_threshold * adjustment_factor);

    // Clamp to valid range [1, seq_len]
    if (policy->current_threshold < 1) {
        policy->current_threshold = 1;
    }
    if (policy->current_threshold > manager->seq_len) {
        policy->current_threshold = manager->seq_len;
    }
}

void kv_cache_manager_reinit(
    KVCacheManager *manager,
    int q_len)
{
    if (!manager) return;

    // Free existing allocations
    kv_cache_manager_free(manager);

    // Reinitialize with new q_len
    // Preserve basic configuration
    int n_layers = manager->n_layers;
    int n_heads = manager->n_heads;
    int n_kv_heads = manager->n_kv_heads;
    int seq_len = manager->seq_len;
    int kv_dim = manager->kv_dim;

    // Call init again with actual input length
    kv_cache_manager_init(manager, n_layers, n_heads, n_kv_heads, seq_len, kv_dim, q_len);
}

void kv_cache_manager_free(KVCacheManager *manager)
{
    if (!manager) return;

    int n_layers = manager->n_layers;

    // Free per-layer policies (must do this before freeing workspace)
    if (manager->policies) {
        for (int l = 0; l < n_layers; l++) {
            if (manager->policies[l].head_weights) {
                free(manager->policies[l].head_weights);
                manager->policies[l].head_weights = NULL;
            }
            if (manager->policies[l].attention_scores) {
                free(manager->policies[l].attention_scores);
                manager->policies[l].attention_scores = NULL;
            }
            if (manager->policies[l].token_indices) {
                free(manager->policies[l].token_indices);
                manager->policies[l].token_indices = NULL;
            }
        }
        free(manager->policies);
        manager->policies = NULL;
    }

    // Free workspace
    if (manager->workspace) {
        for (int l = 0; l < n_layers; l++) {
            if (manager->workspace[l].tokens) {
                free(manager->workspace[l].tokens);
                manager->workspace[l].tokens = NULL;
            }
            if (manager->workspace[l].sorted_indices) {
                free(manager->workspace[l].sorted_indices);
                manager->workspace[l].sorted_indices = NULL;
            }
        }
        free(manager->workspace);
        manager->workspace = NULL;
    }

    // Free head statistics
    if (manager->head_stats) {
        free(manager->head_stats);
        manager->head_stats = NULL;
    }

    // Free per-layer offsets
    if (manager->layer_kv_offsets) {
        free(manager->layer_kv_offsets);
        manager->layer_kv_offsets = NULL;
    }

    // Free KV cache memory last
    if (manager->key_cache) {
        free(manager->key_cache);
        manager->key_cache = NULL;
    }

    if (manager->value_cache) {
        free(manager->value_cache);
        manager->value_cache = NULL;
    }

    // Only memset fields that are safe to memset
    // Do NOT memset the whole structure as it may contain garbage
    manager->n_layers = 0;
    manager->n_heads = 0;
    manager->n_kv_heads = 0;
    manager->seq_len = 0;
    manager->kv_dim = 0;
    manager->current_pos = 0;
    manager->prompt_length = 0;
    manager->is_prompt_phase = 0;
}

/* ========== Sparsity Statistics ========== */

void kv_cache_manager_update_head_sparsity(
    KVCacheManager *manager,
    int layer,
    int head,
    int pos,
    float *attention_scores,
    int head_size)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return;

    // 单头版本：attention_scores 仅包含当前 head 的 pos+1 个得分
    float *head_att = attention_scores;

    // Count non-zero attention values (with threshold to avoid numerical noise)
    int nonzero_count = 0;
    float threshold = 1e-6f;
    for (int t = 0; t <= pos; t++) {
        if (head_att[t] > threshold) {
            nonzero_count++;
        }
    }

    // Calculate non-zero ratio
    float nonzero_ratio = (float)nonzero_count / (float)(pos + 1);

    // Get the corresponding KV head (may be shared across query heads)
    int kv_head = head / (manager->n_heads / manager->n_kv_heads);
    if (kv_head >= manager->n_kv_heads) kv_head = manager->n_kv_heads - 1;

    AttentionHeadStat *stat = &manager->head_stats[layer * manager->n_kv_heads + kv_head];

    // Update with exponential moving average
    float alpha = 0.1f;  // Smoothing factor
    stat->rolling_avg = alpha * nonzero_ratio + (1.0f - alpha) * stat->rolling_avg;
    stat->nonzero_ratio = nonzero_ratio;

    // Update layer-level sparsity as average of all heads
    float total_sparsity = 0.0f;
    for (int k = 0; k < manager->n_kv_heads; k++) {
        total_sparsity += manager->head_stats[layer * manager->n_kv_heads + k].rolling_avg;
    }
    manager->policies[layer].sparsity_score = total_sparsity / manager->n_kv_heads;

    // Update head weight based on non-zero ratio
    // Lower sparsity (fewer non-zero values) = lower head weight = lower priority
    manager->policies[layer].head_weights[kv_head] =
        0.5f + 0.5f * nonzero_ratio;  // Range [0.5, 1.0]
}

/* ========== Token Protection ========== */

void kv_cache_manager_mark_token_protection(
    KVCacheManager *manager,
    int layer,
    int pos,
    int is_prompt)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return;

    LayerEvictionWorkspace *ws = &manager->workspace[layer];
    LayerCachePolicy *policy = &manager->policies[layer];

    // Use tokens_in_use as the actual position in workspace (after evictions)
    int workspace_pos = policy->tokens_in_use;
    if (workspace_pos >= policy->max_capacity) {
        // Already at capacity
        return;
    }

    TokenAttentionMeta *token_meta = &ws->tokens[workspace_pos];
    token_meta->token_id = workspace_pos;
    token_meta->position = workspace_pos;
    token_meta->flags.is_prompt = is_prompt ? 1 : 0;

    // Mark recent tokens
    int recent_window = manager->config.recent_token_keep;
    token_meta->flags.is_recent = (workspace_pos >= manager->current_pos - recent_window) ? 1 : 0;

    // Mark cross-layer protection
    // Tokens in early layers should be protected more aggressively
    token_meta->flags.cross_layer =
        (layer < manager->config.cross_layer_protect_layers) ? 1 : 0;
}

/* ========== Importance Calculation ========== */

void kv_cache_manager_calculate_importance(
    KVCacheManager *manager,
    int layer)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return;

    LayerCachePolicy *policy = &manager->policies[layer];

    // Calculate importance based on sparsity
    // Higher sparsity (more non-zero attention) = higher importance
    float sparsity = policy->sparsity_score;

    // Importance weight: inverse relationship with sparsity
    // Sparse heads are less important (can evict their KV more aggressively)
    // Dense heads are more important (should preserve their KV)
    policy->importance_weight = 0.5f + 0.5f * sparsity;  // Range [0.5, 1.5]

    // Note: max_capacity is fixed per layer, not adjusted dynamically
    // Eviction is controlled by current_threshold instead
}

/* ========== Eviction Candidate Selection ========== */

// Comparison function for sorting tokens by eviction priority
static int compare_eviction_priority(const void *a, const void *b, void *context)
{
    TokenAttentionMeta *meta_a = (TokenAttentionMeta *)a;
    TokenAttentionMeta *meta_b = (TokenAttentionMeta *)b;

    // Priority order:
    // 1. Protected tokens (is_prompt, is_recent, cross_layer) - never evict
    // 2. Tokens with higher attention scores - keep
    // 3. Tokens with higher minimum head scores - keep

    // Check protection flags
    int protection_a = meta_a->flags.is_prompt + meta_a->flags.is_recent +
                       meta_a->flags.cross_layer;
    int protection_b = meta_b->flags.is_prompt + meta_b->flags.is_recent +
                       meta_b->flags.cross_layer;

    if (protection_a != protection_b) {
        // Higher protection = evict later (return > 0)
        return protection_b - protection_a;
    }

    // Compare by attention score (higher score = keep longer)
    if (meta_a->attention_score != meta_b->attention_score) {
        return (meta_a->attention_score < meta_b->attention_score) ? -1 : 1;
    }

    // Fallback: compare by minimum head score
    if (meta_a->min_head_score != meta_b->min_head_score) {
        return (meta_a->min_head_score < meta_b->min_head_score) ? -1 : 1;
    }

    // Fallback: compare by position (earlier tokens = evict first)
    return meta_a->position - meta_b->position;
}

int kv_cache_manager_select_eviction_targets(
    KVCacheManager *manager,
    int layer,
    int *eviction_indices)
{
    if (!manager || !eviction_indices) return 0;
    if (layer < 0 || layer >= manager->n_layers) return 0;

    LayerCachePolicy *policy = &manager->policies[layer];
    LayerEvictionWorkspace *ws = &manager->workspace[layer];

    // 计算需要淘汰的 token 数
    int required_evictions = policy->tokens_in_use - policy->current_threshold;

    if (required_evictions <= 0) {
        return 0;  // 不需要淘汰
    }

    // 确保不会超过实际可淘汰数
    if (required_evictions > policy->tokens_in_use) {
        required_evictions = policy->tokens_in_use;
    }

    // 步骤 1：如果 attention_scores 为空，使用原有的计算方法
    int num_candidates = 0;
    int candidates[policy->tokens_in_use];
    float candidate_scores[policy->tokens_in_use];

    // 检查是否有注意力分数可用（新的池化方法）
    int use_pooling = (policy->attention_scores != NULL && policy->tokens_in_use > 0);

    if (use_pooling) {
        // 使用新的池化方法：基于平滑的注意力分数和窗口保留策略
        float smoothed_scores[policy->tokens_in_use];
        apply_pooling_smoothing(policy, policy->attention_scores, policy->tokens_in_use, smoothed_scores);

        for (int t = 0; t < policy->tokens_in_use; t++) {
            // 检查 token 是否在保护窗口内
            int distance_from_end = policy->tokens_in_use - 1 - t;
            int in_recent_window = (distance_from_end < policy->window_size);

            // 最近窗口的 token 不能淘汰
            if (in_recent_window) {
                continue;
            }

            // 使用平滑后的分数作为淘汰分数
            candidates[num_candidates] = t;
            candidate_scores[num_candidates] = smoothed_scores[t];
            num_candidates++;
        }
    } else {
        // 回退到原有方法：使用位置衰减和注意力分数
        for (int t = 0; t < policy->tokens_in_use; t++) {
            TokenAttentionMeta *meta = &ws->tokens[t];

            // 跳过受保护的 token（prompt、recent、cross_layer）
            if (meta->flags.is_prompt || meta->flags.is_recent || meta->flags.cross_layer) {
                continue;
            }

            // 计算该 token 的最终淘汰评分
            float score = kv_cache_manager_compute_token_score(
                meta->attention_score,
                meta->min_head_score,
                manager->current_pos,
                t
            );

            candidates[num_candidates] = t;
            candidate_scores[num_candidates] = score;
            meta->eviction_score = score;
            num_candidates++;
        }
    }

    // 步骤 2：处理边界情况
    if (num_candidates == 0) {
        // 没有可淘汰的 token（都被保护或在窗口内）
        if (required_evictions > 0 && policy->tokens_in_use > policy->window_size) {
            // 作为最后手段，强制淘汰窗口外最早的 token
            int forced_eviction_pos = policy->window_size;
            if (forced_eviction_pos < policy->tokens_in_use) {
                eviction_indices[0] = forced_eviction_pos;
                return 1;
            }
        }
        return 0;
    }

    if (num_candidates < required_evictions) {
        // 可淘汰候选不足，淘汰全部
        for (int i = 0; i < num_candidates; i++) {
            eviction_indices[i] = candidates[i];
        }
        return num_candidates;
    }

    // 步骤 3：对候选按评分排序（冒泡排序，分数越低越先淘汰）
    for (int i = 0; i < num_candidates - 1; i++) {
        for (int j = i + 1; j < num_candidates; j++) {
            if (candidate_scores[j] < candidate_scores[i]) {
                // 交换索引
                int tmp_idx = candidates[i];
                candidates[i] = candidates[j];
                candidates[j] = tmp_idx;
                // 交换评分
                float tmp_score = candidate_scores[i];
                candidate_scores[i] = candidate_scores[j];
                candidate_scores[j] = tmp_score;
            }
        }
    }

    // 步骤 4：选择评分最低的 required_evictions 个 token
    for (int i = 0; i < required_evictions && i < num_candidates; i++) {
        eviction_indices[i] = candidates[i];
    }

    return required_evictions;
}

/* ========== Cache Compaction ========== */

void kv_cache_manager_compact(
    KVCacheManager *manager,
    int layer,
    int *eviction_indices,
    int num_evictions)
{
    if (!manager || !eviction_indices || num_evictions <= 0) return;
    if (layer < 0 || layer >= manager->n_layers) return;

    LayerCachePolicy *policy = &manager->policies[layer];
    LayerEvictionWorkspace *ws = &manager->workspace[layer];

    // For KV cache compaction, we need to shift remaining KVs
    // Create a mapping of old positions to new positions
    int *position_map = (int *)malloc(policy->tokens_in_use * sizeof(int));
    if (!position_map) return;

    int new_pos = 0;
    int eviction_idx = 0;

    // Build position mapping, skipping evicted tokens
    for (int t = 0; t < policy->tokens_in_use; t++) {
        int is_evicted = 0;

        // Check if this position is in eviction list
        for (int e = 0; e < num_evictions; e++) {
            if (eviction_indices[e] == t) {
                is_evicted = 1;
                break;
            }
        }

        if (!is_evicted) {
            position_map[t] = new_pos++;
        } else {
            position_map[t] = -1;  // Mark as evicted
        }
    }

    // Perform actual memory movement in KV cache using per-layer offset
    int loff = manager->layer_kv_offsets[layer];
    float *key_row_dst = manager->key_cache + loff;
    float *value_row_dst = manager->value_cache + loff;
    float *key_row_src = manager->key_cache + loff;
    float *value_row_src = manager->value_cache + loff;

    // Shift KV values left (removing evicted tokens)
    for (int t = 0; t < policy->tokens_in_use; t++) {
        if (position_map[t] != -1) {
            int new_idx = position_map[t];
            if (new_idx != t) {
                // Copy from position t to position new_idx in KV cache
                memcpy(
                    key_row_dst + new_idx * manager->kv_dim,
                    key_row_src + t * manager->kv_dim,
                    manager->kv_dim * sizeof(float)
                );
                memcpy(
                    value_row_dst + new_idx * manager->kv_dim,
                    value_row_src + t * manager->kv_dim,
                    manager->kv_dim * sizeof(float)
                );

                // Also move token metadata in workspace
                ws->tokens[new_idx] = ws->tokens[t];
                ws->tokens[new_idx].token_id = new_idx;
                ws->tokens[new_idx].position = new_idx;
            }
        }
    }

    // Clear evicted positions in workspace
    for (int t = new_pos; t < policy->tokens_in_use; t++) {
        memset(&ws->tokens[t], 0, sizeof(TokenAttentionMeta));
    }

    // Update tokens_in_use and sync sequence_length
    policy->tokens_in_use = new_pos;
    policy->sequence_length = new_pos;  // Keep in sync with tokens_in_use

    free(position_map);
}

/**
 * Update compressed KV cache with new values
 * Called after eviction to update the KV cache with compressed values
 */
void update_compressed_kv_cache(
    KVCacheManager *manager,
    int layer,
    float *compressed_keys,
    float *compressed_values,
    int *retained_indices,
    int num_retained)
{
    if (!manager || !compressed_keys || !compressed_values) return;
    if (layer < 0 || layer >= manager->n_layers) return;
    if (num_retained <= 0) return;

    LayerCachePolicy *policy = &manager->policies[layer];
    int loff = manager->layer_kv_offsets[layer];

    float *layer_keys = manager->key_cache + loff;
    float *layer_values = manager->value_cache + loff;

    // Rearrange KV cache: copy retained keys and values to new positions
    for (int i = 0; i < num_retained; i++) {
        if (retained_indices == NULL) {
            // If no indices provided, assume sequential update
            memcpy(
                layer_keys + i * manager->kv_dim,
                compressed_keys + i * manager->kv_dim,
                manager->kv_dim * sizeof(float)
            );
            memcpy(
                layer_values + i * manager->kv_dim,
                compressed_values + i * manager->kv_dim,
                manager->kv_dim * sizeof(float)
            );
        } else {
            // Copy from retained indices
            int src_idx = retained_indices[i];
            memcpy(
                layer_keys + i * manager->kv_dim,
                compressed_keys + src_idx * manager->kv_dim,
                manager->kv_dim * sizeof(float)
            );
            memcpy(
                layer_values + i * manager->kv_dim,
                compressed_values + src_idx * manager->kv_dim,
                manager->kv_dim * sizeof(float)
            );
        }
    }

    // Update the number of retained tokens
    policy->tokens_in_use = num_retained;

    // Sync sequence_length with current tokens_in_use
    policy->sequence_length = num_retained;
}

/* ========== State Management ========== */

/**
 * Add a new token's KV incrementally (used during decoding phase)
 * Handles eviction if cache is full
 * Updates sequence_length to sync with tokens_in_use
 */
void incremental_add_kv(
    KVCacheManager *manager,
    int layer,
    float *new_key,
    float *new_value)
{
    if (!manager || !new_key || !new_value) return;
    if (layer < 0 || layer >= manager->n_layers) return;

    LayerCachePolicy *policy = &manager->policies[layer];
    int loff = manager->layer_kv_offsets[layer];

    // Check if eviction is needed
    if (policy->tokens_in_use >= policy->max_capacity) {
        // Perform eviction
        int eviction_indices[policy->tokens_in_use];
        int num_evictions = kv_cache_manager_select_eviction_targets(
            manager, layer, eviction_indices);

        if (num_evictions > 0) {
            kv_cache_manager_compact(manager, layer, eviction_indices, num_evictions);
        }
    }

    // Add new KV if there's space
    if (policy->tokens_in_use < policy->max_capacity) {
        int cache_pos = policy->tokens_in_use;
        float *layer_keys = manager->key_cache + loff;
        float *layer_values = manager->value_cache + loff;

        // Copy new key and value to cache
        memcpy(
            layer_keys + cache_pos * manager->kv_dim,
            new_key,
            manager->kv_dim * sizeof(float)
        );
        memcpy(
            layer_values + cache_pos * manager->kv_dim,
            new_value,
            manager->kv_dim * sizeof(float)
        );

        policy->tokens_in_use++;
    }

    // Sync sequence_length with current tokens_in_use
    policy->sequence_length = policy->tokens_in_use;
}

void kv_cache_manager_reset(
    KVCacheManager *manager,
    int prompt_length)
{
    if (!manager) return;

    manager->current_pos = 0;
    manager->prompt_length = prompt_length;
    manager->is_prompt_phase = 1;

    // Reset per-layer state
    for (int l = 0; l < manager->n_layers; l++) {
        LayerCachePolicy *policy = &manager->policies[l];

        policy->tokens_in_use = 0;
        policy->sequence_length = 0;  // Reset sequence length
        policy->sparsity_score = 1.0f;
        policy->prev_sparsity_score = 0.0f;
        policy->current_threshold = policy->base_threshold;

        // Reset head statistics
        for (int h = 0; h < manager->n_kv_heads; h++) {
            manager->head_stats[l * manager->n_kv_heads + h].nonzero_ratio = 1.0f;
            manager->head_stats[l * manager->n_kv_heads + h].rolling_avg = 1.0f;
        }

        // Clear workspace - use per-layer size (max_capacity), not seq_len
        memset(manager->workspace[l].tokens, 0,
               policy->max_capacity * sizeof(TokenAttentionMeta));

        // Clear attention scores and token indices
        if (policy->attention_scores) {
            memset(policy->attention_scores, 0,
                   policy->max_capacity * sizeof(float));
        }
        if (policy->token_indices) {
            memset(policy->token_indices, 0,
                   policy->max_capacity * sizeof(int));
        }
    }
}

/* ========== Utility Functions ========== */

LayerCachePolicy* kv_cache_manager_get_policy(
    KVCacheManager *manager,
    int layer)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return NULL;
    return &manager->policies[layer];
}

AttentionHeadStat* kv_cache_manager_get_head_stat(
    KVCacheManager *manager,
    int layer,
    int head)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return NULL;
    if (head < 0 || head >= manager->n_kv_heads) return NULL;
    return &manager->head_stats[layer * manager->n_kv_heads + head];
}

float* kv_cache_manager_get_key_cache(
    KVCacheManager *manager,
    int layer)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return NULL;
    return manager->key_cache + manager->layer_kv_offsets[layer];
}

float* kv_cache_manager_get_value_cache(
    KVCacheManager *manager,
    int layer)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) return NULL;
    return manager->value_cache + manager->layer_kv_offsets[layer];
}

void kv_cache_manager_advance_pos(
    KVCacheManager *manager)
{
    if (!manager) return;
    manager->current_pos++;

    // Check if we've exited prompt phase
    if (manager->current_pos >= manager->prompt_length) {
        manager->is_prompt_phase = 0;
    }
}

int kv_cache_manager_is_prompt_phase(
    KVCacheManager *manager)
{
    if (!manager) return 0;
    return manager->is_prompt_phase;
}

/* ========== Convenience Function for Integrated Eviction ========== */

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
    int current_pos)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) {
        return 0;
    }

    LayerCachePolicy *policy = &manager->policies[layer];

    // 触发条件：当达到 max_capacity 时立即淘汰
    if (policy->tokens_in_use < policy->max_capacity) {
        return 0;  // 还未达到最大容量，不需要淘汰
    }

    // 已达到最大容量，淘汰到 base_threshold
    int required_evictions = policy->tokens_in_use - policy->base_threshold;
    if (required_evictions <= 0) {
        return 0;  // 不需要淘汰
    }

    // 选择淘汰候选
    int eviction_indices[policy->tokens_in_use];
    int num_evictions = kv_cache_manager_select_eviction_targets(
        manager,
        layer,
        eviction_indices
    );

    if (num_evictions > 0) {
        // 执行缓存压缩
        kv_cache_manager_compact(
            manager,
            layer,
            eviction_indices,
            num_evictions
        );
    }

    return num_evictions;
}

/**
 * Prefill phase with KV cache eviction
 * Handles long prompt sequences by selecting important tokens and compacting KV cache
 */
int kv_cache_manager_prefill_with_eviction(
    KVCacheManager *manager,
    int layer,
    int kv_dim,
    int keep_tokens,
    float *temp_key_cache,
    float *temp_value_cache)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) {
        return 0;
    }

    LayerCachePolicy *policy = &manager->policies[layer];
    float *final_key_cache = kv_cache_manager_get_key_cache(manager, layer);
    float *final_value_cache = kv_cache_manager_get_value_cache(manager, layer);
    int total_tokens = policy->tokens_in_use;
    int window_size = policy->window_size;

    if (total_tokens <= 0) {
        return 0;
    }

    // Use eviction strategy to select important tokens
    // Compute attention weights from last W queries to all historical keys
    float *attention_weights = (float *)malloc(total_tokens * sizeof(float));
    if (!attention_weights) return 0;

    compute_attention_weights_for_eviction(
        temp_key_cache, temp_key_cache, total_tokens, kv_dim, window_size, attention_weights);

    float *smoothed_scores = (float *)malloc(total_tokens * sizeof(float));
    if (!smoothed_scores) {
        free(attention_weights);
        return 0;
    }

    apply_avg_pool1d_smoothing(attention_weights, total_tokens, 5, smoothed_scores);

    int *selected_indices = (int *)malloc(total_tokens * sizeof(int));
    if (!selected_indices) {
        free(attention_weights);
        free(smoothed_scores);
        return 0;
    }

    // CRITICAL: max_keep parameter for topk_select_tokens should be the number of tokens
    // to keep from HISTORY (not including window), not the total target count
    // Total tokens = keep_from_history + window_size
    int keep_from_history = keep_tokens - window_size;
    if (keep_from_history < 0) keep_from_history = 0;

    fprintf(stderr, "[DEBUG L%d] topk_select_tokens: total=%d, window=%d, keep_total=%d, keep_history=%d\n",
            layer, total_tokens, window_size, keep_tokens, keep_from_history);

    int num_selected = 0;
    topk_select_tokens(smoothed_scores, total_tokens, window_size, keep_from_history, selected_indices, &num_selected);

    // Debug: Show first 10 indices before sorting
    fprintf(stderr, "[DEBUG L%d] Before sort - first 10 indices: ", layer);
    for (int i = 0; i < (num_selected < 10 ? num_selected : 10); i++) {
        fprintf(stderr, "%d ", selected_indices[i]);
    }
    fprintf(stderr, "\n");

    // CRITICAL: Sort selected_indices to maintain token order
    // Without sorting, KV cache would have tokens in wrong positions
    // causing attention mechanism to compute wrong similarities
    for (int i = 0; i < num_selected - 1; i++) {
        for (int j = i + 1; j < num_selected; j++) {
            if (selected_indices[j] < selected_indices[i]) {
                int tmp = selected_indices[i];
                selected_indices[i] = selected_indices[j];
                selected_indices[j] = tmp;
            }
        }
    }

    // Debug: Show first 10 indices after sorting
    fprintf(stderr, "[DEBUG L%d] After sort - first 10 indices: ", layer);
    for (int i = 0; i < (num_selected < 10 ? num_selected : 10); i++) {
        fprintf(stderr, "%d ", selected_indices[i]);
    }
    fprintf(stderr, "\n");

    // Gather selected KV tokens in sorted order
    int dest_pos = 0;
    for (int i = 0; i < num_selected; i++) {
        int src_idx = selected_indices[i];
        memcpy(final_key_cache + dest_pos * kv_dim,
               temp_key_cache + src_idx * kv_dim,
               kv_dim * sizeof(float));
        memcpy(final_value_cache + dest_pos * kv_dim,
               temp_value_cache + src_idx * kv_dim,
               kv_dim * sizeof(float));
        dest_pos++;
    }

    policy->tokens_in_use = num_selected;

    // Debug: Show final tokens_in_use
    fprintf(stderr, "[DEBUG L%d] Eviction complete: %d -> %d tokens (kept %d)\n",
            layer, total_tokens, num_selected, num_selected);

    free(attention_weights);
    free(smoothed_scores);
    free(selected_indices);

    // CRITICAL: After eviction, all layers have their allocated_capacity changed
    // We need to recalculate layer_kv_offsets based on the new capacities
    // This should be called AFTER eviction is complete for ALL layers
    // For now, we only update offsets for this layer and beyond

    return num_selected;
}

/**
 * Recalculate all layer_kv_offsets based on current tokens_in_use values
 * This must be called after eviction completes to ensure offsets match actual data layout
 *
 * After eviction, KV cache memory layout is:
 *   [Layer0: tokens_in_use*kv_dim] [Layer1: tokens_in_use*kv_dim] ...
 * NOT:
 *   [Layer0: allocated_capacity*kv_dim] [Layer1: allocated_capacity*kv_dim] ...
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 */
void kv_cache_manager_rebuild_offsets(KVCacheManager *manager, int kv_dim)
{
    if (!manager) return;

    int current_offset = 0;
    for (int l = 0; l < manager->n_layers; l++) {
        manager->layer_kv_offsets[l] = current_offset;
        // Use tokens_in_use (actual data stored) instead of allocated_capacity
        // because after eviction, only tokens_in_use floats are stored per layer
        int layer_capacity = manager->policies[l].tokens_in_use;
        current_offset += layer_capacity * kv_dim;
    }
}

/**
 * Allocate KV cache for Branch 1: No compression
 * All layers use full prompt length capacity
 */
int kv_cache_manager_allocate_branch1(
    KVCacheManager *manager,
    int kv_dim,
    int prompt_length)
{
    if (!manager || manager->key_cache != NULL) return -1;

    int n_layers = manager->n_layers;
    int total_kv_size = 0;

    // Calculate total size needed: all layers use full prompt length
    for (int l = 0; l < n_layers; l++) {
        int layer_capacity = prompt_length;
        manager->layer_kv_offsets[l] = total_kv_size;
        total_kv_size += layer_capacity * kv_dim;

        // Update layer policy
        manager->policies[l].max_capacity = layer_capacity;
        manager->policies[l].allocated_capacity = layer_capacity;
    }

    // Allocate KV cache memory
    manager->key_cache = (float *)calloc(total_kv_size, sizeof(float));
    manager->value_cache = (float *)calloc(total_kv_size, sizeof(float));

    if (!manager->key_cache || !manager->value_cache) {
        fprintf(stderr, "Failed to allocate KV cache memory: %d elements\n", total_kv_size);
        return -1;
    }

    fprintf(stderr, "[DEBUG] Branch 1 KV cache allocated: total_size=%d elements (%.2f MB)\n",
            total_kv_size, total_kv_size * sizeof(float) / (1024.0 * 1024.0));

    return 0;
}

/**
 * Allocate KV cache for Branch 2: Light compression
 * All layers use the same fixed capacity: threshold_1
 */
int kv_cache_manager_allocate_branch2(
    KVCacheManager *manager,
    int kv_dim)
{
    if (!manager || manager->key_cache != NULL) return -1;

    int n_layers = manager->n_layers;
    int fixed_capacity = manager->threshold_1;
    int total_kv_size = 0;

    // Calculate total size needed: all layers use threshold_1
    for (int l = 0; l < n_layers; l++) {
        manager->layer_kv_offsets[l] = total_kv_size;
        total_kv_size += fixed_capacity * kv_dim;

        // Update layer policy
        manager->policies[l].max_capacity = fixed_capacity - manager->config.window_size;
        manager->policies[l].allocated_capacity = fixed_capacity;
    }

    // Allocate KV cache memory
    manager->key_cache = (float *)calloc(total_kv_size, sizeof(float));
    manager->value_cache = (float *)calloc(total_kv_size, sizeof(float));

    if (!manager->key_cache || !manager->value_cache) {
        fprintf(stderr, "Failed to allocate KV cache memory: %d elements\n", total_kv_size);
        return -1;
    }

    fprintf(stderr, "[DEBUG] Branch 2 KV cache allocated: total_size=%d elements (%.2f MB)\n",
            total_kv_size, total_kv_size * sizeof(float) / (1024.0 * 1024.0));

    return 0;
}

/**
 * Allocate KV cache for Branch 3: PyramidKV compression
 * Each layer uses different capacity based on PyramidKV formula
 */
int kv_cache_manager_allocate_branch3(
    KVCacheManager *manager,
    int kv_dim)
{
    if (!manager || manager->key_cache != NULL) return -1;

    int n_layers = manager->n_layers;
    int max_num = manager->pyramid_max_num;
    int min_num = manager->pyramid_min_num;
    int steps = manager->pyramid_step;
    int W = manager->config.window_size;
    int total_kv_size = 0;

    // Calculate total size needed: each layer has different capacity
    for (int l = 0; l < n_layers; l++) {
        int layer_capacity = max_num - l * steps;
        if (layer_capacity < min_num) layer_capacity = min_num;
        if (layer_capacity < 1) layer_capacity = 1;

        int final_kv_length = layer_capacity + W;

        manager->layer_kv_offsets[l] = total_kv_size;
        total_kv_size += final_kv_length * kv_dim;

        // Update layer policy
        manager->policies[l].max_capacity = layer_capacity;
        manager->policies[l].allocated_capacity = final_kv_length;
    }

    // Allocate KV cache memory
    manager->key_cache = (float *)calloc(total_kv_size, sizeof(float));
    manager->value_cache = (float *)calloc(total_kv_size, sizeof(float));

    if (!manager->key_cache || !manager->value_cache) {
        fprintf(stderr, "Failed to allocate KV cache memory: %d elements\n", total_kv_size);
        return -1;
    }

    fprintf(stderr, "[DEBUG] Branch 3 KV cache allocated: total_size=%d elements (%.2f MB)\n",
            total_kv_size, total_kv_size * sizeof(float) / (1024.0 * 1024.0));

    return 0;
}

/**
 * Light compression strategy (Branch 2)
 * All layers use the same fixed capacity: max_capacity_prompt
 */
int kv_cache_manager_light_compression(
    KVCacheManager *manager,
    int kv_dim,
    int prompt_length)
{
    if (!manager) return -1;

    // Step 1: Allocate final KV cache with fixed capacity (threshold_1)
    int alloc_status = kv_cache_manager_allocate_branch2(manager, kv_dim);
    if (alloc_status != 0) {
        fprintf(stderr, "[ERROR] Failed to allocate final KV cache for Branch 2\n");
        return -1;
    }

    // Step 2: Compress from temporary buffers to final cache
    // Implementation of light compression algorithm
    int window_size = manager->config.window_size;
    int max_capacity = manager->threshold_1;
    int keep_tokens = max_capacity - window_size;  // Number of historical tokens to keep
    int n_heads = manager->n_kv_heads;
    int head_dim = kv_dim / n_heads;

    for (int l = 0; l < manager->n_layers; l++) {
        LayerCachePolicy *policy = &manager->policies[l];
        int seq_len = policy->tokens_in_use;

        // If sequence is shorter than target capacity, just copy
        if (seq_len <= max_capacity) {
            float *final_keys = kv_cache_manager_get_key_cache(manager, l);
            float *final_values = kv_cache_manager_get_value_cache(manager, l);

            memcpy(final_keys, policy->temp_key_cache, seq_len * kv_dim * sizeof(float));
            memcpy(final_values, policy->temp_value_cache, seq_len * kv_dim * sizeof(float));

            policy->tokens_in_use = seq_len;
            policy->sequence_length = seq_len;
            continue;
        }

        // Allocate workspace for compression
        float *attn_weights = (float*)calloc(window_size * seq_len, sizeof(float));
        float *importance_scores = (float*)calloc(seq_len, sizeof(float));
        int *selected_indices = (int*)malloc(keep_tokens * sizeof(int));

        // Step 1-3: Compute attention weights from last window_size queries to all keys
        // Use saved query vectors (RoPE-rotated)
        int actual_window = policy->query_cache_size;  // May be less than window_size for short sequences
        int query_dim = kv_dim * manager->n_heads / manager->n_kv_heads;  // Query dimension (usually == dim)

        if (actual_window == 0 || policy->temp_query_cache == NULL) {
            fprintf(stderr, "[ERROR] Layer %d: No query cache available for compression\n", l);
            free(attn_weights);
            free(importance_scores);
            free(selected_indices);
            continue;
        }

        // For each head, compute attention and aggregate
        for (int h = 0; h < n_heads; h++) {
            // Compute attention: Q[-window:] @ K.T / sqrt(head_dim)
            float scale = 1.0f / sqrtf((float)head_dim);
            int kv_head = h / (manager->n_heads / manager->n_kv_heads);  // Map query head to kv head

            for (int q_idx = 0; q_idx < actual_window; q_idx++) {
                // Get query from saved query cache (RoPE-rotated)
                float *query = policy->temp_query_cache + q_idx * query_dim + h * head_dim;

                for (int k_idx = 0; k_idx < seq_len; k_idx++) {
                    float *key = policy->temp_key_cache + k_idx * kv_dim + kv_head * head_dim;

                    // Dot product
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += query[d] * key[d];
                    }
                    score *= scale;

                    // Apply causal mask (only for the window×window region)
                    int query_pos = seq_len - actual_window + q_idx;
                    if (k_idx > query_pos) {
                        score = -1e9f;  // Mask future positions
                    }

                    attn_weights[q_idx * seq_len + k_idx] += score;
                }
            }
        }

        // Average across heads
        for (int i = 0; i < actual_window * seq_len; i++) {
            attn_weights[i] /= (float)n_heads;
        }

        // Step 3: Softmax normalization for each query
        for (int q_idx = 0; q_idx < actual_window; q_idx++) {
            float *scores = attn_weights + q_idx * seq_len;

            // Find max for numerical stability
            float max_score = scores[0];
            for (int i = 1; i < seq_len; i++) {
                if (scores[i] > max_score) max_score = scores[i];
            }

            // Exp and sum
            float sum = 0.0f;
            for (int i = 0; i < seq_len; i++) {
                scores[i] = expf(scores[i] - max_score);
                sum += scores[i];
            }

            // Normalize
            for (int i = 0; i < seq_len; i++) {
                scores[i] /= sum;
            }
        }

        // Step 4: Aggregate attention weights (sum over queries)
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            float sum = 0.0f;
            for (int q_idx = 0; q_idx < actual_window; q_idx++) {
                sum += attn_weights[q_idx * seq_len + k_idx];
            }
            importance_scores[k_idx] = sum;
        }

        // Step 5: Avgpool smoothing (kernel_size=5, padding=2)
        int kernel_size = 5;
        int padding = 2;
        float *smoothed_scores = (float*)calloc(seq_len, sizeof(float));

        for (int i = 0; i < seq_len; i++) {
            float sum = 0.0f;
            int count = 0;
            for (int k = -padding; k <= padding; k++) {
                int idx = i + k;
                if (idx >= 0 && idx < seq_len) {
                    sum += importance_scores[idx];
                    count++;
                }
            }
            smoothed_scores[i] = sum / (float)count;
        }

        memcpy(importance_scores, smoothed_scores, seq_len * sizeof(float));
        free(smoothed_scores);

        // Step 6: TopK selection (select keep_tokens from historical region)
        // Historical region: [0, seq_len - window_size)
        int history_len = seq_len - window_size;

        // Create index array and sort by importance
        typedef struct { int idx; float score; } IndexScore;
        IndexScore *history_scores = (IndexScore*)malloc(history_len * sizeof(IndexScore));

        for (int i = 0; i < history_len; i++) {
            history_scores[i].idx = i;
            history_scores[i].score = importance_scores[i];
        }

        // Simple selection sort for top-K (sufficient for this use case)
        for (int i = 0; i < keep_tokens && i < history_len; i++) {
            int max_idx = i;
            for (int j = i + 1; j < history_len; j++) {
                if (history_scores[j].score > history_scores[max_idx].score) {
                    max_idx = j;
                }
            }
            // Swap
            IndexScore temp = history_scores[i];
            history_scores[i] = history_scores[max_idx];
            history_scores[max_idx] = temp;
        }

        // Step 7: Sort selected indices to maintain token order
        for (int i = 0; i < keep_tokens && i < history_len; i++) {
            selected_indices[i] = history_scores[i].idx;
        }

        // Sort indices in ascending order
        int actual_keep = (keep_tokens < history_len) ? keep_tokens : history_len;
        for (int i = 0; i < actual_keep - 1; i++) {
            for (int j = i + 1; j < actual_keep; j++) {
                if (selected_indices[i] > selected_indices[j]) {
                    int temp = selected_indices[i];
                    selected_indices[i] = selected_indices[j];
                    selected_indices[j] = temp;
                }
            }
        }

        // Step 8-9: Gather selected historical KV + concatenate with recent window
        float *final_keys = kv_cache_manager_get_key_cache(manager, l);
        float *final_values = kv_cache_manager_get_value_cache(manager, l);

        // Copy selected historical tokens
        for (int i = 0; i < actual_keep; i++) {
            int src_idx = selected_indices[i];
            memcpy(final_keys + i * kv_dim,
                   policy->temp_key_cache + src_idx * kv_dim,
                   kv_dim * sizeof(float));
            memcpy(final_values + i * kv_dim,
                   policy->temp_value_cache + src_idx * kv_dim,
                   kv_dim * sizeof(float));
        }

        // Copy recent window
        int window_start = seq_len - window_size;
        for (int i = 0; i < window_size; i++) {
            memcpy(final_keys + (actual_keep + i) * kv_dim,
                   policy->temp_key_cache + (window_start + i) * kv_dim,
                   kv_dim * sizeof(float));
            memcpy(final_values + (actual_keep + i) * kv_dim,
                   policy->temp_value_cache + (window_start + i) * kv_dim,
                   kv_dim * sizeof(float));
        }

        policy->tokens_in_use = actual_keep + window_size;
        policy->sequence_length = actual_keep + window_size;

        // Cleanup
        free(attn_weights);
        free(importance_scores);
        free(selected_indices);
        free(history_scores);
    }

    // Step 3: Free temporary buffers (including query cache)
    for (int l = 0; l < manager->n_layers; l++) {
        LayerCachePolicy *policy = &manager->policies[l];

        if (policy->temp_key_cache) {
            free(policy->temp_key_cache);
            policy->temp_key_cache = NULL;
        }

        if (policy->temp_value_cache) {
            free(policy->temp_value_cache);
            policy->temp_value_cache = NULL;
        }

        if (policy->temp_query_cache) {
            free(policy->temp_query_cache);
            policy->temp_query_cache = NULL;
        }

        policy->use_temp_buffer = 0;  // Switch to final cache
        policy->query_cache_size = 0;  // Reset query cache size
    }

    return 0;
}

/**
 * PyramidKV compression strategy (Branch 3)
 * Each layer uses different capacity based on PyramidKV formula
 */
int kv_cache_manager_pyramid_compression(
    KVCacheManager *manager,
    int kv_dim,
    int prompt_length)
{
    if (!manager) return -1;

    // Step 1: Allocate final KV cache with PyramidKV per-layer capacities
    int alloc_status = kv_cache_manager_allocate_branch3(manager, kv_dim);
    if (alloc_status != 0) {
        fprintf(stderr, "[ERROR] Failed to allocate final KV cache for Branch 3\n");
        return -1;
    }

    // Step 2: Compress from temporary buffers to final cache using PyramidKV strategy
    // Each layer has different TopK capacity (pyramid structure)
    int window_size = manager->config.window_size;
    int max_num = manager->pyramid_max_num;
    int min_num = manager->pyramid_min_num;
    int steps = manager->pyramid_step;
    int n_heads = manager->n_kv_heads;
    int head_dim = kv_dim / n_heads;

    for (int l = 0; l < manager->n_layers; l++) {
        LayerCachePolicy *policy = &manager->policies[l];
        int seq_len = policy->tokens_in_use;

        // Calculate layer-specific capacity (PyramidKV formula)
        int layer_capacity = max_num - l * steps;
        if (layer_capacity < min_num) layer_capacity = min_num;
        int keep_tokens = layer_capacity;  // Number of historical tokens to keep for this layer

        // If sequence is shorter than target capacity, just copy
        int target_total = keep_tokens + window_size;
        if (seq_len <= target_total) {
            float *final_keys = kv_cache_manager_get_key_cache(manager, l);
            float *final_values = kv_cache_manager_get_value_cache(manager, l);

            memcpy(final_keys, policy->temp_key_cache, seq_len * kv_dim * sizeof(float));
            memcpy(final_values, policy->temp_value_cache, seq_len * kv_dim * sizeof(float));

            policy->tokens_in_use = seq_len;
            policy->sequence_length = seq_len;
            continue;
        }

        // Allocate workspace for compression
        float *attn_weights = (float*)calloc(window_size * seq_len, sizeof(float));
        float *importance_scores = (float*)calloc(seq_len, sizeof(float));
        int *selected_indices = (int*)malloc(keep_tokens * sizeof(int));

        // Step 1-3: Compute attention weights from saved queries (same as Branch 2)
        int actual_window = policy->query_cache_size;
        int query_dim = kv_dim * manager->n_heads / manager->n_kv_heads;

        if (actual_window == 0 || policy->temp_query_cache == NULL) {
            fprintf(stderr, "[ERROR] Layer %d: No query cache available for PyramidKV compression\n", l);
            free(attn_weights);
            free(importance_scores);
            free(selected_indices);
            continue;
        }

        // Compute attention: Q[-window:] @ K.T / sqrt(head_dim)
        for (int h = 0; h < n_heads; h++) {
            float scale = 1.0f / sqrtf((float)head_dim);
            int kv_head = h / (manager->n_heads / manager->n_kv_heads);

            for (int q_idx = 0; q_idx < actual_window; q_idx++) {
                float *query = policy->temp_query_cache + q_idx * query_dim + h * head_dim;

                for (int k_idx = 0; k_idx < seq_len; k_idx++) {
                    float *key = policy->temp_key_cache + k_idx * kv_dim + kv_head * head_dim;

                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += query[d] * key[d];
                    }
                    score *= scale;

                    // Apply causal mask
                    int query_pos = seq_len - actual_window + q_idx;
                    if (k_idx > query_pos) {
                        score = -1e9f;
                    }

                    attn_weights[q_idx * seq_len + k_idx] += score;
                }
            }
        }

        // Average across heads
        for (int i = 0; i < actual_window * seq_len; i++) {
            attn_weights[i] /= (float)n_heads;
        }

        // Softmax normalization
        for (int q_idx = 0; q_idx < actual_window; q_idx++) {
            float *scores = attn_weights + q_idx * seq_len;

            float max_score = scores[0];
            for (int i = 1; i < seq_len; i++) {
                if (scores[i] > max_score) max_score = scores[i];
            }

            float sum = 0.0f;
            for (int i = 0; i < seq_len; i++) {
                scores[i] = expf(scores[i] - max_score);
                sum += scores[i];
            }

            for (int i = 0; i < seq_len; i++) {
                scores[i] /= sum;
            }
        }

        // Aggregate attention weights
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            float sum = 0.0f;
            for (int q_idx = 0; q_idx < actual_window; q_idx++) {
                sum += attn_weights[q_idx * seq_len + k_idx];
            }
            importance_scores[k_idx] = sum;
        }

        // Avgpool smoothing
        int kernel_size = 5;
        int padding = 2;
        float *smoothed_scores = (float*)calloc(seq_len, sizeof(float));

        for (int i = 0; i < seq_len; i++) {
            float sum = 0.0f;
            int count = 0;
            for (int k = -padding; k <= padding; k++) {
                int idx = i + k;
                if (idx >= 0 && idx < seq_len) {
                    sum += importance_scores[idx];
                    count++;
                }
            }
            smoothed_scores[i] = sum / (float)count;
        }

        memcpy(importance_scores, smoothed_scores, seq_len * sizeof(float));
        free(smoothed_scores);

        // TopK selection (KEY DIFFERENCE: layer-specific keep_tokens!)
        int history_len = seq_len - window_size;

        typedef struct { int idx; float score; } IndexScore;
        IndexScore *history_scores = (IndexScore*)malloc(history_len * sizeof(IndexScore));

        for (int i = 0; i < history_len; i++) {
            history_scores[i].idx = i;
            history_scores[i].score = importance_scores[i];
        }

        // Select top keep_tokens (different for each layer!)
        int actual_keep = (keep_tokens < history_len) ? keep_tokens : history_len;
        for (int i = 0; i < actual_keep; i++) {
            int max_idx = i;
            for (int j = i + 1; j < history_len; j++) {
                if (history_scores[j].score > history_scores[max_idx].score) {
                    max_idx = j;
                }
            }
            IndexScore temp = history_scores[i];
            history_scores[i] = history_scores[max_idx];
            history_scores[max_idx] = temp;
        }

        // Sort selected indices to maintain token order
        for (int i = 0; i < actual_keep; i++) {
            selected_indices[i] = history_scores[i].idx;
        }

        for (int i = 0; i < actual_keep - 1; i++) {
            for (int j = i + 1; j < actual_keep; j++) {
                if (selected_indices[i] > selected_indices[j]) {
                    int temp = selected_indices[i];
                    selected_indices[i] = selected_indices[j];
                    selected_indices[j] = temp;
                }
            }
        }

        // Gather and concatenate
        float *final_keys = kv_cache_manager_get_key_cache(manager, l);
        float *final_values = kv_cache_manager_get_value_cache(manager, l);

        // Copy selected historical tokens
        for (int i = 0; i < actual_keep; i++) {
            int src_idx = selected_indices[i];
            memcpy(final_keys + i * kv_dim,
                   policy->temp_key_cache + src_idx * kv_dim,
                   kv_dim * sizeof(float));
            memcpy(final_values + i * kv_dim,
                   policy->temp_value_cache + src_idx * kv_dim,
                   kv_dim * sizeof(float));
        }

        // Copy recent window
        int window_start = seq_len - window_size;
        for (int i = 0; i < window_size; i++) {
            memcpy(final_keys + (actual_keep + i) * kv_dim,
                   policy->temp_key_cache + (window_start + i) * kv_dim,
                   kv_dim * sizeof(float));
            memcpy(final_values + (actual_keep + i) * kv_dim,
                   policy->temp_value_cache + (window_start + i) * kv_dim,
                   kv_dim * sizeof(float));
        }

        policy->tokens_in_use = actual_keep + window_size;
        policy->sequence_length = actual_keep + window_size;

        // Cleanup
        free(attn_weights);
        free(importance_scores);
        free(selected_indices);
        free(history_scores);
    }

    // Step 3: Free temporary buffers (including query cache)
    for (int l = 0; l < manager->n_layers; l++) {
        LayerCachePolicy *policy = &manager->policies[l];

        if (policy->temp_key_cache) {
            free(policy->temp_key_cache);
            policy->temp_key_cache = NULL;
        }

        if (policy->temp_value_cache) {
            free(policy->temp_value_cache);
            policy->temp_value_cache = NULL;
        }

        if (policy->temp_query_cache) {
            free(policy->temp_query_cache);
            policy->temp_query_cache = NULL;
        }

        policy->use_temp_buffer = 0;  // Switch to final cache
        policy->query_cache_size = 0;  // Reset query cache size
    }

    return 0;
}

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
    int expansion_size)
{
    if (!manager || layer < 0 || layer >= manager->n_layers) {
        fprintf(stderr, "Invalid parameters in kv_cache_manager_expand_layer_kv\n");
        return -1;
    }

    LayerCachePolicy *policy = &manager->policies[layer];

    // Calculate old and new sizes
    int old_capacity = policy->allocated_capacity;
    int new_capacity = old_capacity + expansion_size;

    // Calculate memory layout: need to know where this layer's KV starts and ends
    // All layers' KV are in one contiguous array
    int layer_start_offset = manager->layer_kv_offsets[layer];
    int layer_old_size = old_capacity * kv_dim;
    int layer_new_size = new_capacity * kv_dim;

    // Calculate sizes for layers after this one (need to shift them)
    int total_size_after_layer = 0;
    for (int l = layer + 1; l < manager->n_layers; l++) {
        int l_capacity = manager->policies[l].allocated_capacity;
        total_size_after_layer += l_capacity * kv_dim;
    }

    // New total KV cache size
    int old_total_size = layer_start_offset + layer_old_size + total_size_after_layer;
    int new_total_size = layer_start_offset + layer_new_size + total_size_after_layer;

    // Allocate new KV cache arrays
    float *new_key_cache = (float *)malloc(new_total_size * sizeof(float));
    float *new_value_cache = (float *)malloc(new_total_size * sizeof(float));

    if (new_key_cache == NULL || new_value_cache == NULL) {
        fprintf(stderr, "Failed to allocate new KV cache for layer %d expansion\n", layer);
        if (new_key_cache) free(new_key_cache);
        if (new_value_cache) free(new_value_cache);
        return -1;
    }

    // Copy data from old arrays to new arrays
    // Part 1: Copy all layers before this one (unchanged)
    if (layer_start_offset > 0) {
        memcpy(new_key_cache, manager->key_cache, layer_start_offset * sizeof(float));
        memcpy(new_value_cache, manager->value_cache, layer_start_offset * sizeof(float));
    }

    // Part 2: Copy this layer's data (copy entire old_capacity, not just tokens_in_use)
    // This is critical because after eviction, tokens_in_use might be less than allocated_capacity
    // We need to copy all allocated data to maintain memory layout integrity
    if (layer_old_size > 0) {
        memcpy(new_key_cache + layer_start_offset,
               manager->key_cache + layer_start_offset,
               layer_old_size * sizeof(float));
        memcpy(new_value_cache + layer_start_offset,
               manager->value_cache + layer_start_offset,
               layer_old_size * sizeof(float));
    }

    // Part 3: Copy all layers after this one (with new offset)
    if (total_size_after_layer > 0) {
        int old_offset_after = layer_start_offset + layer_old_size;
        int new_offset_after = layer_start_offset + layer_new_size;

        memcpy(new_key_cache + new_offset_after,
               manager->key_cache + old_offset_after,
               total_size_after_layer * sizeof(float));
        memcpy(new_value_cache + new_offset_after,
               manager->value_cache + old_offset_after,
               total_size_after_layer * sizeof(float));

        // Update offsets for layers after this one
        int offset_delta = layer_new_size - layer_old_size;
        for (int l = layer + 1; l < manager->n_layers; l++) {
            manager->layer_kv_offsets[l] += offset_delta;
        }
    }

    // Free old arrays
    free(manager->key_cache);
    free(manager->value_cache);

    // Update manager pointers
    manager->key_cache = new_key_cache;
    manager->value_cache = new_value_cache;

    // Update policy's allocated capacity
    policy->allocated_capacity = new_capacity;

    return 0;
}

/**
 * Expand KV cache for ALL layers simultaneously during decode phase
 *
 * IMPORTANT: This function calls kv_cache_manager_expand_layer_kv() for each layer
 * sequentially. While this might seem inefficient, it ensures correctness by:
 * 1. Properly maintaining layer_kv_offsets for layers after the expanded layer
 * 2. Avoiding complex offset recalculation logic
 * 3. Being consistent with single-layer expansion behavior
 *
 * @param manager KV cache manager
 * @param kv_dim KV dimension
 * @param expansion_size Number of tokens to add to each layer (typically 50)
 * @return 0 on success, -1 on failure
 */
int kv_cache_manager_expand_all_layers_kv(
    KVCacheManager *manager,
    int kv_dim,
    int expansion_size)
{
    if (!manager || expansion_size <= 0) {
        fprintf(stderr, "Invalid parameters in kv_cache_manager_expand_all_layers_kv\n");
        return -1;
    }

    // Expand each layer sequentially using the single-layer expand function
    // This ensures proper offset maintenance for subsequent layers
    for (int l = 0; l < manager->n_layers; l++) {
        int expand_status = kv_cache_manager_expand_layer_kv(
            manager,
            l,
            kv_dim,
            expansion_size
        );

        if (expand_status != 0) {
            fprintf(stderr, "Failed to expand layer %d\n", l);
            return -1;
        }
    }

    return 0;
}

/* ========== Eviction Strategy Implementation ========== */

/**
 * Step 1: Compute attention weights between recent queries and all historical keys
 *
 * CORRECT FLOW:
 * 1. For each recent query (last W queries):
 *    - Compute raw attention scores to all keys
 *    - Apply softmax to normalize (each query sums to 1.0)
 * 2. Aggregate by summing attention probabilities across all recent queries
 * 3. Average across queries to get per-token importance
 *
 * NOTE: Causal mask only applies within recent window (last W×W portion)
 *       Historical keys can be attended to by any recent query
 *
 * @param query_states Query states: shape [seq_len, kv_dim]
 * @param key_states Key states: shape [seq_len, kv_dim]
 * @param seq_len Total sequence length
 * @param kv_dim KV dimension (already aggregated across heads)
 * @param window_size Recent window size W
 * @param attention_weights Output: shape [seq_len], importance weight for each token
 */
void compute_attention_weights_for_eviction(
    float *query_states,
    float *key_states,
    int seq_len,
    int kv_dim,
    int window_size,
    float *attention_weights)
{
    if (!query_states || !key_states || !attention_weights || seq_len <= 0 || kv_dim <= 0) {
        return;
    }

    int query_start = (seq_len - window_size > 0) ? (seq_len - window_size) : 0;
    int num_recent_queries = seq_len - query_start;

    // Initialize output weights to 0
    memset(attention_weights, 0, seq_len * sizeof(float));

    // Process each recent query separately
    // This allows proper softmax normalization per query
    for (int q_idx = query_start; q_idx < seq_len; q_idx++) {
        // Allocate temporary score array for this query
        float *q_scores = (float *)malloc(seq_len * sizeof(float));
        if (!q_scores) return;

        // Step 1: Compute raw attention scores from this query to all keys
        float max_score = -1e9f;
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            float dot_product = 0.0f;
            for (int d = 0; d < kv_dim; d++) {
                dot_product += query_states[q_idx * kv_dim + d] * key_states[k_idx * kv_dim + d];
            }
            dot_product /= sqrtf((float)kv_dim);

            // CAUSAL MASK: Only applies within recent window
            // If both query and key are in recent window, enforce causality
            if (q_idx >= query_start && k_idx >= query_start) {
                // Both in recent window: apply causal mask
                if (k_idx > q_idx) {
                    dot_product = -1e9f;
                }
            }
            // If key is in history (k_idx < query_start): NO causal mask
            // Recent queries CAN attend to historical tokens

            q_scores[k_idx] = dot_product;
            if (dot_product > max_score && dot_product < 1e9f) {
                max_score = dot_product;
            }
        }

        // Step 2: Apply softmax for this query
        // This converts scores to probabilities that sum to 1.0
        float softmax_sum = 0.0f;
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            if (q_scores[k_idx] < 1e9f) {  // Skip masked positions
                q_scores[k_idx] = expf(q_scores[k_idx] - max_score);
                softmax_sum += q_scores[k_idx];
            } else {
                q_scores[k_idx] = 0.0f;
            }
        }

        // Normalize to create probability distribution
        if (softmax_sum > 1e-9f) {
            for (int k_idx = 0; k_idx < seq_len; k_idx++) {
                q_scores[k_idx] /= softmax_sum;
            }
        }

        // Step 3: Accumulate attention probabilities into output
        // For each key, sum its attention weight from this query
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            attention_weights[k_idx] += q_scores[k_idx];
        }

        free(q_scores);
    }

    // Step 4: Average across all recent queries
    // Normalize so attention_weights represents average attention from recent queries
    if (num_recent_queries > 0) {
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            attention_weights[k_idx] /= num_recent_queries;
        }
    }
}

/**
 * Step 2: Apply avg_pool1d smoothing to attention weights
 * Smooths attention scores using kernel_size=5, stride=1
 */
void apply_avg_pool1d_smoothing(
    float *raw_scores,             // Input attention scores: shape [seq_len]
    int seq_len,                   // Sequence length
    int kernel_size,               // Pooling kernel size (default: 5)
    float *smoothed_scores)        // Output smoothed scores: shape [seq_len]
{
    if (!raw_scores || !smoothed_scores || seq_len <= 0 || kernel_size <= 0) {
        return;
    }

    for (int i = 0; i < seq_len; i++) {
        float sum = 0.0f;
        int count = 0;

        // Apply pooling window centered at position i
        int start = i - kernel_size / 2;
        int end = start + kernel_size;

        for (int j = start; j < end; j++) {
            if (j >= 0 && j < seq_len) {
                sum += raw_scores[j];
                count++;
            }
        }

        smoothed_scores[i] = (count > 0) ? (sum / count) : raw_scores[i];
    }
}

/**
 * Step 3: Select top-K important tokens from history
 * Selects max_capacity_prompt tokens with highest importance scores
 */
void topk_select_tokens(
    float *importance_scores,      // Importance scores: shape [seq_len]
    int seq_len,                   // Total sequence length
    int window_size,               // Recent window size (always kept)
    int max_keep,                  // Maximum tokens to keep from history
    int *selected_indices,         // Output: indices of selected tokens
    int *num_selected)             // Output: number of selected tokens
{
    if (!importance_scores || !selected_indices || !num_selected || seq_len <= 0) {
        *num_selected = 0;
        return;
    }

    // Separate history and recent window
    int history_end = seq_len - window_size;
    if (history_end < 0) history_end = 0;

    // Create array of (score, index) pairs for history tokens
    typedef struct {
        float score;
        int index;
    } ScoreIndexPair;

    int history_size = history_end;
    ScoreIndexPair *history_pairs = (ScoreIndexPair *)malloc(history_size * sizeof(ScoreIndexPair));

    if (!history_pairs) {
        *num_selected = 0;
        return;
    }

    for (int i = 0; i < history_size; i++) {
        history_pairs[i].score = importance_scores[i];
        history_pairs[i].index = i;
    }

    // Sort by score (descending)
    for (int i = 0; i < history_size - 1; i++) {
        for (int j = i + 1; j < history_size; j++) {
            if (history_pairs[j].score > history_pairs[i].score) {
                ScoreIndexPair tmp = history_pairs[i];
                history_pairs[i] = history_pairs[j];
                history_pairs[j] = tmp;
            }
        }
    }

    // Select top-K from history
    int keep_from_history = (max_keep < history_size) ? max_keep : history_size;
    int pos = 0;

    for (int i = 0; i < keep_from_history; i++) {
        selected_indices[pos++] = history_pairs[i].index;
    }

    // Add recent window tokens
    for (int i = history_end; i < seq_len; i++) {
        selected_indices[pos++] = i;
    }

    *num_selected = pos;
    free(history_pairs);
}

/**
 * Step 4: Gather selected KV tokens and concatenate with recent window
 * Reorganizes KV cache to keep only selected tokens
 */
void gather_and_concatenate_kv(
    float *key_cache,              // Input key cache: shape [seq_len, kv_dim]
    float *value_cache,            // Input value cache: shape [seq_len, kv_dim]
    int seq_len,                   // Current sequence length
    int kv_dim,                    // KV dimension
    int *selected_indices,         // Indices of tokens to keep
    int num_selected,              // Number of selected tokens
    float *output_key_cache,       // Output key cache
    float *output_value_cache)     // Output value cache
{
    if (!key_cache || !value_cache || !selected_indices || !output_key_cache || !output_value_cache) {
        return;
    }

    // Copy selected tokens in order
    for (int i = 0; i < num_selected; i++) {
        int src_idx = selected_indices[i];

        // Copy key
        memcpy(output_key_cache + i * kv_dim,
               key_cache + src_idx * kv_dim,
               kv_dim * sizeof(float));

        // Copy value
        memcpy(output_value_cache + i * kv_dim,
               value_cache + src_idx * kv_dim,
               kv_dim * sizeof(float));
    }
}

/**
 * Complete eviction strategy: compute importance and select tokens to keep
 * Integrates all 4 steps of the eviction process
 */
int kv_cache_manager_apply_eviction_strategy(
    KVCacheManager *manager,
    int layer,
    float *query_states,           // Query states for attention computation
    int seq_len)                   // Current sequence length
{
    if (!manager || layer < 0 || layer >= manager->n_layers || !query_states) {
        return 0;
    }

    LayerCachePolicy *policy = &manager->policies[layer];
    int kv_dim = manager->kv_dim;
    int window_size = policy->window_size;
    int max_keep = manager->config.max_capacity_prompt - window_size;

    if (max_keep < 0) max_keep = 0;

    // Get KV cache pointers
    float *layer_key_cache = kv_cache_manager_get_key_cache(manager, layer);
    float *layer_value_cache = kv_cache_manager_get_value_cache(manager, layer);

    if (!layer_key_cache || !layer_value_cache) {
        return 0;
    }

    // Step 1: Compute attention weights
    float *attention_weights = (float *)malloc(seq_len * sizeof(float));
    if (!attention_weights) return 0;

    compute_attention_weights_for_eviction(
        query_states, layer_key_cache, seq_len, kv_dim, window_size, attention_weights);

    // Step 2: Apply pooling smoothing
    float *smoothed_scores = (float *)malloc(seq_len * sizeof(float));
    if (!smoothed_scores) {
        free(attention_weights);
        return 0;
    }

    apply_avg_pool1d_smoothing(attention_weights, seq_len, 5, smoothed_scores);

    // Step 3: TopK selection
    int *selected_indices = (int *)malloc(seq_len * sizeof(int));
    if (!selected_indices) {
        free(attention_weights);
        free(smoothed_scores);
        return 0;
    }

    int num_selected = 0;
    topk_select_tokens(smoothed_scores, seq_len, window_size, max_keep, selected_indices, &num_selected);

    // Step 4: Gather and concatenate KV
    float *temp_key_cache = (float *)malloc(num_selected * kv_dim * sizeof(float));
    float *temp_value_cache = (float *)malloc(num_selected * kv_dim * sizeof(float));

    if (!temp_key_cache || !temp_value_cache) {
        free(attention_weights);
        free(smoothed_scores);
        free(selected_indices);
        if (temp_key_cache) free(temp_key_cache);
        if (temp_value_cache) free(temp_value_cache);
        return 0;
    }

    gather_and_concatenate_kv(
        layer_key_cache, layer_value_cache, seq_len, kv_dim,
        selected_indices, num_selected, temp_key_cache, temp_value_cache);

    // Copy result back to original cache
    int loff = manager->layer_kv_offsets[layer];
    memcpy(manager->key_cache + loff, temp_key_cache, num_selected * kv_dim * sizeof(float));
    memcpy(manager->value_cache + loff, temp_value_cache, num_selected * kv_dim * sizeof(float));

    // Update policy state
    policy->tokens_in_use = num_selected;
    policy->sequence_length = num_selected;

    // Cleanup
    free(attention_weights);
    free(smoothed_scores);
    free(selected_indices);
    free(temp_key_cache);
    free(temp_value_cache);

    return num_selected;
}
