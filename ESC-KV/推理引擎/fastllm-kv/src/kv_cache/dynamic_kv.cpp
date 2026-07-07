#include "kv_cache/dynamic_kv.h"

#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace fastllm {
namespace {

struct ScoreIndex {
    float score = 0.0f;
    int index = 0;
};

struct ClusterRank {
    int cluster_id = 0;
    float attention = 0.0f;
};

struct TokenRank {
    int token_idx = 0;
    float attention = 0.0f;
};

std::mutex g_dynamic_kv_registry_mutex;
std::unordered_map<long long, std::shared_ptr<DynamicKVState>> g_dynamic_kv_registry;

static int ClampNonNeg(int v) {
    return v < 0 ? 0 : v;
}

static float ClampFloat(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static int ClampInt(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static bool IsPromptProtected(const DynamicKVConfig &cfg, int original_pos, int prompt_len) {
    if (prompt_len <= 0 || original_pos < 0 || original_pos >= prompt_len) {
        return false;
    }

    int sink = std::min(std::max(cfg.sink_tokens, 0), prompt_len);
    int prefix_keep = prompt_len / 8;
    prefix_keep = ClampInt(prefix_keep, sink, 128);
    if (prefix_keep < 16 && prompt_len >= 16) prefix_keep = 16;
    if (prefix_keep > prompt_len) prefix_keep = prompt_len;

    int query_len = cfg.instruction_length;
    if (query_len <= 0) query_len = 64;
    query_len = ClampInt(query_len, 0, 256);
    if (query_len > prompt_len - prefix_keep) {
        query_len = prompt_len - prefix_keep;
    }
    if (query_len < 0) query_len = 0;

    int query_start = prompt_len - query_len;
    int neighbor_keep = ClampInt(cfg.window_size, 16, 128);
    if (neighbor_keep > query_start - prefix_keep) {
        neighbor_keep = query_start - prefix_keep;
    }
    if (neighbor_keep < 0) neighbor_keep = 0;
    int neighbor_start = query_start - neighbor_keep;
    if (neighbor_start < prefix_keep) neighbor_start = prefix_keep;

    return original_pos < prefix_keep ||
           original_pos >= query_start ||
           (original_pos >= neighbor_start && original_pos < query_start);
}

static int PromptProtectedCount(const DynamicKVConfig &cfg, int prompt_len) {
    int count = 0;
    for (int pos = 0; pos < prompt_len; pos++) {
        if (IsPromptProtected(cfg, pos, prompt_len)) {
            count++;
        }
    }
    return count;
}

static float GetDataAsFloat(const Data &d, uint64_t idx) {
    if (d.dataType == DataType::FLOAT32) {
        return ((const float *)d.cpuData)[idx];
    }
    if (d.dataType == DataType::FLOAT16) {
        return half_to_float(((const uint16_t *)d.cpuData)[idx]);
    }
    return 0.0f;
}

static void CopyTokenSlice(const Data &src, int src_token, Data &dst, int dst_token) {
    // src/dst: [kv_heads, seq, head_dim] in CPU memory.
    int heads = src.dims[0];
    int head_dim = src.dims[2];
    int unit = src.unitSize; // bytes per element (float32=4, float16=2)

    for (int h = 0; h < heads; h++) {
        uint64_t src_off = (uint64_t)h * src.strides[0] + (uint64_t)src_token * src.strides[1];
        uint64_t dst_off = (uint64_t)h * dst.strides[0] + (uint64_t)dst_token * dst.strides[1];
        std::memcpy(dst.cpuData + dst_off * unit,
                    src.cpuData + src_off * unit,
                    (size_t)head_dim * (size_t)unit);
    }
}

static void BuildStridesFromExpansion(const std::vector<int> &expansionDims, std::vector<uint64_t> &strides) {
    strides.assign(expansionDims.size(), 1);
    if (expansionDims.empty()) {
        return;
    }
    strides.back() = 1;
    for (int i = (int)expansionDims.size() - 2; i >= 0; i--) {
        strides[i] = (uint64_t)expansionDims[i + 1] * strides[i + 1];
    }
}

static void EnsureTokenMetaCapacity(DynamicKVLayerState &ls, int need) {
    if ((int)ls.token_data.size() < need) {
        ls.token_data.resize(need);
    }
    if ((int)ls.token_positions.size() < need) {
        ls.token_positions.resize(need, 0);
    }
}

static float ComputeLayerDecayAverageCapacity(const std::vector<DynamicKVLayerState> &layers) {
    if (layers.empty()) {
        return 1.0f;
    }
    float total = 0.0f;
    for (auto &l : layers) {
        total += (float)std::max(l.max_capacity, 1);
    }
    float avg = total / (float)layers.size();
    return avg > 0.0f ? avg : 1.0f;
}

static float CalculateTokenScore(const DynamicKVState &state, int layer, int token_idx) {
    const DynamicKVLayerState &ls = state.layers[layer];
    const int recent_window = std::max(state.cfg.window_size, 1);

    // Branch-1 style weights from llama2.c (balanced, no layer penalty).
    const float alpha = 0.35f;   // accumulated attention
    const float beta = 0.15f;    // recent bonus
    const float gamma = 0.20f;   // protection bonus
    const float epsilon = 0.30f; // predictive + access frequency

    float score = 0.0f;

    if (token_idx >= 0 && token_idx < (int)ls.token_data.size()) {
        score += alpha * ls.token_data[token_idx].accumulated_weight;
    }

    int original_pos = token_idx;
    if (token_idx >= 0 && token_idx < (int)ls.token_positions.size()) {
        original_pos = ls.token_positions[token_idx];
    }
    int age = state.current_pos - original_pos;
    float recent_bonus = std::exp(-(float)age / (float)recent_window);
    score += beta * recent_bonus;

    float protection_bonus = 0.0f;
    if (age >= 0 && age < recent_window) {
        protection_bonus += 999.0f;
    }
    if (original_pos < state.prompt_length) {
        protection_bonus += 2.0f;
    }
    score += gamma * protection_bonus;

    float predictive_and_access = 0.0f;
    if (token_idx >= 0 && token_idx < (int)ls.token_data.size()) {
        float trend = ls.token_data[token_idx].attention_trend;
        if (trend > 0.0f) {
            predictive_and_access += std::min(trend * 10.0f, 1.0f);
        }
        float access_freq = ls.token_data[token_idx].access_frequency;
        float denom = (float)std::max(ls.max_capacity, 1);
        float access_ratio = std::min(access_freq / denom, 1.0f);
        predictive_and_access += access_ratio * 0.8f;
    }
    score += epsilon * predictive_and_access;

    return score;
}

static float CalculateShannonEntropy(const float *attention_scores, int seq_len) {
    if (!attention_scores || seq_len <= 0) {
        return 0.0f;
    }
    float entropy = 0.0f;
    for (int i = 0; i < seq_len; i++) {
        float p = attention_scores[i];
        if (p > 1e-9f) {
            entropy -= p * std::log2(p);
        }
    }
    return entropy;
}

static float ComputePrefillLayerEntropyFromLastQuery(const DynamicKVState &state,
                                                    const Data &pastKey,
                                                    const float *q_last,
                                                    int seq_len) {
    if (!q_last || seq_len <= 0) {
        return 0.0f;
    }
    if (state.n_heads <= 0 || state.n_kv_heads <= 0 || state.head_dim <= 0) {
        return 0.0f;
    }

    const int n_heads = state.n_heads;
    const int n_kv_heads = state.n_kv_heads;
    const int head_dim = state.head_dim;
    const int kv_mul = std::max(1, n_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<float> prob;
    prob.resize((size_t)seq_len);

    float entropy_sum = 0.0f;

    for (int h = 0; h < n_heads; h++) {
        const int kv_head = h / kv_mul;
        const float *q_head = q_last + (size_t)h * (size_t)head_dim;

        float max_score = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < seq_len; t++) {
            uint64_t base = (uint64_t)kv_head * pastKey.strides[0] + (uint64_t)t * pastKey.strides[1];
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += q_head[d] * GetDataAsFloat(pastKey, base + (uint64_t)d);
            }
            float score = dot * scale;
            if (score > max_score) max_score = score;
            prob[(size_t)t] = score;
        }

        float sum = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            float v = std::exp(prob[(size_t)t] - max_score);
            prob[(size_t)t] = v;
            sum += v;
        }
        if (sum <= 1e-9f) {
            continue;
        }
        float inv_sum = 1.0f / sum;
        for (int t = 0; t < seq_len; t++) {
            prob[(size_t)t] *= inv_sum;
        }

        entropy_sum += CalculateShannonEntropy(prob.data(), seq_len);
    }

    float avg_entropy = entropy_sum / (float)std::max(n_heads, 1);
    float max_entropy = std::log2((float)seq_len);
    if (max_entropy > 1e-9f) {
        avg_entropy /= max_entropy;
    } else {
        avg_entropy = 0.0f;
    }
    if (avg_entropy < 0.0f) avg_entropy = 0.0f;
    if (avg_entropy > 1.0f) avg_entropy = 1.0f;
    return avg_entropy;
}

static int ComputeBasePyramidBudget(const DynamicKVConfig &cfg, int layer, int n_layers) {
    // kv_cache_manager.c::compute_base_pyramid_budget (max budget applies to layer 0).
    const int L = std::max(n_layers, 1);
    const int max_layer_budget = std::max(cfg.semantic_base_budget, 0);
    const int min_base_budget = 80;

    float ratio = (float)(L - layer + 1) / (float)(L + 1);
    float base = (float)max_layer_budget * ratio;
    if ((int)base < min_base_budget) {
        base = (float)min_base_budget;
    }
    return (int)base;
}

static void AllocateGlobalBudgets(DynamicKVState &state, float H_mean, int prompt_len) {
    const int L = std::max(state.n_layers, 0);
    if (L <= 0) {
        return;
    }

    if (H_mean < 1e-9f) H_mean = 1.0f;
    const int protected_count = PromptProtectedCount(state.cfg, prompt_len);

    int global_target = 0;
    float candidate_sum = 0.0f;
    float max_variance = 0.0f;
    std::vector<float> candidate((size_t)L, 0.0f);
    std::vector<float> priority((size_t)L, 0.0f);
    std::vector<int> min_budget((size_t)L, 0);
    std::vector<int> max_budget((size_t)L, 0);
    std::vector<int> budget((size_t)L, 0);

    for (int l = 0; l < L; l++) {
        DynamicKVLayerState &ls = state.layers[(size_t)l];
        if (ls.base_budget <= 0) {
            ls.base_budget = ComputeBasePyramidBudget(state.cfg, l, L);
        }
        global_target += std::max(ls.base_budget, 0);
        if (ls.cluster_intra_variance > max_variance) {
            max_variance = ls.cluster_intra_variance;
        }
    }
    if (global_target <= 0) {
        global_target = std::max(state.cfg.semantic_base_budget, 1) * L;
    }

    int sum_min = 0;
    for (int l = 0; l < L; l++) {
        DynamicKVLayerState &ls = state.layers[(size_t)l];
        int base = std::max(ls.base_budget, 1);
        float H_l = ls.average_attention_entropy;
        float entropy_ratio = (H_l > 1e-9f) ? (H_l / H_mean) : 1.0f;
        if (entropy_ratio < 0.05f) entropy_ratio = 0.05f;

        candidate[(size_t)l] = (float)base * std::pow(entropy_ratio, std::max(state.cfg.entropy_alpha, 0.0f));
        if (candidate[(size_t)l] < 1.0f) candidate[(size_t)l] = (float)base;
        candidate_sum += candidate[(size_t)l];

        int lo = (int)((float)state.cfg.semantic_base_budget * state.cfg.min_layer_budget_ratio);
        if (lo < 20) lo = 20;
        if (lo < protected_count) lo = protected_count;
        if (prompt_len > 0 && lo > prompt_len) lo = prompt_len;
        min_budget[(size_t)l] = lo;

        int hi = state.cfg.semantic_base_budget * 2;
        if (hi <= 0) hi = base * 2;
        if (prompt_len > 0 && hi > prompt_len) hi = prompt_len;
        if (hi < lo) hi = lo;
        max_budget[(size_t)l] = hi;

        float variance_ratio = (max_variance > 1e-9f) ? (ls.cluster_intra_variance / max_variance) : 0.0f;
        priority[(size_t)l] = entropy_ratio + variance_ratio;
        sum_min += lo;
    }

    if (global_target < sum_min) {
        global_target = sum_min;
    }

    float scale = (candidate_sum > 1e-9f) ? ((float)global_target / candidate_sum) : 1.0f;
    int total_budget = 0;
    for (int l = 0; l < L; l++) {
        int b = (int)std::floor(candidate[(size_t)l] * scale + 0.5f);
        b = ClampInt(b, min_budget[(size_t)l], max_budget[(size_t)l]);
        budget[(size_t)l] = b;
        total_budget += b;
    }

    while (total_budget > global_target) {
        int worst = -1;
        float worst_priority = std::numeric_limits<float>::infinity();
        for (int l = 0; l < L; l++) {
            if (budget[(size_t)l] <= min_budget[(size_t)l]) continue;
            if (priority[(size_t)l] < worst_priority) {
                worst_priority = priority[(size_t)l];
                worst = l;
            }
        }
        if (worst < 0) break;
        int delta = std::min(total_budget - global_target,
                             budget[(size_t)worst] - min_budget[(size_t)worst]);
        budget[(size_t)worst] -= delta;
        total_budget -= delta;
    }

    while (total_budget < global_target) {
        int best = -1;
        float best_priority = -1.0f;
        for (int l = 0; l < L; l++) {
            if (budget[(size_t)l] >= max_budget[(size_t)l]) continue;
            if (priority[(size_t)l] > best_priority) {
                best_priority = priority[(size_t)l];
                best = l;
            }
        }
        if (best < 0) break;
        int delta = std::min(global_target - total_budget,
                             max_budget[(size_t)best] - budget[(size_t)best]);
        budget[(size_t)best] += delta;
        total_budget += delta;
    }

    for (int l = 0; l < L; l++) {
        DynamicKVLayerState &ls = state.layers[(size_t)l];
        ls.budget = budget[(size_t)l];
        ls.max_capacity = ls.budget + 2 * state.cfg.window_size;
    }
}

static int ChooseNumClustersHeuristic(int seq_len, int target_cluster_size) {
    if (seq_len < 8) return 2;

    int k_min = 2;
    int k_max = seq_len / 4;

    int adaptive_k_min = (int)std::sqrt((float)seq_len / 2.0f);
    if (adaptive_k_min > k_min) k_min = adaptive_k_min;

    if (k_max > 100) k_max = 100;
    if (k_max < k_min) k_max = k_min;

    if (seq_len < 20) {
        k_min = 2;
        k_max = seq_len / 3;
        if (k_max < 2) k_max = 2;
        if (k_max < k_min) k_max = k_min;
    }

    if (target_cluster_size <= 0) target_cluster_size = 32;
    int k = (seq_len + target_cluster_size - 1) / target_cluster_size;
    if (k < k_min) k = k_min;
    if (k > k_max) k = k_max;
    return k;
}

static inline uint32_t XorShift32(uint32_t &state) {
    // xorshift32
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static inline int RngInt(uint32_t &state, int n) {
    if (n <= 0) return 0;
    return (int)(XorShift32(state) % (uint32_t)n);
}

static inline float RngFloat01(uint32_t &state) {
    return (float)XorShift32(state) / (float)UINT32_MAX;
}

static float CosineSimilarity(const float *a, const float *b, int dim) {
    float dot = 0.0f;
    float na = 0.0f;
    float nb = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    na = std::sqrt(na);
    nb = std::sqrt(nb);
    if (na < 1e-9f || nb < 1e-9f) {
        return 0.0f;
    }
    return dot / (na * nb);
}

static float CosineDistance(const float *a, const float *b, int dim) {
    return 1.0f - CosineSimilarity(a, b, dim);
}

static void KmeansPlusPlusInit(const float *X, int n, int dim, int k, float *centers, uint32_t &rng) {
    if (!X || !centers || n <= 0 || dim <= 0 || k <= 0) {
        return;
    }
    if (k > n) k = n;

    std::vector<uint8_t> selected((size_t)n, 0);
    int first = RngInt(rng, n);
    selected[(size_t)first] = 1;
    std::memcpy(centers, X + (size_t)first * (size_t)dim, (size_t)dim * sizeof(float));

    std::vector<float> min_dist((size_t)n, 0.0f);
    for (int i = 0; i < n; i++) {
        if (selected[(size_t)i]) {
            min_dist[(size_t)i] = 0.0f;
        } else {
            float dist = CosineDistance(X + (size_t)i * (size_t)dim, X + (size_t)first * (size_t)dim, dim);
            min_dist[(size_t)i] = dist * dist;
        }
    }

    for (int c = 1; c < k; c++) {
        float total = 0.0f;
        for (int i = 0; i < n; i++) {
            total += min_dist[(size_t)i];
        }

        int chosen = -1;
        if (total < 1e-9f) {
            for (int i = 0; i < n; i++) {
                if (!selected[(size_t)i]) {
                    chosen = i;
                    break;
                }
            }
            if (chosen < 0) chosen = n - 1;
        } else {
            float r = RngFloat01(rng) * total;
            float cumsum = 0.0f;
            chosen = n - 1;
            for (int i = 0; i < n; i++) {
                cumsum += min_dist[(size_t)i];
                if (cumsum >= r) {
                    chosen = i;
                    break;
                }
            }
        }

        selected[(size_t)chosen] = 1;
        std::memcpy(centers + (size_t)c * (size_t)dim,
                    X + (size_t)chosen * (size_t)dim,
                    (size_t)dim * sizeof(float));

        for (int i = 0; i < n; i++) {
            if (selected[(size_t)i]) continue;
            float dist = CosineDistance(X + (size_t)i * (size_t)dim, X + (size_t)chosen * (size_t)dim, dim);
            float d2 = dist * dist;
            if (d2 < min_dist[(size_t)i]) {
                min_dist[(size_t)i] = d2;
            }
        }
    }
}

static int AssignSamplesToNearestCenter(const float *X, int n, int dim, const float *centers, int k, int *assignments) {
    int changed = 0;
    for (int i = 0; i < n; i++) {
        const float *vec = X + (size_t)i * (size_t)dim;
        int nearest = 0;
        float min_dist = 0.0f;
        {
            const float *c0 = centers;
            for (int d = 0; d < dim; d++) {
                float diff = vec[d] - c0[d];
                min_dist += diff * diff;
            }
        }
        for (int c = 1; c < k; c++) {
            const float *cc = centers + (size_t)c * (size_t)dim;
            float dist = 0.0f;
            for (int d = 0; d < dim; d++) {
                float diff = vec[d] - cc[d];
                dist += diff * diff;
            }
            if (dist < min_dist) {
                min_dist = dist;
                nearest = c;
            }
        }
        if (assignments[i] != nearest) {
            assignments[i] = nearest;
            changed++;
        }
    }
    return changed;
}

static float UpdateCentersAndObjective(const float *X,
                                      int n,
                                      int dim,
                                      float *centers,
                                      int k,
                                      const int *assignments,
                                      uint32_t &rng) {
    std::vector<float> sums((size_t)k * (size_t)dim, 0.0f);
    std::vector<int> counts((size_t)k, 0);

    for (int i = 0; i < n; i++) {
        int c = assignments[i];
        if (c < 0 || c >= k) continue;
        const float *vec = X + (size_t)i * (size_t)dim;
        float *sum = sums.data() + (size_t)c * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            sum[d] += vec[d];
        }
        counts[(size_t)c] += 1;
    }

    for (int c = 0; c < k; c++) {
        float *center = centers + (size_t)c * (size_t)dim;
        int cnt = counts[(size_t)c];
        if (cnt > 0) {
            float inv = 1.0f / (float)cnt;
            const float *sum = sums.data() + (size_t)c * (size_t)dim;
            for (int d = 0; d < dim; d++) {
                center[d] = sum[d] * inv;
            }
        } else {
            int ridx = RngInt(rng, n);
            std::memcpy(center, X + (size_t)ridx * (size_t)dim, (size_t)dim * sizeof(float));
        }
    }

    float obj = 0.0f;
    for (int i = 0; i < n; i++) {
        int c = assignments[i];
        if (c < 0 || c >= k) continue;
        const float *vec = X + (size_t)i * (size_t)dim;
        const float *center = centers + (size_t)c * (size_t)dim;
        float dist = 0.0f;
        for (int d = 0; d < dim; d++) {
            float diff = vec[d] - center[d];
            dist += diff * diff;
        }
        obj += dist;
    }
    return obj;
}

static bool KmeansFixedKBestOfN(const float *X,
                               int n,
                               int dim,
                               int k,
                               int max_iterations,
                               float tolerance,
                               int n_init,
                               uint32_t base_seed,
                               std::vector<int> &out_assignments,
                               std::vector<float> &out_centers) {
    if (!X || n <= 0 || dim <= 0 || k <= 0) {
        return false;
    }
    if (k > n) k = n;
    if (k < 2) k = 2;
    if (max_iterations <= 0) max_iterations = 1;
    if (tolerance < 0.0f) tolerance = 0.0f;
    if (n_init <= 0) n_init = 1;

    std::vector<int> best_assign;
    std::vector<float> best_centers;
    float best_obj = std::numeric_limits<float>::infinity();
    bool found = false;

    std::vector<int> assignments((size_t)n, -1);
    std::vector<float> centers((size_t)k * (size_t)dim, 0.0f);

    for (int init = 0; init < n_init; init++) {
        uint32_t rng = base_seed ^ (uint32_t)init * 0xA511E9B3u;
        KmeansPlusPlusInit(X, n, dim, k, centers.data(), rng);
        std::fill(assignments.begin(), assignments.end(), -1);

        float prev_obj = std::numeric_limits<float>::infinity();
        float obj = std::numeric_limits<float>::infinity();

        for (int iter = 0; iter < max_iterations; iter++) {
            (void)AssignSamplesToNearestCenter(X, n, dim, centers.data(), k, assignments.data());
            obj = UpdateCentersAndObjective(X, n, dim, centers.data(), k, assignments.data(), rng);
            if (std::fabs(prev_obj - obj) < tolerance) {
                break;
            }
            prev_obj = obj;
        }

        if (std::isfinite(obj) && (!found || obj < best_obj)) {
            found = true;
            best_obj = obj;
            best_assign = assignments;
            best_centers = centers;
        }
    }

    if (!found) {
        return false;
    }
    out_assignments = std::move(best_assign);
    out_centers = std::move(best_centers);
    return true;
}

static int SelectRecentTokensInRange(int start, int end, int budget, int *selected_tokens) {
    if (!selected_tokens || budget <= 0) return 0;
    if (end < start) end = start;
    int len = end - start;
    if (len <= 0) return 0;
    if (budget > len) budget = len;
    int begin = end - budget;
    int out = 0;
    for (int i = begin; i < end; i++) {
        selected_tokens[out++] = i;
    }
    return out;
}

static std::vector<float> ComputeClusterQueryAttention(const DynamicKVState &state,
                                                      const DynamicKVLayerState &ls,
                                                      const std::vector<float> &X,
                                                      int sink,
                                                      int cluster_seq_len,
                                                      int instruction_q_len,
                                                      int recent_q_len) {
    const int num_clusters = (int)ls.clusters.size();
    if (num_clusters <= 0) return {};
    if (ls.prefill_query_len <= 0 || ls.prefill_queries.empty()) return {};
    if (state.query_dim <= 0 || state.kv_dim <= 0) return {};

    int total_q = ls.prefill_query_len;
    if (instruction_q_len < 0) instruction_q_len = 0;
    if (instruction_q_len > total_q) instruction_q_len = total_q;
    if (recent_q_len < 0) recent_q_len = 0;
    if (recent_q_len > total_q - instruction_q_len) recent_q_len = total_q - instruction_q_len;
    if (instruction_q_len == 0 && recent_q_len == 0) return {};

    float beta = ClampFloat(state.cfg.cluster_importance_beta, 0.0f, 1.0f);
    float variance_gamma = std::max(0.0f, state.cfg.cluster_variance_gamma);

    int inst_start = total_q - instruction_q_len;
    int inst_end = total_q;
    int recent_end = inst_start;
    int recent_start = inst_start - recent_q_len;

    float w_inst = (instruction_q_len > 0) ? beta : 0.0f;
    float w_recent = (recent_q_len > 0) ? (1.0f - beta) : 0.0f;
    float w_sum = w_inst + w_recent;
    if (w_sum > 1e-9f) {
        w_inst /= w_sum;
        w_recent /= w_sum;
    }

    const int n_heads = state.n_heads;
    const int n_kv_heads = state.n_kv_heads;
    const int head_dim = state.head_dim;
    const int kv_mul = std::max(1, n_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<float> cluster_attention((size_t)num_clusters, 0.0f);
    std::vector<float> cluster_variance;
    if (variance_gamma > 1e-9f) {
        cluster_variance.assign((size_t)num_clusters, 0.0f);
    }

    float var_sum = 0.0f;
    int var_count = 0;

    for (int c = 0; c < num_clusters; c++) {
        const DynamicKVCluster &cluster = ls.clusters[(size_t)c];
        if (cluster.center.empty() || cluster.token_indices.empty()) {
            cluster_attention[(size_t)c] = 0.0f;
            continue;
        }

        float inst_total = 0.0f;
        float recent_total = 0.0f;

        for (int q_idx = inst_start; q_idx < inst_end; q_idx++) {
            const float *qvec = ls.prefill_queries.data() + (size_t)q_idx * (size_t)state.query_dim;
            float head_sum = 0.0f;
            for (int h = 0; h < n_heads; h++) {
                int kv_head = h / kv_mul;
                const float *q_head = qvec + (size_t)h * (size_t)head_dim;
                const float *k_head = cluster.center.data() + (size_t)kv_head * (size_t)head_dim;
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += q_head[d] * k_head[d];
                }
                score *= scale;
                head_sum += std::exp(score);
            }
            inst_total += head_sum / (float)std::max(n_heads, 1);
        }

        for (int q_idx = recent_start; q_idx < recent_end; q_idx++) {
            const float *qvec = ls.prefill_queries.data() + (size_t)q_idx * (size_t)state.query_dim;
            float head_sum = 0.0f;
            for (int h = 0; h < n_heads; h++) {
                int kv_head = h / kv_mul;
                const float *q_head = qvec + (size_t)h * (size_t)head_dim;
                const float *k_head = cluster.center.data() + (size_t)kv_head * (size_t)head_dim;
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += q_head[d] * k_head[d];
                }
                score *= scale;
                head_sum += std::exp(score);
            }
            recent_total += head_sum / (float)std::max(n_heads, 1);
        }

        float imp_inst = (instruction_q_len > 0) ? (inst_total / (float)instruction_q_len) : 0.0f;
        float imp_recent = (recent_q_len > 0) ? (recent_total / (float)recent_q_len) : 0.0f;
        cluster_attention[(size_t)c] = w_inst * imp_inst + w_recent * imp_recent;

        if (!cluster_variance.empty()) {
            float var = 0.0f;
            for (int token_idx : cluster.token_indices) {
                int rel = token_idx - sink;
                if (rel < 0 || rel >= cluster_seq_len) continue;
                const float *key = X.data() + (size_t)rel * (size_t)state.kv_dim;
                float dist = 0.0f;
                for (int d = 0; d < state.kv_dim; d++) {
                    float diff = key[d] - cluster.center[(size_t)d];
                    dist += diff * diff;
                }
                var += dist;
            }
            var /= (float)std::max((int)cluster.token_indices.size(), 1);
            cluster_variance[(size_t)c] = var;
            var_sum += var;
            var_count++;
        }
    }

    if (!cluster_variance.empty() && var_count > 0) {
        float avg_var = var_sum / (float)var_count;
        float denom = avg_var + 1e-9f;
        for (int c = 0; c < num_clusters; c++) {
            const DynamicKVCluster &cluster = ls.clusters[(size_t)c];
            if (cluster.token_indices.empty()) continue;
            float ratio = cluster_variance[(size_t)c] / denom;
            float penalty = 1.0f / (1.0f + variance_gamma * ratio);
            cluster_attention[(size_t)c] *= penalty;
        }
    }

    float total = 0.0f;
    for (float v : cluster_attention) total += v;
    if (total > 1e-9f) {
        float inv = 1.0f / total;
        for (float &v : cluster_attention) v *= inv;
    }
    return cluster_attention;
}

static std::vector<TokenRank> ComputeTokenQueryAttention(const DynamicKVState &state,
                                                        const DynamicKVLayerState &ls,
                                                        const std::vector<float> &X,
                                                        int sink,
                                                        int cluster_seq_len,
                                                        const DynamicKVCluster &cluster) {
    if (ls.prefill_query_len <= 0 || ls.prefill_queries.empty()) return {};
    if (cluster.token_indices.empty()) return {};

    const int n_heads = state.n_heads;
    const int n_kv_heads = state.n_kv_heads;
    const int head_dim = state.head_dim;
    const int kv_mul = std::max(1, n_heads / n_kv_heads);
    const float scale = 1.0f / std::sqrt((float)head_dim);

    int q_len = ls.prefill_query_len;

    std::vector<TokenRank> ranks;
    ranks.reserve(cluster.token_indices.size());

    for (int token_idx : cluster.token_indices) {
        int rel = token_idx - sink;
        if (rel < 0 || rel >= cluster_seq_len) continue;
        const float *token_key = X.data() + (size_t)rel * (size_t)state.kv_dim;

        float total_att = 0.0f;
        for (int q_idx = 0; q_idx < q_len; q_idx++) {
            const float *qvec = ls.prefill_queries.data() + (size_t)q_idx * (size_t)state.query_dim;
            float head_sum = 0.0f;
            for (int h = 0; h < n_heads; h++) {
                int kv_head = h / kv_mul;
                const float *q_head = qvec + (size_t)h * (size_t)head_dim;
                const float *k_head = token_key + (size_t)kv_head * (size_t)head_dim;
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += q_head[d] * k_head[d];
                }
                score *= scale;
                head_sum += std::exp(score);
            }
            total_att += head_sum / (float)std::max(n_heads, 1);
        }

        TokenRank tr;
        tr.token_idx = token_idx;
        tr.attention = total_att / (float)std::max(q_len, 1);
        ranks.push_back(tr);
    }

    std::sort(ranks.begin(), ranks.end(), [](const TokenRank &a, const TokenRank &b) {
        return a.attention > b.attention;
    });

    return ranks;
}

static int RefinedClusterSelection(const DynamicKVState &state,
                                  int layer,
                                  const std::vector<float> &X,
                                  int sink,
                                  int cluster_end,
                                  int budget,
                                  int *selected_tokens) {
    if (!selected_tokens || budget <= 0) return 0;
    const DynamicKVLayerState &ls = state.layers[layer];

    int cluster_start = sink;
    if (cluster_end < cluster_start) cluster_end = cluster_start;
    int cluster_len = cluster_end - cluster_start;
    if (budget > cluster_len) budget = cluster_len;
    if (budget <= 0) return 0;

    // Fast path for early layers (matches semantic_kv_manager_optimized.c).
    if (layer <= 1) {
        return SelectRecentTokensInRange(cluster_start, cluster_end, budget, selected_tokens);
    }

    int total_q = ls.prefill_query_len;
    int instruction_q_len = state.cfg.instruction_length;
    if (instruction_q_len <= 0) instruction_q_len = 64;
    if (instruction_q_len > total_q) instruction_q_len = total_q;

    int recent_q_len = state.cfg.window_size;
    if (recent_q_len < 0) recent_q_len = 0;
    if (recent_q_len > total_q - instruction_q_len) recent_q_len = total_q - instruction_q_len;
    if (recent_q_len < 0) recent_q_len = 0;

    std::vector<float> cluster_attention = ComputeClusterQueryAttention(
        state, ls, X, sink, cluster_end - sink, instruction_q_len, recent_q_len);
    if (cluster_attention.empty()) {
        return SelectRecentTokensInRange(cluster_start, cluster_end, budget, selected_tokens);
    }

    int num_clusters = (int)ls.clusters.size();
    std::vector<ClusterRank> ranks;
    ranks.resize((size_t)num_clusters);
    for (int c = 0; c < num_clusters; c++) {
        ranks[(size_t)c].cluster_id = c;
        ranks[(size_t)c].attention = cluster_attention[(size_t)c];
    }
    std::sort(ranks.begin(), ranks.end(), [](const ClusterRank &a, const ClusterRank &b) {
        return a.attention > b.attention;
    });

    int keep = 0;
    int remaining = budget;
    for (int r = 0; r < num_clusters && remaining > 0; r++) {
        int c = ranks[(size_t)r].cluster_id;
        const DynamicKVCluster &cluster = ls.clusters[(size_t)c];
        if (cluster.token_indices.empty()) continue;

        if ((int)cluster.token_indices.size() <= remaining) {
            for (int t : cluster.token_indices) {
                if (keep >= budget) break;
                selected_tokens[keep++] = t;
                remaining--;
            }
        } else {
            std::vector<TokenRank> token_ranks = ComputeTokenQueryAttention(
                state, ls, X, sink, cluster_end - sink, cluster);
            for (auto &tr : token_ranks) {
                if (remaining <= 0 || keep >= budget) break;
                selected_tokens[keep++] = tr.token_idx;
                remaining--;
            }
            break;
        }
    }

    std::sort(selected_tokens, selected_tokens + keep);
    return keep;
}

static void ReplaceKVBuffersWithCompacted(Data &pastKey,
                                         Data &pastValue,
                                         int max_capacity,
                                         const std::vector<int> &keep_indices) {
    int keep_count = (int)keep_indices.size();
    if (keep_count <= 0) {
        return;
    }

    Data newKey(pastKey.dataType), newValue(pastValue.dataType);
    newKey.ToDevice(DataDevice::CPU);
    newValue.ToDevice(DataDevice::CPU);

    int heads = pastKey.dims[0];
    int head_dim = pastKey.dims[2];
    newKey.Expansion({heads, max_capacity, head_dim});
    newValue.Expansion({heads, max_capacity, head_dim});
    newKey.Resize({heads, keep_count, head_dim});
    newValue.Resize({heads, keep_count, head_dim});

    newKey.isKVCache = pastKey.isKVCache;
    newKey.cacheUid = pastKey.cacheUid;
    newValue.isKVCache = pastValue.isKVCache;
    newValue.cacheUid = pastValue.cacheUid;

    for (int i = 0; i < keep_count; i++) {
        CopyTokenSlice(pastKey, keep_indices[(size_t)i], newKey, i);
        CopyTokenSlice(pastValue, keep_indices[(size_t)i], newValue, i);
    }

    if (!pastKey.isFake && pastKey.cpuData) {
        delete[] pastKey.cpuData;
    }
    if (!pastValue.isFake && pastValue.cpuData) {
        delete[] pastValue.cpuData;
    }
    pastKey.cpuData = newKey.cpuData;
    pastValue.cpuData = newValue.cpuData;
    newKey.isFake = true;
    newValue.isFake = true;

    pastKey.dataDevice = DataDevice::CPU;
    pastValue.dataDevice = DataDevice::CPU;
    pastKey.expansionDims = {heads, max_capacity, head_dim};
    pastValue.expansionDims = {heads, max_capacity, head_dim};
    pastKey.dims = {heads, keep_count, head_dim};
    pastValue.dims = {heads, keep_count, head_dim};
    BuildStridesFromExpansion(pastKey.expansionDims, pastKey.strides);
    BuildStridesFromExpansion(pastValue.expansionDims, pastValue.strides);
    pastKey.expansionSize = pastKey.strides[0] * (uint64_t)pastKey.expansionDims[0];
    pastValue.expansionSize = pastValue.strides[0] * (uint64_t)pastValue.expansionDims[0];
    pastKey.UpdateUnitSize();
    pastValue.UpdateUnitSize();
}

static int EnsureHybridWorkspace(DynamicKVLayerState &ls,
                                int history_len,
                                int keep_history,
                                int num_clusters,
                                int kv_dim) {
    if (history_len < 0) history_len = 0;
    if (keep_history < 0) keep_history = 0;
    if (num_clusters < 0) num_clusters = 0;
    if (kv_dim < 0) kv_dim = 0;

    if ((int)ls.ws_token_scores.size() < history_len) {
        ls.ws_token_scores.resize((size_t)history_len);
    }
    if ((int)ls.ws_selected_mask.size() < history_len) {
        ls.ws_selected_mask.resize((size_t)history_len);
    }
    if ((int)ls.ws_selected_history.size() < keep_history) {
        ls.ws_selected_history.resize((size_t)keep_history);
    }
    if ((int)ls.ws_cluster_counts.size() < num_clusters) {
        ls.ws_cluster_counts.resize((size_t)num_clusters);
    }
    if ((int)ls.ws_cluster_importance.size() < num_clusters) {
        ls.ws_cluster_importance.resize((size_t)num_clusters);
    }
    if ((int)ls.ws_cluster_quota.size() < num_clusters) {
        ls.ws_cluster_quota.resize((size_t)num_clusters);
    }
    if ((int)ls.ws_cluster_sums.size() < num_clusters * kv_dim) {
        ls.ws_cluster_sums.resize((size_t)num_clusters * (size_t)kv_dim);
    }
    return 0;
}

} // namespace

std::shared_ptr<DynamicKVState> DynamicKVGetOrCreateState(long long session_id) {
    if (session_id == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_dynamic_kv_registry_mutex);
    auto &ptr = g_dynamic_kv_registry[session_id];
    if (ptr == nullptr) {
        ptr = std::make_shared<DynamicKVState>();
    }
    return ptr;
}

void DynamicKVEraseState(long long session_id) {
    if (session_id == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_dynamic_kv_registry_mutex);
    g_dynamic_kv_registry.erase(session_id);
}

DynamicKVConfig DynamicKVConfigFromGeneration(const GenerationConfig &gen) {
    DynamicKVConfig cfg;
    cfg.enabled = gen.enable_kv_cache_dynamic;
    cfg.semantic_base_budget = gen.kv_cache_budget;
    cfg.instruction_length = gen.kv_cache_query_length;
    cfg.enable_prefill_compression = gen.enable_kv_cache_dynamic && gen.kv_cache_enable_prefill_compress;
    cfg.enable_decode_eviction = gen.enable_kv_cache_dynamic && gen.kv_cache_enable_decode_evict;

    cfg.semantic_base_budget = std::max(cfg.semantic_base_budget, 0);
    cfg.instruction_length = std::max(cfg.instruction_length, 0);
    if (cfg.enabled) {
        // Keep KV-cache strategy knobs consistent with llama2.c runq.c (only B0 is configurable).
        cfg.window_size = 64;
        cfg.sink_tokens = 16;
        cfg.decode_attention_decay_lambda = 0.98f;
        cfg.enable_prefill_compression = true;
        cfg.enable_decode_eviction = true;
        if (cfg.instruction_length > 256) cfg.instruction_length = 256; // runq.c safety cap
    } else {
        // Not used when disabled, but keep legacy mapping for compatibility.
        cfg.window_size = std::max(gen.kv_cache_window, 0);
        cfg.sink_tokens = std::max(gen.kv_cache_sink_tokens, 0);
        cfg.decode_attention_decay_lambda = ClampFloat(gen.kv_cache_decay_lambda, 0.0f, 1.0f);
    }

    cfg.entropy_alpha = ClampFloat(cfg.entropy_alpha, 0.0f, 2.0f);
    cfg.min_layer_budget_ratio = ClampFloat(cfg.min_layer_budget_ratio, 0.0f, 1.0f);
    cfg.kmeans_tolerance = std::max(cfg.kmeans_tolerance, 0.0f);
    cfg.max_kmeans_iterations = std::max(cfg.max_kmeans_iterations, 1);
    cfg.prefill_k_selection_mode = std::max(cfg.prefill_k_selection_mode, 0);
    cfg.prefill_target_cluster_size = std::max(cfg.prefill_target_cluster_size, 1);
    cfg.prefill_kmeans_n_init = std::max(cfg.prefill_kmeans_n_init, 1);
    cfg.cluster_importance_beta = ClampFloat(cfg.cluster_importance_beta, 0.0f, 1.0f);
    cfg.cluster_variance_gamma = std::max(cfg.cluster_variance_gamma, 0.0f);

    return cfg;
}

void DynamicKVEnsureInitialized(DynamicKVState &state,
                               const DynamicKVConfig &cfg,
                               int n_layers,
                               int n_heads,
                               int n_kv_heads,
                               int head_dim) {
    if (n_layers <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        return;
    }

    const bool shape_changed =
        (state.n_layers != n_layers) ||
        (state.n_heads != n_heads) ||
        (state.n_kv_heads != n_kv_heads) ||
        (state.head_dim != head_dim);

    // If core knobs change during a session, previous budgets/clusters/token stats become invalid.
    const bool cfg_core_changed =
        (state.cfg.semantic_base_budget != cfg.semantic_base_budget) ||
        (state.cfg.window_size != cfg.window_size) ||
        (state.cfg.sink_tokens != cfg.sink_tokens) ||
        (state.cfg.instruction_length != cfg.instruction_length) ||
        (std::fabs(state.cfg.decode_attention_decay_lambda - cfg.decode_attention_decay_lambda) > 1e-6f) ||
        (state.cfg.enable_prefill_compression != cfg.enable_prefill_compression) ||
        (state.cfg.enable_decode_eviction != cfg.enable_decode_eviction);

    if (shape_changed || cfg_core_changed) {
        state.decode_started = false;
        state.prompt_length = 0;
        state.current_pos = 0;
        state.layers.clear();
    }

    state.cfg = cfg;
    state.n_layers = n_layers;
    state.n_heads = n_heads;
    state.n_kv_heads = n_kv_heads;
    state.head_dim = head_dim;
    state.query_dim = n_heads * head_dim;
    state.kv_dim = n_kv_heads * head_dim;

    if ((int)state.layers.size() != n_layers) {
        state.layers.assign((size_t)n_layers, DynamicKVLayerState());
    }

    // Placeholder budgets are only used before the first finalize(). After finalize, keep budgets/max_capacity
    // stable across decode steps, otherwise entropy-corrected budgets would be lost.
    if (!state.decode_started) {
        for (int l = 0; l < n_layers; l++) {
            int base = ComputeBasePyramidBudget(cfg, l, n_layers);
            state.layers[(size_t)l].base_budget = base;
            state.layers[(size_t)l].budget = base;
            state.layers[(size_t)l].max_capacity = base + 2 * cfg.window_size;
        }

        float avg_capacity = ComputeLayerDecayAverageCapacity(state.layers);
        for (int l = 0; l < n_layers; l++) {
            float cap = (float)std::max(state.layers[(size_t)l].max_capacity, 1);
            state.layers[(size_t)l].layer_decay_factor = std::sqrt(cap / avg_capacity);
        }
    }
}

void DynamicKVCachePrefillQueries(DynamicKVState &state, int layer, const Data &q) {
    if (!state.cfg.enabled) {
        return;
    }
    if (layer < 0 || layer >= state.n_layers) {
        return;
    }
    if (q.dataDevice != DataDevice::CPU) {
        return;
    }
    if (q.dims.size() != 3) {
        return;
    }
    if (q.dataType != DataType::FLOAT32 && q.dataType != DataType::FLOAT16) {
        return;
    }
    if (q.dims[0] != state.n_heads || q.dims[2] != state.head_dim) {
        return;
    }

    int seqlen = q.dims[1];
    if (seqlen <= 0) {
        return;
    }

    int instruction_len = state.cfg.instruction_length;
    if (instruction_len <= 0) instruction_len = 64;
    int capacity = instruction_len + std::max(0, state.cfg.window_size);
    if (capacity <= 0) {
        return;
    }
    int total_q = std::min(seqlen, capacity);
    int start = seqlen - total_q;

    DynamicKVLayerState &ls = state.layers[(size_t)layer];
    ls.prefill_queries.assign((size_t)total_q * (size_t)state.query_dim, 0.0f);
    ls.prefill_query_len = total_q;

    for (int t = 0; t < total_q; t++) {
        int src_t = start + t;
        float *dst = ls.prefill_queries.data() + (size_t)t * (size_t)state.query_dim;
        for (int h = 0; h < state.n_heads; h++) {
            uint64_t base = (uint64_t)h * q.strides[0] + (uint64_t)src_t * q.strides[1];
            for (int d = 0; d < state.head_dim; d++) {
                dst[(size_t)h * (size_t)state.head_dim + (size_t)d] = GetDataAsFloat(q, base + (uint64_t)d);
            }
        }
    }
}

template <typename GetKey, typename GetValue>
static void DynamicKVFinalizePrefillImpl(DynamicKVState &state,
                                         int kv_layers,
                                         GetKey getKey,
                                         GetValue getValue) {
    if (!state.cfg.enabled) {
        return;
    }
    if (kv_layers != state.n_layers) {
        return;
    }
    if (state.n_layers <= 0) {
        return;
    }

    int prompt_len = 0;
    Data &k0 = getKey(0);
    if (k0.dims.size() >= 2) {
        prompt_len = k0.dims[1];
    }
    if (prompt_len <= 0) {
        return;
    }
    state.prompt_length = prompt_len;

    // ===== 1) Per-layer entropy (approx: last query token) =====
    float sum_entropy_valid = 0.0f;
    int valid = 0;
    for (int l = 0; l < state.n_layers; l++) {
        DynamicKVLayerState &ls = state.layers[(size_t)l];
        ls.average_attention_entropy = 0.0f;

        Data &pastKey = getKey(l);
        if (pastKey.dataDevice != DataDevice::CPU ||
            pastKey.dims.size() != 3 ||
            pastKey.dims[1] <= 0 ||
            (pastKey.dataType != DataType::FLOAT32 && pastKey.dataType != DataType::FLOAT16)) {
            continue;
        }

        if (ls.prefill_query_len > 0 && (int)ls.prefill_queries.size() >= state.query_dim) {
            const float *q_last = ls.prefill_queries.data() +
                                  (size_t)(ls.prefill_query_len - 1) * (size_t)state.query_dim;
            float H = ComputePrefillLayerEntropyFromLastQuery(state, pastKey, q_last, pastKey.dims[1]);
            ls.average_attention_entropy = H;
            if (H > 1e-9f) {
                sum_entropy_valid += H;
                valid++;
            }
        }
    }

    float H_mean = (valid > 0) ? (sum_entropy_valid / (float)valid) : 1.0f;
    if (H_mean < 1e-6f) H_mean = 1.0f;

    float avg_entropy_all = 0.0f;
    for (int l = 0; l < state.n_layers; l++) {
        avg_entropy_all += state.layers[(size_t)l].average_attention_entropy;
    }
    avg_entropy_all /= (float)std::max(state.n_layers, 1);
    if (avg_entropy_all < 1e-6f) avg_entropy_all = H_mean;

    // ===== 2) Budgets (pyramid base + entropy correction + global normalization) =====
    for (int l = 0; l < state.n_layers; l++) {
        DynamicKVLayerState &ls = state.layers[(size_t)l];
        int base = ComputeBasePyramidBudget(state.cfg, l, state.n_layers);
        ls.base_budget = base;
        ls.cluster_intra_variance = 0.0f;
    }
    AllocateGlobalBudgets(state, H_mean, prompt_len);

    // ===== 3) Clustering and variance collection (per layer) =====
    for (int l = 0; l < state.n_layers; l++) {
        DynamicKVLayerState &ls = state.layers[(size_t)l];
        Data &pastKey = getKey(l);
        Data &pastValue = getValue(l);

        if (pastKey.dataDevice != DataDevice::CPU || pastValue.dataDevice != DataDevice::CPU) {
            continue;
        }
        if (pastKey.dims.size() != 3 || pastValue.dims.size() != 3) {
            continue;
        }
        if (pastKey.dims[1] != pastValue.dims[1]) {
            continue;
        }
        if (pastKey.dataType != pastValue.dataType) {
            continue;
        }
        if (pastKey.dataType != DataType::FLOAT32 && pastKey.dataType != DataType::FLOAT16) {
            continue;
        }

        int seq_len = pastKey.dims[1];
        if (seq_len <= 0) continue;

        int sink = std::min(state.cfg.sink_tokens, seq_len);
        int instruction_len = state.cfg.instruction_length;
        if (instruction_len <= 0) instruction_len = 64;
        if (instruction_len > seq_len - sink) instruction_len = seq_len - sink;
        if (instruction_len < 0) instruction_len = 0;

        int cluster_end = seq_len - instruction_len;
        if (cluster_end < sink) cluster_end = sink;
        int cluster_seq_len = cluster_end - sink;

        EnsureTokenMetaCapacity(ls, std::max(ls.max_capacity, seq_len));
        for (int i = 0; i < seq_len && i < (int)ls.token_positions.size(); i++) {
            ls.token_positions[(size_t)i] = i;
        }

        // Prefill clustering excludes sink and instruction tokens.
        ls.clusters.clear();
        std::vector<float> X;
        if (cluster_seq_len >= 8) {
            int kv_dim = state.kv_dim;
            X.resize((size_t)cluster_seq_len * (size_t)kv_dim);
            for (int i = 0; i < cluster_seq_len; i++) {
                int token_idx = sink + i;
                float *dst = X.data() + (size_t)i * (size_t)kv_dim;
                for (int kvh = 0; kvh < state.n_kv_heads; kvh++) {
                    uint64_t base = (uint64_t)kvh * pastKey.strides[0] + (uint64_t)token_idx * pastKey.strides[1];
                    for (int d = 0; d < state.head_dim; d++) {
                        dst[(size_t)kvh * (size_t)state.head_dim + (size_t)d] = GetDataAsFloat(pastKey, base + (uint64_t)d);
                    }
                }
            }

            int max_possible_k = cluster_seq_len / 4;
            if (max_possible_k > 100) max_possible_k = 100;
            if (max_possible_k < 2) max_possible_k = 2;

            int target_cluster_size = state.cfg.prefill_target_cluster_size;
            if (state.cfg.prefill_k_selection_mode == 2) {
                float ratio = ls.average_attention_entropy / (avg_entropy_all + 1e-6f);
                if (ratio < 0.5f) ratio = 0.5f;
                if (ratio > 2.0f) ratio = 2.0f;
                float s = (float)target_cluster_size / ratio;
                int adaptive_size = (int)(s + 0.5f);
                if (adaptive_size < 16) adaptive_size = 16;
                if (adaptive_size > 64) adaptive_size = 64;
                target_cluster_size = adaptive_size;
            }

            int k = ChooseNumClustersHeuristic(cluster_seq_len, target_cluster_size);
            if (k > max_possible_k) k = max_possible_k;
            if (k < 2) k = 2;

            uint32_t seed = 0x9E3779B9u;
            seed ^= (uint32_t)l * 0x85EBCA6Bu;
            seed ^= (uint32_t)cluster_seq_len * 0xC2B2AE35u;
            seed ^= (uint32_t)kv_dim * 0x27D4EB2Fu;

            std::vector<int> assignments;
            std::vector<float> centers;
            bool ok = KmeansFixedKBestOfN(
                X.data(),
                cluster_seq_len,
                kv_dim,
                k,
                state.cfg.max_kmeans_iterations,
                state.cfg.kmeans_tolerance,
                state.cfg.prefill_kmeans_n_init,
                seed,
                assignments,
                centers);

            if (ok && (int)centers.size() == k * kv_dim && (int)assignments.size() == cluster_seq_len) {
                ls.clusters.assign((size_t)k, DynamicKVCluster());
                for (int c = 0; c < k; c++) {
                    ls.clusters[(size_t)c].center.resize((size_t)kv_dim);
                    std::memcpy(ls.clusters[(size_t)c].center.data(),
                                centers.data() + (size_t)c * (size_t)kv_dim,
                                (size_t)kv_dim * sizeof(float));
                }
                for (int i = 0; i < cluster_seq_len; i++) {
                    int cid = assignments[(size_t)i];
                    if (cid < 0 || cid >= k) continue;
                    ls.clusters[(size_t)cid].token_indices.push_back(sink + i);
                }

                float variance_sum = 0.0f;
                int variance_count = 0;
                for (int i = 0; i < cluster_seq_len; i++) {
                    int cid = assignments[(size_t)i];
                    if (cid < 0 || cid >= k) continue;
                    const float *vec = X.data() + (size_t)i * (size_t)kv_dim;
                    const float *center = centers.data() + (size_t)cid * (size_t)kv_dim;
                    float dist = 0.0f;
                    for (int d = 0; d < kv_dim; d++) {
                        float diff = vec[(size_t)d] - center[(size_t)d];
                        dist += diff * diff;
                    }
                    variance_sum += dist;
                    variance_count++;
                }
                ls.cluster_intra_variance = variance_count > 0 ? variance_sum / (float)variance_count : 0.0f;
            } else {
                ls.clusters.clear();
                X.clear();
                ls.cluster_intra_variance = 0.0f;
            }
        }

        // Reset decode-time token statistics (mirrors kv_cache_manager_reset() behavior).
        std::fill(ls.token_data.begin(), ls.token_data.end(), DynamicKVTokenData());
    }

    // Re-allocate once cluster variance is available, then refresh decode decay weights.
    AllocateGlobalBudgets(state, H_mean, prompt_len);
    float avg_capacity = ComputeLayerDecayAverageCapacity(state.layers);
    for (int l = 0; l < state.n_layers; l++) {
        float cap = (float)std::max(state.layers[(size_t)l].max_capacity, 1);
        state.layers[(size_t)l].layer_decay_factor = std::sqrt(cap / avg_capacity);
    }

    // ===== 4) Selection + compaction with final global budgets =====
    for (int l = 0; l < state.n_layers; l++) {
        DynamicKVLayerState &ls = state.layers[(size_t)l];
        Data &pastKey = getKey(l);
        Data &pastValue = getValue(l);

        if (pastKey.dataDevice != DataDevice::CPU || pastValue.dataDevice != DataDevice::CPU) {
            continue;
        }
        if (pastKey.dims.size() != 3 || pastValue.dims.size() != 3) {
            continue;
        }
        if (pastKey.dims[1] != pastValue.dims[1]) {
            continue;
        }
        if (pastKey.dataType != pastValue.dataType) {
            continue;
        }
        if (pastKey.dataType != DataType::FLOAT32 && pastKey.dataType != DataType::FLOAT16) {
            continue;
        }

        int seq_len = pastKey.dims[1];
        if (seq_len <= 0) continue;

        EnsureTokenMetaCapacity(ls, std::max(ls.max_capacity, seq_len));
        for (int i = 0; i < seq_len && i < (int)ls.token_positions.size(); i++) {
            ls.token_positions[(size_t)i] = i;
        }

        int target_budget = std::min(ls.budget, seq_len);
        int protected_count = PromptProtectedCount(state.cfg, seq_len);
        if (target_budget < protected_count) target_budget = protected_count;
        if (target_budget > seq_len) target_budget = seq_len;

        bool will_compress = state.cfg.enable_prefill_compression && target_budget > 0 && seq_len > target_budget;
        if (!will_compress) {
            int desired_cap = ls.max_capacity;
            if (desired_cap < seq_len + state.cfg.window_size) {
                desired_cap = seq_len + state.cfg.window_size;
            }
            if (pastKey.expansionDims.size() == 3 && pastKey.expansionDims[1] < desired_cap) {
                pastKey.Expansion({pastKey.dims[0], desired_cap, pastKey.dims[2]});
            }
            if (pastValue.expansionDims.size() == 3 && pastValue.expansionDims[1] < desired_cap) {
                pastValue.Expansion({pastValue.dims[0], desired_cap, pastValue.dims[2]});
            }
            std::fill(ls.token_data.begin(), ls.token_data.end(), DynamicKVTokenData());
            continue;
        }

        int sink = std::min(std::max(state.cfg.sink_tokens, 0), seq_len);
        int instruction_len = state.cfg.instruction_length;
        if (instruction_len <= 0) instruction_len = 64;
        if (instruction_len > seq_len - sink) instruction_len = seq_len - sink;
        if (instruction_len < 0) instruction_len = 0;
        int cluster_end = seq_len - instruction_len;
        if (cluster_end < sink) cluster_end = sink;
        int cluster_seq_len = cluster_end - sink;

        std::vector<float> X;
        if (!ls.clusters.empty() && cluster_seq_len >= 8) {
            X.resize((size_t)cluster_seq_len * (size_t)state.kv_dim);
            for (int i = 0; i < cluster_seq_len; i++) {
                int token_idx = sink + i;
                float *dst = X.data() + (size_t)i * (size_t)state.kv_dim;
                for (int kvh = 0; kvh < state.n_kv_heads; kvh++) {
                    uint64_t base = (uint64_t)kvh * pastKey.strides[0] + (uint64_t)token_idx * pastKey.strides[1];
                    for (int d = 0; d < state.head_dim; d++) {
                        dst[(size_t)kvh * (size_t)state.head_dim + (size_t)d] = GetDataAsFloat(pastKey, base + (uint64_t)d);
                    }
                }
            }
        }

        std::vector<int> keep_indices;
        keep_indices.reserve((size_t)target_budget);
        std::vector<uint8_t> protected_mask((size_t)seq_len, 0);
        for (int i = 0; i < seq_len; i++) {
            if (IsPromptProtected(state.cfg, i, seq_len)) {
                protected_mask[(size_t)i] = 1;
                keep_indices.push_back(i);
            }
        }

        int remaining_budget = target_budget - (int)keep_indices.size();
        if (remaining_budget > 0 && !ls.clusters.empty() && cluster_seq_len >= 8 && !X.empty()) {
            std::vector<int> selected_from_clusters;
            selected_from_clusters.resize((size_t)remaining_budget);
            int num_selected = RefinedClusterSelection(
                state, l, X, sink, cluster_end, remaining_budget, selected_from_clusters.data());

            for (int i = 0; i < num_selected && (int)keep_indices.size() < target_budget; i++) {
                int token_idx = selected_from_clusters[(size_t)i];
                if (token_idx < 0 || token_idx >= seq_len || protected_mask[(size_t)token_idx]) {
                    continue;
                }
                keep_indices.push_back(token_idx);
            }
        }

        std::sort(keep_indices.begin(), keep_indices.end());
        keep_indices.erase(std::unique(keep_indices.begin(), keep_indices.end()), keep_indices.end());
        if ((int)keep_indices.size() > target_budget) {
            keep_indices.resize((size_t)target_budget);
        }

        int keep_count = (int)keep_indices.size();
        int max_capacity = ls.max_capacity;
        if (max_capacity < keep_count + state.cfg.window_size) {
            max_capacity = keep_count + state.cfg.window_size;
        }

        ReplaceKVBuffersWithCompacted(pastKey, pastValue, max_capacity, keep_indices);

        EnsureTokenMetaCapacity(ls, max_capacity);
        for (int i = 0; i < keep_count && i < (int)ls.token_positions.size(); i++) {
            ls.token_positions[(size_t)i] = keep_indices[(size_t)i];
        }
        std::fill(ls.token_data.begin(), ls.token_data.end(), DynamicKVTokenData());
    }

    // Free prefill query cache after finalize (decode eviction path does not read it).
    for (int l = 0; l < state.n_layers; l++) {
        state.layers[(size_t)l].prefill_queries.clear();
        state.layers[(size_t)l].prefill_query_len = 0;
    }

    state.decode_started = true;
}

void DynamicKVFinalizePrefill(DynamicKVState &state, std::vector<std::pair<Data, Data>> &pastKeyValues) {
    DynamicKVFinalizePrefillImpl(state,
                                 (int)pastKeyValues.size(),
                                 [&](int l) -> Data & { return pastKeyValues[(size_t)l].first; },
                                 [&](int l) -> Data & { return pastKeyValues[(size_t)l].second; });
}

void DynamicKVFinalizePrefill(DynamicKVState &state, std::vector<std::pair<Data *, Data *>> &pastKeyValues) {
    if ((int)pastKeyValues.size() != state.n_layers) {
        return;
    }
    for (int l = 0; l < (int)pastKeyValues.size(); l++) {
        if (pastKeyValues[(size_t)l].first == nullptr || pastKeyValues[(size_t)l].second == nullptr) {
            return;
        }
    }
    DynamicKVFinalizePrefillImpl(state,
                                 (int)pastKeyValues.size(),
                                 [&](int l) -> Data & { return *pastKeyValues[(size_t)l].first; },
                                 [&](int l) -> Data & { return *pastKeyValues[(size_t)l].second; });
}

void DynamicKVUpdateFromDecodeAttention(DynamicKVState &state, int layer, const float *att, int k_len) {
    if (!state.cfg.enabled || !state.cfg.enable_decode_eviction) {
        return;
    }
    if (layer < 0 || layer >= state.n_layers) {
        return;
    }
    if (!att || k_len <= 0) {
        return;
    }

    DynamicKVLayerState &ls = state.layers[(size_t)layer];
    EnsureTokenMetaCapacity(ls, std::max(k_len, ls.max_capacity));

    float lambda = ClampFloat(state.cfg.decode_attention_decay_lambda, 0.0f, 1.0f);
    float ldf = ls.layer_decay_factor;

    for (int t = 0; t < k_len; t++) {
        float sum = 0.0f;
        for (int h = 0; h < state.n_heads; h++) {
            sum += att[h * k_len + t];
        }
        float avg_att = sum / (float)std::max(state.n_heads, 1);

        DynamicKVTokenData &token = ls.token_data[(size_t)t];
        token.accumulated_weight = token.accumulated_weight * lambda + avg_att * ldf;
        if (avg_att > 0.05f) {
            token.access_frequency += 1.0f;
        }

        float trend = avg_att - token.prev_attention;
        if (token.attention_trend > 0.0f) {
            token.attention_trend = 0.7f * token.attention_trend + 0.3f * trend;
        } else {
            token.attention_trend = trend;
        }
        token.prev_attention = avg_att;
    }
}

bool DynamicKVEvictDecodeLayerIfNeeded(DynamicKVState &state, int layer, Data &pastKey, Data &pastValue) {
    if (!state.cfg.enabled || !state.cfg.enable_decode_eviction) {
        return false;
    }
    if (layer < 0 || layer >= state.n_layers) {
        return false;
    }
    if (pastKey.dataDevice != DataDevice::CPU || pastValue.dataDevice != DataDevice::CPU) {
        return false;
    }
    if (pastKey.dims.size() != 3 || pastValue.dims.size() != 3) {
        return false;
    }
    if (pastKey.dims[1] != pastValue.dims[1]) {
        return false;
    }
    if (pastKey.dataType != pastValue.dataType) {
        return false;
    }

    DynamicKVLayerState &ls = state.layers[(size_t)layer];
    int current_tokens = pastKey.dims[1];
    int W = ClampNonNeg(state.cfg.window_size);
    int B = std::max(ls.budget, 0);
    if (B <= 0 || current_tokens <= 0) {
        return false;
    }

    int trigger = B + W; // evict every W tokens when reaching B + W
    if (current_tokens < trigger) {
        return false;
    }

    EnsureTokenMetaCapacity(ls, std::max(current_tokens, ls.max_capacity));

    int protected_total = 0;
    for (int t = 0; t < current_tokens; t++) {
        int original_pos = (t < (int)ls.token_positions.size()) ? ls.token_positions[(size_t)t] : t;
        if (IsPromptProtected(state.cfg, original_pos, state.prompt_length)) {
            protected_total++;
        }
    }

    int keep_total = std::min(B, current_tokens);
    if (keep_total < protected_total) keep_total = protected_total;
    if (keep_total > current_tokens) keep_total = current_tokens;

    int keep_window = std::min(W, keep_total);
    int history_len = current_tokens - keep_window;
    int keep_history = keep_total - keep_window;

    while (keep_window > 0) {
        int protected_history = 0;
        for (int t = 0; t < history_len; t++) {
            int original_pos = (t < (int)ls.token_positions.size()) ? ls.token_positions[(size_t)t] : t;
            if (IsPromptProtected(state.cfg, original_pos, state.prompt_length)) {
                protected_history++;
            }
        }
        if (protected_history <= keep_history) {
            break;
        }
        int reduce_window = protected_history - keep_history;
        if (reduce_window > keep_window) reduce_window = keep_window;
        if (reduce_window <= 0) break;
        keep_window -= reduce_window;
        history_len = current_tokens - keep_window;
        keep_history = keep_total - keep_window;
    }

    if (history_len <= 0) {
        return false;
    }

    auto compact_in_place = [&](const std::vector<int> &ordered_history) {
        int kv_heads = pastKey.dims[0];
        int head_dim = pastKey.dims[2];
        int unit = pastKey.unitSize;

        auto move_token = [&](int src, int dst) {
            if (src == dst) return;
            for (int h = 0; h < kv_heads; h++) {
                uint64_t src_off = (uint64_t)h * pastKey.strides[0] + (uint64_t)src * pastKey.strides[1];
                uint64_t dst_off = (uint64_t)h * pastKey.strides[0] + (uint64_t)dst * pastKey.strides[1];
                uint64_t src_off_v = (uint64_t)h * pastValue.strides[0] + (uint64_t)src * pastValue.strides[1];
                uint64_t dst_off_v = (uint64_t)h * pastValue.strides[0] + (uint64_t)dst * pastValue.strides[1];
                std::memmove(pastKey.cpuData + dst_off * unit,
                             pastKey.cpuData + src_off * unit,
                             (size_t)head_dim * (size_t)unit);
                std::memmove(pastValue.cpuData + dst_off_v * unit,
                             pastValue.cpuData + src_off_v * unit,
                             (size_t)head_dim * (size_t)unit);
            }
            ls.token_data[(size_t)dst] = ls.token_data[(size_t)src];
            ls.token_positions[(size_t)dst] = ls.token_positions[(size_t)src];
        };

        for (int i = 0; i < (int)ordered_history.size(); i++) {
            move_token(ordered_history[(size_t)i], i);
        }

        int window_src_start = current_tokens - keep_window;
        if (keep_window > 0) {
            for (int h = 0; h < kv_heads; h++) {
                uint64_t src_off = (uint64_t)h * pastKey.strides[0] + (uint64_t)window_src_start * pastKey.strides[1];
                uint64_t dst_off = (uint64_t)h * pastKey.strides[0] + (uint64_t)ordered_history.size() * pastKey.strides[1];
                uint64_t src_off_v = (uint64_t)h * pastValue.strides[0] + (uint64_t)window_src_start * pastValue.strides[1];
                uint64_t dst_off_v = (uint64_t)h * pastValue.strides[0] + (uint64_t)ordered_history.size() * pastValue.strides[1];
                size_t bytes = (size_t)keep_window * (size_t)head_dim * (size_t)unit;
                std::memmove(pastKey.cpuData + dst_off * unit, pastKey.cpuData + src_off * unit, bytes);
                std::memmove(pastValue.cpuData + dst_off_v * unit, pastValue.cpuData + src_off_v * unit, bytes);
            }

            std::memmove(ls.token_data.data() + ordered_history.size(),
                         ls.token_data.data() + window_src_start,
                         (size_t)keep_window * sizeof(DynamicKVTokenData));
            std::memmove(ls.token_positions.data() + ordered_history.size(),
                         ls.token_positions.data() + window_src_start,
                         (size_t)keep_window * sizeof(int));
        }

        int new_len = (int)ordered_history.size() + keep_window;
        pastKey.dims[1] = new_len;
        pastValue.dims[1] = new_len;
        ls.last_eviction_pos = state.current_pos;
    };

    if (keep_history <= 0) {
        compact_in_place(std::vector<int>());
        return true;
    }

    // Prefer hybrid eviction when clusters are available.
    bool has_clusters = !ls.clusters.empty();
    for (auto &c : ls.clusters) {
        if ((int)c.center.size() != state.kv_dim) {
            has_clusters = false;
            break;
        }
    }
    if (has_clusters) {
        int C = (int)ls.clusters.size();
        if (EnsureHybridWorkspace(ls, history_len, keep_history, C, state.kv_dim) != 0) {
            has_clusters = false;
        }
    }

    if (!has_clusters) {
        std::vector<uint8_t> mask((size_t)history_len, 0);
        std::vector<int> ordered;
        ordered.reserve((size_t)keep_history);

        int protected_keep = 0;
        for (int t = 0; t < history_len && protected_keep < keep_history; t++) {
            int original_pos = (t < (int)ls.token_positions.size()) ? ls.token_positions[(size_t)t] : t;
            if (IsPromptProtected(state.cfg, original_pos, state.prompt_length)) {
                mask[(size_t)t] = 1;
                protected_keep++;
            }
        }

        int remaining = keep_history - protected_keep;
        if (remaining > 0) {
            std::vector<ScoreIndex> scores;
            scores.reserve((size_t)std::max(0, history_len - protected_keep));
            for (int t = 0; t < history_len; t++) {
                if (mask[(size_t)t]) continue;
                scores.push_back({CalculateTokenScore(state, layer, t), t});
            }
            if ((int)scores.size() > remaining) {
                std::nth_element(scores.begin(), scores.begin() + remaining, scores.end(),
                                 [](const ScoreIndex &a, const ScoreIndex &b) { return a.score > b.score; });
                scores.resize((size_t)remaining);
            }
            std::sort(scores.begin(), scores.end(), [](const ScoreIndex &a, const ScoreIndex &b) {
                return a.score > b.score;
            });
            for (auto &si : scores) {
                if (remaining <= 0) break;
                mask[(size_t)si.index] = 1;
                remaining--;
            }
        }

        for (int t = 0; t < history_len && (int)ordered.size() < keep_history; t++) {
            if (mask[(size_t)t]) {
                ordered.push_back(t);
            }
        }
        compact_in_place(ordered);
        return true;
    }

    // ===== Hybrid eviction: cluster quotas + per-cluster top scores =====
    int C = (int)ls.clusters.size();
    float *token_scores = ls.ws_token_scores.data();
    uint8_t *selected_mask = ls.ws_selected_mask.data();
    int *selected_history = ls.ws_selected_history.data();
    int *cluster_counts = ls.ws_cluster_counts.data();
    float *cluster_importance = ls.ws_cluster_importance.data();
    int *cluster_quota = ls.ws_cluster_quota.data();
    float *cluster_sums = ls.ws_cluster_sums.data();

    std::memset(selected_mask, 0, (size_t)history_len * sizeof(uint8_t));
    std::memset(cluster_counts, 0, (size_t)C * sizeof(int));
    std::memset(cluster_importance, 0, (size_t)C * sizeof(float));
    std::memset(cluster_quota, 0, (size_t)C * sizeof(int));
    std::memset(cluster_sums, 0, (size_t)C * (size_t)state.kv_dim * sizeof(float));

    for (int c = 0; c < C; c++) {
        ls.clusters[(size_t)c].token_indices.clear();
    }

    std::vector<float> key;
    key.resize((size_t)state.kv_dim);

    auto load_key = [&](int token_idx) {
        for (int kvh = 0; kvh < state.n_kv_heads; kvh++) {
            uint64_t base = (uint64_t)kvh * pastKey.strides[0] + (uint64_t)token_idx * pastKey.strides[1];
            float *dst = key.data() + (size_t)kvh * (size_t)state.head_dim;
            for (int d = 0; d < state.head_dim; d++) {
                dst[d] = GetDataAsFloat(pastKey, base + (uint64_t)d);
            }
        }
    };

    auto nearest_cluster = [&]() -> int {
        int best = 0;
        float best_dist = std::numeric_limits<float>::infinity();
        for (int c = 0; c < C; c++) {
            const float *center = ls.clusters[(size_t)c].center.data();
            float dist = 0.0f;
            for (int d = 0; d < state.kv_dim; d++) {
                float diff = key[(size_t)d] - center[(size_t)d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best = c;
            }
        }
        return best;
    };

    for (int t = 0; t < history_len; t++) {
        token_scores[t] = CalculateTokenScore(state, layer, t);
        load_key(t);
        int cid = nearest_cluster();
        cluster_counts[cid] += 1;
        cluster_importance[cid] += token_scores[t];
        float *sum = cluster_sums + (size_t)cid * (size_t)state.kv_dim;
        for (int d = 0; d < state.kv_dim; d++) {
            sum[(size_t)d] += key[(size_t)d];
        }
        ls.clusters[(size_t)cid].token_indices.push_back(t);
    }

    for (int c = 0; c < C; c++) {
        int cnt = cluster_counts[c];
        if (cnt <= 0) continue;
        float inv = 1.0f / (float)cnt;
        float *sum = cluster_sums + (size_t)c * (size_t)state.kv_dim;
        float *center = ls.clusters[(size_t)c].center.data();
        for (int d = 0; d < state.kv_dim; d++) {
            center[(size_t)d] = sum[(size_t)d] * inv;
        }
    }

    if (keep_window > 0) {
        int *center_counts = cluster_quota; // reuse buffer
        for (int c = 0; c < C; c++) center_counts[c] = cluster_counts[c];

        for (int t = history_len; t < current_tokens; t++) {
            load_key(t);
            int cid = nearest_cluster();
            float *center = ls.clusters[(size_t)cid].center.data();
            int cnt = center_counts[cid];
            if (cnt <= 0) {
                std::memcpy(center, key.data(), (size_t)state.kv_dim * sizeof(float));
                center_counts[cid] = 1;
            } else {
                float inv = 1.0f / (float)(cnt + 1);
                for (int d = 0; d < state.kv_dim; d++) {
                    center[(size_t)d] = (center[(size_t)d] * (float)cnt + key[(size_t)d]) * inv;
                }
                center_counts[cid] = cnt + 1;
            }
        }
    }

    int keep_count = 0;
    for (int t = 0; t < history_len && keep_count < keep_history; t++) {
        int original_pos = (t < (int)ls.token_positions.size()) ? ls.token_positions[(size_t)t] : t;
        if (IsPromptProtected(state.cfg, original_pos, state.prompt_length)) {
            selected_history[keep_count++] = t;
            selected_mask[(size_t)t] = 1;
        }
    }

    int remaining_slots = keep_history - keep_count;
    if (remaining_slots > 0) {
        float total_imp = 0.0f;
        int non_empty = 0;
        for (int c = 0; c < C; c++) {
            if (cluster_counts[c] > 0) non_empty++;
            total_imp += cluster_importance[c];
        }
        if (total_imp <= 1e-9f) {
            total_imp = 0.0f;
            for (int c = 0; c < C; c++) {
                cluster_importance[c] = (float)cluster_counts[c];
                total_imp += cluster_importance[c];
            }
        }
        if (total_imp <= 1e-9f) {
            total_imp = (float)C;
            for (int c = 0; c < C; c++) {
                cluster_importance[c] = 1.0f;
            }
        }

        int quota_sum = 0;
        for (int c = 0; c < C; c++) {
            if (cluster_counts[c] <= 0) {
                cluster_quota[c] = 0;
                continue;
            }
            int q = (int)std::floor((cluster_importance[c] / total_imp) * (float)remaining_slots + 0.5f);
            if (q < 1 && remaining_slots >= non_empty) q = 1;
            if (q > cluster_counts[c]) q = cluster_counts[c];
            cluster_quota[c] = q;
            quota_sum += q;
        }

        int diff = remaining_slots - quota_sum;
        if (diff > 0) {
            for (int iter = 0; iter < diff; iter++) {
                int best = -1;
                float best_imp = -1.0f;
                for (int c = 0; c < C; c++) {
                    int cap = cluster_counts[c] - cluster_quota[c];
                    if (cap <= 0) continue;
                    if (cluster_importance[c] > best_imp) {
                        best_imp = cluster_importance[c];
                        best = c;
                    }
                }
                if (best < 0) break;
                cluster_quota[best] += 1;
            }
        } else if (diff < 0) {
            diff = -diff;
            for (int iter = 0; iter < diff; iter++) {
                int worst = -1;
                float worst_imp = 1e30f;
                for (int c = 0; c < C; c++) {
                    if (cluster_quota[c] <= 0) continue;
                    if (cluster_importance[c] < worst_imp) {
                        worst_imp = cluster_importance[c];
                        worst = c;
                    }
                }
                if (worst < 0) break;
                cluster_quota[worst] -= 1;
            }
        }

        for (int c = 0; c < C && keep_count < keep_history; c++) {
            int quota = cluster_quota[c];
            if (quota <= 0) continue;
            const std::vector<int> &tokens = ls.clusters[(size_t)c].token_indices;
            if (tokens.empty()) continue;

            std::vector<ScoreIndex> pairs;
            pairs.reserve(tokens.size());
            for (int idx : tokens) {
                pairs.push_back({token_scores[idx], idx});
            }
            std::sort(pairs.begin(), pairs.end(), [](const ScoreIndex &a, const ScoreIndex &b) {
                return a.score > b.score;
            });

            for (auto &p : pairs) {
                if (quota <= 0 || keep_count >= keep_history) break;
                int idx = p.index;
                if (!selected_mask[(size_t)idx]) {
                    selected_mask[(size_t)idx] = 1;
                    selected_history[keep_count++] = idx;
                    quota--;
                }
            }
        }

        if (keep_count < keep_history) {
            std::vector<ScoreIndex> pairs;
            pairs.reserve((size_t)history_len);
            for (int t = 0; t < history_len; t++) {
                pairs.push_back({token_scores[t], t});
            }
            std::sort(pairs.begin(), pairs.end(), [](const ScoreIndex &a, const ScoreIndex &b) {
                return a.score > b.score;
            });
            for (auto &p : pairs) {
                if (keep_count >= keep_history) break;
                int idx = p.index;
                if (!selected_mask[(size_t)idx]) {
                    selected_mask[(size_t)idx] = 1;
                    selected_history[keep_count++] = idx;
                }
            }
        }
    }

    std::vector<int> ordered;
    ordered.reserve((size_t)keep_history);
    for (int t = 0; t < history_len && (int)ordered.size() < keep_history; t++) {
        if (selected_mask[(size_t)t]) {
            ordered.push_back(t);
        }
    }
    compact_in_place(ordered);
    return true;
}

} // namespace fastllm
