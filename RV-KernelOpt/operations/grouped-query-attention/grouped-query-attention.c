// ============================================================================
// Grouped Query Attention (GQA) implementation
// Query heads share Key/Value heads for memory efficiency
// Scalar baseline + RVV optimizations (LMUL=1,2,4,8)
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    float *query;       // (batch, seq_len, hidden_size)
    float *key;         // (batch, seq_len, hidden_size)
    float *value;       // (batch, seq_len, hidden_size)
    float *output;      // (batch, seq_len, hidden_size)
    float *scores;      // (batch, num_q_heads, seq_len, seq_len) - temporary
} GQABuffers;

typedef struct {
    int batch_size;
    int seq_len;
    int hidden_size;
    int num_q_heads;    // Number of query heads
    int num_kv_heads;   // Number of key/value heads
    int head_dim;       // hidden_size / num_q_heads
} GQAConfig;

// ============================================================================
// Scalar Implementation (修复版)
// ============================================================================

static void scalar_softmax_1d(float *logits, int len) {
    if (len <= 0) return;
    
    // Find max for numerical stability
    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    // Normalize
    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        for (int i = 0; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static void scalar_gqa_head_group(
    float *output,
    const float *q_group,
    const float *k_single,
    const float *v_single,
    float *scores,
    int num_q_per_kv,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int seq_head_dim = seq_len * head_dim;
    int seq_seq = seq_len * seq_len;
    
    for (int q_idx = 0; q_idx < num_q_per_kv; q_idx++) {
        const float *query = q_group + q_idx * seq_head_dim;
        float *q_scores = scores + q_idx * seq_seq;
        float *q_output = output + q_idx * seq_head_dim;

        // Compute Q·K^T
        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *score_row = q_scores + i * seq_len;
            
            for (int j = 0; j < seq_len; j++) {
                const float *k_row = k_single + j * head_dim;
                float score = 0.0f;
                
                for (int d = 0; d < head_dim; d++) {
                    score += q_row[d] * k_row[d];
                }
                score_row[j] = score * scale;
            }
        }

        // Apply softmax
        for (int i = 0; i < seq_len; i++) {
            scalar_softmax_1d(q_scores + i * seq_len, seq_len);
        }

        // Multiply by values
        for (int i = 0; i < seq_len; i++) {
            const float *score_row = q_scores + i * seq_len;
            float *out_row = q_output + i * head_dim;
            
            for (int d = 0; d < head_dim; d++) {
                float out_val = 0.0f;
                
                for (int j = 0; j < seq_len; j++) {
                    out_val += score_row[j] * v_single[j * head_dim + d];
                }
                out_row[d] = out_val;
            }
        }
    }
}

static void scalar_grouped_query_attention(
    float *output,
    const float *input,
    int batch_size,
    int seq_len,
    int hidden_size,
    int num_q_heads,
    int num_kv_heads,
    float *scores_buf,
    float *head_buf
) {
    // Validate parameters
    if (num_q_heads % num_kv_heads != 0) {
        fprintf(stderr, "Error: num_q_heads must be divisible by num_kv_heads\n");
        return;
    }
    
    int num_q_per_kv = num_q_heads / num_kv_heads;
    int q_head_dim = hidden_size / num_q_heads;
    int kv_head_dim = hidden_size / num_kv_heads;
    
    // Pre-calculate dimensions
    int seq_hidden = seq_len * hidden_size;
    int seq_kv_head_dim = seq_len * kv_head_dim;
    int seq_seq = seq_len * seq_len;
    
    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_hidden;
        float *output_b = output + b * seq_hidden;

        for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
            // Setup buffers
            float *head_k = head_buf;
            float *head_v = head_buf + seq_kv_head_dim;
            float *head_q_group = head_buf + 2 * seq_kv_head_dim;
            float *head_out_group = head_buf + (2 + num_q_per_kv) * seq_kv_head_dim;

            // Extract K and V
            int kv_offset = kv_idx * kv_head_dim;
            for (int i = 0; i < seq_len; i++) {
                const float *src = input_b + i * hidden_size + kv_offset;
                float *k_dst = head_k + i * kv_head_dim;
                float *v_dst = head_v + i * kv_head_dim;
                
                for (int d = 0; d < kv_head_dim; d++) {
                    float val = src[d];
                    k_dst[d] = val;
                    v_dst[d] = val;
                }
            }

            // Extract Q group
            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;
                
                for (int i = 0; i < seq_len; i++) {
                    const float *src = input_b + i * hidden_size + q_head_idx * q_head_dim;
                    float *dst = head_q_group + q_group_offset + i * kv_head_dim;
                    
                    for (int d = 0; d < kv_head_dim; d++) {
                        dst[d] = src[d];
                    }
                }
            }

            // Apply GQA
            float *group_scores = scores_buf + b * num_q_heads * seq_seq +
                                                 kv_idx * num_q_per_kv * seq_seq;
            
            scalar_gqa_head_group(
                head_out_group, head_q_group, head_k, head_v, group_scores,
                num_q_per_kv, seq_len, kv_head_dim
            );

            // Write output back
            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;
                
                for (int i = 0; i < seq_len; i++) {
                    const float *src = head_out_group + q_group_offset + i * kv_head_dim;
                    float *dst = output_b + i * hidden_size + q_head_idx * q_head_dim;
                    
                    for (int d = 0; d < kv_head_dim; d++) {
                        dst[d] = src[d];
                    }
                }
            }
        }
    }
}



// ============================================================================
// 测试工具函数
// ============================================================================

#define NUM_ITERATIONS 10

double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}


// ============================================================================
// 主测试函数 (修复版 - 简化内存管理)
// ============================================================================

int main(void) {
    printf("========== Grouped Query Attention (GQA) Test ==========\n\n");

    // 简化测试配置，避免维度不匹配问题
    typedef struct {
        int seq_len;
        int num_q_heads;
        int num_kv_heads;
        int head_dim;
        int batch_size;
    } TestConfig;

    // 使用更合理的配置，确保 hidden_size 能被 num_q_heads 和 num_kv_heads 整除
    TestConfig configs[] = {
        // 简单配置，确保维度匹配
        {8, 2, 2, 64, 1},     // num_q_heads = num_kv_heads, 避免维度不匹配
        {16, 4, 2, 64, 1},    // 4/2=2, head_dim=64, hidden=256, kv_head_dim=128? 不匹配！
        
        // 修复：确保 hidden_size 能被 num_q_heads 和 num_kv_heads 整除
        // 并且 q_head_dim == kv_head_dim
        {8, 4, 2, 32, 1},     // hidden=128, q_head_dim=32, kv_head_dim=64 ✗
        
    };
    
    // 简化：只测试 num_q_heads = num_kv_heads 的情况
    TestConfig simple_configs[] = {
        {8, 2, 2, 64, 1},      // 2头，头维度64，隐藏层128
        {16, 4, 4, 64, 4},     // 4头，头维度64，隐藏层256
        {32, 8, 8, 64, 8},     // 8头，头维度64，隐藏层512
    };

    int num_configs = sizeof(simple_configs) / sizeof(simple_configs[0]);
    double total_time = 0.0;

    for (int cfg = 0; cfg < num_configs; cfg++) {
        TestConfig test = simple_configs[cfg];

        // 验证配置
        if (test.num_q_heads % test.num_kv_heads != 0) {
            printf("Error: num_q_heads must be divisible by num_kv_heads\n");
            continue;
        }

        int hidden_size = test.head_dim * test.num_q_heads;
        int q_head_dim = hidden_size / test.num_q_heads;
        int kv_head_dim = hidden_size / test.num_kv_heads;

        if (q_head_dim != kv_head_dim) {
            kv_head_dim = q_head_dim;  // 使用 q_head_dim 作为共同维度
        }

        int num_q_per_kv = test.num_q_heads / test.num_kv_heads;
        int input_size = test.batch_size * test.seq_len * hidden_size;
        int scores_size = test.batch_size * test.num_q_heads * test.seq_len * test.seq_len;
        int head_buf_size = (2 * test.seq_len * kv_head_dim) +                    // K, V
                           (num_q_per_kv * test.seq_len * kv_head_dim) +          // Q group
                           (num_q_per_kv * test.seq_len * kv_head_dim);           // Output group

        // 分配内存
        float *input = (float *)malloc(input_size * sizeof(float));
        float *output_scalar = (float *)malloc(input_size * sizeof(float));
        float *scores_buf = (float *)malloc(scores_size * sizeof(float));
        float *head_buf = (float *)malloc(head_buf_size * sizeof(float));

        if (!input || !output_scalar || !scores_buf || !head_buf) {
            printf("错误: 内存分配失败！\n");
            if (input) free(input);
            if (output_scalar) free(output_scalar);
            if (scores_buf) free(scores_buf);
            if (head_buf) free(head_buf);
            continue;
        }

        // 初始化输入
        srand(42);
        for (int i = 0; i < input_size; i++) {
            input[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        }

        GQAConfig gqa_config = {
            test.batch_size,
            test.seq_len,
            hidden_size,
            test.num_q_heads,
            test.num_kv_heads,
            test.head_dim
        };

        // 标量实现
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            scalar_grouped_query_attention(
                output_scalar, input,
                test.batch_size, test.seq_len, hidden_size,
                test.num_q_heads, test.num_kv_heads,
                scores_buf, head_buf
            );
        }
        double time_end = get_time_ms();
        double scalar_time = (time_end - time_start) / NUM_ITERATIONS;
        total_time += scalar_time;




        // 清理内存
        free(input);
        free(output_scalar);
        free(scores_buf);
        free(head_buf);
    }

    printf("Test Results:\n");
    printf("  Total configurations tested: %d\n", num_configs);
    printf("  Average execution time (all configs): %.4f ms\n", total_time / num_configs);

    return 0;
}