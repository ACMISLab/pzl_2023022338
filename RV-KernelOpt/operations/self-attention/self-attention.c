// ============================================================================
// Self-Attention implementation with Multi-Head Support
// Includes: Scalar baseline + RVV optimizations (LMUL=1,2,4,8)
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    float *query;      // (batch, seq_len, hidden_size)
    float *key;        // (batch, seq_len, hidden_size)
    float *value;      // (batch, seq_len, hidden_size)
    float *output;     // (batch, seq_len, hidden_size)
    float *scores;     // (batch, num_heads, seq_len, seq_len) - temporary buffer
    float *attn_weights; // (batch, num_heads, seq_len, seq_len) - after softmax
} AttentionBuffers;

typedef struct {
    int batch_size;
    int seq_len;
    int hidden_size;
    int num_heads;
    int head_dim;      // hidden_size / num_heads
} AttentionConfig;

// ============================================================================
// Scalar Implementation (基准实现)
// ============================================================================

static void scalar_softmax_1d(float *logits, int len) {
    // 寻找最大值以确保数值稳定性
    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    // 计算exp和总和
    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    // 归一化
    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        for (int i = 0; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static void scalar_scaled_dot_product_attention(
    float *output,
    const float *query,      // (seq_len, head_dim)
    const float *key,        // (seq_len, head_dim)
    const float *value,      // (seq_len, head_dim)
    float *scores,           // (seq_len, seq_len) - 临时缓冲区
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // 步骤1: 计算 Q·K^T (scores: seq_len × seq_len)
    for (int i = 0; i < seq_len; i++) {
        const float *q_row = query + i * head_dim;
        float *score_row = scores + i * seq_len;
        
        for (int j = 0; j < seq_len; j++) {
            const float *k_row = key + j * head_dim;
            float score = 0.0f;
            
            for (int d = 0; d < head_dim; d++) {
                score += q_row[d] * k_row[d];
            }
            score_row[j] = score * scale;
        }
    }

    // 步骤2: 对每一行应用softmax
    for (int i = 0; i < seq_len; i++) {
        scalar_softmax_1d(scores + i * seq_len, seq_len);
    }

    // 步骤3: 乘以values (attention输出: seq_len × head_dim)
    for (int i = 0; i < seq_len; i++) {
        const float *score_row = scores + i * seq_len;
        float *out_row = output + i * head_dim;
        
        for (int d = 0; d < head_dim; d++) {
            float out_val = 0.0f;
            
            for (int j = 0; j < seq_len; j++) {
                out_val += score_row[j] * value[j * head_dim + d];
            }
            out_row[d] = out_val;
        }
    }
}

static void scalar_multihead_attention(
    float *output,
    const float *input,     // (batch, seq_len, hidden_size)
    int batch_size,
    int seq_len,
    int hidden_size,
    int num_heads,
    float *scores_buf,      // (batch, num_heads, seq_len, seq_len)
    float *head_buf         // 每个头的临时缓冲区: 4 * seq_len * head_dim
) {
    int head_dim = hidden_size / num_heads;
    
    // 预计算一些常用的尺寸
    int seq_x_hidden = seq_len * hidden_size;
    int seq_x_head_dim = seq_len * head_dim;
    int seq_x_seq = seq_len * seq_len;

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_x_hidden;
        float *output_b = output + b * seq_x_hidden;

        for (int h = 0; h < num_heads; h++) {
            // 为当前头分配缓冲区
            float *head_q = head_buf;
            float *head_k = head_buf + seq_x_head_dim;
            float *head_v = head_buf + 2 * seq_x_head_dim;
            float *head_out = head_buf + 3 * seq_x_head_dim;

            // 提取这个头的query, key, value
            int head_offset = h * head_dim;
            for (int i = 0; i < seq_len; i++) {
                int input_idx = i * hidden_size + head_offset;
                int head_idx = i * head_dim;
                
                for (int d = 0; d < head_dim; d++) {
                    float val = input_b[input_idx + d];
                    head_q[head_idx + d] = val;
                    head_k[head_idx + d] = val;
                    head_v[head_idx + d] = val;
                }
            }

            // 应用scaled dot-product attention
            float *scores = scores_buf + b * num_heads * seq_x_seq + h * seq_x_seq;
            scalar_scaled_dot_product_attention(
                head_out, head_q, head_k, head_v, scores, seq_len, head_dim
            );

            // 将头的输出写回
            for (int i = 0; i < seq_len; i++) {
                int output_idx = i * hidden_size + head_offset;
                int head_out_idx = i * head_dim;
                
                for (int d = 0; d < head_dim; d++) {
                    output_b[output_idx + d] = head_out[head_out_idx + d];
                }
            }
        }
    }
}



// ============================================================================
// 性能测试
// ============================================================================

#define NUM_ITERATIONS 10

double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}


int main(void) {
    printf("========== Self-Attention Multi-Head Test ==========\n\n");

    // 测试配置：不同的seq_len、num_heads、head_dim
    typedef struct {
        int seq_len;
        int num_heads;
        int head_dim;
        int batch_size;
    } TestConfig;

    TestConfig configs[] = {
        {8, 4, 64, 1},
        {16, 8, 64, 4},
        {32, 16, 64, 8},
        {16, 8, 128, 16},
        {32, 16, 128, 1},
        {64, 32, 64, 4},
        {32, 32, 128, 8},
        {64, 64, 64, 16},
    };

    int num_configs = sizeof(configs) / sizeof(configs[0]);

    for (int cfg = 0; cfg < num_configs; cfg++) {
        TestConfig test = configs[cfg];
        int hidden_size = test.head_dim * test.num_heads;
        int input_size = test.batch_size * test.seq_len * hidden_size;
        int scores_size = test.batch_size * test.num_heads * test.seq_len * test.seq_len;
        int head_buf_size = 4 * test.seq_len * test.head_dim;  // Q, K, V, Out

        printf("配置: batch=%d, seq_len=%d, num_heads=%d, head_dim=%d (hidden=%d)\n",
               test.batch_size, test.seq_len, test.num_heads, test.head_dim, hidden_size);
        printf("==========================================\n");

        // 分配内存
        float *input = (float *)malloc(input_size * sizeof(float));
        float *output_scalar = (float *)malloc(input_size * sizeof(float));
        float *scores_buf = (float *)malloc(scores_size * sizeof(float));
        float *head_buf = (float *)malloc(head_buf_size * sizeof(float));

        // 使用随机值初始化输入
        srand(42);  // 固定种子以确保可重复性
        for (int i = 0; i < input_size; i++) {
            input[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
        }

        // 标量实现
        printf("\n[标量实现]\n");
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            scalar_multihead_attention(
                output_scalar, input,
                test.batch_size, test.seq_len, hidden_size, test.num_heads,
                scores_buf, head_buf
            );
        }
        double time_end = get_time_ms();
        double scalar_time = (time_end - time_start) / NUM_ITERATIONS;

        printf("执行时间: %.4f ms\n", scalar_time);

    

        // 清理
        free(input);
        free(output_scalar);
        free(scores_buf);
        free(head_buf);
    }


    return 0;
}