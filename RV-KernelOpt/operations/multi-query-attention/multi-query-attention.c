// ============================================================================
// Multi-Query Attention (MQA) implementation
// All query heads share single Key/Value head for extreme memory efficiency
// Scalar baseline + RVV optimizations (LMUL=1,2,4,8)
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    float *query;       // (batch, seq_len, hidden_size) - multiple query heads
    float *key;         // (batch, seq_len, head_dim) - single KV head
    float *value;       // (batch, seq_len, head_dim) - single KV head
    float *output;      // (batch, seq_len, hidden_size)
    float *scores;      // (batch, num_q_heads, seq_len, seq_len) - temporary
} MQABuffers;

typedef struct {
    int batch_size;
    int seq_len;
    int hidden_size;    // total hidden size (num_q_heads * head_dim)
    int num_q_heads;    // number of query heads
    int head_dim;       // hidden_size / num_q_heads
} MQAConfig;

// ============================================================================
// Scalar Implementation
// ============================================================================

static void scalar_softmax_1d(float *logits, int len) {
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

/**
 * @brief Multi-Query Attention - single KV head processing all Q heads
 *
 * q_heads: all query heads (shape: [num_q_heads, seq_len, head_dim])
 * k_single: single key head (shape: [seq_len, head_dim])
 * v_single: single value head (shape: [seq_len, head_dim])
 * output: output for all queries (shape: [num_q_heads, seq_len, head_dim])
 */
static void scalar_mqa_single_kv(
    float *output,           // [num_q_heads, seq_len, head_dim]
    const float *q_heads,    // [num_q_heads, seq_len, head_dim]
    const float *k_single,   // [seq_len, head_dim]
    const float *v_single,   // [seq_len, head_dim]
    float *scores,           // [num_q_heads, seq_len, seq_len] - temp
    int num_q_heads,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // For each query head
    for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
        const float *query = q_heads + q_idx * seq_len * head_dim;
        float *q_scores = scores + q_idx * seq_len * seq_len;
        float *q_output = output + q_idx * seq_len * head_dim;

        // Step 1: Compute Q·K^T (scores: seq_len × seq_len)
        // All Q heads use the same K, so computation is identical structure
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < seq_len; j++) {
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += query[i * head_dim + d] * k_single[j * head_dim + d];
                }
                q_scores[i * seq_len + j] = score * scale;
            }
        }

        // Step 2: Apply softmax to each row
        for (int i = 0; i < seq_len; i++) {
            scalar_softmax_1d(q_scores + i * seq_len, seq_len);
        }

        // Step 3: Multiply by single value head
        for (int i = 0; i < seq_len; i++) {
            for (int d = 0; d < head_dim; d++) {
                float out_val = 0.0f;
                for (int j = 0; j < seq_len; j++) {
                    out_val += q_scores[i * seq_len + j] * v_single[j * head_dim + d];
                }
                q_output[i * head_dim + d] = out_val;
            }
        }
    }
}

static void scalar_multiquery_attention(
    float *output,
    const float *input,  // (batch, seq_len, hidden_size)
    int batch_size,
    int seq_len,
    int hidden_size,
    int num_q_heads,
    float *scores_buf,
    float *head_buf
) {
    int head_dim = hidden_size / num_q_heads;

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_len * hidden_size;
        float *output_b = output + b * seq_len * hidden_size;

        // Extract single K and V heads
        float *head_k = head_buf;
        float *head_v = head_buf + seq_len * head_dim;
        float *head_q_all = head_buf + 2 * seq_len * head_dim;
        float *head_out_all = head_buf + (2 + num_q_heads) * seq_len * head_dim;

        // Extract K and V from input (treated as Q for self-attention)
        for (int i = 0; i < seq_len; i++) {
            for (int d = 0; d < head_dim; d++) {
                // Use first head data for K and V
                int idx = i * hidden_size + d;
                head_k[i * head_dim + d] = input_b[idx];
                head_v[i * head_dim + d] = input_b[idx];
            }
        }

        // Extract all Q heads
        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                for (int d = 0; d < head_dim; d++) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    head_q_all[q_idx * seq_len * head_dim + i * head_dim + d] = input_b[idx];
                }
            }
        }

        // Apply MQA
        float *mqa_scores = scores_buf + b * num_q_heads * seq_len * seq_len;
        scalar_mqa_single_kv(
            head_out_all, head_q_all, head_k, head_v, mqa_scores,
            num_q_heads, seq_len, head_dim
        );

        // Write output back
        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                for (int d = 0; d < head_dim; d++) {
                    output_b[i * hidden_size + q_idx * head_dim + d] =
                        head_out_all[q_idx * seq_len * head_dim + i * head_dim + d];
                }
            }
        }
    }
}


// ============================================================================
// Performance Testing
// ============================================================================

#define NUM_ITERATIONS 10

double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(void) {
    // Test configurations: varying seq_len, num_q_heads, head_dim
    // In MQA, all Q heads share 1 KV head - extreme memory efficiency
    typedef struct {
        int seq_len;
        int num_q_heads;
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
    double total_time = 0.0;

    for (int cfg = 0; cfg < num_configs; cfg++) {
        TestConfig test = configs[cfg];
        int hidden_size = test.head_dim * test.num_q_heads;
        int input_size = test.batch_size * test.seq_len * hidden_size;

        // MQA has single KV head, so scores buffer is per Q head
        int scores_size = test.batch_size * test.num_q_heads * test.seq_len * test.seq_len;

        // Head buffer: K(1), V(1), Q(all Q heads), Output(all Q heads)
        int head_buf_size = (2 * test.seq_len * test.head_dim) +  // K, V
                           (test.num_q_heads * test.seq_len * test.head_dim) +  // All Q
                           (test.num_q_heads * test.seq_len * test.head_dim);   // Output


        // Allocate memory
        float *input = (float *)malloc(input_size * sizeof(float));
        float *output = (float *)malloc(input_size * sizeof(float));
        float *scores_buf = (float *)malloc(scores_size * sizeof(float));
        float *head_buf = (float *)malloc(head_buf_size * sizeof(float));

        // Initialize input
        srand(42);
        for (int i = 0; i < input_size; i++) {
            input[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
        }

        MQAConfig mqa_config = {
            test.batch_size,
            test.seq_len,
            hidden_size,
            test.num_q_heads,
            test.head_dim
        };

        // Scalar implementation
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            scalar_multiquery_attention(
                output, input,
                test.batch_size, test.seq_len, hidden_size,
                test.num_q_heads,
                scores_buf, head_buf
            );
        }
        double time_end = get_time_ms();
        double scalar_time = (time_end - time_start) / NUM_ITERATIONS;
        total_time += scalar_time;

        float *output_scalar = (float *)malloc(input_size * sizeof(float));
        memcpy(output_scalar, output, input_size * sizeof(float));

       

        // Cleanup
        free(input);
        free(output);
        free(output_scalar);
        free(scores_buf);
        free(head_buf);
    }

    printf("Test Results:\n");
    printf("  Total configurations tested: %d\n", num_configs);
    printf("  Average execution time (all configs): %.4f ms\n", total_time / num_configs);

    return 0;
}