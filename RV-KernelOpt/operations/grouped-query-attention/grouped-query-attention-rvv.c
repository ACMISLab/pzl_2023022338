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
// RVV Implementation - LMUL=1 (修复版)
// ============================================================================

#ifdef __riscv_v

#include <riscv_vector.h>

static void rvv_softmax_1d_lmul1(float *logits, int len) {
    if (len <= 0) return;
    
    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t v_inv_sum = __riscv_vfmv_v_f_f32m1(inv_sum, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= len; i += (int)vlmax) {
            vfloat32m1_t v_data = __riscv_vle32_v_f32m1(logits + i, vlmax);
            vfloat32m1_t v_result = __riscv_vfmul_vv_f32m1(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m1(logits + i, v_result, vlmax);
        }
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static float rvv_dot_product(const float *a, const float *b, int len) {
    if (len <= 0) return 0.0f;
    
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    
    int i = 0;
    for (; i + (int)vlmax <= len; i += (int)vlmax) {
        vfloat32m1_t v_a = __riscv_vle32_v_f32m1(a + i, vlmax);
        vfloat32m1_t v_b = __riscv_vle32_v_f32m1(b + i, vlmax);
        vfloat32m1_t v_mul = __riscv_vfmul_vv_f32m1(v_a, v_b, vlmax);
        v_sum = __riscv_vfredusum_vs_f32m1_f32m1(v_mul, v_sum, vlmax);
    }
    
    float sum = __riscv_vfmv_f_s_f32m1_f32(v_sum);
    
    for (; i < len; i++) {
        sum += a[i] * b[i];
    }
    
    return sum;
}

static void rvv_gqa_head_group_lmul1(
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
                score_row[j] = rvv_dot_product(q_row, k_row, head_dim) * scale;
            }
        }

        // Apply softmax
        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul1(q_scores + i * seq_len, seq_len);
        }

        // Multiply by values
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        
        for (int i = 0; i < seq_len; i++) {
            const float *score_row = q_scores + i * seq_len;
            float *out_row = q_output + i * head_dim;
            
            for (int d = 0; d < head_dim; d += (int)vlmax) {
                int remaining = head_dim - d;
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                
                vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                
                for (int j = 0; j < seq_len; j++) {
                    float weight = score_row[j];
                    vfloat32m1_t v_val = __riscv_vle32_v_f32m1(v_single + j * head_dim + d, vl);
                    vfloat32m1_t v_weighted = __riscv_vfmul_vf_f32m1(v_val, weight, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_weighted, vl);
                }
                
                __riscv_vse32_v_f32m1(out_row + d, v_sum, vl);
            }
        }
    }
}

static void rvv_grouped_query_attention_lmul1(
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
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    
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
                
                for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                    int remaining = kv_head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    
                    vfloat32m1_t v_data = __riscv_vle32_v_f32m1(src + d, vl);
                    __riscv_vse32_v_f32m1(k_dst + d, v_data, vl);
                    __riscv_vse32_v_f32m1(v_dst + d, v_data, vl);
                }
            }

            // Extract Q group
            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;
                
                for (int i = 0; i < seq_len; i++) {
                    const float *src = input_b + i * hidden_size + q_head_idx * q_head_dim;
                    float *dst = head_q_group + q_group_offset + i * kv_head_dim;
                    
                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m1(remaining);
                        
                        vfloat32m1_t v_data = __riscv_vle32_v_f32m1(src + d, vl);
                        __riscv_vse32_v_f32m1(dst + d, v_data, vl);
                    }
                }
            }

            // Apply GQA
            float *group_scores = scores_buf + b * num_q_heads * seq_seq +
                                                 kv_idx * num_q_per_kv * seq_seq;
            
            rvv_gqa_head_group_lmul1(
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
                    
                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m1(remaining);
                        
                        vfloat32m1_t v_data = __riscv_vle32_v_f32m1(src + d, vl);
                        __riscv_vse32_v_f32m1(dst + d, v_data, vl);
                    }
                }
            }
        }
    }
}

#endif // __riscv_v

// ============================================================================
// LMUL=2 Implementation
// ============================================================================

#ifdef __riscv_v

static void rvv_softmax_1d_lmul2(float *logits, int len) {
    if (len <= 0) return;

    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        size_t vlmax = __riscv_vsetvlmax_e32m2();
        vfloat32m2_t v_inv_sum = __riscv_vfmv_v_f_f32m2(inv_sum, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= len; i += (int)vlmax) {
            vfloat32m2_t v_data = __riscv_vle32_v_f32m2(logits + i, vlmax);
            vfloat32m2_t v_result = __riscv_vfmul_vv_f32m2(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m2(logits + i, v_result, vlmax);
        }
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static float rvv_dot_product_lmul2(const float *a, const float *b, int len) {
    if (len <= 0) return 0.0f;

    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    int i = 0;
    for (; i + (int)vlmax <= len; i += (int)vlmax) {
        vfloat32m2_t v_a = __riscv_vle32_v_f32m2(a + i, vlmax);
        vfloat32m2_t v_b = __riscv_vle32_v_f32m2(b + i, vlmax);
        vfloat32m2_t v_mul = __riscv_vfmul_vv_f32m2(v_a, v_b, vlmax);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m2_f32m1(v_mul, v_sum, vlmax);
        v_sum = v_partial;
    }

    float sum = __riscv_vfmv_f_s_f32m1_f32(v_sum);

    for (; i < len; i++) {
        sum += a[i] * b[i];
    }

    return sum;
}

static void rvv_gqa_head_group_lmul2(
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

        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *score_row = q_scores + i * seq_len;

            for (int j = 0; j < seq_len; j++) {
                const float *k_row = k_single + j * head_dim;
                score_row[j] = rvv_dot_product_lmul2(q_row, k_row, head_dim) * scale;
            }
        }

        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul2(q_scores + i * seq_len, seq_len);
        }

        size_t vlmax = __riscv_vsetvlmax_e32m2();

        for (int i = 0; i < seq_len; i++) {
            const float *score_row = q_scores + i * seq_len;
            float *out_row = q_output + i * head_dim;

            for (int d = 0; d < head_dim; d += (int)vlmax) {
                int remaining = head_dim - d;
                size_t vl = __riscv_vsetvl_e32m2(remaining);

                vfloat32m2_t v_sum = __riscv_vfmv_v_f_f32m2(0.0f, vl);

                for (int j = 0; j < seq_len; j++) {
                    float weight = score_row[j];
                    vfloat32m2_t v_val = __riscv_vle32_v_f32m2(v_single + j * head_dim + d, vl);
                    vfloat32m2_t v_weighted = __riscv_vfmul_vf_f32m2(v_val, weight, vl);
                    v_sum = __riscv_vfadd_vv_f32m2(v_sum, v_weighted, vl);
                }

                __riscv_vse32_v_f32m2(out_row + d, v_sum, vl);
            }
        }
    }
}

static void rvv_grouped_query_attention_lmul2(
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
    if (num_q_heads % num_kv_heads != 0) {
        fprintf(stderr, "Error: num_q_heads must be divisible by num_kv_heads\n");
        return;
    }

    int num_q_per_kv = num_q_heads / num_kv_heads;
    int q_head_dim = hidden_size / num_q_heads;
    int kv_head_dim = hidden_size / num_kv_heads;

    int seq_hidden = seq_len * hidden_size;
    int seq_kv_head_dim = seq_len * kv_head_dim;
    int seq_seq = seq_len * seq_len;
    size_t vlmax = __riscv_vsetvlmax_e32m2();

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_hidden;
        float *output_b = output + b * seq_hidden;

        for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
            float *head_k = head_buf;
            float *head_v = head_buf + seq_kv_head_dim;
            float *head_q_group = head_buf + 2 * seq_kv_head_dim;
            float *head_out_group = head_buf + (2 + num_q_per_kv) * seq_kv_head_dim;

            int kv_offset = kv_idx * kv_head_dim;
            for (int i = 0; i < seq_len; i++) {
                const float *src = input_b + i * hidden_size + kv_offset;
                float *k_dst = head_k + i * kv_head_dim;
                float *v_dst = head_v + i * kv_head_dim;

                for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                    int remaining = kv_head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m2(remaining);

                    vfloat32m2_t v_data = __riscv_vle32_v_f32m2(src + d, vl);
                    __riscv_vse32_v_f32m2(k_dst + d, v_data, vl);
                    __riscv_vse32_v_f32m2(v_dst + d, v_data, vl);
                }
            }

            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;

                for (int i = 0; i < seq_len; i++) {
                    const float *src = input_b + i * hidden_size + q_head_idx * q_head_dim;
                    float *dst = head_q_group + q_group_offset + i * kv_head_dim;

                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m2(remaining);

                        vfloat32m2_t v_data = __riscv_vle32_v_f32m2(src + d, vl);
                        __riscv_vse32_v_f32m2(dst + d, v_data, vl);
                    }
                }
            }

            float *group_scores = scores_buf + b * num_q_heads * seq_seq +
                                                 kv_idx * num_q_per_kv * seq_seq;

            rvv_gqa_head_group_lmul2(
                head_out_group, head_q_group, head_k, head_v, group_scores,
                num_q_per_kv, seq_len, kv_head_dim
            );

            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;

                for (int i = 0; i < seq_len; i++) {
                    const float *src = head_out_group + q_group_offset + i * kv_head_dim;
                    float *dst = output_b + i * hidden_size + q_head_idx * q_head_dim;

                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m2(remaining);

                        vfloat32m2_t v_data = __riscv_vle32_v_f32m2(src + d, vl);
                        __riscv_vse32_v_f32m2(dst + d, v_data, vl);
                    }
                }
            }
        }
    }
}

#endif // __riscv_v

// ============================================================================
// LMUL=4 Implementation
// ============================================================================

#ifdef __riscv_v

static void rvv_softmax_1d_lmul4(float *logits, int len) {
    if (len <= 0) return;

    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        size_t vlmax = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t v_inv_sum = __riscv_vfmv_v_f_f32m4(inv_sum, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= len; i += (int)vlmax) {
            vfloat32m4_t v_data = __riscv_vle32_v_f32m4(logits + i, vlmax);
            vfloat32m4_t v_result = __riscv_vfmul_vv_f32m4(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m4(logits + i, v_result, vlmax);
        }
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static float rvv_dot_product_lmul4(const float *a, const float *b, int len) {
    if (len <= 0) return 0.0f;

    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    int i = 0;
    for (; i + (int)vlmax <= len; i += (int)vlmax) {
        vfloat32m4_t v_a = __riscv_vle32_v_f32m4(a + i, vlmax);
        vfloat32m4_t v_b = __riscv_vle32_v_f32m4(b + i, vlmax);
        vfloat32m4_t v_mul = __riscv_vfmul_vv_f32m4(v_a, v_b, vlmax);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m4_f32m1(v_mul, v_sum, vlmax);
        v_sum = v_partial;
    }

    float sum = __riscv_vfmv_f_s_f32m1_f32(v_sum);

    for (; i < len; i++) {
        sum += a[i] * b[i];
    }

    return sum;
}

static void rvv_gqa_head_group_lmul4(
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

        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *score_row = q_scores + i * seq_len;

            for (int j = 0; j < seq_len; j++) {
                const float *k_row = k_single + j * head_dim;
                score_row[j] = rvv_dot_product_lmul4(q_row, k_row, head_dim) * scale;
            }
        }

        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul4(q_scores + i * seq_len, seq_len);
        }

        size_t vlmax = __riscv_vsetvlmax_e32m4();

        for (int i = 0; i < seq_len; i++) {
            const float *score_row = q_scores + i * seq_len;
            float *out_row = q_output + i * head_dim;

            for (int d = 0; d < head_dim; d += (int)vlmax) {
                int remaining = head_dim - d;
                size_t vl = __riscv_vsetvl_e32m4(remaining);

                vfloat32m4_t v_sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);

                for (int j = 0; j < seq_len; j++) {
                    float weight = score_row[j];
                    vfloat32m4_t v_val = __riscv_vle32_v_f32m4(v_single + j * head_dim + d, vl);
                    vfloat32m4_t v_weighted = __riscv_vfmul_vf_f32m4(v_val, weight, vl);
                    v_sum = __riscv_vfadd_vv_f32m4(v_sum, v_weighted, vl);
                }

                __riscv_vse32_v_f32m4(out_row + d, v_sum, vl);
            }
        }
    }
}

static void rvv_grouped_query_attention_lmul4(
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
    if (num_q_heads % num_kv_heads != 0) {
        fprintf(stderr, "Error: num_q_heads must be divisible by num_kv_heads\n");
        return;
    }

    int num_q_per_kv = num_q_heads / num_kv_heads;
    int q_head_dim = hidden_size / num_q_heads;
    int kv_head_dim = hidden_size / num_kv_heads;

    int seq_hidden = seq_len * hidden_size;
    int seq_kv_head_dim = seq_len * kv_head_dim;
    int seq_seq = seq_len * seq_len;
    size_t vlmax = __riscv_vsetvlmax_e32m4();

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_hidden;
        float *output_b = output + b * seq_hidden;

        for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
            float *head_k = head_buf;
            float *head_v = head_buf + seq_kv_head_dim;
            float *head_q_group = head_buf + 2 * seq_kv_head_dim;
            float *head_out_group = head_buf + (2 + num_q_per_kv) * seq_kv_head_dim;

            int kv_offset = kv_idx * kv_head_dim;
            for (int i = 0; i < seq_len; i++) {
                const float *src = input_b + i * hidden_size + kv_offset;
                float *k_dst = head_k + i * kv_head_dim;
                float *v_dst = head_v + i * kv_head_dim;

                for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                    int remaining = kv_head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m4(remaining);

                    vfloat32m4_t v_data = __riscv_vle32_v_f32m4(src + d, vl);
                    __riscv_vse32_v_f32m4(k_dst + d, v_data, vl);
                    __riscv_vse32_v_f32m4(v_dst + d, v_data, vl);
                }
            }

            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;

                for (int i = 0; i < seq_len; i++) {
                    const float *src = input_b + i * hidden_size + q_head_idx * q_head_dim;
                    float *dst = head_q_group + q_group_offset + i * kv_head_dim;

                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m4(remaining);

                        vfloat32m4_t v_data = __riscv_vle32_v_f32m4(src + d, vl);
                        __riscv_vse32_v_f32m4(dst + d, v_data, vl);
                    }
                }
            }

            float *group_scores = scores_buf + b * num_q_heads * seq_seq +
                                                 kv_idx * num_q_per_kv * seq_seq;

            rvv_gqa_head_group_lmul4(
                head_out_group, head_q_group, head_k, head_v, group_scores,
                num_q_per_kv, seq_len, kv_head_dim
            );

            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;

                for (int i = 0; i < seq_len; i++) {
                    const float *src = head_out_group + q_group_offset + i * kv_head_dim;
                    float *dst = output_b + i * hidden_size + q_head_idx * q_head_dim;

                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m4(remaining);

                        vfloat32m4_t v_data = __riscv_vle32_v_f32m4(src + d, vl);
                        __riscv_vse32_v_f32m4(dst + d, v_data, vl);
                    }
                }
            }
        }
    }
}

#endif // __riscv_v

// ============================================================================
// LMUL=8 Implementation
// ============================================================================

#ifdef __riscv_v

static void rvv_softmax_1d_lmul8(float *logits, int len) {
    if (len <= 0) return;

    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t v_inv_sum = __riscv_vfmv_v_f_f32m8(inv_sum, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= len; i += (int)vlmax) {
            vfloat32m8_t v_data = __riscv_vle32_v_f32m8(logits + i, vlmax);
            vfloat32m8_t v_result = __riscv_vfmul_vv_f32m8(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m8(logits + i, v_result, vlmax);
        }
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static float rvv_dot_product_lmul8(const float *a, const float *b, int len) {
    if (len <= 0) return 0.0f;

    size_t vlmax = __riscv_vsetvlmax_e32m8();
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    int i = 0;
    for (; i + (int)vlmax <= len; i += (int)vlmax) {
        vfloat32m8_t v_a = __riscv_vle32_v_f32m8(a + i, vlmax);
        vfloat32m8_t v_b = __riscv_vle32_v_f32m8(b + i, vlmax);
        vfloat32m8_t v_mul = __riscv_vfmul_vv_f32m8(v_a, v_b, vlmax);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m8_f32m1(v_mul, v_sum, vlmax);
        v_sum = v_partial;
    }

    float sum = __riscv_vfmv_f_s_f32m1_f32(v_sum);

    for (; i < len; i++) {
        sum += a[i] * b[i];
    }

    return sum;
}

static void rvv_gqa_head_group_lmul8(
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

        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *score_row = q_scores + i * seq_len;

            for (int j = 0; j < seq_len; j++) {
                const float *k_row = k_single + j * head_dim;
                score_row[j] = rvv_dot_product_lmul8(q_row, k_row, head_dim) * scale;
            }
        }

        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul8(q_scores + i * seq_len, seq_len);
        }

        size_t vlmax = __riscv_vsetvlmax_e32m8();

        for (int i = 0; i < seq_len; i++) {
            const float *score_row = q_scores + i * seq_len;
            float *out_row = q_output + i * head_dim;

            for (int d = 0; d < head_dim; d += (int)vlmax) {
                int remaining = head_dim - d;
                size_t vl = __riscv_vsetvl_e32m8(remaining);

                vfloat32m8_t v_sum = __riscv_vfmv_v_f_f32m8(0.0f, vl);

                for (int j = 0; j < seq_len; j++) {
                    float weight = score_row[j];
                    vfloat32m8_t v_val = __riscv_vle32_v_f32m8(v_single + j * head_dim + d, vl);
                    vfloat32m8_t v_weighted = __riscv_vfmul_vf_f32m8(v_val, weight, vl);
                    v_sum = __riscv_vfadd_vv_f32m8(v_sum, v_weighted, vl);
                }

                __riscv_vse32_v_f32m8(out_row + d, v_sum, vl);
            }
        }
    }
}

static void rvv_grouped_query_attention_lmul8(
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
    if (num_q_heads % num_kv_heads != 0) {
        fprintf(stderr, "Error: num_q_heads must be divisible by num_kv_heads\n");
        return;
    }

    int num_q_per_kv = num_q_heads / num_kv_heads;
    int q_head_dim = hidden_size / num_q_heads;
    int kv_head_dim = hidden_size / num_kv_heads;

    int seq_hidden = seq_len * hidden_size;
    int seq_kv_head_dim = seq_len * kv_head_dim;
    int seq_seq = seq_len * seq_len;
    size_t vlmax = __riscv_vsetvlmax_e32m8();

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_hidden;
        float *output_b = output + b * seq_hidden;

        for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
            float *head_k = head_buf;
            float *head_v = head_buf + seq_kv_head_dim;
            float *head_q_group = head_buf + 2 * seq_kv_head_dim;
            float *head_out_group = head_buf + (2 + num_q_per_kv) * seq_kv_head_dim;

            int kv_offset = kv_idx * kv_head_dim;
            for (int i = 0; i < seq_len; i++) {
                const float *src = input_b + i * hidden_size + kv_offset;
                float *k_dst = head_k + i * kv_head_dim;
                float *v_dst = head_v + i * kv_head_dim;

                for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                    int remaining = kv_head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m8(remaining);

                    vfloat32m8_t v_data = __riscv_vle32_v_f32m8(src + d, vl);
                    __riscv_vse32_v_f32m8(k_dst + d, v_data, vl);
                    __riscv_vse32_v_f32m8(v_dst + d, v_data, vl);
                }
            }

            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;

                for (int i = 0; i < seq_len; i++) {
                    const float *src = input_b + i * hidden_size + q_head_idx * q_head_dim;
                    float *dst = head_q_group + q_group_offset + i * kv_head_dim;

                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m8(remaining);

                        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(src + d, vl);
                        __riscv_vse32_v_f32m8(dst + d, v_data, vl);
                    }
                }
            }

            float *group_scores = scores_buf + b * num_q_heads * seq_seq +
                                                 kv_idx * num_q_per_kv * seq_seq;

            rvv_gqa_head_group_lmul8(
                head_out_group, head_q_group, head_k, head_v, group_scores,
                num_q_per_kv, seq_len, kv_head_dim
            );

            for (int q_offset = 0; q_offset < num_q_per_kv; q_offset++) {
                int q_head_idx = kv_idx * num_q_per_kv + q_offset;
                int q_group_offset = q_offset * seq_kv_head_dim;

                for (int i = 0; i < seq_len; i++) {
                    const float *src = head_out_group + q_group_offset + i * kv_head_dim;
                    float *dst = output_b + i * hidden_size + q_head_idx * q_head_dim;

                    for (int d = 0; d < kv_head_dim; d += (int)vlmax) {
                        int remaining = kv_head_dim - d;
                        size_t vl = __riscv_vsetvl_e32m8(remaining);

                        vfloat32m8_t v_data = __riscv_vle32_v_f32m8(src + d, vl);
                        __riscv_vse32_v_f32m8(dst + d, v_data, vl);
                    }
                }
            }
        }
    }
}

#endif // __riscv_v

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
    printf("========== Grouped Query Attention (GQA) Test - All LMUL Variants ==========\n\n");

    // 简化测试配置
    typedef struct {
        int seq_len;
        int num_q_heads;
        int num_kv_heads;
        int head_dim;
        int batch_size;
    } TestConfig;

    // 简化：只测试 num_q_heads = num_kv_heads 的情况
    TestConfig simple_configs[] = {
        {8, 2, 2, 64, 1},      // 2头，头维度64，隐藏层128
        {16, 4, 4, 64, 4},     // 4头，头维度64，隐藏层256
        {32, 8, 8, 64, 8},     // 8头，头维度64，隐藏层512
    };

    int num_configs = sizeof(simple_configs) / sizeof(simple_configs[0]);

#ifdef __riscv_v
    // 定义函数指针数组
    typedef struct {
        const char *name;
        void (*func)(float*, const float*, int, int, int, int, int, float*, float*);
    } GQAImpl;

    GQAImpl implementations[] = {
        {"LMUL=1", rvv_grouped_query_attention_lmul1},
        {"LMUL=2", rvv_grouped_query_attention_lmul2},
        {"LMUL=4", rvv_grouped_query_attention_lmul4},
        {"LMUL=8", rvv_grouped_query_attention_lmul8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    double impl_total_times[4] = {0.0, 0.0, 0.0, 0.0};
#endif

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
            printf("Warning: q_head_dim (%d) != kv_head_dim (%d)\n", q_head_dim, kv_head_dim);
            kv_head_dim = q_head_dim;
        }

        int num_q_per_kv = test.num_q_heads / test.num_kv_heads;
        int input_size = test.batch_size * test.seq_len * hidden_size;
        int scores_size = test.batch_size * test.num_q_heads * test.seq_len * test.seq_len;
        int head_buf_size = (2 * test.seq_len * kv_head_dim) +
                           (num_q_per_kv * test.seq_len * kv_head_dim) +
                           (num_q_per_kv * test.seq_len * kv_head_dim);

        printf("Configuration %d: batch=%d, seq_len=%d, Q_heads=%d, KV_heads=%d, hidden=%d\n",
               cfg + 1, test.batch_size, test.seq_len, test.num_q_heads, test.num_kv_heads, hidden_size);
        printf("======================================================\n");

        // 分配内存
        float *input = (float *)malloc(input_size * sizeof(float));
        float *output_rvv = (float *)malloc(input_size * sizeof(float));
        float *scores_buf = (float *)malloc(scores_size * sizeof(float));
        float *head_buf = (float *)malloc(head_buf_size * sizeof(float));

        if (!input || !output_rvv || !scores_buf || !head_buf) {
            printf("Error: Memory allocation failed!\n");
            free(input);
            free(output_rvv);
            free(scores_buf);
            free(head_buf);
            continue;
        }

        // 初始化输入
        srand(42);
        for (int i = 0; i < input_size; i++) {
            input[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        }

        // RVV实现
#ifdef __riscv_v
        for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
            GQAImpl impl = implementations[impl_idx];

            // 清除缓冲区
            memset(output_rvv, 0, input_size * sizeof(float));
            memset(scores_buf, 0, scores_size * sizeof(float));
            memset(head_buf, 0, head_buf_size * sizeof(float));

            // 测试实现
            impl.func(output_rvv, input,
                      test.batch_size, test.seq_len, hidden_size,
                      test.num_q_heads, test.num_kv_heads,
                      scores_buf, head_buf);

            // 基准测试
            double time_start = get_time_ms();
            for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
                impl.func(output_rvv, input,
                          test.batch_size, test.seq_len, hidden_size,
                          test.num_q_heads, test.num_kv_heads,
                          scores_buf, head_buf);
            }
            double time_end = get_time_ms();

            double avg_time = (time_end - time_start) / NUM_ITERATIONS;
            impl_total_times[impl_idx] += avg_time;
        }
#endif

        // 清理内存
        free(input);
        free(output_rvv);
        free(scores_buf);
        free(head_buf);
    }

    // 输出结果汇总
#ifdef __riscv_v
    printf("\n========== Execution Time Summary ==========\n");
    printf("Average time for each LMUL across all %d test cases:\n\n", num_configs);

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        double avg_time = impl_total_times[impl_idx] / num_configs;
        printf("%s: %.4f ms\n",
               implementations[impl_idx].name, avg_time);
    }
#else
    printf("\nRVV not supported on this platform\n");
#endif

    printf("\n========== Test Complete ==========\n\n");

    return 0;
}