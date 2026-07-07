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
// RVV Implementation - LMUL=1
// ============================================================================

#ifdef __riscv_v

#include <riscv_vector.h>

static void rvv_softmax_1d_lmul1(float *logits, int len) {
    // Find max for numerical stability (scalar)
    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    // Compute exp and sum (scalar)
    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    // Normalize using RVV
    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        size_t vl;
        for (int i = 0; i < len; i += vl) {
            vl = __riscv_vsetvl_e32m1(len - i);
            vfloat32m1_t v_data = __riscv_vle32_v_f32m1(logits + i, vl);
            vfloat32m1_t v_result = __riscv_vfmul_vf_f32m1(v_data, inv_sum, vl);
            __riscv_vse32_v_f32m1(logits + i, v_result, vl);
        }
    }
}

static void rvv_mqa_single_kv_lmul1(
    float *output,
    const float *q_heads,
    const float *k_single,
    const float *v_single,
    float *scores,
    int num_q_heads,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
        const float *query = q_heads + q_idx * seq_len * head_dim;
        float *q_scores = scores + q_idx * seq_len * seq_len;
        float *q_output = output + q_idx * seq_len * head_dim;

        // Step 1: Compute Q·K^T (vectorized dot product)
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < seq_len; j++) {
                float score = 0.0f;
                
                // Vectorized dot product
                size_t vl;
                int d = 0;
                for (; d < head_dim; d += vl) {
                    vl = __riscv_vsetvl_e32m1(head_dim - d);
                    vfloat32m1_t v_q = __riscv_vle32_v_f32m1(query + i * head_dim + d, vl);
                    vfloat32m1_t v_k = __riscv_vle32_v_f32m1(k_single + j * head_dim + d, vl);
                    vfloat32m1_t v_prod = __riscv_vfmul_vv_f32m1(v_q, v_k, vl);

                    // Element-by-element reduction to match scalar ordering
                    for (size_t ki = 0; ki < vl; ki++) {
                        score += __riscv_vfmv_f_s_f32m1_f32(
                            __riscv_vslidedown_vx_f32m1(v_prod, ki, vl));
                    }
                }
                
                q_scores[i * seq_len + j] = score * scale;
            }
        }

        // Step 2: Apply softmax to each row
        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul1(q_scores + i * seq_len, seq_len);
        }

        // Step 3: Multiply by single value head
        // 这里使用标量版本确保正确性，稍后我们会优化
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

// Optimized RVV version: vectorize across seq_len/head_dim without reordering sums.
static void rvv_mqa_single_kv_lmul1_optimized(
    float *output,
    const float *q_heads,
    const float *k_single,
    const float *v_single,
    float *scores,
    int num_q_heads,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    long k_stride = (long)(head_dim * sizeof(float));
    for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
        const float *query = q_heads + q_idx * seq_len * head_dim;
        float *q_scores = scores + q_idx * seq_len * seq_len;
        float *q_output = output + q_idx * seq_len * head_dim;
        // Step 1: Compute Q*K^T (vectorize across seq_len to avoid reductions).
        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *q_scores_row = q_scores + i * seq_len;
            for (int j = 0; j < seq_len; ) {
                size_t vl = __riscv_vsetvl_e32m1(seq_len - j);
                vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                for (int d = 0; d < head_dim; d++) {
                    float q_val = q_row[d];
                    const float *k_ptr = k_single + j * head_dim + d;
                    vfloat32m1_t v_k = __riscv_vlse32_v_f32m1(k_ptr, k_stride, vl);
                    vfloat32m1_t v_mul = __riscv_vfmul_vf_f32m1(v_k, q_val, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_mul, vl);
                }
                v_sum = __riscv_vfmul_vf_f32m1(v_sum, scale, vl);
                __riscv_vse32_v_f32m1(q_scores_row + j, v_sum, vl);
                j += (int)vl;
            }
        }
        // Step 2: Apply softmax to each row
        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul1(q_scores + i * seq_len, seq_len);
        }
        // Step 3: Multiply by single value head (vectorize across head_dim).
        for (int i = 0; i < seq_len; i++) {
            const float *q_scores_row = q_scores + i * seq_len;
            float *q_output_row = q_output + i * head_dim;
            for (int d = 0; d < head_dim; ) {
                size_t vl = __riscv_vsetvl_e32m1(head_dim - d);
                vfloat32m1_t v_acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                for (int j = 0; j < seq_len; j++) {
                    float att = q_scores_row[j];
                    const float *v_ptr = v_single + j * head_dim + d;
                    vfloat32m1_t v_v = __riscv_vle32_v_f32m1(v_ptr, vl);
                    vfloat32m1_t v_mul = __riscv_vfmul_vf_f32m1(v_v, att, vl);
                    v_acc = __riscv_vfadd_vv_f32m1(v_acc, v_mul, vl);
                }
                __riscv_vse32_v_f32m1(q_output_row + d, v_acc, vl);
                d += (int)vl;
            }
        }
    }
}

static void rvv_multiquery_attention_lmul1(
    float *output,
    const float *input,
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

        float *head_k = head_buf;
        float *head_v = head_buf + seq_len * head_dim;
        float *head_q_all = head_buf + 2 * seq_len * head_dim;
        float *head_out_all = head_buf + (2 + num_q_heads) * seq_len * head_dim;

        // Extract K and V (vectorized)
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        for (int i = 0; i < seq_len; i++) {
            int d = 0;
            for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                int idx = i * hidden_size + d;
                vfloat32m1_t v_data = __riscv_vle32_v_f32m1(input_b + idx, vlmax);
                __riscv_vse32_v_f32m1(head_k + i * head_dim + d, v_data, vlmax);
                __riscv_vse32_v_f32m1(head_v + i * head_dim + d, v_data, vlmax);
            }
            for (; d < head_dim; d++) {
                int idx = i * hidden_size + d;
                head_k[i * head_dim + d] = input_b[idx];
                head_v[i * head_dim + d] = input_b[idx];
            }
        }

        // Extract all Q heads (vectorized)
        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    vfloat32m1_t v_data = __riscv_vle32_v_f32m1(input_b + idx, vlmax);
                    __riscv_vse32_v_f32m1(head_q_all + q_idx * seq_len * head_dim +
                                         i * head_dim + d, v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    head_q_all[q_idx * seq_len * head_dim + i * head_dim + d] = input_b[idx];
                }
            }
        }

        float *mqa_scores = scores_buf + b * num_q_heads * seq_len * seq_len;
        
        // 使用优化的版本
        // Use optimized RVV path.
        rvv_mqa_single_kv_lmul1_optimized(
            head_out_all, head_q_all, head_k, head_v, mqa_scores,
            num_q_heads, seq_len, head_dim
        );

        // Write output (vectorized)
        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    vfloat32m1_t v_data = __riscv_vle32_v_f32m1(
                        head_out_all + q_idx * seq_len * head_dim +
                        i * head_dim + d, vlmax);
                    __riscv_vse32_v_f32m1(
                        output_b + i * hidden_size + q_idx * head_dim + d,
                        v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    output_b[i * hidden_size + q_idx * head_dim + d] =
                        head_out_all[q_idx * seq_len * head_dim + i * head_dim + d];
                }
            }
        }
    }
}

#endif // __riscv_v

// ============================================================================
// RVV Implementation - LMUL=2
// ============================================================================

#ifdef __riscv_v

static void rvv_softmax_1d_lmul2(float *logits, int len) {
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
        size_t vl;
        for (int i = 0; i < len; i += vl) {
            vl = __riscv_vsetvl_e32m2(len - i);
            vfloat32m2_t v_data = __riscv_vle32_v_f32m2(logits + i, vl);
            vfloat32m2_t v_result = __riscv_vfmul_vf_f32m2(v_data, inv_sum, vl);
            __riscv_vse32_v_f32m2(logits + i, v_result, vl);
        }
    }
}

static void rvv_mqa_single_kv_lmul2_optimized(
    float *output,
    const float *q_heads,
    const float *k_single,
    const float *v_single,
    float *scores,
    int num_q_heads,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    long k_stride = (long)(head_dim * sizeof(float));
    for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
        const float *query = q_heads + q_idx * seq_len * head_dim;
        float *q_scores = scores + q_idx * seq_len * seq_len;
        float *q_output = output + q_idx * seq_len * head_dim;

        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *q_scores_row = q_scores + i * seq_len;
            for (int j = 0; j < seq_len; ) {
                size_t vl = __riscv_vsetvl_e32m2(seq_len - j);
                vfloat32m2_t v_sum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                for (int d = 0; d < head_dim; d++) {
                    float q_val = q_row[d];
                    const float *k_ptr = k_single + j * head_dim + d;
                    vfloat32m2_t v_k = __riscv_vlse32_v_f32m2(k_ptr, k_stride, vl);
                    vfloat32m2_t v_mul = __riscv_vfmul_vf_f32m2(v_k, q_val, vl);
                    v_sum = __riscv_vfadd_vv_f32m2(v_sum, v_mul, vl);
                }
                v_sum = __riscv_vfmul_vf_f32m2(v_sum, scale, vl);
                __riscv_vse32_v_f32m2(q_scores_row + j, v_sum, vl);
                j += (int)vl;
            }
        }

        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul2(q_scores + i * seq_len, seq_len);
        }

        for (int i = 0; i < seq_len; i++) {
            const float *q_scores_row = q_scores + i * seq_len;
            float *q_output_row = q_output + i * head_dim;
            for (int d = 0; d < head_dim; ) {
                size_t vl = __riscv_vsetvl_e32m2(head_dim - d);
                vfloat32m2_t v_acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                for (int j = 0; j < seq_len; j++) {
                    float att = q_scores_row[j];
                    const float *v_ptr = v_single + j * head_dim + d;
                    vfloat32m2_t v_v = __riscv_vle32_v_f32m2(v_ptr, vl);
                    vfloat32m2_t v_mul = __riscv_vfmul_vf_f32m2(v_v, att, vl);
                    v_acc = __riscv_vfadd_vv_f32m2(v_acc, v_mul, vl);
                }
                __riscv_vse32_v_f32m2(q_output_row + d, v_acc, vl);
                d += (int)vl;
            }
        }
    }
}

static void rvv_multiquery_attention_lmul2(
    float *output,
    const float *input,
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

        float *head_k = head_buf;
        float *head_v = head_buf + seq_len * head_dim;
        float *head_q_all = head_buf + 2 * seq_len * head_dim;
        float *head_out_all = head_buf + (2 + num_q_heads) * seq_len * head_dim;

        size_t vlmax = __riscv_vsetvlmax_e32m2();
        for (int i = 0; i < seq_len; i++) {
            int d = 0;
            for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                int idx = i * hidden_size + d;
                vfloat32m2_t v_data = __riscv_vle32_v_f32m2(input_b + idx, vlmax);
                __riscv_vse32_v_f32m2(head_k + i * head_dim + d, v_data, vlmax);
                __riscv_vse32_v_f32m2(head_v + i * head_dim + d, v_data, vlmax);
            }
            for (; d < head_dim; d++) {
                int idx = i * hidden_size + d;
                head_k[i * head_dim + d] = input_b[idx];
                head_v[i * head_dim + d] = input_b[idx];
            }
        }

        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    vfloat32m2_t v_data = __riscv_vle32_v_f32m2(input_b + idx, vlmax);
                    __riscv_vse32_v_f32m2(head_q_all + q_idx * seq_len * head_dim +
                                         i * head_dim + d, v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    head_q_all[q_idx * seq_len * head_dim + i * head_dim + d] = input_b[idx];
                }
            }
        }

        float *mqa_scores = scores_buf + b * num_q_heads * seq_len * seq_len;
        rvv_mqa_single_kv_lmul2_optimized(
            head_out_all, head_q_all, head_k, head_v, mqa_scores,
            num_q_heads, seq_len, head_dim
        );

        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    vfloat32m2_t v_data = __riscv_vle32_v_f32m2(
                        head_out_all + q_idx * seq_len * head_dim +
                        i * head_dim + d, vlmax);
                    __riscv_vse32_v_f32m2(
                        output_b + i * hidden_size + q_idx * head_dim + d,
                        v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    output_b[i * hidden_size + q_idx * head_dim + d] =
                        head_out_all[q_idx * seq_len * head_dim + i * head_dim + d];
                }
            }
        }
    }
}

#endif // __riscv_v

// ============================================================================
// RVV Implementation - LMUL=4
// ============================================================================

#ifdef __riscv_v

static void rvv_softmax_1d_lmul4(float *logits, int len) {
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
        size_t vl;
        for (int i = 0; i < len; i += vl) {
            vl = __riscv_vsetvl_e32m4(len - i);
            vfloat32m4_t v_data = __riscv_vle32_v_f32m4(logits + i, vl);
            vfloat32m4_t v_result = __riscv_vfmul_vf_f32m4(v_data, inv_sum, vl);
            __riscv_vse32_v_f32m4(logits + i, v_result, vl);
        }
    }
}

static void rvv_mqa_single_kv_lmul4_optimized(
    float *output,
    const float *q_heads,
    const float *k_single,
    const float *v_single,
    float *scores,
    int num_q_heads,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    long k_stride = (long)(head_dim * sizeof(float));
    for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
        const float *query = q_heads + q_idx * seq_len * head_dim;
        float *q_scores = scores + q_idx * seq_len * seq_len;
        float *q_output = output + q_idx * seq_len * head_dim;

        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *q_scores_row = q_scores + i * seq_len;
            for (int j = 0; j < seq_len; ) {
                size_t vl = __riscv_vsetvl_e32m4(seq_len - j);
                vfloat32m4_t v_sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                for (int d = 0; d < head_dim; d++) {
                    float q_val = q_row[d];
                    const float *k_ptr = k_single + j * head_dim + d;
                    vfloat32m4_t v_k = __riscv_vlse32_v_f32m4(k_ptr, k_stride, vl);
                    vfloat32m4_t v_mul = __riscv_vfmul_vf_f32m4(v_k, q_val, vl);
                    v_sum = __riscv_vfadd_vv_f32m4(v_sum, v_mul, vl);
                }
                v_sum = __riscv_vfmul_vf_f32m4(v_sum, scale, vl);
                __riscv_vse32_v_f32m4(q_scores_row + j, v_sum, vl);
                j += (int)vl;
            }
        }

        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul4(q_scores + i * seq_len, seq_len);
        }

        for (int i = 0; i < seq_len; i++) {
            const float *q_scores_row = q_scores + i * seq_len;
            float *q_output_row = q_output + i * head_dim;
            for (int d = 0; d < head_dim; ) {
                size_t vl = __riscv_vsetvl_e32m4(head_dim - d);
                vfloat32m4_t v_acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                for (int j = 0; j < seq_len; j++) {
                    float att = q_scores_row[j];
                    const float *v_ptr = v_single + j * head_dim + d;
                    vfloat32m4_t v_v = __riscv_vle32_v_f32m4(v_ptr, vl);
                    vfloat32m4_t v_mul = __riscv_vfmul_vf_f32m4(v_v, att, vl);
                    v_acc = __riscv_vfadd_vv_f32m4(v_acc, v_mul, vl);
                }
                __riscv_vse32_v_f32m4(q_output_row + d, v_acc, vl);
                d += (int)vl;
            }
        }
    }
}

static void rvv_multiquery_attention_lmul4(
    float *output,
    const float *input,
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

        float *head_k = head_buf;
        float *head_v = head_buf + seq_len * head_dim;
        float *head_q_all = head_buf + 2 * seq_len * head_dim;
        float *head_out_all = head_buf + (2 + num_q_heads) * seq_len * head_dim;

        size_t vlmax = __riscv_vsetvlmax_e32m4();
        for (int i = 0; i < seq_len; i++) {
            int d = 0;
            for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                int idx = i * hidden_size + d;
                vfloat32m4_t v_data = __riscv_vle32_v_f32m4(input_b + idx, vlmax);
                __riscv_vse32_v_f32m4(head_k + i * head_dim + d, v_data, vlmax);
                __riscv_vse32_v_f32m4(head_v + i * head_dim + d, v_data, vlmax);
            }
            for (; d < head_dim; d++) {
                int idx = i * hidden_size + d;
                head_k[i * head_dim + d] = input_b[idx];
                head_v[i * head_dim + d] = input_b[idx];
            }
        }

        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    vfloat32m4_t v_data = __riscv_vle32_v_f32m4(input_b + idx, vlmax);
                    __riscv_vse32_v_f32m4(head_q_all + q_idx * seq_len * head_dim +
                                         i * head_dim + d, v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    head_q_all[q_idx * seq_len * head_dim + i * head_dim + d] = input_b[idx];
                }
            }
        }

        float *mqa_scores = scores_buf + b * num_q_heads * seq_len * seq_len;
        rvv_mqa_single_kv_lmul4_optimized(
            head_out_all, head_q_all, head_k, head_v, mqa_scores,
            num_q_heads, seq_len, head_dim
        );

        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    vfloat32m4_t v_data = __riscv_vle32_v_f32m4(
                        head_out_all + q_idx * seq_len * head_dim +
                        i * head_dim + d, vlmax);
                    __riscv_vse32_v_f32m4(
                        output_b + i * hidden_size + q_idx * head_dim + d,
                        v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    output_b[i * hidden_size + q_idx * head_dim + d] =
                        head_out_all[q_idx * seq_len * head_dim + i * head_dim + d];
                }
            }
        }
    }
}

#endif // __riscv_v

// ============================================================================
// RVV Implementation - LMUL=8
// ============================================================================

#ifdef __riscv_v

static void rvv_softmax_1d_lmul8(float *logits, int len) {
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
        size_t vl;
        for (int i = 0; i < len; i += vl) {
            vl = __riscv_vsetvl_e32m8(len - i);
            vfloat32m8_t v_data = __riscv_vle32_v_f32m8(logits + i, vl);
            vfloat32m8_t v_result = __riscv_vfmul_vf_f32m8(v_data, inv_sum, vl);
            __riscv_vse32_v_f32m8(logits + i, v_result, vl);
        }
    }
}

static void rvv_mqa_single_kv_lmul8_optimized(
    float *output,
    const float *q_heads,
    const float *k_single,
    const float *v_single,
    float *scores,
    int num_q_heads,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    long k_stride = (long)(head_dim * sizeof(float));
    for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
        const float *query = q_heads + q_idx * seq_len * head_dim;
        float *q_scores = scores + q_idx * seq_len * seq_len;
        float *q_output = output + q_idx * seq_len * head_dim;

        for (int i = 0; i < seq_len; i++) {
            const float *q_row = query + i * head_dim;
            float *q_scores_row = q_scores + i * seq_len;
            for (int j = 0; j < seq_len; ) {
                size_t vl = __riscv_vsetvl_e32m8(seq_len - j);
                vfloat32m8_t v_sum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
                for (int d = 0; d < head_dim; d++) {
                    float q_val = q_row[d];
                    const float *k_ptr = k_single + j * head_dim + d;
                    vfloat32m8_t v_k = __riscv_vlse32_v_f32m8(k_ptr, k_stride, vl);
                    vfloat32m8_t v_mul = __riscv_vfmul_vf_f32m8(v_k, q_val, vl);
                    v_sum = __riscv_vfadd_vv_f32m8(v_sum, v_mul, vl);
                }
                v_sum = __riscv_vfmul_vf_f32m8(v_sum, scale, vl);
                __riscv_vse32_v_f32m8(q_scores_row + j, v_sum, vl);
                j += (int)vl;
            }
        }

        for (int i = 0; i < seq_len; i++) {
            rvv_softmax_1d_lmul8(q_scores + i * seq_len, seq_len);
        }

        for (int i = 0; i < seq_len; i++) {
            const float *q_scores_row = q_scores + i * seq_len;
            float *q_output_row = q_output + i * head_dim;
            for (int d = 0; d < head_dim; ) {
                size_t vl = __riscv_vsetvl_e32m8(head_dim - d);
                vfloat32m8_t v_acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
                for (int j = 0; j < seq_len; j++) {
                    float att = q_scores_row[j];
                    const float *v_ptr = v_single + j * head_dim + d;
                    vfloat32m8_t v_v = __riscv_vle32_v_f32m8(v_ptr, vl);
                    vfloat32m8_t v_mul = __riscv_vfmul_vf_f32m8(v_v, att, vl);
                    v_acc = __riscv_vfadd_vv_f32m8(v_acc, v_mul, vl);
                }
                __riscv_vse32_v_f32m8(q_output_row + d, v_acc, vl);
                d += (int)vl;
            }
        }
    }
}

static void rvv_multiquery_attention_lmul8(
    float *output,
    const float *input,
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

        float *head_k = head_buf;
        float *head_v = head_buf + seq_len * head_dim;
        float *head_q_all = head_buf + 2 * seq_len * head_dim;
        float *head_out_all = head_buf + (2 + num_q_heads) * seq_len * head_dim;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        for (int i = 0; i < seq_len; i++) {
            int d = 0;
            for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                int idx = i * hidden_size + d;
                vfloat32m8_t v_data = __riscv_vle32_v_f32m8(input_b + idx, vlmax);
                __riscv_vse32_v_f32m8(head_k + i * head_dim + d, v_data, vlmax);
                __riscv_vse32_v_f32m8(head_v + i * head_dim + d, v_data, vlmax);
            }
            for (; d < head_dim; d++) {
                int idx = i * hidden_size + d;
                head_k[i * head_dim + d] = input_b[idx];
                head_v[i * head_dim + d] = input_b[idx];
            }
        }

        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    vfloat32m8_t v_data = __riscv_vle32_v_f32m8(input_b + idx, vlmax);
                    __riscv_vse32_v_f32m8(head_q_all + q_idx * seq_len * head_dim +
                                         i * head_dim + d, v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    int idx = i * hidden_size + q_idx * head_dim + d;
                    head_q_all[q_idx * seq_len * head_dim + i * head_dim + d] = input_b[idx];
                }
            }
        }

        float *mqa_scores = scores_buf + b * num_q_heads * seq_len * seq_len;
        rvv_mqa_single_kv_lmul8_optimized(
            head_out_all, head_q_all, head_k, head_v, mqa_scores,
            num_q_heads, seq_len, head_dim
        );

        for (int q_idx = 0; q_idx < num_q_heads; q_idx++) {
            for (int i = 0; i < seq_len; i++) {
                int d = 0;
                for (; d + (int)vlmax <= head_dim; d += (int)vlmax) {
                    vfloat32m8_t v_data = __riscv_vle32_v_f32m8(
                        head_out_all + q_idx * seq_len * head_dim +
                        i * head_dim + d, vlmax);
                    __riscv_vse32_v_f32m8(
                        output_b + i * hidden_size + q_idx * head_dim + d,
                        v_data, vlmax);
                }
                for (; d < head_dim; d++) {
                    output_b[i * hidden_size + q_idx * head_dim + d] =
                        head_out_all[q_idx * seq_len * head_dim + i * head_dim + d];
                }
            }
        }
    }
}

#endif // __riscv_v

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
    printf("========== Multi-Query Attention (MQA) - All LMUL Variants ==========\n\n");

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

#ifdef __riscv_v
    typedef struct {
        const char *name;
        void (*func)(float*, const float*, int, int, int, int, float*, float*);
    } MQAImpl;

    MQAImpl implementations[] = {
        {"LMUL=1", rvv_multiquery_attention_lmul1},
        {"LMUL=2", rvv_multiquery_attention_lmul2},
        {"LMUL=4", rvv_multiquery_attention_lmul4},
        {"LMUL=8", rvv_multiquery_attention_lmul8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    double impl_total_times[4] = {0.0, 0.0, 0.0, 0.0};
#endif

    for (int cfg = 0; cfg < num_configs; cfg++) {
        TestConfig test = configs[cfg];
        int hidden_size = test.head_dim * test.num_q_heads;
        int input_size = test.batch_size * test.seq_len * hidden_size;
        int scores_size = test.batch_size * test.num_q_heads * test.seq_len * test.seq_len;
        int head_buf_size = (2 * test.seq_len * test.head_dim) +
                           (test.num_q_heads * test.seq_len * test.head_dim) +
                           (test.num_q_heads * test.seq_len * test.head_dim);

        printf("Configuration %d: batch=%d, seq_len=%d, Q_heads=%d, head_dim=%d (hidden=%d)\n",
               cfg + 1, test.batch_size, test.seq_len, test.num_q_heads, test.head_dim, hidden_size);
        printf("======================================================================\n");

        float *input = (float *)malloc(input_size * sizeof(float));
        float *output = (float *)malloc(input_size * sizeof(float));
        float *scores_buf = (float *)malloc(scores_size * sizeof(float));
        float *head_buf = (float *)malloc(head_buf_size * sizeof(float));

        if (!input || !output || !scores_buf || !head_buf) {
            printf("Error: Memory allocation failed!\n");
            free(input);
            free(output);
            free(scores_buf);
            free(head_buf);
            continue;
        }

        srand(42);
        for (int i = 0; i < input_size; i++) {
            input[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        }

#ifdef __riscv_v
        for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
            MQAImpl impl = implementations[impl_idx];

            memset(output, 0, input_size * sizeof(float));
            memset(scores_buf, 0, scores_size * sizeof(float));
            memset(head_buf, 0, head_buf_size * sizeof(float));

            impl.func(output, input,
                      test.batch_size, test.seq_len, hidden_size,
                      test.num_q_heads,
                      scores_buf, head_buf);

            double time_start = get_time_ms();
            for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
                impl.func(output, input,
                          test.batch_size, test.seq_len, hidden_size,
                          test.num_q_heads,
                          scores_buf, head_buf);
            }
            double time_end = get_time_ms();

            double avg_time = (time_end - time_start) / NUM_ITERATIONS;
            impl_total_times[impl_idx] += avg_time;
        }
#endif

        free(input);
        free(output);
        free(scores_buf);
        free(head_buf);
    }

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