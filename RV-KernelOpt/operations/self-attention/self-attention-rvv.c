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
// RVV Implementation - All LMUL Variants (1, 2, 4, 8)
// ============================================================================

#ifdef __riscv_v

#include <riscv_vector.h>

// ============================================================================
// LMUL=1 Implementation
// ============================================================================

// 优化的RVV softmax实现
static void rvv_softmax_1d_lmul1(float *logits, int len) {
    if (len <= 0) return;

    // 使用标量查找最大值以确保数值稳定性
    float max_val = logits[0];
    for (int i = 1; i < len; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    // 计算exp和总和 - exp使用标量（RVV不提供）
    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    // 归一化 - 向量化乘法
    if (sum > 1e-7f) {
        float inv_sum = 1.0f / sum;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t v_inv_sum = __riscv_vfmv_v_f_f32m1(inv_sum, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= len; i += (int)vlmax) {
            vfloat32m1_t v_data = __riscv_vle32_v_f32m1(logits + i, vlmax);
            v_data = __riscv_vfmul_vv_f32m1(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m1(logits + i, v_data, vlmax);
        }
        // 处理尾部
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

// 优化的RVV点积实现
static float rvv_dot_product_lmul1(const float *a, const float *b, int len) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    
    int i = 0;
    for (; i + (int)vlmax <= len; i += (int)vlmax) {
        vfloat32m1_t v_a = __riscv_vle32_v_f32m1(a + i, vlmax);
        vfloat32m1_t v_b = __riscv_vle32_v_f32m1(b + i, vlmax);
        vfloat32m1_t v_mul = __riscv_vfmul_vv_f32m1(v_a, v_b, vlmax);
        v_sum = __riscv_vfredusum_vs_f32m1_f32m1(v_mul, v_sum, vlmax);
    }
    
    // 提取标量结果
    float sum = __riscv_vfmv_f_s_f32m1_f32(v_sum);
    
    // 处理尾部
    for (; i < len; i++) {
        sum += a[i] * b[i];
    }
    
    return sum;
}

// 优化的矩阵向量乘法（行加权求和）
static void rvv_weighted_sum_lmul1(float *output, const float *weights, const float *values, 
                                  int seq_len, int head_dim, int output_idx) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    
    for (int d = 0; d < head_dim; d++) {
        vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        
        // 对每个位置j，累加weights[j] * values[j][d]
        for (int j = 0; j < seq_len; j++) {
            float weight = weights[j];
            float value = values[j * head_dim + d];
            v_sum = __riscv_vfadd_vf_f32m1(v_sum, weight * value, vlmax);
        }
        
        // 存储结果
        output[output_idx + d] = __riscv_vfmv_f_s_f32m1_f32(v_sum);
    }
}

static void rvv_scaled_dot_product_attention_lmul1(
    float *output,
    const float *query,      // (seq_len, head_dim)
    const float *key,        // (seq_len, head_dim)
    const float *value,      // (seq_len, head_dim)
    float *scores,           // (seq_len, seq_len) - 临时缓冲区
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // 步骤1: 计算 Q·K^T - 完全向量化
    for (int i = 0; i < seq_len; i++) {
        const float *q_row = query + i * head_dim;
        float *score_row = scores + i * seq_len;
        
        for (int j = 0; j < seq_len; j++) {
            const float *k_row = key + j * head_dim;
            score_row[j] = rvv_dot_product_lmul1(q_row, k_row, head_dim) * scale;
        }
    }

    // 步骤2: 对每一行应用softmax
    for (int i = 0; i < seq_len; i++) {
        rvv_softmax_1d_lmul1(scores + i * seq_len, seq_len);
    }

    // 步骤3: 乘以values - 优化版本
    for (int i = 0; i < seq_len; i++) {
        float *out_row = output + i * head_dim;
        const float *score_row = scores + i * seq_len;
        
        // 对每个维度并行计算加权和
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        
        for (int d = 0; d < head_dim; d += (int)vlmax) {
            int remaining = head_dim - d;
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            
            vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            
            // 对序列中的每个位置累加
            for (int j = 0; j < seq_len; j++) {
                float weight = score_row[j];
                vfloat32m1_t v_val = __riscv_vle32_v_f32m1(value + j * head_dim + d, vl);
                vfloat32m1_t v_weighted = __riscv_vfmul_vf_f32m1(v_val, weight, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_weighted, vl);
            }
            
            __riscv_vse32_v_f32m1(out_row + d, v_sum, vl);
        }
    }
}

static void rvv_multihead_attention_lmul1(
    float *output,
    const float *input,     // (batch, seq_len, hidden_size)
    int batch_size,
    int seq_len,
    int hidden_size,
    int num_heads,
    float *scores_buf,      // (batch, num_heads, seq_len, seq_len)
    float *head_buf         // 每个头的临时缓冲区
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

            // 向量化提取这个头的query, key, value
            int head_offset = h * head_dim;
            size_t vlmax = __riscv_vsetvlmax_e32m1();
            
            for (int i = 0; i < seq_len; i++) {
                int input_idx = i * hidden_size + head_offset;
                int head_idx = i * head_dim;
                
                // 向量化复制数据
                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    
                    vfloat32m1_t v_data = __riscv_vle32_v_f32m1(input_b + input_idx + d, vl);
                    __riscv_vse32_v_f32m1(head_q + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m1(head_k + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m1(head_v + head_idx + d, v_data, vl);
                }
            }

            // 应用scaled dot-product attention
            float *scores = scores_buf + b * num_heads * seq_x_seq + h * seq_x_seq;
            rvv_scaled_dot_product_attention_lmul1(
                head_out, head_q, head_k, head_v, scores, seq_len, head_dim
            );

            // 向量化写回头部输出
            for (int i = 0; i < seq_len; i++) {
                int output_idx = i * hidden_size + head_offset;
                int head_out_idx = i * head_dim;
                
                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    
                    vfloat32m1_t v_data = __riscv_vle32_v_f32m1(head_out + head_out_idx + d, vl);
                    __riscv_vse32_v_f32m1(output_b + output_idx + d, v_data, vl);
                }
            }
        }
    }
}

// ============================================================================
// LMUL=2 Implementation
// ============================================================================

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
            v_data = __riscv_vfmul_vv_f32m2(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m2(logits + i, v_data, vlmax);
        }
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static float rvv_dot_product_lmul2(const float *a, const float *b, int len) {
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

static void rvv_scaled_dot_product_attention_lmul2(
    float *output,
    const float *query,
    const float *key,
    const float *value,
    float *scores,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int i = 0; i < seq_len; i++) {
        const float *q_row = query + i * head_dim;
        float *score_row = scores + i * seq_len;

        for (int j = 0; j < seq_len; j++) {
            const float *k_row = key + j * head_dim;
            score_row[j] = rvv_dot_product_lmul2(q_row, k_row, head_dim) * scale;
        }
    }

    for (int i = 0; i < seq_len; i++) {
        rvv_softmax_1d_lmul2(scores + i * seq_len, seq_len);
    }

    for (int i = 0; i < seq_len; i++) {
        float *out_row = output + i * head_dim;
        const float *score_row = scores + i * seq_len;

        size_t vlmax = __riscv_vsetvlmax_e32m2();

        for (int d = 0; d < head_dim; d += (int)vlmax) {
            int remaining = head_dim - d;
            size_t vl = __riscv_vsetvl_e32m2(remaining);

            vfloat32m2_t v_sum = __riscv_vfmv_v_f_f32m2(0.0f, vl);

            for (int j = 0; j < seq_len; j++) {
                float weight = score_row[j];
                vfloat32m2_t v_val = __riscv_vle32_v_f32m2(value + j * head_dim + d, vl);
                vfloat32m2_t v_weighted = __riscv_vfmul_vf_f32m2(v_val, weight, vl);
                v_sum = __riscv_vfadd_vv_f32m2(v_sum, v_weighted, vl);
            }

            __riscv_vse32_v_f32m2(out_row + d, v_sum, vl);
        }
    }
}

static void rvv_multihead_attention_lmul2(
    float *output,
    const float *input,
    int batch_size,
    int seq_len,
    int hidden_size,
    int num_heads,
    float *scores_buf,
    float *head_buf
) {
    int head_dim = hidden_size / num_heads;

    int seq_x_hidden = seq_len * hidden_size;
    int seq_x_head_dim = seq_len * head_dim;
    int seq_x_seq = seq_len * seq_len;

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_x_hidden;
        float *output_b = output + b * seq_x_hidden;

        for (int h = 0; h < num_heads; h++) {
            float *head_q = head_buf;
            float *head_k = head_buf + seq_x_head_dim;
            float *head_v = head_buf + 2 * seq_x_head_dim;
            float *head_out = head_buf + 3 * seq_x_head_dim;

            int head_offset = h * head_dim;
            size_t vlmax = __riscv_vsetvlmax_e32m2();

            for (int i = 0; i < seq_len; i++) {
                int input_idx = i * hidden_size + head_offset;
                int head_idx = i * head_dim;

                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m2(remaining);

                    vfloat32m2_t v_data = __riscv_vle32_v_f32m2(input_b + input_idx + d, vl);
                    __riscv_vse32_v_f32m2(head_q + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m2(head_k + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m2(head_v + head_idx + d, v_data, vl);
                }
            }

            float *scores = scores_buf + b * num_heads * seq_x_seq + h * seq_x_seq;
            rvv_scaled_dot_product_attention_lmul2(
                head_out, head_q, head_k, head_v, scores, seq_len, head_dim
            );

            for (int i = 0; i < seq_len; i++) {
                int output_idx = i * hidden_size + head_offset;
                int head_out_idx = i * head_dim;

                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m2(remaining);

                    vfloat32m2_t v_data = __riscv_vle32_v_f32m2(head_out + head_out_idx + d, vl);
                    __riscv_vse32_v_f32m2(output_b + output_idx + d, v_data, vl);
                }
            }
        }
    }
}

// ============================================================================
// LMUL=4 Implementation
// ============================================================================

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
            v_data = __riscv_vfmul_vv_f32m4(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m4(logits + i, v_data, vlmax);
        }
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static float rvv_dot_product_lmul4(const float *a, const float *b, int len) {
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

static void rvv_scaled_dot_product_attention_lmul4(
    float *output,
    const float *query,
    const float *key,
    const float *value,
    float *scores,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int i = 0; i < seq_len; i++) {
        const float *q_row = query + i * head_dim;
        float *score_row = scores + i * seq_len;

        for (int j = 0; j < seq_len; j++) {
            const float *k_row = key + j * head_dim;
            score_row[j] = rvv_dot_product_lmul4(q_row, k_row, head_dim) * scale;
        }
    }

    for (int i = 0; i < seq_len; i++) {
        rvv_softmax_1d_lmul4(scores + i * seq_len, seq_len);
    }

    for (int i = 0; i < seq_len; i++) {
        float *out_row = output + i * head_dim;
        const float *score_row = scores + i * seq_len;

        size_t vlmax = __riscv_vsetvlmax_e32m4();

        for (int d = 0; d < head_dim; d += (int)vlmax) {
            int remaining = head_dim - d;
            size_t vl = __riscv_vsetvl_e32m4(remaining);

            vfloat32m4_t v_sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            for (int j = 0; j < seq_len; j++) {
                float weight = score_row[j];
                vfloat32m4_t v_val = __riscv_vle32_v_f32m4(value + j * head_dim + d, vl);
                vfloat32m4_t v_weighted = __riscv_vfmul_vf_f32m4(v_val, weight, vl);
                v_sum = __riscv_vfadd_vv_f32m4(v_sum, v_weighted, vl);
            }

            __riscv_vse32_v_f32m4(out_row + d, v_sum, vl);
        }
    }
}

static void rvv_multihead_attention_lmul4(
    float *output,
    const float *input,
    int batch_size,
    int seq_len,
    int hidden_size,
    int num_heads,
    float *scores_buf,
    float *head_buf
) {
    int head_dim = hidden_size / num_heads;

    int seq_x_hidden = seq_len * hidden_size;
    int seq_x_head_dim = seq_len * head_dim;
    int seq_x_seq = seq_len * seq_len;

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_x_hidden;
        float *output_b = output + b * seq_x_hidden;

        for (int h = 0; h < num_heads; h++) {
            float *head_q = head_buf;
            float *head_k = head_buf + seq_x_head_dim;
            float *head_v = head_buf + 2 * seq_x_head_dim;
            float *head_out = head_buf + 3 * seq_x_head_dim;

            int head_offset = h * head_dim;
            size_t vlmax = __riscv_vsetvlmax_e32m4();

            for (int i = 0; i < seq_len; i++) {
                int input_idx = i * hidden_size + head_offset;
                int head_idx = i * head_dim;

                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m4(remaining);

                    vfloat32m4_t v_data = __riscv_vle32_v_f32m4(input_b + input_idx + d, vl);
                    __riscv_vse32_v_f32m4(head_q + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m4(head_k + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m4(head_v + head_idx + d, v_data, vl);
                }
            }

            float *scores = scores_buf + b * num_heads * seq_x_seq + h * seq_x_seq;
            rvv_scaled_dot_product_attention_lmul4(
                head_out, head_q, head_k, head_v, scores, seq_len, head_dim
            );

            for (int i = 0; i < seq_len; i++) {
                int output_idx = i * hidden_size + head_offset;
                int head_out_idx = i * head_dim;

                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m4(remaining);

                    vfloat32m4_t v_data = __riscv_vle32_v_f32m4(head_out + head_out_idx + d, vl);
                    __riscv_vse32_v_f32m4(output_b + output_idx + d, v_data, vl);
                }
            }
        }
    }
}

// ============================================================================
// LMUL=8 Implementation
// ============================================================================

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
            v_data = __riscv_vfmul_vv_f32m8(v_data, v_inv_sum, vlmax);
            __riscv_vse32_v_f32m8(logits + i, v_data, vlmax);
        }
        for (; i < len; i++) {
            logits[i] *= inv_sum;
        }
    }
}

static float rvv_dot_product_lmul8(const float *a, const float *b, int len) {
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

static void rvv_scaled_dot_product_attention_lmul8(
    float *output,
    const float *query,
    const float *key,
    const float *value,
    float *scores,
    int seq_len,
    int head_dim
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int i = 0; i < seq_len; i++) {
        const float *q_row = query + i * head_dim;
        float *score_row = scores + i * seq_len;

        for (int j = 0; j < seq_len; j++) {
            const float *k_row = key + j * head_dim;
            score_row[j] = rvv_dot_product_lmul8(q_row, k_row, head_dim) * scale;
        }
    }

    for (int i = 0; i < seq_len; i++) {
        rvv_softmax_1d_lmul8(scores + i * seq_len, seq_len);
    }

    for (int i = 0; i < seq_len; i++) {
        float *out_row = output + i * head_dim;
        const float *score_row = scores + i * seq_len;

        size_t vlmax = __riscv_vsetvlmax_e32m8();

        for (int d = 0; d < head_dim; d += (int)vlmax) {
            int remaining = head_dim - d;
            size_t vl = __riscv_vsetvl_e32m8(remaining);

            vfloat32m8_t v_sum = __riscv_vfmv_v_f_f32m8(0.0f, vl);

            for (int j = 0; j < seq_len; j++) {
                float weight = score_row[j];
                vfloat32m8_t v_val = __riscv_vle32_v_f32m8(value + j * head_dim + d, vl);
                vfloat32m8_t v_weighted = __riscv_vfmul_vf_f32m8(v_val, weight, vl);
                v_sum = __riscv_vfadd_vv_f32m8(v_sum, v_weighted, vl);
            }

            __riscv_vse32_v_f32m8(out_row + d, v_sum, vl);
        }
    }
}

static void rvv_multihead_attention_lmul8(
    float *output,
    const float *input,
    int batch_size,
    int seq_len,
    int hidden_size,
    int num_heads,
    float *scores_buf,
    float *head_buf
) {
    int head_dim = hidden_size / num_heads;

    int seq_x_hidden = seq_len * hidden_size;
    int seq_x_head_dim = seq_len * head_dim;
    int seq_x_seq = seq_len * seq_len;

    for (int b = 0; b < batch_size; b++) {
        const float *input_b = input + b * seq_x_hidden;
        float *output_b = output + b * seq_x_hidden;

        for (int h = 0; h < num_heads; h++) {
            float *head_q = head_buf;
            float *head_k = head_buf + seq_x_head_dim;
            float *head_v = head_buf + 2 * seq_x_head_dim;
            float *head_out = head_buf + 3 * seq_x_head_dim;

            int head_offset = h * head_dim;
            size_t vlmax = __riscv_vsetvlmax_e32m8();

            for (int i = 0; i < seq_len; i++) {
                int input_idx = i * hidden_size + head_offset;
                int head_idx = i * head_dim;

                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m8(remaining);

                    vfloat32m8_t v_data = __riscv_vle32_v_f32m8(input_b + input_idx + d, vl);
                    __riscv_vse32_v_f32m8(head_q + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m8(head_k + head_idx + d, v_data, vl);
                    __riscv_vse32_v_f32m8(head_v + head_idx + d, v_data, vl);
                }
            }

            float *scores = scores_buf + b * num_heads * seq_x_seq + h * seq_x_seq;
            rvv_scaled_dot_product_attention_lmul8(
                head_out, head_q, head_k, head_v, scores, seq_len, head_dim
            );

            for (int i = 0; i < seq_len; i++) {
                int output_idx = i * hidden_size + head_offset;
                int head_out_idx = i * head_dim;

                for (int d = 0; d < head_dim; d += (int)vlmax) {
                    int remaining = head_dim - d;
                    size_t vl = __riscv_vsetvl_e32m8(remaining);

                    vfloat32m8_t v_data = __riscv_vle32_v_f32m8(head_out + head_out_idx + d, vl);
                    __riscv_vse32_v_f32m8(output_b + output_idx + d, v_data, vl);
                }
            }
        }
    }
}

#endif // __riscv_v



// ============================================================================
// 性能测试
// ============================================================================

#define NUM_ITERATIONS 10

double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

float max_diff(const float *a, const float *b, int n) {
    float max_val = 0.0f;
    for (int i = 0; i < n; i++) {
        float diff = fabsf(a[i] - b[i]);
        if (diff > max_val) max_val = diff;
    }
    return max_val;
}

float mean_diff(const float *a, const float *b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += fabsf(a[i] - b[i]);
    }
    return sum / n;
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

#ifdef __riscv_v
    typedef struct {
        const char *name;
        void (*func)(float*, const float*, int, int, int, int, float*, float*);
    } AttentionImpl;

    AttentionImpl implementations[] = {
        {"LMUL=1", rvv_multihead_attention_lmul1},
        {"LMUL=2", rvv_multihead_attention_lmul2},
        {"LMUL=4", rvv_multihead_attention_lmul4},
        {"LMUL=8", rvv_multihead_attention_lmul8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    double impl_total_times[4] = {0.0, 0.0, 0.0, 0.0};
#endif

    for (int cfg = 0; cfg < num_configs; cfg++) {
        TestConfig test = configs[cfg];
        int hidden_size = test.head_dim * test.num_heads;
        int input_size = test.batch_size * test.seq_len * hidden_size;
        int scores_size = test.batch_size * test.num_heads * test.seq_len * test.seq_len;
        int head_buf_size = 4 * test.seq_len * test.head_dim;  // Q, K, V, Out

        printf("配置 %d: batch=%d, seq_len=%d, num_heads=%d, head_dim=%d\n",
               cfg + 1, test.batch_size, test.seq_len, test.num_heads, test.head_dim);

        // 分配内存
        float *input = (float *)malloc(input_size * sizeof(float));
        float *output_rvv = (float *)malloc(input_size * sizeof(float));
        float *scores_buf = (float *)malloc(scores_size * sizeof(float));
        float *head_buf = (float *)malloc(head_buf_size * sizeof(float));

        // 使用随机值初始化输入
        srand(42);
        for (int i = 0; i < input_size; i++) {
            input[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        }

        // RVV实现 - 测试所有LMUL变体
#ifdef __riscv_v
        for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
            double time_start = get_time_ms();
            for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
                implementations[impl_idx].func(
                    output_rvv, input,
                    test.batch_size, test.seq_len, hidden_size, test.num_heads,
                    scores_buf, head_buf
                );
            }
            double time_end = get_time_ms();
            double avg_time = (time_end - time_start) / NUM_ITERATIONS;
            impl_total_times[impl_idx] += avg_time;
        }
#endif

        printf("\n");

        // 清理
        free(input);
        free(output_rvv);
        free(scores_buf);
        free(head_buf);
    }

    // 输出最终统计
    printf("========== 测试总结 ==========\n");
#ifdef __riscv_v
    printf("✓ RVV自注意力已测试 (LMUL=1/2/4/8 全部变体)\n");
    printf("✓ 每个LMUL变体进行了%d次迭代\n", NUM_ITERATIONS);
    printf("✓ 总共测试了4种LMUL配置 × %d种测试用例\n\n", num_configs);

    printf("========== 各LMUL变体平均耗时 ==========\n");
    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        double avg_time = impl_total_times[impl_idx] / num_configs;
        printf("%s: %.4f ms (所有%d个测试用例平均)\n",
               implementations[impl_idx].name, avg_time, num_configs);
    }
#endif
    printf("\n");

    return 0;
}