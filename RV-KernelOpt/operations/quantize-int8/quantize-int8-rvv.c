// ============================================================================
// RVV quantize implementation + benchmark main (timing only)
// ============================================================================
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

typedef struct {
    int8_t* q;   // quantized values
    float* s;    // scaling factors (per group)
} QuantizedTensor;

// Group Size for quantization
int GS = 64;

#include <riscv_vector.h>

/* ============================================================================
 * INT8 Quantization for LMUL=1
 * ============================================================================ */
void quantize_rvv_fp32_m1(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {
        float* group_ptr = x + group * GS;
        int8_t* q_ptr = qx->q + group * GS;

        // Step 1: find max absolute value in group (vectorized).
        float wmax = 0.0f;
        size_t vlmax = __riscv_vsetvlmax_e32m1();

        vfloat32m1_t v_wmax = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m1_t v_data = __riscv_vle32_v_f32m1(group_ptr + i, vlmax);
            vfloat32m1_t v_abs = __riscv_vfabs_v_f32m1(v_data, vlmax);
            vbool32_t mask = __riscv_vmfgt_vv_f32m1_b32(v_abs, v_wmax, vlmax);
            v_wmax = __riscv_vmerge_vvm_f32m1(v_wmax, v_abs, mask, vlmax);
        }

        for (size_t j = 0; j < vlmax; j++) {
            float elem = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vslidedown_vx_f32m1(v_wmax, j, vlmax));
            if (elem > wmax) wmax = elem;
        }

        for (; i < GS; i++) {
            float val = fabs(group_ptr[i]);
            if (val > wmax) wmax = val;
        }

        // Step 2: compute scale.
        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        // Step 3: quantize (vectorized).
        float inv_scale = 1.0f / scale;
        vfloat32m1_t v_inv_scale = __riscv_vfmv_v_f_f32m1(inv_scale, vlmax);
        vfloat32m1_t v_round_bias = __riscv_vfmv_v_f_f32m1(0.5f, vlmax);

        i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m1_t v_data = __riscv_vle32_v_f32m1(group_ptr + i, vlmax);
            vfloat32m1_t v_quant = __riscv_vfmul_vv_f32m1(v_data, v_inv_scale, vlmax);

            vbool32_t mask_pos = __riscv_vmfge_vf_f32m1_b32(v_quant, 0.0f, vlmax);
            vfloat32m1_t v_neg_bias = __riscv_vfmv_v_f_f32m1(-0.5f, vlmax);
            vfloat32m1_t v_bias = __riscv_vmerge_vvm_f32m1(v_neg_bias, v_round_bias, mask_pos, vlmax);
            vfloat32m1_t v_rounded = __riscv_vfadd_vv_f32m1(v_quant, v_bias, vlmax);

            vint32m1_t v_int32 = __riscv_vfcvt_rtz_x_f_v_i32m1(v_rounded, vlmax);

            vint32m1_t v_min = __riscv_vmv_v_x_i32m1(-128, vlmax);
            vint32m1_t v_max = __riscv_vmv_v_x_i32m1(127, vlmax);

            vbool32_t mask_max = __riscv_vmsgt_vv_i32m1_b32(v_int32, v_max, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m1(v_int32, 127, mask_max, vlmax);

            vbool32_t mask_min = __riscv_vmslt_vv_i32m1_b32(v_int32, v_min, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m1(v_int32, -128, mask_min, vlmax);

            vint16mf2_t v_int16 = __riscv_vncvt_x_x_w_i16mf2(v_int32, vlmax);
            vint8mf4_t v_int8 = __riscv_vncvt_x_x_w_i8mf4(v_int16, vlmax);
            __riscv_vse8_v_i8mf4(q_ptr + i, v_int8, vlmax);
        }

        for (; i < GS; i++) {
            float quant_value = group_ptr[i] / scale;
            int8_t quantized = (int8_t) roundf(quant_value);
            if (quantized > 127) quantized = 127;
            if (quantized < -128) quantized = -128;
            q_ptr[i] = quantized;
        }
    }
}

/* ============================================================================
 * INT8 Quantization for LMUL=2
 * ============================================================================ */
void quantize_rvv_fp32_m2(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {
        float* group_ptr = x + group * GS;
        int8_t* q_ptr = qx->q + group * GS;

        float wmax = 0.0f;
        size_t vlmax = __riscv_vsetvlmax_e32m2();

        vfloat32m2_t v_wmax = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m2_t v_data = __riscv_vle32_v_f32m2(group_ptr + i, vlmax);
            vfloat32m2_t v_abs = __riscv_vfabs_v_f32m2(v_data, vlmax);
            vbool16_t mask = __riscv_vmfgt_vv_f32m2_b16(v_abs, v_wmax, vlmax);
            v_wmax = __riscv_vmerge_vvm_f32m2(v_wmax, v_abs, mask, vlmax);
        }

        for (size_t j = 0; j < vlmax; j++) {
            float elem = __riscv_vfmv_f_s_f32m2_f32(
                __riscv_vslidedown_vx_f32m2(v_wmax, j, vlmax));
            if (elem > wmax) wmax = elem;
        }

        for (; i < GS; i++) {
            float val = fabs(group_ptr[i]);
            if (val > wmax) wmax = val;
        }

        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        float inv_scale = 1.0f / scale;
        vfloat32m2_t v_inv_scale = __riscv_vfmv_v_f_f32m2(inv_scale, vlmax);
        vfloat32m2_t v_round_bias = __riscv_vfmv_v_f_f32m2(0.5f, vlmax);

        i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m2_t v_data = __riscv_vle32_v_f32m2(group_ptr + i, vlmax);
            vfloat32m2_t v_quant = __riscv_vfmul_vv_f32m2(v_data, v_inv_scale, vlmax);

            vbool16_t mask_pos = __riscv_vmfge_vf_f32m2_b16(v_quant, 0.0f, vlmax);
            vfloat32m2_t v_neg_bias = __riscv_vfmv_v_f_f32m2(-0.5f, vlmax);
            vfloat32m2_t v_bias = __riscv_vmerge_vvm_f32m2(v_neg_bias, v_round_bias, mask_pos, vlmax);
            vfloat32m2_t v_rounded = __riscv_vfadd_vv_f32m2(v_quant, v_bias, vlmax);

            vint32m2_t v_int32 = __riscv_vfcvt_rtz_x_f_v_i32m2(v_rounded, vlmax);

            vint32m2_t v_min = __riscv_vmv_v_x_i32m2(-128, vlmax);
            vint32m2_t v_max = __riscv_vmv_v_x_i32m2(127, vlmax);

            vbool16_t mask_max = __riscv_vmsgt_vv_i32m2_b16(v_int32, v_max, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m2(v_int32, 127, mask_max, vlmax);

            vbool16_t mask_min = __riscv_vmslt_vv_i32m2_b16(v_int32, v_min, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m2(v_int32, -128, mask_min, vlmax);

            vint16m1_t v_int16 = __riscv_vncvt_x_x_w_i16m1(v_int32, vlmax);
            vint8mf2_t v_int8 = __riscv_vncvt_x_x_w_i8mf2(v_int16, vlmax);
            __riscv_vse8_v_i8mf2(q_ptr + i, v_int8, vlmax);
        }

        for (; i < GS; i++) {
            float quant_value = group_ptr[i] / scale;
            int8_t quantized = (int8_t) roundf(quant_value);
            if (quantized > 127) quantized = 127;
            if (quantized < -128) quantized = -128;
            q_ptr[i] = quantized;
        }
    }
}

/* ============================================================================
 * INT8 Quantization for LMUL=4
 * ============================================================================ */
void quantize_rvv_fp32_m4(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {
        float* group_ptr = x + group * GS;
        int8_t* q_ptr = qx->q + group * GS;

        float wmax = 0.0f;
        size_t vlmax = __riscv_vsetvlmax_e32m4();

        vfloat32m4_t v_wmax = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m4_t v_data = __riscv_vle32_v_f32m4(group_ptr + i, vlmax);
            vfloat32m4_t v_abs = __riscv_vfabs_v_f32m4(v_data, vlmax);
            vbool8_t mask = __riscv_vmfgt_vv_f32m4_b8(v_abs, v_wmax, vlmax);
            v_wmax = __riscv_vmerge_vvm_f32m4(v_wmax, v_abs, mask, vlmax);
        }

        for (size_t j = 0; j < vlmax; j++) {
            float elem = __riscv_vfmv_f_s_f32m4_f32(
                __riscv_vslidedown_vx_f32m4(v_wmax, j, vlmax));
            if (elem > wmax) wmax = elem;
        }

        for (; i < GS; i++) {
            float val = fabs(group_ptr[i]);
            if (val > wmax) wmax = val;
        }

        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        float inv_scale = 1.0f / scale;
        vfloat32m4_t v_inv_scale = __riscv_vfmv_v_f_f32m4(inv_scale, vlmax);
        vfloat32m4_t v_round_bias = __riscv_vfmv_v_f_f32m4(0.5f, vlmax);

        i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m4_t v_data = __riscv_vle32_v_f32m4(group_ptr + i, vlmax);
            vfloat32m4_t v_quant = __riscv_vfmul_vv_f32m4(v_data, v_inv_scale, vlmax);

            vbool8_t mask_pos = __riscv_vmfge_vf_f32m4_b8(v_quant, 0.0f, vlmax);
            vfloat32m4_t v_neg_bias = __riscv_vfmv_v_f_f32m4(-0.5f, vlmax);
            vfloat32m4_t v_bias = __riscv_vmerge_vvm_f32m4(v_neg_bias, v_round_bias, mask_pos, vlmax);
            vfloat32m4_t v_rounded = __riscv_vfadd_vv_f32m4(v_quant, v_bias, vlmax);

            vint32m4_t v_int32 = __riscv_vfcvt_rtz_x_f_v_i32m4(v_rounded, vlmax);

            vint32m4_t v_min = __riscv_vmv_v_x_i32m4(-128, vlmax);
            vint32m4_t v_max = __riscv_vmv_v_x_i32m4(127, vlmax);

            vbool8_t mask_max = __riscv_vmsgt_vv_i32m4_b8(v_int32, v_max, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m4(v_int32, 127, mask_max, vlmax);

            vbool8_t mask_min = __riscv_vmslt_vv_i32m4_b8(v_int32, v_min, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m4(v_int32, -128, mask_min, vlmax);

            vint16m2_t v_int16 = __riscv_vncvt_x_x_w_i16m2(v_int32, vlmax);
            vint8m1_t v_int8 = __riscv_vncvt_x_x_w_i8m1(v_int16, vlmax);
            __riscv_vse8_v_i8m1(q_ptr + i, v_int8, vlmax);
        }

        for (; i < GS; i++) {
            float quant_value = group_ptr[i] / scale;
            int8_t quantized = (int8_t) roundf(quant_value);
            if (quantized > 127) quantized = 127;
            if (quantized < -128) quantized = -128;
            q_ptr[i] = quantized;
        }
    }
}

/* ============================================================================
 * INT8 Quantization for LMUL=8
 * ============================================================================ */
void quantize_rvv_fp32_m8(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {
        float* group_ptr = x + group * GS;
        int8_t* q_ptr = qx->q + group * GS;

        float wmax = 0.0f;
        size_t vlmax = __riscv_vsetvlmax_e32m8();

        vfloat32m8_t v_wmax = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m8_t v_data = __riscv_vle32_v_f32m8(group_ptr + i, vlmax);
            vfloat32m8_t v_abs = __riscv_vfabs_v_f32m8(v_data, vlmax);
            vbool4_t mask = __riscv_vmfgt_vv_f32m8_b4(v_abs, v_wmax, vlmax);
            v_wmax = __riscv_vmerge_vvm_f32m8(v_wmax, v_abs, mask, vlmax);
        }

        for (size_t j = 0; j < vlmax; j++) {
            float elem = __riscv_vfmv_f_s_f32m8_f32(
                __riscv_vslidedown_vx_f32m8(v_wmax, j, vlmax));
            if (elem > wmax) wmax = elem;
        }

        for (; i < GS; i++) {
            float val = fabs(group_ptr[i]);
            if (val > wmax) wmax = val;
        }

        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        float inv_scale = 1.0f / scale;
        vfloat32m8_t v_inv_scale = __riscv_vfmv_v_f_f32m8(inv_scale, vlmax);
        vfloat32m8_t v_round_bias = __riscv_vfmv_v_f_f32m8(0.5f, vlmax);

        i = 0;
        for (; i + (int)vlmax <= GS; i += (int)vlmax) {
            vfloat32m8_t v_data = __riscv_vle32_v_f32m8(group_ptr + i, vlmax);
            vfloat32m8_t v_quant = __riscv_vfmul_vv_f32m8(v_data, v_inv_scale, vlmax);

            vbool4_t mask_pos = __riscv_vmfge_vf_f32m8_b4(v_quant, 0.0f, vlmax);
            vfloat32m8_t v_neg_bias = __riscv_vfmv_v_f_f32m8(-0.5f, vlmax);
            vfloat32m8_t v_bias = __riscv_vmerge_vvm_f32m8(v_neg_bias, v_round_bias, mask_pos, vlmax);
            vfloat32m8_t v_rounded = __riscv_vfadd_vv_f32m8(v_quant, v_bias, vlmax);

            vint32m8_t v_int32 = __riscv_vfcvt_rtz_x_f_v_i32m8(v_rounded, vlmax);

            vint32m8_t v_min = __riscv_vmv_v_x_i32m8(-128, vlmax);
            vint32m8_t v_max = __riscv_vmv_v_x_i32m8(127, vlmax);

            vbool4_t mask_max = __riscv_vmsgt_vv_i32m8_b4(v_int32, v_max, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m8(v_int32, 127, mask_max, vlmax);

            vbool4_t mask_min = __riscv_vmslt_vv_i32m8_b4(v_int32, v_min, vlmax);
            v_int32 = __riscv_vmerge_vxm_i32m8(v_int32, -128, mask_min, vlmax);

            vint16m4_t v_int16 = __riscv_vncvt_x_x_w_i16m4(v_int32, vlmax);
            vint8m2_t v_int8 = __riscv_vncvt_x_x_w_i8m2(v_int16, vlmax);
            __riscv_vse8_v_i8m2(q_ptr + i, v_int8, vlmax);
        }

        for (; i < GS; i++) {
            float quant_value = group_ptr[i] / scale;
            int8_t quantized = (int8_t) roundf(quant_value);
            if (quantized > 127) quantized = 127;
            if (quantized < -128) quantized = -128;
            q_ptr[i] = quantized;
        }
    }
}

/* Legacy wrapper for backward compatibility */
void quantize_rvv_fp32(QuantizedTensor *qx, float* x, int n) {
    quantize_rvv_fp32_m1(qx, x, n);
}



static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_f32(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = ((float)rand() / (float)RAND_MAX) * 200.0f - 100.0f;
    }
}


int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    const int test_sizes[] = {4096, 8192, 16384, 32768, 65536};
    const int num_sizes = (int)(sizeof(test_sizes) / sizeof(test_sizes[0]));
    const int iterations = 100;

    srand((unsigned)time(NULL));

    printf("========== INT8 Quantization RVV Implementation Test ==========\n\n");

    typedef struct {
        const char *name;
        void (*func)(QuantizedTensor *qx, float* x, int n);
    } QuantizeImpl;

    QuantizeImpl implementations[] = {
        {"LMUL=1", quantize_rvv_fp32_m1},
        {"LMUL=2", quantize_rvv_fp32_m2},
        {"LMUL=4", quantize_rvv_fp32_m4},
        {"LMUL=8", quantize_rvv_fp32_m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        QuantizeImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int size_idx = 0; size_idx < num_sizes; size_idx++) {
            int n = test_sizes[size_idx];
            int num_groups = n / GS;

            float* input = (float*)malloc((size_t)n * sizeof(float));
            QuantizedTensor qx;
            qx.q = (int8_t*)malloc((size_t)n * sizeof(int8_t));
            qx.s = (float*)malloc((size_t)num_groups * sizeof(float));
            if (!input || !qx.q || !qx.s) {
                fprintf(stderr, "malloc failed\n");
                free(input);
                free(qx.q);
                free(qx.s);
                return 1;
            }

            // Prepare inputs (not timed)
            fill_random_f32(input, n);

            // Benchmark (timed)
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < iterations; iter++) {
                impl.func(&qx, input, n);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            total_ms += elapsed;
            total_calls += iterations;

            double avg_per_call = elapsed / iterations;
            printf("  Size %d:     %.6f ms/call\n", n, avg_per_call);

            free(input);
            free(qx.q);
            free(qx.s);
        }

        const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
        printf("  Average:    %.6f ms/call (total %.2f ms, %lld calls)\n\n", avg_ms, total_ms, total_calls);
    }

    printf("========== Test Summary ==========\n");
    printf("✓ Tested all 4 LMUL variants (1, 2, 4, 8)\n");
    printf("✓ Tested %d different input sizes\n", num_sizes);
    printf("✓ %d iterations per size\n\n", iterations);

    return 0;
}

