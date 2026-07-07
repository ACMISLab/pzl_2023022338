// ============================================================================
// RVV dequantize implementation + benchmark main (timing only)
// ============================================================================
#include <stdint.h>
#include <stdlib.h>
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
 * INT8 Dequantization for LMUL=1
 * ============================================================================ */
void dequantize_rvv_fp32_m1(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;

    for (int group = 0; group < num_groups; group++) {
        int8_t* q_ptr = qx->q + group * GS;
        float* out_ptr = x + group * GS;
        float scale = qx->s[group];

        size_t vl = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t v_scale = __riscv_vfmv_v_f_f32m1(scale, vl);

        int i = 0;
        for (; i + (int)vl <= GS; i += (int)vl) {
            vint8mf4_t v_int8 = __riscv_vle8_v_i8mf4(q_ptr + i, vl);
            vint16mf2_t v_int16 = __riscv_vsext_vf2_i16mf2(v_int8, vl);
            vint32m1_t v_int32 = __riscv_vsext_vf2_i32m1(v_int16, vl);
            vfloat32m1_t v_float = __riscv_vfcvt_f_x_v_f32m1(v_int32, vl);
            vfloat32m1_t v_result = __riscv_vfmul_vv_f32m1(v_float, v_scale, vl);
            __riscv_vse32_v_f32m1(out_ptr + i, v_result, vl);
        }

        for (; i < GS; i++) {
            out_ptr[i] = (float)q_ptr[i] * scale;
        }
    }
}

/* ============================================================================
 * INT8 Dequantization for LMUL=2
 * ============================================================================ */
void dequantize_rvv_fp32_m2(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;

    for (int group = 0; group < num_groups; group++) {
        int8_t* q_ptr = qx->q + group * GS;
        float* out_ptr = x + group * GS;
        float scale = qx->s[group];

        size_t vl = __riscv_vsetvlmax_e32m2();
        vfloat32m2_t v_scale = __riscv_vfmv_v_f_f32m2(scale, vl);

        int i = 0;
        for (; i + (int)vl <= GS; i += (int)vl) {
            vint8mf2_t v_int8 = __riscv_vle8_v_i8mf2(q_ptr + i, vl);
            vint16m1_t v_int16 = __riscv_vsext_vf2_i16m1(v_int8, vl);
            vint32m2_t v_int32 = __riscv_vsext_vf2_i32m2(v_int16, vl);
            vfloat32m2_t v_float = __riscv_vfcvt_f_x_v_f32m2(v_int32, vl);
            vfloat32m2_t v_result = __riscv_vfmul_vv_f32m2(v_float, v_scale, vl);
            __riscv_vse32_v_f32m2(out_ptr + i, v_result, vl);
        }

        for (; i < GS; i++) {
            out_ptr[i] = (float)q_ptr[i] * scale;
        }
    }
}

/* ============================================================================
 * INT8 Dequantization for LMUL=4
 * ============================================================================ */
void dequantize_rvv_fp32_m4(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;

    for (int group = 0; group < num_groups; group++) {
        int8_t* q_ptr = qx->q + group * GS;
        float* out_ptr = x + group * GS;
        float scale = qx->s[group];

        size_t vl = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t v_scale = __riscv_vfmv_v_f_f32m4(scale, vl);

        int i = 0;
        for (; i + (int)vl <= GS; i += (int)vl) {
            vint8m1_t v_int8 = __riscv_vle8_v_i8m1(q_ptr + i, vl);
            vint16m2_t v_int16 = __riscv_vsext_vf2_i16m2(v_int8, vl);
            vint32m4_t v_int32 = __riscv_vsext_vf2_i32m4(v_int16, vl);
            vfloat32m4_t v_float = __riscv_vfcvt_f_x_v_f32m4(v_int32, vl);
            vfloat32m4_t v_result = __riscv_vfmul_vv_f32m4(v_float, v_scale, vl);
            __riscv_vse32_v_f32m4(out_ptr + i, v_result, vl);
        }

        for (; i < GS; i++) {
            out_ptr[i] = (float)q_ptr[i] * scale;
        }
    }
}

/* ============================================================================
 * INT8 Dequantization for LMUL=8
 * ============================================================================ */
void dequantize_rvv_fp32_m8(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;

    for (int group = 0; group < num_groups; group++) {
        int8_t* q_ptr = qx->q + group * GS;
        float* out_ptr = x + group * GS;
        float scale = qx->s[group];

        size_t vl = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t v_scale = __riscv_vfmv_v_f_f32m8(scale, vl);

        int i = 0;
        for (; i + (int)vl <= GS; i += (int)vl) {
            vint8m2_t v_int8 = __riscv_vle8_v_i8m2(q_ptr + i, vl);
            vint16m4_t v_int16 = __riscv_vsext_vf2_i16m4(v_int8, vl);
            vint32m8_t v_int32 = __riscv_vsext_vf2_i32m8(v_int16, vl);
            vfloat32m8_t v_float = __riscv_vfcvt_f_x_v_f32m8(v_int32, vl);
            vfloat32m8_t v_result = __riscv_vfmul_vv_f32m8(v_float, v_scale, vl);
            __riscv_vse32_v_f32m8(out_ptr + i, v_result, vl);
        }

        for (; i < GS; i++) {
            out_ptr[i] = (float)q_ptr[i] * scale;
        }
    }
}

/* Legacy wrapper for backward compatibility */
void dequantize_rvv_fp32(QuantizedTensor *qx, float* x, int n) {
    dequantize_rvv_fp32_m1(qx, x, n);
}



static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_q_and_scale(QuantizedTensor *qx, int n) {
    int num_groups = n / GS;
    for (int i = 0; i < n; i++) {
        qx->q[i] = (int8_t)((rand() % 255) - 127);
    }
    for (int g = 0; g < num_groups; g++) {
        qx->s[g] = ((float)rand() / (float)RAND_MAX) * 2.0f + 0.01f;
    }
}


int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    const int test_sizes[] = {4096, 8192, 16384, 32768, 65536};
    const int num_sizes = (int)(sizeof(test_sizes) / sizeof(test_sizes[0]));
    const int iterations = 100;

    srand((unsigned)time(NULL));

    printf("========== INT8 Dequantization RVV Implementation Test ==========\n\n");

    typedef struct {
        const char *name;
        void (*func)(QuantizedTensor *qx, float* x, int n);
    } DequantizeImpl;

    DequantizeImpl implementations[] = {
        {"LMUL=1", dequantize_rvv_fp32_m1},
        {"LMUL=2", dequantize_rvv_fp32_m2},
        {"LMUL=4", dequantize_rvv_fp32_m4},
        {"LMUL=8", dequantize_rvv_fp32_m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        DequantizeImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int size_idx = 0; size_idx < num_sizes; size_idx++) {
            int n = test_sizes[size_idx];
            int num_groups = n / GS;

            float* output = (float*)malloc((size_t)n * sizeof(float));
            QuantizedTensor qx;
            qx.q = (int8_t*)malloc((size_t)n * sizeof(int8_t));
            qx.s = (float*)malloc((size_t)num_groups * sizeof(float));
            if (!output || !qx.q || !qx.s) {
                fprintf(stderr, "malloc failed\n");
                free(output);
                free(qx.q);
                free(qx.s);
                return 1;
            }

            // Prepare inputs (not timed)
            fill_random_q_and_scale(&qx, n);

            // Benchmark (timed)
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < iterations; iter++) {
                impl.func(&qx, output, n);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            total_ms += elapsed;
            total_calls += iterations;

            double avg_per_call = elapsed / iterations;
            printf("  Size %d:     %.6f ms/call\n", n, avg_per_call);

            free(output);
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

