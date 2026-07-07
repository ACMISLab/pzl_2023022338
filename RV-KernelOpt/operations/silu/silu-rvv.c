// ============================================================================
// RVV SiLU (Swish) implementation + benchmark main (timing only)
//
// output[i] = x[i] / (1.0 + exp(-x[i]))
// ============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const int kTestSizes[] = {4096, 8192, 16384, 32768, 65536};
static const int kNumSizes = (int)(sizeof(kTestSizes) / sizeof(kTestSizes[0]));
static const int kIterations = 100;

#if !defined(__riscv_v)
int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;
    printf("RVV is not enabled (compile with -march=rv64gcv...)\n");
    return 0;
}
#else

#include <math.h>
#include <riscv_vector.h>

/* ============================================================================
 * Fast exp approximation for LMUL=1
 * ============================================================================ */
static vfloat32m1_t fast_exp_vec_f32m1(vfloat32m1_t x, size_t vl) {
    const float LOG2E = 1.44269504088896341f;
    const float LN2 = 0.693147180559945309f;

    vfloat32m1_t v_min = __riscv_vfmv_v_f_f32m1(-88.0f, vl);
    vfloat32m1_t v_max = __riscv_vfmv_v_f_f32m1(88.0f, vl);
    x = __riscv_vfmax_vv_f32m1(x, v_min, vl);
    x = __riscv_vfmin_vv_f32m1(x, v_max, vl);

    vfloat32m1_t v_log2e = __riscv_vfmv_v_f_f32m1(LOG2E, vl);
    vfloat32m1_t n_float = __riscv_vfmul_vv_f32m1(x, v_log2e, vl);

    vint32m1_t n_int = __riscv_vfcvt_x_f_v_i32m1(n_float, vl);
    n_float = __riscv_vfcvt_f_x_v_f32m1(n_int, vl);

    vfloat32m1_t v_ln2 = __riscv_vfmv_v_f_f32m1(LN2, vl);
    vfloat32m1_t r = __riscv_vfnmsac_vv_f32m1(x, n_float, v_ln2, vl);

    vfloat32m1_t r2 = __riscv_vfmul_vv_f32m1(r, r, vl);
    vfloat32m1_t r3 = __riscv_vfmul_vv_f32m1(r2, r, vl);
    vfloat32m1_t r4 = __riscv_vfmul_vv_f32m1(r2, r2, vl);
    vfloat32m1_t r5 = __riscv_vfmul_vv_f32m1(r4, r, vl);

    vfloat32m1_t exp_r = __riscv_vfmv_v_f_f32m1(1.0f, vl);
    exp_r = __riscv_vfadd_vv_f32m1(exp_r, r, vl);
    exp_r = __riscv_vfadd_vv_f32m1(exp_r, __riscv_vfmul_vf_f32m1(r2, 0.5f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m1(exp_r, __riscv_vfmul_vf_f32m1(r3, 1.0f / 6.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m1(exp_r, __riscv_vfmul_vf_f32m1(r4, 1.0f / 24.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m1(exp_r, __riscv_vfmul_vf_f32m1(r5, 1.0f / 120.0f, vl), vl);

    vint32m1_t exp_bits = __riscv_vadd_vx_i32m1(n_int, 127, vl);
    exp_bits = __riscv_vsll_vx_i32m1(exp_bits, 23, vl);
    vfloat32m1_t pow2n = __riscv_vreinterpret_v_i32m1_f32m1(exp_bits);

    return __riscv_vfmul_vv_f32m1(pow2n, exp_r, vl);
}

/* ============================================================================
 * Fast exp approximation for LMUL=2
 * ============================================================================ */
static vfloat32m2_t fast_exp_vec_f32m2(vfloat32m2_t x, size_t vl) {
    const float LOG2E = 1.44269504088896341f;
    const float LN2 = 0.693147180559945309f;

    vfloat32m2_t v_min = __riscv_vfmv_v_f_f32m2(-88.0f, vl);
    vfloat32m2_t v_max = __riscv_vfmv_v_f_f32m2(88.0f, vl);
    x = __riscv_vfmax_vv_f32m2(x, v_min, vl);
    x = __riscv_vfmin_vv_f32m2(x, v_max, vl);

    vfloat32m2_t v_log2e = __riscv_vfmv_v_f_f32m2(LOG2E, vl);
    vfloat32m2_t n_float = __riscv_vfmul_vv_f32m2(x, v_log2e, vl);

    vint32m2_t n_int = __riscv_vfcvt_x_f_v_i32m2(n_float, vl);
    n_float = __riscv_vfcvt_f_x_v_f32m2(n_int, vl);

    vfloat32m2_t v_ln2 = __riscv_vfmv_v_f_f32m2(LN2, vl);
    vfloat32m2_t r = __riscv_vfnmsac_vv_f32m2(x, n_float, v_ln2, vl);

    vfloat32m2_t r2 = __riscv_vfmul_vv_f32m2(r, r, vl);
    vfloat32m2_t r3 = __riscv_vfmul_vv_f32m2(r2, r, vl);
    vfloat32m2_t r4 = __riscv_vfmul_vv_f32m2(r2, r2, vl);
    vfloat32m2_t r5 = __riscv_vfmul_vv_f32m2(r4, r, vl);

    vfloat32m2_t exp_r = __riscv_vfmv_v_f_f32m2(1.0f, vl);
    exp_r = __riscv_vfadd_vv_f32m2(exp_r, r, vl);
    exp_r = __riscv_vfadd_vv_f32m2(exp_r, __riscv_vfmul_vf_f32m2(r2, 0.5f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m2(exp_r, __riscv_vfmul_vf_f32m2(r3, 1.0f / 6.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m2(exp_r, __riscv_vfmul_vf_f32m2(r4, 1.0f / 24.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m2(exp_r, __riscv_vfmul_vf_f32m2(r5, 1.0f / 120.0f, vl), vl);

    vint32m2_t exp_bits = __riscv_vadd_vx_i32m2(n_int, 127, vl);
    exp_bits = __riscv_vsll_vx_i32m2(exp_bits, 23, vl);
    vfloat32m2_t pow2n = __riscv_vreinterpret_v_i32m2_f32m2(exp_bits);

    return __riscv_vfmul_vv_f32m2(pow2n, exp_r, vl);
}

/* ============================================================================
 * Fast exp approximation for LMUL=4
 * ============================================================================ */
static vfloat32m4_t fast_exp_vec_f32m4(vfloat32m4_t x, size_t vl) {
    const float LOG2E = 1.44269504088896341f;
    const float LN2 = 0.693147180559945309f;

    vfloat32m4_t v_min = __riscv_vfmv_v_f_f32m4(-88.0f, vl);
    vfloat32m4_t v_max = __riscv_vfmv_v_f_f32m4(88.0f, vl);
    x = __riscv_vfmax_vv_f32m4(x, v_min, vl);
    x = __riscv_vfmin_vv_f32m4(x, v_max, vl);

    vfloat32m4_t v_log2e = __riscv_vfmv_v_f_f32m4(LOG2E, vl);
    vfloat32m4_t n_float = __riscv_vfmul_vv_f32m4(x, v_log2e, vl);

    vint32m4_t n_int = __riscv_vfcvt_x_f_v_i32m4(n_float, vl);
    n_float = __riscv_vfcvt_f_x_v_f32m4(n_int, vl);

    vfloat32m4_t v_ln2 = __riscv_vfmv_v_f_f32m4(LN2, vl);
    vfloat32m4_t r = __riscv_vfnmsac_vv_f32m4(x, n_float, v_ln2, vl);

    vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r, r, vl);
    vfloat32m4_t r3 = __riscv_vfmul_vv_f32m4(r2, r, vl);
    vfloat32m4_t r4 = __riscv_vfmul_vv_f32m4(r2, r2, vl);
    vfloat32m4_t r5 = __riscv_vfmul_vv_f32m4(r4, r, vl);

    vfloat32m4_t exp_r = __riscv_vfmv_v_f_f32m4(1.0f, vl);
    exp_r = __riscv_vfadd_vv_f32m4(exp_r, r, vl);
    exp_r = __riscv_vfadd_vv_f32m4(exp_r, __riscv_vfmul_vf_f32m4(r2, 0.5f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m4(exp_r, __riscv_vfmul_vf_f32m4(r3, 1.0f / 6.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m4(exp_r, __riscv_vfmul_vf_f32m4(r4, 1.0f / 24.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m4(exp_r, __riscv_vfmul_vf_f32m4(r5, 1.0f / 120.0f, vl), vl);

    vint32m4_t exp_bits = __riscv_vadd_vx_i32m4(n_int, 127, vl);
    exp_bits = __riscv_vsll_vx_i32m4(exp_bits, 23, vl);
    vfloat32m4_t pow2n = __riscv_vreinterpret_v_i32m4_f32m4(exp_bits);

    return __riscv_vfmul_vv_f32m4(pow2n, exp_r, vl);
}

/* ============================================================================
 * Fast exp approximation for LMUL=8
 * ============================================================================ */
static vfloat32m8_t fast_exp_vec_f32m8(vfloat32m8_t x, size_t vl) {
    const float LOG2E = 1.44269504088896341f;
    const float LN2 = 0.693147180559945309f;

    vfloat32m8_t v_min = __riscv_vfmv_v_f_f32m8(-88.0f, vl);
    vfloat32m8_t v_max = __riscv_vfmv_v_f_f32m8(88.0f, vl);
    x = __riscv_vfmax_vv_f32m8(x, v_min, vl);
    x = __riscv_vfmin_vv_f32m8(x, v_max, vl);

    vfloat32m8_t v_log2e = __riscv_vfmv_v_f_f32m8(LOG2E, vl);
    vfloat32m8_t n_float = __riscv_vfmul_vv_f32m8(x, v_log2e, vl);

    vint32m8_t n_int = __riscv_vfcvt_x_f_v_i32m8(n_float, vl);
    n_float = __riscv_vfcvt_f_x_v_f32m8(n_int, vl);

    vfloat32m8_t v_ln2 = __riscv_vfmv_v_f_f32m8(LN2, vl);
    vfloat32m8_t r = __riscv_vfnmsac_vv_f32m8(x, n_float, v_ln2, vl);

    vfloat32m8_t r2 = __riscv_vfmul_vv_f32m8(r, r, vl);
    vfloat32m8_t r3 = __riscv_vfmul_vv_f32m8(r2, r, vl);
    vfloat32m8_t r4 = __riscv_vfmul_vv_f32m8(r2, r2, vl);
    vfloat32m8_t r5 = __riscv_vfmul_vv_f32m8(r4, r, vl);

    vfloat32m8_t exp_r = __riscv_vfmv_v_f_f32m8(1.0f, vl);
    exp_r = __riscv_vfadd_vv_f32m8(exp_r, r, vl);
    exp_r = __riscv_vfadd_vv_f32m8(exp_r, __riscv_vfmul_vf_f32m8(r2, 0.5f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m8(exp_r, __riscv_vfmul_vf_f32m8(r3, 1.0f / 6.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m8(exp_r, __riscv_vfmul_vf_f32m8(r4, 1.0f / 24.0f, vl), vl);
    exp_r = __riscv_vfadd_vv_f32m8(exp_r, __riscv_vfmul_vf_f32m8(r5, 1.0f / 120.0f, vl), vl);

    vint32m8_t exp_bits = __riscv_vadd_vx_i32m8(n_int, 127, vl);
    exp_bits = __riscv_vsll_vx_i32m8(exp_bits, 23, vl);
    vfloat32m8_t pow2n = __riscv_vreinterpret_v_i32m8_f32m8(exp_bits);

    return __riscv_vfmul_vv_f32m8(pow2n, exp_r, vl);
}

/* ============================================================================
 * SiLU implementation for LMUL=1
 * ============================================================================ */
void silu_fp32_rvv_m1(float *input, float *output, int len) {
    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)len - i);

        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(input + i, vl);
        vfloat32m1_t v_neg_x = __riscv_vfneg_v_f32m1(v_x, vl);
        vfloat32m1_t v_exp_neg_x = fast_exp_vec_f32m1(v_neg_x, vl);

        vfloat32m1_t v_one = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        vfloat32m1_t v_denom = __riscv_vfadd_vv_f32m1(v_one, v_exp_neg_x, vl);
        vfloat32m1_t v_result = __riscv_vfdiv_vv_f32m1(v_x, v_denom, vl);
        __riscv_vse32_v_f32m1(output + i, v_result, vl);
        i += vl;
    }
}

/* ============================================================================
 * SiLU implementation for LMUL=2
 * ============================================================================ */
void silu_fp32_rvv_m2(float *input, float *output, int len) {
    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)len - i);

        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(input + i, vl);
        vfloat32m2_t v_neg_x = __riscv_vfneg_v_f32m2(v_x, vl);
        vfloat32m2_t v_exp_neg_x = fast_exp_vec_f32m2(v_neg_x, vl);

        vfloat32m2_t v_one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
        vfloat32m2_t v_denom = __riscv_vfadd_vv_f32m2(v_one, v_exp_neg_x, vl);
        vfloat32m2_t v_result = __riscv_vfdiv_vv_f32m2(v_x, v_denom, vl);
        __riscv_vse32_v_f32m2(output + i, v_result, vl);
        i += vl;
    }
}

/* ============================================================================
 * SiLU implementation for LMUL=4
 * ============================================================================ */
void silu_fp32_rvv_m4(float *input, float *output, int len) {
    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)len - i);

        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(input + i, vl);
        vfloat32m4_t v_neg_x = __riscv_vfneg_v_f32m4(v_x, vl);
        vfloat32m4_t v_exp_neg_x = fast_exp_vec_f32m4(v_neg_x, vl);

        vfloat32m4_t v_one = __riscv_vfmv_v_f_f32m4(1.0f, vl);
        vfloat32m4_t v_denom = __riscv_vfadd_vv_f32m4(v_one, v_exp_neg_x, vl);
        vfloat32m4_t v_result = __riscv_vfdiv_vv_f32m4(v_x, v_denom, vl);
        __riscv_vse32_v_f32m4(output + i, v_result, vl);
        i += vl;
    }
}

/* ============================================================================
 * SiLU implementation for LMUL=8
 * ============================================================================ */
void silu_fp32_rvv_m8(float *input, float *output, int len) {
    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)len - i);

        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(input + i, vl);
        vfloat32m8_t v_neg_x = __riscv_vfneg_v_f32m8(v_x, vl);
        vfloat32m8_t v_exp_neg_x = fast_exp_vec_f32m8(v_neg_x, vl);

        vfloat32m8_t v_one = __riscv_vfmv_v_f_f32m8(1.0f, vl);
        vfloat32m8_t v_denom = __riscv_vfadd_vv_f32m8(v_one, v_exp_neg_x, vl);
        vfloat32m8_t v_result = __riscv_vfdiv_vv_f32m8(v_x, v_denom, vl);
        __riscv_vse32_v_f32m8(output + i, v_result, vl);
        i += vl;
    }
}

/* Legacy wrapper for backward compatibility */
void silu_fp32_rvv(float *input, float *output, int len) {
    silu_fp32_rvv_m1(input, output, len);
}

static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_f32(float* data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = ((float)rand() / (float)RAND_MAX) * 10.0f - 5.0f;
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand((unsigned)time(NULL));

    printf("========== SiLU RVV Implementation Test ==========\n\n");

    typedef struct {
        const char *name;
        void (*func)(float*, float*, int);
    } SiLUImpl;

    SiLUImpl implementations[] = {
        {"LMUL=1", silu_fp32_rvv_m1},
        {"LMUL=2", silu_fp32_rvv_m2},
        {"LMUL=4", silu_fp32_rvv_m4},
        {"LMUL=8", silu_fp32_rvv_m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        SiLUImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int size_idx = 0; size_idx < kNumSizes; size_idx++) {
            int len = kTestSizes[size_idx];

            float *input = (float*)malloc((size_t)len * sizeof(float));
            float *output = (float*)malloc((size_t)len * sizeof(float));
            if (!input || !output) {
                fprintf(stderr, "malloc failed\n");
                free(input);
                free(output);
                return 1;
            }

            fill_random_f32(input, len);

            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < kIterations; iter++) {
                impl.func(input, output, len);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            total_ms += elapsed;
            total_calls += kIterations;

            double avg_per_call = elapsed / kIterations;
            printf("  Size %d:     %.6f ms/call\n", len, avg_per_call);

            free(input);
            free(output);
        }

        const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
        printf("  Average:    %.6f ms/call (total %.2f ms, %lld calls)\n", avg_ms, total_ms, total_calls);
        printf("\n");
    }

    printf("========== Test Summary ==========\n");
    printf("✓ Tested all 4 LMUL variants (1, 2, 4, 8)\n");
    printf("✓ Tested %d different input sizes\n", kNumSizes);
    printf("✓ %d iterations per size\n\n", kIterations);

    return 0;
}

#endif

