// ============================================================================
// RVV Softmax implementation + benchmark main (timing only)
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <riscv_vector.h>

static const int kTestSizes[] = {4096, 8192, 16384, 32768, 65536};
static const int kNumSizes = (int)(sizeof(kTestSizes) / sizeof(kTestSizes[0]));
static const int kOuter = 1;
static const int kIterations = 1000;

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
 * Softmax implementation for LMUL=1
 * ============================================================================ */
void softmax_fp32_rvv_m1(const float *input, float *output, int outer, int size) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * size;
        float *cur_output = output + o * size;

        float max_val = cur_input[0];
        size_t i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)size - i);
            vfloat32m1_t v_x = __riscv_vle32_v_f32m1(cur_input + i, vl);
            vfloat32m1_t v_max_scalar = __riscv_vfmv_v_f_f32m1(max_val, vl);
            vfloat32m1_t v_partial_max = __riscv_vfredmax_vs_f32m1_f32m1(v_x, v_max_scalar, vl);
            max_val = __riscv_vfmv_f_s_f32m1_f32(v_partial_max);
            i += vl;
        }

        float sum = 0.0f;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)size - i);
            vfloat32m1_t v_x = __riscv_vle32_v_f32m1(cur_input + i, vl);
            vfloat32m1_t v_diff = __riscv_vfsub_vf_f32m1(v_x, max_val, vl);
            vfloat32m1_t v_exp = fast_exp_vec_f32m1(v_diff, vl);

            float exp_data[256];
            __riscv_vse32_v_f32m1(exp_data, v_exp, vl);
            for (size_t j = 0; j < vl; j++) {
                sum += exp_data[j];
            }

            __riscv_vse32_v_f32m1(cur_output + i, v_exp, vl);
            i += vl;
        }

        float inv_sum = 1.0f / sum;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)size - i);
            vfloat32m1_t v_y = __riscv_vle32_v_f32m1(cur_output + i, vl);
            v_y = __riscv_vfmul_vf_f32m1(v_y, inv_sum, vl);
            __riscv_vse32_v_f32m1(cur_output + i, v_y, vl);
            i += vl;
        }
    }
}

/* ============================================================================
 * Softmax implementation for LMUL=2
 * ============================================================================ */
void softmax_fp32_rvv_m2(const float *input, float *output, int outer, int size) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * size;
        float *cur_output = output + o * size;

        float max_val = cur_input[0];
        size_t i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)size - i);
            vfloat32m2_t v_x = __riscv_vle32_v_f32m2(cur_input + i, vl);
            vfloat32m1_t v_max_scalar = __riscv_vfmv_v_f_f32m1(max_val, 1);
            vfloat32m1_t v_partial_max = __riscv_vfredmax_vs_f32m2_f32m1(v_x, v_max_scalar, vl);
            max_val = __riscv_vfmv_f_s_f32m1_f32(v_partial_max);
            i += vl;
        }

        float sum = 0.0f;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)size - i);
            vfloat32m2_t v_x = __riscv_vle32_v_f32m2(cur_input + i, vl);
            vfloat32m2_t v_diff = __riscv_vfsub_vf_f32m2(v_x, max_val, vl);
            vfloat32m2_t v_exp = fast_exp_vec_f32m2(v_diff, vl);

            float exp_data[256];
            __riscv_vse32_v_f32m2(exp_data, v_exp, vl);
            for (size_t j = 0; j < vl; j++) {
                sum += exp_data[j];
            }

            __riscv_vse32_v_f32m2(cur_output + i, v_exp, vl);
            i += vl;
        }

        float inv_sum = 1.0f / sum;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)size - i);
            vfloat32m2_t v_y = __riscv_vle32_v_f32m2(cur_output + i, vl);
            v_y = __riscv_vfmul_vf_f32m2(v_y, inv_sum, vl);
            __riscv_vse32_v_f32m2(cur_output + i, v_y, vl);
            i += vl;
        }
    }
}

/* ============================================================================
 * Softmax implementation for LMUL=4
 * ============================================================================ */
void softmax_fp32_rvv_m4(const float *input, float *output, int outer, int size) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * size;
        float *cur_output = output + o * size;

        float max_val = cur_input[0];
        size_t i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)size - i);
            vfloat32m4_t v_x = __riscv_vle32_v_f32m4(cur_input + i, vl);
            vfloat32m1_t v_max_scalar = __riscv_vfmv_v_f_f32m1(max_val, 1);
            vfloat32m1_t v_partial_max = __riscv_vfredmax_vs_f32m4_f32m1(v_x, v_max_scalar, vl);
            max_val = __riscv_vfmv_f_s_f32m1_f32(v_partial_max);
            i += vl;
        }

        float sum = 0.0f;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)size - i);
            vfloat32m4_t v_x = __riscv_vle32_v_f32m4(cur_input + i, vl);
            vfloat32m4_t v_diff = __riscv_vfsub_vf_f32m4(v_x, max_val, vl);
            vfloat32m4_t v_exp = fast_exp_vec_f32m4(v_diff, vl);

            float exp_data[256];
            __riscv_vse32_v_f32m4(exp_data, v_exp, vl);
            for (size_t j = 0; j < vl; j++) {
                sum += exp_data[j];
            }

            __riscv_vse32_v_f32m4(cur_output + i, v_exp, vl);
            i += vl;
        }

        float inv_sum = 1.0f / sum;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)size - i);
            vfloat32m4_t v_y = __riscv_vle32_v_f32m4(cur_output + i, vl);
            v_y = __riscv_vfmul_vf_f32m4(v_y, inv_sum, vl);
            __riscv_vse32_v_f32m4(cur_output + i, v_y, vl);
            i += vl;
        }
    }
}

/* ============================================================================
 * Softmax implementation for LMUL=8
 * ============================================================================ */
void softmax_fp32_rvv_m8(const float *input, float *output, int outer, int size) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * size;
        float *cur_output = output + o * size;

        float max_val = cur_input[0];
        size_t i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)size - i);
            vfloat32m8_t v_x = __riscv_vle32_v_f32m8(cur_input + i, vl);
            vfloat32m1_t v_max_scalar = __riscv_vfmv_v_f_f32m1(max_val, 1);
            vfloat32m1_t v_partial_max = __riscv_vfredmax_vs_f32m8_f32m1(v_x, v_max_scalar, vl);
            max_val = __riscv_vfmv_f_s_f32m1_f32(v_partial_max);
            i += vl;
        }

        float sum = 0.0f;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)size - i);
            vfloat32m8_t v_x = __riscv_vle32_v_f32m8(cur_input + i, vl);
            vfloat32m8_t v_diff = __riscv_vfsub_vf_f32m8(v_x, max_val, vl);
            vfloat32m8_t v_exp = fast_exp_vec_f32m8(v_diff, vl);

            float exp_data[256];
            __riscv_vse32_v_f32m8(exp_data, v_exp, vl);
            for (size_t j = 0; j < vl; j++) {
                sum += exp_data[j];
            }

            __riscv_vse32_v_f32m8(cur_output + i, v_exp, vl);
            i += vl;
        }

        float inv_sum = 1.0f / sum;
        i = 0;
        while (i < (size_t)size) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)size - i);
            vfloat32m8_t v_y = __riscv_vle32_v_f32m8(cur_output + i, vl);
            v_y = __riscv_vfmul_vf_f32m8(v_y, inv_sum, vl);
            __riscv_vse32_v_f32m8(cur_output + i, v_y, vl);
            i += vl;
        }
    }
}

/* Legacy wrapper for backward compatibility */
void softmax_fp32_rvv(const float *input, float *output, int outer, int size) {
    softmax_fp32_rvv_m1(input, output, outer, size);
}


static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_f32(float *data, int n, float lo, float hi) {
    float scale = (hi - lo) / (float)RAND_MAX;
    for (int i = 0; i < n; i++) {
        data[i] = lo + (float)rand() * scale;
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand((unsigned)time(NULL));

    printf("========== Softmax RVV Implementation Test ==========\n\n");

    typedef struct {
        const char *name;
        void (*func)(const float*, float*, int, int);
    } SoftmaxImpl;

    SoftmaxImpl implementations[] = {
        {"LMUL=1", softmax_fp32_rvv_m1},
        {"LMUL=2", softmax_fp32_rvv_m2},
        {"LMUL=4", softmax_fp32_rvv_m4},
        {"LMUL=8", softmax_fp32_rvv_m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        SoftmaxImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;
        volatile float sink = 0.0f;

        for (int size_idx = 0; size_idx < kNumSizes; size_idx++) {
            int size = kTestSizes[size_idx];
            int total_elems = kOuter * size;

            float *input = (float*)malloc((size_t)total_elems * sizeof(float));
            float *output = (float*)malloc((size_t)total_elems * sizeof(float));
            if (!input || !output) {
                fprintf(stderr, "malloc failed\n");
                free(input);
                free(output);
                return 1;
            }

            fill_random_f32(input, total_elems, -10.0f, 10.0f);

            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < kIterations; iter++) {
                impl.func(input, output, kOuter, size);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            total_ms += elapsed;
            total_calls += kIterations;
            sink += output[(size_t)(size / 2)];

            double avg_per_call = elapsed / kIterations;
            printf("  Size %d:     %.6f ms/call\n", size, avg_per_call);

            free(input);
            free(output);
        }

        const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
        printf("  Average:    %.6f ms/call (total %.2f ms, %lld calls)\n\n", avg_ms, total_ms, total_calls);
        (void)sink;
    }

    printf("========== Test Summary ==========\n");
    printf("✓ Tested all 4 LMUL variants (1, 2, 4, 8)\n");
    printf("✓ Tested %d different input sizes\n", kNumSizes);
    printf("✓ %d iterations per size\n\n", kIterations);

    return 0;

}

