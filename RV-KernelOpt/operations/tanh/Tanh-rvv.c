#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#ifdef __riscv_v
#include <riscv_vector.h>
#endif

#define NUM_ITERATIONS 100

#ifdef __riscv_v

/* ==================== RVV版本 (LMUL=1) ==================== */

/* RVV向量化tanh近似 */
vfloat32m1_t rvv_tanh_approx_f32m1(vfloat32m1_t x, int vl) {
    /* 分别处理3个范围 */
    vfloat32m1_t three = __riscv_vfmv_v_f_f32m1(3.0f, vl);
    vfloat32m1_t minus_three = __riscv_vfmv_v_f_f32m1(-3.0f, vl);
    vfloat32m1_t one = __riscv_vfmv_v_f_f32m1(1.0f, vl);
    vfloat32m1_t neg_one = __riscv_vfmv_v_f_f32m1(-1.0f, vl);

    /* 计算x^2 */
    vfloat32m1_t x2 = __riscv_vfmul_vv_f32m1(x, x, vl);

    /* 分子：x * (27 + x^2) */
    vfloat32m1_t twenty_seven = __riscv_vfmv_v_f_f32m1(27.0f, vl);
    vfloat32m1_t num_part = __riscv_vfadd_vv_f32m1(twenty_seven, x2, vl);
    vfloat32m1_t numerator = __riscv_vfmul_vv_f32m1(x, num_part, vl);

    /* 分母：27 + 9*x^2 */
    vfloat32m1_t nine = __riscv_vfmv_v_f_f32m1(9.0f, vl);
    vfloat32m1_t nine_x2 = __riscv_vfmul_vv_f32m1(nine, x2, vl);
    vfloat32m1_t denominator = __riscv_vfadd_vv_f32m1(twenty_seven, nine_x2, vl);

    /* tanh ≈ numerator / denominator */
    vfloat32m1_t result = __riscv_vfdiv_vv_f32m1(numerator, denominator, vl);

    /* 处理饱和 */
    vbool32_t mask_gt = __riscv_vmfgt_vf_f32m1_b32(x, 3.0f, vl);
    vbool32_t mask_lt = __riscv_vmflt_vf_f32m1_b32(x, -3.0f, vl);

    result = __riscv_vfmerge_vfm_f32m1(result, 1.0f, mask_gt, vl);
    result = __riscv_vfmerge_vfm_f32m1(result, -1.0f, mask_lt, vl);

    return result;
}

/* ==================== RVV版本 (LMUL=2) ==================== */

/* RVV向量化tanh近似 */
vfloat32m2_t rvv_tanh_approx_f32m2(vfloat32m2_t x, int vl) {
    /* 分别处理3个范围 */
    vfloat32m2_t three = __riscv_vfmv_v_f_f32m2(3.0f, vl);
    vfloat32m2_t minus_three = __riscv_vfmv_v_f_f32m2(-3.0f, vl);
    vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
    vfloat32m2_t neg_one = __riscv_vfmv_v_f_f32m2(-1.0f, vl);

    /* 计算x^2 */
    vfloat32m2_t x2 = __riscv_vfmul_vv_f32m2(x, x, vl);

    /* 分子：x * (27 + x^2) */
    vfloat32m2_t twenty_seven = __riscv_vfmv_v_f_f32m2(27.0f, vl);
    vfloat32m2_t num_part = __riscv_vfadd_vv_f32m2(twenty_seven, x2, vl);
    vfloat32m2_t numerator = __riscv_vfmul_vv_f32m2(x, num_part, vl);

    /* 分母：27 + 9*x^2 */
    vfloat32m2_t nine = __riscv_vfmv_v_f_f32m2(9.0f, vl);
    vfloat32m2_t nine_x2 = __riscv_vfmul_vv_f32m2(nine, x2, vl);
    vfloat32m2_t denominator = __riscv_vfadd_vv_f32m2(twenty_seven, nine_x2, vl);

    /* tanh ≈ numerator / denominator */
    vfloat32m2_t result = __riscv_vfdiv_vv_f32m2(numerator, denominator, vl);

    /* 处理饱和 */
    vbool16_t mask_gt = __riscv_vmfgt_vf_f32m2_b16(x, 3.0f, vl);
    vbool16_t mask_lt = __riscv_vmflt_vf_f32m2_b16(x, -3.0f, vl);

    result = __riscv_vfmerge_vfm_f32m2(result, 1.0f, mask_gt, vl);
    result = __riscv_vfmerge_vfm_f32m2(result, -1.0f, mask_lt, vl);

    return result;
}

/* ==================== RVV版本 (LMUL=4) ==================== */

/* RVV向量化tanh近似 */
vfloat32m4_t rvv_tanh_approx_f32m4(vfloat32m4_t x, int vl) {
    /* 分别处理3个范围 */
    vfloat32m4_t three = __riscv_vfmv_v_f_f32m4(3.0f, vl);
    vfloat32m4_t minus_three = __riscv_vfmv_v_f_f32m4(-3.0f, vl);
    vfloat32m4_t one = __riscv_vfmv_v_f_f32m4(1.0f, vl);
    vfloat32m4_t neg_one = __riscv_vfmv_v_f_f32m4(-1.0f, vl);

    /* 计算x^2 */
    vfloat32m4_t x2 = __riscv_vfmul_vv_f32m4(x, x, vl);

    /* 分子：x * (27 + x^2) */
    vfloat32m4_t twenty_seven = __riscv_vfmv_v_f_f32m4(27.0f, vl);
    vfloat32m4_t num_part = __riscv_vfadd_vv_f32m4(twenty_seven, x2, vl);
    vfloat32m4_t numerator = __riscv_vfmul_vv_f32m4(x, num_part, vl);

    /* 分母：27 + 9*x^2 */
    vfloat32m4_t nine = __riscv_vfmv_v_f_f32m4(9.0f, vl);
    vfloat32m4_t nine_x2 = __riscv_vfmul_vv_f32m4(nine, x2, vl);
    vfloat32m4_t denominator = __riscv_vfadd_vv_f32m4(twenty_seven, nine_x2, vl);

    /* tanh ≈ numerator / denominator */
    vfloat32m4_t result = __riscv_vfdiv_vv_f32m4(numerator, denominator, vl);

    /* 处理饱和 */
    vbool8_t mask_gt = __riscv_vmfgt_vf_f32m4_b8(x, 3.0f, vl);
    vbool8_t mask_lt = __riscv_vmflt_vf_f32m4_b8(x, -3.0f, vl);

    result = __riscv_vfmerge_vfm_f32m4(result, 1.0f, mask_gt, vl);
    result = __riscv_vfmerge_vfm_f32m4(result, -1.0f, mask_lt, vl);

    return result;
}

/* ==================== RVV版本 (LMUL=8) ==================== */

/* RVV向量化tanh近似 */
vfloat32m8_t rvv_tanh_approx_f32m8(vfloat32m8_t x, int vl) {
    /* 分别处理3个范围 */
    vfloat32m8_t three = __riscv_vfmv_v_f_f32m8(3.0f, vl);
    vfloat32m8_t minus_three = __riscv_vfmv_v_f_f32m8(-3.0f, vl);
    vfloat32m8_t one = __riscv_vfmv_v_f_f32m8(1.0f, vl);
    vfloat32m8_t neg_one = __riscv_vfmv_v_f_f32m8(-1.0f, vl);

    /* 计算x^2 */
    vfloat32m8_t x2 = __riscv_vfmul_vv_f32m8(x, x, vl);

    /* 分子：x * (27 + x^2) */
    vfloat32m8_t twenty_seven = __riscv_vfmv_v_f_f32m8(27.0f, vl);
    vfloat32m8_t num_part = __riscv_vfadd_vv_f32m8(twenty_seven, x2, vl);
    vfloat32m8_t numerator = __riscv_vfmul_vv_f32m8(x, num_part, vl);

    /* 分母：27 + 9*x^2 */
    vfloat32m8_t nine = __riscv_vfmv_v_f_f32m8(9.0f, vl);
    vfloat32m8_t nine_x2 = __riscv_vfmul_vv_f32m8(nine, x2, vl);
    vfloat32m8_t denominator = __riscv_vfadd_vv_f32m8(twenty_seven, nine_x2, vl);

    /* tanh ≈ numerator / denominator */
    vfloat32m8_t result = __riscv_vfdiv_vv_f32m8(numerator, denominator, vl);

    /* 处理饱和 */
    vbool4_t mask_gt = __riscv_vmfgt_vf_f32m8_b4(x, 3.0f, vl);
    vbool4_t mask_lt = __riscv_vmflt_vf_f32m8_b4(x, -3.0f, vl);

    result = __riscv_vfmerge_vfm_f32m8(result, 1.0f, mask_gt, vl);
    result = __riscv_vfmerge_vfm_f32m8(result, -1.0f, mask_lt, vl);

    return result;
}

/* 应用RVV tanh到整个数组 */
void rvv_tanh_approx_f32m1_array(const float *x, float *y, int size) {
    int vl = __riscv_vsetvl_e32m1(size);

    for (int i = 0; i < size; i += vl) {
        int remain = size - i;
        vl = __riscv_vsetvl_e32m1(remain);

        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(&x[i], vl);
        vfloat32m1_t v_y = rvv_tanh_approx_f32m1(v_x, vl);
        __riscv_vse32_v_f32m1(&y[i], v_y, vl);
    }
}

void rvv_tanh_approx_f32m2_array(const float *x, float *y, int size) {
    int vl = __riscv_vsetvl_e32m2(size);

    for (int i = 0; i < size; i += vl) {
        int remain = size - i;
        vl = __riscv_vsetvl_e32m2(remain);

        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat32m2_t v_y = rvv_tanh_approx_f32m2(v_x, vl);
        __riscv_vse32_v_f32m2(&y[i], v_y, vl);
    }
}

void rvv_tanh_approx_f32m4_array(const float *x, float *y, int size) {
    int vl = __riscv_vsetvl_e32m4(size);

    for (int i = 0; i < size; i += vl) {
        int remain = size - i;
        vl = __riscv_vsetvl_e32m4(remain);

        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(&x[i], vl);
        vfloat32m4_t v_y = rvv_tanh_approx_f32m4(v_x, vl);
        __riscv_vse32_v_f32m4(&y[i], v_y, vl);
    }
}

void rvv_tanh_approx_f32m8_array(const float *x, float *y, int size) {
    int vl = __riscv_vsetvl_e32m8(size);

    for (int i = 0; i < size; i += vl) {
        int remain = size - i;
        vl = __riscv_vsetvl_e32m8(remain);

        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(&x[i], vl);
        vfloat32m8_t v_y = rvv_tanh_approx_f32m8(v_x, vl);
        __riscv_vse32_v_f32m8(&y[i], v_y, vl);
    }
}


/* ==================== 性能测试 ==================== */

double get_time_ms() {
#ifdef __riscv_v
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#else
    return (double)clock() / CLOCKS_PER_SEC * 1000;
#endif
}

void print_vector(const float *v, int size, const char *name) {
    printf("%s: [", name);
    for (int i = 0; i < (size < 10 ? size : 10); i++) {
        printf("%.4f ", v[i]);
    }
    if (size > 10) printf("... ");
    printf("]\n");
}

#endif  /* __riscv_v */

int main() {
    printf("========== Tanh Activation Function Test ==========\n\n");

    /* 测试配置：不同的向量大小 */
    int sizes[] = {4096, 8192, 16384, 32768, 65536};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

#ifdef __riscv_v
    double total_rvv_m1_time = 0.0;
    double total_rvv_m2_time = 0.0;
    double total_rvv_m4_time = 0.0;
    double total_rvv_m8_time = 0.0;
    int total_iterations = 0;
#endif

    for (int sz = 0; sz < num_sizes; sz++) {
        int size = sizes[sz];

        printf("Size: %d elements\n", size);
        printf("----------------------------------------\n");

        /* 分配内存 */
        float *x = (float *)malloc(size * sizeof(float));
        float *y_rvv = (float *)malloc(size * sizeof(float));

        /* 初始化输入数据 */
        srand(42);
        for (int i = 0; i < size; i++) {
            x[i] = (float)rand() / RAND_MAX * 6.0f - 3.0f;  /* [-3, 3] */
        }

#ifdef __riscv_v
        /* RVV版本测试 */
        printf("\n[RVV Implementation (LMUL=1)]\n");
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            rvv_tanh_approx_f32m1_array(x, y_rvv, size);
        }
        double time_end = get_time_ms();
        double elapsed = time_end - time_start;
        printf("Execution time: %.4f ms\n", elapsed / NUM_ITERATIONS);
        total_rvv_m1_time += elapsed;

        /* RVV版本测试 */
        printf("\n[RVV Implementation (LMUL=2)]\n");
        time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            rvv_tanh_approx_f32m2_array(x, y_rvv, size);
        }
        time_end = get_time_ms();
        elapsed = time_end - time_start;
        printf("Execution time: %.4f ms\n", elapsed / NUM_ITERATIONS);
        total_rvv_m2_time += elapsed;

        /* RVV版本测试 */
        printf("\n[RVV Implementation (LMUL=4)]\n");
        time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            rvv_tanh_approx_f32m4_array(x, y_rvv, size);
        }
        time_end = get_time_ms();
        elapsed = time_end - time_start;
        printf("Execution time: %.4f ms\n", elapsed / NUM_ITERATIONS);
        total_rvv_m4_time += elapsed;

        /* RVV版本测试 */
        printf("\n[RVV Implementation (LMUL=8)]\n");
        time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            rvv_tanh_approx_f32m8_array(x, y_rvv, size);
        }
        time_end = get_time_ms();
        elapsed = time_end - time_start;
        printf("Execution time: %.4f ms\n", elapsed / NUM_ITERATIONS);
        total_rvv_m8_time += elapsed;

        total_iterations += NUM_ITERATIONS;
#else
        printf("RVV not available on this platform\n");
#endif

        /* 释放内存 */
        free(x);
        free(y_rvv);

        printf("\n");
    }

    printf("========== Test Completed ==========\n");

#ifdef __riscv_v
    printf("\nPerformance Summary:\n");
    printf("RVV (LMUL=1) - Average execution time: %.4f ms\n",
           total_rvv_m1_time / total_iterations);
    printf("RVV (LMUL=2) - Average execution time: %.4f ms\n",
           total_rvv_m2_time / total_iterations);
    printf("RVV (LMUL=4) - Average execution time: %.4f ms\n",
           total_rvv_m4_time / total_iterations);
    printf("RVV (LMUL=8) - Average execution time: %.4f ms\n",
           total_rvv_m8_time / total_iterations);
#endif

    return 0;
}
