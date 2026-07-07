#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#ifdef __riscv_v
#include <riscv_vector.h>
#endif

#define NUM_ITERATIONS 100

/* ==================== 标量版本 ==================== */

/* 快速tanh近似 (多项式) */
float scalar_tanh_approx(float x) {
    /* tanh的快速近似：分段线性或多项式 */
    if (x < -3.0f) return -1.0f;
    if (x > 3.0f) return 1.0f;

    float x2 = x * x;
    float x3 = x2 * x;

    /* 分子多项式 */
    float num = x * (27.0f + x2);
    /* 分母多项式 */
    float den = 27.0f + 9.0f * x2;

    return num / den;
}

/* 应用tanh到整个数组 */
void scalar_tanh_approx_array(const float *x, float *y, int size) {
    for (int i = 0; i < size; i++) {
        y[i] = scalar_tanh_approx(x[i]);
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

int main() {
    printf("========== Tanh Activation Function Test ==========\n\n");

    /* 测试配置：不同的向量大小 */
    int sizes[] = {4096, 8192, 16384, 32768, 65536};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    double total_scalar_time = 0.0;
    int total_iterations = 0;

    for (int sz = 0; sz < num_sizes; sz++) {
        int size = sizes[sz];

        printf("Size: %d elements\n", size);
        printf("----------------------------------------\n");

        /* 分配内存 */
        float *x = (float *)malloc(size * sizeof(float));
        float *y_scalar = (float *)malloc(size * sizeof(float));

        /* 初始化输入数据 */
        srand(42);
        for (int i = 0; i < size; i++) {
            x[i] = (float)rand() / RAND_MAX * 6.0f - 3.0f;  /* [-3, 3] */
        }

        /* 标量版本测试 */
        printf("\n[Scalar Implementation]\n");
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            scalar_tanh_approx_array(x, y_scalar, size);
        }
        double time_end = get_time_ms();
        double scalar_time = (time_end - time_start) / NUM_ITERATIONS;
        printf("Execution time: %.4f ms\n", scalar_time);

        total_scalar_time += (time_end - time_start);
        total_iterations += NUM_ITERATIONS;

        /* 释放内存 */
        free(x);
        free(y_scalar);

        printf("\n");
    }

    printf("========== Test Completed ==========\n");
    printf("\nPerformance Summary:\n");
    printf("Scalar Implementation - Average execution time: %.4f ms\n",
           total_scalar_time / total_iterations);

    return 0;
}
