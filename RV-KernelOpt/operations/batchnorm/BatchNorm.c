#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#ifdef __riscv_v
#include <riscv_vector.h>
#endif

#define EPSILON 1e-5
#define NUM_ITERATIONS 100

/* 标量版本：计算均值 */
float scalar_compute_mean(const float *x, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        sum += x[i];
    }
    return sum / size;
}

/* 标量版本：计算方差 */
float scalar_compute_variance(const float *x, int size, float mean) {
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        float diff = x[i] - mean;
        sum += diff * diff;
    }
    return sum / size;
}

/* 标量版本：归一化 */
void scalar_normalize(const float *x, float *x_norm, int size,
                     float mean, float variance) {
    float std = sqrtf(variance + EPSILON);
    for (int i = 0; i < size; i++) {
        x_norm[i] = (x[i] - mean) / std;
    }
}

/* 标量版本：缩放和平移 */
void scalar_scale_shift(const float *x_norm, float *y, int size,
                       float gamma, float beta) {
    for (int i = 0; i < size; i++) {
        y[i] = gamma * x_norm[i] + beta;
    }
}

/* 标量版本：完整的BatchNorm */
void scalar_batch_norm(const float *x, float *y, int n, int d,
                      const float *gamma, const float *beta) {
    for (int i = 0; i < n; i++) {
        const float *x_row = x + i * d;
        float *y_row = y + i * d;

        /* 计算该行的均值和方差 */
        float mean = scalar_compute_mean(x_row, d);
        float variance = scalar_compute_variance(x_row, d, mean);

        /* 归一化 */
        float *x_norm = (float *)malloc(d * sizeof(float));
        scalar_normalize(x_row, x_norm, d, mean, variance);

        /* 缩放和平移 */
        scalar_scale_shift(x_norm, y_row, d, gamma[0], beta[0]);

        free(x_norm);
    }
}



/* 性能测试 */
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
    printf("========== BatchNorm Implementation Test ==========\n\n");

    /* 定义测试配置：(N, D) 批次大小和特征维度 */
    int configs[][2] = {
        {2, 64},
        {4, 128},
        {8, 256},
        {16, 512},
        {32, 1024}
    };
    int num_configs = sizeof(configs) / sizeof(configs[0]);

    double total_time = 0.0;

    for (int cfg = 0; cfg < num_configs; cfg++) {
        int n = configs[cfg][0];  /* 批次大小 */
        int d = configs[cfg][1];  /* 特征维度 */

        /* 分配内存 */
        float *x = (float *)malloc(n * d * sizeof(float));
        float *y_scalar = (float *)malloc(n * d * sizeof(float));
        float *gamma = (float *)malloc(sizeof(float));
        float *beta = (float *)malloc(sizeof(float));

        /* 初始化数据 */
        gamma[0] = 1.0f;
        beta[0] = 0.5f;

        srand(42);
        for (int i = 0; i < n * d; i++) {
            x[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;  /* [-1, 1] */
        }

        /* 标量实现测试 */
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            scalar_batch_norm(x, y_scalar, n, d, gamma, beta);
        }
        double time_end = get_time_ms();
        double scalar_time = (time_end - time_start) / NUM_ITERATIONS;
        total_time += scalar_time;

        /* 释放内存 */
        free(x);
        free(y_scalar);
        free(gamma);
        free(beta);
    }

    printf("Test Results:\n");
    printf("  Total configurations tested: %d\n", num_configs);
    printf("  Average execution time (all configs): %.4f ms\n", total_time / num_configs);
    printf("\n========== Test Complete ==========\n");

    return 0;
}
