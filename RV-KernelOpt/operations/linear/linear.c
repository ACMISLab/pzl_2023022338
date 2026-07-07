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

/* 标量点积：计算 sum(a[i] * b[i]) for i in [0, size) */
float scalar_dot_product(const float *a, const float *b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

/* 标量线性层：y = x @ W^T + b */
void scalar_linear(const float *x, const float *W, const float *b,
                  float *y, int batch, int in_features, int out_features) {
    for (int b_idx = 0; b_idx < batch; b_idx++) {
        const float *x_row = x + b_idx * in_features;
        float *y_row = y + b_idx * out_features;

        for (int out_idx = 0; out_idx < out_features; out_idx++) {
            /* W是(out_features, in_features)的矩阵，每行是一个输出特征的权重 */
            const float *W_row = W + out_idx * in_features;

            /* 计算点积：x_row @ W_row */
            float result = scalar_dot_product(x_row, W_row, in_features);

            /* 加上偏置 */
            if (b != NULL) {
                result += b[out_idx];
            }

            y_row[out_idx] = result;
        }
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

void print_matrix_slice(const float *matrix, int rows, int cols, const char *name) {
    printf("%s (first row): [", name);
    for (int j = 0; j < (cols < 10 ? cols : 10); j++) {
        printf("%.4f ", matrix[j]);
    }
    if (cols > 10) printf("... ");
    printf("]\n");
}

int main() {
    printf("========== Linear Layer - Scalar Implementation Test ==========\n\n");

    /* 测试配置：(batch, in_features, out_features) */
    int configs[][3] = {
        {1, 64, 32},      /* 小规模 */
        {2, 128, 64},
        {4, 256, 128},    /* 中等规模 */
        {8, 512, 256},
        {16, 1024, 512},  /* 大规模 */
        {32, 2048, 1024}
    };
    int num_configs = sizeof(configs) / sizeof(configs[0]);

    double total_time = 0.0;

    for (int cfg = 0; cfg < num_configs; cfg++) {
        int batch = configs[cfg][0];
        int in_features = configs[cfg][1];
        int out_features = configs[cfg][2];

        int x_size = batch * in_features;
        int W_size = out_features * in_features;
        int b_size = out_features;
        int y_size = batch * out_features;

        /* 分配内存 */
        float *x = (float *)malloc(x_size * sizeof(float));
        float *W = (float *)malloc(W_size * sizeof(float));
        float *b = (float *)malloc(b_size * sizeof(float));
        float *y_scalar = (float *)malloc(y_size * sizeof(float));

        /* 初始化数据 */
        srand(42);
        for (int i = 0; i < x_size; i++) {
            x[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;  /* [-1, 1] */
        }
        for (int i = 0; i < W_size; i++) {
            W[i] = (float)rand() / RAND_MAX * 0.2f - 0.1f;  /* [-0.1, 0.1] */
        }
        for (int i = 0; i < b_size; i++) {
            b[i] = (float)rand() / RAND_MAX * 0.1f - 0.05f;  /* [-0.05, 0.05] */
        }

        /* 标量版本测试 */
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            scalar_linear(x, W, b, y_scalar, batch, in_features, out_features);
        }
        double time_end = get_time_ms();
        double scalar_time = (time_end - time_start) / NUM_ITERATIONS;
        total_time += scalar_time;

        /* 释放内存 */
        free(x);
        free(W);
        free(b);
        free(y_scalar);
    }

    printf("Test Results:\n");
    printf("  Total configurations tested: %d\n", num_configs);
    printf("  Average execution time (all configs): %.4f ms\n", total_time / num_configs);
    printf("\n========== Test Complete ==========\n");

    return 0;
}
