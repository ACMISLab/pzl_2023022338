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
float scalar_compute_mean(const float *data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        sum += data[i];
    }
    return sum / size;
}

/* 标量版本：计算方差 */
float scalar_compute_variance(const float *data, int size, float mean) {
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        float diff = data[i] - mean;
        sum += diff * diff;
    }
    return sum / size;
}

/* 标量版本：GroupNorm */
void scalar_group_norm(const float *x, float *y,
                      int n, int c, int h, int w,
                      int g, const float *gamma, const float *beta) {
    int c_per_group = c / g;
    int group_size = c_per_group * h * w;  /* 每个group中的元素个数 */

    for (int batch = 0; batch < n; batch++) {
        for (int group = 0; group < g; group++) {
            /* 计算这个group的均值和方差 */
            float sum_val = 0.0f;
            float sum_sq = 0.0f;

            /* 遍历该group中的所有元素 */
            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    for (int ww = 0; ww < w; ww++) {
                        int c_idx = group * c_per_group + cg;
                        /* 在NCHW格式中的索引 */
                        int idx = ((batch * c + c_idx) * h + hh) * w + ww;
                        sum_val += x[idx];
                    }
                }
            }

            float mean = sum_val / group_size;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    for (int ww = 0; ww < w; ww++) {
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + ww;
                        float diff = x[idx] - mean;
                        sum_sq += diff * diff;
                    }
                }
            }

            float variance = sum_sq / group_size;
            float std = sqrtf(variance + EPSILON);
            float inv_std = 1.0f / std;

            /* 归一化、缩放、平移 */
            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    for (int ww = 0; ww < w; ww++) {
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + ww;
                        float x_norm = (x[idx] - mean) * inv_std;
                        y[idx] = gamma[c_idx] * x_norm + beta[c_idx];
                    }
                }
            }
        }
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

void print_tensor_slice(const float *t, int c, int h, int w, const char *name) {
    printf("%s (first channel): [", name);
    for (int i = 0; i < (h * w < 10 ? h * w : 10); i++) {
        printf("%.4f ", t[i]);
    }
    if (h * w > 10) printf("... ");
    printf("]\n");
}

int main() {
    printf("========== GroupNorm Implementation Test ==========\n\n");

    /* 定义测试配置：(N, C, H, W, G) */
    int configs[][5] = {
        {1, 6, 3, 3, 2},      /* N=1, C=6, H=W=3, G=2 */
        {2, 12, 4, 4, 4},     /* N=2, C=12, H=W=4, G=4 */
        {4, 32, 8, 8, 4},     /* N=4, C=32, H=W=8, G=4 */
        {2, 64, 16, 16, 8},   /* N=2, C=64, H=W=16, G=8 */
        {1, 128, 32, 32, 16}  /* N=1, C=128, H=W=32, G=16 */
    };
    int num_configs = sizeof(configs) / sizeof(configs[0]);

    double total_time = 0.0;

    for (int cfg = 0; cfg < num_configs; cfg++) {
        int n = configs[cfg][0];
        int c = configs[cfg][1];
        int h = configs[cfg][2];
        int w = configs[cfg][3];
        int g = configs[cfg][4];

        int total_size = n * c * h * w;

        /* 分配内存 */
        float *x = (float *)malloc(total_size * sizeof(float));
        float *y_scalar = (float *)malloc(total_size * sizeof(float));
        float *gamma = (float *)malloc(c * sizeof(float));
        float *beta = (float *)malloc(c * sizeof(float));

        /* 初始化数据 */
        srand(42);
        for (int i = 0; i < total_size; i++) {
            x[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;  /* [-1, 1] */
        }

        for (int i = 0; i < c; i++) {
            gamma[i] = 1.0f;
            beta[i] = 0.5f;
        }

        /* 标量实现测试 */
        double time_start = get_time_ms();
        for (int iter = 0; iter < NUM_ITERATIONS; iter++) {
            scalar_group_norm(x, y_scalar, n, c, h, w, g, gamma, beta);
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
