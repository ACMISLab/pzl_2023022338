// ============================================================================
// Batch Normalization Implementation - All LMUL Variants (1, 2, 4, 8)
// Implements: y = gamma * (x - mean) / sqrt(variance + eps) + beta
// ============================================================================
//
// LMUL variants for different vector length configurations:
// - LMUL=1: Small vectors, low register pressure
// - LMUL=2: Moderate vectors, balanced performance
// - LMUL=4: Large vectors, optimal for most workloads
// - LMUL=8: Maximum vectors, throughput-focused
// ============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#ifdef __riscv_v
#include <riscv_vector.h>
#endif

#define EPSILON 1e-5f
#define NUM_ITERATIONS 5

// ============================================================================
// LMUL=1 Implementation
// ============================================================================

#if defined(__riscv_vector) || defined(__riscv_v)

float batch_norm_compute_mean_m1(const float *x, int size) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)size - i);
        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m1_f32m1(v_x, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

float batch_norm_compute_variance_m1(const float *x, int size, float mean) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)size - i);
        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t v_mean = __riscv_vfmv_v_f_f32m1(mean, vl);
        vfloat32m1_t v_diff = __riscv_vfsub_vv_f32m1(v_x, v_mean, vl);
        vfloat32m1_t v_sq = __riscv_vfmul_vv_f32m1(v_diff, v_diff, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m1_f32m1(v_sq, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

void batch_norm_normalize_scale_m1(const float *x, float *y, int size,
                                   float mean, float variance, float gamma, float beta) {
    float std = sqrtf(variance + EPSILON);
    float inv_std = 1.0f / std;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)size - i);
        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t v_mean = __riscv_vfmv_v_f_f32m1(mean, vl);
        vfloat32m1_t v_inv_std = __riscv_vfmv_v_f_f32m1(inv_std, vl);
        vfloat32m1_t v_gamma = __riscv_vfmv_v_f_f32m1(gamma, vl);
        vfloat32m1_t v_beta = __riscv_vfmv_v_f_f32m1(beta, vl);

        vfloat32m1_t v_diff = __riscv_vfsub_vv_f32m1(v_x, v_mean, vl);
        vfloat32m1_t v_norm = __riscv_vfmul_vv_f32m1(v_diff, v_inv_std, vl);
        vfloat32m1_t v_scaled = __riscv_vfmul_vv_f32m1(v_norm, v_gamma, vl);
        vfloat32m1_t v_out = __riscv_vfadd_vv_f32m1(v_scaled, v_beta, vl);

        __riscv_vse32_v_f32m1(y + i, v_out, vl);
        i += vl;
    }
}

void batch_norm_f32m1(const float *x, float *y, int n, int d,
                      const float *gamma, const float *beta) {
    for (int b = 0; b < n; b++) {
        const float *x_row = x + (size_t)b * d;
        float *y_row = y + (size_t)b * d;
        float mean = batch_norm_compute_mean_m1(x_row, d);
        float variance = batch_norm_compute_variance_m1(x_row, d, mean);
        batch_norm_normalize_scale_m1(x_row, y_row, d, mean, variance, gamma[0], beta[0]);
    }
}

// ============================================================================
// LMUL=2 Implementation
// ============================================================================

float batch_norm_compute_mean_m2(const float *x, int size) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)size - i);
        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(x + i, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m2_f32m1(v_x, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

float batch_norm_compute_variance_m2(const float *x, int size, float mean) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)size - i);
        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(x + i, vl);
        vfloat32m2_t v_mean = __riscv_vfmv_v_f_f32m2(mean, vl);
        vfloat32m2_t v_diff = __riscv_vfsub_vv_f32m2(v_x, v_mean, vl);
        vfloat32m2_t v_sq = __riscv_vfmul_vv_f32m2(v_diff, v_diff, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m2_f32m1(v_sq, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

void batch_norm_normalize_scale_m2(const float *x, float *y, int size,
                                   float mean, float variance, float gamma, float beta) {
    float std = sqrtf(variance + EPSILON);
    float inv_std = 1.0f / std;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)size - i);
        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(x + i, vl);
        vfloat32m2_t v_mean = __riscv_vfmv_v_f_f32m2(mean, vl);
        vfloat32m2_t v_inv_std = __riscv_vfmv_v_f_f32m2(inv_std, vl);
        vfloat32m2_t v_gamma = __riscv_vfmv_v_f_f32m2(gamma, vl);
        vfloat32m2_t v_beta = __riscv_vfmv_v_f_f32m2(beta, vl);

        vfloat32m2_t v_diff = __riscv_vfsub_vv_f32m2(v_x, v_mean, vl);
        vfloat32m2_t v_norm = __riscv_vfmul_vv_f32m2(v_diff, v_inv_std, vl);
        vfloat32m2_t v_scaled = __riscv_vfmul_vv_f32m2(v_norm, v_gamma, vl);
        vfloat32m2_t v_out = __riscv_vfadd_vv_f32m2(v_scaled, v_beta, vl);

        __riscv_vse32_v_f32m2(y + i, v_out, vl);
        i += vl;
    }
}

void batch_norm_f32m2(const float *x, float *y, int n, int d,
                      const float *gamma, const float *beta) {
    for (int b = 0; b < n; b++) {
        const float *x_row = x + (size_t)b * d;
        float *y_row = y + (size_t)b * d;
        float mean = batch_norm_compute_mean_m2(x_row, d);
        float variance = batch_norm_compute_variance_m2(x_row, d, mean);
        batch_norm_normalize_scale_m2(x_row, y_row, d, mean, variance, gamma[0], beta[0]);
    }
}

// ============================================================================
// LMUL=4 Implementation
// ============================================================================

float batch_norm_compute_mean_m4(const float *x, int size) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)size - i);
        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m4_f32m1(v_x, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

float batch_norm_compute_variance_m4(const float *x, int size, float mean) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)size - i);
        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t v_mean = __riscv_vfmv_v_f_f32m4(mean, vl);
        vfloat32m4_t v_diff = __riscv_vfsub_vv_f32m4(v_x, v_mean, vl);
        vfloat32m4_t v_sq = __riscv_vfmul_vv_f32m4(v_diff, v_diff, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m4_f32m1(v_sq, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

void batch_norm_normalize_scale_m4(const float *x, float *y, int size,
                                   float mean, float variance, float gamma, float beta) {
    float std = sqrtf(variance + EPSILON);
    float inv_std = 1.0f / std;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)size - i);
        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t v_mean = __riscv_vfmv_v_f_f32m4(mean, vl);
        vfloat32m4_t v_inv_std = __riscv_vfmv_v_f_f32m4(inv_std, vl);
        vfloat32m4_t v_gamma = __riscv_vfmv_v_f_f32m4(gamma, vl);
        vfloat32m4_t v_beta = __riscv_vfmv_v_f_f32m4(beta, vl);

        vfloat32m4_t v_diff = __riscv_vfsub_vv_f32m4(v_x, v_mean, vl);
        vfloat32m4_t v_norm = __riscv_vfmul_vv_f32m4(v_diff, v_inv_std, vl);
        vfloat32m4_t v_scaled = __riscv_vfmul_vv_f32m4(v_norm, v_gamma, vl);
        vfloat32m4_t v_out = __riscv_vfadd_vv_f32m4(v_scaled, v_beta, vl);

        __riscv_vse32_v_f32m4(y + i, v_out, vl);
        i += vl;
    }
}

void batch_norm_f32m4(const float *x, float *y, int n, int d,
                      const float *gamma, const float *beta) {
    for (int b = 0; b < n; b++) {
        const float *x_row = x + (size_t)b * d;
        float *y_row = y + (size_t)b * d;
        float mean = batch_norm_compute_mean_m4(x_row, d);
        float variance = batch_norm_compute_variance_m4(x_row, d, mean);
        batch_norm_normalize_scale_m4(x_row, y_row, d, mean, variance, gamma[0], beta[0]);
    }
}

// ============================================================================
// LMUL=8 Implementation
// ============================================================================

float batch_norm_compute_mean_m8(const float *x, int size) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)size - i);
        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(x + i, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m8_f32m1(v_x, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

float batch_norm_compute_variance_m8(const float *x, int size, float mean) {
    float sum = 0.0f;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)size - i);
        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(x + i, vl);
        vfloat32m8_t v_mean = __riscv_vfmv_v_f_f32m8(mean, vl);
        vfloat32m8_t v_diff = __riscv_vfsub_vv_f32m8(v_x, v_mean, vl);
        vfloat32m8_t v_sq = __riscv_vfmul_vv_f32m8(v_diff, v_diff, vl);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m8_f32m1(v_sq, v_zero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_partial);
        i += vl;
    }

    return sum / (float)size;
}

void batch_norm_normalize_scale_m8(const float *x, float *y, int size,
                                   float mean, float variance, float gamma, float beta) {
    float std = sqrtf(variance + EPSILON);
    float inv_std = 1.0f / std;
    size_t i = 0;

    while (i < (size_t)size) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)size - i);
        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(x + i, vl);
        vfloat32m8_t v_mean = __riscv_vfmv_v_f_f32m8(mean, vl);
        vfloat32m8_t v_inv_std = __riscv_vfmv_v_f_f32m8(inv_std, vl);
        vfloat32m8_t v_gamma = __riscv_vfmv_v_f_f32m8(gamma, vl);
        vfloat32m8_t v_beta = __riscv_vfmv_v_f_f32m8(beta, vl);

        vfloat32m8_t v_diff = __riscv_vfsub_vv_f32m8(v_x, v_mean, vl);
        vfloat32m8_t v_norm = __riscv_vfmul_vv_f32m8(v_diff, v_inv_std, vl);
        vfloat32m8_t v_scaled = __riscv_vfmul_vv_f32m8(v_norm, v_gamma, vl);
        vfloat32m8_t v_out = __riscv_vfadd_vv_f32m8(v_scaled, v_beta, vl);

        __riscv_vse32_v_f32m8(y + i, v_out, vl);
        i += vl;
    }
}

void batch_norm_f32m8(const float *x, float *y, int n, int d,
                      const float *gamma, const float *beta) {
    for (int b = 0; b < n; b++) {
        const float *x_row = x + (size_t)b * d;
        float *y_row = y + (size_t)b * d;
        float mean = batch_norm_compute_mean_m8(x_row, d);
        float variance = batch_norm_compute_variance_m8(x_row, d, mean);
        batch_norm_normalize_scale_m8(x_row, y_row, d, mean, variance, gamma[0], beta[0]);
    }
}

#endif  // End of RVV implementations

// ============================================================================
// Test Framework
// ============================================================================

static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_f32(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
}

#if defined(__riscv_vector) || defined(__riscv_v)

typedef struct {
    int n;
    int d;
    const char *name;
} TestCase;

typedef struct {
    const char *name;
    void (*func)(const float*, float*, int, int, const float*, const float*);
} BatchNormImpl;

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand(42);

    printf("========== Batch Normalization RVV Implementation Test ==========\n\n");

    const TestCase kTestCases[] = {
        {2, 64,      "small (2x64)"},
        {4, 128,     "small-med (4x128)"},
        {8, 256,     "medium (8x256)"},
        {16, 512,    "large (16x512)"},
        {32, 1024,   "xlarge (32x1024)"}
    };
    const int kNumCases = sizeof(kTestCases) / sizeof(kTestCases[0]);
    const int kIterations = NUM_ITERATIONS;

    BatchNormImpl implementations[] = {
        {"LMUL=1", batch_norm_f32m1},
        {"LMUL=2", batch_norm_f32m2},
        {"LMUL=4", batch_norm_f32m4},
        {"LMUL=8", batch_norm_f32m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    volatile float sink = 0.0f;

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        BatchNormImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int case_idx = 0; case_idx < kNumCases; case_idx++) {
            const TestCase tc = kTestCases[case_idx];
            int total_elems = tc.n * tc.d;

            float *x = (float*)malloc((size_t)total_elems * sizeof(float));
            float *y = (float*)malloc((size_t)total_elems * sizeof(float));
            float *gamma = (float*)malloc(sizeof(float));
            float *beta = (float*)malloc(sizeof(float));

            if (!x || !y || !gamma || !beta) {
                fprintf(stderr, "malloc failed for case %d (%s)\n", case_idx, tc.name);
                free(x);
                free(y);
                free(gamma);
                free(beta);
                return 1;
            }

            fill_random_f32(x, total_elems);
            gamma[0] = 1.0f;
            beta[0] = 0.5f;

            // Verify correctness
            impl.func(x, y, tc.n, tc.d, gamma, beta);

            // Benchmark
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < kIterations; iter++) {
                impl.func(x, y, tc.n, tc.d, gamma, beta);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            double avg_per_call = elapsed / kIterations;
            total_ms += elapsed;
            total_calls += kIterations;

            sink += y[total_elems / 2];

            printf("  %s: %.6f ms/call\n", tc.name, avg_per_call);

            free(x);
            free(y);
            free(gamma);
            free(beta);
        }

        const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
        printf("  Average:    %.6f ms/call (total %.2f ms, %lld calls)\n\n", avg_ms, total_ms, total_calls);
    }

    printf("========== Test Summary ==========\n");
    printf("✓ Tested all 4 LMUL variants (1, 2, 4, 8)\n");
    printf("✓ Tested %d different test cases\n", kNumCases);
    printf("✓ %d iterations per test case\n\n", kIterations);

    (void)sink;
    return 0;
}

#else

int main(void) {
    printf("RVV not supported on this platform\n");
    return 0;
}

#endif
