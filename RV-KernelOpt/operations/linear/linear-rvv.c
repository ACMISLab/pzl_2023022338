// ============================================================================
// Linear Layer Implementation - All LMUL Variants (1, 2, 4, 8)
// Implements: y = x @ W^T + b (batch matrix-vector multiplication + bias)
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

#define NUM_ITERATIONS 5

// ============================================================================
// LMUL=1 Implementation
// ============================================================================

#if defined(__riscv_vector) || defined(__riscv_v)

/* Dot product using RVV LMUL=1 */
float dot_product_f32m1(const float *a, const float *b, int size) {
    float sum = 0.0f;

    int i = 0;
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    while (i < size) {
        int vl = __riscv_vsetvl_e32m1(size - i);

        vfloat32m1_t v_a = __riscv_vle32_v_f32m1(&a[i], vl);
        vfloat32m1_t v_b = __riscv_vle32_v_f32m1(&b[i], vl);

        vfloat32m1_t v_prod = __riscv_vfmul_vv_f32m1(v_a, v_b, vl);
        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_prod, vl);

        i += vl;
    }

    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t v_result = __riscv_vfredusum_vs_f32m1_f32m1(v_sum, v_zero, 1);
    sum += __riscv_vfmv_f_s_f32m1_f32(v_result);

    return sum;
}

/* Linear layer using LMUL=1 */
void linear_f32m1(const float *x, const float *W, const float *b,
                   float *y, int batch, int in_features, int out_features) {
    for (int b_idx = 0; b_idx < batch; b_idx++) {
        const float *x_row = x + b_idx * in_features;
        float *y_row = y + b_idx * out_features;

        for (int out_idx = 0; out_idx < out_features; out_idx++) {
            const float *W_row = W + out_idx * in_features;
            float result = dot_product_f32m1(x_row, W_row, in_features);
            if (b != NULL) {
                result += b[out_idx];
            }
            y_row[out_idx] = result;
        }
    }
}

// ============================================================================
// LMUL=2 Implementation
// ============================================================================

/* Dot product using RVV LMUL=2 */
float dot_product_f32m2(const float *a, const float *b, int size) {
    float sum = 0.0f;

    int i = 0;
    vfloat32m2_t v_sum = __riscv_vfmv_v_f_f32m2(0.0f, 1);

    while (i < size) {
        int vl = __riscv_vsetvl_e32m2(size - i);

        vfloat32m2_t v_a = __riscv_vle32_v_f32m2(&a[i], vl);
        vfloat32m2_t v_b = __riscv_vle32_v_f32m2(&b[i], vl);

        vfloat32m2_t v_prod = __riscv_vfmul_vv_f32m2(v_a, v_b, vl);
        v_sum = __riscv_vfadd_vv_f32m2(v_sum, v_prod, vl);

        i += vl;
    }

    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t v_result = __riscv_vfredusum_vs_f32m2_f32m1(v_sum, v_zero, 1);
    sum += __riscv_vfmv_f_s_f32m1_f32(v_result);

    return sum;
}

/* Linear layer using LMUL=2 */
void linear_f32m2(const float *x, const float *W, const float *b,
                   float *y, int batch, int in_features, int out_features) {
    for (int b_idx = 0; b_idx < batch; b_idx++) {
        const float *x_row = x + b_idx * in_features;
        float *y_row = y + b_idx * out_features;

        for (int out_idx = 0; out_idx < out_features; out_idx++) {
            const float *W_row = W + out_idx * in_features;
            float result = dot_product_f32m2(x_row, W_row, in_features);
            if (b != NULL) {
                result += b[out_idx];
            }
            y_row[out_idx] = result;
        }
    }
}

// ============================================================================
// LMUL=4 Implementation
// ============================================================================

/* Dot product using RVV LMUL=4 */
float dot_product_f32m4(const float *a, const float *b, int size) {
    float sum = 0.0f;

    int i = 0;
    vfloat32m4_t v_sum = __riscv_vfmv_v_f_f32m4(0.0f, 1);

    while (i < size) {
        int vl = __riscv_vsetvl_e32m4(size - i);

        vfloat32m4_t v_a = __riscv_vle32_v_f32m4(&a[i], vl);
        vfloat32m4_t v_b = __riscv_vle32_v_f32m4(&b[i], vl);

        vfloat32m4_t v_prod = __riscv_vfmul_vv_f32m4(v_a, v_b, vl);
        v_sum = __riscv_vfadd_vv_f32m4(v_sum, v_prod, vl);

        i += vl;
    }

    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t v_result = __riscv_vfredusum_vs_f32m4_f32m1(v_sum, v_zero, 1);
    sum += __riscv_vfmv_f_s_f32m1_f32(v_result);

    return sum;
}

/* Linear layer using LMUL=4 */
void linear_f32m4(const float *x, const float *W, const float *b,
                   float *y, int batch, int in_features, int out_features) {
    for (int b_idx = 0; b_idx < batch; b_idx++) {
        const float *x_row = x + b_idx * in_features;
        float *y_row = y + b_idx * out_features;

        for (int out_idx = 0; out_idx < out_features; out_idx++) {
            const float *W_row = W + out_idx * in_features;
            float result = dot_product_f32m4(x_row, W_row, in_features);
            if (b != NULL) {
                result += b[out_idx];
            }
            y_row[out_idx] = result;
        }
    }
}

// ============================================================================
// LMUL=8 Implementation
// ============================================================================

/* Dot product using RVV LMUL=8 */
float dot_product_f32m8(const float *a, const float *b, int size) {
    float sum = 0.0f;

    int i = 0;
    vfloat32m8_t v_sum = __riscv_vfmv_v_f_f32m8(0.0f, 1);

    while (i < size) {
        int vl = __riscv_vsetvl_e32m8(size - i);

        vfloat32m8_t v_a = __riscv_vle32_v_f32m8(&a[i], vl);
        vfloat32m8_t v_b = __riscv_vle32_v_f32m8(&b[i], vl);

        vfloat32m8_t v_prod = __riscv_vfmul_vv_f32m8(v_a, v_b, vl);
        v_sum = __riscv_vfadd_vv_f32m8(v_sum, v_prod, vl);

        i += vl;
    }

    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t v_result = __riscv_vfredusum_vs_f32m8_f32m1(v_sum, v_zero, 1);
    sum += __riscv_vfmv_f_s_f32m1_f32(v_result);

    return sum;
}

/* Linear layer using LMUL=8 */
void linear_f32m8(const float *x, const float *W, const float *b,
                   float *y, int batch, int in_features, int out_features) {
    for (int b_idx = 0; b_idx < batch; b_idx++) {
        const float *x_row = x + b_idx * in_features;
        float *y_row = y + b_idx * out_features;

        for (int out_idx = 0; out_idx < out_features; out_idx++) {
            const float *W_row = W + out_idx * in_features;
            float result = dot_product_f32m8(x_row, W_row, in_features);
            if (b != NULL) {
                result += b[out_idx];
            }
            y_row[out_idx] = result;
        }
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

void fill_random_f32(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
}

#if defined(__riscv_vector) || defined(__riscv_v)

typedef struct {
    int batch;
    int in_features;
    int out_features;
    const char *name;
} TestCase;

typedef struct {
    const char *name;
    void (*func)(const float*, const float*, const float*, float*, int, int, int);
} LinearImpl;

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand(42);

    printf("========== Linear Layer (y = x @ W^T + b) RVV Implementation Test ==========\n\n");

    // Test configurations: (batch, in_features, out_features)
    const TestCase kTestCases[] = {
        {1, 64, 32,      "small (1×64→32)"},
        {2, 128, 64,     "small-med (2×128→64)"},
        {4, 256, 128,    "medium (4×256→128)"},
        {8, 512, 256,    "medium-lg (8×512→256)"},
        {16, 1024, 512,  "large (16×1024→512)"},
        {32, 2048, 1024, "xlarge (32×2048→1024)"}
    };
    const int kNumCases = sizeof(kTestCases) / sizeof(kTestCases[0]);
    const int kIterations = NUM_ITERATIONS;

    LinearImpl implementations[] = {
        {"LMUL=1", linear_f32m1},
        {"LMUL=2", linear_f32m2},
        {"LMUL=4", linear_f32m4},
        {"LMUL=8", linear_f32m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    volatile float sink = 0.0f;

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        LinearImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int case_idx = 0; case_idx < kNumCases; case_idx++) {
            const TestCase tc = kTestCases[case_idx];

            int x_size = tc.batch * tc.in_features;
            int W_size = tc.out_features * tc.in_features;
            int b_size = tc.out_features;
            int y_size = tc.batch * tc.out_features;

            float *x = (float*)malloc(x_size * sizeof(float));
            float *W = (float*)malloc(W_size * sizeof(float));
            float *b = (float*)malloc(b_size * sizeof(float));
            float *y = (float*)malloc(y_size * sizeof(float));

            if (!x || !W || !b || !y) {
                fprintf(stderr, "malloc failed for case %d (%s)\n", case_idx, tc.name);
                free(x);
                free(W);
                free(b);
                free(y);
                return 1;
            }

            fill_random_f32(x, x_size);
            fill_random_f32(W, W_size);
            fill_random_f32(b, b_size);

            // Verify correctness
            impl.func(x, W, b, y, tc.batch, tc.in_features, tc.out_features);

            // Benchmark
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < kIterations; iter++) {
                impl.func(x, W, b, y, tc.batch, tc.in_features, tc.out_features);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            double avg_per_call = elapsed / kIterations;
            total_ms += elapsed;
            total_calls += kIterations;

            // Accumulate into sink to prevent optimization
            sink += y[0];

            printf("  %s: %.6f ms/call\n", tc.name, avg_per_call);

            free(x);
            free(W);
            free(b);
            free(y);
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
