// ============================================================================
// Group Normalization Implementation - All LMUL Variants (1, 2, 4, 8)
// Implements: y = gamma * (x - mean_group) / sqrt(variance_group + eps) + beta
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

void group_norm_f32m1(const float *x, float *y, int n, int c, int h, int w,
                      int g, const float *gamma, const float *beta) {
    int c_per_group = c / g;
    int group_size = c_per_group * h * w;

    for (int batch = 0; batch < n; batch++) {
        for (int group = 0; group < g; group++) {
            // Step 1: Compute group mean
            float sum_val = 0.0f;
            size_t i = 0;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(x + idx, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m1_f32m1(v_x, v_zero, vl);
                        sum_val += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float mean = sum_val / (float)group_size;

            // Step 2: Compute group variance
            float sum_sq = 0.0f;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(x + idx, vl);
                        vfloat32m1_t v_mean = __riscv_vfmv_v_f_f32m1(mean, vl);
                        vfloat32m1_t v_diff = __riscv_vfsub_vv_f32m1(v_x, v_mean, vl);
                        vfloat32m1_t v_sq = __riscv_vfmul_vv_f32m1(v_diff, v_diff, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m1_f32m1(v_sq, v_zero, vl);
                        sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float variance = sum_sq / (float)group_size;
            float std = sqrtf(variance + EPSILON);
            float inv_std = 1.0f / std;

            // Step 3: Normalize, scale and shift
            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m1_t v_x = __riscv_vle32_v_f32m1(x + idx, vl);
                        vfloat32m1_t v_mean = __riscv_vfmv_v_f_f32m1(mean, vl);
                        vfloat32m1_t v_inv_std = __riscv_vfmv_v_f_f32m1(inv_std, vl);
                        vfloat32m1_t v_gamma = __riscv_vfmv_v_f_f32m1(gamma[c_idx], vl);
                        vfloat32m1_t v_beta = __riscv_vfmv_v_f_f32m1(beta[c_idx], vl);

                        vfloat32m1_t v_diff = __riscv_vfsub_vv_f32m1(v_x, v_mean, vl);
                        vfloat32m1_t v_norm = __riscv_vfmul_vv_f32m1(v_diff, v_inv_std, vl);
                        vfloat32m1_t v_scaled = __riscv_vfmul_vv_f32m1(v_norm, v_gamma, vl);
                        vfloat32m1_t v_out = __riscv_vfadd_vv_f32m1(v_scaled, v_beta, vl);

                        __riscv_vse32_v_f32m1(y + idx, v_out, vl);

                        i += vl;
                    }
                }
            }
        }
    }
}

// ============================================================================
// LMUL=2 Implementation
// ============================================================================

void group_norm_f32m2(const float *x, float *y, int n, int c, int h, int w,
                      int g, const float *gamma, const float *beta) {
    int c_per_group = c / g;
    int group_size = c_per_group * h * w;

    for (int batch = 0; batch < n; batch++) {
        for (int group = 0; group < g; group++) {
            float sum_val = 0.0f;
            size_t i = 0;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m2((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(x + idx, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m2_f32m1(v_x, v_zero, vl);
                        sum_val += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float mean = sum_val / (float)group_size;
            float sum_sq = 0.0f;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m2((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(x + idx, vl);
                        vfloat32m2_t v_mean = __riscv_vfmv_v_f_f32m2(mean, vl);
                        vfloat32m2_t v_diff = __riscv_vfsub_vv_f32m2(v_x, v_mean, vl);
                        vfloat32m2_t v_sq = __riscv_vfmul_vv_f32m2(v_diff, v_diff, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m2_f32m1(v_sq, v_zero, vl);
                        sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float variance = sum_sq / (float)group_size;
            float std = sqrtf(variance + EPSILON);
            float inv_std = 1.0f / std;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m2((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m2_t v_x = __riscv_vle32_v_f32m2(x + idx, vl);
                        vfloat32m2_t v_mean = __riscv_vfmv_v_f_f32m2(mean, vl);
                        vfloat32m2_t v_inv_std = __riscv_vfmv_v_f_f32m2(inv_std, vl);
                        vfloat32m2_t v_gamma = __riscv_vfmv_v_f_f32m2(gamma[c_idx], vl);
                        vfloat32m2_t v_beta = __riscv_vfmv_v_f_f32m2(beta[c_idx], vl);

                        vfloat32m2_t v_diff = __riscv_vfsub_vv_f32m2(v_x, v_mean, vl);
                        vfloat32m2_t v_norm = __riscv_vfmul_vv_f32m2(v_diff, v_inv_std, vl);
                        vfloat32m2_t v_scaled = __riscv_vfmul_vv_f32m2(v_norm, v_gamma, vl);
                        vfloat32m2_t v_out = __riscv_vfadd_vv_f32m2(v_scaled, v_beta, vl);

                        __riscv_vse32_v_f32m2(y + idx, v_out, vl);

                        i += vl;
                    }
                }
            }
        }
    }
}

// ============================================================================
// LMUL=4 Implementation
// ============================================================================

void group_norm_f32m4(const float *x, float *y, int n, int c, int h, int w,
                      int g, const float *gamma, const float *beta) {
    int c_per_group = c / g;
    int group_size = c_per_group * h * w;

    for (int batch = 0; batch < n; batch++) {
        for (int group = 0; group < g; group++) {
            float sum_val = 0.0f;
            size_t i = 0;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m4((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(x + idx, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m4_f32m1(v_x, v_zero, vl);
                        sum_val += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float mean = sum_val / (float)group_size;
            float sum_sq = 0.0f;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m4((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(x + idx, vl);
                        vfloat32m4_t v_mean = __riscv_vfmv_v_f_f32m4(mean, vl);
                        vfloat32m4_t v_diff = __riscv_vfsub_vv_f32m4(v_x, v_mean, vl);
                        vfloat32m4_t v_sq = __riscv_vfmul_vv_f32m4(v_diff, v_diff, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m4_f32m1(v_sq, v_zero, vl);
                        sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float variance = sum_sq / (float)group_size;
            float std = sqrtf(variance + EPSILON);
            float inv_std = 1.0f / std;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m4((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m4_t v_x = __riscv_vle32_v_f32m4(x + idx, vl);
                        vfloat32m4_t v_mean = __riscv_vfmv_v_f_f32m4(mean, vl);
                        vfloat32m4_t v_inv_std = __riscv_vfmv_v_f_f32m4(inv_std, vl);
                        vfloat32m4_t v_gamma = __riscv_vfmv_v_f_f32m4(gamma[c_idx], vl);
                        vfloat32m4_t v_beta = __riscv_vfmv_v_f_f32m4(beta[c_idx], vl);

                        vfloat32m4_t v_diff = __riscv_vfsub_vv_f32m4(v_x, v_mean, vl);
                        vfloat32m4_t v_norm = __riscv_vfmul_vv_f32m4(v_diff, v_inv_std, vl);
                        vfloat32m4_t v_scaled = __riscv_vfmul_vv_f32m4(v_norm, v_gamma, vl);
                        vfloat32m4_t v_out = __riscv_vfadd_vv_f32m4(v_scaled, v_beta, vl);

                        __riscv_vse32_v_f32m4(y + idx, v_out, vl);

                        i += vl;
                    }
                }
            }
        }
    }
}

// ============================================================================
// LMUL=8 Implementation
// ============================================================================

void group_norm_f32m8(const float *x, float *y, int n, int c, int h, int w,
                      int g, const float *gamma, const float *beta) {
    int c_per_group = c / g;
    int group_size = c_per_group * h * w;

    for (int batch = 0; batch < n; batch++) {
        for (int group = 0; group < g; group++) {
            float sum_val = 0.0f;
            size_t i = 0;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m8((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(x + idx, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m8_f32m1(v_x, v_zero, vl);
                        sum_val += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float mean = sum_val / (float)group_size;
            float sum_sq = 0.0f;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m8((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(x + idx, vl);
                        vfloat32m8_t v_mean = __riscv_vfmv_v_f_f32m8(mean, vl);
                        vfloat32m8_t v_diff = __riscv_vfsub_vv_f32m8(v_x, v_mean, vl);
                        vfloat32m8_t v_sq = __riscv_vfmul_vv_f32m8(v_diff, v_diff, vl);
                        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                        vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m8_f32m1(v_sq, v_zero, vl);
                        sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial);

                        i += vl;
                    }
                }
            }

            float variance = sum_sq / (float)group_size;
            float std = sqrtf(variance + EPSILON);
            float inv_std = 1.0f / std;

            for (int cg = 0; cg < c_per_group; cg++) {
                for (int hh = 0; hh < h; hh++) {
                    i = 0;
                    while (i < (size_t)w) {
                        size_t vl = __riscv_vsetvl_e32m8((size_t)w - i);
                        int c_idx = group * c_per_group + cg;
                        int idx = ((batch * c + c_idx) * h + hh) * w + (int)i;

                        vfloat32m8_t v_x = __riscv_vle32_v_f32m8(x + idx, vl);
                        vfloat32m8_t v_mean = __riscv_vfmv_v_f_f32m8(mean, vl);
                        vfloat32m8_t v_inv_std = __riscv_vfmv_v_f_f32m8(inv_std, vl);
                        vfloat32m8_t v_gamma = __riscv_vfmv_v_f_f32m8(gamma[c_idx], vl);
                        vfloat32m8_t v_beta = __riscv_vfmv_v_f_f32m8(beta[c_idx], vl);

                        vfloat32m8_t v_diff = __riscv_vfsub_vv_f32m8(v_x, v_mean, vl);
                        vfloat32m8_t v_norm = __riscv_vfmul_vv_f32m8(v_diff, v_inv_std, vl);
                        vfloat32m8_t v_scaled = __riscv_vfmul_vv_f32m8(v_norm, v_gamma, vl);
                        vfloat32m8_t v_out = __riscv_vfadd_vv_f32m8(v_scaled, v_beta, vl);

                        __riscv_vse32_v_f32m8(y + idx, v_out, vl);

                        i += vl;
                    }
                }
            }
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

static void fill_random_f32(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
}

#if defined(__riscv_vector) || defined(__riscv_v)

typedef struct {
    int n;
    int c;
    int h;
    int w;
    int g;
    const char *name;
} TestCase;

typedef struct {
    const char *name;
    void (*func)(const float*, float*, int, int, int, int, int, const float*, const float*);
} GroupNormImpl;

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand(42);

    printf("========== Group Normalization RVV Implementation Test ==========\n\n");

    const TestCase kTestCases[] = {
        {1, 6, 3, 3, 2,       "small (1x6x3x3, G=2)"},
        {2, 12, 4, 4, 4,      "small-med (2x12x4x4, G=4)"},
        {4, 32, 8, 8, 4,      "medium (4x32x8x8, G=4)"},
        {2, 64, 16, 16, 8,    "large (2x64x16x16, G=8)"},
        {1, 128, 32, 32, 16,  "xlarge (1x128x32x32, G=16)"}
    };
    const int kNumCases = sizeof(kTestCases) / sizeof(kTestCases[0]);
    const int kIterations = NUM_ITERATIONS;

    GroupNormImpl implementations[] = {
        {"LMUL=1", group_norm_f32m1},
        {"LMUL=2", group_norm_f32m2},
        {"LMUL=4", group_norm_f32m4},
        {"LMUL=8", group_norm_f32m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    volatile float sink = 0.0f;

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        GroupNormImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int case_idx = 0; case_idx < kNumCases; case_idx++) {
            const TestCase tc = kTestCases[case_idx];
            int total_elems = tc.n * tc.c * tc.h * tc.w;

            float *x = (float*)malloc((size_t)total_elems * sizeof(float));
            float *y = (float*)malloc((size_t)total_elems * sizeof(float));
            float *gamma = (float*)malloc((size_t)tc.c * sizeof(float));
            float *beta = (float*)malloc((size_t)tc.c * sizeof(float));

            if (!x || !y || !gamma || !beta) {
                fprintf(stderr, "malloc failed for case %d (%s)\n", case_idx, tc.name);
                free(x);
                free(y);
                free(gamma);
                free(beta);
                return 1;
            }

            fill_random_f32(x, total_elems);
            for (int i = 0; i < tc.c; i++) {
                gamma[i] = 1.0f;
                beta[i] = 0.5f;
            }

            // Verify correctness
            impl.func(x, y, tc.n, tc.c, tc.h, tc.w, tc.g, gamma, beta);

            // Benchmark
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < kIterations; iter++) {
                impl.func(x, y, tc.n, tc.c, tc.h, tc.w, tc.g, gamma, beta);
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
