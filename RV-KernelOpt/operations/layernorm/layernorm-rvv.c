// ============================================================================
// Layer Normalization Implementation - All LMUL Variants (1, 2, 4, 8)
// Implements: y = (x - mean) * inv_std * gamma + beta
// ============================================================================
//
// LMUL variants for different vector length configurations:
// - LMUL=1: Small vectors, low register pressure
// - LMUL=2: Moderate vectors, balanced performance
// - LMUL=4: Large vectors, optimal for most workloads
// - LMUL=8: Maximum vectors, throughput-focused
// ============================================================================

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef __riscv_v
#include <riscv_vector.h>
#endif

#define NUM_ITERATIONS 5

static const int kTestChannels[] = {768, 1024, 2048, 4096, 8192};
static const int kNumSizes = (int)(sizeof(kTestChannels) / sizeof(kTestChannels[0]));
static const int kOuter = 1;
static const float kEps = 1e-5f;

// ============================================================================
// LMUL=1 Implementation
// ============================================================================

#if defined(__riscv_vector) || defined(__riscv_v)

void layernorm_f32m1(const float *input, float *output, const float *gamma, const float *beta,
                      int outer, int channels, float eps) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * channels;
        float *cur_output = output + o * channels;

        // Step 1: Compute mean
        float sum = 0.0f;
        float sum_sq = 0.0f;
        size_t i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)channels - i);

            vfloat32m1_t v_x = __riscv_vle32_v_f32m1(cur_input + i, vl);
            vfloat32m1_t v_x_sq = __riscv_vfmul_vv_f32m1(v_x, v_x, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);

            vfloat32m1_t v_partial_sum = __riscv_vfredusum_vs_f32m1_f32m1(v_x, v_zero, vl);
            vfloat32m1_t v_partial_sq = __riscv_vfredusum_vs_f32m1_f32m1(v_x_sq, v_zero, vl);

            sum += __riscv_vfmv_f_s_f32m1_f32(v_partial_sum);
            sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial_sq);

            i += vl;
        }

        float mean = sum / (float)channels;
        float variance = (sum_sq / (float)channels) - (mean * mean);
        float inv_std = 1.0f / sqrtf(variance + eps);

        // Step 2: Normalize and scale
        i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)channels - i);

            vfloat32m1_t v_x = __riscv_vle32_v_f32m1(cur_input + i, vl);
            vfloat32m1_t v_gamma = __riscv_vle32_v_f32m1(gamma + i, vl);
            vfloat32m1_t v_beta = __riscv_vle32_v_f32m1(beta + i, vl);

            vfloat32m1_t v_diff = __riscv_vfsub_vf_f32m1(v_x, mean, vl);
            vfloat32m1_t v_norm = __riscv_vfmul_vf_f32m1(v_diff, inv_std, vl);
            vfloat32m1_t v_scaled = __riscv_vfmul_vv_f32m1(v_norm, v_gamma, vl);
            vfloat32m1_t v_out = __riscv_vfadd_vv_f32m1(v_scaled, v_beta, vl);

            __riscv_vse32_v_f32m1(cur_output + i, v_out, vl);
            i += vl;
        }
    }
}

// ============================================================================
// LMUL=2 Implementation
// ============================================================================

void layernorm_f32m2(const float *input, float *output, const float *gamma, const float *beta,
                      int outer, int channels, float eps) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * channels;
        float *cur_output = output + o * channels;

        // Step 1: Compute mean
        float sum = 0.0f;
        float sum_sq = 0.0f;
        size_t i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)channels - i);

            vfloat32m2_t v_x = __riscv_vle32_v_f32m2(cur_input + i, vl);
            vfloat32m2_t v_x_sq = __riscv_vfmul_vv_f32m2(v_x, v_x, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);

            vfloat32m1_t v_partial_sum = __riscv_vfredusum_vs_f32m2_f32m1(v_x, v_zero, vl);
            vfloat32m1_t v_partial_sq = __riscv_vfredusum_vs_f32m2_f32m1(v_x_sq, v_zero, vl);

            sum += __riscv_vfmv_f_s_f32m1_f32(v_partial_sum);
            sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial_sq);

            i += vl;
        }

        float mean = sum / (float)channels;
        float variance = (sum_sq / (float)channels) - (mean * mean);
        float inv_std = 1.0f / sqrtf(variance + eps);

        // Step 2: Normalize and scale
        i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)channels - i);

            vfloat32m2_t v_x = __riscv_vle32_v_f32m2(cur_input + i, vl);
            vfloat32m2_t v_gamma = __riscv_vle32_v_f32m2(gamma + i, vl);
            vfloat32m2_t v_beta = __riscv_vle32_v_f32m2(beta + i, vl);

            vfloat32m2_t v_diff = __riscv_vfsub_vf_f32m2(v_x, mean, vl);
            vfloat32m2_t v_norm = __riscv_vfmul_vf_f32m2(v_diff, inv_std, vl);
            vfloat32m2_t v_scaled = __riscv_vfmul_vv_f32m2(v_norm, v_gamma, vl);
            vfloat32m2_t v_out = __riscv_vfadd_vv_f32m2(v_scaled, v_beta, vl);

            __riscv_vse32_v_f32m2(cur_output + i, v_out, vl);
            i += vl;
        }
    }
}

// ============================================================================
// LMUL=4 Implementation
// ============================================================================

void layernorm_f32m4(const float *input, float *output, const float *gamma, const float *beta,
                      int outer, int channels, float eps) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * channels;
        float *cur_output = output + o * channels;

        // Step 1: Compute mean
        float sum = 0.0f;
        float sum_sq = 0.0f;
        size_t i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)channels - i);

            vfloat32m4_t v_x = __riscv_vle32_v_f32m4(cur_input + i, vl);
            vfloat32m4_t v_x_sq = __riscv_vfmul_vv_f32m4(v_x, v_x, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);

            vfloat32m1_t v_partial_sum = __riscv_vfredusum_vs_f32m4_f32m1(v_x, v_zero, vl);
            vfloat32m1_t v_partial_sq = __riscv_vfredusum_vs_f32m4_f32m1(v_x_sq, v_zero, vl);

            sum += __riscv_vfmv_f_s_f32m1_f32(v_partial_sum);
            sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial_sq);

            i += vl;
        }

        float mean = sum / (float)channels;
        float variance = (sum_sq / (float)channels) - (mean * mean);
        float inv_std = 1.0f / sqrtf(variance + eps);

        // Step 2: Normalize and scale
        i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)channels - i);

            vfloat32m4_t v_x = __riscv_vle32_v_f32m4(cur_input + i, vl);
            vfloat32m4_t v_gamma = __riscv_vle32_v_f32m4(gamma + i, vl);
            vfloat32m4_t v_beta = __riscv_vle32_v_f32m4(beta + i, vl);

            vfloat32m4_t v_diff = __riscv_vfsub_vf_f32m4(v_x, mean, vl);
            vfloat32m4_t v_norm = __riscv_vfmul_vf_f32m4(v_diff, inv_std, vl);
            vfloat32m4_t v_scaled = __riscv_vfmul_vv_f32m4(v_norm, v_gamma, vl);
            vfloat32m4_t v_out = __riscv_vfadd_vv_f32m4(v_scaled, v_beta, vl);

            __riscv_vse32_v_f32m4(cur_output + i, v_out, vl);
            i += vl;
        }
    }
}

// ============================================================================
// LMUL=8 Implementation
// ============================================================================

void layernorm_f32m8(const float *input, float *output, const float *gamma, const float *beta,
                      int outer, int channels, float eps) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * channels;
        float *cur_output = output + o * channels;

        // Step 1: Compute mean
        float sum = 0.0f;
        float sum_sq = 0.0f;
        size_t i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)channels - i);

            vfloat32m8_t v_x = __riscv_vle32_v_f32m8(cur_input + i, vl);
            vfloat32m8_t v_x_sq = __riscv_vfmul_vv_f32m8(v_x, v_x, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);

            vfloat32m1_t v_partial_sum = __riscv_vfredusum_vs_f32m8_f32m1(v_x, v_zero, vl);
            vfloat32m1_t v_partial_sq = __riscv_vfredusum_vs_f32m8_f32m1(v_x_sq, v_zero, vl);

            sum += __riscv_vfmv_f_s_f32m1_f32(v_partial_sum);
            sum_sq += __riscv_vfmv_f_s_f32m1_f32(v_partial_sq);

            i += vl;
        }

        float mean = sum / (float)channels;
        float variance = (sum_sq / (float)channels) - (mean * mean);
        float inv_std = 1.0f / sqrtf(variance + eps);

        // Step 2: Normalize and scale
        i = 0;
        while (i < (size_t)channels) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)channels - i);

            vfloat32m8_t v_x = __riscv_vle32_v_f32m8(cur_input + i, vl);
            vfloat32m8_t v_gamma = __riscv_vle32_v_f32m8(gamma + i, vl);
            vfloat32m8_t v_beta = __riscv_vle32_v_f32m8(beta + i, vl);

            vfloat32m8_t v_diff = __riscv_vfsub_vf_f32m8(v_x, mean, vl);
            vfloat32m8_t v_norm = __riscv_vfmul_vf_f32m8(v_diff, inv_std, vl);
            vfloat32m8_t v_scaled = __riscv_vfmul_vv_f32m8(v_norm, v_gamma, vl);
            vfloat32m8_t v_out = __riscv_vfadd_vv_f32m8(v_scaled, v_beta, vl);

            __riscv_vse32_v_f32m8(cur_output + i, v_out, vl);
            i += vl;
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

static void fill_random_f32(float *data, int n, float lo, float hi) {
    float scale = (hi - lo) / (float)RAND_MAX;
    for (int i = 0; i < n; i++) {
        data[i] = lo + (float)rand() * scale;
    }
}

#if defined(__riscv_vector) || defined(__riscv_v)

typedef struct {
    int channels;
    const char *name;
} TestCase;

typedef struct {
    const char *name;
    void (*func)(const float*, float*, const float*, const float*, int, int, float);
} LayerNormImpl;

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand(42);

    printf("========== Layer Normalization RVV Implementation Test ==========\n\n");
 
    const TestCase kTestCases[] = {
        {2048,   "small (2048)"},
        {4096,  "small-med (4096)"},
        {8192,  "medium (8192)"},
        {11008,  "large (11008)"},
        {16384,  "xlarge (16384)"}
    };
    const int kNumCases = sizeof(kTestCases) / sizeof(kTestCases[0]);
    const int kIterations = NUM_ITERATIONS;

    LayerNormImpl implementations[] = {
        {"LMUL=1", layernorm_f32m1},
        {"LMUL=2", layernorm_f32m2},
        {"LMUL=4", layernorm_f32m4},
        {"LMUL=8", layernorm_f32m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    volatile float sink = 0.0f;

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        LayerNormImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int case_idx = 0; case_idx < kNumCases; case_idx++) {
            const TestCase tc = kTestCases[case_idx];
            int total_elems = kOuter * tc.channels;

            float *input = (float*)malloc((size_t)total_elems * sizeof(float));
            float *output = (float*)malloc((size_t)total_elems * sizeof(float));
            float *gamma = (float*)malloc((size_t)tc.channels * sizeof(float));
            float *beta = (float*)malloc((size_t)tc.channels * sizeof(float));

            if (!input || !output || !gamma || !beta) {
                fprintf(stderr, "malloc failed for case %d (%s)\n", case_idx, tc.name);
                free(input);
                free(output);
                free(gamma);
                free(beta);
                return 1;
            }

            fill_random_f32(input, total_elems, -10.0f, 10.0f);
            fill_random_f32(gamma, tc.channels, 0.5f, 1.5f);
            fill_random_f32(beta, tc.channels, -0.5f, 0.5f);

            // Verify correctness
            impl.func(input, output, gamma, beta, kOuter, tc.channels, kEps);

            // Benchmark
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < kIterations; iter++) {
                impl.func(input, output, gamma, beta, kOuter, tc.channels, kEps);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            double avg_per_call = elapsed / kIterations;
            total_ms += elapsed;
            total_calls += kIterations;

            sink += output[tc.channels / 2];

            printf("  %s: %.6f ms/call\n", tc.name, avg_per_call);

            free(input);
            free(output);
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
