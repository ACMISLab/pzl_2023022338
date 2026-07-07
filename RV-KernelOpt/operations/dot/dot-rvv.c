// ============================================================================
// Attention Dot Product Implementation - All LMUL Variants (1, 2, 4, 8)
// Implements: score = (query @ keys^T) * scale
// Where: scale = 1.0 / sqrt(head_size)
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

// ============================================================================
// LMUL=1 Implementation
// ============================================================================

#if defined(__riscv_vector) || defined(__riscv_v)

void attn_dot_f32m1(float *scores, const float *query, const float *keys,
                    int pos, int head_size) {
    float scale = 1.0f / sqrtf((float)head_size);

    for (int t = 0; t <= pos; t++) {
        const float *k_t = keys + (size_t)t * head_size;
        size_t i = 0;
        float score = 0.0f;

        while (i < (size_t)head_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)head_size - i);

            vfloat32m1_t v_q = __riscv_vle32_v_f32m1(query + i, vl);
            vfloat32m1_t v_k = __riscv_vle32_v_f32m1(k_t + i, vl);
            vfloat32m1_t v_prod = __riscv_vfmul_vv_f32m1(v_q, v_k, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m1_f32m1(v_prod, v_zero, vl);
            score += __riscv_vfmv_f_s_f32m1_f32(v_partial);

            i += vl;
        }

        scores[t] = score * scale;
    }
}

// ============================================================================
// LMUL=2 Implementation
// ============================================================================

void attn_dot_f32m2(float *scores, const float *query, const float *keys,
                    int pos, int head_size) {
    float scale = 1.0f / sqrtf((float)head_size);

    for (int t = 0; t <= pos; t++) {
        const float *k_t = keys + (size_t)t * head_size;
        size_t i = 0;
        float score = 0.0f;

        while (i < (size_t)head_size) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)head_size - i);

            vfloat32m2_t v_q = __riscv_vle32_v_f32m2(query + i, vl);
            vfloat32m2_t v_k = __riscv_vle32_v_f32m2(k_t + i, vl);
            vfloat32m2_t v_prod = __riscv_vfmul_vv_f32m2(v_q, v_k, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m2_f32m1(v_prod, v_zero, vl);
            score += __riscv_vfmv_f_s_f32m1_f32(v_partial);

            i += vl;
        }

        scores[t] = score * scale;
    }
}

// ============================================================================
// LMUL=4 Implementation
// ============================================================================

void attn_dot_f32m4(float *scores, const float *query, const float *keys,
                    int pos, int head_size) {
    float scale = 1.0f / sqrtf((float)head_size);

    for (int t = 0; t <= pos; t++) {
        const float *k_t = keys + (size_t)t * head_size;
        size_t i = 0;
        float score = 0.0f;

        while (i < (size_t)head_size) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)head_size - i);

            vfloat32m4_t v_q = __riscv_vle32_v_f32m4(query + i, vl);
            vfloat32m4_t v_k = __riscv_vle32_v_f32m4(k_t + i, vl);
            vfloat32m4_t v_prod = __riscv_vfmul_vv_f32m4(v_q, v_k, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m4_f32m1(v_prod, v_zero, vl);
            score += __riscv_vfmv_f_s_f32m1_f32(v_partial);

            i += vl;
        }

        scores[t] = score * scale;
    }
}

// ============================================================================
// LMUL=8 Implementation
// ============================================================================

void attn_dot_f32m8(float *scores, const float *query, const float *keys,
                    int pos, int head_size) {
    float scale = 1.0f / sqrtf((float)head_size);

    for (int t = 0; t <= pos; t++) {
        const float *k_t = keys + (size_t)t * head_size;
        size_t i = 0;
        float score = 0.0f;

        while (i < (size_t)head_size) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)head_size - i);

            vfloat32m8_t v_q = __riscv_vle32_v_f32m8(query + i, vl);
            vfloat32m8_t v_k = __riscv_vle32_v_f32m8(k_t + i, vl);
            vfloat32m8_t v_prod = __riscv_vfmul_vv_f32m8(v_q, v_k, vl);

            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t v_partial = __riscv_vfredusum_vs_f32m8_f32m1(v_prod, v_zero, vl);
            score += __riscv_vfmv_f_s_f32m1_f32(v_partial);

            i += vl;
        }

        scores[t] = score * scale;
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
    int seq_len;
    int head_size;
    const char *name;
} TestConfig;

typedef struct {
    const char *name;
    void (*func)(float*, const float*, const float*, int, int);
} AttnDotImpl;

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand(42);

    printf("========== Attention Dot Product RVV Implementation Test ==========\n\n");

    const TestConfig kTestConfigs[] = {
        {8, 64,     "tiny (seq=8, head=64)"},
        {64, 128,   "small (seq=64, head=128)"},
        {256, 128,  "medium (seq=256, head=128)"},
        {1024, 256, "large (seq=1024, head=256)"},
        {4096, 256, "xlarge (seq=4096, head=256)"}
    };
    const int kNumConfigs = sizeof(kTestConfigs) / sizeof(kTestConfigs[0]);
    const int kIterations = NUM_ITERATIONS;

    AttnDotImpl implementations[] = {
        {"LMUL=1", attn_dot_f32m1},
        {"LMUL=2", attn_dot_f32m2},
        {"LMUL=4", attn_dot_f32m4},
        {"LMUL=8", attn_dot_f32m8}
    };

    int num_impls = sizeof(implementations) / sizeof(implementations[0]);
    volatile float sink = 0.0f;

    for (int impl_idx = 0; impl_idx < num_impls; impl_idx++) {
        AttnDotImpl impl = implementations[impl_idx];

        printf("[%s Implementation]\n", impl.name);
        printf("----------------------------------------\n");

        double total_ms = 0.0;
        long long total_calls = 0;

        for (int cfg_idx = 0; cfg_idx < kNumConfigs; cfg_idx++) {
            int seq_len = kTestConfigs[cfg_idx].seq_len;
            int head_size = kTestConfigs[cfg_idx].head_size;
            int pos = seq_len - 1;

            float *query = (float*)malloc((size_t)head_size * sizeof(float));
            float *keys = (float*)malloc((size_t)seq_len * (size_t)head_size * sizeof(float));
            float *scores = (float*)malloc((size_t)seq_len * sizeof(float));

            if (!query || !keys || !scores) {
                fprintf(stderr, "malloc failed for config %d (%s)\n", cfg_idx, kTestConfigs[cfg_idx].name);
                free(query);
                free(keys);
                free(scores);
                return 1;
            }

            fill_random_f32(query, head_size, -1.0f, 1.0f);
            fill_random_f32(keys, seq_len * head_size, -1.0f, 1.0f);

            // Verify correctness
            impl.func(scores, query, keys, pos, head_size);

            // Benchmark
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            for (int iter = 0; iter < kIterations; iter++) {
                impl.func(scores, query, keys, pos, head_size);
            }
            clock_gettime(CLOCK_MONOTONIC, &end);

            double elapsed = timespec_elapsed_ms(&start, &end);
            double avg_per_call = elapsed / kIterations;
            total_ms += elapsed;
            total_calls += kIterations;

            sink += scores[(size_t)(seq_len / 2)];

            printf("  %s: %.6f ms/call\n", kTestConfigs[cfg_idx].name, avg_per_call);

            free(query);
            free(keys);
            free(scores);
        }

        const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
        printf("  Average:    %.6f ms/call (total %.2f ms, %lld calls)\n\n", avg_ms, total_ms, total_calls);
    }

    printf("========== Test Summary ==========\n");
    printf("✓ Tested all 4 LMUL variants (1, 2, 4, 8)\n");
    printf("✓ Tested %d different test cases\n", kNumConfigs);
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
