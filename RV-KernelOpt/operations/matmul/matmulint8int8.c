#include <stdint.h>
#include <stddef.h>

void MatMulInt8Int8(uint8_t *a, uint8_t *b, int32_t *c, int n, int m, int k, int kstride) {
    int block = 0;
    for (; block < n; block++) {
        uint8_t *weightWalk = b;
        uint8_t *inputStart = a + block * m;

        for (int i = 0; i < k; i++) {
            int value = 0;
            uint8_t *inputWalk = inputStart;
            for (int j = 0; j < m; j++) {
                value += (int)(*(weightWalk++)) * (*(inputWalk++));
            }

            c[block * kstride + i] = value;
        }
    }
}

// ============================================================================
// Benchmark main (timing only)
// ============================================================================
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    int n;
    int m;
    int k;
    const char* name;
} TestCase;

static const TestCase kTestCases[] = {
    // Inference-like shapes (LLaMA-family):
    // m=input dim, k=output dim, n=batch(tokens).
    {1, 4096, 4096,  "q/attn proj (4096->4096)"},
    {1, 4096, 1024,  "k/v proj (4096->1024)"},
    {1, 4096, 11008, "ffn up (4096->11008)"},
    {1, 11008, 4096, "ffn down (11008->4096)"},
    {1, 4096, 32000, "lm head (4096->32000)"},

    // Multi-batch (n>1) cases.
    {4, 4096, 4096,  "q/attn proj, batch=4 (4096->4096)"},
    {8, 4096, 1024,  "k/v proj, batch=8 (4096->1024)"},
    {2, 4096, 11008, "ffn up, batch=2 (4096->11008)"},
};
static const int kNumCases = (int)(sizeof(kTestCases) / sizeof(kTestCases[0]));
static const int kIterations = 5;

static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_u8(uint8_t *data, size_t n) {
    for (size_t i = 0; i < n; i++) {
        data[i] = (uint8_t)(rand() & 0xFF);
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand((unsigned)time(NULL));

    double total_ms = 0.0;
    long long total_calls = 0;
    volatile int64_t sink = 0;

    for (int case_idx = 0; case_idx < kNumCases; case_idx++) {
        const TestCase tc = kTestCases[case_idx];
        const int kstride = tc.k;

        size_t a_size = (size_t)tc.n * (size_t)tc.m;
        size_t b_size = (size_t)tc.k * (size_t)tc.m;
        size_t c_size = (size_t)tc.n * (size_t)kstride;

        uint8_t *a = (uint8_t*)malloc(a_size);
        uint8_t *b = (uint8_t*)malloc(b_size);
        int32_t *c = (int32_t*)malloc(c_size * sizeof(int32_t));
        if (!a || !b || !c) {
            fprintf(stderr, "malloc failed for case %d (%s)\n", case_idx, tc.name);
            free(a);
            free(b);
            free(c);
            return 1;
        }

        fill_random_u8(a, a_size);
        fill_random_u8(b, b_size);

        // Warmup (not timed)
        MatMulInt8Int8(a, b, c, tc.n, tc.m, tc.k, kstride);

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < kIterations; iter++) {
            MatMulInt8Int8(a, b, c, tc.n, tc.m, tc.k, kstride);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        total_ms += timespec_elapsed_ms(&start, &end);
        total_calls += kIterations;
        sink += c[(size_t)(tc.n / 2) * (size_t)kstride + (size_t)(tc.k / 2)];

        free(a);
        free(b);
        free(c);
    }

    const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
    (void)sink;
    printf("MatMulInt8Int8(scalar) average: %.6f ms/call (total %.2f ms, %lld calls)\n",
           avg_ms, total_ms, total_calls);
    return 0;
}
