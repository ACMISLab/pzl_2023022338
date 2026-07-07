// ============================================================================
// Scalar Attention Dot Product implementation + benchmark main (timing only)
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    int seq_len;
    int head_size;
    const char* name;
} TestConfig;

static const TestConfig kTestConfigs[] = {
    {8, 64, "Tiny (seq=8, head=64)"},
    {64, 128, "Small (seq=64, head=128)"},
    {256, 128, "Medium (seq=256, head=128)"},
    {1024, 256, "Large (seq=1024, head=256)"},
    {4096, 256, "XLarge (seq=4096, head=256)"},
};
static const int kNumConfigs = (int)(sizeof(kTestConfigs) / sizeof(kTestConfigs[0]));
static const int kIterations = 10000;

void attn_dot_fp32_scalar(float *scores, const float *query, const float *keys,
                          int pos, int head_size) {
    float scale = 1.0f / sqrtf((float)head_size);
    for (int t = 0; t <= pos; t++) {
        const float *k_t = keys + t * head_size;
        float score = 0.0f;
        for (int i = 0; i < head_size; i++) {
            score += query[i] * k_t[i];
        }
        scores[t] = score * scale;
    }
}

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

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand((unsigned)time(NULL));

    double total_ms = 0.0;
    long long total_calls = 0;
    volatile float sink = 0.0f;

    for (int cfg_idx = 0; cfg_idx < kNumConfigs; cfg_idx++) {
        int seq_len = kTestConfigs[cfg_idx].seq_len;
        int head_size = kTestConfigs[cfg_idx].head_size;
        int pos = seq_len - 1;

        float *query = (float*)malloc((size_t)head_size * sizeof(float));
        float *keys = (float*)malloc((size_t)seq_len * (size_t)head_size * sizeof(float));
        float *scores = (float*)malloc((size_t)seq_len * sizeof(float));
        if (!query || !keys || !scores) {
            fprintf(stderr, "malloc failed\n");
            free(query);
            free(keys);
            free(scores);
            return 1;
        }

        fill_random_f32(query, head_size, -1.0f, 1.0f);
        fill_random_f32(keys, seq_len * head_size, -1.0f, 1.0f);

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < kIterations; iter++) {
            attn_dot_fp32_scalar(scores, query, keys, pos, head_size);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        total_ms += timespec_elapsed_ms(&start, &end);
        total_calls += kIterations;
        sink += scores[(size_t)(seq_len / 2)];

        free(query);
        free(keys);
        free(scores);
    }

    const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
    (void)sink;
    printf("attn_dot_fp32(scalar) average: %.6f ms/call (total %.2f ms, %lld calls)\n",
           avg_ms, total_ms, total_calls);
    return 0;
}

