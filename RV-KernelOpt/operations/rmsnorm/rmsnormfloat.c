// ============================================================================
// Scalar RMSNorm implementation + benchmark main (timing only)
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const int kTestChannels[] = {2048, 4096, 8192, 11008, 16384};
static const int kNumSizes = (int)(sizeof(kTestChannels) / sizeof(kTestChannels[0]));
static const int kOuter = 1;
static const int kIterations = 1000;
static const float kEps = 1e-6f;

void rmsnorm_fp32_scalar(const float *input, float *output, const float *weight,
                         int outer, int channels, float eps) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * channels;
        float *cur_output = output + o * channels;

        float sum_squares = 0.0f;
        for (int j = 0; j < channels; j++) {
            float x = cur_input[j];
            sum_squares += x * x;
        }

        float mean = sum_squares / (float)channels;
        float scale = 1.0f / sqrtf(mean + eps);

        for (int j = 0; j < channels; j++) {
            cur_output[j] = cur_input[j] * scale * weight[j];
        }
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

    for (int size_idx = 0; size_idx < kNumSizes; size_idx++) {
        int channels = kTestChannels[size_idx];
        int total_elems = kOuter * channels;

        float *input = (float*)malloc((size_t)total_elems * sizeof(float));
        float *output = (float*)malloc((size_t)total_elems * sizeof(float));
        float *weight = (float*)malloc((size_t)channels * sizeof(float));
        if (!input || !output || !weight) {
            fprintf(stderr, "malloc failed\n");
            free(input);
            free(output);
            free(weight);
            return 1;
        }

        fill_random_f32(input, total_elems, -10.0f, 10.0f);
        fill_random_f32(weight, channels, 0.5f, 1.5f);

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < kIterations; iter++) {
            rmsnorm_fp32_scalar(input, output, weight, kOuter, channels, kEps);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        total_ms += timespec_elapsed_ms(&start, &end);
        total_calls += kIterations;
        sink += output[(size_t)(channels / 2)];

        free(input);
        free(output);
        free(weight);
    }

    const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
    printf("rmsnorm_fp32(scalar) average: %.6f ms/call (total %.2f ms, %lld calls)\n",
           avg_ms, total_ms, total_calls);
    return 0;
}
