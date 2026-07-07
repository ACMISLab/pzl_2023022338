// ============================================================================
// Scalar SwiGLU implementation + benchmark main (timing only)
//
// out[i] = (x[i] / (1 + exp(-x[i]))) * y[i]
// input layout: [x (len), y (len)] with mid=len
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const int kTestSizes[] = {4096, 8192, 16384, 32768, 65536};
static const int kNumSizes = (int)(sizeof(kTestSizes) / sizeof(kTestSizes[0]));
static const int kIterations = 100;
static const int kBatch = 1;

void swiglu_scalar(float *input, float *output, int len, int mid, int n,
                   int inputStride, int outputStride) {
    for (int o = 0; o < n; o++) {
        float *cur = input + o * inputStride;
        float *out = output + o * outputStride;
        for (int i = 0; i < len; i++) {
            float x = cur[i];
            float y = cur[i + mid];
            out[i] = (x / (1.0f + expf(-x))) * y;
        }
    }
}

static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_f32(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = ((float)rand() / (float)RAND_MAX) * 10.0f - 5.0f;
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    srand((unsigned)time(NULL));

    double total_ms = 0.0;
    long long total_calls = 0;

    for (int size_idx = 0; size_idx < kNumSizes; size_idx++) {
        int len = kTestSizes[size_idx];
        int mid = len;
        int inputStride = len * 2;
        int outputStride = len;

        float *input = (float*)malloc((size_t)kBatch * (size_t)inputStride * sizeof(float));
        float *output = (float*)malloc((size_t)kBatch * (size_t)outputStride * sizeof(float));
        if (!input || !output) {
            fprintf(stderr, "malloc failed\n");
            free(input);
            free(output);
            return 1;
        }

        fill_random_f32(input, kBatch * inputStride);

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < kIterations; iter++) {
            swiglu_scalar(input, output, len, mid, kBatch, inputStride, outputStride);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        total_ms += timespec_elapsed_ms(&start, &end);
        total_calls += kIterations;

        free(input);
        free(output);
    }

    const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
    printf("swiglu(scalar) average: %.6f ms/call (total %.2f ms, %lld calls)\n", avg_ms, total_ms, total_calls);
    return 0;
}

