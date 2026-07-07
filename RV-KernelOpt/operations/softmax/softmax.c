// ============================================================================
// Scalar Softmax implementation + benchmark main (timing only)
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const int kTestSizes[] = {4096, 8192, 16384, 32768, 65536};
static const int kNumSizes = (int)(sizeof(kTestSizes) / sizeof(kTestSizes[0]));
static const int kOuter = 1;
static const int kIterations = 1000;

void softmax_fp32_scalar(const float *input, float *output, int outer, int size) {
    for (int o = 0; o < outer; o++) {
        const float *cur_input = input + o * size;
        float *cur_output = output + o * size;

        float max_val = cur_input[0];
        for (int i = 1; i < size; i++) {
            if (cur_input[i] > max_val) {
                max_val = cur_input[i];
            }
        }

        float sum = 0.0f;
        for (int i = 0; i < size; i++) {
            cur_output[i] = expf(cur_input[i] - max_val);
            sum += cur_output[i];
        }

        float inv_sum = 1.0f / sum;
        for (int i = 0; i < size; i++) {
            cur_output[i] *= inv_sum;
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
        int size = kTestSizes[size_idx];
        int total_elems = kOuter * size;

        float *input = (float*)malloc((size_t)total_elems * sizeof(float));
        float *output = (float*)malloc((size_t)total_elems * sizeof(float));
        if (!input || !output) {
            fprintf(stderr, "malloc failed\n");
            free(input);
            free(output);
            return 1;
        }

        fill_random_f32(input, total_elems, -10.0f, 10.0f);

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < kIterations; iter++) {
            softmax_fp32_scalar(input, output, kOuter, size);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        total_ms += timespec_elapsed_ms(&start, &end);
        total_calls += kIterations;
        sink += output[(size_t)(size / 2)];

        free(input);
        free(output);
    }

    const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
    (void)sink;
    printf("softmax_fp32(scalar) average: %.6f ms/call (total %.2f ms, %lld calls)\n",
           avg_ms, total_ms, total_calls);
    return 0;
}

