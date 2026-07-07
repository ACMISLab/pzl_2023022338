// ============================================================================
// Scalar quantize implementation + benchmark main (timing only)
// ============================================================================
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

typedef struct {
    int8_t* q;   // quantized values
    float* s;    // scaling factors (per group)
} QuantizedTensor;

// Group Size for quantization
int GS = 64;

void quantize(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {
        float wmax = 0.0f;
        for (int i = 0; i < GS; i++) {
            float val = fabsf(x[group * GS + i]);
            if (val > wmax) wmax = val;
        }

        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale;
            int8_t quantized = (int8_t) roundf(quant_value);
            qx->q[group * GS + i] = quantized;
        }
    }
}

static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_f32(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = ((float)rand() / (float)RAND_MAX) * 200.0f - 100.0f;
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    const int test_sizes[] = {4096, 8192, 16384, 32768, 65536};
    const int num_sizes = (int)(sizeof(test_sizes) / sizeof(test_sizes[0]));
    const int iterations = 100;

    srand((unsigned)time(NULL));

    double total_ms = 0.0;
    long long total_calls = 0;

    for (int size_idx = 0; size_idx < num_sizes; size_idx++) {
        int n = test_sizes[size_idx];
        int num_groups = n / GS;

        float* input = (float*)malloc((size_t)n * sizeof(float));
        QuantizedTensor qx;
        qx.q = (int8_t*)malloc((size_t)n * sizeof(int8_t));
        qx.s = (float*)malloc((size_t)num_groups * sizeof(float));
        if (!input || !qx.q || !qx.s) {
            fprintf(stderr, "malloc failed\n");
            free(input);
            free(qx.q);
            free(qx.s);
            return 1;
        }

        // Prepare inputs (not timed)
        fill_random_f32(input, n);

        // Benchmark (timed)
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < iterations; iter++) {
            quantize(&qx, input, n);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        total_ms += timespec_elapsed_ms(&start, &end);
        total_calls += iterations;

        free(input);
        free(qx.q);
        free(qx.s);
    }

    const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
    printf("quantize(scalar) average: %.6f ms/call (total %.2f ms, %lld calls)\n", avg_ms, total_ms, total_calls);
    return 0;
}

