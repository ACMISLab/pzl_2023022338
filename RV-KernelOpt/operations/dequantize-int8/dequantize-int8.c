// ============================================================================
// Scalar dequantize implementation + benchmark main (timing only)
// ============================================================================
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

typedef struct {
    int8_t* q;   // quantized values
    float* s;    // scaling factors (per group)
} QuantizedTensor;

// Group Size for quantization
int GS = 64;

void dequantize(QuantizedTensor *qx, float* x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = (float)qx->q[i] * qx->s[i / GS];
    }
}

static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_q_and_scale(QuantizedTensor *qx, int n) {
    int num_groups = n / GS;
    for (int i = 0; i < n; i++) {
        qx->q[i] = (int8_t)((rand() % 255) - 127);
    }
    for (int g = 0; g < num_groups; g++) {
        // positive scale (avoid 0)
        qx->s[g] = ((float)rand() / (float)RAND_MAX) * 2.0f + 0.01f;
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

        float* output = (float*)malloc((size_t)n * sizeof(float));
        QuantizedTensor qx;
        qx.q = (int8_t*)malloc((size_t)n * sizeof(int8_t));
        qx.s = (float*)malloc((size_t)num_groups * sizeof(float));
        if (!output || !qx.q || !qx.s) {
            fprintf(stderr, "malloc failed\n");
            free(output);
            free(qx.q);
            free(qx.s);
            return 1;
        }

        // Prepare inputs (not timed)
        fill_random_q_and_scale(&qx, n);

        // Benchmark (timed)
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < iterations; iter++) {
            dequantize(&qx, output, n);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        total_ms += timespec_elapsed_ms(&start, &end);
        total_calls += iterations;

        free(output);
        free(qx.q);
        free(qx.s);
    }

    const double avg_ms = (total_calls > 0) ? (total_ms / (double)total_calls) : 0.0;
    printf("dequantize(scalar) average: %.6f ms/call (total %.2f ms, %lld calls)\n", avg_ms, total_ms, total_calls);
    return 0;
}

