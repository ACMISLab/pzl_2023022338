// ============================================================================
// Scalar Float32 -> Float16 conversion + benchmark main (timing only)
// ============================================================================
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

static uint32_t f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

// Minimal FP32 -> IEEE754 binary16 conversion (flush subnormals to 0).
static uint16_t float_to_half(float value) {
    uint32_t f = f32_to_u32(value);
    uint32_t sign = (f >> 31) & 0x1u;
    int32_t exp = (int32_t)((f >> 23) & 0xffu) - 127;
    uint32_t frac = f & 0x7fffffu;

    if (exp < -14) {
        return (uint16_t)(sign << 15);
    } else if (exp > 15) {
        return (uint16_t)((sign << 15) | 0x7C00u);
    } else {
        uint16_t half_exp = (uint16_t)((exp + 15) & 0x1f);
        uint16_t half_frac = (uint16_t)((frac >> 13) & 0x3ffu);
        return (uint16_t)((sign << 15) | (half_exp << 10) | half_frac);
    }
}

void Float32ToFloat16_scalar(float *float32, uint16_t *float16, int len) {
    for (int i = 0; i < len; i++) {
        float16[i] = float_to_half(float32[i]);
    }
}

/* ============================================================================
 * Performance Testing
 * ============================================================================ */

#define NUM_ITERATIONS 100

static double timespec_elapsed_ms(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
           (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static void fill_random_f32(float *data, int n) {
    for (int i = 0; i < n; i++) {
        data[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    const int test_sizes[] = {4096, 8192, 16384, 32768, 65536};
    const int num_sizes = (int)(sizeof(test_sizes) / sizeof(test_sizes[0]));
    const int iterations = NUM_ITERATIONS;

    srand(42);

    printf("========== Float32 to Float16 - Scalar Implementation Test ==========\n\n");

    double total_time = 0.0;

    for (int size_idx = 0; size_idx < num_sizes; size_idx++) {
        int n = test_sizes[size_idx];

        float *input = (float*)malloc((size_t)n * sizeof(float));
        uint16_t *output = (uint16_t*)malloc((size_t)n * sizeof(uint16_t));

        if (!input || !output) {
            fprintf(stderr, "malloc failed\n");
            free(input);
            free(output);
            return 1;
        }

        fill_random_f32(input, n);

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < iterations; iter++) {
            Float32ToFloat16_scalar(input, output, n);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);

        double elapsed = timespec_elapsed_ms(&start, &end);
        double avg_per_call = elapsed / iterations;
        total_time += avg_per_call;

        free(input);
        free(output);
    }

    printf("Test Results:\n");
    printf("  Total test sizes: %d\n", num_sizes);
    printf("  Average execution time (all sizes): %.6f ms\n", total_time / num_sizes);
    printf("\n========== Test Complete ==========\n");

    return 0;
}
