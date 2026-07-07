// ============================================================================
// Scalar Float16 -> Float32 conversion + benchmark main (timing only)
// ============================================================================
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

static float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE754 binary16 -> binary32 conversion.
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = (uint32_t)(h & 0x03ffu);

    uint32_t out;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;
        } else {
            // subnormal -> normalized
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                exp--;
            }
            exp++;
            frac &= 0x03ffu;
            exp = exp + (127 - 15);
            out = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        // inf/nan
        out = sign | 0x7f800000u | (frac << 13);
    } else {
        exp = exp + (127 - 15);
        out = sign | (exp << 23) | (frac << 13);
    }
    return u32_to_f32(out);
}

void Float16ToFloat32_scalar(uint16_t *float16, float *float32, int len) {
    for (int i = 0; i < len; i++) {
        float32[i] = half_to_float(float16[i]);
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

static void fill_random_f16(uint16_t *data, int n) {
    for (int i = 0; i < n; i++) {
        float f32 = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        uint32_t bits32 = *(uint32_t*)&f32;
        data[i] = (uint16_t)(bits32 >> 16);
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    const int test_sizes[] = {4096, 8192, 16384, 32768, 65536};
    const int num_sizes = (int)(sizeof(test_sizes) / sizeof(test_sizes[0]));
    const int iterations = NUM_ITERATIONS;

    srand(42);

    printf("========== Float16 to Float32 - Scalar Implementation Test ==========\n\n");

    double total_time = 0.0;

    for (int size_idx = 0; size_idx < num_sizes; size_idx++) {
        int n = test_sizes[size_idx];

        uint16_t *input = (uint16_t*)malloc((size_t)n * sizeof(uint16_t));
        float *output = (float*)malloc((size_t)n * sizeof(float));

        if (!input || !output) {
            fprintf(stderr, "malloc failed\n");
            free(input);
            free(output);
            return 1;
        }

        fill_random_f16(input, n);

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int iter = 0; iter < iterations; iter++) {
            Float16ToFloat32_scalar(input, output, n);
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
