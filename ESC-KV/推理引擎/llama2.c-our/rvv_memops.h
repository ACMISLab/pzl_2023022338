#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// RVV is only available when compiling for RISC-V with vector extension enabled.
// Auto-enable USE_RVV when the compiler exposes __riscv_vector.
#if defined(__riscv_vector) && !defined(USE_RVV)
#define USE_RVV 1
#endif

#if defined(USE_RVV)
#include <riscv_vector.h>
#endif

static inline void *kv_memcpy(void *dst, const void *src, size_t n) {
    if (n == 0 || dst == src) return dst;

#if defined(USE_RVV)
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8(s + i, vl);
        __riscv_vse8_v_u8m8(d + i, v, vl);
        i += vl;
    }
    return dst;
#else
    return memcpy(dst, src, n);
#endif
}

static inline void *kv_memmove(void *dst, const void *src, size_t n) {
    if (n == 0 || dst == src) return dst;

#if defined(USE_RVV)
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;

    if (d < s || d >= (s + n)) {
        // Non-overlapping or forward-safe overlap.
        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m8(n - i);
            vuint8m8_t v = __riscv_vle8_v_u8m8(s + i, vl);
            __riscv_vse8_v_u8m8(d + i, v, vl);
            i += vl;
        }
    } else {
        // Backward copy for overlapping ranges (dst > src).
        size_t i = n;
        while (i > 0) {
            size_t vl = __riscv_vsetvl_e8m8(i);
            i -= vl;
            vuint8m8_t v = __riscv_vle8_v_u8m8(s + i, vl);
            __riscv_vse8_v_u8m8(d + i, v, vl);
        }
    }
    return dst;
#else
    return memmove(dst, src, n);
#endif
}

static inline void kv_memset0(void *dst, size_t n) {
    if (n == 0) return;

#if defined(USE_RVV)
    uint8_t *d = (uint8_t *)dst;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(d + i, vz, vl);
        i += vl;
    }
#else
    memset(dst, 0, n);
#endif
}

