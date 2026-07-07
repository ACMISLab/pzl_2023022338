//
// SpaceMiT IME (vmadotu) packed matmul implementation for FastLLM.
//

#include "ime_matmul.h"

#include "devices/cpu/alivethreadpool.h"
#include "fastllm.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <signal.h>
#include <setjmp.h>
#endif

#if defined(__riscv) && (defined(__riscv_v_intrinsic) || defined(__riscv_vector) || defined(__riscv_v))
#include <riscv_vector.h>
#endif

#ifndef ENABLE_VMADOT
#define ENABLE_VMADOT 0
#endif

namespace fastllm {

#if defined(__riscv) && (defined(__riscv_v_intrinsic) || defined(__riscv_vector) || defined(__riscv_v))

namespace {
constexpr size_t IME_TM = 4;                        // tile rows (n)
constexpr size_t IME_TN = 4;                        // tile cols (k)
constexpr size_t IME_TK = 8;                        // tile depth (m)
constexpr size_t IME_TILE_BYTES = IME_TM * IME_TK;  // 32 bytes
constexpr size_t IME_C_ELEMS = IME_TM * IME_TN;     // 16 int32

static inline size_t div_up(size_t x, size_t y) {
    return (x + y - 1) / y;
}

static inline bool env_flag_true(const char *name, bool defaultValue) {
    const char *v = std::getenv(name);
    if (v == nullptr) {
        return defaultValue;
    }
    return !(v[0] == '0' || v[0] == 'n' || v[0] == 'N');
}

static inline bool should_selftest_ime(void) {
    // Enable by default; disable with FASTLLM_IME_SELFTEST=0.
    return env_flag_true("FASTLLM_IME_SELFTEST", true);
}

static std::atomic<int> g_ime_selftest_state{0}; // 0=not run, 1=running, 2=pass, 3=fail
static std::atomic<bool> g_ime_disable_strip_unroll{false};

static inline bool should_use_ime_strip_unroll(void) {
    // Disable with FASTLLM_IME_STRIP_UNROLL=0 (debug).
    return !g_ime_disable_strip_unroll.load(std::memory_order_relaxed) &&
           env_flag_true("FASTLLM_IME_STRIP_UNROLL", true);
}

} // namespace

namespace {

#if ENABLE_VMADOT
// ----------------------------------------------------------------------------
// IME microkernels (4x8x4) and packed GEMM
// ----------------------------------------------------------------------------

static inline void ime_vmadotu_4x4_tile_kblocks(const uint8_t *packedA_tile_k0,
                                                const uint8_t *packedB_tile_k0,
                                                size_t k_blocks,
                                                int32_t out_c_tile[IME_C_ELEMS]) {
    const uint8_t *a_ptr = packedA_tile_k0;
    const uint8_t *b_ptr = packedB_tile_k0;

    __asm__ volatile(
        "li            t0, 16                \n\t"
        "vsetvli       t0, t0, e32, m2       \n\t"
        "vxor.vv       v28, v28, v28         \n\t"
        "li            t0, 32                \n\t"
        "vsetvli       t0, t0, e8, m1        \n\t"
        "mv            t1, %[kblk]           \n\t"
        "beqz          t1, 2f                \n\t"
        "1:                                  \n\t"
        "vle8.v        v0, (%[ap])           \n\t"
        "vle8.v        v1, (%[bp])           \n\t"
        "vmadotu       v28, v0, v1           \n\t"
        "addi          %[ap], %[ap], 32      \n\t"
        "addi          %[bp], %[bp], 32      \n\t"
        "addi          t1, t1, -1            \n\t"
        "bnez          t1, 1b                \n\t"
        "2:                                  \n\t"
        "li            t0, 16                \n\t"
        "vsetvli       t0, t0, e32, m2       \n\t"
        "vse32.v       v28, (%[cp])          \n\t"
        : [ap] "+r"(a_ptr), [bp] "+r"(b_ptr)
        : [cp] "r"(out_c_tile), [kblk] "r"(k_blocks)
        : "t0", "t1", "v0", "v1", "v28", "v29", "memory");
}

// Compute 4 consecutive 4x4 output tiles (a 4x16 strip) in one pass over K-blocks.
static inline void ime_vmadotu_4x4x4_tiles_kblocks(const uint8_t *packedA_tile_k0,
                                                   const uint8_t *packedB0_tile_k0,
                                                   const uint8_t *packedB1_tile_k0,
                                                   const uint8_t *packedB2_tile_k0,
                                                   const uint8_t *packedB3_tile_k0,
                                                   size_t k_blocks,
                                                   int32_t out_c0[IME_C_ELEMS],
                                                   int32_t out_c1[IME_C_ELEMS],
                                                   int32_t out_c2[IME_C_ELEMS],
                                                   int32_t out_c3[IME_C_ELEMS]) {
    const uint8_t *a_ptr = packedA_tile_k0;
    const uint8_t *b0_ptr = packedB0_tile_k0;
    const uint8_t *b1_ptr = packedB1_tile_k0;
    const uint8_t *b2_ptr = packedB2_tile_k0;
    const uint8_t *b3_ptr = packedB3_tile_k0;

    __asm__ volatile(
        "li            t0, 16                \n\t"
        "vsetvli       t0, t0, e32, m2       \n\t"
        "vxor.vv       v24, v24, v24         \n\t"
        "vxor.vv       v26, v26, v26         \n\t"
        "vxor.vv       v28, v28, v28         \n\t"
        "vxor.vv       v30, v30, v30         \n\t"
        "li            t0, 32                \n\t"
        "vsetvli       t0, t0, e8, m1        \n\t"
        "mv            t1, %[kblk]           \n\t"
        "beqz          t1, 2f                \n\t"
        "1:                                  \n\t"
        "vle8.v        v0, (%[ap])           \n\t"
        "vle8.v        v1, (%[b0])           \n\t"
        "vmadotu       v24, v0, v1           \n\t"
        "vle8.v        v1, (%[b1])           \n\t"
        "vmadotu       v26, v0, v1           \n\t"
        "vle8.v        v1, (%[b2])           \n\t"
        "vmadotu       v28, v0, v1           \n\t"
        "vle8.v        v1, (%[b3])           \n\t"
        "vmadotu       v30, v0, v1           \n\t"
        "addi          %[ap], %[ap], 32      \n\t"
        "addi          %[b0], %[b0], 32      \n\t"
        "addi          %[b1], %[b1], 32      \n\t"
        "addi          %[b2], %[b2], 32      \n\t"
        "addi          %[b3], %[b3], 32      \n\t"
        "addi          t1, t1, -1            \n\t"
        "bnez          t1, 1b                \n\t"
        "2:                                  \n\t"
        "li            t0, 16                \n\t"
        "vsetvli       t0, t0, e32, m2       \n\t"
        "vse32.v       v24, (%[c0])          \n\t"
        "vse32.v       v26, (%[c1])          \n\t"
        "vse32.v       v28, (%[c2])          \n\t"
        "vse32.v       v30, (%[c3])          \n\t"
        : [ap] "+r"(a_ptr),
          [b0] "+r"(b0_ptr),
          [b1] "+r"(b1_ptr),
          [b2] "+r"(b2_ptr),
          [b3] "+r"(b3_ptr)
        : [c0] "r"(out_c0),
          [c1] "r"(out_c1),
          [c2] "r"(out_c2),
          [c3] "r"(out_c3),
          [kblk] "r"(k_blocks)
        : "t0",
          "t1",
          "v0",
          "v1",
          "v24",
          "v25",
          "v26",
          "v27",
          "v28",
          "v29",
          "v30",
          "v31",
          "memory");
}

static void MatMulU8U8_vmadotu_packed(size_t n,
                                      size_t m,
                                      size_t k,
                                      const uint8_t *packedA,
                                      const uint8_t *packedB,
                                      int32_t *c,
                                      size_t kstride) {
    if (n == 1) {
        const size_t cb = div_up(k, IME_TN);
        const size_t kb = div_up(m, IME_TK);

        // Single A tile for n==1 (packA pads rows 1..3 with zeros).
        const uint8_t *a_tile_k0 = packedA;

        // Unroll 4 tiles in N (16 cols) where possible.
        size_t cb_i = 0;
        if (should_use_ime_strip_unroll()) {
            for (; (cb_i + 3) < cb; cb_i += 4) {
                const size_t k0 = cb_i * IME_TN;
                const uint8_t *b0_tile_k0 = packedB + ((cb_i + 0) * kb) * IME_TILE_BYTES;
                const uint8_t *b1_tile_k0 = packedB + ((cb_i + 1) * kb) * IME_TILE_BYTES;
                const uint8_t *b2_tile_k0 = packedB + ((cb_i + 2) * kb) * IME_TILE_BYTES;
                const uint8_t *b3_tile_k0 = packedB + ((cb_i + 3) * kb) * IME_TILE_BYTES;

                int32_t c0[IME_C_ELEMS];
                int32_t c1[IME_C_ELEMS];
                int32_t c2[IME_C_ELEMS];
                int32_t c3[IME_C_ELEMS];

                ime_vmadotu_4x4x4_tiles_kblocks(a_tile_k0, b0_tile_k0, b1_tile_k0, b2_tile_k0, b3_tile_k0, kb,
                                                c0, c1, c2, c3);

                // Store only row0 results.
                // Fast path: full 16 cols in-bounds.
                if ((k0 + 4 * IME_TN) <= k) {
                    c[k0 + 0] = c0[0];
                    c[k0 + 1] = c0[1];
                    c[k0 + 2] = c0[2];
                    c[k0 + 3] = c0[3];

                    c[k0 + 4] = c1[0];
                    c[k0 + 5] = c1[1];
                    c[k0 + 6] = c1[2];
                    c[k0 + 7] = c1[3];

                    c[k0 + 8] = c2[0];
                    c[k0 + 9] = c2[1];
                    c[k0 + 10] = c2[2];
                    c[k0 + 11] = c2[3];

                    c[k0 + 12] = c3[0];
                    c[k0 + 13] = c3[1];
                    c[k0 + 14] = c3[2];
                    c[k0 + 15] = c3[3];
                } else {
                    for (size_t tj = 0; tj < IME_TN; tj++) {
                        const size_t col0 = k0 + 0 * IME_TN + tj;
                        const size_t col1 = k0 + 1 * IME_TN + tj;
                        const size_t col2 = k0 + 2 * IME_TN + tj;
                        const size_t col3 = k0 + 3 * IME_TN + tj;
                        if (col0 < k) {
                            c[col0] = c0[tj];
                        }
                        if (col1 < k) {
                            c[col1] = c1[tj];
                        }
                        if (col2 < k) {
                            c[col2] = c2[tj];
                        }
                        if (col3 < k) {
                            c[col3] = c3[tj];
                        }
                    }
                }
            }
        }

        int32_t c_tile[IME_C_ELEMS];
        for (; cb_i < cb; cb_i++) {
            const size_t k0 = cb_i * IME_TN;
            const uint8_t *b_tile_k0 = packedB + (cb_i * kb) * IME_TILE_BYTES;

            ime_vmadotu_4x4_tile_kblocks(a_tile_k0, b_tile_k0, kb, c_tile);

            if ((k0 + IME_TN) <= k) {
                c[k0 + 0] = c_tile[0];
                c[k0 + 1] = c_tile[1];
                c[k0 + 2] = c_tile[2];
                c[k0 + 3] = c_tile[3];
            } else {
                for (size_t tj = 0; tj < IME_TN; tj++) {
                    if ((k0 + tj) < k) {
                        c[k0 + tj] = c_tile[tj];
                    }
                }
            }
        }
        return;
    }

    const size_t nb = div_up(n, IME_TM);
    const size_t cb = div_up(k, IME_TN);
    const size_t kb = div_up(m, IME_TK);

    int32_t c_tile[IME_C_ELEMS];

    for (size_t nb_i = 0; nb_i < nb; nb_i++) {
        const size_t n0 = nb_i * IME_TM;
        const uint8_t *a_tile_k0 = packedA + (nb_i * kb) * IME_TILE_BYTES;

        size_t cb_i = 0;
        if (should_use_ime_strip_unroll()) {
            for (; (cb_i + 3) < cb; cb_i += 4) {
                const size_t k0 = cb_i * IME_TN;
                const uint8_t *b0_tile_k0 = packedB + ((cb_i + 0) * kb) * IME_TILE_BYTES;
                const uint8_t *b1_tile_k0 = packedB + ((cb_i + 1) * kb) * IME_TILE_BYTES;
                const uint8_t *b2_tile_k0 = packedB + ((cb_i + 2) * kb) * IME_TILE_BYTES;
                const uint8_t *b3_tile_k0 = packedB + ((cb_i + 3) * kb) * IME_TILE_BYTES;

                int32_t c0[IME_C_ELEMS];
                int32_t c1[IME_C_ELEMS];
                int32_t c2[IME_C_ELEMS];
                int32_t c3[IME_C_ELEMS];

                ime_vmadotu_4x4x4_tiles_kblocks(a_tile_k0, b0_tile_k0, b1_tile_k0, b2_tile_k0, b3_tile_k0, kb,
                                                c0, c1, c2, c3);

                for (size_t ti = 0; ti < IME_TM && (n0 + ti) < n; ti++) {
                    const size_t row = (n0 + ti) * kstride;
                    for (size_t tj = 0; tj < IME_TN; tj++) {
                        const size_t col0 = k0 + 0 * IME_TN + tj;
                        const size_t col1 = k0 + 1 * IME_TN + tj;
                        const size_t col2 = k0 + 2 * IME_TN + tj;
                        const size_t col3 = k0 + 3 * IME_TN + tj;
                        const size_t idx = ti * IME_TN + tj;
                        if (col0 < k) {
                            c[row + col0] = c0[idx];
                        }
                        if (col1 < k) {
                            c[row + col1] = c1[idx];
                        }
                        if (col2 < k) {
                            c[row + col2] = c2[idx];
                        }
                        if (col3 < k) {
                            c[row + col3] = c3[idx];
                        }
                    }
                }
            }
        }

        for (; cb_i < cb; cb_i++) {
            const size_t k0 = cb_i * IME_TN;
            const uint8_t *b_tile_k0 = packedB + (cb_i * kb) * IME_TILE_BYTES;

            ime_vmadotu_4x4_tile_kblocks(a_tile_k0, b_tile_k0, kb, c_tile);

            for (size_t ti = 0; ti < IME_TM && (n0 + ti) < n; ti++) {
                for (size_t tj = 0; tj < IME_TN && (k0 + tj) < k; tj++) {
                    c[(n0 + ti) * kstride + (k0 + tj)] = c_tile[ti * IME_TN + tj];
                }
            }
        }
    }
}

#endif // ENABLE_VMADOT

} // namespace

// Implementations are below.

namespace {

// ----------------------------------------------------------------------------
// Runtime feature probing (avoid SIGILL for RVV configuration).
// Note: vmadotu can be present only on some cores; we enable it when compiled
// with ENABLE_VMADOT and rely on per-thread core checks.
// ----------------------------------------------------------------------------

static std::once_flag g_ime_runtime_once;
static bool g_runtime_rvv = false;
static bool g_pack_panel_e64m2 = false; // whether e64,m2 is supported (for vsseg4e64 panel pack)
static bool g_runtime_vmadotu = false;

#if defined(__linux__)
static sigjmp_buf g_sigill_jmp;
static struct sigaction g_old_sigill;

static void sigill_handler(int signo, siginfo_t *info, void *ucontext) {
    (void)signo;
    (void)info;
    (void)ucontext;
    siglongjmp(g_sigill_jmp, 1);
}

static int run_with_sigill_guard(void (*fn)(void)) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = sigill_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);

    if (sigaction(SIGILL, &sa, &g_old_sigill) != 0) {
        return 0;
    }

    if (sigsetjmp(g_sigill_jmp, 1) != 0) {
        (void)sigaction(SIGILL, &g_old_sigill, nullptr);
        return 0;
    }

    fn();
    (void)sigaction(SIGILL, &g_old_sigill, nullptr);
    return 1;
}

__attribute__((noinline)) static void probe_rvv_impl(void) {
    __asm__ volatile(
        "li            t0, 16                \n\t"
        "vsetvli       t0, t0, e8, m1        \n\t"
        "vxor.vv       v0, v0, v0            \n\t"
        :
        :
        : "t0", "v0");
}

static inline unsigned long read_vtype(void) {
    unsigned long vtype;
    __asm__ volatile("csrr %0, vtype" : "=r"(vtype));
    return vtype;
}

static inline int vtype_is_vill(unsigned long vtype) {
    const unsigned int bits = (unsigned int)(sizeof(unsigned long) * 8u);
    return (int)((vtype >> (bits - 1u)) & 1u);
}

static int runtime_has_rvv(void) {
    return run_with_sigill_guard(probe_rvv_impl);
}

static int runtime_supports_e64_m2(void) {
    if (!g_runtime_rvv) {
        return 0;
    }
    // vsetvli will set VILL instead of trapping if SEW/LMUL isn't supported.
    __asm__ volatile("li t0, 1\n\t"
                     "vsetvli t0, t0, e64, m2"
                     :
                     :
                     : "t0");
    const unsigned long vtype = read_vtype();
    __asm__ volatile("li t0, 32\n\t"
                     "vsetvli t0, t0, e8, m1"
                     :
                     :
                     : "t0");
    return !vtype_is_vill(vtype);
}
#else
static int runtime_has_rvv(void) {
    return 1;
}

static int runtime_supports_e64_m2(void) {
    return 0;
}
#endif

static void init_ime_runtime_once(void) {
    g_runtime_rvv = runtime_has_rvv();
    g_pack_panel_e64m2 = g_runtime_rvv && runtime_supports_e64_m2();
#if ENABLE_VMADOT
    g_runtime_vmadotu = g_runtime_rvv;
#else
    g_runtime_vmadotu = false;
#endif
}

static inline bool cpu_is_ime_capable(void) {
#if defined(__linux__)
    const int cpu = sched_getcpu();
    return cpu >= 0 && cpu < 4; // SpaceMiT IME only on CPUs 0-3.
#else
    return true;
#endif
}

// ----------------------------------------------------------------------------
// Packing
// ----------------------------------------------------------------------------

static void packA_u8_4x8_nb_range(size_t n,
                                  size_t m,
                                  const uint8_t *a,
                                  uint8_t *packedA,
                                  size_t nb_begin,
                                  size_t nb_end) {
    const size_t kb = div_up(m, IME_TK);

    for (size_t nb_i = nb_begin; nb_i < nb_end; nb_i++) {
        const size_t n0 = nb_i * IME_TM;

        // Fast path for decode tail (rows_left == 1): copy row0 and zero the rest.
        if ((n0 + 1) <= n && (n0 + IME_TM) > n) {
            const size_t rows_left = n - n0;
            if (rows_left == 1) {
                for (size_t kb_i = 0; kb_i < kb; kb_i++) {
                    const size_t k0 = kb_i * IME_TK;
                    uint8_t *dst = packedA + (nb_i * kb + kb_i) * IME_TILE_BYTES;

                    const size_t remain = (k0 < m) ? (m - k0) : 0;
                    const size_t copy_bytes = remain >= IME_TK ? IME_TK : remain;
                    if (copy_bytes) {
                        memcpy(dst + 0 * IME_TK, a + n0 * m + k0, copy_bytes);
                    }
                    if (copy_bytes < IME_TK) {
                        memset(dst + 0 * IME_TK + copy_bytes, 0, IME_TK - copy_bytes);
                    }
                    memset(dst + 1 * IME_TK, 0, 3 * IME_TK);
                }
                continue;
            }
        }

        // Fast path: full 4 rows and m multiple of 8 => pack whole 4xM panel with vsseg4e64.
        if (g_pack_panel_e64m2 && (n0 + IME_TM) <= n && (m % IME_TK) == 0) {
            size_t chunks_left = m / IME_TK; // number of 8-byte chunks
            if (chunks_left) {
                const uint8_t *src0 = a + (n0 + 0) * m;
                const uint8_t *src1 = a + (n0 + 1) * m;
                const uint8_t *src2 = a + (n0 + 2) * m;
                const uint8_t *src3 = a + (n0 + 3) * m;
                uint8_t *dst = packedA + (nb_i * kb) * IME_TILE_BYTES;

                __asm__ volatile(
                    "1:                                    \n\t"
                    "vsetvli       t0, %[cl], e64, m2      \n\t"
                    "vle64.v       v0, (%[s0])             \n\t"
                    "vle64.v       v2, (%[s1])             \n\t"
                    "vle64.v       v4, (%[s2])             \n\t"
                    "vle64.v       v6, (%[s3])             \n\t"
                    "vsseg4e64.v   v0, (%[d0])             \n\t"
                    "slli          t1, t0, 3               \n\t"
                    "add           %[s0], %[s0], t1        \n\t"
                    "add           %[s1], %[s1], t1        \n\t"
                    "add           %[s2], %[s2], t1        \n\t"
                    "add           %[s3], %[s3], t1        \n\t"
                    "slli          t1, t0, 5               \n\t"
                    "add           %[d0], %[d0], t1        \n\t"
                    "sub           %[cl], %[cl], t0        \n\t"
                    "bnez          %[cl], 1b               \n\t"
                    : [s0] "+r"(src0),
                      [s1] "+r"(src1),
                      [s2] "+r"(src2),
                      [s3] "+r"(src3),
                      [d0] "+r"(dst),
                      [cl] "+r"(chunks_left)
                    :
                    : "t0",
                      "t1",
                      "v0",
                      "v1",
                      "v2",
                      "v3",
                      "v4",
                      "v5",
                      "v6",
                      "v7",
                      "memory");
            }
            continue;
        }

        // Generic tile packing with padding.
        for (size_t kb_i = 0; kb_i < kb; kb_i++) {
            const size_t k0 = kb_i * IME_TK;
            uint8_t *dst = packedA + (nb_i * kb + kb_i) * IME_TILE_BYTES;

            for (size_t ti = 0; ti < IME_TM; ti++) {
                for (size_t tk = 0; tk < IME_TK; tk++) {
                    const size_t row = n0 + ti;
                    const size_t col = k0 + tk;
                    dst[ti * IME_TK + tk] = (row < n && col < m) ? a[row * m + col] : 0;
                }
            }
        }
    }
}

static void packA_u8_4x8(size_t n, size_t m, const uint8_t *a, uint8_t *packedA) {
    const size_t nb = div_up(n, IME_TM);
    packA_u8_4x8_nb_range(n, m, a, packedA, 0, nb);
}

static void packA_u8_4x8_parallel(size_t n,
                                  size_t m,
                                  const uint8_t *a,
                                  uint8_t *packedA,
                                  AliveThreadPool *pool,
                                  int startTid,
                                  int threadNum) {
    const size_t nb = div_up(n, IME_TM);
    if (pool == nullptr || threadNum <= 1 || nb <= 1) {
        packA_u8_4x8(n, m, a, packedA);
        return;
    }

    const int poolSize = (int)pool->threads.size();
    if (startTid < 0 || startTid >= poolSize) {
        packA_u8_4x8(n, m, a, packedA);
        return;
    }

    threadNum = std::min(threadNum, poolSize - startTid);
    int packThreads = std::min(threadNum, (int)nb);
    if (packThreads <= 1) {
        packA_u8_4x8(n, m, a, packedA);
        return;
    }

    const size_t per = div_up(nb, (size_t)packThreads);

    struct PackAOp : MultiThreadBaseOp {
        size_t n, m;
        const uint8_t *a;
        uint8_t *packedA;
        size_t nb_begin, nb_end;

        PackAOp(size_t n, size_t m, const uint8_t *a, uint8_t *packedA, size_t nb_begin, size_t nb_end)
            : n(n), m(m), a(a), packedA(packedA), nb_begin(nb_begin), nb_end(nb_end) {}

        void Run() override { packA_u8_4x8_nb_range(n, m, a, packedA, nb_begin, nb_end); }
    };

    std::vector<PackAOp *> ops;
    ops.reserve((size_t)packThreads);

    for (int t = 0; t < packThreads; t++) {
        const size_t nb_begin = (size_t)t * per;
        const size_t nb_end = std::min(nb, nb_begin + per);
        ops.push_back(new PackAOp(n, m, a, packedA, nb_begin, nb_end));
    }

    for (int t = 0; t < packThreads; t++) {
        pool->PushOp(startTid + t, ops[t]);
    }
    for (int t = 0; t < packThreads; t++) {
        pool->Wait(startTid + t);
        delete ops[t];
    }
}

static void packB_u8_4x8(size_t k, size_t m, const uint8_t *b, uint8_t *packedB) {
    const size_t cb = div_up(k, IME_TN);
    const size_t kb = div_up(m, IME_TK);

    for (size_t cb_i = 0; cb_i < cb; cb_i++) {
        const size_t k0 = cb_i * IME_TN;

        // Fast path: full 4 rows and m multiple of 8 => pack whole 4xM panel with vsseg4e64.
        if (g_pack_panel_e64m2 && (k0 + IME_TN) <= k && (m % IME_TK) == 0) {
            size_t chunks_left = m / IME_TK;
            if (chunks_left) {
                const uint8_t *src0 = b + (k0 + 0) * m;
                const uint8_t *src1 = b + (k0 + 1) * m;
                const uint8_t *src2 = b + (k0 + 2) * m;
                const uint8_t *src3 = b + (k0 + 3) * m;
                uint8_t *dst = packedB + (cb_i * kb) * IME_TILE_BYTES;

                __asm__ volatile(
                    "1:                                    \n\t"
                    "vsetvli       t0, %[cl], e64, m2      \n\t"
                    "vle64.v       v0, (%[s0])             \n\t"
                    "vle64.v       v2, (%[s1])             \n\t"
                    "vle64.v       v4, (%[s2])             \n\t"
                    "vle64.v       v6, (%[s3])             \n\t"
                    "vsseg4e64.v   v0, (%[d0])             \n\t"
                    "slli          t1, t0, 3               \n\t"
                    "add           %[s0], %[s0], t1        \n\t"
                    "add           %[s1], %[s1], t1        \n\t"
                    "add           %[s2], %[s2], t1        \n\t"
                    "add           %[s3], %[s3], t1        \n\t"
                    "slli          t1, t0, 5               \n\t"
                    "add           %[d0], %[d0], t1        \n\t"
                    "sub           %[cl], %[cl], t0        \n\t"
                    "bnez          %[cl], 1b               \n\t"
                    : [s0] "+r"(src0),
                      [s1] "+r"(src1),
                      [s2] "+r"(src2),
                      [s3] "+r"(src3),
                      [d0] "+r"(dst),
                      [cl] "+r"(chunks_left)
                    :
                    : "t0",
                      "t1",
                      "v0",
                      "v1",
                      "v2",
                      "v3",
                      "v4",
                      "v5",
                      "v6",
                      "v7",
                      "memory");
            }
            continue;
        }

        for (size_t kb_i = 0; kb_i < kb; kb_i++) {
            const size_t j0 = kb_i * IME_TK;
            uint8_t *dst = packedB + (cb_i * kb + kb_i) * IME_TILE_BYTES;

            // Fast path: full 4x8 tile.
            if ((k0 + IME_TN) <= k && (j0 + IME_TK) <= m) {
                const uint8_t *r0 = b + (k0 + 0) * m + j0;
                const uint8_t *r1 = b + (k0 + 1) * m + j0;
                const uint8_t *r2 = b + (k0 + 2) * m + j0;
                const uint8_t *r3 = b + (k0 + 3) * m + j0;

                const size_t vl8 = __riscv_vsetvl_e8m1(IME_TK);
                const vuint8m1_t v0 = __riscv_vle8_v_u8m1(r0, vl8);
                const vuint8m1_t v1 = __riscv_vle8_v_u8m1(r1, vl8);
                const vuint8m1_t v2 = __riscv_vle8_v_u8m1(r2, vl8);
                const vuint8m1_t v3 = __riscv_vle8_v_u8m1(r3, vl8);

                __riscv_vse8_v_u8m1(dst + 0 * IME_TK, v0, vl8);
                __riscv_vse8_v_u8m1(dst + 1 * IME_TK, v1, vl8);
                __riscv_vse8_v_u8m1(dst + 2 * IME_TK, v2, vl8);
                __riscv_vse8_v_u8m1(dst + 3 * IME_TK, v3, vl8);
                continue;
            }

            // Tail path (padding).
            for (size_t tn = 0; tn < IME_TN; tn++) {
                for (size_t tk = 0; tk < IME_TK; tk++) {
                    const size_t row = k0 + tn;
                    const size_t col = j0 + tk;
                    dst[tn * IME_TK + tk] = (row < k && col < m) ? b[row * m + col] : 0;
                }
            }
        }
    }
}

} // namespace

namespace {

// ----------------------------------------------------------------------------
// Packed-weight cache (pack B once and reuse across inference steps)
// ----------------------------------------------------------------------------

struct PackedB {
    const uint8_t *b_base = nullptr;
    size_t k = 0;
    size_t m = 0;
    // Packed for 4x8x4 (vl*SEW=256, SEW=8) kernel.
    size_t cb = 0;
    size_t kb = 0;
    uint64_t hash_head = 0;
    uint64_t hash_tail = 0;
    std::vector<uint8_t> data;
};

static std::mutex g_packed_b_mutex;
static std::unordered_map<const uint8_t *, std::shared_ptr<PackedB>> g_packed_b_cache;

static inline uint64_t fnv1a64(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static inline void compute_b_fingerprint(const uint8_t *b, size_t bytes, uint64_t &head, uint64_t &tail) {
    const size_t sample = std::min(bytes, (size_t)256);
    head = fnv1a64(b, sample);
    if (bytes <= sample) {
        tail = 0;
        return;
    }
    tail = fnv1a64(b + (bytes - sample), sample);
}

static std::shared_ptr<PackedB> get_or_pack_b(const uint8_t *b, size_t k, size_t m) {
    std::lock_guard<std::mutex> lock(g_packed_b_mutex);
    auto it = g_packed_b_cache.find(b);
    if (it != g_packed_b_cache.end()) {
        const auto &pb = it->second;
        if (pb && pb->k == k && pb->m == m) {
            uint64_t h0 = 0, h1 = 0;
            compute_b_fingerprint(b, k * m, h0, h1);
            if (pb->hash_head == h0 && pb->hash_tail == h1) {
                pb->b_base = b;
                return pb;
            }
        }
    }

    auto pb = std::make_shared<PackedB>();
    pb->b_base = b;
    pb->k = k;
    pb->m = m;
    pb->cb = div_up(k, IME_TN);
    pb->kb = div_up(m, IME_TK);
    pb->data.resize(pb->cb * pb->kb * IME_TILE_BYTES);
    compute_b_fingerprint(b, k * m, pb->hash_head, pb->hash_tail);
    packB_u8_4x8(k, m, b, pb->data.data());
    g_packed_b_cache[b] = pb;
    return pb;
}

static std::shared_ptr<PackedB> get_or_pack_b_attached(Data &weight, const uint8_t *b, size_t k, size_t m) {
    std::shared_ptr<void> cur_void = std::atomic_load(&weight.cpuImePackedWeight);
    auto cur_pb = std::static_pointer_cast<PackedB>(cur_void);
    if (cur_pb && cur_pb->b_base == b && cur_pb->k == k && cur_pb->m == m && !cur_pb->data.empty()) {
        return cur_pb;
    }

    auto pb = std::make_shared<PackedB>();
    pb->b_base = b;
    pb->k = k;
    pb->m = m;
    pb->cb = div_up(k, IME_TN);
    pb->kb = div_up(m, IME_TK);
    pb->data.resize(pb->cb * pb->kb * IME_TILE_BYTES);
    packB_u8_4x8(k, m, b, pb->data.data());

    std::shared_ptr<void> desired = pb;
    std::shared_ptr<void> expected = cur_void;
    if (!std::atomic_compare_exchange_strong(&weight.cpuImePackedWeight, &expected, desired)) {
        auto won = std::static_pointer_cast<PackedB>(expected);
        if (won && won->b_base == b && won->k == k && won->m == m && !won->data.empty()) {
            return won;
        }
        // Fallback: store ours (best-effort) to keep forward progress.
        std::atomic_store(&weight.cpuImePackedWeight, desired);
    }

    return pb;
}

} // namespace

namespace {

// ----------------------------------------------------------------------------
// One-time correctness self-test (optional, enabled by default)
// ----------------------------------------------------------------------------

static bool check_equal_i32(const int32_t *ref, const int32_t *got, size_t n, size_t k, size_t kstride) {
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < k; j++) {
            if (ref[i * kstride + j] != got[i * kstride + j]) {
                return false;
            }
        }
    }
    return true;
}

static void fill_random_u8(uint8_t *dst, size_t n, uint32_t seed) {
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        dst[i] = (uint8_t)(x & 0xffu);
    }
}

// ----------------------------------------------------------------------------
// Decode (n==1) RVV GEMV kernel (U8xU8 -> I32)
// - The vmadotu-based "M=1" kernel turned out to be hard to make consistently faster on decode,
//   so we provide a dedicated RVV implementation here.
// - This kernel is safe on any RVV-capable core (no IME-only instructions).
// ----------------------------------------------------------------------------

static inline int32_t dot_u8u8_rvv_acc(const uint8_t *a, const uint8_t *w, size_t m) {
#if defined(__riscv) && (defined(__riscv_v_intrinsic) || defined(__riscv_vector) || defined(__riscv_v))
    if (m == 0) {
        return 0;
    }

    // Choose a vl that keeps VLMAX constant across {e8,m1}->{e16,m2}->{e32,m4}.
    const size_t vlmax = __riscv_vsetvl_e8m1(m);
    vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t off = 0;
    while (off < m) {
        const size_t vl = __riscv_vsetvl_e8m1(m - off);
        const vuint8m1_t a8 = __riscv_vle8_v_u8m1(a + off, vl);
        const vuint16m2_t a16u = __riscv_vwaddu_vx_u16m2(a8, 0, vl);
        const vint16m2_t a16 = __riscv_vreinterpret_v_u16m2_i16m2(a16u);

        const vuint8m1_t w8 = __riscv_vle8_v_u8m1(w + off, vl);
        const vuint16m2_t w16u = __riscv_vwaddu_vx_u16m2(w8, 0, vl);
        const vint16m2_t w16 = __riscv_vreinterpret_v_u16m2_i16m2(w16u);

        acc = __riscv_vwmacc_vv_i32m4(acc, a16, w16, vl);
        off += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(acc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
#else
    int32_t acc = 0;
    for (size_t i = 0; i < m; i++) {
        acc += (int32_t)a[i] * (int32_t)w[i];
    }
    return acc;
#endif
}

static void MatMulU8U8_rvv_m1(size_t m,
                              size_t k,
                              const uint8_t *a,
                              const uint8_t *b,
                              int32_t *c,
                              size_t kstride) {
    if (a == nullptr || b == nullptr || c == nullptr || m == 0 || k == 0) {
        return;
    }
    (void)kstride; // n==1: caller already offsets c by column.

#if defined(__riscv) && (defined(__riscv_v_intrinsic) || defined(__riscv_vector) || defined(__riscv_v))
    const size_t vlmax = __riscv_vsetvl_e8m1(m);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);

    size_t col = 0;
    for (; (col + 3) < k; col += 4) {
        const uint8_t *w0 = b + (col + 0) * m;
        const uint8_t *w1 = b + (col + 1) * m;
        const uint8_t *w2 = b + (col + 2) * m;
        const uint8_t *w3 = b + (col + 3) * m;

        vint32m4_t acc0 = __riscv_vmv_v_x_i32m4(0, vlmax);
        vint32m4_t acc1 = __riscv_vmv_v_x_i32m4(0, vlmax);
        vint32m4_t acc2 = __riscv_vmv_v_x_i32m4(0, vlmax);
        vint32m4_t acc3 = __riscv_vmv_v_x_i32m4(0, vlmax);

        size_t off = 0;
        while (off < m) {
            const size_t vl = __riscv_vsetvl_e8m1(m - off);
            const vuint8m1_t a8 = __riscv_vle8_v_u8m1(a + off, vl);
            const vuint16m2_t a16u = __riscv_vwaddu_vx_u16m2(a8, 0, vl);
            const vint16m2_t a16 = __riscv_vreinterpret_v_u16m2_i16m2(a16u);

            const vuint8m1_t w0_8 = __riscv_vle8_v_u8m1(w0 + off, vl);
            const vuint16m2_t w0_16u = __riscv_vwaddu_vx_u16m2(w0_8, 0, vl);
            const vint16m2_t w0_16 = __riscv_vreinterpret_v_u16m2_i16m2(w0_16u);
            acc0 = __riscv_vwmacc_vv_i32m4(acc0, a16, w0_16, vl);

            const vuint8m1_t w1_8 = __riscv_vle8_v_u8m1(w1 + off, vl);
            const vuint16m2_t w1_16u = __riscv_vwaddu_vx_u16m2(w1_8, 0, vl);
            const vint16m2_t w1_16 = __riscv_vreinterpret_v_u16m2_i16m2(w1_16u);
            acc1 = __riscv_vwmacc_vv_i32m4(acc1, a16, w1_16, vl);

            const vuint8m1_t w2_8 = __riscv_vle8_v_u8m1(w2 + off, vl);
            const vuint16m2_t w2_16u = __riscv_vwaddu_vx_u16m2(w2_8, 0, vl);
            const vint16m2_t w2_16 = __riscv_vreinterpret_v_u16m2_i16m2(w2_16u);
            acc2 = __riscv_vwmacc_vv_i32m4(acc2, a16, w2_16, vl);

            const vuint8m1_t w3_8 = __riscv_vle8_v_u8m1(w3 + off, vl);
            const vuint16m2_t w3_16u = __riscv_vwaddu_vx_u16m2(w3_8, 0, vl);
            const vint16m2_t w3_16 = __riscv_vreinterpret_v_u16m2_i16m2(w3_16u);
            acc3 = __riscv_vwmacc_vv_i32m4(acc3, a16, w3_16, vl);

            off += vl;
        }

        c[col + 0] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(acc0, vzero, vlmax));
        c[col + 1] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(acc1, vzero, vlmax));
        c[col + 2] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(acc2, vzero, vlmax));
        c[col + 3] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(acc3, vzero, vlmax));
    }

    for (; col < k; col++) {
        c[col] = dot_u8u8_rvv_acc(a, b + col * m, m);
    }
#else
    for (size_t col = 0; col < k; col++) {
        int32_t acc = 0;
        const uint8_t *w = b + col * m;
        for (size_t i = 0; i < m; i++) {
            acc += (int32_t)a[i] * (int32_t)w[i];
        }
        c[col] = acc;
    }
#endif
}

static bool ime_selftest_case(size_t n, size_t m, size_t k) {
#if ENABLE_VMADOT
    const size_t kstride = k;
    std::vector<uint8_t> A(n * m);
    std::vector<uint8_t> B(k * m);
    std::vector<int32_t> C_ref(n * kstride);
    std::vector<int32_t> C_ime(n * kstride);

    fill_random_u8(A.data(), A.size(), 1u);
    fill_random_u8(B.data(), B.size(), 2u);

    // Reference.
    for (size_t i = 0; i < n; i++) {
        const uint8_t *in = A.data() + i * m;
        for (size_t j = 0; j < k; j++) {
            const uint8_t *w = B.data() + j * m;
            int32_t acc = 0;
            for (size_t t = 0; t < m; t++) {
                acc += (int32_t)in[t] * (int32_t)w[t];
            }
            C_ref[i * kstride + j] = acc;
        }
    }

    const size_t nb = div_up(n, IME_TM);
    const size_t kb = div_up(m, IME_TK);
    const size_t cb = div_up(k, IME_TN);
    std::vector<uint8_t> packedA(nb * kb * IME_TILE_BYTES);
    std::vector<uint8_t> packedB(cb * kb * IME_TILE_BYTES);
    packA_u8_4x8(n, m, A.data(), packedA.data());

    // Validate that range-splitting (used by the parallel packA path) produces identical results.
    if (nb > 1) {
        std::vector<uint8_t> packedA_split(packedA.size());
        const size_t mid = nb / 2;
        packA_u8_4x8_nb_range(n, m, A.data(), packedA_split.data(), 0, mid);
        packA_u8_4x8_nb_range(n, m, A.data(), packedA_split.data(), mid, nb);
        if (memcmp(packedA.data(), packedA_split.data(), packedA.size()) != 0) {
            return false;
        }
    }

    packB_u8_4x8(k, m, B.data(), packedB.data());
    MatMulU8U8_vmadotu_packed(n, m, k, packedA.data(), packedB.data(), C_ime.data(), kstride);

    return check_equal_i32(C_ref.data(), C_ime.data(), n, k, kstride);
#else
    (void)n;
    (void)m;
    (void)k;
    return true;
#endif
}

static bool ime_selftest_body() {
    if (!ime_selftest_case(/*n*/ 4, /*m*/ 8, /*k*/ 16)) {
        return false;
    }
    // Decode-like shape (n==1) exercises the specialized n==1 store path.
    if (!ime_selftest_case(/*n*/ 1, /*m*/ 17, /*k*/ 19)) {
        return false;
    }
    if (!ime_selftest_case(/*n*/ 5, /*m*/ 17, /*k*/ 19)) {
        return false;
    }
    if (!ime_selftest_case(/*n*/ 4, /*m*/ 512, /*k*/ 512)) {
        return false;
    }
    return true;
}

static bool ensure_ime_selftest_ok(AliveThreadPool *pool) {
    if (!should_selftest_ime()) {
        return true;
    }
    int st = g_ime_selftest_state.load(std::memory_order_acquire);
    if (st == 2) {
        return true;
    }
    if (st == 3) {
        return false;
    }

    int expected = 0;
    if (g_ime_selftest_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        bool ok = false;

        // Prefer running on pool thread 0 (can be pinned to CPU0 on IME builds).
        const int testTid = (pool != nullptr && !pool->threads.empty()) ? 0 : -1;
        const std::thread::id selfId = std::this_thread::get_id();
        const bool alreadyOnTestThread =
            (pool != nullptr && testTid >= 0 && testTid < (int)pool->threads.size() && pool->threads[testTid] != nullptr &&
             pool->threads[testTid]->get_id() == selfId);

        if (pool == nullptr || testTid < 0 || alreadyOnTestThread) {
            ok = ime_selftest_body();
        } else {
            struct ImeSelfTestOp : MultiThreadBaseOp {
                bool *outOk;
                explicit ImeSelfTestOp(bool *outOk) : outOk(outOk) {}
                void Run() override { *outOk = ime_selftest_body(); }
            };
            bool out = false;
            auto *op = new ImeSelfTestOp(&out);
            pool->PushOp(testTid, op);
            pool->Wait(testTid);
            delete op;
            ok = out;
        }

        if (ok) {
            g_ime_selftest_state.store(2, std::memory_order_release);
            return true;
        }

        if (should_use_ime_strip_unroll()) {
            g_ime_disable_strip_unroll.store(true, std::memory_order_relaxed);
            ok = ime_selftest_body();
            if (ok) {
                g_ime_selftest_state.store(2, std::memory_order_release);
                return true;
            }
        }

        g_ime_selftest_state.store(3, std::memory_order_release);
        return false;
    }

    while (true) {
        st = g_ime_selftest_state.load(std::memory_order_acquire);
        if (st == 2) {
            return true;
        }
        if (st == 3) {
            return false;
        }
        std::this_thread::yield();
    }
}

} // namespace

static bool TryRunMatMulU8U8ImeWithPackedB(const uint8_t *a,
                                          const uint8_t *b,
                                          int32_t *c,
                                          int n,
                                          int m,
                                          int k,
                                          int kstride,
                                          AliveThreadPool *pool,
                                          int startTid,
                                          int threadNum,
                                          int maxImeThreads,
                                          const std::shared_ptr<PackedB> &pb) {
    if (!pb) {
        return false;
    }

    std::vector<uint8_t> packedA;
    if (pb->kb == 0 || pb->data.empty()) {
        return false;
    }

    const size_t nb = div_up((size_t)n, IME_TM);
    const size_t kb = div_up((size_t)m, IME_TK);
    packedA.resize(nb * kb * IME_TILE_BYTES);
    packA_u8_4x8_parallel((size_t)n, (size_t)m, a, packedA.data(), pool, startTid, threadNum);

    const uint8_t *packedB_base = pb->data.data();
    const size_t packedB_kb = pb->kb;
    const size_t packedB_tile_bytes = IME_TILE_BYTES;

    const size_t tileN = IME_TN;
    const int maxThreadsByCols = std::max(1, std::min(maxImeThreads, (int)div_up((size_t)k, tileN)));

    int actualThreads = maxThreadsByCols;
    if (n == 1) {
        // Decode (n==1): avoid oversharding small K, where thread dispatch can dominate.
        if ((size_t)k <= 256) {
            actualThreads = 1;
        } else if ((size_t)k <= 1024) {
            actualThreads = std::min(2, maxThreadsByCols);
        } else if ((size_t)k <= 4096) {
            actualThreads = std::min(3, maxThreadsByCols);
        }
    }
    if (actualThreads <= 0) {
        actualThreads = 1;
    }

    // Round to tile width; when strip-unroll is enabled and the slice is big enough, align to
    // 16 columns to keep each thread slice friendly to the 4-tile (16-col) unrolled kernel.
    size_t alignN = tileN;
    if (should_use_ime_strip_unroll()) {
        const size_t groupN = tileN * 4;
        if ((size_t)k >= groupN * (size_t)actualThreads) {
            alignN = groupN;
        }
    }

    size_t per = div_up((size_t)k, (size_t)actualThreads);
    per = div_up(per, alignN) * alignN;
struct ImeMatMulOp : MultiThreadBaseOp {
        const uint8_t *a_orig;
        const uint8_t *b_orig;
        const uint8_t *packedA;
        const uint8_t *packedB;
        int32_t *c;
        size_t n, m, k, kstride;

        ImeMatMulOp(const uint8_t *a_orig,
                    const uint8_t *b_orig,
                    const uint8_t *packedA,
                    const uint8_t *packedB,
                    int32_t *c,
                    size_t n,
                    size_t m,
                    size_t k,
                    size_t kstride)
            : a_orig(a_orig),
              b_orig(b_orig),
              packedA(packedA),
              packedB(packedB),
              c(c),
              n(n),
              m(m),
              k(k),
              kstride(kstride) {}

        void ScalarFallback() {
            for (size_t row = 0; row < n; row++) {
                const uint8_t *in = a_orig + row * m;
                for (size_t col = 0; col < k; col++) {
                    const uint8_t *w = b_orig + col * m;
                    int32_t acc = 0;
                    for (size_t j = 0; j < m; j++) {
                        acc += (int32_t)in[j] * (int32_t)w[j];
                    }
                    c[row * kstride + col] = acc;
                }
            }
        }

        void Run() override {
#if ENABLE_VMADOT
            if (!cpu_is_ime_capable()) {
                ScalarFallback();
                return;
            }
            MatMulU8U8_vmadotu_packed(n, m, k, packedA, packedB, c, kstride);
#else
            ScalarFallback();
#endif
        }
    };

    std::vector<ImeMatMulOp *> ops;
    ops.reserve((size_t)actualThreads);

    size_t cur = 0;
    for (int t = 0; t < actualThreads; t++) {
        const size_t end = (t == actualThreads - 1) ? (size_t)k : std::min((size_t)k, cur + per);
        const size_t subK = end - cur;
        const size_t cb_start = cur / tileN;
        const uint8_t *packedB_sub = packedB_base + cb_start * packedB_kb * packedB_tile_bytes;

        ops.push_back(new ImeMatMulOp(a, b + cur * (size_t)m, packedA.data(), packedB_sub, c + cur, (size_t)n, (size_t)m, subK,
                                      (size_t)kstride));
        cur = end;
    }

    for (int t = 0; t < actualThreads; t++) {
        pool->PushOp(startTid + t, ops[t]);
    }
    for (int t = 0; t < actualThreads; t++) {
        pool->Wait(startTid + t);
        delete ops[t];
    }

    return true;
}

static bool TryRunMatMulU8U8RvvM1Parallel(const uint8_t *a,
                                         const uint8_t *b,
                                         int32_t *c,
                                         int m,
                                         int k,
                                         int kstride,
                                         AliveThreadPool *pool,
                                         int startTid,
                                         int threadNum) {
    if (a == nullptr || b == nullptr || c == nullptr || m <= 0 || k <= 0 || kstride <= 0) {
        return false;
    }
    if (!g_runtime_rvv) {
        return false;
    }

    if (pool == nullptr || threadNum <= 1) {
        MatMulU8U8_rvv_m1((size_t)m, (size_t)k, a, b, c, (size_t)kstride);
        return true;
    }

    const int poolSize = (int)pool->threads.size();
    if (startTid < 0 || startTid >= poolSize) {
        MatMulU8U8_rvv_m1((size_t)m, (size_t)k, a, b, c, (size_t)kstride);
        return true;
    }
    threadNum = std::min(threadNum, poolSize - startTid);
    if (threadNum <= 1) {
        MatMulU8U8_rvv_m1((size_t)m, (size_t)k, a, b, c, (size_t)kstride);
        return true;
    }

    int actualThreads = threadNum;
    if (k <= 256) {
        actualThreads = 1;
    } else if (k <= 1024) {
        actualThreads = std::min(2, threadNum);
    } else if (k <= 4096) {
        actualThreads = std::min(3, threadNum);
    }

    // Avoid creating more threads than output blocks.
    actualThreads = std::max(1, std::min(actualThreads, k));

    // Align each slice to 4 outputs to match the 4-col unroll in MatMulU8U8_rvv_m1().
    size_t per = div_up((size_t)k, (size_t)actualThreads);
    per = div_up(per, (size_t)4) * (size_t)4;

    struct RvvM1Op : MultiThreadBaseOp {
        const uint8_t *a;
        const uint8_t *b;
        int32_t *c;
        size_t m, k, kstride;

        RvvM1Op(const uint8_t *a, const uint8_t *b, int32_t *c, size_t m, size_t k, size_t kstride)
            : a(a), b(b), c(c), m(m), k(k), kstride(kstride) {}

        void Run() override { MatMulU8U8_rvv_m1(m, k, a, b, c, kstride); }
    };

    std::vector<RvvM1Op *> ops;
    ops.reserve((size_t)actualThreads);

    size_t cur = 0;
    for (int t = 0; t < actualThreads; t++) {
        const size_t end = (t == actualThreads - 1) ? (size_t)k : std::min((size_t)k, cur + per);
        const size_t subK = end - cur;
        if (subK == 0) {
            break;
        }
        ops.push_back(new RvvM1Op(a, b + cur * (size_t)m, c + cur, (size_t)m, subK, (size_t)kstride));
        cur = end;
    }

    for (size_t t = 0; t < ops.size(); t++) {
        pool->PushOp(startTid + (int)t, ops[t]);
    }
    for (size_t t = 0; t < ops.size(); t++) {
        pool->Wait(startTid + (int)t);
        delete ops[t];
    }

    return true;
}

bool TryRunMatMulU8U8Ime(const uint8_t *a,
                         const uint8_t *b,
                         int32_t *c,
                         int n,
                         int m,
                         int k,
                         int kstride,
                         AliveThreadPool *pool,
                         int startTid,
                         int threadNum) {
    if (pool == nullptr || threadNum <= 0) {
        return false;
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        return false;
    }
    if (n <= 0 || m <= 0 || k <= 0 || kstride <= 0) {
        return false;
    }

    const int poolSize = (int)pool->threads.size();
    if (startTid < 0 || startTid >= poolSize) {
        return false;
    }
    threadNum = std::min(threadNum, poolSize - startTid);
    if (threadNum <= 0) {
        return false;
    }

    // Decode (n==1): prefer FastLLM's existing tuned RVV path in `linear.cpp::MatMulInt8Int8()`.
    // Returning false here makes `RunLinearInt8Int8()` fall back to that implementation.
    if (n == 1) {
        return false;
    }

    std::call_once(g_ime_runtime_once, init_ime_runtime_once);

    // Below this point we rely on IME (vmadotu) instructions.
    if (!g_runtime_vmadotu) {
        return false;
    }

    if (!ensure_ime_selftest_ok(pool)) {
        return false;
    }

    // Only a small number of cores support IME; only use the pinned thread subset [0..3].
    const int imeThreadsAvail = std::max(0, 4 - startTid);
    const int maxImeThreads = std::min(threadNum, imeThreadsAvail);
    if (maxImeThreads <= 0) {
        return false;
    }

    auto pb = get_or_pack_b(b, (size_t)k, (size_t)m);
    if (!pb) {
        return false;
    }

    return TryRunMatMulU8U8ImeWithPackedB(a, b, c, n, m, k, kstride, pool, startTid, threadNum, maxImeThreads, pb);
}

bool TryRunMatMulU8U8Ime(const uint8_t *a,
                         Data &weight,
                         int32_t *c,
                         int n,
                         int m,
                         int k,
                         int kstride,
                         AliveThreadPool *pool,
                         int startTid,
                         int threadNum) {
    if (weight.cpuData == nullptr) {
        return false;
    }
    const uint8_t *b = (const uint8_t *)weight.cpuData;

    if (pool == nullptr || threadNum <= 0) {
        return false;
    }
    if (a == nullptr || c == nullptr) {
        return false;
    }
    if (n <= 0 || m <= 0 || k <= 0 || kstride <= 0) {
        return false;
    }

    const int poolSize = (int)pool->threads.size();
    if (startTid < 0 || startTid >= poolSize) {
        return false;
    }
    threadNum = std::min(threadNum, poolSize - startTid);
    if (threadNum <= 0) {
        return false;
    }

    if (n == 1) {
        return false;
    }

    std::call_once(g_ime_runtime_once, init_ime_runtime_once);

    // Below this point we rely on IME (vmadotu) instructions.
    if (!g_runtime_vmadotu) {
        return false;
    }

    if (!ensure_ime_selftest_ok(pool)) {
        return false;
    }

    // Only a small number of cores support IME; only use the pinned thread subset [0..3].
    const int imeThreadsAvail = std::max(0, 4 - startTid);
    const int maxImeThreads = std::min(threadNum, imeThreadsAvail);
    if (maxImeThreads <= 0) {
        return false;
    }

    auto pb = get_or_pack_b_attached(weight, b, (size_t)k, (size_t)m);
    if (!pb) {
        return false;
    }

    return TryRunMatMulU8U8ImeWithPackedB(a, b, c, n, m, k, kstride, pool, startTid, threadNum, maxImeThreads, pb);
}

void PrepackInt8MatMulPackedWeight(const uint8_t *b, int k, int m) {
    if (b == nullptr || k <= 0 || m <= 0) {
        return;
    }
    std::call_once(g_ime_runtime_once, init_ime_runtime_once);
    if (!g_runtime_vmadotu) {
        return;
    }
    (void)get_or_pack_b(b, (size_t)k, (size_t)m);
}

void PrepackInt8MatMulPackedWeight(Data &weight, int k, int m) {
    if (weight.cpuData == nullptr || k <= 0 || m <= 0) {
        return;
    }
    std::call_once(g_ime_runtime_once, init_ime_runtime_once);
    if (!g_runtime_vmadotu) {
        return;
    }
    (void)get_or_pack_b_attached(weight, (const uint8_t *)weight.cpuData, (size_t)k, (size_t)m);
}

void ClearInt8MatMulPackedWeightCache() {
    std::lock_guard<std::mutex> lock(g_packed_b_mutex);
    g_packed_b_cache.clear();
}

#else  // non-riscv build stubs

bool TryRunMatMulU8U8Ime(const uint8_t *a,
                         const uint8_t *b,
                         int32_t *c,
                         int n,
                         int m,
                         int k,
                         int kstride,
                         AliveThreadPool *pool,
                         int startTid,
                         int threadNum) {
    (void)a;
    (void)b;
    (void)c;
    (void)n;
    (void)m;
    (void)k;
    (void)kstride;
    (void)pool;
    (void)startTid;
    (void)threadNum;
    return false;
}

bool TryRunMatMulU8U8Ime(const uint8_t *a,
                         Data &weight,
                         int32_t *c,
                         int n,
                         int m,
                         int k,
                         int kstride,
                         AliveThreadPool *pool,
                         int startTid,
                         int threadNum) {
    (void)a;
    (void)weight;
    (void)c;
    (void)n;
    (void)m;
    (void)k;
    (void)kstride;
    (void)pool;
    (void)startTid;
    (void)threadNum;
    return false;
}

void PrepackInt8MatMulPackedWeight(const uint8_t *b, int k, int m) {
    (void)b;
    (void)k;
    (void)m;
}

void PrepackInt8MatMulPackedWeight(Data &weight, int k, int m) {
    (void)weight;
    (void)k;
    (void)m;
}

void ClearInt8MatMulPackedWeightCache() {}

#endif // __riscv + RVV

} // namespace fastllm
