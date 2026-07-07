//
// SpaceMiT IME (vmadotu) helpers for FastLLM CPU int8 matmul.
//

#pragma once

#include <cstdint>

namespace fastllm {
class Data;
struct AliveThreadPool;

// Try to run U8xU8 -> I32 matmul using SpaceMiT IME (vmadotu) with packed weights.
// Returns true if IME path was taken, false to fall back to the default implementation.
bool TryRunMatMulU8U8Ime(const uint8_t *a,
                         const uint8_t *b,
                         int32_t *c,
                         int n,
                         int m,
                         int k,
                         int kstride,
                         AliveThreadPool *pool,
                         int startTid,
                         int threadNum);

// Overload that takes the weight object, allowing packedB to be stored in the weight's lifetime
// (no global map/lock in the hot path).
bool TryRunMatMulU8U8Ime(const uint8_t *a,
                         Data &weight,
                         int32_t *c,
                         int n,
                         int m,
                         int k,
                         int kstride,
                         AliveThreadPool *pool,
                         int startTid,
                         int threadNum);

// Prepack (and cache) weight matrix B=[k,m] for later IME reuse.
void PrepackInt8MatMulPackedWeight(const uint8_t *b, int k, int m);
void PrepackInt8MatMulPackedWeight(Data &weight, int k, int m);

// Clear the packed-weight cache (e.g., when unloading/reloading models).
void ClearInt8MatMulPackedWeightCache();
} // namespace fastllm
