#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Internal-only host-side attention capture for GGML_OP_SOFT_MAX and
// GGML_OP_FLASH_ATTN_EXT. CPU kernels copy selected post-softmax rows
// directly into `data` using [head][token][kv] layout.
struct ggml_soft_max_attn_capture {
    float * data;
    const uint32_t * token_index_map;
    uint32_t n_kv;
    uint32_t n_tokens;
    uint32_t n_selected;
    uint32_t n_head;
};

GGML_API int32_t ggml_soft_max_attn_capture_register(const struct ggml_soft_max_attn_capture * capture);
GGML_API bool    ggml_soft_max_attn_capture_get(int32_t capture_id, struct ggml_soft_max_attn_capture * capture);
GGML_API void    ggml_soft_max_attn_capture_unregister(int32_t capture_id);
GGML_API void    ggml_soft_max_set_attn_capture(struct ggml_tensor * tensor, int32_t capture_id);
GGML_API int32_t ggml_soft_max_get_attn_capture(const struct ggml_tensor * tensor);
GGML_API void    ggml_flash_attn_ext_set_attn_capture(struct ggml_tensor * tensor, int32_t capture_id);
GGML_API int32_t ggml_flash_attn_ext_get_attn_capture(const struct ggml_tensor * tensor);

#ifdef __cplusplus
}
#endif
