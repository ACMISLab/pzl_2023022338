#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-model.h"

#include "../ggml/src/ggml-softmax-attn.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

#if defined(__riscv_vector) && !defined(USE_RVV)
#define USE_RVV 1
#endif

#if defined(USE_RVV) && (defined(__riscv_zvfh) || defined(__riscv_zvfhmin))
#define USE_RVV_FP16 1
#endif

#if defined(USE_RVV)
#include <riscv_vector.h>
#endif

static const llama_kv_cache_slot_info llama_kv_cache_slot_info_failed{false};

static bool dyn_kv_profile_env_enabled() {
    const char * value = std::getenv("LLAMA_KV_DYN_PROFILE");
    if (value == nullptr || value[0] == '\0') {
        return false;
    }

    return strcmp(value, "0") != 0 &&
           strcmp(value, "false") != 0 &&
           strcmp(value, "FALSE") != 0 &&
           strcmp(value, "off") != 0 &&
           strcmp(value, "OFF") != 0;
}

static uint32_t dyn_kv_profile_env_log_every() {
    const char * value = std::getenv("LLAMA_KV_DYN_PROFILE_EVERY");
    if (value == nullptr || value[0] == '\0') {
        return 32;
    }

    const long parsed = strtol(value, nullptr, 10);
    if (parsed <= 0) {
        return 32;
    }

    return (uint32_t) parsed;
}

static inline uint64_t dyn_kv_now_ns() {
    using clock = std::chrono::steady_clock;
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
}

static inline double dyn_kv_ns_to_ms(uint64_t ns) {
    return (double) ns / 1000000.0;
}

static inline uint32_t dyn_kv_clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) {
    return std::max(lo, std::min(v, hi));
}

static bool dyn_kv_prompt_protected_pos(
        llama_pos pos,
        llama_pos prompt_len,
        uint32_t n_sink,
        uint32_t n_query,
        uint32_t window_size) {
    if (prompt_len <= 0 || pos < 0 || pos >= prompt_len) {
        return false;
    }

    const uint32_t prompt_u = (uint32_t) prompt_len;
    uint32_t sink = std::min(n_sink > 0 ? n_sink : 16u, prompt_u);

    uint32_t prefix_keep = prompt_u / 8u;
    prefix_keep = dyn_kv_clamp_u32(prefix_keep, sink, 128u);
    if (prefix_keep < 16u && prompt_u >= 16u) prefix_keep = 16u;
    if (prefix_keep > prompt_u) prefix_keep = prompt_u;

    uint32_t query_len = n_query > 0 ? n_query : 64u;
    query_len = std::min(query_len, 256u);
    if (query_len > prompt_u - prefix_keep) {
        query_len = prompt_u - prefix_keep;
    }

    const uint32_t query_start = prompt_u - query_len;
    uint32_t neighbor_keep = dyn_kv_clamp_u32(window_size, 16u, 128u);
    if (neighbor_keep > query_start - prefix_keep) {
        neighbor_keep = query_start - prefix_keep;
    }
    const uint32_t neighbor_start = query_start - neighbor_keep;
    const uint32_t upos = (uint32_t) pos;

    return upos < prefix_keep ||
           upos >= query_start ||
           (upos >= neighbor_start && upos < query_start);
}

static uint32_t dyn_kv_prompt_protected_count(
        llama_pos prompt_len,
        uint32_t n_sink,
        uint32_t n_query,
        uint32_t window_size) {
    if (prompt_len <= 0) {
        return 0;
    }
    uint32_t count = 0;
    for (llama_pos pos = 0; pos < prompt_len; ++pos) {
        if (dyn_kv_prompt_protected_pos(pos, prompt_len, n_sink, n_query, window_size)) {
            count++;
        }
    }
    return count;
}

static inline void * dyn_kv_memcpy_bytes(void * dst, const void * src, size_t n) {
    if (n == 0 || dst == src) {
        return dst;
    }

#if defined(USE_RVV)
    uint8_t * d = (uint8_t *) dst;
    const uint8_t * s = (const uint8_t *) src;
    size_t i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e8m8(n - i);
        const vuint8m8_t v = __riscv_vle8_v_u8m8(s + i, vl);
        __riscv_vse8_v_u8m8(d + i, v, vl);
        i += vl;
    }
    return dst;
#else
    return memcpy(dst, src, n);
#endif
}

static inline void * dyn_kv_memmove_bytes(void * dst, const void * src, size_t n) {
    if (n == 0 || dst == src) {
        return dst;
    }

#if defined(USE_RVV)
    uint8_t * d = (uint8_t *) dst;
    const uint8_t * s = (const uint8_t *) src;

    if (d < s || d >= s + n) {
        size_t i = 0;
        while (i < n) {
            const size_t vl = __riscv_vsetvl_e8m8(n - i);
            const vuint8m8_t v = __riscv_vle8_v_u8m8(s + i, vl);
            __riscv_vse8_v_u8m8(d + i, v, vl);
            i += vl;
        }
    } else {
        size_t i = n;
        while (i > 0) {
            const size_t vl = __riscv_vsetvl_e8m8(i);
            i -= vl;
            const vuint8m8_t v = __riscv_vle8_v_u8m8(s + i, vl);
            __riscv_vse8_v_u8m8(d + i, v, vl);
        }
    }

    return dst;
#else
    return memmove(dst, src, n);
#endif
}

static inline void dyn_kv_memset0_bytes(void * dst, size_t n) {
    if (n == 0) {
        return;
    }

#if defined(USE_RVV)
    uint8_t * d = (uint8_t *) dst;
    size_t i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e8m8(n - i);
        const vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(d + i, vz, vl);
        i += vl;
    }
#else
    memset(dst, 0, n);
#endif
}

template<typename T>
static inline void dyn_kv_resize_zero_vector(std::vector<T> & v, size_t n) {
    v.resize(n);
    if (n > 0) {
        dyn_kv_memset0_bytes(v.data(), n * sizeof(T));
    }
}

bool llama_kv_cache_rvv_enabled() {
#if defined(USE_RVV)
    return true;
#else
    return false;
#endif
}

llama_kv_cache_unified::llama_kv_cache_unified(const llama_hparams & hparams, callbacks cbs) : hparams(hparams), cbs(std::move(cbs)) {
}

//
// llama_kv_cache_runq (per-layer compact KV metadata)
//

static llama_seq_id llama_runq_ubatch_seq0(const llama_ubatch & ubatch, uint32_t tidx) {
    if (!ubatch.seq_id || !ubatch.n_seq_id || ubatch.n_seqs == 0) {
        return -1;
    }

    if (ubatch.equal_seqs) {
        if (ubatch.n_seq_tokens == 0) {
            return -1;
        }

        const uint32_t s = tidx / ubatch.n_seq_tokens;
        if (s >= ubatch.n_seqs || ubatch.n_seq_id[s] < 1) {
            return -1;
        }

        return ubatch.seq_id[s][0];
    }

    if (ubatch.n_seq_id[tidx] < 1) {
        return -1;
    }

    return ubatch.seq_id[tidx][0];
}

static int32_t llama_runq_ubatch_n_seq_id(const llama_ubatch & ubatch, uint32_t tidx) {
    if (!ubatch.seq_id || !ubatch.n_seq_id || ubatch.n_seqs == 0) {
        return 0;
    }

    if (ubatch.equal_seqs) {
        if (ubatch.n_seq_tokens == 0) {
            return 0;
        }

        const uint32_t s = tidx / ubatch.n_seq_tokens;
        if (s >= ubatch.n_seqs) {
            return 0;
        }

        return ubatch.n_seq_id[s];
    }

    return ubatch.n_seq_id[tidx];
}

static float llama_runq_normalized_entropy(float entropy, uint32_t n_attn) {
    if (n_attn <= 1) {
        return 0.0f;
    }

    const float denom = log2f((float) n_attn);
    if (denom <= 1e-9f) {
        return 0.0f;
    }

    float value = entropy / denom;
    value = std::max(0.0f, std::min(1.0f, value));
    return value;
}

static bool llama_runq_should_sample_prefill_token(llama_pos pos, uint32_t prompt_len) {
    if (pos < 0 || prompt_len == 0) {
        return false;
    }

    const uint32_t pos_1based = (uint32_t) pos + 1u;
    const uint32_t sample_interval = std::max<uint32_t>(prompt_len / 4u, 1u);
    const uint32_t tail_start = prompt_len > 10u ? (prompt_len - 10u) : 1u;

    return pos_1based % sample_interval == 0u ||
           pos_1based == prompt_len ||
           pos_1based >= tail_start;
}

static uint32_t llama_runq_count_live_tokens_exact(
        const std::vector<llama_seq_id> & seq_ids,
        const std::vector<llama_pos> & positions,
        uint32_t used,
        llama_seq_id seq_id) {
    if (seq_id < 0) {
        return 0;
    }

    const uint32_t limit = std::min<uint32_t>(used, (uint32_t) std::min(seq_ids.size(), positions.size()));
    uint32_t count = 0;
    for (uint32_t i = 0; i < limit; ++i) {
        if (seq_ids[i] == seq_id && positions[i] >= 0) {
            count += 1;
        }
    }

    return count;
}

static std::vector<uint32_t> llama_runq_collect_prefill_sample_indices(
        const llama_ubatch & ubatch,
        const std::unordered_map<llama_seq_id, uint32_t> & prompt_len_by_seq) {
    std::vector<uint32_t> idx;
    idx.reserve(std::min<uint32_t>(ubatch.n_tokens, 16u * std::max<uint32_t>(ubatch.n_seqs, 1u)));

    if (ubatch.pos == nullptr) {
        return idx;
    }

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (llama_runq_ubatch_n_seq_id(ubatch, i) != 1) {
            continue;
        }

        const llama_seq_id seq_id = llama_runq_ubatch_seq0(ubatch, i);
        if (seq_id < 0) {
            continue;
        }

        auto it = prompt_len_by_seq.find(seq_id);
        if (it == prompt_len_by_seq.end() || it->second == 0) {
            continue;
        }

        if (llama_runq_should_sample_prefill_token(ubatch.pos[i], it->second)) {
            idx.push_back(i);
        }
    }

    return idx;
}

llama_kv_cache_runq::llama_kv_cache_runq(const llama_hparams & hparams, rope_factors_cb_t rope_factors_cb)
    : hparams(hparams), rope_factors_cb(std::move(rope_factors_cb)) {
    profile.enabled = dyn_kv_profile_env_enabled();
    profile.log_every = dyn_kv_profile_env_log_every();
}

bool llama_kv_cache_runq::init(
        const llama_model & model,
      const llama_cparams & cparams,
                ggml_type   type_k,
                ggml_type   type_v,
                 uint32_t   kv_size,
                     bool   offload) {
    const int32_t n_layer = hparams.n_layer;

    size = kv_size;
    this->type_k = type_k;
    this->type_v = type_v;
    v_trans = !cparams.flash_attn;

    used_l.assign((size_t) n_layer, 0);
    head_l.assign((size_t) n_layer, 0);
    n_kv_l.assign((size_t) n_layer, 0);
    pos_l.assign((size_t) n_layer, std::vector<llama_pos>(kv_size, -1));
    seq_id_l.assign((size_t) n_layer, std::vector<llama_seq_id>(kv_size, -1));
    dyn_data_l.assign((size_t) n_layer, std::vector<llama_kv_cache_token_data>(kv_size));
    seq_state_l.assign((size_t) n_layer, std::unordered_map<llama_seq_id, layer_seq_state>());
    clear_all_attn_captures();
    attn_capture_l.assign((size_t) n_layer, attn_capture_state());
    instruction_len_by_seq.clear();
    prompt_len_by_seq.clear();
    pending_seq_token_delta.clear();

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    k_l.clear();
    v_l.clear();
    k_l.reserve(n_layer);
    v_l.reserve(n_layer);

    for (int i = 0; i < n_layer; i++) {
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(i) + hparams.n_embd_k_s();
        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(i) + hparams.n_embd_v_s();

        ggml_backend_buffer_type_t buft;
        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);
        } else {
            buft = ggml_backend_cpu_buffer_type();
        }

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to create ggml context for runq kv cache\n", __func__);
            return false;
        }

        ggml_tensor * k = ggml_new_tensor_1d(ctx, type_k, (int64_t) n_embd_k_gqa * (int64_t) kv_size);
        ggml_tensor * v = ggml_new_tensor_1d(ctx, type_v, (int64_t) n_embd_v_gqa * (int64_t) kv_size);
        ggml_format_name(k, "runq_cache_k_l%d", i);
        ggml_format_name(v, "runq_cache_v_l%d", i);
        k_l.push_back(k);
        v_l.push_back(v);
    }

    for (auto it : ctx_map) {
        auto * buft = it.first;
        auto * ctx  = it.second;

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for runq kv cache\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

void llama_kv_cache_runq::rebuild_layer_live_tokens(size_t il) {
    if (il >= used_l.size()) {
        return;
    }

    auto & layer_states = seq_state_l[il];
    for (auto & kv : layer_states) {
        kv.second.live_tokens = 0;
    }

    for (uint32_t i = 0; i < used_l[il]; ++i) {
        const llama_seq_id seq_id = seq_id_l[il][i];
        if (seq_id < 0 || pos_l[il][i] < 0) {
            continue;
        }
        layer_states[seq_id].live_tokens += 1;
    }
}

int32_t llama_kv_cache_runq::get_n_tokens() const {
    return (int32_t) get_used_cells();
}

uint32_t llama_kv_cache_runq::get_used_cells() const {
    uint32_t m = 0;
    for (uint32_t u : used_l) {
        m = std::max(m, u);
    }
    return m;
}

void llama_kv_cache_runq::compact_layer_keep_indices(size_t il, const std::vector<uint32_t> & keep_indices) {
    GGML_ASSERT(il < used_l.size());
    GGML_ASSERT(il < k_l.size());
    GGML_ASSERT(il < v_l.size());

    bool identity = keep_indices.size() == used_l[il];
    for (size_t i = 0; identity && i < keep_indices.size(); ++i) {
        identity = keep_indices[i] == i;
    }
    if (identity) {
        return;
    }

    ggml_tensor * k = k_l[il];
    ggml_tensor * v = v_l[il];
    GGML_ASSERT(k != nullptr);
    GGML_ASSERT(v != nullptr);

    const uint32_t n_keep = (uint32_t) keep_indices.size();
    const uint32_t n_embd_k = hparams.n_embd_k_gqa((int) il) + hparams.n_embd_k_s();
    const uint32_t n_embd_v = hparams.n_embd_v_gqa((int) il) + hparams.n_embd_v_s();

    const size_t k_row_bytes = ggml_row_size(k->type, n_embd_k);
    const size_t v_row_bytes = ggml_row_size(v->type, n_embd_v);
    const size_t v_elem_size = ggml_type_size(v->type);

    std::vector<uint8_t> k_src(ggml_nbytes(k), 0);
    std::vector<uint8_t> k_dst(ggml_nbytes(k), 0);
    std::vector<uint8_t> v_src(ggml_nbytes(v), 0);
    std::vector<uint8_t> v_dst(ggml_nbytes(v), 0);

    ggml_backend_tensor_get(k, k_src.data(), 0, k_src.size());
    ggml_backend_tensor_get(v, v_src.data(), 0, v_src.size());

    std::vector<llama_pos> pos_new(size, (llama_pos) -1);
    std::vector<llama_seq_id> seq_new(size, (llama_seq_id) -1);
    std::vector<llama_kv_cache_token_data> dyn_new(size);

    if (v_trans) {
        GGML_ASSERT(v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_F32);
    }

    for (uint32_t dst = 0; dst < n_keep; ++dst) {
        const uint32_t src = keep_indices[dst];
        GGML_ASSERT(src < size);

        dyn_kv_memcpy_bytes(
                k_dst.data() + (size_t) dst * k_row_bytes,
                k_src.data() + (size_t) src * k_row_bytes,
                k_row_bytes);

        if (!v_trans) {
            dyn_kv_memcpy_bytes(
                    v_dst.data() + (size_t) dst * v_row_bytes,
                    v_src.data() + (size_t) src * v_row_bytes,
                    v_row_bytes);
        } else {
            for (uint32_t d = 0; d < n_embd_v; ++d) {
                const size_t src_off = ((size_t) d * (size_t) size + (size_t) src) * v_elem_size;
                const size_t dst_off = ((size_t) d * (size_t) size + (size_t) dst) * v_elem_size;
                dyn_kv_memcpy_bytes(v_dst.data() + dst_off, v_src.data() + src_off, v_elem_size);
            }
        }

        pos_new[dst] = pos_l[il][src];
        seq_new[dst] = seq_id_l[il][src];
        dyn_new[dst] = dyn_data_l[il][src];
    }

    ggml_backend_tensor_set(k, k_dst.data(), 0, k_dst.size());
    ggml_backend_tensor_set(v, v_dst.data(), 0, v_dst.size());

    pos_l[il].swap(pos_new);
    seq_id_l[il].swap(seq_new);
    dyn_data_l[il].swap(dyn_new);
}

void llama_kv_cache_runq::clear() {
    clear_all_attn_captures();
    std::fill(used_l.begin(), used_l.end(), 0);
    std::fill(head_l.begin(), head_l.end(), 0);
    std::fill(n_kv_l.begin(), n_kv_l.end(), 0);
    instruction_len_by_seq.clear();
    prompt_len_by_seq.clear();
    pending_seq_token_delta.clear();

    for (size_t il = 0; il < pos_l.size(); ++il) {
        std::fill(pos_l[il].begin(), pos_l[il].end(), (llama_pos) -1);
        std::fill(seq_id_l[il].begin(), seq_id_l[il].end(), (llama_seq_id) -1);
        std::fill(dyn_data_l[il].begin(), dyn_data_l[il].end(), llama_kv_cache_token_data());
        seq_state_l[il].clear();
    }

    for (auto & buf : bufs) {
        ggml_backend_buffer_clear(buf.get(), 0);
    }
}

void llama_kv_cache_runq::defrag() {
    // The runq backend keeps each layer compact already.
}

bool llama_kv_cache_runq::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    for (size_t il = 0; il < used_l.size(); ++il) {
        auto & keep_indices = scratch.keep_indices;
        keep_indices.clear();
        keep_indices.reserve(used_l[il]);

        for (uint32_t read = 0; read < used_l[il]; ++read) {
            const llama_seq_id sid = seq_id_l[il][read];
            const llama_pos pos = pos_l[il][read];
            const bool in_range = pos >= p0 && pos < p1;
            const bool match = in_range && (seq_id < 0 || sid == seq_id);

            if (!match) {
                keep_indices.push_back(read);
            }
        }

        compact_layer_keep_indices(il, keep_indices);
        used_l[il] = (uint32_t) keep_indices.size();
        head_l[il] = used_l[il];
        n_kv_l[il] = used_l[il];
        rebuild_layer_live_tokens(il);
    }

    if (seq_id >= 0) {
        bool still_present = false;
        for (size_t il = 0; il < used_l.size(); ++il) {
            if (llama_runq_count_live_tokens_exact(seq_id_l[il], pos_l[il], used_l[il], seq_id) > 0) {
                still_present = true;
                break;
            }
        }

        if (!still_present) {
            // Keep per-sequence request metadata across KV clearing. In llama-server a slot
            // typically sets instruction/prompt metadata first and then clears the old KV range
            // (`kv cache rm [0, end)`), so erasing these fields here loses the prompt length
            // needed by runq.c-style sampled prefill entropy collection. Explicit sequence reset
            // still clears them via reset_seq().
            for (auto & layer_states : seq_state_l) {
                layer_states.erase(seq_id);
            }
        }
    }

    return true;
}

void llama_kv_cache_runq::seq_cp(llama_seq_id, llama_seq_id, llama_pos, llama_pos) {
    // The runq backend does not support multi-owner KV cells.
}

void llama_kv_cache_runq::seq_keep(llama_seq_id seq_id) {
    for (size_t il = 0; il < used_l.size(); ++il) {
        auto & keep_indices = scratch.keep_indices;
        keep_indices.clear();
        keep_indices.reserve(used_l[il]);

        for (uint32_t read = 0; read < used_l[il]; ++read) {
            if (seq_id_l[il][read] == seq_id) {
                keep_indices.push_back(read);
            }
        }

        compact_layer_keep_indices(il, keep_indices);
        used_l[il] = (uint32_t) keep_indices.size();
        head_l[il] = used_l[il];
        n_kv_l[il] = used_l[il];
        rebuild_layer_live_tokens(il);
    }

    for (auto it = instruction_len_by_seq.begin(); it != instruction_len_by_seq.end();) {
        if (it->first != seq_id) {
            it = instruction_len_by_seq.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = prompt_len_by_seq.begin(); it != prompt_len_by_seq.end();) {
        if (it->first != seq_id) {
            it = prompt_len_by_seq.erase(it);
        } else {
            ++it;
        }
    }

    for (auto & layer_states : seq_state_l) {
        for (auto it = layer_states.begin(); it != layer_states.end();) {
            if (it->first != seq_id) {
                it = layer_states.erase(it);
            } else {
                ++it;
            }
        }
    }
}

void llama_kv_cache_runq::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (delta == 0) {
        return;
    }
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    for (size_t il = 0; il < used_l.size(); ++il) {
        for (uint32_t i = 0; i < used_l[il]; ++i) {
            if (seq_id_l[il][i] == seq_id && pos_l[il][i] >= p0 && pos_l[il][i] < p1) {
                pos_l[il][i] += delta;
            }
        }
    }
}

void llama_kv_cache_runq::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    for (size_t il = 0; il < used_l.size(); ++il) {
        for (uint32_t i = 0; i < used_l[il]; ++i) {
            if (seq_id_l[il][i] == seq_id && pos_l[il][i] >= p0 && pos_l[il][i] < p1) {
                pos_l[il][i] /= d;
            }
        }
    }
}

llama_pos llama_kv_cache_runq::seq_pos_max(llama_seq_id seq_id) {
    llama_pos result = 0;
    bool found = false;

    for (size_t il = 0; il < used_l.size(); ++il) {
        for (uint32_t i = 0; i < used_l[il]; ++i) {
            if (seq_id < 0 || seq_id_l[il][i] == seq_id) {
                result = std::max(result, pos_l[il][i]);
                found = true;
            }
        }
    }

    return found ? result : 0;
}

uint32_t llama_kv_cache_runq::get_head(int il) const {
    if (reserve_graph_mode) {
        return 0;
    }
    if (il < 0 || (size_t) il >= head_l.size()) {
        return 0;
    }
    return head_l[(size_t) il];
}

uint32_t llama_kv_cache_runq::get_n_kv(int il) const {
    if (reserve_graph_mode) {
        return size;
    }
    if (il < 0 || (size_t) il >= n_kv_l.size()) {
        return 0;
    }
    return n_kv_l[(size_t) il];
}

uint32_t llama_kv_cache_runq::get_used(int il) const {
    if (il < 0 || (size_t) il >= used_l.size()) {
        return 0;
    }
    return used_l[(size_t) il];
}

uint32_t llama_kv_cache_runq::get_max_n_kv() const {
    if (reserve_graph_mode) {
        return size;
    }
    uint32_t m = 0;
    for (uint32_t n_kv : n_kv_l) {
        m = std::max(m, n_kv);
    }
    return m;
}

void llama_kv_cache_runq::set_graph_reserve_mode(bool value) {
    reserve_graph_mode = value;
}

void llama_kv_cache_runq::reset_seq(llama_seq_id seq_id) {
    seq_rm(seq_id, -1, -1);
    instruction_len_by_seq.erase(seq_id);
    prompt_len_by_seq.erase(seq_id);
    for (auto & layer_states : seq_state_l) {
        layer_states.erase(seq_id);
    }
}

void llama_kv_cache_runq::set_instruction_len(llama_seq_id seq_id, uint32_t value) {
    instruction_len_by_seq[seq_id] = value;
    for (auto & layer_states : seq_state_l) {
        auto it = layer_states.find(seq_id);
        if (it != layer_states.end()) {
            it->second.instruction_len = (int32_t) value;
        }
    }
}

void llama_kv_cache_runq::set_prompt_len(llama_seq_id seq_id, uint32_t value) {
    if (seq_id < 0) {
        return;
    }

    prompt_len_by_seq[seq_id] = value;
}

uint32_t llama_kv_cache_runq::get_prompt_len(llama_seq_id seq_id) const {
    auto it = prompt_len_by_seq.find(seq_id);
    return it != prompt_len_by_seq.end() ? it->second : 0u;
}

void llama_kv_cache_runq::clear_attn_capture_layer(attn_capture_state & state) const {
    if (state.capture_id > 0) {
        ggml_soft_max_attn_capture_unregister(state.capture_id);
    }
    state.capture_id = 0;
    state.n_kv = 0;
    state.n_tok = 0;
    state.n_head = 0;
}

void llama_kv_cache_runq::clear_all_attn_captures() const {
    for (auto & state : attn_capture_l) {
        clear_attn_capture_layer(state);
    }
}

int32_t llama_kv_cache_runq::begin_attn_capture_layer(
        int il,
        uint32_t n_kv,
        uint32_t n_tokens,
        uint32_t n_head,
        const std::vector<uint32_t> & selected_tokens) const {
    if (il < 0 || (size_t) il >= attn_capture_l.size() || n_kv == 0 || n_tokens == 0 || n_head == 0 || selected_tokens.empty()) {
        return 0;
    }

    auto & state = attn_capture_l[(size_t) il];
    clear_attn_capture_layer(state);

    std::vector<uint32_t> token_index_map((size_t) n_tokens, UINT32_MAX);
    for (uint32_t sel = 0; sel < (uint32_t) selected_tokens.size(); ++sel) {
        const uint32_t tok = selected_tokens[(size_t) sel];
        if (tok >= n_tokens) {
            clear_attn_capture_layer(state);
            return 0;
        }
        token_index_map[(size_t) tok] = sel;
    }

    state.n_kv = n_kv;
    state.n_tok = (uint32_t) selected_tokens.size();
    state.n_head = n_head;
    state.data.assign((size_t) n_kv * (size_t) state.n_tok * (size_t) n_head, 0.0f);

    ggml_soft_max_attn_capture capture = {
        /*.data =*/ state.data.data(),
        /*.token_index_map =*/ token_index_map.data(),
        /*.n_kv =*/ n_kv,
        /*.n_tokens =*/ n_tokens,
        /*.n_selected =*/ state.n_tok,
        /*.n_head =*/ n_head,
    };

    state.capture_id = ggml_soft_max_attn_capture_register(&capture);
    if (state.capture_id <= 0) {
        clear_attn_capture_layer(state);
        state.data.clear();
        return 0;
    }

    return state.capture_id;
}

bool llama_kv_cache_runq::consume_attn_capture_layer(int il, const llama_ubatch & batch, float decay_lambda) {
    if (il < 0 || (size_t) il >= attn_capture_l.size()) {
        return false;
    }

    auto & state = attn_capture_l[(size_t) il];
    if (state.capture_id <= 0 || state.data.empty() || state.n_kv == 0 || state.n_tok == 0 || state.n_head == 0) {
        return false;
    }

    update_attn_layer(il, batch, state.data.data(), state.n_kv, state.n_tok, state.n_head, decay_lambda);
    clear_attn_capture_layer(state);
    return true;
}

bool llama_kv_cache_runq::seq_has_pending_prefill(llama_seq_id seq_id) const {
    if (seq_id < 0) {
        return false;
    }

    for (const auto & layer_states : seq_state_l) {
        auto it = layer_states.find(seq_id);
        if (it == layer_states.end() || !it->second.prefill_completed) {
            return true;
        }
    }

    return false;
}

bool llama_kv_cache_runq::kv_dyn_profile_enabled() const {
    return profile.enabled;
}

void llama_kv_cache_runq::kv_dyn_profile_record_attn_export(uint64_t ns) {
    if (!profile.enabled) {
        return;
    }

    profile.attn_export_calls += 1;
    profile.attn_export_ns += ns;
}

void llama_kv_cache_runq::kv_dyn_profile_record_query_export(uint64_t ns) {
    if (!profile.enabled) {
        return;
    }

    profile.query_export_calls += 1;
    profile.query_export_ns += ns;
}

void llama_kv_cache_runq::kv_dyn_profile_record_attn_update(uint64_t ns) {
    if (!profile.enabled) {
        return;
    }

    profile.attn_update_calls += 1;
    profile.attn_update_ns += ns;
}

void llama_kv_cache_runq::kv_dyn_profile_record_query_update(uint64_t ns) {
    if (!profile.enabled) {
        return;
    }

    profile.query_update_calls += 1;
    profile.query_update_ns += ns;
}

void llama_kv_cache_runq::kv_dyn_profile_record_mask_fill(uint64_t ns) {
    if (!profile.enabled) {
        return;
    }

    profile.mask_fill_calls += 1;
    profile.mask_fill_ns += ns;
}

void llama_kv_cache_runq::kv_dyn_profile_record_graph_build(uint64_t ns, uint32_t n_nodes) {
    if (!profile.enabled) {
        return;
    }

    profile.graph_build_calls += 1;
    profile.graph_build_ns += ns;
    profile.graph_last_nodes = n_nodes;
}

void llama_kv_cache_runq::kv_dyn_profile_record_graph_alloc(uint64_t ns, uint32_t n_splits) {
    if (!profile.enabled) {
        return;
    }

    profile.graph_alloc_calls += 1;
    profile.graph_alloc_ns += ns;
    profile.graph_last_splits = n_splits;
}

void llama_kv_cache_runq::kv_dyn_profile_record_graph_set_inputs(uint64_t ns) {
    if (!profile.enabled) {
        return;
    }

    profile.graph_set_inputs_calls += 1;
    profile.graph_set_inputs_ns += ns;
}

void llama_kv_cache_runq::kv_dyn_profile_record_graph_compute(uint64_t ns) {
    if (!profile.enabled) {
        return;
    }

    profile.graph_compute_calls += 1;
    profile.graph_compute_ns += ns;
}

void llama_kv_cache_runq::kv_dyn_profile_record_prompt(uint64_t ns, uint64_t evicted_tokens, bool fallback) {
    if (!profile.enabled) {
        return;
    }

    if (fallback) {
        profile.prompt_fallback_calls += 1;
        profile.prompt_fallback_ns += ns;
        profile.prompt_fallback_evicted_tokens += evicted_tokens;
    } else {
        profile.prompt_calls += 1;
        profile.prompt_ns += ns;
        profile.prompt_evicted_tokens += evicted_tokens;
    }
}

void llama_kv_cache_runq::kv_dyn_profile_record_hybrid(uint64_t ns, uint64_t evicted_tokens) {
    if (!profile.enabled) {
        return;
    }

    profile.hybrid_calls += 1;
    profile.hybrid_ns += ns;
    profile.hybrid_evicted_tokens += evicted_tokens;
}

void llama_kv_cache_runq::kv_dyn_profile_record_score(uint64_t ns, uint64_t evicted_tokens) {
    if (!profile.enabled) {
        return;
    }

    profile.score_calls += 1;
    profile.score_ns += ns;
    profile.score_evicted_tokens += evicted_tokens;
}

void llama_kv_cache_runq::kv_dyn_profile_maybe_log() {
    if (!profile.enabled) {
        return;
    }

    if (profile.apply_calls == 0) {
        return;
    }

    const bool prefill_first_log = profile.apply_prefill_calls > 0 && profile.last_log_apply_calls == 0;
    if (!prefill_first_log && profile.apply_calls - profile.last_log_apply_calls < profile.log_every) {
        return;
    }

    profile.last_log_apply_calls = profile.apply_calls;

    const double apply_ms = profile.apply_calls > 0 ? dyn_kv_ns_to_ms(profile.apply_ns) / (double) profile.apply_calls : 0.0;
    const double prompt_ms = profile.prompt_calls > 0 ? dyn_kv_ns_to_ms(profile.prompt_ns) / (double) profile.prompt_calls : 0.0;
    const double prompt_fb_ms = profile.prompt_fallback_calls > 0 ? dyn_kv_ns_to_ms(profile.prompt_fallback_ns) / (double) profile.prompt_fallback_calls : 0.0;
    const double hybrid_ms = profile.hybrid_calls > 0 ? dyn_kv_ns_to_ms(profile.hybrid_ns) / (double) profile.hybrid_calls : 0.0;
    const double score_ms = profile.score_calls > 0 ? dyn_kv_ns_to_ms(profile.score_ns) / (double) profile.score_calls : 0.0;
    const double attn_export_ms = profile.attn_export_calls > 0 ? dyn_kv_ns_to_ms(profile.attn_export_ns) / (double) profile.attn_export_calls : 0.0;
    const double attn_update_ms = profile.attn_update_calls > 0 ? dyn_kv_ns_to_ms(profile.attn_update_ns) / (double) profile.attn_update_calls : 0.0;
    const double query_export_ms = profile.query_export_calls > 0 ? dyn_kv_ns_to_ms(profile.query_export_ns) / (double) profile.query_export_calls : 0.0;
    const double query_update_ms = profile.query_update_calls > 0 ? dyn_kv_ns_to_ms(profile.query_update_ns) / (double) profile.query_update_calls : 0.0;
    const double mask_fill_ms = profile.mask_fill_calls > 0 ? dyn_kv_ns_to_ms(profile.mask_fill_ns) / (double) profile.mask_fill_calls : 0.0;
    const double graph_build_ms = profile.graph_build_calls > 0 ? dyn_kv_ns_to_ms(profile.graph_build_ns) / (double) profile.graph_build_calls : 0.0;
    const double graph_alloc_ms = profile.graph_alloc_calls > 0 ? dyn_kv_ns_to_ms(profile.graph_alloc_ns) / (double) profile.graph_alloc_calls : 0.0;
    const double graph_set_inputs_ms = profile.graph_set_inputs_calls > 0 ? dyn_kv_ns_to_ms(profile.graph_set_inputs_ns) / (double) profile.graph_set_inputs_calls : 0.0;
    const double graph_compute_ms = profile.graph_compute_calls > 0 ? dyn_kv_ns_to_ms(profile.graph_compute_ns) / (double) profile.graph_compute_calls : 0.0;

    LLAMA_LOG_INFO(
            "%s: [kv_dyn][profile] apply=%llu prefill=%llu decode=%llu decode_noop=%llu evicted=%llu | "
            "prompt=%llu fallback=%llu hybrid=%llu score=%llu | "
            "avg_ms apply=%.3f prompt=%.3f prompt_fb=%.3f hybrid=%.3f score=%.3f attn_export=%.3f attn_update=%.3f q_export=%.3f q_update=%.3f mask_fill=%.3f g_build=%.3f g_alloc=%.3f g_inputs=%.3f g_compute=%.3f | graph_last nodes=%llu splits=%llu\n",
            __func__,
            (unsigned long long) profile.apply_calls,
            (unsigned long long) profile.apply_prefill_calls,
            (unsigned long long) profile.apply_decode_calls,
            (unsigned long long) profile.apply_decode_noop_calls,
            (unsigned long long) profile.policy_evicted_tokens,
            (unsigned long long) profile.prompt_calls,
            (unsigned long long) profile.prompt_fallback_calls,
            (unsigned long long) profile.hybrid_calls,
            (unsigned long long) profile.score_calls,
            apply_ms,
            prompt_ms,
            prompt_fb_ms,
            hybrid_ms,
            score_ms,
            attn_export_ms,
            attn_update_ms,
            query_export_ms,
            query_update_ms,
            mask_fill_ms,
            graph_build_ms,
            graph_alloc_ms,
            graph_set_inputs_ms,
            graph_compute_ms,
            (unsigned long long) profile.graph_last_nodes,
            (unsigned long long) profile.graph_last_splits);
}

void llama_kv_cache_runq::kv_dyn_profile_record_apply(uint64_t ns, bool prefill, bool did_work, uint64_t evicted_tokens) {
    if (!profile.enabled) {
        return;
    }

    profile.apply_calls += 1;
    profile.apply_ns += ns;
    profile.policy_evicted_tokens += evicted_tokens;
    if (prefill) {
        profile.apply_prefill_calls += 1;
    } else {
        profile.apply_decode_calls += 1;
        if (!did_work) {
            profile.apply_decode_noop_calls += 1;
        }
    }

    kv_dyn_profile_maybe_log();
}

void llama_kv_cache_runq::update_attn_layer(
        int il,
        const llama_ubatch & batch,
        const float * attn,
        uint32_t n_kv,
        uint32_t n_tok,
        uint32_t n_head_attn,
        float decay_lambda) {
    const uint64_t t_start_ns = profile.enabled ? dyn_kv_now_ns() : 0;
    if (il < 0 || (size_t) il >= used_l.size() || attn == nullptr || n_kv == 0 || n_tok == 0 || n_head_attn == 0) {
        return;
    }

    decay_lambda = std::max(0.0f, std::min(1.0f, decay_lambda));

    auto & dyn_data = dyn_data_l[(size_t) il];
    auto & layer_states = seq_state_l[(size_t) il];
    const uint32_t n_update = std::min(n_kv, n_kv_l[(size_t) il]);
    const std::vector<uint32_t> sample_idx = n_tok != batch.n_tokens
            ? llama_runq_collect_prefill_sample_indices(batch, prompt_len_by_seq)
            : std::vector<uint32_t>();
    const bool attn_is_sampled_prefill = n_tok != batch.n_tokens && sample_idx.size() == (size_t) n_tok;
    const uint32_t t0 = !attn_is_sampled_prefill && batch.n_tokens > n_tok ? (batch.n_tokens - n_tok) : 0;

    for (uint32_t t = 0; t < n_tok; ++t) {
        const uint32_t tok_idx = attn_is_sampled_prefill ? sample_idx[(size_t) t] : (t0 + t);
        if (tok_idx >= batch.n_tokens) {
            continue;
        }
        if (llama_runq_ubatch_n_seq_id(batch, tok_idx) != 1) {
            continue;
        }

        const llama_seq_id seq_id = llama_runq_ubatch_seq0(batch, tok_idx);
        if (seq_id < 0) {
            continue;
        }

        auto & st = layer_states[seq_id];
        auto it_inst = instruction_len_by_seq.find(seq_id);
        if (it_inst != instruction_len_by_seq.end()) {
            st.instruction_len = (int32_t) it_inst->second;
        }

        const float * attn_col = attn + (size_t) t * (size_t) n_kv;
        if (st.prefill_completed) {
            for (uint32_t i = 0; i < n_update; ++i) {
                if (seq_id_l[(size_t) il][i] != seq_id || pos_l[(size_t) il][i] < 0) {
                    continue;
                }

                float avg_att = attn_col[i];
                if (n_head_attn > 1) {
                    float sum_att = 0.0f;
                    for (uint32_t h = 0; h < n_head_attn; ++h) {
                        const float * head_attn_col = attn + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) n_kv;
                        sum_att += head_attn_col[i];
                    }
                    avg_att = sum_att / (float) n_head_attn;
                }
                llama_kv_cache_token_data & td = dyn_data[i];
                td.accumulated_weight = td.accumulated_weight * decay_lambda + avg_att;
                if (avg_att > 0.05f) {
                    td.access_frequency += 1.0f;
                }
                const float diff = avg_att - td.prev_attention;
                td.attention_trend = td.attention_trend > 0.0f ? 0.7f * td.attention_trend + 0.3f * diff : diff;
                td.prev_attention = avg_att;
            }
            continue;
        }

        // runq.c computes normalized entropy per head and then averages across heads.
        // Using entropy(mean(attn)) is not equivalent to mean(entropy(attn_head)).
        llama_pos visible_pos = -1;
        if (batch.pos != nullptr) {
            visible_pos = batch.pos[tok_idx];
        } else {
            const uint64_t cell_idx = (uint64_t) used_l[(size_t) il] + (uint64_t) tok_idx;
            if (cell_idx < pos_l[(size_t) il].size()) {
                visible_pos = pos_l[(size_t) il][(size_t) cell_idx];
            }
        }
        float accumulated_entropy = 0.0f;
        uint32_t valid_heads = 0;
        for (uint32_t h = 0; h < n_head_attn; ++h) {
            const float * head_attn_col = attn + ((size_t) h * (size_t) n_tok + (size_t) t) * (size_t) n_kv;
            float head_entropy = 0.0f;
            uint32_t n_seq_attn = 0;

            for (uint32_t i = 0; i < n_update; ++i) {
                if (seq_id_l[(size_t) il][i] != seq_id || pos_l[(size_t) il][i] < 0) {
                    continue;
                }
                if (visible_pos >= 0 && pos_l[(size_t) il][i] > visible_pos) {
                    continue;
                }

                const float p = head_attn_col[i];
                if (p > 0.0f) {
                    head_entropy -= p * log2f(p);
                }
                n_seq_attn += 1;
            }

            if (n_seq_attn > 0) {
                accumulated_entropy += llama_runq_normalized_entropy(head_entropy, n_seq_attn);
                valid_heads += 1;
            }
        }

        if (valid_heads > 0) {
            st.average_attention_entropy = accumulated_entropy / (float) valid_heads;
            st.entropy_samples += 1;
        }
    }

    if (profile.enabled) {
        kv_dyn_profile_record_attn_update(dyn_kv_now_ns() - t_start_ns);
    }
}

void llama_kv_cache_runq::update_query_layer(
        int il,
        const llama_ubatch & batch,
        const float * q,
        uint32_t dim,
        uint32_t n_tok,
        uint32_t query_cap,
        uint32_t recent_q_len) {
    const uint64_t t_start_ns = profile.enabled ? dyn_kv_now_ns() : 0;
    if (il < 0 || (size_t) il >= seq_state_l.size() || q == nullptr || dim == 0 || n_tok == 0 || query_cap == 0) {
        return;
    }

    const int default_instruction_len = query_cap > recent_q_len ? (int) (query_cap - recent_q_len) : 0;
    auto & layer_states = seq_state_l[(size_t) il];

    std::unordered_map<llama_seq_id, int32_t> count_by_seq;
    count_by_seq.reserve(batch.n_tokens);
    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        if (llama_runq_ubatch_n_seq_id(batch, i) != 1) {
            continue;
        }
        const llama_seq_id seq_id = llama_runq_ubatch_seq0(batch, i);
        if (seq_id >= 0) {
            count_by_seq[seq_id] += 1;
        }
    }

    std::unordered_map<llama_seq_id, int32_t> skip_by_seq;
    skip_by_seq.reserve(count_by_seq.size());
    for (const auto & kv : count_by_seq) {
        const int32_t count = kv.second;
        const int32_t keep_n = (int32_t) std::min<uint32_t>((uint32_t) count, query_cap);
        skip_by_seq[kv.first] = count - keep_n;
    }

    std::vector<llama_seq_id> selected_seq;
    std::vector<uint32_t> selected_idx;
    selected_seq.reserve((size_t) n_tok);
    selected_idx.reserve((size_t) n_tok);
    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        if (llama_runq_ubatch_n_seq_id(batch, i) != 1) {
            continue;
        }

        const llama_seq_id seq_id = llama_runq_ubatch_seq0(batch, i);
        if (seq_id < 0) {
            continue;
        }

        auto it = skip_by_seq.find(seq_id);
        if (it == skip_by_seq.end()) {
            continue;
        }
        if (it->second > 0) {
            it->second -= 1;
            continue;
        }

        selected_seq.push_back(seq_id);
        selected_idx.push_back(i);
    }

    const bool q_is_full_batch = n_tok == batch.n_tokens;
    const uint32_t n_sel = (uint32_t) std::min<size_t>((size_t) (q_is_full_batch ? batch.n_tokens : n_tok), selected_seq.size());
    for (uint32_t t = 0; t < n_sel; ++t) {
        const llama_seq_id seq_id = selected_seq[(size_t) t];
        auto & st = layer_states[seq_id];
        if (st.prefill_completed) {
            continue;
        }

        auto it_inst = instruction_len_by_seq.find(seq_id);
        const int instruction_len = it_inst != instruction_len_by_seq.end() ? (int) it_inst->second : default_instruction_len;
        st.instruction_len = instruction_len;

        const uint32_t seq_cap = (uint32_t) std::max(0, instruction_len) + recent_q_len;
        if (seq_cap == 0) {
            continue;
        }

        if (st.query_cache_dim != dim || st.query_cache_cap != seq_cap || st.query_cache.size() != (size_t) dim * (size_t) seq_cap) {
            st.query_cache.assign((size_t) dim * (size_t) seq_cap, 0.0f);
            st.query_cache_dim  = dim;
            st.query_cache_cap  = seq_cap;
            st.query_cache_size = 0;
            st.query_cache_head = 0;
        }

        const uint32_t q_row = q_is_full_batch ? selected_idx[(size_t) t] : t;
        if (q_row >= n_tok) {
            continue;
        }

        const float * src = q + (size_t) q_row * (size_t) dim;
        uint32_t dst_slot = 0;
        if (st.query_cache_size < st.query_cache_cap) {
            dst_slot = (st.query_cache_head + st.query_cache_size) % st.query_cache_cap;
            st.query_cache_size += 1;
        } else {
            dst_slot = st.query_cache_head;
            st.query_cache_head = (st.query_cache_head + 1) % st.query_cache_cap;
        }

        dyn_kv_memcpy_bytes(st.query_cache.data() + (size_t) dst_slot * (size_t) dim, src, (size_t) dim * sizeof(float));
    }

    if (profile.enabled) {
        kv_dyn_profile_record_query_update(dyn_kv_now_ns() - t_start_ns);
    }
}

bool llama_kv_cache_runq::batch_has_pending_prefill(const llama_ubatch & batch) const {
    if (seq_state_l.empty() || batch.n_tokens == 0) {
        return false;
    }

    std::unordered_set<llama_seq_id> seen_seq;
    seen_seq.reserve(batch.n_tokens);

    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        if (llama_runq_ubatch_n_seq_id(batch, i) != 1) {
            continue;
        }

        const llama_seq_id seq_id = llama_runq_ubatch_seq0(batch, i);
        if (seq_id < 0) {
            continue;
        }

        if (!seen_seq.insert(seq_id).second) {
            continue;
        }

        for (const auto & layer_states : seq_state_l) {
            auto it = layer_states.find(seq_id);
            if (it == layer_states.end() || !it->second.prefill_completed) {
                return true;
            }
        }
    }

    return false;
}

bool llama_kv_cache_runq::prepare_ubatch(const llama_ubatch & batch) {
    clear_all_attn_captures();
    pending_seq_token_delta.clear();

    if (batch.n_tokens == 0) {
        return true;
    }

    for (size_t il = 0; il < used_l.size(); ++il) {
        const uint32_t used = used_l[il];
        if ((uint64_t) used + (uint64_t) batch.n_tokens > (uint64_t) size) {
            pending_seq_token_delta.clear();
            return false;
        }

        head_l[il] = used;
        n_kv_l[il] = used + batch.n_tokens;

        for (uint32_t i = 0; i < batch.n_tokens; ++i) {
            const uint32_t dst = used + i;
            pos_l[il][dst] = batch.pos ? batch.pos[i] : (llama_pos) dst;
            seq_id_l[il][dst] = llama_runq_ubatch_n_seq_id(batch, i) == 1 ? llama_runq_ubatch_seq0(batch, i) : -1;
            dyn_data_l[il][dst] = llama_kv_cache_token_data();
        }
    }

    pending_seq_token_delta.reserve(batch.n_tokens);
    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        if (llama_runq_ubatch_n_seq_id(batch, i) != 1) {
            continue;
        }

        const llama_seq_id seq_id = llama_runq_ubatch_seq0(batch, i);
        if (seq_id >= 0) {
            pending_seq_token_delta[seq_id] += 1;
        }
    }

    return true;
}

void llama_kv_cache_runq::commit_ubatch() {
    clear_all_attn_captures();
    for (size_t il = 0; il < used_l.size(); ++il) {
        used_l[il] = n_kv_l[il];
        head_l[il] = used_l[il];

        if (!pending_seq_token_delta.empty()) {
            auto & layer_states = seq_state_l[il];
            for (const auto & kv : pending_seq_token_delta) {
                layer_states[kv.first].live_tokens += kv.second;
            }
        }
    }

    pending_seq_token_delta.clear();
}

void llama_kv_cache_runq::discard_ubatch() {
    clear_all_attn_captures();
    for (size_t il = 0; il < used_l.size(); ++il) {
        for (uint32_t i = used_l[il]; i < n_kv_l[il]; ++i) {
            pos_l[il][i] = -1;
            seq_id_l[il][i] = -1;
            dyn_data_l[il][i] = llama_kv_cache_token_data();
        }
        head_l[il] = used_l[il];
        n_kv_l[il] = used_l[il];
    }

    pending_seq_token_delta.clear();
}

llama_pos llama_kv_cache_runq::cell_pos(int il, uint32_t idx) const {
    if (il < 0 || (size_t) il >= pos_l.size() || idx >= pos_l[(size_t) il].size()) {
        return -1;
    }
    return pos_l[(size_t) il][idx];
}

bool llama_kv_cache_runq::cell_has_seq_id(int il, uint32_t idx, llama_seq_id seq_id) const {
    if (il < 0 || (size_t) il >= seq_id_l.size() || idx >= seq_id_l[(size_t) il].size()) {
        return false;
    }
    return seq_id_l[(size_t) il][idx] == seq_id;
}

bool llama_kv_cache_unified::init(
        const llama_model & model,
      const llama_cparams & cparams,
                ggml_type   type_k,
                ggml_type   type_v,
                 uint32_t   kv_size,
                     bool   offload) {
    const int32_t n_layer = hparams.n_layer;

    has_shift = false;

    recurrent = llama_model_is_recurrent(&model);
    v_trans   = !recurrent && !cparams.flash_attn;
    can_shift = !recurrent && model.arch != LLM_ARCH_DEEPSEEK2; // not supported due to MLA

    LLAMA_LOG_INFO("%s: kv_size = %d, offload = %d, type_k = '%s', type_v = '%s', n_layer = %d, can_shift = %d\n",
            __func__, kv_size, offload, ggml_type_name(type_k), ggml_type_name(type_v), n_layer, can_shift);

    head = 0;
    size = kv_size;
    used = 0;

    this->type_k = type_k;
    this->type_v = type_v;

    cells.clear();
    cells.resize(kv_size);

    dyn_kv_data.clear();
    dyn_kv_data.resize(kv_size);

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    k_l.reserve(n_layer);
    v_l.reserve(n_layer);

    for (int i = 0; i < n_layer; i++) {
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(i) + hparams.n_embd_k_s();
        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(i) + hparams.n_embd_v_s();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft;
        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        } else {
            buft = ggml_backend_cpu_buffer_type();
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: n_embd_k_gqa = %d, n_embd_v_gqa = %d, dev = %s\n", __func__,
                i, n_embd_k_gqa, n_embd_v_gqa, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to create ggml context for kv cache\n", __func__);
            return false;
        }

        ggml_tensor * k = ggml_new_tensor_1d(ctx, type_k, n_embd_k_gqa*kv_size);
        ggml_tensor * v = ggml_new_tensor_1d(ctx, type_v, n_embd_v_gqa*kv_size);
        ggml_format_name(k, "cache_k_l%d", i);
        ggml_format_name(v, "cache_v_l%d", i);
        k_l.push_back(k);
        v_l.push_back(v);
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto it : ctx_map) {
        auto * buft = it.first;
        auto * ctx  = it.second;

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for kv cache\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
        bufs.emplace_back(buf);
    }

    return true;
}

int32_t llama_kv_cache_unified::get_n_tokens() const {
    int32_t result = 0;

    for (uint32_t i = 0; i < size; i++) {
        result += cells[i].seq_id.size();
    }

    return result;
}

uint32_t llama_kv_cache_unified::get_used_cells() const {
    return used;
}

size_t llama_kv_cache_unified::total_size() const {
    size_t size = 0;
    for (const auto & buf : bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

llama_pos llama_kv_cache_unified::pos_max() const {
    llama_pos pos_max = -1;
    for (const auto & cell : cells) {
        pos_max = std::max(pos_max, cell.pos);
    }

    return pos_max;
}

void llama_kv_cache_unified::clear() {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
    }
    head = 0;
    used = 0;

    if (dyn_kv_data.size() != size) {
        dyn_kv_data.resize(size);
    }
    for (uint32_t i = 0; i < size; ++i) {
        dyn_kv_data[i] = llama_kv_cache_token_data();
    }

    for (auto & buf : bufs) {
        ggml_backend_buffer_clear(buf.get(), 0);
    }

    // Any prefill clustering state becomes invalid once the cache is cleared.
    dyn_kv_cluster_reset_all();
}

bool llama_kv_cache_unified::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // models like Mamba or RWKV can't have a state partially erased
    if (recurrent) {
        if (seq_id >= (int64_t) size) {
            // could be fatal
            return false;
        }
        if (0 <= seq_id) {
            int32_t & tail_id = cells[seq_id].tail;
            if (tail_id >= 0) {
                const llama_kv_cell & cell = cells[tail_id];
                // partial intersection is invalid
                if ((0 < p0 && p0 <= cell.pos) || (0 < p1 && p1 <= cell.pos)) {
                    return false;
                }
                // invalidate tails which will be cleared
                if (p0 <= cell.pos && cell.pos < p1) {
                    tail_id = -1;
                }
            }
        } else {
            // seq_id is negative, then the range should include everything or nothing
            if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
                return false;
            }
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }

                cells[i].pos = -1;
                cells[i].src = -1;

                if (i < dyn_kv_data.size()) {
                    dyn_kv_data[i] = llama_kv_cache_token_data();
                }

                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return true;
}

void llama_kv_cache_unified::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (recurrent) {
        if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
            llama_kv_cell & tail_src = cells[seq_id_src];
            llama_kv_cell & tail_dst = cells[seq_id_dst];
            if (tail_dst.tail >= 0) {
                // clear destination seq_id if it wasn't empty
                llama_kv_cell & cell_dst = cells[tail_dst.tail];

                cell_dst.seq_id.erase(seq_id_dst);
                tail_dst.tail = -1;
                if (cell_dst.seq_id.empty()) {
                    cell_dst.pos = -1;
                    cell_dst.delta = -1;
                    cell_dst.src = -1;
                    used -= 1;
                }
            }
            if (tail_src.tail >= 0) {
                llama_kv_cell & cell_src = cells[tail_src.tail];

                cell_src.seq_id.insert(seq_id_dst);
                tail_dst.tail = tail_src.tail;
            }
        }

        return;
    }

    // otherwise, this is the KV of a Transformer-like model
    head = 0;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id_src) && cells[i].pos >= p0 && cells[i].pos < p1) {
            cells[i].seq_id.insert(seq_id_dst);
        }
    }
}

void llama_kv_cache_unified::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if (recurrent && (llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();
            if (i < dyn_kv_data.size()) {
                dyn_kv_data[i] = llama_kv_cache_token_data();
            }

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache_unified::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (delta == 0) {
        return;
    }

    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    if (recurrent) {
        // for Mamba-like or RWKV models, only the pos needs to be shifted
        if (0 <= seq_id && seq_id < (int64_t) size) {
            const int32_t tail_id = cells[seq_id].tail;
            if (tail_id >= 0) {
                llama_kv_cell & cell = cells[tail_id];
                if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                    cell.pos += delta;
                }
            }
        }
        return;
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id) && cells[i].pos >= p0 && cells[i].pos < p1) {
            has_shift = true;
            cells[i].pos   += delta;
            cells[i].delta += delta;

            if (cells[i].pos < 0) {
                if (!cells[i].is_empty()) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].seq_id.clear();
                if (i < dyn_kv_data.size()) {
                    dyn_kv_data[i] = llama_kv_cache_token_data();
                }
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != size ? new_head : 0;
}

void llama_kv_cache_unified::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    if (recurrent) {
        // for Mamba-like or RWKV models, only the pos needs to be changed
        if (0 <= seq_id && seq_id < (int64_t) size) {
            const int32_t tail_id = cells[seq_id].tail;
            if (tail_id >= 0) {
                llama_kv_cell & cell = cells[tail_id];
                if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                    cell.pos /= d;
                }
            }
        }

        return;
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id) && cells[i].pos >= p0 && cells[i].pos < p1) {
            has_shift = true;

            {
                llama_pos p_old = cells[i].pos;
                cells[i].pos   /= d;
                cells[i].delta += cells[i].pos - p_old;
            }
        }
    }
}

void llama_kv_cache_unified::dyn_kv_reset() {
    if (dyn_kv_data.size() != size) {
        dyn_kv_data.resize(size);
    }

    for (uint32_t i = 0; i < size; ++i) {
        dyn_kv_data[i] = llama_kv_cache_token_data();
    }
}

void llama_kv_cache_unified::dyn_kv_update(const float * attn, uint32_t n_attn, float decay_lambda) {
    if (attn == nullptr || size == 0) {
        return;
    }

    if (dyn_kv_data.size() != size) {
        dyn_kv_data.resize(size);
    }

    decay_lambda = std::max(0.0f, std::min(1.0f, decay_lambda));

    const uint32_t n_update = std::min(n_attn, size);

    for (uint32_t i = 0; i < n_update; ++i) {
        const float avg_att = attn[i];

        llama_kv_cache_token_data & td = dyn_kv_data[i];

        // Time-decayed accumulation: A_t = A_{t-1} * lambda + attn_t
        td.accumulated_weight = td.accumulated_weight * decay_lambda + avg_att;

        // Access frequency: count "high attention" events.
        if (avg_att > 0.05f) {
            td.access_frequency += 1.0f;
        }

        // Trend: current attention - previous attention, with smoothing.
        const float diff = avg_att - td.prev_attention;
        td.attention_trend = td.attention_trend > 0.0f ? 0.7f * td.attention_trend + 0.3f * diff : diff;
        td.prev_attention = avg_att;
    }
}

void llama_kv_cache_unified::dyn_kv_update_seq(llama_seq_id seq_id, const float * attn, uint32_t n_attn, float decay_lambda) {
    if (attn == nullptr || size == 0) {
        return;
    }

    if (dyn_kv_data.size() != size) {
        dyn_kv_data.resize(size);
    }

    decay_lambda = std::max(0.0f, std::min(1.0f, decay_lambda));

    const uint32_t n_update = std::min(n_attn, size);

    for (uint32_t i = 0; i < n_update; ++i) {
        const llama_kv_cell & cell = cells[i];
        if (cell.pos < 0 || cell.is_empty() || !cell.has_seq_id(seq_id)) {
            continue;
        }

        const float avg_att = attn[i];

        llama_kv_cache_token_data & td = dyn_kv_data[i];

        // Time-decayed accumulation: A_t = A_{t-1} * lambda + attn_t
        td.accumulated_weight = td.accumulated_weight * decay_lambda + avg_att;

        // Access frequency: count "high attention" events.
        if (avg_att > 0.05f) {
            td.access_frequency += 1.0f;
        }

        // Trend: current attention - previous attention, with smoothing.
        const float diff = avg_att - td.prev_attention;
        td.attention_trend = td.attention_trend > 0.0f ? 0.7f * td.attention_trend + 0.3f * diff : diff;
        td.prev_attention = avg_att;
    }
}

uint32_t llama_kv_cache_unified::dyn_kv_evict(
        llama_seq_id seq_id,
        llama_pos    cur_pos,
        uint32_t     target_used,
        uint32_t     n_sink,
        uint32_t     n_recent,
        int          branch_mode,
        uint32_t     ctx_len) {
    if (recurrent) {
        return 0;
    }

    if (size == 0) {
        return 0;
    }

    if (dyn_kv_data.size() != size) {
        dyn_kv_data.resize(size);
    }

    ctx_len = std::max(1u, ctx_len);

    // Only consider cells exclusively owned by this sequence, since freeing shared cells would not
    // reduce `used` and could break other sequences.
    uint32_t used_seq = 0;
    for (uint32_t i = 0; i < size; ++i) {
        const llama_kv_cell & cell = cells[i];
        if (cell.pos < 0 || cell.is_empty()) {
            continue;
        }
        if (!cell.has_seq_id(seq_id) || cell.seq_id.size() != 1) {
            continue;
        }
        used_seq++;
    }

    if (target_used >= used_seq) {
        return 0;
    }

    uint32_t n_evict = used_seq - target_used;

    // Clamp to known modes (default to Branch 3-style weights).
    branch_mode = branch_mode == 1 ? 1 : 3;

    llama_pos prompt_len = cur_pos + 1;
    uint32_t protect_query = n_recent;
    auto it_cluster_state = dyn_kv_clusters.find(seq_id);
    if (it_cluster_state != dyn_kv_clusters.end() && it_cluster_state->second.prompt_len > 0) {
        prompt_len = it_cluster_state->second.prompt_len;
        if (it_cluster_state->second.instruction_len > 0) {
            protect_query = it_cluster_state->second.instruction_len;
        }
    }

    struct candidate {
        uint32_t  idx;
        llama_pos pos;
        float     score;
    };

    std::vector<candidate> candidates;
    candidates.reserve(used);

    for (uint32_t i = 0; i < size; ++i) {
        const llama_kv_cell & cell = cells[i];

        if (cell.pos < 0 || cell.is_empty()) {
            continue;
        }

        // Only evict cells exclusively owned by this sequence, so freeing actually reduces `used`.
        if (!cell.has_seq_id(seq_id) || cell.seq_id.size() != 1) {
            continue;
        }

        // Hard protection: prompt-protected set.
        if (dyn_kv_prompt_protected_pos(cell.pos, prompt_len, n_sink, protect_query, n_recent)) {
            continue;
        }

        // Hard protection: recent tokens (keep the last `n_recent` tokens, inclusive of the boundary).
        if (n_recent > 0 && cur_pos >= 0 && cell.pos >= 0) {
            const llama_pos age = cur_pos - cell.pos;
            if (age >= 0 && age <= (llama_pos) n_recent) {
                continue;
            }
        }

        const llama_kv_cache_token_data & td = dyn_kv_data[i];

        // ---- Multi-dimensional token score (inspired by llama2.c-kv-our-yh0+yh2+yh3) ----
        // score = alpha*accum + beta*recent + epsilon*(trend + access)  (higher = keep)
        float alpha, beta, epsilon;
        if (branch_mode == 1) {
            alpha   = 0.35f;
            beta    = 0.15f;
            epsilon = 0.30f;
        } else {
            alpha   = 0.30f;
            beta    = 0.15f;
            epsilon = 0.25f;
        }

        // Recent position bonus (exponential decay).
        float recent_bonus = 0.0f;
        const float recent_window = n_recent > 0 ? (float) n_recent : 64.0f;
        if (cur_pos >= 0 && cell.pos >= 0) {
            const llama_pos age = cur_pos - cell.pos;
            if (age >= 0) {
                recent_bonus = expf(-(float) age / recent_window);
            }
        }

        // Predictive value (trend) + access frequency (normalized).
        float predictive_and_access = 0.0f;

        if (td.attention_trend > 0.0f) {
            predictive_and_access += std::min(td.attention_trend * 10.0f, 1.0f);
        }

        // Align with runq.c: normalize by max context length (seq_len), not the current position.
        const float denom = std::max(1.0f, (float) ctx_len);
        const float access_ratio = std::min(td.access_frequency / denom, 1.0f);
        predictive_and_access += access_ratio * 0.8f;

        const float score = alpha * td.accumulated_weight + beta * recent_bonus + epsilon * predictive_and_access;

        candidates.push_back({ i, cell.pos, score });
    }

    if (candidates.empty()) {
        return 0;
    }

    if (n_evict > candidates.size()) {
        n_evict = (uint32_t) candidates.size();
    }

    std::sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
        if (a.score < b.score) {
            return true;
        }
        if (a.score > b.score) {
            return false;
        }
        if (a.pos < b.pos) {
            return true;
        }
        if (a.pos > b.pos) {
            return false;
        }
        return a.idx < b.idx;
    });

    uint32_t new_head = size;

    for (uint32_t j = 0; j < n_evict; ++j) {
        const uint32_t idx = candidates[j].idx;

        if (cells[idx].pos >= 0 && !cells[idx].is_empty()) {
            used--;
        }

        cells[idx] = llama_kv_cell();
        dyn_kv_data[idx] = llama_kv_cache_token_data();

        new_head = std::min(new_head, idx);
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return n_evict;
}

void llama_kv_cache_unified::dyn_kv_cluster_reset(llama_seq_id seq_id) {
    dyn_kv_clusters.erase(seq_id);
}

void llama_kv_cache_unified::dyn_kv_cluster_reset_all() {
    dyn_kv_clusters.clear();
}

namespace {

struct dyn_kv_rng {
    uint32_t state = 0x9E3779B9u;

    explicit dyn_kv_rng(uint32_t seed) {
        state = seed ? seed : 0x9E3779B9u;
    }

    uint32_t next_u32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }

    int next_int(int n) {
        if (n <= 0) return 0;
        return (int) (next_u32() % (uint32_t) n);
    }

    float next_f32() {
        // [0, 1)
        return (next_u32() >> 8) * (1.0f / 16777216.0f);
    }
};

static inline float dyn_kv_dot_product_f32(const float * a, const float * b, uint32_t n);
static inline float dyn_kv_distance_sq_f32(const float * a, const float * b, uint32_t n);
static inline void dyn_kv_add_inplace_f32(float * dst, const float * src, uint32_t n);
static inline void dyn_kv_scale_copy_f32(float * dst, const float * src, float scale, uint32_t n);
static inline void dyn_kv_running_mean_update_f32(float * dst, const float * src, float prev_count, float inv_new_count, uint32_t n);
static inline void dyn_kv_fp16_to_fp32_row_fast(const ggml_fp16_t * src, float * dst, uint32_t n);
static inline float dyn_kv_distance_sq_f16_f32(const ggml_fp16_t * a, const float * b, uint32_t n);
static inline void dyn_kv_add_f16_to_f32_inplace(float * dst, const ggml_fp16_t * src, uint32_t n);
static inline void dyn_kv_running_mean_update_f16_f32(float * dst, const ggml_fp16_t * src, float prev_count, float inv_new_count, uint32_t n);

static inline float dyn_kv_inv_norm_from_sqnorm(float norm_sq) {
    return norm_sq > 1e-20f ? 1.0f / sqrtf(norm_sq) : 0.0f;
}

static inline float dyn_kv_cosine_distance_from_inv_norms(
        const float * a,
        const float * b,
        uint32_t n,
        float inv_norm_a,
        float inv_norm_b) {
    if (a == nullptr || b == nullptr || n == 0) {
        return 1.0f;
    }

    if (inv_norm_a <= 0.0f && inv_norm_b <= 0.0f) {
        return 0.0f;
    }

    if (inv_norm_a <= 0.0f || inv_norm_b <= 0.0f) {
        return 1.0f;
    }

    float cos = dyn_kv_dot_product_f32(a, b, n) * inv_norm_a * inv_norm_b;
    cos = std::max(-1.0f, std::min(cos, 1.0f));
    return 1.0f - cos;
}

static float dyn_kv_cosine_distance(const float * a, const float * b, uint32_t n) {
    const float na = dyn_kv_dot_product_f32(a, a, n);
    const float nb = dyn_kv_dot_product_f32(b, b, n);
    return dyn_kv_cosine_distance_from_inv_norms(
            a, b, n,
            dyn_kv_inv_norm_from_sqnorm(na),
            dyn_kv_inv_norm_from_sqnorm(nb));
}

static inline float dyn_kv_dot_product_f32(const float * a, const float * b, uint32_t n) {
    if (a == nullptr || b == nullptr || n == 0) {
        return 0.0f;
    }

#if defined(USE_RVV)
    float result = 0.0f;
    uint32_t idx = 0;

    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e32m2(n - idx);
        const vfloat32m2_t va = __riscv_vle32_v_f32m2(a + idx, vl);
        const vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + idx, vl);
        const vfloat32m2_t prod = __riscv_vfmul_vv_f32m2(va, vb, vl);

        vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        sum = __riscv_vfredosum_vs_f32m2_f32m1(prod, sum, vl);
        result += __riscv_vfmv_f_s_f32m1_f32(sum);

        idx += (uint32_t) vl;
    }

    return result;
#else
    float result = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
#endif
}

static inline float dyn_kv_distance_sq_f32(const float * a, const float * b, uint32_t n) {
    if (a == nullptr || b == nullptr || n == 0) {
        return 0.0f;
    }

#if defined(USE_RVV)
    float result = 0.0f;
    uint32_t idx = 0;

    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e32m2(n - idx);
        const vfloat32m2_t va = __riscv_vle32_v_f32m2(a + idx, vl);
        const vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + idx, vl);
        const vfloat32m2_t diff = __riscv_vfsub_vv_f32m2(va, vb, vl);
        const vfloat32m2_t diff_sq = __riscv_vfmul_vv_f32m2(diff, diff, vl);

        vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        sum = __riscv_vfredosum_vs_f32m2_f32m1(diff_sq, sum, vl);
        result += __riscv_vfmv_f_s_f32m1_f32(sum);

        idx += (uint32_t) vl;
    }

    return result;
#else
    float result = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        const float diff = a[i] - b[i];
        result += diff * diff;
    }
    return result;
#endif
}

static void dyn_kv_compute_inv_norms_f32(
        const float * points,
        int n_points,
        uint32_t dim,
        std::vector<float> & inv_norms) {
    inv_norms.resize((size_t) std::max(n_points, 0));
    for (int i = 0; i < n_points; ++i) {
        const float * p = points + (size_t) i * (size_t) dim;
        const float norm_sq = dyn_kv_dot_product_f32(p, p, dim);
        inv_norms[(size_t) i] = dyn_kv_inv_norm_from_sqnorm(norm_sq);
    }
}

static inline void dyn_kv_add_inplace_f32(float * dst, const float * src, uint32_t n) {
    if (dst == nullptr || src == nullptr || n == 0) {
        return;
    }

#if defined(USE_RVV)
    uint32_t idx = 0;
    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e32m2(n - idx);
        vfloat32m2_t vd = __riscv_vle32_v_f32m2(dst + idx, vl);
        const vfloat32m2_t vs = __riscv_vle32_v_f32m2(src + idx, vl);
        vd = __riscv_vfadd_vv_f32m2(vd, vs, vl);
        __riscv_vse32_v_f32m2(dst + idx, vd, vl);
        idx += (uint32_t) vl;
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] += src[i];
    }
#endif
}

static inline void dyn_kv_scale_copy_f32(float * dst, const float * src, float scale, uint32_t n) {
    if (dst == nullptr || src == nullptr || n == 0) {
        return;
    }

#if defined(USE_RVV)
    uint32_t idx = 0;
    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e32m2(n - idx);
        vfloat32m2_t vs = __riscv_vle32_v_f32m2(src + idx, vl);
        vs = __riscv_vfmul_vf_f32m2(vs, scale, vl);
        __riscv_vse32_v_f32m2(dst + idx, vs, vl);
        idx += (uint32_t) vl;
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = src[i] * scale;
    }
#endif
}

static inline void dyn_kv_running_mean_update_f32(float * dst, const float * src, float prev_count, float inv_new_count, uint32_t n) {
    if (dst == nullptr || src == nullptr || n == 0) {
        return;
    }

#if defined(USE_RVV)
    uint32_t idx = 0;
    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e32m2(n - idx);
        vfloat32m2_t vd = __riscv_vle32_v_f32m2(dst + idx, vl);
        const vfloat32m2_t vs = __riscv_vle32_v_f32m2(src + idx, vl);
        vd = __riscv_vfmul_vf_f32m2(vd, prev_count, vl);
        vd = __riscv_vfadd_vv_f32m2(vd, vs, vl);
        vd = __riscv_vfmul_vf_f32m2(vd, inv_new_count, vl);
        __riscv_vse32_v_f32m2(dst + idx, vd, vl);
        idx += (uint32_t) vl;
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = (dst[i] * prev_count + src[i]) * inv_new_count;
    }
#endif
}

static inline void dyn_kv_fp16_to_fp32_row_fast(const ggml_fp16_t * src, float * dst, uint32_t n) {
    if (src == nullptr || dst == nullptr || n == 0) {
        return;
    }

#if defined(USE_RVV_FP16)
    const _Float16 * src_f16 = reinterpret_cast<const _Float16 *>(src);
    uint32_t idx = 0;
    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e16m1(n - idx);
        const vfloat16m1_t vs16 = __riscv_vle16_v_f16m1(src_f16 + idx, vl);
        const vfloat32m2_t vs32 = __riscv_vfwcvt_f_f_v_f32m2(vs16, vl);
        __riscv_vse32_v_f32m2(dst + idx, vs32, vl);
        idx += (uint32_t) vl;
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = ggml_fp16_to_fp32(src[i]);
    }
#endif
}

static inline float dyn_kv_distance_sq_f16_f32(const ggml_fp16_t * a, const float * b, uint32_t n) {
    if (a == nullptr || b == nullptr || n == 0) {
        return 0.0f;
    }

#if defined(USE_RVV_FP16)
    const _Float16 * a_f16 = reinterpret_cast<const _Float16 *>(a);
    float result = 0.0f;
    uint32_t idx = 0;

    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e16m1(n - idx);
        const vfloat16m1_t va16 = __riscv_vle16_v_f16m1(a_f16 + idx, vl);
        const vfloat32m2_t va32 = __riscv_vfwcvt_f_f_v_f32m2(va16, vl);
        const vfloat32m2_t vb32 = __riscv_vle32_v_f32m2(b + idx, vl);
        const vfloat32m2_t diff = __riscv_vfsub_vv_f32m2(va32, vb32, vl);
        const vfloat32m2_t diff_sq = __riscv_vfmul_vv_f32m2(diff, diff, vl);

        vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        sum = __riscv_vfredosum_vs_f32m2_f32m1(diff_sq, sum, vl);
        result += __riscv_vfmv_f_s_f32m1_f32(sum);

        idx += (uint32_t) vl;
    }

    return result;
#else
    float result = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        const float diff = ggml_fp16_to_fp32(a[i]) - b[i];
        result += diff * diff;
    }
    return result;
#endif
}

static inline void dyn_kv_add_f16_to_f32_inplace(float * dst, const ggml_fp16_t * src, uint32_t n) {
    if (dst == nullptr || src == nullptr || n == 0) {
        return;
    }

#if defined(USE_RVV_FP16)
    const _Float16 * src_f16 = reinterpret_cast<const _Float16 *>(src);
    uint32_t idx = 0;
    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e16m1(n - idx);
        vfloat32m2_t vd = __riscv_vle32_v_f32m2(dst + idx, vl);
        const vfloat16m1_t vs16 = __riscv_vle16_v_f16m1(src_f16 + idx, vl);
        const vfloat32m2_t vs32 = __riscv_vfwcvt_f_f_v_f32m2(vs16, vl);
        vd = __riscv_vfadd_vv_f32m2(vd, vs32, vl);
        __riscv_vse32_v_f32m2(dst + idx, vd, vl);
        idx += (uint32_t) vl;
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] += ggml_fp16_to_fp32(src[i]);
    }
#endif
}

static inline void dyn_kv_running_mean_update_f16_f32(float * dst, const ggml_fp16_t * src, float prev_count, float inv_new_count, uint32_t n) {
    if (dst == nullptr || src == nullptr || n == 0) {
        return;
    }

#if defined(USE_RVV_FP16)
    const _Float16 * src_f16 = reinterpret_cast<const _Float16 *>(src);
    uint32_t idx = 0;
    while (idx < n) {
        const size_t vl = __riscv_vsetvl_e16m1(n - idx);
        vfloat32m2_t vd = __riscv_vle32_v_f32m2(dst + idx, vl);
        const vfloat16m1_t vs16 = __riscv_vle16_v_f16m1(src_f16 + idx, vl);
        const vfloat32m2_t vs32 = __riscv_vfwcvt_f_f_v_f32m2(vs16, vl);
        vd = __riscv_vfmul_vf_f32m2(vd, prev_count, vl);
        vd = __riscv_vfadd_vv_f32m2(vd, vs32, vl);
        vd = __riscv_vfmul_vf_f32m2(vd, inv_new_count, vl);
        __riscv_vse32_v_f32m2(dst + idx, vd, vl);
        idx += (uint32_t) vl;
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = (dst[i] * prev_count + ggml_fp16_to_fp32(src[i])) * inv_new_count;
    }
#endif
}

static float dyn_kv_l2_distance_sq(const float * a, const float * b, uint32_t n) {
    return dyn_kv_distance_sq_f32(a, b, n);
}

static bool dyn_kv_read_row_f32(const ggml_tensor * t, uint32_t row, uint32_t n_el, float * out) {
    if (t == nullptr || out == nullptr || n_el == 0) {
        return false;
    }

    const size_t row_bytes = ggml_row_size(t->type, n_el);

    // Fast path: host-accessible buffer.
    if (t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
        const uint8_t * base = (const uint8_t *) t->data;
        const uint8_t * src  = base + (size_t) row * row_bytes;

        switch (t->type) {
            case GGML_TYPE_F16:
                dyn_kv_fp16_to_fp32_row_fast((const ggml_fp16_t *) src, out, n_el);
                return true;
            case GGML_TYPE_F32:
                dyn_kv_memcpy_bytes(out, src, (size_t) n_el * sizeof(float));
                return true;
            default:
                return false;
        }
    }

    // Slow path: copy the row out of backend memory.
    std::vector<uint8_t> tmp(row_bytes);
    ggml_backend_tensor_get(t, tmp.data(), (size_t) row * row_bytes, row_bytes);

    switch (t->type) {
        case GGML_TYPE_F16:
            dyn_kv_fp16_to_fp32_row_fast((const ggml_fp16_t *) tmp.data(), out, n_el);
            return true;
        case GGML_TYPE_F32:
            dyn_kv_memcpy_bytes(out, tmp.data(), (size_t) n_el * sizeof(float));
            return true;
        default:
            return false;
    }
}

static inline const float * dyn_kv_query_cache_get_vec(
        const float * query_cache,
        uint32_t query_cache_cap,
        uint32_t query_cache_head,
        uint32_t q_idx,
        uint32_t query_dim) {
    if (query_cache == nullptr || query_dim == 0) {
        return nullptr;
    }

    if (query_cache_cap == 0) {
        return query_cache + (size_t) q_idx * (size_t) query_dim;
    }

    const uint32_t phys = (query_cache_head + q_idx) % query_cache_cap;
    return query_cache + (size_t) phys * (size_t) query_dim;
}

static float dyn_kv_token_score(
        const llama_kv_cache_token_data & td,
        llama_pos pos,
        llama_pos cur_pos,
        llama_pos prompt_len,
        uint32_t recent_window,
        int branch_mode,
        uint32_t ctx_len,
        uint32_t layer_idx,
        uint32_t n_layers) {
    float alpha, beta, gamma, delta, epsilon;
    if (branch_mode == 1) {
        alpha   = 0.35f;
        beta    = 0.15f;
        gamma   = 0.20f;
        delta   = 0.0f;
        epsilon = 0.30f;
    } else {
        alpha   = 0.30f;
        beta    = 0.15f;
        gamma   = 0.20f;
        delta   = 0.10f;
        epsilon = 0.25f;
    }

    float score = 0.0f;

    score += alpha * td.accumulated_weight;

    float recent_bonus = 0.0f;
    const float win = recent_window > 0 ? (float) recent_window : 64.0f;
    if (cur_pos >= 0 && pos >= 0) {
        const llama_pos age = cur_pos - pos;
        if (age >= 0) {
            recent_bonus = expf(-(float) age / win);
        }
    }
    score += beta * recent_bonus;

    float protection_bonus = 0.0f;
    if (prompt_len > 0 && pos >= 0 && pos < prompt_len) {
        protection_bonus += 2.0f;
    }
    score += gamma * protection_bonus;

    float predictive_and_access = 0.0f;
    if (td.attention_trend > 0.0f) {
        predictive_and_access += std::min(td.attention_trend * 10.0f, 1.0f);
    }

    // Align with runq.c: normalize by max context length (seq_len), not the current position.
    const float denom = std::max(1.0f, (float) ctx_len);
    const float access_ratio = std::min(td.access_frequency / denom, 1.0f);
    predictive_and_access += access_ratio * 0.8f;

    score += epsilon * predictive_and_access;

    // Match kv_cache_manager.c::calculate_token_score(): Branch 3 applies a mild
    // layer-depth penalty with the same 0-25% / 25-75% / 75-100% grouping.
    if (branch_mode == 3 && n_layers > 0) {
        const float layer_depth_ratio = (float) layer_idx / (float) n_layers;
        float penalty_severity = 0.0f;

        if (layer_depth_ratio >= 0.75f) {
            penalty_severity = 1.2f;
        } else if (layer_depth_ratio >= 0.25f) {
            penalty_severity = 0.5f;
        }

        score -= delta * (layer_depth_ratio * penalty_severity);
    }

    return score;
}

} // namespace

namespace {

// Match kv_cache_manager.c:choose_num_clusters_heuristic().
static int dyn_kv_choose_num_clusters_heuristic(int seq_len, int target_cluster_size) {
    int k_min = 2;
    int k_max = seq_len / 4;

    int adaptive_k_min = (int) sqrtf((float) seq_len / 2.0f);
    if (adaptive_k_min > k_min) k_min = adaptive_k_min;

    if (k_max > 100) k_max = 100;
    if (k_max < k_min) k_max = k_min;

    if (seq_len < 20) {
        k_min = 2;
        k_max = seq_len / 3;
        if (k_max < 2) k_max = 2;
        if (k_max < k_min) k_max = k_min;
    }

    if (target_cluster_size <= 0) target_cluster_size = 32;

    int k = (seq_len + target_cluster_size - 1) / target_cluster_size;
    if (k < k_min) k = k_min;
    if (k > k_max) k = k_max;

    return k;
}

static bool dyn_kv_kmeans_pp_init_cosine(
        const float * points,
        int n_points,
        uint32_t dim,
        int k,
        const std::vector<float> & point_inv_norms,
        float * centers,
        dyn_kv_rng & rng) {
    if (points == nullptr || centers == nullptr || n_points <= 0 || dim == 0 || k <= 0) {
        return false;
    }

    if (point_inv_norms.size() < (size_t) n_points) {
        return false;
    }

    const int first = rng.next_int(n_points);
    dyn_kv_memcpy_bytes(
            centers + (size_t) 0 * (size_t) dim,
            points + (size_t) first * (size_t) dim,
            (size_t) dim * sizeof(float));

    std::vector<float> dist;
    dyn_kv_resize_zero_vector(dist, (size_t) n_points);
    std::vector<float> center_inv_norms((size_t) k, 0.0f);
    center_inv_norms[0] = point_inv_norms[(size_t) first];
    std::vector<uint8_t> selected;
    dyn_kv_resize_zero_vector(selected, (size_t) n_points);
    selected[(size_t) first] = 1;

    for (int c = 1; c < k; ++c) {
        float sum = 0.0f;

        for (int i = 0; i < n_points; ++i) {
            if (selected[(size_t) i]) {
                dist[(size_t) i] = 0.0f;
                continue;
            }

            float best = std::numeric_limits<float>::infinity();
            const float * p = points + (size_t) i * (size_t) dim;
            const float inv_norm_p = point_inv_norms[(size_t) i];

            for (int j = 0; j < c; ++j) {
                const float * center = centers + (size_t) j * (size_t) dim;
                const float d = dyn_kv_cosine_distance_from_inv_norms(
                        p, center, dim, inv_norm_p, center_inv_norms[(size_t) j]);
                if (d < best) best = d;
            }

            if (!std::isfinite(best) || best < 0.0f) {
                best = 0.0f;
            }

            dist[(size_t) i] = best;
            sum += best;
        }

        int pick = -1;
        if (sum <= 1e-9f) {
            int remaining = 0;
            for (int i = 0; i < n_points; ++i) {
                if (!selected[(size_t) i]) {
                    remaining += 1;
                }
            }

            if (remaining <= 0) {
                pick = rng.next_int(n_points);
            } else {
                int target = rng.next_int(remaining);
                for (int i = 0; i < n_points; ++i) {
                    if (selected[(size_t) i]) {
                        continue;
                    }
                    if (target == 0) {
                        pick = i;
                        break;
                    }
                    target -= 1;
                }
            }
        } else {
            float r = rng.next_f32() * sum;
            float acc = 0.0f;
            pick = n_points - 1;
            for (int i = 0; i < n_points; ++i) {
                acc += dist[(size_t) i];
                if (acc >= r) {
                    pick = i;
                    break;
                }
            }
        }

        if (pick < 0 || pick >= n_points) {
            pick = n_points - 1;
        }

        dyn_kv_memcpy_bytes(
                centers + (size_t) c * (size_t) dim,
                points + (size_t) pick * (size_t) dim,
                (size_t) dim * sizeof(float));
        center_inv_norms[(size_t) c] = point_inv_norms[(size_t) pick];
        selected[(size_t) pick] = 1;
    }

    return true;
}

static int dyn_kv_assign_samples_to_nearest_center_euclidean(
        const float * points,
        int n_points,
        uint32_t dim,
        int k,
        const float * centers,
        int * assignments) {
    if (points == nullptr || centers == nullptr || assignments == nullptr || n_points <= 0 || dim == 0 || k <= 0) {
        return 0;
    }

    int changed = 0;
    for (int i = 0; i < n_points; ++i) {
        const float * p = points + (size_t) i * (size_t) dim;

        float best = std::numeric_limits<float>::infinity();
        int best_k = 0;

        for (int c = 0; c < k; ++c) {
            const float * center = centers + (size_t) c * (size_t) dim;
            const float d2 = dyn_kv_l2_distance_sq(p, center, dim);
            if (d2 < best) {
                best = d2;
                best_k = c;
            }
        }

        if (assignments[i] != best_k) {
            assignments[i] = best_k;
            changed++;
        }
    }

    return changed;
}

static float dyn_kv_update_centers_euclidean(
        const float * points,
        int n_points,
        uint32_t dim,
        float * centers,
        int k,
        const int * assignments,
        std::vector<int> & cluster_sizes) {
    if (points == nullptr || centers == nullptr || assignments == nullptr || n_points <= 0 || dim == 0 || k <= 0) {
        return std::numeric_limits<float>::infinity();
    }

    std::fill(cluster_sizes.begin(), cluster_sizes.end(), 0);
    std::vector<float> new_centers;
    dyn_kv_resize_zero_vector(new_centers, (size_t) k * (size_t) dim);

    for (int i = 0; i < n_points; ++i) {
        const int cid = assignments[i];
        if (cid < 0 || cid >= k) continue;

        cluster_sizes[(size_t) cid]++;

        const float * p = points + (size_t) i * (size_t) dim;
        float * sum = new_centers.data() + (size_t) cid * (size_t) dim;
        dyn_kv_add_inplace_f32(sum, p, dim);
    }

    for (int c = 0; c < k; ++c) {
        const int count = cluster_sizes[(size_t) c];
        if (count <= 0) continue;

        const float inv = 1.0f / (float) count;
        float * center = centers + (size_t) c * (size_t) dim;
        const float * sum = new_centers.data() + (size_t) c * (size_t) dim;
        dyn_kv_scale_copy_f32(center, sum, inv, dim);
    }

    float wcss = 0.0f;
    for (int i = 0; i < n_points; ++i) {
        const int cid = assignments[i];
        if (cid < 0 || cid >= k) continue;

        const float * p = points + (size_t) i * (size_t) dim;
        const float * center = centers + (size_t) cid * (size_t) dim;
        wcss += dyn_kv_l2_distance_sq(p, center, dim);
    }

    return wcss;
}

static float dyn_kv_kmeans_fixed_k_euclidean_run(
        const float * points,
        int n_points,
        uint32_t dim,
        int k,
        const std::vector<float> & point_inv_norms,
        int * assignments,
        float * centers,
        int max_iterations,
        float tolerance,
        std::vector<int> & cluster_sizes,
        dyn_kv_rng & rng) {
    if (points == nullptr || assignments == nullptr || centers == nullptr || n_points <= 0 || dim == 0 || k <= 0) {
        return std::numeric_limits<float>::infinity();
    }

    if (!dyn_kv_kmeans_pp_init_cosine(points, n_points, dim, k, point_inv_norms, centers, rng)) {
        return std::numeric_limits<float>::infinity();
    }

    for (int i = 0; i < n_points; ++i) {
        assignments[i] = -1;
    }

    float prev_wcss = std::numeric_limits<float>::infinity();
    float wcss = std::numeric_limits<float>::infinity();

    for (int iter = 0; iter < max_iterations; ++iter) {
        const int changed = dyn_kv_assign_samples_to_nearest_center_euclidean(points, n_points, dim, k, centers, assignments);

        wcss = dyn_kv_update_centers_euclidean(points, n_points, dim, centers, k, assignments, cluster_sizes);

        if (changed == 0) {
            break;
        }

        if (fabsf(prev_wcss - wcss) < tolerance) {
            break;
        }

        prev_wcss = wcss;
    }

    return wcss;
}

static bool dyn_kv_kmeans_fixed_k_euclidean(
        const float * points,
        int n_points,
        uint32_t dim,
        int k,
        int max_iterations,
        float tolerance,
        int n_init,
        int * out_assignments,
        float * out_centers,
        dyn_kv_rng & rng) {
    if (points == nullptr || out_assignments == nullptr || out_centers == nullptr || n_points <= 0 || dim == 0 || k <= 0) {
        return false;
    }

    if (k > n_points) k = n_points;
    if (n_init < 1) n_init = 1;

    std::vector<float> point_inv_norms;
    dyn_kv_compute_inv_norms_f32(points, n_points, dim, point_inv_norms);

    std::vector<int> best_assign;
    dyn_kv_resize_zero_vector(best_assign, (size_t) n_points);
    std::vector<float> best_centers;
    dyn_kv_resize_zero_vector(best_centers, (size_t) k * (size_t) dim);
    float best_obj = std::numeric_limits<float>::infinity();

    std::vector<int> assign((size_t) n_points, -1);
    std::vector<float> centers;
    dyn_kv_resize_zero_vector(centers, (size_t) k * (size_t) dim);
    std::vector<int> cluster_sizes;
    dyn_kv_resize_zero_vector(cluster_sizes, (size_t) k);

    bool best_found = false;
    for (int init = 0; init < n_init; ++init) {
        const float obj = dyn_kv_kmeans_fixed_k_euclidean_run(
                points, n_points, dim, k, point_inv_norms,
                assign.data(), centers.data(), max_iterations, tolerance, cluster_sizes, rng);
        if (!std::isfinite(obj)) {
            continue;
        }

        if (!best_found || obj < best_obj) {
            best_found = true;
            best_obj = obj;
            best_assign = assign;
            best_centers = centers;
        }
    }

    if (!best_found) {
        return false;
    }

    dyn_kv_memcpy_bytes(out_assignments, best_assign.data(), (size_t) n_points * sizeof(int));
    dyn_kv_memcpy_bytes(out_centers, best_centers.data(), (size_t) k * (size_t) dim * sizeof(float));

    return true;
}

} // namespace

namespace {

static std::vector<float> dyn_kv_compute_cluster_query_attention(
        const float * query_cache,
        uint32_t query_cache_cap,
        uint32_t query_cache_size,
        uint32_t query_cache_head,
        uint32_t query_dim,
        const std::vector<std::vector<uint32_t>> & clusters,
        const float * cluster_centers,
        uint32_t n_clusters,
        const float * cluster_keys, // [cluster_seq_len * kv_dim], token_pos in [sink, sink+cluster_seq_len)
        uint32_t kv_dim,
        uint32_t n_heads,
        uint32_t n_kv_heads,
        int instruction_query_len,
        int recent_query_len,
        float beta,
        float variance_gamma,
        uint32_t sink_count) {
    std::vector<float> cluster_attention;
    cluster_attention.assign(n_clusters, 0.0f);

    if (query_cache == nullptr || query_cache_size == 0 || query_dim == 0 || n_clusters == 0) {
        return cluster_attention;
    }

    const int total_q = (int) query_cache_size;

    if (instruction_query_len < 0) instruction_query_len = 0;
    if (instruction_query_len > total_q) instruction_query_len = total_q;
    if (recent_query_len < 0) recent_query_len = 0;
    if (recent_query_len > total_q - instruction_query_len) {
        recent_query_len = total_q - instruction_query_len;
    }

    if (instruction_query_len == 0 && recent_query_len == 0) {
        return cluster_attention;
    }

    beta = std::max(0.0f, std::min(1.0f, beta));
    variance_gamma = std::max(0.0f, variance_gamma);

    const int inst_start = total_q - instruction_query_len;
    const int inst_end   = total_q;
    const int recent_end   = inst_start;
    const int recent_start = inst_start - recent_query_len;

    float w_inst   = instruction_query_len > 0 ? beta : 0.0f;
    float w_recent = recent_query_len > 0 ? (1.0f - beta) : 0.0f;
    const float w_sum = w_inst + w_recent;
    if (w_sum > 1e-9f) {
        w_inst   /= w_sum;
        w_recent /= w_sum;
    }

    const uint32_t head_dim = n_kv_heads > 0 ? kv_dim / n_kv_heads : 0;
    if (head_dim == 0 || n_heads == 0 || n_kv_heads == 0 || kv_dim != head_dim * n_kv_heads) {
        return cluster_attention;
    }

    const float scale = 1.0f / sqrtf((float) head_dim);

    std::vector<float> cluster_variance;
    if (variance_gamma > 1e-9f) {
        cluster_variance.assign(n_clusters, 0.0f);
    }

    float var_sum = 0.0f;
    int var_count = 0;

    for (uint32_t c = 0; c < n_clusters; ++c) {
        const float * center = cluster_centers + (size_t) c * (size_t) kv_dim;

        float inst_total   = 0.0f;
        float recent_total = 0.0f;

        for (int q_idx = inst_start; q_idx < inst_end; ++q_idx) {
            const float * query_vec = dyn_kv_query_cache_get_vec(query_cache, query_cache_cap, query_cache_head, (uint32_t) q_idx, query_dim);
            if (query_vec == nullptr) continue;

            float head_sum = 0.0f;
            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t kv_head = h / (n_heads / n_kv_heads);
                const float * q_head = query_vec + (size_t) h * (size_t) head_dim;
                const float * k_head = center     + (size_t) kv_head * (size_t) head_dim;

                float score = dyn_kv_dot_product_f32(q_head, k_head, head_dim);
                score *= scale;

                head_sum += expf(score);
            }
            inst_total += head_sum / (float) n_heads;
        }

        for (int q_idx = recent_start; q_idx < recent_end; ++q_idx) {
            const float * query_vec = dyn_kv_query_cache_get_vec(query_cache, query_cache_cap, query_cache_head, (uint32_t) q_idx, query_dim);
            if (query_vec == nullptr) continue;

            float head_sum = 0.0f;
            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t kv_head = h / (n_heads / n_kv_heads);
                const float * q_head = query_vec + (size_t) h * (size_t) head_dim;
                const float * k_head = center     + (size_t) kv_head * (size_t) head_dim;

                float score = dyn_kv_dot_product_f32(q_head, k_head, head_dim);
                score *= scale;

                head_sum += expf(score);
            }
            recent_total += head_sum / (float) n_heads;
        }

        const float imp_inst   = instruction_query_len > 0 ? (inst_total   / (float) instruction_query_len) : 0.0f;
        const float imp_recent = recent_query_len > 0      ? (recent_total / (float) recent_query_len)      : 0.0f;

        cluster_attention[c] = w_inst * imp_inst + w_recent * imp_recent;

        if (!cluster_variance.empty()) {
            const auto & toks = clusters[c];
            if (toks.empty()) continue;

            float cluster_var = 0.0f;
            for (uint32_t pos : toks) {
                const uint32_t off = pos - sink_count;
                const float * key = cluster_keys + (size_t) off * (size_t) kv_dim;

                const float dist_sq = dyn_kv_distance_sq_f32(key, center, kv_dim);
                cluster_var += dist_sq;
            }

            cluster_var /= (float) toks.size();
            cluster_variance[c] = cluster_var;
            var_sum += cluster_var;
            var_count++;
        }
    }

    if (!cluster_variance.empty() && var_count > 0) {
        const float avg_var = var_sum / (float) var_count;
        const float denom = avg_var + 1e-9f;

        for (uint32_t c = 0; c < n_clusters; ++c) {
            const float ratio = cluster_variance[c] / denom;
            const float penalty = 1.0f / (1.0f + variance_gamma * ratio);
            cluster_attention[c] *= penalty;
        }
    }

    float total = 0.0f;
    for (float v : cluster_attention) total += v;
    if (total > 1e-9f) {
        for (float & v : cluster_attention) v /= total;
    }

    return cluster_attention;
}

static std::vector<std::pair<uint32_t, float>> dyn_kv_compute_token_query_attention(
        const float * query_cache,
        uint32_t query_cache_cap,
        uint32_t query_cache_size,
        uint32_t query_cache_head,
        uint32_t query_dim,
        const std::vector<uint32_t> & token_positions,
        const float * cluster_keys,
        uint32_t kv_dim,
        uint32_t n_heads,
        uint32_t n_kv_heads,
        uint32_t sink_count) {
    std::vector<std::pair<uint32_t, float>> ranks;
    ranks.reserve(token_positions.size());

    if (query_cache == nullptr || query_cache_size == 0 || query_dim == 0 || token_positions.empty()) {
        return ranks;
    }

    const uint32_t head_dim = n_kv_heads > 0 ? kv_dim / n_kv_heads : 0;
    if (head_dim == 0 || n_heads == 0 || n_kv_heads == 0) {
        return ranks;
    }

    const float scale = 1.0f / sqrtf((float) head_dim);

    const uint32_t q_len = query_cache_size;

    for (uint32_t pos : token_positions) {
        const uint32_t off = pos - sink_count;
        const float * token_key = cluster_keys + (size_t) off * (size_t) kv_dim;

        float total_att = 0.0f;

        for (uint32_t q_idx = 0; q_idx < q_len; ++q_idx) {
            const float * query_vec = dyn_kv_query_cache_get_vec(query_cache, query_cache_cap, query_cache_head, q_idx, query_dim);
            if (query_vec == nullptr) continue;

            float head_sum = 0.0f;
            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t kv_head = h / (n_heads / n_kv_heads);

                const float * q_head = query_vec + (size_t) h * (size_t) head_dim;
                const float * k_head = token_key  + (size_t) kv_head * (size_t) head_dim;

                float score = dyn_kv_dot_product_f32(q_head, k_head, head_dim);
                score *= scale;

                head_sum += expf(score);
            }

            total_att += head_sum / (float) n_heads;
        }

        ranks.emplace_back(pos, total_att / (float) q_len);
    }

    std::sort(ranks.begin(), ranks.end(), [](const auto & a, const auto & b) {
        if (a.second > b.second) return true;
        if (a.second < b.second) return false;
        return a.first < b.first;
    });

    return ranks;
}

} // namespace

uint32_t llama_kv_cache_unified::dyn_kv_prompt_compress_runq(
        llama_seq_id seq_id,
        llama_pos    prompt_len,
        llama_pos    cur_pos,
        uint32_t     target_used,
        uint32_t     n_sink,
        uint32_t     n_query,
        uint32_t     window_size,
        int          branch_mode,
        int32_t      il_attn,
        const float * query_cache,
        uint32_t     query_cache_cap,
        uint32_t     query_cache_size,
        uint32_t     query_cache_head,
        uint32_t     query_dim,
        uint32_t     ctx_len) {
    if (recurrent) {
        return 0;
    }

    if (size == 0) {
        return 0;
    }

    ctx_len = std::max(1u, ctx_len);

    uint32_t used_seq = 0;
    for (uint32_t i = 0; i < size; ++i) {
        const llama_kv_cell & cell = cells[i];
        if (cell.pos < 0 || cell.is_empty()) continue;
        if (!cell.has_seq_id(seq_id) || cell.seq_id.size() != 1) continue;
        used_seq++;
    }

    if (prompt_len <= 0 || target_used == 0 || used_seq == 0) {
        return 0;
    }

    // Allow running prefill clustering even if no eviction is needed (target_used >= used),
    // so decode-phase hybrid eviction can still use the cluster centers.
    if (target_used > used_seq) {
        target_used = used_seq;
    }

    branch_mode = branch_mode == 1 ? 1 : 3;

    // Resolve layer for clustering/selection (default: last layer).
    int32_t il = il_attn;
    if (il < 0 || il >= (int32_t) hparams.n_layer) {
        il = (int32_t) hparams.n_layer - 1;
    }

    const uint32_t kv_dim = hparams.n_embd_k_gqa(il);
    const uint32_t n_head = hparams.n_head(il);
    const uint32_t n_head_kv = hparams.n_head_kv(il);

    if (kv_dim == 0 || n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0) {
        return 0;
    }

    // Instruction/query length safety (runq.c).
    if ((int32_t) n_query <= 0) n_query = 64;
    if (n_query > 256) n_query = 256;

    if ((int64_t) prompt_len <= (int64_t) n_sink) {
        return 0;
    }

    if (n_query > (uint32_t) (prompt_len - (llama_pos) n_sink)) {
        n_query = (uint32_t) (prompt_len - (llama_pos) n_sink);
    }

    // Build a pos -> cell mapping for the prompt tokens (exclusive ownership only).
    std::vector<uint32_t> pos_to_cell((size_t) prompt_len, size);
    for (uint32_t i = 0; i < size; ++i) {
        const llama_kv_cell & cell = cells[i];
        if (cell.pos < 0 || cell.is_empty()) {
            continue;
        }
        if (!cell.has_seq_id(seq_id) || cell.seq_id.size() != 1) {
            continue;
        }
        if (cell.pos >= 0 && cell.pos < prompt_len) {
            pos_to_cell[(size_t) cell.pos] = i;
        }
    }

    const llama_pos query_start = prompt_len - (llama_pos) n_query;
    const llama_pos cluster_start = (llama_pos) n_sink;
    const llama_pos cluster_end   = query_start;
    const int cluster_seq_len = (int) (cluster_end - cluster_start);

    if (cluster_seq_len < 8) {
        // Too small to cluster; fall back to score-based eviction while protecting query tail.
        return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, n_query, branch_mode, ctx_len);
    }

    for (llama_pos p = cluster_start; p < cluster_end; ++p) {
        if (pos_to_cell[(size_t) p] == size) {
            // Unexpected gaps: fall back.
            return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, n_query, branch_mode, ctx_len);
        }
    }

    const ggml_tensor * k_cache = k_l[il];
    if (k_cache == nullptr || (k_cache->type != GGML_TYPE_F16 && k_cache->type != GGML_TYPE_F32)) {
        return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, n_query, branch_mode, ctx_len);
    }

    // Extract key vectors for the cluster range into float32 buffer.
    std::vector<float> cluster_keys((size_t) cluster_seq_len * (size_t) kv_dim);

    for (int i = 0; i < cluster_seq_len; ++i) {
        const llama_pos pos = cluster_start + i;
        const uint32_t cell_idx = pos_to_cell[(size_t) pos];
        float * dst = cluster_keys.data() + (size_t) i * (size_t) kv_dim;

        if (!dyn_kv_read_row_f32(k_cache, cell_idx, kv_dim, dst)) {
            return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, n_query, branch_mode, ctx_len);
        }
    }

    // Choose k (heuristic fixed-k; capped like runq.c prefill_clustering()).
    int max_possible_k = cluster_seq_len / 4;
    if (max_possible_k > 100) max_possible_k = 100;
    if (max_possible_k < 2) max_possible_k = 2;

    const int target_cluster_size = 32;
    int k = dyn_kv_choose_num_clusters_heuristic(cluster_seq_len, target_cluster_size);
    if (k > max_possible_k) k = max_possible_k;
    if (k > cluster_seq_len) k = cluster_seq_len;

    // Deterministic seed.
    uint32_t seed = 0x9E3779B9u;
    seed ^= (uint32_t) il * 0x85EBCA6Bu;
    seed ^= (uint32_t) prompt_len * 0xC2B2AE35u;
    seed ^= (uint32_t) kv_dim * 0x27D4EB2Fu;
    dyn_kv_rng rng(seed);

    std::vector<int> assignments((size_t) cluster_seq_len, -1);
    std::vector<float> centers;
    dyn_kv_resize_zero_vector(centers, (size_t) k * (size_t) kv_dim);

    if (!dyn_kv_kmeans_fixed_k_euclidean(
                cluster_keys.data(),
                cluster_seq_len,
                kv_dim,
                k,
                /* max_iterations */ 30,
                /* tolerance */ 1e-4f,
                /* n_init */ 3,
                assignments.data(),
                centers.data(),
                rng)) {
        return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, n_query, branch_mode, ctx_len);
    }

    // Build per-cluster token lists (token positions in original sequence).
    std::vector<std::vector<uint32_t>> clusters((size_t) k);
    for (int i = 0; i < cluster_seq_len; ++i) {
        const int cid = assignments[i];
        if (cid < 0 || cid >= k) continue;
        clusters[(size_t) cid].push_back((uint32_t) (cluster_start + i));
    }

    const uint32_t protected_count = dyn_kv_prompt_protected_count(prompt_len, n_sink, n_query, window_size);
    if (target_used < protected_count) {
        target_used = std::min<uint32_t>(protected_count, used_seq);
    }

    // ===== Token selection (prompt-protected set + refined cluster selection) =====
    std::vector<uint32_t> tokens_to_keep;
    tokens_to_keep.reserve((size_t) prompt_len);
    std::vector<uint8_t> selected_prompt_pos;
    dyn_kv_resize_zero_vector(selected_prompt_pos, (size_t) prompt_len);

    auto try_keep_pos = [&](uint32_t pos) -> bool {
        if (pos >= (uint32_t) prompt_len) {
            return false;
        }
        if (selected_prompt_pos[(size_t) pos]) {
            return false;
        }
        selected_prompt_pos[(size_t) pos] = 1;
        tokens_to_keep.push_back(pos);
        return true;
    };

    const uint32_t q_start = (uint32_t) query_start;
    for (uint32_t pos = 0; pos < (uint32_t) prompt_len && tokens_to_keep.size() < target_used; ++pos) {
        if (dyn_kv_prompt_protected_pos((llama_pos) pos, prompt_len, n_sink, n_query, window_size)) {
            try_keep_pos(pos);
        }
    }

    uint32_t remaining_budget = tokens_to_keep.size() < target_used ? (target_used - (uint32_t) tokens_to_keep.size()) : 0;
    if (remaining_budget > 0 && k > 0) {
        if (query_cache != nullptr && query_cache_size > 0 && query_dim > 0) {
            const int total_q = (int) query_cache_size;

            int instruction_q_len = (int) n_query;
            if (instruction_q_len <= 0) instruction_q_len = 64;
            if (instruction_q_len > total_q) instruction_q_len = total_q;

            int recent_q_len = (int) window_size;
            if (recent_q_len > total_q - instruction_q_len) recent_q_len = total_q - instruction_q_len;
            if (recent_q_len < 0) recent_q_len = 0;

            const float beta = 0.7f;
            const float variance_gamma = 0.5f;

            auto cluster_attention = dyn_kv_compute_cluster_query_attention(
                    query_cache, query_cache_cap, query_cache_size, query_cache_head, query_dim,
                    clusters, centers.data(), (uint32_t) k,
                    cluster_keys.data(), kv_dim,
                    n_head, n_head_kv,
                    instruction_q_len, recent_q_len,
                    beta, variance_gamma, (uint32_t) cluster_start);

            std::vector<uint32_t> cluster_rank((size_t) k);
            for (uint32_t c = 0; c < (uint32_t) k; ++c) cluster_rank[c] = c;
            std::sort(cluster_rank.begin(), cluster_rank.end(), [&](uint32_t a, uint32_t b) {
                if (cluster_attention[a] > cluster_attention[b]) return true;
                if (cluster_attention[a] < cluster_attention[b]) return false;
                return a < b;
            });

            for (uint32_t rank = 0; rank < (uint32_t) k && remaining_budget > 0; ++rank) {
                const uint32_t c = cluster_rank[rank];
                const auto & toks = clusters[c];
                if (toks.empty()) continue;

                if (toks.size() <= remaining_budget) {
                    for (uint32_t pos : toks) {
                        if (remaining_budget == 0 || tokens_to_keep.size() >= target_used) break;
                        if (pos >= q_start || selected_prompt_pos[(size_t) pos]) continue;
                        if (try_keep_pos(pos)) {
                            remaining_budget--;
                        }
                    }
                } else {
                    auto ranks = dyn_kv_compute_token_query_attention(
                            query_cache, query_cache_cap, query_cache_size, query_cache_head, query_dim,
                            toks, cluster_keys.data(), kv_dim,
                            n_head, n_head_kv, (uint32_t) cluster_start);

                    for (const auto & pr : ranks) {
                        if (remaining_budget == 0 || tokens_to_keep.size() >= target_used) break;
                        const uint32_t pos = pr.first;
                        if (pos >= q_start || selected_prompt_pos[(size_t) pos]) continue;
                        if (try_keep_pos(pos)) {
                            remaining_budget--;
                        }
                    }
                }
            }

            // Match runq.c's expectation that prompt compression should fill the entire budget
            // whenever enough clustered tokens exist.
            if (remaining_budget > 0) {
                for (llama_pos pos = cluster_end - 1; pos >= cluster_start && remaining_budget > 0; --pos) {
                    const uint32_t upos = (uint32_t) pos;
                    if (upos >= q_start || selected_prompt_pos[(size_t) upos]) {
                        if (pos == cluster_start) {
                            break;
                        }
                        continue;
                    }

                    if (try_keep_pos(upos)) {
                        remaining_budget--;
                    }

                    if (pos == cluster_start) {
                        break;
                    }
                }
            }
        } else {
            // Fallback: select most recent tokens from the clustered range.
            for (llama_pos pos = cluster_end - 1; pos >= cluster_start && remaining_budget > 0; --pos) {
                const uint32_t upos = (uint32_t) pos;
                if (upos >= q_start || selected_prompt_pos[(size_t) upos]) {
                    continue;
                }
                if (try_keep_pos(upos)) {
                    remaining_budget--;
                }
                if (pos == cluster_start) {
                    break; // avoid underflow
                }
            }
        }
    }

    // Sort and deduplicate.
    std::sort(tokens_to_keep.begin(), tokens_to_keep.end());
    tokens_to_keep.erase(std::unique(tokens_to_keep.begin(), tokens_to_keep.end()), tokens_to_keep.end());

    // Apply keep mask (prompt tokens only).
    std::vector<uint8_t> keep_pos;
    dyn_kv_resize_zero_vector(keep_pos, (size_t) prompt_len);
    for (uint32_t pos : tokens_to_keep) {
        if (pos < (uint32_t) prompt_len) {
            keep_pos[(size_t) pos] = 1;
        }
    }

    const uint32_t used_before = used;
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        const llama_kv_cell & cell = cells[i];
        if (cell.pos < 0 || cell.is_empty()) continue;
        if (!cell.has_seq_id(seq_id) || cell.seq_id.size() != 1) continue;

        if (cell.pos >= 0 && cell.pos < prompt_len) {
            const uint32_t pos = (uint32_t) cell.pos;
            if (pos < keep_pos.size() && !keep_pos[(size_t) pos]) {
                used--;
                cells[i] = llama_kv_cell();
                if (i < dyn_kv_data.size()) {
                    dyn_kv_data[i] = llama_kv_cache_token_data();
                }
                new_head = std::min(new_head, i);
            }
        }
    }

    if (new_head != size && new_head < head) {
        head = new_head;
    }

    // Store clustering state for decode hybrid eviction (per-sequence).
    dyn_kv_cluster_state & st = dyn_kv_clusters[seq_id];
    st.ready = true;
    st.il = il;
    st.prompt_len = prompt_len;
    st.instruction_len = n_query;
    st.kv_dim = kv_dim;
    st.n_head = n_head;
    st.n_head_kv = n_head_kv;
    st.n_clusters = (uint32_t) k;
    st.centers = std::move(centers);

    return used_before - used;
}

uint32_t llama_kv_cache_unified::dyn_kv_evict_hybrid_runq(
        llama_seq_id seq_id,
        llama_pos    cur_pos,
        uint32_t     target_used,
        uint32_t     n_sink,
        uint32_t     window_size,
        int          branch_mode,
        int32_t      il_attn,
        uint32_t     ctx_len) {
    if (recurrent) {
        return 0;
    }

    if (used == 0 || size == 0) {
        return 0;
    }

    branch_mode = branch_mode == 1 ? 1 : 3;

    // Hybrid eviction requires prefill clusters for this sequence. Fall back to score-based eviction if unavailable.
    auto it = dyn_kv_clusters.find(seq_id);
    if (it == dyn_kv_clusters.end() || !it->second.ready || it->second.n_clusters == 0 || it->second.centers.empty()) {
        return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
    }

    dyn_kv_cluster_state & st = it->second;

    // Resolve layer for key reads (prefer the stored prefill layer, else use the requested layer, else last).
    int32_t il = st.il;
    if (il < 0 || il >= (int32_t) hparams.n_layer) {
        il = il_attn;
        if (il < 0 || il >= (int32_t) hparams.n_layer) {
            il = (int32_t) hparams.n_layer - 1;
        }
    }

    const uint32_t kv_dim = hparams.n_embd_k_gqa(il);
    const uint32_t C      = st.n_clusters;

    if (kv_dim == 0 || C == 0) {
        return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
    }

    if (st.centers.size() != (size_t) C * (size_t) kv_dim) {
        return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
    }

    const ggml_tensor * k_cache = k_l[il];
    if (k_cache == nullptr || (k_cache->type != GGML_TYPE_F16 && k_cache->type != GGML_TYPE_F32)) {
        return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
    }

    if (dyn_kv_data.size() != size) {
        dyn_kv_data.resize(size);
    }

    struct token_cell {
        uint32_t  cell = 0;
        llama_pos pos  = -1;
    };

    // Gather tokens exclusively owned by seq_id and sort by logical position.
    std::vector<token_cell> tokens;
    tokens.reserve(used);

    for (uint32_t i = 0; i < size; ++i) {
        const llama_kv_cell & cell = cells[i];

        if (cell.pos < 0 || cell.is_empty()) {
            continue;
        }

        if (!cell.has_seq_id(seq_id) || cell.seq_id.size() != 1) {
            continue;
        }

        tokens.push_back({ i, cell.pos });
    }

    if (tokens.empty()) {
        return 0;
    }

    std::sort(tokens.begin(), tokens.end(), [](const token_cell & a, const token_cell & b) {
        if (a.pos < b.pos) return true;
        if (a.pos > b.pos) return false;
        return a.cell < b.cell;
    });

    uint32_t cur_tokens = (uint32_t) tokens.size();

    if (target_used > cur_tokens) {
        target_used = cur_tokens;
    }
    uint32_t protected_total = 0;
    const uint32_t protect_query = st.instruction_len > 0 ? st.instruction_len : window_size;
    for (uint32_t t = 0; t < cur_tokens; ++t) {
        if (dyn_kv_prompt_protected_pos(tokens[t].pos, st.prompt_len, n_sink, protect_query, window_size)) {
            protected_total++;
        }
    }
    if (target_used < protected_total) {
        target_used = protected_total;
    }

    if (target_used >= cur_tokens) {
        return 0;
    }

    // Sliding window keep (hard keep): last W tokens.
    uint32_t keep_window = window_size;
    if (keep_window > target_used) keep_window = target_used;
    if (keep_window > cur_tokens)  keep_window = cur_tokens;

    uint32_t history_len = cur_tokens - keep_window;
    uint32_t keep_history = target_used > keep_window ? (target_used - keep_window) : 0;
    while (keep_window > 0) {
        uint32_t protected_history = 0;
        for (uint32_t t = 0; t < history_len; ++t) {
            if (dyn_kv_prompt_protected_pos(tokens[t].pos, st.prompt_len, n_sink, protect_query, window_size)) {
                protected_history++;
            }
        }
        if (protected_history <= keep_history) {
            break;
        }
        uint32_t reduce = protected_history - keep_history;
        if (reduce > keep_window) reduce = keep_window;
        if (reduce == 0) break;
        keep_window -= reduce;
        history_len = cur_tokens - keep_window;
        keep_history = target_used > keep_window ? (target_used - keep_window) : 0;
    }

    if (history_len == 0) {
        return 0;
    }

    if (keep_history >= history_len) {
        return 0;
    }

    float * centers = st.centers.data();

    std::vector<float> token_scores;
    dyn_kv_resize_zero_vector(token_scores, (size_t) history_len);
    std::vector<int> cluster_counts;
    dyn_kv_resize_zero_vector(cluster_counts, (size_t) C);
    std::vector<float> cluster_importance;
    dyn_kv_resize_zero_vector(cluster_importance, (size_t) C);
    std::vector<float> cluster_sums;
    dyn_kv_resize_zero_vector(cluster_sums, (size_t) C * (size_t) kv_dim);
    std::vector<std::vector<uint32_t>> cluster_tokens((size_t) C);

    std::vector<float> tmp_row;
    dyn_kv_resize_zero_vector(tmp_row, (size_t) kv_dim);

    // ===== Step 1: Assign history tokens to existing clusters and update centers =====
    for (uint32_t t = 0; t < history_len; ++t) {
        const uint32_t cell_id = tokens[t].cell;
        const llama_pos pos    = tokens[t].pos;

        const llama_kv_cache_token_data & td = dyn_kv_data[cell_id];
        const float score = dyn_kv_token_score(td, pos, cur_pos, st.prompt_len, window_size, branch_mode, ctx_len, (uint32_t) il, (uint32_t) hparams.n_layer);
        token_scores[t] = score;

        if (!dyn_kv_read_row_f32(k_cache, cell_id, kv_dim, tmp_row.data())) {
            return dyn_kv_evict(seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
        }

        uint32_t nearest_cluster = 0;
        float min_dist = std::numeric_limits<float>::infinity();

        for (uint32_t c = 0; c < C; ++c) {
            const float * center = centers + (size_t) c * (size_t) kv_dim;
            const float dist = dyn_kv_distance_sq_f32(tmp_row.data(), center, kv_dim);
            if (dist < min_dist) {
                min_dist = dist;
                nearest_cluster = c;
            }
        }

        cluster_counts[nearest_cluster] += 1;
        cluster_importance[nearest_cluster] += score;

        float * sum = cluster_sums.data() + (size_t) nearest_cluster * (size_t) kv_dim;
        dyn_kv_add_inplace_f32(sum, tmp_row.data(), kv_dim);

        cluster_tokens[nearest_cluster].push_back(t);
    }

    // Recompute cluster centers (merge the aged-out window into semantic clusters).
    for (uint32_t c = 0; c < C; ++c) {
        const int count = cluster_counts[c];
        if (count <= 0) continue;
        const float inv = 1.0f / (float) count;

        float * center = centers + (size_t) c * (size_t) kv_dim;
        const float * sum = cluster_sums.data() + (size_t) c * (size_t) kv_dim;
        dyn_kv_scale_copy_f32(center, sum, inv, kv_dim);
    }

    // Incorporate current sliding window tokens into cluster centers.
    if (keep_window > 0) {
        std::vector<int> center_counts = cluster_counts;

        for (uint32_t t = history_len; t < cur_tokens; ++t) {
            const uint32_t cell_id = tokens[t].cell;

            if (!dyn_kv_read_row_f32(k_cache, cell_id, kv_dim, tmp_row.data())) {
                break;
            }

            uint32_t nearest_cluster = 0;
            float min_dist = std::numeric_limits<float>::infinity();

            for (uint32_t c = 0; c < C; ++c) {
                const float * center = centers + (size_t) c * (size_t) kv_dim;
                const float dist = dyn_kv_distance_sq_f32(tmp_row.data(), center, kv_dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    nearest_cluster = c;
                }
            }

            float * center = centers + (size_t) nearest_cluster * (size_t) kv_dim;
            const int count = center_counts[nearest_cluster];
            if (count <= 0) {
                dyn_kv_memcpy_bytes(center, tmp_row.data(), (size_t) kv_dim * sizeof(float));
                center_counts[nearest_cluster] = 1;
            } else {
                const float inv = 1.0f / (float) (count + 1);
                dyn_kv_running_mean_update_f32(center, tmp_row.data(), (float) count, inv, kv_dim);
                center_counts[nearest_cluster] = count + 1;
            }
        }
    }

    // ===== Step 2: Always keep prompt-protected tokens in long-term semantic =====
    std::vector<uint8_t> selected_mask;
    dyn_kv_resize_zero_vector(selected_mask, (size_t) history_len);
    std::vector<uint32_t> selected_history;
    selected_history.reserve((size_t) std::max<uint32_t>(1, keep_history));

    uint32_t keep_count = 0;
    for (uint32_t t = 0; t < history_len && keep_count < keep_history; ++t) {
        if (dyn_kv_prompt_protected_pos(tokens[t].pos, st.prompt_len, n_sink, protect_query, window_size)) {
            selected_mask[t] = 1;
            selected_history.push_back(t);
            keep_count++;
        }
    }

    uint32_t remaining_slots = keep_history - keep_count;

    std::vector<int> cluster_quota;
    dyn_kv_resize_zero_vector(cluster_quota, (size_t) C);

    if (remaining_slots > 0) {
        float total_imp = 0.0f;
        int non_empty = 0;
        for (uint32_t c = 0; c < C; ++c) {
            if (cluster_counts[c] > 0) non_empty++;
            total_imp += cluster_importance[c];
        }

        if (total_imp <= 1e-9f) {
            total_imp = 0.0f;
            for (uint32_t c = 0; c < C; ++c) {
                cluster_importance[c] = (float) cluster_counts[c];
                total_imp += cluster_importance[c];
            }
        }

        if (total_imp <= 1e-9f) {
            total_imp = (float) C;
            for (uint32_t c = 0; c < C; ++c) {
                cluster_importance[c] = 1.0f;
            }
        }

        int quota_sum = 0;
        for (uint32_t c = 0; c < C; ++c) {
            if (cluster_counts[c] <= 0) {
                cluster_quota[c] = 0;
                continue;
            }

            int q = (int) floorf((cluster_importance[c] / total_imp) * (float) remaining_slots + 0.5f);
            if (q < 1 && remaining_slots >= (uint32_t) non_empty) q = 1;
            if (q > cluster_counts[c]) q = cluster_counts[c];

            cluster_quota[c] = q;
            quota_sum += q;
        }

        int diff = (int) remaining_slots - quota_sum;
        if (diff > 0) {
            for (int iter = 0; iter < diff; ++iter) {
                int best = -1;
                float best_imp = -1.0f;

                for (uint32_t c = 0; c < C; ++c) {
                    if (cluster_quota[c] >= cluster_counts[c]) continue;
                    if (cluster_importance[c] > best_imp) {
                        best_imp = cluster_importance[c];
                        best = (int) c;
                    }
                }

                if (best < 0) break;
                cluster_quota[(uint32_t) best] += 1;
            }
        } else if (diff < 0) {
            diff = -diff;

            for (int iter = 0; iter < diff; ++iter) {
                int worst = -1;
                float worst_imp = std::numeric_limits<float>::infinity();

                for (uint32_t c = 0; c < C; ++c) {
                    if (cluster_quota[c] <= 0) continue;
                    if (cluster_importance[c] < worst_imp) {
                        worst_imp = cluster_importance[c];
                        worst = (int) c;
                    }
                }

                if (worst < 0) break;
                cluster_quota[(uint32_t) worst] -= 1;
            }
        }

        // Per-cluster selection by token score.
        struct score_index_pair {
            uint32_t idx;
            float    score;
        };

        for (uint32_t c = 0; c < C && keep_count < keep_history; ++c) {
            int quota = cluster_quota[c];
            if (quota <= 0) continue;

            const auto & toks = cluster_tokens[c];
            if (toks.empty()) continue;

            std::vector<score_index_pair> pairs;
            pairs.reserve(toks.size());

            for (uint32_t idx : toks) {
                pairs.push_back({ idx, token_scores[idx] });
            }

            std::sort(pairs.begin(), pairs.end(), [](const score_index_pair & a, const score_index_pair & b) {
                if (a.score > b.score) return true;
                if (a.score < b.score) return false;
                return a.idx < b.idx;
            });

            for (size_t i = 0; i < pairs.size() && quota > 0 && keep_count < keep_history; ++i) {
                const uint32_t idx = pairs[i].idx;
                if (!selected_mask[idx]) {
                    selected_mask[idx] = 1;
                    selected_history.push_back(idx);
                    keep_count++;
                    quota--;
                }
            }
        }

        // Fill remaining slots globally (if some quotas couldn't be satisfied).
        if (keep_count < keep_history) {
            std::vector<score_index_pair> pairs;
            pairs.reserve(history_len);

            for (uint32_t t = 0; t < history_len; ++t) {
                pairs.push_back({ t, token_scores[t] });
            }

            std::sort(pairs.begin(), pairs.end(), [](const score_index_pair & a, const score_index_pair & b) {
                if (a.score > b.score) return true;
                if (a.score < b.score) return false;
                return a.idx < b.idx;
            });

            for (size_t i = 0; i < pairs.size() && keep_count < keep_history; ++i) {
                const uint32_t idx = pairs[i].idx;
                if (!selected_mask[idx]) {
                    selected_mask[idx] = 1;
                    selected_history.push_back(idx);
                    keep_count++;
                }
            }
        }
    }

    // If we still couldn't fill, shrink keep_history (should be very rare).
    if (keep_count < keep_history) {
        keep_history = keep_count;
    }

    // Build ordered selected_history directly from selected_mask (stable).
    std::vector<uint32_t> ordered_history;
    ordered_history.reserve((size_t) std::max<uint32_t>(1, keep_history));

    for (uint32_t t = 0; t < history_len && ordered_history.size() < keep_history; ++t) {
        if (selected_mask[t]) {
            ordered_history.push_back(t);
        }
    }
    keep_history = (uint32_t) ordered_history.size();

    // ===== Step 3: Evict history tokens not selected (window is hard-kept) =====
    std::vector<uint8_t> keep_cell(size, 0);

    for (uint32_t idx : ordered_history) {
        keep_cell[tokens[idx].cell] = 1;
    }
    for (uint32_t t = history_len; t < cur_tokens; ++t) {
        keep_cell[tokens[t].cell] = 1;
    }

    const uint32_t used_before = used;
    uint32_t new_head = size;

    for (uint32_t t = 0; t < history_len; ++t) {
        const uint32_t cell_id = tokens[t].cell;
        if (keep_cell[cell_id]) continue;

        if (cells[cell_id].pos >= 0 && !cells[cell_id].is_empty()) {
            used--;
        }

        cells[cell_id] = llama_kv_cell();
        dyn_kv_data[cell_id] = llama_kv_cache_token_data();

        new_head = std::min(new_head, cell_id);
    }

    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return used_before - used;
}

bool llama_kv_cache_runq::apply_generate_kv_policy(
        llama_seq_id seq_id,
        llama_pos cur_pos,
        const llama_cparams & cparams,
        uint32_t ctx_len) {
    if (seq_id < 0 || ctx_len == 0 || used_l.empty()) {
        return false;
    }

    uint32_t used_seq_any = 0;
    float total_entropy = 0.0f;
    uint32_t valid_entropy_layers = 0;
    bool needs_prefill = false;
    uint32_t total_evicted = 0;
    bool did_decode_work = false;
    const uint64_t t_start_ns = profile.enabled ? dyn_kv_now_ns() : 0;
    auto finish = [&](bool did_work) -> bool {
        if (profile.enabled) {
            kv_dyn_profile_record_apply(dyn_kv_now_ns() - t_start_ns, needs_prefill, did_work, total_evicted);
        }
        return did_work;
    };

    auto it_inst = instruction_len_by_seq.find(seq_id);
    int instruction_q_len = it_inst != instruction_len_by_seq.end() ? (int) it_inst->second : (int) cparams.kv_dyn_query;
    if (instruction_q_len <= 0) instruction_q_len = 64;
    if (instruction_q_len > 256) instruction_q_len = 256;

    for (size_t il = 0; il < used_l.size(); ++il) {
        auto & st = seq_state_l[il][seq_id];
        const uint32_t used_seq_l = st.live_tokens;
        used_seq_any = std::max(used_seq_any, used_seq_l);
        st.instruction_len = instruction_q_len;
        if (!st.prefill_completed) {
            needs_prefill = true;
        }
        if (st.entropy_samples > 0 && st.average_attention_entropy > 1e-9f) {
            total_entropy += st.average_attention_entropy;
            valid_entropy_layers += 1;
        }
    }

    if (used_seq_any == 0) {
        return finish(false);
    }

    const uint32_t n_sink = cparams.kv_dyn_sink;
    const uint32_t window_size = cparams.kv_dyn_recent;
    const uint32_t instruction_keep = (uint32_t) instruction_q_len;

    // runq.c::generate uses semantic_base_budget as the root budget and lets each layer
    // grow to B + 2W with eviction triggered at B + W. llama.cpp still has ctx_len as the
    // hard per-sequence ceiling, so cap B to leave room for the decode growth window.
    const uint64_t growth_slack = 2ull * (uint64_t) window_size;
    const uint32_t budget_cap_by_ctx = growth_slack < (uint64_t) ctx_len
            ? (uint32_t) ((uint64_t) ctx_len - growth_slack)
            : ctx_len;

    uint32_t semantic_base_budget = cparams.kv_dyn_max > 0 ? cparams.kv_dyn_max : 1024u;
    semantic_base_budget = std::min(semantic_base_budget, std::max<uint32_t>(budget_cap_by_ctx, 1u));
    semantic_base_budget = std::max<uint32_t>(semantic_base_budget, 1u);

    const uint32_t seq_len_total = cur_pos >= 0 ? (uint32_t) (cur_pos + 1) : used_seq_any;
    const uint32_t prompt_len_stored = get_prompt_len(seq_id);
    const uint32_t prompt_len_total = prompt_len_stored > 0 ? prompt_len_stored : seq_len_total;
    int branch_mode = 3;
    if (cparams.kv_dyn_branch_threshold > 0 && prompt_len_total < cparams.kv_dyn_branch_threshold) {
        branch_mode = 1;
    }

    const float avg_entropy = valid_entropy_layers > 0 ? (total_entropy / (float) valid_entropy_layers) : 0.0f;
    if (needs_prefill) {
        const float entropy_alpha = 0.3f;
        const size_t n_layer_size = used_l.size();
        const uint32_t n_layer = (uint32_t) n_layer_size;
        const llama_pos prompt_len = (llama_pos) prompt_len_total;
        const uint32_t prompt_budget_cap = std::max<uint32_t>(1u, prompt_len_total);
        const uint32_t ctx_budget_cap = std::max<uint32_t>(1u, budget_cap_by_ctx);
        const uint32_t protected_count = std::min<uint32_t>(
                prompt_budget_cap,
                dyn_kv_prompt_protected_count(prompt_len, n_sink, instruction_keep, window_size));
        const uint32_t min_budget_floor = (uint32_t) std::max<int32_t>(
                20, (int32_t) ((float) semantic_base_budget * 0.1f));
        const uint32_t max_budget_floor = std::max<uint32_t>(20u, semantic_base_budget * 2u);

        std::vector<float> candidate_budget(n_layer_size, 0.0f);
        std::vector<float> layer_priority(n_layer_size, 0.0f);
        std::vector<uint32_t> layer_min(n_layer_size, 1u);
        std::vector<uint32_t> layer_max(n_layer_size, 1u);
        std::vector<uint32_t> assigned_budget(n_layer_size, 1u);
        uint64_t global_target = 0;
        float max_variance = 0.0f;

        for (size_t il = 0; il < used_l.size(); ++il) {
            auto & st = seq_state_l[il][seq_id];

            st.prompt_len = prompt_len;
            st.kv_dim = hparams.n_embd_k_gqa((int) il);
            st.n_head = hparams.n_head((int) il);
            st.n_head_kv = hparams.n_head_kv((int) il);

            float ratio = (float) ((int) n_layer - (int) il + 1) / (float) ((int) n_layer + 1);
            float base_budget_f = (float) semantic_base_budget * ratio;
            if (base_budget_f < 80.0f) {
                base_budget_f = 80.0f;
            }

            uint32_t base_budget = (uint32_t) std::max(1, (int) base_budget_f);
            base_budget = std::min<uint32_t>(base_budget, prompt_budget_cap);

            st.base_budget = base_budget;
            st.semantic_budget = base_budget;
            st.sink_token_count = n_sink;
            st.max_capacity = std::min<uint32_t>(ctx_len, base_budget + 2u * window_size);
            st.allocated_capacity = st.max_capacity;
            st.decode_eviction_trigger = std::min<uint32_t>(ctx_len, base_budget + window_size);
            st.cluster_intra_variance = 0.0f;

            const uint32_t dry_run_budget = std::max<uint32_t>(base_budget, protected_count);
            prompt_compress_layer(
                    il, seq_id, prompt_len, cur_pos, dry_run_budget,
                    n_sink, instruction_keep, window_size, branch_mode, ctx_len, avg_entropy, true);

            if (st.cluster_intra_variance > max_variance) {
                max_variance = st.cluster_intra_variance;
            }
            global_target += base_budget;
        }

        double candidate_sum = 0.0;
        uint64_t sum_min = 0;
        uint64_t sum_max = 0;

        for (size_t il = 0; il < used_l.size(); ++il) {
            auto & st = seq_state_l[il][seq_id];

            float entropy_ratio = 1.0f;
            if (avg_entropy > 1e-9f && st.average_attention_entropy > 1e-9f) {
                entropy_ratio = st.average_attention_entropy / avg_entropy;
                if (!std::isfinite(entropy_ratio) || entropy_ratio <= 0.0f) {
                    entropy_ratio = 1.0f;
                }
            }
            entropy_ratio = std::max(0.05f, entropy_ratio);

            const float budget_f = (float) st.base_budget * powf(entropy_ratio, entropy_alpha);
            candidate_budget[il] = std::isfinite(budget_f) && budget_f > 0.0f ? budget_f : (float) st.base_budget;
            candidate_sum += candidate_budget[il];

            uint32_t min_budget = std::max<uint32_t>(1u, min_budget_floor);
            if (min_budget < protected_count) {
                min_budget = protected_count;
            }
            min_budget = std::min<uint32_t>(min_budget, prompt_budget_cap);

            uint32_t max_budget = std::min<uint32_t>(max_budget_floor, prompt_budget_cap);
            max_budget = std::min<uint32_t>(max_budget, ctx_budget_cap);
            if (max_budget < min_budget) {
                max_budget = min_budget;
            }

            layer_min[il] = min_budget;
            layer_max[il] = max_budget;
            sum_min += min_budget;
            sum_max += max_budget;

            const float variance_ratio = max_variance > 1e-9f
                    ? std::max(0.0f, st.cluster_intra_variance / max_variance)
                    : 0.0f;
            layer_priority[il] = entropy_ratio + variance_ratio;
        }

        uint64_t target_total = global_target;
        if (target_total < sum_min) {
            target_total = sum_min;
        }
        if (target_total > sum_max) {
            target_total = sum_max;
        }

        uint64_t assigned_total = 0;
        const double scale = candidate_sum > 1e-9 ? ((double) target_total / candidate_sum) : 1.0;
        for (size_t il = 0; il < used_l.size(); ++il) {
            double scaled = (double) candidate_budget[il] * scale;
            if (!std::isfinite(scaled) || scaled < 1.0) {
                scaled = (double) seq_state_l[il][seq_id].base_budget;
            }
            uint32_t budget = (uint32_t) std::max(1.0, std::floor(scaled + 0.5));
            budget = std::max<uint32_t>(budget, layer_min[il]);
            budget = std::min<uint32_t>(budget, layer_max[il]);
            assigned_budget[il] = budget;
            assigned_total += budget;
        }

        std::vector<size_t> order(n_layer_size);
        for (size_t il = 0; il < n_layer_size; ++il) {
            order[il] = il;
        }

        if (assigned_total > target_total) {
            uint64_t excess = assigned_total - target_total;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (layer_priority[a] < layer_priority[b]) return true;
                if (layer_priority[a] > layer_priority[b]) return false;
                return a > b;
            });
            for (size_t idx : order) {
                if (excess == 0) {
                    break;
                }
                if (assigned_budget[idx] <= layer_min[idx]) {
                    continue;
                }
                const uint32_t removable = assigned_budget[idx] - layer_min[idx];
                const uint32_t delta = (uint32_t) std::min<uint64_t>(removable, excess);
                assigned_budget[idx] -= delta;
                excess -= delta;
            }
        } else if (assigned_total < target_total) {
            uint64_t spare = target_total - assigned_total;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (layer_priority[a] > layer_priority[b]) return true;
                if (layer_priority[a] < layer_priority[b]) return false;
                return a < b;
            });
            for (size_t idx : order) {
                if (spare == 0) {
                    break;
                }
                if (assigned_budget[idx] >= layer_max[idx]) {
                    continue;
                }
                const uint32_t room = layer_max[idx] - assigned_budget[idx];
                const uint32_t delta = (uint32_t) std::min<uint64_t>(room, spare);
                assigned_budget[idx] += delta;
                spare -= delta;
            }
        }

        for (size_t il = 0; il < used_l.size(); ++il) {
            auto & st = seq_state_l[il][seq_id];
            const uint32_t semantic_budget = assigned_budget[il];

            st.semantic_budget = semantic_budget;
            st.sink_token_count = n_sink;
            st.max_capacity = std::min<uint32_t>(ctx_len, semantic_budget + 2u * window_size);
            st.allocated_capacity = st.max_capacity;
            st.decode_eviction_trigger = std::min<uint32_t>(ctx_len, semantic_budget + window_size);

            const uint32_t layer_evicted = prompt_compress_layer(
                    il, seq_id, prompt_len, cur_pos, semantic_budget,
                    n_sink, instruction_keep, window_size, branch_mode, ctx_len, avg_entropy);
            total_evicted += layer_evicted;

            st.prefill_completed = true;
            st.query_cache.clear();
            st.query_cache_dim  = 0;
            st.query_cache_cap  = 0;
            st.query_cache_size = 0;
            st.query_cache_head = 0;
        }

        return finish(true);
    }

    for (size_t il = 0; il < used_l.size(); ++il) {
        auto it_st = seq_state_l[il].find(seq_id);
        if (it_st == seq_state_l[il].end()) {
            continue;
        }

        auto & st = it_st->second;
        if (!st.prefill_completed) {
            continue;
        }

        const uint32_t used_seq_l = st.live_tokens;

        if (used_seq_l == 0) {
            continue;
        }

        const uint32_t target_used = st.semantic_budget > 0 ? std::min(st.semantic_budget, used_seq_l) : used_seq_l;
        const uint32_t trigger_limit = st.decode_eviction_trigger > 0
                ? st.decode_eviction_trigger
                : std::min<uint32_t>(ctx_len, target_used + window_size);

        if (used_seq_l >= trigger_limit && used_seq_l > target_used) {
            did_decode_work = true;
            const uint32_t layer_evicted = hybrid_evict_layer(
                    il, seq_id, cur_pos, target_used,
                    n_sink, window_size, branch_mode, ctx_len);
            total_evicted += layer_evicted;
        }
    }

    return finish(did_decode_work);
}

uint32_t llama_kv_cache_runq::prompt_compress_layer_fallback(
        size_t il,
        llama_seq_id seq_id,
        llama_pos prompt_len,
        llama_pos cur_pos,
        uint32_t target_used,
        uint32_t n_sink,
        uint32_t n_query,
        uint32_t window_size,
        int branch_mode,
        uint32_t ctx_len) {
    const uint64_t t_start_ns = profile.enabled ? dyn_kv_now_ns() : 0;
    auto finish = [&](uint32_t evicted) -> uint32_t {
        if (profile.enabled) {
            kv_dyn_profile_record_prompt(dyn_kv_now_ns() - t_start_ns, evicted, true);
        }
        return evicted;
    };

    if (il >= used_l.size() || seq_id < 0 || prompt_len <= 0 || target_used == 0) {
        return finish(0);
    }

    (void) cur_pos;
    (void) window_size;
    (void) branch_mode;
    (void) ctx_len;

    auto & st = seq_state_l[il][seq_id];
    st.n_clusters = 0;
    st.cluster_centers.clear();
    st.cluster_intra_variance = 0.0f;
    st.sink_token_count = prompt_len > 0 ? std::min<uint32_t>(n_sink, (uint32_t) prompt_len) : 0;

    auto & prompt_tokens = scratch.tokens;
    prompt_tokens.clear();
    prompt_tokens.reserve(used_l[il]);
    for (uint32_t i = 0; i < used_l[il]; ++i) {
        if (seq_id_l[il][i] != seq_id) {
            continue;
        }
        const llama_pos pos = pos_l[il][i];
        if (pos < 0 || pos >= prompt_len) {
            continue;
        }
        prompt_tokens.push_back({ i, pos });
    }

    if (prompt_tokens.empty()) {
        return finish(0);
    }

    if ((int32_t) n_query <= 0) n_query = 64;
    if (n_query > 256) n_query = 256;
    if ((int64_t) prompt_len <= (int64_t) n_sink) {
        return finish(0);
    }
    if (n_query > (uint32_t) (prompt_len - (llama_pos) n_sink)) {
        n_query = (uint32_t) (prompt_len - (llama_pos) n_sink);
    }

    const uint32_t prompt_len_u = (uint32_t) prompt_len;
    target_used = std::min<uint32_t>(target_used, (uint32_t) prompt_tokens.size());
    const uint32_t protected_count = dyn_kv_prompt_protected_count(prompt_len, n_sink, n_query, window_size);
    if (target_used < protected_count) {
        target_used = std::min<uint32_t>(protected_count, (uint32_t) prompt_tokens.size());
    }
    if (target_used >= prompt_tokens.size()) {
        return finish(0);
    }

    const uint32_t q_start = prompt_len_u - n_query;
    auto & keep_pos = scratch.keep_pos;
    dyn_kv_resize_zero_vector(keep_pos, (size_t) prompt_len_u);
    uint32_t keep_count = 0;

    auto try_keep_pos = [&](uint32_t pos) {
        if (pos >= prompt_len_u || keep_pos[(size_t) pos]) {
            return;
        }
        keep_pos[(size_t) pos] = 1;
        keep_count += 1;
    };

    for (uint32_t pos = 0; pos < prompt_len_u && keep_count < target_used; ++pos) {
        if (dyn_kv_prompt_protected_pos((llama_pos) pos, prompt_len, n_sink, n_query, window_size)) {
            try_keep_pos(pos);
        }
    }

    if (keep_count < target_used) {
        for (llama_pos pos = prompt_len - 1; pos >= 0 && keep_count < target_used; --pos) {
            const uint32_t upos = (uint32_t) pos;
            if (!keep_pos[(size_t) upos]) {
                try_keep_pos(upos);
            }
            if (pos == 0) {
                break;
            }
        }
    }

    auto & keep_indices = scratch.keep_indices;
    keep_indices.clear();
    keep_indices.reserve(used_l[il]);
    uint32_t seq_before = 0;
    uint32_t seq_after = 0;

    for (uint32_t read = 0; read < used_l[il]; ++read) {
        const llama_seq_id sid = seq_id_l[il][read];
        const llama_pos pos = pos_l[il][read];
        if (sid != seq_id || pos < 0) {
            keep_indices.push_back(read);
            continue;
        }

        seq_before += 1;
        bool keep = true;
        if (pos < prompt_len) {
            keep = keep_pos[(size_t) pos] != 0;
        }

        if (keep) {
            keep_indices.push_back(read);
            seq_after += 1;
        }
    }

    compact_layer_keep_indices(il, keep_indices);
    used_l[il] = (uint32_t) keep_indices.size();
    head_l[il] = used_l[il];
    n_kv_l[il] = used_l[il];
    st.live_tokens = seq_after;

    return finish(seq_before - seq_after);
}

uint32_t llama_kv_cache_runq::score_evict_layer(
        size_t il,
        llama_seq_id seq_id,
        llama_pos cur_pos,
        uint32_t target_used,
        uint32_t n_sink,
        uint32_t n_recent,
        int branch_mode,
        uint32_t ctx_len) {
    const uint64_t t_start_ns = profile.enabled ? dyn_kv_now_ns() : 0;
    auto finish = [&](uint32_t evicted) -> uint32_t {
        if (profile.enabled) {
            kv_dyn_profile_record_score(dyn_kv_now_ns() - t_start_ns, evicted);
        }
        return evicted;
    };

    if (il >= used_l.size() || seq_id < 0 || target_used == 0) {
        return finish(0);
    }

    auto it_st = seq_state_l[il].find(seq_id);
    if (it_st == seq_state_l[il].end()) {
        return finish(0);
    }

    const llama_pos prompt_len = it_st->second.prompt_len;
    const uint32_t protect_query = it_st->second.instruction_len > 0 ? (uint32_t) it_st->second.instruction_len : n_recent;

    auto & tokens = scratch.tokens;
    tokens.clear();
    tokens.reserve(used_l[il]);
    bool tokens_sorted = true;
    for (uint32_t i = 0; i < used_l[il]; ++i) {
        if (seq_id_l[il][i] != seq_id || pos_l[il][i] < 0) {
            continue;
        }
        const llama_pos pos = pos_l[il][i];
        if (!tokens.empty()) {
            const auto & prev = tokens.back();
            if (prev.pos > pos || (prev.pos == pos && prev.cell > i)) {
                tokens_sorted = false;
            }
        }
        tokens.push_back({ i, pos });
    }

    if (tokens.empty()) {
        return finish(0);
    }

    if (!tokens_sorted) {
        std::sort(tokens.begin(), tokens.end(), [](const token_cell & a, const token_cell & b) {
            if (a.pos < b.pos) return true;
            if (a.pos > b.pos) return false;
            return a.cell < b.cell;
        });
    }

    uint32_t cur_tokens = (uint32_t) tokens.size();
    target_used = std::min<uint32_t>(target_used, cur_tokens);
    uint32_t protected_total = 0;
    for (uint32_t i = 0; i < cur_tokens; ++i) {
        if (dyn_kv_prompt_protected_pos(tokens[i].pos, prompt_len, n_sink, protect_query, n_recent)) {
            protected_total++;
        }
    }
    if (target_used < protected_total) {
        target_used = protected_total;
    }
    if (target_used >= cur_tokens) {
        return finish(0);
    }

    uint32_t keep_recent = std::min<uint32_t>(n_recent, target_used);
    keep_recent = std::min<uint32_t>(keep_recent, cur_tokens);
    uint32_t history_len = cur_tokens - keep_recent;
    uint32_t keep_history = target_used > keep_recent ? (target_used - keep_recent) : 0;
    while (keep_recent > 0) {
        uint32_t protected_history = 0;
        for (uint32_t i = 0; i < history_len; ++i) {
            if (dyn_kv_prompt_protected_pos(tokens[i].pos, prompt_len, n_sink, protect_query, n_recent)) {
                protected_history++;
            }
        }
        if (protected_history <= keep_history) {
            break;
        }
        uint32_t reduce = protected_history - keep_history;
        if (reduce > keep_recent) reduce = keep_recent;
        if (reduce == 0) break;
        keep_recent -= reduce;
        history_len = cur_tokens - keep_recent;
        keep_history = target_used > keep_recent ? (target_used - keep_recent) : 0;
    }
    if (history_len == 0) {
        return finish(0);
    }

    if (keep_history >= history_len) {
        return finish(0);
    }

    auto & selected_mask = scratch.selected_mask;
    dyn_kv_resize_zero_vector(selected_mask, (size_t) history_len);
    uint32_t keep_count = 0;
    for (uint32_t i = 0; i < history_len && keep_count < keep_history; ++i) {
        if (dyn_kv_prompt_protected_pos(tokens[i].pos, prompt_len, n_sink, protect_query, n_recent)) {
            selected_mask[(size_t) i] = 1;
            keep_count += 1;
        }
    }

    auto & pairs = scratch.score_pairs;
    pairs.clear();
    pairs.reserve(history_len);
    for (uint32_t i = 0; i < history_len; ++i) {
        if (selected_mask[(size_t) i]) {
            continue;
        }
        const uint32_t cell_id = tokens[i].cell;
        const llama_kv_cache_token_data & td = dyn_data_l[il][cell_id];
        const float score = dyn_kv_token_score(td, tokens[i].pos, cur_pos, prompt_len, n_recent, branch_mode, ctx_len, (uint32_t) il, (uint32_t) hparams.n_layer);
        pairs.push_back({ i, score });
    }

    const uint32_t need_pairs = keep_history > keep_count ? (keep_history - keep_count) : 0;
    if (need_pairs > 0 && !pairs.empty()) {
        auto pair_desc = [](const score_index_pair & a, const score_index_pair & b) {
            if (a.score > b.score) return true;
            if (a.score < b.score) return false;
            return a.idx < b.idx;
        };

        if (need_pairs < pairs.size()) {
            std::nth_element(pairs.begin(), pairs.begin() + need_pairs, pairs.end(), pair_desc);
        }

        const uint32_t limit = std::min<uint32_t>(need_pairs, (uint32_t) pairs.size());
        for (uint32_t i = 0; i < limit; ++i) {
            const auto & pr = pairs[(size_t) i];
            selected_mask[(size_t) pr.idx] = 1;
            keep_count += 1;
        }
    }

    auto & keep_cell = scratch.keep_cell;
    dyn_kv_resize_zero_vector(keep_cell, (size_t) used_l[il]);
    for (uint32_t i = 0; i < history_len; ++i) {
        if (selected_mask[(size_t) i]) {
            keep_cell[(size_t) tokens[i].cell] = 1;
        }
    }
    for (uint32_t i = history_len; i < cur_tokens; ++i) {
        keep_cell[(size_t) tokens[i].cell] = 1;
    }

    auto & keep_indices = scratch.keep_indices;
    keep_indices.clear();
    keep_indices.reserve(used_l[il]);
    uint32_t seq_before = 0;
    uint32_t seq_after = 0;

    for (uint32_t read = 0; read < used_l[il]; ++read) {
        if (seq_id_l[il][read] != seq_id || pos_l[il][read] < 0) {
            keep_indices.push_back(read);
            continue;
        }

        seq_before += 1;
        if (keep_cell[(size_t) read]) {
            keep_indices.push_back(read);
            seq_after += 1;
        }
    }

    compact_layer_keep_indices(il, keep_indices);
    used_l[il] = (uint32_t) keep_indices.size();
    head_l[il] = used_l[il];
    n_kv_l[il] = used_l[il];
    it_st->second.live_tokens = seq_after;

    return finish(seq_before - seq_after);
}

uint32_t llama_kv_cache_runq::prompt_compress_layer(
        size_t il,
        llama_seq_id seq_id,
        llama_pos prompt_len,
        llama_pos cur_pos,
        uint32_t target_used,
        uint32_t n_sink,
        uint32_t n_query,
        uint32_t window_size,
        int branch_mode,
        uint32_t ctx_len,
        float avg_entropy,
        bool dry_run) {
    const uint64_t t_start_ns = profile.enabled ? dyn_kv_now_ns() : 0;
    auto finish = [&](uint32_t evicted) -> uint32_t {
        if (profile.enabled) {
            kv_dyn_profile_record_prompt(dyn_kv_now_ns() - t_start_ns, evicted, false);
        }
        return evicted;
    };
    auto fallback_or_finish = [&]() -> uint32_t {
        if (dry_run) {
            return finish(0);
        }
        return prompt_compress_layer_fallback(il, seq_id, prompt_len, cur_pos, target_used, n_sink, n_query, window_size, branch_mode, ctx_len);
    };

    if (il >= used_l.size() || seq_id < 0 || prompt_len <= 0 || target_used == 0) {
        return finish(0);
    }

    auto & st = seq_state_l[il][seq_id];
    st.n_clusters = 0;
    st.cluster_centers.clear();
    st.cluster_intra_variance = 0.0f;
    st.sink_token_count = prompt_len > 0 ? std::min<uint32_t>(n_sink, (uint32_t) prompt_len) : 0;

    const uint32_t kv_dim = hparams.n_embd_k_gqa((int) il);
    const uint32_t n_head = hparams.n_head((int) il);
    const uint32_t n_head_kv = hparams.n_head_kv((int) il);
    if (kv_dim == 0 || n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0) {
        return fallback_or_finish();
    }

    if ((int32_t) n_query <= 0) n_query = 64;
    if (n_query > 256) n_query = 256;
    if ((int64_t) prompt_len <= (int64_t) n_sink) {
        return finish(0);
    }
    if (n_query > (uint32_t) (prompt_len - (llama_pos) n_sink)) {
        n_query = (uint32_t) (prompt_len - (llama_pos) n_sink);
    }

    const uint32_t prompt_len_u = (uint32_t) prompt_len;
    auto & pos_to_cell = scratch.pos_to_cell;
    pos_to_cell.assign((size_t) prompt_len_u, size);
    uint32_t prompt_token_count = 0;

    for (uint32_t i = 0; i < used_l[il]; ++i) {
        if (seq_id_l[il][i] != seq_id) {
            continue;
        }
        const llama_pos pos = pos_l[il][i];
        if (pos < 0 || pos >= prompt_len) {
            continue;
        }
        pos_to_cell[(size_t) pos] = i;
        prompt_token_count += 1;
    }

    if (prompt_token_count == 0) {
        return finish(0);
    }

    const llama_pos cluster_start = (llama_pos) n_sink;
    const llama_pos query_start = prompt_len - (llama_pos) n_query;
    const llama_pos cluster_end = query_start;
    const int cluster_seq_len = (int) (cluster_end - cluster_start);
    target_used = std::min(target_used, prompt_token_count);
    const uint32_t protected_count = dyn_kv_prompt_protected_count(prompt_len, n_sink, n_query, window_size);
    if (target_used < protected_count) {
        target_used = std::min<uint32_t>(protected_count, prompt_token_count);
    }
    if (cluster_seq_len < 8) {
        return fallback_or_finish();
    }

    for (llama_pos pos = cluster_start; pos < cluster_end; ++pos) {
        if (pos_to_cell[(size_t) pos] == size) {
            return fallback_or_finish();
        }
    }

    const ggml_tensor * k_cache = k_l[il];
    if (k_cache == nullptr || (k_cache->type != GGML_TYPE_F16 && k_cache->type != GGML_TYPE_F32)) {
        return fallback_or_finish();
    }

    auto & cluster_keys = scratch.cluster_keys;
    cluster_keys.assign((size_t) cluster_seq_len * (size_t) kv_dim, 0.0f);
    for (int i = 0; i < cluster_seq_len; ++i) {
        const uint32_t cell_idx = pos_to_cell[(size_t) (cluster_start + i)];
        float * dst = cluster_keys.data() + (size_t) i * (size_t) kv_dim;
        if (!dyn_kv_read_row_f32(k_cache, cell_idx, kv_dim, dst)) {
            return fallback_or_finish();
        }
    }

    int max_possible_k = cluster_seq_len / 4;
    if (max_possible_k > 100) max_possible_k = 100;
    if (max_possible_k < 2) max_possible_k = 2;

    int target_cluster_size = 32;
    if (avg_entropy > 1e-6f && st.average_attention_entropy > 1e-9f) {
        float mean_entropy = avg_entropy;
        if (mean_entropy < 1e-6f) {
            mean_entropy = 1.0f;
        }

        float ratio = st.average_attention_entropy / (mean_entropy + 1e-6f);
        ratio = std::max(0.5f, std::min(ratio, 2.0f));

        const float adaptive = (float) target_cluster_size / ratio;
        int adaptive_size = (int) (adaptive + 0.5f);
        adaptive_size = std::max(16, std::min(adaptive_size, 64));
        target_cluster_size = adaptive_size;
    }

    int k = dyn_kv_choose_num_clusters_heuristic(cluster_seq_len, target_cluster_size);
    if (k > max_possible_k) k = max_possible_k;
    if (k > cluster_seq_len) k = cluster_seq_len;
    if (k < 1) k = 1;

    uint32_t seed = 0x9E3779B9u;
    seed ^= (uint32_t) il * 0x85EBCA6Bu;
    seed ^= prompt_len_u * 0xC2B2AE35u;
    seed ^= kv_dim * 0x27D4EB2Fu;
    seed ^= (uint32_t) seq_id * 0x165667B1u;
    dyn_kv_rng rng(seed);

    auto & assignments = scratch.assignments;
    assignments.assign((size_t) cluster_seq_len, -1);
    auto & centers = scratch.centers;
    centers.assign((size_t) k * (size_t) kv_dim, 0.0f);
    if (!dyn_kv_kmeans_fixed_k_euclidean(
                cluster_keys.data(), cluster_seq_len, kv_dim, k,
                30, 1e-4f, 3, assignments.data(), centers.data(), rng)) {
        return fallback_or_finish();
    }

    float variance_sum = 0.0f;
    int variance_count = 0;
    for (int i = 0; i < cluster_seq_len; ++i) {
        const int cid = assignments[(size_t) i];
        if (cid < 0 || cid >= k) continue;
        const float * vec = cluster_keys.data() + (size_t) i * (size_t) kv_dim;
        const float * center = centers.data() + (size_t) cid * (size_t) kv_dim;
        variance_sum += dyn_kv_distance_sq_f32(vec, center, kv_dim);
        variance_count += 1;
    }
    st.cluster_intra_variance = variance_count > 0 ? variance_sum / (float) variance_count : 0.0f;

    if (dry_run) {
        st.n_clusters = (uint32_t) k;
        st.cluster_centers = centers;
        return finish(0);
    }

    auto & clusters = scratch.clusters;
    clusters.resize((size_t) k);
    for (auto & cluster : clusters) {
        cluster.clear();
    }
    for (int i = 0; i < cluster_seq_len; ++i) {
        const int cid = assignments[(size_t) i];
        if (cid >= 0 && cid < k) {
            clusters[(size_t) cid].push_back((uint32_t) (cluster_start + i));
        }
    }

    auto & tokens_to_keep = scratch.tokens_to_keep;
    tokens_to_keep.clear();
    tokens_to_keep.reserve((size_t) prompt_len_u);
    auto & selected_prompt_pos = scratch.selected_prompt_pos;
    dyn_kv_resize_zero_vector(selected_prompt_pos, (size_t) prompt_len_u);
    auto try_keep_pos = [&](uint32_t pos) -> bool {
        if (pos >= prompt_len_u || selected_prompt_pos[(size_t) pos]) {
            return false;
        }
        selected_prompt_pos[(size_t) pos] = 1;
        tokens_to_keep.push_back(pos);
        return true;
    };

    const uint32_t q_start = (uint32_t) query_start;
    for (uint32_t pos = 0; pos < prompt_len_u && tokens_to_keep.size() < target_used; ++pos) {
        if (dyn_kv_prompt_protected_pos((llama_pos) pos, prompt_len, n_sink, n_query, window_size)) {
            try_keep_pos(pos);
        }
    }

    uint32_t remaining_budget = tokens_to_keep.size() < target_used ? (target_used - (uint32_t) tokens_to_keep.size()) : 0;
    if (remaining_budget > 0 && il <= 1) {
        const uint32_t available_middle = q_start > n_sink ? (q_start - n_sink) : 0;
        const uint32_t keep_middle = std::min<uint32_t>(remaining_budget, available_middle);
        const uint32_t recent_begin = q_start - keep_middle;
        for (uint32_t pos = recent_begin; pos < q_start && remaining_budget > 0; ++pos) {
            if (!selected_prompt_pos[(size_t) pos] && try_keep_pos(pos)) {
                remaining_budget -= 1;
            }
        }
    } else if (remaining_budget > 0 && k > 0 && !st.query_cache.empty() && st.query_cache_dim > 0 && st.query_cache_size > 0) {
        const int total_q = (int) st.query_cache_size;
        int instruction_q_len = (int) n_query;
        if (instruction_q_len <= 0) instruction_q_len = 64;
        if (instruction_q_len > total_q) instruction_q_len = total_q;
        int recent_q_len = (int) window_size;
        if (recent_q_len > total_q - instruction_q_len) recent_q_len = total_q - instruction_q_len;
        if (recent_q_len < 0) recent_q_len = 0;

        auto cluster_attention = dyn_kv_compute_cluster_query_attention(
                st.query_cache.data(), st.query_cache_cap, st.query_cache_size,
                st.query_cache_head, st.query_cache_dim,
                clusters, centers.data(), (uint32_t) k,
                cluster_keys.data(), kv_dim, n_head, n_head_kv,
                instruction_q_len, recent_q_len, 0.7f, 0.5f,
                (uint32_t) cluster_start);

        auto & cluster_rank = scratch.cluster_rank;
        cluster_rank.resize((size_t) k);
        for (uint32_t c = 0; c < (uint32_t) k; ++c) cluster_rank[c] = c;
        std::sort(cluster_rank.begin(), cluster_rank.end(), [&](uint32_t a, uint32_t b) {
            if (cluster_attention[a] > cluster_attention[b]) return true;
            if (cluster_attention[a] < cluster_attention[b]) return false;
            return a < b;
        });

        for (uint32_t rank = 0; rank < (uint32_t) k && remaining_budget > 0; ++rank) {
            const auto & toks = clusters[(size_t) cluster_rank[rank]];
            if (toks.empty()) {
                continue;
            }
            if (toks.size() <= remaining_budget) {
                for (uint32_t pos : toks) {
                    if (remaining_budget == 0 || tokens_to_keep.size() >= target_used) break;
                    if (pos < prompt_len_u && !selected_prompt_pos[(size_t) pos] && pos < q_start && try_keep_pos(pos)) remaining_budget -= 1;
                }
            } else {
                auto ranks = dyn_kv_compute_token_query_attention(
                        st.query_cache.data(), st.query_cache_cap, st.query_cache_size,
                        st.query_cache_head, st.query_cache_dim,
                        toks, cluster_keys.data(), kv_dim, n_head, n_head_kv,
                        (uint32_t) cluster_start);
                for (const auto & pr : ranks) {
                    if (remaining_budget == 0 || tokens_to_keep.size() >= target_used) break;
                    const uint32_t pos = pr.first;
                    if (pos < prompt_len_u && !selected_prompt_pos[(size_t) pos] && pos < q_start && try_keep_pos(pos)) remaining_budget -= 1;
                }
            }
        }
    }

    if (remaining_budget > 0) {
        for (llama_pos pos = cluster_end - 1; pos >= cluster_start && remaining_budget > 0; --pos) {
            const uint32_t upos = (uint32_t) pos;
            if (upos < prompt_len_u && !selected_prompt_pos[(size_t) upos] && upos < q_start && try_keep_pos(upos)) {
                remaining_budget -= 1;
            }
            if (pos == cluster_start) {
                break;
            }
        }
    }

    auto & keep_indices = scratch.keep_indices;
    keep_indices.clear();
    keep_indices.reserve(used_l[il]);
    uint32_t seq_before = 0;
    uint32_t seq_after = 0;
    for (uint32_t read = 0; read < used_l[il]; ++read) {
        const llama_seq_id sid = seq_id_l[il][read];
        const llama_pos pos = pos_l[il][read];
        if (sid != seq_id || pos < 0) {
            keep_indices.push_back(read);
            continue;
        }
        seq_before += 1;
        bool keep = true;
        if (pos < prompt_len) {
            keep = selected_prompt_pos[(size_t) pos] != 0;
        }
        if (keep) {
            keep_indices.push_back(read);
            seq_after += 1;
        }
    }

    compact_layer_keep_indices(il, keep_indices);
    used_l[il] = (uint32_t) keep_indices.size();
    head_l[il] = used_l[il];
    n_kv_l[il] = used_l[il];
    st.live_tokens = seq_after;

    st.n_clusters = (uint32_t) k;
    st.cluster_centers = centers;
    return finish(seq_before - seq_after);
}

uint32_t llama_kv_cache_runq::hybrid_evict_layer(
        size_t il,
        llama_seq_id seq_id,
        llama_pos cur_pos,
        uint32_t target_used,
        uint32_t n_sink,
        uint32_t window_size,
        int branch_mode,
        uint32_t ctx_len) {
    const uint64_t t_start_ns = profile.enabled ? dyn_kv_now_ns() : 0;
    auto finish = [&](uint32_t evicted) -> uint32_t {
        if (profile.enabled) {
            kv_dyn_profile_record_hybrid(dyn_kv_now_ns() - t_start_ns, evicted);
        }
        return evicted;
    };

    if (il >= used_l.size() || seq_id < 0 || target_used == 0) {
        return finish(0);
    }

    auto it_st = seq_state_l[il].find(seq_id);
    if (it_st == seq_state_l[il].end()) {
        return finish(0);
    }

    auto & st = it_st->second;
    const uint32_t kv_dim = hparams.n_embd_k_gqa((int) il);
    const uint32_t C = st.n_clusters;
    if (kv_dim == 0 || C == 0 || st.cluster_centers.size() != (size_t) C * (size_t) kv_dim) {
        return score_evict_layer(il, seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
    }

    const ggml_tensor * k_cache = k_l[il];
    if (k_cache == nullptr || (k_cache->type != GGML_TYPE_F16 && k_cache->type != GGML_TYPE_F32)) {
        return score_evict_layer(il, seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
    }
    const bool k_host_fast = k_cache->buffer && ggml_backend_buffer_is_host(k_cache->buffer);
    const uint8_t * k_base = k_host_fast ? (const uint8_t *) k_cache->data : nullptr;
    const size_t row_bytes = ggml_row_size(k_cache->type, kv_dim);

    auto & tokens = scratch.tokens;
    tokens.clear();
    tokens.reserve(used_l[il]);
    bool tokens_sorted = true;
    for (uint32_t i = 0; i < used_l[il]; ++i) {
        if (seq_id_l[il][i] != seq_id || pos_l[il][i] < 0) {
            continue;
        }
        const llama_pos pos = pos_l[il][i];
        if (!tokens.empty()) {
            const auto & prev = tokens.back();
            if (prev.pos > pos || (prev.pos == pos && prev.cell > i)) {
                tokens_sorted = false;
            }
        }
        tokens.push_back({ i, pos });
    }

    if (tokens.empty()) {
        return finish(0);
    }

    if (!tokens_sorted) {
        std::sort(tokens.begin(), tokens.end(), [](const token_cell & a, const token_cell & b) {
            if (a.pos < b.pos) return true;
            if (a.pos > b.pos) return false;
            return a.cell < b.cell;
        });
    }

    uint32_t cur_tokens = (uint32_t) tokens.size();
    target_used = std::min<uint32_t>(target_used, cur_tokens);
    const uint32_t protect_query = st.instruction_len > 0 ? (uint32_t) st.instruction_len : window_size;
    uint32_t protected_total = 0;
    for (uint32_t t = 0; t < cur_tokens; ++t) {
        if (dyn_kv_prompt_protected_pos(tokens[t].pos, st.prompt_len, n_sink, protect_query, window_size)) {
            protected_total++;
        }
    }
    if (target_used < protected_total) {
        target_used = protected_total;
    }
    if (target_used >= cur_tokens) {
        return finish(0);
    }

    uint32_t keep_window = std::min<uint32_t>(window_size, target_used);
    keep_window = std::min<uint32_t>(keep_window, cur_tokens);
    uint32_t history_len = cur_tokens - keep_window;
    uint32_t keep_history = target_used > keep_window ? (target_used - keep_window) : 0;
    while (keep_window > 0) {
        uint32_t protected_history = 0;
        for (uint32_t t = 0; t < history_len; ++t) {
            if (dyn_kv_prompt_protected_pos(tokens[t].pos, st.prompt_len, n_sink, protect_query, window_size)) {
                protected_history++;
            }
        }
        if (protected_history <= keep_history) {
            break;
        }
        uint32_t reduce = protected_history - keep_history;
        if (reduce > keep_window) reduce = keep_window;
        if (reduce == 0) break;
        keep_window -= reduce;
        history_len = cur_tokens - keep_window;
        keep_history = target_used > keep_window ? (target_used - keep_window) : 0;
    }
    if (history_len == 0) {
        return finish(0);
    }

    if (keep_history >= history_len) {
        return finish(0);
    }

    float * centers = st.cluster_centers.data();
    auto & token_scores = scratch.token_scores;
    dyn_kv_resize_zero_vector(token_scores, (size_t) history_len);
    auto & cluster_counts = scratch.cluster_counts;
    dyn_kv_resize_zero_vector(cluster_counts, (size_t) C);
    auto & cluster_importance = scratch.cluster_importance;
    dyn_kv_resize_zero_vector(cluster_importance, (size_t) C);
    auto & cluster_sums = scratch.cluster_sums;
    dyn_kv_resize_zero_vector(cluster_sums, (size_t) C * (size_t) kv_dim);
    auto & cluster_tokens = scratch.cluster_tokens;
    cluster_tokens.resize((size_t) C);
    for (auto & cluster : cluster_tokens) {
        cluster.clear();
    }
    auto & tmp_row = scratch.tmp_row;
    dyn_kv_resize_zero_vector(tmp_row, (size_t) kv_dim);

    for (uint32_t t = 0; t < history_len; ++t) {
        const uint32_t cell_id = tokens[t].cell;
        const llama_pos pos = tokens[t].pos;
        const llama_kv_cache_token_data & td = dyn_data_l[il][cell_id];
        token_scores[(size_t) t] = dyn_kv_token_score(td, pos, cur_pos, st.prompt_len, window_size, branch_mode, ctx_len, (uint32_t) il, (uint32_t) hparams.n_layer);

        uint32_t nearest_cluster = 0;
        float min_dist = std::numeric_limits<float>::infinity();
        const uint8_t * row_src = k_host_fast ? (k_base + (size_t) cell_id * row_bytes) : nullptr;
        if (row_src != nullptr && k_cache->type == GGML_TYPE_F16) {
            const ggml_fp16_t * row_f16 = (const ggml_fp16_t *) row_src;
            for (uint32_t c = 0; c < C; ++c) {
                const float * center = centers + (size_t) c * (size_t) kv_dim;
                const float dist = dyn_kv_distance_sq_f16_f32(row_f16, center, kv_dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    nearest_cluster = c;
                }
            }

            cluster_counts[(size_t) nearest_cluster] += 1;
            cluster_importance[(size_t) nearest_cluster] += token_scores[(size_t) t];
            float * sum = cluster_sums.data() + (size_t) nearest_cluster * (size_t) kv_dim;
            dyn_kv_add_f16_to_f32_inplace(sum, row_f16, kv_dim);
        } else if (row_src != nullptr && k_cache->type == GGML_TYPE_F32) {
            const float * row_f32 = (const float *) row_src;
            for (uint32_t c = 0; c < C; ++c) {
                const float * center = centers + (size_t) c * (size_t) kv_dim;
                const float dist = dyn_kv_distance_sq_f32(row_f32, center, kv_dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    nearest_cluster = c;
                }
            }

            cluster_counts[(size_t) nearest_cluster] += 1;
            cluster_importance[(size_t) nearest_cluster] += token_scores[(size_t) t];
            float * sum = cluster_sums.data() + (size_t) nearest_cluster * (size_t) kv_dim;
            dyn_kv_add_inplace_f32(sum, row_f32, kv_dim);
        } else {
            if (!dyn_kv_read_row_f32(k_cache, cell_id, kv_dim, tmp_row.data())) {
                return score_evict_layer(il, seq_id, cur_pos, target_used, n_sink, window_size, branch_mode, ctx_len);
            }

            for (uint32_t c = 0; c < C; ++c) {
                const float * center = centers + (size_t) c * (size_t) kv_dim;
                const float dist = dyn_kv_distance_sq_f32(tmp_row.data(), center, kv_dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    nearest_cluster = c;
                }
            }

            cluster_counts[(size_t) nearest_cluster] += 1;
            cluster_importance[(size_t) nearest_cluster] += token_scores[(size_t) t];
            float * sum = cluster_sums.data() + (size_t) nearest_cluster * (size_t) kv_dim;
            dyn_kv_add_inplace_f32(sum, tmp_row.data(), kv_dim);
        }

        cluster_tokens[(size_t) nearest_cluster].push_back(t);
    }

    for (uint32_t c = 0; c < C; ++c) {
        const int count = cluster_counts[(size_t) c];
        if (count <= 0) {
            continue;
        }
        const float inv = 1.0f / (float) count;
        float * center = centers + (size_t) c * (size_t) kv_dim;
        const float * sum = cluster_sums.data() + (size_t) c * (size_t) kv_dim;
        dyn_kv_scale_copy_f32(center, sum, inv, kv_dim);
    }

    if (keep_window > 0) {
        auto & center_counts = scratch.center_counts;
        center_counts = cluster_counts;
        for (uint32_t t = history_len; t < cur_tokens; ++t) {
            const uint32_t cell_id = tokens[t].cell;
            const uint8_t * row_src = k_host_fast ? (k_base + (size_t) cell_id * row_bytes) : nullptr;

            uint32_t nearest_cluster = 0;
            float min_dist = std::numeric_limits<float>::infinity();
            if (row_src != nullptr && k_cache->type == GGML_TYPE_F16) {
                const ggml_fp16_t * row_f16 = (const ggml_fp16_t *) row_src;
                for (uint32_t c = 0; c < C; ++c) {
                    const float * center = centers + (size_t) c * (size_t) kv_dim;
                    const float dist = dyn_kv_distance_sq_f16_f32(row_f16, center, kv_dim);
                    if (dist < min_dist) {
                        min_dist = dist;
                        nearest_cluster = c;
                    }
                }

                float * center = centers + (size_t) nearest_cluster * (size_t) kv_dim;
                const int count = center_counts[(size_t) nearest_cluster];
                if (count <= 0) {
                    dyn_kv_fp16_to_fp32_row_fast(row_f16, center, kv_dim);
                    center_counts[(size_t) nearest_cluster] = 1;
                } else {
                    const float inv = 1.0f / (float) (count + 1);
                    dyn_kv_running_mean_update_f16_f32(center, row_f16, (float) count, inv, kv_dim);
                    center_counts[(size_t) nearest_cluster] = count + 1;
                }
            } else if (row_src != nullptr && k_cache->type == GGML_TYPE_F32) {
                const float * row_f32 = (const float *) row_src;
                for (uint32_t c = 0; c < C; ++c) {
                    const float * center = centers + (size_t) c * (size_t) kv_dim;
                    const float dist = dyn_kv_distance_sq_f32(row_f32, center, kv_dim);
                    if (dist < min_dist) {
                        min_dist = dist;
                        nearest_cluster = c;
                    }
                }

                float * center = centers + (size_t) nearest_cluster * (size_t) kv_dim;
                const int count = center_counts[(size_t) nearest_cluster];
                if (count <= 0) {
                    dyn_kv_memcpy_bytes(center, row_f32, (size_t) kv_dim * sizeof(float));
                    center_counts[(size_t) nearest_cluster] = 1;
                } else {
                    const float inv = 1.0f / (float) (count + 1);
                    dyn_kv_running_mean_update_f32(center, row_f32, (float) count, inv, kv_dim);
                    center_counts[(size_t) nearest_cluster] = count + 1;
                }
            } else {
                if (!dyn_kv_read_row_f32(k_cache, cell_id, kv_dim, tmp_row.data())) {
                    break;
                }

                for (uint32_t c = 0; c < C; ++c) {
                    const float * center = centers + (size_t) c * (size_t) kv_dim;
                    const float dist = dyn_kv_distance_sq_f32(tmp_row.data(), center, kv_dim);
                    if (dist < min_dist) {
                        min_dist = dist;
                        nearest_cluster = c;
                    }
                }

                float * center = centers + (size_t) nearest_cluster * (size_t) kv_dim;
                const int count = center_counts[(size_t) nearest_cluster];
                if (count <= 0) {
                    dyn_kv_memcpy_bytes(center, tmp_row.data(), (size_t) kv_dim * sizeof(float));
                    center_counts[(size_t) nearest_cluster] = 1;
                } else {
                    const float inv = 1.0f / (float) (count + 1);
                    dyn_kv_running_mean_update_f32(center, tmp_row.data(), (float) count, inv, kv_dim);
                    center_counts[(size_t) nearest_cluster] = count + 1;
                }
            }
        }
    }

    auto & selected_mask = scratch.selected_mask;
    dyn_kv_resize_zero_vector(selected_mask, (size_t) history_len);
    uint32_t keep_count = 0;
    for (uint32_t i = 0; i < history_len && keep_count < keep_history; ++i) {
        if (dyn_kv_prompt_protected_pos(tokens[i].pos, st.prompt_len, n_sink, protect_query, window_size)) {
            selected_mask[(size_t) i] = 1;
            keep_count += 1;
        }
    }

    auto & cluster_quota = scratch.cluster_quota;
    dyn_kv_resize_zero_vector(cluster_quota, (size_t) C);
    if (keep_count < keep_history) {
        const uint32_t remaining_slots = keep_history - keep_count;
        float total_imp = 0.0f;
        int non_empty = 0;
        for (uint32_t c = 0; c < C; ++c) {
            if (cluster_counts[(size_t) c] > 0) non_empty += 1;
            total_imp += cluster_importance[(size_t) c];
        }

        if (total_imp <= 1e-9f) {
            total_imp = 0.0f;
            for (uint32_t c = 0; c < C; ++c) {
                cluster_importance[(size_t) c] = (float) cluster_counts[(size_t) c];
                total_imp += cluster_importance[(size_t) c];
            }
        }
        if (total_imp <= 1e-9f) {
            total_imp = (float) C;
            for (uint32_t c = 0; c < C; ++c) cluster_importance[(size_t) c] = 1.0f;
        }

        int quota_sum = 0;
        for (uint32_t c = 0; c < C; ++c) {
            if (cluster_counts[(size_t) c] <= 0) continue;
            int quota = (int) floorf((cluster_importance[(size_t) c] / total_imp) * (float) remaining_slots + 0.5f);
            if (quota < 1 && remaining_slots >= (uint32_t) non_empty) quota = 1;
            if (quota > cluster_counts[(size_t) c]) quota = cluster_counts[(size_t) c];
            cluster_quota[(size_t) c] = quota;
            quota_sum += quota;
        }

        int diff = (int) remaining_slots - quota_sum;
        if (diff > 0) {
            for (int iter = 0; iter < diff; ++iter) {
                int best = -1;
                float best_imp = -1.0f;
                for (uint32_t c = 0; c < C; ++c) {
                    if (cluster_quota[(size_t) c] >= cluster_counts[(size_t) c]) continue;
                    if (cluster_importance[(size_t) c] > best_imp) {
                        best_imp = cluster_importance[(size_t) c];
                        best = (int) c;
                    }
                }
                if (best < 0) break;
                cluster_quota[(size_t) best] += 1;
            }
        } else if (diff < 0) {
            diff = -diff;
            for (int iter = 0; iter < diff; ++iter) {
                int worst = -1;
                float worst_imp = std::numeric_limits<float>::infinity();
                for (uint32_t c = 0; c < C; ++c) {
                    if (cluster_quota[(size_t) c] <= 0) continue;
                    if (cluster_importance[(size_t) c] < worst_imp) {
                        worst_imp = cluster_importance[(size_t) c];
                        worst = (int) c;
                    }
                }
                if (worst < 0) break;
                cluster_quota[(size_t) worst] -= 1;
            }
        }

        for (uint32_t c = 0; c < C && keep_count < keep_history; ++c) {
            int quota = cluster_quota[(size_t) c];
            if (quota <= 0) continue;

            auto & pairs = scratch.score_pairs;
            pairs.clear();
            pairs.reserve(cluster_tokens[(size_t) c].size());
            for (uint32_t idx : cluster_tokens[(size_t) c]) {
                if (!selected_mask[(size_t) idx]) {
                    pairs.push_back({ idx, token_scores[(size_t) idx] });
                }
            }

            if (!pairs.empty()) {
                auto pair_desc = [](const score_index_pair & a, const score_index_pair & b) {
                    if (a.score > b.score) return true;
                    if (a.score < b.score) return false;
                    return a.idx < b.idx;
                };

                const uint32_t pick = std::min<uint32_t>((uint32_t) quota, (uint32_t) pairs.size());
                if (pick < pairs.size()) {
                    std::nth_element(pairs.begin(), pairs.begin() + pick, pairs.end(), pair_desc);
                }

                for (uint32_t i = 0; i < pick && keep_count < keep_history; ++i) {
                    const auto & pr = pairs[(size_t) i];
                    selected_mask[(size_t) pr.idx] = 1;
                    keep_count += 1;
                    quota -= 1;
                }
            }
        }

        if (keep_count < keep_history) {
            auto & pairs = scratch.score_pairs;
            pairs.clear();
            pairs.reserve(history_len);
            for (uint32_t i = 0; i < history_len; ++i) {
                if (!selected_mask[(size_t) i]) {
                    pairs.push_back({ i, token_scores[(size_t) i] });
                }
            }

            if (!pairs.empty()) {
                auto pair_desc = [](const score_index_pair & a, const score_index_pair & b) {
                    if (a.score > b.score) return true;
                    if (a.score < b.score) return false;
                    return a.idx < b.idx;
                };

                const uint32_t pick = keep_history - keep_count;
                if (pick < pairs.size()) {
                    std::nth_element(pairs.begin(), pairs.begin() + pick, pairs.end(), pair_desc);
                }

                const uint32_t limit = std::min<uint32_t>(pick, (uint32_t) pairs.size());
                for (uint32_t i = 0; i < limit; ++i) {
                    const auto & pr = pairs[(size_t) i];
                    selected_mask[(size_t) pr.idx] = 1;
                    keep_count += 1;
                }
            }
        }
    }

    auto & keep_cell = scratch.keep_cell;
    dyn_kv_resize_zero_vector(keep_cell, (size_t) used_l[il]);
    for (uint32_t i = 0; i < history_len; ++i) {
        if (selected_mask[(size_t) i]) keep_cell[(size_t) tokens[i].cell] = 1;
    }
    for (uint32_t i = history_len; i < cur_tokens; ++i) {
        keep_cell[(size_t) tokens[i].cell] = 1;
    }

    auto & keep_indices = scratch.keep_indices;
    keep_indices.clear();
    keep_indices.reserve(used_l[il]);
    uint32_t seq_before = 0;
    uint32_t seq_after = 0;
    for (uint32_t read = 0; read < used_l[il]; ++read) {
        if (seq_id_l[il][read] != seq_id || pos_l[il][read] < 0) {
            keep_indices.push_back(read);
            continue;
        }
        seq_before += 1;
        if (keep_cell[(size_t) read]) {
            keep_indices.push_back(read);
            seq_after += 1;
        }
    }

    compact_layer_keep_indices(il, keep_indices);
    used_l[il] = (uint32_t) keep_indices.size();
    head_l[il] = used_l[il];
    n_kv_l[il] = used_l[il];
    st.live_tokens = seq_after;
    return finish(seq_before - seq_after);
}

llama_pos llama_kv_cache_unified::seq_pos_max(llama_seq_id seq_id) {
    llama_pos result = 0;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

void llama_kv_cache_unified::defrag() {
    if (!recurrent) {
        do_defrag = true;
    }
}

bool llama_kv_cache_unified::get_can_shift() const {
    return can_shift;
}

llama_kv_cache_slot_info llama_kv_cache_unified::find_slot(
       const llama_ubatch & ubatch) {
    const uint32_t n_tokens = ubatch.n_tokens;
    const uint32_t n_seqs   = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    if (recurrent) {
        // For recurrent state architectures (like Mamba or RWKV),
        // each cache cell can store the state for a whole sequence.
        // A slot should be always be contiguous.

        // can only process batches with an equal number of new tokens in each sequence
        GGML_ASSERT(ubatch.equal_seqs);

        int32_t min = size - 1;
        int32_t max = 0;

        // everything should fit if all seq_ids are smaller than the max
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t n_seq_id = ubatch.n_seq_id[s];
            for (uint32_t j = 0; j < n_seq_id; ++j) {
                const llama_seq_id seq_id = ubatch.seq_id[s][j];

                if (seq_id < 0 || (uint32_t) seq_id >= size) {
                    // too big seq_id
                    // TODO: would it be possible to resize the cache instead?
                    LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%d Try using a bigger --parallel value\n", __func__, seq_id, size);
                    return llama_kv_cache_slot_info_failed;
                }
                if (j > 0) {
                    llama_kv_cell & seq = cells[seq_id];
                    if (seq.tail >= 0) {
                        llama_kv_cell & cell = cells[seq.tail];
                        // clear cells from seq_ids that become shared
                        // (should not normally happen, but let's handle it anyway)
                        cell.seq_id.erase(seq_id);
                        seq.tail = -1;
                        if (cell.seq_id.empty()) {
                            cell.pos = -1;
                            cell.src = -1;
                            used -= 1;
                        }
                    }
                }
            }
        }

#ifndef NDEBUG
        {
            std::vector<int32_t> tails_verif;
            tails_verif.assign(size, -1);
            for (uint32_t i = 0; i < size; ++i) {
                llama_kv_cell & cell = cells[i];
                for (llama_seq_id seq_id : cell.seq_id) {
                    if (tails_verif[seq_id] != -1) {
                        LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                    }
                    tails_verif[seq_id] = i;
                }
            }
            for (uint32_t i = 0; i < size; ++i) {
                if (tails_verif[i] != cells[i].tail) {
                    LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
                }
            }
        }
#endif

        // find next empty cell
        uint32_t next_empty_cell = head;

        for (uint32_t i = 0; i < size; ++i) {
            if (next_empty_cell >= size) { next_empty_cell -= size; }
            llama_kv_cell & cell = cells[next_empty_cell];
            if (cell.is_empty()) { break; }
            next_empty_cell += 1;
        }

        // find usable cell range
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[s][0];
            llama_kv_cell & seq_meta = cells[seq_id];
            bool has_cell = false;
            if (seq_meta.tail >= 0) {
                llama_kv_cell & cell = cells[seq_meta.tail];
                GGML_ASSERT(cell.has_seq_id(seq_id));
                // does this seq_id "own" the cell?
                if (cell.seq_id.size() == 1) { has_cell = true; }
            }
            if (!has_cell) {
                llama_kv_cell & empty_cell = cells[next_empty_cell];
                GGML_ASSERT(empty_cell.is_empty());
                // copy old tail into the empty cell
                if (seq_meta.tail >= 0) {
                    llama_kv_cell & orig_cell = cells[seq_meta.tail];
                    empty_cell.pos = orig_cell.pos;
                    empty_cell.src = orig_cell.src;
                    orig_cell.seq_id.erase(seq_id);
                    empty_cell.seq_id.insert(seq_id); // will be overwritten
                }
                seq_meta.tail = next_empty_cell;
                // find next empty cell
                if (s + 1 < n_seqs) {
                    next_empty_cell += 1;
                    for (uint32_t i = 0; i < size; ++i) {
                        if (next_empty_cell >= size) { next_empty_cell -= size; }
                        llama_kv_cell & cell = cells[next_empty_cell];
                        if (cell.is_empty()) { break; }
                        next_empty_cell += 1;
                    }
                }
            }
            if (min > seq_meta.tail) { min = seq_meta.tail; }
            if (max < seq_meta.tail) { max = seq_meta.tail; }
        }

        // gather and re-order
        for (uint32_t s = 0; s < n_seqs; ++s) {
            int32_t dst_id = s + min;
            int32_t src_id = cells[ubatch.seq_id[s][0]].tail;
            if (dst_id != src_id) {
                llama_kv_cell & dst_cell = cells[dst_id];
                llama_kv_cell & src_cell = cells[src_id];

                std::swap(dst_cell.pos, src_cell.pos);
                std::swap(dst_cell.src, src_cell.src);
                std::swap(dst_cell.seq_id, src_cell.seq_id);

                // swap tails (assuming they NEVER overlap)
                for (const llama_seq_id seq_id : src_cell.seq_id) {
                    cells[seq_id].tail = src_id;
                }
                for (const llama_seq_id seq_id : dst_cell.seq_id) {
                    cells[seq_id].tail = dst_id;
                }
            }
        }

        // update the pos of the used seqs
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const llama_pos last_pos = ubatch.pos[n_seq_tokens * s + n_seq_tokens - 1];
            int32_t cell_id = s + min;
            llama_kv_cell & cell = cells[cell_id];

            if (cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
                // What should happen when the pos backtracks or skips a value?
                // Clearing the state mid-batch would require special-casing which isn't done.
                LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                    __func__, last_pos, cell.pos, ubatch.seq_id[s][0], n_seq_tokens);
            }
            cell.pos = last_pos;
            cell.seq_id.clear();
            for (int32_t j = 0; j < ubatch.n_seq_id[s]; ++j) {
                const llama_seq_id seq_id = ubatch.seq_id[s][j];
                cell.seq_id.insert(seq_id);
                cells[seq_id].tail = cell_id;
            }
        }

        // allow getting the range of used cells, from head to head + n
        head = min;
        n    = max - min + 1;
        used = std::count_if(cells.begin(), cells.end(),
            [](const llama_kv_cell& cell){ return !cell.is_empty(); });

        // sanity check
        return llama_kv_cache_slot_info(n >= n_seqs);
    }

    // otherwise, one cell per token.

    if (n_tokens > size) {
        LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %d\n", __func__, n_tokens, size);
        return llama_kv_cache_slot_info_failed;
    }

    uint32_t n_tested = 0;

    while (true) {
        if (head + n_tokens > size) {
            n_tested += size - head;
            head = 0;
            continue;
        }

        bool found = true;
        for (uint32_t i = 0; i < n_tokens; i++) {
            if (cells[head + i].pos >= 0) {
                found = false;
                head     += i + 1;
                n_tested += i + 1;
                break;
            }
        }

        if (found) {
            break;
        }

        if (n_tested >= size) {
            //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
            return llama_kv_cache_slot_info_failed;
        }
    }

    for (uint32_t s = 0; s < n_seqs; s++) {
        for (uint32_t i = 0; i < n_seq_tokens; ++i) {
            uint32_t k = s*n_seq_tokens + i;
            cells[head + k].pos = ubatch.pos[k];
            if (head + k < dyn_kv_data.size()) {
                dyn_kv_data[head + k] = llama_kv_cache_token_data();
            }

            for (int32_t j = 0; j < ubatch.n_seq_id[s]; j++) {
                cells[head + k].seq_id.insert(ubatch.seq_id[s][j]);
            }
        }
    }

    used += n_tokens;

    return llama_kv_cache_slot_info(head, head + n_tokens);
}

uint32_t llama_kv_cache_unified::get_padding(const llama_cparams & cparams) const {
    // the FA kernels require padding to avoid extra runtime boundary checks
    return cparams.flash_attn ? 256u : 32u;
}

uint32_t llama_kv_cache_unified::cell_max() const {
    for (uint32_t i = size; i > 0; --i) {
        const llama_kv_cell & cell = cells[i - 1];

        if (cell.pos >= 0 && !cell.is_empty()) {
            return i;
        }
    }

    return 0;
}

size_t llama_kv_cache_unified::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & k : k_l) {
        size_k_bytes += ggml_nbytes(k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache_unified::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & v : v_l) {
        size_v_bytes += ggml_nbytes(v);
    }

    return size_v_bytes;
}

bool llama_kv_cache_unified::defrag_prepare(int32_t n_max_nodes) {
    const uint32_t n_layer = hparams.n_layer;

    const uint32_t n_kv   = cell_max();
    const uint32_t n_used = used;

    assert(n_used <= n_kv);

    //const int64_t t_start = ggml_time_us();

    // number of cells moved
    uint32_t n_moves = 0;

    // each move requires 6*n_layer tensors (see graph_build_kv_self_defrag)
    //   - source view, destination view, copy operation
    //   - x2 for keys and values
    //const uint32_t max_moves = max_nodes()/(6*n_layer);
    // TODO: tmp fix https://github.com/ggerganov/llama.cpp/issues/6685#issuecomment-2057579516
    const uint32_t max_moves = (n_max_nodes - 2*n_layer)/(6*n_layer);

    // determine which KV cells to move where
    //
    //  cell i moves to ids[i]
    //
    //  if ids[i] == i || ids[i] == n_kv, then cell i is not moved
    //
    auto & ids = defrag_info.ids;

    ids.clear();
    ids.resize(n_kv, n_kv);

    for (uint32_t i0 = 0; i0 < n_used; ++i0) {
        const auto & cell0 = cells[i0];

        if (!cell0.is_empty()) {
            ids[i0] = i0;

            continue;
        }

        // found a hole - fill it with data from the end of the cache

        uint32_t nh = 1;

        // determine the size of the hole
        while (i0 + nh < n_used && cells[i0 + nh].is_empty()) {
            nh++;
        }

        uint32_t nf = 0;
        uint32_t is = n_kv - 1;

        // starting from the end, find nh non-empty cells
        for (; is > i0; --is) {
            const auto & cell1 = cells[is];

            if (cell1.is_empty() || ids[is] != n_kv) {
                continue;
            }

            // non-empty cell which is not yet moved
            nf++;

            if (nf == nh) {
                break;
            }
        }

        // this can only happen if `n_used` is not accurate, which would be a bug
        GGML_ASSERT(nf == nh && "KV defrag bug: nf != nh");

        nf = 0;

        uint32_t i1 = is;

        // are we moving a continuous block of memory?
        bool cont = false;

        // should we stop searching for the next move?
        bool stop = false;

        // go back and move the nf cells to the hole
        for (; i1 < n_kv; ++i1) {
            auto & cell1 = cells[i1];

            if (cell1.is_empty() || ids[i1] != n_kv) {
                if (n_moves == max_moves) {
                    stop = true;
                    break;
                }

                cont = false;
                continue;
            }

            // this cell goes to (i0 + nf)
            ids[i1] = i0 + nf;

            // move the cell meta data
            cells[i0 + nf] = cell1;
            if (i0 + nf < dyn_kv_data.size() && i1 < dyn_kv_data.size()) {
                dyn_kv_data[i0 + nf] = dyn_kv_data[i1];
            }

            // clear the old cell and move the head there
            cell1 = llama_kv_cell();
            if (i1 < dyn_kv_data.size()) {
                dyn_kv_data[i1] = llama_kv_cache_token_data();
            }
            head = n_used;

            if (!cont) {
                n_moves++;
                cont = true;
            }

            nf++;

            if (nf == nh) {
                break;
            }
        }

        if (stop || n_moves == max_moves) {
            break;
        }

        //LLAMA_LOG_INFO("(tmp log) KV defrag: move [%u, %u) to [%u, %u)\n", is, i1 + 1, i0, i0 + nh);

        i0 += nh - 1;
    }

    if (n_moves == 0) {
        return false;
    }

    LLAMA_LOG_DEBUG("(tmp log) KV defrag cell moves: %u\n", n_moves);

    LLAMA_LOG_DEBUG("expected gf nodes: %u\n", 6*n_moves*n_layer);

    return true;
}

void llama_kv_cache_unified::state_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, cell_ranges);
}

void llama_kv_cache_unified::state_read(llama_io_read_i & io, llama_seq_id seq_id) {
    uint32_t cell_count;
    io.read_to(&cell_count, sizeof(cell_count));

    bool res = true;
    res = res && state_read_meta(io, cell_count, seq_id);
    res = res && state_read_data(io, cell_count);

    if (!res) {
        if (seq_id == -1) {
            clear();
        } else {
            seq_rm(seq_id, -1, -1);
        }
        throw std::runtime_error("failed to restore kv cache");
    }
}

void llama_kv_cache_unified::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }
        }
    }
}

void llama_kv_cache_unified::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const {
    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = hparams.n_layer;

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));

    std::vector<uint8_t> tmp_buf;

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il) + hparams.n_embd_k_s();

        // Write key type
        const int32_t k_type_i = (int32_t)k_l[il]->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k_l[il]->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length each into tmp_buf and write out
        for (const auto & range : cell_ranges) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k_l[il], range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il) + hparams.n_embd_v_s();

            // Write value type
            const int32_t v_type_i = (int32_t)v_l[il]->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v_l[il]->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length each into tmp_buf and write out
            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v_l[il], range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il) + hparams.n_embd_v_s();

            // Write value type
            const int32_t v_type_i = (int32_t)v_l[il]->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v_l[il]->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length each into tmp_buf and write out
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v_l[il], src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache_unified::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence

        seq_rm(dest_seq_id, -1, -1);

        llama_sbatch sbatch;
        llama_ubatch batch = sbatch.reserve_ubatch(cell_count, /* has_embd */ false);

        batch.n_tokens = cell_count;
        batch.n_seq_tokens = cell_count;
        batch.n_seqs = 1;

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read_to(&pos,      sizeof(pos));
            io.read_to(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            batch.pos[i] = pos;
        }
        batch.n_seq_id[0] = 1;
        batch.seq_id[0] = &dest_seq_id;
        if (!find_slot(batch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == batch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == batch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear();

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_kv_cell & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read_to(&pos,      sizeof(pos));
            io.read_to(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read_to(&seq_id, sizeof(seq_id));

                // TODO: llama_kv_cache_unified should have a notion of max sequences
                //if (seq_id < 0 || (uint32_t) seq_id >= llama_n_seq_max(ctx)) {
                if (seq_id < 0) {
                    //LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, llama_n_seq_max(ctx));
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, inf)\n", __func__, seq_id);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                if (recurrent) {
                    int32_t & tail = cells[seq_id].tail;
                    if (tail != -1) {
                        LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                        return false;
                    }
                    tail = i;
                }
            }
        }

        head = 0;
        used = cell_count;
    }

    if (recurrent) {
        for (uint32_t i = 0; i < cell_count; ++i) {
            uint32_t cell_id = head + i;
            // make sure the recurrent states will keep their restored state
            cells[cell_id].src = cell_id;
        }
    }

    return true;
}

bool llama_kv_cache_unified::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t v_trans;
    uint32_t n_layer;
    io.read_to(&v_trans, sizeof(v_trans));
    io.read_to(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer);
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il) + hparams.n_embd_k_s();

        // Read type of key
        int32_t k_type_i_ref;
        io.read_to(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k_l[il]->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read_to(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k_l[il]->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            ggml_backend_tensor_set(k_l[il], io.read(cell_count * k_size_row), head * k_size_row, cell_count * k_size_row);
        }
    }

    if (!v_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il) + hparams.n_embd_v_s();

            // Read type of value
            int32_t v_type_i_ref;
            io.read_to(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t)v_l[il]->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read_to(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v_l[il]->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                // Read and set the values for the whole cell range
                ggml_backend_tensor_set(v_l[il], io.read(cell_count * v_size_row), head * v_size_row, cell_count * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il) + hparams.n_embd_v_s();

            // Read type of value
            int32_t v_type_i_ref;
            io.read_to(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t)v_l[il]->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read_to(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v_l[il]->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read_to(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    const size_t dst_offset = (head + j * size) * v_size_el;
                    ggml_backend_tensor_set(v_l[il], io.read(cell_count * v_size_el), dst_offset, cell_count * v_size_el);
                }
            }
        }
    }

    return true;
}

//
// interface implementation
//

int32_t llama_kv_cache_n_tokens(const llama_kv_cache * kv) {
    if (!kv) {
        return 0;
    }

    return kv->get_n_tokens();
}

int32_t llama_kv_cache_used_cells(const llama_kv_cache * kv) {
    if (!kv) {
        return 0;
    }

    return kv->get_used_cells();
}

void llama_kv_cache_clear(llama_kv_cache * kv) {
    if (!kv) {
        return;
    }

    kv->clear();
}

bool llama_kv_cache_seq_rm(
        llama_kv_cache * kv,
          llama_seq_id   seq_id,
             llama_pos   p0,
             llama_pos   p1) {
    if (!kv) {
        return true;
    }

    return kv->seq_rm(seq_id, p0, p1);
}

void llama_kv_cache_seq_cp(
        llama_kv_cache * kv,
          llama_seq_id   seq_id_src,
          llama_seq_id   seq_id_dst,
             llama_pos   p0,
             llama_pos   p1) {
    if (!kv) {
        return;
    }

    kv->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_kv_cache_seq_keep(llama_kv_cache * kv, llama_seq_id seq_id) {
    if (!kv) {
        return;
    }

    kv->seq_keep(seq_id);
}

void llama_kv_cache_seq_add(
        llama_kv_cache * kv,
          llama_seq_id   seq_id,
             llama_pos   p0,
             llama_pos   p1,
             llama_pos   delta) {
    if (!kv) {
        return;
    }

    kv->seq_add(seq_id, p0, p1, delta);
}

void llama_kv_cache_seq_div(
        llama_kv_cache * kv,
          llama_seq_id   seq_id,
             llama_pos   p0,
             llama_pos   p1,
                   int   d) {
    if (!kv) {
        return;
    }

    kv->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_kv_cache_seq_pos_max(llama_kv_cache * kv, llama_seq_id seq_id) {
    if (!kv) {
        return 0;
    }

    return kv->seq_pos_max(seq_id);
}

void llama_kv_cache_defrag(llama_kv_cache * kv) {
    if (!kv) {
        return;
    }

    kv->defrag();
}

bool llama_kv_cache_can_shift(const llama_kv_cache * kv) {
    if (!kv) {
        return false;
    }

    return kv->get_can_shift();
}

//
// kv cache view
//

llama_kv_cache_view llama_kv_cache_view_init(const llama_kv_cache & kv, int32_t n_seq_max) {
    llama_kv_cache_view result = {
        /*.n_cells            = */ 0,
        /*.n_seq_max          = */ n_seq_max,
        /*.token_count        = */ 0,
        /*.used_cells         = */ llama_kv_cache_used_cells(&kv),
        /*.max_contiguous     = */ 0,
        /*.max_contiguous_idx = */ -1,
        /*.cells              = */ nullptr,
        /*.cells_sequences    = */ nullptr,
    };

    return result;
}

void llama_kv_cache_view_free(llama_kv_cache_view * view) {
    if (view->cells != nullptr) {
        free(view->cells);
        view->cells = nullptr;
    }
    if (view->cells_sequences != nullptr) {
        free(view->cells_sequences);
        view->cells_sequences = nullptr;
    }
}

void llama_kv_cache_view_update(llama_kv_cache_view * view, const llama_kv_cache * kv) {
    // TODO: rework this in the future, for now quick hack
    const llama_kv_cache_unified * kvu = dynamic_cast<const llama_kv_cache_unified *>(kv);
    if (kvu == nullptr) {
        LLAMA_LOG_ERROR("%s: the kv_cache_view currently works only with llama_kv_cache_unified\n", __func__);
        return;
    }

    if (uint32_t(view->n_cells) < kvu->size || view->cells == nullptr) {
        view->n_cells = int32_t(kvu->size);
        void * p = realloc(view->cells, sizeof(llama_kv_cache_view_cell) * view->n_cells);
        GGML_ASSERT(p != nullptr && "Failed to alloc kv_cache_view cells");
        view->cells = (llama_kv_cache_view_cell *)p;
        p = realloc(view->cells_sequences, sizeof(llama_seq_id) * view->n_seq_max * view->n_cells);
        GGML_ASSERT(p != nullptr && "Failed to alloc kv_cache_view cells sequences");
        view->cells_sequences = (llama_seq_id *)p;
    }

    const std::vector<llama_kv_cell> & kv_cells = kvu->cells;
    llama_kv_cache_view_cell * c_curr = view->cells;
    llama_seq_id * cs_curr = view->cells_sequences;
    int32_t used_cells = 0;
    int32_t token_count = 0;
    int32_t curr_contig_idx = -1;
    uint32_t max_contig = 0;
    int32_t max_contig_idx = -1;

    for (int32_t i = 0; i < int32_t(kvu->size); i++, c_curr++, cs_curr += view->n_seq_max) {
        const size_t curr_size = kv_cells[i].seq_id.size();
        token_count += curr_size;
        c_curr->pos = kv_cells[i].pos + kv_cells[i].delta;

        if (curr_size > 0) {
            if (curr_contig_idx >= 0 && uint32_t(i - curr_contig_idx) > max_contig) {
                max_contig = i - curr_contig_idx;
                max_contig_idx = curr_contig_idx;
            }
            curr_contig_idx = -1;
        } else if (curr_contig_idx < 0) {
            curr_contig_idx = i;
        }

        int seq_idx = 0;
        for (const llama_seq_id it : kv_cells[i].seq_id) {
            if (seq_idx >= view->n_seq_max) {
                break;
            }
            cs_curr[seq_idx] = it;
            seq_idx++;
        }
        if (seq_idx != 0) {
            used_cells++;
        }
        for (; seq_idx < view->n_seq_max; seq_idx++) {
            cs_curr[seq_idx] = -1;
        }
    }
    if (curr_contig_idx >= 0 && kv_cells.size() - curr_contig_idx > max_contig) {
        max_contig_idx = curr_contig_idx;
        max_contig = kv_cells.size() - curr_contig_idx;
    }
    view->max_contiguous = max_contig;
    view->max_contiguous_idx = max_contig_idx;
    view->token_count = token_count;
    view->used_cells = used_cells;
    if (uint32_t(used_cells) != kvu->used) {
        LLAMA_LOG_ERROR("%s: used cells mismatch. kv_cache says %d but we calculated %d\n",
            __func__, kvu->used, used_cells);
    }
}







