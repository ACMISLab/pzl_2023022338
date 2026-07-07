#pragma once

#include "llama.h"
#include "llama-io.h"
#include "llama-memory.h"

#include "ggml-cpp.h"

#include <functional>
#include <set>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_ubatch;

bool llama_kv_cache_rvv_enabled();

struct llama_kv_cache : public llama_memory_i {
    using llama_memory_i::llama_memory_i;

    virtual int32_t  get_n_tokens()   const = 0;
    virtual uint32_t get_used_cells() const = 0; // TODO: remove, this is too-specific to the unified cache

    virtual bool get_can_shift() const = 0;
    virtual bool is_recurrent()  const = 0;

    virtual ggml_tensor * get_rope_factors(uint32_t n_ctx_per_seq, int il) const = 0;
    virtual ggml_tensor * get_k_tensor(int il) const = 0;
    virtual ggml_tensor * get_v_tensor(int il) const = 0;

    virtual uint32_t get_size() const = 0;
    virtual uint32_t get_head(int il) const = 0;
    virtual uint32_t get_n_kv(int il) const = 0;
    virtual uint32_t get_max_n_kv() const = 0;

    virtual llama_pos cell_pos(int il, uint32_t idx) const = 0;
    virtual bool cell_has_seq_id(int il, uint32_t idx, llama_seq_id seq_id) const = 0;

    bool get_can_edit() const override { return get_can_shift(); }
};

struct llama_kv_cell {
    llama_pos pos   = -1;
    llama_pos delta = 0;
    int32_t   src   = -1; // used by recurrent state models to copy states
    int32_t   tail  = -1;

    std::set<llama_seq_id> seq_id;

    bool has_seq_id(const llama_seq_id & id) const {
        return seq_id.find(id) != seq_id.end();
    }

    bool is_empty() const {
        return seq_id.empty();
    }

    bool is_same_seq(const llama_kv_cell & other) const {
        return seq_id == other.seq_id;
    }
};

// Per-cell attention statistics used by dynamic KV eviction/selection.
// The intent is to keep this lightweight and always-allocated so it can be updated cheaply.
struct llama_kv_cache_token_data {
    float accumulated_weight = 0.0f;
    float access_frequency   = 0.0f;
    float attention_trend    = 0.0f;
    float prev_attention     = 0.0f;
};

// a structure holds information about the slot found in llama_kv_cache_find_slot
struct llama_kv_cache_slot_info {
    std::pair<uint32_t, uint32_t> boundaries; // slot boundaries [begin, end)
    bool found = false;                       // the slot was found

    explicit llama_kv_cache_slot_info(bool found_) : found{found_} {}
    llama_kv_cache_slot_info(uint32_t begin, uint32_t end) : boundaries{begin, end}, found{true} {}

    operator bool() const { return found; }
};

// ring-buffer of cached KV data
// TODO: pimpl
// TODO: add notion of max sequences
class llama_kv_cache_unified : public llama_kv_cache {
public:
    // can be used to query data from the model if needed
    struct callbacks {
        std::function<ggml_tensor * (uint32_t n_ctx_per_seq, int il)> get_rope_factors;
    };

    llama_kv_cache_unified(
            const llama_hparams & hparams,
            callbacks             cbs);

    virtual ~llama_kv_cache_unified() = default;

    // TODO: become constructor
    bool init(
            const llama_model & model,   // TODO: do not reference the model
          const llama_cparams & cparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                     uint32_t   kv_size,
                         bool   offload);

    int32_t  get_n_tokens()   const override;
    uint32_t get_used_cells() const override;

    size_t total_size() const;

    // TODO: better data structures to reduce the cost of this operation
    llama_pos pos_max() const;

    void clear() override;
    void defrag() override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos delta) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_max(llama_seq_id seq_id) override;

    bool get_can_shift() const override;
    bool is_recurrent()  const override { return recurrent; }

    ggml_tensor * get_rope_factors(uint32_t n_ctx_per_seq, int il) const override {
        return cbs.get_rope_factors ? cbs.get_rope_factors(n_ctx_per_seq, il) : nullptr;
    }

    ggml_tensor * get_k_tensor(int il) const override { return k_l.at((size_t) il); }
    ggml_tensor * get_v_tensor(int il) const override { return v_l.at((size_t) il); }

    uint32_t get_size() const override { return size; }
    uint32_t get_head(int) const override { return head; }
    uint32_t get_n_kv(int) const override { return n; }
    uint32_t get_max_n_kv() const override { return n; }

    llama_pos cell_pos(int, uint32_t idx) const override {
        return idx < cells.size() ? cells[idx].pos : -1;
    }

    bool cell_has_seq_id(int, uint32_t idx, llama_seq_id seq_id) const override {
        return idx < cells.size() && cells[idx].has_seq_id(seq_id);
    }

    // Dynamic KV eviction/selection helpers.
    // These are no-ops unless the caller uses them explicitly.
    void     dyn_kv_reset();
    void     dyn_kv_update(const float * attn, uint32_t n_attn, float decay_lambda);
    void     dyn_kv_update_seq(llama_seq_id seq_id, const float * attn, uint32_t n_attn, float decay_lambda);
    uint32_t dyn_kv_evict(
            llama_seq_id seq_id,
            llama_pos    cur_pos,
            uint32_t     target_used, // desired remaining KV cells for this seq_id
            uint32_t     n_sink,
            uint32_t     n_recent,
            int          branch_mode,
            uint32_t     ctx_len);

    // runq.c(generate) aligned behavior (best-effort within unified KV cache constraints):
    // - After prompt prefill: cluster prompt tokens (excluding sink + query tail) and perform one-time prompt compression.
    // - During decode: hybrid eviction with sliding window + cluster quotas.
    void     dyn_kv_cluster_reset(llama_seq_id seq_id);
    void     dyn_kv_cluster_reset_all();

    uint32_t dyn_kv_prompt_compress_runq(
            llama_seq_id seq_id,
            llama_pos    prompt_len,
            llama_pos    cur_pos,
            uint32_t     target_used, // desired remaining KV cells for this seq_id (prompt tokens only)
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
            uint32_t     ctx_len);

    uint32_t dyn_kv_evict_hybrid_runq(
            llama_seq_id seq_id,
            llama_pos    cur_pos,
            uint32_t     target_used, // desired remaining KV cells for this seq_id
            uint32_t     n_sink,
            uint32_t     window_size,
            int          branch_mode,
            int32_t      il_attn,
            uint32_t     ctx_len);

    // find an empty slot of size "n_tokens" in the cache
    // updates the cache head
    // returns a structure holding information about the slot found
    // Note: On success, it's important that cache.head points
    // to the first cell of the slot.
    llama_kv_cache_slot_info find_slot(const llama_ubatch & batch);

    // TODO: maybe not needed
    uint32_t get_padding(const llama_cparams & cparams) const;

    // find how many cells are currently in use
    uint32_t cell_max() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    // defrag

    struct {
        std::vector<uint32_t> ids;
    } defrag_info;

    // return true if cells have been moved
    bool defrag_prepare(int32_t n_max_nodes);

    // state save/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1) const;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1);

    // members

    const llama_hparams & hparams;

    callbacks cbs;

    bool has_shift = false;
    bool do_defrag = false;

    // TODO: remove this and implement llama_kv_cache_recurrent instead
    bool recurrent = false; // with recurrent state models, a cell can hold the state for more than one past token

    bool v_trans   = true;  // the value tensor is transposed
    bool can_shift = false;

    // Note: The value of head isn't only used to optimize searching
    // for a free KV slot. llama_decode_impl also uses it, so it
    // cannot be freely changed after a slot has been allocated.
    uint32_t head = 0;
    uint32_t size = 0;
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // computed before each graph build
    uint32_t n = 0;

    std::vector<llama_kv_cell> cells;
    std::vector<llama_kv_cache_token_data> dyn_kv_data;

    struct dyn_kv_cluster_state {
        bool     ready = false;
        int32_t  il    = -1;
        llama_pos prompt_len = -1;
        uint32_t instruction_len = 0;
        uint32_t kv_dim      = 0;
        uint32_t n_head      = 0;
        uint32_t n_head_kv   = 0;
        uint32_t n_clusters  = 0;
        std::vector<float> centers; // [n_clusters * kv_dim]
    };

    std::unordered_map<llama_seq_id, dyn_kv_cluster_state> dyn_kv_clusters;

    std::vector<ggml_tensor *> k_l; // per layer
    std::vector<ggml_tensor *> v_l;

private:
    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;

    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);
};

// ============================================================================
// runq.c(generate) full strategy KV cache (per-layer, intrusive).
//
// This is a research-focused implementation intended to reproduce the KV
// selection/eviction behavior of llama2.c's runq.c::generate path, but within
// llama.cpp's graph execution model.
// ============================================================================
class llama_kv_cache_runq : public llama_kv_cache {
public:
    using rope_factors_cb_t = std::function<ggml_tensor * (uint32_t n_ctx_per_seq, int il)>;

    llama_kv_cache_runq(const llama_hparams & hparams, rope_factors_cb_t rope_factors_cb);
    virtual ~llama_kv_cache_runq() = default;

    bool init(
            const llama_model & model,   // TODO: do not reference the model
          const llama_cparams & cparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                     uint32_t   kv_size,
                         bool   offload);

    int32_t  get_n_tokens()   const override;
    uint32_t get_used_cells() const override;

    bool get_can_shift() const override { return false; }
    bool is_recurrent()  const override { return false; }

    ggml_tensor * get_rope_factors(uint32_t n_ctx_per_seq, int il) const override {
        return rope_factors_cb ? rope_factors_cb(n_ctx_per_seq, il) : nullptr;
    }

    ggml_tensor * get_k_tensor(int il) const override { return k_l.at((size_t) il); }
    ggml_tensor * get_v_tensor(int il) const override { return v_l.at((size_t) il); }

    uint32_t get_size() const override { return size; }

    void clear() override;
    void defrag() override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos delta) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_max(llama_seq_id seq_id) override;

    // --- graph-facing KV metadata (set by the decode loop before graph build) ---
    uint32_t get_head(int il) const override;
    uint32_t get_n_kv(int il) const override;
    uint32_t get_used(int il) const;
    uint32_t get_max_n_kv() const override;
    void reset_seq(llama_seq_id seq_id);
    void set_instruction_len(llama_seq_id seq_id, uint32_t value);
    void set_prompt_len(llama_seq_id seq_id, uint32_t value);
    uint32_t get_prompt_len(llama_seq_id seq_id) const;
    bool seq_has_pending_prefill(llama_seq_id seq_id) const;
    void set_graph_reserve_mode(bool value);
    bool kv_dyn_profile_enabled() const;
    void kv_dyn_profile_record_attn_export(uint64_t ns);
    void kv_dyn_profile_record_query_export(uint64_t ns);
    void kv_dyn_profile_record_mask_fill(uint64_t ns);
    void kv_dyn_profile_record_graph_build(uint64_t ns, uint32_t n_nodes);
    void kv_dyn_profile_record_graph_alloc(uint64_t ns, uint32_t n_splits);
    void kv_dyn_profile_record_graph_set_inputs(uint64_t ns);
    void kv_dyn_profile_record_graph_compute(uint64_t ns);
    int32_t begin_attn_capture_layer(int il, uint32_t n_kv, uint32_t n_tokens, uint32_t n_head, const std::vector<uint32_t> & selected_tokens) const;
    bool consume_attn_capture_layer(int il, const llama_ubatch & batch, float decay_lambda);
    void update_attn_layer(int il, const llama_ubatch & batch, const float * attn, uint32_t n_kv, uint32_t n_tok, uint32_t n_head_attn, float decay_lambda);
    void update_query_layer(int il, const llama_ubatch & batch, const float * q, uint32_t dim, uint32_t n_tok, uint32_t query_cap, uint32_t recent_q_len);
    bool apply_generate_kv_policy(llama_seq_id seq_id, llama_pos cur_pos, const llama_cparams & cparams, uint32_t ctx_len);
    bool batch_has_pending_prefill(const llama_ubatch & batch) const;
    bool prepare_ubatch(const llama_ubatch & batch);
    void commit_ubatch();
    void discard_ubatch();

    llama_pos cell_pos(int il, uint32_t idx) const override;
    bool cell_has_seq_id(int il, uint32_t idx, llama_seq_id seq_id) const override;

    // Exposed KV tensors (same layout as unified: [n_embd_* * size] 1D buffers).
    std::vector<ggml_tensor *> k_l; // per layer
    std::vector<ggml_tensor *> v_l;

private:
    struct layer_seq_state {
        int32_t instruction_len = -1;
        float average_attention_entropy = 0.0f;
        uint32_t entropy_samples = 0;
        uint32_t live_tokens = 0;
        bool prefill_completed = false;
        llama_pos prompt_len = -1;
        uint32_t base_budget = 0;
        uint32_t semantic_budget = 0;
        uint32_t decode_eviction_trigger = 0;
        uint32_t allocated_capacity = 0;
        uint32_t max_capacity = 0;
        uint32_t sink_token_count = 0;
        float cluster_intra_variance = 0.0f;
        uint32_t kv_dim = 0;
        uint32_t n_head = 0;
        uint32_t n_head_kv = 0;
        uint32_t n_clusters = 0;
        std::vector<float> cluster_centers;
        std::vector<float> query_cache;
        uint32_t query_cache_dim  = 0;
        uint32_t query_cache_cap  = 0;
        uint32_t query_cache_size = 0;
        uint32_t query_cache_head = 0;
    };

    struct token_cell {
        uint32_t cell = 0;
        llama_pos pos = -1;
    };

    struct score_index_pair {
        uint32_t idx = 0;
        float score = 0.0f;
    };

    struct scratch_buffers {
        std::vector<uint32_t> keep_indices;
        std::vector<uint8_t> keep_cell;
        std::vector<uint8_t> keep_pos;
        std::vector<uint8_t> selected_mask;
        std::vector<uint32_t> pos_to_cell;
        std::vector<token_cell> tokens;
        std::vector<float> cluster_keys;
        std::vector<int> assignments;
        std::vector<float> centers;
        std::vector<std::vector<uint32_t>> clusters;
        std::vector<uint32_t> tokens_to_keep;
        std::vector<uint8_t> selected_prompt_pos;
        std::vector<uint32_t> cluster_rank;
        std::vector<float> token_scores;
        std::vector<int> cluster_counts;
        std::vector<float> cluster_importance;
        std::vector<float> cluster_sums;
        std::vector<std::vector<uint32_t>> cluster_tokens;
        std::vector<float> tmp_row;
        std::vector<int> center_counts;
        std::vector<int> cluster_quota;
        std::vector<score_index_pair> score_pairs;
    };

    struct attn_capture_state {
        int32_t capture_id = 0;
        uint32_t n_kv = 0;
        uint32_t n_tok = 0;
        uint32_t n_head = 0;
        std::vector<float> data;
    };

    struct profile_stats {
        bool enabled = false;
        uint32_t log_every = 32;

        uint64_t apply_calls = 0;
        uint64_t apply_prefill_calls = 0;
        uint64_t apply_decode_calls = 0;
        uint64_t apply_decode_noop_calls = 0;
        uint64_t apply_ns = 0;
        uint64_t policy_evicted_tokens = 0;

        uint64_t prompt_calls = 0;
        uint64_t prompt_ns = 0;
        uint64_t prompt_evicted_tokens = 0;

        uint64_t prompt_fallback_calls = 0;
        uint64_t prompt_fallback_ns = 0;
        uint64_t prompt_fallback_evicted_tokens = 0;

        uint64_t hybrid_calls = 0;
        uint64_t hybrid_ns = 0;
        uint64_t hybrid_evicted_tokens = 0;

        uint64_t score_calls = 0;
        uint64_t score_ns = 0;
        uint64_t score_evicted_tokens = 0;

        uint64_t attn_export_calls = 0;
        uint64_t attn_export_ns = 0;
        uint64_t attn_update_calls = 0;
        uint64_t attn_update_ns = 0;

        uint64_t query_export_calls = 0;
        uint64_t query_export_ns = 0;
        uint64_t query_update_calls = 0;
        uint64_t query_update_ns = 0;
        uint64_t mask_fill_calls = 0;
        uint64_t mask_fill_ns = 0;
        uint64_t graph_build_calls = 0;
        uint64_t graph_build_ns = 0;
        uint64_t graph_alloc_calls = 0;
        uint64_t graph_alloc_ns = 0;
        uint64_t graph_set_inputs_calls = 0;
        uint64_t graph_set_inputs_ns = 0;
        uint64_t graph_compute_calls = 0;
        uint64_t graph_compute_ns = 0;
        uint64_t graph_last_nodes = 0;
        uint64_t graph_last_splits = 0;

        uint64_t last_log_apply_calls = 0;
    };

    const llama_hparams & hparams;

    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;

    uint32_t size = 0;
    bool v_trans = true;
    rope_factors_cb_t rope_factors_cb;

    void compact_layer_keep_indices(size_t il, const std::vector<uint32_t> & keep_indices);
    uint32_t prompt_compress_layer(size_t il, llama_seq_id seq_id, llama_pos prompt_len, llama_pos cur_pos, uint32_t target_used, uint32_t n_sink, uint32_t n_query, uint32_t window_size, int branch_mode, uint32_t ctx_len, float avg_entropy, bool dry_run = false);
    uint32_t prompt_compress_layer_fallback(size_t il, llama_seq_id seq_id, llama_pos prompt_len, llama_pos cur_pos, uint32_t target_used, uint32_t n_sink, uint32_t n_query, uint32_t window_size, int branch_mode, uint32_t ctx_len);
    uint32_t hybrid_evict_layer(size_t il, llama_seq_id seq_id, llama_pos cur_pos, uint32_t target_used, uint32_t n_sink, uint32_t window_size, int branch_mode, uint32_t ctx_len);
    uint32_t score_evict_layer(size_t il, llama_seq_id seq_id, llama_pos cur_pos, uint32_t target_used, uint32_t n_sink, uint32_t n_recent, int branch_mode, uint32_t ctx_len);

    // per-layer cache length and reserved head for the next graph
    std::vector<uint32_t> used_l;
    std::vector<uint32_t> head_l;
    std::vector<uint32_t> n_kv_l;
    bool reserve_graph_mode = false;

    // Per-layer compact token metadata. Each slot belongs to at most one sequence.
    std::vector<std::vector<llama_pos>>    pos_l;
    std::vector<std::vector<llama_seq_id>> seq_id_l;
    std::vector<std::vector<llama_kv_cache_token_data>> dyn_data_l;
    std::vector<std::unordered_map<llama_seq_id, layer_seq_state>> seq_state_l;
    std::unordered_map<llama_seq_id, uint32_t> instruction_len_by_seq;
    std::unordered_map<llama_seq_id, uint32_t> prompt_len_by_seq;
    std::unordered_map<llama_seq_id, uint32_t> pending_seq_token_delta;
    scratch_buffers scratch;
    mutable std::vector<attn_capture_state> attn_capture_l;
    profile_stats profile;

    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    void clear_attn_capture_layer(attn_capture_state & state) const;
    void clear_all_attn_captures() const;
    void rebuild_layer_live_tokens(size_t il);
    void kv_dyn_profile_maybe_log();
    void kv_dyn_profile_record_apply(uint64_t ns, bool prefill, bool did_work, uint64_t evicted_tokens);
    void kv_dyn_profile_record_prompt(uint64_t ns, uint64_t evicted_tokens, bool fallback);
    void kv_dyn_profile_record_hybrid(uint64_t ns, uint64_t evicted_tokens);
    void kv_dyn_profile_record_score(uint64_t ns, uint64_t evicted_tokens);
    void kv_dyn_profile_record_attn_update(uint64_t ns);
    void kv_dyn_profile_record_query_update(uint64_t ns);
};

// TODO: temporary reusing llama_kv_cache_unified -- implement recurrent cache and simplify llama_kv_cache_unified
//class llama_kv_cache_recurrent : public llama_kv_cache_unified {
//public:
//    using llama_kv_cache_unified::llama_kv_cache_unified;
//};

//
// kv cache restore
//

// saves the kv_cache state for future recovery.
// used to rollback llama_kv_cache_find_slot changes.
struct llama_kv_slot_restorer {
    struct llama_kv_cache_state {
        uint32_t head = 0;
        uint32_t n    = 0;
    } old_state;

    // for non-recurrent models only
    // list of slots to restore
    std::vector<std::pair<uint32_t, uint32_t>> slot_boundaries;

    bool do_restore = false;

    llama_kv_cache_unified & cache;

    explicit llama_kv_slot_restorer(llama_kv_cache_unified & cache) : cache(cache) {
        old_state.head = cache.head;
        old_state.n    = cache.n;
    }

    // saves a slot information for future restoration
    void save(const llama_kv_cache_slot_info & slot) {
        if (slot) {
            do_restore = true;
            if (slot.boundaries.first != slot.boundaries.second) {
                slot_boundaries.push_back(slot.boundaries);
            }
        }
    }

    // must be explicitly called to restore the kv_cache state
    // and rollback changes from all llama_kv_cache_find_slot calls
    void restore() {
        if (do_restore) {
            cache.head = old_state.head;
            cache.n    = old_state.n;

            if (cache.recurrent) { // recurrent models like Mamba or RWKV can't have a state partially erased
                cache.seq_rm(-1, -1, -1);
            } else {
                for (auto & slot : slot_boundaries) {
                    cache.seq_rm(-1, slot.first, slot.second);
                }
            }
        }
    }
};

// TODO: maybe become part of the public llama_kv_cache in the future
int32_t llama_kv_cache_n_tokens(const llama_kv_cache * kv);

int32_t llama_kv_cache_used_cells(const llama_kv_cache * kv);

void llama_kv_cache_clear(llama_kv_cache * kv);

bool llama_kv_cache_seq_rm(
        llama_kv_cache * kv,
          llama_seq_id   seq_id,
             llama_pos   p0,
             llama_pos   p1);

void llama_kv_cache_seq_cp(
        llama_kv_cache * kv,
          llama_seq_id   seq_id_src,
          llama_seq_id   seq_id_dst,
             llama_pos   p0,
             llama_pos   p1);

void llama_kv_cache_seq_keep(llama_kv_cache * kv, llama_seq_id seq_id);

void llama_kv_cache_seq_add(
        llama_kv_cache * kv,
          llama_seq_id   seq_id,
             llama_pos   p0,
             llama_pos   p1,
             llama_pos   delta);

void llama_kv_cache_seq_div(
        llama_kv_cache * kv,
          llama_seq_id   seq_id,
             llama_pos   p0,
             llama_pos   p1,
                   int   d);

llama_pos llama_kv_cache_seq_pos_max(llama_kv_cache * kv, llama_seq_id seq_id);

void llama_kv_cache_defrag(llama_kv_cache * kv);

bool llama_kv_cache_can_shift(const llama_kv_cache * kv);

//
// kv cache view
//

llama_kv_cache_view llama_kv_cache_view_init(const llama_kv_cache & kv, int32_t n_seq_max);

void llama_kv_cache_view_update(llama_kv_cache_view * view, const llama_kv_cache * kv);


