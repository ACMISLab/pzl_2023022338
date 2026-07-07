/* Inference for Llama-2 Transformer model in pure C, int8 quantized forward pass. */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif

// RVV is only available when compiling for RISC-V with vector extension enabled.
// Auto-enable USE_RVV when the compiler exposes __riscv_vector.
#if defined(__riscv_vector) && !defined(USE_RVV)
#define USE_RVV 1
#endif

#if defined(USE_RVV)
#include <riscv_vector.h>
#endif

#include "rvv_memops.h"
#include "kv_cache_manager.h"
#include "semantic_kv_manager.h"  // Multi-dimensional token scoring

// ============================================================================
// OpenMP Support for Multi-Layer Parallel Clustering
// ============================================================================
// Enable OpenMP by compiling with -fopenmp flag:
//   gcc -fopenmp -O3 -o runq runq.c ...
//
// For combined RVV + OpenMP optimization:
//   gcc -march=rv64gcv1p0 -DUSE_RVV -fopenmp -O3 -o runq runq.c ...
// ============================================================================

#include <omp.h>

#include <float.h>
// ============================================================================
// RISC-V Vector Extension (RVV) Support
// ============================================================================
// Enable RVV optimization by defining USE_RVV during compilation:
//   gcc -march=rv64gcv1p0 -DUSE_RVV -O3 -o runq runq.c ...
//
// If USE_RVV is not defined, the code will use standard scalar operations.
// ============================================================================


// ============================================================================
// RVV Optimized Compute Kernels for Cluster-Attention Eviction
// ============================================================================


/**
 * Compute dot product: dot = sum(a[i] * b[i]) for i in [0, len)
 * Optimized with RVV for vector operations
 * LMUL=2 for better throughput with 128-dim vectors
 */
#if defined(USE_RVV)
static inline float rvv_dot_product(const float *a, const float *b, int len) {
    float result = 0.0f;
    int idx = 0;

    while (idx < len) {
        // Compute vector length for current iteration
        size_t vl = __riscv_vsetvl_e32m2(len - idx);

        // Load vectors
        vfloat32m2_t va = __riscv_vle32_v_f32m2(a + idx, vl);
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + idx, vl);

        // Element-wise multiply: va = va * vb
        vfloat32m2_t prod = __riscv_vfmul_vv_f32m2(va, vb, vl);

        // Reduce sum: accumulate partial sums
        vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        sum = __riscv_vfredosum_vs_f32m2_f32m1(prod, sum, vl);

        // Extract result
        float partial = __riscv_vfmv_f_s_f32m1_f32(sum);
        result += partial;

        idx += vl;
    }

    return result;
}

/**
 * Compute squared euclidean distance: dist_sq = sum((a[i] - b[i])^2)
 * Optimized with RVV for vector operations
 * LMUL=2 for better throughput
 */
static inline float rvv_distance_squared(const float *a, const float *b, int len) {
    float result = 0.0f;
    int idx = 0;

    while (idx < len) {
        // Compute vector length for current iteration
        size_t vl = __riscv_vsetvl_e32m2(len - idx);

        // Load vectors
        vfloat32m2_t va = __riscv_vle32_v_f32m2(a + idx, vl);
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + idx, vl);

        // Compute difference: va = va - vb
        vfloat32m2_t diff = __riscv_vfsub_vv_f32m2(va, vb, vl);

        // Square: diff = diff * diff
        vfloat32m2_t diff_sq = __riscv_vfmul_vv_f32m2(diff, diff, vl);

        // Reduce sum: accumulate partial sums
        vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        sum = __riscv_vfredosum_vs_f32m2_f32m1(diff_sq, sum, vl);

        // Extract result
        float partial = __riscv_vfmv_f_s_f32m1_f32(sum);
        result += partial;

        idx += vl;
    }

    return result;
}
#endif

// Scalar fallback functions (used when USE_RVV is not defined)
static inline float scalar_dot_product(const float *a, const float *b, int len) {
    float result = 0.0f;
    for (int i = 0; i < len; i++) {
        result += a[i] * b[i];
    }
    return result;
}

static inline float scalar_distance_squared(const float *a, const float *b, int len) {
    float result = 0.0f;
    for (int i = 0; i < len; i++) {
        float diff = a[i] - b[i];
        result += diff * diff;
    }
    return result;
}

// Wrapper macros to select between RVV and scalar implementations
#if defined(USE_RVV)
#define COMPUTE_DOT_PRODUCT(a, b, len)     rvv_dot_product(a, b, len)
#define COMPUTE_DISTANCE_SQ(a, b, len)     rvv_distance_squared(a, b, len)
#else
#define COMPUTE_DOT_PRODUCT(a, b, len)     scalar_dot_product(a, b, len)
#define COMPUTE_DISTANCE_SQ(a, b, len)     scalar_distance_squared(a, b, len)
#endif


// ----------------------------------------------------------------------------
// Globals
int GS = 0; // group size global for quantization of the weights

// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
} Config;

typedef struct {
    int8_t* q;    // quantized values
    float* s; // scaling factors
} QuantizedTensor;

typedef struct {
    // token embedding table
    QuantizedTensor *q_tokens; // (vocab_size, dim)
    float* token_embedding_table; // same, but dequantized

    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    QuantizedTensor *wq; // (layer, dim, n_heads * head_size)
    QuantizedTensor *wk; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wv; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    QuantizedTensor *w1; // (layer, hidden_dim, dim)
    QuantizedTensor *w2; // (layer, dim, hidden_dim)
    QuantizedTensor *w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    QuantizedTensor xq; // quantized x (dim,)
    QuantizedTensor hq; // quantized hb (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache managed by KVCacheManager
    KVCacheManager kv_manager; // Manages all KV cache memory and operations
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd; // file descriptor for memory mapping
    float* data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

void malloc_run_state(RunState* s, Config* p) {
    // we calloc instead of malloc to keep valgrind happy
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->xq = (QuantizedTensor) { .q = calloc(p->dim, sizeof(int8_t)), .s = calloc(p->dim, sizeof(float)) };
    s->hq = (QuantizedTensor) { .q = calloc(p->hidden_dim, sizeof(int8_t)), .s = calloc(p->hidden_dim, sizeof(float)) };
    s->q = calloc(p->dim, sizeof(float));
    s->k = calloc(kv_dim, sizeof(float));
    s->v = calloc(kv_dim, sizeof(float));
    s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));

    // Initialize KV cache manager state (lazy initialization)
    // The actual KV cache will be allocated in generate() when prompt length is known
    memset(&s->kv_manager, 0, sizeof(KVCacheManager));
    s->kv_manager.is_initialized = 0;  // Mark as not initialized
    s->kv_manager.n_layers = p->n_layers;  // Store for later use
    s->kv_manager.n_heads = p->n_heads;
    s->kv_manager.n_kv_heads = p->n_kv_heads;
    s->kv_manager.seq_len = p->seq_len;
    s->kv_manager.kv_dim = kv_dim;

    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->k || !s->v || !s->att || !s->logits) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->xq.q);
    free(s->xq.s);
    free(s->hq.q);
    free(s->hq.s);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
    free(s->logits);
    kv_cache_manager_free(&s->kv_manager);
}


void dequantize(QuantizedTensor *qx, float* x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = qx->q[i] * qx->s[i / GS];
    }
}

void quantize(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {

        // find the max absolute value in the current group
        float wmax = 0.0;
        for (int i = 0; i < GS; i++) {
            float val = fabs(x[group * GS + i]);
            if (val > wmax) {
                wmax = val;
            }
        }

        // calculate and write the scaling factor
        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        // calculate and write the quantized values
        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale; // scale
            int8_t quantized = (int8_t) round(quant_value); // round and clamp
            qx->q[group * GS + i] = quantized;
        }
    }
}



/* initialize `n` x quantized tensor (with `size_each` elements), starting from memory pointed at *ptr */
QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
    void *p = *ptr;
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));
    for(int i=0; i<n; i++) {
        /* map quantized int8 values*/
        res[i].q = (int8_t*)p;
        p = (int8_t*)p + size_each;
        /* map scale factors */
        res[i].s = (float*)p;
        p = (float*)p + size_each / GS;
    }
    *ptr = p; // advance ptr to current position
    return res;
}

void memory_map_weights(TransformerWeights *w, Config* p, void* ptr, uint8_t shared_classifier) {
    int head_size = p->dim / p->n_heads;
    // first are the parameters that are kept in fp32 (the rmsnorm (1D) weights)
    float* fptr = (float*) ptr; // cast our pointer to float*
    w->rms_att_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_ffn_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_final_weight = fptr;
    fptr += p->dim;

    // now read all the quantized weights
    ptr = (void*)fptr; // now cast the pointer back to void*
    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);
    // dequantize token embedding table
    w->token_embedding_table = malloc(p->vocab_size * p->dim * sizeof(float));
    dequantize(w->q_tokens, w->token_embedding_table, p->vocab_size * p->dim);

    w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads * head_size));
    w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * head_size) * p->dim);

    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

    w->wcls = shared_classifier ? w->q_tokens : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in magic number (uint32), has to be 0x616b3432, i.e. "ak42" in ASCII
    uint32_t magic_number;
    if (fread(&magic_number, sizeof(uint32_t), 1, file) != 1) { exit(EXIT_FAILURE); }
    if (magic_number != 0x616b3432) { fprintf(stderr, "Bad magic number\n"); exit(EXIT_FAILURE); }
    // read in the version number (uint32), has to be 2
    int version;
    if (fread(&version, sizeof(int), 1, file) != 1) { exit(EXIT_FAILURE); }
    if (version != 2) { fprintf(stderr, "Bad version %d, need version 2\n", version); exit(EXIT_FAILURE); }
    int header_size = 256; // the header size for version 2 in bytes
    // read in the Config
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    // read in flags
    uint8_t shared_classifier; // a byte to indicate if the classifier is shared
    if (fread(&shared_classifier, sizeof(uint8_t), 1, file) != 1) { exit(EXIT_FAILURE); }
    int group_size; // the group size used in quantization
    if (fread(&group_size, sizeof(int), 1, file) != 1) { exit(EXIT_FAILURE); }
    GS = group_size; // set as global, as it will be used in many places
    // figure out the file size
    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes
    fclose(file);
    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY); // open in read only mode
    if (*fd == -1) { fprintf(stderr, "open failed!\n"); exit(EXIT_FAILURE); }
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    void* weights_ptr = ((char*)*data) + header_size; // skip header bytes. char is 1 byte
    memory_map_weights(weights, config, weights_ptr, shared_classifier);
}

void build_transformer(Transformer *t, char* checkpoint_path) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
}

void free_transformer(Transformer* t) {
    // free QuantizedTensors
    free(t->weights.q_tokens);
    free(t->weights.token_embedding_table);
    free(t->weights.wq);
    free(t->weights.wk);
    free(t->weights.wv);
    free(t->weights.wo);
    free(t->weights.w1);
    free(t->weights.w2);
    free(t->weights.w3);
    if(t->weights.wcls != t->weights.q_tokens) { free(t->weights.wcls); }
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer


// void rmsnorm(float* o, float* x, float* weight, int size) {
//     // Scalar fallback version
//     // calculate sum of squares
//     float ss = 0.0f;
//     for (int j = 0; j < size; j++) {
//         ss += x[j] * x[j];
//     }
//     ss /= size;
//     ss += 1e-5f;
//     ss = 1.0f / sqrtf(ss);
//     // normalize and scale
//     for (int j = 0; j < size; j++) {
//         o[j] = weight[j] * (ss * x[j]);
//     }

// }

// ============================================================================
// RVV-Optimized softmax() - Numerical stable softmax with vector operations
// ============================================================================
void softmax(float* x, int size) {

    // ===== Scalar Fallback Path =====
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

void rmsnorm(float* o, float* x, float* weight, int size) {
    // Scalar version - calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

// ============================================================================
// RVV-Optimized dot_product() - Q·K^T attention score computation
// ============================================================================
// Computes scaled dot product: score = (q · k) / sqrt(head_size)
// Used in attention mechanism for computing similarity between query and key vectors
// ============================================================================


// Unified dot product function with conditional RVV dispatch
static inline float dot_product(float* q, float* k, int head_size) {

    // Scalar fallback
    float score = 0.0f;
    for (int i = 0; i < head_size; i++) {
        score += q[i] * k[i];
    }
    score /= sqrtf((float)head_size);
    return score;

}

// ============================================================================
// RVV-Optimized matmul() - Quantized matrix multiplication
// ============================================================================
// Matrix multiplication with int8 quantization and per-group scaling factors
// W (d,n) @ x (n,) -> xout (d,)
// This is the most compute-intensive function in the transformer
// ============================================================================

void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    #pragma omp parallel for
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        int in = i * n;
        int j = 0;

#if defined(USE_RVV)

        // 处理完整的GS块
        for (j = 0; j <= n - GS; j += GS) {
            int32_t group_sum = 0;
            int group_processed = 0;

            while (group_processed < GS) {
                size_t vl = __riscv_vsetvl_e8m2(GS - group_processed);
                size_t global_offset = j + group_processed;

                vint8m2_t vx = __riscv_vle8_v_i8m2(&x->q[global_offset], vl);
                vint8m2_t vw = __riscv_vle8_v_i8m2(&w->q[in + global_offset], vl);

                vint16m4_t vprod = __riscv_vwmul_vv_i16m4(vx, vw, vl);
                vint32m1_t vred = __riscv_vwredsum_vs_i16m4_i32m1(
                    vprod,
                    __riscv_vmv_v_x_i32m1(0, 1),
                    vl
                );

                group_sum += __riscv_vmv_x_s_i32m1_i32(vred);
                group_processed += vl;
            }

            int w_group_idx = (in + j) / GS;
            int x_group_idx = j / GS;
            val += (float)group_sum * w->s[w_group_idx] * x->s[x_group_idx];
        }

        // 处理剩余元素（不足GS）
        int rem = n - j;
        if (rem > 0) {
            int32_t rem_sum = 0;
            int rem_processed = 0;

            while (rem_processed < rem) {
                size_t vl = __riscv_vsetvl_e8m2(rem - rem_processed);
                size_t global_offset = j + rem_processed;

                vint8m2_t vx = __riscv_vle8_v_i8m2(&x->q[global_offset], vl);
                vint8m2_t vw = __riscv_vle8_v_i8m2(&w->q[in + global_offset], vl);

                vint16m4_t vprod = __riscv_vwmul_vv_i16m4(vx, vw, vl);
                vint32m1_t vred = __riscv_vwredsum_vs_i16m4_i32m1(
                    vprod,
                    __riscv_vmv_v_x_i32m1(0, 1),
                    vl
                );

                rem_sum += __riscv_vmv_x_s_i32m1_i32(vred);
                rem_processed += vl;
            }

            int w_group_idx = (in + j) / GS;
            int x_group_idx = j / GS;
            val += (float)rem_sum * w->s[w_group_idx] * x->s[x_group_idx];
        }

#else
        // Scalar fallback (non-RVV): group-wise int8 dot products
        for (j = 0; j <= n - GS; j += GS) {
            int32_t group_sum = 0;
            for (int k = 0; k < GS; k++) {
                group_sum += (int32_t)x->q[j + k] * (int32_t)w->q[in + j + k];
            }
            int w_group_idx = (in + j) / GS;
            int x_group_idx = j / GS;
            val += (float)group_sum * w->s[w_group_idx] * x->s[x_group_idx];
        }

        int rem = n - j;
        if (rem > 0) {
            int32_t rem_sum = 0;
            for (int k = 0; k < rem; k++) {
                rem_sum += (int32_t)x->q[j + k] * (int32_t)w->q[in + j + k];
            }
            int w_group_idx = (in + j) / GS;
            int x_group_idx = j / GS;
            val += (float)rem_sum * w->s[w_group_idx] * x->s[x_group_idx];
        }
#endif

        xout[i] = val;
    }
}

float* forward(Transformer* transformer, int token, int pos) {

    // Safety check: ensure KV cache manager is initialized
    if (!transformer->state.kv_manager.is_initialized) {
        fprintf(stderr, "Error: KV cache manager not initialized. Call generate() first.\n");
        exit(EXIT_FAILURE);
    }

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;

    // ===== PyramidAlign: Update current position at the START of forward =====
    // This ensures all eviction logic and age calculations use the correct current position
    if (s->kv_manager.decode_phase_started) {
        s->kv_manager.current_pos = pos;
    }

    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int hidden_dim =  p->hidden_dim;
    int head_size = dim / p->n_heads;

    // copy the token embedding into x
    memcpy(x, w->token_embedding_table + token*dim, dim * sizeof(float));

    // forward all the layers
    for(int l = 0; l < p->n_layers; l++) {

        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);

        // qkv matmuls for this position
        quantize(&s->xq, s->xb, dim);
        matmul(s->q, &s->xq, w->wq + l, dim, dim);
        matmul(s->k, &s->xq, w->wk + l, dim, kv_dim);
        matmul(s->v, &s->xq, w->wv + l, dim, kv_dim);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        int i;
        #pragma omp parallel for private(i)
        for (i = 0; i < dim; i+=2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? s->q : s->k; // the vector to rotate (query or key)
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }

        // Get layer's KV cache pointers
        LayerCachePolicy *layer_policy = kv_cache_manager_get_policy(&s->kv_manager, l);

        // Save query vectors for PREFILL phase only (ring buffer).
        // Decode query caching is intentionally disabled to reduce memcpy/memory bandwidth:
        // current decode eviction path uses kv_cache_manager_hybrid_eviction(), which does NOT read temp_query_cache.
        // (If you later enable single_layer_eviction / cluster_aware_eviction, you must re-enable decode query caching.)
        if (!layer_policy->prefill_completed &&
            layer_policy->temp_query_cache != NULL &&
            layer_policy->query_cache_capacity > 0) {
            // Ring buffer: keep last `capacity` queries without memmove.
            int capacity = layer_policy->query_cache_capacity;

            // Prefill only needs the LAST `capacity` queries (instruction + recent window).
            // For long prompts, avoid memcpy for early tokens to save substantial memory bandwidth.
            int prompt_len = s->kv_manager.prompt_length;
            int start_pos = 0;
            if (prompt_len > capacity) {
                start_pos = prompt_len - capacity;
            }
            if (pos >= start_pos) {
                int write_idx;
                if (layer_policy->query_cache_size < capacity) {
                    write_idx = (layer_policy->query_cache_head + layer_policy->query_cache_size) % capacity;
                    layer_policy->query_cache_size++;
                } else {
                    // Overwrite oldest, then advance head.
                    write_idx = layer_policy->query_cache_head;
                    layer_policy->query_cache_head = (layer_policy->query_cache_head + 1) % capacity;
                }

                memcpy(layer_policy->temp_query_cache + write_idx * dim, s->q, dim * sizeof(float));
            }
        }

        // Continue with KV cache operations
        float* layer_key_cache = kv_cache_manager_get_key_cache(&s->kv_manager, l);
        float* layer_value_cache = kv_cache_manager_get_value_cache(&s->kv_manager, l);

        // Select appropriate buffer based on use_temp_buffer flag
        float* kv_key_ptr = layer_policy->use_temp_buffer ?
                            layer_policy->temp_key_cache :
                            layer_key_cache;
        float* kv_value_ptr = layer_policy->use_temp_buffer ?
                              layer_policy->temp_value_cache :
                              layer_value_cache;

        // Determine where to write current token
        int cache_pos = layer_policy->tokens_in_use;

        

        // ===== Capacity overflow check (critical for safety) =====
        if (!layer_policy->use_temp_buffer) {
            if (cache_pos >= layer_policy->allocated_capacity) {
                fprintf(stderr,
                        "CRITICAL ERROR: KV cache overflow at layer %d (pos=%d, allocated=%d, max=%d)\n",
                        l, cache_pos, layer_policy->allocated_capacity, layer_policy->max_capacity);
                fprintf(stderr, "This indicates eviction failed to trigger or complete successfully.\n");
                fprintf(stderr, "tokens_in_use=%d, prefill_completed=%d\n",
                        layer_policy->tokens_in_use, layer_policy->prefill_completed);
                exit(EXIT_FAILURE);
            }
        }

        // Re-fetch pointers after potential expansion (in case realloc occurred)
        layer_key_cache = kv_cache_manager_get_key_cache(&s->kv_manager, l);
        layer_value_cache = kv_cache_manager_get_value_cache(&s->kv_manager, l);

        kv_key_ptr = layer_policy->use_temp_buffer ?
                     layer_policy->temp_key_cache :
                     layer_key_cache;
        kv_value_ptr = layer_policy->use_temp_buffer ?
                       layer_policy->temp_value_cache :
                       layer_value_cache;

        // Store current token's K and V before attention so it can attend to itself
        memcpy(kv_key_ptr + cache_pos * kv_dim, s->k, kv_dim * sizeof(float));
        memcpy(kv_value_ptr + cache_pos * kv_dim, s->v, kv_dim * sizeof(float));

        // ===== PyramidAlign: Update token position tracking =====
        if (layer_policy->token_positions && layer_policy->prefill_completed) {
            // CRITICAL: Boundary check to prevent buffer overflow
            // token_positions is allocated with size seq_len
            // but cache_pos can exceed seq_len after multiple expansions
            if (cache_pos < s->kv_manager.seq_len) {
                layer_policy->token_positions[cache_pos] = pos;  // Store original position
            } else {
                // cache_pos exceeds token_positions array size
                // This is expected after multiple expansions
                // These tokens will use cache_pos as original_pos fallback in calculate_token_score()
            }
        }

        layer_policy->tokens_in_use++;
        layer_policy->sequence_length = layer_policy->tokens_in_use;

        int max_att_pos = layer_policy->tokens_in_use - 1;

        // Multi-head attention computation
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < p->n_heads; h++) {
            float* q = s->q + h * head_size;
            float* att = s->att + h * p->seq_len;

            // ===== Prefetch Optimization: Prefetch Key cache during scoring =====
            // Prefetch distance = 8: Key access is typically faster, use larger distance
            const int key_prefetch_distance = 8;

            for (int t = 0; t <= max_att_pos; t++) {
                // Prefetch future token's key data (8 tokens ahead) to L2 cache
                if (t + key_prefetch_distance <= max_att_pos) {
                    float* future_k = kv_key_ptr + (t + key_prefetch_distance) * kv_dim + (h / kv_mul) * head_size;
                    __builtin_prefetch(future_k, 0, 2);  // Read, low temporal locality (L2)
                }

                float* k = kv_key_ptr + t * kv_dim + (h / kv_mul) * head_size;
                // Compute Q·K^T dot product (RVV-optimized when USE_RVV is defined)
                float score = dot_product(q, k, head_size);
                att[t] = score;
            }

            softmax(att, max_att_pos + 1);

            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));

            // ===== Prefetch Optimization: Prefetch Value cache during Value accumulation =====
            // Prefetch future tokens' Value data to L2 cache before they're accessed
            // Prefetch distance = 4: balance between latency hiding and cache line bandwidth
            const int prefetch_distance = 4;

            for (int t = 0; t <= max_att_pos; t++) {
                // Prefetch next token's value data (4 tokens ahead) to L2 cache
                if (t + prefetch_distance <= max_att_pos) {
                    float* future_v = kv_value_ptr + (t + prefetch_distance) * kv_dim + (h / kv_mul) * head_size;
                    __builtin_prefetch(future_v, 0, 2);  // Read, low temporal locality (L2)
                }

                float* v = kv_value_ptr + t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];

                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }

            }
        }

        // ===== PyramidAlign: Update accumulated weights (H2O with time decay) =====
        // Do this ONCE per layer per decode step to avoid per-head data races.
        if (layer_policy->prefill_completed) {
            update_accumulated_weights_decode_step(
                &s->kv_manager,
                l,
                s->att,        // [n_heads][seq_len]
                p->n_heads,
                p->seq_len,
                max_att_pos
            );
        }

        // ===== Collect attention statistics during PREFILL phase =====
        // During prefill, accumulate attention scores across all tokens for:
        // 1. Computing layer attention entropy
        // 2. Aggregating token importance scores for multi-dimensional selection
        //
        // OPTIMIZATION: Only collect stats every N tokens to reduce overhead
        // Collect at: 25%, 50%, 75%, 100% of prompt
        if (s->kv_manager.is_prompt_phase && layer_policy->use_temp_buffer) {
            int current_pos = layer_policy->tokens_in_use;
            int prompt_len = s->kv_manager.prompt_length;

            // Sample at key positions: 25%, 50%, 75%, 100%
            int sample_interval = prompt_len / 4;
            if (sample_interval < 1) sample_interval = 1;

            if (current_pos % sample_interval == 0 ||
                current_pos == prompt_len ||
                current_pos >= prompt_len - 10) {

                // Call update_layer_entropy_statistics to:
                // - Accumulate aggregated_attention_scores[t] across all queries
                // - Compute average_attention_entropy for this layer
                update_layer_entropy_statistics(
                    layer_policy,
                    s->att,                    // [n_heads, seq_len] attention weights
                    p->n_heads,                // Number of attention heads
                    layer_policy->tokens_in_use,  // Current sequence length
                    p->seq_len                   // Head stride in s->att
                );
            }
        }

        // final matmul to get the output of the attention
        quantize(&s->xq, s->xb, dim);
        matmul(s->xb2, &s->xq, w->wo + l, dim, dim);

        // residual connection back into x
        int i_residual;
        #pragma omp parallel for private(i_residual)
        for (i_residual = 0; i_residual < dim; i_residual++) {
            x[i_residual] += s->xb2[i_residual];
        }

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        quantize(&s->xq, s->xb, dim);
        matmul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim);
        matmul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim);

        // SwiGLU non-linearity

        int i_swiglu;
        #pragma omp parallel for private(i_swiglu)
        for (i_swiglu = 0; i_swiglu < hidden_dim; i_swiglu++) {
            float val = s->hb[i_swiglu];
            val *= (1.0f / (1.0f + expf(-val)));
            val *= s->hb2[i_swiglu];
            s->hb[i_swiglu] = val;
        }


        // final matmul to get the output of the ffn
        quantize(&s->hq, s->hb, hidden_dim);
        matmul(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);

        // residual connection
        int i_residual2;
        #pragma omp parallel for private(i_residual2)
        for (i_residual2 = 0; i_residual2 < dim; i_residual2++) {
            x[i_residual2] += s->xb[i_residual2];
        }
    }

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    quantize(&s->xq, x, dim);
    matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);

    return s->logits;
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

void build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE);}
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i] = (char *)malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0'; // add the string terminating token
    }
    fclose(file);
}

void free_tokenizer(Tokenizer* t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char* decode(Tokenizer* t, int prev_token, int token) {
    char *piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return; // bad byte, don't print it
        }
    }
    printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = { .str = str }; // acts as the key to search for
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != '\0'; c++) {

        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (int i=0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i=0; i < (*n_tokens-1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx+1; i < (*n_tokens-1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--; // token length decreased
    }

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex* probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

int sample_argmax(float* probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

int sample_mult(float* probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*) a;
    ProbIndex* b_ = (ProbIndex*) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index; // in case of rounding errors
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler* sampler, float* logits) {
    // sample the token given the logits and some hyperparameters
    int next;
    if (sampler->temperature == 0.0f) {
        // greedy argmax sampling: take the token with the highest probability
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// utilities: time

long time_in_ms() {
    // return time in milliseconds, for benchmarking the model speed
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// ----------------------------------------------------------------------------
// generation loop

static const char* DEFAULT_SYSTEM_PROMPT =
    "You are a helpful, honest, and precise assistant. Follow the user's format strictly.";

static char* build_chat_prompt(const char* system_prompt, const char* user_prompt) {
    if (!system_prompt) system_prompt = DEFAULT_SYSTEM_PROMPT;
    if (!user_prompt) user_prompt = "";
    const char* tmpl = "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]";
    size_t needed = strlen(tmpl) + strlen(system_prompt) + strlen(user_prompt) + 1;
    char* buffer = (char*)malloc(needed);
    if (!buffer) {
        fprintf(stderr, "failed to allocate chat prompt buffer\n");
        exit(EXIT_FAILURE);
    }
    snprintf(buffer, needed, tmpl, system_prompt, user_prompt);
    return buffer;
}

void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt, int steps) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }
    char* chat_prompt = build_chat_prompt(DEFAULT_SYSTEM_PROMPT, prompt);

    // encode the (string) prompt into tokens sequence
    long prefill_start = time_in_ms();
    long decode_start = 0;
    int prefill_tokens = 0;
    int decode_tokens = 0;
    int is_prefill_phase = 1;
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(chat_prompt)+3) * sizeof(int)); // +3 for '\0', ?BOS, ?EOS
    encode(tokenizer, chat_prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // ===== DYNAMIC INSTRUCTION LENGTH DETECTION =====
    // Identify the "last sentence" (instruction/question) in the prompt
    // This replaces the hardcoded 64 tokens approach
    //
    // Strategy: Find the last sentence in the prompt by searching backwards
    // for sentence-ending punctuation (? . ! or newline)
    // The last sentence is typically the question/instruction that needs context
    int instruction_token_length = 0;
    {
        const char* last_sentence_start = NULL;
        int is_single_sentence = 0;  // Flag: 1 if entire prompt is a single sentence
        size_t prompt_len = strlen(prompt);

        if (prompt_len > 0) {
            // Search backwards for the start of the last sentence
            // Skip trailing whitespace first
            const char* end = prompt + prompt_len - 1;
            while (end > prompt && (*end == ' ' || *end == '\n' || *end == '\r' || *end == '\t')) {
                end--;
            }

            // Now find the previous sentence-ending punctuation
            const char* ptr = end;
            while (ptr > prompt) {
                ptr--;
                // Check for sentence-ending characters
                if (*ptr == '?' || *ptr == '.' || *ptr == '!' || *ptr == '\n') {
                    // Skip whitespace after the punctuation
                    const char* sentence_start = ptr + 1;
                    while (*sentence_start == ' ' || *sentence_start == '\n' ||
                           *sentence_start == '\r' || *sentence_start == '\t') {
                        sentence_start++;
                    }
                    // Found the start of the last sentence
                    if (sentence_start <= end) {
                        last_sentence_start = sentence_start;
                        break;
                    }
                }
            }

            // If no sentence boundary found, the entire prompt is one sentence
            if (last_sentence_start == NULL) {
                last_sentence_start = prompt;
                is_single_sentence = 1;
            }
        }

        // Encode only the last sentence to get its token count
        if (last_sentence_start != NULL && *last_sentence_start != '\0') {
            int* inst_tokens = (int*)malloc((strlen(last_sentence_start)+3) * sizeof(int));
            int num_inst_tokens = 0;

            // Encode without BOS
            encode(tokenizer, (char*)last_sentence_start, 0, 0, inst_tokens, &num_inst_tokens);

            instruction_token_length = num_inst_tokens;
            free(inst_tokens);
        }

        // Safety checks
        // Special case: If entire prompt is a single sentence (e.g., "tell me a joke")
        // use the actual token count without applying minimum length constraint
        if (is_single_sentence) {
            // For single sentence prompts, use actual length (no minimum constraint)
            // Still apply maximum constraint for safety
            if (instruction_token_length > 256) {
                instruction_token_length = 256;
            }
        } else {
            // Multi-sentence prompt: apply safety constraints
            if (instruction_token_length > num_prompt_tokens / 2) {
                // Last sentence shouldn't exceed half of prompt
                instruction_token_length = num_prompt_tokens / 2;
            }

            // Minimum instruction length (at least 8 tokens for meaningful instruction)
            // Only apply this for multi-sentence prompts where we extract the last sentence
            if (instruction_token_length < 8) {
                instruction_token_length = (num_prompt_tokens > 64) ? 64 : num_prompt_tokens;
            }

            // Maximum instruction length (cap at reasonable value to avoid excessive memory)
            if (instruction_token_length > 256) {
                instruction_token_length = 256;
            }
        }
    }

    steps = steps + num_prompt_tokens;

    // Lazy initialization: Initialize KV cache manager with actual prompt length
    if (!transformer->state.kv_manager.is_initialized) {
        // First time initialization

        kv_cache_manager_init(
            &transformer->state.kv_manager,
            transformer->state.kv_manager.n_layers,
            transformer->state.kv_manager.n_heads,
            transformer->state.kv_manager.n_kv_heads,
            transformer->state.kv_manager.seq_len,
            transformer->state.kv_manager.kv_dim,
            num_prompt_tokens
        );
        transformer->state.kv_manager.is_initialized = 1;
    } else {
        // Already initialized from previous generate() call, reinitialize with new prompt length
        kv_cache_manager_reinit(&transformer->state.kv_manager, num_prompt_tokens);
        transformer->state.kv_manager.is_initialized = 1;
    }

    // Reset for prefill phase
    kv_cache_manager_reset(&transformer->state.kv_manager, num_prompt_tokens);

    // ===== Store dynamic instruction token length in manager =====
    transformer->state.kv_manager.instruction_token_length = instruction_token_length;

    // ========== SemanticPyramidKV Configuration ==========
    transformer->state.kv_manager.config.enable_semantic_pyramid_kv = 1;  // Enable SemanticPyramidKV
    transformer->state.kv_manager.config.cluster_alpha = 0.15f;
    transformer->state.kv_manager.config.max_kmeans_iterations = 30;
    transformer->state.kv_manager.config.kmeans_tolerance = 1e-4f;
    transformer->state.kv_manager.config.min_cluster_size = 4;
    transformer->state.kv_manager.config.semantic_base_budget = 1024;  // Increased for better QA performance
    transformer->state.kv_manager.config.min_layer_budget_ratio = 0.1f;
    // Prefill clustering k selection:
    // - 0: Elbow search (slow, data-driven)
    // - 1: Heuristic fixed-k (fast): k ~= ceil(N / target_cluster_size)
    // - 2: Entropy-adaptive fixed-k (fast): adjust target_cluster_size by H_l / H_mean
    transformer->state.kv_manager.config.prefill_k_selection_mode = 2;
    transformer->state.kv_manager.config.prefill_target_cluster_size = 32;  // S_base
    transformer->state.kv_manager.config.prefill_kmeans_n_init = 3;

    int kv_dim = (transformer->config.dim * transformer->config.n_kv_heads) / transformer->config.n_heads;
    int q_len = num_prompt_tokens;

    // Allocate temporary buffers for prefill phase
    // Final KV cache will be allocated based on SemanticPyramidKV budget
    int window_size = transformer->state.kv_manager.config.window_size;
    // Robust cluster selection:
    // - Instruction queries: last `instruction_token_length` tokens
    // - Recent window queries: the `window_size` tokens immediately BEFORE instruction
    // Therefore we keep (instruction + recent window) queries in a ring buffer.
    int instruction_q_len = instruction_token_length;
    if (instruction_q_len <= 0) instruction_q_len = 64;   // Fallback default
    if (instruction_q_len > 256) instruction_q_len = 256; // Safety cap (must match detection cap)
    int recent_q_len = window_size;
    if (recent_q_len < 0) recent_q_len = 0;
    int query_length = instruction_q_len + recent_q_len;
    if (query_length > q_len) query_length = q_len;  // Don't over-allocate for short prompts
    int dim = transformer->config.dim;  // Full dimension for Query vectors

    for (int l = 0; l < transformer->config.n_layers; l++) {
        LayerCachePolicy *policy = &transformer->state.kv_manager.policies[l];

        int temp_buffer_size = q_len * kv_dim;
        policy->temp_key_cache = (float*)malloc(temp_buffer_size * sizeof(float));
        policy->temp_value_cache = (float*)malloc(temp_buffer_size * sizeof(float));

        // CRITICAL: Allocate temp_query_cache for Prefill phase
        // This allows saving the last query_length Query vectors
        // These will be used to compute true Query-Key attention during token selection
        policy->temp_query_cache = (float*)malloc(query_length * dim * sizeof(float));
        policy->query_cache_size = 0;  // Initialize to 0, will increment during forward
        policy->query_cache_capacity = query_length;
        policy->query_cache_head = 0;

        if (policy->temp_key_cache == NULL || policy->temp_value_cache == NULL ||
            policy->temp_query_cache == NULL) {
            fprintf(stderr, "Failed to allocate temporary buffers for layer %d\n", l);
            exit(EXIT_FAILURE);
        }

        policy->use_temp_buffer = 1;
        policy->tokens_in_use = 0;  // Reset for temp buffer
    }

    // start the main loop
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence

    while (pos < steps) {

        // ===== Unified Decode Eviction: BEFORE forward() =====
        // Triggered every W tokens when tokens_in_use reaches B + W
        // IMPORTANT: Check and evict BEFORE writing new token via forward()
        // Flow: 1) Incremental clustering → 2) 95% coverage eviction
        if (transformer->state.kv_manager.config.enable_semantic_pyramid_kv &&
            pos > num_prompt_tokens) {

            // Per-layer independent unified eviction
            // CRITICAL FIX: Include ALL layers (0 to n_layers-1) to prevent overflow
            for (int l = 0; l < transformer->config.n_layers; l++) {
                if (should_trigger_incremental_clustering(
                        &transformer->state.kv_manager, l, pos)) {

                    LayerCachePolicy *policy = &transformer->state.kv_manager.policies[l];

                    // ===== DISABLED: Incremental Clustering =====
                    // Incremental clustering is disabled when using simple 95% attention eviction
                    // It's only needed for cluster-aware eviction which is currently disabled
                    //
                    // float *layer_keys = kv_cache_manager_get_key_cache(&transformer->state.kv_manager, l);
                    // if (layer_keys) {
                    //     int actual_seq_len = policy->tokens_in_use;
                    //     int new_clusters = semantic_pyramid_incremental_clustering(
                    //         &transformer->state.kv_manager, l, layer_keys, actual_seq_len, kv_dim);
                    // }

                    // ===== Simple Decode Eviction with Target Budget =====
                    // Use simple attention-based eviction: keep top B tokens by attention score
                    // More stable and predictable than cluster-aware eviction
                    // fprintf(stderr, "[UnifiedEviction] Layer %d: Triggering single-layer eviction (tokens_before=%d)\n",
                    //         l, policy->tokens_in_use);

                    int evict_result = kv_cache_manager_hybrid_eviction(
                        &transformer->state.kv_manager,
                        l,
                        kv_dim,
                        pos
                    );

                    if (evict_result != 0) {
                        fprintf(stderr, "[ERROR] Layer %d: Eviction failed (error=%d, tokens=%d, trigger=%d)\n",
                                l, evict_result, policy->tokens_in_use,
                                policy->clustering ? policy->clustering->decode_eviction_trigger : 0);
                        fprintf(stderr, "       This may cause cache overflow in forward pass!\n");
                    }
                }
            }
        }

        // ===== Now forward the transformer (write new token after eviction) =====
        float* logits = forward(transformer, token, pos);

        // advance the state state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
	    prefill_tokens++;
        } else {
            // otherwise sample the next token from the logits
	    if (is_prefill_phase){
	        is_prefill_phase = 0;
	        transformer->state.kv_manager.is_prompt_phase = 0;
            transformer->state.kv_manager.decode_phase_started = 1;

	        // ===== SemanticPyramidKV: Prefill Clustering (Two-stage) =====

	        // Stage 1: Compute cross-layer average entropy
	        float total_entropy = 0.0f;
	        for (int l = 0; l < transformer->config.n_layers; l++) {
	            total_entropy += transformer->state.kv_manager.policies[l].average_attention_entropy;
	        }
	        float avg_entropy = total_entropy / (float)transformer->config.n_layers;

	        // Stage 2: Perform clustering on all layers (OpenMP parallel)
	        // ===== PARALLEL CLUSTERING: Each layer clustered independently =====
	        // Dynamic schedule: layers with higher entropy complete first, allowing idle threads to pick up
	        // remaining work. This provides better load balancing than static scheduling.
	        int prompt_len = pos + 1;  // pos is 0-indexed
	        #pragma omp parallel for schedule(dynamic) default(shared) if(transformer->config.n_layers > 1)
	        for (int l = 0; l < transformer->config.n_layers; l++) {
	            LayerCachePolicy *policy = &transformer->state.kv_manager.policies[l];

	            float *temp_keys = policy->temp_key_cache;

	            prefill_clustering(
	                &transformer->state.kv_manager, l,
	                temp_keys,
	                kv_dim,
	                prompt_len,
	                avg_entropy
	            );
	        }

	        // Stage 3: Compute base pyramid budget
	        // semantic_base_budget = maximum budget for shallow layer (Layer 0)
	        // Use it directly as the reference value for pyramid distribution
	        int max_layer_budget = transformer->state.kv_manager.config.semantic_base_budget;
	        compute_base_pyramid_budget(&transformer->state.kv_manager, max_layer_budget);

	        // Stage 4: Apply entropy-aware budget allocation (NEW in Stage 2!)
	        // Formula: B_l = B_l^base * (H_l / H_mean)^alpha
	        // High-entropy layers (complex semantics) get MORE budget
	        // Options:
	        //   - entropy_alpha: 0.5 (balanced), 0.3 (conservative), 0.7 (aggressive)
	        //   - use_complexity: 0 (pure entropy), 1 (hybrid entropy + MLP complexity)
	        // fprintf(stderr, "[Stage 4] Applying entropy-aware budget allocation...\n");
	        semantic_kv_hybrid_budget_allocation(
	            &transformer->state.kv_manager,
	            0.3f,  // entropy_alpha: conservative (0.5=balanced, 0.7=aggressive)
	            0      // use_complexity: pure entropy (set to 1 for hybrid)
	        );

	        // ===== Allocate final KV cache based on SemanticPyramidKV budgets =====
	        int total_kv_size = 0;

	        for (int l = 0; l < transformer->config.n_layers; l++) {
	            LayerCachePolicy *policy = &transformer->state.kv_manager.policies[l];

	            // Use SemanticPyramidKV semantic_budget as capacity
	            int capacity = policy->clustering ? policy->clustering->semantic_budget : 512;

	            // Design: max_capacity = B + 2W, trigger at B + W
	            // where B = semantic_budget, W = window_size
	            policy->max_capacity = capacity + 2 * window_size;  // B + 2W
	            policy->allocated_capacity = capacity + 2 * window_size;

	            // Store trigger threshold for decode eviction (checked every W tokens)
	            if (policy->clustering) {
	                policy->clustering->decode_eviction_trigger = capacity + window_size;
	            }

	            transformer->state.kv_manager.layer_kv_offsets[l] = total_kv_size;
	            total_kv_size += policy->allocated_capacity * kv_dim;
	        }

	        // Allocate KV cache memory (cache-line aligned; avoids mismatched free on Windows)
	        size_t kv_bytes = (size_t)total_kv_size * sizeof(float);
	        transformer->state.kv_manager.key_cache = (float*)kv_cache_manager_aligned_alloc(kv_bytes);
	        transformer->state.kv_manager.value_cache = (float*)kv_cache_manager_aligned_alloc(kv_bytes);

	        if (!transformer->state.kv_manager.key_cache || !transformer->state.kv_manager.value_cache) {
	            fprintf(stderr, "[ERROR] Failed to allocate final KV cache for SemanticPyramidKV\n");
	            exit(EXIT_FAILURE);
	        }



	        // fprintf(stderr, "[SemanticPyramidKV] Final KV cache allocated: %.2f MB\n",
	        //         total_kv_size * sizeof(float) / (1024.0 * 1024.0));

	        // ===== Select important tokens based on clustering for each layer =====
	        #pragma omp parallel for schedule(dynamic) default(shared) if(transformer->config.n_layers > 1)
	        for (int l = 0; l < transformer->config.n_layers; l++) {
	            LayerCachePolicy *policy = &transformer->state.kv_manager.policies[l];

	            if (policy->clustering) {
	                int prompt_len = policy->tokens_in_use;
	                int target_budget = policy->clustering->semantic_budget;

	                float *layer_key_cache = kv_cache_manager_get_key_cache(&transformer->state.kv_manager, l);
	                float *layer_value_cache = kv_cache_manager_get_value_cache(&transformer->state.kv_manager, l);

	                // ===== Check if eviction is needed BEFORE copying =====
	                if (prompt_len <= target_budget) {
	                    // ===== Case 1: Prompt fits within budget, copy all tokens =====
	                    kv_memcpy(layer_key_cache, policy->temp_key_cache,
	                              (size_t)prompt_len * (size_t)kv_dim * sizeof(float));
	                    kv_memcpy(layer_value_cache, policy->temp_value_cache,
	                              (size_t)prompt_len * (size_t)kv_dim * sizeof(float));
	                    policy->tokens_in_use = prompt_len;
	                    policy->sequence_length = prompt_len;
	                    if (policy->token_positions) {
	                        int max_update = prompt_len;
	                        if (max_update > transformer->state.kv_manager.seq_len) {
	                            max_update = transformer->state.kv_manager.seq_len;
	                        }
	                        for (int i = 0; i < max_update; i++) {
	                            policy->token_positions[i] = i;
	                        }
	                    }

	                } else {
	                    // ===== Case 2: Prompt exceeds budget, greedy cluster-based selection =====

	                    int *tokens_to_keep = (int*)malloc(prompt_len * sizeof(int));
	                    int keep_count = 0;

	                    int protected_count = kv_cache_manager_prompt_protect_count(
	                        &transformer->state.kv_manager, prompt_len);
	                    if (target_budget < protected_count) target_budget = protected_count;
	                    if (target_budget > prompt_len) target_budget = prompt_len;

	                    uint8_t *protected_mask = (uint8_t*)calloc((size_t)prompt_len, sizeof(uint8_t));
	                    if (!tokens_to_keep || !protected_mask) {
	                        free(tokens_to_keep);
	                        free(protected_mask);
	                        fprintf(stderr, "[ERROR] Failed to allocate prompt selection buffers\n");
	                        exit(EXIT_FAILURE);
	                    }

	                    for (int i = 0; i < prompt_len; i++) {
	                        if (kv_cache_manager_is_prompt_protected(
	                                &transformer->state.kv_manager, i, prompt_len)) {
	                            protected_mask[i] = 1;
	                            tokens_to_keep[keep_count++] = i;
	                        }
	                    }

	                    // Step 2: Multi-dimensional token selection with refined clustering
	                    // *** KEY INNOVATION: Use attention + diversity + position scoring ***
	                    int num_clusters = policy->clustering->num_clusters;
	                    int remaining_budget = target_budget - keep_count;

	                    if (remaining_budget > 0 && num_clusters > 0) {
	                        // Initialize semantic KV configuration
	                        SemanticKVConfig semantic_config;
	                        semantic_kv_config_init(&semantic_config);

	                        // Temporary array for selected tokens (excluding sink and query)
	                        int *selected_from_clusters = (int*)malloc(remaining_budget * sizeof(int));

	                        // Call OPTIMIZED refined cluster selection with multi-dimensional scoring
	                        // Uses precomputed cluster stats + OpenMP parallelization + early layer fast path
	                        // Note: This function now only returns tokens from the clustered range
	                        int num_selected = semantic_kv_refined_cluster_selection_optimized(
	                            &transformer->state.kv_manager,
	                            l,  // layer index
	                            &semantic_config,
	                            remaining_budget,  // budget after sink and query tokens
	                            selected_from_clusters
	                        );

	                        // Add selected tokens to keep list (skip duplicates with sink/query)
	                        for (int i = 0; i < num_selected; i++) {
	                            int token_idx = selected_from_clusters[i];

	                            if (token_idx >= 0 && token_idx < prompt_len &&
	                                !protected_mask[token_idx] && keep_count < target_budget) {
	                                tokens_to_keep[keep_count++] = token_idx;
	                            }
	                        }

	                        free(selected_from_clusters);

	                        // fprintf(stderr, "[SemanticKV] Layer %d: Selected %d tokens (sink=%d, query=%d, from_clusters=%d)\n",
	                        //         l, keep_count, num_sink, num_query, num_selected);
	                    }

	                    // Step 2.5: Sort selected tokens by original position
	                    // CRITICAL: Maintain KV cache in chronological order (ascending original token index)
	                    // This is the foundation for all "recent/window/avgpool" assumptions.
	                    for (int i = 0; i < keep_count - 1; i++) {
	                        for (int j = i + 1; j < keep_count; j++) {
	                            if (tokens_to_keep[j] < tokens_to_keep[i]) {
	                                int tmp = tokens_to_keep[i];
	                                tokens_to_keep[i] = tokens_to_keep[j];
	                                tokens_to_keep[j] = tmp;
	                            }
	                        }
	                    }
	                    // Safety: deduplicate in case of unexpected overlaps
	                    int unique_count = 0;
	                    for (int i = 0; i < keep_count; i++) {
	                        if (i == 0 || tokens_to_keep[i] != tokens_to_keep[i - 1]) {
	                            tokens_to_keep[unique_count++] = tokens_to_keep[i];
	                        }
	                    }
	                    keep_count = unique_count;

	                    // Step 3: Copy selected tokens to final cache (ordered)
	                    for (int i = 0; i < keep_count; i++) {
	                        int token_idx = tokens_to_keep[i];
	                        kv_memcpy(layer_key_cache + (size_t)i * (size_t)kv_dim,
	                                  policy->temp_key_cache + (size_t)token_idx * (size_t)kv_dim,
	                                  (size_t)kv_dim * sizeof(float));
	                        kv_memcpy(layer_value_cache + (size_t)i * (size_t)kv_dim,
	                                  policy->temp_value_cache + (size_t)token_idx * (size_t)kv_dim,
	                                  (size_t)kv_dim * sizeof(float));
	                    }

	                    policy->tokens_in_use = keep_count;
	                    policy->sequence_length = keep_count;

	                    // Update token_positions: cache index -> original token position
	                    // Needed for correct age/recent-window semantics during decode.
	                    if (policy->token_positions) {
	                        int max_update = keep_count;
	                        if (max_update > transformer->state.kv_manager.seq_len) {
	                            max_update = transformer->state.kv_manager.seq_len;
	                        }
	                        for (int i = 0; i < max_update; i++) {
	                            policy->token_positions[i] = tokens_to_keep[i];
	                        }
	                    }

	                    free(tokens_to_keep);
	                    free(protected_mask);
	                }

	                policy->use_temp_buffer = 0;

	                // Free temp buffers
	                free(policy->temp_key_cache);
	                free(policy->temp_value_cache);
	                policy->temp_key_cache = NULL;
	                policy->temp_value_cache = NULL;
	            }

	            policy->prefill_completed = 1;
	        }

	        // NOTE: Keep prefill clustering state for decode-phase Hybrid Eviction.
	        // Cluster centers and mappings will be updated during decoding.

	        // ===== Decode temp_query_cache (DISABLED) =====
	        // Decode query caching is disabled because the current decode eviction path is
	        // kv_cache_manager_hybrid_eviction(), which does NOT read temp_query_cache.
	        // We still free the prefill query cache to save memory.
	        //
	        // IMPORTANT: If you later enable kv_cache_manager_single_layer_eviction() or
	        // kv_cache_manager_cluster_aware_eviction(), you must re-enable this block.
	        int window_size = transformer->state.kv_manager.config.window_size;
	        int dim = transformer->config.dim;
	        (void)window_size;
	        (void)dim;

	        for (int l = 0; l < transformer->config.n_layers; l++) {
	            LayerCachePolicy *policy = &transformer->state.kv_manager.policies[l];

	            // Free prefill query cache (was allocated with capacity 128)
	            if (policy->temp_query_cache) {
	                free(policy->temp_query_cache);
	            }

	            // Disable decode query cache allocation.
	            // policy->temp_query_cache = (float*)malloc(window_size * dim * sizeof(float));
	            // if (!policy->temp_query_cache) {
	            //     fprintf(stderr, "[ERROR] Failed to allocate temp_query_cache for layer %d\n", l);
	            //     exit(EXIT_FAILURE);
	            // }

	            // Ensure query cache is fully disabled for decode.
	            policy->temp_query_cache = NULL;
	            policy->query_cache_size = 0;
	            policy->query_cache_capacity = 0;
	            policy->query_cache_head = 0;

	            // fprintf(stderr, "[DecodeInit] Layer %d: Allocated temp_query_cache (window_size=%d, dim=%d)\n",
	            //         l, window_size, dim);
	        }

	        // ===== DISABLED: Initialize Incremental Clustering for Decode Phase =====
	        // Incremental clustering is disabled when using simple attention-based eviction
	        // It's only needed for cluster-aware eviction which is currently disabled
	        //
	        // #pragma omp parallel for schedule(static) default(shared) if(transformer->config.n_layers > 1)
	        // for (int l = 0; l < transformer->config.n_layers; l++) {
	        //     LayerCachePolicy *layer_policy = &transformer->state.kv_manager.policies[l];
	        //     int actual_cache_size = layer_policy->tokens_in_use;
	        //     semantic_pyramid_init_incremental_clustering(
	        //         &transformer->state.kv_manager, l, 64, 4, actual_cache_size);
	        // }

	        // Prefill ends; decode timing starts from here.
	        decode_start = time_in_ms();
	    }
            next = sample(sampler, logits);
	    decode_tokens++;
        }
        pos++;

        // data-dependent terminating condition: stop on BOS (=1) or EOS (=2)
        if (next == 1 || next == 2) { break; }

        if (pos >= num_prompt_tokens) {
            // print the token as string, decode it with the Tokenizer object
            char* piece = decode(tokenizer, token, next);
            safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
            fflush(stdout);
        }
        token = next;
    }
    printf("\n");

    // report achieved tok/s
    if (pos > num_prompt_tokens) {
        long end = time_in_ms();

        // Prefill phase timing: from prefill_start to decode_start
        long prefill_duration = decode_start - prefill_start;
        double prefill_tok_per_sec = (prefill_duration > 0) ?
                                     (prefill_tokens / (double)prefill_duration * 1000.0) : 0;

        // Decode phase timing: from decode_start to end
        // decode_tokens is the number of generated tokens
        long decode_duration = end - decode_start;
        double decode_tok_per_sec = (decode_duration > 0) ?
                                    (decode_tokens / (double)decode_duration * 1000.0) : 0;

        // Total timing
        long total_duration = end - prefill_start;
        double total_tok_per_sec = (total_duration > 0) ?
                                   ((pos - 1) / (double)total_duration * 1000.0) : 0;

	fprintf(stderr, "[Performance Report]\n");
	fprintf(stderr, "  Prefill: %ld ms, %d tokens, %.2f tok/s\n",
	        prefill_duration, prefill_tokens, prefill_tok_per_sec);
	fprintf(stderr, "  Decode:  %ld ms, %d tokens, %.2f tok/s\n",
	        decode_duration, decode_tokens, decode_tok_per_sec);
	fprintf(stderr, "  Total:   %ld ms, %d tokens, %.2f tok/s\n",
	        total_duration, pos - 1, total_tok_per_sec);
    }

    free(prompt_tokens);
    free(chat_prompt);
}

void read_stdin(const char* guide, char* buffer, size_t bufsize) {
    // read a line from stdin, up to but not including \n
    printf("%s", guide);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n') {
            buffer[len - 1] = '\0'; // strip newline
        }
    }
}

// ----------------------------------------------------------------------------
// chat loop
// I manually inspected the tokens for a few chat conversations compared to
// python reference and that seemed ok, but this was not thoroughly tested and
// is not safely implemented, it's more a proof of concept atm.

void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
          char *cli_user_prompt, char *cli_system_prompt, int steps) {

    // buffers for reading the system prompt and user prompt from stdin
    // you'll notice they are soomewhat haphazardly and unsafely set atm
    char system_prompt[512];
    char user_prompt[512];
    char rendered_prompt[1152];
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc(1152 * sizeof(int));
    int user_idx;
    int prompt_tokens_count = 0;  // Track total prompt tokens so far

    // start the main loop
    int8_t user_turn = 1; // user starts
    int next;        // will store the next token in the sequence
    int token;       // stores the current token to feed into the transformer
    int prev_token;
    int pos = 0;     // position in the sequence
    while (pos < steps) {

        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            // get the (optional) system prompt at position 0
            if (pos == 0) {
                // at position 0, the user can also contribute a system prompt
                if (cli_system_prompt == NULL) {
                    // system prompt was not passed in, attempt to get it from stdin
                    read_stdin("Enter system prompt (optional): ", system_prompt, sizeof(system_prompt));
                } else {
                    // system prompt was passed in, use it
                    strcpy(system_prompt, cli_system_prompt);
                }
            }
            // get the user prompt
            if (pos == 0 && cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                read_stdin("User: ", user_prompt, sizeof(user_prompt));
            }
            // render user/system prompts into the Llama 2 Chat schema
            if (pos == 0 && system_prompt[0] != '\0') {
                char system_template[] = "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]";
                sprintf(rendered_prompt, system_template, system_prompt, user_prompt);
            } else {
                char user_template[] = "[INST] %s [/INST]";
                sprintf(rendered_prompt, user_template, user_prompt);
            }
            // encode the rendered prompt into tokens
            encode(tokenizer, rendered_prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
            user_idx = 0; // reset the user index
            user_turn = 0;
            prompt_tokens_count = num_prompt_tokens;

            // Initialize KV cache manager with current prompt length
            kv_cache_manager_reset(&transformer->state.kv_manager, prompt_tokens_count);

            printf("Assistant: ");
        }

        // determine the token to pass into the transformer next
        if (user_idx < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[user_idx++];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }
        // EOS (=2) token ends the Assistant turn
        if (token == 2) { user_turn = 1; }

        // forward the transformer to get logits for the next token
        float* logits = forward(transformer, token, pos);
        next = sample(sampler, logits);
        pos++;

        if (user_idx >= num_prompt_tokens && next != 2) {
            // the Assistant is responding, so print its output
            char* piece = decode(tokenizer, token, next);
            safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
            fflush(stdout);
        }
        if (next == 2) { printf("\n"); }
    }
    printf("\n");
    free(prompt_tokens);
}


// ----------------------------------------------------------------------------
// CLI, include only if not testing
#ifndef TESTING

void error_usage() {
    fprintf(stderr, "Usage:   run <checkpoint> [options]\n");
    fprintf(stderr, "Example: run model.bin -n 256 -i \"Once upon a time\"\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -z <string> optional path to custom tokenizer\n");
    fprintf(stderr, "  -m <string> mode: generate|chat, default: generate\n");
    fprintf(stderr, "  -y <string> (optional) system prompt in chat mode\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {

    // default parameters
    char *checkpoint_path = NULL;  // e.g. out/model.bin
    char *tokenizer_path = "tokenizer.bin";
    float temperature = 1.0f;   // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;          // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int steps = 256;            // number of steps to run for
    char *prompt = NULL;        // prompt string
    unsigned long long rng_seed = 0; // seed rng with time by default
    char *mode = "generate";    // generate|chat
    char *system_prompt = NULL; // the (optional) system prompt to use in chat mode

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        // do some basic validation
        if (i + 1 >= argc) { error_usage(); } // must have arg after flag
        if (argv[i][0] != '-') { error_usage(); } // must start with dash
        if (strlen(argv[i]) != 2) { error_usage(); } // must be -x (one dash, one letter)
        // read in the args
        if (argv[i][1] == 't') { temperature = atof(argv[i + 1]); }
        else if (argv[i][1] == 'p') { topp = atof(argv[i + 1]); }
        else if (argv[i][1] == 's') { rng_seed = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'n') { steps = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'i') { prompt = argv[i + 1]; }
        else if (argv[i][1] == 'z') { tokenizer_path = argv[i + 1]; }
        else if (argv[i][1] == 'm') { mode = argv[i + 1]; }
        else if (argv[i][1] == 'y') { system_prompt = argv[i + 1]; }
        else { error_usage(); }
    }

    // parameter validation/overrides
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    if (temperature < 0.0) temperature = 0.0;
    if (topp < 0.0 || 1.0 < topp) topp = 0.9;
    if (steps < 0) steps = 0;

    // build the Transformer via the model .bin file
    Transformer transformer;
    build_transformer(&transformer, checkpoint_path);
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len; // override to ~max length

    // build the Tokenizer via the tokenizer .bin file
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);

    // build the Sampler
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);

    // run!
    if (strcmp(mode, "generate") == 0) {
        generate(&transformer, &tokenizer, &sampler, prompt, steps);
    } else if (strcmp(mode, "chat") == 0) {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        error_usage();
    }

    // memory and file handles cleanup
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
#endif
