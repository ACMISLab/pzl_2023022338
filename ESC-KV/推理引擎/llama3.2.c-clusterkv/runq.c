/* Inference for Llama-2 Transformer model in pure C, int8 quantized forward pass. */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#include <pcre.h> // for regex splits in tokenizer
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif
#include "kv_cache_manager.h"
#include "clusterkv_ops.h"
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
    int head_size = p->dim / p->n_heads;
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
    s->kv_manager.seq_len = p->seq_len;
    s->kv_manager.head_size = head_size;
    // Default H2O budgets (RealDrop); can be overridden via CLI flags in main()
    s->kv_manager.config.hh_size = 64;
    s->kv_manager.config.recent_size = 64;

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

// ----------------------------------------------------------------------------
// Quantization functions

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

void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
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

void softmax(float* x, int size) {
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

void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    // inputs to this function are both quantized

    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {

        float val = 0.0f;
        int32_t ival = 0;
        int in = i * n;

        // do the matmul in groups of GS
        int j;
        for (j = 0; j <= n - GS; j += GS) {
            for (int k = 0; k < GS; k++) {
                ival += ((int32_t) x->q[j + k]) * ((int32_t) w->q[in + j + k]);
            }
            val += ((float) ival) * w->s[(in + j) / GS] * x->s[j / GS];
            ival = 0;
        }

        xout[i] = val;
    }
}

float* forward(Transformer* transformer, int token, int pos, int do_kv_evict, int num_prompt_tokens) {

    // Safety check: ensure KV cache manager is initialized
    if (!transformer->state.kv_manager.is_initialized) {
        fprintf(stderr, "Error: KV cache manager not initialized. Call generate() first.\n");
        exit(EXIT_FAILURE);
    }

    // Determine if this is the last prompt token (used for ClusterKV prefill clustering)
    int is_last_prompt_token = (pos == num_prompt_tokens - 1);
    int is_decode_phase = (pos >= num_prompt_tokens);

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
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
            float freq = 1.0f / powf(500000.0f, head_dim / (float)head_size);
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

        // Get layer cache based on the active strategy (ClusterKV or H2O)
        int cache_pos = 0;
        H2OLayerCache *layer_cache = NULL;
        ClusterKVLayerCache *ckv_layer = NULL;

        if (s->kv_manager.use_clusterkv) {
            // ClusterKV: use ClusterKV layer cache to track tokens
            ckv_layer = kv_cache_manager_get_clusterkv_layer(&s->kv_manager, l);
            if (!ckv_layer) {
                fprintf(stderr, "Error: Failed to get ClusterKV layer %d\n", l);
                exit(EXIT_FAILURE);
            }
            cache_pos = ckv_layer->tokens_in_use;
        } else {
            // H2O: use H2O layer cache to track tokens
            layer_cache = kv_cache_manager_get_layer(&s->kv_manager, l);
            if (!layer_cache) {
                fprintf(stderr, "Error: Failed to get H2O layer %d\n", l);
                exit(EXIT_FAILURE);
            }
            cache_pos = layer_cache->tokens_in_use;
        }

        if (cache_pos >= s->kv_manager.allocated_capacity) {
            fprintf(stderr,
                    "Error: KV cache overflow at layer %d (pos=%d, cap=%d)\n",
                    l, cache_pos, s->kv_manager.allocated_capacity);
            exit(EXIT_FAILURE);
        }

        // Store current token's K and V before attention so it can attend to itself.
        // Note: model computes K/V for n_kv_heads; we expand to per-query-head storage.
        int h_store;
        #pragma omp parallel for private(h_store)
        for (h_store = 0; h_store < p->n_heads; h_store++) {
            float *k_dst = kv_cache_manager_get_key_cache(&s->kv_manager, l, h_store)
                         + (size_t)cache_pos * (size_t)head_size;
            float *v_dst = kv_cache_manager_get_value_cache(&s->kv_manager, l, h_store)
                         + (size_t)cache_pos * (size_t)head_size;
            float *k_src = s->k + (h_store / kv_mul) * head_size;
            float *v_src = s->v + (h_store / kv_mul) * head_size;
            memcpy(k_dst, k_src, (size_t)head_size * sizeof(float));
            memcpy(v_dst, v_src, (size_t)head_size * sizeof(float));
        }

        // Update token count based on active strategy
        if (s->kv_manager.use_clusterkv) {
            ckv_layer->tokens_in_use++;
        } else {
            layer_cache->tokens_in_use++;
        }

        // ClusterKV: Build clusters if enabled
        if (s->kv_manager.use_clusterkv && l >= 2) {
            if (ckv_layer) {

                // Prefill phase: build clusters once at the last prompt token
                // IMPORTANT: is_last_prompt_token is determined by comparing pos with num_prompt_tokens,
                // NOT with allocated_capacity (which is the model's max sequence length)
                if (is_last_prompt_token) {
                    // Build clusters for keys after sink tokens
                    int sink = s->kv_manager.config_clusterkv.sink;
                    int total_tokens = ckv_layer->tokens_in_use;

                    // Only cluster if we have more tokens than sink
                    if (total_tokens > sink) {
                        int cluster_seq_len = total_tokens - sink;

                        // Gather keys from all heads and reorganize into [seq_len][n_heads][head_size] format
                        // The KV cache is stored as [layer][head][seq_len][head_size],
                        // but clustering expects [seq_len][head][head_size]
                        float *reorganized_keys = (float *)malloc(
                            (size_t)cluster_seq_len * (size_t)p->n_heads * (size_t)head_size * sizeof(float));

                        if (reorganized_keys) {
                            // Copy keys from cache, reorganizing layout
                            int reorganization_error = 0;
                            for (int t = 0; t < cluster_seq_len && !reorganization_error; t++) {
                                for (int h = 0; h < p->n_heads && !reorganization_error; h++) {
                                    float *src_key = kv_cache_manager_get_key_cache(&s->kv_manager, l, h);
                                    if (!src_key) {
                                        fprintf(stderr, "[ClusterKV] ERROR: Failed to get key cache for layer %d, head %d\n", l, h);
                                        reorganization_error = 1;
                                        break;
                                    }
                                    src_key += (size_t)(sink + t) * (size_t)head_size;
                                    float *dst_key = reorganized_keys
                                                   + ((size_t)t * (size_t)p->n_heads + (size_t)h) * (size_t)head_size;
                                    memcpy(dst_key, src_key, (size_t)head_size * sizeof(float));
                                }
                            }

                            if (!reorganization_error) {
                                clusterkv_build_clusters(
                                    &s->kv_manager, l,
                                    reorganized_keys,  // Reorganized keys in expected format
                                    cluster_seq_len,   // Number of keys to cluster
                                    sink,              // key_offset (global position in cache)
                                    s->kv_manager.config_clusterkv.prefill_nlist,
                                    s->kv_manager.config_clusterkv.niter);
                            } else {
                                // Silently skip clustering on key cache error
                            }

                            free(reorganized_keys);
                        } else {
                            fprintf(stderr, "[ClusterKV] Failed to allocate memory for key reorganization\n");
                        }
                    }
                }

                // Decode phase: update clusters periodically (every 'window' tokens)
                if (is_decode_phase) {
                    int generated_tokens = pos - num_prompt_tokens;
                    int window = s->kv_manager.config_clusterkv.window;

                    // Check if it's time to update clusters (every window tokens)
                    if (window > 0 && generated_tokens > 0 && generated_tokens % window == 0) {
                        int total_tokens = ckv_layer->tokens_in_use;

                        // Get the last 'window' tokens (sliding window)
                        int window_start = (total_tokens > window) ? (total_tokens - window) : 0;
                        int window_keys_count = total_tokens - window_start;

                        // Gather keys from all heads and reorganize into [seq_len][n_heads][head_size] format
                        float *reorganized_window_keys = (float *)malloc(
                            (size_t)window_keys_count * (size_t)p->n_heads * (size_t)head_size * sizeof(float));

                        if (reorganized_window_keys) {
                            // Copy keys from cache, reorganizing layout
                            int reorganization_error = 0;
                            for (int t = 0; t < window_keys_count && !reorganization_error; t++) {
                                for (int h = 0; h < p->n_heads && !reorganization_error; h++) {
                                    float *src_key = kv_cache_manager_get_key_cache(&s->kv_manager, l, h);
                                    if (!src_key) {
                                        fprintf(stderr, "[ClusterKV] ERROR: Failed to get key cache for layer %d, head %d in decode window\n", l, h);
                                        reorganization_error = 1;
                                        break;
                                    }
                                    src_key += (size_t)(window_start + t) * (size_t)head_size;
                                    float *dst_key = reorganized_window_keys
                                                   + ((size_t)t * (size_t)p->n_heads + (size_t)h) * (size_t)head_size;
                                    memcpy(dst_key, src_key, (size_t)head_size * sizeof(float));
                                }
                            }

                            if (!reorganization_error) {
                                // Build clusters for the window tokens (incremental update)
                                clusterkv_build_clusters(
                                    &s->kv_manager, l,
                                    reorganized_window_keys,
                                    window_keys_count,
                                    window_start,  // key_offset (global position in cache)
                                    s->kv_manager.config_clusterkv.window_nlist,
                                    s->kv_manager.config_clusterkv.niter);
                            } else {
                                // Silently skip window clustering on key cache error
                            }

                            free(reorganized_window_keys);
                        } else {
                            fprintf(stderr, "[ClusterKV] Failed to allocate memory for window key reorganization\n");
                        }
                    }
                }
            }
        }

        // Get current token count for attention calculation (unified for both strategies)
        int current_tokens = s->kv_manager.use_clusterkv ? ckv_layer->tokens_in_use : layer_cache->tokens_in_use;
        int max_att_pos = current_tokens - 1;

        // Precompute ClusterKV sparse attention decision for this layer/position.
        int use_sparse_attention = 0;
        int token_budget = 0;
        int sink = 0;
        int window = 0;
        int window_size = 0;
        int window_start = 0;
        int selected_cap = 0;
        int *selected_workspace = NULL;
        if (s->kv_manager.use_clusterkv && l >= 2 && is_decode_phase && ckv_layer && ckv_layer->num_clusters > 0) {
            token_budget = s->kv_manager.config_clusterkv.token_budget;
            sink = s->kv_manager.config_clusterkv.sink;
            window = s->kv_manager.config_clusterkv.window;

            int infer_token_budget = sink + token_budget;  // Minimum budget before enabling estimation
            int need_estimate = (max_att_pos + 1 >= infer_token_budget);  // +1 because max_att_pos is 0-indexed

            if (token_budget > 0 && need_estimate) {
                // Update token selection once per layer based on current query (avoid OpenMP race).
                clusterkv_update_sel_indices(&s->kv_manager, l, s->q);

                window_size = (max_att_pos < window) ? (max_att_pos + 1) : window;
                window_start = max_att_pos + 1 - window_size;

                selected_cap = sink + token_budget + window_size;
                if (selected_cap > p->seq_len) selected_cap = p->seq_len;
                if (selected_cap < 1) selected_cap = 1;

                selected_workspace = (int *)malloc((size_t)p->n_heads * (size_t)selected_cap * sizeof(int));
                use_sparse_attention = (selected_workspace != NULL);
            }
        }

        // Multi-head attention computation
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < p->n_heads; h++) {
            float* q = s->q + h * head_size;
            float* att = s->att + h * p->seq_len;
            float* k_cache = kv_cache_manager_get_key_cache(&s->kv_manager, l, h);
            float* v_cache = kv_cache_manager_get_value_cache(&s->kv_manager, l, h);
            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));

            // Choose between ClusterKV sparse attention or full attention
            // Sparse attention conditions:
            // 1. ClusterKV is enabled
            // 2. Layer >= 2 (first two layers use full attention)
            // 3. In decode phase (prefill uses full attention)
            // 4. Clusters have been built
            // 5. Cache is large enough to warrant estimation
            if (use_sparse_attention) {
                // ClusterKV sparse attention
                // Gather selected tokens: [sink | cluster_selected (excluding window) | window]
                int *selected = selected_workspace + (size_t)h * (size_t)selected_cap;
                int num_selected = 0;

                // Add sink tokens
                for (int i = 0; i < sink && num_selected < selected_cap; i++) {
                    selected[num_selected++] = i;
                }

                // Add cluster-selected tokens
                int cluster_count = ckv_layer->neigh_c_size[h];
                for (int i = 0; i < cluster_count && num_selected < selected_cap; i++) {
                    int token_idx = ckv_layer->sel_token_indices[h * token_budget + i];
                    // Exclude sink and the explicit recent window to avoid duplicates and preserve locality.
                    if (token_idx >= sink && token_idx < window_start && token_idx <= max_att_pos) {
                        selected[num_selected++] = token_idx;
                    }
                }

                // Add window tokens
                int window_token_start = (window_start < sink) ? sink : window_start;
                for (int i = window_token_start; i <= max_att_pos && num_selected < selected_cap; i++) {
                    selected[num_selected++] = i;
                }

                // Compute attention only on selected tokens
                for (int i = 0; i < num_selected; i++) {
                    int t = selected[i];
                    float* k = k_cache + (size_t)t * (size_t)head_size;
                    float score = 0.0f;
                    for (int j = 0; j < head_size; j++) {
                        score += q[j] * k[j];
                    }
                    score /= sqrtf(head_size);
                    att[i] = score;
                }

                softmax(att, num_selected);

                // Weighted sum over selected values
                for (int i = 0; i < num_selected; i++) {
                    int t = selected[i];
                    float* v = v_cache + (size_t)t * (size_t)head_size;
                    float a = att[i];
                    for (int j = 0; j < head_size; j++) {
                        xb[j] += a * v[j];
                    }
                }
            } else {
                // Full attention (H2O path or prefill)
                for (int t = 0; t <= max_att_pos; t++) {
                    float* k = k_cache + (size_t)t * (size_t)head_size;
                    float score = 0.0f;
                    for (int i = 0; i < head_size; i++) {
                        score += q[i] * k[i];
                    }
                    score /= sqrtf(head_size);
                    att[t] = score;
                }

                softmax(att, max_att_pos + 1);

                // Per-head score update for H2O
                if (!s->kv_manager.use_clusterkv) {
                    kv_cache_manager_update_h2o_scores(
                        &s->kv_manager, l, h, att, max_att_pos + 1, 1);
                }

                for (int t = 0; t <= max_att_pos; t++) {
                    float* v = v_cache + (size_t)t * (size_t)head_size;
                    float a = att[t];
                    for (int i = 0; i < head_size; i++) {
                        xb[i] += a * v[i];
                    }
                }
            }
        }

        free(selected_workspace);

        // H2O RealDrop: eviction is deferred during prefill to match one-shot prefill semantics.
        // Note: ClusterKV does NOT evict tokens, it uses logical selection instead.
        // H2O eviction is only applied when using H2O strategy, not ClusterKV.
        if (do_kv_evict && !s->kv_manager.use_clusterkv) {
            kv_cache_manager_apply_h2o(&s->kv_manager, l);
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
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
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

    // add optional BOS (=128000) token, if desired
    if (bos) tokens[(*n_tokens)++] = 128000;

    // regex to force splits from the Meta Llama 3 repo (https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py): 
    const char* normal_regex = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
    // regex for special tokens ex. <|eot_id|>, <|start_header_id|> etc
    // in the tiktoken code its just all of the specail tokens "or"ed together (https://github.com/openai/tiktoken/blob/main/src/lib.rs#L441)
    // TODO: add this in tokenizer export
    const char *special_regex = "<\\|begin_of_text\\|>|<\\|end_of_text\\|>|<\\|start_header_id\\|>|<\\|end_header_id\\|>|<\\|eot_id\\|>|<\\|reserved_special_token_([0-9]|[1-9][0-9]|1[0-9][0-9]|2[0-4][0-9]|250)\\|>";

    const char *error;
    int erroffset;
    pcre *re_special = pcre_compile(special_regex, 0, &error, &erroffset, NULL);
    pcre *re_normal = pcre_compile(normal_regex, PCRE_UTF8 | PCRE_UCP | PCRE_CASELESS, &error, &erroffset, NULL);

    if (re_special == NULL || re_normal == NULL) {
        fprintf(stderr, "Failed to compile regex: %s\n", error);
        exit(EXIT_FAILURE);
    }

    size_t idx = 0;
    size_t text_len = strlen(text);

    // inspired from the tiktoken code: https://github.com/openai/tiktoken/blob/main/src/lib.rs#L216
    while (idx < text_len) {
        int ovector[512];
        int special_match = pcre_exec(re_special, NULL, text + idx, text_len - idx, 0, 0, ovector, 512);
        int special_match_len = ovector[1] - ovector[0];

        size_t end = (special_match >= 0) ? idx + ovector[0] : text_len;

        // proces the tokens up to the start of the next special token, or end if there is none
        while (idx < end) {
            int normal_match = pcre_exec(re_normal, NULL, text + idx, end - idx, 0, 0, ovector, 512);
            if (normal_match < 0) break;

            size_t normal_match_len = ovector[1] - ovector[0];
            char matched_str[normal_match_len+1];
            strncpy(matched_str, text + idx, normal_match_len);
            matched_str[normal_match_len] = '\0';

            int token_id = str_lookup(matched_str, t->sorted_vocab, t->vocab_size);

            // if the split already forms a token, dont run BPE and just use it
            if (token_id != -1) {
                tokens[(*n_tokens)++] = token_id;
            } else {
                // BPE
                int split_tokens[1024];
                int split_n_tokens = 0;
                char* sequence = matched_str;

                strcpy(str_buffer, sequence);

                // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
                // Code point ↔ UTF-8 conversion
                // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
                // U+0000	U+007F	    0xxxxxxx
                // U+0080	U+07FF	    110xxxxx	10xxxxxx
                // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
                // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx
                // process the raw (UTF-8) byte sequence of the input string
                size_t str_len = 0;
                for (char *c = sequence; *c != '\0'; c++) {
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
                        split_tokens[split_n_tokens++] = id;
                    } else {
                        // byte_fallback encoding: just encode each byte as a token
                        for (int j=0; j < str_len; j++) {
                            split_tokens[split_n_tokens++] = (unsigned char)str_buffer[j];
                        }
                    }
                    str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
                }

                // merge the best consecutive pair each iteration, according the scores in vocab_scores
                while (1) {
                    float best_score = 1e10;
                    int best_id = -1;
                    int best_idx = -1;

                    for (int j = 0; j < split_n_tokens - 1; j++) {
                        // check if we can merge the pair (tokens[i], tokens[i+1])
                        sprintf(str_buffer, "%s%s", t->vocab[split_tokens[j]], t->vocab[split_tokens[j + 1]]);
                        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

                        if (id != -1 && t->vocab_scores[id] < best_score) {
                            // this merge pair exists in vocab! record its score and position
                            best_score = t->vocab_scores[id];
                            best_id = id;
                            best_idx = j;
                        }
                    }

                    if (best_idx == -1) {
                        break; // we couldn't find any more pairs to merge, so we're done
                    }

                    // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
                    split_tokens[best_idx] = best_id;
                    // delete token at position best_idx+1, shift the entire sequence back 1
                    for (int j = best_idx + 1; j < split_n_tokens - 1; j++) {
                        split_tokens[j] = split_tokens[j + 1];
                    }
                    split_n_tokens--; // token length decreased
                }

                // add the tokens from this split to the output tokens sequence
                for (int j = 0; j < split_n_tokens; j++) {
                    tokens[(*n_tokens)++] = split_tokens[j];
                }
            }
            // move position past this matched sequence
            idx += normal_match_len;
        }

        // now add the special token if one was found
        if (special_match >= 0) {
            char matched_str[special_match_len + 1];
            strncpy(matched_str, text + idx, special_match_len);
            matched_str[special_match_len] = '\0';

            int special_token_id = str_lookup(matched_str, t->sorted_vocab, t->vocab_size);
            if (special_token_id != -1) {
                tokens[(*n_tokens)++] = special_token_id;
            }

            idx += special_match_len;
        }
    }

    // add optional EOS (=128001) token, if desired
    if (eos) tokens[(*n_tokens)++] = 128001;

    free(str_buffer);
    pcre_free(re_special);
    pcre_free(re_normal);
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
    "You are a helpful, honest, and precise assistant. Please answer the question based on the context.";

static char* build_chat_prompt(const char* system_prompt, const char* user_prompt) {
    if (!system_prompt) system_prompt = DEFAULT_SYSTEM_PROMPT;
    if (!user_prompt) user_prompt = "";
    const char* tmpl = "<|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|> ";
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
    steps = steps + num_prompt_tokens;

    // Lazy initialization: Initialize KV cache manager (ClusterKV or H2O)
    // Set to 1 to use ClusterKV, 0 to use H2O
    int use_clusterkv = 1;

    if (!transformer->state.kv_manager.is_initialized) {
        // First time initialization
        if (use_clusterkv) {
            // Initialize ClusterKV
            // Optimized parameters: prefill_nlist reduced from 256 to 64, niter from 20 to 5
            // Expected speedup: ~16x faster clustering
            kv_cache_manager_init_clusterkv(
                &transformer->state.kv_manager,
                transformer->config.n_layers,
                transformer->config.n_heads,
                transformer->config.seq_len,
                transformer->config.dim / transformer->config.n_heads,  // head_size
                16,      // sink
                64,      // prefill_nlist (optimized: was 256)
                5,       // niter (optimized: was 20)
                944,     // token_budget
                64,     // window
                8,       // window_nlist
                0        // offload
            );
        } else {
            // Initialize H2O
            kv_cache_manager_init(
                &transformer->state.kv_manager,
                transformer->config.n_layers,
                transformer->config.n_heads,
                transformer->config.seq_len,
                transformer->config.dim / transformer->config.n_heads,
                num_prompt_tokens
            );
        }
        transformer->state.kv_manager.is_initialized = 1;
    } else {
        // Already initialized from previous generate() call, reinitialize with new prompt length
        if (use_clusterkv) {
            kv_cache_manager_free_clusterkv(&transformer->state.kv_manager);
            // Optimized parameters: prefill_nlist reduced from 256 to 64, niter from 20 to 5
            kv_cache_manager_init_clusterkv(
                &transformer->state.kv_manager,
                transformer->config.n_layers,
                transformer->config.n_heads,
                transformer->config.seq_len,
                transformer->config.dim / transformer->config.n_heads,
                16,      // sink
                64,      // prefill_nlist (optimized: was 256)
                5,       // niter (optimized: was 20)
                944,     // token_budget
                64,     // window
                8,       // window_nlist
                0        // offload
            );
        } else {
            kv_cache_manager_free(&transformer->state.kv_manager);
            kv_cache_manager_init(
                &transformer->state.kv_manager,
                transformer->config.n_layers,
                transformer->config.n_heads,
                transformer->config.seq_len,
                transformer->config.dim / transformer->config.n_heads,
                num_prompt_tokens
            );
        }
        transformer->state.kv_manager.is_initialized = 1;
    }

    // Reset for prefill phase
    if (use_clusterkv) {
        kv_cache_manager_reset_clusterkv(&transformer->state.kv_manager);
    } else {
        kv_cache_manager_reset(&transformer->state.kv_manager);
    }

    // After prefill finishes (last prompt token), shrink KV buffers back to decode capacity.
    int prefill_shrunk = 0;
    int decode_capacity = transformer->state.kv_manager.seq_len;  // Default to max
    if (!use_clusterkv && transformer->state.kv_manager.config.cache_size > 0) {
        // For H2O, calculate decode capacity based on cache_size
        decode_capacity = (transformer->state.kv_manager.config.cache_size < transformer->state.kv_manager.seq_len)
                          ? (transformer->state.kv_manager.config.cache_size + 1)
                          : transformer->state.kv_manager.seq_len;
    } else if (use_clusterkv) {
        // For ClusterKV, decode capacity is sink + token_budget + window
        decode_capacity = transformer->state.kv_manager.config_clusterkv.sink +
                         transformer->state.kv_manager.config_clusterkv.token_budget +
                         transformer->state.kv_manager.config_clusterkv.window;
    }

    // start the main loop
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence

    while (pos < steps) {

        // forward the transformer to get logits for the next token
        int is_prompt = (pos < num_prompt_tokens);
        int is_last_prompt = (pos == num_prompt_tokens - 1);
        int do_kv_evict = (!is_prompt) || is_last_prompt;
        float* logits = forward(transformer, token, pos, do_kv_evict, num_prompt_tokens);

        // Prefill is complete after the last prompt token; at this point eviction has run once.
        // Note: ClusterKV does NOT resize cache (it keeps all tokens), only H2O resizes.
        if (!prefill_shrunk && is_last_prompt) {
            if (!transformer->state.kv_manager.use_clusterkv) {
                kv_cache_manager_resize(&transformer->state.kv_manager, decode_capacity);
            }
            prefill_shrunk = 1;
        }

        // advance the state state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
	    prefill_tokens++;
        } else {
            // otherwise sample the next token from the logits
        if (is_prefill_phase){
	        is_prefill_phase = 0;

            // Prefill phase completed
	        // 第一个新 token 生成完成，prefill 结束，decode 开始计时
	        decode_start = time_in_ms();
	    }
            next = sample(sampler, logits);
	    decode_tokens++;
        }
        pos++;

        // data-dependent terminating condition: stop on <|eot_id|> (=128009) for Llama 3
        // CRITICAL: Only check termination for GENERATED tokens (decode phase), not prompt tokens!
        // Chat prompts contain <|eot_id|> as part of the format, we must not terminate on those.
        if (pos >= num_prompt_tokens && (next == 128009 || next == 128001)) {
            break;
        }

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

            // Initialize KV cache manager with prefill capacity = prompt length for this turn
            kv_cache_manager_free(&transformer->state.kv_manager);
            kv_cache_manager_init(
                &transformer->state.kv_manager,
                transformer->state.kv_manager.n_layers,
                transformer->state.kv_manager.n_heads,
                transformer->state.kv_manager.seq_len,
                transformer->state.kv_manager.head_size,
                num_prompt_tokens
            );
            transformer->state.kv_manager.is_initialized = 1;
            kv_cache_manager_reset(&transformer->state.kv_manager);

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
        int is_prompt_token = (user_idx <= num_prompt_tokens);
        int is_last_prompt_token = is_prompt_token && (user_idx == num_prompt_tokens);
        int do_kv_evict = (!is_prompt_token) || is_last_prompt_token;
        float* logits = forward(transformer, token, pos, do_kv_evict, num_prompt_tokens);

        // After prompt ingestion finishes for this turn, shrink to decode capacity.
        if (is_last_prompt_token) {
            // ClusterKV does NOT resize cache (it keeps all tokens), only H2O resizes.
            if (!transformer->state.kv_manager.use_clusterkv) {
                int decode_capacity = (transformer->state.kv_manager.config.cache_size < transformer->state.kv_manager.seq_len)
                                          ? (transformer->state.kv_manager.config.cache_size + 1)
                                          : transformer->state.kv_manager.seq_len;
                kv_cache_manager_resize(&transformer->state.kv_manager, decode_capacity);
            }
        }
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
    fprintf(stderr, "  -H <int>    H2O heavy-hitter size (tokens), default 4\n");
    fprintf(stderr, "  -R <int>    H2O recent size (tokens), default 512\n");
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
    int h2o_hh_size = 64;
    int h2o_recent_size = 64;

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
        else if (argv[i][1] == 'H') { h2o_hh_size = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'R') { h2o_recent_size = atoi(argv[i + 1]); }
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

    // Apply H2O budgets (used by kv_cache_manager_init in generate())
    transformer.state.kv_manager.config.hh_size = h2o_hh_size;
    transformer.state.kv_manager.config.recent_size = h2o_recent_size;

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
