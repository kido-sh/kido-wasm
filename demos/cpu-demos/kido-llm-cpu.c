/*
 * kido-llm-cpu: Pure-CPU multi-core ARM64 NEON Q8_0 LLaMA-2 inference engine.
 *
 * Runs a 15M-parameter TinyStories Transformer purely on ARM64 CPU cores using
 * POSIX pthreads and ARMv8.0-A AdvSIMD (NEON) int8->int32 dot products with
 * zero external dependencies.
 *
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ansi_fb.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define KIDO_LLM_NEON 1
#else
#define KIDO_LLM_NEON 0
#endif

typedef struct {
    char magic[4];
    int32_t version;
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
    int32_t shared_cls;
    int32_t group_size;
} q80_header_t;

typedef struct {
    const int8_t *q;
    const float *s;
} qtensor_t;

typedef struct {
    q80_header_t cfg;
    const float *rms_att;
    const float *rms_ffn;
    const float *rms_final;
    qtensor_t tok_emb;
    qtensor_t wq;
    qtensor_t wk;
    qtensor_t wv;
    qtensor_t wo;
    qtensor_t w1;
    qtensor_t w2;
    qtensor_t w3;
    qtensor_t wcls;
    float *tok_emb_f32; /* dequantized embedding table for fast lookup */
    void *mmap_ptr;
    size_t mmap_len;
} llm_weights_t;

typedef struct {
    int8_t *q;
    float *s;
} qvec_t;

typedef struct {
    float *x;
    float *xb;
    float *xb2;
    float *hb;
    float *hb2;
    qvec_t xq;
    qvec_t hq;
    float *q;
    float *att;
    float *logits;
    float *key_cache;
    float *value_cache;
} llm_state_t;

/* Persistent lock-free fast-path pthread pool for parallel matvec */
typedef struct {
    _Atomic int arrived;
    _Atomic int generation;
    _Atomic int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
} llm_barrier_t;

static void lbar_init(llm_barrier_t *b, int count) {
    atomic_init(&b->arrived, 0);
    atomic_init(&b->generation, 0);
    atomic_init(&b->sleepers, 0);
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
}

static void lbar_destroy(llm_barrier_t *b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
}

static void lbar_wait(llm_barrier_t *b) {
    if (b->count <= 1) return;
    int gen = atomic_load_explicit(&b->generation, memory_order_acquire);
    if (atomic_fetch_add_explicit(&b->arrived, 1, memory_order_acq_rel) + 1 == b->count) {
        atomic_store_explicit(&b->arrived, 0, memory_order_relaxed);
        atomic_store_explicit(&b->generation, gen + 1, memory_order_seq_cst);
        if (atomic_load_explicit(&b->sleepers, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&b->mu);
            pthread_cond_broadcast(&b->cv);
            pthread_mutex_unlock(&b->mu);
        }
        return;
    }
    for (int spin = 0; spin < 131072; spin++) {
        if (atomic_load_explicit(&b->generation, memory_order_acquire) != gen) return;
    }
    atomic_fetch_add_explicit(&b->sleepers, 1, memory_order_seq_cst);
    pthread_mutex_lock(&b->mu);
    while (atomic_load_explicit(&b->generation, memory_order_seq_cst) == gen) {
        pthread_cond_wait(&b->cv, &b->mu);
    }
    pthread_mutex_unlock(&b->mu);
    atomic_fetch_sub_explicit(&b->sleepers, 1, memory_order_seq_cst);
}

typedef struct {
    float *out;
    const qvec_t *x;
    const int8_t *wq;
    const float *ws;
    int n;
    int d;
    int gs;
    int nthreads;
    int stop;
    llm_barrier_t bar_start;
    llm_barrier_t bar_done;
} matvec_pool_t;

typedef struct {
    matvec_pool_t *pool;
    int tid;
} mv_arg_t;

static inline int32_t dot_i8_32(const int8_t *a, const int8_t *b) {
#if KIDO_LLM_NEON
    /* Pure ARMv8.0-A NEON (no SDOT required): 2x16 bytes -> exact int32 sum */
    int8x16_t va0 = vld1q_s8(a);
    int8x16_t vb0 = vld1q_s8(b);
    int8x16_t va1 = vld1q_s8(a + 16);
    int8x16_t vb1 = vld1q_s8(b + 16);
    int16x8_t p0 = vmull_s8(vget_low_s8(va0), vget_low_s8(vb0));
    int16x8_t p1 = vmull_s8(vget_high_s8(va0), vget_high_s8(vb0));
    int16x8_t p2 = vmull_s8(vget_low_s8(va1), vget_low_s8(vb1));
    int16x8_t p3 = vmull_s8(vget_high_s8(va1), vget_high_s8(vb1));
    int32x4_t acc = vpaddlq_s16(p0);
    acc = vpadalq_s16(acc, p1);
    acc = vpadalq_s16(acc, p2);
    acc = vpadalq_s16(acc, p3);
    return vaddvq_s32(acc);
#else
    int32_t s = 0;
    for (int j = 0; j < 32; j++) s += (int32_t)a[j] * (int32_t)b[j];
    return s;
#endif
}

static void matvec_slice(const matvec_pool_t *p, int tid) {
    int i0 = (p->d * tid) / p->nthreads;
    int i1 = (p->d * (tid + 1)) / p->nthreads;
    const int n = p->n;
    const int gs = p->gs;
    const int groups = n / gs;
    const int8_t *xq = p->x->q;
    const float *xs = p->x->s;

    for (int i = i0; i < i1; i++) {
        float val = 0.0f;
        const int8_t *wrow = p->wq + (size_t)i * (size_t)n;
        const float *srow = p->ws + (size_t)i * (size_t)groups;
        for (int g = 0; g < groups; g++) {
            int32_t ival = dot_i8_32(xq + g * 32, wrow + g * 32);
            val += (float)ival * xs[g] * srow[g];
        }
        p->out[i] = val;
    }
}

static void *mv_worker_main(void *arg) {
    mv_arg_t *a = (mv_arg_t *)arg;
    matvec_pool_t *p = a->pool;
    for (;;) {
        lbar_wait(&p->bar_start);
        if (p->stop) break;
        matvec_slice(p, a->tid);
        lbar_wait(&p->bar_done);
    }
    return NULL;
}

static void matvec_run(matvec_pool_t *p, float *out, const qvec_t *x,
                       const int8_t *wq, const float *ws, int n, int d, int gs) {
    p->out = out;
    p->x = x;
    p->wq = wq;
    p->ws = ws;
    p->n = n;
    p->d = d;
    p->gs = gs;
    if (p->nthreads <= 1 || (int64_t)n * (int64_t)d < 200000) {
        /* Run small projections inline to avoid cross-core barrier overhead. */
        int saved = p->nthreads;
        p->nthreads = 1;
        matvec_slice(p, 0);
        p->nthreads = saved;
        return;
    }
    lbar_wait(&p->bar_start);
    matvec_slice(p, 0);
    lbar_wait(&p->bar_done);
}

static void quantize_vec(qvec_t *qx, const float *x, int n, int gs) {
    int groups = n / gs;
    for (int g = 0; g < groups; g++) {
        float wmax = 0.0f;
        const float *src = x + g * gs;
        for (int i = 0; i < gs; i++) {
            float a = fabsf(src[i]);
            if (a > wmax) wmax = a;
        }
        float scale = wmax / 127.0f;
        qx->s[g] = scale;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int8_t *dst = qx->q + g * gs;
        for (int i = 0; i < gs; i++) {
            int qv = (int)lrintf(src[i] * inv);
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            dst[i] = (int8_t)qv;
        }
    }
}

static void rmsnorm(float *o, const float *x, const float *w, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss = 1.0f / sqrtf(ss / (float)size + 1e-5f);
    for (int j = 0; j < size; j++) o[j] = w[j] * (ss * x[j]);
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < size; i++) x[i] *= inv;
}

static int load_weights(llm_weights_t *w, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return -1;
    }
    void *ptr = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return -1;

    memset(w, 0, sizeof(*w));
    w->mmap_ptr = ptr;
    w->mmap_len = (size_t)st.st_size;
    memcpy(&w->cfg, ptr, sizeof(w->cfg));
    if (memcmp(w->cfg.magic, "KQ80", 4) != 0 || w->cfg.version != 1 || w->cfg.group_size != 32) {
        munmap(ptr, w->mmap_len);
        return -1;
    }

    const uint8_t *cur = (const uint8_t *)ptr + 64;
    const int dim = w->cfg.dim;
    const int hidden = w->cfg.hidden_dim;
    const int nl = w->cfg.n_layers;
    const int kv_dim = (dim * w->cfg.n_kv_heads) / w->cfg.n_heads;
    const int vocab = w->cfg.vocab_size;
    const int gs = w->cfg.group_size;

    w->rms_att = (const float *)cur; cur += (size_t)nl * (size_t)dim * sizeof(float);
    w->rms_ffn = (const float *)cur; cur += (size_t)nl * (size_t)dim * sizeof(float);
    w->rms_final = (const float *)cur; cur += (size_t)dim * sizeof(float);

#define TAKE_QT(field, elems) do { \
    size_t _n = (size_t)(elems); \
    w->field.q = (const int8_t *)cur; cur += _n; \
    w->field.s = (const float *)cur; cur += (_n / (size_t)gs) * sizeof(float); \
} while (0)

    TAKE_QT(tok_emb, (size_t)vocab * (size_t)dim);
    TAKE_QT(wq, (size_t)nl * (size_t)dim * (size_t)dim);
    TAKE_QT(wk, (size_t)nl * (size_t)kv_dim * (size_t)dim);
    TAKE_QT(wv, (size_t)nl * (size_t)kv_dim * (size_t)dim);
    TAKE_QT(wo, (size_t)nl * (size_t)dim * (size_t)dim);
    TAKE_QT(w1, (size_t)nl * (size_t)hidden * (size_t)dim);
    TAKE_QT(w2, (size_t)nl * (size_t)dim * (size_t)hidden);
    TAKE_QT(w3, (size_t)nl * (size_t)hidden * (size_t)dim);
    if (w->cfg.shared_cls) {
        w->wcls = w->tok_emb;
    } else {
        TAKE_QT(wcls, (size_t)vocab * (size_t)dim);
    }
#undef TAKE_QT

    /* Dequantize token embedding rows lazily on lookup -> zero startup copy */
    w->tok_emb_f32 = NULL;
    return 0;
}

static void free_weights(llm_weights_t *w) {
    if (w->mmap_ptr) munmap(w->mmap_ptr, w->mmap_len);
    free(w->tok_emb_f32);
}

static float *forward_token(const llm_weights_t *w, llm_state_t *s, matvec_pool_t *pool,
                            int token, int pos) {
    const q80_header_t *c = &w->cfg;
    const int dim = c->dim;
    const int kv_dim = (dim * c->n_kv_heads) / c->n_heads;
    const int kv_mul = c->n_heads / c->n_kv_heads;
    const int hidden = c->hidden_dim;
    const int head_size = dim / c->n_heads;
    const int gs = c->group_size;

    /* Dequantize one embedding row for `token` */
    const int8_t *eq = w->tok_emb.q + (size_t)token * (size_t)dim;
    const float *es = w->tok_emb.s + ((size_t)token * (size_t)dim) / (size_t)gs;
    for (int i = 0; i < dim; i++) {
        s->x[i] = (float)eq[i] * es[i / gs];
    }

    for (int l = 0; l < c->n_layers; l++) {
        rmsnorm(s->xb, s->x, w->rms_att + (size_t)l * (size_t)dim, dim);
        quantize_vec(&s->xq, s->xb, dim, gs);

        size_t loff = (size_t)l * (size_t)c->seq_len * (size_t)kv_dim;
        float *k_dst = s->key_cache + loff + (size_t)pos * (size_t)kv_dim;
        float *v_dst = s->value_cache + loff + (size_t)pos * (size_t)kv_dim;

        size_t q_off = (size_t)l * (size_t)dim * (size_t)dim;
        size_t kv_off = (size_t)l * (size_t)kv_dim * (size_t)dim;
        matvec_run(pool, s->q, &s->xq, w->wq.q + q_off, w->wq.s + q_off / (size_t)gs, dim, dim, gs);
        matvec_run(pool, k_dst, &s->xq, w->wk.q + kv_off, w->wk.s + kv_off / (size_t)gs, dim, kv_dim, gs);
        matvec_run(pool, v_dst, &s->xq, w->wv.q + kv_off, w->wv.s + kv_off / (size_t)gs, dim, kv_dim, gs);

        /* RoPE rotary position encoding */
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
            float val = (float)pos * freq;
            float fcr = cosf(val), fci = sinf(val);
            int rotn = (i < kv_dim) ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = (v == 0) ? s->q : k_dst;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        /* Multi-head attention */
        float inv_sqrt_hs = 1.0f / sqrtf((float)head_size);
        for (int h = 0; h < c->n_heads; h++) {
            const float *qh = s->q + (size_t)h * (size_t)head_size;
            float *att = s->att + (size_t)h * (size_t)c->seq_len;
            int kvh = h / kv_mul;
            for (int t = 0; t <= pos; t++) {
                const float *kh = s->key_cache + loff + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += qh[i] * kh[i];
                att[t] = score * inv_sqrt_hs;
            }
            softmax(att, pos + 1);
            float *xb_h = s->xb + (size_t)h * (size_t)head_size;
            memset(xb_h, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const float *vh = s->value_cache + loff + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) xb_h[i] += a * vh[i];
            }
        }

        quantize_vec(&s->xq, s->xb, dim, gs);
        matvec_run(pool, s->xb2, &s->xq, w->wo.q + q_off, w->wo.s + q_off / (size_t)gs, dim, dim, gs);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];

        /* SwiGLU FFN */
        rmsnorm(s->xb, s->x, w->rms_ffn + (size_t)l * (size_t)dim, dim);
        quantize_vec(&s->xq, s->xb, dim, gs);
        size_t ffn_off = (size_t)l * (size_t)hidden * (size_t)dim;
        matvec_run(pool, s->hb, &s->xq, w->w1.q + ffn_off, w->w1.s + ffn_off / (size_t)gs, dim, hidden, gs);
        matvec_run(pool, s->hb2, &s->xq, w->w3.q + ffn_off, w->w3.s + ffn_off / (size_t)gs, dim, hidden, gs);
        for (int i = 0; i < hidden; i++) {
            float v = s->hb[i];
            s->hb[i] = (v / (1.0f + expf(-v))) * s->hb2[i];
        }
        quantize_vec(&s->hq, s->hb, hidden, gs);
        matvec_run(pool, s->xb, &s->hq, w->w2.q + ffn_off, w->w2.s + ffn_off / (size_t)gs, hidden, dim, gs);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    }

    rmsnorm(s->x, s->x, w->rms_final, dim);
    quantize_vec(&s->xq, s->x, dim, gs);
    matvec_run(pool, s->logits, &s->xq, w->wcls.q, w->wcls.s, dim, c->vocab_size, gs);
    return s->logits;
}

typedef struct {
    char **vocab;
    float *scores;
    int vocab_size;
    unsigned int max_token_len;
} tokenizer_t;

static int load_tokenizer(tokenizer_t *t, const char *path, int vocab_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    t->vocab_size = vocab_size;
    t->vocab = (char **)calloc((size_t)vocab_size, sizeof(char *));
    t->scores = (float *)calloc((size_t)vocab_size, sizeof(float));
    if (fread(&t->max_token_len, sizeof(int), 1, f) != 1) { fclose(f); return -1; }
    for (int i = 0; i < vocab_size; i++) {
        int len = 0;
        if (fread(&t->scores[i], sizeof(float), 1, f) != 1 ||
            fread(&len, sizeof(int), 1, f) != 1 || len < 0 || len > 1024) {
            fclose(f);
            return -1;
        }
        t->vocab[i] = (char *)malloc((size_t)len + 1u);
        if (len > 0 && fread(t->vocab[i], 1, (size_t)len, f) != (size_t)len) {
            fclose(f);
            return -1;
        }
        t->vocab[i][len] = '\0';
    }
    fclose(f);
    return 0;
}

static void free_tokenizer(tokenizer_t *t) {
    for (int i = 0; i < t->vocab_size; i++) free(t->vocab[i]);
    free(t->vocab);
    free(t->scores);
}

static int str_lookup(const tokenizer_t *t, const char *s) {
    for (int i = 0; i < t->vocab_size; i++) {
        if (strcmp(t->vocab[i], s) == 0) return i;
    }
    return -1;
}

static int bpe_encode(const tokenizer_t *t, const char *text, int *tokens, int max_tokens) {
    int n = 0;
    if (n < max_tokens) tokens[n++] = 1; /* BOS */
    if (!text || !text[0]) return n;

    int dummy = str_lookup(t, " ");
    if (dummy != -1 && n < max_tokens) tokens[n++] = dummy;

    char buf[256];
    for (const char *p = text; *p && n < max_tokens; p++) {
        buf[0] = *p;
        buf[1] = '\0';
        int id = str_lookup(t, buf);
        if (id != -1) tokens[n++] = id;
        else tokens[n++] = (unsigned char)(*p) + 3;
    }

    for (;;) {
        float best_score = -1e10f;
        int best_id = -1;
        int best_idx = -1;
        for (int i = 0; i < n - 1; i++) {
            snprintf(buf, sizeof(buf), "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(t, buf);
            if (id != -1 && t->scores[id] > best_score) {
                best_score = t->scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < n - 1; i++) tokens[i] = tokens[i + 1];
        n--;
    }
    return n;
}

static int sample_argmax(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

static unsigned int rng_u32(uint64_t *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (unsigned int)((*state * 0x2545F4914F6CDD1DULL) >> 32);
}

static int sample_temp(float *logits, int n, float temp, uint64_t *rng) {
    if (temp <= 1e-4f) return sample_argmax(logits, n);
    for (int i = 0; i < n; i++) logits[i] /= temp;
    softmax(logits, n);
    float coin = (float)(rng_u32(rng) >> 8) / 16777216.0f;
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += logits[i];
        if (coin < cdf) return i;
    }
    return n - 1;
}

static void print_piece(const char *piece, int prev_token) {
    if (prev_token == 1 && piece[0] == ' ') piece++;
    unsigned char byte_val = 0;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        if (isprint(byte_val) || isspace(byte_val)) putchar((int)byte_val);
    } else {
        fputs(piece, stdout);
    }
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *model_path = "/usr/local/share/kido-llm/stories15M_q80.bin";
    const char *tok_path = "/usr/local/share/kido-llm/tokenizer.bin";
    const char *prompt = "Once upon a time, a little robot named Kido built a tiny computer";
    int threads = demo_detect_cpus();
    int steps = 160;
    float temp = 0.65f;
    uint64_t seed = 424242ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)atoll(argv[++i]);
    }
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;

    demo_install_signals();

    llm_weights_t w;
    if (load_weights(&w, model_path) != 0) {
        fprintf(stderr, "kido-llm-cpu: failed to load Q8_0 model at %s\n", model_path);
        return 1;
    }
    tokenizer_t tok;
    if (load_tokenizer(&tok, tok_path, w.cfg.vocab_size) != 0) {
        fprintf(stderr, "kido-llm-cpu: failed to load tokenizer at %s\n", tok_path);
        free_weights(&w);
        return 1;
    }

    if (steps <= 0 || steps > w.cfg.seq_len) steps = w.cfg.seq_len;

    const int dim = w.cfg.dim;
    const int hidden = w.cfg.hidden_dim;
    const int kv_dim = (dim * w.cfg.n_kv_heads) / w.cfg.n_heads;
    const int gs = w.cfg.group_size;

    llm_state_t st;
    memset(&st, 0, sizeof(st));
    st.x = (float *)calloc((size_t)dim, sizeof(float));
    st.xb = (float *)calloc((size_t)dim, sizeof(float));
    st.xb2 = (float *)calloc((size_t)dim, sizeof(float));
    st.hb = (float *)calloc((size_t)hidden, sizeof(float));
    st.hb2 = (float *)calloc((size_t)hidden, sizeof(float));
    st.xq.q = (int8_t *)calloc((size_t)dim, 1u);
    st.xq.s = (float *)calloc((size_t)(dim / gs), sizeof(float));
    st.hq.q = (int8_t *)calloc((size_t)hidden, 1u);
    st.hq.s = (float *)calloc((size_t)(hidden / gs), sizeof(float));
    st.q = (float *)calloc((size_t)dim, sizeof(float));
    st.att = (float *)calloc((size_t)w.cfg.n_heads * (size_t)w.cfg.seq_len, sizeof(float));
    st.logits = (float *)calloc((size_t)w.cfg.vocab_size, sizeof(float));
    st.key_cache = (float *)calloc((size_t)w.cfg.n_layers * (size_t)w.cfg.seq_len * (size_t)kv_dim, sizeof(float));
    st.value_cache = (float *)calloc((size_t)w.cfg.n_layers * (size_t)w.cfg.seq_len * (size_t)kv_dim, sizeof(float));

    matvec_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    pool.nthreads = threads;
    lbar_init(&pool.bar_start, threads);
    lbar_init(&pool.bar_done, threads);
    pthread_t tids[64];
    mv_arg_t wargs[64];
    for (int t = 1; t < threads; t++) {
        wargs[t].pool = &pool;
        wargs[t].tid = t;
        pthread_create(&tids[t], NULL, mv_worker_main, &wargs[t]);
    }

    int prompt_tokens[256];
    int n_prompt = bpe_encode(&tok, prompt, prompt_tokens, 256);

    printf("\x1b[1;38;2;248;196;70m[kido-llm-cpu]\x1b[0m Stories-15M Q8_0 (LLaMA-2 %dL %dH %dd) | "
           "\x1b[38;2;110;224;156m%d/%d CPU threads (%s)\x1b[0m\n",
           w.cfg.n_layers, w.cfg.n_heads, dim, threads, demo_detect_cpus(),
           KIDO_LLM_NEON ? "ARM64 NEON" : "scalar");
    printf("\x1b[38;2;111;214;214m");

    int token = prompt_tokens[0];
    int pos = 0;
    int generated = 0;
    double t_start = 0.0;

    while (pos < steps && !g_demo_stop) {
        if (pos == 1) t_start = demo_now_sec();
        float *logits = forward_token(&w, &st, &pool, token, pos);
        int next;
        if (pos < n_prompt - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample_temp(logits, w.cfg.vocab_size, temp, &seed);
            if (next == 1) break; /* EOS/BOS */
        }
        if (pos == n_prompt - 1) printf("\x1b[38;2;110;224;156m");
        print_piece(tok.vocab[next], token);
        token = next;
        pos++;
        if (pos > 1) generated++;
    }

    double elapsed = (t_start > 0.0) ? (demo_now_sec() - t_start) : 1e-6;
    if (elapsed < 1e-6) elapsed = 1e-6;
    /* ~30M FLOPs per token for Stories-15M (2 * 15M params) */
    double tok_s = (double)generated / elapsed;
    double gflops = (tok_s * 30.0e6) * 1e-9;

    printf("\x1b[0m\n\x1b[2m------------------------------------------------------------\x1b[0m\n");
    printf("[kido-llm-cpu] %d tokens in %.2fs | \x1b[1;38;2;248;196;70m%.1f tok/s\x1b[0m | "
           "%.2f GFLOP/s | %d CPU threads (%s)\n",
           generated, elapsed, tok_s, gflops, threads,
           KIDO_LLM_NEON ? "ARM64 NEON Q8_0" : "scalar");

    pool.stop = 1;
    lbar_wait(&pool.bar_start);
    for (int t = 1; t < threads; t++) pthread_join(tids[t], NULL);
    lbar_destroy(&pool.bar_start);
    lbar_destroy(&pool.bar_done);

    free(st.x); free(st.xb); free(st.xb2); free(st.hb); free(st.hb2);
    free(st.xq.q); free(st.xq.s); free(st.hq.q); free(st.hq.s);
    free(st.q); free(st.att); free(st.logits); free(st.key_cache); free(st.value_cache);
    free_tokenizer(&tok);
    free_weights(&w);
    return 0;
}
