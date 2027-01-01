// Muse Glimmer 1.5 30B, CUDA engine: exact Q4_K, IQ3_S or low-bit weights, 24 rows per decode pass, 32 for a copied passage, wide prefill.
#include "ds4_glimmer.h"
#include "ds4_ram_watch.h"
#include "cuda/glimmer/layout.cuh"
#include "cuda/glimmer/mmq.cuh"
#include "cuda/glimmer/iq3.cuh"
#include "cuda/glimmer/read.cuh"
#include "cuda/glimmer/read3.cuh"
#include "cuda/glimmer/attention.cuh"
#include "cuda/glimmer/longread.cuh"
#include "cuda/glimmer/low.cuh"
#ifndef GL_AMD
#include "cuda/glimmer/low32.cuh"
#endif
// Low-bit weights on a GeForce 5000: the records and the blocks of low32.cuh.  On an RTX 5070 a pass of one row takes 26.4 ms
// with them, 28.9 with those of low.cuh, and prompts are read at 2011 and 2097 tokens/s (1794 before low.cuh).  Longer blocks of
// low.cuh, or one that stays on each processor, took 27.2 and 28.0 ms.
#ifndef GL_LOW5_FROM
#define GL_LOW5_FROM 12         // the first compute capability that takes them; 0: any card, for tests
#endif
static bool gl_low5;            // this card does: gl_card
#include "cuda/glimmer/sample.cuh"
#include "cuda/glimmer/dflash2.cuh"
#include "cuda/glimmer/vision.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cmath>
#include <algorithm>
#include <initializer_list>
#include <vector>

static_assert(GL_TREE == GLM_ROWS && GL_BLOCK == GLM_BLOCK && GL_TREE % 8 == 0 && GL_ROWS <= GLM_LINE && (GL_ROWS == GL_TREE || GL_ROWS == GLM_LINE), "rows");
static_assert(sizeof(gl_cand) == sizeof(glm_cand) && sizeof(gl_lattice) == sizeof(glm_lattice), "host layouts");
#define GL_DL 5
#define GL_MASK_TOKEN 201818
#define GL_NL 52
static const int gl_capture[5] = {2, 14, 26, 38, 50};       // layers whose input feeds the draft

// Formats of a matrix: Q4_K with one scale per block (GL_REC), plain Q4_K (GL_REC8), IQ3_S (GL_REC3); or, for all
// the matrices of a model that has types of fewer bits, the records of low.h, whose type is told apart.
enum { GL_F4 = 1, GL_F8 = 2, GL_F3 = 4, GL_FL = 8 };
struct gl_mat { const char *w; int f, type; };

struct gl_layer {
    gl_mat q, k, v, g, o, up, gate, down;
    const float *an, *pan, *fn, *pfn, *qn, *kn;
    int in;                             // formats of q, k, v and g together
    gl_kv kv;
};

struct gl_dlayer {
    const char *q, *k, *v, *o, *up, *gate, *down;
    const float *an, *fn, *qn, *kn, *acb, *fcb;     // norms, convolution bases
    const uint4 *acp, *fcp;                         // convolution projections, BF16 fragments
    gl_kv kv;
};

struct gl_vlayer {
    const uint8_t *q, *k, *v, *o, *up, *down;
    const float *qb, *kb, *vb, *ob, *upb, *downb, *n1, *n1b, *n2, *n2b;
};
struct gl_vaux {                        // what the host prepares for an image
    gl_vlerp lerp[GL_VMAX];
    ushort2  pos[GL_VMAX];              // column and row of a patch, from 1
    int4     from[GL_VTOK];             // the four patches of a token
    gl_vwork local[GL_VMAX/32], global[GL_VMAX/128];
    uint8_t  px[GL_VMAX*GL_VPX];
};
struct gl_vision {
    gl_vlayer l[GL_VNL];
    const float *pre, *preb, *post, *postb, *grid;
    const uint8_t *mm[3];
    uint8_t *host; size_t host_size;    // small buffers: the matrices, pinned
    char *room;                         // small buffers: gl_vroom
    float *patch;                       // patch matrix, [value][output]
    float2 *rot;                        // [position][24] cos, sin
    gl_vaux *aux, *haux;
    float *out;                         // tokens of the last image
    int n;
};

struct glm_engine {
    cudaStream_t st;
    int ctx;
    bool dry;                           // adds up the buffers in vram, allocates none: gl_need
    bool small;                         // IQ3_S or low-bit model, for a card of 16 or 12 GB: small buffers, images from the memory of the host
    int maxb, lseg;                     // largest batch, keys of a segment of the long attention
    bool line;                          // passes of GL_ROWS rows in one line are possible: gl_line_on
    int rows;                           // the most of a pass: GL_ROWS, or GL_TREE
    char *arena; size_t arena_size, arena_used; // where gl_load puts what it reads
    const char *weights; size_t weights_size;   // arena of the model and of the draft
    std::vector<void *> dev, host;
    size_t vram;
    const char *embd; gl_mat head;
    const void *embd_host; size_t embd_size; bool embd_q2k;     // embedding in pinned memory of the host, in BF16 or Q2_K; embd is null
    const float *out_norm;
    gl_layer l[GL_NL];
    gl_params *p, *hp;                  // on the card, pinned
    int *ptok, *hptok;                  // prefill tokens
    float *x, *h, *q, *k, *v, *g, *ff, *logits, *cmax, *cap[5];
    uint32_t *qf, *part; float2 *ms;
    gl_yout few, wide, ffew;            // ffew: activations of the down matrix
    float *part_ff; int *cnt_ff;
    gl_cells *cells, *hcells;
    char *kv;                           // the block of gl_caches
    gl_cand *cand, *hcand;
    cudaGraphExec_t pass[1 + GL_TCG];   // short context, then far into it with 8, 16, .. rows
    cudaGraphExec_t lines[2], feed;     // GL_ROWS rows, short and far; the accepted rows of a pass into the draft, alone
    // draft
    bool has_draft;
    const char *fc; const float *enc_norm, *dnorm;
    const uint4 *sel_hidden; const uint16_t *pred, *succ;
    gl_dlayer d[GL_DL];
    gl_params *dp, *hdp;
    uint2 *bf; float *dlogits;
    gl_cand *dcand; gl_top16 *top16; gl_lattice *lat, *hlat;
    cudaGraphExec_t draft;
    gl_vision *vis;                     // null: text only
    const char *card;                   // its name
    char err[256];
};

#define GL_CK(call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "glimmer: %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)

// Key ranges of the attention.  One block fits in an SM and a range is 6 blocks: 13 ranges fill 78 of the 82 SMs of an
// RTX 3090.  The same on every card: the sums of the ranges round differently when their number changes.
static const int GL_SPLIT_LOCAL = 13, GL_SPLIT_MAX = 40;

// What the next engines are opened with: glm_setup.
static bool gl_line_on, gl_fit_on;

static void *gl_dev(glm_engine *e, size_t n) {
    void *p = nullptr;
    if (e->dry) { e->vram += n >= 1 << 20 ? (n + (2 << 20) - 1) >> 21 << 21 : n; return (void *)256; }        // 2 MiB: the pages of the card
    if (cudaMalloc(&p, n) != cudaSuccess) {
        size_t left = 0, all = 0; cudaMemGetInfo(&left, &all);
        snprintf(e->err, sizeof(e->err), "out of GPU memory: %zu MiB more needed, %zu free of %zu", n >> 20, left >> 20, all >> 20); return nullptr;
    }
    e->dev.push_back(p); e->vram += n;
    return p;
}
template <typename T> static bool gl_new(glm_engine *e, T *&p, size_t count) { return (p = (T *)gl_dev(e, count*sizeof(T))) != nullptr; }
template <typename T> static bool gl_pin(glm_engine *e, T *&p, size_t count) {
    void *v = nullptr;
    if (e->dry) v = malloc(count*sizeof(T));
    else if (cudaHostAlloc(&v, count*sizeof(T), cudaHostAllocDefault) != cudaSuccess) { snprintf(e->err, sizeof(e->err), "out of pinned memory"); return false; }
    if (!v) return false;
    memset(v, 0, count*sizeof(T));
    e->host.push_back(v); p = (T *)v;
    return true;
}

// Clears memory of the card.  cudaMemset goes through the default stream, which our stream does not wait for: the
// kernels launched next could run before it.
static bool gl_zero(glm_engine *e, void *p, size_t n) {
    return e->dry || (cudaMemsetAsync(p, 0, n, e->st) == cudaSuccess && cudaStreamSynchronize(e->st) == cudaSuccess);
}

// The graphs, the code of the kernels and their stacks are on the card by then (gl_warm).  What comes later is small: the
// streams of the saved conversations.
static const size_t GL_SPARE = (size_t)16 << 20;
static bool gl_free(glm_engine *e, size_t &left, size_t &all) {
    const cudaError_t r = cudaMemGetInfo(&left, &all);
    if (r != cudaSuccess) snprintf(e->err, sizeof(e->err), "cannot tell how much GPU memory is free: %s", cudaGetErrorString(r));
    return r == cudaSuccess;
}
static bool gl_spare(glm_engine *e) {
    size_t left = 0, all = 0;
    if (!gl_free(e, left, all)) return false;
    if (left >= GL_SPARE) return true;
    snprintf(e->err, sizeof(e->err), "not enough GPU memory: %zu MiB more needed, %zu left of %zu once loaded", (GL_SPARE - left + (1 << 20) - 1) >> 20, left >> 20, all >> 20);
    return false;
}

static bool gl_first(glm_engine *e, bool ok, const char *what) {
    size_t left = 0, all = 0;
    if (!ok && !e->err[0] && gl_free(e, left, all)) snprintf(e->err, sizeof(e->err), "%s failed, with %zu MiB of GPU memory left of %zu", what, left >> 20, all >> 20);
    return ok;
}

// ---- weights ---------------------------------------------------------------------------------
struct gl_loader { glm_engine *e; const glf_file *f; char *stage; char *dstage; int *fail, *hfail; bool ok; std::vector<size_t> held; };      // held: bytes taken of the RAM
static const size_t GL_STAGE = (size_t)64 << 20;

// Whether a block has several scales or mins, from the first rows.  gl_pack checks every block of the others.
static bool gl_plain_q4k(const glf_file *f, const glf_tensor *t) {
    if (t->type != GLF_Q4_K) return false;
    static uint8_t b[4096*144];
    const size_t n = std::min(t->size/144, (size_t)4096);
    if (glf_read(f, t->data, b, n*144)) return false;                       // gl_load meets the error again and says so
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *h = b + i*144 + 4;
        for (int j = 0; j < 4; ++j) if (h[j] != h[0] || h[4 + j] != h[4] || h[8 + j] != ((h[0] & 15) | (h[4] & 15) << 4)) return true;
        if (((h[0] >> 4) & 3) != h[0] >> 6 || ((h[4] >> 4) & 3) != h[4] >> 6) return true;
    }
    return false;
}
// A model with types that only low.cuh reads: it then takes all the matrices.
static bool gl_low_file(const glf_file *f) {
    for (int i = 0; f && i < f->nt; ++i) if (f->t[i].type != GLF_Q4_K && f->t[i].type != GLF_IQ3_S && gl_low_bytes(f->t[i].type)) return true;
    return false;
}
static size_t gl_packed_size(const glf_file *f, const glf_tensor *t) {
    if (gl_low_bytes(t->type) && gl_low_file(f)) return t->size;
    if (t->type == GLF_IQ3_S) return (size_t)(t->dims[0]/256)*(size_t)t->dims[1]/16*GL_REC3;
    if (t->type == GLF_Q4_K) return (size_t)(t->dims[0]/256)*(size_t)t->dims[1]/16*(gl_plain_q4k(f, t) ? GL_REC8 : GL_REC);
    return (t->size + 255) & ~(size_t)255;
}
static char *gl_arena(glm_engine *e, size_t n) {
    char *p = e->arena + e->arena_used;
    e->arena_used += (n + 255) & ~(size_t)255;
    return p;
}
// The RAM, every DS4_RAM_EVERY_MS while the model loads: `left` bytes of the embedding are still to be taken, then 256 MiB for the process.
static bool gl_ram(gl_loader &l, size_t left, bool now) {
    static double last;
    if (l.ok && (now || ds4_ram_ms() - last >= DS4_RAM_EVERY_MS)) {
        last = ds4_ram_ms();
        size_t held = 0; for (size_t n : l.held) held += n;
        if (!ds4_ram_holds("Glimmer", now ? "start" : "loading", held, left + ((size_t)256 << 20))) { snprintf(l.e->err, sizeof(l.e->err), "not enough RAM"); l.ok = false; }
    }
    return l.ok;
}
// The next bytes of a tensor into the staging buffer.
static bool gl_fetch(gl_loader &l, const glf_tensor *t, size_t at, size_t n) {
    if (!gl_ram(l, 0, false)) return false;
    if (glf_read(l.f, t->data + at, l.stage, n)) { snprintf(l.e->err, sizeof(l.e->err), "tensor %s: cannot read the file", t->name); l.ok = false; }
    return l.ok;
}
static void gl_load_err(gl_loader &l, const char *name, const char *what) {
    if (l.ok) snprintf(l.e->err, sizeof(l.e->err), "tensor %s: %s", name, what);
    l.ok = false;
}
static const glf_tensor *gl_want(gl_loader &l, const char *name, int64_t d0, int64_t d1) {
    if (!l.ok) return nullptr;
    const glf_tensor *t = glf_find(l.f, name);
    if (!t || t->dims[0] != d0 || t->dims[1]*t->dims[2] != d1) { gl_load_err(l, name, t ? "unexpected shape" : "missing"); return nullptr; }
    return t;
}
static char *gl_load_room(gl_loader &l, const glf_tensor *t) {
    char *dst = gl_arena(l.e, gl_packed_size(l.f, t));
    if (l.e->arena_used <= l.e->arena_size) return dst;
    gl_load_err(l, t->name, "weight arena too small");
    return nullptr;
}
// A tensor as it is in the file.
static const char *gl_load(gl_loader &l, const char *name, int type, int64_t d0, int64_t d1) {
    const glf_tensor *t = gl_want(l, name, d0, d1);
    if (t && t->type != type) { gl_load_err(l, name, "unexpected type"); return nullptr; }
    char *dst = t ? gl_load_room(l, t) : nullptr;
    for (size_t o = 0; dst && o < t->size; o += GL_STAGE) {
        const size_t n = std::min(GL_STAGE, t->size - o);
        if (!gl_fetch(l, t, o, n)) return nullptr;
        if (cudaMemcpy(dst + o, l.stage, n, cudaMemcpyHostToDevice) != cudaSuccess) l.ok = false;
    }
    return dst;
}
#ifdef GL_AMD                // Radeon: rocm/glimmer
#include "rocm/glimmer/launch.cuh"
#else
// Low-bit records, and the tables of their groups (low.cuh).
static void gl_launch_pack(cudaStream_t st, int type, int ntiles, const char *x, char *rec, int nunits) {
    const auto go = [&](auto *kernel) { kernel<<<ntiles, 256, 0, st>>>((const uint8_t *)x, (uint8_t *)rec, nunits); };
    if (gl_low5) switch (type) {
        case GL_1S: return go(gl32::gl_low_pack<GL_1S>);     case GL_2XXS: return go(gl32::gl_low_pack<GL_2XXS>); case GL_2XS: return go(gl32::gl_low_pack<GL_2XS>);
        case GL_2S: return go(gl32::gl_low_pack<GL_2S>);     case GL_3XXS: return go(gl32::gl_low_pack<GL_3XXS>); case GL_3S: return go(gl32::gl_low_pack<GL_3S>);
        case GL_4XS: return go(gl32::gl_low_pack<GL_4XS>);   case GL_Q4K: return go(gl32::gl_low_pack<GL_Q4K>);   case GL_Q5K: return go(gl32::gl_low_pack<GL_Q5K>);
    }
    switch (type) {
        case GL_1S: go(gl_low_pack<GL_1S>); break;     case GL_2XXS: go(gl_low_pack<GL_2XXS>); break; case GL_2XS: go(gl_low_pack<GL_2XS>); break;
        case GL_2S: go(gl_low_pack<GL_2S>); break;     case GL_3XXS: go(gl_low_pack<GL_3XXS>); break; case GL_3S: go(gl_low_pack<GL_3S>); break;
        case GL_4XS: go(gl_low_pack<GL_4XS>); break;   case GL_Q4K: go(gl_low_pack<GL_Q4K>); break;   case GL_Q5K: go(gl_low_pack<GL_Q5K>); break;
    }
}
#endif
// A matrix, packed in one of the formats its product takes.
static gl_mat gl_load_mat(gl_loader &l, const char *name, int64_t d0, int64_t d1, int formats) {
    const glf_tensor *t = gl_want(l, name, d0, d1);
    if (!t) return {};
    const int f = gl_low_bytes(t->type) && gl_low_file(l.f) ? GL_FL : t->type == GLF_IQ3_S ? GL_F3 : t->type != GLF_Q4_K ? 0 : gl_plain_q4k(l.f, t) ? GL_F8 : GL_F4;
    if (!(f & formats)) { gl_load_err(l, name, f == GL_F8 ? "a Q4_K block has several scales, not supported here" : "unexpected type"); return {}; }
    char *const dst = gl_load_room(l, t);
    const int nunits = (int)(d0/256), rows = f == GL_FL && gl_low5 ? 32 : 16;
    const size_t tile = (size_t)nunits*rows*(f == GL_FL ? gl_low_bytes(t->type) : f == GL_F3 ? 110 : 144);
    if (d1 % rows) { gl_load_err(l, name, "unexpected shape"); return {}; }
    const int64_t ntiles = d1/rows, step = (int64_t)(GL_STAGE/tile);
    for (int64_t i = 0; i < ntiles && l.ok; i += step) {
        const int64_t n = std::min(step, ntiles - i);
        if (!gl_fetch(l, t, (size_t)i*tile, (size_t)n*tile)) break;
        if (cudaMemcpy(l.dstage, l.stage, (size_t)n*tile, cudaMemcpyHostToDevice) != cudaSuccess) l.ok = false;
        const size_t at = (size_t)i*nunits;
#ifdef GL_AMD
        const int ty = f == GL_F4 ? GL_R4 : f == GL_F8 ? GL_Q4K : f == GL_F3 ? GL_3S : t->type;
        gla_pack(l.e->st, ty, (int)n, l.dstage, dst + at*gla_bytes(ty), nunits, l.fail, !strcmp(name, "token_embd.weight"));
#else
        if (f == GL_FL)      gl_launch_pack(l.e->st, t->type, (int)n, l.dstage, dst + i*tile, nunits);
        else if (f == GL_F3) gl_pack3<<<(int)n, 256, 0, l.e->st>>>((const uint8_t *)l.dstage, dst + at*GL_REC3, nunits);
        else if (f == GL_F8) gl_pack8<<<(int)n, 256, 0, l.e->st>>>(l.dstage, dst + at*GL_REC8, nunits);
        else                 gl_pack<<<(int)n, 256, 0, l.e->st>>>(l.dstage, dst + at*GL_REC, nunits, l.fail);
#endif
        if (cudaStreamSynchronize(l.e->st) != cudaSuccess) l.ok = false;
    }
    if (cudaMemcpy(l.hfail, l.fail, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) l.ok = false;
    if (*l.hfail) gl_load_err(l, name, "a Q4_K block has several scales, not supported here");
    return {dst, f, t->type};
}
// The embedding: on the card in Q4_K, in pinned memory of the host in BF16 or Q2_K, where a pass takes 13 or 2 KB per token.
static bool gl_on_host(const glf_tensor *t) { return (t->type == GLF_BF16 || t->type == GLF_Q2_K) && !strcmp(t->name, "token_embd.weight"); }
static void gl_load_embedding(gl_loader &l) {
    const char *name = "token_embd.weight";
    const glf_tensor *t = gl_want(l, name, GL_EMBD, GL_VOCAB);
    if (!t) return;
    if (!gl_on_host(t)) { l.e->embd = gl_load_mat(l, name, GL_EMBD, GL_VOCAB, GL_F4).w; return; }
    void *p = nullptr;
    if (!gl_ram(l, t->size, true)) return;
    if (cudaHostAlloc(&p, t->size, cudaHostAllocWriteCombined) != cudaSuccess) { char what[64]; snprintf(what, sizeof(what), "out of pinned memory (%zu MiB)", t->size >> 20); gl_load_err(l, name, what); return; }
    l.e->host.push_back(p); l.held.push_back(t->size);
    for (size_t at = 0; at < t->size; at += GL_STAGE) {
        if (!gl_ram(l, 0, false)) return;
        if (glf_read(l.f, t->data + at, (char *)p + at, std::min(t->size - at, GL_STAGE))) { gl_load_err(l, name, "cannot read the file"); return; }
    }
    l.e->embd_host = p; l.e->embd_size = t->size; l.e->embd_q2k = t->type == GLF_Q2_K;
#ifdef GLM_DEBUG
    if (getenv("GLM_EMBD_CARD")) { char *d; if (gl_new(l.e, d, t->size) && cudaMemcpy(d, p, t->size, cudaMemcpyHostToDevice) == cudaSuccess) l.e->embd_host = d; }
#endif
}

static bool gl_load_target(gl_loader &l) {
    glm_engine *e = l.e;
    char n[96];
#ifdef GL_AMD
    gl_low_tables<<<1, 256, 0, e->st>>>();                      // also for IQ3_S
#else
    if (gl_low_file(l.f)) gl_low_tables<<<1, 256, 0, e->st>>>();
#endif
    gl_load_embedding(l);
    e->head = gl_load_mat(l, "output.weight", GL_EMBD, GL_VOCAB, GL_F4 | GL_F8 | GL_FL);
    e->out_norm = (const float *)gl_load(l, "output_norm.weight", GLF_F32, GL_EMBD, 1);
    for (int i = 0; i < GL_NL && l.ok; ++i) {
        gl_layer &y = e->l[i];
        const auto nm = [&](const char *s) { snprintf(n, sizeof(n), "blk.%d.%s.weight", i, s); return n; };
        const auto m = [&](const char *s, int64_t a, int64_t b, int formats) { return gl_load_mat(l, nm(s), a, b, formats); };
        const auto w = [&](const char *s, int type, int64_t a, int64_t b) { return gl_load(l, nm(s), type, a, b); };
        const int any = GL_F4 | GL_F8 | GL_F3 | GL_FL;
        // One launch multiplies q, k, v and g: all compact, all low-bit, or none.
        y.q = m("attn_q", GL_EMBD, GL_QDIM, any);
        const int with = y.q.f == GL_F4 || y.q.f == GL_FL ? y.q.f : GL_F8 | GL_F3;
        y.k = m("attn_k", GL_EMBD, 256, with); y.v = m("attn_v", GL_EMBD, 256, with); y.g = m("attn_gate", GL_EMBD, GL_QDIM, with);
        y.in = y.q.f | y.k.f | y.v.f | y.g.f;
        y.o = m("attn_output", GL_QDIM, GL_EMBD, any);
        y.up = m("ffn_up", GL_EMBD, GL_FF, GL_F4 | GL_F3 | GL_FL); y.gate = m("ffn_gate", GL_EMBD, GL_FF, y.up.f); y.down = m("ffn_down", GL_FF, GL_EMBD, any);
        y.an = (const float *)w("attn_norm", GLF_F32, GL_EMBD, 1); y.pan = (const float *)w("post_attention_norm", GLF_F32, GL_EMBD, 1);
        y.fn = (const float *)w("ffn_norm", GLF_F32, GL_EMBD, 1); y.pfn = (const float *)w("post_ffw_norm", GLF_F32, GL_EMBD, 1);
        y.qn = (const float *)w("attn_q_norm", GLF_F32, 128, 1); y.kn = (const float *)w("attn_k_norm", GLF_F32, 128, 1);
    }
    return l.ok;
}

// BF16 matrix of the draft -> fragments (the arena has room: same size)
static const uint4 *gl_load_bf16(gl_loader &l, const char *name, int64_t d0, int64_t d1) {
    const glf_tensor *t = glf_find(l.f, name);
    const char *raw = gl_load(l, name, GLF_BF16, d0, d1);
    if (!raw) return nullptr;
    if (t->size > GL_STAGE) { l.ok = false; return nullptr; }
    cudaMemcpyAsync(l.dstage, raw, t->size, cudaMemcpyDeviceToDevice, l.e->st);     // ordered with the kernel
    gl_pack_bf16<<<(int)(d1/16), 256, 0, l.e->st>>>((const uint32_t *)l.dstage, (uint4 *)raw, (int)d0);
    if (cudaStreamSynchronize(l.e->st) != cudaSuccess) l.ok = false;
    return (const uint4 *)raw;
}
static bool gl_load_draft(gl_loader &l) {
    glm_engine *e = l.e;
    char n[96];
    e->fc = gl_load_mat(l, "fc.weight", 5*GL_EMBD, GL_EMBD, GL_F4).w;
    e->enc_norm = (const float *)gl_load(l, "enc.output_norm.weight", GLF_F32, GL_EMBD, 1);
    e->dnorm = (const float *)gl_load(l, "output_norm.weight", GLF_F32, GL_EMBD, 1);
    e->sel_hidden = gl_load_bf16(l, "selector_hidden.weight", GL_EMBD, GL_RANK);
    e->pred = (const uint16_t *)gl_load(l, "selector_predecessor.weight", GLF_BF16, GL_RANK, GL_VOCAB);
    e->succ = (const uint16_t *)gl_load(l, "selector_successor.weight", GLF_BF16, GL_RANK, GL_VOCAB);
    for (int i = 0; i < GL_DL && l.ok; ++i) {
        gl_dlayer &y = e->d[i];
        const auto nm = [&](const char *s) { snprintf(n, sizeof(n), "blk.%d.%s", i, s); return n; };
        const auto q4 = [&](const char *s, int64_t a, int64_t b) { return gl_load_mat(l, nm(s), a, b, GL_F4).w; };
        const auto f = [&](const char *s, int64_t a, int64_t b) { return (const float *)gl_load(l, nm(s), GLF_F32, a, b); };
        y.q = q4("attn_q.weight", GL_EMBD, GL_QDIM); y.k = q4("attn_k.weight", GL_EMBD, 1024); y.v = q4("attn_v.weight", GL_EMBD, 1024);
        y.o = q4("attn_output.weight", GL_QDIM, GL_EMBD);
        y.up = q4("ffn_up.weight", GL_EMBD, GL_FF); y.gate = q4("ffn_gate.weight", GL_EMBD, GL_FF); y.down = q4("ffn_down.weight", GL_FF, GL_EMBD);
        y.an = f("attn_norm.weight", GL_EMBD, 1); y.fn = f("ffn_norm.weight", GL_EMBD, 1);
        y.qn = f("attn_q_norm.weight", 128, 1); y.kn = f("attn_k_norm.weight", 128, 1);
        y.acb = f("attn_conv_base", GL_EMBD, 4); y.fcb = f("ffn_conv_base", GL_EMBD, 4);
        y.acp = gl_load_bf16(l, nm("attn_conv_proj.weight"), GL_EMBD, GL_DYN);
        y.fcp = gl_load_bf16(l, nm("ffn_conv_proj.weight"), GL_EMBD, GL_DYN);
    }
    return l.ok;
}

// ---- passes ------------------------------------------------------------------------------------
#ifdef GL_AMD
#include "rocm/glimmer/passes.cuh"
static bool gl_head_sub(const gl_mat &head) { return gla_sub(head); }
#else
static constexpr bool gl_graphs = true;     // a pass is a CUDA graph
static bool gl_head_sub(const gl_mat &head) { return head.f == GL_F8; }
static int gl_tiles(int nmt, int ntiles) { return (ntiles + nmt - 1)/nmt; }

template <int NC = GL_TCG>
static void gl_mul_few(cudaStream_t st, const char *w, const gl_yout &y, float *dst, int nrows, int nunits) {
    const gl_mats m = {{{w, dst, nrows/16}}, 1, nullptr, y.few, nunits};
    gl_few<2, 1, false, 2, 2, 4, NC><<<gl_tiles(2, nrows/16), 64, 0, st>>>(m);
}
// Low-bit weights: how a launch cuts its pairs of tiles.  A block takes a processor, and all of them are waited for: the
// share of the units that leaves the least time to the last round, on this card.  The sums of `parts` go to the next kernel.
struct gl_low_cut { int split, parts, blocks; };
static gl_low_cut gl_low_shape(int npairs, int nunits, int matrices = 1, bool thirds = false) {
    gl_low_cut best = {};
    float least = 0;
    for (int parts = 1; parts <= (thirds ? 3 : 1); parts += 2)
        for (int split = matrices; split <= 8; split *= 2) {    // up and gate: 2 at least (gl_low_few)
            const int blocks = (npairs*parts*split + 7)/8, rounds = (blocks + gl_sms - 1)/gl_sms;
            const float t = (float)rounds*(float)matrices*((float)(nunits/parts)/(float)split + 1.0f);    // the table and the sums: about a unit
            if (!best.split || t < least*0.99f) { best = {split, parts, blocks}; least = t; }
        }
    return best;
}
template <int NC, bool GLU> static void gl_launch_low(cudaStream_t st, gl_low_args a, const gl_low_cut &c) {
    if (gl_low5) {                                              // blocks of 32 rows
        const gl_low_seg *const s = a.s;
        gl32::gl_low_args b = {{}, a.nseg, a.y, a.nunits, c.parts, a.out};
        int tiles = 0;
        for (int i = 0; i < a.nseg; ++i) { b.s[i] = {s[i].w, s[i].dst, s[i].npairs, s[i].type}; if (!GLU || !i) tiles += s[i].npairs; }
        gl32::gl_low_few<NC, GLU><<<tiles*c.parts, 256, 0, st>>>(b);
        if (a.cmax) gl32::gl_low_max<<<(GL_NCHUNK + 7)/8, 256, 0, st>>>(s[0].dst, a.cmax, NC*8);
        return;
    }
    a.split = c.split; a.parts = c.parts;
    gl_low_few<NC, GLU><<<c.blocks, 256, sizeof(gl_low_mem<GLU, NC>), st>>>(a);
}
static gl_low_cut gl_down_shape() {
    if (gl_low5) return {1, 3, 0};
    return gl_low_shape(GL_EMBD/32, 78, 1, true);
}
// Whether the down matrix leaves its sums in 3 parts, for gl_resid.
static bool gl_in_parts(const gl_mat &down) { return down.f == GL_F3 || (down.f == GL_FL && gl_down_shape().parts == 3); }
// One matrix of the target.  sub: the sums of the sub-blocks, written with the activations, for plain Q4_K.
template <int NC>
static void gl_mul_few(cudaStream_t st, const gl_mat &w, const gl_yout &y, const void *sub, float *dst, int nrows, int nunits) {
    if (w.f == GL_FL) {
        const gl_low_args a = {{{w.w, dst, nrows/32, w.type}}, 1, y.few, nunits};
        gl_launch_low<NC, false>(st, a, gl_low_shape(nrows/32, nunits));
    } else if (w.f == GL_F4) gl_mul_few<NC>(st, w.w, y, dst, nrows, nunits);
    else if (w.f == GL_F8) {
        const gl_few8_args a = {w.w, dst, y.few, (const float *)sub, nrows, nunits};
        gl_few8<NC><<<gl_tiles(2, nrows/16), 64, 0, st>>>(a);
    } else {
        const gl_mixed a = {{{w.w, dst, nrows/16}}, {true}, 1, y.few, nullptr, nunits};
        gl_few_mixed<NC><<<gl_tiles(2, nrows/16), 64, 0, st>>>(a);
    }
}
// Head, with the maxima of the chunks of 64 tokens.
template <int NC>
static void gl_mul_head(glm_engine *e, float *dst) {
    if (e->head.f == GL_FL) {
        gl_low_args a = {{{e->head.w, dst, GL_VOCAB/32, e->head.type}}, 1, e->few.few, 26};
        a.cmax = e->cmax;
        gl_launch_low<NC, false>(e->st, a, {1, 1, (GL_VOCAB/32 + 7)/8});
        return;
    }
    const gl_mats m = {{{e->head.w, dst, GL_VOCAB/16}}, 1, nullptr, e->few.few, 26, nullptr, e->part_ff, nullptr, e->cmax};
    const int blocks = (GL_VOCAB/16 + 7)/8;
    if (e->head.f == GL_F8) gl_share<NC, true><<<blocks, 128, sizeof(gl_share_mem<NC, true>), e->st>>>(m);
    else                    gl_share<NC><<<blocks, 128, sizeof(gl_share_mem<NC, false>), e->st>>>(m);
}
// Wide batches: up to GL_RSEGS matrices over the same activations in one launch, gate for up and gate, sub for plain Q4_K.
// The blocks left after the last full round of the card go to gl_read_tail when they are few: in one round of
// gl_read most of the card would wait for them.
static int gl_tail_max = 41;            // half of the SMs: gl_card
template <bool GLU, bool P8> static void gl_launch_read(cudaStream_t st, const gl_read_args &a, int blocks) {
    const int tail = blocks % gl_sms <= gl_tail_max ? blocks % gl_sms : 0;
    if (blocks > tail) gl_read<GLU, P8><<<blocks - tail, 256, sizeof(gl_read_mem<P8>), st>>>(a);
    if (tail) gl_read_tail<GLU, P8><<<tail*(GL_RCOLS/GL_PCOLS*2), 256, 0, st>>>(a, blocks - tail);
}
// IQ3_S: rows of 128, and for up and gate the tail takes whole groups of 128 rows, two rows of blocks.
template <bool GLU> static void gl_launch_read3(cudaStream_t st, const gl_read_args &a, int nrows) {
    const int nbc = (a.ncols + GL_R3COLS - 1)/GL_R3COLS, blocks = nrows/(GLU ? 64 : 128)*nbc;
    const int left = blocks % gl_sms, tail = left > gl_tail_max ? 0 : GLU ? (left + 2*nbc - 1)/(2*nbc)*2*nbc : left;
    if (blocks > tail) gl_read3<GLU><<<blocks - tail, 256, sizeof(gl_read3_mem), st>>>(a);
    if (tail) gl_read_tail3<GLU><<<tail/(GLU ? 2 : 1)*(GL_R3COLS/GL_PCOLS), 256, GL_LUT3_BIG*4, st>>>(a, (blocks - tail)/(GLU ? 2 : 1));
}
struct gl_rmat { gl_mat m; float *dst; int nrows; };
// Low-bit weights: any types in one launch.
static void gl_mul_low(cudaStream_t st, std::initializer_list<gl_rmat> s, const gl_yout &y, int n, int nunits, bool glu) {
    gl_low_rargs a = {{}, 0, y.wide, n};
    a.y.nunits = nunits;
    int rows = 0;
    for (const gl_rmat &x : s) { a.s[a.nseg++] = {x.m.w, x.dst, x.nrows/32, x.m.type}; rows += x.nrows; }
    const int blocks = rows/128*((n + GL_LCOLS - 1)/GL_LCOLS);
    if (gl_low5) {
        if (glu) gl32::gl_low_read<true><<<blocks, 256, sizeof(gl32::gl_low_rmem<true>), st>>>(a); else gl32::gl_low_read<false><<<blocks, 256, sizeof(gl32::gl_low_rmem<false>), st>>>(a);
        return;
    }
    if (glu) gl_low_read<true><<<blocks, 256, sizeof(gl_low_rmem<true>), st>>>(a); else gl_low_read<false><<<blocks, 256, sizeof(gl_low_rmem<false>), st>>>(a);
}
static void gl_mul_read(cudaStream_t st, std::initializer_list<gl_rmat> s, const char *gate, const gl_yout &y, const void *sub, int n, int nunits) {
    if (s.begin()->m.f == GL_FL) return gl_mul_low(st, s, y, n, nunits, false);
    for (const int f : {GL_F4, GL_F8, GL_F3}) {                 // a launch per format
        gl_read_args a = {{}, gate, y.wide, (const uint2 *)sub, n};
        a.y.nunits = nunits;
        int rows = 0, i = 0;
        for (const gl_rmat &x : s) if (x.m.f == f) { a.s[i++] = {x.m.w, x.dst, x.nrows}; rows += x.nrows; }
        if (!rows) continue;
        const int blocks = rows/(gate ? 128 : 256)*((n + GL_RCOLS - 1)/GL_RCOLS);
        if (f == GL_F3) { if (gate) gl_launch_read3<true>(st, a, rows); else gl_launch_read3<false>(st, a, rows); }
        else if (f == GL_F8) gl_launch_read<false, true>(st, a, blocks);
        else if (gate) gl_launch_read<true, false>(st, a, blocks); else gl_launch_read<false, false>(st, a, blocks);
    }
}
#define GL_MAXSM 512
#define GL_MAXSM_SMALL 256              // cards of 16 GB have 84 at most, an RTX 5090 170
// The card, whether this build has code for it, and the shape of the launches.
static bool gl_card(glm_engine *e) {
    static char name[256];
    int n = 0, dev = 0; cudaDeviceProp c;
    cudaError_t r = cudaGetDeviceCount(&n);
    if (r != cudaSuccess || !n) { snprintf(e->err, sizeof(e->err), "no NVIDIA card that CUDA can use: %s", r != cudaSuccess ? cudaGetErrorString(r) : "none found"); return false; }
    if ((r = cudaGetDevice(&dev)) != cudaSuccess || (r = cudaGetDeviceProperties(&c, dev)) != cudaSuccess) { snprintf(e->err, sizeof(e->err), "cannot query the card: %s", cudaGetErrorString(r)); return false; }
    snprintf(name, sizeof(name), "%s", c.name); e->card = name;
    cudaFuncAttributes a;
    r = cudaFuncGetAttributes(&a, gl_quant_caps<true>);
    if (r != cudaSuccess) {
        const bool code = r == cudaErrorNoKernelImageForDevice || r == cudaErrorInvalidDeviceFunction || r == cudaErrorInvalidKernelImage;
        if (code) snprintf(e->err, sizeof(e->err), "%.80s (compute capability %d.%d): no code for this card in this build. Muse Glimmer runs on GeForce RTX 3000, 4000 and 5000 (8.6, 8.9, 12.0): make cuda-rtx", name, c.major, c.minor);
        else snprintf(e->err, sizeof(e->err), "%.80s cannot load the kernels: %s", name, cudaGetErrorString(r));
        return false;
    }
    gl_sms = c.multiProcessorCount;
    gl_low5 = c.major >= GL_LOW5_FROM;
#ifdef GLM_DEBUG
    if (getenv("GLM_SMS")) gl_sms = atoi(getenv("GLM_SMS"));    // the launches of another card
#endif
    if (gl_sms > (e->small ? GL_MAXSM_SMALL : GL_MAXSM)) { snprintf(e->err, sizeof(e->err), "%.80s has %d processors, more than this engine can use", name, gl_sms); return false; }
    gl_tail_max = gl_sms/2;
    return true;
}
// Shared memory of a block, counted when this file is compiled: 99 KiB at most, the least that the cards of this build have
// (8.6, 8.9, 12.0: 100 KiB, 1 of them for the system), and what a kernel gets without asking.
static const size_t GL_SMEM_MAX = 101376, GL_SMEM_PLAIN = 48 << 10;
template <size_t N, typename K> static bool gl_smem(glm_engine *e, K *kernel, const char *name) {
    static_assert(N <= GL_SMEM_MAX, "shared memory of a block");
    const cudaError_t r = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)N);
    if (r != cudaSuccess) snprintf(e->err, sizeof(e->err), "%.80s cannot run the kernel %s (%zu bytes of shared memory): %s", e->card, name, N, cudaGetErrorString(r));
    return r == cudaSuccess;
}
#define GL_SMEM(mem, ...) gl_smem<sizeof(mem)>(e, __VA_ARGS__, #__VA_ARGS__)
template <int NC> using gl_share4 = gl_share_mem<NC, false>;
template <int NC> using gl_share8 = gl_share_mem<NC, true>;
typedef gl_ltile gl_ltiles[2*GL_LNT];
static_assert(sizeof(gl_mixed_mem<GL_CG>) <= GL_SMEM_PLAIN && sizeof(gl_few8_mem<GL_CG>) <= GL_SMEM_PLAIN && GL_LUT3_BIG*4 <= GL_SMEM_PLAIN, "shared memory without asking");
static_assert(alignof(gl_ltile) <= 16 && alignof(gl_read_mem<false>) <= 16 && alignof(gl_read_mem<true>) <= 16 && alignof(gl_read3_mem) <= 16 && alignof(gl_ffn3_mem) <= 16 &&
              alignof(gl_share4<GL_CG>) <= 16 && alignof(gl_share8<GL_CG>) <= 16 && alignof(gl_mixed_mem<GL_CG>) <= 16 && alignof(gl_low_rmem<true>) <= 16, "aligned like the arrays of the kernels");
template <int NC> static bool gl_line_setup(glm_engine *e) {  // the kernels of a line, whose code goes to the card only then
    if constexpr (NC > GL_TCG) return GL_SMEM(gl_share4<NC>, gl_share<NC, false>) && GL_SMEM(gl_share8<NC>, gl_share<NC, true>) &&
        GL_SMEM(gl_ffn3_mem, gl_ffn3<true, NC>) && GL_SMEM(gl_ffn3_mem, gl_ffn3<false, NC>) &&
        gl_smem<sizeof(gl_low_mem<false, NC>)>(e, gl_low_few<NC, false>, "gl_low_few<NC, false>") && gl_smem<sizeof(gl_low_mem<true, NC>)>(e, gl_low_few<NC, true>, "gl_low_few<NC, true>");
    else return true;
}
static bool gl_read_setup(glm_engine *e) {
    if (e->line && !gl_line_setup<GL_CG>(e)) return false;
    if (gl_low5 && (!GL_SMEM(gl32::gl_low_rmem<false>, gl32::gl_low_read<false>) || !GL_SMEM(gl32::gl_low_rmem<true>, gl32::gl_low_read<true>))) return false;
    return
        GL_SMEM(gl_ltiles, gl_long_attn) &&
        GL_SMEM(gl_share4<1>, gl_share<1, false>) && GL_SMEM(gl_share4<2>, gl_share<2, false>) && GL_SMEM(gl_share4<GL_TCG>, gl_share<GL_TCG, false>) &&
        GL_SMEM(gl_share8<1>, gl_share<1, true>) && GL_SMEM(gl_share8<2>, gl_share<2, true>) && GL_SMEM(gl_share8<GL_TCG>, gl_share<GL_TCG, true>) &&
        GL_SMEM(gl_ffn3_mem, gl_ffn3<true, 1>) && GL_SMEM(gl_ffn3_mem, gl_ffn3<true, 2>) && GL_SMEM(gl_ffn3_mem, gl_ffn3<true, 3>) &&
        GL_SMEM(gl_ffn3_mem, gl_ffn3<false, 1>) && GL_SMEM(gl_ffn3_mem, gl_ffn3<false, 2>) && GL_SMEM(gl_ffn3_mem, gl_ffn3<false, 3>) &&
        GL_SMEM(gl_read3_mem, gl_read3<false>) && GL_SMEM(gl_read3_mem, gl_read3<true>) &&
        GL_SMEM(gl_read_mem<false>, gl_read<false, false>) && GL_SMEM(gl_read_mem<false>, gl_read<true, false>) && GL_SMEM(gl_read_mem<true>, gl_read<false, true>) &&
        GL_SMEM(gl_low_mem<false>, gl_low_few<1, false>) && GL_SMEM(gl_low_mem<false>, gl_low_few<2, false>) && GL_SMEM(gl_low_mem<false>, gl_low_few<GL_TCG, false>) &&
        GL_SMEM(gl_low_mem<true>, gl_low_few<1, true>) && GL_SMEM(gl_low_mem<true>, gl_low_few<2, true>) && GL_SMEM(gl_low_mem<true>, gl_low_few<GL_TCG, true>) &&
        GL_SMEM(gl_low_rmem<false>, gl_low_read<false>) && GL_SMEM(gl_low_rmem<true>, gl_low_read<true>);
}

// Reading far into the context: the global layers over keys and values prepared in INT8 (longread.cuh).
#ifdef GLM_DEBUG
static const bool gl_long_on = !getenv("GLM_FP16");
static const int gl_far = getenv("GLM_FAR") ? atoi(getenv("GLM_FAR")) : GLM_FAR;    // tests: from the first token with 0
#else
static const bool gl_long_on = true;
static const int gl_far = GLM_FAR;
#endif
// The scratch memory is the feed-forward buffer, free between two feed-forwards.
static constexpr bool gl_long_room(size_t maxb, size_t S, size_t sms) {
    return 2*S*32*2 + 2*S*2 + (maxb/GL_LQ*2 + 2 + sms)*GL_LQ*16*(128 + 2) <= maxb*GL_FF;
}
static void gl_attn_long(glm_engine *e, const gl_kv &kv, int n) {
    const size_t S = e->lseg;
    const gl_lwork w = gl_long_work(n, gl_sms);
    const size_t rows = (size_t)(w.full + w.pieces)*GL_LQ*16;
    static_assert(gl_long_room(GL_MAXB, GL_LSEG, GL_MAXSM) && gl_long_room(GL_MAXB_LOW, GL_LSEG/2, GL_MAXSM_SMALL), "ff buffer");
    gl_long a;
    a.seg = e->lseg;
    a.k = (uint32_t *)e->ff; a.v = a.k + 2*S*32; a.sk = (float *)(a.v + 2*S*32); a.sv = a.sk + 2*S;
    a.sum = a.sv + 2*S; a.ms = (float2 *)(a.sum + rows*128);
    const int end = e->hp->pos0 + n;
    for (int first = 0; first < end; first += e->lseg) {
        const int m = std::min(e->lseg, end - first);
        gl_long_prepare<false><<<dim3((m + GL_LT - 1)/GL_LT*(GL_LT/32), 2), 256, 0, e->st>>>(kv.k, a, first, m);
        gl_long_prepare<true><<<dim3((m + GL_LT - 1)/GL_LT*(GL_LT/32), 2), 256, 0, e->st>>>(kv.v, a, first, m);
        gl_long_attn<<<w.full + w.pieces, GL_LQ*32, 2*GL_LNT*sizeof(gl_ltile), e->st>>>(e->qf, a, e->p, w, n, first, m);
    }
    gl_long_join<<<n, 1024, 0, e->st>>>(a, e->part, e->ms, w);
}

// Debug builds: times between marks when a pass runs outside its graph.
#ifdef GLM_DEBUG
static std::vector<std::pair<const char *, cudaEvent_t>> *gl_marks;
static void gl_mark(cudaStream_t st, const char *what) {
    if (!gl_marks) return;
    cudaEvent_t v; cudaEventCreate(&v); cudaEventRecord(v, st); gl_marks->push_back({what, v});
}
#else
#define gl_mark(st, what) (void)0
#endif

// 52 layers over n rows; decoding, n = 8*NC.  Leaves the last residual, not yet added, in x and h.
template <bool WIDE, int NC = GL_TCG>
static void gl_layers(glm_engine *e, int n, int gsplit) {
    const cudaStream_t st = e->st;
    const bool decode = !WIDE;
    const auto yo = [&](int nunits) { gl_yout y = WIDE ? e->wide : e->few; y.wide.nunits = nunits; return y; };
    // sub: for the matrices that need the sums of the sub-blocks; parts: h is still 3 sums (gl_ffn3)
    const auto resid = [&](const float *x, const float *h, const float *wp, const float *wn, float *xo, void *sub, bool parts) {
        const gl_resid_args a = {x, h, wp, wn, xo, yo(26), 1e-8f, 1e-5f, sub};
        if constexpr (WIDE) { if (sub) gl_resid<true, true><<<n, 832, 0, st>>>(a); else gl_resid<true><<<n, 832, 0, st>>>(a); }
        else if (parts) { if (sub) gl_resid<false, true, 3><<<n, 832, 0, st>>>(a); else gl_resid<false, false, 3><<<n, 832, 0, st>>>(a); }
        else            { if (sub) gl_resid<false, true><<<n, 832, 0, st>>>(a); else gl_resid<false><<<n, 832, 0, st>>>(a); }
    };
    // Sums of the sub-blocks: decoding, the buffer gl_glu fills for the down matrix; reading, one free at that point.
    void *const si = WIDE ? (void *)e->ff : (void *)e->part_ff, *const sd = WIDE ? (void *)e->part : (void *)e->part_ff;
    bool parts = false;
    const float *x = e->x, *h = nullptr, *wp = nullptr;
    int cap = 0;
#ifdef GLM_DEBUG
    const int nl = getenv("GLM_LAYERS") ? atoi(getenv("GLM_LAYERS")) : GL_NL;
#else
    const int nl = GL_NL;
#endif
    for (int i = 0; i < nl; ++i) {
        const gl_layer &y = e->l[i];
        float *xo = e->x;
        if (cap < 5 && gl_capture[cap] == i && e->cap[cap]) xo = e->cap[cap];
        if (cap < 5 && gl_capture[cap] == i) ++cap;
        resid(x, h, wp, y.an, xo, y.in & GL_F8 ? si : nullptr, parts);
        x = xo;
        if (WIDE) {
            gl_mul_read(st, {{y.q, e->q, GL_QDIM}, {y.g, e->g, GL_QDIM}, {y.k, e->k, 256}, {y.v, e->v, 256}}, nullptr, yo(26), si, n, 26);
        } else if (y.in == GL_FL) {
            const gl_low_args a = {{{y.q.w, e->q, 128, y.q.type}, {y.g.w, e->g, 128, y.g.type}, {y.k.w, e->k, 8, y.k.type}, {y.v.w, e->v, 8, y.v.type}}, 4, e->few.few, 26};
            gl_launch_low<NC, false>(st, a, gl_low_shape(272, 26));
        } else if (y.in == GL_F4) {
            const gl_mats m = {{{y.q.w, e->q, 256}, {y.g.w, e->g, 256}, {y.k.w, e->k, 16}, {y.v.w, e->v, 16}}, 4, nullptr, e->few.few, 26};
            gl_few<2, 1, false, 2, 2, 4, NC><<<272, 64, 0, st>>>(m);
        } else {
            const auto t = [](const gl_mat &m) { return m.f == GL_F3; };
            const gl_mixed m = {{{y.q.w, e->q, 256}, {y.g.w, e->g, 256}, {y.k.w, e->k, 16}, {y.v.w, e->v, 16}}, {t(y.q), t(y.g), t(y.k), t(y.v)}, 4, e->few.few, (const float *)si, 26};
            gl_few_mixed<NC><<<272, 64, 0, st>>>(m);
        }
        gl_mark(st, "q, k, v, porte");
        const gl_qkv_args qa = {e->q, e->k, e->v, y.qn, y.kn, e->qf, y.kv, e->p, n, decode};
        gl_qkv<<<dim3(3, n), 192, 0, st>>>(qa);
        gl_mark(st, "rotation");
        const bool deep = !decode && !y.kv.window && e->hp->pos0 + n > gl_far;
        const bool lng = deep && n >= 256 && gl_long_on;
        const int ns = decode ? (y.kv.window ? GL_SPLIT_LOCAL : gsplit) : deep && !lng ? std::min(GL_SPLIT_MAX, std::max(1, e->maxb/n)) : 1;
        const gl_attn_args aa = {e->qf, y.kv, e->p, e->part, e->ms, n, ns, decode};
        if (lng) gl_attn_long(e, y.kv, n);
        else if (y.kv.q4) gl_attn<true, 16><<<dim3((n + 7)/8, 2, ns), 256, 0, st>>>(aa);
        else         gl_attn<false, 16><<<dim3((n + 7)/8, 2, ns), 256, 0, st>>>(aa);
        gl_mark(st, y.kv.window ? "attention locale" : "attention globale");
        const gl_comb_args ca = {e->part, e->ms, e->g, yo(16), n, ns, y.kv.q4 != 0};
        if (y.o.f == GL_F8) gl_combine<WIDE, true><<<dim3(4, n), 128, 0, st>>>(ca, si); else gl_combine<WIDE><<<dim3(4, n), 128, 0, st>>>(ca, nullptr);
        gl_mark(st, y.kv.window ? "assemblage local" : "assemblage global");
        if (WIDE) gl_mul_read(st, {{y.o, e->h, GL_EMBD}}, nullptr, yo(16), si, n, 16);
        else gl_mul_few<NC>(st, y.o, e->few, si, e->h, GL_EMBD, 16);
        resid(x, e->h, y.pan, y.fn, e->x, nullptr, false);
        x = e->x;
        if (WIDE && y.up.f == GL_FL) gl_mul_low(st, {{y.up, e->ff, GL_FF}, {y.gate, nullptr, GL_FF}}, yo(26), n, 26, true);
        else if (WIDE) gl_mul_read(st, {{y.up, e->ff, GL_FF}}, y.gate.w, yo(26), nullptr, n, 26);
        else if (y.up.f == GL_FL) {
            const gl_low_args a = {{{y.up.w, nullptr, GL_FF/32, y.up.type}, {y.gate.w, nullptr, GL_FF/32, y.gate.type}}, 2, e->few.few, 26, 1, 0, nullptr, {{}, 1, nullptr, nullptr, 26, e->ffew.few, e->part_ff, e->cnt_ff}};
            gl_launch_low<NC, true>(st, a, gl_low_shape(GL_FF/32, 26, 2));
        } else {
            const gl_mats m = {{{y.up.w, nullptr, GL_FF/16}}, 1, y.gate.w, e->few.few, 26, e->ffew.few, e->part_ff, e->cnt_ff};
            if (y.up.f == GL_F3) gl_ffn3<true, NC><<<GL_FF/128, 256, sizeof(gl_ffn3_mem), st>>>(m);
            else                 gl_glu<NC><<<GL_FF/32, 64, 0, st>>>(m);
        }
        if (WIDE) {
            if (y.down.f == GL_F8) gl_quant_rows<true, true><<<dim3(20, n), 128, 0, st>>>(e->ff, yo(78), 78, sd);
            else         gl_quant_rows<true><<<dim3(20, n), 128, 0, st>>>(e->ff, yo(78), 78, nullptr);
        }
        parts = !WIDE && gl_in_parts(y.down);
        if (WIDE) gl_mul_read(st, {{y.down, e->h, GL_EMBD}}, nullptr, yo(78), sd, n, 78);
        else if (y.down.f == GL_FL) {
            const gl_low_args a = {{{y.down.w, e->h, GL_EMBD/32, y.down.type}}, 1, e->ffew.few, 78};
            gl_launch_low<NC, false>(st, a, gl_down_shape());
        } else if (parts) {
            const gl_mats m = {{{y.down.w, e->h, GL_EMBD/16}}, 1, nullptr, e->ffew.few, 78};
            gl_ffn3<false, NC><<<3*GL_EMBD/256, 256, sizeof(gl_ffn3_mem), st>>>(m);
        } else gl_mul_few<NC>(st, y.down, e->ffew, sd, e->h, GL_EMBD, 78);
        gl_mark(st, "reste");
        h = e->h; wp = y.pfn;
    }
}

#endif

// Final norm of nr rows starting at row r0, head, candidates.  wide: after a batch, whose h is not in parts.
template <int NC = GL_TCG>
static void gl_head(glm_engine *e, int r0, int nr, bool wide) {
    const cudaStream_t st = e->st;
    const gl_resid_args a = {e->x + (int64_t)r0*GL_EMBD, e->h + (int64_t)r0*GL_EMBD, e->l[GL_NL - 1].pfn, e->out_norm,
                             e->x + (int64_t)r0*GL_EMBD, e->few, 1e-8f, 1e-5f, e->part_ff};
    if (!wide && gl_in_parts(e->l[GL_NL - 1].down)) gl_resid<false, true, 3><<<nr, 832, 0, st>>>(a);
    else if (gl_head_sub(e->head)) gl_resid<false, true><<<nr, 832, 0, st>>>(a);
    else gl_resid<false><<<nr, 832, 0, st>>>(a);
    gl_mul_head<NC>(e, e->logits);
    gl_topk<<<nr, 1024, 0, st>>>(e->logits, e->cmax, e->cand, 64);
    cudaMemcpyAsync(e->hcand, e->cand, nr*sizeof(gl_cand), cudaMemcpyDeviceToHost, st);
}

// Embeddings of n tokens -> x.  norm: for the target.
static void gl_tokens(glm_engine *e, int n, const int *tok, bool norm) {
    if (e->embd_host && e->embd_q2k) gl_embed_q2k<<<n, 832, 0, e->st>>>((const uint8_t *)e->embd_host, tok, e->x, norm);
    else if (e->embd_host) gl_embed_bf16<<<n, 832, 0, e->st>>>((const uint4 *)e->embd_host, tok, e->x, norm);
    else gl_embed<<<n, 832, 0, e->st>>>(e->embd, tok, e->x, norm);
}

// A pass of 8*NC rows.  split: ranges of the keys of the global layers.
template <int NC>
static void gl_pass_rows(glm_engine *e, int split) {
    cudaMemcpyAsync(e->p, e->hp, sizeof(gl_params), cudaMemcpyHostToDevice, e->st);
    gl_commit<<<2*GL_NL, 256, 0, e->st>>>(e->cells, e->p);
    gl_tokens(e, NC*8, e->p->tok, true);
    gl_mark(e->st, "reste");
    gl_layers<false, NC>(e, NC*8, split);
    gl_head<NC>(e, 0, NC*8, false);
    gl_mark(e->st, "tete");
}
template <int NC>
static void gl_pass_of(glm_engine *e, int nc, int split) {
    if constexpr (NC > 0) { if (nc == NC) gl_pass_rows<NC>(e, split); else gl_pass_of<NC - 1>(e, nc, split); }
}
static int gl_build_pass(glm_engine *e, cudaGraphExec_t *to, int nc, bool far) {
    cudaGraph_t g;
    GL_CK(cudaStreamBeginCapture(e->st, cudaStreamCaptureModeThreadLocal));
    gl_pass_of<GL_CG>(e, nc, far ? GL_SPLIT_MAX : GL_SPLIT_LOCAL);
    GL_CK(cudaStreamEndCapture(e->st, &g));
    GL_CK(cudaGraphInstantiate(to, g, 0));
    GL_CK(cudaGraphDestroy(g));
    return 0;
}

// Target features of n rows (decode: the accepted rows) -> keys and values of the draft.
template <bool WIDE, int NC = GL_BLOCK/8>
static void gl_inject_rows(glm_engine *e, int n, const gl_params *p) {
    const cudaStream_t st = e->st;
    gl_caps c;
    for (int i = 0; i < 5; ++i) c.c[i] = e->cap[i];
    gl_yout y = WIDE ? e->wide : e->few;
    y.wide.nunits = 130;
    gl_quant_caps<WIDE><<<dim3(26, n), 160, 0, st>>>(c, p, y);
    if (WIDE) gl_mul_read(st, {{{e->fc, GL_F4}, e->h, GL_EMBD}}, nullptr, y, nullptr, n, 130); else gl_mul_few<NC>(st, e->fc, e->few, e->h, GL_EMBD, 130);
    y.wide.nunits = 26;
    const gl_resid_args ra = {e->h, nullptr, nullptr, e->enc_norm, nullptr, y, 0.0f, 1e-5f};
    gl_resid<WIDE><<<n, 832, 0, st>>>(ra);
    gl_inj_args ia = {};
    ia.p = p; ia.mask = GL_RING - 1; ia.decode = !WIDE;
    gl_mats m = {{}, 10, nullptr, e->few.few, 26};
    for (int i = 0; i < GL_DL; ++i) {
        float *k = e->ff + (int64_t)(2*i)*e->maxb*1024, *v = k + (int64_t)e->maxb*1024;
        ia.k[i] = k; ia.v[i] = v; ia.kw[i] = e->d[i].kn; ia.kc[i] = e->d[i].kv.k; ia.vc[i] = e->d[i].kv.v;
        m.s[2*i] = {e->d[i].k, k, 64}; m.s[2*i + 1] = {e->d[i].v, v, 64};
        if (WIDE) gl_mul_read(st, {{{e->d[i].k, GL_F4}, k, 1024}, {{e->d[i].v, GL_F4}, v, 1024}}, nullptr, y, nullptr, n, 26);
    }
#ifdef GL_AMD
    const auto s = [&](int i) { return gla_of(m.s[i].w, m.s[i].dst, 1024); };
    if (!WIDE) gla_few<2>(st, {s(0), s(1), s(2), s(3), s(4), s(5), s(6), s(7), s(8), s(9)}, false, e->few.few, nullptr, 26);
#else
    if (!WIDE) gl_few<2, 1, false, 2, 2, 4, NC><<<320, 64, 0, st>>>(m);
#endif
    gl_inject<<<dim3(GL_DL, n), 256, 0, st>>>(ia);
}

#ifdef GLM_DEBUG
#define GL_NAN(tag, ptr, cnt) do { if (getenv("GLM_NAN")) { std::vector<float> t_(cnt); cudaStreamSynchronize(e->st); cudaMemcpy(t_.data(), ptr, (size_t)(cnt)*4, cudaMemcpyDeviceToHost); \
    long nn_ = 0, f_ = -1; double s_ = 0; for (long i_ = 0; i_ < (long)(cnt); ++i_) { if (((*(uint32_t *)&t_[i_] >> 23) & 255) == 255) { ++nn_; if (f_ < 0) f_ = i_; } else s_ += (double)t_[i_]*t_[i_]; } \
    printf("%-10s couche %d : %ld NaN, premier %ld, rms %.4f\n", tag, i, nn_, f_, sqrt(s_/(cnt))); } } while (0)
#else
#define GL_NAN(tag, ptr, cnt) do {} while (0)
#endif
static const int GL_SPLIT_DRAFT = 9;

// The 16-position block [anchor, 15 x mask] through the draft, then the candidate lattice.
static void gl_draft_block(glm_engine *e) {
    const cudaStream_t st = e->st;
    const gl_params *p = e->dp;
    float *n = e->g, *dyn = e->k, *k = e->v, *v = e->v + GL_BLOCK*1024;
    const gl_yout none = {};
    gl_tokens(e, GL_BLOCK, p->tok, false);
    gl_conv_resid<<<GL_BLOCK, 832, 0, st>>>(e->x, nullptr, nullptr, nullptr, e->d[0].an, n, e->bf, none, nullptr);
    for (int i = 0; i < GL_DL; ++i) {
        const gl_dlayer &y = e->d[i];
        gl_mul_bf16<<<GL_DYN/16, 128, 0, st>>>(y.acp, e->bf, dyn, GL_DYN, GL_EMBD/16);
        GL_NAN("x", e->x, 16*GL_EMBD); GL_NAN("n", n, 16*GL_EMBD); GL_NAN("dyn", dyn, 16*GL_DYN);
        gl_conv_quant<<<dim3(13, GL_BLOCK), 64, 0, st>>>(n, dyn, y.acb, e->few);
#ifdef GL_AMD
        gla_few<2>(st, {gla_of(y.q, e->q, GL_QDIM), gla_of(y.k, k, 1024), gla_of(y.v, v, 1024)}, false, e->few.few, nullptr, 26);
#else
        const gl_mats m = {{{y.q, e->q, 256}, {y.k, k, 64}, {y.v, v, 64}}, 3, nullptr, e->few.few, 26};
        gl_few<2, 1, false, 2, 2, 4, 2><<<192, 64, 0, st>>>(m);
#endif
        GL_NAN("q", e->q, 16*GL_QDIM); GL_NAN("k", k, 16*1024); GL_NAN("v", v, 16*1024);
        const gl_dqkv_args qa = {e->q, k, v, y.qn, y.kn, e->qf, y.kv, p};
        gl_dqkv<<<dim3(3, GL_BLOCK), 256, 0, st>>>(qa);
        const gl_attn_args aa = {e->qf, y.kv, p, e->part, e->ms, GL_BLOCK, GL_SPLIT_DRAFT, true};
#ifdef GL_AMD
        gla_attend<false, 4>(st, dim3(1, GL_DNKV, GL_SPLIT_DRAFT), aa);
#else
        gl_attn<false, 4><<<dim3(1, GL_DNKV, GL_SPLIT_DRAFT), 256, 0, st>>>(aa);
#endif
        GL_NAN("ms", e->ms, 9*16*32*2);
        const gl_comb_args ca = {e->part, e->ms, nullptr, e->few, GL_BLOCK, GL_SPLIT_DRAFT, false};
        gl_combine<false><<<dim3(4, GL_BLOCK), 128, 0, st>>>(ca, nullptr);
        gl_mul_few<2>(st, y.o, e->few, e->h, GL_EMBD, 16);
        GL_NAN("attn_out", e->h, 16*GL_EMBD);
        gl_conv_resid<<<GL_BLOCK, 832, 0, st>>>(e->x, e->h, dyn + 832, y.acb + 2*GL_EMBD, y.fn, n, e->bf, none, nullptr);
        gl_mul_bf16<<<GL_DYN/16, 128, 0, st>>>(y.fcp, e->bf, dyn, GL_DYN, GL_EMBD/16);
        GL_NAN("dyn ffn", dyn, 16*GL_DYN);
        gl_conv_quant<<<dim3(13, GL_BLOCK), 64, 0, st>>>(n, dyn, y.fcb, e->few);
#ifdef GL_AMD
        gla_glu<2>(e, gla_of(y.up, e->ff, GL_FF), gla_of(y.gate, nullptr, GL_FF), false);
#else
        const gl_mats g = {{{y.up, nullptr, GL_FF/16}}, 1, y.gate, e->few.few, 26, e->ffew.few, e->part_ff, e->cnt_ff};
        gl_glu<2><<<GL_FF/32, 64, 0, st>>>(g);
#endif
        gl_mul_few<2>(st, y.down, e->ffew, e->h, GL_EMBD, 78);
        GL_NAN("ff", e->ff, 16*GL_FF); GL_NAN("down", e->h, 16*GL_EMBD);
        const bool last = i == GL_DL - 1;
        gl_conv_resid<<<GL_BLOCK, 832, 0, st>>>(e->x, e->h, dyn + 832, y.fcb + 2*GL_EMBD, last ? e->dnorm : e->d[i + 1].an, n, e->bf, last ? e->few : none, last && gl_head_sub(e->head) ? e->part_ff : nullptr);
    }
    gl_mul_head<2>(e, e->dlogits);
    gl_mul_bf16<<<GL_RANK/16, 128, 0, st>>>(e->sel_hidden, e->bf, dyn, GL_RANK, GL_EMBD/16);
    gl_topk<<<GL_BLOCK, 1024, 0, st>>>(e->dlogits, e->cmax, e->dcand, 16);
    gl_sort16<<<GL_BLOCK, 256, 0, st>>>(e->dcand, e->top16, 16);
    gl_select<<<GL_BLOCK - 1, 256, 0, st>>>(e->top16, dyn, e->pred, e->succ, p, e->lat);
    cudaMemcpyAsync(e->hlat, e->lat, GL_BLOCK*sizeof(gl_lattice), cudaMemcpyDeviceToHost, st);
}

extern "C" int glm_has_draft(const glm_engine *e) { return e->has_draft; }
extern "C" int glm_draft(glm_engine *e, int anchor, int pos, const int *acc, int n_acc) {
    if (!e->has_draft || n_acc < 0 || n_acc > GL_BLOCK || pos < n_acc) return -1;
    gl_params *p = e->hdp;
    p->pos0 = pos; p->n = GL_BLOCK; p->n_acc = n_acc; p->pos_acc = pos - n_acc;
    for (int i = 0; i < GL_BLOCK; ++i) {
        p->tok[i] = i ? GL_MASK_TOKEN : anchor; p->depth[i] = i; p->anc[i] = 0xFFFF; p->acc[i] = i < n_acc ? acc[i] : 0;
    }
#ifdef GLM_DEBUG
    if (getenv("GLM_NAN")) { cudaMemcpy(e->dp, e->hdp, sizeof(gl_params), cudaMemcpyHostToDevice); gl_inject_rows<false>(e, GL_BLOCK, e->dp); gl_draft_block(e); GL_CK(cudaStreamSynchronize(e->st)); return 0; }
#endif
    if (!gl_graphs) {                                           // plain launches
        cudaMemcpyAsync(e->dp, e->hdp, sizeof(gl_params), cudaMemcpyHostToDevice, e->st);
        gl_inject_rows<false>(e, GL_BLOCK, e->dp);
        gl_draft_block(e);
        GL_CK(cudaStreamSynchronize(e->st));
        GL_CK(cudaGetLastError());
        return 0;
    }
    if (!e->draft) {                                            // at the start: gl_warm
        cudaGraph_t g;
        GL_CK(cudaStreamBeginCapture(e->st, cudaStreamCaptureModeThreadLocal));
        cudaMemcpyAsync(e->dp, e->hdp, sizeof(gl_params), cudaMemcpyHostToDevice, e->st);
        gl_inject_rows<false>(e, GL_BLOCK, e->dp);
        gl_draft_block(e);
        GL_CK(cudaStreamEndCapture(e->st, &g));
        GL_CK(cudaGraphInstantiate(&e->draft, g, 0));
        GL_CK(cudaGraphDestroy(g));
    }
    GL_CK(cudaGraphLaunch(e->draft, e->st));
    GL_CK(cudaStreamSynchronize(e->st));
    return 0;
}
// The accepted rows of the last pass into the draft, without drafts: before a line, and after one that is longer than a block.
extern "C" int glm_feed(glm_engine *e, int pos, const int *acc, int n_acc) {
    if (!e->line || n_acc < 1 || n_acc > GL_ROWS || pos < n_acc) return -1;
    gl_params *p = e->hdp;
    p->pos0 = pos; p->n = GL_ROWS; p->n_acc = n_acc; p->pos_acc = pos - n_acc;
    for (int i = 0; i < GL_ROWS; ++i) { p->tok[i] = p->depth[i] = 0; p->anc[i] = 0; p->acc[i] = i < n_acc ? acc[i] : 0; }
    if (!gl_graphs) {
        cudaMemcpyAsync(e->dp, e->hdp, sizeof(gl_params), cudaMemcpyHostToDevice, e->st);
        gl_inject_rows<false, GL_CG>(e, GL_ROWS, e->dp);
        GL_CK(cudaStreamSynchronize(e->st));
        GL_CK(cudaGetLastError());
        return 0;
    }
    if (!e->feed) {                                             // at the start: gl_warm
        cudaGraph_t g;
        GL_CK(cudaStreamBeginCapture(e->st, cudaStreamCaptureModeThreadLocal));
        cudaMemcpyAsync(e->dp, e->hdp, sizeof(gl_params), cudaMemcpyHostToDevice, e->st);
        gl_inject_rows<false, GL_CG>(e, GL_ROWS, e->dp);
        GL_CK(cudaStreamEndCapture(e->st, &g));
        GL_CK(cudaGraphInstantiate(&e->feed, g, 0));
        GL_CK(cudaGraphDestroy(g));
    }
    GL_CK(cudaGraphLaunch(e->feed, e->st));
    GL_CK(cudaStreamSynchronize(e->st));                        // the next draft writes the same parameters
    return 0;
}
extern "C" const glm_lattice *glm_lattices(const glm_engine *e) { return (const glm_lattice *)e->hlat; }

extern "C" int glm_pass(glm_engine *e, const int *tok, const int *depth, const uint32_t *anc, int n, int pos0, const int *acc, int n_acc) {
    const bool line = n > GL_TREE;
    if (n < 1 || n > e->rows || n_acc < 0 || n_acc > e->rows || pos0 < n_acc || pos0 + (line ? GL_ROWS : GL_TREE) > e->ctx) return -1;
    gl_params *p = e->hp;
    p->pos0 = pos0; p->n = n; p->n_acc = n_acc; p->pos_acc = pos0 - n_acc;
    for (int i = 0; i < GL_ROWS; ++i) {
        p->tok[i] = i < n ? tok[i] : 0; p->depth[i] = i < n ? depth[i] : 0; p->anc[i] = i < n ? anc[i] : 1u << i;
        p->acc[i] = i < n_acc ? acc[i] : 0;
    }
    const int which = pos0 > GLM_FAR ? (n + 7)/8 : 0, nc = line ? GL_CG : which ? which : GL_TCG;
#ifdef GLM_DEBUG
    if (gl_marks) { gl_mark(e->st, "debut"); gl_pass_of<GL_CG>(e, nc, which ? GL_SPLIT_MAX : GL_SPLIT_LOCAL); GL_CK(cudaStreamSynchronize(e->st)); return 0; }
#endif
    if (!gl_graphs) {
        gl_pass_of<GL_CG>(e, nc, which ? GL_SPLIT_MAX : GL_SPLIT_LOCAL);
        GL_CK(cudaStreamSynchronize(e->st));
        GL_CK(cudaGetLastError());
        return 0;
    }
    cudaGraphExec_t *const g = line ? &e->lines[which != 0] : &e->pass[which];
    if (!*g && gl_build_pass(e, g, nc, which != 0)) return -1;
    GL_CK(cudaGraphLaunch(*g, e->st));
    GL_CK(cudaStreamSynchronize(e->st));
    return 0;
}

// Reads m <= maxb positions: tokens, or the rows of the encoded image.
static int gl_read(glm_engine *e, const int *tok, int m, int pos, bool head, bool inject) {
    GL_CK(cudaStreamSynchronize(e->st));
    memset(e->hp, 0, sizeof(gl_params));
    e->hp->pos0 = pos; e->hp->n = m;
    GL_CK(cudaMemcpyAsync(e->p, e->hp, sizeof(gl_params), cudaMemcpyHostToDevice, e->st));
    if (tok) {
        memcpy(e->hptok, tok, (size_t)m*sizeof(int));
        GL_CK(cudaMemcpyAsync(e->ptok, e->hptok, (size_t)m*sizeof(int), cudaMemcpyHostToDevice, e->st));
        gl_tokens(e, m, e->ptok, true);
    } else gl_v_rows<<<m, 832, 0, e->st>>>(e->vis->out, e->x);
    gl_layers<true>(e, m, 1);
    if (head) gl_head(e, m - 1, 1, true);
    if (inject) gl_inject_rows<true>(e, m, e->p);
    GL_CK(cudaGetLastError());
    return 0;
}

// The draft reads all that its ring still holds of a call, not only its window: the conversation may go back, or be
// saved, and what this call left out would be text of another one.
extern "C" int glm_prefill(glm_engine *e, const int *tok, int n, int pos) {
    if (n < 1 || pos < 0 || pos + n > e->ctx) return -1;
    for (int o = 0; o < n; o += e->maxb) {
        const int m = std::min(e->maxb, n - o);
        if (gl_read(e, tok + o, m, pos + o, o + m == n, e->has_draft && n - (o + m) < GL_RING)) return -1;
    }
    GL_CK(cudaStreamSynchronize(e->st));
    return 0;
}

#include "cuda/glimmer/encode.cuh"
#include "cuda/glimmer/state.cuh"

extern "C" const glm_cand *glm_cands(const glm_engine *e) { return (const glm_cand *)e->hcand; }
extern "C" int glm_logits(glm_engine *e, int row, float *out) {
    if (row < 0 || row >= e->rows) return -1;
    GL_CK(cudaMemcpy(out, e->logits + (int64_t)row*GL_VOCAB, GL_VOCAB*sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}
#ifdef GLM_DEBUG
extern "C" int glm_dump(glm_engine *e, char what, float *out, size_t n) {
    const void *p = what == 'x' ? (void *)e->x : what == 'h' ? (void *)e->h : what == 'q' ? (void *)e->q : what == 'k' ? (void *)e->k :
                    what == 'v' ? (void *)e->v : what == 'g' ? (void *)e->g : what == 'f' ? (void *)e->ff : what == 'Q' ? (void *)e->qf : (void *)e->part;
    GL_CK(cudaMemcpy(out, p, n*4, cudaMemcpyDeviceToHost));
    return 0;
}
#endif
extern "C" size_t glm_vram(const glm_engine *e) { return e->vram; }

// ---- open and close ------------------------------------------------------------------------------
static void gl_drop_passes(glm_engine *e) {                     // the graphs that know where the caches are
    for (cudaGraphExec_t *g : {&e->pass[0], &e->lines[0]}) for (int i = 0; i < (g == e->lines ? 2 : 1 + GL_TCG); ++i) { if (g[i]) cudaGraphExecDestroy(g[i]); g[i] = nullptr; }
}
extern "C" void glm_close(glm_engine *e) {
    if (!e) return;
    if (e->st) cudaStreamSynchronize(e->st);
    gl_drop_passes(e);
    for (cudaGraphExec_t g : {e->draft, e->feed}) if (g) cudaGraphExecDestroy(g);
    for (void *p : e->dev) cudaFree(p);
    for (void *p : e->host) cudaFreeHost(p);
    if (e->st) cudaStreamDestroy(e->st);
    delete e->vis;
    delete e;
}

// The caches of the text model for ctx tokens: the only memory that follows the context.
static size_t gl_cell(int layer) { return 2*(layer % 4 == 3 ? GL_Q4V : GL_F16V); }
static size_t gl_cache_bytes(int ctx) {
    size_t total = 0;
    for (int i = 0; i < GL_NL; ++i) total += 2*gl_cell(i)*((size_t)(i % 4 == 3 ? ctx + GL_ROWS : GL_RING) + GL_ROWS);
    return total;
}
static bool gl_caches(glm_engine *e) {
    const size_t total = gl_cache_bytes(e->ctx);
    size_t cell[GL_NL];
    for (int i = 0; i < GL_NL; ++i) cell[i] = gl_cell(i);
    char *kv;
    gl_cells *const hc = e->hcells;
    if (!gl_new(e, kv, total) || !gl_zero(e, kv, total)) return false;
    e->kv = kv;
    for (int i = 0; i < GL_NL; ++i) {
        const bool glob = i % 4 == 3;
        const size_t n = glob ? e->ctx + GL_ROWS : GL_RING;
        gl_kv &c = e->l[i].kv;
        c.k = kv; c.v = kv + n*cell[i]; c.pk = c.v + n*cell[i]; c.pv = c.pk + GL_ROWS*cell[i]; kv = c.pv + GL_ROWS*cell[i];
        c.mask = glob ? -1 : GL_RING - 1; c.window = glob ? 0 : GL_WINDOW; c.q4 = glob; c.nkv = 2;
        hc[2*i] = {c.k, c.pk, (int)cell[i], c.mask}; hc[2*i + 1] = {c.v, c.pv, (int)cell[i], c.mask};
    }
    return e->dry || cudaMemcpy(e->cells, hc, 2*GL_NL*sizeof(gl_cells), cudaMemcpyHostToDevice) == cudaSuccess;
}
static bool gl_buffers(glm_engine *e) {
    const size_t B = e->maxb;
    if (!gl_new(e, e->cells, 2*GL_NL) || !gl_pin(e, e->hcells, 2*GL_NL) || !gl_caches(e)) return false;
    if (e->has_draft) {
        const size_t cell = GL_DNKV*GL_F16V, n = GL_RING + GL_ROWS;
        char *b;
        if (!gl_new(e, b, 2*GL_DL*cell*n) || !gl_zero(e, b, 2*GL_DL*cell*n)) return false;
        for (gl_dlayer &y : e->d) {
            y.kv = {b, b + n*cell, b + GL_RING*cell, b + (n + GL_RING)*cell, GL_RING - 1, GL_WINDOW, 0, GL_DNKV};
            b += 2*n*cell;
        }
        if (!gl_new(e, e->cap[0], 5*B*GL_EMBD)) return false;
        for (int i = 1; i < 5; ++i) e->cap[i] = e->cap[0] + i*B*GL_EMBD;
        if (!gl_new(e, e->dp, 1) || !gl_pin(e, e->hdp, 1) || !gl_new(e, e->bf, (size_t)(GL_EMBD/16)*64) || !(e->line || gl_new(e, e->dlogits, (size_t)GL_TREE*GL_VOCAB)) ||
            !gl_new(e, e->dcand, GL_ROWS) || !gl_new(e, e->top16, GL_ROWS) || !gl_new(e, e->lat, GL_ROWS) || !gl_pin(e, e->hlat, GL_ROWS)) return false;
    }
    const size_t units = e->has_draft ? 130 : 78;
    const size_t part = std::max((size_t)GL_SPLIT_MAX*e->rows, B);
    const bool ok = gl_new(e, e->p, 1) && gl_pin(e, e->hp, 1) && gl_new(e, e->ptok, B) && gl_pin(e, e->hptok, B) &&
        gl_new(e, e->x, B*GL_EMBD) && gl_new(e, e->h, B*GL_EMBD) && gl_new(e, e->q, B*GL_QDIM) && gl_new(e, e->g, B*GL_QDIM) &&
        gl_new(e, e->k, B*256) && gl_new(e, e->v, B*256) && gl_new(e, e->ff, B*GL_FF) && gl_new(e, e->qf, B*GL_QDIM/2) &&
        gl_new(e, e->part, part*GL_QDIM/2) && gl_new(e, e->ms, part*GL_NHEAD) &&
        gl_new(e, e->few.few, units*GL_CG*GL_Y_INT4) && gl_new(e, e->ffew.few, units*GL_CG*GL_Y_INT4) &&
        gl_new(e, e->part_ff, units*GL_ROWS*8) && gl_new(e, e->cnt_ff, units) && gl_zero(e, e->cnt_ff, units*sizeof(int)) && gl_new(e, e->wide.wide.q, B/8*units*GL_YW_INTS) && gl_new(e, e->wide.wide.s, B*units) &&
        gl_new(e, e->logits, (size_t)e->rows*GL_VOCAB) && gl_new(e, e->cmax, (size_t)GL_ROWS*GL_NCHUNK) &&
        gl_new(e, e->cand, GL_ROWS) && gl_pin(e, e->hcand, GL_ROWS);
    if (e->line) e->dlogits = e->logits;                        // those of the drafts are read before the pass that follows
    return ok;
}

// What an engine takes on the card, known before minutes of reading: weights, buffers, and what gl_warm was seen to add.
static const size_t GL_CODE = (size_t)24 << 20, GL_CODE_V = (size_t)8 << 20;      // the kernels, those of the images
static bool gl_kind(glm_engine *e, const glf_file *f) {         // the sizes of the buffers follow the format of the model
    e->line = gl_line_on && e->has_draft && GL_ROWS > GL_TREE; e->rows = e->line ? GL_ROWS : GL_TREE;
    const glf_tensor *t = glf_find(f, "blk.0.ffn_up.weight");
    const bool low = gl_low_file(f);
    e->small = low || (t && t->type == GLF_IQ3_S);
    e->maxb = low ? GL_MAXB_LOW : e->small ? GL_MAXB_SMALL : GL_MAXB; e->lseg = e->small ? GL_LSEG/2 : GL_LSEG;
    return e->small;
}
static size_t gl_weights(const glf_file *f) {
    size_t n = 0;
    for (int i = 0; f && i < f->nt; ++i) if (!gl_on_host(&f->t[i])) n += (gl_packed_size(f, &f->t[i]) + 255) & ~(size_t)255;
    return n;
}
// Buffers for ctx tokens; with images, theirs and the weights that the encoder keeps on the card.  0: no memory.
static size_t gl_need(const glm_engine *e, size_t weights, int ctx, const size_t *vision) {
    glm_engine d = {};
    d.dry = true; d.ctx = ctx; d.has_draft = e->has_draft; d.small = e->small; d.maxb = e->maxb; d.lseg = e->lseg; d.line = e->line; d.rows = e->rows;
    gl_vision v = {};
    bool ok = gl_buffers(&d);
    if (ok && vision) { d.vis = &v; ok = gl_v_buffers(&d) && gl_dev(&d, *vision + GL_CODE_V); }
    for (void *p : d.host) free(p);
    return ok ? weights + d.vram + GL_CODE + GL_SPARE : 0;
}
static int gl_mib(size_t n) { return (int)((n + (1 << 20) - 1) >> 20); }
static bool gl_room(glm_engine *e, size_t weights) {
    size_t left = 0, all = 0;
    const size_t need = gl_need(e, weights, e->ctx, nullptr);
    if (!need) { snprintf(e->err, sizeof(e->err), "out of memory"); return false; }
    if (!gl_free(e, left, all)) return false;
    if (left >= need) return true;
    snprintf(e->err, sizeof(e->err), "not enough GPU memory: %d MiB needed, %zu free of %zu on %.80s", gl_mib(need), left >> 20, all >> 20, e->card);
    return false;
}

extern "C" int glm_room(const char *target, const char *draft, const char *vision, int ctx, int most, size_t margin, size_t *needed, size_t *left, char *err, size_t nerr) {
    glm_engine e = {};
    size_t bytes = 0, vis = 0, host = 0, all = 0; int found = -1;
    const char *const path[] = {target, draft, vision};
    *needed = *left = 0; e.has_draft = draft != nullptr;
    for (int i = 0; i < 3; ++i) {
        if (!path[i]) continue;
        glf_file *f = glf_open(path[i], err, nerr);
        if (!f) return -1;
        if (i == 0) gl_kind(&e, f);
        if (i < 2) bytes += gl_weights(f); else gl_v_sizes(f, e.small, vis, host);
        glf_close(f);
    }
    if (!gl_card(&e) || !gl_free(&e, *left, all)) { snprintf(err, nerr, "%s", e.err); return -1; }
    const int from = ctx ? ctx : most ? most : GLM_ROOM_MAX, to = ctx ? ctx : std::min(from, GLM_ROOM_MIN);
    for (int c = from; c >= to && found < 0; c /= 2) {
        *needed = gl_need(&e, bytes, c, vision ? &vis : nullptr);
        if (!*needed) { snprintf(err, nerr, "out of memory"); return -1; }
        if (*needed + margin <= *left) found = c;
        else if (margin) snprintf(err, nerr, "not enough GPU memory for %d tokens: %d MiB needed and %d of margin, %zu free of %zu on %.80s", c, gl_mib(*needed), gl_mib(margin), *left >> 20, all >> 20, e.card);
        else snprintf(err, nerr, "not enough GPU memory for %d tokens: %d MiB needed, %zu free of %zu on %.80s", c, gl_mib(*needed), *left >> 20, all >> 20, e.card);
    }
    return found;
}

// CUDA takes memory at the first use of a kernel and for each graph.  All of it is used once here, so that what is free
// at the end of the start stays free, or the start says that there is too little.
static bool gl_try(glm_engine *e) {
    static const int reads[][2] = {{0, 0}, {1, 0}, {0, GLM_FAR}, {256, GLM_FAR}, {255, GLM_FAR}, {1, GLM_FAR}};   // tokens (0: a whole batch), position
    std::vector<int> tok((size_t)e->maxb);
    for (const auto &x : reads) {
        const int n = x[0] ? x[0] : e->maxb, pos = x[1] ? x[1] + 1 : 0;
        if (pos + n <= e->ctx && (gl_read(e, tok.data(), n, pos, true, e->has_draft) || cudaStreamSynchronize(e->st) != cudaSuccess)) return false;
    }
    int depth[GL_ROWS]; uint32_t anc[GL_ROWS];                   // the graphs
    for (int i = 0; i < GL_ROWS; ++i) { depth[i] = i; anc[i] = (2u << i) - 1; }
    if (e->has_draft && glm_draft(e, 0, 0, nullptr, 0)) return false;
    if (glm_pass(e, tok.data(), depth, anc, GL_TREE, 0, nullptr, 0)) return false;
    for (int n = 8; n <= GL_TREE && GLM_FAR + 1 + GL_TREE <= e->ctx; n += 8) if (glm_pass(e, tok.data(), depth, anc, n, GLM_FAR + 1, nullptr, 0)) return false;
    for (int far = 0; e->line && far < 2; ++far) {               // a line, and its rows into the draft
        const int pos = far ? GLM_FAR + 1 : 0;
        if (pos + GL_ROWS <= e->ctx && (glm_pass(e, tok.data(), depth, anc, GL_ROWS, pos, nullptr, 0) || glm_feed(e, pos + GL_ROWS, depth, GL_ROWS))) return false;
    }
    return true;
}

static bool gl_warm(glm_engine *e) { return gl_first(e, gl_try(e), "the first pass"); }

extern "C" int glm_setup(int line, int fit) {
    gl_line_on = line && GL_ROWS > GL_TREE; gl_fit_on = fit != 0;
    return gl_line_on;
}
// The step under ctx of those that glm_room tries.
static int gl_lower(int ctx) {
    int c = GLM_ROOM_MAX;
    while (c >= ctx) c /= 2;
    return c;
}
// Other caches, for fewer tokens, in the place of these: the weights and the other buffers stay.
static bool gl_shrink(glm_engine *e, int ctx) {
    if (cudaStreamSynchronize(e->st) != cudaSuccess) return false;
    gl_drop_passes(e);
    e->dev.erase(std::remove(e->dev.begin(), e->dev.end(), (void *)e->kv), e->dev.end());
    cudaFree(e->kv); e->kv = nullptr; e->vram -= gl_cache_bytes(e->ctx); e->ctx = ctx;
    return gl_caches(e) && gl_warm(e);
}
// Windows lets the memory of the card move while minutes of reading pass, and what no longer fits goes to the RAM without an
// error: so what is free is asked again once all has been used (gl_warm).
extern "C" int glm_fit(glm_engine *e, const char *vision, size_t margin, size_t *left, char *err, size_t nerr) {
    size_t all = 0, later = 0;
    if (vision) {                                               // the image encoder is not open yet: what it will take
        size_t card = 0, host = 0;
        glf_file *f = glf_open(vision, err, nerr);
        if (!f) return -1;
        gl_v_sizes(f, e->small, card, host); glf_close(f);
        glm_engine d = {}; gl_vision v = {};
        d.dry = true; d.has_draft = e->has_draft; d.small = e->small; d.vis = &v;
        const bool ok = gl_v_buffers(&d) && gl_dev(&d, card + GL_CODE_V);
        for (void *p : d.host) free(p);
        if (!ok) { snprintf(err, nerr, "out of memory"); return -1; }
        later = d.vram;
    }
    for (e->err[0] = 0; ; ) {
        if (!gl_free(e, *left, all)) break;
        *left = *left > later ? *left - later : 0;
        if (*left >= margin) return e->ctx;
        int c = gl_lower(e->ctx);
        while (c > GLM_ROOM_MIN && *left + gl_cache_bytes(e->ctx) - gl_cache_bytes(c) < margin) c /= 2;
        if (c < GLM_ROOM_MIN) {
            snprintf(e->err, sizeof(e->err), "not enough GPU memory: once loaded with %d tokens, %zu MiB left of %zu and %d of margin wanted", e->ctx, *left >> 20, all >> 20, gl_mib(margin)); break;
        }
        if (!gl_shrink(e, c)) break;
    }
    snprintf(err, nerr, "%s", e->err[0] ? e->err : cudaGetErrorString(cudaGetLastError()));
    return -1;
}

extern "C" glm_engine *glm_open(const char *target, const char *draft, int ctx, char *err, size_t nerr) {
    glm_engine *e = new glm_engine();
    e->ctx = ctx; e->has_draft = draft != nullptr;
    glf_file *f = glf_open(target, err, nerr), *df = f && draft ? glf_open(draft, err, nerr) : nullptr;
    if (!f || (draft && !df)) { glf_close(f); delete e; return nullptr; }
    gl_kind(e, f);
    const size_t total = gl_weights(f) + gl_weights(df);
    gl_loader l = {e, f, nullptr, nullptr, nullptr, nullptr, true};
    void *stage = nullptr, *dstage = nullptr;
    bool ok = gl_card(e) && gl_room(e, total) && cudaStreamCreateWithFlags(&e->st, cudaStreamNonBlocking) == cudaSuccess && gl_read_setup(e) && gl_new(e, e->arena, total) && gl_new(e, l.fail, 1) && gl_pin(e, l.hfail, 1);
    e->arena_size = total; e->weights = e->arena; e->weights_size = total;
    if (ok) {
        ok = gl_zero(e, e->arena, total) && gl_zero(e, l.fail, sizeof(int)) &&      // padding included in the fingerprint
            cudaHostAlloc(&stage, GL_STAGE, cudaHostAllocWriteCombined) == cudaSuccess && cudaMalloc(&dstage, GL_STAGE) == cudaSuccess;
        l.stage = (char *)stage; l.dstage = (char *)dstage;
        if (ok) { ok = gl_load_target(l); if (ok && df) { l.f = df; ok = gl_load_draft(l); } }
        if (stage) cudaFreeHost(stage);
        if (dstage) cudaFree(dstage);
    }
    glf_close(f); glf_close(df);
    if (!ok || !gl_buffers(e) || !gl_warm(e) || !(gl_fit_on || gl_spare(e))) {
        snprintf(err, nerr, "%s", e->err[0] ? e->err : cudaGetErrorString(cudaGetLastError()));
        glm_close(e); return nullptr;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { snprintf(err, nerr, "%s", cudaGetErrorString(cudaGetLastError())); glm_close(e); return nullptr; }
    return e;
}
