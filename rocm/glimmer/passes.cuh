// The passes of Glimmer on a Radeon: takes the place, in ds4_glimmer_cuda.cu, of the launches of the products, of the choice of the
// card, and of the layers.  Same buffers and same order of the work; what differs:
//   one kernel for all the products (mul.cuh); up and gate leave silu(gate)*up in ff, then quantized like any other activations
//   plain launches on one stream, waited for once at the end of a pass; hipGraph only when asked
#pragma once
#include "launch.cuh"
#include "../ds4_amd_chips.h"

static int gla_type(const gl_mat &m) { return m.f == GL_F4 ? GL_R4 : m.f == GL_F8 ? GL_Q4K : m.f == GL_F3 ? GL_3S : m.type; }
static bool gla_sub(const gl_mat &m) { return gla_mins(gla_type(m)); }      // needs the sums of the sub-blocks
static gla_seg gla_of(const gl_mat &m, float *dst, int nrows) { return {m.w, dst, nrows/16, gla_type(m)}; }
static gla_seg gla_of(const char *w, float *dst, int nrows) { return {w, dst, nrows/16, GL_R4}; }
static bool gl_in_parts(const gl_mat &) { return false; }                   // a product is whole when it leaves its kernel
static const bool gl_graphs = gla_on("DS4_GLIMMER_AMD_GRAPH");

struct gl_rmat { gl_mat m; float *dst; int nrows; };
template <int NC = GL_TCG> static void gl_mul_few(cudaStream_t st, const char *w, const gl_yout &y, float *dst, int nrows, int nunits) {
    gla_few<NC>(st, {gla_of(w, dst, nrows)}, false, y.few, nullptr, nunits);
}
template <int NC> static void gl_mul_few(cudaStream_t st, const gl_mat &w, const gl_yout &y, const void *sub, float *dst, int nrows, int nunits) {
    gla_few<NC>(st, {gla_of(w, dst, nrows)}, false, y.few, (const float *)sub, nunits);
}
// up and gate, then the activations of the down matrix.
template <int NC> static void gla_glu(glm_engine *e, const gla_seg &up, const gla_seg &gate, bool sub) {
    gla_few<NC>(e->st, {up, gate}, true, e->few.few, nullptr, 26);
    if (sub) gl_quant_rows<false, true><<<dim3(20, NC*8), 128, 0, e->st>>>(e->ff, e->ffew, 78, e->part_ff);
    else     gl_quant_rows<false><<<dim3(20, NC*8), 128, 0, e->st>>>(e->ff, e->ffew, 78, nullptr);
}
template <int NC> static void gl_mul_head(glm_engine *e, float *dst) {
    gla_few<NC>(e->st, {gla_of(e->head, dst, GL_VOCAB)}, false, e->few.few, e->part_ff, 26);
    gla_max<<<dim3((GL_VOCAB/64 + 255)/256, NC*8), 256, 0, e->st>>>(dst, e->cmax);
}
static void gl_mul_read(cudaStream_t st, std::initializer_list<gl_rmat> s, const char *, const gl_yout &y, const void *sub, int n, int nunits) {
    gla_args a = {};
    for (const gl_rmat &x : s) a.s[a.nseg++] = gla_of(x.m, x.dst, x.nrows);
    switch (a.nseg) {
        case 1: return gla_read(st, {a.s[0]}, false, y.wide, sub, n, nunits);
        case 2: return gla_read(st, {a.s[0], a.s[1]}, false, y.wide, sub, n, nunits);
        case 4: return gla_read(st, {a.s[0], a.s[1], a.s[2], a.s[3]}, false, y.wide, sub, n, nunits);
    }
    fprintf(stderr, "glimmer: %d matrices in a product\n", a.nseg); abort();
}

#define GL_MAXSM 512
#define GL_MAXSM_SMALL 256
// The card: its generation, its memory, and the shape of the launches.
static bool gl_card(glm_engine *e) {
    static char name[256];
    int n = 0, dev = 0; hipDeviceProp_t c;
    hipError_t r = hipGetDeviceCount(&n);
    if (r != hipSuccess || !n) { snprintf(e->err, sizeof(e->err), "no Radeon card that ROCm can use: %s", r != hipSuccess ? hipGetErrorString(r) : "none found"); return false; }
    if ((r = hipGetDevice(&dev)) != hipSuccess || (r = hipGetDeviceProperties(&c, dev)) != hipSuccess) { snprintf(e->err, sizeof(e->err), "cannot query the card: %s", hipGetErrorString(r)); return false; }
    snprintf(name, sizeof(name), "%.200s (%.40s)", c.name, c.gcnArchName); e->card = name;
    const int gen = gla_gen(c.gcnArchName);
    char why[400] = "not a card of this build";
    if (ds4_amd_refusal(c.gcnArchName, why, sizeof(why)) || !gen) { snprintf(e->err, sizeof(e->err), "%.40s: %s", c.name, why); return false; }
    if (c.totalGlobalMem < (size_t)11 << 30) {
        snprintf(e->err, sizeof(e->err), "%.80s has %zu MiB of memory: Muse Glimmer needs a card of 12 GB at least", name, (size_t)c.totalGlobalMem >> 20);
        return false;
    }
    if (const char *what = gla_choose(gen, c.multiProcessorCount)) { snprintf(e->err, sizeof(e->err), "%s", what); return false; }
    gl_sms = c.multiProcessorCount;
    if (gl_sms > (e->small ? GL_MAXSM_SMALL : GL_MAXSM)) { snprintf(e->err, sizeof(e->err), "%.80s has %d processors, more than this engine can use", name, gl_sms); return false; }
    return true;
}
static bool gl_read_setup(glm_engine *) { return true; }        // shared memory is asked for at the launch
static_assert(sizeof(gla_tiles) <= 65536 && 2*GL_LNT*sizeof(gl_ltile) <= 65536 && 6*(4*GL_CG*4)*128 <= 65536 && 6*64*128 <= 65536, "shared memory of a block");

// Reading far into the context over keys and values in INT8, as on a GeForce; DS4_GLIMMER_AMD_LONG=0: with gl_attn, in ranges.
static const bool gl_long_on = !getenv("DS4_GLIMMER_AMD_LONG") || gla_on("DS4_GLIMMER_AMD_LONG");
#ifdef GLM_DEBUG
static const int gl_far = getenv("GLM_FAR") ? atoi(getenv("GLM_FAR")) : GLM_FAR;
#else
static const int gl_far = GLM_FAR;
#endif
static constexpr bool gl_long_room(size_t maxb, size_t S, size_t sms) { return 2*S*32*2 + 2*S*2 + (maxb/GL_LQ*2 + 2 + sms)*GL_LQ*16*(128 + 2) <= maxb*GL_FF; }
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
#define gl_mark(st, what) (void)0

// 52 layers over n rows; decoding, n = 8*NC.  Leaves the last residual, not yet added, in x and h.
template <bool WIDE, int NC = GL_TCG>
static void gl_layers(glm_engine *e, int n, int gsplit) {
    const cudaStream_t st = e->st;
    const auto yo = [&](int nunits) { gl_yout y = WIDE ? e->wide : e->few; y.wide.nunits = nunits; return y; };
    // sub: where the sums of the sub-blocks go, for the types that have a min for each
    const auto resid = [&](const float *x, const float *h, const float *wp, const float *wn, float *xo, void *sub) {
        const gl_resid_args a = {x, h, wp, wn, xo, yo(26), 1e-8f, 1e-5f, sub};
        if (sub) gl_resid<WIDE, true><<<n, 832, 0, st>>>(a); else gl_resid<WIDE><<<n, 832, 0, st>>>(a);
    };
    void *const si = WIDE ? (void *)e->ff : (void *)e->part_ff, *const sd = WIDE ? (void *)e->part : (void *)e->part_ff;    // free at that point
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
        const bool sq = gla_sub(y.q) || gla_sub(y.g) || gla_sub(y.k) || gla_sub(y.v), so = gla_sub(y.o), sg = gla_sub(y.up) || gla_sub(y.gate), sn = gla_sub(y.down);
        resid(x, h, wp, y.an, xo, sq ? si : nullptr);
        x = xo;
        const std::initializer_list<gla_seg> qgkv = {gla_of(y.q, e->q, GL_QDIM), gla_of(y.g, e->g, GL_QDIM), gla_of(y.k, e->k, 256), gla_of(y.v, e->v, 256)};
        if (WIDE) gla_read(st, qgkv, false, e->wide.wide, si, n, 26); else gla_few<NC>(st, qgkv, false, e->few.few, (const float *)si, 26);
        const gl_qkv_args qa = {e->q, e->k, e->v, y.qn, y.kn, e->qf, y.kv, e->p, n, !WIDE};
        gl_qkv<<<dim3(3, n), 192, 0, st>>>(qa);
        const bool deep = WIDE && !y.kv.window && e->hp->pos0 + n > gl_far, lng = deep && n >= 256 && gl_long_on;
        const int ns = !WIDE ? (y.kv.window ? GL_SPLIT_LOCAL : gsplit) : deep && !lng ? std::min(GL_SPLIT_MAX, std::max(1, e->maxb/n)) : 1;
        const gl_attn_args aa = {e->qf, y.kv, e->p, e->part, e->ms, n, ns, !WIDE};
        if (lng) gl_attn_long(e, y.kv, n);
        else if (y.kv.q4) gla_attend<true, 16>(st, dim3((n + 7)/8, 2, ns), aa);
        else              gla_attend<false, 16>(st, dim3((n + 7)/8, 2, ns), aa);
        const gl_comb_args ca = {e->part, e->ms, e->g, yo(16), n, ns, y.kv.q4 != 0};
        if (so) gl_combine<WIDE, true><<<dim3(4, n), 128, 0, st>>>(ca, si); else gl_combine<WIDE><<<dim3(4, n), 128, 0, st>>>(ca, nullptr);
        if (WIDE) gla_read(st, {gla_of(y.o, e->h, GL_EMBD)}, false, e->wide.wide, si, n, 16);
        else gl_mul_few<NC>(st, y.o, e->few, si, e->h, GL_EMBD, 16);
        // up and gate: ff takes their result, so a batch has its sums in part
        resid(x, e->h, y.pan, y.fn, e->x, sg ? sd : nullptr);
        x = e->x;
        const gla_seg up = gla_of(y.up, e->ff, GL_FF), gate = gla_of(y.gate, nullptr, GL_FF);
        if (WIDE) gla_read(st, {up, gate}, true, e->wide.wide, sd, n, 26);
        else gla_few<NC>(st, {up, gate}, true, e->few.few, (const float *)sd, 26);
        const gl_yout yd = WIDE ? yo(78) : e->ffew;
        if (sn) gl_quant_rows<WIDE, true><<<dim3(20, n), 128, 0, st>>>(e->ff, yd, 78, sd); else gl_quant_rows<WIDE><<<dim3(20, n), 128, 0, st>>>(e->ff, yd, 78, nullptr);
        if (WIDE) gla_read(st, {gla_of(y.down, e->h, GL_EMBD)}, false, e->wide.wide, sd, n, 78);
        else gl_mul_few<NC>(st, y.down, e->ffew, sd, e->h, GL_EMBD, 78);
        h = e->h; wp = y.pfn;
    }
}
