// Launches of the products and of the attention on a Radeon: which order of the weights, which blocks.  tests/glimmer_amd_check.cu
// uses the same functions.
#pragma once
#include "mul.cuh"

// What was chosen for the card: gla_choose.  Lanes of a block: waves*32.  shares 0: from the size of the matrix.
// The defaults are not measured.  Tried on a card with tests/glimmer_amd_check.cu; changed without building:
//   DS4_GLIMMER_AMD_FEW=waves[,shares]            a few rows: waves of a block 2, 4 or 8, shares 1, 2, 4 or 8
//   DS4_GLIMMER_AMD_READ=waves[,shares[,across]]  a batch
//   DS4_GLIMMER_AMD_DOT=1                         dot products only, also on RDNA3 and RDNA4
//   DS4_GLIMMER_AMD_GRAPH=1                       a pass in a hipGraph, instead of plain launches
struct gla_shape { int waves, shares, across; };
static struct { int gen, order, cus; bool graph; gla_shape few, read; } gla_card = {10, GLA_D, 60, false, {4, 0, 1}, {4, 0, 1}};

static bool gla_pow2(int v, int most) { return v >= 1 && v <= most && !(v & (v - 1)); }
static bool gla_read_shape(const char *s, gla_shape &o) {
    gla_shape v = {o.waves, 0, o.across};
    if (!s || !*s) return true;
    if (sscanf(s, "%d,%d,%d", &v.waves, &v.shares, &v.across) < 1) return false;
    if (v.waves < 2 || !gla_pow2(v.waves, GLA_MAXWAVES) || (v.shares && !gla_pow2(v.shares, v.waves)) ) return false;
    v.across = std::min(v.across, v.waves);
    if (!gla_pow2(v.across, v.waves)) return false;
    o = v;
    return true;
}
static bool gla_on(const char *name) { const char *s = getenv(name); return s && *s && strcmp(s, "0"); }
// Returns what is wrong with the environment, or null.
static const char *gla_choose(int gen, int cus) {
    gla_card.gen = gen; gla_card.cus = cus > 0 ? cus : 1;
    gla_card.order = gen >= 11 && !gla_on("DS4_GLIMMER_AMD_DOT") ? GLA_W : GLA_D;
    gla_card.graph = gla_on("DS4_GLIMMER_AMD_GRAPH");
    gla_card.few = {4, 0, 1}; gla_card.read = {4, 0, gla_card.order == GLA_W ? 2 : 4};    // a record read from memory serves 64 columns
    if (!gla_read_shape(getenv("DS4_GLIMMER_AMD_FEW"), gla_card.few)) return "DS4_GLIMMER_AMD_FEW: waves[,shares], powers of 2, 2 to 8 waves";
    if (!gla_read_shape(getenv("DS4_GLIMMER_AMD_READ"), gla_card.read)) return "DS4_GLIMMER_AMD_READ: waves[,shares[,across]], powers of 2, 2 to 8 waves";
    return nullptr;
}

// Blocks of a launch.  With shares 0, those that leave the least to the last SIMD: `load` waves of a SIMD share its time, and a wave
// also pays about a unit for its end.  Fewer than 3 waves on a SIMD leave it waiting for the memory.
static int gla_cut(gla_args &a, gla_shape c, int M, int ranges) {
    const int mats = a.glu ? 2 : 1;
    int tiles = 0;
    for (int i = 0; i < (a.glu ? 1 : a.nseg); ++i) tiles += a.s[i].ntiles;
    if (c.shares*mats > c.waves) c.shares = c.waves/mats;
    if (!c.shares) {
        float least = 0;
        for (int s = 1; s*mats <= c.waves; s *= 2) {
            const int waves = tiles/M*ranges*mats*s, load = std::max((waves + gla_card.cus*2 - 1)/(gla_card.cus*2), 3);
            const float t = (float)load*((float)a.nunits/(float)s + 1.0f);
            if (!c.shares || t < least*0.97f) { c.shares = s; least = t; }
        }
    }
    const int slots = c.waves/(c.shares*mats);
    if (c.across > slots) c.across = slots;
    a.shares = c.shares; a.across = c.across;
    const int lines = slots/c.across;
    return (tiles/M + lines - 1)/lines*((ranges + c.across - 1)/c.across);
}
template <int ORD, bool WIDE, int CG> static void gla_go(hipStream_t st, gla_args a, gla_shape c) {
    constexpr int M = ORD == GLA_D ? 1 : 2;
    const int blocks = gla_cut(a, c, M, WIDE ? (a.ncols + 8*CG - 1)/(8*CG) : 1);
    const int mats = a.glu ? 2 : 1, smem = gla_smem<ORD, M, CG>(c.waves, c.waves/(a.shares*mats));
    const int fam = gla_family(a);
    if (fam < 0) { fprintf(stderr, "glimmer: compact and low-bit weights in one product\n"); abort(); }
    if (fam == 0)      gla_mul<0, ORD, WIDE, M, CG><<<blocks, c.waves*32, smem, st>>>(a);
    else if (fam == 1) gla_mul<1, ORD, WIDE, M, CG><<<blocks, c.waves*32, smem, st>>>(a);
    else if (fam == 2) gla_mul<2, ORD, WIDE, M, CG><<<blocks, c.waves*32, smem, st>>>(a);
    else               gla_mul<3, ORD, WIDE, M, CG><<<blocks, c.waves*32, smem, st>>>(a);
}
// A few rows: 8*NC columns.  glu: s[0] up, s[1] gate.
template <int NC> static void gla_few(hipStream_t st, std::initializer_list<gla_seg> s, bool glu, const int4 *y, const float *sub, int nunits) {
    gla_args a = {};
    for (const gla_seg &x : s) a.s[a.nseg++] = x;
    a.glu = glu; a.few = y; a.subf = sub; a.nunits = nunits; a.ncols = NC*8;
    if (gla_card.order == GLA_W) gla_go<GLA_W, false, NC>(st, a, gla_card.few); else gla_go<GLA_D, false, NC>(st, a, gla_card.few);
}
// A batch of n columns.
static void gla_read(hipStream_t st, std::initializer_list<gla_seg> s, bool glu, const gl_ywide &y, const void *sub, int n, int nunits) {
    gla_args a = {};
    for (const gla_seg &x : s) a.s[a.nseg++] = x;
    a.glu = glu; a.wide = y; a.wide.nunits = nunits; a.subw = (const uint32_t *)sub; a.nunits = nunits; a.ncols = n;
    if (gla_card.order == GLA_W) gla_go<GLA_W, true, 4>(st, a, gla_card.read); else gla_go<GLA_D, true, 2>(st, a, gla_card.read);
}
template <typename F> static void gla_low_as(int type, F f) {        // gl_low_as for the host
    switch (type) {
        case GL_1S: return f(gl_int<GL_1S>());     case GL_2XXS: return f(gl_int<GL_2XXS>()); case GL_2XS: return f(gl_int<GL_2XS>());
        case GL_2S: return f(gl_int<GL_2S>());     case GL_3XXS: return f(gl_int<GL_3XXS>()); case GL_3S: return f(gl_int<GL_3S>());
        case GL_4XS: return f(gl_int<GL_4XS>());   case GL_Q4K: return f(gl_int<GL_Q4K>());   case GL_Q5K: return f(gl_int<GL_Q5K>());
    }
}
// Blocks of a matrix file -> records in the order of the card, or in order D for the embedding, which gl_embed reads.
static void gla_pack(hipStream_t st, int type, int ntiles, const char *x, char *rec, int nunits, int *fail, bool plain) {
    if (gla_card.order == GLA_D || plain) {
        if (type == GL_R4) gl_pack<<<ntiles, 256, 0, st>>>(x, rec, nunits, fail);
        else gla_low_as(type, [&](auto t) { gl_low_pack<decltype(t)::value><<<ntiles, 256, 0, st>>>((const uint8_t *)x, (uint8_t *)rec, nunits); });
    } else if (type == GL_R4) gla_pack_w4<<<ntiles, 256, 0, st>>>(x, rec, nunits, fail);
    else gla_low_as(type, [&](auto t) { gla_pack_w<decltype(t)::value><<<ntiles, 256, 0, st>>>((const uint8_t *)x, (uint8_t *)rec, nunits); });
}
template <bool Q4, int NQ> static void gla_attend(hipStream_t st, dim3 blocks, const gl_attn_args &a) {
    if (gla_card.order == GLA_W) gla_attn<Q4, NQ, GLA_W><<<blocks, 256, 0, st>>>(a); else gla_attn<Q4, NQ, GLA_D><<<blocks, 256, 0, st>>>(a);
}
static void gla_v_attend(hipStream_t st, dim3 blocks, const uint32_t *q, const uint32_t *k, const uint32_t *v, uint2 *out, const gl_vwork *w) {
    if (gla_card.order == GLA_W) gla_v_attn<GLA_W><<<blocks, 256, 0, st>>>(q, k, v, out, w); else gla_v_attn<GLA_D><<<blocks, 256, 0, st>>>(q, k, v, out, w);
}
// The generation of a card from the name of its architecture; 0: not one of this build.
static int gla_gen(const char *arch) {
    if (!strncmp(arch, "gfx103", 6)) return 10;
    if (!strncmp(arch, "gfx110", 6)) return 11;
    if (!strncmp(arch, "gfx120", 6)) return 12;
    return 0;
}
