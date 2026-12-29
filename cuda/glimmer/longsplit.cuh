// Blocks of the long attention (longread.cuh): who takes which queries and which part of the keys.  Also compiled without CUDA,
// by tests/test_glimmer_split.cpp.
//
// The parts of a line are summed apart, then joined (gl_long_join): their number follows the card, and with it the rounding.
// Past GLM_FAR tokens the same seed can so give another text on another card.  Against a reference on the
// CPU without rounding (1,024 rows), the splits for 34, 36, 48, 128 and 170 processors were not measurably worse than that of
// an RTX 3090.
#pragma once
#define GL_LQ     12            // queries of a block, one per warp

// Lines: GL_LQ queries x a KV head.  The first 'full' lines, a multiple of the SMs, take a block each and read the segment
// together.  Each of the others is cut in pieces, one per SM.
struct gl_lwork { int lines, full, pieces; };
struct gl_lpart { int line, i, k; };            // part i of the k parts of a line
static gl_lwork gl_long_work(int nq, int sms) { const int l = (nq + GL_LQ - 1)/GL_LQ*2, r = l % sms; return {l, l - r, r ? sms : 0}; }
static __host__ __device__ __forceinline__ int gl_long_first(const gl_lwork &w, int line) {     // first block of a line
    return line <= w.full ? line : w.full + (line - w.full)*w.pieces/(w.lines - w.full);
}
static __host__ __device__ __forceinline__ gl_lpart gl_long_part(const gl_lwork &w, int id) {
    if (id < w.full) return {id, 0, 1};
    const int l = w.full + ((id - w.full + 1)*(w.lines - w.full) - 1)/w.pieces, b = gl_long_first(w, l);
    return {l, id - b, gl_long_first(w, l + 1) - b};
}
