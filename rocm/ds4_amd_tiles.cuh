// The matrix instructions of RDNA3 and RDNA4 on tiles of 16 x 16 x 16, waves of 32, and which card this is.
//
// A lane gives row `lane % 16` of A and column `lane % 16` of B, 16 values of each; it gets 8 results of the column lane % 16.
//   RDNA3: the 16 values in every lane, lanes 16-31 as lanes 0-15; the rows it gets are 2*l + lane/16.
//   RDNA4: lanes 0-15 have values 0-7 and lanes 16-31 values 8-15; the rows it gets are l + 8*(lane/16).
// The layouts are those of cuda/mmq/mma.cuh (llama.cpp, MIT).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(DS4_AMD_NO_TILES)                               // tests/amd_probe.cu, to compare
#define DS4_AMD_TILES 0
#elif defined(__GFX12__)
#define DS4_AMD_TILES 12
#elif defined(__GFX11__)
#define DS4_AMD_TILES 11
#else
#define DS4_AMD_TILES 0
#endif

namespace ds4_amd {
// 10, 11 or 12: the generation of the card in use, asked once
static inline int generation(void) {
    static const int g = [] {
        int dev = 0; hipDeviceProp_t p;
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return 0;
        int v = 0;                                          // "gfx1100": all but the last two digits
        for (const char *c = strncmp(p.gcnArchName, "gfx", 3) ? "" : p.gcnArchName + 3; *c && *c != ':' && c[1] && c[1] != ':' && c[2] && c[2] != ':'; ++c) v = v*10 + (*c - '0');
        return v;
    }();
    return g;
}
static __device__ __forceinline__ int tile_row(int l, int lane) {
#if DS4_AMD_TILES == 11
    return 2*l + (lane >> 4);
#else
    return l + 8*(lane >> 4);
#endif
}
// where to keep something of row r so that a lane finds its 8 rows one after the other, from 8*(lane/16) on
static __device__ __forceinline__ int tile_place(int r) {
#if DS4_AMD_TILES == 11
    return (r & ~15) + (r & 1)*8 + ((r & 15) >> 1);
#else
    return r;
#endif
}
struct tile_i32 { int x[8]; };
struct tile_f32 { float x[8]; };
#if DS4_AMD_TILES
typedef int v8si __attribute__((__vector_size__(32), __aligned__(4)));
typedef float v8sf __attribute__((__vector_size__(32), __aligned__(4)));
#endif
#if DS4_AMD_TILES == 12
typedef int side_i8 __attribute__((__vector_size__(8)));     // what a lane gives of A or of B
typedef _Float16 side_f16 __attribute__((__vector_size__(16)));
#elif DS4_AMD_TILES == 11
typedef int side_i8 __attribute__((__vector_size__(16)));
typedef _Float16 side_f16 __attribute__((__vector_size__(32)));
#endif
#if DS4_AMD_TILES
enum { SIDE_WORDS = sizeof(side_i8)/4, HALF_WORDS = sizeof(side_f16)/4 };
// the first word a lane gives, of the 4 words of 16 int8; of the 8 words of 16 halves
static __device__ __forceinline__ int side_first(int lane) { return DS4_AMD_TILES == 12 ? (lane >> 4)*2 : 0; }
static __device__ __forceinline__ int half_first(int lane) { return DS4_AMD_TILES == 12 ? (lane >> 4)*4 : 0; }
static __device__ __forceinline__ void mma(tile_i32 &c, const side_i8 &a, const side_i8 &b) {
    v8si &v = reinterpret_cast<v8si &>(c);
#if DS4_AMD_TILES == 12
    v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, v, false);
#else
    v = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, v, false);
#endif
}
static __device__ __forceinline__ void mma(tile_f32 &c, const side_f16 &a, const side_f16 &b) {
    v8sf &v = reinterpret_cast<v8sf &>(c);
#if DS4_AMD_TILES == 12
    v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, v);
#else
    v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, v);
#endif
}
#endif
}  // namespace ds4_amd
