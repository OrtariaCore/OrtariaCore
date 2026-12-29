// Muse Glimmer 1.5 30B for Radeon RX 6000, 7000 and 9000: ds4_glimmer_cuda.cu with the kernels of rocm/glimmer.
// hipcc -x hip -DGL_AMD -Irocm/glimmer/include, without -ffast-math: the products add integers in the low bits of floats.
#ifndef GL_AMD
#define GL_AMD 1
#endif
#ifdef __FAST_MATH__
#error "ds4_glimmer_rocm.cu: compile without -ffast-math"
#endif
#include "../ds4_glimmer_cuda.cu"
