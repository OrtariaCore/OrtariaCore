#pragma once
#include <stdint.h>

#define DS4_M5_VISION_MAX_LAYERS 64
#define DS4_M5_VISION_CACHE_MIB 608u
typedef struct {
    uint64_t attn_norm, q, k, v, out, ffn_norm, gate, up, down;
} ds4_m5_vit_layer;

/* Absolute GGUF offsets. Optional vectors use UINT64_MAX when absent. */
typedef struct {
    uint64_t patch, pre, post, merger, proj0, bias0, proj2, bias2;
    ds4_m5_vit_layer layer[DS4_M5_VISION_MAX_LAYERS];
    int layers, gelu_tanh;
    float eps, theta;
} ds4_m5_vit;

#ifdef __cplusplus
extern "C" {
#endif
/* The workspace is in three parts, each at a multiple of 256 bytes: their sizes, and where they are on the card (NULL: allocated for the
 * time of the image). */
void ds4_gpu_m5_vit_need(int width, int height, uint64_t bytes[3]);
int ds4_gpu_m5_vit_encode(const void *map, const ds4_m5_vit *weights,
                          const float *patches, int width, int height, float *embedding, void *const part[3]);
int ds4_gpu_m5_vit_pin(const void *start, uint64_t bytes);
#ifdef __cplusplus
}
#endif
