// Images for Muse Glimmer 1.5: size in tokens and resampling.  The arithmetic follows Pillow's Lanczos resize, whose
// output the model was trained on: 8-bit passes, 22-bit weights, horizontal then vertical.
#include "ds4_glimmer.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void glm_image_grid(int width, int height, int *cols, int *rows) {
    const int cap = GLM_IMAGE_TOKENS;
    double r = (double)height/GLM_IMAGE_PATCH, c = (double)width/GLM_IMAGE_PATCH;
    const double wide = c/r;
    if (r*c > cap) { r = sqrt(cap/wide); c = r*wide; }
    const int rs[2] = {(int)floor(r), (int)ceil(r)}, cs[2] = {(int)floor(c), (int)ceil(c)};
    double best = 0.0;
    int br = 0, bc = 0;
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {               // the closest shape, then the most tokens
        if (rs[i] < 1 || cs[j] < 1 || rs[i]*cs[j] > cap) continue;
        const double d = fabs((double)rs[i]/cs[j] - (double)height/width);
        if (!br || d < best || (d == best && rs[i]*cs[j] > br*bc)) { br = rs[i]; bc = cs[j]; best = d; }
    }
    if (!br) {                                                              // very long strips
        br = (int)lround(r); bc = (int)lround(c);
        br = br < 1 ? 1 : br > cap ? cap : br; bc = bc < 1 ? 1 : bc > cap ? cap : bc;
    }
    *cols = bc; *rows = br;
}

typedef struct { int first, n; } span;
#define BITS 22
static double lanczos(double x) {
    if (x < -3.0 || x >= 3.0) return 0.0;
    if (x == 0.0) return 1.0;
    const double a = x*M_PI, b = a/3.0;
    return sin(a)/a*(sin(b)/b);
}
// Weights of the source pixels of each output pixel, *k per output.
static int32_t *weights(int in, int out, span *s, int *k) {
    const double scale = (double)in/out, f = scale < 1.0 ? 1.0 : scale, support = 3.0*f;
    const int n = (int)ceil(support)*2 + 1;
    int32_t *w = calloc((size_t)out*(size_t)n, sizeof(*w));
    double *t = malloc(sizeof(*t)*(size_t)n);
    if (!w || !t) { free(w); free(t); return NULL; }
    for (int i = 0; i < out; i++) {
        const double centre = (i + 0.5)*scale;
        int a = (int)(centre - support + 0.5), b = (int)(centre + support + 0.5);
        if (a < 0) a = 0;
        if (b > in) b = in;
        double sum = 0.0;
        for (int j = a; j < b; j++) sum += t[j - a] = lanczos((j - centre + 0.5)*(1.0/f));
        for (int j = a; j < b; j++) {
            const double v = (sum != 0.0 ? t[j - a]/sum : t[j - a])*(1 << BITS);
            w[(size_t)i*(size_t)n + (size_t)(j - a)] = (int32_t)(v < 0.0 ? v - 0.5 : v + 0.5);
        }
        s[i] = (span){a, b - a};
    }
    free(t);
    *k = n;
    return w;
}
static uint8_t clip(int32_t v) { v >>= BITS; return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

int glm_image_resize(uint8_t *out, const uint8_t *rgb, int width, int height, int cols, int rows) {
    const int w = cols*GLM_IMAGE_PATCH, h = rows*GLM_IMAGE_PATCH;
    const size_t row = (size_t)w*3;
    int kx = 0, ky = 0;
    uint8_t *mid = NULL;
    span *sx = malloc(sizeof(*sx)*(size_t)w), *sy = malloc(sizeof(*sy)*(size_t)h);
    int32_t *wx = NULL, *wy = NULL, *acc = malloc(sizeof(*acc)*row);
    int ok = sx && sy && acc;
    if (ok && w != width) {
        ok = (wx = weights(width, w, sx, &kx)) && (mid = malloc(row*(size_t)height));
        for (int y = 0; ok && y < height; y++) for (int x = 0; x < w; x++) {
            const uint8_t *p = rgb + ((size_t)y*(size_t)width + (size_t)sx[x].first)*3;
            const int32_t *k = wx + (size_t)x*(size_t)kx;
            int32_t r = 1 << (BITS - 1), g = r, b = r;
            for (int i = 0; i < sx[x].n; i++, p += 3) { r += p[0]*k[i]; g += p[1]*k[i]; b += p[2]*k[i]; }
            uint8_t *o = mid + (size_t)y*row + (size_t)x*3;
            o[0] = clip(r); o[1] = clip(g); o[2] = clip(b);
        }
    }
    const uint8_t *src = mid ? mid : rgb;
    if (ok && h == height) memcpy(out, src, row*(size_t)h);
    else if (ok) {
        ok = (wy = weights(height, h, sy, &ky)) != NULL;
        for (int y = 0; ok && y < h; y++) {
            for (size_t i = 0; i < row; i++) acc[i] = 1 << (BITS - 1);
            for (int j = 0; j < sy[y].n; j++) {
                const uint8_t *p = src + (size_t)(sy[y].first + j)*row;
                const int32_t k = wy[(size_t)y*(size_t)ky + (size_t)j];
                for (size_t i = 0; i < row; i++) acc[i] += p[i]*k;
            }
            for (size_t i = 0; i < row; i++) out[(size_t)y*row + i] = clip(acc[i]);
        }
    }
    free(mid); free(sx); free(sy); free(wx); free(wy); free(acc);
    return ok ? 0 : -1;
}
