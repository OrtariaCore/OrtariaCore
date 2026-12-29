// The engine over imitated instructions, for tests/test_glimmer_amd_pass.py: a batch, a pass of 24 rows, one of 8, a draft, an image; what they leave.
// glimmer-amd-pass is the same on a card: <model> <draft or ""> <image encoder or ""> <results> [reference witness], what tests/test_glimmer_amd_pass.py kept.
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <algorithm>
#include <functional>
#ifdef GLA_GEN                       // the imitated generation, on the processor
#include "host_api.h"
#else
#define GL_AMD 1
#include "cuda_runtime.h"
static int shim_jobs;
#endif
static FILE *to;
static void put(const char *name, const float *v, size_t n);
static void write_(const char *name, const float *v, size_t n);
static void shim_noise(float *x, size_t n) {                            // SHIM_NOISE=0.001: each value changes by up to that part of it
    static const float a = getenv("SHIM_NOISE") ? atof(getenv("SHIM_NOISE")) : 0; static uint32_t r = 1;
    if (a > 0) for (size_t i = 0; i < n; ++i) { r = r*1664525u + 1013904223u; x[i] *= 1 + a*((int32_t)r/2147483648.0f); }
}
static int shim_step;
static void shim_stage(const char *what, int layer, const float *v, size_t n) { char t[32]; snprintf(t, sizeof t, "%d.%d %.11s", shim_step, layer, what); put(t, v, n); }
#include "ds4_glimmer_cuda.cu"
static void put(const char *name, const float *v, size_t n) {
    std::vector<float> here(n);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(here.data(), v, n*4, cudaMemcpyDeviceToHost) != cudaSuccess) { puts("the card failed"); exit(1); }
    write_(name, here.data(), n);
}
static void write_(const char *name, const float *v, size_t n) { char t[16] = {}; snprintf(t, sizeof t, "%s", name); const uint64_t k = n; fwrite(t, 1, 16, to); fwrite(&k, 8, 1, to); fwrite(v, 4, n, to); }
// The candidates of the sampler against the scores they come from: where the list is not given up (n < 0, the engine reads the scores), its
// values are those of its tokens and it has the k best.  Two codes are not compared here: a list that is nearly full is given up by one only.
static void cands(const char *name, const gl_cand *c, const float *x, int rows, int k) {
    std::vector<float> all((size_t)rows*GL_VOCAB); int lists = 0;
    if (cudaMemcpy(all.data(), x, all.size()*4, cudaMemcpyDeviceToHost) != cudaSuccess) { puts("the card failed"); exit(1); }
    for (int r = 0; r < rows; ++r) if (c[r].n >= 0) {
        float *const l = &all[(size_t)r*GL_VOCAB]; std::vector<float> v(c[r].v, c[r].v + std::min(c[r].n, GL_CAND)); bool ok = (int)v.size() == c[r].n && c[r].n >= k;
        for (int i = 0; ok && i < c[r].n; ++i) ok = c[r].id[i] >= 0 && c[r].id[i] < GL_VOCAB && l[c[r].id[i]] == v[i];
        std::sort(v.begin(), v.end(), std::greater<float>()); std::partial_sort(l, l + k, l + GL_VOCAB, std::greater<float>());
        if (!ok || !std::equal(l, l + k, v.begin())) { printf("FAIL: %s, row %d: not the best scores\n", name, r); exit(1); }
        ++lists;
    }
    printf("%s: %d lists of %d rows are right\n", name, lists, rows);
}
typedef std::map<std::string, std::vector<float>> results;
static results load(const char *path) {
    results r; char t[17] = {}; uint64_t k; FILE *f = fopen(path, "rb");
    while (f && fread(t, 1, 16, f) == 16 && fread(&k, 8, 1, f) == 1) { auto &v = r[t]; v.resize(k); if (fread(v.data(), 4, k, f) != k) break; }
    if (f) fclose(f);
    return r;
}
static double off(const std::vector<float> &a, const std::vector<float> &b) {
    double d = 0, n = 0;
    if (a.size() != b.size()) return INFINITY;
    for (size_t i = 0; i < a.size(); ++i) { d += (double)(a[i] - b[i])*(a[i] - b[i]); n += (double)a[i]*a[i]; }
    return sqrt(d/std::max(n, 1e-30));
}
static int compare(char **v) {
    results mine = load(v[4]), ref = load(v[5]), wit = load(v[6]); bool bad = ref.empty();
    for (auto &r : ref) {
        if (r.second.empty()) continue;         // "rows h" where the reference makes its last product in parts
        const double e = off(r.second, mine[r.first]), w = off(r.second, wit[r.first]); const bool ok = e <= std::max(0.0005, w); bad |= !ok;     // false when e is not a number
        printf("%s %-16s %8zu values, off by %.2g, the witness by %.2g\n", ok ? "ok  " : "FAIL", r.first.c_str(), r.second.size(), e, w);
    }
    puts(bad ? "FAIL" : "PASS"); return bad;
}
int main(int c, char **v) {
    char err[256] = "";
    shim_jobs = getenv("SHIM_JOBS") ? atoi(getenv("SHIM_JOBS")) : 1;
    glm_engine *const e = glm_open(v[1], v[2][0] ? v[2] : nullptr, 16384, err, sizeof err);
    if (!e) { puts(err); return 1; }
    to = fopen(v[4], "wb");
    const bool only = getenv("ONLY_IMAGE") != nullptr;          // the image in a process of its own: it is what takes longest
    int tok[64], depth[GL_ROWS], acc[4] = {0, 1, 3, 5}; uint32_t anc[GL_ROWS];
    for (int i = 0; i < 64; ++i) tok[i] = (i*977 + 13) % 4000;
    if (only) goto image;
    if (glm_prefill(e, tok, 21, 0)) return 1;
    put("batch x", e->x, 20*GL_EMBD); put("batch h", e->h, 20*GL_EMBD); put("batch logits", e->logits, GL_VOCAB);       // the last row went through the norm
    for (int i = 0; i < GL_ROWS; ++i) { const int up = i ? (i - 1)/2 : 0; depth[i] = i ? depth[up] + 1 : 0; anc[i] = 1u << i | (i ? anc[up] : 0); }
    ++shim_step;
    if (glm_pass(e, tok + 21, depth, anc, GL_ROWS, 21, nullptr, 0)) return 1;
    put("rows h", e->h, GL_ROWS*GL_EMBD*(gl_in_parts(e->l[GL_NL - 1].down) ? 0 : 1)); put("rows logits", e->logits, (size_t)GL_ROWS*GL_VOCAB); cands("rows best", e->hcand, e->logits, GL_ROWS, 64);
    if (e->has_draft) {
        if (glm_draft(e, 77, 24, acc, 3)) return 1;
        put("draft logits", e->dlogits, (size_t)GL_BLOCK*GL_VOCAB);
        static_assert(sizeof(gl_lattice) % 4 == 0, "lattice");
        put("draft h", e->h, GL_BLOCK*GL_EMBD);
    }
    ++shim_step;
    if (glm_pass(e, tok + 40, depth, anc, 5, 24, acc, 3)) return 1;     // three rows accepted
    put("next logits", e->logits, (size_t)5*GL_VOCAB);
image:
    if (v[3][0]) {                      // 34 x 2 patches: two windows
        if (glm_open_vision(e, v[3], err, sizeof err)) { puts(err); return 1; }
        std::vector<uint8_t> rgb(17*28*28*3); std::vector<float> rows(17*GL_EMBD);
        for (size_t i = 0; i < rgb.size(); ++i) { const int x = i/3 % 476, y = i/3/476; rgb[i] = (x*(i % 3 + 1)/3 + 2*y + ((x/9 + y/7) & 1)*60 + (i*7919 >> 5) % 23) & 255; }
        if (glm_encode(e, rgb.data(), 17, 1) || glm_image_rows(e, rows.data())) return 1;
        write_("image", rows.data(), rows.size());
        shim_step = 3;
        if (glm_prefill(e, tok, 21, 0)) return 1;
        shim_step = 4;
        if (glm_prefill_image(e, 21)) return 1;
        put("image x", e->x, 16*GL_EMBD);
    }
    fclose(to); puts("done");
    return c > 6 ? compare(v) : 0;
}
