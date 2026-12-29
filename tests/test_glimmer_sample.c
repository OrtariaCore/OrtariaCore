// The draw: noise of every random number, what is not a number, and the distribution.
#include "../ds4_glimmer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef GLIMMER_OLD                                               // the noise as it was
static double glm_noise(uint64_t bits) { return -log(-log(((double)(bits >> 11) + 0.5)*0x1p-53)); }
#endif
static int bad;
#define CHECK(c, ...) do { if (!(c)) { bad++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); puts(""); } } while (0)
int main(void) {
    const uint64_t edge[] = {0, 1ull << 11, 1ull << 62, 1ull << 63, ~0ull - (1ull << 11), ~0ull << 11, ~0ull};
    double before = -INFINITY;
    for (int i = 0; i < 7; i++) { const double g = glm_noise(edge[i]); CHECK(isfinite(g), "noise of %016llx: %f", (unsigned long long)edge[i], g); CHECK(g >= before, "order"); before = g; }

    // logits with holes: the order they come in does not matter, and no hole is drawn
    const glm_sampling s = {.temp = 1.0f, .top_p = 0.95f, .top_k = 64, .seed = 7}; int differ = 0, holes = 0;
    for (int t = 0; t < 20000; t++) {
        glm_cand a = {0}, b = {0}, c = {0}; a.n = b.n = 64;
        for (int i = 0; i < 64; i++) { a.v[i] = i % 5 == t % 5 ? NAN : (float)(rand() % 2000)*0.01f; a.id[i] = 100 + i; }
        for (int i = 0; i < 64; i++) { const int j = (i*37 + t) % 64; b.v[i] = a.v[j]; b.id[i] = a.id[j]; }
        for (int i = 0; i < 64; i++) if (!isnan(a.v[i])) { c.v[c.n] = a.v[i]; c.id[c.n++] = a.id[i]; }
        const int x = glm_sample(&a, &s, (uint64_t)t), y = glm_sample(&b, &s, (uint64_t)t), z = glm_sample(&c, &s, (uint64_t)t);
        differ += x != y || x != z; holes += x < 100 || isnan(a.v[x - 100]);
    }
    CHECK(!differ && !holes, "of 20000 draws among logits with holes, %d depend on the order or on the holes, %d gave a hole", differ, holes);
    glm_cand n = {0}; n.n = 64; for (int i = 0; i < 64; i++) { n.v[i] = NAN; n.id[i] = i; }
    CHECK(glm_sample(&n, &s, 1) < 0, "a token out of nothing");

    // the noise follows the probabilities: chi square over 8 tokens, 7 degrees of freedom
    glm_cand p = {0}; p.n = 8; double w[8], z = 0; long got[8] = {0}; const long N = 400000; const glm_sampling u = {.temp = 1.0f, .top_p = 1.0f, .top_k = 64, .seed = 5101};
    for (int i = 0; i < 8; i++) { p.v[i] = 5.0f*(float)i; p.id[i] = i; z += w[i] = exp(20.0*tanh(5.0*i*0.1961161345243454/20.0)); }
    for (long t = 0; t < N; t++) got[glm_sample(&p, &u, (uint64_t)t)]++;
    double chi = 0; for (int i = 0; i < 8; i++) { const double e = (double)N*w[i]/z; chi += (got[i] - e)*(got[i] - e)/e; }
    CHECK(chi < 24.3, "chi square %.1f, 24.3 is passed once in a thousand", chi);
    printf(bad ? "glimmer sample: %.0f failures\n" : "glimmer sample: ok (chi square %.1f)\n", bad ? (double)bad : chi); return bad != 0;
}
