// The draw: noise of every random number, what is not a number, and the distribution.  Then the proposals from the text.
#include "../ds4_glimmer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef GLIMMER_OLD                                               // the noise as it was
static double glm_noise(uint64_t bits) { return -log(-log(((double)(bits >> 11) + 0.5)*0x1p-53)); }
#endif
static int bad;
#define CHECK(c, ...) do { if (!(c)) { bad++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); puts(""); } } while (0)
// A passage of the text put in a tree: as many rows, still a tree in order of depth, no twins, and only less likely nodes gone.
static int has(const glm_tree *t, int parent, int tok) { for (int i = 1; i < t->n; i++) if (t->parent[i] == parent && t->tok[i] == tok) return i; return 0; }
static void follow(void) {
    long put = 0, whole = 0;
    for (int k = 0; k < 20000; k++) {
        glm_tree t = {.n = 1, .parent = {-1}, .anc = {1}}, u; const int rows = k % 50 ? GLM_ROWS : 1 + rand() % GLM_ROWS;
        while (t.n < rows) {                                        // rows in order of depth: a parent among those of the last two levels
            const int r = t.n, last = t.depth[r - 1], d = last && rand() % 3 ? last : last + 1 < GLM_BLOCK ? last + 1 : last;
            int p = r - 1; while (t.depth[p] != d - 1) p--;
            while (p && t.depth[p - 1] == d - 1 && rand() % 2) p--;
            t.tok[r] = 100 + r; t.depth[r] = d; t.parent[r] = p; t.anc[r] = t.anc[p] | 1u << r; t.logp[r] = t.logp[p] - (float)(rand() % 300)*0.01f; t.n++;
        }
        int path[GLM_BLOCK - 1], at = 0; const float first = 0.3f + (float)(rand() % 70)*0.01f;
        for (int i = 0; i < GLM_BLOCK - 1; i++) {                   // often the way of the tree for a while
            int c = 0; if (at >= 0 && rand() % 3) for (int j = 1; j < t.n; j++) if (t.parent[j] == at) c = j;
            path[i] = c ? t.tok[c] : 500 + i; at = c ? c : -1;
        }
        u = t; glm_tree_follow(&u, path, GLM_BLOCK - 1, first, 0.9f);
        int bad_rows = u.n != t.n || u.tok[0] != t.tok[0] || u.parent[0] != -1, cur = 0, n = 0;
        for (int i = 1; i < u.n; i++) {
            const int p = u.parent[i]; bad_rows |= p < 0 || p >= i || u.depth[i] != u.depth[p] + 1 || u.depth[i] < u.depth[i - 1] || u.depth[i] >= GLM_BLOCK || u.anc[i] != (u.anc[p] | 1u << i);
            for (int j = 1; j < i; j++) bad_rows |= u.parent[j] == p && u.tok[j] == u.tok[i];
        }
        for (int c; n < GLM_BLOCK - 1 && (c = has(&u, cur, path[n])); n++) cur = c;
        CHECK(!bad_rows, "tree %d is not one", k); if (bad_rows) return;
        int fresh = 0;                                              // as many new nodes as lost ones
        for (int i = 1; i < u.n; i++) fresh += u.tok[i] >= 500;
        for (int i = 1; i < t.n; i++) { int left = 0; for (int j = 1; j < u.n; j++) left |= u.tok[j] == t.tok[i]; if (!left) { fresh--; CHECK(t.logp[i] < 0.0f && t.logp[i] < logf(first), "tree %d lost a likely node", k); } }
        CHECK(!fresh, "tree %d", k); put += u.n > 1 && n; whole += n == GLM_BLOCK - 1;
    }
    CHECK(put > 1000 && whole > 100, "passages in %ld trees, whole in %ld", put, whole);
}
int main(void) {
    follow();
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
