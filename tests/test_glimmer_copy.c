// Passages that the text holds already (DS4_GLIMMER_COPY), without a model: the index against a plain search while the text goes on,
// goes back and changes; then replies on an engine whose logits follow from the words before a row, with and without the lines.
// The law does not round here, so the text must be the same one; the draft must be given every position once, in order.
#include "../ds4_glimmer.h"
#include "../ds4_glimmer_copy.h"
#include <stdbool.h>
#include <stdio.h>
static int bad;
#define CHECK(c, ...) do { const bool c_ = (c); bad += !c_; printf(c_ ? "ok   " : "FAIL "); printf(__VA_ARGS__); puts(""); } while (0)
static uint32_t mix(uint32_t h, uint32_t t) { h = (h ^ t)*0x9E3779B1u; h ^= h >> 15; h *= 0x85EBCA6Bu; return h ^ h >> 13; }

enum { ROOM = 20000 };
struct glm_engine { int text[ROOM], pos, fed, rows, tok[GLM_LINE], parent[GLM_LINE], lines, feeds, wrong; glm_cand c[GLM_LINE]; glm_lattice l[GLM_BLOCK]; int miss; };
// What the "model" wants after a and b: what followed them in the text read first.  Now and then a word of its own, from 9000 on, in
// the place of one of the passage, which then goes on.
static int follows(const glm_engine *e, int a, int b) {
    for (int i = 2; i < 3000; i++) if (e->text[i - 2] == a && e->text[i - 1] == b) return e->text[i];
    return 1000 + (int)(mix((uint32_t)a, (uint32_t)b) % 5000u);
}
static void law(glm_engine *e, glm_cand *c, int a, int b, int pos) {
    const uint32_t h = mix(mix((uint32_t)a, (uint32_t)b), 7); c->n = 64;
    for (int i = 0; i < 64; i++) { c->id[i] = (int)(mix(h, (uint32_t)i) % 6000u); c->v[i] = 20.0f - 0.2f*(float)i; }
    for (int i = 0; i < 64; i++) for (int j = 0; j < i; j++) if (c->id[i] == c->id[j]) c->id[i] = 7000 + i;
    const int next = a >= 9000 || b >= 9000 ? e->text[pos - 2500] : follows(e, a, b); for (int i = 1; i < 64; i++) if (c->id[i] == next) c->id[i] = 8000;
    c->id[1] = 9200 + pos % 100;                                 // at some places as likely as the other one
    c->id[0] = pos % e->miss == e->miss - 1 ? 9000 + pos % 100 : next; c->v[0] = 200.0f; c->v[1] = pos % 90 ? 20.0f : 199.0f;
}
static int before(const glm_engine *e, int row, int back) { for (; back && row >= 0; back--) row = e->parent[row]; return row >= 0 ? e->tok[row] : e->text[e->pos - 1 - back]; }
const glm_cand *glm_cands(const glm_engine *e) { return e->c; }
int glm_has_draft(const glm_engine *e) { (void)e; return 1; }
int glm_logits(glm_engine *e, int row, float *out) { (void)e; (void)row; (void)out; return -1; }
int glm_prefill(glm_engine *e, const int *tok, int n, int pos) { memcpy(e->text + pos, tok, (size_t)n*sizeof(int)); e->pos = e->fed = pos + n; law(e, e->c, tok[n - 2], tok[n - 1], e->pos); return 0; }
static void commit(glm_engine *e, int pos0, const int *acc, int n_acc) {
    int t[GLM_LINE]; for (int i = 0; i < n_acc; i++) t[i] = e->tok[acc[i]];
    if (pos0 - n_acc != e->pos) e->wrong++;
    memcpy(e->text + e->pos, t, (size_t)n_acc*sizeof(int)); e->pos = pos0;
}
static void inject(glm_engine *e, int pos, int n_acc) { if (pos - n_acc != e->fed) e->wrong++; e->fed = pos; }
int glm_feed(glm_engine *e, int pos, const int *acc, int n_acc) { (void)acc; if (n_acc < 1 || n_acc > GLM_LINE) e->wrong++; inject(e, pos, n_acc); e->feeds++; return 0; }
int glm_draft(glm_engine *e, int anchor, int pos, const int *acc, int n_acc) {
    if (n_acc > GLM_BLOCK) e->wrong++;
    inject(e, pos, n_acc);
    int a = n_acc ? e->tok[acc[n_acc - 1]] : e->pos == pos ? e->text[pos - 1] : e->tok[e->pos + 0 < pos ? pos - e->pos - 1 : 0], b = anchor;
    for (int d = 1; d < GLM_BLOCK; d++) {                        // guesses: right for a while
        const int k = follows(e, a, b); for (int i = 0; i < 16; i++) { e->l[d].id[i] = i ? 10000 + i : d % 5 ? k : 11000; for (int j = 0; j < 16; j++) e->l[d].s[i][j] = j ? 0.0f : 6.0f; }
        a = b; b = k;
    }
    return 0;
}
const glm_lattice *glm_lattices(const glm_engine *e) { return e->l; }
int glm_pass(glm_engine *e, const int *tok, const int *depth, const uint32_t *anc, int n, int pos0, const int *acc, int n_acc) {
    if (n > GLM_LINE || n < 1 || pos0 + n > ROOM) return -1;
    commit(e, pos0, acc, n_acc);
    if (e->fed != pos0) e->wrong++;                              // what the draft was not given would be lost: this pass takes its place
    if (n > GLM_ROWS) { e->lines++; for (int i = 0; i < n; i++) if (depth[i] != i || anc[i] != (2u << i) - 1) e->wrong++; }
    for (int i = 0; i < n; i++) { e->tok[i] = tok[i]; e->parent[i] = -1; for (int j = 0; j < i; j++) if (anc[i] >> j & 1) e->parent[i] = j; }
    for (int i = 0; i < n; i++) law(e, e->c + i, before(e, i, 1), tok[i], pos0 + depth[i] + 1);
    return 0;
}

static int plain(const int *t, int n, int next, int *at) {       // glc_find by hand
    int best = 0;
    for (int e = n - 1; e >= GLC_GROUP - 1; e--) if (t[e] == next) { int l = 1; while (l < GLC_MOST && l <= e && t[e - l] == t[n - l]) l++; if (l >= GLC_GROUP && l > best) { best = l; *at = e + 1; } }
    return best;
}
static void index_test(void) {
    enum { N = 6000 }; static int t[N + 1]; struct glm_copy *x = glm_copy_new(t, N); uint32_t r = 1; int n = 0, looks = 0, found = 0, same = 0;
    for (int turn = 0; turn < 3000; turn++) {
        r = mix(r, (uint32_t)turn); int fresh = 0;
        if (r % 50 == 0 && n > 100) { n -= 1 + (int)(r/50 % 90u); fresh = 1; }                       // back
        else if (r % 50 == 1 && n > 100) { const int p = (int)(r/50 % (uint32_t)n); t[p] ^= 1; fresh = 1; }     // another text from p on
        const int more = 1 + (int)(r/7 % 32u);
        if (n + more >= N) { n /= 2; fresh = 1; }
        const int from = n > 400 && r % 3 ? (int)(r/11 % (uint32_t)(n - 300)) : -1;
        for (int i = 0; i < more; i++) t[n + i] = from >= 0 ? t[from + i] : (int)(mix(r, (uint32_t)i) % 4u);    // few words: many groups alike
        n += more; if (!glc_know(x, n, fresh)) { CHECK(false, "memory"); return; }
        const int k = n - 300 > 0 ? n - 300 + (int)(r % 200u) : n - 1, next = t[k]; int a = -1, b = -1;
        const int l = glc_find(x, n, next, &a), m = plain(t, n, next, &b); looks++; found += m > 0;
        same += l == m && (!m || a == b || l < GLC_MOST);
        if (l > m) bad++;
    }
    CHECK(same > looks*95/100 && found > looks/8, "the index against a plain search: %d of %d the same (%d with a passage); the others lie past the %d looks", same, looks, found, GLC_LOOKS);
    int *all = malloc(sizeof(int) << GLC_BITS); memcpy(all, x->last, sizeof(int) << GLC_BITS);
    struct glm_copy *y = glm_copy_new(t, N); glc_know(y, n, 1);
    CHECK(!memcmp(all, y->last, sizeof(int) << GLC_BITS) && !memcmp(x->prev, y->prev, (size_t)n*sizeof(int)), "after all the turns back: the same index as one made at once");
    free(all); glm_copy_free(x); glm_copy_free(y);
}
static int reply(glm_engine *e, const int *doc, int n, bool copy, float temp, int *out, int want, glm_gen *g) {
    static int hist[ROOM]; memset(e, 0, sizeof *e); e->miss = 97; memcpy(e->text, doc, (size_t)n*sizeof(int)); memcpy(hist, doc, (size_t)n*sizeof(int));
    const glm_sampling s = {temp, 0.95f, 64, 11}; int made = 0, got[GLM_LINE], k = 1; struct glm_copy *c = copy ? glm_copy_new(hist, ROOM) : NULL;
    got[0] = glm_gen_start(g, e, doc, n, 0, &s); g->copy = c;
    while (made < want) { for (int i = 0; i < k && made < want; i++) { hist[n + made] = got[i]; out[made++] = got[i]; } if ((k = glm_gen_step(g, got, NULL)) < 1) break; }
    glm_copy_free(c); return made;
}
int main(void) {
    index_test();
    static int doc[4000], a[6000], b[6000]; glm_engine *e = malloc(sizeof *e); glm_gen g, h;
    for (int i = 0; i < 3000; i++) doc[i] = 100 + (int)(mix(3, (uint32_t)i) % 5000u);
    for (int i = 0; i < 40; i++) doc[3000 + i] = doc[500 + i];   // starts to say again what it read
    for (int t = 0; t < 2; t++) {
        const int n = reply(e, doc, 3040, false, (float)t, a, 2000, &g), lines = e->lines; const long p = g.passes; const int w = e->wrong;
        const int m = reply(e, doc, 3040, true, (float)t, b, 2000, &h);
        CHECK(n == 2000 && m == n && !memcmp(a, b, sizeof(int)*2000), "temperature %d: the same %d tokens with and without the lines", t, n);
        CHECK(!lines && !w && !e->wrong && e->lines == h.lines && h.lines > 20 && h.passes < p, "%ld passes instead of %ld, %ld of them lines for %ld tokens, %d times the draft was fed alone; %d mistakes", h.passes, p, h.lines, h.copied, e->feeds, w + e->wrong);
    }
    int need = GLC_LEAST; need = glm_copy_kept(need, 3); const int once = need; need = glm_copy_kept(need, 3); need = glm_copy_kept(need, 3); const int thrice = need; need = glm_copy_kept(need, 15);
    CHECK(once == 32 && thrice == 96 && need == 96 && glm_copy_kept(need, 20) == GLC_LEAST, "a line that gives little asks for a longer match, up to %d; one of 20 tokens forgets it", GLC_LONG);
    free(e); printf(bad ? "glimmer copy: %d failures\n" : "glimmer copy: ok\n", bad); return bad != 0;
}
