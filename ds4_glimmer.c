#include "ds4_glimmer.h"
#include "ds4_glimmer_guide.h"
#include "cuda/qwen4/suffix.h"
#include "ds4_glimmer_copy.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// ---- GGUF ----------------------------------------------------------------------------------
typedef struct { const uint8_t *p, *e; int bad; } rd;
static uint64_t rd_n(rd *r, int n) {
    uint64_t v = 0;
    if (r->e - r->p < n) { r->bad = 1; return 0; }
    memcpy(&v, r->p, (size_t)n); r->p += n;
    return v;
}
static const uint8_t *rd_skip(rd *r, uint64_t n) {
    const uint8_t *p = r->p;
    if ((uint64_t)(r->e - r->p) < n) { r->bad = 1; return p; }
    r->p += n;
    return p;
}
static char *rd_str(rd *r) {
    const uint64_t n = rd_n(r, 8);
    const uint8_t *p = rd_skip(r, n);
    if (r->bad) return NULL;
    char *s = malloc(n + 1);
    if (!s) { r->bad = 1; return NULL; }
    memcpy(s, p, n); s[n] = 0;
    return s;
}
static int kv_size(int t) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return t >= 0 && t < 13 ? sz[t] : -1;
}
static int64_t type_bytes(int type, int64_t n) {
    switch (type) {
        case GLF_F32: return 4*n;
        case GLF_F16: case GLF_BF16: return 2*n;
        case GLF_Q4_1: return n % 32 ? -1 : n/32*20;
        case GLF_Q8_0: return n % 32 ? -1 : n/32*34;
        case GLF_Q2_K: case GLF_Q4_K: case GLF_Q5_K: case GLF_IQ2_XXS: case GLF_IQ2_XS: case GLF_IQ3_XXS: case GLF_IQ1_S: case GLF_IQ3_S: case GLF_IQ2_S: case GLF_IQ4_XS: {
            static const uint8_t block[] = {[GLF_Q2_K] = 84, [GLF_Q4_K] = 144, [GLF_Q5_K] = 176, [GLF_IQ2_XXS] = 66, [GLF_IQ2_XS] = 74, [GLF_IQ3_XXS] = 98,
                                            [GLF_IQ1_S] = 50, [GLF_IQ3_S] = 110, [GLF_IQ2_S] = 82, [GLF_IQ4_XS] = 136};
            return n % 256 ? -1 : n/256*block[type];
        }
        default: return -1;
    }
}

void glf_close(glf_file *f) {
    if (!f) return;
    for (int i = 0; f->t && i < f->nt; i++) free(f->t[i].name);
    for (int i = 0; f->kv && i < f->nkv; i++) free(f->kv[i].key);
    free(f->t); free(f->kv);
    if (f->map) munmap(f->map, f->size);
    if (f->fd >= 0) close(f->fd);
    free(f);
}

glf_file *glf_open(const char *path, char *err, size_t nerr) {
    glf_file *f = calloc(1, sizeof(*f));
    if (!f) return NULL;
    struct stat st;
    f->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (f->fd < 0 || fstat(f->fd, &st) != 0) { snprintf(err, nerr, "%s: %s", path, strerror(errno)); goto fail; }
    f->size = (size_t)st.st_size;
    f->map = mmap(NULL, f->size, PROT_READ, MAP_SHARED, f->fd, 0);
    if (f->map == MAP_FAILED) { f->map = NULL; snprintf(err, nerr, "%s: %s", path, strerror(errno)); goto fail; }
    rd r = {f->map, f->map + f->size, 0};
    if (rd_n(&r, 4) != 0x46554747 || rd_n(&r, 4) < 2) { snprintf(err, nerr, "%s: not a GGUF file", path); goto fail; }
    const uint64_t nt = rd_n(&r, 8), nkv = rd_n(&r, 8);
    if (r.bad || nt > 100000 || nkv > 100000) { snprintf(err, nerr, "%s: bad header", path); goto fail; }
    f->t = calloc(nt + 1, sizeof(*f->t)); f->kv = calloc(nkv + 1, sizeof(*f->kv));
    if (!f->t || !f->kv) { snprintf(err, nerr, "out of memory"); goto fail; }
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv && !r.bad; i++) {
        glf_kv *k = &f->kv[f->nkv++];
        k->key = rd_str(&r); k->type = (int)rd_n(&r, 4); k->n = 1; k->atype = k->type;
        if (k->type == 9) { k->atype = (int)rd_n(&r, 4); k->n = rd_n(&r, 8); }
        k->data = r.p;
        if (k->atype == 8) for (uint64_t j = 0; j < k->n && !r.bad; j++) rd_skip(&r, rd_n(&r, 8));
        else if (kv_size(k->atype) > 0 && k->n < f->size) rd_skip(&r, k->n*(uint64_t)kv_size(k->atype));
        else r.bad = 1;
        if (!r.bad && k->type == 4 && !strcmp(k->key, "general.alignment")) { uint32_t a; memcpy(&a, k->data, 4); align = a ? a : 32; }
    }
    for (uint64_t i = 0; i < nt && !r.bad; i++) {
        glf_tensor *t = &f->t[f->nt++];
        t->name = rd_str(&r); t->ndim = (int)rd_n(&r, 4);
        if (t->ndim < 1 || t->ndim > 4) { r.bad = 1; break; }
        int64_t n = 1;
        for (int d = 0; d < 4; d++) {
            t->dims[d] = d < t->ndim ? (int64_t)rd_n(&r, 8) : 1;
            if (t->dims[d] <= 0 || t->dims[d] > ((int64_t)1 << 40)/n) { r.bad = 1; break; }
            n *= t->dims[d];
        }
        t->type = (int)rd_n(&r, 4);
        t->data = (const uint8_t *)(uintptr_t)rd_n(&r, 8);
        const int64_t b = type_bytes(t->type, n);
        t->size = b < 0 ? 0 : (size_t)b;
    }
    if (r.bad) { snprintf(err, nerr, "%s: truncated or bad metadata", path); goto fail; }
    const uint64_t base = ((uint64_t)(r.p - f->map) + align - 1)/align*align;
    for (int i = 0; i < f->nt; i++) {
        glf_tensor *t = &f->t[i];
        const uint64_t o = (uint64_t)(uintptr_t)t->data;
        if (base > f->size || o > f->size - base || t->size > f->size - base - o) {
            snprintf(err, nerr, "%s: tensor %s is outside the file", path, t->name); goto fail;
        }
        t->data = f->map + base + o;
    }
    return f;
fail:
    glf_close(f);
    return NULL;
}
typedef struct { int fd, bad; uint8_t *dst; size_t n; off_t at; } piece;
static void *read_piece(void *arg) {
    piece *p = arg;
    while (p->n) {
        const ssize_t k = pread(p->fd, p->dst, p->n, p->at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { p->bad = 1; break; }
        p->dst += k; p->n -= (size_t)k; p->at += k;
    }
    return NULL;
}
int glf_read(const glf_file *f, const uint8_t *data, void *dst, size_t n) {
    piece p[GLF_THREADS]; pthread_t th[GLF_THREADS]; int run[GLF_THREADS], bad = 0;
    const size_t part = n < (size_t)4 << 20 ? n : (n/GLF_THREADS + 4096) & ~(size_t)4095;
    for (int i = 0; i < GLF_THREADS; i++) {
        const size_t o = part*(size_t)i < n ? part*(size_t)i : n;
        p[i] = (piece){f->fd, 0, (uint8_t *)dst + o, n - o < part ? n - o : part, (off_t)(data - f->map) + (off_t)o};
        run[i] = i && p[i].n && !pthread_create(&th[i], NULL, read_piece, &p[i]);
        if (i && !run[i]) read_piece(&p[i]);
    }
    read_piece(&p[0]);
    for (int i = 0; i < GLF_THREADS; i++) { if (run[i]) pthread_join(th[i], NULL); bad |= p[i].bad; }
    return bad ? -1 : 0;
}
const glf_tensor *glf_find(const glf_file *f, const char *name) {
    for (int i = 0; i < f->nt; i++) if (!strcmp(f->t[i].name, name)) return &f->t[i];
    return NULL;
}
const glf_kv *glf_key(const glf_file *f, const char *key) {
    for (int i = 0; i < f->nkv; i++) if (!strcmp(f->kv[i].key, key)) return &f->kv[i];
    return NULL;
}

// ---- sampling --------------------------------------------------------------------------------
// Philox4x32-10 (Salmon et al., 2011): 64 random bits as a pure function of its counter and key.
uint64_t glm_philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
    for (int i = 0; i < 10; i++, k0 += 0x9E3779B9u, k1 += 0xBB67AE85u) {
        const uint64_t a = (uint64_t)0xD2511F53u*c0, b = (uint64_t)0xCD9E8D57u*c2;
        c0 = (uint32_t)(b >> 32) ^ c1 ^ k0; c1 = (uint32_t)b;
        c2 = (uint32_t)(a >> 32) ^ c3 ^ k1; c3 = (uint32_t)a;
    }
    return (uint64_t)c1 << 32 | c0;
}
// Standard Gumbel noise of a token at a step of a sequence.  argmax(log p + noise) follows p exactly, and
// the noise is known before the target runs: the draft tree uses it to guess the draw, which cannot
// change the draw itself.
double glm_noise(uint64_t bits) {
    const double u = ((double)(bits >> 11) + 0.5)*0x1p-53;             // the last value rounds to 1, whose noise is infinite
    return -log(-log(u < 1.0 ? u : 1.0 - 0x1p-53));
}
double glm_gumbel(uint32_t seed, uint64_t step, int id) { return glm_noise(glm_philox((uint32_t)id, (uint32_t)step, (uint32_t)(step >> 32), 0, seed, 0x474C4Du)); }

typedef struct { float v; int id; } cand;
static int cand_cmp(const void *a, const void *b) {
    const cand *x = a, *y = b;
    if (isnan(x->v) || isnan(y->v)) return isnan(x->v) && isnan(y->v) ? (x->id > y->id) - (x->id < y->id) : isnan(x->v) ? 1 : -1;     // last
    return x->v != y->v ? (x->v < y->v ? 1 : -1) : (x->id > y->id) - (x->id < y->id);
}
// What is not a number is never drawn; -1 when nothing else is left, the card then computes nonsense.
int glm_sample(const glm_cand *c, const glm_sampling *s, uint64_t step) {
    cand t[GLM_CAND];
    int n = c->n, k = s->top_k > 0 && s->top_k < 64 ? s->top_k : 64;
    for (int i = 0; i < n; i++) t[i] = (cand){c->v[i], c->id[i]};
    qsort(t, (size_t)n, sizeof(*t), cand_cmp);
    while (n && isnan(t[n - 1].v)) n--;
    if (!n) return -1;
    if (s->temp <= 0.0f) return t[0].id;
    if (n > k) n = k;
    // the model's output transform: scale, then soft cap
    for (int i = 0; i < n; i++) t[i].v = 20.0f*tanhf(t[i].v*0.1961161345243454f/20.0f);
    float p[64];
    if (s->top_p < 1.0f) {
        double z = 0.0;
        for (int i = 0; i < n; i++) z += p[i] = expf(t[i].v - t[0].v);
        float cum = 0.0f;
        for (int i = 0; i < n; i++) {
            cum += (float)(p[i]/z);
            if (cum >= s->top_p) { n = i + 1; break; }
        }
    }
    int best = 0; double top = -INFINITY;
    for (int i = 0; i < n; i++) {
        const double x = (double)(t[i].v - t[0].v)/s->temp + glm_gumbel(s->seed, step, t[i].id);
        if (x > top) { top = x; best = i; }
    }
    return t[best].id;
}

// ---- draft tree ------------------------------------------------------------------------------
typedef struct { float score; int order, depth, cand, parent, tok, state; } leaf;
static int leaf_less(const leaf *a, const leaf *b) { return a->score != b->score ? a->score < b->score : a->order > b->order; }

// Log-probabilities that each of the 16 candidates is the next draw, given the path so far.  Fitted by
// maximum likelihood on nine texts apart from the benchmark ones; the rest of the mass is "none of them".
// Forbidden candidates have a score of -infinity.
static void cand_logp(const float *s, const float *noise, float it, float *q) {
    float mx = s[0], z = 0.0f;
    for (int k = 1; k < 16; k++) if (s[k] > mx) mx = s[k];
    if (mx == -INFINITY) { for (int k = 0; k < 16; k++) q[k] = mx; return; }
    for (int k = 0; k < 16; k++) {
        q[k] = 0.773f*it*(s[k] - mx) + 0.043f*(float)k - (k ? 0.0f : 0.307f) + 0.239f*noise[k];
        z += expf(q[k]);
    }
    const float t = logf(z + expf(2.435f*logf(z) - 2.485f));
    for (int k = 0; k < 16; k++) q[k] -= t;
}

void glm_tree_build(glm_tree *t, int anchor, const glm_lattice *l, const glm_sampling *sp, uint64_t step, int max, glm_pace *pace, glg *guide, int state) {
    leaf h[16*GLM_ROWS]; int nh = 0;                                    // open candidates, best first by scan
    struct { int tok, parent, depth, state; float lp; } nd[GLM_ROWS];
    float noise[GLM_BLOCK][16]; int nd_noise = 0;                       // depths whose noise is known
    const float it = sp->temp > 0.0f ? 1.0f/sp->temp : 1.0f;
    int n = 0;
    for (int par = -1, cd = 0, depth = 0; ; ) {
        const int st = par < 0 ? state : nd[par].state;
        int forced = 0; const int *only = guide && depth < GLM_BLOCK - 1 ? glg_allowed(guide, st, &forced) : NULL;
        if (only && forced < 2) {                                         // the constraint knows the next token, or the end
            if (forced) h[nh++] = (leaf){par < 0 ? 0.0f : nd[par].lp, (par + 1)*16, depth + 1, 0, par, only[0], glg_next(guide, st, only[0])};
        } else if (depth < GLM_BLOCK - 1) {
            float q[16], s[16]; int to[16] = {0};
            memcpy(s, l[depth + 1].s[cd], sizeof(s));
            if (guide) for (int k = 0; k < 16; k++) if ((to[k] = glg_next(guide, st, l[depth + 1].id[k])) < 0) s[k] = -INFINITY;
            for (; nd_noise <= depth; nd_noise++) for (int k = 0; k < 16; k++)      // the draw at depth d is number step + d - 1
                noise[nd_noise][k] = sp->temp > 0.0f ? (float)glm_gumbel(sp->seed, step + (uint64_t)nd_noise, l[nd_noise + 1].id[k]) : 0.0f;
            cand_logp(s, noise[depth], it, q);
            for (int k = 0; k < 16; k++) if (to[k] >= 0) h[nh++] = (leaf){(par < 0 ? 0.0f : nd[par].lp) + q[k], (par + 1)*16 + k, depth + 1, k, par, l[depth + 1].id[k], to[k]};
        }
        leaf b; int dup;
        do {
            if (!nh || n >= max) goto built;
            int m = 0;
            for (int i = 1; i < nh; i++) if (leaf_less(&h[m], &h[i])) m = i;
            b = h[m]; h[m] = h[--nh];
            dup = 0;
            for (int i = 0; i < n; i++) dup |= nd[i].parent == b.parent && nd[i].tok == b.tok;
        } while (dup);
        nd[n].tok = b.tok; nd[n].state = b.state; nd[n].parent = b.parent; nd[n].depth = b.depth; nd[n].lp = b.score;
        par = n++; cd = b.cand; depth = b.depth;
    }
built:
    if (pace) {                                                         // 7, 15, .. nodes: tokens expected less what their time is worth
        const double rate = pace->spent > 0.0 ? pace->yield/pace->spent : 0.0;
        double e = 1.0, top = -INFINITY, got = 0.0, ms = 0.0; int cut = n;      // e: the draw after the path included
        for (int i = 0; i <= n; e += i < n ? exp(nd[i].lp) : 0.0, i++) if ((i + 1)%8 == 0 || i == n) {
            const double c = pace->cost[i/8], v = rate > 0.0 ? e - rate*c : e/c;
            if (v > top) { top = v; cut = i; got = e; ms = c; }
        }
        n = cut; pace->yield = 0.9*pace->yield + got; pace->spent = 0.9*pace->spent + ms;
    }
    t->n = 1; t->tok[0] = anchor; t->depth[0] = 0; t->parent[0] = -1; t->anc[0] = 1; t->logp[0] = 0.0f;
    int map[GLM_ROWS];
    for (int d = 1; d < GLM_BLOCK; d++) for (int i = 0; i < n; i++) if (nd[i].depth == d) {
        const int r = t->n++, p = nd[i].parent < 0 ? 0 : map[nd[i].parent];
        map[i] = r; t->tok[r] = nd[i].tok; t->depth[r] = d; t->parent[r] = p; t->anc[r] = t->anc[p] | 1u << r; t->logp[r] = nd[i].lp;
    }
}

// ---- proposals from the text itself -----------------------------------------------------------
struct glm_seen { const int *text; qwen4_suffix known; };
struct glm_seen *glm_seen_new(const int *text) { struct glm_seen *s = calloc(1, sizeof(*s)); if (s) s->text = text; return s; }
void glm_seen_free(struct glm_seen *s) { if (s) { qs_free(&s->known); free(s); } }
struct glm_copy *glm_copy_new(const int *text, int ctx) { struct glm_copy *c = calloc(1, sizeof(*c)); if (c) { c->text = text; c->ctx = ctx; } return c; }
void glm_copy_free(struct glm_copy *c) { if (c) { glc_free(c); free(c); } }
void glm_tree_follow(glm_tree *t, const int *path, int n, float first, float next) {
    struct { int tok, parent, depth, kids; float lp; bool on; } nd[GLM_ROWS];
    const int rows = t->n; int cur = 0; float lp = 0.0f; bool changed = false;
    for (int i = 0; i < rows; i++) { nd[i].tok = t->tok[i]; nd[i].parent = t->parent[i]; nd[i].depth = t->depth[i]; nd[i].lp = t->logp[i]; nd[i].kids = 0; nd[i].on = !i; if (i) nd[t->parent[i]].kids++; }
    for (int i = 0; i < n && nd[cur].depth < GLM_BLOCK - 1; i++) {
        lp += logf(i ? next : first); int c = 1;
        while (c < rows && !(nd[c].parent == cur && nd[c].tok == path[i])) c++;
        if (c == rows) {                                            // in the place of the least likely node, when that one is less likely
            int w = -1;
            for (int k = 1; k < rows; k++) if (!nd[k].on && !nd[k].kids && (w < 0 || nd[k].lp < nd[w].lp)) w = k;
            if (w < 0 || nd[w].lp >= lp) break;
            nd[nd[w].parent].kids--; nd[cur].kids++; changed = true;
            nd[w].tok = path[i]; nd[w].parent = cur; nd[w].depth = nd[cur].depth + 1; nd[w].lp = lp; c = w;
        }
        nd[c].on = true; cur = c;
    }
    if (!changed) return;
    int map[GLM_ROWS] = {0}; t->n = 1;
    for (int d = 1; d < GLM_BLOCK; d++) for (int i = 1; i < rows; i++) if (nd[i].depth == d) {
        const int r = t->n++, p = map[nd[i].parent];
        map[i] = r; t->tok[r] = nd[i].tok; t->depth[r] = d; t->parent[r] = p; t->anc[r] = t->anc[p] | 1u << r; t->logp[r] = nd[i].lp;
    }
}

// ---- generation ------------------------------------------------------------------------------
static double ms_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec*1e3 + (double)t.tv_nsec*1e-6; }

static void keep_best(glm_cand *w, float v, int id) {                  // the 64 largest, lowest ids first among equals
    if (isnan(v) || (w->n == 64 && v <= w->v[63])) return;
    int j = w->n < 64 ? w->n++ : 63;
    for (; j > 0 && w->v[j - 1] < v; j--) { w->v[j] = w->v[j - 1]; w->id[j] = w->id[j - 1]; }
    w->v[j] = v; w->id[j] = id;
}
// Whether the draw is the same whatever the missing tokens are: at most `missing` allowed ones, all below `floor`.
static int settled(const glm_cand *c, const glm_sampling *s, int missing, float floor) {
    if (c->n < 1) return 0;
    if (missing <= 0 || s->temp <= 0.0f) return 1;
    if (s->top_p >= 1.0f) return 0;
    cand t[GLM_CAND]; double p[GLM_CAND], z = 0.0;
    for (int i = 0; i < c->n; i++) t[i] = (cand){c->v[i], c->id[i]};
    qsort(t, (size_t)c->n, sizeof(*t), cand_cmp);
    const double k = 0.1961161345243454, top = 20.0*tanh(t[0].v*k/20.0);
    for (int i = 0; i < c->n; i++) z += p[i] = exp(20.0*tanh(t[i].v*k/20.0) - top);
    const double most = z + missing*exp(20.0*tanh(floor*k/20.0) - top);
    int lo = 0, hi = 0; double cum = 0.0;                              // tokens that top_p leaves out for the two extreme sums
    for (int i = 0; i < c->n; i++) { cum += p[i]; lo += cum < s->top_p*z*(1.0 - 1e-5); hi += cum < s->top_p*most*(1.0 + 1e-5); }
    return lo == hi && hi < c->n;
}
// The draw of a row, -1 when the card failed, -2 when only this reply cannot go on.
static int sample_guided(glm_gen *g, int row) {
    g->state = glg_trim(g->guide, g->state);
    int m; const int *l = glg_allowed(g->guide, g->state, &m);
    if (glg_gave_up(g->guide)) return -2;
    if (l && m < 2) return m ? l[0] : -2;
    const glm_cand *c = glm_cands(g->e) + row; glm_cand w; w.n = 0;
    const int k = g->smp.top_k > 0 && g->smp.top_k < 64 ? g->smp.top_k : 64, want = l && m < k ? m : k;
    if (c->n > 0) {
        float low = c->v[0];
        for (int i = 0; i < c->n; i++) {
            if (c->v[i] < low) low = c->v[i];
            if (glg_next(g->guide, g->state, c->id[i]) >= 0) { w.v[w.n] = c->v[i]; w.id[w.n++] = c->id[i]; }
        }
        if (glg_gave_up(g->guide)) return -2;
        if (settled(&w, &g->smp, want - w.n, low)) return glm_sample(&w, &g->smp, g->step);
    }
    float *x = glt_alloc(NULL, sizeof(float)*GLM_VOCAB); w.n = 0; g->reads++;     // of the request: glg_next may leave
    if (glm_logits(g->e, row, x)) { glt_drop(x); return -1; }
    if (l) for (int i = 0; i < m; i++) keep_best(&w, x[l[i]], l[i]);
    else for (int i = 0; i < GLM_VOCAB; i++) if ((w.n < 64 || x[i] > w.v[63]) && glg_next(g->guide, g->state, i) >= 0) keep_best(&w, x[i], i);
    glt_drop(x);
    return w.n && !glg_gave_up(g->guide) ? glm_sample(&w, &g->smp, g->step) : -2;
}
static int sample_row(glm_gen *g, int row) {
    if (g->guide) return sample_guided(g, row);
    const glm_cand *c = glm_cands(g->e) + row;
    if (c->n > 0) return glm_sample(c, &g->smp, g->step);
    float *l = malloc(sizeof(float)*GLM_VOCAB);                       // more ties than the candidate list holds
    glm_cand w; w.n = 0;
    if (!l) return -2;
    if (glm_logits(g->e, row, l)) { free(l); return -1; }
    for (int i = 0; i < GLM_VOCAB; i++) keep_best(&w, l[i], i);
    free(l);
    return glm_sample(&w, &g->smp, g->step);
}

int glm_gen_start(glm_gen *g, glm_engine *e, const int *tok, int n, int keep, const glm_sampling *s) { return glm_gen_start_guided(g, e, tok, n, keep, s, NULL); }
int glm_gen_start_guided(glm_gen *g, glm_engine *e, const int *tok, int n, int keep, const glm_sampling *s, glg *guide) {
    memset(g, 0, sizeof(*g));
    g->e = e; g->smp = *s; g->guide = guide;
    if (guide) g->state = glg_start(guide);
    if (n < 1 || keep < 0 || keep >= n || glm_prefill(e, tok + keep, n - keep, keep)) return -1;
    g->pos = n;
    g->anchor = sample_row(g, 0); g->step++;
    if (guide && g->anchor >= 0) g->state = glg_next(guide, g->state, g->anchor);
    return g->anchor;
}

// The draws of the rows of a pass, from row 0 on while the next one was proposed.  parent: null for a line.
static int walk(glm_gen *g, int out[GLM_LINE], int (*is_end)(int), const int *tok, const int *parent, int rows) {
    int n = 0, row = 0;
    g->n_acc = 0;
    for (;;) {
        g->acc[g->n_acc++] = row;
        const int k = sample_row(g, row);
        if (k < 0) { g->n_acc = 0; return k; }                          // everything before pos is committed
        g->step++;
        out[n++] = g->anchor = k;
        if (g->guide) g->state = glg_next(g->guide, g->state, k);
        if (is_end && is_end(k)) break;
        int c = row + 1;
        if (!parent) { if (c < rows && tok[c] != k) c = rows; }
        else while (c < rows && !(parent[c] == row && tok[c] == k)) c++;
        if (c >= rows) break;
        row = c;
    }
    g->pos += g->n_acc;
    g->passes++; g->accepted += n;
    return n;
}
// A pass over the anchor and the GLM_LINE - 1 tokens that followed the same words before, or 0: nothing worth a line.  Each token
// is drawn as in a tree, from the logits of its row and with the noise of its number, so a wrong guess only costs time.
static int copy_step(glm_gen *g, int out[GLM_LINE], int (*is_end)(int)) {
    struct glm_copy *const c = g->copy; const double t0 = ms_now();
    if (g->guide || g->pos + GLM_LINE > c->ctx || !glc_know(c, g->pos, !g->need)) return 0;
    if (!g->need) g->need = GLC_LEAST;
    int at = 0; if (glc_find(c, g->pos, g->anchor, &at) < g->need) return 0;
    int tok[GLM_LINE], depth[GLM_LINE]; uint32_t anc[GLM_LINE];
    for (int i = 0; i < GLM_LINE; i++) {                               // past the end of the text the passage goes round
        const int from = at + i - 1;
        tok[i] = !i ? g->anchor : from < g->pos ? c->tok[from] : tok[from - g->pos];
        depth[i] = i; anc[i] = (2u << i) - 1;
    }
    if (g->n_acc && glm_feed(g->e, g->pos, g->acc, g->n_acc)) return -1;       // the draft still reads all that is written
    const double t1 = ms_now();
    if (glm_pass(g->e, tok, depth, anc, GLM_LINE, g->pos, g->acc, g->n_acc)) return -1;
    const double t2 = ms_now();
    const int n = walk(g, out, is_end, tok, NULL, GLM_LINE);
    if (n > 0) { g->lines++; g->copied += n; if (!(is_end && is_end(out[n - 1]))) g->need = glm_copy_kept(g->need, n); }
    g->ms_draft += t1 - t0; g->ms_pass += t2 - t1; g->ms_walk += ms_now() - t2;
    return n;
}

int glm_gen_step(glm_gen *g, int out[GLM_LINE], int (*is_end)(int)) {
    glm_tree t; glm_pace *pace = NULL;
    const double t0 = ms_now();
    const int draft = glm_has_draft(g->e); bool fed = false;
    if (g->copy && draft) {
        const int n = copy_step(g, out, is_end);
        if (n) return n;
        if (g->n_acc > GLM_BLOCK) {                                     // more than a draft injects
            if (glm_feed(g->e, g->pos, g->acc, g->n_acc)) return -1;
            fed = true;
        }
    }
    // Far into the context the attention over everything read takes most of a pass, and in proportion to its rows.  ms on
    // an RTX 3090, 100K to 1M tokens; only their ratios count.  The same on every card and at every start: the rows of a pass
    // change the rounding of the next ones, so a seed would not give the same text with costs measured at each start.
    if (g->pos > GLM_FAR) {
        pace = &g->pace;
        for (int i = 0; i < GLM_ROWS/8; i++) pace->cost[i] = 20.8f + (float)(8*i + 8)*(0.1f + 3.56e-6f*(float)g->pos);
    }
    if (draft && glm_draft(g->e, g->anchor, g->pos, g->acc, fed ? 0 : g->n_acc)) return -1;
    const double t1 = ms_now();
    if (g->guide) g->state = glg_trim(g->guide, g->state);
    if (draft) glm_tree_build(&t, g->anchor, glm_lattices(g->e), &g->smp, g->step, GLM_ROWS - 1, pace, g->guide, g->state);
    else { memset(&t, 0, sizeof(t)); t.n = 1; t.tok[0] = g->anchor; t.parent[0] = -1; t.anc[0] = 1; }
    if (g->guide) glg_retry(g->guide);                                 // a guess may meet a limit that the reply does not
    // Past GLM_FAR the rows of a pass follow the expected speed and change the rounding: the text could be another one.
    int path[GLM_BLOCK - 1] = {0}; uint32_t match = 0;
    if (g->seen && draft && !g->guide && g->pos <= GLM_FAR && (match = qs_find(&g->seen->known, g->seen->text, (uint32_t)g->pos, g->anchor, GLM_BLOCK - 1, path))) {
        const float p = qs_chance(&g->seen->known, match); glm_tree_follow(&t, path, GLM_BLOCK - 1, p, 1.0f - 0.7f*(1.0f - p));
    }
    const double t2 = ms_now();
    if (glm_pass(g->e, t.tok, t.depth, t.anc, t.n, g->pos, g->acc, g->n_acc)) return -1;
    const double t3 = ms_now();
    const int n = walk(g, out, is_end, t.tok, t.parent, t.n);
    if (n < 0) return n;
    if (match) qs_note(&g->seen->known, match, out[0] == path[0]);
    g->ms_draft += t1 - t0; g->ms_tree += t2 - t1; g->ms_pass += t3 - t2; g->ms_walk += ms_now() - t3;
    return n;
}
