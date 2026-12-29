#include "ds4_glimmer_text.h"
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- memory ----------------------------------------------------------------------------------
struct glt_block { glt_block *prev, *next; glt_pool *pool; size_t n; };
_Static_assert(sizeof(glt_block) % 16 == 0, "what follows must be aligned");
static _Thread_local glt_pool *pool_now;
static atomic_size_t held;                                         // by all the pools

glt_pool *glt_pool_use(glt_pool *p) { glt_pool *old = pool_now; pool_now = p; return old; }
static _Noreturn void leave(glt_pool *p, int code, const char *why) {
    if (!p) { fprintf(stderr, "glimmer: out of memory\n"); abort(); }
    p->code = code; p->why = why; longjmp(p->out, 1);
}
void glt_leave(int code, const char *why) { if (pool_now) leave(pool_now, code, why); }
void glt_drop(void *v) {
    if (!v) return;
    glt_block *b = (glt_block *)v - 1; glt_pool *p = b->pool;
    if (p) {
        if (b->prev) b->prev->next = b->next; else p->all = b->next;
        if (b->next) b->next->prev = b->prev;
        p->used -= b->n; atomic_fetch_sub(&held, b->n);
    }
    free(b);
}
void glt_pool_empty(glt_pool *p) { while (p->all) glt_drop(p->all + 1); }
void *glt_alloc(void *v, size_t n) {
    glt_block *b = v ? (glt_block *)v - 1 : NULL; glt_pool *const p = b ? b->pool : pool_now; const size_t old = b ? b->n : 0;
    if (n > SIZE_MAX/4) leave(p, 413, "the request needs too much memory");
    n += sizeof *b;
    if (p && n > old) {
        if (p->used + (n - old) > GLT_REQUEST_MAX) leave(p, 413, "the request needs too much memory");
        if (atomic_fetch_add(&held, n - old) + (n - old) > GLT_TOTAL_MAX) { atomic_fetch_sub(&held, n - old); leave(p, 503, "too much memory is taken by other requests, try again later"); }
    }
    glt_block *q = realloc(b, n);                                  // on failure b is still whole and in its pool
    if (!q) { if (p && n > old) atomic_fetch_sub(&held, n - old); leave(p, 503, "out of memory"); }
    if (p && n < old) atomic_fetch_sub(&held, old - n);
    q->n = n; q->pool = p;
    if (p) {
        if (!b) { q->prev = NULL; q->next = p->all; }
        if (q->prev) q->prev->next = q; else p->all = q;
        if (q->next) q->next->prev = q;
        p->used += n - old; if (p->used > p->most) p->most = p->used;
    }
    return q + 1;
}
void *glt_zero(size_t n, size_t size) {
    if (size && n > SIZE_MAX/4/size) leave(pool_now, 413, "the request needs too much memory");
    return memset(glt_alloc(NULL, n*size), 0, n*size);
}

// ---- buffers ---------------------------------------------------------------------------------
void glt_add(glt_buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1)*2 + 64; b->p = glt_alloc(b->p, b->cap); }
    if (n) memcpy(b->p + b->n, s, n);
    b->n += n; b->p[b->n] = 0;
}
void glt_puts(glt_buf *b, const char *s) { glt_add(b, s, strlen(s)); }
void glt_printf(glt_buf *b, const char *fmt, ...) {
    va_list a, c; va_start(a, fmt); va_copy(c, a);
    const int n = vsnprintf(NULL, 0, fmt, a); va_end(a);
    if (n > 0) { char *t = glt_alloc(NULL, (size_t)n + 1); vsnprintf(t, (size_t)n + 1, fmt, c); glt_add(b, t, (size_t)n); glt_drop(t); }
    va_end(c);
}
void glt_free(glt_buf *b) { glt_drop(b->p); *b = (glt_buf){0}; }

// ---- UTF-8 -----------------------------------------------------------------------------------
static int utf8_put(char *o, uint32_t c) {
    if (c < 0x80) { o[0] = (char)c; return 1; }
    if (c < 0x800) { o[0] = (char)(0xC0 | c >> 6); o[1] = (char)(0x80 | (c & 63)); return 2; }
    if (c < 0x10000) { o[0] = (char)(0xE0 | c >> 12); o[1] = (char)(0x80 | (c >> 6 & 63)); o[2] = (char)(0x80 | (c & 63)); return 3; }
    o[0] = (char)(0xF0 | c >> 18); o[1] = (char)(0x80 | (c >> 12 & 63)); o[2] = (char)(0x80 | (c >> 6 & 63)); o[3] = (char)(0x80 | (c & 63)); return 4;
}
static int utf8_get(const char *s, size_t n, uint32_t *c) {        // invalid bytes: U+FFFD, one byte
    const uint8_t *u = (const uint8_t *)s;
    const int k = u[0] < 0x80 ? 1 : u[0] >= 0xC2 && u[0] < 0xE0 ? 2 : u[0] >= 0xE0 && u[0] < 0xF0 ? 3 : u[0] >= 0xF0 && u[0] < 0xF5 ? 4 : 0;
    if (k == 1) { *c = u[0]; return 1; }
    *c = 0xFFFD;
    if (!k || (size_t)k > n) return 1;
    uint32_t v = u[0] & (0x7Fu >> k);
    for (int i = 1; i < k; i++) { if ((u[i] & 0xC0) != 0x80) return 1; v = v << 6 | (u[i] & 63); }
    if ((k == 3 && (v < 0x800 || (v >= 0xD800 && v < 0xE000))) || (k == 4 && (v < 0x10000 || v > 0x10FFFF))) return 1;
    *c = v; return k;
}

// ---- JSON ------------------------------------------------------------------------------------
typedef struct { const char *p, *end; int depth; } jr;
static void jws(jr *r) { while (r->p < r->end && (*r->p == ' ' || *r->p == '\t' || *r->p == '\n' || *r->p == '\r')) r->p++; }
static int jhex(jr *r, uint32_t *v) {
    if (r->end - r->p < 4) return 0;
    *v = 0;
    for (int i = 0; i < 4; i++) {
        const char c = *r->p++; const int d = c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1;
        if (d < 0) return 0;
        *v = *v << 4 | (uint32_t)d;
    }
    return 1;
}
static char *jstring(jr *r, size_t *len) {
    glt_buf b = {0}; glt_add(&b, "", 0);
    r->p++;
    while (r->p < r->end && *r->p != '"') {
        if ((uint8_t)*r->p < 0x20) goto bad;
        if (*r->p != '\\') { const char *s = r->p; while (r->p < r->end && *r->p != '"' && *r->p != '\\' && (uint8_t)*r->p >= 0x20) r->p++; glt_add(&b, s, (size_t)(r->p - s)); continue; }
        if (++r->p >= r->end) goto bad;
        const char c = *r->p++, *e = strchr("\"\"\\\\//b\bf\fn\nr\rt\t", c); char o[4];
        if (c == 'u') {
            uint32_t v, w;
            if (!jhex(r, &v)) goto bad;
            if (v >= 0xD800 && v < 0xDC00 && r->end - r->p >= 6 && r->p[0] == '\\' && r->p[1] == 'u') {
                const char *back = r->p; r->p += 2;
                if (!jhex(r, &w)) goto bad;
                if (w >= 0xDC00 && w < 0xE000) v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00); else r->p = back;
            }
            if (v >= 0xD800 && v < 0xE000) v = 0xFFFD;
            glt_add(&b, o, (size_t)utf8_put(o, v));
        } else if (c && e && strchr("\"\\/bfnrt", c)) {
            const char *m = "\"\\/bfnrt", *to = "\"\\/\b\f\n\r\t"; glt_add(&b, &to[strchr(m, c) - m], 1);
        } else goto bad;
    }
    if (r->p >= r->end) goto bad;
    r->p++; *len = b.n; return b.cap - b.n > 1024 ? glt_alloc(b.p, b.n + 1) : b.p;                 // an image leaves half of its buffer
bad:
    glt_free(&b); return NULL;
}
void glj_free(glj *v) { while (v) { glj *n = v->next; glj_free(v->child); glt_drop(v->key); glt_drop(v->s); glt_drop(v); v = n; } }
static glj *jvalue(jr *r) {
    jws(r);
    if (r->p >= r->end || r->depth > 200) return NULL;
    if (pool_now && ++pool_now->values > GLT_VALUES_MAX) leave(pool_now, 413, "more than 1048576 JSON values in a request");
    glj *v = glt_alloc(NULL, sizeof *v); *v = (glj){0};
    const char c = *r->p;
    if (c == '{' || c == '[') {
        v->type = c == '{' ? GLJ_OBJ : GLJ_ARR; r->p++; r->depth++;
        const char close = c == '{' ? '}' : ']'; glj **tail = &v->child;
        jws(r);
        if (r->p < r->end && *r->p == close) { r->p++; r->depth--; return v; }
        for (;;) {
            char *key = NULL; size_t kn = 0;
            if (c == '{') {
                jws(r);
                if (r->p >= r->end || *r->p != '"' || !(key = jstring(r, &kn))) goto bad;
                jws(r);
                if (r->p >= r->end || *r->p++ != ':') { glt_drop(key); goto bad; }
            }
            glj *e = jvalue(r);
            if (!e) { glt_drop(key); goto bad; }
            e->key = key; e->klen = kn; *tail = e; tail = &e->next;
            jws(r);
            if (r->p >= r->end) goto bad;
            if (*r->p == close) { r->p++; r->depth--; return v; }
            if (*r->p++ != ',') goto bad;
        }
    }
    if (c == '"') { v->type = GLJ_STR; if (!(v->s = jstring(r, &v->len))) goto bad; return v; }
    const size_t left = (size_t)(r->end - r->p);
    if (left >= 4 && !memcmp(r->p, "true", 4)) { v->type = GLJ_BOOL; v->num = 1; r->p += 4; return v; }
    if (left >= 5 && !memcmp(r->p, "false", 5)) { v->type = GLJ_BOOL; r->p += 5; return v; }
    if (left >= 4 && !memcmp(r->p, "null", 4)) { r->p += 4; return v; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const char *s = r->p; while (r->p < r->end && *r->p && strchr("+-0123456789.eE", *r->p)) r->p++;
        char *e; v->type = GLJ_NUM; v->len = (size_t)(r->p - s); v->s = glt_alloc(NULL, v->len + 1); memcpy(v->s, s, v->len); v->s[v->len] = 0;
        v->num = strtod(v->s, &e);
        if (*e || !isfinite(v->num)) goto bad;
        return v;
    }
bad:
    glj_free(v); return NULL;
}
glj *glj_parse(const char *s, size_t n) {
    jr r = {s, s + n, 0}; glj *v = jvalue(&r); jws(&r);
    if (v && r.p != r.end) { glj_free(v); v = NULL; }
    return v;
}
glj *glj_get(const glj *o, const char *key) {
    if (o && o->type == GLJ_OBJ) for (glj *c = o->child; c; c = c->next) if (!strcmp(c->key, key)) return c;
    return NULL;
}
const char *glj_str(const glj *v) { return v && v->type == GLJ_STR ? v->s : NULL; }
void glj_quote(glt_buf *b, const char *s, size_t n) {
    glt_add(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        const uint8_t c = (uint8_t)s[i]; const char *m = "\"\\\b\f\n\r\t", *e = c ? strchr(m, c) : NULL;
        if (e) { const char o[2] = {'\\', "\"\\bfnrt"[e - m]}; glt_add(b, o, 2); }
        else if (c < 0x20) glt_printf(b, "\\u%04x", c);
        else glt_add(b, s + i, 1);
    }
    glt_add(b, "\"", 1);
}
void glj_dump(glt_buf *b, const glj *v) {
    if (v->type == GLJ_NULL) glt_puts(b, "null");
    else if (v->type == GLJ_BOOL) glt_puts(b, v->num ? "true" : "false");
    else if (v->type == GLJ_NUM) glt_add(b, v->s, v->len);
    else if (v->type == GLJ_STR) glj_quote(b, v->s, v->len);
    else {
        glt_puts(b, v->type == GLJ_OBJ ? "{" : "[");
        for (const glj *c = v->child; c; c = c->next) {
            if (c != v->child) glt_puts(b, ", ");
            if (v->type == GLJ_OBJ) { glj_quote(b, c->key, strlen(c->key)); glt_puts(b, ": "); }
            glj_dump(b, c);
        }
        glt_puts(b, v->type == GLJ_OBJ ? "}" : "]");
    }
}

// ---- tokenizer: byte-level BPE, o200k word split -----------------------------------------------
typedef struct { const char *s; uint32_t n; } str;                 // in the mapped file or in glt_vocab.bytes
struct glt_vocab {
    int nt, nm;
    str *tok, *merge; int32_t *type;
    uint32_t *piece_at; char *bytes;                               // decoded bytes of token i: piece_at[i] .. piece_at[i + 1]
    uint32_t *th, *mh; uint32_t tmask, mmask;                      // open-addressed hashes, index + 1
    int byte_id[256]; char b2u[256][2]; uint8_t b2un[256];
};
static uint32_t hash(uint32_t h, const char *s, size_t n) { for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i])*16777619u; return h; }
#define H0 2166136261u
static uint32_t mix(uint32_t h) { h ^= h >> 15; h *= 0x85EBCA6Bu; return h ^ h >> 13; }

static int tok_find(const glt_vocab *v, const char *s, size_t n) {
    for (uint32_t i = mix(hash(H0, s, n)) & v->tmask; v->th[i]; i = (i + 1) & v->tmask) {
        const str *t = &v->tok[v->th[i] - 1];
        if (t->n == n && !memcmp(t->s, s, n)) return (int)v->th[i] - 1;
    }
    return -1;
}
static int merge_rank(const glt_vocab *v, const char *s, size_t a, size_t b) {     // s: left then right, contiguous
    for (uint32_t i = mix(hash(hash(hash(H0, s, a), " ", 1), s + a, b)) & v->mmask; v->mh[i]; i = (i + 1) & v->mmask) {
        const str *t = &v->merge[v->mh[i] - 1];
        if (t->n == a + b + 1 && t->s[a] == ' ' && !memcmp(t->s, s, a) && !memcmp(t->s + a + 1, s + a, b)) return (int)v->mh[i] - 1;
    }
    return -1;
}
static str *read_strings(const glf_kv *k, int *n) {
    if (!k || k->type != 9 || k->atype != 8 || k->n > (1u << 24)) return NULL;
    str *o = glt_alloc(NULL, (size_t)k->n*sizeof *o); const uint8_t *p = k->data;
    for (uint64_t i = 0; i < k->n; i++) { uint64_t len; memcpy(&len, p, 8); o[i] = (str){(const char *)p + 8, (uint32_t)len}; p += 8 + len; }
    *n = (int)k->n; return o;
}
void glt_vocab_free(glt_vocab *v) {
    if (!v) return;
    glt_drop(v->tok); glt_drop(v->merge); glt_drop(v->type); glt_drop(v->piece_at); glt_drop(v->bytes); glt_drop(v->th); glt_drop(v->mh); glt_drop(v);
}
// The strings stay in the mapped file: f must outlive the vocabulary.
glt_vocab *glt_vocab_load(const glf_file *f, char *err, size_t nerr) {
    glt_vocab *v = glt_alloc(NULL, sizeof *v); memset(v, 0, sizeof *v);
    const glf_kv *ty = glf_key(f, "tokenizer.ggml.token_type"), *pre = glf_key(f, "tokenizer.ggml.pre");
    uint64_t pn = 0;
    if (pre && pre->type == 8) memcpy(&pn, pre->data, 8);
    // Some files name the pre-tokenizer after Llama 4, which splits the text the same way.
    const bool known = (pn == 8 && !memcmp(pre->data + 8, "inkling2", 8)) || (pn == 6 && !memcmp(pre->data + 8, "llama4", 6));
    v->tok = read_strings(glf_key(f, "tokenizer.ggml.tokens"), &v->nt);
    v->merge = read_strings(glf_key(f, "tokenizer.ggml.merges"), &v->nm);
    if (!v->tok || !v->merge || v->nt != GLM_VOCAB || !ty || ty->type != 9 || ty->atype != 5 || ty->n != (uint64_t)v->nt || !known) {
        snprintf(err, nerr, "unsupported tokenizer (expected inkling2 or llama4 with %d tokens)", GLM_VOCAB); glt_vocab_free(v); return NULL;
    }
    v->type = glt_alloc(NULL, (size_t)v->nt*4); memcpy(v->type, ty->data, (size_t)v->nt*4);
    for (v->tmask = 1; v->tmask < (uint32_t)v->nt*2; v->tmask <<= 1) {}
    for (v->mmask = 1; v->mmask < (uint32_t)v->nm*2; v->mmask <<= 1) {}
    v->th = glt_zero(v->tmask, 4); v->mh = glt_zero(v->mmask, 4); v->tmask--; v->mmask--;
    for (int i = 0; i < v->nt; i++) {
        uint32_t h = mix(hash(H0, v->tok[i].s, v->tok[i].n)) & v->tmask;
        while (v->th[h]) h = (h + 1) & v->tmask;
        v->th[h] = (uint32_t)i + 1;
    }
    for (int i = 0; i < v->nm; i++) {
        uint32_t h = mix(hash(H0, v->merge[i].s, v->merge[i].n)) & v->mmask;
        while (v->mh[h]) h = (h + 1) & v->mmask;
        v->mh[h] = (uint32_t)i + 1;
    }
    // GPT-2 byte alphabet: printable bytes stand for themselves, the others for U+0100 and up
    int16_t u2b[512]; memset(u2b, -1, sizeof u2b);
    for (int b = 0, x = 256; b < 256; b++) {
        const int c = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : x++;
        char o[4]; v->b2un[b] = (uint8_t)utf8_put(o, (uint32_t)c); memcpy(v->b2u[b], o, 2); u2b[c] = (int16_t)b;
        v->byte_id[b] = tok_find(v, o, v->b2un[b]);
    }
    size_t total = 0;
    for (int i = 0; i < v->nt; i++) total += v->tok[i].n;
    v->bytes = glt_alloc(NULL, total + 1); v->piece_at = glt_alloc(NULL, ((size_t)v->nt + 1)*4);
    uint32_t o = 0;
    for (int i = 0; i < v->nt; i++) {
        const str t = v->tok[i]; v->piece_at[i] = o;
        if (v->type[i] != 1) { memcpy(v->bytes + o, t.s, t.n); o += t.n; continue; }
        for (uint32_t k = 0; k < t.n; ) {
            uint32_t c; const int n = utf8_get(t.s + k, t.n - k, &c);
            if (c < 512 && u2b[c] >= 0) v->bytes[o++] = (char)u2b[c]; else { memcpy(v->bytes + o, t.s + k, (size_t)n); o += (uint32_t)n; }
            k += (uint32_t)n;
        }
    }
    v->piece_at[v->nt] = o;
    return v;
}
const char *glt_piece(const glt_vocab *v, int id, size_t *n) {
    if (id < 0 || id >= v->nt) { *n = 0; return ""; }
    *n = v->piece_at[id + 1] - v->piece_at[id]; return v->bytes + v->piece_at[id];
}
bool glt_is_control(const glt_vocab *v, int id) { return id >= 0 && id < v->nt && v->type[id] != 1; }

static const struct { uint32_t a, b, c; } uranges[] = {
#include "ds4_glimmer_unicode.inc"
};
enum { U_OTHER, U_L, U_M, U_N, U_SPACE };
static int uclass(uint32_t c) {
    int lo = 0, hi = (int)(sizeof uranges/sizeof *uranges) - 1;
    while (lo <= hi) { const int m = (lo + hi)/2; if (c < uranges[m].a) hi = m - 1; else if (c > uranges[m].b) lo = m + 1; else return (int)uranges[m].c; }
    return U_OTHER;
}

typedef struct { int *v; int n, cap; } ivec;
static void push(ivec *o, int t) { if (o->n == o->cap) { o->cap = o->cap*2 + 256; o->v = glt_alloc(o->v, (size_t)o->cap*sizeof(int)); } o->v[o->n++] = t; }

typedef struct { int rank, left, size; } bigram;                   // ties: leftmost first
static int bg_less(const bigram *a, const bigram *b) { return a->rank != b->rank ? a->rank < b->rank : a->left < b->left; }
typedef struct { int at, n, prev, next; } sym;
typedef struct { bigram *h; int n, cap; sym *s; int scap; glt_buf w; } bpe;

static void bpe_try(const glt_vocab *v, bpe *q, int l, int r) {
    if (l < 0 || r < 0) return;
    const int rank = merge_rank(v, q->w.p + q->s[l].at, (size_t)q->s[l].n, (size_t)q->s[r].n);
    if (rank < 0) return;
    if (q->n == q->cap) { q->cap = q->cap*2 + 64; q->h = glt_alloc(q->h, (size_t)q->cap*sizeof *q->h); }
    int i = q->n++; const bigram b = {rank, l, q->s[l].n + q->s[r].n};
    for (; i && bg_less(&b, &q->h[(i - 1)/2]); i = (i - 1)/2) q->h[i] = q->h[(i - 1)/2];
    q->h[i] = b;
}
static bigram bpe_pop(bpe *q) {
    const bigram top = q->h[0], x = q->h[--q->n]; int i = 0;
    for (;;) { int c = 2*i + 1; if (c >= q->n) break; if (c + 1 < q->n && bg_less(&q->h[c + 1], &q->h[c])) c++; if (!bg_less(&q->h[c], &x)) break; q->h[i] = q->h[c]; i = c; }
    q->h[i] = x; return top;
}
static void bpe_word(const glt_vocab *v, bpe *q, const char *s, size_t n, ivec *out) {
    q->w.n = 0; q->n = 0;
    if ((int)n > q->scap) { q->scap = (int)n*2; q->s = glt_alloc(q->s, (size_t)q->scap*sizeof *q->s); }
    for (size_t i = 0; i < n; i++) {
        const uint8_t b = (uint8_t)s[i]; const int at = (int)q->w.n;
        glt_add(&q->w, v->b2u[b], v->b2un[b]);
        q->s[i] = (sym){at, v->b2un[b], (int)i - 1, i + 1 < n ? (int)i + 1 : -1};
    }
    const int whole = tok_find(v, q->w.p, q->w.n);                  // a known word needs no merge
    if (whole >= 0) { push(out, whole); return; }
    for (size_t i = 1; i < n; i++) bpe_try(v, q, (int)i - 1, (int)i);
    while (q->n) {
        const bigram b = bpe_pop(q); sym *l = &q->s[b.left];
        if (!l->n || l->next < 0 || l->n + q->s[l->next].n != b.size) continue;
        sym *r = &q->s[l->next];
        l->n += r->n; r->n = 0; l->next = r->next;
        if (r->next >= 0) q->s[r->next].prev = b.left;
        bpe_try(v, q, l->prev, b.left); bpe_try(v, q, b.left, l->next);
    }
    for (int i = 0; i >= 0; i = q->s[i].next) {
        const int id = tok_find(v, q->w.p + q->s[i].at, (size_t)q->s[i].n);
        if (id >= 0) { push(out, id); continue; }
        for (int k = q->s[i].at; k < q->s[i].at + q->s[i].n; ) { uint32_t c; const int m = utf8_get(q->w.p + k, 4, &c); const int t = tok_find(v, q->w.p + k, (size_t)m); if (t >= 0) push(out, t); k += m; }
    }
}

typedef struct { uint32_t c; uint8_t k; uint32_t at; } cpt;
static int up(const cpt *x) { return (x->k == U_L || x->k == U_M) && !(x->c >= 'a' && x->c <= 'z'); }
static int low(const cpt *x) { return (x->k == U_L || x->k == U_M) && !(x->c >= 'A' && x->c <= 'Z'); }
static int nl(const cpt *x) { return x->c == '\r' || x->c == '\n'; }

static int contraction(const cpt *x, int i, int n) {               // (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (i + 1 >= n || x[i].c != '\'') return i;
    const uint32_t a = x[i + 1].c | 32, b = i + 2 < n ? x[i + 2].c | 32 : 0;
    if (x[i + 1].c > 127) return i;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if (i + 2 < n && x[i + 2].c < 128 && ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))) return i + 3;
    return i;
}
// End of the word that starts at i:
//   P?U*w+C? | P?U+w*C? | \p{N}{1,3} | " "?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// with P = [^\r\n\p{L}\p{N}], U and w = letters and marks except a-z and A-Z, C = contraction
static int word_end(const cpt *x, int i, int n) {
    const int pre = !nl(&x[i]) && x[i].k != U_L && x[i].k != U_N;
    for (int alt = 0; alt < 2; alt++) for (int p = pre; p >= 0; p--) {
        const int j = i + p; int k = j;
        while (k < n && up(&x[k])) k++;
        if (alt == 0) {
            if (k >= n || !low(&x[k])) { while (--k >= j && !low(&x[k])) {} if (k < j) continue; }
        } else if (k == j) continue;
        while (k < n && low(&x[k])) k++;
        return contraction(x, k, n);
    }
    if (x[i].k == U_N) { int k = i + 1; while (k < n && k < i + 3 && x[k].k == U_N) k++; return k; }
    int k = i + (x[i].c == ' ');
    const int b = k;
    while (k < n && x[k].k != U_SPACE && x[k].k != U_L && x[k].k != U_N) k++;
    if (k > b) { while (k < n && (nl(&x[k]) || x[k].c == '/')) k++; return k; }
    for (k = i; k < n && x[k].k == U_SPACE; k++) {}
    for (int e = k; e > i; e--) if (nl(&x[e - 1])) return e;
    return k < n && k > i + 1 ? k - 1 : k;
}
static void encode_text(const glt_vocab *v, bpe *q, const char *s, size_t n, ivec *out) {
    if (!n) return;
    cpt *x = glt_alloc(NULL, (n + 1)*sizeof *x); int m = 0;
    for (size_t i = 0; i < n; m++) { uint32_t c; const int k = utf8_get(s + i, n - i, &c); x[m] = (cpt){c, (uint8_t)uclass(c), (uint32_t)i}; i += (size_t)k; }
    x[m].at = (uint32_t)n;
    for (int i = 0; i < m; ) { const int e = word_end(x, i, m); bpe_word(v, q, s + x[i].at, x[e].at - x[i].at, out); i = e; }
    glt_drop(x);
}
int glt_encode(const glt_vocab *v, const char *s, size_t n, bool special, int **out) {
    ivec o = {0}; bpe q = {0}; size_t from = 0;
    if (special) for (size_t i = 0; i + 1 < n; i++) if (s[i] == '<' && s[i + 1] == '|') {   // every control token reads <|...|>
        const char *e = memchr(s + i + 2, '>', n - i - 2 < 64 ? n - i - 2 : 64);
        const int id = e ? tok_find(v, s + i, (size_t)(e + 1 - s) - i) : -1;
        if (id < 0 || v->type[id] == 1) continue;
        encode_text(v, &q, s + from, i - from, &o); push(&o, id);
        from = (size_t)(e + 1 - s); i = from - 1;
    }
    encode_text(v, &q, s + from, n - from, &o);
    glt_drop(q.h); glt_drop(q.s); glt_free(&q.w);
    *out = o.v; return o.n;
}

// ---- chat template -----------------------------------------------------------------------------
// The format and the fixed sentences below are those of chat_template.jinja of meta-models/Muse-Glimmer-1.5-30B, by Meta,
// Apache License 2.0 (licenses/Apache-2.0.txt).  Changed: rewritten in C, for the requests this server takes.
static void subst(glt_buf *b, const char *s, const char *const (*r)[2]) {      // successive replacements in one string
    glt_buf cur = {0}; glt_puts(&cur, s);
    for (; (*r)[0]; r++) {
        glt_buf nx = {0}; glt_add(&nx, "", 0);
        const char *p = cur.p, *h;
        while ((h = strstr(p, (*r)[0]))) { glt_add(&nx, p, (size_t)(h - p)); glt_puts(&nx, (*r)[1]); p = h + strlen((*r)[0]); }
        glt_puts(&nx, p); glt_free(&cur); cur = nx;
    }
    glt_add(b, cur.p, cur.n); glt_free(&cur);
}
static const char *const ESC[][2] = {{"<|", "< |"}, {"<image>", "< image>"}, {"<video>", "< video>"}, {0, 0}};
static const char *const ESC_HEADER[][2] = {{"<|", "< |"}, {"<image>", "< image>"}, {"<video>", "< video>"}, {"\r", " "}, {"\n", " "}, {0, 0}};
static const char *const ESC_ATTR[][2] = {{"<|", "< |"}, {"<image>", "< image>"}, {"<video>", "< video>"}, {"\r", " "}, {"\n", " "},
    {"&", "&amp;"}, {"\"", "&quot;"}, {"'", "&#39;"}, {"<", "&lt;"}, {">", "&gt;"}, {0, 0}};
static const char *const STRENGTH[][2] = {{"Reasoning effort", "Reasoning strength"}, {"Reasoning Effort", "Reasoning Strength"},
    {"reasoning effort", "reasoning strength"}, {"REASONING EFFORT", "REASONING STRENGTH"}, {0, 0}};

static void esc(glt_buf *b, const char *s) { subst(b, s, ESC); }
void glt_attr(glt_buf *b, const char *s) { subst(b, s, ESC_ATTR); }
static void esc_json(glt_buf *b, const glj *v) { glt_buf t = {0}; glj_dump(&t, v); esc(b, t.p); glt_free(&t); }
static void esc_quoted(glt_buf *b, const char *s) { glt_buf t = {0}; glj_quote(&t, s, strlen(s)); esc(b, t.p); glt_free(&t); }

static int content(glt_buf *b, const glj *c, glt_images *im, char *err, size_t nerr) {
    if (!c || c->type == GLJ_NULL) return 0;
    if (c->type == GLJ_STR) { esc(b, c->s); return 0; }
    if (c->type != GLJ_ARR) { snprintf(err, nerr, "message content must be a string or an array"); return -1; }
    for (const glj *p = c->child; p; p = p->next) {
        const char *t = glj_str(glj_get(p, "type")), *x = glj_str(glj_get(p, "text"));
        if (t && (!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text"))) { if (x) esc(b, x); }
        else if (t && (!strcmp(t, "image_url") || !strcmp(t, "input_image"))) {
            const glj *u = glj_get(p, "image_url"); const char *url = glj_str(u) ? u->s : glj_str(glj_get(u, "url"));
            if (!im) { snprintf(err, nerr, "this server only takes text content: images need the encoder of the model (--vision FILE)"); return -1; }
            if (!url) { snprintf(err, nerr, "an image needs image_url, a data: URL or an object with url"); return -1; }
            if (im->n == GLT_MAX_IMAGES) { snprintf(err, nerr, "at most %d images per request", GLT_MAX_IMAGES); return -1; }
            im->url[im->n++] = url; glt_puts(b, "<|image_start|><|patch|><|image_end|>");
        } else { snprintf(err, nerr, im ? "this server only takes text and image_url content" : "this server only takes text content"); return -1; }
    }
    return 0;
}
static const glj *fn_of(const glj *tool) { const glj *f = glj_get(tool, "function"); return f ? f : tool; }

static int tool_defs(glt_buf *b, const glj *tools, char *err, size_t nerr) {
    glt_puts(b, "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for (const glj *t = tools->child; t; t = t->next) {
        const glj *f = fn_of(t), *p = glj_get(f, "parameters"); const char *name = glj_str(glj_get(f, "name")), *d = glj_str(glj_get(f, "description"));
        const char *ty = glj_str(glj_get(t, "type"));
        const glj *dl = glj_get(f, "defer_loading");
        if (dl && dl->num) { snprintf(err, nerr, "defer_loading is not supported"); return -1; }
        if (!name || (ty && strcmp(ty, "function"))) { snprintf(err, nerr, "only function tools with a name are supported"); return -1; }
        glt_puts(b, "\n{\"name\": "); esc_quoted(b, name); glt_puts(b, ", \"description\": "); esc_quoted(b, d ? d : ""); glt_puts(b, ", \"parameters\": ");
        if (!p || p->type != GLJ_OBJ || !p->child) glt_puts(b, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
        else if (glj_get(p, "additionalProperties")) esc_json(b, p);
        else { glt_buf s = {0}; glj_dump(&s, p); s.p[--s.n] = 0; glt_puts(&s, ", \"additionalProperties\": false}"); esc(b, s.p); glt_free(&s); }
        glt_puts(b, "}");
    }
    glt_puts(b, "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    return 0;
}
static int tool_call(glt_buf *b, const glj *tc, char *err, size_t nerr) {
    const glj *f = fn_of(tc), *a = glj_get(f, "arguments"); const char *name = glj_str(glj_get(f, "name"));
    glj *own = a && a->type == GLJ_STR ? glj_parse(a->s, a->len) : NULL;
    if (a && a->type == GLJ_STR) a = own;
    if (!name || !a || a->type != GLJ_OBJ) { snprintf(err, nerr, "tool call without a name or with arguments that are not a JSON object"); glj_free(own); return -1; }
    subst(b, name, ESC_HEADER); glt_puts(b, "<|message|><atem:function_calls>\n<atem:invoke name=\""); subst(b, name, ESC_ATTR); glt_puts(b, "\">\n");
    for (const glj *v = a->child; v; v = v->next) {
        glt_puts(b, "<atem:parameter name=\""); subst(b, v->key, ESC_ATTR); glt_puts(b, "\">");
        if (v->type == GLJ_STR) esc(b, v->s); else esc_json(b, v);
        glt_puts(b, "</atem:parameter>\n");
    }
    glt_puts(b, "</atem:invoke>\n</atem:function_calls>");
    glj_free(own); return 0;
}
static bool has_strength(const char *s) {                         // "reasoning strength:" in any ASCII case
    const char *w = "reasoning strength:";
    for (; *s; s++) { size_t i = 0; while (w[i] && (s[i] | (s[i] >= 'A' && s[i] <= 'Z' ? 32 : 0)) == w[i]) i++; if (!w[i]) return true; }
    return false;
}
static const char *tool_name(const glj *msgs, const glj *m) {
    const char *n = glj_str(glj_get(m, "name")), *id = glj_str(glj_get(m, "tool_call_id"));
    if (n && *n) return n;
    n = id;
    if (id) for (const glj *x = msgs->child; x; x = x->next) { const glj *t = glj_get(x, "tool_calls"); if (t && t->type == GLJ_ARR) for (t = t->child; t; t = t->next) {
        const char *i = glj_str(glj_get(t, "id")), *f = glj_str(glj_get(fn_of(t), "name")); if (i && f && !strcmp(i, id)) n = f; } }
    return n && *n ? n : NULL;
}

int glt_render(glt_buf *b, const glj *req, const char *date, glt_images *images, char *err, size_t nerr) {
    const glj *msgs = glj_get(req, "messages"), *tools = glj_get(req, "tools"), *kw = glj_get(req, "chat_template_kwargs");
    if (!msgs || msgs->type != GLJ_ARR || !msgs->child) { snprintf(err, nerr, "messages must be a non-empty array"); return -1; }
    const char *choice = glj_str(glj_get(req, "tool_choice")), *effort = glj_str(glj_get(req, "reasoning_effort"));
    if (!tools || tools->type != GLJ_ARR || !tools->child || (choice && !strcmp(choice, "none"))) tools = NULL;
    if (glj_str(glj_get(kw, "reasoning_effort"))) effort = glj_str(glj_get(kw, "reasoning_effort"));
    if (glj_str(glj_get(kw, "current_date"))) date = glj_str(glj_get(kw, "current_date"));
    if (!effort || !*effort) effort = "xhigh";
    const int strength = !strcmp(effort, "low") ? 8 : !strcmp(effort, "medium") ? 32 : !strcmp(effort, "high") ? 256 : !strcmp(effort, "xhigh") ? 512 : 0;
    if (!strength) { snprintf(err, nerr, "unsupported reasoning_effort, expected low, medium, high or xhigh"); return -1; }

    const glj *m = msgs->child; const char *role = glj_str(glj_get(m, "role")); glt_buf ins = {0};
    if (role && (!strcmp(role, "system") || !strcmp(role, "developer"))) {
        glt_buf raw = {0}; glt_add(&raw, "", 0);
        if (content(&raw, glj_get(m, "content"), images, err, nerr)) { glt_free(&raw); return -1; }
        subst(&ins, raw.p, STRENGTH); glt_free(&raw); m = m->next;
    }
    glt_puts(b, "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
    if (date && *date) glt_printf(b, "\n\nCurrent date: %s.", date);
    if (ins.n) { glt_puts(b, "\n\n"); glt_add(b, ins.p, ins.n); }
    int bad = 0;
    if (tools) { glt_puts(b, "\n\n"); bad = tool_defs(b, tools, err, nerr); }
    const glj *rf = glj_get(req, "response_format"), *schema = glj_get(glj_get(rf, "json_schema"), "schema"); const char *rt = glj_str(glj_get(rf, "type"));
    if (rt && !strcmp(rt, "json_schema") && schema && schema->type == GLJ_OBJ) {
        glt_puts(b, "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: "); esc_json(b, schema);
    }
    if (!ins.n || !has_strength(ins.p)) glt_printf(b, "\n\nReasoning strength: %d.", strength);
    glt_free(&ins);
    if (bad) return -1;
    glt_puts(b, "\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if (tools) glt_puts(b, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    glt_puts(b, "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", ");
    if (tools) { glt_puts(b, "\"[func_name] (e.g., "); subst(b, glj_str(glj_get(fn_of(tools->child), "name")), ESC_HEADER); glt_puts(b, ")\", "); }
    glt_puts(b, "\"user\".<|eot|>");

    for (; m; m = m->next) {
        role = glj_str(glj_get(m, "role"));
        const glj *c = glj_get(m, "content"); const char *nr = glj_str(glj_get(m->next, "role"));
        if (!role) { snprintf(err, nerr, "message without a role"); return -1; }
        if (!strcmp(role, "system") || !strcmp(role, "developer") || !strcmp(role, "user")) {
            glt_printf(b, "<|start|>%s<|message|>", role);
            if (content(b, c, images, err, nerr)) return -1;
            glt_puts(b, "<|eot|>");
        } else if (!strcmp(role, "tool")) {
            const char *n = tool_name(msgs, m);
            if (!n) { snprintf(err, nerr, "tool message without a name or a matching tool_call_id"); return -1; }
            glt_puts(b, "<|start|>tool "); subst(b, n, ESC_HEADER); glt_puts(b, "<|message|><tool_output name=\""); subst(b, n, ESC_ATTR); glt_puts(b, "\">\n");
            if (content(b, c, images, err, nerr)) return -1;
            glt_puts(b, "\n</tool_output><|eot|>");
        } else if (!strcmp(role, "assistant")) {
            const char *th = glj_str(glj_get(m, "reasoning_content")); const glj *tc = glj_get(m, "tool_calls");
            if (!th || !*th) th = glj_str(glj_get(m, "reasoning"));
            if (th && *th) { glt_puts(b, "<|start|>assistant to=self<|message|>"); esc(b, th); glt_puts(b, "<|eom|>"); } else th = NULL;
            glt_buf body = {0}; glt_add(&body, "", 0);
            if (content(&body, c, images, err, nerr)) { glt_free(&body); return -1; }
            if (tc && tc->type == GLJ_ARR && tc->child) {
                if (body.n) { glt_puts(b, "<|start|>assistant to=commentary<|message|>"); glt_add(b, body.p, body.n); glt_puts(b, "<|eom|>"); }
                for (const glj *t = tc->child; t; t = t->next) {
                    glt_puts(b, "<|start|>assistant to=");
                    if (tool_call(b, t, err, nerr)) { glt_free(&body); return -1; }
                    glt_puts(b, t->next || (nr && !strcmp(nr, role)) ? "<|eom|>" : "<|eot|>");
                }
            } else if (body.n || !th) {
                const char *to = glj_str(glj_get(m, "recipient")); const glj *et = glj_get(m, "end_turn");
                if (!to || !*to) to = "user";
                const bool user = !strcmp(to, "user"), own = !strcmp(to, "self") || !strcmp(to, "commentary");
                glt_puts(b, "<|start|>assistant to="); subst(b, to, ESC_HEADER); glt_puts(b, "<|message|>"); glt_add(b, body.p, body.n);
                glt_puts(b, user || (!own && et && et->num) ? "<|eot|>" : "<|eom|>");
            }
            glt_free(&body);
        }
    }
    glt_puts(b, "<|start|>assistant");
    return 0;
}
