// Constrained output for Muse Glimmer.
//
// The turn of the model is a grammar over bytes and five control tokens.  It runs as a set of stacks: a frame says what
// to read next, its parent what follows.  Frames, sets and transitions are shared by content, so that the automaton is
// built once, where the text goes.  Every frame kept can be completed: schemas without a finite value are refused, and a
// container opens only if its value fits in the depth left.  All single bytes are tokens, so no state is a dead end.
#include "ds4_glimmer_guide.h"
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { S_START = 256, S_MESSAGE, S_EOM, S_EOT, S_EOS, NSYM };
enum {
    MAX_DEPTH = 64, NEVER = 255,                                   // nested containers; height of a node without a finite value
    MAX_NODES = 1 << 16, MAX_TEXT = 1 << 20, MAX_ALT = 256,         // size of the schemas of a request
    MAX_ITEMS = 65536,                                             // largest minItems
    MAX_SET = 512, MAX_STATES = 1 << 18, MAX_FRAMES = 1 << 22,     // readings followed at once, size of the automaton: past them it gives up
    MAX_INDENT = 40, MAX_DIGITS = 40, MAX_EXP = 2, MAX_NAME = 128,
    SMALL = 4096                                                   // longest list of allowed tokens
};
static const char CLOSE_PARAM[] = "</atem:parameter>", OPEN_CALL[] = "<atem:function_calls>\n<atem:invoke name=\"",
                  CLOSE_CALL[] = "</atem:invoke>\n</atem:function_calls>", OPEN_PARAM[] = "<atem:parameter name=\"";

// ---- the vocabulary as a tree, in depth-first order ------------------------------------------------
typedef struct { uint8_t *byte, *depth; int *skip, *tok, n; } vtree;     // skip: first node after the subtree; tok or -1
static vtree V; static pthread_mutex_t vlock = PTHREAD_MUTEX_INITIALIZER;

#define mem glt_alloc
#define GROW(p, n, cap) do { if ((n) >= (cap)) { (cap) = (cap)*2 + 64; (p) = mem((p), (size_t)(cap)*sizeof *(p)); } } while (0)

static const glt_vocab *sort_vocab;
static int by_bytes(const void *a, const void *b) {
    size_t n, m; const int x = *(const int *)a, y = *(const int *)b; const char *p = glt_piece(sort_vocab, x, &n), *q = glt_piece(sort_vocab, y, &m);
    const int c = memcmp(p, q, n < m ? n : m); return c ? c : n != m ? (n < m ? -1 : 1) : x - y;
}
static bool more_nodes(vtree *t, int cap) {
    uint8_t *b = realloc(t->byte, (size_t)cap); if (b) t->byte = b;
    uint8_t *d = realloc(t->depth, (size_t)cap); if (d) t->depth = d;
    int *s = realloc(t->skip, (size_t)cap*sizeof(int)); if (s) t->skip = s;
    int *k = realloc(t->tok, (size_t)cap*sizeof(int)); if (k) t->tok = k;
    return b && d && s && k;
}
// It outlives the request that needs it first, so it belongs to no pool.  1, 0: tokens are missing, -1: no memory, for now.
static int vtree_load(const glt_vocab *v) {
    pthread_mutex_lock(&vlock);
    if (!V.n) {
        int *id = malloc(GLM_VOCAB*sizeof(int)), k = 0, cap = 0, up[256], n = 0, seen = 0; const char *prev = ""; size_t np = 0; vtree t = {0};
        bool ok = id;
        for (int i = 0; ok && i < GLM_VOCAB; i++) { size_t m; glt_piece(v, i, &m); if (m && m < 256 && !glt_is_control(v, i)) id[k++] = i; }
        if (ok) { sort_vocab = v; qsort(id, (size_t)k, sizeof *id, by_bytes); }
        for (int i = 0; ok && i < k; i++) {
            size_t m, l = 0; const char *p = glt_piece(v, id[i], &m);
            while (l < m && l < np && p[l] == prev[l]) l++;
            if (l == m) continue;                                   // same bytes as another token: this one is never chosen
            for (size_t d = l; d < np; d++) t.skip[up[d]] = n;
            for (size_t d = l; d < m; d++) {
                if (n >= cap && !(ok = more_nodes(&t, cap = cap*2 + 65536))) break;
                t.byte[n] = (uint8_t)p[d]; t.depth[n] = (uint8_t)d; t.tok[n] = -1; up[d] = n++;
            }
            if (!ok) break;
            t.tok[n - 1] = id[i]; seen += m == 1; prev = p; np = m;
        }
        free(id);
        if (ok) { for (size_t d = 0; d < np; d++) t.skip[up[d]] = n; t.n = seen == 256 ? n : -1; V = t; }
        else { free(t.byte); free(t.depth); free(t.skip); free(t.tok); }
    }
    const int r = V.n > 0 ? 1 : V.n ? 0 : -1;
    pthread_mutex_unlock(&vlock);
    return r;
}

// ---- grammar --------------------------------------------------------------------------------------
enum { K_ALT, K_SEQ, K_LIT, K_OBJ, K_ARR, K_STR, K_NUM, K_INT, K_LITS, K_TEXT, K_FREE, K_NAME, K_PARAMS };
typedef struct {
    uint8_t kind, h, tuple, open;                                  // h: containers that its smallest value nests; open: extra keys asked for
    int kid, nkid;                                                 // in kids; LIT: in syms
    int min, max;                                                  // ARR, max < 0: none
    int ap, trie, req;                                             // OBJ: node of the extra keys or -1; keys; req[i]: first required key from i
    const glj *src; bool one;                                      // LITS: where the values come from
} node;
typedef struct { int child, next, up, term, ids, nids; uint8_t byte, u; } tnode;   // term: number of the string that ends here; u: state of the JSON string
typedef struct { int parent, node, a, b; uint8_t op, depth; uint32_t mark; } frame;
typedef struct { int at, n; uint8_t accept, list; int nl, *l; int32_t *to; } state;      // list: 0 unknown, 1 small, 2 long
typedef struct { const glj *key; int node; } memo;
typedef struct { const char *name; int node; } tool;               // node: K_PARAMS

struct glg {
    const glt_vocab *v;
    node *nd; int nnd, cnd;
    int *kids; const char **names; int nkids, ckids, cnames;       // names: keys of the objects, alongside their kids
    int *req; int nreq, creq;
    uint16_t *syms; int nsyms, csyms;
    tnode *t; int nt, ct; int *ids, nids;
    memo *mm; int nmm, cmm, mmask;                                 // schema -> node, open addressing
    const glj **todo; int *todo_node; int ntodo, ctodo, ctodo2;
    tool *tools; int ntools, ctools;
    int n_any, n_never, n_str, n_num, n_int, n_bool, n_null, n_end, turn;
    const glj *root; const char *what; char *err; size_t nerr; bool bad;
    // the automaton
    frame *f; int nf, cf; int *fh; int fmask; uint32_t stamp;
    int *wl; int nwl, cwl; int *set; int nset, cset; bool accept;
    int *pool; int npool, cpool; state *s; int ns, cs; int *sh; int smask; size_t listed;      // listed: ids in the lists of the states
    const char *over;                                              // why it gave up, or null
};

static bool path_to(const glj *v, const glj *t, glt_buf *b) {       // JSON pointer of t under v
    if (v == t) return true;
    int i = 0;
    for (const glj *c = v->child; c; c = c->next, i++) {
        const size_t n = b->n;
        if (v->type == GLJ_OBJ) glt_printf(b, "/%s", c->key); else glt_printf(b, "/%d", i);
        if (path_to(c, t, b)) return true;
        b->n = n;
    }
    return false;
}
static void fail(glg *g, const glj *at, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void fail(glg *g, const glj *at, const char *fmt, ...) {
    if (g->bad) return;
    char m[200]; va_list a; va_start(a, fmt); vsnprintf(m, sizeof m, fmt, a); va_end(a);
    glt_buf b = {0}; glt_puts(&b, "#"); if (at && g->root) path_to(g->root, at, &b);
    b.p[b.n > 80 ? 80 : b.n] = 0;
    snprintf(g->err, g->nerr, "%s: %s (at %s)", g->what, m, b.p); glt_free(&b); g->bad = true;
}

static int new_node(glg *g, int kind) {
    if (g->nnd >= MAX_NODES) { fail(g, NULL, "the schema is too large, at most %d parts", MAX_NODES); return 0; }
    GROW(g->nd, g->nnd, g->cnd);
    g->nd[g->nnd] = (node){.kind = (uint8_t)kind, .h = NEVER, .max = -1, .ap = -1, .trie = -1, .kid = g->nkids}; return g->nnd++;
}
static void add_kid(glg *g, int n, int kid, const char *name) {     // the kids of a node are added in one go
    if (!g->nd[n].nkid) g->nd[n].kid = g->nkids;
    if (g->nkids >= g->ckids) { g->ckids = g->ckids*2 + 64; g->kids = mem(g->kids, (size_t)g->ckids*sizeof(int)); g->names = mem(g->names, (size_t)g->ckids*sizeof(char *)); }
    g->kids[g->nkids] = kid; g->names[g->nkids++] = name; g->nd[n].nkid++;
}
static int group(glg *g, int kind, int n, const int *kid) { const int r = new_node(g, kind); for (int i = 0; i < n; i++) if (kid[i] >= 0) add_kid(g, r, kid[i], NULL); return r; }
// Literal: bytes, with \1 <|message|>, \2 <|eom|>, \3 <|start|>, \4 <|eot|>, \5 <|eos|>.
static int literal(glg *g, const char *s) {
    const int r = new_node(g, K_LIT); g->nd[r].kid = g->nsyms;
    for (; *s; s++) {
        GROW(g->syms, g->nsyms, g->csyms);
        g->syms[g->nsyms++] = (uint8_t)*s > 5 ? (uint8_t)*s : (uint16_t[]){0, S_MESSAGE, S_EOM, S_START, S_EOT, S_EOS}[(int)*s]; g->nd[r].nkid++;
    }
    return r;
}

// ---- lexical automata: next state, -1 forbidden, -2 end --------------------------------------------
static int utf8_step(int u, int b) {                               // 0: between characters
    const bool c = b >= 0x80 && b < 0xC0;
    switch (u) {
    case 0: return b < 0x80 ? 0 : b < 0xC2 ? -1 : b < 0xE0 ? 1 : b == 0xE0 ? 4 : b == 0xED ? 5 : b < 0xF0 ? 2 : b == 0xF0 ? 6 : b < 0xF4 ? 3 : b == 0xF4 ? 7 : -1;
    case 1: case 2: case 3: return c ? u - 1 : -1;
    case 4: return c && b >= 0xA0 ? 1 : -1;
    case 5: return c && b < 0xA0 ? 1 : -1;
    case 6: return c && b >= 0x90 ? 2 : -1;
    default: return c && b < 0x90 ? 2 : -1;
    }
}
static int hexv(int b) { return b >= '0' && b <= '9' ? b - '0' : (b | 32) >= 'a' && (b | 32) <= 'f' ? (b | 32) - 'a' + 10 : -1; }
// Inside a JSON string, after its opening quote.  A high surrogate must be followed by a low one.
static int str_step(int u, int b) {
    if (u == 0) return b == '"' ? -2 : b == '\\' ? 8 : b < 0x20 ? -1 : utf8_step(0, b);
    if (u < 8) return utf8_step(u, b);
    const int h = hexv(b);
    switch (u) {
    case 8:  return b == 'u' ? 9 : b && strchr("\"\\/bfnrt", b) ? 0 : -1;
    case 9:  return h < 0 ? -1 : h == 13 ? 10 : 11;
    case 10: return h < 0 || h >= 12 ? -1 : h < 8 ? 12 : 14;
    case 11: return h < 0 ? -1 : 12;
    case 12: return h < 0 ? -1 : 13;
    case 13: return h < 0 ? -1 : 0;
    case 14: return h < 0 ? -1 : 15;
    case 15: return h < 0 ? -1 : 16;
    case 16: return b == '\\' ? 17 : -1;
    case 17: return b == 'u' ? 18 : -1;
    case 18: return h == 13 ? 19 : -1;
    default: return h >= 12 ? 12 : -1;
    }
}
// Number: phase*256 + digits read in it.  1 minus, 2 zero, 3 integer digits, 4 point, 5 decimals, 6 e, 7 its sign, 8 its digits.
static int num_step(int a, int b, bool integer, bool bounded) {
    const int p = a >> 8, k = a & 255; const bool d = b >= '0' && b <= '9';
    if (d) {
        if (p <= 1) return b == '0' ? 2 << 8 : 3 << 8 | 1;
        if (p == 2) return -1;
        const int q = p == 4 ? 5 : p == 6 || p == 7 ? 8 : p, n = q == p ? k + 1 : 1;
        if (bounded && n > (q == 8 ? MAX_EXP : MAX_DIGITS)) return -1;
        return q << 8 | (n < 255 ? n : 254);
    }
    if (b == '-' && p == 0) return 1 << 8;
    if (integer) return -1;
    if (b == '.' && (p == 2 || p == 3)) return 4 << 8;
    if ((b | 32) == 'e' && (p == 2 || p == 3 || p == 5)) return 6 << 8;
    return (b == '-' || b == '+') && p == 6 ? 7 << 8 : -1;
}
static bool num_done(int a) { const int p = a >> 8; return p == 2 || p == 3 || p == 5 || p == 8; }
static bool good_number(const glj *v) {                            // the parser of the request takes more than JSON
    int a = 0; for (size_t i = 0; i < v->len && a >= 0; i++) a = num_step(a, (uint8_t)v->s[i], false, false);
    return a >= 0 && num_done(a);
}

// ---- sets of strings --------------------------------------------------------------------------------
static int trie_new(glg *g) { GROW(g->t, g->nt, g->ct); g->t[g->nt] = (tnode){-1, -1, -1, -1, 0, 0, 0, 254}; return g->nt++; }
static int trie_child(const glg *g, int t, int b) { for (t = g->t[t].child; t >= 0 && g->t[t].byte != b; t = g->t[t].next) {} return t; }
static int trie_add(glg *g, int t, const char *s, size_t n, int term) {     // the last node, or -1: already there
    for (size_t i = 0; i < n; i++) {
        int c = trie_child(g, t, (uint8_t)s[i]);
        if (c < 0) {
            if (g->nt >= MAX_TEXT) { fail(g, NULL, "the names and values of the schema are too long, at most %d bytes", MAX_TEXT); return t; }
            GROW(g->t, g->nt, g->ct); c = g->nt++;
            const int u = g->t[t].u, w = u == 254 ? 0 : str_step(u, (uint8_t)s[i]);
            g->t[c] = (tnode){-1, g->t[t].child, t, -1, 0, 0, (uint8_t)s[i], (uint8_t)(w < 0 ? 0 : w)}; g->t[t].child = c;
        }
        t = c;
    }
    if (g->t[t].term >= 0) return -1;
    g->t[t].term = term; return t;
}

// ---- JSON schema -> grammar ---------------------------------------------------------------------------
static int node_of(glg *g, const glj *s) {                          // the node of a schema, filled later
    if (s->type == GLJ_BOOL) return s->num ? g->n_any : g->n_never;
    uint32_t h = (uint32_t)(((uintptr_t)s >> 4)*2654435761u) & (uint32_t)g->mmask;
    for (; g->mm[h].key; h = (h + 1) & (uint32_t)g->mmask) if (g->mm[h].key == s) return g->mm[h].node;
    const int n = new_node(g, K_ALT);
    g->mm[h] = (memo){s, n};
    if (++g->nmm*2 > g->mmask) {
        memo *old = g->mm; const int m = g->mmask; g->mmask = m*2 + 1; g->mm = glt_zero((size_t)g->mmask + 1, sizeof *g->mm);
        for (int i = 0; i <= m; i++) if (old[i].key) { uint32_t k = (uint32_t)(((uintptr_t)old[i].key >> 4)*2654435761u) & (uint32_t)g->mmask; while (g->mm[k].key) k = (k + 1) & (uint32_t)g->mmask; g->mm[k] = old[i]; }
        glt_drop(old);
    }
    GROW(g->todo, g->ntodo, g->ctodo); GROW(g->todo_node, g->ntodo, g->ctodo2);
    g->todo[g->ntodo] = s; g->todo_node[g->ntodo++] = n; return n;
}
static const glj *resolve(glg *g, const glj *ref) {                  // local JSON pointer, in a URI fragment
    const char *p = glj_str(ref); const glj *v = g->root; glt_buf u = {0}, k = {0}; bool twice = false;
    if (p && *p == '#' && strlen(p) == ref->len) for (p++, glt_add(&u, "", 0); *p; p++) {            // the escapes of the URI come off first
        char c = *p;
        if (c == '%' && hexv(p[1]) >= 0 && hexv(p[2]) >= 0) { c = (char)(hexv(p[1])*16 + hexv(p[2])); p += 2; }
        glt_add(&u, &c, 1);
    }
    if (!u.p || (u.n && *u.p != '/')) { glt_free(&u); fail(g, ref, "$ref must be a local pointer such as #/$defs/name"); return NULL; }
    for (size_t i = 0; i < u.n && v; ) {
        k.n = 0; glt_add(&k, "", 0);
        for (i++; i < u.n && u.p[i] != '/'; i++) {
            char c = u.p[i];
            if (c == '~' && (u.p[i + 1] == '0' || u.p[i + 1] == '1')) c = u.p[++i] == '0' ? '~' : '/';
            glt_add(&k, &c, 1);
        }
        if (v->type == GLJ_ARR) {
            const bool index = k.n && k.n < 10 && strspn(k.p, "0123456789") == k.n && (*k.p != '0' || k.n == 1);
            v = index ? v->child : NULL; for (long j = index ? strtol(k.p, NULL, 10) : 0; v && j; j--) v = v->next;
        } else {
            const glj *c = v->type == GLJ_OBJ ? v->child : NULL; v = NULL;
            for (; c; c = c->next) if (c->klen == k.n && !memcmp(c->key, k.p, k.n)) { twice |= v != NULL; v = c; }
        }
    }
    glt_free(&u); glt_free(&k);
    if (twice) { fail(g, ref, "$ref \"%.80s\" goes through a name given twice", glj_str(ref)); return NULL; }
    if (!v || (v->type != GLJ_OBJ && v->type != GLJ_BOOL)) { fail(g, ref, "$ref \"%.80s\" points to no schema", glj_str(ref)); return NULL; }
    return v;
}
static bool whole_key(glg *g, const glj *v) {                       // a NUL would cut the name
    if (v->klen == strlen(v->key)) return true;
    fail(g, v, "a name holds a NUL character"); return false;
}
static int object_node(glg *g) { const int r = new_node(g, K_OBJ), t = trie_new(g); if (!g->bad) g->nd[r].trie = t; return r; }
static void add_key(glg *g, int obj, const char *key, int value, const glj *at) {
    glt_buf q = {0}; glj_quote(&q, key, strlen(key));
    if (trie_add(g, g->nd[obj].trie, q.p, q.n, g->nd[obj].nkid) < 0) fail(g, at, "the name \"%.60s\" appears twice", key);
    glt_free(&q); add_kid(g, obj, value, key);
}
static void set_required(glg *g, int obj, const uint8_t *need) {      // need null: every key
    const int n = g->nd[obj].nkid, at = g->nreq;
    while (g->nreq + n + 1 > g->creq) { g->creq = g->creq*2 + 64; g->req = mem(g->req, (size_t)g->creq*sizeof(int)); }
    g->req[at + n] = n;
    for (int i = n - 1; i >= 0; i--) g->req[at + i] = !need || need[i] ? i : g->req[at + i + 1];
    g->nreq += n + 1; g->nd[obj].req = at;
}
static void open_quote(glg *g, int obj) {                           // a key starts with a quote even when none is declared
    const int t = g->nd[obj].trie;
    if (trie_child(g, t, '"') < 0) { GROW(g->t, g->nt, g->ct); const int c = g->nt++; g->t[c] = (tnode){-1, -1, t, -1, 0, 0, '"', 0}; g->t[t].child = c; }
}
static int const_node(glg *g, const glj *v) {
    if (g->bad) return 0;
    if (v->type == GLJ_OBJ) {
        const int o = object_node(g); if (g->bad) return 0;
        int *k = NULL, n = 0, c = 0;
        for (const glj *x = v->child; x; x = x->next) { if (!whole_key(g, x)) break; GROW(k, n, c); k[n++] = const_node(g, x); }
        if (!g->bad) { const glj *x = v->child; for (int i = 0; i < n && !g->bad; i++, x = x->next) add_key(g, o, x->key, k[i], x); open_quote(g, o); set_required(g, o, NULL); }
        glt_drop(k); return o;
    }
    if (v->type == GLJ_ARR) {
        int *k = NULL, n = 0, c = 0; for (const glj *x = v->child; x; x = x->next) { GROW(k, n, c); k[n++] = const_node(g, x); }
        const int a = group(g, K_ARR, n, k); glt_drop(k); g->nd[a].tuple = 1; g->nd[a].min = g->nd[a].max = n; return a;
    }
    if (v->type == GLJ_NUM && !good_number(v)) { fail(g, v, "%.40s is not a JSON number", v->s); return 0; }
    const int l = new_node(g, K_LITS), t = trie_new(g); glt_buf b = {0}; glj_dump(&b, v); trie_add(g, t, b.p, b.n, 0); glt_free(&b);
    g->nd[l].trie = t; g->nd[l].src = v; g->nd[l].one = true; return l;
}

enum { T_OBJ = 1, T_ARR = 2, T_STR = 4, T_NUM = 8, T_INT = 16, T_BOOL = 32, T_NULL = 64, T_ALL = T_OBJ | T_ARR | T_STR | T_NUM | T_BOOL | T_NULL };
// Whether a number is an integer, from its digits: a double would round 1.00000000000000001 to 1.
static bool whole_number(const glj *v) {
    long long zeros = 0, point = 0, e = 0; bool any = false, dot = false; const char *s = v->s;      // zeros: at the end of the digits
    for (; *s && (*s | 32) != 'e'; s++) {
        if (*s == '.') dot = true;
        if (*s < '0' || *s > '9') continue;
        if (*s != '0') { any = true; zeros = 0; } else zeros++;
        point += dot;
    }
    if (*s) { const bool neg = *++s == '-'; for (; *s; s++) if (*s >= '0' && *s <= '9' && e < 1000000000000) e = e*10 + *s - '0'; if (neg) e = -e; }
    return !any || zeros - point + e >= 0;
}
static bool of_type(const glj *v, int types) {
    switch (v->type) {
    case GLJ_NULL: return types & T_NULL; case GLJ_BOOL: return types & T_BOOL; case GLJ_STR: return types & T_STR;
    case GLJ_NUM: return (types & T_NUM) || ((types & T_INT) && whole_number(v)); case GLJ_ARR: return types & T_ARR; default: return types & T_OBJ;
    }
}
static const char *const WORDS[] = {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "enum", "const", "anyOf", "$ref",
    "$defs", "definitions", "title", "description", "default", "examples", "$comment", "$schema", "deprecated", "readOnly", "writeOnly"};   // from $defs on: no effect on validity
enum { W_TYPE, W_PROPS, W_REQ, W_AP, W_ITEMS, W_MIN, W_MAX, W_ENUM, W_CONST, W_ANY, W_REF, W_FREE, W_N = sizeof WORDS/sizeof *WORDS };

static bool count_of(glg *g, const glj *v, int *out) {
    if (!v) return true;
    if (v->type != GLJ_NUM || v->num < 0 || !whole_number(v)) { fail(g, v, "%s must be a non-negative integer", v->key); return false; }
    if (v->num > MAX_ITEMS && !strcmp(v->key, "minItems")) { fail(g, v, "minItems is %.20s, at most %d can be guaranteed", v->s, MAX_ITEMS); return false; }
    *out = v->num > 1e9 ? 1000000000 : (int)v->num; return true;
}
static int schema_object(glg *g, const glj *const *w, const glj *s) {
    const glj *props = w[W_PROPS], *req = w[W_REQ], *ap = w[W_AP]; const int o = object_node(g);
    if (g->bad) return 0;
    if (props && props->type != GLJ_OBJ) { fail(g, props, "properties must be an object"); return 0; }
    if (ap && ap->type != GLJ_OBJ && ap->type != GLJ_BOOL) { fail(g, ap, "additionalProperties must be a schema or a boolean"); return 0; }
    const int extra = ap ? node_of(g, ap) : g->n_any;
    int n = 0, c = 0, *k = NULL; const char **name = NULL; int cn = 0; const glj **at = NULL; int ca = 0;
    for (const glj *p = props ? props->child : NULL; p && whole_key(g, p); p = p->next) {
        if (p->type != GLJ_OBJ && p->type != GLJ_BOOL) { fail(g, p, "a schema must be an object or a boolean"); break; }
        GROW(k, n, c); GROW(name, n, cn); GROW(at, n, ca); k[n] = node_of(g, p); at[n] = p; name[n++] = p->key;
    }
    for (int i = 0; i < n && !g->bad; i++) add_key(g, o, name[i], k[i], at[i]);
    uint8_t *need = glt_zero((size_t)n + 1, 1); int cap = n + 1;
    if (req && req->type != GLJ_ARR) fail(g, req, "required must be an array of names");
    for (const glj *r = req && !g->bad ? req->child : NULL; r && !g->bad; r = r->next) {
        if (!glj_str(r) || strlen(r->s) != r->len) { fail(g, req, "required must be an array of names"); break; }
        glt_buf q = {0}; glj_quote(&q, r->s, r->len); int t = g->nd[o].trie;
        for (size_t i = 0; i < q.n && t >= 0; i++) t = trie_child(g, t, (uint8_t)q.p[i]);
        glt_free(&q);
        int j = t >= 0 ? g->t[t].term : -1;
        if (j < 0) {                                               // not declared: it takes the schema of the extra keys
            if (extra == g->n_never) { fail(g, req, "\"%.60s\" is required but not declared, and additionalProperties is false", r->s); break; }
            j = g->nd[o].nkid;
            if (j >= cap) { need = mem(need, (size_t)cap*2 + 1); memset(need + cap, 0, (size_t)cap + 1); cap = cap*2 + 1; }
            // the kids of a node are contiguous: nothing else was added since the properties
            add_key(g, o, r->s, extra, r);
        }
        need[j] = 1;
    }
    if (!g->bad) {
        open_quote(g, o); set_required(g, o, need);
        // Without additionalProperties, declared properties close the object: stricter than the schema, never against it.
        g->nd[o].open = ap && extra != g->n_never;
        if (extra != g->n_never && (ap || !props)) g->nd[o].ap = extra;
    }
    glt_drop(need); glt_drop(k); glt_drop(name); glt_drop(at); (void)s; return o;
}
static void schema_fill(glg *g, const glj *s, int n) {
    const glj *w[W_N] = {0}; int only = 0, kid[8], nk = 0;
    if (s->type != GLJ_OBJ) { fail(g, s, "a schema must be an object or a boolean"); return; }
    for (const glj *c = s->child; c; c = c->next) {
        int i = 0; while (i < W_N && strcmp(c->key, WORDS[i])) i++;
        if (i == W_N) { fail(g, s, "\"%.60s\" cannot be guaranteed and is not supported", c->key); return; }
        if (w[i]) { fail(g, s, "\"%s\" appears twice", c->key); return; }
        w[i] = c; if (i < W_FREE) only++;
    }
    if (w[W_REF]) {
        if (only > 1) { fail(g, s, "$ref together with other constraints is not supported"); return; }
        const glj *t = resolve(g, w[W_REF]); if (t) add_kid(g, n, node_of(g, t), NULL);
        return;
    }
    if (w[W_ANY]) {
        const glj *a = w[W_ANY]; int m = 0;
        if (only > 1) { fail(g, s, "anyOf together with other constraints is not supported"); return; }
        if (a->type != GLJ_ARR || !a->child) { fail(g, a, "anyOf must be a non-empty array"); return; }
        for (const glj *c = a->child; c; c = c->next, m++) if (c->type != GLJ_OBJ && c->type != GLJ_BOOL) { fail(g, c, "a schema must be an object or a boolean"); return; }
        if (m > MAX_ALT) { fail(g, a, "anyOf has more than %d alternatives", MAX_ALT); return; }
        for (const glj *c = a->child; c; c = c->next) add_kid(g, n, node_of(g, c), NULL);
        return;
    }
    int types = 0; const glj *t = w[W_TYPE];
    if (t) {
        static const char *const name[] = {"object", "array", "string", "number", "integer", "boolean", "null"};
        if (t->type != GLJ_STR && (t->type != GLJ_ARR || !t->child)) { fail(g, t, "type must be a name or an array of names"); return; }
        for (const glj *x = t->type == GLJ_ARR ? t->child : t; x; x = t->type == GLJ_ARR ? x->next : NULL) {
            int i = 0; while (i < 7 && !(glj_str(x) && !strcmp(x->s, name[i]))) i++;
            if (i == 7) { fail(g, t, "unknown type"); return; }
            types |= 1 << i;
        }
    }
    const bool obj = w[W_PROPS] || w[W_REQ] || w[W_AP], arr = w[W_ITEMS] || w[W_MIN] || w[W_MAX];
    if (w[W_ENUM] || w[W_CONST]) {
        const glj *e = w[W_ENUM]; if (!types) types = T_ALL;
        if (e && w[W_CONST]) { fail(g, s, "enum together with const is not supported"); return; }
        if (e && (e->type != GLJ_ARR || !e->child)) { fail(g, e, "enum must be a non-empty array"); return; }
        int text = -1, rest = -1, *k = NULL, m = 0, c = 0, deep = 0;    // strings, other scalars, containers
        for (const glj *v = e ? e->child : w[W_CONST]; v && !g->bad; v = e ? v->next : NULL) {
            if (!of_type(v, types)) continue;
            if (v->type == GLJ_OBJ || v->type == GLJ_ARR) {
                if (obj || arr) { fail(g, s, "enum or const with objects or arrays, together with other constraints, is not supported"); break; }
                if (++deep > MAX_ALT) { fail(g, s, "enum has more than %d objects and arrays", MAX_ALT); break; }
                GROW(k, m, c); k[m++] = const_node(g, v); continue;
            }
            if (v->type == GLJ_NUM && !good_number(v)) { fail(g, v, "%.40s is not a JSON number", v->s); break; }
            int *l = v->type == GLJ_STR ? &text : &rest;
            if (*l < 0) { *l = new_node(g, K_LITS); const int r = trie_new(g); g->nd[*l].trie = r; g->nd[*l].src = e ? e->child : v; g->nd[*l].one = !e; }
            glt_buf b = {0}; glj_dump(&b, v); trie_add(g, g->nd[*l].trie, b.p, b.n, 0); glt_free(&b);
        }
        if (!g->bad) { if (text >= 0) add_kid(g, n, text, NULL); if (rest >= 0) add_kid(g, n, rest, NULL); for (int i = 0; i < m; i++) add_kid(g, n, k[i], NULL); }
        glt_drop(k); return;
    }
    if (!types) types = obj || arr ? (obj ? T_OBJ : 0) | (arr ? T_ARR : 0) : T_ALL;      // properties without a type: an object
    if (types & T_OBJ) kid[nk++] = schema_object(g, w, s);
    if ((types & T_ARR) && !g->bad) {
        const glj *it = w[W_ITEMS]; int lo = 0, hi = -1;
        if (it && it->type != GLJ_OBJ && it->type != GLJ_BOOL) { fail(g, it, "items must be one schema, a list of them is not supported"); return; }
        if (!count_of(g, w[W_MIN], &lo) || !count_of(g, w[W_MAX], &hi)) return;
        const int item = it ? node_of(g, it) : g->n_any, a = group(g, K_ARR, 1, &item);
        g->nd[a].min = hi >= 0 && lo > hi ? -1 : lo; g->nd[a].max = hi; kid[nk++] = a;      // min -1: impossible
    }
    if (types & T_STR) kid[nk++] = g->n_str;
    if (types & T_NUM) kid[nk++] = g->n_num; else if (types & T_INT) kid[nk++] = g->n_int;
    if (types & T_BOOL) kid[nk++] = g->n_bool;
    if (types & T_NULL) kid[nk++] = g->n_null;
    if (!g->bad) for (int i = 0; i < nk; i++) add_kid(g, n, kid[i], NULL);
}
static int schema_node(glg *g, const glj *s, const char *what) {
    g->root = s; g->what = what;
    if (s->type != GLJ_OBJ && s->type != GLJ_BOOL) { fail(g, s, "a schema must be an object or a boolean"); return 0; }
    const int n = node_of(g, s);
    while (g->ntodo && !g->bad) { g->ntodo--; schema_fill(g, g->todo[g->ntodo], g->todo_node[g->ntodo]); }
    return n;
}

// Smallest nesting of every node, in order of height.  A node that never gets one has no finite value.
static void heights(glg *g) {
    const int n = g->nnd; int *first = mem(NULL, (size_t)(n + 1)*sizeof(int)), *left = glt_zero((size_t)n + 1, sizeof(int)), *q = mem(NULL, (size_t)(n + 1)*2*sizeof(int)), edges = 0, *to, *nx;
   
    memset(first, -1, (size_t)(n + 1)*sizeof(int)); to = mem(NULL, (size_t)(g->nkids + n + 1)*sizeof(int)); nx = mem(NULL, (size_t)(g->nkids + n + 1)*sizeof(int));
    int *now = q, *then = q + n + 1, nn = 0, nt = 0;
    for (int i = 0; i < n; i++) {
        const node *d = &g->nd[i]; const int k = d->kind; const bool keyed = k == K_OBJ || k == K_PARAMS;
        g->nd[i].h = NEVER;
        if (k != K_ALT && k != K_SEQ && k != K_ARR && !keyed) { g->nd[i].h = 0; now[nn++] = i; continue; }
        if (k == K_ARR && d->min < 0) continue;
        for (int j = 0; j < d->nkid; j++) {
            if ((keyed && g->req[d->req + j] != j) || (k == K_ARR && !d->tuple && !d->min)) continue;
            const int c = g->kids[d->kid + j]; to[edges] = i; nx[edges] = first[c]; first[c] = edges++; left[i]++;
        }
        if (!left[i] && k != K_ALT) { if (k == K_OBJ || k == K_ARR) then[nt++] = i; else { g->nd[i].h = 0; now[nn++] = i; } }
    }
    for (int h = 0; h <= MAX_DEPTH && (nn || nt); h++) {
        for (int i = 0; i < nn; i++) for (int e = first[now[i]]; e >= 0; e = nx[e]) {
            const int p = to[e], k = g->nd[p].kind;
            if (g->nd[p].h != NEVER || (k != K_ALT && --left[p])) continue;
            if (k == K_OBJ || k == K_ARR) then[nt++] = p; else { g->nd[p].h = (uint8_t)h; now[nn++] = p; }
        }
        int *t = now; now = then; then = t; nn = nt; nt = 0;
        for (int i = 0; i < nn; i++) g->nd[now[i]].h = (uint8_t)(h + 1);
    }
    for (int i = 0; i < n; i++) if (g->nd[i].h > MAX_DEPTH) g->nd[i].h = NEVER;
    glt_drop(first); glt_drop(left); glt_drop(q); glt_drop(to); glt_drop(nx);
}
// Lists, in every node of the trees of keys, the keys that go through it and have a value.
static void index_keys(glg *g) {
    size_t total = 0; int *ends = NULL, n = 0, c = 0;
    for (int pass = 0; pass < 2; pass++) {
        int e = 0;
        for (int i = 0; i < g->nnd; i++) {
            const node *d = &g->nd[i]; if ((d->kind != K_OBJ && d->kind != K_PARAMS) || d->trie < 0) continue;
            const int keys = d->nkid + (d->kind == K_PARAMS);
            if (!pass) {                                           // walk the tree once to find where the keys end
                const int base = n; while (n + keys > c) { c = c*2 + 64; ends = mem(ends, (size_t)c*sizeof(int)); }
                n += keys;
                for (int t = d->trie; t >= 0; ) {
                    if (g->t[t].term >= 0) ends[base + g->t[t].term] = t;
                    if (g->t[t].child >= 0) { t = g->t[t].child; continue; }
                    while (t != d->trie && g->t[t].next < 0) t = g->t[t].up;
                    if (t == d->trie) break;
                    t = g->t[t].next;
                }
            }
            for (int j = 0; j < keys; j++, e++) {
                if (j < d->nkid && g->nd[g->kids[d->kid + j]].h == NEVER) continue;
                for (int t = ends[e]; t >= 0; t = g->t[t].up) { if (!pass) { g->t[t].nids++; total++; } else g->ids[g->t[t].ids + g->t[t].nids++] = j; }
            }
        }
        if (!pass) { g->ids = mem(NULL, total*sizeof(int)); int at = 0; for (int t = 0; t < g->nt; t++) { g->t[t].ids = at; at += g->t[t].nids; g->t[t].nids = 0; } }
    }
    glt_drop(ends);
}

// ---- running the grammar ---------------------------------------------------------------------------
enum { O_NODE, O_BYTE, O_WS, O_STR, O_NUM, O_LITS, O_KEY, O_PKEY, O_LIT, O_TEXT, O_FREE, O_NAME };

static uint32_t mixh(uint32_t h, uint32_t x) { h = (h ^ x)*0x9E3779B1u; return h ^ h >> 15; }
static uint32_t frame_hash(const frame *f) { return mixh(mixh(mixh(mixh(mixh(17, (uint32_t)f->parent), (uint32_t)f->node), (uint32_t)f->a), (uint32_t)f->b), (uint32_t)(f->op << 8 | f->depth)); }
static void frame_rehash(glg *g, int size) {
    g->fmask = size - 1; g->fh = mem(g->fh, (size_t)size*sizeof(int)); memset(g->fh, 0, (size_t)size*sizeof(int));
    for (int i = 1; i < g->nf; i++) { uint32_t h = frame_hash(&g->f[i]) & (uint32_t)g->fmask; while (g->fh[h]) h = (h + 1) & (uint32_t)g->fmask; g->fh[h] = i; }
}
static int F(glg *g, int op, int nd, int a, int b, int depth, int parent) {       // the frame with this content; 0 is the empty stack
    const frame f = {parent, nd, a, b, (uint8_t)op, (uint8_t)depth, 0};
    uint32_t h = frame_hash(&f) & (uint32_t)g->fmask;
    for (; g->fh[h]; h = (h + 1) & (uint32_t)g->fmask) { const frame *x = &g->f[g->fh[h]]; if (x->parent == parent && x->node == nd && x->a == a && x->b == b && x->op == op && x->depth == depth) return g->fh[h]; }
    if (g->nf >= MAX_FRAMES) { g->over = "the constraint takes too much memory to follow"; return 0; }
    GROW(g->f, g->nf, g->cf); g->f[g->nf] = f; g->fh[h] = g->nf++;
    if (g->nf*2 > g->fmask) frame_rehash(g, (g->fmask + 1)*2);
    return g->nf - 1;
}
static void push(glg *g, int f) { GROW(g->wl, g->nwl, g->cwl); g->wl[g->nwl++] = f; }

static bool fits(const glg *g, int n, int depth) { return g->nd[n].h != NEVER && g->nd[n].h + depth <= MAX_DEPTH; }
static bool extra_ok(const glg *g, const node *d, int lo, int depth) { return d->ap >= 0 && g->req[d->req + lo] == d->nkid && fits(g, d->ap, depth + 1); }
static bool key_ok(const glg *g, const node *d, int j, int lo, int depth) {       // may key number j come when the keys from lo are left?
    if (j < lo || j > g->req[d->req + lo]) return false;
    return j == d->nkid || fits(g, g->kids[d->kid + j], depth + (d->kind == K_OBJ));
}
static bool key_below(const glg *g, const node *d, int t, int lo, int depth) {
    const int *id = g->ids + g->t[t].ids; int a = 0, b = g->t[t].nids; const int n = b, hi = g->req[d->req + lo];
    while (a < b) { const int m = (a + b)/2; if (id[m] < lo) a = m + 1; else b = m; }
    for (; a < n && id[a] <= hi; a++) if (key_ok(g, d, id[a], lo, depth)) return true;
    return false;
}
static int after_key(glg *g, int n, int value, int next, const frame *f) {        // ':' value, then the rest of the object
    const int rest = F(g, O_NODE, n, next, 3, f->depth, f->parent);
    return F(g, O_BYTE, 0, ':', 0, 0, F(g, O_WS, 0, 0, 0, 0, F(g, O_NODE, value, 0, 0, f->depth + 1, rest)));
}
static void open_node(glg *g, const frame *f) {                      // a node on top of a stack -> what may be read first
    const node d = g->nd[f->node]; const int n = f->node, dp = f->depth, up = f->parent;
    #define REST(a, b) F(g, O_NODE, n, a, b, dp, up)
    #define BYTE(c, then) F(g, O_BYTE, 0, c, 0, 0, then)
    #define WS(then) F(g, O_WS, 0, 0, 0, 0, then)
    switch (d.kind) {
    case K_ALT: for (int i = d.nkid - 1; i >= 0; i--) { const int c = g->kids[d.kid + i]; if (fits(g, c, dp)) push(g, F(g, O_NODE, c, 0, 0, dp, up)); } break;
    case K_SEQ:
        if (f->a >= d.nkid) push(g, up);
        else push(g, F(g, O_NODE, g->kids[d.kid + f->a], 0, 0, dp, f->a + 1 < d.nkid ? REST(f->a + 1, 0) : up));
        break;
    case K_LIT:  push(g, d.nkid ? F(g, O_LIT, n, 0, 0, 0, up) : up); break;
    case K_STR:  push(g, BYTE('"', F(g, O_STR, 0, 0, 0, 0, up))); break;
    case K_NUM:  push(g, F(g, O_NUM, 0, 0, 0, 0, up)); break;
    case K_INT:  push(g, F(g, O_NUM, 0, 0, 1, 0, up)); break;
    case K_LITS: push(g, F(g, O_LITS, 0, d.trie, 0, 0, up)); break;
    case K_TEXT: push(g, F(g, O_TEXT, 0, 0, 0, 0, up)); break;
    case K_FREE: push(g, F(g, O_FREE, 0, 0, 0, 0, up)); break;
    case K_NAME: push(g, F(g, O_NAME, 0, 0, 0, 0, up)); break;
    case K_PARAMS: push(g, F(g, O_PKEY, n, d.trie, f->a, dp, up)); break;
    case K_OBJ: {                                                  // a: first key left; b: 0 {  2 key or }  3 after a value  5 }  6 key
        const bool key = extra_ok(g, &d, f->a, dp) || key_below(g, &d, d.trie, f->a, dp), end = g->req[d.req + f->a] == d.nkid;
        if (f->b == 0) push(g, BYTE('{', WS(REST(0, 2))));
        if ((f->b == 2 || f->b == 6) && key) push(g, F(g, O_KEY, n, d.trie, f->a, dp, up));
        if (f->b == 2 && end) push(g, BYTE('}', up));
        if (f->b == 3 && key) push(g, BYTE(',', WS(REST(f->a, 6))));
        if (f->b == 3 && end) push(g, WS(BYTE('}', up)));
        break;
    }
    case K_ARR: {                                                  // a: values read, up to what matters
        const int item = d.nkid ? g->kids[d.kid + (d.tuple && f->a < d.nkid ? f->a : 0)] : 0;
        const bool more = d.nkid && (d.max < 0 || f->a < d.max) && fits(g, item, dp + 1), end = f->a >= d.min;
        if (f->b == 0) push(g, BYTE('[', WS(REST(0, 2))));
        if ((f->b == 2 || f->b == 6) && more) push(g, F(g, O_NODE, item, 0, 0, dp + 1, REST(d.max < 0 && f->a >= d.min ? f->a : f->a + 1, 3)));
        if (f->b == 2 && end) push(g, BYTE(']', up));
        if (f->b == 3 && more) push(g, BYTE(',', WS(REST(f->a, 6))));
        if (f->b == 3 && end) push(g, WS(BYTE(']', up)));
        break;
    }
    }
}
static int by_int(const void *a, const void *b) { return *(const int *)a < *(const int *)b ? -1 : *(const int *)a > *(const int *)b; }
// The stacks of the work list -> a state, -1 if nothing is left.  With g->over the -1 means nothing: a limit was met.
static int close_set(glg *g) {
    g->stamp++; g->nset = 0; g->accept = false;
    while (g->nwl && !g->over) {
        const int i = g->wl[--g->nwl];
        if (!i) { g->accept = true; continue; }
        if (g->f[i].mark == g->stamp) continue;
        g->f[i].mark = g->stamp; const frame f = g->f[i]; bool stay = true, leave = false;
        switch (f.op) {
        case O_NODE: open_node(g, &f); continue;
        case O_WS:   leave = true; stay = f.a <= MAX_INDENT; break;
        case O_FREE: leave = true; break;
        case O_NUM:  leave = num_done(f.a); break;
        case O_LITS: leave = g->t[f.a].term >= 0; stay = g->t[f.a].child >= 0; break;
        case O_NAME: leave = f.a > 0 && f.b == 0; break;
        }
        if (leave) push(g, f.parent);
        if (stay && g->nset == MAX_SET) g->over = "the schema is too ambiguous: more than 512 ways to read the text at once";
        else if (stay) { GROW(g->set, g->nset, g->cset); g->set[g->nset++] = i; }
    }
    if (g->over) { g->nwl = 0; return -1; }
    if (!g->nset && !g->accept) return -1;
    qsort(g->set, (size_t)g->nset, sizeof(int), by_int);
    uint32_t h = g->accept; for (int i = 0; i < g->nset; i++) h = mixh(h, (uint32_t)g->set[i]);
    uint32_t k = h & (uint32_t)g->smask;
    for (; g->sh[k]; k = (k + 1) & (uint32_t)g->smask) {
        const state *s = &g->s[g->sh[k] - 1]; if (s->n == g->nset && s->accept == g->accept && !memcmp(g->pool + s->at, g->set, (size_t)s->n*sizeof(int))) return g->sh[k] - 1;
    }
    if (g->ns >= MAX_STATES || g->npool > INT_MAX/8) { g->over = "the constraint takes too much memory to follow"; return -1; }
    while (g->npool + g->nset > g->cpool) { g->cpool = g->cpool*2 + 1024; g->pool = mem(g->pool, (size_t)g->cpool*sizeof(int)); }
    GROW(g->s, g->ns, g->cs);
    state *s = &g->s[g->ns++]; *s = (state){.at = g->npool, .n = g->nset, .accept = g->accept};
    memcpy(g->pool + g->npool, g->set, (size_t)g->nset*sizeof(int)); g->npool += g->nset; g->sh[k] = g->ns;
    if (g->ns*2 > g->smask) {
        g->smask = g->smask*2 + 1; g->sh = mem(g->sh, ((size_t)g->smask + 1)*sizeof(int)); memset(g->sh, 0, ((size_t)g->smask + 1)*sizeof(int));
        for (int i = 0; i < g->ns; i++) {
            uint32_t x = g->s[i].accept; for (int j = 0; j < g->s[i].n; j++) x = mixh(x, (uint32_t)g->pool[g->s[i].at + j]);
            for (x &= (uint32_t)g->smask; g->sh[x]; x = (x + 1) & (uint32_t)g->smask) {}
            g->sh[x] = i + 1;
        }
    }
    return g->ns - 1;
}
static void read_sym(glg *g, int i, int c) {                         // the top of stack i reads c
    const frame f = g->f[i]; int r;
    #define SAME(a, b) F(g, f.op, f.node, a, b, f.depth, f.parent)
    if (f.op == O_LIT) {
        const node *d = &g->nd[f.node];
        if (g->syms[d->kid + f.a] == c) push(g, f.a + 1 < d->nkid ? SAME(f.a + 1, 0) : f.parent);
        return;
    }
    if (c > 255) return;
    switch (f.op) {
    case O_BYTE: if (c == f.a) push(g, f.parent); break;
    case O_WS:   if (!f.a && c == ' ') push(g, f.parent); else if (f.a ? c == ' ' || c == '\t' : c == '\n') push(g, SAME(f.a + 1, 0)); break;
    case O_STR:  if ((r = str_step(f.a, c)) != -1) push(g, r == -2 ? f.parent : SAME(r, 0)); break;
    case O_NUM:  if ((r = num_step(f.a, c, f.b, true)) >= 0) push(g, SAME(r, f.b)); break;
    case O_LITS: if ((r = trie_child(g, f.a, c)) >= 0) push(g, SAME(r, 0)); break;
    case O_FREE: push(g, i); break;
    case O_NAME: if (c >= 0x20 && !strchr("\"<>&", c) && f.a < MAX_NAME && (r = utf8_step(f.b, c)) >= 0) push(g, SAME(f.a + 1, r)); break;
    case O_TEXT:                                                    // a: bytes of the closing tag, which has one '<'
        if (c == CLOSE_PARAM[f.a]) { if (!f.b) push(g, f.a + 2 < (int)sizeof CLOSE_PARAM ? SAME(f.a + 1, 0) : f.parent); }
        else if (c && (r = utf8_step(f.b, c)) >= 0) push(g, SAME(c == '<', r));
        break;
    case O_PKEY: case O_KEY: {
        const node d = g->nd[f.node]; const int t = trie_child(g, f.a, c), u = g->t[f.a].u;
        const bool more = f.op == O_KEY && extra_ok(g, &d, f.b, f.depth);
        if (t >= 0 && g->t[t].term >= 0) {
            const int j = g->t[t].term;
            if (!key_ok(g, &d, j, f.b, f.depth)) break;
            if (f.op == O_KEY) push(g, after_key(g, f.node, g->kids[d.kid + j], j + 1, &f));
            else push(g, j == d.nkid ? f.parent : F(g, O_NODE, g->kids[d.kid + j], 0, 0, f.depth, F(g, O_NODE, f.node, j + 1, 0, f.depth, f.parent)));
        } else if (t >= 0) {
            // An extra key may leave the declared ones between two characters, not in the middle of an escape.
            if (key_below(g, &d, t, f.b, f.depth) || (more && g->t[t].u < 8)) push(g, SAME(t, f.b));
        } else if (more && u < 8 && !(c == '\\' && d.nkid)) {        // no escape there: it could spell a declared key
            if ((r = str_step(u, c)) == -1) break;
            const int then = after_key(g, f.node, d.ap, d.nkid, &f);
            push(g, r == -2 ? then : F(g, O_STR, 0, r, 0, 0, then));
        }
        break;
    }
    }
}
static int step(glg *g, int s, int c) {
    if (!g->s[s].to) { g->s[s].to = mem(NULL, NSYM*sizeof(int32_t)); for (int i = 0; i < NSYM; i++) g->s[s].to[i] = -2; }   // most states are never left
    int to = g->s[s].to[c];
    if (to != -2) return to;
    for (int i = 0; i < g->s[s].n; i++) read_sym(g, g->pool[g->s[s].at + i], c);
    to = close_set(g); if (!g->over) g->s[s].to[c] = to;
    return to;
}
static int start_at(glg *g, int n) { push(g, F(g, O_NODE, n, 0, 0, 0, 0)); return close_set(g); }
static int sym_of(int tok) { return tok == GLT_START ? S_START : tok == GLT_MESSAGE ? S_MESSAGE : tok == GLT_EOM ? S_EOM : tok == GLT_EOT ? S_EOT : tok == GLT_EOS ? S_EOS : -1; }

int glg_start(glg *g) { return start_at(g, g->turn); }
int glg_next(glg *g, int s, int tok) {
    if (glt_is_control(g->v, tok)) { const int c = sym_of(tok); return c < 0 ? -1 : step(g, s, c); }
    size_t n; const char *p = glt_piece(g->v, tok, &n);
    if (!n) return -1;
    for (size_t i = 0; i < n && s >= 0; i++) s = step(g, s, (uint8_t)p[i]);
    return s;
}
const int *glg_allowed(glg *g, int s, int *n) {
    if (!g->s[s].list) {
        int at[256], *l = mem(NULL, SMALL*sizeof(int)), k = 0; at[0] = s;
        for (int i = 0; i < V.n; ) {
            const int d = V.depth[i], to = step(g, at[d], V.byte[i]);
            if (g->over) { glt_drop(l); *n = 0; return NULL; }
            if (to < 0) { i = V.skip[i]; continue; }
            if (V.tok[i] >= 0) { if (k == SMALL - 8) { k = -1; break; } l[k++] = V.tok[i]; }
            at[d + 1 < 256 ? d + 1 : 255] = to; i++;
        }
        if (k >= 0) {
            static const int ctl[] = {GLT_START, GLT_MESSAGE, GLT_EOM, GLT_EOT, GLT_EOS};
            for (int i = 0; i < 5; i++) if (step(g, s, sym_of(ctl[i])) >= 0) l[k++] = ctl[i];
            if (g->over) { glt_drop(l); *n = 0; return NULL; }
            qsort(l, (size_t)k, sizeof(int), by_int); g->s[s].l = mem(l, (size_t)k*sizeof(int)); g->s[s].nl = k; g->listed += (size_t)k;
        } else glt_drop(l);
        g->s[s].list = k < 0 ? 2 : 1;
    }
    *n = g->s[s].nl; return g->s[s].list == 1 ? g->s[s].l : NULL;
}
static void drop_states(glg *g) {
    for (int i = 0; i < g->ns; i++) { glt_drop(g->s[i].to); glt_drop(g->s[i].l); }
    g->ns = g->npool = 0; g->listed = 0; if (g->sh) memset(g->sh, 0, ((size_t)g->smask + 1)*sizeof(int));
}
static int move(glg *g, frame *old, int i, int *seen) {               // copies a stack, from its bottom
    int n = 0, *path = NULL, c = 0;
    for (; i && !seen[i]; i = old[i].parent) { GROW(path, n, c); path[n++] = i; }
    int p = i ? seen[i] : 0;
    while (n--) { const frame *f = &old[path[n]]; p = seen[path[n]] = F(g, f->op, f->node, f->a, f->b, f->depth, p); }
    glt_drop(path); return p;
}
const char *glg_gave_up(const glg *g) { return g->over; }
void glg_retry(glg *g) { g->over = NULL; }
int glg_trim(glg *g, int s) {
    if (g->ns < 16384 && g->nf < 1 << 20 && g->listed < 4 << 20) return s;
    frame *old = g->f; int *seen = glt_zero((size_t)g->nf, sizeof(int)), n = g->s[s].n, *top = mem(NULL, (size_t)n*sizeof(int));
    memcpy(top, g->pool + g->s[s].at, (size_t)n*sizeof(int)); const bool acc = g->s[s].accept;
    g->f = NULL; g->nf = g->cf = 0; GROW(g->f, g->nf, g->cf); g->nf = 1; frame_rehash(g, 4096); drop_states(g);
    for (int i = 0; i < n; i++) push(g, move(g, old, top[i], seen));
    if (acc) push(g, 0);
    s = close_set(g); glt_drop(old); glt_drop(seen); glt_drop(top); return s;
}

// ---- the turn -----------------------------------------------------------------------------------------
static int seq(glg *g, int a, int b, int c, int d) { const int k[4] = {a, b, c, d}; return group(g, K_SEQ, 4, k); }
static bool tool_name_ok(const char *s) { for (; *s; s++) if ((uint8_t)*s <= 32 || strchr("\"'<>&", *s)) return false; return true; }

// The value of a parameter of a strict tool.  Strings are written as they are, the rest as JSON: two grammars, JSON first.
static void param_value(glg *g, int n, int *json, int *text) {
    int *q = mem(NULL, sizeof(int)), nq = 1, cq = 1, *kid = NULL, nk = 0, ck = 0, *raw = NULL, nr = 0, cr = 0; bool any = false;
    uint8_t *seen = glt_zero((size_t)g->nnd + 1, 1);
    q[0] = n; seen[n] = 1;
    while (nq) {
        const int i = q[--nq]; const node d = g->nd[i];
        if (d.kind == K_ALT) { for (int j = 0; j < d.nkid; j++) { const int c = g->kids[d.kid + j]; if (!seen[c]) { seen[c] = 1; GROW(q, nq, cq); q[nq++] = c; } } }
        else if (d.kind == K_STR) any = true;
        else if (d.kind == K_LITS && d.src && (d.src->type == GLJ_STR || !d.one)) {      // an enum: this node holds its strings or its other scalars
            const int first = g->t[g->t[d.trie].child].byte;
            if (first != '"') { GROW(kid, nk, ck); kid[nk++] = i; continue; }
            const int l = new_node(g, K_LITS), t = trie_new(g); if (g->bad) break;
            g->nd[l].trie = t;
            for (const glj *v = d.src; v; v = d.one ? NULL : v->next) if (v->type == GLJ_STR) {
                if (memchr(v->s, 0, v->len) || strstr(v->s, CLOSE_PARAM)) { fail(g, NULL, "a string value of a parameter holds a NUL or %s", CLOSE_PARAM); break; }
                trie_add(g, t, v->s, v->len, 0);
            }
            GROW(raw, nr, cr); raw[nr++] = l;
        } else { GROW(kid, nk, ck); kid[nk++] = i; }
    }
    const int end = literal(g, "</atem:parameter>\n"), nl = literal(g, "\n");
    if (nk) { const int k[2] = {group(g, K_ALT, nk, kid), end}; *json = group(g, K_SEQ, 2, k); }
    if (any) { const int k[2] = {new_node(g, K_TEXT), nl}; *text = group(g, K_SEQ, 2, k); }
    else if (nr) { const int k[2] = {group(g, K_ALT, nr, raw), end}; *text = group(g, K_SEQ, 2, k); }
    glt_drop(q); glt_drop(kid); glt_drop(raw); glt_drop(seen);
}
static int params(glg *g, int obj, const char *what) {               // obj -1: no parameters
    const int p = new_node(g, K_PARAMS), t = trie_new(g), n = obj < 0 ? 0 : g->nd[obj].nkid; if (g->bad) return 0;
    int *kid = mem(NULL, (size_t)(n + 1)*sizeof(int)); uint8_t *need = glt_zero((size_t)n + 1, 1);
    g->nd[p].trie = t; g->what = what;
    for (int i = 0; i < n && !g->bad; i++) {
        const int k = g->nd[obj].kid + i, v = g->kids[k]; const char *name = g->names[k];
        if (strpbrk(name, "\r\n") || strstr(name, "<|") || strstr(name, "<image>") || strstr(name, "<video>")) { fail(g, NULL, "the parameter name \"%.60s\" cannot be written in a call", name); break; }
        glt_buf b = {0}; glt_puts(&b, OPEN_PARAM); glt_attr(&b, name); glt_puts(&b, "\">");
        if (trie_add(g, t, b.p, b.n, i) < 0) fail(g, NULL, "the parameter name \"%.60s\" appears twice", name);
        glt_free(&b); need[i] = g->req[g->nd[obj].req + i] == i;
        int two[2] = {-1, -1}; param_value(g, v, &two[0], &two[1]);
        kid[i] = group(g, K_ALT, 2, two);
    }
    for (int i = 0; i < n && !g->bad; i++) add_kid(g, p, kid[i], g->names[g->nd[obj].kid + i]);
    trie_add(g, t, CLOSE_CALL, sizeof CLOSE_CALL - 1, n);
    if (!g->bad) set_required(g, p, need);
    glt_drop(kid); glt_drop(need); return p;
}
static int only_object(glg *g, int n) {                             // the object a schema comes down to, -1 none
    for (int i = 0; i < MAX_NODES && g->nd[n].kind == K_ALT && g->nd[n].nkid == 1; i++) n = g->kids[g->nd[n].kid];
    return g->nd[n].kind == K_OBJ ? n : -1;
}
static int add_tool(glg *g, const glg_opts *o, const glj *t, int after) {
    const glj *f = glj_get(t, "function"); if (!f) f = t;
    const char *name = glj_str(glj_get(f, "name")); const glj *st = glj_get(f, "strict"), *ps = glj_get(f, "parameters"); char what[96];
    if (!name) { fail(g, NULL, "a tool has no name"); return -1; }
    if (o->named && strcmp(o->named, name)) return -1;
    snprintf(what, sizeof what, "tool %.60s", name); g->what = what; g->root = NULL;
    if (!tool_name_ok(name) || !*name || !strcmp(name, "self") || !strcmp(name, "user") || !strcmp(name, "commentary")) { fail(g, NULL, "this name cannot be guaranteed"); return -1; }
    for (int i = 0; i < g->ntools; i++) if (!strcmp(g->tools[i].name, name)) { fail(g, NULL, "two tools have this name"); return -1; }
    int body;
    if (st && st->type == GLJ_BOOL && st->num) {
        int obj = -1;
        if (ps && ps->type != GLJ_NULL && !(ps->type == GLJ_OBJ && !ps->child)) {
            const int n = schema_node(g, ps, what); if (g->bad) return -1;
            if ((obj = only_object(g, n)) < 0) { fail(g, NULL, "the parameters of a strict tool must be one object"); return -1; }
            if (g->nd[obj].open) { fail(g, NULL, "additionalProperties must be false for the parameters of a strict tool"); return -1; }
        }
        body = params(g, obj, what);
    } else {                                                        // whole calls, with any arguments
        body = new_node(g, K_ALT);
        const int k[6] = {literal(g, OPEN_PARAM), new_node(g, K_NAME), literal(g, "\">"), new_node(g, K_TEXT), literal(g, "\n"), body};
        const int two[2] = {group(g, K_SEQ, 6, k), literal(g, CLOSE_CALL)};
        if (!g->bad) for (int i = 0; i < 2; i++) add_kid(g, body, two[i], NULL);
    }
    if (g->bad) return -1;
    GROW(g->tools, g->ntools, g->ctools); g->tools[g->ntools++] = (tool){name, g->nd[body].kind == K_PARAMS ? body : -1};
    glt_buf b = {0}; glt_printf(&b, " to=%s\1%s%s\">\n", name, OPEN_CALL, name);
    const int r = seq(g, literal(g, b.p), body, after, -1); glt_free(&b);
    return r;
}
static void automaton(glg *g) {                                     // an empty one
    g->f = NULL; g->fh = g->wl = g->set = g->pool = g->sh = NULL; g->s = NULL; g->over = NULL; g->listed = 0;
    g->nf = g->cf = g->nwl = g->cwl = g->nset = g->cset = g->npool = g->cpool = g->ns = g->cs = 0; g->stamp = 0;
    GROW(g->f, g->nf, g->cf); g->nf = 1; g->f[0] = (frame){0}; frame_rehash(g, 4096);
    g->smask = 1023; g->sh = glt_zero(1024, sizeof(int));
}
static void drop_automaton(glg *g) {
    drop_states(g);
    void *all[] = {g->f, g->fh, g->wl, g->set, g->pool, g->s, g->sh};
    for (size_t i = 0; i < sizeof all/sizeof *all; i++) glt_drop(all[i]);
}
bool glg_prepare(const glt_vocab *v) { return vtree_load(v) > 0; }
glg *glg_new(const glt_vocab *v, const glg_opts *o, char *err, size_t nerr) {
    glg *g = glt_zero(1, sizeof *g);
    g->v = v; g->err = err; g->nerr = nerr; g->what = "response_format";
    const int tree = vtree_load(v);
    if (tree < 0) glt_leave(503, "out of memory");
    if (tree <= 0) { snprintf(err, nerr, tree ? "out of memory" : "the vocabulary has no token for some bytes"); glt_drop(g); return NULL; }
    g->mmask = 255; g->mm = glt_zero(256, sizeof *g->mm);
    static const glj yes = {.type = GLJ_BOOL, .num = 1}, no = {.type = GLJ_BOOL}, nul = {.type = GLJ_NULL};
    g->n_never = new_node(g, K_ALT); g->n_any = new_node(g, K_ALT); g->n_str = new_node(g, K_STR); g->n_num = new_node(g, K_NUM); g->n_int = new_node(g, K_INT);
    const int b2[2] = {const_node(g, &yes), const_node(g, &no)}; g->n_bool = group(g, K_ALT, 2, b2); g->n_null = const_node(g, &nul);
    const int obj = object_node(g), arr = group(g, K_ARR, 1, &g->n_any); open_quote(g, obj); set_required(g, obj, NULL); g->nd[obj].ap = g->n_any;
    const int all[6] = {obj, arr, g->n_str, g->n_num, g->n_bool, g->n_null}; for (int i = 0; i < 6; i++) add_kid(g, g->n_any, all[i], NULL);

    const int e2[2] = {literal(g, "\4"), literal(g, "\5")}, end = group(g, K_ALT, 2, e2), again = literal(g, "\2\3assistant");
    const bool answer = o->json || o->schema; int root = obj;
    if (o->schema) root = schema_node(g, o->schema, "response_format");
    g->turn = new_node(g, K_ALT);
    // A model kept from what it wants to do may think again and again, for ever: when it must answer or call, one message
    // of reasoning at most comes before each call and before the answer.
    const bool must = answer || o->required; int act = must ? new_node(g, K_ALT) : g->turn, *k = NULL, n = 0, c = 0;
    const int freely = new_node(g, K_FREE), self = seq(g, literal(g, " to=self\1"), freely, again, act);
    const int two[2] = {end, seq(g, again, g->turn, -1, -1)}, after = o->parallel ? group(g, K_ALT, 2, two) : end;
    for (const glj *t = o->tools ? o->tools->child : NULL; t && !g->bad; t = t->next) { const int x = add_tool(g, o, t, after); if (x >= 0) { GROW(k, n, c); k[n++] = x; } }
    if (!g->bad && o->required && !n) { g->root = NULL; g->what = "tool_choice"; fail(g, NULL, o->named ? "no tool has the name %.60s" : "there is no tool to call", o->named); }
    if (!g->bad && n > MAX_ALT) { g->root = NULL; g->what = "tools"; fail(g, NULL, "more than %d tools", MAX_ALT); }
    if (!g->bad) {
        if (!o->required) {
            GROW(k, n, c);
            if (answer) k[n++] = seq(g, literal(g, " to=user\1"), root, end, -1);
            else {
                const int fin[2] = {end, seq(g, again, g->turn, -1, -1)}; k[n++] = seq(g, literal(g, " to=user\1"), freely, group(g, K_ALT, 2, fin), -1);
                GROW(k, n, c); k[n++] = seq(g, literal(g, " to=commentary\1"), freely, again, g->turn);
            }
        }
        for (int i = 0; i < n; i++) add_kid(g, g->turn, k[i], NULL);
        add_kid(g, g->turn, self, NULL);
        if (must) for (int i = 0; i < n; i++) add_kid(g, act, k[i], NULL);
    }
    glt_drop(k);
    if (!g->bad) {
        heights(g);
        if (answer && g->nd[root].h == NEVER) { g->root = NULL; g->what = "response_format"; fail(g, NULL, "no value of at most %d levels satisfies the schema", MAX_DEPTH); }
        for (int i = 0; i < g->ntools && !g->bad; i++) if (g->tools[i].node >= 0 && g->nd[g->tools[i].node].h == NEVER) { g->root = NULL; g->what = g->tools[i].name; fail(g, NULL, "no arguments of at most %d levels satisfy the schema", MAX_DEPTH); }
    }
    if (g->bad) { glg_free(g); return NULL; }
    index_keys(g); g->root = NULL; g->what = "";
    automaton(g);
    if (glg_start(g), g->over) { snprintf(err, nerr, "response_format or tools: %s", g->over); glg_free(g); return NULL; }
    return g;
}
void glg_free(glg *g) {
    if (!g) return;
    drop_automaton(g);
    void *all[] = {g->nd, g->kids, g->names, g->req, g->syms, g->t, g->ids, g->mm, g->todo, g->todo_node, g->tools, g};
    for (size_t i = 0; i < sizeof all/sizeof *all; i++) glt_drop(all[i]);
}

// ---- reading a call back ----------------------------------------------------------------------------
static size_t run(glg *g, int n, const char *s, size_t len) {          // bytes until the grammar n is complete, 0 never
    int st = start_at(g, n);
    for (size_t i = 0; i < len && st >= 0; i++) { st = step(g, glg_trim(g, st), (uint8_t)s[i]); if (st >= 0 && g->s[st].accept) return i + 1; }
    return 0;
}
static bool read_params(glg *g, const node *d, int from, const char *s, size_t n, glt_buf *args) {
    int t = d->trie; size_t i = 0;
    while (i < n && g->t[t].term < 0) if ((t = trie_child(g, t, (uint8_t)s[i++])) < 0) return false;
    const int j = g->t[t].term;
    if (j < 0 || !key_ok(g, d, j, from, 0)) return false;
    if (j == d->nkid) return i == n;
    const node two = g->nd[g->kids[d->kid + j]]; const size_t mark = args->n;
    for (int k = 0; k < two.nkid; k++) {                             // JSON first; the other reading if the rest of the call disagrees
        const int alt = g->kids[two.kid + k]; const size_t m = run(g, alt, s + i, n - i);
        if (!m) continue;
        const char *v = s + i; const size_t vn = m - sizeof CLOSE_PARAM; const int first = g->kids[g->nd[alt].kid];
        const bool text = g->nd[first].kind == K_TEXT || (g->nd[first].kind == K_ALT && g->nd[g->kids[g->nd[first].kid]].kind == K_LITS && !g->nd[g->kids[g->nd[first].kid]].src);
        if (args->n > 1) glt_puts(args, ", ");
        const char *name = g->names[d->kid + j]; glj_quote(args, name, strlen(name)); glt_puts(args, ": ");
        if (text) glj_quote(args, v, vn); else glt_add(args, v, vn);
        if (read_params(g, d, j + 1, s + i + m, n - i - m, args)) return true;
        args->n = mark;
    }
    return false;
}
int glg_arguments(glg *g, const char *name, const char *s, size_t n, glt_buf *args) {
    for (int i = 0; i < g->ntools; i++) if (!strcmp(g->tools[i].name, name)) {
        if (g->tools[i].node < 0) return 0;
        glt_buf h = {0}; glt_printf(&h, "%s%s\">\n", OPEN_CALL, name); const size_t k = h.n; const bool same = n > k && !memcmp(s, h.p, k); glt_free(&h);
        if (!same) return -1;
        const node d = g->nd[g->tools[i].node]; glt_add(args, "{", 1);
        glg r = *g; automaton(&r);                                 // the grammar is shared, the states of the reply stay as they are
        const bool ok = read_params(&r, &d, 0, s + k, n - k, args);
        drop_automaton(&r); if (r.over) g->over = r.over;
        if (!ok) return -1;
        glt_add(args, "}", 1); return 1;
    }
    return 0;
}
