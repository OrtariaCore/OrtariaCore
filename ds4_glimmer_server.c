#include "ds4_glimmer_server.h"
#include "ds4_glimmer_guide.h"
#include "ds4_glimmer_store.h"
#include "ds4_glimmer_text.h"
#include "ds4_image.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

#define MAX_HEAD   65536
#define MAX_BODY(s) ((s)->o.vision ? 64u << 20 : 32u << 20)
#define MAX_CONN   64
#define SMALL_BODY 65536           // always taken
#define BODIES     (256u << 20)    // bytes of the larger bodies held at once
#define PREPARE    2               // requests parsed, checked and cut in tokens at once
#define READ_CHUNK 8192            // prompt tokens between two looks at the client

#define SAVE_EVERY 131072          // prompt tokens between two saves while a long prompt is read
#define IDLE_MS    20000           // without a request, before the end of a reply is saved
typedef glk_image picture;

typedef struct {
    glm_server_opts o;
    glf_file *file; glt_vocab *vocab; glm_engine *eng;
    pthread_mutex_t lock;                                          // engine and hist
    int *hist, nhist, low;                                         // tokens in the cache, lowest position the rings of the local layers hold
    int asked; double last;                                        // tokens of the last prompt, end of the last request
    struct glm_seen *seen; struct glm_copy *copy;                  // find passages of hist again, or null
    glk *kept;                                                     // conversations on disk, or null
    picture pics[GLT_MAX_IMAGES]; int npics;                       // images among them, px unused
    pthread_mutex_t decode;                                        // one image is decoded at a time: up to 200 MB
    pthread_mutex_t gate; pthread_cond_t turn; int preparing; size_t bodies;       // what PREPARE and BODIES bound
    atomic_int conns, dead;
} server;
// A connection, and all that has to be given back however it ends.
typedef struct {
    server *s; int fd; double t0;
    glt_pool pool; bool locked, slot, streaming, unread, excess;   // the engine is ours, a turn to prepare; unread: part of the body is not read
    char *body; size_t len, held;                                  // held: of the bodies
    picture pics[GLT_MAX_IMAGES]; int np;
    char head[MAX_HEAD + 1];
} request;

static double ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec*1e3 + (double)t.tv_nsec*1e-6; }
// What was freed goes back to the system.  Left alone, glibc keeps in the arena of each thread the blocks up to the largest
// one ever freed, tens of MB for each request that waits, which no limit counts.
static void steady_memory(void) {
#ifdef __GLIBC__
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
#endif
}
static void give_back(size_t freed) {                              // the small blocks
#ifdef __GLIBC__
    if (freed > 16u << 20) malloc_trim(0);
#else
    (void)freed;
#endif
}
static bool stopping(const server *s) { return __atomic_load_n(s->o.stop, __ATOMIC_RELAXED); }
static void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void say(const char *fmt, ...) {
    char t[32], b[1024]; const time_t now = time(NULL); struct tm tm; localtime_r(&now, &tm); strftime(t, sizeof t, "%H:%M:%S", &tm);
    va_list a; va_start(a, fmt); vsnprintf(b, sizeof b, fmt, a); va_end(a);
    fprintf(stderr, "%s glimmer: %s\n", t, b);
}

bool glm_is_glimmer(const char *path) {
    uint8_t b[4096]; const int fd = path ? open(path, O_RDONLY | O_CLOEXEC) : -1;
    if (fd < 0) return false;
    const ssize_t n = read(fd, b, sizeof b); close(fd);
    static const char key[] = "general.architecture", name[] = "muse-glimmer";
    if (n < 64 || memcmp(b, "GGUF", 4)) return false;
    const uint8_t *k = memmem(b, (size_t)n, key, sizeof key - 1);
    const size_t need = sizeof key - 1 + 4 + 8 + sizeof name - 1; uint32_t type; uint64_t len;
    if (!k || (size_t)(b + n - k) < need) return false;
    memcpy(&type, k + sizeof key - 1, 4); memcpy(&len, k + sizeof key + 3, 8);
    return type == 8 && len == sizeof name - 1 && !memcmp(k + sizeof key + 11, name, sizeof name - 1);
}

// ---- HTTP -------------------------------------------------------------------------------------
static bool send_more(int fd, const char *p, size_t n, int flags) {
    while (n) {
        const ssize_t k = send(fd, p, n, MSG_NOSIGNAL | flags);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        p += k; n -= (size_t)k;
    }
    return true;
}
static bool send_all(int fd, const char *p, size_t n) { return send_more(fd, p, n, 0); }
static bool client_gone(int fd) {
    char c; const ssize_t k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}
static const char *cors(const server *s) {
    return s->o.cors ? "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n" : "";
}
static bool reply(const server *s, int fd, int code, const char *body, size_t n) {
    const char *why = code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : code == 405 ? "Method Not Allowed" :
                      code == 411 ? "Length Required" : code == 413 ? "Payload Too Large" : code == 503 ? "Service Unavailable" : "Internal Server Error";
    char h[512]; const int k = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n", code, why, n, cors(s));
    return send_more(fd, h, (size_t)k, n ? MSG_MORE : 0) && send_all(fd, body, n);
}
// On the stack: it also says that there is no memory left.
static int error_json(char *b, size_t size, int code, const char *type, const char *msg) {
    char m[600]; size_t k = 0;
    for (; *msg && k < sizeof m - 7; msg++) {
        const uint8_t c = (uint8_t)*msg;
        if (c < 0x20) k += (size_t)snprintf(m + k, 7, "\\u%04x", c); else { if (c == '"' || c == '\\') m[k++] = '\\'; m[k++] = (char)c; }
    }
    while (*msg && k && ((uint8_t)m[k - 1] & 0xC0) == 0x80) k--;    // no character cut in two
    if (*msg && k && (uint8_t)m[k - 1] >= 0xC0) k--;
    m[k] = 0; return snprintf(b, size, "{\"error\":{\"message\":\"%s\",\"type\":\"%s\",\"code\":%d}}", m, type, code);
}
static void fail(const server *s, int fd, int code, const char *type, const char *msg) {
    char b[800]; const int n = error_json(b, sizeof b, code, type, msg); reply(s, fd, code, b, (size_t)n);
}
static void bad(const server *s, int fd, const char *msg) { fail(s, fd, 400, "invalid_request_error", msg); }

// ---- request ----------------------------------------------------------------------------------
typedef struct {
    glm_sampling smp; int max_tokens; bool stream, usage, parallel, ephemeral;      // ephemeral: nothing goes to the disk
    char *stop[8]; int nstop; size_t longest;                      // strings owned by the JSON tree
    const glj *tools;
    bool guided; glg_opts want;                                    // what the output must follow
} chat_req;

static bool number(const glj *o, const char *key, double lo, double hi, double *v, char *err, size_t nerr) {   // absent or null: *v unchanged
    const glj *x = glj_get(o, key);
    if (!x || x->type == GLJ_NULL) return true;
    if (x->type != GLJ_NUM || x->num < lo || x->num > hi) { snprintf(err, nerr, "%s must be a number between %g and %g", key, lo, hi); return false; }
    *v = x->num; return true;
}
static bool neutral(const glj *o, const char *key, double v, char *err, size_t nerr) {
    const glj *x = glj_get(o, key);
    if (!x || x->type == GLJ_NULL || ((x->type == GLJ_NUM || x->type == GLJ_BOOL) && x->num == v) || ((x->type == GLJ_OBJ || x->type == GLJ_ARR) && !x->child)) return true;
    snprintf(err, nerr, "%s is not supported by this server", key); return false;
}
static bool enforced(const glj *o, bool *yes, char *err, size_t nerr) {          // strict of a tool or of a schema
    const glj *x = glj_get(o, "strict");
    if (x && x->type != GLJ_NULL && x->type != GLJ_BOOL) { snprintf(err, nerr, "strict must be a boolean"); return false; }
    *yes |= x && x->num; return true;
}
static bool read_request(const server *s, const glj *j, chat_req *r, char *err, size_t nerr) {
    double temp = 1, top_p = 0.95, top_k = 64, max = s->o.max_tokens > 0 ? s->o.max_tokens : s->o.ctx, max2 = -1;
    memset(r, 0, sizeof *r);
    if (!number(j, "temperature", 0, 100, &temp, err, nerr) || !number(j, "top_p", 0, 1, &top_p, err, nerr) || !number(j, "top_k", 1, 64, &top_k, err, nerr) ||
        !number(j, "max_tokens", 1, 1e9, &max, err, nerr) || !number(j, "max_completion_tokens", 1, 1e9, &max2, err, nerr)) return false;
    static const struct { const char *k; double v; } off[] = {{"n", 1}, {"min_p", 0}, {"typical_p", 1}, {"presence_penalty", 0}, {"frequency_penalty", 0}, {"repeat_penalty", 1},
        {"repetition_penalty", 1}, {"dry_multiplier", 0}, {"xtc_probability", 0}, {"mirostat", 0}, {"dynatemp_range", 0}, {"logit_bias", 0}, {"logprobs", 0}, {"top_logprobs", 0}, {"grammar", 0}, {"functions", 0}};
    for (size_t i = 0; i < sizeof off/sizeof *off; i++) if (!neutral(j, off[i].k, off[i].v, err, nerr)) return false;
    if (top_k != floor(top_k)) { snprintf(err, nerr, "top_k must be an integer"); return false; }
    const glj *seed = glj_get(j, "seed"), *x; uint32_t sd;
    if (seed && seed->type == GLJ_NUM && seed->num == floor(seed->num) && fabs(seed->num) < 9.3e18 && seed->num != -1) {
        const uint64_t v = strpbrk(seed->s, ".eE") ? (uint64_t)(int64_t)seed->num : (uint64_t)strtoll(seed->s, NULL, 10); sd = (uint32_t)(v ^ v >> 32);
    } else if (seed && seed->type != GLJ_NULL && !(seed->type == GLJ_NUM && seed->num == -1)) { snprintf(err, nerr, "seed must be an integer"); return false; }
    else if (getrandom(&sd, sizeof sd, 0) != (ssize_t)sizeof sd) { snprintf(err, nerr, "no random seed available"); return false; }
    r->smp = (glm_sampling){(float)temp, (float)top_p, (int)top_k, sd};
    if (max2 > 0) max = max2;
    r->max_tokens = (int)fmin(max, s->o.ctx);
    x = glj_get(j, "stream"); r->stream = x && x->num;
    x = glj_get(j, "ephemeral"); r->ephemeral = x && x->num;
    if (x && x->type != GLJ_BOOL && x->type != GLJ_NULL) { snprintf(err, nerr, "ephemeral must be a boolean"); return false; }
    x = glj_get(glj_get(j, "stream_options"), "include_usage"); r->usage = x && x->num;
    x = glj_get(j, "parallel_tool_calls"); r->parallel = !(x && x->type == GLJ_BOOL && !x->num);
    x = glj_get(j, "stop");
    if (x && x->type != GLJ_NULL) {
        for (glj *t = x->type == GLJ_ARR ? x->child : (glj *)x; t; t = x->type == GLJ_ARR ? t->next : NULL) {
            if (t->type != GLJ_STR || !t->len || strlen(t->s) != t->len || r->nstop == 8) { snprintf(err, nerr, "stop must be a non-empty string or an array of at most 8 of them"); return false; }
            r->stop[r->nstop++] = t->s; if (t->len > r->longest) r->longest = t->len;
        }
    }
    x = glj_get(j, "tools"); if (x && x->type == GLJ_ARR && x->child) r->tools = x;
    x = glj_get(j, "tool_choice");
    const char *how = x && x->type != GLJ_NULL ? glj_str(x) : "auto"; bool strict = false;
    if (!how) {                                                    // one function, always called, once
        const char *type = glj_str(glj_get(x, "type")); const glj *f = glj_get(x, "function");
        if (type && !strcmp(type, "function")) r->want.named = glj_str(glj_get(f ? f : x, "name"));
        if (!r->want.named) { snprintf(err, nerr, "tool_choice must be auto, none, required or {\"type\":\"function\",\"function\":{\"name\":...}}"); return false; }
        r->parallel = false;
    } else if (strcmp(how, "auto") && strcmp(how, "none") && strcmp(how, "required")) { snprintf(err, nerr, "tool_choice must be auto, none, required or a function"); return false; }
    r->want.required = !how || !strcmp(how, "required"); r->want.parallel = r->parallel;
    if (r->tools && (!how || strcmp(how, "none"))) {
        r->want.tools = r->tools;
        for (const glj *t = r->tools->child; t; t = t->next) if (!enforced(glj_get(t, "function") ? glj_get(t, "function") : t, &strict, err, nerr)) return false;
    }
    if (r->want.required && !r->want.tools) { snprintf(err, nerr, "tool_choice asks for a call but tools is empty"); return false; }
    x = glj_get(j, "response_format");
    if (x && x->type != GLJ_NULL) {
        const char *type = glj_str(glj_get(x, "type")); const glj *js = glj_get(x, "json_schema"); bool full = false;
        if (type && !strcmp(type, "json_object")) {
            if (glj_get(x, "schema") || js) { snprintf(err, nerr, "response_format: json_object takes no schema, use json_schema with strict"); return false; }
            r->want.json = true;
        } else if (type && !strcmp(type, "json_schema")) {
            if (!enforced(js, &full, err, nerr)) return false;
            if (full && !(r->want.schema = glj_get(js, "schema"))) { snprintf(err, nerr, "response_format: json_schema has no schema"); return false; }
        } else if (!type || strcmp(type, "text")) { snprintf(err, nerr, "response_format: type must be text, json_object or json_schema"); return false; }
    }
    if ((r->want.json || r->want.schema) && r->nstop) { snprintf(err, nerr, "stop cannot be used with a guaranteed response_format: it would cut the JSON"); return false; }
    r->guided = strict || r->want.required || r->want.json || r->want.schema;
    return true;
}

// ---- output: messages of the model -> reasoning, content, tool calls ------------------------------
enum { TO_HEADER, TO_SELF, TO_USER, TO_TOOL };
typedef struct {
    server *s; int fd; const chat_req *r; glg *guide; char id[40]; long created;
    int state; bool alive, stopped, said, wrote_header; int ncalls;
    glt_buf head, tool;                                            // recipient header, body of a tool call
    glt_buf hold;                                                  // bytes not sent yet: cut UTF-8 or the start of a stop string
    glt_buf delta_r, delta_c;                                      // streaming: text of the current pass
    glt_buf reasoning, content, calls;                             // whole answer, calls: JSON objects
    int n_reasoning;
} output;

static void chunk_open(const output *o, glt_buf *b) {
    glt_printf(b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{", o->id, o->created, o->s->o.name);
}
static void send_buf(output *o, glt_buf *b) { if (o->alive && b->n && !send_all(o->fd, b->p, b->n)) o->alive = false; glt_free(b); }
static void send_delta(output *o, const char *key, glt_buf *t) {
    if (!t->n) return;
    glt_buf b = {0}; chunk_open(o, &b); glt_printf(&b, "\"%s\":", key); glj_quote(&b, t->p, t->n); glt_puts(&b, "},\"finish_reason\":null}]}\n\n");
    t->n = 0; send_buf(o, &b);
}
static void flush_pass(output *o) { if (o->r->stream) { send_delta(o, "reasoning_content", &o->delta_r); send_delta(o, "content", &o->delta_c); } }

static void put(output *o, const char *s, size_t n) {
    if (!n) return;
    const bool self = o->state == TO_SELF;
    if (!self) o->said = true;
    glt_add(self ? &o->reasoning : &o->content, s, n);
    if (o->r->stream) glt_add(self ? &o->delta_r : &o->delta_c, s, n);
}
static size_t whole_utf8(const char *s, size_t n) {                // length without a character cut at the end
    for (size_t i = 1; i <= 3 && i <= n; i++) {
        const uint8_t c = (uint8_t)s[n - i];
        if (c >= 0xC0) return (size_t)(c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2) > i ? n - i : n;
        if (c < 0x80) break;
    }
    return n;
}
// Text goes out valid: a byte that is no UTF-8 becomes U+FFFD.
static void put_clean(output *o, const char *s, size_t n) {
    size_t from = 0;
    for (size_t i = 0; i < n; ) {
        const uint8_t *u = (const uint8_t *)s + i; size_t k = *u < 0x80 ? 1 : *u >= 0xC2 && *u < 0xE0 ? 2 : *u >= 0xE0 && *u < 0xF0 ? 3 : *u >= 0xF0 && *u < 0xF5 ? 4 : 0;
        bool ok = k && i + k <= n;
        for (size_t q = 1; ok && q < k; q++) ok = (u[q] & 0xC0) == 0x80;
        if (ok && ((k == 3 && ((*u == 0xE0 && u[1] < 0xA0) || (*u == 0xED && u[1] >= 0xA0))) || (k == 4 && ((*u == 0xF0 && u[1] < 0x90) || (*u == 0xF4 && u[1] >= 0x90))))) ok = false;
        if (ok) { i += k; continue; }
        put(o, s + from, i - from); put(o, "\xEF\xBF\xBD", 3); from = ++i;
    }
    put(o, s + from, n - from);
}
static void drain(output *o, bool end) {
    if (!o->hold.n) return;
    size_t n = o->hold.n; const bool stops = o->state == TO_USER && o->r->nstop;
    if (stops) {
        const char *hit = NULL;
        for (int i = 0; i < o->r->nstop; i++) { const char *h = memmem(o->hold.p, o->hold.n, o->r->stop[i], strlen(o->r->stop[i])); if (h && (!hit || h < hit)) hit = h; }
        if (hit) { put_clean(o, o->hold.p, whole_utf8(o->hold.p, (size_t)(hit - o->hold.p))); o->hold.n = 0; o->stopped = true; return; }
        if (!end) for (size_t from = n >= o->r->longest ? n - o->r->longest + 1 : 0; from < n; from++) {       // a stop string may have begun
            bool part = false;
            for (int i = 0; i < o->r->nstop && !part; i++) part = strlen(o->r->stop[i]) > n - from && !memcmp(o->r->stop[i], o->hold.p + from, n - from);
            if (part) { n = from; break; }
        }
    }
    n = whole_utf8(o->hold.p, n);
    put_clean(o, o->hold.p, n);
    if (end) { o->hold.n = 0; return; }                            // the answer ends inside a character: its first bytes are dropped
    memmove(o->hold.p, o->hold.p + n, o->hold.n - n); o->hold.n -= n;
}

static bool may_be_string(const glj *p) {                          // JSON schema of a tool parameter
    const glj *t = glj_get(p, "type"), *a;
    if (!p) return true;
    if (glj_str(t)) return !strcmp(t->s, "string");
    if (t && t->type == GLJ_ARR) { for (a = t->child; a; a = a->next) if (glj_str(a) && !strcmp(a->s, "string")) return true; return false; }
    if ((a = glj_get(p, "const"))) return a->type == GLJ_STR;
    if ((a = glj_get(p, "enum"))) { for (a = a->child; a; a = a->next) if (a->type == GLJ_STR) return true; return false; }
    if ((a = glj_get(p, "anyOf")) || (a = glj_get(p, "oneOf"))) { for (a = a->child; a; a = a->next) if (may_be_string(a)) return true; return false; }
    return true;
}
static char *attr(const char *s, size_t n) {                       // undoes the escapes of an attribute
    static const char *const e[][2] = {{"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&amp;", "&"}};
    glt_buf b = {0}; glt_add(&b, "", 0);
    for (size_t i = 0; i < n; ) {
        size_t k = 0;
        for (; k < 5; k++) if (strlen(e[k][0]) <= n - i && !memcmp(s + i, e[k][0], strlen(e[k][0]))) break;
        if (k < 5) { glt_puts(&b, e[k][1]); i += strlen(e[k][0]); } else glt_add(&b, s + i++, 1);
    }
    return b.p;
}
static bool end_tool(output *o) {                                  // false: not a well-formed call
    static const char inv[] = "<atem:invoke name=\"", par[] = "<atem:parameter name=\"", close[] = "</atem:parameter>";
    glt_add(&o->tool, "", 0);
    const char *p = strstr(o->tool.p, inv), *q = p ? strchr(p + sizeof inv - 1, '"') : NULL;
    if (!q || q[1] != '>') return false;
    char *name = attr(p + sizeof inv - 1, (size_t)(q - p) - sizeof inv + 1);
    const glj *props = NULL;
    if (o->r->tools) for (const glj *t = o->r->tools->child; t; t = t->next) {
        const glj *f = glj_get(t, "function"); if (!f) f = t;
        const char *n = glj_str(glj_get(f, "name")); if (n && !strcmp(n, name)) props = glj_get(glj_get(f, "parameters"), "properties");
    }
    glt_buf args = {0}; bool first = true, ok = true;
    const int exact = o->guide ? glg_arguments(o->guide, name, o->tool.p, o->tool.n, &args) : 0;      // strict tools
    const char *end = exact < 0 ? NULL : strstr(q, "</atem:invoke>");
    if (!exact) glt_puts(&args, "{");
    if (!exact) for (p = q + 2; (p = strstr(p, par)) && (!end || p < end); ) {
        const char *k = p + sizeof par - 1, *ke = strstr(k, "\">"), *v = ke ? ke + 2 : NULL, *ve = v ? strstr(v, close) : NULL;
        if (!ve) { ok = false; break; }
        if (end && end < ve) end = strstr(ve, "</atem:invoke>");   // the value itself held the closing tag
        char *key = attr(k, (size_t)(ke - k)); glj *j = may_be_string(glj_get(props, key)) ? NULL : glj_parse(v, (size_t)(ve - v));
        if (!first) glt_puts(&args, ", ");
        first = false; glj_quote(&args, key, strlen(key)); glt_puts(&args, ": ");
        if (j) glj_dump(&args, j); else glj_quote(&args, v, (size_t)(ve - v));
        glj_free(j); glt_drop(key); p = ve + sizeof close - 1;
    }
    if (!exact) glt_puts(&args, "}");
    if (ok && end) {
        uint64_t r = 0; if (getrandom(&r, sizeof r, 0) < 0) r = (uint64_t)(ms()*1e3);
        glt_buf c = {0};
        glt_printf(&c, "\"id\":\"call_%016llx\",\"type\":\"function\",\"function\":{\"name\":", (unsigned long long)r); glj_quote(&c, name, strlen(name));
        glt_puts(&c, ",\"arguments\":"); glj_quote(&c, args.p, args.n); glt_puts(&c, "}}");
        if (o->r->stream) {
            flush_pass(o); glt_buf b = {0}; chunk_open(o, &b); glt_printf(&b, "\"tool_calls\":[{\"index\":%d,", o->ncalls); glt_add(&b, c.p, c.n); glt_puts(&b, "]},\"finish_reason\":null}]}\n\n"); send_buf(o, &b);
        }
        if (o->ncalls++) glt_puts(&o->calls, ",");
        glt_puts(&o->calls, "{"); glt_add(&o->calls, c.p, c.n); glt_free(&c);
    }
    glt_free(&args); glt_drop(name); return ok && end;
}
static void end_message(output *o) {
    if (o->state == TO_TOOL) {
        if (!end_tool(o)) { o->state = TO_USER; glt_add(&o->hold, o->tool.p, o->tool.n); drain(o, true); }     // shown as it came
        else if (!o->r->parallel) o->stopped = true;
    } else if (o->state != TO_HEADER) drain(o, true);
    o->tool.n = o->head.n = o->hold.n = 0; o->state = TO_HEADER;
}
static bool ends(int t) { return t == GLT_EOS || t == GLT_EOT; }
static int is_end(int t) { return ends(t); }

static void token(output *o, int t) {
    if (o->state == TO_SELF || (o->state == TO_HEADER && !o->said && !o->ncalls)) o->n_reasoning++;
    if (ends(t) || t == GLT_EOM) { end_message(o); return; }
    if (t == GLT_START) { if (o->state != TO_HEADER) end_message(o); o->head.n = 0; return; }
    if (t == GLT_MESSAGE && o->state == TO_HEADER) {
        glt_add(&o->head, "", 0);
        const char *to = strstr(o->head.p, "to="); const size_t n = to ? strcspn(to + 3, " \t\r\n") : 0;
        o->state = !n || (n == 4 && !memcmp(to + 3, "user", 4)) || (n == 10 && !memcmp(to + 3, "commentary", 10)) ? TO_USER : n == 4 && !memcmp(to + 3, "self", 4) ? TO_SELF : TO_TOOL;
        const glt_buf *before = o->state == TO_SELF ? &o->reasoning : &o->content;
        if (o->state != TO_TOOL && before->n) { const bool said = o->said; put(o, "\n\n", 2); o->said = said; }
        return;
    }
    if (glt_is_control(o->s->vocab, t)) return;
    size_t n; const char *p = glt_piece(o->s->vocab, t, &n);
    if (o->state == TO_HEADER) glt_add(&o->head, p, n);
    else if (o->state == TO_TOOL) glt_add(&o->tool, p, n);
    else { glt_add(&o->hold, p, n); drain(o, false); }
}

// ---- images ---------------------------------------------------------------------------------------
static uint8_t *base64(const char *s, size_t n, size_t *out) {      // null: not base64
    static const char abc[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint8_t val[256]; memset(val, 255, sizeof val);
    for (int i = 0; i < 64; i++) val[(uint8_t)abc[i]] = (uint8_t)i;
    if (!n || n % 4) return NULL;
    const size_t pad = s[n - 1] != '=' ? 0 : s[n - 2] != '=' ? 1 : 2, len = n - pad;
    uint8_t *b = glt_alloc(NULL, n/4*3), bad = 0; size_t k = 0; uint32_t w = 0;
    for (size_t i = 0; i < len; i++) {
        const uint8_t v = val[(uint8_t)s[i]];
        bad |= v & 128; w = w << 6 | (v & 63);
        if (i % 4 == 3) { b[k++] = (uint8_t)(w >> 16); b[k++] = (uint8_t)(w >> 8); b[k++] = (uint8_t)w; }
    }
    if (pad == 1) { b[k++] = (uint8_t)(w >> 10); b[k++] = (uint8_t)(w >> 2); }
    if (pad == 2) b[k++] = (uint8_t)(w >> 4);
    if (bad) { glt_drop(b); return NULL; }
    *out = k; return b;
}
// data: URL -> pixels for the encoder.  The original is dropped at once: 16 large ones would not fit in memory.  The pixels
// stay until the engine has read them, so they count as memory of the request: 63 may wait with 16 images each.
static bool read_picture(server *s, picture *p, const char *url, int nth, char *err, size_t nerr) {
    static const char *const head[] = {"data:image/png;base64,", "data:image/jpeg;base64,", "data:image/jpg;base64,"};
    const char *b64 = NULL; char why[160] = "";
    for (int i = 0; i < 3 && !b64; i++) if (!strncasecmp(url, head[i], strlen(head[i]))) b64 = url + strlen(head[i]);
    if (!b64) {
        snprintf(err, nerr, "image %d: only data:image/png;base64 and data:image/jpeg;base64 URLs are taken, this server downloads nothing", nth); return false;
    }
    size_t n = 0; uint8_t *raw = base64(b64, strlen(b64), &n); ds4_image im = {0};
    if (!raw) { snprintf(err, nerr, "image %d: the data is not valid base64", nth); return false; }
    p->px = glt_alloc(NULL, GLM_IMAGE_BYTES(GLM_IMAGE_TOKENS));     // the most it can take: nothing may leave with the lock
    pthread_mutex_lock(&s->decode);
    bool room = true; const bool ok = ds4_image_decode_memory(&im, raw, n, why, sizeof why);
    if (ok) {
        glm_image_grid((int)im.width, (int)im.height, &p->cols, &p->rows); memcpy(p->print, im.fingerprint, 32);
        room = !glm_image_resize(p->px, im.rgb, (int)im.width, (int)im.height, p->cols, p->rows);
        ds4_image_free(&im);
    }
    pthread_mutex_unlock(&s->decode); glt_drop(raw);
    if (!room) glt_leave(503, "out of memory");
    if (!ok) { snprintf(err, nerr, "image %d: %s", nth, why[0] ? why : "cannot be decoded"); return false; }
    p->px = glt_alloc(p->px, GLM_IMAGE_BYTES(p->cols*p->rows)); return true;
}
// Gives every image its tokens.  n: tokens of the prompt, one <|patch|> per image.  Returns the new count, or -1.
static int place_pictures(int **tok, int n, picture *p, int np) {
    int total = n, seen = 0;
    for (int i = 0; i < n; i++) seen += (*tok)[i] == GLT_PATCH;
    if (seen != np) return -1;                                     // written by the text of a message
    if (!np) return n;
    for (int i = 0; i < np; i++) total += p[i].cols*p[i].rows - 1;
    int *t = glt_alloc(NULL, (size_t)total*sizeof(int)), k = 0;
    for (int i = 0, q = 0; i < n; i++) {
        if ((*tok)[i] != GLT_PATCH) { t[k++] = (*tok)[i]; continue; }
        p[q].at = k; for (int j = p[q].cols*p[q].rows; j > 0; j--) t[k++] = GLT_PATCH;
        q++;
    }
    glt_drop(*tok); *tok = t; return total;
}
static void remember(server *s, const int *tok, int n, const picture *p, int np) {     // the first n tokens are in the cache
    memcpy(s->hist, tok, (size_t)n*sizeof(int)); s->nhist = n; s->npics = 0; s->asked = n;
    for (int i = 0; i < np && p[i].at + p[i].cols*p[i].rows <= n; i++) { s->pics[i] = p[i]; s->pics[i].px = NULL; s->npics++; }
}

// Before the engine writes positions [from, to): the rings lose what is GLM_RING behind.
static void writes(server *s, int from, int to, int patience) {
    if (s->kept) glk_touch(s->kept, from, to, patience);
    if (s->low < to - GLM_RING) s->low = to - GLM_RING;
}
// Saves the first n tokens of the live conversation if the disk is far enough behind.
static bool save(server *s, const int *tok, int n, const picture *p, int np, int low, bool wait) {
    while (np && p[np - 1].at + p[np - 1].cols*p[np - 1].rows > n) np--;
    return s->kept && n - glk_saved(s->kept) >= GLK_MIN && glk_save(s->kept, tok, n, p, np, low > s->low ? low : s->low, wait);
}

// ---- requests -------------------------------------------------------------------------------------
static bool turn(request *q) {                                     // to prepare: the memory it takes is bounded by the number of turns
    server *s = q->s; struct timespec t; clock_gettime(CLOCK_REALTIME, &t); t.tv_sec += 60;
    pthread_mutex_lock(&s->gate);
    while (s->preparing >= PREPARE) if (pthread_cond_timedwait(&s->turn, &s->gate, &t) == ETIMEDOUT) break;
    if ((q->slot = s->preparing < PREPARE)) s->preparing++;
    pthread_mutex_unlock(&s->gate);
    if (!q->slot) fail(s, q->fd, 503, "server_error", "too many requests to prepare, try again later");
    return q->slot;
}
static void end_turn(request *q) {
    if (!q->slot) return;
    pthread_mutex_lock(&q->s->gate); q->s->preparing--; pthread_cond_signal(&q->s->turn); pthread_mutex_unlock(&q->s->gate); q->slot = false;
}
static void drop_body(request *q) {
    free(q->body); q->body = NULL;
    pthread_mutex_lock(&q->s->gate); q->s->bodies -= q->held; pthread_mutex_unlock(&q->s->gate); q->held = 0;
}
static void drop_pictures(request *q) { for (int i = 0; i < q->np; i++) { glt_drop(q->pics[i].px); q->pics[i].px = NULL; } }
static void release(request *q) {                                  // all of it, at any point
    if (q->locked) { q->locked = false; pthread_mutex_unlock(&q->s->lock); }
    end_turn(q); drop_body(q); drop_pictures(q); glt_pool_empty(&q->pool);
}

// ---- generation ---------------------------------------------------------------------------------
static void refuse(request *q, int code, const char *why) {         // also in the middle of a stream
    const char *type = code < 500 ? "invalid_request_error" : "server_error";
    if (!q->streaming) { fail(q->s, q->fd, code, type, why); return; }
    char b[820] = "data: "; const int n = error_json(b + 6, sizeof b - 8, code, type, why); memcpy(b + 6 + n, "\n\n", 3); send_all(q->fd, b, (size_t)n + 8);
}
static void chat(request *q, glj *j) {
    server *const s = q->s; const int fd = q->fd; picture *const pics = q->pics;
    chat_req r; char err[256], date[16]; glt_buf prompt = {0}; int *tok = NULL; glt_images urls = {0};
    const time_t now = time(NULL); struct tm tm; localtime_r(&now, &tm); strftime(date, sizeof date, "%Y-%m-%d", &tm);
    if (!read_request(s, j, &r, err, sizeof err) || glt_render(&prompt, j, date, s->o.vision ? &urls : NULL, err, sizeof err)) { bad(s, fd, err); return; }
    glg *guide = NULL;
    if (r.guided && !(guide = glg_new(s->vocab, &r.want, err, sizeof err))) { bad(s, fd, err); return; }
    for (; q->np < urls.n; q->np++) if (!read_picture(s, &pics[q->np], urls.url[q->np], q->np + 1, err, sizeof err)) { bad(s, fd, err); return; }
    const int np = q->np;
    for (glj *m = j->child; m; m = m->next) if (!strcmp(m->key, "messages")) { glj_free(m->child); m->child = NULL; }    // read, and most of the memory
    int n = glt_encode(s->vocab, prompt.p, prompt.n, true, &tok); glt_free(&prompt);
    if (s->o.vision && (n = place_pictures(&tok, n, pics, np)) < 0) { bad(s, fd, "a message spells <|patch|>, which is reserved for images"); return; }
    if (n + GLM_ROWS >= s->o.ctx) {
        snprintf(err, sizeof err, "the prompt has %d tokens, the context holds %d", n, s->o.ctx - GLM_ROWS - 1);
        fail(s, fd, 400, "exceed_context_size_error", err); return;
    }
    give_back(q->pool.most - q->pool.used); end_turn(q);
    output o = {.s = s, .fd = fd, .r = &r, .guide = guide, .created = (long)now, .state = TO_HEADER, .alive = true};
    uint64_t rnd = 0; if (getrandom(&rnd, sizeof rnd, 0) < 0) rnd = (uint64_t)(ms()*1e3);
    snprintf(o.id, sizeof o.id, "chatcmpl-%016llx", (unsigned long long)rnd);

    pthread_mutex_lock(&s->lock); q->locked = true;
    if (atomic_load(&s->dead)) { q->locked = false; pthread_mutex_unlock(&s->lock); fail(s, fd, 503, "server_error", "the GPU engine failed, restart the server"); return; }
    const double t0 = ms(); double seen = 0; int keep = glk_common(s->hist, s->nhist, s->pics, s->npics, tok, n - 1, pics, np), done, next = 0, made = 0; glm_gen g; bool gpu_ok = true, eot = false, gone = false;
    if (s->kept && keep + 64 < s->asked) save(s, s->hist, s->nhist, s->pics, s->npics, 0, true);       // another conversation: this one may come back
    if (s->kept) glk_secret(s->kept, r.ephemeral);                  // from here on the cache holds this conversation
    if (s->low && keep < s->low + GLM_WINDOW) keep = 0;             // the local layers look GLM_WINDOW positions back
    const int live = keep;
    if (s->kept) { keep = glk_restore(s->kept, tok, n, pics, np, live, &s->low); if (keep < 0) keep = 0; }
    done = keep; s->nhist = 0; if (!keep) s->low = 0;
    // A save in progress goes first, as long as it takes less time than reading its tokens again.
    const int patience = 1000 + s->asked/10; int mark = keep;
    while (next < np && pics[next].at < done) next++;
    while (gpu_ok && (next < np || n - done > READ_CHUNK) && !(gone = client_gone(fd) || stopping(s))) {      // all but the last tokens
        const int end = next < np ? pics[next].at : n;
        if (done < end) { const int m = end - done < READ_CHUNK ? end - done : READ_CHUNK; writes(s, done, done + m, patience); gpu_ok = !glm_prefill(s->eng, tok + done, m, done); done += m; if (gpu_ok && done - mark >= SAVE_EVERY && n - done >= SAVE_EVERY/2) { save(s, tok, done, pics, np, 0, false); mark = done; } continue; }
        const picture *p = &pics[next++]; const double t = ms();
        gpu_ok = !glm_encode(s->eng, p->px, p->cols, p->rows); seen += ms() - t;
        writes(s, done, done + p->cols*p->rows, patience); gpu_ok = gpu_ok && !glm_prefill_image(s->eng, done); done += p->cols*p->rows;
    }
    drop_pictures(q);
    if (gpu_ok && gone) {                                           // the client left while its prompt was read
        remember(s, tok, done, pics, np); s->last = ms();
        q->locked = false; pthread_mutex_unlock(&s->lock); say("%s after %d of %d prompt tokens", stopping(s) ? "stopped" : "client gone", done, n); return;
    }
    writes(s, done, n, patience);
    int t = gpu_ok ? glm_gen_start_guided(&g, s->eng, tok, n, done, &r.smp, guide) : -1;
    gpu_ok = t != -1;
    const double t1 = ms(); int out[GLM_LINE], k = 1, at = n;
    const char *reason = "length", *cut = NULL;                     // cut: why this reply alone could not go on
    if (t == -2) { remember(s, tok, n, pics, np); cut = "out of memory"; }
    else if (gpu_ok) {
        remember(s, tok, n, pics, np); out[0] = t; g.seen = s->seen; g.copy = s->copy;
        save(s, tok, n, pics, np, n - GLM_RING + 512, false);       // 512: the reply can start before the rings are copied
        if (r.stream) {
            glt_buf b = {0};
            glt_printf(&b, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", cors(s));
            q->streaming = true; chunk_open(&o, &b); glt_puts(&b, "\"role\":\"assistant\",\"content\":null},\"finish_reason\":null}]}\n\n"); send_buf(&o, &b);
        }
        for (;;) {
            for (int i = 0; i < k; i++) {
                if (at < s->o.ctx) s->hist[at++] = out[i];
                if (eot || o.stopped || made >= r.max_tokens) continue;
                made++; token(&o, out[i]); eot = ends(out[i]);
            }
            if (guide && glg_gave_up(guide)) break;                 // a call that cannot be read back
            if (eot || o.stopped) { reason = o.ncalls ? "tool_calls" : "stop"; break; }
            flush_pass(&o);
            if (made >= r.max_tokens || g.pos + GLM_ROWS > s->o.ctx) break;
            if (!r.stream && client_gone(fd)) o.alive = false;
            if (!o.alive || stopping(s)) break;
            writes(s, g.pos - g.n_acc, g.pos, 500);
            if ((k = glm_gen_step(&g, out, is_end)) < 0) { gpu_ok = k == -2; cut = "out of memory"; break; }
        }
        if (gpu_ok) s->nhist = g.pos - g.n_acc;
    }
    const double t2 = ms();
    if (!gpu_ok) atomic_store(&s->dead, 1);
    s->last = ms();
    q->locked = false; pthread_mutex_unlock(&s->lock);
    const bool limit = gpu_ok && guide && glg_gave_up(guide); if (limit) cut = glg_gave_up(guide);

    const double rate = made > 1 ? (made - 1)*1e3/(t2 - t1) : 0;
    char with[64] = "", held[80] = "", line[64] = ""; if (guide && gpu_ok) snprintf(held, sizeof held, ", constrained, %ld rows read", g.reads);
    if (s->copy && gpu_ok) { snprintf(line, sizeof line, ",\"copied_passes\":%ld,\"copied_tokens\":%ld", g.lines, g.copied); if (g.lines) snprintf(held, sizeof held, ", %ld of them copied %ld", g.lines, g.copied); }
    if (np) snprintf(with, sizeof with, ", %d image%s, %.0f ms to encode", np, np > 1 ? "s" : "", seen);
    say("prompt %d (%d kept%s) in %.0f ms, wrote %d at %.1f tok/s, %ld passes%s%s%s%s", n, keep, with, t1 - t0, made, rate, gpu_ok ? g.passes : 0L, held, o.alive ? "" : ", client gone", !gpu_ok ? ", GPU ERROR" : cut ? ", stopped: " : "", gpu_ok && cut ? cut : "");
    if (gpu_ok && !eot && !o.stopped) {                             // cut by the length: what is held goes out
        if (o.state == TO_TOOL) { o.state = TO_USER; glt_add(&o.hold, o.tool.p, o.tool.n); }
        if (o.state != TO_HEADER) drain(&o, true);
    }
    glt_buf u = {0}, b = {0};
    glt_printf(&u, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d},\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
        "\"timings\":{\"prompt_ms\":%.2f,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,\"passes\":%ld%s}", n, made, n + made, keep, o.n_reasoning, t1 - t0, t2 - t1, rate, gpu_ok ? g.passes : 0L, line);
    if (!gpu_ok) refuse(q, 500, "the GPU engine failed");
    else if (cut) refuse(q, limit ? 400 : 503, cut); else if (r.stream) {
        flush_pass(&o);
        chunk_open(&o, &b); glt_printf(&b, "},\"finish_reason\":\"%s\"}]}\n\n", reason);
        if (r.usage) { glt_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\",\"choices\":[],", o.id, o.created, s->o.name); glt_add(&b, u.p, u.n); glt_puts(&b, "}\n\n"); }
        glt_puts(&b, "data: [DONE]\n\n"); send_buf(&o, &b);
    } else if (o.alive) {
        glt_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":", o.id, o.created, s->o.name);
        if (o.content.n || !o.ncalls) glj_quote(&b, o.content.n ? o.content.p : "", o.content.n); else glt_puts(&b, "null");
        if (o.reasoning.n) { glt_puts(&b, ",\"reasoning_content\":"); glj_quote(&b, o.reasoning.p, o.reasoning.n); }
        if (o.ncalls) { glt_puts(&b, ",\"tool_calls\":["); glt_add(&b, o.calls.p, o.calls.n); glt_puts(&b, "]"); }
        glt_printf(&b, "},\"finish_reason\":\"%s\"}],", reason); glt_add(&b, u.p, u.n); glt_puts(&b, "}");
        reply(s, fd, 200, b.p, b.n);
    }
}

static void route(request *q, const char *method, char *path) {
    server *const s = q->s; const int fd = q->fd; glt_buf b = {0}; char err[256];
    path[strcspn(path, "?")] = 0;
    const char *p = !strncmp(path, "/v1/", 4) ? path + 3 : path;
    if (!strcmp(method, "OPTIONS")) { reply(s, fd, 204, "", 0); return; }
    const bool get = !strcmp(method, "GET");
    if (get && !strcmp(p, "/health")) {
        if (atomic_load(&s->dead)) fail(s, fd, 503, "server_error", "the GPU engine failed, restart the server"); else reply(s, fd, 200, "{\"status\":\"ok\"}", 15);
        return;
    }
    if (get && !strcmp(p, "/models")) {
        glt_printf(&b, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"ds4\",\"context_length\":%d%s}]}", s->o.name, (long)time(NULL), s->o.ctx,
            s->o.vision ? ",\"architecture\":{\"input_modalities\":[\"text\",\"image\"],\"output_modalities\":[\"text\"]}" : "");
        reply(s, fd, 200, b.p, b.n); return;
    }
    if (!strcmp(p, "/kv-cache") && (get || !strcmp(method, "DELETE"))) {       // the conversations on disk: their size, or all of them deleted
        int files = 0, left = 0; uint64_t bytes = 0;
        if (s->kept) { if (get) glk_usage(s->kept, &files, &bytes); else left = glk_clear(s->kept, &files, &bytes); }
        glt_printf(&b, "{\"object\":\"kv_cache\",\"enabled\":%s,", s->kept ? "true" : "false");
        if (!get) glt_printf(&b, "\"deleted\":%s,", left ? "false" : "true");
        glt_printf(&b, "\"files\":%d,\"bytes\":%llu,\"limit_bytes\":%llu}", files, (unsigned long long)bytes, s->kept ? (unsigned long long)s->o.cache_mib << 20 : 0ull);
        reply(s, fd, 200, b.p, b.n); return;
    }
    const bool is_chat = !strcmp(p, "/chat/completions"), tokz = !strcmp(p, "/tokenize"), tmpl = !strcmp(p, "/apply-template");
    if (!is_chat && !tokz && !tmpl) { fail(s, fd, 404, "not_found_error", "unknown path"); return; }
    if (strcmp(method, "POST")) { fail(s, fd, 405, "invalid_request_error", "use POST"); return; }
    if (!turn(q)) return;
    glj *j = glj_parse(q->body, q->len); drop_body(q);
    if (!j || j->type != GLJ_OBJ) { bad(s, fd, "the body is not a JSON object"); return; }
    if (is_chat) chat(q, j);
    else if (tmpl) {
        char date[16]; const time_t now = time(NULL); struct tm tm; localtime_r(&now, &tm); strftime(date, sizeof date, "%Y-%m-%d", &tm);
        glt_images urls = {0};
        if (glt_render(&b, j, date, s->o.vision ? &urls : NULL, err, sizeof err)) bad(s, fd, err);
        else { glt_buf o = {0}; glt_puts(&o, "{\"prompt\":"); glj_quote(&o, b.p, b.n); glt_puts(&o, "}"); reply(s, fd, 200, o.p, o.n); }
    } else {
        const glj *c = glj_get(j, "content"), *sp = glj_get(j, "parse_special"); int *t;
        if (!glj_str(c)) bad(s, fd, "content must be a string");
        else {
            const int k = glt_encode(s->vocab, c->s, c->len, !(sp && !sp->num), &t);
            glt_puts(&b, "{\"tokens\":["); for (int i = 0; i < k; i++) glt_printf(&b, i ? ",%d" : "%d", t[i]);
            glt_puts(&b, "]}"); reply(s, fd, 200, b.p, b.n);
        }
    }
}

// The length of the body, from a header of n bytes that ends with an empty line.  0, or the code of the refusal and why.
static int read_head(const char *h, size_t n, size_t most, bool post, size_t *len, bool *wait, const char **why) {
    int sized = 0; bool chunked = false; *why = "malformed request";
    for (size_t i = 0; i < n; i++)                                  // two servers in a row must see the same lines
        if (!h[i] || (h[i] == '\r' && h[i + 1] != '\n') || (h[i] == '\n' && (!i || h[i - 1] != '\r' || h[i + 1] == ' ' || h[i + 1] == '\t') && i + 1 < n)) return 400;
    for (const char *l = strstr(h, "\r\n"), *e = h + n - 4; l && l < e; l = strstr(l + 2, "\r\n")) {
        if (!strncasecmp(l + 2, "transfer-encoding:", 18)) chunked = true;
        if (!strncasecmp(l + 2, "expect:", 7)) *wait = true;
        if (strncasecmp(l + 2, "content-length:", 15)) continue;
        const char *v = l + 17 + strspn(l + 17, " \t"); const size_t digits = strspn(v, "0123456789");
        if (sized++) { *why = "Content-Length is given twice"; return 400; }
        if (!digits || v[digits + strspn(v + digits, " \t")] != '\r') { *why = "Content-Length is not a number"; return 400; }
        *len = 0; for (size_t i = 0; i < digits && *len <= most; i++) *len = *len*10 + (size_t)(v[i] - '0');
    }
    if (chunked || (post && !sized)) { *why = "Content-Length is required"; return 411; }
    if (*len > most) { *why = "request body too large"; return 413; }
    return 0;
}
static ssize_t more(const request *q, char *p, size_t n) {
    for (;;) {
        const ssize_t k = ms() - q->t0 > 60000 ? -1 : recv(q->fd, p, n, 0);
        if (k >= 0 || errno != EINTR) return k;
    }
}
static void receive(request *q) {
    server *const s = q->s; char method[16] = "", path[1024] = "", *const h = q->head; size_t n = 0, end = 0;
    while (!end) {
        if (n == MAX_HEAD) { q->unread = true; bad(s, q->fd, "request header too large"); return; }
        const ssize_t k = more(q, h + n, MAX_HEAD - n); if (k <= 0) return;
        const size_t from = n > 3 ? n - 3 : 0; n += (size_t)k; h[n] = 0;
        const char *e = memmem(h + from, n - from, "\r\n\r\n", 4); if (e) end = (size_t)(e - h) + 4;
    }
    const char *why; bool wait = false; q->unread = true;
    int code = sscanf(h, "%15s %1023s", method, path) == 2 ? 0 : 400;
    const int code2 = read_head(h, end, MAX_BODY(s), !strcmp(method, "POST"), &q->len, &wait, &why);
    if (!code) code = code2; else why = "malformed request";
    if (code) { fail(s, q->fd, code, "invalid_request_error", why); return; }
    if (q->len > SMALL_BODY) {
        pthread_mutex_lock(&s->gate); if (q->len <= BODIES - s->bodies) { q->held = q->len; s->bodies += q->len; } pthread_mutex_unlock(&s->gate);
        if (!q->held) { fail(s, q->fd, 503, "server_error", "too many large requests at once, try again later"); return; }
    }
    if (!(q->body = malloc(q->len + 1))) { fail(s, q->fd, 503, "server_error", "out of memory"); return; }
    if (wait && !send_all(q->fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) return;
    size_t got = n - end < q->len ? n - end : q->len; memcpy(q->body, h + end, got);
    while (got < q->len) { const ssize_t k = more(q, q->body + got, q->len - got); if (k <= 0) return; got += (size_t)k; }
    q->body[got] = 0; q->unread = false;
    route(q, method, path);
}
static void serve(request *q) {
    if (!setjmp(q->pool.out)) { glt_pool_use(&q->pool); receive(q); release(q); }
    else {                                                         // a limit, or no memory: glt_alloc
        const int code = q->pool.code; const char *why = q->pool.why;
        if (q->locked) q->s->nhist = q->s->low = 0;                 // the text of the cache may be half written
        say("request refused after %.0f MiB: %s", (double)q->pool.most/1048576, why);
        release(q); refuse(q, code, why);
    }
    glt_pool_use(NULL);
}
static void *serve_one(void *arg) {
    request *q = arg;
    if (q->excess) { q->unread = true; fail(q->s, q->fd, 503, "server_error", "too many connections"); } else serve(q);
    shutdown(q->fd, SHUT_WR);
    if (q->unread) {                                                // closing now would reset the connection and lose the reply
        char tmp[16384]; const double t1 = ms(); struct pollfd pf = {q->fd, POLLIN, 0};
        while (ms() - t1 < 10000 && poll(&pf, 1, 1000) > 0 && recv(q->fd, tmp, sizeof tmp, 0) > 0) {}
    }
    give_back(q->pool.most);
    close(q->fd); atomic_fetch_sub(&q->s->conns, 1); free(q);
    return NULL;
}
static void *prepare(void *v) { glg_prepare(v); return NULL; }

static bool turned_on(const char *name, bool otherwise) { const char *v = getenv(name); return v && *v ? !strcmp(v, "1") : otherwise; }
#ifdef _WIN32
enum { MOVES = 1 };                                                // the free memory of the card moves, and what no longer fits goes to the RAM without an error
#else
enum { MOVES = 0 };
#endif
// Once loaded and used: is the margin still there?  An automatic context gets shorter, one that was asked for is only spoken of.
// The context, or -1 when it has been said why there is none.
static int look_again(server *s, int ctx, const char *vision) {
    const glm_server_opts *const o = &s->o; const size_t margin = (size_t)o->margin << 20; size_t left = 0; char err[256] = "";
    const int got = glm_fit(s->eng, vision, o->ctx ? 0 : margin, &left, err, sizeof err);
    if (got < 0) { say("%s: no context fits.  Close what uses the card, or take a smaller version of the model", err); return -1; }
    if (got < ctx) say("WARNING: once loaded, less than the margin of %d MiB was left on the card: the context goes from %d to %d tokens, %zu MiB left now", o->margin, ctx, got, left >> 20);
    else if (o->ctx && left < margin) say("WARNING: %zu MiB left on the card with the context asked for, %d tokens, and %d of margin advised: %s.  Lower -c, or take -c auto", left >> 20, ctx, o->margin, MOVES ? "what other programs take now goes to the RAM, and replies become slow" : "what other programs take may not fit");
    else say("%zu MiB left on the card once loaded with %d tokens, %d of margin wanted", left >> 20, got, o->margin);
    return got;
}

int glm_serve(const glm_server_opts *opt) {
    static server s; char err[256] = "", port[16];                  // static: connection threads may outlive this call
    s.o = *opt; if (!s.o.name) s.o.name = "muse-glimmer";
    steady_memory();
    if (!*s.o.name || strlen(s.o.name) > 64 || s.o.name[strspn(s.o.name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:/-")]) {
        say("--model-name takes 1 to 64 letters, digits and . _ : / -"); return 1; }
    pthread_mutex_init(&s.lock, NULL); pthread_mutex_init(&s.decode, NULL); pthread_mutex_init(&s.gate, NULL); pthread_cond_init(&s.turn, NULL);
    if (!(s.file = glf_open(opt->model, err, sizeof err)) || !(s.vocab = glt_vocab_load(s.file, err, sizeof err))) { say("%s", err); return 1; }
    if (opt->ctx && (opt->ctx < 512 || opt->ctx > GLM_CTX_MAX)) { say("the context (-c) goes from 512 to %d tokens", GLM_CTX_MAX); return 1; }
    if (!opt->ctx && opt->ctx_most && (opt->ctx_most < 512 || opt->ctx_most > GLM_CTX_MAX)) { say("the limit of an automatic context (-c auto:N) goes from 512 to %d tokens", GLM_CTX_MAX); return 1; }
    if (!opt->draft) say("no draft model (--mtp-model): one token per pass");
    snprintf(port, sizeof port, "%d", opt->port);
    struct addrinfo hint = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_flags = AI_PASSIVE}, *ai = NULL; int ls = -1;
    if (getaddrinfo(opt->host, port, &hint, &ai)) { say("cannot resolve %s", opt->host); return 1; }
    for (struct addrinfo *a = ai; a && ls < 0; a = a->ai_next) {
        const int one = 1; ls = socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, a->ai_protocol);
        if (ls < 0) continue;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(ls, a->ai_addr, a->ai_addrlen) || listen(ls, 64)) { close(ls); ls = -1; }
    }
    freeaddrinfo(ai);
    if (ls < 0) { say("cannot listen on %s:%s: %s", opt->host, port, strerror(errno)); return 1; }
    const double t0 = ms(); pthread_t th0;
    if (!pthread_create(&th0, NULL, prepare, s.vocab)) pthread_detach(th0);        // the first constrained request will not wait
    const bool again = turned_on("DS4_GLIMMER_VRAM_RECHECK", MOVES), copy = opt->draft && turned_on("DS4_GLIMMER_COPY", false);      // see docs/SPECULATIVE_DECODING.md
    const bool lines = glm_setup(copy, again && !opt->ctx) && copy; if (copy && !lines) say("DS4_GLIMMER_COPY: not on a Radeon, left out");
    size_t need = 0, left = 0; int ctx = glm_room(opt->model, opt->draft, opt->vision, opt->ctx, opt->ctx_most, opt->ctx ? 0 : (size_t)opt->margin << 20, &need, &left, err, sizeof err);
    if (ctx < 0) { say(opt->ctx ? "%s (if the card is short of memory, lower -c)" : "%s: no context fits", err); close(ls); return 1; }
    if (!opt->ctx) say("context %d: %s, %zu MiB of the %zu free, %d of margin", ctx, ctx == opt->ctx_most ? "the one wanted fits" : "the largest that fits", need >> 20, left >> 20, opt->margin);
    if (!(s.eng = glm_open(opt->model, opt->draft, ctx, err, sizeof err))) { say("%s (context %d; if the card is short of memory, lower -c)", err, ctx); close(ls); return 1; }
    if (again && !opt->ctx && (ctx = look_again(&s, ctx, opt->vision)) < 0) { glm_close(s.eng); close(ls); return 1; }
    if (opt->vision && glm_open_vision(s.eng, opt->vision, err, sizeof err)) { say("%s (context %d; if the card is short of memory, lower -c)", err, ctx); glm_close(s.eng); close(ls); return 1; }
    if (again && (opt->ctx || opt->vision) && (ctx = look_again(&s, ctx, NULL)) < 0) { glm_close(s.eng); close(ls); return 1; }
    s.o.ctx = ctx;
    s.hist = calloc((size_t)ctx, sizeof(int));
    if (!s.hist) { say("out of memory"); close(ls); return 1; }
    const char *lookup = getenv("DS4_GLIMMER_LOOKUP");              // 1: proposals from the text itself, see glm_seen_new
    if (opt->draft && lookup && !strcmp(lookup, "1")) s.seen = glm_seen_new(s.hist);
    if (lines) { s.copy = glm_copy_new(s.hist, ctx); say("DS4_GLIMMER_COPY: a passage that comes back is checked %d tokens at a time", GLM_LINE); }
    if (opt->cache && !(s.kept = glk_open(opt->cache, opt->cache_mib, s.eng, ctx, say, err, sizeof err))) say("conversations are not kept on disk: %s", err);
    say("ready in %.1f s, %.0f MiB of GPU memory, context %d, listening on http://%s:%s", (ms() - t0)/1e3, (double)glm_vram(s.eng)/1048576, ctx, opt->host, port);
    while (!stopping(&s)) {
        struct pollfd pf = {ls, POLLIN, 0};
        const int ready = poll(&pf, 1, 500);
        if (s.kept && !pthread_mutex_trylock(&s.lock)) {
            if (!atomic_load(&s.dead) && ms() - s.last > IDLE_MS) save(&s, s.hist, s.nhist, s.pics, s.npics, 0, false);
            pthread_mutex_unlock(&s.lock);
        }
        if (ready <= 0) continue;
        const int fd = accept4(ls, NULL, NULL, SOCK_CLOEXEC);
        if (fd < 0) continue;
        const struct timeval tv = {20, 0}; const int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv); setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        const int now = atomic_load(&s.conns); if (now >= 2*MAX_CONN) { close(fd); continue; }                   // past the limit a thread says no, then reads what was sent
        request *c = calloc(1, sizeof *c); pthread_t th; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        atomic_fetch_add(&s.conns, 1);
        if (c) { c->s = &s; c->fd = fd; c->t0 = ms(); c->excess = now >= MAX_CONN; }
        if (!c || pthread_create(&th, &at, serve_one, c)) { atomic_fetch_sub(&s.conns, 1); free(c); close(fd); }
        pthread_attr_destroy(&at);
    }
    say("stopping"); close(ls);
    struct timespec until; clock_gettime(CLOCK_REALTIME, &until); until.tv_sec += 20;                          // the pass in flight must end before the GPU memory goes
    if (!pthread_mutex_timedlock(&s.lock, &until)) {
        if (s.kept && !atomic_load(&s.dead)) save(&s, s.hist, s.nhist, s.pics, s.npics, 0, true);
        atomic_store(&s.dead, 1); glk_close(s.kept, 30); s.kept = NULL; glm_close(s.eng); pthread_mutex_unlock(&s.lock);
    }
    return 0;
}
