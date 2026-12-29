// Memory that runs out under a constrained request: while the tree of the vocabulary is built, and in the middle of a draw.
// The request ends with a 503 and gives everything back; the server goes on.  Each trial is a process of its own.
#include "../ds4_glimmer_guide.h"
#include "glimmer_vocab.h"
#include <pthread.h>
#include <sys/wait.h>
#include <unistd.h>

void *__real_malloc(size_t); void *__real_calloc(size_t, size_t); void *__real_realloc(void *, size_t); void __real_free(void *);
static _Atomic long count, fail_at, live, first, last;          // allocations made, the one that fails, blocks held; those made while a draw holds the logits
static void *logits; static bool drawing;
static bool fails(void) { const long n = ++count; if (logits) { if (!first) first = n; last = n; } return n == fail_at; }
static void *got(void *p, size_t n) { live += p != NULL; if (drawing && p && n >= GLM_VOCAB*sizeof(float) && n < GLM_VOCAB*sizeof(float) + 256) logits = p; return p; }
void *__wrap_malloc(size_t n) { return fails() ? NULL : got(__real_malloc(n), n); }
void *__wrap_calloc(size_t n, size_t m) { return fails() ? NULL : got(__real_calloc(n, m), 0); }
void *__wrap_realloc(void *p, size_t n) { if (fails()) return NULL; if (!p) return got(__real_malloc(n), n); return __real_realloc(p, n); }
void __wrap_free(void *p) { live -= p != NULL; if (p == logits) logits = NULL; __real_free(p); }

extern int fake_ties;
static glt_vocab *V0; static int bad;
enum { FINE, REFUSED, WRONG_CODE, LEAK, NOT_AGAIN, FAILED };
static const char *const SAY[] = {"fine", "refused", "refused with another code than 503", "blocks not given back", "the next request fails too", "failed"};
static glj *schema;
static bool build(void) {                                       // a small request
    char err[256]; const glg_opts o = {.schema = schema, .parallel = true}; glg *g = glg_new(V0, &o, err, sizeof err);
    const bool ok = g && glg_start(g) >= 0; glg_free(g); return ok;
}
static bool draw(void) {                                        // a reply of the fake engine
    char err[256]; const glg_opts o = {.schema = schema, .parallel = true}; glg *g = glg_new(V0, &o, err, sizeof err);
    static glm_engine *e; static glm_gen s; int out[GLM_BLOCK]; const int tok[2] = {5, 6}; const glm_sampling p = {.temp = 0.0f, .top_p = 1.0f, .top_k = 64, .seed = 5101};
    if (!e) e = glm_open("", NULL, 4096, NULL, 0);
    fake_ties = 1;
    int k = glm_gen_start_guided(&s, e, tok, 2, 0, &p, g);
    for (int i = 0; i < 11 && k >= 0; i++) k = glm_gen_step(&s, out, NULL);
    return k >= 0;
}
// One request whose allocation n fails, then one that has all it needs.
static int request(bool (*what)(void), long n) {
    static glt_pool p; const long had = live; volatile int r;
    if (!setjmp(p.out)) { glt_pool_use(&p); count = 0; fail_at = n; r = what() ? FINE : FAILED; } else r = p.code == 503 ? REFUSED : WRONG_CODE;
    fail_at = 0; glt_pool_empty(&p); glt_pool_use(NULL);
    const long kept = live - had;
    if (r == REFUSED && kept > (drawing ? 0 : 4)) return LEAK;       // the tree of the vocabulary stays, in 4 blocks
    if (!setjmp(p.out)) { glt_pool_use(&p); if (!what()) r = NOT_AGAIN; } else r = NOT_AGAIN;
    return r;
}
static void *alone(void *v) { fail_at = *(long *)v; count = 0; const bool ok = glg_prepare(V0); const bool hit = count >= fail_at; fail_at = 0; return (void *)(size_t)(ok ? 1 : hit ? 2 : 3); }
static int prepared(bool (*what)(void), long n) {               // the thread of the start, that has no request
    void *r; pthread_t t; if (pthread_create(&t, NULL, alone, &n)) return FAILED;
    pthread_join(t, &r); return (size_t)r == 3 ? FAILED : what() ? ((size_t)r == 2 ? REFUSED : FINE) : NOT_AGAIN;
}
static int trial(int (*how)(bool (*)(void), long), bool (*what)(void), long n) {
    fflush(stdout); const pid_t c = fork(); int st;
    if (!c) { if (!freopen("/dev/null", "w", stderr)) _exit(99); _exit(how(what, n)); }
    if (c < 0 || waitpid(c, &st, 0) != c) return FAILED;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
}
static void all(const char *name, int (*how)(bool (*)(void), long), bool (*what)(void), long from, long to, long by) {
    int refused = 0, tried = 0, wrong = 0;
    for (long n = from; n <= to; n += by) {
        const int r = trial(how, what, n); tried++; refused += r == REFUSED;
        if (r == FINE || r == REFUSED) continue;
        if (!wrong++) printf("FAIL %s, allocation %ld: %s\n", name, n, r == -6 ? "the process aborts" : r < 0 || r > FAILED ? "the process dies" : SAY[r]);
    }
    if (!refused) wrong++;
    printf("%s: %d allocations refused one by one, %d clean refusals, %d wrong\n", name, tried, refused, wrong); bad += wrong;
}
int main(void) {
    V0 = gv_vocab(); // where a key starts thousands of tokens are allowed, too many to list; the draw is the first to look at zq004946
    static const char S[] = "{\"type\":\"object\",\"properties\":{\"zq004946x\":{\"type\":\"integer\"}},\"additionalProperties\":true}"; schema = glj_parse(S, sizeof S - 1);
    all("a request builds the tree", request, build, 1, 40, 1);
    all("the start builds the tree", prepared, build, 1, 24, 1);
    // where the draws hold the logits: found in a process too
    { static glt_pool p; if (setjmp(p.out)) return 1; glt_pool_use(&p); if (!draw()) { puts("FAIL a plain reply"); return 1; } glt_pool_empty(&p); glt_pool_use(NULL); drawing = true; }
    int fd[2]; long w[2] = {0}; if (pipe(fd)) return 1;
    fflush(stdout); const pid_t c = fork();
    if (c < 0) { puts("FAIL no process"); return 1; }
    if (!c) { close(fd[0]); static glt_pool p; if (!setjmp(p.out)) { glt_pool_use(&p); count = 0; draw(); } w[0] = first; w[1] = last; _exit(write(fd[1], w, sizeof w) != sizeof w); }
    close(fd[1]);                                               // or a child that dies would leave the read waiting for ever
    const bool told = read(fd[0], w, sizeof w) == sizeof w; int st = -1; close(fd[0]);
    if (waitpid(c, &st, 0) != c || !WIFEXITED(st) || WEXITSTATUS(st) || !told) { printf("FAIL the process that looks for the draws: %s\n", WIFSIGNALED(st) ? "killed" : "ended badly"); return 1; }
    printf("draws hold the logits from allocation %ld to %ld\n", w[0], w[1]);
    if (w[0] < 1) { puts("FAIL no allocation during a draw"); bad++; }
    else all("in the middle of a draw", request, draw, w[0], w[1], w[1] - w[0] > 40 ? (w[1] - w[0])/40 : 1);
    printf(bad ? "glimmer memory: %d failures\n" : "glimmer memory: ok\n", bad); return bad != 0;
}
