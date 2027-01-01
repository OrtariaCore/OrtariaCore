// The server of Glimmer on the fake engine: PORT CTX [CACHE_DIR CACHE_MIB].  CTX 0: automatic, -N: automatic, N at most.
// SIGUSR1: the engine stays busy with the request it has, until SIGUSR2.
#include "../ds4_glimmer_server.h"
#include "glimmer_vocab.h"
#include <signal.h>
#ifdef _WIN32
#include <pthread.h>
#include <unistd.h>
#undef signal
#define SIGUSR1 1001
#define SIGUSR2 1002
#define signal(s, h) do { struct sigaction sa = {.sa_handler = h}; if ((s) == SIGTERM) sigaction(s, &sa, NULL); } while (0)
#endif
static volatile int stop; static void on(int s) { (void)s; __atomic_store_n(&stop, 1, __ATOMIC_RELAXED); }
extern volatile int fake_hold; static void hold(int s) { __atomic_store_n(&fake_hold, s == SIGUSR1, __ATOMIC_RELAXED); }
#ifdef _WIN32
/* No such signals: tests/test_windows.py writes h, f or t in a file instead */
static void *control(void *p) {
    for (char was = 0, c = 0;; usleep(5000)) { FILE *f = fopen(p, "r"); if (!f) continue; if (fread(&c, 1, 1, f) == 1 && c != was) { was = c; if (c == 't') ds4_win_ask_stop(getpid()); else hold(c == 'h' ? SIGUSR1 : SIGUSR2); } fclose(f); }
    return NULL;
}
#endif
int main(int n, char **a) {
    char path[] = "/tmp/glimmer-model-XXXXXX"; const int fd = mkstemp(path);
    if (n < 3 || fd < 0 || !gv_write(path)) return 1;
    signal(SIGTERM, on); signal(SIGUSR1, hold); signal(SIGUSR2, hold); signal(SIGPIPE, SIG_IGN);
#ifdef _WIN32
    pthread_t th; if (getenv("DS4_TEST_CONTROL")) pthread_create(&th, NULL, control, getenv("DS4_TEST_CONTROL"));
#endif
    const glm_server_opts o = {.model = path, .vision = "fake", .host = "127.0.0.1", .port = atoi(a[1]), .ctx = atoi(a[2]) > 0 ? atoi(a[2]) : 0, .ctx_most = atoi(a[2]) < 0 ? -atoi(a[2]) : 0, .margin = GLM_MARGIN, .stop = &stop, .cache = n > 4 ? a[3] : NULL, .cache_mib = n > 4 ? atol(a[4]) : 0};
    const int r = glm_serve(&o); remove(path); return r;
}
