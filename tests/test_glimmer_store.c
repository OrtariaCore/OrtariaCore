// The conversations kept on disk, on the fake engine, in a folder of its own that goes away at the end.  Files swapped,
// damaged, foreign, that cannot be opened, read or deleted; a smaller limit at the start; memory that runs out at every place;
// every system call failing, once or from then on.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
static atomic_int sys_n; static int sys_at; static bool sys_on; static const char *sys_name;     // system calls made, the one that fails, those after it too
static bool sys_fails(const char *what, int e) {
    const int n = atomic_fetch_add(&sys_n, 1) + 1; if (!sys_at || (sys_on ? n < sys_at : n != sys_at)) return false;
    if (n == sys_at) sys_name = what;
    errno = e; return true;
}
static int fail_at, count, locked;                              // the allocation that fails, those made; files that cannot be deleted
static int fails(void) { return ++count == fail_at; }
static void *t_malloc(size_t n) { return fails() ? NULL : malloc(n); }
static void *t_calloc(size_t n, size_t m) { return fails() ? NULL : calloc(n, m); }
static void *t_realloc(void *p, size_t n) { return fails() ? NULL : realloc(p, n); }
static const char *stay;                                         // the one name that cannot be deleted
static int t_unlinkat(int d, const char *f, int g) { if (sys_fails("unlinkat", EIO)) return -1; if (stay && !strcmp(f, stay)) { errno = EIO; return -1; } if (locked == 2 || (locked && !strstr(f, ".tmp"))) { errno = EPERM; return -1; } return unlinkat(d, f, g); }
static const char *shut, *torn; static int why; static __thread int torn_fd = -1;      // names that cannot be opened, for that reason; that cannot be read
static const char *unsized; static __thread int unsized_fd = -1;                       // names whose size cannot be had
static int t_openat(int d, const char *f, int fl, ...) {
    if (sys_fails("openat", EMFILE)) return -1;
    if (shut && !strncmp(f, shut, strlen(shut))) { errno = why; return -1; }
    const int fd = openat(d, f, fl, 0600); if (fd == torn_fd) torn_fd = -1;
    if (torn && !strncmp(f, torn, strlen(torn))) torn_fd = fd;
    if (fd == unsized_fd) unsized_fd = -1;
    if (unsized && !strncmp(f, unsized, strlen(unsized))) unsized_fd = fd;
    return fd;
}
static ssize_t t_pread(int fd, void *b, size_t n, off_t o) { if (sys_fails("pread", EIO)) return -1; if (torn && fd == torn_fd) { errno = EIO; return -1; } return pread(fd, b, n, o); }
static int full;                                                // nothing can be written
static ssize_t t_pwrite(int fd, const void *b, size_t n, off_t o) { if (sys_fails("pwrite", ENOSPC)) return -1; if (full && !--full) { full = 1; errno = ENOSPC; return -1; } return pwrite(fd, b, n, o); }
static int t_fstat(int fd, struct stat *b) { if (sys_fails("fstat", EIO)) return -1; if (unsized && fd == unsized_fd) { errno = EIO; return -1; } return fstat(fd, b); }
static int t_fstatat(int d, const char *f, struct stat *b, int g) { if (sys_fails("fstatat", EIO)) return -1; if (unsized && !strncmp(f, unsized, strlen(unsized))) { errno = EIO; return -1; } return fstatat(d, f, b, g); }
static bool cut;                                                // the list of the folder stops before the first state
static struct dirent *t_readdir(DIR *d) {
    if (sys_fails("readdir", EIO)) return NULL;
    struct dirent *e; while ((e = readdir(d)) && cut && e->d_name[0] == 's') {}
    if (!e && cut) errno = EIO;
    return e;
}
static int unnamed;                                             // 1: a file does not get its name; 2: it does, and the call says no
static int t_renameat(int d, const char *f, int d2, const char *g) { if (sys_fails("renameat", EIO)) return -1; if (unnamed == 2) renameat(d, f, d2, g); if (unnamed) { errno = EIO; return -1; } return renameat(d, f, d2, g); }
static int t_close(int fd) { const int r = close(fd); return sys_fails("close", EIO) ? -1 : r; }
static int t_open(const char *f, int fl) { return sys_fails("open", EMFILE) ? -1 : open(f, fl); }
static int t_mkdir(const char *f, mode_t m) { return sys_fails("mkdir", EIO) ? -1 : mkdir(f, m); }
static int t_fchmod(int fd, mode_t m) { return sys_fails("fchmod", EIO) ? -1 : fchmod(fd, m); }
static int t_flock(int fd, int op) { return sys_fails("flock", ENOLCK) ? -1 : flock(fd, op); }
static DIR *t_fdopendir(int fd) { return sys_fails("fdopendir", ENOMEM) ? NULL : fdopendir(fd); }
static int t_fstatvfs(int fd, struct statvfs *v) { return sys_fails("fstatvfs", EIO) ? -1 : fstatvfs(fd, v); }
static ssize_t t_getrandom(void *b, size_t n, unsigned g) { return sys_fails("getrandom", EINTR) ? -1 : getrandom(b, n, g); }
static int t_fdatasync(int fd) { return sys_fails("fdatasync", EIO) ? -1 : fdatasync(fd); }
static int t_fsync(int fd) { return sys_fails("fsync", EIO) ? -1 : fsync(fd); }
static int t_ftruncate(int fd, off_t n) { return sys_fails("ftruncate", EIO) ? -1 : ftruncate(fd, n); }
static int t_futimens(int fd, const struct timespec t[2]) { return sys_fails("futimens", EPERM) ? -1 : futimens(fd, t); }
static int t_pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *), void *v) { return sys_fails("pthread_create", EAGAIN) ? EAGAIN : pthread_create(t, a, f, v); }
#define malloc t_malloc
#define calloc t_calloc
#define realloc t_realloc
#define unlinkat t_unlinkat
#define openat t_openat
#define pread t_pread
#define pwrite t_pwrite
#define fstat t_fstat
#define fstatat t_fstatat
#define readdir t_readdir
#define renameat t_renameat
#define close t_close
#define open t_open
#define mkdir t_mkdir
#define fchmod t_fchmod
#define flock t_flock
#define fdopendir t_fdopendir
#define fstatvfs t_fstatvfs
#define getrandom t_getrandom
#define fdatasync t_fdatasync
#define fsync t_fsync
#define ftruncate t_ftruncate
#define futimens t_futimens
#define pthread_create t_pthread_create
#ifndef STORE
#define STORE "../ds4_glimmer_store.c"
#endif
#include STORE
#undef malloc
#undef calloc
#undef realloc
#undef unlinkat
#undef openat
#undef pread
#undef pwrite
#undef fstat
#undef fstatat
#undef readdir
#undef renameat
#undef close
#undef open
#undef mkdir
#undef fchmod
#undef flock
#undef fdopendir
#undef fstatvfs
#undef getrandom
#undef fdatasync
#undef fsync
#undef ftruncate
#undef futimens
#undef pthread_create
#ifdef _WIN32
#include "ds4_win_names.h"                       /* those of os/windows again */
#define pthread_create ds4_win_pthread_create
#endif

#ifdef _WIN32
enum { READABLE = 1, SORTED = 1 };      // no chmod hides a file there: it is read, seen as somebody else's and not counted; folders are listed by name, the .tmp first
#else
enum { READABLE = 0, SORTED = 0 };
#endif
#define CTX 40000
#define N   (2*GLM_SEG + 3000)
static int bad; static char dir[4096], last[512];
#define CHECK(c, ...) do { if (!(c)) { bad++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); puts(""); } } while (0)
static void talk(const char *f, ...) { va_list a; va_start(a, f); vsnprintf(last, sizeof last, f, a); va_end(a); if (getenv("V")) puts(last); }
static glm_engine *E;
static int doc[8][CTX];                                         // the fake engine keeps the low byte of each token
static char err[256];
static glk *start(long mib) { err[0] = 0; return glk_open(dir, mib, E, CTX, talk, err, sizeof err); }
static void reads(glk *k, int d, int n) {
    glk_touch(k, 0, n, 100000);
    for (int p = 0; p < n; p += 8192) glm_prefill(E, doc[d] + p, n - p < 8192 ? n - p : 8192, p);
}
static void keeps(glk *k, int d, int n) {
    reads(k, d, n); glk_save(k, doc[d], n, NULL, 0, n - GLM_RING, true);
    pthread_mutex_lock(&k->mu); while (k->on) pthread_cond_wait(&k->cv, &k->mu); pthread_mutex_unlock(&k->mu);
}
// Is the cache that of the first n tokens?
static bool holds(int d, int n) {
    glm_io *io = glm_io_open(E); uint8_t *b = glm_io_buf(io); bool ok = true; const size_t gb = glm_state_bytes(E, 0), rb = glm_state_bytes(E, 1);
    for (int p = 0; p < n; p += GLM_SEG) { const int to = n - p < GLM_SEG ? n : p + GLM_SEG; glm_state_get(io, 0, p, to); for (int i = p; i < to; i++) ok &= b[(size_t)(i - p)*gb] == (uint8_t)doc[d][i]; }
    for (int p = n - GLM_WINDOW; p < n; p += GLM_RING_PART) { const int to = n - p < GLM_RING_PART ? n : p + GLM_RING_PART; glm_state_get(io, 1, p, to); for (int i = p; i < to; i++) ok &= b[(size_t)(i - p)*rb] == (uint8_t)doc[d][i]; }
    glm_io_close(io); return ok;
}
static int back(glk *k, int d, int n) { int low; return glk_restore(k, doc[d], n + 1, NULL, 0, 0, &low); }
static void at(char out[4400], const char *f) { snprintf(out, 4400, "%s/glimmer/%s", dir, f); }
static bool there(const char *f) { char p[4400]; at(p, f); return !access(p, F_OK); }
static void put(const char *f, const void *b, size_t n) { char p[4400]; at(p, f); FILE *o = fopen(p, "wb"); fwrite(b, 1, n, o); fclose(o); }
static void *get(const char *f, size_t *n) { char p[4400]; at(p, f); FILE *o = fopen(p, "rb"); if (!o) return *n = 0, NULL; fseek(o, 0, SEEK_END); *n = (size_t)ftell(o); rewind(o); void *b = malloc(*n); *n = fread(b, 1, *n, o); fclose(o); return b; }
static int files(char kind, uint64_t *bytes) {
    char p[4400]; at(p, ""); DIR *d = opendir(p); int n = 0; *bytes = 0; struct stat s;
    for (struct dirent *e; d && (e = readdir(d)); ) if (e->d_name[0] == kind && e->d_name[1] == '-') { at(p, e->d_name); n++; if (!stat(p, &s)) *bytes += (uint64_t)s.st_size; }
    if (d) closedir(d);
    return n;
}
static void clean(void) {                                       // the names of the cache, nothing else
    char p[4400]; at(p, ""); DIR *d = opendir(p); name id; bool tmp;
    for (struct dirent *e; d && (e = readdir(d)); ) if (parse_name(e->d_name, &id, &tmp)) { at(p, e->d_name); remove(p); }
    if (d) closedir(d);
}

static void hollow(void) {                                      // files that got no byte carry no signature: the cache leaves them
    char p[4400]; at(p, ""); DIR *d = opendir(p); name id; bool tmp; struct stat s;
    for (struct dirent *e; d && (e = readdir(d)); ) if (parse_name(e->d_name, &id, &tmp)) { at(p, e->d_name); if (!stat(p, &s) && !s.st_size) remove(p); }
    if (d) closedir(d);
}
static uint64_t held(void) { uint64_t a, b; files('s', &a); files('g', &b); return a + b; }        // by all the names of the cache
static void drop(const char *f) { char p[4400]; at(p, f); remove(p); }
static glk *again(glk *k, char f[NAME + 5]) {                   // one saved conversation that is not the live one, whatever became of the last one
    if (k && k->nst == 1 && there(f)) { reads(k, 2, 9000); return k; }
    if (k) glk_close(k, 10);
    clean(); k = start(64); keeps(k, 0, N); reads(k, 2, 9000); file_name(f, 's', &k->st[0].id, ""); return k;
}
static bool intact(int d, int n) {                               // comes back entirely at the next start
    glk *k = start(64); if (!k) return false;
    reads(k, 2, 9000); const int r = back(k, d, n); const bool ok = r == n && holds(d, n); glk_close(k, 10); return ok;
}
static uint64_t counted(glk *k) { pthread_mutex_lock(&k->disk); const uint64_t b = used_bytes(k); pthread_mutex_unlock(&k->disk); return b; }

int main(void) {
    snprintf(dir, sizeof dir, "%s/glimmer-store-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp"); if (!mkdtemp(dir)) { perror(dir); return 2; }
    E = glm_open("", NULL, CTX, NULL, 0); setvbuf(stdout, NULL, _IONBF, 0);
    for (int d = 0; d < 8; d++) for (int i = 0; i < CTX; i++) doc[d][i] = rand() % 1000 + 1;
    char f[NAME + 5], g[NAME + 5]; size_t n, m; uint64_t b;

    // a conversation comes back
    glk *k = start(64); keeps(k, 0, N); keeps(k, 1, N); reads(k, 2, 9000);
    int r = back(k, 0, N); CHECK(r == N && holds(0, N), "first conversation: %d, %s", r, last);
    r = back(k, 1, N - 500); CHECK(r == N - 500 && holds(1, N - 500), "second one: %d, %s", r, last);
    glk_close(k, 10);
    k = start(64); reads(k, 2, 9000); r = back(k, 0, N); CHECK(r == N && holds(0, N), "after a restart: %d, %s", r, last);

    // two valid segments of the same position, one in the place of the other
    reads(k, 2, 9000); CHECK(k->nst == 2, "%d states", k->nst);
    file_name(f, 'g', (const name *)&k->st[0].seg[0], ""); file_name(g, 'g', (const name *)&k->st[1].seg[0], "");
    { void *a = get(f, &n), *z = get(g, &m); CHECK(a && z, "segments"); put(f, z, m); put(g, a, n); free(a); free(z); }
    r = back(k, 0, N); CHECK(r == -1, "a swapped segment was taken: %d tokens, %s", r, holds(0, N) ? "right" : "with the text of the other conversation");
    reads(k, 2, 9000); r = back(k, 1, N); CHECK(r == -1, "a swapped segment was taken: %d", r);
    glk_close(k, 10); clean();

    // files that are not ours
    k = start(64); keeps(k, 0, N); glk_close(k, 10);
    const char *own[] = {"s-00112233445566778899aabbccddeeff.glc", "g-00112233445566778899aabbccddeeff.glc", "s-10112233445566778899aabbccddeeff.glc", "g-20112233445566778899aabbccddeeff.glc.tmp", "s-notes.glc"};
    put(own[0], "", 0); put(own[1], "", 0); put(own[2], "my notes, not a cache", 21); put(own[3], "abc", 3); put(own[4], "x", 1);
    k = start(64); for (int i = 0; i < 5; i++) CHECK(there(own[i]), "%s was deleted at the start", own[i]);
    file_name(f, 's', &k->st[0].id, ""); void *whole = get(f, &n); put(f, "my notes, not a cache", 21); reads(k, 2, 9000);        // while the server runs
    r = back(k, 0, N); CHECK(r <= 0 && there(f), "a file without the signature was deleted by a search"); CHECK(!k->nst, "it still counts");
    glk_close(k, 10); clean(); CHECK(there(own[4]), "clean took %s", own[4]); drop(own[4]);

    // a state whose header does not agree with itself, then the right one again
    header h; memcpy(&h, whole, sizeof h); h.nseg = 0; h.sum = header_sum(&h);
    { char *w = malloc(n); memcpy(w, whole, n); memcpy(w, &h, sizeof h); put(f, w, n); free(w); }
    k = start(64); put(f, whole, n); reads(k, 2, 9000); r = back(k, 0, N); CHECK(r <= 0, "loaded %d tokens", r); glk_close(k, 10); clean();
    // another version: gone, and never used
    memcpy(&h, whole, sizeof h); h.version = VERSION - 1; h.sum = header_sum(&h); memcpy(whole, &h, sizeof h); put(f, whole, n);
    k = start(64); CHECK(!k->nst && !there(f), "a state of another version"); glk_close(k, 10); clean(); free(whole);

    // a smaller limit at the start
    k = start(64); for (int d = 0; d < 6; d++) { keeps(k, d, N); usleep(2000); } CHECK(k->nst == 6, "%d states", k->nst); glk_close(k, 10);
    const int before = files('s', &b); uint64_t b2; files('g', &b2); const long total = (long)((b + b2) >> 20);
    k = start(total/2); const int after = files('s', &b); files('g', &b2);
    CHECK(b + b2 <= (uint64_t)(total/2) << 20, "%d states before, %d after, %ld MiB for a limit of %ld", before, after, (long)((b + b2) >> 20), total/2);
    r = back(k, 5, N); CHECK(r == N && holds(5, N), "the newest one is lost: %d", r); glk_close(k, 10);

    // files that cannot be deleted still count, and nothing turns for ever
    k = start(64); reads(k, 2, 9000); locked = 1; const uint64_t had = used_bytes(k); const int states = k->nst; k->budget = had/2; alarm(10);
    pthread_mutex_lock(&k->disk); const bool room = make_room(k, 1 << 20); pthread_mutex_unlock(&k->disk);
    CHECK(!room && used_bytes(k) == had && k->nst == states, "%llu bytes counted, %llu on the disk", (unsigned long long)used_bytes(k), (unsigned long long)had);
    locked = 0; pthread_mutex_lock(&k->disk); const bool now_there = make_room(k, 1 << 20); pthread_mutex_unlock(&k->disk);
    files('s', &b); files('g', &b2); CHECK(now_there && b + b2 == used_bytes(k), "once they can be deleted: %llu counted, %llu there", (unsigned long long)used_bytes(k), (unsigned long long)(b + b2));
    glk_close(k, 10); alarm(0); clean();

    // no memory, at each allocation of a start, of a save and of a search
    k = start(8); keeps(k, 0, N); glk_close(k, 10); int tried = 0, fail_at_was;
    for (fail_at = 1; fail_at < 200; fail_at++, tried++) {
        count = 0; k = start(8);
        if (k) { keeps(k, 1, N); reads(k, 2, 9000); r = back(k, 1, N); if (r > 0) CHECK(r == N && holds(1, N), "allocation %d: %d tokens", fail_at, r); glk_close(k, 10); }
        const bool all = count < fail_at; fail_at_was = fail_at; fail_at = 0;             // the first one is still there, and stays the most recent
        k = start(8); if (k) { reads(k, 2, 9000); r = back(k, 0, N); glk_close(k, 10); } CHECK(k && r == N, "allocation %d lost a conversation: %d, %s", fail_at_was, r, last);
        fail_at = fail_at_was; if (all) break;
    }
    fail_at = 0; CHECK(tried > 8 && tried < 199, "%d allocations tried", tried);
    k = start(8); CHECK(k, "start"); if (k) { reads(k, 2, 9000); r = back(k, 0, N); CHECK(r == N && holds(0, N), "after all that: %d, %s", r, last); glk_close(k, 10); }
    clean();

    // a state that cannot be opened, for now: kept, counted, and back once it can
    k = again(NULL, f);
    static const int whys[] = {EMFILE, EACCES, EIO, ENOMEM};
    for (int i = 0; i < 4; i++) {
        shut = "s-"; why = whys[i]; r = back(k, 0, N); shut = NULL;
        CHECK(r == 0 && there(f) && k->nst == 1 && counted(k) == held(), "%s when it is opened: %d, %s, %s", strerror(whys[i]), r, there(f) ? "there" : "deleted", last);
        r = back(k, 0, N); CHECK(r == N && holds(0, N), "the next search: %d, %s", r, last); k = again(k, f);
    }
    torn = "s-"; r = back(k, 0, N); torn = NULL; CHECK(r == 0 && there(f) && counted(k) == held(), "the disk does not read it: %d, %s", r, last); k = again(k, f);
    shut = "g-"; why = EMFILE; r = back(k, 0, N); shut = NULL; CHECK(r <= 0 && there(f) && counted(k) == held(), "its segments cannot be opened: %d, %s", r, last); k = again(k, f);
    torn = "g-"; r = back(k, 0, N); torn = NULL; CHECK(r <= 0 && there(f) && counted(k) == held(), "its segments cannot be read: %d, %s", r, last); k = again(k, f);
    for (int i = 1; i < 9; i++) { count = 0; fail_at = i; r = back(k, 0, N); fail_at = 0; CHECK(r == N || (r <= 0 && there(f)), "no memory for allocation %d of a search: %d, %s", i, r, last); k = again(k, f); }
    r = back(k, 0, N); CHECK(r == N && holds(0, N), "after all that: %d, %s", r, last); glk_close(k, 10);
    // the same at the start of the server: the state is counted, its segments wait for it
    shut = "s-"; why = EMFILE; k = start(64); CHECK(k && there(f) && counted(k) == held(), "at the start: %llu bytes counted, %llu there", (unsigned long long)counted(k), (unsigned long long)held()); shut = NULL;
    reads(k, 2, 9000); r = back(k, 0, N); CHECK(r == N && holds(0, N), "once it can be opened: %d, %s", r, last); k = again(k, f); glk_close(k, 10);
    shut = "g-"; k = start(64); CHECK(k && counted(k) == held(), "segments at the start: %llu bytes counted, %llu there", (unsigned long long)counted(k), (unsigned long long)held()); shut = NULL;
    reads(k, 2, 9000); r = back(k, 0, N); CHECK(r == N && holds(0, N), "once they can be opened: %d, %s", r, last); k = again(k, f);

    // somebody else's file in the place of a state, that we may not read but could delete
    char p[4400]; at(p, f); put(f, "my notes, not a cache", 21); chmod(p, 0); reads(k, 2, 9000);
    r = back(k, 0, N); CHECK(there(f), "a search deleted a file that could not be read"); CHECK(READABLE || counted(k) == held(), "after a search: %llu bytes counted, %llu there", (unsigned long long)counted(k), (unsigned long long)held());
    k->budget = 1; pthread_mutex_lock(&k->disk); make_room(k, 0); pthread_mutex_unlock(&k->disk);
    CHECK(there(f), "to make room, a file that could not be read was deleted"); CHECK(READABLE || counted(k) == held(), "after making room: %llu bytes counted, %llu there", (unsigned long long)counted(k), (unsigned long long)held());
    glk_close(k, 10); k = start(64); CHECK(there(f), "the start deleted it"); CHECK(READABLE || counted(k) == held(), "after a start: %llu bytes counted, %llu there", (unsigned long long)counted(k), (unsigned long long)held());
    chmod(p, 0600); { void *z = get(f, &m); CHECK(m == 21 && !memcmp(z, "my notes, not a cache", 21), "it has changed"); free(z); }
    pthread_mutex_lock(&k->disk); sweep(k); pthread_mutex_unlock(&k->disk); CHECK(there(f) && !counted(k), "it can be read and is not ours: %llu bytes counted", (unsigned long long)counted(k));
    glk_close(k, 10); clean();

    // what a start cannot delete is counted: another version, damaged, unfinished, with nobody to need it
    k = start(64); keeps(k, 0, N); glk_close(k, 10); header h2; char other[4][NAME + 5]; name id2 = {{1}}; n = 300000; uint8_t *mine = malloc(n);
    for (int i = 0; i < 4; i++) { id2.b[1] = (uint8_t)i; file_name(other[i], i == 3 ? 'g' : 's', &id2, i == 2 ? ".tmp" : ""); memset(mine, 7, n); memset(&h2, 0, sizeof h2); memcpy(h2.magic, magic_of(i == 3 ? 'g' : 's'), 8); h2.version = i ? VERSION : 1; h2.done = i != 2; memcpy(mine, &h2, sizeof h2); put(other[i], mine, n); }
    locked = 2; k = start(64); for (int i = 0; i < 4; i++) CHECK(there(other[i]), "%s is gone", other[i]);
    CHECK(counted(k) == held(), "not deleted at the start: %llu bytes counted, %llu there", (unsigned long long)counted(k), (unsigned long long)held());
    locked = 0; pthread_mutex_lock(&k->disk); sweep(k); pthread_mutex_unlock(&k->disk); for (int i = 0; i < 4; i++) CHECK(!there(other[i]), "%s is still there", other[i]);
    reads(k, 2, 9000); r = back(k, 0, N); CHECK(r == N && counted(k) == held(), "the good one: %d, %llu bytes counted, %llu there", r, (unsigned long long)counted(k), (unsigned long long)held());
    // nor what a save leaves when the disk is full
    for (int i = 1; i < 12; i++) {
        k->retry = 0; locked = 2; full = i; keeps(k, 3 + i % 4, N); full = locked = 0;
        CHECK(counted(k) == held(), "a save stopped at write %d: %llu bytes counted, %llu there", i, (unsigned long long)counted(k), (unsigned long long)held());
        pthread_mutex_lock(&k->disk); sweep(k); pthread_mutex_unlock(&k->disk);
    }
    glk_close(k, 10); clean(); free(mine);

    // a segment already on the card, for a state that expects another content under the same name
    k = start(64); keeps(k, 0, N); file_name(f, 's', &k->st[0].id, ""); { uint8_t *w = get(f, &n); header *wh = (header *)(void *)w; link_to *l = (link_to *)(void *)(w + PAGE);
        l[0].sum ^= 1; k->st[0].seg[0].sum ^= 1; wh->meta = sum64(w + PAGE, meta_bytes(wh->n, wh->nseg, wh->nim)); wh->sum = header_sum(wh); put(f, w, n); free(w); }
    glk_touch(k, GLM_SEG, N, 100000); { int low; r = glk_restore(k, doc[0], N + 1, NULL, 0, GLM_SEG, &low); }
    CHECK(r <= GLM_SEG, "the segment on the card has another checksum than the state expects, and is taken: %d tokens, %s", r, last);
    glk_close(k, 10);

    // A and B start with the same segments; B cannot be opened when A goes to make room
    for (int i = 0; i < 2; i++) {                               // at the start under a smaller limit, or for a save
        clean(); k = start(64); keeps(k, 0, N); usleep(2000); { const int more = N + 2000; glk_touch(k, N, more, 100000); glm_prefill(E, doc[0] + N, more - N, N); glk_save(k, doc[0], more, NULL, 0, more - GLM_RING, true); }
        pthread_mutex_lock(&k->mu); while (k->on) pthread_cond_wait(&k->cv, &k->mu); pthread_mutex_unlock(&k->mu);
        CHECK(k->nst == 2 && k->nsg == 2, "%d states, %d segments", k->nst, k->nsg);
        { const int a = k->st[0].n == N ? 0 : 1; file_name(f, 's', &k->st[a].id, ""); file_name(g, 's', &k->st[!a].id, ""); } glk_close(k, 10);
        shut = g; why = EMFILE; k = start(i ? 64 : 2);
        if (i) { pthread_mutex_lock(&k->disk); k->budget = used_bytes(k) + 1000; const bool can = make_room(k, 100000); pthread_mutex_unlock(&k->disk); CHECK(can, "no room though a state can go"); }
        CHECK(!there(f), "the older state is still there"); CHECK(there(g) && files('g', &b) == 2, "%d of the 2 shared segments left", files('g', &b)); CHECK(counted(k) == held(), "%llu bytes counted, %llu there", (unsigned long long)counted(k), (unsigned long long)held());
        shut = NULL; reads(k, 2, 9000); r = back(k, 0, N + 2000); CHECK(r == N + 2000 && holds(0, N + 2000), "the state that could not be opened: %d, %s", r, last);
        glk_close(k, 10);
    }
    // no room even without every state that can go: they stay
    k = again(NULL, f); keeps(k, 1, N); glk_close(k, 10); shut = f; k = start(64); pthread_mutex_lock(&k->disk); k->budget = used_bytes(k); const int nst = k->nst; const bool can = make_room(k, k->budget - 100000); pthread_mutex_unlock(&k->disk);
    CHECK(!can && k->nst == nst && conversations(k) == 1, "a save that cannot fit deleted %d conversations", nst - k->nst); shut = NULL; glk_close(k, 10);

    // nor for a segment that nobody needs and that cannot be deleted: opened, or not
    for (int i = 0; i < 2; i++) {
        k = again(NULL, f); keeps(k, 1, N); file_name(g, 'g', &k->st[0].seg[0].id, ""); size_t m; void *w = get(g, &m); glk_close(k, 10); static const char orphan[] = "g-03000000000000000000000000000000.glc"; put(orphan, w, m); free(w);
        if (i) { shut = orphan; why = EACCES; } else stay = orphan;
        k = start(64); pthread_mutex_lock(&k->disk); sweep(k); const int had = conversations(k); const uint64_t more = used_bytes(k) - m/2; k->budget = used_bytes(k); const bool fits = make_room(k, more); pthread_mutex_unlock(&k->disk);
        CHECK(had == 2 && there(orphan) && counted(k) == held(), "orphan %d: %d conversations, %llu bytes counted, %llu there", i, had, (unsigned long long)counted(k), (unsigned long long)held());
        CHECK(!fits && conversations(k) == had, "orphan %d: a save that cannot fit deleted %d conversations", i, had - conversations(k)); shut = stay = NULL; glk_close(k, 10);
        CHECK(intact(0, N) && intact(1, N) && !there(orphan), "orphan %d: the next start", i);
    }

    // the list of the folder fails after the segments: nothing is deleted, not even what should be
    k = again(NULL, f); keeps(k, 1, N); glk_close(k, 10); static const char junk[] = "g-01000000000000000000000000000000.glc.tmp", junk2[] = "g-02000000000000000000000000000000.glc";
    { char w[5000] = "DS4GLMSG"; put(junk, w, sizeof w); put(junk2, w, sizeof w); }
    const uint64_t all = held(); cut = true; k = start(64); cut = false; CHECK(!k, "opened with half of the list"); if (k) glk_close(k, 10);
    CHECK(held() == all, "%llu bytes before, %llu after", (unsigned long long)all, (unsigned long long)held()); CHECK(strstr(err, strerror(EIO)), "said: %s", err);
    CHECK(intact(0, N) && intact(1, N), "the next start does not have both conversations"); CHECK(!there(junk) && !there(junk2), "the next start keeps the rubbish");

    // a file whose size cannot be had: no cache, nothing deleted, nothing counted for nothing
    static const char *const kinds[] = {"s-", "g-", junk};
    for (int i = 0; i < 3; i++) {
        k = again(NULL, f); keeps(k, 1, N); glk_close(k, 10); { char w[5000] = "DS4GLMSG"; put(junk, w, sizeof w); }
        const uint64_t was = held(); unsized = kinds[i]; k = start(64); unsized = NULL; CHECK(!k, "%s of unknown size: opened, %llu bytes counted of %llu", kinds[i], k ? (unsigned long long)counted(k) : 0ull, (unsigned long long)was); if (k) glk_close(k, 10);
        CHECK(strstr(err, i == 2 ? junk : kinds[i]) && (i == 2 || SORTED || strstr(err, ".glc: ")), "said: %s", err);
        CHECK(held() == was, "%s of unknown size: %llu bytes before, %llu after", kinds[i], (unsigned long long)was, (unsigned long long)held()); CHECK(intact(0, N) && intact(1, N), "the next start does not have both conversations");
    }

    // a file that does not get its name, or gets it and the system says no
    for (int i = 0; i < 4; i++) {
        k = again(NULL, f); unnamed = 1 + i % 2; locked = i < 2 ? 0 : 2; keeps(k, 1, N); unnamed = locked = 0;
        CHECK(counted(k) == held(), "rename %d: %llu bytes counted, %llu there", i, (unsigned long long)counted(k), (unsigned long long)held()); glk_close(k, 10); CHECK(intact(0, N), "rename %d: the other conversation is lost", i);
    }

    // every system call of a start, of a save and of a search fails: once, then from there on
    for (int on = 0; on < 2; on++) {
        k = again(NULL, f); glk_close(k, 10); int calls = 0; sys_name = "none"; alarm(60);
        for (int i = 1; i < 2000; i++, calls++) {
            sys_n = 0; sys_on = on; sys_at = i; k = start(8);
            if (k) { keeps(k, 1, N); reads(k, 2, 9000); r = back(k, 1, N); if (r > 0) CHECK(r == N && holds(1, N), "%s, call %d: %d tokens, wrong ones", sys_name, i, r); }
            const bool done = sys_n < i; sys_at = 0;
            if (k) {
                CHECK(counted(k) >= held(), "%s fails, call %d%s: %llu bytes counted, %llu there", sys_name, i, on ? " and after" : "", (unsigned long long)counted(k), (unsigned long long)held());
                pthread_mutex_lock(&k->disk); sweep(k); pthread_mutex_unlock(&k->disk); CHECK(counted(k) == held(), "%s fails, call %d%s, then all is well: %llu bytes counted, %llu there", sys_name, i, on ? " and after" : "", (unsigned long long)counted(k), (unsigned long long)held());
                glk_close(k, 10);
            } else CHECK(err[0], "%s fails, call %d: no cache and no reason", sys_name, i);
            k = start(8); r = -9; if (k) { reads(k, 2, 9000); r = back(k, 0, N); glk_close(k, 10); } CHECK(r == N && holds(0, N), "%s fails, call %d%s: the other conversation is lost, %d", sys_name, i, on ? " and after" : "", r);
            if (r != N) { k = again(NULL, f); glk_close(k, 10); }
            hollow(); if (done) break;
        }
        alarm(0); printf("system calls that fail %s: %d\n", on ? "from there on" : "one by one", calls); CHECK(calls > 60 && calls < 1000, "%d", calls);
    }

    // the folder: only names of the cache are deleted
    put("x-garde", "keep", 4); clean(); CHECK(there("x-garde") && !held(), "clean: x-garde %s, %llu bytes of the cache left", there("x-garde") ? "kept" : "deleted", (unsigned long long)held());
    drop("x-garde"); drop("lock"); at(p, ""); if (rmdir(p) || rmdir(dir)) { CHECK(0, "the folder %s is not empty: %s", dir, strerror(errno)); }
    glm_close(E); printf(bad ? "glimmer store: %d failures\n" : "glimmer store: ok\n", bad); return bad != 0;
}
