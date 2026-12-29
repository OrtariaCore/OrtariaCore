/* What the engine asks of the system, written with the names of Unix: on Linux the kernel answers, on Windows os/windows.  The same checks
 * on both, so that a difference shows.  No card, no model.  A few MiB on the disk (the big file has a hole of 5 GiB).
 *   test_os [folder]          in the folder of temporary files by default */
#ifndef _WIN32
#define _GNU_SOURCE
#endif
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include "../ds4_linux_memory.h"

#define GIB (1ull << 30)
static int failed;
static void check(bool good, const char *what) { printf("%-78s %s\n", what, good ? "ok" : "FAILED"); failed += !good; if (!good) printf("    errno %d: %s\n", errno, strerror(errno)); fflush(stdout); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec / 1e9; }
static char top[1024];
static const char *in(const char *name) { static char s[4][2048]; static int k; k = (k + 1) % 4; snprintf(s[k], sizeof s[k], "%s/%s", top, name); return s[k]; }

/* ---- files ---- */
typedef struct { int fd, me, bad; } reader;
static uint64_t mark(uint64_t at) { return (at + 1) * 0x9E3779B97F4A7C15ull; }
static void *read_marks(void *p) {
    reader *r = p;
    for (uint64_t i = (uint64_t)r->me; i < 640; i += 16) { const uint64_t at = i * 8 * (1 << 20) + 5 * (i % 7); uint64_t v = 0; r->bad += pread(r->fd, &v, 8, (off_t)at) != 8 || v != mark(at); }
    return NULL;
}
static void files(void) {
    /* 5 GiB with a mark every 8 MiB: anything that keeps an offset in 32 bits is wrong */
    const char *big = in("gros fichier é.bin");
    int fd = open(big, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644), bad = 0;
    check(fd >= 0, "a file with an accent and spaces in its name");
    check(!ftruncate(fd, (off_t)(5 * GIB + 777)), "5 GiB, with a hole");
    for (uint64_t i = 0; i < 640; i++) { const uint64_t at = i * 8 * (1 << 20) + 5 * (i % 7), v = mark(at); bad += pwrite(fd, &v, 8, (off_t)at) != 8; }
    check(!bad, "written at places past 4 GiB");
    struct stat s; check(!fstat(fd, &s) && (uint64_t)s.st_size == 5 * GIB + 777 && S_ISREG(s.st_mode), "its size");
    check(lseek(fd, 0, SEEK_END) == (off_t)(5 * GIB + 777) && lseek(fd, (off_t)(4 * GIB + 3), SEEK_SET) == (off_t)(4 * GIB + 3) && lseek(fd, 2, SEEK_CUR) == (off_t)(4 * GIB + 5), "lseek past 4 GiB");
    pthread_t th[16]; reader r[16]; bad = 0;
    for (int i = 0; i < 16; i++) { r[i] = (reader){fd, i, 0}; if (pthread_create(&th[i], NULL, read_marks, &r[i])) bad++; }
    for (int i = 0; i < 16; i++) { pthread_join(th[i], NULL); bad += r[i].bad; }
    check(!bad, "read by 16 threads through one descriptor");
    char tail[16]; check(pread(fd, tail, 16, (off_t)(5 * GIB + 770)) == 7 && pread(fd, tail, 16, (off_t)(5 * GIB + 777)) == 0, "a read across the end is short, after it is empty");

    uint8_t *m = mmap(NULL, 5 * GIB + 777, PROT_READ, MAP_SHARED, fd, 0); bad = 0;
    for (uint64_t i = 0; m != MAP_FAILED && i < 640; i++) { const uint64_t at = i * 8 * (1 << 20) + 5 * (i % 7); uint64_t v; memcpy(&v, m + at, 8); bad += v != mark(at); }
    check(m != MAP_FAILED && !bad, "mapped whole");
    (void)posix_madvise(m, 1 << 20, POSIX_MADV_WILLNEED);
    check(!munmap(m, 5 * GIB + 777), "given back");
    /* two pieces of files side by side in one reservation, as the shards of Qwen4 */
    const size_t step = 65536, one = 3 * step - 100, two = 5000;
    uint8_t *all = mmap(NULL, 4 * step, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    int fd2 = open(in("deux"), O_RDWR | O_CREAT | O_TRUNC, 0644); uint8_t fill[5000]; memset(fill, 7, sizeof fill);
    bool ok = all != MAP_FAILED && fd2 >= 0 && write(fd2, fill, sizeof fill) == (ssize_t)sizeof fill;
    ok = ok && mmap(all, one, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd, 0) == all && mmap(all + 3 * step, two, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd2, 0) == all + 3 * step;
    uint64_t v = 0; if (ok) memcpy(&v, all, 8);
    check(ok && v == mark(0) && all[3 * step] == 7 && all[3 * step + two - 1] == 7, "two files mapped side by side in one reserved range");
    check(!munmap(all, 4 * step), "given back at once");
    close(fd2);
    /* a map from the middle of a file, on a page of 4 KiB */
    m = mmap(NULL, 8192, PROT_READ, MAP_SHARED, fd, (off_t)(4 * GIB)); memcpy(&v, m == MAP_FAILED ? (uint8_t *)&failed : m + 5 * (512 % 7), m == MAP_FAILED ? 4 : 8);
    check(m != MAP_FAILED && v == mark(4 * GIB + 5 * (512 % 7)), "mapped from 4 GiB on"); if (m != MAP_FAILED) munmap(m, 8192);

    /* past the cache of the system */
#ifdef O_DIRECT
    char self[64]; snprintf(self, sizeof self, "/proc/self/fd/%d", fd);
    const int d = open(self, O_RDONLY | O_DIRECT); void *page = mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (d < 0 && errno == EINVAL) puts("(this file system has no direct reads)");
    else { const ssize_t n = pread(d, page, 4096, (off_t)(4 * GIB)); memcpy(&v, (uint8_t *)page + 5 * (512 % 7), 8); check(n == 4096 && v == mark(4 * GIB + 5 * (512 % 7)), "a direct read past 4 GiB"); close(d); }
    munmap(page, 65536);
#endif
    FILE *f = fopen(big, "rb"); v = 0;
    check(f && !fseeko(f, (off_t)(4 * GIB + 5 * (512 % 7)), SEEK_SET) && fread(&v, 8, 1, f) == 1 && v == mark(4 * GIB + 5 * (512 % 7)) && ftello(f) == (off_t)(4 * GIB + 5 * (512 % 7) + 8), "fseeko and ftello past 4 GiB");
    if (f) fclose(f);
    check(!unlink(big), "removed while it is open"); check(access(big, F_OK) && errno == ENOENT, "and gone"); v = 0;
    check(pread(fd, &v, 8, 0) == 8 && v == mark(0), "but still read by who has it"); close(fd);
    check(open(big, O_RDONLY) == -1 && errno == ENOENT, "ENOENT for a file that is not there");
    check(close(fd) == -1 && errno == EBADF, "EBADF for a descriptor that is closed");

    /* bytes as they are, 10 and 13 and 26 too */
    const char odd[] = "a\r\nb\n\x1a\0c"; char back[32] = ""; f = fopen(in("octets"), "w"); if (f) { fwrite(odd, 1, sizeof odd, f); fclose(f); }
    fd = open(in("octets"), O_RDONLY); check(read(fd, back, sizeof back) == (ssize_t)sizeof odd && !memcmp(odd, back, sizeof odd), "bytes unchanged by fopen(\"w\")"); close(fd);
    f = fopen(in("octets"), "r"); check(f && fread(back, 1, sizeof back, f) == sizeof odd && !memcmp(odd, back, sizeof odd), "nor by fopen(\"r\")"); if (f) fclose(f);
    fd = open(in("ajout"), O_WRONLY | O_CREAT | O_APPEND, 0644); int fdb = open(in("ajout"), O_WRONLY | O_APPEND); bad = write(fd, "un", 2) != 2; bad += write(fdb, "deux", 4) != 4; bad += write(fd, "trois", 5) != 5; close(fd); close(fdb);
    fd = open(in("ajout"), O_RDONLY); check(!bad && read(fd, back, sizeof back) == 11 && !memcmp(back, "undeuxtrois", 11), "O_APPEND from two descriptors"); close(fd);
    check(open(in("ajout"), O_RDWR | O_CREAT | O_EXCL, 0644) == -1 && errno == EEXIST, "O_EXCL refuses a file that is there");

    /* a file takes the place of another at once, even while somebody reads the old one: the cache of conversations does that */
    fd = open(in("nouveau"), O_WRONLY | O_CREAT, 0644); bad = write(fd, "nouveau", 7) != 7 || fsync(fd); close(fd); fd = open(in("ajout"), O_RDONLY);
    check(!bad && !rename(in("nouveau"), in("ajout")), "renamed over a file that is open"); memset(back, 0, sizeof back);
    check(pread(fd, back, 20, 0) == 11, "the reader keeps the old one"); close(fd);
    fd = open(in("ajout"), O_RDONLY); check(read(fd, back, 20) == 7 && !memcmp(back, "nouveau", 7), "the next one gets the new one");
    const struct timespec t2[2] = {{0, UTIME_OMIT}, {1700000000, 123456700}};
    check(!futimens(fd, t2) && !fstat(fd, &s) && s.st_mtim.tv_sec == 1700000000 && s.st_mtim.tv_nsec == 123456700, "its date, set through a descriptor for reading"); close(fd);

    /* folders, long names */
    char deep[2048]; snprintf(deep, sizeof deep, "%s", in("dossier"));
    ok = !mkdir(deep, 0755) && mkdir(deep, 0755) == -1 && errno == EEXIST;
    for (int i = 0; ok && i < 9; i++) { snprintf(deep + strlen(deep), sizeof deep - strlen(deep), "/%.40s", "un nom assez long pour depasser la limite"); ok = !mkdir(deep, 0755); }
    char leaf[2100]; snprintf(leaf, sizeof leaf, "%s/f", deep);
    fd = ok ? open(leaf, O_RDWR | O_CREAT, 0644) : -1; check(ok && fd >= 0 && strlen(leaf) > 300 && !stat(leaf, &s), "a path longer than 260 characters"); if (fd >= 0) close(fd);
    unlink(leaf); while (strlen(deep) > strlen(top)) { if (rmdir(deep)) break; *strrchr(deep, '/') = 0; } check(strlen(deep) == strlen(top), "folders removed");
    const char *names[] = {"été.txt", "日本.txt", "octets", "ajout", "deux"}; int seen = 0;
    close(open(in(names[0]), O_WRONLY | O_CREAT, 0644)); close(open(in(names[1]), O_WRONLY | O_CREAT, 0644));
    DIR *dir = opendir(top); struct dirent *e; while (dir && (e = readdir(dir))) for (int i = 0; i < 5; i++) seen += !strcmp(e->d_name, names[i]); if (dir) closedir(dir);
    check(seen == 5, "the names of a folder, accents and Japanese");
    int dfd = open(top, O_RDONLY | O_DIRECTORY); fd = openat(dfd, "octets", O_RDONLY); check(dfd >= 0 && fd >= 0 && !fstatat(dfd, "octets", &s, 0) && !renameat(dfd, "deux", dfd, "trois") && !unlinkat(dfd, "trois", 0), "openat, fstatat, renameat, unlinkat"); close(fd);
    check(!fsync(dfd), "fsync of a folder"); close(dfd);
    for (int i = 0; i < 4; i++) unlink(in(names[i]));
    struct statvfs vfs; check(!statvfs(top, &vfs) && (uint64_t)vfs.f_bavail * vfs.f_frsize > 1u << 20, "free space of the disk");
    char full[4096]; check(realpath(top, full) && strlen(full) > 3, "realpath");
}

/* ---- locks ---- */
static void *want_lock(void *p) { const int fd = open(p, O_RDWR); const double t = now(); static double waited; if (flock(fd, LOCK_EX)) waited = -1; else waited = now() - t; close(fd); return &waited; }
static void locks(void) {
    char name[2048]; snprintf(name, sizeof name, "%s", in("verrou"));
    const int a = open(name, O_RDWR | O_CREAT, 0600), b = open(name, O_RDWR); char c = 'x';
    check(!flock(a, LOCK_EX | LOCK_NB), "a lock is taken"); check(flock(b, LOCK_EX | LOCK_NB) == -1 && errno == EWOULDBLOCK, "refused to another");
    check(write(a, "123", 3) == 3 && pread(b, &c, 1, 0) == 1 && c == '1', "what is locked can be read by the other (who holds it)");
    pthread_t th; void *w = NULL; pthread_create(&th, NULL, want_lock, name); usleep(200000); flock(a, LOCK_UN); pthread_join(th, &w); check(*(double *)w > 0.1 && *(double *)w < 5, "who waits gets it when it is let go");
    check(!flock(a, LOCK_EX | LOCK_NB) && !close(a) && !flock(b, LOCK_EX | LOCK_NB), "closing lets it go"); close(b); unlink(name);
}

/* ---- threads ---- */
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv = PTHREAD_COND_INITIALIZER; static int turn; static long sum; static pthread_once_t once = PTHREAD_ONCE_INIT; static int firsts;
static __thread int mine;
static void first(void) { usleep(20000); firsts++; }
static void *player(void *p) {
    const int me = (int)(intptr_t)p; pthread_once(&once, first); if (firsts != 1) return (void *)1; mine = me;
    for (int i = 0; i < 2000; i++) { pthread_mutex_lock(&mu); while (turn % 4 != me) pthread_cond_wait(&cv, &mu); turn++; sum += me; pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mu); }
    return (void *)(intptr_t)(mine != me);
}
static void threads(void) {
    pthread_t th[4]; int bad = 0; void *r;
    for (int i = 0; i < 4; i++) bad += pthread_create(&th[i], NULL, player, (void *)(intptr_t)i) != 0;
    for (int i = 0; i < 4; i++) { pthread_join(th[i], &r); bad += r != NULL; }
    check(!bad && turn == 8000 && sum == 12000, "4 threads in turn, 8000 times");
    struct timespec t; clock_gettime(CLOCK_REALTIME, &t); t.tv_nsec += 100000000; if (t.tv_nsec >= 1000000000) { t.tv_nsec -= 1000000000; t.tv_sec++; }
    const double a = now(); pthread_mutex_lock(&mu); int e; while (!(e = pthread_cond_timedwait(&cv, &mu, &t))) {} pthread_mutex_unlock(&mu); const double d = now() - a;
    check(e == ETIMEDOUT && d > 0.09 && d < 1, "a wait of 100 ms ends in time");
    pthread_mutexattr_t at; pthread_mutex_t again; pthread_mutexattr_init(&at); pthread_mutexattr_settype(&at, PTHREAD_MUTEX_RECURSIVE); pthread_mutex_init(&again, &at);
    check(!pthread_mutex_lock(&again) && !pthread_mutex_lock(&again) && !pthread_mutex_unlock(&again) && !pthread_mutex_unlock(&again) && !pthread_mutex_trylock(&again), "a recursive lock"); pthread_mutex_unlock(&again);
}

/* ---- network ---- */
static uint8_t body[3 << 20];
static void *serve(void *p) {
    const int c = accept(*(int *)p, NULL, NULL); static uint8_t got[sizeof body]; size_t n = 0; ssize_t k;
    while ((k = recv(c, got + n, sizeof got - n, 0)) > 0) n += (size_t)k;
    const bool ok = n == sizeof body && !memcmp(got, body, n); const char *say = ok ? "bien" : "mal"; send(c, say, strlen(say), MSG_NOSIGNAL); close(c); return NULL;
}
static volatile int woke;
static void *stuck(void *p) { const int c = accept(*(int *)p, NULL, NULL); woke = c < 0; return NULL; }
static void network(void) {
    for (size_t i = 0; i < sizeof body; i++) body[i] = (uint8_t)(i * 31 >> 3);
    int l = socket(AF_INET, SOCK_STREAM, 0), on = 1; setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); socklen_t n = sizeof a;
    check(l >= 0 && !bind(l, (struct sockaddr *)&a, sizeof a) && !listen(l, 8) && !getsockname(l, (struct sockaddr *)&a, &n) && a.sin_port, "a port of this machine");
    int l2 = socket(AF_INET, SOCK_STREAM, 0); setsockopt(l2, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on); check(bind(l2, (struct sockaddr *)&a, sizeof a) == -1 && errno == EADDRINUSE, "refused to a second server"); close(l2);
    pthread_t th; pthread_create(&th, NULL, serve, &l);
    int c = socket(AF_INET, SOCK_STREAM, 0); check(!connect(c, (struct sockaddr *)&a, sizeof a), "a connection"); setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
    size_t s = 0; ssize_t k; while (s < sizeof body && (k = send(c, body + s, sizeof body - s, MSG_NOSIGNAL)) > 0) s += (size_t)k; shutdown(c, SHUT_WR);
    char say[8] = ""; struct pollfd pf = {.fd = c, .events = POLLIN}; const int ready = poll(&pf, 1, 20000); k = read(c, say, sizeof say - 1); check(ready == 1 && pf.revents & POLLIN && k == 4 && !strcmp(say, "bien"), "3 MiB there, an answer back"); check(read(c, say, 1) == 0, "then the end"); pthread_join(th, NULL); close(c);
    /* a wait with a limit */
    c = socket(AF_INET, SOCK_STREAM, 0); (void)connect(c, (struct sockaddr *)&a, sizeof a); struct timeval tv = {0, 200000}; setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    double t = now(); k = recv(c, say, 1, 0); t = now() - t; check(k == -1 && (errno == EAGAIN || errno == EWOULDBLOCK) && t > 0.15 && t < 5, "a read gives up after 200 ms");
    t = now(); check(recv(c, say, 1, MSG_DONTWAIT) == -1 && (errno == EAGAIN || errno == EWOULDBLOCK) && now() - t < 0.15, "a read that does not wait"); pf = (struct pollfd){.fd = c, .events = POLLIN}; check(poll(&pf, 1, 50) == 0, "poll with nothing to read"); close(c);
    c = accept(l, NULL, NULL); close(c);
    /* how the server stops: it closes its port under the thread that waits on it */
    pthread_create(&th, NULL, stuck, &l); usleep(100000); shutdown(l, SHUT_RDWR); close(l); pthread_join(th, NULL); check(woke, "a server that waits is woken by the closing of its port");
    int p[2]; char x = 0; check(!socketpair(AF_UNIX, SOCK_STREAM, 0, p) && send(p[0], "k", 1, 0) == 1 && recv(p[1], &x, 1, 0) == 1 && x == 'k', "a pair of sockets"); close(p[0]); usleep(50000); check(recv(p[1], &x, 1, 0) == 0, "one closed, the other sees the end"); close(p[1]);
    struct in_addr four; char text[64]; check(inet_pton(AF_INET, "192.168.1.20", &four) == 1 && inet_ntop(AF_INET, &four, text, sizeof text) && !strcmp(text, "192.168.1.20"), "addresses in text");
}

/* ---- the rest ---- */
static void others(void) {
    uint8_t r[64] = {0}, q[64] = {0}; const int fd = open("/dev/urandom", O_RDONLY); check(getrandom(r, 64, 0) == 64 && read(fd, q, 64) == 64 && memcmp(r, q, 64), "random numbers"); close(fd);
    struct timespec w; clock_gettime(CLOCK_REALTIME, &w); check(w.tv_sec > 1700000000 && llabs((long long)w.tv_sec - (long long)time(NULL)) < 2, "the time of day"); double t = now(); usleep(30000); t = now() - t; check(t > 0.029 && t < 0.5, "a sleep of 30 ms");
    setenv("DS4_EPREUVE", "été", 1); check(getenv("DS4_EPREUVE") && !strcmp(getenv("DS4_EPREUVE"), "été"), "an accent in a value of the environment"); unsetenv("DS4_EPREUVE"); check(!getenv("DS4_EPREUVE"), "and taken out");
    uint64_t free_now = 0; const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE); const double all = (double)pages * (double)page; const bool ok = ds4_linux_nonmovable_memory(&free_now);
    printf("RAM: %.0f MiB free of %.0f, %ld processors\n", (double)free_now / 1048576, all / 1048576, sysconf(_SC_NPROCESSORS_ONLN)); check(ok && free_now > 64u << 20 && (double)free_now <= all && page == 4096 && sysconf(_SC_NPROCESSORS_ONLN) > 0, "memory of the machine");
    const uint64_t before = ds4_linux_own_memory(); const size_t n = 200u << 20; uint8_t *m = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0); if (m != MAP_FAILED) for (size_t i = 0; i < n; i += 4096) m[i] = 1; const uint64_t after = ds4_linux_own_memory();
    printf("own: %.0f MiB, %.0f after 200 more\n", (double)before / 1048576, (double)after / 1048576);
    check(after - before > 190u << 20 && after - before < 260u << 20, "200 MiB more of its own memory");
#ifdef _WIN32
    setenv("DS4_WIN_RAM_CAP_MIB", "1000", 1); const uint64_t left = ds4_linux_cgroup_room(); check(left < 1000ull << 20, "MEMCAP is counted"); setenv("DS4_WIN_RAM_CAP_MIB", "0", 1); check(ds4_linux_cgroup_room() == UINT64_MAX, "0: no limit"); unsetenv("DS4_WIN_RAM_CAP_MIB");
    printf("RAM that may be pinned, SUPPOSED: %.0f MiB\n", (double)ds4_win_pin_limit() / 1048576);
#endif
    munmap(m, n);
#ifdef __MINGW32__                                       /* the same answers as gcc's own library */
#undef __builtin_cpu_supports
    __builtin_cpu_init();
    check(ds4_win_cpu_has("avx2") == !!__builtin_cpu_supports("avx2") && ds4_win_cpu_has("fma") == !!__builtin_cpu_supports("fma") && ds4_win_cpu_has("bmi2") == !!__builtin_cpu_supports("bmi2") && ds4_win_cpu_has("f16c") == !!__builtin_cpu_supports("f16c"), "what the processor can do");
#endif
    char *line = NULL; size_t cap = 0; FILE *f = fmemopen((void *)"un\ndeux\nfin", 11, "r"); int lines = 0; while (f && getline(&line, &cap, f) > 0) lines++; check(lines == 3, "fmemopen, getline"); if (f) fclose(f); free(line);
}
static volatile sig_atomic_t told; static void on_stop(int s) { told = s; }

int main(int argc, char **argv) {
    snprintf(top, sizeof top, "%s/essai-é-XXXXXX", argc > 1 ? argv[1] : getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    if (!mkdtemp(top)) { perror(top); return 1; }
    files(); locks(); threads(); network(); others();
    struct sigaction s; memset(&s, 0, sizeof s); s.sa_handler = on_stop; sigaction(SIGTERM, &s, NULL); sigaction(SIGINT, &s, NULL);
#ifdef _WIN32
    ds4_win_ask_stop(getpid());
#else
    kill(getpid(), SIGTERM);
#endif
    for (int i = 0; i < 100 && !told; i++) usleep(20000);
    check(told == SIGTERM, "asked to stop from outside, the handler runs");
    check(!rmdir(top), "nothing left behind");
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
