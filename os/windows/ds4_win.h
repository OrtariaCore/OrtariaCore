/* What the engine asks of a Unix system, for Windows.  Included first in every file of the Windows build (-include, /FI), never on
 * Linux: the sources stay the ones of Linux.  The headers that Windows does not have (unistd.h, pthread.h, sys/mman.h ...) are in
 * include/ and come back here.  The work is done in ds4_win.c, the only file that knows windows.h.
 * Three differences are taken care of everywhere: `long` has 32 bits, so off_t is a type of ours with 64; paths and the environment are
 * UTF-8; every file is binary.  Descriptors of files and sockets are ours (from DS4_WIN_FD on), those of the C library stay its own.
 * Macros with arguments and not functions: the C library of Microsoft already declares some of these names, and its import library has them. */
#ifndef DS4_WIN_H
#define DS4_WIN_H
#ifndef _WIN32
#error "os/windows is for the Windows build only"
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _CRT_NONSTDC_NO_WARNINGS
#define _CRT_NONSTDC_NO_WARNINGS
#endif
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#ifndef _CRT_DECLARE_NONSTDC_NAMES
#define _CRT_DECLARE_NONSTDC_NAMES 1     /* strdup, O_CREAT, S_IFMT ... whatever the standard asked for */
#endif
/* The standard headers go first: the names below must not change theirs. */
#ifdef __cplusplus
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>
#endif
/* The headers of the card too: they have functions called open(), read() or remove() of their own. */
#if defined(__CUDACC__) || defined(__CUDA__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cub/block/block_radix_sort.cuh>
#elif defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#ifndef DS4_ROCM_OWN_PRODUCTS
#include <hipblas/hipblas.h>
#endif
#include <hipcub/hipcub.hpp>
#endif
#include <sys/types.h>
#include <sys/stat.h>
#include <direct.h>
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <limits.h>
#include <malloc.h>
#include <math.h>
#include <process.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __MINGW32__
#include <sys/time.h>
#include <strings.h>
#include <unistd.h>
#endif
/* Words that the headers of Windows take for themselves, when one of the above brings them in. */
#ifndef DS4_WIN_INSIDE
#undef near
#undef far
#undef small
#undef interface
#undef min
#undef max
#undef s_addr
#endif
/* cl.exe, the compiler that nvcc wants: what the .cu files take from gcc. */
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#include <immintrin.h>
#define __builtin_ia32_pause() _mm_pause()
#define __sync_synchronize()   _mm_mfence()
#define __ATOMIC_RELAXED 0
#define __ATOMIC_ACQUIRE 2
#define __ATOMIC_RELEASE 3
#ifdef __cplusplus
template <class T> static inline T ds4_win_load(const T *p) { const T v = *(const volatile T *)p; _ReadWriteBarrier(); return v; }      /* x86: a plain read is enough */
#define __atomic_load_n(p, how) ds4_win_load(p)
#endif
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* What gcc and clang ask of their own library, which link.exe does not bring: "avx2", "fma", "bmi2", "f16c", usable under this Windows. */
int ds4_win_cpu_has(const char *what);
#ifndef DS4_WIN_INSIDE
#define __builtin_cpu_supports(what) ds4_win_cpu_has(what)
#endif

/* ---- types ---- */
typedef long long ds4_off_t;
#undef off_t
#define off_t ds4_off_t
#if !defined(_SSIZE_T_DEFINED) && !defined(_SSIZE_T_)
#define _SSIZE_T_DEFINED
typedef long long ssize_t;
#endif
typedef unsigned ds4_mode_t;
#undef mode_t
#define mode_t ds4_mode_t
#ifndef __MINGW32__
typedef int pid_t;
typedef unsigned short ushort;       /* glibc has them, and the kernels use them */
typedef unsigned int uint;
typedef unsigned long ulong;
#endif
typedef unsigned uid_t;
#ifndef SSIZE_MAX
#define SSIZE_MAX INTPTR_MAX
#endif
struct ds4_win_timeval { long tv_sec, tv_usec; };

/* ---- files ---- */
#define DS4_WIN_FD 0x10000           /* our descriptors, files and sockets, begin here */
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif
#ifndef O_RDONLY
#define O_RDONLY 0
#define O_WRONLY 1
#define O_RDWR   2
#define O_APPEND 8
#define O_CREAT  0x100
#define O_TRUNC  0x200
#define O_EXCL   0x400
#endif
#undef O_ACCMODE
#define O_ACCMODE   3
#define O_DIRECTORY 0x01000000
#define O_DIRECT    0x02000000
#define O_CLOEXEC   0x04000000       /* always: nothing of ours is inherited */
#define O_NOFOLLOW  0x08000000
#define O_NONBLOCK  0x10000000
#define AT_FDCWD (-100)
#define AT_SYMLINK_NOFOLLOW 0x100
#define F_GETFD 1
#define F_SETFD 2
#define F_GETFL 3
#define F_SETFL 4
#define FD_CLOEXEC 1
#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
#undef F_OK
#undef R_OK
#undef W_OK
#undef X_OK
#define F_OK 0
#define X_OK 1
#define W_OK 2
#define R_OK 4
#undef S_ISREG
#undef S_ISDIR
#undef S_ISLNK
#define S_ISREG(m) (((m) & 0170000) == 0100000)
#define S_ISDIR(m) (((m) & 0170000) == 0040000)
#define S_ISLNK(m) (((m) & 0170000) == 0120000)
struct ds4_win_stat { uint64_t st_dev, st_ino; ds4_mode_t st_mode; uid_t st_uid; long long st_size, st_mtime, st_ctime, st_atime; struct timespec st_mtim; unsigned st_nlink; long st_blksize; };
#define UTIME_NOW  0x3fffffffl
#define UTIME_OMIT 0x3ffffffel
int ds4_win_futimens(int fd, const struct timespec t[2]);
struct statvfs { unsigned long long f_bavail, f_bfree, f_blocks, f_frsize, f_bsize; };
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
#define POSIX_FADV_NOREUSE 5
int     ds4_win_open(const char *path, int flags, ...);
int     ds4_win_openat(int dir, const char *path, int flags, ...);
int     ds4_win_close(int fd);
int     ds4_win_dup(int fd);
ssize_t ds4_win_read(int fd, void *to, size_t n);
ssize_t ds4_win_write(int fd, const void *from, size_t n);
ssize_t ds4_win_pread(int fd, void *to, size_t n, ds4_off_t at);
ssize_t ds4_win_pwrite(int fd, const void *from, size_t n, ds4_off_t at);
ds4_off_t ds4_win_lseek(int fd, ds4_off_t at, int from);
int     ds4_win_ftruncate(int fd, ds4_off_t n);
int     ds4_win_fsync(int fd);
int     ds4_win_flock(int fd, int how);
int     ds4_win_fcntl(int fd, int what, ...);
int     ds4_win_isatty(int fd);
int     ds4_win_stat(const char *path, struct ds4_win_stat *s);
int     ds4_win_lstat(const char *path, struct ds4_win_stat *s);
int     ds4_win_fstat(int fd, struct ds4_win_stat *s);
int     ds4_win_fstatat(int dir, const char *path, struct ds4_win_stat *s, int flags);
int     ds4_win_statvfs(const char *path, struct statvfs *v);
int     ds4_win_fstatvfs(int fd, struct statvfs *v);
int     ds4_win_unlink(const char *path);
int     ds4_win_remove(const char *path);
int     ds4_win_unlinkat(int dir, const char *path, int flags);
int     ds4_win_rename(const char *from, const char *to);
int     ds4_win_renameat(int d0, const char *from, int d1, const char *to);
int     ds4_win_mkdir(const char *path);
int     ds4_win_rmdir(const char *path);
int     ds4_win_chdir(const char *path);
char   *ds4_win_getcwd(char *to, size_t n);
int     ds4_win_access(const char *path, int how);
char   *ds4_win_realpath(const char *path, char *to);
int     ds4_win_mkstemp(char *model);
char   *ds4_win_mkdtemp(char *model);
FILE   *ds4_win_fopen(const char *path, const char *how);
FILE   *ds4_win_fdopen(int fd, const char *how);          /* takes fd over, as Unix does */
FILE   *ds4_win_fmemopen(void *at, size_t n, const char *how);
int     ds4_win_fclose(FILE *f);
int     ds4_win_dprintf(int fd, const char *how, ...);
int     ds4_win_direct_twin(int fd);                      /* another descriptor on that file, past the cache of Windows; -1 */

/* ---- folders ---- */
struct ds4_win_dirent { uint64_t d_ino; unsigned char d_type; char d_name[1040]; };
typedef struct ds4_win_dir DS4_WIN_DIR;
#define DT_UNKNOWN 0
#define DT_DIR 4
#define DT_REG 8
DS4_WIN_DIR *ds4_win_opendir(const char *path);
DS4_WIN_DIR *ds4_win_fdopendir(int fd);
struct ds4_win_dirent *ds4_win_readdir(DS4_WIN_DIR *d);
int ds4_win_closedir(DS4_WIN_DIR *d);

/* ---- memory ---- */
#define PROT_NONE  0
#define PROT_READ  1
#define PROT_WRITE 2
#define MAP_SHARED    1
#define MAP_PRIVATE   2
#define MAP_FIXED     0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_POPULATE  0x8000
#define MAP_NORESERVE 0x4000
#define MAP_FAILED ((void *)-1)
#define MADV_NORMAL     0
#define MADV_RANDOM     1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED   3
#define MADV_DONTNEED   4
#define MADV_HUGEPAGE   14
#define MADV_NOHUGEPAGE 15
#define POSIX_MADV_NORMAL     MADV_NORMAL
#define POSIX_MADV_RANDOM     MADV_RANDOM
#define POSIX_MADV_SEQUENTIAL MADV_SEQUENTIAL
#define POSIX_MADV_WILLNEED   MADV_WILLNEED
#define POSIX_MADV_DONTNEED   MADV_DONTNEED
#define _SC_PAGESIZE         1
#define _SC_NPROCESSORS_ONLN 2
#define _SC_PHYS_PAGES       3
#define _SC_AVPHYS_PAGES     4
#define DS4_WIN_MAP_STEP 65536       /* a file can be mapped at multiples of this only */
void *ds4_win_mmap(void *at, size_t n, int prot, int flags, int fd, ds4_off_t from);
int   ds4_win_munmap(void *at, size_t n);
int   ds4_win_madvise(void *at, size_t n, int how);
int   ds4_win_mlock(const void *at, size_t n);
int   ds4_win_munlock(const void *at, size_t n);
long  ds4_win_sysconf(int what);
/* RAM: free in the machine (what can still be promised when the page file is small), all of it; what DS4_WIN_RAM_CAP_MIB leaves to
 * this process, UINT64_MAX without it; what this process holds of its own. */
uint64_t ds4_win_memory_free(void);
uint64_t ds4_win_memory_all(void);
uint64_t ds4_win_memory_cap_left(void);
uint64_t ds4_win_memory_own(void);
/* RAM that a card may read by itself (pinned): Windows gives a part of the memory only.  DS4_WIN_PIN_MAX_MIB; by default half of the
 * RAM, SUPPOSED from what is known of WDDM and never measured here. */
#define DS4_WIN_CARD 1               /* the .cu files take ds4_win_gpu.h */
uint64_t ds4_win_pin_limit(void);
/* What is left of it, `bytes` at most, and the return of it: see ds4_win_gpu.h. */
uint64_t ds4_win_pin_take(uint64_t bytes);
void     ds4_win_pin_give(uint64_t bytes);
uint64_t ds4_win_pin_used(void);
void    *ds4_win_pages(uint64_t bytes);
void     ds4_win_pages_free(void *p);

/* ---- time, the environment, strings ---- */
#undef CLOCK_REALTIME
#undef CLOCK_MONOTONIC
#define CLOCK_REALTIME  0
#define CLOCK_MONOTONIC 1
int ds4_win_clock_gettime(int which, struct timespec *t);
int ds4_win_gettimeofday(struct ds4_win_timeval *t, void *none);
int ds4_win_nanosleep(const struct timespec *t, struct timespec *left);
int ds4_win_usleep(unsigned long long us);
struct tm *ds4_win_localtime_r(const time_t *t, struct tm *to);
struct tm *ds4_win_gmtime_r(const time_t *t, struct tm *to);
char *ds4_win_getenv(const char *name);
int   ds4_win_setenv(const char *name, const char *value, int over);
int   ds4_win_unsetenv(const char *name);
int   ds4_win_getpid(void);
void *ds4_win_memmem(const void *in, size_t n, const void *what, size_t k);
char *ds4_win_strndup(const char *s, size_t n);
char *ds4_win_strcasestr(const char *s, const char *what);
ssize_t ds4_win_getline(char **line, size_t *cap, FILE *f);

/* ---- random numbers ---- */
ssize_t ds4_win_getrandom(void *to, size_t n, unsigned flags);

/* ---- stopping ----  Ctrl-C is SIGINT; closing the window, the end of the session and the event Local\ds4-stop-<pid> are SIGTERM. */
#ifndef SIGPIPE
#define SIGPIPE 13
#endif
#ifndef SIGHUP
#define SIGHUP 1
#endif
typedef int ds4_win_sigset;
struct ds4_win_sigaction { void (*sa_handler)(int); ds4_win_sigset sa_mask; int sa_flags; };
int ds4_win_sigaction(int sig, const struct ds4_win_sigaction *now, struct ds4_win_sigaction *was);
#define SA_RESTART 0
int ds4_win_ask_stop(int pid);                             /* sets that event: another program asks this one to end */

/* ---- threads ---- the C++ of mingw stands on the pthread.h of mingw: it keeps it */
#if !(defined(__MINGW32__) && defined(__cplusplus))
#define pthread_create ds4_win_pthread_create
#define pthread_join ds4_win_pthread_join
#define pthread_detach ds4_win_pthread_detach
#define pthread_self ds4_win_pthread_self
#define pthread_equal ds4_win_pthread_equal
#define pthread_once ds4_win_pthread_once
#define pthread_mutex_init ds4_win_pthread_mutex_init
#define pthread_mutex_destroy ds4_win_pthread_mutex_destroy
#define pthread_mutex_lock ds4_win_pthread_mutex_lock
#define pthread_mutex_trylock ds4_win_pthread_mutex_trylock
#define pthread_mutex_timedlock ds4_win_pthread_mutex_timedlock
#define pthread_mutex_unlock ds4_win_pthread_mutex_unlock
#define pthread_cond_init ds4_win_pthread_cond_init
#define pthread_cond_destroy ds4_win_pthread_cond_destroy
#define pthread_cond_wait ds4_win_pthread_cond_wait
#define pthread_cond_timedwait ds4_win_pthread_cond_timedwait
#define pthread_cond_signal ds4_win_pthread_cond_signal
#define pthread_cond_broadcast ds4_win_pthread_cond_broadcast
typedef struct ds4_win_thread *pthread_t;
typedef struct { void *lock; volatile long owner; long depth, again; } pthread_mutex_t;      /* a slim lock; `again`: recursive */
typedef struct { void *cv; } pthread_cond_t;
typedef struct { volatile long state; } pthread_once_t;
typedef struct { int again; } pthread_mutexattr_t;
typedef struct { int detached; size_t stack; } pthread_attr_t;
typedef int pthread_condattr_t;
#define PTHREAD_MUTEX_INITIALIZER {0, 0, 0, 0}
#define PTHREAD_COND_INITIALIZER {0}
#define PTHREAD_ONCE_INIT {0}
#define PTHREAD_MUTEX_NORMAL 0
#define PTHREAD_MUTEX_RECURSIVE 1
#define PTHREAD_CREATE_JOINABLE 0
#define PTHREAD_CREATE_DETACHED 1
int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*go)(void *), void *arg);
int pthread_join(pthread_t t, void **result);
int pthread_detach(pthread_t t);
pthread_t pthread_self(void);
int pthread_equal(pthread_t a, pthread_t b);
int pthread_once(pthread_once_t *o, void (*go)(void));
int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a);
int pthread_mutex_destroy(pthread_mutex_t *m);
int pthread_mutex_lock(pthread_mutex_t *m);
int pthread_mutex_trylock(pthread_mutex_t *m);
int pthread_mutex_timedlock(pthread_mutex_t *m, const struct timespec *until);
int pthread_mutex_unlock(pthread_mutex_t *m);
int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a);
int pthread_cond_destroy(pthread_cond_t *c);
int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m);
int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *until);
int pthread_cond_signal(pthread_cond_t *c);
int pthread_cond_broadcast(pthread_cond_t *c);
static inline int pthread_mutexattr_init(pthread_mutexattr_t *a) { a->again = 0; return 0; }
static inline int pthread_mutexattr_settype(pthread_mutexattr_t *a, int kind) { a->again = kind; return 0; }
static inline int pthread_mutexattr_destroy(pthread_mutexattr_t *a) { (void)a; return 0; }
static inline int pthread_attr_init(pthread_attr_t *a) { a->detached = 0; a->stack = 0; return 0; }
static inline int pthread_attr_setdetachstate(pthread_attr_t *a, int d) { a->detached = d; return 0; }
static inline int pthread_attr_setstacksize(pthread_attr_t *a, size_t n) { a->stack = n; return 0; }
static inline int pthread_attr_destroy(pthread_attr_t *a) { (void)a; return 0; }
#endif

/* ---- sockets ----  the numbers and the shapes are those of Winsock */
#ifndef DS4_WIN_INSIDE
typedef int socklen_t;
typedef unsigned short sa_family_t;
typedef unsigned short in_port_t;
typedef unsigned in_addr_t;
struct ds4_win_sockaddr { unsigned short sa_family; char sa_data[14]; };
struct ds4_win_sockaddr_storage { unsigned short ss_family; char pad[6]; long long align; char more[112]; };
struct ds4_win_in_addr { unsigned s_addr; };
struct ds4_win_in6_addr { unsigned char s6_addr[16]; };
struct ds4_win_sockaddr_in { unsigned short sin_family, sin_port; struct ds4_win_in_addr sin_addr; char sin_zero[8]; };
struct ds4_win_sockaddr_in6 { unsigned short sin6_family, sin6_port; unsigned sin6_flowinfo; struct ds4_win_in6_addr sin6_addr; unsigned sin6_scope_id; };
struct ds4_win_addrinfo { int ai_flags, ai_family, ai_socktype, ai_protocol; size_t ai_addrlen; char *ai_canonname; struct ds4_win_sockaddr *ai_addr; struct ds4_win_addrinfo *ai_next; };
#define sockaddr ds4_win_sockaddr
#define sockaddr_storage ds4_win_sockaddr_storage
#define sockaddr_in ds4_win_sockaddr_in
#define sockaddr_in6 ds4_win_sockaddr_in6
#define in_addr ds4_win_in_addr
#define in6_addr ds4_win_in6_addr
#define addrinfo ds4_win_addrinfo
struct pollfd { int fd; short events, revents; };
#define AF_UNSPEC 0
#define AF_UNIX 1
#define AF_INET 2
#define AF_INET6 23
#define SOCK_STREAM 1
#define SOCK_DGRAM 2
#define SOL_SOCKET 0xffff
#define SO_REUSEADDR 0x0004
#define SO_KEEPALIVE 0x0008
#define SO_SNDBUF 0x1001
#define SO_RCVBUF 0x1002
#define SO_SNDTIMEO 0x1005
#define SO_RCVTIMEO 0x1006
#define SO_ERROR 0x1007
#define IPPROTO_IP 0
#define IPPROTO_TCP 6
#define IPPROTO_IPV6 41
#define IPV6_V6ONLY 27
#define TCP_NODELAY 1
#define INADDR_ANY 0u
#define INADDR_LOOPBACK 0x7f000001u
#define INET_ADDRSTRLEN 22
#define INET6_ADDRSTRLEN 65
#define MSG_PEEK 2
#define SHUT_RD 0
#define SHUT_WR 1
#define SHUT_RDWR 2
#define AI_PASSIVE 1
#define AI_NUMERICHOST 4
#define AI_NUMERICSERV 8
#define POLLIN  0x0100
#define POLLOUT 0x0010
#define POLLERR 0x0001
#define POLLHUP 0x0002
#define POLLNVAL 0x0004
typedef unsigned long nfds_t;
int ds4_win_socket(int family, int type, int protocol);
int ds4_win_socketpair(int family, int type, int protocol, int to[2]);      /* by a connection of the machine to itself */
int ds4_win_bind(int fd, const struct ds4_win_sockaddr *a, socklen_t n);
int ds4_win_listen(int fd, int wait);
int ds4_win_accept(int fd, struct ds4_win_sockaddr *a, socklen_t *n);
int ds4_win_connect(int fd, const struct ds4_win_sockaddr *a, socklen_t n);
int ds4_win_getsockname(int fd, struct ds4_win_sockaddr *a, socklen_t *n);
int ds4_win_setsockopt(int fd, int level, int what, const void *value, socklen_t n);
int ds4_win_getsockopt(int fd, int level, int what, void *value, socklen_t *n);
int ds4_win_shutdown(int fd, int how);
ssize_t ds4_win_send(int fd, const void *from, size_t n, int flags);
ssize_t ds4_win_recv(int fd, void *to, size_t n, int flags);
int ds4_win_poll(struct pollfd *p, nfds_t n, int ms);
int ds4_win_getaddrinfo(const char *host, const char *port, const struct ds4_win_addrinfo *hint, struct ds4_win_addrinfo **to);
void ds4_win_freeaddrinfo(struct ds4_win_addrinfo *a);
const char *ds4_win_gai_strerror(int e);
int ds4_win_inet_pton(int family, const char *text, void *to);
const char *ds4_win_inet_ntop(int family, const void *a, char *to, socklen_t n);
static inline unsigned short ds4_win_swap16(unsigned short v) { return (unsigned short)(v >> 8 | v << 8); }
static inline unsigned ds4_win_swap32(unsigned v) { return v >> 24 | (v >> 8 & 0xff00u) | (v << 8 & 0xff0000u) | v << 24; }
#define htons(v) ds4_win_swap16(v)
#define ntohs(v) ds4_win_swap16(v)
#define htonl(v) ds4_win_swap32(v)
#define ntohl(v) ds4_win_swap32(v)
#define socket(...)      ds4_win_socket(__VA_ARGS__)
#define socketpair(...)  ds4_win_socketpair(__VA_ARGS__)
#define bind(...)        ds4_win_bind(__VA_ARGS__)
#define listen(...)      ds4_win_listen(__VA_ARGS__)
#define accept(...)      ds4_win_accept(__VA_ARGS__)
#define accept4(f, a, n, how) ds4_win_accept(f, a, n)
#define connect(...)     ds4_win_connect(__VA_ARGS__)
#define getsockname(...) ds4_win_getsockname(__VA_ARGS__)
#define setsockopt(...)  ds4_win_setsockopt(__VA_ARGS__)
#define getsockopt(...)  ds4_win_getsockopt(__VA_ARGS__)
#define shutdown(...)    ds4_win_shutdown(__VA_ARGS__)
#define send(...)        ds4_win_send(__VA_ARGS__)
#define recv(...)        ds4_win_recv(__VA_ARGS__)
#define poll(...)        ds4_win_poll(__VA_ARGS__)
#define getaddrinfo(...) ds4_win_getaddrinfo(__VA_ARGS__)
#define freeaddrinfo(...) ds4_win_freeaddrinfo(__VA_ARGS__)
#define gai_strerror(...) ds4_win_gai_strerror(__VA_ARGS__)
#define inet_pton(...)   ds4_win_inet_pton(__VA_ARGS__)
#define inet_ntop(...)   ds4_win_inet_ntop(__VA_ARGS__)
#endif
#define SOCK_CLOEXEC 0
#define SOCK_NONBLOCK 0
#define MSG_NOSIGNAL 0               /* never a signal here */
#define MSG_MORE 0
#define MSG_DONTWAIT 0x10000000      /* ours: looked at before the read */

/* ---- io_uring, as far as cuda/qwen4/ngram.cpp uses it: ds4_win_uring.c ---- */
long long ds4_win_syscall(long nr, ...);
void *ds4_win_uring_map(int ring, long long at);
void  ds4_win_uring_free(void *ring);
int   ds4_win_uring_maps(void);                            /* for the tests: mappings not given back, and rings not closed (closes them if `shut`) */
int   ds4_win_uring_open(int shut);

/* ---- the start of a program ----  Its main() gets UTF-8 arguments, a console that shows UTF-8, and the network. */
void ds4_win_begin(void);

#ifndef DS4_WIN_INSIDE
#include "ds4_win_names.h"
#endif
#ifdef __cplusplus
}
#endif
#endif
