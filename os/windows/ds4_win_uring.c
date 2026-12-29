/* The rows of the n-gram table, read from the disk of Windows: what cuda/qwen4/ngram.cpp asks of io_uring, done with overlapped reads
 * and a completion port, every read of a token in flight at once.  That file is the one of Linux, to the letter: it sends its reads
 * through a ring of entries, asks the kernel to take them (enter) and finds the answers in another ring.  Here `enter` is a function.
 * The reads go past the cache of Windows, which serves few of them at once when it does not have the pages: 4096 bytes, or 8192 when
 * the row is across two pages, into a buffer of ours, then the row to its place.  DS4_WIN_NGRAM_CACHED=1: through the cache.
 * One thread at a time, as in ngram.cpp.  No thread of a kernel here: IORING_SETUP_SQPOLL is refused, and the caller does without. */
#define DS4_WIN_INSIDE 1
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <windows.h>
#include "ds4_win_inside.h"
#include "include/linux/io_uring.h"

enum { MOST = 256, PAGE = 4096, ROOM = 2 * PAGE };
typedef struct { OVERLAPPED o; uint64_t user; uint8_t *to; uint32_t len, skip; } flight;
typedef struct { uint32_t head, tail, mask, flags; } ends;
typedef struct {
    ends *sq, *cq; uint32_t *array; struct io_uring_sqe *sqe; struct io_uring_cqe *cqe;
    uint32_t n, away; HANDLE port, file; int fd; HANDLE of; bool direct;
    flight f[MOST]; uint32_t free_at[MOST], n_free; uint8_t *room;
} ring;

static void answer(ring *r, uint64_t user, int32_t res) {
    const uint32_t t = r->cq->tail;
    r->cqe[t & r->cq->mask] = (struct io_uring_cqe){.user_data = user, .res = res};
    __atomic_store_n(&r->cq->tail, t + 1, __ATOMIC_RELEASE);
}
static void landed(ring *r, flight *f, DWORD got) {
    uint32_t n = got > f->skip ? got - f->skip : 0;
    if (n > f->len) n = f->len;
    if (r->direct) memcpy(f->to, r->room + (size_t)(f - r->f) * ROOM + f->skip, n);
    r->away--; r->free_at[r->n_free++] = (uint32_t)(f - r->f);
    answer(r, f->user, (int32_t)n);                                     /* short, or 0 for an error: the caller reads that one the plain way */
}
/* Takes the answers that are there; waits for the first when `wait` */
static bool collect(ring *r, bool wait) {
    OVERLAPPED_ENTRY e[64]; ULONG n = 0;
    while (r->away) {
        if (!GetQueuedCompletionStatusEx(r->port, e, 64, &n, wait ? INFINITE : 0, FALSE)) return GetLastError() == WAIT_TIMEOUT;
        for (ULONG i = 0; i < n; i++) landed(r, (flight *)e[i].lpOverlapped, e[i].Internal ? 0 : e[i].dwNumberOfBytesTransferred);
        if (n < 64) break;
        wait = false;
    }
    return true;
}
static bool file_of(ring *r, int fd) {
    const ds4_win_file *f = ds4_win_entry(fd);
    if (!f || f->kind != DS4_WIN_FILE) { errno = EBADF; return false; }
    if (r->file && r->fd == fd && r->of == f->h) return true;
    while (r->away) if (!collect(r, true)) return false;
    if (r->file) CloseHandle(r->file);
    r->file = NULL;
    const char *const cached = ds4_win_getenv("DS4_WIN_NGRAM_CACHED");
    r->direct = !(cached && !strcmp(cached, "1"));
    HANDLE h = r->direct ? ds4_win_reopen(f->h, FILE_FLAG_NO_BUFFERING) : INVALID_HANDLE_VALUE;
    if (h == INVALID_HANDLE_VALUE) { r->direct = false; h = ds4_win_reopen(f->h, FILE_FLAG_RANDOM_ACCESS); }
    if (h == INVALID_HANDLE_VALUE || !CreateIoCompletionPort(h, r->port, 0, 0)) { ds4_win_error(GetLastError()); if (h != INVALID_HANDLE_VALUE) CloseHandle(h); return false; }
    r->file = h; r->fd = fd; r->of = f->h;
    return true;
}
static bool leave(ring *r, const struct io_uring_sqe *s) {
    if (s->opcode != IORING_OP_READ || !file_of(r, s->fd)) return false;
    while (!r->n_free) if (!collect(r, true)) return false;
    flight *f = &r->f[r->free_at[--r->n_free]];
    const uint32_t skip = r->direct ? (uint32_t)(s->off % PAGE) : 0; const uint64_t at = s->off - skip;
    if (skip + s->len > ROOM) { r->n_free++; errno = EINVAL; return false; }
    memset(&f->o, 0, sizeof f->o); f->o.Offset = (DWORD)at; f->o.OffsetHigh = (DWORD)(at >> 32);
    f->user = s->user_data; f->to = (uint8_t *)(uintptr_t)s->addr; f->len = s->len; f->skip = skip;
    r->away++;
    /* done at once or not, the port says it */
    if (!ReadFile(r->file, r->direct ? r->room + (size_t)(f - r->f) * ROOM : f->to, r->direct ? (skip + s->len + PAGE - 1) / PAGE * PAGE : s->len, NULL, &f->o) &&
        GetLastError() != ERROR_IO_PENDING) landed(r, f, 0);
    return true;
}
static long long enter(int fd, unsigned submit, unsigned wait) {
    const ds4_win_file *e = ds4_win_entry(fd);
    if (!e || e->kind != DS4_WIN_RING) { errno = EBADF; return -1; }
    ring *r = e->ring; unsigned done = 0;
    while (done < submit && r->sq->head != __atomic_load_n(&r->sq->tail, __ATOMIC_ACQUIRE)) {
        if (!leave(r, &r->sqe[r->array[r->sq->head & r->sq->mask]])) { if (done) return done; return -1; }
        r->sq->head++; done++;
    }
    while (wait && r->cq->tail - __atomic_load_n(&r->cq->head, __ATOMIC_ACQUIRE) < wait && r->away) if (!collect(r, true)) { ds4_win_error(GetLastError()); return -1; }
    return done;
}
static long long setup(unsigned n, struct io_uring_params *p) {
    if (!n || n > MOST || n & (n - 1) || p->flags) { errno = EINVAL; return -1; }
    ring *r = calloc(1, sizeof *r);
    if (!r) { errno = ENOMEM; return -1; }
    r->n = n; r->fd = -1;
    r->sq = calloc(1, sizeof *r->sq + n * sizeof(uint32_t)); r->cq = calloc(1, sizeof *r->cq + 2 * n * sizeof(struct io_uring_cqe)); r->sqe = calloc(n, sizeof *r->sqe);
    r->room = VirtualAlloc(NULL, MOST * ROOM, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    r->port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, NULL, 0, 1);
    for (uint32_t i = 0; i < MOST; i++) r->free_at[r->n_free++] = MOST - 1 - i;
    const int fd = r->sq && r->cq && r->sqe && r->room && r->port ? ds4_win_new(DS4_WIN_RING, NULL, 0, 0) : (errno = ENOMEM, -1);
    if (fd < 0) { ds4_win_uring_free(r); return -1; }
    r->array = (uint32_t *)(r->sq + 1); r->cqe = (struct io_uring_cqe *)(r->cq + 1);
    r->sq->mask = n - 1; r->cq->mask = 2 * n - 1;
    ds4_win_entry(fd)->ring = r;
    p->sq_entries = n; p->cq_entries = 2 * n; p->features = 0;
    p->sq_off = (struct ds4_win_sq_offsets){offsetof(ends, head), offsetof(ends, tail), offsetof(ends, mask), offsetof(ends, flags), sizeof(ends)};
    p->cq_off = (struct ds4_win_cq_offsets){offsetof(ends, head), offsetof(ends, tail), offsetof(ends, mask), sizeof(ends)};
    return fd;
}
/* What was mapped stays until munmap(), even if the descriptor is closed first. */
static struct { void *at; bool gone; } maps[64];
static SRWLOCK maps_lock = SRWLOCK_INIT;
static void *mapped(void *p) {
    AcquireSRWLockExclusive(&maps_lock);
    int i = 0; while (i < 64 && maps[i].at) i++;
    if (i < 64) { maps[i].at = p; maps[i].gone = false; } else { p = (void *)-1; errno = ENOMEM; }
    ReleaseSRWLockExclusive(&maps_lock);
    return p;
}
static void let_go(void *p) {
    AcquireSRWLockExclusive(&maps_lock);
    for (int i = 0; p && i < 64; i++) if (maps[i].at == p) { maps[i].gone = true; p = NULL; }
    ReleaseSRWLockExclusive(&maps_lock);
    free(p);
}
bool ds4_win_uring_unmap(void *p) {
    bool ours = false, gone = false;
    AcquireSRWLockExclusive(&maps_lock);
    for (int i = 0; p && i < 64 && !ours; i++) if (maps[i].at == p) { ours = true; gone = maps[i].gone; maps[i].at = NULL; }
    ReleaseSRWLockExclusive(&maps_lock);
    if (gone) free(p);
    return ours;
}
int ds4_win_uring_maps(void) { int n = 0; for (int i = 0; i < 64; i++) n += maps[i].at != NULL; return n; }
void *ds4_win_uring_map(int fd, long long at) {
    const ds4_win_file *e = ds4_win_entry(fd);
    if (!e || e->kind != DS4_WIN_RING) { errno = EBADF; return (void *)-1; }
    ring *r = e->ring;
    return mapped(at == IORING_OFF_SQ_RING ? (void *)r->sq : at == IORING_OFF_CQ_RING ? (void *)r->cq : (void *)r->sqe);
}
void ds4_win_uring_free(void *p) {
    ring *r = p;
    if (!r) return;
    if (r->file) { CancelIoEx(r->file, NULL); while (r->away && collect(r, true)) {} CloseHandle(r->file); }
    if (r->port) CloseHandle(r->port);
    if (r->room) VirtualFree(r->room, 0, MEM_RELEASE);
    let_go(r->sq); let_go(r->cq); let_go(r->sqe); free(r);
}
long long ds4_win_syscall(long nr, ...) {
    va_list a; long long r;
    va_start(a, nr);
    if (nr == 425) { const unsigned n = va_arg(a, unsigned); r = setup(n, va_arg(a, struct io_uring_params *)); }
    else if (nr == 426) { const int fd = va_arg(a, int); const unsigned submit = va_arg(a, unsigned), wait = va_arg(a, unsigned); r = enter(fd, submit, wait); }
    else { errno = ENOSYS; r = -1; }
    va_end(a);
    return r;
}
