// See ds4_glimmer_store.h.
//
// The global layers are cut in segments of GLM_SEG positions, one file each, written once and shared by all the
// states that start with them: g-<id>.glc.  A state holds the rest: s-<id>.glc = header, segment names, tokens, images,
// the rings of the local layers and of the draft, the end of the global layers.  A file gets its name once it is whole
// and on the disk.  Every block has a checksum, and both kinds carry the fingerprint of the weights.
#include "ds4_glimmer_store.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#define VERSION   2                                             // 2: a state holds the checksum of each segment
#define PAGE      4096
#define KEEP_FREE (50ull << 30)                                 // bytes always left on the disk
#define LOADERS   4
#define PARTS     (GLM_RING/GLM_RING_PART + 1)                  // blocks of a state: pieces of the rings, end of the global layers
#define NAME      (2 + 32 + 4)

typedef struct { uint8_t b[16]; } name;
typedef struct { name id; uint64_t sum; } link_to;              // a segment as a state knows it: a valid file under the wrong name is refused
typedef struct {
    char magic[8]; uint32_t version, done; uint64_t weights[2], vision[2];
    int32_t n, low, nseg, nim, from; uint32_t pad;              // state: tokens, lowest ring position, segments, images; segment: first position
    uint64_t bytes, meta, part[PARTS], sum;                     // whole file, checksums of the tables, of the blocks, of this header
} header;
typedef struct { int32_t at, cols, rows; uint8_t print[32]; } image_rec;
_Static_assert(sizeof(header) <= PAGE && sizeof(image_rec) == 44 && sizeof(link_to) == 24, "file layout");

typedef struct { name id; int n, low, nseg, nim; link_to *seg; uint64_t bytes; int64_t used;
    bool stuck, tmp, unread, skip; } state;                     // stuck: given up, but the file could not be deleted; tmp: unfinished; unread: it could not be read yet; skip: nor in this search
typedef struct { name id; uint64_t bytes; bool ref, tmp, hold, drop; } segment;    // hold: it was there at the start, a state that cannot be read yet may need it; drop: damaged

struct glk {
    glm_engine *e; glm_io *io[LOADERS]; int ctx, dir, lockfd; uint64_t budget, weights[2], vision[2]; size_t gb, rb;
    void (*say)(const char *, ...);
    pthread_t th; pthread_cond_t cv; pthread_mutex_t disk, mu;  // disk is taken first
    // under disk
    state *st; int nst; segment *sg; int nsg;                   // what is on the disk
    const link_to *job; int njob;                                // segments of the save in progress
    // under mu
    link_to *live; int nlive;                                   // segments that hold the live cache as it is
    int saved, saved_low;                                       // the same for a state
    bool told, blind;                                           // under disk: a file that cannot be deleted was reported; some states cannot be read
    bool on, stop, cancel, copying, copied;                     // copied: only the disk is still at work
    bool secret;                                                // the live conversation is not written
    int *tok, n, low, nim, ring, glob, floor;                   // the save in progress, next positions to copy, lowest one written since
    glk_image im[64];
    double retry;
};

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec*1e3 + (double)t.tv_nsec*1e-6; }
static uint64_t sum64(const void *p, size_t n) {
    const uint64_t K = 0x9FB21C651E98DF25ull; uint64_t h[4] = {n, ~n, K, 1}; const uint8_t *s = p;
    for (; n >= 32; n -= 32, s += 32) {
        uint64_t w[4]; memcpy(w, s, 32);
        for (int i = 0; i < 4; i++) { h[i] = (h[i] ^ w[i])*K; h[i] ^= h[i] >> 29; }
    }
    uint64_t w[4] = {0}; memcpy(w, s, n);
    for (int i = 0; i < 4; i++) { h[i] = (h[i] ^ w[i])*K; h[i] ^= h[i] >> 29; }
    for (int i = 1; i < 4; i++) { h[0] = (h[0] ^ h[i])*K; h[0] ^= h[0] >> 32; }
    return h[0];
}
static bool rw(int fd, void *p, size_t n, off_t at, bool put) {
    for (uint8_t *b = p; n; ) {
        const ssize_t k = put ? pwrite(fd, b, n, at) : pread(fd, b, n, at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { if (!k) errno = put ? EIO : ENODATA; return false; }                 // ENODATA: the file is too short
        b += k; n -= (size_t)k; at += k;
    }
    return true;
}

// ---- files --------------------------------------------------------------------------------------
static bool same(const name *a, const name *b) { return !memcmp(a, b, sizeof *a); }
static void file_name(char out[NAME + 5], char kind, const name *id, const char *end) {
    out[0] = kind; out[1] = '-';
    for (int i = 0; i < 16; i++) snprintf(out + 2 + 2*i, 3, "%02x", id->b[i]);
    snprintf(out + 34, 9, ".glc%s", end);
}
// kind, id and whether it is unfinished, or 0 for a name this cache does not give
static char parse_name(const char *s, name *id, bool *tmp) {
    if ((s[0] != 's' && s[0] != 'g') || s[1] != '-' || strspn(s + 2, "0123456789abcdef") != 32 || strncmp(s + 34, ".glc", 4)) return 0;
    if (!(*tmp = !strcmp(s + 38, ".tmp")) && s[38]) return 0;
    for (int i = 0; i < 16; i++) { unsigned v; sscanf(s + 2 + 2*i, "%2x", &v); id->b[i] = (uint8_t)v; }
    return s[0];
}
static const char *magic_of(char kind) { return kind == 's' ? "DS4GLMST" : "DS4GLMSG"; }
static uint64_t header_sum(const header *h) { return sum64(h, offsetof(header, sum)); }
// What reading a file gave.  LATER: no memory, no descriptor, a disk or a card that does not answer: it says nothing about
// the file, which stays.
enum { LATER = -1, DAMAGED, GOOD };
static int got(bool ok) { return ok ? GOOD : errno == ENODATA ? DAMAGED : LATER; }
static int open_error(void) { return errno == ENOENT || errno == ELOOP ? DAMAGED : LATER; }
static int read_header(int fd, char kind, header *h) {
    struct stat b; if (fstat(fd, &b)) return LATER;
    if (!S_ISREG(b.st_mode) || b.st_size < (off_t)sizeof *h) return DAMAGED;
    const int r = got(rw(fd, h, sizeof *h, 0, false)); if (r != GOOD) return r;
    return !memcmp(h->magic, magic_of(kind), 8) && h->version == VERSION && h->done && h->sum == header_sum(h) && h->bytes == (uint64_t)b.st_size;
}
static void new_header(const glk *k, header *h, char kind) {
    memset(h, 0, sizeof *h); memcpy(h->magic, magic_of(kind), 8); h->version = VERSION;
    memcpy(h->weights, k->weights, 16);
}
static size_t seg_bytes(const glk *k) { return PAGE + GLM_SEG*k->gb; }
static size_t meta_bytes(int n, int nseg, int nim) { return (size_t)nseg*sizeof(link_to) + (size_t)n*4 + (size_t)nim*sizeof(image_rec); }
static size_t data_at(int n, int nseg, int nim) { return PAGE + ((meta_bytes(n, nseg, nim) + PAGE - 1) & ~(size_t)(PAGE - 1)); }
static size_t state_bytes(const glk *k, int n, int low, int nseg, int nim) {
    return data_at(n, nseg, nim) + (size_t)(n - low)*k->rb + (size_t)(n - nseg*GLM_SEG)*k->gb;
}
static bool state_sane(const glk *k, const header *h) {
    return h->n >= 1 && h->low >= 0 && h->low < h->n && h->n - h->low <= GLM_RING && (!h->low || h->n - h->low >= GLM_WINDOW) &&
        h->nseg == h->n/GLM_SEG && h->nim >= 0 && h->nim <= 64 && h->bytes == state_bytes(k, h->n, h->low, h->nseg, h->nim);
}

// Whose file has this name.  OURS: *fd reads it.  UNKNOWN: its signature cannot be read, for now or for ever; b has its size,
// or no mode when that cannot be had either.
enum { NOT_OURS, OURS, UNKNOWN };
static int whose(const glk *k, char kind, const char *f, int *fd, struct stat *b) {
    memset(b, 0, sizeof *b); *fd = openat(k->dir, f, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (*fd < 0) {
        const int e = errno; if (e == ENOENT || e == ELOOP) return NOT_OURS;
        const bool seen = !fstatat(k->dir, f, b, AT_SYMLINK_NOFOLLOW); if (seen ? !S_ISREG(b->st_mode) : errno == ENOENT) return NOT_OURS;
        errno = e; return UNKNOWN;
    }
    char m[8]; int r = fstat(*fd, b) ? (b->st_mode = 0, UNKNOWN) : S_ISREG(b->st_mode) ? OURS : NOT_OURS;
    if (r == OURS) { const int g = got(rw(*fd, m, 8, 0, false)); r = g == LATER ? UNKNOWN : g == GOOD && !memcmp(m, magic_of(kind), 8) ? OURS : NOT_OURS; }
    if (r != OURS) { const int e = errno; close(*fd); *fd = -1; errno = e; }
    return r;
}
static bool still_there(glk *k, const char *f, const char *what) {
    if (!k->told) { k->told = true; k->say("cannot %s %s: %s; it stays, and its size counts", what, f, strerror(errno)); }
    return false;
}
// The only place that deletes: the file that was looked at, or made, and not another one that took its name since.  False:
// it is still there, and still takes its room.
static bool erase(glk *k, const char *f, const struct stat *was) {
    struct stat b; if (fstatat(k->dir, f, &b, AT_SYMLINK_NOFOLLOW)) return errno == ENOENT || still_there(k, f, "delete");
    if (b.st_dev != was->st_dev || b.st_ino != was->st_ino || !unlinkat(k->dir, f, 0) || errno == ENOENT) return true;
    return still_there(k, f, "delete");
}
// Deletes a file of this cache.  False: it stays and counts, for the bytes it has now.  Without the signature it is somebody
// else's: it stays, and no longer counts.  When the signature cannot be read nobody knows: it stays and counts.
static bool discard(glk *k, char kind, const name *id, bool tmp, uint64_t *bytes) {
    char f[NAME + 5]; file_name(f, kind, id, tmp ? ".tmp" : ""); struct stat b; int fd; const int who = whose(k, kind, f, &fd, &b);
    if (who == NOT_OURS) return true;
    if (b.st_mode) *bytes = (uint64_t)b.st_size;
    if (who == UNKNOWN) return still_there(k, f, "read");
    const bool gone = erase(k, f, &b); close(fd); return gone;
}
// A state file, from its name in s.  GOOD: s has all of it.  NOBODY: not a file of this cache.  UNSIZED: as LATER, and s does
// not have its size.  foreign: of another version.
enum { NOBODY = -2, UNSIZED = -3 };
static int read_state(const glk *k, state *s, bool *foreign) {
    char f[NAME + 5]; file_name(f, 's', &s->id, ""); struct stat b; int fd; const int who = whose(k, 's', f, &fd, &b);
    if (who == NOT_OURS) return NOBODY;
    if (b.st_mode) s->bytes = (uint64_t)b.st_size;
    if (who == UNKNOWN) return b.st_mode ? LATER : UNSIZED;
    header h = {.version = VERSION}; int r = read_header(fd, 's', &h); *foreign = r == DAMAGED && h.version != VERSION;
    if (r == GOOD && (h.n < 1 || h.nseg != h.n/GLM_SEG || h.low < 0 || h.low >= h.n || h.nim < 0 || h.nim > 64 || h.bytes < data_at(h.n, h.nseg, h.nim))) r = DAMAGED;
    if (r == GOOD) {
        link_to *seg = malloc((size_t)h.nseg*sizeof *seg + 1);
        r = seg ? got(rw(fd, seg, (size_t)h.nseg*sizeof *seg, PAGE, false)) : LATER;
        if (r == GOOD) *s = (state){.id = s->id, .n = h.n, .low = h.low, .nseg = h.nseg, .nim = h.nim, .seg = seg, .bytes = h.bytes, .used = (int64_t)b.st_mtim.tv_sec*1000000000 + b.st_mtim.tv_nsec};
        else free(seg);
    }
    close(fd); return r;
}
static void drop_state(glk *k, int i) {
    state *s = &k->st[i]; if (!discard(k, 's', &s->id, s->tmp, &s->bytes)) { s->stuck = true; return; }
    free(k->st[i].seg); k->st[i] = k->st[--k->nst];
}
// Tries again the states that could not be read.  True: some still cannot, and may need segments that nobody else does.
static bool read_again(glk *k) {
    bool blind = false, foreign;
    for (int i = k->nst - 1; i >= 0; i--) {
        state *s = &k->st[i]; if (!s->unread) continue;
        const int r = read_state(k, s, &foreign);               // GOOD: no longer unread
        if (r == LATER || r == UNSIZED) blind = true; else if (r == DAMAGED) { s->unread = false; drop_state(k, i); } else if (r == NOBODY) k->st[i] = k->st[--k->nst];
    }
    return blind;
}
// Deletes the segments that neither a state nor the live conversation needs.  Nobody knows which ones a state that cannot be
// read needs: until it can, all those that were there at the start stay, whatever becomes of the other states.
static void sweep(glk *k) {
    const bool blind = k->blind = read_again(k);
    for (int i = k->nst - 1; i >= 0; i--) if (k->st[i].stuck) drop_state(k, i);            // perhaps now
    for (int i = 0; i < k->nsg; i++) k->sg[i].ref = false;
    pthread_mutex_lock(&k->mu);
    for (int j = -2; j < k->nst; j++) {
        if (j >= 0 && k->st[j].stuck) continue;
        const link_to *s = j == -2 ? k->job : j < 0 ? k->live : k->st[j].seg; const int n = j == -2 ? k->njob : j < 0 ? k->nlive : k->st[j].nseg;
        for (int a = 0; a < n; a++) for (int i = 0; i < k->nsg; i++) if (same(&k->sg[i].id, &s[a].id) && !k->sg[i].tmp && !k->sg[i].drop) { k->sg[i].ref = true; break; }
    }
    pthread_mutex_unlock(&k->mu);
    for (int i = 0; i < k->nsg; ) { segment *g = &k->sg[i]; if (g->ref || (blind && g->hold) || !discard(k, 'g', &g->id, g->tmp, &g->bytes)) i++; else *g = k->sg[--k->nsg]; }
}
static uint64_t used_bytes(const glk *k) {
    uint64_t b = 0;
    for (int i = 0; i < k->nst; i++) b += k->st[i].bytes;
    for (int i = 0; i < k->nsg; i++) b += k->sg[i].bytes;
    return b;
}
// What deleting states would not free, right after sweep(): a segment without a reference is one that could not be deleted.
static uint64_t fixed_bytes(const glk *k) {
    uint64_t b = 0;
    for (int i = 0; i < k->nst; i++) if (k->st[i].stuck || k->st[i].unread) b += k->st[i].bytes;
    for (int i = 0; i < k->nsg; i++) {
        const segment *g = &k->sg[i]; bool stays = !g->ref || (k->blind && g->hold);
        for (int a = 0; a < k->njob && !stays; a++) stays = same(&g->id, &k->job[a].id);
        if (stays) b += g->bytes;
    }
    return b;
}
// Room for more bytes, the oldest states going first, and none when that would not be enough.  more = 0: only the size limit
// counts, as far as it can be met.
static bool make_room(glk *k, uint64_t more) {
    for (bool again = false; ; again = true) {                  // each turn deletes a state or marks it stuck
        struct statvfs v;
        if (more && fstatvfs(k->dir, &v)) return false;
        const uint64_t used = used_bytes(k), avail = more ? (uint64_t)v.f_bavail*v.f_frsize : KEEP_FREE; const bool over = used + more > k->budget;
        if (!over && avail >= more + KEEP_FREE) return true;
        if (!again) { sweep(k); if (used_bytes(k) != used) continue; }                          // what could not be deleted before
        const uint64_t fixed = fixed_bytes(k); errno = 0;
        if (more && (fixed + more > k->budget || avail + used - fixed < more + KEEP_FREE)) return false;
        int old = -1;
        for (int i = 0; i < k->nst; i++) if (!k->st[i].stuck && !k->st[i].unread && (old < 0 || k->st[i].used < k->st[old].used)) old = i;
        if (old < 0) return false;
        drop_state(k, old); sweep(k);
    }
}
static bool grow_states(glk *k, int more) { state *p = realloc(k->st, (size_t)(k->nst + more + 1)*sizeof *p); if (p) k->st = p; return p; }
static bool grow_segments(glk *k, int more) { segment *p = realloc(k->sg, (size_t)(k->nsg + more + 1)*sizeof *p); if (p) k->sg = p; return p; }
static int conversations(const glk *k) { int n = 0; for (int i = 0; i < k->nst; i++) n += !k->st[i].stuck && !k->st[i].unread; return n; }
// What the folder holds.  Files with the signature of this cache that are unfinished, damaged or of another version are
// deleted, or counted if they cannot be: nothing would use them.  Files without it stay, empty ones too.  The whole list comes
// first: without it, or without the size of a file, nothing is deleted and the cache is not used.
static bool scan(glk *k, char *why, size_t nwhy) {
    const int fd = openat(k->dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC); DIR *d = fd < 0 ? NULL : fdopendir(fd);
    if (!d) { snprintf(why, nwhy, "cannot list it: %s", strerror(errno)); if (fd >= 0) close(fd); return false; }
    int others = 0, unread = 0; bool ok = true;
    while (ok) {
        errno = 0; struct dirent *e = readdir(d);
        if (!e) { if (errno) { ok = false; snprintf(why, nwhy, "cannot list all of it: %s", strerror(errno)); } break; }
        name id; bool tmp, foreign = false, sized = true; const char kind = parse_name(e->d_name, &id, &tmp); struct stat b; int f, r;
        if (!kind) continue;
        if (!(ok = grow_states(k, 1) && grow_segments(k, 1))) { snprintf(why, nwhy, "out of memory"); break; }
        if (kind == 's' && !tmp) {
            state s = {.id = id}; r = read_state(k, &s, &foreign); if (r == NOBODY) continue;
            sized = r != UNSIZED; others += foreign;            // of any model: another one may come back
            s.stuck = r == DAMAGED; s.unread = r == LATER; unread += s.unread; k->st[k->nst++] = s;
        } else {
            const int who = whose(k, kind, e->d_name, &f, &b); if (who == NOT_OURS) continue;
            sized = b.st_mode; const int bad = errno;
            header h = {.version = VERSION}; r = tmp ? DAMAGED : who == OURS ? read_header(f, 'g', &h) : LATER; others += !tmp && r == DAMAGED && h.version != VERSION;
            if (who == OURS) close(f);
            if (kind == 's') k->st[k->nst++] = (state){.id = id, .bytes = (uint64_t)b.st_size, .stuck = true, .tmp = true};
            else k->sg[k->nsg++] = (segment){.id = id, .bytes = (uint64_t)b.st_size, .tmp = tmp, .hold = r != DAMAGED, .drop = r == DAMAGED};
            errno = bad;
        }
        if (!sized) { ok = false; snprintf(why, nwhy, "cannot tell the size of %.42s: %s", e->d_name, strerror(errno)); }
    }
    closedir(d);
    if (!ok) return false;
    if (others) k->say("%d files of another version of this cache", others);
    if (unread) k->say("%d saved conversations cannot be read now: they stay, and count", unread);
    sweep(k); const int had = conversations(k);
    if (!make_room(k, 0)) k->say("the saved conversations take %.1f GiB, more than the limit", (double)used_bytes(k)/1073741824);
    if (conversations(k) < had) k->say("%d saved conversations deleted, the oldest ones: the limit is %.1f GiB", had - conversations(k), (double)k->budget/1073741824);
    return true;
}

// ---- saving -------------------------------------------------------------------------------------
// A file that this save made and will not finish, b being what it is, or NULL when the system did not say: then its name tells,
// which this save drew.  When it cannot be deleted it counts, for bytes if its size cannot be had, in the places grown for it.
static void undo(glk *k, char kind, const name *id, bool tmp, const struct stat *b, uint64_t bytes) {
    const int e = errno; char f[NAME + 5]; file_name(f, kind, id, tmp ? ".tmp" : ""); struct stat now;
    pthread_mutex_lock(&k->disk);
    if (!b && !fstatat(k->dir, f, &now, AT_SYMLINK_NOFOLLOW)) b = &now;
    if (b ? !erase(k, f, b) : errno != ENOENT && !still_there(k, f, "delete")) {
        struct stat left; if (!fstatat(k->dir, f, &left, AT_SYMLINK_NOFOLLOW)) bytes = (uint64_t)left.st_size;
        if (kind == 's') k->st[k->nst++] = (state){.id = *id, .bytes = bytes, .stuck = true, .tmp = tmp};
        else k->sg[k->nsg++] = (segment){.id = *id, .bytes = bytes, .tmp = tmp, .drop = true};
    }
    pthread_mutex_unlock(&k->disk); errno = e;
}
static int create(glk *k, char kind, name *id, char tmp[NAME + 5]) {
    if (getrandom(id, sizeof *id, 0) != sizeof *id) return -1;
    file_name(tmp, kind, id, ".tmp"); struct stat b;
    const int fd = openat(k->dir, tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    header h; new_header(k, &h, kind);                          // tells whose file it is, should the machine stop here
    if (fd >= 0 && !rw(fd, &h, sizeof h, 0, true)) { const int e = errno; const bool known = !fstat(fd, &b); close(fd); errno = e; undo(k, kind, id, true, known ? &b : NULL, sizeof h); return -1; }
    return fd;
}
static bool finish(glk *k, int fd, header *h, char kind, const name *id, const char *tmp, bool ok) {
    char f[NAME + 5]; file_name(f, kind, id, ""); struct stat b; const bool known = !fstat(fd, &b);
    h->done = 1; h->sum = header_sum(h);
    ok = ok && rw(fd, h, sizeof *h, 0, true) && !fdatasync(fd);
    ok = !close(fd) && ok;
    const bool named = ok; ok = ok && !renameat(k->dir, tmp, k->dir, f);
    if (!ok) undo(k, kind, id, true, known ? &b : NULL, h->bytes);
    if (!ok && named) undo(k, kind, id, false, known ? &b : NULL, h->bytes);                    // a network disk may do it and say no
    return ok;
}
// Copies positions [from, to) of the live cache to the writer's buffer, unless the save was given up.
static bool take(glk *k, int rings, int from, int to) {
    pthread_mutex_lock(&k->mu);
    const bool go = !k->cancel; k->copying = go;
    pthread_mutex_unlock(&k->mu);
    if (!go) return false;
    const bool ok = !glm_state_get(k->io[0], rings, from, to);
    pthread_mutex_lock(&k->mu);
    k->copying = false; if (rings) k->ring = to; else k->glob = to;
    pthread_cond_broadcast(&k->cv); pthread_mutex_unlock(&k->mu);
    return ok;
}
typedef struct { int fd; name id; header h; char tmp[NAME + 5]; } piece;
// Everything is copied and handed to the system first, so that the engine gets its caches back; then the disk is waited for.
static void save(glk *k) {
    const double t0 = now(); uint8_t *const buf = glm_io_buf(k->io[0]);
    pthread_mutex_lock(&k->mu); const int n = k->n, low = k->low, nseg = n/GLM_SEG, first = k->glob/GLM_SEG; pthread_mutex_unlock(&k->mu);
    const size_t sb = state_bytes(k, n, low, nseg, k->nim), gs = GLM_SEG*k->gb; const uint64_t wrote = sb + (uint64_t)(nseg - first)*seg_bytes(k);
    name id; link_to *seg = malloc((size_t)nseg*sizeof *seg + 1); char tmp[NAME + 5]; int fd = -1, np = 0; header h; new_header(k, &h, 's');
    piece *pc = malloc((size_t)(nseg - first)*sizeof *pc + 1); const char *why = "out of memory";
    pthread_mutex_lock(&k->disk);
    bool ok = seg && pc && grow_states(k, 2) && grow_segments(k, 2*(nseg - first)); errno = 0;     // only this thread adds to the lists; two names a file
    if (ok) {
        why = "no room within the size limit and the 50 GB left free"; memcpy(seg, k->live, (size_t)first*sizeof *seg); k->job = seg; k->njob = first;
        ok = (uint64_t)nseg*seg_bytes(k) + sb <= k->budget && make_room(k, wrote);
    }
    pthread_mutex_unlock(&k->disk);
    if (ok) { why = "cannot write"; ok = (fd = create(k, 's', &id, tmp)) >= 0; }
    const bool made = ok; off_t at = (off_t)data_at(n, nseg, k->nim);
    for (int p = low, i = 0; ok && p < n; p += GLM_RING_PART, i++) {            // the rings first: the reply overwrites them
        const int to = p + GLM_RING_PART < n ? p + GLM_RING_PART : n; const size_t b = (size_t)(to - p)*k->rb;
        ok = take(k, 1, p, to);
        if (ok) { h.part[i] = sum64(buf, b); ok = rw(fd, buf, b, at, true); at += (off_t)b; }
    }
    for (int i = first; ok && i < nseg; i++) {
        ok = take(k, 0, i*GLM_SEG, (i + 1)*GLM_SEG); if (!ok) break;
        piece *p = &pc[np]; ok = (p->fd = create(k, 'g', &p->id, p->tmp)) >= 0; if (!ok) break;
        np++; new_header(k, &p->h, 'g'); p->h.from = i*GLM_SEG; p->h.bytes = seg_bytes(k); p->h.part[0] = sum64(buf, gs); ok = rw(p->fd, buf, gs, PAGE, true);
    }
    if (ok && n > nseg*GLM_SEG) {
        const size_t b = (size_t)(n - nseg*GLM_SEG)*k->gb;
        ok = take(k, 0, nseg*GLM_SEG, n);
        if (ok) { h.part[PARTS - 1] = sum64(buf, b); ok = rw(fd, buf, b, at, true); }
    }
    const double t1 = now();
    pthread_mutex_lock(&k->mu);
    if (ok) k->ring = k->glob = n;
    k->copied = true; const bool cancel = k->cancel;
    pthread_cond_broadcast(&k->cv); pthread_mutex_unlock(&k->mu);
    for (int i = 0; i < np; i++) {
        ok = finish(k, pc[i].fd, &pc[i].h, 'g', &pc[i].id, pc[i].tmp, ok); if (!ok) continue;
        const int g = first + i;
        pthread_mutex_lock(&k->disk);
        seg[g] = (link_to){pc[i].id, pc[i].h.part[0]}; k->njob = g + 1; k->sg[k->nsg++] = (segment){.id = pc[i].id, .bytes = pc[i].h.bytes};
        pthread_mutex_lock(&k->mu);                             // good for the next save even if this one fails
        if (k->nlive == g && k->floor >= (g + 1)*GLM_SEG) { k->live[g] = seg[g]; k->nlive = g + 1; }
        pthread_mutex_unlock(&k->mu); pthread_mutex_unlock(&k->disk);
    }
    if (made) {
        const size_t mb = meta_bytes(n, nseg, k->nim); uint8_t *m = malloc(mb), *p = m;
        if (!m) { ok = false; why = "out of memory"; }
        if (ok) { memcpy(p, seg, (size_t)nseg*sizeof *seg); p += (size_t)nseg*sizeof *seg; memcpy(p, k->tok, (size_t)n*4); p += (size_t)n*4;
        for (int i = 0; i < k->nim; i++, p += sizeof(image_rec)) { image_rec r = {k->im[i].at, k->im[i].cols, k->im[i].rows, {0}}; memcpy(r.print, k->im[i].print, 32); memcpy(p, &r, sizeof r); } }
        if (k->nim) memcpy(h.vision, k->vision, 16);
        h.n = n; h.low = low; h.nseg = nseg; h.nim = k->nim; h.bytes = sb; h.meta = ok ? sum64(m, mb) : 0;
        ok = ok && rw(fd, m, mb, PAGE, true) && !ftruncate(fd, (off_t)sb);
        struct stat b; const bool known = !fstat(fd, &b);
        ok = finish(k, fd, &h, 's', &id, tmp, ok); free(m);
        if (ok && fsync(k->dir)) { ok = false; undo(k, 's', &id, false, known ? &b : NULL, sb); }
    }
    const int e = errno;
    pthread_mutex_lock(&k->disk);
    if (ok) {
        struct timespec t; clock_gettime(CLOCK_REALTIME, &t);
        k->st[k->nst++] = (state){.id = id, .n = n, .low = low, .nseg = nseg, .nim = k->nim, .seg = seg, .bytes = sb, .used = (int64_t)t.tv_sec*1000000000 + t.tv_nsec};
        k->say("saved %d tokens, %.0f MiB: copied in %.2f s, on the disk after %.2f s, %.1f GiB there now", n, (double)wrote/1048576, (t1 - t0)/1e3, (now() - t0)/1e3, (double)used_bytes(k)/1073741824);
    } else if (cancel) k->say("save of %d tokens given up, the cache was needed", n);
    else k->say("cannot save %d tokens: %s%s%s", n, why, e ? ", " : "", e ? strerror(e) : "");
    k->job = NULL; k->njob = 0; if (!ok) free(seg);
    sweep(k);
    pthread_mutex_unlock(&k->disk); free(pc);
    pthread_mutex_lock(&k->mu);
    if (!ok) { k->saved = k->saved_low = 0; k->retry = now() + (cancel ? 0 : 60000); }
    k->on = k->cancel = k->copied = false;
    pthread_cond_broadcast(&k->cv); pthread_mutex_unlock(&k->mu);
}
static void *writer(void *arg) {
    glk *k = arg;
    pthread_mutex_lock(&k->mu);
    for (;;) {
        while (!k->on && !k->stop) pthread_cond_wait(&k->cv, &k->mu);
        if (!k->on) break;
        pthread_mutex_unlock(&k->mu); save(k); pthread_mutex_lock(&k->mu);
    }
    pthread_mutex_unlock(&k->mu);
    return NULL;
}
bool glk_save(glk *k, const int *tok, int n, const glk_image *im, int nim, int low, bool wait) {
    pthread_mutex_lock(&k->mu);
    while (wait && k->on) pthread_cond_wait(&k->cv, &k->mu);
    if (low < n - GLM_RING) low = n - GLM_RING;
    if (low < 0) low = 0;
    const bool go = !k->on && !k->secret && now() >= k->retry && n >= GLK_MIN && (!low || n - low >= GLM_WINDOW) && nim <= 64;
    if (go) {
        memcpy(k->tok, tok, (size_t)n*sizeof *tok); k->n = n; k->low = k->ring = low; k->nim = nim;
        for (int i = 0; i < nim; i++) k->im[i] = im[i];
        k->glob = k->nlive*GLM_SEG; k->floor = n; k->saved = n; k->saved_low = low; k->on = true;
        pthread_cond_broadcast(&k->cv);
    }
    pthread_mutex_unlock(&k->mu);
    return go;
}
void glk_secret(glk *k, bool yes) { pthread_mutex_lock(&k->mu); k->secret = yes; pthread_mutex_unlock(&k->mu); }
void glk_usage(glk *k, int *files, uint64_t *bytes) {
    pthread_mutex_lock(&k->disk); *files = k->nst + k->nsg; *bytes = used_bytes(k); pthread_mutex_unlock(&k->disk);
}
int glk_clear(glk *k, int *files, uint64_t *bytes) {
    pthread_mutex_lock(&k->mu); k->secret = true;
    while (k->on) { k->cancel = true; pthread_cond_wait(&k->cv, &k->mu); }
    pthread_mutex_unlock(&k->mu);
    pthread_mutex_lock(&k->disk); const int had = k->nst + k->nsg; const uint64_t took = used_bytes(k);
    pthread_mutex_lock(&k->mu); k->nlive = k->saved = k->saved_low = k->floor = 0; pthread_mutex_unlock(&k->mu);
    for (int i = k->nst - 1; i >= 0; i--) drop_state(k, i);
    for (int i = 0; i < k->nsg; i++) k->sg[i].hold = false;
    sweep(k); const int left = k->nst + k->nsg; *files = had - left; *bytes = took - used_bytes(k);
    pthread_mutex_unlock(&k->disk); fsync(k->dir); k->say("%d files deleted on request, %.1f GiB, %d left", *files, (double)*bytes/1073741824, left);
    return left;
}
int glk_saved(const glk *k) {
    pthread_mutex_lock((pthread_mutex_t *)&k->mu); const int n = k->saved; pthread_mutex_unlock((pthread_mutex_t *)&k->mu);
    return n;
}
static void deadline(struct timespec *t, int ms) {
    clock_gettime(CLOCK_REALTIME, t); t->tv_sec += ms/1000; t->tv_nsec += ms % 1000*1000000L;
    if (t->tv_nsec >= 1000000000) { t->tv_nsec -= 1000000000; t->tv_sec++; }
}
void glk_touch(glk *k, int from, int to, int patience) {
    struct timespec t; deadline(&t, patience);
    pthread_mutex_lock(&k->mu);
    while (k->on && !k->copied && !k->cancel && (from < k->n || to - GLM_RING > k->ring))
        if (pthread_cond_timedwait(&k->cv, &k->mu, &t) == ETIMEDOUT) k->cancel = true;
    while (k->copying && k->cancel) pthread_cond_wait(&k->cv, &k->mu);
    if (k->floor > from) k->floor = from;
    if (k->nlive > from/GLM_SEG) k->nlive = from/GLM_SEG;
    if (from < k->saved) { if (k->saved_low && from < k->saved_low + GLM_WINDOW) k->saved = k->saved_low = 0; else k->saved = from; }
    pthread_mutex_unlock(&k->mu);
}

// ---- loading ------------------------------------------------------------------------------------
int glk_common(const int *a, int na, const glk_image *ia, int nia, const int *b, int max, const glk_image *ib, int nib) {
    int c = 0;
    while (c < na && c < max && a[c] == b[c]) c++;
    for (int i = 0; i < nib && ib[i].at < c; i++) {             // the tokens of two images are alike, their prints are not
        const glk_image *h = &ia[i], *p = &ib[i];
        if (i >= nia || h->at != p->at || h->cols != p->cols || h->rows != p->rows || memcmp(h->print, p->print, 32) || p->at + p->cols*p->rows > c) return p->at;
    }
    return c;
}
typedef struct { glk *k; const state *s; int fd, first, segs, rings; off_t at; const header *h; atomic_int next, bad; } load;     // bad: 1 damaged, 2 it could not be read now
typedef struct { load *l; glm_io *io; } loader;
static int part(const load *l, glm_io *io, int i) {              // GOOD, DAMAGED or LATER
    glk *k = l->k; uint8_t *b = glm_io_buf(io); const state *s = l->s; int r = GOOD;
    if (i < l->rings) {
        const int p = s->low + i*GLM_RING_PART, to = p + GLM_RING_PART < s->n ? p + GLM_RING_PART : s->n; const size_t n = (size_t)(to - p)*k->rb;
        if ((r = got(rw(l->fd, b, n, l->at + (off_t)((size_t)i*GLM_RING_PART*k->rb), false))) != GOOD) return r;
        return sum64(b, n) != l->h->part[i] ? DAMAGED : glm_state_put(io, 1, p, to) ? LATER : GOOD;
    }
    if (i == l->rings) {
        const int p = s->nseg*GLM_SEG; const size_t n = (size_t)(s->n - p)*k->gb; if (!n) return GOOD;
        if ((r = got(rw(l->fd, b, n, l->at + (off_t)((size_t)(s->n - s->low)*k->rb), false))) != GOOD) return r;
        return sum64(b, n) != l->h->part[PARTS - 1] ? DAMAGED : glm_state_put(io, 0, p, s->n) ? LATER : GOOD;
    }
    const int g = l->first + i - l->rings - 1; char f[NAME + 5]; file_name(f, 'g', &s->seg[g].id, ""); header h; const size_t n = GLM_SEG*k->gb;
    const int fd = openat(k->dir, f, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC); if (fd < 0) return open_error();
    r = read_header(fd, 'g', &h);
    if (r == GOOD && (h.from != g*GLM_SEG || h.bytes != seg_bytes(k) || memcmp(h.weights, k->weights, 16) || h.part[0] != s->seg[g].sum)) r = DAMAGED;
    if (r == GOOD) r = got(rw(fd, b, n, PAGE, false));
    if (r == GOOD) r = sum64(b, n) != h.part[0] ? DAMAGED : glm_state_put(io, 0, g*GLM_SEG, (g + 1)*GLM_SEG) ? LATER : GOOD;
    close(fd); return r;
}
static void *load_part(void *arg) {
    load *l = ((loader *)arg)->l; int zero = 0;
    for (int i; !atomic_load(&l->bad) && (i = atomic_fetch_add(&l->next, 1)) < l->rings + 1 + l->segs; ) {
        const int r = part(l, ((loader *)arg)->io, i);
        if (r == DAMAGED) atomic_store(&l->bad, 1); else if (r == LATER) atomic_compare_exchange_strong(&l->bad, &zero, 2);
    }
    return NULL;
}
// Tokens of the prompt that a state holds; -1: the file is damaged, -2: it cannot be read now.
static int match(glk *k, const state *s, int fd, header *h, const int *tok, int max, const glk_image *im, int nim) {
    int r = read_header(fd, 's', h); if (r != GOOD) return r == LATER ? -2 : -1;
    if (memcmp(h->weights, k->weights, 16) || (h->nim && memcmp(h->vision, k->vision, 16))) return 0;                       // another model
    if (!state_sane(k, h) || h->n != s->n || h->low != s->low || h->nseg != s->nseg || h->nim != s->nim) return -1;
    const off_t tokens = PAGE + (off_t)((size_t)h->nseg*sizeof(link_to)); int head[1024]; const int q = h->n < 1024 ? h->n : 1024;
    if ((r = got(rw(fd, head, (size_t)q*4, tokens, false))) != GOOD) return r == LATER ? -2 : -1;
    if (memcmp(head, tok, (size_t)(q < max ? q : max)*4)) return 0;                                                       // states hold 4096 tokens at least
    const size_t mb = meta_bytes(h->n, h->nseg, h->nim); uint8_t *m = malloc(mb); int c = -1;
    if (!m) { errno = ENOMEM; return -2; }
    if ((r = got(rw(fd, m, mb, PAGE, false))) == LATER) c = -2;
    else if (r == GOOD && sum64(m, mb) == h->meta && !memcmp(m, s->seg, (size_t)h->nseg*sizeof(link_to))) {
        glk_image have[64]; const uint8_t *p = m + (size_t)h->nseg*sizeof(link_to), *r = p + (size_t)h->n*4;
        for (int i = 0; i < h->nim; i++) { image_rec q1; memcpy(&q1, r + (size_t)i*sizeof q1, sizeof q1); have[i] = (glk_image){.at = q1.at, .cols = q1.cols, .rows = q1.rows}; memcpy(have[i].print, q1.print, 32); }
        c = glk_common((const int *)(const void *)p, h->n, have, h->nim, tok, max, im, nim);
        if (h->low && c < h->low + GLM_WINDOW) c = 0;           // the rings no longer hold what comes before
    }
    free(m); return c;
}
// soon: tokens of the prompt that the save under way holds.  When they are worth waiting for: -2, and how many more they are.
static int find(glk *k, const int *tok, int n, const glk_image *im, int nim, int live, int *soon, int *low) {
    const double t0 = now(); bool lost = false;
    read_again(k); for (int i = 0; i < k->nst; i++) k->st[i].skip = false;
    for (;;) {
        int best = -1, keep = live, fd = -1; header h, x;
        for (int i = 0; i < k->nst; i++) {
            state *s = &k->st[i];
            if (s->stuck || s->unread || s->skip || s->n <= keep || s->n > k->ctx) continue;
            char f[NAME + 5]; file_name(f, 's', &s->id, ""); const int d = openat(k->dir, f, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            const int c = d < 0 ? (open_error() == LATER ? -2 : -1) : match(k, s, d, &x, tok, n - 1, im, nim);
            if (c == -2) { k->say("saved state of %d tokens cannot be read now, it stays: %s", s->n, strerror(errno)); if (d >= 0) close(d); struct stat b; if (!fstatat(k->dir, f, &b, AT_SYMLINK_NOFOLLOW)) s->bytes = (uint64_t)b.st_size; s->skip = true; continue; }
            if (c < 0) { if (d >= 0) close(d); k->say("saved state of %d tokens damaged, deleted", s->n); drop_state(k, i--); continue; }
            if (c > keep || (c == keep && best >= 0 && s->n < k->st[best].n)) { if (fd >= 0) close(fd); fd = d; best = i; keep = c; h = x; } else close(d);
        }
        if (!lost && *soon - keep >= GLK_MIN) { if (fd >= 0) close(fd); *soon -= keep; return -2; }
        if (best < 0) { sweep(k); return lost ? -1 : live; }
        state *s = &k->st[best]; const int need = (keep + GLM_SEG - 1)/GLM_SEG < s->nseg ? (keep + GLM_SEG - 1)/GLM_SEG : s->nseg; int first = 0;
        while (first < k->nlive && first < need && same(&k->live[first].id, &s->seg[first].id) && k->live[first].sum == s->seg[first].sum) first++;      // already on the card
        const uint64_t bytes = (uint64_t)(need - first)*seg_bytes(k) + s->bytes;
        if ((uint64_t)(keep - live) < 1024 + bytes/800000) { close(fd); return lost ? -1 : live; }      // reading the tokens is as fast
        int ok = GOOD;
        for (int i = first; i < need && ok == GOOD; i++) {      // before the live cache is given up
            char f[NAME + 5]; struct stat b; file_name(f, 'g', &s->seg[i].id, "");
            ok = fstatat(k->dir, f, &b, AT_SYMLINK_NOFOLLOW) ? open_error() : S_ISREG(b.st_mode) && (uint64_t)b.st_size == seg_bytes(k);
        }
        if (ok == GOOD) {
            load l = {.k = k, .s = s, .fd = fd, .first = first, .segs = need - first, .rings = (s->n - s->low + GLM_RING_PART - 1)/GLM_RING_PART, .at = (off_t)data_at(h.n, h.nseg, h.nim), .h = &h};
            pthread_t th[LOADERS]; loader a[LOADERS]; bool run[LOADERS];
            for (int i = 0; i < LOADERS; i++) { a[i] = (loader){&l, k->io[i]}; run[i] = i && !pthread_create(&th[i], NULL, load_part, &a[i]); }
            load_part(&a[0]);
            for (int i = 0; i < LOADERS; i++) if (run[i]) pthread_join(th[i], NULL);
            const int bad = atomic_load(&l.bad); ok = !bad ? GOOD : bad == 1 ? DAMAGED : LATER; if (bad) { lost = true; live = 0; }
        }
        if (ok == GOOD) {
            const struct timespec t[2] = {{0, UTIME_OMIT}, {0, UTIME_NOW}}; struct timespec w; clock_gettime(CLOCK_REALTIME, &w);
            futimens(fd, t); close(fd); s->used = (int64_t)w.tv_sec*1000000000 + w.tv_nsec;
            pthread_mutex_lock(&k->mu);
            k->nlive = need < keep/GLM_SEG ? need : keep/GLM_SEG; memcpy(k->live, s->seg, (size_t)k->nlive*sizeof(link_to));
            k->saved = keep; k->saved_low = s->low; k->floor = 0;
            pthread_mutex_unlock(&k->mu);
            *low = s->low;
            k->say("loaded %d tokens of %d in %.2f s, %.0f MiB read", keep, s->n, (now() - t0)/1e3, (double)bytes/1048576);
            return keep;
        }
        close(fd); k->say(ok == LATER ? "saved state of %d tokens cannot be loaded now, it stays" : "saved state of %d tokens damaged or incomplete, deleted", s->n);
        if (lost) { pthread_mutex_lock(&k->mu); k->nlive = k->saved = k->saved_low = k->floor = 0; pthread_mutex_unlock(&k->mu); }
        if (ok == LATER) s->skip = true; else drop_state(k, best);
    }
}
int glk_restore(glk *k, const int *tok, int n, const glk_image *im, int nim, int live, int *low) {
    if (n - 1 - live < 1024) return live;
    int soon = 0, r;
    pthread_mutex_lock(&k->mu);
    while (k->on && !k->copied) pthread_cond_wait(&k->cv, &k->mu);                              // its buffer is free too
    if (k->on && !k->cancel) { soon = glk_common(k->tok, k->n, k->im, k->nim, tok, n - 1, im, nim); if (k->low && soon < k->low + GLM_WINDOW) soon = 0; }
    pthread_mutex_unlock(&k->mu);
    for (;; soon = 0) {
        pthread_mutex_lock(&k->disk); r = find(k, tok, n, im, nim, live, &soon, low); pthread_mutex_unlock(&k->disk);
        if (r != -2) break;
        struct timespec t; deadline(&t, soon/3);                // no longer than reading them again would take
        pthread_mutex_lock(&k->mu); while (k->on && pthread_cond_timedwait(&k->cv, &k->mu, &t) != ETIMEDOUT) {} pthread_mutex_unlock(&k->mu);
    }
    return r;
}


// ---- open and close -----------------------------------------------------------------------------
static void release(glk *k) {
    for (int i = 0; i < LOADERS; i++) glm_io_close(k->io[i]);
    for (int i = 0; i < k->nst; i++) free(k->st[i].seg);
    if (k->lockfd >= 0) close(k->lockfd);
    if (k->dir >= 0) close(k->dir);
    free(k->st); free(k->sg); free(k->live); free(k->tok); free(k);
}
glk *glk_open(const char *dir, long mib, glm_engine *e, int ctx, void (*say)(const char *fmt, ...), char *err, size_t nerr) {
    char path[4096]; struct stat b; uint64_t print[4]; const double t0 = now();
    if (snprintf(path, sizeof path, "%s/glimmer", dir) >= (int)sizeof path) { snprintf(err, nerr, "path too long"); return NULL; }
    for (char *p = path + 1; *p; p++) if (*p == '/') { *p = 0; mkdir(path, 0700); *p = '/'; }
    if (mkdir(path, 0700) && errno != EEXIST) { snprintf(err, nerr, "%s: %s", path, strerror(errno)); return NULL; }
    glk *k = calloc(1, sizeof *k); if (!k) { snprintf(err, nerr, "out of memory"); return NULL; }
    k->e = e; k->ctx = ctx; k->say = say; k->budget = (uint64_t)mib << 20; k->lockfd = -1;
    k->gb = glm_state_bytes(e, 0); k->rb = glm_state_bytes(e, 1);
    k->dir = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (k->dir < 0 || fstat(k->dir, &b)) { snprintf(err, nerr, "%s: %s", path, strerror(errno)); goto no; }
    if (b.st_uid != geteuid()) { snprintf(err, nerr, "%s: not a folder of this user", path); goto no; }
    if (fchmod(k->dir, 0700)) { snprintf(err, nerr, "%s: %s", path, strerror(errno)); goto no; }
    k->lockfd = openat(k->dir, "lock", O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (k->lockfd < 0) { snprintf(err, nerr, "%s/lock: %s", path, strerror(errno)); goto no; }
    if (flock(k->lockfd, LOCK_EX | LOCK_NB)) { snprintf(err, nerr, "%s: %s", path, errno == EWOULDBLOCK ? "used by another server" : strerror(errno)); goto no; }
    if (glm_fingerprint(e, print)) { snprintf(err, nerr, "cannot read the weights back"); goto no; }
    memcpy(k->weights, print, 16); memcpy(k->vision, print + 2, 16);
    for (int i = 0; i < LOADERS; i++) if (!(k->io[i] = glm_io_open(e))) { snprintf(err, nerr, "out of pinned memory"); goto no; }
    k->live = calloc((size_t)ctx/GLM_SEG + 1, sizeof(link_to)); k->tok = malloc((size_t)ctx*sizeof(int));
    if (!k->live || !k->tok) { snprintf(err, nerr, "out of memory"); goto no; }
    pthread_mutex_init(&k->mu, NULL); pthread_mutex_init(&k->disk, NULL); pthread_cond_init(&k->cv, NULL);
    char why[200]; if (!scan(k, why, sizeof why)) { snprintf(err, nerr, "%s: %s", path, why); goto no; }
    if (pthread_create(&k->th, NULL, writer, k)) { snprintf(err, nerr, "cannot start a thread"); goto no; }
    say("conversations kept in %s: %d, %.1f of %.1f GiB (%.0f ms)", path, conversations(k), (double)used_bytes(k)/1073741824, (double)k->budget/1073741824, now() - t0);
    return k;
no:
    release(k); return NULL;
}
void glk_close(glk *k, int seconds) {
    if (!k) return;
    struct timespec t; deadline(&t, seconds*1000);
    pthread_mutex_lock(&k->mu); k->stop = true; pthread_cond_broadcast(&k->cv);
    while (k->on) if (pthread_cond_timedwait(&k->cv, &k->mu, &t) == ETIMEDOUT) { k->cancel = true; deadline(&t, 3600000); }
    pthread_mutex_unlock(&k->mu); pthread_join(k->th, NULL);
    release(k);
}
