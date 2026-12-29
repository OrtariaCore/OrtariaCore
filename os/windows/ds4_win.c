/* The Unix calls of ds4_win.h, on Windows 10 (1809) and later.  The only file, with ds4_win_uring.c, that sees windows.h. */
#define DS4_WIN_INSIDE 1
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#include "ds4_win_inside.h"

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 2
#endif
#ifndef SO_EXCLUSIVEADDRUSE
#define SO_EXCLUSIVEADDRUSE ((int)(~SO_REUSEADDR))
#endif
#define U64(hi, lo) ((uint64_t)(hi) << 32 | (uint32_t)(lo))

/* ---- errors ---- */
int ds4_win_error(DWORD e) {
    switch (e) {
    case ERROR_FILE_NOT_FOUND: case ERROR_PATH_NOT_FOUND: case ERROR_INVALID_DRIVE: case ERROR_BAD_NETPATH: case ERROR_INVALID_NAME: errno = ENOENT; break;
    case ERROR_ACCESS_DENIED: case ERROR_SHARING_VIOLATION: case ERROR_WRITE_PROTECT: errno = EACCES; break;
    case ERROR_LOCK_VIOLATION: errno = EWOULDBLOCK; break;
    case ERROR_FILE_EXISTS: case ERROR_ALREADY_EXISTS: errno = EEXIST; break;
    case ERROR_DIRECTORY: errno = ENOTDIR; break;
    case ERROR_DIR_NOT_EMPTY: errno = ENOTEMPTY; break;
    case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: errno = ENOSPC; break;
    case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: case ERROR_COMMITMENT_LIMIT: case ERROR_WORKING_SET_QUOTA: case ERROR_NO_SYSTEM_RESOURCES: errno = ENOMEM; break;
    case ERROR_TOO_MANY_OPEN_FILES: errno = EMFILE; break;
    case ERROR_INVALID_HANDLE: errno = EBADF; break;
    case ERROR_INVALID_PARAMETER: case ERROR_INVALID_ADDRESS: case ERROR_MAPPED_ALIGNMENT: errno = EINVAL; break;
    case ERROR_BROKEN_PIPE: case ERROR_NO_DATA: errno = EPIPE; break;
    case ERROR_OPERATION_ABORTED: errno = EINTR; break;
    default: errno = EIO;
    }
    return -1;
}
static int net_error(void) {
    switch (WSAGetLastError()) {
    case WSAEWOULDBLOCK: case WSAETIMEDOUT: errno = EAGAIN; break;      /* a wait that reached its limit says EAGAIN on Unix */
    case WSAEINTR: case WSAENOTSOCK: errno = EINTR; break;              /* the server closes its socket to stop */
    case WSAECONNRESET: case WSAECONNABORTED: errno = ECONNRESET; break;
    case WSAESHUTDOWN: errno = EPIPE; break;
    case WSAECONNREFUSED: errno = ECONNREFUSED; break;
    case WSAEADDRINUSE: errno = EADDRINUSE; break;
    case WSAEACCES: errno = EACCES; break;                              /* a port that Windows keeps for itself, or taken by another user */
    case WSAEADDRNOTAVAIL: errno = EADDRNOTAVAIL; break;
    case WSAENOTCONN: errno = ENOTCONN; break;
    case WSAEINPROGRESS: errno = EINPROGRESS; break;
    case WSAEMFILE: errno = EMFILE; break;
    case WSAENOBUFS: errno = ENOBUFS; break;
    case WSAEINVAL: errno = EINVAL; break;
    default: errno = EIO;
    }
    return -1;
}

/* ---- UTF-8 and UTF-16 ---- */
static wchar_t *wide(const char *s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w = n > 0 ? malloc((size_t)n * sizeof *w) : NULL;
    if (w) MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
    return w;
}
static char *narrow(const wchar_t *w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *s = n > 0 ? malloc((size_t)n) : NULL;
    if (s) WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL);
    return s;
}
/* A path of the program: /tmp is the folder of temporary files, /dev/null is NUL, and long ones get the prefix that Windows wants. */
static wchar_t *wide_path(const char *path) {
    if (!path || !*path) { errno = ENOENT; return NULL; }
    if (!strcmp(path, "/dev/null")) path = "NUL";
    const bool tmp = !strncmp(path, "/tmp", 4) && (!path[4] || path[4] == '/');
    wchar_t *w = wide(tmp ? path + 4 : path);
    if (!w) { errno = ENOMEM; return NULL; }
    if (tmp) {
        wchar_t dir[MAX_PATH + 2]; const DWORD n = GetTempPathW(MAX_PATH + 1, dir); const size_t m = wcslen(w);
        wchar_t *all = n ? malloc((n + m + 1) * sizeof *all) : NULL;
        if (!all) { free(w); errno = ENOMEM; return NULL; }
        memcpy(all, dir, n * sizeof *all);
        size_t at = n; if (m && at && (all[at - 1] == L'\\' || all[at - 1] == L'/')) at--;
        memcpy(all + at, w, (m + 1) * sizeof *all);
        free(w); w = all;
    }
    if (wcslen(w) >= 240 && wcsncmp(w, L"\\\\?\\", 4)) {
        const DWORD n = GetFullPathNameW(w, 0, NULL, NULL);
        wchar_t *all = n ? malloc((n + 8) * sizeof *all) : NULL;
        if (all) {
            GetFullPathNameW(w, n, all + 8, NULL);            /* \\?\ or \\?\UNC\ before it */
            const bool net = all[8] == L'\\' && all[9] == L'\\';
            wchar_t *from = all + 8 + (net ? 2 : 0); const size_t k = net ? 8 : 4;
            memmove(all + k, from, (wcslen(from) + 1) * sizeof *all);
            memcpy(all, net ? L"\\\\?\\UNC\\" : L"\\\\?\\", k * sizeof *all);
            free(w); w = all;
        }
    }
    return w;
}
static void slashes(char *s) { for (; *s; s++) if (*s == '\\') *s = '/'; }

/* ---- descriptors ---- */
#define FDS 8192
static ds4_win_file fds[FDS];
static SRWLOCK fds_lock = SRWLOCK_INIT;
ds4_win_file *ds4_win_entry(int fd) {
    ds4_win_file *f = fd >= DS4_WIN_FD && fd < DS4_WIN_FD + FDS ? &fds[fd - DS4_WIN_FD] : NULL;
    if (!f || f->kind == DS4_WIN_NONE) { errno = EBADF; return NULL; }
    return f;
}
int ds4_win_new(int kind, HANDLE h, SOCKET s, int flags) {
    static int next;
    AcquireSRWLockExclusive(&fds_lock);
    for (int k = 0; k < FDS; k++) {                                     /* a number just closed serves again as late as possible */
        const int i = (next + k) % FDS;
        if (fds[i].kind != DS4_WIN_NONE) continue;
        memset(&fds[i], 0, sizeof fds[i]);
        fds[i].h = h; fds[i].s = s; fds[i].flags = flags; InitializeSRWLock(&fds[i].at_lock);
        fds[i].kind = kind; next = (i + 1) % FDS;
        ReleaseSRWLockExclusive(&fds_lock);
        return DS4_WIN_FD + i;
    }
    ReleaseSRWLockExclusive(&fds_lock);
    errno = EMFILE;
    return -1;
}
static bool own(int fd) { return fd >= DS4_WIN_FD; }
int ds4_win_close(int fd) {
    if (!own(fd)) return _close(fd);
    AcquireSRWLockExclusive(&fds_lock);
    ds4_win_file *e = ds4_win_entry(fd), f;
    if (e) { f = *e; e->kind = DS4_WIN_NONE; e->path = NULL; }
    ReleaseSRWLockExclusive(&fds_lock);
    if (!e) return -1;
    if (f.kind == DS4_WIN_SOCKET) closesocket(f.s);
    else if (f.kind == DS4_WIN_RING) ds4_win_uring_free(f.ring);
    else if (f.h) CloseHandle(f.h);
    free(f.path);
    return 0;
}
int ds4_win_uring_open(int shut) {
    int n = 0;
    for (int i = 0; i < FDS; i++) if (fds[i].kind == DS4_WIN_RING) { n++; if (shut) ds4_win_close(DS4_WIN_FD + i); }
    return n;
}

/* ---- opening ---- */
/* Another handle on an open file, for reads of its own: `extra` holds the FILE_FLAGs */
HANDLE ds4_win_reopen(HANDLE h, DWORD extra) {
    HANDLE again = ReOpenFile(h, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_OVERLAPPED | extra);
    if (again != INVALID_HANDLE_VALUE) return again;
    wchar_t name[2048];                                                 /* some file systems, and Wine, only know the name */
    const DWORD n = GetFinalPathNameByHandleW(h, name, 2048, FILE_NAME_NORMALIZED);
    return n && n < 2048 ? CreateFileW(name, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | extra, NULL) : INVALID_HANDLE_VALUE;
}
int ds4_win_direct_twin(int fd) {
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f || f->kind != DS4_WIN_FILE) return -1;
    HANDLE h = ds4_win_reopen(f->h, FILE_FLAG_NO_BUFFERING);
    if (h == INVALID_HANDLE_VALUE) return ds4_win_error(GetLastError());
    const int d = ds4_win_new(DS4_WIN_FILE, h, 0, O_RDONLY | O_DIRECT);
    if (d < 0) CloseHandle(h);
    return d;
}
static int open_wide(wchar_t *w, int flags) {
    const DWORD attr = GetFileAttributesW(w);
    const bool dir = attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
    if (flags & O_DIRECTORY && !dir) { errno = attr == INVALID_FILE_ATTRIBUTES ? ENOENT : ENOTDIR; free(w); return -1; }
    if (flags & O_NOFOLLOW && attr != INVALID_FILE_ATTRIBUTES && attr & FILE_ATTRIBUTE_REPARSE_POINT) { errno = ELOOP; free(w); return -1; }
    if (dir && (flags & O_ACCMODE)) { errno = EISDIR; free(w); return -1; }
    const int acc = flags & O_ACCMODE;
    const DWORD want = acc == O_RDONLY ? GENERIC_READ : acc == O_WRONLY ? GENERIC_WRITE | FILE_READ_ATTRIBUTES : GENERIC_READ | GENERIC_WRITE;
    const DWORD how = flags & O_CREAT ? (flags & O_EXCL ? CREATE_NEW : flags & O_TRUNC ? CREATE_ALWAYS : OPEN_ALWAYS) : flags & O_TRUNC ? TRUNCATE_EXISTING : OPEN_EXISTING;
    /* overlapped: Windows lets the reads of an ordinary handle through one at a time, whatever the number of threads */
    HANDLE h = CreateFileW(w, want | (acc == O_RDONLY ? 0 : DELETE), FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, how,
                           FILE_ATTRIBUTE_NORMAL | (dir ? FILE_FLAG_BACKUP_SEMANTICS : FILE_FLAG_OVERLAPPED) | (flags & O_DIRECT ? FILE_FLAG_NO_BUFFERING : 0), NULL);
    if (h == INVALID_HANDLE_VALUE) { ds4_win_error(GetLastError()); free(w); return -1; }
    const int fd = ds4_win_new(dir ? DS4_WIN_FOLDER : DS4_WIN_FILE, h, 0, flags);
    if (fd < 0) { CloseHandle(h); free(w); return -1; }
    fds[fd - DS4_WIN_FD].path = w;
    return fd;
}
int ds4_win_open(const char *path, int flags, ...) {
    if (path && !strcmp(path, "/dev/urandom")) return ds4_win_new(DS4_WIN_RANDOM, NULL, 0, flags);
    int twin;
    if (path && flags & O_DIRECT && sscanf(path, "/proc/self/fd/%d", &twin) == 1) return ds4_win_direct_twin(twin);
    wchar_t *w = wide_path(path);
    return w ? open_wide(w, flags) : -1;
}
/* path in the folder of a descriptor, for free() */
static char *in_folder(int dir, const char *path) {
    if (dir == AT_FDCWD || path[0] == '/' || path[0] == '\\' || (path[0] && path[1] == ':')) return _strdup(path);
    const ds4_win_file *f = ds4_win_entry(dir);
    if (!f || !f->path) { errno = ENOTDIR; return NULL; }
    char *top = narrow(f->path), *all = NULL;
    if (top && !strcmp(path, ".")) return top;
    if (top && (all = malloc(strlen(top) + strlen(path) + 2))) { strcpy(all, top); strcat(all, "\\"); strcat(all, path); }
    free(top);
    if (!all) errno = ENOMEM;
    return all;
}
int ds4_win_openat(int dir, const char *path, int flags, ...) {
    char *p = in_folder(dir, path);
    const int fd = p ? ds4_win_open(p, flags) : -1;
    const int e = errno; free(p); errno = e;
    return fd;
}
int ds4_win_dup(int fd) {
    if (!own(fd)) return _dup(fd);
    ds4_win_file *f = ds4_win_entry(fd); HANDLE h;
    if (!f) return -1;
    if (f->kind != DS4_WIN_FILE) { errno = EINVAL; return -1; }
    if (!DuplicateHandle(GetCurrentProcess(), f->h, GetCurrentProcess(), &h, 0, FALSE, DUPLICATE_SAME_ACCESS)) return ds4_win_error(GetLastError());
    const int d = ds4_win_new(DS4_WIN_FILE, h, 0, f->flags);
    if (d < 0) CloseHandle(h);
    else fds[d - DS4_WIN_FD].at = f->at;
    return d;
}

/* ---- reading and writing ---- */
/* An event for each thread, closed when it ends */
static DWORD event_slot = FLS_OUT_OF_INDEXES;
static INIT_ONCE event_once = INIT_ONCE_STATIC_INIT;
static void WINAPI event_close(void *h) { if (h) CloseHandle((HANDLE)h); }
static BOOL CALLBACK event_start(PINIT_ONCE o, void *a, void **c) { (void)o; (void)a; (void)c; event_slot = FlsAlloc(event_close); return TRUE; }
static HANDLE my_event(void) {
    InitOnceExecuteOnce(&event_once, event_start, NULL, NULL);
    HANDLE h = (HANDLE)FlsGetValue(event_slot);
    if (!h) { h = CreateEventW(NULL, TRUE, FALSE, NULL); FlsSetValue(event_slot, h); }
    return h;
}
static ssize_t moved(ds4_win_file *f, void *at, size_t n, int64_t pos, bool write) {
    const DWORD ask = n > (1u << 30) ? 1u << 30 : (DWORD)n; DWORD got = 0;
    OVERLAPPED o; memset(&o, 0, sizeof o);
    o.Offset = (DWORD)(uint64_t)pos; o.OffsetHigh = (DWORD)((uint64_t)pos >> 32); o.hEvent = my_event();
    if (!(write ? WriteFile(f->h, at, ask, NULL, &o) : ReadFile(f->h, at, ask, NULL, &o))) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        if (e != ERROR_IO_PENDING) return ds4_win_error(e);
    }
    if (!GetOverlappedResult(f->h, &o, &got, TRUE)) { const DWORD e = GetLastError(); return e == ERROR_HANDLE_EOF ? 0 : ds4_win_error(e); }
    return (ssize_t)got;
}
ssize_t ds4_win_getrandom(void *to, size_t n, unsigned flags) {
    /* RtlGenRandom, by the name it has in advapi32 */
    static BOOLEAN (WINAPI *draw)(void *, ULONG); (void)flags;
    if (!draw) { const HMODULE m = LoadLibraryW(L"advapi32.dll"); draw = m ? (BOOLEAN (WINAPI *)(void *, ULONG))(void *)GetProcAddress(m, "SystemFunction036") : NULL; }
    if (!draw || n > 0x7fffffff || !draw(to, (ULONG)n)) { errno = EIO; return -1; }
    return (ssize_t)n;
}
ssize_t ds4_win_pread(int fd, void *to, size_t n, ds4_off_t at) {
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    if (f->kind == DS4_WIN_FOLDER) { errno = EISDIR; return -1; }
    if (f->kind != DS4_WIN_FILE) { errno = ESPIPE; return -1; }
    if (at < 0) { errno = EINVAL; return -1; }
    return n ? moved(f, to, n, at, false) : 0;
}
ssize_t ds4_win_pwrite(int fd, const void *from, size_t n, ds4_off_t at) {
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    if (f->kind != DS4_WIN_FILE || at < 0) { errno = EINVAL; return -1; }
    return n ? moved(f, (void *)from, n, at, true) : 0;
}
ssize_t ds4_win_read(int fd, void *to, size_t n) {
    if (!own(fd)) return _read(fd, to, n > 0x7fffffff ? 0x7fffffffu : (unsigned)n);
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    if (f->kind == DS4_WIN_SOCKET) return ds4_win_recv(fd, to, n, 0);
    if (f->kind == DS4_WIN_RANDOM) return ds4_win_getrandom(to, n, 0);
    AcquireSRWLockExclusive(&f->at_lock);
    const ssize_t k = ds4_win_pread(fd, to, n, f->at);
    if (k > 0) f->at += k;
    ReleaseSRWLockExclusive(&f->at_lock);
    return k;
}
ssize_t ds4_win_write(int fd, const void *from, size_t n) {
    if (!own(fd)) return _write(fd, from, n > 0x7fffffff ? 0x7fffffffu : (unsigned)n);
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    if (f->kind == DS4_WIN_SOCKET) return ds4_win_send(fd, from, n, 0);
    AcquireSRWLockExclusive(&f->at_lock);
    LARGE_INTEGER end;
    if (f->flags & O_APPEND && GetFileSizeEx(f->h, &end)) f->at = end.QuadPart;
    const ssize_t k = ds4_win_pwrite(fd, from, n, f->at);
    if (k > 0) f->at += k;
    ReleaseSRWLockExclusive(&f->at_lock);
    return k;
}
ds4_off_t ds4_win_lseek(int fd, ds4_off_t at, int from) {
    if (!own(fd)) return _lseeki64(fd, at, from);
    ds4_win_file *f = ds4_win_entry(fd); LARGE_INTEGER end = {0};
    if (!f) return -1;
    if (f->kind != DS4_WIN_FILE) { errno = ESPIPE; return -1; }
    if (from == SEEK_END && !GetFileSizeEx(f->h, &end)) return ds4_win_error(GetLastError());
    AcquireSRWLockExclusive(&f->at_lock);
    const int64_t to = at + (from == SEEK_CUR ? f->at : from == SEEK_END ? end.QuadPart : 0);
    if (to >= 0) f->at = to;
    ReleaseSRWLockExclusive(&f->at_lock);
    if (to < 0) { errno = EINVAL; return -1; }
    return to;
}
int ds4_win_ftruncate(int fd, ds4_off_t n) {
    if (!own(fd)) { const errno_t e = _chsize_s(fd, n); if (e) errno = e; return e ? -1 : 0; }
    ds4_win_file *f = ds4_win_entry(fd); FILE_END_OF_FILE_INFO end;
    if (!f) return -1;
    end.EndOfFile.QuadPart = n;
    return SetFileInformationByHandle(f->h, FileEndOfFileInfo, &end, sizeof end) ? 0 : ds4_win_error(GetLastError());
}
int ds4_win_fsync(int fd) {
    if (!own(fd)) return _commit(fd);
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    if (f->kind != DS4_WIN_FILE) return 0;                              /* a folder: NTFS writes its changes in its journal */
    return FlushFileBuffers(f->h) ? 0 : ds4_win_error(GetLastError());
}
int ds4_win_flock(int fd, int how) {
    ds4_win_file *f = ds4_win_entry(fd); OVERLAPPED o;
    if (!f) return -1;
    memset(&o, 0, sizeof o); o.OffsetHigh = 0x40000000; o.hEvent = my_event();      /* far past the end: a lock of Windows forbids to read what it covers */
    if (how & LOCK_UN) return UnlockFileEx(f->h, 0, 1, 0, &o) ? 0 : ds4_win_error(GetLastError());
    for (;;) {                                                          /* asked again and again rather than left in the hands of the system: nobody waits long here */
        DWORD got, e = LockFileEx(f->h, (how & LOCK_EX ? LOCKFILE_EXCLUSIVE_LOCK : 0) | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &o) ? 0 : GetLastError();
        if (e == ERROR_IO_PENDING) e = GetOverlappedResult(f->h, &o, &got, TRUE) ? 0 : GetLastError();
        if (!e) return 0;
        if (e != ERROR_LOCK_VIOLATION || how & LOCK_NB) return ds4_win_error(e);
        Sleep(5);
    }
}
int ds4_win_fcntl(int fd, int what, ...) {
    if (!own(fd)) return 0;
    ds4_win_file *f = ds4_win_entry(fd); va_list a; int v;
    if (!f) return -1;
    va_start(a, what); v = what == F_SETFL || what == F_SETFD ? va_arg(a, int) : 0; va_end(a);
    if (what == F_GETFD) return FD_CLOEXEC;                             /* a program started from here gets none of them */
    if (what == F_GETFL) return f->flags;
    if (what == F_SETFL) {
        if (f->kind == DS4_WIN_SOCKET) { u_long on = (v & O_NONBLOCK) != 0; if (ioctlsocket(f->s, FIONBIO, &on)) return net_error(); }
        f->flags = v;
    }
    return 0;
}
int ds4_win_isatty(int fd) { return !own(fd) && _isatty(fd); }

/* ---- what a file is ---- */
static long long unix_time(FILETIME t) { return (long long)(U64(t.dwHighDateTime, t.dwLowDateTime) / 10000000u) - 11644473600ll; }
static int told(HANDLE h, struct ds4_win_stat *s) {
    BY_HANDLE_FILE_INFORMATION i;
    memset(s, 0, sizeof *s);
    if (GetFileType(h) != FILE_TYPE_DISK) { s->st_mode = 0020000 | 0600; return 0; }
    if (!GetFileInformationByHandle(h, &i)) return ds4_win_error(GetLastError());
    s->st_dev = i.dwVolumeSerialNumber; s->st_ino = U64(i.nFileIndexHigh, i.nFileIndexLow); s->st_nlink = i.nNumberOfLinks;
    s->st_mode = (i.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY ? 0040000 : 0100000) | (i.dwFileAttributes & FILE_ATTRIBUTE_READONLY ? 0555 : 0755);
    s->st_size = (long long)U64(i.nFileSizeHigh, i.nFileSizeLow);
    s->st_mtime = unix_time(i.ftLastWriteTime); s->st_ctime = unix_time(i.ftCreationTime); s->st_atime = unix_time(i.ftLastAccessTime);
    s->st_blksize = 4096;
    s->st_mtim.tv_sec = s->st_mtime; s->st_mtim.tv_nsec = (long)(U64(i.ftLastWriteTime.dwHighDateTime, i.ftLastWriteTime.dwLowDateTime) % 10000000u * 100u);
    return 0;
}
int ds4_win_futimens(int fd, const struct timespec t[2]) {
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    HANDLE h = ReOpenFile(f->h, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);     /* the file may be open for reading only */
    if (h == INVALID_HANDLE_VALUE) return ds4_win_error(GetLastError());
    FILETIME to[2];
    for (int i = 0; i < 2; i++) {
        if (!t || t[i].tv_nsec == UTIME_NOW) GetSystemTimeAsFileTime(&to[i]);
        else { const uint64_t v = (uint64_t)(t[i].tv_sec + 11644473600ll) * 10000000u + (uint64_t)t[i].tv_nsec / 100u; to[i].dwHighDateTime = (DWORD)(v >> 32); to[i].dwLowDateTime = (DWORD)v; }
    }
    const bool ok = SetFileTime(h, NULL, t && t[0].tv_nsec == UTIME_OMIT ? NULL : &to[0], t && t[1].tv_nsec == UTIME_OMIT ? NULL : &to[1]) != 0;
    const DWORD e = GetLastError();
    CloseHandle(h);
    return ok ? 0 : ds4_win_error(e);
}
static int stat_path(const char *path, struct ds4_win_stat *s, bool follow) {
    wchar_t *w = wide_path(path);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | (follow ? 0 : FILE_FLAG_OPEN_REPARSE_POINT), NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ds4_win_error(GetLastError());
    const int r = told(h, s); BY_HANDLE_FILE_INFORMATION i;
    if (!r && !follow && GetFileInformationByHandle(h, &i) && i.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) s->st_mode = 0120000 | 0777;
    CloseHandle(h);
    return r;
}
int ds4_win_stat(const char *path, struct ds4_win_stat *s) { return stat_path(path, s, true); }
int ds4_win_lstat(const char *path, struct ds4_win_stat *s) { return stat_path(path, s, false); }
int ds4_win_fstat(int fd, struct ds4_win_stat *s) {
    if (!own(fd)) { HANDLE h = (HANDLE)_get_osfhandle(fd); if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; } return told(h, s); }
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    if (f->kind != DS4_WIN_FILE && f->kind != DS4_WIN_FOLDER) { memset(s, 0, sizeof *s); s->st_mode = f->kind == DS4_WIN_SOCKET ? 0140000 : 0020000; return 0; }
    return told(f->h, s);
}
int ds4_win_fstatat(int dir, const char *path, struct ds4_win_stat *s, int flags) {
    char *p = in_folder(dir, path);
    const int r = p ? stat_path(p, s, !(flags & AT_SYMLINK_NOFOLLOW)) : -1, e = errno;
    free(p); errno = e;
    return r;
}
static int room(const wchar_t *w, struct statvfs *v) {
    ULARGE_INTEGER mine, all, left;
    if (!GetDiskFreeSpaceExW(w, &mine, &all, &left)) return ds4_win_error(GetLastError());
    v->f_frsize = v->f_bsize = 4096; v->f_bavail = mine.QuadPart / 4096; v->f_bfree = left.QuadPart / 4096; v->f_blocks = all.QuadPart / 4096;
    return 0;
}
int ds4_win_statvfs(const char *path, struct statvfs *v) { wchar_t *w = wide_path(path); const int r = w ? room(w, v) : -1; free(w); return r; }
int ds4_win_fstatvfs(int fd, struct statvfs *v) {
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return -1;
    if (f->kind != DS4_WIN_FOLDER) { errno = ENOTDIR; return -1; }
    return room(f->path, v);
}

/* ---- names ---- */
typedef struct { DWORD Flags; HANDLE RootDirectory; DWORD FileNameLength; WCHAR FileName[1]; } rename_info;
/* Where the system cannot do it as Unix (a disk that is not NTFS, Wine): a file that somebody has open leaves its name first. */
static bool aside(const wchar_t *w) {
    static volatile LONG count;
    const size_t n = wcslen(w); wchar_t *other = malloc((n + 32) * sizeof *other);
    if (!other) return false;
    swprintf(other, n + 32, L"%ls.%lx-%lx.old", w, (unsigned long)GetCurrentProcessId(), (unsigned long)InterlockedIncrement(&count));
    const bool ok = MoveFileExW(w, other, 0) != 0;
    if (ok) DeleteFileW(other);
    const DWORD e = GetLastError(); free(other); SetLastError(e);
    return ok;
}
int ds4_win_unlink(const char *path) {
    wchar_t *w = wide_path(path);
    if (!w) return -1;
    /* as Unix: the name goes at once, those who have the file open keep it (Windows 10 1709); else the plain way */
    HANDLE h = CreateFileW(w, DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    DWORD e = 0;
    if (h == INVALID_HANDLE_VALUE) e = GetLastError();
    else {
        DWORD how = 0x1 | 0x2 | 0x10;                                   /* delete, POSIX, read-only ones too */
        const BOOL gone = SetFileInformationByHandle(h, (FILE_INFO_BY_HANDLE_CLASS)21, &how, sizeof how);
        CloseHandle(h);
        if (!gone && !aside(w) && !DeleteFileW(w)) e = GetLastError();
    }
    free(w);
    return e ? ds4_win_error(e) : 0;
}
int ds4_win_rename(const char *from, const char *to) {
    wchar_t *a = wide_path(from), *b = wide_path(to); DWORD e = 0;
    if (a && b && !MoveFileExW(a, b, MOVEFILE_REPLACE_EXISTING)) {
        e = GetLastError();
        const size_t n = wcslen(b) * sizeof *b, all = sizeof(rename_info) + n; rename_info *r = e == ERROR_ACCESS_DENIED ? calloc(1, all) : NULL;      /* the old file may be open */
        HANDLE h = r ? CreateFileW(a, DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL) : INVALID_HANDLE_VALUE;
        if (h != INVALID_HANDLE_VALUE) {
            r->Flags = 0x1 | 0x2; r->FileNameLength = (DWORD)n; memcpy(r->FileName, b, n);
            if (SetFileInformationByHandle(h, (FILE_INFO_BY_HANDLE_CLASS)22, r, (DWORD)all)) e = 0;
            CloseHandle(h);
        }
        free(r);
        if (e == ERROR_ACCESS_DENIED && !(GetFileAttributesW(b) & FILE_ATTRIBUTE_DIRECTORY) && aside(b)) e = MoveFileExW(a, b, 0) ? 0 : GetLastError();
    }
    const bool bad = !a || !b; free(a); free(b);
    return bad ? -1 : e ? ds4_win_error(e) : 0;
}
int ds4_win_unlinkat(int dir, const char *path, int flags) {
    char *p = in_folder(dir, path); (void)flags;
    const int r = p ? ds4_win_unlink(p) : -1, e = errno;
    free(p); errno = e;
    return r;
}
int ds4_win_renameat(int d0, const char *from, int d1, const char *to) {
    char *a = in_folder(d0, from), *b = in_folder(d1, to);
    const int r = a && b ? ds4_win_rename(a, b) : -1, e = errno;
    free(a); free(b); errno = e;
    return r;
}
int ds4_win_mkdir(const char *path) {
    wchar_t *w = wide_path(path);
    if (!w) return -1;
    DWORD e = CreateDirectoryW(w, NULL) ? 0 : GetLastError();
    if (e == ERROR_ACCESS_DENIED && GetFileAttributesW(w) != INVALID_FILE_ATTRIBUTES) e = ERROR_ALREADY_EXISTS;      /* the root of a disk */
    free(w);
    return e ? ds4_win_error(e) : 0;
}
int ds4_win_rmdir(const char *path) { wchar_t *w = wide_path(path); const bool ok = w && RemoveDirectoryW(w); const DWORD e = GetLastError(); free(w); return !w ? -1 : ok ? 0 : ds4_win_error(e); }
int ds4_win_chdir(const char *path) { wchar_t *w = wide_path(path); const bool ok = w && SetCurrentDirectoryW(w); const DWORD e = GetLastError(); free(w); return !w ? -1 : ok ? 0 : ds4_win_error(e); }
char *ds4_win_getcwd(char *to, size_t n) {
    wchar_t w[4096]; const DWORD k = GetCurrentDirectoryW(4096, w); char *s = k && k < 4096 ? narrow(w) : NULL;
    if (!s) { errno = EIO; return NULL; }
    slashes(s);
    if (!to) return s;
    const bool fits = strlen(s) < n; if (fits) strcpy(to, s); else errno = ERANGE;
    free(s);
    return fits ? to : NULL;
}
int ds4_win_access(const char *path, int how) {
    wchar_t *w = wide_path(path);
    if (!w) return -1;
    const DWORD a = GetFileAttributesW(w), e = GetLastError(); free(w);
    if (a == INVALID_FILE_ATTRIBUTES) return ds4_win_error(e);
    if (how & W_OK && a & FILE_ATTRIBUTE_READONLY && !(a & FILE_ATTRIBUTE_DIRECTORY)) { errno = EACCES; return -1; }
    return 0;
}
char *ds4_win_realpath(const char *path, char *to) {
    wchar_t *w = wide_path(path), full[4096];
    if (!w) return NULL;
    const DWORD n = GetFullPathNameW(w, 4096, full, NULL), a = GetFileAttributesW(w), e = GetLastError(); free(w);
    if (a == INVALID_FILE_ATTRIBUTES || !n || n >= 4096) { ds4_win_error(a == INVALID_FILE_ATTRIBUTES ? e : ERROR_INVALID_NAME); return NULL; }
    char *s = narrow(full);
    if (!s) { errno = ENOMEM; return NULL; }
    slashes(s);
    if (!to) return s;
    strcpy(to, s); free(s);
    return to;
}
static bool draw_name(char *model) {
    static const char set[] = "abcdefghijklmnopqrstuvwxyz0123456789"; const size_t n = strlen(model); unsigned char r[6];
    if (n < 6 || strcmp(model + n - 6, "XXXXXX")) { errno = EINVAL; return false; }
    if (ds4_win_getrandom(r, 6, 0) != 6) return false;
    for (int i = 0; i < 6; i++) model[n - 6 + (size_t)i] = set[r[i] % 36];
    return true;
}
int ds4_win_mkstemp(char *model) {
    for (int i = 0; i < 100; i++) {
        if (!draw_name(model)) return -1;
        const int fd = ds4_win_open(model, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0 || errno != EEXIST) return fd;
        strcpy(model + strlen(model) - 6, "XXXXXX");
    }
    return -1;
}
char *ds4_win_mkdtemp(char *model) {
    for (int i = 0; i < 100; i++) {
        if (!draw_name(model)) return NULL;
        if (!ds4_win_mkdir(model)) return model;
        if (errno != EEXIST) return NULL;
        strcpy(model + strlen(model) - 6, "XXXXXX");
    }
    return NULL;
}

/* ---- streams ---- */
/* `how` of fopen; everything shared, deleting too, as on Unix; bytes as they are */
FILE *ds4_win_fopen(const char *path, const char *how) {
    const bool more = strchr(how, '+') != NULL, reads = how[0] == 'r'; const char kind = how[0];
    if (kind != 'r' && kind != 'w' && kind != 'a') { errno = EINVAL; return NULL; }
    wchar_t *w = wide_path(path);
    if (!w) return NULL;
    char mode[4] = {kind, 'b', more ? '+' : 0, 0};
    const DWORD want = reads && !more ? GENERIC_READ : more ? GENERIC_READ | GENERIC_WRITE : GENERIC_WRITE;
    HANDLE h = CreateFileW(w, want, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, reads ? OPEN_EXISTING : strchr(how, 'x') ? CREATE_NEW : kind == 'w' ? CREATE_ALWAYS : OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    const DWORD e = GetLastError();
    const bool folder = h == INVALID_HANDLE_VALUE && e == ERROR_ACCESS_DENIED && GetFileAttributesW(w) != INVALID_FILE_ATTRIBUTES && GetFileAttributesW(w) & FILE_ATTRIBUTE_DIRECTORY;
    free(w);
    if (h == INVALID_HANDLE_VALUE) { ds4_win_error(e); if (folder) errno = EISDIR; return NULL; }
    const int fd = _open_osfhandle((intptr_t)h, _O_BINARY | (kind == 'a' ? _O_APPEND : 0) | (reads && !more ? _O_RDONLY : 0));
    if (fd < 0) { CloseHandle(h); return NULL; }
    FILE *f = _fdopen(fd, mode);
    if (!f) _close(fd);
    return f;
}
int ds4_win_remove(const char *path) {
    struct ds4_win_stat s;
    return !ds4_win_lstat(path, &s) && S_ISDIR(s.st_mode) ? ds4_win_rmdir(path) : ds4_win_unlink(path);
}
FILE *ds4_win_fdopen(int fd, const char *how) {
    char mode[8]; snprintf(mode, sizeof mode, "%c%sb", how[0], strchr(how, '+') ? "+" : "");
    if (!own(fd)) return _fdopen(fd, mode);
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return NULL;
    if (f->kind != DS4_WIN_FILE || !f->path) { errno = EINVAL; return NULL; }
    /* the C library wants a handle that waits: the file is opened again, by its name */
    const DWORD want = how[0] == 'r' && !strchr(how, '+') ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE;
    HANDLE h = CreateFileW(f->path, want, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { ds4_win_error(GetLastError()); return NULL; }
    const int c = _open_osfhandle((intptr_t)h, _O_BINARY | (how[0] == 'a' ? _O_APPEND : 0));
    if (c < 0) { CloseHandle(h); return NULL; }
    FILE *s = _fdopen(c, mode);
    if (!s) { _close(c); return NULL; }
    if (f->at) _fseeki64(s, f->at, SEEK_SET);
    ds4_win_close(fd);
    return s;
}
/* A stream on memory: a temporary file that Windows keeps in its cache, copied back when it is closed. */
static struct { FILE *f; void *at; size_t n; } mems[16];
static SRWLOCK mems_lock = SRWLOCK_INIT;
FILE *ds4_win_fmemopen(void *at, size_t n, const char *how) {
    wchar_t dir[MAX_PATH + 2], name[MAX_PATH + 2];
    if (!GetTempPathW(MAX_PATH + 1, dir) || !GetTempFileNameW(dir, L"ds4", 0, name)) { ds4_win_error(GetLastError()); return NULL; }
    HANDLE h = CreateFileW(name, GENERIC_READ | GENERIC_WRITE | DELETE, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
    if (h == INVALID_HANDLE_VALUE) { ds4_win_error(GetLastError()); return NULL; }
    const int fd = _open_osfhandle((intptr_t)h, _O_BINARY); FILE *f = fd < 0 ? NULL : _fdopen(fd, "w+b");
    if (!f) { if (fd < 0) CloseHandle(h); else _close(fd); return NULL; }
    if (how[0] == 'r') { if (fwrite(at, 1, n, f) != n || fflush(f)) { (fclose)(f); errno = ENOSPC; return NULL; } _fseeki64(f, 0, SEEK_SET); return f; }
    AcquireSRWLockExclusive(&mems_lock);
    int i = 0; while (i < 16 && mems[i].f) i++;
    if (i < 16) { mems[i].f = f; mems[i].at = at; mems[i].n = n; }
    ReleaseSRWLockExclusive(&mems_lock);
    if (i == 16) { (fclose)(f); errno = EMFILE; return NULL; }
    return f;
}
int ds4_win_fclose(FILE *f) {
    void *at = NULL; size_t n = 0; int bad = 0;
    AcquireSRWLockExclusive(&mems_lock);
    for (int i = 0; i < 16; i++) if (f && mems[i].f == f) { at = mems[i].at; n = mems[i].n; mems[i].f = NULL; }
    ReleaseSRWLockExclusive(&mems_lock);
    if (at) {
        bad = fflush(f); const long long k = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
        if (k < 0 || (unsigned long long)k > n || fread(at, 1, (size_t)k, f) != (size_t)k) { bad = 1; errno = ENOSPC; }
        else if ((size_t)k < n) ((char *)at)[k] = 0;                    /* as glibc: a zero after what was written */
    }
    return (fclose)(f) || bad ? EOF : 0;
}
int ds4_win_dprintf(int fd, const char *how, ...) {
    char b[4096]; va_list a; va_start(a, how); const int n = vsnprintf(b, sizeof b, how, a); va_end(a);
    return n < 0 || n >= (int)sizeof b ? -1 : (int)ds4_win_write(fd, b, (size_t)n);
}

/* ---- folders ---- */
struct ds4_win_dir { HANDLE h; WIN32_FIND_DATAW d; bool first; int fd; struct ds4_win_dirent e; };
static DS4_WIN_DIR *list_wide(const wchar_t *path, int fd) {
    const size_t n = wcslen(path); wchar_t *all = malloc((n + 3) * sizeof *all); DS4_WIN_DIR *d = calloc(1, sizeof *d);
    if (!all || !d) { free(all); free(d); errno = ENOMEM; return NULL; }
    wcscpy(all, path); wcscat(all, n && (path[n - 1] == L'/' || path[n - 1] == L'\\') ? L"*" : L"\\*");
    d->h = FindFirstFileW(all, &d->d); d->first = true; d->fd = fd;
    const DWORD e = GetLastError(); free(all);
    if (d->h == INVALID_HANDLE_VALUE) { free(d); ds4_win_error(e); return NULL; }
    return d;
}
DS4_WIN_DIR *ds4_win_opendir(const char *path) {
    wchar_t *w = wide_path(path);
    if (!w) return NULL;
    const DWORD a = GetFileAttributesW(w); DS4_WIN_DIR *d = NULL;
    if (a == INVALID_FILE_ATTRIBUTES) errno = ENOENT; else if (!(a & FILE_ATTRIBUTE_DIRECTORY)) errno = ENOTDIR; else d = list_wide(w, -1);
    const int e = errno; free(w); errno = e;
    return d;
}
DS4_WIN_DIR *ds4_win_fdopendir(int fd) {
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return NULL;
    if (f->kind != DS4_WIN_FOLDER) { errno = ENOTDIR; return NULL; }
    return list_wide(f->path, fd);
}
struct ds4_win_dirent *ds4_win_readdir(DS4_WIN_DIR *d) {
    if (!d->first && !FindNextFileW(d->h, &d->d)) { if (GetLastError() != ERROR_NO_MORE_FILES) ds4_win_error(GetLastError()); return NULL; }
    d->first = false;
    d->e.d_type = d->d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY ? 4 : 8;
    if (!WideCharToMultiByte(CP_UTF8, 0, d->d.cFileName, -1, d->e.d_name, sizeof d->e.d_name, NULL, NULL)) { errno = ENAMETOOLONG; return NULL; }
    return &d->e;
}
int ds4_win_closedir(DS4_WIN_DIR *d) { FindClose(d->h); if (d->fd >= 0) ds4_win_close(d->fd); free(d); return 0; }

/* ---- mappings ----
 * Windows takes views back whole: the end of one that is given back is only forgotten, its pages were never read.  A file goes in a
 * reserved range by giving the range back first and reserving what is left of it after: done at the start, by one thread. */
typedef struct { char *at; size_t n; int kind; } view;                  /* 1: a file, 2: memory, 3: reserved */
static view *views; static size_t n_views, cap_views;
static SRWLOCK views_lock = SRWLOCK_INIT;
static bool keep_view(char *at, size_t n, int kind) {
    if (n_views == cap_views) { const size_t c = cap_views ? 2 * cap_views : 64; view *v = realloc(views, c * sizeof *v); if (!v) return false; views = v; cap_views = c; }
    views[n_views++] = (view){at, n, kind};
    return true;
}
static void let_go(size_t i) {
    if (views[i].kind == 1) UnmapViewOfFile(views[i].at); else VirtualFree(views[i].at, 0, MEM_RELEASE);
    views[i] = views[--n_views];
}
static void *map_file(char *at, size_t n, int prot, int flags, int fd, int64_t from) {
    ds4_win_file *f = ds4_win_entry(fd);
    if (!f) return MAP_FAILED;
    if (f->kind != DS4_WIN_FILE) { errno = ENODEV; return MAP_FAILED; }
    LARGE_INTEGER size;
    if (!GetFileSizeEx(f->h, &size)) { ds4_win_error(GetLastError()); return MAP_FAILED; }
    const int64_t skew = from % DS4_WIN_MAP_STEP;                       /* Unix takes pages of 4 KiB: the view begins before, and the place given is inside */
    if (from < 0 || from % 4096 || from >= size.QuadPart || (at && skew)) { errno = EINVAL; return MAP_FAILED; }
    if (from + (int64_t)n > size.QuadPart) n = (size_t)(size.QuadPart - from);      /* the last page of Unix goes on past the end: Windows gives it too */
    const bool shared = flags & MAP_SHARED, writes = prot & PROT_WRITE;
    HANDLE m = CreateFileMappingW(f->h, NULL, writes ? (shared ? PAGE_READWRITE : PAGE_WRITECOPY) : PAGE_READONLY, 0, 0, NULL);
    if (!m) { ds4_win_error(GetLastError()); return MAP_FAILED; }
    char *const v = MapViewOfFileEx(m, writes ? (shared ? FILE_MAP_WRITE : FILE_MAP_COPY) : FILE_MAP_READ, (DWORD)((uint64_t)(from - skew) >> 32), (DWORD)(from - skew), n + (size_t)skew, at);
    const DWORD e = GetLastError(); CloseHandle(m);
    if (!v) { ds4_win_error(e); return MAP_FAILED; }
    if (!keep_view(v, n + (size_t)skew, 1)) { UnmapViewOfFile(v); errno = ENOMEM; return MAP_FAILED; }
    return v + skew;
}
void *ds4_win_mmap(void *at, size_t n, int prot, int flags, int fd, ds4_off_t from) {
    if (!n) { errno = EINVAL; return MAP_FAILED; }
    if (fd >= DS4_WIN_FD) { const ds4_win_file *f = ds4_win_entry(fd); if (f && f->kind == DS4_WIN_RING) return ds4_win_uring_map(fd, from); }
    AcquireSRWLockExclusive(&views_lock);
    void *got = MAP_FAILED;
    if (flags & MAP_ANONYMOUS) {
        char *const p = flags & MAP_FIXED ? NULL : VirtualAlloc(NULL, n, prot == PROT_NONE ? MEM_RESERVE : MEM_RESERVE | MEM_COMMIT, prot == PROT_NONE ? PAGE_NOACCESS : prot & PROT_WRITE ? PAGE_READWRITE : PAGE_READONLY);
        if (flags & MAP_FIXED) errno = EINVAL;
        else if (!p) ds4_win_error(GetLastError());
        else if (!keep_view(p, n, prot == PROT_NONE ? 3 : 2)) { VirtualFree(p, 0, MEM_RELEASE); errno = ENOMEM; }
        else got = p;
    } else if (flags & MAP_FIXED) {
        size_t i = 0; char *const p = at;
        while (i < n_views && !(views[i].kind == 3 && p >= views[i].at && p + n <= views[i].at + views[i].n)) i++;
        if (i == n_views || (uintptr_t)p % DS4_WIN_MAP_STEP) errno = EINVAL;
        else {
            const view r = views[i];
            let_go(i);
            got = map_file(p, n, prot, flags, fd, from);
            /* what is before and after goes back to being reserved: nobody else may come between the parts */
            char *const next = p + (n + DS4_WIN_MAP_STEP - 1) / DS4_WIN_MAP_STEP * DS4_WIN_MAP_STEP, *const end = r.at + r.n; const int e = errno;
            if (p > r.at && VirtualAlloc(r.at, (size_t)(p - r.at), MEM_RESERVE, PAGE_NOACCESS)) keep_view(r.at, (size_t)(p - r.at), 3);
            if (next < end) { if (VirtualAlloc(next, (size_t)(end - next), MEM_RESERVE, PAGE_NOACCESS)) keep_view(next, (size_t)(end - next), 3); }
            errno = e;
        }
    } else got = map_file(NULL, n, prot, flags, fd, from);
    ReleaseSRWLockExclusive(&views_lock);
    return got;
}
int ds4_win_munmap(void *at, size_t n) {
    if (ds4_win_uring_unmap(at)) return 0;
    char *const p = at, *const end = p + n; bool any = false;
    AcquireSRWLockExclusive(&views_lock);
    for (size_t i = 0; i < n_views;) {
        view *v = &views[i]; char *const stop = v->at + v->n;
        const bool skewed = v->kind == 1 && p > v->at && (size_t)(p - v->at) < DS4_WIN_MAP_STEP && end >= stop && (uintptr_t)v->at / DS4_WIN_MAP_STEP == (uintptr_t)p / DS4_WIN_MAP_STEP;
        if (stop <= p || v->at >= end) { i++; continue; }
        any = true;
        if ((p <= v->at || skewed) && end >= stop) { let_go(i); continue; }
        if (p > v->at && end >= stop) v->n = (size_t)(p - v->at);       /* the end of a view: forgotten */
        i++;
    }
    ReleaseSRWLockExclusive(&views_lock);
    if (!any && (uintptr_t)at % 4096) { errno = EINVAL; return -1; }
    return 0;
}
int ds4_win_madvise(void *at, size_t n, int how) {
    typedef struct { void *VirtualAddress; SIZE_T NumberOfBytes; } range;
    typedef BOOL (WINAPI *prefetch)(HANDLE, ULONG_PTR, range *, ULONG);
    static prefetch ask; static bool looked;
    if (!n) return 0;
    if (how == MADV_DONTNEED) { (void)VirtualUnlock(at, n); return 0; } /* pages that are not locked leave the working set */
    if (how != MADV_WILLNEED) return 0;
    if (!looked) { ask = (prefetch)(void *)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"); looked = true; }
    range r = {at, n};
    if (ask) (void)ask(GetCurrentProcess(), 1, &r, 0);
    return 0;
}
int ds4_win_mlock(const void *at, size_t n) {
    static SRWLOCK l = SRWLOCK_INIT; SIZE_T low, high; DWORD flags;
    if (VirtualLock((void *)at, n)) return 0;
    /* what a process may lock is the least size of its working set, small at first */
    AcquireSRWLockExclusive(&l);
    BOOL ok = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &low, &high, &flags) &&
              SetProcessWorkingSetSizeEx(GetCurrentProcess(), low + n + (16u << 20), high + n + (32u << 20), QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE) &&
              VirtualLock((void *)at, n);
    const DWORD e = GetLastError();
    ReleaseSRWLockExclusive(&l);
    return ok ? 0 : ds4_win_error(e);
}
int ds4_win_munlock(const void *at, size_t n) { return VirtualUnlock((void *)at, n) ? 0 : ds4_win_error(GetLastError()); }

/* ---- memory of the machine ---- */
static MEMORYSTATUSEX memory(void) { MEMORYSTATUSEX m; memset(&m, 0, sizeof m); m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m; }
/* Pages of files that can be dropped count as free, as in MemAvailable.  What may still be promised (ullAvailPageFile) is left out: the page
 * file of Windows grows when it is asked to, and the memory of the card is counted in the promise too. */
uint64_t ds4_win_memory_free(void) { return memory().ullAvailPhys; }
uint64_t ds4_win_memory_all(void) { return memory().ullTotalPhys; }
uint64_t ds4_win_memory_own(void) {
    PROCESS_MEMORY_COUNTERS_EX c; memset(&c, 0, sizeof c); c.cb = sizeof c;
    return GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&c, sizeof c) ? (c.PagefileUsage < c.WorkingSetSize ? c.PagefileUsage : c.WorkingSetSize) : 0;
}
static uint64_t mib_of(const char *name) {
    const char *const v = ds4_win_getenv(name); char *end;
    const unsigned long long n = v && *v ? strtoull(v, &end, 10) : 0;
    return n && !*end && n < (1ull << 40) ? (uint64_t)n << 20 : 0;
}
uint64_t ds4_win_memory_cap_left(void) {
    const uint64_t cap = mib_of("DS4_WIN_RAM_CAP_MIB"), own = ds4_win_memory_own();
    return !cap ? UINT64_MAX : cap > own ? cap - own : 0;
}
uint64_t ds4_win_pin_limit(void) { const uint64_t asked = mib_of("DS4_WIN_PIN_MAX_MIB"); return asked ? asked : ds4_win_memory_all() / 2; }
static volatile LONG64 g_pinned;
uint64_t ds4_win_pin_used(void) { return (uint64_t)InterlockedCompareExchange64(&g_pinned, 0, 0); }
uint64_t ds4_win_pin_take(uint64_t bytes) {
    const uint64_t limit = ds4_win_pin_limit();
    for (;;) {
        const uint64_t used = ds4_win_pin_used(), left = used < limit ? limit - used : 0, n = bytes < left ? bytes : left;
        if (!n || InterlockedCompareExchange64(&g_pinned, (LONG64)(used + n), (LONG64)used) == (LONG64)used) return n;
    }
}
void ds4_win_pin_give(uint64_t bytes) { InterlockedExchangeAdd64(&g_pinned, -(LONG64)bytes); }
void *ds4_win_pages(uint64_t bytes) { return VirtualAlloc(NULL, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }
void ds4_win_pages_free(void *p) { if (p) VirtualFree(p, 0, MEM_RELEASE); }
long ds4_win_sysconf(int what) {
    SYSTEM_INFO i;
    switch (what) {
    case _SC_PAGESIZE: GetSystemInfo(&i); return (long)i.dwPageSize;
    case _SC_NPROCESSORS_ONLN: return (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    case _SC_PHYS_PAGES: return (long)(ds4_win_memory_all() / 4096);
    case _SC_AVPHYS_PAGES: return (long)(memory().ullAvailPhys / 4096);
    }
    errno = EINVAL;
    return -1;
}

/* ---- time ---- */
int ds4_win_clock_gettime(int which, struct timespec *t) {
    if (which == CLOCK_MONOTONIC) {
        static LARGE_INTEGER f; LARGE_INTEGER c;
        if (!f.QuadPart) QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&c);
        t->tv_sec = (time_t)(c.QuadPart / f.QuadPart); t->tv_nsec = (long)(c.QuadPart % f.QuadPart * 1000000000ll / f.QuadPart);
        return 0;
    }
    FILETIME f; GetSystemTimePreciseAsFileTime(&f);
    const uint64_t v = U64(f.dwHighDateTime, f.dwLowDateTime) - 116444736000000000ull;
    t->tv_sec = (time_t)(v / 10000000u); t->tv_nsec = (long)(v % 10000000u * 100u);
    return 0;
}
int ds4_win_gettimeofday(struct ds4_win_timeval *t, void *none) { struct timespec s; (void)none; ds4_win_clock_gettime(CLOCK_REALTIME, &s); t->tv_sec = (long)s.tv_sec; t->tv_usec = s.tv_nsec / 1000; return 0; }
int ds4_win_usleep(unsigned long long us) {
    static __thread HANDLE timer; LARGE_INTEGER f, a, b;
    if (us < 200) {                                                     /* shorter than what Windows can wait */
        QueryPerformanceFrequency(&f); QueryPerformanceCounter(&a);
        do { if (!SwitchToThread()) YieldProcessor(); QueryPerformanceCounter(&b); } while ((unsigned long long)((b.QuadPart - a.QuadPart) * 1000000 / f.QuadPart) < us);
        return 0;
    }
    if (!timer) timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    if (!timer) timer = CreateWaitableTimerExW(NULL, NULL, 0, TIMER_ALL_ACCESS);
    a.QuadPart = -(LONGLONG)(us * 10);
    if (timer && SetWaitableTimer(timer, &a, 0, NULL, NULL, FALSE)) WaitForSingleObject(timer, INFINITE);
    else Sleep((DWORD)((us + 999) / 1000));
    return 0;
}
int ds4_win_nanosleep(const struct timespec *t, struct timespec *left) {
    if (left) { left->tv_sec = 0; left->tv_nsec = 0; }
    return ds4_win_usleep((unsigned long long)t->tv_sec * 1000000ull + ((unsigned long long)t->tv_nsec + 999u) / 1000u);
}
struct tm *ds4_win_localtime_r(const time_t *t, struct tm *to) { return localtime_s(to, t) ? NULL : to; }
struct tm *ds4_win_gmtime_r(const time_t *t, struct tm *to) { return gmtime_s(to, t) ? NULL : to; }

/* ---- environment and strings ---- */
char *ds4_win_getenv(const char *name) {
    /* the plain value when it is ASCII, as almost always; else UTF-8, kept: the caller may hold it for ever */
    char *plain = (getenv)(name); const unsigned char *p = (const unsigned char *)plain;
    if (!plain) return NULL;
    while (*p && *p < 128 && *p != '?') p++;
    if (!*p) return plain;
    static struct { char *name, *value; } kept[64]; static int n; static SRWLOCK l = SRWLOCK_INIT;
    wchar_t *w = wide(name); const wchar_t *v = w ? _wgetenv(w) : NULL; char *u = v ? narrow(v) : NULL; free(w);
    if (!u) return plain;
    AcquireSRWLockExclusive(&l);
    for (int i = 0; i < n; i++) if (!strcmp(kept[i].name, name) && !strcmp(kept[i].value, u)) { char *const same = kept[i].value; ReleaseSRWLockExclusive(&l); free(u); return same; }
    char *const copy = n < 64 ? _strdup(name) : NULL;
    if (copy) { kept[n].name = copy; kept[n++].value = u; }
    ReleaseSRWLockExclusive(&l);
    return u;
}
int ds4_win_setenv(const char *name, const char *value, int over) {
    if (!over && ds4_win_getenv(name)) return 0;
    wchar_t *n = wide(name), *v = wide(value); const errno_t e = n && v ? _wputenv_s(n, v) : ENOMEM;
    free(n); free(v);
    if (e) errno = e;
    return e ? -1 : 0;
}
int ds4_win_unsetenv(const char *name) { return ds4_win_setenv(name, "", 1); }
int ds4_win_getpid(void) { return (int)GetCurrentProcessId(); }
void *ds4_win_memmem(const void *in, size_t n, const void *what, size_t k) {
    const char *p = in, *const w = what;
    if (!k) return (void *)in;
    for (const char *const end = p + n; (size_t)(end - p) >= k; p++) {
        p = memchr(p, w[0], (size_t)(end - p) - k + 1);
        if (!p) return NULL;
        if (!memcmp(p, w, k)) return (void *)p;
    }
    return NULL;
}
char *ds4_win_strndup(const char *s, size_t n) { const size_t k = strnlen(s, n); char *r = malloc(k + 1); if (r) { memcpy(r, s, k); r[k] = 0; } return r; }
char *ds4_win_strcasestr(const char *s, const char *what) { const size_t k = strlen(what); for (; ; s++) { if (!_strnicmp(s, what, k)) return (char *)s; if (!*s) return NULL; } }
ssize_t ds4_win_getline(char **line, size_t *cap, FILE *f) {
    size_t n = 0; int c;
    while ((c = fgetc(f)) != EOF) {
        if (n + 2 > *cap || !*line) { const size_t want = *cap ? 2 * *cap : 128; char *p = realloc(*line, want); if (!p) { errno = ENOMEM; return -1; } *line = p; *cap = want; }
        (*line)[n++] = (char)c;
        if (c == '\n') break;
    }
    if (!n) return -1;
    (*line)[n] = 0;
    return (ssize_t)n;
}

/* ---- stopping ---- */
static void (*on_int)(int), (*on_term)(int);
static BOOL WINAPI console_said(DWORD what) {
    void (*const go)(int) = what == CTRL_C_EVENT || what == CTRL_BREAK_EVENT ? on_int : on_term;
    if (!go || go == SIG_IGN) return go == SIG_IGN;
    go(what == CTRL_C_EVENT || what == CTRL_BREAK_EVENT ? SIGINT : SIGTERM);
    if (what != CTRL_C_EVENT && what != CTRL_BREAK_EVENT) Sleep(30000);  /* Windows ends the process when this returns, or after 5 s: the time to save */
    return TRUE;
}
static DWORD WINAPI stop_wait(void *event) { WaitForSingleObject((HANDLE)event, INFINITE); if (on_term) on_term(SIGTERM); return 0; }
int ds4_win_sigaction(int sig, const struct ds4_win_sigaction *now, struct ds4_win_sigaction *was) {
    static bool on, waits;
    if (sig != SIGINT && sig != SIGTERM) { if (was) memset(was, 0, sizeof *was); return 0; }
    void (**const at)(int) = sig == SIGINT ? &on_int : &on_term;
    if (was) { memset(was, 0, sizeof *was); was->sa_handler = *at; }
    if (!now) return 0;
    *at = now->sa_handler;
    if (!on) on = SetConsoleCtrlHandler(console_said, TRUE);
    if (sig == SIGTERM && !waits) {
        wchar_t name[64]; swprintf(name, 64, L"Local\\ds4-stop-%lu", (unsigned long)GetCurrentProcessId());
        HANDLE e = CreateEventW(NULL, TRUE, FALSE, name), t = e ? CreateThread(NULL, 65536, stop_wait, e, 0, NULL) : NULL;
        if (t) CloseHandle(t);
        waits = true;
    }
    return 0;
}

int ds4_win_ask_stop(int pid) {
    wchar_t name[64]; swprintf(name, 64, L"Local\\ds4-stop-%lu", (unsigned long)pid);
    HANDLE e = OpenEventW(EVENT_MODIFY_STATE, FALSE, name);
    if (!e) return ds4_win_error(GetLastError());
    const BOOL ok = SetEvent(e); CloseHandle(e);
    return ok ? 0 : ds4_win_error(GetLastError());
}

/* ---- threads ---- */
struct ds4_win_thread { HANDLE h; void *(*go)(void *); void *arg, *result; volatile LONG holds; };
static __thread struct ds4_win_thread *me;
static void thread_drop(struct ds4_win_thread *t) { if (!InterlockedDecrement(&t->holds)) { if (t->h) CloseHandle(t->h); free(t); } }
static unsigned __stdcall thread_main(void *p) { struct ds4_win_thread *t = p; me = t; t->result = t->go(t->arg); me = NULL; thread_drop(t); return 0; }
int pthread_create(pthread_t *to, const pthread_attr_t *a, void *(*go)(void *), void *arg) {
    struct ds4_win_thread *t = calloc(1, sizeof *t);
    if (!t) return EAGAIN;
    t->go = go; t->arg = arg; t->holds = 2;
    /* 8 MiB as on Linux: only reserved */
    t->h = (HANDLE)_beginthreadex(NULL, (unsigned)(a && a->stack ? a->stack : 8u << 20), thread_main, t, STACK_SIZE_PARAM_IS_A_RESERVATION | CREATE_SUSPENDED, NULL);
    if (!t->h) { free(t); return EAGAIN; }
    *to = t;
    const bool alone = a && a->detached; HANDLE h = t->h;
    ResumeThread(h);
    if (alone) thread_drop(t);
    return 0;
}
int pthread_join(pthread_t t, void **result) { if (WaitForSingleObject(t->h, INFINITE) != WAIT_OBJECT_0) return EINVAL; if (result) *result = t->result; thread_drop(t); return 0; }
int pthread_detach(pthread_t t) { thread_drop(t); return 0; }
pthread_t pthread_self(void) {
    if (!me && (me = calloc(1, sizeof *me))) me->holds = 1;             /* a thread that was not made here, the first one for instance */
    return me;
}
int pthread_equal(pthread_t a, pthread_t b) { return a == b; }
int pthread_once(pthread_once_t *o, void (*go)(void)) {
    const long s = InterlockedCompareExchange(&o->state, 1, 0);
    if (!s) { go(); InterlockedExchange(&o->state, 2); }
    else while (InterlockedCompareExchange(&o->state, 2, 2) != 2) Sleep(0);
    return 0;
}
#define SLIM(m) ((PSRWLOCK)&(m)->lock)
int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a) { memset(m, 0, sizeof *m); m->again = a ? a->again : 0; return 0; }
int pthread_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }
static bool mine_already(pthread_mutex_t *m) { if (!m->again || m->owner != (long)GetCurrentThreadId()) return false; m->depth++; return true; }
static int taken(pthread_mutex_t *m) { if (m->again) { m->owner = (long)GetCurrentThreadId(); m->depth = 1; } return 0; }
int pthread_mutex_lock(pthread_mutex_t *m) { if (mine_already(m)) return 0; AcquireSRWLockExclusive(SLIM(m)); return taken(m); }
int pthread_mutex_trylock(pthread_mutex_t *m) { return mine_already(m) ? 0 : TryAcquireSRWLockExclusive(SLIM(m)) ? taken(m) : EBUSY; }
int pthread_mutex_unlock(pthread_mutex_t *m) { if (m->again && --m->depth) return 0; m->owner = 0; ReleaseSRWLockExclusive(SLIM(m)); return 0; }
static DWORD ms_until(const struct timespec *t) {
    struct timespec now; ds4_win_clock_gettime(CLOCK_REALTIME, &now);
    const double d = (double)(t->tv_sec - now.tv_sec) * 1e3 + (double)(t->tv_nsec - now.tv_nsec) / 1e6;
    return d <= 0 ? 0 : d > 1e9 ? 1000000000u : (DWORD)d + 1u;          /* never before the time */
}
int pthread_mutex_timedlock(pthread_mutex_t *m, const struct timespec *until) {
    for (;;) { if (!pthread_mutex_trylock(m)) return 0; if (!ms_until(until)) return ETIMEDOUT; ds4_win_usleep(500); }
}
int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a) { (void)a; c->cv = NULL; return 0; }
int pthread_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }
int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) { m->owner = 0; SleepConditionVariableSRW((PCONDITION_VARIABLE)&c->cv, SLIM(m), INFINITE, 0); return taken(m); }
int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *until) {
    const DWORD ms = ms_until(until);
    if (!ms) return ETIMEDOUT;
    m->owner = 0;
    const BOOL woken = SleepConditionVariableSRW((PCONDITION_VARIABLE)&c->cv, SLIM(m), ms, 0);
    (void)taken(m);
    return woken ? 0 : ETIMEDOUT;
}
int pthread_cond_signal(pthread_cond_t *c) { WakeConditionVariable((PCONDITION_VARIABLE)&c->cv); return 0; }
int pthread_cond_broadcast(pthread_cond_t *c) { WakeAllConditionVariable((PCONDITION_VARIABLE)&c->cv); return 0; }

/* ---- sockets ---- */
static void net_start(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT; BOOL first; WSADATA d;
    if (InitOnceBeginInitialize(&once, 0, &first, NULL) && first) { WSAStartup(MAKEWORD(2, 2), &d); InitOnceComplete(&once, 0, NULL); }
}
static SOCKET sock(int fd) { const ds4_win_file *f = ds4_win_entry(fd); if (f && f->kind == DS4_WIN_SOCKET) return f->s; WSASetLastError(WSAENOTSOCK); return INVALID_SOCKET; }
static int new_socket(SOCKET s) {
    if (s == INVALID_SOCKET) return net_error();
    SetHandleInformation((HANDLE)s, HANDLE_FLAG_INHERIT, 0);
    const int fd = ds4_win_new(DS4_WIN_SOCKET, NULL, s, 0);
    if (fd < 0) closesocket(s);
    return fd;
}
int ds4_win_socket(int family, int type, int protocol) { net_start(); return new_socket(WSASocketW(family, type, protocol, NULL, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT)); }
int ds4_win_bind(int fd, const struct sockaddr *a, socklen_t n) { return bind(sock(fd), a, (int)n) ? net_error() : 0; }
int ds4_win_listen(int fd, int wait) { return listen(sock(fd), wait) ? net_error() : 0; }
int ds4_win_accept(int fd, struct sockaddr *a, socklen_t *n) { int k = n ? (int)*n : 0; const int r = new_socket(accept(sock(fd), a, n ? &k : NULL)); if (n) *n = (socklen_t)k; return r; }
int ds4_win_connect(int fd, const struct sockaddr *a, socklen_t n) { return connect(sock(fd), a, (int)n) ? net_error() : 0; }
int ds4_win_getsockname(int fd, struct sockaddr *a, socklen_t *n) { int k = (int)*n; const int r = getsockname(sock(fd), a, &k); *n = (socklen_t)k; return r ? net_error() : 0; }
int ds4_win_setsockopt(int fd, int level, int what, const void *value, socklen_t n) {
    DWORD ms; const int one = 1;
    if (level == SOL_SOCKET && (what == SO_RCVTIMEO || what == SO_SNDTIMEO) && n == sizeof(struct ds4_win_timeval)) {
        const struct ds4_win_timeval *t = value; ms = (DWORD)t->tv_sec * 1000u + (DWORD)(t->tv_usec + 999) / 1000u; value = &ms; n = sizeof ms;      /* milliseconds here */
    } else if (level == SOL_SOCKET && what == SO_REUSEADDR) { what = SO_EXCLUSIVEADDRUSE; value = &one; n = sizeof one; }      /* that name lets another program steal the port on Windows */
    return setsockopt(sock(fd), level, what, value, (int)n) ? net_error() : 0;
}
int ds4_win_getsockopt(int fd, int level, int what, void *value, socklen_t *n) { int k = (int)*n; const int r = getsockopt(sock(fd), level, what, value, &k); *n = (socklen_t)k; return r ? net_error() : 0; }
int ds4_win_shutdown(int fd, int how) { return shutdown(sock(fd), how) ? net_error() : 0; }
ssize_t ds4_win_send(int fd, const void *from, size_t n, int flags) {
    const int k = send(sock(fd), from, n > 0x40000000 ? 0x40000000 : (int)n, flags & ~MSG_DONTWAIT);
    return k < 0 ? net_error() : k;
}
ssize_t ds4_win_recv(int fd, void *to, size_t n, int flags) {
    const SOCKET s = sock(fd);
    if (flags & MSG_DONTWAIT) { WSAPOLLFD p = {s, POLLRDNORM, 0}; if (WSAPoll(&p, 1, 0) == 0) { errno = EAGAIN; return -1; } }
    const int k = recv(s, to, n > 0x40000000 ? 0x40000000 : (int)n, flags & ~MSG_DONTWAIT);
    return k < 0 ? net_error() : k;
}
int ds4_win_poll(struct pollfd *p, unsigned long n, int ms) {
    struct ours { int fd; short events, revents; } *const q = (struct ours *)p; WSAPOLLFD few[16], *w = n > 16 ? malloc(n * sizeof *w) : few;
    if (!w) { errno = ENOMEM; return -1; }
    if (!n) { ds4_win_usleep((unsigned long long)ms * 1000u); return 0; }
    for (unsigned long i = 0; i < n; i++) { w[i].fd = q[i].fd < 0 ? INVALID_SOCKET : sock(q[i].fd); w[i].events = q[i].events & (POLLRDNORM | POLLRDBAND | POLLWRNORM); w[i].revents = 0; }
    int r = WSAPoll(w, n, ms);
    if (r < 0) {                                                        /* one of them was closed: said in its place, as on Unix */
        net_error(); r = 0;
        for (unsigned long i = 0; i < n; i++) if (w[i].fd == INVALID_SOCKET || WSAPoll(&w[i], 1, 0) < 0) { w[i].revents = POLLNVAL; r++; }
        if (!r) { if (w != few) free(w); return -1; }
    }
    for (unsigned long i = 0; i < n; i++) q[i].revents = w[i].revents & POLLRDNORM ? (short)(w[i].revents | (q[i].events & 0x0100)) : w[i].revents;
    if (w != few) free(w);
    return r;
}
int ds4_win_socketpair(int family, int type, int protocol, int to[2]) {
    struct sockaddr_in a; socklen_t n = sizeof a; (void)family; (void)protocol;
    memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const int l = ds4_win_socket(AF_INET, type, 0); const int one = 1;
    to[0] = to[1] = -1;
    if (l >= 0 && !ds4_win_bind(l, (struct sockaddr *)&a, sizeof a) && !ds4_win_listen(l, 1) && !ds4_win_getsockname(l, (struct sockaddr *)&a, &n) &&
        (to[0] = ds4_win_socket(AF_INET, type, 0)) >= 0 && !ds4_win_connect(to[0], (struct sockaddr *)&a, sizeof a)) to[1] = ds4_win_accept(l, NULL, NULL);
    const int e = errno;
    if (l >= 0) ds4_win_close(l);
    if (to[1] < 0) { if (to[0] >= 0) ds4_win_close(to[0]); errno = e; return -1; }
    for (int i = 0; i < 2; i++) ds4_win_setsockopt(to[i], IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return 0;
}
int ds4_win_getaddrinfo(const char *host, const char *port, const struct addrinfo *hint, struct addrinfo **to) { net_start(); return getaddrinfo(host, port, hint, to); }
void ds4_win_freeaddrinfo(struct addrinfo *a) { freeaddrinfo(a); }
const char *ds4_win_gai_strerror(int e) { return e == WSAHOST_NOT_FOUND ? "no such host" : "the network does not answer"; }
int ds4_win_inet_pton(int family, const char *text, void *to) { net_start(); return InetPtonA(family, text, to); }
const char *ds4_win_inet_ntop(int family, const void *a, char *to, socklen_t n) { net_start(); return InetNtopA(family, (void *)a, to, n); }

/* ---- the start ---- */
void ds4_win_begin(void) {
    static bool done; DWORD mode;
    if (done) return;
    done = true;
    net_start();
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
    SetConsoleOutputCP(CP_UTF8);
    _setmode(0, _O_BINARY); _setmode(1, _O_BINARY); _setmode(2, _O_BINARY);
    setvbuf(stderr, NULL, _IONBF, 0);
    for (int i = 0; i < 2; i++) { HANDLE h = GetStdHandle(i ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE); if (GetConsoleMode(h, &mode)) SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING); }
}
char **ds4_win_arguments(int *n) {
    wchar_t **w = CommandLineToArgvW(GetCommandLineW(), n); char **v = w ? calloc((size_t)*n + 1, sizeof *v) : NULL;
    for (int i = 0; v && i < *n; i++) {
        v[i] = narrow(w[i]);
        /* the engine looks for the folder of a file after its last '/' */
        if (v[i] && strchr(v[i], '\\') && GetFileAttributesW(w[i]) != INVALID_FILE_ATTRIBUTES) slashes(v[i]);
    }
    return v;
}

/* ---- the processor ---- */
#ifdef __GNUC__
static void cpuid(int to[4], int leaf) { __asm__ volatile("cpuid" : "=a"(to[0]), "=b"(to[1]), "=c"(to[2]), "=d"(to[3]) : "a"(leaf), "c"(0)); }
#else
#include <intrin.h>
static void cpuid(int to[4], int leaf) { __cpuidex(to, leaf, 0); }
#endif
int ds4_win_cpu_has(const char *what) {
    int a[4] = {0}, b[4] = {0}, top[4] = {0};
    cpuid(top, 0); cpuid(a, 1);
    if (top[0] >= 7) cpuid(b, 7);
    if (!IsProcessorFeaturePresent(39)) return 0;            /* PF_AVX_INSTRUCTIONS_AVAILABLE: Windows keeps the wide registers */
    if (!strcmp(what, "avx2")) return b[1] >> 5 & 1;
    if (!strcmp(what, "bmi2")) return b[1] >> 8 & 1;
    if (!strcmp(what, "fma"))  return a[2] >> 12 & 1;
    if (!strcmp(what, "f16c")) return a[2] >> 29 & 1;
    return 0;
}
