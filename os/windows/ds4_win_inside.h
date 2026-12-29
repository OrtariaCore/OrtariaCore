/* Shared by ds4_win.c and ds4_win_uring.c: the table of descriptors.  After windows.h. */
#pragma once
#include <stdbool.h>
#include "ds4_win.h"
enum { DS4_WIN_NONE, DS4_WIN_FILE, DS4_WIN_FOLDER, DS4_WIN_SOCKET, DS4_WIN_RANDOM, DS4_WIN_RING };
typedef struct { volatile int kind; HANDLE h; SOCKET s; int flags; int64_t at; SRWLOCK at_lock; wchar_t *path; void *ring; } ds4_win_file;
ds4_win_file *ds4_win_entry(int fd);
int ds4_win_new(int kind, HANDLE h, SOCKET s, int flags);
int ds4_win_error(DWORD e);                                             /* sets errno, -1 */
HANDLE ds4_win_reopen(HANDLE h, DWORD extra);
char **ds4_win_arguments(int *n);
ssize_t ds4_win_send(int fd, const void *from, size_t n, int flags);
ssize_t ds4_win_recv(int fd, void *to, size_t n, int flags);
bool ds4_win_uring_unmap(void *at);
