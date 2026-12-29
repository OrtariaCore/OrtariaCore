/* The names of Unix, for the callers of ds4_win.h.  Nothing of the C library is declared after this: see ds4_win.h. */
/* May be included again, by a test that took some of them away. */
#define timeval ds4_win_timeval
#ifdef __cplusplus
#define open(...)      ds4_win_open(__VA_ARGS__)
#define close(...)     ds4_win_close(__VA_ARGS__)
#if !defined(__CUDACC__) && !defined(__CUDA__) && !defined(__HIPCC__) && !defined(__HIP__)      /* a kernel has a read() of its own */
#define read(...)      ds4_win_read(__VA_ARGS__)
#define write(...)     ds4_win_write(__VA_ARGS__)
#endif
#else                                                      /* also the members of that name, such as the hooks of the cache */
#define open  ds4_win_open
#define close ds4_win_close
#define read  ds4_win_read
#define write ds4_win_write
#endif
#undef O_TEXT                                              /* a name of ds4_glimmer_guide.c */
#define futimens(...)  ds4_win_futimens(__VA_ARGS__)
#define getpagesize()  4096
#define openat(...)    ds4_win_openat(__VA_ARGS__)
#define dup(...)       ds4_win_dup(__VA_ARGS__)
#define pread(...)     ds4_win_pread(__VA_ARGS__)
#define pwrite(...)    ds4_win_pwrite(__VA_ARGS__)
#define lseek(...)     ds4_win_lseek(__VA_ARGS__)
#define ftruncate(...) ds4_win_ftruncate(__VA_ARGS__)
#define fsync(...)     ds4_win_fsync(__VA_ARGS__)
#define fdatasync(...) ds4_win_fsync(__VA_ARGS__)
#define flock(...)     ds4_win_flock(__VA_ARGS__)
#define fcntl(...)     ds4_win_fcntl(__VA_ARGS__)
#define isatty(...)    ds4_win_isatty(__VA_ARGS__)
#undef stat
#undef fstat
#undef lstat
#define stat           ds4_win_stat                        /* the structure and the function */
#define fstat(...)     ds4_win_fstat(__VA_ARGS__)
#define lstat(...)     ds4_win_lstat(__VA_ARGS__)
#define fstatat(...)   ds4_win_fstatat(__VA_ARGS__)
#define statvfs(...)   ds4_win_statvfs(__VA_ARGS__)
#define fstatvfs(...)  ds4_win_fstatvfs(__VA_ARGS__)
#define unlink(...)    ds4_win_unlink(__VA_ARGS__)
#ifndef __cplusplus                                         /* std::remove() */
#define remove(...)    ds4_win_remove(__VA_ARGS__)
#endif
#define unlinkat(...)  ds4_win_unlinkat(__VA_ARGS__)
#define rename(...)    ds4_win_rename(__VA_ARGS__)
#define renameat(...)  ds4_win_renameat(__VA_ARGS__)
#define mkdir(p, m)    ds4_win_mkdir(p)
#define rmdir(...)     ds4_win_rmdir(__VA_ARGS__)
#define chdir(...)     ds4_win_chdir(__VA_ARGS__)
#define getcwd(...)    ds4_win_getcwd(__VA_ARGS__)
#define access(...)    ds4_win_access(__VA_ARGS__)
#define realpath(...)  ds4_win_realpath(__VA_ARGS__)
#define mkstemp(...)   ds4_win_mkstemp(__VA_ARGS__)
#define mkdtemp(...)   ds4_win_mkdtemp(__VA_ARGS__)
#define fopen(...)     ds4_win_fopen(__VA_ARGS__)
#define fdopen(...)    ds4_win_fdopen(__VA_ARGS__)
#define fmemopen(...)  ds4_win_fmemopen(__VA_ARGS__)
#define fclose(...)    ds4_win_fclose(__VA_ARGS__)
#define dprintf(...)   ds4_win_dprintf(__VA_ARGS__)
#define fileno(...)    _fileno(__VA_ARGS__)
#undef fseeko
#undef ftello
#define fseeko(...)    _fseeki64(__VA_ARGS__)
#define ftello(...)    _ftelli64(__VA_ARGS__)
#define fchmod(f, m)   0                                   /* the folder of a user is private by its place */
#define geteuid()      0u                                  /* and st_uid is 0 */
#define getuid()       0u
#define posix_fadvise(f, a, n, h) ((void)(f), (void)(a), (void)(n), 0)      /* pages of files that nobody uses are counted free by Windows */
#define dirent ds4_win_dirent
#define DIR DS4_WIN_DIR
#define opendir(...)   ds4_win_opendir(__VA_ARGS__)
#define fdopendir(...) ds4_win_fdopendir(__VA_ARGS__)
#define readdir(...)   ds4_win_readdir(__VA_ARGS__)
#define closedir(...)  ds4_win_closedir(__VA_ARGS__)
#define mmap(...)          ds4_win_mmap(__VA_ARGS__)
#define munmap(...)        ds4_win_munmap(__VA_ARGS__)
#define madvise(...)       ds4_win_madvise(__VA_ARGS__)
#define posix_madvise(...) ds4_win_madvise(__VA_ARGS__)
#define mlock(...)         ds4_win_mlock(__VA_ARGS__)
#define munlock(...)       ds4_win_munlock(__VA_ARGS__)
#define sysconf(...)       ds4_win_sysconf(__VA_ARGS__)
#undef clock_gettime
#undef localtime_r
#undef gmtime_r
#undef strcasecmp
#undef strncasecmp
#define clock_gettime(...) ds4_win_clock_gettime(__VA_ARGS__)
#define gettimeofday(...)  ds4_win_gettimeofday(__VA_ARGS__)
#define nanosleep(...)     ds4_win_nanosleep(__VA_ARGS__)
#define usleep(...)        ds4_win_usleep(__VA_ARGS__)
#define sleep(s)           ds4_win_usleep((s) * 1000000ull)
#define localtime_r(...)   ds4_win_localtime_r(__VA_ARGS__)
#define gmtime_r(...)      ds4_win_gmtime_r(__VA_ARGS__)
#define getenv(...)        ds4_win_getenv(__VA_ARGS__)
#define setenv(...)        ds4_win_setenv(__VA_ARGS__)
#define unsetenv(...)      ds4_win_unsetenv(__VA_ARGS__)
#define getpid()           ds4_win_getpid()
#define memmem(...)        ds4_win_memmem(__VA_ARGS__)
#define strndup(...)       ds4_win_strndup(__VA_ARGS__)
#define strcasestr(...)    ds4_win_strcasestr(__VA_ARGS__)
#define getline(...)       ds4_win_getline(__VA_ARGS__)
#define strdup(...)        _strdup(__VA_ARGS__)
#define strcasecmp(...)    _stricmp(__VA_ARGS__)
#define strncasecmp(...)   _strnicmp(__VA_ARGS__)
#define getrandom(...) ds4_win_getrandom(__VA_ARGS__)
#undef sigset_t
#define sigset_t ds4_win_sigset
#define sigaction ds4_win_sigaction
#undef sigemptyset
#define sigemptyset(s) (*(s) = 0)
#define signal(s, h) ((s) == SIGPIPE ? SIG_IGN : (signal)(s, h))      /* a closed socket is an error of send() here */
#define alarm(s) 0                                         /* a guard of the tests */
#define syscall(...) ds4_win_syscall(__VA_ARGS__)
#if !defined(__cplusplus) && !defined(DS4_WIN_OWN_MAIN)
#define main ds4_win_user_main
#endif
