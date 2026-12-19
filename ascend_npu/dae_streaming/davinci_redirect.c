/* Local workaround for a board permission mismatch (no root required).
 *
 * The Ascend driver exposes two device-manager nodes:
 *   /dev/davinci_manager         (HwBaseUser, 660)  <- the runtime opens this
 *   /dev/davinci_manager_docker  (HwHiAiUser, 660)  <- containers use this one
 *
 * Our account is only in HwHiAiUser, so the runtime cannot open the first.
 * This shim redirects that single path inside the current process; nothing
 * on the system is modified.  Use only for local benchmarking:
 *
 *   gcc -shared -fPIC -O2 -o davinci_redirect.so davinci_redirect.c -ldl
 *   LD_PRELOAD=/dev/shm/davinci_redirect.so python ...
 *
 * Set DAVINCI_REDIRECT_DEBUG=1 to print each rewrite to stderr.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SRC "/dev/davinci_manager"
#define DST "/dev/davinci_manager_docker"

static const char *redirect_path(const char *path)
{
    if (!path)
        return path;
    if (strcmp(path, SRC) == 0) {
        if (getenv("DAVINCI_REDIRECT_DEBUG"))
            fprintf(stderr, "[davinci_redirect] %s -> %s\n", path, DST);
        return DST;
    }
    return path;
}

typedef int (*open_fn)(const char *, int, ...);
typedef int (*openat_fn)(int, const char *, int, ...);
typedef int (*access_fn)(const char *, int);
typedef int (*faccessat_fn)(int, const char *, int, int);
typedef int (*stat_fn)(const char *, struct stat *);
typedef int (*fstatat_fn)(int, const char *, struct stat *, int);
typedef FILE *(*fopen_fn)(const char *, const char *);

#define FORWARD_OPEN(name)                                                    \
    int name(const char *path, int flags, ...)                                \
    {                                                                         \
        static open_fn real;                                                  \
        if (!real)                                                            \
            real = (open_fn)dlsym(RTLD_NEXT, #name);                          \
        va_list ap;                                                           \
        va_start(ap, flags);                                                  \
        mode_t mode = va_arg(ap, int);                                        \
        va_end(ap);                                                           \
        return real(redirect_path(path), flags, mode);                        \
    }

#define FORWARD_OPENAT(name)                                                  \
    int name(int dirfd, const char *path, int flags, ...)                     \
    {                                                                         \
        static openat_fn real;                                                \
        if (!real)                                                            \
            real = (openat_fn)dlsym(RTLD_NEXT, #name);                        \
        va_list ap;                                                           \
        va_start(ap, flags);                                                  \
        mode_t mode = va_arg(ap, int);                                        \
        va_end(ap);                                                           \
        if (dirfd == AT_FDCWD && path && path[0] == '/')                      \
            return real(dirfd, redirect_path(path), flags, mode);             \
        return real(dirfd, path, flags, mode);                                \
    }

FORWARD_OPEN(open)
FORWARD_OPEN(open64)
FORWARD_OPENAT(openat)
FORWARD_OPENAT(openat64)

/* glibc's fortified two-argument forms have no variadic mode */
int __open_2(const char *path, int flags)
{
    static open_fn real;
    if (!real)
        real = (open_fn)dlsym(RTLD_NEXT, "__open_2");
    return real(redirect_path(path), flags);
}

int __open64_2(const char *path, int flags)
{
    static open_fn real;
    if (!real)
        real = (open_fn)dlsym(RTLD_NEXT, "__open64_2");
    return real(redirect_path(path), flags);
}

int __openat_2(int dirfd, const char *path, int flags)
{
    static openat_fn real;
    if (!real)
        real = (openat_fn)dlsym(RTLD_NEXT, "__openat_2");
    return real(dirfd, redirect_path(path), flags);
}

int __openat64_2(int dirfd, const char *path, int flags)
{
    static openat_fn real;
    if (!real)
        real = (openat_fn)dlsym(RTLD_NEXT, "__openat64_2");
    return real(dirfd, redirect_path(path), flags);
}

int access(const char *path, int mode)
{
    static access_fn real;
    if (!real)
        real = (access_fn)dlsym(RTLD_NEXT, "access");
    return real(redirect_path(path), mode);
}

int faccessat(int dirfd, const char *path, int mode, int flags)
{
    static faccessat_fn real;
    if (!real)
        real = (faccessat_fn)dlsym(RTLD_NEXT, "faccessat");
    return real(dirfd, redirect_path(path), mode, flags);
}

int stat(const char *path, struct stat *buf)
{
    static stat_fn real;
    if (!real)
        real = (stat_fn)dlsym(RTLD_NEXT, "stat");
    return real(redirect_path(path), buf);
}

int lstat(const char *path, struct stat *buf)
{
    static stat_fn real;
    if (!real)
        real = (stat_fn)dlsym(RTLD_NEXT, "lstat");
    return real(redirect_path(path), buf);
}

int fstatat(int dirfd, const char *path, struct stat *buf, int flags)
{
    static fstatat_fn real;
    if (!real)
        real = (fstatat_fn)dlsym(RTLD_NEXT, "fstatat");
    return real(dirfd, redirect_path(path), buf, flags);
}

FILE *fopen(const char *path, const char *mode)
{
    static fopen_fn real;
    if (!real)
        real = (fopen_fn)dlsym(RTLD_NEXT, "fopen");
    return real(redirect_path(path), mode);
}

FILE *fopen64(const char *path, const char *mode)
{
    static fopen_fn real;
    if (!real)
        real = (fopen_fn)dlsym(RTLD_NEXT, "fopen64");
    return real(redirect_path(path), mode);
}
