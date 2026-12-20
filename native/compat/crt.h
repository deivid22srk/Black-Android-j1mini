#pragma once
// included before every host source by CMake: the SDK's kernel/memory.cpp calls ftruncate, which glibc's headers bring
// along and bionic's do not
#include <unistd.h>

// memfd_create is in bionic from Android 11 (API 30); Android 10's kernels have the call, so a build for API 29 makes
// it itself, for the guest memory kernel/memory.cpp maps twice.
//
// J1 mini fork: that assumption is false on the target. The SM-J105B's kernel (3.10-era, LineageOS Android 10)
// returns ENOSYS for memfd_create -- measured on the device in milestone M0 (syscall 385 -> fd=-1). So when the
// syscall fails, fall back to an anonymous regular file: O_TMPFILE where the filesystem takes it, else a
// created-and-unlinked file in a writable directory. A regular file keeps the semantics guest memory needs
// (ftruncate + MAP_SHARED mapped twice); /dev/ashmem does not offer ftruncate, so it is not used here.
// Note: this wrapper only exists below API 30, which is the J1 mini build (minSdk 29). An API 30+ build on a
// kernel without memfd_create would still fail inside bionic.
#if defined(__ANDROID__) && __ANDROID_API__ < 30
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <android/log.h>

inline int memfd_create(const char* name, unsigned int flags) {
    int fd = int(syscall(__NR_memfd_create, name, flags));
    if (fd >= 0) return fd;
    int saved = errno;
    if (saved != ENOSYS && saved != EINVAL) return -1;  // a real error, not a missing syscall
    const int cloexec = (flags & 1u /* MFD_CLOEXEC */) ? O_CLOEXEC : 0;
    // M4 diagnosis: TMPDIR is usually unset in an Android app process and /data/local/tmp + "." are
    // outside the app sandbox (SELinux denies both), so the first fallback list could never succeed
    // in the real app -- fd<0 aborted guest Init before any rotation candidate was tried. The app's
    // own cache/files dirs are writable; O_TMPFILE there keeps memfd semantics.
    const char* dirs[] = {getenv("TMPDIR"), getenv("HOME"),
                          "/data/user/0/com.racas.black/cache", "/data/data/com.racas.black/cache",
                          "/data/user/0/com.racas.black/files", "/data/data/com.racas.black/files",
                          "/storage/emulated/0/Android/data/com.racas.black/files",
                          "/data/local/tmp", "."};
    for (const char* dir : dirs) {
        if (!dir || !*dir) continue;
#ifdef O_TMPFILE
        fd = open(dir, O_TMPFILE | O_RDWR | cloexec, 0600);
        if (fd >= 0) {
            __android_log_print(ANDROID_LOG_INFO, "BLACK", "memory: memfd fallback O_TMPFILE in %s", dir);
            return fd;
        }
#endif
        char path[256];
        snprintf(path, sizeof(path), "%s/.black-guest-%ld", dir, long(getpid()));
        fd = open(path, O_CREAT | O_EXCL | O_RDWR | cloexec, 0600);
        if (fd >= 0) {
            unlink(path);  // anonymous from here on, like a memfd
            __android_log_print(ANDROID_LOG_INFO, "BLACK", "memory: memfd fallback unlinked file in %s", dir);
            return fd;
        }
        __android_log_print(ANDROID_LOG_WARN, "BLACK", "memory: memfd fallback failed in %s: %s", dir, strerror(errno));
    }
    errno = saved;
    return -1;
}
#endif
