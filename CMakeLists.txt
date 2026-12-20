# Black (original Xbox), statically recompiled, as an Android library: libmain.so, loaded by SDL's activity.
# The x86 code is recompiled on the PC first (build.bat): this build takes generated/game as it is, with the SDK's
# portable runtime, the game's sources in src and the Android host in native.

# J1 mini fork (armeabi-v7a, Mali-400 GLES2, 959 MB): two extra modes, see README-J1MINI.md.
#   BLACK_STUB=ON          no game code: libmain.so is native/stub_main.cpp only (SDL window + GLES2 triangle).
#                          Turns itself on when generated/game or the xbe is absent, instead of the upstream
#                          fatal error, so CI can build an installable APK before any default.xbe exists.
#   BLACK_FULL_STUB=ON     full SHARED link (host+runtime+GLES2) against stub generated code, no game.
#   BLACK_COMPILE_ONLY=ON  compile-check the full host + SDK runtime for the target ABI against stub generated
#                          code (native/stub_generated), as an OBJECT library: no link, nothing runnable.
# On armeabi-v7a the Vulkan backend is excluded and native/gles2_backend.cpp (milestone M2) provides
# gpu::CreateBackend() instead, with EGL/GLESv2 linked. Its HLSL->GLSL ES translation is still a
# stub, so a full armeabi-v7a link exists but draws flat until that lands (M2-BACKEND-GLES2.md).

cmake_minimum_required(VERSION 3.22)
project(black_android LANGUAGES C CXX)

option(BLACK_STUB "Build the no-game stub libmain.so" OFF)
option(BLACK_COMPILE_ONLY "Compile-check host+runtime objects only, no link" OFF)
option(BLACK_FULL_STUB "Full host+runtime+GLES2 backend SHARED link against stub generated code (no game)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(REPO ${CMAKE_CURRENT_SOURCE_DIR})
set(NATIVE ${CMAKE_CURRENT_SOURCE_DIR}/native)
set(GAME ${CMAKE_CURRENT_SOURCE_DIR}/src)  # the game's hooks, sound, Direct3D 8 and settings

# the recompiled code and the xbe it came from (checked early: the stub needs neither the SDK nor glslang)
set(XBE_GENERATED ${REPO}/generated/game CACHE PATH "the recompiled code of default.xbe")
set(XBE_IMAGE ${REPO}/assets/default.xbe CACHE FILEPATH "the xbe it was recompiled from")
set(GEN ${XBE_GENERATED})
set(XBE ${XBE_IMAGE})
set(BLACK_HAVE_GAME OFF)
if(EXISTS ${GEN}/x86_func_mapping.cpp AND EXISTS ${XBE})
    set(BLACK_HAVE_GAME ON)
endif()
if(BLACK_FULL_STUB)
    # full link against native/stub_generated: suppress the no-game auto-stub below
    set(BLACK_STUB OFF)
    message(STATUS "BLACK_FULL_STUB: linking full host+runtime against stub generated code (no game code)")
endif()
if(NOT BLACK_HAVE_GAME AND NOT BLACK_COMPILE_ONLY AND NOT BLACK_STUB AND NOT BLACK_FULL_STUB)
    message(STATUS "No recompiled code (generated/game or assets/default.xbe missing): BLACK_STUB on. "
                   "Put the game in assets/ or iso/ and run build.bat for the full build.")
    set(BLACK_STUB ON)
endif()
# armeabi-v7a means the J1 mini: no Vulkan, OpenGL ES 2.0
set(BLACK_GLES2 OFF)
if(ANDROID_ABI STREQUAL "armeabi-v7a")
    set(BLACK_GLES2 ON)
endif()

# SDL3 first: the stub needs only SDL, the full build fetches the rest below
set(SDL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/SDL)
if(NOT EXISTS ${SDL_DIR}/CMakeLists.txt)
    message(FATAL_ERROR "SDL3 is missing from ${SDL_DIR}: the Gradle build clones it")
endif()
set(SDL_SHARED ON CACHE BOOL "" FORCE)
set(SDL_STATIC OFF CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_RENDER OFF CACHE BOOL "" FORCE)
set(SDL_GPU OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
add_subdirectory(${SDL_DIR} ${CMAKE_CURRENT_BINARY_DIR}/SDL EXCLUDE_FROM_ALL)

if(BLACK_STUB AND NOT BLACK_COMPILE_ONLY)
    add_library(main SHARED ${NATIVE}/stub_main.cpp)
    target_compile_options(main PRIVATE -fno-strict-aliasing -fsigned-char)
if(BLACK_GLES2)
    target_compile_definitions(main PRIVATE BLACK_GLES2 IMGUI_IMPL_OPENGL_ES2)
endif()
    target_link_libraries(main PRIVATE SDL3::SDL3 EGL GLESv2 android log)
    return()
endif()

# the SDK: sdk/ in the repo, a checkout beside it, else downloaded
include(FetchContent)
if(EXISTS ${REPO}/sdk/cmake/XbeRecomp.cmake)
    set(SDK ${REPO}/sdk)
elseif(EXISTS ${REPO}/../XboxXBE-Recomp/cmake/XbeRecomp.cmake)
    get_filename_component(SDK ${REPO}/../XboxXBE-Recomp ABSOLUTE)
else()
    # pinned: the SDK's main moved to game code built into a DLL at first start (Windows), which this port's
    # recompiler step and libmain.so do not take; this is the commit v1.5.0 was built with
    FetchContent_Declare(xbe_sdk GIT_REPOSITORY https://github.com/TGP482/XboxXBE-Recomp.git
                         GIT_TAG 99078b119b5d5e0d1d6afb1390e29437c0c984c0)
    FetchContent_MakeAvailable(xbe_sdk)
    set(SDK ${xbe_sdk_SOURCE_DIR})
endif()

# J1 mini: the SDK runtime's gpu/shaders.cpp multiplies in unsigned __int128 (line 560 at the pinned
# commit), which armv7 clang rejects outright -- the first real 64-bit wall in the runtime, found by
# the host-compile-probe in CI run 1. Without forking the SDK, patch the downloaded copy at configure
# time: the 128-bit product becomes a 32-bit-limb decomposition yielding the same hi/lo pair, wrapped
# in a tiny local struct so the likely uses of the result -- (uint64_t)r for the low half and r >> 64
# for the high half -- keep compiling unchanged. Any other use (arithmetic, comparison, other shifts)
# will fail loudly in the probe, which is the signal to look at the real context. Idempotent via the
# marker comment; if the pattern is absent (SDK moved), warn instead of failing silently. Only the
# FetchContent copy under the build dir is touched: a local sdk/ or sibling checkout is left alone.
if(BLACK_GLES2 AND DEFINED xbe_sdk_SOURCE_DIR)
    set(_shaders_cpp ${SDK}/runtime/gpu/shaders.cpp)
    if(EXISTS ${_shaders_cpp})
        file(READ ${_shaders_cpp} _shaders_src)
        if(_shaders_src MATCHES "BLACK_J1MINI_U128_PATCH")
            message(STATUS "J1 mini: SDK shaders.cpp __int128 patch already applied")
        elseif(_shaders_src MATCHES "unsigned __int128 r = static_cast<unsigned __int128>\\(a\\) \\* b;")
            string(REPLACE
                "unsigned __int128 r = static_cast<unsigned __int128>(a) * b;"
                "/* BLACK_J1MINI_U128_PATCH: armv7 has no __int128; same product via 32-bit limbs */ struct BlackU128 { uint64_t lo, hi; constexpr operator uint64_t() const { return lo; } constexpr BlackU128 operator>>(int s) const { return s >= 64 ? BlackU128{hi >> (s - 64), 0} : BlackU128{(lo >> s) | (hi << (64 - s)), hi >> s}; } }; const BlackU128 r = [&] { const uint64_t al = uint32_t(a), ah = a >> 32, bl = uint32_t(b), bh = b >> 32; const uint64_t ll = al * bl, lh = al * bh, hl = ah * bl, hh = ah * bh; const uint64_t mid = (ll >> 32) + uint32_t(lh) + uint32_t(hl); return BlackU128{(mid << 32) | uint32_t(ll), hh + (lh >> 32) + (hl >> 32) + (mid >> 32)}; }();"
                _shaders_src "${_shaders_src}")
            file(WRITE ${_shaders_cpp} "${_shaders_src}")
            message(STATUS "J1 mini: patched SDK shaders.cpp __int128 multiply for armv7")
        else()
            message(WARNING "J1 mini: SDK shaders.cpp has no known __int128 pattern to patch; "
                            "armv7 compile will fail there if the SDK still uses __int128. "
                            "Inspect ${_shaders_cpp} around the multiply and update the patch.")
        endif()
    else()
        message(WARNING "J1 mini: ${_shaders_cpp} not found; __int128 patch skipped")
    endif()
endif()

# Second __int128 use in the SDK runtime: kernel/rtl.cpp:146 (run 6; an earlier patch aimed at
# cpu/rtl.cpp with a guessed pattern and was skipped with its WARNING -- the real file is kernel/).
# The real line keeps only the high half, then shifts it further:
#   uint64_t q = uint64_t((unsigned __int128)u * m >> 64) >> (a[4] & 0xFF);
# Same treatment as shaders.cpp: 32-bit-limb mulhi yielding uint64_t, final shift preserved,
# idempotent marker, WARNING if the pattern moved. Only the FetchContent copy is touched.
if(BLACK_GLES2 AND DEFINED xbe_sdk_SOURCE_DIR)
    set(_rtl_cpp ${SDK}/runtime/kernel/rtl.cpp)
    if(EXISTS ${_rtl_cpp})
        file(READ ${_rtl_cpp} _rtl_src)
        if(_rtl_src MATCHES "BLACK_J1MINI_U128_PATCH_RTL")
            message(STATUS "J1 mini: SDK kernel/rtl.cpp __int128 patch already applied")
        elseif(_rtl_src MATCHES "uint64_t q = uint64_t\\(\\(unsigned __int128\\)u \\* m >> 64\\) >> \\(a\\[4\\] & 0xFF\\);")
            string(REPLACE
                "uint64_t q = uint64_t((unsigned __int128)u * m >> 64) >> (a[4] & 0xFF);"
                "/* BLACK_J1MINI_U128_PATCH_RTL: armv7 has no __int128; mulhi via 32-bit limbs */ uint64_t q = [&] { const uint64_t al = uint32_t(u), ah = u >> 32, bl = uint32_t(m), bh = m >> 32; const uint64_t ll = al * bl, lh = al * bh, hl = ah * bl, hh = ah * bh; const uint64_t mid = (ll >> 32) + uint32_t(lh) + uint32_t(hl); return hh + (lh >> 32) + (hl >> 32) + (mid >> 32); }() >> (a[4] & 0xFF);"
                _rtl_src "${_rtl_src}")
            file(WRITE ${_rtl_cpp} "${_rtl_src}")
            message(STATUS "J1 mini: patched SDK kernel/rtl.cpp __int128 mulhi for armv7")
        else()
            message(WARNING "J1 mini: SDK kernel/rtl.cpp has no known __int128 pattern to patch; "
                            "armv7 compile will fail there if the SDK still uses __int128. "
                            "Inspect ${_rtl_cpp} around the multiply and update the patch.")
        endif()
    else()
        message(WARNING "J1 mini: ${_rtl_cpp} not found; rtl __int128 patch skipped")
    endif()
endif()

# SDK harness/compat/winsock2.h:74 (run 8): its recvfrom wrapper calls ::recvfrom, which is ambiguous
# on bionic with _FORTIFY_SOURCE=2 -- sys/socket.h declares both the plain and the fortified
# (__pass_object_size) overload, and neither wins. Route the wrapper through the raw syscall instead,
# which has exactly one meaning. Same treatment as the __int128 patches: only the FetchContent copy,
# idempotent marker, WARNING if the pattern moved. Uncertainty: the log shows the one line and its
# candidates, not the whole header; if unistd/syscall headers are not already included, the inserted
# includes cover it, and any sibling wrapper (sendto etc.) hitting the same ambiguity will be named
# by the probe next.
if(BLACK_GLES2 AND DEFINED xbe_sdk_SOURCE_DIR)
    set(_winsock_h ${SDK}/harness/compat/winsock2.h)
    if(EXISTS ${_winsock_h})
        file(READ ${_winsock_h} _winsock_src)
        if(_winsock_src MATCHES "BLACK_J1MINI_RECVFROM_PATCH")
            message(STATUS "J1 mini: SDK winsock2.h recvfrom patch already applied")
        elseif(_winsock_src MATCHES "ssize_t r = ::recvfrom\\(s, b, size_t\\(len\\), f, a, &n\\);")
            string(REPLACE
                "ssize_t r = ::recvfrom(s, b, size_t(len), f, a, &n);"
                "/* BLACK_J1MINI_RECVFROM_PATCH: ::recvfrom ambiguous under bionic fortify; raw syscall */ ssize_t r = ssize_t(syscall(SYS_recvfrom, s, b, size_t(len), f, a, &n));"
                _winsock_src "${_winsock_src}")
            string(PREPEND _winsock_src "#include <sys/syscall.h>\n#include <unistd.h>\n")
            file(WRITE ${_winsock_h} "${_winsock_src}")
            message(STATUS "J1 mini: patched SDK winsock2.h recvfrom ambiguity for bionic")
        else()
            message(WARNING "J1 mini: SDK winsock2.h has no known recvfrom pattern to patch; "
                            "armv7 compile may fail there on the ambiguous ::recvfrom call. "
                            "Inspect ${_winsock_h} around recvfrom and update the patch.")
        endif()
    else()
        message(WARNING "J1 mini: ${_winsock_h} not found; recvfrom patch skipped")
    endif()
endif()

# Guest memory on arm32 (M4 wall, real log on the J1: "could not reserve the 4 GB guest space").
# The SDK reserves a 4 GB PROT_NONE window and accesses guest memory as base + (uint32_t)va
# (x86_ops.h X86_MEM*, kernel::HostPtr), which cannot exist in a 32-bit process. But that same
# arithmetic wraps modulo 2^32, so a chosen base ROTATES the guest space inside the host space:
# only the guest ranges actually used need host windows at (base + va) mod 2^32. Those are the
# low window (image + user heap + system pool + stacks, capped/moved below: 0..0x18000000), the
# contiguous physical window 0x80000000+64MB and its write-combine alias 0xF0000000+64MB (same
# memfd backing, as upstream). Init tries candidate bases, reserving each window PROT_NONE with
# an exact-address check (mmap hint + verify, never MAP_FIXED over existing mappings), so a
# candidate colliding with host libs/heap/stack is rejected safely and the next is tried.
# Commit/Decommit refuse ranges outside the windows instead of mprotect-ing host memory.
# Guest VAs outside the windows fault at unmapped host addresses -- diagnosable, never silent.
if(BLACK_GLES2 AND DEFINED xbe_sdk_SOURCE_DIR)
    set(_mem_h ${SDK}/runtime/kernel/memory.h)
    set(_mem_cpp ${SDK}/runtime/kernel/memory.cpp)
    if(EXISTS ${_mem_h} AND EXISTS ${_mem_cpp})
        file(READ ${_mem_h} _mem_h_src)
        if(_mem_h_src MATCHES "BLACK_J1MINI_GUEST_ROTATION")
            message(STATUS "J1 mini: SDK memory.h guest-rotation patch already applied")
        else()
            string(REPLACE "constexpr uint32_t kUserHigh = 0x7FFE0000;"
                "constexpr uint32_t kUserHigh = 0x07FE0000;  // BLACK_J1MINI_GUEST_ROTATION: user heap capped inside the low window"
                _mem_h_src "${_mem_h_src}")
            string(REPLACE "constexpr uint32_t kSystemBase = 0xB0000000;"
                "constexpr uint32_t kSystemBase = 0x08000000;  // BLACK_J1MINI_GUEST_ROTATION: moved into the low window"
                _mem_h_src "${_mem_h_src}")
            string(REPLACE "constexpr uint32_t kSystemSize = 0x10000000;"
                "constexpr uint32_t kSystemSize = 0x02000000;"
                _mem_h_src "${_mem_h_src}")
            string(REPLACE "constexpr uint32_t kStackBase = 0xD0000000;"
                "constexpr uint32_t kStackBase = 0x0A000000;  // BLACK_J1MINI_GUEST_ROTATION: moved into the low window"
                _mem_h_src "${_mem_h_src}")
            string(REPLACE "constexpr uint32_t kStackSize = 0x10000000;"
                "constexpr uint32_t kStackSize = 0x02000000;"
                _mem_h_src "${_mem_h_src}")
            file(WRITE ${_mem_h} "${_mem_h_src}")
            message(STATUS "J1 mini: patched SDK memory.h ranges for arm32 guest rotation")
        endif()
        file(READ ${_mem_cpp} _mem_cpp_src)
        if(_mem_cpp_src MATCHES "BLACK_J1MINI_GUEST_ROTATION")
            message(STATUS "J1 mini: SDK memory.cpp guest-rotation patch already applied")
        elseif(_mem_cpp_src MATCHES "could not reserve the 4 GB guest space")
            string(REPLACE [==[    void* p = mmap(reinterpret_cast<void*>(0x100000000ull), size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    g_base = p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
    int fd = g_base ? memfd_create("ram", 0) : -1;
    if (fd < 0 || ftruncate(fd, kPhysicalSize) ||
        mmap(g_base + kContiguousBase, kPhysicalSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED ||
        mmap(g_base + kWriteCombineBase, kPhysicalSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED)
        g_base = nullptr;]==]
[==[    // BLACK_J1MINI_GUEST_ROTATION: no 4 GB window exists in a 32-bit process; base + (uint32_t)va
    // wraps, so reserve only the used guest ranges at rotated host addresses. Exact-address
    // check per window (hint + verify, never MAP_FIXED over host mappings); try candidate bases.
    // Low window is 192 MB (image + 128 MB user heap + 32 MB system + 32 MB stacks; the Xbox has
    // 64 MB total RAM, so this is already generous) -- v1's 384 MB window plus a memfd fallback
    // that could not create its file inside the app sandbox failed on the J1 with no candidate
    // ever logged. Every step below logs, so the next failure names its cause.
    (void)size;
    const struct { uint32_t guest, bytes; const char* name; } windows[] = {
        {0, 0x0C000000u, "low"}, {kContiguousBase, kPhysicalSize, "contiguous"},
        {kWriteCombineBase, kPhysicalSize, "write-combine"}};
    {   // largest free VA hole, for the log: tells us what could ever fit
        FILE* maps = fopen("/proc/self/maps", "r");
        if (maps) {
            char line[512]; uint32_t prev_end = 0, best = 0, best_at = 0;
            while (fgets(line, sizeof line, maps)) {
                unsigned lo, hi;
                if (sscanf(line, "%x-%x", &lo, &hi) == 2) {
                    if (lo > prev_end && lo - prev_end > best) { best = lo - prev_end; best_at = prev_end; }
                    if (hi > prev_end) prev_end = hi;
                }
            }
            fclose(maps);
            LOGI("memory: largest free VA hole %u MB at 0x%08X (maps end 0x%08X)",
                 best >> 20, best_at, prev_end);
        }
    }
    int fd = memfd_create("ram", 0);
    if (fd < 0)
        LOGE("memory: memfd_create/fallback failed: %s (errno %d)", strerror(errno), errno);
    else if (ftruncate(fd, kPhysicalSize)) {
        LOGE("memory: ftruncate ram fd failed: %s (errno %d)", strerror(errno), errno);
        close(fd); fd = -1;
    }
    for (uint32_t cand = 0x10000000u; fd >= 0 && cand <= 0x38000000u; cand += 0x02000000u) {
        void* got[3] = {};
        bool ok = true;
        for (int i = 0; i < 3 && ok; i++) {
            void* want = reinterpret_cast<void*>(uintptr_t(cand + windows[i].guest));
            errno = 0;
            void* p = mmap(want, windows[i].bytes, PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p != want) {
                LOGI("memory: base 0x%08X rejected: %s window want %p got %p errno %d (%s)",
                     cand, windows[i].name, want, p == MAP_FAILED ? nullptr : p, errno, strerror(errno));
                if (p != MAP_FAILED) munmap(p, windows[i].bytes);
                ok = false;
            } else {
                got[i] = p;
            }
        }
        if (ok) {
            uint8_t* b = reinterpret_cast<uint8_t*>(uintptr_t(cand));
            errno = 0;
            ok = mmap(b + kContiguousBase, kPhysicalSize, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_FIXED, fd, 0) != MAP_FAILED &&
                 mmap(b + kWriteCombineBase, kPhysicalSize, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_FIXED, fd, 0) != MAP_FAILED;
            if (!ok)
                LOGE("memory: base 0x%08X physical alias mmap failed: %s (errno %d)",
                     cand, strerror(errno), errno);
            else
                g_base = b;
        }
        if (g_base) break;
        for (int i = 0; i < 3; i++)
            if (got[i]) munmap(got[i], windows[i].bytes);
    }
    if (fd >= 0) close(fd);]==]
                _mem_cpp_src "${_mem_cpp_src}")
            string(REPLACE "#include <cstring>" "#include <cerrno>\n#include <cstdio>\n#include <cstring>  // BLACK_J1MINI_GUEST_ROTATION diagnostics"
                _mem_cpp_src "${_mem_cpp_src}")
            string(REPLACE [==[bool Commit(uint32_t va, uint32_t size) {
    if (!size || InPhysical(va)) return true;]==]
[==[static bool InWindows(uint32_t va, uint32_t size) {  // BLACK_J1MINI_GUEST_ROTATION guard
    uint64_t end = uint64_t(va) + size;
    return end <= 0x0C000000ull || (va >= kContiguousBase && end <= uint64_t(kContiguousBase) + kPhysicalSize) ||
           (va >= kWriteCombineBase && end <= uint64_t(kWriteCombineBase) + kPhysicalSize);
}

bool Commit(uint32_t va, uint32_t size) {
    if (!size || InPhysical(va)) return true;
    if (!InWindows(va, size)) {
        LOGE("memory: commit %08X+%X outside the arm32 guest windows, refused", va, size);
        return false;
    }]==]
                _mem_cpp_src "${_mem_cpp_src}")
            string(REPLACE [==[void Decommit(uint32_t va, uint32_t size) {
    if (InPhysical(va)) return;]==]
[==[void Decommit(uint32_t va, uint32_t size) {
    if (InPhysical(va) || !InWindows(va, size)) return;  // BLACK_J1MINI_GUEST_ROTATION guard]==]
                _mem_cpp_src "${_mem_cpp_src}")
            file(WRITE ${_mem_cpp} "${_mem_cpp_src}")
            message(STATUS "J1 mini: patched SDK memory.cpp guest rotation for arm32")
        else()
            message(WARNING "J1 mini: SDK memory.cpp has no known 4 GB reserve pattern to patch; "
                            "arm32 guest memory will fail at Init. Inspect ${_mem_cpp}.")
        endif()
    else()
        message(WARNING "J1 mini: SDK memory.h/memory.cpp not found; guest-rotation patch skipped")
    endif()
endif()

if(BLACK_HAVE_GAME)
    file(STRINGS ${REPO}/config/game.toml GAME_PARTITIONS REGEX "^partitions *=")
    string(REGEX MATCH "[0-9]+" GAME_PARTITIONS "${GAME_PARTITIONS}")
    math(EXPR last "${GAME_PARTITIONS} - 1")
    set(GEN_SOURCES ${GEN}/x86_func_mapping.cpp)
    foreach(i RANGE ${last})
        list(APPEND GEN_SOURCES ${GEN}/x86_recomp.${i}.cpp)
    endforeach()
    file(SHA1 ${XBE} xbe_sha1)
else()
    # compile-only probe: stub generated code, every guest address 0 (native/stub_generated)
    set(GEN ${NATIVE}/stub_generated)
    set(GEN_SOURCES ${GEN}/x86_func_mapping.cpp)
    set(xbe_sha1 "stub-no-xbe")
endif()
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/image_sha1.cpp CONTENT "extern const char kImageSha1[] = \"${xbe_sha1}\";\n")
# the build's version for the log: the commit when the project is in git, else unknown
set(BUILD_COMMIT "unknown")
find_package(Git QUIET)
if(GIT_EXECUTABLE)
    execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD WORKING_DIRECTORY ${REPO}
                    OUTPUT_VARIABLE head OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
    if(NOT failed AND head)
        set(BUILD_COMMIT ${head})
    endif()
endif()
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/build_info.h CONTENT "#define BLACK_COMMIT \"${BUILD_COMMIT}\"\n")

# the remaining dependencies, fetched
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL ON CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)

# SDK runtime/core/log.cpp: release (NDEBUG) drops Info/Warn: `if (!kVerbose && lv < Level::Error)
# return;` -- every gles2:/d3d: LOGI/LOGW vanished on the J1 while Report/Error lines (settings dump,
# touch skin error) reached logcat, mimicking a dead backend (M4 full-7: overlay presenting, zero
# backend logs, setvbuf irrelevant). J1 builds keep Info and flush the file every line.
if(BLACK_GLES2 AND DEFINED xbe_sdk_SOURCE_DIR)
    set(_log_cpp ${SDK}/runtime/core/log.cpp)
    if(EXISTS ${_log_cpp})
        file(READ ${_log_cpp} _log_src)
        # literal FIND, not MATCHES: the regex form silently failed to match
        # under the AGP CMake (3.31.6) in CI run 8 -- WARNING in the configure
        # log, Info lines dropped on the J1 -- while matching under CMake
        # 3.28 locally. FIND has no regex engine to disagree with.
        string(FIND "${_log_src}" "BLACK_J1MINI_LOG_PATCH" _log_marker)
        string(FIND "${_log_src}" "if (!kVerbose && lv < Level::Error) return;" _log_filter)
        if(NOT _log_marker EQUAL -1)
            message(STATUS "J1 mini: SDK log.cpp Info patch already applied")
        elseif(NOT _log_filter EQUAL -1)
            string(REPLACE
                "if (!kVerbose && lv < Level::Error) return;"
                "/* BLACK_J1MINI_LOG_PATCH: keep Info/Warn in release on the J1 */ if (lv < Level::Info) return;"
                _log_src "${_log_src}")
            string(REPLACE
                "if (lv >= Level::Warn) std::fflush(g_file);"
                "std::fflush(g_file);"
                _log_src "${_log_src}")
            file(WRITE ${_log_cpp} "${_log_src}")
            message(STATUS "J1 mini: patched SDK log.cpp to keep Info lines in release")
        else()
            message(WARNING "J1 mini: SDK log.cpp filter pattern not found (FIND=${_log_filter}); Info logs will be dropped in release")
        endif()
    endif()
endif()

FetchContent_Declare(glslang GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git GIT_TAG 16.0.0 GIT_SHALLOW TRUE)
FetchContent_Declare(tomlplusplus GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git GIT_TAG v3.4.0 GIT_SHALLOW TRUE)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(glslang tomlplusplus imgui)
if(BLACK_GLES2)
    # HLSL -> SPIR-V (glslang, already linked) -> GLSL ES 1.00 (SPIRV-Cross) at runtime in
    # native/gles2_backend.cpp: the finite menu shader set first, fallback stays for failures.
    set(SPIRV_CROSS_CLI OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_GLSL ON CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_HLSL OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_MSL OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_CPP OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_REFLECT OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
    FetchContent_Declare(spirv_cross GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Cross.git
                         GIT_TAG vulkan-sdk-1.3.290.0 GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(spirv_cross)
endif()

# the SDK's runtime but its Windows parts, and those the game replaces (src/sound, src/d3d)
file(GLOB RUNTIME_SOURCES ${SDK}/runtime/*/*.cpp)
list(FILTER RUNTIME_SOURCES EXCLUDE REGEX
     "/runtime/app/|/core/input\\.cpp$|/gpu/(d3d12|render_thread)\\.cpp$|/audio/xaudio2\\.cpp$|/xdk/(dsound|d3d8)\\.cpp$")
# the game's sources: its hooks, sound, Direct3D 8 and settings
file(GLOB GAME_HOST_SOURCES CONFIGURE_DEPENDS ${GAME}/*/*.cpp)
file(GLOB ANDROID_SOURCES CONFIGURE_DEPENDS ${NATIVE}/*.cpp)
list(REMOVE_ITEM ANDROID_SOURCES ${NATIVE}/stub_main.cpp)
if(BLACK_GLES2)
    # no Vulkan on the Mali-400: native/gles2_backend.cpp replaces these two files
    list(REMOVE_ITEM ANDROID_SOURCES ${NATIVE}/vulkan.cpp ${NATIVE}/vk_shader.cpp)
    set(IMGUI_BACKEND ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
else()
    # the glob above picks the GLES2 backend up on every ABI; it only belongs in the J1 mini build
    list(REMOVE_ITEM ANDROID_SOURCES ${NATIVE}/gles2_backend.cpp)
    set(IMGUI_BACKEND ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
endif()
set(IMGUI_SOURCES ${imgui_SOURCE_DIR}/imgui.cpp ${imgui_SOURCE_DIR}/imgui_draw.cpp ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp ${IMGUI_BACKEND})

if(BLACK_COMPILE_ONLY)
    add_library(main OBJECT ${RUNTIME_SOURCES} ${GAME_HOST_SOURCES} ${ANDROID_SOURCES} ${GEN_SOURCES} ${IMGUI_SOURCES}
                ${CMAKE_CURRENT_BINARY_DIR}/image_sha1.cpp)
else()
    add_library(main SHARED ${RUNTIME_SOURCES} ${GAME_HOST_SOURCES} ${ANDROID_SOURCES} ${GEN_SOURCES} ${IMGUI_SOURCES}
                ${CMAKE_CURRENT_BINARY_DIR}/image_sha1.cpp)
endif()
# compat/ for the SDK's x86 header, the SDK harness's for the Winsock and DXGI names its portable runtime uses
target_include_directories(main PRIVATE ${NATIVE}/compat ${SDK}/harness/compat ${NATIVE} ${GAME} ${SDK}/runtime ${GEN}
                           ${CMAKE_CURRENT_BINARY_DIR} ${glslang_SOURCE_DIR}
                           $<$<BOOL:${BLACK_GLES2}>:${spirv_cross_SOURCE_DIR}>)
target_include_directories(main SYSTEM PRIVATE ${imgui_SOURCE_DIR})
# toml++ headers explicitly: the OBJECT probe never links tomlplusplus::tomlplusplus (link block
# below is SHARED-only), so its INTERFACE include dir never reached game_info.cpp (run 10)
target_include_directories(main SYSTEM PRIVATE ${tomlplusplus_SOURCE_DIR}/include)
# SDL3 headers explicitly, same reason: probe OBJECT never links SDL3::SDL3 (run 11: menu.cpp SDL3/SDL.h not found)
target_include_directories(main SYSTEM PRIVATE ${SDL_DIR}/include)
if(BLACK_GLES2)
    # the host's own switch (native/main.cpp's OpenGL window) and ImGui's ES2 mode; without these the
    # full armeabi-v7a build created a Vulkan window for a GLES2 backend
    target_compile_definitions(main PRIVATE BLACK_GLES2 IMGUI_IMPL_OPENGL_ES2)
endif()
# x86 chars are signed, as the game's code and the runtime were written for
target_compile_options(main PRIVATE -fno-strict-aliasing -fsigned-char)
set(HOST_SOURCES ${RUNTIME_SOURCES} ${GAME_HOST_SOURCES} ${ANDROID_SOURCES})
set_source_files_properties(${HOST_SOURCES} PROPERTIES COMPILE_OPTIONS "-include;${NATIVE}/compat/crt.h")
if(BLACK_GLES2)
    # the recompiled guest code is the CPU hot path on the J1 mini's Cortex-A7:
    # -O3 + NEON (softfp keeps the armeabi-v7a calling convention)
    set_source_files_properties(${GEN_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-O3;-mfpu=neon-vfpv4;-mfloat-abi=softfp;-w;-fno-strict-aliasing;-fsigned-char")
    target_compile_options(main PRIVATE -mfpu=neon-vfpv4 -mfloat-abi=softfp)
else()
    set_source_files_properties(${GEN_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-O2;-w;-fno-strict-aliasing;-fsigned-char")
endif()
if(NOT BLACK_GLES2)
    set_source_files_properties(${NATIVE}/vk_shader.cpp PROPERTIES COMPILE_DEFINITIONS ENABLE_HLSL)
else()
    set_source_files_properties(${NATIVE}/gles2_backend.cpp PROPERTIES COMPILE_DEFINITIONS ENABLE_HLSL)
endif()
set_source_files_properties(${NATIVE}/game_files.cpp PROPERTIES
    COMPILE_DEFINITIONS "EUROPE_PATCH=\"${GAME}/common/europe.patch\""
    OBJECT_DEPENDS ${GAME}/common/europe.patch)
if(NOT BLACK_COMPILE_ONLY)
    if(BLACK_GLES2)
        target_link_libraries(main PRIVATE SDL3::SDL3 tomlplusplus::tomlplusplus glslang
                              glslang-default-resource-limits spirv-cross-glsl spirv-cross-core
                              EGL GLESv2 android log)
    else()
        target_link_libraries(main PRIVATE SDL3::SDL3 tomlplusplus::tomlplusplus glslang
                              glslang-default-resource-limits vulkan android log)
        # 16 KB pages, as Android 15 devices may have (arm64 only; the J1 mini has 4 KB pages)
        target_link_options(main PRIVATE -Wl,-z,max-page-size=16384)
    endif()
endif()
