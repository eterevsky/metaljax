/* metaljax tests: lower Metal's live-buffer cap for one process.

MLX refuses an allocation once a process holds `resource_limit` buffers
(allocator.cpp), and reads that limit once, from sysctl iogpu.rsrc_limit
(device_info.cpp; 499000 when the sysctl is absent, as it is on macOS 26.5).
Loaded with DYLD_INSERT_LIBRARIES, this answers that one sysctl with
$METALJAX_TEST_RSRC_LIMIT, so a test meets the cap -- the same refusal, the
same recovery paths -- at a few tens of thousands of buffers.  It counts its
answers in `metaljax_test_rsrc_limit_answers`, so a test can tell that it was
loaded AND asked (tests/test_gc_hook.py's children report it).

Why a test should: macOS 26.5's GPU driver keeps part of what a process's
Metal resources cost once that process has held more than 65,536 of them at
once -- ~188 bytes of wired kernel memory and a record of a machine-wide pool
per ~250 resources at the peak, until a reboot, however the process ends
(logs/jax0120/donfollow/p2/r/leak*.log).  A process at the real cap leaves
~92 MB behind; ~650 of them leave the machine unable to allocate Metal
buffers at all.

Who loads it:
  * tests/test_gc_hook.py builds it with clang once per session and runs its
    cap children under it;
  * //metal:buffer_layout_test has it as data (//metal:rsrc_limit_interpose.
    dylib) and re-executes ITSELF under it before its cap fill, so `bazel
    test //...` keeps every check at no cost to the machine.  A plain cc_test
    `env` could not: bazel's test wrapper runs through /bin/bash, which SIP
    protects, and dyld strips DYLD_* from a protected process.
METALJAX_TEST_BUFFER_CAP=real makes both run at the real cap instead.  By
hand:

  clang -dynamiclib -o /tmp/rsrc_limit.dylib \
      plugin-native/metal/rsrc_limit_interpose.c
  DYLD_INSERT_LIBRARIES=/tmp/rsrc_limit.dylib METALJAX_TEST_RSRC_LIMIT=49900 \
      plugin-native/bazel-bin/metal/buffer_layout_test

Test-only: nothing in the plugin or the wheel loads it.
*/

#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

typedef struct {
  const void* replacement;
  const void* replacee;
} interpose_t;

/* How many lookups this answered (for a test's positive check). */
__attribute__((visibility("default"))) int metaljax_test_rsrc_limit_answers =
    0;

static int mj_sysctlbyname(const char* name, void* oldp, size_t* oldlenp,
                           void* newp, size_t newlen) {
  const char* limit = getenv("METALJAX_TEST_RSRC_LIMIT");
  if (limit != NULL && name != NULL && strcmp(name, "iogpu.rsrc_limit") == 0 &&
      oldp != NULL && oldlenp != NULL && *oldlenp >= sizeof(size_t)) {
    *(size_t*)oldp = (size_t)strtoull(limit, NULL, 10);
    *oldlenp = sizeof(size_t);
    __atomic_add_fetch(&metaljax_test_rsrc_limit_answers, 1,
                       __ATOMIC_RELAXED);
    return 0;
  }
  return sysctlbyname(name, oldp, oldlenp, newp, newlen);
}

__attribute__((used)) static const interpose_t interposers[]
    __attribute__((section("__DATA,__interpose"))) = {
        {(const void*)&mj_sysctlbyname, (const void*)&sysctlbyname}};
