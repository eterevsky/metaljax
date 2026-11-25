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
METALJAX_TEST_BUFFER_CAP=real makes both run at the real cap instead (the
pytest children without the interposer; buffer_layout_test still under it,
without METALJAX_TEST_RSRC_LIMIT, so the lookup goes to the system and only
the no-copy switch below is used).  By hand:

  clang -dynamiclib -o /tmp/rsrc_limit.dylib \
      plugin-native/metal/rsrc_limit_interpose.c
  DYLD_INSERT_LIBRARIES=/tmp/rsrc_limit.dylib METALJAX_TEST_RSRC_LIMIT=49900 \
      plugin-native/bazel-bin/metal/buffer_layout_test

It also lets a test REFUSE Metal's no-copy buffer wraps
(`metaljax_test_refuse_nocopy`, below).  MLX makes a host transfer's array
by wrapping the plugin's staging block as a no-copy Metal buffer, which it
does not count against the live-buffer limit -- so at the lowered cap a
transfer still succeeds, and the arm a machine that refuses buffers takes
(2026-11-07: newBuffer returned nil for everything, and a 64-element
device_put raised `RuntimeError: [malloc] Unable to allocate 256 bytes.`) is
never reached.  With the wrap refused, MLX falls back to allocating a buffer
of its own and copying, the allocation the cap then refuses: the same throw,
from the same place in MLX's array constructor, with the staging block not
yet MLX's (metal_client.cc BufferFromHostBuffer).

And it lets a test REFUSE new command queues (`metaljax_test_refuse_queue`,
below): -[MTLDevice newCommandQueue] answers nil while the switch is on, the
one call MLX's CommandEncoder makes for a new stream (backend/metal/
device.cpp; metal-cpp sends the selector `newCommandQueue`), which it turns
into `[metal::CommandEncoder] Failed to make new command queue.` -- the throw
a thread's first entry meets in metal_stream.cc BindThread when the machine
refuses it a queue.  Nothing has made one fail for real (notes/
bindthread-race-2026-11.md, "Thread churn": none up to 10,000 threads), so
this is the only way a test reaches that arm.

And it lets a test REFUSE new shared events (`metaljax_test_refuse_event`,
below): -[MTLDevice newSharedEvent] answers nil while the switch is on, the
call MLX's Metal EventImpl makes (backend/metal/event.cpp; metal-cpp sends
the selector `newSharedEvent`) for the event EVERY eval makes before its
tape (mlx/transforms.cpp eval_impl), which it turns into `[Event::Event]
Failed to create Metal shared event.` -- what an execute, a device copy or a
lowering's evaluation meets, on a bound thread too, when the machine refuses
it an event.  Like the queue switch, the only way a test reaches that arm.

Test-only: nothing in the plugin or the wheel loads it.
*/

#include <dlfcn.h>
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

/* --- refusing no-copy wraps ----------------------------------------------
 *
 * -[MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:] answered
 * with nil while the switch is on, on the process's Metal device class (the
 * implementation replaced once, at the first call that turns it on, and
 * forwarded to the original while off).  Everything through dlsym, so this
 * file still builds with a bare `clang -dynamiclib` (tests/test_gc_hook.py)
 * and costs a process that never calls it nothing: Metal and the ObjC
 * runtime are already loaded by the time a test does (the plugin loaded
 * them).  Returns 0, or -1 if the method could not be found. */

typedef void* (*nocopy_imp_t)(void*, void*, void*, unsigned long,
                              unsigned long, void*);
static nocopy_imp_t g_nocopy_original = NULL;
static int g_refuse_nocopy = 0;

/* How many wraps the switch refused (a test's positive check that MLX
 * really took the fallback arm). */
__attribute__((visibility("default"))) int metaljax_test_nocopy_refused = 0;

static void* mj_nocopy(void* self, void* cmd, void* ptr, unsigned long len,
                       unsigned long opts, void* dealloc) {
  if (__atomic_load_n(&g_refuse_nocopy, __ATOMIC_ACQUIRE)) {
    __atomic_add_fetch(&metaljax_test_nocopy_refused, 1, __ATOMIC_RELAXED);
    return NULL;
  }
  return g_nocopy_original(self, cmd, ptr, len, opts, dealloc);
}

/* The method `selector` names on the process's Metal device class (the
 * system device's: MLX's), or NULL if it could not be found. */
static void* mj_device_method(const char* selector) {
  void* (*create)(void) =
      (void* (*)(void))dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
  void* (*get_class)(void*) =
      (void* (*)(void*))dlsym(RTLD_DEFAULT, "object_getClass");
  void* (*sel)(const char*) =
      (void* (*)(const char*))dlsym(RTLD_DEFAULT, "sel_registerName");
  void* (*method)(void*, void*) =
      (void* (*)(void*, void*))dlsym(RTLD_DEFAULT, "class_getInstanceMethod");
  if (!create || !get_class || !sel || !method) return NULL;
  void* device = create();   /* the system device: MLX's (kept, +1) */
  if (device == NULL) return NULL;
  return method(get_class(device), sel(selector));
}

/* Replace method `m`'s implementation with `imp`, the original first into
 * `*original` (so a call racing the swap forwards to it).  0, or -1. */
static int mj_swap(void* m, void* imp, void** original) {
  void* (*get_imp)(void*) =
      (void* (*)(void*))dlsym(RTLD_DEFAULT, "method_getImplementation");
  void* (*set_imp)(void*, void*) =
      (void* (*)(void*, void*))dlsym(RTLD_DEFAULT, "method_setImplementation");
  if (m == NULL || !get_imp || !set_imp) return -1;
  void* orig = get_imp(m);
  if (orig == NULL) return -1;
  __atomic_store_n(original, orig, __ATOMIC_RELEASE);
  set_imp(m, imp);
  return 0;
}

__attribute__((visibility("default"))) int metaljax_test_refuse_nocopy(
    int on) {
  if (g_nocopy_original == NULL &&
      mj_swap(mj_device_method("newBufferWithBytesNoCopy:length:options:"
                               "deallocator:"),
              (void*)&mj_nocopy, (void**)&g_nocopy_original) != 0)
    return -1;
  __atomic_store_n(&g_refuse_nocopy, on ? 1 : 0, __ATOMIC_RELEASE);
  return 0;
}

/* --- refusing new command queues -----------------------------------------
 *
 * -[MTLDevice newCommandQueue] answered with nil while the switch is on, the
 * same way as the no-copy wraps above (swapped once, at the first call that
 * turns it on; forwarded to the original while off).  Returns 0, or -1 if
 * the method could not be found. */

typedef void* (*queue_imp_t)(void*, void*);
static queue_imp_t g_queue_original = NULL;
static int g_refuse_queue = 0;

/* How many queues the switch refused (a test's positive check that MLX
 * really asked Metal for one, and was told no). */
__attribute__((visibility("default"))) int metaljax_test_queue_refused = 0;

static void* mj_queue(void* self, void* cmd) {
  if (__atomic_load_n(&g_refuse_queue, __ATOMIC_ACQUIRE)) {
    __atomic_add_fetch(&metaljax_test_queue_refused, 1, __ATOMIC_RELAXED);
    return NULL;
  }
  return g_queue_original(self, cmd);
}

__attribute__((visibility("default"))) int metaljax_test_refuse_queue(int on) {
  if (g_queue_original == NULL &&
      mj_swap(mj_device_method("newCommandQueue"), (void*)&mj_queue,
              (void**)&g_queue_original) != 0)
    return -1;
  __atomic_store_n(&g_refuse_queue, on ? 1 : 0, __ATOMIC_RELEASE);
  return 0;
}

/* --- refusing new shared events ------------------------------------------
 *
 * -[MTLDevice newSharedEvent] answered with nil while the switch is on, the
 * same way as the queues above.  Returns 0, or -1 if the method could not be
 * found. */

typedef void* (*event_imp_t)(void*, void*);
static event_imp_t g_event_original = NULL;
static int g_refuse_event = 0;

/* How many shared events the switch refused (a test's positive check that
 * MLX really asked Metal for one, and was told no). */
__attribute__((visibility("default"))) int metaljax_test_event_refused = 0;

static void* mj_event(void* self, void* cmd) {
  if (__atomic_load_n(&g_refuse_event, __ATOMIC_ACQUIRE)) {
    __atomic_add_fetch(&metaljax_test_event_refused, 1, __ATOMIC_RELAXED);
    return NULL;
  }
  return g_event_original(self, cmd);
}

__attribute__((visibility("default"))) int metaljax_test_refuse_event(int on) {
  if (g_event_original == NULL &&
      mj_swap(mj_device_method("newSharedEvent"), (void*)&mj_event,
              (void**)&g_event_original) != 0)
    return -1;
  __atomic_store_n(&g_refuse_event, on ? 1 : 0, __ATOMIC_RELEASE);
  return 0;
}

__attribute__((used)) static const interpose_t interposers[]
    __attribute__((section("__DATA,__interpose"))) = {
        {(const void*)&mj_sysctlbyname, (const void*)&sysctlbyname}};
