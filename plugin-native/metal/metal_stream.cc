/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_stream.h"

#include <cstdlib>
#include <string>

#include "mlx/mlx.h"
#include "program.h"

namespace metaljax {

namespace mx = mlx::core;

namespace {
thread_local int t_bound_stream = -1;
}  // namespace

void BindThread() {
  // The initializer of a function-local thread_local runs once per thread, on
  // the thread's first arrival -- which is exactly the "bind once" the Python
  // engine gets from its threading.local flag.  After that, the per-call cost
  // is the thread_local guard's test and nothing else.
  static thread_local const bool bound = [] {
    // UNDER THE SUBMISSION LOCK (metal_stream.h, BindThread): creating the
    // stream inserts its command encoder into MLX's process-wide map, which
    // every evaluation reads without a lock of MLX's own -- a lookup that
    // overlaps the insert segfaults or misses.  Every caller takes this lock
    // the moment BindThread returns, holding nothing more than it holds
    // here, so taking it a moment earlier adds no wait that was not there;
    // recursive if the thread holds it already.
    SubmissionGuard submission = SubmissionLock();
    mx::Stream s = mx::new_thread_unsafe_stream(mx::default_device());
    mx::set_default_stream(s);
    t_bound_stream = s.index;
    return true;
  }();
  (void)bound;
}

int BoundStreamIndex() { return t_bound_stream; }

void SubmissionMutex::lock() {
  const std::thread::id me = std::this_thread::get_id();
  // Only the owner ever stores its own id here, and it clears it before it
  // lets go -- so reading our own id means we hold the lock.
  if (owner_.load(std::memory_order_relaxed) == me) {
    ++depth_;
    return;
  }
  mu_.lock();
  owner_.store(me, std::memory_order_relaxed);
  depth_ = 1;
}

void SubmissionMutex::unlock() {
  if (--depth_ > 0) return;
  owner_.store(std::thread::id(), std::memory_order_relaxed);
  mu_.unlock();
}

int SubmissionMutex::release_all() {
  if (owner_.load(std::memory_order_relaxed) != std::this_thread::get_id())
    return 0;
  const int levels = depth_;
  depth_ = 0;
  owner_.store(std::thread::id(), std::memory_order_relaxed);
  mu_.unlock();
  return levels;
}

void SubmissionMutex::reacquire(int levels) {
  if (levels <= 0) return;
  mu_.lock();
  owner_.store(std::this_thread::get_id(), std::memory_order_relaxed);
  depth_ = levels;
}

namespace {

SubmissionMutex& TheSubmissionMutex() {
  static SubmissionMutex* mu = new SubmissionMutex();   // never destroyed
  return *mu;
}

bool SubmissionConcurrent() {
  static const bool concurrent = [] {
    const char* v = std::getenv("METALJAX_CONCURRENT_EXECUTE");
    return v != nullptr && std::string(v) == "1";
  }();
  return concurrent;
}

// The runtime's yield hooks (runtime/program.h `SubmissionYield`).  Under
// METALJAX_CONCURRENT_EXECUTE=1 no thread ever holds the mutex, so
// `release_all` finds nothing and the yield is a no-op.
const bool kYieldInstalled = [] {
  g_submission_yield.release = [] {
    return TheSubmissionMutex().release_all();
  };
  g_submission_yield.reacquire = [](int levels) {
    TheSubmissionMutex().reacquire(levels);
  };
  g_submission_yield.hold = [] {
    if (!SubmissionConcurrent()) TheSubmissionMutex().lock();
  };
  g_submission_yield.unhold = [] {
    if (!SubmissionConcurrent()) TheSubmissionMutex().unlock();
  };
  return true;
}();

}  // namespace

SubmissionGuard SubmissionLock() {
  (void)kYieldInstalled;
  if (SubmissionConcurrent()) return SubmissionGuard();
  return SubmissionGuard(TheSubmissionMutex());
}

}  // namespace metaljax
