/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_stream.h"

#include <cstdlib>
#include <exception>
#include <optional>
#include <string>

#include "absl/base/attributes.h"
#include "absl/base/optimization.h"
#include "absl/status/status.h"
#include "metal/metal_attempt.h"
#include "mlx/mlx.h"
#include "program.h"

namespace metaljax {

namespace mx = mlx::core;

namespace {

thread_local int t_bound_stream = -1;
// The stream a try made, kept until it is this thread's default: if making
// it the default threw, the next try uses it instead of making another
// (MLX never takes a stream back).  Trivially destructible, so the
// thread_local costs no exit-time destructor.
thread_local std::optional<mx::Stream> t_made_stream;

// A thread's first arrival, and each one after a refusal (metal_stream.h,
// BindThread).  Out of line, so the bound path is the test in `BindThread`
// and nothing more.
ABSL_ATTRIBUTE_NOINLINE absl::Status BindThreadFirst() {
  try {
    // UNDER THE SUBMISSION LOCK (metal_stream.h, BindThread): creating the
    // stream inserts its command encoder into MLX's process-wide map, which
    // every evaluation reads without a lock of MLX's own -- a lookup that
    // overlaps the insert segfaults or misses.  Every caller takes this lock
    // the moment BindThread returns, holding nothing more than it holds
    // here, so taking it a moment earlier adds no wait that was not there;
    // recursive if the thread holds it already.
    SubmissionGuard submission = SubmissionLock();
    if (!t_made_stream.has_value())
      t_made_stream = mx::new_thread_unsafe_stream(mx::default_device());
    mx::set_default_stream(*t_made_stream);
    t_bound_stream = t_made_stream->index;
  } catch (const std::exception& e) {
    // The mapping alone (metal_attempt.h `MlxStatus`), NOT `MlxFailure`: no
    // eval ran, so nothing is encoded to retire -- and the retire's commit
    // (`mx::synchronize()` on this thread's default stream) would, on a
    // thread with none, make MLX create one: a second queue asked of a
    // machine that just refused one (another dead stream entry when it
    // refuses again, a thread-bound stream this thread does not use when it
    // does not), and a wait on every other stream's command buffers.  The
    // lock is already released here: nothing to give back but the status.
    return MlxStatus("binding the thread's MLX stream", e);
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status BindThread() {
  // Bound already: the only path after a thread's first entry.
  if (ABSL_PREDICT_TRUE(t_bound_stream >= 0)) return absl::OkStatus();
  return BindThreadFirst();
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
