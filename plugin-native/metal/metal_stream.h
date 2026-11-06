/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

The MLX stream discipline every PJRT entry point runs under.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_STREAM_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_STREAM_H_

#include <atomic>
#include <mutex>
#include <thread>

namespace metaljax {

// Give this thread a cross-thread-evaluable default MLX stream, once.
//
// Stage 1 engine.py's `bind_thread` (deleted 0.11.6, ef5774d),
// transliterated, and for the same
// reason: MLX streams are thread-LOCAL and the default one is thread-BOUND, so
// a graph built on one thread can only be evaluated there -- and if the owning
// thread has exited, MLX throws where nothing catches and std::terminate takes
// the process down.  jax dispatches an execute from whatever thread the caller
// is on and reads the results back from another, so producer and consumer
// routinely differ.  `new_thread_unsafe_stream` is MLX's answer: a stream that
// may be passed to and evaluated anywhere.
//
// One stream PER THREAD, emphatically not one shared: "thread unsafe" means
// concurrent use is the caller's problem, and two threads encoding into one
// stream's command buffer is a Metal assertion, not a soft failure.
//
// Every entry point that touches MLX calls this first: transfers in, transfers
// out, and execute.
void BindThread();

// The index of the MLX stream `BindThread` gave this thread (-1 before it
// has run here).  What an execute compares the in-flight pins on its outputs
// with (`array::is_donatable(/*through_stream_pins=*/true)` sees through the
// pins of the stream it is told about, and only those): the stream every
// graph this thread evaluates was built on.  A thread-local load, where
// `mx::default_stream(...)` is a lookup in MLX's scheduler.
int BoundStreamIndex();

// Serialize MLX submission across threads.  Per-thread streams make graphs
// EVALUABLE from any thread, but MLX 0.32 routes every stream through one
// process-wide command-encoder map, and eight genuinely concurrent evals
// segfault inside metal::get_command_encoder ~5% of runs (measured 4/74 at
// the pinned command-buffer budgets; the Stage 1 plugin never sees this only
// because the GIL serializes its entries).  Until MLX's map is safe, every
// path that drives evaluation -- execute, host transfers in -- holds this
// lock.  METALJAX_CONCURRENT_EXECUTE=1 lifts it, for measuring the day an
// MLX fix lands; a returned lock that owns nothing is that flag, not an
// error.
//
// RECURSIVE, since P13: same-thread re-entry is not the concurrency this lock
// exists to prevent (it is exactly what a single-threaded process does
// anyway, one submission after another), and a plain mutex would answer it
// with a deadlock.
//
// YIELDABLE, since 0.12.0: a host callback runs the USER's Python in the
// middle of an execute, under the GIL -- and a thread that holds the GIL may
// be blocked on this lock (jaxlib keeps the GIL through the PJRT read when it
// converts a metal array to numpy).  Holding the lock across the callback
// was an ABBA deadlock between the two (callbacks on several threads plus a
// concurrent `np.asarray` hung the process), so the runtime gives up EVERY
// level this thread holds for the callback's duration and takes them back
// after (runtime/program.h `SubmissionYield`, whose hooks this file
// installs); a thread waiting for another thread's run of the same program
// yields it the same way.  Nothing in a yielded stretch evaluates MLX on the
// yielding thread except through an entry point that takes the lock itself,
// so the guarantee above -- one thread in MLX evaluation at a time -- stands.
// What no longer holds is ONE PROGRAM IN FLIGHT: another thread may run a
// whole program while a run is paused in a callback with its intermediates
// live (what that means for the memory governor: runtime/memory.cc, THE
// STREAM -- a bounded refusal at worst, never a wedge).
class SubmissionMutex {
 public:
  void lock();
  void unlock();
  // Give up every level the calling thread holds; how many (0 if none).
  int release_all();
  // Take `levels` back (a `release_all` result) and block until able to.
  void reacquire(int levels);

 private:
  std::mutex mu_;
  std::atomic<std::thread::id> owner_{};
  int depth_ = 0;   // read and written by the owner only
};

using SubmissionGuard = std::unique_lock<SubmissionMutex>;
SubmissionGuard SubmissionLock();

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_STREAM_H_
