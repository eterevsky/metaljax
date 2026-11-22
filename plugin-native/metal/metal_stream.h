/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

The MLX stream discipline every PJRT entry point runs under.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_STREAM_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_STREAM_H_

#include <atomic>
#include <mutex>
#include <thread>

#include "absl/status/status.h"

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
//
// The first call on a thread creates the stream UNDER the submission lock
// (below), and the lock is what makes that safe: `new_thread_unsafe_stream`
// inserts the stream's command encoder into MLX's process-wide map
// (backend/metal/eval.cpp; guarded only by MLX's own `all_streams()` mutex,
// which no reader takes), and every evaluation looks its stream up in that
// map (device.cpp `get_command_encoder`) with no lock of MLX's own.  Until
// 2026-11 the stream was created before the entry point took the lock, so a
// thread arriving for the first time could insert -- and rehash -- while a
// thread inside the lock was looking up: a segfault in
// `get_command_encoder`, or a lookup that MISSES and throws "There is no
// Stream(gpu, N) in current thread." (INTERNAL at the PJRT boundary).
// notes/bindthread-race-2026-11.md has the crashes, the rates and the
// stress test (bindthread_race_test.cc).  Taking the lock here adds no wait:
// every caller takes it the moment this returns, holding exactly what it
// holds here; the lock is recursive; and MLX's `all_streams()` mutex, taken
// inside it, is a leaf -- MLX never waits on a plugin lock while holding it.
// After the first call this is a thread_local test and nothing more.
//
// What it leaves behind: MLX never removes a thread-unsafe stream, so every
// thread ever bound keeps a stream, a CommandEncoder and an MTLCommandQueue
// in that map for the life of the process (the churn numbers are in the
// note).
//
// What it returns: OK once the thread is bound -- after the first call a
// thread_local test and nothing more.  Making the stream asks Metal for a
// command queue, and the machine can say no: MLX then throws
// "[metal::CommandEncoder] Failed to make new command queue.", which out of
// an entry point would cross the PJRT C API (metal_attempt.h).  So the first
// arrival returns what MLX threw as a status instead (metal_attempt.h
// `MlxStatus`: RESOURCE_EXHAUSTED for a queue the device refused, INTERNAL
// for anything else, such as a Metal device MLX could not set up), and every
// caller returns it before it touches MLX: `RETURN_IF_ERROR(BindThread())`.
// A refusal is NOT sticky -- the thread is left unbound (`BoundStreamIndex`
// -1) and its next entry tries again, and binds once the machine allows it.
// It leaves nothing half-bound: a stream made whose making-default then
// threw is kept for the thread's next try, never made twice.  What a refused
// creation leaves in MLX: one entry in MLX's stream list with no encoder
// behind it (mlx/stream.cpp appends before the encoder is made, and never
// takes it back) -- harmless to everything the plugin calls; the note has
// the count and the audit.
[[nodiscard]] absl::Status BindThread();

// The index of the MLX stream `BindThread` gave this thread (-1 before it
// has bound it: not yet run here, or every try refused).  What an execute
// compares the in-flight pins on its outputs with
// (`array::is_donatable(/*through_stream_pins=*/true)` sees through the pins
// of the stream it is told about, and only those): the stream every graph
// this thread evaluates was built on.  A thread-local load, where
// `mx::default_stream(...)` is a lookup in MLX's scheduler.
int BoundStreamIndex();

// Serialize MLX submission across threads.  Per-thread streams make graphs
// EVALUABLE from any thread, but MLX 0.32 routes every stream through one
// process-wide command-encoder map, and eight genuinely concurrent evals
// segfault inside metal::get_command_encoder ~5% of runs (measured 4/74 at
// the pinned command-buffer budgets; the Stage 1 plugin never sees this only
// because the GIL serializes its entries).  Until MLX's map is safe, every
// path that drives evaluation -- execute, host transfers in and out, a
// compile's lowering (metal_client.cc, since 2026-11) -- holds this lock,
// and so does the one thing that WRITES the map: a thread's first
// `BindThread` (above).  That second half is what the lock long missed:
// with evaluations serialized and stream creation not, a thread's first
// arrival could still insert into the map under a lookup -- the crash
// above in a smaller form (two segfaults on 2026-11-12, in execute_test.py's
// "32 executes on 8 threads" and test_gc_hook.py; notes/
// bindthread-race-2026-11.md).  METALJAX_CONCURRENT_EXECUTE=1 lifts the
// lock, for measuring the day an MLX fix lands, and is unsafe for exactly
// this reason; a returned lock that owns nothing is that flag, not an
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
