// metaljax native engine — the entries that leave the tape (ported from
// Stage 1's src/metaljax/ops/callbacks.py, deleted 0.11.6, ef5774d).
//
// Two of them. A host call is the one place a native run reaches back out of
// the tape: the LAPACK targets, jax's debug/pure/io callbacks, anything whose
// handler computes on the host. It can never run inside a trace -- a block
// holding one is impure in the Python analysis, and a host handler reading
// tracers would compute on nothing at all. An ordered-effect token carries
// no data and exists only to be somewhere in the data flow.
//
// What is on the other side of a host call is the embedder's business: the
// tape holds a `HostFn` and calls it (host_callback.cc wraps the loader's
// ctypes trampoline into one; ctypes takes the GIL for the call).
// `gc_collect` lives here for the symmetry -- it is the other place the
// engine reaches out, and its hook is installed by the same loader (a sibling
// setter, metal/metal_c_pjrt.cc) -- but unlike a host call it never runs the
// embedder's code on the calling thread: it hands the collection to a thread
// of its own and waits for it, bounded, with the submission lock given up.

#include "program.h"

#include <pthread.h>
#include <time.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace metaljax {

namespace {
// Collection points (program.h `GcCollectPoints`): off on every thread until
// a scope turns them on.
thread_local bool t_gc_points = false;
}  // namespace

GcCollectPoints::GcCollectPoints(bool on) : saved_(t_gc_points) {
  t_gc_points = on;
}
GcCollectPoints::~GcCollectPoints() { t_gc_points = saved_; }
void GcCollectPoints::set(bool on) { t_gc_points = on; }

// Run the embedder's cycle collector at a collection point; see g_gc_hook
// for where those are and why only there.
//
// NOT ON THIS THREAD.  The collection runs on a COLLECTOR THREAD of the
// plugin's own (a small pool, below), and the thread at the collection
// point -- call it R -- only posts a request and
// waits for it, bounded (METALJAX_GC_TIMEOUT_MS, 10 s), without the GIL and
// without running a line of Python.  A collection runs arbitrary finalizers,
// and R holds its program's run lock (`Program::lock_`), so a finalizer run
// on R that blocks on something a thread waiting for that run holds is a
// wedge no lock inventory of ours can rule out: a resource-pool finalizer
// taking a Python lock that another thread holds while it calls the same
// program hung both threads for good
// (logs/jax0120/donfollow/review2-semantics/hang{1,2}s.sample.txt; the jaxlib
// first-call notification of an AOT executable is a second such wait that
// takes no plugin lock at all).  Here the same finalizer blocks the collector
// thread, R gives up at the bound and its recovery goes on without the
// collection -- clearing, retrying, at worst failing cleanly -- and releases
// the run lock, the other thread runs and lets go of its lock, and the
// collection finishes behind them.
//
// THE LOCKS, then:
//   * R holds the run lock of the program in recovery (and of any program
//     whose host callback this run is nested in) and the collector's own
//     mutex only around its bookkeeping, and YIELDS the submission lock,
//     every level of it: the collection's finalizers release metal arrays
//     and may execute programs, and those take it (a jax Array's release
//     frees its MLX buffer without it, as any refcount drop does).  R's wait
//     is the only edge from R, and it is bounded, so no cycle through R is
//     permanent.
//   * A collector thread holds NO plugin lock when it calls the hook.  What
//     a finalizer takes (a user lock, the submission lock, a program's run
//     lock) it waits for like any other thread -- at worst until R's bound.
//     A finalizer's execute on this thread asks for no collection
//     (`t_is_collector`): its recovery goes on without one (a collection
//     inside a collection is one CPython refuses anyway).
//   * The GIL: R never takes it; a collector thread does (ctypes, for the
//     hook).  A thread holding the GIL may be blocked on the submission lock
//     -- jaxlib keeps the GIL through the PJRT read when it converts a metal
//     array to numpy -- and R has yielded that lock; nothing in the plugin
//     holds the submission lock while it waits for the collector or the GIL
//     (a host callback yields it first, host_callback.cc; so does R).
//   * The executable's `fuse_mu_` is held only inside `Tape`, which is no
//     collection point (its waiters yield as `lock_`'s do,
//     metal_executable.cc); the kernel-build and cache mutexes (gdn.cc,
//     mla.cc, ops_elementwise.cc's fmod kernel, metal_qmm.cc's built-pack
//     cache) are held around a build's own plain `mx::eval` or a lookup; the
//     governor's sampling mutex (memory.cc `g_mu`) only inside
//     `governor_sample`.  MetalBuffer's state is guarded by the submission
//     lock itself, which is why no MetalBuffer path is a collection point.
//
// THE ROUNDS.  Each request gets a hook call of its own, made after the
// request was posted, on a collector thread: the loader's hook answers it
// once a FULL collection begun after the call has finished -- its own, or
// another thread's, which it waits out first (CPython runs one collection at
// a time and hands a second thread's `gc.collect()` 0 at once, measured on
// 3.14.4; src/jax_plugins/metal/__init__.py `_install_gc_hook`) -- and at
// once when the collection running is the asking thread's own: a finalizer
// of R's collection reached this recovery, and that collection cannot end
// while R waits (R is the `who` the hook is handed).  Requests are not
// batched into one call, because the hook can answer only one asking
// thread: a call made for R2 while R1's own collection runs waits that
// collection out, and R1, batched into it, would wait with it -- both
// stalled to the bound (logs/jax0120/donfollow/p1/: the self-wait case).  So
// a request that finds no idle collector thread starts one, R1's call returns
// at once beside R2's, and concurrent calls coalesce in the loader into one
// or two collections, as one batched round did.  The pool has NO fixed size:
// a cap of 8 brought the stall back with 8 rounds already waiting out the
// collection whose own finalizer then asked -- the 9th request queued behind
// 8 calls that all waited for it (logs/jax0120/donfollow/pr1-semantics/
// cap2.log, NB=8: 3.86 s, the bound, and one waiter failed).  Concurrent
// requests are bounded by the threads asking, each of which waits for its
// own; collector threads beyond `kKeepIdle` exit once idle for `idle_exit`.
// A round that has outlived the bound -- blocked in a finalizer -- answers
// nobody: CPython will run no other collection until it ends, so later
// requests go on at once rather than wait the bound again each.
//
// An answer says whether a collection ran for it (`GcHook`'s return): the
// hook answers at once, collecting nothing, where none can run for the
// request -- the asking thread's own collection running, an orphaned fork
// child -- and a round so answered is kDeclined, not kCollected, so that a
// caller whose retry is a whole lowering does not pay it for nothing
// (logs/jax0120/donfollow/pr2-semantics/battery1.log, pb_owncompile: a
// compile from a finalizer of its own thread's gc.collect() lowered twice).
namespace {

// The pool grows to one collector thread per concurrent request (above) and
// keeps this many once the rush is over; the rest exit after `idle_exit`
// (30 s; its native test shortens it) without a request.
constexpr int kKeepIdle = 2;
std::atomic<int64_t> g_idle_exit_ms{30000};

struct Request {
  uint64_t who = 0;        // the asking thread (pthread_self)
  bool taken = false;      // a collector thread is calling the hook for it
  bool answered = false;   // ...and it returned
  bool collected = false;  // ...saying a collection ran for it
};

struct Collector {
  std::mutex mu;
  std::condition_variable work;   // collector threads, for a request
  std::condition_variable done;   // asking threads, for their answer
  std::deque<std::shared_ptr<Request>> queue;   // posted, not yet taken
  int threads = 0;                // collector threads running
  int idle = 0;                   // ...waiting for a request
  // When each collector thread's current call began (0: none runs), by the
  // thread's slot; the slot of a thread that exited is reused.
  std::vector<uint64_t> busy_since;
  std::vector<int> free_slots;
};

// Leaked on purpose: the threads are detached, and may be inside a round
// when static destructors run at exit.  A forked child inherits the state but
// not the threads (nor, with them, a mutex someone may have held): it starts
// over.
Collector* g_collector = nullptr;
std::once_flag g_collector_once;

Collector& collector() {
  std::call_once(g_collector_once, [] {
    g_collector = new Collector;
    pthread_atfork(nullptr, nullptr, [] { g_collector = new Collector; });
  });
  return *g_collector;
}

thread_local bool t_is_collector = false;

uint64_t steady_ns() {
  return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

// How long R waits for a round; 0 turns the collection off.
uint64_t gc_bound_ns() {
  static const uint64_t ns = [] {
    const char* v = std::getenv("METALJAX_GC_TIMEOUT_MS");
    const long long ms = v != nullptr && *v != '\0' ? std::atoll(v) : 10000;
    return ms > 0 ? static_cast<uint64_t>(ms) * 1000000ull : 0ull;
  }();
  return ns;
}

struct CollectorArg {
  Collector* c;
  int slot;
};

void* collector_main(void* arg) {
  Collector& c = *static_cast<CollectorArg*>(arg)->c;
  const int slot = static_cast<CollectorArg*>(arg)->slot;
  delete static_cast<CollectorArg*>(arg);
  t_is_collector = true;
  pthread_setname_np("metaljax-gc");
  std::unique_lock<std::mutex> lk(c.mu);
  for (;;) {
    c.idle++;
    const bool got = c.work.wait_for(
        lk,
        std::chrono::milliseconds(
            g_idle_exit_ms.load(std::memory_order_relaxed)),
        [&] { return !c.queue.empty(); });
    c.idle--;
    if (!got) {
      if (c.threads <= kKeepIdle) continue;
      c.threads--;              // idle past idle_exit, and not one of the kept
      c.free_slots.push_back(slot);
      return nullptr;
    }
    std::shared_ptr<Request> req = std::move(c.queue.front());
    c.queue.pop_front();
    req->taken = true;
    c.busy_since[slot] = steady_ns() | 1;
    lk.unlock();
    // Read per round: the loader installs null at interpreter exit.
    const GcHook hook = g_gc_hook.load(std::memory_order_acquire);
    bool collected = false;
    if (hook != nullptr) {
      try {
        collected = hook(req->who) != 0;
      } catch (...) {
        // Nothing may take the collector down: it answers every round.
      }
    }
    lk.lock();
    c.busy_since[slot] = 0;
    req->collected = collected;
    req->answered = true;
    c.done.notify_all();
  }
  return nullptr;
}

// Under `c.mu`.  CPython's own threads' stack (16 MB on macOS), not the
// 512 KB of a plain secondary thread: finalizers are arbitrary Python.
bool start_collector(Collector& c) {
  pthread_attr_t attr;
  if (pthread_attr_init(&attr) != 0) return false;
  pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
  pthread_attr_setstacksize(&attr, 16u << 20);
  int slot;
  if (!c.free_slots.empty()) {
    slot = c.free_slots.back();
    c.free_slots.pop_back();
  } else {
    slot = static_cast<int>(c.busy_since.size());
    c.busy_since.push_back(0);
  }
  auto* arg = new CollectorArg{&c, slot};
  pthread_t t;
  const bool ok = pthread_create(&t, &attr, collector_main, arg) == 0;
  pthread_attr_destroy(&attr);
  if (!ok) {
    delete arg;
    c.free_slots.push_back(slot);
    return false;   // the request waits for a busy thread, bounded
  }
  c.threads++;
  return true;
}

}  // namespace

GcRound gc_collect_round() {
  if (!t_gc_points || t_is_collector) return GcRound::kNone;
  if (g_gc_hook.load(std::memory_order_acquire) == nullptr)
    return GcRound::kNone;
  const uint64_t bound = gc_bound_ns();
  if (bound == 0) return GcRound::kNone;   // METALJAX_GC_TIMEOUT_MS=0
  Collector& c = collector();
  SubmissionYield yielded;
  bool answered = true;
  bool collected = false;
  {
    std::unique_lock<std::mutex> lk(c.mu);
    const uint64_t now = steady_ns();
    for (const uint64_t since : c.busy_since) {
      if (since != 0 && now - since >= bound) {
        lk.unlock();
        debug_print("a Python collection has run past METALJAX_GC_TIMEOUT_MS "
                    "(a finalizer blocked?); recovering without it");
        return GcRound::kNone;
      }
    }
    auto req = std::make_shared<Request>();
    req->who =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pthread_self()));
    c.queue.push_back(req);
    // Every queued request gets a thread of its own: one waiting behind a
    // busy call could be the very thread that call is waiting for.
    if (c.queue.size() > static_cast<size_t>(c.idle)) start_collector(c);
    if (c.threads == 0) {
      c.queue.pop_back();
      return GcRound::kNone;
    }
    c.work.notify_one();
    answered = c.done.wait_for(lk, std::chrono::nanoseconds(bound),
                               [&] { return req->answered; });
    collected = answered && req->collected;
    if (!answered && !req->taken) {
      // Nobody will ask for it now: no collector spends a round on it.
      for (auto it = c.queue.begin(); it != c.queue.end(); ++it) {
        if (*it == req) {
          c.queue.erase(it);
          break;
        }
      }
    }
  }
  if (!answered) {
    debug_print("a Python collection did not finish inside "
                "METALJAX_GC_TIMEOUT_MS (a finalizer blocked?); recovering "
                "without it");
    return GcRound::kTimedOut;
  }
  return collected ? GcRound::kCollected : GcRound::kDeclined;
}

bool gc_collect() { return gc_collect_round() != GcRound::kNone; }

const char* gc_round_name(GcRound round) {
  switch (round) {
    case GcRound::kNone:
      return "no collection round";
    case GcRound::kTimedOut:
      return "the collection round timed out";
    case GcRound::kDeclined:
      return "the collection round ran no collection (the asking thread's "
             "own collection is running, or none can run here)";
    case GcRound::kCollected:
      return "a collection ran";
  }
  return "?";
}

void gc_collector_set_idle_exit_for_test(std::chrono::milliseconds idle) {
  g_idle_exit_ms.store(idle.count(), std::memory_order_relaxed);
}

GcCollectorState gc_collector_state_for_test() {
  Collector& c = collector();
  std::lock_guard<std::mutex> lk(c.mu);
  GcCollectorState st;
  st.threads = c.threads;
  st.idle = c.idle;
  st.slots = static_cast<int>(c.busy_since.size());
  st.free_slots = static_cast<int>(c.free_slots.size());
  for (const uint64_t since : c.busy_since) st.busy += since != 0;
  return st;
}

bool Program::step_host(const Entry& e,
                        std::vector<std::optional<mx::array>>& env,
                        bool in_trace) const {
  auto in = [&](size_t i) -> const mx::array& {
    const auto& v = env[e.ins[i]];
    if (!v) throw std::runtime_error("tape: read of a dropped slot");
    return *v;
  };

  switch (e.op) {
    // ops/callbacks.py `_token`: an ordered-effect token carries no data
    // and exists only to be somewhere in the data flow. create_token
    // makes one; after_all joins several into one, which is the same
    // empty array.
    case kToken:
      env[e.outs[0]] = mx::zeros(mx::Shape{0}, mx::bool_);
      break;

    // --- host ops (M5b) --------------------------------------------
    case kHostCall: {
      // The one place a native run leaves the tape. Never inside a
      // trace: a block holding one of these is impure in the Python
      // analysis (interpreter._IMPURE_OPS, custom_call_host_hook), so
      // neither engine ever compiles it -- and a host handler reading
      // tracers would compute on nothing at all.
      if (in_trace)
        throw std::runtime_error("tape: a host call cannot run in a trace");
      std::vector<mx::array> args;
      args.reserve(e.ins.size());
      for (size_t i = 0; i < e.ins.size(); i++) args.push_back(in(i));
      // Whatever the handler needs to enter (an interpreter, a lock) it
      // enters and leaves inside itself, and whatever it raises arrives
      // here as a plain C++ exception -- the recovery ladder above calls
      // what() on it from a stack that holds nothing of the embedder's.
      std::vector<mx::array> res = e.host(args);
      g_stats.host_calls++;
      if (res.size() != e.outs.size())
        throw std::runtime_error("tape: host call result count mismatch");
      for (size_t i = 0; i < res.size(); i++) env[e.outs[i]] = res[i];
      break;
    }

    default:
      return false;
  }
  return true;
}

}  // namespace metaljax
