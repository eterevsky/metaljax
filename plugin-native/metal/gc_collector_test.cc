// The collector pool's lifecycle (runtime/host.cc, THE ROUNDS).
//
// A collection point hands its round to a collector thread of the plugin's
// own and waits for it, bounded.  The pool has no fixed size: a request that
// finds no idle collector starts one, the threads beyond `kKeepIdle` (2) exit
// once idle for `idle_exit` (30 s; shortened here), and an exited thread's
// slot is reused.  A slot left marked busy after its call would turn the
// collection off for good: a round finds a call "running" past the bound and
// goes on without asking (kNone) -- quietly, for the rest of the process.
// Every test child in tests/ ends long before 30 s, so this is where the
// lifecycle is pinned, with a C hook standing in for the loader's
// (`GcHook`: nonzero once a collection ran, 0 when it answered without one):
//   * a burst of concurrent rounds gets a thread each, every round collected,
//     and no slot stays busy;
//   * past the idle exit the pool is back to the kept two, the others'
//     slots free; a second burst reuses them (no new slots);
//   * past the bound after all that, a round still collects;
//   * a hook that answers without collecting is kDeclined (which a compile
//     does not lower again for), and `gc_collect` still says a round ran;
//   * a call that blocks past the bound times its round out, a round while
//     it is still blocked is not even posted (kNone), and once it returns
//     the pool answers again;
//   * no collection point, no hook, or a collector's own thread: kNone.
// Not covered: a failed pthread_create (the request then waits for a busy
// thread, bounded) -- nothing short of exhausting the process's threads
// steers it.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "program.h"

namespace {

using metaljax::GcCollectorState;
using metaljax::GcCollectPoints;
using metaljax::GcRound;
using std::chrono::milliseconds;

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) failures++;
}

std::atomic<int> g_calls{0};
std::atomic<int> g_answer{1};
// Wide enough that a burst's six requests overlap inside one call under a
// loaded `bazel test //...` (all margins below are generous for that).
std::atomic<int> g_sleep_ms{450};
std::atomic<int> g_nested{-1};   // what a round asked from inside a call got

int Hook(uint64_t) {
  g_calls++;
  std::this_thread::sleep_for(milliseconds(g_sleep_ms.load()));
  return g_answer.load();
}

// A hook whose call asks for a round itself: on a collector thread.
int NestedHook(uint64_t) {
  GcCollectPoints points(true);
  g_nested = static_cast<int>(metaljax::gc_collect_round());
  return 1;
}

GcRound Round() {
  GcCollectPoints points(true);
  return metaljax::gc_collect_round();
}

// `n` threads asking at once; how each round ended.
std::vector<GcRound> Burst(int n) {
  std::vector<GcRound> rounds(n, GcRound::kNone);
  std::vector<std::thread> threads;
  for (int i = 0; i < n; i++)
    threads.emplace_back([&rounds, i] { rounds[i] = Round(); });
  for (std::thread& t : threads) t.join();
  return rounds;
}

bool All(const std::vector<GcRound>& rounds, GcRound want) {
  for (GcRound r : rounds)
    if (r != want) return false;
  return true;
}

std::string State(const GcCollectorState& s) {
  return "threads=" + std::to_string(s.threads) +
         " idle=" + std::to_string(s.idle) +
         " slots=" + std::to_string(s.slots) +
         " free=" + std::to_string(s.free_slots) +
         " busy=" + std::to_string(s.busy);
}

// The pool once `ok` holds, or after ~3 s.
GcCollectorState StateWhen(bool (*ok)(const GcCollectorState&)) {
  GcCollectorState s = metaljax::gc_collector_state_for_test();
  for (int i = 0; i < 300 && !ok(s); i++) {
    std::this_thread::sleep_for(milliseconds(10));
    s = metaljax::gc_collector_state_for_test();
  }
  return s;
}

}  // namespace

int main() {
  // Read once, at the first round: a bound short enough to outlive here.
  setenv("METALJAX_GC_TIMEOUT_MS", "1000", 1);
  metaljax::gc_collector_set_idle_exit_for_test(milliseconds(300));

  check(Round() == GcRound::kNone, "no hook: no round");
  metaljax::g_gc_hook.store(&Hook);
  check(metaljax::gc_collect_round() == GcRound::kNone,
        "not a collection point: no round");

  // A burst: one collector thread per concurrent request, each collected.
  const int kBurst = 6;
  std::vector<GcRound> rounds = Burst(kBurst);
  check(All(rounds, GcRound::kCollected), "a burst of 6: every round collected");
  GcCollectorState s = metaljax::gc_collector_state_for_test();
  check(s.threads == kBurst && s.slots == kBurst,
        "a burst of 6 grew the pool to 6 threads, 6 slots: " + State(s));
  check(s.busy == 0, "no slot is left busy after its call: " + State(s));

  // Past the idle exit: back to the kept two, the other slots free.
  s = StateWhen([](const GcCollectorState& st) { return st.threads == 2; });
  check(s.threads == 2 && s.idle == 2 && s.free_slots == kBurst - 2 &&
            s.busy == 0,
        "idle past the exit: 2 kept, 4 slots free: " + State(s));

  // A second burst reuses the slots: none made.
  rounds = Burst(kBurst);
  check(All(rounds, GcRound::kCollected),
        "a second burst: every round collected");
  s = metaljax::gc_collector_state_for_test();
  check(s.slots == kBurst && s.busy == 0,
        "the second burst reused the slots: " + State(s));
  s = StateWhen([](const GcCollectorState& st) { return st.threads == 2; });
  check(s.threads == 2 && s.free_slots == kBurst - 2,
        "and shrank again: " + State(s));

  // Past the bound since every call above: a round is still posted and
  // collected (a stale busy slot would make it kNone, "past the bound").
  std::this_thread::sleep_for(milliseconds(1300));
  check(Round() == GcRound::kCollected,
        "past the bound after the bursts: a round still collects");

  // An answer without a collection.
  g_answer = 0;
  check(Round() == GcRound::kDeclined, "a hook answering 0: kDeclined");
  {
    GcCollectPoints points(true);
    check(metaljax::gc_collect(), "...which gc_collect still counts a round");
  }
  g_answer = 1;

  // A call blocked past the bound: its round times out, a round while it is
  // still blocked is not posted, and once it returns the pool answers.
  g_sleep_ms = 3000;
  const auto t0 = std::chrono::steady_clock::now();
  check(Round() == GcRound::kTimedOut, "a call blocked past the bound: "
                                       "kTimedOut");
  const double waited =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  check(waited >= 0.9 && waited < 2.5,
        "...after the bound (" + std::to_string(waited) + " s)");
  g_sleep_ms = 0;
  // ...the call itself began a moment after the wait did: make sure it has
  // been running longer than the bound (it returns ~3 s after it began).
  std::this_thread::sleep_for(milliseconds(400));
  const auto t1 = std::chrono::steady_clock::now();
  check(Round() == GcRound::kNone, "a round while it is blocked: kNone");
  check(std::chrono::steady_clock::now() - t1 < milliseconds(500),
        "...at once");
  s = StateWhen([](const GcCollectorState& st) { return st.busy == 0; });
  check(s.busy == 0, "the blocked call returned: " + State(s));
  check(Round() == GcRound::kCollected, "then a round collects again");

  // On a collector thread: no round (a collection inside a collection).
  metaljax::g_gc_hook.store(&NestedHook);
  check(Round() == GcRound::kCollected, "a hook that asks for a round");
  check(g_nested.load() == static_cast<int>(GcRound::kNone),
        "...got none on the collector thread");
  metaljax::g_gc_hook.store(nullptr);
  check(Round() == GcRound::kNone, "hook cleared: no round");

  std::printf("%s: %d failures (%d hook calls)\n",
              failures ? "FAIL" : "PASS", failures, g_calls.load());
  return failures ? 1 : 0;
}
