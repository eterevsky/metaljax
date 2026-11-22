// A thread's FIRST arrival (`BindThread`) against a thread that is evaluating.
//
// `BindThread` gives each thread an MLX stream of its own with
// `mx::new_thread_unsafe_stream`, which inserts that stream's command encoder
// into MLX's process-wide map (backend/metal/eval.cpp
// `new_thread_unsafe_stream`: a plain static `std::unordered_map`, guarded by
// nothing but MLX's own `all_streams()` mutex, which no reader takes).  Every
// MLX primitive an evaluation encodes looks its stream up in that same map
// (device.cpp `get_command_encoder`), with no lock of MLX's own.  The
// plugin's submission lock serializes evaluations against each other; until
// 2026-11 it did not serialize them against another thread's first
// `BindThread`, which ran before the entry point took the lock.  A lookup
// that overlaps an insert can read a bucket array a rehash has just freed
// (two segfaults in `get_command_encoder` on 2026-11-12: execute_test.py's
// "32 executes on 8 threads" and test_gc_hook.py's multi-threaded child), or
// walk a chain the insert is relinking and MISS -- MLX then throws "There is
// no Stream(gpu, N) in current thread.", which the plugin reports as
// INTERNAL.
//
// The shape here is the plugin's own: one thread evaluates under the
// submission lock, as every entry point does, looking its stream up as hard
// as an evaluation can (the lookups an encode does, with no Metal work
// between them), while waves of fresh threads arrive, bind, and evaluate one
// small array each.  Enough fresh threads to grow the map through many
// rehashes.  On the unfixed plugin (BindThread outside the lock) this
// segfaults or misses (rates in notes/bindthread-race-2026-11.md); with the
// stream created under the lock it must do neither, and every value must be
// right.  `local` (BUILD) for the Metal device.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "absl/status/status.h"
#include "metal/metal_stream.h"
#include "mlx/mlx.h"

namespace mlx::core::metal {
class CommandEncoder;
// Exported by MLX (MLX_API, backend/metal/device.h); declared here rather
// than through that header, which drags in metal-cpp.
CommandEncoder& get_command_encoder(Stream s);
}  // namespace mlx::core::metal

namespace mx = mlx::core;

namespace {

int EnvInt(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? std::atoi(v) : fallback;
}

}  // namespace

int main() {
  // 1,200 fresh threads: past the map's rehashes at a few, a dozen, ... and
  // several hundred streams.  Each one also leaves a command queue behind for
  // the life of the process (MLX never removes a thread-unsafe stream), so
  // this is not a number to raise without measuring.
  const int n_threads = EnvInt("BINDRACE_THREADS", 1200);
  const int wave = EnvInt("BINDRACE_WAVE", 8);

  if (absl::Status bound = metaljax::BindThread(); !bound.ok()) {
    std::printf("FAIL the main thread's BindThread: %s\n",
                bound.ToString().c_str());
    return 1;
  }
  {
    metaljax::SubmissionGuard g = metaljax::SubmissionLock();
    mx::eval(mx::ones({4}));
  }

  std::atomic<bool> stop{false};
  std::atomic<long long> lookups{0}, misses{0}, evals{0}, wrong{0};
  std::mutex text_mu;
  std::string first_miss;

  std::thread evaluator([&] {
    if (absl::Status bound = metaljax::BindThread(); !bound.ok()) {
      misses.fetch_add(1);
      std::lock_guard<std::mutex> l(text_mu);
      first_miss = std::string(bound.message());
      return;
    }
    const mx::Stream s = mx::default_stream(mx::Device::gpu);
    const mx::array x = mx::arange(64, mx::float32);
    long long iter = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      {
        metaljax::SubmissionGuard g = metaljax::SubmissionLock();
        for (int k = 0; k < 4096; k++) {
          try {
            (void)&mx::metal::get_command_encoder(s);
            lookups.fetch_add(1, std::memory_order_relaxed);
          } catch (const std::exception& e) {
            if (misses.fetch_add(1) == 0) {
              std::lock_guard<std::mutex> l(text_mu);
              first_miss = e.what();
            }
          }
        }
        if ((iter++ & 7) == 0) {
          try {
            mx::array y = mx::add(x, mx::array(1.0f));
            mx::eval(y);
            evals.fetch_add(1, std::memory_order_relaxed);
            if (y.data<float>()[63] != 64.0f) wrong.fetch_add(1);
          } catch (const std::exception& e) {
            if (misses.fetch_add(1) == 0) {
              std::lock_guard<std::mutex> l(text_mu);
              first_miss = e.what();
            }
          }
        }
      }
      // A gap a waiting thread can take the lock in (the lock is not fair).
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
  });

  std::atomic<long long> fresh_failures{0};
  const auto t0 = std::chrono::steady_clock::now();
  for (int started = 0; started < n_threads;) {
    std::vector<std::thread> batch;
    for (int j = 0; j < wave && started < n_threads; j++, started++) {
      batch.emplace_back([&, k = started] {
        try {
          // A refused bind is a status now; counted with the throws below.
          if (absl::Status bound = metaljax::BindThread(); !bound.ok())
            throw std::runtime_error(std::string(bound.message()));
          metaljax::SubmissionGuard g = metaljax::SubmissionLock();
          mx::array r = mx::multiply(mx::arange(4, mx::float32),
                                     mx::array(static_cast<float>(k)));
          mx::eval(r);
          if (r.data<float>()[3] != 3.0f * static_cast<float>(k))
            wrong.fetch_add(1);
        } catch (const std::exception& e) {
          if (fresh_failures.fetch_add(1) == 0) {
            std::lock_guard<std::mutex> l(text_mu);
            if (first_miss.empty()) first_miss = e.what();
          }
        }
      });
    }
    for (std::thread& t : batch) t.join();
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  stop = true;
  evaluator.join();

  std::printf("fresh threads bound: %d in %.2f s; evaluator lookups %lld, "
              "evals %lld\n",
              n_threads, secs, lookups.load(), evals.load());
  bool ok = true;
  if (misses.load() > 0 || fresh_failures.load() > 0) {
    std::printf("FAIL %lld evaluator lookup(s) and %lld fresh thread(s) "
                "failed; first: %s\n",
                misses.load(), fresh_failures.load(), first_miss.c_str());
    ok = false;
  }
  if (wrong.load() > 0) {
    std::printf("FAIL %lld wrong value(s)\n", wrong.load());
    ok = false;
  }
  if (lookups.load() == 0 || evals.load() == 0) {
    std::printf("FAIL the evaluator never ran\n");
    ok = false;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
