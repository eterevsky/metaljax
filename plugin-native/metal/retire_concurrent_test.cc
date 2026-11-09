// `retire_failed_eval` under METALJAX_CONCURRENT_EXECUTE=1.
//
// In that mode the submission lock serializes nothing.  A retire used to
// leave the stream alone there (another thread may be encoding into it,
// runtime/memory.cc) -- and the failed eval's open command buffer then
// poisoned the next eval on the stream silently: a pack wave whose evals
// threw came back at relative error 1.0, 3 runs of 3
// (logs/jax0120/donfollow/pr1-semantics/pk.log).  Every retire commits now,
// in every mode.  This pins it on a real leftover: an eval that threw
// mid-walk (a kernel whose Metal library cannot build, after a real kernel
// was encoded), so the open command buffer holds work -- which the retire
// commits, waits for, and finds clean, and the stream is whole after it.
// Built against the round before this one (FIX3, which committed only when
// asked to `force`), the commit check fails.
//
// Its own binary: the mode is read once per process, before anything runs.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

#include "mlx/mlx.h"
#include "program.h"

namespace mx = mlx::core;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

// An eval that throws with work already encoded: `x + 1` (a real kernel, its
// 4 MB output dropped by the throw) feeding a kernel that cannot build.
void throw_mid_walk() {
  mx::array t = mx::add(mx::zeros({1 << 20}, mx::float32), mx::array(1.0f));
  auto bad = mx::fast::metal_kernel("mjn_retire_concurrent_fail", {"x"},
                                    {"out"}, "this is not metal;");
  std::vector<mx::array> out =
      bad({t}, std::vector<mx::Shape>{mx::Shape{1 << 20}},
          std::vector<mx::Dtype>{mx::float32},
          std::tuple<int, int, int>{1 << 20, 1, 1},
          std::tuple<int, int, int>{256, 1, 1}, {}, std::nullopt, false, {});
  mx::eval(out);
}

}  // namespace

int main() {
  setenv("METALJAX_CONCURRENT_EXECUTE", "1", 1);
  // A working stream first: everything before the throw completes.
  mx::eval(mx::add(mx::ones({16}), mx::array(1.0f)));
  mx::synchronize();

  bool threw = false;
  try {
    throw_mid_walk();
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("Unable to build metal library") !=
            std::string::npos;
  }
  check(threw, "the eval threw mid-walk (a kernel that cannot build)");

  const uint64_t before = mx::metal::dispatch_stats().command_buffers;
  const bool clean = metaljax::retire_failed_eval();
  const mx::metal::DispatchStats d = mx::metal::dispatch_stats();
  check(d.command_buffers > before,
        "under concurrent execute: the leftover command buffer is committed");
  check(d.completed_command_buffers == d.command_buffers,
        "...and waited for, handlers included");
  check(clean, "...and it completed clean (nothing it wrote was freed)");

  // The stream is whole afterwards.
  mx::array r = mx::multiply(mx::arange(8, mx::float32), mx::array(2.0f));
  mx::eval(r);
  check(r.data<float>()[7] == 14.0f, "the next eval on the stream is right");

  std::printf("%s (%d failure%s)\n", failures ? "FAIL" : "PASS", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
