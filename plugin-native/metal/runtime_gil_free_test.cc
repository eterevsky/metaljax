// The executor runtime, driven from a process that has no Python in it.
//
// Phase 2 P1's proof: `native/program.h` is a plain C++ interface, so a tape
// can be built and replayed on the GPU with no interpreter, no GIL and no
// nanobind anywhere in the image.  Until the plugin's CompileAndLoad grows an
// engine this is the only thing that exercises the runtime the way phase 2
// will, and it is deliberately end-to-end: real mx::arrays, real Metal
// kernels, exact numbers.
//
// Four things are checked, in order of what would hurt most to get wrong:
//
//   1. the image really is Python-free (dyld's loaded-image list, plus a
//      dlsym for CPython's entry points -- a dependency could arrive through
//      any of XLA's transitive deps, and this is the check that would catch
//      it);
//   2. a tape built through the C++ API interprets to the right bytes;
//   3. the same tape through mx::compile does too, which is what says the
//      engine-owned cache ids of compile.cc work outside the extension --
//      MLX's own convention is to key that cache by the address of a *Python*
//      function object;
//   4. a dynamic while runs its regions the RIGHT NUMBER OF TIMES -- the one
//      property the pipelined loop can break, and only for a region that
//      leaves the tape, which is why it is stated here (P8.5);
//   5. a host call runs with the plugin's submission lock YIELDED, a thread
//      waiting on a busy program yields it too, and a host call re-entering
//      its own program is an error (0.12.0: holding the lock across the
//      embedder's GIL-taking callback deadlocked jax processes).  A broken
//      yield shows as this test hanging into bazel's timeout;
//   6. once a host CALLBACK has run, no recovery runs the program or the
//      loop body again (through 0.11.9 and the first 0.12.0 drafts, a
//      "Resource limit" failure -- Metal's, or only those words in a
//      callback's error text -- ran the program up to 3 times and a loop
//      body up to 4, repeating every callback in them), a callback's
//      failure is never classified as a resource limit or a governor
//      refusal, whatever its text says, and Metal's limit that is NOT
//      retried still leaves MLX's buffer cache cleared;
//   7. a program run from inside a host callback keeps its own list of
//      unproven msl plans and leaves the caller's alone (a nested run used
//      to clear the outer run's, whose kernels then went unproven to an
//      async submission).

#include <dlfcn.h>
#include <mach-o/dyld.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "host_callback.h"
#include "metal/metal_stream.h"
#include "program.h"

namespace {

namespace mx = mlx::core;
using metaljax::Program;

int g_failures = 0;

// Cases 5 and 6's embedder: a C trampoline, like the plugin's ctypes one,
// that runs whatever the case puts here and reports `g_test_rc` (with
// `g_test_error` as its message when that is not 0).
std::function<void()> g_test_callback;
int32_t g_test_rc = 0;
std::string g_test_error;

int32_t TestTrampoline(int32_t, int32_t, const metaljax::MetaljaxHostBuffer*,
                       int32_t, const metaljax::MetaljaxHostBuffer*,
                       char* error, int32_t error_len) {
  if (g_test_callback) g_test_callback();
  if (g_test_rc != 0 && error_len > 0)
    std::snprintf(error, static_cast<size_t>(error_len), "%s",
                  g_test_error.c_str());
  return g_test_rc;
}

// What MLX's allocator says at Metal's live-buffer cap (the text the
// runtime's `is_resource_limit` looks for).
const char kMetalLimit[] =
    "[metal::malloc] Resource limit (499000) exceeded.";

void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
  if (!ok) g_failures++;
}

void check_close(float got, float want, const std::string& what) {
  const bool ok = std::fabs(got - want) <= 1e-5f * (1.0f + std::fabs(want));
  std::printf("%s %s (got %g, want %g)\n", ok ? "  ok  " : "  FAIL",
              what.c_str(), got, want);
  if (!ok) g_failures++;
}

// The registry, read as the plain C++ table it now is.  Looking the opcodes
// up by name rather than spelling the enum is the point: it is the same
// lookup src/metaljax/tape.py did, minus the dict.
int opcode(const std::string& name) {
  for (const auto& kv : metaljax::opcodes())
    if (kv.first == name) return kv.second;
  check(false, "opcode " + name + " is in the registry");
  return -1;
}

// out0 = a * b + a  (f32[2,3]);  out1 = sum(out0)  (f32 scalar).
//
// Small on purpose, but it covers the three shapes of entry a replay has:
// binary elementwise, a constant the Program owns for its lifetime (the
// reduce's init), and a structured op that reads an attribute vector.
void build(Program& p) {
  const int mul = opcode("stablehlo.multiply");
  const int add = opcode("stablehlo.add");
  const int cst = opcode("stablehlo.constant");
  const int red = opcode("stablehlo.reduce");
  // slots: 0 a, 1 b, 2 a*b, 3 a*b+a, 4 the reduce's init, 5 the sum
  p.add(mul, {0, 1}, {2}, {}, std::nullopt, {}, {}, 24, {}, nullptr, {});
  p.add(add, {2, 0}, {3}, {}, std::nullopt, {2}, {}, 24, {}, nullptr, {});
  p.add(cst, {}, {4}, {}, mx::array(0.0f), {}, {}, 4, {}, nullptr, {});
  // [kind=0 sum, ndims=2, dims 0 and 1]
  p.add(red, {3, 4}, {5}, {0, 2, 0, 1}, std::nullopt, {4}, {}, 4, {}, nullptr,
        {});
  p.set_outputs({3, 5}, {});
}

void verify(const std::vector<mx::array>& outs, const std::vector<float>& a,
            const std::vector<float>& b, const std::string& what) {
  if (outs.size() != 2) {
    check(false, what + ": two results");
    return;
  }
  mx::array elt = outs[0], sum = outs[1];
  elt.eval();
  sum.eval();
  bool shape_ok = elt.shape() == mx::Shape{2, 3} && sum.shape().empty() &&
                  elt.dtype() == mx::float32 && sum.dtype() == mx::float32;
  check(shape_ok, what + ": shapes and dtypes");
  if (!shape_ok) return;
  const float* got = elt.data<float>();
  float want_sum = 0.0f;
  bool all = true;
  for (size_t i = 0; i < a.size(); i++) {
    const float want = a[i] * b[i] + a[i];
    want_sum += want;
    if (std::fabs(got[i] - want) > 1e-5f * (1.0f + std::fabs(want)))
      all = false;
  }
  check(all, what + ": a*b+a elementwise");
  check_close(*sum.data<float>(), want_sum, what + ": sum of all six");
}

// Nothing in this process may be CPython.  Both halves matter: a static link
// would not show up in dyld's image list, and a dynamic one would not
// necessarily be findable by name if it were loaded with RTLD_LOCAL -- so ask
// both ways.
//
// Matched on the image's BASENAME, not its path: `libmlx.dylib` is loaded out
// of the build venv's site-packages (that is where the wheel keeps it, and
// what the @mlx rpath points at), so a substring match on the path flags
// "python3.14" in a directory name and proves nothing.
void check_no_python() {
  std::vector<std::string> offenders;
  for (uint32_t i = 0; i < _dyld_image_count(); i++) {
    const char* name = _dyld_get_image_name(i);
    if (name == nullptr) continue;
    const char* slash = std::strrchr(name, '/');
    const char* base = slash != nullptr ? slash + 1 : name;
    if (std::strncmp(base, "libpython", 9) == 0 ||
        std::strncmp(base, "Python", 6) == 0 ||
        std::strstr(base, "cpython-") != nullptr ||
        std::strstr(base, "nanobind") != nullptr ||
        std::strstr(name, "Python.framework") != nullptr)
      offenders.emplace_back(name);
  }
  if (!offenders.empty())
    for (const std::string& o : offenders)
      std::printf("       loaded image: %s\n", o.c_str());
  check(offenders.empty(), "no Python/nanobind image is loaded");
  check(dlsym(RTLD_DEFAULT, "Py_Initialize") == nullptr &&
            dlsym(RTLD_DEFAULT, "Py_IsInitialized") == nullptr &&
            dlsym(RTLD_DEFAULT, "PyGILState_Ensure") == nullptr,
        "CPython's entry points are not resolvable");
  check(!metaljax::g_gc_hook,
        "the gc hook is empty (nothing to collect without an interpreter)");
}

}  // namespace

int main() {
  std::printf("metaljax runtime, no interpreter in the process\n");
  std::printf("  device: %s\n",
              mx::default_device() == mx::Device::gpu ? "gpu" : "cpu");
  check(mx::default_device() == mx::Device::gpu, "MLX's default device is the GPU");

  check_no_python();

  // The cadences the Python engine would copy in; here they are just the
  // defaults, restated through the same entry point a phase-2 compile path
  // will use.
  metaljax::configure(/*eager_flush_bytes=*/1024LL << 20,
                      /*flush_sync_every=*/1,
                      /*flush_clear_bytes=*/32768LL << 20,
                      /*flush_footprint_bytes=*/49152LL << 20,
                      /*flush_floor_bytes=*/2048LL << 20,
                      /*flush_main_flushes=*/8,
                      /*flush_earn_mult=*/2,
                      /*loop_clear_cost=*/500000,
                      /*ingest_clear_bytes=*/8LL << 30, /*while_pipeline=*/1,
                      /*chunk_inflight=*/4, /*while_submit_ahead=*/1,
                      /*while_ahead_copy_bytes=*/128LL << 20,
                      /*loop_inflight_bytes=*/1024LL << 20,
                      /*debug=*/false, /*memdbg=*/false);

  const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::vector<float> b = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};
  auto args = [&]() {
    return std::vector<mx::array>{
        mx::array(a.data(), mx::Shape{2, 3}, mx::float32),
        mx::array(b.data(), mx::Shape{2, 3}, mx::float32)};
  };

  // 1. the op-by-op walk.
  {
    Program p(/*num_slots=*/6, /*num_args=*/2);
    build(p);
    check(p.num_ops() == 4, "tape holds four entries");
    // Six slots, but a*b is dropped the moment the add has read it, so the
    // environment never holds more than five at once.
    check(p.max_live() == 5, "liveness pruning caps the environment at five");
    verify(p.run(args()), a, b, "interpreted");
  }

  // 2. the same tape as one compiled graph.
  {
    const int64_t compiles = metaljax::g_stats.compiles;
    const int64_t calls = metaljax::g_stats.compiled_calls;
    Program p(/*num_slots=*/6, /*num_args=*/2);
    build(p);
    p.set_compile(/*on=*/true, /*anchors=*/{}, /*max_repeat=*/1);
    check(p.may_compile(1), "the program says it may compile");
    verify(p.run(args()), a, b, "compiled (first call: traced)");
    verify(p.run(args()), a, b, "compiled (second call: replayed)");
    check(!p.compiled_dropped(), "the compiled path was never retired");
    check(metaljax::g_stats.compiles == compiles + 1,
          "exactly one mx::compile trace was built");
    check(metaljax::g_stats.compiled_calls == calls + 2,
          "both calls went through the compiled graph");
  }

  // 3. a dynamic while whose COND has an effect, and the pure loops it must
  //    not slow down.  The pipelined loop builds iteration t+1 before it
  //    reads t's condition, which is free for a pure region and a second
  //    print (or a second callback) for one that leaves the tape -- so a
  //    host call anywhere in either region keeps the serial shape.  Counted
  //    HERE rather than in tests/: a host call cannot reach the runtime
  //    through the plugin's PJRT surface, so this is the only process in
  //    which the rule can be stated end to end.
  {
    const std::vector<int> want_calls{6, 0, 5};
    for (int variant = 0; variant < 3; variant++) {
      const bool cond_host = variant == 0, body_host = variant == 2;
      int calls = 0;
      metaljax::HostFn count =
          [&calls](const std::vector<mx::array>&) -> std::vector<mx::array> {
        calls++;
        return {};
      };
      auto cond = std::make_shared<Program>(/*num_slots=*/3, /*num_args=*/1);
      cond->add(opcode("stablehlo.constant"), {}, {1}, {}, mx::array(5),
                {}, {}, 4, {}, nullptr, {});
      if (cond_host)
        cond->add(opcode("metaljax.host_call"), {0}, {}, {}, std::nullopt, {},
                  {}, 0, {}, nullptr, count);
      // [direction] 2 = LT
      cond->add(opcode("stablehlo.compare"), {0, 1}, {2}, {2}, std::nullopt,
                {1}, {}, 1, {}, nullptr, {});
      cond->set_outputs({2}, {});

      auto body = std::make_shared<Program>(/*num_slots=*/3, /*num_args=*/1);
      body->add(opcode("stablehlo.constant"), {}, {1}, {}, mx::array(1), {},
                {}, 4, {}, nullptr, {});
      if (body_host)
        body->add(opcode("metaljax.host_call"), {0}, {}, {}, std::nullopt, {},
                  {}, 0, {}, nullptr, count);
      body->add(opcode("stablehlo.add"), {0, 1}, {2}, {}, std::nullopt, {1},
                {}, 4, {}, nullptr, {});
      body->set_outputs({2}, {});

      Program p(/*num_slots=*/2, /*num_args=*/1);
      // [ncarry, ncond_caps, nbody_caps, counted, k, bound_kind, bound,
      //  cost, period, chunkable, kmax, body_compile_max]
      p.add(opcode("stablehlo.while"), {0}, {1},
            {1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1}, std::nullopt, {},
            {cond, body}, 4, {}, nullptr, {});
      p.set_outputs({1}, {});

      const int64_t serial = metaljax::g_stats.serial_loops;
      const int64_t piped = metaljax::g_stats.pipelined_loops;
      std::vector<mx::array> outs = p.run({mx::array(0)});
      outs[0].eval();
      const std::string what =
          cond_host ? "impure cond" : (body_host ? "impure body" : "pure");
      check(outs.size() == 1 && outs[0].item<int>() == 5,
            "dynamic while (" + what + "): five iterations");
      check(calls == want_calls[variant],
            "dynamic while (" + what + "): the host call ran " +
                std::to_string(calls) + " times, want " +
                std::to_string(want_calls[variant]));
      const bool pipelined = metaljax::g_stats.pipelined_loops == piped + 1 &&
                             metaljax::g_stats.serial_loops == serial;
      const bool went_serial =
          metaljax::g_stats.serial_loops == serial + 1 &&
          metaljax::g_stats.pipelined_loops == piped;
      check(variant == 1 ? pipelined : went_serial,
            "dynamic while (" + what + "): ran " +
                std::string(variant == 1 ? "pipelined" : "serial"));
    }
  }

  // 5. the submission lock around host CALLBACKS (runtime/host_callback.cc;
  //    the yield hooks are installed by metal_stream.cc).  Driven through
  //    MakeHostCallback and a C trampoline, as the plugin's bridge is.
  {
    auto p = std::make_shared<Program>(/*num_slots=*/2, /*num_args=*/1);
    const std::thread::id main_id = std::this_thread::get_id();
    bool reentry_raised = false, other_took_lock = false;
    bool waiter_yielded = false;
    std::string reentry_message;
    std::atomic<int> waiter_phase{0};
    std::thread waiter;
    g_test_callback = [&] {
      if (std::this_thread::get_id() != main_id) return;  // the waiter's run
      // (a) a callback calling the program it runs in: an error, not a hang
      try {
        p->run({mx::array(0)});
      } catch (const std::exception& e) {
        reentry_raised = true;
        reentry_message = e.what();
      }
      // (b) the lock is yielded: another thread takes it (hangs otherwise)
      std::thread other([&] {
        metaljax::SubmissionGuard g = metaljax::SubmissionLock();
        other_took_lock = true;
      });
      other.join();
      // (c) a thread that holds the lock and waits for THIS program yields
      //     it while it waits (hangs otherwise: it would keep the lock this
      //     run needs back, waiting for a run that cannot finish)
      waiter = std::thread([&] {
        check(metaljax::BindThread().ok(), "the waiter's BindThread");
        metaljax::SubmissionGuard g = metaljax::SubmissionLock();
        waiter_phase = 1;
        p->run({mx::array(0)});
      });
      while (waiter_phase.load() == 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      std::thread third([&] {
        metaljax::SubmissionGuard g = metaljax::SubmissionLock();
        waiter_yielded = true;
      });
      third.join();
    };
    metaljax::SetCallbackTrampoline(&TestTrampoline);
    metaljax::HostFn fn = metaljax::MakeHostCallback(
        /*index=*/1, {metaljax::kHostInt32}, /*results=*/{});
    p->add(opcode("metaljax.host_call"), {0}, {}, {}, std::nullopt, {}, {}, 0,
           {}, nullptr, fn);
    p->add(opcode("stablehlo.constant"), {}, {1}, {}, mx::array(7), {}, {}, 4,
           {}, nullptr, {});
    p->set_outputs({1}, {});
    std::vector<mx::array> outs;
    {
      metaljax::SubmissionGuard g = metaljax::SubmissionLock();
      outs = p->run({mx::array(0)});
    }
    if (waiter.joinable()) waiter.join();
    outs[0].eval();
    check(outs[0].item<int>() == 7, "callback program: ran to its result");
    check(reentry_raised &&
              reentry_message.find("re-entrantly") != std::string::npos,
          "a callback re-entering its program raises (" + reentry_message +
              ")");
    check(other_took_lock, "a callback runs with the submission lock yielded");
    check(waiter_yielded,
          "a thread waiting on a busy program yields the submission lock");
  }

  // 6. no recovery reruns a program, or a loop body, once a host CALLBACK in
  //    it has run (program.h `host_callbacks_entered`), and a callback's
  //    failure is never a resource limit or a governor refusal.  `metal_`
  //    is a raw host entry (not a callback: host LAPACK's kind) that fails
  //    with Metal's own buffer-limit text, the failure the ladders retry.
  {
    metaljax::SetCallbackTrampoline(&TestTrampoline);
    int callbacks = 0;
    g_test_callback = [&callbacks] { callbacks++; };
    g_test_rc = 0;
    g_test_error.clear();
    const int host = opcode("metaljax.host_call");
    auto callback = [] {
      return metaljax::MakeHostCallback(/*index=*/1, {metaljax::kHostInt32},
                                        /*results=*/{});
    };
    // fails with Metal's limit while `fail(carry)`, counting its runs
    auto metal_limit = [](int& runs, std::function<bool(int)> fail) {
      return metaljax::HostFn(
          [&runs, fail](const std::vector<mx::array>& in)
              -> std::vector<mx::array> {
            runs++;
            mx::array c = in[0];
            c.eval();
            if (fail(c.item<int>())) throw std::runtime_error(kMetalLimit);
            return {};
          });
    };
    // Leaves a 4 MiB buffer in MLX's cache, the bytes `cleared` looks for.
    constexpr size_t kSeed = size_t{4} << 20;
    auto seed_cache = [] {
      {
        // arange, not zeros: a zeros is one element broadcast
        mx::array big = mx::arange(0.0, static_cast<double>(1 << 20), 1.0,
                                   mx::float32);
        big.eval();
      }
      // The command buffer's completion handler drops its reference to the
      // buffer on Metal's own thread, a moment after eval returns.
      mx::synchronize();
      for (int i = 0; i < 500 && mx::get_cache_memory() < kSeed; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      return mx::get_cache_memory() >= kSeed;
    };
    // The seeded buffer is gone (a failed run's own small arrays may land in
    // the cache after the clear; 4 MiB of them cannot).
    auto cleared = [] { return mx::get_cache_memory() < kSeed; };
    auto run_expecting_error = [](Program& p, std::string* what) {
      try {
        std::vector<mx::array> outs = p.run({mx::array(0)});
        for (mx::array& o : outs) o.eval();
      } catch (const std::exception& e) {
        *what = e.what();
        return true;
      }
      return false;
    };

    // (a) Metal's limit AFTER a callback: one run, the error stands.
    {
      callbacks = 0;
      int metal_runs = 0;
      const int64_t retries = metaljax::g_stats.limit_retries;
      Program p(/*num_slots=*/1, /*num_args=*/1);
      p.add(host, {0}, {}, {}, std::nullopt, {}, {}, 0, {}, nullptr,
            callback());
      p.add(host, {0}, {}, {}, std::nullopt, {}, {}, 0, {}, nullptr,
            metal_limit(metal_runs, [](int) { return true; }));
      p.set_outputs({0}, {});
      std::string what;
      const bool seeded = seed_cache();
      const bool raised = run_expecting_error(p, &what);
      check(raised && what.find("Resource limit") != std::string::npos,
            "limit after a callback: the error reaches the caller");
      check(callbacks == 1 && metal_runs == 1 &&
                metaljax::g_stats.limit_retries == retries,
            "limit after a callback: no rerun (callback ran " +
                std::to_string(callbacks) + "x, want 1)");
      check(seeded && cleared(),
            "limit after a callback: MLX's cache was cleared all the same (" +
                std::to_string(mx::get_cache_memory()) + " bytes cached)");
    }

    // (b) ...and BEFORE any callback the ladder still retries: nothing has
    //     happened to the world yet.
    {
      callbacks = 0;
      int metal_runs = 0;
      Program p(/*num_slots=*/1, /*num_args=*/1);
      p.add(host, {0}, {}, {}, std::nullopt, {}, {}, 0, {}, nullptr,
            metal_limit(metal_runs, [&metal_runs](int) {
              return metal_runs == 1;   // the first run only
            }));
      p.add(host, {0}, {}, {}, std::nullopt, {}, {}, 0, {}, nullptr,
            callback());
      p.set_outputs({0}, {});
      std::string what;
      const bool raised = run_expecting_error(p, &what);
      check(!raised && metal_runs == 2 && callbacks == 1,
            "limit before any callback: retried once, callback ran once (" +
                std::to_string(callbacks) + "x)");
    }

    // (c) a callback that FAILS with "Resource limit", or the governor's
    //     words, in its text (a Python traceback quotes source lines and
    //     chained causes): a callback failure, run once, never classified
    //     as either.
    for (const char* words :
         {"    raise ValueError(\"quota\")  # Resource limit\n"
          "ValueError: quota",
          "ValueError: metaljax out of memory (the user's own words)"}) {
      callbacks = 0;
      g_test_rc = 1;
      g_test_error =
          std::string("Traceback (most recent call last):\n") + words;
      Program p(/*num_slots=*/1, /*num_args=*/1);
      p.add(host, {0}, {}, {}, std::nullopt, {}, {}, 0, {}, nullptr,
            callback());
      p.set_outputs({0}, {});
      std::string what;
      const bool raised = run_expecting_error(p, &what);
      const std::runtime_error as_thrown(what);
      const std::string tail = g_test_error.substr(g_test_error.rfind('\n'));
      check(raised && callbacks == 1 &&
                what.find(tail) != std::string::npos,
            "a failing callback (" + tail.substr(1, 40) + "): one run (" +
                std::to_string(callbacks) + "x, want 1)");
      check(what.rfind(metaljax::kHostCallbackFailed, 0) == 0 &&
                metaljax::is_host_callback_error(as_thrown) &&
                !metaljax::is_resource_limit(as_thrown) &&
                !metaljax::is_oom(as_thrown),
            "a failing callback is neither a resource limit nor an OOM");
    }
    g_test_rc = 0;
    g_test_error.clear();

    // (d) a dynamic while whose body runs a callback, then hits Metal's
    //     limit at carry 2: three iterations' callbacks, no retried step.
    {
      callbacks = 0;
      int metal_runs = 0;
      auto cond = std::make_shared<Program>(/*num_slots=*/3, /*num_args=*/1);
      cond->add(opcode("stablehlo.constant"), {}, {1}, {}, mx::array(5), {},
                {}, 4, {}, nullptr, {});
      cond->add(opcode("stablehlo.compare"), {0, 1}, {2}, {2}, std::nullopt,
                {1}, {}, 1, {}, nullptr, {});
      cond->set_outputs({2}, {});
      auto body = std::make_shared<Program>(/*num_slots=*/3, /*num_args=*/1);
      body->add(host, {0}, {}, {}, std::nullopt, {}, {}, 0, {}, nullptr,
                callback());
      body->add(host, {0}, {}, {}, std::nullopt, {}, {}, 0, {}, nullptr,
                metal_limit(metal_runs, [](int c) { return c == 2; }));
      body->add(opcode("stablehlo.constant"), {}, {1}, {}, mx::array(1), {},
                {}, 4, {}, nullptr, {});
      body->add(opcode("stablehlo.add"), {0, 1}, {2}, {}, std::nullopt, {1},
                {}, 4, {}, nullptr, {});
      body->set_outputs({2}, {});
      Program p(/*num_slots=*/2, /*num_args=*/1);
      p.add(opcode("stablehlo.while"), {0}, {1},
            {1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1}, std::nullopt, {},
            {cond, body}, 4, {}, nullptr, {});
      p.set_outputs({1}, {});
      std::string what;
      const bool seeded = seed_cache();
      const bool raised = run_expecting_error(p, &what);
      check(raised && what.find("Resource limit") != std::string::npos,
            "while body: the limit reaches the caller");
      check(callbacks == 3 && metal_runs == 3,
            "while body: each iteration's callback ran once (" +
                std::to_string(callbacks) + " callbacks, want 3)");
      check(seeded && cleared(),
            "while body: MLX's cache was cleared all the same (" +
                std::to_string(mx::get_cache_memory()) + " bytes cached)");
    }
    g_test_callback = nullptr;
  }

  // 7. a run from inside a host callback (a DIFFERENT program, the same
  //    thread) and the outer run's unproven msl plans.  The outer list is
  //    stood in for by a sentinel the callback puts there itself and takes
  //    away again before the outer run settles -- it is never dereferenced.
  {
    metaljax::SetCallbackTrampoline(&TestTrampoline);
    alignas(8) static char sentinel_storage[8];
    auto* const sentinel =
        reinterpret_cast<metaljax::MslPlan*>(sentinel_storage);
    int64_t inner_saw = -1;
    bool outer_kept = false, inner_ran = false;
    auto inner = std::make_shared<Program>(/*num_slots=*/2, /*num_args=*/1);
    inner->add(opcode("metaljax.host_call"), {0}, {}, {}, std::nullopt, {},
               {}, 0, {}, nullptr,
               metaljax::HostFn([&inner_saw](const std::vector<mx::array>&)
                                    -> std::vector<mx::array> {
                 inner_saw =
                     static_cast<int64_t>(metaljax::t_msl_pending.size());
                 return {};
               }));
    inner->add(opcode("stablehlo.constant"), {}, {1}, {}, mx::array(3), {},
               {}, 4, {}, nullptr, {});
    inner->set_outputs({1}, {});
    g_test_callback = [&] {
      metaljax::t_msl_pending.push_back(sentinel);
      std::vector<mx::array> got = inner->run({mx::array(0)});
      got[0].eval();
      inner_ran = got[0].item<int>() == 3;
      outer_kept = metaljax::t_msl_pending.size() == 1 &&
                   metaljax::t_msl_pending[0] == sentinel;
      metaljax::t_msl_pending.clear();   // never seen by the outer settle
    };
    g_test_rc = 0;
    Program p(/*num_slots=*/2, /*num_args=*/1);
    p.add(opcode("metaljax.host_call"), {0}, {}, {}, std::nullopt, {}, {}, 0,
          {}, nullptr,
          metaljax::MakeHostCallback(/*index=*/1, {metaljax::kHostInt32},
                                     /*results=*/{}));
    p.add(opcode("stablehlo.constant"), {}, {1}, {}, mx::array(7), {}, {}, 4,
          {}, nullptr, {});
    p.set_outputs({1}, {});
    std::vector<mx::array> outs = p.run({mx::array(0)});
    outs[0].eval();
    g_test_callback = nullptr;
    check(inner_ran && outs[0].item<int>() == 7,
          "nested run: both programs ran to their results");
    check(inner_saw == 0,
          "nested run: the inner run starts with an empty msl list (saw " +
              std::to_string(inner_saw) + ")");
    check(outer_kept,
          "nested run: the outer run's msl list survives the inner run");
    check(metaljax::t_msl_pending.empty(),
          "nested run: nothing is left pending after the outer run");
  }

  if (g_failures == 0) {
    std::printf("native runtime executed GIL-free: ok\n");
    return 0;
  }
  std::printf("native runtime executed GIL-free: FAILED (%d checks)\n",
              g_failures);
  return 1;
}
