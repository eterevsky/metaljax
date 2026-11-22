// A thread's FIRST entry, when the machine refuses it a command queue.
//
// Every PJRT entry point that touches MLX binds the calling thread first
// (metal_stream.h `BindThread`): on a thread's first arrival that makes the
// thread an MLX stream, whose CommandEncoder asks Metal for a command queue
// -- and MLX throws `[metal::CommandEncoder] Failed to make new command
// queue.` when Metal answers nil.  An exception out of an entry point crosses
// the PJRT C API, which does not catch (in jax a bare RuntimeError, in
// another embedder std::terminate), so each entry point must return that
// refusal as a status: RESOURCE_EXHAUSTED, the machine saying no.
//
// Nothing has made queue creation fail for real (notes/
// bindthread-race-2026-11.md, "Thread churn"), so the test makes Metal say
// no: it re-executes itself under rsrc_limit_interpose.dylib, whose
// `metaljax_test_refuse_queue` switch answers -[MTLDevice newCommandQueue]
// with nil.  With the switch on, a FRESH thread makes its first entry through
// each class of entry point -- a host transfer in, an execute, host reads
// (ToLiteral, CopyRawToHost, the external reference) of a buffer the main
// thread made, a device copy, a compile -- and must get RESOURCE_EXHAUSTED
// with nothing escaping (every call is wrapped in try/catch, so a plugin
// that lets the exception out FAILS here instead of aborting), Metal asked
// for exactly one queue; the transfer must run its host-buffer callback
// once.  The main thread, bound before, keeps working
// while the switch is on.  Switched off, the SAME thread's next entry binds
// and returns right values: a refused bind is not sticky.
//
// Then 200 fresh threads are refused one after another, and what that leaves
// in MLX is counted (`mx::get_streams()`: MLX's process-wide stream list
// keeps the entry a failed creation made, with no encoder behind it).
//
// Last, the interposer's `metaljax_test_refuse_event` switch answers
// -[MTLDevice newSharedEvent] with nil: the event every MLX eval makes
// before its tape ("[Event::Event] Failed to create Metal shared event."),
// the same class of refusal, met by a BOUND thread's evaluation too.  Each
// entry class on the main thread and on a fresh one: the ones that evaluate
// (an execute, a device copy, a compile) must return RESOURCE_EXHAUSTED
// naming the event, the others work or return the same; then the same
// thread's next call works.
//
// Only the entry points are called, never BindThread itself, so this compiles
// against a plugin whose BindThread throws as against one that returns a
// status.

#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>   // _NSGetExecutablePath
#include <stdlib.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "metal/metal_client.h"
#include "metal/metal_stream.h"
#include "mlir/IR/MLIRContext.h"
#include "mlx/mlx.h"
#include "xla/literal.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape_util.h"

namespace {

namespace mx = mlx::core;

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

// The interposer's switch (rsrc_limit_interpose.c
// `metaljax_test_refuse_queue`): 0 when it took, -1 when the method could not
// be swapped, -2 when the interposer is not in this process.
int RefuseQueue(bool on) {
  using Fn = int (*)(int);
  auto fn =
      reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "metaljax_test_refuse_queue"));
  return fn == nullptr ? -2 : fn(on ? 1 : 0);
}

// ...and how many queues it has refused so far (-1 without the interposer).
int QueuesRefused() {
  const int* n = static_cast<const int*>(
      dlsym(RTLD_DEFAULT, "metaljax_test_queue_refused"));
  return n == nullptr ? -1 : __atomic_load_n(n, __ATOMIC_RELAXED);
}

// The interposer's shared-event switch (`metaljax_test_refuse_event`), and
// how many events it has refused so far: as the queue's above.
int RefuseEvent(bool on) {
  using Fn = int (*)(int);
  auto fn =
      reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "metaljax_test_refuse_event"));
  return fn == nullptr ? -2 : fn(on ? 1 : 0);
}

int EventsRefused() {
  const int* n = static_cast<const int*>(
      dlsym(RTLD_DEFAULT, "metaljax_test_event_refused"));
  return n == nullptr ? -1 : __atomic_load_n(n, __ATOMIC_RELAXED);
}

// Re-execute this binary under rsrc_limit_interpose.dylib, once (the marker
// says this process already is that re-execution).  Only the queue switch is
// used: METALJAX_TEST_RSRC_LIMIT stays unset, so Metal's cap is answered as
// it is (nothing here comes near it).  The library is
// METALJAX_TEST_INTERPOSER (bazel test: a runfiles path), else the one bazel
// built beside this binary or in its runfiles.  Returns only when it could
// not re-execute, which the switch's check reports as a failure.
void UnderTheInterposer(char** argv) {
  if (std::getenv("METALJAX_TEST_BIND_INTERPOSED") != nullptr) return;
  char exe[PATH_MAX];
  uint32_t size = sizeof(exe);
  if (_NSGetExecutablePath(exe, &size) != 0) return;
  std::vector<std::string> candidates;
  if (const char* lib = std::getenv("METALJAX_TEST_INTERPOSER"))
    candidates.push_back(lib);
  const std::string self(exe);
  const std::string dir = self.substr(0, self.rfind('/') + 1);
  candidates.push_back(dir + "rsrc_limit_interpose.dylib");
  candidates.push_back(self +
                       ".runfiles/metaljax_plugin_native/metal/"
                       "rsrc_limit_interpose.dylib");
  for (const std::string& c : candidates) {
    char real[PATH_MAX];
    if (realpath(c.c_str(), real) == nullptr || access(real, R_OK) != 0)
      continue;
    setenv("DYLD_INSERT_LIBRARIES", real, 1);
    setenv("METALJAX_TEST_BIND_INTERPOSED", "1", 1);
    std::fflush(stdout);
    std::fflush(stderr);
    execv(exe, argv);
    std::perror("bind_refused_test: re-executing under the interposer");
    return;
  }
  std::fprintf(stderr,
               "bind_refused_test: no rsrc_limit_interpose.dylib "
               "(METALJAX_TEST_INTERPOSER, or beside %s)\n",
               exe);
}

// What an entry point returned -- or the text of what escaped it as an
// exception, which through the C API is a bare RuntimeError or
// std::terminate, so here it is a failure, not an abort.
struct Outcome {
  absl::Status status;
  std::string escaped;
};

Outcome Guarded(const std::function<absl::Status()>& entry) {
  try {
    return {entry(), ""};
  } catch (const std::exception& e) {
    return {absl::UnknownError("an exception escaped"), e.what()};
  } catch (...) {
    return {absl::UnknownError("an exception escaped"), "(not std::exception)"};
  }
}

std::unique_ptr<xla::PjRtLoadedExecutable> CompileText(
    xla::PjRtClient* client, const std::string& text) {
  auto context = std::make_shared<mlir::MLIRContext>();
  auto module = xla::ParseMlirModuleString(text, *context);
  if (!module.ok()) {
    Check(false, absl::StrCat("parse: ", module.status().ToString()));
    return nullptr;
  }
  auto exe = client->CompileAndLoad(
      xla::MaybeOwningMlirModule(context, std::move(*module)),
      xla::CompileOptions());
  if (!exe.ok()) {
    Check(false, absl::StrCat("compile: ", exe.status().ToString()));
    return nullptr;
  }
  return std::move(*exe);
}

constexpr int64_t kN = 8;

// The buffer's 8 floats, read back through ToLiteral on the calling thread.
absl::StatusOr<std::vector<float>> Read(xla::PjRtBuffer* buf) {
  xla::Literal lit(xla::ShapeUtil::MakeShape(xla::F32, {kN}));
  absl::Status st = buf->ToLiteral(&lit).Await();
  if (!st.ok()) return st;
  const absl::Span<const float> v = lit.data<float>();
  return std::vector<float>(v.begin(), v.end());
}

absl::Status Expect(const std::vector<float>& got,
                    const std::vector<float>& want, const char* what) {
  if (got != want)
    return absl::DataLossError(absl::StrCat(what, ": wrong values"));
  return absl::OkStatus();
}

struct World {
  xla::PjRtClient* client;
  xla::PjRtDevice* device;
  xla::PjRtMemorySpace* memory;
  xla::PjRtLoadedExecutable* add_one;
  xla::PjRtBuffer* made_by_main;     // holds `host`
  std::vector<float> host;           // 0.5, 1.5, ...
  std::vector<float> plus_one;
};

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> Run(const World& w,
                                                     xla::PjRtBuffer* arg) {
  std::optional<xla::Future<>> done;
  std::vector<xla::PjRtBuffer*> args = {arg};
  auto outs = w.add_one->ExecuteSharded(args, w.device, xla::ExecuteOptions(),
                                        done, /*fill_future=*/false);
  if (!outs.ok()) return outs.status();
  if (outs->size() != 1) return absl::InternalError("not one result");
  return std::move((*outs)[0]);
}

// One class of entry point: its first MLX-touching call, values checked when
// it succeeds.  `callbacks` counts the transfer's host-buffer callback.
struct Entry {
  const char* name;
  std::function<absl::Status(const World&, int* callbacks)> call;
};

std::vector<Entry> Entries() {
  return {
      {"BufferFromHostBuffer",
       [](const World& w, int* callbacks) -> absl::Status {
         auto b = w.client->BufferFromHostBuffer(
             w.host.data(), xla::F32, std::vector<int64_t>{kN}, std::nullopt,
             xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
             [callbacks] { ++*callbacks; }, w.memory, nullptr);
         if (!b.ok()) return b.status();
         auto v = Read(b->get());
         if (!v.ok()) return v.status();
         return Expect(*v, w.host, "the transfer");
       }},
      {"execute",
       [](const World& w, int*) -> absl::Status {
         auto out = Run(w, w.made_by_main);
         if (!out.ok()) return out.status();
         auto v = Read(out->get());
         if (!v.ok()) return v.status();
         return Expect(*v, w.plus_one, "the execute");
       }},
      {"ToLiteral",
       [](const World& w, int*) -> absl::Status {
         auto v = Read(w.made_by_main);
         if (!v.ok()) return v.status();
         return Expect(*v, w.host, "ToLiteral");
       }},
      {"CopyRawToHost",
       [](const World& w, int*) -> absl::Status {
         std::vector<float> got(kN, -1.0f);
         absl::Status st = w.made_by_main
                               ->CopyRawToHost(got.data(), 0,
                                               kN * sizeof(float))
                               .Await();
         if (!st.ok()) return st;
         return Expect(got, w.host, "CopyRawToHost");
       }},
      {"AcquireExternalReference",
       [](const World& w, int*) -> absl::Status {
         auto ref = w.made_by_main->AcquireExternalReference();
         if (!ref.ok()) return ref.status();
         const auto* p = static_cast<const float*>(
             (*ref)->OpaqueDeviceMemoryDataPointer());
         return Expect(std::vector<float>(p, p + kN), w.host,
                       "the external reference");
       }},
      {"CopyToMemorySpace",
       [](const World& w, int*) -> absl::Status {
         auto c = w.made_by_main->CopyToMemorySpace(w.memory);
         if (!c.ok()) return c.status();
         auto v = Read(c->get());
         if (!v.ok()) return v.status();
         return Expect(*v, w.host, "the copy");
       }},
      // A compile as the thread's first entry (metal_client.cc
      // CompileAndLoad binds before it lowers): a program of its own, never
      // compiled anywhere before, whose lowering does MLX work (its
      // constants), then run on the main thread's buffer.
      {"CompileAndLoad",
       [](const World& w, int*) -> absl::Status {
         // Each call's program has a constant no earlier call's had (k), so
         // nothing a compile kept can answer it: it lowers.
         // k = 1, 1.25, 1.5, ...: exact in f32, printed with its decimal
         // point (MLIR reads "-1" as an integer, not an f32 element).
         static std::atomic<int> serial{0};
         const float k = 1.0f + 0.25f * static_cast<float>(serial++);
         char minus_k[32];
         std::snprintf(minus_k, sizeof(minus_k), "%.2f", -k);
         auto context = std::make_shared<mlir::MLIRContext>();
         auto module = xla::ParseMlirModuleString(
             absl::StrCat(
                 "func.func public @main(%a: tensor<8xf32>) -> "
                 "tensor<8xf32> {\n"
                 "  %c = stablehlo.constant dense<3.0> : tensor<8xf32>\n"
                 "  %d = stablehlo.constant dense<",
                 minus_k,
                 "> : tensor<8xf32>\n"
                 "  %0 = stablehlo.multiply %a, %c : tensor<8xf32>\n"
                 "  %1 = stablehlo.add %0, %d : tensor<8xf32>\n"
                 "  return %1 : tensor<8xf32>\n}\n"),
             *context);
         if (!module.ok()) return module.status();
         auto exe = w.client->CompileAndLoad(
             xla::MaybeOwningMlirModule(context, std::move(*module)),
             xla::CompileOptions());
         if (!exe.ok()) return exe.status();
         std::optional<xla::Future<>> done;
         std::vector<xla::PjRtBuffer*> args = {w.made_by_main};
         auto outs = (*exe)->ExecuteSharded(args, w.device,
                                            xla::ExecuteOptions(), done,
                                            /*fill_future=*/false);
         if (!outs.ok()) return outs.status();
         if (outs->size() != 1) return absl::InternalError("not one result");
         auto v = Read((*outs)[0].get());
         if (!v.ok()) return v.status();
         std::vector<float> want;
         for (float x : w.host) want.push_back(x * 3.0f - k);
         return Expect(*v, want, "the compiled program");
       }},
  };
}

bool IsQueueRefusal(const Outcome& o) {
  return o.escaped.empty() &&
         o.status.code() == absl::StatusCode::kResourceExhausted &&
         absl::StartsWith(o.status.message(), "metaljax: ") &&
         absl::StrContains(o.status.message(),
                           "[metal::CommandEncoder] Failed to make new "
                           "command queue.");
}

bool IsEventRefusal(const Outcome& o) {
  return o.escaped.empty() &&
         o.status.code() == absl::StatusCode::kResourceExhausted &&
         absl::StrContains(o.status.message(),
                           "[Event::Event] Failed to create Metal shared "
                           "event.");
}

std::string Show(const Outcome& o) {
  return o.escaped.empty() ? o.status.ToString()
                           : absl::StrCat("ESCAPED: ", o.escaped);
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  UnderTheInterposer(argv);
  std::unique_ptr<xla::PjRtClient> client = metaljax::CreateMetalClient();
  World w;
  w.client = client.get();
  w.device = client->addressable_devices().front();
  w.memory = *w.device->default_memory_space();
  for (int64_t i = 0; i < kN; i++) {
    w.host.push_back(0.5f + static_cast<float>(i));
    w.plus_one.push_back(1.5f + static_cast<float>(i));
  }
  std::unique_ptr<xla::PjRtLoadedExecutable> add_one = CompileText(
      client.get(),
      "func.func public @main(%a: tensor<8xf32>) -> tensor<8xf32> {\n"
      "  %c = stablehlo.constant dense<1.0> : tensor<8xf32>\n"
      "  %0 = stablehlo.add %a, %c : tensor<8xf32>\n"
      "  return %0 : tensor<8xf32>\n}\n");
  if (add_one == nullptr) return 1;
  w.add_one = add_one.get();
  // The main thread binds here, before any refusal.
  auto made = client->BufferFromHostBuffer(
      w.host.data(), xla::F32, std::vector<int64_t>{kN}, std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
      w.memory, nullptr);
  if (!made.ok()) {
    std::fprintf(stderr, "FAIL: the main thread's transfer: %s\n",
                 made.status().ToString().c_str());
    return 1;
  }
  std::unique_ptr<xla::PjRtBuffer> main_buf = std::move(*made);
  w.made_by_main = main_buf.get();
  int checked = 0;

  // The main thread, bound, through every entry class: what "keeps working"
  // below is compared with.
  auto main_works = [&](const char* when) {
    for (const Entry& e : Entries()) {
      int callbacks = 0;
      const Outcome o = Guarded([&] { return e.call(w, &callbacks); });
      Check(o.escaped.empty() && o.status.ok(),
            absl::StrCat("the main thread's ", e.name, " ", when, ": ",
                         Show(o)));
      ++checked;
    }
  };
  main_works("before any refusal");

  const int swapped = RefuseQueue(false);
  Check(swapped == 0, absl::StrCat("the interposer's queue switch: ", swapped,
                                   " (-2: not loaded, -1: not swapped)"));
  if (swapped != 0) {
    std::fprintf(stderr, "bind_refused_test: %d failures\n", failures);
    return 1;
  }

  // Each entry class, on a fresh thread: refused, then -- the switch off --
  // the same thread's next entry binds and works.
  for (const Entry& e : Entries()) {
    RefuseQueue(true);
    const int refused0 = QueuesRefused();
    std::atomic<int> phase{0};
    Outcome first, second;
    int first_callbacks = 0, second_callbacks = 0;
    int bound_after_refusal = -2, bound_after_retry = -2;
    std::thread t([&] {
      first = Guarded([&] { return e.call(w, &first_callbacks); });
      bound_after_refusal = metaljax::BoundStreamIndex();
      phase.store(1);
      while (phase.load() != 2)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      second = Guarded([&] { return e.call(w, &second_callbacks); });
      bound_after_retry = metaljax::BoundStreamIndex();
    });
    while (phase.load() != 1)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const int refused = QueuesRefused() - refused0;
    // A bound thread does not need a queue: it keeps working while Metal
    // refuses them.
    main_works(absl::StrCat("while queues are refused (", e.name, ")").c_str());
    RefuseQueue(false);
    phase.store(2);
    t.join();

    std::printf("%-26s refused: %s\n", e.name, Show(first).c_str());
    std::printf("%-26s retried: %s (stream %d)\n", e.name,
                Show(second).c_str(), bound_after_retry);
    // ONE queue asked per refused first entry: the bind's, and nothing
    // after it (a compile that lowered on MLX's lazily made default stream
    // asked for two -- that stream's, then a retire's synchronize making
    // another).
    Check(refused == 1,
          absl::StrCat(e.name, ": Metal was asked for ", refused,
                       " queues by one refused first entry, not 1"));
    Check(IsQueueRefusal(first),
          absl::StrCat(e.name, ": a refused first entry is not "
                       "RESOURCE_EXHAUSTED naming the queue: ",
                       Show(first)));
    Check(bound_after_refusal == -1,
          absl::StrCat(e.name, ": BoundStreamIndex after a refused bind is ",
                       bound_after_refusal, ", not -1"));
    Check(second.escaped.empty() && second.status.ok(),
          absl::StrCat(e.name, ": the same thread's next entry, queues "
                       "allowed again: ", Show(second)));
    Check(bound_after_retry >= 0,
          absl::StrCat(e.name, ": not bound after the retry (",
                       bound_after_retry, ")"));
    if (std::string(e.name) == "BufferFromHostBuffer") {
      Check(first_callbacks == 1,
            absl::StrCat("the refused transfer ran its host-buffer "
                         "callback ", first_callbacks, " times, not once"));
      Check(second_callbacks == 1,
            absl::StrCat("the retried transfer ran its host-buffer "
                         "callback ", second_callbacks, " times, not once"));
    }
    checked += 5;
  }

  // 200 refused first entries, one fresh thread each: what is left in MLX.
  {
    const int kThreads = 200;
    RefuseQueue(true);
    const size_t streams0 = mx::get_streams().size();
    const int refused0 = QueuesRefused();
    int refused_ok = 0;
    std::string odd;
    for (int i = 0; i < kThreads; i++) {
      Outcome o;
      int callbacks = 0;
      std::thread t([&] {
        o = Guarded([&] { return Entries()[0].call(w, &callbacks); });
      });
      t.join();
      if (IsQueueRefusal(o) && callbacks == 1)
        ++refused_ok;
      else if (odd.empty())
        odd = Show(o);
    }
    const size_t streams1 = mx::get_streams().size();
    const int refused = QueuesRefused() - refused0;
    main_works("after 200 refused threads, queues still refused");
    RefuseQueue(false);
    std::printf(
        "%d refused first entries: %d RESOURCE_EXHAUSTED with one callback; "
        "Metal refused %d queues; MLX's stream list %zu -> %zu (+%zu)\n",
        kThreads, refused_ok, refused, streams0, streams1,
        streams1 - streams0);
    Check(refused_ok == kThreads,
          absl::StrCat(kThreads - refused_ok, " of ", kThreads,
                       " refused first entries were not RESOURCE_EXHAUSTED "
                       "with one callback; the first: ", odd));
    // One dead entry per queue Metal refused, and nothing more: a failed
    // bind does not go on to make a stream of another kind.
    Check(streams1 - streams0 == static_cast<size_t>(refused),
          absl::StrCat("MLX's stream list grew by ", streams1 - streams0,
                       " for ", refused, " refused queues"));
    checked += 2;

    // A fresh thread after all that binds and computes right (its stream's
    // index is past every dead entry's).
    Outcome o;
    int bound = -2;
    std::thread t([&] {
      o = Guarded([&] { return Entries()[1].call(w, nullptr); });
      bound = metaljax::BoundStreamIndex();
    });
    t.join();
    std::printf("a fresh thread after the refusals: %s (stream %d)\n",
                Show(o).c_str(), bound);
    Check(o.escaped.empty() && o.status.ok(),
          absl::StrCat("a fresh thread after the refusals: ", Show(o)));
    Check(bound >= static_cast<int>(streams1),
          absl::StrCat("its stream index ", bound, " is not past the ",
                       streams1, " listed before it"));
    checked += 2;
  }

  // Shared events refused: the event every MLX eval makes before its tape
  // (mlx/transforms.cpp eval_impl; "[Event::Event] Failed to create Metal
  // shared event." from backend/metal/event.cpp) -- a kernel object the
  // machine refuses, like a queue, but met by a BOUND thread's evaluation
  // too.  Each entry class, on the main (bound) thread and then on a fresh
  // thread (whose bind needs a queue, allowed here, and no event): the ones
  // that evaluate -- an execute, a device copy, a compile (its lowering
  // evaluates constants) -- must return RESOURCE_EXHAUSTED naming the event,
  // Metal asked for at least one; the rest (a transfer that wraps the host
  // block, reads of a settled buffer) evaluate nothing and must either work
  // or be that same refusal.  Nothing escapes, the transfer's callback runs
  // once, and with events allowed again the same thread's next call works.
  {
    const int ev_swapped = RefuseEvent(false);
    Check(ev_swapped == 0,
          absl::StrCat("the interposer's event switch: ", ev_swapped,
                       " (-2: not loaded, -1: not swapped)"));
    auto evaluates = [](const std::string& n) {
      return n == "execute" || n == "CopyToMemorySpace" ||
             n == "CompileAndLoad";
    };
    for (int fresh = 0; ev_swapped == 0 && fresh < 2; fresh++) {
      for (const Entry& e : Entries()) {
        Outcome first, second;
        int first_callbacks = 0, second_callbacks = 0;
        int events = 0;
        if (!fresh) {
          RefuseEvent(true);
          const int ev0 = EventsRefused();
          first = Guarded([&] { return e.call(w, &first_callbacks); });
          events = EventsRefused() - ev0;
          RefuseEvent(false);
          second = Guarded([&] { return e.call(w, &second_callbacks); });
        } else {
          std::atomic<int> phase{0};
          RefuseEvent(true);
          const int ev0 = EventsRefused();
          std::thread t([&] {
            first = Guarded([&] { return e.call(w, &first_callbacks); });
            phase.store(1);
            while (phase.load() != 2)
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
            second = Guarded([&] { return e.call(w, &second_callbacks); });
          });
          while (phase.load() != 1)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          events = EventsRefused() - ev0;
          RefuseEvent(false);
          phase.store(2);
          t.join();
        }
        const std::string where =
            absl::StrCat(e.name, fresh ? " (fresh thread)" : " (bound main)");
        std::printf("events refused %-40s %s [%d events]\n", where.c_str(),
                    Show(first).c_str(), events);
        Check(first.escaped.empty(),
              absl::StrCat(where, ": escaped with events refused: ",
                           Show(first)));
        Check(first.status.ok() || IsEventRefusal(first),
              absl::StrCat(where, ": with events refused, neither right nor "
                           "RESOURCE_EXHAUSTED naming the event: ",
                           Show(first)));
        if (evaluates(e.name)) {
          Check(IsEventRefusal(first) && events >= 1,
                absl::StrCat(where, ": an evaluating entry with events "
                             "refused is not RESOURCE_EXHAUSTED naming the "
                             "event (", events, " events asked): ",
                             Show(first)));
        }
        Check(second.escaped.empty() && second.status.ok(),
              absl::StrCat(where, ": the same thread's next call, events "
                           "allowed again: ", Show(second)));
        if (std::string(e.name) == "BufferFromHostBuffer") {
          Check(first_callbacks == 1 && second_callbacks == 1,
                absl::StrCat(where, ": the transfer's host-buffer callback "
                             "ran ", first_callbacks, " and ",
                             second_callbacks, " times, not once each"));
        }
        checked += 4;
      }
    }
  }
  main_works("at the end");

  std::printf("bind_refused_test: %d checks, %d failures\n", checked,
              failures);
  return failures == 0 ? 0 : 1;
}
