// Non-default buffer LAYOUTS at the PJRT C++ boundary, where jax never goes.
//
// jax relays a layout through programs (`mhlo.layout_mode`, an identity
// device_put) and reads bytes back through ToLiteral in the buffer's own
// layout -- tests/test_layouts.py covers all of that against the CPU
// backend.  What it cannot reach is the rest of the buffer surface a PJRT
// caller has: BufferFromHostBuffer's `device_layout`, a literal in a layout
// that is NOT the buffer's, CopyRawToHost (raw bytes, offsets), the external
// reference's pointer, and a copy keeping its source's layout.  Each is
// checked here against the layout's definition -- element (i0,...,in) sits
// at sum(i_d * stride_d) with strides built minor-first along
// minor_to_major -- which is what XLA:CPU's bytes are (test_layouts.py
// compares Metal's raw bytes with CPU's through unsafe_buffer_pointer).
//
// Every permutation of a rank-3 shape, five dtypes covering the three host
// paths of ToLiteral: a plain copy (f32, s8, pred), the widened f64 (stored
// f32) and the emulated f8e4m3fn (stored as values, re-encoded per element).

#include <dlfcn.h>         // the interposer's no-copy switch
#include <limits.h>
#include <mach-o/dyld.h>   // _NSGetExecutablePath
#include <malloc/malloc.h> // malloc_zone_statistics: the staging-block leak
#include <stdlib.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "metal/metal_attempt.h"
#include "metal/metal_buffer.h"
#include "metal/metal_client.h"
#include "metal/metal_stream.h"
#include "mlir/IR/MLIRContext.h"
#include "mlx/memory.h"
#include "mlx/mlx.h"
#include "program.h"   // the memory governor's knobs (runtime/memory.cc)
#include "stage_pool.h"  // the staging pool's count of blocks handed out
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape_util.h"

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

// `logical` (row-major, `item` bytes per element) laid out in the physical
// order `m2m` names.
std::vector<uint8_t> Physical(const std::vector<uint8_t>& logical,
                              const std::vector<int64_t>& dims,
                              const std::vector<int64_t>& m2m, size_t item) {
  const size_t rank = dims.size();
  std::vector<int64_t> stride(rank);
  int64_t s = 1;
  for (int64_t d : m2m) {
    stride[d] = s;
    s *= dims[d];
  }
  std::vector<uint8_t> out(logical.size());
  std::vector<int64_t> idx(rank, 0);
  for (int64_t n = 0; n < s; n++) {
    int64_t off = 0;
    for (size_t d = 0; d < rank; d++) off += idx[d] * stride[d];
    std::memcpy(out.data() + off * item, logical.data() + n * item, item);
    for (size_t d = rank; d-- > 0;) {
      if (++idx[d] < dims[d]) break;
      idx[d] = 0;
    }
  }
  return out;
}

struct Case {
  xla::PrimitiveType type;
  size_t item;
  bool raw;  // device storage is the wire's bits (CopyRawToHost/pointer)
};

std::vector<uint8_t> HostValues(xla::PrimitiveType type, size_t item,
                                int64_t n) {
  std::vector<uint8_t> bytes(n * item);
  for (int64_t i = 0; i < n; i++) {
    switch (type) {
      case xla::F32: {
        const float v = 1.5f * static_cast<float>(i) - 7.0f;
        std::memcpy(&bytes[i * item], &v, item);
        break;
      }
      case xla::F64: {
        const double v = 0.25 * static_cast<double>(i) - 3.0;  // f32-exact
        std::memcpy(&bytes[i * item], &v, item);
        break;
      }
      case xla::S8:
        bytes[i] = static_cast<uint8_t>(static_cast<int8_t>(i * 5 - 60));
        break;
      case xla::PRED:
        bytes[i] = static_cast<uint8_t>((i * 7) % 3 == 0);
        break;
      case xla::F8E4M3FN:
        bytes[i] = static_cast<uint8_t>(0x20 + 3 * i);  // finite codes
        break;
      default:
        break;
    }
  }
  return bytes;
}

std::string Name(const Case& c, const std::vector<int64_t>& m2m) {
  return absl::StrCat(xla::PrimitiveType_Name(c.type), "{",
                      absl::StrJoin(m2m, ","), "}");
}

absl::Status Await(xla::Future<> f) { return f.Await(); }

// One host transfer, as the C API's wrapper makes it, with what the plugin
// owes the caller counted: how many times it ran `on_done_with_host_buffer`
// (exactly once, on every way out), and the text of anything that escaped as
// an EXCEPTION -- which through the C API is a bare RuntimeError in jax and
// std::terminate elsewhere, so here it is a failure, not an abort.
absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> Put(
    xla::PjRtClient* client, const void* data, xla::PrimitiveType type,
    const std::vector<int64_t>& dims, xla::PjRtMemorySpace* memory,
    int* callbacks, std::string* escaped) {
  *callbacks = 0;
  escaped->clear();
  try {
    return client->BufferFromHostBuffer(
        data, type, dims, std::nullopt,
        xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
        [callbacks] { ++*callbacks; }, memory, nullptr);
  } catch (const std::exception& e) {
    *escaped = e.what();
    return absl::UnknownError(absl::StrCat("an exception escaped: ", e.what()));
  }
}

// Bytes the C allocator holds for this process, every zone: what a leaked
// staging block (metal_client.cc BufferFromHostBuffer) shows up in.
int64_t MallocInUse() {
  malloc_statistics_t st{};
  malloc_zone_statistics(nullptr, &st);
  return static_cast<int64_t>(st.size_in_use);
}

// The interposer's switch that refuses Metal's no-copy wraps
// (rsrc_limit_interpose.c `metaljax_test_refuse_nocopy`): 0 when it took,
// -1 when the method could not be swapped, -2 when the interposer is not in
// this process (it is whenever the cap was lowered).
int RefuseNoCopy(bool on) {
  using Fn = int (*)(int);
  auto fn = reinterpret_cast<Fn>(
      dlsym(RTLD_DEFAULT, "metaljax_test_refuse_nocopy"));
  return fn == nullptr ? -2 : fn(on ? 1 : 0);
}

// ...and how many wraps it has refused so far (-1 without the interposer).
int NoCopyRefused() {
  const int* n = static_cast<const int*>(
      dlsym(RTLD_DEFAULT, "metaljax_test_nocopy_refused"));
  return n == nullptr ? -1 : __atomic_load_n(n, __ATOMIC_RELAXED);
}

// Whether rsrc_limit_interpose.dylib is in this process (a symbol lookup
// only: nothing of it runs).
bool InterposerLoaded() {
  return dlsym(RTLD_DEFAULT, "metaljax_test_refuse_nocopy") != nullptr;
}

// How many lookups of Metal's cap the interposer answered (-1 without it):
// 0 when METALJAX_TEST_RSRC_LIMIT was not set, i.e. the cap is Metal's own.
int RsrcLimitAnswers() {
  const int* n = static_cast<const int*>(
      dlsym(RTLD_DEFAULT, "metaljax_test_rsrc_limit_answers"));
  return n == nullptr ? -1 : __atomic_load_n(n, __ATOMIC_RELAXED);
}

// A one-argument StableHLO program, compiled by the client the way the C
// API's wrapper hands it one (a parsed module).  Null on failure, reported.
std::unique_ptr<xla::PjRtLoadedExecutable> CompileText(
    xla::PjRtClient* client, const char* what, const std::string& text) {
  auto context = std::make_shared<mlir::MLIRContext>();
  auto module = xla::ParseMlirModuleString(text, *context);
  if (!module.ok()) {
    Check(false, absl::StrCat(what, ": parse: ", module.status().ToString()));
    return nullptr;
  }
  auto exe = client->CompileAndLoad(
      xla::MaybeOwningMlirModule(context, std::move(*module)),
      xla::CompileOptions());
  if (!exe.ok()) {
    Check(false, absl::StrCat(what, ": compile: ", exe.status().ToString()));
    return nullptr;
  }
  return std::move(*exe);
}

// One execute of `exe` on `arg`: its single result, or the status.
absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> RunOne(
    xla::PjRtLoadedExecutable* exe, xla::PjRtBuffer* arg,
    xla::PjRtDevice* device) {
  std::optional<xla::Future<>> done;
  std::vector<xla::PjRtBuffer*> args = {arg};
  absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>> outs =
      exe->ExecuteSharded(args, device, xla::ExecuteOptions(), done,
                          /*fill_future=*/false);
  if (!outs.ok()) return outs.status();
  if (outs->size() != 1) return absl::InternalError("not one result");
  return std::move((*outs)[0]);
}

// MLX's live (non-cached) device bytes once `ok` holds or ~3 s have passed:
// a buffer goes back to MLX's cache when its last reference dies, and the
// last reference of an array an eval touched can be the command buffer's
// completion handler, which runs on Metal's thread a moment after the eval
// returns.
int64_t ActiveWhen(const std::function<bool(int64_t)>& ok) {
  mlx::core::synchronize();
  int64_t a = static_cast<int64_t>(mlx::core::get_active_memory());
  for (int i = 0; i < 3000 && !ok(a); i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    a = static_cast<int64_t>(mlx::core::get_active_memory());
  }
  return a;
}

// The cap the fill below meets: a lowered one, unless
// METALJAX_TEST_BUFFER_CAP=real asks for Metal's own.
constexpr size_t kLoweredCap = 49900;

// METALJAX_TEST_BUFFER_CAP: unset (or anything else) = the lowered cap;
// `real` = Metal's own cap, filled (~92 MB of kernel memory until a reboot:
// RELEASING.md step 1, with Oleg at the machine); `real-dry` = real mode's
// SETUP only -- the re-execution under the interposer with Metal's cap left
// alone, the interposer's no-copy switch, one transfer through it off the
// cap -- and NO fill, so that setup can be checked at no cost to the machine.
// A real-dry run says so in its last line; it is not the real-cap run.
enum class CapMode { kLowered, kReal, kRealDry };

CapMode CapModeAsked() {
  const char* mode = std::getenv("METALJAX_TEST_BUFFER_CAP");
  if (mode == nullptr) return CapMode::kLowered;
  if (std::string(mode) == "real") return CapMode::kReal;
  if (std::string(mode) == "real-dry") return CapMode::kRealDry;
  return CapMode::kLowered;
}

// Re-execute this binary under rsrc_limit_interpose.dylib, once, before MLX
// has read its resource limit -- in EVERY mode.  At the lowered cap (the
// default) with METALJAX_TEST_RSRC_LIMIT set, which the interposer answers
// MLX's lookup of the cap with (the file's header says why a test must not
// fill Metal's real cap).  At the real cap without it: the interposer then
// leaves the lookup to the system (Metal's own cap) and changes nothing until
// the test turns its no-copy switch on, which the host-transfer checks at the
// cap need (a transfer's no-copy wrap is not counted against the cap, so
// without the switch those transfers succeed at any cap).  No re-execution
// when the process already is one (METALJAX_TEST_REEXECUTED; also when it
// lost the library on the way, which the checks then report), when
// METALJAX_TEST_RSRC_LIMIT is set (the lowered re-execution, or a run by hand
// that named its own cap), or at the real cap when the interposer is already
// in (a run by hand under it).  The library is METALJAX_TEST_INTERPOSER
// (bazel test: a runfiles path, relative to the test's working directory),
// else the one bazel built beside this binary or in its runfiles.  Returns
// only when it could not re-execute, which the checks before the fill report
// as a failure.
void UnderTheInterposer(char** argv) {
  const bool lower = CapModeAsked() == CapMode::kLowered;
  if (std::getenv("METALJAX_TEST_REEXECUTED") != nullptr ||
      std::getenv("METALJAX_TEST_RSRC_LIMIT") != nullptr ||
      (!lower && InterposerLoaded()))
    return;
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
    setenv("METALJAX_TEST_REEXECUTED", "1", 1);
    if (lower)
      setenv("METALJAX_TEST_RSRC_LIMIT", std::to_string(kLoweredCap).c_str(),
             1);
    std::fflush(stdout);
    std::fflush(stderr);
    execv(exe, argv);
    std::perror("buffer_layout_test: re-executing under the interposer");
    return;
  }
  std::fprintf(stderr,
               "buffer_layout_test: no rsrc_limit_interpose.dylib to %s "
               "(METALJAX_TEST_INTERPOSER, or beside %s)\n",
               lower ? "lower Metal's cap with"
                     : "refuse no-copy wraps with at the real cap",
               exe);
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  UnderTheInterposer(argv);
  std::unique_ptr<xla::PjRtClient> client = metaljax::CreateMetalClient();
  xla::PjRtDevice* device = client->addressable_devices().front();
  xla::PjRtMemorySpace* memory = *device->default_memory_space();
  const std::vector<int64_t> dims = {2, 3, 4};
  const int64_t n = 24;
  const std::vector<std::vector<int64_t>> orders = {
      {2, 1, 0}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {1, 0, 2}, {0, 1, 2}};
  const std::vector<Case> cases = {{xla::F32, 4, true},
                                   {xla::S8, 1, true},
                                   {xla::PRED, 1, true},
                                   {xla::F64, 8, false},
                                   {xla::F8E4M3FN, 1, false}};
  int checked = 0;
  for (const Case& c : cases) {
    const std::vector<uint8_t> host = HostValues(c.type, c.item, n);
    for (const std::vector<int64_t>& m2m : orders) {
      const std::string name = Name(c, m2m);
      const xla::Layout layout = xla::LayoutUtil::MakeLayout(m2m);
      auto made = client->BufferFromHostBuffer(
          host.data(), c.type, dims, std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          nullptr, memory, &layout);
      if (!made.ok()) {
        Check(false, absl::StrCat(name, ": BufferFromHostBuffer: ",
                                  made.status().ToString()));
        continue;
      }
      std::unique_ptr<xla::PjRtBuffer> buf = std::move(*made);
      Check(buf->layout()->xla_layout().minor_to_major() ==
                absl::MakeConstSpan(m2m),
            absl::StrCat(name, ": layout() reports ",
                         buf->layout()->ToString()));
      const std::vector<uint8_t> phys = Physical(host, dims, m2m, c.item);

      // A literal in the buffer's own layout, in row-major, and in a third
      // order: each must hold the value laid out its own way.
      for (const std::vector<int64_t>& want :
           {m2m, std::vector<int64_t>{2, 1, 0}, std::vector<int64_t>{0, 1, 2}}) {
        xla::Literal lit(
            xla::ShapeUtil::MakeShapeWithDenseLayout(c.type, dims, want));
        absl::Status st = Await(buf->ToLiteral(&lit));
        const std::vector<uint8_t> expect = Physical(host, dims, want, c.item);
        Check(st.ok() && std::memcmp(lit.untyped_data(), expect.data(),
                                     expect.size()) == 0,
              absl::StrCat(name, ": ToLiteral into {", absl::StrJoin(want, ","),
                           "}: ", st.ToString()));
        ++checked;
      }

      if (c.raw) {
        // Raw bytes are the PHYSICAL order, whole and from an offset.
        std::vector<uint8_t> raw(phys.size(), 0xAB);
        absl::Status st =
            Await(buf->CopyRawToHost(raw.data(), 0, raw.size()));
        Check(st.ok() && raw == phys,
              absl::StrCat(name, ": CopyRawToHost: ", st.ToString()));
        const int64_t off = 3 * c.item, len = 7 * c.item;
        std::vector<uint8_t> part(len, 0xAB);
        st = Await(buf->CopyRawToHost(part.data(), off, len));
        Check(st.ok() && std::memcmp(part.data(), phys.data() + off, len) == 0,
              absl::StrCat(name, ": CopyRawToHost at an offset: ",
                           st.ToString()));
        // The external reference points at those same bytes, and at the same
        // address every time (it is the buffer's identity to jax).
        auto ref1 = buf->AcquireExternalReference();
        auto ref2 = buf->AcquireExternalReference();
        Check(ref1.ok() && ref2.ok(),
              absl::StrCat(name, ": AcquireExternalReference"));
        if (ref1.ok() && ref2.ok()) {
          const void* p = (*ref1)->OpaqueDeviceMemoryDataPointer();
          Check(p == (*ref2)->OpaqueDeviceMemoryDataPointer(),
                absl::StrCat(name, ": external pointer is not stable"));
          Check(p != nullptr &&
                    std::memcmp(p, phys.data(), phys.size()) == 0,
                absl::StrCat(name, ": external reference bytes"));
        }
        // ...and a host read in the buffer's own layout now reads the KEPT
        // physical copy (a different path from the transient one above).
        xla::Literal lit(
            xla::ShapeUtil::MakeShapeWithDenseLayout(c.type, dims, m2m));
        st = Await(buf->ToLiteral(&lit));
        Check(st.ok() &&
                  std::memcmp(lit.untyped_data(), phys.data(), phys.size()) ==
                      0,
              absl::StrCat(name, ": ToLiteral after a raw read: ",
                           st.ToString()));
        checked += 4;
      }

      // A device copy keeps the layout and the value -- in storage of its
      // OWN (jax's device_put(may_alias=False)): its external reference is
      // another address than the source's, over the same physical bytes.
      // MLX's `copy` handed back the source's storage, which this sees for
      // the row-major orders (there the pointer IS the logical storage; any
      // other order points at a relayout each buffer makes for itself).
      auto copied = buf->CopyToMemorySpace(memory);
      Check(copied.ok(), absl::StrCat(name, ": CopyToMemorySpace"));
      if (copied.ok()) {
        Check((*copied)->layout()->xla_layout() == buf->layout()->xla_layout(),
              absl::StrCat(name, ": the copy's layout is ",
                           (*copied)->layout()->ToString()));
        xla::Literal lit(
            xla::ShapeUtil::MakeShapeWithDenseLayout(c.type, dims, m2m));
        absl::Status st = Await((*copied)->ToLiteral(&lit));
        Check(st.ok() &&
                  std::memcmp(lit.untyped_data(), phys.data(), phys.size()) ==
                      0,
              absl::StrCat(name, ": the copy's bytes: ", st.ToString()));
        auto src_ref = buf->AcquireExternalReference();
        auto copy_ref = (*copied)->AcquireExternalReference();
        Check(src_ref.ok() && copy_ref.ok(),
              absl::StrCat(name, ": the copy's external reference"));
        if (src_ref.ok() && copy_ref.ok()) {
          const void* p = (*copy_ref)->OpaqueDeviceMemoryDataPointer();
          Check(p != (*src_ref)->OpaqueDeviceMemoryDataPointer(),
                absl::StrCat(name, ": the copy shares the source's storage"));
          // (the bytes are the wire's only where the storage is: c.raw)
          Check(p != nullptr &&
                    (!c.raw || std::memcmp(p, phys.data(), phys.size()) == 0),
                absl::StrCat(name, ": the copy's external reference bytes"));
        }
        checked += 3;
      }
    }
  }

  // Host bytes with strides AND a device layout: the strides say where the
  // host's elements are, the layout only how the device reports them.
  {
    const std::vector<uint8_t> host = HostValues(xla::F32, 4, n);
    const std::vector<int64_t> col = {0, 1, 2};
    const std::vector<uint8_t> host_col = Physical(host, dims, col, 4);
    const std::vector<int64_t> strides = {4, 8, 24};  // dim 0 fastest
    const xla::Layout layout = xla::LayoutUtil::MakeLayout({1, 2, 0});
    auto made = client->BufferFromHostBuffer(
        host_col.data(), xla::F32, dims, absl::MakeConstSpan(strides),
        xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
        nullptr, memory, &layout);
    Check(made.ok(), "strided host + device layout: BufferFromHostBuffer");
    if (made.ok()) {
      xla::Literal lit(xla::ShapeUtil::MakeShapeWithDenseLayout(
          xla::F32, dims, {2, 1, 0}));
      absl::Status st = Await((*made)->ToLiteral(&lit));
      Check(st.ok() &&
                std::memcmp(lit.untyped_data(), host.data(), host.size()) == 0,
            "strided host + device layout: the logical value");
      std::vector<uint8_t> raw(host.size());
      st = Await((*made)->CopyRawToHost(raw.data(), 0, raw.size()));
      Check(st.ok() && raw == Physical(host, dims, {1, 2, 0}, 4),
            "strided host + device layout: raw bytes in the device layout");
      checked += 2;
    }
  }

  // MEMORY: what a laid-out buffer keeps resident.  A host read (ToLiteral)
  // and a raw copy (CopyRawToHost) relay the value TRANSIENTLY -- nothing
  // outlives the call -- and only the external reference keeps one physical
  // copy, for the buffer's life (its pointer must stay valid and stable).
  {
    const std::vector<int64_t> bdims = {2048, 4096};   // 32 MB of f32
    const int64_t bn = bdims[0] * bdims[1];
    const int64_t nbytes = bn * 4;
    const int64_t slack = nbytes / 8;
    std::vector<uint8_t> host(nbytes);
    for (int64_t i = 0; i < bn; i++) {
      const float v = static_cast<float>(i % 1000) - 500.0f;
      std::memcpy(&host[i * 4], &v, 4);
    }
    const std::vector<int64_t> col = {0, 1};
    const xla::Layout layout = xla::LayoutUtil::MakeLayout(col);
    mlx::core::clear_cache();
    const int64_t before = ActiveWhen([](int64_t) { return true; });
    auto made = client->BufferFromHostBuffer(
        host.data(), xla::F32, bdims, std::nullopt,
        xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
        nullptr, memory, &layout);
    Check(made.ok(), "memory: BufferFromHostBuffer");
    if (made.ok()) {
      std::unique_ptr<xla::PjRtBuffer> buf = std::move(*made);
      const int64_t base = ActiveWhen(
          [&](int64_t a) { return a <= before + nbytes + slack; });
      Check(base - before >= nbytes - slack && base - before <= nbytes + slack,
            absl::StrCat("memory: the buffer holds one copy (",
                         base - before, " bytes for ", nbytes, ")"));
      const std::vector<uint8_t> phys = Physical(host, bdims, col, 4);
      xla::Literal own(
          xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, bdims, col));
      absl::Status st = Await(buf->ToLiteral(&own));
      Check(st.ok() && std::memcmp(own.untyped_data(), phys.data(),
                                   phys.size()) == 0,
            "memory: ToLiteral in the buffer's layout: " + st.ToString());
      int64_t a = ActiveWhen([&](int64_t x) { return x <= base + slack; });
      Check(a <= base + slack,
            absl::StrCat("memory: ToLiteral's relayout outlived the call (",
                         a - base, " bytes still live)"));
      std::vector<uint8_t> raw(nbytes);
      st = Await(buf->CopyRawToHost(raw.data(), 0, nbytes));
      Check(st.ok() && raw == phys,
            "memory: CopyRawToHost bytes: " + st.ToString());
      a = ActiveWhen([&](int64_t x) { return x <= base + slack; });
      Check(a <= base + slack,
            absl::StrCat("memory: CopyRawToHost's relayout outlived the call (",
                         a - base, " bytes still live)"));
      auto ref = buf->AcquireExternalReference();
      Check(ref.ok(), "memory: AcquireExternalReference");
      a = ActiveWhen([&](int64_t x) { return x >= base + nbytes - slack; });
      Check(a - base >= nbytes - slack && a - base <= nbytes + slack,
            absl::StrCat("memory: the external reference keeps ONE copy (",
                         a - base, " bytes for ", nbytes, ")"));
      // ...and a second reference, a host read and a raw copy reuse it.
      auto ref2 = buf->AcquireExternalReference();
      st = Await(buf->ToLiteral(&own));
      Check(st.ok(), "memory: ToLiteral after the reference");
      st = Await(buf->CopyRawToHost(raw.data(), 0, nbytes));
      Check(st.ok() && raw == phys, "memory: CopyRawToHost after the reference");
      const int64_t kept = ActiveWhen(
          [&](int64_t x) { return x <= base + nbytes + slack; });
      Check(kept - base <= nbytes + slack,
            absl::StrCat("memory: reads after the reference made more copies (",
                         kept - base, " bytes for ", nbytes, ")"));
      checked += 6;

      // A COPY is a second resident copy of the value, in either memory
      // space ("device" and "pinned_host" name one unified pool): MLX's
      // live bytes grow by the buffer's size, and the copy reads back.  (A
      // `copy_shared_buffer` "copy" grew them by nothing.)
      ref.value().reset();
      ref2.value().reset();
      for (xla::PjRtMemorySpace* space : device->memory_spaces()) {
        const int64_t a0 =
            ActiveWhen([&](int64_t x) { return x <= base + slack; });
        auto copy = buf->CopyToMemorySpace(space);
        Check(copy.ok(), absl::StrCat("memory: CopyToMemorySpace(",
                                      space->kind(), ")"));
        if (!copy.ok()) continue;
        const int64_t a1 = ActiveWhen(
            [&](int64_t x) { return x >= a0 + nbytes - slack; });
        Check(a1 - a0 >= nbytes - slack && a1 - a0 <= nbytes + slack,
              absl::StrCat("memory: a copy to ", space->kind(), " holds ",
                           a1 - a0, " new bytes for ", nbytes));
        Check((*copy)->memory_space() == space,
              absl::StrCat("memory: the copy is on ",
                           (*copy)->memory_space()->kind()));
        xla::Literal back(
            xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, bdims, col));
        st = Await((*copy)->ToLiteral(&back));
        Check(st.ok() && std::memcmp(back.untyped_data(), phys.data(),
                                     phys.size()) == 0,
              absl::StrCat("memory: the copy to ", space->kind(),
                           " reads back: ", st.ToString()));
        checked += 3;
      }

      // The GOVERNOR (the no-panic contract): a relayout is a second copy of
      // the value, admitted before it is made.  Under a budget the process
      // is already over, it is refused as RESOURCE_EXHAUSTED -- a status,
      // not an abort -- and the buffer stays usable once the budget is back.
      // So is a copy (CopyToMemorySpace).
      auto fresh = client->BufferFromHostBuffer(
          host.data(), xla::F32, bdims, std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          nullptr, memory, &layout);
      Check(fresh.ok(), "governor: BufferFromHostBuffer");
      if (fresh.ok()) {
        const metaljax::MemGovernor saved = metaljax::g_gov;
        metaljax::configure_governor(
            /*on=*/true, /*budget_bytes=*/1 << 20, /*sys_bytes=*/0,
            /*free_floor_bytes=*/0, /*stall_ms=*/0, /*sample_us=*/0,
            saved.advise_min, saved.sweep_min, saved.throttle_bps / 1024);
        xla::Literal lit(
            xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, bdims, col));
        absl::Status refused = Await((*fresh)->ToLiteral(&lit));
        auto pointer = (*fresh)->AcquireExternalReference();
        std::vector<uint8_t> part(64);
        absl::Status raw_refused =
            Await((*fresh)->CopyRawToHost(part.data(), 0, 64));
        auto copy_refused = (*fresh)->CopyToMemorySpace(memory);
        metaljax::g_gov = saved;
        Check(absl::IsResourceExhausted(refused) &&
                  refused.message().find("METALJAX_MEM_BUDGET_MB") !=
                      std::string::npos,
              "governor: ToLiteral's relayout under a 1 MB budget: " +
                  refused.ToString());
        Check(!pointer.ok() && absl::IsResourceExhausted(pointer.status()),
              "governor: the external reference's copy under a 1 MB budget: " +
                  pointer.status().ToString());
        Check(absl::IsResourceExhausted(raw_refused),
              "governor: CopyRawToHost's relayout under a 1 MB budget: " +
                  raw_refused.ToString());
        Check(!copy_refused.ok() &&
                  absl::IsResourceExhausted(copy_refused.status()) &&
                  copy_refused.status().message().find(
                      "METALJAX_MEM_BUDGET_MB") != std::string::npos,
              "governor: CopyToMemorySpace under a 1 MB budget: " +
                  copy_refused.status().ToString());
        // ...and names what it refused: a COPY of a buffer (device_put
        // may_alias=False, a memory-kind move), not a transfer from the host.
        Check(!copy_refused.ok() &&
                  copy_refused.status().message().find(
                      "out of memory at buffer copy") != std::string::npos,
              "governor: CopyToMemorySpace's refusal names a buffer copy: " +
                  copy_refused.status().ToString());
        absl::Status after = Await((*fresh)->ToLiteral(&lit));
        Check(after.ok() && std::memcmp(lit.untyped_data(), phys.data(),
                                        phys.size()) == 0,
              "governor: the buffer reads back once the budget is restored: " +
                  after.ToString());
        checked += 6;
      }
    }
  }

  // INGEST: a strided host view (metal_client.cc StridedGather) against the
  // element-by-element definition, for the stride shapes a host array has --
  // dense, a row slice, an inner slice, a column slice, a transpose, a
  // flipped view (negative strides, `data` mid-allocation), a broadcast
  // (0 strides), and size-1 dims carrying arbitrary strides.  Values only:
  // which copy shape the gather takes is not this test's business.
  {
    // A 4x6x5 f32 source, row-major, and views of it as (dims, strides,
    // offset in elements of the view's [0,0,0] from the source's start).
    const std::vector<int64_t> sdims = {4, 6, 5};
    const int64_t sn = 120;
    std::vector<float> src(sn);
    for (int64_t i = 0; i < sn; i++) src[i] = static_cast<float>(i) * 0.5f - 7;
    struct View {
      std::string name;
      std::vector<int64_t> dims, strides;   // strides in bytes
      int64_t offset;                       // elements
    };
    const std::vector<View> views = {
        {"dense", {4, 6, 5}, {120, 20, 4}, 0},
        {"row slice", {2, 6, 5}, {240, 20, 4}, 0},
        {"inner slice", {4, 3, 5}, {120, 40, 4}, 5},
        {"column slice", {4, 6, 2}, {120, 20, 8}, 1},
        {"transpose", {5, 6, 4}, {4, 20, 120}, 0},
        {"flipped rows", {4, 6, 5}, {-120, 20, 4}, 90},
        {"flipped inner", {4, 6, 5}, {120, 20, -4}, 4},
        {"broadcast", {3, 6, 5}, {0, 20, 4}, 0},
        {"unit dims", {1, 6, 1}, {999, 20, -77}, 2},
        {"unit inner", {4, 6, 1}, {120, 20, 12345}, 3},
    };
    for (const View& v : views) {
      int64_t n = 1;
      for (int64_t d : v.dims) n *= d;
      std::vector<float> expect;
      std::vector<int64_t> idx(v.dims.size(), 0);
      for (int64_t k = 0; k < n; k++) {
        int64_t off = v.offset * 4;
        for (size_t d = 0; d < v.dims.size(); d++) off += idx[d] * v.strides[d];
        expect.push_back(src[off / 4]);
        for (size_t d = v.dims.size(); d-- > 0;) {
          if (++idx[d] < v.dims[d]) break;
          idx[d] = 0;
        }
      }
      auto made = client->BufferFromHostBuffer(
          src.data() + v.offset, xla::F32, v.dims,
          absl::MakeConstSpan(v.strides),
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          nullptr, memory, nullptr);
      Check(made.ok(), "ingest " + v.name + ": BufferFromHostBuffer");
      if (!made.ok()) continue;
      xla::Literal lit(xla::ShapeUtil::MakeShape(xla::F32, v.dims));
      absl::Status st = Await((*made)->ToLiteral(&lit));
      Check(st.ok() && std::memcmp(lit.untyped_data(), expect.data(),
                                   expect.size() * 4) == 0,
            "ingest " + v.name + ": the gathered values: " + st.ToString());
      ++checked;
    }
  }

  // What has no dense-permutation meaning is refused, by name.
  {
    const std::vector<uint8_t> host = HostValues(xla::F32, 4, n);
    xla::Layout tiled = xla::LayoutUtil::MakeLayout({2, 1, 0});
    *tiled.add_tiles() = xla::Tile({8, 128});
    xla::Layout short_perm = xla::LayoutUtil::MakeLayout({1, 0});
    for (const xla::Layout* bad : {&tiled, &short_perm}) {
      auto made = client->BufferFromHostBuffer(
          host.data(), xla::F32, dims, std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          nullptr, memory, bad);
      Check(!made.ok() && absl::IsUnimplemented(made.status()) &&
                made.status().message().find("dense permutations") !=
                    std::string::npos,
            absl::StrCat("device layout ", bad->ToString(),
                         " must decline by name, got ",
                         made.status().ToString()));
      ++checked;
    }
  }

  // The one mapping every byte entry shares (metal_attempt.h): what MLX
  // throws when the machine says no is RESOURCE_EXHAUSTED -- the allocator's
  // refusal as jax met it on 2026-11-07 (newBuffer returned nil:
  // logs/jax0120/donfollow/p1/allocprobe.log), Metal's live-buffer limit, a
  // governor refusal, a command queue Metal would not make (a thread's first
  // bind: bind_refused_test) -- and anything else INTERNAL, each with MLX's
  // text.
  // Under the submission lock, as every caller holds it (the mapper retires
  // the stream first).
  {
    Check(metaljax::BindThread().ok(), "the main thread's BindThread");
    metaljax::SubmissionGuard submission = metaljax::SubmissionLock();
    struct Want {
      const char* thrown;
      absl::StatusCode code;
    };
    for (const Want& w :
         {Want{"[malloc] Unable to allocate 256 bytes.",
               absl::StatusCode::kResourceExhausted},
          Want{"[metal::malloc] Resource limit (499000) exceeded.",
               absl::StatusCode::kResourceExhausted},
          Want{"metaljax out of memory at a host transfer: past the budget",
               absl::StatusCode::kResourceExhausted},
          Want{"[metal::CommandEncoder] Failed to make new command queue.",
               absl::StatusCode::kResourceExhausted},
          Want{"[metal::Device] Unable to build metal library from source",
               absl::StatusCode::kInternal},
          Want{"There is no Stream(gpu, 7) in current thread.",
               absl::StatusCode::kInternal}}) {
      const absl::Status st = metaljax::Attempted(
          "a unit check", [&] { throw std::runtime_error(w.thrown); });
      Check(st.code() == w.code &&
                st.message() ==
                    absl::StrCat("metaljax: a unit check: ", w.thrown),
            absl::StrCat("the shared mapper on '", w.thrown, "': ",
                         st.ToString()));
      ++checked;
    }
    Check(metaljax::Attempted("a unit check", [] {}).ok(),
          "the shared mapper on work that does not throw");
    ++checked;
  }

  // MLX's LIMITS (the no-panic contract): an eval MLX cannot allocate for --
  // here at Metal's live-buffer cap, which a long-running worker meets -- is
  // RESOURCE_EXHAUSTED from every byte exit, not an exception through the C
  // API (which aborts the process): a relayout (ToLiteral, CopyRawToHost,
  // the external reference), Settled's gather of a VIEW (a broadcast, as
  // every jnp.ones is) and a copy (CopyToMemorySpace, whose select needs a
  // buffer for its condition before it needs one for the value).  Once
  // buffers are free again both read back.
  //
  // ...and an EXECUTE at the cap is RESOURCE_EXHAUSTED too, not INTERNAL:
  // a program whose result needs a new buffer (the run fails, survives the
  // runtime's clear-and-retry, and reaches the executable's catch), and a
  // program whose result is a VIEW of its argument -- which allocates
  // nothing in the run, and needs its buffer for the copy that keeps the
  // argument's storage out of jax's hands (metal_executable.cc
  // `DealiasOutputs`).
  //
  // At a LOWERED cap, unless asked: macOS 26.5's GPU driver keeps part of
  // what a process's Metal resources cost once it has held more than 65,536
  // of them at once -- ~92 MB of wired kernel memory for a fill to the real
  // cap (~499k), until a reboot, and ~650 such processes leave the machine
  // unable to allocate Metal buffers at all
  // (logs/jax0120/donfollow/p2/r/leak*.log).  `UnderTheInterposer`
  // re-executed this process under rsrc_limit_interpose.c, which lowers the
  // cap MLX reads; METALJAX_TEST_BUFFER_CAP=real fills the real one instead,
  // still under the interposer (its lookup left to the system), whose no-copy
  // switch the host transfers at the cap need.  A cap that did not come down,
  // or a real-mode process without the interposer (or with the cap lowered
  // after all), is a FAILURE, not a skip: these are no-panic-contract checks,
  // and `bazel test //...` (and RELEASING.md step 1, at the real cap) is
  // where a release runs them.
  const CapMode mode = CapModeAsked();
  const size_t cap = std::get<size_t>(
      mlx::core::gpu::device_info(0).at("resource_limit"));
  if (mode != CapMode::kLowered) {
    const char* which =
        mode == CapMode::kReal ? "METALJAX_TEST_BUFFER_CAP=real"
                               : "METALJAX_TEST_BUFFER_CAP=real-dry";
    Check(InterposerLoaded(),
          absl::StrCat("limit: ", which, ", but rsrc_limit_interpose.dylib is "
                       "not in the process: the host-transfer checks at the "
                       "cap need its no-copy switch (the test re-executes "
                       "itself under it in every mode: "
                       "METALJAX_TEST_INTERPOSER, or beside the binary)"));
    Check(RsrcLimitAnswers() == 0 && cap > 60000,
          absl::StrCat("limit: ", which, ", but the cap is ", cap,
                       " and the interposer answered MLX's lookup of it ",
                       RsrcLimitAnswers(), " times (METALJAX_TEST_RSRC_LIMIT "
                       "set?): not Metal's own cap"));
    checked += 2;
  }
  if (mode == CapMode::kRealDry) {
    // Real mode's setup, off the cap: the switch takes, and a transfer with
    // its wrap refused is MLX's allocating copy, right values, callback once.
    const int on = RefuseNoCopy(true);
    const int refused0 = NoCopyRefused();
    const std::vector<float> threes(64, 3.0f);
    int calls = 0;
    std::string escaped;
    auto put = Put(client.get(), threes.data(), xla::F32, {64}, memory, &calls,
                   &escaped);
    const int refused = NoCopyRefused() - refused0;
    RefuseNoCopy(false);
    bool right = put.ok() && calls == 1 && escaped.empty();
    if (right) {
      xla::Literal out(xla::ShapeUtil::MakeShape(xla::F32, {64}));
      right = Await((*put)->ToLiteral(&out)).ok();
      for (int i = 0; right && i < 64; i++)
        right = out.data<float>()[i] == 3.0f;
    }
    Check(on == 0, absl::StrCat("limit (real-dry): the interposer's no-copy "
                                "switch (", on, ")"));
    Check(refused >= 1,
          absl::StrCat("limit (real-dry): the transfer's no-copy wrap was not "
                       "refused (", refused, ")"));
    Check(right, absl::StrCat("limit (real-dry): a transfer with its wrap "
                              "refused, off the cap: ",
                              put.status().ToString(), " callbacks=", calls,
                              " escaped='", escaped, "'"));
    checked += 3;
    std::printf("limit: real-dry: cap %zu, interposer %s, cap lookups it "
                "answered %d, no-copy switch %d, %d wrap(s) refused; the cap "
                "NOT filled\n",
                cap, InterposerLoaded() ? "in the process" : "NOT loaded",
                RsrcLimitAnswers(), on, refused);
  }
  const bool fill_cap =
      mode == CapMode::kReal || (mode == CapMode::kLowered && cap <= 60000);
  Check(fill_cap || mode == CapMode::kRealDry,
        absl::StrCat("limit: Metal's live-buffer cap is ", cap,
                     ", not lowered: rsrc_limit_interpose.dylib did not load "
                     "(bazel builds //metal:rsrc_limit_interpose.dylib beside "
                     "this test); METALJAX_TEST_BUFFER_CAP=real fills the "
                     "real cap, at ~92 MB of kernel memory until a reboot"));
  if (fill_cap) {
    std::printf("limit: filling a cap of %zu (%s)\n", cap,
                cap <= 60000 ? "lowered by rsrc_limit_interpose.dylib"
                             : "Metal's own, METALJAX_TEST_BUFFER_CAP=real, "
                               "under rsrc_limit_interpose.dylib for its "
                               "no-copy switch");
    namespace mx = mlx::core;
    const std::vector<uint8_t> host = HostValues(xla::F32, 4, n);
    const std::vector<int64_t> col = {0, 1, 2};
    const xla::Layout layout = xla::LayoutUtil::MakeLayout(col);
    auto laid = client->BufferFromHostBuffer(
        host.data(), xla::F32, dims, std::nullopt,
        xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
        nullptr, memory, &layout);
    std::unique_ptr<xla::PjRtLoadedExecutable> add = CompileText(
        client.get(), "limit: add",
        "func.func public @main(%a: tensor<64xf32>) -> tensor<64xf32> {\n"
        "  %0 = stablehlo.add %a, %a : tensor<64xf32>\n"
        "  return %0 : tensor<64xf32>\n}\n");
    std::unique_ptr<xla::PjRtLoadedExecutable> reshape = CompileText(
        client.get(), "limit: reshape",
        "func.func public @main(%a: tensor<64xf32>) -> tensor<8x8xf32> {\n"
        "  %0 = stablehlo.reshape %a : (tensor<64xf32>) -> tensor<8x8xf32>\n"
        "  return %0 : tensor<8x8xf32>\n}\n");
    std::vector<float> ones(64, 1.0f);
    auto arg = client->BufferFromHostBuffer(
        ones.data(), xla::F32, std::vector<int64_t>{64}, std::nullopt,
        xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
        nullptr, memory, nullptr);
    Check(arg.ok(), "limit: the program argument");
    // Warm both (the first call proves the compiled graph), off the cap.
    bool warm = add != nullptr && reshape != nullptr && arg.ok();
    if (warm) {
      warm = RunOne(add.get(), arg->get(), device).ok() &&
             RunOne(reshape.get(), arg->get(), device).ok();
      Check(warm, "limit: the programs run off the cap");
    }
    Check(laid.ok(), "limit: BufferFromHostBuffer");
    const std::vector<int64_t> vdims = {64, 64};
    std::unique_ptr<xla::PjRtBuffer> view =
        std::make_unique<metaljax::MetalBuffer>(
            client.get(), memory, device,
            xla::ShapeUtil::MakeShape(xla::F32, vdims),
            mx::broadcast_to(mx::array(2.5f), {64, 64}));
    if (laid.ok()) {
      // Live 1-element buffers up to the cap (MLX counts buffers, not bytes:
      // allocator.cpp's resource_limit_, 499000 on this machine).
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<mx::array> fill;
      fill.reserve(1 << 20);
      std::string why;
      try {
        while (fill.size() < (1u << 20)) fill.push_back(mx::array(1.0f));
      } catch (const std::exception& e) {
        why = e.what();
      }
      xla::Literal lit(
          xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, dims, col));
      const absl::Status relaid = Await((*laid)->ToLiteral(&lit));
      std::vector<uint8_t> raw(host.size());
      const absl::Status raw_st =
          Await((*laid)->CopyRawToHost(raw.data(), 0, raw.size()));
      auto pointer = (*laid)->AcquireExternalReference();
      xla::Literal vlit(xla::ShapeUtil::MakeShape(xla::F32, vdims));
      const absl::Status gathered = Await(view->ToLiteral(&vlit));
      auto copied_at_cap = (*laid)->CopyToMemorySpace(memory);
      const absl::Status copy_st = copied_at_cap.status();
      copied_at_cap = absl::CancelledError("released");
      // HOST TRANSFERS at the cap (metal_client.cc BufferFromHostBuffer).
      // MLX makes a transfer's array by wrapping the staging block as a
      // no-copy Metal buffer, which the live-buffer limit does not count; a
      // machine that refuses buffers refuses that wrap too, and MLX then
      // allocates a buffer of its own and copies -- the allocation that
      // throws, inside MLX's array constructor, with the staging block not
      // yet MLX's (2026-11-07: a 64-element device_put raised a bare
      // `RuntimeError: [malloc] Unable to allocate 256 bytes.`, leaking the
      // block).  Here the interposer refuses the wrap
      // (`metaljax_test_refuse_nocopy`) and the cap refuses the fallback:
      // RESOURCE_EXHAUSTED, the callback run once, nothing leaked -- for a
      // plain f32 transfer (the 64-element one of 2026-11-07), a decoded f8
      // grid (its own staging block), an EMPTY one (`mx::zeros`, whose
      // scalar allocates; no wrap involved), and one big enough that its
      // staging block comes from the staging pool (runtime/stage_pool.h),
      // which must get it back: no block left handed out.
      struct AtCap {
        const char* name;
        xla::PrimitiveType type;
        std::vector<int64_t> dims;
        const void* data;
      };
      const std::vector<float> small(64, 3.0f);
      const std::vector<float> pooled(int64_t{1} << 20, 3.0f);   // 4 MiB
      const std::vector<uint8_t> f8 = HostValues(xla::F8E4M3FN, 1, n);
      const std::vector<AtCap> at_cap = {
          {"f32[64]", xla::F32, {64}, small.data()},
          {"f32[1048576] (a staging-pool block)", xla::F32, {int64_t{1} << 20},
           pooled.data()},
          {"f8e4m3fn[2,3,4]", xla::F8E4M3FN, dims, f8.data()},
          {"f32[0]", xla::F32, {0}, small.data()},
          {"f32[4,0] from null", xla::F32, {4, 0}, nullptr},
      };
      const int refusing = RefuseNoCopy(true);
      const int wraps_refused0 = NoCopyRefused();
      const metaljax::StagePoolStats pool0 = metaljax::stage_pool_stats();
      std::vector<absl::Status> put_st;
      std::vector<int> put_calls;
      std::vector<std::string> put_escaped;
      for (const AtCap& c : at_cap) {
        int calls = 0;
        std::string escaped;
        auto put = Put(client.get(), c.data, c.type, c.dims, memory, &calls,
                       &escaped);
        put_st.push_back(put.status());
        put_calls.push_back(calls);
        put_escaped.push_back(escaped);
      }
      const metaljax::StagePoolStats pool1 = metaljax::stage_pool_stats();
      // ...and the staging block is freed when MLX did not take it: the C
      // allocator's in-use bytes over many refused 256-byte transfers (a
      // leaked block each would be >= 256 bytes a transfer; a warm-up first,
      // so first-use allocations do not count).
      constexpr int kRefused = 4000;
      int refused_ok = 0, refused_escaped = 0, refused_calls = 0;
      auto refuse = [&](int times) {
        for (int i = 0; i < times; i++) {
          int calls = 0;
          std::string escaped;
          auto put = Put(client.get(), small.data(), xla::F32, {64}, memory,
                         &calls, &escaped);
          refused_ok += absl::IsResourceExhausted(put.status());
          refused_escaped += !escaped.empty();
          refused_calls += calls;
        }
      };
      refuse(64);
      const int64_t in_use0 = MallocInUse();
      refused_ok = refused_escaped = refused_calls = 0;
      refuse(kRefused);
      const int64_t leaked = MallocInUse() - in_use0;
      const int wraps_refused = NoCopyRefused() - wraps_refused0;
      RefuseNoCopy(false);
      absl::Status add_st = absl::OkStatus(), view_st = absl::OkStatus();
      if (warm) {
        add_st = RunOne(add.get(), arg->get(), device).status();
        view_st = RunOne(reshape.get(), arg->get(), device).status();
      }
      const size_t filled = fill.size();
      fill.clear();
      mx::clear_cache();
      const double secs = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
      std::printf("limit: %zu live buffers filled the cap (%s) in %.2f s\n",
                  filled, why.c_str(), secs);
      Check(why.find("Resource limit") != std::string::npos,
            "limit: MLX's live-buffer cap was not reached: '" + why + "'");
      auto exhausted = [](const absl::Status& st) {
        return absl::IsResourceExhausted(st) &&
               st.message().find("Resource limit") != std::string::npos;
      };
      Check(exhausted(relaid),
            "limit: ToLiteral's relayout at the cap: " + relaid.ToString());
      Check(exhausted(raw_st),
            "limit: CopyRawToHost's relayout at the cap: " + raw_st.ToString());
      Check(!pointer.ok() && exhausted(pointer.status()),
            "limit: the external reference's copy at the cap: " +
                pointer.status().ToString());
      Check(exhausted(gathered),
            "limit: Settled's gather of a view at the cap: " +
                gathered.ToString());
      Check(exhausted(copy_st),
            "limit: CopyToMemorySpace at the cap: " + copy_st.ToString());
      Check(refusing == 0,
            absl::StrCat("limit: the interposer's no-copy switch (",
                         refusing, "): the transfer checks below need "
                         "rsrc_limit_interpose.dylib in the process"));
      // The positive check that the transfers took MLX's fallback arm: every
      // non-empty one had its wrap refused (the empty ones never wrap).
      Check(wraps_refused >= kRefused,
            absl::StrCat("limit: only ", wraps_refused, " no-copy wraps were "
                         "refused over ", kRefused, " transfers"));
      checked += 2;
      // The refused pooled transfer took a block (reused or mapped) and gave
      // it back: none is left handed out.
      Check(pool1.out_blocks == pool0.out_blocks &&
                pool1.out_bytes == pool0.out_bytes &&
                pool1.hits + pool1.maps > pool0.hits + pool0.maps,
            absl::StrCat("limit: the refused staging-pool transfer's block: ",
                         pool1.out_blocks - pool0.out_blocks,
                         " blocks left handed out (",
                         pool1.hits + pool1.maps - pool0.hits - pool0.maps,
                         " taken)"));
      ++checked;
      for (size_t k = 0; k < at_cap.size(); k++) {
        const std::string name =
            absl::StrCat("limit: a host transfer of ", at_cap[k].name,
                         " at the cap");
        Check(put_escaped[k].empty(),
              name + " threw through the PJRT boundary: '" + put_escaped[k] +
                  "'");
        Check(exhausted(put_st[k]), name + ": " + put_st[k].ToString());
        Check(put_calls[k] == 1,
              absl::StrCat(name, " ran on_done_with_host_buffer ",
                           put_calls[k], " times, not once"));
        checked += 3;
      }
      std::printf("limit: %d refused 256-byte transfers: %d "
                  "RESOURCE_EXHAUSTED, %d escaped, %d callbacks, malloc "
                  "in-use %+lld bytes\n",
                  kRefused, refused_ok, refused_escaped, refused_calls,
                  static_cast<long long>(leaked));
      Check(refused_ok == kRefused && refused_escaped == 0 &&
                refused_calls == kRefused,
            absl::StrCat("limit: refused transfers: ", refused_ok,
                         " RESOURCE_EXHAUSTED, ", refused_escaped,
                         " escaped, ", refused_calls, " callbacks, of ",
                         kRefused));
      // A leaked block a transfer is >= 256 bytes each (1 MB here); a
      // sixteenth of that is room for the allocator's own drift.
      Check(leaked < int64_t{kRefused} * 256 / 16,
            absl::StrCat("limit: refused transfers leaked their staging "
                         "blocks: malloc in-use grew ",
                         leaked, " bytes over ", kRefused, " of them"));
      checked += 2;
      if (warm) {
        Check(exhausted(add_st),
              "limit: an execute at the cap: " + add_st.ToString());
        Check(exhausted(view_st),
              "limit: an execute whose view result is copied at the cap: " +
                  view_st.ToString());
        checked += 2;
      }
      const absl::Status after = Await((*laid)->ToLiteral(&lit));
      const std::vector<uint8_t> phys = Physical(host, dims, col, 4);
      Check(after.ok() && std::memcmp(lit.untyped_data(), phys.data(),
                                      phys.size()) == 0,
            "limit: the laid-out buffer reads back after: " + after.ToString());
      const absl::Status vafter = Await(view->ToLiteral(&vlit));
      bool twos = vafter.ok();
      for (int64_t i = 0; twos && i < 64 * 64; i++)
        twos = vlit.data<float>()[i] == 2.5f;
      Check(twos, "limit: the view reads back after: " + vafter.ToString());
      // ...and the same transfers succeed once buffers are free, with their
      // values -- the refusals left nothing behind (no lock held, no stream
      // left with a failed command buffer open) -- by MLX's fallback copy
      // (the wrap still refused) and by the wrap.
      for (const bool refuse_wrap : {true, false}) {
        RefuseNoCopy(refuse_wrap);
        for (const AtCap& c : at_cap) {
          int calls = 0;
          std::string escaped;
          auto put = Put(client.get(), c.data, c.type, c.dims, memory, &calls,
                         &escaped);
          bool right = put.ok() && calls == 1 && escaped.empty();
          int64_t elems = c.data == nullptr ? 0 : 1;
          for (int64_t d : c.dims) elems *= d;
          if (right && c.type == xla::F32 && elems > 0) {
            xla::Literal out(xla::ShapeUtil::MakeShape(xla::F32, c.dims));
            right = Await((*put)->ToLiteral(&out)).ok();
            for (int64_t i = 0; right && i < elems; i++)
              right = out.data<float>()[i] == 3.0f;
          } else if (right && c.type == xla::F8E4M3FN) {
            xla::Literal out(
                xla::ShapeUtil::MakeShape(xla::F8E4M3FN, c.dims));
            right = Await((*put)->ToLiteral(&out)).ok() &&
                    std::memcmp(out.untyped_data(), f8.data(), f8.size()) == 0;
          }
          Check(right, absl::StrCat("limit: a host transfer of ", c.name,
                                    " after the cap (",
                                    refuse_wrap ? "copied" : "wrapped", "): ",
                                    put.status().ToString(),
                                    " callbacks=", calls, " escaped='",
                                    escaped, "'"));
          ++checked;
        }
      }
      RefuseNoCopy(false);
      if (warm) {
        // ...and both run again once buffers are free: the refusal left
        // nothing behind (the argument is intact, the programs reusable).
        absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> again =
            RunOne(reshape.get(), arg->get(), device);
        bool back = again.ok();
        if (back) {
          xla::Literal out(xla::ShapeUtil::MakeShape(xla::F32, {8, 8}));
          back = Await((*again)->ToLiteral(&out)).ok();
          for (int64_t i = 0; back && i < 64; i++)
            back = out.data<float>()[i] == 1.0f;
        }
        Check(back && RunOne(add.get(), arg->get(), device).ok(),
              "limit: the programs run again after the cap");
        // ...on an argument transferred after the refused transfers, too.
        std::vector<float> ramp(64);
        for (int i = 0; i < 64; i++) ramp[i] = 0.5f * i - 3.0f;
        int calls = 0;
        std::string escaped;
        auto fresh_arg = Put(client.get(), ramp.data(), xla::F32, {64}, memory,
                             &calls, &escaped);
        bool doubled = fresh_arg.ok();
        if (doubled) {
          auto sum = RunOne(add.get(), fresh_arg->get(), device);
          xla::Literal out(xla::ShapeUtil::MakeShape(xla::F32, {64}));
          doubled = sum.ok() && Await((*sum)->ToLiteral(&out)).ok();
          for (int i = 0; doubled && i < 64; i++)
            doubled = out.data<float>()[i] == 2.0f * ramp[i];
        }
        Check(doubled, "limit: an execute on a transfer made after the cap: " +
                           fresh_arg.status().ToString());
        checked += 2;
      }
      checked += 8;
    }
  }

  std::printf("%s: %d checks, %d failures%s\n", failures ? "FAIL" : "PASS",
              checked, failures,
              CapModeAsked() == CapMode::kRealDry
                  ? " (METALJAX_TEST_BUFFER_CAP=real-dry: real mode's setup "
                    "only, the cap NOT filled -- not the real-cap run)"
                  : "");
  return failures ? 1 : 0;
}
