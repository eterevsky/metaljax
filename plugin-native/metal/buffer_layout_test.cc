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

#include <limits.h>
#include <mach-o/dyld.h>   // _NSGetExecutablePath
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
#include <string>
#include <thread>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "metal/metal_buffer.h"
#include "metal/metal_client.h"
#include "mlir/IR/MLIRContext.h"
#include "mlx/memory.h"
#include "mlx/mlx.h"
#include "program.h"   // the memory governor's knobs (runtime/memory.cc)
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

bool RealCapAsked() {
  const char* mode = std::getenv("METALJAX_TEST_BUFFER_CAP");
  return mode != nullptr && std::string(mode) == "real";
}

// Re-execute this binary under rsrc_limit_interpose.dylib (the file's header
// says why a test must not fill Metal's real cap), once, before MLX has read
// its resource limit: with METALJAX_TEST_RSRC_LIMIT set, the process already
// is that re-execution -- or a run by hand under the interposer.  The library
// is METALJAX_TEST_INTERPOSER (bazel test: a runfiles path, relative to the
// test's working directory), else the one bazel built beside this binary or
// in its runfiles.  Returns only when it could not re-execute, which the cap
// check before the fill reports as a failure.
void LowerTheCap(char** argv) {
  if (RealCapAsked() || std::getenv("METALJAX_TEST_RSRC_LIMIT") != nullptr)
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
    setenv("METALJAX_TEST_RSRC_LIMIT", std::to_string(kLoweredCap).c_str(),
           1);
    std::fflush(stdout);
    std::fflush(stderr);
    execv(exe, argv);
    std::perror("buffer_layout_test: re-executing under the interposer");
    return;
  }
  std::fprintf(stderr,
               "buffer_layout_test: no rsrc_limit_interpose.dylib to lower "
               "Metal's cap with (METALJAX_TEST_INTERPOSER, or beside %s)\n",
               exe);
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  LowerTheCap(argv);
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
  // (logs/jax0120/donfollow/p2/r/leak*.log).  `LowerTheCap` re-executed this
  // process under rsrc_limit_interpose.c, which lowers the cap MLX reads;
  // METALJAX_TEST_BUFFER_CAP=real fills the real one instead.  A cap that
  // did not come down is a FAILURE, not a skip: these are no-panic-contract
  // checks, and `bazel test //...` is where a release runs them.
  const size_t cap = std::get<size_t>(
      mlx::core::gpu::device_info(0).at("resource_limit"));
  const bool fill_cap = cap <= 60000 || RealCapAsked();
  Check(fill_cap,
        absl::StrCat("limit: Metal's live-buffer cap is ", cap,
                     ", not lowered: rsrc_limit_interpose.dylib did not load "
                     "(bazel builds //metal:rsrc_limit_interpose.dylib beside "
                     "this test); METALJAX_TEST_BUFFER_CAP=real fills the "
                     "real cap, at ~92 MB of kernel memory until a reboot"));
  if (fill_cap) {
    std::printf("limit: filling a cap of %zu (%s)\n", cap,
                cap <= 60000 ? "lowered by rsrc_limit_interpose.dylib"
                             : "Metal's own, METALJAX_TEST_BUFFER_CAP=real");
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
        checked += 1;
      }
      checked += 8;
    }
  }

  std::printf("%s: %d checks, %d failures\n", failures ? "FAIL" : "PASS",
              checked, failures);
  return failures ? 1 : 0;
}
