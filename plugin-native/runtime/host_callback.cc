// metaljax native engine — jax's host callbacks (P13).  See host_callback.h.
//
// The specification is XLA:CPU's `xla_ffi_python_cpu_callback` handler
// (jaxlib/py_client_cpu.cc), which sits on the other side of the same jax
// lowering: the operands cross as row-major buffers the embedder turns into
// numpy arrays, and the results -- checked against the DECLARED types by
// jax's own wrapper before they get here -- come back through staging blocks
// this file hands to MLX.  The buffers on THIS side hold the device's own
// storage (an emulated grid's values in f16/f32/i8/u8, host_callback.h); the
// array the embedder hands the user is the logical ml_dtypes type, one
// element per byte, as XLA:CPU's handler unpacks its sub-byte buffers.  The
// checks, the copies the user may keep and the error text are the
// embedder's (src/jax_plugins/metal/__init__.py).

#include "host_callback.h"

#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace metaljax {
namespace {

CallbackTrampoline g_trampoline = nullptr;

int32_t HostDtypeOf(mx::Dtype dt) {
  if (dt == mx::bool_) return kHostBool;
  if (dt == mx::int8) return kHostInt8;
  if (dt == mx::int16) return kHostInt16;
  if (dt == mx::int32) return kHostInt32;
  if (dt == mx::int64) return kHostInt64;
  if (dt == mx::uint8) return kHostUint8;
  if (dt == mx::uint16) return kHostUint16;
  if (dt == mx::uint32) return kHostUint32;
  if (dt == mx::uint64) return kHostUint64;
  if (dt == mx::float16) return kHostFloat16;
  if (dt == mx::bfloat16) return kHostBfloat16;
  if (dt == mx::float32) return kHostFloat32;
  if (dt == mx::complex64) return kHostComplex64;
  return -1;
}

// The emulated grids by tape name, with the storage the device holds each in
// (runtime/dtypes.cc's table; checked against it at bind time, so a grid
// whose storage ever changes declines instead of crossing mislabelled).
struct EmulatedHost {
  const char* name;
  int32_t code;
  mx::Dtype storage;
};

const EmulatedHost kEmulatedHost[] = {
    {"f8E4M3FN", kHostFloat8E4M3FN, mx::float16},
    {"f8E5M2", kHostFloat8E5M2, mx::float16},
    {"f8E4M3", kHostFloat8E4M3, mx::float16},
    {"f8E3M4", kHostFloat8E3M4, mx::float16},
    {"f8E8M0FNU", kHostFloat8E8M0FNU, mx::float32},
    {"f8E4M3B11FNUZ", kHostFloat8E4M3B11FNUZ, mx::float16},
    {"f8E5M2FNUZ", kHostFloat8E5M2FNUZ, mx::float16},
    {"f8E4M3FNUZ", kHostFloat8E4M3FNUZ, mx::float16},
    {"f6E2M3FN", kHostFloat6E2M3FN, mx::float16},
    {"f6E3M2FN", kHostFloat6E3M2FN, mx::float16},
    {"f4E2M1FN", kHostFloat4E2M1FN, mx::float16},
    {"i4", kHostInt4, mx::int8},
    {"ui4", kHostUint4, mx::uint8},
    {"i2", kHostInt2, mx::int8},
    {"ui2", kHostUint2, mx::uint8},
};

// The storage dtype a code's buffer holds.
std::optional<mx::Dtype> StorageOf(int32_t code) {
  for (const EmulatedHost& e : kEmulatedHost)
    if (e.code == code) return e.storage;
  switch (code) {
    case kHostBool: return mx::bool_;
    case kHostInt8: return mx::int8;
    case kHostInt16: return mx::int16;
    case kHostInt32: return mx::int32;
    case kHostInt64: return mx::int64;
    case kHostUint8: return mx::uint8;
    case kHostUint16: return mx::uint16;
    case kHostUint32: return mx::uint32;
    case kHostUint64: return mx::uint64;
    case kHostFloat16: return mx::float16;
    case kHostBfloat16: return mx::bfloat16;
    case kHostFloat32: return mx::float32;
    case kHostComplex64: return mx::complex64;
    default: return std::nullopt;
  }
}

// The embedder's error text: room for a whole Python traceback (XLA:CPU
// reports one), allocated once per thread rather than per call.  A nested
// callback on the same thread reuses it safely -- each level copies its
// message out before the level above writes its own.
constexpr int32_t kErrorBytes = 16 << 10;

char* ErrorBuffer() {
  thread_local std::vector<char> buf(kErrorBytes);
  return buf.data();
}

// host_callbacks_entered (program.h): per THREAD, so a callback another
// thread runs meanwhile (the submission lock is yielded around each one)
// never stops this thread's recovery, while a callback that runs a program
// of its own on this thread counts for the outer run too -- it ran inside it.
thread_local int64_t t_callbacks_entered = 0;

int64_t Numel(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

// A staging block that becomes an array's own storage: one allocation, freed
// by MLX when the array dies (host_lapack.cc `Out::Finish`, same arrangement).
struct Staged {
  void* data = nullptr;
  std::vector<int64_t> dims;

  Staged() = default;
  Staged(const Staged&) = delete;             // it owns `data`
  Staged& operator=(const Staged&) = delete;
  ~Staged() { std::free(data); }
  void* release() {
    void* p = data;
    data = nullptr;
    return p;
  }
};

}  // namespace

const char kHostCallbackFailed[] = "metaljax: host callback failed: ";

bool is_host_callback_error(const std::exception& e) {
  // Anywhere in the text, not only at its start: a recovery path may carry
  // the message on inside one of its own, and a callback whose Python ran
  // another program that failed is a callback failure all the same.
  return std::strstr(e.what(), kHostCallbackFailed) != nullptr;
}

int64_t host_callbacks_entered() { return t_callbacks_entered; }

void SetCallbackTrampoline(CallbackTrampoline fn) { g_trampoline = fn; }

bool HasCallbackTrampoline() { return g_trampoline != nullptr; }

int32_t HostDtypeCode(const std::string& element, mx::Dtype storage) {
  for (const EmulatedHost& e : kEmulatedHost)
    if (element == e.name) return storage == e.storage ? e.code : -1;
  return HostDtypeOf(storage);
}

HostFn MakeHostCallback(int32_t index, std::vector<int32_t> operands,
                        std::vector<CallbackSpec> results) {
  if (g_trampoline == nullptr)
    throw std::invalid_argument(
        "metaljax: a host callback with no trampoline installed");
  for (int32_t code : operands) {
    if (!StorageOf(code).has_value())
      throw std::invalid_argument(
          "metaljax: a host callback operand this ABI cannot carry");
  }
  for (const CallbackSpec& s : results) {
    std::optional<mx::Dtype> storage = StorageOf(s.host_dtype);
    if (!storage.has_value() || *storage != s.dtype)
      throw std::invalid_argument(
          "metaljax: a host callback result this ABI cannot carry");
  }
  return [index, operands = std::move(operands), results = std::move(results)](
             const std::vector<mx::array>& ins) -> std::vector<mx::array> {
    if (ins.size() != operands.size())
      throw std::runtime_error(
          "metaljax: a host callback called with the wrong operand count");
    // The operands, settled and made dense: the embedder reads row-major
    // memory and nothing else.  The eval is also the data dependency that puts
    // this call after the device work it reads, which is what sequences a
    // print against the computation whose value it prints.
    std::vector<mx::array> held;
    std::vector<std::vector<int64_t>> in_dims;
    std::vector<MetaljaxHostBuffer> in_bufs;
    held.reserve(ins.size());
    in_dims.reserve(ins.size());
    for (size_t i = 0; i < ins.size(); i++) {
      const mx::array& x = ins[i];
      if (x.dtype() != *StorageOf(operands[i]))
        throw std::runtime_error(
            "metaljax: a host callback operand whose storage does not match "
            "its declared type");
      // Settle the array ITSELF, then ask its layout -- MLX sets the flags at
      // eval, and `data_size` is the one that matters here: a broadcast view
      // holds ONE element under a full shape, and handing the embedder its
      // pointer with the full shape beside it is a short-buffer overread
      // (CLAUDE.md item 20's conv bug, in a new place).  Same shape as
      // MetalBuffer::Settled, for the same reason.
      mx::array c = x;
      c.eval();
      if (!c.flags().row_contiguous ||
          c.data_size() != static_cast<size_t>(c.size())) {
        c = mx::contiguous(c);
        c.eval();
      }
      held.push_back(c);
      std::vector<int64_t> dims;
      for (auto d : c.shape()) dims.push_back(static_cast<int64_t>(d));
      in_dims.push_back(std::move(dims));
    }
    for (size_t i = 0; i < held.size(); i++) {
      in_bufs.push_back(MetaljaxHostBuffer{
          held[i].size() > 0 ? held[i].data<void>() : nullptr, operands[i],
          static_cast<int32_t>(in_dims[i].size()), in_dims[i].data()});
    }

    // The results, staged zero-filled: a callable that writes nothing into an
    // output leaves zeros rather than whatever the allocator held, and the
    // embedder never sees uninitialised memory it might read back.
    std::vector<Staged> staged(results.size());
    std::vector<MetaljaxHostBuffer> out_bufs;
    for (size_t i = 0; i < results.size(); i++) {
      const int64_t n = Numel(results[i].shape);
      staged[i].dims = results[i].shape;
      const size_t nbytes =
          static_cast<size_t>(n) * results[i].dtype.size();
      if (nbytes > 0) {
        staged[i].data = std::calloc(1, nbytes);
        if (staged[i].data == nullptr)
          throw std::runtime_error(
              "metaljax: could not stage a host callback result");
      }
      out_bufs.push_back(MetaljaxHostBuffer{
          staged[i].data, results[i].host_dtype,
          static_cast<int32_t>(staged[i].dims.size()), staged[i].dims.data()});
    }

    char* error = ErrorBuffer();
    error[0] = '\0';
    int32_t rc;
    {
      // The embedder's half runs WITHOUT the submission lock (program.h
      // `SubmissionYield`).  Its handler takes the GIL, and a thread holding
      // the GIL may be blocked on that lock -- jaxlib converting a metal
      // array to numpy holds the GIL through the PJRT read -- so keeping it
      // here deadlocks the process (GIL -> submission on one thread,
      // submission -> GIL on this one).  Nothing between the yield and the
      // reacquire touches MLX: the operands were settled above (and stay
      // alive in `held`), the staging blocks are plain host memory, and
      // whatever the user's Python does with metal arrays goes through PJRT
      // entry points that take the lock themselves.  The program's own run
      // lock stays held, so no other thread enters THIS tape meanwhile.
      //
      // What the yield gives up is "one PROGRAM in flight": another thread
      // may run a whole program while this run's intermediates stay live
      // (the governor's view of that: runtime/memory.cc, THE STREAM).
      //
      // Counted before the call (program.h `host_callbacks_entered`): from
      // here on the user's Python may have done something to the world, so
      // no recovery path may run this program or loop body again.
      //
      // ...and no collection point (program.h `GcCollectPoints`) for the
      // handler's duration: what it calls in the plugin -- a transfer, a host
      // read, another execute -- decides for itself, as on any other thread.
      ++t_callbacks_entered;
      GcCollectPoints no_collection(false);
      SubmissionYield yielded;
      rc = g_trampoline(
          index, static_cast<int32_t>(in_bufs.size()),
          in_bufs.empty() ? nullptr : in_bufs.data(),
          static_cast<int32_t>(out_bufs.size()),
          out_bufs.empty() ? nullptr : out_bufs.data(), error, kErrorBytes);
    }
    if (rc != 0) {
      // Marked as a callback's failure (`is_host_callback_error`): whatever
      // its text says, it is not a Metal resource limit or a governor
      // refusal to recover from.
      error[kErrorBytes - 1] = '\0';
      throw std::runtime_error(std::string(kHostCallbackFailed) +
                               (error[0] != '\0' ? error : "no message"));
    }

    std::vector<mx::array> out;
    out.reserve(results.size());
    for (size_t i = 0; i < results.size(); i++) {
      mx::Shape shp;
      for (int64_t d : results[i].shape)
        shp.push_back(static_cast<mx::ShapeElem>(d));
      if (staged[i].data == nullptr) {
        out.push_back(mx::zeros(shp, results[i].dtype));
        continue;
      }
      out.push_back(mx::array(staged[i].release(), shp, results[i].dtype,
                              [](void* p) { std::free(p); }));
    }
    return out;
  };
}

}  // namespace metaljax
