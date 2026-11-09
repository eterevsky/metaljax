/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_buffer.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "metal/metal_dtypes.h"
#include "metal/metal_stream.h"
#include "mlx/mlx.h"
#include "program.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace metaljax {

namespace mx = mlx::core;

MetalBuffer::MetalBuffer(xla::PjRtClient* client,
                         xla::PjRtMemorySpace* memory_space,
                         xla::PjRtDevice* device, xla::Shape shape,
                         mx::array array)
    : client_(client),
      memory_space_(memory_space),
      device_(device),
      shape_(std::move(shape)),
      array_(std::move(array)) {}

namespace {

// `a.eval()`, with what MLX throws turned into a status instead of crossing
// the PJRT C API (where an exception aborts the process).  Metal's
// live-buffer limit (`is_resource_limit`), an allocation MLX could not make
// ("[malloc] Unable to allocate", a buffer over the device's maximum) and a
// governor refusal are RESOURCE_EXHAUSTED -- the machine saying no, the
// no-panic contract's acceptable outcome -- and anything else is INTERNAL.
// MLX already gives its cache back before it raises the limit (allocator.cpp
// malloc), so there is nothing to clear and retry here.  `Attempted` is the
// same for any MLX work `f` does (building a graph can allocate too: a
// scalar constant's one-element buffer).
template <typename F>
absl::Status Attempted(const char* what, F&& f) {
  try {
    std::forward<F>(f)();
  } catch (const std::exception& e) {
    // What the failed eval left encoded, committed before the next eval on
    // this stream appends to it or anything frees what it references
    // (program.h `retire_after_throw`; every caller holds the submission
    // lock).
    retire_after_throw(what);
    const std::string msg = e.what();
    if (is_resource_limit(e) || is_oom(e) ||
        msg.find("malloc]") != std::string::npos) {
      return absl::ResourceExhaustedError(
          absl::StrCat("metaljax: ", what, ": ", msg));
    }
    return absl::InternalError(absl::StrCat("metaljax: ", what, ": ", msg));
  }
  return absl::OkStatus();
}

absl::Status Evaluated(mx::array& a, const char* what) {
  return Attempted(what, [&] { a.eval(); });
}

}  // namespace

absl::StatusOr<mx::array> MetalBuffer::Settled(bool for_execute) const {
  if (deleted_ || !array_.has_value()) {
    return absl::FailedPreconditionError("metaljax: buffer has been deleted.");
  }
  BindThread();
  SubmissionGuard submission = SubmissionLock();
  // A laid-out buffer whose physical bytes a pointer reader holds: those
  // bytes are the value (a raw write lands there, and XLA:CPU's reads see
  // it), so the logical array is re-derived from them on every read -- the
  // one cost of this path, paid only by a buffer whose address was handed
  // out (`physical_out`).  Kept as `array_`, so an execute reads the latest.
  // A new array each time, so an executable that packs this buffer as a
  // weight sees a new id on every call and repacks (metal_executable.cc
  // `Tape`; past its repack limit it drops the packs): right, since
  // the bytes may have changed, and confined to a laid-out weight whose
  // pointer was handed out.
  if (physical_out_ && physical_.has_value()) {
    ASSIGN_OR_RETURN(mx::array logical, Unlaid(*physical_, for_execute));
    array_ = logical;
    return logical;
  }
  // Settle the array ITSELF and build a `contiguous` only for a layout that
  // needs gathering.  Wrapping every result in a fresh `contiguous` node and
  // evaluating THAT costs a full round trip through the stream -- 20us,
  // measured, per output, even though the copy short-circuits to a shared
  // buffer -- where `eval` on a value that is already available returns in
  // 0.1us (notes/cpp-migration-plan.md, the M5c deficit).
  mx::array c = *array_;
  RETURN_IF_ERROR(Evaluated(c, "settling a buffer"));
  if (!c.flags().row_contiguous ||
      c.data_size() != static_cast<size_t>(c.size())) {
    c = mx::contiguous(c);
    RETURN_IF_ERROR(Evaluated(c, "gathering a buffer's view"));
    // ...and KEEP it.  A buffer whose array is a view (every `jnp.ones` is a
    // broadcast of one element) would otherwise gather afresh on every read,
    // which costs the gather each time and, worse, gives
    // `unsafe_buffer_pointer` a NEW address per call -- where jax reads it as
    // the buffer's identity and asserts on it (`testArrayCopy`, and XLA's
    // no-alias contract generally).  The values are the same values; from
    // PJRT's point of view this buffer always held its own dense storage.
    array_ = c;
  }
  return c;
}

namespace {

// True when `minor_to_major` is the dense row-major order (minor first, so
// descending): the order MLX stores every array in.
bool IsRowMajor(absl::Span<const int64_t> minor_to_major) {
  const size_t rank = minor_to_major.size();
  for (size_t i = 0; i < rank; i++)
    if (minor_to_major[i] != static_cast<int64_t>(rank - 1 - i)) return false;
  return true;
}

}  // namespace

bool MetalBuffer::HasRowMajorLayout() const {
  return !shape_.IsArray() || !shape_.has_layout() ||
         IsRowMajor(shape_.layout().minor_to_major());
}

absl::StatusOr<mx::array> MetalBuffer::Relaid(
    const mx::array& logical, absl::Span<const int64_t> minor_to_major) const {
  const size_t rank = minor_to_major.size();
  if (rank != logical.shape().size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "metaljax: a rank-%d layout for a rank-%d buffer", rank,
        logical.shape().size()));
  }
  // Major-to-minor is the transpose that puts the physical order's major dim
  // first; its row-major storage IS the layout's byte order.
  std::vector<int> perm(rank);
  for (size_t i = 0; i < rank; i++)
    perm[i] = static_cast<int>(minor_to_major[rank - 1 - i]);
  BindThread();
  SubmissionGuard submission = SubmissionLock();
  // `contiguous` short-circuits when the transpose only moves unit dims: the
  // bytes are then already in the layout's order, and sharing them is right.
  mx::array t = mx::contiguous(mx::transpose(logical, perm));
  // A second copy of the value comes into being, so the governor sees it
  // first (the no-panic contract), as CopyToMemorySpace's does -- and again
  // once it is resident (program.h `governed_copy`).
  absl::Status made;
  if (std::optional<std::string> refused = governed_copy(
          static_cast<int64_t>(logical.nbytes()), MemWhere::kCopy,
          [&] { made = Evaluated(t, "relaying a buffer out"); }))
    return absl::ResourceExhaustedError(*refused);
  RETURN_IF_ERROR(made);
  return t;
}

absl::StatusOr<mx::array> MetalBuffer::Unlaid(const mx::array& physical,
                                              bool for_execute) const {
  // `Relaid` transposed by `perm` (physical dim k holds logical dim
  // perm[k] = minor_to_major[rank-1-k]); its inverse puts every logical dim
  // back in place, and `contiguous` makes that dense row-major again -- a
  // pure re-layout, so bits move unchanged.  It short-circuits (shares the
  // physical storage) exactly when `Relaid`'s did: only unit dims moved.
  const absl::Span<const int64_t> m2m = shape_.layout().minor_to_major();
  const size_t rank = m2m.size();
  if (rank != physical.shape().size()) {
    return absl::InternalError(absl::StrFormat(
        "metaljax: a rank-%d layout over a rank-%d physical copy", rank,
        physical.shape().size()));
  }
  std::vector<int> inv(rank);
  for (size_t k = 0; k < rank; k++)
    inv[static_cast<size_t>(m2m[rank - 1 - k])] = static_cast<int>(k);
  BindThread();
  SubmissionGuard submission = SubmissionLock();
  mx::array t = mx::contiguous(mx::transpose(physical, inv));
  absl::Status made;
  // An execute's re-derivation is the execute's (never paced: RunOnce holds
  // the submission lock, and an execute is not slowed under pressure, only
  // refused at the hard line); a host read's or a copy's is a buffer copy.
  if (std::optional<std::string> refused = governed_copy(
          static_cast<int64_t>(physical.nbytes()),
          for_execute ? MemWhere::kExecute : MemWhere::kCopy,
          [&] { made = Evaluated(t, "reading a laid-out buffer back"); }))
    return absl::ResourceExhaustedError(*refused);
  RETURN_IF_ERROR(made);
  return t;
}

absl::StatusOr<mx::array> MetalBuffer::Physical() const {
  if (HasRowMajorLayout()) return Settled();
  {
    // The kept copy once there is one: it is the buffer's physical bytes,
    // and re-deriving the logical value first (`Settled`, once it has been
    // handed out) would be a copy for nothing.
    BindThread();
    SubmissionGuard submission = SubmissionLock();
    if (physical_.has_value() && !deleted_) return *physical_;
  }
  ASSIGN_OR_RETURN(mx::array logical, Settled());   // also the deleted check
  BindThread();
  SubmissionGuard submission = SubmissionLock();
  if (!physical_.has_value()) {
    ASSIGN_OR_RETURN(mx::array p,
                     Relaid(logical, shape_.layout().minor_to_major()));
    physical_ = std::move(p);
  }
  return *physical_;
}

absl::StatusOr<mx::array> MetalBuffer::InOrder(
    absl::Span<const int64_t> minor_to_major) const {
  if (IsRowMajor(minor_to_major)) return Settled();
  {
    // The kept physical copy, when a raw reader already made one.
    BindThread();
    SubmissionGuard submission = SubmissionLock();
    if (physical_.has_value() && !deleted_ && !HasRowMajorLayout() &&
        minor_to_major ==
            absl::MakeConstSpan(shape_.layout().minor_to_major()))
      return *physical_;
  }
  ASSIGN_OR_RETURN(mx::array logical, Settled());   // also the deleted check
  // Otherwise a TRANSIENT relayout, freed when the caller is done with it: a
  // host read (np.asarray of a laid-out array) must not leave a second copy
  // of the value resident for the buffer's whole life -- only the raw-pointer
  // readers need one (Physical).
  return Relaid(logical, minor_to_major);
}

absl::StatusOr<size_t> MetalBuffer::CopyOut(const mx::array& c, void* dst,
                                            size_t dst_size,
                                            size_t src_offset) {
  const size_t src_size = c.nbytes();
  if (src_offset > src_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "metaljax: offset %d beyond buffer of %d bytes", src_offset, src_size));
  }
  const size_t available = src_size - src_offset;
  if (dst_size > available) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "metaljax: asked for %d bytes, buffer has %d", dst_size, available));
  }
  if (dst_size == 0) {
    // MLX 0.32 can hand out null-backed zero-size buffers whose data pointer
    // segfaults on access, so a zero-length read never touches one.
    return size_t{0};
  }
  std::memcpy(dst, c.data<char>() + src_offset, dst_size);
  return dst_size;
}

xla::Future<> MetalBuffer::ToLiteral(xla::MutableLiteralBase* literal) {
  // METALJAX_TIMING=1 (dev-only): a host read is the decode loop's sync
  // point, so its cost belongs in the same per-token report the executes
  // print (metal_executable.cc).
  static const bool timing = [] {
    const char* v = std::getenv("METALJAX_TIMING");
    return v != nullptr && std::string(v) == "1";
  }();
  struct Report {
    bool on;
    int64_t t0;
    size_t bytes;
    ~Report() {
      if (!on) return;
      std::fprintf(stderr, "[metaljax-timing] to_host: bytes=%zu total=%lld us\n",
                   bytes, (timing_now_ns() - t0) / 1000);
      std::fflush(stderr);
    }
  } report{timing, timing ? timing_now_ns() : 0,
           literal->shape().IsArray() ? static_cast<size_t>(literal->size_bytes()) : size_t{0}};
  if (!literal->shape().IsArray()) {
    return xla::Future<>(absl::UnimplementedError(
        "metaljax: only array-shaped literals are supported."));
  }
  std::optional<WireType> wire = WireTypeOf(shape_.element_type());
  if (!wire.has_value()) {
    return xla::Future<>(absl::UnimplementedError(absl::StrCat(
        "metaljax: no host transfer for ",
        xla::PrimitiveType_Name(shape_.element_type()))));
  }
  const size_t dst_size = literal->size_bytes();
  // The transfer respects the LITERAL's layout (PJRT's contract): jax gives a
  // host array the buffer's own layout (py_array.cc HostShapeForArray, which
  // turns it into numpy byte strides), and the C API hands a literal the
  // device layout when the caller names none.  Row-major is the logical
  // array as it stands; any other order is the value relaid into it, so
  // every element loop below reads a dense array in the literal's order.
  // A literal with no layout at all reads as row-major.
  const xla::Layout literal_layout =
      literal->shape().has_layout()
          ? literal->shape().layout()
          : xla::LayoutUtil::GetDefaultLayoutForShape(literal->shape());
  const absl::Span<const int64_t> order = literal_layout.minor_to_major();
  if (order.size() != literal->shape().dimensions().size() ||
      !literal_layout.tiles().empty()) {
    return xla::Future<>(absl::InvalidArgumentError(
        "metaljax: host literals must have a dense layout of their own rank."));
  }
  if (wire->emulated >= 0) {
    // An emulated grid: the device holds VALUES in a wider dtype, so the wire
    // byte has to be re-encoded per element.  Rounding is RNE and overflow is
    // the format's own rule (an infinity, a NaN, or saturation), which is what
    // llvm::APFloat implements and what ml_dtypes -- the reference the CPU
    // backend's answers come from -- implements too.
    absl::StatusOr<mx::array> settled = InOrder(order);
    if (!settled.ok()) return xla::Future<>(settled.status());
    const int64_t n = settled->size();
    if (dst_size != static_cast<size_t>(n)) {
      return xla::Future<>(absl::InvalidArgumentError(absl::StrFormat(
          "metaljax: literal wants %d bytes, the buffer holds %d elements",
          dst_size, n)));
    }
    auto* out = static_cast<uint8_t*>(literal->untyped_data());
    const mx::Dtype dt = settled->dtype();
    const std::vector<uint8_t>* table =
        dt == mx::float16 ? EmulatedEncodeHalfTable(wire->emulated) : nullptr;
    if (table != nullptr) {
      // A float grid in float16 storage: the plugin's one encode table
      // (metal_dtypes.h), which a device-side bitcast_convert reads too --
      // the same value, the same NaN payload, the same byte.
      const uint16_t* bits = settled->data<uint16_t>();
      for (int64_t i = 0; i < n; i++) out[i] = (*table)[bits[i]];
      return xla::Future<>(absl::OkStatus());
    }
    // Otherwise the storage is an integer grid's int8/uint8, or f8E8M0FNU's
    // float32 -- each read as itself; anything else would be a broken
    // storage invariant, and reading it as one of these would overrun.
    if (dt != mx::int8 && dt != mx::uint8 && dt != mx::float32) {
      return xla::Future<>(absl::InternalError(absl::StrCat(
          "metaljax: an emulated buffer in an unexpected storage dtype (",
          xla::PrimitiveType_Name(shape_.element_type()), ")")));
    }
    for (int64_t i = 0; i < n; i++) {
      float v;
      if (dt == mx::int8) {
        v = static_cast<float>(settled->data<int8_t>()[i]);
      } else if (dt == mx::uint8) {
        v = static_cast<float>(settled->data<uint8_t>()[i]);
      } else {
        v = settled->data<float>()[i];
      }
      out[i] = EmulatedEncode(wire->emulated, v);
    }
    return xla::Future<>(absl::OkStatus());
  }
  if (!wire->widen) {
    absl::StatusOr<mx::array> src = InOrder(order);
    if (!src.ok()) return xla::Future<>(src.status());
    absl::StatusOr<size_t> copied =
        CopyOut(*src, literal->untyped_data(), dst_size, /*src_offset=*/0);
    if (!copied.ok()) return xla::Future<>(copied.status());
    return xla::Future<>(absl::OkStatus());
  }
  // f64/c128: the device holds f32/c64, so widen on the way out.  Same
  // float->double conversion numpy's astype would do.
  absl::StatusOr<mx::array> settled = InOrder(order);
  if (!settled.ok()) return xla::Future<>(settled.status());
  const int64_t scalars = settled->size() * wire->lanes;
  if (dst_size != static_cast<size_t>(scalars) * sizeof(double)) {
    return xla::Future<>(absl::InvalidArgumentError(absl::StrFormat(
        "metaljax: literal wants %d bytes, the buffer widens to %d", dst_size,
        static_cast<size_t>(scalars) * sizeof(double))));
  }
  if (scalars != 0) {
    const float* narrow = settled->data<float>();
    auto* wide = static_cast<double*>(literal->untyped_data());
    for (int64_t i = 0; i < scalars; i++) wide[i] = narrow[i];
  }
  return xla::Future<>(absl::OkStatus());
}

xla::Future<> MetalBuffer::LazyToLiteral(
    absl::AnyInvocable<xla::Future<xla::MutableLiteralBase*>() &&> generator) {
  // The contents are already materialised, so there is nothing to defer.
  xla::Future<xla::MutableLiteralBase*> future = std::move(generator)();
  const absl::StatusOr<xla::MutableLiteralBase*>& literal = future.Await();
  if (!literal.ok()) {
    return xla::Future<>(literal.status());
  }
  return ToLiteral(*literal);
}

absl::StatusOr<size_t> MetalBuffer::GetOnDeviceSizeInBytes() const {
  if (deleted_ || !array_.has_value()) {
    return absl::FailedPreconditionError("metaljax: buffer has been deleted.");
  }
  // The WIRE size, which is what the Stage 1 plugin reports too: for a widened
  // dtype the device really does hold less, but a caller sizing a host
  // transfer from this number would come up short.
  return static_cast<size_t>(xla::ShapeUtil::ByteSizeOf(shape_));
}

xla::Future<> MetalBuffer::CopyRawToHost(void* dst, int64_t offset,
                                         int64_t transfer_size) {
  if (offset < 0 || transfer_size < 0) {
    return xla::Future<>(
        absl::InvalidArgumentError("metaljax: negative offset/size."));
  }
  std::optional<WireType> wire = WireTypeOf(shape_.element_type());
  if (wire.has_value() && (wire->widen || wire->emulated >= 0)) {
    // A raw copy would hand out the STORAGE under the wire's shape: f32 under
    // an f64 one, or a float16 grid value under a one-byte f8 one.  ToLiteral
    // is the path that converts; this one declines.
    return xla::Future<>(absl::UnimplementedError(
        "metaljax: raw host copies of f64/c128 or emulated sub-byte buffers "
        "are not supported (their device storage is not the wire's bits)."));
  }
  // RAW: the bytes as they sit in the buffer's own layout.  Through InOrder,
  // not Physical: a raw copy needs those bytes for the length of this call
  // only, so it reuses the kept copy when the external reference already
  // made one and is a TRANSIENT relayout otherwise -- only a pointer reader
  // needs storage that outlives the call.
  absl::StatusOr<mx::array> physical =
      HasRowMajorLayout() ? Settled()
                          : InOrder(shape_.layout().minor_to_major());
  if (!physical.ok()) return xla::Future<>(physical.status());
  absl::StatusOr<size_t> copied =
      CopyOut(*physical, dst, static_cast<size_t>(transfer_size),
              static_cast<size_t>(offset));
  if (!copied.ok()) {
    return xla::Future<>(copied.status());
  }
  return xla::Future<>(absl::OkStatus());
}

void MetalBuffer::Delete() {
  array_.reset();
  physical_.reset();
  physical_out_ = false;
  donating_ = false;
  deleted_ = true;
}

xla::Future<> MetalBuffer::GetReadyFuture() {
  if (deleted_) {
    return xla::Future<>(
        absl::FailedPreconditionError("metaljax: buffer has been deleted."));
  }
  return xla::Future<>(absl::OkStatus());
}

namespace {

// A hold on the array's unified-memory storage.  Keeping the mx::array by
// value is the hold: MLX frees a buffer when the last handle on it dies, so
// while this object lives the pointer stays valid.
//
// An EMPTY array has no storage to point at (MLX may back it with nothing at
// all), and it used to report null -- every empty buffer one address, where
// XLA:CPU gives each its own (distinct, non-null: logs/jax0120/noalias/
// empty.log), and jax reads `unsafe_buffer_pointer` as a buffer's identity.
// So it reports `empty_address` instead: the owning MetalBuffer's own
// address, which is distinct for every live buffer, stable for the buffer's
// life, and costs nothing -- no allocation, no Metal buffer (the ~499k
// live-buffer cap).  Zero bytes are ever addressed through it.
class MetalExternalReference final : public xla::PjRtBuffer::ExternalReference {
 public:
  MetalExternalReference(mx::array array, const void* empty_address)
      : array_(std::move(array)) {
    data_ptr_ = array_.size() == 0 ? const_cast<void*>(empty_address)
                                   : static_cast<void*>(array_.data<char>());
  }
  ~MetalExternalReference() override = default;

 private:
  mx::array array_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer::ExternalReference>>
MetalBuffer::AcquireExternalReference() {
  // Settled first: an unevaluated array has no storage to point at, and this
  // is what jax reads through `unsafe_buffer_pointer` to check XLA's no-alias
  // contract -- two buffers that share storage must come back equal here, and
  // two that do not must not.  PHYSICAL, because the reader interprets these
  // bytes through the buffer's layout: for a non-row-major buffer that is the
  // kept relayout, one per buffer, alive as long as the buffer (the pointer
  // must stay valid and stable after this call returns).
  ASSIGN_OR_RETURN(mx::array settled, Physical());
  // ...and from now on those bytes are the value: a raw writer writes there,
  // and on XLA:CPU every later read sees what it wrote.  So a laid-out
  // buffer's later reads re-derive the logical array from them (`Settled`).
  // A row-major buffer needs nothing: its pointer is the logical storage.
  if (!HasRowMajorLayout()) {
    BindThread();
    SubmissionGuard submission = SubmissionLock();
    physical_out_ = true;
  }
  return std::make_unique<MetalExternalReference>(std::move(settled), this);
}

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer::ExternalReference>>
MetalBuffer::ReleaseDeviceMemoryOwnership(
    bool wait_for_operations_to_complete) {
  return absl::UnimplementedError(
      "metaljax: device memory ownership transfer is not supported yet.");
}

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> MetalBuffer::CopyToMemorySpace(
    xla::PjRtMemorySpace* dst_memory_space) {
  // A REAL copy, always: new storage holding the same bits.  Unified memory
  // means no space is ever crossed physically (the client's two spaces,
  // "device" and "pinned_host", name one pool: metal_client.h), but this is
  // the call that makes a buffer of its own, and nothing in it says when
  // sharing would do.  What reaches it (jaxlib's IFRT, pjrt_array.cc
  // `CopySinglePjRtBuffer`, through the C API's PJRT_Buffer_CopyToMemory,
  // which carries no copy semantics):
  //   * the SAME space only for ArrayCopySemantics::kAlwaysCopy --
  //     `jax.device_put(x, may_alias=False)`, with or without a device or a
  //     sharding.  Its whole promise is a buffer that shares nothing with
  //     `x`; IFRT answers kReuseInput and kDonateInput there itself, with
  //     the source's own buffer, and never calls this.
  //   * the OTHER space (device <-> pinned_host) for every semantics: the
  //     default device_put, may_alias=False -- and donate=True, which IFRT
  //     then refuses as Unimplemented after this returns ("Donation across
  //     different memory kinds"), dropping the copy.  So no donating
  //     device_put ever ends here with its source freed.
  // XLA:CPU makes a fresh buffer on every one of these routes (measured
  // against jax 0.12.0.1, logs/jax0120/noalias/consequences-cpu.log), so
  // a handle on the source's storage is the wrong answer, not a fast one:
  // it handed `unsafe_buffer_pointer` the source's address for a buffer
  // jax holds as distinct, let a donated identity return a live,
  // NON-donated argument's storage, and let a raw-pointer writer of the
  // copy change the source.
  //
  // `mx::copy` is NOT a copy: MLX evaluates it as `copy_shared_buffer`
  // (backend/common/common.cpp `Copy::eval`), and `contiguous`/`astype`
  // short-circuit the same way on an array that is already dense and of the
  // dtype.  `fresh_copy` (runtime/dtypes.cc) is a select between two
  // handles on the value, on unsigned-integer views of a float's bits: the
  // select's two operands are one array, so it can never donate either one
  // (MLX donates an input only when it holds the input's ONLY reference)
  // and always writes a new buffer, and an integer select moves bits --
  // -0, NaN signs and payloads, signalling NaNs, the wide storage of an
  // emulated grid and of a sub-byte int survive it.  Settled() is the
  // LOGICAL value, so a laid-out buffer's copy relays its own physical bytes
  // when a pointer reader first asks (Physical), never sharing the source's.
  if (dst_memory_space != nullptr && dst_memory_space->client() != client_) {
    return absl::UnimplementedError(
        "metaljax: copies to another client's memory space are not "
        "supported.");
  }
  ASSIGN_OR_RETURN(mx::array settled, Settled());
  std::optional<mx::array> fresh;
  {
    BindThread();
    SubmissionGuard submission = SubmissionLock();
    // The governor gates this bulk path too (the no-panic contract): a loop
    // of `device_put(x, may_alias=False)` moves a model's worth of bytes, and
    // the gate has to be BEFORE the eval that makes them resident.  INSIDE
    // the submission lock, like every other call site: past a hard line the
    // governor settles the device, which commits and waits on this thread's
    // MLX stream -- a stream another thread may be encoding into unless the
    // lock keeps it out (runtime/memory.cc `reclaim_hard`).
    // ...and once the copy is resident (evaluated: honestly ready, like
    // every buffer this plugin hands out), the governor is told so
    // (program.h `governed_copy`).  The copy really allocates, so what MLX
    // throws -- Metal's live-buffer limit, an allocation it could not make,
    // in the eval or already in building the select (its condition is a
    // one-element buffer) -- becomes a status here (`Attempted`) instead of
    // an exception crossing the C API.
    absl::Status made;
    if (std::optional<std::string> refused = governed_copy(
            static_cast<int64_t>(settled.nbytes()), MemWhere::kCopy, [&] {
              made = Attempted("copying a buffer", [&] {
                fresh = fresh_copy(settled);
                fresh->eval();
              });
            }))
      return absl::ResourceExhaustedError(*refused);
    RETURN_IF_ERROR(made);
    // The second bulk-ingest entry: a loop of `device_put(x, may_alias=False)`
    // moves as many bytes as one of BufferFromHostBuffer, and unlike that one
    // it allocates through MLX -- so its garbage really does land in the
    // buffer cache the ingest cadence clears (runtime.cc `ingest_account`).
    ingest_account(static_cast<int64_t>(fresh->nbytes()));
  }
  return std::make_unique<MetalBuffer>(
      client_,
      dst_memory_space != nullptr ? dst_memory_space : memory_space_, device_,
      shape_, *std::move(fresh));
}

void MetalBuffer::CopyToRemoteDevice(
    xla::Future<std::string> serialized_descriptor, RemoteSendCallback on_done) {
  std::move(on_done)(
      absl::UnimplementedError("metaljax: remote sends are not supported."),
      /*sends_were_enqueued=*/false);
}

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> MetalBuffer::Bitcast(
    xla::PrimitiveType element_type, absl::Span<const int64_t> dims,
    const xla::Layout* device_layout) {
  return absl::UnimplementedError(
      "metaljax: buffer bitcast is not supported yet.");
}

}  // namespace metaljax
