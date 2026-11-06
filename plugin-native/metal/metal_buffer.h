/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

A PjRtBuffer backed by an mlx::core::array living in Apple unified memory.

The element types are M1's table (native/metaljax_native.cc), rule for rule:
bf16 is its own bits in both directions, and f64/c128 pass through STORED as
f32/c64 and are widened back on egress.  Anything else is rejected with
Unimplemented rather than silently mis-transferred.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_BUFFER_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_BUFFER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "mlx/array.h"
#include "xla/future.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace metaljax {

class MetalBuffer final : public xla::PjRtBuffer {
 public:
  MetalBuffer(xla::PjRtClient* client, xla::PjRtMemorySpace* memory_space,
              xla::PjRtDevice* device, xla::Shape shape,
              mlx::core::array array);

  const xla::Shape& on_device_shape() const override { return shape_; }
  xla::PjRtMemorySpace* memory_space() const override { return memory_space_; }
  xla::PjRtDevice* device() const override { return device_; }
  xla::PjRtClient* client() const override { return client_; }

  absl::StatusOr<std::unique_ptr<ExternalReference>> AcquireExternalReference()
      override;

  xla::Future<> ToLiteral(xla::MutableLiteralBase* literal) override;
  xla::Future<> LazyToLiteral(
      absl::AnyInvocable<xla::Future<xla::MutableLiteralBase*>() &&> generator)
      override;

  absl::StatusOr<size_t> GetOnDeviceSizeInBytes() const override;

  xla::Future<> CopyRawToHost(void* dst, int64_t offset,
                              int64_t transfer_size) override;

  void Delete() override;
  bool IsDeleted() const override { return deleted_; }

  absl::StatusOr<std::unique_ptr<ExternalReference>>
  ReleaseDeviceMemoryOwnership(bool wait_for_operations_to_complete) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyToMemorySpace(
      xla::PjRtMemorySpace* dst_memory_space) override;

  void CopyToRemoteDevice(xla::Future<std::string> serialized_descriptor,
                          RemoteSendCallback on_done) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> Bitcast(
      xla::PrimitiveType element_type, absl::Span<const int64_t> dims,
      const xla::Layout* device_layout) override;

  // The array is materialised (mlx::core::eval) before the buffer is handed
  // out, so it is genuinely ready at construction time.
  xla::Future<> GetReadyFuture() override;

  // The device array, for an executable assembling a replay's inputs.  Empty
  // once the buffer has been deleted.  For a buffer whose physical bytes were
  // handed to a pointer reader (`physical_out`) call `Logical` first: it
  // re-derives this from those bytes.
  const std::optional<mlx::core::array>& array() const { return array_; }

  // True once `unsafe_buffer_pointer` (AcquireExternalReference) has handed
  // out the kept PHYSICAL copy of a non-row-major buffer.  Its bytes are the
  // buffer's value from then on -- a raw-pointer writer writes there, and
  // XLA:CPU's later reads see the write -- so every read of the logical
  // value re-derives it from them (`Settled`).  Never set on a row-major
  // buffer, whose pointer IS the logical array's storage.
  bool physical_out() const { return physical_out_; }

  // An execute that DONATES this buffer is running (metal_executable.cc
  // RunOnce): set at its entry, until it deletes the buffer -- or fails, and
  // the buffer is the caller's again.  XLA hands a donated buffer over at the
  // CALL (XLA:CPU has deleted it by then: "Array has been deleted"), but this
  // plugin deletes it only after the run, and a run paused in a host callback
  // has yielded the submission lock: a second execute donating the same
  // buffer meanwhile would put both runs' outputs on its bytes.  So that
  // second donation is refused.  Set and read under the submission lock.
  bool donation_in_flight() const { return donating_; }
  void set_donation_in_flight(bool on) const { donating_ = on; }

  // The logical value (dense row-major), settled -- and, once
  // `physical_out`, re-derived from the physical bytes and kept as `array()`.
  // For an EXECUTE (RunOnce): the re-derivation is admitted as part of the
  // execute, never paced, where a host read's or a copy's (`Settled`) is a
  // buffer copy, paced under memory pressure like a transfer.
  absl::StatusOr<mlx::core::array> Logical() const {
    return Settled(/*for_execute=*/true);
  }

  // Unified memory is host-visible, but the buffer is device-resident from
  // PJRT's point of view: reporting true would let jax bypass transfers and
  // read MLX's storage directly.
  bool IsOnCpu() const override { return false; }

 private:
  // The array settled and, if its layout needs it, gathered into contiguous
  // storage.  Reading `row_contiguous` and `data_size` only AFTER the eval is
  // deliberate: that is when MLX sets them, and the short-buffer read the
  // size check guards is a real class of bug (CLAUDE.md item 20).
  //
  // This is the LOGICAL value, dense row-major, whatever layout the buffer
  // reports: it is what an execute reads (`array()`), and every buffer this
  // plugin hands out keeps that invariant (metal_executable.cc RunOnce).
  // `for_execute` names who admits a re-derivation (`Logical`).
  absl::StatusOr<mlx::core::array> Settled(bool for_execute = false) const;

  // True when the buffer's layout (`shape_`) is the dense row-major order
  // MLX stores everything in -- every buffer but one a caller asked to be laid
  // out otherwise (`mhlo.layout_mode`, BufferFromHostBuffer's device_layout).
  bool HasRowMajorLayout() const;

  // The buffer's PHYSICAL bytes for a POINTER reader: what
  // `unsafe_buffer_pointer` (AcquireExternalReference) exposes.  Settled()
  // for a row-major buffer; for any other layout, the logical value relaid
  // into that order (dense row-major over the permuted dims) and KEPT, for
  // the reason Settled keeps a gather: one physical storage per buffer, so
  // its address is the buffer's identity and stays valid after the call.
  // Host reads and raw copies go through InOrder instead, which reuses this
  // copy only if a pointer reader already made it.
  absl::StatusOr<mlx::core::array> Physical() const;

  // The value as a dense array in the physical order `minor_to_major` names
  // (a host literal's layout): the logical array for row-major, the kept
  // Physical() copy when one exists and the order is the buffer's own, a
  // transient relayout otherwise (never kept: see the .cc).
  absl::StatusOr<mlx::core::array> InOrder(
      absl::Span<const int64_t> minor_to_major) const;

  // `logical` (dense row-major) transposed into `minor_to_major`'s physical
  // order and made contiguous.  Governor-gated: it allocates a second copy.
  absl::StatusOr<mlx::core::array> Relaid(
      const mlx::core::array& logical,
      absl::Span<const int64_t> minor_to_major) const;

  // ...and back: the kept physical copy (in the buffer's own layout) as the
  // dense row-major logical value.  Governor-gated like `Relaid` -- as a
  // buffer copy, or as part of an execute (`for_execute`).
  absl::StatusOr<mlx::core::array> Unlaid(const mlx::core::array& physical,
                                          bool for_execute) const;

  // `dst_size` bytes of the dense array `c` from `src_offset` on.  Wire
  // format, so a widened dtype (f64/c128) is not readable this way.
  static absl::StatusOr<size_t> CopyOut(const mlx::core::array& c, void* dst,
                                        size_t dst_size, size_t src_offset);

  xla::PjRtClient* client_;
  xla::PjRtMemorySpace* memory_space_;
  xla::PjRtDevice* device_;
  // Logical dims plus the layout PJRT sees (`on_device_shape`, and through it
  // `layout()`): dense row-major unless the caller asked for another order.
  xla::Shape shape_;
  // Mutable because `Settled` may replace a VIEW with the dense array it
  // gathered -- the value unchanged, only which storage holds it -- and,
  // once `physical_out_`, with the value re-derived from the physical bytes,
  // which a raw-pointer writer may have CHANGED.  Every path that reaches it
  // holds the submission lock.
  mutable std::optional<mlx::core::array> array_;
  // The physical-order copy `Physical` keeps for a non-row-major layout.
  // Empty until someone asks for bytes in that order; same lock.
  mutable std::optional<mlx::core::array> physical_;
  // `physical_`'s address has been handed out (`physical_out`).  Same lock.
  mutable bool physical_out_ = false;
  // `donation_in_flight`.  Same lock (Delete clears it unlocked, as array_).
  mutable bool donating_ = false;
  bool deleted_ = false;
};

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_BUFFER_H_
