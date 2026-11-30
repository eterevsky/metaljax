/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

A PjRtLoadedExecutable that IS a lowered tape: `Execute` unwraps the argument
buffers into mlx arrays, replays the `metaljax::Program` the compile built, and
wraps the results back up.

The pairing of the two classes below is not decoration, it is what makes the
metadata answerable.  `PjRtLoadedExecutable` is not a `PjRtExecutable`: it owns
one, and the C-API wrapper asks THAT object for the output types and dimensions
it hands jax.  XLA's default answer derives them from `GetHloModules`, which a
plugin holding a tape instead of an HLO module cannot give -- and the default
forwarder would bounce the question back to the loaded executable, so
overriding it there is both a recursion and an answer nobody asks for.  So
`MetalExecutable` is a real `PjRtExecutable` that answers from the MLIR
function's own signature, recorded at compile time, and `GetExecutable()`
returns it.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_EXECUTABLE_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_EXECUTABLE_H_

#include <cstdint>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "metal/metal_lowering.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/service/device_assignment.h"
#include "xla/shape.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace metaljax {

class MetalExecutable final : public xla::PjRtExecutable {
 public:
  MetalExecutable(std::shared_ptr<const LoweredProgram> lowered,
                  xla::CompileOptions options, std::string name)
      : lowered_(std::move(lowered)),
        options_(std::move(options)),
        name_(std::move(name)) {}

  int num_replicas() const override { return 1; }
  int num_partitions() const override { return 1; }
  int64_t SizeOfGeneratedCodeInBytes() const override { return -1; }
  absl::string_view name() const override { return name_; }

  // PJRT's `OptimizedProgram`, which jax turns into `compiled.as_text()`.
  //
  // What comes back is the program this executable RUNS, expressed as HLO:
  // the StableHLO the compile was handed, converted.  It is not optimized,
  // because nothing here optimizes at the HLO level -- the recognizers and the
  // compile decisions work on the tape, below this representation -- and
  // saying so by handing back the real program beats answering nothing at all
  // (jax turns a refusal into `None`, and every caller that greps the text
  // then fails on a `NoneType`).  A test that asserts XLA's own pipeline ran
  // (an early-inlined call, a DCE'd dead add) still fails, and correctly so.
  //
  // Converted on demand and cached: the conversion costs more than any caller
  // of a debugging surface should pay per compile, and a module using
  // something the HLO exporter cannot spell must degrade to `None` rather than
  // failing a compile that is otherwise fine -- hence UNIMPLEMENTED, which is
  // the code jax's `as_text` catches.  A float6 constant is such a something,
  // except that XLA's exporter answers it by killing the process (SIGSEGV or
  // LOG(FATAL)), so the module is checked, after XLA's own pre-export passes,
  // before the exporter reads it (metal_executable.cc
  // ExportCheckedHloModule).
  absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>> GetHloModules()
      const override;

  // Answered from the function signature rather than from an HloModule, which
  // is the whole reason this class exists.
  absl::StatusOr<std::vector<xla::Shape>> GetOutputShapes() const override;
  absl::StatusOr<std::vector<std::vector<xla::PrimitiveType>>>
  GetOutputElementTypes() const override;
  absl::StatusOr<std::vector<std::vector<xla::DimensionVector>>>
  GetOutputDimensions() const override;
  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetParameterLayouts() const override;
  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetOutputLayouts() const override;

  // No SPMD shardings: one device, and the HLO view above has none either
  // (the converter sets no spmd_*_sharding).  Answered here -- and through
  // the C API's Shardings extension (metal_c_pjrt.cc) -- rather than by the
  // default, which derives it from GetHloModules: jaxlib asks at EVERY
  // compile, so the default made every compile pay a full StableHLO -> HLO
  // conversion of the program for an answer that is always "none".
  std::optional<std::vector<xla::OpSharding>> GetParameterShardings()
      const override {
    return std::nullopt;
  }
  std::optional<std::vector<xla::OpSharding>> GetOutputShardings()
      const override {
    return std::nullopt;
  }

  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const override;
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override;

  absl::StatusOr<struct xla::CompileOptions> GetCompileOptions()
      const override {
    return options_;
  }

  // What this executable knows about its own cost.  Deliberately NOT XLA's
  // property names: there is no cost model here and no flop count to give, so
  // the answer is the tape's own facts (jax documents the structure as
  // arbitrary and passes it straight through to whoever asked).
  absl::StatusOr<absl::flat_hash_map<std::string, xla::PjRtValueType>>
  GetCostAnalysis() const override;

 private:
  std::shared_ptr<const LoweredProgram> lowered_;
  xla::CompileOptions options_;
  std::string name_;
  mutable std::mutex hlo_mu_;
  mutable std::shared_ptr<xla::HloModule> hlo_;
};

class MetalLoadedExecutable final : public xla::PjRtLoadedExecutable {
 public:
  MetalLoadedExecutable(xla::PjRtClient* client, xla::PjRtDevice* device,
                        xla::PjRtMemorySpace* memory_space,
                        LoweredProgram lowered, xla::CompileOptions options,
                        std::string name);

  xla::PjRtClient* client() const override { return client_; }
  xla::PjRtExecutable* GetExecutable() const override {
    return executable_.get();
  }
  const xla::DeviceAssignment& device_assignment() const override {
    return device_assignment_;
  }
  // XLA 97b8433b (jax 0.12.1) made this StatusOr<Span> with a default
  // Unimplemented body; we keep answering it (one replica, one partition).
  absl::StatusOr<absl::Span<const LogicalDeviceIds>>
  addressable_device_logical_ids() const override {
    return absl::Span<const LogicalDeviceIds>(logical_ids_);
  }
  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return devices_;
  }

  absl::StatusOr<std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>>
  Execute(absl::Span<const std::vector<xla::PjRtBuffer*>> argument_handles,
          const xla::ExecuteOptions& options,
          std::optional<std::vector<xla::Future<>>>& returned_futures)
      const override;

  absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>> ExecuteSharded(
      absl::Span<xla::PjRtBuffer* const> argument_handles,
      xla::PjRtDevice* device, const xla::ExecuteOptions& options,
      std::optional<xla::Future<>>& returned_future,
      bool fill_future) const override;

  absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>> ExecutePortable(
      absl::Span<xla::PjRtBuffer* const> argument_handles,
      xla::PjRtDevice* device, const xla::ExecuteOptions& options,
      std::optional<xla::Future<>>& returned_future,
      bool fill_future) const override;

  void Delete() override { deleted_ = true; }
  bool IsDeleted() const override { return deleted_; }

 private:
  // One replay: check the arguments against what the tape expects, run it,
  // settle the outputs, wrap them and collect the donated inputs.  Everything
  // Execute* does.
  absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>> RunOnce(
      absl::Span<xla::PjRtBuffer* const> argument_handles,
      const xla::ExecuteOptions& options) const;

  // The tape this call runs: the fused one when the recognizers claimed
  // anything, the plain one otherwise (P17).  Packing needs concrete buffers,
  // so the fused tape is built at the FIRST call and kept -- and rebuilt when
  // a later call hands over different weights, up to a bound past which
  // repacking costs more than the chain it replaces (Stage 1 qmm.py
  // `_MAX_REPACKS`).
  std::shared_ptr<const LoweredProgram> Tape(
      const std::vector<mlx::core::array>& inputs) const;

  // How many times the packs have been rebuilt, and whether to stop trying.
  static constexpr int kMaxRepacks = 8;
  // ...and, separately, how many times ONLY the projection packs' weights
  // (B6) changed: past this the tape is re-lowered without them and keeps
  // every other recognizer, instead of retiring the whole fused tape for a
  // family whose pack is a copy of arguments that were fresh anyway.
  static constexpr int kMaxProjRepacks = 2;

  xla::PjRtClient* client_;
  xla::PjRtDevice* device_;
  xla::PjRtMemorySpace* memory_space_;
  xla::PjRtMemorySpace* host_memory_space_;
  std::shared_ptr<const LoweredProgram> lowered_;
  std::string name_;
  std::unique_ptr<MetalExecutable> executable_;
  xla::DeviceAssignment device_assignment_;
  std::vector<LogicalDeviceIds> logical_ids_;
  std::vector<xla::PjRtDevice*> devices_;
  bool deleted_ = false;
  // The recognizers' tape and the state of the one attempt to build it.
  // Held across the pack wave, under the submission lock; never across a
  // point that yields that lock, and waited for with it yielded (`Tape`).
  mutable std::mutex fuse_mu_;
  mutable std::shared_ptr<const LoweredProgram> fused_;
  mutable bool fuse_done_ = false;   // tried and got nothing: do not retry
  mutable int repacks_ = 0;
  mutable int proj_repacks_ = 0;
  mutable bool proj_off_ = false;    // re-lowered without projection packs
};

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_EXECUTABLE_H_
