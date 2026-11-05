/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_executable.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "metal/metal_buffer.h"
#include "metal/metal_names.h"
#include "metal/metal_recognize.h"
#include "metal/metal_stream.h"
#include "mhlo/transforms/passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlx/mlx.h"
#include "program.h"
#include "stablehlo/transforms/Passes.h"
#include "stablehlo/transforms/optimization/Passes.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/translate/mhlo_to_hlo/module_attributes_exporter.h"
#include "xla/hlo/translate/stablehlo.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/mlir_hlo/stablehlo_ext/transforms/passes.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/utils.h"
#include "xla/primitive_util.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace metaljax {

namespace {

namespace mx = mlx::core;

bool SameShape(const mx::array& a, const ValueSpec& spec) {
  if (a.shape().size() != spec.dims.size()) return false;
  for (size_t i = 0; i < spec.dims.size(); i++)
    if (static_cast<int64_t>(a.shape()[i]) != spec.dims[i]) return false;
  return true;
}

std::string ShapeString(const mx::array& a) {
  std::string s = "[";
  for (size_t i = 0; i < a.shape().size(); i++)
    absl::StrAppend(&s, i ? "," : "", a.shape()[i]);
  return absl::StrCat(s, "]");
}

// METALJAX_DEBUG=1 reports what one execute spent of the runtime's cadences.
// The counters are the executor's own (native/program.h `g_stats`), so this
// is the only window a process with no interpreter in it has on them -- and
// the loop counters are what say the flush discipline a long loop depends on
// really engaged.  Process-wide and unsynchronized, like the counters
// themselves: with two executes in flight the delta below attributes some of
// the other one's work, which is a diagnostic's business and not a run's.
const bool kDebug = [] {
  const char* v = std::getenv("METALJAX_DEBUG");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_TIMING=1 (dev-only diagnosis): per-execute phase report on
// stderr -- where one PJRT execute's wall time went, split into argument
// wrap, tape selection, the tape walk (itself split into graph building vs
// blocking at sync points, via the g_stats wait counters), the final eval,
// the contiguity fixups and the result wrap.  The decode-floor probe this
// was built for is notes/row10 phase 2.
const bool kTiming = [] {
  const char* v = std::getenv("METALJAX_TIMING");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_VERIFY_COMPILE=1 compares the two paths; =dump also prints the
// arguments and both answers of whatever diverged.
const char* const kVerifyCompileEnv = std::getenv("METALJAX_VERIFY_COMPILE");
const bool kVerifyCompile = kVerifyCompileEnv != nullptr;
const bool kVerifyDump =
    kVerifyCompile && std::string(kVerifyCompileEnv) == "dump";

std::string StatsDelta(const Stats& before, const Stats& after) {
  return absl::StrFormat(
      // `trim` is how many hard flushes trimmed MLX's pool back to
      // `METALJAX_FLUSH_CLEAR_MB` -- the excess only, where this used to
      // read `clear` and dump the whole pool (P25).
      "flushes=%d(+trim %d) loop_flushes=%d(+clear %d) ingest=%dMB(+clear %d) "
      "limit_retries=%d "
      "serial_loops=%d pipelined_loops=%d pipelined_steps=%d"
      "(+ahead %d, declined %d) "
      "compiles=%d compiled_calls=%d unrolls=%d drops=%d/%d "
      "spec=%d/%d(+folds %d, declined %d)",
      after.flushes - before.flushes,
      after.cache_trims - before.cache_trims,
      after.loop_flushes - before.loop_flushes,
      after.loop_clears - before.loop_clears,
      // Not this execute's work -- transfers happen BETWEEN executes -- but
      // the delta says how much a load moved since the last program ran,
      // which is the only place a flight log can read it.
      (after.ingest_bytes - before.ingest_bytes) >> 20,
      after.ingest_clears - before.ingest_clears,
      after.limit_retries - before.limit_retries,
      after.serial_loops - before.serial_loops,
      after.pipelined_loops - before.pipelined_loops,
      after.pipelined_steps - before.pipelined_steps,
      // B4: how many of those steps were submitted before the previous
      // condition was read, and how many the governor (or a failed
      // submission) held back.
      after.ahead_steps - before.ahead_steps,
      after.ahead_declines - before.ahead_declines,
      // P5: the compiled path is otherwise invisible in a process with no
      // interpreter -- `compiles` counts traces BUILT, `compiled_calls`
      // replays (main, a while body, one chunk), and `drops` the two ways a
      // compiled path retires (compile_drops / chunk_drops).
      after.compiles - before.compiles,
      after.compiled_calls - before.compiled_calls,
      after.unrolls - before.unrolls,
      after.compile_drops - before.compile_drops,
      after.chunk_drops - before.chunk_drops,
      // P49 (METALJAX_LOOP_SPECIALIZE=1): position-specialized body traces
      // BUILT, replays of one, dynamic slice/update starts they resolved on
      // the host, and loops that asked and were declined.
      after.spec_variants - before.spec_variants,
      after.spec_calls - before.spec_calls,
      after.spec_folds - before.spec_folds,
      after.spec_declines - before.spec_declines);
}

}  // namespace

MetalLoadedExecutable::MetalLoadedExecutable(
    xla::PjRtClient* client, xla::PjRtDevice* device,
    xla::PjRtMemorySpace* memory_space, LoweredProgram lowered,
    xla::CompileOptions options, std::string name)
    : client_(client),
      device_(device),
      memory_space_(memory_space),
      lowered_(std::make_shared<const LoweredProgram>(std::move(lowered))),
      name_(std::move(name)),
      executable_(std::make_unique<MetalExecutable>(lowered_,
                                                    std::move(options), name_)),
      device_assignment_(/*replica_count=*/1, /*computation_count=*/1) {
  // The space a result annotated `mhlo.memory_kind = "pinned_host"` is handed
  // back on.  Same unified pool as `memory_space_`, so this is which SPACE the
  // buffer names and nothing else; if the client has no such space the result
  // stays where every other one goes.
  absl::StatusOr<xla::PjRtMemorySpace*> host =
      device->memory_space_by_kind(kHostMemoryKind);
  host_memory_space_ = host.ok() ? *host : memory_space;
  device_assignment_(0, 0) = device->id();
  logical_ids_.push_back(LogicalDeviceIds{/*replica=*/0, /*partition=*/0});
  devices_.push_back(device);
}

std::shared_ptr<const LoweredProgram> MetalLoadedExecutable::Tape(
    const std::vector<mx::array>& inputs) const {
  std::lock_guard<std::mutex> lock(fuse_mu_);
  if (fused_ != nullptr) {
    // The pack is a pure function of the buffers its reconstruction read: a
    // call that hands over the same arrays reuses it, and one that does not
    // has to repack (Stage 1 qmm.py `_Pack.matches`).
    // Identity is the descriptor's address AND the buffer behind it: the
    // address alone is recyclable (metal_lowering.h `pack_arg_data`), so
    // the buffer the pack was built from must still be alive and must be
    // the buffer this call hands over.
    // Every key is checked (not just the first miss) so a miss can be
    // attributed: one confined to the projection packs' own weights costs
    // those packs, not the tape.
    bool same = true;
    bool proj_only = true;
    int missed = -1;
    for (size_t i = 0; i < fused_->pack_args.size(); i++) {
      const int a = fused_->pack_args[i];
      bool ok = a < static_cast<int>(inputs.size()) &&
                inputs[a].id() == fused_->pack_arg_ids[i];
      if (ok && i < fused_->pack_arg_raw.size() &&
          fused_->pack_arg_raw[i] != nullptr) {
        std::shared_ptr<mx::array::Data> live = fused_->pack_arg_data[i].lock();
        const std::shared_ptr<mx::array::Data>& now =
            inputs[a].data_shared_ptr();
        ok = live != nullptr && live.get() == fused_->pack_arg_raw[i] &&
             now != nullptr && now.get() == fused_->pack_arg_raw[i];
      }
      if (ok) continue;
      same = false;
      if (missed < 0) missed = a;
      if (!std::binary_search(fused_->proj_only_args.begin(),
                              fused_->proj_only_args.end(), a))
        proj_only = false;
    }
    if (same) return fused_;
    fused_ = nullptr;
    if (proj_only && !proj_off_) {
      // Only projection-pack weights changed (B6).  A bounded number of
      // repacks, then the tape is re-lowered WITHOUT the projection packs:
      // every other recognizer stays, and there is no key left to miss.
      if (++proj_repacks_ > kMaxProjRepacks) {
        proj_off_ = true;
        if (kDebug) {
          std::fprintf(stderr,
                       "[metaljax-native] %s: the projection packs' weights "
                       "changed %d times (argument %d): re-lowering without "
                       "them, the other recognizers stay\n",
                       name_.c_str(), proj_repacks_, missed);
          std::fflush(stderr);
        }
      } else if (kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] %s: the projection packs' weights "
                     "changed (argument %d): repacking (%d of %d)\n",
                     name_.c_str(), missed, proj_repacks_, kMaxProjRepacks);
        std::fflush(stderr);
      }
    } else if (++repacks_ > kMaxRepacks) {
      // Weights being trained, or a "scale" that is really per-call data.
      if (kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] %s: the packed weights changed %d "
                     "times (argument %d): the fused tape is retired\n",
                     name_.c_str(), repacks_, missed);
        std::fflush(stderr);
      }
      fuse_done_ = true;
      return lowered_;
    }
  } else if (fuse_done_) {
    return lowered_;
  }
  fuse_done_ = true;
  if (!RecognizeEnabled() || lowered_->stablehlo.empty()) return lowered_;
  // The module the compile was handed is long gone (it belongs to that call),
  // so the program is re-read from the bytecode this executable kept.  The
  // context lives only as long as the lowering: a tape holds no MLIR.
  mlir::MLIRContext context;
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      xla::ParseMlirModuleString(lowered_->stablehlo, context);
  if (!module.ok()) return lowered_;
  absl::StatusOr<LoweredProgram> fused;
  try {
    fused = LowerModuleFused(**module, inputs, /*proj_packs=*/!proj_off_);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[metaljax-native] %s: recognizers failed (%s)\n",
                 name_.c_str(), e.what());
    std::fflush(stderr);
    return lowered_;
  }
  if (!fused.ok()) {
    if (kDebug && !absl::IsNotFound(fused.status())) {
      std::fprintf(stderr, "[metaljax-native] %s: no fused tape (%s)\n",
                   name_.c_str(),
                   std::string(fused.status().message()).c_str());
      std::fflush(stderr);
    }
    return lowered_;
  }
  // The fused tape must present the same boundary as the plain one: it is the
  // SAME program, and jax has already been told what this executable takes and
  // returns.  A disagreement would be a lowering bug, and handing back the
  // plain tape is the safe half of it.
  if (fused->parameters.size() != lowered_->parameters.size() ||
      fused->results.size() != lowered_->results.size())
    return lowered_;
  // ...including the layouts it reported: the re-lowering reads the module's
  // `mhlo.layout_mode`s again, but a compile-option layout
  // (metal_client.cc ApplyCompileOptionLayouts) lives only on lowered_, and
  // the output buffers take theirs from whichever tape ran.
  for (size_t i = 0; i < fused->parameters.size(); i++)
    fused->parameters[i].layout = lowered_->parameters[i].layout;
  for (size_t j = 0; j < fused->results.size(); j++)
    fused->results[j].layout = lowered_->results[j].layout;
  fused->stablehlo = lowered_->stablehlo;
  if (kDebug) {
    std::fprintf(stderr,
                 "[metaljax-native] %s: %lld fused quantized matmul(s), "
                 "%lld gathered expert dispatch(es), %lld ragged "
                 "dispatch(es) (%lld decode), %lld stacked dot(s) (%lld "
                 "in packs), %lld "
                 "fused attention(s), %lld gated delta step(s), %lld rope "
                 "view(s), %lld projection pack(s), %zu packed arrays\n",
                 name_.c_str(), static_cast<long long>(fused->num_qmm),
                 static_cast<long long>(fused->num_moe),
                 static_cast<long long>(fused->num_ragged),
                 static_cast<long long>(fused->num_ragged_decode),
                 static_cast<long long>(fused->num_stacked),
                 static_cast<long long>(fused->num_stacked_pack),
                 static_cast<long long>(fused->num_sdpa),
                 static_cast<long long>(fused->num_gdn),
                 static_cast<long long>(fused->num_rope),
                 static_cast<long long>(fused->num_proj), fused->packs.size());
    std::fflush(stderr);
  }
  fused_ = std::make_shared<const LoweredProgram>(std::move(*fused));
  fuse_done_ = false;
  return fused_;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::RunOnce(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    const xla::ExecuteOptions& options) const {
  if (deleted_) {
    return absl::FailedPreconditionError(
        "metaljax-native: the executable has been deleted.");
  }
  if (argument_handles.size() != lowered_->parameters.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "metaljax-native: %s takes %d arguments, got %d", name_,
        lowered_->parameters.size(), argument_handles.size()));
  }
  const int64_t t_entry = kTiming ? timing_now_ns() : 0;
  BindThread();
  SubmissionGuard submission = SubmissionLock();
  const int64_t t_lock = kTiming ? timing_now_ns() : 0;

  // The governor's look at the machine before a program is entered (the
  // no-panic contract, runtime/memory.cc).  Sampled, so a decode loop paying
  // it once per token pays a compare; what it catches is the process that is
  // ALREADY past a hard line -- refusing to start is the difference between
  // an error and a program that allocates its way into a wedge with no sync
  // point in reach.  `want` is 0 because a tape's peak is not knowable here:
  // its flushes carry the check from then on.
  try {
    governor_admit(0, MemWhere::kExecute);
  } catch (const std::exception& e) {
    return absl::ResourceExhaustedError(e.what());
  }

  // XLA's donation contract is per CALL, not only per buffer: a caller that
  // hands the same buffer to a donated and to a plain position has asked for
  // an argument to be both consumed and read.  Every PjRtClient refuses that
  // (`f(donate(a), a)`), and this plugin used to accept it and delete the
  // buffer out from under the second use.  XLA's own bookkeeping is called
  // here, so the three messages are word for word the ones jax users see on
  // cpu/cuda/tpu.
  absl::flat_hash_map<const void*, std::pair<bool, int>> donation_clashes;
  donation_clashes.reserve(argument_handles.size());
  const absl::flat_hash_set<int> donated(lowered_->donated_parameters.begin(),
                                         lowered_->donated_parameters.end());

  std::vector<mx::array> inputs;
  inputs.reserve(argument_handles.size());
  for (size_t i = 0; i < argument_handles.size(); i++) {
    xla::PjRtBuffer* handle = argument_handles[i];
    if (handle == nullptr || handle->client() != client_) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "metaljax-native: argument %d is not a buffer of this client", i));
    }
    // Safe without RTTI: this client hands out nothing but MetalBuffers, and
    // the client identity above is what says the buffer came from here.
    const auto* buffer = static_cast<const MetalBuffer*>(handle);
    if (!buffer->array().has_value()) {
      return absl::FailedPreconditionError(absl::StrFormat(
          "metaljax-native: argument %d has been deleted", i));
    }
    const mx::array& a = *buffer->array();
    const ValueSpec& spec = lowered_->parameters[i];
    // The ELEMENT TYPE is checked as well as the storage, because several
    // wire types share one: an int1 buffer holds its value in an int8, as
    // int2/int4 do, so storage alone would let an s1[n] into an s8[n]
    // parameter.  (Into a pred one the int8-vs-bool storage catches it.)
    // XLA:CPU refuses such pairs only when their BYTE sizes differ -- n >= 2
    // after its sub-byte packing -- and runs an s1/s2/s4[1] buffer through
    // an s8[1] parameter as the packed byte; this checks the element type
    // outright.  A deliberate divergence, stricter than CPU and never
    // silent, on raw PJRT calls jax never makes (it checks avals first); the
    // same goes for the other byte-size coincidences CPU accepts -- s1[1]
    // into pred[], s1[2..8] into pred[1].  Tokens are exempt either way
    // round: jax hands a TOKEN parameter the empty pred array `kTokenShape`
    // describes, and a token this plugin returned is that same array under
    // a token shape.
    const xla::PrimitiveType given = handle->on_device_shape().element_type();
    const bool token = spec.type == xla::TOKEN || given == xla::TOKEN;
    // jnp.int1 / jnp.uint1 lower to the PREDICATE (metal_dtypes.cc
    // `wire_only`), so jax hands an s1/u1 buffer to a pred parameter.
    // XLA:CPU's argument check compares on-device BYTE SIZES, and it packs
    // int1 eight elements to a byte: an s1/u1 buffer of at most one element
    // is exactly the size of the pred one, so CPU runs it, reading the bit as
    // the predicate (that is how jnp.zeros/ones/full(..., int1) and a 0-d
    // numpy int1 argument work there -- the fill value is a 0-d int1
    // argument), and refuses two or more.  The same here: the bit is the
    // stored value's != 0.  (Which makes int1(-1).astype(int32) a 1 on both
    // backends -- the predicate's answer, not the int's: CPU's semantics,
    // copied on purpose; accepted by Oleg, 2026-11-03.)
    const bool int1_as_pred = spec.type == xla::PRED &&
                              (given == xla::S1 || given == xla::U1) &&
                              a.size() <= 1 && SameShape(a, spec);
    if (!int1_as_pred &&
        (a.dtype() != spec.dtype || !SameShape(a, spec) ||
         (!token && given != spec.type))) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "metaljax-native: argument %d is %s%s, the program expects %s", i,
          xla::primitive_util::LowercasePrimitiveTypeName(given),
          ShapeString(a), xla::ShapeUtil::HumanString(spec.shape())));
    }
    // The argument's LAYOUT is not compared with the parameter's: every
    // buffer holds its dense row-major LOGICAL value whatever layout it
    // reports (MetalBuffer::Physical), so any layout computes the same thing.
    // Matching layouts is jax's job and it does it before calling (a
    // mismatched array is relaid by a device_put first).
    const bool must_donate =
        donated.contains(static_cast<int>(i)) &&
        !options.non_donatable_input_indices.contains(static_cast<int>(i));
    RETURN_IF_ERROR(xla::TestBufferDonationClashes(
        handle, donation_clashes, must_donate, static_cast<int>(i),
        /*replica=*/0, /*partition=*/0));
    if (int1_as_pred) {
      // The one MLX work in this loop, and it is outside the run's own
      // exception mapping below: a refusal here (the governor's, or Metal's
      // resource limit) must come back as a status like one there, never
      // escape Execute -- XLA's C-API wrapper does not catch, and an escape
      // is std::terminate.
      try {
        mx::array bit = mx::not_equal(a, mx::zeros({}, a.dtype()));
        bit.eval();   // a settled input, like every other one a tape sees
        inputs.push_back(std::move(bit));
      } catch (const std::exception& e) {
        if (is_oom(e)) return absl::ResourceExhaustedError(e.what());
        return absl::InternalError(absl::StrCat(
            "metaljax-native: ", name_, " argument ", i, ": ", e.what()));
      }
    } else {
      inputs.push_back(a);
    }
  }

  const int64_t t_args = kTiming ? timing_now_ns() : 0;

  // Which tape runs, and the packed weights it takes after the caller's own
  // arguments (P17).  The packs are INPUTS rather than constants: mx::compile
  // bakes a captured constant by value, and a repack would then never be seen.
  // A COPY of the pointer, not a reference to the member: a host callback in
  // this run yields the submission lock (runtime/host_callback.cc), and
  // another thread's `Tape` may retire `fused_` meanwhile -- the run in
  // progress must keep the tape it started on alive.
  const std::shared_ptr<const LoweredProgram> tape = Tape(inputs);
  for (const mx::array& pack : tape->packs) inputs.push_back(pack);
  const int64_t t_tape = kTiming ? timing_now_ns() : 0;
  int64_t t_run = 0, t_eval = 0, t_contig = 0;

  std::vector<mx::array> outs;
  const Stats before = g_stats;
  // The vendored MLX's dispatch accounting for the same window (debug only:
  // the snapshot is a handful of atomic loads, and nothing reads it
  // otherwise).
  const mx::metal::DispatchStats dispatch_before =
      kDebug ? mx::metal::dispatch_stats() : mx::metal::DispatchStats{};
  try {
    const std::vector<mx::array> kept =
        kVerifyCompile ? inputs : std::vector<mx::array>{};
    outs = tape->program->run(std::move(inputs));
    if (kTiming) t_run = timing_now_ns();
    // The half of the no-alias contract only a CALL can decide: an output the
    // lowering left uncopied because every argument it aliases is donated has
    // to be copied after all when this call takes the donation back
    // (`non_donatable_input_indices`).  Nothing to walk on the usual path --
    // jax passes the set empty, and a program that donates nothing has no
    // exemptions at all.
    if (!options.non_donatable_input_indices.empty()) {
      for (const auto& ex : tape->donated_output_aliases) {
        bool retracted = false;
        for (int a : ex.second)
          if (options.non_donatable_input_indices.contains(a)) {
            retracted = true;
            break;
          }
        if (retracted && ex.first >= 0 &&
            static_cast<size_t>(ex.first) < outs.size())
          outs[ex.first] = fresh_copy(outs[ex.first]);
      }
    }
    // P2 executes SYNCHRONOUSLY: correctness before pipelining.  Settling
    // here is what makes every buffer this returns honestly ready, and it is
    // the one thing to revisit first when the plugin is measured -- the Stage
    // 1 engine hands out lazy arrays and submits with async_eval instead.
    mx::eval(outs);
    if (kTiming) t_eval = timing_now_ns();
    // ...and MATERIALIZED.  A tape's output can be an MLX VIEW whose buffer is
    // smaller than the array says it is -- the plain case is a broadcast, which
    // comes back as 110 elements over a buffer of ONE (`strides=[0,0]`,
    // `data_size=1`).  That is fine inside MLX, which reads the strides, and it
    // is not fine as a PJRT buffer: this thing is handed to jax, kept, and
    // passed back as the ARGUMENT of the next executable, where its consumer
    // may be a kernel that reads it as dense memory.  `mx::scatter` under
    // `mx::compile` is one such consumer, and it silently dropped updates
    // (metaljax's tracked-open sparse `spdot_general` pair: the failure needed
    // one earlier program in the process to put such a buffer in jax's hands,
    // so it looked positional rather than structural).  `unsafe_buffer_pointer`
    // has the same stake -- P12 kept a settled view for it because a
    // re-gathered broadcast handed out a new address every call.
    //
    // The flags are only meaningful AFTER the eval above (M5c's `to_host`
    // reads them in the same order), and only the offenders pay.  It must be
    // `mx::contiguous` and not `fresh_copy`: the select `fresh_copy` builds
    // keeps the broadcast's strides, so it de-aliases (which is its job in
    // `Program::run`) without ever widening the buffer -- measured, the
    // `data_size` comes back 1.  `contiguous` is a pure re-layout, so bits
    // move unchanged and -0 and NaN payloads survive it.
    bool refreshed = false;
    for (mx::array& a : outs) {
      if (a.data_size() != a.size() || !a.flags().row_contiguous) {
        a = mx::contiguous(a);
        refreshed = true;
      }
    }
    if (refreshed) mx::eval(outs);
    if (kTiming) t_contig = timing_now_ns();
    // METALJAX_VERIFY_COMPILE=1: run the tape a SECOND time op by op and
    // compare.  The compiled path is the only place this plugin can be right
    // in one mode and wrong in the other, and a divergence is silent by
    // construction -- so the diagnostic that finds it lives here, next to the
    // one call that has both paths in reach.  Off by default and never taken
    // by a normal run; the sparse `spdot_general` pair was found with it.
    // Never for a program with host calls: the second walk would run its
    // callbacks again (program.h `host_callbacks_entered`).  That skips the
    // host-LAPACK programs too, which are pure and could be walked twice:
    // `has_host` does not tell the two kinds of host entry apart, and a
    // debug flag losing coverage of them is the cheaper side of that trade.
    if (kVerifyCompile && !tape->program->has_host()) {
      std::vector<mx::array> eager = tape->program->interpret(kept, false);
      mx::eval(eager);
      for (size_t j = 0; j < outs.size() && j < eager.size(); j++) {
        if (outs[j].shape() != eager[j].shape()) continue;
        mx::array d = mx::sum(mx::astype(
            mx::not_equal(mx::astype(outs[j], mx::float32),
                          mx::astype(eager[j], mx::float32)), mx::int32));
        mx::eval(d);
        if (d.item<int>() != 0) {
          std::fprintf(stderr,
                       "[metaljax-native] VERIFY %s result %zu: %d of %zu "
                       "elements differ between the compiled and the eager "
                       "walk\n",
                       name_.c_str(), j, d.item<int>(), (size_t)outs[j].size());
          if (kVerifyDump) {
            auto dump = [](const char* tag, const mx::array& a) {
              std::fprintf(stderr, "  %s %s ds=%zu rowc=%d: ", tag,
                           ShapeString(a).c_str(), (size_t)a.data_size(),
                           (int)a.flags().row_contiguous);
              mx::array f = mx::astype(mx::reshape(a, mx::Shape{-1}), mx::float32);
              mx::eval(f);
              for (int q = 0; q < f.size() && q < 60; q++)
                std::fprintf(stderr, "%g ", f.data<float>()[q]);
              std::fprintf(stderr, "\n");
            };
            for (const mx::array& in : kept) dump("in", in);
            dump("compiled", outs[j]);
            dump("eager", eager[j]);
          }
          std::fflush(stderr);
        }
      }
    }
  } catch (const std::exception& e) {
    // A governor refusal is not an internal failure: it is the machine
    // saying no, and jax's users read the status code.  RESOURCE_EXHAUSTED
    // is what XLA's own backends raise for it (jax turns it into
    // `XlaRuntimeError: RESOURCE_EXHAUSTED: ...`), and the message names what
    // was needed, what was there and which variable moves the line.
    if (is_oom(e)) return absl::ResourceExhaustedError(e.what());
    return absl::InternalError(
        absl::StrCat("metaljax-native: ", name_, " failed: ", e.what()));
  }
  if (kDebug) {
    // ...and, LAST on the line (parsers read the fields before it as one
    // run), the memory governor's machine readings (memory.cc
    // `governor_sample`): the fast path admits inside a sample window
    // without one, so a program entry normally takes none -- and `new` is
    // how many brought a new copy of the kernel's rate-limited counters.
    std::fprintf(stderr,
                 "[metaljax-native] %s: %s %s gov_samples=%lld(+new %lld)\n",
                 name_.c_str(), StatsDelta(before, g_stats).c_str(),
                 DispatchDelta(dispatch_before, DispatchSnapshotSettled())
                     .c_str(),
                 static_cast<long long>(g_stats.mem_samples -
                                        before.mem_samples),
                 static_cast<long long>(g_stats.mem_samples_new -
                                        before.mem_samples_new));
    std::fflush(stderr);
  }

  if (outs.size() != tape->results.size()) {
    return absl::InternalError(absl::StrFormat(
        "metaljax-native: %s returned %d values, the module declares %d",
        name_, outs.size(), tape->results.size()));
  }
  std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers;
  buffers.reserve(outs.size());
  for (size_t j = 0; j < outs.size(); j++) {
    const ValueSpec& spec = tape->results[j];
    // A mismatch here would be a lowering bug handing back the wrong bytes
    // under the right shape, which is the one failure mode this plugin must
    // never have: check it on every call rather than trusting the tape.
    if (outs[j].dtype() != spec.dtype || !SameShape(outs[j], spec)) {
      return absl::InternalError(absl::StrFormat(
          "metaljax-native: %s result %d came back as %s, the module declares "
          "%s",
          name_, j, ShapeString(outs[j]),
          xla::ShapeUtil::HumanString(spec.shape())));
    }
    buffers.push_back(std::make_unique<MetalBuffer>(
        client_, spec.host_memory ? host_memory_space_ : memory_space_, device_,
        spec.shape(), outs[j]));
  }

  // The donation contract (P13), collected only after a run that succeeded:
  // an argument the module declares donated is the caller's to hand over, and
  // XLA's rule is that they may not touch it again.  This engine never writes
  // into an input -- the aliasing an output would need is exactly what
  // `Lowering::Run`'s copy rule refuses -- so the buffer is simply released,
  // which is the whole of what jax observes (a reuse raises, and the memory
  // goes back to MLX's pool one execute earlier than the caller's own
  // reference would have freed it).  `non_donatable_input_indices` is the
  // caller taking the promise back for one call, and it wins.
  for (int i : tape->donated_parameters) {
    if (options.non_donatable_input_indices.contains(i)) continue;
    if (static_cast<size_t>(i) < argument_handles.size() &&
        argument_handles[i] != nullptr)
      argument_handles[i]->Delete();
  }
  if (kTiming) {
    const int64_t t_end = timing_now_ns();
    std::fprintf(
        stderr,
        "[metaljax-timing] %s: lock=%lld args=%lld tape=%lld run=%lld "
        "(flushwait=%lld loopwait=%lld) eval=%lld contig=%lld wrap=%lld "
        "total=%lld us nargs=%zu\n",
        name_.c_str(), (t_lock - t_entry) / 1000, (t_args - t_lock) / 1000,
        (t_tape - t_args) / 1000, (t_run - t_tape) / 1000,
        (g_stats.flush_eval_ns - before.flush_eval_ns) / 1000,
        (g_stats.loop_eval_ns - before.loop_eval_ns) / 1000,
        (t_eval - t_run) / 1000, (t_contig - t_eval) / 1000,
        (t_end - t_contig) / 1000, (t_end - t_entry) / 1000,
        argument_handles.size());
    std::fflush(stderr);
  }
  return buffers;
}

absl::StatusOr<std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>>
MetalLoadedExecutable::Execute(
    absl::Span<const std::vector<xla::PjRtBuffer*>> argument_handles,
    const xla::ExecuteOptions& options,
    std::optional<std::vector<xla::Future<>>>& returned_futures) const {
  if (argument_handles.size() != 1) {
    return absl::UnimplementedError(absl::StrFormat(
        "metaljax-native: one device, got %d argument lists",
        argument_handles.size()));
  }
  ASSIGN_OR_RETURN(std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
                   RunOnce(argument_handles[0], options));
  std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> result;
  result.push_back(std::move(buffers));
  if (returned_futures.has_value()) {
    // The run above already settled: the execution really is complete, so a
    // ready future is the truth and not a shortcut.
    returned_futures->clear();
    returned_futures->push_back(xla::Future<>(absl::OkStatus()));
  }
  return result;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::ExecuteSharded(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    xla::PjRtDevice* device, const xla::ExecuteOptions& options,
    std::optional<xla::Future<>>& returned_future, bool fill_future) const {
  if (device != device_) {
    return absl::InvalidArgumentError(
        "metaljax-native: the executable is loaded on a different device.");
  }
  ASSIGN_OR_RETURN(std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
                   RunOnce(argument_handles, options));
  if (fill_future) returned_future = xla::Future<>(absl::OkStatus());
  return buffers;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::ExecutePortable(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    xla::PjRtDevice* device, const xla::ExecuteOptions& options,
    std::optional<xla::Future<>>& returned_future, bool fill_future) const {
  return ExecuteSharded(argument_handles, device, options, returned_future,
                        fill_future);
}

// --------------------------------------------------------------------------
// the metadata half (see the header: the C-API wrapper asks THIS object)
// --------------------------------------------------------------------------

absl::StatusOr<std::vector<xla::Shape>> MetalExecutable::GetOutputShapes()
    const {
  std::vector<xla::Shape> shapes;
  shapes.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results) shapes.push_back(spec.shape());
  // One program, whose result is the TUPLE of the function's results: that is
  // the shape XLA's own implementations read out of an HloModule, and what the
  // element-type and dimension queries below are consistent with.
  return std::vector<xla::Shape>{xla::ShapeUtil::MakeTupleShape(shapes)};
}

absl::StatusOr<std::vector<std::vector<xla::PrimitiveType>>>
MetalExecutable::GetOutputElementTypes() const {
  std::vector<xla::PrimitiveType> types;
  types.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results) types.push_back(spec.type);
  return std::vector<std::vector<xla::PrimitiveType>>{std::move(types)};
}

absl::StatusOr<std::vector<std::vector<xla::DimensionVector>>>
MetalExecutable::GetOutputDimensions() const {
  std::vector<xla::DimensionVector> dims;
  dims.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results)
    dims.push_back(xla::DimensionVector(spec.dims.begin(), spec.dims.end()));
  return std::vector<std::vector<xla::DimensionVector>>{std::move(dims)};
}

absl::StatusOr<absl::flat_hash_map<std::string, xla::PjRtValueType>>
MetalExecutable::GetCostAnalysis() const {
  auto bytes = [](const std::vector<ValueSpec>& specs) {
    int64_t total = 0;
    for (const ValueSpec& spec : specs)
      total += spec.element_count() *
               static_cast<int64_t>(spec.dtype.size());
    return total;
  };
  // FLOAT, every one of them: the C API carries a cost property as a float and
  // `PJRT_Executable_GetCostAnalysis` CHECKs the variant's alternative, so an
  // int64 here aborts the process inside jaxlib rather than raising.
  return absl::flat_hash_map<std::string, xla::PjRtValueType>{
      {"metaljax_tape_entries", static_cast<float>(lowered_->num_entries)},
      {"metaljax_argument_bytes",
       static_cast<float>(bytes(lowered_->parameters))},
      {"metaljax_result_bytes", static_cast<float>(bytes(lowered_->results))},
      {"metaljax_output_copies", static_cast<float>(lowered_->num_copies)},
      {"metaljax_compiled", lowered_->compiled ? 1.0f : 0.0f},
  };
}

namespace {

// The HLO view's entry layout is the executable's own I/O contract: each
// parameter's and result's layout as Get{Parameter,Output}Layouts report it,
// plus the host memory space (XLA's `S(5)`) for a pinned_host value.  The
// converter leaves the default layout everywhere -- it reads no
// `mhlo.layout_mode` or `mhlo.memory_kind` -- so without this the text view
// of a non-default executable would describe a different program.
void SetEntryLayouts(const std::vector<ValueSpec>& params,
                     const std::vector<ValueSpec>& results,
                     xla::HloModule& hlo) {
  auto spec_layout = [](const ValueSpec& spec) {
    xla::Layout layout =
        spec.layout.has_value()
            ? *spec.layout
            : xla::LayoutUtil::GetDefaultLayoutForShape(spec.shape());
    if (spec.host_memory) layout.set_memory_space(xla::Layout::kHostMemorySpace);
    return layout;
  };
  xla::ComputationLayout* entry = hlo.mutable_entry_computation_layout();
  for (size_t i = 0; i < params.size(); i++) {
    if (params[i].type == xla::TOKEN ||
        static_cast<int>(i) >= entry->parameter_count())
      continue;
    xla::ShapeLayout* p = entry->mutable_parameter_layout(i);
    if (p->shape().IsArray()) p->ResetLayout(spec_layout(params[i]));
  }
  xla::ShapeLayout* r = entry->mutable_result_layout();
  if (r->shape().IsTuple()) {
    if (r->shape().tuple_shapes().size() != results.size()) return;
    for (size_t j = 0; j < results.size(); j++) {
      if (results[j].type == xla::TOKEN ||
          !r->shape().tuple_shapes(j).IsArray())
        continue;
      r->ResetLayout(spec_layout(results[j]), {static_cast<int64_t>(j)});
    }
  } else if (results.size() == 1 && r->shape().IsArray() &&
             results[0].type != xla::TOKEN) {
    r->ResetLayout(spec_layout(results[0]));
  }
}

std::vector<std::shared_ptr<const xla::PjRtLayout>> SpecLayouts(
    const std::vector<ValueSpec>& specs) {
  // What the module asked for (`mhlo.layout_mode`, read by the lowering), and
  // dense row-major where it asked for nothing, "default" or "auto".  jax
  // compares these against the layouts it requested ("Unexpected XLA layout
  // override") and gives every non-default output array this layout, which
  // is also the layout the output BUFFER reports (`ValueSpec::shape`).
  std::vector<std::shared_ptr<const xla::PjRtLayout>> layouts;
  layouts.reserve(specs.size());
  for (const ValueSpec& spec : specs) {
    layouts.push_back(std::make_shared<xla::PjRtLayout>(
        spec.layout.has_value()
            ? *spec.layout
            : xla::LayoutUtil::GetDefaultLayoutForShape(spec.shape())));
  }
  return layouts;
}

// The jax name of the first constant element type in `module` that XLA's HLO
// exporter cannot spell, if any.
//
// That is float6_e2m3fn and float6_e3m2fn (at XLA d8679698), for two
// independent reasons, either of which kills the process instead of failing
// the conversion:
//  - `mhlo::CreateLiteralFromAttribute` (literal_exporter.cc) treats an f6
//    element as a whole byte -- XLA's bit width for F6 is sizeof() -- and reads
//    it through `DenseElementsAttr::getValues<tsl::float6_*>()`, which MLIR
//    refuses for a 6-bit element type (isValidIntOrFloat: 6 != 8), and the
//    exporter iterates the failed FailureOr anyway: a dense constant SIGSEGVs
//    there; a splat one reads its one value through it and dies at the
//    next point instead;
//  - `LiteralBase::Piece::WriteToProto` has no F6 case (literal.cc:2746,
//    LOG(FATAL) "Unhandled primitive type F6E2M3FN"), and an HLO constant is a
//    literal proto twice over: XlaBuilder::ConstantLiteral serializes it, and
//    so does PJRT's OptimizedProgram (ToProtoWithConfig) on the way to jaxlib.
// XLA:CPU compiles through the same exporter (MlirToXlaComputation) and dies
// the same way on these modules, so there is no text of its to match.
//
// Every ElementsAttr counts, not only `stablehlo.constant`'s: the exporter
// also builds literals from a custom call's `mhlo.literal`.
std::optional<std::string> UnexportableConstantType(mlir::ModuleOp module) {
  std::optional<std::string> found;
  module->walk([&](mlir::Operation* op) {
    for (const mlir::NamedAttribute& attr : op->getAttrs()) {
      auto elements = mlir::dyn_cast<mlir::ElementsAttr>(attr.getValue());
      if (!elements) continue;
      mlir::Type type = elements.getElementType();
      if (mlir::isa<mlir::Float6E2M3FNType>(type)) {
        found = "float6_e2m3fn";
      } else if (mlir::isa<mlir::Float6E3M2FNType>(type)) {
        found = "float6_e3m2fn";
      }
      if (found.has_value()) return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

// `xla::ConvertStablehloToHlo`, in its two halves, with the module the HLO
// exporter is about to read checked in between (UnexportableConstantType).
// The check has to sit THERE, after XLA's own pre-export passes, not on the
// module as compiled: the optimizer among them folds constants, so a program
// holding no f6 constant at all -- `asarray(f32 constant).astype(f6)` -- has
// one by the time the exporter runs.
//
// The first half is ConvertStablehloToHlo's `StablehloToMhlo(module,
// /*run_canonicalizer=*/true)` (xla/hlo/translate/stablehlo.cc, anonymous
// there), pass for pass; the second is XLA's public converter with the
// optimizer OFF (ConvertStablehloWithManyArgsToHloProto), which repeats the
// list's unconditional part -- CHLO recomposition, symbol DCE, the two CHLO
// legalizations and constant sinking, no-ops on a module that has just been
// through them -- so the exporter sees exactly the module checked.  That holds
// as long as the unconditional part creates no constants; if an XLA bump
// moves a folding pass into it, the folded-f6 case of tests/test_hlo_text.py
// aborts.  Compare the list with stablehlo.cc at every XLA bump.  Then
// ConvertStablehloToHloInternal's tail: the module config from the proto plus
// the module's own attributes.
//
// The optimizer folds finite-only float types (f4e2m1fn, f6*) through APFloat,
// which has no NaN or Inf for them: a fold that produces one is UB upstream
// (it comes out 0 in this -c opt build), so for those corner values the text
// can differ from what the executable computes.
absl::StatusOr<std::unique_ptr<xla::HloModule>> ExportCheckedHloModule(
    mlir::ModuleOp module, bool* refused) {
  *refused = false;
  mlir::MLIRContext* context = module->getContext();
  {
    mlir::PassManager pm(context);
    // XLA verifies only in debug builds (tsl::kIsDebugBuild); this plugin
    // builds -c opt.
    pm.enableVerifier(false);
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo_ext::createChloRecomposeOpsPass());
    pm.addPass(mlir::createSymbolDCEPass());
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::mhlo::createChloLegalizeToHighLevelMhloPass());
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo::createChloLegalizeToStablehloPass());
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo::createStablehloTargetIndependentOptimizationPass({
            /*assumeNoUndeclaredSideEffects=*/true,
        }));
    pm.addPass(mlir::stablehlo_ext::
                   createStablehloSanitizeDiscardableAttributesPass());
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo_ext::createSinkConstantsToControlFlowPass());
    mlir::BaseScopedDiagnosticHandler diagnostic_handler(context);
    if (mlir::failed(pm.run(module))) return diagnostic_handler.ConsumeStatus();
  }
  if (std::optional<std::string> type = UnexportableConstantType(module)) {
    *refused = true;
    return absl::UnimplementedError(absl::StrCat(
        "it holds a ", *type,
        " constant, which XLA's HLO literals cannot encode (the exporter and "
        "the literal proto have no ", *type,
        " path; XLA:CPU aborts on the same module)"));
  }
  xla::HloProto hlo_proto;
  ABSL_RETURN_IF_ERROR(xla::ConvertStablehloWithManyArgsToHloProto(
      module, &hlo_proto, /*use_tuple_args=*/false));
  const xla::HloModuleProto& module_proto = hlo_proto.hlo_module();
  ABSL_ASSIGN_OR_RETURN(xla::HloModuleConfig config,
                        xla::HloModule::CreateModuleConfigFromProto(
                            module_proto, xla::GetDebugOptionsFromFlags()));
  mlir::mhlo::ExportHloModuleConfig(config, module);
  return xla::HloModule::CreateFromProto(module_proto, config);
}

}  // namespace

absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
MetalExecutable::GetParameterLayouts() const {
  return SpecLayouts(lowered_->parameters);
}

absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
MetalExecutable::GetOutputLayouts() const {
  return SpecLayouts(lowered_->results);
}

absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>>
MetalExecutable::GetHloModules() const {
  std::lock_guard<std::mutex> lock(hlo_mu_);
  if (hlo_ == nullptr) {
    if (lowered_->stablehlo.empty()) {
      return absl::UnimplementedError(
          "metaljax-native: this executable kept no program text.");
    }
    mlir::MLIRContext context;
    absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
        xla::ParseMlirModuleString(lowered_->stablehlo, context);
    if (!module.ok()) {
      return absl::UnimplementedError(absl::StrCat(
          "metaljax-native: cannot re-read this executable's program: ",
          module.status().message()));
    }
    bool refused = false;
    absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo =
        ExportCheckedHloModule(**module, &refused);
    if (!hlo.ok() && !refused) {
      // Shardy ops (`sdy.sharding_constraint`, which jax 0.12 puts into
      // single-device programs too) have no HLO form; XLA's own compile
      // exports them first (mlir_to_hlo.cc MlirToXlaComputation).  Only on
      // this retry, because the plain conversion suffices for most programs
      // and the export pipeline costs ~15us per op.  (jaxlib no longer asks
      // for this module at compile time: the shardings it used to derive
      // from it are answered through the Shardings extension,
      // metal_c_pjrt.cc -- this runs when a caller asks for the program
      // itself, OptimizedProgram: `compiled.as_text()`.)
      // Re-read, since the failed conversion may have left the module half
      // legalized.  (Not after a refused constant: exporting Shardy cannot
      // change a constant's type, so that answer is final.  A refusal on the
      // retry replaces the Shardy error, since it names the real reason.)
      mlir::MLIRContext retry_context;
      absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> fresh =
          xla::ParseMlirModuleString(lowered_->stablehlo, retry_context);
      absl::Status exported =
          fresh.ok() ? xla::ExportShardyForHloRoundTrip(**fresh)
                     : fresh.status();
      if (exported.ok()) {
        absl::StatusOr<std::unique_ptr<xla::HloModule>> again =
            ExportCheckedHloModule(**fresh, &refused);
        if (again.ok() || refused) hlo = std::move(again);
      }
    }
    if (!hlo.ok()) {
      return absl::UnimplementedError(absl::StrCat(
          "metaljax-native: this executable's program has no HLO form: ",
          hlo.status().message()));
    }
    SetEntryLayouts(lowered_->parameters, lowered_->results, **hlo);
    hlo_ = std::shared_ptr<xla::HloModule>(std::move(*hlo));
  }
  return std::vector<std::shared_ptr<xla::HloModule>>{hlo_};
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
MetalExecutable::GetParameterMemoryKinds() const {
  std::vector<absl::string_view> kinds;
  kinds.reserve(lowered_->parameters.size());
  for (const ValueSpec& spec : lowered_->parameters)
    kinds.push_back(spec.host_memory ? kHostMemoryKind : kMemoryKind);
  return std::vector<std::vector<absl::string_view>>{std::move(kinds)};
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
MetalExecutable::GetOutputMemoryKinds() const {
  // What the MODULE asked for, per result, which is what jax turns into the
  // output shardings' `memory_kind`.  One unified pool underneath, so the
  // answer is metadata -- but it is the caller's own annotation coming back,
  // rather than "device" for everything.
  std::vector<absl::string_view> kinds;
  kinds.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results)
    kinds.push_back(spec.host_memory ? kHostMemoryKind : kMemoryKind);
  return std::vector<std::vector<absl::string_view>>{std::move(kinds)};
}

}  // namespace metaljax
