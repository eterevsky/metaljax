/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

StableHLO -> the executor's tape, in C++.

`LowerModule` walks the main function's single block once and builds the
`metaljax::Program` (native/program.h) that replays it: SSA values become
integer slots, attributes become the integer vectors the C++ handlers decode
with a `Cursor`, and constants cross to the device here, once.

The attribute layouts are NOT invented here.  Every one of them is the layout
Stage 1's src/metaljax/tape.py (deleted 0.11.6, ef5774d) already wrote and
native/ops_*.cc (now runtime/) already read, because both plugins shared one
executor: a disagreement would be a wrong answer rather than a build error.
While tape.py lived, where this file and it could drift, tape.py was the
specification; the handler's `Cursor` reads remain the ground truth.

The discipline is Stage 1's, unchanged: anything outside the supported set
declines the WHOLE program, naming the op, so a gap is a missing feature and
never a wrong number.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_LOWERING_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_LOWERING_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlx/dtype.h"
#include "program.h"
#include "xla/layout.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace metaljax {

// One argument or result of a lowered program: what PJRT calls it and what
// the device holds.  The two element types agree for everything that lowers
// (f64 has no dtype code, so an f64 program declines before it gets here).
struct ValueSpec {
  xla::PrimitiveType type;
  std::vector<int64_t> dims;
  mlx::core::Dtype dtype;
  // Which of the client's memory spaces this value belongs to: false for the
  // default "device", true for "pinned_host" (`mhlo.memory_kind` on main's
  // argument or result).  Apple silicon's pool is unified, so nothing about
  // the allocation changes -- the flag exists so the buffer handed back points
  // at the space the CALLER asked for, and jax's `sharding.memory_kind` and
  // `GetOutputMemoryKinds` answer with it instead of assuming "device".
  bool host_memory = false;
  // The caller-requested PHYSICAL layout (`mhlo.layout_mode` on main's
  // argument or result), when it is not the default dense row-major one.
  // Metadata only: the device array is always the dense row-major LOGICAL
  // value -- a layout never changes values, so the tape never sees it -- and
  // the buffer that carries this layout materialises the physical order only
  // when bytes leave as bytes (MetalBuffer::Physical).  Unset means default,
  // so the default path pays nothing.
  std::optional<xla::Layout> layout;

  // The PJRT shape: dims plus the layout above (the default one when unset).
  xla::Shape shape() const;
  int64_t element_count() const;
};

// A caller's layout for a rank-`rank` value as this backend honours it --
// the ONE reader every layout a caller can hand in goes through
// (`mhlo.layout_mode`, BufferFromHostBuffer's device_layout, the compile
// options), so two arrays with the "same" layout always report the same one.
//
//   * nullopt: the default dense row-major order -- nothing to carry.
//   * a layout: a dense PERMUTATION, normalized to its minor_to_major alone.
//     In particular `element_size_in_bits` is dropped: jax spells E(bits)
//     into every sub-byte integer layout whose tiling is `()` (layout.py
//     `_to_xla_layout`, i.e. any layout taken from an array's `.format`), but
//     this backend stores int4/uint4/int2/uint2 UNPACKED, one element per
//     byte, and its default layouts report 0 -- kept, E(4) on a parameter
//     never matched the E(0) of the buffer passed to it, and jax relaid in a
//     loop (RecursionError) where XLA:CPU runs.  jax compares only
//     major_to_minor for a tiling-`()` request (pxla.py
//     is_user_xla_layout_equal), so dropping it is invisible to the caller.
//   * UNIMPLEMENTED (message = the reason alone; callers prefix what was
//     asked): what has no dense-permutation meaning -- tiles, split configs,
//     tail padding, a dynamic-shape prefix, a minor_to_major that is not a
//     permutation of the value's dims, and a memory space other than the
//     default (or the host one when `host_space_ok`, which is dropped: the
//     buffer's memory space says placement, as PjRtLayout does).
absl::StatusOr<std::optional<xla::Layout>> DensePermutationLayout(
    const xla::Layout& requested, size_t rank, bool host_space_ok);

struct LoweredProgram {
  std::shared_ptr<Program> program;
  std::vector<ValueSpec> parameters;
  std::vector<ValueSpec> results;
  // P13: the parameters an execute CONSUMES, sorted -- XLA's "parameters that
  // may be donated": every `tf.aliasing_output` argument, and the
  // `jax.buffer_donor` arguments XLA:CPU's alias pass pairs with an output of
  // the same byte size (metal_lowering.cc `DecideDonations`).  XLA's contract
  // is that the caller may not touch such a buffer again, and jax relies on
  // it: the executable deletes them.  A declared donor NOT in this list is a
  // live argument, as on XLA:CPU: kept, readable, donatable again.
  std::vector<int> donated_parameters;
  // How many arguments the module declared donated, consumed or not
  // (diagnostics).
  int64_t declared_donors = 0;
  // ...and which output each consumed `jax.buffer_donor` was paired with,
  // (parameter, output) sorted: the input/output aliases XLA:CPU's compiled
  // module gains, which `GetHloModules` writes into the HLO it hands back.
  std::vector<std::pair<int, int>> donor_aliases;
  // Diagnostics: how many tape entries the program holds, and how many of
  // its outputs are copied out of the environment because they may alias an
  // argument or a constant the Program owns (XLA's no-alias contract).
  int64_t num_entries = 0;
  int64_t num_copies = 0;
  // The outputs the copy list EXEMPTS because every argument they may alias
  // is donated (Stage 1 engine.py `_dealias`: "aliasing is exactly what
  // donation licenses"), each with those arguments.  Donation is retractable per CALL
  // through `non_donatable_input_indices`, and an output aliasing a retracted
  // argument has to be copied after all -- which is `RunOnce`'s job, since
  // only the call knows.  Empty on every program that donates nothing.
  std::vector<std::pair<int, std::vector<int>>> donated_output_aliases;
  // ...and, per OUTPUT, the one donated argument it may BE (its exemption
  // names exactly one), or -1.  What lets the executable's storage check
  // (metal_executable.cc `DealiasOutputs`) clear a donated identity -- the
  // LoRA row's 2,255 of them -- with a pointer compare instead of a lookup.
  // Empty on every program that donates nothing.
  std::vector<int> output_donor;
  // Whether the whole tape is traced through mx::compile (the P5 decision;
  // while BODIES carry theirs in the entry's attrs instead).
  bool compiled = false;
  // P17: the recognizer emits' packed weights, which are trailing INPUTS of
  // the tape (never constants -- mx::compile bakes a captured constant by
  // value, and a repack would then never be seen).  `Execute` appends them to
  // the caller's arguments; `pack_args` names the @main arguments they were
  // built from and `pack_arg_ids` the arrays those held at build time, which
  // is what says a later call has to repack.
  std::vector<mlx::core::array> packs;
  std::vector<int> pack_args;
  std::vector<std::uintptr_t> pack_arg_ids;
  // ...and a weak handle on each of those arrays' buffers with its raw
  // address.  `id()` is the address of a refcounted descriptor, and address
  // recycling applies to it exactly as it does to a CPython object: a caller
  // that hands over FRESH weights each call (training; a donated weight the
  // executable freed) can land the new array on the old descriptor's
  // address, and an id-only check then reused a stale pack -- measured on
  // the B6 contract's donated pair (calls 2 and 3 off by 4.5, silently).
  // The weak handle proves the buffer is still alive and the raw pointer
  // that it is the SAME buffer (qmm's BuiltCache `LeafMatches`, which this
  // repeats at the executable's own boundary).
  std::vector<std::weak_ptr<mlx::core::array::Data>> pack_arg_data;
  std::vector<const void*> pack_arg_raw;
  // The `pack_args` ONLY the projection packs (B6) key on, sorted: when a
  // call changes one of these and nothing else, the executable repacks a
  // bounded number of times and then re-lowers WITHOUT the projection
  // packs, keeping every other recognizer (`Tape`, `kMaxProjRepacks`).
  std::vector<int> proj_only_args;
  // How many fused entries the tape holds, per family (diagnostics, and what
  // the tests assert on).
  int64_t num_qmm = 0;
  int64_t num_moe = 0;
  int64_t num_sdpa = 0;
  int64_t num_ragged = 0;
  int64_t num_ragged_decode = 0;
  int64_t num_stacked = 0;
  int64_t num_stacked_pack = 0;
  int64_t num_gdn = 0;
  int64_t num_rope = 0;
  int64_t num_proj = 0;
  // The StableHLO this tape was built from, as MLIR bytecode -- the program
  // `GetHloModules` (PJRT's `OptimizedProgram`) hands back, converted to HLO
  // on demand.  Kept serialized rather than as a live module because the
  // module and its MLIRContext belong to the compile call, and kept at ALL
  // because a debugging surface that answers nothing is one jax turns into
  // `None` and every caller then trips over.
  std::string stablehlo;
};

absl::StatusOr<LoweredProgram> LowerModule(mlir::ModuleOp module);
// How many times `LowerModule` has been entered on the calling thread: a
// compile reads it before and after to say how many lowerings it took
// (metal_client.cc, the buffer-cap retry's narration).
int64_t LoweringsOnThisThread();

// The same module lowered again with the recognizers ON, against the concrete
// arguments of an execute (P17).  Packing needs real buffers, so this runs at
// the FIRST call rather than at compile: the executable keeps the plain tape
// `LowerModule` built, asks for this one once, and keeps whichever it got --
// a module that recognizes nothing, or a pack that fails an exactness check,
// comes back `NotFound` and the plain tape stays.  `proj_packs` = false
// leaves the projection packs (B6) out: the executable asks for that after
// their weights changed too often (`kMaxProjRepacks`).
absl::StatusOr<LoweredProgram> LowerModuleFused(
    mlir::ModuleOp module, const std::vector<mlx::core::array>& args,
    bool proj_packs = true);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_LOWERING_H_
