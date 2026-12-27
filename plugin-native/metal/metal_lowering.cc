/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_lowering.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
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
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "host_callback.h"
#include "host_lapack.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include <map>
#include <tuple>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "metal/metal_alias.h"
#include "metal/metal_attempt.h"
#include "metal/metal_compare.h"
#include "metal/metal_dtypes.h"
#include "metal/metal_msl.h"
#include "metal/metal_names.h"
#include "metal/metal_recognize.h"
#include "gdn.h"
#include "mla.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlx/mlx.h"
#include "msl.h"
#include "program.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/layout_mode.h"
#include "xla/shape_util.h"

namespace metaljax {

namespace {

namespace mx = mlx::core;

absl::Status Decline(absl::string_view what) {
  return absl::UnimplementedError(absl::StrCat("metaljax-native: ", what));
}

absl::string_view View(llvm::StringRef s) {
  return absl::string_view(s.data(), s.size());
}

// Compare types (metal_compare.h).  `CompareOrderOf` is an allowlist: the
// lowering runs the plain order (IEEE on floats) and, in `LowerCompare` and
// the sort arms, TOTALORDER's integer keys; StableHLO 1.22's WEAKORDER (VHLO
// 1.22.0, XLA d8679698: NaN == NaN above +inf, -0 == +0), and any type newer
// than that header, is `kUnsupported`.  Declined, not implemented: Oleg's call
// for the jax 0.12 move (jax never emits it).  `LowerModule` declines such a
// compare anywhere in the module up front, so no reader -- including a future
// recognizer that forgets to ask -- can run one as IEEE.  The arms below that
// read a compare's DIRECTION without lowering it still ask for the order they
// implement, because TOTALORDER is legal and they do not all implement it.

const absl::flat_hash_map<std::string, int>& OpcodeTable() {
  static const auto* table = [] {
    auto* m = new absl::flat_hash_map<std::string, int>();
    for (const std::pair<std::string, int>& kv : opcodes()) m->emplace(kv);
    return m;
  }();
  return *table;
}

// Ops whose whole lowering is "look the opcode up and bind the results": no
// attributes to resolve, and a C++ handler that branches on nothing but the
// operand dtypes (which is what its Python counterpart in
// src/metaljax/ops/elementwise.py did too).  Spelled out rather than derived
// from the registry, because the registry also holds names whose handler READS
// an attribute vector -- reaching one of those with an empty vector would be
// an out-of-bounds read, not a decline.
const absl::flat_hash_set<std::string>& SimpleOps() {
  static const auto* set = new absl::flat_hash_set<std::string>{
      // unary (ops/elementwise.py _UNARY)
      "stablehlo.abs", "stablehlo.cbrt", "stablehlo.ceil", "stablehlo.cosine",
      "stablehlo.erf", "chlo.erf", "stablehlo.erf_inv", "chlo.erf_inv",
      "stablehlo.exponential", "stablehlo.exponential_minus_one",
      "stablehlo.floor", "stablehlo.is_finite", "stablehlo.log",
      "stablehlo.log_plus_one", "stablehlo.logistic", "stablehlo.negate",
      "stablehlo.not", "stablehlo.round_nearest_afz",
      "stablehlo.round_nearest_even", "stablehlo.rsqrt", "stablehlo.sign",
      "stablehlo.sine", "stablehlo.sqrt", "stablehlo.tan", "stablehlo.tanh",
      "chlo.square",
      // StableHLO 1.23 (jax 0.12.1); no Stage 1 counterpart
      "stablehlo.exp2", "stablehlo.log2",
      // binary (ops/elementwise.py _BINARY)
      "stablehlo.add", "stablehlo.multiply", "stablehlo.subtract",
      "stablehlo.maximum", "stablehlo.minimum", "stablehlo.and",
      "stablehlo.or", "stablehlo.xor", "stablehlo.divide",
      "stablehlo.remainder", "stablehlo.power", "stablehlo.atan2",
      // selection
      "stablehlo.select", "stablehlo.clamp",
      // complex64 constructors and projections
      "stablehlo.real", "stablehlo.imag", "stablehlo.complex",
  };
  return *set;
}

// ops/elementwise.py `_regrid` and `_maybe_wrap4`, as one question about the
// op's NAME.  The Python engine spends its regrid at exactly three sites --
// the `_UNARY` wrapper, the `_BINARY` wrapper and `_convert` -- and this is
// that rule, with the two arms the Python keeps separate:
//
//  * a CONVERT onto any emulated type quantizes: that is what makes the
//    value land on the grid in the first place;
//  * an arithmetic result is re-gridded only on the OCP FP4/FP6 formats,
//    whose grids are coarse enough (16 or 64 points) that keeping full f16
//    precision between ops diverges from XLA after a single operation -- on
//    f4E2M1FN, 4 + 4 is 6, not 8 -- and, for the integer grids (i4/ui4,
//    i2/ui2), on the ops XLA's `bits`-bit wrap is visible through
//    (`IsIntGridWrapOp`).  The float8 family deliberately stays unrounded
//    between ops, exactly as it has since the emulation landed in Stage 1;
//    the tests are measured against that engine.
bool IsUnaryRegridOp(absl::string_view name) {
  return name == "stablehlo.abs" || name == "stablehlo.cbrt" ||
         name == "stablehlo.ceil" || name == "stablehlo.cosine" ||
         name == "stablehlo.erf" || name == "stablehlo.erf_inv" ||
         name == "stablehlo.exponential" ||
         name == "stablehlo.exponential_minus_one" ||
         name == "stablehlo.floor" || name == "stablehlo.is_finite" ||
         name == "stablehlo.log" || name == "stablehlo.log_plus_one" ||
         name == "stablehlo.logistic" || name == "stablehlo.negate" ||
         name == "stablehlo.round_nearest_afz" ||
         name == "stablehlo.round_nearest_even" || name == "stablehlo.rsqrt" ||
         name == "stablehlo.sign" || name == "stablehlo.sine" ||
         name == "stablehlo.sqrt" || name == "stablehlo.tan" ||
         name == "stablehlo.tanh" || name == "stablehlo.exp2" ||
         name == "stablehlo.log2";
}

// The sub-byte INTEGER grids, whose values live in an int8/uint8 storage.
bool IsIntGrid(absl::string_view el) {
  return el == "i4" || el == "ui4" || el == "i2" || el == "ui2";
}

// The ops whose result on an integer grid can leave the type's range from
// in-range operands -- add, subtract and multiply (the three Stage 1 wrapped),
// and, since int2 made them everyday (a 4-value type: -(-2) is -2, 1 << 1 is
// -2, ~1 is 2 in ui2), negate, abs (abs(INT_MIN) is INT_MIN), not (the
// unsigned pair: ~x in a uint8 storage is 255 - x), divide (INT_MIN / -1) and
// power.  The shifts, popcnt and clz work on the type's LOGICAL bits (the
// entries carry the width) and hand back the right low bits, which the wrap
// turns into the storage value: a logical shift of a negative i4 (-8 >> 1 is
// 4), an arithmetic shift of a ui4 with its top bit set (8 >> 1 is 12), an
// i2's popcnt or clz of 2 (which is -2), and an i4's popcnt, which XLA counts
// on the widened byte (`LowerPopcnt`: 8 is -8).  The wrap is the identity on an
// in-range value, so a result that stays in range pays one elementwise op and
// nothing else.  (Measured against jax-CPU for i4/ui4/i2/ui2, every code.)
bool IsIntGridWrapOp(absl::string_view name) {
  return name == "stablehlo.add" || name == "stablehlo.subtract" ||
         name == "stablehlo.multiply" || name == "stablehlo.negate" ||
         name == "stablehlo.abs" || name == "stablehlo.not" ||
         name == "stablehlo.divide" || name == "stablehlo.power" ||
         name == "stablehlo.shift_left" ||
         name == "stablehlo.shift_right_logical" ||
         name == "stablehlo.shift_right_arithmetic" ||
         name == "stablehlo.popcnt" || name == "stablehlo.count_leading_zeros";
}

bool IsBinaryRegridOp(absl::string_view name) {
  return name == "stablehlo.add" || name == "stablehlo.atan2" ||
         name == "stablehlo.divide" || name == "stablehlo.maximum" ||
         name == "stablehlo.minimum" || name == "stablehlo.multiply" ||
         name == "stablehlo.power" || name == "stablehlo.remainder" ||
         name == "stablehlo.subtract" || name == "stablehlo.and" ||
         name == "stablehlo.or" || name == "stablehlo.xor" ||
         name == "stablehlo.shift_left" ||
         name == "stablehlo.shift_right_logical" ||
         name == "stablehlo.shift_right_arithmetic";
}

// Ops whose result may be a VIEW of an operand's storage rather than new
// storage (tape.py `_VIEW_OPS`, minus the ones this phase does not lower).
// Used only to keep a constant's buffer out of an output position.
bool IsViewOp(absl::string_view name) {
  return name == "stablehlo.reshape" || name == "stablehlo.transpose" ||
         name == "stablehlo.convert" || name == "stablehlo.slice" ||
         name == "stablehlo.broadcast_in_dim" ||
         name == "stablehlo.concatenate" || name == "stablehlo.dynamic_slice" ||
         name == "stablehlo.bitcast_convert";
}

// tape.py `_scatter_noop`: whether ops/gather.py `_scatter` handed the operand
// straight back.  Empty updates apply nothing, and a zero-size operand drops
// every update as out of bounds.  The result IS the operand array, so the
// tape aliases the slot (and the taints ride along) rather than emitting an
// entry that happens to compute nothing.
bool IsScatterNoop(mlir::Operation* op) {
  if (op->getNumOperands() != 3 || op->getNumResults() != 1) return false;
  auto empty = [](mlir::Value v) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!t) return false;
    for (int64_t d : t.getShape())
      if (d == 0) return true;
    return false;
  };
  return empty(op->getOperand(2)) || empty(op->getOperand(0));
}

// The three ops that carry regions and become sub-Programs (tape.py
// `_REGION_OPS`).
bool IsControlOp(absl::string_view name) {
  return name == "stablehlo.while" || name == "stablehlo.if" ||
         name == "stablehlo.case";
}

// An ordered-effect token is not a tensor and carries no data; it crosses the
// runtime boundary -- and lives in the executor's environment -- as the EMPTY
// BOOL array `src/metaljax/dtypes.py::token_value` built, which is also the
// buffer jax's runtime hands in for a token parameter
// (`dispatch.RuntimeTokenSet`: `np.zeros(0, np.bool_)`).  Sequencing is the
// tape's own order, so a token is an ordinary value here and the two ops that
// make one are ordinary entries (`kToken`, runtime/host.cc).
constexpr int64_t kTokenShape = 0;

bool IsToken(mlir::Type t) { return mlir::isa<mlir::stablehlo::TokenType>(t); }
bool IsToken(mlir::Value v) { return IsToken(v.getType()); }

// The handle an `async_start` yields.  It is not a value the tape can hold --
// nothing computes on it -- so it never gets a slot; the lowering remembers
// which slots it stands for (`futures_`) and `async_done` reads them back.
bool IsFuture(mlir::Value v) {
  return mlir::isa<mlir::stablehlo::FutureType>(v.getType());
}

// A caller-requested LAYOUT, as jax spells it on main's arguments and results
// (`mhlo.layout_mode`, XLA's minor-to-major order: "{1,0}" is row-major at
// rank 2, "{0,1}" is column-major).  Parsed with XLA's own
// `LayoutMode::FromString`, the parser jaxlib's ifrt side reads the same
// attribute with, so the two can never disagree about what was asked.
//
// Any dense PERMUTATION is honoured, as metadata: a layout says where a
// value's bytes sit and never what the values are, so the tape computes on
// the logical array exactly as it would for the default, the executable
// reports the layout back (`GetParameterLayouts`/`GetOutputLayouts`, which
// jax checks against what it asked for), and the result buffer carries it
// (`ValueSpec::shape`) -- its physical order materialises only when bytes
// leave as bytes (MetalBuffer::Physical).  `layout` stays unset for the
// default order and for "default"; "auto" sets `automatic` and leaves the
// choice to the caller (`AutoResultOrders` for a result, row-major for a
// parameter -- what XLA:CPU picks for an unconstrained one too).
//
// What declines BY NAME is what has no dense-permutation meaning: tiles
// (TPU's layouts; XLA:CPU has none either, and jax refuses tiled explicit
// layouts on cpu/gpu before lowering), a memory space spelled inside the
// layout (`mhlo.memory_kind` is the attribute this backend reads for that),
// and a minor_to_major that is not a permutation of the value's dims.
struct LayoutRequest {
  bool automatic = false;              // "auto": the compiler's choice
  bool user = false;                   // a layout spelled out (even row-major)
  std::optional<xla::Layout> layout;   // a non-default user layout
};

// The dense row-major order at `rank` (minor_to_major descending).
std::vector<int64_t> RowMajorOrder(size_t rank) {
  std::vector<int64_t> order(rank);
  for (size_t i = 0; i < rank; i++) order[i] = static_cast<int64_t>(rank - 1 - i);
  return order;
}

bool IsPermutation(absl::Span<const int64_t> order, size_t rank) {
  if (order.size() != rank) return false;
  std::vector<bool> seen(rank, false);
  for (int64_t d : order) {
    if (d < 0 || static_cast<size_t>(d) >= rank || seen[d]) return false;
    seen[d] = true;
  }
  return true;
}

absl::StatusOr<LayoutRequest> ReadLayoutMode(mlir::Attribute attr, size_t rank,
                                             absl::string_view what) {
  auto s = mlir::dyn_cast_or_null<mlir::StringAttr>(attr);
  if (!s) return LayoutRequest{};
  const std::string text = s.getValue().str();
  if (text.empty()) return LayoutRequest{};
  absl::StatusOr<xla::LayoutMode> mode = xla::LayoutMode::FromString(text);
  if (!mode.ok())
    return Decline(absl::StrCat("a ", what, " layout of '", text,
                                "' (unparseable: ", mode.status().message(),
                                ")"));
  if (mode->mode == xla::LayoutMode::Mode::kAuto)
    return LayoutRequest{/*automatic=*/true, /*user=*/false, std::nullopt};
  if (mode->mode != xla::LayoutMode::Mode::kUserSpecified ||
      !mode->user_layout.has_value())
    return LayoutRequest{};
  // The shared reader (DensePermutationLayout): the default order stays
  // unset -- the default path pays nothing -- and a sub-byte E(bits) is
  // normalized away, exactly as for a buffer's device_layout.  A memory
  // space inside the layout declines here: `mhlo.memory_kind` is what this
  // backend reads for placement.
  absl::StatusOr<std::optional<xla::Layout>> dense = DensePermutationLayout(
      *mode->user_layout, rank, /*host_space_ok=*/false);
  if (!dense.ok())
    return Decline(absl::StrCat("a ", what, " layout of ", text, " (",
                                dense.status().message(), ")"));
  return LayoutRequest{/*automatic=*/false, /*user=*/true, std::move(*dense)};
}

}  // namespace

absl::StatusOr<std::optional<xla::Layout>> DensePermutationLayout(
    const xla::Layout& requested, size_t rank, bool host_space_ok) {
  constexpr absl::string_view kDense =
      "metaljax lays buffers out as dense permutations of their dims: ";
  const auto m2m = requested.minor_to_major();
  if (!IsPermutation(m2m, rank))
    return absl::UnimplementedError(absl::StrCat(
        kDense, "not a permutation of a rank-", rank, " value's dims"));
  if (!requested.tiles().empty())
    return absl::UnimplementedError(absl::StrCat(kDense, "no tiling"));
  if (requested.split_configs_size() > 0 ||
      requested.tail_padding_alignment_in_elements() != 1 ||
      requested.dynamic_shape_metadata_prefix_bytes() != 0 ||
      requested.has_physical_shape())
    return absl::UnimplementedError(absl::StrCat(
        kDense,
        "no split configs, tail padding, dynamic-shape prefix or physical "
        "shape"));
  const int64_t space = requested.memory_space();
  if (space != xla::Layout::kDefaultMemorySpace &&
      !(host_space_ok && space == xla::Layout::kHostMemorySpace))
    return absl::UnimplementedError(absl::StrCat(
        kDense, host_space_ok
                    ? "no memory space but device or host inside the layout"
                    : "no memory space inside a layout (metaljax reads "
                      "mhlo.memory_kind)"));
  if (absl::MakeConstSpan(RowMajorOrder(rank)) == m2m)
    return std::optional<xla::Layout>();
  // minor_to_major alone: E(bits), the (dropped) memory space and the
  // sparse-only index/pointer types do not survive (header comment).
  return std::optional<xla::Layout>(xla::LayoutUtil::MakeLayout(
      std::vector<int64_t>(m2m.begin(), m2m.end())));
}

namespace {

// A caller-requested MEMORY SPACE, as jax spells it on main's arguments and
// results (`mhlo.memory_kind`, and the `annotate_device_placement` custom call
// that carries the same string in a frontend attribute).  Apple silicon's
// memory is unified, so "device" and "pinned_host" name one physical pool and
// the placement costs nothing to honour -- the client exposes both spaces and
// the buffer points at whichever was asked for.  Anything else (XLA also
// spells "unpinned_host") declines BY NAME rather than being ignored: this
// backend has nowhere else to put a buffer, and answering "device" to a
// request it did not serve is what made these annotations silently vanish.
absl::StatusOr<bool> ReadMemoryKind(mlir::Attribute attr,
                                    absl::string_view what) {
  auto s = mlir::dyn_cast_or_null<mlir::StringAttr>(attr);
  if (!s) return false;
  const absl::string_view kind = View(s.getValue());
  if (kind.empty() || kind == kMemoryKind) return false;
  if (kind == kHostMemoryKind) return true;
  return Decline(absl::StrCat("a ", what, " in memory space '", kind,
                              "' (metaljax has '", kMemoryKind, "' and '",
                              kHostMemoryKind, "', one unified pool)"));
}

// Cross-replica collectives (src/metaljax/ops/collectives.py).  This plugin
// exposes exactly ONE device, so every replica group has size 1 and each of
// these degenerates: a reduction over one replica is the value itself, a
// gather concatenates one shard, a permute has nowhere to go, and the two ids
// are zero.  That is what makes jax.pmap and shard_map programs run here.  A
// program compiled for more than one replica cannot reach us -- jax checks the
// device count long before lowering -- and the group-size check below is the
// backstop that says so out loud rather than computing the wrong thing.
bool IsCollectiveOp(absl::string_view name) {
  return name == "stablehlo.all_reduce" || name == "stablehlo.reduce_scatter" ||
         name == "stablehlo.all_gather" || name == "stablehlo.all_to_all" ||
         name == "stablehlo.collective_permute" ||
         name == "stablehlo.collective_broadcast" ||
         name == "stablehlo.replica_id" || name == "stablehlo.partition_id";
}

// --------------------------------------------------------------------------
// custom calls (P9)
// --------------------------------------------------------------------------

// A custom call's `backend_config`, which every target below encodes as a
// short string (jax's `mlir.custom_call(backend_config=...)`).
std::string BackendConfig(mlir::Operation* op) {
  if (auto s = op->getAttrOfType<mlir::StringAttr>("backend_config"))
    return s.getValue().str();
  return "";
}

std::string CallTarget(mlir::Operation* op) {
  if (auto s = op->getAttrOfType<mlir::StringAttr>("call_target_name"))
    return s.getValue().str();
  return "";
}

// The physical order (minor_to_major) an AUTO result ("mhlo.layout_mode" =
// "auto") gets: the one XLA:CPU's simplifier + layout assignment leave its
// producer in, so `out.format.layout` matches the CPU backend's for the
// patterns that decide it.  Nothing moves: the tape's value is the same
// either way and the answer is metadata.  Best effort by construction (it
// models XLA's passes, it does not run them): the rules were fitted to
// XLA:CPU's answers on the probe sets kept under
// logs/jax0120/layouts/round3/autoprobe/ and round4/ (round4/autoprobe/
// README.md has the measured miss rates, on the fitted sets and on sets the
// fit never saw, and every known miss), and a program they miss gets
// row-major or the operand's order -- a different but self-consistent
// layout, never a different value.
//
// A value's order is FORCED (a fixed minor_to_major), FREE (XLA gives it
// whatever its user wants: a constant, a scalar broadcast, anything with
// zero elements -- XLA folds those to constants) or BCAST (a broadcast of
// real data: layout assignment lays a broadcast out to suit its user, so
// inside an elementwise op it is as flexible as FREE, while XLA's simplifier
// keeps it a broadcast through transposes, slices and elementwise ops with
// no other non-constant operand; a broadcast that ends as a result is
// row-major).
//
//   * a result that IS one of main's parameters (through calls, sharding
//     annotations and transposes that compose to the identity, which XLA
//     simplifies away): the parameter's layout.  Anywhere else a parameter
//     reads as ROW-MAJOR whatever its layout -- XLA:CPU relays a non-default
//     parameter at entry and assigns everything downstream from there (an
//     AUTO parameter is row-major to begin with).
//   * `LayoutConstraint` (with_layout_constraint, and what layout-in-types
//     ends every traced result with): the constraint's own result layout.
//   * `transpose`: its operand's order renamed through the permutation (the
//     layout that makes it a bitcast: XLA:CPU's AUTO answer for `x.T`), FREE
//     or BCAST of a FREE or BCAST operand (transpose(broadcast) is a
//     broadcast), and row-major (a) for a transpose XLA folds into the dot
//     it reads -- one that swaps the dot's two free dims, ONE from each
//     operand, behind its batch dims -- and (b) for one that only moves
//     unit dims (its non-unit dims keep their order: XLA makes it a
//     reshape).  A CHAIN of transposes counts as the one transpose it
//     composes to (`(x @ y).T.T` is the dot itself, row-major): the rules
//     apply to the merged one.
//   * an elementwise op (convert, compare, select, clamp, a same-width
//     bitcast_convert included): the order its FORCED same-shaped operands
//     agree on, row-major when they disagree; with none forced, BCAST when
//     exactly one distinct broadcast is among them (XLA sinks the broadcast
//     past the op), row-major for two or more, FREE when all are FREE.
//   * ...except a DIAMOND, which is row-major: an elementwise op that reads a
//     forced value directly AND through another operand computed from it by
//     elementwise ops (`t * sigmoid(t)`, `where(t > 0, t, 0)`, `t * 2 + t`)
//     -- XLA:CPU's layout assignment copies the shared value back to
//     row-major there.  `x + 0`, `x - 0`, `x * 1` and `x / 1` count as `x`,
//     which XLA's simplifier makes them (softplus's `select(x - 0 != x - 0,
//     x + 0, ...)`), and calls are seen through (`jnp.where` is a nested jit).
//     Paths through a reduce or a broadcast do not count (`t - t.mean()`
//     keeps the transpose), nor do two separately traced `x.T`s.  This is
//     what makes jax.nn.silu / softplus / gelu of `x.T` row-major, and relu,
//     sigmoid, tanh, log_softmax transposed, as on CPU.  The ROOT counts as
//     a join too: in `return t, t * 2` the second result is row-major and
//     the first keeps its layout.
//   * `if` / `case`: the branches' returned values combined like an
//     elementwise op's operands (XLA:CPU gives a conditional the layout its
//     branches agree on); a branch that returns a parameter as it stands is
//     FREE (XLA copies it inside the branch).
//   * `slice` of a broadcast or of something FREE: the same (XLA slices the
//     broadcast's operand instead, or folds the constant).
//   * a `func.call` (a nested jit) or a composite: the callee's returned
//     value, its arguments bound to the call's operands -- XLA inlines both.
//     Except a `chlo.erf` / `chlo.tan` composite, which XLA:CPU compiles as
//     one elementwise op (kErf / kTan): an elementwise op here too.
//   * sharding annotations pass through.  So does an optimization barrier
//     whose result main RETURNS as it stands (through calls, annotations and
//     further barriers: `optimization_barrier(x.T)` is transposed), but a
//     barrier result an op READS is row-major (`optimization_barrier(x.T) *
//     1.5`, `optimization_barrier(x.T).T` is the transpose of row-major):
//     what XLA:CPU reports for both (logs/jax0120/layouts/round4/
//     cpu_barrier*.log).
//   * constants, and broadcasts of a scalar or of a FREE value: FREE.
//     A broadcast of an iota stays row-major (XLA folds it into an iota), as
//     does one that only inserts unit dims (`x[None]`: XLA makes it a
//     reshape).
//   * anything else -- a dot, a reduce, a reshape, an iota, a loop -- is
//     row-major, where XLA:CPU lays those out.
//
// A FREE or BCAST result is row-major.  Memoized per function body:
// elementwise DAGs share operands, and a plain walk is exponential.
class AutoResultOrders {
 public:
  AutoResultOrders(mlir::ModuleOp module, mlir::Block& main_block,
                   const std::vector<ValueSpec>& params,
                   std::vector<mlir::Value> returned)
      : module_(module), params_(&params), returned_(std::move(returned)) {
    frames_.emplace_back(&main_block, nullptr, 0);
  }

  std::vector<int64_t> Of(mlir::Value v) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    const size_t rank = type ? static_cast<size_t>(type.getRank()) : 0;
    if (std::optional<unsigned> p = ParamOf(v, 0, 0); p.has_value()) {
      if (*p < params_->size() && (*params_)[*p].layout.has_value()) {
        const auto m2m = (*params_)[*p].layout->minor_to_major();
        return std::vector<int64_t>(m2m.begin(), m2m.end());
      }
      return RowMajorOrder(rank);
    }
    const Ord o = RootOrder(v, 0, 0);
    if (o.kind != Kind::kForced || !IsPermutation(o.m2m, rank) ||
        o.m2m == RowMajorOrder(rank))
      return RowMajorOrder(rank);
    // The diamond at the ROOT: `return t, t * 2` -- a result computed (by
    // elementwise ops) from a value that is itself returned is row-major,
    // and the returned value keeps its own layout.
    for (mlir::Value w : returned_) {
      const mlir::Value target = Forwarded(w);
      if (target == Forwarded(v)) continue;
      if (Order(target, 0, 0).kind != Kind::kForced) continue;
      llvm::SmallPtrSet<mlir::Operation*, 16> seen;
      Inner inner;
      if (Reaches(v, 0, target, 64, seen, inner)) return RowMajorOrder(rank);
    }
    return o.m2m;
  }

 private:
  enum class Kind { kForced, kFree, kBcast };
  struct Ord {
    Kind kind = Kind::kForced;
    std::vector<int64_t> m2m;   // kForced only
    mlir::Value bcast;          // kBcast only: which broadcast it is
  };
  static Ord Forced(std::vector<int64_t> m2m) {
    return Ord{Kind::kForced, std::move(m2m), mlir::Value()};
  }
  static Ord Free() { return Ord{Kind::kFree, {}, mlir::Value()}; }
  static Ord Bcast(mlir::Value b) { return Ord{Kind::kBcast, {}, b}; }

  // One function body being walked: main's (frame 0), or a callee entered
  // through `call`, an op of frame `parent`, whose operands its arguments
  // are.  The caller is NOT always the frame just below: an argument read
  // from frame k resolves to an operand of frame `parent`, and when that
  // operand is itself a call's result, its callee is pushed on top of k
  // while k is still live (`outer2(x.T)` = inner_id(inner_add(u))).  So each
  // frame names its caller; a frame's parent is always below it and outlives
  // it (frames are pushed and popped as a stack).
  struct Frame {
    Frame(mlir::Block* b, mlir::Operation* c, size_t p)
        : block(b), call(c), parent(p) {}
    mlir::Block* block;
    mlir::Operation* call;
    size_t parent;   // frame 0's is itself, never read
    llvm::DenseMap<mlir::Value, Ord> memo;
  };

  static size_t RankOf(mlir::Value v) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    return t ? static_cast<size_t>(t.getRank()) : 0;
  }

  static bool HasZeroElements(mlir::RankedTensorType t) {
    for (int64_t d : t.getShape())
      if (d == 0) return true;
    return false;
  }

  // XLA's simplifier rewrites transpose(dot(a, b)) as a dot of the
  // transposed operands -- dot(b, a) -- when the transpose (`perm`, over the
  // dot's result dims) only swaps the dot's two free dims behind its batch
  // dims and each operand owns exactly ONE of them: the result is then a
  // dot, row-major, with the same batch / free structure.  A matvec's
  // `einsum('ijk,k->ij').T` has both free dims on one side and nothing to
  // swap the operands into, so it stays a transpose (a bitcast).
  static bool FoldsIntoDot(mlir::stablehlo::DotGeneralOp dot,
                           llvm::ArrayRef<int64_t> perm) {
    if (!dot) return false;
    const auto dn = dot.getDotDimensionNumbers();
    const size_t batch = dn.getLhsBatchingDimensions().size();
    const size_t lhs_free = RankOf(dot.getLhs()) - batch -
                            dn.getLhsContractingDimensions().size();
    const size_t rhs_free = RankOf(dot.getRhs()) - batch -
                            dn.getRhsContractingDimensions().size();
    if (lhs_free != 1 || rhs_free != 1) return false;
    const size_t rank = perm.size();
    if (rank != batch + 2) return false;
    for (size_t i = 0; i < batch; i++)
      if (perm[i] != static_cast<int64_t>(i)) return false;
    return perm[batch] == static_cast<int64_t>(batch + 1) &&
           perm[batch + 1] == static_cast<int64_t>(batch);
  }

  // A transpose (`perm`, of a value of type `in`) whose non-unit dims keep
  // their relative order moves only size-1 dims: XLA replaces it with a
  // reshape (which keeps the bytes).
  static bool MovesOnlyUnitDims(mlir::RankedTensorType in,
                                llvm::ArrayRef<int64_t> perm) {
    if (!in) return false;
    int64_t last = -1;
    for (int64_t d : perm) {
      if (in.getDimSize(d) == 1) continue;
      if (d < last) return false;
      last = d;
    }
    return true;
  }

  // An iota, or one reshaped, broadcast or converted: XLA folds a
  // broadcast of it into an iota, which XLA:CPU lays out row-major.
  static bool IsIotaLike(mlir::Value v, int depth) {
    for (; depth < 64; depth++) {
      mlir::Operation* op = v.getDefiningOp();
      if (op == nullptr) return false;
      if (mlir::isa<mlir::stablehlo::IotaOp>(op)) return true;
      if (!mlir::isa<mlir::stablehlo::ReshapeOp,
                     mlir::stablehlo::BroadcastInDimOp,
                     mlir::stablehlo::ConvertOp>(op))
        return false;
      v = op->getOperand(0);
    }
    return false;
  }

  // `chlo.erf` / `chlo.tan`, which XLA's parse hands over as composites but
  // XLA:CPU compiles as one elementwise op (kErf, kTan).
  static bool IsElementwiseComposite(mlir::Operation* op) {
    if (op->getName().getStringRef() != "stablehlo.composite") return false;
    auto name = op->getAttrOfType<mlir::StringAttr>("name");
    return name &&
           (name.getValue() == "chlo.erf" || name.getValue() == "chlo.tan" ||
            name.getValue() == "chlo.cosh" || name.getValue() == "chlo.sinh" ||
            name.getValue() == "chlo.acos" || name.getValue() == "chlo.asin");
  }

  static bool IsElementwiseOp(mlir::Operation* op) {
    if (op == nullptr || op->getNumResults() != 1) return false;
    if (op->hasTrait<mlir::OpTrait::Elementwise>() ||
        mlir::isa<mlir::stablehlo::SelectOp, mlir::stablehlo::ClampOp>(op) ||
        IsElementwiseComposite(op))
      return true;
    return mlir::isa<mlir::stablehlo::BitcastConvertOp>(op) &&
           RankOf(op->getOperand(0)) == RankOf(op->getResult(0));
  }

  // A splat constant equal to `want`, broadcast or not.
  static bool IsSplat(mlir::Value c, double want) {
    for (int i = 0; i < 8; i++) {
      mlir::Operation* op = c.getDefiningOp();
      if (op == nullptr) return false;
      if (auto b = mlir::dyn_cast<mlir::stablehlo::BroadcastInDimOp>(op)) {
        c = b.getOperand();
        continue;
      }
      auto k = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(op);
      if (!k) return false;
      auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(k.getValue());
      if (!dense || !dense.isSplat()) return false;
      if (auto f = mlir::dyn_cast<mlir::FloatType>(dense.getElementType()))
        return dense.getSplatValue<llvm::APFloat>().convertToDouble() == want;
      if (mlir::isa<mlir::IntegerType>(dense.getElementType()))
        return static_cast<double>(
                   dense.getSplatValue<llvm::APInt>().getSExtValue()) == want;
      return false;
    }
    return false;
  }

  // `v` with the identities XLA's simplifier removes peeled off: x + 0,
  // 0 + x, x - 0, x * 1, 1 * x, x / 1.
  static mlir::Value StripIdentity(mlir::Value v) {
    for (int i = 0; i < 16; i++) {
      mlir::Operation* op = v.getDefiningOp();
      if (op == nullptr || op->getNumOperands() != 2) return v;
      const llvm::StringRef name = op->getName().getStringRef();
      mlir::Value a = op->getOperand(0), b = op->getOperand(1);
      if (name == "stablehlo.add" && IsSplat(b, 0)) v = a;
      else if (name == "stablehlo.add" && IsSplat(a, 0)) v = b;
      else if (name == "stablehlo.subtract" && IsSplat(b, 0)) v = a;
      else if (name == "stablehlo.multiply" && IsSplat(b, 1)) v = a;
      else if (name == "stablehlo.multiply" && IsSplat(a, 1)) v = b;
      else if (name == "stablehlo.divide" && IsSplat(b, 1)) v = a;
      else return v;
    }
    return v;
  }

  // A main-frame value with the calls that merely hand back one of their
  // arguments (`jit(lambda z: (z, z * 2))`'s first result) seen through.
  mlir::Value Forwarded(mlir::Value v) {
    for (int i = 0; i < 64; i++) {
      v = StripIdentity(v);
      mlir::Operation* op = v.getDefiningOp();
      if (op == nullptr || IsElementwiseComposite(op)) return v;
      mlir::func::FuncOp callee = CalleeOf(op);
      if (!callee) return v;
      mlir::Operation* ret = callee.getBody().front().getTerminator();
      const unsigned r = mlir::cast<mlir::OpResult>(v).getResultNumber();
      if (ret == nullptr || r >= ret->getNumOperands()) return v;
      auto arg = mlir::dyn_cast<mlir::BlockArgument>(ret->getOperand(r));
      if (!arg || arg.getOwner() != &callee.getBody().front() ||
          arg.getArgNumber() >= op->getNumOperands())
        return v;
      v = op->getOperand(arg.getArgNumber());
    }
    return v;
  }

  // `v` (a value of frame `f`) as XLA sees it once calls are inlined: the
  // identities peeled off and a callee's argument replaced by the caller's
  // operand, frame by frame (`jnp.where` is a call: `_where(p, x, y)`).
  // `f` comes back as the frame the answer lives in.
  mlir::Value Canon(mlir::Value v, size_t& f) const {
    for (int i = 0; i < 128; i++) {
      v = StripIdentity(v);
      auto arg = mlir::dyn_cast<mlir::BlockArgument>(v);
      if (!arg || f == 0 || arg.getOwner() != frames_[f].block) return v;
      mlir::Operation* call = frames_[f].call;
      if (arg.getArgNumber() >= call->getNumOperands()) return v;
      v = call->getOperand(arg.getArgNumber());
      f = frames_[f].parent;
    }
    return v;
  }

  // Callees a `Reaches` walk has stepped INTO (through a call's result), so
  // their arguments can be mapped back to that call's operands.
  using Inner = std::vector<std::pair<mlir::Block*, mlir::Operation*>>;

  // Whether `from` (of frame `f`) is computed from `target` through
  // elementwise ops only -- calls inlined, as XLA does (`jnp.clip`,
  // `jnp.where` are nested jits).
  bool Reaches(mlir::Value from, size_t f, mlir::Value target, int budget,
               llvm::SmallPtrSet<mlir::Operation*, 16>& seen, Inner& inner) {
    if (budget <= 0) return false;
    from = StripIdentity(from);
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(from)) {
      if (!inner.empty() && arg.getOwner() == inner.back().first) {
        const auto entered = inner.back();
        if (arg.getArgNumber() >= entered.second->getNumOperands())
          return false;
        inner.pop_back();
        const bool r =
            Reaches(entered.second->getOperand(arg.getArgNumber()), f, target,
                    budget - 1, seen, inner);
        inner.push_back(entered);
        return r;
      }
      if (inner.empty()) from = Canon(from, f);
    }
    if (from == target) return true;
    mlir::Operation* op = from.getDefiningOp();
    if (op == nullptr || !seen.insert(op).second) return false;
    if (!IsElementwiseOp(op)) {
      mlir::func::FuncOp callee = CalleeOf(op);
      if (!callee || inner.size() > 16) return false;
      mlir::Block& body = callee.getBody().front();
      mlir::Operation* ret = body.getTerminator();
      const unsigned r = mlir::cast<mlir::OpResult>(from).getResultNumber();
      if (ret == nullptr || r >= ret->getNumOperands()) return false;
      inner.emplace_back(&body, op);
      const bool hit =
          Reaches(ret->getOperand(r), f, target, budget - 1, seen, inner);
      inner.pop_back();
      return hit;
    }
    for (mlir::Value operand : op->getOperands())
      if (Reaches(operand, f, target, budget - 1, seen, inner)) return true;
    return false;
  }

  // The callee a `func.call` or a composite enters, or null.
  mlir::func::FuncOp CalleeOf(mlir::Operation* op) {
    mlir::FlatSymbolRefAttr ref;
    if (auto call = mlir::dyn_cast<mlir::func::CallOp>(op))
      ref = call.getCalleeAttr();
    else if (op->getName().getStringRef() == "stablehlo.composite")
      ref = op->getAttrOfType<mlir::FlatSymbolRefAttr>("decomposition");
    if (!ref) return nullptr;
    auto callee = module_.lookupSymbol<mlir::func::FuncOp>(ref.getValue());
    if (!callee || callee.getBody().empty()) return nullptr;
    return callee;
  }

  // Which of main's parameters `v` IS, after XLA's simplifier has inlined
  // calls, dropped sharding annotations and folded transposes that compose
  // to the identity -- or nullopt when it is anything else.
  std::optional<unsigned> ParamOf(mlir::Value v, size_t f, int depth) {
    if (depth > 512) return std::nullopt;
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      if (arg.getOwner() != frames_[f].block) return std::nullopt;
      if (f == 0) return arg.getArgNumber();
      mlir::Operation* call = frames_[f].call;
      if (arg.getArgNumber() >= call->getNumOperands()) return std::nullopt;
      return ParamOf(call->getOperand(arg.getArgNumber()), frames_[f].parent,
                     depth + 1);
    }
    mlir::Operation* op = v.getDefiningOp();
    if (op == nullptr) return std::nullopt;
    const unsigned r = mlir::cast<mlir::OpResult>(v).getResultNumber();
    const llvm::StringRef name = op->getName().getStringRef();
    const std::string target =
        mlir::isa<mlir::stablehlo::CustomCallOp>(op) ? CallTarget(op) : "";
    if (name == "sdy.sharding_constraint" || name == "sdy.reshard" ||
        name == "stablehlo.optimization_barrier" || target == "Sharding" ||
        target == "annotate_device_placement") {
      if (r >= op->getNumOperands()) return std::nullopt;
      return ParamOf(op->getOperand(r), f, depth + 1);
    }
    if (mlir::func::FuncOp callee = CalleeOf(op)) {
      if (frames_.size() > 64) return std::nullopt;
      mlir::Block& body = callee.getBody().front();
      mlir::Operation* ret = body.getTerminator();
      if (ret == nullptr || r >= ret->getNumOperands()) return std::nullopt;
      frames_.emplace_back(&body, op, f);
      std::optional<unsigned> p =
          ParamOf(ret->getOperand(r), frames_.size() - 1, depth + 1);
      frames_.pop_back();
      return p;
    }
    if (auto t = mlir::dyn_cast<mlir::stablehlo::TransposeOp>(op)) {
      // Compose the chain of transposes down to its first non-transpose.
      std::vector<int64_t> perm(t.getPermutation().begin(),
                                t.getPermutation().end());
      mlir::Value src = t.getOperand();
      while (auto inner =
                 src.getDefiningOp<mlir::stablehlo::TransposeOp>()) {
        const llvm::ArrayRef<int64_t> p = inner.getPermutation();
        if (p.size() != perm.size()) return std::nullopt;
        // outer result dim j = inner result dim perm[j] = src dim p[perm[j]]
        for (int64_t& d : perm) d = p[d];
        src = inner.getOperand();
      }
      for (size_t j = 0; j < perm.size(); j++)
        if (perm[j] != static_cast<int64_t>(j)) return std::nullopt;
      return ParamOf(src, f, depth + 1);
    }
    return std::nullopt;
  }

  // Several values that must share one layout (an elementwise op's
  // same-shaped operands, a conditional's branch results), as the header
  // says: forced orders agree or give row-major; flexible ones defer.
  static Ord Combine(const std::vector<Ord>& parts, size_t rank) {
    std::optional<std::vector<int64_t>> forced;
    llvm::SmallVector<mlir::Value, 2> bcasts;   // distinct broadcasts
    for (const Ord& o : parts) {
      if (o.kind == Kind::kForced) {
        if (!forced.has_value()) {
          forced = o.m2m;
        } else if (*forced != o.m2m) {
          return Forced(RowMajorOrder(rank));
        }
      } else if (o.kind == Kind::kBcast &&
                 !llvm::is_contained(bcasts, o.bcast)) {
        bcasts.push_back(o.bcast);
      }
    }
    if (forced.has_value()) return Forced(std::move(*forced));
    if (bcasts.size() == 1) return Bcast(bcasts.front());
    if (bcasts.size() > 1) return Forced(RowMajorOrder(rank));
    return Free();
  }

  // The header's DIAMOND: one operand (identities peeled) is a FORCED value
  // that another operand is computed from through elementwise ops.
  bool IsDiamond(const std::vector<mlir::Value>& operands, size_t f,
                 int depth) {
    for (size_t i = 0; i < operands.size(); i++) {
      size_t fd = f;
      const mlir::Value direct = Canon(operands[i], fd);
      if (Order(direct, fd, depth + 1).kind != Kind::kForced) continue;
      for (size_t j = 0; j < operands.size(); j++) {
        size_t fo = f;
        if (j == i || Canon(operands[j], fo) == direct) continue;
        llvm::SmallPtrSet<mlir::Operation*, 16> seen;
        Inner inner;
        if (Reaches(operands[j], f, direct, 64, seen, inner)) return true;
      }
    }
    return false;
  }

  // The order of a value main RETURNS as it stands: Order's, except that an
  // optimization barrier passes its operand's order through here (see the
  // header) -- followed through calls (a callee's returned value, a callee
  // argument back to its call's operand), sharding annotations and further
  // barriers, as XLA sees the root once calls are inlined.
  Ord RootOrder(mlir::Value v, size_t f, int depth) {
    if (depth > 64) return Order(v, f, depth);
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      if (f == 0 || arg.getOwner() != frames_[f].block)
        return Order(v, f, depth);
      mlir::Operation* call = frames_[f].call;
      if (arg.getArgNumber() >= call->getNumOperands())
        return Order(v, f, depth);
      return RootOrder(call->getOperand(arg.getArgNumber()), frames_[f].parent,
                       depth + 1);
    }
    mlir::Operation* op = v.getDefiningOp();
    if (op == nullptr) return Order(v, f, depth);
    const unsigned r = mlir::cast<mlir::OpResult>(v).getResultNumber();
    const llvm::StringRef name = op->getName().getStringRef();
    const std::string target =
        mlir::isa<mlir::stablehlo::CustomCallOp>(op) ? CallTarget(op) : "";
    if (name == "stablehlo.optimization_barrier" ||
        name == "sdy.sharding_constraint" || name == "sdy.reshard" ||
        target == "Sharding" || target == "annotate_device_placement") {
      if (r >= op->getNumOperands()) return Order(v, f, depth);
      return RootOrder(op->getOperand(r), f, depth + 1);
    }
    mlir::func::FuncOp callee =
        IsElementwiseComposite(op) ? nullptr : CalleeOf(op);
    if (!callee || frames_.size() > 64) return Order(v, f, depth);
    mlir::Block& body = callee.getBody().front();
    mlir::Operation* ret = body.getTerminator();
    if (ret == nullptr || r >= ret->getNumOperands()) return Order(v, f, depth);
    frames_.emplace_back(&body, op, f);
    Ord o = RootOrder(ret->getOperand(r), frames_.size() - 1, depth + 1);
    frames_.pop_back();
    return o;
  }

  // `f` indexes `frames_`; nothing here holds a Frame reference across a
  // push_back, so the vector may reallocate freely.
  Ord Order(mlir::Value v, size_t f, int depth) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    const size_t rank = type ? static_cast<size_t>(type.getRank()) : 0;
    const std::vector<int64_t> order = RowMajorOrder(rank);
    if (!type || depth > 512) return Forced(order);
    if (auto it = frames_[f].memo.find(v); it != frames_[f].memo.end())
      return it->second;
    auto done = [&](Ord o) {
      if (o.kind == Kind::kForced && !IsPermutation(o.m2m, rank))
        o = Forced(order);
      frames_[f].memo[v] = o;
      return o;
    };
    // Zero elements: XLA's simplifier replaces the value with a constant.
    if (HasZeroElements(type)) return done(Free());
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      const unsigned n = arg.getArgNumber();
      if (arg.getOwner() != frames_[f].block) return done(Forced(order));
      if (f == 0) return done(Forced(order));   // as XLA:CPU relays it
      mlir::Operation* call = frames_[f].call;
      if (n >= call->getNumOperands()) return done(Forced(order));
      return done(Order(call->getOperand(n), frames_[f].parent, depth + 1));
    }
    mlir::Operation* op = v.getDefiningOp();
    if (op == nullptr) return done(Forced(order));
    const unsigned result_index =
        mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (mlir::isa<mlir::stablehlo::CustomCallOp>(op)) {
      const std::string target = CallTarget(op);
      if (target == "LayoutConstraint") {
        auto layouts = op->getAttrOfType<mlir::ArrayAttr>("result_layouts");
        if (layouts && result_index < layouts.size()) {
          if (auto dense = mlir::dyn_cast<mlir::DenseIntElementsAttr>(
                  layouts[result_index])) {
            std::vector<int64_t> m2m;
            for (const llvm::APInt& d : dense.getValues<llvm::APInt>())
              m2m.push_back(d.getSExtValue());
            return done(Forced(std::move(m2m)));
          }
        }
        return done(Forced(order));
      }
      if ((target == "Sharding" || target == "annotate_device_placement") &&
          result_index < op->getNumOperands())
        return done(Order(op->getOperand(result_index), f, depth + 1));
      return done(Forced(order));
    }
    const llvm::StringRef name = op->getName().getStringRef();
    // The aliases the lowering itself treats as the identity, operand i to
    // result i (Lowering::LowerOp's `return list(ins)` group).  A barrier's
    // result read by an op is row-major; returned, it is RootOrder's.
    if (name == "stablehlo.optimization_barrier") return done(Forced(order));
    if (name == "sdy.sharding_constraint" || name == "sdy.reshard") {
      if (result_index >= op->getNumOperands()) return done(Forced(order));
      return done(Order(op->getOperand(result_index), f, depth + 1));
    }
    // A nested jit (`func.call`) or a composite's decomposition: XLA inlines
    // both before it assigns layouts.  (Not the elementwise composites: see
    // IsElementwiseComposite, handled with the elementwise ops below.)
    mlir::func::FuncOp callee =
        IsElementwiseComposite(op) ? nullptr : CalleeOf(op);
    if (callee) {
      if (frames_.size() > 64) return done(Forced(order));
      mlir::Block& body = callee.getBody().front();
      mlir::Operation* ret = body.getTerminator();
      if (ret == nullptr || result_index >= ret->getNumOperands())
        return done(Forced(order));
      // A fresh frame per call SITE: the callee's values mean different
      // things under different arguments, so its memo cannot be shared.
      frames_.emplace_back(&body, op, f);
      Ord o =
          Order(ret->getOperand(result_index), frames_.size() - 1, depth + 1);
      frames_.pop_back();
      return done(std::move(o));
    }
    // A conditional: the layout its branches' results agree on.
    if (mlir::isa<mlir::stablehlo::IfOp, mlir::stablehlo::CaseOp>(op)) {
      std::vector<Ord> parts;
      for (mlir::Region& region : op->getRegions()) {
        if (region.empty()) continue;
        mlir::Operation* ret = region.front().getTerminator();
        if (ret == nullptr || result_index >= ret->getNumOperands())
          return done(Forced(order));
        const mlir::Value r = ret->getOperand(result_index);
        // A branch that returns a PARAMETER takes whatever layout the
        // conditional gets: XLA:CPU copies an operand only a conditional
        // uses inside the branch (layout_assignment.cc).
        if (ParamOf(r, f, depth + 1).has_value()) {
          parts.push_back(Free());
          continue;
        }
        parts.push_back(Order(r, f, depth + 1));
      }
      if (parts.empty()) return done(Forced(order));
      Ord o = Combine(parts, rank);
      // A conditional's result is a buffer of its own: a broadcast does not
      // survive it as a broadcast.
      if (o.kind == Kind::kBcast) o = Forced(order);
      return done(std::move(o));
    }
    if (mlir::isa<mlir::stablehlo::ConstantOp>(op)) return done(Free());
    if (auto b = mlir::dyn_cast<mlir::stablehlo::BroadcastInDimOp>(op)) {
      if (RankOf(b.getOperand()) == 0) return done(Free());
      if (IsIotaLike(b.getOperand(), 0)) return done(Forced(order));
      const Ord in = Order(b.getOperand(), f, depth + 1);
      if (in.kind == Kind::kFree) return done(Free());
      if (in.kind == Kind::kBcast) return done(Bcast(in.bcast));
      // One that only inserts unit dims (`x[None]`, keepdims) is a reshape
      // to XLA's simplifier, and a reshape is laid out row-major.
      auto ot = mlir::dyn_cast<mlir::RankedTensorType>(b.getOperand().getType());
      if (ot && ot.hasStaticShape() && type.hasStaticShape() &&
          ot.getNumElements() == type.getNumElements())
        return done(Forced(order));
      return done(Bcast(v));
    }
    if (auto s = mlir::dyn_cast<mlir::stablehlo::SliceOp>(op)) {
      const Ord in = Order(s.getOperand(), f, depth + 1);
      if (in.kind != Kind::kForced) return done(in);
      return done(Forced(order));
    }
    if (mlir::isa<mlir::stablehlo::TransposeOp>(op)) {
      // The whole CHAIN of transposes ending here, merged into ONE transpose
      // of the first value that is not one -- XLA:CPU answers as if its
      // simplifier merged the chain before folding anything into a dot:
      // `(x @ y).T.T` is the dot itself (row-major), and a batched dot's
      // `.transpose(0, 2, 1).transpose(1, 0, 2)` is the merged (2, 0, 1),
      // which no dot absorbs (logs/jax0120/layouts/round4/cpu_tchain.log).
      // The merged transpose then takes the rules above: the identity is
      // its source, a fold into the dot or a move of unit dims only is
      // row-major, and anything else a bitcast -- its dims sit in the
      // physical order the source's did.
      mlir::Value src = v;
      std::vector<int64_t> acc = RowMajorOrder(rank);   // result dim j is
      std::reverse(acc.begin(), acc.end());             // source dim acc[j]
      const std::vector<int64_t> identity = acc;
      int links = 0;
      while (auto c = src.getDefiningOp<mlir::stablehlo::TransposeOp>()) {
        const llvm::ArrayRef<int64_t> perm = c.getPermutation();
        if (perm.size() != rank || ++links > 64) return done(Forced(order));
        // this link's result dim j is its operand's dim perm[j], so the
        // outer result's dim j is that operand's perm[acc[j]]
        for (int64_t& d : acc) d = perm[d];
        src = c.getOperand();
      }
      const Ord in = Order(src, f, depth + 1);
      if (in.kind != Kind::kForced) return done(in);
      if (acc == identity) return done(in);
      if (FoldsIntoDot(src.getDefiningOp<mlir::stablehlo::DotGeneralOp>(),
                       acc) ||
          MovesOnlyUnitDims(
              mlir::dyn_cast<mlir::RankedTensorType>(src.getType()), acc))
        return done(Forced(order));
      if (in.m2m.size() != rank) return done(Forced(order));
      std::vector<int64_t> inv(rank, 0);
      for (size_t j = 0; j < rank; j++) inv[acc[j]] = static_cast<int64_t>(j);
      std::vector<int64_t> out(rank);
      for (size_t i = 0; i < rank; i++) out[i] = inv[in.m2m[i]];
      return done(Forced(std::move(out)));
    }
    // A same-width bitcast_convert keeps the shape (a width change adds or
    // drops a dim: row-major below).
    if (IsElementwiseOp(op)) {
      std::vector<Ord> parts;
      std::vector<mlir::Value> same;
      for (mlir::Value operand : op->getOperands()) {
        auto ot = mlir::dyn_cast<mlir::RankedTensorType>(operand.getType());
        if (!ot || ot.getShape() != type.getShape()) continue;
        parts.push_back(Order(operand, f, depth + 1));
        same.push_back(operand);
      }
      Ord o = Combine(parts, rank);
      if (o.kind == Kind::kForced && o.m2m != order && IsDiamond(same, f, depth))
        o = Forced(order);
      return done(std::move(o));
    }
    return done(Forced(order));
  }

  mlir::ModuleOp module_;
  const std::vector<ValueSpec>* params_;
  std::vector<mlir::Value> returned_;   // main's returned values
  std::vector<Frame> frames_;
};

// Call target -> which factorization it runs on the HOST
// (src/metaljax/ops/lapack.py's `TARGETS`, the entries this plugin serves).
//
// On platform `metal` jax emits `Qr` and
// `ProductOfElementaryHouseholderReflectors` from its own generic QR rule --
// that is every jnp.linalg.qr, every lstsq, and jax.nn.initializers.orthogonal
// -- and the `metaljax_*` names from the rules
// src/jax_plugins/metal/__init__.py registers for the primitives jax has NO
// platform-independent lowering for (eigh, svd, eig, schur, hessenberg,
// tridiagonal), for the two solves whose `perturb_singular` no StableHLO op
// can carry, and for LU and its pivots-to-permutation sweep (every shape
// since 0.12.0: notes/host-lu-2026-11.md).
//
// The `lapack_*geqrf/orgqr_ffi` names are jax's CPU QR targets; they reach
// this plugin only inside a deserialized artifact, and their result
// conventions match our kQr/kOrgqr, so serving them is free.  The eigh/svd/
// eig FFI targets (`lapack_ssyevd_ffi` and friends) are DELIBERATELY ABSENT:
// their conventions differ (a trailing `info` result, iteration workspaces),
// jax never emits them for platform `metal`, and nothing in the suite can
// reach them -- an implementation here would be permanently untested layout
// code whose failure mode is silently transposed results the day some jax
// version starts emitting them.  Absent means they decline BY NAME, which is
// the honest answer until a reachable consumer exists.
const absl::flat_hash_map<std::string, HostLinalg>& HostTargets() {
  static const auto* table = new absl::flat_hash_map<std::string, HostLinalg>{
      {"stablehlo.cholesky", HostLinalg::kCholesky},
      {"stablehlo.triangular_solve", HostLinalg::kTriangularSolve},
      {"Qr", HostLinalg::kQr},
      {"lapack_sgeqrf_ffi", HostLinalg::kQr},
      {"lapack_cgeqrf_ffi", HostLinalg::kQr},
      {"ProductOfElementaryHouseholderReflectors", HostLinalg::kOrgqr},
      {"lapack_sorgqr_ffi", HostLinalg::kOrgqr},
      {"lapack_cungqr_ffi", HostLinalg::kOrgqr},
      {"metaljax_eigh", HostLinalg::kEigh},
      {"metaljax_svd", HostLinalg::kSvd},
      {"metaljax_eig", HostLinalg::kEig},
      {"metaljax_lu", HostLinalg::kLu},
      {"metaljax_schur", HostLinalg::kSchur},
      {"metaljax_hessenberg", HostLinalg::kHessenberg},
      {"metaljax_tridiagonal", HostLinalg::kTridiagonal},
      {"metaljax_triangular_solve", HostLinalg::kTriangularSolve},
      {"metaljax_tridiagonal_solve", HostLinalg::kTridiagonalSolve},
      {"metaljax_lu_pivots_to_permutation",
       HostLinalg::kLuPivotsToPermutation},
  };
  return *table;
}

// The custom call jax's callback lowerings emit on this platform
// (src/jax_plugins/metal/__init__.py `_register_callback_lowerings`), whose
// `backend_config` is the index of a Python callable in that module's registry.
constexpr absl::string_view kCallbackTarget = "metaljax_callback";

// Whether this op computes on the host -- the question `BlockIsPure` asks, and
// the reason `interpreter.custom_call_host_hook` exists on the Python side.
// Structural: the two StableHLO ops whose handler is a host one, plus any
// custom call whose target is in the table above.
bool IsHostOp(mlir::Operation* op) {
  const absl::string_view name = View(op->getName().getStringRef());
  if (name == "stablehlo.cholesky" || name == "stablehlo.triangular_solve")
    return true;
  if (name != "stablehlo.custom_call") return false;
  const std::string target = CallTarget(op);
  // P13: jax's own callbacks run the USER's Python, which is as host-bound as
  // a LAPACK call and impure besides.
  return target == kCallbackTarget || HostTargets().contains(target);
}

// Reduce monoids: body op -> kind, mirroring tape.py's _REDUCE_KINDS and
// _BOOL_REDUCE_KINDS.  Which table applies is decided by the input element
// type, which is static in the IR.
std::optional<int64_t> ReduceKind(absl::string_view body_op, bool is_bool) {
  if (is_bool) {
    if (body_op == "stablehlo.or") return 4;
    if (body_op == "stablehlo.and") return 5;
    if (body_op == "stablehlo.add") return 4;  // or on i1 sometimes adds
    return std::nullopt;
  }
  if (body_op == "stablehlo.add") return 0;
  if (body_op == "stablehlo.multiply") return 1;
  if (body_op == "stablehlo.maximum") return 2;
  if (body_op == "stablehlo.minimum") return 3;
  return std::nullopt;
}

// Whether XLA:CPU returns a ONE-ELEMENT window's input x for an identity
// init of ReduceKind `kind` on element type `el` -- the types whose unit
// windows LowerReduceWindow may fold to a reshape.  x itself, bitwise,
// except that for the f16 product the fold hands a signalling NaN back as
// it came where CPU, computing 1 * x, quiets it (pinned; identical on
// 0.11.9, whose 1 * x on Metal does not quiet it either); and, for a float
// or complex sum, only for a +0 init (`IsPositiveZeroInit`) and where
// `FoldIsCpuInput` says so.  XLA's
// HandleReduceWindow turns a 1x1 window (no stride, base OR window
// dilation) with an add / min / max body into op(x, broadcast(init)),
// which HandleAdd / HandleMaximum / HandleMinimum then reduce to x -- but
// XLA:CPU runs float normalization FIRST: bf16 and float8_e8m0fnu are
// computed in f32 and the other floats
// narrower than 16 bits in f16, so the body there reads convert(op(convert,
// convert)), the rule does not match, and CPU computes init op x in the
// wider type (-0 + 0 is +0 for a sum; FTZ flushes a bf16 denormal through
// f32 even for a max), which the windowed arm computes too.  A product is
// outside the rule on every type: CPU computes 1 * x, which is x on the
// integers and on f16 (an f16 denormal is an f32 normal; a signalling NaN
// comes back quiet), but flushes an f32 denormal (FTZ) and is not x at a
// complex pole.  So: integers and pred for every kind, f32 for add / min /
// max, f16 for those and the product, complex64 for the sum (a float or
// complex sum with a +0 init alone, the one zero HandleAdd drops); measured
// per dtype and kind against CPU in
// ~/.cache/metaljax-bench/logs/jax0120/int1/round4/probe_unit-*.log.
bool CpuUnitWindowIsInput(mlir::Type el, int64_t kind) {
  if (mlir::isa<mlir::IntegerType>(el)) return true;
  if (el.isF32()) return kind == 0 || kind == 2 || kind == 3;
  if (el.isF16()) return kind >= 0 && kind <= 3;
  if (auto ct = mlir::dyn_cast<mlir::ComplexType>(el))
    return kind == 0 && ct.getElementType().isF32();
  return false;
}

// Defined further down, next to `Lowering::SeeThrough` (the walk across
// the call boundaries XLA's inlining removes); declared here for the folds'
// classifier below and for MslPlanFor.
namespace {
mlir::Block* SplicedBlock(mlir::ModuleOp module, mlir::Operation* op);
mlir::Value SeeThroughCalls(mlir::ModuleOp module, mlir::Value v,
                            std::vector<mlir::Operation*>* calls,
                            bool* one_use, bool loop_carries);
int64_t StaticNumel(mlir::Value v);
bool MaySubnormalF32(mlir::ModuleOp module, mlir::Value v, int depth = 0);
}  // namespace

// Whether `v` is an argument of the program MOVED -- through reshape,
// transpose, reverse, slice, dynamic_slice, a bitcast_convert that keeps the
// element count, a broadcast_in_dim that does too (any broadcast, when `v`
// has one element), and the identity aliases -- and nothing else.  Then its
// bits are the argument's on both backends, and XLA:CPU cannot see it as
// the broadcast of a scalar: past one element no op on the way reads an
// element of the argument twice, and a `v` of one element XLA reshapes
// instead of broadcasting.  HandleBroadcast does that to a broadcast with
// as many elements as its operand directly, and to one with more through
// its scalar rule: a scalar's broadcast that feeds a slice, dynamic slice,
// transpose, reverse or reshape becomes the broadcast of that scalar to the
// user's shape (bcast(s, (4, 1))[:1], bcast(s, (4, 3)).T[:1, :1]), which the
// simplifier's fixpoint then reshapes -- measured over those forms in
// ~/.cache/metaljax-bench/logs/jax0120/int1-review5b-semantics/logs/
// probe_s5b-*.log (group A).
//
// The walk crosses the call boundaries the lowering inlines -- jax wraps
// cumsum, where, clip, ... in private functions, and XLA:CPU inlines them
// before it simplifies -- and the sharding annotations XLA:CPU strips
// before it simplifies (metal_alias.h `IsShardingAlias`), through
// `SeeThroughCalls` from `calls`, the splices around `v` (the lowering's
// `inline_ops_`, outermost first).  Not a while loop's carry, invariant or
// not: a region argument is not the program argument here, and the folds
// over one keep 0.11.9's body(init, x).
bool MovesProgramArgument(mlir::ModuleOp module, mlir::Value v,
                          std::vector<mlir::Operation*> calls) {
  const int64_t top = StaticNumel(v);
  const bool one = top >= 0 && top <= 1;
  for (int hops = 0; hops < 64; hops++) {
    v = SeeThroughCalls(module, v, &calls, /*one_use=*/nullptr,
                        /*loop_carries=*/false);
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      if (!calls.empty()) return false;
      auto fn = mlir::dyn_cast<mlir::func::FuncOp>(
          arg.getOwner()->getParentOp());
      return fn && fn.getSymName() == "main" &&
             mlir::isa<mlir::ModuleOp>(fn->getParentOp());
    }
    mlir::Operation* def = v.getDefiningOp();
    if (mlir::isa<mlir::stablehlo::BroadcastInDimOp,
                  mlir::stablehlo::BitcastConvertOp>(def)) {
      const int64_t vn = StaticNumel(v);
      const int64_t on = StaticNumel(def->getOperand(0));
      if (vn < 0 || on < 0 ||
          (vn != on &&
           !(one && mlir::isa<mlir::stablehlo::BroadcastInDimOp>(def))))
        return false;
    } else if (IsIdentityAlias(def)) {
      // The aliases `SeeThroughCalls` keeps (optimization_barrier,
      // LayoutConstraint): XLA keeps them too, and they move the same bits.
      v = def->getOperand(mlir::cast<mlir::OpResult>(v).getResultNumber());
      continue;
    } else if (!mlir::isa<mlir::stablehlo::ReshapeOp,
                          mlir::stablehlo::TransposeOp,
                          mlir::stablehlo::ReverseOp, mlir::stablehlo::SliceOp,
                          mlir::stablehlo::DynamicSliceOp>(def)) {
      return false;
    }
    v = def->getOperand(0);
  }
  return false;
}

// Whether a fold that hands a FLOAT or COMPLEX operand back as its result
// may be taken -- a one-element sum window (x for 0 + x), a rank-0
// reduce_window (x for body(init, x)), a reduce whose result has as many
// elements as its operand (x for init op x, any body): whether XLA:CPU's
// answer there is x, bit for bit, as a move of the same bits on Metal.
// Three things make CPU's answer something else, which 0.11.9 computed
// (body(init, x) on Metal: -0 + 0 is +0, its add flushes a denormal) and,
// wherever x is not the program argument, matched by coincidence:
//  * HandleReduceWindow's "cumsum-like reduce-window on broadcasted
//    constants" block runs BEFORE its 1x1 rule, and returns early -- the
//    window kept and computed -- when the operand is (through reshape,
//    same-type bitcast, convert, slice, copy) the broadcast of a scalar that
//    is not a constant, the init a constant zero and the body an add
//    (algebraic_simplifier.cc).  Which operands XLA sees that way depends on
//    its whole simplifier: every elementwise op it sinks a broadcast
//    through, a select on a constant predicate, a slice of a concatenate, a
//    dynamic_update_slice that overwrites everything, sharding annotations
//    it strips -- and a scalar computed from constants that constant
//    folding skips (cholesky and triangular_solve, which XLA:CPU expands
//    into while loops) is not a constant to it.
//  * When x is COMPUTED, Metal's x and CPU's can differ at zero and among
//    the denormals: CPU flushes denormals in every op it computes and some
//    Metal kernels pass them through (tan, log1p, max, min), MLX's max / min
//    return their second operand on a signed-zero tie where CPU's follow
//    IEEE (max(0., -0.) is -0 on Metal, +0 on CPU: jnp.clip, jnp.maximum,
//    x * (x > 0)), and the CPU compile folds constant arithmetic with IEEE
//    semantics (max(0., full(-0.)) is a literal +0 there).  body(init, x) on
//    Metal can hide those differences (-0 + 0 is +0, the add flushes the
//    denormal, a max with a +0 init returned +0 for -0) where the fold
//    shows them.
//  * When x is a LITERAL on CPU (a constant, even one reached through moves
//    alone), XLA's HandleConstant turns an R1 literal that compares equal
//    to 0, 1, 2, ... into an iota, which reads +0 where the literal had -0
//    (a gather from the constant table [-0., 1.] reads +0 there) -- and
//    constant folding builds such a literal out of the fold's result
//    downstream (a reshape to R1, a concatenate or stack with another
//    constant), a splat jnp.full((1, 1), -0.) included.
// So a float or complex fold is taken only over the program argument moved
// (`MovesProgramArgument`: u[:, None], a slice or transpose of it, the same
// under a sharding constraint or set_mesh) -- not over a constant, a region
// argument (loop carries) or a computed value, where the arms below compute
// body(init, x) as 0.11.9 did.  The cost: forms where CPU's answer IS x get
// 0.11.9's body(init, x) too -- uniform operands (an expanding broadcast,
// clip of a broadcast), the argument through any elementwise op
// (u[:, None] * 2, -u, a where= mask), loop carries, constants, in a
// reduce a non-identity init over any of those, and every program called
// through a jax.export round trip, whose call_exported wraps each argument
// in a shape-refining `stablehlo.convert` that is a same-type identity once
// refined -- not a move here, so no float fold fires there
// (int1-review5c-regression/ir_export_call.log).  The max, min and product
// reduces decline the same way.  With any init but the identity their arm
// can match CPU where the fold does not (lax.reduce(jnp.maximum(0., x), 0.,
// lax.max, ...) of x = -0 over a unit dim: CPU +0, a fold -0, 0.11.9 +0).
// With the identity init that costs measured rows instead: the fold matched
// CPU where the arm does not on a max, min or argmax of a bf16 denormal
// broadcast over a unit dim (the arm flushes it) and on complex64 products
// of computed values ((1, 0) * x loses a -0 imaginary part), and no such row
// was worse than 0.11.9 under the fold (int1-review5b-regression/
// identity-init-cost-rows.log).  They stay declined all the same: the arm
// flushes a bf16 denormal, so over a COMPUTED one that CPU's FTZ flushed and
// Metal's op kept, only the arm would give CPU's answer -- not measured
// either way.
// Measured on XLA:CPU form by form: ~/.cache/metaljax-bench/logs/jax0120/
// int1/round5/cpu_forms5.log (the expanding broadcast:
// int1/round4b/cpu_forms.log); the computed and constant operands in
// int1-review5-semantics/table3-94139d67-55adf5f5-c8577cab.log and
// int1-review5-regression/probe_rv5raw-*.log; the literal
// canonicalizations, the rank-0 window and the non-identity inits in
// int1/round5/r5b/probe-logs/probe_r5b_const-*.log and
// probe_r5b_more-*.log.
// Whether `v` is a `stablehlo.complex(re, im)` -- through the moves
// `MovesProgramArgument` allows (no broadcast), the calls XLA inlines and the
// identity aliases.  XLA:CPU's simplifier does not see a broadcast through
// kComplex, so HandleReduceWindow's "cumsum-like ... on broadcasted
// constants" block never claims such an operand and its 1x1 rule hands back
// x, bit for bit: measured on both jax pins, `cumsum(complex(re(b), im(b)))`
// of a broadcast b = -0 - 0j is -0 - 0j on XLA:CPU (port probes/c64forms.txt),
// where 0 + x is +0 + 0j.  jax 0.12.1 makes this the everyday case: a complex
// times a real scalar is now `complex(re * s, im * s)` (jax 7c57966), not a
// complex multiply.
bool IsComplexOfParts(mlir::ModuleOp module, mlir::Value v,
                      std::vector<mlir::Operation*> calls) {
  const int64_t top = StaticNumel(v);
  for (int hops = 0; hops < 64; hops++) {
    v = SeeThroughCalls(module, v, &calls, /*one_use=*/nullptr,
                        /*loop_carries=*/false);
    if (mlir::isa<mlir::BlockArgument>(v)) return false;
    mlir::Operation* def = v.getDefiningOp();
    if (mlir::isa<mlir::stablehlo::ComplexOp>(def))
      return StaticNumel(v) >= 0 && StaticNumel(v) == top;
    if (IsIdentityAlias(def)) {
      v = def->getOperand(mlir::cast<mlir::OpResult>(v).getResultNumber());
      continue;
    }
    if (!mlir::isa<mlir::stablehlo::ReshapeOp, mlir::stablehlo::TransposeOp,
                   mlir::stablehlo::ReverseOp>(def))
      return false;
    v = def->getOperand(0);
  }
  return false;
}

bool FoldIsCpuInput(mlir::ModuleOp module, mlir::Value operand,
                    const std::vector<mlir::Operation*>& calls) {
  return MovesProgramArgument(module, operand, calls) ||
         (mlir::isa<mlir::ComplexType>(
              mlir::cast<mlir::ShapedType>(operand.getType())
                  .getElementType()) &&
          IsComplexOfParts(module, operand, calls));
}

int64_t Product(const std::vector<int64_t>& xs) {
  int64_t p = 1;
  for (int64_t x : xs) p *= x;
  return p;
}

// Python's `//`, which the window arithmetic below depends on: a window that
// does not fit its padded axis gives a NEGATIVE numerator, and C++'s
// truncation would round it towards zero and invent an output element where
// Python's floor gives none.  (`(-1) // 2` is -1 in Python and 0 in C++;
// after the `+ 1` and the `max(0, ...)` that is one window versus none.)
int64_t FloorDiv(int64_t a, int64_t b) {
  int64_t q = a / b, r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) q--;
  return q;
}

// Python's `-(-a // b)` on non-negative operands.
int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// tape.py `_opt_i64_list`: an i64 array-ish attribute, or the default when
// the op does not carry it.  StableHLO spells the window attributes as
// DenseI64ArrayAttr and `padding` as an elements attribute, and
// `metaljax._ir.i64_list` reads either -- so this does too.
std::vector<int64_t> OptI64List(mlir::Operation* op, llvm::StringRef name,
                                std::vector<int64_t> fallback) {
  if (auto arr = op->getAttrOfType<mlir::DenseI64ArrayAttr>(name))
    return std::vector<int64_t>(arr.asArrayRef().begin(),
                                arr.asArrayRef().end());
  if (auto den = op->getAttrOfType<mlir::DenseIntElementsAttr>(name)) {
    std::vector<int64_t> out;
    for (const llvm::APInt& v : den.getValues<llvm::APInt>())
      out.push_back(v.getSExtValue());
    return out;
  }
  return fallback;
}

// The element-type name of a value, as src/metaljax/tape.py's `_element`
// spelled it ("i1", "ui32", "bf16", "complex<f32>").
std::optional<std::string> ElementName(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return std::nullopt;
  return TapeElementName(t.getElementType());
}

// The grid an op's single result must be rounded onto, or -1 (the rule above,
// resolved against this op's own result type).  Read once, in `LowerOp`, and
// carried on the entry -- the executor spends it in ONE place, so a handler
// that produces a value on a grid can never forget to round it.
int64_t RegridOf(mlir::Operation* op, absl::string_view name) {
  if (op->getNumResults() != 1) return -1;
  std::optional<std::string> el = ElementName(op->getResult(0));
  if (!el.has_value() || EmulatedKindOfName(*el) < 0) return -1;
  std::optional<int> code = TapeDtypeCode(
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType())
          .getElementType());
  if (!code.has_value()) return -1;
  if (name == "stablehlo.convert") return *code;
  // A bitcast_convert onto an integer grid hands back raw NIBBLES (or 2-bit
  // crumbs), and turning those into the storage values IS
  // `quantize_emulated` (ops/shape.py's `_from_nibbles` calls exactly that)
  // -- so it rides the same field.
  if (name == "stablehlo.bitcast_convert" && IsIntGrid(*el)) return *code;
  if (IsIntGrid(*el)) return IsIntGridWrapOp(name) ? *code : -1;
  const bool arith = IsUnaryRegridOp(name) || IsBinaryRegridOp(name);
  if (!arith) return -1;
  if (*el == "f4E2M1FN" || *el == "f6E2M3FN" || *el == "f6E3M2FN")
    return *code;
  return -1;
}

// A float stablehlo.remainder runs as a small kernel of its own (see
// ops_elementwise.cc `float_remainder`), built at its first eval -- so it is
// built and proven HERE, at lowering, outside any trace, once per dtype.  An
// unproven dtype is not an error: the handler runs its fused-op spelling.
void ProveFloatRemainder(mlir::Operation* op, absl::string_view name) {
  if (name != "stablehlo.remainder" || op->getNumResults() != 1) return;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!t) return;
  std::optional<std::string> el = TapeElementName(t.getElementType());
  if (!el.has_value() || (*el != "f32" && *el != "f16" && *el != "bf16"))
    return;
  std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
  if (dt.has_value()) prove_float_remainder(*dt);
}

// Complex64 stablehlo.tan / tanh run as one kernel of their own
// (ops_elementwise.cc `complex_tanh`), proven here like the remainder's.
void ProveComplexTanh(mlir::Operation* op, absl::string_view name) {
  if ((name != "stablehlo.tan" && name != "stablehlo.tanh") ||
      op->getNumResults() != 1)
    return;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!t) return;
  auto c = mlir::dyn_cast<mlir::ComplexType>(t.getElementType());
  if (!c || !c.getElementType().isF32()) return;
  prove_complex_tanh(name == "stablehlo.tan");
}

// Where the window arms of reduce_window and select_and_scatter MATERIALIZE
// every window ([out..., window] elements, one strided view copied out) and
// the copy is past `kWindowOnePieceMax` elements, it is cut into SLABS along
// one output dimension so that no single slab holds more than a byte budget
// (`kWindowSlabBytes`, below), and the executor evaluates them one after
// the other (`DecideWindow` has the rule).  Through 0.12.0's
// first candidates a window materialization over 2e8 elements declined at
// compile instead ("reduce_window materialization too large", tape.py's
// `_WINDOW_MAX`): a ResNet stem 3x3/2 max pool past batch 110, a VGG 2x2/2
// pool past batch 62, their average-pool gradients ~4x earlier
// (notes/pooling-size-cap-2026-11.md).  The slab plan: the LARGEST output
// dimension (the first of equals) is split into runs of `rows` output
// indices, as many as fit the budget and never fewer than one -- so a slab
// is bounded by max(budget, one index of that dimension).  `count` == 1 is
// no slabbing, and the entry then runs exactly the unslabbed arm.
struct SlabPlan {
  int64_t dim = -1;
  int64_t rows = 0;
  int64_t count = 1;
};

SlabPlan PlanSlabs(const std::vector<int64_t>& out, int64_t wflat,
                   int64_t item_bytes, int64_t budget) {
  SlabPlan s;
  if (out.empty() || wflat <= 0 || item_bytes <= 0 || budget <= 0) return s;
  long double total = static_cast<long double>(wflat) * item_bytes;
  for (int64_t o : out) {
    if (o <= 0) return s;
    total *= static_cast<long double>(o);
  }
  if (total <= static_cast<long double>(budget)) return s;
  size_t d = 0;
  for (size_t i = 1; i < out.size(); i++)
    if (out[i] > out[d]) d = i;
  const long double per_row = total / static_cast<long double>(out[d]);
  const int64_t rows = std::max<int64_t>(
      1, static_cast<int64_t>(static_cast<long double>(budget) / per_row));
  if (rows >= out[d]) return s;
  s.dim = static_cast<int64_t>(d);
  s.rows = rows;
  s.count = (out[d] + rows - 1) / rows;
  return s;
}

// The static half of ops/reduction.py `_extract_windows`, transliterated from
// tape.py `_window_plan`: base dilation, then padding, then the strided window
// view -- every shape of which follows from the attributes, so none of it
// needs an array.  The attribute order is `read_window_plan`'s in
// native/ops_reduce.cc, field for field; after the view come the window's
// own attributes (rank, window dims, strides, window dilations: what the
// fold arm slices by) and the slab plan (dim, rows: -1, 0 for none).
struct WindowPlanOut {
  std::vector<int64_t> attrs;
  std::vector<int64_t> out_sizes;
  int64_t wflat = 0;
};

absl::StatusOr<WindowPlanOut> BuildWindowPlan(
    int64_t rank, const std::vector<int64_t>& src,
    const std::vector<int64_t>& wd, const std::vector<int64_t>& strides,
    const std::vector<int64_t>& bdil, const std::vector<int64_t>& wdil,
    const std::vector<std::pair<int64_t, int64_t>>& pad,
    const SlabPlan& slabs) {
  WindowPlanOut out;
  std::vector<int64_t>& attrs = out.attrs;
  std::vector<int64_t> shape = src;

  std::vector<std::pair<int64_t, int64_t>> dil;   // (axis, base dilation)
  for (int64_t ax = 0; ax < rank; ax++)
    if (bdil[ax] != 1) dil.push_back({ax, bdil[ax]});
  attrs.push_back(static_cast<int64_t>(dil.size()));
  for (const auto& [ax, b] : dil) {
    if (b < 1) return Decline("reduce_window base dilation");
    shape[ax] = shape[ax] * b;
    attrs.push_back(ax);
    attrs.push_back(b);
    attrs.push_back(static_cast<int64_t>(shape.size()));
    attrs.insert(attrs.end(), shape.begin(), shape.end());
    // An EMPTY dimension stays empty (n written every b-th slot is
    // (n - 1) * b + 1 long only for n >= 1).
    shape[ax] = shape[ax] == 0 ? 0 : shape[ax] - (b - 1);
    attrs.push_back(shape[ax]);
  }

  bool any_pad = false;
  for (const auto& [lo, hi] : pad) any_pad = any_pad || lo != 0 || hi != 0;
  if (any_pad) {
    // A negative width CROPS (the StableHLO spec's reading, and XLA:CPU's):
    // mx::pad has none, so the executor slices those sides off first and
    // pads the rest (`prepare_windows`).  Through the 0.12.0 candidates
    // this declined, as ops/reduction.py raised.
    attrs.push_back(1);
    attrs.push_back(rank);
    for (const auto& p : pad) attrs.push_back(p.first);
    attrs.push_back(rank);
    for (const auto& p : pad) attrs.push_back(p.second);
    for (int64_t i = 0; i < rank; i++)
      shape[i] += pad[i].first + pad[i].second;
  } else {
    attrs.push_back(0);
    attrs.push_back(0);
    attrs.push_back(0);
  }

  for (int64_t i = 0; i < rank; i++) {
    const int64_t span = (wd[i] - 1) * wdil[i] + 1;
    out.out_sizes.push_back(
        std::max<int64_t>(0, FloorDiv(shape[i] - span, strides[i]) + 1));
  }
  out.wflat = Product(wd);

  std::vector<int64_t> elem(rank, 1);
  for (int64_t i = rank - 2; i >= 0; i--) elem[i] = elem[i + 1] * shape[i + 1];
  std::vector<int64_t> view_shape = out.out_sizes;
  view_shape.insert(view_shape.end(), wd.begin(), wd.end());
  std::vector<int64_t> view_strides;
  for (int64_t i = 0; i < rank; i++) view_strides.push_back(elem[i] * strides[i]);
  for (int64_t i = 0; i < rank; i++) view_strides.push_back(elem[i] * wdil[i]);
  std::vector<int64_t> flat = out.out_sizes;
  flat.push_back(out.wflat);
  attrs.push_back(static_cast<int64_t>(view_shape.size()));
  attrs.insert(attrs.end(), view_shape.begin(), view_shape.end());
  attrs.push_back(static_cast<int64_t>(view_strides.size()));
  attrs.insert(attrs.end(), view_strides.begin(), view_strides.end());
  attrs.push_back(static_cast<int64_t>(flat.size()));
  attrs.insert(attrs.end(), flat.begin(), flat.end());

  bool empty = out.wflat == 0;
  for (int64_t s : out.out_sizes) empty = empty || s == 0;
  attrs.push_back(empty ? 1 : 0);
  attrs.push_back(static_cast<int64_t>(out.out_sizes.size()));
  attrs.insert(attrs.end(), out.out_sizes.begin(), out.out_sizes.end());
  for (const std::vector<int64_t>* v : {&wd, &strides, &wdil}) {
    attrs.push_back(rank);
    attrs.insert(attrs.end(), v->begin(), v->end());
  }
  attrs.push_back(slabs.count > 1 ? slabs.dim : -1);
  attrs.push_back(slabs.count > 1 ? slabs.rows : 0);
  return out;
}

// --------------------------------------------------------------------------
// sort comparators (src/metaljax/ops/sort.py)
// --------------------------------------------------------------------------
//
// tape.py lowered only the comparator that IS a bare compare, because the
// Python ENGINE evaluated the other shape -- a comparator that computes a KEY
// from its argument pair -- by running the block's code on whole arrays, and
// tape.py had no way to hand a block to that opcode.  This plugin has no
// Python engine behind it, so the recognizer is ported instead: the key chain
// is elementwise scalar code, and elementwise scalar code lowered into the
// ENCLOSING frame computes the same key on the whole operand.  What the
// Python does with an interpreter at run time, this does with tape entries at
// compile time; `_gather_sorted` is then the kSort entry, keyed on the chain's
// output rather than on the operand.

// ops/sort.py `_arg_deps`: the transitive comparator-block-argument
// dependencies of a value.  Values defined outside the comparator block
// (constants XLA's parse hoisted out) are opaque leaves.
std::vector<unsigned> ArgDeps(mlir::Value root, mlir::Block& block) {
  llvm::DenseSet<mlir::Value> seen;
  llvm::DenseSet<unsigned> deps;
  std::vector<mlir::Value> stack{root};
  while (!stack.empty()) {
    mlir::Value v = stack.back();
    stack.pop_back();
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      if (arg.getOwner() == &block) deps.insert(arg.getArgNumber());
      continue;
    }
    mlir::Operation* def = v.getDefiningOp();
    if (def == nullptr || def->getBlock() != &block) continue;
    if (!seen.insert(v).second) continue;
    for (mlir::Value w : def->getOperands()) stack.push_back(w);
  }
  std::vector<unsigned> out(deps.begin(), deps.end());
  std::sort(out.begin(), out.end());
  return out;
}

// The ops of `block` a value is computed from, in the block's own order.
std::vector<mlir::Operation*> Cone(mlir::Value root, mlir::Block& block) {
  llvm::DenseSet<mlir::Operation*> members;
  std::vector<mlir::Value> stack{root};
  while (!stack.empty()) {
    mlir::Value v = stack.back();
    stack.pop_back();
    mlir::Operation* def = v.getDefiningOp();
    if (def == nullptr || def->getBlock() != &block) continue;
    if (!members.insert(def).second) continue;
    for (mlir::Value w : def->getOperands()) stack.push_back(w);
  }
  std::vector<mlir::Operation*> out;
  for (mlir::Operation& o : block)
    if (members.contains(&o)) out.push_back(&o);
  return out;
}

// The vocabulary of a lexicographic comparator tree (`LowerSort`'s select
// trees): compares, the boolean ops that combine them, the selects and
// constants of the float canonicalization, the complex part reads, and
// identity aliases.  Checked over the tree's cone BEFORE the structural match
// below (`MatchLexTree`), so that a tree which is plainly not a lexicographic
// LT declines NAMING what it holds -- a GT decision, an arithmetic op --
// rather than with a structural message.
absl::Status SortTreeOpStatus(mlir::Operation* op) {
  const absl::string_view name = View(op->getName().getStringRef());
  if (auto cmp = mlir::dyn_cast<mlir::stablehlo::CompareOp>(op)) {
    if (CompareOrderOf(cmp) == CompareOrder::kUnsupported)
      return absl::InvalidArgumentError(
          absl::StrCat("sort: ", CompareTypeSpelling(cmp)));
    const auto d = cmp.getComparisonDirection();
    if (d == mlir::stablehlo::ComparisonDirection::LT ||
        d == mlir::stablehlo::ComparisonDirection::EQ ||
        d == mlir::stablehlo::ComparisonDirection::NE)
      return absl::OkStatus();
    // A tree holding a GT (or a GE, or an LE) decides the other way
    // somewhere: never an ascending lexicographic sort.
    return absl::InvalidArgumentError(absl::StrCat(
        "sort: comparator tree compares ",
        mlir::stablehlo::stringifyComparisonDirection(d).str()));
  }
  if (name == "stablehlo.select" || name == "stablehlo.and" ||
      name == "stablehlo.or" || name == "stablehlo.not" ||
      name == "stablehlo.xor" || name == "stablehlo.real" ||
      name == "stablehlo.imag" || name == "stablehlo.constant" ||
      IsIdentityAlias(op))
    return absl::OkStatus();
  return absl::InvalidArgumentError(
      absl::StrCat("sort: comparator tree holds ", name));
}

// The one-element constant `v` is (aliases looked through), or null.
mlir::DenseElementsAttr SplatAttr(mlir::Value v) {
  auto c = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
      PeelAliases(v).getDefiningOp());
  if (!c) return nullptr;
  auto a = mlir::dyn_cast<mlir::DenseElementsAttr>(c.getValue());
  return a && a.getNumElements() == 1 ? a : nullptr;
}

// `init` is the identity of a max (`is_max`) or min reduction over `el`, the
// value jax's argmax/argmin and max-pool lowerings start from: -inf (+inf),
// the lowest (highest) finite value on a float grid without infinities, the
// type's minimum (maximum) on integers.  Bitwise, so -0 is not +0.
bool IsOrderIdentityAttr(mlir::DenseElementsAttr a, mlir::Type el,
                         bool is_max) {
  if (!a) return false;
  if (auto ft = mlir::dyn_cast<mlir::FloatType>(el)) {
    const llvm::fltSemantics& sem = ft.getFloatSemantics();
    // An unsigned grid (f8E8M0FNU) has no negative value to compare
    // against, and APFloat must not be asked for one.
    if (!llvm::APFloat::semanticsHasSignedRepr(sem)) return false;
    const llvm::APFloat want =
        llvm::APFloat::semanticsHasInf(sem)
            ? llvm::APFloat::getInf(sem, /*Negative=*/is_max)
            : llvm::APFloat::getLargest(sem, /*Negative=*/is_max);
    return (*a.getValues<llvm::APFloat>().begin()).bitwiseIsEqual(want);
  }
  if (auto nt = mlir::dyn_cast<mlir::IntegerType>(el)) {
    const unsigned w = nt.getWidth();
    const llvm::APInt want =
        nt.isUnsigned() ? (is_max ? llvm::APInt::getMinValue(w)
                                  : llvm::APInt::getMaxValue(w))
                        : (is_max ? llvm::APInt::getSignedMinValue(w)
                                  : llvm::APInt::getSignedMaxValue(w));
    return *a.getValues<llvm::APInt>().begin() == want;
  }
  return false;   // complex: not an ordered reduction
}
bool IsOrderIdentity(mlir::Value init, mlir::Type el, bool is_max) {
  return IsOrderIdentityAttr(SplatAttr(init), el, is_max);
}

// jax's lexicographic comparator (`LowerSort`'s select trees): `lax.py`
// `_sort_lt_comparator` over `_operands_to_keys`, which is
//
//   p = lt(x_last, y_last);  for each earlier key k:  p = or(lt(x_k, y_k),
//                                                         and(eq(x_k, y_k), p))
//
// over the SUB-keys of the first `num_keys` operands -- an integer or bool
// operand is its own sub-key, a float operand one canonicalized sub-key, a
// complex operand two (its real part, then its imaginary part, each
// canonicalized) -- where jax's float canonicalization
// (`_canonicalize_float_for_sort`) is
//
//   select(ne(x, x), NaN, select(eq(x, 0), 0, x))       (FLOAT compares)
//
// and the decisions are TOTALORDER `lt_to_p`/`eq_to_p`.  ops/sort.py checked
// none of this -- it read the tree's argument DEPENDENCIES and trusted the
// shape, because jax emits exactly this -- but the arm never evaluates the
// tree: `kLexSort` runs successive stable argsorts on keys `sort_key` builds,
// so the tree must BE a lexicographic LT over the leading operands, checked
// op for op, and its compares decide which key each sub-key gets:
//
//   * canonicalized and TOTALORDER: -0 == +0, one NaN above +inf -- kind 4
//     (kind 3 for a complex key), what jax emits;
//   * the raw argument under TOTALORDER (hand-written): -0 < +0 and NaN signs
//     apart -- kind 1, raw totalOrder.  A complex key has no raw-totalOrder
//     kind, so a raw TOTALORDER complex tree declines;
//   * an IEEE (FLOAT / NOTYPE) decision: -0 == +0, NaN unordered -- the
//     canonicalizing kind, as for a bare FLOAT comparator.
//
// A tree that compares GT somewhere, ORs its keys, decides on a transformed
// key (an abs, a clamp) or on a non-leading operand is not this sort and
// declines, loudly.  Identity aliases are looked through: under an explicit
// mesh jax wraps every scalar of the comparator in `sdy.sharding_constraint`.
struct LexKey {
  bool canon = false;           // read through jax's canonicalization
  CompareOrder order = CompareOrder::kPlain;
};

// One side of a decision: which comparator argument it reads, which part of
// it (0 the value, 1 the real part, 2 the imaginary part), and whether through
// jax's canonicalization.
struct LexSide {
  int64_t arg = -1;
  int part = 0;
  bool canon = false;
  bool operator==(const LexSide& o) const {
    return arg == o.arg && part == o.part && canon == o.canon;
  }
  bool operator!=(const LexSide& o) const { return !(*this == o); }
};

std::optional<llvm::APFloat> SplatFloat(mlir::Value v) {
  mlir::DenseElementsAttr a = SplatAttr(v);
  if (!a || !mlir::isa<mlir::FloatType>(a.getElementType()))
    return std::nullopt;
  return *a.getValues<llvm::APFloat>().begin();
}

std::optional<LexSide> ReadLexSide(mlir::Value v, mlir::Block& block) {
  // The argument, or a part of it, read raw.
  auto raw = [&](mlir::Value u) -> std::optional<LexSide> {
    u = PeelAliases(u);
    if (auto a = mlir::dyn_cast<mlir::BlockArgument>(u)) {
      if (a.getOwner() != &block) return std::nullopt;
      return LexSide{static_cast<int64_t>(a.getArgNumber()), 0, false};
    }
    mlir::Operation* d = u.getDefiningOp();
    if (d == nullptr || d->getBlock() != &block || d->getNumOperands() != 1)
      return std::nullopt;
    const llvm::StringRef n = d->getName().getStringRef();
    const int part = n == "stablehlo.real" ? 1 : n == "stablehlo.imag" ? 2 : 0;
    if (part == 0) return std::nullopt;
    auto a = mlir::dyn_cast<mlir::BlockArgument>(PeelAliases(d->getOperand(0)));
    if (!a || a.getOwner() != &block) return std::nullopt;
    return LexSide{static_cast<int64_t>(a.getArgNumber()), part, false};
  };
  if (std::optional<LexSide> r = raw(v)) return r;

  // jax's canonicalization of a raw side `s`: the outer select replaces NaNs,
  // the inner one zeros.
  auto select_of = [&](mlir::Value u) -> mlir::Operation* {
    mlir::Operation* d = PeelAliases(u).getDefiningOp();
    if (d == nullptr || d->getBlock() != &block ||
        d->getName().getStringRef() != "stablehlo.select" ||
        d->getNumOperands() != 3)
      return nullptr;
    return d;
  };
  // `p` is `compare dir, a, b` in the plain order, `b` read by `other`.
  auto plain_cmp = [&](mlir::Value p, mlir::stablehlo::ComparisonDirection dir)
      -> mlir::stablehlo::CompareOp {
    auto c = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
        PeelAliases(p).getDefiningOp());
    if (!c || c->getBlock() != &block || c.getComparisonDirection() != dir ||
        CompareOrderOf(c) != CompareOrder::kPlain)
      return nullptr;
    return c;
  };
  mlir::Operation* outer = select_of(v);
  if (outer == nullptr) return std::nullopt;
  mlir::Operation* inner = select_of(outer->getOperand(2));
  if (inner == nullptr) return std::nullopt;
  std::optional<LexSide> s = raw(inner->getOperand(2));
  if (!s.has_value()) return std::nullopt;
  auto ft = mlir::dyn_cast<mlir::FloatType>(
      mlir::cast<mlir::ShapedType>(PeelAliases(inner->getOperand(2)).getType())
          .getElementType());
  if (!ft) return std::nullopt;
  const llvm::fltSemantics& sem = ft.getFloatSemantics();
  // Whether the grid has a -0 (and so a sign a NaN can carry): IEEE types and
  // the FN ones do, the FNUZ ones and the unsigned f8E8M0FNU do not.
  const bool signed_zero = llvm::APFloat::semanticsHasSignedRepr(sem) &&
                           llvm::APFloat::semanticsHasZero(sem) &&
                           llvm::APFloat::getZero(sem, true).isNegative();
  // The NaN step: select(ne(s, s), NaN, inner).  A grid without NaNs never
  // takes it (f4E2M1FN, where jax's NaN constant rounds to -0).  A NaN
  // replacement must sit where kind 4 puts NaNs, above +inf: not a -NaN.
  {
    auto ne = plain_cmp(outer->getOperand(0),
                        mlir::stablehlo::ComparisonDirection::NE);
    if (!ne || raw(ne.getLhs()) != s || raw(ne.getRhs()) != s)
      return std::nullopt;
    if (llvm::APFloat::semanticsHasNaN(sem)) {
      std::optional<llvm::APFloat> c = SplatFloat(outer->getOperand(1));
      if (!c.has_value() || !c->isNaN() || (signed_zero && c->isNegative()))
        return std::nullopt;
    }
  }
  // The zero step: select(eq(s, z1), z2, s) -- every zero to one zero.  A
  // NaN z1 never fires, which is right only on a grid WITHOUT a zero
  // (f8E8M0FNU: jax's 0 rounds to its NaN, and there is nothing to merge);
  // on any other grid a NaN z1 leaves -0 below +0 under TOTALORDER, which
  // kind 4 would merge, so it is no canonicalization.  On a grid without -0
  // an identity step (z1 == z2) loses nothing.
  {
    auto eq = plain_cmp(inner->getOperand(0),
                        mlir::stablehlo::ComparisonDirection::EQ);
    if (!eq) return std::nullopt;
    mlir::Value zv;
    if (raw(eq.getLhs()) == s) zv = eq.getRhs();
    else if (raw(eq.getRhs()) == s) zv = eq.getLhs();
    else return std::nullopt;
    std::optional<llvm::APFloat> z1 = SplatFloat(zv);
    std::optional<llvm::APFloat> z2 = SplatFloat(inner->getOperand(1));
    if (!z1.has_value() || !z2.has_value()) return std::nullopt;
    const bool ok =
        (z1->isZero() && z2->isZero()) ||
        (z1->isNaN() && !llvm::APFloat::semanticsHasZero(sem)) ||
        (!signed_zero && z1->bitwiseIsEqual(*z2));
    if (!ok) return std::nullopt;
  }
  s->canon = true;
  return s;
}

absl::StatusOr<std::vector<LexKey>> MatchLexTree(mlir::Operation* sort,
                                                 mlir::Block& block,
                                                 mlir::Value root) {
  using Dir = mlir::stablehlo::ComparisonDirection;
  auto decline = [](absl::string_view why) {
    return absl::InvalidArgumentError(absl::StrCat("sort: ", why));
  };
  auto cmp_of = [&](mlir::Value v) -> mlir::stablehlo::CompareOp {
    auto c = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
        PeelAliases(v).getDefiningOp());
    return c && c->getBlock() == &block ? c : nullptr;
  };
  auto op_of = [&](mlir::Value v, llvm::StringRef name) -> mlir::Operation* {
    mlir::Operation* d = PeelAliases(v).getDefiningOp();
    if (d == nullptr || d->getBlock() != &block ||
        d->getName().getStringRef() != name || d->getNumOperands() != 2)
      return nullptr;
    return d;
  };
  // The decision levels, top (key 0) first: (lt, eq), eq null at the last.
  std::vector<std::pair<mlir::stablehlo::CompareOp, mlir::stablehlo::CompareOp>>
      levels;
  mlir::Value node = root;
  for (int guard = 0; guard < 4096; guard++) {
    if (auto c = cmp_of(node)) {
      if (c.getComparisonDirection() != Dir::LT)
        return decline(absl::StrCat(
            "comparator tree decides with ",
            mlir::stablehlo::stringifyComparisonDirection(
                c.getComparisonDirection()).str()));
      levels.push_back({c, nullptr});
      break;
    }
    mlir::Operation* o = op_of(node, "stablehlo.or");
    if (o == nullptr)
      return decline("comparator tree is not a lexicographic LT");
    mlir::stablehlo::CompareOp lt;
    mlir::Operation* a = nullptr;
    for (int k = 0; k < 2 && !lt; k++) {
      auto c = cmp_of(o->getOperand(k));
      mlir::Operation* other = op_of(o->getOperand(1 - k), "stablehlo.and");
      if (c && c.getComparisonDirection() == Dir::LT && other != nullptr) {
        lt = c;
        a = other;
      }
    }
    if (!lt) return decline("comparator tree is not a lexicographic LT");
    mlir::stablehlo::CompareOp eq;
    for (int k = 0; k < 2 && !eq; k++) {
      auto c = cmp_of(a->getOperand(k));
      auto rest = cmp_of(a->getOperand(1 - k));
      if (c && c.getComparisonDirection() == Dir::EQ &&
          !(rest && rest.getComparisonDirection() == Dir::EQ)) {
        eq = c;
        node = a->getOperand(1 - k);
      }
    }
    if (!eq) return decline("comparator tree is not a lexicographic LT");
    levels.push_back({lt, eq});
  }

  // Map the levels onto the leading operands' sub-keys.
  std::vector<LexKey> keys;
  size_t lvl = 0;
  const unsigned nargs = block.getNumArguments();
  while (lvl < levels.size()) {
    const int64_t j = static_cast<int64_t>(keys.size());
    if (2 * j + 1 >= static_cast<int64_t>(nargs) ||
        j >= static_cast<int64_t>(sort->getNumOperands()))
      return decline("comparator tree decides on more keys than operands");
    const mlir::Type el =
        mlir::cast<mlir::ShapedType>(sort->getOperand(j).getType())
            .getElementType();
    const bool is_complex = mlir::isa<mlir::ComplexType>(el);
    const bool is_float = mlir::isa<mlir::FloatType>(el);
    const int parts = is_complex ? 2 : 1;
    if (lvl + parts > levels.size())
      return decline("comparator tree reads part of a complex key");
    LexKey key;
    for (int p = 0; p < parts; p++) {
      auto [lt, eq] = levels[lvl + p];
      std::optional<LexSide> l = ReadLexSide(lt.getLhs(), block);
      std::optional<LexSide> r = ReadLexSide(lt.getRhs(), block);
      const int part = is_complex ? p + 1 : 0;
      if (!l.has_value() || !r.has_value() || l->arg != 2 * j ||
          r->arg != 2 * j + 1 || l->part != part || r->part != part ||
          l->canon != r->canon || (l->canon && !(is_float || is_complex)))
        return decline(absl::StrCat(
            "comparator tree does not decide key ", j,
            " on its own (canonicalized) argument pair"));
      if (eq) {
        std::optional<LexSide> el2 = ReadLexSide(eq.getLhs(), block);
        std::optional<LexSide> er2 = ReadLexSide(eq.getRhs(), block);
        if (!el2.has_value() || !er2.has_value() ||
            !((*el2 == *l && *er2 == *r) || (*el2 == *r && *er2 == *l)))
          return decline(absl::StrCat(
              "comparator tree ties key ", j, " on another pair"));
      }
      const CompareOrder o_lt = CompareOrderOf(lt);
      const CompareOrder o_eq = eq ? CompareOrderOf(eq) : o_lt;
      if (o_lt == CompareOrder::kUnsupported)
        return decline(CompareTypeSpelling(lt));
      if (o_eq == CompareOrder::kUnsupported)
        return decline(CompareTypeSpelling(eq));
      if (o_lt != o_eq)
        return decline(absl::StrCat("comparator tree mixes orders on key ", j));
      if (p > 0 && (l->canon != key.canon || o_lt != key.order))
        return decline(absl::StrCat(
            "comparator tree reads the parts of key ", j, " differently"));
      key.canon = l->canon;
      key.order = o_lt;
    }
    keys.push_back(key);
    lvl += static_cast<size_t>(parts);
  }
  return keys;
}

// ops/sort.py `_serialize`: the canonical form of a value's def DAG with the
// comparator's own argument renamed, so the two sides of the compare can be
// checked for computing the SAME function of their respective arguments.  An
// asymmetric comparator is not a sort by a key and must not be treated as one.
void SerializeKey(mlir::Value v, mlir::BlockArgument key, mlir::Block& block,
                  std::string* out) {
  // An identity alias computes nothing (jax wraps every comparator scalar in
  // `sdy.sharding_constraint` under an explicit mesh): read through it.
  v = PeelAliases(v);
  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
    absl::StrAppend(out, arg == key ? "KEY" : "OTHER_ARG");
    return;
  }
  mlir::Operation* def = v.getDefiningOp();
  if (def == nullptr || def->getBlock() != &block) {
    // An external leaf is identified by the value itself: the two sides
    // referring to the SAME hoisted constant is what makes them symmetric.
    std::string text;
    llvm::raw_string_ostream os(text);
    v.printAsOperand(os, mlir::OpPrintingFlags());
    absl::StrAppend(out, "(EXT ", os.str(), ")");
    return;
  }
  absl::StrAppend(out, "(", View(def->getName().getStringRef()));
  std::vector<std::pair<std::string, std::string>> attrs;
  for (const mlir::NamedAttribute& na : def->getAttrs()) {
    std::string text;
    llvm::raw_string_ostream os(text);
    na.getValue().print(os);
    attrs.push_back({na.getName().str(), os.str()});
  }
  std::sort(attrs.begin(), attrs.end());
  for (const auto& [n, a] : attrs) absl::StrAppend(out, " ", n, "=", a);
  for (mlir::Value w : def->getOperands()) {
    absl::StrAppend(out, " ");
    SerializeKey(w, key, block, out);
  }
  absl::StrAppend(out, ")");
}

// Which ops a key chain may be made of.  The Python recognizer accepts any op
// with a handler and relies on the chain being elementwise; here the rule is
// spelled out, because an op that is NOT elementwise would be lowered against
// its rank-0 IR type and then run on a whole array -- a wrong answer rather
// than a decline.  Every operand and result being rank-0 is checked as well:
// together the two make "scalar block code, run on arrays" a fact rather than
// an assumption.
bool IsChainOp(absl::string_view name) {
  return SimpleOps().contains(name) || name == "stablehlo.compare" ||
         name == "stablehlo.convert" || name == "stablehlo.constant" ||
         name == "stablehlo.shift_left" ||
         name == "stablehlo.shift_right_logical" ||
         name == "stablehlo.shift_right_arithmetic";
}

bool IsRank0(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return t && t.getRank() == 0;
}

// tape.py `_CUM_KINDS`: the monoid of a cumulative reduce_window, which jax
// lowers as a full-width window with prefix (or suffix) padding -- in
// ReduceKind's numbering, because the executor folds the init in with
// `reduce_combine`.  On a predicate every body is one of the two lattice
// operations (add and max are `or`, multiply and min are `and`: XLA's PRED
// arithmetic, and what jax-CPU returns for lax.cumsum / cummax / cumprod /
// cummin of a pred-backed int1), and the scan keeps the predicate dtype --
// MLX's cumsum would widen it to int32.
std::optional<int64_t> CumKind(absl::string_view body_op, bool is_bool) {
  if (is_bool) {
    if (body_op == "stablehlo.add" || body_op == "stablehlo.or" ||
        body_op == "stablehlo.maximum")
      return 4;
    if (body_op == "stablehlo.multiply" || body_op == "stablehlo.and" ||
        body_op == "stablehlo.minimum")
      return 5;
    return std::nullopt;
  }
  if (body_op == "stablehlo.add") return 0;
  if (body_op == "stablehlo.multiply") return 1;
  if (body_op == "stablehlo.maximum") return 2;
  if (body_op == "stablehlo.minimum") return 3;
  return std::nullopt;
}

// The splat constant a reduce init is, through the value-preserving wrappers
// jax puts around one (a rank-0 `broadcast_in_dim`: every cumsum, cummax,
// cummin and pooling window gets its init that way; a reshape; a same-type
// convert), as XLA's own init matcher looks through them -- or null.
mlir::DenseElementsAttr SplatInit(mlir::Value init) {
  auto element = [](mlir::Value v) -> mlir::Type {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    return t ? t.getElementType() : mlir::Type();
  };
  for (int hops = 0; hops < 8; hops++) {
    mlir::Operation* def = init.getDefiningOp();
    if (def == nullptr || def->getNumOperands() != 1 ||
        def->getNumResults() != 1)
      break;
    const mlir::Type el = element(def->getResult(0));
    if (!el || element(def->getOperand(0)) != el ||
        !mlir::isa<mlir::stablehlo::BroadcastInDimOp,
                   mlir::stablehlo::ReshapeOp, mlir::stablehlo::ConvertOp>(
            def))
      break;
    init = def->getOperand(0);
  }
  auto cst = init.getDefiningOp<mlir::stablehlo::ConstantOp>();
  if (!cst) return nullptr;
  auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
  return dense && dense.isSplat() ? dense : nullptr;
}

// Whether `init` is a constant equal to the IDENTITY of reduce kind `kind`
// (ReduceKind's numbering) for its element type, so that folding it into a
// result is a no-op: 0 for a sum, either zero (by VALUE: what the scan
// peephole's fold flag and the skip-holes prototype ask; the unit-window
// fold asks for +0 alone -- `IsPositiveZeroInit` says why), 1 for a
// product, the type's lowest value for a maximum and its highest for a
// minimum (-inf / +inf, or the extreme finite value on a float type with no
// infinity: `IsOrderIdentityAttr`), false for `or` and true for `and`; on a complex type, a sum's
// (0, 0) -- either zero in either part -- and a product's (1, 0).  Anything
// else -- another value, a value computed at run time, a maximum's bound on
// an UNSIGNED float format -- is false, which costs the fold it would have
// saved: the init is then combined as written.
bool IsIdentityInit(mlir::Value init, int64_t kind) {
  const mlir::DenseElementsAttr dense = SplatInit(init);
  if (!dense) return false;
  mlir::Type el = dense.getElementType();
  if (auto ft = mlir::dyn_cast<mlir::FloatType>(el)) {
    const llvm::APFloat v = *dense.value_begin<llvm::APFloat>();
    switch (kind) {
      case 0: return v.isZero();
      case 1: return v.isExactlyValue(1.0);
      case 2:
      case 3: {
        // An UNSIGNED format (float8_e8m0fnu: jax's lax.cummax / cummin init
        // there is its NaN) has no negative largest value, and asking LLVM
        // for one is `llvm_unreachable` -- undefined behaviour in this
        // optimized build.  Its minimum's identity is the largest finite
        // value as on any other format; its maximum's would be the smallest
        // POSITIVE one, which nothing emits, so that bound is simply not
        // recognized (the init is folded: still the right answer).  Every
        // other format's bound is the argmax arms' (`IsOrderIdentityAttr`).
        const llvm::fltSemantics& sem = ft.getFloatSemantics();
        if (!llvm::APFloat::semanticsHasSignedRepr(sem))
          return kind == 3 &&
                 v.bitwiseIsEqual(llvm::APFloat::getLargest(sem, false));
        return IsOrderIdentityAttr(dense, el, /*is_max=*/kind == 2);
      }
      default: return false;
    }
  }
  if (mlir::isa<mlir::ComplexType>(el)) {
    // jnp.cumsum / cumprod of a complex64 seed the scan with (0, 0) / (1, 0).
    if (kind != 0 && kind != 1) return false;
    auto values = dense.tryGetValues<mlir::Complex<llvm::APFloat>>();
    if (mlir::failed(values)) return false;
    const mlir::Complex<llvm::APFloat> v = *values->begin();
    if (!v.imag().isZero()) return false;
    return kind == 0 ? v.real().isZero() : v.real().isExactlyValue(1.0);
  }
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(el)) {
    const llvm::APInt v = *dense.value_begin<llvm::APInt>();
    if (it.getWidth() == 1) {
      if (kind == 4) return v.isZero();
      if (kind == 5) return v.isAllOnes();
      return false;
    }
    switch (kind) {
      case 0: return v.isZero();
      case 1: return v.isOne();
      case 2:
      case 3: return IsOrderIdentityAttr(dense, el, /*is_max=*/kind == 2);
      default: return false;
    }
  }
  return false;
}

// Whether a FLOAT or COMPLEX sum's init is +0 bit for bit -- each part +0
// on a complex type -- the one zero XLA:CPU's HandleAdd drops: the 1x1-window
// rule rewrites a unit sum window to add(x, broadcast(init)), and `A + 0 =>
// A` tests the init with IsAll(0), which compares BITS (Literal's
// AllElementsEqualValue is a memcmp).  A -0 init, or a complex one with a -0
// part, keeps the add in XLA's HLO, and CPU's x then rests on its LLVM
// codegen folding `fadd x, -0.0` -- which it does in every shape probed but
// one: a 1-D window directly over a one-element argument computes x + -0
// under FTZ, so a positive f32 or complex64 denormal comes back +0 on CPU,
// as from 0.11.9's x + -0 on Metal, where the fold returns the denormal (a
// negative one comes back -0 on CPU and +0 from the windowed arm, as on
// 0.11.9: DIFF either way).  One-element 1-D windows over SLICES of a
// larger argument (u[2:3], a dynamic slice, index_in_dim, split) keep the
// denormal on CPU, so the cause is narrower than this rule, which is
// conservative there.  A mixed-sign complex zero is computed as x + init in
// every shape probed (init (-0, +0), x = (1, -0): CPU (1, +0), the fold
// (1, -0), 0.11.9 (1, +0)).  Measured in
// ~/.cache/metaljax-bench/logs/jax0120/int1/round5/r5c/probe-logs/
// probe_r5c_neg0-*.log and probe_r5c_cinit-*.log, in
// int1-review5b-semantics/logs/probe_s5b_cinit-*.log, and, for the slice
// forms, int1-review5c-semantics/logs/probe_s5c-a-*.log (group M1).  So the
// unit-window fold takes a float or complex sum only for this init, and
// the windowed arm computes x + init, 0.11.9's answer, for any other zero.
// f16 takes the rule for uniformity, with no measured benefit: an f16
// denormal is an f32 normal, so CPU's x + -0 is x bit for bit whether LLVM
// folds the add or not (the one exception would be a signalling NaN quieted
// in the one-element shape, not measured).  Its measured cost is 43 rows
// back to 0.11.9's answer (int1-review5c-regression/f16-cost-rows.log),
// pinned by an f16 row of tests/test_reduction.py
// test_unit_add_window_decline_cost.
bool IsPositiveZeroInit(mlir::Value init) {
  const mlir::DenseElementsAttr dense = SplatInit(init);
  if (!dense) return false;
  const mlir::Type el = dense.getElementType();
  if (mlir::isa<mlir::FloatType>(el))
    return (*dense.value_begin<llvm::APFloat>()).isPosZero();
  if (mlir::isa<mlir::ComplexType>(el)) {
    auto values = dense.tryGetValues<mlir::Complex<llvm::APFloat>>();
    if (mlir::failed(values)) return false;
    const mlir::Complex<llvm::APFloat> v = *values->begin();
    return v.real().isPosZero() && v.imag().isPosZero();
  }
  return false;
}

// ops/linalg.py `_exact_f32_chunk`: the contraction-dim chunk that keeps an
// integer dot exact under an f32 matmul, or 0 when these operands cannot take
// that path.  f32 holds every integer below 2**24 exactly, so a sum of
// products stays exact while the products' magnitudes do.
int64_t ExactF32Chunk(mx::Dtype l, mx::Dtype r) {
  auto max_abs = [](mx::Dtype d) -> int64_t {
    if (d == mx::int8) return 128;
    if (d == mx::uint8) return 255;
    return 0;
  };
  const int64_t ml = max_abs(l), mr = max_abs(r);
  if (ml == 0 || mr == 0) return 0;
  int64_t bound = (int64_t{1} << 24) / (ml * mr);
  int64_t bits = 0;
  for (int64_t v = bound; v > 0; v >>= 1) bits++;   // python's bit_length
  return int64_t{1} << (bits - 1);
}

// Estimated device bytes of a value (interpreter.value_bytes): element count
// times dtype size, straight off the IR.  It meters the eager flush cadence
// and nothing else, so an over-estimate only makes the safety net fire early.
int64_t ValueBytes(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return 0;
  std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
  if (!dt.has_value()) return 0;
  int64_t n = 1;
  for (int64_t d : t.getShape()) {
    if (d < 0) return 0;
    n *= d;
  }
  return n * static_cast<int64_t>(dt->size());
}

// METALJAX_DUMP_TAPE=1 prints the finished tape, one entry per line, in the
// form `opcode-name ins -> outs attrs`.  It exists to be diffed against the
// Stage 1 lowering's tape for the same jitted function
// (notes/cpp-p2-lowering.md): the two builders need not agree entry for
// entry, but for a given opcode the attribute LAYOUT must, because one
// executor decodes both.
const bool kDumpTape = [] {
  const char* v = std::getenv("METALJAX_DUMP_TAPE");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_DUMP_MODULE=1 prints the module this plugin was HANDED, which is
// not the module jax printed: XLA's own parse runs ahead of `CompileAndLoad`
// and legalizes chlo, CSEs and hoists constants out of regions.  A tape diff
// against the Stage 1 lowering is meaningless without it -- the two builders
// would be walking different programs -- so the text is dumpable on its own.
const bool kDumpModule = [] {
  const char* v = std::getenv("METALJAX_DUMP_MODULE");
  return v != nullptr && std::string(v) == "1";
}();

const bool kDebug = [] {
  const char* v = std::getenv("METALJAX_DEBUG");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_REDUCE_WINDOW_SKIP_HOLES=1: a MEASURED PROTOTYPE, off by default
// and not a supported mode.  XLA:CPU's reduce_window reads nothing at a
// padded or base-dilated position (the init is folded in once per window),
// where the StableHLO spec -- and every arm here by default -- reads such a
// hole as an init value.  The two differ only for an init that is not the
// body's identity.  On, a window with holes takes CPU's reading: the monoid
// arm pads with the monoid's identity instead (free), and the generic arm
// carries a per-element validity mask through its pairwise fold (not free:
// two selects and two logical ops per element per halving level, on every
// padded custom-body window -- cumlogsumexp and the JVP of a reduce_window
// among them).  Off by default by Oleg's decision (2026-11-03: decision
// (d) stays unimplemented); the cost is measured in
// ~/.cache/metaljax-bench/logs/jax0120/int1/round3/bench_mask-*.log.
const bool kSkipWindowHoles = [] {
  const char* v = std::getenv("METALJAX_REDUCE_WINDOW_SKIP_HOLES");
  return v != nullptr && std::string(v) == "1";
}();

// One integer knob, on metal_client.cc's contract: Python's `int(...)` raises
// on garbage, a lowering cannot usefully raise out of a compile, so garbage
// keeps the documented default and says so under METALJAX_DEBUG.
int64_t EnvInt(const char* name, int64_t fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return fallback;
  char* end = nullptr;
  const long long parsed = std::strtoll(v, &end, 10);
  if (end == v || *end != '\0') {
    if (kDebug)
      std::fprintf(stderr, "[metaljax-native] ignoring %s=%s (not an integer)\n",
                   name, v);
    return fallback;
  }
  return static_cast<int64_t>(parsed);
}

// The `X != "0"` form of every metaljax on/off switch.
bool EnvOn(const char* name) {
  const char* v = std::getenv(name);
  return v == nullptr || std::string(v) != "0";
}

// --------------------------------------------------------------------------
// the window arms' strategy (reduce_window, select_and_scatter)
// --------------------------------------------------------------------------
//
// A window op whose combine is known -- a monoid reduce_window, the max/min
// select of select_and_scatter, the max/min select of select_and_gather_add
// (the max-pool JVP) -- FOLDS over the window's offsets: one strided slice of
// the (dilated, padded) operand per offset, combined elementwise into an
// accumulator of the result's shape.  Nothing of size [out x window] exists,
// so the transient is O(operand + result) whatever the batch; inside a
// compiled graph MLX fuses the slices' combines into one kernel.
//
//   SEQUENTIAL (fold 1): up to `seq_max` window elements, every offset in
//     row-major window order -- for a monoid bit for bit the order the
//     materializing arm's MLX reduce summed in, for a select XLA's own loop.
//   SEPARABLE (fold 2): past it, one window dimension at a time (sum of the
//     window dims combines instead of their product; a different float
//     summation order).  A monoid takes a dimension of any length: past
//     `kWindowFoldMax` that dimension folds by DOUBLING (a sliding window of
//     2m elements is two of m, `window_fold`), O(log w) combines.  A select
//     takes dimensions up to `kWindowFoldMax`.
//
// Everything else -- a generic or variadic body, a select with a window
// dimension past the cap, the skip-holes prototype -- materializes the
// windows ([out..., window] elements).  Up to `kWindowOnePieceMax` elements
// in one piece, traceable, exactly as the 0.12.0 candidates did (which
// declined past that).  Past it in SLABS of at most `kWindowSlabBytes`
// along one output dimension (`PlanSlabs`), and such an entry is IMPURE
// (`WindowIsSlabbed`, read by `BlockIsPure`): it never enters a compiled
// graph, and the executor evaluates every slab before it builds the next,
// so the transient really is one slab (plus the prepared operands and the
// result), and the memory governor is asked for exactly that.  Measured in
// notes/pooling-size-cap-2026-11.md.
//
// METALJAX_WINDOW_FOLD_MAX: the sequential fold's window-size cap, the
//   select's per-dimension one and the monoid's linear-dimension one (64);
//   0 turns every fold off, which is the 0.12.0-candidate arm plus
//   slabbing.
// METALJAX_WINDOW_SLAB_BYTES: the materializing arm's per-slab byte budget
//   (64 MiB: op by op a generic body holds ~8 slab-sized temporaries at
//   once -- measured for logaddexp, notes -- so ~0.5 GB per slab in flight).
// METALJAX_WINDOW_ONE_PIECE_MAX: the largest materialization (elements, all
//   operands' windows counted once) that runs in one piece (2e8, the
//   0.12.0 candidates' decline threshold).  All three exist for tests and
//   A/B measurement.
// Every type folds in its own precision: XLA:CPU rounds an f16 / bf16 window
// sum per step too (a 2x2 sum is bit for bit the sequential f16 / bf16 fold;
// an f32-accumulated one matched 67 %, notes).
const int64_t kWindowFoldMax =
    std::max<int64_t>(0, EnvInt("METALJAX_WINDOW_FOLD_MAX", 64));
const int64_t kWindowSlabBytes =
    std::max<int64_t>(1, EnvInt("METALJAX_WINDOW_SLAB_BYTES", 64LL << 20));
const int64_t kWindowOnePieceMax =
    std::max<int64_t>(0, EnvInt("METALJAX_WINDOW_ONE_PIECE_MAX", 200000000));
// METALJAX_WINDOW_SELECT_SEQ_MAX: the window size up to which a select
//   (select_and_scatter's, select_and_gather_add's) folds SEQUENTIALLY
//   (XLA's own loop: select_and_scatter's is exact against XLA:CPU on NaN
//   data, padding included; select_and_gather_add's only without holes --
//   a window whose data ends in a NaN followed by holes keeps the hole's
//   pair, tests/test_pooling.py's strict xfails); past it, within
//   `kWindowFoldMax` per dimension, it folds one dimension at a time (the same
//   first-of-equal-maxima winner on ordered data).  9 (a 3x3 window): the
//   two folds cost the same there and the separable one is up to 2.3x
//   faster past it (a 7x7 stride-1 max-pool gradient: 5.6 -> 2.4 ms; the
//   notes have the table).
const int64_t kWindowSelectSeqMax =
    std::max<int64_t>(0, EnvInt("METALJAX_WINDOW_SELECT_SEQ_MAX", 9));

struct WindowDecision {
  int64_t fold = 0;   // 0 materialize (maybe slabbed), 1 sequential,
                      // 2 separable
  SlabPlan slabs;     // the materializing arm's
  std::vector<int64_t> out_sizes;
  int64_t wflat = 0;
  int64_t extra_cost = 0;   // tape units this entry unrolls to, past itself
  int64_t body_mult = 1;    // how many times a generic body runs
};

// The combines a doubling fold of a w-long dimension unrolls to: one
// doubling per bit of w, and one combine into the result per set bit.
int64_t DoublingSteps(int64_t w) {
  int64_t n = 0;
  for (int64_t v = w; v > 1; v >>= 1) n++;
  for (int64_t v = w; v > 0; v >>= 1) n += v & 1;
  return n;
}

// `fold_unit` / `sep_unit`: the tape ops one window offset costs in the
// sequential / separable fold (a slice and a combine for a monoid; slices,
// a compare and selects for a select, plus a slice and an add of the
// carried index for select_and_scatter's separable one).  `seq_max`: the
// largest window the sequential fold takes.  `sep_wide`: whether the
// separable fold takes a dimension past `kWindowFoldMax` (a monoid's, by
// doubling).  `item_bytes`: what one window element of all the operands
// materialized together weighs.
//
// A window of ONE element (a unit window, a rank-0 one) adds nothing: the
// lowering returns most of them as the operand itself, and the rest are a
// slice and a combine.  The cumulative scans never reach here
// (`WindowOpDecision` answers for them first).
WindowDecision DecideWindow(
    const std::vector<int64_t>& src, const std::vector<int64_t>& wd,
    const std::vector<int64_t>& strides, const std::vector<int64_t>& bdil,
    const std::vector<int64_t>& wdil,
    const std::vector<std::pair<int64_t, int64_t>>& pad, int64_t item_bytes,
    bool foldable, int64_t fold_unit, int64_t sep_unit, int64_t seq_max,
    bool sep_wide) {
  WindowDecision d;
  const size_t rank = src.size();
  d.wflat = 1;
  int64_t wmax = 0, sep_cost = 0;
  for (size_t i = 0; i < rank; i++) {
    const int64_t dil = std::max<int64_t>(1, bdil[i]);
    // (n - 1) * b + 1 dilated, and an empty dimension stays empty
    // (`BuildWindowPlan`).
    const int64_t shape = std::max<int64_t>(
        0, (src[i] == 0 ? 0 : (src[i] - 1) * dil + 1) + pad[i].first +
               pad[i].second);
    const int64_t span = (wd[i] - 1) * wdil[i] + 1;
    d.out_sizes.push_back(
        std::max<int64_t>(0, FloorDiv(shape - span, strides[i]) + 1));
    d.wflat *= wd[i];
    wmax = std::max(wmax, wd[i]);
    if (wd[i] > 1)
      sep_cost += sep_unit * (wd[i] <= kWindowFoldMax ? wd[i]
                                                      : 2 * DoublingSteps(wd[i]));
  }
  if (foldable && rank > 0 && kWindowFoldMax > 0) {
    if (d.wflat <= std::min(kWindowFoldMax, seq_max)) {
      d.fold = 1;
      d.extra_cost = d.wflat > 1 ? fold_unit * d.wflat : 0;
      return d;
    }
    if (sep_wide || wmax <= kWindowFoldMax) {
      d.fold = 2;
      d.extra_cost = sep_cost;
      return d;
    }
  }
  long double elems = static_cast<long double>(d.wflat);
  for (int64_t o : d.out_sizes) elems *= static_cast<long double>(o);
  if (elems > static_cast<long double>(kWindowOnePieceMax))
    d.slabs = PlanSlabs(d.out_sizes, d.wflat, item_bytes, kWindowSlabBytes);
  if (d.slabs.count > 1) {
    d.extra_cost = 3 * d.slabs.count;   // a view, a copy and a join per slab
    d.body_mult = d.slabs.count;
  }
  return d;
}

int64_t ElementBytes(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::ShapedType>(v.getType());
  if (!t) return 0;
  std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
  return dt.has_value() ? static_cast<int64_t>(dt->size()) : 0;
}

bool IsI1Element(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::ShapedType>(v.getType());
  if (!t) return false;
  std::optional<std::string> n = TapeElementName(t.getElementType());
  return n.has_value() && *n == "i1";
}

std::optional<bool> MatchSelectGather(mlir::stablehlo::ReduceWindowOp rw);

// jax's cumulative reductions (cumsum / cumprod / cummax / cummin, every
// platform's `cumred_reduce_window_impl`): a single-operand reduce_window
// whose body IS an add / multiply / max / min (`CumKind`), one axis of full
// width padded on one side by width - 1, everything else trivial.
// `LowerReduceWindow` lowers it as ONE scan entry, and `WindowOpDecision`
// charges it nothing past that entry.  `reverse`: padded on the high side.
struct CumWindow {
  int64_t kind = 0;
  int64_t axis = 0;
  bool reverse = false;
};

std::optional<CumWindow> MatchCumulativeWindow(
    mlir::Operation* op, const std::vector<int64_t>& src,
    const std::vector<int64_t>& wd, const std::vector<int64_t>& strides,
    const std::vector<int64_t>& bdil, const std::vector<int64_t>& wdil,
    const std::vector<std::pair<int64_t, int64_t>>& pad) {
  auto rw = mlir::dyn_cast<mlir::stablehlo::ReduceWindowOp>(op);
  if (!rw || op->getNumOperands() != 2 ||
      rw.getBody().getBlocks().size() != 1)
    return std::nullopt;
  mlir::Operation* monoid = BinaryBodyOp(rw.getBody().front());
  if (monoid == nullptr) return std::nullopt;
  std::optional<int64_t> cum = CumKind(View(monoid->getName().getStringRef()),
                                       IsI1Element(op->getOperand(0)));
  if (!cum.has_value()) return std::nullopt;
  const size_t rank = src.size();
  for (size_t i = 0; i < rank; i++)
    if (strides[i] != 1 || bdil[i] != 1 || wdil[i] != 1) return std::nullopt;
  std::vector<size_t> big;
  for (size_t i = 0; i < rank; i++)
    if (wd[i] > 1) big.push_back(i);
  if (big.size() != 1) return std::nullopt;
  const size_t ax = big[0];
  for (size_t i = 0; i < rank; i++) {
    if (i == ax) continue;
    if (wd[i] != 1 || pad[i].first != 0 || pad[i].second != 0)
      return std::nullopt;
  }
  const int64_t size = src[ax];
  if (wd[ax] != size) return std::nullopt;
  CumWindow c;
  c.kind = *cum;
  c.axis = static_cast<int64_t>(ax);
  if (pad[ax].first == size - 1 && pad[ax].second == 0) return c;
  if (pad[ax].first == 0 && pad[ax].second == size - 1) {
    c.reverse = true;
    return c;
  }
  return std::nullopt;
}

// The decision for a stablehlo.reduce_window or select_and_scatter, read off
// the op alone -- what `LowerReduceWindow` / `LowerSelectAndScatter` emit and
// what `BlockCost` charges, from one function so the two cannot disagree.
// nullopt for an op whose attributes do not parse (it declines at lowering).
// A cumulative scan (`MatchCumulativeWindow`) is one scan entry and gets the
// empty decision: no fold, no slabs, nothing charged past the entry.
std::optional<WindowDecision> WindowOpDecision(mlir::Operation* op) {
  const bool sas =
      op->getName().getStringRef() == "stablehlo.select_and_scatter";
  if (!sas && op->getName().getStringRef() != "stablehlo.reduce_window")
    return std::nullopt;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  if (!t || !t.hasStaticShape()) return std::nullopt;
  std::vector<int64_t> src(t.getShape().begin(), t.getShape().end());
  const size_t rank = src.size();
  const std::vector<int64_t> ones(rank, 1);
  std::vector<int64_t> wd = OptI64List(op, "window_dimensions", ones);
  std::vector<int64_t> strides = OptI64List(op, "window_strides", ones);
  std::vector<int64_t> bdil =
      sas ? ones : OptI64List(op, "base_dilations", ones);
  std::vector<int64_t> wdil =
      sas ? ones : OptI64List(op, "window_dilations", ones);
  std::vector<std::pair<int64_t, int64_t>> pad(rank, {0, 0});
  if (auto pa = op->getAttrOfType<mlir::DenseIntElementsAttr>("padding")) {
    std::vector<int64_t> flat;
    for (const llvm::APInt& v : pa.getValues<llvm::APInt>())
      flat.push_back(v.getSExtValue());
    if (flat.size() != 2 * rank) return std::nullopt;
    for (size_t i = 0; i < rank; i++) pad[i] = {flat[2 * i], flat[2 * i + 1]};
  }
  if (wd.size() != rank || strides.size() != rank || bdil.size() != rank ||
      wdil.size() != rank)
    return std::nullopt;
  // The spec wants every window dimension positive (jax checks it too); a
  // zero-element window would leave the folds nothing to start from.
  for (size_t i = 0; i < rank; i++)
    if (wd[i] < 1 || strides[i] < 1 || bdil[i] < 1 || wdil[i] < 1)
      return std::nullopt;
  if (sas)
    return DecideWindow(src, wd, strides, bdil, wdil, pad,
                        ElementBytes(op->getOperand(0)), true, 4, 6,
                        kWindowSelectSeqMax, /*sep_wide=*/false);
  if (MatchCumulativeWindow(op, src, wd, strides, bdil, wdil, pad)) {
    WindowDecision d;
    d.wflat = Product(wd);
    return d;
  }
  const size_t n = op->getNumOperands() / 2;
  int64_t item = 0;
  for (size_t i = 0; i < n; i++) item += ElementBytes(op->getOperand(i));
  auto rw = mlir::dyn_cast<mlir::stablehlo::ReduceWindowOp>(op);
  if (n == 2 && rw && MatchSelectGather(rw).has_value()) {
    // select_and_gather_add: per offset two slices, a compare and two
    // selects, sequential or separable as select_and_scatter's select.
    return DecideWindow(src, wd, strides, bdil, wdil, pad, item, true, 5, 5,
                        kWindowSelectSeqMax, /*sep_wide=*/false);
  }
  bool foldable = false;
  if (n == 1 && rw && rw.getBody().getBlocks().size() == 1) {
    if (mlir::Operation* m = BinaryBodyOp(rw.getBody().front())) {
      std::optional<int64_t> kind = ReduceKind(
          m->getName().getStringRef().str(), IsI1Element(op->getOperand(0)));
      bool holes = false;
      for (size_t i = 0; i < rank; i++)
        holes = holes || pad[i].first > 0 || pad[i].second > 0 || bdil[i] > 1;
      // The METALJAX_REDUCE_WINDOW_SKIP_HOLES prototype's monoid arm (mode
      // 3) keeps its materialization.
      foldable = kind.has_value() &&
                 !(kSkipWindowHoles && holes &&
                   !IsIdentityInit(op->getOperand(1), *kind));
    }
  }
  return DecideWindow(src, wd, strides, bdil, wdil, pad, item, foldable, 2, 2,
                      kWindowFoldMax, /*sep_wide=*/true);
}

// Whether a window op materializes in slabs -- and so must run eagerly, slab
// after evaluated slab (`DecideWindow`): `BlockIsPure` keeps every block
// holding one out of the compiled paths.
bool WindowIsSlabbed(mlir::Operation* op) {
  std::optional<WindowDecision> d = WindowOpDecision(op);
  return d.has_value() && d->fold == 0 && d->slabs.count > 1;
}

// --------------------------------------------------------------------------
// the compile decisions' budgets (src/metaljax/ops/control.py)
// --------------------------------------------------------------------------
//
// Each default and the measurement behind it belong to the Python module that
// owns the variable; nothing here is a preference.  In one line each:
//
//  * `kCompileEnabled` -- METALJAX_COMPILE=0 is the global off switch, and it
//    must reproduce the all-eager plugin exactly (interpreter.COMPILE_ENABLED).
//  * `kTraceBudget` -- ops one mx::compile trace may hold, counted loops
//    unrolled.  MLX retains every intermediate of a trace, so an oversized one
//    exhausts Metal's ~500k live-buffer limit.  Compared against `GateCost`:
//    the smaller of the MLIR walk (`BlockCost`) and the post-pass tape
//    (T2, 0.11.7 gap rows).
//  * `kBodyCompile` -- METALJAX_BODY_COMPILE=0 keeps everything compiled
//    EXCEPT while bodies (the targeted mitigation for the command-buffer
//    corruption, which bites REPLAYED bodies).
//  * `kChunkMax` / `kChunkMaxCost` -- how many iterations one chunked replay
//    may unroll, and the body size past which chunking stops paying.
//  * `kCompileBytes` -- bytes one trace may materialize.  The op budget bounds
//    the live-buffer COUNT and says nothing about their SIZE; a jitted
//    parameter init is 365 ops and 15 GB of traffic.  0 disables the gate.
const bool kCompileEnabled = EnvOn("METALJAX_COMPILE");
const int64_t kTraceBudget = EnvInt("METALJAX_TRACE_BUDGET", 20000);
const bool kBodyCompile = EnvOn("METALJAX_BODY_COMPILE");
const int64_t kChunkMax = EnvInt("METALJAX_CHUNK_MAX", 16);
const int64_t kChunkMaxCost = EnvInt("METALJAX_CHUNK_MAX_COST", 1500);
// T4 (the row-10 chunk cadence): a byte bound on one chunked replay, so a
// body that moves gigabytes per iteration replays in SMALL chunks.  Such a
// body is device-bound for a millisecond or more per iteration, a compiled
// call's fixed cost is nothing next to that, and a big chunk costs it twice:
// nothing of the loop reaches the device until the first chunk's graph is
// built and walked (~0.1 ms per unrolled iteration on the DeepSeek-V2-Lite
// decode body), and the replay itself reads slower per iteration the longer
// the chunk.  Measured on that 26-layer, 1.1 GB/iteration loop: K=2 22.5 ms
// per token in-PJRT against 23.7-24.1 at K=16 (logs/t4-chunksubmit).
//
// The bound is on the body's bytes NET OF ITS WRITE-ONLY ACCUMULATORS, and
// it is withheld altogether when those are big -- two facts from the same
// measurement campaign (findings2.txt):
//   * `BlockBytes` charges a `dynamic_update_slice` its whole result, so a
//     loop that stacks one slab per iteration into a carried output (every
//     jax scan `ys`, every remat residual stack, every stacked gradient)
//     reads as gigabytes per iteration while the device does kilobytes of
//     in-place work.  Those bytes say nothing about device time and must
//     not shrink K: texmo's lstm.1024 loop is 427 MB by that count and 0.2
//     ms per iteration, and K=4 there cost 2.2x (K=2 4.9x).
//   * A chunk boundary COPIES those accumulators.  The submission pins the
//     carries until the command buffer completes (runtime/control.cc
//     `run_chunked`), so the next chunk's in-place update cannot donate and
//     copies the stack: 0.35 ms per boundary per 64 MB.  More boundaries on
//     such a loop is a pure loss whatever the rest of the body does (+18 %
//     per step on the maxtext train row at K=2), so a loop whose write-only
//     accumulators exceed `kChunkAccMb` keeps the `kChunkMax` chunk.
// `AccumulatorBytes` finds the accumulators (a DUS/scatter chain from a
// carry argument back to the same-position result, the argument read by
// nothing else).  Never below 2: K=1 is not a chunked replay at all (the
// single-step arm submits on `period`, not per iteration).  0 disables the
// byte bound; a negative kChunkAccMb disables the veto.
const int64_t kChunkBytesMb = EnvInt("METALJAX_CHUNK_BYTES_MB", 2048);
const int64_t kChunkAccMb = EnvInt("METALJAX_CHUNK_ACC_MB", 64);
// The runtime's bound on unrolling a counted loop INSIDE a trace
// (runtime/control.cc run_while's in-trace arm, same number): past 64
// iterations the trace holds more intermediates than Metal's buffer budget
// allows.  `WhileTraceable` must not approve what `run_while` will refuse --
// an approved-then-refused unroll fails the enclosing compiled body at trace
// time and retires its compiled path permanently (the lowering/runtime
// mismatch of notes/topconfs16k-sweep-2026-08-22.md).
const int64_t kUnrollMax = 64;
const int64_t kCompileBytesMb = EnvInt("METALJAX_COMPILE_BYTES_MB", 65536);
const int64_t kCompileBytes =
    std::max<int64_t>(kCompileBytesMb, 0) * (int64_t{1} << 20);

// P30 (the row-10 op-count campaign): the three tape post-passes.  CSE and
// DCE run over every frame; constant folding only inside REGION frames --
// a while body REPLAYS its tape every iteration, so an argument-independent
// subgraph there (maxtext rebuilds its whole [163840, 32] rope table from
// iota twice per layer) is paid 2 x 26 times per decoded token, while a
// @main runs once and a 0-arg program (a checkpoint restore) is nothing BUT
// argument-independent ops that must not be materialized at lower time.
// 0.11.7 dense band, item 1: contract a MIDDLE-contracted weight as a batched
// matmul over its leading free axes rather than copying it into the plain
// arm's [B, K, N] merge.  See LowerDotGeneral for the three conditions.
const bool kDotBatched = EnvOn("METALJAX_DOT_BATCHED");
const bool kCsePass = EnvOn("METALJAX_CSE");
const bool kFoldPass = EnvOn("METALJAX_FOLD");
// The subnormal-divisor fold (`Lowering::LowerDivideFold`), and the decline
// that goes with it.  METALJAX_SUBNORMAL_DIV_FOLD=0 lowers every f32 divide
// literally, as the 0.11.9 lowering did (for A/B and bisection: MX quantize
// is then NaN on zero blocks again).
const bool kSubnormalDivFold = EnvOn("METALJAX_SUBNORMAL_DIV_FOLD");
// ...and its `A / broadcast(select(p, C, y))` arm, OFF since the jax 0.12.1
// pin.  That arm mimicked XLA:CPU's AlgebraicSimplifier rewriting `A /
// broadcast(B)` (B of one use) as `A * broadcast(1/B)` on CPU, after which
// LLVM folded `1 / select(p, C, y)`.  At XLA 97b8433b the rewrite needs fast
// math (algebraic_simplifier.cc HandleDivide: `options_.executing_on_cpu()
// && options_.enable_sink_broadcast() && options_.enable_fast_math()`, the
// non-complex exception removed: "introduces an intermediate rounded
// reciprocal"), which jax's CPU backend does not enable: XLA:CPU divides at
// run time by its DAZ-flushed constant (NaN / inf where 0.12.0.1 gave +-0;
// measured, first-contact cpu-subnormal-select-e8m0.txt and port
// probes/subnormal_div.txt), and so does Metal's plain divide.  The `A /
// Const` arm stays: XLA still inverts a constant divisor at compile time
// (`A / Const` -> `A * (1/Const)`, measured unchanged).  =1 restores the
// 0.12.0 arm (and its out-of-reach decline) for A/B.
const bool kSubnormalDivBcastFold =
    EnvInt("METALJAX_SUBNORMAL_DIV_BCAST_FOLD", 0) != 0;
// The out-of-reach decline (a select of a subnormal constant beyond this
// frame, where XLA:CPU used to bring 1/B to it and fold): with the rewrite
// gone XLA:CPU divides there at run time (NaN / inf), as the plain divide
// here does, so it is off by default; =1 restores it for A/B.
const bool kSubnormalDivOutOfReachDecline =
    EnvInt("METALJAX_SUBNORMAL_DIV_DECLINE", 0) != 0;
// The words that decline names, which `LowerWhile` also looks for: an msl
// kernel is no way around it.
constexpr char kSubnormalSelectOutOfReach[] =
    "a select of a subnormal constant made outside the region that divides "
    "by it";
const int64_t kFoldMaxMb = EnvInt("METALJAX_FOLD_MAX_MB", 96);
const int64_t kFoldTotalMb = EnvInt("METALJAX_FOLD_TOTAL_MB", 256);
// The fold's HOISTED leaves (0.12.1, row 10's decode): a region capture
// whose value is a constant of an enclosing frame folds as if the constant
// sat in the region.  jax 0.12 inlines a scan body into the while region
// (0.11 put it behind `func.call @closed_call`), and XLA's parse then hoists
// every constant of it into @main, so without this the fold starts only from
// the body's iotas.  The same flag owns the three fold rules that came with
// the leaves: a size-1 payload the %.7g guard rejects is kept on the tape
// (with the size-1 cone that computes it) instead of costing the frame its
// whole fold; a payload whose elements are all equal and whose readers are
// all lazy (`FoldLazyElementwise`) is stored as a zero-stride view; and a
// root whose evaluated array IS a leaf's (an identity op over a capture) is
// kept on the tape, never a payload (the capture-alias rule).
// METALJAX_FOLD_HOISTED=0 restores the 0.12.0 fold (no leaves, the
// all-or-nothing size-1 guard, payloads stored as computed).
const bool kFoldHoisted = EnvOn("METALJAX_FOLD_HOISTED");
// The fold's EVALUATION bound, for a pass that reads hoisted leaves: the
// estimated peak of live intermediates the throwaway Program holds while it
// computes the payloads (the byte caps above bound only what is KEPT).  With
// the leaves almost every constant subgraph of a region reaches the
// evaluation -- a branch that never runs, a loop with zero trips -- so an
// interior over this bound gives up the leaves for that frame (the fold it
// had without them).  The default is METALJAX_FOLD_TOTAL_MB's: the
// evaluation may hold what one frame may keep.  Row 10's YaRN table, the
// case the leaves exist for, is estimated at 130 MB (the row10decode rope
// probe, 2026-11-30); the review's never-taken branch over a 256 MiB iota
// at 512 MB; a never-taken reduce of a 1 GiB splat at 1 GiB (a broadcast
// read by a reduce or a matmul is charged in full: MLX densifies it).
const int64_t kFoldEvalMb = EnvInt("METALJAX_FOLD_EVAL_MB", 256);

// METALJAX_SCATTER_APPEND: the single-window SET fast path (`LowerScatter`,
// the drop-strategy block).  A SET whose index batch holds exactly ONE
// coordinate writes exactly one contiguous window, which `mx::slice_update`
// does in one pass; the dummy pad the SET rule otherwise takes needs three
// (concatenate the operand with a window of zeros, scatter into the extended
// copy, slice the pad back off).
//
//   0  off -- every scatter takes the strategy it took before this knob
//   1  only when the start index is PROVABLY in bounds, so XLA's OOB drop
//      cannot fire and the write needs no drop machinery at all
//   2  (default) also when it is not, guarded by a window-sized read-back:
//      the indices are clamped already, so writing the current contents back
//      IS the drop, and it costs one window rather than three passes
const int64_t kScatterAppend = EnvInt("METALJAX_SCATTER_APPEND", 2);

// An entry two structurally identical copies of which always hold the same
// value -- what CSE may merge and DCE may drop when unread.  Control flow and
// host calls have effects (a while reads its condition on the host); rng,
// scatter and fft are excluded for caution, not correctness: float scatter-add
// is order-nondeterministic on GPU (merging two would be LEGAL -- any one
// execution's value serves both readers -- but keeping them apart preserves
// the exact per-run behaviour the differential tests recorded), and fft has
// the async-eval race history (CLAUDE.md item 20).
bool PurePassOp(int op) {
  switch (op) {
    case kWhile:
    case kIf:
    case kCase:
    case kMslScan:
    case kHostCall:
    case kToken:
    case kRng:
    case kScatter:
    case kSelectAndScatter:
    case kGenericReduce:
    case kFft:
      return false;
    default:
      return true;
  }
}

// ...and the subset the constant-folding pass may EVALUATE at lower time.
// The recognizer emits read packed weights and were rewritten for their
// runtime behaviour, conv is heavy machinery a constant program never holds
// in practice, and kConstant is the leaf the pass starts from rather than
// something it folds.
bool FoldableOp(int op) {
  if (!PurePassOp(op)) return false;
  switch (op) {
    case kQmm:
    case kSdpa:
    case kSdpaMask:
    case kMoeEIdx:
    case kMoeTIdx:
    case kMoeGather:
    case kMoeConcat:
    case kMoeView:
    case kMoeDot:
    case kMoeTail:
    case kRaggedDot:
    case kRaggedIdx:
    case kStackedDot:
    // The gated delta step holds recurrent state and launches a generated
    // kernel: never evaluated at lower time.
    case kGdnStep:
    case kApproxTopK:
    case kConv:
    case kConstant:
      return false;
    default:
      return true;
  }
}

// The tape-level image of `IsViewOp`: the ops whose MLX handler may hand back
// a view of an operand.  What the folded-constant taint has to ride through so
// the output-copy rule (XLA's no-alias contract) still sees a payload behind a
// reshape.
bool ViewOpcode(int op) {
  switch (op) {
    case kReshape:
    case kTranspose:
    case kConvert:
    case kSlice:
    case kBroadcastInDim:
    case kConcatenate:
    case kDynamicSlice:
    case kBitcastConvert:
      return true;
    default:
      return false;
  }
}

// The fold's LAZY readers: the tape ops whose handler reads a zero-stride
// (broadcast) operand in place, through its strides, without first copying
// it to a dense buffer.  One notion serves the fold twice: the evaluation
// estimate (a broadcast read only by these costs nothing beyond its source)
// and the uniform rule (a payload read only by these may be a one-element
// view).  Admitted:
//   * the elementwise ops (unary, binary, compare/select/clamp, fma, the
//     dtype and complex-part ops, the bit counts): MLX's elementwise kernels
//     take general strides.  Excluded among them: kRemainder (the float fmod
//     kernel flattens its operands -- a reshape of a broadcast copies -- and
//     a custom kernel binds them row-contiguous) and kTan / kTanh (the
//     complex64 forms are custom kernels with row-contiguous inputs; the
//     tape does not say which dtype an entry has, so both are out);
//   * the pure views kReshape, kTranspose, kSlice and kBroadcastInDim, which
//     are lazy only if THEIR readers are (`FoldReadsLazily` follows them).
//     A reshape MLX cannot express in strides copies, but into its own
//     result, which the estimate charges in full anyway; an all-zero-stride
//     uniform view reshapes as a view.
// Everything else -- reduce, dot_general, sort, gather/scatter, reduce_window,
// pad, concatenate, dynamic slices, control flow, msl kernels, host calls --
// is NOT lazy: MLX's reduce and matmul copy a broadcast operand to a dense
// buffer (GeneralReduce / check_transpose -> contiguous_copy_gpu), and the
// rest are not proven otherwise.
//
// An explicit list, not an opcode range (review CROSS-3): an op added to
// the enum is NOT lazy until someone has read its handler and listed it
// here.  The 0.12.1 port's kExp2 / kLog2 (MLX ops: exp2_f32's composition,
// mx::log2) and kCosh / kSinh / kAcos / kAsin (mx::cosh / sinh / arccos /
// arcsin, halves through astype) read strides like the rest.
bool FoldLazyElementwise(int op) {
  switch (op) {
    // unary
    case kAbs: case kCbrt: case kCeil: case kCos: case kErf: case kErfInv:
    case kExp: case kExpm1: case kFloor: case kIsFinite: case kLog:
    case kLog1p: case kLogistic: case kNegate: case kNot: case kRoundAfz:
    case kRoundEven: case kRsqrt: case kSign: case kSin: case kSqrt:
    case kSquare:
    case kExp2: case kLog2:
    case kCosh: case kSinh: case kAcos: case kAsin:
    // binary (not kRemainder)
    case kAdd: case kMultiply: case kSubtract: case kMaximum: case kMinimum:
    case kAnd: case kOr: case kXor: case kDivide: case kPower: case kAtan2:
    case kShiftLeft: case kShiftRightLogical: case kShiftRightArithmetic:
    // selection
    case kCompare: case kSelect: case kClamp:
    // ternary: stablehlo.fma in all three modes reads a zero-stride operand
    // in place -- kFmaMlx is MLX's strided ternary kernel (or a fused
    // Compiled one), kFmaUnfused a multiply and an add, and kFmaKernel's
    // `one_value` (ops_elementwise.cc) passes an operand holding ONE value
    // (a uniform payload's view: data_size() == 1) as a one-element view.
    // A uniform payload computed from a hoisted constant and read by an fma
    // in a cond branch was held dense (0.25 MB at 2^16 f32) while kFma was
    // out of this list, and is a one-element view with it (tests/test_fma_
    // mlx.py test_uniform_payload_read_by_fma_is_a_view).  (Under kFmaKernel
    // a NON-uniform broadcast is flattened to a full copy, the result-sized
    // kind of transient METALJAX_FOLD_EVAL_MB does not count.)
    case kFma:
    case kConvert:
    case kReducePrecision:
    case kReal:
    case kImag:
    case kMakeComplex:
    case kPopcnt:
    case kClz:
      return true;
    default:
      return false;
  }
}

bool FoldPureView(int op) {
  switch (op) {
    case kReshape:
    case kTranspose:
    case kSlice:
    case kBroadcastInDim:
      return true;
    default:
      return false;
  }
}

std::string OpcodeName(int code) {
  for (const std::pair<std::string, int>& kv : opcodes())
    if (kv.second == code) return kv.first;
  return absl::StrCat("op", code);
}

// ops/elementwise.py `_roundtrips_as_literal`: whether MLX can bake `v` into
// generated Metal source without loss.  mx::compile inlines RANK-0 constants
// as decimal literals printed with 7 significant digits, one short of
// float32's round-trip requirement of 9 -- measured over 4000 random f32
// constants, 2675 came back from a fused kernel 1 ULP away from the correctly
// rounded product, and `float32("%.7g" % c)` predicted the compiled result in
// 4000/4000 cases.  One ULP is normally invisible until an ill-conditioned
// consumer magnifies it: `tan(pi/2 - pi*q)` (scipy.stats.cauchy.isf) reaches
// 4.7e-3 relative error near the pole against 2.3e-7 for the same graph run
// eagerly.
//
// The comparison is the Python's, in DOUBLE: a decimal that parses back to a
// different double but rounds to the same float would in fact survive the
// Metal compiler's own parse, so this errs towards the buffer.
//
// Status on the vendored MLX: the 7-digit premise was fixed upstream by
// #4511 (v0.32.3: real constants print with max_digits10), so since 0.12.0
// this guard is conservative for floats, not needed.  Whether to retire it
// is an open follow-up: baking more constants makes kernel sources
// value-dependent (more distinct libraries).
//
// A NEGATIVE ZERO is refused, at every width (`LiteralSafe`).  History: MLX
// printed a baked -0.0 as the integer literal `-0`, i.e. +0.0 -- fixed in the
// fork, branch compiled-negative-zero-constant.  Why the refusal stays on a
// fixed MLX: given a true -0.0 literal, the Metal compiler folds x + (-0.0)
// to x, which skips the add -- and the computed add is what flushes a
// denormal x to zero, as the GPU's f32 arithmetic does everywhere else, and
// what the unit-add-window rows of tests/test_reduction.py pin (a zero init
// other than +0 is COMPUTED as x + init, 0.11.9's answer).  As a one-element
// buffer the add is executed and only the sign of zero changes.
// tests/test_negative_zero_constant.py pins the sign end to end.
bool RoundTripsAsLiteral(float v) {
  if (v == 0.0f && std::signbit(v)) return false;
  char text[64];
  std::snprintf(text, sizeof(text), "%.7g", static_cast<double>(v));
  return std::strtod(text, nullptr) == static_cast<double>(v);
}

// The literal rule for ONE element of a float of any width, read from its
// storage bytes: f32 by `RoundTripsAsLiteral`, complex64 by it on each part
// (MLX bakes a rank-0 complex too; a -0.0 part is what matters, the unit-add-
// window rows' complex inits); f16 and bf16 bake every value exactly (7
// digits round-trip 11 and 8 mantissa bits) except a negative zero, refused
// for the reason above.  Other dtypes are always safe.
bool LiteralSafe(const char* raw, mx::Dtype dt) {
  if (dt == mx::float32 || dt == mx::complex64) {
    const int parts = dt == mx::complex64 ? 2 : 1;
    for (int p = 0; p < parts; p++) {
      float v;
      std::memcpy(&v, raw + p * sizeof(float), sizeof(v));
      if (!RoundTripsAsLiteral(v)) return false;
    }
    return true;
  }
  if (dt == mx::float16 || dt == mx::bfloat16) {
    uint16_t b;
    std::memcpy(&b, raw, sizeof(b));
    return b != 0x8000u;  // -0.0 in both layouts
  }
  return true;
}

// ...for an evaluated one-element array.
bool LiteralSafe(const mx::array& v) {
  return LiteralSafe(v.data<char>(), v.dtype());
}

// An mx::array owning a fresh copy of `bytes` host bytes.  MLX frees it.
mx::array OwnedArray(const char* src, size_t nbytes, const mx::Shape& shape,
                     mx::Dtype dtype) {
  void* buf = std::malloc(nbytes == 0 ? 1 : nbytes);
  if (buf == nullptr) throw std::bad_alloc();
  if (nbytes != 0) std::memcpy(buf, src, nbytes);
  return mx::array(buf, shape, dtype, [](void* p) { std::free(p); });
}

// --------------------------------------------------------------------------
// the analyses a control-flow entry carries (src/metaljax/ops/control.py)
// --------------------------------------------------------------------------
//
// A while entry records the answers to three questions the executor is not
// allowed to ask for itself: is this the counted loop jax emits for
// scan/fori_loop, what does one iteration cost, and how often must the loop
// settle its carries.  Each is transliterated from the Python function named
// beside it, cache and all -- the caches are on the Interpreter there and on
// the `LowerContext` here, because the same block is walked once per enclosing
// analysis and the whole-model bodies are large.

// `_analyze_counted`'s answer: the carry index of the counter, and where the
// bound comes from.
struct Counted {
  enum Kind { kStatic, kCarry, kValue };
  int64_t k = 0;
  Kind kind = kStatic;
  int64_t n = 0;        // kStatic: the bound N; kCarry: the carry index
  mlir::Value value;    // kValue: the captured value holding N
};

// Everything shared by the frames of ONE lowering: the module (symbol lookup
// for inlined callees) and the analysis caches.  Each one is the Interpreter
// cache named beside it, and each is keyed by BLOCK for the same reason: the
// same block is walked once per enclosing analysis, and whole-model bodies are
// large.
struct LowerContext {
  mlir::ModuleOp module;
  // The recognizers' plan for this module, or null when nothing was
  // recognized (the compile-time lowering, which has no buffers to pack
  // from, always runs with none).  Absorbed ops get no entry and no slot;
  // a root lowers to its fused opcode instead of itself.
  const RewritePlan* plan = nullptr;
  absl::flat_hash_map<mlir::Block*, int64_t> cost;   // interp._cost_cache
  // interp._counted_cache, keyed by the COND block exactly as the Python one
  // is (no two while ops can share one).
  absl::flat_hash_map<mlir::Block*, std::optional<Counted>> counted;
  absl::flat_hash_map<mlir::Block*, int64_t> bytes;    // interp._bytes_cache
  absl::flat_hash_map<mlir::Block*, bool> pure;        // interp._pure_cache
  // interp._traceable_cache, keyed by the loop's BODY block as the Python is.
  absl::flat_hash_map<mlir::Block*, bool> traceable;
  // T2 (0.11.7 gap rows, item 2): the POST-PASS tape cost of every block
  // this lowering has finished -- what `Lowering::Finish` counted after
  // CSE/fold/DCE, a region entry charged its trips (`Pending::trace_cost`).
  // Filled by `LowerBlock`, read by the two compile gates through
  // `GateCost`.
  // Absent for a block not yet lowered, which the gates treat as "MLIR
  // count only", i.e. exactly the decision they took before this map existed.
  absl::flat_hash_map<mlir::Block*, int64_t> tape_cost;
  // interp._bytes_gated: blocks the byte gate has already reported. A RECORD,
  // not an authority -- the decision depends on how many copies are asked for.
  absl::flat_hash_set<mlir::Block*> gated;
  // interp._msl_cache, keyed by (body block, trip, start) exactly as the
  // Python one is.  Building a plan generates a Metal kernel, and the three
  // callers that ask -- the cost walk, the traceability question and the
  // lowering itself -- must get the SAME answer or the compile decisions and
  // the tape would disagree about what this loop is.
  std::map<std::tuple<mlir::Block*, int64_t, int64_t>,
           std::shared_ptr<MslPlanned>>
      msl;
};

// interpreter.free_values: the SSA values used inside `block` but defined
// outside it, in FIRST-USE order.  The order is part of the encoding, not an
// implementation detail: captures become the region Program's trailing
// arguments in exactly this order, and a counted loop whose bound is captured
// records the bound's index into this list.
std::vector<mlir::Value> FreeValues(mlir::Block& block) {
  llvm::DenseSet<mlir::Value> defined;
  llvm::DenseSet<mlir::Value> seen;
  std::vector<mlir::Value> free;
  std::function<void(mlir::Block&)> walk = [&](mlir::Block& blk) {
    for (mlir::BlockArgument a : blk.getArguments()) defined.insert(a);
    for (mlir::Operation& op : blk) {
      for (mlir::Value v : op.getOperands()) {
        if (!defined.contains(v) && seen.insert(v).second) free.push_back(v);
      }
      for (mlir::Region& r : op.getRegions())
        for (mlir::Block& b : r.getBlocks()) walk(b);
      for (mlir::Value v : op.getResults()) defined.insert(v);
    }
  };
  walk(block);
  return free;
}

// tape.py `_uses_packs`: whether `block`, or anything it calls, holds a root
// that reads packed weights.  The packs are threaded into a region only then
// -- every capture is an input of the region's Program, and a compiled body
// pays for inputs it never uses.
bool UsesPacks(const RewritePlan* plan, mlir::ModuleOp module,
               mlir::Block& block,
               llvm::DenseSet<mlir::Operation*>* seen = nullptr) {
  if (plan == nullptr) return false;
  llvm::DenseSet<mlir::Operation*> local;
  if (seen == nullptr) seen = &local;
  for (mlir::Operation& op : block) {
    auto it = plan->qmm_roots.find(&op);
    if (it != plan->qmm_roots.end() && it->second->nvals > 0) return true;
    // ...a stacked dot whose weights were RELAID into a pack (B3)...
    auto sd = plan->stacked_roots.find(&op);
    if (sd != plan->stacked_roots.end() && sd->second->relayout &&
        sd->second->pack_slot >= 0)
      return true;
    // ...a stacked SIBLING pack, read where its root dot is...
    auto sp = plan->stacked_pack_roots.find(&op);
    if (sp != plan->stacked_pack_roots.end() && sp->second->pack_slot >= 0)
      return true;
    // ...a projection pack (B6), read where its root dot is...
    auto pj = plan->proj_roots.find(&op);
    if (pj != plan->proj_roots.end() && pj->second->pack_slot >= 0)
      return true;
    // ...and an expert gather whose dots read a pack of their own.
    auto moe = plan->moe_roots.find(&op);
    if (moe != plan->moe_roots.end()) {
      for (const MoeNode& n : moe->second->order)
        if (n.kind == MoeNode::kDot && n.pack != nullptr &&
            n.pack->nvals > 0)
          return true;
    }
    const absl::string_view name = View(op.getName().getStringRef());
    if (name == "func.call" || name == "stablehlo.composite") {
      auto sym = op.getAttrOfType<mlir::FlatSymbolRefAttr>(
          name == "func.call" ? "callee" : "decomposition");
      if (sym) {
        auto fn = module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
        if (fn && fn.getBody().getBlocks().size() == 1 &&
            seen->insert(fn.getOperation()).second &&
            UsesPacks(plan, module, fn.getBody().front(), seen))
          return true;
      }
    }
    for (mlir::Region& r : op.getRegions())
      for (mlir::Block& b : r.getBlocks())
        if (UsesPacks(plan, module, b, seen)) return true;
  }
  return false;
}

// ops/control.py `_splat_int`: the value of a rank-0 INTEGER constant, or
// nothing.  Python reached this through `int(...)` on the decoded numpy
// scalar, which TRUNCATES a float -- and so did this port, which made a
// float-counter while loop (`i < 2.5`, or `i += 1.5`) look counted with a
// truncated bound or a step of 1, and the counted path, which never evaluates
// the cond, ran the wrong number of iterations.  Every reader is integer-typed
// now (`AnalyzeCounted` takes integer counters only, so its bound, step and
// start share an integer type; dynamic_slice and dynamic_update_slice starts
// are integers by the verifier), so a float constant is simply not one.
std::optional<int64_t> SplatInt(mlir::Operation* op) {
  if (op == nullptr) return std::nullopt;
  auto cst = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(op);
  if (!cst) return std::nullopt;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!t || t.getRank() != 0) return std::nullopt;
  auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
  if (!dense || dense.getNumElements() != 1) return std::nullopt;
  mlir::Type el = t.getElementType();
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(el)) {
    if (it.getWidth() > 64) return std::nullopt;
    const llvm::APInt v = *dense.getValues<llvm::APInt>().begin();
    if (it.isUnsigned() || it.getWidth() == 1)
      return static_cast<int64_t>(v.getZExtValue());
    return v.getSExtValue();
  }
  return std::nullopt;
}

// ops/control.py `_static_start`: the static initial value of carry `k`.
std::optional<int64_t> StaticStart(mlir::Operation* op, int64_t k) {
  if (k < 0 || k >= static_cast<int64_t>(op->getNumOperands()))
    return std::nullopt;
  return SplatInt(PeelShardingAliases(op->getOperand(static_cast<unsigned>(k)))
                      .getDefiningOp());
}

// ops/control.py `_cond_has_effects`: a cond region with host-visible side
// effects must take the DYNAMIC path, because the counted fast path never
// executes the cond at all.
bool CondHasEffects(LowerContext& ctx, mlir::Block& block) {
  for (mlir::Operation& o : block) {
    const llvm::StringRef n = o.getName().getStringRef();
    if (n == "stablehlo.custom_call") {
      auto attr = o.getAttrOfType<mlir::BoolAttr>("has_side_effect");
      if (attr && attr.getValue()) return true;
    }
    if (n == "func.call" || n == "stablehlo.composite") {
      auto sym = o.getAttrOfType<mlir::FlatSymbolRefAttr>(
          n == "func.call" ? "callee" : "decomposition");
      if (sym) {
        auto fn = ctx.module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
        if (fn && !fn.getBody().empty() &&
            CondHasEffects(ctx, fn.getBody().front()))
          return true;
      }
    }
    for (mlir::Region& r : o.getRegions())
      for (mlir::Block& b : r.getBlocks())
        if (CondHasEffects(ctx, b)) return true;
  }
  return false;
}

// ops/control.py `_analyze_counted`, structure for structure.  The shape jax
// emits for scan/fori_loop:
//
//   cond:  %n = constant N            (or N captured from an enclosing scope,
//                                      or carried unchanged in the state)
//          %p = compare LT, %arg_k, %n
//          return %p
//   body:  ... return ..., add(%arg_k, 1), ...
//
// Getting this WRONG in the permissive direction is not a cadence question:
// the counted path never evaluates the condition, so a loop wrongly called
// counted runs the wrong number of iterations.  Every test below is therefore
// the Python one, including the ones that look redundant.
std::optional<Counted> AnalyzeCounted(LowerContext& ctx, mlir::Operation* op) {
  if (op->getNumRegions() != 2) return std::nullopt;
  if (op->getRegion(0).getBlocks().size() != 1 ||
      op->getRegion(1).getBlocks().size() != 1)
    return std::nullopt;
  mlir::Block& cond = op->getRegion(0).front();
  auto cached = ctx.counted.find(&cond);
  if (cached != ctx.counted.end()) return cached->second;

  std::optional<Counted> result;
  do {
    if (CondHasEffects(ctx, cond)) break;
    mlir::Operation* ret = cond.getTerminator();
    if (ret == nullptr || ret->getNumOperands() < 1) break;
    // Sharding annotations are looked through (metal_alias.h): under an
    // explicit mesh jax wraps the counter, the bound, the increment and the
    // returned counter in `sdy.sharding_constraint`, and a scan that is not
    // counted loses its kernel and syncs the host every iteration.
    auto cmp = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
        PeelShardingAliases(ret->getOperand(0)).getDefiningOp());
    if (!cmp ||
        cmp.getComparisonDirection() != mlir::stablehlo::ComparisonDirection::LT)
      break;
    auto lhs = mlir::dyn_cast<mlir::BlockArgument>(
        PeelShardingAliases(cmp->getOperand(0)));
    if (!lhs || lhs.getOwner() != &cond) break;
    // An INTEGER counter (rank 0, not a bool).  The counted path runs
    // `item_int(bound) - item_int(start)` iterations and never evaluates the
    // cond, which is that loop only when the counter's arithmetic is exact
    // integer arithmetic.  A float counter is not -- a non-integral bound or
    // start truncates, a carried or captured bound is not even visible here,
    // and past 2^24 (f32; 2^11 f16, 2^8 bf16) `i + 1` stops moving -- so it
    // takes the dynamic path, which evaluates the cond every iteration.  jax's
    // scan and fori_loop counters are integers.
    {
      auto ct = mlir::dyn_cast<mlir::RankedTensorType>(lhs.getType());
      auto el = ct ? mlir::dyn_cast<mlir::IntegerType>(ct.getElementType())
                   : nullptr;
      if (!ct || ct.getRank() != 0 || !el || el.getWidth() == 1) break;
    }
    const int64_t k = lhs.getArgNumber();
    mlir::Value rhs = PeelShardingAliases(cmp->getOperand(1));
    mlir::Block& body = op->getRegion(1).front();
    mlir::Operation* body_ret = body.getTerminator();
    if (body_ret == nullptr) break;

    Counted found;
    found.k = k;
    bool have_bound = false;
    if (mlir::Operation* def = rhs.getDefiningOp()) {
      // Defined by an op: only a rank-0 integer constant is a bound (the
      // compare's operands share the counter's integer element type).
      std::optional<int64_t> n = SplatInt(def);
      if (n.has_value()) {
        found.kind = Counted::kStatic;
        found.n = *n;
        have_bound = true;
      }
    } else if (auto ra = mlir::dyn_cast<mlir::BlockArgument>(rhs)) {
      if (ra.getOwner() == &cond) {
        // Carried in the loop state (lbfgs carries maxiter): counted only if
        // the body forwards it unchanged.
        const unsigned j = ra.getArgNumber();
        if (j < body_ret->getNumOperands() && j < body.getNumArguments() &&
            PeelShardingAliases(body_ret->getOperand(j)) ==
                body.getArgument(j)) {
          found.kind = Counted::kCarry;
          found.n = j;
          have_bound = true;
        }
      } else {
        // A block argument of an enclosing scope: a capture of the cond.
        found.kind = Counted::kValue;
        found.value = rhs;
        have_bound = true;
      }
    }
    if (!have_bound) break;

    // ...and the body must return arg_k + 1 at position k.
    if (k >= static_cast<int64_t>(body.getNumArguments()) ||
        k >= static_cast<int64_t>(body_ret->getNumOperands()))
      break;
    mlir::Operation* add =
        PeelShardingAliases(body_ret->getOperand(static_cast<unsigned>(k)))
            .getDefiningOp();
    if (add == nullptr || add->getName().getStringRef() != "stablehlo.add" ||
        add->getNumOperands() != 2)
      break;
    const mlir::Value barg = body.getArgument(static_cast<unsigned>(k));
    bool ok = false;
    for (int swap = 0; swap < 2; swap++) {
      const mlir::Value x = PeelShardingAliases(add->getOperand(swap));
      const mlir::Value y = PeelShardingAliases(add->getOperand(1 - swap));
      if (x == barg && SplatInt(y.getDefiningOp()) == std::optional<int64_t>(1))
        ok = true;
    }
    if (ok) result = found;
  } while (false);

  ctx.counted[&cond] = result;
  return result;
}

// ops/control.py `_msl_plan_for`: build (and cache) an msl_scan plan for a
// statically-counted loop, or nullptr.  Asked by the cost walk, by the
// traceability question and by the lowering -- the same three callers the
// Python has, through the same cache, because a loop that takes a kernel on
// one engine and an interpreted loop on the other would compute its carries by
// different arithmetic.
std::shared_ptr<MslPlanned> MslPlanFor(LowerContext& ctx,
                                       mlir::Operation* op) {
  if (!MslEnabled()) return nullptr;
  std::optional<Counted> counted = AnalyzeCounted(ctx, op);
  if (!counted.has_value() || counted->kind != Counted::kStatic) return nullptr;
  const int64_t k = counted->k;
  std::optional<int64_t> start = StaticStart(op, k);
  if (!start.has_value()) return nullptr;
  const int64_t trip = counted->n - *start;
  if (trip <= 0) return nullptr;
  mlir::Block& body = op->getRegion(1).front();
  const auto key = std::make_tuple(&body, trip, *start);
  auto cached = ctx.msl.find(key);
  if (cached != ctx.msl.end()) return cached->second;
  // Ordered-effect carries are not kernel-representable, and the analyzer
  // would raise deep inside on the non-tensor type.
  for (mlir::BlockArgument a : body.getArguments()) {
    if (IsToken(a)) {
      ctx.msl[key] = nullptr;
      return nullptr;
    }
  }
  MslEnv env;
  env.module = ctx.module;
  env.counted = [&ctx](mlir::Operation* inner)
      -> std::optional<std::pair<int64_t, int64_t>> {
    std::optional<Counted> c = AnalyzeCounted(ctx, inner);
    if (!c.has_value() || c->kind != Counted::kStatic) return std::nullopt;
    return std::make_pair(c->k, c->n);
  };
  env.static_start = [](mlir::Operation* inner, int64_t kk) {
    return StaticStart(inner, kk);
  };
  // `_try_hoist`'s `o.name not in REGISTRY`: only an op this engine can run
  // may be lifted out of the body and evaluated per call.
  env.op_supported = [](llvm::StringRef name) {
    return OpcodeTable().contains(std::string(name));
  };
  env.subnormal_f32 = [module = ctx.module](mlir::Value v) {
    return MaySubnormalF32(module, v);
  };
  std::string why;
  std::shared_ptr<MslPlanned> plan =
      BuildMslPlan(env, body, k, trip, *start, &why);
  if (MslDebug()) {
    if (plan == nullptr) {
      std::fprintf(stderr, "[metaljax] msl_scan: not eligible (%s)\n",
                   why.c_str());
    } else {
      // The carry census (`counters=` / `passthrough=`) is part of the line
      // because the classification is exactly what the 2026-09-02
      // non-counter-carry bug got wrong, and it is invisible in the answer
      // until a wrong one comes out: `counters` must be 1 -- the induction
      // variable and nothing else -- for every loop `_analyze_counted`
      // claimed.
      std::fprintf(stderr,
                   "[metaljax] msl_scan: compiled plan trip=%lld mode=%s "
                   "lanes=%lld counters=%zu passthrough=%zu states=%zu "
                   "stacked=%zu packed=%lld lane=%s\n",
                   static_cast<long long>(plan->trip), plan->mode.c_str(),
                   static_cast<long long>(plan->N), plan->counters.size(),
                   plan->passthrough.size(), plan->state_pos.size(),
                   plan->stacked_pos.size(),
                   static_cast<long long>(plan->num_packed),
                   absl::StrJoin(plan->lane_shape(), ",").c_str());
      // The generated MSL, on request: a build error's line numbers point
      // into MLX's prepended preamble, so the source is what an
      // investigation actually needs (the bf16 float->bfloat conversion
      // hunt is what made this a knob).
      if (std::getenv("MJDBG_MSL_SOURCE") != nullptr)
        std::fprintf(stderr, "[metaljax] msl source %s:\n%s\n",
                     plan->kernel_name.c_str(), plan->source.c_str());
    }
  }
  ctx.msl[key] = plan;
  return plan;
}

// ops/gather.py `_scatter_combiner`: which `.at[]` method the update
// computation is, read structurally out of the region.  `kApply` is a body
// that computes something else entirely (jax's scatter_apply); it is not in
// this opcode's plan, but it IS what decides the cost of the op, so it is a
// value here rather than an error.
enum class Combiner { kSet, kAdd, kMultiply, kMaximum, kMinimum, kSubtract,
                      kApply, kNonUpdate, kBad };

// ops/gather.py `_scatter_combiner`'s own words, for a decline message.
absl::string_view CombinerName(Combiner c) {
  switch (c) {
    case Combiner::kSet: return "set";
    case Combiner::kAdd: return "add";
    case Combiner::kMultiply: return "multiply";
    case Combiner::kMaximum: return "maximum";
    case Combiner::kMinimum: return "minimum";
    case Combiner::kSubtract: return "subtract";
    case Combiner::kApply: return "apply";
    default: return "unknown";
  }
}

// The tape's method code, in the order runtime/ops_index.cc switches on
// (tape.py `_SCATTER_METHODS`).  Nothing else is a method.
std::optional<int64_t> MethodCode(Combiner c) {
  switch (c) {
    case Combiner::kSet: return 0;
    case Combiner::kAdd: return 1;
    case Combiner::kMultiply: return 2;
    case Combiner::kMaximum: return 3;
    case Combiner::kMinimum: return 4;
    case Combiner::kSubtract: return 5;
    default: return std::nullopt;
  }
}

Combiner ScatterCombiner(mlir::Operation* op) {
  if (op->getNumRegions() != 1 || op->getRegion(0).getBlocks().size() != 1)
    return Combiner::kBad;
  mlir::Block& block = op->getRegion(0).front();
  // The body's ops with its identity aliases left out, and every value read
  // through them (metal_alias.h): under `jax.set_mesh` jax wraps a scatter
  // body's arguments and result in `sdy.sharding_constraint`, and
  // `x.at[i].add(u)` must still be the add method, not a computed body.
  std::vector<mlir::Operation*> body;
  for (mlir::Operation& o : block)
    if (!IsIdentityAlias(&o)) body.push_back(&o);
  const std::vector<mlir::Value> args(block.getArguments().begin(),
                                      block.getArguments().end());
  auto is_return = [](mlir::Operation* o) {
    return o->getName().getStringRef() == "stablehlo.return";
  };
  if (body.size() == 1 && is_return(body[0])) {
    // `return %update`: an assignment.  Returning anything else (the OPERAND,
    // say) is a body this opcode cannot express.
    if (body[0]->getNumOperands() == 1 && args.size() == 2 &&
        PeelAliases(body[0]->getOperand(0)) == args[1])
      return Combiner::kSet;
    return Combiner::kNonUpdate;
  }
  if (body.size() == 2 && is_return(body[1]) &&
      body[1]->getNumOperands() == 1 && body[0]->getNumResults() == 1 &&
      PeelAliases(body[1]->getOperand(0)) == body[0]->getResult(0)) {
    const absl::string_view n = View(body[0]->getName().getStringRef());
    Combiner c = Combiner::kBad;
    if (n == "stablehlo.add") c = Combiner::kAdd;
    else if (n == "stablehlo.multiply") c = Combiner::kMultiply;
    else if (n == "stablehlo.maximum") c = Combiner::kMaximum;
    else if (n == "stablehlo.minimum") c = Combiner::kMinimum;
    else if (n == "stablehlo.subtract") c = Combiner::kSubtract;
    // A genuine combiner takes BOTH block arguments and returns its result:
    // an f(operand)-style body (scatter_apply's) must not be mistaken for
    // one, and subtract is order-sensitive where the rest are commutative.
    if (c != Combiner::kBad && args.size() == 2 &&
        body[0]->getNumOperands() == 2) {
      const mlir::Value x = PeelAliases(body[0]->getOperand(0));
      const mlir::Value y = PeelAliases(body[0]->getOperand(1));
      if (c == Combiner::kSubtract) {
        if (x == args[0] && y == args[1]) return c;
      } else if ((x == args[0] && y == args[1]) ||
                 (x == args[1] && y == args[0])) {
        return c;
      }
    }
  }
  // Anything else built out of stablehlo/chlo ops (and aliases, which the
  // computed-body lowering binds to their operands) is jax's scatter_apply.
  for (mlir::Operation& o : block) {
    const llvm::StringRef n = o.getName().getStringRef();
    if (!n.starts_with("stablehlo.") && !n.starts_with("chlo.") &&
        !IsIdentityAlias(&o))
      return Combiner::kBad;
  }
  return Combiner::kApply;
}

int64_t BlockCost(LowerContext& ctx, mlir::Block& block);

// ops/control.py `_scatter_cost`: a computed body with possibly-duplicate
// indices is replayed once per update (the sequential apply path in
// ops/gather.py), so charge the whole expansion rather than a single body.
// Never fails -- every uncertain answer falls back to one body, which is what
// the Python function's bare `except` does.
//
// `ScatterExpansion` is the multiplier alone (how many times the body is
// charged), shared with the tape-side walk so the two estimators expand the
// same scatter the same number of times.
int64_t ScatterExpansion(mlir::Operation* op) {
  auto unique = op->getAttrOfType<mlir::BoolAttr>("unique_indices");
  if (unique && unique.getValue()) return 1;
  if (ScatterCombiner(op) != Combiner::kApply) return 1;
  if (op->getNumOperands() < 2) return 1;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
  auto dn = op->getAttrOfType<mlir::stablehlo::ScatterDimensionNumbersAttr>(
      "scatter_dimension_numbers");
  if (!t || !dn) return 1;
  const int64_t ivd = dn.getIndexVectorDim();
  int64_t n = 1;
  for (int64_t i = 0; i < t.getRank(); i++) {
    if (i == ivd) continue;
    if (t.getShape()[i] < 0) return 1;
    n *= t.getShape()[i];
  }
  return std::max<int64_t>(n, 1);
}

int64_t ScatterCost(LowerContext& ctx, mlir::Operation* op) {
  int64_t body = 0;
  for (mlir::Region& r : op->getRegions())
    for (mlir::Block& b : r.getBlocks()) body += BlockCost(ctx, b);
  return ScatterExpansion(op) * body;
}

// --------------------------------------------------------------------------
// the estimators' recognizer arm (ops/control.py `_block_cost` /
// `_block_bytes`, the `skip`/`roots` half)
// --------------------------------------------------------------------------
//
// A compile decision must be taken over the program that will RUN, and with a
// plan in hand that is the rewritten one: an absorbed op never executes, and a
// root is one fused kernel rather than the chain it replaces.  Charging the
// literal IR is what kept the E2B-int4 decode body (777 quantized dots, ~83
// dequant units each) over `METALJAX_TRACE_BUDGET`, so the loop ran op by op
// and the row measured 3.1x of Stage 1 with every dot fused
// (benchmarks/perf-2026-08-native-baseline.md, item 6).
//
// Both functions consult the plan only when there is one: phase 1 lowers with
// `ctx.plan == nullptr` and is unchanged, and so are the prologue cones, which
// must compute exactly the chain the emit absorbs.

// `_block_cost`'s cost table: 2 for a quantized matmul or an expert gather
// (they merge into one State in the Python, which charges the pair 2), 3 for a
// fused attention.  0 = not a root.
int64_t RootCostUnit(const RewritePlan& plan, mlir::Operation* op) {
  if (plan.qmm_roots.count(op) || plan.moe_roots.count(op) ||
      plan.ragged_roots.count(op) || plan.stacked_roots.count(op) ||
      plan.stacked_pack_roots.count(op))
    return 2;
  if (plan.sdpa_roots.count(op)) return 3;
  // The multi-span attention: one fused sdpa plus the span concats and the
  // mask build.
  if (plan.mla_roots.count(op)) return 6;
  // The gated delta step: one generated kernel in place of ~80 ops, but it
  // is a kernel and not a view -- priced like a fused attention.
  if (plan.gdn_roots.count(op)) return 4;
  if (plan.norm_roots.count(op)) return 1;
  return 0;
}

// moe.py `_trailing`: the node's shape without its expert and token axes.
int64_t MoeTrailingElems(const MoeNode& node) {
  int64_t n = 1;
  for (int i = 0; i < static_cast<int>(node.shape.size()); i++) {
    if (i == node.ea || i == node.ta) continue;
    n *= std::max<int64_t>(node.shape[i], 0);
  }
  return n;
}

// moe.py `_node_itemsize`: the element size of the array `emit` builds for
// this node, following a view chain to whatever it views.
int64_t MoeNodeItemsize(const MoeMatch& m, const MoeNode* node) {
  for (int i = 0; i < 64 && node != nullptr; i++) {  // view chains are short
    if (node->kind == MoeNode::kDot)
      return static_cast<int64_t>(dtype_of(node->out_dtype).size());
    if (node->kind == MoeNode::kView) {
      if (node->src < 0 || node->src >= static_cast<int>(m.order.size())) break;
      node = &m.order[node->src];
      continue;
    }
    mlir::Value v;
    if (node->kind == MoeNode::kExt)
      v = node->op != nullptr ? node->op->getResult(0) : node->value;
    else if (node->op != nullptr)
      v = node->op->getResult(0);
    if (!v) break;
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!t) break;
    std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
    if (!dt.has_value()) break;
    return static_cast<int64_t>(dt->size());
  }
  return 4;  // unknown: charge the widest ordinary element rather than none
}

// moe.py `emit_bytes`: every node of the plan becomes an array in PAIR space
// (`P = T * K` rows, not the dense `E * T`), and the weighting and the
// reduction over K follow it.  Loose in the safe direction -- MLX makes
// several of these without copying -- because an estimate that reads high
// only makes the gate fire early.
int64_t MoeEmitBytes(const MoeMatch& m) {
  int64_t total = 0;
  for (const MoeNode& node : m.order) {
    const int64_t lead = (node.ea >= 0 || node.ta >= 0) ? m.P : 1;
    total += lead * MoeTrailingElems(node) * MoeNodeItemsize(m, &node);
  }
  if (m.out >= 0 && m.out < static_cast<int>(m.order.size())) {
    const MoeNode& out = m.order[m.out];
    total += m.P * MoeTrailingElems(out) *
             static_cast<int64_t>(std::max(dtype_of(m.sum_dtype).size(),
                                           dtype_of(m.out_dtype).size()));
  }
  return total;
}

// `_block_bytes`'s `extra`: what the emission in a root's place materializes
// BEYOND the root's own declared result.
//
// qmm (qmm.py `emit_bytes`): one copy of the activation, which the emit may
// transpose, cast and group-permute before handing it over.  The packed
// weight is NOT counted -- the prologue owns it, it exists before the trace
// begins and outlives it.
//
// sdpa declares no `emit_bytes` in the Python either, and that is right: the
// whole point of the fused kernel is that the [B,H,T,T] scores it absorbs are
// never written.
int64_t RootExtraBytes(const RewritePlan& plan, mlir::Operation* op) {
  auto q = plan.qmm_roots.find(op);
  if (q != plan.qmm_roots.end() && q->second != nullptr)
    return ValueBytes(q->second->lhs);
  auto mo = plan.moe_roots.find(op);
  if (mo != plan.moe_roots.end() && mo->second != nullptr)
    return MoeEmitBytes(*mo->second);
  auto ra = plan.ragged_roots.find(op);
  if (ra != plan.ragged_roots.end() && ra->second != nullptr) {
    // The gather materializes the pre-pad [m, n] rows and the tiny index
    // vectors; the masked [g, M, k] broadcasts it absorbs are never written,
    // and the weight reads allocate nothing.
    const RaggedMatch& m = *ra->second;
    return m.m * m.n * 4 + m.m * 16;
  }
  auto sd = plan.stacked_roots.find(op);
  if (sd != plan.stacked_roots.end() && sd->second != nullptr) {
    // At most one reshaped copy of the activation; the stack is read as a
    // view and the helper's whole-layer slice copy is never made.
    return ValueBytes(sd->second->x);
  }
  auto sp = plan.stacked_pack_roots.find(op);
  if (sp != plan.stacked_pack_roots.end() && sp->second != nullptr) {
    // The same, plus the packed [.., n_total] result the members' last-axis
    // slices are views of (each member's own declared result was charged to
    // the root it was absorbed from, which no longer dispatches).
    const StackedPackMatch& m = *sp->second;
    return ValueBytes(m.x) + m.M * m.n_total * m.elem_bytes;
  }
  auto ml = plan.mla_roots.find(op);
  if (ml != plan.mla_roots.end() && ml->second != nullptr) {
    // The concatenated K/V/mask copies (charged at 4 bytes/elem, loose in
    // the safe direction); the scores the fused kernel absorbs are never
    // written.
    const MlaMatch& m = *ml->second;
    int64_t rows = 0;
    for (const MlaSpan& s : m.spans) rows += s.T;
    return m.B * rows * (m.H * (m.D + m.Dv) + 2) * 4;
  }
  return 0;
}

// ops/control.py `_block_cost`: the approximate op count of this block when
// it is TRACED, loops unrolled.  It sizes the loop's flush period, so it is
// a cadence number and a wrong one is a memory-pressure question rather than
// a wrong answer -- but an UNDER-count is what once compiled a whole 256-step
// chunk into one trace and exhausted the buffer pool, so callees are recursed
// into and an unknown trip count is charged pessimistically.
int64_t BlockCost(LowerContext& ctx, mlir::Block& block) {
  auto cached = ctx.cost.find(&block);
  if (cached != ctx.cost.end()) return cached->second;
  ctx.cost[&block] = 1;   // break cycles defensively, as the Python does
  int64_t cost = 0;
  for (mlir::Operation& o : block) {
    if (ctx.plan != nullptr) {
      // Absorbed: never executed, so charged nothing and not recursed into.
      if (ctx.plan->absorbed(&o)) continue;
      const int64_t unit = RootCostUnit(*ctx.plan, &o);
      if (unit != 0) {
        cost += unit;   // the fused call, in place of the chain it replaces
        continue;
      }
    }
    cost += 1;
    const llvm::StringRef n = o.getName().getStringRef();
    if (n == "stablehlo.while") {
      if (MslPlanFor(ctx, &o) != nullptr) {
        cost += 8;   // a single generated kernel
        continue;
      }
      std::optional<Counted> c = AnalyzeCounted(ctx, &o);
      // Unknown trip counts must be PESSIMISTIC: a dynamic-bound 2048-step
      // loop once cost-counted as one body, so the enclosing block passed the
      // trace budget and the whole thing was traced.
      int64_t trip = 1024;
      if (c.has_value() && c->kind == Counted::kStatic) {
        std::optional<int64_t> start = StaticStart(&o, c->k);
        if (start.has_value()) trip = std::max<int64_t>(c->n - *start, 1);
      }
      if (o.getNumRegions() >= 2 && !o.getRegion(1).empty())
        cost += trip * BlockCost(ctx, o.getRegion(1).front());
    } else if (n == "stablehlo.scatter") {
      cost += ScatterCost(ctx, &o);
    } else if (n == "stablehlo.reduce_window" ||
               n == "stablehlo.select_and_scatter") {
      // What the window arm unrolls to (`WindowOpDecision`): a fold's slices
      // and combines, or one view-copy-join per slab and the body once per
      // slab.  Nothing past the op itself and its body for what the lowering
      // turns into one entry before any window arm: a cumulative scan
      // (cumsum and friends, `MatchCumulativeWindow`) and a one-element
      // window (unit or rank 0) -- the 0.12.0 candidates' cost, exactly.
      std::optional<WindowDecision> wdec = WindowOpDecision(&o);
      int64_t body = 0;
      for (mlir::Region& r : o.getRegions())
        for (mlir::Block& b : r.getBlocks()) body += BlockCost(ctx, b);
      cost += body;
      if (wdec.has_value())
        cost += wdec->extra_cost + (wdec->body_mult - 1) * body;
    } else if (n == "func.call" || n == "stablehlo.composite") {
      auto sym = o.getAttrOfType<mlir::FlatSymbolRefAttr>(
          n == "func.call" ? "callee" : "decomposition");
      if (sym) {
        auto fn = ctx.module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
        if (fn && !fn.getBody().empty())
          cost += BlockCost(ctx, fn.getBody().front());
      }
    } else {
      for (mlir::Region& r : o.getRegions())
        for (mlir::Block& b : r.getBlocks()) cost += BlockCost(ctx, b);
    }
  }
  ctx.cost[&block] = cost;
  return cost;
}

// ops/control.py `_flush_period`: how many iterations of a body this cheap
// may run between the loop's sync points.
int64_t FlushPeriod(int64_t cost) {
  return std::max<int64_t>(
      1, std::min<int64_t>(64, 25000 / std::max<int64_t>(cost, 1)));
}

// T2 (0.11.7 gap rows, item 2): the op count a compile GATE compares with
// `kTraceBudget`.
//
// `BlockCost` walks the MLIR: every op of the block, plus every op of every
// region body (a reduce's two-op combiner, a scatter's apply body), plus
// every callee's body behind each call, plus the terminators.  What a trace
// HOLDS is the tape -- the post-pass tape, after CSE has merged the copies
// jax re-emits and DCE has dropped what nothing reads, with a reduce as ONE
// entry whose body is an attribute.  On the LoRA E2B train step the two
// disagree by 1.7x: 27,308 MLIR units against 16,094 tape entries, and the
// gate read the first, so a 40 GB step that traces in one graph ran op by
// op through 22 blocking flushes (gap-rows/row18/report.md section 2;
// METALJAX_TRACE_BUDGET=30000 was -79 ms/step).
//
// So a gate asks for the SMALLER of the two.  Not the tape alone: the two
// walks differ in granularity both ways (an op that lowers to several
// entries -- a dot with its transposes, a convert onto an emulated grid --
// counts more on the tape than in the IR), and every recorded compile
// decision was taken on the MLIR count, so a program it admitted must stay
// admitted.  The tape count only ever ADMITS what the MLIR walk
// over-charged; nothing this rule touches can flip to eager.  The cadence
// numbers a body's cost also sizes -- the eager flush period, the chunk
// count K, `chunkable`, the loop-clear cadence the executor reads from
// attrs[7] -- stay on the MLIR count: those are the sync points every loop
// measurement was taken at, and a gate is the one decision the tape count
// corrects.
//
// A block whose tape is not known yet (nothing has lowered it) is gated on
// the MLIR count alone -- the decision as it was.  In practice both gates
// ask AFTER the block was lowered: the main gate at the end of `Run`, a
// body's gate after `LowerRegion`.  (`WhileTraceable`, the unroll-in-trace
// question, deliberately does NOT use this -- see the comment there.)
int64_t GateCost(LowerContext& ctx, mlir::Block& block, int64_t mlir_cost) {
  auto it = ctx.tape_cost.find(&block);
  if (it == ctx.tape_cost.end()) return mlir_cost;
  return std::min(mlir_cost, it->second);
}

// --------------------------------------------------------------------------
// the compile decisions (P5): the byte estimate, purity, the anchors
// --------------------------------------------------------------------------
//
// `cost` above bounds how many OPS a trace may hold; these bound how much
// MEMORY it holds and whether it may be traced at all.  Every one of them is
// the Python function named beside it, walked in the same order, because a
// disagreement is not a wrong answer but something worse: the two engines
// would put a loop's sync points in different places, and where those fall is
// a ticket in MLX 0.32's command-buffer lottery
// (notes/mlx-command-buffer-split.md).  That is also why the decisions are
// worth having at all -- a 1024-step EAGER loop is exposed to that bug where
// the compiled one is not (notes/cpp-p4-gather-scatter.md).

int64_t BlockBytes(LowerContext& ctx, mlir::Block& block);
bool BlockIsPure(LowerContext& ctx, mlir::Block& block);
bool WhileTraceable(LowerContext& ctx, mlir::Operation* op);

// interpreter.op_bytes: the device bytes one operation materializes, which is
// its declared result size with one correction -- a SPLAT constant carries ONE
// value however big its type says it is (`dense<1.0> : tensor<151936x1024xf32>`
// is four bytes of IR), and `LowerConstant` broadcasts it from a one-element
// buffer rather than materializing the shape.  Charging such a constant its
// nominal size is not conservatism, it is an invented gigabyte: jax lowers a
// single `random.normal` with 23 full-shape splat coefficients.
//
// Everything else is charged its declared result size.  The views MLX produces
// without copying and the chains mx::compile fuses are deliberately NOT
// modelled -- see ops/control.py `_block_bytes` on why an over-estimate is the
// right direction for a memory gate.
int64_t OpBytes(mlir::Operation* op) {
  int64_t total = 0;
  for (mlir::Value r : op->getResults()) total += ValueBytes(r);
  if (total == 0) return 0;
  auto cst = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(op);
  if (!cst) return total;
  auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!dense || !t || !dense.isSplat()) return total;
  std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
  if (!dt.has_value()) return total;
  return static_cast<int64_t>(dt->size());
}

// ops/control.py `_block_bytes`: the device bytes this block materializes when
// it is TRACED.  Deliberately the same walk as `BlockCost` -- loops unrolled
// (pessimistic trip 1024 when the bound is not static), callees recursed into,
// every branch of an if/case charged because which one runs is data.
//
// A program's own pass-through outputs are NOT here; they belong to
// `ProgramBytes`, which is what a whole-program decision uses.
int64_t BlockBytes(LowerContext& ctx, mlir::Block& block) {
  auto cached = ctx.bytes.find(&block);
  if (cached != ctx.bytes.end()) return cached->second;
  ctx.bytes[&block] = 0;   // break cycles defensively, as the Python does
  int64_t total = 0;
  for (mlir::Operation& o : block) {
    // Absorbed ops materialize nothing; a root materializes its own result
    // plus whatever the emission in its place builds.  As in the Python, a
    // root then falls through to the region walk below -- a moe root is a
    // reduce, and its combiner block is charged like any other.
    if (ctx.plan != nullptr) {
      if (ctx.plan->absorbed(&o)) continue;
      total += OpBytes(&o) + RootExtraBytes(*ctx.plan, &o);
    } else {
      total += OpBytes(&o);
    }
    const llvm::StringRef n = o.getName().getStringRef();
    if (n == "stablehlo.while") {
      // A loop that became one generated msl kernel is charged its OUTPUTS
      // only -- its per-timestep state lives in REGISTERS, not in buffers, so
      // the trip x body charge below would invent the very memory msl_scan
      // exists to avoid materializing.  `_block_bytes`' `continue`, and the
      // exact counterpart of `BlockCost`'s "cost += 8" above: the two walks
      // must agree about what a planned loop is, or the compile decisions
      // they feed disagree about the same program (P23 -- omitting this made
      // db16-b256l512's step estimate 163 GB instead of 2 GB, which took the
      // body compile away and left every step to be dispatched op by op).
      if (MslPlanFor(ctx, &o) != nullptr) continue;
      std::optional<Counted> c = AnalyzeCounted(ctx, &o);
      int64_t trip = 1024;
      if (c.has_value() && c->kind == Counted::kStatic) {
        std::optional<int64_t> start = StaticStart(&o, c->k);
        if (start.has_value()) trip = std::max<int64_t>(c->n - *start, 1);
      }
      if (o.getNumRegions() >= 2 && !o.getRegion(1).empty())
        total += trip * BlockBytes(ctx, o.getRegion(1).front());
    } else if (n == "func.call" || n == "stablehlo.composite") {
      auto sym = o.getAttrOfType<mlir::FlatSymbolRefAttr>(
          n == "func.call" ? "callee" : "decomposition");
      if (sym) {
        auto fn = ctx.module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
        if (fn && !fn.getBody().empty())
          total += BlockBytes(ctx, fn.getBody().front());
      }
    } else {
      for (mlir::Region& r : o.getRegions())
        for (mlir::Block& b : r.getBlocks()) total += BlockBytes(ctx, b);
    }
  }
  ctx.bytes[&block] = total;
  return total;
}

// ops/control.py `_passthrough_bytes`: the bytes of results no operation in the
// block produces.  A program whose output IS one of its inputs still
// materializes that output -- XLA's no-alias contract makes it a copy -- and
// the op walk cannot see it, because there is no op.  Counted once per RETURNED
// POSITION, not per distinct value: two outputs may not share a buffer either.
//
// Whole programs only, never inside `BlockBytes`' recursion: a loop body
// returns its carries, most of them arguments passed through untouched, and
// charging those per iteration would move the chunk sizing.
int64_t PassthroughBytes(mlir::Block& block) {
  if (block.getNumArguments() == 0) return 0;
  llvm::DenseSet<mlir::Value> args;
  for (mlir::BlockArgument a : block.getArguments()) args.insert(a);
  int64_t total = 0;
  for (mlir::Operation& o : block) {
    if (!o.getName().getStringRef().ends_with(".return") || o.getNumResults())
      continue;
    for (mlir::Value v : o.getOperands())
      if (args.contains(v)) total += ValueBytes(v);
  }
  return total;
}

int64_t ProgramBytes(LowerContext& ctx, mlir::Block& block) {
  return BlockBytes(ctx, block) + PassthroughBytes(block);
}

// T4: the WRITE-ONLY ACCUMULATORS a loop body carries.  A carry whose result
// is a chain of `dynamic_update_slice` / single-result `scatter` ops rooted,
// through operand 0, at the same-position block argument -- and whose
// argument no other op in the body reads -- is a stacked output written one
// slab per iteration (jax's scan `ys`, remat residual stacks, stacked
// gradients).  jax 0.11 spells the write as `func.call
// @dynamic_update_index_in_dim(%stack, %slab, %i)`, so the walk follows a
// call into its callee and maps the callee's root argument back to the call
// operand; `BlockBytes` charges the call's result AND the update inside it,
// each the full stack, and both are counted here so the chunk byte rule can
// see the body net of the chain.  Returns the bytes of those carries: what
// one chunk-boundary submission copies (`run_chunked`).  Cheap: one walk of
// the terminator's operands.
bool IsUpdateOp(mlir::Operation* op) {
  const llvm::StringRef n = op->getName().getStringRef();
  return (n == "stablehlo.dynamic_update_slice" || n == "stablehlo.scatter") &&
         op->getNumResults() == 1 && op->getNumOperands() > 0;
}

mlir::func::FuncOp CalleeOf(LowerContext& ctx, mlir::Operation* op) {
  const llvm::StringRef n = op->getName().getStringRef();
  if (n != "func.call" && n != "stablehlo.composite") return nullptr;
  auto sym = op->getAttrOfType<mlir::FlatSymbolRefAttr>(
      n == "func.call" ? "callee" : "decomposition");
  if (!sym) return nullptr;
  auto fn = ctx.module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
  if (!fn || fn.getBody().empty()) return nullptr;
  return fn;
}

// Every use of `arg` is an in-place update reading it as operand 0, or a
// call whose callee treats the corresponding argument the same way.
bool WriteOnlyArg(LowerContext& ctx, mlir::BlockArgument arg, int depth) {
  if (depth > 8) return false;
  for (mlir::Operation* user : arg.getUsers()) {
    if (IsUpdateOp(user) && user->getOperand(0) == arg) continue;
    mlir::func::FuncOp fn = CalleeOf(ctx, user);
    if (!fn) return false;
    bool ok = true;
    for (unsigned i = 0; i < user->getNumOperands(); i++) {
      if (user->getOperand(i) != arg) continue;
      if (i >= fn.getBody().front().getNumArguments() ||
          !WriteOnlyArg(ctx, fn.getBody().front().getArgument(i), depth + 1)) {
        ok = false;
        break;
      }
    }
    if (!ok) return false;
  }
  return true;
}

// Follows an in-place update chain upward from `v` -- operand 0 of every
// update op, and through a call into its callee's returned value -- to the
// BLOCK ARGUMENT it is rooted at (null when it is not such a chain), adding
// what BlockBytes charged along the way.
mlir::BlockArgument UpdateChainRoot(LowerContext& ctx, mlir::Value v,
                                    int64_t* bytes, int depth) {
  if (depth > 8) return nullptr;
  for (int guard = 0; guard < 4096; guard++) {
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) return arg;
    mlir::Operation* def = v.getDefiningOp();
    if (def == nullptr) return nullptr;
    if (IsUpdateOp(def)) {
      *bytes += OpBytes(def);
      v = def->getOperand(0);
      continue;
    }
    mlir::func::FuncOp fn = CalleeOf(ctx, def);
    if (!fn) return nullptr;
    mlir::Block& body = fn.getBody().front();
    mlir::Operation* term = body.getTerminator();
    const unsigned ri = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (term == nullptr || ri >= term->getNumOperands()) return nullptr;
    *bytes += ValueBytes(v);   // the call's own result, as BlockBytes charged it
    mlir::BlockArgument root =
        UpdateChainRoot(ctx, term->getOperand(ri), bytes, depth + 1);
    if (!root || root.getOwner() != &body ||
        root.getArgNumber() >= def->getNumOperands() ||
        !WriteOnlyArg(ctx, root, depth + 1))
      return nullptr;
    v = def->getOperand(root.getArgNumber());
  }
  return nullptr;
}

int64_t AccumulatorBytes(LowerContext& ctx, mlir::Block& block,
                         int64_t* chain_bytes) {
  *chain_bytes = 0;
  int64_t acc = 0;
  mlir::Operation* term = block.getTerminator();
  if (term == nullptr) return 0;
  const unsigned n = std::min<unsigned>(block.getNumArguments(),
                                        term->getNumOperands());
  for (unsigned i = 0; i < n; i++) {
    mlir::BlockArgument arg = block.getArgument(i);
    mlir::Value res = term->getOperand(i);
    if (res == arg) continue;
    int64_t bytes = 0;
    mlir::BlockArgument root = UpdateChainRoot(ctx, res, &bytes, 0);
    if (root != arg || !WriteOnlyArg(ctx, arg, 0)) continue;
    acc += ValueBytes(res);
    *chain_bytes += bytes;
  }
  return acc;
}

// ops/control.py `_bytes_ok`: whether tracing `mult` copies of this block fits
// the byte budget.  Every compile decision asks it -- the whole-main compile
// (mult 1, whole), a compiled while body (mult repeat) and unrolling a counted
// loop into an enclosing trace (mult trip) -- and all of them multiply the SAME
// per-block estimate, which is what keeps them coherent.
bool BytesOk(LowerContext& ctx, mlir::Block& block, int64_t mult,
             absl::string_view what, bool whole = false) {
  if (kCompileBytes <= 0) return true;
  const int64_t per = whole ? ProgramBytes(ctx, block) : BlockBytes(ctx, block);
  const int64_t nb = mult * per;
  if (nb <= kCompileBytes) return true;
  if (kDebug && ctx.gated.insert(&block).second) {
    std::fprintf(stderr,
                 "[metaljax-native] compile bytes gate: %s would trace %.0f MB "
                 "(x%lld) > %lld MB (METALJAX_COMPILE_BYTES_MB); running "
                 "eagerly\n",
                 std::string(what).c_str(),
                 static_cast<double>(nb) / static_cast<double>(1 << 20),
                 static_cast<long long>(mult),
                 static_cast<long long>(kCompileBytesMb));
    // The audit: where the estimate lives, aggregated by op name — this
    // block's own ops (a while charges trip x its body as one line), then
    // one level into each while body, since a scan body's total is where a
    // decode main's estimate usually hides.
    std::function<void(mlir::Block&, const std::string&, int)> audit =
        [&](mlir::Block& blk, const std::string& label, int depth) {
          std::map<std::string, std::pair<int64_t, int64_t>> by_name;
          std::vector<mlir::Operation*> whiles;
          for (mlir::Operation& o : blk) {
            if (ctx.plan != nullptr && ctx.plan->absorbed(&o)) continue;
            int64_t b = OpBytes(&o);
            if (ctx.plan != nullptr) b += RootExtraBytes(*ctx.plan, &o);
            const llvm::StringRef n = o.getName().getStringRef();
            if (n == "stablehlo.while") {
              if (MslPlanFor(ctx, &o) == nullptr && o.getNumRegions() >= 2 &&
                  !o.getRegion(1).empty()) {
                std::optional<Counted> c = AnalyzeCounted(ctx, &o);
                int64_t trip = 1024;
                if (c.has_value() && c->kind == Counted::kStatic) {
                  std::optional<int64_t> start = StaticStart(&o, c->k);
                  if (start.has_value())
                    trip = std::max<int64_t>(c->n - *start, 1);
                }
                b += trip * BlockBytes(ctx, o.getRegion(1).front());
                whiles.push_back(&o);
              }
            } else if (n == "func.call" || n == "stablehlo.composite") {
              auto sym = o.getAttrOfType<mlir::FlatSymbolRefAttr>(
                  n == "func.call" ? "callee" : "decomposition");
              if (sym) {
                auto callee = ctx.module.lookupSymbol<mlir::func::FuncOp>(
                    sym.getValue());
                if (callee && !callee.getBody().empty())
                  b += BlockBytes(ctx, callee.getBody().front());
              }
            }
            auto& slot = by_name[n.str()];
            slot.first += b;
            slot.second += 1;
          }
          std::vector<std::pair<int64_t, std::string>> rows;
          for (const auto& kv : by_name)
            rows.emplace_back(kv.second.first,
                              kv.first + " x" + std::to_string(kv.second.second));
          std::sort(rows.rbegin(), rows.rend());
          for (size_t i = 0; i < rows.size() && i < 10; i++) {
            if (rows[i].first < (16 << 20)) break;
            std::fprintf(stderr,
                         "[metaljax-native]   bytes audit %s: %7lld MB  %s\n",
                         label.c_str(),
                         static_cast<long long>(rows[i].first >> 20),
                         rows[i].second.c_str());
          }
          if (depth > 0) {
            int wi = 0;
            for (mlir::Operation* w : whiles)
              audit(w->getRegion(1).front(),
                    label + "/while" + std::to_string(wi++) + "-body",
                    depth - 1);
          }
        };
    audit(block, std::string(what), 1);
    std::fflush(stderr);
  }
  return false;
}

// ops/control.py `_bytes_chunks`: how many copies of this block one trace may
// hold.  Never less than 1 -- the single-step case is gated by `BytesOk` where
// the body compile is decided, which says NO when one iteration alone is over
// budget.
int64_t BytesChunks(LowerContext& ctx, mlir::Block& block) {
  if (kCompileBytes <= 0) return int64_t{1} << 30;
  return std::max<int64_t>(
      1, kCompileBytes / std::max<int64_t>(BlockBytes(ctx, block), 1));
}

// interpreter.block_is_pure: true when executing the block never synchronizes
// with the HOST.  It is the gate on every tracing path, because a trace cannot
// contain a host read at all.
//
// One of the Python's arms cannot fire here: a token-carrying value declines
// this plugin's lowering outright (`CheckValue`), long before anything asks
// about purity.  The token tests are written anyway -- a reader checks a
// transliteration line by line, and they cost a type comparison.  The
// custom_call arm is `custom_call_host_hook`'s, and it is live from P9 on:
// a block holding a LAPACK target computes off the device, so it can no more
// be traced than a while's host read can.
bool BlockIsPure(LowerContext& ctx, mlir::Block& block) {
  auto cached = ctx.pure.find(&block);
  if (cached != ctx.pure.end()) return cached->second;
  for (mlir::BlockArgument a : block.getArguments()) {
    // Token-carrying code sequences host-visible effects: keep it off every
    // tracing path. Such programs sync with the host anyway.
    if (mlir::isa<mlir::stablehlo::TokenType>(a.getType())) {
      ctx.pure[&block] = false;
      return false;
    }
  }
  ctx.pure[&block] = true;   // optimistic; no recursion in jax IR
  bool pure = true;
  for (mlir::Operation& o : block) {
    const llvm::StringRef n = o.getName().getStringRef();
    bool token_result = false;
    for (mlir::Value r : o.getResults())
      token_result = token_result ||
                     mlir::isa<mlir::stablehlo::TokenType>(r.getType());
    if (token_result) { pure = false; break; }
    // interpreter._IMPURE_OPS, plus custom_call_host_hook: the two
    // host-computed linalg ops, the control flow that reads a predicate back,
    // and every custom call whose target computes on the host.
    if (n == "stablehlo.while" || n == "stablehlo.if" || n == "stablehlo.case" ||
        n == "stablehlo.triangular_solve" || n == "stablehlo.cholesky" ||
        IsHostOp(&o) ||
        // a window materialization past the one-piece cap runs slab by
        // evaluated slab, which no trace can (`DecideWindow`)
        ((n == "stablehlo.reduce_window" ||
          n == "stablehlo.select_and_scatter") &&
         WindowIsSlabbed(&o))) {
      if (n == "stablehlo.while" && WhileTraceable(ctx, &o))
        continue;      // statically-counted small loop: unrollable
      pure = false;
      break;
    }
    if (n == "func.call" || n == "stablehlo.composite") {
      auto sym = o.getAttrOfType<mlir::FlatSymbolRefAttr>(
          n == "func.call" ? "callee" : "decomposition");
      if (sym) {
        auto fn = ctx.module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
        if (fn && !fn.getBody().empty() &&
            !BlockIsPure(ctx, fn.getBody().front())) {
          pure = false;
          break;
        }
      }
    }
    bool stop = false;
    for (mlir::Region& r : o.getRegions()) {
      for (mlir::Block& b : r.getBlocks()) {
        if (!BlockIsPure(ctx, b)) { pure = false; stop = true; break; }
      }
      if (stop) break;
    }
    if (stop) break;
  }
  ctx.pure[&block] = pure;
  return pure;
}

// ops/control.py `_while_traceable`: whether this loop can be unrolled INSIDE
// an enclosing mx::compile trace -- statically counted, pure body, and small
// enough for both budgets.  It is what lets the purity analysis see through a
// small counted loop, so a main holding one is still compiled whole.
//
// A loop with an msl plan is traceable outright: it IS one kernel call, and
// the kernel traces into an enclosing graph like any other primitive.
bool WhileTraceable(LowerContext& ctx, mlir::Operation* op) {
  if (op->getNumRegions() < 2 || op->getRegion(1).empty()) return false;
  mlir::Block& body = op->getRegion(1).front();
  auto cached = ctx.traceable.find(&body);
  if (cached != ctx.traceable.end()) return cached->second;
  ctx.traceable[&body] = false;   // break recursion
  if (MslPlanFor(ctx, op) != nullptr) {
    ctx.traceable[&body] = true;
    return true;
  }
  bool ok = false;
  std::optional<Counted> c = AnalyzeCounted(ctx, op);
  if (c.has_value() && c->kind == Counted::kStatic) {
    std::optional<int64_t> start = StaticStart(op, c->k);
    if (start.has_value()) {
      const int64_t trip = std::max<int64_t>(c->n - *start, 0);
      // The byte gate is asked LAST, so a gate that fires means "everything
      // else said compile" -- which is what makes its debug line mean
      // something.  `trip <= kUnrollMax` is asked FIRST: it is the runtime's
      // own refusal, and a deliberate DIVERGENCE from ops/control.py, whose
      // `_while_traceable` had the budget tests only (Stage 1's engine
      // recovered from the refusal more cheaply than this one).
      // The op budget here stays on the MLIR walk, NOT on `GateCost` (T2
      // tried the tape count at this site and measured it: the texmo bench
      // chunk is a 64-trip scan -- trip == kUnrollMax -- and admitting it on
      // its tape turned an eager loop over a K=16 chunked compiled body into
      // one 64-step trace, 8-15 % slower on db01-b64l256, db04-b16l128,
      // db04-b128l128, mid12-b64l128 and mid13-b64l128 in every one of four
      // suite-106 arms; the one model row it flipped, row 14's 28-trip layer
      // scan, was perf-neutral, 27.3 ms/tok either way.  Unrolling into an
      // enclosing trace is a different question from whether a body may be
      // compiled at all, and the budget was never a good proxy for it;
      // logs/t2-tracebudget/findings.txt section 6.)
      ok = trip <= kUnrollMax &&
           trip * BlockCost(ctx, body) <= kTraceBudget &&
           BlockIsPure(ctx, body) &&
           BytesOk(ctx, body, trip, "unroll-in-trace");
    }
  }
  ctx.traceable[&body] = ok;
  return ok;
}

// ops/control.py `_underived_outputs`: the terminator operands with NO data
// path from any block argument or capture.  When traced, such outputs are baked
// by MLX's compiler into a constants table KEYED BY VALUE -- two equal-valued
// constant outputs collide and the compiled call dies with unordered_map::at
// (repro: mx.compile(lambda x: (x+1, mx.array(.9), mx.array(.9)))).  The
// executor anchors exactly these positions (native/compile.cc).
std::vector<int> UnderivedOutputs(mlir::Block& block,
                                  const std::vector<mlir::Value>& free) {
  std::vector<mlir::Operation*> ops;
  for (mlir::Operation& o : block) ops.push_back(&o);
  if (ops.empty()) return {};
  llvm::DenseSet<mlir::Value> derived;
  for (mlir::BlockArgument a : block.getArguments()) derived.insert(a);
  for (mlir::Value v : free) derived.insert(v);
  for (size_t i = 0; i + 1 < ops.size(); i++) {
    mlir::Operation* o = ops[i];
    bool dep = false;
    for (mlir::Value v : o->getOperands()) dep = dep || derived.contains(v);
    if (!dep) {
      for (mlir::Region& r : o->getRegions()) {
        for (mlir::Block& b : r.getBlocks()) {
          for (mlir::Value v : FreeValues(b)) {
            if (derived.contains(v)) { dep = true; break; }
          }
          if (dep) break;
        }
        if (dep) break;
      }
    }
    if (dep)
      for (mlir::Value r : o->getResults()) derived.insert(r);
  }
  std::vector<int> out;
  mlir::Operation* term = ops.back();
  for (unsigned i = 0; i < term->getNumOperands(); i++) {
    if (!derived.contains(term->getOperand(i)))
      out.push_back(static_cast<int>(i));
  }
  return out;
}

// --------------------------------------------------------------------------
// the lowering
// --------------------------------------------------------------------------

// The two aliasing taints of one slot, in the frame that owns it: which of
// the frame's ARGUMENTS its array may be, and whether it may view a constant
// the Program holds for the life of the executable.  tape.py kept the first
// as a set rather than a flag because a region maps its outputs' taints back
// through the parent's operands -- a loop that forwards a carry untouched has
// to be recognized as its own input on the other side of the frame.
struct Taint {
  absl::flat_hash_set<int> args;
  bool cv = false;
};

// One program's tape, as text, for METALJAX_DUMP_TAPE.  Built as a tree
// rather than printed on the fly because a region's entries are lowered
// before the entry that carries them, and the dump is meant to be diffed
// against the Stage 1 lowering's, which is recorded the same way.
struct DumpNode {
  struct Entry {
    int op = 0;
    std::vector<int> ins;
    std::vector<int> outs;
    std::vector<int64_t> attrs;
    bool payload = false;
    std::vector<DumpNode> regions;
  };
  std::vector<Entry> entries;
  std::vector<int> outputs;
  std::vector<int> copies;
  int slots = 0;
  // The compile decision, when there is one to record: a `set_compile` call on
  // this Program. Printed on a line of its own so a tape that compiles nothing
  // still diffs byte for byte against P3/P4's recorded dumps.
  bool compile = false;
  std::vector<int> anchors;
  int64_t max_repeat = 0;
};

void RenderDump(const DumpNode& node, const std::string& indent,
                std::string* out) {
  auto join = [](const auto& xs) {
    std::string s;
    for (size_t i = 0; i < xs.size(); i++)
      absl::StrAppend(&s, i ? "," : "", xs[i]);
    return s;
  };
  for (const DumpNode::Entry& e : node.entries) {
    absl::StrAppend(out, indent, "[tape] ", OpcodeName(e.op), " ", join(e.ins),
                    " -> ", join(e.outs), " [", join(e.attrs), "]",
                    e.payload ? " const" : "", "\n");
    for (size_t r = 0; r < e.regions.size(); r++) {
      absl::StrAppend(out, indent, "[tape] region ", r, " {\n");
      RenderDump(e.regions[r], indent + "  ", out);
      absl::StrAppend(out, indent, "[tape] }\n");
    }
  }
  absl::StrAppend(out, indent, "[tape] outputs ", join(node.outputs),
                  " copies ", join(node.copies), " slots ", node.slots, "\n");
  if (node.compile) {
    absl::StrAppend(out, indent, "[tape] compile anchors ", join(node.anchors),
                    " max_repeat ", node.max_repeat, "\n");
  }
}


// --------------------------------------------------------------------------
// The KV in-place rewrite (task B1, gap-rows item 7)
// --------------------------------------------------------------------------
//
// keras-hub's decode loop carries ONE stacked KV cache -- [B, layers, 2, T,
// H, D] on Qwen3 (20.5 MB at T=179), [1, 35, 2, T, 1, 512] on gemma4-E2B --
// and rebuilds it every token: each layer slices its slab out of the carry,
// `dynamic_update_slice`s the new row into the slab (MLX copies the slab:
// 366 KB), reads attention off the result, and the body ends with
// `concatenate(k, v)` per layer and `concatenate(layer_0 ... layer_27)` over
// the layers, hierarchically -- three more copies of the whole cache.  On
// row 11 that is ~257 of the token's 1,013 dispatches and 164 MB of traffic
// for a 0.2 MB change.
//
// The rewrite is an algebraic identity on the tape: a concatenate whose
// parts are (unit-dim reshapes of) slices of the carry with windows replaced
// EQUALS the carry with those windows replaced, so the rebuild becomes a
// chain of `kv_update`s (one `mx::slice_update` each) ON the carry, in
// program order, and every value the body read off the old tree -- a layer's
// updated slab, or the slab before its update -- becomes a VIEW of the chain
// at the point the body reads it.  Bit-exact: only data movement changes.
//
// What makes the chain write in place rather than copy is the vendored MLX's
// donation through the stream's own pins (`array::is_donatable(true)`,
// notes/patches/04-donate-through-stream-pins.patch): MLX pins every input
// of every encoded kernel until its command buffer completes, so a cache the
// previous token's attention read -- or this token's -- could never donate
// before that patch, and a `slice_update` copied the whole cache each time.
// The executor already releases its handle on the carry before submitting
// the iteration (control.cc run_while, "the cond_of trap").  `depends` ties
// each update after the readers of the chain's previous state so those
// readers' views are gone by the time the update evaluates -- the natural
// residual-stream dependency already orders them on a transformer; the tie
// makes it a rule.
//
// The match is structural and generic (nothing keras-specific): a while body
// argument X returned at its own position as a `concatenate` tree over
// values that COVER a region of X -- built from X by `slice` (unit strides),
// unit-dim-only `reshape` and `broadcast_in_dim`, `dynamic_update_slice`,
// and `concatenate` whose parts tile one axis -- with the root covering all
// of X.  Every axis of every value in the tree maps to an axis of X or is a
// unit axis, in order (no transposes), so a value's content is exactly one
// rectangular window of the chain.  Declined, with the reason narrated under
// METALJAX_DEBUG: a part whose value is read after a later update that
// overlaps it (an in-place write would change what it reads: gemma4's
// `select(mask, new, dynamic_slice(slab))` reads the slab BEFORE its update,
// which is fine), a concatenate whose parts overlap or leave a gap, a
// dynamic dimension, a transpose or a real broadcast on the path.  Not
// matched (silently): a rebuild that sits inside a `func.call` -- jax wraps
// fori_loop / scan bodies in a `closed_call`, and the analysis reads the
// while body's own block, which is how keras-hub's generate loop (a
// while_loop with an inline body) is spelled; seeing through the call is
// the natural extension if a scan-shaped cache ever needs it.
//
// METALJAX_KV_INPLACE=0 restores the literal tape (the A/B arm).
const bool kKvInplace = EnvOn("METALJAX_KV_INPLACE");

namespace kv {

// A rectangular window of the carry: per carry axis, its offset and extent.
struct Region {
  std::vector<int64_t> off, ext;
  bool intersects(const Region& o) const {
    for (size_t j = 0; j < off.size(); j++) {
      if (off[j] >= o.off[j] + o.ext[j] || o.off[j] >= off[j] + ext[j])
        return false;
    }
    return true;
  }
  bool full(const std::vector<int64_t>& dims) const {
    for (size_t j = 0; j < off.size(); j++)
      if (off[j] != 0 || ext[j] != dims[j]) return false;
    return true;
  }
};

// What a value of the tree IS: the window of the carry it covers, and for
// each of its own axes the carry axis it stands for (-1: a unit axis of its
// own).  Mapped axes are strictly increasing -- the tree has no transposes.
struct Cover {
  Region region;
  std::vector<int> amap;
  std::vector<int64_t> shape;
};

// How to read one tree value off the chain: a slice of the chain to its
// window, reshaped (unit dims only) to the value's shape.
struct ViewSpec {
  int carry;
  Region region;
  std::vector<int64_t> shape;
};

// One start-vector cell of an update, per carry axis.  kind 0: the constant
// `value`.  kind 1: `raw` (the program's start operand) clipped to
// [0, bound] -- XLA's clamp in the SLAB's frame -- plus `value`, the slab's
// offset on that axis.
struct Cell {
  int kind = 0;
  int64_t value = 0;
  int64_t bound = 0;
  mlir::Value raw;
};

// A `dynamic_update_slice` of the tree, restated on the carry.
struct Site {
  mlir::Operation* op = nullptr;
  int carry = 0;
  int64_t pos = 0;
  Region slab;                     // the operand's window: what it may touch
  std::vector<int64_t> upd_shape;  // the update, in the carry's rank
  std::vector<Cell> cells;
  int group = -1;
  int row = -1;
};

// Updates sharing the same raw start values share one `kv_starts` matrix.
struct Group {
  int carry = 0;
  std::vector<mlir::Value> raws;
  std::vector<int> sites;
};

struct Carry {
  int arg = 0;
  mlir::Value x;
  mlir::Operation* root = nullptr;
  std::vector<int64_t> shape;
  int parts = 0;
  int updates = 0;
};

struct Plan {
  std::vector<Carry> carries;
  std::vector<Site> sites;
  std::vector<Group> groups;
  llvm::DenseMap<mlir::Operation*, int> absorbed;  // tree op -> carry
  llvm::DenseMap<mlir::Operation*, int> site_of;   // update op -> site
  llvm::DenseMap<mlir::Value, ViewSpec> views;     // tree value -> its window
};

std::vector<int64_t> DimsOf(mlir::Value v, bool* ok) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t || !t.hasStaticShape()) {
    *ok = false;
    return {};
  }
  return std::vector<int64_t>(t.getShape().begin(), t.getShape().end());
}

// Ops whose result MAY share its operand's storage in this engine (a view,
// an alias, or an inlined callee that could return either), so a read of
// their result is a read of the operand as far as ordering goes.  Used in
// both directions the rewrite needs -- to push the position of a read past
// the views it goes through (the safety check), and to find the kernel that
// actually reads a chain view (the `depends` tie).  Over-inclusive is the
// safe direction for both.
bool MaybeView(absl::string_view name) {
  return name == "stablehlo.reshape" || name == "stablehlo.transpose" ||
         name == "stablehlo.slice" || name == "stablehlo.broadcast_in_dim" ||
         name == "stablehlo.bitcast_convert" || name == "stablehlo.convert" ||
         name == "stablehlo.concatenate" || name == "stablehlo.dynamic_slice" ||
         name == "stablehlo.optimization_barrier" ||
         name == "sdy.sharding_constraint" || name == "sdy.reshard" ||
         name == "func.call" || name == "stablehlo.composite";
}

// A structural key for a start operand: jax spells the clamp of the
// position once PER dynamic_update_slice (`select(compare(...), add, ...)`
// over the same block arguments and constants), so the 56 updates of a
// 28-layer body carry 56 distinct MLIR values that are one expression.
// The tape's CSE merges them later; the starts matrix has to know now, or
// every update gets a `kv_starts` kernel of its own (measured: +55
// dispatches/token on row 11's first cut).  Keyed on the op name, its
// attributes and its operands' keys, block arguments by index; anything
// deeper than a short clamp chain keeps its identity.
std::string StructKey(mlir::Value v, llvm::DenseMap<mlir::Value, std::string>& memo,
                      int depth) {
  auto it = memo.find(v);
  if (it != memo.end()) return it->second;
  std::string key;
  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
    key = absl::StrCat("arg", arg.getArgNumber());
  } else {
    mlir::Operation* op = v.getDefiningOp();
    if (op == nullptr || depth > 24 || op->getNumRegions() > 0) {
      key = absl::StrCat("v", reinterpret_cast<uintptr_t>(v.getAsOpaquePointer()));
    } else {
      key = std::string(View(op->getName().getStringRef()));
      std::string attrs;
      llvm::raw_string_ostream os(attrs);
      op->getAttrDictionary().print(os);
      absl::StrAppend(&key, attrs, "(");
      for (mlir::Value in : op->getOperands())
        absl::StrAppend(&key, StructKey(in, memo, depth + 1), ",");
      absl::StrAppend(&key, ")#", mlir::cast<mlir::OpResult>(v).getResultNumber());
    }
  }
  memo[v] = key;
  return key;
}

class Analyzer {
 public:
  Analyzer(mlir::Block& block, Plan* plan) : block_(block), plan_(plan) {
    int64_t i = 0;
    for (mlir::Operation& op : block) pos_[&op] = i++;
  }

  // Try every carry returned as a concatenate; narrate declines.
  void Run() {
    mlir::Operation* term = block_.getTerminator();
    if (term == nullptr) return;
    const unsigned n = block_.getNumArguments();
    if (term->getNumOperands() != n) return;
    for (unsigned c = 0; c < n; c++) {
      mlir::Value x = block_.getArgument(c);
      mlir::Value r = term->getOperand(c);
      if (r == x) continue;
      mlir::Operation* root = r.getDefiningOp();
      if (root == nullptr ||
          View(root->getName().getStringRef()) != "stablehlo.concatenate")
        continue;
      if (r.getType() != x.getType()) continue;
      absl::Status st = TryCarry(static_cast<int>(c), x, root);
      if (!st.ok() && kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] kv inplace declined carry %u: %s\n",
                     c, std::string(st.message()).c_str());
      }
    }
  }

 private:
  absl::Status TryCarry(int c, mlir::Value x, mlir::Operation* root) {
    bool ok = true;
    std::vector<int64_t> xdims = DimsOf(x, &ok);
    if (!ok) return Decline("a dynamic dimension");
    if (xdims.empty()) return Decline("a rank-0 carry");
    x_ = x;
    xdims_ = xdims;
    memo_.clear();
    tree_.clear();
    dus_.clear();
    ASSIGN_OR_RETURN(const Cover* cover, CoverOf(root->getResult(0)));
    if (!cover->region.full(xdims_))
      return Decline("the rebuilt value does not cover the whole carry");
    if (cover->shape != xdims_)
      return Decline("the rebuilt value's shape is not the carry's");
    if (dus_.empty()) {
      // A pure re-stack: nothing to write, the carry is returned as it came.
      // Worth doing (it drops the copies) and needs no chain: the root
      // aliases the argument.
    }

    // The safety rule: a tree value read after an update that overlaps its
    // window would read the in-place write.  A read through views counts at
    // the position of the first op that is not (maybe) a view.
    llvm::DenseSet<mlir::Operation*> tree_set(tree_.begin(), tree_.end());
    std::vector<std::pair<mlir::Operation*, int64_t>> sites;  // (dus, pos)
    for (mlir::Operation* d : dus_) sites.emplace_back(d, Pos(d));
    auto check_reads = [&](mlir::Value v, const Region& region,
                           int64_t def_pos) -> absl::Status {
      const int64_t last = LastReadPos(v, tree_set, 0);
      if (last < 0) return absl::OkStatus();   // no external reader
      for (const auto& [d, p] : sites) {
        if (p <= def_pos) continue;
        const Cover* w = memo_.find(d->getOperand(0))->second.get();
        if (w->region.intersects(region) && last > p) {
          return Decline(absl::StrCat(
              "a value of the tree is read after an overlapping update (read "
              "at op ", last, ", update at op ", p, ")"));
        }
      }
      return absl::OkStatus();
    };
    RETURN_IF_ERROR(check_reads(x_, cover->region, -1));
    for (const auto& kv : memo_) {
      mlir::Value v = kv.first;
      if (v == x_) continue;
      mlir::Operation* def = v.getDefiningOp();
      RETURN_IF_ERROR(check_reads(v, kv.second->region, Pos(def)));
    }

    // Accepted.  Record the carry, its tree, its updates and their cells.
    const int carry = static_cast<int>(plan_->carries.size());
    Carry entry;
    entry.arg = c;
    entry.x = x;
    entry.root = root;
    entry.shape = xdims_;
    entry.updates = static_cast<int>(dus_.size());
    entry.parts = static_cast<int>(root->getNumOperands());
    plan_->carries.push_back(entry);
    for (mlir::Operation* op : tree_) plan_->absorbed[op] = carry;
    for (const auto& kv : memo_) {
      if (kv.first == x_) continue;
      ViewSpec spec;
      spec.carry = carry;
      spec.region = kv.second->region;
      spec.shape = kv.second->shape;
      plan_->views[kv.first] = spec;
    }
    std::sort(dus_.begin(), dus_.end(),
              [&](mlir::Operation* a, mlir::Operation* b) {
                return Pos(a) < Pos(b);
              });
    const size_t R = xdims_.size();
    for (mlir::Operation* d : dus_) {
      const Cover& w = *memo_.find(d->getOperand(0))->second;
      bool uok = true;
      std::vector<int64_t> udims = DimsOf(d->getOperand(1), &uok);
      if (!uok || udims.size() != w.shape.size())
        return Decline("an update whose rank is not its operand's");
      Site site;
      site.op = d;
      site.carry = carry;
      site.pos = Pos(d);
      site.slab = w.region;
      site.upd_shape.assign(R, 1);
      site.cells.assign(R, Cell{});
      for (size_t j = 0; j < R; j++) site.cells[j].value = w.region.off[j];
      for (size_t k = 0; k < w.shape.size(); k++) {
        const int j = w.amap[k];
        if (j < 0) {
          if (udims[k] != 1)
            return Decline("an update wider than a unit axis of its operand");
          continue;
        }
        site.upd_shape[static_cast<size_t>(j)] = udims[k];
        const int64_t bound = w.shape[k] - udims[k];
        Cell& cell = site.cells[static_cast<size_t>(j)];
        mlir::Value start = d->getOperand(2 + k);
        std::optional<int64_t> cst = SplatInt(start.getDefiningOp());
        if (cst.has_value()) {
          int64_t s = static_cast<int32_t>(*cst);
          s = std::min<int64_t>(std::max<int64_t>(s, 0), bound);
          cell.kind = 0;
          cell.value = w.region.off[static_cast<size_t>(j)] + s;
        } else if (bound == 0) {
          cell.kind = 0;   // XLA clamps a full-extent start to zero
        } else {
          cell.kind = 1;
          cell.bound = bound;
          cell.raw = start;
        }
      }
      // The starts-matrix group: the sites of this carry with the same raw
      // start values, in the same axis order -- "same" structurally
      // (StructKey), each raw replaced by the first value seen with its
      // key, which is defined before every later site that uses it.
      std::vector<mlir::Value> raws;
      for (Cell& cell : site.cells) {
        if (cell.kind != 1) continue;
        const std::string k = StructKey(cell.raw, key_memo_, 0);
        auto rep = raw_reps_.find(k);
        if (rep == raw_reps_.end()) rep = raw_reps_.emplace(k, cell.raw).first;
        cell.raw = rep->second;
        if (std::find(raws.begin(), raws.end(), cell.raw) == raws.end())
          raws.push_back(cell.raw);
      }
      int g = -1;
      for (size_t i = 0; i < plan_->groups.size(); i++) {
        if (plan_->groups[i].carry == carry && plan_->groups[i].raws == raws) {
          g = static_cast<int>(i);
          break;
        }
      }
      if (g < 0) {
        g = static_cast<int>(plan_->groups.size());
        plan_->groups.push_back(Group{carry, raws, {}});
      }
      site.group = g;
      site.row = static_cast<int>(plan_->groups[static_cast<size_t>(g)].sites.size());
      plan_->groups[static_cast<size_t>(g)].sites.push_back(
          static_cast<int>(plan_->sites.size()));
      plan_->site_of[d] = static_cast<int>(plan_->sites.size());
      plan_->sites.push_back(std::move(site));
    }
    if (kDebug) {
      std::string shape;
      for (int64_t d : xdims_) absl::StrAppend(&shape, shape.empty() ? "" : ",", d);
      std::fprintf(stderr,
                   "[metaljax-native] kv inplace: carry %d [%s] parts=%d "
                   "updates=%d tree=%zu groups=%zu\n",
                   c, shape.c_str(), entry.parts, entry.updates, tree_.size(),
                   plan_->groups.size());
    }
    return absl::OkStatus();
  }

  // The latest program position at which `v` is read outside the tree,
  // following (maybe-)views; -1 if never.  The terminator counts as
  // position infinity (a returned value is read after everything).
  int64_t LastReadPos(mlir::Value v,
                      const llvm::DenseSet<mlir::Operation*>& tree_set,
                      int depth) {
    int64_t last = -1;
    for (mlir::Operation* u : v.getUsers()) {
      if (tree_set.contains(u)) continue;
      if (u->getBlock() != &block_) {
        // A read from inside a nested region: it happens when the region's
        // op runs.  Walk up to the op in this block.
        mlir::Operation* p = u;
        while (p != nullptr && p->getBlock() != &block_)
          p = p->getParentOp();
        if (p == nullptr) return std::numeric_limits<int64_t>::max();
        last = std::max(last, Pos(p));
        continue;
      }
      if (u == block_.getTerminator())
        return std::numeric_limits<int64_t>::max();
      int64_t p = Pos(u);
      if (depth < 16 && MaybeView(View(u->getName().getStringRef()))) {
        for (mlir::Value r : u->getResults())
          p = std::max(p, LastReadPos(r, tree_set, depth + 1));
      }
      last = std::max(last, p);
    }
    return last;
  }

  absl::StatusOr<const Cover*> CoverOf(mlir::Value v) {
    auto it = memo_.find(v);
    if (it != memo_.end()) return it->second.get();
    auto cover = std::make_unique<Cover>();
    if (v == x_) {
      cover->region.off.assign(xdims_.size(), 0);
      cover->region.ext = xdims_;
      cover->amap.resize(xdims_.size());
      for (size_t j = 0; j < xdims_.size(); j++)
        cover->amap[j] = static_cast<int>(j);
      cover->shape = xdims_;
      const Cover* p = cover.get();
      memo_[v] = std::move(cover);
      return p;
    }
    mlir::Operation* op = v.getDefiningOp();
    if (op == nullptr) return Decline("a part rooted at another argument");
    if (op->getBlock() != &block_)
      return Decline("a part defined outside the body");
    if (op->getNumResults() != 1) return Decline("a multi-result part");
    bool ok = true;
    cover->shape = DimsOf(v, &ok);
    if (!ok) return Decline("a dynamic dimension in the tree");
    const absl::string_view name = View(op->getName().getStringRef());
    if (name == "stablehlo.slice") {
      auto sl = mlir::cast<mlir::stablehlo::SliceOp>(op);
      ASSIGN_OR_RETURN(const Cover* w, CoverOf(op->getOperand(0)));
      cover->region = w->region;
      cover->amap = w->amap;
      for (size_t k = 0; k < w->shape.size(); k++) {
        const int64_t s = sl.getStartIndices()[k], l = sl.getLimitIndices()[k];
        if (sl.getStrides()[k] != 1) return Decline("a strided slice");
        const int j = w->amap[k];
        if (j < 0) {
          if (s != 0 || l != 1) return Decline("a slice of a unit axis");
          continue;
        }
        cover->region.off[static_cast<size_t>(j)] += s;
        cover->region.ext[static_cast<size_t>(j)] = l - s;
      }
    } else if (name == "stablehlo.reshape") {
      ASSIGN_OR_RETURN(const Cover* w, CoverOf(op->getOperand(0)));
      cover->region = w->region;
      // Unit dims only: the non-unit dims pair up in order.
      std::vector<int> nz;
      for (size_t k = 0; k < w->shape.size(); k++)
        if (w->shape[k] != 1) nz.push_back(static_cast<int>(k));
      size_t m = 0;
      cover->amap.assign(cover->shape.size(), -1);
      for (size_t k = 0; k < cover->shape.size(); k++) {
        if (cover->shape[k] == 1) continue;
        if (m >= nz.size() || w->shape[static_cast<size_t>(nz[m])] != cover->shape[k])
          return Decline("a reshape that is not a unit-dim insertion/removal");
        cover->amap[k] = w->amap[static_cast<size_t>(nz[m])];
        m++;
      }
      if (m != nz.size())
        return Decline("a reshape that is not a unit-dim insertion/removal");
    } else if (name == "stablehlo.broadcast_in_dim") {
      auto bc = mlir::cast<mlir::stablehlo::BroadcastInDimOp>(op);
      ASSIGN_OR_RETURN(const Cover* w, CoverOf(op->getOperand(0)));
      cover->region = w->region;
      cover->amap.assign(cover->shape.size(), -1);
      int64_t prev = -1;
      llvm::ArrayRef<int64_t> dims = bc.getBroadcastDimensions();
      if (dims.size() != w->shape.size())
        return Decline("broadcast_dimensions rank");
      for (size_t k = 0; k < dims.size(); k++) {
        if (dims[k] <= prev) return Decline("a transposing broadcast");
        prev = dims[k];
        if (cover->shape[static_cast<size_t>(dims[k])] != w->shape[k])
          return Decline("a real broadcast on the path");
        cover->amap[static_cast<size_t>(dims[k])] = w->amap[k];
      }
      for (size_t k = 0; k < cover->shape.size(); k++) {
        if (cover->amap[k] < 0 && cover->shape[k] != 1 &&
            std::find(dims.begin(), dims.end(), static_cast<int64_t>(k)) == dims.end())
          return Decline("a real broadcast on the path");
      }
    } else if (name == "stablehlo.dynamic_update_slice") {
      if (op->getNumOperands() < 2) return Decline("a bare update");
      ASSIGN_OR_RETURN(const Cover* w, CoverOf(op->getOperand(0)));
      if (op->getNumOperands() - 2 != w->shape.size())
        return Decline("update index arity");
      cover->region = w->region;
      cover->amap = w->amap;
      dus_.push_back(op);
    } else if (name == "stablehlo.concatenate") {
      auto cat = mlir::cast<mlir::stablehlo::ConcatenateOp>(op);
      const int64_t ax = cat.getDimension();
      std::vector<const Cover*> parts;
      for (mlir::Value p : op->getOperands()) {
        ASSIGN_OR_RETURN(const Cover* pc, CoverOf(p));
        parts.push_back(pc);
      }
      if (parts.empty()) return Decline("an empty concatenate");
      cover->amap = parts[0]->amap;
      cover->region = parts[0]->region;
      if (parts.size() > 1) {
        // The parts agree on every axis but one, along which they tile.
        int jstar = -1;
        for (const Cover* p : parts) {
          if (p->amap != parts[0]->amap)
            return Decline("concatenate parts with different axis maps");
          for (size_t j = 0; j < xdims_.size(); j++) {
            if (p->region.off[j] == parts[0]->region.off[j] &&
                p->region.ext[j] == parts[0]->region.ext[j])
              continue;
            if (jstar >= 0 && jstar != static_cast<int>(j))
              return Decline("concatenate parts that differ on two axes");
            jstar = static_cast<int>(j);
          }
        }
        if (jstar < 0) return Decline("concatenate parts with the same window");
        if (cover->amap[static_cast<size_t>(ax)] >= 0 &&
            cover->amap[static_cast<size_t>(ax)] != jstar)
          return Decline("concatenate along an axis the parts do not differ on");
        // ...and any mapped axis between must not cross jstar (order).
        for (size_t k = 0; k < cover->amap.size(); k++) {
          if (cover->amap[k] < 0 || k == static_cast<size_t>(ax)) continue;
          if ((k < static_cast<size_t>(ax)) != (cover->amap[k] < jstar))
            return Decline("concatenate axis out of the carry's axis order");
        }
        cover->amap[static_cast<size_t>(ax)] = jstar;
        int64_t next = parts[0]->region.off[static_cast<size_t>(jstar)];
        for (const Cover* p : parts) {
          if (p->region.off[static_cast<size_t>(jstar)] != next)
            return Decline("concatenate parts that overlap or leave a gap");
          next += p->region.ext[static_cast<size_t>(jstar)];
        }
        cover->region.ext[static_cast<size_t>(jstar)] =
            next - parts[0]->region.off[static_cast<size_t>(jstar)];
      }
    } else {
      return Decline(absl::StrCat("a part built by ", name));
    }
    // The invariant every node keeps: its shape is its window, axis by axis.
    if (cover->amap.size() != cover->shape.size())
      return Decline("axis map rank");
    int prev = -1;
    for (size_t k = 0; k < cover->shape.size(); k++) {
      const int j = cover->amap[k];
      if (j < 0) {
        if (cover->shape[k] != 1) return Decline("an unmapped non-unit axis");
        continue;
      }
      if (j <= prev) return Decline("a transposed axis");
      prev = j;
      if (cover->shape[k] != cover->region.ext[static_cast<size_t>(j)])
        return Decline("a shape that is not its window");
    }
    for (size_t j = 0; j < xdims_.size(); j++) {
      if (cover->region.ext[j] > 1 &&
          std::find(cover->amap.begin(), cover->amap.end(), static_cast<int>(j)) == cover->amap.end())
        return Decline("a window axis dropped from the shape");
      if (cover->region.off[j] < 0 ||
          cover->region.off[j] + cover->region.ext[j] > xdims_[j])
        return Decline("a window outside the carry");
    }
    tree_.push_back(op);
    const Cover* p = cover.get();
    memo_[v] = std::move(cover);
    return p;
  }

  int64_t Pos(mlir::Operation* op) const {
    auto it = pos_.find(op);
    return it == pos_.end() ? std::numeric_limits<int64_t>::max() : it->second;
  }

  mlir::Block& block_;
  Plan* plan_;
  llvm::DenseMap<mlir::Operation*, int64_t> pos_;
  llvm::DenseMap<mlir::Value, std::string> key_memo_;
  absl::flat_hash_map<std::string, mlir::Value> raw_reps_;
  mlir::Value x_;
  std::vector<int64_t> xdims_;
  llvm::DenseMap<mlir::Value, std::unique_ptr<Cover>> memo_;
  std::vector<mlir::Operation*> tree_;
  std::vector<mlir::Operation*> dus_;
};

// The plan for one while body, or null when nothing in it rebuilds a carry.
std::unique_ptr<Plan> Analyze(mlir::Block& block) {
  auto plan = std::make_unique<Plan>();
  Analyzer(block, plan.get()).Run();
  if (plan->carries.empty()) return nullptr;
  return plan;
}

}  // namespace kv

// --------------------------------------------------------------------------
// donation: which declared donors an execute consumes
// --------------------------------------------------------------------------

// A value's size as XLA:CPU's donation pass measures it: ShapeUtil::ByteSizeOf
// after the CPU pipeline's SubByteNormalization, which packs the types XLA
// counts as sub-byte -- `IsSubByteNonPredType`, a BitWidth under 8: int4 two
// to a byte, uint2 four, f4e2m1fn two; `ceil` of the bits.  Not PRED, and not
// the f6 types either: XLA's BitWidth for f6e2m3fn / f6e3m2fn is 8 (their
// native size is one byte), so an f6 value counts one byte per element, as it
// does here.  NOT this backend's storage, which keeps the packed ones one per
// byte (or in an f16): the rule is about what XLA:CPU would do, and that is
// what a jax program sees on CPU.
int64_t XlaCpuByteSize(const ValueSpec& v) {
  const int64_t n = v.element_count();
  if (xla::primitive_util::IsSubByteNonPredType(v.type))
    return (n * xla::primitive_util::BitWidth(v.type) + 7) / 8;
  return n * xla::ShapeUtil::ByteSizeOfPrimitiveType(v.type);
}

// jax DECLARES donation (`mlir._set_up_aliases`); XLA decides which of the
// declared donors an execute consumes, and those are the ones XLA:CPU deletes
// -- every other donor stays the caller's, intact and usable (and donatable
// again).  jax declares two kinds:
//
//   * `tf.aliasing_output = k`: jax found an output of the SAME aval (shape
//     and dtype).  XLA's alias config, as is: always consumed.
//   * `jax.buffer_donor`: jax found an unaliased output with the same ELEMENT
//     COUNT and nothing better.  Only a proposal: XLA:CPU's
//     OptimizeInputOutputBufferAlias (registered donors only, after HloDCE,
//     just before copy insertion; xla/hlo/transforms/simplifiers/
//     optimize_input_output_buffer_alias.cc) matches the donors to the
//     outputs no `tf.aliasing_output` claimed, per memory space, by BYTE
//     SIZE (`XlaCpuByteSize`): both lists sorted largest first (stable, so
//     parameter and result order break ties), walked with two pointers, a
//     donor and an output of equal size paired.  A donor left unpaired is
//     not in the compiled module's alias config, so PJRT's execute
//     (common_pjrt_client.cc: the parameters that may be donated are the
//     alias config's) neither deletes it nor refuses it in a donated-and-
//     read call.
//
// So, measured on XLA:CPU (logs/jax0120/donfollow/probe-cpu.out, the jax
// 0.12 pin): f32->i32 of one shape, (4,6)->(24,), bool->int8, int4->uint4,
// f8->int8 and int4[1]->int8[1] are consumed; f16->f32, f32->f16, c64->f32,
// int4->int8, int8->int4, uint2->int8, f4->f8, f8->f32 and f8e8m0->f32 are
// kept; of donors f32 and f16 with two i32[24] outputs, the f32 one alone.
// Tokens are neither donors nor outputs.  One divergence, in Metal's
// favour and left as it is: two parameters with `tf.aliasing_output` on ONE
// output (jax emits that for a Ref and a donated argument of its aval) are
// both consumed here, where XLA:CPU's alias config refuses the module at
// compile (RET_CHECK `!alias_.element(output_index)`; review2 r2probe R2).
// And one that is not decided here at all, left as a known divergence
// (tests/test_donation_consumed.py pins it as an expected failure): at
// EXECUTE, XLA:CPU keeps any donor it would consume -- a `tf.aliasing_output`
// one too -- while something external references its buffer (PJRT's
// PrepareArguments, allow_fallback_for_donation on CPU, falls back from a
// donation hold to a usage hold, which only an external-reference hold makes
// fail: abstract_tracked_device_buffer.cc).  On CPU `np.asarray(x)` is such a
// reference, a zero-copy view held while the numpy array lives; on Metal it
// is a host copy, so there is no reference to see, and the donor is deleted
// (logs/jax0120/donfollow/review3-semantics/r3don-*.out X1-X3).
// Static, so decided once here:
// `donated_parameters` is the consumed set, and every runtime reader of
// donation (the copy-rule exemption below, `output_donor`, the executable's
// entry record, in-flight flag, clash check and deletion) reads that.
void DecideDonations(const std::vector<std::pair<int, int64_t>>& aliased,
                     const std::vector<int>& donors, LoweredProgram* lowered) {
  const std::vector<ValueSpec>& params = lowered->parameters;
  const std::vector<ValueSpec>& results = lowered->results;
  std::vector<int>& consumed = lowered->donated_parameters;
  std::vector<bool> claimed(results.size(), false);
  for (const auto& [p, k] : aliased) {
    consumed.push_back(p);
    if (k >= 0 && static_cast<size_t>(k) < results.size()) claimed[k] = true;
  }
  lowered->declared_donors =
      static_cast<int64_t>(aliased.size() + donors.size());
  struct Sized {
    int index;
    int64_t bytes;
  };
  for (const bool host : {false, true}) {
    std::vector<Sized> give, take;
    for (int p : donors) {
      const ValueSpec& v = params[static_cast<size_t>(p)];
      if (v.type != xla::TOKEN && v.host_memory == host)
        give.push_back({p, XlaCpuByteSize(v)});
    }
    if (give.empty()) continue;
    for (size_t j = 0; j < results.size(); j++) {
      const ValueSpec& v = results[j];
      if (!claimed[j] && v.type != xla::TOKEN && v.host_memory == host)
        take.push_back({static_cast<int>(j), XlaCpuByteSize(v)});
    }
    auto larger = [](const Sized& a, const Sized& b) {
      return a.bytes > b.bytes;
    };
    std::stable_sort(give.begin(), give.end(), larger);
    std::stable_sort(take.begin(), take.end(), larger);
    size_t d = 0, o = 0;
    while (d < give.size() && o < take.size()) {
      if (give[d].bytes > take[o].bytes) {
        d++;
      } else if (give[d].bytes < take[o].bytes) {
        o++;
      } else {
        consumed.push_back(give[d].index);
        lowered->donor_aliases.emplace_back(give[d].index, take[o].index);
        d++;
        o++;
      }
    }
  }
  std::sort(consumed.begin(), consumed.end());
  std::sort(lowered->donor_aliases.begin(), lowered->donor_aliases.end());
}

class Lowering {
 public:
  explicit Lowering(LowerContext* ctx) : ctx_(ctx) {}
  absl::StatusOr<LoweredProgram> Run(mlir::func::FuncOp fn);

  // M4/P17: the cone of `roots` over @main's arguments, as a Program of its
  // own -- what evaluates a recognizer's operand subtrees on the buffers of
  // one execute (qmm.py `_eval`, whose staging this gets for free: the tape's
  // drop lists release every intermediate at its last use, and these are full
  // weight size).  The ops come from wherever they are defined: a decode
  // loop's weights are read inside the body and hoisted out to the while's
  // initial operand, so the cone spans blocks and is lowered into ONE frame.
  absl::StatusOr<std::shared_ptr<Program>> LowerCone(
      mlir::Block& main, const std::vector<mlir::Value>& roots,
      const std::vector<mlir::Value>& bound);

  // P19: the same cone, narrowed to `c` rows of the weight's leading axis
  // (qmm.py `_Source`).  Every value of `blocked` is lowered as if that axis
  // were `c` long, so the Program computes one BLOCK of the root from blocks
  // of the arguments -- which is the whole memory saving: the reconstruction
  // is several times the weight it packs, and it never has to exist at once.
  absl::StatusOr<std::shared_ptr<Program>> LowerConeBlocked(
      mlir::Block& main, const std::vector<mlir::Value>& roots,
      const llvm::DenseSet<mlir::Value>& blocked, int64_t c);

 private:
  struct Pending {
    int op;
    std::vector<int> ins;
    std::vector<int> outs;
    std::vector<int64_t> attrs;
    // Float attributes.  Only the recognizer emits have any: an attention's
    // scale and its mask sentinel are real numbers, and squeezing them
    // through the integer vector would be a bit-pattern encoding nobody
    // could read (native/program.h `Entry::fattrs`).
    std::vector<double> fattrs;
    std::optional<mx::array> payload;
    int64_t bytes = 0;
    std::vector<std::shared_ptr<Program>> regions;
    std::vector<DumpNode> region_dumps;
    // P9: the handler of an entry that computes on the HOST, bound here and
    // called by the executor -- the one place a native run leaves the tape.
    HostFn host;
    // P11: the emulated grid every result of this entry is rounded onto, or
    // -1.  Set by `RegridOf` from the RESULT's element type, so a handler
    // never has to know that its result may live on a grid.
    int64_t regrid = -1;
    // M5b: the generated persistent kernel a counted loop was planned into,
    // which is what makes this entry a `kMslScan` rather than a `kWhile`.
    // Last, so every aggregate initialization above stays as it was.
    std::shared_ptr<MslPlan> msl;
    // T2: what this entry adds to the frame's traced op count BEYOND its
    // own 1 -- a while's trips x its body's tape (`BlockCost`'s arithmetic
    // on the tape side), a scatter's expansion x its apply body, a branch's
    // regions, 8 for a generated msl kernel.  Set by the region-carrying
    // emit sites after `Emit`; 0 for every straight-line entry.
    int64_t trace_cost = 0;
  };

  // One block lowered into THIS frame: the block's own arguments first, then
  // `captures` (already resolved to parent slots by the caller), then the
  // walk and the finished Program.  tape.py's `lower_block`.
  struct Built {
    std::shared_ptr<Program> program;
    std::vector<int> outputs;
    std::vector<mlir::Value> returned;
    DumpNode dump;
    // Only in a frame whose fold read a hoisted leaf: the outputs that are
    // now constants of the TAPE (no data path from any argument) although
    // the IR derives them from a capture -- `UnderivedOutputs` cannot see
    // them, and a compiled body anchors them instead (MLX bakes a traced
    // constant output by value).  Empty everywhere else, so a frame that
    // folds nothing through a leaf compiles exactly as before.
    std::vector<int> leaf_const_outputs;
  };
  absl::StatusOr<Built> LowerBlock(mlir::Block& block,
                                   const std::vector<mlir::Value>& captures,
                                   int npacks = 0);
  absl::StatusOr<Built> Finish(int nargs, const std::vector<int>& outputs);

  // P30: the tape post-passes, run at the top of `Finish` before liveness.
  // `CsePass` merges structurally identical pure entries (op, remapped ins,
  // attrs) and rewrites every later reader; `FoldConstants` evaluates the
  // argument-independent subgraphs of a REGION frame once, at lower time,
  // and replaces them with payload constants (a while body replays its tape
  // every iteration -- maxtext's decode body rebuilds two 41 MB rope tables
  // from iota per layer, and this is what makes them cost one gather);
  // `DcePass` drops pure entries nothing reads.  METALJAX_CSE=0 /
  // METALJAX_FOLD=0 restore the literal tape exactly.
  void CsePass(std::vector<int>& outputs);
  void FoldConstants(std::vector<int>& outputs);
  bool FoldConstantsPass(std::vector<int>& outputs, bool leaves);
  void DcePass(const std::vector<int>& outputs);

  // The KV in-place rewrite (kv::Plan above): this frame's plan, or null;
  // the chain slot per rewritten carry; the readers of chain views since
  // each carry's last update (what its next `depends` ties); the slots that
  // are views of a chain state; the `kv_starts` slot per group.
  std::unique_ptr<kv::Plan> kv_;
  std::vector<int> kv_chain_;
  std::vector<size_t> kv_reader_mark_;
  std::vector<int> kv_readers_;
  absl::flat_hash_set<int> kv_view_slots_;
  std::vector<int> kv_group_slot_;
  int64_t kv_views_ = 0, kv_depends_ = 0;
  absl::Status LowerOpImpl(mlir::Operation* op);
  absl::Status KvLowerAbsorbed(mlir::Operation* op, int carry);
  absl::Status KvLowerSite(int site);
  absl::StatusOr<int> KvMaterialize(mlir::Value v);
  void KvAfterOp(mlir::Operation* op);
  void KvInherit(int dst, int src) {
    auto it = arg_alias_.find(src);
    if (it != arg_alias_.end()) arg_alias_[dst] = it->second;
    if (const_view_.count(src) > 0) const_view_.insert(dst);
  }

  // One region block as a sub-Program, lowered in a CHILD frame (tape.py's
  // `_region`).  `caps` are the capture slots in THIS frame, in the order
  // `free` names them; `taints` are the child's per-output taints, still in
  // the CHILD's argument numbering (the caller maps them: `MapTaint`).
  struct Region {
    std::shared_ptr<Program> program;
    std::vector<mlir::Value> free;
    std::vector<int> caps;
    std::vector<int> outputs;
    // T2: the child frame's post-pass tape cost (`tape_cost_` below), so the
    // entry that carries this region can charge it (times its trips).
    int64_t tape_cost = 0;
    std::vector<Taint> taints;
    DumpNode dump;
    // The output positions a fold through HOISTED leaves left with no data
    // path from the region's arguments (`Built::leaf_const_outputs`): to be
    // anchored like `UnderivedOutputs`' when the body is compiled.
    std::vector<int> leaf_const_outputs;
  };
  absl::StatusOr<Region> LowerRegion(mlir::Block& block);

  absl::Status LowerOp(mlir::Operation* op);
  // The recognizer roots (M4's emits): one fused entry in place of the whole
  // chain the match absorbed.  The attribute layout is the one
  // runtime/emits.cc reads and src/metaljax/tape.py wrote.
  absl::Status LowerQmm(mlir::Operation* op, const QmmMatch& m);
  absl::Status LowerSdpa(mlir::Operation* op, const SdpaMatch& m);
  absl::Status LowerMoe(mlir::Operation* op, const MoeMatch& m);
  absl::Status LowerRagged(mlir::Operation* op, const RaggedMatch& m);
  absl::Status LowerStackedDot(mlir::Operation* op, const StackedDotMatch& m);
  absl::Status LowerStackedPack(mlir::Operation* op,
                                const StackedPackMatch& m);
  absl::Status LowerMla(mlir::Operation* op, const MlaMatch& m);
  absl::Status LowerGdn(mlir::Operation* op, const GdnMatch& m);
  absl::Status LowerRmsNorm(mlir::Operation* op, const RmsNormMatch& m);
  absl::Status LowerRopeView(mlir::Operation* op, const RopeMatch& m);
  absl::Status LowerProjPack(mlir::Operation* op, const ProjPackMatch& m);
  // One node of the pair-space plan, as one tape entry; `slots` holds the
  // slot each earlier node landed in.
  absl::StatusOr<int> LowerMoeNode(const MoeMatch& m, const MoeNode& node,
                                   const std::vector<int>& slots, int eidx,
                                   int tidx);
  // The pack arrays this match owns, as slots of THIS frame (tape.py
  // `_pack_ins`).
  absl::StatusOr<std::vector<int>> PackIns(const QmmMatch& m);
  // ops/control.py's `_ABSORBED`: the stand-in a region is handed for a
  // capture that was absorbed.  Never read -- see `LowerRegion`.
  int AbsorbedSlot();
  absl::Status LowerControl(mlir::Operation* op);
  absl::Status LowerWhile(mlir::Operation* op);
  absl::Status LowerBranch(mlir::Operation* op);

  // M5b: a counted loop msl_scan planned into one generated Metal kernel, as
  // the launch recipe `runtime/msl.cc` parses -- the transliteration of
  // src/metaljax/tape.py's `_lower_msl`, whose comments were the spec.  The
  // extra input slots are the arrays the kernel reads (carries of this loop
  // and values of this frame), and the taints are what the kernel alone
  // implies about the carries when the interpreted fallback did not lower.
  struct MslLowered {
    std::shared_ptr<MslPlan> plan;
    std::vector<int> ins;
    std::vector<Taint> taints;
  };
  absl::StatusOr<MslLowered> LowerMslPlan(mlir::Operation* op,
                                          const MslPlanned& plan);
  // The slot holding `v` here, lowering its defining op into this frame when
  // it has none (`_msl_value_slot`: a loop-invariant op the analyzer hoisted
  // out of the body is evaluated ahead of the loop, by the ordinary
  // handlers).
  absl::StatusOr<int> MslValueSlot(mlir::Value v);

  // Splice a single-block callee's ops into this tape (tape.py `_inline`).
  absl::Status Inline(mlir::Operation* op, llvm::StringRef callee_attr);
  absl::Status InlineBlock(mlir::Block& block, const std::vector<int>& args,
                           mlir::ResultRange results);

  // Per-op lowerings, each returning the attribute vector the matching C++
  // handler decodes.  Named after tape.py's `_lower_*`, and in its order.
  absl::StatusOr<std::vector<int64_t>> LowerCompare(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerConvert(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerReducePrecision(
      mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerReshape(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerTranspose(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerBroadcastInDim(
      mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerSlice(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerConcatenate(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerIota(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerPad(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerDotGeneral(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerDynamicSlice(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerDynamicUpdateSlice(
      mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerShift(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerSelectAndScatter(
      mlir::Operation* op);
  // `enc` / `dec` come back as the emulated kind of a narrow FLOAT end (the
  // operand's / the result's), or -1: such an end bitcasts its CODES, and
  // `LowerNarrowBitcast` emits the codec entries around the returned core.
  absl::StatusOr<std::vector<int64_t>> LowerBitcastConvert(
      mlir::Operation* op, int* enc, int* dec);
  absl::Status LowerNarrowBitcast(mlir::Operation* op,
                                  std::vector<int64_t> core, int enc, int dec);
  // The slot of a narrow float codec's table in THIS frame (one per kind and
  // direction, emitted on first use).
  int NarrowCodecTable(int kind, bool encode);
  // The subnormal-divisor fold (`LowerDivideFold`): true when it lowered
  // the divide itself, false to leave it to the plain arm; a Decline when
  // the divisor is the fold's shape but out of its reach.
  absl::StatusOr<bool> LowerDivideFold(mlir::Operation* op);
  // A rank-0 f32 constant emitted by the lowering itself, under
  // `LowerConstant`'s rank-0 literal rule.
  int F32Constant(float v);
  // The fold's view of the program, which is XLA's after inlining and
  // constant sinking: `v` followed up through every boundary that is not an
  // op -- a call's result (into the callee's return), a spliced callee's
  // argument (out to the call's operand), a while loop's invariant carry
  // (out to the loop's init) and a sharding annotation (metal_alias.h
  // `IsShardingAlias`: to its operand).  `calls` is the stack of calls the walk is
  // inside, outermost first; it starts as `inline_ops_`.  `one_use`, when
  // given, is cleared unless every value on the way has one use (up to
  // `OneUse`'s CSE rule; an invariant carry never does).  The walk is
  // `SeeThroughCalls`, which the reduce folds' `MovesProgramArgument` takes
  // too, without the loop carries.
  mlir::Value SeeThrough(mlir::Value v, std::vector<mlir::Operation*>* calls,
                         bool* one_use) const;
  // The op that defines `v` under `SeeThrough` (nullptr for a block
  // argument it cannot follow).
  mlir::Operation* DefiningOpThroughCalls(mlir::Value v,
                                          std::vector<mlir::Operation*>* calls,
                                          bool* one_use) const;
  // The bits of `v` when it is a UNIFORM f32 constant as XLA's optimizer
  // sees one: under `SeeThrough` and broadcast_in_dim / reshape / transpose
  // / slice / negate (which XLA's constant folder evaluates), a splat (or
  // one-element) f32 stablehlo.constant.  An optimization_barrier, an
  // argument or any other computed value is not one.
  std::optional<uint32_t> UniformF32(mlir::Value v,
                                     std::vector<mlir::Operation*> calls) const;
  // The divide's operand `operand` as a broadcast_in_dim chain XLA's
  // simplifier merges (`MergedBcast`): links in the divide's own XLA
  // computation (`SameXlaComputation`), not values from outside it.
  struct MergedBcast {
    bool is = false;                    // the operand is a broadcast at all
    std::vector<int64_t> shape, dims;   // root's non-unit dims, and where to
    mlir::Value root;                   // the broadcast's operand
    std::vector<mlir::Operation*> root_calls;   // ...and its splices
  };
  MergedBcast MergedBroadcast(mlir::Operation* divide, unsigned operand) const;
  // Whether XLA sees `a` (at the splices `a_calls`) and `b` in one
  // computation, after inlining calls and the branches taken at compile
  // time.
  bool SameXlaComputation(mlir::Operation* a,
                          const std::vector<mlir::Operation*>& a_calls,
                          mlir::Operation* b,
                          const std::vector<mlir::Operation*>& b_calls) const;
  // `v` is a value XLA folds to a constant at compile time: a constant (or
  // an iota) and any op of them its constant folder evaluates -- not a
  // custom call, an rng, a collective, control flow, an
  // optimization_barrier or an fft (a case index jax spells `clamp(0, 1,
  // 1)`, `argmax` of a constant array; jnp.mean's VJP seed `1.0 / n`).
  bool CompileTimeConstant(mlir::Value v,
                           std::vector<mlir::Operation*> calls) const;
  // Whether XLA:CPU brings a divide's `1/B` together with a `select` made
  // outside the divide's region (`select_calls`: the splices the select sits
  // inside), so that it folds -- the fold's out-of-reach decline.
  bool XlaJoinsTheSelect(mlir::Operation* divide, mlir::Operation* select,
                         const std::vector<mlir::Operation*>& select_calls)
      const;
  absl::StatusOr<std::vector<int64_t>> LowerReverse(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerPopcnt(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerFma(mlir::Operation* op);
  absl::StatusOr<bool> LowerDirectComposite(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerFft(mlir::Operation* op);
  absl::StatusOr<std::vector<int64_t>> LowerGather(mlir::Operation* op);
  // ...and the one with no `_lower_*` to be named after: Stage 1's tape
  // declines convolution, so this layout is phase 2's own (P7).
  absl::StatusOr<std::vector<int64_t>> LowerConv(mlir::Operation* op);
  absl::Status LowerConstant(mlir::Operation* op);
  absl::Status LowerReduce(mlir::Operation* op);
  // The families that bind and emit themselves: each may hand back more than
  // one array (so the single-result path cannot serve them), and
  // reduce_window's third arm carries a sub-Program besides.
  absl::Status LowerReduceWindow(mlir::Operation* op);
  absl::Status LowerSort(mlir::Operation* op);
  absl::Status LowerTopK(mlir::Operation* op);
  absl::Status LowerRng(mlir::Operation* op);

  // P9: `stablehlo.custom_call`, and the two StableHLO ops whose handler runs
  // off the device.  `LowerHostLinalg` binds a `HostFn` (host_lapack.h) into
  // the entry; `LowerApproxTopK` is the one custom call that is ordinary
  // device work.
  absl::Status LowerCustomCall(mlir::Operation* op);
  absl::Status LowerHostLinalg(mlir::Operation* op, HostLinalg kind);
  absl::Status LowerApproxTopK(mlir::Operation* op);
  // P13: jax's own callbacks, whose handler is the embedder's Python.
  absl::Status LowerCallback(mlir::Operation* op);

  // P12: ops/collectives.py, on the one device this plugin has.
  absl::Status LowerCollective(mlir::Operation* op, absl::string_view name);
  // P15: the async wrapper around one of them, run synchronously.
  absl::Status LowerAsyncStart(mlir::Operation* op);
  absl::Status LowerAsyncDone(mlir::Operation* op);

  // tape.py `_generic_reduce_attrs`: a reduce body neither table recognizes,
  // lowered into a sub-Program the handler calls once per halving round.
  // Shared by stablehlo.reduce and reduce_window, whose window axis goes to
  // the same routine (`rank` is the WINDOW rank there, not the operand's).
  struct GenericBody {
    std::vector<int64_t> attrs;
    std::vector<int> caps;
    std::shared_ptr<Program> program;
    DumpNode dump;
    int64_t tape_cost = 0;   // T2: the body frame's post-pass tape cost
  };
  absl::StatusOr<GenericBody> LowerGenericBody(size_t n,
                                               const std::vector<int64_t>& dims,
                                               mlir::Block& body, int64_t rank);
  // Scatter emits itself: its drop strategy may carry a neutral VALUE, which
  // is a payload rather than an attribute (tape.py returned one too).
  absl::Status LowerScatter(mlir::Operation* op);

  // Whether MLX may hand this op's operand array back as its result (an
  // exact no-op).  tape.py's `_is_identity`, on the ops this phase lowers.
  bool IsIdentity(absl::string_view name, mlir::Operation* op);

  absl::Status CheckValue(mlir::Value v);
  absl::StatusOr<std::vector<int64_t>> Dims(mlir::Value v);
  absl::StatusOr<int> DtypeCode(mlir::Value v);
  bool IsBoolElement(mlir::Value v);
  bool IsComplexElement(mlir::Value v);
  bool IsFloatElement(mlir::Value v);

  absl::StatusOr<int> Slot(mlir::Value v);
  int Bind(mlir::Value v);
  void Alias(mlir::Value v, int slot) { slots_[v] = slot; }
  absl::StatusOr<int> Opcode(absl::string_view name);

  void Emit(int op, std::vector<int> ins, std::vector<int> outs,
            std::vector<int64_t> attrs, std::optional<mx::array> payload,
            int64_t bytes,
            std::vector<std::shared_ptr<Program>> regions = {},
            std::vector<DumpNode> region_dumps = {}, HostFn host = {},
            int64_t regrid = -1) {
    entries_.push_back(Pending{op, std::move(ins), std::move(outs),
                               std::move(attrs), {}, std::move(payload), bytes,
                               std::move(regions), std::move(region_dumps),
                               std::move(host), regrid});
  }

  // ...and the two entries that carry real numbers (sdpa's scale and its
  // mask sentinel).
  void EmitF(int op, std::vector<int> ins, std::vector<int> outs,
             std::vector<int64_t> attrs, std::vector<double> fattrs,
             int64_t bytes) {
    entries_.push_back(Pending{op, std::move(ins), std::move(outs),
                               std::move(attrs), std::move(fattrs),
                               std::nullopt, bytes});
  }

  int64_t ResultBytes(mlir::Operation* op) {
    int64_t n = 0;
    for (mlir::Value r : op->getResults()) n += ValueBytes(r);
    return n;
  }

  // Slots this op's results inherit taints from, given its operands.
  void TaintResults(mlir::Operation* op, absl::string_view name,
                    const std::vector<int>& ins, const std::vector<int>& outs);

  // tape.py `_tainted`: what this frame knows about one of its own slots.
  Taint TaintOf(int slot) const {
    Taint t;
    auto it = arg_alias_.find(slot);
    if (it != arg_alias_.end()) t.args = it->second;
    t.cv = const_view_.count(slot) > 0;
    return t;
  }

  // tape.py `_region_taints`: a child's taint, restated in THIS frame.  A
  // region output that may be one of the region's own arguments may, here, be
  // whatever that argument was -- a carry init, a capture, and through those
  // an argument of main or a constant the Program holds forever.
  Taint MapTaint(const Taint& child,
                 const std::vector<int>& parent_slots) const {
    Taint out;
    out.cv = child.cv;
    for (int i : child.args) {
      if (i < 0 || i >= static_cast<int>(parent_slots.size())) continue;
      const int p = parent_slots[i];
      auto it = arg_alias_.find(p);
      if (it != arg_alias_.end())
        out.args.insert(it->second.begin(), it->second.end());
      out.cv = out.cv || const_view_.count(p) > 0;
    }
    return out;
  }

  void ApplyTaint(int slot, const Taint& t) {
    if (t.cv) const_view_.insert(slot);
    if (!t.args.empty()) arg_alias_[slot] = t.args;
  }

  // tape.py's taint rule for an op with a REGION (or one of `_TAINTING_OPS`):
  // every result inherits every operand's taints.  A body that returns one of
  // its own arguments hands an operand's array straight back -- a degenerate
  // combiner does exactly that -- and rng_bit_generator returns its state
  // operand unchanged when it consumes no blocks.  Conservative on purpose:
  // being wrong here means an output aliasing an argument across calls.
  void TaintFromAll(const std::vector<int>& ins,
                    const std::vector<int>& outs) {
    Taint t;
    for (int s : ins) {
      auto it = arg_alias_.find(s);
      if (it != arg_alias_.end()) t.args.insert(it->second.begin(),
                                                it->second.end());
      t.cv = t.cv || const_view_.count(s) > 0;
    }
    for (int s : outs) ApplyTaint(s, t);
  }

  LowerContext* ctx_;
  llvm::DenseMap<mlir::Value, int> slots_;
  int nslots_ = 0;
  // P19: the row-blocked prologue (qmm.py `_Source`).  While these are set,
  // every value of `row_blocked_` is lowered as if its LEADING axis were
  // `row_c_` rows rather than the extent the IR declares -- which is what
  // `Dims` hands out and what every shape an attribute carries is derived
  // from.  The set is the caller's (`RowSource` decides which values may be
  // narrowed, by qmm.py's row-locality rules); nothing here re-derives it.
  const llvm::DenseSet<mlir::Value>* row_blocked_ = nullptr;
  int64_t row_c_ = 0;
  // The dynamic-slice START PLAN's tally for this frame, narrated once in
  // `Finish` under METALJAX_DEBUG: how many slice/update ops carried a plan
  // and how many per-axis starts it resolved away.  A recognizer narrates
  // what it matched; this is the same courtesy for a rewrite that leaves the
  // entry count untouched and would otherwise be invisible.
  int64_t plan_ops_ = 0;
  int64_t plan_axes_dropped_ = 0;
  bool Narrowed(mlir::Value v) const {
    return row_blocked_ != nullptr && row_blocked_->contains(v);
  }
  // The packed quantized weights, as slots of this frame: trailing arguments
  // of its Program, after the block's own and after the captures.  They are
  // arrays rather than SSA values, and they are INPUTS rather than constants
  // because mx::compile bakes a captured constant by value and a repack would
  // then never be seen.
  std::vector<int> pack_slots_;
  std::optional<int> absorbed_slot_;
  // sdpa's additive-mask cache, as slots of this frame: one entry per
  // distinct mask, emitted at the first attention that reads it.  Every layer
  // of a transformer shares one causal mask and building it costs a full
  // [.., .., Tq, Tk] tensor, so the sharing is the whole point (Stage 1 keeps
  // the same cache in its `env`, keyed the same way).
  //
  // Keyed by the base's SLOT, not by its `mlir::Value`.  Inside one frame the
  // two agree for every value lowered once -- but a callee is INLINED, and one
  // reached from two call sites lowers its block twice, binding its arguments
  // to a different slot each time.  With attentions rooted inside callees
  // recognized (P26), keying by the IR value would hand the second inlining
  // the mask the FIRST call site's argument built: `attn(q, k, v, mask_a)` and
  // `attn(q, k, v, mask_b)` through one helper are the same `mlir::Value` and
  // two different arrays.  The slot is what the emission actually reads, so it
  // is what decides whether two attentions share a mask; where a value lowers
  // once this is the old key exactly.
  struct MaskKey {
    int base;
    int kind;
    double konst, mul;
    int dtype;
    bool operator<(const MaskKey& o) const {
      if (base != o.base) return base < o.base;
      if (kind != o.kind) return kind < o.kind;
      if (konst != o.konst) return konst < o.konst;
      if (mul != o.mul) return mul < o.mul;
      return dtype < o.dtype;
    }
  };
  std::map<MaskKey, int> masks_;
  // P30: one slot per distinct constant VALUE of this frame.  MLIR uniques a
  // DenseElementsAttr by (value, type), so pointer equality here is value
  // equality -- an inlined callee's constants (jax outlines `cumsum` and
  // lowers it three times per layer) merge to one entry without ever reading
  // the data.  Only consulted under METALJAX_CSE.
  llvm::DenseMap<mlir::Attribute, int> const_slots_;
  // ...and one slot per (splat constant, broadcast shape): a broadcast of a
  // splat is itself a constant, and a splat's device form is a zero-stride
  // view whatever its shape, so the pair lowers as ONE payload entry (the
  // splat-broadcast fold in LowerOp's broadcast branch).
  absl::flat_hash_map<std::string, int> splat_bcast_slots_;
  // The rope-view rewrite's [-1, +1] sign constant, one slot per (dtype,
  // rank) per frame: 56 applies share one payload instead of carrying 56.
  absl::flat_hash_map<std::string, int> rope_sgn_slots_;
  // The narrow float codec tables (`NarrowCodecTable`), one slot per (kind,
  // direction) per frame: 2 * kind + encode.
  absl::flat_hash_map<int, int> narrow_table_slots_;
  // What the subnormal-divisor fold needs to know about a slot of this
  // frame, recorded as the slot is bound (slots, not mlir::Values: `Inline`
  // rebinds a callee's values at every splice): the operand slots of an f32
  // select, and each arm's bits when it is a uniform f32 constant
  // (`UniformF32`, asked while the select's own splice is the current one).
  struct SelectRec {
    int pred, on_true, on_false;
    mlir::Operation* op;
    std::optional<uint32_t> true_bits, false_bits;
  };
  absl::flat_hash_map<int, SelectRec> select_recs_;
  // ...and the operand slot of a broadcast_in_dim / reshape / transpose.
  struct MoveRec {
    int in;
    mlir::Operation* op;
  };
  absl::flat_hash_map<int, MoveRec> move_recs_;
  // The decode ragged form's index vector (kRaggedIdx), one per
  // (ids, perm, layer) in this frame: the three expert dots of a layer
  // share it.  Keyed by the input SLOTS, not the mlir::Values: `Inline`
  // rebinds a callee's values at every splice, and a slot names one array.
  std::map<std::tuple<int, int, int, int64_t, int64_t>, int> ragged_idx_slots_;
  // The payload behind every constant slot of this frame (refcounted views,
  // not copies), for the splat-broadcast fold to build its view from.
  absl::flat_hash_map<int, mx::array> const_payloads_;
  // A REGION frame's captures whose value is a CONSTANT of an enclosing
  // frame -- a `kConstant` entry of the parent, or a capture the parent
  // itself knew this way (nested regions) -- by capture slot: the parent's
  // payload (the same refcounted array, never a copy) and its entry attrs
  // (the rank-0 rule).  Read by `FoldConstants` only, as leaves it may
  // evaluate through; the capture stays an input of the region, so a
  // region that folds nothing new lowers to the tape it lowered to before.
  // `capture_leaves_` is what `LowerRegion` hands the child, parallel to
  // the captures, for `LowerBlock` to key by slot.
  struct ConstLeaf {
    mx::array value;
    std::vector<int64_t> attrs;
  };
  absl::flat_hash_map<int, ConstLeaf> const_leaves_;
  std::vector<std::optional<ConstLeaf>> capture_leaves_;
  // Whether this frame's fold made payloads through a hoisted leaf.
  bool leaf_folded_ = false;
  // Payload arrays built as LAZY mx graphs (a splat's broadcast view), to be
  // settled by ONE eval at the top of Finish.  Two reasons a payload must be
  // a LEAF before it is stored on the tape: an unevaluated movement chain is
  // traversed by mx::compile's fusion down to its one-element buffer, which
  // `size() == 1 && !has_primitive()` then INLINES as a %.7g literal (the
  // 1-ULP constant-baking bug, amplified ~400x by tan's pole in the
  // ill-conditioned suite case); and a lazy node records the CREATING
  // thread's stream, which `get_command_encoder` cannot resolve from another
  // thread (metal_stream.cc binds a thread-unsafe stream per entering
  // thread).  An evaluated view is a leaf: no primitive, no stream, and its
  // logical size keeps it out of the scalar-inlining rule.
  std::vector<mx::array> pending_payload_evals_;
  // ...and whether this frame lowers a REGION block (LowerRegion sets it):
  // the constant-folding pass only pays where a tape is REPLAYED, and a
  // 0-arg @main (a checkpoint restore) must not be materialized at lower
  // time.
  bool region_ = false;
  std::vector<Pending> entries_;
  // T2: this frame's post-pass tape cost -- `Finish` sums 1 + `trace_cost`
  // over what survived CSE/fold/DCE.  `LowerBlock` publishes it in
  // `ctx_->tape_cost` for the gates, and `LowerRegion` hands it to the
  // parent's entry.
  int64_t tape_cost_ = 0;
  std::vector<std::string> calls_;   // callees currently being inlined
  // ...and the call (or composite) ops splicing them, outermost first -- a
  // child frame starts with its parent's, since a region is lowered inside
  // whatever splice encloses it.  What resolves a callee's block argument
  // to the operand of THIS splice (`SeeThrough`, and the reduce folds'
  // `FoldIsCpuInput`).
  std::vector<mlir::Operation*> inline_ops_;
  // The two aliasing taints, consumed by the output-copy rule in `Run` and
  // carried across frames by `MapTaint`.  `arg_alias_` maps a slot to the
  // ARGUMENT slots of this frame whose very array object it may be.
  absl::flat_hash_map<int, absl::flat_hash_set<int>> arg_alias_;
  absl::flat_hash_set<int> const_view_;
  // The slots an `!stablehlo.future` stands for.  A future is not a value the
  // tape can hold, so it never gets a slot of its own: `async_start` records
  // what its region computed and `async_done` reads it back.
  llvm::DenseMap<mlir::Value, std::vector<int>> futures_;
};

absl::Status Lowering::CheckValue(mlir::Value v) {
  if (IsToken(v)) return absl::OkStatus();
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return Decline("a value that is not a ranked tensor");
  for (int64_t d : t.getShape()) {
    if (d < 0) return Decline("a dynamic dimension");
  }
  if (!TapeDtypeCode(t.getElementType()).has_value()) {
    std::optional<std::string> name = TapeElementName(t.getElementType());
    return Decline(absl::StrCat("element type ",
                                name.has_value() ? *name : "<unknown>"));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<int64_t>> Lowering::Dims(mlir::Value v) {
  if (IsToken(v)) return std::vector<int64_t>{kTokenShape};
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return Decline("a value that is not a ranked tensor");
  std::vector<int64_t> dims;
  for (int64_t d : t.getShape()) {
    if (d < 0) return Decline("a dynamic dimension");
    dims.push_back(d);
  }
  // P19: a value the row-blocked prologue narrowed carries `row_c_` rows.
  // This is the ONE place a declared shape enters a lowering, so overriding
  // it here is what makes every derived shape -- a reshape's target, a
  // broadcast's interim, a gather's batch shape -- describe the block.
  if (Narrowed(v)) {
    if (dims.empty()) return Decline("a rank-0 value in a row block");
    dims[0] = row_c_;
  }
  return dims;
}

absl::StatusOr<int> Lowering::DtypeCode(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return Decline("a value that is not a ranked tensor");
  std::optional<int> code = TapeDtypeCode(t.getElementType());
  if (!code.has_value()) {
    std::optional<std::string> name = TapeElementName(t.getElementType());
    return Decline(absl::StrCat("element type ",
                                name.has_value() ? *name : "<unknown>"));
  }
  return *code;
}

bool Lowering::IsBoolElement(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return false;
  std::optional<std::string> n = TapeElementName(t.getElementType());
  return n.has_value() && *n == "i1";
}

bool Lowering::IsComplexElement(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return false;
  std::optional<std::string> n = TapeElementName(t.getElementType());
  return n.has_value() && *n == "complex<f32>";
}

bool Lowering::IsFloatElement(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return false;
  std::optional<std::string> n = TapeElementName(t.getElementType());
  return n.has_value() && (*n == "f16" || *n == "f32" || *n == "bf16");
}

absl::StatusOr<int> Lowering::Slot(mlir::Value v) {
  auto it = slots_.find(v);
  if (it == slots_.end()) {
    // A value of a rewritten cache tree is read off the chain on demand.
    if (kv_ && kv_->views.contains(v)) return KvMaterialize(v);
    return Decline("a value defined outside the entry block");
  }
  return it->second;
}

int Lowering::Bind(mlir::Value v) {
  const int s = nslots_++;
  slots_[v] = s;
  return s;
}

absl::StatusOr<int> Lowering::Opcode(absl::string_view name) {
  const auto& table = OpcodeTable();
  auto it = table.find(name);
  if (it == table.end()) return Decline(absl::StrCat("op ", name));
  return it->second;
}

// --------------------------------------------------------------------------
// per-op attribute lowering (src/metaljax/tape.py `_lower_*`)
// --------------------------------------------------------------------------

absl::StatusOr<std::vector<int64_t>> Lowering::LowerCompare(
    mlir::Operation* op) {
  auto cmp = mlir::dyn_cast<mlir::stablehlo::CompareOp>(op);
  if (!cmp) return Decline("stablehlo.compare in an unexpected form");
  const CompareOrder order = CompareOrderOf(cmp);
  if (order == CompareOrder::kUnsupported)
    return Decline(CompareTypeSpelling(cmp));
  int64_t code;
  switch (cmp.getComparisonDirection()) {
    case mlir::stablehlo::ComparisonDirection::EQ: code = 0; break;
    case mlir::stablehlo::ComparisonDirection::NE: code = 1; break;
    case mlir::stablehlo::ComparisonDirection::LT: code = 2; break;
    case mlir::stablehlo::ComparisonDirection::LE: code = 3; break;
    case mlir::stablehlo::ComparisonDirection::GT: code = 4; break;
    case mlir::stablehlo::ComparisonDirection::GE: code = 5; break;
    default: return Decline("compare direction");
  }
  // IEEE totalOrder compares order-preserving integer keys instead of the
  // raw floats; the Python handler asks the operand's dtype, and the element
  // type answers the same question statically.  `kTotal` is TOTALORDER on a
  // float -- and SIGNED/UNSIGNED on one, which XLA also reads as a total
  // order (metal_compare.h).
  const bool total =
      order == CompareOrder::kTotal && IsFloatElement(op->getOperand(0));
  return std::vector<int64_t>{code, total ? 1 : 0};
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerConvert(
    mlir::Operation* op) {
  ASSIGN_OR_RETURN(int code, DtypeCode(op->getResult(0)));
  // `_convert`'s complex arm: XLA's complex -> real convert keeps the real
  // part, which mx::astype alone would not do.
  const bool real_part = IsComplexElement(op->getOperand(0)) &&
                         !IsComplexElement(op->getResult(0));
  return std::vector<int64_t>{code, real_part ? 1 : 0};
}

// ops/elementwise.py `_reduce_precision`, with its four arms resolved: which
// one runs is a question about the two attributes and the operand's storage
// dtype, all of which are in the IR.  A shape the Python handler raises on
// (an exponent or mantissa width outside the ranges below) declines here, so
// the two engines refuse the same programs.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerReducePrecision(
    mlir::Operation* op) {
  auto rp = mlir::dyn_cast<mlir::stablehlo::ReducePrecisionOp>(op);
  if (!rp) return Decline("stablehlo.reduce_precision in an unexpected form");
  const int64_t exp = rp.getExponentBits(), man = rp.getMantissaBits();
  std::optional<std::string> el = ElementName(op->getOperand(0));
  if (!el.has_value()) return Decline("reduce_precision element type");
  // f16 and bf16 operands compute in f32 and cast back, which is what makes
  // the general arm's bit arithmetic legal for them; anything else is not a
  // float this backend rounds.
  if (*el != "f32" && *el != "f16" && *el != "bf16")
    return Decline(absl::StrCat("reduce_precision on ", *el));
  if (exp >= 8 && man >= 23) return std::vector<int64_t>{0, exp, man};
  if (exp == 8 && man == 7) return std::vector<int64_t>{1, exp, man};
  if (exp == 5 && man == 10) return std::vector<int64_t>{2, exp, man};
  if (man < 0 || man >= 23 || exp < 1 || exp > 8)
    return Decline(absl::StrFormat("reduce_precision e%dm%d on %s", exp, man,
                                   *el));
  return std::vector<int64_t>{3, exp, man};
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerReshape(
    mlir::Operation* op) {
  ASSIGN_OR_RETURN(std::vector<int64_t> shape, Dims(op->getResult(0)));
  std::vector<int64_t> attrs{static_cast<int64_t>(shape.size())};
  attrs.insert(attrs.end(), shape.begin(), shape.end());
  return attrs;
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerTranspose(
    mlir::Operation* op) {
  auto tr = mlir::dyn_cast<mlir::stablehlo::TransposeOp>(op);
  if (!tr) return Decline("stablehlo.transpose in an unexpected form");
  std::vector<int64_t> perm(tr.getPermutation().begin(),
                            tr.getPermutation().end());
  std::vector<int64_t> attrs{static_cast<int64_t>(perm.size())};
  attrs.insert(attrs.end(), perm.begin(), perm.end());
  return attrs;
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerBroadcastInDim(
    mlir::Operation* op) {
  auto bc = mlir::dyn_cast<mlir::stablehlo::BroadcastInDimOp>(op);
  if (!bc) return Decline("stablehlo.broadcast_in_dim in an unexpected form");
  std::vector<int64_t> dims(bc.getBroadcastDimensions().begin(),
                            bc.getBroadcastDimensions().end());
  ASSIGN_OR_RETURN(std::vector<int64_t> out_shape,
                          Dims(op->getResult(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> in_shape,
                          Dims(op->getOperand(0)));
  if (dims.size() != in_shape.size())
    return Decline("broadcast_dimensions rank");
  for (int64_t d : dims) {
    if (d < 0 || d >= static_cast<int64_t>(out_shape.size()))
      return Decline("broadcast dimension out of range");
  }
  // Unsorted broadcast_dimensions become a transpose first; then the operand
  // reshapes to an interim shape holding a 1 in every dim it does not name.
  std::vector<int64_t> perm(dims.size());
  for (size_t i = 0; i < perm.size(); i++) perm[i] = static_cast<int64_t>(i);
  int64_t do_transpose = 0;
  std::vector<int64_t> src = in_shape;
  std::vector<int64_t> sorted = dims;
  bool ascending = true;
  for (size_t i = 1; i < dims.size(); i++)
    if (dims[i] < dims[i - 1]) ascending = false;
  if (!ascending) {
    // Stable, because tape.py's `sorted(range(n), key=...)` was: the two
    // builders had to produce the same permutation, and StableHLO's uniqueness
    // rule for broadcast_dimensions is a verifier's promise, not this file's.
    std::stable_sort(perm.begin(), perm.end(), [&](int64_t a, int64_t b) {
      return dims[a] < dims[b];
    });
    for (size_t i = 0; i < perm.size(); i++) src[i] = in_shape[perm[i]];
    std::sort(sorted.begin(), sorted.end());
    do_transpose = 1;
  }
  std::vector<int64_t> interim(out_shape.size(), 1);
  for (size_t i = 0; i < sorted.size(); i++)
    interim[static_cast<size_t>(sorted[i])] = src[i];

  std::vector<int64_t> attrs{do_transpose,
                             static_cast<int64_t>(perm.size())};
  attrs.insert(attrs.end(), perm.begin(), perm.end());
  attrs.push_back(static_cast<int64_t>(out_shape.size()));
  attrs.insert(attrs.end(), interim.begin(), interim.end());
  attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());
  return attrs;
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerSlice(
    mlir::Operation* op) {
  auto sl = mlir::dyn_cast<mlir::stablehlo::SliceOp>(op);
  if (!sl) return Decline("stablehlo.slice in an unexpected form");
  std::vector<int64_t> starts(sl.getStartIndices().begin(),
                              sl.getStartIndices().end());
  std::vector<int64_t> limits(sl.getLimitIndices().begin(),
                              sl.getLimitIndices().end());
  std::vector<int64_t> strides(sl.getStrides().begin(),
                               sl.getStrides().end());
  if (starts.size() != limits.size() || starts.size() != strides.size())
    return Decline("slice attribute ranks disagree");
  // P19: the one attribute that names the blocked axis by extent rather than
  // by shape.  `RowSource` only narrows a slice that leaves the leading axis
  // whole, and the same three conditions are re-asserted here: a slice that
  // cut it would read the wrong rows of the block, silently.
  if (Narrowed(op->getResult(0))) {
    if (starts.empty() || starts[0] != 0 || strides[0] != 1)
      return Decline("a row-blocked slice that cuts the blocked axis");
    limits[0] = row_c_;
  }
  std::vector<int64_t> attrs{static_cast<int64_t>(starts.size())};
  attrs.insert(attrs.end(), starts.begin(), starts.end());
  attrs.insert(attrs.end(), limits.begin(), limits.end());
  attrs.insert(attrs.end(), strides.begin(), strides.end());
  return attrs;
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerConcatenate(
    mlir::Operation* op) {
  auto cat = mlir::dyn_cast<mlir::stablehlo::ConcatenateOp>(op);
  if (!cat) return Decline("stablehlo.concatenate in an unexpected form");
  return std::vector<int64_t>{static_cast<int64_t>(cat.getDimension())};
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerIota(mlir::Operation* op) {
  auto io = mlir::dyn_cast<mlir::stablehlo::IotaOp>(op);
  if (!io) return Decline("stablehlo.iota in an unexpected form");
  ASSIGN_OR_RETURN(std::vector<int64_t> shape, Dims(op->getResult(0)));
  const int64_t dim = static_cast<int64_t>(io.getIotaDimension());
  if (dim < 0 || dim >= static_cast<int64_t>(shape.size()))
    return Decline("iota dimension out of range");
  ASSIGN_OR_RETURN(int code, DtypeCode(op->getResult(0)));
  // MLX has no bool or complex arange: ramp in i32 and cast, which is what
  // the Python handler's `ramp_dt` picks for both.
  int ramp = code;
  if (IsBoolElement(op->getResult(0)) || IsComplexElement(op->getResult(0))) {
    static const int i32 = [] {
      for (const std::pair<std::string, int>& kv : dtype_codes())
        if (kv.first == "i32") return kv.second;
      return -1;
    }();
    if (i32 < 0) return Decline("iota ramp dtype");
    ramp = i32;
  }
  std::vector<int64_t> attrs{dim, ramp, code,
                             static_cast<int64_t>(shape.size())};
  attrs.insert(attrs.end(), shape.begin(), shape.end());
  return attrs;
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerPad(mlir::Operation* op) {
  auto pd = mlir::dyn_cast<mlir::stablehlo::PadOp>(op);
  if (!pd) return Decline("stablehlo.pad in an unexpected form");
  std::vector<int64_t> low(pd.getEdgePaddingLow().begin(),
                           pd.getEdgePaddingLow().end());
  std::vector<int64_t> high(pd.getEdgePaddingHigh().begin(),
                            pd.getEdgePaddingHigh().end());
  std::vector<int64_t> interior(pd.getInteriorPadding().begin(),
                                pd.getInteriorPadding().end());
  ASSIGN_OR_RETURN(std::vector<int64_t> src, Dims(op->getOperand(0)));
  const size_t rank = src.size();
  if (low.size() != rank || high.size() != rank || interior.size() != rank)
    return Decline("pad attributes do not match the operand rank");
  for (int64_t i : interior)
    if (i < 0) return Decline("negative interior padding");

  // Three (flag, vectors) groups, read in this order by the C++ handler
  // whether or not their flag is set: interior dilation, edge pads, crop.
  std::vector<int64_t> attrs;
  std::vector<int64_t> shape = src;
  bool any_interior = false;
  for (int64_t i : interior) any_interior = any_interior || i > 0;
  if (any_interior) {
    for (size_t i = 0; i < rank; i++)
      shape[i] = src[i] > 0 ? (src[i] - 1) * (interior[i] + 1) + 1 : 0;
    attrs.push_back(1);
    attrs.push_back(static_cast<int64_t>(rank));
    attrs.insert(attrs.end(), shape.begin(), shape.end());
    attrs.push_back(static_cast<int64_t>(rank));
    for (int64_t i : interior) attrs.push_back(i + 1);
  } else {
    attrs.insert(attrs.end(), {0, 0, 0});
  }

  std::vector<int64_t> plo(rank), phi(rank);
  bool any_edge = false;
  for (size_t i = 0; i < rank; i++) {
    plo[i] = low[i] > 0 ? low[i] : 0;
    phi[i] = high[i] > 0 ? high[i] : 0;
    any_edge = any_edge || plo[i] != 0 || phi[i] != 0;
  }
  if (any_edge) {
    attrs.push_back(1);
    attrs.push_back(static_cast<int64_t>(rank));
    attrs.insert(attrs.end(), plo.begin(), plo.end());
    attrs.push_back(static_cast<int64_t>(rank));
    attrs.insert(attrs.end(), phi.begin(), phi.end());
    for (size_t i = 0; i < rank; i++) shape[i] += plo[i] + phi[i];
  } else {
    attrs.insert(attrs.end(), {0, 0, 0});
  }

  bool any_negative = false;
  for (size_t i = 0; i < rank; i++)
    any_negative = any_negative || low[i] < 0 || high[i] < 0;
  if (any_negative) {
    // Negative pads CROP: the handler slices the padded array.
    attrs.push_back(1);
    attrs.push_back(static_cast<int64_t>(rank));
    for (size_t i = 0; i < rank; i++) attrs.push_back(low[i] < 0 ? -low[i] : 0);
    attrs.push_back(static_cast<int64_t>(rank));
    for (size_t i = 0; i < rank; i++)
      attrs.push_back(high[i] < 0 ? shape[i] + high[i] : shape[i]);
  } else {
    attrs.insert(attrs.end(), {0, 0, 0});
  }
  return attrs;
}

// `ReshapeIsView` (the dot's merge-is-a-view question) lives in
// metal_proj.cc, shared with the projection-pack analysis.

// The dot_general attribute vector from SHAPES alone (the layout
// runtime/program.h documents: `[lrank, lperm..., rrank, rperm..., B, M, K,
// N, out_dtype, out_rank, out_shape..., kind, chunk, batch side, batch
// groups, batch tail]`).  `LowerDotGeneral` calls it with the op's own
// dims; `LowerProjPack` (B6) calls it with the packed weight's, so the pack
// dot's attrs come from the same code as every ordinary dot's.
absl::StatusOr<std::vector<int64_t>> DotAttrsFor(
    const std::vector<int64_t>& lhs, const std::vector<int64_t>& rhs,
    std::vector<int64_t> lb, std::vector<int64_t> rb, std::vector<int64_t> lc,
    std::vector<int64_t> rc, int l_code, int r_code, int out_code,
    const std::vector<int64_t>& declared) {
  // The contraction PAIRS may be jointly reordered without changing the
  // result: both operands flatten their K axes in pair order, so any one
  // permutation applied to both is the same sum.  Order them so the BIGGER
  // operand's contracting dims come out ascending: its canonical transpose
  // is then likelier to be a no-op, and the emitter's reshape after a
  // non-trivial transpose materializes a copy of the whole operand (jax's
  // ragged_dot fallback lists (k, g) against a [g, k, n] weight stack and
  // re-materialized 369 MB of experts per dot before this).  Batch pairs
  // stay put — their order IS the output layout.
  if (lc.size() > 1) {
    int64_t lsize = 1, rsize = 1;
    for (int64_t d : lhs) lsize *= d;
    for (int64_t d : rhs) rsize *= d;
    const std::vector<int64_t>& key = rsize >= lsize ? rc : lc;
    std::vector<size_t> order(lc.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return key[a] < key[b]; });
    std::vector<int64_t> lc2, rc2;
    lc2.reserve(lc.size());
    rc2.reserve(rc.size());
    for (size_t i : order) {
      lc2.push_back(lc[i]);
      rc2.push_back(rc[i]);
    }
    lc = std::move(lc2);
    rc = std::move(rc2);
  }

  auto holds = [](const std::vector<int64_t>& xs, int64_t v) {
    for (int64_t x : xs) if (x == v) return true;
    return false;
  };
  std::vector<int64_t> lfree, rfree;
  for (int64_t d = 0; d < static_cast<int64_t>(lhs.size()); d++)
    if (!holds(lb, d) && !holds(lc, d)) lfree.push_back(d);
  for (int64_t d = 0; d < static_cast<int64_t>(rhs.size()); d++)
    if (!holds(rb, d) && !holds(rc, d)) rfree.push_back(d);

  std::vector<int64_t> lperm = lb;
  lperm.insert(lperm.end(), lfree.begin(), lfree.end());
  lperm.insert(lperm.end(), lc.begin(), lc.end());
  std::vector<int64_t> rperm = rb;
  rperm.insert(rperm.end(), rc.begin(), rc.end());
  rperm.insert(rperm.end(), rfree.begin(), rfree.end());
  if (lperm.size() != lhs.size() || rperm.size() != rhs.size())
    return Decline("dot_general dimension numbers do not permute the operands");

  auto pick = [](const std::vector<int64_t>& shape,
                 const std::vector<int64_t>& dims) {
    std::vector<int64_t> out;
    for (int64_t d : dims) out.push_back(shape[d]);
    return out;
  };
  std::vector<int64_t> batch = pick(lhs, lb);
  std::vector<int64_t> m = pick(lhs, lfree);
  std::vector<int64_t> k = pick(lhs, lc);
  std::vector<int64_t> n = pick(rhs, rfree);
  std::vector<int64_t> out_shape = batch;
  out_shape.insert(out_shape.end(), m.begin(), m.end());
  out_shape.insert(out_shape.end(), n.begin(), n.end());
  if (declared != out_shape)
    return Decline("dot_general result shape does not follow from its dims");

  const mx::Dtype out_dt = dtype_of(out_code);

  // Which of ops/linalg._dot_general's arms runs is a static property of the
  // dtypes: 0 float matmul, 1 exact-f32 K-chunks, 2 int64 outer product, 3
  // the same in bool.
  int64_t chunk = 0, kind;
  if (is_int(out_dt) && Product(k) != 0)
    chunk = ExactF32Chunk(dtype_of(l_code), dtype_of(r_code));
  if (chunk != 0) {
    kind = 1;
  } else if (is_int(out_dt)) {
    kind = 2;
  } else if (is_bool(out_dt)) {
    kind = 3;
  } else if (is_float(out_dt) || is_complex(out_dt)) {
    kind = 0;
  } else {
    return Decline("dot_general result dtype");
  }

  // ------------------------------------------------------------------
  // The MIDDLE-contracted weight: contract as a BATCHED matmul instead.
  // ------------------------------------------------------------------
  //
  // The plain arm merges each operand down to [B, M, K] / [B, K, N] after a
  // transpose.  That merge is a free view when the contracted axes are the
  // operand's leading ones (the transpose is the identity) or its trailing
  // ones (the free axes stay adjacent), and it is NOT when they sit in the
  // MIDDLE: merging the free axes ACROSS the contracted stride is not
  // expressible, so MLX materializes the whole operand -- every call, in
  // every layer (`reshape_gpu` -> `prepare_reshape` -> `copy_gpu_inplace`).
  // gemma spells both of its attention projections that way, which cost
  // row 1 a measured 42.4 ms per decoded token (the 0.11.7 dense-band
  // diagnosis, layout probe x4, plus this pass's lhs probe x2).
  //
  // The alternative reads the weight WHERE IT LIES: take its leading free
  // axes as extra batch dims and contract each slice against the other
  // operand, broadcast over those batches.  No new kernel, no rewritten
  // weight, no extra byte resident.
  //
  // Both slots need it, because jax puts the weight in whichever slot the
  // einsum's OUTPUT spec names first:
  //
  //   `BTD,NDH->BTNH`   (q)  -> dot(x, w)  weight is the RHS
  //   `BSD,CKDH->CBSKH` (kv) -> dot(w, x)  weight is the LHS
  //
  // and the plain arm copies the middle-contracted one either way.
  //
  //   RHS side: view the weight as [B, G, K, Ntail], give the lhs a unit
  //     batch axis, matmul -> [B, G, M, Ntail].  The result layout wants
  //     [B, M, G, Ntail], so this arm owes ONE permute of the (usually
  //     tiny) output -- and none at all when M == 1, where the two read the
  //     same bytes in the same order.
  //   LHS side: view the weight as [B, G, K, Mtail] and swap its last two
  //     axes (a view: `check_transpose` takes `stx == 1` without a copy),
  //     matmul -> [B, G, Mtail, N], which IS the result layout
  //     (batch ++ lhs free ++ rhs free).  This arm never owes a permute.
  //
  // Conditions, all read off the shapes and strides:
  //
  //   (a) the operand's axes already read [batch][lead free][contract]
  //       [tail free] -- i.e. that permutation is the IDENTITY, so the
  //       batched operand is the weight itself, viewed;
  //   (b) there are free axes on BOTH sides of the contracted block, and
  //       more than one leading group (otherwise the plain arm's merge is a
  //       view already and there is nothing to batch over);
  //   (c) the plain arm really would copy -- asked of the merge, not
  //       assumed from the shape; and
  //   (d) it is cheaper: the plain arm copies the whole operand, this one
  //       copies at most the output, so compare those two element counts.
  //
  // When both operands qualify (nothing in the band does), the bigger one
  // wins: it is the one whose copy is worth removing.
  int64_t batch_side = 0, batch_groups = 0, batch_tail = 0;
  if (kDotBatched && kind == 0) {
    // `slot` returns {groups, tail, identity-permutation} for one operand, or
    // groups == 0 when the batched form does not apply to it.
    auto slot = [&](const std::vector<int64_t>& shape,
                    const std::vector<int64_t>& sb,
                    const std::vector<int64_t>& sc,
                    const std::vector<int64_t>& sfree,
                    const std::vector<int64_t>& plain_perm,
                    const std::vector<int64_t>& plain_merge,
                    int64_t permute_cost,
                    std::vector<int64_t>* perm_out) -> std::pair<int64_t, int64_t> {
      if (sc.empty()) return {0, 0};
      int64_t lo = sc[0];
      for (int64_t d : sc) lo = std::min(lo, d);
      std::vector<int64_t> lead, tail;
      for (int64_t d : sfree) (d < lo ? lead : tail).push_back(d);
      if (lead.empty() || tail.empty()) return {0, 0};
      std::vector<int64_t> pb = sb;
      pb.insert(pb.end(), lead.begin(), lead.end());
      pb.insert(pb.end(), sc.begin(), sc.end());
      pb.insert(pb.end(), tail.begin(), tail.end());
      if (pb.size() != shape.size()) return {0, 0};
      for (size_t i = 0; i < pb.size(); i++)
        if (pb[i] != static_cast<int64_t>(i)) return {0, 0};
      const int64_t g = Product(pick(shape, lead));
      if (g <= 1) return {0, 0};
      if (permute_cost >= Product(shape)) return {0, 0};
      if (ReshapeIsView(shape, plain_perm, plain_merge)) return {0, 0};
      *perm_out = std::move(pb);
      return {g, Product(pick(shape, tail))};
    };

    // The rhs arm owes an output permute unless there is a single lhs-free
    // element; the lhs arm never owes one.
    std::vector<int64_t> rperm_b, lperm_b;
    const auto r_hit =
        slot(rhs, rb, rc, rfree, rperm,
             {Product(batch), Product(k), Product(n)},
             Product(m) == 1 ? 0
                             : Product(batch) * Product(m) * Product(n),
             &rperm_b);
    const auto l_hit =
        slot(lhs, lb, lc, lfree, lperm,
             {Product(batch), Product(m), Product(k)}, 0, &lperm_b);
    const bool take_rhs =
        r_hit.first > 1 && (l_hit.first <= 1 || Product(rhs) >= Product(lhs));
    if (take_rhs) {
      batch_side = 1;
      batch_groups = r_hit.first;
      batch_tail = r_hit.second;
      rperm = std::move(rperm_b);  // the identity; the runtime is uniform
    } else if (l_hit.first > 1) {
      batch_side = 2;
      batch_groups = l_hit.first;
      batch_tail = l_hit.second;
      lperm = std::move(lperm_b);
    }
    if (batch_side != 0 && kDebug)
      std::fprintf(stderr,
                   "[metaljax-native] dot: %s batched over %lld leading "
                   "group(s) (K=%lld, tail=%lld) instead of copying a "
                   "%lld-element operand\n",
                   batch_side == 1 ? "rhs" : "lhs",
                   static_cast<long long>(batch_groups),
                   static_cast<long long>(Product(k)),
                   static_cast<long long>(batch_tail),
                   static_cast<long long>(Product(batch_side == 1 ? rhs : lhs)));
  }

  std::vector<int64_t> attrs{static_cast<int64_t>(lperm.size())};
  attrs.insert(attrs.end(), lperm.begin(), lperm.end());
  attrs.push_back(static_cast<int64_t>(rperm.size()));
  attrs.insert(attrs.end(), rperm.begin(), rperm.end());
  attrs.push_back(Product(batch));
  attrs.push_back(Product(m));
  attrs.push_back(Product(k));
  attrs.push_back(Product(n));
  attrs.push_back(out_code);
  attrs.push_back(static_cast<int64_t>(out_shape.size()));
  attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());
  attrs.push_back(kind);
  attrs.push_back(chunk);
  attrs.push_back(batch_side);
  attrs.push_back(batch_groups);
  attrs.push_back(batch_tail);
  return attrs;
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerDotGeneral(
    mlir::Operation* op) {
  auto dot = mlir::dyn_cast<mlir::stablehlo::DotGeneralOp>(op);
  if (!dot) return Decline("stablehlo.dot_general in an unexpected form");
  mlir::stablehlo::DotDimensionNumbersAttr dn = dot.getDotDimensionNumbers();
  std::vector<int64_t> lb(dn.getLhsBatchingDimensions().begin(),
                          dn.getLhsBatchingDimensions().end());
  std::vector<int64_t> rb(dn.getRhsBatchingDimensions().begin(),
                          dn.getRhsBatchingDimensions().end());
  std::vector<int64_t> lc(dn.getLhsContractingDimensions().begin(),
                          dn.getLhsContractingDimensions().end());
  std::vector<int64_t> rc(dn.getRhsContractingDimensions().begin(),
                          dn.getRhsContractingDimensions().end());
  ASSIGN_OR_RETURN(std::vector<int64_t> lhs, Dims(op->getOperand(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> rhs, Dims(op->getOperand(1)));
  ASSIGN_OR_RETURN(std::vector<int64_t> declared, Dims(op->getResult(0)));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  ASSIGN_OR_RETURN(int l_code, DtypeCode(op->getOperand(0)));
  ASSIGN_OR_RETURN(int r_code, DtypeCode(op->getOperand(1)));
  return DotAttrsFor(lhs, rhs, std::move(lb), std::move(rb), std::move(lc),
                     std::move(rc), l_code, r_code, out_code, declared);
}

// The START PLAN, appended to both dynamic-slice attribute layouts.
//
// stablehlo gives a dynamic_slice one start operand PER AXIS, and jax fills
// all but one of them with a rank-0 zero constant: a scanned-layer weight
// read is `dynamic_slice(stack, i, 0, 0, 0)`, a KV cache write is
// `dynamic_update_slice(cache, v, pos, 0, 0, 0, 0)`.  MLX's dynamic slice
// takes an `axes` list and starts the axes NOT in it at zero
// (`compute_dynamic_offset` sums `start[j] * strides[axes[j]]`), so those
// zeros never had to be built at all -- and building them is not free.
// `mx::stack` of R rank-0 scalars is R `ExpandDims` nodes and one
// `Concatenate`, none of them in MLX's fusable set (mlx/compile.cpp
// `is_fusable` = unary | binary | ternary | broadcast), so a compiled loop
// body walked R + 1 EXTRA graph nodes per slice at every replay.  On row 10
// (DeepSeek-V2-Lite decode) that was 103 of the MoE layer body's non-fusable
// nodes -- 12 dynamic_slice and 11 dynamic_update_slice, ranks 2..5, replayed
// 26 times per token -- for arithmetic whose answer is zero.
//
// So: keep only the axes that need a runtime start (the ones whose operand is
// not a compile-time constant) plus any whose CLAMPED constant is non-zero,
// and resolve the rest here.  With exactly one such axis the start is passed
// as the rank-0 clamped index itself (`normalize_dynamic_slice_inputs`
// accepts a zero- or one-dimensional start), which is zero extra nodes.
//
// Bit-exact by construction: the clamp a constant axis gets here is the same
// `clip(index_as_int32(c), 0, dim - size)` the handler applies to it,
// computed on the same value, and an omitted axis starts at 0 -- which is
// what clamping a zero constant yields for every non-negative bound.  A wide
// constant saturates on both sides (it used to WRAP on both: a uint32 2^31
// start read as negative and clamped to 0).
//
// Layout: `[nstart, (axis, is_const, value) x nstart]`.  `is_const` axes
// carry their resolved start; the others read operand `first + axis` and
// clip it against that axis's bound.  `nstart >= 1` always -- an all-zero
// plan keeps one constant-zero axis rather than inventing an empty-start
// spelling MLX would have to validate.
//
// Returns how many per-axis starts the plan resolved away, for the frame's
// `ds plan:` tally.
int64_t AppendStartPlan(mlir::Operation* op, size_t first,
                        const std::vector<int64_t>& bounds,
                        std::vector<int64_t>* attrs) {
  std::vector<std::array<int64_t, 3>> plan;
  for (size_t i = 0; i < bounds.size(); i++) {
    std::optional<int64_t> c =
        SplatInt(op->getOperand(first + i).getDefiningOp());
    if (!c.has_value()) {
      plan.push_back({static_cast<int64_t>(i), 0, 0});
      continue;
    }
    // Clamped as the value it is (SplatInt zero-extends an unsigned one), as
    // the handler's `index_as_int32` saturation then clip does at run time:
    // a uint32 2^31 starts at the bound, not -- wrapped -- at 0.
    int64_t v = std::min<int64_t>(std::max<int64_t>(*c, 0), bounds[i]);
    if (v != 0) plan.push_back({static_cast<int64_t>(i), 1, v});
  }
  if (plan.empty()) plan.push_back({0, 1, 0});
  attrs->push_back(static_cast<int64_t>(plan.size()));
  for (const std::array<int64_t, 3>& e : plan) {
    attrs->push_back(e[0]);
    attrs->push_back(e[1]);
    attrs->push_back(e[2]);
  }
  return static_cast<int64_t>(bounds.size()) -
         static_cast<int64_t>(plan.size());
}

// tape.py `_lower_dynamic_slice`.  XLA CLAMPS the start indices so the window
// stays inside the operand; MLX's own slice clamps nothing, so the bounds are
// shape arithmetic resolved here and the handler builds the clip from them.
// Getting this wrong is silent wrongness rather than a crash, which is why
// the differential suite tests out-of-range indices in both directions.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerDynamicSlice(
    mlir::Operation* op) {
  auto ds = mlir::dyn_cast<mlir::stablehlo::DynamicSliceOp>(op);
  if (!ds) return Decline("stablehlo.dynamic_slice in an unexpected form");
  if (op->getNumOperands() < 1)
    return Decline("stablehlo.dynamic_slice without an operand");
  std::vector<int64_t> sizes(ds.getSliceSizes().begin(),
                             ds.getSliceSizes().end());
  ASSIGN_OR_RETURN(std::vector<int64_t> src, Dims(op->getOperand(0)));
  if (op->getNumOperands() - 1 != sizes.size())
    return Decline("dynamic_slice index arity mismatch");
  if (src.size() != sizes.size())
    return Decline("dynamic_slice slice_sizes rank");
  std::vector<int64_t> bounds(sizes.size());
  for (size_t i = 0; i < sizes.size(); i++) bounds[i] = src[i] - sizes[i];
  std::vector<int64_t> attrs{static_cast<int64_t>(sizes.size())};
  attrs.insert(attrs.end(), bounds.begin(), bounds.end());
  attrs.insert(attrs.end(), sizes.begin(), sizes.end());
  plan_axes_dropped_ += AppendStartPlan(op, 1, bounds, &attrs);
  plan_ops_++;
  return attrs;
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerDynamicUpdateSlice(
    mlir::Operation* op) {
  if (op->getNumOperands() < 2)
    return Decline("stablehlo.dynamic_update_slice without an update");
  ASSIGN_OR_RETURN(std::vector<int64_t> sizes, Dims(op->getOperand(1)));
  ASSIGN_OR_RETURN(std::vector<int64_t> src, Dims(op->getOperand(0)));
  if (op->getNumOperands() - 2 != sizes.size())
    return Decline("dynamic_update_slice index arity mismatch");
  if (src.size() != sizes.size())
    return Decline("dynamic_update_slice operand ranks disagree");
  std::vector<int64_t> bounds(sizes.size());
  for (size_t i = 0; i < sizes.size(); i++) bounds[i] = src[i] - sizes[i];
  std::vector<int64_t> attrs{static_cast<int64_t>(sizes.size())};
  attrs.insert(attrs.end(), bounds.begin(), bounds.end());
  plan_axes_dropped_ += AppendStartPlan(op, 2, bounds, &attrs);
  plan_ops_++;
  return attrs;
}

// The tape's dtype code for an element-type NAME.  The dtype table is the
// runtime's, keyed by the names src/metaljax/tape.py gated on, so a handler
// that needs the code of a type no VALUE has (popcnt's unsigned twin) asks
// for it the same way tape.py's `_dtype_code` did.
std::optional<int> CodeForName(absl::string_view name) {
  static const auto* codes = [] {
    auto* m = new absl::flat_hash_map<std::string, int>();
    for (const std::pair<std::string, int>& kv : dtype_codes()) m->emplace(kv);
    return m;
  }();
  auto it = codes->find(std::string(name));
  if (it == codes->end()) return std::nullopt;
  return it->second;
}

// ops/elementwise.py `_static_splat_int`: the value of an integer SSA value
// that is statically a splat constant, possibly broadcast or reshaped to the
// operand's shape.  A shift amount almost always is one, and knowing it lets
// the guard emit one arm instead of a compare and a select.
std::optional<int64_t> StaticSplatInt(mlir::Value v) {
  while (mlir::Operation* def = v.getDefiningOp()) {
    const llvm::StringRef n = def->getName().getStringRef();
    if (n == "stablehlo.broadcast_in_dim" || n == "stablehlo.reshape" ||
        n == "stablehlo.broadcast") {
      if (def->getNumOperands() < 1) return std::nullopt;
      v = def->getOperand(0);
      continue;
    }
    auto cst = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(def);
    if (!cst) return std::nullopt;
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(def->getResult(0).getType());
    if (!t) return std::nullopt;
    std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
    if (!dt.has_value() || !is_int(*dt)) return std::nullopt;
    auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
    // A splat's value, or a rank-0 constant's: a real multi-valued constant
    // has no single amount, which is the Python's `return None` there.
    if (!dense || dense.getNumElements() < 1) return std::nullopt;
    if (!dense.isSplat() && t.getRank() != 0) return std::nullopt;
    auto it = mlir::dyn_cast<mlir::IntegerType>(t.getElementType());
    if (!it || it.getWidth() > 64) return std::nullopt;
    const llvm::APInt a = *dense.getValues<llvm::APInt>().begin();
    if (it.isUnsigned()) return static_cast<int64_t>(a.getZExtValue());
    return a.getSExtValue();
  }
  return std::nullopt;
}

// tape.py `_lower_shift`.  XLA defines a shift by >= the operand's bit width
// as 0 (logical/left) or the top-bit fill (arithmetic), comparing the amount
// UNSIGNED -- a negative amount saturates too; Metal's shifts are mod-width.
// The entry carries [static?, amount, bits]: whether the amount is a
// compile-time splat (a pure IR question, answered once here; an
// out-of-range one is carried as `bits` itself), and the operand's LOGICAL
// width, which for the emulated i2/ui2/i4/ui4 is not their 8-bit storage's.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerShift(
    mlir::Operation* op) {
  if (op->getNumOperands() != 2) return Decline("a shift without an amount");
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto it = t ? mlir::dyn_cast<mlir::IntegerType>(t.getElementType())
              : mlir::IntegerType();
  // StableHLO's verifier admits 2..64-bit integers only (no i1).
  if (!it || it.getWidth() < 2 || it.getWidth() > 64)
    return Decline("a shift on a non-integer operand");
  const int64_t bits = it.getWidth();
  std::optional<int64_t> c = StaticSplatInt(op->getOperand(1));
  if (!c.has_value()) return std::vector<int64_t>{0, 0, bits};
  // A negative value is a signed type's (or a u64's past 2^63): unsigned, it
  // is at least 2^(bits-1) >= bits.
  const bool over = *c < 0 || *c >= bits;
  return std::vector<int64_t>{1, over ? bits : *c, bits};
}

// tape.py `_lower_bitcast_convert`.  Which arm runs is a static property of
// the two LOGICAL element widths: the byte-multiple arm is a view, the
// sub-byte one (an i4/ui4, i2/ui2 or f4/f6 end) packs or unpacks.
//
// A bitcast reads BITS, so the value it reads has to BE the logical bit
// pattern.  The integer grids hold theirs (whole nibbles or 2-bit crumbs,
// sign-extended in the storage).  The narrow FLOAT grids (f8*, f6*, f4E2M1FN)
// hold VALUES in a wider float, so an end of that type bitcasts its CODES:
// `enc` / `dec` name the kind whose value is encoded ahead of this core (the
// operand) or decoded after it (the result), the core then runs exactly as
// for a ui8 (or a 4/6-bit unsigned field), and `LowerNarrowBitcast` emits
// the codec entries around it.  Which narrow-float bitcasts reach here is
// jax's shape rule plus what XLA:CPU compiles, measured on 0.12: every f8 to
// and from every 8/16/32-bit type, i4/ui4/f4 (x2) and i2/ui2 (x4); f4 to and
// from i4/ui4/f4, i2/ui2 (x2) and, packed two per byte, the 8-bit types; f6
// to f6 only.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerBitcastConvert(
    mlir::Operation* op, int* enc, int* dec) {
  *enc = -1;
  *dec = -1;
  ASSIGN_OR_RETURN(int code, DtypeCode(op->getResult(0)));
  auto src_t =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto dst_t =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!src_t || !dst_t) return Decline("bitcast_convert on a non-tensor");
  std::optional<mx::Dtype> src = MxDtypeOf(src_t.getElementType());
  std::optional<mx::Dtype> dst = MxDtypeOf(dst_t.getElementType());
  if (!src.has_value() || !dst.has_value())
    return Decline("bitcast_convert element type");
  int64_t ib = 8 * static_cast<int64_t>(src->size());
  int64_t ob = 8 * static_cast<int64_t>(dst->size());
  // `CheckValue` has already run on both, so both names exist.
  const std::string in_name = *ElementName(op->getOperand(0));
  const std::string out_name = *ElementName(op->getResult(0));
  for (const std::string* n : {&in_name, &out_name}) {
    const int kind = EmulatedKindOfName(*n);
    if (kind < 0) continue;
    const bool is_in = n == &in_name;
    (is_in ? ib : ob) = EmulatedBits(kind);
    if (EmulatedIsFloat(kind)) (is_in ? *enc : *dec) = kind;
  }
  // A decoded result's core hands back CODES, in the uint8 the decode reads.
  if (*dec >= 0) {
    std::optional<int> u8 = CodeForName("ui8");
    if (!u8.has_value()) return Decline("bitcast_convert: no ui8 dtype");
    code = *u8;
  }
  if (ib >= 8 && ob >= 8) {
    int64_t kind = 0;
    if (ob < ib) kind = 1;
    else if (ob > ib) kind = 2;
    return std::vector<int64_t>{code, kind};
  }
  // A sub-byte end. XLA packs 8 / bits values per byte along the minor-most
  // dimension, lowest bits first, and a width-changing bitcast adds (or
  // removes) exactly that trailing ratio dim -- so a row-major flatten makes
  // the packed byte stream contiguous and the whole thing is one linear
  // reinterpretation. The result element type does the un-packing arithmetic
  // through the entry's `regrid` (`_from_nibbles` IS `quantize_emulated`), or,
  // for a float grid, through the decode after this core.
  // Two sub-byte ends of DIFFERENT widths repack fields into fields, the
  // same way: a 4-bit field splits into two 2-bit ones, lowest first, and
  // back.  XLA:CPU compiles every such pair of i4/ui4/f4 with i2/ui2 (jax
  // 0.12; f4 code 1 is the i2 pair [1, 0], code 2 is [-2, 0]).  A width
  // that does not divide the other's, or a byte, declines: f6 does not pack
  // into bytes (jax's shape rule refuses it before XLA sees one) and f6 ->
  // i2, which the shape rule allows, crashes XLA:CPU's compiler (a
  // segfault, rc 139: ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/
  // round3/cpu_f6_pairs.log).
  const int64_t bits = std::min(ib, ob);
  if (ib != ob && (8 % bits != 0 || std::max(ib, ob) % bits != 0 ||
                   (std::max(ib, ob) < 8 && 8 % std::max(ib, ob) != 0)))
    return Decline(absl::StrCat("bitcast_convert between ", in_name, " and ",
                                out_name));
  ASSIGN_OR_RETURN(std::vector<int64_t> out_shape, Dims(op->getResult(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> in_shape, Dims(op->getOperand(0)));
  int64_t kind;
  if (Product(in_shape) == 0) kind = 6;         // zeros of the result type
  else if (ib == ob) kind = 3;                  // reinterpret in place
  else if (ib < 8 && ob < 8) kind = 7;          // repack fields into fields
  else if (ib < 8) kind = 4;                    // pack fields into bytes
  else kind = 5;                                // unpack each byte
  std::vector<int64_t> attrs{code, kind,
                             static_cast<int64_t>(out_shape.size())};
  attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());
  attrs.push_back(bits);
  if (kind == 7) {
    attrs.push_back(ib);
    attrs.push_back(ob);
  }
  return attrs;
}

// The narrow float codec's table in THIS frame: the plugin's own encode or
// decode table (metal_dtypes.h -- the ones the host transfers and the
// constant decoder read), as a payload constant emitted on first use and
// shared by every bitcast of the frame.  E8M0's encode has none (arithmetic
// on its float32 bits); its decode table holds float32 bits, every other
// grid's float16 bits.
int Lowering::NarrowCodecTable(int kind, bool encode) {
  const int key = 2 * kind + (encode ? 1 : 0);
  auto hit = narrow_table_slots_.find(key);
  if (hit != narrow_table_slots_.end()) return hit->second;
  // -1 when the kind has no such table (not a float grid, or E8M0's encode,
  // which mode 1 does by arithmetic); the callers decline on it.
  if (encode ? EmulatedEncodeHalfTable(kind) == nullptr
             : EmulatedDecodeTable(kind) == nullptr)
    return -1;
  std::optional<mx::array> table;
  if (encode) {
    const std::vector<uint8_t>& t = *EmulatedEncodeHalfTable(kind);
    table = OwnedArray(reinterpret_cast<const char*>(t.data()), t.size(),
                       mx::Shape{static_cast<mx::ShapeElem>(t.size())},
                       mx::uint8);
  } else if (kind == EmulatedKindOfPrimitive(xla::F8E8M0FNU)) {
    const std::vector<uint32_t>& t = *EmulatedDecodeTable(kind);
    table = OwnedArray(reinterpret_cast<const char*>(t.data()),
                       t.size() * sizeof(uint32_t),
                       mx::Shape{static_cast<mx::ShapeElem>(t.size())},
                       mx::uint32);
  } else {
    const std::vector<uint32_t>& t = *EmulatedDecodeTable(kind);
    const std::vector<uint16_t> h(t.begin(), t.end());
    table = OwnedArray(reinterpret_cast<const char*>(h.data()),
                       h.size() * sizeof(uint16_t),
                       mx::Shape{static_cast<mx::ShapeElem>(h.size())},
                       mx::uint16);
  }
  const int slot = nslots_++;
  const_view_.insert(slot);
  const_payloads_.emplace(slot, *table);
  const int64_t bytes = static_cast<int64_t>(table->nbytes());
  Emit(kConstant, {}, {slot}, {}, std::move(table), bytes);
  narrow_table_slots_.emplace(key, slot);
  return slot;
}

// A bitcast_convert with a narrow FLOAT end: [encode] -> core -> [decode].
// The core is the plain bitcast `LowerBitcastConvert` described, over CODES
// (uint8); the codec entries move between those and the storage values
// through the plugin's one pair of tables, so a device-side bitcast reads
// exactly the byte a host transfer of the same buffer would write, and
// writes a value that transfers back as exactly the byte it was given.
// Nothing here computes in the narrow type's arithmetic, and no other
// dtype's bitcast reaches this function.
absl::Status Lowering::LowerNarrowBitcast(mlir::Operation* op,
                                          std::vector<int64_t> core, int enc,
                                          int dec) {
  ASSIGN_OR_RETURN(int codec_op, Opcode("metaljax.narrow_codec"));
  ASSIGN_OR_RETURN(int bitcast_op, Opcode("stablehlo.bitcast_convert"));
  ASSIGN_OR_RETURN(int cur, Slot(op->getOperand(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> in_shape, Dims(op->getOperand(0)));
  std::optional<int> u8 = CodeForName("ui8");
  if (!u8.has_value()) return Decline("bitcast_convert: no ui8 dtype");
  // Whether the core's operand is uint8 storage already: a ui8, or codes.
  bool cur_u8 = ElementName(op->getOperand(0)) == std::string("ui8");
  if (enc >= 0) {
    const bool wide = enc == EmulatedKindOfPrimitive(xla::F8E8M0FNU);
    std::vector<int> ins{cur};
    if (!wide) {
      const int table = NarrowCodecTable(enc, /*encode=*/true);
      if (table < 0) return Decline("bitcast_convert: no encode table");
      ins.push_back(table);
    }
    const int s = nslots_++;
    Emit(codec_op, std::move(ins), {s}, {wide ? 1 : 0, *u8}, std::nullopt,
         Product(in_shape));
    cur = s;
    cur_u8 = true;
  }
  const mlir::Value result = op->getResult(0);
  if (dec < 0) {
    const int out = Bind(result);
    Emit(bitcast_op, {cur}, {out}, std::move(core), std::nullopt,
         ResultBytes(op), {}, {}, {},
         RegridOf(op, "stablehlo.bitcast_convert"));
    return absl::OkStatus();
  }
  // Decoding: the core's codes -- unless the operand already IS them (a ui8,
  // or an encoded f8, read as an f8 of the same shape: the core would be a
  // same-dtype view, i.e. nothing).
  ASSIGN_OR_RETURN(std::vector<int64_t> out_shape, Dims(result));
  int codes = cur;
  if (!(cur_u8 && core.size() == 2 && core[1] == 0)) {
    codes = nslots_++;
    Emit(bitcast_op, {cur}, {codes}, std::move(core), std::nullopt,
         Product(out_shape));
  }
  ASSIGN_OR_RETURN(int out_code, DtypeCode(result));
  const int table = NarrowCodecTable(dec, /*encode=*/false);
  if (table < 0) return Decline("bitcast_convert: no decode table");
  const int out = Bind(result);
  Emit(codec_op, {codes, table}, {out}, {2, out_code}, std::nullopt,
       ResultBytes(op));
  return absl::OkStatus();
}

// ops/reduction.py `_select_and_scatter`: max/min-pool backward.  Both regions
// are read STRUCTURALLY -- a compare, then an add/or/and -- exactly as the
// Python handler reads them, so the entry carries no sub-Program and a body
// outside those two shapes declines naming what it found.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerSelectAndScatter(
    mlir::Operation* op) {
  auto ss = mlir::dyn_cast<mlir::stablehlo::SelectAndScatterOp>(op);
  if (!ss) return Decline("stablehlo.select_and_scatter in an unexpected form");
  if (op->getNumOperands() != 3 || op->getNumResults() != 1)
    return Decline("select_and_scatter arity");
  ASSIGN_OR_RETURN(std::vector<int64_t> src, Dims(op->getOperand(0)));
  const int64_t rank = static_cast<int64_t>(src.size());
  const std::vector<int64_t> ones(static_cast<size_t>(rank), 1);
  std::vector<int64_t> wd = OptI64List(op, "window_dimensions", ones);
  std::vector<int64_t> strides = OptI64List(op, "window_strides", ones);
  std::vector<int64_t> lo(static_cast<size_t>(rank), 0);
  std::vector<int64_t> hi(static_cast<size_t>(rank), 0);
  if (auto pa = op->getAttrOfType<mlir::DenseIntElementsAttr>("padding")) {
    std::vector<int64_t> flat;
    for (const llvm::APInt& v : pa.getValues<llvm::APInt>())
      flat.push_back(v.getSExtValue());
    if (static_cast<int64_t>(flat.size()) != 2 * rank)
      return Decline("select_and_scatter padding rank");
    for (int64_t i = 0; i < rank; i++) {
      lo[static_cast<size_t>(i)] = flat[2 * i];
      hi[static_cast<size_t>(i)] = flat[2 * i + 1];
    }
  }
  if (static_cast<int64_t>(wd.size()) != rank ||
      static_cast<int64_t>(strides.size()) != rank)
    return Decline("select_and_scatter attribute rank");
  for (int64_t i = 0; i < rank; i++) {
    if (wd[static_cast<size_t>(i)] < 1 || strides[static_cast<size_t>(i)] < 1)
      return Decline("select_and_scatter window or stride");
    // mx::pad has no negative widths, and the Python handler passes the
    // padding to it unchecked, so a cropping window declines on both.
    if (lo[static_cast<size_t>(i)] < 0 || hi[static_cast<size_t>(i)] < 0)
      return Decline("select_and_scatter negative padding");
  }

  auto ops_of = [](mlir::Region& r, std::vector<mlir::Operation*>* out) {
    if (r.getBlocks().size() != 1) return false;
    for (mlir::Operation& o : r.front()) out->push_back(&o);
    return true;
  };
  std::vector<mlir::Operation*> sel, sct;
  if (!ops_of(ss.getSelect(), &sel) || !ops_of(ss.getScatter(), &sct))
    return Decline("a select_and_scatter with a multi-block region");
  // Neither body is run: the select is read for a direction and the scatter
  // for its combiner, so each must BE what it is read as -- the scatter one
  // binary op over both arguments (`BinaryBodyOp`), the select one compare
  // of (selected, candidate) in that order, returned -- with jax's identity
  // aliases looked through (under `jax.set_mesh` the scatter body's sum is
  // wrapped in `sdy.sharding_constraint`).
  mlir::Operation* comb_op = BinaryBodyOp(ss.getScatter().front());
  const absl::string_view comb_name =
      comb_op != nullptr ? View(comb_op->getName().getStringRef()) : "";
  int64_t comb;
  if (comb_name == "stablehlo.add") comb = 0;
  else if (comb_name == "stablehlo.or") comb = 1;
  else if (comb_name == "stablehlo.and") comb = 2;
  else comb = -1;
  mlir::stablehlo::CompareOp cmp;
  {
    mlir::Block& sb = ss.getSelect().front();
    mlir::Operation* ret = sb.empty() ? nullptr : &sb.back();
    if (ret != nullptr && ret->getNumOperands() == 1 &&
        sb.getNumArguments() == 2) {
      auto c = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
          PeelAliases(ret->getOperand(0)).getDefiningOp());
      if (c && c->getBlock() == &sb &&
          PeelAliases(c.getLhs()) == sb.getArgument(0) &&
          PeelAliases(c.getRhs()) == sb.getArgument(1))
        cmp = c;
    }
  }
  if (!cmp || comb < 0) {
    std::string got;
    for (mlir::Operation* o : sel) absl::StrAppend(&got, " ", View(
        o->getName().getStringRef()));
    absl::StrAppend(&got, " /");
    for (mlir::Operation* o : sct) absl::StrAppend(&got, " ", View(
        o->getName().getStringRef()));
    return Decline(absl::StrCat("select_and_scatter bodies", got));
  }
  // The select is read for a direction and run as an IEEE max/min: only the
  // plain order is that (jax's select is `ge`/`le`, FLOAT).
  if (CompareOrderOf(cmp) != CompareOrder::kPlain)
    return Decline(
        absl::StrCat("select_and_scatter: ", CompareTypeSpelling(cmp)));
  // XLA keeps the selected element while `select(selected, candidate)`
  // holds, so `ge` keeps the FIRST maximum of a window -- which is what the
  // entry computes -- and a strict `gt` moves to the LAST one on a tie.
  // jax's select is `ge` or `le`; a strict one declines by name.
  const auto dir = cmp.getComparisonDirection();
  bool is_max;
  if (dir == mlir::stablehlo::ComparisonDirection::GE) {
    is_max = true;
  } else if (dir == mlir::stablehlo::ComparisonDirection::LE) {
    is_max = false;
  } else {
    return Decline(absl::StrCat(
        "select_and_scatter compare ",
        mlir::stablehlo::stringifyComparisonDirection(dir).str()));
  }

  auto push = [](std::vector<int64_t>* out, const std::vector<int64_t>& v) {
    out->push_back(static_cast<int64_t>(v.size()));
    out->insert(out->end(), v.begin(), v.end());
  };
  std::vector<int64_t> attrs{rank};
  push(&attrs, wd);
  push(&attrs, strides);
  push(&attrs, lo);
  push(&attrs, hi);
  attrs.push_back(is_max ? 1 : 0);
  attrs.push_back(comb);
  // The window strategy (`WindowOpDecision`): 1 / 2 the select folded over
  // the window's offsets sequentially / one dimension at a time, 0 the
  // windows materialized for an argmax -- in slabs
  // along `dim` of `rows` output indices when they would exceed the budget
  // (-1, 0: in one piece).
  std::optional<WindowDecision> dec = WindowOpDecision(op);
  if (!dec.has_value())
    return Decline("select_and_scatter in an unexpected form");
  attrs.push_back(dec->fold);
  attrs.push_back(dec->slabs.count > 1 ? dec->slabs.dim : -1);
  attrs.push_back(dec->slabs.count > 1 ? dec->slabs.rows : 0);
  return attrs;
}

// tape.py `_lower_reverse`: one descending take per reversed dim.  A dim of
// extent 0 or 1 is skipped (mx::take chokes on empties), and both the dims
// and their extents are static.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerReverse(
    mlir::Operation* op) {
  auto rev = mlir::dyn_cast<mlir::stablehlo::ReverseOp>(op);
  if (!rev) return Decline("stablehlo.reverse in an unexpected form");
  ASSIGN_OR_RETURN(std::vector<int64_t> shape, Dims(op->getOperand(0)));
  std::vector<int64_t> attrs{0};
  int64_t n = 0;
  for (int64_t d : rev.getDimensions()) {
    if (d < 0 || d >= static_cast<int64_t>(shape.size()))
      return Decline("reverse dimension out of range");
    if (shape[static_cast<size_t>(d)] <= 1) continue;
    attrs.push_back(d);
    attrs.push_back(shape[static_cast<size_t>(d)]);
    n++;
  }
  attrs[0] = n;
  return attrs;
}

// tape.py `_lower_popcnt`: ops/elementwise's `_as_unsigned` then SWAR, whose
// width is the operand's.  Both choices are dtype questions the element type
// answers statically, so the tape carries the answers and the C++ handler
// carries the arithmetic.
// `chlo.cosh` / `chlo.sinh` / `chlo.acos` / `chlo.asin` composites (jaxlib's
// serializer wraps those CHLO ops, ChloPreserveHighLevelOps) as ONE op, not
// their decomposition.  Since XLA 97b8433b XLA:CPU compiles them so too
// (cpu_client.cc passes getCpuChloToHighLevelMhloOptions(): direct mhlo.cosh
// / sinh / acos / asin for every non-f64 real type, through libm's coshf
// etc.), where at d8679698 it ran the CHLO decompositions -- the same
// formulas this plugin inlined.  Measured (port notes probes/trig_*.txt):
// XLA:CPU's f32 cosh / sinh moved by up to 24 ULP (92 % of points, cosh
// bias -9.8 ULP), and the decomposition stayed 25 ULP from the new CPU; acos
// / asin moved by 2.  So f32 / f16 / bf16 operands take MLX's cosh / sinh /
// arccos / arcsin (metal::precise::*), the halves computed in f32 and
// rounded once as XLA:CPU does; f64 (declined anyway) and complex keep the
// decomposition, as XLA:CPU does (ElementaryFunctionExpander).
absl::StatusOr<bool> Lowering::LowerDirectComposite(mlir::Operation* op) {
  auto nm = op->getAttrOfType<mlir::StringAttr>("name");
  if (!nm || op->getNumOperands() != 1 || op->getNumResults() != 1)
    return false;
  const llvm::StringRef n = nm.getValue();
  const char* pseudo = n == "chlo.cosh"   ? "metaljax.cosh"
                       : n == "chlo.sinh" ? "metaljax.sinh"
                       : n == "chlo.acos" ? "metaljax.acos"
                       : n == "chlo.asin" ? "metaljax.asin"
                                          : nullptr;
  if (pseudo == nullptr) return false;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!t || op->getOperand(0).getType() != op->getResult(0).getType())
    return false;
  std::optional<std::string> el = TapeElementName(t.getElementType());
  if (!el.has_value() || (*el != "f32" && *el != "f16" && *el != "bf16"))
    return false;
  ASSIGN_OR_RETURN(int opcode, Opcode(pseudo));
  ASSIGN_OR_RETURN(int in, Slot(op->getOperand(0)));
  std::vector<int> outs{Bind(op->getResult(0))};
  Emit(opcode, {in}, outs, {}, std::nullopt, ResultBytes(op));
  return true;
}

// stablehlo.fma (StableHLO 1.24): one rounding in the result type.
//   * f32: XLA:CPU's answer (math.fma -> llvm.fma; fusion_emitter.cc
//     CheckSupportedCpuFmaOps admits only F32 / F64);
//   * f16: XLA:CPU REFUSES it ("Fma is not supported for element type f16 on
//     CPU"); the GPU has a native half fma, so metal answers it -- beyond CPU,
//     held to jax._src.lax_reference.fma -- when the kernel is proven to round
//     once in half (prove_fma_kernel's f16_upcast / f16_midpoint cases);
//   * bf16: declined.  Neither backend has a bf16 fma, an f32 fma rounded to
//     bf16 rounds twice (jax's bf16_midpoint (1.5, 1 + 2^-7, -2^-24): 1.5078125
//     once, 1.515625 through f32), and XLA:CPU refuses it too.  jax's own
//     lax.fmuladd (every polynomial) never asks: for bf16 / f16 it converts to
//     f32 and fmas there (lax.py _fmuladd_lower, native_dtypes f32 / f64), so
//     only an explicit lax.fma on bf16 operands meets this decline;
//   * narrow grids, f64 and complex: declined (XLA:CPU refuses all of them).
// The attribute is the FmaMode (runtime/program.h):
//   * METALJAX_FMA=unfused (`FmaPolicyUnfused`): a * b + c, two roundings,
//     on every path and every float type (an msl_scan loop declines to the
//     compiled path);
//   * otherwise exact.  f32 takes MLX's fused primitive (kFmaMlx) when all
//     three hold: the vendored MLX has one (METALJAX_MLX_HAS_FMA, derived
//     from MLX's MLX_HAS_FMA in program.h), METALJAX_FMA is not `kernel`
//     (`FmaPolicyKernel`, the run-time A/B switch), and `prove_mlx_fma`
//     proves it at first use -- any shape, static or dynamic.  Otherwise
//     (and always for f16) the plugin's one-op kernel (kFmaKernel), proven
//     here per dtype, which needs a static shape under 2^31 elements -- a
//     decline naming the switch if it cannot be proven, and
//     RESOURCE_EXHAUSTED (not a decline) if either proof ran out of memory.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerFma(mlir::Operation* op) {
  if (op->getNumOperands() != 3 || op->getNumResults() != 1)
    return Decline("fma arity");
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!t) return Decline("fma on a non-tensor");
  std::optional<std::string> el = TapeElementName(t.getElementType());
  if (!el.has_value() || (*el != "f32" && *el != "f16" && *el != "bf16"))
    return Decline(absl::StrCat("fma on ", el.value_or("this element type")));
  for (mlir::Value v : op->getOperands())
    if (v.getType() != op->getResult(0).getType())
      return Decline("fma operands of differing types");
  if (FmaPolicyUnfused()) return std::vector<int64_t>{kFmaUnfused};
  if (*el == "bf16")
    return Decline(
        "fma on bf16: no single-rounding bf16 fma exists on this GPU (an f32 "
        "fma rounded to bf16 rounds twice) and XLA:CPU refuses it too; "
        "lax.fmuladd computes bf16 through f32, METALJAX_FMA=unfused computes "
        "a * b + c in bf16");
#if defined(METALJAX_MLX_HAS_FMA) && METALJAX_MLX_HAS_FMA
  // f32: MLX's fusing primitive, proven at first use (`prove_mlx_fma`:
  // standalone and inside an mx::compile graph).  Unproven: the kernel
  // below, with its own proof -- speed, never a value.
  if (*el == "f32" && !FmaPolicyKernel()) {
    const FmaProof mlx_proof = prove_mlx_fma(mx::float32);
    if (mlx_proof == FmaProof::kOom)
      return absl::ResourceExhaustedError(
          "metaljax-native: out of memory while proving MLX's fma");
    if (mlx_proof == FmaProof::kProven) return std::vector<int64_t>{kFmaMlx};
  }
#endif
  if (!t.hasStaticShape() || t.getNumElements() >= (int64_t{1} << 31))
    return Decline(
        "fma: the exact kernel needs a static shape under 2^31 elements "
        "(METALJAX_FMA=unfused computes a * b + c instead)");
  std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
  const FmaProof proof =
      dt.has_value() ? prove_fma_kernel(*dt) : FmaProof::kFailed;
  if (proof == FmaProof::kOom)
    return absl::ResourceExhaustedError(
        "metaljax-native: out of memory while building the fma kernel");
  if (proof != FmaProof::kProven)
    return Decline(absl::StrCat(
        "fma: no exact fused multiply-add for ", *el,
        " (the plugin's kernel would not build or did not round once; "
        "METALJAX_FMA=unfused computes a * b + c, two roundings)"));
  return std::vector<int64_t>{kFmaKernel};
}

absl::StatusOr<std::vector<int64_t>> Lowering::LowerPopcnt(
    mlir::Operation* op) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  if (!t) return Decline("popcnt on a non-tensor");
  std::optional<std::string> el = TapeElementName(t.getElementType());
  if (!el.has_value()) return Decline("popcnt element type");
  ASSIGN_OR_RETURN(int code, DtypeCode(op->getOperand(0)));
  std::string unsigned_name = *el;
  if (*el == "i8") unsigned_name = "ui8";
  else if (*el == "i16") unsigned_name = "ui16";
  else if (*el == "i32") unsigned_name = "ui32";
  else if (*el == "i64") unsigned_name = "ui64";
  else if (*el == "i1") unsigned_name = "ui8";
  else if (*el == "i4") unsigned_name = "ui4";
  else if (*el == "i2") unsigned_name = "ui2";
  if (unsigned_name.rfind("ui", 0) != 0)
    return Decline(absl::StrCat("popcnt/clz on ", *el));
  std::optional<int> ucode = CodeForName(unsigned_name);
  if (!ucode.has_value()) return Decline("popcnt unsigned dtype");
  // `_as_unsigned` VIEWS a signed operand (same bits) but CASTS a bool.
  const int64_t view = *el == "i1" ? 0 : (*el != unsigned_name ? 1 : 2);
  const bool wide = unsigned_name == "ui64";
  // The LOGICAL width: the handler cuts the sub-byte pair's (sign-extended)
  // 8-bit storage to it, and clz counts from it.
  int64_t bits = 32;
  if (unsigned_name == "ui8") bits = 8;
  else if (unsigned_name == "ui16") bits = 16;
  else if (unsigned_name == "ui64") bits = 64;
  else if (unsigned_name == "ui4") bits = 4;
  else if (unsigned_name == "ui2") bits = 2;
  // (Through jax 0.12.0.1 an int4 POPCNT was the exception: XLA widened it
  // to s8 before counting -- FloatNormalization(S4 -> S8), from which
  // FloatSupport exempted clz and the right shifts but not popcnt -- so
  // popcnt(int4(-1)) was 8, read -8, and this matched it.  XLA 97b8433b's
  // float_support.cc exempts kPopulationCount too: XLA:CPU now counts the
  // four logical bits (int4 -1 -> 4; first-contact cpu-int4-popcnt.txt), and
  // so does this.)
  // A bool widens to uint8, and the handler counts over mx::bool_'s byte.
  if (*el == "i1") bits = 8;
  return std::vector<int64_t>{*ucode, view, wide ? 1 : 0, bits, code};
}

// tape.py `_lower_fft`: ops/elementwise.py `_fft`, with its two workarounds
// intact.  Both are MLX bugs the Python handler documents -- a transform of an
// empty input is the typed empty result rather than an MLX error, and a unit
// LAST length on a real transform silently DROPS the transforms over the
// remaining axes, so that case is spelled out as the identity on the DC bin
// plus an ordinary complex transform over the leading axes.  The third
// workaround, the barrier before an EAGER transform (MLX's FFT kernels can
// read an input whose producing copy is still in flight), lives in the
// handler, where the `in_trace` flag it keys on is known.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerFft(mlir::Operation* op) {
  auto fft = mlir::dyn_cast<mlir::stablehlo::FftOp>(op);
  if (!fft) return Decline("stablehlo.fft in an unexpected form");
  ASSIGN_OR_RETURN(std::vector<int64_t> in_shape, Dims(op->getOperand(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> out_shape, Dims(op->getResult(0)));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  const int64_t rank = static_cast<int64_t>(in_shape.size());
  std::vector<int64_t> s(fft.getFftLength().begin(), fft.getFftLength().end());
  if (s.empty() || static_cast<int64_t>(s.size()) > rank)
    return Decline("fft length rank");
  std::vector<int64_t> axes;
  for (int64_t i = rank - static_cast<int64_t>(s.size()); i < rank; i++)
    axes.push_back(i);

  bool empty = Product(in_shape) == 0;
  for (int64_t d : s) empty = empty || d == 0;
  if (empty) {
    std::vector<int64_t> attrs{0, out_code,
                               static_cast<int64_t>(out_shape.size())};
    attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());
    return attrs;
  }

  int64_t code = 0;
  switch (fft.getFftType()) {
    case mlir::stablehlo::FftType::FFT: code = 0; break;
    case mlir::stablehlo::FftType::IFFT: code = 1; break;
    case mlir::stablehlo::FftType::RFFT: code = 2; break;
    case mlir::stablehlo::FftType::IRFFT: code = 3; break;
  }

  if (s.back() == 1 && (code == 2 || code == 3)) {
    // The unit-length rewrite: `1` for the real axis, the leading axes
    // transformed (or not, when there are none).
    std::vector<int64_t> lead_s(s.begin(), s.end() - 1);
    std::vector<int64_t> lead_axes(axes.begin(), axes.end() - 1);
    std::vector<int64_t> attrs{code == 3 ? 2 : 3, lead_axes.empty() ? 0 : 1,
                               static_cast<int64_t>(lead_s.size())};
    attrs.insert(attrs.end(), lead_s.begin(), lead_s.end());
    attrs.push_back(static_cast<int64_t>(lead_axes.size()));
    attrs.insert(attrs.end(), lead_axes.begin(), lead_axes.end());
    return attrs;
  }

  std::vector<int64_t> attrs{1, code, static_cast<int64_t>(s.size())};
  attrs.insert(attrs.end(), s.begin(), s.end());
  attrs.push_back(static_cast<int64_t>(axes.size()));
  attrs.insert(attrs.end(), axes.begin(), axes.end());
  return attrs;
}

// --------------------------------------------------------------------------
// gather / scatter (src/metaljax/tape.py `_index_plan` / `_lower_gather` /
// `_lower_scatter`)
// --------------------------------------------------------------------------
//
// Both StableHLO ops carry the same two index sources: the COMPONENTS of the
// start-index vector (one per mapped operand dim, clamped so the whole window
// fits -- XLA's rule, and MLX's own primitives clamp nothing: gather wraps a
// negative index like `take` and reads past the end otherwise, and scatter
// does no bounds checking at all, which for a write is memory corruption
// rather than a wrong number) and the implicit BATCHING coordinates, an iota
// along the index dim paired with the operand dim.

struct IndexEntry {
  int64_t kind;   // 0 index-vector component, 1 batching iota, 2 constant zero
  int64_t a;      // component number, or the iota's length
  int64_t b;      // clamp bound, or the iota's batch position
  int64_t axis;   // the operand dim this index array is keyed to
};

struct IndexPlan {
  std::vector<IndexEntry> entries;
  std::vector<int64_t> batch_shape;
  bool split = false;
  int64_t ivd = 0;
};

absl::StatusOr<IndexPlan> BuildIndexPlan(
    int64_t ivd, const std::vector<int64_t>& op_batching,
    const std::vector<int64_t>& idx_batching,
    const std::vector<int64_t>& idx_shape,
    const std::vector<int64_t>& op_shape, const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& smap, absl::string_view name) {
  const int64_t idx_rank = static_cast<int64_t>(idx_shape.size());
  // Python reaches a negative index_vector_dim through numpy-style negative
  // indexing rather than declining; StableHLO's verifier forbids one, and
  // guessing which end it meant is exactly the kind of thing that becomes a
  // wrong answer, so it is refused here.
  if (ivd < 0 || ivd > idx_rank)
    return Decline(absl::StrCat(name, " index_vector_dim out of range"));

  IndexPlan plan;
  plan.ivd = ivd;
  std::vector<int64_t> batch_dims_idx;
  for (int64_t i = 0; i < idx_rank; i++) {
    if (i == ivd) continue;
    batch_dims_idx.push_back(i);
    plan.batch_shape.push_back(idx_shape[static_cast<size_t>(i)]);
  }
  // index_vector_dim == rank means the whole array IS one component, which is
  // the shape ops/gather.py's `index_arrays` built too.
  plan.split = ivd != idx_rank;
  const int64_t k = plan.split ? idx_shape[static_cast<size_t>(ivd)] : 1;
  if (static_cast<int64_t>(smap.size()) != k)
    return Decline(absl::StrCat(name, " index map does not match the index "
                                      "vector"));

  const int64_t op_rank = static_cast<int64_t>(op_shape.size());
  for (size_t j = 0; j < smap.size(); j++) {
    const int64_t dim = smap[j];
    if (dim < 0 || dim >= op_rank)
      return Decline(absl::StrCat(name, " index map dim out of range"));
    const int64_t bound = std::max<int64_t>(
        op_shape[static_cast<size_t>(dim)] - sizes[static_cast<size_t>(dim)],
        0);
    plan.entries.push_back(
        IndexEntry{0, static_cast<int64_t>(j), bound, dim});
  }
  // `zip` stops at the shorter list, and so does this.
  const size_t nb = std::min(op_batching.size(), idx_batching.size());
  for (size_t i = 0; i < nb; i++) {
    const int64_t op_dim = op_batching[i], i_dim = idx_batching[i];
    int64_t pos = -1;
    for (size_t p = 0; p < batch_dims_idx.size(); p++)
      if (batch_dims_idx[p] == i_dim) pos = static_cast<int64_t>(p);
    if (pos < 0 || op_dim < 0 || op_dim >= op_rank)
      return Decline(absl::StrCat(name, " batching dims out of range"));
    plan.entries.push_back(
        IndexEntry{1, idx_shape[static_cast<size_t>(i_dim)], pos, op_dim});
  }
  absl::flat_hash_set<int64_t> axes;
  for (const IndexEntry& e : plan.entries) {
    if (!axes.insert(e.axis).second)
      return Decline(absl::StrCat(name, " indexes an operand dim twice"));
  }
  if (plan.entries.empty()) {
    // An op that maps NO index component and carries no batching dim: every
    // start index is 0, so the whole thing is a static read (or write) at the
    // origin.  Both primitives want at least one index array, so synthesize
    // the constant zero -- its clamp bound is 0, so there is nothing it could
    // ever be out of.
    if (op_shape.empty())
      return Decline(absl::StrCat(name, " on a rank-0 operand with no "
                                        "indices"));
    plan.entries.push_back(IndexEntry{2, 0, 0, 0});
  }
  return plan;
}

// tape.py `_index_attrs`: n, then n (kind, a, b, axis) quads.
void AppendIndexAttrs(const IndexPlan& plan, std::vector<int64_t>* out) {
  out->push_back(static_cast<int64_t>(plan.entries.size()));
  for (const IndexEntry& e : plan.entries) {
    out->push_back(e.kind);
    out->push_back(e.a);
    out->push_back(e.b);
    out->push_back(e.axis);
  }
}

// --------------------------------------------------------------------------
// is a scatter's start index provably in bounds?  (the cache-append fast path)
// --------------------------------------------------------------------------
//
// XLA DROPS an update whose start is out of bounds, and expressing a drop with
// primitives that cannot skip a write is what makes a SET expensive here (the
// dummy pad: three passes over the operand).  It is also, in the programs that
// pay the most for it, dead weight: a decode loop writes its KV cache at
// `end_index % cache_size`, which cannot be out of range.  So: a small
// interval analysis over the index expression, which either PROVES the drop
// can never fire -- and then the write is one `mx::slice_update` -- or gives
// up and lets the caller take the guarded arm.
//
// Only the shapes jax actually emits for an index are handled, and the
// analysis is sound at every one of them (a rule that cannot bound its
// operands returns "unknown", never a guess):
//
//   * `clamp(0, i, hi)` -- jax's `GatherScatterMode.CLIP`, which is what the
//     batching rule for `dynamic_update_slice` emits (slicing.py
//     `_clamp_scatter_indices`), so every vmapped cache write lands here;
//   * `select(i < 0, i + D, i)` over `i = remainder(n, D)` -- jnp's
//     Python-semantics modulo followed by negative-index normalization, which
//     is what an un-vmapped `.at[i % D]` write lands on.  The `select` rule is
//     the only one that needs the predicate: a plain interval union of the two
//     arms would give [-D+1, 2D-1] and prove nothing.
//   * constants, iota, and the arithmetic between them.

struct IntRange {
  int64_t lo = 0;
  int64_t hi = 0;
  bool known = false;
};

// Wide enough for any index arithmetic, narrow enough that sums cannot
// overflow int64 -- a range that leaves the band is simply unknown.
constexpr int64_t kRangeBound = int64_t{1} << 50;

IntRange UnknownRange() { return IntRange{}; }

IntRange MakeRange(int64_t lo, int64_t hi) {
  if (lo > hi || lo < -kRangeBound || hi > kRangeBound) return UnknownRange();
  return IntRange{lo, hi, true};
}

std::optional<mlir::IntegerType> IntElem(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) return std::nullopt;
  auto it = mlir::dyn_cast<mlir::IntegerType>(t.getElementType());
  if (!it) return std::nullopt;
  return it;
}

std::vector<int64_t> StaticShape(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t || !t.hasStaticShape()) return {};
  return std::vector<int64_t>(t.getShape().begin(), t.getShape().end());
}

// The min and max of a constant, over the whole array or over the sub-slice at
// `idx` along `axis` (`axis < 0` = the whole array).  A splat answers without
// walking anything; anything larger than a jax index table is refused rather
// than iterated.
IntRange ConstantRange(mlir::stablehlo::ConstantOp cst, int64_t axis,
                       int64_t idx) {
  auto dense = mlir::dyn_cast<mlir::DenseIntElementsAttr>(cst.getValue());
  if (!dense) return UnknownRange();
  auto it = mlir::dyn_cast<mlir::IntegerType>(dense.getElementType());
  // APInt's 64-bit accessors ASSERT on anything wider, and no index type is.
  if (!it || it.getWidth() > 64) return UnknownRange();
  const bool uns = it.isUnsigned();
  auto value_of = [&](const llvm::APInt& a) -> int64_t {
    return uns ? static_cast<int64_t>(a.getZExtValue()) : a.getSExtValue();
  };
  if (dense.isSplat()) {
    const int64_t v = value_of(dense.getSplatValue<llvm::APInt>());
    return MakeRange(v, v);
  }
  const std::vector<int64_t> shape = StaticShape(cst.getResult());
  int64_t numel = 1;
  for (int64_t d : shape) numel *= d;
  if (numel <= 0 || numel > 65536) return UnknownRange();
  // The stride of `axis` and the extent of everything under it, which is all
  // it takes to say whether a linear position sits at coordinate `idx`.
  int64_t stride = 1, extent = 1;
  if (axis >= 0) {
    if (axis >= static_cast<int64_t>(shape.size())) return UnknownRange();
    for (size_t i = static_cast<size_t>(axis) + 1; i < shape.size(); i++)
      stride *= shape[i];
    extent = shape[static_cast<size_t>(axis)];
    if (idx < 0 || idx >= extent) return UnknownRange();
  }
  int64_t lo = std::numeric_limits<int64_t>::max();
  int64_t hi = std::numeric_limits<int64_t>::min();
  int64_t pos = 0;
  bool any = false;
  for (const llvm::APInt& a : dense.getValues<llvm::APInt>()) {
    if (axis < 0 || (pos / stride) % extent == idx) {
      const int64_t v = value_of(a);
      lo = std::min(lo, v);
      hi = std::max(hi, v);
      any = true;
    }
    pos++;
  }
  if (!any) return UnknownRange();
  return MakeRange(lo, hi);
}

// A `func.call` frame: the lowering splices a callee into the caller's frame,
// so an index expression may run through jax's private helpers (`@remainder`,
// `@_where`) and the analysis follows them the same way -- a result is its
// callee's returned value, an argument is the call's operand.
using CallStack = std::vector<mlir::func::CallOp>;

mlir::func::FuncOp CalleeOf(mlir::func::CallOp call, mlir::ModuleOp module) {
  if (!module) return nullptr;
  return module.lookupSymbol<mlir::func::FuncOp>(call.getCallee());
}

// The module the walk resolves calls against, and one budget for the whole
// question: the two rules below recurse into each other and re-walk shared
// subtrees, so the node count -- not the depth -- is what has to be bounded.
struct RangeCtx {
  mlir::ModuleOp module;
  int budget = 4000;
};

IntRange RangeOfIndex(mlir::Value v, int64_t axis, int64_t idx, RangeCtx* ctx,
                      CallStack calls, int depth);

// Strip the reshapes that do not change a value's contents.
mlir::Value PeelIndexView(mlir::Value v) {
  for (int i = 0; i < 8; i++) {
    mlir::Operation* o = v.getDefiningOp();
    if (o == nullptr ||
        (!mlir::isa<mlir::stablehlo::BroadcastInDimOp>(o) &&
         !mlir::isa<mlir::stablehlo::ReshapeOp>(o)))
      break;
    v = o->getOperand(0);
  }
  return v;
}

// The `select` rule below needs `p` to be EXACTLY "x < 0", not merely to
// imply it: it reads the then-arm under `x < 0` and the else-arm under
// `x >= 0`, so a predicate that only implied negativity (`x < -5`, say) would
// leave the else-arm free to be negative and the conclusion would be wrong.
// Two questions, then, and both are answered structurally:
//
//   kEquals   `p` is true exactly where x < 0
//   kWeaker   `p` is true wherever x < 0 (it may be true elsewhere too)
//
// `and(a, b)` is the second one's reason for existing: jnp's Python-modulo
// predicate is `(r < 0) != (d < 0) and r != 0`, where the first conjunct IS
// `r < 0` (the divisor is positive, and its sign term is decided by the
// DIVISOR'S RANGE rather than by a folded constant -- jax's divide-by-zero
// guard leaves `d` computed) and the second is merely implied by it.
enum class NegSense { kEquals, kWeaker };

bool NegPredicate(mlir::Value p, mlir::Value x, NegSense sense, RangeCtx* ctx,
                  CallStack calls, int depth) {
  if (depth > 12 || ctx->budget <= 0) return false;
  ctx->budget--;
  mlir::Operation* d = p.getDefiningOp();
  if (d == nullptr) return false;
  if (mlir::isa<mlir::stablehlo::BroadcastInDimOp>(d) ||
      mlir::isa<mlir::stablehlo::ReshapeOp>(d))
    return NegPredicate(d->getOperand(0), x, sense, ctx, calls, depth + 1);
  if (auto conj = mlir::dyn_cast<mlir::stablehlo::AndOp>(d)) {
    auto et = IntElem(conj.getResult());
    if (!et || et->getWidth() != 1) return false;
    mlir::Value a = conj.getOperand(0), b = conj.getOperand(1);
    if (sense == NegSense::kWeaker)
      return NegPredicate(a, x, NegSense::kWeaker, ctx, calls, depth + 1) &&
             NegPredicate(b, x, NegSense::kWeaker, ctx, calls, depth + 1);
    // `a and b` is `x < 0` when one conjunct is and the other cannot narrow
    // it -- i.e. is already true wherever x < 0.
    for (int k = 0; k < 2; k++) {
      mlir::Value e = k == 0 ? a : b, o = k == 0 ? b : a;
      if (NegPredicate(e, x, NegSense::kEquals, ctx, calls, depth + 1) &&
          NegPredicate(o, x, NegSense::kWeaker, ctx, calls, depth + 1))
        return true;
    }
    return false;
  }
  auto cmp = mlir::dyn_cast<mlir::stablehlo::CompareOp>(d);
  if (!cmp) return false;
  const mlir::stablehlo::ComparisonDirection dir = cmp.getComparisonDirection();
  mlir::Value lhs = cmp.getOperand(0), rhs = cmp.getOperand(1);
  auto ei = IntElem(lhs);
  if (ei && ei->getWidth() == 1) {
    // `q != false` and `q == true` are `q`; their negations say nothing.
    for (int k = 0; k < 2; k++) {
      mlir::Value b = k == 0 ? lhs : rhs, c = k == 0 ? rhs : lhs;
      const IntRange rc = RangeOfIndex(c, -1, 0, ctx, calls, depth + 1);
      if (!rc.known || rc.lo != rc.hi) continue;
      const bool cv = rc.lo != 0;
      if ((dir == mlir::stablehlo::ComparisonDirection::NE && !cv) ||
          (dir == mlir::stablehlo::ComparisonDirection::EQ && cv))
        return NegPredicate(b, x, sense, ctx, calls, depth + 1);
    }
    return false;
  }
  // The comparison itself, against a bound that must be EXACTLY zero: an
  // inequality against anything else would answer a different question.
  const mlir::Value xp = PeelIndexView(x);
  auto is_zero = [&](mlir::Value v) {
    const IntRange r = RangeOfIndex(v, -1, 0, ctx, calls, depth + 1);
    return r.known && r.lo == 0 && r.hi == 0;
  };
  const bool x_left = PeelIndexView(lhs) == xp && is_zero(rhs);
  const bool x_right = PeelIndexView(rhs) == xp && is_zero(lhs);
  using CD = mlir::stablehlo::ComparisonDirection;
  if (x_left && dir == CD::LT) return true;              // x < 0
  if (x_right && dir == CD::GT) return true;             // 0 > x
  if (sense == NegSense::kEquals) return false;
  // Implied by x < 0, and possibly true elsewhere.
  if (x_left && (dir == CD::LE || dir == CD::NE)) return true;
  if (x_right && (dir == CD::GE || dir == CD::NE)) return true;
  // A term the ranges already decide to be TRUE narrows nothing.
  const IntRange rp = RangeOfIndex(p, -1, 0, ctx, calls, depth + 1);
  return rp.known && rp.lo == 1 && rp.hi == 1;
}

// The range of `v`, or of its sub-slice at coordinate `idx` along `axis`
// (`axis < 0` = the whole value).  Falling back to the whole value is always
// sound: a component's values are a subset of the array's.
IntRange RangeOfIndex(mlir::Value v, int64_t axis, int64_t idx, RangeCtx* ctx,
                      CallStack calls, int depth) {
  if (depth > 48 || ctx->budget <= 0) return UnknownRange();
  ctx->budget--;
  if (!IntElem(v).has_value()) return UnknownRange();
  const std::vector<int64_t> shape = StaticShape(v);
  if (axis >= 0 && (axis >= static_cast<int64_t>(shape.size()) ||
                    idx < 0 || idx >= shape[static_cast<size_t>(axis)]))
    return UnknownRange();

  auto whole = [&](mlir::Value x) {
    return RangeOfIndex(x, -1, 0, ctx, calls, depth + 1);
  };
  auto same = [&](mlir::Value x) {
    return RangeOfIndex(x, axis, idx, ctx, calls, depth + 1);
  };

  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
    // A callee's argument is the call's operand, in the frame that called it.
    if (calls.empty()) return UnknownRange();
    mlir::func::CallOp call = calls.back();
    mlir::func::FuncOp fn = CalleeOf(call, ctx->module);
    if (!fn || fn.getBody().getBlocks().size() != 1 ||
        arg.getOwner() != &fn.getBody().front() ||
        arg.getArgNumber() >= call->getNumOperands())
      return UnknownRange();
    CallStack up = calls;
    up.pop_back();
    return RangeOfIndex(call->getOperand(arg.getArgNumber()), axis, idx, ctx,
                        std::move(up), depth + 1);
  }
  mlir::Operation* d = v.getDefiningOp();
  if (d == nullptr) return UnknownRange();

  if (auto call = mlir::dyn_cast<mlir::func::CallOp>(d)) {
    mlir::func::FuncOp fn = CalleeOf(call, ctx->module);
    if (!fn || fn.getBody().getBlocks().size() != 1 || calls.size() > 8)
      return UnknownRange();
    mlir::Operation* term = fn.getBody().front().getTerminator();
    if (term == nullptr || !mlir::isa<mlir::func::ReturnOp>(term))
      return UnknownRange();
    const unsigned k = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (k >= term->getNumOperands()) return UnknownRange();
    CallStack down = calls;
    down.push_back(call);
    return RangeOfIndex(term->getOperand(k), axis, idx, ctx,
                        std::move(down), depth + 1);
  }

  if (auto cst = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(d))
    return ConstantRange(cst, axis, idx);

  if (auto io = mlir::dyn_cast<mlir::stablehlo::IotaOp>(d)) {
    const int64_t dim = io.getIotaDimension();
    if (dim < 0 || dim >= static_cast<int64_t>(shape.size()))
      return UnknownRange();
    if (axis == dim) return MakeRange(idx, idx);
    return MakeRange(0, shape[static_cast<size_t>(dim)] - 1);
  }

  if (auto bc = mlir::dyn_cast<mlir::stablehlo::BroadcastInDimOp>(d)) {
    if (axis < 0) return whole(bc.getOperand());
    // Which source axis (if any) feeds `axis`, and whether it is replicated.
    llvm::ArrayRef<int64_t> dims = bc.getBroadcastDimensions();
    const std::vector<int64_t> src = StaticShape(bc.getOperand());
    for (size_t k = 0; k < dims.size(); k++) {
      if (dims[k] != axis) continue;
      if (k >= src.size()) return UnknownRange();
      if (src[k] == shape[static_cast<size_t>(axis)])
        return RangeOfIndex(bc.getOperand(), static_cast<int64_t>(k), idx,
                            ctx, calls, depth + 1);
      return whole(bc.getOperand());   // extent 1, replicated over `axis`
    }
    return whole(bc.getOperand());     // `axis` is new: replicated too
  }

  if (mlir::isa<mlir::stablehlo::ReshapeOp>(d) ||
      mlir::isa<mlir::stablehlo::TransposeOp>(d))
    return whole(d->getOperand(0));

  if (auto cv = mlir::dyn_cast<mlir::stablehlo::ConvertOp>(d)) {
    // Value-preserving only: same signedness, no narrowing.
    std::optional<mlir::IntegerType> from = IntElem(cv.getOperand());
    std::optional<mlir::IntegerType> to = IntElem(cv.getResult());
    if (!from || !to || from->isUnsigned() != to->isUnsigned() ||
        to->getWidth() < from->getWidth())
      return UnknownRange();
    return same(cv.getOperand());
  }

  if (auto cat = mlir::dyn_cast<mlir::stablehlo::ConcatenateOp>(d)) {
    if (axis < 0 || cat.getDimension() != static_cast<uint64_t>(axis)) {
      IntRange out = UnknownRange();
      for (mlir::Value o : cat.getOperands()) {
        IntRange r = same(o);
        if (!r.known) return UnknownRange();
        out = out.known ? MakeRange(std::min(out.lo, r.lo),
                                    std::max(out.hi, r.hi))
                        : r;
      }
      return out;
    }
    int64_t off = 0;
    for (mlir::Value o : cat.getOperands()) {
      const std::vector<int64_t> os = StaticShape(o);
      if (axis >= static_cast<int64_t>(os.size())) return UnknownRange();
      const int64_t n = os[static_cast<size_t>(axis)];
      if (idx < off + n)
        return RangeOfIndex(o, axis, idx - off, ctx, calls, depth + 1);
      off += n;
    }
    return UnknownRange();
  }

  // The elementwise arithmetic, componentwise: StableHLO's elementwise ops
  // take equally-shaped operands, so the same coordinate reads through.
  auto binary = [&](mlir::Value a, mlir::Value b, IntRange* ra, IntRange* rb) {
    *ra = same(a);
    *rb = same(b);
    return ra->known && rb->known;
  };
  IntRange ra, rb;
  if (mlir::isa<mlir::stablehlo::AddOp>(d)) {
    if (!binary(d->getOperand(0), d->getOperand(1), &ra, &rb))
      return UnknownRange();
    return MakeRange(ra.lo + rb.lo, ra.hi + rb.hi);
  }
  if (mlir::isa<mlir::stablehlo::SubtractOp>(d)) {
    if (!binary(d->getOperand(0), d->getOperand(1), &ra, &rb))
      return UnknownRange();
    return MakeRange(ra.lo - rb.hi, ra.hi - rb.lo);
  }
  if (mlir::isa<mlir::stablehlo::MaxOp>(d)) {
    if (!binary(d->getOperand(0), d->getOperand(1), &ra, &rb))
      return UnknownRange();
    return MakeRange(std::max(ra.lo, rb.lo), std::max(ra.hi, rb.hi));
  }
  if (mlir::isa<mlir::stablehlo::MinOp>(d)) {
    if (!binary(d->getOperand(0), d->getOperand(1), &ra, &rb))
      return UnknownRange();
    return MakeRange(std::min(ra.lo, rb.lo), std::min(ra.hi, rb.hi));
  }
  if (mlir::isa<mlir::stablehlo::ClampOp>(d)) {
    // `min(max(x, lo), hi)`: at most `hi`, and at least the smaller of the two
    // bounds -- which holds whether or not `lo <= hi`, so the rule needs no
    // ordering assumption and no bound on `x` at all.
    IntRange rlo = same(d->getOperand(0)), rhi = same(d->getOperand(2));
    if (!rlo.known || !rhi.known) return UnknownRange();
    return MakeRange(std::min(rlo.lo, rhi.lo), rhi.hi);
  }
  if (auto cmp = mlir::dyn_cast<mlir::stablehlo::CompareOp>(d)) {
    // A boolean is an i1 in [0, 1], and a comparison the operand ranges settle
    // is that constant -- which is what decides jax's Python-modulo predicate,
    // whose "is the divisor negative" term never folds (the divisor went
    // through the divide-by-zero guard).
    const IntRange a = same(cmp.getOperand(0)), b = same(cmp.getOperand(1));
    const IntRange any = MakeRange(0, 1);
    if (!a.known || !b.known) return any;
    // Signed and unsigned agree on non-negative ranges; anything else is only
    // read when the op says SIGNED.
    auto ct = cmp.getCompareType();
    const bool ok =
        (a.lo >= 0 && b.lo >= 0) ||
        (ct.has_value() && *ct == mlir::stablehlo::ComparisonType::SIGNED);
    if (!ok) return any;
    bool always_true = false, always_false = false;
    switch (cmp.getComparisonDirection()) {
      case mlir::stablehlo::ComparisonDirection::LT:
        always_true = a.hi < b.lo;  always_false = a.lo >= b.hi;  break;
      case mlir::stablehlo::ComparisonDirection::LE:
        always_true = a.hi <= b.lo; always_false = a.lo > b.hi;   break;
      case mlir::stablehlo::ComparisonDirection::GT:
        always_true = a.lo > b.hi;  always_false = a.hi <= b.lo;  break;
      case mlir::stablehlo::ComparisonDirection::GE:
        always_true = a.lo >= b.hi; always_false = a.hi < b.lo;   break;
      case mlir::stablehlo::ComparisonDirection::EQ:
        always_true = a.lo == a.hi && b.lo == b.hi && a.lo == b.lo;
        always_false = a.hi < b.lo || b.hi < a.lo;
        break;
      case mlir::stablehlo::ComparisonDirection::NE:
        always_false = a.lo == a.hi && b.lo == b.hi && a.lo == b.lo;
        always_true = a.hi < b.lo || b.hi < a.lo;
        break;
    }
    if (always_true) return MakeRange(1, 1);
    if (always_false) return MakeRange(0, 0);
    return any;
  }
  if (auto rem = mlir::dyn_cast<mlir::stablehlo::RemOp>(d)) {
    // StableHLO's remainder takes the sign of the DIVIDEND and is smaller in
    // MAGNITUDE than the divisor, so any divisor range that excludes zero
    // bounds it whatever the dividend is -- which is what jax's own
    // divide-by-zero guard (`_where(d == 0, 1, d)`) leaves behind: a range,
    // not a constant.  A non-negative dividend tightens it to [0, |D| - 1].
    IntRange rd = same(rem.getOperand(1));
    if (!rd.known || (rd.lo <= 0 && rd.hi >= 0)) return UnknownRange();
    const int64_t mag =
        std::max(std::abs(rd.lo), std::abs(rd.hi)) - 1;
    IntRange rn = same(rem.getOperand(0));
    if (rn.known && rn.lo >= 0) return MakeRange(0, mag);
    return MakeRange(-mag, mag);
  }
  if (auto sel = mlir::dyn_cast<mlir::stablehlo::SelectOp>(d)) {
    mlir::Value p = sel.getOperand(0), t = sel.getOperand(1),
                f = sel.getOperand(2);
    // jax's negative-index normalization, `select(i < 0, i + D, i)`: where
    // i < 0 the taken arm is i + D and where i >= 0 it is i, so the result is
    // in [0, D-1] as soon as i is in [-D, D-1].  This is the ONE place the
    // predicate is read (a plain union of the arms gives [-D+1, 2D-1] and
    // proves nothing), and it is read for EXACTLY "i < 0": under a merely
    // sufficient predicate the else-arm could still be negative.
    IntRange rf = same(f);
    if (rf.known) {
      if (auto add = mlir::dyn_cast_or_null<mlir::stablehlo::AddOp>(
              t.getDefiningOp())) {
        for (int k = 0; k < 2; k++) {
          if (add->getOperand(k) != f) continue;
          mlir::Value off = add->getOperand(1 - k);
          IntRange rD = same(off);
          if (!rD.known || rD.lo <= 0) continue;
          if (!NegPredicate(p, f, NegSense::kEquals, ctx, calls, 0)) continue;
          if (rD.lo == rD.hi && rf.lo >= -rD.lo && rf.hi <= rD.lo - 1)
            return MakeRange(0, rD.lo - 1);
          // jnp's `mod`: the same select over `remainder(n, D)` -- and with
          // the SAME D, which is the whole of the proof.  |r| <= D - 1 makes
          // the taken arm land in [1, D-1] and the other in [0, D-1], for
          // whatever positive value D turns out to hold.  Reading D as an
          // interval (as the guarded divisor forces) would lose exactly this
          // correlation, so it is matched structurally instead.
          auto fr = mlir::dyn_cast_or_null<mlir::stablehlo::RemOp>(
              PeelIndexView(f).getDefiningOp());
          if (fr && PeelIndexView(fr.getOperand(1)) == PeelIndexView(off))
            return MakeRange(0, rD.hi - 1);
        }
      }
    }
    IntRange rt = same(t);
    if (!rt.known || !rf.known) return UnknownRange();
    return MakeRange(std::min(rt.lo, rf.lo), std::max(rt.hi, rf.hi));
  }
  return UnknownRange();
}

// Whether XLA's out-of-bounds DROP can fire on this scatter at all: every
// MAPPED start component must be inside its window's legal range.  The
// batching iota and the synthesized constant zero are in bounds by
// construction and are not asked.
bool ScatterIndicesInBounds(mlir::Value indices, const IndexPlan& plan,
                            mlir::ModuleOp module) {
  RangeCtx ctx{module, 4000};
  for (const IndexEntry& e : plan.entries) {
    if (e.kind != 0) continue;
    // With `index_vector_dim == rank` the whole array is component 0; other-
    // wise the components sit along `ivd`.
    const IntRange r =
        plan.split ? RangeOfIndex(indices, plan.ivd, e.a, &ctx, {}, 0)
                   : RangeOfIndex(indices, -1, 0, &ctx, {}, 0);
    if (!r.known || r.lo < 0 || r.hi > e.b) return false;
  }
  return true;
}

// tape.py `_lower_gather`, as ONE mx::gather.  StableHLO's gather IS MLX's,
// modulo three static rearrangements: the coordinate vector is split into one
// index array per mapped operand dim (all of the index batch shape, which
// makes MLX's broadcast rule a no-op); `slice_sizes` crosses verbatim, since
// MLX starts an unindexed axis at 0 and an indexed one at its index --
// exactly XLA's rule, windows on indexed dims included; and the result is
// reshaped past the collapsed (extent-1) dims, then transposed into the
// offset_dims interleaving.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerGather(
    mlir::Operation* op) {
  auto ga = mlir::dyn_cast<mlir::stablehlo::GatherOp>(op);
  if (!ga) return Decline("stablehlo.gather in an unexpected form");
  mlir::stablehlo::GatherDimensionNumbersAttr d = ga.getDimensionNumbers();
  std::vector<int64_t> slice_sizes(ga.getSliceSizes().begin(),
                                   ga.getSliceSizes().end());
  ASSIGN_OR_RETURN(std::vector<int64_t> op_shape, Dims(op->getOperand(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> idx_shape, Dims(op->getOperand(1)));
  ASSIGN_OR_RETURN(std::vector<int64_t> out_shape, Dims(op->getResult(0)));
  ASSIGN_OR_RETURN(int out_dt, DtypeCode(op->getResult(0)));
  if (slice_sizes.size() != op_shape.size())
    return Decline("gather slice_sizes rank mismatch");

  const int64_t out_rank = static_cast<int64_t>(out_shape.size());
  for (int64_t s : out_shape) {
    if (s == 0) {
      // The Python handler's short-circuit: nothing to gather, and the
      // decomposition mis-shapes empty batches.  The attrs stop here.
      std::vector<int64_t> attrs{1, out_dt, out_rank};
      attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());
      return attrs;
    }
  }
  for (size_t i = 0; i < slice_sizes.size(); i++) {
    if (slice_sizes[i] < 0 || slice_sizes[i] > op_shape[i])
      return Decline("gather slice does not fit the operand");
  }

  std::vector<int64_t> op_batching(d.getOperandBatchingDims().begin(),
                                   d.getOperandBatchingDims().end());
  std::vector<int64_t> idx_batching(d.getStartIndicesBatchingDims().begin(),
                                    d.getStartIndicesBatchingDims().end());
  std::vector<int64_t> smap(d.getStartIndexMap().begin(),
                            d.getStartIndexMap().end());
  ASSIGN_OR_RETURN(
      IndexPlan plan,
      BuildIndexPlan(d.getIndexVectorDim(), op_batching, idx_batching,
                     idx_shape, op_shape, slice_sizes, smap, "gather"));

  absl::flat_hash_set<int64_t> collapsed(d.getCollapsedSliceDims().begin(),
                                         d.getCollapsedSliceDims().end());
  collapsed.insert(op_batching.begin(), op_batching.end());
  for (int64_t i : collapsed) {
    if (i < 0 || i >= static_cast<int64_t>(op_shape.size()) ||
        slice_sizes[static_cast<size_t>(i)] != 1)
      return Decline("gather collapses a dim whose slice is not 1");
  }
  std::vector<int64_t> mid = plan.batch_shape;
  int64_t nuncollapsed = 0;
  for (size_t i = 0; i < op_shape.size(); i++) {
    if (collapsed.contains(static_cast<int64_t>(i))) continue;
    mid.push_back(slice_sizes[i]);
    nuncollapsed++;
  }

  std::vector<int64_t> offset_dims(d.getOffsetDims().begin(),
                                   d.getOffsetDims().end());
  absl::flat_hash_set<int64_t> offset_set(offset_dims.begin(),
                                          offset_dims.end());
  std::vector<int64_t> out_batch;
  for (int64_t i = 0; i < out_rank; i++)
    if (!offset_set.contains(i)) out_batch.push_back(i);
  if (out_batch.size() != plan.batch_shape.size() ||
      static_cast<int64_t>(offset_dims.size()) != nuncollapsed)
    return Decline("gather output rank does not match its dimension numbers");
  for (int64_t i : offset_dims) {
    if (i < 0 || i >= out_rank)
      return Decline("gather output rank does not match its dimension "
                     "numbers");
  }
  std::vector<int64_t> perm(static_cast<size_t>(out_rank), 0);
  for (size_t cur = 0; cur < out_batch.size(); cur++)
    perm[static_cast<size_t>(out_batch[cur])] = static_cast<int64_t>(cur);
  for (size_t cur = 0; cur < offset_dims.size(); cur++)
    perm[static_cast<size_t>(offset_dims[cur])] =
        static_cast<int64_t>(plan.batch_shape.size() + cur);
  // What the rearrangement lands on must be what the IR declares.  Free here,
  // and it turns any future disagreement about a dimension-numbers corner
  // into a decline rather than a wrong answer.
  for (int64_t i = 0; i < out_rank; i++) {
    const int64_t p = perm[static_cast<size_t>(i)];
    // The size checks above make an out-of-range `p` unreachable; Python
    // would raise IndexError here and decline, and a C++ read past the end
    // would be undefined, so it is spelled out.
    if (p < 0 || p >= static_cast<int64_t>(mid.size()) ||
        mid[static_cast<size_t>(p)] != out_shape[static_cast<size_t>(i)])
      return Decline("gather result shape does not follow from its dims");
  }

  std::vector<int64_t> attrs{0, out_dt, out_rank};
  attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());
  attrs.push_back(static_cast<int64_t>(plan.batch_shape.size()));
  attrs.insert(attrs.end(), plan.batch_shape.begin(), plan.batch_shape.end());
  attrs.push_back(plan.split ? 1 : 0);
  attrs.push_back(plan.ivd);
  attrs.push_back(static_cast<int64_t>(slice_sizes.size()));
  attrs.insert(attrs.end(), slice_sizes.begin(), slice_sizes.end());
  AppendIndexAttrs(plan, &attrs);
  attrs.push_back(static_cast<int64_t>(mid.size()));
  attrs.insert(attrs.end(), mid.begin(), mid.end());
  attrs.push_back(static_cast<int64_t>(perm.size()));
  attrs.insert(attrs.end(), perm.begin(), perm.end());
  return attrs;
}

// ops/conv.py `_convolution` -- the one lowering in this file with no tape.py
// anchor, because Stage 1 declines convolution and runs it on the Python
// ENGINE instead.  So the `kConv` attribute layout is phase 2's own; it is
// documented at the handler that reads it (native/ops_conv.cc), and the
// Python handler is the specification for the arithmetic.
//
// Everything the Python handler decides from the IR is decided here: the
// three layout permutations (input -> (N, *spatial, C_in), weight ->
// (C_out, *spatial, C_in), and the transpose back), the window attributes,
// the negative-padding rewrite, and which of the four arms runs.  What is
// left for the handler is the arithmetic and the two shape guards.
absl::StatusOr<std::vector<int64_t>> Lowering::LowerConv(mlir::Operation* op) {
  auto cv = mlir::dyn_cast<mlir::stablehlo::ConvolutionOp>(op);
  if (!cv) return Decline("stablehlo.convolution in an unexpected form");
  ASSIGN_OR_RETURN(std::vector<int64_t> lhs_shape, Dims(op->getOperand(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> rhs_shape, Dims(op->getOperand(1)));
  ASSIGN_OR_RETURN(std::vector<int64_t> out_shape, Dims(op->getResult(0)));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));

  // The result is all zeros: every output element sums an EMPTY set of
  // products.  Also where a crop lands below -- both stop the attributes
  // here, and neither lets MLX see an operand it would size differently
  // from XLA (the conv overread, native/ops_conv.cc).
  auto zeros_attrs = [&]() {
    std::vector<int64_t> attrs{1, out_code,
                               static_cast<int64_t>(out_shape.size())};
    attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());
    return attrs;
  };
  bool empty = Product(lhs_shape) == 0 || Product(rhs_shape) == 0;
  for (int64_t s : out_shape) empty = empty || s == 0;
  if (empty) return zeros_attrs();

  mlir::stablehlo::ConvDimensionNumbersAttr dn = cv.getDimensionNumbers();
  std::vector<int64_t> ispatial(dn.getInputSpatialDimensions().begin(),
                                dn.getInputSpatialDimensions().end());
  std::vector<int64_t> kspatial(dn.getKernelSpatialDimensions().begin(),
                                dn.getKernelSpatialDimensions().end());
  std::vector<int64_t> ospatial(dn.getOutputSpatialDimensions().begin(),
                                dn.getOutputSpatialDimensions().end());
  const int64_t rank = static_cast<int64_t>(ispatial.size());
  if (static_cast<int64_t>(kspatial.size()) != rank ||
      static_cast<int64_t>(ospatial.size()) != rank)
    return Decline("conv dimension numbers of different ranks");

  std::vector<int64_t> lperm{dn.getInputBatchDimension()};
  lperm.insert(lperm.end(), ispatial.begin(), ispatial.end());
  lperm.push_back(dn.getInputFeatureDimension());
  std::vector<int64_t> rperm{dn.getKernelOutputFeatureDimension()};
  rperm.insert(rperm.end(), kspatial.begin(), kspatial.end());
  rperm.push_back(dn.getKernelInputFeatureDimension());
  // The transpose back: MLX hands back (N, *spatial, C_out), and the output
  // layout says where each of those belongs.
  std::vector<int64_t> operm(static_cast<size_t>(rank) + 2, 0);
  auto place = [&](int64_t at, int64_t from) {
    if (at < 0 || at >= static_cast<int64_t>(operm.size())) return false;
    operm[static_cast<size_t>(at)] = from;
    return true;
  };
  bool placed = place(dn.getOutputBatchDimension(), 0) &&
                place(dn.getOutputFeatureDimension(), rank + 1);
  for (int64_t k = 0; k < rank; k++)
    placed = placed && place(ospatial[static_cast<size_t>(k)], 1 + k);
  // A permutation the handler could not apply is a crash inside MLX (or, at
  // a repeated dim, a silently wrong layout), so it is checked here where it
  // costs nothing.
  auto is_perm = [](const std::vector<int64_t>& p, size_t n) {
    if (p.size() != n) return false;
    std::vector<bool> seen(n, false);
    for (int64_t v : p) {
      if (v < 0 || v >= static_cast<int64_t>(n) ||
          seen[static_cast<size_t>(v)])
        return false;
      seen[static_cast<size_t>(v)] = true;
    }
    return true;
  };
  if (!placed || !is_perm(lperm, lhs_shape.size()) ||
      !is_perm(rperm, rhs_shape.size()) || !is_perm(operm, out_shape.size()))
    return Decline("conv dimension numbers do not permute the operands");

  auto opt_int = [&](llvm::StringRef n, int64_t dflt) -> int64_t {
    if (auto a = op->getAttrOfType<mlir::IntegerAttr>(n)) return a.getInt();
    return dflt;
  };
  const int64_t fgc = opt_int("feature_group_count", 1);
  const int64_t bgc = opt_int("batch_group_count", 1);
  if (fgc < 1 || bgc < 1) return Decline("conv group count");

  const mx::Dtype out_dt = dtype_of(out_code);
  std::vector<int64_t> attrs{0, out_code, rank};
  auto push = [&](const std::vector<int64_t>& v) {
    attrs.push_back(static_cast<int64_t>(v.size()));
    attrs.insert(attrs.end(), v.begin(), v.end());
  };
  push(lperm);
  push(rperm);
  push(operm);
  attrs.push_back(fgc);
  attrs.push_back(bgc);

  if (rank == 0) {
    // No spatial dims: a (grouped) matmul over features.  The Python handler
    // runs it in f32 whatever the operands are, which DROPS the imaginary
    // part of a complex one -- shipped Stage 1 computes this case wrong and
    // silently (`lax_test::testConvGeneralDilated0D2` never caught it: its
    // reference is the same backend).  So the arm carries the same `mode` the
    // spatial one does, and complex goes through four real matmuls.
    attrs.push_back(is_complex(out_dt) ? 2 : 0);
    const int64_t split = bgc > 1 ? bgc : fgc;
    const int64_t nbatch = lhs_shape[static_cast<size_t>(lperm[0])];
    const int64_t nin = lhs_shape[static_cast<size_t>(lperm[1])];
    const int64_t nout = rhs_shape[static_cast<size_t>(rperm[0])];
    if (split > 1 && (nout % split != 0 ||
                      (bgc > 1 ? nbatch : nin) % split != 0))
      return Decline("conv group count does not divide the operands");
    return attrs;
  }

  std::vector<int64_t> strides =
      OptI64List(op, "window_strides", std::vector<int64_t>(rank, 1));
  std::vector<int64_t> ldil =
      OptI64List(op, "lhs_dilation", std::vector<int64_t>(rank, 1));
  std::vector<int64_t> rdil =
      OptI64List(op, "rhs_dilation", std::vector<int64_t>(rank, 1));
  std::vector<int64_t> pad =
      OptI64List(op, "padding", std::vector<int64_t>(2 * rank, 0));
  if (static_cast<int64_t>(strides.size()) != rank ||
      static_cast<int64_t>(ldil.size()) != rank ||
      static_cast<int64_t>(rdil.size()) != rank ||
      static_cast<int64_t>(pad.size()) != 2 * rank)
    return Decline("conv window attributes do not match the spatial rank");
  for (int64_t v : strides) if (v < 1) return Decline("conv window stride");
  for (int64_t v : ldil) if (v < 1) return Decline("conv lhs dilation");
  for (int64_t v : rdil) if (v < 1) return Decline("conv rhs dilation");

  // window_reversal flips the kernel (a correlation becomes a convolution).
  // MLX's `flip` is all-or-nothing, and so is the Python handler.
  bool flip = false;
  if (mlir::Attribute rev = op->getAttr("window_reversal")) {
    std::vector<bool> bits;
    if (auto arr = mlir::dyn_cast<mlir::DenseBoolArrayAttr>(rev)) {
      for (bool b : arr.asArrayRef()) bits.push_back(b);
    } else if (auto den = mlir::dyn_cast<mlir::DenseIntElementsAttr>(rev)) {
      for (const llvm::APInt& v : den.getValues<llvm::APInt>())
        bits.push_back(!v.isZero());
    } else {
      return Decline("conv window_reversal in an unexpected form");
    }
    bool any = false, all = true;
    for (bool b : bits) { any = any || b; all = all && b; }
    if (any && !all) return Decline("conv: mixed window_reversal");
    flip = any;
  }

  // The negative-padding rewrite.  XLA pads AFTER lhs dilation, so a negative
  // pad crops the DILATED array; MLX crops the undilated operand instead (its
  // output comes out a whole dilation step short per cropped element), and
  // mx::pad has no negative widths on the integer path at all.  Each crop of
  // k elements becomes: drop q = ceil(k / dilation) OPERAND elements, which
  // removes q*dilation entries from the dilated array, and pad back the
  // excess -- which is exactly that many interior holes, i.e. zeros, on that
  // side.
  std::vector<int64_t> xs(static_cast<size_t>(rank) + 2);
  for (size_t i = 0; i < lperm.size(); i++)
    xs[i] = lhs_shape[static_cast<size_t>(lperm[i])];
  std::vector<int64_t> cstart(xs.size(), 0), cstop = xs;
  bool crop = false;
  for (int64_t a = 0; a < 2 * rank; a++) crop = crop || pad[a] < 0;
  if (crop) {
    for (int64_t a = 0; a < rank; a++) {
      const size_t u = static_cast<size_t>(a);
      const int64_t dl = ldil[u];
      const int64_t k0 = std::max<int64_t>(0, -pad[2 * u]);
      const int64_t k1 = std::max<int64_t>(0, -pad[2 * u + 1]);
      if (!k0 && !k1) continue;
      const int64_t q0 = CeilDiv(k0, dl), q1 = CeilDiv(k1, dl);
      const int64_t n = xs[u + 1];
      const int64_t start = std::min(q0, n);
      const int64_t stop = std::max<int64_t>(n - q1, 0);
      cstart[u + 1] = start;
      cstop[u + 1] = std::max(stop, start);
      if (k0) pad[2 * u] = q0 * dl - k0;
      if (k1) pad[2 * u + 1] = q1 * dl - k1;
    }
    for (size_t i = 0; i < xs.size(); i++)
      if (cstop[i] <= cstart[i]) return zeros_attrs();
  }
  std::vector<int64_t> lo(rank), hi(rank);
  for (int64_t a = 0; a < rank; a++) {
    lo[static_cast<size_t>(a)] = pad[2 * a];
    hi[static_cast<size_t>(a)] = pad[2 * a + 1];
    if (lo[static_cast<size_t>(a)] < 0 || hi[static_cast<size_t>(a)] < 0)
      return Decline("conv padding");
  }

  // Integers take the exact im2col path (MLX's convolution is float-only and
  // an f32 emulation would round); complex is four real convolutions, so it
  // uses mx::conv_general like the floats.  ...and MLX implements feature
  // groups for 1-D and 2-D only.
  const bool mx_conv = is_float(out_dt) || is_complex(out_dt);
  const int64_t mode = is_complex(out_dt) ? 2 : (mx_conv ? 0 : 1);
  const bool native_groups = mx_conv && rank <= 2;
  if (fgc > 1) {
    const int64_t cin = xs.back(), cout = rhs_shape[
        static_cast<size_t>(rperm[0])];
    if (cin % fgc != 0 || cout % fgc != 0)
      return Decline("conv feature group count does not divide the operands");
  }
  if (bgc > 1) {
    const int64_t nbatch = xs[0], cout = rhs_shape[
        static_cast<size_t>(rperm[0])];
    if (nbatch % bgc != 0 || cout % bgc != 0)
      return Decline("conv batch group count does not divide the operands");
  }

  push(strides);
  push(ldil);
  push(rdil);
  push(lo);
  push(hi);
  attrs.push_back(crop ? 1 : 0);
  push(cstart);
  push(cstop);
  attrs.push_back(flip ? 1 : 0);
  attrs.push_back(mode);
  attrs.push_back(native_groups ? 1 : 0);
  // The result shape in MLX's layout: the guard the handler measures what MLX
  // produced against, which is what keeps a window MLX sizes differently from
  // XLA a loud failure instead of a read past the end of a short buffer.
  std::vector<int64_t> want{out_shape[
      static_cast<size_t>(dn.getOutputBatchDimension())]};
  for (int64_t k = 0; k < rank; k++)
    want.push_back(out_shape[static_cast<size_t>(ospatial[
        static_cast<size_t>(k)])]);
  want.push_back(out_shape[
      static_cast<size_t>(dn.getOutputFeatureDimension())]);
  push(want);
  return attrs;
}

// ops/gather.py `_combiner_neutral`: the update value that makes the combiner
// a no-op, for the drop strategy that neutralizes rather than redirects.  The
// payload has to be the same BITS the Python engine's is -- adding a neutral
// 0 and not adding it disagree at -0.0 -- so the integer extremes are built
// from the C++ types rather than through a double.
std::optional<mx::array> CombinerNeutral(int64_t method, mx::Dtype dt) {
  if (method == 1 || method == 5) return mx::array(0, dt);   // add / subtract
  if (method == 2) return mx::array(1, dt);                  // multiply
  if (method != 3 && method != 4) return std::nullopt;
  const bool least = method == 3;              // maximum's identity is lowest
  if (dt == mx::bool_) return mx::array(!least);
  if (is_float(dt)) {
    const float inf = std::numeric_limits<float>::infinity();
    return mx::array(least ? -inf : inf, dt);
  }
  auto pick = [least](auto lo, auto hi, mx::Dtype d) {
    return least ? mx::array(lo, d) : mx::array(hi, d);
  };
  if (dt == mx::int8)
    return pick(std::numeric_limits<int8_t>::min(),
                std::numeric_limits<int8_t>::max(), dt);
  if (dt == mx::int16)
    return pick(std::numeric_limits<int16_t>::min(),
                std::numeric_limits<int16_t>::max(), dt);
  if (dt == mx::int32)
    return pick(std::numeric_limits<int32_t>::min(),
                std::numeric_limits<int32_t>::max(), dt);
  if (dt == mx::int64)
    return pick(std::numeric_limits<int64_t>::min(),
                std::numeric_limits<int64_t>::max(), dt);
  if (dt == mx::uint8)
    return pick(std::numeric_limits<uint8_t>::min(),
                std::numeric_limits<uint8_t>::max(), dt);
  if (dt == mx::uint16)
    return pick(std::numeric_limits<uint16_t>::min(),
                std::numeric_limits<uint16_t>::max(), dt);
  if (dt == mx::uint32)
    return pick(std::numeric_limits<uint32_t>::min(),
                std::numeric_limits<uint32_t>::max(), dt);
  if (dt == mx::uint64)
    return pick(std::numeric_limits<uint64_t>::min(),
                std::numeric_limits<uint64_t>::max(), dt);
  return std::nullopt;
}

// tape.py `_lower_scatter`, as one mx::scatter/_add/_prod/_max/_min.  The
// combiner picks the primitive; everything else is index and update
// preprocessing, resolved here:
//
//  * the start vector splits into one clamped index array per mapped operand
//    dim, plus an iota per batching dim (`BuildIndexPlan`);
//  * the updates are transposed into [index batch dims, window dims in
//    OPERAND order] and reshaped to insert an extent-1 axis for every
//    inserted window dim -- MLX wants `updates.ndim == indices.ndim +
//    operand.ndim`, and its update slice starts at the index on an indexed
//    axis and at 0 elsewhere, which is XLA's window rule for the windowed
//    dims and for the partial windows on free dims alike;
//  * XLA's OOB-DROP semantics, of which MLX has none, through the same two
//    strategies ops/gather.py picked between, chosen from the same static
//    sizes so the two engines could not pick differently.
absl::Status Lowering::LowerScatter(mlir::Operation* op) {
  if (op->getNumOperands() != 3 || op->getNumResults() != 1)
    return Decline("variadic scatter");
  // MLX has no complex GPU scatter kernels at all, so the entry scatters the
  // REAL and IMAGINARY parts separately and recombines them, exactly as
  // ops/gather.py `_scatter` did by recursing on `mx.real`/`mx.imag`. Sound
  // only for a componentwise combiner -- set, add and subtract are; multiply
  // is not (the Python handler sent it to the apply path, which this plugin
  // declines), and there is no order on complex for max/min.
  const bool complex_parts = IsComplexElement(op->getOperand(0));
  ASSIGN_OR_RETURN(std::vector<int64_t> op_shape, Dims(op->getOperand(0)));
  ASSIGN_OR_RETURN(std::vector<int64_t> idx_shape, Dims(op->getOperand(1)));
  ASSIGN_OR_RETURN(std::vector<int64_t> upd_shape, Dims(op->getOperand(2)));
  auto sc = mlir::dyn_cast<mlir::stablehlo::ScatterOp>(op);
  if (!sc) return Decline("stablehlo.scatter in an unexpected form");
  mlir::stablehlo::ScatterDimensionNumbersAttr d =
      sc.getScatterDimensionNumbers();

  const Combiner combiner = ScatterCombiner(op);
  std::optional<int64_t> method = MethodCode(combiner);
  if (!method.has_value()) {
    if (combiner == Combiner::kApply) {
      // jax's `scatter_apply` / `.at[i].apply(f)`: the body is elementwise
      // code over (current value, update), and running it on the GATHERED
      // values and SETTING the result equals the scatter only while no two
      // updates land on the same slot.  ops/gather.py took that arm under
      // the op's `unique_indices` and otherwise applied the updates ONE AT A
      // TIME in row-major order -- because a computed body need be neither
      // associative nor idempotent, so a duplicate index really does mean
      // f(f(x)).  Both arms are here, chosen by the same flag, and the
      // sequential one carries the same cap: it costs a constant number of
      // MLX ops per update, which is only sane for the small op-semantics
      // shapes it shows up in.  (jax emits `unique_indices = false` for every
      // `.at[].apply()`, so the sequential arm is the one that runs.)
      method = sc.getUniqueIndices() ? int64_t{7} : int64_t{8};
    } else if (combiner == Combiner::kNonUpdate) {
      return Decline("scatter body: scatter body returns non-update value");
    } else {
      return Decline("scatter body: not implemented");
    }
  }
  int64_t method_code = *method;

  // A RANK-0 operand: there is no axis to index, the coordinate vector is
  // empty (`tensor<0xi32>`) and the single update lands on the whole array.
  // XLA's OOB rule has nothing to test and MLX's primitives want at least one
  // index array, so the whole op degenerates to its combiner -- which is what
  // ops/gather.py computed too, by way of an empty index tuple.  jax reaches
  // this through `jax.experimental.sparse` on a 0-d array, where the
  // reduction over the updates has already happened before the scatter.
  if (op_shape.empty()) {
    if (!d.getScatterDimsToOperandDims().empty() ||
        !d.getInputBatchingDims().empty() ||
        !d.getUpdateWindowDims().empty() || !upd_shape.empty())
      return Decline("scatter on a rank-0 operand with several updates");
    ASSIGN_OR_RETURN(int operand, Slot(op->getOperand(0)));
    ASSIGN_OR_RETURN(int update, Slot(op->getOperand(2)));
    if (method_code == 7 || method_code == 8) {
      // One update onto a rank-0 operand IS the body, applied to the two
      // values -- so the block is spliced into this frame, the way a
      // `func.call` is.  Its ops are rank-0 and elementwise, and both arms of
      // the apply reduce to this when there is a single slot to write.
      return InlineBlock(sc.getUpdateComputation().front(), {operand, update},
                         op->getResults());
    }
    if (combiner == Combiner::kSet) {
      Alias(op->getResult(0), update);
      return absl::OkStatus();
    }
    static const char* kNames[] = {"", "stablehlo.add", "stablehlo.multiply",
                                   "stablehlo.maximum", "stablehlo.minimum",
                                   "stablehlo.subtract"};
    ASSIGN_OR_RETURN(int opcode, Opcode(kNames[method_code]));
    std::vector<int> ins{operand, update};
    std::vector<int> outs{Bind(op->getResult(0))};
    Emit(opcode, std::move(ins), std::move(outs), {}, std::nullopt,
         ResultBytes(op));
    return absl::OkStatus();
  }

  if (complex_parts && method_code == 2) {
    // MULTIPLY is the one combiner ops/gather.py rewrote rather than
    // splitting: `method = "apply"`, which gathers the current values,
    // combines them with the updates and SETS the result -- and that equals
    // the combiner only while no two updates land on the same slot.
    //
    // jax's `unique_indices` is the promise, and it is FALSE for every plain
    // `.at[i].multiply(u)` even when the indexer is a literal `[0, 1, 2]`, so
    // keying the arm on it refused programs whose answer was right (the
    // report's `testStaticIndexing5`).  Asking the flag is also the wrong
    // question: what matters is whether two updates land on one slot, and the
    // indices are a computed value this lowering cannot read.
    //
    // So a missing promise takes the SEQUENTIAL apply arm over the op's own
    // multiply body instead -- one update at a time, in XLA's order, which is
    // exact whether or not the indices repeat.  It costs a constant number of
    // MLX ops per update, so it keeps the same cap the computed-body arm has
    // (checked below, from the static update count) and declines by name
    // above it rather than computing a product it cannot defend.
    method_code = sc.getUniqueIndices() ? 6 : 8;
  } else if (complex_parts && method_code != 0 && method_code != 1 &&
             method_code != 5 && method_code != 7 && method_code != 8) {
    // An APPLY body is componentwise by construction -- it bottoms out in a
    // SET, which is -- so it needs no arm of its own, exactly as
    // ops/gather.py's complex branch let `"apply"` through.
    return Decline(absl::StrCat("complex scatter ", CombinerName(combiner)));
  }

  absl::flat_hash_set<int64_t> inserted(d.getInsertedWindowDims().begin(),
                                        d.getInsertedWindowDims().end());
  std::vector<int64_t> op_batching(d.getInputBatchingDims().begin(),
                                   d.getInputBatchingDims().end());
  inserted.insert(op_batching.begin(), op_batching.end());
  std::vector<int64_t> uwd(d.getUpdateWindowDims().begin(),
                           d.getUpdateWindowDims().end());
  std::vector<int64_t> window_dims;
  for (size_t i = 0; i < op_shape.size(); i++)
    if (!inserted.contains(static_cast<int64_t>(i)))
      window_dims.push_back(static_cast<int64_t>(i));
  if (uwd.size() != window_dims.size())
    return Decline("scatter window rank mismatch");
  for (int64_t w : uwd) {
    if (w < 0 || w >= static_cast<int64_t>(upd_shape.size()))
      return Decline("scatter update_window_dims out of range");
  }
  absl::flat_hash_map<int64_t, int64_t> uwd_of;   // operand dim -> update axis
  for (size_t i = 0; i < window_dims.size(); i++) uwd_of[window_dims[i]] = uwd[i];

  // The update slice, per operand dim: an inserted window dim has an implicit
  // extent of 1, every other dim takes its update axis.
  std::vector<int64_t> sshape;
  for (size_t i = 0; i < op_shape.size(); i++) {
    const int64_t dim = static_cast<int64_t>(i);
    sshape.push_back(inserted.contains(dim)
                         ? 1
                         : upd_shape[static_cast<size_t>(uwd_of[dim])]);
    if (sshape.back() <= 0 || sshape.back() > op_shape[i])
      return Decline("scatter window does not fit the operand");
  }

  std::vector<int64_t> idx_batching(d.getScatterIndicesBatchingDims().begin(),
                                    d.getScatterIndicesBatchingDims().end());
  std::vector<int64_t> smap(d.getScatterDimsToOperandDims().begin(),
                            d.getScatterDimsToOperandDims().end());
  ASSIGN_OR_RETURN(
      IndexPlan plan,
      BuildIndexPlan(d.getIndexVectorDim(), op_batching, idx_batching,
                     idx_shape, op_shape, sshape, smap, "scatter"));

  absl::flat_hash_set<int64_t> uwd_set(uwd.begin(), uwd.end());
  std::vector<int64_t> uperm;
  for (size_t i = 0; i < upd_shape.size(); i++)
    if (!uwd_set.contains(static_cast<int64_t>(i)))
      uperm.push_back(static_cast<int64_t>(i));
  for (int64_t dim : window_dims) uperm.push_back(uwd_of[dim]);
  {
    std::vector<int64_t> got, want = plan.batch_shape;
    for (int64_t p : uperm) got.push_back(upd_shape[static_cast<size_t>(p)]);
    for (int64_t dim : window_dims)
      want.push_back(sshape[static_cast<size_t>(dim)]);
    if (got != want)
      return Decline("scatter updates do not match its dimension numbers");
  }
  std::vector<int64_t> ushape = plan.batch_shape;
  ushape.insert(ushape.end(), sshape.begin(), sshape.end());

  // XLA drops an update whose start is out of bounds in ANY component, and
  // only the mapped components can be (a batching iota never is).
  std::optional<mx::array> payload;
  int64_t strategy = 0;
  std::vector<int64_t> extra;
  // The sequential apply handles its own drops (a dropped update leaves the
  // slot alone, which is what a per-update `where` says and what neither
  // global strategy can express once the body has run), so it takes neither.
  if (!smap.empty() && method_code != 8) {
    int64_t op_numel = 1, upd_numel = 1;
    for (int64_t s : op_shape) op_numel *= s;
    for (int64_t s : upd_shape) upd_numel *= s;
    // The rewritten complex multiply and the vectorized apply body both WRITE
    // rather than combine, so they take the drop rule a set takes:
    // neutralizing an update cannot express "leave the slot alone" for an
    // assignment.
    if (combiner == Combiner::kSet || method_code == 6 || method_code == 7 ||
        op_numel < upd_numel) {
      strategy = 2;
      // Pad the LOWEST indexed axis, which is the one the Python handler pads
      // (it transposes that dim to the front and concatenates there).  Any of
      // them would do; agreeing keeps the two engines' allocation shapes
      // comparable.
      size_t pos = 0;
      for (size_t i = 1; i < plan.entries.size(); i++)
        if (plan.entries[i].axis < plan.entries[pos].axis) pos = i;
      const int64_t axis = plan.entries[pos].axis;
      extra = {static_cast<int64_t>(pos), sshape[static_cast<size_t>(axis)],
               op_shape[static_cast<size_t>(axis)]};

      // A SET whose index batch holds exactly ONE coordinate writes exactly
      // one contiguous window -- which `mx::slice_update` does in a single
      // pass, where the dummy pad above needs three (a concatenate that
      // DOUBLES the operand, a scatter over the extended copy, a slice to cut
      // the pad back off).  That is the whole cost of a decode KV-cache
      // append, 3 x per layer per token.  Two arms, both exact:
      //
      //   3  the start is provably in bounds, so the drop cannot fire and
      //      the write needs nothing else;
      //   4  it is not, and the drop is spelled as a window-sized read-back
      //      (the handler's indices are CLAMPED, so writing the current
      //      contents back at the clamped start leaves the operand untouched
      //      -- exactly what dropping the update means).
      //
      // Restricted to a genuine SET: the rewritten complex multiply (6) and
      // the vectorized apply (7) read the operand through the same clamped
      // indices, and mixing that read with this one is not worth the proof.
      if (kScatterAppend > 0 && combiner == Combiner::kSet &&
          method_code == 0 && Product(plan.batch_shape) == 1 &&
          Product(sshape) > 0 && op_numel > 0) {
        const bool proven =
            ScatterIndicesInBounds(op->getOperand(1), plan, ctx_->module);
        if (proven || kScatterAppend > 1) {
          strategy = proven ? 3 : 4;
          extra.clear();   // neither arm has a pad to describe
          if (kDebug)
            std::fprintf(stderr,
                         "[metaljax-native] scatter append: one-window SET, "
                         "%s\n",
                         proven ? "in bounds" : "guarded");
        }
      }
    } else {
      strategy = 1;
      auto t =
          mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
      std::optional<mx::Dtype> dt =
          t ? MxDtypeOf(t.getElementType()) : std::nullopt;
      if (!dt.has_value()) return Decline("scatter neutral: element type");
      // A complex scatter neutralizes each PART, so its neutral is the
      // part's -- which is what the Python handler computes too, since its
      // recursion reaches `_combiner_neutral` with `mx.real(operand)`'s
      // dtype rather than the complex one.
      if (complex_parts) dt = mx::float32;
      payload = CombinerNeutral(method_code, *dt);
      if (!payload.has_value())
        return Decline("scatter neutral: no neutral for this combiner");
      // The mask broadcasts against the updates: one axis per batch dim, then
      // an extent-1 axis per operand dim.
      extra.push_back(static_cast<int64_t>(plan.batch_shape.size() +
                                           op_shape.size()));
      extra.insert(extra.end(), plan.batch_shape.begin(),
                   plan.batch_shape.end());
      extra.insert(extra.end(), op_shape.size(), 1);
    }
  }

  // `strategy` rides second, ahead of everything variable-length, so a reader
  // (the C++ handler, a test) can see which drop rule this scatter took
  // without walking the whole vector.
  std::vector<int64_t> attrs{method_code, strategy,
                             static_cast<int64_t>(plan.batch_shape.size())};
  attrs.insert(attrs.end(), plan.batch_shape.begin(), plan.batch_shape.end());
  attrs.push_back(plan.split ? 1 : 0);
  attrs.push_back(plan.ivd);
  AppendIndexAttrs(plan, &attrs);
  attrs.push_back(static_cast<int64_t>(sshape.size()));
  attrs.insert(attrs.end(), sshape.begin(), sshape.end());
  attrs.push_back(static_cast<int64_t>(uperm.size()));
  attrs.insert(attrs.end(), uperm.begin(), uperm.end());
  attrs.push_back(static_cast<int64_t>(ushape.size()));
  attrs.insert(attrs.end(), ushape.begin(), ushape.end());

  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }
  // The apply body is a sub-Program over (current value, update), whose
  // captures ride as extra operands after the scatter's three -- the same
  // arrangement a generic reduce body uses.  `ncaps` sits here, between the
  // updates shape and the strategy's extras, because that is where the
  // handler's cursor is when it needs it.
  std::vector<std::shared_ptr<Program>> regions;
  std::vector<DumpNode> dumps;
  if (method_code == 8 && Product(plan.batch_shape) > 1024) {
    // ops/gather.py's own cap: the sequential arm costs a constant number of
    // MLX ops PER UPDATE, which is only sane for the small op-semantics
    // shapes this pattern shows up in.
    return Decline(absl::StrFormat(
        "%s with duplicates: %d updates",
        complex_parts && combiner == Combiner::kMultiply
            ? "complex scatter multiply"
            : "scatter computed-body",
        Product(plan.batch_shape)));
  }
  int64_t trace_cost = 0;
  if (method_code == 7 || method_code == 8) {
    mlir::Block& body = sc.getUpdateComputation().front();
    if (body.getNumArguments() != 2) return Decline("scatter body arity");
    ASSIGN_OR_RETURN(Region region, LowerRegion(body));
    if (region.outputs.size() != 1)
      return Decline("scatter body result count");
    attrs.push_back(static_cast<int64_t>(region.caps.size()));
    ins.insert(ins.end(), region.caps.begin(), region.caps.end());
    regions.push_back(std::move(region.program));
    if (kDumpTape) dumps.push_back(std::move(region.dump));
    // T2: the tape-side `ScatterCost` -- the apply body once per update
    // the sequential arm replays it for.
    trace_cost = ScatterExpansion(op) * region.tape_cost;
  }
  attrs.insert(attrs.end(), extra.begin(), extra.end());

  ASSIGN_OR_RETURN(int opcode, Opcode("stablehlo.scatter"));
  std::vector<int> outs{Bind(op->getResult(0))};
  Emit(opcode, std::move(ins), std::move(outs), std::move(attrs),
       std::move(payload), ResultBytes(op), std::move(regions),
       std::move(dumps));
  entries_.back().trace_cost = trace_cost;
  return absl::OkStatus();
}

absl::Status Lowering::LowerConstant(mlir::Operation* op) {
  auto cst = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(op);
  if (!cst) return Decline("stablehlo.constant in an unexpected form");
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!type) return Decline("a constant that is not a ranked tensor");
  RETURN_IF_ERROR(CheckValue(op->getResult(0)));
  auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
  if (!dense)
    return Decline("stablehlo.constant whose value is not a dense attribute");

  // P30: one entry per distinct constant value (see `const_slots_`).
  if (kCsePass) {
    auto it = const_slots_.find(cst.getValue());
    if (it != const_slots_.end()) {
      Alias(op->getResult(0), it->second);
      return absl::OkStatus();
    }
  }

  const mx::Dtype dt = *MxDtypeOf(type.getElementType());
  mx::Shape shape;
  int64_t numel = 1;
  for (int64_t d : type.getShape()) {
    if (d < 0) return Decline("a constant with a dynamic dimension");
    shape.push_back(static_cast<mx::ShapeElem>(d));
    numel *= d;
  }
  const size_t item = dt.size();

  mx::array value = mx::zeros(shape, dt);
  int64_t rank0_buffer = 0;
  const int emulated =
      EmulatedKindOfName(*TapeElementName(type.getElementType()));
  if (emulated >= 0 && numel > 0) {
    // An emulated grid: the raw data is the TYPE's encoding (bit-packed, for
    // the sub-byte widths) and the device wants the VALUE in a wider storage
    // dtype, so the typed iterator is the only honest reader -- as it is for
    // i1, and for the same reason.  The one-value splat is kept: a constant
    // that broadcasts costs one element of device memory whatever its shape.
    const bool splat = numel > 1 && dense.isSplat();
    const int64_t n = splat ? 1 : numel;
    std::vector<char> bytes(static_cast<size_t>(n) * item, 0);
    if (dt == mx::int8 || dt == mx::uint8) {
      // An integer grid (i4/ui4/i2/ui2): the value, sign-extended or not.
      int64_t i = 0;
      for (const llvm::APInt& v : dense.getValues<llvm::APInt>()) {
        if (i >= n) break;
        if (dt == mx::int8) {
          reinterpret_cast<int8_t*>(bytes.data())[i++] =
              static_cast<int8_t>(v.getSExtValue());
        } else {
          reinterpret_cast<uint8_t*>(bytes.data())[i++] =
              static_cast<uint8_t>(v.getZExtValue());
        }
      }
      if (i != n)
        return Decline("a sub-byte integer constant of the wrong length");
    } else {
      // A float grid: the element's own CODE through the plugin's one decode
      // table (metal_dtypes.h) -- the bits a host transfer of the same code
      // would store, NaN payloads included.  (Converting through APFloat
      // quieted a signalling f8 NaN and canonicalized the payload, which a
      // bitcast_convert back to the integers shows; an E8M0 0xFF constant
      // was and is a NaN -- tests/test_narrow_bitcast.py pins both.)
      const std::vector<uint32_t>* table = EmulatedDecodeTable(emulated);
      if (table == nullptr || (dt != mx::float32 && dt != mx::float16))
        return Decline("a narrow float constant in an unexpected storage");
      int64_t i = 0;
      for (const llvm::APFloat& v : dense.getValues<llvm::APFloat>()) {
        if (i >= n) break;
        const uint32_t bits = (*table)[static_cast<uint8_t>(
            v.bitcastToAPInt().getZExtValue() & 0xFFu)];
        if (dt == mx::float32) {
          reinterpret_cast<uint32_t*>(bytes.data())[i] = bits;
        } else {
          reinterpret_cast<uint16_t*>(bytes.data())[i] =
              static_cast<uint16_t>(bits);
        }
        i++;
      }
      if (i != n) return Decline("a sub-byte float constant of the wrong "
                                 "length");
    }
    if (splat) {
      const mx::Shape unit(shape.size(), 1);
      value = mx::broadcast_to(
          mx::reshape(OwnedArray(bytes.data(), item, mx::Shape{1}, dt), unit),
          shape);
    } else if (shape.empty() && !LiteralSafe(bytes.data(), dt)) {
      // The rank-0 literal rule below (an emulated -0.0 is stored as one).
      value = OwnedArray(bytes.data(), bytes.size(), mx::Shape{1}, dt);
      rank0_buffer = 1;
    } else {
      value = OwnedArray(bytes.data(), bytes.size(), shape, dt);
    }
  } else if (numel == 0) {
    // A zero-size constant still carries a value in the IR, and MLIR stores
    // it as a SPLAT with one raw element (`dense<1.0> : tensor<0xf32>`, which
    // is what chlo's decompositions emit when the operand is empty), so the
    // raw data here is not the elements and neither decode below applies.
    // Nor is one needed: the `zeros` above already holds every element this
    // constant has, which is none.
  } else if (dt == mx::bool_) {
    // i1 elements are BIT-packed in the raw data, splat or not; the typed
    // iterator is the only honest way to read them.
    std::vector<char> bytes(static_cast<size_t>(numel), 0);
    int64_t i = 0;
    for (bool b : dense.getValues<bool>()) {
      if (i >= numel) break;
      bytes[static_cast<size_t>(i++)] = b ? 1 : 0;
    }
    if (i != numel) return Decline("a bool constant of the wrong length");
    value = OwnedArray(bytes.data(), bytes.size(), shape, dt);
  } else if (numel > 1 && dense.isSplat()) {
    // One value, broadcast from a ONE-ELEMENT buffer -- never materialized,
    // which is what keeps a splat's device cost independent of its shape
    // (ops/elementwise.py `_constant`, whose note on the 127 GB of
    // retained splat coefficients is what made it necessary).
    llvm::ArrayRef<char> raw = dense.getRawData();
    if (raw.size() != item)
      return Decline("a splat constant whose raw element is the wrong size");
    const mx::Shape unit(shape.size(), 1);
    value = mx::broadcast_to(
        mx::reshape(OwnedArray(raw.data(), item, mx::Shape{1}, dt), unit),
        shape);
    // Settled to a leaf before it is stored (see pending_payload_evals_): a
    // lazy view records the lowering thread's stream, which another execute
    // thread cannot resolve -- latent here since the splat path shipped,
    // reachable whenever a numel>1 splat constant crosses threads.
    pending_payload_evals_.push_back(value);
  } else {
    // Whatever is left holds at most one element (a splat of one, or a rank-0
    // value) or is a genuine dense blob, and in both cases the raw data is
    // the elements themselves -- byte for byte what the device wants, which
    // is why bf16 needs no decoding here at all.
    llvm::ArrayRef<char> raw = dense.getRawData();
    if (raw.size() != item * static_cast<size_t>(numel))
      return Decline(absl::StrFormat(
          "a constant whose raw data is the wrong size (%d bytes for %d "
          "elements of %d)",
          raw.size(), numel, item));
    value = OwnedArray(raw.data(), raw.size(), shape, dt);
    if (shape.empty() && !LiteralSafe(raw.data(), dt)) {
      // The rank-0 literal rule (`LiteralSafe`): only rank-0 constants are
      // inlined; an f32 (or complex64 part) that 7 digits do not round-trip,
      // and a negative zero of any float width or complex part (f16 / bf16
      // lose nothing else), ride in a
      // ONE-ELEMENT buffer, reshaped to rank 0 by the entry.
      value = OwnedArray(raw.data(), raw.size(), mx::Shape{1}, dt);
      rank0_buffer = 1;
    }
  }

  const int op_code = OpcodeTable().at("stablehlo.constant");
  const int out = Bind(op->getResult(0));
  const_view_.insert(out);
  if (kCsePass) const_slots_[cst.getValue()] = out;
  const_payloads_.emplace(out, value);
  std::vector<int64_t> attrs;
  if (rank0_buffer) attrs.push_back(rank0_buffer);
  Emit(op_code, {}, {out}, std::move(attrs), std::move(value),
       ResultBytes(op));
  return absl::OkStatus();
}

// Is `red` jax's argmin/argmax -- `lax.py` `_compute_argminmax` with its
// `_ArgMinMaxReducer` -- over `dim`?  Then true for argmax, false for argmin;
// otherwise nothing.  The `kArgReduce` entry this answers for never runs the
// body: it computes the max (min) along `dim`, lets the FIRST NaN win, breaks
// ties by POSITION and ignores the inits.  That is XLA's fold of the body only
// when every part of it is jax's.  XLA calls a reduce body as body(acc, elem),
// and jax's reducer is written with the ACCUMULATOR pair first:
//
//   ^bb0(%v, %i, %av, %ai):     XLA's (acc_val, acc_idx, elem_val, elem_idx);
//                               jax's (op_val, op_index, acc_val, acc_index)
//     %c = compare GT|LT, %v, %av          value_comparator(op_val, acc_val)
//     %n = compare NE, %v, %v              ne(op_val, op_val): a NaN already
//     %p = or %c, %n                       in the accumulator stays there
//     %e = compare EQ, %v, %av
//     %l = compare LT, %i, %ai             a tie goes to the lower index
//     %q = or %p, (and %e, %l)             pick_op_index
//     return (select %p, %v, %av), (select %q, %i, %ai)
//
// so the first NaN wins.  The MIRRORED body -- the same text with the element
// pair first, which is how `def body(acc, x): pick = (x > acc) | isnan(x)`
// reads -- lets the LAST NaN win, and is not this reduction: it goes to the
// generic reduce.  On top of the body, every one of these must hold:
//
//   * every compare is in the plain order (IEEE on floats: a TOTALORDER NE
//     would not see the NaN, a TOTALORDER GT orders -0 below +0);
//   * the indices are an iota along `dim`, and the index type holds every
//     position (lowest index == first position: `lax.argmax(x, 0, np.int8)`
//     over 300 elements wraps the iota, and XLA's tie-break then compares
//     the wrapped values);
//   * the inits are the identities -- -inf (+inf), the lowest (highest)
//     finite value on a float grid without infinities, the type's minimum
//     (maximum) on integers -- and index 0; the reduced axis is non-empty
//     (an empty one returns the inits, which the generic reduce does);
//   * nothing reads the VALUE result.  `kArgReduce`'s value is MLX's max
//     (min) of the row, not XLA's fold value, which keeps the LATER of two
//     tied zeros (`select(gt(op, acc), op, acc)` takes acc on a tie) and the
//     first NaN's sign and payload.  jax drops the value (`_compute_argminmax`
//     returns `res[1]`), pinning it at most with a `sdy.sharding_constraint`
//     under an explicit mesh.
//
// jax 0.12 wraps values in `sdy.sharding_constraint` under an explicit mesh
// -- the iota, and under `jax.set_mesh` every value in the body -- so every
// read below looks through the identity aliases (metal_alias.h).  Anything
// else -- `lax.reduce` over a (values, weights) pair with a max-and-sum body,
// say -- is not this reduction, and `_generic_reduce` lowers whatever it says.
std::optional<bool> MatchArgMinMax(mlir::stablehlo::ReduceOp red,
                                   int64_t dim) {
  using Dir = mlir::stablehlo::ComparisonDirection;
  mlir::Operation* op = red.getOperation();
  if (op->getNumOperands() != 4 || op->getNumResults() != 2)
    return std::nullopt;
  if (!UnusedThroughAliases(op->getResult(0))) return std::nullopt;
  if (red.getBody().getBlocks().size() != 1) return std::nullopt;
  mlir::Block& body = red.getBody().front();
  if (body.getNumArguments() != 4) return std::nullopt;
  mlir::Operation* ret = body.getTerminator();
  if (ret == nullptr || ret->getNumOperands() != 2) return std::nullopt;

  // The value and index element types: a non-bool value, an integer index.
  auto vt = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto it = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
  if (!vt || !it || dim < 0 || dim >= vt.getRank()) return std::nullopt;
  if (vt.isDynamicDim(dim) || vt.getDimSize(dim) == 0) return std::nullopt;
  const mlir::Type vel = vt.getElementType();
  auto iel = mlir::dyn_cast<mlir::IntegerType>(it.getElementType());
  if (!iel || iel.getWidth() == 1) return std::nullopt;
  // Every position is an index value of its own: the last one, dim - 1, fits.
  const unsigned w = iel.getWidth();
  if (w < 64) {
    const uint64_t most = iel.isUnsigned() ? (uint64_t{1} << w) - 1
                                           : (uint64_t{1} << (w - 1)) - 1;
    if (static_cast<uint64_t>(vt.getDimSize(dim) - 1) > most)
      return std::nullopt;
  }

  // The indices: an iota along `dim`.
  auto iota = mlir::dyn_cast_or_null<mlir::stablehlo::IotaOp>(
      PeelAliases(op->getOperand(1)).getDefiningOp());
  if (!iota || static_cast<int64_t>(iota.getIotaDimension()) != dim)
    return std::nullopt;

  // A value defined in the body by `name`, aliases looked through, or null.
  auto def = [&](mlir::Value v, llvm::StringRef name) -> mlir::Operation* {
    mlir::Operation* d = PeelAliases(v).getDefiningOp();
    if (d == nullptr || d->getBlock() != &body ||
        d->getName().getStringRef() != name)
      return nullptr;
    return d;
  };
  // `v` is `compare d, a, b` in the plain order (either operand order when
  // the direction is symmetric).
  auto is_cmp = [&](mlir::Value v, Dir d, mlir::Value a, mlir::Value b) {
    auto c = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
        def(v, "stablehlo.compare"));
    if (!c || c.getComparisonDirection() != d ||
        CompareOrderOf(c) != CompareOrder::kPlain)
      return false;
    const mlir::Value l = PeelAliases(c.getLhs());
    const mlir::Value r = PeelAliases(c.getRhs());
    if (l == a && r == b) return true;
    return (d == Dir::EQ || d == Dir::NE) && l == b && r == a;
  };
  // `v` is `name x, y` for a commutative `name`, the pair matched by
  // `first`/`second` in either order.
  auto is_comm = [&](mlir::Value v, llvm::StringRef name,
                     const std::function<bool(mlir::Value)>& first,
                     const std::function<bool(mlir::Value)>& second) {
    mlir::Operation* d = def(v, name);
    if (d == nullptr || d->getNumOperands() != 2) return false;
    const mlir::Value x = d->getOperand(0), y = d->getOperand(1);
    return (first(x) && second(y)) || (first(y) && second(x));
  };
  // `v` is `select p, on_true, on_false`, and its predicate.
  auto select_of = [&](mlir::Value v, mlir::Value on_true,
                       mlir::Value on_false) -> std::optional<mlir::Value> {
    mlir::Operation* d = def(v, "stablehlo.select");
    if (d == nullptr || d->getNumOperands() != 3 ||
        PeelAliases(d->getOperand(1)) != on_true ||
        PeelAliases(d->getOperand(2)) != on_false)
      return std::nullopt;
    return d->getOperand(0);
  };

  // jax's orientation only: the accumulator pair (XLA's first) is `op`.
  const mlir::Value v = body.getArgument(0), i = body.getArgument(1);
  const mlir::Value av = body.getArgument(2), ai = body.getArgument(3);
  // pick_op_val, for one direction.
  auto pick_val = [&](mlir::Value p, Dir d) {
    return is_comm(
        p, "stablehlo.or",
        [&](mlir::Value x) { return is_cmp(x, d, v, av); },
        [&](mlir::Value x) { return is_cmp(x, Dir::NE, v, v); });
  };
  std::optional<mlir::Value> p = select_of(ret->getOperand(0), v, av);
  std::optional<mlir::Value> q = select_of(ret->getOperand(1), i, ai);
  if (!p.has_value() || !q.has_value()) return std::nullopt;
  for (Dir d : {Dir::GT, Dir::LT}) {
    if (!pick_val(*p, d)) continue;
    const bool tie = is_comm(
        *q, "stablehlo.or",
        [&](mlir::Value x) { return pick_val(x, d); },
        [&](mlir::Value x) {
          return is_comm(
              x, "stablehlo.and",
              [&](mlir::Value y) { return is_cmp(y, Dir::EQ, v, av); },
              [&](mlir::Value y) { return is_cmp(y, Dir::LT, i, ai); });
        });
    if (!tie) continue;
    const bool is_max = d == Dir::GT;
    // The inits: the value's identity for this direction, and index 0.
    mlir::DenseElementsAttr iinit = SplatAttr(op->getOperand(3));
    if (!iinit || !(*iinit.getValues<llvm::APInt>().begin()).isZero())
      return std::nullopt;
    if (!IsOrderIdentity(op->getOperand(2), vel, is_max)) return std::nullopt;
    return is_max;
  }
  return std::nullopt;
}

// The value inits `MatchSelectGather` accepts: the order identity, or what
// jax's `_select_and_gather_add_lowering` actually writes,
// `np.array(-inf if GE else inf, dtype)`, converted to the grid.  Where the
// grid has infinities that IS the identity; on a grid with neither infinities
// nor NaNs (f4E2M1FN, the f6 types) the conversion saturates to the largest
// finite value of that sign, the identity again; but on a grid with NaNs and
// no infinities -- f8E4M3FN (0xFF / 0x7F), the FNUZ types (0x80) and the
// unsigned f8E8M0FNU (0xFF), which `IsOrderIdentity` rejects outright -- it is
// a NaN.  A NaN init loses to every element just as the identity does: XLA
// folds the init as the accumulator, `compare GE|LE, NaN, ky` is false, so
// the first element replaces it.  Any NaN, of any sign or payload, since none
// is ever seen.  (A padded window's pad positions hold the init too; the
// arm's argmax / argmin, MLX's arg-reduce, compares with `>` / `<` and so
// never picks a NaN pad either.)  Accepted here only, not in
// `IsOrderIdentity`, which also gates jax's argmax, whose init on these
// grids is `finfo.min` and whose reducer lets a NaN accumulator WIN.
bool IsSelectGatherInit(mlir::Value init, mlir::Type el, bool is_max) {
  if (IsOrderIdentity(init, el, is_max)) return true;
  auto ft = mlir::dyn_cast<mlir::FloatType>(el);
  if (!ft) return false;
  const llvm::fltSemantics& sem = ft.getFloatSemantics();
  if (llvm::APFloat::semanticsHasInf(sem) ||
      !llvm::APFloat::semanticsHasNaN(sem))
    return false;
  mlir::DenseElementsAttr a = SplatAttr(init);
  return a && (*a.getValues<llvm::APFloat>().begin()).isNaN();
}

// Is `rw` jax's select_and_gather_add -- `windowed_reductions.py`
// `_select_and_gather_add_lowering`, the max-pool JVP -- and is its select a
// max (true) or a min (false)?  The arm this answers for never runs the body:
// per window it picks the FIRST element holding the max (min) of the first
// operand and returns that element's pair.  XLA folds jax's reducer with the
// accumulator pair first,
//
//   ^bb0(%kx, %vx, %ky, %vy):
//     %w = compare GE|LE, %kx, %ky        which = select_prim(kx, ky), FLOAT
//     return (select %w, %kx, %ky), (select %w, %vx, %vy)
//
// so a tie keeps the accumulator: the first element of the window.  That is
// the arm's reduction only for this body -- one compare in the plain order
// picking BOTH outputs, the accumulator on true -- with a value init every
// element beats (`IsSelectGatherInit`: the identity, or jax's NaN on an
// infinity-free grid).  A strict GT moves to the LAST tied element, swapped
// selects pick the other pair, a winning init is never seen by the arm: the
// generic fold, which runs the body, computes those.  Aliases are looked
// through (under `jax.set_mesh` jax wraps the body's values in
// `sdy.sharding_constraint`).
std::optional<bool> MatchSelectGather(mlir::stablehlo::ReduceWindowOp rw) {
  using Dir = mlir::stablehlo::ComparisonDirection;
  mlir::Operation* op = rw.getOperation();
  if (op->getNumOperands() != 4 || op->getNumResults() != 2)
    return std::nullopt;
  if (rw.getBody().getBlocks().size() != 1) return std::nullopt;
  mlir::Block& body = rw.getBody().front();
  if (body.getNumArguments() != 4 || body.empty()) return std::nullopt;
  mlir::Operation* ret = &body.back();
  if (ret->getNumOperands() != 2) return std::nullopt;
  const mlir::Value kx = body.getArgument(0), vx = body.getArgument(1);
  const mlir::Value ky = body.getArgument(2), vy = body.getArgument(3);
  // `r` is `select %w, on_true, on_false`: its compare `%w`, or null.
  auto picked_by = [&](mlir::Value r, mlir::Value on_true,
                       mlir::Value on_false) -> mlir::Operation* {
    mlir::Operation* d = PeelAliases(r).getDefiningOp();
    if (d == nullptr || d->getBlock() != &body ||
        d->getName().getStringRef() != "stablehlo.select" ||
        d->getNumOperands() != 3 ||
        PeelAliases(d->getOperand(1)) != on_true ||
        PeelAliases(d->getOperand(2)) != on_false)
      return nullptr;
    mlir::Operation* w = PeelAliases(d->getOperand(0)).getDefiningOp();
    return w != nullptr && w->getBlock() == &body ? w : nullptr;
  };
  mlir::Operation* w = picked_by(ret->getOperand(0), kx, ky);
  if (w == nullptr || picked_by(ret->getOperand(1), vx, vy) != w)
    return std::nullopt;
  auto cmp = mlir::dyn_cast<mlir::stablehlo::CompareOp>(w);
  if (!cmp || CompareOrderOf(cmp) != CompareOrder::kPlain ||
      PeelAliases(cmp.getLhs()) != kx || PeelAliases(cmp.getRhs()) != ky)
    return std::nullopt;
  const Dir d = cmp.getComparisonDirection();
  if (d != Dir::GE && d != Dir::LE) return std::nullopt;
  const bool is_max = d == Dir::GE;
  auto vt = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  if (!vt ||
      !IsSelectGatherInit(op->getOperand(2), vt.getElementType(), is_max))
    return std::nullopt;
  return is_max;
}

absl::Status Lowering::LowerReduce(mlir::Operation* op) {
  auto red = mlir::dyn_cast<mlir::stablehlo::ReduceOp>(op);
  if (!red) return Decline("stablehlo.reduce in an unexpected form");
  const size_t n = op->getNumOperands() / 2;
  if (n * 2 != op->getNumOperands()) return Decline("reduce operand arity");
  std::vector<int64_t> dims(red.getDimensions().begin(),
                            red.getDimensions().end());
  if (red.getBody().getBlocks().size() != 1)
    return Decline("a reduce with a multi-block body");
  mlir::Block& body = red.getBody().front();

  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }

  // XLA:CPU's AlgebraicSimplifier (HandleReduce) replaces a reduce whose
  // result has as many elements as its operand -- every reduced dim of
  // extent 1, or no dim reduced at all -- by a RESHAPE of each operand,
  // dropping the body and the init, on the assumption that the init is the
  // body's identity.  For an init that is not (any lax.reduce init;
  // jnp.max / jnp.min of an int1, whose iinfo bound is the PREDICATE
  // true / false) that changes the answer, and jax-CPU's answer is the bar:
  // so the same fold, statically, for every body -- on the integer and
  // predicate types for every operand, and on a FLOAT or COMPLEX operand
  // only where `FoldIsCpuInput` holds (the program argument moved: XLA's
  // reshape of it and Metal's carry the same bits).  Over anything else --
  // a computed value, a constant, a loop carry -- CPU's x can differ from
  // Metal's at a signed zero or a denormal where 0.11.9's init op x on
  // Metal matched it (jnp.sum(jnp.clip(x, 0, 1), -1) of x = [[-0.]] is +0
  // on CPU, the fold -0, 0.11.9 +0), so the arms below compute init op x
  // there as 0.11.9 did -- for every body, a max, min or product and a
  // non-identity init included (`FoldIsCpuInput` says why).  An empty
  // operand is left to the arms below -- XLA broadcasts the init there
  // before this rule is reached, which is what the executor does too.
  if (op->getNumResults() == n) {
    bool same_count = true;
    for (size_t i = 0; i < n && same_count; i++) {
      auto it = mlir::dyn_cast<mlir::RankedTensorType>(
          op->getOperand(i).getType());
      auto rt = mlir::dyn_cast<mlir::RankedTensorType>(
          op->getResult(i).getType());
      same_count = it && rt && it.hasStaticShape() && rt.hasStaticShape() &&
                   it.getElementType() == rt.getElementType() &&
                   it.getNumElements() > 0 &&
                   it.getNumElements() == rt.getNumElements() &&
                   (mlir::isa<mlir::IntegerType>(it.getElementType()) ||
                    FoldIsCpuInput(ctx_->module, op->getOperand(i), inline_ops_));
    }
    if (same_count) {
      ASSIGN_OR_RETURN(int op_reshape, Opcode("stablehlo.reshape"));
      for (size_t i = 0; i < n; i++) {
        ASSIGN_OR_RETURN(std::vector<int64_t> shape, Dims(op->getResult(i)));
        std::vector<int64_t> attrs{static_cast<int64_t>(shape.size())};
        attrs.insert(attrs.end(), shape.begin(), shape.end());
        std::vector<int> outs{Bind(op->getResult(i))};
        // Every operand shares operand 0's shape and every result result
        // 0's, so the reshape's own taint rule reads them off the reduce.
        TaintResults(op, "stablehlo.reshape", {ins[i]}, outs);
        Emit(op_reshape, {ins[i]}, std::move(outs), std::move(attrs),
             std::nullopt, ValueBytes(op->getResult(i)));
      }
      return absl::OkStatus();
    }
  }

  // The order of the tests is the Python handler's: the single-operand
  // monoid first, then the (values, indices) pair jax lowers argmax/argmin
  // to.  Anything else is `_generic_reduce`, which runs the body block on
  // whole arrays as a sub-Program.  The monoid arm names its reduction by the
  // body's op and never runs the body, so the body must BE that op over both
  // arguments (`BinaryBodyOp`): `max(b, b)` or `a + a` is not a max or a
  // sum (lax.reduce([1, 2, 3], 0, lambda a, b: a + a) is 0 on XLA:CPU, and
  // was the sum 6 here), and only the generic fold computes it.
  mlir::Operation* monoid = n == 1 ? BinaryBodyOp(body) : nullptr;
  if (monoid != nullptr) {
    std::optional<int64_t> kind =
        ReduceKind(View(monoid->getName().getStringRef()),
                   IsBoolElement(op->getOperand(0)));
    if (kind.has_value()) {
      if (op->getNumResults() != 1)
        return Decline("a monoid reduce with several results");
      std::vector<int64_t> attrs{*kind, static_cast<int64_t>(dims.size())};
      attrs.insert(attrs.end(), dims.begin(), dims.end());
      const int out = Bind(op->getResult(0));
      Emit(OpcodeTable().at("stablehlo.reduce"), std::move(ins), {out},
           std::move(attrs), std::nullopt, ResultBytes(op));
      return absl::OkStatus();
    }
  }

  if (n == 2 && dims.size() == 1 && !IsBoolElement(op->getOperand(0)) &&
      op->getNumResults() == 2) {
    // The arm never lowers the body: it is taken only for the reducer it
    // implements, checked op for op (`MatchArgMinMax`).
    if (std::optional<bool> is_max = MatchArgMinMax(red, dims[0])) {
      std::vector<int> outs{Bind(op->getResult(0)), Bind(op->getResult(1))};
      Emit(OpcodeTable().at("stablehlo.reduce.arg_pair"), std::move(ins),
           std::move(outs), {*is_max ? 1 : 0, dims[0]}, std::nullopt,
           ResultBytes(op));
      return absl::OkStatus();
    }
  }
  // _generic_reduce: any associative body, any arity.  The reduced dims move
  // to one trailing axis and the body combines the two halves of it until one
  // element is left, then folds the init in.  Everything the Python version
  // derives from the arrays is static here; the BODY is the one thing that is
  // not, so it becomes a sub-Program.
  if (op->getNumResults() != n) return Decline("generic reduce result count");
  ASSIGN_OR_RETURN(std::vector<int64_t> src, Dims(op->getOperand(0)));
  ASSIGN_OR_RETURN(GenericBody gb,
                   LowerGenericBody(n, dims, body,
                                    static_cast<int64_t>(src.size())));
  ins.insert(ins.end(), gb.caps.begin(), gb.caps.end());
  std::vector<int> outs;
  for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));
  TaintFromAll(ins, outs);
  std::vector<DumpNode> dumps;
  if (kDumpTape) dumps.push_back(std::move(gb.dump));
  ASSIGN_OR_RETURN(int opcode, Opcode("stablehlo.reduce.generic"));
  const int64_t body_tape = gb.tape_cost;
  Emit(opcode, std::move(ins), std::move(outs), std::move(gb.attrs),
       std::nullopt, ResultBytes(op), {std::move(gb.program)},
       std::move(dumps));
  entries_.back().trace_cost = body_tape;   // T2: as BlockCost, body once
  return absl::OkStatus();
}

// tape.py `_generic_reduce_attrs`.  The body's own arguments are the 2n
// (accumulator, element) pairs; the values it reads from enclosing scopes ride
// as extra operands after the op's, which is where the handler looks for them.
absl::StatusOr<Lowering::GenericBody> Lowering::LowerGenericBody(
    size_t n, const std::vector<int64_t>& dims, mlir::Block& body,
    int64_t rank) {
  for (int64_t d : dims)
    if (d < 0 || d >= rank) return Decline("reduce dimension out of range");
  std::vector<int64_t> keep;
  for (int64_t i = 0; i < rank; i++)
    if (std::find(dims.begin(), dims.end(), i) == dims.end()) keep.push_back(i);
  if (body.getNumArguments() != 2 * n) return Decline("reduce body arity");
  ASSIGN_OR_RETURN(Region region, LowerRegion(body));
  if (region.outputs.size() != n) return Decline("reduce body result count");

  GenericBody out;
  out.attrs.push_back(static_cast<int64_t>(n));
  out.attrs.push_back(static_cast<int64_t>(keep.size()));
  out.attrs.insert(out.attrs.end(), keep.begin(), keep.end());
  out.attrs.push_back(static_cast<int64_t>(dims.size()));
  out.attrs.insert(out.attrs.end(), dims.begin(), dims.end());
  out.attrs.push_back(static_cast<int64_t>(region.caps.size()));
  out.caps = std::move(region.caps);
  out.program = std::move(region.program);
  out.tape_cost = region.tape_cost;
  out.dump = std::move(region.dump);
  return out;
}

// tape.py `_lower_reduce_window`: ops/reduction.py `_reduce_window` with its
// three arms resolved.  The cum-op peephole (jax lowers cumsum and friends as
// a full-width window with prefix padding), the windowed reduction over an
// as_strided view, and -- where the body is neither a monoid nor the single
// compare of select_and_gather_add -- the generic pairwise reduce over the
// window axis, whose body becomes a sub-Program.
absl::Status Lowering::LowerReduceWindow(mlir::Operation* op) {
  auto rw = mlir::dyn_cast<mlir::stablehlo::ReduceWindowOp>(op);
  if (!rw) return Decline("stablehlo.reduce_window in an unexpected form");
  const size_t n = op->getNumOperands() / 2;
  if (n * 2 != op->getNumOperands())
    return Decline("reduce_window operand arity");
  if (op->getNumResults() != n) return Decline("reduce_window result count");
  ASSIGN_OR_RETURN(std::vector<int64_t> src, Dims(op->getOperand(0)));
  const int64_t rank = static_cast<int64_t>(src.size());
  const std::vector<int64_t> ones(static_cast<size_t>(rank), 1);
  std::vector<int64_t> wd = OptI64List(op, "window_dimensions", ones);
  std::vector<int64_t> strides = OptI64List(op, "window_strides", ones);
  std::vector<int64_t> bdil = OptI64List(op, "base_dilations", ones);
  std::vector<int64_t> wdil = OptI64List(op, "window_dilations", ones);
  std::vector<std::pair<int64_t, int64_t>> pad(static_cast<size_t>(rank),
                                               {0, 0});
  if (auto pa = op->getAttrOfType<mlir::DenseIntElementsAttr>("padding")) {
    std::vector<int64_t> flat;
    for (const llvm::APInt& v : pa.getValues<llvm::APInt>())
      flat.push_back(v.getSExtValue());
    if (static_cast<int64_t>(flat.size()) != 2 * rank)
      return Decline("reduce_window padding rank");
    for (int64_t i = 0; i < rank; i++)
      pad[static_cast<size_t>(i)] = {flat[2 * i], flat[2 * i + 1]};
  }
  if (static_cast<int64_t>(wd.size()) != rank ||
      static_cast<int64_t>(strides.size()) != rank ||
      static_cast<int64_t>(bdil.size()) != rank ||
      static_cast<int64_t>(wdil.size()) != rank)
    return Decline("reduce_window attribute rank");
  for (int64_t s : strides)
    if (s < 1) return Decline("reduce_window stride or dilation");
  for (int64_t d : wdil)
    if (d < 1) return Decline("reduce_window stride or dilation");
  if (rw.getBody().getBlocks().size() != 1)
    return Decline("a reduce_window with a multi-block body");
  mlir::Block& body = rw.getBody().front();
  // The cumulative and monoid arms name their reduction by the body's op and
  // never run the body: only a body that IS that op over both arguments
  // qualifies (`BinaryBodyOp`, as in `LowerReduce`; identity aliases looked
  // through, so a body jax wraps in `sdy.sharding_constraint` under an
  // explicit mesh still qualifies -- they compute the same values whatever
  // the aliases).  The unit-window fold below reproduces an XLA:CPU rule on
  // the body's SPELLING instead, and asks for the body as that rule sees it:
  // sharding annotations, which XLA:CPU strips before it simplifies, looked
  // through, and nothing else -- not an `optimization_barrier` or a
  // `LayoutConstraint`, which XLA:CPU keeps there (`unit_op`).
  mlir::Operation* monoid = n == 1 ? BinaryBodyOp(body) : nullptr;
  mlir::Operation* unit_op =
      n == 1 ? BinaryBodyOp(body, /*sharding_only=*/true) : nullptr;

  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }
  auto emit = [&](std::vector<int64_t> attrs,
                  std::vector<std::shared_ptr<Program>> regions,
                  std::vector<DumpNode> dumps,
                  bool taint_all, int64_t trace_cost = 0) -> absl::Status {
    std::vector<int> outs;
    for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));
    if (taint_all) TaintFromAll(ins, outs);
    ASSIGN_OR_RETURN(int opcode, Opcode("stablehlo.reduce_window"));
    Emit(opcode, ins, std::move(outs), std::move(attrs), std::nullopt,
         ResultBytes(op), std::move(regions), std::move(dumps));
    entries_.back().trace_cost = trace_cost;   // T2: as BlockCost, body once
    return absl::OkStatus();
  };

  // Whether every result has its operand's element type -- the condition
  // for either fold below to hand an operand back as the result.  A
  // promotable reduce_window (the spec allows, say, a bf16 operand with an
  // f32 init, body and result; jax never emits one) keeps the arms below.
  bool same_types = true;
  for (size_t i = 0; i < n && same_types; i++) {
    auto it = mlir::dyn_cast<mlir::RankedTensorType>(
        op->getOperand(i).getType());
    auto rt = mlir::dyn_cast<mlir::RankedTensorType>(
        op->getResult(i).getType());
    same_types = it && rt && it.getElementType() == rt.getElementType();
  }

  // XLA:CPU's AlgebraicSimplifier (HandleReduceWindow) hands a RANK-0
  // reduce_window's operands straight back, whatever the body: the window is
  // empty of dims, and the init -- assumed the identity -- is dropped.  The
  // same here, statically, so that a non-identity init gives jax-CPU's
  // answer (x, not body(init, x)) -- on a FLOAT or COMPLEX operand only
  // where `FoldIsCpuInput` holds, for the reasons it gives (CPU's x of a
  // computed scalar or a constant is not always Metal's x, and 0.11.9's
  // body(init, x) matched it there).  Otherwise the arms below compute
  // body(init, x), 0.11.9's answer.
  bool rank0_fold = rank == 0 && same_types;
  for (size_t i = 0; i < n && rank0_fold; i++) {
    rank0_fold = mlir::isa<mlir::IntegerType>(
                     mlir::cast<mlir::ShapedType>(op->getOperand(i).getType())
                         .getElementType()) ||
                 FoldIsCpuInput(ctx_->module, op->getOperand(i), inline_ops_);
  }
  if (rank0_fold) {
    ASSIGN_OR_RETURN(int op_reshape, Opcode("stablehlo.reshape"));
    for (size_t i = 0; i < n; i++) {
      ASSIGN_OR_RETURN(std::vector<int64_t> other, Dims(op->getOperand(i)));
      if (!other.empty())
        return Decline("reduce_window inputs of different shapes");
      std::vector<int> outs{Bind(op->getResult(i))};
      TaintResults(op, "stablehlo.reshape", {ins[i]}, outs);
      Emit(op_reshape, {ins[i]}, std::move(outs), {0}, std::nullopt,
           ValueBytes(op->getResult(i)));
    }
    return absl::OkStatus();
  }

  // A window of ONE element everywhere: every output is body(init, x) of
  // its own input, x itself for an identity init.  XLA:CPU's 1x1-window
  // rule (HandleReduceWindow: window size 1, no stride, no base or WINDOW
  // dilation -- a window dilation of a one-element window is still a
  // dilation to XLA, and turns the rule off -- and an add / min / max body
  // of the two parameters) rewrites it to op(x, init), which its add /
  // max / min rules reduce to x: so a -0 survives where computing x + 0
  // would make it +0 (jnp.cumsum over a length-1 axis is the common case),
  // and a denormal survives where FTZ arithmetic would flush it.  That holds
  // only where `CpuUnitWindowIsInput` says so -- not for bf16 or any
  // narrower float, which XLA:CPU upcasts before the rule can fire, and not
  // for a product of an f32 or a complex -- and only for an identity init,
  // and, for a float or complex sum, only for an init of +0 bit for bit
  // (`IsPositiveZeroInit`: XLA drops the add for no other zero) and only
  // over the program argument moved
  // (`FoldIsCpuInput`: it rules out an early return before the rule -- the
  // operand seen as the broadcast of a run-time scalar, jnp.full of a
  // traced value, a sum's cotangent --, a computed x on which Metal and
  // CPU can disagree at zero and among the denormals, and a literal XLA
  // canonicalizes); everywhere else the windowed arm computes body(init,
  // x), 0.11.9's answer, and CPU's wherever CPU computes the window.  (A
  // maximum, a minimum and the f16 product keep the fold on every operand:
  // the fold and their windowed arm with an identity init, max(-inf, x) /
  // 1 * x, match CPU on the same rows -- measured over computed, constant
  // and uniform operands in ~/.cache/metaljax-bench/logs/jax0120/int1/
  // round5/probe-logs/probe_r5ftz-*.log, group C of int1-review5-semantics/
  // logs/probe_rv5-*.log and int1/round5/r5b/table3-*.log.)  Where the fold
  // applies it is a static reshape, like the same-count reduce.  A rank-0
  // window the fold above declined reaches this one as a window of one
  // element, under the same rule.  (A PADDED unit window is the same rule
  // plus a pad of the init on CPU; that is not reproduced -- the windowed
  // arm reads init + x there.)  The body test is the rule's own (`unit_op`):
  // its pattern -- `Match(root, AddAnyOrder(Parameter(0), Parameter(1)))`
  // and the like -- reads the body as it stands once XLA:CPU has stripped
  // its sharding annotations, so an `optimization_barrier` anywhere in it
  // (`optimization_barrier(a + b)`, `optimization_barrier(a) + b`, a barrier
  // of the pair) or a `LayoutConstraint` turns the rule off, CPU computes
  // init op x, and the fold declines too: the windowed arm computes
  // body(init, x) there, as CPU does and as 0.11.9 did
  // (~/.cache/metaljax-bench/logs/jax0120/int1port/review1-fidelity/logs/
  // probe_fid_optbar-*.log; a lambda body under an explicit mesh, its
  // arguments and result wrapped in `sdy.sharding_constraint`, still folds:
  // probe_fid_mesh-*.log there).
  bool unit_window = unit_op != nullptr && same_types;
  for (int64_t i = 0; i < rank && unit_window; i++) {
    const size_t k = static_cast<size_t>(i);
    unit_window = wd[k] == 1 && strides[k] == 1 && bdil[k] == 1 &&
                  wdil[k] == 1 && pad[k].first == 0 && pad[k].second == 0;
  }
  if (unit_window) {
    std::optional<int64_t> kind =
        ReduceKind(View(unit_op->getName().getStringRef()),
                   IsBoolElement(op->getOperand(0)));
    auto et = mlir::cast<mlir::RankedTensorType>(op->getOperand(0).getType())
                  .getElementType();
    if (kind.has_value() && CpuUnitWindowIsInput(et, *kind) &&
        IsIdentityInit(op->getOperand(1), *kind) &&
        (*kind != 0 || mlir::isa<mlir::IntegerType>(et) ||
         (IsPositiveZeroInit(op->getOperand(1)) &&
          FoldIsCpuInput(ctx_->module, op->getOperand(0), inline_ops_)))) {
      ASSIGN_OR_RETURN(int op_reshape, Opcode("stablehlo.reshape"));
      ASSIGN_OR_RETURN(std::vector<int64_t> shape, Dims(op->getResult(0)));
      std::vector<int64_t> attrs{static_cast<int64_t>(shape.size())};
      attrs.insert(attrs.end(), shape.begin(), shape.end());
      std::vector<int> outs{Bind(op->getResult(0))};
      TaintResults(op, "stablehlo.reshape", {ins[0]}, outs);
      Emit(op_reshape, {ins[0]}, std::move(outs), std::move(attrs),
           std::nullopt, ValueBytes(op->getResult(0)));
      return absl::OkStatus();
    }
  }

  // The cumulative pattern, recognized exactly as the handler does: one axis
  // of full width, padded on one side by width-1, everything else trivial.
  //
  // The scan runs over the operand alone, and the init is folded into the
  // result ONCE -- which is XLA:CPU's answer, and not the spec's: CPU skips a
  // window's padding rather than reading it as init values, so for a sum
  // with init 1 it returns cumsum(x) + 1 where the StableHLO spec would add
  // the 1 once per padded position too.  (Past 16 elements XLA:CPU's
  // ReduceWindowRewriter tiles the scan and folds a non-identity sum or
  // product init in once per tile level as well; that size-dependent
  // answer is not reproduced.  The windowed arms below keep the spec's
  // reading -- see there -- so a sum or product scan with a non-identity
  // init is one shape where the two arms of this plugin disagree.)  When
  // the init is a constant identity -- every cumsum / cumprod / cummax /
  // cummin jax emits, bar the predicate bounds of an int1 and float8_e8m0fnu's
  // NaN -- there is nothing to fold, and the entry says so.
  //
  // NOT the same answer as the windowed arms for NaN DATA in a max / min
  // scan: MLX's cummax / cummin (0.32 and the vendored fork as of 0.12.0)
  // drop a NaN -- [1, nan, 0, 2] scans to [1, 1, 1, 2], and a leading NaN to
  // -inf / +inf -- where XLA and every windowed arm here propagate it.
  // Pre-existing silent wrongness in MLX's scan kernel, pinned as strict
  // xfails in tests/test_reduction.py and fixed in the fork (item 'cumnan'),
  // not here: a plugin-side fix is per-element work on the scan.
  // (`MatchCumulativeWindow`, which `WindowOpDecision` reads too: the cost
  // walk charges this entry as the one scan it is.)
  if (std::optional<CumWindow> cw =
          MatchCumulativeWindow(op, src, wd, strides, bdil, wdil, pad)) {
    const int64_t fold = IsIdentityInit(op->getOperand(1), cw->kind) ? 0 : 1;
    return emit({0, cw->kind, cw->axis, cw->reverse ? 1 : 0, fold}, {}, {},
                false);
  }

  for (size_t i = 1; i < n; i++) {
    ASSIGN_OR_RETURN(std::vector<int64_t> other, Dims(op->getOperand(i)));
    if (other != src) return Decline("reduce_window inputs of different shapes");
  }
  std::optional<WindowDecision> dec = WindowOpDecision(op);
  if (!dec.has_value()) return Decline("reduce_window in an unexpected form");
  ASSIGN_OR_RETURN(WindowPlanOut plan,
                   BuildWindowPlan(rank, src, wd, strides, bdil, wdil, pad,
                                   dec->slabs));
  std::vector<int64_t> attrs{1, static_cast<int64_t>(n)};
  attrs.insert(attrs.end(), plan.attrs.begin(), plan.attrs.end());
  // Whether a window can cover a HOLE -- a padded position or a base-dilation
  // gap -- which is where the spec's reading and XLA:CPU's differ
  // (`kSkipWindowHoles`).  Static, so the prototype's modes below are never
  // emitted for a window without one.
  bool holes = false;
  for (int64_t i = 0; i < rank; i++) {
    const size_t k = static_cast<size_t>(i);
    holes = holes || pad[k].first > 0 || pad[k].second > 0 || bdil[k] > 1;
  }

  if (n >= 2) {
    // select_and_gather_add: one compare on the first pair picks a single
    // window element for both outputs.  Read, never run, so only jax's exact
    // body is this arm's (`MatchSelectGather`): any other -- a TOTALORDER or
    // strict compare, swapped selects, a winning init -- is the generic fold
    // below, which lowers the body (TOTALORDER through `LowerCompare`'s keys).
    if (std::optional<bool> is_max = MatchSelectGather(rw)) {
      // [1, is_max, fold]: fold 1 / 2 is XLA's select loop over the window
      // offsets, sequential / one dimension at a time (`DecideWindow`); 0
      // the argmax over the materialized windows.
      attrs.push_back(1);
      attrs.push_back(*is_max ? 1 : 0);
      attrs.push_back(dec->fold);
      return emit(std::move(attrs), {}, {}, false, dec->extra_cost);
    }
  } else if (monoid != nullptr) {
    std::optional<int64_t> kind =
        ReduceKind(View(monoid->getName().getStringRef()),
                   IsBoolElement(op->getOperand(0)));
    if (kind.has_value()) {
      // Padding and base-dilation holes hold the init here, as the
      // StableHLO spec (and jax's own numpy reference) has it.  XLA:CPU
      // reads nothing at those positions instead -- a sum with init 1 over
      // a padded window gets the 1 once, not once per padded slot -- but
      // matching that in this arm alone would split it from the generic
      // arm below, which jax's generic JVP rule runs the same window
      // through as a variadic reduce (upstream lax_test
      // testReduceWindowGeneralJVP1/6/7 measured the split), and the
      // generic arm knows no identity to pad with: it would need a
      // per-element validity mask.  Left as it was (Oleg, 2026-11-03),
      // with the mask prototyped behind `kSkipWindowHoles` (mode 3 here:
      // the holes padded with the monoid's identity, the init folded once).
      const bool skip = kSkipWindowHoles && holes &&
                        !IsIdentityInit(op->getOperand(1), *kind);
      if (dec->fold != 0 && !skip) {
        // Mode 5, the fold (`DecideWindow`): [kind, 1 sequential | 2
        // separable, the longest window dimension the separable fold walks
        // offset by offset -- a longer one folds by doubling].
        attrs.push_back(5);
        attrs.push_back(*kind);
        attrs.push_back(dec->fold);
        attrs.push_back(kWindowFoldMax);
        return emit(std::move(attrs), {}, {}, false, dec->extra_cost);
      }
      attrs.push_back(skip ? 3 : 0);
      attrs.push_back(*kind);
      return emit(std::move(attrs), {}, {}, false, dec->extra_cost);
    }
  }

  // Everything else folds the window axis with the body itself.  What that
  // reduce sees is the extracted window VIEW, so its rank is the output rank
  // plus the one flattened window axis, and the reduced dim is that axis.
  const int64_t wrank = static_cast<int64_t>(plan.out_sizes.size()) + 1;
  ASSIGN_OR_RETURN(
      GenericBody gb,
      LowerGenericBody(n, {static_cast<int64_t>(plan.out_sizes.size())}, body,
                       wrank));
  // Mode 4 (`kSkipWindowHoles`, off by default) is the same fold with a
  // validity mask carried through it, so that holes are skipped as on
  // XLA:CPU rather than read as init values.
  attrs.push_back(kSkipWindowHoles && holes ? 4 : 2);
  attrs.insert(attrs.end(), gb.attrs.begin(), gb.attrs.end());
  ins.insert(ins.end(), gb.caps.begin(), gb.caps.end());
  std::vector<DumpNode> dumps;
  if (kDumpTape) dumps.push_back(std::move(gb.dump));
  const int64_t body_tape = gb.tape_cost * dec->body_mult + dec->extra_cost;
  return emit(std::move(attrs), {std::move(gb.program)}, std::move(dumps),
              true, body_tape);
}

// ops/sort.py `_sort`, the arm whose comparator ends in a compare -- which is
// every sort jax emits except the two lexicographic select trees.  Two shapes
// reach here and both are handled: the comparator's two sides ARE the (lhs,
// rhs) block-argument pair (an integer sort, and the `sort(values, iota)` a
// top_k decomposes to), in which case the sort key is an operand and the entry
// is exactly tape.py's; or the sides compute the same KEY function of their
// argument (jax's float canonicalization: -0 -> +0, NaN -> canonical qNaN,
// then a TOTALORDER compare), in which case that chain is lowered into THIS
// frame -- it is scalar elementwise code, so it computes the key of the whole
// operand -- and the entry keys on its output.
absl::Status Lowering::LowerSort(mlir::Operation* op) {
  auto sort = mlir::dyn_cast<mlir::stablehlo::SortOp>(op);
  if (!sort) return Decline("stablehlo.sort in an unexpected form");
  const int64_t dim = sort.getDimension();
  if (sort.getComparator().getBlocks().size() != 1)
    return Decline("a sort with a multi-block comparator");
  mlir::Block& block = sort.getComparator().front();
  std::vector<mlir::Operation*> body;
  for (mlir::Operation& o : block) body.push_back(&o);
  if (body.empty()) return Decline("a sort with an empty comparator");
  mlir::Operation* ret = body.back();
  if (ret->getName().getStringRef() != "stablehlo.return" ||
      ret->getNumOperands() != 1)
    return Decline("sort: comparator must return one value");
  // Identity aliases are looked through everywhere below: under an explicit
  // mesh jax wraps every comparator scalar in `sdy.sharding_constraint`.
  mlir::Value cmp_val = PeelAliases(ret->getOperand(0));
  mlir::Operation* cmp = cmp_val.getDefiningOp();
  if (cmp == nullptr || cmp->getBlock() != &block)
    return Decline("sort: comparator returns an argument");
  auto cmp_op = mlir::dyn_cast<mlir::stablehlo::CompareOp>(cmp);
  if (!cmp_op) {
    // The two lexicographic select trees, recognized STRUCTURALLY
    // (`MatchLexTree`) -- the tree is never evaluated.  Both are ascending,
    // and both mean an execution the one-argsort entry cannot express: the
    // multi-key sort threads a permutation through successive stable
    // argsorts (`kLexSort`), and the complex sort keys on the packed (re, im)
    // pair the comparator would have compared componentwise.
    if (block.getNumArguments() != 2 * op->getNumOperands() ||
        op->getNumResults() != op->getNumOperands())
      return Decline("sort arity");
    for (mlir::Operation* o : Cone(cmp_val, block)) {
      const absl::Status ok = SortTreeOpStatus(o);
      if (!ok.ok()) return Decline(ok.message());
    }
    absl::StatusOr<std::vector<LexKey>> keys = MatchLexTree(op, block, cmp_val);
    if (!keys.ok()) return Decline(keys.status().message());
    // `_sort_key`, per key: the lexicographic arm reads the RAW operand, so
    // whatever the tree's compares mean has to be in the key kind.
    std::vector<int64_t> kinds;
    for (size_t i = 0; i < keys->size(); i++) {
      mlir::Value k = op->getOperand(i);
      const LexKey& key = (*keys)[i];
      const bool raw_total = !key.canon && key.order == CompareOrder::kTotal;
      if (IsComplexElement(k)) {
        if (raw_total)
          return Decline("sort: a raw TOTALORDER tree on a complex key");
        kinds.push_back(3);
      } else if (IsFloatElement(k)) {
        kinds.push_back(raw_total ? 1 : 4);
      } else {
        kinds.push_back(IsBoolElement(k) ? 2 : 0);
      }
    }
    std::vector<int> ins;
    for (mlir::Value v : op->getOperands()) {
      ASSIGN_OR_RETURN(int s, Slot(v));
      ins.push_back(s);
    }
    std::vector<int> outs;
    for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));
    if (kinds.size() == 1) {
      // One sub-key is a bare compare, not a tree, so a one-key tree is a
      // complex key: `_gather_sorted(ins, ins[0], descending=False, dim)`,
      // ONE argsort over `_sort_key`'s complex arm (kind 3).
      if (kinds[0] != 3) return Decline("sort: a one-key comparator tree");
      ASSIGN_OR_RETURN(int opcode, Opcode("stablehlo.sort"));
      Emit(opcode, std::move(ins), std::move(outs), {dim, 0, 0, 3},
           std::nullopt, ResultBytes(op));
      return absl::OkStatus();
    }
    // `_lex_sorted(ins, num_keys, dim)`.
    std::vector<int64_t> attrs{dim, static_cast<int64_t>(kinds.size())};
    attrs.insert(attrs.end(), kinds.begin(), kinds.end());
    ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.lex_sort"));
    Emit(opcode, std::move(ins), std::move(outs), std::move(attrs),
         std::nullopt, ResultBytes(op));
    return absl::OkStatus();
  }
  // The final compare is read for a direction, never lowered (the key chain
  // above it is, through `LowerCompare`).
  if (CompareOrderOf(cmp_op) == CompareOrder::kUnsupported)
    return Decline(absl::StrCat("sort: ", CompareTypeSpelling(cmp_op)));
  const auto d = cmp_op.getComparisonDirection();
  const bool gt = d == mlir::stablehlo::ComparisonDirection::GT;
  if (!gt && d != mlir::stablehlo::ComparisonDirection::LT)
    return Decline("sort: non-strict compare");
  if (block.getNumArguments() != 2 * op->getNumOperands() ||
      op->getNumResults() != op->getNumOperands())
    return Decline("sort arity");

  mlir::Value lhs = PeelAliases(cmp->getOperand(0));
  mlir::Value rhs = PeelAliases(cmp->getOperand(1));
  const std::vector<unsigned> ldeps = ArgDeps(lhs, block);
  const std::vector<unsigned> rdeps = ArgDeps(rhs, block);
  if (ldeps.size() != 1 || rdeps.size() != 1)
    return Decline("sort: comparator mixes operands");
  const unsigned li = ldeps[0], ri = rdeps[0];
  if (ri != li + 1 || li % 2 != 0)
    return Decline("sort comparator args are not an (lhs, rhs) pair");
  const size_t k = static_cast<size_t>(li / 2);
  // Both sides must compute the same key function of their own argument.
  std::string lkey, rkey;
  SerializeKey(lhs, block.getArgument(li), block, &lkey);
  SerializeKey(rhs, block.getArgument(ri), block, &rkey);
  if (lkey != rkey) return Decline("sort: asymmetric comparator");

  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }

  // The key: an operand when the comparator compares the pair directly, and
  // otherwise the chain's output, lowered here as ordinary entries.
  int64_t key_index = static_cast<int64_t>(k);
  mlir::Value key_value = op->getOperand(k);
  if (!mlir::isa<mlir::BlockArgument>(lhs)) {
    // Every argument pair stands for its operand array, exactly as the Python
    // seeds its evaluation environment.
    for (unsigned j = 0; j * 2 < block.getNumArguments(); j++) {
      if (j >= op->getNumOperands()) break;
      ASSIGN_OR_RETURN(int s, Slot(op->getOperand(j)));
      Alias(block.getArgument(2 * j), s);
      if (2 * j + 1 < block.getNumArguments())
        Alias(block.getArgument(2 * j + 1), s);
    }
    // The cone of ops the key depends on, in block order.
    llvm::DenseSet<mlir::Operation*> cone;
    std::vector<mlir::Value> stack{lhs};
    while (!stack.empty()) {
      mlir::Value v = stack.back();
      stack.pop_back();
      mlir::Operation* def = v.getDefiningOp();
      if (def == nullptr || def->getBlock() != &block) continue;
      if (!cone.insert(def).second) continue;
      for (mlir::Value w : def->getOperands()) stack.push_back(w);
    }
    const int64_t chain_bytes = ValueBytes(op->getOperand(k));
    for (mlir::Operation* o : body) {
      if (!cone.contains(o)) continue;
      const absl::string_view name = View(o->getName().getStringRef());
      if (!IsChainOp(name) && !IsIdentityAlias(o))
        return Decline(absl::StrCat("sort: comparator op ", name));
      for (mlir::Value v : o->getOperands())
        if (!IsRank0(v)) return Decline("sort: comparator op is not scalar");
      for (mlir::Value v : o->getResults())
        if (!IsRank0(v)) return Decline("sort: comparator op is not scalar");
      const size_t before = entries_.size();
      RETURN_IF_ERROR(LowerOp(o));
      // The IR says rank 0; what the entry materializes is a whole operand.
      // The flush cadence meters device bytes, so it is told the truth.
      if (name != "stablehlo.constant")
        for (size_t i = before; i < entries_.size(); i++)
          entries_[i].bytes = chain_bytes;
    }
    ASSIGN_OR_RETURN(int key_slot, Slot(lhs));
    key_index = static_cast<int64_t>(ins.size());
    key_value = lhs;
    ins.push_back(key_slot);
  }

  // `_sort_key`'s complex arm packs canonicalized (re, im) order keys into one
  // u64.  Not a `kind` this opcode carries -- and taking the integer arm would
  // sort by raw complex values -- so it declines.
  if (IsComplexElement(key_value)) return Decline("sort on complex");
  // A float key sorts by totalOrder (kind 1) under a TOTALORDER compare --
  // every comparator jax and the top_k decomposition emit.  Under the plain
  // IEEE compare (FLOAT / NOTYPE: hand-written programs) -0 and +0 are EQUAL,
  // so a stable sort keeps them in input order; totalOrder keys would put
  // every -0 first.  Kind 4 canonicalizes before keying (-0 -> +0, one NaN),
  // which is that tie.  (Where IEEE leaves NaNs unordered, kind 4 puts them
  // above +inf: last in an ascending sort, first in a descending one, whose
  // GT inverts the key.)
  int64_t kind = 0;
  if (IsFloatElement(key_value))
    kind = CompareOrderOf(cmp_op) == CompareOrder::kTotal ? 1 : 4;
  else if (IsBoolElement(key_value)) kind = 2;

  std::vector<int> outs;
  for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));
  ASSIGN_OR_RETURN(int opcode, Opcode("stablehlo.sort"));
  Emit(opcode, std::move(ins), std::move(outs),
       {dim, gt ? 1 : 0, key_index, kind}, std::nullopt, ResultBytes(op));
  return absl::OkStatus();
}

// The portable artifact wraps chlo.top_k in a composite. Check the signature
// before bypassing its iota / stable sort / two slices. Unknown forms keep
// their decomposition.
mlir::RankedTensorType TopKInput(mlir::Operation* op, int64_t k) {
  if (op->getNumOperands() != 1 || op->getNumResults() != 2 || k < 1)
    return {};
  auto x = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  if (!x || !x.hasStaticShape() || x.getRank() == 0 ||
      x.getNumElements() == 0 || x.getNumElements() >= (int64_t{1} << 31))
    return {};
  auto type = x.getElementType();
  if (auto integer = mlir::dyn_cast<mlir::IntegerType>(type)) {
    const unsigned bits = integer.getWidth();
    if (integer.isSigned() || (bits != 8 && bits != 16 && bits != 32)) return {};
  } else if (!type.isF32() && !type.isF16() && !type.isBF16()) {
    return {};
  }
  const int64_t width = x.getShape().back();
  // Up to three passes, with width * tile count fitting in a Metal uint.
  if (k >= width || width > (1 << 20)) return {};
  auto shape = llvm::to_vector(x.getShape());
  shape.back() = k;
  if (op->getResult(0).getType() != x.clone(shape) ||
      op->getResult(1).getType() != mlir::RankedTensorType::get(
          shape, mlir::IntegerType::get(op->getContext(), 32)))
    return {};
  return x;
}

absl::Status Lowering::LowerTopK(mlir::Operation* op) {
  auto k_attr = op->getAttrOfType<mlir::IntegerAttr>("k");
  auto composite = mlir::dyn_cast<mlir::stablehlo::CompositeOp>(op);
  if (composite) {
    auto attrs = composite.getCompositeAttributes();
    auto stable = attrs.getAs<mlir::BoolAttr>("is_stable");
    k_attr = attrs.getAs<mlir::IntegerAttr>("k");
    if (composite.getVersion() != 1 || op->getNumRegions() != 0 ||
        attrs.size() != 2 ||
        !stable || !stable.getValue() || !k_attr ||
        !k_attr.getType().isSignlessInteger(64))
      return Inline(op, "decomposition");
  }
  if (!k_attr) return Decline("chlo.top_k without a k");
  const int64_t k = k_attr.getInt();
  auto x = TopKInput(op, k);
  if (composite && !x) return Inline(op, "decomposition");
  if (op->getNumOperands() != 1)
    return Decline("chlo.top_k operand arity");
  if (op->getNumResults() != 2)
    return Decline("top_k does not return (values, indices)");
  if (IsComplexElement(op->getOperand(0))) return Decline("top_k on complex");
  int64_t kind = 0;
  if (IsFloatElement(op->getOperand(0))) kind = 1;
  else if (IsBoolElement(op->getOperand(0))) kind = 2;
  // Selection takes one reduction per winner. At larger k, sort the
  // indices once and slice them before gathering values.
  bool select = false;
  if (x) {
    const int width = x.getShape().back();
    if (k <= (width < 256 ? 16 : 32))
      select = prove_small_top_k(*MxDtypeOf(x.getElementType()), width, k,
                                 x.getNumElements() / width);
  }
  ASSIGN_OR_RETURN(int slot, Slot(op->getOperand(0)));
  std::vector<int> outs{Bind(op->getResult(0)), Bind(op->getResult(1))};
  ASSIGN_OR_RETURN(int opcode, Opcode("chlo.top_k"));
  Emit(opcode, {slot}, std::move(outs), {k, kind, select}, std::nullopt,
       ResultBytes(op));
  return absl::OkStatus();
}

// tape.py `_lower_rng`: ops/rng.py `_rng_bit_generator`, whose whole schedule
// is static.  How many philox blocks are consumed, where a threefry output
// shape splits in half, which halves are sliced back down, whether the state
// arrives as four u32 words or two u64 ones -- all of it follows from the
// result type and the state's type, so it is resolved here and the C++ handler
// is the arithmetic only.  Bit-exactness against the Python engine (and so
// against XLA) is the whole point of the family, so nothing here rounds a
// shape differently: every expression below is copied from the handler.
absl::Status Lowering::LowerRng(mlir::Operation* op) {
  auto rng = mlir::dyn_cast<mlir::stablehlo::RngBitGeneratorOp>(op);
  if (!rng) return Decline("stablehlo.rng_bit_generator in an unexpected form");
  if (op->getNumResults() != 2)
    return Decline("rng_bit_generator result count");
  const bool threefry =
      rng.getRngAlgorithm() == mlir::stablehlo::RngAlgorithm::THREE_FRY;

  std::optional<std::string> st_el = ElementName(op->getOperand(0));
  ASSIGN_OR_RETURN(std::vector<int64_t> st_shape, Dims(op->getOperand(0)));
  int64_t state_u32;
  if (st_el == "ui32" && st_shape == std::vector<int64_t>{4}) {
    state_u32 = 1;
  } else if (st_el == "ui64" && st_shape == std::vector<int64_t>{2}) {
    state_u32 = 0;
  } else {
    return Decline(absl::StrCat("rng_bit_generator state ",
                                st_el.has_value() ? *st_el : "<unknown>"));
  }

  std::optional<std::string> out_el = ElementName(op->getResult(1));
  ASSIGN_OR_RETURN(std::vector<int64_t> out_shape, Dims(op->getResult(1)));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(1)));
  int64_t width = 0;
  if (out_el == "ui8" || out_el == "i8") width = 8;
  else if (out_el == "ui16" || out_el == "i16") width = 16;
  else if (out_el == "ui32" || out_el == "i32") width = 32;
  else if (out_el == "ui64" || out_el == "i64") width = 64;
  else
    return Decline(absl::StrCat("rng_bit_generator output ",
                                out_el.has_value() ? *out_el : "<unknown>"));
  std::optional<int> unsigned_code =
      CodeForName(width == 8 ? "ui8"
                             : (width == 16 ? "ui16"
                                            : (width == 32 ? "ui32" : "ui64")));
  if (!unsigned_code.has_value())
    return Decline("rng_bit_generator unsigned dtype");

  const int64_t n = Product(out_shape);
  std::vector<int64_t> attrs{threefry ? 1 : 0, state_u32, out_code,
                             *unsigned_code,
                             static_cast<int64_t>(out_shape.size())};
  attrs.insert(attrs.end(), out_shape.begin(), out_shape.end());

  if (threefry) {
    if (width > 32) return Decline("rng_bit_generator THREE_FRY 64-bit");
    // `_threefry_bits`: one block per half-element pair, the output shape
    // split at the first even dim (else the largest).
    std::vector<int64_t> dims = out_shape;
    const int64_t scalar = out_shape.empty() ? 1 : 0;
    if (dims.empty()) dims.push_back(1);
    int64_t split = -1;
    for (size_t i = 0; i < dims.size(); i++) {
      if (dims[i] % 2 == 0) { split = static_cast<int64_t>(i); break; }
    }
    if (split < 0) {
      split = 0;   // python's `max(range(n), key=dims.__getitem__)`: FIRST max
      for (size_t i = 1; i < dims.size(); i++)
        if (dims[i] > dims[static_cast<size_t>(split)])
          split = static_cast<int64_t>(i);
    }
    std::vector<int64_t> half = dims;
    half[static_cast<size_t>(split)] = CeilDiv(dims[static_cast<size_t>(split)],
                                               2);
    const int64_t n_half = Product(half);
    std::vector<int64_t> h(half.begin(), half.begin() + split + 1);
    h.push_back(1);
    h.insert(h.end(), half.begin() + split + 1, half.end());
    std::vector<int64_t> rounded = dims;
    rounded[static_cast<size_t>(split)] = half[static_cast<size_t>(split)] * 2;
    const int64_t needs_slice =
        rounded[static_cast<size_t>(split)] != dims[static_cast<size_t>(split)]
            ? 1
            : 0;
    attrs.push_back(n_half);
    attrs.push_back(split);
    attrs.push_back(scalar);
    attrs.push_back(needs_slice);
    attrs.push_back(static_cast<int64_t>(h.size()));
    attrs.insert(attrs.end(), h.begin(), h.end());
    attrs.push_back(static_cast<int64_t>(rounded.size()));
    attrs.insert(attrs.end(), rounded.begin(), rounded.end());
    attrs.push_back(static_cast<int64_t>(dims.size()));
    attrs.insert(attrs.end(), dims.begin(), dims.end());
  } else {
    const int64_t num_u32 = width == 64 ? n * 2 : n;
    attrs.push_back(n);
    attrs.push_back(width);
    attrs.push_back(num_u32);
    attrs.push_back(CeilDiv(num_u32, 4));
  }

  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }
  std::vector<int> outs{Bind(op->getResult(0)), Bind(op->getResult(1))};
  // tape.py `_TAINTING_OPS`: with an empty output XLA consumes no blocks, and
  // the handler hands the STATE operand's own array back.
  TaintFromAll(ins, outs);
  ASSIGN_OR_RETURN(int opcode, Opcode("stablehlo.rng_bit_generator"));
  Emit(opcode, std::move(ins), std::move(outs), std::move(attrs), std::nullopt,
       ResultBytes(op));
  return absl::OkStatus();
}

// --------------------------------------------------------------------------
// the host linalg family and the rest of the custom calls (P9)
// --------------------------------------------------------------------------
//
// `src/metaljax/ops/control.py`'s `_custom_call`, in the same order: the two
// sharding identities, the assertion that computes nothing, ApproxTopK, and
// then `lapack.run_target`'s table.  A target outside all of them declines
// NAMING ITSELF, which is the difference between a missing feature and a
// wrong answer.

absl::Status Lowering::LowerCustomCall(mlir::Operation* op) {
  const std::string target = CallTarget(op);
  if (target.empty()) return Decline("a custom call with no target name");

  // Single-device: a sharding annotation is the identity.  So is jax's
  // `with_layout_constraint` (target "LayoutConstraint", which layout-in-types
  // also emits after every op whose result layout it decided): it asks XLA to
  // give the value a physical layout, which changes where its bytes sit and
  // never what the values are -- and the tape computes on logical values only.
  // Only main's own arguments and results expose a layout to the caller, and
  // `ReadLayoutMode` carries those onto the buffers as metadata.
  if (target == "Sharding" || target == "annotate_device_placement" ||
      target == "LayoutConstraint") {
    if (op->getNumResults() != op->getNumOperands())
      return Decline(absl::StrCat("custom call ", target,
                                  " is not an arity-preserving alias"));
    for (unsigned i = 0; i < op->getNumResults(); i++) {
      ASSIGN_OR_RETURN(int s, Slot(op->getOperand(i)));
      Alias(op->getResult(i), s);
    }
    return absl::OkStatus();
  }
  if (target == "shape_assertion") {
    if (op->getNumResults() != 0)
      return Decline("a shape_assertion with results");
    return absl::OkStatus();   // nothing to run: the shapes are already static
  }
  // `lax.dce_sink`: a marker that keeps its operand alive through a compiler's
  // dead-code elimination, and computes nothing.  This tape has no DCE -- it
  // lowers every op the block holds -- so the marker's whole job is already
  // done and it emits no entry.  The operands are still resolved, so a sink
  // over something this lowering never bound says so instead of passing.
  // Declining the target outright was a regression against the Stage 1 engine,
  // which compiles a program containing `lax.dce_sink` and runs it.
  if (target == "dce_sink") {
    if (op->getNumResults() != 0)
      return Decline("a dce_sink with results");
    for (mlir::Value v : op->getOperands()) RETURN_IF_ERROR(Slot(v).status());
    return absl::OkStatus();
  }
  if (target == "ApproxTopK") return LowerApproxTopK(op);
  if (target == kCallbackTarget) return LowerCallback(op);

  auto it = HostTargets().find(target);
  if (it == HostTargets().end())
    return Decline(absl::StrCat("custom call target '", target, "'"));
  // A call that still carries its result-shape operands has not been through
  // jax's refine-polymorphic-shapes pass, so its result types are dynamic and
  // there is nothing to size a host buffer from.
  if (op->getAttr("indices_of_shape_operands"))
    return Decline(absl::StrCat("custom call ", target,
                                " with unrefined shape operands"));
  return LowerHostLinalg(op, it->second);
}

// One entry whose handler runs on the host.  Everything the handler needs from
// the IR is read HERE -- the declared result types, and the flags the op's
// attributes or its `backend_config` carry -- so the executor's side of the
// boundary sees arrays and nothing else.
absl::Status Lowering::LowerHostLinalg(mlir::Operation* op, HostLinalg kind) {
  if (op->getNumResults() == 0)
    return Decline("a host linalg call with no results");
  HostLinalgCall call;
  call.kind = kind;
  for (mlir::Value r : op->getResults()) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(r.getType());
    if (!t) return Decline("a host linalg result that is not a ranked tensor");
    std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
    if (!dt.has_value()) return Decline("a host linalg result element type");
    std::vector<int64_t> dims(t.getShape().begin(), t.getShape().end());
    for (int64_t d : dims)
      if (d < 0) return Decline("a host linalg result with a dynamic shape");
    call.results.push_back(HostSpec{std::move(dims), *dt});
  }

  const std::string cfg = BackendConfig(op);
  if (auto ch = mlir::dyn_cast<mlir::stablehlo::CholeskyOp>(op)) {
    call.lower = ch.getLower();
  } else if (auto ts = mlir::dyn_cast<mlir::stablehlo::TriangularSolveOp>(op)) {
    call.left = ts.getLeftSide();
    call.lower = ts.getLower();
    call.unit = ts.getUnitDiagonal();
    const mlir::stablehlo::Transpose tr = ts.getTransposeA();
    call.conjugate = tr == mlir::stablehlo::Transpose::ADJOINT;
    call.transpose = call.conjugate ||
                     tr == mlir::stablehlo::Transpose::TRANSPOSE;
  } else if (kind == HostLinalg::kTriangularSolve) {
    // metaljax_triangular_solve's config, six characters wide: side L/R,
    // lower l/u, transpose t/n, conjugate c/-, unit 1/0, perturb p/-
    // (src/jax_plugins/metal/__init__.py `tri_solve_rule`).
    if (cfg.size() != 6)
      return Decline("metaljax_triangular_solve with a malformed config");
    call.left = cfg[0] == 'L';
    call.lower = cfg[1] == 'l';
    call.transpose = cfg[2] == 't';
    call.conjugate = cfg[3] == 'c';
    call.unit = cfg[4] == '1';
    call.perturb = cfg[5] == 'p';
  } else if (kind == HostLinalg::kTridiagonalSolve) {
    call.perturb = cfg.find('p') != std::string::npos;
  } else if (kind == HostLinalg::kEigh || kind == HostLinalg::kTridiagonal) {
    call.lower = cfg.find('L') != std::string::npos;
  } else if (kind == HostLinalg::kEig) {
    call.left_vectors = cfg.find('L') != std::string::npos;
    call.right_vectors = cfg.find('R') != std::string::npos;
  }

  HostFn fn;
  try {
    fn = MakeHostLinalg(std::move(call));
  } catch (const std::exception& e) {
    return Decline(e.what());
  }

  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }
  std::vector<int> outs;
  for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));
  // No taint: every result is a fresh array the handler built out of host
  // memory, so none of them can be an argument's buffer or a constant's.
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.host_call"));
  Emit(opcode, std::move(ins), std::move(outs), {}, std::nullopt,
       ResultBytes(op), {}, {}, std::move(fn));
  return absl::OkStatus();
}

// jax's host callbacks: the `metaljax_callback` custom call the loader's
// `emit_python_callback` emits for metal (src/jax_plugins/metal/__init__.py),
// the counterpart of XLA:CPU's FFI python-callback handler (see
// runtime/host_callback.h).  What the IR carries is an INDEX into the registry
// the loader keeps, and the declared operand and result types; everything
// else is the embedder's, on the other side of the C trampoline
// runtime/host_callback.h defines.  An element type the ABI has no code for
// declines the program by name -- f64 and complex128 among them, as every
// f64 program does (no tape dtype code; tests/test_f64_policy.py).
absl::Status Lowering::LowerCallback(mlir::Operation* op) {
  int32_t index = 0;
  if (!absl::SimpleAtoi(BackendConfig(op), &index) || index < 0)
    return Decline("metaljax_callback without a callback index");
  // As for the LAPACK targets: without jax's refine-polymorphic-shapes pass
  // the result types are dynamic and there is nothing to size a buffer from.
  if (op->getAttr("indices_of_shape_operands"))
    return Decline("metaljax_callback with unrefined shape operands");

  // The ABI carries VALUES, each with a code naming its type
  // (runtime/host_callback.h).  An emulated element type (the f8/f6/f4 and
  // sub-byte integer grids) crosses in its device STORAGE under its own
  // LOGICAL code, and the embedder hands the user the ml_dtypes array, as
  // XLA:CPU does.
  auto code_of = [&](mlir::Value v) -> absl::StatusOr<int32_t> {
    RETURN_IF_ERROR(CheckValue(v));
    if (IsToken(v)) return Decline("metaljax_callback on a token");
    auto t = mlir::cast<mlir::RankedTensorType>(v.getType());
    std::optional<std::string> el = ElementName(v);
    std::optional<mx::Dtype> storage = MxDtypeOf(t.getElementType());
    const int32_t code = (el.has_value() && storage.has_value())
                             ? HostDtypeCode(*el, *storage)
                             : -1;
    if (code < 0)
      return Decline(absl::StrCat("metaljax_callback on ",
                                  el.value_or("an unnamed element type")));
    return code;
  };

  std::vector<CallbackSpec> results;
  for (mlir::Value r : op->getResults()) {
    ASSIGN_OR_RETURN(int32_t code, code_of(r));
    ASSIGN_OR_RETURN(std::vector<int64_t> dims, Dims(r));
    auto t = mlir::cast<mlir::RankedTensorType>(r.getType());
    results.push_back(CallbackSpec{std::move(dims),
                                   *MxDtypeOf(t.getElementType()), code});
  }
  std::vector<int> ins;
  std::vector<int32_t> in_codes;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int32_t code, code_of(v));
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
    in_codes.push_back(code);
  }

  HostFn fn;
  try {
    fn = MakeHostCallback(index, std::move(in_codes), std::move(results));
  } catch (const std::exception& e) {
    return Decline(e.what());
  }

  std::vector<int> outs;
  for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));
  // No taint: every result is built from host memory this call staged.
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.host_call"));
  Emit(opcode, std::move(ins), std::move(outs), {}, std::nullopt,
       ResultBytes(op), {}, {}, std::move(fn));
  return absl::OkStatus();
}

// XLA's ApproxTopK, answered exactly (ops/sort.py `approx_top_k`).  Operands
// (values, indices, init_value, init_index) -- the two initial values belong
// to the comparator-driven reduction XLA would run and have no part in a
// sort -- and results (values, indices) along `reduction_dim`.
absl::Status Lowering::LowerApproxTopK(mlir::Operation* op) {
  if (op->getNumOperands() < 2 || op->getNumResults() != 2)
    return Decline("ApproxTopK with an unexpected arity");
  auto cfg = op->getAttrOfType<mlir::DictionaryAttr>("mhlo.backend_config");
  if (!cfg) return Decline("ApproxTopK without an mhlo.backend_config");
  auto k_attr = cfg.getAs<mlir::IntegerAttr>("top_k");
  auto dim_attr = cfg.getAs<mlir::IntegerAttr>("reduction_dim");
  if (!k_attr || !dim_attr)
    return Decline("ApproxTopK without top_k / reduction_dim");
  auto vt = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto rt = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!vt || !rt) return Decline("ApproxTopK on an unranked tensor");
  int64_t dim = dim_attr.getInt();
  if (dim < 0) dim += vt.getRank();
  if (dim < 0 || dim >= vt.getRank())
    return Decline("ApproxTopK reduction_dim out of range");
  int64_t k = k_attr.getInt();
  // aggregate_to_topk = false asks for a result WIDER than backend_config's
  // top_k (XLA returns an unsorted approximate set of that width).  Slicing to
  // top_k would under-fill the result buffer and leave the tail uninitialised.
  const int64_t out_n = rt.getShape()[static_cast<size_t>(dim)];
  if (out_n > 0)
    k = std::max(k, std::min(out_n, vt.getShape()[static_cast<size_t>(dim)]));

  // Which comparator XLA was given: jax names it `top_k_gt_*` for a maximum
  // and `top_k_lt_*` for a minimum.
  bool is_max = false;
  if (auto called = op->getAttrOfType<mlir::ArrayAttr>("called_computations")) {
    std::string names;
    for (mlir::Attribute a : called)
      if (auto sym = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(a))
        absl::StrAppend(&names, sym.getValue().str());
    is_max = names.find("_gt_") != std::string::npos ||
             names.find("_ge_") != std::string::npos;
  }
  int64_t kind = 0;
  if (IsComplexElement(op->getOperand(0)))
    return Decline("ApproxTopK on complex");
  // ops/sort.py `approx_top_k` keyed through `_sort_key`, not through the bare
  // totalOrder key `_top_k` used -- so the canonicalizing float kind (4).
  if (IsFloatElement(op->getOperand(0))) kind = 4;
  else if (IsBoolElement(op->getOperand(0))) kind = 2;

  std::vector<int> ins;
  for (unsigned i = 0; i < 2; i++) {
    ASSIGN_OR_RETURN(int s, Slot(op->getOperand(i)));
    ins.push_back(s);
  }
  std::vector<int> outs{Bind(op->getResult(0)), Bind(op->getResult(1))};
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.approx_top_k"));
  Emit(opcode, std::move(ins), std::move(outs), {k, dim, kind, is_max ? 1 : 0},
       std::nullopt, ResultBytes(op));
  return absl::OkStatus();
}

// ops/collectives.py, op for op.  Every arm is either an ALIAS (the result is
// the operand's array, so no entry reaches the tape and the aliasing taints
// ride along by construction) or a constant, and the two guards are what keep
// that honest: a replica group wider than one device, and a result whose shape
// is not the operand's -- which is what a real multi-replica gather or scatter
// would produce, and which aliasing would answer with the wrong array rather
// than with a decline.
absl::Status Lowering::LowerCollective(mlir::Operation* op,
                                       absl::string_view name) {
  for (mlir::Value v : op->getOperands()) RETURN_IF_ERROR(CheckValue(v));
  for (mlir::Value v : op->getResults()) RETURN_IF_ERROR(CheckValue(v));

  // `replica_groups` is [num_groups, group_size]; ops/collectives.py read the
  // last dimension.  Absent (the two id ops, collective_permute) means one.
  if (auto groups =
          op->getAttrOfType<mlir::DenseIntElementsAttr>("replica_groups")) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(groups.getType());
    const int64_t size =
        (t && t.getRank() > 0) ? t.getShape()[t.getRank() - 1] : 1;
    if (size > 1)
      return Decline(absl::StrCat("op ", name, " with replica groups of size ",
                                  size, " (metaljax is single-device)"));
  }

  if (name == "stablehlo.replica_id" || name == "stablehlo.partition_id") {
    if (op->getNumResults() != 1) return Decline(absl::StrCat("op ", name));
    auto t = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    const int out = Bind(op->getResult(0));
    const_view_.insert(out);
    Emit(OpcodeTable().at("stablehlo.constant"), {}, {out}, {},
         mx::zeros({}, *MxDtypeOf(t.getElementType())), ResultBytes(op));
    return absl::OkStatus();
  }

  if (name == "stablehlo.collective_permute") {
    // With one device the only legal pair is (0, 0); an EMPTY pair list means
    // this replica receives nothing, which XLA fills with zeros.
    std::vector<int64_t> pairs =
        OptI64List(op, "source_target_pairs", std::vector<int64_t>{});
    for (int64_t v : pairs)
      if (v != 0)
        return Decline(absl::StrCat("collective_permute to replica ", v,
                                    " (metaljax is single-device)"));
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return Decline("collective_permute with an unexpected arity");
    if (pairs.empty()) {
      ASSIGN_OR_RETURN(std::vector<int64_t> dims, Dims(op->getResult(0)));
      auto t = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
      mx::Shape shape(dims.begin(), dims.end());
      const int out = Bind(op->getResult(0));
      const_view_.insert(out);
      Emit(OpcodeTable().at("stablehlo.constant"), {}, {out}, {},
           mx::zeros(shape, *MxDtypeOf(t.getElementType())), ResultBytes(op));
      return absl::OkStatus();
    }
  }

  if (op->getNumResults() != op->getNumOperands())
    return Decline(absl::StrCat("op ", name, " is not an arity-preserving "
                                             "alias"));
  for (unsigned i = 0; i < op->getNumResults(); i++) {
    ASSIGN_OR_RETURN(std::vector<int64_t> in, Dims(op->getOperand(i)));
    ASSIGN_OR_RETURN(std::vector<int64_t> out, Dims(op->getResult(i)));
    if (in != out)
      return Decline(absl::StrCat(
          "op ", name,
          " that changes shape (a replica group wider than this device)"));
    ASSIGN_OR_RETURN(int s, Slot(op->getOperand(i)));
    Alias(op->getResult(i), s);
  }
  return absl::OkStatus();
}

// The async wrapper: `async_start` hands its operands to a region holding one
// collective and yields a `!stablehlo.future`, which `async_done` awaits.
//
// There is no asynchrony to emulate here -- the collective inside is one of
// LowerCollective's arms, and on one device every one of those is an alias or
// a constant.  So the region is INLINED where the start sits (the tape's order
// is the block's order, which is exactly the order XLA's own erasure of a
// single-device async pair would leave), the future remembers the slots the
// region returned, and the done reads them back.  A start whose region does
// something other than a collective declines through the ordinary walk, from
// inside, naming that op.
absl::Status Lowering::LowerAsyncStart(mlir::Operation* op) {
  if (op->getNumRegions() != 1 || op->getRegion(0).getBlocks().size() != 1)
    return Decline("stablehlo.async_start with no single-block region");
  if (op->getNumResults() != 1 || !IsFuture(op->getResult(0)))
    return Decline("stablehlo.async_start that does not produce one future");
  mlir::Block& block = op->getRegion(0).front();
  if (block.getNumArguments() != op->getNumOperands())
    return Decline("stablehlo.async_start whose region arity does not match");

  std::vector<int> args;
  for (mlir::Value v : op->getOperands()) {
    RETURN_IF_ERROR(CheckValue(v));
    ASSIGN_OR_RETURN(int s, Slot(v));
    args.push_back(s);
  }
  for (size_t i = 0; i < args.size(); i++)
    Alias(block.getArgument(static_cast<unsigned>(i)), args[i]);

  std::vector<mlir::Value> returned;
  bool terminated = false;
  for (mlir::Operation& inner : block) {
    if (mlir::isa<mlir::stablehlo::ReturnOp>(inner)) {
      returned.assign(inner.getOperands().begin(), inner.getOperands().end());
      terminated = true;
      break;
    }
    RETURN_IF_ERROR(LowerOp(&inner));
  }
  if (!terminated) return Decline("stablehlo.async_start with no terminator");

  std::vector<int> slots;
  for (mlir::Value v : returned) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    slots.push_back(s);
  }
  futures_[op->getResult(0)] = std::move(slots);
  return absl::OkStatus();
}

absl::Status Lowering::LowerAsyncDone(mlir::Operation* op) {
  if (op->getNumOperands() != 1)
    return Decline("stablehlo.async_done with an unexpected arity");
  auto it = futures_.find(op->getOperand(0));
  if (it == futures_.end())
    return Decline("stablehlo.async_done on a future this tape does not hold");
  if (it->second.size() != op->getNumResults())
    return Decline("stablehlo.async_done whose result count does not match");
  for (unsigned i = 0; i < op->getNumResults(); i++) {
    RETURN_IF_ERROR(CheckValue(op->getResult(i)));
    Alias(op->getResult(i), it->second[i]);
  }
  return absl::OkStatus();
}

bool Lowering::IsIdentity(absl::string_view name, mlir::Operation* op) {
  auto dims_of = [&](mlir::Value v) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    return t ? std::vector<int64_t>(t.getShape().begin(), t.getShape().end())
             : std::vector<int64_t>{};
  };
  if (name == "stablehlo.reshape")
    return dims_of(op->getResult(0)) == dims_of(op->getOperand(0));
  if (name == "stablehlo.transpose") {
    auto tr = mlir::cast<mlir::stablehlo::TransposeOp>(op);
    int64_t i = 0;
    for (int64_t p : tr.getPermutation())
      if (p != i++) return false;
    return true;
  }
  if (name == "stablehlo.convert") {
    auto a = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    auto b = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    return a && b && a.getElementType() == b.getElementType();
  }
  if (name == "stablehlo.slice") {
    auto sl = mlir::cast<mlir::stablehlo::SliceOp>(op);
    const std::vector<int64_t> src = dims_of(op->getOperand(0));
    if (sl.getStartIndices().size() != src.size()) return true;
    for (size_t i = 0; i < src.size(); i++) {
      if (sl.getStartIndices()[i] != 0 || sl.getLimitIndices()[i] != src[i] ||
          sl.getStrides()[i] != 1)
        return false;
    }
    return true;
  }
  if (name == "stablehlo.broadcast_in_dim") {
    auto bc = mlir::cast<mlir::stablehlo::BroadcastInDimOp>(op);
    int64_t i = 0;
    for (int64_t d : bc.getBroadcastDimensions())
      if (d != i++) return false;
    return dims_of(op->getResult(0)) == dims_of(op->getOperand(0));
  }
  if (name == "stablehlo.concatenate") return op->getNumOperands() == 1;
  return false;
}

void Lowering::TaintResults(mlir::Operation* op, absl::string_view name,
                            const std::vector<int>& ins,
                            const std::vector<int>& outs) {
  if (outs.size() != 1) return;
  bool from_const = false;
  for (int s : ins) from_const = from_const || const_view_.count(s) > 0;
  if (from_const && IsViewOp(name)) const_view_.insert(outs[0]);
  if (IsIdentity(name, op)) {
    absl::flat_hash_set<int> src;
    for (int s : ins) {
      auto it = arg_alias_.find(s);
      if (it != arg_alias_.end()) src.insert(it->second.begin(),
                                             it->second.end());
    }
    if (!src.empty()) arg_alias_[outs[0]] = std::move(src);
  }
}

// --------------------------------------------------------------------------
// control flow (src/metaljax/tape.py `_control` / `_while` / `_branch`)
// --------------------------------------------------------------------------
//
// Each region becomes a Program of its own, whose arguments are the region
// block's own followed by its CAPTURES -- the values it reads from enclosing
// scopes, resolved to slots in THIS frame and passed in as ordinary inputs.
// That is the whole of the nesting: no environment is shared, so the executor
// enters a loop body exactly as it enters a top-level program.

absl::StatusOr<Lowering::Region> Lowering::LowerRegion(mlir::Block& block) {
  if (block.empty()) return Decline("an empty region");
  Region out;
  out.free = FreeValues(block);
  // A rewritten cache tree's value captured by a nested region is read
  // here, at the region's position: give it its view of the chain first.
  if (kv_) {
    for (mlir::Value v : out.free) {
      if (!slots_.contains(v) && kv_->views.contains(v)) {
        ASSIGN_OR_RETURN(int s, KvMaterialize(v));
        (void)s;
      }
    }
  }
  for (mlir::Value v : out.free) {
    auto it = slots_.find(v);
    if (it != slots_.end()) {
      out.caps.push_back(it->second);
      continue;
    }
    // An op the enclosing block ABSORBED is still a syntactic free value of
    // this region, and it has no slot because it never runs.  A free value
    // missing for any OTHER reason still declines, as it must.
    if (ctx_->plan != nullptr && ctx_->plan->absorbed(v.getDefiningOp())) {
      out.caps.push_back(AbsorbedSlot());
      continue;
    }
    return Decline("a region capture defined outside the block");
  }
  // Which captures are constants of this frame (or were of an enclosing
  // one): the child's fold may evaluate through them (`const_leaves_`).
  std::vector<std::optional<ConstLeaf>> leaves(out.free.size());
  if (kFoldPass && kFoldHoisted) {
    absl::flat_hash_map<int, size_t> cdef;
    bool indexed = false;
    for (size_t i = 0; i < out.free.size(); i++) {
      const int c = out.caps[i];
      auto lf = const_leaves_.find(c);
      if (lf != const_leaves_.end()) {
        leaves[i] = lf->second;
        continue;
      }
      if (!indexed) {
        for (size_t j = 0; j < entries_.size(); j++) {
          const Pending& e = entries_[j];
          if (e.op == kConstant && e.payload.has_value() && e.outs.size() == 1)
            cdef[e.outs[0]] = j;
        }
        indexed = true;
      }
      auto d = cdef.find(c);
      if (d == cdef.end()) continue;
      const Pending& e = entries_[d->second];
      leaves[i] = ConstLeaf{*e.payload, e.attrs};
    }
  }
  // A region holding a root that reads packed weights needs them too, and
  // they are not SSA values, so they ride as extra captures after the free
  // ones.  Only when something inside actually reads them: every capture is
  // an input of the region's Program, and a compiled body pays for inputs it
  // never uses.
  int npacks = 0;
  if (!pack_slots_.empty() && UsesPacks(ctx_->plan, ctx_->module, block)) {
    npacks = static_cast<int>(pack_slots_.size());
    out.caps.insert(out.caps.end(), pack_slots_.begin(), pack_slots_.end());
  }
  Lowering child(ctx_);
  child.region_ = true;
  // The splices this region sits inside: what the child's subnormal-divisor
  // fold follows a captured value back through (a constant XLA's parse
  // hoisted out of the region is a capture here, and very often an argument
  // of the callee being spliced).
  child.inline_ops_ = inline_ops_;
  child.capture_leaves_ = std::move(leaves);
  ASSIGN_OR_RETURN(Built built, child.LowerBlock(block, out.free, npacks));
  out.program = std::move(built.program);
  out.outputs = built.outputs;
  out.dump = std::move(built.dump);
  out.tape_cost = child.tape_cost_;
  out.leaf_const_outputs = std::move(built.leaf_const_outputs);
  for (int s : out.outputs) out.taints.push_back(child.TaintOf(s));
  return out;
}

absl::Status Lowering::LowerControl(mlir::Operation* op) {
  const absl::string_view name = View(op->getName().getStringRef());
  for (mlir::Value v : op->getOperands()) RETURN_IF_ERROR(CheckValue(v));
  for (mlir::Value v : op->getResults()) RETURN_IF_ERROR(CheckValue(v));
  for (mlir::Region& r : op->getRegions()) {
    if (r.getBlocks().size() != 1)
      return Decline(absl::StrCat("op ", name, " has a multi-block region"));
  }
  if (name == "stablehlo.while") return LowerWhile(op);
  return LowerBranch(op);
}

absl::Status Lowering::LowerWhile(mlir::Operation* op) {
  if (op->getNumRegions() != 2)
    return Decline("stablehlo.while without a cond and a body");
  mlir::Block& cond_block = op->getRegion(0).front();
  mlir::Block& body_block = op->getRegion(1).front();
  const int64_t ncarry = static_cast<int64_t>(op->getNumOperands());
  if (static_cast<int64_t>(body_block.getNumArguments()) != ncarry)
    return Decline("while body arity mismatch");
  if (static_cast<int64_t>(cond_block.getNumArguments()) != ncarry)
    return Decline("while cond arity mismatch");
  if (static_cast<int64_t>(op->getNumResults()) != ncarry)
    return Decline("while result count mismatch");

  // M5b: a loop msl_scan planned into one generated kernel takes the kernel
  // here, and the question is asked through the SAME `MslPlanFor` the cost
  // walk and the traceability question ask, so the three can never disagree
  // about what this loop is.
  std::shared_ptr<MslPlanned> plan = MslPlanFor(*ctx_, op);

  // The loop op by op, as regions.  With an msl plan these are the FALLBACK:
  // the kernel is what runs, and the interpreted loop is what the executor
  // retires to if Metal's shader compiler rejects the generated source.  A
  // body outside this lowering's op set is no reason to lose the kernel, so
  // with a plan the regions are optional -- without them a build failure
  // hands the whole program back, which `Program::run_msl` does by rethrowing.
  Region cond, body;
  bool have_regions = false;
  {
    absl::StatusOr<Region> c = LowerRegion(cond_block);
    absl::StatusOr<Region> b =
        c.ok() && c->outputs.size() == 1 ? LowerRegion(body_block) : c;
    if (c.ok() && b.ok() && c->outputs.size() == 1 &&
        static_cast<int64_t>(b->outputs.size()) == ncarry) {
      cond = *std::move(c);
      body = *std::move(b);
      have_regions = true;
    } else if (plan == nullptr) {
      if (!c.ok()) return c.status();
      if (c->outputs.size() != 1)
        return Decline("while cond does not return one value");
      if (!b.ok()) return b.status();
      return Decline("while body result count mismatch");
    } else if (const absl::Status& st = !c.ok() ? c.status() : b.status();
               !st.ok() && absl::StrContains(st.message(),
                                             kSubnormalSelectOutOfReach)) {
      // ...except the subnormal-divisor fold's decline: the kernel would
      // divide by the same flushed constant the decline is there to avoid.
      return st;
    } else if (kDumpTape || MslDebug()) {
      std::fprintf(stderr,
                   "[metaljax] msl_scan loop lowered without an interpreted "
                   "fallback\n");
    }
  }

  // Where the trip count comes from, if this is the counted loop jax emits:
  // 0 a static N, 1 the carry at index `bound`, 2 the cond capture at index
  // `bound`.  A bound that is out of reach is not an error -- the Python
  // engine treats it as a dynamic loop, and so does this.
  int64_t is_counted = 0, k = 0, bound_kind = 0, bound = 0;
  std::optional<Counted> counted = AnalyzeCounted(*ctx_, op);
  if (counted.has_value()) {
    k = counted->k;
    if (counted->kind == Counted::kStatic) {
      is_counted = 1;
      bound_kind = 0;
      bound = counted->n;
    } else if (counted->kind == Counted::kCarry) {
      is_counted = 1;
      bound_kind = 1;
      bound = counted->n;
    } else {
      for (size_t i = 0; i < cond.free.size(); i++) {
        if (cond.free[i] == counted->value) {
          is_counted = 1;
          bound_kind = 2;
          bound = static_cast<int64_t>(i);
          break;
        }
      }
    }
  }

  const int64_t cost = BlockCost(*ctx_, body_block);
  const int64_t period = FlushPeriod(cost);
  // T2: the op count the compile GATE reads -- the smaller of the MLIR walk
  // and the body's post-pass tape (`GateCost`; the body was lowered above,
  // so its tape is known).  Everything CADENCE-shaped below -- `period`,
  // `chunkable`, `kmax`, the `cost` the executor reads back from attrs[7]
  // -- stays on the MLIR count on purpose.
  const int64_t gate_cost = GateCost(*ctx_, body_block, cost);

  // The compile decisions (tape.py `_while`, P5).  Two budgets, solved for the
  // two things the executor is allowed to do with a body: replay K iterations
  // as ONE compiled chunk (`chunkable` / `kmax`), and compile the single-step
  // body at all (`body_compile_max`, which is `_body_fn`'s gates -- purity, the
  // op budget, the byte budget -- solved for `repeat`).
  const bool pure = BlockIsPure(*ctx_, body_block);
  const int64_t by_cost = kTraceBudget / std::max<int64_t>(cost, 1);
  // `BytesChunks` never returns less than 1: its callers ask "how many
  // iterations may one trace hold", and the single-step case is gated
  // separately below, which says NO when one iteration alone is over budget.
  // Solving that gate for `repeat` is this division, and it must NOT be
  // rounded up to 1 -- a compiled body holds every intermediate of an
  // iteration instead of flushing inside it (measured on the byte-gated
  // random.normal init: 1.19 GB peak eager, 2.38 GB compiled).
  const int64_t by_bytes =
      kCompileBytes <= 0
          ? by_cost
          : kCompileBytes /
                std::max<int64_t>(BlockBytes(*ctx_, body_block), 1);
  // `interp._no_chunk` / `interp._no_body_compile` have no term here: they are
  // what the PYTHON engine remembers about a body whose chunk or compiled call
  // failed at run time, and the executor keeps the same memory itself
  // (`Program::set_no_chunk`, `Program::drop_compiled`).  Empty at lowering on
  // both engines, which is what a tape diff compares.
  const int64_t chunkable =
      (kCompileEnabled && cost <= kChunkMaxCost && pure) ? 1 : 0;
  // The byte bound on a chunk (kChunkBytesMb / kChunkAccMb above): the
  // iterations whose traffic, net of the write-only accumulators, fits the
  // budget, floored at 2 -- and withheld when the accumulators themselves
  // are big, because every chunk boundary copies them.
  int64_t chain_bytes = 0;
  const int64_t acc_mb = AccumulatorBytes(*ctx_, body_block, &chain_bytes) >> 20;
  // The body's bytes net of its write-only accumulators, which also rides to
  // the executor (attrs[12]): the static half of the loop's IN-FLIGHT bound
  // (runtime/control.cc `LoopWindow`), which engages only where this
  // estimate says the op-count cadence could queue more than the budget.
  const int64_t real_bytes =
      std::max<int64_t>(0, BlockBytes(*ctx_, body_block) - chain_bytes);
  const int64_t real_mb = real_bytes >> 20;
  const bool acc_veto = kChunkAccMb >= 0 && acc_mb > kChunkAccMb;
  const int64_t by_chunk_bytes =
      (kChunkBytesMb <= 0 || acc_veto)
          ? kChunkMax
          : std::max<int64_t>(2, kChunkBytesMb / std::max<int64_t>(real_mb, 1));
  const int64_t kmax = std::max<int64_t>(
      1, std::min<int64_t>({by_cost, kChunkMax,
                            BytesChunks(*ctx_, body_block), by_chunk_bytes}));
  // The single-step gate solved for `repeat`, on `gate_cost`.  For a body
  // the MLIR count admits this is >= `by_cost` >= `kmax`, so nothing the
  // executor asks for changes; for one it refused and the tape admits, it
  // is the difference between a compiled body and an op-by-op replay.
  const int64_t by_gate = kTraceBudget / std::max<int64_t>(gate_cost, 1);
  int64_t body_compile_max = 0;
  if (kCompileEnabled && kBodyCompile && pure)
    body_compile_max = std::max<int64_t>(0, std::min(by_gate, by_bytes));
  if (body_compile_max > 0 && have_regions) {
    std::vector<int> anchors = UnderivedOutputs(body_block, body.free);
    if (!body.leaf_const_outputs.empty()) {
      anchors.insert(anchors.end(), body.leaf_const_outputs.begin(),
                     body.leaf_const_outputs.end());
      std::sort(anchors.begin(), anchors.end());
      anchors.erase(std::unique(anchors.begin(), anchors.end()),
                    anchors.end());
    }
    if (kDumpTape) {
      body.dump.compile = true;
      body.dump.anchors = anchors;
      body.dump.max_repeat = body_compile_max;
    }
    body.program->set_compile(true, std::move(anchors), body_compile_max);
  }

  // The gate's own inputs, under METALJAX_DEBUG.  A body that misses the
  // budget replays nothing and dispatches every entry of every iteration, and
  // until P26 the only way to see WHICH of the two budgets refused it was to
  // reconstruct the cost from an enclosing program's -- the 31B decode body
  // was 388 units over a 20000 budget and cost 46.8 ms/token for it.  Two
  // integers say it directly.  Diagnostic only: nothing here decides anything.
  if (kDebug) {
    std::fprintf(stderr,
                 "[metaljax-native] while gate: cost=%lld tape=%lld "
                 "bytes=%lldMB "
                 "budget=%lld by_cost=%lld by_bytes=%lld pure=%d "
                 "body_compile=%lld chunkable=%lld kmax=%lld period=%lld "
                 "real=%lldMB acc=%lldMB%s\n",
                 static_cast<long long>(cost),
                 static_cast<long long>(have_regions ? body.tape_cost : cost),
                 static_cast<long long>(BlockBytes(*ctx_, body_block) >> 20),
                 static_cast<long long>(kTraceBudget),
                 static_cast<long long>(by_cost),
                 static_cast<long long>(by_bytes), pure ? 1 : 0,
                 static_cast<long long>(body_compile_max),
                 static_cast<long long>(chunkable),
                 static_cast<long long>(kmax),
                 static_cast<long long>(period),
                 static_cast<long long>(real_mb),
                 static_cast<long long>(acc_mb),
                 acc_veto ? " (accumulators veto the chunk byte bound)" : "");
    std::fflush(stderr);
  }

  std::vector<int64_t> attrs{ncarry,
                             static_cast<int64_t>(cond.caps.size()),
                             static_cast<int64_t>(body.caps.size()),
                             is_counted,
                             k,
                             bound_kind,
                             bound,
                             cost,
                             period,
                             chunkable,
                             kmax,
                             body_compile_max,
                             real_bytes};

  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }
  std::vector<int> body_parents = ins;
  body_parents.insert(body_parents.end(), body.caps.begin(), body.caps.end());
  ins.insert(ins.end(), cond.caps.begin(), cond.caps.end());
  ins.insert(ins.end(), body.caps.begin(), body.caps.end());
  // The kernel's own inputs ride after the loop's: the arrays it reads are the
  // loop's carries and values from the enclosing scope, which are slots here
  // like any other.  Built BEFORE the results are bound, because a hoisted
  // source lowers its defining op into this frame ahead of the loop.
  MslLowered lowered;
  if (plan != nullptr) {
    absl::StatusOr<MslLowered> m = LowerMslPlan(op, *plan);
    // A plan the launch recipe cannot express declines the whole PROGRAM
    // rather than running the loop op by op: both the cost walk and this
    // lowering already treated it as one kernel.
    if (!m.ok()) return m.status();
    lowered = *std::move(m);
    ins.insert(ins.end(), lowered.ins.begin(), lowered.ins.end());
  }
  std::vector<int> outs;
  for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));

  // A loop's result j is its carry j: the body's output when the loop ran,
  // the INITIAL value when the trip count was zero -- and an initial value is
  // very often main's own argument, so which of the two it is decides whether
  // the result may alias one.  A statically counted loop answers that here;
  // anything else is charged both.
  std::optional<int64_t> static_trip;
  if (is_counted && bound_kind == 0) {
    std::optional<int64_t> start = StaticStart(op, k);
    if (start.has_value()) static_trip = std::max<int64_t>(bound - *start, 0);
  }
  for (int64_t j = 0; j < ncarry; j++) {
    // With no interpreted fallback the kernel is the only thing that runs, and
    // the only carry it can hand back untouched is one it classified as
    // pass-through (`LowerMslPlan`).
    Taint t = have_regions
                  ? MapTaint(body.taints[static_cast<size_t>(j)], body_parents)
                  : lowered.taints[static_cast<size_t>(j)];
    const int init = body_parents[static_cast<size_t>(j)];
    if (static_trip.has_value() && *static_trip == 0) {
      t = TaintOf(init);            // the body never runs
    } else if (!static_trip.has_value()) {
      const Taint from_init = TaintOf(init);
      t.args.insert(from_init.args.begin(), from_init.args.end());
      t.cv = t.cv || from_init.cv;
    }
    ApplyTaint(outs[static_cast<size_t>(j)], t);
  }

  ASSIGN_OR_RETURN(int opcode, Opcode(plan == nullptr ? "stablehlo.while"
                                                      : "metaljax.msl_scan"));
  std::vector<std::shared_ptr<Program>> regions;
  std::vector<DumpNode> dumps;
  if (have_regions) {
    regions = {cond.program, body.program};
    if (kDumpTape) dumps = {cond.dump, body.dump};
  }
  Emit(opcode, std::move(ins), std::move(outs), std::move(attrs), std::nullopt,
       ResultBytes(op), std::move(regions), std::move(dumps));
  entries_.back().msl = std::move(lowered.plan);
  // T2: the tape-side `BlockCost` of this loop -- a planned loop is one
  // generated kernel (8, as the cost walk charges it); an interpreted one is
  // its body's tape once per trip, the trip PESSIMISTIC (1024) unless
  // static, exactly as `BlockCost` charges the MLIR body.
  if (plan != nullptr) {
    entries_.back().trace_cost = 8;
  } else if (have_regions) {
    const int64_t trip = static_trip.has_value()
                             ? std::max<int64_t>(*static_trip, 1)
                             : int64_t{1024};
    entries_.back().trace_cost = trip * body.tape_cost;
  }
  return absl::OkStatus();
}

// --------------------------------------------------------------------------
// msl_scan plans (M5b), as src/metaljax/tape.py's `_lower_msl` wrote them
// --------------------------------------------------------------------------
//
// `Plan.run`, resolved statically: its `bufs` loop becomes a list of slots
// (one per plan source) plus a weight-normalization recipe per source; its
// `feed` becomes the unpacked-source list and the per-dtype pools of the
// 0.4.3 input packing, in the order the kernel's `input_names` names; and its
// `vals` assembly becomes four static lists (pass-through carries, affine
// counters, stacked outputs, final states) plus the accumulator recipes of
// loop fission, encoded as little trees.

namespace {

// A length-prefixed vector, the shape runtime/program.h's `Cursor` reads.
void MslVec(std::vector<int64_t>* out, const std::vector<int64_t>& xs) {
  out->push_back(static_cast<int64_t>(xs.size()));
  out->insert(out->end(), xs.begin(), xs.end());
}

// The tape's dtype code for one of msl_scan's dtype NAMES.
std::optional<int> DtypeCodeOfName(const std::string& name) {
  static const auto* codes = [] {
    auto* m = new absl::flat_hash_map<std::string, int>();
    for (const std::pair<std::string, int>& kv : dtype_codes())
      m->emplace(kv.first, kv.second);
    return m;
  }();
  auto it = codes->find(name);
  if (it == codes->end()) return std::nullopt;
  return it->second;
}

}  // namespace

absl::StatusOr<int> Lowering::MslValueSlot(mlir::Value v) {
  auto it = slots_.find(v);
  if (it != slots_.end()) return it->second;
  // `Plan.run`'s `hoisted` reads the value out of the enclosing environment
  // when it is bound there, and otherwise RE-EVALUATES its defining op with
  // the ordinary handlers -- which is what happens to a loop-invariant op the
  // analyzer lifted out of the body.  Transliterated here by lowering that op
  // into this frame, ahead of the loop: the same ops on the same arrays, in
  // the same order.
  mlir::Operation* op = v.getDefiningOp();
  if (op == nullptr) return Decline("msl: source is defined outside the block");
  if (op->getNumRegions() != 0)
    return Decline(absl::StrCat("msl: hoisted op ",
                                View(op->getName().getStringRef()),
                                " carries a region"));
  for (mlir::Value x : op->getOperands()) {
    absl::StatusOr<int> s = MslValueSlot(x);
    if (!s.ok()) return s.status();
  }
  RETURN_IF_ERROR(LowerOp(op));
  auto got = slots_.find(v);
  if (got == slots_.end()) return Decline("msl: hoisted op bound no slot");
  return got->second;
}

absl::StatusOr<Lowering::MslLowered> Lowering::LowerMslPlan(
    mlir::Operation* op, const MslPlanned& plan) {
  if (MslVolatileIsTmap()) {
    // The table-driven loop counter binds an extra input the plan builds per
    // call.  A retest knob, never the shipped path.
    return Decline("msl: METALJAX_MSL_VOLATILE=tmap");
  }
  if (plan.mode != "scalar" && plan.mode != "vector" && plan.mode != "coop")
    return Decline(absl::StrCat("msl: mode ", plan.mode));

  MslLowered out;
  const int64_t ncarry = static_cast<int64_t>(op->getNumOperands());
  std::vector<int> carries;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    carries.push_back(s);
  }

  // Sources, in the plan's own order: the sids the generated source, the
  // packing groups and the weight norms are all keyed by.  Accumulator recipes
  // may name a buffer the kernel itself never reads (a stacked input consumed
  // whole, post-kernel); those append after.
  std::vector<int>& slots = out.ins;
  std::map<std::string, int> seen;
  absl::Status failure = absl::OkStatus();
  auto key_of = [](const MslSrc& src) {
    return src.kind == SrcKind::kCarry
               ? absl::StrCat("carry|", src.carry)
               : absl::StrCat("value|",
                              reinterpret_cast<uintptr_t>(
                                  src.value.getAsOpaquePointer()));
  };
  auto slot_of = [&](const MslSrc& src) -> int {
    if (src.kind == SrcKind::kCarry) {
      if (src.carry < 0 || src.carry >= ncarry) {
        failure = Decline("msl: source carry out of range");
        return 0;
      }
      return carries[static_cast<size_t>(src.carry)];
    }
    absl::StatusOr<int> s = MslValueSlot(src.value);
    if (!s.ok()) {
      failure = s.status();
      return 0;
    }
    return *s;
  };
  for (const MslSrc& src : plan.sources) {
    seen.emplace(key_of(src), static_cast<int>(slots.size()));
    slots.push_back(slot_of(src));
    if (!failure.ok()) return failure;
  }
  auto source_index = [&](const MslSrc& src) -> int {
    const std::string k = key_of(src);
    auto got = seen.find(k);
    if (got != seen.end()) return got->second;
    const int id = static_cast<int>(slots.size());
    seen[k] = id;
    slots.push_back(slot_of(src));
    return id;
  };

  // `Plan.run`'s output_shapes / output_dtypes, in binding order.
  std::vector<std::vector<int>> out_shapes;
  std::vector<int> out_dtypes;
  auto push_out = [&](const MslShape& shape, const std::string& dtype) {
    out_shapes.push_back(std::vector<int>(shape.begin(), shape.end()));
    std::optional<int> code = DtypeCodeOfName(dtype);
    if (!code.has_value()) {
      failure = Decline(absl::StrCat("msl: output dtype ", dtype));
      out_dtypes.push_back(0);
      return;
    }
    out_dtypes.push_back(*code);
  };
  for (int pos : plan.stacked_pos)
    push_out(plan.arg_shapes[pos], plan.arg_dtypes[pos]);
  for (const MslShape& h : plan.hidden_shapes) {
    MslShape shape{plan.trip};
    shape.insert(shape.end(), h.begin(), h.end());
    push_out(shape, "f32");
  }
  for (int pos : plan.state_pos)
    push_out(plan.arg_shapes[pos], plan.arg_dtypes[pos]);
  if (!failure.ok()) return failure;

  // Every carry position must be produced by exactly one rule: the kernel
  // writes the states and the stacked outputs, the post-kernel arithmetic does
  // the counters and the accumulators, and a pass-through carry is handed back
  // as it came.  A position claimed twice (or not at all) would silently take
  // whichever rule ran last.
  std::vector<int> covered(plan.passthrough);
  for (const auto& c : plan.counters) covered.push_back(c.first);
  covered.insert(covered.end(), plan.stacked_pos.begin(),
                 plan.stacked_pos.end());
  covered.insert(covered.end(), plan.state_pos.begin(), plan.state_pos.end());
  for (const auto& a : plan.acc_plans) covered.push_back(a.first);
  std::sort(covered.begin(), covered.end());
  if (static_cast<int64_t>(covered.size()) != ncarry) {
    return Decline("msl: carries are not covered exactly once");
  }
  for (int64_t j = 0; j < ncarry; j++)
    if (covered[static_cast<size_t>(j)] != j)
      return Decline("msl: carries are not covered exactly once");

  // One accumulator node as a little tree.  kinds: 0 a hidden per-step stack
  // (a kernel output), 1 a slice of a device buffer, 2 a post-kernel sum, 3 a
  // post-kernel batched matmul.
  std::function<void(const MslAccSpec&, std::vector<int64_t>*)> spec =
      [&](const MslAccSpec& s, std::vector<int64_t>* dst) {
        switch (s.kind) {
          case 0:
            dst->push_back(0);
            dst->push_back(s.hidden);
            break;
          case 1: {
            if (s.a != 1 && s.a != -1) {
              failure = Decline("msl: accumulator buffer with a non-unit "
                                "stride");
              return;
            }
            dst->push_back(1);
            dst->push_back(source_index(s.source));
            dst->push_back(s.a);
            dst->push_back(s.b);
            MslVec(dst, s.shape);
            break;
          }
          case 2:
            dst->push_back(2);
            spec(s.kids[0], dst);
            MslVec(dst, s.dims);
            MslVec(dst, s.perm);
            MslVec(dst, s.shape);
            break;
          case 3: {
            if (s.dims4.size() != 4) {
              failure = Decline("msl: accumulator dot without four dim lists");
              return;
            }
            dst->push_back(3);
            spec(s.kids[0], dst);
            spec(s.kids[1], dst);
            for (const auto& d : s.dims4) MslVec(dst, d);
            MslVec(dst, s.perm);
            MslVec(dst, s.lshape);
            MslVec(dst, s.rshape);
            break;
          }
          default:
            failure = Decline(absl::StrCat("msl: accumulator node ", s.kind));
        }
      };

  // The accumulator recipes go FIRST, because encoding one may name a buffer
  // the kernel itself never reads and so APPEND a source -- and the source
  // count, the weight norms and the pack groups are all written against the
  // final list.
  std::vector<int64_t> acc;
  for (const auto& a : plan.acc_plans) {
    acc.push_back(a.first);
    acc.push_back(static_cast<int64_t>(a.second.size()));
    for (const MslAccSpec& s : a.second) {
      spec(s, &acc);
      if (!failure.ok()) return failure;
    }
  }
  if (!failure.ok()) return failure;

  const int64_t tg = plan.mode == "coop" ? plan.F : std::min<int64_t>(plan.N,
                                                                     256);
  std::vector<int64_t> layout{plan.N,
                              tg,
                              plan.trip,
                              plan.start,
                              static_cast<int64_t>(slots.size()),
                              static_cast<int64_t>(plan.hidden_shapes.size()),
                              ncarry};
  for (size_t sid = 0; sid < slots.size(); sid++) {
    auto norm = sid < plan.sources.size()
                    ? plan.weight_norms.find(static_cast<int>(sid))
                    : plan.weight_norms.end();
    if (norm == plan.weight_norms.end()) {
      layout.push_back(0);
      continue;
    }
    layout.push_back(1);
    MslVec(&layout, norm->second.shape);
    MslVec(&layout, norm->second.strides);
    layout.push_back(norm->second.offset);
    MslVec(&layout, norm->second.perm);
  }
  MslVec(&layout, std::vector<int64_t>(plan.unpacked.begin(),
                                       plan.unpacked.end()));
  layout.push_back(static_cast<int64_t>(plan.pack_groups.size()));
  for (const MslPackGroup& g : plan.pack_groups) {
    std::optional<int> code = DtypeCodeOfName(g.dtype);
    if (!code.has_value())
      return Decline(absl::StrCat("msl: pack dtype ", g.dtype));
    layout.push_back(*code);
    MslVec(&layout, std::vector<int64_t>(g.sids.begin(), g.sids.end()));
  }
  MslVec(&layout,
         std::vector<int64_t>(plan.state_pos.begin(), plan.state_pos.end()));
  MslVec(&layout, std::vector<int64_t>(plan.stacked_pos.begin(),
                                       plan.stacked_pos.end()));
  MslVec(&layout, std::vector<int64_t>(plan.passthrough.begin(),
                                       plan.passthrough.end()));
  layout.push_back(static_cast<int64_t>(plan.counters.size()));
  for (const auto& c : plan.counters) {
    layout.push_back(c.first);
    layout.push_back(c.second);
  }
  layout.push_back(static_cast<int64_t>(plan.acc_plans.size()));
  layout.insert(layout.end(), acc.begin(), acc.end());
  // Trailing, and only when non-empty (Stage 1's writer ends at the
  // accumulators, and an all-f32 plan's layout stays byte-identical): the
  // UNPACKED sources the kernel expects converted to f32 (bf16 dot weights,
  // `MslPlanned::wconv`).  A packed one already converts in the pool feed --
  // its group's dtype followed the flipped leaf.
  std::vector<int64_t> conv;
  for (int sid : plan.wconv)
    if (std::find(plan.unpacked.begin(), plan.unpacked.end(), sid) !=
        plan.unpacked.end())
      conv.push_back(sid);
  // ...and after it, only when some accumulator carry is not f32: each
  // accumulator's exact per-step chain as `MslPlanned::acc_groups` encodes
  // it ([ngroups, then per group nitems, items...]; a lone 0 for an f32
  // accumulator).  The conv list is then written even when empty, so the
  // reader can tell the two tails apart.
  std::vector<int64_t> exact;
  bool any_exact = false;
  for (const auto& g : plan.acc_groups) any_exact = any_exact || !g.empty();
  if (any_exact) {
    if (plan.acc_groups.size() != plan.acc_plans.size())
      return Decline("msl: accumulator groups do not match the accumulators");
    for (size_t i = 0; i < plan.acc_groups.size(); i++) {
      const std::vector<int>& g = plan.acc_groups[i];
      if (g.empty()) {
        exact.push_back(0);
        continue;
      }
      exact.insert(exact.end(), g.begin(), g.end());
    }
  }
  if (!conv.empty() || any_exact) MslVec(&layout, conv);
  if (any_exact) MslVec(&layout, exact);

  std::vector<std::string> names_in, names_out;
  for (int i : plan.unpacked) names_in.push_back(absl::StrCat("inp", i));
  for (const MslPackGroup& g : plan.pack_groups) names_in.push_back(g.name);
  for (size_t j = 0; j < plan.state_pos.size(); j++)
    names_in.push_back(absl::StrCat("init", j));
  for (size_t q = 0; q < plan.stacked_pos.size(); q++)
    names_out.push_back(absl::StrCat("out", q));
  for (const std::string& nm : plan.hidden_names) names_out.push_back(nm);
  for (size_t j = 0; j < plan.state_pos.size(); j++)
    names_out.push_back(absl::StrCat("fin", j));

  try {
    out.plan = std::make_shared<MslPlan>(plan.kernel_name, plan.source,
                                         kMslKernelHeader, names_in, names_out,
                                         out_shapes, out_dtypes, layout);
  } catch (const std::exception& e) {
    // The recipe parser's own checks (source counts, carry indices, the output
    // count) -- a layout this lowering got wrong is a decline, never a plan
    // that reads whatever is next in memory.
    return Decline(absl::StrCat("msl: ", e.what()));
  }

  // Only a pass-through carry can be the very array an input holds; every
  // other position is a kernel output or post-kernel arithmetic.
  const std::set<int> through(plan.passthrough.begin(), plan.passthrough.end());
  for (int64_t j = 0; j < ncarry; j++) {
    out.taints.push_back(through.count(static_cast<int>(j)) != 0
                             ? TaintOf(carries[static_cast<size_t>(j)])
                             : Taint{});
  }
  return out;
}

// stablehlo.if / stablehlo.case.  The branch blocks take no arguments (every
// value they read is a capture) and the branch is chosen on the HOST, which
// is what makes a block holding one impure -- so no program containing one is
// compiled, on either engine.
absl::Status Lowering::LowerBranch(mlir::Operation* op) {
  if (op->getNumOperands() != 1)
    return Decline("a branch op with more than a predicate");
  ASSIGN_OR_RETURN(int pred, Slot(op->getOperand(0)));
  std::vector<int64_t> attrs;
  std::vector<int> ins{pred};
  std::vector<int> outs;
  for (mlir::Value r : op->getResults()) outs.push_back(Bind(r));

  std::vector<std::shared_ptr<Program>> regions;
  std::vector<DumpNode> dumps;
  std::vector<std::vector<Taint>> per_branch;
  int64_t branch_tape = 0;
  for (mlir::Region& region : op->getRegions()) {
    mlir::Block& blk = region.front();
    if (blk.getNumArguments() != 0)
      return Decline("a branch region that takes arguments");
    ASSIGN_OR_RETURN(Region br, LowerRegion(blk));
    if (br.outputs.size() != outs.size())
      return Decline("branch result count mismatch");
    attrs.push_back(static_cast<int64_t>(br.caps.size()));
    ins.insert(ins.end(), br.caps.begin(), br.caps.end());
    std::vector<Taint> mapped;
    for (const Taint& t : br.taints) mapped.push_back(MapTaint(t, br.caps));
    per_branch.push_back(std::move(mapped));
    regions.push_back(std::move(br.program));
    if (kDumpTape) dumps.push_back(std::move(br.dump));
    branch_tape += br.tape_cost;   // T2: every branch, as BlockCost charges
  }
  if (regions.empty()) return Decline("a branch op with no regions");

  for (size_t j = 0; j < outs.size(); j++) {
    Taint t;
    for (const std::vector<Taint>& branch : per_branch) {
      t.args.insert(branch[j].args.begin(), branch[j].args.end());
      t.cv = t.cv || branch[j].cv;
    }
    ApplyTaint(outs[j], t);
  }

  ASSIGN_OR_RETURN(int opcode, Opcode(View(op->getName().getStringRef())));
  Emit(opcode, std::move(ins), std::move(outs), std::move(attrs), std::nullopt,
       ResultBytes(op), std::move(regions), std::move(dumps));
  entries_.back().trace_cost = branch_tape;
  return absl::OkStatus();
}

absl::Status Lowering::Inline(mlir::Operation* op, llvm::StringRef attr) {
  // Purely a lowering-time move: the tape never sees a call.  The callee's
  // block arguments alias the call's operand slots and the call's results
  // alias whatever the callee returned, so the inlined ops read and write
  // exactly the arrays a real call would have handed them -- which is also
  // what carries the aliasing taints across the boundary by construction.
  auto sym = op->getAttrOfType<mlir::FlatSymbolRefAttr>(attr);
  if (!sym) return Decline(absl::StrCat("a call with no ", View(attr)));
  const std::string name = sym.getValue().str();
  for (const std::string& active : calls_) {
    if (active == name)
      return Decline(absl::StrCat("a recursive call to @", name));
  }
  auto fn = ctx_->module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
  if (!fn) return Decline(absl::StrCat("a call to unknown symbol @", name));
  if (fn.getBody().getBlocks().size() != 1)
    return Decline(absl::StrCat("callee @", name, " is not single-block"));
  mlir::Block& block = fn.getBody().front();
  if (block.getNumArguments() != op->getNumOperands())
    return Decline(absl::StrCat("callee @", name, " arity mismatch"));
  for (unsigned i = 0; i < op->getNumOperands(); i++) {
    // An operand a recognizer absorbed was never computed and has no slot,
    // and the absorption discipline proved that nothing in the callee reads
    // the corresponding argument (metal_ragged.cc's call-aware use rule).
    // ERASE any binding a previous splice of this callee left — the block
    // arguments are the same mlir::Values at every call site — so a reader
    // the proof missed fails its own Slot() loudly instead of silently
    // reading another call's array.
    // ...unless the absorbed op's result IS bound: a projection pack's
    // roots[1..] (and GDN's state root) are absorbed yet written by the
    // root's emit, and a callee may read them like any other value.
    if (ctx_->plan != nullptr &&
        ctx_->plan->absorbed(op->getOperand(i).getDefiningOp()) &&
        !slots_.contains(op->getOperand(i))) {
      slots_.erase(block.getArgument(i));
      continue;
    }
    ASSIGN_OR_RETURN(int s, Slot(op->getOperand(i)));
    Alias(block.getArgument(i), s);
  }

  calls_.push_back(name);
  inline_ops_.push_back(op);
  absl::Status status = InlineBlock(block, {}, op->getResults());
  inline_ops_.pop_back();
  calls_.pop_back();
  return status;
}

// The body of `Inline`, and the whole of a degenerate scatter's: lower a
// block's operations into THIS frame, over arrays the caller names.  `args`
// binds the block's arguments (empty when the caller has already aliased
// them, as `Inline` does through the call's operands).
absl::Status Lowering::InlineBlock(mlir::Block& block,
                                   const std::vector<int>& args,
                                   mlir::ResultRange results) {
  if (!args.empty()) {
    if (block.getNumArguments() != args.size())
      return Decline("an inlined block whose arity does not match");
    for (size_t i = 0; i < args.size(); i++)
      Alias(block.getArgument(static_cast<unsigned>(i)), args[i]);
  }
  std::vector<mlir::Value> returned;
  bool terminated = false;
  for (mlir::Operation& inner : block) {
    if (mlir::isa<mlir::func::ReturnOp>(inner) ||
        mlir::isa<mlir::stablehlo::ReturnOp>(inner)) {
      returned.assign(inner.getOperands().begin(), inner.getOperands().end());
      terminated = true;
      break;
    }
    RETURN_IF_ERROR(LowerOp(&inner));
  }
  if (!terminated) return Decline("an inlined block with no terminator");
  if (returned.size() != results.size())
    return Decline("an inlined block whose result count does not match");
  for (size_t i = 0; i < results.size(); i++) {
    ASSIGN_OR_RETURN(int s, Slot(returned[i]));
    Alias(results[static_cast<unsigned>(i)], s);
  }
  return absl::OkStatus();
}

// --------------------------------------------------------------------------
// the KV in-place rewrite's emits (kv::Plan; the analysis is above)
// --------------------------------------------------------------------------

absl::Status Lowering::LowerOp(mlir::Operation* op) {
  if (kv_) {
    auto it = kv_->absorbed.find(op);
    if (it != kv_->absorbed.end()) return KvLowerAbsorbed(op, it->second);
  }
  absl::Status st = LowerOpImpl(op);
  if (st.ok() && kv_) KvAfterOp(op);
  return st;
}

// A tree op never lowers as itself: the root IS the chain, an update site
// extends the chain, and any other node is read off the chain on demand
// (KvMaterialize, from `Slot`).
absl::Status Lowering::KvLowerAbsorbed(mlir::Operation* op, int carry) {
  const kv::Carry& c = kv_->carries[static_cast<size_t>(carry)];
  if (op == c.root) {
    Alias(op->getResult(0), kv_chain_[static_cast<size_t>(carry)]);
    if (kDebug)
      std::fprintf(stderr,
                   "[metaljax-native] kv inplace: rewrote carry %d: "
                   "updates=%d views=%lld depends=%lld\n",
                   c.arg, c.updates, static_cast<long long>(kv_views_),
                   static_cast<long long>(kv_depends_));
    return absl::OkStatus();
  }
  auto it = kv_->site_of.find(op);
  if (it != kv_->site_of.end()) return KvLowerSite(it->second);
  return absl::OkStatus();
}

// One update of the chain: `depends` on the readers of its previous state,
// the update reshaped to the carry's rank, the group's starts matrix (built
// once), and the `kv_update`.
absl::Status Lowering::KvLowerSite(int idx) {
  kv::Site& site = kv_->sites[static_cast<size_t>(idx)];
  mlir::Operation* op = site.op;
  int& chain = kv_chain_[static_cast<size_t>(site.carry)];
  const size_t R = site.upd_shape.size();
  size_t& mark = kv_reader_mark_[static_cast<size_t>(site.carry)];
  if (mark < kv_readers_.size()) {
    std::vector<int> ins{chain};
    ins.insert(ins.end(), kv_readers_.begin() + static_cast<long>(mark),
               kv_readers_.end());
    const int out = nslots_++;
    ASSIGN_OR_RETURN(int dep, Opcode("metaljax.depends"));
    Emit(dep, std::move(ins), {out}, {}, std::nullopt, 0);
    KvInherit(out, chain);
    chain = out;
    kv_depends_++;
  }
  mark = kv_readers_.size();

  ASSIGN_OR_RETURN(int u, Slot(op->getOperand(1)));
  bool ok = true;
  const std::vector<int64_t> udims = kv::DimsOf(op->getOperand(1), &ok);
  if (!ok) return Decline("a dynamic update");
  if (udims != site.upd_shape) {
    std::vector<int64_t> attrs{static_cast<int64_t>(R)};
    attrs.insert(attrs.end(), site.upd_shape.begin(), site.upd_shape.end());
    const int u2 = nslots_++;
    Emit(kReshape, {u}, {u2}, std::move(attrs), std::nullopt, 0);
    u = u2;
  }

  kv::Group& g = kv_->groups[static_cast<size_t>(site.group)];
  if (kv_group_slot_[static_cast<size_t>(site.group)] < 0) {
    const size_t n = g.sites.size();
    std::vector<int32_t> cm(n * R), bm(n * R), sm(n * R);
    for (size_t i = 0; i < n; i++) {
      const kv::Site& si = kv_->sites[static_cast<size_t>(g.sites[i])];
      for (size_t j = 0; j < R; j++) {
        const kv::Cell& cell = si.cells[j];
        cm[i * R + j] = static_cast<int32_t>(cell.value);
        bm[i * R + j] = static_cast<int32_t>(cell.bound);
        int32_t sel = 0;
        if (cell.kind == 1) {
          sel = 1 + static_cast<int32_t>(
                        std::find(g.raws.begin(), g.raws.end(), cell.raw) -
                        g.raws.begin());
        }
        sm[i * R + j] = sel;
      }
    }
    auto payload = [&](const std::vector<int32_t>& v) {
      const int s = nslots_++;
      mx::array a(v.begin(), mx::Shape{static_cast<int>(n), static_cast<int>(R)},
                  mx::int32);
      Emit(kConstant, {}, {s}, {}, std::move(a),
           static_cast<int64_t>(n * R * sizeof(int32_t)));
      const_view_.insert(s);
      return s;
    };
    std::vector<int> ins{payload(cm), payload(bm), payload(sm)};
    for (mlir::Value raw : g.raws) {
      ASSIGN_OR_RETURN(int rs, Slot(raw));
      ins.push_back(rs);
    }
    const int out = nslots_++;
    ASSIGN_OR_RETURN(int ks, Opcode("metaljax.kv_starts"));
    Emit(ks, std::move(ins), {out}, {static_cast<int64_t>(g.raws.size())},
         std::nullopt, static_cast<int64_t>(n * R * sizeof(int32_t)));
    kv_group_slot_[static_cast<size_t>(site.group)] = out;
  }

  std::vector<int64_t> attrs{site.row, static_cast<int64_t>(R)};
  for (size_t j = 0; j < R; j++) attrs.push_back(static_cast<int64_t>(j));
  const int out = nslots_++;
  ASSIGN_OR_RETURN(int ku, Opcode("metaljax.kv_update"));
  Emit(ku, {chain, u, kv_group_slot_[static_cast<size_t>(site.group)]}, {out},
       std::move(attrs), std::nullopt, ValueBytes(op->getOperand(1)));
  chain = out;
  return absl::OkStatus();
}

// A tree value read by something outside the tree: a slice of the chain AS
// IT STANDS at this point of the walk (the analysis proved no later update
// overlaps the window before this read), reshaped to the value's shape.
absl::StatusOr<int> Lowering::KvMaterialize(mlir::Value v) {
  auto it = kv_->views.find(v);
  if (it == kv_->views.end()) return Decline("not a tree value");
  const kv::ViewSpec& spec = it->second;
  const int chain = kv_chain_[static_cast<size_t>(spec.carry)];
  const size_t R = spec.region.off.size();
  std::vector<int64_t> attrs{static_cast<int64_t>(R)};
  attrs.insert(attrs.end(), spec.region.off.begin(), spec.region.off.end());
  for (size_t j = 0; j < R; j++)
    attrs.push_back(spec.region.off[j] + spec.region.ext[j]);
  for (size_t j = 0; j < R; j++) attrs.push_back(1);
  int s = nslots_++;
  Emit(kSlice, {chain}, {s}, std::move(attrs), std::nullopt, 0);
  KvInherit(s, chain);
  kv_view_slots_.insert(s);
  if (spec.shape != spec.region.ext) {
    std::vector<int64_t> rattrs{static_cast<int64_t>(spec.shape.size())};
    rattrs.insert(rattrs.end(), spec.shape.begin(), spec.shape.end());
    const int s2 = nslots_++;
    Emit(kReshape, {s}, {s2}, std::move(rattrs), std::nullopt, 0);
    KvInherit(s2, s);
    kv_view_slots_.insert(s2);
    s = s2;
  }
  slots_[v] = s;
  kv_views_++;
  return s;
}

// After an ordinary op: if it read a chain view, its results are either
// views too (a maybe-view op) or the readers the next update ties after.
void Lowering::KvAfterOp(mlir::Operation* op) {
  bool reads = false;
  for (mlir::Value in : op->getOperands()) {
    auto it = slots_.find(in);
    if (it != slots_.end() && kv_view_slots_.count(it->second) > 0) {
      reads = true;
      break;
    }
  }
  if (!reads) return;
  const bool view = kv::MaybeView(View(op->getName().getStringRef()));
  for (mlir::Value r : op->getResults()) {
    auto it = slots_.find(r);
    if (it == slots_.end()) continue;
    if (view) {
      kv_view_slots_.insert(it->second);
    } else {
      kv_readers_.push_back(it->second);
    }
  }
}

absl::Status Lowering::LowerOpImpl(mlir::Operation* op) {
  const llvm::StringRef ref = op->getName().getStringRef();
  const absl::string_view name = View(ref);

  // P19: the row-blocked prologue's second lock.  `RowSource` decides which
  // values may be narrowed and by which rule; this asserts the consequence
  // in the file that does the emitting -- an op that READS a block must hand
  // back a block, and only an op from the row-local set may be narrowed at
  // all.  Both are already true of the set `RowSource` builds, and a
  // disagreement between the two would otherwise be a silently wrong weight
  // rather than a decline (the pack's exactness checks pass happily on
  // whatever rows they are shown).
  if (row_blocked_ != nullptr) {
    bool reads = false, writes = false, all_written = true;
    for (mlir::Value v : op->getOperands()) reads = reads || Narrowed(v);
    for (mlir::Value r : op->getResults()) {
      if (Narrowed(r)) {
        writes = true;
      } else {
        all_written = false;
      }
    }
    if (writes && !RowLocalOps().contains(name))
      return Decline(absl::StrCat("a row-blocked ", name));
    if (reads && (!writes || !all_written))
      return Decline(absl::StrCat("a row block read by ", name,
                                  ", which does not keep it"));
  }

  // What each op DOES, per the recognizers' plan (M4; the Python engine asks
  // `metaljax.interpreter._rewrite_plan` the same question here).  An absorbed
  // op is not executed and gets no slot -- so no static last use can land on
  // one -- and a root runs its recognizer's emit instead of itself.  Ahead of
  // everything else, the call splicing included: a root or an absorbed op is
  // as likely to sit inside a callee as at the top level.
  if (ctx_->plan != nullptr) {
    if (ctx_->plan->absorbed(op)) return absl::OkStatus();
    auto it = ctx_->plan->qmm_roots.find(op);
    if (it != ctx_->plan->qmm_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerQmm(op, *it->second);
    }
    auto sdpa = ctx_->plan->sdpa_roots.find(op);
    if (sdpa != ctx_->plan->sdpa_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerSdpa(op, *sdpa->second);
    }
    auto moe = ctx_->plan->moe_roots.find(op);
    if (moe != ctx_->plan->moe_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerMoe(op, *moe->second);
    }
    auto ragged = ctx_->plan->ragged_roots.find(op);
    if (ragged != ctx_->plan->ragged_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerRagged(op, *ragged->second);
    }
    auto stacked = ctx_->plan->stacked_roots.find(op);
    if (stacked != ctx_->plan->stacked_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerStackedDot(op, *stacked->second);
    }
    auto spack = ctx_->plan->stacked_pack_roots.find(op);
    if (spack != ctx_->plan->stacked_pack_roots.end()) {
      // The pack's own root has one result; the other members' results are
      // bound by its emit (the GDN/B6 precedent) and checked there.
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerStackedPack(op, *spack->second);
    }
    auto mla = ctx_->plan->mla_roots.find(op);
    if (mla != ctx_->plan->mla_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerMla(op, *mla->second);
    }
    auto gdn = ctx_->plan->gdn_roots.find(op);
    if (gdn != ctx_->plan->gdn_roots.end()) {
      // The one recognizer with two results, so no single-result gate: the
      // output is this op's, and the new recurrent state is `state_root`'s,
      // which was absorbed and is bound here (metal_gdn.cc).
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      RETURN_IF_ERROR(CheckValue(gdn->second->state_root->getResult(0)));
      return LowerGdn(op, *gdn->second);
    }
    auto norm = ctx_->plan->norm_roots.find(op);
    if (norm != ctx_->plan->norm_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerRmsNorm(op, *norm->second);
    }
    auto rope = ctx_->plan->rope_roots.find(op);
    if (rope != ctx_->plan->rope_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerRopeView(op, *rope->second);
    }
    auto proj = ctx_->plan->proj_roots.find(op);
    if (proj != ctx_->plan->proj_roots.end()) {
      if (op->getNumResults() != 1)
        return Decline("a recognizer root with several results");
      RETURN_IF_ERROR(CheckValue(op->getResult(0)));
      return LowerProjPack(op, *proj->second);
    }
  }

  // Symbol-carrying calls are spliced in rather than lowered: both run the
  // callee's block on the caller's arrays, so inlining is a transliteration
  // of the handler and not an optimization.
  if (name == "func.call") return Inline(op, "callee");
  if (name == "stablehlo.composite") {
    if (mlir::cast<mlir::stablehlo::CompositeOp>(op).getName() == "chlo.top_k")
      return LowerTopK(op);
    ASSIGN_OR_RETURN(bool direct, LowerDirectComposite(op));
    if (direct) return absl::OkStatus();
    return Inline(op, "decomposition");
  }

  // Ops whose handler is `return list(ins)`: the result IS the operand array.
  // Lowered by aliasing slots, so no entry reaches the tape and the aliasing
  // taints ride along by construction.
  if (name == "stablehlo.optimization_barrier" ||
      name == "sdy.sharding_constraint" || name == "sdy.reshard") {
    if (op->getNumResults() != op->getNumOperands())
      return Decline(absl::StrCat("op ", name, " is not an arity-preserving "
                                              "alias"));
    for (unsigned i = 0; i < op->getNumResults(); i++) {
      ASSIGN_OR_RETURN(int s, Slot(op->getOperand(i)));
      Alias(op->getResult(i), s);
    }
    return absl::OkStatus();
  }

  // A rank-0 dynamic slice or update has no index operands and nothing to
  // slice: ops/shape.py handed the operand array straight back, so this is an
  // alias like the ones above (tape.py `_rank0_passthrough`).
  if (name == "stablehlo.dynamic_slice" && op->getNumOperands() == 1) {
    ASSIGN_OR_RETURN(int s, Slot(op->getOperand(0)));
    Alias(op->getResult(0), s);
    return absl::OkStatus();
  }
  if (name == "stablehlo.dynamic_update_slice" && op->getNumOperands() == 2) {
    ASSIGN_OR_RETURN(int s, Slot(op->getOperand(1)));
    Alias(op->getResult(0), s);   // the update replaces all of the operand
    return absl::OkStatus();
  }
  // Empty updates or a zero-size operand: the same kind of alias, and it sits
  // here -- ahead of the dtype checks -- exactly where tape.py's did.
  if (name == "stablehlo.scatter" && IsScatterNoop(op)) {
    ASSIGN_OR_RETURN(int s, Slot(op->getOperand(0)));
    Alias(op->getResult(0), s);
    return absl::OkStatus();
  }

  if (IsControlOp(name)) return LowerControl(op);

  // P12: the collectives, ahead of the region gate -- all_reduce and
  // reduce_scatter carry their reduction as a region, and on one device
  // nothing in it runs.
  if (IsCollectiveOp(name)) return LowerCollective(op, name);

  // ...and the async wrapper around one of them, likewise ahead of the region
  // gate.  On one device there is nothing to overlap, so the pair is the
  // collective itself plus two aliases.
  if (name == "stablehlo.async_start") return LowerAsyncStart(op);
  if (name == "stablehlo.async_done") return LowerAsyncDone(op);

  // tape.py `_REGION_BODY_OPS`: the four ops whose region is a BODY the
  // lowering reads (structurally, or into a sub-Program) rather than a branch
  // of control flow.
  if (!op->getRegions().empty() && name != "stablehlo.reduce" &&
      name != "stablehlo.scatter" && name != "stablehlo.sort" &&
      name != "stablehlo.reduce_window" &&
      name != "stablehlo.select_and_scatter")
    return Decline(absl::StrCat("op ", name, " (it carries a region)"));

  for (mlir::Value v : op->getOperands()) RETURN_IF_ERROR(CheckValue(v));
  for (mlir::Value v : op->getResults()) RETURN_IF_ERROR(CheckValue(v));

  // P12: the two ops that MAKE a token.  `create_token` takes none and
  // `after_all` joins any number into one, and both hand back the same empty
  // array -- so the operands are read for their order alone, which the tape
  // already has (ops/callbacks.py `_token`).
  if (name == "stablehlo.create_token" || name == "stablehlo.after_all") {
    if (op->getNumResults() != 1 || !IsToken(op->getResult(0)))
      return Decline(absl::StrCat("op ", name, " with an unexpected result"));
    ASSIGN_OR_RETURN(int opcode, Opcode(name));
    std::vector<int> ins;
    for (mlir::Value v : op->getOperands()) {
      ASSIGN_OR_RETURN(int s, Slot(v));
      ins.push_back(s);
    }
    Emit(opcode, std::move(ins), {Bind(op->getResult(0))}, {}, std::nullopt, 0);
    return absl::OkStatus();
  }

  if (name == "stablehlo.constant") return LowerConstant(op);
  if (name == "stablehlo.reduce") return LowerReduce(op);
  // Scatter binds and emits itself: a drop strategy may carry a neutral VALUE
  // rather than an attribute, and a variadic scatter must decline as one
  // instead of as "an op with two results".
  if (name == "stablehlo.scatter") return LowerScatter(op);
  // tape.py `_MULTI_RESULT_OPS`: the rest of the handlers that decide for
  // themselves how many arrays they hand back.
  if (name == "stablehlo.reduce_window") return LowerReduceWindow(op);
  if (name == "stablehlo.sort") return LowerSort(op);
  if (name == "chlo.top_k") return LowerTopK(op);
  if (name == "stablehlo.rng_bit_generator") return LowerRng(op);
  // P9: the host linalg family.  Ahead of the single-result gate below,
  // because a QR hands back two arrays and an LU three.
  if (name == "stablehlo.custom_call") return LowerCustomCall(op);
  if (name == "stablehlo.cholesky")
    return LowerHostLinalg(op, HostLinalg::kCholesky);
  if (name == "stablehlo.triangular_solve")
    return LowerHostLinalg(op, HostLinalg::kTriangularSolve);

  if (op->getNumResults() != 1)
    return Decline(absl::StrCat("op ", name, " with ", op->getNumResults(),
                                " results"));

  if (name == "stablehlo.divide") {
    ASSIGN_OR_RETURN(bool folded, LowerDivideFold(op));
    if (folded) return absl::OkStatus();
  }

  std::vector<int64_t> attrs;
  if (name == "stablehlo.compare") {
    ASSIGN_OR_RETURN(attrs, LowerCompare(op));
  } else if (name == "stablehlo.convert") {
    ASSIGN_OR_RETURN(attrs, LowerConvert(op));
  } else if (name == "stablehlo.reduce_precision") {
    ASSIGN_OR_RETURN(attrs, LowerReducePrecision(op));
  } else if (name == "stablehlo.reshape") {
    ASSIGN_OR_RETURN(attrs, LowerReshape(op));
  } else if (name == "stablehlo.transpose") {
    ASSIGN_OR_RETURN(attrs, LowerTranspose(op));
  } else if (name == "stablehlo.broadcast_in_dim") {
    // P30: a broadcast of a SPLAT constant is itself a constant, and a
    // splat's device form is a zero-stride view whatever its shape -- so the
    // pair lowers as ONE payload entry instead of a constant plus a
    // per-replay broadcast op (jax's loop bodies are full of
    // `broadcast(splat)` mask and scale feeders; the source constant dies in
    // DcePass when nothing else reads it).  The dims mapping is irrelevant
    // for a uniform value.
    if (kCsePass && !Narrowed(op->getResult(0)) &&
        !Narrowed(op->getOperand(0))) {
      auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
          op->getOperand(0).getDefiningOp());
      auto rt =
          mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
      auto dense =
          cst ? mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue())
              : mlir::DenseElementsAttr();
      // Rank-0 and size-1 results stay with LowerConstant's literal rule
      // (the %.7g baking hazard: a size-1 leaf is inlined into fused-kernel
      // source); a size-1 broadcast saves nothing anyway.
      int64_t out_numel = 1;
      if (rt && rt.hasStaticShape())
        for (int64_t d : rt.getShape()) out_numel *= d;
      if (dense && rt && rt.hasStaticShape() && !rt.getShape().empty() &&
          out_numel > 1 && dense.getNumElements() >= 1 &&
          (dense.isSplat() || dense.getNumElements() == 1)) {
        auto in_slot = Slot(op->getOperand(0));
        if (in_slot.ok()) {
          auto pl = const_payloads_.find(*in_slot);
          if (pl != const_payloads_.end()) {
            std::string key = absl::StrCat(
                reinterpret_cast<uintptr_t>(cst.getValue().getAsOpaquePointer()));
            mx::Shape shape;
            for (int64_t d : rt.getShape()) {
              shape.push_back(static_cast<mx::ShapeElem>(d));
              absl::StrAppend(&key, ",", d);
            }
            auto hit = splat_bcast_slots_.find(key);
            if (hit != splat_bcast_slots_.end()) {
              Alias(op->getResult(0), hit->second);
              return absl::OkStatus();
            }
            const mx::array& src = pl->second;
            mx::array one = mx::reshape(
                mx::slice(mx::reshape(src, {static_cast<mx::ShapeElem>(
                                               src.size())}),
                          {0}, {1}),
                mx::Shape(shape.size(), 1));
            mx::array view = mx::broadcast_to(one, shape);
            pending_payload_evals_.push_back(view);
            const int out = Bind(op->getResult(0));
            const_view_.insert(out);
            const_payloads_.emplace(out, view);
            splat_bcast_slots_.emplace(std::move(key), out);
            Emit(OpcodeTable().at("stablehlo.constant"), {}, {out}, {},
                 std::move(view), ResultBytes(op));
            return absl::OkStatus();
          }
        }
      }
    }
    ASSIGN_OR_RETURN(attrs, LowerBroadcastInDim(op));
  } else if (name == "stablehlo.slice") {
    ASSIGN_OR_RETURN(attrs, LowerSlice(op));
  } else if (name == "stablehlo.concatenate") {
    ASSIGN_OR_RETURN(attrs, LowerConcatenate(op));
  } else if (name == "stablehlo.iota") {
    ASSIGN_OR_RETURN(attrs, LowerIota(op));
  } else if (name == "stablehlo.pad") {
    ASSIGN_OR_RETURN(attrs, LowerPad(op));
  } else if (name == "stablehlo.dot_general") {
    ASSIGN_OR_RETURN(attrs, LowerDotGeneral(op));
  } else if (name == "stablehlo.dynamic_slice") {
    ASSIGN_OR_RETURN(attrs, LowerDynamicSlice(op));
  } else if (name == "stablehlo.dynamic_update_slice") {
    ASSIGN_OR_RETURN(attrs, LowerDynamicUpdateSlice(op));
  } else if (name == "stablehlo.shift_left" ||
             name == "stablehlo.shift_right_logical" ||
             name == "stablehlo.shift_right_arithmetic") {
    ASSIGN_OR_RETURN(attrs, LowerShift(op));
  } else if (name == "stablehlo.bitcast_convert") {
    int enc = -1, dec = -1;
    ASSIGN_OR_RETURN(attrs, LowerBitcastConvert(op, &enc, &dec));
    if (enc >= 0 || dec >= 0)
      return LowerNarrowBitcast(op, std::move(attrs), enc, dec);
  } else if (name == "stablehlo.reverse") {
    ASSIGN_OR_RETURN(attrs, LowerReverse(op));
  } else if (name == "stablehlo.popcnt" ||
             name == "stablehlo.count_leading_zeros") {
    ASSIGN_OR_RETURN(attrs, LowerPopcnt(op));
  } else if (name == "stablehlo.fma") {
    ASSIGN_OR_RETURN(attrs, LowerFma(op));
  } else if (name == "stablehlo.fft") {
    ASSIGN_OR_RETURN(attrs, LowerFft(op));
  } else if (name == "stablehlo.select_and_scatter") {
    ASSIGN_OR_RETURN(attrs, LowerSelectAndScatter(op));
  } else if (name == "stablehlo.gather") {
    ASSIGN_OR_RETURN(attrs, LowerGather(op));
  } else if (name == "stablehlo.convolution") {
    ASSIGN_OR_RETURN(attrs, LowerConv(op));
  } else if (SimpleOps().contains(name)) {
    // no attributes
  } else {
    return Decline(absl::StrCat("op ", name));
  }

  // Convolution's opcode is registered under a pseudo-name, so that a tape
  // builder without a convolution lowering (Stage 1's) cannot reach the
  // handler with an empty attribute vector -- see native/config.cc.
  ASSIGN_OR_RETURN(int opcode,
                   Opcode(name == "stablehlo.convolution" ? "metaljax.conv"
                                                          : name));
  std::vector<int> ins;
  for (mlir::Value v : op->getOperands()) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    ins.push_back(s);
  }
  std::vector<int> outs{Bind(op->getResult(0))};
  TaintResults(op, name, ins, outs);
  ProveFloatRemainder(op, name);
  ProveComplexTanh(op, name);
  // The subnormal-divisor fold's facts about the new slot.
  if (kSubnormalDivFold && name == "stablehlo.select" && ins.size() == 3 &&
      ElementName(op->getResult(0)) == std::string("f32")) {
    select_recs_[outs[0]] =
        SelectRec{ins[0], ins[1], ins[2], op,
                  UniformF32(op->getOperand(1), inline_ops_),
                  UniformF32(op->getOperand(2), inline_ops_)};
  } else if (kSubnormalDivFold &&
             (name == "stablehlo.broadcast_in_dim" ||
              name == "stablehlo.reshape" || name == "stablehlo.transpose") &&
             ins.size() == 1) {
    move_recs_[outs[0]] = MoveRec{ins[0], op};
  }
  Emit(opcode, std::move(ins), outs, std::move(attrs), std::nullopt,
       ResultBytes(op), {}, {}, {}, RegridOf(op, name));
  if (name == "stablehlo.select_and_scatter") {
    // T2: what the window arm unrolls to, as `BlockCost` charges it.
    std::optional<WindowDecision> dec = WindowOpDecision(op);
    if (dec.has_value()) entries_.back().trace_cost = dec->extra_cost;
  }
  return absl::OkStatus();
}

int Lowering::F32Constant(float v) {
  // `LowerConstant`'s rank-0 rule: a value that `%.7g` does not round-trip,
  // or a -0.0, rides in a one-element buffer the entry reshapes to rank 0
  // (2^127 is one: it prints as 1.701412e+38).
  const bool literal = RoundTripsAsLiteral(v);
  mx::array value =
      OwnedArray(reinterpret_cast<const char*>(&v), sizeof(v),
                 literal ? mx::Shape{} : mx::Shape{1}, mx::float32);
  const int out = nslots_++;
  const_view_.insert(out);
  const_payloads_.emplace(out, value);
  std::vector<int64_t> attrs;
  if (!literal) attrs.push_back(1);
  Emit(kConstant, {}, {out}, std::move(attrs), std::move(value),
       sizeof(float));
  return out;
}

namespace {

// The block a call-like op splices -- a func.call's callee, a composite's
// decomposition, `Inline`'s two attributes -- or nullptr.
mlir::Block* SplicedBlock(mlir::ModuleOp module, mlir::Operation* op) {
  llvm::StringRef attr;
  if (mlir::isa<mlir::func::CallOp>(op)) {
    attr = "callee";
  } else if (op->getName().getStringRef() == "stablehlo.composite") {
    attr = "decomposition";
  } else {
    return nullptr;
  }
  auto sym = op->getAttrOfType<mlir::FlatSymbolRefAttr>(attr);
  if (!sym) return nullptr;
  auto fn = module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
  if (!fn || fn.getBody().getBlocks().size() != 1) return nullptr;
  return &fn.getBody().front();
}

// XLA's one-use test, which it asks after its CSE: a value read by exactly
// one op once structurally identical readers IN ONE BLOCK are merged --
// jax's value_and_grad of `x / s[:, None]` broadcasts the divisor once for
// the forward divide and again, identically, for the VJP's, and XLA:CPU
// folds both (~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round3/
// ir_a12-cpu.log).  XLA's CSE works within one computation, so an
// identical reader inside a region (a cond branch reading the value as a
// capture) is a second use; so is one op reading the value twice.
bool OneUse(mlir::Value v) {
  if (v.hasOneUse()) return true;
  mlir::Operation* first = nullptr;
  for (mlir::OpOperand& use : v.getUses()) {
    mlir::Operation* user = use.getOwner();
    if (first == nullptr) {
      first = user;
      continue;
    }
    if (user == first || user->getBlock() != first->getBlock() ||
        !mlir::OperationEquivalence::isEquivalentTo(
            first, user, mlir::OperationEquivalence::IgnoreLocations))
      return false;
  }
  return first != nullptr;
}

bool IsMove(llvm::StringRef n) {
  return n == "stablehlo.broadcast_in_dim" || n == "stablehlo.reshape" ||
         n == "stablehlo.transpose";
}

// `MslEnv::subnormal_f32`: whether `v` may be a uniform f32 subnormal
// constant the way `Lowering::UniformF32` sees one, from ANY frame -- the
// same walk (sharding annotations, moves, slices and negates, calls, while
// invariant carries),
// except that a callee's argument is followed to EVERY call site, since an
// msl plan is shared by every splice of its loop.  Over-inclusive is the
// safe direction: a loop that loses its kernel runs folded or not, and
// either way divides as its interpreted body does.
bool MaySubnormalF32(mlir::ModuleOp module, mlir::Value v, int depth) {
  for (; depth < 64; depth++) {
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      mlir::Block* owner = arg.getOwner();
      mlir::Operation* parent = owner->getParentOp();
      if (auto fn = mlir::dyn_cast_or_null<mlir::func::FuncOp>(parent)) {
        if (fn.isPublic()) return false;   // an argument of the program
        auto uses = mlir::SymbolTable::getSymbolUses(fn.getOperation(),
                                                     module.getOperation());
        if (!uses.has_value()) return false;
        for (const mlir::SymbolTable::SymbolUse& use : *uses) {
          mlir::Operation* call = use.getUser();
          if (SplicedBlock(module, call) != owner ||
              arg.getArgNumber() >= call->getNumOperands())
            continue;
          if (MaySubnormalF32(module, call->getOperand(arg.getArgNumber()),
                              depth + 1))
            return true;
        }
        return false;
      }
      auto loop = mlir::dyn_cast_or_null<mlir::stablehlo::WhileOp>(parent);
      if (!loop || loop.getBody().empty()) return false;
      mlir::Block& body = loop.getBody().front();
      const unsigned i = arg.getArgNumber();
      if (body.empty() || i >= body.getNumArguments() ||
          i >= loop->getNumOperands() || i >= body.back().getNumOperands() ||
          PeelShardingAliases(body.back().getOperand(i)) !=
              body.getArgument(i))
        return false;
      v = loop->getOperand(i);
      continue;
    }
    mlir::Operation* d = v.getDefiningOp();
    const unsigned r = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (IsShardingAlias(d)) {
      v = d->getOperand(r);
      continue;
    }
    if (mlir::Block* callee = SplicedBlock(module, d)) {
      if (callee->empty() || r >= callee->back().getNumOperands())
        return false;
      v = callee->back().getOperand(r);
      continue;
    }
    const llvm::StringRef n = d->getName().getStringRef();
    if ((IsMove(n) || n == "stablehlo.slice" || n == "stablehlo.negate") &&
        d->getNumOperands() == 1) {
      v = d->getOperand(0);
      continue;
    }
    if (n != "stablehlo.constant") return false;
    auto dense =
        mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(d->getAttr("value"));
    if (!dense || !dense.getElementType().isF32() ||
        dense.getNumElements() < 1 ||
        !(dense.isSplat() || dense.getNumElements() == 1))
      return false;
    const llvm::APFloat f = *dense.getValues<llvm::APFloat>().begin();
    return f.isDenormal();
  }
  return false;
}

int64_t StaticNumel(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return t && t.hasStaticShape() ? t.getNumElements() : -1;
}

// 1/c, rounded to nearest-even exactly as XLA's InvertConstant and LLVM's
// constant folder compute it, for an f32 SUBNORMAL c whose reciprocal is
// finite: |c| above 2^-128 or so (2^-127, jax's E8M0 floor, has the exact
// 2^127).  Smaller ones overflow to an infinity, and there x * inf is what
// Metal's x / (flushed) 0 already gives, so they are left alone.
std::optional<float> ReciprocalOfSubnormal(uint32_t bits) {
  llvm::APFloat c(llvm::APFloat::IEEEsingle(), llvm::APInt(32, bits));
  if (!c.isDenormal()) return std::nullopt;
  llvm::APFloat r(1.0f);
  const llvm::APFloat::opStatus st =
      r.divide(c, llvm::APFloat::rmNearestTiesToEven);
  if ((st & ~llvm::APFloat::opInexact) != 0 || !r.isFiniteNonZero())
    return std::nullopt;
  return r.convertToFloat();
}

// `Lowering::SeeThrough`'s walk, and the folds' (`MovesProgramArgument`):
// `v` followed up through the boundaries XLA's inlining and simplifier see
// through, `calls` the splices it is inside (outermost first).
// `loop_carries` says whether a while loop's invariant carry counts as one
// (constant sinking does that to a constant only, which is all the
// subnormal-divisor fold asks about; the reduce folds do not follow it).
mlir::Value SeeThroughCalls(mlir::ModuleOp module, mlir::Value v,
                            std::vector<mlir::Operation*>* calls,
                            bool* one_use, bool loop_carries) {
  for (int depth = 0; depth < 64; depth++) {
    if (one_use != nullptr && !OneUse(v)) *one_use = false;
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      mlir::Block* owner = arg.getOwner();
      // A spliced callee's argument: the operand of the call splicing it,
      // the innermost such call (a callee re-entered deeper would be a
      // recursion, which `Inline` declines).
      bool moved = false;
      for (size_t i = calls->size(); i-- > 0;) {
        if (SplicedBlock(module, (*calls)[i]) != owner) continue;
        if (arg.getArgNumber() >= (*calls)[i]->getNumOperands()) return v;
        v = (*calls)[i]->getOperand(arg.getArgNumber());
        calls->resize(i);
        moved = true;
        break;
      }
      if (moved) continue;
      // A while loop's INVARIANT carry -- the body hands the argument back
      // unchanged -- seen from its cond or its body: the loop's init, which
      // is what XLA's WhileLoopConstantSinking sinks into both.
      auto loop = mlir::dyn_cast_or_null<mlir::stablehlo::WhileOp>(
          owner->getParentOp());
      if (loop_carries && loop && !loop.getBody().empty()) {
        mlir::Block& body = loop.getBody().front();
        const unsigned i = arg.getArgNumber();
        if (!body.empty() && i < body.getNumArguments() &&
            i < loop->getNumOperands()) {
          mlir::Operation& ret = body.back();
          if (i < ret.getNumOperands() &&
              PeelShardingAliases(ret.getOperand(i)) == body.getArgument(i)) {
            v = loop->getOperand(i);
            if (one_use != nullptr) *one_use = false;
            continue;
          }
        }
      }
      return v;
    }
    mlir::Operation* d = v.getDefiningOp();
    // A sharding annotation (metal_alias.h): the identity on one device,
    // which XLA drops before its simplifier runs -- and which jax 0.12 puts
    // on nearly every value under an explicit mesh (`jax.make_mesh`'s
    // default), the select's arms, the select and each broadcast included.
    // An optimization_barrier is NOT one: XLA cannot see past it either.
    if (IsShardingAlias(d)) {
      v = d->getOperand(mlir::cast<mlir::OpResult>(v).getResultNumber());
      continue;
    }
    mlir::Block* callee = SplicedBlock(module, d);
    if (callee == nullptr || callee->empty()) return v;
    mlir::Operation& ret = callee->back();
    const unsigned i = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (i >= ret.getNumOperands()) return v;
    calls->push_back(d);
    v = ret.getOperand(i);
  }
  return v;
}

}  // namespace

mlir::Value Lowering::SeeThrough(mlir::Value v,
                                 std::vector<mlir::Operation*>* calls,
                                 bool* one_use) const {
  return SeeThroughCalls(ctx_->module, v, calls, one_use,
                         /*loop_carries=*/true);
}

mlir::Operation* Lowering::DefiningOpThroughCalls(
    mlir::Value v, std::vector<mlir::Operation*>* calls, bool* one_use) const {
  return SeeThrough(v, calls, one_use).getDefiningOp();
}

std::optional<uint32_t> Lowering::UniformF32(
    mlir::Value v, std::vector<mlir::Operation*> calls) const {
  // A negate on the way flips the sign: XLA's constant folder evaluates it
  // (review-4 P21 `x / -C`, P24 `where(z == 0, -C, z)`), as it does a
  // slice of a splat (P20).
  uint32_t sign = 0;
  for (int depth = 0; depth < 64; depth++) {
    mlir::Operation* d = DefiningOpThroughCalls(v, &calls, nullptr);
    if (d == nullptr) return std::nullopt;
    const llvm::StringRef n = d->getName().getStringRef();
    // An identity convert (jax's weak-type `convert` f32 -> f32, between a
    // `jnp.full` and its use) is the value itself (round-2 review N1).
    const bool identity_convert =
        n == "stablehlo.convert" && d->getNumOperands() == 1 &&
        d->getOperand(0).getType() == d->getResult(0).getType();
    if ((IsMove(n) || n == "stablehlo.slice" || n == "stablehlo.negate" ||
         identity_convert) &&
        d->getNumOperands() == 1) {
      if (n == "stablehlo.negate") sign ^= 0x80000000u;
      v = d->getOperand(0);
      continue;
    }
    if (n != "stablehlo.constant") return std::nullopt;
    auto dense = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
        d->getAttr("value"));
    if (!dense || !dense.getElementType().isF32() ||
        dense.getNumElements() < 1 ||
        !(dense.isSplat() || dense.getNumElements() == 1))
      return std::nullopt;
    const llvm::APFloat f = *dense.getValues<llvm::APFloat>().begin();
    return static_cast<uint32_t>(f.bitcastToAPInt().getZExtValue()) ^ sign;
  }
  return std::nullopt;
}

namespace {

// A block as the fold's walks see it: with the splices it sits inside.
struct Place {
  mlir::Block* block;
  std::vector<mlir::Operation*> calls;
};

// The blocks enclosing `op`, innermost first.  A spliced callee's block
// continues at the call splicing it -- the innermost such call in `calls` --
// since XLA inlines calls; the walk ends at a function nobody splices.
std::vector<Place> Enclosing(mlir::ModuleOp module, mlir::Operation* op,
                             std::vector<mlir::Operation*> calls) {
  std::vector<Place> out;
  mlir::Block* b = op->getBlock();
  for (int depth = 0; b != nullptr && depth < 64; depth++) {
    out.push_back({b, calls});
    mlir::Operation* parent = b->getParentOp();
    if (parent == nullptr) break;
    if (mlir::isa<mlir::func::FuncOp>(parent)) {
      mlir::Operation* call = nullptr;
      for (size_t i = calls.size(); i-- > 0;) {
        if (SplicedBlock(module, calls[i]) != b) continue;
        call = calls[i];
        calls.resize(i);
        break;
      }
      if (call == nullptr) break;
      b = call->getBlock();
    } else {
      b = parent->getBlock();
    }
  }
  return out;
}

}  // namespace

// The computation XLA sees `op` in -- found at the splices `calls` -- after
// it inlines calls (CallInliner) and the branch a case / if takes at compile
// time (ConditionalSimplifier, on an index `CompileTimeConstant` sees): the
// innermost enclosing block whose region is neither.  Two ops XLA's
// simplifier can rewrite together sit in the same one.
bool Lowering::SameXlaComputation(
    mlir::Operation* a, const std::vector<mlir::Operation*>& a_calls,
    mlir::Operation* b, const std::vector<mlir::Operation*>& b_calls) const {
  auto root = [&](mlir::Operation* op,
                  const std::vector<mlir::Operation*>& calls)
      -> std::optional<Place> {
    const std::vector<Place> up = Enclosing(ctx_->module, op, calls);
    for (size_t i = 0; i < up.size(); i++) {
      mlir::Operation* parent = up[i].block->getParentOp();
      if (parent == nullptr) return std::nullopt;
      const bool last = i + 1 == up.size();
      if (mlir::isa<mlir::func::FuncOp>(parent)) {
        if (last) return up[i];   // a function nobody splices: the top
        continue;                 // a call
      }
      if (!last && mlir::isa<mlir::stablehlo::CaseOp, mlir::stablehlo::IfOp>(
                       parent) &&
          parent->getNumOperands() >= 1 &&
          CompileTimeConstant(parent->getOperand(0), up[i + 1].calls))
        continue;
      return up[i];
    }
    return std::nullopt;
  };
  const std::optional<Place> ra = root(a, a_calls), rb = root(b, b_calls);
  return ra.has_value() && rb.has_value() && ra->block == rb->block &&
         ra->calls == rb->calls;
}

// XLA's simplifier merges consecutive broadcasts into one, and its broadcast
// sinking (`TryToSinkBroadcastAfterElementwiseOps`) compares two by their
// operand's shape and their dimension maps.  The root's unit dims are
// dropped: XLA:CPU treats `broadcast_to(x[:, :1], (4, 16))` and
// `s[:, None]`, s of shape (4,), as the same broadcast (both divide at run
// time: ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
// cpu_hlo_b6-cpu.log).  `shape` empty: a broadcast scalar.
//
// All of it within ONE computation: a value from outside the region the
// divide is in -- a capture, a loop-invariant carry -- is a parameter
// there, whatever broadcast made it, and XLA sinks nothing past the divide
// (review-4 P1-P3: a closed-over `broadcast(a)` divided by a broadcast of
// a select made in the body folds on XLA:CPU; P1k: an in-body broadcast of
// a closed-over broadcast of the select merges no further than the
// closed-over value).  So the walk -- through calls and sharding
// annotations -- stops at the first link outside the divide's XLA
// computation (`SameXlaComputation`), which reaches out of a branch only
// when XLA inlines it, taken at compile time (round-4b probe P2c: a
// dividend made outside `lax.cond(True, ..)` merges there, inf on
// XLA:CPU; ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
// probe_r4b-2fdd8e05.log).
//
// Any op other than a broadcast_in_dim stops the walk too.  XLA does turn
// a reshape of a broadcast SCALAR, and a transpose of any broadcast, into
// a broadcast it then sinks (review-4 P7, P8: a run-time divide there);
// this does not follow them -- a Metal-favoured difference, listed at
// `LowerDivideFold` with why it is left so.
Lowering::MergedBcast Lowering::MergedBroadcast(mlir::Operation* divide,
                                                unsigned operand) const {
  MergedBcast out;
  mlir::Value v = divide->getOperand(operand);
  std::vector<mlir::Operation*> calls = inline_ops_;
  std::vector<int64_t> dims;   // root dim -> result dim, of the chain so far
  for (int depth = 0; depth < 16; depth++) {
    std::vector<mlir::Operation*> below = calls;
    auto b = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
        DefiningOpThroughCalls(v, &below, nullptr));
    if (!b || !SameXlaComputation(divide, inline_ops_, b, below)) break;
    const llvm::ArrayRef<int64_t> bd = b.getBroadcastDimensions();
    if (!out.is) {
      dims.assign(bd.begin(), bd.end());
    } else {
      std::vector<int64_t> composed;
      for (int64_t k : bd) {
        if (k < 0 || k >= static_cast<int64_t>(dims.size())) return {};
        composed.push_back(dims[k]);
      }
      dims = std::move(composed);
    }
    out.is = true;
    v = b.getOperand();
    calls = std::move(below);
  }
  if (!out.is) return out;
  out.root = v;
  out.root_calls = calls;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t || !t.hasStaticShape() ||
      t.getRank() != static_cast<int64_t>(dims.size()))
    return {};
  for (int64_t i = 0; i < t.getRank(); i++) {
    if (t.getDimSize(i) == 1) continue;
    out.shape.push_back(t.getDimSize(i));
    out.dims.push_back(dims[i]);
  }
  return out;
}

namespace {

// What XLA's HloConstantFolding never evaluates, whatever its operands:
// side effects, control flow, an optimization_barrier (XLA cannot see past
// one), an fft.  Anything else of compile-time constants it folds.
bool XlaConstantFolds(mlir::Operation* d) {
  const llvm::StringRef n = d->getName().getStringRef();
  if (!n.starts_with("stablehlo.") && !n.starts_with("chlo.")) return false;
  static const auto* const kNever = new absl::flat_hash_set<std::string>{
      "stablehlo.custom_call",    "stablehlo.rng",
      "stablehlo.rng_bit_generator", "stablehlo.infeed",
      "stablehlo.outfeed",        "stablehlo.send",
      "stablehlo.recv",           "stablehlo.after_all",
      "stablehlo.create_token",   "stablehlo.optimization_barrier",
      "stablehlo.while",          "stablehlo.if",
      "stablehlo.case",           "stablehlo.fft",
      "stablehlo.all_reduce",     "stablehlo.all_gather",
      "stablehlo.all_to_all",     "stablehlo.reduce_scatter",
      "stablehlo.collective_permute", "stablehlo.collective_broadcast",
      "stablehlo.partition_id",   "stablehlo.replica_id"};
  return !kNever->contains(n.str());
}

}  // namespace

bool Lowering::CompileTimeConstant(mlir::Value v,
                                   std::vector<mlir::Operation*> calls) const {
  // Over-inclusive is the safe direction for both readers (the out-of-reach
  // decline, and the B6 rule's constant dividend): either way Metal then
  // does not divide by its flushed constant where XLA:CPU folds.  A node
  // budget bounds the walk.
  int budget = 256;
  std::function<bool(mlir::Value, std::vector<mlir::Operation*>, int)> walk =
      [&](mlir::Value v, std::vector<mlir::Operation*> calls,
          int depth) -> bool {
    if (depth > 16 || --budget < 0) return false;
    mlir::Operation* d = DefiningOpThroughCalls(v, &calls, nullptr);
    if (d == nullptr) return false;   // an argument, a carry that changes
    const llvm::StringRef n = d->getName().getStringRef();
    if (n == "stablehlo.constant" || n == "stablehlo.iota") return true;
    if (!XlaConstantFolds(d)) return false;
    // A reduce's (a sort's, ...) body: pure, and reading nothing from
    // outside the op.
    for (mlir::Region& r : d->getRegions()) {
      bool pure = true;
      r.walk([&](mlir::Operation* o) {
        if (o->getName().getStringRef() != "stablehlo.return" &&
            !XlaConstantFolds(o))
          pure = false;
        for (mlir::Value x : o->getOperands()) {
          mlir::Region* xr = x.getParentRegion();
          if (xr == nullptr || !r.isAncestor(xr)) pure = false;
        }
      });
      if (!pure) return false;
    }
    for (mlir::Value o : d->getOperands())
      if (!walk(o, calls, depth + 1)) return false;
    return true;
  };
  return walk(v, std::move(calls), 0);
}

// XLA:CPU rewrites `x / broadcast(B)` as `x * broadcast(1/B)` wherever the
// divide is (B of one use: here a loop parameter or a branch argument),
// and the question is whether `1/B` then meets the select it divides by.
// It does when every region boundary between the divide and the block it
// shares with the select is a while BODY -- WhileLoopInvariantCodeMotion
// hoists the invariant `1/B` out, loop by loop -- or a case on an index
// XLA knows at compile time (ConditionalSimplifier inlines the taken
// branch; jax emits one for a Python bool or int passed to lax.cond /
// lax.switch); a call is no boundary (CallInliner).  A while's COND
// region, a case on a run-time index (D6 of the round-3 review: a select
// outside a cond with a loop in the branch) or any other region keeps
// `1/B` where it is, a run-time divide by the flushed constant on XLA:CPU
// too, which is what the plain divide here computes.
// (~/.cache/metaljax-bench/logs/jax0120/narrowfloat-review3-sem/
// probe_r3-6af424e0.log, D1-D6.)
bool Lowering::XlaJoinsTheSelect(
    mlir::Operation* divide, mlir::Operation* select,
    const std::vector<mlir::Operation*>& select_calls) const {
  const std::vector<Place> up = Enclosing(ctx_->module, divide, inline_ops_);
  const std::vector<Place> at = Enclosing(ctx_->module, select, select_calls);
  size_t common = up.size();
  for (size_t i = 0; i < up.size() && common == up.size(); i++) {
    for (const Place& p : at) {
      if (p.block == up[i].block && p.calls == up[i].calls) {
        common = i;
        break;
      }
    }
  }
  if (common == up.size()) return false;
  int crossed = 0;
  for (size_t i = 0; i < common; i++) {
    mlir::Block* b = up[i].block;
    mlir::Operation* parent = b->getParentOp();
    if (mlir::isa<mlir::func::FuncOp>(parent)) continue;   // a call
    if (auto w = mlir::dyn_cast<mlir::stablehlo::WhileOp>(parent)) {
      if (w.getBody().empty() || b != &w.getBody().front()) return false;
    } else if (mlir::isa<mlir::stablehlo::CaseOp, mlir::stablehlo::IfOp>(
                   parent)) {
      if (parent->getNumOperands() < 1 ||
          !CompileTimeConstant(parent->getOperand(0), up[i + 1].calls))
        return false;
    } else {
      return false;
    }
    crossed++;
  }
  return crossed > 0;
}

// The subnormal-divisor fold.  Metal's f32 arithmetic flushes subnormals
// (operands and results), so a divisor that IS one divides by zero.  jax's MX
// `quantize` (cudnn/scaled_matmul_stablehlo.py, the mxfp8/mxfp4 modes of
// jax.nn.scaled_dot_general) does exactly that: it divides each 32-element
// block by `e8m0_to_dtype(scale)` = `where(s == 0, 2^-127, s)`, and an
// all-zero (or all-subnormal) block takes the 2^-127 -- 0/0, NaN, where
// XLA:CPU answers 0.  The CPU backend flushes at run time as well (DAZ: its
// own `x / where(z == 0, 2^-127, z)` is NaN); it answers 0 because it never
// divides by the constant.  AlgebraicSimplifier rewrites `A / Const` as
// `A * (1/Const)`, inverted at compile time, and -- on CPU only -- `A /
// broadcast(B)` with B of one use as `A * broadcast(1/B)`, after which LLVM
// folds `1 / select(p, C, y)` into `select(p, 1/C, 1/y)` with 1/C computed
// exactly.  quantize's divisor is the second form (the block scale is
// broadcast over the block).
//
// What this matches, all of it f32 and all of it static (a big divide
// becomes a big multiply; the reciprocal is taken at the block scale's
// shape), and only where the constant C is a UNIFORM f32 SUBNORMAL whose
// reciprocal is finite -- where Metal's own divide is wrong rather than at
// most an ULP from the CPU's product, as it is for a normal constant:
//   * `x / C`, C a splat (or a broadcast / reshape / transpose / slice /
//     negate of one: XLA's constant folder evaluates those);
//   * `x / broadcast(B)`, the broadcast ADDING elements (one that only adds
//     unit dims is a reshape to XLA, and the rule does not fire), B a chain
//     of broadcast / reshape / transpose down to `select(p, C, y)` or
//     `select(p, y, C)` (y a constant too: both reciprocals folded), every
//     value on the chain of one use as jax emitted
//     it -- up to identical readers in one block, which XLA's CSE merges
//     (`OneUse`) -- and x not a broadcast XLA sinks past the divide with
//     this one (below).
// C is seen through calls, through every sharding annotation (jax 0.12
// wraps nearly every value in one under an explicit mesh, `jax.make_mesh`'s
// default; XLA drops them on one device), through a constant XLA's parse
// hoisted out of a while body, a cond / case branch or any other region (a
// capture here), and through a while loop's invariant carry (`UniformF32`);
// never through an optimization_barrier, which XLA cannot see past either.
//
// The invariant carry goes further than XLA:CPU does.  WhileLoopConstantSinking
// sinks a kConstant init into the body, but the CPU pipeline runs it with
// sink_broadcast_of_constants=false (xla/service/cpu/cpu_compiler.cc and
// xla/service/while_loop_constant_sinking.cc at jax 0.12's XLA), so an
// init that is a BROADCAST of the
// constant stays a loop parameter there: XLA:CPU's `1/select(p, param, y)`
// is a run-time divide by its DAZ-flushed 2^-127, NaN.  jax's value_and_grad
// through a scan or a map hoists exactly that -- quantize's broadcast
// 2^-127 -- out of the forward loop as an invariant carry, so on every MX
// training step through a loop with a zero block XLA:CPU's scan is NaN
// (loss, and dW on 8192 of 24576 in the test's mxfp8 program) where its
// unrolled program is finite, and this fold, looking through the carry to
// the broadcast's constant, makes Metal's scan the finite one -- equal to
// that unrolled program.  A known, Metal-favoured deviation, pinned (strict
// xfail) by tests/test_narrow_bitcast.py
// test_scan_over_layers_value_and_grad_vs_cpus_own_scan
// (~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
// cpu_scan_layers-cpu.log; the HLO: ~/.cache/metaljax-bench/logs/jax0120/
// narrowfloat-review3-sem/f9_vg_opt_hlo.txt).  Limiting the carry rule to
// inits that are a constant through calls only would reproduce XLA:CPU's
// NaN.
//
// The select must be computed in THIS frame (where the slots of p and y
// are); one computed outside the region -- a capture or an invariant carry
// -- has the fold's shape but is out of its reach.  Where XLA:CPU brings
// `1/B` back to the select and folds it after all (`XlaJoinsTheSelect`: out
// of while bodies, or out of a branch taken at compile time) the divide
// DECLINES rather than give the NaN -- an msl_scan kernel is no way around
// that (`LowerWhile`); elsewhere XLA:CPU divides at run time too, and so
// does this.  The decline does not ask XLA's one-use condition of the
// select it reaches, so it also fires where XLA:CPU leaves a run-time
// divide after all -- an over-decline, never a wrong answer: a select made
// outside a scan and also returned (review-4 R4a: CPU's NaN / inf, which
// 0.11.9 matched), or read by two divides in the body (R4b: CPU folds one
// of them).  One-use as XLA sees it there depends on which divide it
// rewrites first and on fusion, which this does not model.  An msl_scan
// kernel whose body divides by a subnormal constant is declined in favour
// of the interpreted (folded) body (metal_msl.cc `ReadsSubnormalF32`, and
// `MslEnv::subnormal_f32` for a constant reaching the kernel as an input).
//
// Forms where XLA:CPU and this differ, all of them plain f32 unless said,
// and none a regression from 0.11.9 unless said:
//   * XLA:CPU folds, this does not (Metal inf / NaN where CPU is finite;
//     older than the fold): a non-uniform constant holding a subnormal (`x
//     / [C, 1, 2, 3]`), a bf16 / f16 subnormal divisor, `x / sqrt(select(p,
//     C, y))[:, None]` (LLVM folds the sqrt into the select); a constant C
//     behind arithmetic XLA's constant folder evaluates (`C * 1.0`, review-4
//     P22); a CONSTANT dividend over the select with no broadcast that adds
//     elements (`0.25 / where(z == 0, C, z)`, and jax's VJP of an
//     unbroadcast `x / where(..)`, `broadcast(1.0) / select`: LLVM folds `c
//     / select` there -- review-4 D1 / D2); a divisor XLA simplifies into
//     the fold's form (`d[:, None] * ones((1, 16))`, review-4 R5b); a select
//     also read by a jitted callee (P15: after inlining, XLA's CSE merges
//     the callee's identical broadcast, where `OneUse` counts the call's
//     operand as a second use);
//   * this folds, XLA:CPU does not (Metal finite where CPU is NaN / inf):
//     one broadcast read by two divides (B1: XLA's `A / broadcast(B)` gives
//     B a second use at the first divide it rewrites, so only that one
//     folds; this folds both); a dividend XLA turns into a broadcast it then
//     sinks with the divisor's -- a reshape or a transpose of a broadcast
//     scalar, a transpose of a broadcast (review-4 P7, P8), a reshape of one
//     whose dims survive it (MX quantize of `jnp.repeat(v, 32, -1)` with a
//     zero block: CPU's codes NaN, Metal's 0).  Left Metal-favoured on
//     purpose: following P7 would also make the MX gradient through a zero
//     broadcast-scalar cotangent (a loss weight of 0) NaN, XLA:CPU's answer
//     (~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
//     {ir_,}mx_zero_weight-cpu.log) -- the same choice as the scan carry
//     above, for Oleg;
//   * 1 ULP: a normal constant (x / y here, x * (1/y) there); a COMPUTED B
//     under a broadcast (CPU's x * broadcast(1/B) for x / B); a constant
//     dividend over an inexact reciprocal (XLA's `A / Const` needs a
//     non-constant A, so the CPU folds the exact quotient where this
//     multiplies by the rounded 1/C -- ±inf on 0.11.9), and the y arm under
//     a constant broadcast dividend c that is not a power of two (CPU's
//     c / y, this c * (1/y): jnp.mean over 3 columns, round-4b probe V3);
//   * a subnormal divisor that is not a constant to XLA either (behind an
//     optimization_barrier, or computed) is a run-time divide on both
//     sides, where Metal flushes it and XLA:CPU's generated code sometimes
//     does not (a barrier'd 2^-127 captured into a scan divides exactly on
//     CPU) -- Metal's flush-to-zero, per element.
// METALJAX_SUBNORMAL_DIV_FOLD=0 turns the fold, its decline and the msl
// decline off.  Measured against jax 0.12's XLA:CPU
// (tests/test_narrow_bitcast.py; logs in ~/.cache/metaljax-bench/logs/
// jax0120/narrowfloat-fix, .../narrowfloat/round3, .../narrowfloat/round4,
// .../narrowfloat-review3-sem/probe_r3*-6af424e0.log, and the review-4
// forms named above: .../narrowfloat-review4-semantics/
// probe_r4{,c}-0946b827.log and .../narrowfloat-review4-regression/
// {ab,c,d}-0946b827.log).
absl::StatusOr<bool> Lowering::LowerDivideFold(mlir::Operation* op) {
  if (!kSubnormalDivFold) return false;
  auto is_f32 = [](mlir::Value v) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    return t && t.hasStaticShape() && t.getElementType().isF32();
  };
  if (op->getNumOperands() != 2 || op->getNumResults() != 1 ||
      !is_f32(op->getResult(0)) || !is_f32(op->getOperand(0)) ||
      !is_f32(op->getOperand(1)) || Narrowed(op->getResult(0)) ||
      Narrowed(op->getOperand(0)) || Narrowed(op->getOperand(1)))
    return false;
  ASSIGN_OR_RETURN(int x, Slot(op->getOperand(0)));
  ASSIGN_OR_RETURN(int ds, Slot(op->getOperand(1)));
  ASSIGN_OR_RETURN(int mul_op, Opcode("stablehlo.multiply"));

  // `A / Const`: a uniform constant divisor.
  if (std::optional<uint32_t> c = UniformF32(op->getOperand(1), inline_ops_)) {
    std::optional<float> k = ReciprocalOfSubnormal(*c);
    if (!k.has_value()) return false;
    const int ks = F32Constant(*k);
    Emit(mul_op, {x, ks}, {Bind(op->getResult(0))}, {}, std::nullopt,
         ResultBytes(op));
    return true;
  }

  // With the rewrite gone (kSubnormalDivBcastFold's note) XLA:CPU still folds
  // one form: a COMPILE-TIME CONSTANT dividend over the broadcast select --
  // `0.5 / broadcast(select(p, C, y))`, and jax's VJP of `x / d[:, None]`,
  // `broadcast(1.0) / broadcast(d)`: XLA sinks the two broadcasts past the
  // divide and LLVM folds `c / select(p, C, y)` into `select(p, c / C, c / y)`
  // with c / C exact at compile time (measured on jax 0.12.1:
  // test_narrow_bitcast's `0.5 / broadcast(where(z == 0, C, z))` and the
  // value_and_grad seed are finite on XLA:CPU where `x / broadcast(..)` of a
  // run-time x is NaN / inf).  So the arm below stays on for exactly that
  // dividend.
  // "Compile-time constant" is judged on operand 0 itself, not only through a
  // broadcast chain: a splat `stablehlo.constant` (a closed-over numpy array
  // of at most 1 KiB, which jax 0.12.1 still inlines) and a reshape /
  // transpose of a broadcast constant are constants to XLA too, and XLA:CPU
  // folds them (round-2 review N1: 64 of 128 inf on Metal against 0 on CPU
  // 0.12.1 and on 0.12.0 before this test was widened).  A uniform array
  // (`UniformF32`, through moves, slices and negates), or a single-element
  // root under moves that XLA's folder evaluates (`CompileTimeConstant`).  A
  // non-uniform constant array is divided at run time on CPU (`big const`
  // above 1 KiB is an argument anyway), so it stays out.
  if (!kSubnormalDivBcastFold) {
    const MergedBcast a0 = MergedBroadcast(op, 0);
    bool constant_dividend =
        a0.is && (a0.shape.empty()
                      ? CompileTimeConstant(a0.root, a0.root_calls)
                      : UniformF32(a0.root, a0.root_calls).has_value());
    if (!constant_dividend)
      constant_dividend = UniformF32(op->getOperand(0), inline_ops_).has_value();
    if (!constant_dividend) {
      mlir::Value r = op->getOperand(0);
      std::vector<mlir::Operation*> rc = inline_ops_;
      for (int depth = 0; depth < 16; depth++) {
        std::vector<mlir::Operation*> below = rc;
        mlir::Operation* d = DefiningOpThroughCalls(r, &below, nullptr);
        const bool same_type_convert =
            d != nullptr &&
            d->getName().getStringRef() == "stablehlo.convert" &&
            d->getNumOperands() == 1 &&
            d->getOperand(0).getType() == d->getResult(0).getType();
        if (d == nullptr ||
            !(IsMove(d->getName().getStringRef()) || same_type_convert) ||
            d->getNumOperands() != 1)
          break;
        r = d->getOperand(0);
        rc = std::move(below);
      }
      constant_dividend = StaticNumel(r) == 1 && CompileTimeConstant(r, rc);
    }
    if (!constant_dividend) return false;
  }

  // `A / broadcast(select(p, C, y))`, possibly through more movement (jax's
  // `s[:, None]` is a broadcast of a broadcast, which XLA merges; a reshape
  // or a transpose between fuses into the same CPU kernel, where LLVM's
  // select fold still sees `1 / select`).  Walked on SLOTS, each link
  // checked against the MLIR op that made it -- through the calls, which
  // XLA inlines -- and against XLA's one-use condition.  `calls` follows
  // the walk: the splices the current link sits inside.
  std::vector<mlir::Operation*> calls = inline_ops_;
  // The top broadcast's own uses are not checked: one broadcast read by two
  // divides folds both (B1 in the known differences below).
  mlir::Operation* top_op =
      DefiningOpThroughCalls(op->getOperand(1), &calls, nullptr);
  auto top = move_recs_.find(ds);
  if (top_op == nullptr || top == move_recs_.end() ||
      top->second.op != top_op ||
      top_op->getName().getStringRef() != "stablehlo.broadcast_in_dim")
    return false;
  const int64_t top_in = StaticNumel(top_op->getOperand(0));
  if (top_in < 0 || StaticNumel(top_op->getResult(0)) <= top_in) return false;
  // A broadcast dividend that XLA's simplifier merges with this one --
  // a broadcast scalar, or the same broadcast of the same shape, both in
  // the divide's computation (`MergedBroadcast`) -- sinks both past the
  // divide first (`broadcast(a) / broadcast(b)` -> `broadcast(a / b)`).  The
  // divide left is by the select itself: LLVM still folds `a / select(p, C, y)`
  // when a is a constant, and divides at run time when it is not (B6 of the
  // round-3 review: NaN / inf on XLA:CPU too) -- so does the plain divide
  // here.  "A constant" as XLA's constant folder makes one: a scalar root
  // it EVALUATES (`CompileTimeConstant`: jax's VJP seed of `jnp.mean` is
  // `1.0 / n`, of `sum(..) / 4` a product -- review-4 B1e / B1h, where a
  // literal-only rule gave inf), or a uniform array (`UniformF32`; a
  // non-uniform constant array stays an array, divided at run time).  A
  // dividend broadcast along other dims stays, and folds
  // (~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
  // cpu_hlo_b6-cpu.log).
  {
    const MergedBcast a = MergedBroadcast(op, 0);
    if (a.is) {
      const MergedBcast b = MergedBroadcast(op, 1);
      const bool merges =
          a.shape.empty() || (a.shape == b.shape && a.dims == b.dims);
      const bool constant =
          a.shape.empty() ? CompileTimeConstant(a.root, a.root_calls)
                          : UniformF32(a.root, a.root_calls).has_value();
      if (merges && !constant) return false;
    }
  }
  std::vector<MoveRec> chain{top->second};
  std::optional<SelectRec> sel;
  while (!sel.has_value()) {
    const MoveRec& link = chain.back();
    const mlir::Value below = link.op->getOperand(0);
    const std::vector<mlir::Operation*> at_link = calls;
    bool one_use = true;
    mlir::Operation* next = DefiningOpThroughCalls(below, &calls, &one_use);
    auto s = select_recs_.find(link.in);
    auto m = move_recs_.find(link.in);
    if (next != nullptr && s != select_recs_.end() && s->second.op == next) {
      if (!one_use || Narrowed(below)) return false;
      sel = s->second;
      break;
    }
    if (next != nullptr && m != move_recs_.end() && m->second.op == next &&
        chain.size() < 16) {
      if (!one_use || Narrowed(below)) return false;
      chain.push_back(m->second);
      continue;
    }
    // The value below is not one this frame computed: a capture or an
    // invariant carry of the region this frame lowers.  If it is (through
    // more movement) a select of a subnormal constant, this is the fold's
    // shape with the select out of reach.  What XLA:CPU does then depends
    // on the regions in between (`XlaJoinsTheSelect`): out of while bodies
    // -- and out of a branch taken at compile time -- its `1/B` meets the
    // select and folds (finite), so Metal's divide by the flushed constant
    // would differ: decline.  Otherwise the CPU divides at run time by its
    // own flushed constant (inf / NaN, measured), and so does the plain
    // divide here.
    std::vector<mlir::Operation*> walk = at_link;
    mlir::Value v = below;
    for (int depth = 0; depth < 16; depth++) {
      mlir::Operation* d = DefiningOpThroughCalls(v, &walk, nullptr);
      if (d == nullptr) break;
      const llvm::StringRef n = d->getName().getStringRef();
      if (IsMove(n) && d->getNumOperands() == 1) {
        v = d->getOperand(0);
        continue;
      }
      if (n != "stablehlo.select" || d->getNumOperands() != 3) break;
      for (unsigned arm : {1u, 2u}) {
        std::optional<uint32_t> b = UniformF32(d->getOperand(arm), walk);
        if (b.has_value() && ReciprocalOfSubnormal(*b).has_value()) {
          if (!kSubnormalDivOutOfReachDecline) return false;
          if (!XlaJoinsTheSelect(op, d, walk)) return false;
          return Decline(absl::StrCat(
              "an f32 divide by ", kSubnormalSelectOutOfReach,
              " (XLA:CPU moves 1/select next to the select -- out of a loop "
              "body, or by inlining a branch taken at compile time -- and "
              "folds it; metaljax's subnormal-divisor fold cannot reach "
              "it)"));
        }
      }
      break;
    }
    return false;
  }
  std::optional<float> k;
  bool const_on_true = true;
  for (bool on_true : {true, false}) {
    const std::optional<uint32_t>& arm =
        on_true ? sel->true_bits : sel->false_bits;
    if (!arm.has_value()) continue;
    k = ReciprocalOfSubnormal(*arm);
    if (k.has_value()) {
      const_on_true = on_true;
      break;
    }
  }
  if (!k.has_value()) return false;
  // Every link's attributes first (each one already lowered once, as itself).
  std::vector<std::vector<int64_t>> link_attrs;
  std::vector<int> link_ops;
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    const llvm::StringRef n = it->op->getName().getStringRef();
    ASSIGN_OR_RETURN(int code, Opcode(View(n)));
    link_ops.push_back(code);
    std::vector<int64_t> a;
    if (n == "stablehlo.broadcast_in_dim") {
      ASSIGN_OR_RETURN(a, LowerBroadcastInDim(it->op));
    } else if (n == "stablehlo.reshape") {
      ASSIGN_OR_RETURN(a, LowerReshape(it->op));
    } else {
      ASSIGN_OR_RETURN(a, LowerTranspose(it->op));
    }
    link_attrs.push_back(std::move(a));
  }
  ASSIGN_OR_RETURN(int div_op, Opcode("stablehlo.divide"));
  ASSIGN_OR_RETURN(int select_op, Opcode("stablehlo.select"));
  const int64_t small = ValueBytes(sel->op->getResult(0));
  // 1/y at the select's shape -- or, when y is a uniform constant too (a
  // select of two constants), its reciprocal taken here as LLVM folds it
  // there, rounded once (review-3 H2: two subnormals, the second divided
  // at run time by its flushed value, inf) -- then the select with 1/C in
  // C's arm...
  const std::optional<uint32_t>& other =
      const_on_true ? sel->false_bits : sel->true_bits;
  auto pred_t = mlir::dyn_cast<mlir::RankedTensorType>(
      sel->op->getOperand(0).getType());
  auto sel_t =
      mlir::dyn_cast<mlir::RankedTensorType>(sel->op->getResult(0).getType());
  // Two scalar reciprocals under a rank-0 predicate select a rank-0 value,
  // broadcast back to the select's shape below (review-4 P9; a predicate of
  // the select's own shape broadcasts the scalars itself).
  const bool both_constant =
      other.has_value() && pred_t && sel_t && sel_t.hasStaticShape() &&
      (pred_t.getShape() == sel_t.getShape() || pred_t.getRank() == 0);
  int recip;
  if (both_constant) {
    llvm::APFloat r(1.0f);
    r.divide(llvm::APFloat(llvm::APFloat::IEEEsingle(), llvm::APInt(32, *other)),
             llvm::APFloat::rmNearestTiesToEven);
    recip = F32Constant(r.convertToFloat());
  } else {
    const int one = F32Constant(1.0f);
    recip = nslots_++;
    Emit(div_op, {one, const_on_true ? sel->on_false : sel->on_true}, {recip},
         {}, std::nullopt, small);
  }
  const int ks = F32Constant(*k);
  int cur = nslots_++;
  const bool scalar_select =
      both_constant && pred_t.getRank() == 0 && sel_t.getRank() > 0;
  Emit(select_op,
       {sel->pred, const_on_true ? ks : recip, const_on_true ? recip : ks},
       {cur}, {}, std::nullopt,
       scalar_select ? static_cast<int64_t>(sizeof(float)) : small);
  if (scalar_select) {
    // `LowerBroadcastInDim`'s attributes for a rank-0 operand: no
    // transpose, an all-ones interim shape, the select's shape.
    ASSIGN_OR_RETURN(int bcast_op, Opcode("stablehlo.broadcast_in_dim"));
    const int64_t rank = sel_t.getRank();
    std::vector<int64_t> attrs{0, 0, rank};
    attrs.insert(attrs.end(), static_cast<size_t>(rank), 1);
    attrs.insert(attrs.end(), sel_t.getShape().begin(),
                 sel_t.getShape().end());
    const int next = nslots_++;
    Emit(bcast_op, {cur}, {next}, std::move(attrs), std::nullopt, small);
    cur = next;
  }
  // ...moved exactly as the select was, and the product.
  size_t i = 0;
  for (auto it = chain.rbegin(); it != chain.rend(); ++it, ++i) {
    const int next = nslots_++;
    Emit(link_ops[i], {cur}, {next}, std::move(link_attrs[i]), std::nullopt,
         ValueBytes(it->op->getResult(0)));
    cur = next;
  }
  Emit(mul_op, {x, cur}, {Bind(op->getResult(0))}, {}, std::nullopt,
       ResultBytes(op));
  return true;
}

// tape.py `_absorbed_slot`.  A region's `free_values` is purely syntactic, so
// an op the ENCLOSING block absorbed still shows up as a capture -- and it has
// no slot, because it never runs.  Every consumer of it inside the region is
// absorbed too, so nothing can read it; the stand-in keeps the region's arity
// what the executor and the compile analyses both see.
int Lowering::AbsorbedSlot() {
  if (!absorbed_slot_.has_value()) {
    const int s = nslots_++;
    mx::array zero = mx::zeros(mx::Shape{}, mx::uint8);
    // Settled to a leaf like every stored payload (pending_payload_evals_):
    // a lazy node carries the lowering thread's stream.
    pending_payload_evals_.push_back(zero);
    Emit(kConstant, {}, {s}, {}, std::move(zero), 0);
    const_view_.insert(s);
    absorbed_slot_ = s;
  }
  return *absorbed_slot_;
}

// tape.py `_pack_ins`.
absl::StatusOr<std::vector<int>> Lowering::PackIns(const QmmMatch& m) {
  if (m.slot < 0 || m.nvals <= 0)
    return Decline("a quantized match with no pack");
  if (pack_slots_.empty())
    return Decline("packed weights are not in scope");
  // `emit` reads vals[0..2] and vals[-1] positionally; a pack that does not
  // have that shape would be read wrong rather than rejected, so say so here.
  const int want = 2 + (m.mode == 0 ? 1 : 0) + (m.has_perm ? 1 : 0);
  if (m.nvals != want)
    return Decline("a pack whose arity does not match its mode");
  if (m.slot + m.nvals > static_cast<int>(pack_slots_.size()))
    return Decline("a pack slot out of range");
  return std::vector<int>(pack_slots_.begin() + m.slot,
                          pack_slots_.begin() + m.slot + m.nvals);
}

// tape.py `_lower_qmm`: metaljax.qmm.emit, resolved statically.  One
// mx::quantized_matmul in place of the whole dequant-and-dot.
absl::Status Lowering::LowerQmm(mlir::Operation* op, const QmmMatch& m) {
  if (m.mode != 0 && m.mode != 1)
    return Decline("a quantized matmul mode this tape cannot spell");
  RETURN_IF_ERROR(CheckValue(m.lhs));
  ASSIGN_OR_RETURN(std::vector<int64_t> xdims, Dims(m.lhs));
  const int64_t rank = static_cast<int64_t>(xdims.size());
  std::vector<int64_t> lperm = m.lperm;
  std::vector<int64_t> sorted = lperm;
  std::sort(sorted.begin(), sorted.end());
  std::vector<int64_t> ramp(rank);
  std::iota(ramp.begin(), ramp.end(), 0);
  if (static_cast<int64_t>(lperm.size()) != rank || sorted != ramp)
    return Decline("a quantized matmul lhs permutation");
  ASSIGN_OR_RETURN(std::vector<int> packs, PackIns(m));
  ASSIGN_OR_RETURN(int x, Slot(m.lhs));
  std::vector<int> ins{x};
  ins.insert(ins.end(), packs.begin(), packs.end());

  std::vector<int64_t> attrs{lperm == ramp ? 0 : 1,
                             static_cast<int64_t>(lperm.size())};
  attrs.insert(attrs.end(), lperm.begin(), lperm.end());
  attrs.push_back(m.bshape.empty() ? 0 : 1);
  attrs.push_back(m.B);
  attrs.push_back(m.M);
  attrs.push_back(m.K);
  attrs.push_back(m.gs);
  attrs.push_back(m.bits);
  attrs.push_back(m.mode);
  attrs.push_back(m.has_perm ? 1 : 0);
  attrs.push_back(m.swapped ? 1 : 0);
  attrs.push_back(m.out_dtype);
  for (const std::vector<int64_t>* s : {&m.bshape, &m.mshape, &m.nshape}) {
    attrs.push_back(static_cast<int64_t>(s->size()));
    attrs.insert(attrs.end(), s->begin(), s->end());
  }
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.qmm"));
  std::vector<int> outs{Bind(op->getResult(0))};
  Emit(opcode, std::move(ins), outs, std::move(attrs), std::nullopt,
       ResultBytes(op));
  return absl::OkStatus();
}

// tape.py `_rec_attrs`: metaljax.sdpa._apply's (perm, shape) recipe.
void RecAttrs(const Rec& rec, std::vector<int64_t>* out) {
  if (!rec.has_perm) {
    out->push_back(0);
    out->push_back(0);
  } else {
    out->push_back(1);
    out->push_back(static_cast<int64_t>(rec.perm.size()));
    out->insert(out->end(), rec.perm.begin(), rec.perm.end());
  }
  if (!rec.has_shape) {
    out->push_back(0);
    out->push_back(0);
  } else {
    out->push_back(1);
    out->push_back(static_cast<int64_t>(rec.shape.size()));
    out->insert(out->end(), rec.shape.begin(), rec.shape.end());
  }
}

// tape.py `_lower_sdpa`: metaljax.sdpa.emit, one
// mx::fast::scaled_dot_product_attention in place of the whole chain.
absl::Status Lowering::LowerSdpa(mlir::Operation* op, const SdpaMatch& m) {
  for (mlir::Value v : {m.q, m.k, m.v}) RETURN_IF_ERROR(CheckValue(v));
  ASSIGN_OR_RETURN(int q, Slot(m.q));
  ASSIGN_OR_RETURN(int k, Slot(m.k));
  ASSIGN_OR_RETURN(int v, Slot(m.v));
  std::vector<int> ins{q, k, v};
  std::vector<int64_t> attrs;
  RecAttrs(m.q_rec, &attrs);
  RecAttrs(m.k_rec, &attrs);
  RecAttrs(m.v_rec, &attrs);
  attrs.push_back(m.dtype);
  attrs.push_back(m.out_dtype);
  // One mask slot per distinct mask, cached; the `has_mask` attr is 0, 1 or 2
  // and the executor MINIMUMs the two laid-out masks when it is 2 (they carry
  // the same sentinel, so min is the AND of the two predicates).
  auto mask_slot = [&](int kind, mlir::Value base_value, double konst,
                       double mul) -> absl::StatusOr<int> {
    if (kind != 0 && kind != 1)
      return Decline("an attention mask this tape cannot spell");
    RETURN_IF_ERROR(CheckValue(base_value));
    ASSIGN_OR_RETURN(int base, Slot(base_value));
    const MaskKey key{base, kind, konst, mul, m.dtype};
    auto hit = masks_.find(key);
    if (hit == masks_.end()) {
      const int s = nslots_++;
      ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.sdpa.mask"));
      EmitF(opcode, {base}, {s}, {kind, m.dtype, mul != 1.0 ? 1 : 0},
            {konst * mul, mul}, 0);
      hit = masks_.emplace(key, s).first;
    }
    return hit->second;
  };
  if (!m.has_mask) {
    attrs.push_back(0);
    RecAttrs(Rec{}, &attrs);
  } else {
    ASSIGN_OR_RETURN(int slot, mask_slot(m.mask_kind, m.mask_base,
                                         m.mask_const, m.mask_mul));
    ins.push_back(slot);
    attrs.push_back(m.has_mask2 ? 2 : 1);
    RecAttrs(m.mask_rec, &attrs);
    if (m.has_mask2) {
      ASSIGN_OR_RETURN(int slot2, mask_slot(m.mask2_kind, m.mask2_base,
                                            m.mask2_const, m.mask2_mul));
      ins.push_back(slot2);
      RecAttrs(m.mask2_rec, &attrs);
    }
  }
  if (!m.has_sinks) {
    attrs.push_back(0);
    RecAttrs(Rec{}, &attrs);
  } else {
    RETURN_IF_ERROR(CheckValue(m.sinks));
    ASSIGN_OR_RETURN(int sink, Slot(m.sinks));
    ins.push_back(sink);
    attrs.push_back(1);
    RecAttrs(m.sink_rec, &attrs);
  }
  // The output recipe is (reshape, transpose, reshape), each optional, and
  // each spelled the way `_rec_attrs` spells half of one.
  if (!m.has_pre) {
    attrs.push_back(0);
    attrs.push_back(0);
  } else {
    attrs.push_back(1);
    attrs.push_back(static_cast<int64_t>(m.pre.size()));
    attrs.insert(attrs.end(), m.pre.begin(), m.pre.end());
  }
  if (!m.has_out_perm) {
    attrs.push_back(0);
    attrs.push_back(0);
  } else {
    attrs.push_back(1);
    attrs.push_back(static_cast<int64_t>(m.out_perm.size()));
    attrs.insert(attrs.end(), m.out_perm.begin(), m.out_perm.end());
  }
  if (!m.has_post) {
    attrs.push_back(0);
    attrs.push_back(0);
  } else {
    attrs.push_back(1);
    attrs.push_back(static_cast<int64_t>(m.post.size()));
    attrs.insert(attrs.end(), m.post.begin(), m.post.end());
  }
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.sdpa"));
  EmitF(opcode, std::move(ins), {Bind(op->getResult(0))}, std::move(attrs),
        {m.scale}, ResultBytes(op));
  return absl::OkStatus();
}

// metal_ragged.cc's emit: the whole masked-broadcast chain and the dense
// [g, M, k] x [g, k, n] contraction become one gather_mm over the real rows
// (runtime/emits.cc kRaggedDot).  ins [x, w, ends, (layer)]; attrs
// [g, m, M, k, n, out dtype, stacked, L] -- and, in the decode form,
// ins [x0 | x, w, rhs_idx] with attrs + [form, nopad].
absl::Status Lowering::LowerRagged(mlir::Operation* op, const RaggedMatch& m) {
  const mlir::Value wv = m.stacked ? m.w_stack : m.w;
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.ragged_dot"));
  std::vector<int64_t> attrs{m.g,     m.m, m.M, m.k, m.n,
                             static_cast<int64_t>(out_code),
                             m.stacked ? 1 : 0, m.L};
  int layer = -1;
  if (m.stacked) {
    RETURN_IF_ERROR(CheckValue(m.layer));
    ASSIGN_OR_RETURN(layer, Slot(m.layer));
  }
  if (m.decode != 0) {
    // The decode form (metal_ragged.cc): ins [x0 | x, w, rhs_idx]; attrs
    // gain [form, nopad].  The index vector -- `take(ids, perm) * L +
    // layer` -- is ONE kRaggedIdx per (ids, perm, layer) in this frame,
    // shared by every dot of the layer.
    const mlir::Value rows = m.decode == 1 ? m.x0 : m.x;
    for (mlir::Value v : {rows, wv, m.ids, m.perm})
      RETURN_IF_ERROR(CheckValue(v));
    ASSIGN_OR_RETURN(int x, Slot(rows));
    ASSIGN_OR_RETURN(int w, Slot(wv));
    ASSIGN_OR_RETURN(int ids, Slot(m.ids));
    ASSIGN_OR_RETURN(int perm, Slot(m.perm));
    // L and m are part of the key: the vector is `sorted * L + layer`, so
    // two roots over stacks of different depth (or different row counts)
    // must not share one.
    const auto key = std::make_tuple(ids, perm, m.stacked ? layer : -1, m.L,
                                     m.m);
    int idx;
    auto it = ragged_idx_slots_.find(key);
    if (it != ragged_idx_slots_.end()) {
      idx = it->second;
    } else {
      ASSIGN_OR_RETURN(int idx_op, Opcode("metaljax.ragged_idx"));
      std::vector<int> idx_ins{ids, perm};
      if (m.stacked) idx_ins.push_back(layer);
      idx = nslots_++;
      Emit(idx_op, std::move(idx_ins), {idx},
           {m.m, m.L, m.stacked ? 1 : 0}, std::nullopt, m.m * 4);
      ragged_idx_slots_[key] = idx;
    }
    attrs.push_back(m.decode);
    attrs.push_back(m.nopad ? 1 : 0);
    const int out = Bind(op->getResult(0));
    Emit(opcode, {x, w, idx}, {out}, std::move(attrs), std::nullopt,
         ResultBytes(op));
    // The absorbed `slice[0:m, 0:n]` readers ARE the un-padded output.
    for (mlir::Operation* sl : m.row_slices) Alias(sl->getResult(0), out);
    return absl::OkStatus();
  }
  for (mlir::Value v : {m.x, wv, m.ends}) RETURN_IF_ERROR(CheckValue(v));
  ASSIGN_OR_RETURN(int x, Slot(m.x));
  ASSIGN_OR_RETURN(int w, Slot(wv));
  ASSIGN_OR_RETURN(int ends, Slot(m.ends));
  std::vector<int> ins{x, w, ends};
  if (m.stacked) ins.push_back(layer);
  Emit(opcode, std::move(ins), {Bind(op->getResult(0))}, std::move(attrs),
       std::nullopt, ResultBytes(op));
  return absl::OkStatus();
}

// metal_stacked.cc's emit: the helper's dynamic slice and the dot become one
// gather_mm over an [L, K, N] strided view of the ORIGINAL stack
// (runtime/emits.cc kStackedDot).  ins [x, stack, layer]; attrs
// [nperm, back_perm..., L, K, N, sl, sk, sn, M, out dtype, out rank,
// out shape...].
absl::Status Lowering::LowerStackedDot(mlir::Operation* op,
                                       const StackedDotMatch& m) {
  for (mlir::Value v : {m.x, m.layer}) RETURN_IF_ERROR(CheckValue(v));
  ASSIGN_OR_RETURN(int x, Slot(m.x));
  int w = -1;
  if (m.relayout) {
    // B3: the weights are the relaid PACK -- a trailing input of the tape,
    // threaded into this frame as a capture (`UsesPacks`) -- not the carry.
    if (m.pack_slot < 0 || pack_slots_.empty() ||
        m.pack_slot >= static_cast<int>(pack_slots_.size()))
      return Decline("a relaid stack whose pack is not in scope");
    w = pack_slots_[static_cast<size_t>(m.pack_slot)];
  } else {
    RETURN_IF_ERROR(CheckValue(m.w_carry));
    ASSIGN_OR_RETURN(w, Slot(m.w_carry));
  }
  ASSIGN_OR_RETURN(int layer, Slot(m.layer));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.stacked_dot"));
  std::vector<int64_t> attrs;
  attrs.push_back(static_cast<int64_t>(m.back_perm.size()));
  attrs.insert(attrs.end(), m.back_perm.begin(), m.back_perm.end());
  attrs.push_back(m.L);
  attrs.push_back(m.K);
  attrs.push_back(m.N);
  attrs.push_back(m.sl);
  attrs.push_back(m.sk);
  attrs.push_back(m.sn);
  attrs.push_back(m.M);
  attrs.push_back(static_cast<int64_t>(out_code));
  attrs.push_back(static_cast<int64_t>(m.out_shape.size()));
  attrs.insert(attrs.end(), m.out_shape.begin(), m.out_shape.end());
  Emit(opcode, {x, w, layer}, {Bind(op->getResult(0))}, std::move(attrs),
       std::nullopt, ResultBytes(op));
  return absl::OkStatus();
}

// metal_stacked.cc's sibling PACK: several stacked dots over ONE activation
// become ONE `metaljax.stacked_dot` over the concatenated [L, K, n_total]
// pack (a trailing input of the tape, threaded into this frame as a capture,
// `UsesPacks`), then per member a last-axis `slice` and, where the member's
// declared result is not [.., n_i], a `reshape`.  At M == 1 both are views
// of a row-contiguous [.., n_total], exactly as in `LowerProjPack`.
//
// The pack IS the members' own [L, K, N] layout concatenated on the free
// axis, so the packed dot is the same `gemv_t_gather` over the same values
// with a larger N; that kernel's per-output K order is (BM, SM, TM), and
// under its own tile rule (matmul.cpp `gather_mv`, byte-identical in
// v0.32.4 and v0.32.5: sm 8 / sn 4, sm 4 / sn 8 at K >= 8192 and
// N >= 2048, bn 16 / 4 / 2, bm 1; no #4850 retiling, no fork-02 floor)
// it does not depend on N below K = 8192, so this is bit-identical to the
// member dots there.  (metal_proj.cc's plain-gemv_t note does NOT apply:
// gather_mv has no #4850 retiling.)
//
// The emit never Declines on a matched group: a pack that is not in scope --
// which the analysis and `UsesPacks` rule out -- lowers the members as the
// literal stacked dots they were.
absl::Status Lowering::LowerStackedPack(mlir::Operation* op,
                                        const StackedPackMatch& m) {
  if (m.members.empty() || m.members.front()->root != op)
    return Decline("stacked: a pack rooted elsewhere");
  for (const auto& mem : m.members) {
    if (mem->root == nullptr || mem->root->getNumResults() != 1)
      return Decline("stacked: a pack member with several results");
    RETURN_IF_ERROR(CheckValue(mem->root->getResult(0)));
  }
  const bool in_scope = m.pack_slot >= 0 && !pack_slots_.empty() &&
                        m.pack_slot < static_cast<int>(pack_slots_.size());
  if (!in_scope) {
    if (kDebug)
      std::fprintf(stderr,
                   "[metaljax-native] stacked: %s has no pack in scope: the "
                   "dots run as written\n", m.name.c_str());
    for (const auto& mem : m.members)
      RETURN_IF_ERROR(LowerStackedDot(mem->root, *mem));
    return absl::OkStatus();
  }
  for (mlir::Value v : {m.x, m.layer}) RETURN_IF_ERROR(CheckValue(v));
  ASSIGN_OR_RETURN(int x, Slot(m.x));
  ASSIGN_OR_RETURN(int layer, Slot(m.layer));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.stacked_dot"));
  ASSIGN_OR_RETURN(int op_slice, Opcode("stablehlo.slice"));
  ASSIGN_OR_RETURN(int op_reshape, Opcode("stablehlo.reshape"));
  const int pack = pack_slots_[static_cast<size_t>(m.pack_slot)];

  // The pack is CONTIGUOUS [L, K, n_total], so the emit's view of it is the
  // identity permutation and the row-major strides of that shape.
  std::vector<int64_t> attrs{3, 0, 1, 2, m.L, m.K, m.n_total,
                             m.K * m.n_total, m.n_total, 1, m.M,
                             static_cast<int64_t>(out_code),
                             static_cast<int64_t>(m.out_band.size())};
  attrs.insert(attrs.end(), m.out_band.begin(), m.out_band.end());
  const int d_slot = nslots_++;
  Emit(opcode, {x, pack, layer}, {d_slot}, std::move(attrs), std::nullopt,
       Product(m.out_band) * m.elem_bytes);

  const int64_t rank = static_cast<int64_t>(m.out_band.size());
  int64_t off = 0;
  for (const auto& mem : m.members) {
    const int64_t n_i = mem->N;
    std::vector<int64_t> starts(static_cast<size_t>(rank), 0);
    std::vector<int64_t> limits = m.out_band;
    std::vector<int64_t> strides(static_cast<size_t>(rank), 1);
    starts.back() = off;
    limits.back() = off + n_i;
    std::vector<int64_t> band(m.out_band.begin(), m.out_band.end() - 1);
    band.push_back(n_i);
    const bool reshape = mem->out_shape != band;
    std::vector<int64_t> sattrs{rank};
    sattrs.insert(sattrs.end(), starts.begin(), starts.end());
    sattrs.insert(sattrs.end(), limits.begin(), limits.end());
    sattrs.insert(sattrs.end(), strides.begin(), strides.end());
    const int s_slot = reshape ? nslots_++ : Bind(mem->root->getResult(0));
    Emit(op_slice, {d_slot}, {s_slot}, std::move(sattrs), std::nullopt,
         ResultBytes(mem->root));
    if (reshape) {
      std::vector<int64_t> rattrs{
          static_cast<int64_t>(mem->out_shape.size())};
      rattrs.insert(rattrs.end(), mem->out_shape.begin(),
                    mem->out_shape.end());
      Emit(op_reshape, {s_slot}, {Bind(mem->root->getResult(0))},
           std::move(rattrs), std::nullopt, ResultBytes(mem->root));
    }
    off += n_i;
  }
  return absl::OkStatus();
}

// The multi-span decode attention (metal_mla.cc).  ins [q, then per span
// k, v, seg]; attrs [B, H, Hkv, D, Dv, nspans, T..., seg_val, dtype,
// out_dtype]; fattrs [mask_true, mask_false].  `H` is the QUERY head count,
// `Hkv` the KV head count (H % Hkv == 0; MLA is Hkv == H).
//
// The two-span kernel (runtime/mla.cc) is BUILT AND PROVEN HERE,
// synchronously, for gdn.h's reason: MLX generates the Metal library at
// eval, a build error on an async worker aborts the process, and this entry
// is traced into an enclosing `mx::compile` graph where nothing is
// evaluated -- so the last safe moment is this one, on the first execute,
// outside any trace.  A geometry the kernel does not take, or a source Metal
// will not build, leaves the emit on the concat path.
absl::Status Lowering::LowerMla(mlir::Operation* op, const MlaMatch& m) {
  RETURN_IF_ERROR(CheckValue(m.q));
  ASSIGN_OR_RETURN(int q, Slot(m.q));
  std::vector<int> ins{q};
  for (const MlaSpan& s : m.spans) {
    for (mlir::Value v : {s.k, s.v, s.seg}) RETURN_IF_ERROR(CheckValue(v));
    ASSIGN_OR_RETURN(int k, Slot(s.k));
    ASSIGN_OR_RETURN(int v, Slot(s.v));
    ASSIGN_OR_RETURN(int seg, Slot(s.seg));
    ins.push_back(k);
    ins.push_back(v);
    ins.push_back(seg);
  }
  ASSIGN_OR_RETURN(int dtype, DtypeCode(m.q));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.mla_sdpa"));
  if (m.spans.size() != 2)
    return Decline("a multi-span attention without two spans");
  std::vector<int64_t> attrs{m.B, m.H, m.Hkv, m.D, m.Dv,
                             static_cast<int64_t>(m.spans.size())};
  for (const MlaSpan& s : m.spans) attrs.push_back(s.T);
  attrs.push_back(m.seg_val);
  attrs.push_back(static_cast<int64_t>(dtype));
  attrs.push_back(static_cast<int64_t>(out_code));
  {
    MlaSpec spec;
    spec.B = m.B;
    spec.H = m.H;
    spec.Hkv = m.Hkv;
    spec.D = m.D;
    spec.Dv = m.Dv;
    spec.T0 = m.spans[0].T;
    spec.T1 = m.spans[1].T;
    spec.dt = dtype_of(dtype);
    spec.seg_val = m.seg_val;
    spec.mask_true = m.mask_true;
    spec.mask_false = m.mask_false;
    MlaProve(spec);
  }
  EmitF(opcode, std::move(ins), {Bind(op->getResult(0))}, std::move(attrs),
        {m.mask_true, m.mask_false}, ResultBytes(op));
  return absl::OkStatus();
}

// The gated-delta-net decode step (metal_gdn.cc).  ins [q, k, v, g, beta,
// state]; outs [o, new_state]; attrs [B, Hv, Hk, Dk, Dv, the six operand
// dtypes, out_dtype, new_state_dtype, l2q, l2k, narrow_q, narrow_k,
// narrow_state]; fattrs [scale, eps_q, eps_k].  A `narrow_*` of -1 means the
// chain stayed in f32 at that point; anything else is the dtype it rounded
// through, which runtime/gdn.cc's kernel replays.
//
// TWO RESULTS.  The new recurrent state escapes into the layer's cache, so
// `state_root` -- an absorbed op, with no slot of its own -- is bound here
// alongside the root's own result.  `AnalyzeGdn` proved that it precedes the
// root and that every outside reader of it follows the root, which is what
// makes one entry able to define both.
//
// The kernel is BUILT AND PROVEN HERE, synchronously.  MLX generates the
// Metal library at eval, a build error on an async worker aborts the
// process, and this entry is meant to be traced into an enclosing
// `mx::compile` graph where there is nothing to evaluate -- so the last safe
// moment is this one, on the first execute, outside any trace.  A source
// Metal will not build simply leaves the emit on its MLX fallback: the same
// arithmetic, op by op, which is the correct slow program.
absl::Status Lowering::LowerGdn(mlir::Operation* op, const GdnMatch& m) {
  std::vector<int> ins;
  for (mlir::Value v : {m.q, m.k, m.v, m.g, m.beta, m.state}) {
    RETURN_IF_ERROR(CheckValue(v));
    ASSIGN_OR_RETURN(int slot, Slot(v));
    ins.push_back(slot);
  }
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.gdn_step"));
  std::vector<int64_t> attrs{m.B,
                             m.Hv,
                             m.Hk,
                             m.Dk,
                             m.Dv,
                             static_cast<int64_t>(m.q_dtype),
                             static_cast<int64_t>(m.k_dtype),
                             static_cast<int64_t>(m.v_dtype),
                             static_cast<int64_t>(m.g_dtype),
                             static_cast<int64_t>(m.beta_dtype),
                             static_cast<int64_t>(m.state_dtype),
                             static_cast<int64_t>(m.out_dtype),
                             static_cast<int64_t>(m.new_state_dtype),
                             m.l2q ? 1 : 0,
                             m.l2k ? 1 : 0,
                             static_cast<int64_t>(m.narrow_q),
                             static_cast<int64_t>(m.narrow_k),
                             static_cast<int64_t>(m.narrow_state)};

  GdnSpec spec;
  spec.B = m.B;
  spec.Hv = m.Hv;
  spec.Hk = m.Hk;
  spec.Dk = m.Dk;
  spec.Dv = m.Dv;
  spec.q = dtype_of(m.q_dtype);
  spec.k = dtype_of(m.k_dtype);
  spec.v = dtype_of(m.v_dtype);
  spec.g = dtype_of(m.g_dtype);
  spec.beta = dtype_of(m.beta_dtype);
  spec.l2q = m.l2q;
  spec.l2k = m.l2k;
  spec.eps_q = m.eps_q;
  spec.eps_k = m.eps_k;
  spec.narrow_q = m.narrow_q < 0 ? mx::float32 : dtype_of(m.narrow_q);
  spec.narrow_k = m.narrow_k < 0 ? mx::float32 : dtype_of(m.narrow_k);
  spec.round_state = m.narrow_state >= 0;
  spec.narrow_state =
      m.narrow_state < 0 ? mx::float32 : dtype_of(m.narrow_state);
  spec.scale = m.scale;
  GdnProve(spec);

  const int64_t bytes =
      ValueBytes(op->getResult(0)) + ValueBytes(m.state_root->getResult(0));
  EmitF(opcode, std::move(ins),
        {Bind(op->getResult(0)), Bind(m.state_root->getResult(0))},
        std::move(attrs), {m.scale, m.eps_q, m.eps_k}, bytes);
  return absl::OkStatus();
}

// The RMS norm (metal_norm.cc).  ins [x] or [x, w]; attrs [out_dtype,
// has_weight, has_bias, offset_in_f32]; fattrs [eps, weight_offset].  MLX's
// weight argument is optional, and a norm with `with_scale=False` has none
// to bind.
absl::Status Lowering::LowerRmsNorm(mlir::Operation* op,
                                    const RmsNormMatch& m) {
  RETURN_IF_ERROR(CheckValue(m.x));
  ASSIGN_OR_RETURN(int x, Slot(m.x));
  std::vector<int> ins{x};
  if (m.w) {
    RETURN_IF_ERROR(CheckValue(m.w));
    ASSIGN_OR_RETURN(int w, Slot(m.w));
    ins.push_back(w);
  }
  if (m.b) {
    RETURN_IF_ERROR(CheckValue(m.b));
    ASSIGN_OR_RETURN(int b, Slot(m.b));
    ins.push_back(b);
  }
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  ASSIGN_OR_RETURN(int opcode, Opcode(m.layer ? "metaljax.layer_norm"
                                              : "metaljax.rms_norm"));
  EmitF(opcode, std::move(ins), {Bind(op->getResult(0))},
        {static_cast<int64_t>(out_code), m.w ? 1 : 0, m.b ? 1 : 0,
         m.offset_f32 ? 1 : 0},
        {m.eps, m.offset}, ResultBytes(op));
  return absl::OkStatus();
}

// metal_rope.cc: the rotate-half rope apply as ONE fused elementwise kernel.
//
//   x5   = reshape(x, [.., 2, h])                         view
//   r5   = slice(x5, pair axis reversed)                  view (stride -1)
//   c5   = reshape(cos, [.., 2, h]);  s5 = reshape(sin, [.., 2, h])
//   sgn  = [-1, +1] along the pair axis                   constant
//   out  = reshape(x5 * c5 + r5 * (s5 * sgn), x.shape)    view
//
// The literal chain is `x * cos + concat(-x2, x1) * sin`: the same two
// products and the same sum on the same values -- `(-x2) * sin1` and
// `x2 * (-sin1)` are one IEEE multiplication with the sign on the other
// operand -- so the answer is bit-identical; only the negate kernel and the
// concatenate's two copies are gone.  The five inputs and four ops sit in
// MLX's fusable set, so a compiled body runs them as one kernel; eagerly
// they are the same ops the literal tape ran, minus the three.
//
// The reversed slice: MLX's `slice` takes a negative stride and normalizes
// a stop of -(n+1) to "past the front" (mlx/ops.cpp normalize_slice), which
// on the pair axis of extent 2 is start 1, stop -3, stride -1.
absl::Status Lowering::LowerRopeView(mlir::Operation* op,
                                     const RopeMatch& m) {
  RETURN_IF_ERROR(CheckValue(m.x));
  RETURN_IF_ERROR(CheckValue(m.cos));
  RETURN_IF_ERROR(CheckValue(m.sin));
  ASSIGN_OR_RETURN(int x, Slot(m.x));
  ASSIGN_OR_RETURN(int c, Slot(m.cos));
  ASSIGN_OR_RETURN(int s, Slot(m.sin));
  ASSIGN_OR_RETURN(std::vector<int64_t> xd, Dims(m.x));
  ASSIGN_OR_RETURN(std::vector<int64_t> cd, Dims(m.cos));
  ASSIGN_OR_RETURN(std::vector<int64_t> sd, Dims(m.sin));
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(m.x.getType());
  if (!t) return Decline("rope: x is not a ranked tensor");
  std::optional<mx::Dtype> dt = MxDtypeOf(t.getElementType());
  if (!dt.has_value()) return Decline("rope: x has no MLX dtype");
  if (xd.empty() || xd.back() != 2 * m.h) return Decline("rope: x width");
  const int64_t rank = static_cast<int64_t>(xd.size());
  const int64_t bytes = ValueBytes(m.x);

  ASSIGN_OR_RETURN(int op_reshape, Opcode("stablehlo.reshape"));
  ASSIGN_OR_RETURN(int op_slice, Opcode("stablehlo.slice"));
  ASSIGN_OR_RETURN(int op_mul, Opcode("stablehlo.multiply"));
  ASSIGN_OR_RETURN(int op_add, Opcode("stablehlo.add"));
  ASSIGN_OR_RETURN(int op_const, Opcode("stablehlo.constant"));

  // [.., 2, h] of a [.., 2h] value: the pair axis split off the last.
  auto split = [&](const std::vector<int64_t>& d) {
    std::vector<int64_t> out{static_cast<int64_t>(d.size()) + 1};
    out.insert(out.end(), d.begin(), d.end() - 1);
    out.push_back(2);
    out.push_back(m.h);
    return out;
  };
  const int x5 = nslots_++;
  Emit(op_reshape, {x}, {x5}, split(xd), std::nullopt, bytes);
  const int c5 = nslots_++;
  Emit(op_reshape, {c}, {c5}, split(cd), std::nullopt, ValueBytes(m.cos));
  const int s5 = nslots_++;
  Emit(op_reshape, {s}, {s5}, split(sd), std::nullopt, ValueBytes(m.sin));

  // The rotated half: the pair axis reversed.
  {
    std::vector<int64_t> attrs{rank + 1};
    std::vector<int64_t> start(static_cast<size_t>(rank + 1), 0);
    std::vector<int64_t> stop(xd.begin(), xd.end() - 1);
    stop.push_back(2);
    stop.push_back(m.h);
    std::vector<int64_t> strides(static_cast<size_t>(rank + 1), 1);
    start[static_cast<size_t>(rank - 1)] = 1;
    stop[static_cast<size_t>(rank - 1)] = -3;
    strides[static_cast<size_t>(rank - 1)] = -1;
    attrs.insert(attrs.end(), start.begin(), start.end());
    attrs.insert(attrs.end(), stop.begin(), stop.end());
    attrs.insert(attrs.end(), strides.begin(), strides.end());
    const int r5 = nslots_++;
    Emit(op_slice, {x5}, {r5}, std::move(attrs), std::nullopt, bytes);

    // The sign, on the pair axis: [-1, +1] as [1, .., 1, 2, 1] in x's dtype.
    // A rank >= 2 payload, so MLX never bakes it into kernel source as a
    // literal (that is the rank-0 rule).  Settled to a leaf like every
    // stored payload (pending_payload_evals_).
    const std::string key = absl::StrCat(static_cast<int>(dt->val()), ":", rank);
    int sg;
    auto hit = rope_sgn_slots_.find(key);
    if (hit != rope_sgn_slots_.end()) {
      sg = hit->second;
    } else {
      const float vals[2] = {-1.0f, 1.0f};
      mx::Shape sshape(static_cast<size_t>(rank + 1), 1);
      sshape[static_cast<size_t>(rank - 1)] = 2;
      mx::array sgn = mx::astype(mx::array(vals, sshape, mx::float32), *dt);
      pending_payload_evals_.push_back(sgn);
      sg = nslots_++;
      const_view_.insert(sg);
      Emit(op_const, {}, {sg}, {}, sgn, 8);
      rope_sgn_slots_.emplace(key, sg);
    }

    const int ss = nslots_++;
    Emit(op_mul, {s5, sg}, {ss}, {}, std::nullopt, ValueBytes(m.sin));
    const int m1 = nslots_++;
    Emit(op_mul, {x5, c5}, {m1}, {}, std::nullopt, bytes);
    const int m2 = nslots_++;
    Emit(op_mul, {r5, ss}, {m2}, {}, std::nullopt, bytes);
    const int o5 = nslots_++;
    Emit(op_add, {m1, m2}, {o5}, {}, std::nullopt, bytes);
    std::vector<int64_t> back{rank};
    back.insert(back.end(), xd.begin(), xd.end());
    Emit(op_reshape, {o5}, {Bind(op->getResult(0))}, std::move(back),
         std::nullopt, ResultBytes(op));
  }
  return absl::OkStatus();
}

// The projection pack's emit (metal_proj.cc; B6).  Plain opcodes only, no
// runtime change: ONE `dot_general` of the shared activation against the
// pack (a trailing input of the tape, threaded into this frame as a capture
// when the block reads it, `UsesPacks`), then per member a last-axis `slice`
// of the packed output and -- where the member's declared result is
// [.., H, h] rather than [.., n_i] -- a `reshape`; the last slot of each
// chain binds that member's own result, so every consumer (bias add, rope,
// norm, kv_update) resolves through `Slot` unchanged.  At M == 1 the slices
// are shared-buffer views of a row-contiguous [.., n_total] and the
// reshapes are views of those.  `roots[1..]` are absorbed: `LowerOp`
// returns before reaching them, their results already bound here.
//
// This emit never Declines on a matched shape (a Decline discards every
// recognizer for the executable): a pack that is not in scope -- which the
// analysis and `UsesPacks` rule out -- lowers the members as the literal
// dots they were, in place.
absl::Status Lowering::LowerProjPack(mlir::Operation* op,
                                     const ProjPackMatch& m) {
  if (m.roots.empty() || m.roots[0] != op)
    return Decline("proj: a pack rooted elsewhere");
  RETURN_IF_ERROR(CheckValue(m.lhs));
  for (mlir::Operation* r : m.roots) {
    if (r->getNumResults() != 1) return Decline("proj: a member with several results");
    RETURN_IF_ERROR(CheckValue(r->getResult(0)));
  }
  ASSIGN_OR_RETURN(int x, Slot(m.lhs));
  ASSIGN_OR_RETURN(std::vector<int64_t> xd, Dims(m.lhs));
  ASSIGN_OR_RETURN(int l_code, DtypeCode(m.lhs));
  ASSIGN_OR_RETURN(int out_code, DtypeCode(op->getResult(0)));
  ASSIGN_OR_RETURN(int op_dot, Opcode("stablehlo.dot_general"));
  ASSIGN_OR_RETURN(int op_slice, Opcode("stablehlo.slice"));
  ASSIGN_OR_RETURN(int op_reshape, Opcode("stablehlo.reshape"));

  const bool in_scope = m.pack_slot >= 0 && !pack_slots_.empty() &&
                        m.pack_slot < static_cast<int>(pack_slots_.size());
  if (!in_scope) {
    if (kDebug)
      std::fprintf(stderr,
                   "[metaljax-native] proj: %s has no pack in scope: the "
                   "dots run as written\n", m.name.c_str());
    for (size_t i = 0; i < m.roots.size(); i++) {
      mlir::Operation* r = m.roots[i];
      RETURN_IF_ERROR(CheckValue(r->getOperand(1)));
      ASSIGN_OR_RETURN(int w, Slot(r->getOperand(1)));
      ASSIGN_OR_RETURN(int r_code, DtypeCode(r->getOperand(1)));
      ASSIGN_OR_RETURN(std::vector<int64_t> attrs,
                       DotAttrsFor(xd, m.rhs_dims[i], m.lb, m.rb, m.lc, m.rc,
                                   l_code, r_code, out_code,
                                   m.out_shapes[i]));
      Emit(op_dot, {x, w}, {Bind(r->getResult(0))}, std::move(attrs),
           std::nullopt, ResultBytes(r));
    }
    return absl::OkStatus();
  }
  const int pack = pack_slots_[static_cast<size_t>(m.pack_slot)];

  // The packed weight: [k_1, .., k_nc, n_total] contracted on its leading
  // dims (a view of the contiguous [K, n_total] pack), or under `nk`
  // [n_total, k_1, .., k_nc] contracted on its trailing ones.  The pack
  // ARRAY has exactly this shape (BuildProjPacks reshapes it), so the
  // runtime's `transpose(in(1), rperm)` sees the rank it was told.
  std::vector<int64_t> kdims;
  for (int64_t d : m.lc) {
    if (d < 0 || d >= static_cast<int64_t>(xd.size()))
      return Decline("proj: a contracting dim out of range");
    kdims.push_back(xd[static_cast<size_t>(d)]);
  }
  std::vector<int64_t> pdims, prc;
  if (m.nk) {
    pdims.push_back(m.n_total);
    pdims.insert(pdims.end(), kdims.begin(), kdims.end());
    for (size_t j = 0; j < kdims.size(); j++)
      prc.push_back(static_cast<int64_t>(j + 1));
  } else {
    pdims = kdims;
    pdims.push_back(m.n_total);
    for (size_t j = 0; j < kdims.size(); j++)
      prc.push_back(static_cast<int64_t>(j));
  }
  std::vector<int64_t> pout;  // lhs free dims ++ [n_total]
  for (int64_t d = 0; d < static_cast<int64_t>(xd.size()); d++) {
    bool contracted = false;
    for (int64_t c : m.lc) contracted = contracted || c == d;
    if (!contracted) pout.push_back(xd[static_cast<size_t>(d)]);
  }
  pout.push_back(m.n_total);
  ASSIGN_OR_RETURN(std::vector<int64_t> attrs,
                   DotAttrsFor(xd, pdims, m.lb, {}, m.lc, prc, l_code, l_code,
                               out_code, pout));
  const int64_t elem = m.elem_bytes > 0 ? m.elem_bytes : 4;
  const int d_slot = nslots_++;
  Emit(op_dot, {x, pack}, {d_slot}, std::move(attrs), std::nullopt,
       Product(pout) * elem);

  const int64_t rank = static_cast<int64_t>(pout.size());
  int64_t off = 0;
  for (size_t i = 0; i < m.roots.size(); i++) {
    mlir::Operation* r = m.roots[i];
    const int64_t n_i = m.n[i];
    std::vector<int64_t> starts(static_cast<size_t>(rank), 0);
    std::vector<int64_t> limits = pout;
    std::vector<int64_t> strides(static_cast<size_t>(rank), 1);
    starts.back() = off;
    limits.back() = off + n_i;
    std::vector<int64_t> band(pout.begin(), pout.end() - 1);
    band.push_back(n_i);
    const bool reshape = m.out_shapes[i] != band;
    std::vector<int64_t> sattrs{rank};
    sattrs.insert(sattrs.end(), starts.begin(), starts.end());
    sattrs.insert(sattrs.end(), limits.begin(), limits.end());
    sattrs.insert(sattrs.end(), strides.begin(), strides.end());
    const int s_slot = reshape ? nslots_++ : Bind(r->getResult(0));
    Emit(op_slice, {d_slot}, {s_slot}, std::move(sattrs), std::nullopt,
         ResultBytes(r));
    if (reshape) {
      std::vector<int64_t> rattrs{
          static_cast<int64_t>(m.out_shapes[i].size())};
      rattrs.insert(rattrs.end(), m.out_shapes[i].begin(),
                    m.out_shapes[i].end());
      Emit(op_reshape, {s_slot}, {Bind(r->getResult(0))}, std::move(rattrs),
           std::nullopt, ResultBytes(r));
    }
    off += n_i;
  }
  return absl::OkStatus();
}

// tape.py `_moe_node`: one node of metaljax.moe's pair-space plan.  The plan
// is an interpreter over these in `emit`, so the lowering spreads it over the
// tape -- one entry per node, in the plan's own dependency order -- and
// liveness then prunes the pair-space intermediates exactly as it prunes
// anything else.
absl::StatusOr<int> Lowering::LowerMoeNode(const MoeMatch& m,
                                           const MoeNode& node,
                                           const std::vector<int>& slots,
                                           int eidx, int tidx) {
  auto vec = [](std::vector<int64_t>* out, const std::vector<int64_t>& xs) {
    out->push_back(static_cast<int64_t>(xs.size()));
    out->insert(out->end(), xs.begin(), xs.end());
  };
  switch (node.kind) {
    case MoeNode::kExt: {
      if (node.op != nullptr) {
        // A nullary op bound inside a callee (a constant or an iota): the
        // emit re-runs its handler on an empty environment, so the tape emits
        // it as the op it is.
        const absl::string_view name = View(node.op->getName().getStringRef());
        if (name == "stablehlo.constant") {
          RETURN_IF_ERROR(LowerConstant(node.op));
        } else if (name == "stablehlo.iota") {
          ASSIGN_OR_RETURN(std::vector<int64_t> attrs, LowerIota(node.op));
          ASSIGN_OR_RETURN(int opcode, Opcode(name));
          Emit(opcode, {}, {Bind(node.op->getResult(0))}, std::move(attrs),
               std::nullopt, ValueBytes(node.op->getResult(0)));
        } else {
          return Decline(absl::StrCat("moe: ", name, " inside a callee"));
        }
        return Slot(node.op->getResult(0));
      }
      RETURN_IF_ERROR(CheckValue(node.value));
      ASSIGN_OR_RETURN(int src, Slot(node.value));
      const int s = nslots_++;
      Emit(Opcode("metaljax.moe.gather").value(), {src, eidx, tidx}, {s},
           {node.ea >= 0 ? 1 : 0, node.ea >= 0 ? node.ea : 0,
            node.ta >= 0 ? 1 : 0, node.ta >= 0 ? node.ta : 0, m.P},
           std::nullopt, 0);
      if (node.ea < 0 && node.ta < 0) {
        // The handler hands the array straight back, so the slot may BE an
        // argument's (or a constant's) storage; carry the taints.
        auto it = arg_alias_.find(src);
        if (it != arg_alias_.end()) arg_alias_[s] = it->second;
        if (const_view_.count(src)) const_view_.insert(s);
      }
      return s;
    }

    case MoeNode::kElem: {
      std::vector<int> ins;
      for (int i : node.srcs) ins.push_back(slots[i]);
      const int s = nslots_++;
      const absl::string_view name = View(node.op->getName().getStringRef());
      if (name == "stablehlo.concatenate") {
        auto attr = node.op->getAttrOfType<mlir::IntegerAttr>("dimension");
        if (!attr) return Decline("moe: a concatenate with no dimension");
        int64_t axis = 1;
        for (int64_t i = 0; i < attr.getValue().getSExtValue(); i++)
          if (i != node.ea && i != node.ta) axis++;
        ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.moe.concat"));
        Emit(opcode, std::move(ins), {s}, {axis}, std::nullopt, 0);
        return s;
      }
      for (mlir::Value v : node.op->getOperands())
        RETURN_IF_ERROR(CheckValue(v));
      for (mlir::Value v : node.op->getResults())
        RETURN_IF_ERROR(CheckValue(v));
      std::vector<int64_t> attrs;
      if (name == "stablehlo.compare") {
        ASSIGN_OR_RETURN(attrs, LowerCompare(node.op));
      } else if (name == "stablehlo.convert") {
        ASSIGN_OR_RETURN(attrs, LowerConvert(node.op));
      } else if (!SimpleOps().contains(name)) {
        return Decline(absl::StrCat("moe: ", name, " needs its own lowering"));
      }
      ASSIGN_OR_RETURN(int opcode, Opcode(name));
      ProveFloatRemainder(node.op, name);
      ProveComplexTanh(node.op, name);
      Emit(opcode, std::move(ins), {s}, std::move(attrs), std::nullopt, 0, {},
           {}, {}, RegridOf(node.op, name));
      return s;
    }

    case MoeNode::kView: {
      // `pair_lead` asks whether the SOURCE has a pair axis, not this node.
      const MoeNode& src = m.order[node.src];
      std::vector<int64_t> attrs{(src.ea >= 0 || src.ta >= 0) ? 1 : 0,
                                 node.view};
      if (node.view == 0) {
        attrs.push_back(static_cast<int64_t>(node.keep.size()));
        for (int64_t d : node.keep) {
          attrs.push_back(d < 0 ? 0 : 1);
          attrs.push_back(d < 0 ? 0 : d);
        }
        vec(&attrs, node.trailing);
      } else if (node.view == 1) {
        vec(&attrs, node.order);
      } else if (node.view == 2) {
        vec(&attrs, node.trailing);
      } else if (node.view == 3) {
        attrs.push_back(static_cast<int64_t>(node.slices.size() / 3));
        attrs.insert(attrs.end(), node.slices.begin(), node.slices.end());
      } else if (node.view == 4) {
        std::vector<int64_t> sorted = node.order;
        std::sort(sorted.begin(), sorted.end());
        attrs.push_back(node.order != sorted ? 1 : 0);
        vec(&attrs, node.order);
        vec(&attrs, node.trailing);
      } else {
        return Decline("moe: an unknown view");
      }
      const int s = nslots_++;
      ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.moe.view"));
      Emit(opcode, {slots[node.src]}, {s}, std::move(attrs), std::nullopt, 0);
      return s;
    }

    case MoeNode::kDot: {
      const MoeNode& data = m.order[node.data];
      const bool shortcut =
          data.kind == MoeNode::kExt && data.ea < 0 && data.op == nullptr;
      std::vector<int> ins;
      int64_t ta = 0;
      if (shortcut) {
        if (data.ta < 0)
          return Decline("moe: an ungathered dot operand with no token axis");
        RETURN_IF_ERROR(CheckValue(data.value));
        ASSIGN_OR_RETURN(int s, Slot(data.value));
        ins = {s, eidx, tidx};
        ta = data.ta;
      } else {
        ins = {slots[node.data], eidx};
      }
      int64_t gs = 0, bits = 0, mode = 0;
      bool has_perm = false;
      if (node.pack != nullptr) {
        ASSIGN_OR_RETURN(std::vector<int> packs, PackIns(*node.pack));
        ins.insert(ins.end(), packs.begin(), packs.end());
        gs = node.pack->gs;
        bits = node.pack->bits;
        mode = node.pack->mode;
        has_perm = node.pack->has_perm;
      } else {
        RETURN_IF_ERROR(CheckValue(node.weight));
        ASSIGN_OR_RETURN(int w, Slot(node.weight));
        ins.push_back(w);
      }
      std::vector<int64_t> attrs{
          shortcut ? 1 : 0,
          (data.ea >= 0 || data.ta >= 0) ? 1 : 0,
          ta,
          node.pack != nullptr ? 1 : 0,
          m.E,
          node.n_first ? 1 : 0,
          gs,
          bits,
          mode,
          has_perm ? 1 : 0,
          m.P,
          node.M,
          node.K,
          node.N,
          node.out_dtype};
      vec(&attrs, node.mshape);
      vec(&attrs, node.nshape);
      const int s = nslots_++;
      ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.moe.dot"));
      Emit(opcode, std::move(ins), {s}, std::move(attrs), std::nullopt, 0);
      return s;
    }
  }
  return Decline("moe: an unknown plan node");
}

// tape.py `_lower_moe`: the gathered expert dispatch.  Only the TAIL is
// charged the root's bytes, which keeps the eager flush landing where the
// Python engine's lands.
absl::Status Lowering::LowerMoe(mlir::Operation* op, const MoeMatch& m) {
  RETURN_IF_ERROR(CheckValue(m.indices));
  RETURN_IF_ERROR(CheckValue(m.weights));
  ASSIGN_OR_RETURN(int idx, Slot(m.indices));
  const int eidx = nslots_++;
  ASSIGN_OR_RETURN(int eop, Opcode("metaljax.moe.eidx"));
  Emit(eop, {idx}, {eidx}, {m.P}, std::nullopt, 0);
  const int tidx = nslots_++;
  ASSIGN_OR_RETURN(int top, Opcode("metaljax.moe.tidx"));
  Emit(top, {}, {tidx}, {m.T, m.K}, std::nullopt, 0);

  std::vector<int> slots(m.order.size(), -1);
  for (size_t i = 0; i < m.order.size(); i++) {
    ASSIGN_OR_RETURN(slots[i], LowerMoeNode(m, m.order[i], slots, eidx, tidx));
  }
  if (m.out < 0 || m.out >= static_cast<int>(slots.size()))
    return Decline("moe: the plan's output is not in its order");

  const MoeNode& out = m.order[m.out];
  std::vector<int64_t> attrs{(out.ea >= 0 || out.ta >= 0) ? 1 : 0,
                             m.P,
                             m.T,
                             m.K,
                             m.sum_dtype,
                             m.out_dtype,
                             m.out_axis,
                             static_cast<int64_t>(m.out_shape.size())};
  attrs.insert(attrs.end(), m.out_shape.begin(), m.out_shape.end());
  ASSIGN_OR_RETURN(int wslot, Slot(m.weights));
  ASSIGN_OR_RETURN(int opcode, Opcode("metaljax.moe.tail"));
  Emit(opcode, {slots[m.out], wslot}, {Bind(op->getResult(0))},
       std::move(attrs), std::nullopt, ResultBytes(op));
  return absl::OkStatus();
}

// tape.py `_build`: the entries, their drop lists, and the Program.
// P30: merge structurally identical pure entries.  One forward pass with a
// slot remap applied as it goes, so chains collapse transitively: once two
// constants share a slot, the iotas over them key equal, then the multiplies,
// and maxtext's second 163840x32 rope table -- an exact copy of the first,
// jax re-emits it per rope application -- follows its leaves into the first
// one entry at a time, gather included.
void Lowering::CsePass(std::vector<int>& outputs) {
  if (!kCsePass || entries_.empty()) return;
  std::vector<int> remap(nslots_);
  for (int i = 0; i < nslots_; i++) remap[i] = i;
  absl::flat_hash_map<std::string, size_t> seen;
  std::vector<Pending> kept;
  kept.reserve(entries_.size());
  int64_t merged = 0;
  for (Pending& e : entries_) {
    for (int& s : e.ins) s = remap[s];
    // Payload entries are excluded because a payload has no cheap identity
    // here -- `LowerConstant` already merged constants by their uniqued
    // attribute, which is the identity that matters.
    const bool eligible = !e.payload.has_value() && e.regions.empty() &&
                          !e.host && !e.msl && PurePassOp(e.op);
    if (!eligible) {
      kept.push_back(std::move(e));
      continue;
    }
    std::string key;
    key.reserve(24 + e.ins.size() * 4 + e.attrs.size() * 6);
    absl::StrAppend(&key, e.op, "|");
    for (int s : e.ins) absl::StrAppend(&key, s, ",");
    absl::StrAppend(&key, "|");
    for (int64_t a : e.attrs) absl::StrAppend(&key, a, ",");
    absl::StrAppend(&key, "|");
    for (double f : e.fattrs) {
      uint64_t bits;
      std::memcpy(&bits, &f, sizeof(bits));
      absl::StrAppend(&key, bits, ",");
    }
    absl::StrAppend(&key, "|", e.regrid);
    auto it = seen.find(key);
    if (it == seen.end()) {
      seen.emplace(std::move(key), kept.size());
      kept.push_back(std::move(e));
      continue;
    }
    const Pending& first = kept[it->second];
    if (first.outs.size() != e.outs.size()) {  // same key implies same arity;
      kept.push_back(std::move(e));            // stay safe anyway
      continue;
    }
    for (size_t i = 0; i < e.outs.size(); i++)
      remap[e.outs[i]] = first.outs[i];
    merged++;
  }
  entries_ = std::move(kept);
  for (int& s : outputs) s = remap[s];
  if (kDebug && merged > 0)
    std::fprintf(stderr, "[metaljax-native] cse: merged %lld entries\n",
                 static_cast<long long>(merged));
}

// P30: evaluate the argument-independent subgraphs of a region frame once and
// replace them with payload constants.  The classification walks only the
// BOUNDARY -- const slots read by dynamic entries or returned: an entry there
// becomes a payload unless it is already a constant, is a broadcast (whose
// materialization would trade a zero-stride view for real bytes; its input
// folds instead), or is over the byte caps (then ITS const inputs are the new
// boundary).  Interior entries are never materialized: they run once, in a
// throwaway Program, to produce the boundary's values.  Any evaluation
// failure keeps the literal tape -- a correct slow program, never a wrong
// fast one.
//
// The constants XLA's parse hoisted out of the region arrive as captures;
// `const_leaves_` names the ones whose value is known, and with `leaves` the
// pass starts from them too (what the same body folded when jax 0.11 lowered
// it behind a func.call).  When a pass that read such a leaf gives up (an
// evaluation failure, an interior over METALJAX_FOLD_EVAL_MB, or the round
// cap below), `FoldConstants` runs it again without them, so a hoisted
// constant never costs a frame the leafless fold.  That rerun is the
// leafless BOUNDARY with the METALJAX_FOLD_HOISTED=1 rules still on (the
// size-1 demotion and the uniform views below), not the 0.12.0 fold: a
// frame narrated "retrying without the hoisted leaves" is not at 0.12.0
// parity.  Returns whether the caller should do that.
//
// With METALJAX_FOLD_HOISTED on, three more rules (all off at =0, which is
// the 0.12.0 fold):
//   * a size-1 payload the scalar-inlining guard rejects is DEMOTED -- kept
//     on the tape together with the size-1 cone that computes it, the
//     cone's other const inputs the new boundary -- and the evaluation
//     reruns; such scalars no longer cost the frame every other fold;
//   * a payload of more than one element whose elements are all bitwise
//     equal, and whose every reader is lazy (`FoldLazyElementwise` /
//     `FoldPureView`), is stored as a zero-stride view of one element (what
//     LowerConstant does for a splat), not materialized for the
//     executable's lifetime.  A uniform payload with any other reader is
//     held dense;
//   * a root whose evaluated array IS a hoisted leaf's array (the
//     capture-alias rule, in the round loop below) stays on the tape.
void Lowering::FoldConstants(std::vector<int>& outputs) {
  if (!FoldConstantsPass(outputs, kFoldHoisted)) return;
  if (kDebug)
    std::fprintf(stderr,
                 "[metaljax-native] fold: retrying without the hoisted "
                 "leaves (the leafless boundary, size-1 demotion and "
                 "uniform views still on)\n");
  FoldConstantsPass(outputs, false);
}

bool Lowering::FoldConstantsPass(std::vector<int>& outputs, bool leaves) {
  if (!kFoldPass || !region_ || entries_.empty()) return false;
  const int64_t max_bytes = std::max<int64_t>(kFoldMaxMb, 0) << 20;
  const int64_t total_cap = std::max<int64_t>(kFoldTotalMb, 0) << 20;
  const size_t n = entries_.size();
  std::vector<char> is_const(nslots_, 0);
  std::vector<char> centry(n, 0);
  std::vector<int> def(nslots_, -1);
  // The hoisted leaves: captures holding an enclosing frame's constant.  No
  // entry defines them (def stays -1), so they are never classified -- a
  // leaf is never a payload of THIS frame, whatever its size; only what is
  // computed from it can be, under the same byte caps as any entry.
  if (leaves)
    for (const auto& kv : const_leaves_)
      if (kv.first >= 0 && kv.first < nslots_) is_const[kv.first] = 1;
  for (size_t i = 0; i < n; i++) {
    const Pending& e = entries_[i];
    for (int o : e.outs) def[o] = static_cast<int>(i);
    if (e.op == kConstant) {
      centry[i] = 1;
      for (int o : e.outs) is_const[o] = 1;
      continue;
    }
    if (!FoldableOp(e.op) || !e.regions.empty() || e.host || e.msl) continue;
    bool all = true;
    for (int s : e.ins) all = all && is_const[s] != 0;
    if (!all) continue;  // an iota has no ins and is vacuously const
    centry[i] = 1;
    for (int o : e.outs) is_const[o] = 1;
  }
  // Whether every reader of slot `s0` reads it lazily (`FoldLazyElementwise`
  // above): `readers[s]` lists the entries of the set in question that read
  // slot s, and a slot marked in `sinks` (a block output) has a reader this
  // frame cannot see, so it is not lazy.  Pure views are followed to their
  // own readers.  The evaluation estimate and the uniform rule both ask it.
  auto reads_lazily = [&](int s0, const std::vector<std::vector<int>>& readers,
                          const std::vector<char>* sinks) {
    std::vector<int> stack{s0};
    absl::flat_hash_set<int> seen;
    while (!stack.empty()) {
      const int s = stack.back();
      stack.pop_back();
      if (s < 0 || s >= nslots_ || !seen.insert(s).second) continue;
      if (sinks != nullptr && (*sinks)[s]) return false;
      for (int r : readers[s]) {
        const Pending& e = entries_[r];
        if (e.host || e.msl || !e.regions.empty()) return false;
        if (FoldLazyElementwise(e.op)) continue;
        if (!FoldPureView(e.op)) return false;
        for (int o : e.outs) stack.push_back(o);
      }
    }
    return true;
  };
  // 0 unseen/interior, 1 keep, 2 fold, 3 queued.
  std::vector<char> cls(n, 0);
  std::vector<int> work;
  int64_t total = 0;
  auto consider = [&](int s) {
    if (s < 0 || s >= nslots_ || !is_const[s]) return;
    const int d = def[s];
    if (d < 0 || cls[d] != 0) return;
    cls[d] = 3;
    work.push_back(d);
  };
  for (size_t i = 0; i < n; i++) {
    if (centry[i]) continue;
    for (int s : entries_[i].ins) consider(s);
  }
  for (int s : outputs) consider(s);
  bool any = false;
  // Drains `work`; a demotion (the size-1 rule below) refills it.
  auto classify = [&]() {
    while (!work.empty()) {
      const int d = work.back();
      work.pop_back();
      const Pending& e = entries_[d];
      if (e.op == kConstant || e.op == kBroadcastInDim ||
          e.bytes > max_bytes || total + e.bytes > total_cap) {
        cls[d] = 1;
        for (int s : e.ins) consider(s);
      } else {
        cls[d] = 2;
        total += e.bytes;
        any = true;
      }
    }
  };
  classify();
  if (!any) return false;
  const int64_t eval_cap = std::max<int64_t>(kFoldEvalMb, 0) << 20;
  std::vector<int> proots;
  std::vector<mx::array> vals;
  // The hoisted leaves the evaluation reads (sorted: the throwaway Program's
  // entry order must not depend on hash order).
  std::vector<int> leaf_reads;
  int64_t eval_peak = 0;
  // Termination: every round that does not end the loop demotes at least
  // one fold entry (each size-1 offender and each capture-aliasing root
  // below is a cls-2 root) to cls 1, and nothing
  // ever leaves cls 1, so there are at most as many rounds as fold entries.
  // A round demotes an offender's whole size-1 CONE (every size-1 f32 /
  // complex64 fold entry it is computed from through such entries), so a
  // chain of rejected scalars costs one round, not one per link; a further
  // round is needed only where the cone's boundary is a kept entry (a
  // broadcast, an over-cap entry) whose own inputs hold another rejected
  // size-1 value -- a size-1 -> broadcast -> reduce-to-size-1 alternation --
  // or where a kept capture-alias root reads a const entry that was not
  // classified yet (an identity over an identity of a leaf: each link of
  // such a chain is found in its own round).
  // The cap is a defensive bound on how often such a frame re-evaluates its
  // interior (no known program reaches it); past it the pass gives up.
  constexpr int kMaxFoldRounds = 16;
  for (int round = 0;; round++) {
    // The payload slots, in entry order: fold-entry outs a kept entry reads
    // or the block returns.
    std::vector<char> needed(nslots_, 0);
    auto boundary_read = [&](int s) {
      if (s >= 0 && s < nslots_ && is_const[s] && def[s] >= 0 &&
          cls[def[s]] == 2)
        needed[s] = 1;
    };
    for (size_t i = 0; i < n; i++) {
      if (centry[i] && cls[i] != 1) continue;
      for (int s : entries_[i].ins) boundary_read(s);
    }
    for (int s : outputs) boundary_read(s);
    proots.clear();
    for (size_t i = 0; i < n; i++) {
      if (!centry[i] || cls[i] == 1) continue;
      for (int o : entries_[i].outs)
        if (needed[o]) proots.push_back(o);
    }
    if (proots.empty()) return false;
    // Evaluate: every const entry backward-reachable from the roots, as its
    // own Program (with drop lists, so the table's forty 41 MB intermediates
    // die at their last use), settled by one blocking eval.
    vals.clear();
    leaf_reads.clear();
    std::vector<int> small;
    std::vector<mx::array> small_vals;
    try {
      std::vector<char> reach(n, 0);
      std::vector<char> leaf_seen(nslots_, 0);
      std::vector<int> stack;
      for (int s : proots) {
        if (def[s] >= 0 && !reach[def[s]]) {
          reach[def[s]] = 1;
          stack.push_back(def[s]);
        }
      }
      while (!stack.empty()) {
        const int d = stack.back();
        stack.pop_back();
        for (int s : entries_[d].ins) {
          const int p = def[s];
          if (p >= 0 && !reach[p]) {
            reach[p] = 1;
            stack.push_back(p);
          } else if (p < 0 && leaves && !leaf_seen[s] &&
                     const_leaves_.contains(s)) {
            leaf_seen[s] = 1;
            leaf_reads.push_back(s);
          }
        }
      }
      std::sort(leaf_reads.begin(), leaf_reads.end());
      std::vector<size_t> order;
      for (size_t i = 0; i < n; i++)
        if (reach[i]) order.push_back(i);
      // The cone probe: the interior's single-result entries of at most 8
      // bytes (a [1] complex64 is 8) are returned too, so that a demotion
      // below knows which of an offender's inputs are size-1 float /
      // complex64 values -- the tape holds no dtype.  Never released, a few bytes each.
      if (kFoldHoisted) {
        absl::flat_hash_set<int> rootset(proots.begin(), proots.end());
        for (size_t i : order) {
          const Pending& e = entries_[i];
          if (e.outs.size() == 1 && e.bytes > 0 && e.bytes <= 8 &&
              !rootset.contains(e.outs[0]))
            small.push_back(e.outs[0]);
        }
      }
      // Positions: the leaves first (as kConstant entries of the throwaway
      // Program, exactly as the enclosing frame's entry hands the value
      // out), then the reached entries.
      const size_t nl = leaf_reads.size();
      absl::flat_hash_map<int, size_t> last;
      for (size_t j = 0; j < order.size(); j++)
        for (int s : entries_[order[j]].ins) last[s] = nl + j;
      for (size_t j = 0; j < order.size(); j++)
        for (int s : entries_[order[j]].outs) last.emplace(s, nl + j);
      for (size_t j = 0; j < nl; j++) last.emplace(leaf_reads[j], j);
      for (int s : proots) last.erase(s);
      for (int s : small) last.erase(s);
      std::vector<std::vector<int>> drops(nl + order.size());
      for (const auto& kv : last) drops[kv.second].push_back(kv.first);
      // The evaluation's peak of live bytes, estimated off the same drop
      // lists: a constant (a leaf, an in-region payload) is resident anyway
      // and counts 0; a broadcast is a view that keeps its source alive and
      // counts what its inputs hold -- plus its full logical bytes when any
      // reader in the interior is not lazy (`reads_lazily`: MLX's reduce,
      // matmul, sort ... copy a broadcast operand to a dense buffer, so a
      // never-taken `full((16384, 16384), 2.0).sum(0)` allocates 1 GiB);
      // every other entry its result bytes, released at its last use (the
      // roots are never released).
      eval_peak = 0;
      {
        std::vector<std::vector<int>> interior_readers(nslots_);
        for (size_t i : order)
          for (int s : entries_[i].ins)
            if (s >= 0 && s < nslots_)
              interior_readers[s].push_back(static_cast<int>(i));
        absl::flat_hash_map<int, int64_t> held;
        int64_t live = 0;
        auto release = [&](size_t j) {
          for (int s : drops[j]) {
            auto h = held.find(s);
            if (h == held.end()) continue;
            live -= h->second;
            held.erase(h);
          }
        };
        for (size_t j = 0; j < nl; j++) release(j);
        for (size_t j = 0; j < order.size(); j++) {
          const Pending& e = entries_[order[j]];
          int64_t b = 0;
          if (e.op == kBroadcastInDim) {
            for (int s : e.ins) {
              auto h = held.find(s);
              if (h != held.end()) b += h->second;
            }
            for (int o : e.outs)
              if (!reads_lazily(o, interior_readers, nullptr)) {
                b += e.bytes;
                break;
              }
          } else if (e.op != kConstant) {
            b = e.bytes;
          }
          const int64_t per = e.outs.empty()
                                  ? 0
                                  : b / static_cast<int64_t>(e.outs.size());
          for (int o : e.outs) held[o] += per;
          live += per * static_cast<int64_t>(e.outs.size());
          eval_peak = std::max(eval_peak, live);
          release(nl + j);
        }
      }
      if (leaves && !leaf_reads.empty() && eval_peak > eval_cap) {
        if (kDebug)
          std::fprintf(stderr,
                       "[metaljax-native] fold: evaluation through %lld "
                       "hoisted leaves would peak at %.1f MB (over "
                       "METALJAX_FOLD_EVAL_MB=%lld)\n",
                       static_cast<long long>(leaf_reads.size()),
                       static_cast<double>(eval_peak) / (1 << 20),
                       static_cast<long long>(kFoldEvalMb));
        return true;
      }
      Program tmp(nslots_, 0);
      for (size_t j = 0; j < nl; j++) {
        const ConstLeaf& lf = const_leaves_.at(leaf_reads[j]);
        tmp.add(kConstant, {}, {leaf_reads[j]}, lf.attrs,
                std::optional<mx::array>(lf.value), drops[j], {},
                static_cast<int64_t>(lf.value.nbytes()), {}, nullptr, {});
      }
      for (size_t j = 0; j < order.size(); j++) {
        const Pending& e = entries_[order[j]];
        tmp.add(e.op, e.ins, e.outs, e.attrs, e.payload, drops[nl + j], {},
                e.bytes, e.fattrs, nullptr, {}, e.regrid);
      }
      std::vector<int> evaluated = proots;
      evaluated.insert(evaluated.end(), small.begin(), small.end());
      tmp.set_outputs(evaluated, {});
      vals = tmp.run({});
      mx::eval(vals);
      if (vals.size() > proots.size()) {
        small_vals.assign(vals.begin() + static_cast<std::ptrdiff_t>(proots.size()),
                          vals.end());
        vals.erase(vals.begin() + static_cast<std::ptrdiff_t>(proots.size()),
                   vals.end());
      }
    } catch (const std::exception& ex) {
      // The lowering goes on, and its next eval -- or the first execute's,
      // on this thread's stream -- would append to the command buffer this
      // one left open: committed first, with `vals` (the graph it encoded)
      // still held (program.h `retire_after_throw`).  Under the submission
      // lock: CompileAndLoad holds it around the lowering, and the commit
      // takes it again (recursively) for any caller that does not.
      retire_after_throw("a constant fold", /*lock=*/true);
      if (kDebug)
        std::fprintf(stderr,
                     "[metaljax-native] fold: evaluation failed (%s); keeping "
                     "the literal tape\n",
                     ex.what());
      return !leaf_reads.empty();
    }
    // The scalar-inlining guard: mx::compile inlines a size-1 leaf into
    // fused kernel source as a %.7g literal, which loses a ULP of any f32
    // that does not round-trip through 7 digits, and must not bake a -0.0
    // of any float width (`RoundTripsAsLiteral` says why; `LiteralSafe`
    // reads any width).  Rank-0 takes LowerConstant's one-element-buffer
    // form below; a size-1 payload of
    // HIGHER rank has no such form (MLX inlines any size-1 primitive-less
    // input, whatever its rank, and a reshape to its own shape is a no-op).
    // Complex is skipped on the same caution.  At METALJAX_FOLD_HOISTED=0
    // one such payload aborts the frame's fold (the 0.12.0 rule); otherwise
    // the entry is DEMOTED -- kept on the tape, computing from its inputs as
    // the literal tape does, its const inputs the new boundary -- and the
    // rest is evaluated again.
    std::vector<int> offenders;
    for (size_t i = 0; i < vals.size() && i < proots.size(); i++) {
      const mx::array& v = vals[i];
      if (v.size() != 1) continue;
      const bool cplx = v.dtype() == mx::complex64;
      if (!cplx && !(v.ndim() >= 1 && !LiteralSafe(v))) continue;
      if (!kFoldHoisted) {
        if (kDebug)
          std::fprintf(stderr,
                       cplx ? "[metaljax-native] fold: size-1 complex "
                              "payload; keeping the literal tape\n"
                            : "[metaljax-native] fold: a size-1 payload is "
                              "not literal-safe; keeping the literal "
                              "tape\n");
        return !leaf_reads.empty();
      }
      offenders.push_back(proots[i]);
    }
    // The capture-alias rule: a root whose evaluated array IS a hoisted
    // leaf's array -- an identity op over the capture (MLX's astype to the
    // same dtype, a same-shape reshape or broadcast return their operand;
    // jnp.clip / jnp.where with a Python scalar spell a `convert` of the
    // scalar to its own type) -- is not a payload: the entry stays on the
    // tape reading the leaf.  As a payload it would be the very mx::array
    // the enclosing frame hands this region as a capture, so a compiled body
    // or chunk, whose inputs are the carries AND the captures, would meet
    // its own input as a constant inside the trace and MLX refuses the
    // whole trace ("Attempting to compile a function with uncaptured inputs
    // is not allowed", mlx/compile.cpp compile_dfs): the chunk fell back to
    // single steps and the body to eager.  Kept, the identity costs nothing
    // (no kernel) and the fold keeps everything computed FROM the leaf.  A
    // payload that merely shares a leaf's buffer (an evaluated, detached
    // view such as the [1] reshape of a rank-0 leaf) is a different array
    // and stays a payload: MLX's check is by array id, and the buffer is a
    // constant's either way.
    std::vector<int> aliased;
    if (leaves && !leaf_reads.empty()) {
      absl::flat_hash_set<std::uintptr_t> leaf_ids;
      for (int s : leaf_reads) leaf_ids.insert(const_leaves_.at(s).value.id());
      for (size_t i = 0; i < vals.size() && i < proots.size(); i++)
        if (leaf_ids.contains(vals[i].id())) aliased.push_back(proots[i]);
    }
    if (offenders.empty() && aliased.empty()) break;
    if (!aliased.empty()) {
      for (int s : aliased) {
        const int d = def[s];
        if (d < 0 || cls[d] != 2) continue;
        cls[d] = 1;
        total -= entries_[d].bytes;
        for (int in : entries_[d].ins) consider(in);
      }
      if (kDebug)
        std::fprintf(stderr,
                     "[metaljax-native] fold: kept %zu payload(s) that would "
                     "be a hoisted leaf itself on the tape (an identity op "
                     "over a capture)\n",
                     aliased.size());
      if (offenders.empty() && work.empty()) {
        // Nothing new to evaluate: this round's other roots stand.
        absl::flat_hash_set<int> gone(aliased.begin(), aliased.end());
        std::vector<int> pr;
        std::vector<mx::array> vs;
        for (size_t i = 0; i < proots.size() && i < vals.size(); i++) {
          if (gone.contains(proots[i])) continue;
          pr.push_back(proots[i]);
          vs.push_back(vals[i]);
        }
        proots = std::move(pr);
        vals = std::move(vs);
        any = false;
        for (size_t i = 0; i < n; i++) any = any || (centry[i] && cls[i] == 2);
        if (!any) return false;
        // The leaves the REMAINING roots read: a leaf only the dropped
        // identities read is not one this fold went through, and the
        // narration, `leaf_folded_` (and from it the body's
        // `leaf_const_outputs` anchors) describe only folds that did.
        {
          std::vector<char> seen(n, 0);
          std::vector<char> lseen(nslots_, 0);
          std::vector<int> st;
          for (int s : proots)
            if (def[s] >= 0 && !seen[def[s]]) {
              seen[def[s]] = 1;
              st.push_back(def[s]);
            }
          std::vector<int> kept_leaves;
          while (!st.empty()) {
            const int d = st.back();
            st.pop_back();
            for (int s : entries_[d].ins) {
              const int q = def[s];
              if (q >= 0) {
                if (!seen[q]) {
                  seen[q] = 1;
                  st.push_back(q);
                }
              } else if (s >= 0 && s < nslots_ && !lseen[s] &&
                         const_leaves_.contains(s)) {
                lseen[s] = 1;
                kept_leaves.push_back(s);
              }
            }
          }
          std::sort(kept_leaves.begin(), kept_leaves.end());
          leaf_reads = std::move(kept_leaves);
        }
        break;
      }
    }
    if (round + 1 >= kMaxFoldRounds) {
      if (kDebug)
        std::fprintf(stderr,
                     "[metaljax-native] fold: payloads still rejected after "
                     "%d rounds (size-1 or capture-alias); keeping the "
                     "literal tape\n",
                     kMaxFoldRounds);
      return !leaf_reads.empty();
    }
    // Demote each offender with its whole backward size-1 CONE: walking
    // back through its inputs, every fold entry whose single result is a
    // size-1 float (f32 / f16 / bf16) of rank >= 1 or a size-1 complex64
    // (the widths `LiteralSafe` can refuse; read off the round's
    // evaluated values: the roots and the cone probe) is kept on the tape
    // too; the walk stops at anything else, which is `consider()`ed -- the
    // cone's other const inputs are the new boundary.  Keeping a size-1
    // entry that would have round-tripped is still correct (the literal
    // tape computes it), and a big payload that reads a demoted entry still
    // evaluates it (`reach` ignores cls).
    absl::flat_hash_map<int, const mx::array*> known;
    for (size_t i = 0; i < vals.size() && i < proots.size(); i++)
      known.emplace(proots[i], &vals[i]);
    for (size_t i = 0; i < small_vals.size() && i < small.size(); i++)
      known.emplace(small[i], &small_vals[i]);
    auto guarded_size1 = [&](int s) {
      auto it = known.find(s);
      if (it == known.end()) return false;
      const mx::array& v = *it->second;
      return v.size() == 1 &&
             (v.dtype() == mx::complex64 ||
              ((v.dtype() == mx::float32 || v.dtype() == mx::float16 ||
                v.dtype() == mx::bfloat16) &&
               v.ndim() >= 1));
    };
    int64_t demoted = 0;
    std::vector<int> cone;
    for (int s : offenders)
      if (def[s] >= 0) cone.push_back(def[s]);
    while (!cone.empty()) {
      const int d = cone.back();
      cone.pop_back();
      if (cls[d] == 1) continue;
      if (cls[d] == 2) total -= entries_[d].bytes;
      cls[d] = 1;
      demoted++;
      for (int in : entries_[d].ins) {
        const int p = in >= 0 && in < nslots_ ? def[in] : -1;
        if (p >= 0 && centry[p] && cls[p] != 1 &&
            entries_[p].op != kConstant && entries_[p].outs.size() == 1 &&
            guarded_size1(in))
          cone.push_back(p);
        else
          consider(in);
      }
    }
    if (kDebug && demoted > 0)
      std::fprintf(stderr,
                   "[metaljax-native] fold: kept %lld size-1 payload(s) the "
                   "literal rule rejects on the tape; evaluating the rest "
                   "again\n",
                   static_cast<long long>(demoted));
    classify();
    any = false;
    for (size_t i = 0; i < n; i++) any = any || (centry[i] && cls[i] == 2);
    if (!any) return false;
  }
  absl::flat_hash_map<int, mx::array> payload;
  for (size_t i = 0; i < proots.size() && i < vals.size(); i++)
    payload.emplace(proots[i], vals[i]);
  // The payloads' readers: the entries that stay on the tape, and the
  // block's outputs (a reader outside this frame).  The uniform rule below
  // asks `reads_lazily` of them.
  std::vector<std::vector<int>> tape_readers;
  std::vector<char> sinks;
  if (kFoldHoisted) {
    tape_readers.resize(nslots_);
    sinks.assign(nslots_, 0);
    for (size_t i = 0; i < n; i++) {
      if (centry[i] && cls[i] != 1) continue;
      for (int s : entries_[i].ins)
        if (s >= 0 && s < nslots_)
          tape_readers[s].push_back(static_cast<int>(i));
    }
    for (int s : outputs)
      if (s >= 0 && s < nslots_) sinks[s] = 1;
  }
  // Decided before any entry moves: `reads_lazily` reads `entries_`.
  absl::flat_hash_map<int, bool> lazy_payload;
  if (kFoldHoisted)
    for (const auto& kv : payload)
      lazy_payload.emplace(kv.first,
                           reads_lazily(kv.first, tape_readers, &sinks));
  std::vector<Pending> out;
  out.reserve(n);
  int64_t dropped = 0, made = 0, viewed = 0, viewed_bytes = 0;
  int64_t dense_uniform = 0, dense_uniform_bytes = 0;
  for (size_t i = 0; i < n; i++) {
    Pending& e = entries_[i];
    if (!centry[i] || cls[i] == 1) {
      out.push_back(std::move(e));
      continue;
    }
    dropped++;
    for (int o : e.outs) {
      auto it = payload.find(o);
      if (it == payload.end()) continue;
      mx::array v = it->second;
      std::vector<int64_t> attrs;
      // The uniform rule: a payload whose elements are all bitwise equal
      // (an elementwise expression over splats, a sum of squares of
      // zeros) is the value LowerConstant gives a splat -- one element
      // broadcast to the shape -- so it is stored that way, not held
      // materialized for the executable's lifetime.  Decided on the
      // computed bits, not on the ops: bitwise the same array, whatever
      // produced it.  The element is COPIED into a buffer of its own (a
      // slice would keep the materialized result alive), and the view
      // settled at once, like the rank-0 form below.  Size-1 payloads stay
      // with the literal rule.  Two layouts are read: a dense row-major
      // result (checked element by element), and a result MLX already
      // holds as ONE element (`data_size() == 1`: a binary op over two
      // broadcast views keeps their zero strides) -- uniform by
      // construction, rebuilt the same way so the payload owns its element.
      // Anything else (a strided view) is stored as it is.
      // Only where every reader is lazy (`reads_lazily`: elementwise ops
      // and pure views on the tape, no block output): a matmul, reduce or
      // sort copies a zero-stride operand to a dense buffer on EVERY call
      // (a uniform [2048, 2048] weight read by a dot: 1.5x the step time
      // and +0.6 GB of transients against the dense payload).  A uniform
      // payload with such a reader is held DENSE -- materialized if MLX
      // computed it as one element -- as before this rule.
      if (kFoldHoisted && v.size() > 1 &&
          (v.flags().row_contiguous || v.data_size() == 1)) {
        const size_t item = v.itemsize();
        const size_t nb = v.data_size() * item;
        const char* p = v.data<char>();
        if (item > 0 && (v.data_size() == 1 || nb == v.size() * item) &&
            std::memcmp(p, p + item, nb - item) == 0) {
          auto lz = lazy_payload.find(o);
          if (lz != lazy_payload.end() && lz->second) {
            mx::array one =
                OwnedArray(p, item, mx::Shape(v.ndim(), 1), v.dtype());
            v = mx::broadcast_to(one, v.shape());
            mx::eval(v);
            viewed++;
            viewed_bytes += static_cast<int64_t>(v.nbytes());
          } else {
            if (!v.flags().row_contiguous) {
              v = mx::contiguous(v);
              mx::eval(v);
            }
            dense_uniform++;
            dense_uniform_bytes += static_cast<int64_t>(v.nbytes());
          }
        }
      }
      if (v.ndim() == 0 && !LiteralSafe(v)) {
        // The rank-0 literal rule, exactly as LowerConstant applies it.
        // Settled immediately: the reshape node would otherwise carry this
        // thread's stream onto the tape.
        v = mx::reshape(v, mx::Shape{1});
        mx::eval(v);
        attrs.push_back(1);
      }
      const int64_t bytes = static_cast<int64_t>(v.nbytes());
      out.push_back(Pending{kConstant,
                            {},
                            {o},
                            std::move(attrs),
                            {},
                            std::optional<mx::array>(std::move(v)),
                            bytes});
      const_view_.insert(o);
      made++;
    }
  }
  entries_ = std::move(out);
  // Re-propagate the constant-view taint through the surviving view chain:
  // the output-copy rule (XLA's no-alias contract) reads it after Finish.
  for (const Pending& e : entries_) {
    if (e.outs.size() != 1 || !ViewOpcode(e.op)) continue;
    for (int s : e.ins) {
      if (const_view_.count(s)) {
        const_view_.insert(e.outs[0]);
        break;
      }
    }
  }
  // The MB is what the payloads hold materialized: a uniform payload's view
  // holds one element.
  if (kDebug)
    std::fprintf(stderr,
                 "[metaljax-native] fold: %lld const entries -> %lld payloads "
                 "(%.1f MB)\n",
                 static_cast<long long>(dropped), static_cast<long long>(made),
                 static_cast<double>(std::max<int64_t>(total - viewed_bytes,
                                                       0)) /
                     (1 << 20));
  if (kDebug && viewed > 0)
    std::fprintf(stderr,
                 "[metaljax-native] fold: %lld uniform payload(s) stored as "
                 "views (%.1f MB not materialized)\n",
                 static_cast<long long>(viewed),
                 static_cast<double>(viewed_bytes) / (1 << 20));
  if (kDebug && dense_uniform > 0)
    std::fprintf(stderr,
                 "[metaljax-native] fold: %lld uniform payload(s) held dense "
                 "for a reader that is not lazy (%.1f MB)\n",
                 static_cast<long long>(dense_uniform),
                 static_cast<double>(dense_uniform_bytes) / (1 << 20));
  if (!leaf_reads.empty()) leaf_folded_ = made > 0;
  if (kDebug && !leaf_reads.empty())
    std::fprintf(stderr,
                 "[metaljax-native] fold: read %lld hoisted constant "
                 "capture(s) as leaves (evaluation peak %.1f MB)\n",
                 static_cast<long long>(leaf_reads.size()),
                 static_cast<double>(eval_peak) / (1 << 20));
  return false;
}

// P30: drop pure entries nothing reads -- what CSE and folding leave behind
// (a merged table's splat feeders), and any dead code jax shipped.
void Lowering::DcePass(const std::vector<int>& outputs) {
  if ((!kCsePass && !kFoldPass) || entries_.empty()) return;
  absl::flat_hash_set<int> live(outputs.begin(), outputs.end());
  std::vector<char> keep(entries_.size(), 0);
  int64_t dropped = 0;
  for (size_t i = entries_.size(); i-- > 0;) {
    const Pending& e = entries_[i];
    bool used = e.host || e.msl || !e.regions.empty() || !PurePassOp(e.op);
    if (!used)
      for (int o : e.outs) used = used || live.count(o) > 0;
    if (!used) {
      dropped++;
      continue;
    }
    keep[i] = 1;
    for (int s : e.ins) live.insert(s);
  }
  if (dropped == 0) return;
  std::vector<Pending> kept;
  kept.reserve(entries_.size() - dropped);
  for (size_t i = 0; i < entries_.size(); i++)
    if (keep[i]) kept.push_back(std::move(entries_[i]));
  entries_ = std::move(kept);
  if (kDebug)
    std::fprintf(stderr, "[metaljax-native] dce: dropped %lld dead entries\n",
                 static_cast<long long>(dropped));
}

absl::StatusOr<Lowering::Built> Lowering::Finish(
    int nargs, const std::vector<int>& outputs) {
  // Settle every lazy payload to a LEAF in one eval (see the field comment:
  // the %.7g scalar-inlining rule and the thread-bound stream both demand
  // it).  Ahead of the passes, whose temp programs read these payloads.
  if (!pending_payload_evals_.empty()) {
    mx::eval(pending_payload_evals_);
    pending_payload_evals_.clear();
  }

  if (kDebug && plan_ops_ > 0)
    std::fprintf(stderr,
                 "[metaljax-native] ds plan: %lld dynamic slice/update op(s), "
                 "%lld start axes resolved away\n",
                 static_cast<long long>(plan_ops_),
                 static_cast<long long>(plan_axes_dropped_));

  // P30: the tape post-passes, ahead of liveness (each rewrites entries_ and
  // the output slots; drops are derived from what survives).
  std::vector<int> outs = outputs;
  CsePass(outs);
  FoldConstants(outs);
  DcePass(outs);

  // T2: the traced op count of what SURVIVED the passes -- one per entry,
  // plus what a region-carrying entry unrolls to (`Pending::trace_cost`).
  // This is the tape-side twin of `BlockCost`, and `GateCost` takes the
  // smaller of the two.
  tape_cost_ = 0;
  for (const Pending& e : entries_) tape_cost_ += 1 + e.trace_cost;

  // Per-op drop lists: the slots whose last use is that op (tape.py
  // `_liveness`).  Straight-line, so this is "highest index that reads it";
  // a result nothing reads is let go at the op that produced it, and an
  // output is never dropped.
  absl::flat_hash_map<int, size_t> last;
  for (size_t i = 0; i < entries_.size(); i++)
    for (int s : entries_[i].ins) last[s] = i;
  for (size_t i = 0; i < entries_.size(); i++)
    for (int s : entries_[i].outs) last.emplace(s, i);
  for (int s : outs) last.erase(s);
  std::vector<std::vector<int>> drops(entries_.size());
  for (const auto& kv : last) drops[kv.second].push_back(kv.first);

  Built built;
  built.program = std::make_shared<Program>(nslots_, nargs);
  for (size_t i = 0; i < entries_.size(); i++) {
    Pending& e = entries_[i];
    if (kDumpTape) {
      built.dump.entries.push_back(DumpNode::Entry{
          e.op, e.ins, e.outs, e.attrs, e.payload.has_value(),
          e.region_dumps});
    }
    built.program->add(e.op, e.ins, e.outs, e.attrs, e.payload, drops[i],
                       e.regions, e.bytes, e.fattrs, e.msl, e.host,
                       e.regrid);
  }
  // A region Program never needs output copies: its results are a loop's
  // carries or a branch's values, which stay inside this engine.  Only a
  // whole program's outputs cross to a caller, and `Run` sets those.
  built.program->set_outputs(outs, {});
  built.outputs = outs;
  built.dump.outputs = outs;
  built.dump.slots = nslots_;
  if (leaf_folded_) {
    // The arguments are slots [0, nargs) (`LowerBlock` binds them first).
    std::vector<char> derived(nslots_, 0);
    for (int s = 0; s < nargs && s < nslots_; s++) derived[s] = 1;
    for (const Pending& e : entries_) {
      bool d = false;
      for (int s : e.ins) d = d || derived[s] != 0;
      if (d)
        for (int o : e.outs) derived[o] = 1;
    }
    for (size_t i = 0; i < outs.size(); i++)
      if (!derived[outs[i]])
        built.leaf_const_outputs.push_back(static_cast<int>(i));
  }
  return built;
}

absl::StatusOr<Lowering::Built> Lowering::LowerBlock(
    mlir::Block& block, const std::vector<mlir::Value>& captures, int npacks) {
  // The block's own arguments first, then the captures: that order is what
  // the executor feeds a region (native/control.cc builds `carry... caps...`),
  // so it is part of the encoding.
  for (mlir::BlockArgument arg : block.getArguments()) {
    RETURN_IF_ERROR(CheckValue(arg));
    const int s = Bind(arg);
    arg_alias_[s] = {s};
  }
  for (size_t i = 0; i < captures.size(); i++) {
    mlir::Value cap = captures[i];
    RETURN_IF_ERROR(CheckValue(cap));
    const int s = Bind(cap);
    arg_alias_[s] = {s};
    if (i < capture_leaves_.size() && capture_leaves_[i].has_value())
      const_leaves_.emplace(s, *capture_leaves_[i]);
  }
  capture_leaves_.clear();
  // ...and the packed weights last: arguments of the Program with no SSA
  // value behind them (tape.py `lower_block`'s `npacks`).
  for (int i = 0; i < npacks; i++) {
    const int s = nslots_++;
    arg_alias_[s] = {s};
    pack_slots_.push_back(s);
  }

  // The KV in-place rewrite: a while body that rebuilds a stacked cache
  // carry from slices of it becomes a chain of window writes on the carry
  // (kv::Analyze; the emits are KvLowerSite / KvMaterialize below).
  if (kKvInplace && region_) {
    kv_ = kv::Analyze(block);
    if (kv_) {
      kv_group_slot_.assign(kv_->groups.size(), -1);
      for (const kv::Carry& c : kv_->carries) {
        const int s = slots_.find(c.x)->second;
        kv_chain_.push_back(s);
        kv_reader_mark_.push_back(0);
        kv_view_slots_.insert(s);
      }
    }
  }

  std::vector<mlir::Value> returned;
  bool terminated = false;
  for (mlir::Operation& op : block) {
    if (mlir::isa<mlir::func::ReturnOp>(op) ||
        mlir::isa<mlir::stablehlo::ReturnOp>(op)) {
      returned.assign(op.getOperands().begin(), op.getOperands().end());
      terminated = true;
      break;
    }
    RETURN_IF_ERROR(LowerOp(&op));
  }
  if (!terminated) return Decline("a block without a terminator");

  std::vector<int> outputs;
  for (mlir::Value v : returned) {
    RETURN_IF_ERROR(CheckValue(v));
    ASSIGN_OR_RETURN(int s, Slot(v));
    outputs.push_back(s);
  }
  ASSIGN_OR_RETURN(Built built,
                   Finish(static_cast<int>(block.getNumArguments() +
                                           captures.size()) + npacks,
                          outputs));
  built.returned = std::move(returned);
  // T2: publish this block's post-pass tape cost for the gates (`GateCost`).
  // A callee block inlined at two call sites lowers the same way twice, so
  // the later write repeats the earlier value.
  ctx_->tape_cost[&block] = tape_cost_;
  return built;
}

absl::StatusOr<std::shared_ptr<Program>> Lowering::LowerCone(
    mlir::Block& main, const std::vector<mlir::Value>& roots,
    const std::vector<mlir::Value>& bound) {
  for (mlir::BlockArgument arg : main.getArguments()) {
    RETURN_IF_ERROR(CheckValue(arg));
    const int s = Bind(arg);
    arg_alias_[s] = {s};
  }
  // ...and the values the caller pins, as arguments of their own: the walk
  // stops at anything that already has a slot.
  for (mlir::Value v : bound) {
    RETURN_IF_ERROR(CheckValue(v));
    const int s = Bind(v);
    arg_alias_[s] = {s};
  }
  // A post-order walk: an operand is lowered before the op that reads it, and
  // a block argument that is a loop-invariant carry aliases the value the
  // loop was handed.
  llvm::DenseSet<mlir::Value> done;
  std::vector<std::pair<mlir::Value, bool>> stack;
  for (auto it = roots.rbegin(); it != roots.rend(); ++it)
    stack.emplace_back(*it, false);
  while (!stack.empty()) {
    auto [v, expanded] = stack.back();
    stack.pop_back();
    if (slots_.contains(v) || done.contains(v)) continue;
    if (mlir::isa<mlir::BlockArgument>(v)) {
      mlir::Value outer = HoistInvariant(v);
      if (outer == v)
        return Decline("a prologue value that is an inner block argument");
      if (!slots_.contains(outer)) {
        stack.emplace_back(v, false);
        stack.emplace_back(outer, false);
        continue;
      }
      ASSIGN_OR_RETURN(int s, Slot(outer));
      Alias(v, s);
      continue;
    }
    mlir::Operation* op = v.getDefiningOp();
    if (op == nullptr) return Decline("a prologue value with no definition");
    if (!expanded) {
      stack.emplace_back(v, true);
      for (mlir::Value x : op->getOperands()) stack.emplace_back(x, false);
      continue;
    }
    RETURN_IF_ERROR(LowerOp(op));
    for (mlir::Value r : op->getResults()) done.insert(r);
  }
  std::vector<int> outputs;
  for (mlir::Value v : roots) {
    ASSIGN_OR_RETURN(int s, Slot(v));
    outputs.push_back(s);
  }
  ASSIGN_OR_RETURN(Built built,
                   Finish(static_cast<int>(main.getNumArguments() +
                                           bound.size()),
                          outputs));
  // A prologue's results are read straight back by the packer, which never
  // hands them to a caller: no output copy rule applies, and the one thing
  // that could break is an output that IS an argument -- the packer only
  // reads them, so an alias is fine.
  return built.program;
}

absl::StatusOr<std::shared_ptr<Program>> Lowering::LowerConeBlocked(
    mlir::Block& main, const std::vector<mlir::Value>& roots,
    const llvm::DenseSet<mlir::Value>& blocked, int64_t c) {
  if (c <= 0) return Decline("a row block of no rows");
  row_blocked_ = &blocked;
  row_c_ = c;
  absl::StatusOr<std::shared_ptr<Program>> out = LowerCone(main, roots, {});
  row_blocked_ = nullptr;
  row_c_ = 0;
  return out;
}

absl::StatusOr<LoweredProgram> Lowering::Run(mlir::func::FuncOp fn) {
  if (fn.getBody().getBlocks().size() != 1)
    return Decline("a main function with several blocks");
  mlir::Block& block = fn.getBody().front();

  // What PJRT calls one boundary value.  A TOKEN parameter or result is the
  // empty bool array of `kTokenShape`: that is the buffer jax's runtime hands
  // in for an ordered effect and the one it expects back.
  auto spec_of = [&](mlir::Value v) -> absl::StatusOr<ValueSpec> {
    ASSIGN_OR_RETURN(std::vector<int64_t> dims, Dims(v));
    if (IsToken(v))
      return ValueSpec{xla::TOKEN, std::move(dims), mx::bool_};
    auto t = mlir::cast<mlir::RankedTensorType>(v.getType());
    return ValueSpec{*PrimitiveTypeOf(t.getElementType()), std::move(dims),
                     *MxDtypeOf(t.getElementType())};
  };

  LoweredProgram lowered;
  // Donation is declared on the argument, in the two spellings jax emits
  // (`mlir._set_up_aliases`): an aliased output, or a plain donor -- read as
  // XLA's exporter reads them (mlir_hlo_to_hlo.cc: an integer
  // `tf.aliasing_output`, a boolean `jax.buffer_donor`).  Which of them an
  // execute CONSUMES is decided below, once the results are known
  // (`DecideDonations`).
  std::vector<std::pair<int, int64_t>> aliased;   // (parameter, its output)
  std::vector<int> donors;
  for (mlir::BlockArgument arg : block.getArguments()) {
    RETURN_IF_ERROR(CheckValue(arg));
    ASSIGN_OR_RETURN(ValueSpec spec, spec_of(arg));
    lowered.parameters.push_back(std::move(spec));
    const unsigned i = arg.getArgNumber();
    if (auto out =
            fn.getArgAttrOfType<mlir::IntegerAttr>(i, "tf.aliasing_output")) {
      aliased.emplace_back(static_cast<int>(i), out.getInt());
    } else if (fn.getArgAttrOfType<mlir::BoolAttr>(i, "jax.buffer_donor")) {
      donors.push_back(static_cast<int>(i));
    }
    // A parameter's layout: what the caller asked for, and row-major for
    // "auto" (XLA:CPU's choice for an unconstrained parameter too).
    if (!IsToken(arg)) {
      ASSIGN_OR_RETURN(
          LayoutRequest request,
          ReadLayoutMode(fn.getArgAttr(i, "mhlo.layout_mode"),
                         lowered.parameters.back().dims.size(), "parameter"));
      lowered.parameters.back().layout = std::move(request.layout);
    }
    ASSIGN_OR_RETURN(lowered.parameters.back().host_memory,
                     ReadMemoryKind(fn.getArgAttr(i, "mhlo.memory_kind"),
                                    "parameter"));
  }

  const int npacks =
      ctx_->plan == nullptr ? 0 : static_cast<int>(ctx_->plan->packs.size());
  ASSIGN_OR_RETURN(Built built, LowerBlock(block, {}, npacks));
  // A result's layout: what the caller asked for, or for "auto" the one its
  // producer leaves it in (`AutoResultOrders`: a LayoutConstraint, a
  // transpose-as-bitcast, ...), as XLA:CPU decides it.  `v` is the return
  // op's own operand, where the producer chain starts.  XLA:CPU has one more
  // rule, followed here: once ANY result is "auto", the results that asked
  // for nothing ("default", which is also how jax spells a row-major
  // request) are chosen the same way -- its result layout is then only
  // partly set, and layout assignment picks the rest (cpu_client.cc via
  // LayoutModesToXla; measured: logs/jax0120/layouts/round3/autoprobe/
  // set_mix.py against XLA:CPU).
  std::vector<LayoutRequest> requests(built.returned.size());
  bool any_auto = false;
  for (size_t r = 0; r < built.returned.size(); r++) {
    mlir::Value v = built.returned[r];
    if (IsToken(v)) continue;
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    ASSIGN_OR_RETURN(requests[r],
                     ReadLayoutMode(fn.getResultAttr(r, "mhlo.layout_mode"),
                                    t ? t.getRank() : 0, "result"));
    any_auto = any_auto || requests[r].automatic;
  }
  std::optional<AutoResultOrders> auto_orders;
  for (mlir::Value v : built.returned) {
    ASSIGN_OR_RETURN(ValueSpec spec, spec_of(v));
    const size_t r = lowered.results.size();
    if (!IsToken(v)) {
      LayoutRequest& request = requests[r];
      spec.layout = std::move(request.layout);
      if (request.automatic || (any_auto && !request.user)) {
        if (!auto_orders.has_value())
          auto_orders.emplace(ctx_->module, block, lowered.parameters,
                              built.returned);
        std::vector<int64_t> order = auto_orders->Of(v);
        if (absl::MakeConstSpan(order) !=
            absl::MakeConstSpan(RowMajorOrder(spec.dims.size())))
          spec.layout = xla::LayoutUtil::MakeLayout(order);
      }
    }
    ASSIGN_OR_RETURN(
        spec.host_memory,
        ReadMemoryKind(fn.getResultAttr(r, "mhlo.memory_kind"), "result"));
    lowered.results.push_back(std::move(spec));
  }
  DecideDonations(aliased, donors, &lowered);

  // Which outputs may not be handed out as they stand: one that may BE an
  // argument's array, or one that reads a constant the Program holds for the
  // life of the executable.  Either would alias across calls, and XLA's
  // contract wants a fresh buffer (jax asserts it through
  // unsafe_buffer_pointer, and a consumer that DONATES such an output would
  // clobber a constant for every later call).
  //
  // Stricter than src/metaljax/tape.py's rule in one place, deliberately: it
  // exempts an output that syntactically names a block argument, because
  // engine.execute copies those on the way out whatever engine ran.  There is
  // no engine.execute here, so this plugin copies them itself.
  //
  // DONATION is the exemption, and it is the Python engine's too (`_dealias`
  // skips an output whose input was donated: the caller has promised not to
  // touch that buffer again, which is precisely what licenses the alias) --
  // a CONSUMED donation (`donated_parameters`): a donor XLA keeps is a live
  // argument, and an output that may be it is copied like any other.
  // Without it a training step pays a copy of every frozen parameter it
  // threads through -- measured on the LoRA row: 1,952 of 2,256 outputs
  // copied, ~10 GB per step, against 2,255 donated arguments.  The promise is
  // retractable per call (`non_donatable_input_indices`), so the exempted
  // outputs travel with the arguments they alias and `RunOnce` copies the
  // ones a call takes back.  Two outputs that end up the same array are still
  // separated by `Program::run`'s duplicate pass, which is dynamic.
  const absl::flat_hash_set<int> donated_args(
      lowered.donated_parameters.begin(), lowered.donated_parameters.end());
  std::vector<int> copies;
  for (size_t j = 0; j < built.outputs.size(); j++) {
    if (const_view_.count(built.outputs[j])) {
      copies.push_back(static_cast<int>(j));
      continue;
    }
    auto alias = arg_alias_.find(built.outputs[j]);
    if (alias == arg_alias_.end()) continue;
    std::vector<int> args(alias->second.begin(), alias->second.end());
    std::sort(args.begin(), args.end());
    bool all_donated = !args.empty();
    for (int a : args)
      if (!donated_args.contains(a)) { all_donated = false; break; }
    if (all_donated) {
      if (args.size() == 1) {
        lowered.output_donor.resize(built.outputs.size(), -1);
        lowered.output_donor[j] = args[0];
      }
      lowered.donated_output_aliases.emplace_back(static_cast<int>(j),
                                                  std::move(args));
    } else {
      copies.push_back(static_cast<int>(j));
    }
  }
  lowered.num_copies = static_cast<int64_t>(copies.size());
  built.program->set_outputs(built.outputs, copies);

  // Whether the WHOLE tape traces through mx::compile (Stage 1 engine.py
  // `MetalExecutable.runner`, P5).  Two independent budgets: `cost` bounds how
  // many ops one trace may hold, and so the Metal live-buffer count; the byte
  // gate bounds how much those buffers HOLD, which op count says nothing about
  // -- a jitted parameter init is 365 ops and 15 GB of traffic.  Over either,
  // the program runs op by op, where last-use pruning and the byte-denominated
  // eager flush bound it and the compiled path does not.
  //
  // T2: the op budget is asked on `GateCost` -- the smaller of the MLIR
  // walk and this frame's post-pass tape (`tape_cost_`, which `LowerBlock`
  // above just published).  The LoRA E2B train step is the motivating row:
  // cost 27,308 on the IR, 16,094 entries on the tape that runs.
  const int64_t cost = BlockCost(*ctx_, block);
  const int64_t tape = tape_cost_;
  const int64_t gate_cost = GateCost(*ctx_, block, cost);
  const bool pure = BlockIsPure(*ctx_, block);
  const bool compile_main =
      kCompileEnabled && pure && gate_cost <= kTraceBudget &&
      BytesOk(*ctx_, block, 1, "main", /*whole=*/true);
  lowered.compiled = compile_main;
  if (compile_main) {
    // A main block has no captures, so `free` is empty: an output with no data
    // path from an ARGUMENT is what MLX would bake by value.
    std::vector<int> anchors = UnderivedOutputs(block, {});
    if (kDumpTape) {
      built.dump.compile = true;
      built.dump.anchors = anchors;
      built.dump.max_repeat = 1;
    }
    built.program->set_compile(true, std::move(anchors), /*max_repeat=*/1);
  }
  if (kDebug) {
    std::fprintf(stderr,
                 "[metaljax-native] main: pure=%d cost=%lld tape=%lld "
                 "bytes=%.1fMB compile=%d\n",
                 static_cast<int>(pure), static_cast<long long>(cost),
                 static_cast<long long>(tape),
                 static_cast<double>(ProgramBytes(*ctx_, block)) /
                     static_cast<double>(1 << 20),
                 static_cast<int>(compile_main));
  }
  if (kDumpTape) {
    built.dump.copies = copies;
    std::string text;
    RenderDump(built.dump, "", &text);
    std::fputs(text.c_str(), stderr);
    std::fflush(stderr);
  }
  lowered.num_entries = static_cast<int64_t>(entries_.size());
  lowered.program = std::move(built.program);
  return lowered;
}

// --------------------------------------------------------------------------
// the recognizers' two-phase entry (P17)
// --------------------------------------------------------------------------

// Which argument positions the caller may reuse: a quantized weight among
// them cannot be packed once and kept.
absl::flat_hash_set<int> DonatedArgs(mlir::func::FuncOp fn) {
  absl::flat_hash_set<int> out;
  for (unsigned i = 0; i < fn.getNumArguments(); i++) {
    if (fn.getArgAttr(i, "tf.aliasing_output") ||
        fn.getArgAttr(i, "jax.buffer_donor"))
      out.insert(static_cast<int>(i));
  }
  return out;
}

}  // namespace

xla::Shape ValueSpec::shape() const {
  if (type == xla::TOKEN) return xla::ShapeUtil::MakeTokenShape();
  xla::Shape shape = xla::ShapeUtil::MakeShape(type, dims);
  if (layout.has_value()) *shape.mutable_layout() = *layout;
  return shape;
}

int64_t ValueSpec::element_count() const {
  int64_t n = 1;
  for (int64_t d : dims) n *= d;
  return n;
}

namespace {

// What MLX threw out of a lowering, as a status.  The lowering allocates --
// every constant payload is a Metal buffer, and the constant fold and the
// payload settle evaluate -- so at Metal's live-buffer cap it fails with the
// allocator's refusal, which is the machine saying no (RESOURCE_EXHAUSTED,
// the no-panic contract's clean OOM, as an execute's is: metal_executable.cc
// RunOnce, metal_attempt.h `Attempted`), not a lowering bug (INTERNAL).
// `metal_client.cc CompileAndLoad` collects and retries once on it (on
// Metal's live-buffer limit).  The rule is the one every PJRT entry point
// maps by (metal_attempt.h `IsMachineRefusal`): a command queue or a shared
// event Metal would not make (the lowering's evals each make an event) is
// the machine saying no here too.  CompileAndLoad binds the
// thread before it lowers, so a lowering no longer makes a stream (and a
// queue) of its own; the shared rule keeps the two mappings from drifting
// apart.  Never a host callback's failure, whose text is the user's.
absl::Status LoweringFailure(const char* what, const std::exception& e) {
  const std::string msg = absl::StrCat("metaljax-native: ", what, ": ",
                                       e.what());
  if (!is_host_callback_error(e) && IsMachineRefusal(e))
    return absl::ResourceExhaustedError(msg);
  return absl::InternalError(msg);
}

}  // namespace

namespace {
thread_local int64_t t_lowerings = 0;
}  // namespace

int64_t LoweringsOnThisThread() { return t_lowerings; }

absl::StatusOr<LoweredProgram> LowerModule(mlir::ModuleOp module) {
  t_lowerings++;
  if (!module) return Decline("an empty module");
  if (kDumpModule) {
    std::string text;
    llvm::raw_string_ostream os(text);
    module.print(os);
    std::fputs("[module]\n", stderr);
    std::fputs(text.c_str(), stderr);
    std::fputs("\n[/module]\n", stderr);
    std::fflush(stderr);
  }
  mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main) {
    // jax always names it @main; anything else is a program shape this
    // plugin has never seen, so say so rather than guessing which to run.
    return Decline("a module with no @main function");
  }
  // A compare in an order no reader implements (WEAKORDER, or a type newer
  // than metal_compare.h) declines the module here, wherever it sits: several
  // readers interpret a compare without lowering it -- the arms of the sort,
  // reduce and select-and-scatter lowerings, msl_scan, the recognizers'
  // pattern matches, the counted-loop analysis -- and none of them may run
  // it as an IEEE compare by default.  `LowerModuleFused` only ever runs on a
  // module this accepted.
  std::string unsupported;
  module.walk([&](mlir::stablehlo::CompareOp cmp) {
    if (CompareOrderOf(cmp) != CompareOrder::kUnsupported)
      return mlir::WalkResult::advance();
    unsupported = CompareTypeSpelling(cmp);
    return mlir::WalkResult::interrupt();
  });
  if (!unsupported.empty()) return Decline(unsupported);
  LowerContext ctx{module};
  Lowering lowering(&ctx);
  try {
    return lowering.Run(main);
  } catch (const std::exception& e) {
    // With the lowering's arrays still held (`lowering`), what a failed eval
    // left encoded is committed before anything frees them (program.h
    // `retire_after_throw`) -- under the submission lock, which
    // CompileAndLoad already holds around the lowering (the retire takes it
    // again, recursively, for any caller that does not).
    retire_after_throw("a compile", /*lock=*/true);
    return LoweringFailure("lowering failed", e);
  }
}

absl::StatusOr<LoweredProgram> LowerModuleFused(
    mlir::ModuleOp module, const std::vector<mx::array>& args,
    bool proj_packs) {
  if (!module) return absl::NotFoundError("no module");
  if (!RecognizeEnabled()) return absl::NotFoundError("recognizers are off");
  mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.getBody().getBlocks().size() != 1)
    return absl::NotFoundError("no single-block @main");
  if (main.getBody().front().getNumArguments() != args.size())
    return absl::NotFoundError("argument count does not match @main");

  RewritePlan plan;
  try {
    // In the Python engine's order, and for its reason: the expert gather is
    // found on top of the quantized matmuls, taking over the dots whose
    // weights were packed there.
    AnalyzeQmm(main, DonatedArgs(main), &plan);
    AnalyzeMoe(main, &plan);
    // ...and the attentions, which claim nothing the other two did (the
    // three recognizers are disjoint by construction: sdpa drops any
    // candidate overlapping a quantized matmul).
    AnalyzeSdpa(main, &plan);
    // ...and the ragged-dot dispatches: they defer to every op the
    // other three claimed (metal_ragged.cc reads their match lists).
    AnalyzeRagged(main, &plan);
    // ...and the stacked-weight dots, deferring to all four.
    AnalyzeStackedDot(main, &plan);
    // ...and the projection packs (B6): sibling decode projections over one
    // activation, deferring to every dot-rooted recognizer above.  The
    // weights must be non-donated arguments, hence the donation set.  Left
    // out when the executable found their weights changing every call.
    if (proj_packs) {
      AnalyzeProjPack(main, DonatedArgs(main), &plan);
    } else if (kDebug) {
      std::fprintf(stderr, "[metaljax-native] proj: left out of this tape "
                           "(the weights changed too often to pack)\n");
      std::fflush(stderr);
    }
    // ...and the multi-span decode attentions: rooted at the combine
    // ADD, which no dot-rooted recognizer claims.
    AnalyzeMla(main, &plan);
    // ...and the gated-delta-net decode steps, BEFORE the norms: the two
    // `_l2norm`s inside the block are norms the fused kernel computes
    // itself, and whichever recognizer runs first owns them.
    AnalyzeGdn(main, &plan);
    // ...and the RMS norms, LAST among the fused kernels.
    AnalyzeNorm(main, &plan);
    // ...and the rotate-half rope applies, which read only what is left
    // (metal_rope.cc): a view rewrite, not a kernel, so it goes after every
    // recognizer that could have claimed an operand of one.
    AnalyzeRope(main, &plan);
    plan.rebuild();
  } catch (const std::exception& e) {
    // Analysis must never break a program (qmm.py `analyze`).
    return absl::NotFoundError(
        absl::StrCat("recognizer analysis failed: ", e.what()));
  }
  if (plan.empty()) return absl::NotFoundError("nothing recognized");

  // The operand subtrees, evaluated on these buffers.  Each call builds a
  // prologue tape of its own -- with the plan OFF, since what it has to
  // compute is exactly the chain the rewrite absorbs.
  mlir::Block& block = main.getBody().front();
  SubtreeEval eval =
      [&](const std::vector<mlir::Value>& roots,
          const std::vector<std::pair<mlir::Value, mx::array>>& bound)
      -> absl::StatusOr<std::vector<mx::array>> {
    LowerContext sub{module};
    Lowering cone(&sub);
    std::vector<mlir::Value> pinned;
    std::vector<mx::array> ins = args;
    for (const auto& [v, a] : bound) {
      pinned.push_back(v);
      ins.push_back(a);
    }
    ASSIGN_OR_RETURN(std::shared_ptr<Program> prog,
                     cone.LowerCone(block, roots, pinned));
    return prog->run(std::move(ins));
  };
  // ...and the row-blocked form of the same thing (P19).  The LowerContext
  // has to outlive the Program -- a tape holds arrays and integers, but the
  // lowering that builds one reads the module the context names -- so the
  // sub-contexts live in a list the builder owns for the whole pack wave.
  std::vector<std::unique_ptr<LowerContext>> cone_ctxs;
  BlockedConeBuilder blocked_cone =
      [&](const std::vector<mlir::Value>& roots,
          const llvm::DenseSet<mlir::Value>& blocked,
          int64_t c) -> absl::StatusOr<std::shared_ptr<Program>> {
    cone_ctxs.push_back(std::make_unique<LowerContext>(LowerContext{module}));
    Lowering cone(cone_ctxs.back().get());
    return cone.LowerConeBlocked(block, roots, blocked, c);
  };
  PackContext pctx;
  pctx.main = &block;
  pctx.args = &args;
  pctx.module = module;
  pctx.eval = eval;
  pctx.blocked_cone = blocked_cone;
  absl::Status packed = BuildQmmPacks(&plan, pctx);
  if (!packed.ok()) return packed;
  // ...and the stacked dots' relaid layouts (B3), appended after them.
  absl::Status relaid = BuildStackedPacks(&plan, pctx);
  if (!relaid.ok()) return relaid;
  // ...and the projection packs (B6), after both -- BuildQmmPacks clears
  // `plan.packs`, and the slot indices are positions in that vector.
  absl::Status projected = BuildProjPacks(&plan, pctx);
  if (!projected.ok()) return projected;
  // ...and the router check, which is a value question too (moe.py's was in
  // the same eager prologue, for the same reason: it syncs with the host).
  absl::Status verified = VerifyMoe(&plan, eval);
  if (!verified.ok()) return verified;
  if (plan.empty()) return absl::NotFoundError("every rewrite declined");

  LowerContext ctx{module};
  ctx.plan = &plan;
  Lowering lowering(&ctx);
  absl::StatusOr<LoweredProgram> lowered;
  try {
    lowered = lowering.Run(main);
  } catch (const std::exception& e) {
    retire_after_throw("a fused lowering", /*lock=*/true);   // as LowerModule
    return LoweringFailure("fused lowering failed", e);
  }
  if (!lowered.ok()) return lowered;
  lowered->packs = plan.packs;
  lowered->pack_args = plan.pack_args;
  lowered->proj_only_args = plan.proj_only_args;
  for (int i : plan.pack_args) {
    const mx::array& a = args[static_cast<size_t>(i)];
    lowered->pack_arg_ids.push_back(a.id());
    lowered->pack_arg_data.push_back(a.data_shared_ptr());
    lowered->pack_arg_raw.push_back(a.data_shared_ptr().get());
  }
  for (const auto& m : plan.qmm)
    if (!m->disabled && !m->absorbed) lowered->num_qmm++;
  lowered->num_moe = static_cast<int64_t>(plan.moe.size());
  lowered->num_sdpa = static_cast<int64_t>(plan.sdpa.size());
  lowered->num_ragged = static_cast<int64_t>(plan.ragged.size());
  for (const auto& m : plan.ragged)
    if (m->decode != 0) lowered->num_ragged_decode++;
  lowered->num_stacked = static_cast<int64_t>(plan.stacked.size());
  for (const auto& m : plan.stacked_pack) {
    lowered->num_stacked += static_cast<int64_t>(m->members.size());
    lowered->num_stacked_pack++;
  }
  lowered->num_gdn = static_cast<int64_t>(plan.gdn.size());
  lowered->num_rope = static_cast<int64_t>(plan.rope.size());
  lowered->num_proj = static_cast<int64_t>(plan.proj.size());
  return lowered;
}

}  // namespace metaljax
