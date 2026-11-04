/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

How a `stablehlo.compare` orders its operands.  It is an ALLOWLIST: a
reader runs a compare only as one of the orders it implements, and a
compare_type nobody implements -- WEAKORDER today, a seventh type tomorrow --
is `kUnsupported`, which `LowerModule` declines wherever it sits in the
module, before any reader sees it.  What remains for a reader is the
difference between the plain order and TOTALORDER, and the readers that
interpret a float compare without lowering it ask here: `LowerCompare`, the
sort, argmax-pair, select-and-gather and select-and-scatter arms of
metal_lowering.cc, msl_scan's codegen (metal_msl.cc), and metal_mla.cc's
mask gate.  The other recognizers read only a direction and are safe by
type or by value, which is why they do not ask: metal_ragged.cc compares
integers (iotas, ids, counts), where every compare_type is the plain order
(below); metal_moe.cc's one-hot compares expert ids against an expert iota,
whose values are non-negative integers on which IEEE and totalOrder agree;
and `AnalyzeCounted` takes integer counters only.

The answer is XLA's reading of `compare_type`
(hlo/translate/mhlo_to_hlo `ExportXlaOp(CompareOp)` plus the
`ComparisonExpander` pass every XLA backend runs):

  * a REAL float operand (any `mlir::FloatType`, narrow grids included):
    absent / NOTYPE / FLOAT is the IEEE partial order; TOTALORDER is IEEE
    totalOrder -- and so are SIGNED and UNSIGNED, which XLA maps to
    `ComparisonOrder::kTotal` whatever the element type; WEAKORDER is
    StableHLO 1.22's weak order (NaN == NaN above +inf, -0 == +0);
  * an integer, bool or complex operand: the compare the element type
    defines, whatever `compare_type` says -- XLA's emitters take integer
    signedness from the ELEMENT type, and `ComparisonExpander` rewrites real
    floating-point compares only, so a complex compare stays componentwise
    IEEE.  WEAKORDER is illegal there (compare_c3).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_COMPARE_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_COMPARE_H_

#include <optional>
#include <string>

#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace metaljax {

enum class CompareOrder {
  // The element type's own compare: IEEE for floats and complex, by
  // signedness for integers, false < true for bools.
  kPlain,
  // IEEE totalOrder on a real float: -NaN < -inf < ... < -0 < +0 < ... <
  // +inf < +NaN.
  kTotal,
  // An order no reader implements (WEAKORDER, or a type newer than this
  // file): every reader declines it.
  kUnsupported,
};

inline CompareOrder CompareOrderOf(mlir::stablehlo::CompareOp cmp) {
  using CT = mlir::stablehlo::ComparisonType;
  const std::optional<CT> ct = cmp.getCompareType();
  auto shaped = mlir::dyn_cast<mlir::ShapedType>(cmp.getLhs().getType());
  const bool real_float =
      shaped && mlir::isa<mlir::FloatType>(shaped.getElementType());
  if (!ct.has_value() || *ct == CT::NOTYPE) return CompareOrder::kPlain;
  if (*ct == CT::FLOAT) return CompareOrder::kPlain;
  if (*ct == CT::TOTALORDER || *ct == CT::SIGNED || *ct == CT::UNSIGNED)
    return real_float ? CompareOrder::kTotal : CompareOrder::kPlain;
  return CompareOrder::kUnsupported;
}

// How a decline names the compare type: "compare_type WEAKORDER".
inline std::string CompareTypeSpelling(mlir::stablehlo::CompareOp cmp) {
  const std::optional<mlir::stablehlo::ComparisonType> ct =
      cmp.getCompareType();
  return "compare_type " +
         (ct.has_value()
              ? mlir::stablehlo::stringifyComparisonType(*ct).str()
              : std::string("NOTYPE"));
}

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_COMPARE_H_
