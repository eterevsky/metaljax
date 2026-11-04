/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Reading a program through its identity aliases.  Single-device, a sharding
annotation computes nothing, and the lowering binds such an op's result to its
operand's slot (`LowerOp`, `LowerCustomCall`).  jax 0.12 emits many more of
them: `jax.make_mesh` defaults to Explicit axes, and under an explicit mesh
(or `jax.set_mesh`) jax wraps values in `sdy.sharding_constraint` -- the iota
inside argmax/argmin, every scalar of a sort comparator, the values of a
user's `lax.reduce`, scatter or max-pool body, the counter of every scan.
A reader that matches IR by structure has to look through them, or a program
jax emits for a mesh silently loses a fast path -- or declines outright.  The
readers: in metal_lowering.cc the argmax-pair, monoid, cumulative,
select-and-gather, select-and-scatter and sort arms, the scatter combiner and
the counted-loop analysis; in metal_msl.cc the analyzer (every op of a
planned loop body).

The alias set is the lowering's own: `stablehlo.optimization_barrier`,
`sdy.sharding_constraint`, `sdy.reshard`, and the `Sharding`,
`annotate_device_placement` and `LayoutConstraint` custom calls, each
arity-preserving (result i IS operand i).  metal_stacked.cc
`PeelActivationView` peels the same set (plus reshapes, for its own reason).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_ALIAS_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_ALIAS_H_

#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"

namespace metaljax {

// `op` is an identity alias the lowering binds to its operands' slots.
inline bool IsIdentityAlias(mlir::Operation* op) {
  if (op == nullptr || op->getNumResults() != op->getNumOperands())
    return false;
  const llvm::StringRef n = op->getName().getStringRef();
  if (n == "stablehlo.optimization_barrier" || n == "sdy.sharding_constraint" ||
      n == "sdy.reshard")
    return true;
  if (n != "stablehlo.custom_call") return false;
  auto t = op->getAttrOfType<mlir::StringAttr>("call_target_name");
  return t && (t.getValue() == "Sharding" ||
               t.getValue() == "annotate_device_placement" ||
               t.getValue() == "LayoutConstraint");
}

// `op` is a SHARDING annotation: the subset of the aliases above that only an
// explicit mesh puts in a program (`sdy.sharding_constraint`, `sdy.reshard`,
// the `Sharding` / `annotate_device_placement` custom calls) -- not
// `optimization_barrier` (jax's remat emits it with no mesh in sight) nor
// `LayoutConstraint`.  The loop analyses look through these only, so that a
// program WITHOUT a mesh lowers exactly as before.
inline bool IsShardingAlias(mlir::Operation* op) {
  if (!IsIdentityAlias(op)) return false;
  const llvm::StringRef n = op->getName().getStringRef();
  if (n == "stablehlo.optimization_barrier") return false;
  if (n != "stablehlo.custom_call") return true;
  auto t = op->getAttrOfType<mlir::StringAttr>("call_target_name");
  return t && t.getValue() != "LayoutConstraint";
}

// `v` with every sharding annotation looked through.
inline mlir::Value PeelShardingAliases(mlir::Value v) {
  for (int depth = 0; depth < 64; depth++) {
    auto res = mlir::dyn_cast<mlir::OpResult>(v);
    if (!res || !IsShardingAlias(res.getOwner())) break;
    v = res.getOwner()->getOperand(res.getResultNumber());
  }
  return v;
}

// The value `v` aliases once every identity alias is looked through.
inline mlir::Value PeelAliases(mlir::Value v) {
  for (int depth = 0; depth < 64; depth++) {
    auto res = mlir::dyn_cast<mlir::OpResult>(v);
    if (!res || !IsIdentityAlias(res.getOwner())) break;
    v = res.getOwner()->getOperand(res.getResultNumber());
  }
  return v;
}

// Nothing reads `v`, except identity aliases whose own results nothing reads
// (jax pins the dropped value output of argmax's reduce with a
// `sdy.sharding_constraint` under an explicit mesh).
inline bool UnusedThroughAliases(mlir::Value v, int depth = 0) {
  if (depth > 64) return false;
  for (mlir::OpOperand& use : v.getUses()) {
    mlir::Operation* user = use.getOwner();
    if (!IsIdentityAlias(user)) return false;
    if (!UnusedThroughAliases(user->getResult(use.getOperandNumber()),
                              depth + 1))
      return false;
  }
  return true;
}

// A two-argument body that IS one binary op over both of its arguments --
// `return op(arg0, arg1)`, either operand order (every combiner a caller
// accepts is commutative), aliases looked through, nothing else in the block
// but aliases -- gives that op; any other body gives null.  A reader that
// runs a reduce as "the monoid named by its body's op" may do so only for
// this shape: `max(b, b)`, `a + a` or a body that returns an argument are not
// that monoid, and only the generic fold, which lowers the body, computes
// them.
inline mlir::Operation* BinaryBodyOp(mlir::Block& body) {
  if (body.getNumArguments() != 2 || body.empty()) return nullptr;
  mlir::Operation* ret = &body.back();
  if (ret->getNumOperands() != 1) return nullptr;
  mlir::Value r = PeelAliases(ret->getOperand(0));
  mlir::Operation* d = r.getDefiningOp();
  if (d == nullptr || d->getBlock() != &body || d->getNumOperands() != 2 ||
      d->getNumResults() != 1 || d->getNumRegions() != 0)
    return nullptr;
  const mlir::Value a = body.getArgument(0), b = body.getArgument(1);
  const mlir::Value x = PeelAliases(d->getOperand(0));
  const mlir::Value y = PeelAliases(d->getOperand(1));
  if (!((x == a && y == b) || (x == b && y == a))) return nullptr;
  for (mlir::Operation& o : body)
    if (&o != d && &o != ret && !IsIdentityAlias(&o)) return nullptr;
  return d;
}

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_ALIAS_H_
