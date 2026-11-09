/* metaljax: msl_scan's three emitters, natively (ported from Stage 1's
src/metaljax/msl_scan.py, deleted 0.11.6, ef5774d).

`Plan._emit` (scalar/affine), `Plan._emit_vector` and `Plan._emit_coop`, line
for line.  Everything they generate is a string, so the transliteration was
readable against the Python side by side -- which was the point: a generated
kernel that differs by an index expression is silent wrongness, and the only
defence was that the two engines emitted the same shader.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "metal_msl.h"

namespace metaljax {
namespace {

// One emitted value: the MSL name holding it, and how many registers wide it
// is (`R == 1` is a scalar, `R > 1` an array indexed by the loop var `r`).
using EVal = std::pair<std::string, int64_t>;

std::string Join(const MslShape& s) { return absl::StrJoin(s, ","); }

// `shape[1:]` -- the per-step block of a stacked carry.
MslShape Tail1(const MslShape& s) {
  return s.empty() ? MslShape{} : MslShape(s.begin() + 1, s.end());
}

const std::string& T(const std::string& dtype) { return MslTypeName(dtype); }

std::string Declare(const std::string& name, const std::string& dtype,
                    int64_t R) {
  return R > 1 ? absl::StrCat(T(dtype), " ", name, "[", R, "];")
               : absl::StrCat(T(dtype), " ", name, ";");
}

void Load(std::vector<std::string>* out, const std::string& dst,
          const std::string& dtype, int64_t R, const std::string& buf,
          const std::string& off, const std::string& indent = "",
          bool vol = false) {
  const std::string rd = vol ? MslVolLoad(T(dtype), buf, off)
                             : absl::StrCat(buf, "[", off, "]");
  if (R > 1) {
    out->push_back(absl::StrCat(indent, "for (int r = 0; r < ", R,
                                "; r++) ", dst, "[r] = ", rd, ";"));
  } else {
    out->push_back(absl::StrCat(indent, dst, " = ", rd, ";"));
  }
}

std::string Scalarize(const EVal& v) {
  return v.second > 1 ? absl::StrCat(v.first, "[r]") : v.first;
}

// The Metal compiler has no implicit float -> bfloat conversion ("assigning
// to 'bfloat16_t' (aka 'bfloat') from incompatible type 'float'", measured
// on the first coop bf16 kernels), so every value landing in a bf16 register
// or buffer is cast EXPLICITLY -- which is also the rounding the HLO's own
// dtype asks for.  Every other dtype keeps Stage 1's exact spelling.
std::string CastTo(const std::string& dtype, const std::string& expr) {
  if (dtype != "bf16") return expr;
  return absl::StrCat("((bfloat16_t)(", expr, "))");
}

// XLA:CPU's reduce window (TreeReductionRewriter's default, cpu_compiler.cc).
constexpr int64_t kXlaCpuReduceWindow = 32;

// `dst = ` the sum of the registers `src[0..n)` in type `ty` as XLA:CPU
// folds a reduce: sequentially from +0 up to 32 elements; past that, 32-wide
// windows (kSame padding: the ceil(n/32)*32 - n pad split low = half, high =
// the rest, padded positions skipped), each folded from +0, then the window
// results by the same rule (MslPlan::xla_cpu_reduce is the post-kernel twin).
std::string TreeRegSum(const std::string& src, int64_t n,
                       const std::string& ty, const std::string& dst,
                       int depth = 0) {
  if (n <= kXlaCpuReduceWindow)
    return absl::StrCat(" { ", ty, " _s = (", ty, ")0; for (int r = 0; r < ",
                        n, "; r++) _s += ", src, "[r]; ", dst, " = _s; }");
  const int64_t w = kXlaCpuReduceWindow;
  const int64_t o = (n + w - 1) / w;
  const int64_t lo = (o * w - n) / 2;
  const std::string t = absl::StrCat("_w", depth);
  std::string out = absl::StrCat(" ", ty, " ", t, "[", o, "];");
  for (int64_t j = 0; j < o; j++) {
    const int64_t a = std::max<int64_t>(j * w - lo, 0);
    const int64_t b = std::min<int64_t>(j * w - lo + w, n);
    absl::StrAppend(&out, " { ", ty, " _s = (", ty, ")0; for (int r = ", a,
                    "; r < ", b, "; r++) _s += ", src, "[r]; ", t, "[", j,
                    "] = _s; }");
  }
  return out + TreeRegSum(t, o, ty, dst, depth + 1);
}

// A counter's value at step `t`, `a * (t + start) + b`, wrapping at the
// counter's width as XLA's integer arithmetic does.  When no intermediate
// leaves int32 over the loop's whole range, the plain `int` spelling Stage 1
// emitted (most kernels: the index itself, or a small affine function of
// it); otherwise through the unsigned twin -- C's signed overflow is
// undefined, and the shader compiler folded `i * 1000000007 > 0` and
// `i + 2147483644 > 0` through it.
std::string CounterExpr(const Sym* s, int64_t start, int64_t trip) {
  using I = __int128;
  const I lo = std::numeric_limits<int32_t>::min();
  const I hi = std::numeric_limits<int32_t>::max();
  auto in32 = [&](I v) { return v >= lo && v <= hi; };
  bool fits = in32(s->a) && in32(s->b) && in32(start) &&
              in32(I(start) + (trip > 0 ? trip - 1 : 0));
  for (I t : {I(start), I(start) + (trip > 0 ? trip - 1 : 0)}) {
    const I prod = I(s->a) * t;
    fits = fits && in32(prod) && in32(prod + s->b);
  }
  if (fits)
    return absl::StrCat("(", s->a, " * ((int)t + ", start, ") + ", s->b, ")");
  if (s->dtype == "long")
    return absl::StrCat("as_type<long>(", static_cast<uint64_t>(s->a),
                        "ul * ((ulong)t + ", static_cast<uint64_t>(start),
                        "ul) + ", static_cast<uint64_t>(s->b), "ul)");
  return absl::StrCat("as_type<int>(", static_cast<uint32_t>(s->a),
                      "u * ((uint)t + ", static_cast<uint32_t>(start),
                      "u) + ", static_cast<uint32_t>(s->b), "u)");
}

// The one place the op tables turn into an expression: `_UNARY`/`_BINARY`'s
// "{0}"/"{1}" placeholders, filled.
std::string Format(const std::string& pattern,
                   const std::vector<std::string>& args) {
  std::string out = pattern;
  for (size_t i = 0; i < args.size(); i++)
    out = absl::StrReplaceAll(out, {{absl::StrCat("{", i, "}"), args[i]}});
  return out;
}

// The elementwise arms every emitter shares (`convert`, `compare`, `select`,
// and every op with a per-dtype spelling -- `MslSpelling`, metal_msl.cc),
// given already-emitted operand expressions.
std::string ElemExpr(const Sym* s, const std::vector<std::string>& acc,
                     const char* where) {
  if (s->op == "convert") {
    // float -> i64 / u64 saturates (and NaN -> 0) on XLA:CPU; Metal's 64-bit
    // conversions wrap (`mj_f2l` / `mj_f2ul`, the kernel header).  Every
    // other pair is the plain cast (Metal saturates its 32-bit converts).
    const std::string& from = s->args[0]->dtype;
    const bool ffrom = from == "f32" || from == "f16" || from == "bf16";
    if (ffrom && (s->extra == "i64" || s->extra == "ui64"))
      return absl::StrCat(s->extra == "i64" ? "mj_f2l" : "mj_f2ul",
                          "((float)(", acc[0], "))");
    return absl::StrCat("((", T(s->extra), ")(", acc[0], "))");
  }
  if (s->op == "compare") {
    auto it = MslCompareOps().find(s->extra);
    if (it == MslCompareOps().end()) MslDecline("compare direction");
    return absl::StrCat("(", acc[0], " ", it->second, " ", acc[1], ")");
  }
  if (s->op == "select")
    return absl::StrCat("(", acc[0], " ? ", acc[1], " : ", acc[2], ")");
  // Float max / min / clamp against a CONSTANT that is not a NaN: MLX's
  // `isnan(x) ? x : (x > y ? x : y)` needs no NaN test of its own then --
  // with y fixed non-NaN it IS `x <= y ? y : x` (a NaN x fails the compare
  // and comes through; a -0/+0 tie still answers y), and with x fixed it is
  // the plain `x > y ? x : y`.  One compare and one select, which is what
  // keeps a relu or a jnp.clip as cheap as the NaN-dropping metal::max was
  // (an ALU-bound clip chain measured 1.4x slower with the general form).
  const bool fl = s->dtype == "f32" || s->dtype == "f16" || s->dtype == "bf16";
  // ...seen through converts: jnp.clip's python-scalar bounds arrive as a
  // `convert` of the constant, and a convert of a non-NaN number is one.
  std::function<bool(const Sym*)> plain_const = [&](const Sym* a) {
    if (a->kind == SymKind::kElem && a->op == "convert" && a->args.size() == 1)
      return plain_const(a->args[0]);
    return a->kind == SymKind::kConst && a->dval == a->dval;
  };
  auto fminmax = [&](bool is_max, const Sym* xs, const std::string& x,
                     const Sym* ys, const std::string& y) -> std::string {
    const std::string tx = absl::StrCat("((", T(s->dtype), ")(", x, "))");
    const std::string ty = absl::StrCat("((", T(s->dtype), ")(", y, "))");
    if (plain_const(ys))
      return absl::StrCat("((", tx, is_max ? " <= " : " >= ", ty, ") ? ", ty,
                          " : ", tx, ")");
    if (plain_const(xs))
      return absl::StrCat("((", tx, is_max ? " > " : " < ", ty, ") ? ", tx,
                          " : ", ty, ")");
    return absl::StrCat(is_max ? "mj_max<" : "mj_min<", T(s->dtype), ">(", x,
                        ", ", y, ")");
  };
  if (fl && (s->op == "stablehlo.maximum" || s->op == "stablehlo.minimum") &&
      (plain_const(s->args[0]) || plain_const(s->args[1])))
    return fminmax(s->op == "stablehlo.maximum", s->args[0], acc[0],
                   s->args[1], acc[1]);
  if (fl && s->op == "clamp" &&
      (plain_const(s->args[0]) || plain_const(s->args[2]))) {
    // minimum(maximum(x, lo), hi), the interpreted handler's order.  The
    // inner result is never a constant, so only `hi` can simplify the outer.
    const std::string inner = fminmax(true, s->args[1], acc[1], s->args[0],
                                      acc[0]);
    return fminmax(false, s, inner, s->args[2], acc[2]);
  }
  // The analyzer admitted the pair (`MslAdmits`); a spelling-less op here is
  // a recognizer/emitter mismatch, and a decline rather than a guess.
  const std::string pattern = MslSpelling(s->op, s->dtype);
  if (pattern.empty()) MslDecline(absl::StrCat(where, " ", s->op));
  // "{T}" is the operation's own MSL type: the NaN-propagating max/min and
  // sign are templates instantiated EXPLICITLY, so a float literal next to
  // a half or bfloat register converts to the register's type rather than
  // making the call ambiguous (bf16_math.h instantiates the metal:: library
  // for bfloat16_t, and a bare bfloat argument is ambiguous between the
  // float and half overloads -- why bf16 `sign` used to compute in float).
  return Format(absl::StrReplaceAll(pattern, {{"{T}", T(s->dtype)}}), acc);
}

}  // namespace

// ------------------------------------------------------------ register widths

// Vector mode reads a value's TRAILING dim as its register width: the
// convention every value shaped (lane..., reg) follows.  A value that is ONE
// SCALAR PER LANE follows another one -- its dims (unit dims aside) are
// exactly the trailing dims of the lane space, so the dim the convention
// would call its register axis is the last LANE axis.  jax leaves such values
// with no register dim at all (a reduce over the feature axis yields (B,) or
// (B1, B2), a vmapped scalar carry is (B,), a per-step scalar input is (B,)),
// so the shape tells the two apart: (B, F) is a register vector even when
// B == F, having one dim more than the lane space; (B,) under lane (B,), or
// (B1, B2) under lane (B1, B2), is one scalar per lane.
//
// Reading such a value as `lane[-1]` registers was silent wrongness: every
// lane loaded (or wrote) the whole trailing row and broadcast its own scalar
// across it -- stacked outputs since v0.2.0 (2125c96 declined the 1-D lane
// case), scalar-per-lane carries and per-step reads in EVERY lane rank until
// 2026-09-02.  The lane-space computation (`StackedLaneDims`) is what makes
// the rule sound: a lane dim that no value really varies over (the stack
// axis of a residual stack counted as one) is exactly what would make a
// genuine (B, F) register vector look lane-shaped.
bool MslPlanned::LaneScalar(const MslShape& shape) const {
  return MslLaneSuffix(lane_shape_, shape);
}

int64_t MslPlanned::RegWidth(const MslShape& shape) const {
  if (shape.empty() || LaneScalar(shape)) return 1;
  return shape.back();
}

int64_t MslPlanned::R(const Sym* s) const {
  if (s->kind == SymKind::kConst || s->kind == SymKind::kCounter) return 1;
  if (s->kind == SymKind::kDot) return s->dsize;
  if (s->kind == SymKind::kPad) return s->shape.back();
  return RegWidth(s->shape);
}

int64_t MslPlanned::CoopR(const Sym* s) const {
  if (s->kind == SymKind::kConst || s->kind == SymKind::kCounter) return 1;
  if (s->kind == SymKind::kDot) return s->dsize / F;   // output chunks/thread
  const int64_t w = s->kind == SymKind::kPad
                        ? s->shape.back()
                        : (s->shape.empty() ? 1 : s->shape.back());
  if (w == 1) return 1;
  if (w % F != 0)
    MslDecline(absl::StrCat("coop width ", w, " not multiple of F=", F));
  return w / F;
}

int64_t MslPlanned::CoopRShape(const MslShape& shape) const {
  const int64_t w = shape.empty() ? 1 : shape.back();
  if (w == 1) return 1;
  if (w % F != 0)
    MslDecline(absl::StrCat("coop width ", w, " not multiple of F=", F));
  return w / F;
}

// ------------------------------------------------------------ lane offsets

// msl_scan.py `_vec_off`: the lane-part offset for a tensor whose last dim is
// the register tail (indexed by `r` when > 1), from explicit element strides.
std::string MslPlanned::VecOff(const MslShape& shape, const MslShape* strides,
                               int64_t base) const {
  const MslShape& lane = lane_shape_;
  const MslShape sts = strides != nullptr ? *strides : MslRowmajor(shape);
  if (LaneScalar(shape)) {
    // One scalar per lane: the non-unit dims ARE the trailing lane dims, in
    // order, and there is no register term.
    size_t nnz = 0;
    for (int64_t d : shape) nnz += d != 1;
    std::vector<std::string> terms;
    if (base != 0) terms.push_back(absl::StrCat(base, "u"));
    size_t j = lane.size() - nnz;
    for (size_t i = 0; i < shape.size(); i++) {
      if (shape[i] == 1) continue;
      const size_t li = j++;
      if (sts[i] == 0) continue;
      terms.push_back(absl::StrCat("c", li, " * ", sts[i], "u"));
    }
    return terms.empty() ? "0u" : absl::StrJoin(terms, " + ");
  }
  const int64_t reg = shape.empty() ? 1 : shape.back();
  const int64_t reg_stride = shape.empty() ? 0 : sts.back();
  MslShape lane_dims, lane_sts;
  for (size_t i = 0; i + 1 < shape.size(); i++) {
    // Unit dims contribute no offset and may sit anywhere (broadcast
    // lowerings leave interior 1s); drop them before lane alignment.
    if (shape[i] == 1) continue;
    lane_dims.push_back(shape[i]);
    lane_sts.push_back(sts[i]);
  }
  int64_t pad = static_cast<int64_t>(lane.size()) -
                static_cast<int64_t>(lane_dims.size());
  if (pad < 0) {
    const size_t n = lane_dims.size() - lane.size();
    for (size_t i = 0; i < n; i++)
      if (lane_dims[i] != 1)
        MslDecline(absl::StrCat("vec shape ", Join(shape), " vs lane ",
                                Join(lane)));
    lane_dims.erase(lane_dims.begin(), lane_dims.begin() + n);
    lane_sts.erase(lane_sts.begin(), lane_sts.begin() + n);
    pad = 0;
  }
  std::vector<std::string> terms;
  if (base != 0) terms.push_back(absl::StrCat(base, "u"));
  for (size_t i = 0; i < lane_dims.size(); i++) {
    if (lane_dims[i] == 1 || lane_sts[i] == 0) continue;
    if (lane_dims[i] != lane[i + pad])
      MslDecline(absl::StrCat("vec shape ", Join(shape), " vs lane ",
                              Join(lane)));
    terms.push_back(absl::StrCat("c", i + pad, " * ", lane_sts[i], "u"));
  }
  std::string expr = terms.empty() ? "0u" : absl::StrJoin(terms, " + ");
  if (reg > 1 && reg_stride != 0)
    return absl::StrCat(expr, " + r * ", reg_stride, "u");
  return expr;
}

// msl_scan.py `_coop_off`: the offset for a tensor whose feature (last) dim is
// chunked -- thread f owns feature g*F + f for component g (loop var `r`).
//
// The lane part (every dim but the last) is placed as `VecOff` places it:
// unit dims dropped, the rest right-aligned to the lane space.  Until 0.12.0
// the coop twin kept unit dims in place, so a (B, 1, F) value sat on another
// lane coordinate than the (B, F) state it was a view of: `hn[:, None, :]`
// stacked beside a (B, F) state made a (B, B) lane space from Bshape, the
// state and every dot read lane 1 and the stacked write lane 0, and several
// threadgroups wrote each output element with different values (review
// round 4, 46/48 elements off at B = 2).  `CheckStateView` already dropped
// them on the view side; now the offset and the lane space (MslPlanned's
// coop arm, metal_msl.cc) do too, and `CoopLanePos` says where each dim sits.
std::string MslPlanned::CoopOff(const MslShape& shape, const MslShape* strides,
                                int64_t base) const {
  const MslShape& lane = lane_shape_;
  const std::string fcoord = absl::StrCat("c", lane.size() - 1);
  const MslShape sts = strides != nullptr ? *strides : MslRowmajor(shape);
  const int64_t w = shape.empty() ? 1 : shape.back();
  const int64_t fst = shape.empty() ? 0 : sts.back();
  MslShape lane_dims, lane_sts;
  for (size_t i = 0; i + 1 < shape.size(); i++) {
    if (shape[i] == 1) continue;
    lane_dims.push_back(shape[i]);
    lane_sts.push_back(sts[i]);
  }
  const int64_t pad = static_cast<int64_t>(lane.size()) - 1 -
                      static_cast<int64_t>(lane_dims.size());
  if (pad < 0)
    MslDecline(absl::StrCat("coop shape ", Join(shape), " vs lane ",
                            Join(lane)));
  std::vector<std::string> terms;
  if (base != 0) terms.push_back(absl::StrCat(base, "u"));
  for (size_t i = 0; i < lane_dims.size(); i++) {
    if (lane_sts[i] == 0) continue;
    if (lane_dims[i] != lane[i + pad])
      MslDecline(absl::StrCat("coop shape ", Join(shape), " vs lane ",
                              Join(lane)));
    terms.push_back(absl::StrCat("c", i + pad, " * ", lane_sts[i], "u"));
  }
  const std::string expr = terms.empty() ? "0u" : absl::StrJoin(terms, " + ");
  if (w > 1 && fst != 0) {
    if (w == F) return absl::StrCat(expr, " + ", fcoord, " * ", fst, "u");
    return absl::StrCat(expr, " + (r * ", F, "u + ", fcoord, ") * ", fst, "u");
  }
  return expr;
}

// msl_scan.py `_check_state_view`: reject a use of a state carry whose view is
// not the layout the carry was LOADED with.  A carry lives in registers,
// loaded once from the natural layout of its shape, and every use is emitted
// as that bare register name -- correct only when the use addresses exactly
// the same element per (lane, register).
void MslPlanned::CheckStateView(const Sym* s, int64_t pos, bool coop) const {
  const MslShape& shape = arg_shapes[pos];
  MslShape vshape, vstrides;
  for (size_t i = 0; i < s->shape.size(); i++) {
    // Interior unit dims address nothing; the trailing axis IS the register
    // axis and is compared as-is.
    if (s->shape[i] == 1 && i + 1 < s->shape.size()) continue;
    vshape.push_back(s->shape[i]);
    vstrides.push_back(s->strides[i]);
  }
  bool ok = false;
  try {
    const std::string want =
        coop ? CoopOff(shape, nullptr, 0) : VecOff(shape, nullptr, 0);
    const std::string got = coop ? CoopOff(vshape, &vstrides, s->offset)
                                 : VecOff(vshape, &vstrides, s->offset);
    int64_t reg_st = 1, reg_use = 1;
    if (coop) {
      reg_st = CoopRShape(shape);
      reg_use = CoopRShape(vshape);
    } else {
      reg_st = RegWidth(shape);
      reg_use = RegWidth(vshape);
    }
    if (!vstrides.empty() && vstrides.back() == 0)
      reg_use = 1;   // broadcast along the trailing axis
    ok = got == want && reg_use == reg_st;
  } catch (const MslUnsupported&) {
    ok = false;
  }
  if (!ok)
    MslDecline(absl::StrCat("state carry ", pos, " ", Join(shape),
                            " used as ", Join(s->shape), " strides ",
                            Join(s->strides), " offset ", s->offset,
                            ": register axis mapped onto a lane coordinate"));
}

// The scalar twin of `CheckStateView`.  A scalar-mode state lives in ONE
// register per lane, loaded from `init[MslLaneOffset(state shape)]`, and every
// use of it is emitted as that register -- so a use is correct only when its
// view addresses, at every lane, the very element that lane loaded: the
// state's own shape up to unit dims, row-major, offset 0, no stride-0
// broadcast over a dim the state really has.  (A broadcast over a dim the
// state does NOT have -- an (F,) or rank-0 state added to a (B, F) value --
// addresses the same element as the load and is fine.)  Until 0.12.0 the
// scalar emitter skipped this check, and a view of the loop's own state read
// the lane's register instead of another lane's: `a + a[0]` answered 2a,
// `h + h[:, :1]` 2h, `h.T` h -- silent wrong answers in every dtype, where
// vector and coop mode declined (review-3, notes/msl-dtype-semantics.md).
// Both offsets are canonical (`MslOffStrided`: base first, then one term per
// lane coordinate that varies, in order), so equal strings are equal maps.
void MslPlanned::CheckScalarStateView(const Sym* s, int64_t pos) const {
  bool ok = false;
  try {
    ok = MslOffStrided(s->shape, s->strides, lane_shape_, s->offset) ==
         MslLaneOffset(arg_shapes[pos], lane_shape_);
  } catch (const MslUnsupported&) {
    ok = false;
  }
  if (!ok)
    MslDecline(absl::StrCat("state carry ", pos, " ", Join(arg_shapes[pos]),
                            " used as ", Join(s->shape), " strides ",
                            Join(s->strides), " offset ", s->offset,
                            ": a lane would read another lane's register"));
}

// The lane coordinate each dim of a vector-mode value sits on, by
// `VecOff`'s own alignment rule: -1 for a unit dim, -2 for the register
// (trailing) dim.  A lane scalar's non-unit dims are the trailing lane dims
// in order; any other value's non-unit dims but the last right-align to the
// lane space.
std::vector<int64_t> MslPlanned::VecLanePos(const MslShape& shape) const {
  const MslShape& lane = lane_shape_;
  std::vector<int64_t> pos(shape.size(), -1);
  const bool scalar = LaneScalar(shape);
  const size_t lead = scalar || shape.empty() ? shape.size() : shape.size() - 1;
  if (!scalar && !shape.empty()) pos.back() = -2;
  std::vector<size_t> nz;
  for (size_t i = 0; i < lead; i++)
    if (shape[i] != 1) nz.push_back(i);
  int64_t li = static_cast<int64_t>(lane.size()) -
               static_cast<int64_t>(nz.size());
  for (size_t i : nz) pos[i] = li++;   // < 0: no lane coordinate (VecOff declines)
  return pos;
}

// The coop twin, by `CoopOff`'s rule: -2 for the feature (last) dim, -1 for
// a unit dim, and the lane part's non-unit dims right-aligned to the lane
// space without its feature axis.
std::vector<int64_t> MslPlanned::CoopLanePos(const MslShape& shape) const {
  std::vector<int64_t> pos(shape.size(), -1);
  if (shape.empty()) return pos;
  pos.back() = -2;
  std::vector<size_t> nz;
  for (size_t i = 0; i + 1 < shape.size(); i++)
    if (shape[i] != 1) nz.push_back(i);
  int64_t li = static_cast<int64_t>(lane_shape_.size()) - 1 -
               static_cast<int64_t>(nz.size());
  for (size_t i : nz) pos[i] = li++;   // < 0: no lane coordinate (CoopOff declines)
  return pos;
}

// A dot is emitted from its DATA's lane layout: at each lane, the data's
// registers there (vector) or the data row staged through threadgroup memory
// (coop), contracted with the weight, the output feature on the register
// axis (coop: on the feature thread) -- whatever the dot's own shape says.
// That is the value the program means only while every non-unit dim of the
// dot sits where that layout puts the value it IS: the output-feature
// (kReg) dim on the register axis, a dim following a data dim (kData) on
// that data dim's lane coordinate, and a dim a broadcast inserted (kOne) on
// a lane coordinate the data does not vary along.  `TransposeSym` permutes a
// dot's roles and `Broadcasted` inserts kOne dims anywhere, keeping the
// sizes.  Until 0.12.0 the coop emitter checked none of it -- `(h @ W).T`
// computed `h @ W` (64/64 of a square state wrong, and its gradient), a
// `broadcast_in_dim` putting a dim between lane dims read the data's own
// coordinate -- and the vector emitter only the reg-last / ascending order
// below, which a broadcast between lane dims passes (review round 4,
// notes/msl-dtype-semantics.md: silent wrong answers, METALJAX_MSL=0 exact).
// Unit dims address nothing and are skipped.
void MslPlanned::CheckDotView(const Sym* s, bool coop) const {
  const Sym* d = s->data;
  const std::vector<int64_t> po =
      coop ? CoopLanePos(s->shape) : VecLanePos(s->shape);
  const std::vector<int64_t> pd =
      coop ? CoopLanePos(d->shape) : VecLanePos(d->shape);
  std::set<int64_t> varying, covered;
  for (size_t i = 0; i + 1 < d->shape.size(); i++)
    if (d->shape[i] != 1) varying.insert(pd[i]);
  std::string why;
  if (s->roles.size() != s->shape.size()) why = "a role per dim";
  for (size_t j = 0; j < s->shape.size() && why.empty(); j++) {
    if (s->shape[j] == 1) continue;
    const MslRole& r = s->roles[j];
    if (r.kind == RoleKind::kReg) {
      if (po[j] != -2) why = absl::StrCat("output-feature dim ", j,
                                          " off the register axis");
    } else if (r.kind == RoleKind::kData) {
      const bool lane_dim =
          r.idx >= 0 && r.idx + 1 < static_cast<int64_t>(d->shape.size());
      if (!lane_dim || po[j] < 0 || po[j] != pd[r.idx]) {
        why = absl::StrCat("dim ", j, " on lane ", po[j], ", its data dim ",
                           r.idx, " on lane ", lane_dim ? pd[r.idx] : -1);
      } else {
        covered.insert(pd[r.idx]);
      }
    } else if (r.kind == RoleKind::kOne) {
      if (po[j] < 0 || varying.count(po[j]))
        why = absl::StrCat("broadcast dim ", j, " on lane ", po[j],
                           ", which the data varies along");
    } else {
      why = "a weight role on the output";
    }
  }
  if (why.empty() && covered != varying) why = "a data lane dim unmapped";
  if (!why.empty()) {
    std::vector<std::string> rs;
    for (const MslRole& r : s->roles)
      rs.push_back(r.kind == RoleKind::kData
                       ? absl::StrCat("d", r.idx)
                       : (r.kind == RoleKind::kReg
                              ? "reg"
                              : (r.kind == RoleKind::kOne ? "one" : "w")));
    MslDecline(absl::StrCat("dot viewed as ", Join(s->shape), " roles ",
                            absl::StrJoin(rs, ","), " of data ",
                            Join(d->shape), ": ", why));
  }
}

// A register reduce is emitted from its INNER value's lane layout -- the
// registers of `inner` at this lane, summed -- whatever its own shape says.
// That is the value the program means only while every dim of the result
// sits on the lane coordinate of the inner dim it is (`Sym::rmap`).  A
// transpose of the result across lane dims, or a broadcast that moved its
// dims to other lane coordinates, kept the shape's SIZES and lost the rest:
// on a square lane space `sum(x, -1).T` read `sum(x, -1)`, and a reduce of a
// (4, 3) read broadcast as `s[:, None, None]` over a (4, 4) lane space read
// the read's own coordinate (lane 1) where the program indexes lane 0 --
// silent wrong answers until 0.12.0 (notes/msl-dtype-semantics.md).
// Coop and scalar mode emit no register reduce.
void MslPlanned::CheckRedRegView(const Sym* s) const {
  const Sym* in = s->inner;
  const std::vector<int64_t> ps = VecLanePos(s->shape);
  const std::vector<int64_t> pi = VecLanePos(in->shape);
  std::set<int64_t> varying;   // lane coordinates the inner value varies on
  for (size_t j = 0; j + 1 < in->shape.size(); j++)
    if (in->shape[j] != 1) varying.insert(pi[j]);
  std::set<int64_t> covered;
  std::string why;
  for (size_t i = 0; i < s->shape.size() && why.empty(); i++) {
    if (s->shape[i] == 1) continue;
    const int64_t j = i < s->rmap.size() ? s->rmap[i] : -2;
    if (j == -2) {
      why = "no dim map";
    } else if (j == -1) {
      // A broadcast dim: the value must not vary along its coordinate.
      if (ps[i] != -2 && varying.count(ps[i])) why = "broadcast onto a lane "
                                                     "dim the operand varies on";
    } else if (j + 1 >= static_cast<int64_t>(in->shape.size()) || ps[i] < 0 ||
               ps[i] != pi[j]) {
      why = absl::StrCat("dim ", i, " on lane ", ps[i], ", its operand dim ",
                         j, " on lane ", j < static_cast<int64_t>(pi.size())
                                             ? pi[j] : -1);
    } else {
      covered.insert(pi[j]);
    }
  }
  if (why.empty() && covered != varying) why = "an operand lane dim unmapped";
  if (!why.empty())
    MslDecline(absl::StrCat("register reduce viewed as ", Join(s->shape),
                            " map ", Join(s->rmap), " of ",
                            Join(in->shape), ": ", why));
}

// ============================================================ scalar (affine)

std::string MslPlanned::EmitScalar() {
  std::vector<std::string> L;
  const MslShape& lane = lane_shape_;
  L.push_back("uint lane = thread_position_in_grid.x;");
  L.push_back(absl::StrCat("if (lane >= ", N, "u) return;"));
  int64_t tail = MslNumel(lane);
  for (size_t i = 0; i < lane.size(); i++) {
    tail /= lane[i];
    L.push_back(absl::StrCat("uint c", i, " = (lane / ", tail, "u) % ",
                             lane[i], "u;"));
  }

  // Whole (invariant) tensors: load once PER WINDOW.  0-dim inputs arrive by
  // value.
  for (const auto& kv : wholes_) {
    const int sid = kv.first;
    for (const WholeEntry& w : kv.second) {
      const Sym* leaf = w.leaf;
      const std::string& name = w.name;
      if (BufferShape(leaf).empty()) {
        L.push_back(absl::StrCat(T(leaf->dtype), " ", name, " = inp", sid, ";"));
      } else {
        const std::string off =
            MslOffStrided(leaf->shape, leaf->strides, lane, leaf->offset);
        L.push_back(absl::StrCat(T(leaf->dtype), " ", name, " = ", Src(sid),
                                 "[", off, "];"));
      }
    }
  }
  // State registers.
  for (size_t j = 0; j < states_.size(); j++) {
    const int64_t pos = states_[j].first;
    if (arg_shapes[pos].empty()) {
      L.push_back(absl::StrCat(T(arg_dtypes[pos]), " st", j, " = init", j, ";"));
    } else {
      const std::string off = MslLaneOffset(arg_shapes[pos], lane);
      L.push_back(absl::StrCat(T(arg_dtypes[pos]), " st", j, " = init", j, "[",
                               off, "];"));
    }
  }

  L.push_back(absl::StrCat("for (uint t_ = 0; t_ < ", trip, "u; t_++) {"));
  L.push_back(MslTDecl());

  // Per-iteration reads.
  for (const ReadEntry& r : reads_) {
    const Sym* leaf = r.leaf;
    const int64_t inner = MslNumel(leaf->inner_shape);
    const std::string off =
        MslOffStrided(leaf->shape, leaf->strides, lane, leaf->offset);
    const std::string idx =
        (r.a != 1 || r.b != 0 || start != 0)
            ? absl::StrCat("((int)t + ", start, ") * ", r.a, " + ", r.b)
            : "(int)t";
    L.push_back(absl::StrCat(
        "  ", T(leaf->dtype), " ", r.name, " = ",
        MslVolLoad(T(leaf->dtype), Src(r.sid),
                   absl::StrCat("(uint)(", idx, ") * ", inner, "u + (", off,
                                ")")),
        ";"));
  }

  memo_.clear();
  tmp_ = 0;
  body_.clear();
  std::function<std::string(const Sym*)> emit = [&](const Sym* s) {
    auto hit = memo_.find(s);
    if (hit != memo_.end()) return hit->second.first;
    std::string v;
    if (s->kind == SymKind::kConst) {
      v = MslLiteral(s);
    } else if (s->kind == SymKind::kCounter) {
      v = CounterExpr(s, start, trip);
    } else if (s->kind == SymKind::kLeaf) {
      if (s->leaf == LeafKind::kRead) {
        v = ReadName(s);
      } else if (s->leaf == LeafKind::kArg) {
        const int64_t pos = s->source.carry;
        auto st = state_args_.find(pos);
        if (st != state_args_.end()) {
          CheckScalarStateView(s, pos);
          v = absl::StrCat("st", st->second);
        } else {
          v = Whole(s).name;
        }
      } else if (s->leaf == LeafKind::kWhole) {
        v = Whole(s).name;
      } else {
        MslDecline("leaf kind");
      }
    } else if (s->kind == SymKind::kElem) {
      std::vector<std::string> args;
      for (const Sym* a : s->args) args.push_back(emit(a));
      const std::string e = CastTo(s->dtype, ElemExpr(s, args, "emit"));
      const std::string name = absl::StrCat("v", tmp_++);
      body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, " = ", e, ";"));
      v = name;
    } else {
      MslDecline("emit type");
    }
    memo_[s] = {v, 1};
    return v;
  };

  // Stacked writes + state updates (compute all, then assign states).
  std::vector<std::string> writes;
  for (size_t q = 0; q < stacked_.size(); q++) {
    const int64_t pos = std::get<0>(stacked_[q]);
    const Sym* idx = std::get<1>(stacked_[q]);
    const std::string v = emit(std::get<2>(stacked_[q]));
    const MslShape per = Tail1(arg_shapes[pos]);
    const int64_t inner = MslNumel(per);
    const std::string off = MslLaneOffset(per, lane);
    const std::string ii =
        absl::StrCat("((int)t + ", start, ") * ", idx->a, " + ", idx->b);
    writes.push_back(absl::StrCat("  out", q, "[(uint)(", ii, ") * ", inner,
                                  "u + (", off, ")] = ", v, ";"));
  }
  std::vector<std::string> news;
  for (const auto& kv : states_) news.push_back(emit(kv.second));
  L.insert(L.end(), body_.begin(), body_.end());
  L.insert(L.end(), writes.begin(), writes.end());
  const std::vector<int64_t> moved = MslAliasedStateMoves(news);
  for (int64_t k : moved)
    L.push_back(absl::StrCat("  ", T(arg_dtypes[states_[k].first]), " sv", k,
                             " = st", k, ";"));
  std::map<std::string, std::string> ren;
  for (int64_t k : moved) ren[absl::StrCat("st", k)] = absl::StrCat("sv", k);
  for (size_t j = 0; j < news.size(); j++) {
    auto it = ren.find(news[j]);
    L.push_back(absl::StrCat("  st", j, " = ",
                             it == ren.end() ? news[j] : it->second, ";"));
  }
  L.push_back("}");
  for (size_t j = 0; j < states_.size(); j++) {
    const int64_t pos = states_[j].first;
    L.push_back(absl::StrCat("fin", j, "[", MslLaneOffset(arg_shapes[pos], lane),
                             "] = st", j, ";"));
  }
  return absl::StrJoin(L, "\n");
}

// ==================================================== vector (register tails)

std::string MslPlanned::EmitVector() {
  const MslShape& lane = lane_shape_;
  std::vector<std::string> out;
  out.push_back("uint lane = thread_position_in_grid.x;");
  out.push_back(absl::StrCat("if (lane >= ", N, "u) return;"));
  int64_t tail = MslNumel(lane);
  for (size_t i = 0; i < lane.size(); i++) {
    tail /= lane[i];
    out.push_back(absl::StrCat("uint c", i, " = (lane / ", tail, "u) % ",
                               lane[i], "u;"));
  }

  // Invariant tensors (not weights): preload, one register per window.
  for (const auto& kv : wholes_) {
    const int sid = kv.first;
    for (const WholeEntry& w : kv.second) {
      const Sym* leaf = w.leaf;
      const std::string& name = w.name;
      const int64_t r = R(leaf);
      out.push_back(Declare(name, leaf->dtype, r));
      if (BufferShape(leaf).empty()) {
        // A rank-0 input arrives by value.  A broadcast use of it -- a
        // hoisted scalar reduce added to a register vector -- still wants
        // every register filled: the load here used to be EMPTY for r > 1,
        // leaving `name[r]` uninitialized (NaN gradients on the 2125c96
        // cell the moment its loop stopped declining, 2026-09-03).
        if (r == 1) {
          out.push_back(absl::StrCat(name, " = inp", sid, ";"));
        } else {
          out.push_back(absl::StrCat("for (int r = 0; r < ", r, "; r++) ",
                                     name, "[r] = inp", sid, ";"));
        }
      } else {
        Load(&out, name, leaf->dtype, r, Src(sid),
             VecOff(leaf->shape, &leaf->strides, leaf->offset));
      }
    }
  }
  // States.
  for (size_t j = 0; j < states_.size(); j++) {
    const int64_t pos = states_[j].first;
    const MslShape& shape = arg_shapes[pos];
    const int64_t r = RegWidth(shape);
    out.push_back(Declare(absl::StrCat("st", j), arg_dtypes[pos], r));
    if (shape.empty()) {
      out.push_back(absl::StrCat("st", j, " = init", j, ";"));
    } else {
      Load(&out, absl::StrCat("st", j), arg_dtypes[pos], r,
           absl::StrCat("init", j), VecOff(shape, nullptr, 0));
    }
  }

  out.push_back(absl::StrCat("for (uint t_ = 0; t_ < ", trip, "u; t_++) {"));
  out.push_back(MslTDecl());

  // Reads.
  for (const ReadEntry& re : reads_) {
    const Sym* leaf = re.leaf;
    const int64_t r = R(leaf);
    const int64_t inner = MslNumel(leaf->inner_shape);
    const std::string idx =
        (re.a != 1 || re.b != 0 || start != 0)
            ? absl::StrCat("((int)t + ", start, ") * ", re.a, " + ", re.b)
            : "(int)t";
    const std::string off = VecOff(leaf->shape, &leaf->strides, leaf->offset);
    out.push_back(absl::StrCat("  ", Declare(re.name, leaf->dtype, r)));
    Load(&out, re.name, leaf->dtype, r, Src(re.sid),
         absl::StrCat("(uint)(", idx, ") * ", inner, "u + (", off, ")"), "  ",
         true);
  }

  memo_.clear();
  tmp_ = 0;
  body_.clear();
  writes_.clear();

  std::function<EVal(const Sym*)> emit;
  auto emit_dot = [&](const Sym* s) -> EVal {
    // Validate canonical orientation: lane dims ascending, reg last.
    std::vector<MslRole> roles;
    for (const MslRole& r : s->roles)
      if (r.kind != RoleKind::kOne) roles.push_back(r);
    if (roles.empty() || roles.back().kind != RoleKind::kReg)
      MslDecline("dot output reg dim not last");
    std::vector<int64_t> dorder;
    for (size_t i = 0; i + 1 < roles.size(); i++) dorder.push_back(roles[i].idx);
    if (!std::is_sorted(dorder.begin(), dorder.end()))
      MslDecline("dot output lane dims permuted");
    CheckDotView(s, false);
    const EVal d = emit(s->data);
    if (d.second != s->csize) MslDecline("dot data register width mismatch");
    const int wsid = SourceKey(s->weight->source);
    const MslShape& wstrides = s->weight->strides;
    // A batched weight dim follows a data dim: its lane coordinate is the
    // one `VecOff` gives that data dim (unit dims dropped).  Until 0.12.0
    // this was `idx + (lane rank - data lane rank)`, which an interior unit
    // dim in the data shifted: a batched einsum over a (4, 1, 3) state, on
    // the (4, 4) space that state makes, read lane 0's weights where its
    // data sits on lane 1 (round 4's audit, 8/12 wrong).
    const std::vector<int64_t> dpos = VecLanePos(s->data->shape);
    std::vector<std::string> terms;
    for (size_t wdim = 0; wdim < s->widx.size(); wdim++) {
      const int64_t st = wstrides[wdim];
      const MslRole& role = s->widx[wdim];
      if (role.kind == RoleKind::kData) {
        if (s->data->shape[role.idx] == 1) continue;
        if (dpos[role.idx] < 0) MslDecline("batched dot dim off the lane space");
        terms.push_back(absl::StrCat("c", dpos[role.idx], " * ", st, "u"));
      } else if (role.kind == RoleKind::kC) {
        terms.push_back(absl::StrCat("(uint)cc * ", st, "u"));
      } else {
        terms.push_back(absl::StrCat("(uint)d * ", st, "u"));
      }
    }
    if (s->weight->offset != 0)
      terms.insert(terms.begin(), absl::StrCat(s->weight->offset, "u"));
    const std::string name = absl::StrCat("v", tmp_++);
    std::string dacc = d.second > 1 ? absl::StrCat(d.first, "[cc]") : d.first;
    // The accumulator register is ALWAYS float; the result register is the
    // dot's own dtype and rounds once at the end (XLA's bf16-dot semantics).
    // Non-f32 operands are cast so the PRODUCTS are f32 too -- native
    // bfloat*bfloat would round each product first.  f32 emission is
    // byte-identical to Stage 1's.
    std::string wread = absl::StrCat(Src(wsid), "[{OFF}]");
    if (s->data->dtype != "f32") dacc = absl::StrCat("(float)", dacc);
    if (s->weight->dtype != "f32") wread = absl::StrCat("(float)", wread);
    auto wexpr = [&](const std::string& off) {
      return absl::StrReplaceAll(wread, {{"{OFF}", off}});
    };
    const std::string acast = CastTo(s->dtype, "_a");
    if (s->dsize > 1) {
      const std::string woff =
          terms.empty() ? "0u" : absl::StrJoin(terms, " + ");
      body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, "[",
                                   s->dsize, "];"));
      body_.push_back(absl::StrCat(
          "  for (int d = 0; d < ", s->dsize, "; d++) { float _a = 0.0f; ",
          "for (int cc = 0; cc < ", s->csize, "; cc++) _a += ", dacc, " * ",
          wexpr(woff), "; ", name, "[d] = ", acast, "; }"));
    } else {
      std::vector<std::string> t0;
      for (const std::string& t : terms)
        if (t.find("(uint)d") == std::string::npos) t0.push_back(t);
      const std::string woff = t0.empty() ? "0u" : absl::StrJoin(t0, " + ");
      body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, ";"));
      body_.push_back(absl::StrCat(
          "  { float _a = 0.0f; for (int cc = 0; cc < ", s->csize,
          "; cc++) _a += ", dacc, " * ", wexpr(woff), "; ", name,
          " = ", acast, "; }"));
    }
    return {name, s->dsize};
  };

  emit = [&](const Sym* s) -> EVal {
    auto hit = memo_.find(s);
    if (hit != memo_.end()) return hit->second;
    EVal v;
    switch (s->kind) {
      case SymKind::kConst:
        v = {MslLiteral(s), 1};
        break;
      case SymKind::kCounter:
        v = {CounterExpr(s, start, trip), 1};
        break;
      case SymKind::kLeaf: {
        if (s->leaf == LeafKind::kRead) {
          v = {ReadName(s), R(s)};
        } else if (s->leaf == LeafKind::kArg) {
          const int64_t pos = s->source.carry;
          auto st = state_args_.find(pos);
          if (st != state_args_.end()) {
            CheckStateView(s, pos, false);
            v = {absl::StrCat("st", st->second), RegWidth(arg_shapes[pos])};
          } else {
            const WholeEntry& w = Whole(s);
            v = {w.name, R(w.leaf)};
          }
        } else if (s->leaf == LeafKind::kWhole) {
          const WholeEntry& w = Whole(s);
          v = {w.name, R(w.leaf)};
        } else {
          MslDecline("leaf kind in vector mode");
        }
        break;
      }
      case SymKind::kPad: {
        const EVal iv = emit(s->inner);
        const int64_t r = s->shape.back();
        const std::string name = absl::StrCat("v", tmp_++);
        body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, "[", r,
                                     "];"));
        const std::string src = iv.second > 1
                                    ? absl::StrCat(iv.first, "[r - ", s->lo,
                                                   "]")
                                    : iv.first;
        body_.push_back(absl::StrCat(
            "  for (int r = 0; r < ", r, "; r++) ", name, "[r] = (r >= ",
            s->lo, " && r < ", s->lo + s->n, ") ? (", src, ") : (",
            T(s->dtype), ")0;"));
        v = {name, r};
        break;
      }
      case SymKind::kRedReg: {
        CheckRedRegView(s);
        const EVal iv = emit(s->inner);
        const int64_t true_w =
            s->inner->shape.empty() ? 1 : s->inner->shape.back();
        if (iv.second != true_w) {
          // The reduced dim is not (fully) register-resident: summing
          // registers would silently skip lane elements.
          MslDecline("register reduce over non-register dim");
        }
        const std::string name = absl::StrCat("v", tmp_++);
        body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, ";"));
        if (iv.second == 1) {
          body_.push_back(absl::StrCat("  ", name, " = ", iv.first, ";"));
        } else if ((s->dtype == "bf16" || s->dtype == "f16") &&
                   iv.second > kXlaCpuReduceWindow) {
          // A 16-bit float sum past 32 registers is not one sequential fold
          // on XLA:CPU: TreeReductionRewriter (MslPlan::xla_cpu_reduce,
          // runtime/msl.cc) folds 32-wide windows, kSame-padded, each from
          // +0, then the window results the same way.  Measured on the
          // sequential spelling (round 1's binary, tests/msl_cases.py
          // `redreg-tree-*`): bf16 W=33 8/24 outputs off (16/24 with a
          // multiply), W=64 22/24 (16/24), f16 W=33 11/24, W=64 21/24, a few
          // ULP each (METALJAX_MSL=0, whose MLX row reduce is sequential
          // here too, the same).  f32 keeps the sequential fold
          // (reassociation-level, like every f32 sum here).
          body_.push_back(absl::StrCat("  {", TreeRegSum(iv.first, iv.second,
                                                         T(s->dtype), name),
                                       " }"));
        } else {
          // An i32/i64 sum wraps (`MslSpelling`'s add); every other dtype
          // keeps Stage 1's `+=`.
          const std::string term = absl::StrCat(iv.first, "[r]");
          const std::string step =
              s->dtype == "i32" || s->dtype == "i64"
                  ? absl::StrCat("_s = ", Format(MslSpelling("stablehlo.add",
                                                             s->dtype),
                                                 {"_s", term}))
                  : absl::StrCat("_s += ", term);
          body_.push_back(absl::StrCat(
              "  { ", T(s->dtype), " _s = (", T(s->dtype), ")0; ",
              "for (int r = 0; r < ", iv.second, "; r++) ", step, "; ", name,
              " = _s; }"));
        }
        v = {name, 1};
        break;
      }
      case SymKind::kIota: {
        const std::string name = absl::StrCat("v", tmp_++);
        const bool lane_scalar = LaneScalar(s->shape);
        if (!lane_scalar &&
            s->axis == static_cast<int64_t>(s->shape.size()) - 1 &&
            s->shape.back() > 1) {
          const int64_t r = s->shape.back();
          body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, "[", r,
                                       "];"));
          body_.push_back(absl::StrCat("  for (int r = 0; r < ", r, "; r++) ",
                                       name, "[r] = (", T(s->dtype), ")(r + ",
                                       s->start, ");"));
          v = {name, r};
        } else {
          std::string expr;
          if (s->shape[s->axis] == 1) {
            expr = absl::StrCat("(", T(s->dtype), ")", s->start);
          } else {
            // The iota axis is a lane axis: the coordinate `VecOff` puts
            // that dim on -- unit dims dropped, the rest right-aligned (a
            // lane scalar's dims are all lane dims; any other value's are all
            // but its register dim).  Until 0.12.0 the register-vector arm
            // aligned the axis without dropping unit dims: on the (B, B) lane
            // space a (B, 1, F) stacked value makes, the iota of
            // `(hn + arange(B)[:, None])[:, None, :]` read lane 0 where every
            // other value sits on lane 1 (review round 4, 27/36 off).
            const int64_t li = VecLanePos(s->shape)[s->axis];
            if (li < 0) MslDecline("iota axis off the lane space");
            expr = absl::StrCat("(", T(s->dtype), ")(c", li, " + ", s->start,
                                ")");
          }
          body_.push_back(
              absl::StrCat("  ", T(s->dtype), " ", name, " = ", expr, ";"));
          v = {name, 1};
        }
        break;
      }
      case SymKind::kDot:
        v = emit_dot(s);
        break;
      case SymKind::kElem: {
        std::vector<EVal> args;
        for (const Sym* a : s->args) args.push_back(emit(a));
        int64_t r = 1;
        for (const EVal& a : args) r = std::max(r, a.second);
        r = std::max(r, R(s));
        for (const EVal& a : args)
          if (a.second != 1 && a.second != r)
            MslDecline("register width mismatch");
        const std::string name = absl::StrCat("v", tmp_++);
        body_.push_back(absl::StrCat("  ", Declare(name, s->dtype, r)));
        std::vector<std::string> acc;
        for (const EVal& a : args) acc.push_back(Scalarize(a));
        const std::string e = CastTo(s->dtype, ElemExpr(s, acc, "vec emit"));
        if (r > 1) {
          body_.push_back(absl::StrCat("  for (int r = 0; r < ", r, "; r++) ",
                                       name, "[r] = ", e, ";"));
        } else {
          body_.push_back(absl::StrCat("  ", name, " = ", e, ";"));
        }
        v = {name, r};
        break;
      }
      default:
        MslDecline(absl::StrCat("vec emit type ", MslDump(s)));
    }
    memo_[s] = v;
    return v;
  };

  // Emit writes of `val` into a buffer whose per-step layout is row-major
  // `per_shape`; absorbs top-level transposes into the write strides and
  // materializes SymStacks part by part.  `store_cast` wraps every stored
  // scalar (a bf16 register stored into the f32 hidden-stack buffer needs an
  // explicit widening -- no implicit conversion crosses bfloat).
  auto emit_write = [&](const Sym* val, const MslShape& per_shape,
                        const std::string& dest,
                        const std::string& store_cast = "") {
    auto stored = [&](const std::string& expr) {
      return store_cast.empty()
                 ? expr
                 : absl::StrCat("(", store_cast, ")(", expr, ")");
    };
    if (val->kind == SymKind::kStack) {
      MslShape vshape = val->shape;
      int64_t vaxis = val->axis;
      const int64_t extra = static_cast<int64_t>(vshape.size()) -
                            static_cast<int64_t>(per_shape.size());
      if (extra > 0 && vaxis >= extra) {
        bool lead_units = true;
        for (int64_t i = 0; i < extra; i++)
          lead_units = lead_units && vshape[i] == 1;
        if (lead_units) {
          vshape = MslShape(vshape.begin() + extra, vshape.end());
          vaxis -= extra;
        }
      }
      if (vshape.size() != per_shape.size())
        MslDecline(absl::StrCat("stack rank vs write target mismatch: stack",
                                Join(val->shape), " axis=", val->axis, " vs per",
                                Join(per_shape)));
      const MslShape st_t = MslRowmajor(per_shape);
      const int64_t ax_stride = st_t[vaxis];
      for (int64_t i = 0; i < vshape[vaxis]; i++)
        if (val->parts.find(i) == val->parts.end())
          MslDecline("partial stack write");
      if (static_cast<int64_t>(val->parts.size()) != vshape[vaxis])
        MslDecline("partial stack write");
      // A part is the update block DUS wrote, right-aligned to the target:
      // part dim i is target dim i - (part rank - target rank), written at
      // that dim's stride; the stack axis (the part's constant `base_off`)
      // and any dim left of the target at stride 0, and both must be unit
      // in the part.  For an axis-0 stack whose parts have the target's rank
      // (or one less, the axis squeezed away) this is the right-aligned
      // target-minus-axis strides used until 0.12.0, string for string; a
      // `broadcast_in_dim` that moves the axis (`Broadcasted`, which then
      // broadcasts the parts to full rank) needed the general form -- the
      // old one wrote such a stack's rows at the wrong strides (review
      // round 4).
      const int64_t P = static_cast<int64_t>(per_shape.size());
      for (const auto& kv : val->parts) {
        const EVal p = emit(kv.second);
        const MslShape& ps = kv.second->shape;
        const int64_t m = static_cast<int64_t>(ps.size());
        MslShape st_al(ps.size(), 0);
        for (int64_t i2 = 0; i2 < m; i2++) {
          const int64_t t = i2 - (m - P);
          if (t < 0 || t == vaxis) {
            if (ps[i2] != 1)
              MslDecline(absl::StrCat("stack part ", Join(ps),
                                      " not unit at the stack axis of ",
                                      Join(val->shape)));
            continue;
          }
          st_al[i2] = st_t[t];
        }
        const std::string off2 = VecOff(kv.second->shape, &st_al, 0);
        const int64_t base_off = kv.first * ax_stride;
        if (p.second > 1) {
          writes_.push_back(absl::StrCat(
              "  for (int r = 0; r < ", p.second, "; r++) ", dest, "(", off2,
              ") + ", base_off, "u] = ",
              stored(absl::StrCat(p.first, "[r]")), ";"));
        } else {
          writes_.push_back(absl::StrCat("  ", dest, "(", off2, ") + ",
                                         base_off, "u] = ", stored(p.first),
                                         ";"));
        }
      }
      return;
    }
    const Sym* v2 = val;
    bool have_strides = false;
    MslShape wr_strides;
    if (val->kind == SymKind::kPerm) {
      const MslShape st_t = MslRowmajor(per_shape);
      for (size_t i = 0; i < val->perm.size(); i++) {
        const auto it =
            std::find(val->perm.begin(), val->perm.end(), static_cast<int64_t>(i));
        wr_strides.push_back(st_t[it - val->perm.begin()]);
      }
      have_strides = true;
      v2 = val->inner;
    }
    const EVal e = emit(v2);
    std::string off2;
    int64_t tgt_R = 1;
    if (have_strides) {
      off2 = VecOff(v2->shape, &wr_strides, 0);
      tgt_R = RegWidth(v2->shape);
    } else if (e.second == 1 && !per_shape.empty() &&
               MslNumel(per_shape) == MslNumel(lane_shape_)) {
      // Width-1 value: every target dim is a lane dim; a fake unit register
      // dim maps them all to lane coordinates.
      MslShape fake(per_shape);
      fake.push_back(1);
      off2 = VecOff(fake, nullptr, 0);
      tgt_R = 1;
    } else {
      off2 = VecOff(v2->shape.empty() ? per_shape : v2->shape, nullptr, 0);
      tgt_R = RegWidth(v2->shape);
    }
    const std::string src =
        stored(MslRegSrc(e.first, e.second, tgt_R, "stacked write"));
    if (tgt_R > 1) {
      writes_.push_back(absl::StrCat("  for (int r = 0; r < ", tgt_R,
                                     "; r++) ", dest, "(", off2, ")] = ", src,
                                     ";"));
    } else {
      writes_.push_back(
          absl::StrCat("  ", dest, "(", off2, ")] = ", src, ";"));
    }
  };

  for (size_t q = 0; q < stacked_.size(); q++) {
    const int64_t pos = std::get<0>(stacked_[q]);
    const Sym* idx = std::get<1>(stacked_[q]);
    const MslShape per = Tail1(arg_shapes[pos]);
    const int64_t inner = MslNumel(per);
    const std::string ii =
        absl::StrCat("((int)t + ", start, ") * ", idx->a, " + ", idx->b);
    emit_write(std::get<2>(stacked_[q]), per,
               absl::StrCat("out", q, "[(uint)(", ii, ") * ", inner, "u + "));
  }
  for (const auto& h : hidden_) {
    const int64_t numel = MslNumel(h.first->shape);
    // Hidden per-step stacks are declared f32 whatever the term's dtype
    // (LowerMslPlan): a bf16 term crosses with an explicit widening.
    emit_write(h.first, h.first->shape,
               absl::StrCat(h.second, "[t * ", numel, "u + "),
               h.first->dtype == "f32" ? "" : "float");
  }
  struct NewState {
    std::string name;
    int64_t r, sr;
  };
  std::vector<NewState> news;
  for (const auto& kv : states_) {
    const EVal e = emit(kv.second);
    news.push_back({e.first, e.second, RegWidth(arg_shapes[kv.first])});
  }
  out.insert(out.end(), body_.begin(), body_.end());
  out.insert(out.end(), writes_.begin(), writes_.end());
  std::vector<std::string> names;
  for (const NewState& n : news) names.push_back(n.name);
  const std::vector<int64_t> moved = MslAliasedStateMoves(names);
  for (int64_t k : moved) {
    const int64_t kpos = states_[k].first;
    const int64_t kr = RegWidth(arg_shapes[kpos]);
    out.push_back(absl::StrCat("  ",
                               Declare(absl::StrCat("sv", k), arg_dtypes[kpos],
                                       kr)));
    if (kr > 1) {
      out.push_back(absl::StrCat("  for (int r = 0; r < ", kr, "; r++) sv", k,
                                 "[r] = st", k, "[r];"));
    } else {
      out.push_back(absl::StrCat("  sv", k, " = st", k, ";"));
    }
  }
  std::map<std::string, std::string> ren;
  for (int64_t k : moved) ren[absl::StrCat("st", k)] = absl::StrCat("sv", k);
  for (size_t j = 0; j < news.size(); j++) {
    std::string nm = news[j].name;
    auto it = ren.find(nm);
    if (it != ren.end()) nm = it->second;
    const std::string src = MslRegSrc(
        nm, news[j].r, news[j].sr,
        absl::StrCat("state ", states_[j].first, " update"));
    if (news[j].sr > 1) {
      out.push_back(absl::StrCat("  for (int r = 0; r < ", news[j].sr,
                                 "; r++) st", j, "[r] = ", src, ";"));
    } else {
      out.push_back(absl::StrCat("  st", j, " = ", src, ";"));
    }
  }
  out.push_back("}");
  for (size_t j = 0; j < states_.size(); j++) {
    const MslShape& shape = arg_shapes[states_[j].first];
    const int64_t sr = RegWidth(shape);
    if (shape.empty()) {
      out.push_back(absl::StrCat("fin", j, "[0u] = st", j, ";"));
    } else if (sr > 1) {
      out.push_back(absl::StrCat("for (int r = 0; r < ", sr, "; r++) fin", j,
                                 "[", VecOff(shape, nullptr, 0), "] = st", j,
                                 "[r];"));
    } else {
      out.push_back(absl::StrCat("fin", j, "[", VecOff(shape, nullptr, 0),
                                 "] = st", j, ";"));
    }
  }
  return absl::StrJoin(out, "\n");
}

// ============================================ coop (threadgroup per batch el.)

std::string MslPlanned::EmitCoop() {
  const MslShape& lane = lane_shape_;
  const std::string fcoord = absl::StrCat("c", lane.size() - 1);
  std::vector<std::string> out;
  out.push_back("uint lane = thread_position_in_grid.x;");
  out.push_back(absl::StrCat("if (lane >= ", N, "u) return;"));
  int64_t tail = MslNumel(lane);
  for (size_t i = 0; i < lane.size(); i++) {
    tail /= lane[i];
    out.push_back(absl::StrCat("uint c", i, " = (lane / ", tail, "u) % ",
                               lane[i], "u;"));
  }

  // Threadgroup mirrors for dot data (one per distinct data sym).
  shared_.clear();
  shared_written_.clear();
  dot_memo_.clear();
  std::vector<std::pair<std::string, int64_t>> shared_sizes;
  {
    std::vector<Sym*> roots;
    for (const auto& kv : states_) roots.push_back(kv.second);
    for (const auto& t : stacked_) roots.push_back(std::get<2>(t));
    for (const auto& h : hidden_) roots.push_back(h.first);
    for (const Sym* d : MslCollectDots(roots)) {
      if (shared_.find(d->data) == shared_.end()) {
        const std::string nm = absl::StrCat("sh", shared_.size());
        shared_[d->data] = nm;
        shared_sizes.push_back({nm, d->csize});
      }
    }
  }
  for (const auto& kv : shared_sizes)
    out.push_back(
        absl::StrCat("threadgroup float ", kv.first, "[", kv.second, "];"));

  for (const auto& kv : wholes_) {
    const int sid = kv.first;
    for (const WholeEntry& w : kv.second) {
      const Sym* leaf = w.leaf;
      const std::string& name = w.name;
      const int64_t r = CoopR(leaf);
      out.push_back(Declare(name, leaf->dtype, r));
      if (BufferShape(leaf).empty()) {
        // By-value rank-0 input; fill every register (see EmitVector).
        if (r == 1) {
          out.push_back(absl::StrCat(name, " = inp", sid, ";"));
        } else {
          out.push_back(absl::StrCat("for (int r = 0; r < ", r, "; r++) ",
                                     name, "[r] = inp", sid, ";"));
        }
      } else {
        Load(&out, name, leaf->dtype, r, Src(sid),
             CoopOff(leaf->shape, &leaf->strides, leaf->offset));
      }
    }
  }
  for (size_t j = 0; j < states_.size(); j++) {
    const int64_t pos = states_[j].first;
    const MslShape& shape = arg_shapes[pos];
    const int64_t r = CoopRShape(shape);
    out.push_back(Declare(absl::StrCat("st", j), arg_dtypes[pos], r));
    if (shape.empty()) {
      out.push_back(absl::StrCat("st", j, " = init", j, ";"));
    } else {
      Load(&out, absl::StrCat("st", j), arg_dtypes[pos], r,
           absl::StrCat("init", j), CoopOff(shape, nullptr, 0));
    }
  }

  out.push_back(absl::StrCat("for (uint t_ = 0; t_ < ", trip, "u; t_++) {"));
  out.push_back(MslTDecl());

  for (const ReadEntry& re : reads_) {
    const Sym* leaf = re.leaf;
    const int64_t r = CoopR(leaf);
    const int64_t inner = MslNumel(leaf->inner_shape);
    const std::string idx =
        (re.a != 1 || re.b != 0 || start != 0)
            ? absl::StrCat("((int)t + ", start, ") * ", re.a, " + ", re.b)
            : "(int)t";
    const std::string off = CoopOff(leaf->shape, &leaf->strides, leaf->offset);
    out.push_back(absl::StrCat("  ", Declare(re.name, leaf->dtype, r)));
    Load(&out, re.name, leaf->dtype, r, Src(re.sid),
         absl::StrCat("(uint)(", idx, ") * ", inner, "u + (", off, ")"), "  ",
         true);
  }

  memo_.clear();
  tmp_ = 0;
  body_.clear();
  writes_.clear();

  std::function<EVal(const Sym*)> emit = [&](const Sym* s) -> EVal {
    auto hit = memo_.find(s);
    if (hit != memo_.end()) return hit->second;
    EVal v;
    switch (s->kind) {
      case SymKind::kConst:
        v = {MslLiteral(s), 1};
        break;
      case SymKind::kCounter:
        v = {CounterExpr(s, start, trip), 1};
        break;
      case SymKind::kLeaf: {
        if (s->leaf == LeafKind::kRead) {
          v = {ReadName(s), CoopR(s)};
        } else if (s->leaf == LeafKind::kArg) {
          const int64_t pos = s->source.carry;
          auto st = state_args_.find(pos);
          if (st != state_args_.end()) {
            CheckStateView(s, pos, true);
            v = {absl::StrCat("st", st->second), CoopRShape(arg_shapes[pos])};
          } else {
            const WholeEntry& w = Whole(s);
            v = {w.name, CoopR(w.leaf)};
          }
        } else if (s->leaf == LeafKind::kWhole) {
          const WholeEntry& w = Whole(s);
          v = {w.name, CoopR(w.leaf)};
        } else {
          MslDecline("coop leaf kind");
        }
        break;
      }
      case SymKind::kPad: {
        // Pad on the feature axis: component/feature-window shift.
        const EVal iv = emit(s->inner);
        const int64_t r = CoopR(s);
        if (s->lo % F != 0 || s->n % F != 0)
          MslDecline("coop pad not F-aligned");
        const int64_t glo = s->lo / F, gn = s->n / F;
        const std::string name = absl::StrCat("v", tmp_++);
        body_.push_back(absl::StrCat("  ", Declare(name, s->dtype, r)));
        const std::string src =
            iv.second > 1 ? absl::StrCat(iv.first, "[r - ", glo, "]")
                          : iv.first;
        if (r > 1) {
          body_.push_back(absl::StrCat(
              "  for (int r = 0; r < ", r, "; r++) ", name, "[r] = (r >= ", glo,
              " && r < ", glo + gn, ") ? (", src, ") : (", T(s->dtype), ")0;"));
        } else {
          body_.push_back(absl::StrCat("  ", name, " = ", src, ";"));
        }
        v = {name, r};
        break;
      }
      case SymKind::kDot: {
        // The dot's own dims must sit where its data's layout computes it
        // (a transposed or broadcast dot does not) -- checked BEFORE the CSE
        // below, whose key has no roles: `(h @ W).T` would otherwise be
        // served `h @ W`.
        CheckDotView(s, true);
        // Structural CSE: the same dot may appear once per residual stack
        // differing only in unit dims; the per-thread scalar value is the
        // same.
        const int wsid = SourceKey(s->weight->source);
        std::string dkey = absl::StrCat(
            "dotval|", reinterpret_cast<uintptr_t>(s->data), "|", wsid, "|");
        for (const MslRole& r : s->widx)
          absl::StrAppend(&dkey, static_cast<int>(r.kind), ":", r.idx, ",");
        // ...but the same WINDOW of the weight: its strides too (until
        // 0.12.0 the key had offset and shape only, and `h @ W` and
        // `h @ W.T` -- one square weight read at two views -- shared the
        // first dot's value, a silent wrong answer), and the result dtype.
        absl::StrAppend(&dkey, "|", s->weight->offset, "|",
                        Join(s->weight->shape), "|", Join(s->weight->strides),
                        "|", s->dtype);
        auto dhit = dot_memo_.find(dkey);
        if (dhit != dot_memo_.end()) return dhit->second;
        const std::string shname = shared_.at(s->data);
        const EVal d = emit(s->data);
        if (d.second * F != s->csize)
          MslDecline("coop dot data width mismatch");
        if (shared_written_.insert(s->data).second) {
          body_.push_back(
              "  threadgroup_barrier(metal::mem_flags::mem_threadgroup);");
          if (d.second > 1) {
            body_.push_back(absl::StrCat("  for (int r = 0; r < ", d.second,
                                         "; r++) ", shname, "[r * ", F, "u + ",
                                         fcoord, "] = ", d.first, "[r];"));
          } else {
            body_.push_back(absl::StrCat("  ", shname, "[", fcoord, "] = ",
                                         d.first, ";"));
          }
          body_.push_back(
              "  threadgroup_barrier(metal::mem_flags::mem_threadgroup);");
        }
        const MslShape& wst = s->weight->strides;
        const int64_t k_out = s->dsize / F;
        std::vector<std::string> terms;
        for (size_t wdim = 0; wdim < s->widx.size(); wdim++) {
          const int64_t st = wst[wdim];
          const MslRole& role = s->widx[wdim];
          if (role.kind == RoleKind::kC) {
            terms.push_back(absl::StrCat("(uint)cc * ", st, "u"));
          } else if (role.kind == RoleKind::kD) {
            if (k_out > 1) {
              terms.push_back(absl::StrCat("((uint)g * ", F, "u + ", fcoord,
                                           ") * ", st, "u"));
            } else {
              terms.push_back(absl::StrCat(fcoord, " * ", st, "u"));
            }
          }
        }
        if (s->weight->offset != 0)
          terms.insert(terms.begin(), absl::StrCat(s->weight->offset, "u"));
        const std::string woff =
            terms.empty() ? "0u" : absl::StrJoin(terms, " + ");
        const std::string name = absl::StrCat("v", tmp_++);
        // The staging array and the accumulator are float for every dtype
        // (bf16 data upconverts at the threadgroup store, so products and
        // sums are f32); the result register is the dot's own dtype and
        // rounds once.  f32 emission is byte-identical to Stage 1's.
        const std::string wld =
            s->weight->dtype != "f32"
                ? absl::StrCat("(float)", Src(wsid), "[", woff, "]")
                : absl::StrCat(Src(wsid), "[", woff, "]");
        const std::string acast = CastTo(s->dtype, "_a");
        if (k_out > 1) {
          body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, "[",
                                       k_out, "];"));
          body_.push_back(absl::StrCat(
              "  for (int g = 0; g < ", k_out,
              "; g++) { float _a = 0.0f; for (int cc = 0; cc < ", s->csize,
              "; cc++) _a += ", shname, "[cc] * ", wld, "; ",
              name, "[g] = ", acast, "; }"));
        } else {
          body_.push_back(absl::StrCat("  ", T(s->dtype), " ", name, ";"));
          body_.push_back(absl::StrCat(
              "  { float _a = 0.0f; for (int cc = 0; cc < ", s->csize,
              "; cc++) _a += ", shname, "[cc] * ", wld, "; ",
              name, " = ", acast, "; }"));
        }
        v = {name, k_out};
        dot_memo_[dkey] = v;
        break;
      }
      case SymKind::kElem: {
        std::vector<EVal> args;
        for (const Sym* a : s->args) args.push_back(emit(a));
        int64_t r = CoopR(s);
        for (const EVal& a : args) r = std::max(r, a.second);
        for (const EVal& a : args)
          if (a.second != 1 && a.second != r) MslDecline("coop width mismatch");
        const std::string name = absl::StrCat("v", tmp_++);
        body_.push_back(absl::StrCat("  ", Declare(name, s->dtype, r)));
        std::vector<std::string> acc;
        for (const EVal& a : args) acc.push_back(Scalarize(a));
        const std::string e = CastTo(s->dtype, ElemExpr(s, acc, "coop emit"));
        if (r > 1) {
          body_.push_back(absl::StrCat("  for (int r = 0; r < ", r, "; r++) ",
                                       name, "[r] = ", e, ";"));
        } else {
          body_.push_back(absl::StrCat("  ", name, " = ", e, ";"));
        }
        v = {name, r};
        break;
      }
      default:
        MslDecline(absl::StrCat("coop emit type ", MslDump(s)));
    }
    memo_[s] = v;
    return v;
  };

  for (size_t q = 0; q < stacked_.size(); q++) {
    const int64_t pos = std::get<0>(stacked_[q]);
    const Sym* idx = std::get<1>(stacked_[q]);
    const EVal e = emit(std::get<2>(stacked_[q]));
    const MslShape per = Tail1(arg_shapes[pos]);
    const int64_t inner = MslNumel(per);
    const std::string off = CoopOff(per, nullptr, 0);
    const std::string ii =
        absl::StrCat("((int)t + ", start, ") * ", idx->a, " + ", idx->b);
    const int64_t tgt_R = CoopRShape(per);
    const std::string src = MslRegSrc(e.first, e.second, tgt_R,
                                      absl::StrCat("stacked write ", pos));
    if (tgt_R > 1) {
      writes_.push_back(absl::StrCat("  for (int r = 0; r < ", tgt_R,
                                     "; r++) out", q, "[(uint)(", ii, ") * ",
                                     inner, "u + (", off, ")] = ", src, ";"));
    } else {
      writes_.push_back(absl::StrCat("  out", q, "[(uint)(", ii, ") * ", inner,
                                     "u + (", off, ")] = ", src, ";"));
    }
  }
  for (const auto& h : hidden_) {
    if (MslDebug())
      std::fprintf(stderr, "[metaljax] hidden %s: %s\n", h.second.c_str(),
                   MslDump(h.first).c_str());
    const EVal e = emit(h.first);
    const int64_t numel = MslNumel(h.first->shape);
    const std::string off = CoopOff(h.first->shape, nullptr, 0);
    const int64_t tgt_R = CoopRShape(h.first->shape);
    std::string src = MslRegSrc(e.first, e.second, tgt_R,
                                absl::StrCat("hidden stack ", h.second));
    // Hidden stacks are f32 buffers whatever the term's dtype (LowerMslPlan):
    // a bf16 register crosses with an explicit widening.
    if (h.first->dtype != "f32") src = absl::StrCat("(float)(", src, ")");
    if (tgt_R > 1) {
      writes_.push_back(absl::StrCat("  for (int r = 0; r < ", tgt_R,
                                     "; r++) ", h.second, "[t * ", numel,
                                     "u + (", off, ")] = ", src, ";"));
    } else {
      writes_.push_back(absl::StrCat("  ", h.second, "[t * ", numel, "u + (",
                                     off, ")] = ", src, ";"));
    }
  }
  struct NewState {
    std::string name;
    int64_t r, sr;
  };
  std::vector<NewState> news;
  for (const auto& kv : states_) {
    const EVal e = emit(kv.second);
    news.push_back({e.first, e.second, CoopRShape(arg_shapes[kv.first])});
  }
  out.insert(out.end(), body_.begin(), body_.end());
  out.insert(out.end(), writes_.begin(), writes_.end());
  std::vector<std::string> names;
  for (const NewState& n : news) names.push_back(n.name);
  const std::vector<int64_t> moved = MslAliasedStateMoves(names);
  for (int64_t k : moved) {
    const int64_t kpos = states_[k].first;
    const int64_t kr = CoopRShape(arg_shapes[kpos]);
    out.push_back(absl::StrCat(
        "  ", Declare(absl::StrCat("sv", k), arg_dtypes[kpos], kr)));
    if (kr > 1) {
      out.push_back(absl::StrCat("  for (int r = 0; r < ", kr, "; r++) sv", k,
                                 "[r] = st", k, "[r];"));
    } else {
      out.push_back(absl::StrCat("  sv", k, " = st", k, ";"));
    }
  }
  std::map<std::string, std::string> ren;
  for (int64_t k : moved) ren[absl::StrCat("st", k)] = absl::StrCat("sv", k);
  for (size_t j = 0; j < news.size(); j++) {
    std::string nm = news[j].name;
    auto it = ren.find(nm);
    if (it != ren.end()) nm = it->second;
    const std::string src = MslRegSrc(
        nm, news[j].r, news[j].sr,
        absl::StrCat("state ", states_[j].first, " update"));
    if (news[j].sr > 1) {
      out.push_back(absl::StrCat("  for (int r = 0; r < ", news[j].sr,
                                 "; r++) st", j, "[r] = ", src, ";"));
    } else {
      out.push_back(absl::StrCat("  st", j, " = ", src, ";"));
    }
  }
  out.push_back("}");
  for (size_t j = 0; j < states_.size(); j++) {
    const MslShape& shape = arg_shapes[states_[j].first];
    const int64_t sr = CoopRShape(shape);
    if (shape.empty()) {
      out.push_back(absl::StrCat("fin", j, "[0u] = st", j, ";"));
    } else if (sr > 1) {
      out.push_back(absl::StrCat("for (int r = 0; r < ", sr, "; r++) fin", j,
                                 "[", CoopOff(shape, nullptr, 0), "] = st", j,
                                 "[r];"));
    } else {
      out.push_back(absl::StrCat("fin", j, "[", CoopOff(shape, nullptr, 0),
                                 "] = st", j, ";"));
    }
  }
  return absl::StrJoin(out, "\n");
}

}  // namespace metaljax
