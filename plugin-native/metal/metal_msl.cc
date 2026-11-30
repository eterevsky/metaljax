/* metaljax: msl_scan's planning half, natively (src/metaljax/msl_scan.py).

The loop body is evaluated SYMBOLICALLY into the `Sym` graph declared in
metal_msl.h, every carry is then classified (pass-through / counter / state /
stacked output / cross-lane accumulator), a mode is chosen, and one of the
three emitters in metal_msl_emit.cc generates the kernel.

Every check here is msl_scan.py's, in its order, with its message: a plan that
qualifies on one engine and not the other would compute a carry by different
arithmetic, and no byte-level differential could hold.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal_msl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "metal_alias.h"
#include "metal_compare.h"
#include "metal_dtypes.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace metaljax {

void MslDecline(std::string what) {
  MslUnsupported e;
  e.msg = std::move(what);
  throw e;
}

// `mj_fmod` is stablehlo.remainder on floats: C's fmod (the DIVIDEND's sign,
// a zero included), spelled exactly as the interpreted handler's kernel
// spells it (ops_elementwise.cc `float_remainder`) so both paths give the one
// exact answer.  `metal::precise::` by name: a generated kernel is built with
// MLX's default compile options, where a bare `metal::fmod` is fast::fmod,
// x - y * trunc(x / y) -- inexact, and the reason this helper exists (the
// table spelled it bare until 0.11.2).  It computes in float for every float
// dtype: fmod's result is always representable in its operands' own format,
// so the typed destination local rounds nothing.
//
// The rest are the dtype semantics a bare MSL builtin gets wrong (the audit
// in notes/msl-dtype-semantics.md; every one was a silent wrong answer before
// 0.12.0):
//
// * `mj_expm1` splits where the interpreted handler does (dtypes.cc
//   `expm1_f32`: `|x| < 0.25 ? expm1(x) : exp(x) - 1`): outside the window
//   it IS `precise::exp(x) - 1`, bit for bit what the interpreted body
//   computes there (a NaN included, which fails the window test on both
//   paths), and inside it is Kahan's expm1, `(u - 1) * (x / log(u))` with
//   `u == 1` answering x (so -0 stays -0).  Until 0.12.0 the kernel ran
//   Kahan's formula everywhere: NaN at x = +inf and past ~88.7 (x / log(u)
//   is 0 and inf * 0 NaN), -0 for x -> -inf where XLA:CPU says -1, and
//   2-6 ULP away from the interpreted path on most of |x| >= 0.25 (elu /
//   celu / selu read 2 ULP off XLA:CPU).  Inside the window Kahan's and
//   MLX's own expm1f (Juffa's polynomial, which the interpreted path runs
//   there) still differ by an ULP or two: a transcendental, where the tests
//   hold the kernel to an ULP budget instead.  The bit-for-bit claim is
//   f32's: an f16/bf16 expm1 runs this f32 split and rounds, where the
//   interpreted path runs MLX's mx::expm1 on the half type unsplit -- an
//   ULP apart at most, inside the tests' budget.
// * `mj_exp2` is stablehlo.exp2 on f32 exactly as the interpreted handler
//   composes it from MLX ops (ops_elementwise.cc `exp2_f32`: rint split,
//   Dekker's product against a two-piece ln 2, precise::exp, the power of two
//   from its exponent bits), statement for statement: one statement per
//   operation, so the shader compiler has no a * b + c expression it may
//   contract (contraction is per expression; NOT measured -- see the port
//   notes).  With METALJAX_MLX_HAS_EXP2 both paths are metal::precise::exp2
//   instead and this helper is unused.
// * `mj_log1p` is MLX's own `log1p` (kernels/utils.h, the Goldberg
//   rearrangement the interpreted handler's mx::log1p runs) with the log
//   spelled `precise::` as MLX's -fno-fast-math metallib compiles it.
//   `log(1 + x)`, the spelling it replaces, is 0 for |x| below 2^-24 and
//   up to 20 % off around 1e-7 (log1p(1e-7) read 1.19e-7), and turns -0
//   into +0.  Computed in float for every float dtype, as MLX's half
//   overload resolution and its bfloat overload do.
// * `mj_max` / `mj_min` are MLX's Maximum / Minimum on floats, operand for
//   operand (kernels/binary_ops.h: `isnan(x) ? x : (x > y ? x : y)`), so a
//   kernel and the interpreted body agree bit for bit -- NaN propagation
//   included, where `metal::max` / `metal::min` return the non-NaN operand
//   (fmax semantics: relu(NaN) read 0, clip(NaN) read the bound), and the
//   -0/+0 tie included (MLX returns the SECOND operand on a tie; XLA:CPU's
//   choice differs, a pending fork decision -- the kernel follows the
//   interpreted path, not beyond it).  `a != a` is `isnan` (kernels are
//   built in MLX's Safe math mode) and also resolves for bfloat16_t.
//   Spelled `(a > b || isnan(a)) ? a : b`, the same function as MLX's
//   nested ternary with one select fewer: measured 0.39 vs 0.51 ms on a
//   256-max-per-thread kernel (metal::max itself: 0.71 -- Safe mode's maxNum
//   is not the cheap one), bit-identical on every special-value pair.
// * `mj_sign` is stablehlo.sign on floats as XLA:CPU computes it: a NaN maps
//   to itself, +-1 for every nonzero finite or infinite value -- and a zero
//   to ITSELF, -0 included, which is why the test reads the bits.  An f32
//   (and bf16, whose exponent range is f32's) subnormal answers its signed
//   zero, as XLA:CPU does (measured: sign(1e-40) is +0, sign(-1e-40) -0);
//   f16 widens to f32 first, where its subnormals are normal numbers, so
//   they map to +-1.
//   `metal::sign` answered 0 for a NaN and +0 for -0; the half and bfloat
//   overloads go through float (a bfloat-typed bit test crashed Metal's
//   shader compiler service, XPC_ERROR_CONNECTION_INTERRUPTED).
// * `mj_f2l` / `mj_f2ul` are float -> i64 / u64 converts as XLA:CPU
//   computes them: saturating at the type's bounds (a negative to 0 for
//   u64), a NaN to 0.  Metal's own 64-bit conversions do not saturate:
//   f32 -> i64 wraps past 2^63 (1e20 read 7766281635539976192, -9.3e18 read
//   9146743772980183040), a bf16 1e20 -> u64 read 16717361816799281152.  Its
//   32-bit conversions saturate already.
// * `mj_div` is stablehlo.divide on integers as XLA:CPU computes it
//   (elemental_ir_emitter.cc `EmitIntegerDivide`): x / 0 is -1 (all-ones
//   unsigned) and INT_MIN / -1 is INT_MIN, by dividing by a SAFE divisor
//   (1 where the real one is 0, or -1 under INT_MIN) and selecting -- the
//   interpreted handler's spelling too (ops_elementwise.cc `int_safe_div`).
//   Metal's `/` answered -sign(x) for x / 0 at 32 bits and narrower, 0 for
//   an unsigned 0 / 0 and anything at 64 bits, and a divisor the shader
//   compiler could PROVE zero (`x / (x - x)`) was UB it folded at will.  The
//   8- and 16-bit types promote to `int`, where -128 / -1 is 128 and the
//   truncating cast gives XLA's INT_MIN back: only the zero needs a guard.
// * `mj_*_bits` materialize a NaN constant whose sign or payload is not the
//   canonical `NAN`'s.  Through a volatile, so the shader compiler cannot
//   fold it: folded, `x + c` kept c's payload where the GPU's arithmetic --
//   and with it the interpreted body, which holds the constant in a buffer
//   -- canonicalizes it; a select or a concat still moves the exact bits,
//   as XLA:CPU does (`Sym::fbits` has the interpreted path's bf16 select).
const char kMslKernelHeader[] = R"(
static inline float mj_expm1(float x) {
    if (!(metal::fabs(x) < 0.25f)) return metal::precise::exp(x) - 1.0f;
    float u = metal::precise::exp(x);
    if (u == 1.0f) return x;
    return (u - 1.0f) * (x / metal::precise::log(u));
}
static inline float mj_exp2(float x) {
    if (x != x) return x;
    if (x == INFINITY) return INFINITY;
    if (x == -INFINITY) return 0.0f;
    float n = metal::rint(x);
    float f = x - n;
    float t = f * 4097.0f;
    float tt = t - f;
    float fh = t - tt;
    float fl = f - fh;
    float p = f * 0x1.62e430p-1f;
    float q0 = fh * 0x1.62ep-1f;
    float err = q0 - p;
    float q1 = fh * 0x1.0cp-15f;
    err = err + q1;
    float q2 = fl * 0x1.62ep-1f;
    err = err + q2;
    float q3 = fl * 0x1.0cp-15f;
    err = err + q3;
    float q4 = f * -0x1.05c610p-29f;
    float d = err + q4;
    float e = metal::precise::exp(p);
    float ed = e * d;
    float two_f = e + ed;
    int ni = (int)metal::clamp(n, -251.0f, 254.0f);
    int n1 = metal::clamp(ni, -125, 127);
    int n2 = ni - n1;
    float s1 = as_type<float>((uint)(n1 + 127) << 23);
    float s2 = as_type<float>((uint)(n2 + 127) << 23);
    float r1 = two_f * s1;
    return r1 * s2;
}
static inline float mj_fmod(float a, float b) {
    float r = metal::precise::fmod(metal::abs(a), metal::abs(b));
    return (r == 0.0f) ? a * 0.0f : ((a < 0.0f) ? -r : r);
}
static inline float mj_log1p(float x) {
    float xp1 = 1.0f + x;
    if (xp1 == INFINITY) return INFINITY;
    if (xp1 == 1.0f) return x;
    return x * (metal::precise::log(xp1) / (xp1 - 1.0f));
}
template <typename T> static inline T mj_max(T a, T b) {
    return (a > b || a != a) ? a : b;
}
template <typename T> static inline T mj_min(T a, T b) {
    return (a < b || a != a) ? a : b;
}
static inline float mj_sign(float x) {
    uint b = as_type<uint>(x);
    if (x != x) return x;
    if ((b & 0x7F800000u) == 0u) return as_type<float>(b & 0x80000000u);
    return (b >> 31) ? -1.0f : 1.0f;
}
static inline half mj_sign(half x) {
    return (x != x) ? x : (half)mj_sign((float)x);
}
static inline bfloat16_t mj_sign(bfloat16_t x) {
    return (x != x) ? x : (bfloat16_t)mj_sign((float)x);
}
static inline long mj_f2l(float x) {
    if (x != x) return 0l;
    if (x >= 9223372036854775808.0f) return 9223372036854775807l;
    if (x <= -9223372036854775808.0f) return -9223372036854775807l - 1l;
    return (long)x;
}
static inline ulong mj_f2ul(float x) {
    if (!(x > 0.0f)) return 0ul;
    if (x >= 18446744073709551616.0f) return 18446744073709551615ul;
    return (ulong)x;
}
static inline char mj_div(char x, char y) {
    bool z = y == (char)0;
    char q = (char)(x / (z ? (char)1 : y));
    return z ? (char)-1 : q;
}
static inline short mj_div(short x, short y) {
    bool z = y == (short)0;
    short q = (short)(x / (z ? (short)1 : y));
    return z ? (short)-1 : q;
}
static inline int mj_div(int x, int y) {
    bool z = y == 0;
    bool o = x == (-2147483647 - 1) && y == -1;
    int q = x / ((z || o) ? 1 : y);
    return z ? -1 : q;
}
static inline long mj_div(long x, long y) {
    bool z = y == 0l;
    bool o = x == (-9223372036854775807l - 1l) && y == -1l;
    long q = x / ((z || o) ? 1l : y);
    return z ? -1l : q;
}
static inline uchar mj_div(uchar x, uchar y) {
    bool z = y == (uchar)0;
    uchar q = (uchar)(x / (z ? (uchar)1 : y));
    return z ? (uchar)0xFF : q;
}
static inline ushort mj_div(ushort x, ushort y) {
    bool z = y == (ushort)0;
    ushort q = (ushort)(x / (z ? (ushort)1 : y));
    return z ? (ushort)0xFFFF : q;
}
static inline uint mj_div(uint x, uint y) {
    bool z = y == 0u;
    uint q = x / (z ? 1u : y);
    return z ? 0xFFFFFFFFu : q;
}
static inline ulong mj_div(ulong x, ulong y) {
    bool z = y == 0ul;
    ulong q = x / (z ? 1ul : y);
    return z ? 0xFFFFFFFFFFFFFFFFul : q;
}
static inline float mj_f32_bits(uint b) {
    volatile uint v = b;
    return as_type<float>((uint)v);
}
static inline half mj_f16_bits(ushort b) {
    volatile ushort v = b;
    return as_type<half>((ushort)v);
}
static inline bfloat16_t mj_bf16_bits(ushort b) {
    volatile ushort v = b;
    return as_type<bfloat16_t>((ushort)v);
}
)";

namespace {

// ------------------------------------------------------------- environment
//
// msl_scan.py's module-level knobs, read once.  The plugin is the only engine
// in its process, so a function-local static is the same thing the Python's
// import-time read is.

struct MslFlags {
  bool enabled = true;
  bool debug = false;
  int64_t reg_limit = 16;
  int64_t coop_cap = 2200000;
  // A phase-2 divergence from msl_scan.py, measured: see the width cap below.
  int64_t coop_max_f = 1024;
  bool coop_pref = true;
  // 8 was 0.4.3's conservative bound ("F<=4 coop pocket unmeasured");
  // measured 2026-08-26 (topconfs16k regressions tc038/tc044/tc046, all
  // F=4 square cells): coop wins at every probed batch (4..64) and length
  // (256..1024) by 1.8-2.4x, so the bound now admits F=4.  F<4 stays
  // vector: a 2-thread threadgroup has no coop story, and no config with a
  // square F<4 cell has ever been measured to lose.
  int64_t coop_pref_min_f = 4;
  bool inlane_dots = true;
  int64_t pack_trigger = 30;
  bool wnorm = true;
  // bf16 dot weights of at most this many elements (per source) are fed to
  // the kernel as an f32 copy, materialized once per call instead of the
  // dot loop's per-element (float)W[off].  MEASURED OFF (2026-08-22): the
  // suspected in-loop conversion cost is zero on this compiler -- the
  // dumped tc106 bwd kernel runs 7.86us/launch in BOTH dtypes standalone,
  // and with the real bf16 cliff fixed (contended 16-bit scatter-add,
  // scatter_add_wide) the conversion measures neutral to -3% (tc146,
  // per-call astype overhead).  The knob remains for retesting on other
  // silicon/OS: METALJAX_MSL_BF16_WCONV=<max elems>, 0 = off.
  int64_t bf16_wconv = 0;
  std::string volatile_mode = "t";
  std::string t_decl = "  volatile uint t = t_;";
  // The MJDBG_* probes msl_scan.py carries, so an investigation can bisect a
  // plan the same way on either engine.
  bool no_hoist = false;
  bool no_nested = false;
  bool no_redreg = false;
  bool no_dsize = false;
};

bool EnvFlag(const char* name, bool dflt) {
  const char* v = std::getenv(name);
  if (v == nullptr) return dflt;
  return std::strcmp(v, "0") != 0;
}

bool EnvSet(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0';
}

int64_t EnvInt(const char* name, int64_t dflt) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return dflt;
  return std::strtoll(v, nullptr, 10);
}

const MslFlags& Flags() {
  static const MslFlags* f = [] {
    auto* out = new MslFlags();
    out->enabled = EnvFlag("METALJAX_MSL", true);
    const char* dbg = std::getenv("METALJAX_DEBUG");
    out->debug = dbg != nullptr && std::strcmp(dbg, "1") == 0;
    out->reg_limit = EnvInt("METALJAX_MSL_REG", 16);
    out->coop_cap = EnvInt("METALJAX_MSL_COOP_CAP", 2200000);
    out->coop_max_f = EnvInt("METALJAX_MSL_COOP_MAX_F", 1024);
    out->coop_pref = EnvFlag("METALJAX_MSL_COOP_PREF", true);
    out->coop_pref_min_f = EnvInt("METALJAX_MSL_COOP_MIN_F", 4);
    out->inlane_dots = EnvFlag("METALJAX_MSL_INLANE", true);
    out->pack_trigger = EnvInt("METALJAX_MSL_PACK_TRIGGER", 30);
    out->wnorm = EnvFlag("METALJAX_MSL_WNORM", true);
    out->bf16_wconv = EnvInt("METALJAX_MSL_BF16_WCONV", 0);
    const char* vol = std::getenv("METALJAX_MSL_VOLATILE");
    out->volatile_mode = vol == nullptr ? "t" : std::string(vol);
    if (out->volatile_mode == "1") out->volatile_mode = "t";
    // WORKAROUND for a Metal shader-compiler bug: multi-iteration kernel time
    // loops are miscompiled unless the counter is read through a volatile at
    // EVERY use (CLAUDE.md item 12c).  The weaker variants are kept only so a
    // future macOS can be retested with them.
    if (out->volatile_mode == "t")
      out->t_decl = "  volatile uint t = t_;";
    else if (out->volatile_mode == "tv")
      out->t_decl = "  volatile uint t__ = t_; uint t = t__;";
    else if (out->volatile_mode == "tmap")
      out->t_decl = "  uint t = tmap[t_];";
    else
      out->t_decl = "  uint t = t_;";
    out->no_hoist = EnvSet("MJDBG_NOHOIST");
    out->no_nested = EnvSet("MJDBG_NONESTED");
    out->no_redreg = EnvSet("MJDBG_NOREDREG");
    out->no_dsize = EnvSet("MJDBG_NODSIZE");
    return out;
  }();
  return *f;
}

// Test hook: emit deliberately invalid MSL so every generated kernel fails to
// build, exercising the executor's recovery.  Read per plan (not once), so a
// test can flip it on a live process.
bool ForceBuildFail() {
  const char* v = std::getenv("METALJAX_MSL_FORCE_BUILD_FAIL");
  return v != nullptr && std::strcmp(v, "1") == 0;
}

void Debug(const std::string& line) {
  if (Flags().debug) std::fprintf(stderr, "[metaljax] %s\n", line.c_str());
}

// ------------------------------------------------------------------ dtypes

const std::map<std::string, std::string>& MslDtypes() {
  // bf16 spells MLX's `bfloat16_t` (a typedef of the native MSL 3.1 `bfloat`
  // in the vendored build) rather than `bfloat` itself: mx::fast::metal_kernel
  // prepends MLX's kernel preamble (utils.h -> bf16.h + bf16_math.h), which
  // both defines the typedef and instantiates the metal:: math library for it
  // -- so the name works wherever MLX's own kernels do.  A DIVERGENCE from
  // msl_scan.py, whose table has no bf16 row at all: Stage 1 declines every
  // bf16 loop, and the 25x topconfs16k cliff (notes/topconfs16k-sweep-
  // 2026-08-22.md) is what that costs.
  static const auto* m = new std::map<std::string, std::string>{
      {"f32", "float"}, {"f16", "half"},    {"i32", "int"},
      {"i1", "bool"},   {"i64", "long"},    {"i16", "short"},
      {"i8", "char"},   {"ui64", "ulong"},  {"ui32", "uint"},
      {"ui16", "ushort"}, {"ui8", "uchar"}, {"bf16", "bfloat16_t"}};
  return *m;
}

// msl_scan.py `_dt`: the dtype name of an element type, refused when the
// generated kernel has no type for it (bf16 and complex are exactly that).
std::string Dt(mlir::Type t) {
  std::optional<std::string> name = TapeElementName(t);
  if (!name.has_value()) MslDecline("dtype <unknown>");
  if (MslDtypes().count(*name) == 0)
    MslDecline(absl::StrCat("dtype ", *name));
  return *name;
}

std::string Dt(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) MslDecline("a value that is not a ranked tensor");
  return Dt(t.getElementType());
}

MslShape ShapeOf(mlir::Value v) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) MslDecline("a value that is not a ranked tensor");
  MslShape out;
  for (int64_t d : t.getShape()) {
    if (d < 0) MslDecline("a dynamic dimension");
    out.push_back(d);
  }
  return out;
}

// ------------------------------------------------------------ small helpers

int64_t Numel(const MslShape& s) {
  int64_t n = 1;
  for (int64_t d : s) n *= d;
  return n;
}

MslShape Rowmajor(const MslShape& shape) {
  MslShape strides(shape.size(), 1);
  int64_t acc = 1;
  for (size_t i = shape.size(); i-- > 0;) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}

// msl_scan.py `_remap_strides`: strides after a reshape that only adds or
// drops size-1 dims.
MslShape RemapStrides(const MslShape& old_shape, const MslShape& old_strides,
                      const MslShape& new_shape) {
  std::vector<std::pair<int64_t, int64_t>> core;
  for (size_t i = 0; i < old_shape.size(); i++)
    if (old_shape[i] != 1) core.emplace_back(old_shape[i], old_strides[i]);
  MslShape out;
  size_t it = 0;
  for (int64_t d : new_shape) {
    if (d == 1) {
      out.push_back(0);
    } else {
      if (it >= core.size()) MslDecline("reshape strides");
      if (core[it].first != d) MslDecline("reshape strides");
      out.push_back(core[it].second);
      it++;
    }
  }
  return out;
}

// msl_scan.py `_bshape`.
MslShape Bshape(const MslShape& a, const MslShape& b) {
  MslShape ra(a), rb(b);
  while (ra.size() < rb.size()) ra.insert(ra.begin(), 1);
  while (rb.size() < ra.size()) rb.insert(rb.begin(), 1);
  MslShape out;
  for (size_t i = 0; i < ra.size(); i++) {
    if (ra[i] != rb[i] && ra[i] != 1 && rb[i] != 1)
      MslDecline(absl::StrCat("broadcast ", absl::StrJoin(a, ","), " vs ",
                              absl::StrJoin(b, ",")));
    out.push_back(std::max(ra[i], rb[i]));
  }
  return out;
}

std::string Join(const MslShape& s) { return absl::StrJoin(s, ","); }

// The lane dims a stacked per-step value contributes to the lane space
// (vector and coop modes), by the value's STRUCTURE.  The value is the
// (1, per-step...) block a dynamic_update_slice writes -- its lane dims sit
// between the step dim and the register dim -- unless the unit-dim squeeze
// already dropped the step dim, in which case they are everything but the
// register dim.  A SymStack is a small tensor assembled from static-index
// update slices (a nested loop unrolled symbolically leaves one part per
// iteration): its stack axis is a PART index, written as a constant offset
// per part, not a lane coordinate, so its lane dims are its parts' and the
// stack axis contributes nothing.
//
// Counting the stack axis put lrnn's forward loop -- state (B, F), residual
// stacks (reps, B, F) -- on a (reps, B) lane space: reps-fold redundant
// threads whose leading coordinate no expression read.  It was also what
// kept `MslPlanned::LaneScalar` from being sound in 2-D lane spaces: on that
// space the (B, F) state with B == F == reps looked exactly like one scalar
// per lane, which is why 2125c96 guarded 1-D lane spaces only.
//
// Both contributions are matched against the lane space built so far: a
// value whose dims are already a suffix of it is one scalar per lane
// (`MslLaneSuffix`, the emitter's `LaneScalar`), has no register dim, and
// contributes nothing new -- reading its trailing lane dim as a register
// would leave its other lane dims to collide with the space (a (3, 4)
// per-lane scalar under lane (3, 4) contributed (3,), which is not (4,)).
MslShape StackedLaneDims(const MslShape& lane, const Sym* v) {
  if (v->kind == SymKind::kStack) {
    MslShape out(lane);
    for (const auto& kv : v->parts)
      out = Bshape(out, StackedLaneDims(out, kv.second));
    return out;
  }
  const MslShape& vs = v->shape;
  if (vs.size() < 2 || MslLaneSuffix(lane, vs)) return {};
  const bool step_dim = vs[0] == 1;
  return MslShape(vs.begin() + (step_dim ? 1 : 0), vs.end() - 1);
}

// A (lane..., reg) value's lane dims -- or none, when the value is one
// scalar per lane already accounted for.
MslShape ValueLaneDims(const MslShape& lane, const MslShape& shape) {
  if (shape.empty() || MslLaneSuffix(lane, shape)) return {};
  return MslShape(shape.begin(), shape.end() - 1);
}

bool IsZeroConst(const Sym* s) {
  return s != nullptr && s->kind == SymKind::kConst && s->dval == 0.0;
}

// ...and a constant whose bits are all zero: +0 for a float.  `IsZeroConst`
// says yes to -0.0 too (-0.0 == 0.0), which is right where the analysis asks
// for an additive identity's VALUE and wrong where the kernel then writes
// `(T)0` in the constant's place: a pad or a reduction's init must be the
// constant itself, and -0.0 is not +0 (jnp.pad(x, constant_values=-0.0)
// read +0 in every padded slot until 0.12.0).
bool IsPlusZeroConst(const Sym* s) {
  return IsZeroConst(s) && !std::signbit(s->dval);
}

bool MslFloatDt(const std::string& d) {
  return d == "f32" || d == "f16" || d == "bf16";
}

// Whether `s` reads an f32 SUBNORMAL constant anywhere below it.  Metal's
// shader compiler flushes one, so a kernel dividing by such a value divides
// by zero; the interpreted body is where the subnormal-divisor fold
// (metal_lowering.cc `LowerDivideFold`) computes what XLA:CPU does, so a
// divide like that keeps the loop off the kernel (unless
// METALJAX_SUBNORMAL_DIV_FOLD=0 turned the fold off: then both divide alike).
const bool kSubnormalDivFold = [] {
  const char* v = std::getenv("METALJAX_SUBNORMAL_DIV_FOLD");
  return v == nullptr || std::string(v) != "0";
}();

// Every Sym `root` reads, itself included, until `visit` returns true
// (which this then returns).
bool AnySymBelow(const Sym* root,
                 const std::function<bool(const Sym*)>& visit) {
  llvm::DenseSet<const Sym*> seen;
  std::vector<const Sym*> stack{root};
  while (!stack.empty()) {
    const Sym* s = stack.back();
    stack.pop_back();
    if (s == nullptr || !seen.insert(s).second) continue;
    if (visit(s)) return true;
    stack.insert(stack.end(), s->args.begin(), s->args.end());
    stack.push_back(s->inner);
    stack.push_back(s->data);
    stack.push_back(s->weight);
  }
  return false;
}

bool ReadsSubnormalF32(const Sym* root) {
  return AnySymBelow(root, [](const Sym* s) {
    return s->kind == SymKind::kConst && s->dtype == "f32" &&
           std::fpclassify(static_cast<float>(s->dval)) == FP_SUBNORMAL;
  });
}

std::string RoleStr(const MslRole& r) {
  switch (r.kind) {
    case RoleKind::kData: return absl::StrCat("d", r.idx);
    case RoleKind::kReg: return "reg";
    case RoleKind::kOne: return "one";
    case RoleKind::kC: return "c";
    default: return "D";
  }
}

// msl_scan.py `_dump`, for the decline messages that carry one.
std::string Dump(const Sym* s) {
  if (s == nullptr) return "None";
  switch (s->kind) {
    case SymKind::kAccRed:
      return absl::StrCat("ACCRED[dims=", absl::StrJoin(s->dims, ","), "](",
                          Dump(s->inner), ")");
    case SymKind::kPerm:
      return absl::StrCat("PERM", absl::StrJoin(s->perm, ","), "(",
                          Dump(s->inner), ")");
    case SymKind::kElem: {
      std::string nm = s->op;
      const size_t dot = nm.rfind('.');
      if (dot != std::string::npos) nm = nm.substr(dot + 1);
      std::vector<std::string> args;
      for (const Sym* a : s->args) args.push_back(Dump(a));
      return absl::StrCat(nm, Join(s->shape), "(", absl::StrJoin(args, ","),
                          ")");
    }
    case SymKind::kAccDot:
      return absl::StrCat("ACC", Join(s->shape), "perm",
                          absl::StrJoin(s->perm, ","));
    case SymKind::kLeaf: {
      const char* k = s->leaf == LeafKind::kRead      ? "read"
                      : s->leaf == LeafKind::kWhole   ? "whole"
                      : s->leaf == LeafKind::kArg     ? "arg"
                                                      : "updated";
      return absl::StrCat(k, Join(s->shape), "st", Join(s->strides), "@",
                          s->source.kind == SrcKind::kCarry
                              ? absl::StrCat("carry", s->source.carry)
                              : (s->source.kind == SrcKind::kFree ? "free"
                                                                  : "hoist"));
    }
    case SymKind::kConst:
      return absl::StrCat("c", s->dval);
    case SymKind::kDot:
      return absl::StrCat("DOT", Join(s->shape));
    case SymKind::kCounter: return "SymCounter";
    case SymKind::kPad: return "SymPad";
    case SymKind::kStack: return "SymStack";
    case SymKind::kIota: return "SymIota";
    case SymKind::kRedReg: return "SymRedReg";
  }
  return "Sym";
}

const char* KindName(const Sym* s) {
  switch (s->kind) {
    case SymKind::kCounter: return "SymCounter";
    case SymKind::kConst: return "SymConst";
    case SymKind::kLeaf: return "SymLeaf";
    case SymKind::kElem: return "SymElem";
    case SymKind::kDot: return "SymDot";
    case SymKind::kPerm: return "SymPerm";
    case SymKind::kPad: return "SymPad";
    case SymKind::kStack: return "SymStack";
    case SymKind::kIota: return "SymIota";
    case SymKind::kRedReg: return "SymRedReg";
    case SymKind::kAccRed: return "SymAccRed";
    case SymKind::kAccDot: return "SymAccDot";
  }
  return "Sym";
}

// ---------------------------------------------------------- attribute reads

std::vector<int64_t> I64List(mlir::Operation* op, llvm::StringRef name) {
  if (auto arr = op->getAttrOfType<mlir::DenseI64ArrayAttr>(name))
    return std::vector<int64_t>(arr.asArrayRef().begin(),
                                arr.asArrayRef().end());
  if (auto den = op->getAttrOfType<mlir::DenseIntElementsAttr>(name)) {
    std::vector<int64_t> out;
    for (const llvm::APInt& v : den.getValues<llvm::APInt>())
      out.push_back(v.getSExtValue());
    return out;
  }
  MslDecline(absl::StrCat("attribute ", std::string(name)));
}

int64_t IntAttr(mlir::Operation* op, llvm::StringRef name) {
  if (auto a = op->getAttrOfType<mlir::IntegerAttr>(name))
    return a.getValue().getSExtValue();
  MslDecline(absl::StrCat("attribute ", std::string(name)));
}

// msl_scan.py `_const_scalar`: the single value of a splat / rank-0 dense
// constant, never decoding the whole tensor.
struct ConstVal {
  double dval = 0.0;
  int64_t ival = 0;
  bool uns = false;
  // A float constant's own bit pattern in its element type (`Sym::fbits`).
  uint64_t fbits = 0;
  bool has_fbits = false;
};

// Every field of a constant Sym, for the rewrites that rebuild one.
ConstVal ConstOf(const Sym* s) {
  ConstVal v;
  v.dval = s->dval;
  v.ival = s->ival;
  v.uns = s->uns;
  v.fbits = s->fbits;
  v.has_fbits = s->has_fbits;
  return v;
}

ConstVal ConstScalar(mlir::DenseElementsAttr attr, mlir::Type element) {
  ConstVal out;
  if (attr.getNumElements() == 0) return out;
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(element)) {
    llvm::APInt v = attr.isSplat() ? attr.getSplatValue<llvm::APInt>()
                                   : *attr.getValues<llvm::APInt>().begin();
    if (it.isUnsigned() || it.getWidth() == 1) {
      out.uns = it.getWidth() > 32;
      out.ival = static_cast<int64_t>(v.getZExtValue());
      out.dval = static_cast<double>(v.getZExtValue());
    } else {
      out.ival = v.getSExtValue();
      out.dval = static_cast<double>(out.ival);
    }
    return out;
  }
  if (mlir::isa<mlir::FloatType>(element)) {
    llvm::APFloat v = attr.isSplat() ? attr.getSplatValue<llvm::APFloat>()
                                     : *attr.getValues<llvm::APFloat>().begin();
    // The bits BEFORE the widening to double, which keeps a NaN's payload
    // only up to a shift (and its quiet bit not at all for a signalling one).
    out.fbits = v.bitcastToAPInt().getZExtValue();
    out.has_fbits = true;
    bool lost = false;
    v.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven,
              &lost);
    out.dval = v.convertToDouble();
    out.ival = static_cast<int64_t>(out.dval);
    return out;
  }
  MslDecline("constant element type");
}

// ------------------------------------------------------------- Sym builders

}  // namespace

namespace {

// A counter's dtype is "int" (an i32 induction variable, and the 32-bit
// arithmetic folded off it) or "long" (an i64 one, under jax_enable_x64):
// the width its value WRAPS at, as XLA's integer arithmetic does.
Sym* MakeCounter(SymArena& a, int64_t ca, int64_t cb, int64_t base,
                 const std::string& dtype = "int") {
  Sym* s = a.make(SymKind::kCounter);
  s->a = ca;
  s->b = cb;
  s->base = base;
  s->dtype = dtype;
  return s;
}

Sym* MakeConst(SymArena& a, const ConstVal& v, const std::string& dtype,
               const MslShape& shape = {}) {
  Sym* s = a.make(SymKind::kConst);
  s->dval = v.dval;
  s->ival = v.ival;
  s->uns = v.uns;
  s->fbits = v.fbits;
  s->has_fbits = v.has_fbits;
  s->dtype = dtype;
  s->shape = shape;
  return s;
}

Sym* MakeIntConst(SymArena& a, int64_t v, const std::string& dtype,
                  const MslShape& shape = {}) {
  ConstVal c;
  c.ival = v;
  c.dval = static_cast<double>(v);
  return MakeConst(a, c, dtype, shape);
}

Sym* MakeLeaf(SymArena& a, LeafKind kind, const MslShape& shape,
              const std::string& dtype, const MslSrc& src) {
  Sym* s = a.make(SymKind::kLeaf);
  s->leaf = kind;
  s->shape = shape;
  s->dtype = dtype;
  s->source = src;
  s->strides = Rowmajor(shape);
  return s;
}

Sym* MakeElem(SymArena& a, const std::string& op, std::vector<Sym*> args,
              const std::string& dtype, const MslShape& shape,
              const std::string& extra = "") {
  Sym* s = a.make(SymKind::kElem);
  s->op = op;
  s->args = std::move(args);
  s->dtype = dtype;
  s->shape = shape;
  s->extra = extra;
  return s;
}

Sym* MakeDot(SymArena& a, Sym* data, Sym* weight, std::vector<MslRole> roles,
             std::vector<MslRole> widx, int64_t csize, int64_t dsize,
             const std::string& dtype, const MslShape& shape) {
  Sym* s = a.make(SymKind::kDot);
  s->data = data;
  s->weight = weight;
  s->roles = std::move(roles);
  s->widx = std::move(widx);
  s->csize = csize;
  s->dsize = dsize;
  s->dtype = dtype;
  s->shape = shape;
  return s;
}

Sym* MakePerm(SymArena& a, Sym* inner, const std::vector<int64_t>& perm) {
  Sym* s = a.make(SymKind::kPerm);
  s->inner = inner;
  s->perm = perm;
  for (int64_t p : perm) s->shape.push_back(inner->shape[p]);
  s->dtype = inner->dtype;
  return s;
}

Sym* MakePad(SymArena& a, Sym* inner, int64_t lo, int64_t n,
             const MslShape& shape) {
  Sym* s = a.make(SymKind::kPad);
  s->inner = inner;
  s->lo = lo;
  s->n = n;
  s->shape = shape;
  s->dtype = inner->dtype;
  return s;
}

Sym* MakeStack(SymArena& a, Sym* base, std::map<int64_t, Sym*> parts,
               const MslShape& shape, const std::string& dtype,
               int64_t axis = 0) {
  Sym* s = a.make(SymKind::kStack);
  s->sbase = base;
  s->parts = std::move(parts);
  s->axis = axis;
  s->shape = shape;
  s->dtype = dtype;
  return s;
}

Sym* MakeIota(SymArena& a, int64_t axis, int64_t start, const MslShape& shape,
              const std::string& dtype) {
  Sym* s = a.make(SymKind::kIota);
  s->axis = axis;
  s->start = start;
  s->shape = shape;
  s->dtype = dtype;
  return s;
}

// `rmap` (Sym::rmap): which inner dim each dim of `shape` is.  Omitted, the
// value is the reduce itself, `shape == inner.shape[:-1]` dim for dim; a
// shape that is not that has no known map, and every dim reads as unmapped
// (-2), which the vector emitter declines.
Sym* MakeRedReg(SymArena& a, Sym* inner, const MslShape& shape,
                const std::string& dtype,
                const std::vector<int64_t>* rmap = nullptr) {
  Sym* s = a.make(SymKind::kRedReg);
  s->inner = inner;
  s->shape = shape;
  s->dtype = dtype;
  if (rmap != nullptr) {
    s->rmap = *rmap;
  } else {
    const MslShape& is = inner->shape;
    const bool direct =
        !is.empty() && shape.size() + 1 == is.size() &&
        std::equal(shape.begin(), shape.end(), is.begin());
    for (size_t i = 0; i < shape.size(); i++)
      s->rmap.push_back(direct ? static_cast<int64_t>(i) : -2);
  }
  return s;
}

// A kRedReg's map after a reshape that only inserts or drops unit dims: the
// non-unit dims keep their order (and their map entries), unit dims map to
// nothing.
std::vector<int64_t> RedRegReshapedMap(const Sym* x, const MslShape& out) {
  std::vector<int64_t> nz;
  for (size_t i = 0; i < x->shape.size(); i++)
    if (x->shape[i] != 1) nz.push_back(x->rmap[i]);
  std::vector<int64_t> m;
  size_t k = 0;
  for (int64_t d : out) m.push_back(d != 1 && k < nz.size() ? nz[k++] : -1);
  return m;
}

Sym* MakeAccRed(SymArena& a, Sym* inner, const std::vector<int64_t>& dims,
                const MslShape& shape, const std::string& dtype,
                const std::vector<int64_t>* perm = nullptr) {
  Sym* s = a.make(SymKind::kAccRed);
  s->inner = inner;
  s->dims = dims;
  s->shape = shape;
  s->dtype = dtype;
  if (perm != nullptr) {
    s->perm = *perm;
  } else {
    for (size_t i = 0; i < shape.size(); i++)
      s->perm.push_back(static_cast<int64_t>(i));
  }
  return s;
}

Sym* MakeAccDot(SymArena& a, Sym* lhs, Sym* rhs,
                const std::vector<std::vector<int64_t>>& dims4,
                const MslShape& shape, const std::string& dtype,
                const std::vector<int64_t>* perm = nullptr) {
  Sym* s = a.make(SymKind::kAccDot);
  s->lhs = lhs;
  s->rhs = rhs;
  s->dims4 = dims4;
  s->shape = shape;
  s->dtype = dtype;
  if (perm != nullptr) {
    s->perm = *perm;
  } else {
    for (size_t i = 0; i < shape.size(); i++)
      s->perm.push_back(static_cast<int64_t>(i));
  }
  return s;
}

// msl_scan.py `_clone_leafish`.
Sym* CloneLeafish(SymArena& a, const Sym* x) {
  if (x->kind == SymKind::kLeaf) {
    Sym* s = a.make(SymKind::kLeaf);
    *s = *x;
    return s;
  }
  if (x->kind == SymKind::kElem) {
    Sym* s = a.make(SymKind::kElem);
    *s = *x;
    return s;
  }
  MslDecline(absl::StrCat("reshape of ", KindName(x)));
}

// msl_scan.py `_transpose_sym`: a transpose commutes with elementwise ops, so
// push it down to the leaves; anything else defers as a SymPerm.
Sym* TransposeSym(SymArena& a, Sym* x, const std::vector<int64_t>& perm) {
  auto permuted = [&](const MslShape& s) {
    MslShape out;
    for (int64_t p : perm) out.push_back(s[p]);
    return out;
  };
  // An accumulator's `perm` has the rank of its reduce / einsum result;
  // `Reshaped` (unit dims in or out) changes the shape and keeps the perm,
  // so a transpose of a reshaped accumulator would index the perm out of
  // range -- a decline (not demonstrated: jax's own forms move such
  // accumulations out of the loop before msl_scan sees them; round 4's
  // audit, UB hygiene).
  if ((x->kind == SymKind::kAccRed || x->kind == SymKind::kAccDot) &&
      x->perm.size() != perm.size())
    MslDecline(absl::StrCat("transpose of a reshaped accumulator ",
                            Join(x->shape)));
  switch (x->kind) {
    case SymKind::kAccRed: {
      std::vector<int64_t> np;
      for (int64_t p : perm) np.push_back(x->perm[p]);
      return MakeAccRed(a, x->inner, x->dims, permuted(x->shape), x->dtype,
                        &np);
    }
    case SymKind::kAccDot: {
      std::vector<int64_t> np;
      for (int64_t p : perm) np.push_back(x->perm[p]);
      return MakeAccDot(a, x->lhs, x->rhs, x->dims4, permuted(x->shape),
                        x->dtype, &np);
    }
    case SymKind::kDot: {
      // The roles move with the dims; the value is still computed from the
      // data's layout, so the emitters decline a dot whose roles no longer
      // match it (`CheckDotView`).
      std::vector<MslRole> roles;
      for (int64_t p : perm) roles.push_back(x->roles[p]);
      return MakeDot(a, x->data, x->weight, roles, x->widx, x->csize, x->dsize,
                     x->dtype, permuted(x->shape));
    }
    case SymKind::kLeaf: {
      Sym* out = CloneLeafish(a, x);
      out->shape = permuted(x->shape);
      MslShape st;
      for (int64_t p : perm) st.push_back(x->strides[p]);
      out->strides = st;
      return out;
    }
    case SymKind::kConst: {
      ConstVal v = ConstOf(x);
      return MakeConst(a, v, x->dtype, permuted(x->shape));
    }
    case SymKind::kCounter:
      return x;
    case SymKind::kPerm: {
      std::vector<int64_t> np;
      for (int64_t p : perm) np.push_back(x->perm[p]);
      return MakePerm(a, x->inner, np);
    }
    case SymKind::kRedReg: {
      // The dims move, and their map entries with them: the emitter checks
      // the result still sits on its inner's lane coordinates.
      std::vector<int64_t> m;
      for (int64_t p : perm) m.push_back(x->rmap[p]);
      return MakeRedReg(a, x->inner, permuted(x->shape), x->dtype, &m);
    }
    case SymKind::kElem: {
      const size_t n = x->shape.size();
      std::vector<Sym*> args;
      for (Sym* arg : x->args) {
        const MslShape& ashape = arg->shape;
        bool all_one = true;
        for (int64_t d : ashape) all_one = all_one && d == 1;
        if (ashape.empty() || all_one) {
          args.push_back(arg);
          continue;
        }
        const size_t k = n - ashape.size();
        Sym* a2 = arg;
        if (k != 0) {
          // Expand right-aligned args to full rank so the perm applies.
          if (arg->kind == SymKind::kLeaf) {
            a2 = CloneLeafish(a, arg);
            MslShape s(k, 1), st(k, 0);
            s.insert(s.end(), ashape.begin(), ashape.end());
            st.insert(st.end(), arg->strides.begin(), arg->strides.end());
            a2->shape = s;
            a2->strides = st;
          } else if (arg->kind == SymKind::kConst) {
            MslShape s(k, 1);
            s.insert(s.end(), ashape.begin(), ashape.end());
            ConstVal v = ConstOf(arg);
            a2 = MakeConst(a, v, arg->dtype, s);
          } else if (arg->kind == SymKind::kIota) {
            MslShape s(k, 1);
            s.insert(s.end(), ashape.begin(), ashape.end());
            a2 = MakeIota(a, arg->axis + static_cast<int64_t>(k), arg->start, s,
                          arg->dtype);
          } else {
            return MakePerm(a, x, perm);
          }
        }
        args.push_back(TransposeSym(a, a2, perm));
      }
      return MakeElem(a, x->op, args, x->dtype, permuted(x->shape), x->extra);
    }
    default:
      return MakePerm(a, x, perm);
  }
}

// msl_scan.py `_contains_accdot`.
bool ContainsAccDot(Sym* root) {
  std::vector<Sym*> stack{root};
  llvm::DenseSet<const Sym*> seen;
  while (!stack.empty()) {
    Sym* s = stack.back();
    stack.pop_back();
    if (s == nullptr || !seen.insert(s).second) continue;
    if (s->kind == SymKind::kAccDot || s->kind == SymKind::kAccRed) return true;
    if (s->kind == SymKind::kElem) {
      for (Sym* a : s->args) stack.push_back(a);
    } else if (s->kind == SymKind::kDot) {
      stack.push_back(s->data);
    } else if (s->kind == SymKind::kPad || s->kind == SymKind::kPerm ||
               s->kind == SymKind::kRedReg) {
      stack.push_back(s->inner);
    }
  }
  return false;
}

// msl_scan.py `_collect_dots`.
std::vector<Sym*> CollectDots(const std::vector<Sym*>& roots) {
  llvm::DenseSet<const Sym*> seen;
  std::vector<Sym*> stack(roots), out;
  while (!stack.empty()) {
    Sym* s = stack.back();
    stack.pop_back();
    if (s == nullptr || !seen.insert(s).second) continue;
    if (s->kind == SymKind::kDot) {
      out.push_back(s);
      stack.push_back(s->data);
    } else if (s->kind == SymKind::kElem) {
      for (Sym* a : s->args) stack.push_back(a);
    } else if (s->kind == SymKind::kPad) {
      stack.push_back(s->inner);
    }
  }
  return out;
}

// msl_scan.py `_needs_registers`: register-resident constructs scalar mode
// cannot emit.  The `parts.values()` half is load-bearing -- iterating the
// dict yields KEYS, and the bug that came of it lost plans silently.
bool NeedsRegisters(const std::vector<Sym*>& roots) {
  llvm::DenseSet<const Sym*> seen;
  std::vector<Sym*> stack(roots);
  while (!stack.empty()) {
    Sym* s = stack.back();
    stack.pop_back();
    if (s == nullptr || !seen.insert(s).second) continue;
    if (s->kind == SymKind::kRedReg || s->kind == SymKind::kPad) return true;
    if (s->kind == SymKind::kElem) {
      for (Sym* a : s->args) stack.push_back(a);
    } else if (s->kind == SymKind::kStack) {
      stack.push_back(s->sbase);
      for (const auto& kv : s->parts) stack.push_back(kv.second);
    }
  }
  return false;
}

// msl_scan.py `_match_accum`: state' = state + a sum of cross-lane
// accumulators.
bool MatchAccum(Sym* s, int64_t pos, std::vector<Sym*>* out) {
  std::vector<Sym*> terms;
  std::function<void(Sym*)> flatten = [&](Sym* x) {
    if (x->kind == SymKind::kElem && x->op == "stablehlo.add") {
      for (Sym* a : x->args) flatten(a);
    } else {
      terms.push_back(x);
    }
  };
  flatten(s);
  std::vector<Sym*> carry, accs, rest;
  for (Sym* t : terms) {
    const bool is_carry = t->kind == SymKind::kLeaf &&
                          t->leaf == LeafKind::kArg &&
                          t->source.kind == SrcKind::kCarry &&
                          t->source.carry == pos &&
                          t->strides == Rowmajor(t->shape);
    const bool is_acc =
        t->kind == SymKind::kAccDot || t->kind == SymKind::kAccRed;
    if (is_carry) {
      carry.push_back(t);
    } else if (is_acc) {
      accs.push_back(t);
    } else if (!IsZeroConst(t)) {
      rest.push_back(t);
    }
  }
  if (carry.size() == 1 && !accs.empty() && rest.empty()) {
    *out = accs;
    return true;
  }
  return false;
}

// `MatchAccum` for an accumulator carry that is NOT f32 (bf16): there the
// post-kernel arithmetic must round as the program does, so the add tree's
// SHAPE matters and is kept.  Accepted: a left-deep chain
// `((carry + G1) + G2) + ...` (either operand order at each add), where each
// group G is itself a left-deep chain of terms -- cross-lane dots
// (`kAccDot`), cross-lane reduces (`kAccRed`, a bias gradient) and +0
// constants: `(0 + A) + B` is how jax's transpose sums the cotangents of a
// weight used twice, and `0 + A` is not A on a -0.  A -0 constant is an
// exact identity of the add (x + -0 == x for every x, -0 included) and is
// dropped.  The encoding (`MslPlanned::acc_groups`, which the runtime reads)
// is [ngroups, then per group: nitems, items...] with item 1 = the next term
// of `out` and 0 = a +0.
// Per step the program computes every dot in f32 and rounds it to the
// carry's dtype (XLA's dot), folds a reduce from its +0 init, rounding each
// partial sum -- in index order up to 32 reduced elements, as a 32-wide tree
// past that (XLA:CPU's TreeReductionRewriter; `MslPlan::xla_cpu_reduce`) --
// adds a group's items in order in that dtype, and adds each
// group onto the carry in that dtype -- `MslPlan::run`'s exact
// accumulation does the same.  Anything else (a nonzero constant, a group
// that is not left-deep, a carry inside a group) is refused, and the loop
// declines ("acc-dot outside accumulator update").
bool MatchAccumExact(Sym* s, int64_t pos, std::vector<Sym*>* out,
                     std::vector<int>* enc) {
  auto is_carry = [&](const Sym* t) {
    return t->kind == SymKind::kLeaf && t->leaf == LeafKind::kArg &&
           t->source.kind == SrcKind::kCarry && t->source.carry == pos &&
           t->strides == Rowmajor(t->shape);
  };
  auto is_add = [](const Sym* t) {
    return t->kind == SymKind::kElem && t->op == "stablehlo.add" &&
           t->args.size() == 2;
  };
  auto is_acc = [](const Sym* t) {
    return t->kind == SymKind::kAccDot || t->kind == SymKind::kAccRed;
  };
  auto is_pzero = [](const Sym* t) { return IsPlusZeroConst(t); };
  auto is_nzero = [](const Sym* t) {
    return IsZeroConst(t) && std::signbit(t->dval);
  };
  // One group as a left-deep chain: items (1 term, 0 a +0) and its terms.
  struct Group {
    std::vector<int> items;
    std::vector<Sym*> terms;
  };
  std::function<bool(Sym*, Group*)> group = [&](Sym* t, Group* g) -> bool {
    if (is_acc(t)) {
      g->items.push_back(1);
      g->terms.push_back(t);
      return true;
    }
    if (is_pzero(t)) {
      g->items.push_back(0);
      return true;
    }
    if (!is_add(t)) return false;
    for (int side = 0; side < 2; side++) {
      Sym* leaf = t->args[1 - side];
      Sym* rest = t->args[side];
      if (is_nzero(leaf)) return group(rest, g);
      if (!(is_acc(leaf) || is_pzero(leaf))) continue;
      Group sub;
      if (!group(rest, &sub)) continue;
      sub.items.push_back(is_acc(leaf) ? 1 : 0);
      if (is_acc(leaf)) sub.terms.push_back(leaf);
      *g = std::move(sub);
      return true;
    }
    return false;
  };
  std::vector<Group> chain;
  std::function<bool(Sym*)> walk = [&](Sym* t) -> bool {
    if (is_carry(t)) return true;
    if (!is_add(t)) return false;
    for (int side = 0; side < 2; side++) {
      if (is_nzero(t->args[1 - side])) return walk(t->args[side]);
      Group g;
      if (group(t->args[1 - side], &g) && walk(t->args[side])) {
        chain.push_back(std::move(g));
        return true;
      }
    }
    return false;
  };
  if (!walk(s) || chain.empty()) return false;
  enc->push_back(static_cast<int>(chain.size()));
  bool any_term = false;
  for (Group& g : chain) {
    enc->push_back(static_cast<int>(g.items.size()));
    enc->insert(enc->end(), g.items.begin(), g.items.end());
    out->insert(out->end(), g.terms.begin(), g.terms.end());
    any_term = any_term || !g.terms.empty();
  }
  return any_term;
}

}  // namespace

// ============================================================== the analyzer
//
// msl_scan.py's `_Analyzer`: symbolically evaluates a loop body block into Sym
// expressions.

namespace {

class MslAnalyzer {
 public:
  MslAnalyzer(const MslEnv& env, SymArena& arena, mlir::Block& body,
              int64_t counter_pos, int64_t trip, int64_t start,
              bool no_inlane_dot, MslPlanned::Fired* fired)
      : env_(env), arena_(arena), body_(body), counter_pos_(counter_pos),
        trip_(trip), start_(start), no_inlane_dot_(no_inlane_dot),
        fired_(fired) {}

  using Env = llvm::DenseMap<mlir::Value, Sym*>;

  std::vector<Sym*> Analyze();

  // Everything Plan.__init__ reads off the analyzer afterwards.
  std::set<int64_t> counter_seeded;
  std::set<int64_t> hoisted_read_srcs;
  llvm::DenseMap<const Sym*, std::pair<Sym*, Sym*>> updates;
  bool inlane_fired = false;
  // The divisor of every f32 divide in the body (what the plan checks
  // against `MslEnv::subnormal_f32` once it knows the passthrough carries).
  std::vector<const Sym*> f32_divisors;

  // Used by Plan.__init__'s `_squeeze_units`.
  Sym* DropDim(Sym* s, int64_t axis);

 private:
  Sym* Lookup(Env& env, mlir::Value v);
  std::vector<Sym*> EvalBlock(mlir::Block& block, Env& env);
  bool TryHoist(mlir::Operation* o, Env& env,
                const llvm::DenseSet<mlir::Value>& block_args,
                std::vector<Sym*>* out);
  std::vector<Sym*> EvalOp(mlir::Operation* o, Env& env);

  bool Varies(const Sym* s, int64_t axis);
  Sym* SqueezeAxis(Sym* s, int64_t axis);
  Sym* ReduceAsDot(Sym* x, const std::vector<int64_t>& dims,
                   const MslShape& out_shape);
  Sym* DotGeneral(mlir::Operation* o, const std::vector<Sym*>& ins);
  Sym* InlaneDot(Sym* lhs, Sym* rhs,
                 const std::vector<std::vector<int64_t>>& dims4,
                 const MslShape& shape, const std::string& rdt);
  Sym* CounterArith(const std::string& name, Sym* a, Sym* b);
  Sym* Sliced(Sym* x, const std::vector<int64_t>& starts,
              const MslShape& sizes);
  Sym* Reshaped(Sym* x, const MslShape& out_shape);
  Sym* Broadcasted(Sym* x, const MslShape& out_shape,
                   const std::vector<int64_t>& dims);
  static std::optional<int64_t> StaticIndex(const Sym* sym);
  static std::optional<int64_t> DsStaticIndex(const Sym* sym);
  std::pair<int64_t, int64_t> CounterRows(const Sym* idx, int64_t dim,
                                          const char* what) const;
  Sym* DynamicSlice(mlir::Operation* o, const std::vector<Sym*>& ins);
  Sym* DynamicUpdate(mlir::Operation* o, const std::vector<Sym*>& ins);

  const MslEnv& env_;
  SymArena& arena_;
  mlir::Block& body_;
  int64_t counter_pos_;
  // The loop's trip count and the counter's first value (a plan is built,
  // and cached, per (body, trip, start)): what a counter-indexed row is
  // checked against (`CounterRows`).
  int64_t trip_, start_;
  bool no_inlane_dot_;
  MslPlanned::Fired* fired_;
  llvm::DenseSet<mlir::Value> hoist_ok_;
};

std::vector<Sym*> MslAnalyzer::Analyze() {
  Env env;
  int64_t i = 0;
  for (mlir::BlockArgument arg : body_.getArguments()) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(arg.getType());
    if (!t) MslDecline("a carry that is not a ranked tensor");
    const MslShape shape = ShapeOf(arg);
    // ONLY the induction variable becomes a SymCounter.  `counter_pos_` is
    // the carry `_analyze_counted` PROVED is the counter by dataflow: the
    // cond compares it (`arg_k < N`) and the body returns `arg_k + 1`, so at
    // iteration t it holds `start + t` -- which is exactly the value a
    // SymCounter denotes and the emitters bake in as `a*(t+start)+b`.
    //
    // Every other carry holds a value the kernel can only learn at run time,
    // whatever its dtype or rank.  Seeding every i32/i64 SCALAR carry as a
    // counter too (as msl_scan.py did, and this port faithfully copied)
    // claimed "this carry equals the loop index" for carries with no such
    // relationship, and nothing downstream rechecked the claim: a scalar
    // `int32` carry the body returns UNCHANGED read back inside the kernel
    // as 0, 1, 2, ... instead of its own value, and never became a kernel
    // input at all.  A silent wrong answer, not a decline.
    if (i == counter_pos_) {
      env[arg] = MakeCounter(arena_, 1, 0, i, Dt(arg) == "i64" ? "long" : "int");
      counter_seeded.insert(i);
    } else {
      MslSrc src;
      src.kind = SrcKind::kCarry;
      src.carry = i;
      env[arg] = MakeLeaf(arena_, LeafKind::kArg, shape, Dt(arg), src);
    }
    i++;
  }
  return EvalBlock(body_, env);
}

Sym* MslAnalyzer::Lookup(Env& env, mlir::Value v) {
  auto it = env.find(v);
  if (it != env.end()) return it->second;
  // Captured from an enclosing scope.  Splat constants fold to SymConst (jax
  // hoists e.g. the loop increment out of the body); anything else is a
  // loop-invariant tensor input.
  Sym* s = nullptr;
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!t) MslDecline("a value that is not a ranked tensor");
  if (mlir::Operation* o = v.getDefiningOp()) {
    if (o->getName().getStringRef() == "stablehlo.constant") {
      auto attr = mlir::dyn_cast<mlir::DenseElementsAttr>(o->getAttr("value"));
      if (attr && (attr.isSplat() || t.getRank() == 0)) {
        s = MakeConst(arena_, ConstScalar(attr, t.getElementType()),
                      Dt(t.getElementType()), ShapeOf(v));
      }
    }
  }
  if (s == nullptr) {
    MslSrc src;
    src.kind = SrcKind::kFree;
    src.value = v;
    s = MakeLeaf(arena_, LeafKind::kWhole, ShapeOf(v), Dt(v), src);
  }
  env[v] = s;
  return s;
}

std::vector<Sym*> MslAnalyzer::EvalBlock(mlir::Block& block, Env& env) {
  llvm::DenseSet<mlir::Value> block_args;
  for (mlir::BlockArgument a : block.getArguments()) block_args.insert(a);
  std::vector<Sym*> result;
  bool have_result = false;
  for (mlir::Operation& op : block) {
    mlir::Operation* o = &op;
    const llvm::StringRef name = o->getName().getStringRef();
    if (name == "func.return" || name == "stablehlo.return") {
      for (mlir::Value v : o->getOperands()) result.push_back(Lookup(env, v));
      have_result = true;
      break;
    }
    std::vector<Sym*> outs;
    try {
      outs = EvalOp(o, env);
    } catch (const MslUnsupported&) {
      // The op cannot be symified: it may still be loop-invariant, in which
      // case the plan reads its value as a whole tensor.  Otherwise the
      // original decline stands.
      if (!TryHoist(o, env, block_args, &outs)) throw;
    }
    if (outs.size() != o->getNumResults())
      MslDecline(absl::StrCat("op ", std::string(name), " result count"));
    for (unsigned r = 0; r < o->getNumResults(); r++)
      env[o->getResult(r)] = outs[r];
  }
  if (!have_result) MslDecline("block without a terminator");
  return result;
}

bool MslAnalyzer::TryHoist(mlir::Operation* o, Env& env,
                           const llvm::DenseSet<mlir::Value>& block_args,
                           std::vector<Sym*>* out) {
  // Represent a loop-invariant op we cannot symify as a 'whole' input: the
  // plan evaluates its IR subgraph once per call and feeds the result as a
  // buffer.
  if (o->getNumRegions() != 0 || Flags().no_hoist) return false;

  std::function<bool(const Sym*)> sym_invariant = [&](const Sym* sym) -> bool {
    if (sym->kind == SymKind::kConst || sym->kind == SymKind::kIota)
      return true;
    if (sym->kind == SymKind::kLeaf) {
      if (sym->leaf == LeafKind::kWhole) return true;
      if (sym->leaf == LeafKind::kRead &&
          (sym->idx == nullptr || sym->idx->a == 0)) {
        // A fixed-index slice is constant across iterations as long as the
        // source carry is never mutated (checked at classification through
        // `hoisted_read_srcs`).
        if (sym->source.kind == SrcKind::kCarry)
          hoisted_read_srcs.insert(sym->source.carry);
        return true;
      }
      return false;
    }
    if (sym->kind == SymKind::kElem) {
      for (const Sym* a : sym->args)
        if (!sym_invariant(a)) return false;
      return true;
    }
    if (sym->kind == SymKind::kPad || sym->kind == SymKind::kPerm ||
        sym->kind == SymKind::kRedReg)
      return sym_invariant(sym->inner);
    if (sym->kind == SymKind::kDot) return sym_invariant(sym->data);
    return false;
  };

  for (mlir::Value v : o->getOperands()) {
    if (block_args.contains(v)) return false;
    auto it = env.find(v);
    if (it != env.end()) {
      if (!hoist_ok_.contains(v) && !sym_invariant(it->second)) return false;
    }
    // A capture from an enclosing scope is invariant.
  }
  if (!env_.op_supported(o->getName().getStringRef())) return false;
  out->clear();
  for (mlir::Value r : o->getResults()) {
    MslSrc src;
    src.kind = SrcKind::kHoist;
    src.value = r;
    out->push_back(MakeLeaf(arena_, LeafKind::kWhole, ShapeOf(r), Dt(r), src));
    hoist_ok_.insert(r);
  }
  return true;
}

std::vector<Sym*> MslAnalyzer::EvalOp(mlir::Operation* o, Env& env) {
  const std::string name(o->getName().getStringRef());
  std::vector<Sym*> ins;
  for (mlir::Value v : o->getOperands()) ins.push_back(Lookup(env, v));

  // A sharding annotation computes nothing (metal_alias.h): under an
  // explicit mesh jax wraps nearly every value of a scan body in
  // `sdy.sharding_constraint`, and declining it cost every such scan its
  // kernel.  Its results are its operands.
  if (IsShardingAlias(o)) return ins;

  if (name == "stablehlo.constant") {
    auto t = mlir::cast<mlir::RankedTensorType>(o->getResult(0).getType());
    auto attr = mlir::dyn_cast<mlir::DenseElementsAttr>(o->getAttr("value"));
    if (!attr) MslDecline("constant without a dense value");
    if (!attr.isSplat() && t.getRank() != 0)
      MslDecline("non-splat constant");
    return {MakeConst(arena_, ConstScalar(attr, t.getElementType()),
                      Dt(t.getElementType()), ShapeOf(o->getResult(0)))};
  }

  if (name == "func.call") {
    auto sym = o->getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
    if (!sym) MslDecline("func.call without a callee");
    mlir::ModuleOp module = env_.module;   // ModuleOp's lookup is non-const
    auto fn = module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
    if (!fn || fn.getBody().empty() ||
        fn.getBody().getBlocks().size() != 1)
      MslDecline("func.call to an unknown callee");
    mlir::Block& blk = fn.getBody().front();
    if (blk.getNumArguments() != ins.size())
      MslDecline("func.call arity mismatch");
    Env sub;
    for (unsigned i = 0; i < blk.getNumArguments(); i++)
      sub[blk.getArgument(i)] = ins[i];
    return EvalBlock(blk, sub);
  }

  if (name == "stablehlo.add" || name == "stablehlo.subtract" ||
      name == "stablehlo.multiply") {
    Sym* a = ins[0];
    Sym* b = ins[1];
    auto scalarish = [](const Sym* s) {
      return (s->kind == SymKind::kCounter || s->kind == SymKind::kConst) &&
             s->shape.empty() &&
             (s->dtype == "int" || s->dtype == "long" || s->dtype == "i32" ||
              s->dtype == "i64");
    };
    if (scalarish(a) && scalarish(b)) return {CounterArith(name, a, b)};
  }

  if (name == "stablehlo.reshape")
    return {Reshaped(ins[0], ShapeOf(o->getResult(0)))};

  if (name == "stablehlo.broadcast_in_dim")
    return {Broadcasted(ins[0], ShapeOf(o->getResult(0)),
                        I64List(o, "broadcast_dimensions"))};

  if (name == "stablehlo.while") {
    if (Flags().no_nested) MslDecline("op stablehlo.while (disabled)");
    // Symbolically unroll small statically-counted nested loops (lrnn's rank
    // recursion nests a tiny scan inside the sequence scan); the inner counter
    // becomes a constant per iteration.
    std::optional<std::pair<int64_t, int64_t>> counted = env_.counted(o);
    if (!counted.has_value())
      MslDecline("op stablehlo.while (dynamic nested)");
    const int64_t k = counted->first;
    const int64_t bound = counted->second;
    std::optional<int64_t> start = env_.static_start(o, k);
    if (!start.has_value()) {
      if (k < static_cast<int64_t>(ins.size())) {
        Sym* st = ins[k];
        if (st->kind == SymKind::kConst) {
          start = st->ival;
        } else if (st->kind == SymKind::kCounter && st->a == 0) {
          start = st->b;
        }
      }
    }
    if (!start.has_value())
      MslDecline("op stablehlo.while (dynamic nested start)");
    const int64_t trip = bound - *start;
    if (trip <= 0 || trip > 64)
      MslDecline(absl::StrCat("op stablehlo.while (nested trip ", trip, ")"));
    mlir::Block& body = o->getRegion(1).front();
    std::vector<Sym*> vals(ins);
    for (int64_t it = 0; it < trip; it++) {
      Env env2 = env;
      for (unsigned j = 0; j < body.getNumArguments(); j++)
        env2[body.getArgument(j)] = vals[j];
      // The inner counter's own dtype (i64 under jax_enable_x64), read off
      // the block argument rather than assumed.
      env2[body.getArgument(static_cast<unsigned>(k))] = MakeIntConst(
          arena_, *start + it, Dt(body.getArgument(static_cast<unsigned>(k))));
      vals = EvalBlock(body, env2);
    }
    return vals;
  }

  if (name == "stablehlo.iota") {
    auto t = mlir::cast<mlir::RankedTensorType>(o->getResult(0).getType());
    return {MakeIota(arena_, IntAttr(o, "iota_dimension"), 0,
                     ShapeOf(o->getResult(0)), Dt(t.getElementType()))};
  }

  if (name == "stablehlo.concatenate") {
    const int64_t dim = IntAttr(o, "dimension");
    const MslShape out_shape = ShapeOf(o->getResult(0));
    if (dim != static_cast<int64_t>(out_shape.size()) - 1)
      MslDecline(absl::StrCat("concat on non-feature dim ", dim, " of ",
                              Join(out_shape)));
    // The parts are zero-padded to the full width and combined by
    // `mj.concat`, a bitwise OR of the disjoint windows (ElemExpr): every
    // pad fills with +0, all-zero bits, so the OR is each element's own
    // bits.  The combine was a float ADD until 0.12.0, which is not a move:
    // -0 + 0 is +0, and Metal's add flushes f32 subnormals and canonicalizes
    // NaN payloads -- three ways a concatenation, which XLA:CPU and the
    // interpreted body copy bit for bit, came out changed.
    Sym* acc = nullptr;
    int64_t off = 0;
    for (Sym* x : ins) {
      // The span is the PART's own width, not the concat total.
      const int64_t w = x->shape.empty() ? 1 : x->shape.back();
      Sym* part = MakePad(arena_, x, off, w, out_shape);
      off += w;
      acc = acc == nullptr
                ? part
                : MakeElem(arena_, "mj.concat", {acc, part}, x->dtype,
                           out_shape);
    }
    return {acc};
  }

  if (name == "stablehlo.slice") {
    const std::vector<int64_t> starts = I64List(o, "start_indices");
    const std::vector<int64_t> limits = I64List(o, "limit_indices");
    const std::vector<int64_t> steps = I64List(o, "strides");
    for (int64_t st : steps)
      if (st != 1) MslDecline("strided slice");
    MslShape sizes;
    for (size_t i = 0; i < starts.size(); i++)
      sizes.push_back(limits[i] - starts[i]);
    return {Sliced(ins[0], starts, sizes)};
  }

  if (name == "stablehlo.pad") {
    Sym* x = ins[0];
    Sym* pv = ins[1];
    if (!IsPlusZeroConst(pv))
      MslDecline(IsZeroConst(pv) ? "pad with -0.0" : "non-zero pad");
    const std::vector<int64_t> low = I64List(o, "edge_padding_low");
    const std::vector<int64_t> high = I64List(o, "edge_padding_high");
    const std::vector<int64_t> interior = I64List(o, "interior_padding");
    for (int64_t i : interior)
      if (i != 0) MslDecline("interior pad");
    const MslShape out_shape = ShapeOf(o->getResult(0));
    for (size_t i = 0; i + 1 < low.size(); i++)
      if (low[i] != 0 || high[i] != 0) MslDecline("pad on lane dims");
    if (low.empty() || (low.back() == 0 && high.back() == 0)) return {x};
    return {MakePad(arena_, x, low.back(),
                    x->shape.empty() ? 1 : x->shape.back(), out_shape)};
  }

  if (name == "stablehlo.reduce") {
    if (ins.size() != 2) MslDecline("variadic reduce");
    Sym* x = ins[0];
    Sym* init = ins[1];
    if (!IsPlusZeroConst(init))
      MslDecline(IsZeroConst(init) ? "reduce with a -0.0 init"
                                   : "reduce with non-zero init");
    // The kernel sums: only a body that IS `arg0 + arg1` is that
    // (`BinaryBodyOp`); `b + b` would be twice the last element.
    mlir::Operation* comb = BinaryBodyOp(o->getRegion(0).front());
    if (comb == nullptr || comb->getName().getStringRef() != "stablehlo.add")
      MslDecline("non-add reduce");
    const std::vector<int64_t> dims = I64List(o, "dimensions");
    const MslShape out_shape = ShapeOf(o->getResult(0));
    bool all_unit = true;
    for (int64_t d : dims) all_unit = all_unit && x->shape[d] == 1;
    if (all_unit) {
      // Reducing unit dims is a squeeze, not a contraction.
      if (x->kind == SymKind::kAccDot || x->kind == SymKind::kAccRed ||
          x->kind == SymKind::kDot)
        return {Reshaped(x, out_shape)};
      Sym* out = x;
      std::vector<int64_t> sorted(dims);
      std::sort(sorted.begin(), sorted.end(), std::greater<int64_t>());
      for (int64_t d : sorted) out = DropDim(out, d);
      return {out};
    }
    Sym* dot = ReduceAsDot(x, dims, out_shape);
    if (dot != nullptr) return {dot};
    if (dims.size() == 1 &&
        dims[0] == static_cast<int64_t>(x->shape.size()) - 1 &&
        !Flags().no_redreg) {
      // In-lane: reduce over the register dim.
      return {MakeRedReg(arena_, x, out_shape, x->dtype)};
    }
    return {MakeAccRed(arena_, x, dims, out_shape, x->dtype)};
  }

  if (name == "stablehlo.dynamic_slice") return {DynamicSlice(o, ins)};
  if (name == "stablehlo.dynamic_update_slice") return {DynamicUpdate(o, ins)};
  if (name == "stablehlo.dot_general") return {DotGeneral(o, ins)};

  if (name == "stablehlo.transpose")
    return {TransposeSym(arena_, ins[0], I64List(o, "permutation"))};

  if (name == "stablehlo.convert") {
    auto t = mlir::cast<mlir::RankedTensorType>(o->getResult(0).getType());
    const std::string dt = Dt(t.getElementType());
    return {MakeElem(arena_, "convert", {ins[0]}, dt, ins[0]->shape, dt)};
  }

  if (name == "stablehlo.compare") {
    auto cmp = mlir::dyn_cast<mlir::stablehlo::CompareOp>(o);
    if (!cmp) MslDecline("compare direction");
    // The kernel emits the element type's own compare (IEEE on floats), so
    // only the plain order is this compare (metal_compare.h, an allowlist):
    // TOTALORDER on a float -- `lax.lt_to_p` and friends, public jax --
    // orders -0 below +0 and NaNs at the ends, WEAKORDER makes NaN == NaN
    // above +inf, and a type newer than the header is unknown.  Declined
    // HERE, at plan time, because a loop with a plan keeps its kernel even
    // when its body regions fail to lower (`LowerWhile`).  The loop is then
    // interpreted, where `LowerCompare` implements TOTALORDER's keys --
    // slower than a kernel, but jax's own TOTALORDER loops (sort
    // comparators, searchsorted's scan) never planned one.  (A compare that
    // reads only values captured from outside the loop is hoisted instead,
    // `TryHoist`, and computed once per call; jax's scan and fori_loop pass
    // closed-over arrays as loop CARRIES, so that is hand-written IR only.)
    if (CompareOrderOf(cmp) != CompareOrder::kPlain)
      MslDecline(CompareTypeSpelling(cmp));
    std::string dir;
    switch (cmp.getComparisonDirection()) {
      case mlir::stablehlo::ComparisonDirection::EQ: dir = "EQ"; break;
      case mlir::stablehlo::ComparisonDirection::NE: dir = "NE"; break;
      case mlir::stablehlo::ComparisonDirection::LT: dir = "LT"; break;
      case mlir::stablehlo::ComparisonDirection::LE: dir = "LE"; break;
      case mlir::stablehlo::ComparisonDirection::GT: dir = "GT"; break;
      case mlir::stablehlo::ComparisonDirection::GE: dir = "GE"; break;
      default: MslDecline("compare direction");
    }
    return {MakeElem(arena_, "compare", ins, "i1",
                     Bshape(ins[0]->shape, ins[1]->shape), dir)};
  }

  if (name == "stablehlo.select") {
    return {MakeElem(arena_, "select", ins, ins[1]->dtype,
                     Bshape(Bshape(ins[0]->shape, ins[1]->shape),
                            ins[2]->shape))};
  }

  if (name == "stablehlo.clamp")
    return {MakeElem(arena_, "clamp", ins, ins[1]->dtype, ins[1]->shape)};

  // stablehlo.fma (StableHLO 1.24): `metal::fma` in the kernel, one rounding,
  // the interpreted handler's answer in its exact modes (kFmaMlx /
  // kFmaKernel).  Under METALJAX_FMA=unfused the interpreted path rounds
  // twice, and a kernel cannot promise to: `(a * b) + c` in one statement is
  // the shader compiler's to contract -- so the loop declines to that path.
  if (name == "stablehlo.fma") {
    // f32 and f16 only: the interpreted path's types (`LowerFma` declines
    // bf16, which no backend rounds once).
    if (ins[0]->dtype != "f32" && ins[0]->dtype != "f16")
      MslDecline(absl::StrCat("fma on ", ins[0]->dtype));
    if (FmaPolicyUnfused()) MslDecline("fma under METALJAX_FMA=unfused");
    return {MakeElem(arena_, name, ins, ins[0]->dtype,
                     Bshape(Bshape(ins[0]->shape, ins[1]->shape),
                            ins[2]->shape))};
  }

  // Which (op, dtype) pairs have a kernel spelling at all (`MslAdmits`): a
  // pair without one declines HERE, and the loop runs on the compiled-graph
  // path -- whose handlers are the reference -- instead of emitting a kernel
  // that answers something else.
  if (MslUnaryOps().count(name) != 0 || MslBinaryOps().count(name) != 0) {
    const std::string why = MslAdmits(name, ins[0]->dtype);
    if (!why.empty()) MslDecline(why);
  }

  if (MslUnaryOps().count(name) != 0)
    return {MakeElem(arena_, name, ins, ins[0]->dtype, ins[0]->shape)};

  if (kSubnormalDivFold && name == "stablehlo.divide" &&
      ins[0]->dtype == "f32") {
    if (ReadsSubnormalF32(ins[1]))
      MslDecline("an f32 divide by a subnormal constant");
    f32_divisors.push_back(ins[1]);
  }
  if (MslBinaryOps().count(name) != 0)
    return {MakeElem(arena_, name, ins, ins[0]->dtype,
                     Bshape(ins[0]->shape, ins[1]->shape))};

  MslDecline(absl::StrCat("op ", name));
}

// msl_scan.py `_varies`: does `s` vary along `axis`?  Conservative toward
// True for unknown node kinds.
bool MslAnalyzer::Varies(const Sym* s, int64_t axis) {
  const MslShape& shape = s->shape;
  if (axis >= static_cast<int64_t>(shape.size()) || shape[axis] == 1)
    return false;
  if (s->kind == SymKind::kConst || s->kind == SymKind::kCounter) return false;
  if (s->kind == SymKind::kIota) return axis == s->axis;
  if (s->kind == SymKind::kLeaf) return s->strides[axis] != 0;
  if (s->kind == SymKind::kElem) {
    const int64_t k = static_cast<int64_t>(shape.size());
    for (const Sym* a : s->args) {
      const int64_t ax = axis - (k - static_cast<int64_t>(a->shape.size()));
      if (ax >= 0 && Varies(a, ax)) return true;
    }
    return false;
  }
  return true;
}

// msl_scan.py `_dropdim`: remove a size-1 axis.
Sym* MslAnalyzer::DropDim(Sym* s, int64_t axis) {
  // A decline, never an out-of-range erase (a stack part of another rank
  // than its stack reached here and crashed the process until 0.12.0).
  if (axis < 0 || axis >= static_cast<int64_t>(s->shape.size()) ||
      s->shape[axis] != 1)
    MslDecline(absl::StrCat("dropdim of axis ", axis, " of ", KindName(s),
                            " ", Join(s->shape)));
  MslShape shape(s->shape);
  shape.erase(shape.begin() + axis);
  switch (s->kind) {
    case SymKind::kConst: {
      ConstVal v = ConstOf(s);
      return MakeConst(arena_, v, s->dtype, shape);
    }
    case SymKind::kLeaf: {
      Sym* out = CloneLeafish(arena_, s);
      out->shape = shape;
      MslShape st(s->strides);
      st.erase(st.begin() + axis);
      out->strides = st;
      return out;
    }
    case SymKind::kElem: {
      const int64_t k = static_cast<int64_t>(s->shape.size());
      std::vector<Sym*> args;
      for (Sym* a : s->args) {
        const int64_t ax = axis - (k - static_cast<int64_t>(a->shape.size()));
        if (ax < 0) {
          args.push_back(a);
        } else if (a->shape[ax] == 1) {
          args.push_back(DropDim(a, ax));
        } else {
          MslDecline("dropdim of varying arg");
        }
      }
      return MakeElem(arena_, s->op, args, s->dtype, shape, s->extra);
    }
    case SymKind::kRedReg: {
      std::vector<int64_t> m(s->rmap);
      m.erase(m.begin() + axis);
      return MakeRedReg(arena_, s->inner, shape, s->dtype, &m);
    }
    case SymKind::kIota: {
      if (axis == s->axis) MslDecline("dropdim of iota axis");
      return MakeIota(arena_, s->axis - (axis < s->axis ? 1 : 0), s->start,
                      shape, s->dtype);
    }
    case SymKind::kStack: {
      if (axis == s->axis) {
        auto it = s->parts.find(0);
        if (s->shape[axis] == 1 && it != s->parts.end())
          return DropDim(it->second, axis);   // a one-slot stack IS its part
        MslDecline("dropdim of stack axis");
      }
      std::map<int64_t, Sym*> parts;
      for (const auto& kv : s->parts)
        parts[kv.first] = DropDim(kv.second, axis);
      return MakeStack(arena_, DropDim(s->sbase, axis), parts, shape, s->dtype,
                       s->axis - (axis < s->axis ? 1 : 0));
    }
    default:
      MslDecline(absl::StrCat("dropdim of ", KindName(s)));
  }
}

// msl_scan.py `_squeeze_axis`: slice a non-varying axis to width 1, drop it.
Sym* MslAnalyzer::SqueezeAxis(Sym* s, int64_t axis) {
  std::vector<int64_t> starts(s->shape.size(), 0);
  MslShape sizes(s->shape);
  sizes[axis] = 1;
  return DropDim(Sliced(s, starts, sizes), axis);
}

// msl_scan.py `_reduce_as_dot`: recognize reduce(add, multiply(a, b), dims) as
// a contraction -- texmo's lrnn lowers its block matvec that way.
Sym* MslAnalyzer::ReduceAsDot(Sym* x, const std::vector<int64_t>& dims,
                              const MslShape& out_shape) {
  if (!(x->kind == SymKind::kElem && x->op == "stablehlo.multiply" &&
        x->args.size() == 2))
    return nullptr;
  // f32 only.  A multiply followed by a reduce is not a dot: the program
  // rounds every PRODUCT to its own dtype and sums those, where a dot (the
  // kDot emitters, the post-kernel einsum) multiplies and accumulates in f32
  // and rounds once.  For f32 that is the same arithmetic up to summation
  // order; for bf16 it is not (a bf16 `sum(h[:, None, :] * W, -1)` matvec
  // read 1-2 ULP off XLA:CPU on 358 of 512 outputs while the interpreted
  // body is exact).  A bf16 product-sum stays a multiply and a reduce: an
  // in-lane register reduce where the mode can hold it (each product and
  // each partial sum rounded, XLA:CPU's sequential fold up to width 32 and
  // its 32-wide tree past that -- the kRedReg emitter), else the loop
  // declines -- a (B, D, C) product reduced over C does, and runs on the
  // compiled-graph path.  (An f16 product-sum differs from XLA:CPU on both
  // paths: XLA:CPU contracts the f16 multiply into the add, an unrounded
  // product -- its FMA contraction, a known shared difference.)
  if (x->dtype != "f32") return nullptr;
  const int64_t rank = static_cast<int64_t>(x->shape.size());
  Sym* a = x->args[0];
  Sym* b = x->args[1];

  auto var_axes = [&](Sym* s) {
    std::set<int64_t> out;
    const int64_t k = rank - static_cast<int64_t>(s->shape.size());
    for (int64_t ax = 0; ax < rank; ax++)
      if (ax >= k && Varies(s, ax - k)) out.insert(ax);
    return out;
  };
  const std::set<int64_t> va = var_axes(a), vb = var_axes(b);
  auto invariant_leaf = [](const Sym* s) {
    return s->kind == SymKind::kLeaf &&
           (s->leaf == LeafKind::kWhole || s->leaf == LeafKind::kArg);
  };

  // Case 1: in-lane dot.  Exactly one reduced dim; it and the 'd' output dim
  // must be the two trailing dims.
  if (dims.size() == 1) {
    const int64_t red = dims[0];
    for (int side = 0; side < 2; side++) {
      Sym* w = side == 0 ? a : b;
      Sym* d_expr = side == 0 ? b : a;
      const std::set<int64_t>& vw = side == 0 ? va : vb;
      const std::set<int64_t>& vd = side == 0 ? vb : va;
      if (!(invariant_leaf(w) && vw.count(red) && vd.count(red))) continue;
      std::vector<int64_t> d_axes;
      for (int64_t ax = 0; ax < rank; ax++)
        if (ax != red && vw.count(ax) && !vd.count(ax)) d_axes.push_back(ax);
      if (d_axes.size() != 1) continue;
      const int64_t d_ax = d_axes[0];
      if (!((d_ax == rank - 2 && red == rank - 1) ||
            (d_ax == rank - 1 && red == rank - 2)))
        continue;
      const int64_t csize = x->shape[red], dsize = x->shape[d_ax];
      if (csize > 4096 || dsize > 4096) continue;
      // Compact weight: drop broadcast (stride-0 or size-1) dims.
      const int64_t k = rank - static_cast<int64_t>(w->shape.size());
      Sym* wleaf = CloneLeafish(arena_, w);
      std::vector<int64_t> keep;
      for (int64_t i = 0; i < static_cast<int64_t>(w->shape.size()); i++)
        if (vw.count(i + k)) keep.push_back(i);
      MslShape wshape, wstrides;
      for (int64_t i : keep) {
        wshape.push_back(w->shape[i]);
        wstrides.push_back(w->strides[i]);
      }
      wleaf->shape = wshape;
      wleaf->strides = wstrides;
      std::map<int64_t, int64_t> lane_map;
      std::vector<int64_t> lane_axes;
      for (int64_t ax = 0; ax < rank; ax++)
        if (ax != red && ax != d_ax) lane_axes.push_back(ax);
      for (size_t li = 0; li < lane_axes.size(); li++)
        lane_map[lane_axes[li]] = static_cast<int64_t>(li);
      std::vector<MslRole> widx;
      for (int64_t i : keep) {
        const int64_t ax = i + k;
        MslRole r;
        if (ax == red) {
          r.kind = RoleKind::kC;
        } else if (ax == d_ax) {
          r.kind = RoleKind::kD;
        } else {
          r.kind = RoleKind::kData;
          r.idx = lane_map[ax];
        }
        widx.push_back(r);
      }
      Sym* full = d_expr;
      if (rank != static_cast<int64_t>(d_expr->shape.size())) {
        std::vector<int64_t> bdims;
        for (int64_t i = rank - static_cast<int64_t>(d_expr->shape.size());
             i < rank; i++)
          bdims.push_back(i);
        full = Broadcasted(d_expr, x->shape, bdims);
      }
      Sym* data = SqueezeAxis(full, d_ax);
      // `data` now has the reduced dim last.
      std::vector<MslRole> roles;
      for (int64_t ax = 0; ax < rank; ax++) {
        if (ax == red) continue;
        MslRole r;
        if (ax == d_ax) {
          r.kind = RoleKind::kReg;
        } else {
          r.kind = RoleKind::kData;
          r.idx = lane_map[ax];
        }
        roles.push_back(r);
      }
      return MakeDot(arena_, data, wleaf, roles, widx, csize, dsize, x->dtype,
                     out_shape);
    }
  }

  // Case 2: cross-lane contraction (weight gradients).
  bool case2 = true;
  for (int64_t ax : dims)
    case2 = case2 && va.count(ax) && vb.count(ax) && ax != rank - 1;
  if (case2) {
    std::map<int64_t, int64_t> ma, mb;
    Sym* ca = nullptr;
    Sym* cb = nullptr;
    auto compact = [&](Sym* s, const std::set<int64_t>& own,
                       std::map<int64_t, int64_t>* mapping) -> Sym* {
      const int64_t k = rank - static_cast<int64_t>(s->shape.size());
      Sym* out = s;
      if (k != 0) {
        std::vector<int64_t> bdims;
        for (int64_t i = k; i < rank; i++) bdims.push_back(i);
        out = Broadcasted(s, x->shape, bdims);
      }
      int64_t removed = 0;
      for (int64_t ax = 0; ax < rank; ax++) {
        if (own.count(ax)) {
          (*mapping)[ax] = ax - removed;
        } else {
          out = SqueezeAxis(out, ax - removed);
          removed++;
        }
      }
      return out;
    };
    try {
      ca = compact(a, va, &ma);
      cb = compact(b, vb, &mb);
    } catch (const MslUnsupported&) {
      return nullptr;
    }
    std::vector<int64_t> kept;
    for (int64_t ax = 0; ax < rank; ax++)
      if (std::find(dims.begin(), dims.end(), ax) == dims.end())
        kept.push_back(ax);
    for (int64_t ax : kept)
      if (!va.count(ax) && !vb.count(ax) && x->shape[ax] != 1) return nullptr;
    std::vector<int64_t> batch, a_only, b_only, ones;
    for (int64_t ax : kept) {
      const bool ia = va.count(ax) != 0, ib = vb.count(ax) != 0;
      if (ia && ib) batch.push_back(ax);
      else if (ia) a_only.push_back(ax);
      else if (ib) b_only.push_back(ax);
      else ones.push_back(ax);
    }
    if (!ones.empty()) return nullptr;   // size-1 leftovers: rare, skip
    std::vector<int64_t> lb, rb, lc, rc;
    for (int64_t ax : batch) {
      lb.push_back(ma[ax]);
      rb.push_back(mb[ax]);
    }
    for (int64_t ax : dims) {
      lc.push_back(ma[ax]);
      rc.push_back(mb[ax]);
    }
    std::vector<int64_t> einsum_order(batch);
    einsum_order.insert(einsum_order.end(), a_only.begin(), a_only.end());
    einsum_order.insert(einsum_order.end(), b_only.begin(), b_only.end());
    std::vector<int64_t> perm;
    for (int64_t ax : kept) {
      const auto it = std::find(einsum_order.begin(), einsum_order.end(), ax);
      perm.push_back(static_cast<int64_t>(it - einsum_order.begin()));
    }
    return MakeAccDot(arena_, ca, cb, {lb, rb, lc, rc}, out_shape, x->dtype,
                      &perm);
  }
  return nullptr;
}

// ops/linalg.py `_dot_dims`.
std::vector<std::vector<int64_t>> DotDims(mlir::Operation* o) {
  auto dot = mlir::dyn_cast<mlir::stablehlo::DotGeneralOp>(o);
  if (!dot) MslDecline("dot_general in an unexpected form");
  const auto dn = dot.getDotDimensionNumbers();
  auto vec = [](llvm::ArrayRef<int64_t> a) {
    return std::vector<int64_t>(a.begin(), a.end());
  };
  return {vec(dn.getLhsBatchingDimensions()), vec(dn.getRhsBatchingDimensions()),
          vec(dn.getLhsContractingDimensions()),
          vec(dn.getRhsContractingDimensions())};
}

Sym* MslAnalyzer::DotGeneral(mlir::Operation* o, const std::vector<Sym*>& ins) {
  std::vector<std::vector<int64_t>> d = DotDims(o);
  std::vector<int64_t> lb = d[0], rb = d[1], lc = d[2], rc = d[3];
  Sym* lhs = ins[0];
  Sym* rhs = ins[1];
  if (lhs->kind == SymKind::kPerm) {
    for (int64_t& x : lb) x = lhs->perm[x];
    for (int64_t& x : lc) x = lhs->perm[x];
    lhs = lhs->inner;
  }
  if (rhs->kind == SymKind::kPerm) {
    for (int64_t& x : rb) x = rhs->perm[x];
    for (int64_t& x : rc) x = rhs->perm[x];
    rhs = rhs->inner;
  }
  auto invariant = [](const Sym* s) {
    // Loop-invariant weights: a free capture, or an untouched carry (verified
    // to be pass-through at classification time).
    return s->kind == SymKind::kLeaf &&
           (s->leaf == LeafKind::kWhole || s->leaf == LeafKind::kArg);
  };
  const MslShape shape = ShapeOf(o->getResult(0));
  // The RESULT dtype is the dot's own (preferred_element_type: bf16 operands
  // may produce an f32 result).  The emitters accumulate in a float register
  // either way; this dtype is the register the sum lands in.
  const std::string rdt = Dt(o->getResult(0));
  auto dot_dtype_ok = [](const std::string& d) {
    return d == "f32" || d == "bf16";
  };

  auto attempt = [&](Sym* w, Sym* data, const std::vector<int64_t>& wb,
                     const std::vector<int64_t>& db,
                     const std::vector<int64_t>& wc,
                     const std::vector<int64_t>& dc, bool w_is_lhs) -> Sym* {
    if (!invariant(w)) return nullptr;
    if (wc.size() != 1 || dc.size() != 1) return nullptr;
    if (dc[0] != static_cast<int64_t>(data->shape.size()) - 1) return nullptr;
    const int64_t csize = data->shape[dc[0]];
    std::vector<int64_t> wfree;
    for (int64_t i = 0; i < static_cast<int64_t>(w->shape.size()); i++)
      if (std::find(wb.begin(), wb.end(), i) == wb.end() && i != wc[0])
        wfree.push_back(i);
    if (wfree.size() != 1) return nullptr;
    const int64_t dsize = w->shape[wfree[0]];
    if (csize > 4096 || dsize > 4096) return nullptr;
    if (!dot_dtype_ok(w->dtype) || !dot_dtype_ok(data->dtype) ||
        w->dtype != data->dtype || !dot_dtype_ok(rdt))
      return nullptr;
    std::vector<MslRole> widx(w->shape.size());
    for (size_t i = 0; i < wb.size(); i++) {
      MslRole r;
      r.kind = RoleKind::kData;
      r.idx = db[i];
      widx[wb[i]] = r;
    }
    widx[wc[0]].kind = RoleKind::kC;
    widx[wfree[0]].kind = RoleKind::kD;
    std::vector<int64_t> dfree;
    for (int64_t i = 0; i < static_cast<int64_t>(data->shape.size()) - 1; i++)
      if (std::find(db.begin(), db.end(), i) == db.end()) dfree.push_back(i);
    std::vector<MslRole> roles;
    for (int64_t dd : db) {
      MslRole r;
      r.kind = RoleKind::kData;
      r.idx = dd;
      roles.push_back(r);
    }
    MslRole reg;
    reg.kind = RoleKind::kReg;
    if (w_is_lhs) {
      roles.push_back(reg);
      for (int64_t dd : dfree) {
        MslRole r;
        r.kind = RoleKind::kData;
        r.idx = dd;
        roles.push_back(r);
      }
    } else {
      for (int64_t dd : dfree) {
        MslRole r;
        r.kind = RoleKind::kData;
        r.idx = dd;
        roles.push_back(r);
      }
      roles.push_back(reg);
    }
    return MakeDot(arena_, data, w, roles, widx, csize, dsize, rdt, shape);
  };

  Sym* out = attempt(rhs, lhs, rb, lb, rc, lc, false);
  if (out == nullptr) out = attempt(lhs, rhs, lb, rb, lc, rc, true);
  if (out == nullptr) {
    out = InlaneDot(lhs, rhs, {lb, rb, lc, rc}, shape, rdt);
    if (out != nullptr) {
      inlane_fired = true;
      if (fired_ != nullptr) fired_->inlane = true;
    }
  }
  if (out == nullptr) {
    // Cross-lane contraction (weight-gradient accumulation): representable
    // only as a hoisted post-kernel einsum.
    out = MakeAccDot(arena_, lhs, rhs, {lb, rb, lc, rc}, shape, rdt);
  }
  return out;
}

// msl_scan.py `_inlane_dot`: small dots between two LOOP-COMPUTED values.
Sym* MslAnalyzer::InlaneDot(Sym* lhs, Sym* rhs,
                            const std::vector<std::vector<int64_t>>& dims4,
                            const MslShape& shape, const std::string& rdt) {
  const std::vector<int64_t>& lb = dims4[0];
  const std::vector<int64_t>& rb = dims4[1];
  const std::vector<int64_t>& lc = dims4[2];
  const std::vector<int64_t>& rc = dims4[3];
  if (no_inlane_dot_ || !Flags().inlane_dots) return nullptr;
  auto ok = [](const std::string& d) { return d == "f32" || d == "bf16"; };
  if (!ok(lhs->dtype) || !ok(rhs->dtype) || lhs->dtype != rhs->dtype ||
      !ok(rdt))
    return nullptr;
  if (std::max(lhs->shape.size(), rhs->shape.size()) < 3 && shape.size() < 3) {
    // Matrix-state signature only: rank-2 cases are fission territory.
    return nullptr;
  }
  try {
    const int64_t nb = static_cast<int64_t>(lb.size());
    std::vector<int64_t> lfree, rfree;
    for (int64_t i = 0; i < static_cast<int64_t>(lhs->shape.size()); i++)
      if (std::find(lb.begin(), lb.end(), i) == lb.end() &&
          std::find(lc.begin(), lc.end(), i) == lc.end())
        lfree.push_back(i);
    for (int64_t i = 0; i < static_cast<int64_t>(rhs->shape.size()); i++)
      if (std::find(rb.begin(), rb.end(), i) == rb.end() &&
          std::find(rc.begin(), rc.end(), i) == rc.end())
        rfree.push_back(i);
    if (lc.empty() && rc.empty()) {
      // Outer product: result = batch + lfree + rfree.
      if (shape.empty() || shape.back() > Flags().reg_limit) return nullptr;
      std::vector<int64_t> ldims(lhs->shape.size(), 0),
          rdims(rhs->shape.size(), 0);
      for (size_t k = 0; k < lb.size(); k++) ldims[lb[k]] = k;
      for (size_t k = 0; k < lfree.size(); k++) ldims[lfree[k]] = nb + k;
      for (size_t k = 0; k < rb.size(); k++) rdims[rb[k]] = k;
      for (size_t k = 0; k < rfree.size(); k++)
        rdims[rfree[k]] = nb + static_cast<int64_t>(lfree.size()) + k;
      Sym* a = Broadcasted(lhs, shape, ldims);
      Sym* b = Broadcasted(rhs, shape, rdims);
      // A widened result dtype (preferred_element_type) converts the
      // operands EXPLICITLY: the products are computed wide, as XLA's dot
      // does, and the emitters never mix dtypes inside one Elem.
      if (a->dtype != rdt) a = MakeElem(arena_, "convert", {a}, rdt, a->shape, rdt);
      if (b->dtype != rdt) b = MakeElem(arena_, "convert", {b}, rdt, b->shape, rdt);
      return MakeElem(arena_, "stablehlo.multiply", {a, b}, rdt, shape);
    }
    if (lc.size() == 1 && rc.size() == 1 && lhs->shape.size() >= 2 &&
        rhs->shape.size() >= 2 &&
        lc[0] == static_cast<int64_t>(lhs->shape.size()) - 1 &&
        rc[0] == static_cast<int64_t>(rhs->shape.size()) - 1 &&
        lhs->shape[lc[0]] <= Flags().reg_limit) {
      // Contraction over the trailing dim of both sides: multiply on
      // (batch + lfree + rfree + c), reduce c in registers.
      MslShape inner(shape);
      inner.push_back(lhs->shape[lc[0]]);
      const int64_t last = static_cast<int64_t>(inner.size()) - 1;
      std::vector<int64_t> ldims(lhs->shape.size(), 0),
          rdims(rhs->shape.size(), 0);
      for (size_t k = 0; k < lb.size(); k++) ldims[lb[k]] = k;
      for (size_t k = 0; k < lfree.size(); k++) ldims[lfree[k]] = nb + k;
      ldims[lc[0]] = last;
      for (size_t k = 0; k < rb.size(); k++) rdims[rb[k]] = k;
      for (size_t k = 0; k < rfree.size(); k++)
        rdims[rfree[k]] = nb + static_cast<int64_t>(lfree.size()) + k;
      rdims[rc[0]] = last;
      Sym* a = Broadcasted(lhs, inner, ldims);
      Sym* b = Broadcasted(rhs, inner, rdims);
      // The products and their sum are f32 whatever the dot's dtype -- XLA's
      // dot semantics, and what the kDot emitters' float `_a` accumulators
      // do -- with ONE rounding onto a bf16 result at the end.  Until 0.12.0
      // a bf16 contraction multiplied and summed IN bf16, rounding every
      // product and every partial sum (a bf16 matrix-state cell's readout
      // was 1-2 ULP off XLA:CPU on 95 of 160 elements, where the
      // interpreted body is bit-exact).  f32 emission is unchanged.
      const std::string acc = "f32";
      if (a->dtype != acc) a = MakeElem(arena_, "convert", {a}, acc, a->shape, acc);
      if (b->dtype != acc) b = MakeElem(arena_, "convert", {b}, acc, b->shape, acc);
      Sym* mul = MakeElem(arena_, "stablehlo.multiply", {a, b}, acc, inner);
      Sym* sum = MakeRedReg(arena_, mul, shape, acc);
      if (rdt == acc) return sum;
      return MakeElem(arena_, "convert", {sum}, rdt, shape, rdt);
    }
  } catch (const MslUnsupported& e) {
    Debug(absl::StrCat("inlane_dot bail: ", e.msg));
    return nullptr;
  }
  return nullptr;
}

Sym* MslAnalyzer::CounterArith(const std::string& name, Sym* a, Sym* b) {
  auto parts = [](const Sym* s, int64_t* pa, int64_t* pb, int64_t* base) {
    if (s->kind == SymKind::kCounter) {
      *pa = s->a;
      *pb = s->b;
      *base = s->base;
    } else {
      *pa = 0;
      *pb = s->ival;
      *base = -1;
    }
  };
  int64_t aa, ab, abase, ba, bb, bbase;
  parts(a, &aa, &ab, &abase);
  parts(b, &ba, &bb, &bbase);
  if (abase >= 0 && bbase >= 0) MslDecline("counter + counter");
  const int64_t base = abase >= 0 ? abase : bbase;
  // The fold is XLA's integer arithmetic, so it WRAPS at the operands'
  // width: computed in uint64 (where C++ defines the wrap; int64 overflow is
  // undefined in this very file) and truncated to 32 bits unless an operand
  // is 64-bit.  An i32 `(i + 2000000000) + 2000000000` is i - 294967296, and
  // the folded coefficients read back as that (the emitters' counter
  // expression wraps the same way).
  auto is64 = [](const Sym* s) { return s->dtype == "long" || s->dtype == "i64"; };
  const bool wide = is64(a) || is64(b);
  auto fold = [&](uint64_t v) -> int64_t {
    return wide ? static_cast<int64_t>(v)
                : static_cast<int64_t>(static_cast<int32_t>(
                      static_cast<uint32_t>(v)));
  };
  auto U = [](int64_t v) { return static_cast<uint64_t>(v); };
  int64_t r0 = 0, r1 = 0;
  if (name == "stablehlo.add") {
    r0 = fold(U(aa) + U(ba));
    r1 = fold(U(ab) + U(bb));
  } else if (name == "stablehlo.subtract") {
    r0 = fold(U(aa) - U(ba));
    r1 = fold(U(ab) - U(bb));
  } else {
    if (abase >= 0) {
      r0 = fold(U(aa) * U(bb));
      r1 = fold(U(ab) * U(bb));
    } else {
      r0 = fold(U(ba) * U(ab));
      r1 = fold(U(bb) * U(ab));
    }
  }
  const std::string dt = wide ? "long" : "int";
  if (base < 0) return MakeIntConst(arena_, r1, dt);
  return MakeCounter(arena_, r0, r1, base, dt);
}

Sym* MslAnalyzer::Sliced(Sym* x, const std::vector<int64_t>& starts,
                         const MslShape& sizes) {
  switch (x->kind) {
    case SymKind::kConst: {
      ConstVal v = ConstOf(x);
      return MakeConst(arena_, v, x->dtype, sizes);
    }
    case SymKind::kLeaf: {
      Sym* out = CloneLeafish(arena_, x);
      int64_t off = x->offset;
      for (size_t i = 0; i < starts.size(); i++) off += starts[i] * x->strides[i];
      out->offset = off;
      out->shape = sizes;
      return out;
    }
    case SymKind::kElem: {
      std::vector<Sym*> args;
      for (Sym* a : x->args) {
        bool all_one = true;
        for (int64_t d : a->shape) all_one = all_one && d == 1;
        if (a->kind == SymKind::kConst || a->kind == SymKind::kCounter ||
            a->shape.empty() || all_one) {
          args.push_back(a);
          continue;
        }
        const size_t k = x->shape.size() - a->shape.size();
        std::vector<int64_t> asub;
        MslShape asz;
        for (size_t i = 0; i < a->shape.size(); i++) {
          const int64_t st = starts[k + i];
          const int64_t d = a->shape[i];
          asub.push_back(d == 1 ? std::min(st, std::max<int64_t>(0, d - 1))
                                : st);
          asz.push_back(d == 1 ? 1 : sizes[k + i]);
        }
        args.push_back(Sliced(a, asub, asz));
      }
      return MakeElem(arena_, x->op, args, x->dtype, sizes, x->extra);
    }
    case SymKind::kIota:
      return MakeIota(arena_, x->axis, x->start + starts[x->axis], sizes,
                      x->dtype);
    case SymKind::kDot: {
      int64_t reg_axis = -1;
      for (size_t i = 0; i < x->roles.size(); i++)
        if (x->roles[i].kind == RoleKind::kReg) {
          reg_axis = static_cast<int64_t>(i);
          break;
        }
      if (reg_axis >= 0) {
        bool rest_full = true;
        for (size_t i = 0; i < starts.size(); i++) {
          if (static_cast<int64_t>(i) == reg_axis) continue;
          rest_full = rest_full && starts[i] == 0 && sizes[i] == x->shape[i];
        }
        if (rest_full) {
          const int64_t lo = starts[reg_axis];
          const int64_t nsize = sizes[reg_axis];
          int64_t wd = -1;
          for (size_t i = 0; i < x->widx.size(); i++)
            if (x->widx[i].kind == RoleKind::kD) {
              wd = static_cast<int64_t>(i);
              break;
            }
          if (wd < 0) MslDecline("slice of a dot without a d dim");
          Sym* w = CloneLeafish(arena_, x->weight);
          w->offset = x->weight->offset + lo * x->weight->strides[wd];
          MslShape wshape(w->shape);
          wshape[wd] = nsize;
          w->shape = wshape;
          MslShape nshape(x->shape);
          nshape[reg_axis] = nsize;
          return MakeDot(arena_, x->data, w, x->roles, x->widx, x->csize, nsize,
                         x->dtype, nshape);
        }
      }
      MslDecline(absl::StrCat("slice of ", KindName(x)));
    }
    default:
      MslDecline(absl::StrCat("slice of ", KindName(x)));
  }
}

Sym* MslAnalyzer::Reshaped(Sym* x, const MslShape& out_shape) {
  if (x->shape == out_shape) return x;
  // Only dropping/adding size-1 dims is representable.
  MslShape ca, cb;
  for (int64_t d : x->shape)
    if (d != 1) ca.push_back(d);
  for (int64_t d : out_shape)
    if (d != 1) cb.push_back(d);
  if (ca != cb)
    MslDecline(absl::StrCat("reshape ", Join(x->shape), " -> ",
                            Join(out_shape)));
  switch (x->kind) {
    case SymKind::kConst: {
      ConstVal v = ConstOf(x);
      return MakeConst(arena_, v, x->dtype, out_shape);
    }
    case SymKind::kElem: {
      std::vector<Sym*> args;
      for (Sym* a : x->args)
        args.push_back(a->kind == SymKind::kConst || a->kind == SymKind::kCounter
                           ? a
                           : Reshaped(a, out_shape));
      return MakeElem(arena_, x->op, args, x->dtype, out_shape, x->extra);
    }
    case SymKind::kAccRed:
      return MakeAccRed(arena_, x->inner, x->dims, out_shape, x->dtype,
                        &x->perm);
    case SymKind::kAccDot:
      return MakeAccDot(arena_, x->lhs, x->rhs, x->dims4, out_shape, x->dtype,
                        &x->perm);
    case SymKind::kRedReg: {
      const std::vector<int64_t> m = RedRegReshapedMap(x, out_shape);
      return MakeRedReg(arena_, x->inner, out_shape, x->dtype, &m);
    }
    case SymKind::kDot: {
      // Unit-dim insertions/removals: rebuild roles positionally.
      std::vector<MslRole> roles;
      size_t i = 0;
      const MslShape& xs = x->shape;
      MslRole one;
      one.kind = RoleKind::kOne;
      for (int64_t d : out_shape) {
        if (i < xs.size() && xs[i] == d) {
          roles.push_back(x->roles[i]);
          i++;
        } else if (d == 1) {
          roles.push_back(one);
        } else if (i < xs.size() && xs[i] == 1 &&
                   x->roles[i].kind == RoleKind::kOne) {
          i++;   // dropped unit dim; retry this out dim
          if (i < xs.size() && xs[i] == d) {
            roles.push_back(x->roles[i]);
            i++;
          } else {
            MslDecline(absl::StrCat("reshape ", Join(x->shape), " -> ",
                                    Join(out_shape), " of dot"));
          }
        } else {
          MslDecline(absl::StrCat("reshape ", Join(x->shape), " -> ",
                                  Join(out_shape), " of dot"));
        }
      }
      while (i < xs.size()) {
        if (xs[i] != 1 || x->roles[i].kind != RoleKind::kOne)
          MslDecline(absl::StrCat("reshape ", Join(x->shape), " -> ",
                                  Join(out_shape), " of dot"));
        i++;
      }
      return MakeDot(arena_, x->data, x->weight, roles, x->widx, x->csize,
                     x->dsize, x->dtype, out_shape);
    }
    case SymKind::kLeaf: {
      Sym* s = CloneLeafish(arena_, x);
      s->strides = RemapStrides(x->shape, x->strides, out_shape);
      s->shape = out_shape;
      return s;
    }
    default:
      MslDecline(absl::StrCat("reshape of ", KindName(x)));
  }
}

Sym* MslAnalyzer::Broadcasted(Sym* x, const MslShape& out_shape,
                              const std::vector<int64_t>& dims) {
  for (size_t i = 1; i < dims.size(); i++)
    if (dims[i] < dims[i - 1]) MslDecline("unsorted broadcast dims");
  switch (x->kind) {
    case SymKind::kConst: {
      ConstVal v = ConstOf(x);
      return MakeConst(arena_, v, x->dtype, out_shape);
    }
    case SymKind::kElem: {
      // Broadcast commutes with elementwise: push down to the leaves.
      std::vector<Sym*> args;
      for (Sym* a : x->args) {
        bool all_one = true;
        for (int64_t d : a->shape) all_one = all_one && d == 1;
        if (a->kind == SymKind::kConst || a->kind == SymKind::kCounter ||
            a->shape.empty() || all_one) {
          args.push_back(a);
          continue;
        }
        std::vector<int64_t> adims(dims.begin() + (x->shape.size() -
                                                   a->shape.size()),
                                   dims.end());
        args.push_back(Broadcasted(a, out_shape, adims));
      }
      return MakeElem(arena_, x->op, args, x->dtype, out_shape, x->extra);
    }
    case SymKind::kDot: {
      // Only dim insertion with the operand's sizes preserved is
      // representable: the inserted dims become kOne roles.  An inserted
      // dim of size > 1 (`broadcast_in_dim(h @ W, (B, B, F), (0, 2))`) is a
      // broadcast the dot does not vary along; the emitters check it lands
      // on a lane coordinate the data does not vary along either, and that
      // the mapped dims stay on their data dims' coordinates (`CheckDotView`
      // -- until 0.12.0 nothing did, and a dim inserted BETWEEN lane dims
      // read the data's own coordinate: review round 4).
      for (size_t i = 0; i < dims.size(); i++)
        if (x->shape[i] != out_shape[dims[i]])
          MslDecline("size-changing broadcast of dot");
      MslRole one;
      one.kind = RoleKind::kOne;
      std::vector<MslRole> roles(out_shape.size(), one);
      for (size_t i = 0; i < dims.size(); i++) roles[dims[i]] = x->roles[i];
      return MakeDot(arena_, x->data, x->weight, roles, x->widx, x->csize,
                     x->dsize, x->dtype, out_shape);
    }
    case SymKind::kRedReg: {
      // Width-1 value: broadcasting is free at emission -- as long as the
      // broadcast leaves every dim on the lane coordinate its inner dim
      // computes it at, which the map lets the emitter check (a reduce of a
      // (4, 3) read broadcast as `s[:, None, None]` over a (4, 4) lane space
      // put its dim on lane coordinate 0 where the read sits on 1).
      std::vector<int64_t> m(out_shape.size(), -1);
      for (size_t i = 0; i < dims.size(); i++)
        if (x->shape[i] != 1) m[dims[i]] = x->rmap[i];
      return MakeRedReg(arena_, x->inner, out_shape, x->dtype, &m);
    }
    case SymKind::kIota:
      return MakeIota(arena_, dims[x->axis], x->start, out_shape, x->dtype);
    case SymKind::kStack: {
      bool same = true;
      for (size_t i = 0; i < dims.size(); i++)
        same = same && x->shape[i] == out_shape[dims[i]];
      if (same) {
        const int64_t ax = dims[x->axis];
        Sym* base = Broadcasted(x->sbase, out_shape, dims);
        // A part is the update block DUS wrote: the stack's shape with a
        // unit stack axis, or that shape RIGHT-ALIGNED to the stack (fewer
        // leading dims).  Unit dims inserted in FRONT keep that form, and
        // the parts are kept as they are (the residual stacks of texmo's
        // lrnn cells; the vector emitter strips the leading units).
        const size_t k = out_shape.size() - x->shape.size();
        bool lead_units = true;
        for (size_t i = 0; i < dims.size(); i++)
          lead_units = lead_units && dims[i] == static_cast<int64_t>(k + i);
        for (size_t i = 0; i < k; i++) lead_units = lead_units && out_shape[i] == 1;
        if (lead_units)
          return MakeStack(arena_, base, x->parts, out_shape, x->dtype, ax);
        // Any other broadcast moves dims around or between the parts' own:
        // they are broadcast with the stack, to its full rank with a unit
        // stack axis.  Until 0.12.0 they kept their shape whatever the
        // broadcast did -- a dim inserted in front of the stack axis was
        // written at index 0 only, one inserted after it shifted every part
        // stride (`broadcast_in_dim` of a static-index update stack: 101 and
        // 134 of 144 elements wrong), and a unit dim inserted inside the
        // stack sent the unit-dim squeeze past the end of a part's shape (a
        // bus error in the planner) -- review round 4's audit.
        MslShape pshape(out_shape);
        pshape[ax] = 1;
        std::map<int64_t, Sym*> parts;
        for (const auto& kv : x->parts) {
          if (kv.second->shape.size() != x->shape.size())
            MslDecline("broadcast of a stack part of another rank");
          parts[kv.first] = Broadcasted(kv.second, pshape, dims);
        }
        return MakeStack(arena_, base, parts, out_shape, x->dtype, ax);
      }
      MslDecline("size-changing broadcast of a stack");
    }
    case SymKind::kPad: {
      // The pad window lives on the last dim; a broadcast that keeps the last
      // dim mapped last commutes with it.
      if (!dims.empty() &&
          dims.back() == static_cast<int64_t>(out_shape.size()) - 1 &&
          x->shape.back() == out_shape.back()) {
        MslShape want(out_shape.begin(), out_shape.end() - 1);
        want.push_back(x->inner->shape.back());
        Sym* inner = Broadcasted(x->inner, want, dims);
        return MakePad(arena_, inner, x->lo, x->n, out_shape);
      }
      MslDecline("broadcast reshaping a pad window");
    }
    case SymKind::kAccDot:
    case SymKind::kAccRed: {
      // Pure unit-dim insertion commutes with the post-kernel accumulation.
      bool ok = true;
      for (size_t i = 0; i < dims.size(); i++)
        ok = ok && x->shape[i] == out_shape[dims[i]];
      std::set<int64_t> mapped(dims.begin(), dims.end());
      for (size_t d = 0; d < out_shape.size(); d++)
        if (!mapped.count(static_cast<int64_t>(d)))
          ok = ok && out_shape[d] == 1;
      if (ok) return Reshaped(x, out_shape);
      MslDecline(absl::StrCat("size-changing broadcast of accumulator ",
                              KindName(x), " ", Join(x->shape), "->",
                              Join(out_shape), " dims=",
                              absl::StrJoin(dims, ",")));
    }
    case SymKind::kLeaf: {
      Sym* s = CloneLeafish(arena_, x);
      MslShape new_strides(out_shape.size(), 0);
      for (size_t i = 0; i < dims.size(); i++) {
        if (x->shape[i] != 1) {
          if (x->shape[i] != out_shape[dims[i]])
            MslDecline("broadcast size mismatch");
          new_strides[dims[i]] = x->strides[i];
        }
      }
      s->shape = out_shape;
      s->strides = new_strides;
      return s;
    }
    default:
      MslDecline(absl::StrCat("broadcast of ", KindName(x), " ",
                              Join(x->shape), "->", Join(out_shape),
                              " dims=", absl::StrJoin(dims, ",")));
  }
}

// A static start index as XLA reads it for dynamic_update_slice: an
// unsigned constant is its unsigned value, and one past INT64_MAX (a u64
// whose `ival` wrapped negative) saturates, so the clamp below sends it to
// the last start, as XLA's unsigned clamp does (a u32 0xFFFFFFFF start
// writes the last row on XLA:CPU).  A static dynamic_slice start is read
// the same way (`DsStaticIndex`).
std::optional<int64_t> MslAnalyzer::StaticIndex(const Sym* sym) {
  if (sym->kind == SymKind::kConst)
    return sym->uns && sym->ival < 0 ? std::numeric_limits<int64_t>::max()
                                     : sym->ival;
  if (sym->kind == SymKind::kCounter && sym->a == 0) return sym->b;
  return std::nullopt;
}

namespace {
// XLA's start-index clamp, for dynamic_slice and dynamic_update_slice alike:
// each start is clamped into [0, dim - size] whatever the program asked for,
// so the block never leaves the operand.
int64_t ClampStart(int64_t v, int64_t dim, int64_t size) {
  return std::clamp<int64_t>(v, 0, std::max<int64_t>(0, dim - size));
}
}  // namespace

// A static dynamic_slice start, read as StableHLO says and as the compiled
// path reads it (`AppendStartPlan`, metal_lowering.cc): an UNSIGNED
// constant is its unsigned value (saturating past INT64_MAX), which the
// clamp below sends to the last start -- u32 0xFFFFFFFF or 2**31 + 5, u16
// 40000 and u8 200 read the LAST row, here and under METALJAX_MSL=0 alike.
// XLA:CPU reads a constant start as the signed value of its width (row 0)
// but the same start at run time as unsigned: it disagrees with itself, and
// the 0.12.1 port follows StableHLO on every path (round-2 review N3: until
// then this read the signed value and the compiled path the unsigned one,
// so one program answered by which path took the loop).  Review round 6 of
// 0.12.0 had made this the signed reading; tests/msl_cases.py `uclamp`
// holds both paths to XLA:CPU on the clamped int32 start.
std::optional<int64_t> MslAnalyzer::DsStaticIndex(const Sym* sym) {
  return StaticIndex(sym);
}

// The rows a counter-indexed read or write addresses over the loop:
// row(t) = a * (start + t) + b for t = 0 .. trip-1, returned as (row(0),
// row(trip-1)).  The emitters address row(t) as it is -- `((int)t + start) *
// a + b`, no clamp -- where XLA clamps the start into [0, dim - 1] (a block
// of one row).  A row outside that range would read or write another row
// than the program does, or memory outside the buffer; an index whose int32
// arithmetic overflows on the way is outside what that spelling computes.
// Either declines (review round 5: `allow_negative_indices=False`, a public
// kwarg, makes a while_loop's dynamic_slice / dynamic_update_slice index
// affine; past the end, negative, reversed, strided and constant indices all
// answered wrong).  The index is affine, so its two ends bound every row.
std::pair<int64_t, int64_t> MslAnalyzer::CounterRows(const Sym* idx,
                                                     int64_t dim,
                                                     const char* what) const {
  using I = __int128;
  const I lo32 = std::numeric_limits<int32_t>::min();
  const I hi32 = std::numeric_limits<int32_t>::max();
  auto in32 = [&](I v) { return v >= lo32 && v <= hi32; };
  const int64_t last = std::max<int64_t>(trip_, 1) - 1;
  bool ok = in32(idx->a) && in32(idx->b);
  int64_t rows[2] = {-1, -1};
  for (int k = 0; k < 2; k++) {
    const I iv = I(start_) + (k == 0 ? 0 : I(last));
    const I prod = iv * I(idx->a);
    const I row = prod + I(idx->b);
    ok = ok && in32(iv) && in32(prod) && row >= 0 && row < I(dim);
    if (ok) rows[k] = static_cast<int64_t>(row);
  }
  if (!ok)
    MslDecline(absl::StrCat(what, " index ", idx->a, "*i",
                            idx->b < 0 ? "" : "+", idx->b, " over i in [",
                            start_, ", ", start_ + trip_, ") leaves rows [0, ",
                            dim, ") (XLA clamps it)"));
  return {rows[0], rows[1]};
}

Sym* MslAnalyzer::DynamicSlice(mlir::Operation* o,
                               const std::vector<Sym*>& ins) {
  Sym* x = ins[0];
  const std::vector<Sym*> starts(ins.begin() + 1, ins.end());
  const std::vector<int64_t> sizes = I64List(o, "slice_sizes");
  std::vector<std::optional<int64_t>> stat;
  bool all_static = true;
  for (const Sym* s : starts) {
    stat.push_back(DsStaticIndex(s));
    all_static = all_static && stat.back().has_value();
  }
  if (all_static) {
    // All-static dynamic_slice is a plain slice (nested-loop unrolling turns
    // inner-counter indices into constants), at the starts XLA clamps them
    // to: a constant past the end reads the last block, not the memory
    // after the buffer (review round 5).
    std::vector<int64_t> st;
    for (size_t d = 0; d < stat.size(); d++)
      st.push_back(ClampStart(*stat[d], x->shape[d], sizes[d]));
    if (x->kind == SymKind::kStack) {
      const int64_t ax = x->axis;
      bool full_rest = true;
      for (size_t d = 0; d < x->shape.size(); d++) {
        if (static_cast<int64_t>(d) == ax)
          full_rest = full_rest && sizes[d] == 1;
        else
          full_rest = full_rest && st[d] == 0 && sizes[d] == x->shape[d];
      }
      auto it = x->parts.find(st[ax]);
      if (full_rest && it != x->parts.end()) {
        Sym* part = it->second;
        const MslShape want(sizes.begin(), sizes.end());
        if (part->shape != want) part = Reshaped(part, want);
        return part;
      }
      // Anything else reads the base, which is right only where no part was
      // written: a window that is not one whole written row (two rows, a
      // column or batch window, a clamped multi-row start) read the init
      // where the program wrote -- the stacked output of an unrolled inner
      // `lax.scan` read back by `lax.dynamic_slice_in_dim(ys, 0, 2)` came
      // back as zeros (review round 6: 26 kernels wrong in every mode, and
      // the same on the pre-fix binary).  Every part is one row of the
      // stack axis, keyed by that row.
      const auto lo = x->parts.lower_bound(st[ax]);
      if (lo != x->parts.end() && lo->first < st[ax] + sizes[ax])
        MslDecline(absl::StrCat("window over written stack rows [", st[ax],
                                ", ", st[ax] + sizes[ax], ")"));
      x = x->sbase;
    }
    return Sliced(x, st, MslShape(sizes.begin(), sizes.end()));
  }
  if (!(x->kind == SymKind::kLeaf &&
        (x->leaf == LeafKind::kArg || x->leaf == LeafKind::kWhole)))
    MslDecline(absl::StrCat("dynamic_slice of computed value: ", KindName(x),
                            " ", Dump(x)));
  // ...and of the buffer ITSELF (or a contiguous prefix of its layout,
  // below), not another view: the read leaf below addresses row `idx` of the
  // source's own
  // row-major layout, `idx * numel(shape[1:])`, and drops `x`'s strides and
  // offset.  A row of a transposed, sliced or broadcast buffer is another
  // row (review round 5's audit: `dynamic_slice(M.T, (i, 0))` read M's row).
  const MslShape src_shape =
      x->source.kind == SrcKind::kCarry
          ? ShapeOf(body_.getArgument(static_cast<unsigned>(x->source.carry)))
          : ShapeOf(x->source.value);
  // A view at offset 0 whose strides are row-major on every dim of size > 1
  // (a Sym gives unit dims stride 0) is a contiguous PREFIX of the buffer's
  // flat layout -- `M[:k]`, `M.reshape(n, 1, F)`, `expand_dims` -- and row
  // `idx` of it is row `idx` of that layout, so it keeps the kernel
  // (CounterRows bounds the rows against the view's own leading dim).
  // Round 5 declined those too, at ~8.4x (review round 6).
  bool prefix = x->offset == 0 && Numel(x->shape) <= Numel(src_shape) &&
                x->strides.size() == x->shape.size();
  if (prefix) {
    const MslShape rm = Rowmajor(x->shape);
    for (size_t d = 0; d < x->shape.size(); d++)
      prefix = prefix && (x->shape[d] == 1 || x->strides[d] == rm[d]);
  }
  if (!prefix)
    MslDecline(absl::StrCat("dynamic_slice of a view ", Join(x->shape),
                            " strides ", Join(x->strides), " offset ",
                            x->offset, " of ", Join(src_shape)));
  const MslShape& shape = x->shape;
  if (shape.empty() || sizes[0] != 1) MslDecline("dynamic_slice shape");
  for (size_t d = 1; d < shape.size(); d++) {
    if (sizes[d] != shape[d]) MslDecline("partial dynamic_slice");
    const Sym* s = starts[d];
    const bool zero_const = s->kind == SymKind::kConst && s->ival == 0;
    const bool zero_counter =
        s->kind == SymKind::kCounter && s->a == 0 && s->b == 0;
    if (!zero_const && !zero_counter) MslDecline("nonzero inner start");
  }
  Sym* idx = starts[0];
  if (idx->kind == SymKind::kConst)
    idx = MakeCounter(arena_, 0, idx->ival, -1);
  if (idx->kind != SymKind::kCounter) MslDecline("non-affine slice index");
  CounterRows(idx, shape[0], "dynamic_slice");
  MslShape leaf_shape{1};
  leaf_shape.insert(leaf_shape.end(), shape.begin() + 1, shape.end());
  Sym* leaf = MakeLeaf(arena_, LeafKind::kRead, leaf_shape, x->dtype, x->source);
  leaf->idx = idx;
  leaf->inner_shape = MslShape(shape.begin() + 1, shape.end());
  leaf->has_inner = true;
  return leaf;
}

Sym* MslAnalyzer::DynamicUpdate(mlir::Operation* o,
                                const std::vector<Sym*>& ins) {
  Sym* x = ins[0];
  Sym* upd = ins[1];
  const std::vector<Sym*> starts(ins.begin() + 2, ins.end());
  std::vector<std::optional<int64_t>> stat;
  bool all_static = true;
  for (const Sym* s : starts) {
    stat.push_back(StaticIndex(s));
    all_static = all_static && stat.back().has_value();
  }
  bool rest_zero = true;
  for (size_t i = 1; i < stat.size(); i++)
    rest_zero = rest_zero && stat[i].has_value() && *stat[i] == 0;
  auto tail = [](const MslShape& s) {
    return s.empty() ? MslShape{} : MslShape(s.begin() + 1, s.end());
  };
  const bool upd_block = !upd->shape.empty() && upd->shape[0] == 1 &&
                         tail(upd->shape) == tail(x->shape);
  if (all_static && rest_zero &&
      (x->kind == SymKind::kConst || x->kind == SymKind::kStack) && upd_block) {
    std::map<int64_t, Sym*> parts;
    Sym* base = x;
    if (x->kind == SymKind::kStack) {
      parts = x->parts;
      base = x->sbase;
    }
    // at the row XLA clamps the start to (a constant past the end
    // overwrites the last row)
    parts[ClampStart(*stat[0], x->shape[0], 1)] = upd;
    return MakeStack(arena_, base, parts, x->shape, x->dtype);
  }
  if (!(x->kind == SymKind::kLeaf && x->leaf == LeafKind::kArg &&
        x->source.kind == SrcKind::kCarry))
    MslDecline(absl::StrCat("dynamic_update_slice target: ", KindName(x), " ",
                            Dump(x)));
  // ...and the carry ITSELF, not a view of it: the emitters write step t at
  // the carry's natural row-major layout (`out[(a*t+b) * inner + lane]`),
  // whatever `x`'s shape, strides and offset say.  A transposed, reshaped or
  // broadcast target (`dus(ys.T, row, (t, 0)).T` in a raw module) would have
  // written the rows where the program writes columns.
  const MslShape carry_shape =
      ShapeOf(body_.getArgument(static_cast<unsigned>(x->source.carry)));
  if (x->shape != carry_shape || x->strides != Rowmajor(x->shape) ||
      x->offset != 0)
    MslDecline(absl::StrCat("dynamic_update_slice target: a view ",
                            Join(x->shape), " strides ", Join(x->strides),
                            " offset ", x->offset, " of carry ",
                            x->source.carry, " ", Join(carry_shape)));
  const MslShape& shape = x->shape;
  if (upd->shape.empty() || upd->shape[0] != 1 ||
      tail(upd->shape) != tail(shape))
    MslDecline("dus update shape");
  for (size_t i = 1; i < starts.size(); i++) {
    const Sym* s = starts[i];
    const bool zero_const = s->kind == SymKind::kConst && s->ival == 0;
    const bool zero_counter =
        s->kind == SymKind::kCounter && s->a == 0 && s->b == 0;
    if (!zero_const && !zero_counter) MslDecline("dus inner start");
  }
  Sym* idx = starts[0];
  if (idx->kind == SymKind::kConst)
    idx = MakeCounter(arena_, 0, idx->ival, -1);
  // The index must be affine in the induction variable: the emitters write
  // step t at `(a*(t+start)+b) * inner`, unclamped, into a FRESH output
  // buffer that becomes the whole updated carry.  So two things are checked
  // here, at plan time, where trip and start are known (review round 5):
  // every row written is in range (`CounterRows`; XLA clamps the start), and
  // the rows written are ALL the carry's rows -- a row the loop never visits
  // keeps the carry's init in the program, and in the kernel's output it
  // would be whatever the fresh buffer held (it read 0.0 where XLA:CPU says
  // the init's -7.0, with every index in range).  A scan's stacked output is
  // written at the counter (or `T-1-i`, reversed) over all T rows, which is
  // this; jax's `dynamic_update_slice` with its default
  // `allow_negative_indices=True` wraps the index in a select, which is not
  // affine and declines below; `.at[i].set` lowers to `stablehlo.scatter`,
  // which msl_scan never sees.  `allow_negative_indices=False` (public
  // kwarg) and raw StableHLO reach this check.
  if (idx->kind != SymKind::kCounter) MslDecline("dus non-affine index");
  const std::pair<int64_t, int64_t> rows =
      CounterRows(idx, shape[0], "dynamic_update_slice");
  const bool one_row = idx->a == 0 || trip_ == 1;
  const bool contiguous = one_row || idx->a == 1 || idx->a == -1;
  const int64_t nrows = one_row ? 1 : trip_;
  if (!contiguous || nrows != shape[0])
    MslDecline(absl::StrCat("dynamic_update_slice rows ", rows.first, "..",
                            rows.second, " step ", idx->a, ": ", nrows,
                            " rows of the carry's ", shape[0],
                            " (the rest must keep the init)"));
  Sym* out = MakeLeaf(arena_, LeafKind::kUpdated, shape, x->dtype, x->source);
  out->idx = idx;
  updates[out] = {idx, upd};
  return out;
}

// ---------------------------------------------------------- canonicalizer
//
// msl_scan.py `_canonicalizer`: structural hash-consing over the Sym DAG.
// jax's AD-generated loops recompute gate subexpressions once per residual, so
// identical subtrees arrive as distinct ops; interning by structure collapses
// them so each dot/activation is emitted once, and the emitters' memoization
// by pointer then works structurally.

class Canonicalizer {
 public:
  Sym* operator()(Sym* s) {
    if (s == nullptr) return nullptr;
    auto hit = memo_.find(s);
    if (hit != memo_.end()) return hit->second;
    const std::string key = Key(s);
    auto it = table_.find(key);
    Sym* out = nullptr;
    if (it != table_.end()) {
      out = it->second;
    } else {
      table_[key] = s;
      out = s;
    }
    memo_[s] = out;
    return out;
  }

 private:
  std::string Key(Sym* s) {
    auto ids = [](const std::vector<Sym*>& v) {
      std::string out;
      for (const Sym* x : v)
        absl::StrAppend(&out, reinterpret_cast<uintptr_t>(x), ",");
      return out;
    };
    auto roles = [](const std::vector<MslRole>& v) {
      std::string out;
      for (const MslRole& r : v)
        absl::StrAppend(&out, static_cast<int>(r.kind), ":", r.idx, ",");
      return out;
    };
    switch (s->kind) {
      case SymKind::kElem: {
        for (Sym*& a : s->args) a = (*this)(a);
        return absl::StrCat("e|", s->op, "|", s->extra, "|", s->dtype, "|",
                            Join(s->shape), "|", ids(s->args));
      }
      case SymKind::kPad:
        s->inner = (*this)(s->inner);
        return absl::StrCat("pad|", reinterpret_cast<uintptr_t>(s->inner), "|",
                            s->lo, "|", s->n, "|", Join(s->shape));
      case SymKind::kPerm:
        s->inner = (*this)(s->inner);
        return absl::StrCat("perm|", reinterpret_cast<uintptr_t>(s->inner), "|",
                            absl::StrJoin(s->perm, ","));
      case SymKind::kDot:
        s->data = (*this)(s->data);
        s->weight = (*this)(s->weight);
        return absl::StrCat("dot|", reinterpret_cast<uintptr_t>(s->data), "|",
                            reinterpret_cast<uintptr_t>(s->weight), "|",
                            roles(s->roles), "|", roles(s->widx), "|",
                            Join(s->shape));
      case SymKind::kAccDot: {
        s->lhs = (*this)(s->lhs);
        s->rhs = (*this)(s->rhs);
        std::string d;
        for (const auto& v : s->dims4) absl::StrAppend(&d, Join(v), ";");
        return absl::StrCat("accdot|", reinterpret_cast<uintptr_t>(s->lhs), "|",
                            reinterpret_cast<uintptr_t>(s->rhs), "|", d, "|",
                            absl::StrJoin(s->perm, ","), "|", Join(s->shape));
      }
      case SymKind::kAccRed:
        s->inner = (*this)(s->inner);
        return absl::StrCat("accred|", reinterpret_cast<uintptr_t>(s->inner),
                            "|", Join(s->dims), "|",
                            absl::StrJoin(s->perm, ","), "|", Join(s->shape));
      case SymKind::kRedReg:
        s->inner = (*this)(s->inner);
        return absl::StrCat("redreg|", reinterpret_cast<uintptr_t>(s->inner),
                            "|", Join(s->shape), "|", Join(s->rmap));
      case SymKind::kIota:
        return absl::StrCat("iota|", s->axis, "|", s->start, "|",
                            Join(s->shape), "|", s->dtype);
      case SymKind::kStack: {
        s->sbase = (*this)(s->sbase);
        std::string p;
        for (auto& kv : s->parts) kv.second = (*this)(kv.second);
        for (const auto& kv : s->parts)
          absl::StrAppend(&p, kv.first, ":",
                          reinterpret_cast<uintptr_t>(kv.second), ",");
        return absl::StrCat("stack|", reinterpret_cast<uintptr_t>(s->sbase),
                            "|", s->axis, "|", p, "|", Join(s->shape));
      }
      case SymKind::kConst:
        return absl::StrCat("c|", s->dtype, "|", Join(s->shape), "|",
                            absl::StrFormat("%a", s->dval), "|", s->ival,
                            "|", s->has_fbits ? absl::StrCat(s->fbits) : "-");
      case SymKind::kCounter:
        return absl::StrCat("t|", s->a, "|", s->b, "|", s->base);
      case SymKind::kLeaf: {
        if (s->idx != nullptr) s->idx = (*this)(s->idx);
        return absl::StrCat(
            "l|", static_cast<int>(s->leaf), "|",
            static_cast<int>(s->source.kind), "|", s->source.carry, "|",
            reinterpret_cast<uintptr_t>(s->source.value.getAsOpaquePointer()),
            "|", reinterpret_cast<uintptr_t>(s->idx), "|", Join(s->shape), "|",
            Join(s->strides), "|", s->offset);
      }
    }
    return absl::StrCat("?|", reinterpret_cast<uintptr_t>(s));
  }

  std::map<std::string, Sym*> table_;
  absl::flat_hash_map<Sym*, Sym*> memo_;
};

}  // namespace

// METALJAX_FMA: "unfused" asks for stablehlo.fma as a * b + c (two
// roundings) on every path; unset or anything else is the exact fused
// multiply-add (the default).  Read once; the lowering (`LowerFma`) and the
// kernel analyzer above consult the same answer.
bool FmaPolicyUnfused() {
  static const bool unfused = [] {
    const char* v = std::getenv("METALJAX_FMA");
    return v != nullptr && std::string(v) == "unfused";
  }();
  return unfused;
}

// METALJAX_FMA=kernel: an f32 stablehlo.fma takes the plugin's own proven
// kernel (kFmaKernel) even where MLX's fusing mx::fma is compiled in and
// proven -- the run-time A/B switch for kFmaMlx (metal_lowering.cc
// `LowerFma`).  Exact either way; msl_scan is unaffected.
bool FmaPolicyKernel() {
  static const bool kernel = [] {
    const char* v = std::getenv("METALJAX_FMA");
    return v != nullptr && std::string(v) == "kernel";
  }();
  return kernel;
}

// The two op tables, shared with the emitters (metal_msl_emit.cc): the ops
// msl_scan admits at all, each with its FLOAT spelling.  What an op spells
// for a given dtype -- and whether it has a kernel spelling for that dtype
// -- is `MslSpelling` / `MslAdmits` below: until 0.12.0 these tables WERE
// the spelling, dtype-blind, and an integer xor came out as `!=` (a u32
// xor-carry scan answered 1 for every lane), the bitwise and/or/not as their
// logical twins, and the float max/min as Metal's NaN-dropping fmax/fmin.
const std::map<std::string, std::string>& MslUnaryOps() {
  static const auto* m = new std::map<std::string, std::string>{
      {"stablehlo.negate", "(-{0})"},
      {"stablehlo.abs", "metal::abs({0})"},
      {"stablehlo.exponential", "metal::precise::exp({0})"},
      {"stablehlo.log", "metal::precise::log({0})"},
#if defined(METALJAX_MLX_HAS_EXP2) && METALJAX_MLX_HAS_EXP2
      {"stablehlo.exp2", "metal::precise::exp2({0})"},
#else
      {"stablehlo.exp2", "mj_exp2({0})"},
#endif
      {"stablehlo.log2", "metal::precise::log2({0})"},
      {"stablehlo.log_plus_one", "mj_log1p({0})"},
      {"stablehlo.exponential_minus_one", "mj_expm1({0})"},
      {"stablehlo.tanh", "metal::precise::tanh({0})"},
      {"stablehlo.logistic", "(1.0f / (1.0f + metal::precise::exp(-({0}))))"},
      {"stablehlo.sqrt", "metal::precise::sqrt({0})"},
      {"stablehlo.rsqrt", "metal::precise::rsqrt({0})"},
      {"stablehlo.floor", "metal::floor({0})"},
      {"stablehlo.ceil", "metal::ceil({0})"},
      {"stablehlo.sign", "mj_sign(({T})({0}))"},
      {"stablehlo.cosine", "metal::precise::cos({0})"},
      {"stablehlo.sine", "metal::precise::sin({0})"},
      {"stablehlo.not", "(!({0}))"},
  };
  return *m;
}

const std::map<std::string, std::string>& MslBinaryOps() {
  static const auto* m = new std::map<std::string, std::string>{
      {"stablehlo.add", "({0} + {1})"},
      {"stablehlo.subtract", "({0} - {1})"},
      {"stablehlo.multiply", "({0} * {1})"},
      {"stablehlo.divide", "({0} / {1})"},
      {"stablehlo.maximum", "mj_max<{T}>({0}, {1})"},
      {"stablehlo.minimum", "mj_min<{T}>({0}, {1})"},
      {"stablehlo.power", "metal::precise::pow({0}, {1})"},
      {"stablehlo.remainder", "mj_fmod((float)({0}), (float)({1}))"},
      {"stablehlo.and", "({0} && {1})"},
      {"stablehlo.or", "({0} || {1})"},
      {"stablehlo.xor", "({0} != {1})"},
  };
  return *m;
}

// Whether the kernel has a spelling of `op` on `dtype` ("" = yes; else the
// decline message).  Every refusal is a pair whose exact answer the kernel
// cannot give cheaply, so the loop is left to the compiled-graph path:
//
// * the transcendental and rounding ops, power and remainder on anything but
//   a float: `metal::precise::pow` on ints converts to float (wrong past
//   2^24, and XLA's integer power is exact repeated squaring); mj_fmod is a
//   float function (StableHLO itself admits none of the rest on ints);
// * a bitwise op on a float, an arithmetic sign op on a pred: not StableHLO.
//
// An INTEGER divide is admitted, spelled `mj_div` (the kernel header): XLA's
// x / 0 == -1 (all-ones unsigned) and INT_MIN / -1 == INT_MIN by a safe
// divisor and a select, exactly as the interpreted handler computes them
// (ops_elementwise.cc `int_safe_div`) -- so no divisor, a constant zero or
// one the shader compiler can prove zero (`x / (x - x)`) included, is UB
// any more, and none declines.  A divide on a pred is not one jax emits and
// has no spelling.
std::string MslAdmits(const std::string& op, const std::string& dtype) {
  static const auto* float_only = new std::set<std::string>{
      "stablehlo.exponential", "stablehlo.log", "stablehlo.log_plus_one",
      "stablehlo.exp2", "stablehlo.log2",
      "stablehlo.exponential_minus_one", "stablehlo.tanh",
      "stablehlo.logistic", "stablehlo.sqrt", "stablehlo.rsqrt",
      "stablehlo.floor", "stablehlo.ceil", "stablehlo.cosine",
      "stablehlo.sine", "stablehlo.power", "stablehlo.remainder"};
  const std::string short_name =
      op.rfind("stablehlo.", 0) == 0 ? op.substr(10) : op;
  const bool fl = MslFloatDt(dtype);
  const bool pred = dtype == "i1";
  if (float_only->count(op) != 0 && !fl)
    return absl::StrCat(short_name, " on ", dtype);
  if ((op == "stablehlo.not" || op == "stablehlo.and" || op == "stablehlo.or" ||
       op == "stablehlo.xor") &&
      fl)
    return absl::StrCat(short_name, " on ", dtype);
  if ((op == "stablehlo.negate" || op == "stablehlo.abs" ||
       op == "stablehlo.sign" || op == "stablehlo.divide") &&
      pred)
    return absl::StrCat(short_name, " on ", dtype);
  return "";
}

// The pattern ElemExpr formats for an elementwise op of dtype `dtype` ("{0}",
// "{1}", "{2}" the operands, "{T}" the dtype's MSL type), or "" when the op is
// not one of the tables' (convert/compare/select are spelled by ElemExpr).
//
// The float spellings are the tables' (byte-identical where the semantics
// already matched XLA:CPU); what differs by dtype:
//   not / and / or / xor   pred: logical (!, &&, ||, !=); integers: bitwise
//                          (~, &, |, ^) -- C's promotions make the narrow
//                          types exact (the typed destination truncates)
//   maximum / minimum      floats: mj_max / mj_min (MLX's NaN-propagating
//                          ones); integers and pred: metal::max / metal::min
//   clamp                  floats: mj_min(mj_max(x, lo), hi), the
//                          interpreted handler's order; others: metal::
//   sign                   floats: mj_sign; integers: (x > 0) - (x < 0)
//   log_plus_one           f16/bf16 compute in float (MLX's half overload
//                          resolution, its bfloat overload)
//   mj.concat              the bitwise OR of disjoint zero-padded parts, on
//                          the float's bits for a float
//   add / subtract /       i32, i64: through uint / ulong (XLA wraps; C's
//   multiply / negate      signed overflow is undefined and folded); ui16
//                          multiply likewise (it promotes to int)
//   divide                 integers: mj_div (XLA's x / 0 and INT_MIN / -1)
std::string MslSpelling(const std::string& op, const std::string& dtype) {
  const bool fl = MslFloatDt(dtype);
  const bool pred = dtype == "i1";
  if (op == "stablehlo.not") return pred ? "(!({0}))" : "(~({0}))";
  if (op == "stablehlo.and") return pred ? "({0} && {1})" : "({0} & {1})";
  if (op == "stablehlo.or") return pred ? "({0} || {1})" : "({0} | {1})";
  if (op == "stablehlo.xor") return pred ? "({0} != {1})" : "({0} ^ {1})";
  // XLA's integer add / subtract / multiply / negate WRAP; C's on a signed
  // `int` or `long` are undefined on overflow, and the shader compiler
  // reasons through that: `(-x) > 0` compiled as `x < 0` (true at INT_MIN,
  // where the wrapped -x is INT_MIN itself), `x * x >= 0` as true, a
  // saturating `where(c + 1 > c, c + 1, c)` as a plain increment that wrapped
  // to INT_MIN.  Spelled through the unsigned twin, whose arithmetic is
  // defined modulo 2^n, and reinterpreted back: the same instructions, and
  // nothing for the compiler to assume.  The narrower types promote to
  // `int`, where none of these can overflow -- except a uint16 product
  // (65535 * 65535 > INT_MAX), which takes the same route.
  if (dtype == "i32" || dtype == "i64" ||
      (dtype == "ui16" && op == "stablehlo.multiply")) {
    const bool w = dtype == "i64";
    const std::string u = w ? "ulong" : "uint";
    const std::string t = dtype == "ui16" ? "ushort" : (w ? "long" : "int");
    auto wrap = [&](const std::string& expr) {
      return dtype == "ui16" ? absl::StrCat("((", t, ")(", expr, "))")
                             : absl::StrCat("as_type<", t, ">(", expr, ")");
    };
    auto bin = [&](const char* o) {
      return wrap(absl::StrCat("(", u, ")({0}) ", o, " (", u, ")({1})"));
    };
    if (op == "stablehlo.add") return bin("+");
    if (op == "stablehlo.subtract") return bin("-");
    if (op == "stablehlo.multiply") return bin("*");
    if (op == "stablehlo.negate")
      return wrap(absl::StrCat(w ? "0ul" : "0u", " - (", u, ")({0})"));
  }
  // Integer max/min/clamp/sign cast every operand to the op's own type: a
  // literal is an `int` (or `long`), and `metal::max(ushort_x, 1)` -- what a
  // `jnp.clip` of a uint16 spelled -- is ambiguous, as is `metal::sign` on
  // ANY integer (metal::sign is float-only).  Those kernels never built:
  // the executor retired them at their first launch and reran the program
  // on the compiled-graph path, correct but paying a failed build per plan.
  // Sign is spelled as MLX's integer Sign is, `(x > 0) - (x < 0)`.
  if (op == "stablehlo.maximum" && !fl)
    return "metal::max(({T})({0}), ({T})({1}))";
  if (op == "stablehlo.minimum" && !fl)
    return "metal::min(({T})({0}), ({T})({1}))";
  if (op == "stablehlo.sign" && !fl)
    return "(({T})((({0}) > ({T})0) - (({0}) < ({T})0)))";
  // Integer divide: XLA's x / 0 and INT_MIN / -1 (`mj_div`, the header);
  // the casts pick the overload for a literal operand.
  if (op == "stablehlo.divide" && !fl && !pred)
    return "mj_div(({T})({0}), ({T})({1}))";
  if (op == "stablehlo.log_plus_one" && dtype != "f32")
    return "mj_log1p((float)({0}))";
  // exp2 / log2 on the halves: computed in f32 and rounded once, as XLA:CPU
  // (promoted libm calls) and the interpreted handler (`real_exp2`) do.
  if (op == "stablehlo.exp2" && dtype != "f32")
#if defined(METALJAX_MLX_HAS_EXP2) && METALJAX_MLX_HAS_EXP2
    return "(({T})metal::precise::exp2((float)({0})))";
#else
    return "(({T})mj_exp2((float)({0})))";
#endif
  if (op == "stablehlo.log2" && dtype != "f32")
    return "(({T})metal::precise::log2((float)({0})))";
  // fma: one rounding in the result type, f32 and (native half) f16 -- the
  // interpreted kernel's `metal::fma`; the analyzer admits nothing else.
  if (op == "stablehlo.fma")
    return "metal::fma(({T})({0}), ({T})({1}), ({T})({2}))";
  if (op == "clamp")
    return fl ? "mj_min<{T}>(mj_max<{T}>({1}, {0}), {2})"
              : "metal::min(metal::max(({T})({1}), ({T})({0})), ({T})({2}))";
  if (op == "mj.concat") {
    if (dtype == "f32")
      return "as_type<float>(as_type<uint>({0}) | as_type<uint>({1}))";
    // (ushort | ushort promotes to int; the 16-bit cast is what as_type
    // needs to see a 2-byte value.)
    if (dtype == "f16")
      return "as_type<half>((ushort)(as_type<ushort>({0}) | "
             "as_type<ushort>({1})))";
    if (dtype == "bf16")
      return "as_type<bfloat16_t>((ushort)(as_type<ushort>({0}) | "
             "as_type<ushort>({1})))";
    return pred ? "({0} || {1})" : "({0} | {1})";
  }
  auto u = MslUnaryOps().find(op);
  if (u != MslUnaryOps().end()) return u->second;
  auto b = MslBinaryOps().find(op);
  if (b != MslBinaryOps().end()) return b->second;
  return "";
}

const std::map<std::string, std::string>& MslCompareOps() {
  static const auto* m = new std::map<std::string, std::string>{
      {"EQ", "=="}, {"NE", "!="}, {"LT", "<"},
      {"LE", "<="}, {"GT", ">"},  {"GE", ">="}};
  return *m;
}

const std::string& MslTypeName(const std::string& dtype) {
  auto it = MslDtypes().find(dtype);
  if (it == MslDtypes().end()) MslDecline(absl::StrCat("dtype ", dtype));
  return it->second;
}

const std::string& MslTDecl() { return Flags().t_decl; }

// msl_scan.py `_vol_load`: a load the shader compiler must not cache across
// loop iterations.
std::string MslVolLoad(const std::string& type, const std::string& buf,
                       const std::string& off) {
  if (Flags().volatile_mode == "load")
    return absl::StrCat("(*(volatile device const ", type, "*)&", buf, "[", off,
                        "])");
  return absl::StrCat(buf, "[", off, "]");
}

int64_t MslRegLimit() { return Flags().reg_limit; }
int64_t MslNumel(const MslShape& s) { return Numel(s); }
MslShape MslRowmajor(const MslShape& shape) { return Rowmajor(shape); }
std::string MslDump(const Sym* s) { return Dump(s); }
std::vector<Sym*> MslCollectDots(const std::vector<Sym*>& roots) {
  return CollectDots(roots);
}
bool MslDebug() { return Flags().debug; }
bool MslEnabled() { return Flags().enabled; }
bool MslVolatileIsTmap() { return Flags().volatile_mode == "tmap"; }

// msl_scan.py `_literal`.
std::string MslLiteral(const Sym* s) {
  if (s->dtype == "i1") return s->ival != 0 ? "true" : "false";
  const bool is_int = s->dtype == "int" || s->dtype == "long" ||
                      (!s->dtype.empty() &&
                       (s->dtype[0] == 'i' ||
                        (s->dtype[0] == 'u' && s->dtype.size() > 1 &&
                         s->dtype[1] == 'i')) &&
                       s->dtype != "i1");
  if (is_int) {
    if (s->uns && s->ival < 0)
      return absl::StrCat(static_cast<uint64_t>(s->ival), "ull");
    // INT64_MIN has no decimal spelling: `-9223372036854775808` is unary
    // minus on a literal no signed type holds, and Metal evaluated it as 0
    // (`x + INT64_MIN` returned x under jax_enable_x64).
    if (s->ival == std::numeric_limits<int64_t>::min())
      return "(-9223372036854775807L - 1L)";
    return absl::StrCat(s->ival);
  }
  const double v = s->dval;
  if (v != v) {
    // `NAN` is the canonical quiet NaN (+, payload 0).  Any other NaN keeps
    // its own bits: a select or a concat moves them, as XLA:CPU does (and
    // the interpreted body, which holds the constant as a buffer, for f32
    // and f16 -- its bf16 select canonicalizes; `Sym::fbits`).
    const uint64_t canon = s->dtype == "f32"   ? 0x7FC00000u
                           : s->dtype == "f16" ? 0x7E00u
                                               : 0x7FC0u;
    if (s->has_fbits && s->fbits != canon) {
      if (s->dtype == "f32")
        return absl::StrFormat("mj_f32_bits(0x%08Xu)",
                               static_cast<uint32_t>(s->fbits));
      return absl::StrFormat("%s((ushort)0x%04X)",
                             s->dtype == "f16" ? "mj_f16_bits" : "mj_bf16_bits",
                             static_cast<uint32_t>(s->fbits & 0xFFFF));
    }
    return s->dtype == "bf16" ? "((bfloat16_t)NAN)" : "NAN";
  }
  if (v > 0 && std::isinf(v))
    return s->dtype == "bf16" ? "((bfloat16_t)INFINITY)" : "INFINITY";
  if (v < 0 && std::isinf(v))
    return s->dtype == "bf16" ? "((bfloat16_t)(-INFINITY))" : "(-INFINITY)";
  // Python's `repr(float)` -- the shortest decimal that round-trips -- with a
  // decimal point forced, since `1f` is not a float literal in MSL.
  std::string out = absl::StrFormat("%.17g", v);
  for (int prec = 1; prec < 17; prec++) {
    const std::string cand = absl::StrFormat("%.*g", prec, v);
    if (std::strtod(cand.c_str(), nullptr) == v) {
      out = cand;
      break;
    }
  }
  if (out.find('.') == std::string::npos &&
      out.find('e') == std::string::npos &&
      out.find("inf") == std::string::npos &&
      out.find("nan") == std::string::npos)
    absl::StrAppend(&out, ".0");
  // A bf16 constant is emitted AS bf16: a bare float literal makes a call
  // like metal::max(x, 0.5f) ambiguous (the bfloat, float and half overloads
  // are all one implicit conversion away), and typing the literal is also
  // the HLO's own arithmetic -- a bf16 op computes on bf16 values.  f32 and
  // f16 literals keep Stage 1's exact spelling.
  if (s->dtype == "bf16")
    return absl::StrCat("((bfloat16_t)", out, "f)");
  return absl::StrCat(out, "f");
}

// msl_scan.py `_off_strided`: lane-offset expression from explicit element
// strides (scalar mode).
std::string MslOffStrided(const MslShape& shape, const MslShape& strides,
                          const MslShape& lane, int64_t base) {
  MslShape dims(shape), sts(strides);
  while (dims.size() < lane.size()) {
    dims.insert(dims.begin(), 1);
    sts.insert(sts.begin(), 0);
  }
  if (dims.size() > lane.size()) {
    const size_t extra = dims.size() - lane.size();
    for (size_t i = 0; i < extra; i++)
      if (dims[i] != 1)
        MslDecline(absl::StrCat("shape ", Join(shape), " vs lane ", Join(lane)));
    sts.erase(sts.begin(), sts.begin() + extra);
    dims.erase(dims.begin(), dims.begin() + extra);
  }
  std::vector<std::string> terms;
  if (base != 0) terms.push_back(absl::StrCat(base, "u"));
  for (size_t i = 0; i < dims.size(); i++) {
    if (dims[i] == 1 || sts[i] == 0) continue;
    if (dims[i] != lane[i])
      MslDecline(absl::StrCat("shape ", Join(shape), " vs lane ", Join(lane)));
    terms.push_back(absl::StrCat("c", i, " * ", sts[i], "u"));
  }
  return terms.empty() ? "0u" : absl::StrJoin(terms, " + ");
}

// msl_scan.py `_lane_offset`: a tensor's flat offset given lane coords.
std::string MslLaneOffset(const MslShape& shape, const MslShape& lane) {
  MslShape rs(shape);
  while (rs.size() < lane.size()) rs.insert(rs.begin(), 1);
  if (rs.size() > lane.size()) {
    const size_t extra = rs.size() - lane.size();
    for (size_t i = 0; i < extra; i++)
      if (rs[i] != 1)
        MslDecline(absl::StrCat("shape ", Join(shape), " vs lane ", Join(lane)));
    rs.erase(rs.begin(), rs.begin() + extra);
  }
  MslShape strides(rs.size(), 0);
  int64_t acc = 1;
  for (size_t i = rs.size(); i-- > 0;) {
    strides[i] = rs[i] != 1 ? acc : 0;
    acc *= rs[i];
  }
  for (size_t i = 0; i < rs.size(); i++)
    if (rs[i] != 1 && rs[i] != lane[i])
      MslDecline(absl::StrCat("shape ", Join(shape), " vs lane ", Join(lane)));
  std::vector<std::string> terms;
  for (size_t i = 0; i < strides.size(); i++)
    if (strides[i] != 0)
      terms.push_back(absl::StrCat("c", i, " * ", strides[i], "u"));
  return terms.empty() ? "0u" : absl::StrJoin(terms, " + ");
}

// msl_scan.py `_aliased_state_moves`: state slots that must be snapshotted
// before the per-iteration parallel assignment.  An update that IS verbatim
// another state register (a rotating carry list) would otherwise read a slot
// an earlier assignment has already overwritten.
std::vector<int64_t> MslAliasedStateMoves(
    const std::vector<std::string>& srcs) {
  std::map<std::string, int64_t> live;
  for (size_t k = 0; k < srcs.size(); k++)
    live[absl::StrCat("st", k)] = static_cast<int64_t>(k);
  std::set<int64_t> out;
  for (size_t j = 0; j < srcs.size(); j++) {
    auto it = live.find(srcs[j]);
    if (it != live.end() && it->second != static_cast<int64_t>(j))
      out.insert(it->second);
  }
  return std::vector<int64_t>(out.begin(), out.end());
}

bool MslLaneSuffix(const MslShape& lane, const MslShape& shape) {
  if (shape.empty()) return false;
  MslShape nz;
  for (int64_t d : shape)
    if (d != 1) nz.push_back(d);
  if (nz.empty() || nz.size() > lane.size()) return false;
  return std::equal(nz.begin(), nz.end(), lane.end() - nz.size());
}

// msl_scan.py `_reg_src`: the read expression for a value held in `R`
// registers when the write loop runs over a target of `tgt_R`.
std::string MslRegSrc(const std::string& name, int64_t R, int64_t tgt_R,
                      const std::string& what) {
  if (R > 1 && R != tgt_R)
    MslDecline(absl::StrCat(what, ": value holds ", R, " registers, target "
                            "holds ", tgt_R,
                            " (register axis mapped onto a lane dim)"));
  return R > 1 ? absl::StrCat(name, "[r]") : name;
}

// ================================================================ the plan

MslPlanned::MslPlanned(const MslEnv& env, mlir::Block& body,
                       int64_t counter_pos, int64_t trip_in, int64_t start_in,
                       bool no_coop_flip, bool no_inlane_dot, Fired* fired) {
  env_ = &env;
  trip = trip_in;
  start = start_in;
  const size_t nargs = body.getNumArguments();

  MslAnalyzer an(env, arena_, body, counter_pos, trip, start, no_inlane_dot,
                 fired);
  std::vector<Sym*> rets = an.Analyze();
  if (rets.size() != nargs) MslDecline("terminator mismatch");

  // Re-key stacked-update info by carry position, then intern the DAG.
  std::map<int64_t, std::pair<Sym*, Sym*>> upd;
  for (size_t i = 0; i < rets.size(); i++) {
    Sym* s = rets[i];
    if (s->kind == SymKind::kLeaf && s->leaf == LeafKind::kUpdated) {
      auto it = an.updates.find(s);
      if (it != an.updates.end())
        upd[static_cast<int64_t>(i)] = it->second;
    }
  }
  Canonicalizer canon;
  for (Sym*& s : rets) s = canon(s);
  for (auto& kv : upd) {
    kv.second.first = canon(kv.second.first);
    kv.second.second = canon(kv.second.second);
  }

  std::map<int64_t, int> state_pos_to_id;
  for (size_t i = 0; i < rets.size(); i++) {
    const int64_t pos = static_cast<int64_t>(i);
    Sym* s = rets[i];
    if (s->kind == SymKind::kLeaf && s->leaf == LeafKind::kArg &&
        s->source.kind == SrcKind::kCarry && s->source.carry == pos) {
      passthrough.push_back(static_cast<int>(pos));
    } else if (s->kind == SymKind::kCounter) {
      // A SymCounter can only be seeded at `counter_pos`, so `base == pos`
      // says this position IS the induction variable and its update is the
      // `+1` the cond's contract needs.  A DIFFERENT position that happens to
      // evaluate to an affine function of the loop index (`p' = 2*i`) has
      // `base != pos` and declines: the value is right, but the post-kernel
      // rule for a counter is `carry + delta*trip`, which such a carry does
      // not satisfy.
      if (s->base != pos || s->a != 1) MslDecline("non-increment counter");
      counters.emplace_back(static_cast<int>(pos), s->b);
    } else if (s->kind == SymKind::kLeaf && s->leaf == LeafKind::kUpdated) {
      if (!(s->source.kind == SrcKind::kCarry && s->source.carry == pos))
        MslDecline("update aliasing");
      // A VIEW of the updated carry (a transpose, reshape or slice of the
      // dynamic_update_slice result) clones the leaf without its update
      // record: there is no write to emit, and the null value below would be
      // dereferenced by the squeeze.
      if (upd.find(pos) == upd.end())
        MslDecline("a view of an updated carry returned as the carry");
      Sym* idx = upd[pos].first;
      Sym* val = upd[pos].second;
      if (ContainsAccDot(val))
        MslDecline(absl::StrCat("acc in stacked write: ", Dump(val)));
      stacked_.emplace_back(pos, idx, val);
    } else {
      // The induction variable itself, updated by something other than the
      // `+1` the counted-loop analysis matched.  Unreachable via
      // `_analyze_counted`, kept as the cheap assertion that it is.
      if (an.counter_seeded.count(pos))
        MslDecline(absl::StrCat("loop counter carry ", pos,
                                " with non-affine update: ", KindName(s)));
      std::vector<Sym*> accs;
      std::vector<int> groups;   // MatchAccumExact's encoding
      // An f32 carry accumulates as Stage 1 did (one post-kernel sum of
      // every term over every step: f32 reassociation, ULP-level); a bf16 or
      // f16 one rounds per step, as the program does (`MatchAccumExact`,
      // which only `MslPlan::exact_accumulate`'s two half types run).  An
      // INTEGER carry keeps the one sum: wrapping addition is associative,
      // so it is exact in any order (review round 5: routing integers
      // through the exact chain planned a kernel that threw "exact
      // accumulation of an unsupported dtype" at its first launch and was
      // retired -- `cnt + xs.sum(0)` over int32 ran 5-24x slower, right).
      const std::string acc_dt =
          Dt(body.getArgument(static_cast<unsigned>(pos)));
      const bool exact = acc_dt == "bf16" || acc_dt == "f16";
      if (exact ? MatchAccumExact(s, pos, &accs, &groups)
                : MatchAccum(s, pos, &accs)) {
        accums_.emplace_back(pos, accs);
        acc_groups.push_back(std::move(groups));
        continue;
      }
      if (ContainsAccDot(s))
        MslDecline(absl::StrCat("acc-dot outside accumulator update: ",
                                Dump(s)));
      state_pos_to_id[pos] = static_cast<int>(states_.size());
      states_.emplace_back(pos, s);
    }
  }

  // ...and a divisor reading an f32 subnormal constant the kernel would
  // take as an INPUT: a loop-invariant carry's init (a closed-over array is
  // one), or a capture or hoisted value the analyzer could not see as a
  // constant (`Lookup` folds only a captured splat stablehlo.constant).
  // The kernel would divide by Metal's flushed value where the
  // interpreted body folds (~/.cache/metaljax-bench/logs/jax0120/
  // narrowfloat-review3-sem/carry_ab-6af424e0.log, C2b-C2h).
  if (kSubnormalDivFold && env.subnormal_f32 && !an.f32_divisors.empty()) {
    const std::set<int> pass(passthrough.begin(), passthrough.end());
    mlir::Operation* loop = body.getParentOp();
    for (const Sym* d : an.f32_divisors) {
      if (AnySymBelow(d, [&](const Sym* s) {
            if (s->kind != SymKind::kLeaf) return false;
            mlir::Value v;
            if (s->source.kind == SrcKind::kCarry) {
              if (s->leaf != LeafKind::kArg ||
                  pass.count(static_cast<int>(s->source.carry)) == 0 ||
                  loop == nullptr ||
                  s->source.carry >=
                      static_cast<int64_t>(loop->getNumOperands()))
                return false;
              v = loop->getOperand(static_cast<unsigned>(s->source.carry));
            } else {
              v = s->source.value;
            }
            return v && env.subnormal_f32(v);
          }))
        MslDecline("an f32 divide by a subnormal constant input");
    }
  }

  for (mlir::BlockArgument a : body.getArguments()) {
    arg_shapes.push_back(ShapeOf(a));
    arg_dtypes.push_back(Dt(a));
  }

  // Squeeze interior unit dims out of classified values: row-major layout is
  // unchanged by them, and the lane-space unifier expects values shaped
  // (lane..., reg) without stray 1s.
  absl::flat_hash_map<Sym*, Sym*> squeeze_cache;
  auto squeeze_units = [&](Sym* sym) -> Sym* {
    const MslShape& shape = sym->shape;
    bool has_unit = false;
    for (size_t i = 0; i + 1 < shape.size(); i++)
      has_unit = has_unit || shape[i] == 1;
    if (shape.size() <= 1 || !has_unit) return sym;
    auto hit = squeeze_cache.find(sym);
    if (hit != squeeze_cache.end()) return hit->second;
    Sym* orig = sym;
    try {
      for (int64_t ax = static_cast<int64_t>(shape.size()) - 2; ax >= 0; ax--)
        if (sym->shape[ax] == 1) sym = an.DropDim(sym, ax);
    } catch (const MslUnsupported&) {
      // Keep whatever the walk reached, exactly as the Python's `pass` does.
    }
    squeeze_cache[orig] = sym;
    return sym;
  };
  for (auto& kv : states_) kv.second = squeeze_units(kv.second);
  for (auto& t : stacked_) std::get<2>(t) = squeeze_units(std::get<2>(t));

  // Resolve accumulator operands: reads of existing stacks are used directly
  // (with flips for reversed indexing); loop-computed values get hidden
  // per-step stacked outputs.
  std::function<MslAccSpec(Sym*)> resolve = [&](Sym* sym) -> MslAccSpec {
    MslAccSpec out;
    if (sym->kind == SymKind::kLeaf && sym->leaf == LeafKind::kRead &&
        sym->strides == Rowmajor(sym->shape) && sym->idx != nullptr &&
        (sym->idx->a == 1 || sym->idx->a == -1) && sym->offset == 0) {
      MslShape inner{1};
      if (sym->has_inner)
        inner.insert(inner.end(), sym->inner_shape.begin(),
                     sym->inner_shape.end());
      if (!sym->has_inner || Numel(sym->shape) == Numel(inner)) {
        // Only a FULL per-step block can be consumed directly as a buffer
        // slice; offset sub-windows need a hidden stack.
        //
        // ...and only of a buffer the loop does not mutate: the post-kernel
        // slices the source's INPUT, so a carry the body changes (a state, a
        // stacked output being written, another accumulator) was summed at
        // its init rows where the program reads its value at step t -- 18 of
        // 18 forms wrong in every mode, the same on the pre-fix binary
        // (review round 6: `acc + dsl(S, i).sum(0)` with S a state; a
        // stacked output written at row T-1-i and read at row i).  The
        // "read of a mutated carry" check below never saw these sources: it
        // walks the kernel's own expressions.
        if (sym->source.kind == SrcKind::kCarry &&
            std::find(passthrough.begin(), passthrough.end(),
                      static_cast<int>(sym->source.carry)) ==
                passthrough.end())
          MslDecline(absl::StrCat("accumulator read of a mutated carry ",
                                  sym->source.carry));
        out.kind = 1;
        out.source = sym->source;
        out.a = sym->idx->a;
        out.b = sym->idx->b;
        out.shape = sym->shape;
        return out;
      }
    }
    if (sym->kind == SymKind::kAccRed) {
      out.kind = 2;
      out.kids.push_back(resolve(sym->inner));
      out.dims = sym->dims;
      out.perm = sym->perm;
      out.shape = sym->shape;
      return out;
    }
    if (sym->kind == SymKind::kAccDot) {
      // The post-kernel dot is `mx::matmul`, which takes inexact types only:
      // an integer cross-lane dot planned a kernel whose launch threw and
      // was retired (the loop then ran interpreted, right), on every binary
      // since the native port (review round 5's audit).  Declined here, it
      // takes the compiled-graph path directly.
      if (!(sym->dtype == "f32" || sym->dtype == "bf16" || sym->dtype == "f16"))
        MslDecline(absl::StrCat("integer cross-lane dot accumulator ",
                                sym->dtype, " (the post-kernel matmul is "
                                "float-only)"));
      out.kind = 3;
      out.kids.push_back(resolve(sym->lhs));
      out.kids.push_back(resolve(sym->rhs));
      out.dims4 = sym->dims4;
      out.perm = sym->perm;
      out.lshape = sym->lhs->shape;
      out.rshape = sym->rhs->shape;
      return out;
    }
    if (ContainsAccDot(sym))
      MslDecline(absl::StrCat("acc under elementwise: ", Dump(sym)));
    // f32 or bf16: a hidden per-step stack is DECLARED f32 either way
    // (LowerMslPlan), so a bf16 operand is upconverted at the kernel's store
    // -- exactly: the post-kernel dot then runs in f32 and rounds per step
    // onto a bf16 carry's dtype (MslPlan::run's exact accumulation).
    if (sym->dtype != "f32" && sym->dtype != "bf16")
      MslDecline(absl::StrCat("accumulator operand dtype ", sym->dtype));
    for (size_t hi = 0; hi < hidden_.size(); hi++) {
      if (hidden_[hi].first == sym) {
        out.kind = 0;
        out.hidden = static_cast<int>(hi);
        return out;
      }
    }
    sym = squeeze_units(sym);
    for (size_t hi = 0; hi < hidden_.size(); hi++) {
      if (hidden_[hi].first == sym) {
        out.kind = 0;
        out.hidden = static_cast<int>(hi);
        return out;
      }
    }
    hidden_.emplace_back(sym, absl::StrCat("hid", hidden_.size()));
    out.kind = 0;
    out.hidden = static_cast<int>(hidden_.size()) - 1;
    return out;
  };
  for (const auto& kv : accums_) {
    std::vector<MslAccSpec> specs;
    for (Sym* a : kv.second) specs.push_back(resolve(a));
    acc_plans.emplace_back(static_cast<int>(kv.first), std::move(specs));
  }

  // ---- mode choice
  std::vector<Sym*> exprs0;
  for (const auto& kv : states_) exprs0.push_back(kv.second);
  for (const auto& t : stacked_) exprs0.push_back(std::get<2>(t));
  for (const auto& h : hidden_) exprs0.push_back(h.first);
  const std::vector<Sym*> dots = CollectDots(exprs0);
  const int64_t reg_limit = Flags().reg_limit;
  const int64_t dcap = Flags().no_dsize ? reg_limit : 4 * reg_limit;
  // Vector mode holds both dot operands in registers: one dimension may be
  // wide, but if BOTH are wide the register tails collapse occupancy.
  bool vector_ok = !dots.empty();
  for (const Sym* d : dots)
    vector_ok = vector_ok && std::min(d->csize, d->dsize) <= reg_limit &&
                std::max(d->csize, d->dsize) <= dcap;
  if (vector_ok) {
    mode = "vector";
    // ...unless the dots are square multiples of the state width: then coop is
    // eligible and measured faster at every batch size.
    if (Flags().coop_pref && !no_coop_flip) {
      std::set<int64_t> widths;
      for (const auto& kv : states_) {
        const MslShape& sh = arg_shapes[kv.first];
        if (!sh.empty()) widths.insert(sh.back());
      }
      if (widths.size() == 1) {
        const int64_t f = *widths.begin();
        bool multiples = true;
        for (const Sym* d : dots)
          multiples = multiples && d->csize % f == 0 && d->dsize % f == 0;
        if (f >= Flags().coop_pref_min_f && multiples) {
          if (fired != nullptr) fired->flipped = true;
          mode = "coop";
        }
      }
    }
  } else if (!dots.empty() || !accums_.empty()) {
    mode = "coop";
  } else if (NeedsRegisters(exprs0)) {
    mode = "vector";
  } else {
    mode = "scalar";
  }

  if (mode == "coop") {
    std::set<int64_t> widths;
    for (const auto& kv : states_) {
      const MslShape& sh = arg_shapes[kv.first];
      if (!sh.empty()) widths.insert(sh.back());
    }
    if (widths.size() != 1)
      MslDecline(absl::StrCat("coop: mixed state widths ",
                              absl::StrJoin(widths, ",")));
    F = *widths.begin();
    if (!(16 < F && F <= 1024) && !dots.empty()) {
      if (F > 1024) MslDecline(absl::StrCat("coop: width ", F, " > 1024"));
    }
    int64_t shared_bytes = 0;
    std::set<const Sym*> seen_data;
    for (const Sym* d : dots) {
      if (d->csize % F != 0 || d->dsize % F != 0)
        MslDecline(absl::StrCat("coop: dot ", d->csize, "x", d->dsize,
                                " not a multiple of F=", F));
      if (d->csize > 4096 || d->dsize > 4096)
        MslDecline("coop: dot too large");
      if (seen_data.insert(d->data).second) shared_bytes += 4 * d->csize;
      for (const MslRole& r : d->widx)
        if (r.kind == RoleKind::kData) MslDecline("coop: batched dot");
    }
    if (shared_bytes > 32768)
      MslDecline(absl::StrCat("coop: threadgroup memory ", shared_bytes,
                              "B > 32KB"));
    // Every threadgroup streams each dot's weight matrix from device memory
    // every timestep; beyond ~2M weight elements per step the redundant
    // traffic loses to the compiled matmul path.
    int64_t work = 0;
    std::set<const Sym*> uniq;
    for (const Sym* d : dots)
      if (uniq.insert(d).second) work += d->csize * d->dsize;
    Debug(absl::StrCat("coop dot work/lane/step: ", work));
    if (work > Flags().coop_cap)
      MslDecline(absl::StrCat("coop: dot work ", work, " elems/step > ",
                              Flags().coop_cap, " (matmul path wins)"));
    // ... and the traffic is denominated in the FEATURE width, not in the
    // total: each threadgroup re-streams F elements of every weight row it
    // touches, so a square cell at F=1024 loses to the compiled matmul even
    // when its total work is under the cap.  `rnn.1024` (1.05M elems/step, so
    // admitted by the cap Stage 1 tuned on gru/lstm.1024 at 3.1M and 11.5M) is
    // 1.50x SLOWER as a kernel; measured 2026-08-15, notes/cpp-p22-release.md.
    // This width cap is a deliberate DIVERGENCE from msl_scan.py, which has
    // the work cap only: lowering the work cap instead would take coop away
    // from 22 suite configurations to fix 2, and costs up to 1.73x on the
    // gru/mgru/lstm.512 rows it would hit.  METALJAX_MSL_COOP_MAX_F=0 restores
    // Stage 1's policy exactly.
    // Gated on there BEING a dot: with no weights to re-stream a wide
    // elementwise cell has none of the cost this cap is about.
    if (!dots.empty() && Flags().coop_max_f > 0 && F >= Flags().coop_max_f)
      MslDecline(absl::StrCat("coop: state width F=", F, " >= ",
                              Flags().coop_max_f, " (matmul path wins)"));
  }

  // ---- lane space
  MslShape lane;
  if (mode == "coop") {
    // Every contribution without the unit dims that follow its first
    // non-unit one: `CoopOff` places a value's non-unit lane dims
    // right-aligned, so such a unit dim is no lane coordinate.  Until
    // 0.12.0 a (B, 1) contribution -- the lane part of a stacked
    // `hn[:, None, :]` whose dot kept the unit-dim squeeze from dropping it
    // -- broadcast against the state's (B,) into a spurious (B, B) space, on
    // which the coop offsets put the state on one lane coordinate and the
    // stacked value on the other (review round 4; see CoopOff).  LEADING
    // unit dims cannot pair a non-unit dim with another and are kept: a
    // batch-1 cell keeps its (1, F) space and its kernel source.
    auto nonunit = [](const MslShape& s, bool drop_last) {
      MslShape out;
      const size_t n = drop_last && !s.empty() ? s.size() - 1 : s.size();
      bool lead = true;
      for (size_t i = 0; i < n; i++) {
        lead = lead && s[i] == 1;
        if (lead || s[i] != 1) out.push_back(s[i]);
      }
      return out;
    };
    for (const auto& kv : states_)
      lane = Bshape(lane, nonunit(arg_shapes[kv.first], true));
    for (const auto& t : stacked_) {
      const int64_t pos = std::get<0>(t);
      const MslShape& sh = arg_shapes[pos];
      if (sh.empty()) MslDecline("coop: rank-0 stacked output");
      if (sh.back() % F != 0) MslDecline("coop: width not multiple of F");
      lane = Bshape(lane, nonunit(StackedLaneDims(lane, std::get<2>(t)), false));
    }
    for (const auto& h : hidden_)
      lane = Bshape(lane, nonunit(h.first->shape, true));
    lane.push_back(F);
  } else if (mode == "vector") {
    // The full-rank (lane..., reg) carries first: they fix the space that a
    // lower-rank value -- one scalar per lane, no register dim -- is then
    // matched against instead of contributing its trailing lane dim as a
    // register.  Bshape commutes, so the order changes nothing else.
    std::vector<const Sym*> vals;
    for (const auto& kv : states_) vals.push_back(kv.second);
    std::stable_sort(vals.begin(), vals.end(),
                     [](const Sym* a, const Sym* b) {
                       return a->shape.size() > b->shape.size();
                     });
    for (const Sym* v : vals) lane = Bshape(lane, ValueLaneDims(lane, v->shape));
    for (const auto& t : stacked_)
      lane = Bshape(lane, StackedLaneDims(lane, std::get<2>(t)));
    for (const auto& h : hidden_)
      lane = Bshape(lane, ValueLaneDims(lane, h.first->shape));
  } else {
    for (const auto& kv : states_) lane = Bshape(lane, kv.second->shape);
    for (const auto& t : stacked_) {
      const MslShape& vs = std::get<2>(t)->shape;
      lane = Bshape(lane, vs.empty() ? MslShape{}
                                     : MslShape(vs.begin() + 1, vs.end()));
    }
  }
  lane_shape_ = lane;
  N = Numel(lane);
  if (N == 0) MslDecline("empty lane space");
  // A value shaped like the trailing dims of this lane space is ONE SCALAR
  // PER LANE (`LaneScalar`, metal_msl_emit.cc), and the vector emitter loads,
  // carries and writes it as such.  2125c96's guard, which declined a stacked
  // output of that shape in 1-D lane spaces, is subsumed: such a loop now
  // takes a kernel, and so do the carries and per-step reads of that shape
  // the guard never covered.

  // ---- device inputs
  for (const auto& kv : state_pos_to_id) state_args_[kv.first] = kv.second;
  Collect(exprs0);
  for (const auto& kv : weights_)
    if (wholes_.count(kv.first))
      MslDecline("weights also used elementwise");
  // Reads must come from pass-through carries or free captures -- never from
  // tensors this loop itself mutates.
  std::set<int64_t> mutated;
  for (const auto& t : stacked_) mutated.insert(std::get<0>(t));
  for (const auto& kv : states_) mutated.insert(kv.first);
  for (const auto& kv : accums_) mutated.insert(kv.first);
  for (const MslSrc& src : sources)
    if (src.kind == SrcKind::kCarry && mutated.count(src.carry))
      MslDecline("read of a mutated carry");
  for (int64_t s : an.hoisted_read_srcs)
    if (mutated.count(s)) MslDecline("hoisted read of a mutated carry");

  // Canonicalize weight layout to (data..., c, d): the output-feature dim at
  // unit stride makes threadgroup dot reads coalesced (the AD backward pass
  // contracts against W^T, which would otherwise read stride-F apart across
  // adjacent threads -- ~100x slower in coop mode).
  if (Flags().wnorm) {
    for (auto& kv : weights_) {
      const int sid = kv.first;
      Sym* wleaf = kv.second;
      auto dit = weight_dots_.find(sid);
      if (dit == weight_dots_.end() || dit->second.empty()) continue;
      const std::vector<Sym*>& ds = dit->second;
      // The launch replaces the source's buffer with the transposed copy
      // for EVERY use of the source (MslPlan::run's `bufs[sid]`), so a
      // source the kernel also reads per step -- a counter-indexed row of
      // the weight, `dynamic_slice(M, (i, 0))` beside `h @ M.T` in a
      // while_loop -- would read its rows out of the TRANSPOSED matrix.
      // Until 0.12.0 nothing checked (the 0.4.3 "reads & weights sid
      // overlap" leftover; review round 4: 16/16 coop, 8/12 vector wrong);
      // such a weight keeps its own layout (uncoalesced, correct), as the
      // bf16 conversion below already does.  An elementwise whole of a
      // weight source declined above.
      bool read_too = false;
      for (const ReadEntry& r : reads_) read_too = read_too || r.sid == sid;
      if (read_too) {
        Debug(absl::StrCat("msl weight layout: source ", sid,
                           " also read per step; not normalized"));
        continue;
      }
      const std::vector<MslRole> widx0 = ds[0]->widx;
      bool same = true;
      for (size_t i = 1; i < ds.size(); i++) same = same && ds[i]->widx == widx0;
      if (!same) continue;
      // All dots must read the SAME window of this source: the normalization
      // materializes one transformed buffer per source, which cannot serve two
      // different slices (gate splits of a fused weight index distinct
      // windows).
      const Sym* w0 = ds[0]->weight;
      bool one_window = true;
      for (size_t i = 1; i < ds.size(); i++)
        one_window = one_window && ds[i]->weight->shape == w0->shape &&
                     ds[i]->weight->strides == w0->strides &&
                     ds[i]->weight->offset == w0->offset;
      if (!one_window) continue;
      const size_t nd = wleaf->shape.size();
      std::vector<int64_t> perm;
      for (size_t i = 0; i < nd; i++)
        if (widx0[i].kind == RoleKind::kData) perm.push_back(i);
      for (size_t i = 0; i < nd; i++)
        if (widx0[i].kind == RoleKind::kC) perm.push_back(i);
      for (size_t i = 0; i < nd; i++)
        if (widx0[i].kind == RoleKind::kD) perm.push_back(i);
      bool identity = perm.size() == nd;
      for (size_t i = 0; i < perm.size() && identity; i++)
        identity = perm[i] == static_cast<int64_t>(i);
      if (identity && wleaf->strides == Rowmajor(wleaf->shape) &&
          wleaf->offset == 0)
        continue;
      MslNorm norm;
      norm.shape = wleaf->shape;
      norm.strides = wleaf->strides;
      norm.offset = wleaf->offset;
      norm.perm = perm;
      weight_norms[sid] = norm;
      MslShape new_shape;
      for (int64_t p : perm) new_shape.push_back(wleaf->shape[p]);
      wleaf->shape = new_shape;
      wleaf->strides = Rowmajor(new_shape);
      wleaf->offset = 0;
      std::vector<MslRole> new_widx;
      for (int64_t p : perm) new_widx.push_back(widx0[p]);
      for (Sym* d : ds) d->widx = new_widx;
    }
  }

  // bf16 dot weights fed as a per-call f32 copy (OFF by default -- see the
  // flag): flip the leaf to f32 -- the emitters and the packing pools
  // follow the dtype -- and the launch materializes the copy (bf16->f32 is
  // exact, so outputs are bit-identical).  f32 plans are untouched (the
  // pass only ever sees bf16 leaves).
  if (Flags().bf16_wconv > 0) {
    for (const auto& kv : weight_dots_) {
      const int sid = kv.first;
      if (kv.second.empty() || kv.second[0]->weight->dtype != "bf16") continue;
      // Read elsewhere at its own dtype (a time-indexed read or an
      // elementwise whole): the buffer cannot change type under it.  The
      // wholes_ overlap is already a decline; the reads_ one is caution.
      bool elsewhere = wholes_.count(sid) != 0;
      for (const ReadEntry& r : reads_) elsewhere = elsewhere || r.sid == sid;
      if (elsewhere) continue;
      // Distinct windows of one source are distinct interned leaves; the
      // gate charges their total.
      std::set<const Sym*> leaves;
      int64_t elems = 0;
      for (Sym* d : kv.second)
        if (leaves.insert(d->weight).second)
          elems += MslNumel(d->weight->shape);
      if (elems > Flags().bf16_wconv) continue;
      for (Sym* d : kv.second) d->weight->dtype = "f32";
      wconv.push_back(sid);
      Debug(absl::StrCat("msl bf16 wconv: source ", sid, " (", elems,
                         " elems) converted to f32 per call"));
    }
  }

  // ---- input packing: Metal caps kernels at 31 buffer bindings.  Deep fused
  // bodies (AD residual chains) can need far more inputs than that; pool
  // same-dtype inputs into one buffer per dtype with static element offsets
  // baked into the source.  0-dim inputs stay separate -- MLX passes those by
  // value, not as buffers.
  const int64_t raw_bind =
      static_cast<int64_t>(sources.size()) +
      2 * static_cast<int64_t>(states_.size()) +
      (MslVolatileIsTmap() ? 1 : 0) + static_cast<int64_t>(stacked_.size()) +
      static_cast<int64_t>(hidden_.size());
  if (raw_bind > Flags().pack_trigger) {
    std::map<int, Sym*> per_sid;
    // Any window of a source names the same BUFFER, and the pool slot is
    // sized from the buffer -- so the first entry stands for the source.
    for (const auto& kv : wholes_)
      if (!kv.second.empty()) per_sid.emplace(kv.first, kv.second.front().leaf);
    for (const ReadEntry& r : reads_) per_sid.emplace(r.sid, r.leaf);
    for (const auto& kv : weights_) per_sid.emplace(kv.first, kv.second);
    std::map<std::string, std::vector<std::pair<int, int64_t>>> by_dtype;
    for (const auto& kv : per_sid) {
      const MslShape bshape = BufferShape(kv.second);
      if (bshape.empty()) continue;
      // The slot size must equal what the launch actually concatenates:
      // weight-normalized sources are replaced by the materialized window
      // view, whose numel can differ from the source buffer's.
      auto norm = weight_norms.find(kv.first);
      const int64_t n = norm != weight_norms.end() ? Numel(norm->second.shape)
                                                   : Numel(bshape);
      by_dtype[kv.second->dtype].push_back({kv.first, n});
    }
    for (const auto& kv : by_dtype) {
      if (kv.second.size() < 2) continue;
      MslPackGroup g;
      g.name = absl::StrCat("pk", pack_groups.size());
      g.dtype = kv.first;
      int64_t off = 0;
      for (const auto& member : kv.second) {
        packed_[member.first] = {g.name, off};
        off += member.second;
        g.sids.push_back(member.first);
      }
      pack_groups.push_back(std::move(g));
    }
  }
  num_packed = static_cast<int64_t>(packed_.size());

  std::string src;
  if (mode == "coop") {
    src = EmitCoop();
  } else if (mode == "vector") {
    src = EmitVector();
  } else {
    src = EmitScalar();
  }
  if (ForceBuildFail())
    absl::StrAppend(&src, "\n_metaljax_forced_build_failure;\n");
  source = std::move(src);

  // Metal caps kernel buffer bindings at 31 (indices 0-30); MLX assigns them
  // sequentially to inputs then outputs.  If a plan still exceeds the cap,
  // reject so the loop takes the compiled-graph path instead of dying at
  // kernel build.  One slot for MLX.
  for (int i = 0; i < static_cast<int>(sources.size()); i++)
    if (packed_.count(i) == 0) unpacked.push_back(i);
  const int64_t n_bind = static_cast<int64_t>(unpacked.size()) +
                         static_cast<int64_t>(pack_groups.size()) +
                         2 * static_cast<int64_t>(states_.size()) +
                         (MslVolatileIsTmap() ? 1 : 0) +
                         static_cast<int64_t>(stacked_.size()) +
                         static_cast<int64_t>(hidden_.size());
  if (n_bind > 30)
    MslDecline(absl::StrCat("kernel needs ", n_bind,
                            " buffer bindings (Metal limit 31)"));

  // Kernel names must be process-unique: MLX caches compiled kernels by name.
  // The prefix differs from Stage 1's `mj_scan_` because a plan built here is
  // NOT the one that engine would have built for the same loop -- only the
  // source may share a cache entry, and only if it is identical.
  static std::atomic<int64_t> seq{0};
  kernel_name = absl::StrCat("mjn_scan_", ++seq);

  for (const auto& kv : states_) state_pos.push_back(static_cast<int>(kv.first));
  for (const auto& t : stacked_)
    stacked_pos.push_back(static_cast<int>(std::get<0>(t)));
  for (const auto& h : hidden_) {
    hidden_shapes.push_back(h.first->shape);
    hidden_names.push_back(h.second);
  }
}

// msl_scan.py `Plan._collect`: walk all expressions to collect leaves.
void MslPlanned::Collect(const std::vector<Sym*>& roots) {
  llvm::DenseSet<const Sym*> seen;
  std::function<void(Sym*)> walk = [&](Sym* s) {
    if (s == nullptr || !seen.insert(s).second) return;
    if (s->kind == SymKind::kElem) {
      for (Sym* a : s->args) walk(a);
    } else if (s->kind == SymKind::kPad || s->kind == SymKind::kRedReg ||
               s->kind == SymKind::kPerm || s->kind == SymKind::kAccRed) {
      // kPerm and kStack reach the emitters as the VALUE of a stacked write
      // (`_emit_vector`'s write-target arms), so their operands are emitted
      // and every invariant leaf under them has to be collected here.  While
      // an invariant leaf was keyed by source alone this was invisible: an
      // uncollected leaf simply resolved to whichever window of its source
      // was collected -- the same silent wrongness, one level down.
      walk(s->inner);
    } else if (s->kind == SymKind::kStack) {
      walk(s->sbase);
      for (const auto& kv : s->parts) walk(kv.second);
    } else if (s->kind == SymKind::kAccDot) {
      walk(s->lhs);
      walk(s->rhs);
    } else if (s->kind == SymKind::kDot) {
      walk(s->data);
      const int sid = SourceId(s->weight->source);
      weights_[sid] = s->weight;
      weight_dots_[sid].push_back(s);
    } else if (s->kind == SymKind::kLeaf) {
      if (s->leaf == LeafKind::kRead) {
        const int sid = SourceId(s->source);
        const std::string key =
            absl::StrCat(sid, "|", s->idx->a, "|", s->idx->b, "|",
                         Join(s->shape), "|", Join(s->strides), "|", s->offset);
        if (read_index_.find(key) == read_index_.end()) {
          read_index_[key] = reads_.size();
          reads_.push_back(ReadEntry{key, s, absl::StrCat("r", reads_.size()),
                                     sid, s->idx->a, s->idx->b});
        }
      } else if (s->leaf == LeafKind::kArg) {
        const int64_t pos = s->source.carry;
        if (state_args_.count(pos) == 0) AddWhole(SourceId(s->source), s);
      } else if (s->leaf == LeafKind::kWhole) {
        AddWhole(SourceId(s->source), s);
      } else if (s->leaf == LeafKind::kUpdated) {
        MslDecline("nested update use");
      }
    }
  };
  for (Sym* r : roots) walk(r);
}

namespace {
std::string SourceKeyString(const MslSrc& src) {
  if (src.kind == SrcKind::kCarry) return absl::StrCat("carry|", src.carry);
  const char* k = src.kind == SrcKind::kHoist ? "hoist" : "free";
  return absl::StrCat(
      k, "|", reinterpret_cast<uintptr_t>(src.value.getAsOpaquePointer()));
}
}  // namespace

int MslPlanned::SourceId(const MslSrc& src) {
  const std::string key = SourceKeyString(src);
  auto it = source_ids_.find(key);
  if (it != source_ids_.end()) return it->second;
  const int id = static_cast<int>(sources.size());
  source_ids_[key] = id;
  sources.push_back(src);
  return id;
}

int MslPlanned::SourceKey(const MslSrc& src) const {
  auto it = source_ids_.find(SourceKeyString(src));
  if (it == source_ids_.end()) MslDecline("source not collected");
  return it->second;
}

MslShape MslPlanned::BufferShape(const Sym* leaf) const {
  if (leaf->leaf == LeafKind::kArg) return arg_shapes[leaf->source.carry];
  if (leaf->source.kind == SrcKind::kCarry)
    return arg_shapes[leaf->source.carry];
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(leaf->source.value.getType());
  if (!t) MslDecline("a source that is not a ranked tensor");
  MslShape out;
  for (int64_t d : t.getShape()) out.push_back(d);
  return out;
}

// The source expression for input `sid`: the plain binding name, or a pointer
// into its dtype pool when packed.
std::string MslPlanned::Src(int sid) const {
  auto it = packed_.find(sid);
  if (it == packed_.end()) return absl::StrCat("inp", sid);
  return absl::StrCat("(", it->second.first, " + ", it->second.second, "u)");
}

// What makes two loop-invariant loads the SAME load: one source, one window.
std::string MslPlanned::WindowKey(int sid, const Sym* leaf) {
  return absl::StrCat(sid, "|", Join(leaf->shape), "|", Join(leaf->strides),
                      "|", leaf->offset);
}

// Register an invariant leaf, one entry per distinct window.  The first window
// of a source keeps the plain `w<sid>` name, so every plan that reads each of
// its sources at a single window generates exactly the source it did before.
void MslPlanned::AddWhole(int sid, Sym* leaf) {
  const std::string key = WindowKey(sid, leaf);
  if (whole_index_.find(key) != whole_index_.end()) return;
  std::vector<WholeEntry>& v = wholes_[sid];
  std::string name = v.empty() ? absl::StrCat("w", sid)
                               : absl::StrCat("w", sid, "_", v.size());
  // The census signal for the nested-scan P0: a source read at more than one
  // window is what the source-keyed map used to collapse.  Two windows can
  // differ as KEYS and still address the same elements (unit dims a reshape
  // left behind); only a difference in the addressed elements was wrong
  // before, so the line says which -- "alias" is the wrongness, "benign" is
  // an extra load of the same data.
  if (!v.empty()) {
    auto squeeze = [](const Sym* s) {
      std::string out;
      for (size_t i = 0; i < s->shape.size(); i++)
        if (s->shape[i] != 1)
          absl::StrAppend(&out, s->shape[i], ":",
                          i < s->strides.size() ? s->strides[i] : 0, ",");
      return out;
    };
    const Sym* first = v.front().leaf;
    const bool alias =
        first->offset != leaf->offset || squeeze(first) != squeeze(leaf);
    Debug(absl::StrCat("msl invariant window: source ", sid, " window ",
                       v.size(), " ", alias ? "ALIAS" : "benign", " (shape [",
                       Join(leaf->shape), "] strides [", Join(leaf->strides),
                       "] offset ", leaf->offset, " vs first offset ",
                       first->offset, ")"));
  }
  whole_index_[key] = {sid, v.size()};
  v.push_back(WholeEntry{leaf, std::move(name)});
}

const MslPlanned::WholeEntry& MslPlanned::Whole(const Sym* leaf) const {
  auto it = whole_index_.find(WindowKey(SourceKey(leaf->source), leaf));
  if (it == whole_index_.end()) MslDecline("invariant leaf not collected");
  return wholes_.at(it->second.first)[it->second.second];
}

std::string MslPlanned::ReadName(const Sym* leaf) const {
  const int sid = SourceKey(leaf->source);
  const std::string key = absl::StrCat(sid, "|", leaf->idx->a, "|",
                                       leaf->idx->b, "|", Join(leaf->shape),
                                       "|", Join(leaf->strides), "|",
                                       leaf->offset);
  auto it = read_index_.find(key);
  if (it == read_index_.end()) MslDecline("read not collected");
  return reads_[it->second].name;
}

// =============================================================== entry point

std::shared_ptr<MslPlanned> BuildMslPlan(const MslEnv& env, mlir::Block& body,
                                         int64_t counter_pos, int64_t trip,
                                         int64_t start, std::string* why) {
  if (!MslEnabled() || trip <= 0) {
    if (why != nullptr) *why = "disabled";
    return nullptr;
  }
  // msl_scan.py `build_plan`: if a build using the coop-over-vector preference
  // or the in-lane small-dot rewrite fails deeper in analysis or emission,
  // retry with the heuristics that fired disabled, so neither can lose a plan
  // that used to build.  Any exception counts, not just a decline (an emitter
  // crash too).
  MslPlanned::Fired fired;
  std::string first_error;
  try {
    return std::make_shared<MslPlanned>(env, body, counter_pos, trip, start,
                                        false, false, &fired);
  } catch (const MslUnsupported& e) {
    first_error = e.msg;
  } catch (const std::exception& e) {
    first_error = e.what();
  }
  if (!(fired.flipped || fired.inlane)) {
    if (why != nullptr) *why = first_error;
    return nullptr;
  }
  Debug(absl::StrCat("msl_scan: retry without ",
                     fired.flipped ? "coop-flip " : "",
                     fired.inlane ? "inlane-dot" : "", " (first build: ",
                     first_error, ")"));
  try {
    return std::make_shared<MslPlanned>(env, body, counter_pos, trip, start,
                                        fired.flipped, fired.inlane, nullptr);
  } catch (const MslUnsupported& e) {
    if (why != nullptr) *why = e.msg;
  } catch (const std::exception& e) {
    if (why != nullptr) *why = e.what();
  }
  return nullptr;
}

}  // namespace metaljax
