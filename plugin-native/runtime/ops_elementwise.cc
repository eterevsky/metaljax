// metaljax native engine — elementwise ops (ported from Stage 1's
// src/metaljax/ops/elementwise.py, deleted 0.11.6, ef5774d).
//
// Unary and binary maps, comparison, select/clamp, the dtype convert, the
// complex64 accessors and the FFT, and the SWAR bit counts. Each handler is
// a transliteration of the Python one: where that table carried a dtype
// branch, so does the switch below, because the differential test compares
// output BYTES and both engines call the same MLX kernels.

#include "program.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <complex>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace metaljax {

namespace {

// stablehlo.divide / stablehlo.remainder on integers, as XLA:CPU computes
// them (xla/service/elemental_ir_emitter.cc `EmitIntegerDivide` /
// `EmitIntegerRemainder`): truncated division, with the two cases C leaves
// undefined given answers --
//
//   x / 0 == -1 (all-ones unsigned)      x % 0 == x
//   INT_MIN / -1 == INT_MIN              INT_MIN % -1 == 0
//
// -- by dividing by a SAFE divisor (1 wherever the real one is 0, or -1
// under INT_MIN) and selecting.  The divide itself is MLX's integer
// floor_divide, corrected to truncation.  Through MLX v0.32.0 that WAS
// Metal's own `x / y` (truncating; measured: mx.floor_divide(-7, 2) == -3);
// since v0.32.3 (#4515; a FloorDivide primitive since #4642, v0.32.4) it
// floors signed integers as its name says (-7 // 2 == -4), so the quotient
// takes +1 where the division was inexact and the signs differ, which is
// exactly where floor and truncation part.  The test is on MLX's remainder -- unchanged:
// floored, the divisor's sign -- so the correction costs a remainder, an xor,
// two compares, an and and an add, fused into the same kernel when the
// program is compiled.  Unsigned operands need none (floor == truncation).
// Metal's `/` on its
// own answered -sign(x) for x / 0 at 32 bits and narrower, all-ones unsigned
// for x != 0 but 0 for 0 / 0, and 0 at 64 bits -- and what a divide by a
// divisor the compiler can PROVE zero answers (`x / (x - x)`) is whatever the
// shader compiler folded it to.  Matched to XLA:CPU at Oleg's rule
// (2026-11-02: our bug, not present in stock jax -- fixed at a cost); the
// msl_scan kernel spells the same selects (`mj_div`, metal_msl.cc), so both
// paths are one again, and jnp's // and % (built on these) follow: x // 0 is
// -2 for signed x != 0 and -1 for 0 // 0, as on CPU.
//
// The remainder is `a - (a / bs) * bs` on the safe divisor `bs`: no product
// there can overflow (|q * bs| <= |a|), which the old `a - (a / b) * b` did
// at INT_MIN % -1.  (The Python engine's handler, transliterated until
// 0.12.0, divided MAGNITUDES -- abs(INT_MIN) wraps -- and answered
// int8(-128) / 2 == 64.)
struct IntSafeDiv {
  mx::array q;      // a / bs, truncated
  mx::array bs;     // the safe divisor
  mx::array zero;   // b == 0
  mx::array ones;   // -1 in the operand's type: XLA's x / 0
  // Signed only: a % bs, FLOORED (MLX's remainder), and where the truncated
  // quotient is the floored one + 1 (the truncated remainder is r - bs).
  std::optional<mx::array> r_floor;
  std::optional<mx::array> fix;
};

// One constant per value, shared by the tests and the selects: every scalar
// is an input of the fused kernel MLX's compile builds (`max_compile_arrays`,
// 24), so a divide spends three (unsigned) or four (signed) of them.
IntSafeDiv int_safe_div(const mx::array& a, const mx::array& b) {
  const mx::Dtype dt = a.dtype();
  // -1 in the operand's own type: all-ones for every width, signed or not
  // (int64 -1 converts modulo 2^n into each unsigned type).
  mx::array ones = mx::array(int64_t{-1}, dt);
  mx::array zero_c = mx::array(0, dt);
  mx::array zero = mx::equal(b, zero_c);
  mx::array unsafe = zero;
  if (!is_unsigned(dt)) {
    const int64_t lo = dt == mx::int8    ? INT8_MIN
                       : dt == mx::int16 ? INT16_MIN
                       : dt == mx::int32 ? INT32_MIN
                                         : INT64_MIN;
    unsafe = mx::logical_or(
        zero, mx::logical_and(mx::equal(b, ones),
                              mx::equal(a, mx::array(lo, dt))));
  }
  mx::array bs = mx::where(unsafe, mx::array(1, dt), b);
  mx::array q = mx::floor_divide(a, bs);
  if (is_unsigned(dt))
    return {std::move(q), std::move(bs), std::move(zero), std::move(ones),
            std::nullopt, std::nullopt};
  // Floor and truncation part where the division is inexact (a floored
  // remainder != 0) and the operands' signs differ (the xor's sign bit).
  mx::array r = mx::remainder(a, bs);
  mx::array fix = mx::logical_and(
      mx::not_equal(r, zero_c),
      mx::less(mx::bitwise_xor(a, bs), zero_c));
  q = mx::add(q, mx::astype(fix, dt));
  return {std::move(q), std::move(bs), std::move(zero), std::move(ones),
          std::move(r), std::move(fix)};
}

mx::array int_trunc_div(const mx::array& a, const mx::array& b) {
  IntSafeDiv d = int_safe_div(a, b);
  return mx::where(d.zero, d.ones, d.q);
}

mx::array int_trunc_rem(const mx::array& a, const mx::array& b) {
  IntSafeDiv d = int_safe_div(a, b);
  mx::array r = d.r_floor
                    ? mx::where(*d.fix, mx::subtract(*d.r_floor, d.bs),
                                *d.r_floor)
                    : mx::astype(mx::subtract(a, mx::multiply(d.q, d.bs)),
                                 a.dtype());
  return mx::where(d.zero, a, r);
}

// ops/elementwise._popcount: SWAR, in u64 for 64-bit operands and in u32
// for everything narrower (which is where the Python handler's astype
// goes). Every literal adopts the working dtype, as a python int does.
mx::array popcount_swar(mx::array u, bool wide) {
  mx::Dtype dt = mx::uint32;
  int64_t c1 = 0x55555555, c2 = 0x33333333, c4 = 0x0F0F0F0F, m = 0x01010101;
  int shift = 24;
  if (wide) {
    dt = mx::uint64;
    c1 = 0x5555555555555555LL;
    c2 = 0x3333333333333333LL;
    c4 = 0x0F0F0F0F0F0F0F0FLL;
    m = 0x0101010101010101LL;
    shift = 56;
  } else {
    u = mx::astype(u, mx::uint32);
  }
  auto k = [&](int64_t v) { return mx::array(v, dt); };
  u = mx::subtract(u, mx::bitwise_and(mx::right_shift(u, k(1)), k(c1)));
  u = mx::add(mx::bitwise_and(u, k(c2)),
              mx::bitwise_and(mx::right_shift(u, k(2)), k(c2)));
  u = mx::bitwise_and(mx::add(u, mx::right_shift(u, k(4))), k(c4));
  return mx::right_shift(mx::multiply(u, k(m)), k(shift));
}

// ops/elementwise._as_unsigned, resolved by tape.py: 0 casts (bool), 1
// views (signed), 2 leaves the operand alone (already unsigned).
mx::array as_unsigned(const mx::array& x, int64_t how, mx::Dtype u) {
  if (how == 0) return mx::astype(x, u);
  if (how == 1) return mx::view(x, u);
  return x;
}

// XLA shifts the operand's LOGICAL bits -- `bits` of them: the storage's
// width for a real type, 2 or 4 for the emulated sub-byte integers, whose
// int8/uint8 storage holds the VALUE (sign- or zero-extended).  These are
// the two views of those bits every shift is spelled with.  Same-width
// signedness changes are astype, which is modular (the Python engine's
// logical shift already round-tripped through it).
//
// The low `bits` bits, ZERO-extended, in the storage's unsigned twin: what a
// logical shift moves, and what the shift AMOUNT is compared by.
mx::array zext_bits(const mx::array& a, int64_t bits) {
  mx::array u = mx::astype(a, unsigned_of(a.dtype()));
  if (bits < 8 * static_cast<int64_t>(a.itemsize()))
    u = mx::bitwise_and(u, mx::array((int64_t{1} << bits) - 1, u.dtype()));
  return u;
}

// ...and SIGN-extended from bit bits-1, in the storage's signed twin: what an
// arithmetic shift moves, whatever the type's signedness.  XLA's AShr is an
// LLVM op on signless integers, so an unsigned operand's top bit fills too
// (uint8 0x80 >> 1 is 0xC0, not 0x40).
mx::array sext_bits(const mx::array& a, int64_t bits) {
  const mx::Dtype s = signed_of(a.dtype());
  if (bits >= 8 * static_cast<int64_t>(a.itemsize())) return mx::astype(a, s);
  // (z ^ half) - half on the zero-extended bits.
  mx::array z = mx::astype(zext_bits(a, bits), s);
  mx::array half = mx::array(int64_t{1} << (bits - 1), s);
  return mx::subtract(mx::bitwise_xor(z, half), half);
}

// kind: 0 shift_left, 1 shift_right_logical, 2 shift_right_arithmetic, by an
// amount already known to be below `bits`.  A sub-byte result may leave the
// type's range (a left shift, the logical shift of a negative i4, the
// arithmetic shift of a ui4 with its top bit set): the entry's regrid wraps
// it (metal_lowering.cc `IsIntGridWrapOp`).
mx::array shift_apply(int kind, const mx::array& a, const mx::array& b,
                      int64_t bits) {
  if (kind == 0) return mx::left_shift(a, b);
  if (kind == 1)
    return mx::astype(mx::right_shift(zext_bits(a, bits), zext_bits(b, bits)),
                      a.dtype());
  mx::array s = sext_bits(a, bits);
  return mx::astype(mx::right_shift(s, mx::astype(b, s.dtype())), a.dtype());
}

// What XLA yields for a shift by at least the operand's bit width: zero,
// except that an arithmetic shift keeps filling with the top bit.
mx::array shift_fill(int kind, const mx::array& a, int64_t bits) {
  if (kind == 2) {
    mx::array s = sext_bits(a, bits);
    const int w = static_cast<int>(s.itemsize()) * 8;
    return mx::astype(mx::right_shift(s, mx::array(w - 1, s.dtype())),
                      a.dtype());
  }
  return mx::zeros_like(a);
}

// ops/elementwise._shift_guard. Metal's shifts are mod-width (x86-style),
// XLA's saturate, and XLA compares the amount UNSIGNED against the width
// (elemental_ir_emitter's ICmpULT): a negative amount is a huge one, and
// saturates like it.  `at` is [static?, amount, bits]: whether the lowering
// found the amount to be a compile-time splat -- in which case only one arm
// is emitted, and `amount` is already `bits` when it is out of range -- and
// the operand's logical width.
mx::array shift_guard(int kind, const mx::array& a, const mx::array& b,
                      const std::vector<int64_t>& at) {
  const int64_t bits = at[2];
  if (at[0]) {
    return at[1] >= bits ? shift_fill(kind, a, bits)
                         : shift_apply(kind, a, b, bits);
  }
  mx::array bu = zext_bits(b, bits);
  mx::array over = mx::greater_equal(bu, mx::array(bits, bu.dtype()));
  return mx::where(over, shift_fill(kind, a, bits),
                   shift_apply(kind, a, b, bits));
}

// stablehlo.remainder on floats: C's fmod, which is EXACT (the remainder of
// two floats is always representable in their format, so there is one right
// answer, and np.fmod / jax-CPU give it).
//
// Neither MLX spelling can be trusted with it.  a - trunc(a / b) * b (the
// Python engine's, until 0.11.2's lax_test testOpAgainstNumpy594 caught it)
// rounds the quotient and the product: ~55 % of random elements wrong, 1.2e-6
// in f32, 2.2 in bf16, inf in f16 where a / b overflows.  mx::remainder is
// Metal's `fmod` plus a python-sign fix-up -- exact in MLX's PRECOMPILED
// kernels (the metallib is built -fno-fast-math, where `metal::fmod` is the
// precise one) but NOT once mx::compile fuses it: MLX JIT-builds fused
// kernels with the library defaults, and there `metal::fmod` is fast::fmod,
// x - y * trunc(x / y) again (measured: 72 of 20k f32 pairs and 82 bf16 ones
// wrong in a jit, sign flips and |r| >= |b| among them; 0 eager).
//
// So the remainder is its own small kernel, spelled with
// `metal::precise::fmod` so no compile option can take it back: fmod on the
// MAGNITUDES, then the dividend's sign -- a nonzero r takes a's, and a zero
// takes it too (a * 0 is +-0 with a's sign for every finite a; an infinite
// or NaN a has a NaN r and never reaches that arm).  Computed in float for
// every float dtype: fmod's result is exact in the operands' own format, so
// the store rounds nothing.  Bit-exact against np.fmod -- value and sign of
// zero, +-inf, NaN, tiny and huge divisors -- in f32, f16 and bf16, eager
// and fused (execute_test `_p50`).  One dispatch that does not fuse; float
// remainder is rare, and a wrong answer is not a speed.
const char kFmodSource[] = R"(
    uint i = thread_position_in_grid.x;
    float a = static_cast<float>(x[i]);
    float b = static_cast<float>(y[i]);
    float r = metal::precise::fmod(metal::abs(a), metal::abs(b));
    out[i] = static_cast<T>((r == 0.0f) ? a * 0.0f : ((a < 0.0f) ? -r : r));
)";

struct FmodState {
  std::mutex mu;
  std::optional<mx::fast::CustomKernelFunction> fn;
  // Per dtype: absent = never proven, false = would not build or answered
  // wrong (the fused-op fallback runs), true = the kernel runs.
  std::map<int, bool> ok;
};

FmodState& Fmod() {
  static FmodState* s = new FmodState();
  return *s;
}

int FmodKey(mx::Dtype dt) {
  if (dt == mx::float32) return 0;
  if (dt == mx::float16) return 1;
  if (dt == mx::bfloat16) return 2;
  return -1;
}

// Always on FLAT operands: the kernel indexes one dimension, and a rank-0
// operand would change its signature (MLX passes a 0-dim input by value) and
// with it the library -- one the lowering never proved.  Flat, every call of
// a dtype is the very kernel `prove_float_remainder` built.
mx::array fmod_launch(const mx::fast::CustomKernelFunction& fn,
                      const mx::array& a, const mx::array& b) {
  const int64_t n = static_cast<int64_t>(a.size());
  const int tg = static_cast<int>(std::min<int64_t>(n, 256));
  const mx::Shape flat{static_cast<mx::ShapeElem>(n)};
  mx::array r = fn({mx::reshape(a, flat), mx::reshape(b, flat)}, {flat},
                   {a.dtype()}, {static_cast<int>(n), 1, 1}, {tg, 1, 1},
                   {{"T", a.dtype()}}, std::nullopt, false, {})[0];
  return mx::reshape(r, a.shape());
}

// The fused-op arm, for a dtype the kernel could not be proven on (and a
// zero-size or >2^31-element operand): mx::remainder is exact wherever it
// is not fused.
mx::array fmod_ops(const mx::array& a, const mx::array& b) {
  mx::array r = mx::remainder(mx::abs(a), mx::abs(b));
  return mx::where(mx::equal(r, weak(0.0, r)), mx::multiply(a, weak(0.0, a)),
                   mx::where(mx::less(a, weak(0.0, a)), mx::negative(r), r));
}

mx::array float_remainder(const mx::array& a0, const mx::array& b0) {
  mx::array a = a0, b = b0;
  if (a.shape() != b.shape()) {
    std::vector<mx::array> ab = mx::broadcast_arrays({a, b});
    a = ab[0];
    b = ab[1];
  }
  const int key = FmodKey(a.dtype());
  if (key < 0 || b.dtype() != a.dtype() || a.size() == 0 ||
      a.size() >= (size_t{1} << 31))
    return fmod_ops(a, b);
  FmodState& st = Fmod();
  std::optional<mx::fast::CustomKernelFunction> fn;
  {
    std::lock_guard<std::mutex> lock(st.mu);
    auto it = st.ok.find(key);
    if (it == st.ok.end() || !it->second) return fmod_ops(a, b);
    fn = st.fn;
  }
  return fmod_launch(*fn, a, b);
}

}  // namespace

bool prove_float_remainder(mx::Dtype dt) {
  const int key = FmodKey(dt);
  if (key < 0) return false;
  FmodState& st = Fmod();
  std::lock_guard<std::mutex> lock(st.mu);
  auto it = st.ok.find(key);
  if (it != st.ok.end()) return it->second;
  bool ok = false;
  std::vector<mx::array> held;   // the probe's arrays, across a retire (gdn.cc)
  try {
    if (!st.fn.has_value())
      st.fn = mx::fast::metal_kernel("mjn_fmod", {"x", "y"}, {"out"},
                                     kFmodSource);
    // Built at its first eval, so prove it here, synchronously, on the
    // cases that tell a precise fmod from a fast one and the sign rules
    // from a careless spelling: fmod(5.5, 2) = 1.5, fmod(-4, 2) = -0,
    // fmod(-7, -2.5) = -2, fmod(1, 0) = NaN, and 0.2578125 = 16 * 0.01611328125
    // exactly, where x - y * trunc(x / y) answers y instead of 0.  TWICE:
    // MLX binds an operand of fewer than 8 elements in the `constant`
    // address space and a larger one in `device`, which is a different
    // kernel (and library) -- so both are the ones that later run.
    const std::vector<float> av{5.5f, -4.0f, -7.0f, 1.0f, 0.2578125f};
    const std::vector<float> bv{2.0f, 2.0f, -2.5f, 0.0f, 0.01611328125f};
    ok = true;
    for (int reps : {1, 4}) {
      std::vector<float> ar, br;
      for (int k = 0; k < reps; k++) {
        ar.insert(ar.end(), av.begin(), av.end());
        br.insert(br.end(), bv.begin(), bv.end());
      }
      const int n = static_cast<int>(ar.size());
      mx::array a = mx::astype(mx::array(ar.data(), {n}, mx::float32), dt);
      mx::array b = mx::astype(mx::array(br.data(), {n}, mx::float32), dt);
      mx::array r = mx::astype(fmod_launch(*st.fn, a, b), mx::float32);
      held.insert(held.end(), {a, b, r});
      mx::eval(r);
      const float* v = r.data<float>();
      for (int k = 0; k < reps; k++, v += 5)
        ok = ok && v[0] == 1.5f && v[1] == 0.0f && std::signbit(v[1]) &&
             v[2] == -2.0f && std::isnan(v[3]) && v[4] == 0.0f &&
             !std::signbit(v[4]);
    }
    static const char* const kNames[] = {"f32", "f16", "bf16"};
    debug_print(ok ? std::string("float remainder kernel proven for ") +
                         kNames[key]
                   : std::string("float remainder kernel answered wrong for ") +
                         kNames[key] + "; the fused ops run instead");
  } catch (const std::exception& e) {
    retire_after_throw("the float remainder kernel probe");   // gdn.cc
    if (is_oom(e)) return false;   // the machine, not the kernel: unproven
    debug_print(std::string("float remainder kernel did not build (") +
                e.what() + "); the fused ops run instead");
    ok = false;
  }
  st.ok[key] = ok;
  return ok;
}

namespace {

// complex64 tanh / tan as ONE kernel of its own.  The formulation is
// XLA:CPU's (dtypes.cc `ctanh_parts`, which stays as the fallback): as an
// mx::compile composition its ~60 real ops split into several fused kernels
// that each stream the whole array (measured 7.6 ms at 1e7 elements, vs
// 0.45 for MLX's one-kernel tanh -- round2/ctime.txt), so the same
// arithmetic is spelled here once.  Custom kernels build with MathModeSafe
// (MLX CompileOptions' default), so no fast-math rewrite applies; fma is
// explicit.  The expm1 is Norbert Juffa's (MLX's kernels/expm1f.h) WITH the
// second Cody-Waite term of the ln 2 reduction that MLX's copy drops
// (dtypes.cc `expm1_accurate`: mx::expm1 is 10-3000 ULP for x >= 0.35).
// sin / cos are the kernel's own `mjn_sincos`, not metal::precise: the
// GPU's are 2-3 ULP (XLA:CPU's 0-1), and 4 cos^2 b doubles cos's relative
// error wherever it dominates the denominator -- small |a| at ANY b, not
// only near the poles -- which left complex tan / tanh up to 7 ULP off.
// mjn_sincos: Payne-Hanek reduction of |b| > pi/4 against a 96-bit window
// of 2/pi (every f32 b, no Cody-Waite range limit), r as hi + lo, Taylor
// polynomials on [-pi/4, pi/4] carrying the lo tail; results as hi + lo
// (hi alone <= 1 ULP), so 4 sin b cos b, 4 cos^2 b and the denominator are
// formed in double-float and each quotient corrected once.  Measured: <= 3
// ULP from the correctly rounded value on 9.4M points (XLA:CPU 4-5;
// notes/complex-tan-2026-11.md).
const char kCtanhHeader[] = R"(
constant uint mjn_2opi[12] = {
    0u, 0u, 0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u,
    0xdb629599u, 0x3c439041u, 0xfe5163abu, 0xdebbc561u, 0xb7246e3au,
    0x424dd2e0u};
// 2/pi = 0.[mjn_2opi[2]][mjn_2opi[3]]... (two zero words in front: the
// window of |b| just above pi/4 starts before the binary point).
inline uint mjn_win(uint a, uint c, uint sh) {
  return sh == 0u ? a : ((a << sh) | (c >> (32u - sh)));
}
// (sin b, its low part, cos b, its low part): hi + lo ~0.1 ULP.  The lo
// parts matter: tanh's denominator squares cos b, and from a ROUNDED cos
// (even a correctly rounded one) 4 cos^2 b carries twice its 0.5-ULP
// relative error, which near a binade edge of the result is 4-5 ULP.
inline float4 mjn_sincos(float b) {
  float ab = metal::abs(b);
  float rh = b, rl = 0.0f;
  uint q = 0u;
  if (!(ab <= 0.785398163f)) {
    // |b| = m 2^E, m a 24-bit integer.  Bits k <= E-2 of 2/pi contribute
    // multiples of 4 to m 2^E 2/pi, so the 96 bits from k = E-1 give the
    // quadrant (mod 4) and a 94-bit fraction: |b| 2/pi mod 4 = R 2^-94.
    uint ib = as_type<uint>(ab);
    int e = int(ib >> 23) - 150;
    ulong m = ulong((ib & 0x7fffffu) | 0x800000u);
    int u0 = e + 62;               // >= 38 here; <= 167 for inf / NaN
    int w = u0 >> 5;
    uint sh = uint(u0 & 31);
    uint t0 = mjn_2opi[w], t1 = mjn_2opi[w + 1], t2 = mjn_2opi[w + 2],
         t3 = mjn_2opi[w + 3];
    ulong p0 = m * ulong(mjn_win(t2, t3, sh));
    ulong p1 = m * ulong(mjn_win(t1, t2, sh)) + (p0 >> 32);
    ulong p2 = m * ulong(mjn_win(t0, t1, sh)) + (p1 >> 32);
    // fraction bits 93..30 (2^64 scale); rounding to the nearest quadrant
    // is the top bit, and the two's-complement view is the signed rest.
    ulong fr = (p2 << 34) | ((p1 & 0xffffffffull) << 2) |
               ((p0 & 0xffffffffull) >> 30);
    q = uint(p2 >> 30) + uint(fr >> 63);
    long sf = as_type<long>(fr) >> 1;   // fraction * 2^63, in [-2^62, 2^62)
    float fh = float(sf);
    float fl = float(sf - long(fh));
    fh *= 1.08420217e-19f;              // 2^-63, exact
    fl *= 1.08420217e-19f;
    // r = (fh + fl) pi/2 as rh + rl, pi/2 = 1.5707964 - 4.371139e-08
    float x = fh * 1.57079637f;
    float y = metal::fma(fh, 1.57079637f, -x);
    y = metal::fma(fl, 1.57079637f, y);
    y = metal::fma(fh, -4.37113883e-08f, y);
    rh = x + y;
    rl = y - (rh - x);
    if (b < 0.0f) { rh = -rh; rl = -rl; q = 0u - q; }
  }
  float s = rh * rh;
  float se = metal::fma(rh, rh, -s);         // rh^2 = s + se exactly
  float ps = metal::fma(metal::fma(metal::fma(2.75573192e-6f, s,
                                              -1.98412698e-4f), s,
                                   8.33333377e-3f), s, -1.66666672e-1f) * s;
  float si = metal::fma(rh, ps, metal::fma(rl, -0.5f * s, rl));
  float sn = rh + si;
  float snl = si - (sn - rh);
  float pc = metal::fma(metal::fma(metal::fma(-2.75573188e-7f, s,
                                              2.48015876e-5f), s,
                                   -1.38888892e-3f), s, 4.16666679e-2f);
  float h = 0.5f * s;
  float wv = 1.0f - h;
  float corr = (1.0f - wv) - h;
  float ct = metal::fma(s * s, pc,
                        metal::fma(-0.5f, se, metal::fma(-rh, rl, corr)));
  float cs = wv + ct;
  float csl = ct - (cs - wv);
  q &= 3u;
  float4 v = (q == 0u) ? float4(sn, snl, cs, csl)
           : (q == 1u) ? float4(cs, csl, -sn, -snl)
           : (q == 2u) ? float4(-sn, -snl, -cs, -csl)
                       : float4(-cs, -csl, sn, snl);
  if (ab == 0.0f) v.x = b;                   // sin(-0) = -0
  if (!metal::isfinite(b)) v = float4(b - b, 0.0f, b - b, 0.0f);
  return v;
}
inline float mjn_expm1(float a) {
  float j = metal::clamp(metal::rint(a * 1.442695f), -125.0f, 128.0f);
  float f = metal::fma(j, -6.93145752e-1f, a);
  f = metal::fma(j, -1.42860677e-6f, f);
  float s = f * f;
  float r = 1.97350979e-4f;
  r = metal::fma(r, f, 1.39309070e-3f);
  r = metal::fma(r, f, 8.33343994e-3f);
  r = metal::fma(r, f, 4.16668020e-2f);
  r = metal::fma(r, f, 1.66666716e-1f);
  r = metal::fma(r, f, 4.99999970e-1f);
  float u = (j == 1.0f) ? (f + 0.5f) : f;
  float v = metal::fma(r, s, u);
  float t = metal::ldexp(0.5f, int(j));
  float y = t - 0.5f;
  float x = (t - y) - 0.5f;
  float o = metal::fma(v, t, x) + y;
  o = o + o;
  if (j == 1.0f) o = v + v;
  if (j == 0.0f) o = v;
  if (a > 88.8f) o = INFINITY;
  if (a < -87.0f) o = -1.0f;
  if (a == 0.0f || metal::isnan(a)) o = a;
  return o;
}
inline float2 mjn_ctanh(float a, float b) {
  float e1 = mjn_expm1(a + a);
  float e2 = mjn_expm1(-(a + a));
  float4 sc = mjn_sincos(b);
  float sb = sc.x, sl = sc.y, cb = sc.z, cl = sc.w;
  float real_num = e1 - e2;
  // 4 sin b cos b and 4 cos^2 b as hi + lo from the hi + lo sin / cos, the
  // denominator -e1 e2 + 4 cos^2 b two-summed, and each quotient corrected
  // once against the low parts (skipped at 0 -- signed zeros -- and where
  // the correction is not finite: inf / NaN operands).
  float p = sb * cb;
  float pl = metal::fma(sb, cb, -p) + metal::fma(sb, cl, sl * cb);
  float imag_num = 4.0f * p;
  float c2 = cb * cb;
  float c2l = metal::fma(cb, cb, -c2) + 2.0f * (cb * cl);
  float m2 = -(e1 * e2);
  float d4 = 4.0f * c2;
  float den = m2 + d4;
  float dt = den - m2;
  float denl = ((m2 - (den - dt)) + (d4 - dt)) + 4.0f * c2l;
  float re = metal::precise::divide(real_num, den);
  float rc = metal::fast::divide(metal::fma(-re, den, real_num) - re * denl,
                                 den);
  if (re != 0.0f && metal::isfinite(rc)) re += rc;
  if (m2 == INFINITY) re = metal::copysign(1.0f, a);
  float im = metal::precise::divide(imag_num, den);
  float ic = metal::fast::divide(
      metal::fma(-im, den, imag_num) + 4.0f * pl - im * denl, den);
  if (im != 0.0f && metal::isfinite(ic)) im += ic;
  bool a_inf = metal::isinf(a), s_nan = metal::isnan(imag_num);
  if (s_nan && !a_inf) re = NAN;
  if (b == 0.0f || (a_inf && s_nan)) im = 0.0f;
  return float2(re, im);
}
)";

// tanh: (re, im) of tanh(a + ib).  tan z = -i tanh(iz): tanh of
// (-Im z, Re z), then (im, -re).
const char kCtanhSource[] = R"(
    uint i = thread_position_in_grid.x;
    complex64_t w = z[i];
    float2 t = mjn_ctanh(w.real, w.imag);
    out[i] = complex64_t(t.x, t.y);
)";
const char kCtanSource[] = R"(
    uint i = thread_position_in_grid.x;
    complex64_t w = z[i];
    float2 t = mjn_ctanh(-w.imag, w.real);
    out[i] = complex64_t(t.y, -t.x);
)";

struct CtanhState {
  std::mutex mu;
  std::optional<mx::fast::CustomKernelFunction> fn[2];   // tanh, tan
  std::optional<bool> ok[2];
};

CtanhState& Ctanh() {
  static CtanhState* s = new CtanhState();
  return *s;
}

// Flat, like fmod_launch: every call is the kernel the probe built.
mx::array ctanh_launch(const mx::fast::CustomKernelFunction& fn,
                       const mx::array& x) {
  const int64_t n = static_cast<int64_t>(x.size());
  const int tg = static_cast<int>(std::min<int64_t>(n, 256));
  const mx::Shape flat{static_cast<mx::ShapeElem>(n)};
  mx::array r = fn({mx::reshape(x, flat)}, {flat}, {mx::complex64},
                   {static_cast<int>(n), 1, 1}, {tg, 1, 1}, {}, std::nullopt,
                   false, {})[0];
  return mx::reshape(r, x.shape());
}

// The fused-op arm (`ctanh_parts`): an unproven kernel, a zero-size or
// >2^31-element operand.
mx::array ctanh_ops(const mx::array& x, bool tan) {
  if (tan) {
    auto [tr, ti] = ctanh_parts(mx::negative(mx::imag(x)), mx::real(x));
    return make_complex(ti, mx::negative(tr));
  }
  auto [re, im] = ctanh_parts(mx::real(x), mx::imag(x));
  return make_complex(re, im);
}

mx::array complex_tanh(const mx::array& x, bool tan) {
  if (x.size() == 0 || x.size() >= (size_t{1} << 31)) return ctanh_ops(x, tan);
  CtanhState& st = Ctanh();
  std::optional<mx::fast::CustomKernelFunction> fn;
  {
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ok[tan].value_or(false)) return ctanh_ops(x, tan);
    fn = st.fn[tan];
  }
  return ctanh_launch(*fn, x);
}

}  // namespace

bool prove_complex_tanh(bool tan) {
  CtanhState& st = Ctanh();
  std::lock_guard<std::mutex> lock(st.mu);
  if (st.ok[tan].has_value()) return *st.ok[tan];
  // METALJAX_CTANH_KERNEL=0 keeps the fused-op spelling (the fallback's
  // own test, tests/test_complex_tan.py).
  if (const char* v = std::getenv("METALJAX_CTANH_KERNEL");
      v != nullptr && std::string(v) == "0") {
    debug_print("complex tanh kernel disabled (METALJAX_CTANH_KERNEL=0)");
    st.ok[tan] = false;
    return false;
  }
  bool ok = false;
  std::vector<mx::array> held;   // the probe's arrays, across a retire (gdn.cc)
  try {
    if (!st.fn[tan].has_value())
      st.fn[tan] = mx::fast::metal_kernel(
          tan ? "mjn_ctan" : "mjn_ctanh", {"z"}, {"out"},
          tan ? kCtanSource : kCtanhSource, kCtanhHeader);
    // Built at its first eval, so prove it here, synchronously: values
    // against double-precision std::tanh within 4 ULP (the small component
    // at |a| = 20 included -- MLX's kernel answers 0 there), and the
    // special values bit for bit.  TWICE: fewer than 8 elements bind in the
    // `constant` address space, more in `device` -- two libraries.
    const std::complex<float> cases[] = {
        {0.5f, 1.0f}, {20.0f, 1.0f}, {-3.0f, 2.0f}, {0.2f, 12.5f},
        {1000.0f, 2.0f}, {INFINITY, INFINITY}, {-0.0f, 2.0f}};
    auto ulp = [](float g, float w) {
      int32_t a, b;
      std::memcpy(&a, &g, 4);
      std::memcpy(&b, &w, 4);
      int64_t ka = a < 0 ? -int64_t(a & 0x7fffffff) : a;
      int64_t kb = b < 0 ? -int64_t(b & 0x7fffffff) : b;
      return std::llabs(ka - kb);
    };
    ok = true;
    for (int reps : {1, 4}) {
      std::vector<std::complex<float>> zs;
      for (int k = 0; k < reps; k++)
        for (const auto& c : cases)
          // tan's kernel takes w = (Im c, -Re c): it evaluates tanh at
          // (-Im w, Re w) = c and stores (Im, -Re) of it.
          zs.push_back(tan ? std::complex<float>(c.imag(), -c.real()) : c);
      const int n = static_cast<int>(zs.size());
      mx::array z = mx::array(reinterpret_cast<const float*>(zs.data()),
                              {n, 2}, mx::float32);
      z = mx::reshape(mx::view(z, mx::complex64), {n});
      mx::array r = ctanh_launch(*st.fn[tan], z);
      held.insert(held.end(), {z, r});
      mx::eval(r);
      const std::complex<float>* v = r.data<std::complex<float>>();
      for (int k = 0; k < reps; k++) {
        for (int c = 0; c < 7; c++, v++) {
          // tanh(c) as the kernel reports it
          std::complex<float> t =
              tan ? std::complex<float>(-v->imag(), v->real()) : *v;
          const std::complex<float> zc = cases[c];
          if (c < 4) {
            const std::complex<double> w =
                std::tanh(std::complex<double>(zc.real(), zc.imag()));
            ok = ok && ulp(t.real(), static_cast<float>(w.real())) <= 4 &&
                 ulp(t.imag(), static_cast<float>(w.imag())) <= 4;
          } else if (c == 4) {   // (1, -0): sin 4 < 0
            ok = ok && t.real() == 1.0f && t.imag() == 0.0f &&
                 std::signbit(t.imag());
          } else if (c == 5) {   // XLA:CPU's (1, +0)
            ok = ok && t.real() == 1.0f && t.imag() == 0.0f;
          } else {               // tanh(-0 + 2i): real part -0
            ok = ok && t.real() == 0.0f && std::signbit(t.real());
          }
        }
      }
    }
    debug_print(ok ? std::string("complex ") + (tan ? "tan" : "tanh") +
                         " kernel proven"
                   : std::string("complex ") + (tan ? "tan" : "tanh") +
                         " kernel answered wrong; the fused ops run instead");
  } catch (const std::exception& e) {
    retire_after_throw("the complex tanh kernel probe");   // gdn.cc
    if (is_oom(e)) return false;   // the machine, not the kernel: unproven
    debug_print(std::string("complex tanh kernel did not build (") +
                e.what() + "); the fused ops run instead");
    ok = false;
  }
  st.ok[tan] = ok;
  return ok;
}

bool Program::step_elementwise(const Entry& e,
                               std::vector<std::optional<mx::array>>& env,
                               bool in_trace) const {
  auto in = [&](size_t i) -> const mx::array& {
    const auto& v = env[e.ins[i]];
    if (!v) throw std::runtime_error("tape: read of a dropped slot");
    return *v;
  };
  const std::vector<int64_t>& at = e.attrs;

  switch (e.op) {
    // --- unary (ops/elementwise.py _UNARY) ---
    //
    // The functions with a complex arm in the Python table have one here
    // too, dispatched on the same question (`x.dtype == mx.complex64`);
    // the rest call the same MLX function whatever the dtype is, which is
    // what the Python table does.
    case kAbs:
      env[e.outs[0]] = is_complex(in(0).dtype()) ? cabs(in(0))
                                                 : mx::abs(in(0));
      break;
    case kCeil: env[e.outs[0]] = mx::ceil(in(0)); break;
    case kCos: env[e.outs[0]] = mx::cos(in(0)); break;
    case kErf: env[e.outs[0]] = mx::erf(in(0)); break;
    case kErfInv: env[e.outs[0]] = mx::erfinv(in(0)); break;
    case kExp: {
      const mx::array& x = in(0);
      if (!is_complex(x.dtype())) {
        env[e.outs[0]] = mx::exp(x);
        break;
      }
      // _exp: e^a * (cos b, sin b), with sin's zero kept exact so that
      // inf * 0 does not become NaN.  Where e^a overflows (a > ~88.72) the
      // product is formed as (e^(a/2) * cos b) * e^(a/2), as StableHLO's
      // complex-math expander (run by jax when it serializes the module)
      // forms a top-level complex exp: the result is finite whenever |cos b|
      // or |sin b| is small enough.  This arm is reached by the complex exps
      // CHLO's legalization emits after that expansion ran (sinh / cosh:
      // e^(z + log 1/2) +- e^(-z + log 1/2); XLA:CPU expands those again,
      // the plugin's parse does not), which otherwise
      // overflowed to inf in the strip |Re z| in (88.7, 89.4) and wherever
      // cos / sin of Im z is small.
      mx::array a = mx::real(x), b = mx::imag(x);
      mx::array ex = mx::exp(a);
      mx::array half = mx::exp(mx::multiply(a, weak(0.5, a)));
      mx::array big = mx::isinf(ex);
      mx::array cb = mx::cos(b), sb = mx::sin(b);
      env[e.outs[0]] = make_complex(
          mx::where(big, mx::multiply(mx::multiply(half, cb), half),
                    mx::multiply(ex, cb)),
          mx::where(mx::equal(b, weak(0.0, b)), b,
                    mx::where(big,
                              mx::multiply(mx::multiply(half, sb), half),
                              mx::multiply(ex, sb))));
      break;
    }
    case kFloor: env[e.outs[0]] = mx::floor(in(0)); break;
    case kIsFinite: env[e.outs[0]] = mx::isfinite(in(0)); break;
    case kLog: env[e.outs[0]] = mx::log(in(0)); break;
    case kLog1p: env[e.outs[0]] = mx::log1p(in(0)); break;
    case kLogistic: env[e.outs[0]] = mx::sigmoid(in(0)); break;
    case kNegate: env[e.outs[0]] = mx::negative(in(0)); break;
    case kRsqrt: {
      const mx::array& x = in(0);
      if (!is_complex(x.dtype())) {
        env[e.outs[0]] = mx::rsqrt(x);
        break;
      }
      // _rsqrt: conj(sqrt(z))/|z| -- both factors cancellation-free.
      mx::array s = csqrt(x);
      mx::array m = cabs(x);
      mx::array zero = mx::array(0.0f, mx::float32);
      mx::array msafe = mx::where(mx::equal(m, zero), mx::ones_like(m), m);
      mx::array out = make_complex(mx::divide(mx::real(s), msafe),
                                   mx::negative(mx::divide(mx::imag(s),
                                                           msafe)));
      mx::array ok = mx::logical_and(
          mx::logical_and(mx::isfinite(mx::real(x)),
                          mx::isfinite(mx::imag(x))),
          mx::not_equal(m, zero));
      env[e.outs[0]] = mx::where(ok, out, mx::rsqrt(x));
      break;
    }
    case kSin: env[e.outs[0]] = mx::sin(in(0)); break;
    case kSqrt:
      env[e.outs[0]] = is_complex(in(0).dtype()) ? csqrt(in(0))
                                                 : mx::sqrt(in(0));
      break;
    case kTan: {
      const mx::array& x = in(0);
      if (!is_complex(x.dtype())) {
        env[e.outs[0]] = mx::tan(x);
        break;
      }
      // _tan: tan z = -i tanh(iz), iz = (-Im z, Re z) -- XLA:CPU's
      // rotation of the same formulation (`complex_tanh` above).  C99's
      // pole rule tan(x +- i*inf) = (+-0, +-1) falls out of the overflow
      // limit.
      env[e.outs[0]] = complex_tanh(x, true);
      break;
    }
    case kTanh: {
      const mx::array& x = in(0);
      if (!is_complex(x.dtype())) {
        env[e.outs[0]] = mx::tanh(x);
        break;
      }
      env[e.outs[0]] = complex_tanh(x, false);
      break;
    }
    case kSquare: env[e.outs[0]] = mx::square(in(0)); break;

    case kCbrt: {
      // _cbrt: sign(x) * |x|**(1/3)
      const mx::array& x = in(0);
      env[e.outs[0]] =
          mx::multiply(mx::sign(x),
                       mx::power(mx::abs(x), weak(1.0 / 3.0, x)));
      break;
    }
    case kSign: {
      // _sign: mx.sign returns 0 for NaN, stablehlo.sign propagates it;
      // on complex the sign is z/|z|, with zero mapping to itself (which
      // keeps a signed zero's own bits).
      const mx::array& x = in(0);
      if (is_complex(x.dtype())) {
        mx::array re = mx::real(x), im = mx::imag(x);
        mx::array m = cabs(x);
        mx::array zero = mx::array(0.0f, mx::float32);
        env[e.outs[0]] = mx::where(
            mx::logical_and(mx::equal(re, zero), mx::equal(im, zero)), x,
            make_complex(mx::divide(re, m), mx::divide(im, m)));
        break;
      }
      // A zero maps to ITSELF, -0 included, as on XLA:CPU and in the msl
      // kernel (`mj_sign`); MLX's Sign is (x > 0) - (x < 0), +0 for -0.
      // The zero arm is `x * 0`, not `x`: Metal's compare flushes an f32 or
      // bf16 subnormal (`x == 0` holds), and XLA:CPU answers its SIGNED
      // ZERO there (sign(1e-40) is +0, sign(-1e-40) -0; mj_sign's bit test)
      // -- which the flushing multiply gives, where `x` would hand back the
      // subnormal itself.  An f16 subnormal is no zero to Metal and maps to
      // +-1, as on CPU.  A NaN keeps its own bits (the outer arm).
      if (is_float(x.dtype())) {
        const mx::array z = weak(0.0, x);
        env[e.outs[0]] = mx::where(
            mx::isnan(x), x,
            mx::where(mx::equal(x, z), mx::multiply(x, z), mx::sign(x)));
      } else {
        env[e.outs[0]] = mx::sign(x);
      }
      break;
    }
    case kRoundAfz: {
      // _round_afz: sign(x) * floor(|x| + 0.5)
      const mx::array& x = in(0);
      env[e.outs[0]] = mx::multiply(
          mx::sign(x), mx::floor(mx::add(mx::abs(x), weak(0.5, x))));
      break;
    }
    case kExpm1: {
      // _expm1 / _expm1_f32: MLX's Metal expm1 kernel is inaccurate away
      // from 0 (10-3000 ULP for x >= 0.25: its Cody-Waite reduction drops
      // ln 2's low part, see dtypes.cc expm1_accurate), and exp(x)-1 is
      // 1-4 ULP except near zero where it cancels -- so use expm1 only
      // there. (expm1_accurate, ~1 ULP, is what the complex tanh/tan
      // fallback uses; moving this op onto it is a separate, measured
      // change.) Halves keep their own expm1, accurate at their precision.
      const mx::array& x = in(0);
      if (is_complex(x.dtype())) {
        // exp(z)-1 cancels catastrophically; the C99 reconstruction.
        mx::array a = mx::real(x), b = mx::imag(x);
        mx::array hs = mx::sin(mx::divide(b, weak(2.0, b)));
        env[e.outs[0]] = make_complex(
            // `2 * hs * hs` associates left in Python, and the order is
            // visible once hs * hs is subnormal.
            mx::subtract(mx::multiply(expm1_f32(a), mx::cos(b)),
                         mx::multiply(mx::multiply(weak(2.0, hs), hs), hs)),
            mx::where(mx::equal(b, weak(0.0, b)), b,
                      mx::multiply(mx::exp(a), mx::sin(b))));
        break;
      }
      env[e.outs[0]] =
          x.dtype() == mx::float32
              ? expm1_f32(x)
              : mx::expm1(x);
      break;
    }
    case kNot: {
      // _not: bool -> logical, integer -> bitwise (mlx 0.32 has
      // bitwise_invert, so the xor-with-minus-one fallback is dead).
      const mx::array& x = in(0);
      env[e.outs[0]] = is_bool(x.dtype()) ? mx::logical_not(x)
                                          : mx::bitwise_invert(x);
      break;
    }
    case kRoundEven: {
      // _round_even, verbatim: the tie goes to the even neighbour.
      const mx::array& x = in(0);
      mx::array f = mx::floor(x);
      mx::array d = mx::subtract(x, f);
      mx::array f_is_even =
          mx::equal(mx::remainder(f, weak(2.0, f)), weak(0.0, f));
      mx::array up = mx::add(f, weak(1.0, f));
      env[e.outs[0]] = mx::where(
          mx::greater(d, weak(0.5, d)), up,
          mx::where(mx::less(d, weak(0.5, d)), f,
                    mx::where(f_is_even, f, up)));
      break;
    }

    // --- binary (ops/elementwise.py _BINARY) ---
    case kAdd: {
      const mx::array& a = in(0);
      env[e.outs[0]] = is_bool(a.dtype()) ? mx::logical_or(a, in(1))
                                          : mx::add(a, in(1));
      break;
    }
    case kMultiply: {
      const mx::array& a = in(0);
      env[e.outs[0]] = is_bool(a.dtype()) ? mx::logical_and(a, in(1))
                                          : mx::multiply(a, in(1));
      break;
    }
    case kSubtract: env[e.outs[0]] = mx::subtract(in(0), in(1)); break;
    case kMaximum: env[e.outs[0]] = mx::maximum(in(0), in(1)); break;
    case kMinimum: env[e.outs[0]] = mx::minimum(in(0), in(1)); break;
    case kAnd: {
      // _logical_or_bitwise: bool -> logical, integer -> bitwise.
      const mx::array& a = in(0);
      env[e.outs[0]] = is_bool(a.dtype()) ? mx::logical_and(a, in(1))
                                          : mx::bitwise_and(a, in(1));
      break;
    }
    case kOr: {
      const mx::array& a = in(0);
      env[e.outs[0]] = is_bool(a.dtype()) ? mx::logical_or(a, in(1))
                                          : mx::bitwise_or(a, in(1));
      break;
    }
    case kXor: {
      // bool xor lowers as not_equal (mx has no logical_xor in the
      // Python handler's table either).
      const mx::array& a = in(0);
      env[e.outs[0]] = is_bool(a.dtype()) ? mx::not_equal(a, in(1))
                                          : mx::bitwise_xor(a, in(1));
      break;
    }

    case kDivide: {
      // _divide: integers truncate toward zero, floats divide.
      const mx::array& a = in(0);
      env[e.outs[0]] = is_int(a.dtype()) ? int_trunc_div(a, in(1))
                                         : mx::divide(a, in(1));
      break;
    }
    case kRemainder: {
      // _remainder: StableHLO's remainder takes the sign of the
      // DIVIDEND (C's fmod, truncated division); the integer arm is
      // int_trunc_rem (XLA:CPU's x % 0 == x, INT_MIN % -1 == 0), the float
      // arm is `float_remainder` (its note says why it is a kernel of its
      // own).
      const mx::array& a = in(0);
      const mx::array& b = in(1);
      if (is_int(a.dtype())) {
        env[e.outs[0]] = int_trunc_rem(a, b);
      } else {
        env[e.outs[0]] = float_remainder(a, b);
      }
      break;
    }
    case kPower: env[e.outs[0]] = mx::power(in(0), in(1)); break;
    case kAtan2: env[e.outs[0]] = mx::arctan2(in(0), in(1)); break;
    case kShiftLeft:
      env[e.outs[0]] = shift_guard(0, in(0), in(1), at);
      break;
    case kShiftRightLogical:
      env[e.outs[0]] = shift_guard(1, in(0), in(1), at);
      break;
    case kShiftRightArithmetic:
      env[e.outs[0]] = shift_guard(2, in(0), in(1), at);
      break;

    // --- selection ---
    case kCompare: {
      mx::array a = in(0);
      mx::array b = in(1);
      if (at[1]) {
        // IEEE totalOrder: compare the order-preserving integer keys
        // instead of the raw floats (_compare's TOTALORDER arm).
        a = total_order_key(a);
        b = total_order_key(b);
      }
      switch (at[0]) {
        case 0: env[e.outs[0]] = mx::equal(a, b); break;
        case 1: env[e.outs[0]] = mx::not_equal(a, b); break;
        case 2: env[e.outs[0]] = mx::less(a, b); break;
        case 3: env[e.outs[0]] = mx::less_equal(a, b); break;
        case 4: env[e.outs[0]] = mx::greater(a, b); break;
        case 5: env[e.outs[0]] = mx::greater_equal(a, b); break;
        default: throw std::invalid_argument("tape: bad compare direction");
      }
      break;
    }
    case kSelect:
      env[e.outs[0]] = mx::where(in(0), in(1), in(2));
      break;
    case kClamp:
      // _clamp: minimum(maximum(x, lo), hi) -- operand order (lo, x, hi).
      env[e.outs[0]] = mx::minimum(mx::maximum(in(1), in(0)), in(2));
      break;

    case kConvert: {
      // _convert. XLA's complex -> real convert keeps the REAL part,
      // which mx::astype would not do on its own; whether that arm runs
      // is a question about two element types, so tape.py answered it.
      const mx::array x = at[1] ? mx::real(in(0)) : in(0);
      // A convert onto an EMULATED grid is the entry's `regrid` and nothing
      // else: `quantize_emulated` reads the operand's own value and ends in
      // the storage dtype itself. Casting to the storage first would round
      // TWICE -- f32 -> f16 -> f8E4M3FN is not f32 -> f8E4M3FN -- and would
      // put a saturating float->int cast in front of the 4-bit wrap.
      if (!is_emulated(at[0]) &&
          (dtype_of(at[0]) == mx::int64 || dtype_of(at[0]) == mx::uint64) &&
          mx::issubdtype(x.dtype(), mx::floating)) {
        // float -> i64 / u64: XLA:CPU saturates (a negative to 0 for u64,
        // NaN -> 0); Metal's 64-bit conversions wrap (f32 1e20 -> i64 read
        // 7766281635539976192, bf16 1e20 -> u64 16717361816799281152).  Its
        // 32-bit conversions saturate already.  x64-only (the msl kernel's
        // spelling is mj_f2l / mj_f2ul).
        const mx::array f =
            x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        if (dtype_of(at[0]) == mx::int64) {
          mx::array r = mx::astype(f, mx::int64);
          r = mx::where(
              mx::greater_equal(f, mx::array(9223372036854775808.0f)),
              mx::array(std::numeric_limits<int64_t>::max(), mx::int64), r);
          r = mx::where(
              mx::less_equal(f, mx::array(-9223372036854775808.0f)),
              mx::array(std::numeric_limits<int64_t>::min(), mx::int64), r);
          env[e.outs[0]] = mx::where(mx::isnan(f), mx::array(0, mx::int64), r);
        } else {
          mx::array r = mx::astype(f, mx::uint64);
          r = mx::where(
              mx::greater_equal(f, mx::array(18446744073709551616.0f)),
              mx::array(std::numeric_limits<uint64_t>::max(), mx::uint64), r);
          // !(f > 0): a negative, a zero and a NaN all answer 0
          env[e.outs[0]] = mx::where(mx::greater(f, mx::array(0.0f)), r,
                                     mx::array(0, mx::uint64));
        }
        break;
      }
      env[e.outs[0]] = is_emulated(at[0]) ? x : mx::astype(x, dtype_of(at[0]));
      break;
    }

    case kReducePrecision: {
      // _reduce_precision. Which arm runs is a question about the operand's
      // dtype and the two attributes, all static, so the lowering answered
      // it; what is left is the arithmetic.
      const mx::array& x = in(0);
      if (at[0] == 0) {           // e >= 8 and m >= 23: nothing to lose
        env[e.outs[0]] = x;
        break;
      }
      if (at[0] == 1 || at[0] == 2) {   // exactly bf16's or f16's grid
        env[e.outs[0]] = mx::astype(
            mx::astype(x, at[0] == 1 ? mx::bfloat16 : mx::float16), x.dtype());
        break;
      }
      const mx::Dtype orig = x.dtype();
      mx::array f = orig == mx::float32 ? x : mx::astype(x, mx::float32);
      const int64_t exp = at[1], man = at[2];
      auto u32 = [](int64_t v) { return mx::array(v, mx::uint32); };
      mx::array isnan = mx::isnan(f);
      mx::array u = mx::view(f, mx::uint32);
      if (man < 23) {
        // Round the f32 mantissa to `man` bits, to nearest-even.
        const int64_t shift = 23 - man;
        mx::array half = u32((int64_t{1} << (shift - 1)) - 1);
        mx::array lsb = mx::bitwise_and(mx::right_shift(u, u32(shift)), u32(1));
        u = mx::bitwise_and(mx::add(mx::add(u, half), lsb),
                            u32(~((int64_t{1} << shift) - 1) & 0xFFFFFFFF));
      }
      mx::array r = mx::view(u, mx::float32);
      if (exp < 8) {
        // ...then clamp to an `exp`-bit exponent range: overflow to an
        // infinity, underflow to a zero. XLA's reduce_precision has no
        // subnormals, so there is nothing between the two. (exp == 1 is
        // degenerate but well defined -- bias 0 makes every finite value
        // either overflow or underflow, which this already produces.)
        mx::array biased = mx::astype(
            mx::bitwise_and(mx::right_shift(u, u32(23)), u32(0xFF)),
            mx::int32);
        const int64_t max_e = (int64_t{1} << (exp - 1)) - 1;
        const int64_t min_e = 2 - (int64_t{1} << (exp - 1));
        mx::array sign =
            mx::where(mx::less(r, mx::array(0.0f, mx::float32)),
                      mx::array(-1.0f, mx::float32),
                      mx::array(1.0f, mx::float32));
        mx::array over = mx::greater(biased, mx::array(127 + max_e, mx::int32));
        mx::array under = mx::less(biased, mx::array(127 + min_e, mx::int32));
        r = mx::where(over,
                      mx::multiply(sign,
                                   mx::array(std::numeric_limits<float>::
                                                 infinity(),
                                             mx::float32)),
                      r);
        r = mx::where(under,
                      mx::multiply(sign, mx::array(0.0f, mx::float32)), r);
      }
      r = mx::where(isnan, f, r);
      env[e.outs[0]] = mx::astype(r, orig);
      break;
    }

    // --- complex64 (ops/elementwise.py) ---
    case kReal: env[e.outs[0]] = mx::real(in(0)); break;
    case kImag:
      // _imag on a real operand is zeros, not an error.
      env[e.outs[0]] = is_complex(in(0).dtype()) ? mx::imag(in(0))
                                                 : mx::zeros_like(in(0));
      break;
    case kMakeComplex:
      env[e.outs[0]] = make_complex(in(0), in(1));
      break;
    case kFft: {
      // _fft. Which transform runs, over which axes and lengths, and
      // whether the empty or unit-length rewrite applies are all static;
      // the two MLX workarounds behind those rewrites are documented in
      // the Python handler.
      Cursor c(at);
      int64_t form = c.next();
      if (form == 0) {
        // MLX rejects zero-size transforms; XLA returns the typed empty
        // result, and a transform of nothing is a sum over nothing.
        mx::Dtype dt = dtype_of(c.next());
        env[e.outs[0]] = mx::zeros(c.shp(), dt);
        break;
      }
      const mx::array& x = in(0);
      // MLX's FFT kernels can read an input buffer whose producing copy
      // is still in flight. Inside a trace the whole program is one
      // graph MLX orders itself, so only the eager path needs this.
      if (!in_trace) {
        std::vector<mx::array> one{x};
        mx::eval(one);
      }
      if (form == 1) {
        int64_t kind = c.next();
        std::vector<int> n = c.vec();
        std::vector<int> axes = c.vec();
        mx::Shape s(n.begin(), n.end());
        switch (kind) {
          case 0: env[e.outs[0]] = mx::fft::fftn(x, s, axes); break;
          case 1: env[e.outs[0]] = mx::fft::ifftn(x, s, axes); break;
          case 2: env[e.outs[0]] = mx::fft::rfftn(x, s, axes); break;
          default: env[e.outs[0]] = mx::fft::irfftn(x, s, axes); break;
        }
        break;
      }
      // The unit-length rewrite: a length-1 real transform is the
      // identity on the single DC bin, so the real axis just drops its
      // imaginary part (irfft) or gains one (rfft), and the leading axes
      // take an ordinary complex transform.
      bool has_lead = c.flag();
      std::vector<int> n = c.vec();
      std::vector<int> axes = c.vec();
      mx::Shape s(n.begin(), n.end());
      if (form == 2) {  // IRFFT
        mx::array y = has_lead ? mx::fft::ifftn(x, s, axes) : x;
        env[e.outs[0]] = mx::real(y);
      } else {          // RFFT
        mx::array y = mx::astype(x, mx::complex64);
        env[e.outs[0]] = has_lead ? mx::fft::fftn(y, s, axes) : y;
      }
      break;
    }

    case kPopcnt:
    case kClz: {
      // ops/elementwise._popcnt / _clz. `_as_unsigned` then SWAR; clz
      // first smears the highest set bit down (log2(width) rounds) so
      // the population count of the smear is width - leading zeros.
      // `bits` is the LOGICAL width: an i2/i4 storage is sign-extended, so
      // its unsigned view is cut to the type's own bits first.
      const mx::array& x = in(0);
      mx::Dtype u_dt = dtype_of(at[0]);
      bool wide = at[2] != 0;
      int64_t bits = at[3];
      mx::array u = as_unsigned(x, at[1], u_dt);
      if (bits < 8 * static_cast<int64_t>(u.itemsize()))
        u = mx::bitwise_and(u, mx::array((int64_t{1} << bits) - 1,
                                         u.dtype()));
      if (e.op == kClz) {
        for (int64_t s = 1; s < bits; s *= 2)
          u = mx::bitwise_or(u, mx::right_shift(u, mx::array(s, u.dtype())));
        mx::array pc = popcount_swar(u, wide);
        env[e.outs[0]] = mx::astype(
            mx::subtract(mx::array(bits, pc.dtype()), pc), dtype_of(at[4]));
      } else {
        env[e.outs[0]] = mx::astype(popcount_swar(u, wide), dtype_of(at[4]));
      }
      break;
    }

    default:
      return false;
  }
  return true;
}

}  // namespace metaljax
