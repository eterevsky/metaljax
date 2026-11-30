// metaljax native engine — element types (ported from Stage 1's
// src/metaljax/dtypes.py, deleted 0.11.6, ef5774d).
//
// The table Python gated on, the predicates every handler branches on, the
// weak-literal rule that keeps a ported expression's dtype (and therefore
// its BITS) identical to the Python engine's, and the complex64
// rearrangements: MLX's complex kernels compute the naive formulas, which
// overflow or go NaN exactly where C99 Annex G and XLA are exact.

#include "program.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace metaljax {

namespace {

// Keyed by the MLIR element type as printed, so a tape builder can gate
// straight off the IR: an element type absent from this table (f64 above
// all) declines the program.
//
// The EMULATED entries at the end are the one place where the code's dtype
// is not the type's own bits: dtypes.py stored an i4 in an int8, an f8 in a
// float16 and E8M0's exponent range in a float32, holding the VALUE rather
// than the encoding. `dtype_of` therefore answers with the storage, which is
// what every handler wants, and the one question that needs the logical
// type ask `is_emulated` / `quantize_emulated` instead.  (The LOGICAL bit
// width a bitcast reads, and the wire encoding a host transfer needs, are the
// tape BUILDER's business and live there -- a replay needs neither.)

struct NamedDtype { const char* name; mx::Dtype dtype; };

const NamedDtype kDtypes[] = {
    {"i1", mx::bool_},     {"i8", mx::int8},     {"i16", mx::int16},
    {"i32", mx::int32},    {"i64", mx::int64},   {"ui8", mx::uint8},
    {"ui16", mx::uint16},  {"ui32", mx::uint32}, {"ui64", mx::uint64},
    {"f16", mx::float16},  {"f32", mx::float32}, {"bf16", mx::bfloat16},
    // complex64 IS its own bits on the device (two f32 lanes), so it
    // belongs here; what it does NOT share with the real types is the
    // arithmetic, and every handler whose Python counterpart branches on
    // complex64 branches on it below.
    {"complex<f32>", mx::complex64},
    // The emulated grids, in dtypes.py `EMULATED` order. Appended, never
    // interleaved: the codes are handed to a tape builder by name at run
    // time (`dtype_codes`), so their VALUES bind nothing, but keeping the
    // real types' codes stable keeps a dumped tape comparable across builds.
    {"f8E4M3FN", mx::float16},      {"f8E5M2", mx::float16},
    {"f8E4M3", mx::float16},        {"f8E3M4", mx::float16},
    {"f8E8M0FNU", mx::float32},     {"f8E4M3B11FNUZ", mx::float16},
    {"f8E5M2FNUZ", mx::float16},    {"f8E4M3FNUZ", mx::float16},
    {"f6E2M3FN", mx::float16},      {"f6E3M2FN", mx::float16},
    {"f4E2M1FN", mx::float16},      {"i4", mx::int8},
    {"ui4", mx::uint8},
    // jax 0.11.2 exposes jnp.int2 / jnp.uint2 (ml_dtypes' 2-bit integers):
    // the i4 pair's storage and grid at half the width.
    {"i2", mx::int8},               {"ui2", mx::uint8},
};
constexpr int kNumDtypes = sizeof(kDtypes) / sizeof(kDtypes[0]);

// The first emulated code. Everything below it is a real MLX dtype.
constexpr int kFirstEmulated = 13;

// What rounding a value onto one of those grids needs (dtypes.py
// `quantize_emulated`, `NO_NAN_EMULATED`, `_HAS_INF`, and ml_dtypes' finfo,
// whose numbers are all exact powers of two or exact halves and are written
// out here rather than recomputed).
enum Kind { kFloatGrid = 0, kSignedInt, kUnsignedInt, kE8M0 };
// What a magnitude past the grid's largest finite value becomes.
enum Over { kOverNaN = 0, kOverInf, kOverSaturate };

struct Emulated {
  Kind kind;
  int nmant;      // mantissa bits of the grid
  double tiny;    // smallest normal
  double maxval;  // largest finite magnitude
  Over over;
  double minexp, maxexp;   // E8M0's exponent range (its rounding is
                           // `e8m0_code`, on the bits)
  int bits = 0;             // the integer grids' logical width
};

const Emulated kEmulated[] = {
    // f8E4M3FN: only the all-ones pattern is NaN, so overflow has one to go
    // to; the FNUZ formats likewise.
    {kFloatGrid, 3, 0x1p-6, 448.0, kOverNaN, 0, 0},        // f8E4M3FN
    {kFloatGrid, 2, 0x1p-14, 57344.0, kOverInf, 0, 0},     // f8E5M2
    {kFloatGrid, 3, 0x1p-6, 240.0, kOverInf, 0, 0},        // f8E4M3
    {kFloatGrid, 4, 0x1p-2, 15.5, kOverInf, 0, 0},         // f8E3M4
    {kE8M0, 0, 0, 0, kOverNaN, -127, 128},                 // f8E8M0FNU
    {kFloatGrid, 3, 0x1p-10, 30.0, kOverNaN, 0, 0},        // f8E4M3B11FNUZ
    {kFloatGrid, 2, 0x1p-15, 57344.0, kOverNaN, 0, 0},     // f8E5M2FNUZ
    {kFloatGrid, 3, 0x1p-7, 240.0, kOverNaN, 0, 0},        // f8E4M3FNUZ
    // The OCP microscaling formats have neither inf nor NaN: every bit
    // pattern is a finite value, so XLA's convert saturates.
    {kFloatGrid, 3, 0x1p0, 7.5, kOverSaturate, 0, 0},      // f6E2M3FN
    {kFloatGrid, 2, 0x1p-2, 28.0, kOverSaturate, 0, 0},    // f6E3M2FN
    {kFloatGrid, 1, 0x1p0, 6.0, kOverSaturate, 0, 0},      // f4E2M1FN
    {kSignedInt, 0, 0, 0, kOverNaN, 0, 0, 4},              // i4
    {kUnsignedInt, 0, 0, 0, kOverNaN, 0, 0, 4},            // ui4
    {kSignedInt, 0, 0, 0, kOverNaN, 0, 0, 2},              // i2
    {kUnsignedInt, 0, 0, 0, kOverNaN, 0, 0, 2},            // ui2
};
static_assert(sizeof(kEmulated) / sizeof(kEmulated[0]) ==
                  kNumDtypes - kFirstEmulated,
              "one grid per emulated dtype");

const Emulated& grid(int64_t code) {
  if (code < kFirstEmulated || code >= kNumDtypes)
    throw std::invalid_argument("tape: not an emulated dtype code");
  return kEmulated[code - kFirstEmulated];
}

}  // namespace

mx::Dtype dtype_of(int64_t code) {
  if (code < 0 || code >= kNumDtypes)
    throw std::invalid_argument("tape: bad dtype code");
  return kDtypes[code].dtype;
}

bool is_emulated(int64_t code) {
  return code >= kFirstEmulated && code < kNumDtypes;
}

// float32 bits -> f8E8M0FNU code, uint32 in and out: the plugin's
// metal_dtypes.cc `E8m0Code` (whose header states the rule and how it was
// checked), op for op -- 0xFF for 0 and for everything from 0x7F400000 up
// (every sign bit included), else (u + (u < 0x800000 ? 0x200000 :
// 0x400000)) >> 23 (XLA:CPU's subnormal rounding point since jax 0.12.1).
// The add can wrap only above 0xFFC00000, which the NaN arm discards.
mx::array e8m0_code(const mx::array& u) {
  auto u32 = [](uint32_t v) { return mx::array(v, mx::uint32); };
  const mx::array round = mx::where(mx::less(u, u32(0x00800000)),
                                    u32(0x00200000), u32(0x00400000));
  const mx::array code = mx::right_shift(mx::add(u, round), u32(23));
  const mx::array nan = mx::logical_or(
      mx::equal(u, u32(0)), mx::greater_equal(u, u32(0x7F400000)));
  return mx::where(nan, u32(0xFF), code);
}

// dtypes.quantize_emulated: round values onto an emulated dtype's grid, in
// its wide storage. A transliteration, MLX call for MLX call, because this
// is the arithmetic the values themselves are made of -- the Python engine's
// answers are what the jax suite's expectations were measured against.
mx::array quantize_emulated(const mx::array& x, int64_t code) {
  const Emulated& g = grid(code);
  const mx::Dtype storage = dtype_of(code);
  if (g.kind == kSignedInt || g.kind == kUnsignedInt) {
    const bool is_signed = g.kind == kSignedInt;
    const int64_t m = int64_t{1} << g.bits;           // 16 for i4, 4 for i2
    const int64_t lo = is_signed ? -(m / 2) : 0;
    const int64_t hi = is_signed ? m / 2 - 1 : m - 1;
    mx::array v = x;
    if (is_float(v.dtype())) {
      // A FLOAT source is XLA's float->int convert, which SATURATES (LLVM's
      // fptosi.sat): truncate toward zero, clamp to the type's range, NaN to
      // zero -- measured on jax-CPU, -100 -> -8 / +inf -> 7 for i4, -> -2 / 1
      // for i2, every negative -> 0 for the unsigned pair.  (ml_dtypes'
      // astype WRAPS instead, and so did this grid before 0.11.2's int2:
      // 100.0 -> i4 answered 4 where XLA says 7.)  Clamped in the float,
      // where the bounds are exact, so the int cast below cannot overflow.
      v = mx::where(mx::isnan(v), weak(0.0, v),
                    mx::clip(v, weak(static_cast<double>(lo), v),
                             weak(static_cast<double>(hi), v)));
    }
    // An INTEGER source wraps, `bits`-bit two's complement -- XLA's integer
    // convert and its arithmetic both keep the low bits: signed
    // ((v + m/2) mod m) - m/2, unsigned v mod m.  `mx::remainder` is
    // Python's `%` (the sign follows the divisor), which is what makes this
    // right for negatives; int32 keeps every source's low 32 bits, and m
    // divides 2^32.
    v = mx::astype(v, mx::int32);
    if (is_signed) {
      v = mx::subtract(
          mx::remainder(mx::add(v, mx::array(static_cast<int>(m / 2),
                                             mx::int32)),
                        mx::array(static_cast<int>(m), mx::int32)),
          mx::array(static_cast<int>(m / 2), mx::int32));
    } else {
      v = mx::remainder(v, mx::array(static_cast<int>(m), mx::int32));
    }
    return mx::astype(v, storage);
  }
  if (g.kind == kE8M0) {
    // Exponent-only, unsigned, no zero: XLA's convert (ml_dtypes' cast) on
    // the float32 BITS -- `e8m0_code` -- and then the code's value in the
    // float32 storage, exactly as the decode table holds it: c << 23 for
    // 1..254, 2^-127 (a subnormal, 0x00400000) for 0, a quiet NaN for 0xFF.
    // Integer arithmetic only, so nothing here is flushed: a subnormal input
    // rounds as itself and 2^-127 is stored as itself.  (This used to be the
    // nearest power of two in log2, which put the rounding point at
    // sqrt(2) * 2^k where XLA's is 1.5 * 2^k: arange(32).astype(e8m0) gave 23
    // as 32 and not 16.)
    auto u32 = [](uint32_t v) { return mx::array(v, mx::uint32); };
    const mx::array code =
        e8m0_code(mx::view(mx::astype(x, mx::float32), mx::uint32));
    const mx::array bits = mx::where(
        mx::equal(code, u32(0)), u32(0x00400000),
        mx::where(mx::equal(code, u32(0xFF)), u32(0x7FC00000),
                  mx::left_shift(code, u32(23))));
    return mx::view(bits, mx::float32);
  }

  const int man = g.nmant;
  mx::array f = mx::astype(x, mx::float32);
  mx::array isnan = mx::isnan(f);
  // RNE mantissa rounding in f32 bit-space.
  auto u32 = [](int64_t v) { return mx::array(v, mx::uint32); };
  mx::array u = mx::view(f, mx::uint32);
  const int shift = 23 - man;
  mx::array half = u32((int64_t{1} << (shift - 1)) - 1);
  mx::array lsb = mx::bitwise_and(mx::right_shift(u, u32(shift)), u32(1));
  u = mx::bitwise_and(mx::add(mx::add(u, half), lsb),
                      u32(~((int64_t{1} << shift) - 1) & 0xFFFFFFFF));
  mx::array rounded = mx::view(u, mx::float32);
  // Subnormal range: a uniform grid of spacing tiny * 2^-man. Round onto it
  // by borrowing f32's own rounding -- adding 1.5 * 2^23 * step puts the
  // value where f32's ulp IS step, so the addition rounds it onto the grid
  // and the subtraction is exact. Done on the MAGNITUDE so that -0 (and
  // anything rounding to zero from below) keeps its sign.
  const double step = g.tiny / static_cast<double>(int64_t{1} << man);
  mx::array shifter = mx::array(
      static_cast<float>(step * static_cast<double>(int64_t{1} << 23) * 1.5),
      mx::float32);
  mx::array neg = mx::not_equal(mx::right_shift(mx::view(f, mx::uint32),
                                                u32(31)),
                                u32(0));
  mx::array sub_mag = mx::subtract(mx::add(mx::abs(f), shifter), shifter);
  mx::array sub = mx::where(neg, mx::negative(sub_mag), sub_mag);
  mx::array q = mx::where(
      mx::less(mx::abs(f), mx::array(static_cast<float>(g.tiny), mx::float32)),
      sub, rounded);
  // Overflow, by what the format can encode: an infinity where it has one,
  // NaN where it keeps a NaN but no infinity (the FN/FNUZ float8s, matching
  // XLA's convert -- ml_dtypes saturates, the CPU backend does not), and the
  // largest finite value for the OCP FP4/FP6 formats, which have neither.
  mx::array mx_max = mx::array(static_cast<float>(g.maxval), mx::float32);
  mx::array over = mx::greater(mx::abs(q), mx_max);
  mx::array big =
      g.over == kOverInf
          ? mx::array(std::numeric_limits<float>::infinity(), mx::float32)
          : (g.over == kOverSaturate
                 ? mx_max
                 : mx::array(std::numeric_limits<float>::quiet_NaN(),
                             mx::float32));
  q = mx::where(over, mx::where(neg, mx::negative(big), big), q);
  // NaN passes through the storage dtype. For the no-NaN formats that is
  // still what XLA produces once the value reaches the host: their cast maps
  // NaN to a zero, which is what the host transfer does. (Do NOT substitute
  // a literal -0 here -- MLX bakes scalar constants into its fused kernels
  // and the sign of a zero does not survive that.)
  //
  // Except f4E2M1FN, whose convert XLA:CPU computes (jaxlib 0.12.1, measured:
  // NaN and -NaN both -> -0; probes in the port notes): a device-side read
  // of a converted NaN must see CPU's -0, not the NaN in storage -- since the
  // jax 0.12.1 pin MX quantize's zero blocks reach the convert as NaN
  // quotients (XLA:CPU no longer folds their divide, kSubnormalDivBcastFold).
  // The -0 is the bit pattern 0x80000000 (an integer constant, which MLX
  // bakes faithfully), not a float literal.  f6 keeps the NaN: XLA:CPU cannot
  // compile an f6 convert at all ("Invalid bitcast i6 to i8"), so there is
  // no reference to follow.
  if (g.nmant == 1 && g.maxval == 6.0) {
    q = mx::where(isnan, mx::view(mx::broadcast_to(u32(0x80000000),
                                                   f.shape()),
                                  mx::float32),
                  q);
  } else {
    q = mx::where(isnan, f, q);
  }
  return mx::astype(q, storage);
}

bool is_bool(const mx::Dtype& d) { return d == mx::bool_; }

// dtypes.is_float: complex is NOT float here, exactly as in Python — the
// handlers that ask this question (sign's NaN rule, argmax's NaN rule)
// have a separate complex arm or none at all.
bool is_float(const mx::Dtype& d) {
  return d == mx::float32 || d == mx::float16 || d == mx::bfloat16;
}

bool is_complex(const mx::Dtype& d) { return d == mx::complex64; }

// dtypes.is_unsigned / dtypes.is_int: bool is NEITHER, which several
// handlers below depend on (a bool `divide` takes the float arm).
bool is_unsigned(const mx::Dtype& d) {
  return d == mx::uint8 || d == mx::uint16 || d == mx::uint32 ||
         d == mx::uint64;
}

bool is_int(const mx::Dtype& d) {
  return is_unsigned(d) || d == mx::int8 || d == mx::int16 ||
         d == mx::int32 || d == mx::int64;
}

// dtypes.unsigned_of: the same-width unsigned type, or the type itself.
mx::Dtype unsigned_of(const mx::Dtype& d) {
  if (d == mx::int8) return mx::uint8;
  if (d == mx::int16) return mx::uint16;
  if (d == mx::int32) return mx::uint32;
  if (d == mx::int64) return mx::uint64;
  return d;
}

// ...and the same-width signed type (an arithmetic shift's view of an
// unsigned operand), or the type itself.
mx::Dtype signed_of(const mx::Dtype& d) {
  if (d == mx::uint8) return mx::int8;
  if (d == mx::uint16) return mx::int16;
  if (d == mx::uint32) return mx::int32;
  if (d == mx::uint64) return mx::int64;
  return d;
}

// MLX's Python bindings promote a python scalar to the ARRAY's dtype (a
// "weak" type): `mx.abs(x) + 0.5` on float16 stays float16, while a bare
// C++ `array(0.5)` is float32 and would promote the whole expression to
// f32. Every literal in the ported handlers below therefore carries the
// operand's dtype explicitly. Not cosmetic — it changes the result bits.
mx::array weak(double v, const mx::array& a) {
  return mx::array(v, is_float(a.dtype()) || is_complex(a.dtype())
                          ? a.dtype()
                          : mx::float32);
}

// The same rule for a python INT literal, which adopts the array's dtype
// whatever it is (`int8_array < 0` compares in int8). Only ever called on
// arrays whose dtype can hold the literal, which is every use below.
mx::array weak_int(int64_t v, const mx::array& a) {
  return mx::array(v, a.dtype());
}

// Rationale at the declaration (program.h): 16-bit float scatter-add runs
// through MLX's emulated atomics, ~33x slower than f32 under contention
// (an embedding backward); accumulate wide, round once.
mx::array scatter_add_wide(const mx::array& a,
                           const std::vector<mx::array>& idx,
                           const mx::array& u, const std::vector<int>& axes) {
  static const bool wide = [] {
    const char* v = std::getenv("METALJAX_SCATTER_ADD_F32");
    return v == nullptr || std::strcmp(v, "0") != 0;
  }();
  const mx::Dtype dt = a.dtype();
  if (!wide || (dt != mx::bfloat16 && dt != mx::float16))
    return mx::scatter_add(a, idx, u, axes);
  return mx::astype(mx::scatter_add(mx::astype(a, mx::float32), idx,
                                    mx::astype(u, mx::float32), axes),
                    dt);
}

// where(cond, a, a) == a BIT FOR BIT, whatever `a` holds. A select between
// two copies of the same value writes a new buffer (it is what de-aliases),
// but on a FLOAT dtype the Metal compiler treats the select as float
// arithmetic: on this GPU a bf16 select turns -NaN 0xFFC0 into 0x7FC0 and a
// NaN payload 0xFFA1 into 0x7FC0 (f16/f32 happened to survive, measured:
// logs/jax0120/layouts/round3/moves_probe-f95c173f.log). So float and
// complex values are moved as the unsigned integers of their width -- `view`
// of a same-size dtype shares the buffer (no copy, no kernel), and an integer
// select is a move. Same kernel, same bytes, same cost; only which
// instantiation runs changes. bool too: a bool select normalises every
// nonzero byte to 1, and numpy holds any byte in a bool (a 0/255 mask read
// with np.fromfile), which XLA:CPU's copies keep.
mx::array bitwise_where(const mx::array& cond, const mx::array& a) {
  const mx::Dtype dt = a.dtype();
  if (!is_float(dt) && !is_complex(dt) && dt != mx::bool_)
    return mx::where(cond, a, a);
  mx::Dtype bits = mx::uint32;
  switch (dt.size()) {
    case 1: bits = mx::uint8; break;
    case 2: bits = mx::uint16; break;
    case 4: bits = mx::uint32; break;
    default: bits = mx::uint64; break;   // complex64
  }
  mx::array u = mx::view(a, bits);
  return mx::view(mx::where(cond, u, u), dt);
}

// An array with the same bits in a buffer of its own. MLX has no such op:
// `copy`, `contiguous` and `astype` to the same dtype all short-circuit to
// a shared buffer (measured — the pointers come back equal), which is the
// exact opposite of what a de-aliasing copy needs. A select between two
// copies of the same value writes a new buffer and moves bits rather than
// computing on them (bitwise_where, above, for why that needs integer
// views), so -0 and NaN signs and payloads survive; it is the same trick
// ops/control._anchor_outputs uses on compiled graphs. Every de-aliasing
// copy an execute makes goes through here: a forwarded parameter (the
// identity jit jax's device_put into an explicit Format runs), two outputs
// that are one array, a donation a call takes back, and an output reading a
// held constant -- and so does the buffer copy outside any execute
// (`MetalBuffer::CopyToMemorySpace`: device_put(may_alias=False), the
// memory-kind moves). It can never write in place: its two value operands
// are ONE array, so neither is ever the sole holder MLX's donation needs
// (backend/common/ternary.h `maybe_donate`, array.h `is_donatable`), and the
// condition is a broadcast scalar -- never a row-contiguous donor, and the
// all-scalar path always allocates.
mx::array fresh_copy(const mx::array& a) {
  return bitwise_where(mx::array(true), a);
}

// dtypes.total_order_key: the unsigned key whose ascending order is IEEE
// totalOrder (-NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN). Only f16/
// f32/bf16 reach it — f64 and the emulated types are declined — so the
// top bit is always 1<<15 or 1<<31 and fits an int64 literal.
mx::array total_order_key(const mx::array& x) {
  mx::Dtype ut = x.dtype() == mx::float32 ? mx::uint32 : mx::uint16;
  mx::Dtype it = x.dtype() == mx::float32 ? mx::int32 : mx::int16;
  mx::array u = mx::view(x, ut);
  mx::array neg = mx::less(mx::view(x, it), mx::array(0, it));
  mx::array top =
      mx::array(int64_t{1} << (static_cast<int>(ut.size()) * 8 - 1), ut);
  return mx::where(neg, mx::bitwise_invert(u), mx::bitwise_or(u, top));
}

// --------------------------------------------------------------------------
// complex64 (src/metaljax/dtypes.py, ops/elementwise.py)
// --------------------------------------------------------------------------
//
// MLX's complex kernels compute the naive formulas, which overflow or go
// NaN exactly where C99 Annex G (and XLA) are exact. The Python handlers
// carry a rearrangement per function; these are those rearrangements, and
// like them they exist only on the complex arm — a real program emits the
// same ops it always did.

const double kInf = std::numeric_limits<double>::infinity();

// dtypes.make_complex: build the value by writing the halves into place.
// Doing it arithmetically (re + im*1j) runs a complex multiply that
// destroys the very values this exists to preserve — (1, inf) becomes
// (nan, inf) because inf*0 is nan, and -0 + 0 collapses to +0.
mx::array make_complex(mx::array re, mx::array im) {
  re = mx::astype(re, mx::float32);
  im = mx::astype(im, mx::float32);
  if (re.shape() != im.shape()) {
    std::vector<mx::array> both = mx::broadcast_arrays({re, im});
    re = both[0];
    im = both[1];
  }
  return mx::reshape(mx::view(mx::stack({re, im}, -1), mx::complex64),
                     re.shape());
}

// _cabs: |z| by scaled hypot — the naive sqrt(re^2+im^2) overflows for
// large parts and underflows for tiny ones.
mx::array cabs(const mx::array& z) {
  mx::array a = mx::abs(mx::real(z)), b = mx::abs(mx::imag(z));
  mx::array big = mx::maximum(a, b), small = mx::minimum(a, b);
  mx::array zero = mx::array(0.0f, mx::float32);
  mx::array is0 = mx::equal(big, zero);
  mx::array safe = mx::where(is0, mx::ones_like(big), big);
  mx::array r = mx::where(is0, mx::zeros_like(big), mx::divide(small, safe));
  mx::array out = mx::multiply(
      big, mx::sqrt(mx::add(mx::array(1.0f, mx::float32),
                            mx::multiply(r, r))));
  return mx::where(mx::logical_or(mx::isinf(a), mx::isinf(b)),
                   mx::full(a.shape(), kInf, mx::float32), out);
}

// _expm1_f32: MLX's Metal expm1 kernel is inaccurate away from 0 (see
// expm1_accurate); exp(x)-1 is ~1-4 ULP except near zero where it cancels,
// so MLX's expm1 is used only there (|x| < 0.25, where it is ~1 ULP).
mx::array expm1_f32(const mx::array& x) {
  return mx::where(mx::less(mx::abs(x), weak(0.25, x)), mx::expm1(x),
                   mx::subtract(mx::exp(x), weak(1.0, x)));
}

// expm1 to ~1 ULP from real ops: Norbert Juffa's expm1f -- the algorithm
// of MLX's own kernel (kernels/expm1f.h) -- with the second Cody-Waite term
// of the ln 2 reduction that MLX's copy drops.  Without it the reduced
// argument is off by j * 1.4e-6 and MLX's mx::expm1 measures 10-3000 ULP
// for x >= 0.25 (72 at 0.4, 336 at 9.7, 3068 at 88.7; negative x up to 35),
// 1 ULP only for |x| < 0.35 where j = 0 (and used there).  No fma: ln2_hi has 15
// significant bits, so j * ln2_hi is exact for |j| <= 128, and the
// polynomial is evaluated with separate multiply / add (contraction by the
// Metal compiler would only make it more accurate).  Overflow, -1 below
// x = -87, inf / -inf / NaN / -0 as expm1's.
//
// Every constant goes through `c`: mx::compile bakes a rank-0 leaf into the
// fused kernel's source as a `%.7g` literal, which moves ln2_hi
// (0.6931457519531250 -> 0.6931458) and some coefficients by an ULP or more
// -- enough to make j * ln2_hi inexact and the compiled expm1 64-128 ULP off
// at x ~ 30..88 while the eager one is 1 ULP.  A value `%.7g` does not
// round-trip rides in a one-element buffer reshaped to rank 0 per call, the
// lowering's own rank-0 rule (ops_shape.cc kConstant).
mx::array expm1_accurate(const mx::array& x) {
  const mx::array a = mx::astype(x, mx::float32);
  auto c = [](float v) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.7g", static_cast<double>(v));
    if (std::strtod(text, nullptr) == static_cast<double>(v))
      return mx::array(v, mx::float32);
    return mx::reshape(mx::array(&v, mx::Shape{1}, mx::float32), mx::Shape{});
  };
  // j = rint(a / ln 2), kept where 2^(j-1) is a normal float
  const mx::array j =
      mx::clip(mx::round(mx::multiply(a, c(1.442695f))), c(-125.0f), c(128.0f));
  // f = a - j ln 2 in two exact-product steps (Cody-Waite)
  mx::array f = mx::subtract(a, mx::multiply(j, c(6.93145752e-1f)));
  f = mx::subtract(f, mx::multiply(j, c(1.42860677e-6f)));
  // r ~ (expm1(f) - f) / f^2 on [-ln2/2, ln2/2]
  const mx::array s = mx::multiply(f, f);
  mx::array r = c(1.97350979e-4f);
  for (float k : {1.39309070e-3f, 8.33343994e-3f, 4.16668020e-2f,
                  1.66666716e-1f, 4.99999970e-1f})
    r = mx::add(mx::multiply(r, f), c(k));
  const mx::array j_is1 = mx::equal(j, c(1.0f));
  const mx::array u = mx::where(j_is1, mx::add(f, c(0.5f)), f);
  const mx::array v = mx::add(mx::multiply(r, s), u);
  // t = 2^(j-1); expm1 = 2 (v t + (t - 0.5)).  pow(2, n) is exact for every
  // integral n in [-126, 127] on this GPU (round2/probes/mx_expm1.cc checks
  // all of them, eager and compiled); unlike building t from its exponent
  // bits, it keeps the whole composition in one fused kernel (a bitcast
  // view splits the mx::compile graph, ~1.7x the time at 1e7 elements).
  const mx::array t = mx::power(c(2.0f), mx::subtract(j, c(1.0f)));
  const mx::array half = c(0.5f);
  const mx::array y = mx::subtract(t, half);
  const mx::array xc = mx::subtract(mx::subtract(t, y), half);
  mx::array out = mx::add(mx::add(mx::multiply(v, t), xc), y);
  out = mx::add(out, out);
  out = mx::where(j_is1, mx::add(v, v), out);
  // j == 0 (|x| < ~0.347): MLX's kernel is right there and, with its fma
  // polynomial, correctly rounded more often than this non-fma one -- the
  // difference shows near tanh's poles, where -e1 e2 = 4a^2 + ... meets a
  // small 4 cos^2 b (FIX7 vs FIX3: 3468 vs 292 components over CPU + 2).
  out = mx::where(mx::equal(j, c(0.0f)), mx::expm1(a), out);
  out = mx::where(mx::greater(a, c(88.8f)), c(std::numeric_limits<float>::infinity()), out);
  out = mx::where(mx::less(a, c(-87.0f)), c(-1.0f), out);
  // expm1(+-0) = +-0 (the reduction's -0 - (-0) is +0)
  return mx::where(mx::equal(a, c(0.0f)), a, out);
}

// _csqrt: Kahan's rearrangement of the C99 formula. The textbook
// expression underflows the real part to a spurious 0 near the negative
// real axis and overflows once 2|z| leaves f32; taking the small component
// from `y` directly cancels in neither branch. Non-finite inputs keep
// MLX's own answers, as the Python handler leaves them.
mx::array csqrt(const mx::array& z) {
  mx::array x = mx::real(z), y = mx::imag(z);
  mx::array huge = mx::greater(mx::maximum(mx::abs(x), mx::abs(y)),
                               mx::array(1e18f, mx::float32));
  mx::array scale = mx::where(huge, mx::array(std::pow(2.0, -60), mx::float32),
                              mx::array(1.0f, mx::float32));
  mx::array xs = mx::multiply(x, scale), ys = mx::multiply(y, scale);
  mx::array t = mx::sqrt(mx::multiply(
      mx::array(2.0f, mx::float32),
      mx::add(cabs(make_complex(xs, ys)), mx::abs(xs))));
  mx::array tsafe =
      mx::where(mx::equal(t, mx::array(0.0f, mx::float32)), mx::ones_like(t), t);
  mx::array half = mx::divide(t, mx::array(2.0f, mx::float32));
  // copysign(half, ys): MLX has no signbit, so read the bit (-0.0 counts).
  mx::array neg = mx::less(mx::view(ys, mx::int32), mx::array(0, mx::int32));
  mx::array pos_re = mx::greater_equal(xs, mx::array(0.0f, mx::float32));
  mx::array re = mx::where(pos_re, half, mx::divide(mx::abs(ys), tsafe));
  mx::array im = mx::where(pos_re, mx::divide(ys, tsafe),
                           mx::where(neg, mx::negative(half), half));
  mx::array unscale = mx::where(huge, mx::array(std::pow(2.0, 30), mx::float32),
                                mx::array(1.0f, mx::float32));
  mx::array out =
      make_complex(mx::multiply(re, unscale), mx::multiply(im, unscale));
  return mx::where(mx::logical_and(mx::isfinite(x), mx::isfinite(y)), out,
                   mx::sqrt(z));
}

// _ctanh: complex tanh from real ops, the formulation XLA:CPU's elemental
// emitter uses (EmitComplexUnaryOp kTanh), so the two backends round alike.
// The fused-op fallback of ops_elementwise.cc `complex_tanh`, whose kernel
// spells the same arithmetic in one pass:
//   tanh(a+ib) = (e^2a - e^-2a + 4i sin b cos b) / (e^2a + e^-2a + 2cos 2b)
// with e^2a - e^-2a = expm1(2a) - expm1(-2a) (no cancellation near a = 0),
// e^2a + e^-2a - 2 = -expm1(2a) expm1(-2a) and 2 + 2cos 2b = 4cos^2 b (no
// cancellation where the denominator nears zero).  MLX's kernel computes
// tan b (1 - tanh^2 a) / (1 + ...) for the imaginary part, which cancels
// once tanh a rounds toward 1 (|a| > ~2) and is exactly 0 from |a| ~ 9.
// Once the exponential overflows, the real part is its limit +-1 and the
// imaginary part 4 sin b cos b / inf a correctly signed zero.  Special
// values follow XLA:CPU's selects bit for bit, including its +0 imaginary
// part for b = -0 (C99's conj symmetry would give -0; MLX's kernel gave +0
// too).
std::pair<mx::array, mx::array> ctanh_parts(const mx::array& a,
                                            const mx::array& b) {
  const mx::array two_a = mx::add(a, a);
  // A true expm1, as XLA:CPU's: expm1_f32's exp(x)-1 arm is 3-4 ULP on
  // 0.25 <= |x| < 3, and MLX's own kernel is worse there (expm1_accurate).
  const mx::array e1 = expm1_accurate(two_a);
  const mx::array e2 = expm1_accurate(mx::negative(two_a));
  const mx::array real_num = mx::subtract(e1, e2);
  const mx::array cb = mx::cos(b), sb = mx::sin(b);
  const mx::array four = mx::array(4.0f, mx::float32);
  const mx::array imag_num = mx::multiply(four, mx::multiply(cb, sb));
  const mx::array exp_sum_m2 = mx::negative(mx::multiply(e1, e2));
  const mx::array denom =
      mx::add(exp_sum_m2, mx::multiply(mx::multiply(cb, cb), four));
  const mx::array inf = mx::array(static_cast<float>(kInf), mx::float32);
  const mx::array one = mx::array(1.0f, mx::float32);
  // copysign(1, a): read the sign bit (-0 counts).
  const mx::array a_neg = mx::less(mx::view(a, mx::int32),
                                   mx::array(0, mx::int32));
  const mx::array limit = mx::where(a_neg, mx::negative(one), one);
  mx::array re = mx::where(mx::equal(exp_sum_m2, inf), limit,
                           mx::divide(real_num, denom));
  mx::array im = mx::divide(imag_num, denom);
  const mx::array a_inf = mx::isinf(a);
  const mx::array sin2b_nan = mx::isnan(imag_num);
  re = mx::where(mx::logical_and(sin2b_nan, mx::logical_not(a_inf)),
                 mx::full(a.shape(), std::nanf(""), mx::float32), re);
  const mx::array zero = mx::array(0.0f, mx::float32);
  im = mx::where(mx::logical_or(mx::equal(b, zero),
                                mx::logical_and(a_inf, sin2b_nan)),
                 zero, im);
  return {re, im};
}

std::vector<std::pair<std::string, int>> dtype_codes() {
  std::vector<std::pair<std::string, int>> v;
  v.reserve(static_cast<size_t>(kNumDtypes));
  for (int i = 0; i < kNumDtypes; i++) v.emplace_back(kDtypes[i].name, i);
  return v;
}

}  // namespace metaljax
