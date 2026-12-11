import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import check, run_metal

F = np.array([-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5], np.float32)
P = np.array([0.1, 0.7, 1.3, 2.9, 4.2], np.float32)  # positive
I = np.array([-7, -3, -1, 0, 1, 3, 7], np.int32)
B = np.array([True, False, True, True, False])


@pytest.mark.parametrize("fn", [
    jnp.exp, jnp.expm1, jnp.tanh, jnp.sin, jnp.cos, jnp.abs,
    jnp.floor, jnp.ceil, jnp.sign, jax.nn.sigmoid, jnp.negative, jnp.round,
])
def test_unary_float(fn):
    check(fn, F)


@pytest.mark.parametrize("fn", [jnp.log, jnp.log1p, jnp.sqrt, jax.lax.rsqrt, jnp.cbrt])
def test_unary_positive(fn):
    check(fn, P)


def test_isfinite():
    check(jnp.isfinite, np.array([1.0, np.inf, -np.inf, np.nan], np.float32))


def test_erf():
    check(jax.scipy.special.erf, F)


@pytest.mark.parametrize("fn", [
    jnp.add, jnp.subtract, jnp.multiply, jnp.maximum, jnp.minimum, jnp.arctan2,
])
def test_binary_float(fn):
    check(fn, F, np.roll(F, 1))


def test_divide_float():
    check(jnp.divide, F, np.roll(F, 1) + 3.1)


def test_power():
    check(jnp.power, P, np.array([2.0, 0.5, -1.0, 3.0, 0.0], np.float32))


def test_remainder_float():
    check(jax.lax.rem, F, np.array([2.0, 2.0, -2.0, 3.0, -3.0, 2.0, 2.0], np.float32))


def _rem_pairs(dtype):
    # Random pairs over 16 decades of ratio, then every edge value against
    # every edge value: signed zeros, infinities, NaN, huge/tiny magnitudes,
    # and 0.2578125 = 16 * 0.01611328125 exactly, where the inexact spelling
    # x - y * trunc(x / y) answers y instead of 0.  (No f32/bf16 subnormals:
    # the GPU flushes them, like every float op here.)
    rng = np.random.default_rng(7)
    edge = np.array([0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 3.0, -3.0, np.inf,
                     -np.inf, np.nan, 1e-30, -1e-30, 7.0, -7.0, 65504.0,
                     1e30, -1e30, 0.2578125, 0.01611328125], np.float32)
    n = 4096
    a = (rng.standard_normal(n) * 10.0 ** rng.integers(-4, 5, n))
    b = (rng.standard_normal(n) * 10.0 ** rng.integers(-4, 5, n))
    a = np.concatenate([a.astype(np.float32), np.repeat(edge, len(edge))])
    b = np.concatenate([b.astype(np.float32), np.tile(edge, len(edge))])
    with np.errstate(over="ignore"):
        return a.astype(dtype), b.astype(dtype)


def _same_bits(got, want):
    got = np.asarray(got)
    want = np.asarray(want)
    assert got.dtype == want.dtype and got.shape == want.shape
    u = np.uint32 if got.itemsize == 4 else np.uint16
    nan = np.isnan(want.astype(np.float32))
    assert np.array_equal(np.isnan(got.astype(np.float32)), nan)
    bad = (got.view(u) != want.view(u)) & ~nan
    assert not bad.any(), (f"{int(bad.sum())} elements differ, e.g. "
                           f"{got[bad][:4]} vs {want[bad][:4]}")


@pytest.mark.parametrize("dtype", [np.float32, np.float16, jnp.bfloat16])
def test_remainder_float_is_exact_fmod(dtype):
    # stablehlo.remainder is C's fmod, whose result is always exact: the
    # plugin must match np.fmod and jax-CPU BIT FOR BIT, sign of zero
    # included -- in a fused (compiled) program too, where MLX's own
    # remainder used Metal's fast fmod (jax-v0.11.2 lax_test
    # testOpAgainstNumpy594).
    a, b = _rem_pairs(dtype)
    want = np.fmod(a.astype(np.float32), b.astype(np.float32)).astype(dtype)
    got = run_metal(jax.lax.rem, a, b)[0]
    _same_bits(got, want)
    with jax.default_device(jax.devices("cpu")[0]):
        cpu = np.asarray(jax.jit(jax.lax.rem)(a, b))
    _same_bits(got, cpu)
    # ...fused among other ops, with a broadcast (stride-0) divisor.
    f = lambda x: (jax.lax.rem(x, jnp.asarray(0.7, dtype)), x * 2)
    with jax.default_device(jax.devices("cpu")[0]):
        cpu = [np.asarray(v) for v in jax.jit(f)(a)]
    for g, w in zip(run_metal(f, a), cpu):
        _same_bits(g, w)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, jnp.bfloat16])
def test_remainder_float_in_scan_matches_cpu(dtype):
    # The same op inside a counted loop, which the generated msl_scan kernel
    # claims (its table spelled a bare `metal::fmod`, fast in a generated
    # kernel): bit-exact against jax-CPU.
    def loop(h, xs):
        def body(c, x):
            c = jax.lax.rem(x * jnp.asarray(300.0, c.dtype),
                            jnp.abs(c) + jnp.asarray(0.01, c.dtype))
            return c, c
        return jax.lax.scan(body, h, xs)

    rng = np.random.default_rng(8)
    h0 = rng.standard_normal((8, 16)).astype(dtype)
    xs = rng.standard_normal((32, 8, 16)).astype(dtype)
    with jax.default_device(jax.devices("cpu")[0]):
        cpu = [np.asarray(v) for v in jax.jit(loop)(h0, xs)]
    for g, w in zip(run_metal(loop, h0, xs), cpu):
        _same_bits(g, w)


def test_int_arith():
    check(lambda a, b: a + b * a - b, I, np.roll(I, 2))


def test_int_div_rem_trunc():
    d = np.array([3, -3, 2, 5, -2, 4, -4], np.int32)
    check(jax.lax.div, I, d)
    check(jax.lax.rem, I, d)


@pytest.mark.parametrize("dt", [np.int8, np.int16, np.int32])
def test_int_div_rem_at_int_min(dt):
    # An INT_MIN dividend over divisors other than 0 (and -1 itself, which
    # XLA wraps): stablehlo divide truncates, remainder takes the dividend's
    # sign, and jnp's // and % floor on top of the two.  The interpreted
    # handler divided MAGNITUDES until 0.12.0, and abs(INT_MIN) wraps:
    # int8(-128) / 2 answered 64 (XLA: -64), and rem / // / % with it.
    lo = np.iinfo(dt).min
    a = np.array([lo, lo, lo, lo, lo, lo + 1, -7, 7, lo], dt)
    b = np.array([2, -2, 3, 7, -1, 2, 2, -3, np.iinfo(dt).max], dt)
    check(lambda a, b: (jax.lax.div(a, b), jax.lax.rem(a, b), a // b, a % b),
          a, b)


@pytest.mark.parametrize("dt", [np.int8, np.int16, np.int32,
                                np.uint8, np.uint16, np.uint32])
def test_int_div_by_zero(dt):
    # XLA:CPU's answers (elemental_ir_emitter.cc EmitIntegerDivide /
    # EmitIntegerRemainder): x / 0 == -1 (all-ones unsigned) for EVERY x,
    # x % 0 == x, INT_MIN / -1 == INT_MIN, INT_MIN % -1 == 0 -- and jnp's //
    # and % on top (x // 0 == -2 for signed x != 0, -1 at 0 // 0; x % 0 ==
    # 0).  Until 0.12.0 the interpreted handler divided MAGNITUDES and fixed
    # the sign up afterwards: x / 0 answered +1 for a negative x and -1 for a
    # positive one, an unsigned 0 / 0 answered 0, and abs(INT_MIN) wrapped,
    # so INT_MIN broke for every divisor (test_int_div_rem_at_int_min).  The
    # divisor as a runtime zero, a literal zero, and divisors the compiler
    # can prove zero (x - x, x & 0).
    ii = np.iinfo(dt)
    if ii.min < 0:
        a = np.array([ii.min, ii.min + 1, -7, -1, 0, 1, 7, ii.max, ii.min,
                      5, -5, 0, ii.min, ii.max], dt)
        b = np.array([0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 2, -1, 2, -1], dt)
    else:
        a = np.array([0, 1, 7, ii.max, ii.max - 1, 5, 9, 0, 100], dt)
        b = np.array([0, 0, 0, 0, 0, 2, ii.max, ii.max, 7], dt)

    def forms(x, y):
        return (jax.lax.div(x, y), jax.lax.rem(x, y), x // y, x % y,
                jnp.divmod(x, y)[0], jnp.fmod(x, y))
    check(forms, a, b)
    zero = dt(0)
    check(lambda x: forms(x, jnp.full_like(x, zero)), a)
    check(lambda x: forms(x, x - x), a)
    check(lambda x: forms(x, x & zero), a)


@pytest.mark.parametrize("dt", ["int4", "uint4", "int2", "uint2"])
def test_int_div_by_zero_subbyte(dt):
    # The emulated sub-byte integers (int8/uint8 storage, re-gridded after
    # each op) take the same divide; every pair of values, divisor 0 and
    # INT_MIN / -1 among them.  An unsigned x / 0 is all-ones IN THE NARROW
    # TYPE (15 for uint4, 3 for uint2): the storage's 255 wrapped by the
    # regrid (metal_lowering.cc IsIntGridWrapOp), an interaction nothing
    # else pins.  On main before 0.12.0: int4 9 of 256 div pairs wrong
    # (-8 / 0 answered 1), uint4 0 / 0 answered 0 (CPU 15), int2 3 of 16,
    # uint2 0 / 0 answered 0 (CPU 3) -- `//` and `%` with them.  Outputs
    # compared both as the narrow type (the transfer path) and converted to
    # int32 inside the program.
    import ml_dtypes
    T = getattr(ml_dtypes, dt)
    ii = ml_dtypes.iinfo(T)
    vals = np.arange(int(ii.min), int(ii.max) + 1)
    a = np.repeat(vals, len(vals)).astype(T)
    b = np.tile(vals, len(vals)).astype(T)

    def forms(x, y):
        out = (jax.lax.div(x, y), jax.lax.rem(x, y), x // y, x % y)
        return out + tuple(o.astype(jnp.int32) for o in out)
    got = run_metal(forms, a, b)
    with jax.default_device(jax.devices("cpu")[0]):
        want = [np.asarray(w) for w in jax.jit(forms)(a, b)]
    names = ["div", "rem", "floordiv", "mod"] * 2
    for k, (g, w) in enumerate(zip(got, want)):
        assert g.dtype == w.dtype, (names[k], g.dtype, w.dtype)
        gi, wi = g.astype(np.int64), w.astype(np.int64)
        bad = np.flatnonzero(gi != wi)
        assert not len(bad), (
            f"{dt} {names[k]}: {len(bad)} of {gi.size} pairs off XLA:CPU, e.g. "
            + ", ".join(f"{int(a[i])}/{int(b[i])}: {int(gi[i])} vs {int(wi[i])}"
                        for i in bad[:6]))


@pytest.mark.parametrize("dt", ["float32", "float16", "bfloat16"])
def test_sign_specials(dt):
    # sign maps both zeros, and a NaN, to themselves (XLA:CPU: copysign of
    # (x != 0) with a NaN select); MLX's Sign answered +0 for -0 until 0.12.0.
    # An f32/bf16 subnormal is a zero to Metal's compare AND to XLA:CPU's
    # (it flushes denormals), so it maps to its signed zero; an f16 one is
    # normal in f32 and maps to +-1.  NaN payloads: docs/coverage.md's
    # canonicalizing GPU (bf16), so only NaN-ness is compared there.
    T = jnp.dtype(dt).type
    v = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 3.5, -2.5,
                  1e-40, -1e-40, 6e-8, -6e-8, 7.0], np.float32).astype(T)
    got = run_metal(jax.lax.sign, v)[0]
    with jax.default_device(jax.devices("cpu")[0]):
        want = np.asarray(jax.jit(jax.lax.sign)(v))
    g32, w32 = got.astype(np.float32), want.astype(np.float32)
    nan = np.isnan(w32)
    np.testing.assert_array_equal(np.isnan(g32), nan)
    u = {2: np.uint16, 4: np.uint32}[got.dtype.itemsize]
    np.testing.assert_array_equal(got[~nan].view(u), want[~nan].view(u))
    # ...and -0 itself, through jnp.sign and an arithmetic use of it
    check(lambda x: (jnp.sign(x), jnp.signbit(jnp.sign(x)), jnp.sign(x) * 2),
          v[:2])


def test_int_bitwise():
    check(lambda a, b: (a & b) ^ (a | b), I, np.roll(I, 1))
    check(jnp.invert, I)


def test_shifts():
    a = np.array([1, 2, -4, 8, -16], np.int32)
    s = np.array([0, 1, 2, 3, 4], np.int32)
    check(jax.lax.shift_left, a, s)
    check(jax.lax.shift_right_arithmetic, a, s)
    check(jax.lax.shift_right_logical, a, s)
    u = a.astype(np.uint32)
    check(jax.lax.shift_right_logical, u, s.astype(np.uint32))


_SHIFTS = [jax.lax.shift_left, jax.lax.shift_right_arithmetic,
           jax.lax.shift_right_logical]


@pytest.mark.parametrize("fn", _SHIFTS)
@pytest.mark.parametrize("amt", [0, 1, 4, 31, 32, 33, 64])
def test_shift_by_splat_constant(fn, amt):
    # A constant shift amount reaches the handler as broadcast_in_dim of a
    # splat constant; the guard is then resolved statically (in-range ->
    # bare shift, out-of-range -> the fill), so both arms must still match
    # XLA: 0 for left/logical, top-bit propagation for arithmetic -- on an
    # UNSIGNED operand too (XLA's AShr ignores signedness).
    a = np.array([1, 2, -4, 8, -16, -1, 0x7FFFFFFF, np.int32(-2**31)], np.int32)
    check(lambda x: fn(x, jnp.full_like(x, amt)), a)
    for dt in (np.int8, np.int16):
        s = np.array([1, 2, -128, 127, 0, -3], np.int64).astype(dt)
        check(lambda x: fn(x, jnp.full_like(x, amt)), s)
    for dt in (np.uint8, np.uint16, np.uint32):
        u = np.array([1, 2, 0, 255, 128, 0x8001, 0xFFFF, 0x80000000,
                      0xFFFFFFFF], np.int64).astype(dt)
        check(lambda x: fn(x, jnp.full_like(x, amt)), u)


@pytest.mark.parametrize("fn", _SHIFTS)
def test_shift_by_dynamic_amount(fn):
    # Non-constant amounts keep the compare/select guard.
    a = np.array([1, 2, -4, 8, -16, -1, 0x7FFFFFFF], np.int32)
    s = np.array([0, 1, 2, 31, 32, 40, 33], np.int32)
    check(fn, a, s)
    check(fn, a.astype(np.uint32), s.astype(np.uint32))


@pytest.mark.parametrize("fn", _SHIFTS)
@pytest.mark.parametrize("dt", [np.uint8, np.int8])
def test_shift_every_8bit_pair(fn, dt):
    # Every value against every amount: 128 of the 256 uint8 values used to
    # shift right ARITHMETICALLY as if logically (0x80 >> 1 is 0xC0), and a
    # negative int8 amount slipped past the width guard (x << -128 was x).
    v = np.arange(256).astype(np.uint8).view(dt)
    check(fn, np.repeat(v, 256), np.tile(v, 256))


@pytest.mark.parametrize("fn", _SHIFTS)
def test_shift_amount_compared_unsigned(fn):
    # XLA compares the amount UNSIGNED against the width: a negative amount
    # and a uint32 one >= 2^31 are huge, and saturate (0, or the top-bit fill).
    for dt, amts in ((np.int16, [-1, -16, -17, -32768, 15, 16]),
                     (np.int32, [-1, -32, -2**31, 31, 32]),
                     (np.uint32, [2**31, 2**32 - 1, 2**32 - 32, 31, 32])):
        amts = np.asarray(amts, np.int64).astype(dt)
        vals = np.asarray([1, -1, 0x4000, -0x4000, 7], np.int64).astype(dt)
        check(fn, np.repeat(vals, len(amts)), np.tile(amts, len(vals)))
        check(lambda x: fn(x, jnp.full_like(x, amts[0])), vals)


def _module64(ty, op, n):
    # x64 is off, so 64-bit operands cross as u32 pairs and are bitcast
    # inside the program.
    pair, vec = f"tensor<{n}x2xui32>", f"tensor<{n}x{ty}>"
    unary = op in ("popcnt", "count_leading_zeros")
    args = "%x" if unary else "%x, %y"
    return f"""
module @m {{
  func.func public @main(%a: {pair}, %b: {pair}) -> {pair} {{
    %x = stablehlo.bitcast_convert %a : ({pair}) -> {vec}
    %y = stablehlo.bitcast_convert %b : ({pair}) -> {vec}
    %r = stablehlo.{op} {args} : {vec}
    %o = stablehlo.bitcast_convert %r : ({vec}) -> {pair}
    return %o : {pair}
  }}
}}
"""


@pytest.mark.parametrize("ty", ["ui64", "i64"])
@pytest.mark.parametrize("op", ["shift_left", "shift_right_logical",
                                "shift_right_arithmetic", "popcnt",
                                "count_leading_zeros"])
def test_bits_64(ty, op):
    from jax._src.lib import xla_client as xc

    vals = np.asarray([0, 1, 3, 2**63, 2**63 - 1, 2**64 - 1, 2**32,
                       0xF0F0F0F0F0F0F0F0], np.uint64)
    amts = np.asarray(list(range(0, 66, 3)) + [63, 64, 2**64 - 1, 2**63,
                                               2**32, 2**32 + 1], np.uint64)
    a = np.repeat(vals, len(amts)).view(np.uint32).reshape(-1, 2)
    b = np.tile(amts, len(vals)).view(np.uint32).reshape(-1, 2)
    text = _module64(ty, op, a.shape[0])
    outs = []
    for dev in (jax.devices("cpu")[0], jax.devices("metal")[0]):
        exe = dev.client.compile_and_load(text, [dev], xc.CompileOptions())
        out = exe.execute([jax.device_put(a, dev), jax.device_put(b, dev)])
        outs.append(np.asarray(out[0]))
    np.testing.assert_array_equal(outs[1], outs[0])


@pytest.mark.parametrize("dt", [np.int8, np.uint8, np.int16, np.uint16,
                                np.int32, np.uint32])
def test_popcnt_clz_every_width(dt):
    # Every value of the 8- and 16-bit types; edges plus random for 32-bit.
    w = 8 * np.dtype(dt).itemsize
    if w <= 16:
        v = np.arange(2 ** w).astype(np.dtype(f"u{w // 8}")).view(dt)
    else:
        rng = np.random.default_rng(32)
        v = np.concatenate([
            np.asarray([0, 1, 2**31 - 1, 2**31, 2**32 - 1, 0x00010000],
                       np.int64),
            rng.integers(0, 2**32, 500, dtype=np.int64)]).astype(dt)
    check(jax.lax.population_count, v)
    check(jax.lax.clz, v)


def test_shift_by_nonsplat_constant():
    # A per-element constant vector is not a splat: the guard must stay.
    a = np.array([1, 2, -4, 8, -16], np.int32)
    s = jnp.array([0, 3, 31, 32, 99], np.int32)
    for fn in _SHIFTS:
        check(lambda x: fn(x, s), a)


def test_int4_unpack_shift_chain():
    # The motivating pattern (keras int4 dequant): shift a packed byte by a
    # broadcast constant, then mask.
    packed = np.array([0x00, 0x1F, 0x7A, 0xFF, 0x88], np.uint8)
    check(lambda p: (jax.lax.shift_right_logical(p, jnp.full_like(p, 4)),
                     p & jnp.full_like(p, 0x0F)), packed)


def test_bool_logic():
    check(lambda a, b: jnp.logical_and(a, b) | jnp.logical_xor(a, ~b), B, np.roll(B, 1))


@pytest.mark.parametrize("fn", [
    jnp.less, jnp.less_equal, jnp.greater, jnp.greater_equal, jnp.equal, jnp.not_equal,
])
def test_compare(fn):
    check(fn, F, np.roll(F, 1))
    check(fn, I, np.roll(I, 1))


def test_where():
    check(jnp.where, B, F[:5], np.roll(F[:5], 1))


def test_clip():
    check(lambda x: jnp.clip(x, -1.0, 1.0), F)


def test_scalar_promotion():
    check(lambda x: 2 * x + 1.5, F)


@pytest.mark.parametrize("dt", [np.float16, jnp.bfloat16])
def test_half_precision(dt):
    x = np.linspace(-2, 2, 8).astype(np.float32)
    check(lambda a: jnp.tanh(a) * a + 1, x.astype(dt), rtol=2e-2, atol=2e-2)


def test_bf16_hex_splat_constant():
    # xla-translate emits bf16 specials as hex splats (dense<0xFF80> = -inf);
    # the MLIR bindings mis-decode those as float(hex) if allowed to.
    from helpers import run_module

    mod = """
module {
  func.func @main() -> (tensor<2xbf16>, tensor<bf16>) {
    %c = stablehlo.constant dense<0xFF80> : tensor<2xbf16>
    %s = stablehlo.constant dense<0x3F80> : tensor<bf16>
    return %c, %s : tensor<2xbf16>, tensor<bf16>
  }
}
"""
    a, b = run_module(mod)
    assert np.all(np.isneginf(a.astype(np.float32)))
    assert float(b.astype(np.float32)) == 1.0


def test_emulated_dtypes_i4_f8():
    # int4/uint4 in i8/u8 storage with 4-bit wraparound; float8 as exact
    # values in f16 with grid quantization on convert.
    check(lambda x: x.astype(jnp.float8_e4m3fn).astype(jnp.float32),
          np.array([1.7, 300.0, 1e-6, -2.5], np.float32))
    check(lambda x: x.astype(jnp.float8_e5m2).astype(jnp.float32),
          np.array([1e6, np.nan, 0.1], np.float32))
    check(lambda a, b: (a.astype(jnp.int4) + b.astype(jnp.int4))
          .astype(jnp.int32),
          np.array([7, -8], np.int32), np.array([1, -1], np.int32))
    check(lambda x: x.astype(jnp.uint4).astype(jnp.int32),
          np.array([3, 17], np.int32))


def test_expm1_accuracy():
    # MLX's Metal expm1 kernel is fast-math (worst rel 2e-5); the generic
    # comparison grid is too coarse to catch it.
    x = np.concatenate([np.linspace(-10, 10, 501),
                        np.logspace(-8, 1, 300),
                        -np.logspace(-8, 1, 300)]).astype(np.float32)
    check(lambda v: jnp.expm1(v), x, rtol=5e-7, atol=1e-8)


def _jit_on(platform, f, *args):
    """Run f through the REAL backend on `platform` (the bare Interpreter
    used by `check` never calls mx.compile, where this bug lives)."""
    with jax.default_device(jax.devices(platform)[0]):
        return np.asarray(jax.jit(f)(*[jnp.asarray(a) for a in args]))


def test_rank0_constant_is_not_a_lossy_literal():
    # mx.compile inlines RANK-0 constants into generated Metal source as
    # %.7g decimal literals -- one digit short of float32's 9-digit round
    # trip, so 2/3 of constants come back 1 ULP off. A single f32 multiply
    # is exactly rounded on any IEEE backend, so metal must match CPU bit
    # for bit here.
    consts = np.array([np.pi, np.pi / 2, 1 / 3, 12345.6789, 0.7, 8.5e-9,
                       1e-7, 2.0, 0.1, 0.5], np.float32)
    # rank-0 operands in a CHAIN: a constant that first feeds
    # broadcast_in_dim rides in memory anyway, and a lone binary op uses
    # MLX's prebuilt kernel (scalar as a kernel argument) -- only a fused
    # multi-op kernel bakes the literal.
    xs = np.array([0.995, -3.25, 7.125, 1.0000001], np.float32)

    def f(v):
        return jnp.stack([jnp.float32(c) * v * v for c in consts])

    for x in xs:
        got, want = _jit_on("metal", f, x), _jit_on("cpu", f, x)
        bad = np.argwhere(got != want).ravel()
        assert not len(bad), (
            f"x={x}: {len(bad)}/{got.size} products differ: "
            f"{[(float(consts[i]), float(got[i]), float(want[i])) for i in bad[:4]]}")


def test_ill_conditioned_constant_expression_matches_cpu():
    # One ULP on a constant is invisible until something ill-conditioned
    # amplifies it: jax's scipy.stats.cauchy.isf is tan(pi/2 - pi*q), whose
    # condition number is ~64 at the ends of the test's clipped q range
    # (scipy_stats_test's testCauchyIsf, which compares the jitted result
    # against the op-by-op one, saw 3.8e-5 there against a 3e-4 tolerance,
    # and up to 4.7e-3 closer to the pole).
    def f(v):
        return jnp.tan(jnp.float32(np.pi / 2) - jnp.float32(np.pi) * v)

    for q in (0.995, 0.005, 0.99, 0.01, 0.75):
        got = _jit_on("metal", f, np.float32(q))
        want = _jit_on("cpu", f, np.float32(q))
        rel = abs(float(got) - float(want)) / abs(float(want))
        assert rel < 1e-6, f"q={q}: {got} vs {want} (rel {rel:.3e})"
