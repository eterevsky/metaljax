"""bitcast_convert at a narrow FLOAT end (f8*, f6*, f4E2M1FN), bit for bit.

metaljax stores these formats as exact VALUES in a wider float (float16;
float32 for f8E8M0FNU), so a bitcast has to ENCODE the value to its code on
the way in and DECODE a code to a value on the way out -- through the
plugin's one pair of tables (metal_dtypes.h), which the host transfers and
the constant decoder read too, and, for E8M0's encode, the bit rule
`E8m0Code` (XLA's and ml_dtypes' cast, implemented on the host and on the
device).  Comparisons are against XLA:CPU and read the outputs' BITS
(`.view(uint)`), not their values: NaN payloads, -0, the subnormals, E8M0's
2^-127 and its single NaN, the FNUZ formats' lone NaN at 0x80 all have to come
back as exactly the byte the CPU backend gives.  The few tests that compare
Metal against Metal say so: they are consistency guards between two device
paths, each also held to the CPU elsewhere.

What is bit-exact is a code that is MOVED (a bitcast, a transfer, a gather, a
select of non-constant data).  A NaN that is COMPUTED is not: Metal's float
arithmetic returns the canonical +NaN where XLA:CPU keeps the operand's sign
and payload, and the convert onto an f8 grid loses a NaN's sign -- both
older than the bitcast, both pinned below as strict xfails, so a fix shows
up as an XPASS.  (metal_dtypes.h lists every known difference, including the
three places XLA:CPU itself does not keep an f8 NaN's byte.)

The shapes are what jax's shape rule plus XLA:CPU accept (measured on jax
0.12): an f8 to and from every 8/16/32-bit type, i4/ui4/f4 (two per byte) and
i2/ui2 (four); f4 to and from i4/ui4, i2/ui2 (a field into two crumbs) and,
packed, the 8-bit types; f6 to f6 only (f6 to i2 passes jax's shape rule and
crashes XLA:CPU's compiler; metaljax declines it by name).  The integer
nibbles and crumbs repack the same way (i4/ui4 <-> i2/ui2).

The MX programs that need these bitcasts (jax.nn.scaled_dot_general's mxfp8 /
mxfp4 modes) also divide by an f32 SUBNORMAL, which Metal flushes.  The
subnormal-divisor fold (metal_lowering.cc `LowerDivideFold`) computes what
XLA:CPU computes for exactly two forms, `x / C` and `x / broadcast(...
select(p, C, y))` with C a uniform f32 subnormal -- at the top level, in a
callee, inside every region (loop bodies, branches), where XLA's parse has
hoisted C out as a capture, and under an explicit mesh, through the sharding
annotations jax 0.12 puts on nearly every value.  The tests at the end hold
it to the CPU there, pin the forms XLA:CPU itself leaves a run-time divide
(among them a broadcast dividend XLA sinks with the divisor's, within one
computation), the decline when the select sits outside a region XLA:CPU
moves `1/select` out of, the places the fold goes further than XLA:CPU (a
loop-invariant carry holding a BROADCAST of C, which XLA:CPU does not sink:
its scan is NaN, Metal's finite; a dividend XLA turns into such a broadcast
by a reshape or a transpose -- strict xfails, pending Oleg's call), and read the
fold off the tape.
"""

from functools import partial

import ml_dtypes
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax

from helpers import run_metal

F8 = [ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2, ml_dtypes.float8_e4m3,
      ml_dtypes.float8_e3m4, ml_dtypes.float8_e8m0fnu,
      ml_dtypes.float8_e4m3b11fnuz, ml_dtypes.float8_e5m2fnuz,
      ml_dtypes.float8_e4m3fnuz]
F6 = [ml_dtypes.float6_e2m3fn, ml_dtypes.float6_e3m2fn]
F4 = ml_dtypes.float4_e2m1fn

CODES = np.arange(256, dtype=np.uint8)
C4 = np.arange(16, dtype=np.uint8)
C6 = np.arange(64, dtype=np.uint8)

bc = lax.bitcast_convert_type


def _ids(dts):
    return [np.dtype(d).name for d in dts]


def _bits(a, mask=None):
    a = np.asarray(a)
    u = a.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[a.dtype.itemsize])
    return u if mask is None else u & mask


def check_bits(f, *args, mask=None):
    """f on Metal vs XLA:CPU, every output compared by its bit pattern.

    `mask` keeps a sub-byte type's logical bits: ml_dtypes' f4/f6 occupy a
    byte, and only the low 4/6 of it are the value."""
    got = run_metal(f, *args)
    with jax.default_device(jax.devices("cpu")[0]):
        want = [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want)):
        assert g.shape == w.shape, f"out[{i}]: {g.shape} != {w.shape}"
        assert g.dtype == w.dtype, f"out[{i}]: {g.dtype} != {w.dtype}"
        gb, wb = _bits(g, mask).ravel(), _bits(w, mask).ravel()
        bad = np.nonzero(gb != wb)[0]
        assert not len(bad), (
            f"out[{i}]: {len(bad)} of {gb.size} differ, first "
            f"{[(hex(int(gb[k])), hex(int(wb[k]))) for k in bad[:6]]}")


# ------------------------------------------------------------ the f8 family

@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_decode_every_code(dt):
    # u8 -> f8 on the device; the f8 leaves through the host encode.
    check_bits(lambda u: bc(u, dt), CODES)
    check_bits(lambda u: bc(u, dt), CODES.view(np.int8).reshape(16, 16))


@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_encode_every_code(dt):
    # The f8 arrives through the host decode; the device encodes it.
    x = CODES.view(dt)
    check_bits(lambda a: bc(a, jnp.uint8), x)
    check_bits(lambda a: bc(a, jnp.int8), x.reshape(4, 64))


@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_round_trip_on_device(dt):
    # decode then encode, both on the device: the identity on EVERY code,
    # NaN payloads included (XLA's own bitcast round trip is).
    check_bits(lambda u: bc(bc(u, dt), jnp.uint8), CODES)
    check_bits(lambda u: bc(bc(u, dt), jnp.int8), CODES.view(np.int8))
    # ...and a host round trip with no bitcast at all: the transfers keep
    # the payload too (they used to quiet a signalling f8 NaN).
    check_bits(lambda a: a, CODES.view(dt))


@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_rank0_and_empty(dt):
    for c in (0x00, 0x01, 0x7D, 0x7F, 0x80, 0xFF):
        check_bits(lambda u: bc(bc(u, dt), jnp.uint8), np.uint8(c))
    check_bits(lambda u: bc(u, dt), np.zeros((0, 3), np.uint8))
    check_bits(lambda a: bc(a, jnp.uint8), np.zeros((2, 0), dt))


@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_widening_and_narrowing(dt):
    x = CODES.view(dt)
    check_bits(lambda a: bc(a, jnp.uint16), x.reshape(128, 2))
    check_bits(lambda a: bc(a, jnp.float16), x.reshape(128, 2))
    check_bits(lambda a: bc(a, ml_dtypes.bfloat16), x.reshape(128, 2))
    check_bits(lambda a: bc(a, jnp.float32), x.reshape(64, 4))
    check_bits(lambda a: bc(a, jnp.int32), x.reshape(8, 8, 4))
    check_bits(lambda u: bc(u, dt), CODES.view(np.uint16))
    check_bits(lambda u: bc(u, dt), CODES.view(np.float32).reshape(8, 8))
    check_bits(lambda u: bc(bc(u, dt), jnp.uint8), CODES.view(np.uint32))


@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_to_and_from_the_sub_byte_integers(dt):
    x = CODES.view(dt)
    check_bits(lambda a: bc(a, jnp.int4).astype(jnp.int32), x)
    check_bits(lambda a: bc(a, jnp.uint4).astype(jnp.int32), x)
    check_bits(lambda a: bc(a, jnp.int2).astype(jnp.int32), x)
    check_bits(lambda a: bc(a, jnp.uint2).astype(jnp.int32), x)
    nib = np.arange(512).reshape(256, 2).astype(np.int8).astype(ml_dtypes.int4)
    check_bits(lambda a: bc(a, dt), nib)
    check_bits(lambda a: bc(bc(a, dt), jnp.uint8), nib)


@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_to_every_other_narrow_float(dt):
    x = CODES.view(dt)
    for other in F8:
        if other is not dt:
            check_bits(lambda a, o=other: bc(a, o), x)
    check_bits(lambda a: bc(a, F4), x, mask=np.uint8(0xF))


def test_f8e5m2_is_float16s_high_byte():
    # The storage for E5M2 is float16 and the codec is the high byte, so a
    # bitcast through f16 pairs agrees with XLA:CPU's.
    x = CODES.view(ml_dtypes.float8_e5m2).reshape(128, 2)
    check_bits(lambda a: bc(bc(a, jnp.float16), ml_dtypes.float8_e5m2), x)


def test_f8_constants_keep_their_code():
    # A constant of the type is decoded at lowering through the same table:
    # the NaN codes, E8M0's 2^-127 and its NaN come out as their own bytes.
    for dt in F8:
        c = CODES.view(dt)   # numpy: lowered as a stablehlo.constant
        check_bits(lambda u, c=c: bc(jnp.asarray(c), jnp.uint8) ^ u, CODES)


def test_f8_values_computed_on_device_encode_like_the_transfer():
    # CONSISTENCY (Metal vs Metal): a value that never met the grid (the
    # float8 family is left unrounded between ops) encodes the way the host
    # transfer does -- the device bitcast and the transfer of the SAME buffer
    # agree byte for byte, NaNs included.  The CPU comparison of the same
    # programs is the next test.
    rng = np.random.default_rng(7)
    for dt in F8:
        a = CODES.view(dt)
        b = rng.permutation(CODES).view(dt)
        for f in (lambda x, y: x + y, lambda x, y: x * y,
                  lambda x, y: x - y, lambda x, y: jnp.exp(x) * y,
                  lambda x, y: jnp.sqrt(x) / y):
            (via_bitcast,) = run_metal(lambda x, y, f=f: bc(f(x, y),
                                                             jnp.uint8), a, b)
            (via_host,) = run_metal(f, a, b)
            np.testing.assert_array_equal(via_bitcast, via_host.view(np.uint8))


F8_ARITH = [lambda x, y: x + y, lambda x, y: x * y, lambda x, y: x - y,
            lambda x, y: x / y, lambda x, y: jnp.sqrt(x) + 0 * y]


def _f8_arith_outputs(dt):
    rng = np.random.default_rng(7)
    a = CODES.view(dt)
    b = rng.permutation(CODES).view(dt)
    f = lambda x, y: [bc(g(x, y), jnp.uint8) for g in F8_ARITH]
    got = run_metal(f, a, b)
    with jax.default_device(jax.devices("cpu")[0]):
        want = [np.asarray(v) for v in jax.jit(f)(a, b)]
    return got, want


@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_f8_arithmetic_then_bitcast_matches_cpu(dt):
    # The same computed values as above against XLA:CPU: every code whose
    # result is a NUMBER on both sides comes out as the CPU's byte.
    for i, (g, w) in enumerate(zip(*_f8_arith_outputs(dt))):
        with np.errstate(invalid="ignore"):
            num = ~(np.isnan(g.view(dt).astype(np.float32)) |
                    np.isnan(w.view(dt).astype(np.float32)))
        bad = np.nonzero(g[num] != w[num])[0]
        assert not len(bad), (f"op {i}: {len(bad)} non-NaN codes differ, "
                              f"first {[(hex(g[num][k]), hex(w[num][k])) for k in bad[:6]]}")


@pytest.mark.xfail(strict=True, reason=(
    "known, older than the bitcast: Metal's float arithmetic returns the "
    "canonical +NaN, XLA:CPU keeps the operand NaN's sign and payload "
    "(e5m2 0x7E where CPU has 0x7F, e4m3 0x7C for 0xFC)"))
@pytest.mark.parametrize("dt", [ml_dtypes.float8_e5m2, ml_dtypes.float8_e4m3,
                                ml_dtypes.float8_e3m4],
                         ids=["e5m2", "e4m3", "e3m4"])
def test_f8_computed_nan_codes_match_cpu(dt):
    for g, w in zip(*_f8_arith_outputs(dt)):
        np.testing.assert_array_equal(g, w)


def test_f8_converts_then_bitcasts_match_cpu():
    # A convert onto the grid followed by a bitcast: what an f8 quantizer
    # does, over every float16 pattern whose convert is not a NaN.  (A NaN's
    # SIGN and payload are not the codec's to keep there: the convert
    # computes in float32 and Metal's float32 -> float16 conversion
    # canonicalizes the NaN before the storage ever holds it, and XLA:CPU
    # itself keeps the sign from an f32 source but drops it from an f16
    # one.  The bitcast-only tests above pin every NaN code exactly.)
    h = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(np.float16)
    for dt in [ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2,
               ml_dtypes.float8_e4m3, ml_dtypes.float8_e3m4,
               ml_dtypes.float8_e4m3b11fnuz, ml_dtypes.float8_e5m2fnuz,
               ml_dtypes.float8_e4m3fnuz]:
        with np.errstate(invalid="ignore", over="ignore"):
            x = h[~np.isnan(h.astype(dt).astype(np.float32))]
        check_bits(lambda x, dt=dt: bc(x.astype(dt), jnp.uint8), x)


@pytest.mark.xfail(strict=True, reason=(
    "known, older than the bitcast, the accepted NaN exception (Oleg, "
    "2026-11-03): the convert onto an f8 grid loses a NaN's sign (Metal's float32 -> "
    "float16 conversion canonicalizes it) -- negative overflow to E4M3FN is "
    "0x7F where XLA:CPU has 0xFF, a -NaN to E4M3/E3M4/E5M2 0x7C for 0xFC"))
@pytest.mark.parametrize("dt", [ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e4m3,
                                ml_dtypes.float8_e3m4, ml_dtypes.float8_e5m2],
                         ids=["e4m3fn", "e4m3", "e3m4", "e5m2"])
def test_f8_convert_keeps_a_nans_sign(dt):
    x = np.array([-1e30, -np.inf, -np.nan, np.nan, 1e30], np.float32)
    check_bits(lambda x: bc(x.astype(dt), jnp.uint8), x)


# ------------------------------------------------------- f8E8M0FNU's encode

E8 = ml_dtypes.float8_e8m0fnu


def _e8m0_f32_patterns():
    """Every positive f32 subnormal (and its negative), every exponent with
    the mantissas around both rounding points, the specials, and a random
    spread: what `E8m0Code` (and its device twin) has to get right."""
    sub = np.arange(1 << 23, dtype=np.uint32)
    ex = np.arange(256, dtype=np.uint32) << 23
    man = np.array([0, 1, 2, 0x3504F3, 0x3504F4, 0x3FFFFE, 0x3FFFFF, 0x400000,
                    0x400001, 0x400002, 0x7FFFFE, 0x7FFFFF], np.uint32)
    grid = (ex[:, None] | man[None, :]).ravel()
    rng = np.random.default_rng(11)
    rand = rng.integers(0, 1 << 32, 1 << 20, dtype=np.uint64).astype(np.uint32)
    u = np.concatenate([sub, grid, rand])
    return np.concatenate([u, u | np.uint32(0x80000000)]).view(np.float32)


def test_e8m0_convert_matches_cpu():
    # x.astype(f8E8M0FNU): XLA's rule -- round up from 1.5 * 2^k, a
    # subnormal to 2^-127 or 2^-126, everything without a code to 0xFF --
    # read as the code (the device's bitcast) and as the transfer.  The old
    # rule rounded in log2 (from sqrt(2) * 2^k) and sent subnormals to 0xFF.
    x = _e8m0_f32_patterns()
    check_bits(lambda x: bc(x.astype(E8), jnp.uint8), x)
    check_bits(lambda x: x.astype(E8), x)
    check_bits(lambda x: x.astype(E8),
               np.arange(32, dtype=np.float32).reshape(4, 8))
    h = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    for half in (np.float16, ml_dtypes.bfloat16):
        check_bits(lambda x: bc(x.astype(E8), jnp.uint8), h.view(half))


def test_e8m0_values_computed_on_device_match_cpu():
    # ONE op on E8M0 values lands off the grid, on the rounding points and
    # past both ends; the device encode (the bitcast) and the host encode
    # (the transfer) both have to agree with XLA:CPU's.  One op, because
    # XLA:CPU rounds onto the grid after EVERY op, where metaljax leaves the
    # float8 family unrounded between ops (deliberate, notes/cpp-p11-
    # dtypes.md): `sqrt(x) + y` keeps sqrt's 2^(k/2) and rounds once
    # (measured over these pairs: 8 of 1024 codes differ, by one), and a
    # computed f8 read at a WIDER precision shows the unrounded value
    # outright -- e4m3fn `sqrt(x).astype(f32)` differs from CPU on 110 of
    # 256 codes, `(x * y).astype(f32)` on 162, e5m2 on 107 and 116
    # (~/.cache/metaljax-bench/logs/jax0120/narrowfloat-review2-sem/
    # probe_unrounded-5c348093.log; the same on the 0.11.9 binary).  The
    # largest known f8 value difference from CPU, older than this file, and
    # not the encode's.
    a = CODES.view(E8)
    pairs = [(a, a), (a, a[::-1]), (a, np.roll(a, 1)), (a, np.roll(a, 37))]
    fs = [lambda x, y: x + y, lambda x, y: x * y, lambda x, y: x - y,
          lambda x, y: x / y, lambda x, y: jnp.sqrt(x)]
    for x, y in pairs:
        for f in fs:
            check_bits(lambda x, y, f=f: bc(f(x, y), jnp.uint8), x, y)
            check_bits(f, x, y)


def test_e8m0_encode_on_device_like_the_transfer():
    # CONSISTENCY (Metal vs Metal): the device's E8M0 encode (kNarrowCodec
    # mode 1, arithmetic on the float32 bits) and the host transfer's
    # (`E8m0Code`) are two implementations of one rule; on values that never
    # met the grid -- dense mantissas on both sides of the rounding point --
    # they agree byte for byte.
    a = CODES.view(E8)
    for x, y in [(a, a), (a, np.roll(a, 37))]:
        for f in (lambda x, y: jnp.sqrt(x) + y, lambda x, y: jnp.exp(x),
                  lambda x, y: jnp.log(x), lambda x, y: jnp.sin(x) * y):
            (via_bitcast,) = run_metal(lambda x, y, f=f: bc(f(x, y),
                                                             jnp.uint8), x, y)
            (via_host,) = run_metal(f, x, y)
            np.testing.assert_array_equal(via_bitcast, via_host.view(np.uint8))


def test_e8m0_nan_constant_is_a_nan():
    # A constant of the type decodes through the table at lowering: E8M0's
    # 0xFF must stay a NaN there, which a bitcast cannot check (an infinity
    # would encode to 0xFF as well) but a compare and a widening can.  (A
    # guard, not a regression test: the APFloat decode it replaced got this
    # right too -- measured on the 0.11.9 binary.)
    c = CODES.view(E8)
    x = np.roll(np.append(np.ldexp(np.float32(1), np.arange(-127, 128)),
                          np.float32(np.nan)), 3)
    check_bits(lambda x: (jnp.isnan(jnp.asarray(c)),
                          jnp.asarray(c) > x.astype(E8),
                          jnp.asarray(c).astype(jnp.float32)), x)


@pytest.mark.xfail(strict=True, reason=(
    "known, older than the bitcast, the accepted NaN exception (Oleg, "
    "2026-11-03): the convert onto an f8 grid loses a NaN's PAYLOAD as well as its sign -- E8M0's "
    "NaN (0xFF) converted to f8E5M2 is 0x7E on Metal where XLA:CPU keeps "
    "0x7F"))
def test_f8_convert_keeps_a_nans_payload():
    check_bits(lambda u: bc(bc(u, E8).astype(ml_dtypes.float8_e5m2),
                            jnp.uint8), np.array([0xFF, 0x7F, 0x80], np.uint8))


# ------------------------------------------------------------ f4 and f6

# f32 values just past an f4E2M1FN rounding midpoint that float16 rounds
# ONTO the midpoint (-2.50016 is float16's -2.5, 1.25008 its 1.25, 0.7499
# its 0.75): rounded once they go away from the tie, through float16 twice
# they tie to even.
_F4_DOUBLE_ROUNDING = np.array([-2.5001597, 2.5001597, 1.2500799, -0.7499],
                               np.float32)


_F4_IN_A_SCAN = lambda xs: lax.scan(lambda c, x: (c, x.astype(F4)), 0.0,
                                     xs)[1]


def test_f32_to_f4_rounds_once():
    # The f32 -> f4E2M1FN convert rounds the f32 value once, as ml_dtypes
    # does (what an mxfp4 quantize's `x / scale` meets): at the top level
    # against XLA:CPU, and inside a scan against ml_dtypes -- a Metal-only
    # guard, since XLA:CPU's scan body is the one that differs (below).
    check_bits(lambda x: x.astype(F4), _F4_DOUBLE_ROUNDING,
               mask=np.uint8(0xF))
    xs = np.stack([_F4_DOUBLE_ROUNDING, -_F4_DOUBLE_ROUNDING])
    got = run_metal(_F4_IN_A_SCAN, xs)[0]
    np.testing.assert_array_equal(got.view(np.uint8) & 0xF,
                                  xs.astype(F4).view(np.uint8) & 0xF)


# (A strict xfail through jax 0.12.0.1: inside a loop body XLA:CPU converted
# f32 to f4E2M1FN through f16 and rounded twice.  XLA:CPU at the jax 0.12.1
# pin rounds once there too -- the test XPASSed on first contact -- so it is a
# plain test again.)
def test_f32_to_f4_in_a_scan_matches_cpu():
    # ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
    # cpu_f4_rounding-cpu.log
    check_bits(_F4_IN_A_SCAN, np.stack([_F4_DOUBLE_ROUNDING,
                                        -_F4_DOUBLE_ROUNDING]),
               mask=np.uint8(0xF))


def test_f4_same_width_bitcasts():
    x = C4.view(F4)
    check_bits(lambda a: a, x, mask=np.uint8(0xF))
    check_bits(lambda a: bc(a, jnp.int4).astype(jnp.int32), x)
    check_bits(lambda a: bc(a, jnp.uint4).astype(jnp.int32), x)
    check_bits(lambda a: bc(a, F4),
               np.arange(-8, 8, dtype=np.int8).astype(ml_dtypes.int4),
               mask=np.uint8(0xF))
    check_bits(lambda a: bc(bc(a, F4), jnp.uint4).astype(jnp.int32),
               C4.astype(ml_dtypes.uint4))


def test_f4_packs_two_per_byte():
    pairs = np.stack(np.meshgrid(C4, C4), -1).reshape(256, 2).view(F4)
    check_bits(lambda a: bc(a, jnp.uint8), pairs)
    check_bits(lambda a: bc(a, jnp.int8), pairs)
    check_bits(lambda a: bc(bc(a, ml_dtypes.float8_e5m2), jnp.uint8), pairs)
    check_bits(lambda a: bc(a, jnp.uint16), np.resize(C4, 64).reshape(16, 4)
               .view(F4))
    check_bits(lambda u: bc(u, F4), CODES, mask=np.uint8(0xF))
    check_bits(lambda u: bc(bc(u, F4), jnp.uint8), CODES)
    check_bits(lambda u: bc(u, F4), CODES.view(np.int8).reshape(4, 64),
               mask=np.uint8(0xF))


NIB = [ml_dtypes.int4, ml_dtypes.uint4, F4]
CRUMB = [ml_dtypes.int2, ml_dtypes.uint2]


@pytest.mark.parametrize("src", NIB, ids=_ids(NIB))
def test_nibbles_split_into_crumbs_and_join_back(src):
    # Two sub-byte widths: a 4-bit field becomes two 2-bit ones, lowest
    # first (f4 code 1 is the i2 pair [1, 0], code 2 is [-2, 0]), and two
    # crumbs join into one field -- every pair XLA:CPU compiles.
    x = C4.view(F4) if src is F4 else C4.astype(src)
    mask = np.uint8(0xF) if src is F4 else None
    for crumb in CRUMB:
        check_bits(lambda a, c=crumb: bc(a, c).astype(jnp.int32),
                   x.reshape(4, 4))
        check_bits(lambda a, c=crumb: bc(bc(a, c), src), x, mask=mask)
        pairs = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(
            16, 2).astype(np.uint8).astype(crumb)
        check_bits(lambda p: bc(p, src), pairs, mask=mask)


@pytest.mark.parametrize("dt", F6, ids=_ids(F6))
def test_f6_same_width_bitcasts(dt):
    x = C6.view(dt)
    check_bits(lambda a: a, x, mask=np.uint8(0x3F))
    for other in F6:
        check_bits(lambda a, o=other: bc(a, o), x, mask=np.uint8(0x3F))


# ------------------------------------------- inside loops and compiled bodies

@pytest.mark.parametrize("dt", [ml_dtypes.float8_e5m2,
                                ml_dtypes.float8_e8m0fnu,
                                ml_dtypes.float8_e4m3fnuz],
                         ids=["e5m2", "e8m0fnu", "e4m3fnuz"])
def test_bitcast_inside_a_counted_loop(dt):
    # The codec entries ride a scan / fori body like any other op: the body
    # walks each code to the next one through the integers, 300 times, so
    # every code passes through every NaN and boundary pattern on the way.
    def step(i, x):
        u = bc(x, jnp.uint8)
        return bc(u + jnp.uint8(1), dt)
    check_bits(lambda x: jax.lax.fori_loop(0, 300, step, x), CODES.view(dt))

    # The scanned-over xs hold no NaN code: XLA:CPU slices an f8 through a
    # wider float and canonicalizes the NaN, where Metal keeps the exact
    # byte -- the bitcast's semantics, but not something CPU can referee
    # (test_cpu_changes_moved_f8_nans pins that artifact).  The carry and
    # the ys still pass NaN codes (x ^ c makes them).
    def scan_body(c, x):
        y = bc(bc(x, jnp.uint8) ^ bc(c, jnp.uint8), dt)
        return y, bc(y, jnp.uint8)
    vals = CODES[~np.isnan(CODES.view(dt).astype(np.float32))]
    xs = np.stack([np.roll(vals, k) for k in range(5)]).view(dt)
    check_bits(lambda c, xs: jax.lax.scan(scan_body, c, xs),
               vals.view(dt), xs)


# ----------------------------------------------- the known differences, pinned
#
# metal_dtypes.h lists every known difference from XLA:CPU on these grids.
# The ones not pinned next to the test they belong with are pinned here: as
# a strict xfail against the CPU (so a fix on either side is an XPASS), and,
# where XLA:CPU has no answer at all, as a Metal-only guard of the
# documented behaviour.

E5 = ml_dtypes.float8_e5m2
# e5m2 NaNs of both signs and payloads, and numbers around them.
E5_MOVED = np.array([0x7D, 0xFD, 0x7E, 0xFF, 0x7F, 0x3C, 0x7C, 0xFC],
                    np.uint8)

# Programs that only MOVE an f8: a dynamic_slice of part of the array (at a
# run-time start, `i` = 1), a scan body reading its sliced xs, a select of a
# rank-0 NaN constant.
_MOVES = {
    "dynamic_slice": (
        lambda x, i: bc(lax.dynamic_slice(x, (i,), (7,)), jnp.uint8),
        lambda c: c[1:]),
    "scan_xs": (
        lambda x, i: lax.scan(lambda n, a: (n + jnp.uint8(1),
                                            bc(a, jnp.uint8) + n),
                              jnp.uint8(0), x.reshape(-1, 1))[1].ravel()
        - jnp.arange(8, dtype=jnp.uint8),
        lambda c: c),
    "select_rank0_constant": (
        lambda x, i: bc(jnp.where(jnp.arange(8) % 2 == 0,
                                  jnp.asarray(np.array(0x7D, np.uint8).view(
                                      E5)), x), jnp.uint8),
        lambda c: np.where(np.arange(8) % 2 == 0, np.uint8(0x7D), c)),
}


@pytest.mark.parametrize("form", list(_MOVES))
def test_moved_f8_nans_keep_their_byte(form):
    # Metal: a code that is only moved comes out as exactly its own byte.
    f, want = _MOVES[form]
    (got,) = run_metal(f, E5_MOVED.view(E5), np.int32(1))
    np.testing.assert_array_equal(got, want(E5_MOVED))


@pytest.mark.xfail(strict=True, reason=(
    "XLA:CPU artifact: it passes a moved f8 through a wider float and quiets "
    "or drops the sign of its NaN (e5m2 0x7D -> 0x7F out of a partial "
    "dynamic_slice, 0x7D -> 0x7E / 0xFF -> 0xFE in a scan body over xs, "
    "0x7D -> 0x7F from a rank-0 NaN constant); Metal keeps the byte"))
@pytest.mark.parametrize("form", list(_MOVES))
def test_cpu_changes_moved_f8_nans(form):
    check_bits(_MOVES[form][0], E5_MOVED.view(E5), np.int32(1))


# (A strict xfail through 0.12.0: a converted NaN stayed NaN in the f4
# storage.  Since the jax 0.12.1 pin the convert writes XLA:CPU's -0 for it
# (runtime/dtypes.cc quantize_emulated), because MX quantize's zero blocks now
# reach the convert as NaN quotients.)
def test_f4_nan_read_on_device_is_cpus_zero():
    x = np.array([np.nan, -np.nan, 1.0, 2.5], np.float32)
    check_bits(lambda x: x.astype(F4).astype(jnp.float32), x)


@pytest.mark.parametrize("dt", F6, ids=_ids(F6))
def test_f6_nan_convert_guard(dt):
    # METAL-ONLY GUARD: XLA:CPU does not compile an f6 convert on jax 0.12
    # (its fusion compiler fails, "Invalid bitcast i6 to i8";
    # ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round3/
    # cpu_artifacts-cpu.log), so nothing referees these.  What metal_dtypes.h
    # documents: a converted NaN is a NaN on the device, a zero once it is
    # transferred (ml_dtypes' rule makes a NaN a zero too).
    x = np.array([np.nan, -np.nan, 1.0, -0.5], np.float32)
    on_device, transferred = run_metal(
        lambda x: (x.astype(dt).astype(jnp.float32), x.astype(dt)), x)
    assert np.isnan(on_device[:2]).all()
    np.testing.assert_array_equal(on_device[2:], [1.0, -0.5])
    t = transferred.astype(np.float32)
    assert (t[:2] == 0).all(), t
    np.testing.assert_array_equal(t[2:], [1.0, -0.5])


_E8M0_READS = {
    "to_bf16": lambda x: x.astype(ml_dtypes.bfloat16),
    "compare_after_widening": lambda x: x.astype(jnp.float32) > 0,
    "sin": lambda x: bc(jnp.sin(x), jnp.uint8),
    "reciprocal": lambda x: bc(1 / x, jnp.uint8),
}


@pytest.mark.xfail(strict=True, reason=(
    "known, per element (Metal's flush-to-zero): E8M0 code 0 is 2^-127, an "
    "f32 subnormal -- exact in storage, a transfer and a bitcast, flushed "
    "by every device-side read as a number (bf16 0x0000 for CPU's 0x0040, "
    "`> 0` False, sin 0x00 for 0xFF, 1/x 0xFF for 0xFE)"))
@pytest.mark.parametrize("op", list(_E8M0_READS))
def test_e8m0_code0_reads_on_device(op):
    x = np.array([0, 1, 2, 127, 200], np.uint8).view(E8)
    check_bits(_E8M0_READS[op], x)


# --------------------------------------------- the programs that need them

@pytest.mark.parametrize("dt", F8, ids=_ids(F8))
def test_jnp_bit_exact_frexp_ldexp_flush(dt):
    # jax 0.12's bit-exact frexp / ldexp / _flush_subnormals bitcast the
    # float to its unsigned twin and back (upstream lax_numpy_test's
    # testFlushSubnormals3 / testFrexpBitExact3 / testLdexpBitExact3 run
    # them on float8_e5m2; the same programs on every 8-bit float here).
    from jax._src.numpy import ufuncs
    x = CODES.view(dt)
    check_bits(ufuncs._flush_subnormals, x)
    check_bits(jnp.frexp, x)
    xs, ns = np.meshgrid(x, np.array([-300, -15, -1, 0, 1, 15, 300],
                                     np.int32), indexing="ij")
    check_bits(jnp.ldexp, xs, ns)


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_scaled_dot_general_microscaling(mode, dtype):
    # jax.nn.scaled_dot_general's MX modes quantize to f8E4M3FN / f4E2M1FN
    # with f8E8M0FNU block scales, which jax builds by BITCASTING ui8
    # exponents.  (Blocks of zeros and subnormals, which take the
    # subnormal-divisor fold, are the next tests.)
    cfgs = [jax.nn.get_scaled_dot_general_config(mode) for _ in range(3)]
    rng = np.random.default_rng(3)
    # Every dim a multiple of the 32-block: the gradient re-quantizes along
    # the non-contracting dims too.
    a = rng.standard_normal((2, 32, 64)).astype(dtype)
    b = rng.standard_normal((2, 64, 64)).astype(dtype)
    a[1, 4:8] = (a[1, 4:8].astype(np.float32) * 1e-30).astype(dtype)
    dn = (([2], [2]), ([0], [0]))
    sdg = partial(jax.nn.scaled_dot_general, dimension_numbers=dn,
                  configs=cfgs, preferred_element_type=jnp.float32)
    from jax._src.cudnn.scaled_matmul_stablehlo import quantize
    # The quantized elements and the E8M0 scales: exactly CPU's bytes.
    check_bits(lambda a: quantize(a, cfgs[0]), a)
    # The dots (forward, and the gradient's own quantize-and-dot) sum in
    # each backend's own order.
    grad = jax.value_and_grad(lambda a, b: jnp.sum(sdg(a, b)), argnums=(0, 1))
    for f in (sdg, grad):
        got = run_metal(f, a, b)
        with jax.default_device(jax.devices("cpu")[0]):
            want = [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(a, b))]
        assert len(got) == len(want)
        for g, w in zip(got, want):
            np.testing.assert_allclose(g.astype(np.float32),
                                       w.astype(np.float32),
                                       rtol=1e-5, atol=1e-5)


# ------------------------------------- the subnormal divisor, and MX zeros

def _mx_operands(dtype):
    """MX operands with every block kind the quantizer meets: normal ones,
    all-zero (+0 and -0), all-subnormal, and tiny normals whose block scale
    underflows to E8M0's floor -- on both sides of the dot."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((2, 32, 64)).astype(np.float32)
    b = rng.standard_normal((2, 64, 64)).astype(np.float32)
    a[0, 3, :32] = 0.0
    a[1, 5, 32:] = -0.0
    a[1, 7, :32] = np.linspace(-1, 1, 32) * 1e-39            # subnormals
    a[0, 9, 32:] = np.linspace(-1, 1, 32) * 2.0 ** -122      # scale underflows
    a[1, 11:13] = np.maximum(a[1, 11:13], 0)                  # ReLU rows
    b[0, 10, :32] = 0.0
    b[1, :, 32:] = 0.0
    return a.astype(dtype), b.astype(dtype)


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_mx_quantize_zero_blocks_match_cpu(mode, dtype):
    # jax's quantize divides each 32-block by `where(s == 0, 2^-127, s)`; a
    # zero or subnormal block takes the 2^-127, which Metal flushes -- 0/0 =
    # NaN (an e4m3fn 0x7F, an f4 NaN on the device) where XLA:CPU, which
    # computes `x * (1/2^-127)` with the reciprocal folded at compile time,
    # gives 0.  The quantized bytes and the scales, exactly; then the same
    # bytes dequantized ON the device, where an f4 NaN would show.
    from jax._src.cudnn.scaled_matmul_stablehlo import quantize
    cfg = jax.nn.get_scaled_dot_general_config(mode)
    a, b = _mx_operands(dtype)
    for x in (a, b):
        check_bits(lambda x: quantize(x, cfg), x)
        check_bits(lambda x: (lambda q, s: q.astype(jnp.float32) * jnp.repeat(
            s.astype(jnp.float32), 32, -1))(*quantize(x, cfg)), x)


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_scaled_dot_general_zero_blocks(mode, dtype):
    # ...and through the dot: before the fold, a zero block made every output
    # of its row NaN (mxfp4 as much as mxfp8), and the gradient's own
    # re-quantization of zero cotangent blocks did the same.
    cfgs = [jax.nn.get_scaled_dot_general_config(mode) for _ in range(3)]
    a, b = _mx_operands(dtype)
    dn = (([2], [2]), ([0], [0]))
    sdg = partial(jax.nn.scaled_dot_general, dimension_numbers=dn,
                  configs=cfgs, preferred_element_type=jnp.float32)
    # A cotangent with zero blocks along both output dims, so the backward
    # quantizes zero blocks of its own.  An ARGUMENT: closed over as a
    # constant, XLA:CPU evaluates the cotangent's quantize at compile time
    # and gets NaN for every zero block (2112 of dA's 4096 elements, 2048 of
    # dB's 8192); its own run-time answer, and Metal's, is the finite one --
    # ~/.cache/metaljax-bench/logs/jax0120/narrowfloat-fix/cpu_grad_probe.log.
    w = np.random.default_rng(6).standard_normal((2, 32, 64)).astype(
        np.float32)
    w[0, 4, :32] = 0.0
    w[1, :, 32:] = 0.0
    grad = jax.value_and_grad(lambda a, b, w: jnp.sum(sdg(a, b) * w),
                              argnums=(0, 1))
    for f, args in ((sdg, (a, b)), (grad, (a, b, w))):
        got = run_metal(f, *args)
        with jax.default_device(jax.devices("cpu")[0]):
            want = [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]
        assert len(got) == len(want)
        for g, w in zip(got, want):
            g, w = g.astype(np.float32), w.astype(np.float32)
            # the same non-finite elements as XLA:CPU (`_close` says why)
            fin = np.isfinite(w)
            assert np.array_equal(np.isfinite(g), fin), (
                f"{int((np.isfinite(g) != fin).sum())} finite on one side")
            # ...and the same KIND of non-finite: NaN, +inf, -inf (round-2
            # review T5: a Metal inf where CPU has NaN used to pass)
            np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
            np.testing.assert_array_equal(np.isposinf(g), np.isposinf(w))
            np.testing.assert_array_equal(np.isneginf(g), np.isneginf(w))
            np.testing.assert_allclose(g[fin], w[fin], rtol=1e-5, atol=1e-4)


def test_divide_by_the_subnormal_constant_folds_like_cpu():
    # The fold's two forms, which are XLA:CPU's: `A / Const` becomes
    # `A * (1/Const)`, and on CPU `A / broadcast(B)` (B of one use) becomes
    # `A * broadcast(1/B)`, with LLVM folding `1 / select(p, C, y)` into
    # `select(p, 1/C, 1/y)` -- here through a broadcast of a broadcast
    # (`[:, None]`), a reshape and a transpose, and with C on either arm.
    C = np.float32(2.0 ** -127)
    x = np.array([0, -0.0, 1, -3, 2.0 ** -126, 1e-40, -1e-40, np.inf, -np.inf,
                  np.nan, 448, 3e38], np.float32)
    X = np.stack([x, x[::-1], x / 2, np.roll(x, 3)])
    z = np.array([0, 1, 0, 2.0 ** -20], np.float32)
    check_bits(lambda x: x / jnp.float32(C), x)
    check_bits(lambda x: x / jnp.full(x.shape, C), x)
    # an inexact reciprocal: XLA inverts the constant, rounded, all the same
    check_bits(lambda x: x / jnp.float32(3e-39), x)
    check_bits(lambda x, z: x / jnp.where(z == 0, jnp.float32(-5e-39), z)[
        :, None], X, z)
    check_bits(lambda x, z: x / jnp.where(z == 0, C, z)[:, None], X, z)
    check_bits(lambda x, z: x / jnp.where(z != 0, z, -C)[:, None], X, z)
    check_bits(lambda x, z: x / jnp.where(z == 0, C, z).reshape(4, 1), X, z)
    check_bits(lambda x, z: x.T / jnp.where(z == 0, C, z)[:, None].T,
               X, z)
    Z = np.stack([z, z[::-1]])
    check_bits(lambda x, z: x[None] / jnp.where(z == 0, C, z)[:, :, None],
               X, Z)
    # A jitted callee dividing by its ARGUMENT, the select made by the
    # caller: XLA inlines the call and folds; so does the walk.
    check_bits(lambda x, z: jax.jit(lambda x, d: x / d[:, None])(
        x, jnp.where(z == 0, C, z)), X, z)
    # A broadcast dividend XLA does NOT merge with the divisor's (other
    # dims), and a broadcast CONSTANT that it does: the sunk `0.5 / select`
    # still folds in LLVM (review-3 B6d / B6h; ~/.cache/metaljax-bench/logs/
    # jax0120/narrowfloat/round4/cpu_hlo_b6-cpu.log).
    check_bits(lambda x, z: jnp.broadcast_to(x[0][None, :], (4, 12)) /
               jnp.where(z == 0, C, z)[:, None], X, z)
    check_bits(lambda z: jnp.float32(0.5) / jnp.broadcast_to(
        jnp.where(z == 0, C, z)[:, None], (4, 12)), z)
    # A select of two constants, both subnormal: LLVM folds both arms'
    # reciprocals (review-3 H2; 6af424e0 divided by the second one at run
    # time, inf on 3 rows of 4) -- also under a rank-0 predicate (review-4
    # P9; 0946b827 divided by the flushed 1.5 * 2^-127, 64 of 64 differ).
    check_bits(lambda x, z: x / jnp.where(z == 0, C, jnp.float32(-5e-39))[
        :, None], X, z)
    C2 = np.float32(1.5 * 2.0 ** -127)
    for p in (np.bool_(False), np.bool_(True)):
        check_bits(lambda x, p: x / lax.select(
            p, jnp.full((4,), C), jnp.full((4,), C2))[:, None], X, p)
    # C behind ops XLA's constant folder evaluates: a negate (the natural
    # spelling of a negative guard), a slice of a splat (review-4 P21, P24,
    # P20; 0946b827 divided by the flushed constant: inf / NaN).
    check_bits(lambda x: x / -jnp.float32(C), x)
    check_bits(lambda x, z: x / jnp.where(z == 0, -jnp.float32(C), z)[
        :, None], X, z)
    check_bits(lambda x: x / jnp.full((4, 12), C)[:, :1], X)


def test_divide_by_the_subnormal_constant_value_and_grad():
    # value_and_grad of `sum(x / s[:, None])`: jax broadcasts the divisor
    # once for the forward divide and again, identically, for the VJP's
    # `1 / s`.  The select then has two readers as jax emitted it, one after
    # XLA's CSE -- and XLA:CPU folds both divides (~/.cache/metaljax-bench/
    # logs/jax0120/narrowfloat/round3/ir_a12-cpu.log).  Inputs that keep
    # every product finite and every sum exact, so the forward sum compares
    # by its bits too.  (Before the CSE rule: the gradient was inf where
    # CPU has 2^127.)
    C = np.float32(2.0 ** -127)
    X = (np.arange(64, dtype=np.float32).reshape(4, 16) % 7 - 3) * 2.0 ** -20
    z = np.array([0, 2, 0, 0.5], np.float32)
    d = lambda z: jnp.where(z == 0, C, z)
    check_bits(jax.value_and_grad(
        lambda x, z: jnp.sum(x / d(z)[:, None])), X, z)
    # ...and a VJP seed XLA constant-folds but that is not a literal: the
    # cotangent of jnp.mean is broadcast(1.0 / n), of `sum(..) / 4` a
    # product.  XLA sinks that broadcast with the divisor's, and LLVM folds
    # `c / select` -- CPU's 2^121 where 0946b827 (whose rule wanted a
    # literal constant) gave inf on 16 of 64 (review-4 B1e / B1f / B1h /
    # B1i, ~/.cache/metaljax-bench/logs/jax0120/
    # narrowfloat-review4-regression/ab-0946b827.log).
    check_bits(jax.value_and_grad(
        lambda x, z: jnp.mean(x / d(z)[:, None])), X, z)
    check_bits(jax.grad(lambda x, z: jnp.sum(x / d(z)[:, None]) / 4.0), X, z)
    check_bits(lambda z: jnp.broadcast_to(lax.mul(
        jnp.float32(0.5), lax.full((), 0.5, jnp.float32)), (4, 16)) /
        jnp.broadcast_to(d(z)[:, None], (4, 16)), z)


def test_divide_by_a_subnormal_xla_cpu_does_not_fold():
    # ...and the forms XLA:CPU leaves a RUN-TIME divide, which flushes there
    # too: no broadcast, the dividend not a constant (LLVM folds a constant
    # `c / select` -- a known difference, metal_lowering.cc
    # `LowerDivideFold`); a select with a second use; a broadcast that only
    # adds a unit dim (XLA rewrites it as a reshape, so its broadcast rule
    # never sees it); a divisor behind an optimization_barrier, whole or in
    # the select's arm (XLA cannot see through one).  Plus a subnormal whose
    # reciprocal overflows, where the CPU's x * inf is Metal's x / 0.  Metal
    # gives the CPU's NaN / inf / numbers bit for bit, unfolded.  (z's
    # nonzero values are powers of two: CPU's x * (1/z) is then x / z
    # exactly, so the rows the select does not touch compare by bits too.)
    C = np.float32(2.0 ** -127)
    x = np.array([0, -0.0, 1, -3], np.float32)
    X = np.stack([x, x[::-1], x * 2, np.roll(x, 1)])
    z = np.array([0, 1, 0, 2.0 ** -20], np.float32)
    check_bits(lambda x, z: x / jnp.where(z == 0, C, z), x, z)
    check_bits(lambda x, z: (lambda d: (x / d[:, None], d))(
        jnp.where(z == 0, C, z)), X, z)
    check_bits(lambda x: x / jnp.float32(1e-45), x)
    check_bits(lambda x: x / jnp.float32(-1e-45), x)
    check_bits(lambda x, z: x / jnp.where(z == 0, C, z)[:, None],
               X[:, :1], z)
    check_bits(lambda x: x / lax.optimization_barrier(jnp.float32(C)), x)
    check_bits(lambda x, z: x / jnp.where(
        z == 0, lax.optimization_barrier(jnp.float32(C)), z)[:, None], X, z)
    # The select read again inside a cond branch: XLA's CSE merges
    # identical readers within ONE computation, so the branch's is a second
    # use and the top-level divide stays a run-time one.  (6af424e0 folded
    # it: 16 of 64 differ.)
    for branch in (lambda x, d: (x * 2) / d[:, None],
                   lambda x, d: jnp.broadcast_to(d[:, None] + 1.0, x.shape)):
        check_bits(lambda x, z, p, branch=branch: (lambda d: (
            x / d[:, None], lax.cond(p, lambda: branch(x, d),
                                     lambda: x)))(jnp.where(z == 0, C, z)),
                   X, z, np.bool_(True))
    # A broadcast dividend XLA merges with the divisor's broadcast (the same
    # broadcast, or a broadcast non-constant scalar): it sinks both past the
    # divide, which is then a run-time `a / select` (review-3 B6, B6b,
    # B6i; ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
    # cpu_hlo_b6-cpu.log).  (6af424e0 folded them.)
    check_bits(lambda x, z: jnp.broadcast_to(x[:, :1], (4, 4)) /
               jnp.broadcast_to(jnp.where(z == 0, C, z)[:, None], (4, 4)),
               X, z)
    check_bits(lambda x, z: jnp.broadcast_to(x[:, 0][:, None], (4, 4)) /
               jnp.where(z == 0, C, z)[:, None], X, z)
    check_bits(lambda x, z: x[0, 2] / jnp.broadcast_to(
        jnp.where(z == 0, C, z)[:, None], (4, 4)), X, z)
    # ...also when the dividend's broadcast is made outside a branch taken
    # at compile time: XLA inlines the branch first, so the two meet in one
    # computation (round-4b probe P2c / P2s: CPU's inf, which a merge that
    # stopped at every region boundary turned into Metal's finite answer).
    a = np.array([0.5, -1.0, 0.75, 2.0], np.float32)
    bc4 = lambda v: jnp.broadcast_to(v[:, None], (4, 4))
    check_bits(lambda a, z: (lambda xb: lax.cond(
        True, lambda xb, z: xb / bc4(jnp.where(z == 0, C, z)),
        lambda xb, z: xb, xb, z))(bc4(a)), a, z)
    check_bits(lambda a, z: (lambda xb: lax.switch(
        1, [lambda xb, z: xb,
            lambda xb, z: xb / bc4(jnp.where(z == 0, C, z))], xb, z))(bc4(a)),
        a, z)


# (_P7P8 was a strict xfail through 0.12.0, a Metal-favoured fold.  The
# broadcast fold is off since the pin: Metal divides at run time as CPU does.)


def _dividends_xla_turns_into_broadcasts():
    C = np.float32(2.0 ** -127)
    a = np.array([0.5, -1.0, 0.75, 2.0], np.float32)
    z = np.array([0, 2.0, 0, 4.0], np.float32)
    bc = lambda v: jnp.broadcast_to(v[:, None], (4, 16))
    d = lambda z: jnp.where(z == 0, C, z)
    return {
        # review-4 P7 (w nonzero: inf rather than a NaN, whose sign falls
        # under the accepted NaN exception)
        "reshape_of_a_broadcast_scalar": (lambda w, z: jnp.broadcast_to(
            w, (64,)).reshape(4, 16) / bc(d(z)), (np.float32(0.75), z)),
        # review-4 P8
        "transpose_of_a_broadcast": (lambda a, z: jnp.broadcast_to(
            a[None, :], (16, 4)).T / bc(d(z)), (a, z)),
    }


@pytest.mark.parametrize("form", list(_dividends_xla_turns_into_broadcasts()))
def test_a_dividend_xla_turns_into_a_broadcast(form):
    # XLA:CPU's side is held outside the xfail (pytest.fail is no
    # AssertionError): its run-time divide, inf on the zero rows.
    f, args = _dividends_xla_turns_into_broadcasts()[form]
    with jax.default_device(jax.devices("cpu")[0]):
        cpu = np.asarray(jax.jit(f)(*args))
    if not (np.isinf(cpu).sum() == 32 and not np.isnan(cpu).any()):
        pytest.fail(f"XLA:CPU changed: {cpu}")
    check_bits(f, *args)


def _constant_dividends():
    # Compile-time-constant dividends that are NOT a broadcast at the divide
    # (round-2 review N1): XLA:CPU 0.12.1 folds `c / select(p, C, y)` for
    # them (finite), as Metal 0.12.0 did; the port's first narrowed rule
    # looked only through a broadcast chain and divided them literally (64
    # of 128 inf).
    C = np.float32(2.0 ** -127)
    rng = np.random.default_rng(0)
    z = np.abs(rng.standard_normal(4)).astype(np.float32)
    z[0] = 0
    z[3] = 0
    W = lambda z: jnp.where(z == 0, C, z)  # noqa: E731
    SPL = np.full((4, 32), 0.5, np.float32)   # 512 B: stays an inlined splat
    return {
        "splat_constant": (lambda z: SPL / W(z)[:, None], (z,)),
        "reshape_of_a_broadcast_constant": (
            lambda z: jnp.reshape(jnp.full((128,), 0.5), (4, 32)) /
            W(z)[:, None], (z,)),
        "transpose_of_a_broadcast_constant": (
            lambda z: jnp.full((32, 4), 0.5).T / W(z)[:, None], (z,)),
    }


@pytest.mark.parametrize("form", list(_constant_dividends()))
def test_a_constant_dividend_that_is_not_a_broadcast_folds(form):
    f, args = _constant_dividends()[form]
    with jax.default_device(jax.devices("cpu")[0]):
        cpu = np.asarray(jax.jit(f)(*args))
    if not np.isfinite(cpu).all():
        pytest.fail(f"XLA:CPU changed: {int((~np.isfinite(cpu)).sum())} "
                    "non-finite")
    check_bits(f, *args)


# (A strict xfail through jax 0.12.0.1: XLA:CPU's generated code divided by
# the barriered 2^-127 exactly where Metal flushes it.  jaxlib 0.12.1's CPU
# flushes it too -- inf / NaN on both sides, the test XPASSed on first
# contact -- so it is a plain test again.)
def test_barriered_subnormal_divisor_in_a_loop():
    x = np.array([0, -0.0, 0.5, -0.25], np.float32)
    check_bits(lambda xs: (lambda c0: lax.scan(
        lambda c, x: (c, x / c0), 0.0, xs)[1])(
            lax.optimization_barrier(jnp.float32(2.0 ** -127))),
        np.stack([x, x * 2]))


# ------------------------------------ the fold under control flow, and MX

C127 = np.float32(2.0 ** -127)


def _fold_region_forms():
    """`x / where(z == 0, 2^-127, z)` (and `x / 2^-127`) inside every region
    form: XLA's parse hoists the constant OUT of the region, so in the body
    it is a capture -- or, closed over as an array, a loop-invariant carry --
    and the fold has to follow it there.  Each form, the program and its
    arguments."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((4, 16)).astype(np.float32) * 10
    X[0, :3] = [0, -0.0, np.inf]
    z = np.array([0, 3.0, 0.1, 7.0], np.float32)
    zr = rng.standard_normal(4).astype(np.float32)
    zr[1] = 0
    Xs, Zs = np.stack([X, X * 2]), np.stack([z, zr])
    d = lambda z: jnp.where(z == 0, C127, z)[:, None]
    full = jnp.full((4,), C127)
    small = (np.arange(64, dtype=np.float32).reshape(4, 16) % 7 - 3) / 8
    return {
        "scan": (lambda xs, zs: lax.scan(
            lambda c, xz: (c, xz[0] / d(xz[1])), 0.0, (xs, zs))[1], (Xs, Zs)),
        # a counted while over elementwise ops: msl_scan's kind of loop,
        # which keeps it off the kernel for the fold's sake
        "while_loop": (lambda x, z: lax.while_loop(
            lambda c: c[0] < 2,
            lambda c: (c[0] + 1, c[1] + x / d(z)), (0, jnp.zeros_like(x)))[1],
            (small, z)),
        "cond": (lambda x, z, p: lax.cond(
            p, lambda x: x / d(z), lambda x: x, x), (X, z, np.bool_(True))),
        "switch": (lambda x, z, i: lax.switch(
            i, [lambda x: x, lambda x: x / d(z), lambda x: -x], x),
            (X, z, np.int32(1))),
        "scan_const": (lambda xs: lax.scan(
            lambda c, x: (c, x / jnp.float32(C127)), 0.0, xs)[1], (Xs,)),
        # closed over as an ARRAY: a scan const, i.e. an invariant carry
        "scan_invariant_carry": (lambda xs: lax.scan(
            lambda c, x: (c, x / full[:, None]), 0.0, xs)[1], (Xs,)),
        "scan_in_cond_in_callee": (jax.jit(lambda xs, zs, p: lax.cond(
            p, lambda: lax.scan(lambda c, xz: (c, xz[0] / d(xz[1])), 0.0,
                                (xs, zs))[1], lambda: xs)),
            (Xs, Zs, np.bool_(True))),
    }


_REGION_FORMS = list(_fold_region_forms())


@pytest.mark.parametrize("form", _REGION_FORMS)
def test_divide_by_the_subnormal_constant_folds_in_regions(form):
    # Fails on the round-2 binary (5c348093): the fold only saw the top
    # frame, and these divided by the flushed 2^-127 (inf / NaN where CPU
    # is finite; the while_loop form ran as an msl_scan kernel).
    f, args = _fold_region_forms()[form]
    check_bits(f, *args)


def _outside_dividend_forms():
    """A broadcast DIVIDEND made outside the region that divides (closed
    over, or an invariant carry), the divisor a broadcast of a select made
    in the region: XLA's broadcast sinking works within one computation,
    where the dividend is a parameter, so it does not merge the two and
    XLA:CPU folds (review-4 P1-P3; 0946b827 took them for the merged B6
    form and divided at run time: inf / NaN on 32-128 of 64-192, where
    6af424e0 was bit-equal).  (program, arguments)"""
    rng = np.random.default_rng(11)
    a = rng.uniform(-1, 1, 4).astype(np.float32)
    a[2] = 0.0
    zs = np.array([[0, 2.0, 0, 4.0], [1.0, 0, 0.5, 0], [0, 0, 0, 0]],
                  np.float32)
    d = lambda z: jnp.where(z == 0, C127, z)
    bc = lambda v: jnp.broadcast_to(v[:, None], (4, 16))
    p = np.bool_(True)
    return {
        "scan_closed_over": (lambda a, zs: (lambda xb: lax.scan(
            lambda c, z: (c, xb / bc(d(z))), 0.0, zs)[1])(bc(a)), (a, zs)),
        "scan_implicit_broadcast": (lambda a, zs: (lambda xb: lax.scan(
            lambda c, z: (c, xb / d(z)[:, None]), 0.0, zs)[1])(bc(a)),
            (a, zs)),
        "scan_invariant_carry": (lambda a, zs: lax.scan(
            lambda c, z: (c, c / bc(d(z))), bc(a), zs)[1], (a, zs)),
        "fori_loop": (lambda a, z: (lambda xb: lax.fori_loop(
            0, 2, lambda i, acc: acc + xb / bc(d(z * i)),
            jnp.zeros((4, 16))))(bc(a)), (a, zs[0])),
        "cond": (lambda a, z, p: (lambda xb: lax.cond(
            p, lambda xb, z: xb / bc(d(z)), lambda xb, z: xb, xb, z))(bc(a)),
            (a, zs[0], p)),
        "scan_scalar": (lambda w, zs: (lambda wb: lax.scan(
            lambda c, z: (c, wb / bc(d(z))), 0.0, zs)[1])(
                jnp.broadcast_to(w, (4, 16))), (np.float32(0.75), zs)),
        "scan_scalar_zero": (lambda w, zs: (lambda wb: lax.scan(
            lambda c, z: (c, wb / bc(d(z))), 0.0, zs)[1])(
                jnp.broadcast_to(w, (4, 16))), (np.float32(0.0), zs)),
    }


@pytest.mark.parametrize("form", list(_outside_dividend_forms()))
def test_a_broadcast_dividend_from_outside_the_region_folds(form):
    # (Through 0.12.0 XLA:CPU folded these, finite, and so did Metal.  Since
    # the pin CPU divides at run time and Metal's plain divide matches it.)
    f, args = _outside_dividend_forms()[form]
    check_bits(f, *args)


def _declined(f, *args):
    with pytest.raises(Exception) as exc:
        run_metal(f, *args)
    return str(exc.value)


def _cpu_jit(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return jax.jit(f)(*args)


_OUT_OF_REACH = ("a select of a subnormal constant made outside the region "
                 "that divides by it")


_FINITE = lambda outs: all(np.isfinite(o).all() for o in outs)
_NOT_FINITE = lambda outs: not _FINITE(outs)


def _out_of_reach_forms():
    """The fold's shape with the select made OUTSIDE the region that
    divides by it: (program, arguments, whether XLA:CPU folds it, and what
    CPU's outputs show for that)."""
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (4, 16)).astype(np.float32)   # x * 2^127 finite
    X[0, :2] = [0, -0.0]
    z = np.array([0, 2.0, 0.5, 4.0], np.float32)
    d = lambda z: jnp.where(z == 0, C127, z)
    p = np.bool_(True)
    return {
        # Out of a loop BODY -- a capture, or a scan const (an invariant
        # carry): XLA:CPU rewrites x / broadcast(B) as x * broadcast(1/B)
        # and hoists the invariant 1/B out, next to the select, which LLVM
        # folds.
        "scan": (lambda xs, z: (lambda d: lax.scan(
            lambda c, x: (c, x / d[:, None]), 0.0, xs)[1])(d(z)),
            (np.stack([X, X * 2]), z), True, _FINITE),
        "while_loop": (lambda x, z: (lambda d: lax.while_loop(
            lambda c: c[0] < 2, lambda c: (c[0] + 1, c[1] + x / d[:, None]),
            (0, jnp.zeros_like(x))))(d(z))[1], (X / 4, z), True, _FINITE),
        # Into a branch taken at compile time (a Python bool / int): XLA's
        # ConditionalSimplifier inlines it, and folds (review-3 D1, D2).
        "cond_constant": (lambda x, z: (lambda d: lax.cond(
            True, lambda x: x / d[:, None], lambda x: x, x))(d(z)),
            (X, z), True, _FINITE),
        "switch_constant": (lambda x, z: (lambda d: lax.switch(
            1, [lambda x: x, lambda x: x / d[:, None]], x))(d(z)),
            (X, z), True, _FINITE),
        # ...also when the predicate / index is computed, by ops XLA's
        # constant folder evaluates (an abs, an argmax: a reduce) --
        # review-4 P10 / P10b, which 0946b827 ran to inf / NaN.
        "cond_computed_constant": (lambda x, z: (lambda d: lax.cond(
            jnp.abs(jnp.int32(-1)) > 0, lambda x: x / d[:, None],
            lambda x: x, x))(d(z)), (X, z), True, _FINITE),
        "switch_argmax": (lambda x, z: (lambda d: lax.switch(
            jnp.argmax(jnp.array([0, 5, 1])),
            [lambda x: x, lambda x: x / d[:, None], lambda x: x], x))(d(z)),
            (X, z), True, _FINITE),
        # The divisor an in-body broadcast of a closed-over BROADCAST of the
        # select: XLA's broadcast merge stops at the loop parameter, so the
        # in-body broadcast of `a` it is divided into does not sink with it
        # and 1/B is hoisted to the select (review-4 P1k: 6af424e0 declined;
        # 0946b827 merged across the loop boundary and ran to inf / NaN).
        "scan_inner_broadcast": (lambda a, z: (lambda sb: lax.scan(
            lambda c, _: (c, jnp.broadcast_to(a[None, :, None], (2, 4, 16)) /
                          jnp.broadcast_to(sb, (2, 4, 16))), 0.0, None,
            length=3)[1])(jnp.broadcast_to(d(z)[:, None], (4, 16))),
            (X[:, 3].copy(), z), True, _FINITE),
        # Into a cond branch on a run-time predicate nothing moves on CPU
        # either: its run-time divide by its own flushed constant gives
        # inf / NaN, and the plain divide here gives the same bits.
        "cond": (lambda x, z, p: (lambda d: lax.cond(
            p, lambda x: x / d[:, None], lambda x: x, x))(d(z)), (X, z, p),
            False, _NOT_FINITE),
        # ...also with a loop inside the branch: 1/B hoists out of the loop
        # and stops at the branch (review-3 D6, which 6af424e0 declined).
        "loop_in_cond": (lambda x, z, p: (lambda d: lax.cond(
            p, lambda: lax.fori_loop(0, 2, lambda i, a: a + x / d[:, None],
                                     jnp.zeros_like(x)), lambda: x))(d(z)),
            (X, z, p), False, _NOT_FINITE),
        # ...and a divide in a while loop's COND region, which XLA's loop
        # invariant code motion never touches (6af424e0 declined it): the
        # loop would run once if the divide were finite; on CPU it is not.
        "while_cond": (lambda x, z: (lambda d: lax.while_loop(
            lambda c: (c[0] < 1) & jnp.isfinite(jnp.sum(x / d[:, None])),
            lambda c: (c[0] + 1, c[1] + 1.0), (0, jnp.float32(0))))(d(z)),
            (X, z), False, lambda outs: int(outs[0]) == 0),
    }


@pytest.mark.parametrize("form", list(_out_of_reach_forms()))
def test_divide_by_a_subnormal_select_out_of_reach(form):
    # The fold needs the select's own operands and cannot reach them.  Where
    # XLA:CPU folds anyway (finite, asserted), a plain divide by the flushed
    # 2^-127 would be NaN / inf: a decline, never the NaN (5c348093 ran the
    # loop forms to NaN; 6af424e0 ran the constant-predicate ones to NaN and
    # declined loop_in_cond and while_cond, which XLA:CPU does not fold).
    # Elsewhere the plain divide is CPU's own, bit for bit.
    # Since the jax 0.12.1 pin XLA:CPU no longer brings 1/B to a select out
    # of reach (the rewrite needs fast math): it divides at run time by the
    # flushed constant, NaN / inf, and the plain divide here is the same --
    # the decline that guarded the folding forms is off
    # (METALJAX_SUBNORMAL_DIV_DECLINE=1 restores it).
    f, args, _, _ = _out_of_reach_forms()[form]
    check_bits(f, *args)


def _mx_stack(dtype):
    """Three MX operands stacked for a loop, with zero (+0, -0) and
    subnormal blocks in different layers."""
    rng = np.random.default_rng(42)
    L = rng.standard_normal((3, 2, 32, 64)).astype(np.float32)
    L[0, 0, 3, :32] = 0
    L[1, 1, 5, 32:] = -0.0
    L[2, 0, 7, :32] = np.linspace(-1, 1, 32) * 1e-39
    return L.astype(dtype)


def _mx_region_forms(q):
    """quantize `q` (codes, scales) inside each control-flow form jax has."""
    def stacked(xs, f):
        out = jax.eval_shape(q, xs[0])
        init = jax.tree.map(lambda s: jnp.zeros((xs.shape[0],) + s.shape,
                                                s.dtype), out)
        return f(init)

    def fori(xs):
        return stacked(xs, lambda init: lax.fori_loop(
            0, xs.shape[0], lambda i, acc: jax.tree.map(
                lambda a, v: a.at[i].set(v), acc, q(xs[i])), init))

    def while_loop(xs):
        def body(c):
            i, acc = c
            return i + 1, jax.tree.map(lambda a, v: a.at[i].set(v), acc,
                                       q(xs[i]))
        return stacked(xs, lambda init: lax.while_loop(
            lambda c: c[0] < xs.shape[0], body, (0, init))[1])

    return {
        "scan": lambda xs, p, i: lax.scan(lambda c, a: (c, q(a)), 0.0, xs)[1],
        "map": lambda xs, p, i: lax.map(q, xs),
        "fori_loop": lambda xs, p, i: fori(xs),
        "while_loop": lambda xs, p, i: while_loop(xs),
        "cond_true": lambda xs, p, i: lax.cond(
            p, lambda a: q(a), lambda a: q(a * 2), xs[0]),
        "cond_false": lambda xs, p, i: lax.cond(
            ~p, lambda a: q(a * 2), lambda a: q(a), xs[0]),
        "switch": lambda xs, p, i: lax.switch(
            i, [lambda a: q(a * 2), lambda a: q(a), lambda a: q(-a)], xs[0]),
        "map_in_cond": lambda xs, p, i: lax.cond(
            p, lambda xs: lax.map(q, xs), lambda xs: lax.map(
                lambda a: q(a * 2), xs), xs),
    }


_MX_FORMS = list(_mx_region_forms(lambda a: a))


@pytest.mark.parametrize("form", _MX_FORMS)
@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_mx_quantize_zero_blocks_in_control_flow(form, mode, dtype):
    # The MX quantize of zero, -0 and subnormal blocks, inside every region
    # form: the codes and the E8M0 scales, exactly CPU's bytes.  Fails on
    # 5c348093 (e4m3fn 0x7F, f4 0x8 where CPU has 0x00 -- the fold did not
    # reach into regions), declined on the 0.11.9 release.
    from jax._src.cudnn.scaled_matmul_stablehlo import quantize
    cfg = jax.nn.get_scaled_dot_general_config(mode)
    f = _mx_region_forms(lambda a: quantize(a, cfg))[form]
    check_bits(f, _mx_stack(dtype), np.bool_(True), np.int32(1))


def _close(got, want, half):
    """Finite, and CPU's values: to f32 accumulation order, or, where the
    program computes in bf16 (`half`), to a bf16 rounding or two -- XLA:CPU
    also drops bf16 round trips its simplifier proves redundant (excess
    precision), which moves an f32 sum of bf16 values by a few 1e-4."""
    assert len(got) == len(want)
    for g, w in zip(got, want):
        g, w = np.asarray(g).astype(np.float32), np.asarray(w).astype(
            np.float32)
        # Since the jax 0.12.1 pin XLA:CPU divides an MX zero block by its
        # flushed 2^-127 at run time (NaN / inf; the A / broadcast(B) rewrite
        # needs fast math), and so does Metal: the non-finite elements must
        # be the same ones, the rest CPU's values.
        fin = np.isfinite(w)
        assert np.array_equal(np.isfinite(g), fin), (
            f"{int((np.isfinite(g) != fin).sum())} elements finite on one "
            "side only")
        np.testing.assert_allclose(g[fin], w[fin], rtol=1e-2 if half else 1e-5,
                                   atol=1e-2 if half else 1e-4)
        np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
        np.testing.assert_array_equal(np.isposinf(g), np.isposinf(w))
        np.testing.assert_array_equal(np.isneginf(g), np.isneginf(w))


def _cpu(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_scaled_dot_general_zero_blocks_in_control_flow(mode, dtype):
    # scaled_dot_general with zero blocks inside a scan over layers, a carry
    # through a scan, a cond, and the gradient of one inside lax.map: finite,
    # and CPU's values.  (5c348093: whole rows NaN.)
    cfgs = [jax.nn.get_scaled_dot_general_config(mode)] * 3
    out_dt = jnp.float32 if dtype == np.float32 else jnp.bfloat16
    dn = (([2], [2]), ([0], [0]))
    sdg = partial(jax.nn.scaled_dot_general, dimension_numbers=dn,
                  configs=cfgs, preferred_element_type=out_dt)
    L = _mx_stack(dtype)
    W = np.random.default_rng(7).standard_normal((2, 64, 64)).astype(
        np.float32)
    W[0, 10, :32] = 0
    W = W.astype(dtype)
    progs = [
        (lambda xs, w: lax.scan(lambda c, a: (c, sdg(a, w)), 0.0, xs)[1],
         (L, W)),
        (lambda x, w: lax.scan(lambda h, _: (
            (jax.nn.relu(sdg(h, w)) * 0.01).astype(h.dtype), None), x, None,
            length=3)[0], (L[0], W)),
        (lambda x, w, p: lax.cond(p, lambda: sdg(x, w), lambda: sdg(x, -w)),
         (L[0], W, np.bool_(True))),
        (jax.grad(lambda xs, w: jnp.sum(lax.map(
            lambda a: sdg(a, w), xs).astype(jnp.float32)), argnums=(0, 1)),
         (L, W)),
    ]
    for f, args in progs:
        _close(run_metal(f, *args), _cpu(f, *args), dtype != np.float32)


def _scan_over_layers(mode, dtype):
    """Training through a scan over layers, zero blocks in the activations
    and in one layer's weight: value_and_grad of the scanned program and of
    the same layers unrolled (a Python loop), and their arguments."""
    cfgs = [jax.nn.get_scaled_dot_general_config(mode)] * 3
    out_dt = jnp.float32 if dtype == np.float32 else jnp.bfloat16
    dn = (([2], [2]), ([0], [0]))
    sdg = partial(jax.nn.scaled_dot_general, dimension_numbers=dn,
                  configs=cfgs, preferred_element_type=out_dt)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 32, 64)).astype(np.float32)
    x[0, 3, :32] = 0
    ws = rng.standard_normal((3, 2, 64, 64)).astype(np.float32)
    ws[1, 0, 3, :32] = 0
    x, ws = x.astype(dtype), ws.astype(dtype)
    step = lambda h, w: (jax.nn.relu(sdg(h, w)) * 0.1).astype(h.dtype)

    def scanned(x, ws):
        h, _ = lax.scan(lambda h, w: (step(h, w), None), x, ws)
        return jnp.sum(h.astype(jnp.float32) ** 2)

    def unrolled(x, ws):
        h = x
        for k in range(ws.shape[0]):
            h = step(h, ws[k])
        return jnp.sum(h.astype(jnp.float32) ** 2)

    vg = lambda f: jax.value_and_grad(f, argnums=(0, 1))
    return vg(scanned), vg(unrolled), (x, ws)


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_scaled_dot_general_scan_over_layers_value_and_grad(mode, dtype):
    # The loss and both gradients, finite.  The reference is XLA:CPU running
    # the SAME layers unrolled, which Metal's scan equals; XLA:CPU's own
    # scan is NaN for mxfp8 (loss NaN, dW NaN on 8192 of 24576:
    # ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
    # cpu_scan_layers-cpu.log).  Not a CPU artifact: jax's value_and_grad
    # hoists quantize's broadcast 2^-127 out of the forward scan as a loop-
    # invariant carry, XLA:CPU does not sink a broadcast of a constant into a
    # loop body (WhileLoopConstantSinking runs with
    # sink_broadcast_of_constants=false there), so its body divides at run
    # time by its flushed 2^-127; metaljax's fold looks through the carry
    # (metal_lowering.cc `LowerDivideFold`) and is finite.  The deviation
    # from CPU's scan is pinned below as a strict xfail.  In bf16 the f32
    # loss is within 5e-4 of CPU's (excess precision;
    # ~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round3/
    # bf16_layers-7448a976.log).  (5c348093: loss NaN, every gradient NaN.)
    scanned, unrolled, args = _scan_over_layers(mode, dtype)
    _close(run_metal(scanned, *args), _cpu(unrolled, *args),
           dtype != np.float32)




# (_SCAN_SINKING was a strict xfail on mxfp8 through 0.12.0: the fold made
# Metal's scan finite where CPU's was NaN.  The broadcast fold is off since
# the jax 0.12.1 pin, so Metal's scan gives CPU's NaN: a plain test again.)
@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_scan_over_layers_value_and_grad_vs_cpus_own_scan(mode, dtype):
    # Metal's scan against XLA:CPU's OWN scan, NaNs compared as values: the
    # deviation above, pinned rather than routed around.  mxfp4 passes --
    # CPU's NaN quotients convert to f4 -0 there, so its scan is finite and
    # equals Metal's; mxfp8 is NaN on CPU only.  An XPASS means one side
    # changed: Metal reproduces CPU's NaN, or XLA:CPU sinks the broadcast.
    scanned, _, args = _scan_over_layers(mode, dtype)
    got, want = run_metal(scanned, *args), _cpu(scanned, *args)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_allclose(
            np.asarray(g).astype(np.float32), np.asarray(w).astype(np.float32),
            rtol=1e-2 if dtype != np.float32 else 1e-5,
            atol=1e-2 if dtype != np.float32 else 1e-4, equal_nan=True)


# (A strict xfail through 0.12.0, the scan deviation above; plain since the pin.)
def test_value_and_grad_hoists_the_constant_arm_out_of_a_scan():
    # Plain f32, review-4 P32g: the dividend AND the select's C arm are
    # invariant carries of the forward scan (jax's residuals).  0946b827
    # matched CPU's NaN by accident -- its broadcast merge followed the
    # dividend's carry out of the body; XLA's stops there, and the fold
    # then looks through the C arm's carry as for the MX scan.  CPU's NaN
    # and Metal's finite answer are held outside the xfail.
    C = np.float32(2.0 ** -127)
    zs = np.array([[0, 2.0, 0, 4.0], [1.0, 0, 0.5, 0], [0.25, 1, 0, 2]],
                  np.float32)
    w1 = np.array([0.5, -0.25, 0.125, 0.75], np.float32)
    h0 = np.linspace(-1, 1, 64, dtype=np.float32).reshape(4, 16)

    def loss(h0, w1, zs):
        def body(c, z):
            s = jnp.where(z == 0, C, z)
            xb = jnp.broadcast_to(w1[:, None], (4, 16))
            return c * xb + (xb / s[:, None]) * 1e-38, None
        return jnp.sum(lax.scan(body, h0, zs)[0])

    f = jax.value_and_grad(loss, argnums=0)
    cpu = [np.asarray(o) for o in jax.tree.leaves(_cpu_jit(f, h0, w1, zs))]
    assert np.isnan(cpu[0]), f"XLA:CPU's scan changed: {cpu[0]}"
    check_bits(f, h0, w1, zs)


# ------------------------------------------ the fold under an explicit mesh

# ("shardy_off" -- the Shardy partitioner off, values in `custom_call
# @Sharding` -- is gone: jax 0.12.1 made jax_use_shardy_partitioner a no-op,
# "Shardy is now always enabled" (config.py), and jax emits no @Sharding
# custom call any more, so the variant only re-ran set_mesh.  Removed rather
# than rewritten: a module jax can no longer emit; the plugin's look-through
# of @Sharding stays in metal_alias.h, untested from here -- port notes.)
_MESHES = ["explicit", "set_mesh"]


def _on_mesh(f, args, how, dev):
    """`f` jitted on a one-device mesh of `dev`, the way jax 0.12 builds one
    by default (`jax.make_mesh`: Explicit axes): its inputs placed on the
    mesh ("explicit"), or also traced under `jax.set_mesh` ("set_mesh").
    jax then wraps nearly every value in `sdy.sharding_constraint` -- the
    select's arms, the select and each broadcast before the divide."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = jax.make_mesh((1,), ("x",), devices=[dev])
    if how == "set_mesh":
        with jax.set_mesh(mesh):
            xs = [jax.device_put(a, NamedSharding(mesh, P())) for a in args]
            out = jax.jit(f)(*xs)
    else:
        xs = [jax.device_put(a, NamedSharding(mesh, P())) for a in args]
        out = jax.jit(f)(*xs)
    return [np.asarray(o) for o in jax.tree.leaves(out)]


def _mesh_pair(f, args, how):
    from helpers import metal_device
    return (_on_mesh(f, args, how, metal_device()),
            _on_mesh(f, args, how, jax.devices("cpu")[0]))


def _mesh_forms():
    """(program, arguments, compare by bits?) -- the fold's forms and jax's
    MX programs, each of which 6af424e0 ran to NaN under a mesh (the walk
    stopped at the first sharding_constraint; the 0.11.9 release declined
    the MX ones)."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (4, 16)).astype(np.float32)
    X[0, :2] = [0, -0.0]
    z = np.array([0, 2.0, 0.5, 4.0], np.float32)
    a, b = _mx_operands(np.float32)
    L = _mx_stack(np.float32)
    from jax._src.cudnn.scaled_matmul_stablehlo import quantize
    forms = {
        "x_over_C": (lambda x: x / jnp.float32(C127), (X,), True),
        "x_over_select": (lambda x, z: x / jnp.where(z == 0, C127, z)[
            :, None], (X, z), True),
        "select_in_a_scan": (lambda xs, zs: lax.scan(
            lambda c, xz: (c, xz[0] / jnp.where(
                xz[1] == 0, C127, xz[1])[:, None]), 0.0, (xs, zs))[1],
            (np.stack([X, X * 2]), np.stack([z, z[::-1]])), True),
        # review-4: a closed-over broadcast dividend (P1; 0946b827 128 of
        # 192 differ under explicit and set_mesh meshes too), and jnp.mean's
        # VJP (M-A12 mean; 16 of 64)
        "outside_dividend_in_a_scan": (lambda a, zs: (lambda xb: lax.scan(
            lambda c, z: (c, xb / jnp.broadcast_to(jnp.where(
                z == 0, C127, z)[:, None], (4, 16))), 0.0, zs)[1])(
                    jnp.broadcast_to(a[:, None], (4, 16))),
            (X[:, 3].copy(), np.stack([z, z[::-1]])), True),
        "mean_value_and_grad": (jax.value_and_grad(lambda x, z: jnp.mean(
            x / jnp.where(z == 0, C127, z)[:, None])),
            ((np.arange(64, dtype=np.float32).reshape(4, 16) % 7 - 3) *
             2.0 ** -20, z), True),
    }
    for mode in ("mxfp8", "mxfp4"):
        cfg = jax.nn.get_scaled_dot_general_config(mode)
        q = lambda x, cfg=cfg: quantize(x, cfg)
        sdg = partial(jax.nn.scaled_dot_general,
                      dimension_numbers=(([2], [2]), ([0], [0])),
                      configs=[cfg] * 3, preferred_element_type=jnp.float32)
        forms[f"{mode}_quantize"] = (q, (a,), True)
        forms[f"{mode}_quantize_in_a_scan"] = (
            lambda xs, q=q: lax.scan(lambda c, x: (c, q(x)), 0.0, xs)[1],
            (L,), True)
        forms[f"{mode}_quantize_in_a_fori_loop"] = (
            lambda xs, p, i, q=q: _mx_region_forms(q)["fori_loop"](xs, p, i),
            (L, np.bool_(True), np.int32(1)), True)
        forms[f"{mode}_sdg_value_and_grad"] = (
            jax.value_and_grad(lambda a, b, sdg=sdg: jnp.sum(sdg(a, b)),
                               argnums=(0, 1)), (a, b), False)
    return forms


@pytest.mark.parametrize("how", _MESHES)
@pytest.mark.parametrize("form", list(_mesh_forms()))
def test_the_fold_under_a_mesh(form, how):
    # jax 0.12's sharding annotations are the identity on one device, and
    # the fold looks through them as XLA does (metal_alias.h
    # `IsShardingAlias`).  Values compared against XLA:CPU on the same mesh.
    f, args, exact = _mesh_forms()[form]
    got, want = _mesh_pair(f, args, how)
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want)):
        assert g.shape == w.shape and g.dtype == w.dtype
        if exact:
            gb, wb = _bits(g).ravel(), _bits(w).ravel()
            bad = np.nonzero(gb != wb)[0]
            assert not len(bad), (
                f"out[{i}]: {len(bad)} of {gb.size} differ, first "
                f"{[(hex(int(gb[k])), hex(int(wb[k]))) for k in bad[:6]]}")
        else:
            _close([g], [w], False)


@pytest.mark.parametrize("how", _MESHES)
@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
def test_scan_over_layers_value_and_grad_under_a_mesh(mode, how):
    # The MX training scan of `_scan_over_layers` on a mesh: finite, and
    # XLA:CPU's unrolled program on the same mesh.
    from helpers import metal_device
    scanned, unrolled, args = _scan_over_layers(mode, np.float32)
    _close(_on_mesh(scanned, args, how, metal_device()),
           _on_mesh(unrolled, args, how, jax.devices("cpu")[0]), False)


@pytest.mark.parametrize("how", _MESHES)
@pytest.mark.parametrize("form", ["scan", "while_loop", "cond_constant"])
def test_out_of_reach_declines_under_a_mesh(form, how):
    # ...and the select made outside the region still DECLINES there, not
    # NaN (6af424e0: 32 of 128 NaN for the scan, where CPU is finite).
    # ...the same on a mesh: no decline, XLA:CPU's run-time divide.
    from helpers import metal_device
    f, args, _, _ = _out_of_reach_forms()[form]
    got = _on_mesh(f, args, how, metal_device())
    want = _on_mesh(f, args, how, jax.devices("cpu")[0])
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
        m = ~np.isnan(w)
        np.testing.assert_array_equal(g[m], w[m])


# The fold's own path, read off the tape: METALJAX_DUMP_TAPE prints every
# frame's entries (`[tape] op ins -> outs attrs`, regions nested in braces).
_TAPE_SCRIPT = r"""
import sys
import numpy as np, jax, jax.numpy as jnp
from jax import lax
C = np.float32(2.0 ** -127)
X = np.ones((2, 4, 16), np.float32)
z = np.array([[0, 2, 0, 4], [1, 0, 2, 0]], np.float32)
d = lambda z: jnp.where(z == 0, C, z)[:, None]
FULL = np.full((4, 16), C, np.float32)
progs = {
    "scan": (lambda xs, zs: lax.scan(
        lambda c, xz: (c, xz[0] / d(xz[1])), 0.0, (xs, zs))[1], (X, z)),
    "while_loop": (lambda x, z: lax.while_loop(
        lambda c: c[0] < 2, lambda c: (c[0] + 1, c[1] + x / d(z)),
        (0, jnp.zeros_like(x)))[1], (X[0], z[0])),
    # the divisor a closed-over array: a loop-invariant carry, i.e. a kernel
    # INPUT to msl_scan
    "while_input": (lambda x: lax.while_loop(
        lambda c: c[0] < 2, lambda c: (c[0] + 1, c[1] + x / FULL),
        (0, jnp.zeros_like(x)))[1], (X[0],)),
    # a closed-over broadcast dividend: folds in the body (review-4 P1)
    "outside_dividend": (lambda a, zs: (lambda xb: lax.scan(
        lambda c, z: (c, xb / d(z)), 0.0, zs)[1])(
            jnp.broadcast_to(a[:, None], (4, 16))), (X[0, :, 0], z)),
    # the select made outside the scan that divides by it
    "out_of_reach": (lambda xs, z: (lambda s: lax.scan(
        lambda c, x: (c, x / s[:, None]), 0.0, xs)[1])(
            jnp.where(z == 0, C, z)), (X, z[0])),
}
name = sys.argv[1]
f, args = progs[name.removesuffix("_mesh")]
metal = jax.devices("metal")[0]
if name.endswith("_mesh"):   # jax.make_mesh's default: Explicit axes
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = jax.make_mesh((1,), ("x",), devices=[metal])
    with jax.set_mesh(mesh):
        args = [jax.device_put(a, NamedSharding(mesh, P())) for a in args]
        print("[result]", np.asarray(jax.jit(f)(*args)).ravel()[:4].tolist())
else:
    with jax.default_device(metal):
        print("[result]", np.asarray(jax.jit(f)(*args)).ravel()[:4].tolist())
"""


def _tape(form, rc=0, **env):
    import os
    import subprocess
    import sys
    e = dict(os.environ, METALJAX_DUMP_TAPE="1", METALJAX_DEBUG="1", **env)
    p = subprocess.run([sys.executable, "-c", _TAPE_SCRIPT, form], env=e,
                       capture_output=True, text=True, timeout=300)
    assert (p.returncode == 0) == (rc == 0), p.stderr[-2000:]
    return p.stdout + p.stderr


def _frames(log):
    """Each frame's tape, as (op, ins, outs) entries: the top-level entries
    (every program the process lowered) last, each region's on its own."""
    import re
    frames, stack = [], [[]]
    for line in log.splitlines():
        line = line.strip()
        if not line.startswith("[tape]"):
            continue
        body = line[len("[tape]"):].strip()
        if re.match(r"region \d+ \{$", body):
            stack.append([])
        elif body == "}" and len(stack) > 1:
            frames.append(stack.pop())
        else:
            m = re.match(r"(\S+) ([\d,]*) -> ([\d,]+)", body)
            if m:
                stack[-1].append(
                    (m.group(1), [int(v) for v in m.group(2).split(",") if v],
                     [int(v) for v in m.group(3).split(",")]))
    return frames + stack


def _folded(frame):
    """The fold's mark in one frame: a `1 / y` (a divide whose dividend is a
    constant) read by a select -- and no divide of anything else."""
    consts = {o for op, _, outs in frame if op == "stablehlo.constant"
              for o in outs}
    divs = [(ins, outs) for op, ins, outs in frame if op == "stablehlo.divide"]
    if not divs or any(ins[0] not in consts for ins, _ in divs):
        return False
    recips = {o for _, outs in divs for o in outs}
    return any(op == "stablehlo.select" and recips & set(ins[1:])
               for op, ins, _ in frame)


@pytest.mark.parametrize("form", ["scan", "scan_mesh", "outside_dividend"])
def test_no_broadcast_fold_inside_a_loop_body(form):
    # Since the jax 0.12.1 pin a run-time dividend over `broadcast(select(p,
    # C, y))` divides literally (XLA:CPU does too: the A / broadcast(B)
    # rewrite needs fast math) -- in a scan body, under a mesh, and with the
    # dividend made outside the body.  METALJAX_SUBNORMAL_DIV_BCAST_FOLD=1
    # brings 0.12.0's fold back (the A/B switch works).
    on = [f for f in _frames(_tape(form)) if any(
        op == "stablehlo.divide" for op, _, _ in f)]
    assert on and not any(_folded(f) for f in on), on
    if form != "scan":
        return
    old = [f for f in _frames(_tape("scan",
                                    METALJAX_SUBNORMAL_DIV_BCAST_FOLD="1"))
           if any(op == "stablehlo.divide" for op, _, _ in f)]
    assert old and all(_folded(f) for f in old), old


def test_the_fold_keeps_a_counted_loop_off_the_msl_kernel():
    # A counted while of elementwise ops is msl_scan's: the kernel would
    # divide by Metal's flushed 2^-127, so the plan declines it and the
    # interpreted body -- folded -- runs instead.
    # (The decline outlived the broadcast fold: it still keeps such a loop on
    # the interpreted body, which no longer folds the select form -- a cost,
    # not a value difference: both divide by the flushed constant now.)
    log = _tape("while_loop")
    assert "msl_scan: not eligible (an f32 divide by a subnormal constant)" \
        in log, log[-3000:]
    off = _tape("while_loop", METALJAX_SUBNORMAL_DIV_FOLD="0")
    assert "an f32 divide by a subnormal constant" not in off


def test_the_fold_keeps_a_kernel_input_divisor_off_the_msl_kernel():
    # A counted while dividing by a closed-over array of 2^-127: msl_scan
    # takes the array as a kernel INPUT (a loop-invariant carry), not as a
    # constant, and its kernel divided by Metal's flushed value (6af424e0:
    # NaN / inf on 64 of 64 where CPU is finite; review-3 C2b).  The plan
    # now asks the lowering (`MslEnv::subnormal_f32`) and declines, and the
    # interpreted body folds through the carry -- CPU's bits.
    full = np.full((4, 16), C127, np.float32)
    x = (np.arange(64, dtype=np.float32).reshape(4, 16) % 7 - 3) / 8
    check_bits(lambda x: lax.while_loop(
        lambda c: c[0] < 2, lambda c: (c[0] + 1, c[1] + x / full),
        (0, jnp.zeros_like(x)))[1], x)
    # ...and its negation, computed outside the loop: XLA folds the negate,
    # and so do the fold and the plan's question (0946b827: neither looked
    # through a negate, and the kernel divided by the flushed value).
    check_bits(lambda x: (lambda nf: lax.while_loop(
        lambda c: c[0] < 2, lambda c: (c[0] + 1, c[1] + x / nf),
        (0, jnp.zeros_like(x)))[1])(-jnp.asarray(full)), x)
    log = _tape("while_input")
    assert ("msl_scan: not eligible (an f32 divide by a subnormal constant "
            "input)") in log, log[-3000:]
    ops = [op for f in _frames(log) for op, _, _ in f]
    assert "stablehlo.multiply" in ops and "stablehlo.divide" not in ops, ops
    off = _tape("while_input", METALJAX_SUBNORMAL_DIV_FOLD="0")
    assert "subnormal constant input" not in off


def test_the_decline_is_off_and_its_switch_restores_it():
    # Since the jax 0.12.1 pin the out-of-reach form runs (to XLA:CPU's own
    # run-time inf / NaN) instead of declining; METALJAX_SUBNORMAL_DIV_DECLINE=1
    # with METALJAX_SUBNORMAL_DIV_BCAST_FOLD=1 restores 0.12.0's decline.
    on = _tape("out_of_reach")
    assert _OUT_OF_REACH not in on and "[result]" in on, on[-3000:]
    old = _tape("out_of_reach", rc=1, METALJAX_SUBNORMAL_DIV_DECLINE="1",
                METALJAX_SUBNORMAL_DIV_BCAST_FOLD="1")
    assert _OUT_OF_REACH in old, old[-3000:]
