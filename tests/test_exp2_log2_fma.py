"""stablehlo.exp2 / log2 (VHLO 1.23) and stablehlo.fma (VHLO 1.24) on metal.

jax 0.12.1 lowers `lax.exp2` / `lax.log2` (so `jnp.exp2` / `jnp.log2`) to the
native ops and `lax.fma` / `lax.fmuladd` to `stablehlo.fma`; every float
`lax.polynomial` steps with fmuladd, and the accurate `erf_inv` (on by
default since 0.12.1) is such a polynomial -- so `jax.random.normal` reaches
fma.  Every test that claims an op asserts it on the plugin's TAPE too
(`_tape_has`): jax's forward-compat lowering spells exp2 as exp(x ln 2), log2
as log(x) / ln 2 and fmuladd as mul + add, which a value test alone cannot
tell from the new ops.

References:
* f32 fma: XLA:CPU (one llvm.fma), bit for bit.
* f16 fma: XLA:CPU REFUSES it at this pin ("Fma is not supported for element
  type f16 on CPU"); metal answers it with the GPU's native half fma (beyond
  CPU), held to `jax._src.lax_reference.fma` (2Sum + round-to-odd), bit for
  bit, including jax's own f16_upcast / f16_midpoint triples that separate a
  native half fma from one through f32.
* bf16 fma: declined (no backend rounds it once; jax's fmuladd computes bf16
  through f32, which is tested).
* exp2 / log2: XLA:CPU (libm exp2f / log2f in f32, the halves rounded once).
  The halves are bit-identical over all 65,536 patterns; f32 is held to the
  MEASURED distribution (max and bias, `EXP2_F32` / `LOG2_F32`), never
  widened silently.
* normals: f32 differs from CPU (log in erf_inv), so its distance is pinned
  as measured; the halves are bit-identical (measured).
"""

import os
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax
from jax._src import lax_reference

from helpers import check, metal_device, run_metal, tape_of

HERE = os.path.dirname(os.path.abspath(__file__))

# Measured distributions against XLA:CPU (port notes probes/measure*.txt):
# (max |ULP|, max |mean signed ULP|) over the inputs below.  f32 exp2 is max 1
# ULP; f32 log2 max 3 ULP -- XLA:CPU's log moved in this jaxlib, and metal's
# log measures the same 3 ULP against it.
# exp2's +0.26 ULP bias is Metal's precise::exp (metal::precise::exp2 itself
# measures +0.36 against CPU, which is within 0.0004 of correctly rounded:
# probes/exp2_precise.txt), so the composition is kept.
EXP2_F32 = (1, 0.27)
LOG2_F32 = (3, 0.05)
# f32 normal / truncated_normal / erfinv against CPU: (max ULP, max |bias|)
# Per case, as measured on frozen-j0121-jax-6ca0ea31 (tests/final_b.log;
# round-2 review T4): normal high / highest and erf_inv max 2 ULP, |bias|
# <= 0.0014; normal low and truncated_normal max 3, |bias| <= 0.011.
NORMAL_F32 = {"low": (3, 0.02), "high": (2, 0.005), "highest": (2, 0.005)}
TRUNC_F32 = (3, 0.02)
ERFINV_F32 = (2, 0.005)
ERFC_F32 = (3, 0.18)
# Halves: computed in f32 and rounded once on both sides; log2 f16 differs
# on 1 of the 65,536 patterns (by 1 ULP: f32 log2's 3-ULP difference crossing
# a half rounding point), everything else is bit-identical.
HALF_DIFFER = {("log2", "float16"): 1}

FLOATS = [np.float32, np.float16, ml_dtypes.bfloat16]
HALVES = [np.float16, ml_dtypes.bfloat16]


def _plugin_vhlo():
    from jax._src import xla_bridge as xb

    metal_device()
    return tuple(xb.backend_stablehlo_version("metal") or ())


@pytest.fixture(autouse=True)
def _needs_jax_0121_and_vhlo_1_24():
    if not hasattr(lax, "fma"):
        pytest.skip("lax.fma is new in jax 0.12.1")
    # Under jax >= 0.12.1 a plugin that cannot receive the ops is a FAILURE
    # (a stale binary), not a skip.
    assert _plugin_vhlo() >= (1, 24, 0), (
        "the plugin advertises VHLO < 1.24.0 under jax 0.12.1: "
        "exp2/log2/fma cannot reach it")


def _cpu(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]


def _bits(a):
    a = np.asarray(a)
    return a.view({2: np.uint16, 4: np.uint32}[a.itemsize])


def _same_bits(got, want, what=""):
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype and got.shape == want.shape, what
    nan = np.isnan(want.astype(np.float32))
    assert np.array_equal(np.isnan(got.astype(np.float32)), nan), what
    bad = (_bits(got) != _bits(want)) & ~nan
    assert not bad.any(), (f"{what}: {int(bad.sum())} of {bad.size} differ, "
                           f"e.g. {got[bad][:4]} vs {want[bad][:4]}")


def _signed_ulps(got, want):
    """got - want in units of the last place, via the ordered integer image
    of the bits (0 for equal values; callers mask NaNs).  Note: finite vs inf
    at the overflow edge scores 1 and -0 vs +0 scores 0, so the boundaries
    are asserted separately."""
    got, want = np.asarray(got), np.asarray(want)
    w = 8 * got.itemsize
    s = {16: np.int32, 32: np.int64}[w]

    def key(x):   # sign-magnitude -> two's complement order
        b = _bits(x).astype(s)
        top = s(1) << s(w - 1)
        return np.where(b & top, -(b & (top - 1)), b)

    return key(got) - key(want)


def _ulps(got, want):
    return np.abs(_signed_ulps(got, want))


def _stats(got, want):
    nan = np.isnan(np.asarray(want).astype(np.float32))
    assert np.array_equal(np.isnan(np.asarray(got).astype(np.float32)), nan)
    d = _signed_ulps(got, want)[~nan]
    return (int(np.abs(d).max(initial=0)), float(d.mean()) if d.size else 0.0,
            float((d != 0).mean()) if d.size else 0.0)


def _within(got, want, budget, what):
    mx, bias, share = _stats(got, want)
    print(f"\n{what}: max {mx} ULP, mean {bias:+.4f} ULP, "
          f"{100 * share:.2f} % not bit-identical")
    assert mx <= budget[0], f"{what}: max {mx} ULP > {budget[0]}"
    assert abs(bias) <= budget[1], f"{what}: bias {bias:+.4f} ULP"


def _tape(src):
    return tape_of(src, debug=True)


def _tape_has(fn_src, args_src, *ops):
    """Run `jax.jit(<fn_src>)(<args_src>)` on metal in a child under
    METALJAX_DUMP_TAPE and assert each op name is on the tape."""
    src = ("import jax, jax.numpy as jnp, numpy as np, ml_dtypes\n"
           "from jax import lax\n"
           "with jax.default_device(jax.devices('metal')[0]):\n"
           f"    np.asarray(jax.tree.leaves(jax.jit({fn_src})({args_src}))[0])\n")
    tape = _tape(src)
    for op in ops:
        assert op in tape, (op, tape[-3000:])
    return tape


# ----------------------------------------------------------------------- data

def _exp2_inputs_f32():
    edge = np.array([-np.inf, -1000.0, -151.0, -150.0, -149.5, -149.0,
                     -127.0, -126.5, -126.0, -125.0, -24.0, -1.0, -0.5,
                     -0.0, 0.0, 1e-30, -1e-30, 1e-8, 0.5, 1.0, 1.5, 10.25,
                     100.3, 126.0, 127.0, 127.9, 127.99999, 128.0, 129.0,
                     1000.0, np.inf, np.nan], np.float32)
    rng = np.random.default_rng(21)
    return np.concatenate([edge, rng.uniform(-150, 128, 1 << 16)
                           .astype(np.float32),
                           np.arange(-150, 128, dtype=np.float32)])


def _log2_inputs_f32():
    edge = np.array([-np.inf, -1.0, -0.0, 0.0, 1.17549435e-38, 0.5,
                     1.0 - 2**-24, 1.0, 1.0 + 2**-23, 2.0, 3.0, 1024.0,
                     65504.0, 3.4e38, np.inf, np.nan], np.float32)
    rng = np.random.default_rng(22)
    return np.concatenate([
        edge, np.exp(rng.uniform(-80, 80, 1 << 16)).astype(np.float32),
        rng.uniform(0.5, 2.0, 1 << 14).astype(np.float32),     # near 1
        np.ldexp(1.0, np.arange(-126, 128)).astype(np.float32)])


def _all_half(dtype):
    return np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(dtype)


# ----------------------------------------------------------------------- exp2

def test_exp2_reaches_the_plugin():
    _tape_has("jnp.exp2", "np.linspace(-3, 3, 8, dtype=np.float32)",
              "stablehlo.exp2")
    _tape_has("jnp.log2", "np.linspace(1, 3, 8, dtype=np.float32)",
              "stablehlo.log2")
    _tape_has("jnp.exp2", "np.ones(4, np.complex64)", "stablehlo.exp2")
    _tape_has("lax.fma", "*[np.ones(4, np.float32)] * 3", "stablehlo.fma")
    _tape_has("lax.fma", "*[np.ones(4, np.float16)] * 3", "stablehlo.fma")


def test_exp2_f32_against_cpu():
    x = _exp2_inputs_f32()
    got, want = run_metal(jnp.exp2, x)[0], _cpu(jnp.exp2, x)[0]
    _within(got, want, EXP2_F32, "exp2 f32")
    # integral inputs, the specials and the under/overflow edges are exact,
    # and the overflow boundary is the same element on both sides
    exact = (x == np.round(x)) | ~np.isfinite(x) | (x <= -150) | (x >= 128)
    _same_bits(got[exact], want[exact], "exp2 exact points")
    assert np.array_equal(np.isinf(got), np.isinf(want))
    assert np.array_equal(got == 0, want == 0)


def test_log2_f32_against_cpu():
    x = _log2_inputs_f32()
    got, want = run_metal(jnp.log2, x)[0], _cpu(jnp.log2, x)[0]
    _within(got, want, LOG2_F32, "log2 f32")
    pow2 = (x > 0) & np.isfinite(x) & (np.frexp(x)[0] == 0.5)
    special = ~np.isfinite(x) | (x <= 0) | (x == 1)
    _same_bits(got[pow2 | special], want[pow2 | special],
               "log2 powers of two and specials")


@pytest.mark.parametrize("dtype", HALVES)
@pytest.mark.parametrize("fn", [jnp.exp2, jnp.log2], ids=["exp2", "log2"])
def test_exp2_log2_halves_every_pattern(fn, dtype):
    x = _all_half(dtype)
    got, want = run_metal(fn, x)[0], _cpu(fn, x)[0]
    nan = np.isnan(want.astype(np.float32))
    assert np.array_equal(np.isnan(got.astype(np.float32)), nan)
    d = np.where(nan, 0, _ulps(got, want))
    allowed = HALF_DIFFER.get((fn.__name__, np.dtype(dtype).name), 0)
    print(f"\n{fn.__name__} {np.dtype(dtype).name}: {int((d != 0).sum())} of "
          f"65536 differ, max {int(d.max())} ULP")
    assert int((d != 0).sum()) <= allowed and d.max() <= 1


def test_exp2_log2_complex():
    rng = np.random.default_rng(24)
    z = (rng.standard_normal(256) * 4
         + 1j * rng.standard_normal(256) * 4).astype(np.complex64)
    check(jnp.exp2, z, rtol=2e-6, atol=1e-6)
    check(jnp.log2, z, rtol=2e-6, atol=1e-6)


def test_exp2_log2_broadcast_and_fused():
    # broadcast operands, and the ops inside a larger fused graph: outputs
    # that are differences of rounded terms, so a relative+absolute
    # tolerance, and the program must run as ONE compiled graph
    x = np.linspace(-20, 20, 33, dtype=np.float32)
    y = np.linspace(0.1, 9, 7, dtype=np.float32)

    def f(x, y):
        a = jnp.exp2(x[:, None] + y[None, :])
        b = jnp.log2(jnp.broadcast_to(y, (33, 7)) * 3.0)
        return a * 0.5 + b, jnp.exp2(-a) - jnp.log2(a + 1.0)

    for g, w in zip(run_metal(f, x, y), _cpu(f, x, y)):
        np.testing.assert_allclose(g, w, rtol=2e-6, atol=1e-6)
    tape = _tape_has(
        "lambda x, y: (jnp.exp2(x[:, None] + y[None, :]) * 0.5"
        " + jnp.log2(jnp.broadcast_to(y, (33, 7)) * 3.0))",
        "np.linspace(-20, 20, 33, dtype=np.float32), "
        "np.linspace(0.1, 9, 7, dtype=np.float32)",
        "stablehlo.exp2", "stablehlo.log2")
    assert re.search(r"lowered jit_\w*:.*compiled=1", tape), tape[-2000:]


def test_exp2_log2_grad_vmap_scan():
    x = np.linspace(-3, 3, 64, dtype=np.float32)
    check(jax.grad(lambda v: jnp.sum(jnp.exp2(v) + jnp.log2(v * v + 1.0))),
          x, rtol=1e-5, atol=1e-6)
    check(jax.vmap(lambda v: jnp.exp2(v) * jnp.log2(jnp.abs(v) + 2.0)),
          x.reshape(8, 8), rtol=1e-5, atol=1e-6)

    def loop(h, xs):
        def body(c, v):
            c = jnp.log2(jnp.exp2(c * 0.5) + jnp.abs(v)) * 0.9
            return c, c
        return lax.scan(body, h, xs)

    rng = np.random.default_rng(25)
    h0 = rng.standard_normal((8, 16)).astype(np.float32)
    xs = rng.standard_normal((32, 8, 16)).astype(np.float32)
    check(loop, h0, xs, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------------ fma

def _fma_triples(dtype, n=4096):
    """Random (a, b, c) whose fused and unfused answers mostly differ (c is
    -round(a * b) plus noise), then specials, then the double-rounding
    triples of each type."""
    rng = np.random.default_rng(23)
    a = rng.standard_normal(n).astype(np.float32).astype(dtype)
    b = rng.standard_normal(n).astype(np.float32).astype(dtype)
    p = (a.astype(np.float32) * b.astype(np.float32)).astype(dtype)
    c = (-p.astype(np.float32)
         * (1 + rng.uniform(-1e-3, 1e-3, n)).astype(np.float32)).astype(dtype)
    k = {np.float32: 12, np.float16: 6}[dtype]
    one = 1 + 2.0**-k
    inf, nan = np.inf, np.nan
    sa = [one, inf, inf, -0.0, 1.0, 0.0, nan, 2.0, 3e4]
    sb = [one, 0.0, 1.0, 0.0, -0.0, -0.0, 1.0, 3.0, 3e4]
    sc = [-1.0, 1.0, -inf, -0.0, 0.0, -0.0, 1.0, nan, -inf]
    if dtype == np.float16:
        # jax's f16_upcast and f16_midpoint (lax_test.py), and a midpoint
        # product plus a subnormal tail
        sa += [9 / 8, 1.5, 1.5]
        sb += [1823 / 2048, 1 + 2.0**-10, 683 / 1024]
        sc += [2.0**-14 - 2.0**-24, -2.0**-24, 2.0**-24]
    with np.errstate(over="ignore", invalid="ignore"):
        cast = lambda v: np.array(v, np.float32).astype(dtype)
        return (np.concatenate([cast(sa), a]), np.concatenate([cast(sb), b]),
                np.concatenate([cast(sc), c]))


def test_fma_f32_single_rounding_matches_cpu():
    a, b, c = _fma_triples(np.float32)
    got = run_metal(lax.fma, a, b, c)[0]
    _same_bits(got, _cpu(lax.fma, a, b, c)[0], "fma f32 vs CPU")
    _same_bits(got, lax_reference.fma(a, b, c).astype(np.float32),
               "fma f32 vs lax_reference")
    assert float(got[0]) == 2.0**-11 + 2.0**-24


def test_fma_f16_native_single_rounding():
    # beyond CPU: XLA:CPU refuses f16 fma; the reference is jax's own exact
    # lax_reference.fma
    a, b, c = _fma_triples(np.float16)
    with pytest.raises(Exception, match="Fma is not supported"):
        _cpu(lax.fma, a, b, c)
    got = run_metal(lax.fma, a, b, c)[0]
    _same_bits(got, np.asarray(lax_reference.fma(a, b, c)).astype(np.float16),
               "fma f16 vs lax_reference")
    # the three double-rounding triples follow the nine specials
    tail = got[9:12].astype(np.float64).tolist()
    assert tail == [1.0009765625, 1.5009765625, 1 + 2.0**-10], tail


# Discriminating triples (a, b, c, exact fma): a double rounding -- unfused
# a*b+c, or f16 through f32 -- answers something else.  f32: (1 + 2^-12)^2 - 1
# (unfused: 2^-11); f16: jax's f16_upcast (rank 0) and f16_midpoint (the
# broadcast cases; through f32 1.001953125 / 1.501953125) -- round-3 T3: the
# round-2 f16 leg used 1 + 2^-12, which IS 1.0 in f16, and told nothing apart.
_DISC = {
    np.float32: [(1 + 2.0 ** -12, 1 + 2.0 ** -12, -1.0, 2.0 ** -11 + 2.0 ** -24)] * 2,
    np.float16: [(9 / 8, 1823 / 2048, 2.0 ** -14 - 2.0 ** -24, 1.0009765625),
                 (1.5, 1 + 2.0 ** -10, -(2.0 ** -24), 1.5009765625)],
}


def _fma_ref(dtype, f, args, ops):
    """f32: XLA:CPU on the same program; f16 (which CPU refuses):
    lax_reference on the full-size operands."""
    if dtype is np.float32:
        return _cpu(f, *args)[0]
    return np.asarray(lax_reference.fma(*[np.asarray(o, dtype) for o in ops])
                      ).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_fma_rank0_and_broadcast_operands(dtype):
    # f16 runs the plugin's kernel, f32 MLX's fused mx::fma (kFmaMlx) by
    # default -- and the plugin's kernel again in
    # test_f32_legs_on_the_kernel_path (METALJAX_FMA=kernel).  The kernel
    # reads a broadcast scalar in place (stride 0) and a rank-0 operand --
    # which MLX passes BY VALUE, no subscript -- through a one-element view.
    # edfa5a13 had no such view: a rank-0 random.normal (api_test
    # JitTest::test_omnistaging) failed "Unable to build metal library".
    # Each case asserts the exact single-rounding value at lane 0.
    (a0, b0, c0, w0), (a1, b1, c1, w1) = _DISC[dtype]
    rng = np.random.default_rng(31)
    x = rng.uniform(-2, 2, (64,)).astype(dtype)
    x[0] = a1
    z = rng.uniform(-2, 2, (64,)).astype(dtype)
    z[0] = c1
    xb = x.copy()
    xb[0] = b1
    full = lambda v: np.broadcast_to(np.asarray(v, dtype), x.shape)  # noqa: E731
    d = lambda v: jnp.asarray(v, dtype)  # noqa: E731
    cases = [
        ("rank 0", lambda a, b, c: lax.fma(a, b, c),
         (dtype(a0), dtype(b0), dtype(c0)), (a0, b0, c0), w0),
        ("two broadcast scalars", lambda x: lax.fma(x, d(b1), d(c1)), (x,),
         (x, full(b1), full(c1)), w1),
        ("one broadcast scalar", lambda xb, z: lax.fma(d(a1), xb, z),
         (xb, z), (full(a1), xb, z), w1),
    ]
    for what, f, args, ops, exact in cases:
        got = run_metal(f, *args)[0]
        _same_bits(got, _fma_ref(dtype, f, args, ops), f"fma {what}")
        assert float(np.ravel(got)[0]) == exact, (what, float(np.ravel(got)[0]))
    k = jax.random.key(5)
    g = lambda k: jax.random.normal(k, (), jnp.float32)  # noqa: E731
    _same_bits(run_metal(g, k)[0], _cpu(g, k)[0], "rank-0 normal")


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_fma_strided_views(dtype):
    # Round-3 C3 / T7: transposed, stepped, reversed and offset views reach
    # the fma (f16: the plugin's kernel, through MLX's contiguous copies;
    # f32: mx::fma's strided ternary / fused kernels, and the plugin's kernel
    # in test_f32_legs_on_the_kernel_path) -- every lane a discriminating
    # triple, so a wrong address or a double rounding shows.
    (a0, b0, c0, w0), (a1, b1, c1, w1) = _DISC[dtype]
    tri = [(a0, b0, c0, w0), (a1, b1, c1, w1)]
    n = 8
    A = np.array([[tri[(i + j) % 2][0] for j in range(n)] for i in range(n)],
                 dtype)                                   # read as A.T
    B = np.array([[tri[(i + j // 2) % 2][1] for j in range(2 * n)]
                  for i in range(n)], dtype)              # read as B[:, ::2]
    C = np.array([[tri[(n - 1 - i + j) % 2][2] for j in range(n)]
                  for i in range(n)], dtype)              # read as flip(C, 0)
    want_exact = np.array([[tri[(i + j) % 2][3] for j in range(n)]
                           for i in range(n)], np.float64)
    f = lambda A, B, C: lax.fma(A.T, B[:, ::2], jnp.flip(C, 0))  # noqa: E731
    got = run_metal(f, A, B, C)[0]
    ops = (A.T, B[:, ::2], np.flip(C, 0))
    _same_bits(got, _fma_ref(dtype, f, (A, B, C), ops), "fma strided views")
    np.testing.assert_array_equal(got.astype(np.float64), want_exact)
    # an offset slice (start 1) of each operand
    Ao = np.concatenate([[dtype(7)], np.array([t[0] for t in tri] * 4, dtype)])
    Bo = np.concatenate([[dtype(7)], np.array([t[1] for t in tri] * 4, dtype)])
    Co = np.concatenate([[dtype(7)], np.array([t[2] for t in tri] * 4, dtype)])
    g = lambda a, b, c: lax.fma(a[1:], b[1:], c[1:])  # noqa: E731
    got = run_metal(g, Ao, Bo, Co)[0]
    _same_bits(got, _fma_ref(dtype, g, (Ao, Bo, Co), (Ao[1:], Bo[1:], Co[1:])),
               "fma offset views")
    np.testing.assert_array_equal(
        got.astype(np.float64), np.array([t[3] for t in tri] * 4))


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_fma_zero_size(dtype):
    # A zero-size fma is not refused by the lowering: kernel_fma (f16, and
    # f32 under METALJAX_FMA=kernel) computes nothing (an empty a * b + c, no
    # launch); f32 by default is an empty mx::fma.
    e = np.zeros((0, 3), dtype)
    got = run_metal(lambda a, b, c: lax.fma(a, b, c), e, e, e)[0]
    assert got.shape == (0, 3) and got.dtype == dtype


def test_fma_rank0_in_a_scan_on_the_compiled_path():
    # A rank-0 carry through fma inside a scan body, with msl_scan off: the
    # compiled-graph path runs mx::fma fused into the step's graph by
    # default, and the plugin's kernel per step under METALJAX_FMA=kernel
    # (test_f32_legs_on_the_kernel_path runs this test again so).
    (a0, b0, c0, w0), _ = _DISC[np.float32]
    src = ("import json, jax, jax.numpy as jnp, numpy as np\n"
           "from jax import lax\n"
           "def f(c, xs):\n"
           "    return lax.scan(lambda c, x: (lax.fma(c, x, jnp.float32(-1.0)) "
           "+ 1.0, c), c, xs)\n"
           f"c0 = np.float32({a0!r}); xs = np.full((5,), np.float32({b0!r}))\n"
           "for dev in ('metal', 'cpu'):\n"
           "    with jax.default_device(jax.devices(dev)[0]):\n"
           "        r = jax.jit(f)(c0, xs)\n"
           "        print('@@', dev, json.dumps([np.asarray(r[0]).view(np.uint32)"
           ".tolist(), np.asarray(r[1]).view(np.uint32).tolist()]))\n")
    import json
    import os
    import subprocess
    import sys
    env = dict(os.environ, METALJAX_MSL="0", METALJAX_DEBUG="1")
    r = subprocess.run([sys.executable, "-c", src], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    out = {ln.split()[1]: json.loads(ln.split(" ", 2)[2])
           for ln in r.stdout.splitlines() if ln.startswith("@@ ")}
    assert out["metal"] == out["cpu"], out
    assert "msl_scan: compiled plan" not in r.stderr


def test_f32_legs_on_the_kernel_path():
    # Review CROSS-1 / TESTS-5: with MLX's fused fma the f32 legs of the
    # four tests above run mx::fma; the plugin's own f32 kernel stays the
    # fallback (METALJAX_FMA=kernel, or a failed MLX proof), so they run
    # again, in a child, on the kernel.
    import os
    import subprocess
    import sys
    if os.environ.get("METALJAX_FMA") == "kernel":
        pytest.skip("already the kernel path (this is the child)")
    sel = ("(test_fma_rank0_and_broadcast_operands or test_fma_strided_views "
           "or test_fma_zero_size) and float32 "
           "or test_fma_rank0_in_a_scan_on_the_compiled_path")
    # -s: the plugin's METALJAX_DEBUG narration (fd 1) reaches r.stdout, so
    # the child proves the kernel ran and the fused path did not
    env = dict(os.environ, METALJAX_FMA="kernel", METALJAX_DEBUG="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-s",
                        "-p", "no:cacheprovider", os.path.abspath(__file__),
                        "-k", sel], env=env, cwd=HERE, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:]
    assert re.search(r"\b4 passed\b", r.stdout), r.stdout[-3000:]
    assert "fma kernel proven for f32" in r.stdout, r.stdout[-3000:]
    assert "mx::fma proven" not in r.stdout, r.stdout[-3000:]


@pytest.mark.parametrize("name", ["exp2", "log2", "cosh", "sinh", "arcsin",
                                  "arccos"])
def test_new_ops_rank0_zero_size_and_grad(name):
    # Round-3 T7: the new / direct ops at rank 0, at zero size, and under
    # grad (sinh' = cosh, arcsin' through rsqrt), f32 against XLA:CPU.
    f = getattr(jnp, name)
    x0 = np.float32(0.375)
    # within the ops' measured f32 distance (at most 3 ULP: rtol 4e-7)
    np.testing.assert_allclose(run_metal(f, x0)[0], _cpu(f, x0)[0], rtol=4e-7,
                               err_msg=f"{name} rank 0")
    assert run_metal(f, x0)[0].shape == ()
    e = np.zeros((0, 4), np.float32)
    got = run_metal(f, e)[0]
    assert got.shape == (0, 4) and got.dtype == np.float32
    g = jax.grad(lambda x: jnp.sum(f(x)))
    xs = np.linspace(0.1, 0.9, 33, dtype=np.float32)
    np.testing.assert_allclose(run_metal(g, xs)[0], _cpu(g, xs)[0],
                               rtol=2e-6, atol=1e-7)
    gs = jax.grad(f)
    np.testing.assert_allclose(run_metal(gs, x0)[0], _cpu(gs, x0)[0],
                               rtol=2e-6, atol=1e-7)


def test_fma_bf16_declines():
    a = np.ones(8, ml_dtypes.bfloat16)
    with pytest.raises(Exception, match="fma on bf16"):
        run_metal(lax.fma, a, a, a)


@pytest.mark.parametrize("dtype", FLOATS)
def test_fmuladd_matches_cpu(dtype):
    # lax.fmuladd: fma on f32; on f16 / bf16 jax converts to f32, fmas and
    # converts back (lax.py `_fmuladd_lower`), which XLA:CPU computes.
    rng = np.random.default_rng(31)
    a, b, c = (rng.standard_normal(4096).astype(np.float32).astype(dtype)
               for _ in range(3))
    _same_bits(run_metal(lax.fmuladd, a, b, c)[0],
               _cpu(lax.fmuladd, a, b, c)[0], "fmuladd")


def test_fma_broadcast_jit_vmap_grad():
    rng = np.random.default_rng(26)
    a = rng.standard_normal((4, 32)).astype(np.float32)
    b = rng.standard_normal((32,)).astype(np.float32)
    c = rng.standard_normal((4, 1)).astype(np.float32)

    def bcast(a, b, c):
        return lax.fma(a, jnp.broadcast_to(b, a.shape),
                       jnp.broadcast_to(c, a.shape))

    _same_bits(run_metal(bcast, a, b, c)[0], _cpu(bcast, a, b, c)[0],
               "broadcast fma")
    vm = jax.vmap(lax.fma, in_axes=(0, None, 0))
    cc = np.broadcast_to(c, a.shape).copy()
    _same_bits(run_metal(vm, a, b, cc)[0], _cpu(vm, a, b, cc)[0], "vmap fma")
    # The gradient is fma's JVP/transpose (multiplies) around the forward
    # fma: compared to tolerance, the bits are not the op under test.
    g = jax.grad(lambda a, b, c: jnp.sum(lax.fma(a, b, c) ** 2),
                 argnums=(0, 1, 2))
    bb = np.broadcast_to(b, a.shape).copy()
    for got, want in zip(run_metal(g, a, bb, cc), _cpu(g, a, bb, cc)):
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def _horner(x, coeffs):
    acc = jnp.full_like(x, coeffs[-1])
    for cf in reversed(coeffs[:-1]):
        acc = lax.fma(acc, x, jnp.full_like(x, cf))
    return acc


def test_polynomial_matches_cpu():
    # A 20-term Horner chain through lax.fma, and lax.polynomial (fmuladd)
    # itself, unrolled and rolled (more coefficients than `unroll` runs as a
    # scan of fmuladd steps).
    rng = np.random.default_rng(27)
    coeffs = rng.standard_normal(20).astype(np.float32).tolist()
    x = rng.uniform(-1.5, 1.5, 4096).astype(np.float32)
    f = lambda x: _horner(x, coeffs)
    _same_bits(run_metal(f, x)[0], _cpu(f, x)[0], "horner")
    cs = [jnp.float32(v) for v in coeffs]
    for unroll in (None, 20):
        p = lambda x, u=unroll: lax.polynomial(x, cs, unroll=u)
        _same_bits(run_metal(p, x)[0], _cpu(p, x)[0],
                   f"lax.polynomial unroll={unroll}")


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_fma_in_scan_kernel(dtype):
    # An elementwise counted loop over fma: msl_scan's kernel claims it
    # (`metal::fma`).  f32 bit-exact against CPU; f16 (which CPU refuses)
    # against jax._src.lax_reference.fma stepped in numpy.  The tape is
    # taken of THIS program on THESE inputs (round-2 review T6: it used to be
    # a different body on ones).
    def loop(h, xs):
        def body(c, v):
            c = lax.fma(c, v, jnp.asarray(0.25, c.dtype) * v)
            return c, c
        return lax.scan(body, h, xs)

    rng = np.random.default_rng(28)
    h0 = rng.uniform(-1, 1, (8, 16)).astype(dtype)
    xs = rng.uniform(0.5, 1.0, (32, 8, 16)).astype(dtype)
    got = run_metal(loop, h0, xs)
    if dtype is np.float32:
        want = _cpu(loop, h0, xs)
    else:
        c, ys = h0, []
        for v in xs:
            q = (np.float16(0.25) * v).astype(dtype)   # exact (power of two)
            c = np.asarray(lax_reference.fma(c, v, q)).astype(dtype)
            ys.append(c)
        want = [c, np.stack(ys)]
    for g, w in zip(got, want):
        _same_bits(g, w, "fma scan")
    dt = "np.float32" if dtype is np.float32 else "np.float16"
    tape = _tape_has(
        "lambda h, xs: lax.scan(lambda c, v: (lambda n: (n, n))(lax.fma("
        "c, v, jnp.asarray(0.25, c.dtype) * v)), h, xs)",
        f"*(lambda r: (r.uniform(-1, 1, (8, 16)).astype({dt}), "
        f"r.uniform(0.5, 1.0, (32, 8, 16)).astype({dt})))("
        "np.random.default_rng(28))",
        "metaljax.msl_scan")
    assert "msl_scan: compiled plan" in tape, tape[-3000:]


# ------------------------------------------------------------- random.normal

def test_uniform_and_bits_bit_identical_to_cpu():
    k = jax.random.key(9)
    for f in (lambda k: jax.random.uniform(k, (4096,)),
              lambda k: jax.random.bits(k, (4096,)),
              lambda k: jax.random.uniform(k, (512,), jnp.bfloat16)):
        _same_bits(run_metal(f, k)[0], _cpu(f, k)[0], "uniform / bits")


@pytest.mark.parametrize("mode", ["low", "high", "highest"])
@pytest.mark.parametrize("dtype", FLOATS)
def test_random_normal_against_cpu(mode, dtype):
    # f32: erf_inv_core also takes w = -log(q * (1 + |x|)) (erf.py), and
    # Metal's precise::log does not round as XLA:CPU's does, so ~5 % of the
    # samples differ by up to 3 ULP (measured; not fma's: the fma tests are
    # exact).  The halves compute in f32 and round, and are bit-identical.
    k = jax.random.key(0)
    f = lambda k: jax.random.normal(k, (1 << 16,), dtype, mode=mode)
    got, want = run_metal(f, k)[0], _cpu(f, k)[0]
    if dtype is np.float32:
        _within(got, want, NORMAL_F32[mode], f"normal {mode} f32")
    else:
        _same_bits(got, want, f"normal {mode} {np.dtype(dtype).name}")


def test_normal_reaches_fma():
    _tape_has("lambda k: jax.random.normal(k, (64,))", "jax.random.key(0)",
              "stablehlo.fma")


def test_truncated_normal_and_erfinv_close_to_cpu():
    k = jax.random.key(3)
    f = lambda k: jax.random.truncated_normal(k, -2.0, 1.5, (4096,))
    _within(run_metal(f, k)[0], _cpu(f, k)[0], TRUNC_F32, "truncated_normal")
    x = np.linspace(-0.999999, 0.999999, 8193, dtype=np.float32)
    x = np.concatenate([x, np.float32([-1, 1, 0, -0.0, np.nan, 2])])
    _within(run_metal(jax.scipy.special.erfinv, x)[0],
            _cpu(jax.scipy.special.erfinv, x)[0], ERFINV_F32, "erfinv")


def test_normal_init_in_a_training_step():
    # texmo's shape of use: normal init inside the jitted step's program.
    def step(k, x):
        k1, k2 = jax.random.split(k)
        w = jax.random.normal(k1, (64, 64)) * 0.1
        noise = jax.random.normal(k2, x.shape)
        return jnp.tanh(x @ w) + noise
    x = np.random.default_rng(29).standard_normal((16, 64)).astype(np.float32)
    k = jax.random.key(11)
    np.testing.assert_allclose(run_metal(step, k, x)[0], _cpu(step, k, x)[0],
                               rtol=1e-5, atol=1e-6)


# --------------------------------------------------- the switch and the probe

def _child(src, **env):
    """stdout of `src` in a child (helpers.tape_of returns stderr)."""
    e = dict(os.environ, **env)
    r = subprocess.run([sys.executable, "-c", src], env=e, cwd=HERE,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    return r.stdout


_FMA_SRC = (
    "import jax, numpy as np\n"
    "from jax import lax\n"
    "a = np.float32(1 + 2.0**-12)\n"
    "try:\n"
    "    with jax.default_device(jax.devices('metal')[0]):\n"
    "        r = np.asarray(jax.jit(lax.fma)(np.full(4, a), np.full(4, a),\n"
    "                                        np.full(4, np.float32(-1))))\n"
    "    print(repr(float(r[0])))\n"
    "except Exception as e:\n"
    "    print('ERROR', type(e).__name__, str(e)[:400])\n")


def test_unfused_switch_rounds_twice():
    # METALJAX_FMA=unfused: a * b + c in two roundings, on purpose -- the
    # discriminating f32 triple then answers 2^-11, not 2^-11 + 2^-24.
    assert float(_child(_FMA_SRC, METALJAX_FMA="unfused").strip()) == 2.0**-11
    assert float(_child(_FMA_SRC).strip()) == 2.0**-11 + 2.0**-24


def test_unproven_kernel_declines_naming_the_switch():
    out = _child(_FMA_SRC, METALJAX_TEST_FMA_PROBE="fail")
    assert out.startswith("ERROR") and "METALJAX_FMA=unfused" in out, out


def test_probe_oom_is_resource_exhausted_not_a_decline():
    out = _child(_FMA_SRC, METALJAX_TEST_FMA_PROBE="oom")
    assert out.startswith("ERROR") and "RESOURCE_EXHAUSTED" in out, out
    assert "no exact fused multiply-add" not in out, out


def test_unfused_switch_declines_the_msl_kernel():
    src = ("import jax, numpy as np\nfrom jax import lax\n"
           "f = jax.jit(lambda h, xs: lax.scan("
           "lambda c, v: (lax.fma(c, v, v), c), h, xs))\n"
           "with jax.default_device(jax.devices('metal')[0]):\n"
           "    np.asarray(f(np.ones((8, 16), np.float32),"
           " np.ones((32, 8, 16), np.float32))[0])\n")
    tape = tape_of(src, debug=True, env={"METALJAX_FMA": "unfused"})
    assert "fma under METALJAX_FMA=unfused" in tape, tape[-3000:]


# ----------------------------------------------------------------------- erfc

@pytest.mark.parametrize("dtype", FLOATS)
def test_erfc_uses_cpus_rule(dtype):
    # The loader registers CPU's erfc rule (use_exp2=False) for metal, so the
    # two backends evaluate one formula: no exp2 on the tape, the halves
    # bit-identical, f32 within the measured distance of metal's exp/log.
    x = np.concatenate([np.linspace(-6, 12, 8191, dtype=np.float32),
                        np.float32([-np.inf, np.inf, np.nan, 0.0, -0.0])])
    x = x.astype(dtype)
    f = jax.scipy.special.erfc
    got, want = run_metal(f, x)[0], _cpu(f, x)[0]
    if dtype is np.float32:
        _within(got, want, ERFC_F32, "erfc f32")
    else:
        _same_bits(got, want, f"erfc {np.dtype(dtype).name}")
    tape = _tape("import jax, numpy as np\n"
                 "with jax.default_device(jax.devices('metal')[0]):\n"
                 "    np.asarray(jax.jit(jax.scipy.special.erfc)("
                 "np.linspace(-6, 12, 64, dtype=np.float32)))\n")
    assert "stablehlo.exp2" not in tape, tape[-3000:]
