"""complex64 tan / tanh: both components accurate across the plane.

MLX's complex kernels compute tanh(a+ib) as (tanh a + tan b * t1, tan b -
tanh a * t1) / (1 + t1^2), t1 = tanh a * tan b: the imaginary part is
tan b * (1 - tanh^2 a) / (...), which cancels once tanh a rounds toward 1
(|a| > ~2) and is exactly 0 from |a| ~ 9 (tan is the same, rotated).  The
plugin computes both in the formulation XLA:CPU's elemental emitter uses,
as one Metal kernel of its own (runtime/ops_elementwise.cc `complex_tanh`;
fused-op fallback dtypes.cc `ctanh_parts`), with a ~1 ULP expm1 for
e^(+-2a) - 1 -- not MLX's, whose kernel drops a term of its ln 2 reduction
-- and a sin / cos of its own (Payne-Hanek reduction, hi + lo results), not
the GPU's: those are 2-3 ULP, and 4 cos^2 b doubles cos's relative error
wherever it dominates the denominator, i.e. at small |Re z| (tanh) or
|Im z| (tan) for ANY b -- 5-7 ULP with the GPU's cos / sin.

Measured (notes/complex-tan-2026-11.md; 5.2M + 4.2M points): at most 3 ULP
from the correctly rounded value in every component (XLA:CPU 4-5).  The
committed tables hold KERNEL_BOUND (measured 2, XLA:CPU <= 3 on every
table); the fused fallback, which keeps the GPU's cos / sin, holds its own
per-table FALLBACK_BOUNDS.

Cases marked "FAILS ON THE OLD LOWERING" were wrong before; the others are
controls (the old lowering passes them too).
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from helpers import metal_device, run_metal, tape_of

FMIN = np.float32(1.1754944e-38)  # smallest normal f32


def _key(x):
    v = np.asarray(x, np.float32).view(np.int32).astype(np.int64)
    return np.where(v >= 0, v, -(v & 0x7FFFFFFF))


def ulps(a, b):
    """Componentwise ULP distance of two float32 arrays (+0 == -0; NaN only
    matches NaN, whatever its sign -- computed NaNs follow the GPU)."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    d = np.abs(_key(a) - _key(b)).astype(np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    return np.where(na & nb, 0.0, np.where(na | nb, np.inf, d))


def _sub(x):
    return (x != 0) & (np.abs(x) < FMIN)


def cpu_of(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return np.asarray(jax.jit(f)(*args))


def cpu_of_tree(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(v) for v in jax.tree.leaves(jax.jit(f)(*args))]


def metal_of(f, *args):
    return run_metal(f, *args)[0]


def _grid():
    """|Re|, |Im| log-spaced from the smallest normal to 1e4, the points next
    to multiples of pi/2, the overflow edges, all sign combinations."""
    m = list(np.logspace(np.log10(float(FMIN)), 4, 30))
    for k in (1, 2, 3, 4, 7):
        c = np.float32(k * np.pi / 2)
        m += [np.nextafter(c, np.float32(0)), c, np.nextafter(c, np.float32(9))]
    m += [0.0, 0.5, 2.0, 3.0, 8.6, 9.1, 20.0, 44.4, 45.0, 88.8, 89.5, 1e3,
          1e10, 3e38]
    m = np.unique(np.float32(m))
    s = np.concatenate([m, -m[m > 0]])
    re, im = np.meshgrid(s, s, indexing="ij")
    return (re.ravel() + 1j * im.ravel()).astype(np.complex64)


Z = _grid()


def _normal_class(z, want):
    """Points outside the subnormal class: no subnormal input component and
    no subnormal reference component (Metal flushes f32 subnormals)."""
    return ~(_sub(z.real) | _sub(z.imag) | _sub(want.real) | _sub(want.imag))


# ---------------------------------------------------------------------------
# accuracy against XLA:CPU and against a correctly rounded reference


@pytest.mark.parametrize("fn", ["tan", "tanh"])
def test_grid_vs_cpu(fn):
    """FAILS ON THE OLD LOWERING (865M ULP in the small component, e.g.
    tanh(8.6+8.6j).imag)."""
    f = getattr(jnp, fn)
    got = metal_of(f, Z)
    want = cpu_of(f, Z)
    keep = _normal_class(Z, want)
    for part in ("real", "imag"):
        e = ulps(getattr(got, part)[keep], getattr(want, part)[keep])
        worst = int(np.argmax(e))
        assert e.max() <= 6, (fn, part, Z[keep][worst], got[keep][worst],
                              want[keep][worst], e.max())


def _ref_table(name):
    path = os.path.join(os.path.dirname(__file__), "data", name)
    rows = [[float.fromhex(t) for t in line.split()]
            for line in open(path) if not line.startswith("#")]
    a = np.array(rows, np.float64).astype(np.float32)
    z = (a[:, 0] + 1j * a[:, 1]).astype(np.complex64)
    return z, {"tanh": (a[:, 2], a[:, 3]), "tan": (a[:, 4], a[:, 5])}


# Bounds vs mpmath (normal class), kept apart from the measured maxima:
# one ULP of headroom over the measurement, so that a 1-ULP change in an
# input (an OS / Metal compiler update) does not fail them.  XLA:CPU is
# <= 3 on every table (grid 1/2/3/3, band 3/3/3/3, pi2 3/2/2/2, small
# 2/3/2/3 for tanh re/im, tan re/im).
KERNEL_BOUND = 3                 # measured 2 on every table
# The fused fallback (METALJAX_CTANH_KERNEL=0 / an unproven kernel) keeps
# the GPU's cos / sin; measured grid 3, band 6, pi2 7, small 7.
FALLBACK_BOUNDS = {"complex_tanh_ref.txt": 4,
                   "complex_tanh_ref_band.txt": 7,
                   "complex_tanh_ref_pi2.txt": 8,
                   "complex_tanh_ref_small.txt": 8}
TABLES = list(FALLBACK_BOUNDS)


def _table_worst(f, table):
    """Max ULP of f (tan / tanh) over a reference table, normal class."""
    z, ref = _ref_table(table)
    got = metal_of(getattr(jnp, f), z) if isinstance(f, str) else f(z)
    fn = f if isinstance(f, str) else "tanh"
    worst, at = 0.0, None
    for part, want in zip(("real", "imag"), ref[fn]):
        g = getattr(got, part)
        keep = ~(_sub(z.real) | _sub(z.imag) | _sub(want))
        e = ulps(g[keep], want[keep])
        i = int(np.argmax(e))
        if e[i] > worst:
            worst, at = float(e[i]), (part, z[keep][i], g[keep][i],
                                      want[keep][i])
    return worst, at


@pytest.mark.parametrize("fn", ["tan", "tanh"])
@pytest.mark.parametrize("table", TABLES)
def test_vs_correctly_rounded(fn, table):
    """FAILS ON THE OLD LOWERING; the band table FAILS ON THE FIRST FIX
    (7-8 ULP: e^(+-2a) - 1 as exp(x) - 1), and the band / pi2 / small
    tables FAIL ON THE GPU's cos / sin (round-2 arm: 5-7 ULP, e.g.
    tanh(-3e-30-3441.6145j).real, tan(-2.4290354+0.30508435j).imag --
    small |a|, b far from any pole).  tests/data/complex_tanh_ref*.txt hold
    mpmath values rounded to f32 (generator: tests/data/
    gen_complex_tanh_ref.py)."""
    worst, at = _table_worst(fn, table)
    assert worst <= KERNEL_BOUND, (fn, table, worst, at)


def test_every_form_reaches_the_kernel():
    """FAILS ON THE GPU's cos / sin (round-2 arm: 6-7 ULP).  Eager dispatch,
    a one-step scan and fori (small counted loops unroll into the enclosing
    graph), a data-dependent while body, a cond branch and vmap all hold
    KERNEL_BOUND on the small-|a| table -- the fused fallback measures 7
    there, so this also proves each form runs the kernel.  Multi-step loop
    bodies are test_in_scan_and_while_bodies."""
    table = "complex_tanh_ref_small.txt"
    z0, _ = _ref_table(table)
    n = z0.shape[0]

    def eager(z):
        return np.asarray(jnp.tanh(jax.device_put(z, metal_device())))

    def scan(z):
        f = lambda c, x: (c, jnp.tanh(x))
        return run_metal(lambda c, xs: lax.scan(f, c, xs)[1],
                         np.float32(0), z.reshape(1, n))[0][0]

    def fori(z):
        g = lambda xs: lax.fori_loop(
            0, 1, lambda i, o: o.at[i].set(jnp.tanh(xs[i])), jnp.zeros_like(xs))
        return metal_of(g, z.reshape(1, n))[0]

    def whl(z):
        def g(xs, k):
            def body(s):
                i, o = s
                return i + 1, o.at[i].set(jnp.tanh(xs[i]))
            return lax.while_loop(lambda s: s[0] < k, body,
                                  (0, jnp.zeros_like(xs)))[1]
        return metal_of(g, z.reshape(1, n), np.int32(1))[0]

    def cond(z):
        g = lambda q, p: lax.cond(p > 0, jnp.tanh, lambda r: r * 2, q)
        return metal_of(g, z, np.float32(1))

    def vmap(z):
        return metal_of(jax.vmap(jnp.tanh), z)

    for form in (eager, scan, fori, whl, cond, vmap):
        worst, at = _table_worst(form, table)
        assert worst <= KERNEL_BOUND, (form.__name__, worst, at)


def test_expm1_band_points_from_the_review():
    """FAILS ON THE FIRST FIX (6-7 ULP; XLA:CPU 0-1): points whose error
    was the expm1 of +-2a, not cos -- the 0.25 seam of exp(x) - 1 and the
    band above it.  MLX's own mx::expm1 would be worse still (10-3000 ULP
    for x >= 0.35: its kernel drops ln 2's low Cody-Waite term), so the
    plugin builds expm1 from real ops (dtypes.cc expm1_accurate)."""
    z, ref = _ref_table("complex_tanh_ref_band.txt")
    cases = [(0.12500004 + 4.712389j, "tanh", "imag"),
             (-0.12500004 + 4.712389j, "tanh", "imag"),
             (33.036663 + 0.2190022j, "tan", "real"),
             (-10.965299 + 0.17773403j, "tan", "real")]
    for w, fn, part in cases:
        i = int(np.where(z == np.complex64(w))[0][0])
        got = metal_of(getattr(jnp, fn), z[i:i + 1])
        want = ref[fn][0 if part == "real" else 1][i]
        e = ulps(getattr(got, part), want)
        assert e.max() <= 2, (w, fn, part, got, want, e)


def test_small_component_example_from_the_gap_review():
    """FAILS ON THE OLD LOWERING: the gap review's tan(1.18e-38+2j) case
    (real part returned as the input itself), at 1e-30 so that the answer
    stays out of the subnormal range: Re tan(x+iy) = sin 2x / (cos 2x +
    cosh 2y) is 1e-30 / cosh^2(y), not 1e-30, and nonzero at y = 9 too."""
    z = np.array([1e-30 + 2j, 1e-30 + 5j, 1e-30 + 9j, 2 + 12j],
                 np.complex64)
    got = metal_of(jnp.tan, z)
    # Re tan(x+iy) = sin 2x / (cos 2x + cosh 2y), Im = sinh 2y / (same)
    x, y = z.real.astype(np.float64), z.imag.astype(np.float64)
    d = np.cos(2 * x) + np.cosh(2 * y)
    assert np.all(ulps(got.real, np.sin(2 * x) / d) <= 4), got
    assert np.all(ulps(got.imag, np.sinh(2 * y) / d) <= 4), got


# ---------------------------------------------------------------------------
# overflow region and special values


def test_overflow_limits():
    """FAILS ON THE OLD LOWERING (the imaginary part of tanh(20+1j) etc.
    was 0).  tanh(+-1000 +- 1j) is (+-1, a correctly signed zero), never NaN;
    between |a| ~ 9 and ~44 the imaginary part is small but not zero."""
    z = np.array([1000 + 1j, -1000 + 1j, 1000 - 1j, -1000 - 1j, 1000 + 2j,
                  1e30 + 3j, 20 + 1j, -20 - 2j, 40 + 1j], np.complex64)
    got = metal_of(jnp.tanh, z)
    np.testing.assert_array_equal(got.real, np.sign(z.real))
    # Im = 4 sin b cos b / e^(2|a|): signed like sin(2b)
    s = np.sign(np.sin(2 * z.imag.astype(np.float64)))
    assert np.all(np.signbit(got.imag[:6]) == (s[:6] < 0)), got
    np.testing.assert_array_equal(got.imag[:6], 0)
    want = 2 * np.sin(2 * z.imag[6:].astype(np.float64)) * np.exp(
        -2 * np.abs(z.real[6:].astype(np.float64)))
    assert np.all(ulps(got.imag[6:], want) <= 4), (got[6:], want)
    # tan: the same, rotated
    got = metal_of(jnp.tan, (1j * z).astype(np.complex64))
    assert not np.isnan(got).any()
    np.testing.assert_array_equal(got.imag[:6], np.sign(z.real[:6]))


_SPECIAL = np.float32([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -2.5])


def _specials():
    a = np.array([[x, y] for x in _SPECIAL for y in _SPECIAL], np.float32)
    return a.view(np.complex64).ravel()


@pytest.mark.parametrize("fn", ["tan", "tanh"])
def test_special_values_match_cpu(fn):
    """FAILS ON THE OLD LOWERING: tanh(+-inf +- i*inf) and tanh(+-inf + i*NaN)
    were (NaN, NaN) (C99 and XLA:CPU: (+-1, +-0)), tanh(NaN +- 0i) was
    (NaN, NaN) (C99/CPU: (NaN, +0)), tanh(+-inf + iy) had imaginary +0 where
    CPU has sin(2y)'s sign.  Every finite / infinite / zero bit matches
    XLA:CPU, signed zeros included -- also CPU's +0 imaginary part of
    tanh(x - 0i), where C99's conj symmetry would say -0 (the old lowering
    returned +0 too).  NaNs compare as NaN, whatever their sign."""
    z = _specials()
    f = getattr(jnp, fn)
    got = metal_of(f, z)
    want = cpu_of(f, z)
    for part in ("real", "imag"):
        g, w = getattr(got, part), getattr(want, part)
        both_nan = np.isnan(g) & np.isnan(w)
        bits_equal = g.view(np.int32) == w.view(np.int32)
        # finite non-special results (e.g. tanh(1 + i)) may differ by ulps
        finite = np.isfinite(z.real) & np.isfinite(z.imag) & (z != 0) & (
            np.isfinite(w)) & (w != 0)
        close = ulps(g, w) <= 4
        ok = both_nan | bits_equal | (finite & close)
        assert ok.all(), (part, z[~ok], got[~ok], want[~ok])


def test_special_values_pinned():
    """Pinned answers (= XLA:CPU's): C99's poles.  Controls except the
    (inf, inf) / (inf, NaN) / (NaN, 0) rows."""
    inf, nan = np.inf, np.nan
    cases = [  # z, tanh(z)
        (complex(inf, 1.0), (1.0, 0.0)),
        (complex(-inf, 2.0), (-1.0, -0.0)),
        (complex(inf, inf), (1.0, 0.0)),
        (complex(inf, nan), (1.0, 0.0)),
        (complex(nan, 0.0), (nan, 0.0)),
        (complex(0.0, 0.0), (0.0, 0.0)),
        (complex(-0.0, 0.0), (-0.0, 0.0)),
        (complex(1.0, inf), (nan, nan)),
        (complex(1.0, nan), (nan, nan)),
    ]
    z = np.array([c[0] for c in cases], np.complex64)
    got = metal_of(jnp.tanh, z)
    for zi, g, (_, (wr, wi)) in zip(z, got, cases):
        for gv, wv in ((g.real, wr), (g.imag, wi)):
            if np.isnan(wv):
                assert np.isnan(gv), (zi, g)
            else:
                assert gv == wv and np.signbit(gv) == np.signbit(wv), (zi, g)
    # tan(x +- i*inf) = (+-0 * sin 2x ..., +-1): C99's pole
    t = metal_of(jnp.tan, np.array([complex(2.5, inf), complex(-1.0, -inf),
                                    complex(nan, inf)], np.complex64))
    np.testing.assert_array_equal(t.imag, [1.0, -1.0, 1.0])
    np.testing.assert_array_equal(t.real, 0.0)
    # sign of 0 * sin(2x): sin 5 < 0, sin(-2) < 0, NaN -> +0 (XLA:CPU's)
    assert list(np.signbit(t.real)) == [True, True, False], t


# ---------------------------------------------------------------------------
# the lowering in every form: compiled chains, eager, loops, vmap, gradients

_W = np.array([0.3 + 0.4j, 9.5 + 1j, -12 + 0.7j, 1.2 - 15j, 3 + 3j, 0.01 - 20j,
               -2 + 2.2j, 30 + 0.1j], np.complex64)


def _close(got, want, bound=8):
    got = np.asarray(got)
    want = np.asarray(want)
    for part in ("real", "imag"):
        e = ulps(getattr(got, part), getattr(want, part))
        assert e.max() <= bound, (part, got, want, e)


def test_in_a_fused_chain():
    """FAILS ON THE OLD LOWERING: tan / tanh between other elementwise ops,
    one compiled graph."""
    f = lambda z: (jnp.tanh(z * 1.0) * 2.0, jnp.tan(z * 1j) + 0.5)
    for g, w in zip(run_metal(f, _W), jax.tree.leaves(cpu_of_tree(f, _W))):
        _close(g, w)


def test_eager():
    """FAILS ON THE OLD LOWERING: op-by-op dispatch, no jit."""
    x = jax.device_put(_W, metal_device())
    _close(np.asarray(jnp.tanh(x)), cpu_of(jnp.tanh, _W))
    _close(np.asarray(jnp.tan(x * 1j)), cpu_of(lambda z: jnp.tan(z * 1j), _W))


def test_vmap():
    """FAILS ON THE OLD LOWERING."""
    f = jax.vmap(lambda z: jnp.tanh(z) + jnp.tan(z[::-1] * 1j))
    zz = np.stack([_W, _W * 0.5])
    _close(metal_of(f, zz), cpu_of(f, zz))


def test_in_scan_and_while_bodies():
    """FAILS ON THE OLD LOWERING: tan / tanh inside a lax.scan body and a
    fori_loop body.  The steps do not feed each other (a recurrence would
    compound one-ULP differences into tens), so every output is held to the
    one-op bound."""
    xs = np.stack([_W * (k + 1) * 0.25 for k in range(6)])

    def scan(c, xs):
        def step(c, x):
            return c + 1.0, (jnp.tanh(x * c), jnp.tan(x * c * 1j))
        return lax.scan(step, c, xs)

    c0 = np.float32(1.0)
    got = run_metal(scan, c0, xs)
    with jax.default_device(jax.devices("cpu")[0]):
        want = [np.asarray(v) for v in jax.tree.leaves(jax.jit(scan)(c0, xs))]
    np.testing.assert_array_equal(got[0], want[0])
    for g, w in zip(got[1:], want[1:]):
        _close(g, w)

    def loop(out):
        return lax.fori_loop(
            0, 6, lambda i, o: o.at[i].set(jnp.tanh(_W * (i + 1.0))), out)
    out0 = np.zeros((6, 8), np.complex64)
    _close(metal_of(loop, out0), cpu_of(loop, out0))

    # a data-dependent (not counted) while and a lax.cond branch
    def dyn(out, n):
        def body(s):
            i, o = s
            return i + 1, o.at[i].set(jnp.tan(_W * 1j * (i + 1.0)))
        return lax.while_loop(lambda s: s[0] < n, body, (0, out))[1]
    n = np.int32(6)
    _close(metal_of(dyn, out0, n), cpu_of(dyn, out0, n))
    cond = lambda z, p: lax.cond(p > 0, jnp.tanh, lambda q: q * 2, z)
    p = np.float32(1)
    _close(metal_of(cond, _W, p), cpu_of(cond, _W, p))


def test_export_round_trip():
    """FAILS ON THE OLD LOWERING: a jax.export artifact (serialized, then
    deserialized and called on the metal device) reaches the same lowering."""
    for f in (jnp.tanh, lambda z: jnp.tan(z * 1j)):
        exp = jax.export.export(jax.jit(f), platforms=("cpu", "metal"))(
            jax.ShapeDtypeStruct(_W.shape, _W.dtype))
        des = jax.export.deserialize(exp.serialize())
        got = np.asarray(des.call(jax.device_put(_W, metal_device())))
        _close(got, cpu_of(f, _W))


_CHILD = """
import os
os.dup2(2, 1)  # the plugin's debug lines go to stdout; tape_of returns stderr
import sys, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, ".")
import test_complex_tan as t
kernel = os.environ.get("METALJAX_CTANH_KERNEL") != "0"
for fn in ("tan", "tanh"):
    for table in t.TABLES:
        bound = t.KERNEL_BOUND if kernel else t.FALLBACK_BOUNDS[table]
        worst, at = t._table_worst(fn, table)
        assert worst <= bound, (fn, table, worst, at)
    sp = t._specials()
    got = t.metal_of(getattr(jnp, fn), sp)
    want = t.cpu_of(getattr(jnp, fn), sp)
    for part in ("real", "imag"):
        g, w = getattr(got, part), getattr(want, part)
        same = (g.view(np.int32) == w.view(np.int32)) | (np.isnan(g) & np.isnan(w))
        fin = np.isfinite(sp.real) & np.isfinite(sp.imag) & (sp != 0) & np.isfinite(w) & (w != 0)
        assert (same | (fin & (t.ulps(g, w) <= 4))).all(), (fn, part, sp[~same])
"""


@pytest.mark.parametrize("kernel", ["1", "0"])
def test_kernel_and_fused_fallback(kernel):
    """Complex tan / tanh run as ONE Metal kernel (ops_elementwise.cc
    `complex_tanh`), proven at lowering; an unproven kernel falls back to
    the same formulation as fused ops (dtypes.cc `ctanh_parts`).  Each arm
    holds its own per-table bounds (KERNEL_BOUND / FALLBACK_BOUNDS) and
    XLA:CPU's special values; the debug log says which one ran."""
    out = tape_of(_CHILD, debug=True,
                  env={"METALJAX_CTANH_KERNEL": kernel})
    if kernel == "1":
        assert "complex tanh kernel proven" in out, out[-3000:]
        assert "complex tan kernel proven" in out, out[-3000:]
    else:
        assert "complex tanh kernel disabled" in out, out[-3000:]


def test_complex_scan_takes_the_compiled_path():
    """Control: complex never reaches an msl_scan kernel -- the loop stays a
    stablehlo.while (counted), whose body the compiled graph runs."""
    tape = tape_of("""
import numpy as np, jax, jax.numpy as jnp
from jax import lax
h = np.full(8, 0.1 + 0.2j, np.complex64)
xs = np.ones((6, 8), np.complex64)
f = lambda h, xs: lax.scan(lambda h, x: (jnp.tanh(h * 0.5 + x),) * 2, h, xs)
with jax.default_device(jax.devices("metal")[0]):
    jax.tree.map(np.asarray, jax.jit(f)(h, xs))
""")
    assert "metaljax.msl_scan" not in tape, tape
    assert "stablehlo.while" in tape, tape
    assert "stablehlo.tanh" in tape, tape


@pytest.mark.parametrize("fn", ["tan", "tanh"])
def test_gradients(fn):
    """FAILS ON THE OLD LOWERING where the small component is tiny: jax
    derives d tan = 1 + tan^2 and d tanh = 1 - tanh^2 from the primal, so
    its small component carries straight into the derivative."""
    f = getattr(jnp, fn)
    z = _W if fn == "tanh" else (_W * 1j).astype(np.complex64)
    t = np.ones_like(z)
    jvp = lambda z: jax.jvp(f, (z,), (t,))
    vjp = lambda z: jax.vjp(f, z)[1](t)[0]
    with jax.default_device(jax.devices("cpu")[0]):
        want_jvp = [np.asarray(v) for v in jax.jit(jvp)(z)]
        want_vjp = np.asarray(jax.jit(vjp)(z))
    got_jvp = run_metal(jvp, z)
    got_vjp = run_metal(vjp, z)[0]
    _close(got_jvp[0], want_jvp[0])
    # The derivative is 1 -+ t^2 for t = f(z) = (r, s): its imaginary part
    # +-2rs carries the small component with no cancellation (ULP bound);
    # its real part 1 -+ (r^2 - s^2) cancels wherever |t| ~ 1, so it is
    # held to an absolute bound of a few ulps of 1 + |t|^2.
    scale = 1.0 + np.abs(want_jvp[0].astype(np.complex128)) ** 2
    for g, w in ((got_jvp[1], want_jvp[1]), (got_vjp, want_vjp)):
        e = ulps(g.imag, w.imag)
        assert e.max() <= 16, (g, w, e)
        np.testing.assert_array_less(
            np.abs(g.real.astype(np.float64) - w.real), 8 * 2.0**-23 * scale)


# ---------------------------------------------------------------------------
# the same class: a complex exp whose e^Re overflows inside sinh / cosh


@pytest.mark.parametrize("fn", ["sinh", "cosh"])
def test_sinh_cosh_past_exp_overflow(fn):
    """FAILS ON THE OLD LOWERING (inf).  CHLO legalizes complex sinh / cosh
    to e^(z + log 1/2) +- e^(-z + log 1/2) after the complex-math expander
    ran, so those exps reach the plugin's own complex exp, which
    multiplied an overflowed e^Re by cos / sin Im.  The results here are
    finite (|Re z| in the strip (88.7, 89.4), or cos / sin Im tiny) and
    within a few ulps of XLA:CPU."""
    z = np.array([89.5 + 4.71238899j, -89.5 + 4.71238899j, 89.0 + 1e-30j,
                  -89.2 - 1e-30j, 100 + 4.71238899j, 89.5 + 1.1754944e-38j,
                  88.8 + 0.3j, 50 + 1j], np.complex64)
    f = getattr(jnp, fn)
    got = metal_of(f, z)
    want = cpu_of(f, z)
    for part in ("real", "imag"):
        g, w = getattr(got, part), getattr(want, part)
        assert np.array_equal(np.isfinite(g), np.isfinite(w)), (part, got, want)
        fin = np.isfinite(w)
        assert ulps(g[fin], w[fin]).max() <= 8, (part, got, want)


def test_top_level_exp_unchanged():
    """Control: a top-level complex exp is expanded into real ops by
    StableHLO's complex-math expander when jax serializes the module, so it
    never reaches the plugin's complex exp arm (the tape has no complex
    stablehlo.exponential), and its values match XLA:CPU."""
    tape = tape_of("""
import numpy as np, jax, jax.numpy as jnp
z = np.array([100 + 4.71238899j, 1 + 1j], np.complex64)
with jax.default_device(jax.devices("metal")[0]):
    np.asarray(jax.jit(jnp.exp)(z))
""")
    assert "stablehlo.exponential" in tape, tape  # the real exps
    bad = [l for l in tape.splitlines()
           if "stablehlo.exponential" in l and "complex" in l]
    assert not bad, bad
    z = np.array([100 + 4.71238899j, 89.5 + 1e-30j, 1 + 1j], np.complex64)
    got = metal_of(jnp.exp, z)
    want = cpu_of(jnp.exp, z)
    for part in ("real", "imag"):
        assert ulps(getattr(got, part), getattr(want, part)).max() <= 8
