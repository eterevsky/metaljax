import itertools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import check

rng = np.random.default_rng(0)


def test_matmul_2d():
    a = rng.standard_normal((7, 5), dtype=np.float32)
    b = rng.standard_normal((5, 9), dtype=np.float32)
    check(jnp.matmul, a, b, rtol=1e-4, atol=1e-5)


def test_vector_dot():
    a = rng.standard_normal(64, dtype=np.float32)
    check(jnp.dot, a, a, rtol=1e-4, atol=1e-4)


def test_matvec():
    a = rng.standard_normal((6, 4), dtype=np.float32)
    v = rng.standard_normal(4, dtype=np.float32)
    check(jnp.dot, a, v, rtol=1e-4, atol=1e-5)


def test_batched_matmul():
    a = rng.standard_normal((3, 7, 5), dtype=np.float32)
    b = rng.standard_normal((3, 5, 2), dtype=np.float32)
    check(jnp.matmul, a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("spec,shapes", [
    ("bij,bj->bi", [(3, 4, 5), (3, 5)]),
    ("bhtd,bhsd->bhts", [(2, 3, 4, 5), (2, 3, 6, 5)]),
    ("bhts,bhsd->bhtd", [(2, 3, 4, 6), (2, 3, 6, 5)]),
    ("...kc,kcd->...kd", [(2, 3, 4), (3, 4, 5)]),
    ("hd,hde->he", [(3, 4), (3, 4, 5)]),
    ("ij,kj->ik", [(4, 5), (6, 5)]),
])
def test_einsum(spec, shapes):
    args = [rng.standard_normal(s, dtype=np.float32) for s in shapes]
    check(lambda *xs: jnp.einsum(spec, *xs), *args, rtol=1e-4, atol=1e-5)


def test_outer():
    a = rng.standard_normal(5, dtype=np.float32)
    b = rng.standard_normal(7, dtype=np.float32)
    check(jnp.outer, a, b, rtol=1e-5, atol=1e-6)


def test_int_matmul():
    a = rng.integers(-5, 5, (4, 3)).astype(np.int32)
    b = rng.integers(-5, 5, (3, 6)).astype(np.int32)
    check(jnp.matmul, a, b)


def _idot(a, b, out=jnp.int32):
    return jax.lax.dot_general(a, b, (((a.ndim - 1,), (0,)), ((), ())),
                               preferred_element_type=out)


# 8-bit operands take the chunked-f32 dot (MLX has no integer matmul); the
# chunk is sized so no partial sum can leave f32's exact-integer range, so
# every case below must match the CPU backend BITWISE, not approximately.
# K is swept across the i8 chunk boundary (1024) and well past it.
@pytest.mark.parametrize("K", [7, 256, 1024, 1040, 4096, 12288])
@pytest.mark.parametrize("M", [1, 64])
def test_int8_dot_exact(K, M):
    a = rng.integers(-128, 128, (M, K)).astype(np.int8)
    b = rng.integers(-128, 128, (K, 24)).astype(np.int8)
    check(_idot, a, b)


@pytest.mark.parametrize("K", [1024, 1040, 4096, 12288])
def test_int8_dot_adversarial(K):
    # Every element at an extreme, so the true |sum| is K * 128 * 127 or
    # K * 128**2 -- far past 2**24, where a single unchunked f32 matmul
    # starts losing whole integers.
    for av, bv in ((-128, -128), (127, -128), (-128, 127), (127, 127)):
        check(_idot, np.full((64, K), av, np.int8),
              np.full((K, 8), bv, np.int8))


def test_int8_dot_s32_wraparound():
    # True sum 3,288,334,336 > 2**31: XLA's integer dot is defined modulo
    # the result width, and the chunk accumulator has to wrap the same way.
    K = 200704
    a = np.full((4, K), -128, np.int8)
    b = np.full((K, 3), -128, np.int8)
    check(_idot, a, b)


def test_int8_dot_narrow_result():
    # preferred_element_type narrower than the accumulator: the result
    # wraps to 8 bits.
    a = rng.integers(-128, 128, (6, 2048)).astype(np.int8)
    b = rng.integers(-128, 128, (2048, 5)).astype(np.int8)
    check(lambda x, y: _idot(x, y, jnp.int8), a, b)
    check(lambda x, y: _idot(x, y, jnp.int16), a, b)


@pytest.mark.parametrize("K", [255, 256, 257, 12288])
def test_uint8_dot_exact(K):
    # u8 x u8 peaks at 255**2 per product, so the chunk is 256; the
    # all-255 case is the worst input there is.
    a = rng.integers(0, 256, (16, K)).astype(np.uint8)
    b = rng.integers(0, 256, (K, 9)).astype(np.uint8)
    check(lambda x, y: _idot(x, y, jnp.uint32), a, b)
    check(lambda x, y: _idot(x, y, jnp.uint32),
          np.full((8, K), 255, np.uint8), np.full((K, 4), 255, np.uint8))


def test_mixed_sign_int8_dot():
    # jax converts mixed-signedness operands to i32 before the dot, so the
    # i8 x u8 chunk (512) is only reachable from a hand-written module.
    from helpers import run_module

    mod = """
module {
  func.func @main(%a: tensor<3x2048xi8>, %b: tensor<2048x5xui8>) -> tensor<3x5xi32> {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<3x2048xi8>, tensor<2048x5xui8>) -> tensor<3x5xi32>
    return %0 : tensor<3x5xi32>
  }
}
"""
    for a, b in (
        (np.full((3, 2048), -128, np.int8), np.full((2048, 5), 255, np.uint8)),
        (rng.integers(-128, 128, (3, 2048)).astype(np.int8),
         rng.integers(0, 256, (2048, 5)).astype(np.uint8)),
    ):
        (out,) = run_module(mod, (a, b))
        want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.int32)
        np.testing.assert_array_equal(out, want)


def test_int8_dot_batched_and_multi_contracting():
    # The chunk slicing happens on the canonicalized [B, M, K] x [B, K, N]
    # form, so batch dims and a multi-dimension contraction (qwix's output
    # projection contracts [2,3] x [0,1]) must slice correctly too.
    a = rng.integers(-128, 128, (3, 5, 2048)).astype(np.int8)
    b = rng.integers(-128, 128, (3, 2048, 7)).astype(np.int8)
    check(lambda x, y: jax.lax.dot_general(
        x, y, (((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.int32), a, b)
    a2 = np.full((1, 4, 16, 128), -128, np.int8)
    b2 = np.full((16, 128, 64), -128, np.int8)
    check(lambda x, y: jax.lax.dot_general(
        x, y, (((2, 3), (0, 1)), ((), ())),
        preferred_element_type=jnp.int32), a2, b2)


def test_int16_dot_stays_exact():
    # i16 products (up to 2**30) are not f32-representable, so these keep
    # the int64 outer-product path -- which must still be exact.
    a = rng.integers(-32768, 32768, (5, 300)).astype(np.int16)
    b = rng.integers(-32768, 32768, (300, 4)).astype(np.int16)
    check(_idot, a, b)
    check(_idot, np.full((5, 300), -32768, np.int16),
          np.full((300, 4), -32768, np.int16))


def test_mixed_precision_matmul():
    a = rng.standard_normal((4, 5)).astype(jnp.bfloat16)
    b = rng.standard_normal((5, 6)).astype(jnp.bfloat16)
    check(lambda x, y: jnp.matmul(x, y, preferred_element_type=jnp.float32),
          a, b, rtol=2e-2, atol=2e-2)


@pytest.mark.xfail(strict=True, reason=(
    "the native plugin declines `op stablehlo.dot` (it lowers dot_general "
    "only). jax never emits the plain form, so this bites only "
    "hand-written / xla-translate'd modules -- the Stage-1 interpreter "
    "handled it, and the gap is named in the Stage-1 retirement report."))
def test_plain_stablehlo_dot():
    # stablehlo.dot never comes out of jax; feed the plugin a module
    # directly (HLO-imported benchmarks contain it).
    from helpers import run_module

    mod = """
module {
  func.func @main(%a: tensor<3x4xf32>, %b: tensor<4x5xf32>) -> tensor<3x5xf32> {
    %0 = stablehlo.dot %a, %b : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
    return %0 : tensor<3x5xf32>
  }
}
"""
    a = np.random.default_rng(0).standard_normal((3, 4)).astype(np.float32)
    b = np.random.default_rng(1).standard_normal((4, 5)).astype(np.float32)
    (out,) = run_module(mod, (a, b))
    np.testing.assert_allclose(out, a @ b, rtol=1e-5, atol=1e-6)


def test_lapack_qr_eigh_svd():
    # host-computed custom_call targets (Qr/orgqr, syevd, gesdd)
    rng2 = np.random.default_rng(5)
    x = rng2.standard_normal((4, 4)).astype(np.float32)
    r53 = rng2.standard_normal((5, 3)).astype(np.float32)
    sym = (x + x.T).astype(np.float32)
    # eigenvector/singular-vector signs are arbitrary: compare via
    # reconstruction identities instead of raw factors.
    check(lambda r: tuple(jnp.abs(v) for v in jnp.linalg.qr(r)), r53,
          rtol=1e-4, atol=1e-5)
    check(lambda s: jnp.sort(jnp.linalg.eigh(s)[0]), sym,
          rtol=1e-4, atol=1e-5)
    check(lambda x: jnp.linalg.svd(x, compute_uv=False), x,
          rtol=1e-4, atol=1e-5)
    check(lambda x: jnp.linalg.pinv(x), x, rtol=1e-3, atol=1e-4)
    check(lambda r: jnp.linalg.lstsq(r, jnp.ones(5))[0], r53,
          rtol=1e-3, atol=1e-4)


def test_linalg_half_precision():
    # bf16/f16 factorizations upcast to f32 on the host — these FAIL on
    # jax-CPU (LAPACK has no half routines); compare against the f32
    # factorization of the same values instead.
    try:
        metal = jax.devices("metal")[0]
    except RuntimeError:
        pytest.skip("metal plugin not available")
    if jax.__version_info__ >= (0, 11, 2):
        # jax 0.11.2 gave the lax.linalg primitives dtype rules: a half
        # dtype is refused at trace time on every backend, before it could
        # reach the plugin.  Pin that, so a jax that reopens it is noticed.
        with jax.default_device(metal):
            with pytest.raises(TypeError, match="does not accept dtype"):
                jax.jit(jnp.linalg.eigh)(jnp.eye(4, dtype=jnp.bfloat16))
        return
    rng3 = np.random.default_rng(6)
    x = rng3.standard_normal((4, 4)).astype(np.float32)
    sym = x + x.T
    with jax.default_device(metal):
        for dt in (jnp.bfloat16, jnp.float16):
            w16, _ = jax.jit(jnp.linalg.eigh)(jnp.asarray(sym, dt))
            w32, _ = jax.jit(jnp.linalg.eigh)(sym)
            np.testing.assert_allclose(np.asarray(w16, np.float32),
                                       np.asarray(w32), rtol=2e-2, atol=2e-2)
            s16 = jax.jit(lambda a: jnp.linalg.svd(a, compute_uv=False))(
                jnp.asarray(x, dt))
            s32 = jnp.linalg.svd(x, compute_uv=False)
            np.testing.assert_allclose(np.asarray(s16, np.float32),
                                       np.asarray(s32), rtol=2e-2, atol=2e-2)


def _metal_device():
    try:
        return jax.devices("metal")[0]
    except RuntimeError:
        pytest.skip("metal plugin not available")


def test_singular_triangular_solve_is_nonfinite():
    # XLA never fails on a singular triangular solve: the zero pivot
    # divides through to +-inf/nan.  scipy raises LinAlgError, which used
    # to surface as a backend crash.  Only "does not raise" and "not all
    # finite" are checked -- the inf/nan placement is implementation
    # defined, so no value comparison against CPU.
    metal = _metal_device()
    a = np.array([[1.0, 1.0], [0.0, 0.0]], np.float32)
    b = np.array([[1.0], [1.0]], np.float32)
    with jax.default_device(metal):
        out = np.asarray(jax.jit(
            lambda x, y: jax.lax.linalg.triangular_solve(
                x, y, left_side=True))(jnp.asarray(a), jnp.asarray(b)))
        assert not np.all(np.isfinite(out)), out
        # batched (the vmapped/batched lowering takes the same host path)
        outb = np.asarray(jax.jit(
            lambda x, y: jax.lax.linalg.triangular_solve(
                x, y, left_side=True))(jnp.asarray(a)[None],
                                       jnp.asarray(b)[None]))
        assert not np.all(np.isfinite(outb)), outb


def test_singular_det_grad_is_finite_after_filtering():
    # jnp.linalg.det's JVP does the singular triangular solve
    # unconditionally and filters the non-finite results with a where;
    # it only works if the solve returns instead of raising.
    metal = _metal_device()
    with jax.default_device(metal):
        for shape in ((3, 3), (5, 7, 7)):
            z = jnp.zeros(shape, jnp.float32)
            g = np.asarray(jax.jit(jax.grad(
                lambda a: jnp.linalg.det(a).sum()))(z))
            assert g.shape == shape
            assert np.all(np.isfinite(g)), g


@pytest.mark.parametrize("dl,d,du,b", [
    ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [[1.0], [1.0], [1.0]]),
    ([0.0, 1.0], [1.0, 3.0], [3.0, 0.0], [[1.0], [4.0]]),
])
def test_singular_tridiagonal_solve_is_nonfinite(dl, d, du, b):
    # Same contract for the tridiagonal solve: np.linalg.solve raises on
    # a singular matrix, XLA's sweep divides through the zero pivot.
    metal = _metal_device()
    args = [np.array(v, np.float32) for v in (dl, d, du, b)]
    with jax.default_device(metal):
        x = np.asarray(jax.jit(jax.lax.linalg.tridiagonal_solve)(
            *[jnp.asarray(v) for v in args]))
    assert x.shape == args[3].shape
    assert np.any(np.isnan(x)) or np.any(np.isinf(x)), x


def test_nonsingular_tridiagonal_solve_matches_cpu():
    # The singular fallback must not disturb the normal path.
    metal = _metal_device()
    cpu = jax.devices("cpu")[0]
    r = np.random.default_rng(11)
    dl = np.concatenate([[0.0], r.standard_normal(4)]).astype(np.float32)
    d = (r.standard_normal(5) + 4.0).astype(np.float32)
    du = np.concatenate([r.standard_normal(4), [0.0]]).astype(np.float32)
    b = r.standard_normal((5, 2)).astype(np.float32)
    outs = []
    for dev in (metal, cpu):
        with jax.default_device(dev):
            outs.append(np.asarray(jax.jit(jax.lax.linalg.tridiagonal_solve)(
                *[jnp.asarray(v) for v in (dl, d, du, b)])))
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-5, atol=1e-6)


def _export_both(f, poly, dtype, x):
    """Export f for metal and for cpu under the same symbolic shape and
    run both on x."""
    from jax import export
    _metal_device()
    outs = []
    for name in ("metal", "cpu"):
        with jax.default_device(jax.devices(name)[0]):
            e = export.export(jax.jit(f), platforms=[name])(
                jax.ShapeDtypeStruct(export.symbolic_shape(poly), dtype))
            outs.append(jax.tree.map(np.asarray, e.call(x)))
    return outs


@pytest.mark.parametrize("poly,shape,dtype", [
    ("b, 4", (5, 4), np.float32),
    ("m, n", (5, 4), np.float32),
    ("b1, b2, m, n", (2, 3, 4, 5), np.float32),
    ("b1, b2, m, n", (2, 3, 8, 4), np.complex64),
    ("b, m, 0", (2, 4, 0), np.float32),
    ("b, 0, n", (2, 0, 4), np.float32),
    # symbolic BATCH only (static matrix dims): the same host getrf as
    # every other shape since 0.12.0
    ("b1, b2, 4, 5", (2, 3, 4, 5), np.float32),
])
def test_shape_polymorphic_lu_matches_cpu(poly, shape, dtype):
    # jax's generic LU lowering is a python loop over min(m, n), which a
    # symbolic dimension cannot drive; metal runs every LU on a host getrf
    # (the 'metaljax_lu' custom call), whose result shapes travel with the
    # call.
    r = np.random.default_rng(3)
    x = r.standard_normal(shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        x = x + 1j * r.standard_normal(shape).astype(np.float32)
    got, want = _export_both(jax.lax.linalg.lu, poly, dtype, x)
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.dtype == w.dtype
        if np.issubdtype(g.dtype, np.inexact):
            np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(g, w)


def test_shape_polymorphic_inv_matches_cpu():
    r = np.random.default_rng(4)
    x = (r.standard_normal((5, 5)) + 5 * np.eye(5)).astype(np.float32)
    got, want = _export_both(jnp.linalg.inv, "b, b", np.float32, x)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


# --- LU on the host for every shape (0.12.0) ---------------------------------
#
# Since 0.12.0 the loader lowers every lax.linalg.lu -- static shapes too,
# except a static 1x1 matrix, which is device ops (test_lu_1x1_*) -- to
# the host getrf ('metaljax_lu', Accelerate LAPACK), instead of jax's generic
# blocked factorization, which ran as a device loop (~5,800 dispatches per
# call at n=100, 25-150x slower than XLA:CPU) and broke under shard_map.
# Oleg's ruling (2026-11-11): results may differ from XLA:CPU by rounding,
# as jax-on-CUDA's cusolver results do.  Measured, they do not today: the
# factors, pivots and permutations below are bit-identical to XLA:CPU's on
# this machine (both end in an Accelerate getrf), and the solves differ only
# in the triangular solves: both sides call Accelerate's ?trsm (XLA:CPU via
# jaxlib's lapack_strsm_ffi, column-major), but the plugin's direct arm calls
# cblas_?trsm ROW-major, which runs a different kernel path and accumulation
# order.  The tolerances are
# nevertheless the "rounds differently" ones, so a LAPACK update on either
# side cannot fail the suite: an LU-based solve of a well-conditioned
# (A + n I) system loses at most a few ulps per elimination step, so
# rtol = atol = 1e-4 relative to the result's scale bounds it for n <= 64
# with two orders of margin.  Integer outputs (pivots, permutations) are
# compared exactly on tie-free random data; LAPACK breaks a pivot tie by
# the first index (isamax), which is what XLA:CPU's getrf does as well --
# test_static_lu_pivot_ties pins that.

_LU_TOL = 1e-4


def _on(dev, f, *xs):
    with jax.default_device(dev):
        out = jax.jit(f)(*[jnp.asarray(x) for x in xs])
    return [np.asarray(t) for t in jax.tree.leaves(out)]


def _against_cpu(f, *xs, tol=_LU_TOL, nonfinite="mask"):
    """f on metal vs f on XLA:CPU.  Floats within tol relative to the
    result's finite scale; integers exactly.  `nonfinite`: "mask" -- the
    inf/nan positions must agree (a singular system divides through to the
    same places on both); "any" -- both must hold some non-finite value
    (NaN inputs: which entries a NaN reaches depends on the pivot order a
    LAPACK picks among NaN comparisons)."""
    got = _on(_metal_device(), f, *xs)
    want = _on(jax.devices("cpu")[0], f, *xs)
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want)):
        assert g.shape == w.shape and g.dtype == w.dtype, (i, g.shape, w.shape)
        if not np.issubdtype(g.dtype, np.inexact):
            np.testing.assert_array_equal(g, w, err_msg=f"out[{i}]")
            continue
        if nonfinite == "mask":
            np.testing.assert_array_equal(np.isfinite(g), np.isfinite(w),
                                          err_msg=f"out[{i}] finite mask")
            np.testing.assert_array_equal(np.isnan(g), np.isnan(w),
                                          err_msg=f"out[{i}] nan mask")
        else:
            assert (not np.all(np.isfinite(g))) == (not np.all(np.isfinite(w))), i
        ok = np.isfinite(g) & np.isfinite(w)
        if ok.any():
            scale = max(1.0, float(np.max(np.abs(w[ok]))))
            np.testing.assert_allclose(g[ok], w[ok], rtol=tol,
                                       atol=tol * scale, err_msg=f"out[{i}]")
    return got, want


def _wellcond(rng, shape, dtype=np.float32):
    a = rng.standard_normal(shape).astype(np.float32)
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.standard_normal(shape).astype(np.float32)
    n = shape[-1]
    return (a + n * np.eye(n, dtype=np.float32)).astype(dtype)


_LU_SHAPES = [(1, 1), (2, 2), (5, 5), (17, 17), (64, 64), (3, 5, 5),
              (2, 3, 4, 4), (1024, 4, 4), (0, 0), (2, 0, 0)]


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("shape", _LU_SHAPES, ids=str)
def test_static_lu_family_matches_cpu(shape, dtype):
    rng = np.random.default_rng(sum(shape) + 7)
    a = _wellcond(rng, shape, dtype) if shape[-1] else np.zeros(shape, dtype)
    b = rng.standard_normal(shape[:-1] + (3,)).astype(dtype)
    _against_cpu(jax.lax.linalg.lu, a)
    _against_cpu(jnp.linalg.solve, a, b)
    _against_cpu(jnp.linalg.inv, a)
    _against_cpu(jnp.linalg.det, a)
    _against_cpu(jnp.linalg.slogdet, a)
    _against_cpu(lambda a, b: jax.scipy.linalg.lu_solve(
        jax.scipy.linalg.lu_factor(a), b), a, b)


@pytest.mark.parametrize("trans", [0, 1, 2])
def test_static_lu_factor_lu_solve_trans(trans):
    rng = np.random.default_rng(trans)
    a = _wellcond(rng, (6, 6), np.complex64)
    b = rng.standard_normal((6, 2)).astype(np.complex64)
    _against_cpu(lambda a, b: jax.scipy.linalg.lu_solve(
        jax.scipy.linalg.lu_factor(a), b, trans=trans), a, b)


@pytest.mark.parametrize("shape", [(6, 4), (4, 6), (3, 7, 2), (2, 2, 7),
                                   (3, 0, 4), (2, 4, 0)], ids=str)
def test_static_lu_rectangular_and_empty(shape):
    a = np.random.default_rng(len(shape)).standard_normal(shape)
    _against_cpu(jax.lax.linalg.lu, a.astype(np.float32))
    _against_cpu(jax.scipy.linalg.lu, a.astype(np.float32))


@pytest.mark.parametrize("name,a", [
    ("zeros", np.zeros((3, 3), np.float32)),
    ("rank1", np.outer([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]).astype(np.float32)),
    ("zero-1x1", np.zeros((1, 1), np.float32)),
    ("batched", np.stack([np.eye(3, dtype=np.float32),
                          np.zeros((3, 3), np.float32)])),
])
def test_static_lu_singular_matches_cpu(name, a):
    # getrf's info > 0 is still a valid factorization (XLA returns it too);
    # what is built on it divides through the zero pivot to inf/nan in the
    # same places as XLA:CPU, and det/slogdet report 0 / (0, -inf).
    b = np.ones(a.shape[:-1] + (1,), np.float32)
    _against_cpu(jax.lax.linalg.lu, a)
    _against_cpu(jnp.linalg.solve, a, b)
    _against_cpu(jnp.linalg.inv, a)
    _against_cpu(jnp.linalg.det, a)
    _against_cpu(jnp.linalg.slogdet, a)


def _hilbert(n):
    i = np.arange(n)
    return (1.0 / (i[:, None] + i[None] + 1)).astype(np.float32)


def _rank2(n):
    r = np.random.default_rng(42)
    x = r.standard_normal((n, 2)).astype(np.float32)
    return (x @ r.standard_normal((2, n)).astype(np.float32)).astype(np.float32)


@pytest.mark.parametrize("name,a", [("hilbert10", _hilbert(10)),
                                    ("rank2-6x6", _rank2(6))])
def test_static_lu_near_singular_matches_cpu(name, a):
    # Ill-conditioned in f32 (cond(hilbert10) ~ 1e13, the rank-2 6x6 is
    # singular up to rounding): late pivots are chosen among rounding
    # noise, so only the SAME partial-pivoting getrf reproduces them.  Both
    # sides run Accelerate's, so pivots/permutation are compared exactly
    # and the factors to _LU_TOL.  The generic device LU (through 0.11.x)
    # chose DIFFERENT pivots than XLA:CPU here -- backward-stable all the
    # same (hilbert10 solve backward error 3.8e-9 vs CPU's 1.2e-8) -- so its
    # solve/inv differed from CPU's by up to 0.75 / 1.0 relative; what this
    # pins is parity of the pivoting.  Solutions of such systems are
    # rounding-dominated, so
    # solve/inv are held to a backward-error bound instead of to CPU's
    # digits: ||A x - b|| <= 1e-4 ||A|| ||x|| (CPU's own sits ~1e-7).
    lu_g, piv_g, perm_g = _on(_metal_device(), jax.lax.linalg.lu, a)
    lu_w, piv_w, perm_w = _on(jax.devices("cpu")[0], jax.lax.linalg.lu, a)
    np.testing.assert_array_equal(piv_g, piv_w)
    np.testing.assert_array_equal(perm_g, perm_w)
    np.testing.assert_allclose(lu_g, lu_w, rtol=_LU_TOL,
                               atol=_LU_TOL * float(np.max(np.abs(lu_w))))
    a64 = a.astype(np.float64)
    na = np.linalg.norm(a64, 2)
    b = np.ones((a.shape[0], 1), np.float32)
    for f, args, rhs in ((jnp.linalg.solve, (a, b), b),
                         (jnp.linalg.inv, (a,), np.eye(a.shape[0]))):
        (x,) = _on(_metal_device(), f, *args)
        if not np.all(np.isfinite(x)):
            (w,) = _on(jax.devices("cpu")[0], f, *args)
            np.testing.assert_array_equal(np.isfinite(x), np.isfinite(w))
            continue
        x64 = x.astype(np.float64)
        res = np.linalg.norm(a64 @ x64 - rhs, 2)
        assert res <= 1e-4 * na * np.linalg.norm(x64, 2) + 1e-30, (
            f.__name__, res, na, np.linalg.norm(x64, 2))


@pytest.mark.parametrize("where", ["entry", "column0", "inf"])
def test_static_lu_nonfinite_inputs(where):
    a = _wellcond(np.random.default_rng(9), (5, 5))
    if where == "entry":
        a[1, 2] = np.nan
    elif where == "column0":
        a[:, 0] = np.nan
    else:
        a[0, 0] = np.inf
    b = np.ones((5, 1), np.float32)
    for f, args in ((jnp.linalg.solve, (a, b)), (jnp.linalg.inv, (a,)),
                    (jnp.linalg.det, (a,)), (jnp.linalg.slogdet, (a,))):
        _against_cpu(f, *args, nonfinite="any")


@pytest.mark.parametrize("a", [
    np.array([[1.0, 2.0], [-1.0, 3.0]], np.float32),
    np.array([[2.0, 1.0, 1.0], [-2.0, 1.0, 3.0], [2.0, 5.0, 1.0]], np.float32),
    np.array([[1 + 1j, 0], [2, 1]], np.complex64),   # |re| + |im| ties
])
def test_static_lu_pivot_ties(a):
    # Equal-magnitude pivot candidates: LAPACK (i?amax) takes the first,
    # complex magnitudes measured as |re| + |im|; XLA:CPU's getrf agrees.
    _against_cpu(jax.lax.linalg.lu, a)


def test_static_lu_under_transformations():
    rng = np.random.default_rng(12)
    a = _wellcond(rng, (5, 5))
    b = rng.standard_normal((5, 2)).astype(np.float32)
    # grad / jvp
    _against_cpu(jax.grad(lambda a, b: jnp.linalg.solve(a, b).sum(),
                          argnums=(0, 1)), a, b)
    _against_cpu(jax.grad(lambda a: jnp.linalg.det(a)), a)
    _against_cpu(jax.grad(lambda a: jnp.linalg.slogdet(a)[1]), a)
    _against_cpu(jax.grad(lambda a: jnp.linalg.inv(a).sum()), a)
    _against_cpu(lambda a, t: jax.jvp(jax.lax.linalg.lu, (a,), (t,))[1][0],
                 a, np.ones_like(a))
    # vmap over 1..3 batch dimensions
    a3 = _wellcond(rng, (2, 2, 3, 4, 4))
    b3 = rng.standard_normal((2, 2, 3, 4, 1)).astype(np.float32)
    _against_cpu(jax.vmap(jnp.linalg.solve), a3[0, 0], b3[0, 0])
    _against_cpu(jax.vmap(jax.vmap(jax.vmap(jnp.linalg.solve))), a3, b3)
    _against_cpu(jax.vmap(jnp.linalg.inv, in_axes=1), a3[0])
    # inside a scan body and a while body
    _against_cpu(lambda a, bs: jax.lax.scan(
        lambda c, b: (c + jnp.linalg.solve(a, b[:, None]).sum(), None),
        0.0, bs)[0], a, rng.standard_normal((7, 5)).astype(np.float32))
    _against_cpu(lambda a: jax.lax.fori_loop(
        0, 3, lambda i, x: jnp.linalg.inv(x) * 0.5 + a, a), a)
    # expm (Pade + solve), tensorsolve, single-device pmap
    _against_cpu(jax.scipy.linalg.expm, (a * 0.05).astype(np.float32))
    t = (rng.standard_normal((2, 3, 6))
         + np.eye(6).reshape(2, 3, 6) * 4).astype(np.float32)
    _against_cpu(jnp.linalg.tensorsolve, t,
                 rng.standard_normal((2, 3)).astype(np.float32))
    _against_cpu(jax.pmap(jnp.linalg.solve), a[None], b[None])


@pytest.mark.parametrize("op", ["solve", "inv", "slogdet", "det"])
def test_static_lu_inside_shard_map_with_varying_operand(op):
    # jax's generic LU carries a fori_loop whose carry does not vary over
    # the mesh axis while the operand does: under shard_map that raised
    # "scan body function carry input and carry output must have equal
    # types" (TypeError) through 0.11.x and on main before this change.
    # The host call has no carry.
    from jax.sharding import Mesh, PartitionSpec as P
    metal = _metal_device()
    mesh = Mesh(np.array([metal]), ("i",))
    # n = 4: jax 0.12 computes det in closed form for a 2x2 or 3x3 (and a
    # 1x1 det through slogdet), slogdet for a 1x1 or 2x2, with no LU on the
    # path; 4 is the smallest order where both reach the LU.
    a = _wellcond(np.random.default_rng(13), (1, 4, 4))
    b = np.ones((1, 4), np.float32)
    body = {
        "solve": lambda a, b: jnp.linalg.solve(a, b[..., None])[..., 0],
        "inv": lambda a, b: jnp.linalg.inv(a)[:, 0],
        "slogdet": lambda a, b: b * jnp.linalg.slogdet(a)[1][:, None],
        "det": lambda a, b: b * jnp.linalg.det(a)[:, None],
    }[op]
    f = jax.shard_map(body, mesh=mesh, in_specs=(P("i"), P("i")),
                      out_specs=P("i"))
    with jax.default_device(metal):
        got = np.asarray(jax.jit(f)(jnp.asarray(a), jnp.asarray(b)))
    with jax.default_device(jax.devices("cpu")[0]):
        want = np.asarray(jax.jit(body)(jnp.asarray(a), jnp.asarray(b)))
    np.testing.assert_allclose(got, want, rtol=_LU_TOL, atol=_LU_TOL)


def _sm_cases():
    from jax.sharding import PartitionSpec as P
    lu = jax.lax.linalg.lu
    solve = jnp.linalg.solve
    rng = np.random.default_rng(17)
    a4 = _wellcond(rng, (1, 4, 4))
    b4 = rng.standard_normal((1, 4, 2)).astype(np.float32)
    return {
        # mesh-invariant matrix, varying right-hand side (and vice versa)
        "solve-a-inv-b-var": (solve, (P(), P("i")), P("i"),
                              (a4[0], b4[0])),
        "solve-a-var-b-inv": (solve, (P("i"), P()), P("i"), (a4, b4[0])),
        "lu-factors": (lambda a: lu(a)[0], (P("i"),), P("i"), (a4,)),
        "lu-pivots": (lambda a: lu(a)[1], (P("i"),), P("i"), (a4,)),
        "lu-perm": (lambda a: lu(a)[2], (P("i"),), P("i"), (a4,)),
        "expm": (jax.scipy.linalg.expm, (P("i"),), P("i"), (a4 * 0.1,)),
    }


@pytest.mark.parametrize("case", list(_sm_cases()))
def test_static_lu_inside_shard_map_mixed_operands(case):
    # The same TypeError hit every mix with one mesh-varying operand on the
    # LU's path, and lu / expm on their own; each must now match CPU's
    # shard_map of the same body.
    from jax.sharding import Mesh
    body, ins, out, xs = _sm_cases()[case]
    res = []
    for dev in (_metal_device(), jax.devices("cpu")[0]):
        mesh = Mesh(np.array([dev]), ("i",))
        f = jax.shard_map(body, mesh=mesh, in_specs=ins, out_specs=out)
        with jax.default_device(dev):
            res.append(np.asarray(jax.jit(f)(*[jnp.asarray(x) for x in xs])))
    got, want = res
    assert got.shape == want.shape and got.dtype == want.dtype
    if np.issubdtype(want.dtype, np.inexact):
        np.testing.assert_allclose(got, want, rtol=_LU_TOL, atol=_LU_TOL)
    else:
        np.testing.assert_array_equal(got, want)


def test_static_lu_export_names_the_host_call():
    # jax.export of a static solve carries the custom call (whose name is
    # in the loader's stable-targets set), not the unrolled device loop,
    # and the artifact runs.
    from jax import export
    _metal_device()
    spec = jax.ShapeDtypeStruct((4, 4), np.float32)
    e = export.export(jax.jit(jnp.linalg.solve), platforms=["metal"])(
        spec, spec)
    text = e.mlir_module()
    assert "metaljax_lu" in text and "stablehlo.while" not in text
    with jax.default_device(jax.devices("metal")[0]):
        x = np.eye(4, dtype=np.float32) * 2
        np.testing.assert_allclose(np.asarray(e.call(x, x)), np.eye(4),
                                   rtol=1e-6)


_ROUTING_CHILD = """
import sys, numpy as np, jax, jax.numpy as jnp
a = np.random.default_rng(0).standard_normal((100, 100)).astype(np.float32)
a += 100 * np.eye(100, dtype=np.float32)
with jax.default_device(jax.devices("metal")[0]):
    f = jax.jit(jnp.linalg.solve)
    np.asarray(f(a, a[:, :1]))
    print("@@WARM", file=sys.stderr, flush=True)
    np.asarray(f(a, a[:, :1]))
"""


def test_static_solve_runs_no_device_factorization_loop():
    # The routing itself: a value check cannot see it (both algorithms
    # agree to rounding).  jax's generic LU lowers to a while loop the
    # executor narrates ("while gate", a chunked loop of n trips) and runs
    # as ~5,800 dispatches at n=100; the host getrf is one host call with a
    # handful of permutation dispatches around it.
    import re
    from helpers import tape_of
    _metal_device()
    narr = tape_of(_ROUTING_CHILD, debug=True, env={"JAX_PLATFORMS": None})
    assert "while gate" not in narr and "chunked loop" not in narr, \
        narr[-3000:]
    warm = narr.split("@@WARM", 1)[1]
    d = [int(x) for x in re.findall(r"jit_solve:.*? dispatches=(\d+)", warm)]
    assert d and max(d) < 100, (d, warm[-2000:])


def _bits(x):
    x = np.asarray(x)
    if x.dtype == np.complex64:
        x = x.view(np.float32)
    return x.view(np.int32) if x.dtype == np.float32 else x


_SCALAR_SPECIALS = np.array(
    [0.0, -0.0, 2.5, -3.0, np.nan, -np.nan, np.inf, -np.inf, 1e-39, -1e-39,
     1e-45, 3.4e38], np.float32)


def test_lu_of_scalars_matches_cpu():
    # A static 1x1 LU lowers to plain device ops (lu = a, pivot 0,
    # permutation 0 -- what getrf returns for a scalar): zero, -0, NaN of
    # both signs, inf, subnormals included, bitwise, f32 and c64.
    a = _SCALAR_SPECIALS.reshape(-1, 1, 1)
    a = np.concatenate([a, _wellcond(np.random.default_rng(3),
                                     (4096, 1, 1))])
    rp, ip = np.meshgrid(_SCALAR_SPECIALS, _SCALAR_SPECIALS)
    c = np.empty(rp.shape, np.complex64)   # parts set directly: 1j * inf
    c.real, c.imag = rp, ip                # would make nan real parts
    c = np.concatenate([c.reshape(-1, 1, 1),
                        (a[12:] + 1j * a[12:][::-1]).astype(np.complex64)])
    for x in (a, c, a[:0], a[3]):
        got = _on(_metal_device(), jax.lax.linalg.lu, x)
        want = _on(jax.devices("cpu")[0], jax.lax.linalg.lu, x)
        for g, w in zip(got, want):
            assert g.shape == w.shape and g.dtype == w.dtype
            np.testing.assert_array_equal(_bits(g), _bits(w))


_LU_CALL = re.compile(r"\bmetaljax_lu\b")   # not ..._lu_pivots_to_permutation


def _lowered(f, *shapes):
    with jax.default_device(_metal_device()):
        return jax.jit(f).lower(*[jax.ShapeDtypeStruct(s, d)
                                  for s, d in shapes]).as_text()


def test_lu_1x1_lowers_to_device_ops():
    # The routing: a static 1x1 LU (any batch) has no host call, so a
    # program around it stays pure (one compiled graph; a 1x1 solve in a
    # scan body paid a host round trip per step otherwise); every other
    # shape, 1xn and nx1 included, keeps the host getrf.
    f32, c64 = np.float32, np.complex64
    lu = jax.lax.linalg.lu
    for f, shapes in [
            (lu, [((1, 1), f32)]),
            (lu, [((3, 2, 1, 1), c64)]),
            (lu, [((0, 1, 1), f32)]),
            (jnp.linalg.solve, [((1, 1), f32), ((1, 3), f32)]),
            (jnp.linalg.inv, [((8, 1, 1), f32)]),
            (jax.scipy.linalg.lu_factor, [((1, 1), c64)]),
            (jax.grad(lambda a: jnp.linalg.solve(a, jnp.ones(1)).sum()),
             [((1, 1), f32)])]:
        text = _lowered(f, *shapes)
        assert not _LU_CALL.search(text), (shapes, text[-2000:])
    # The zero pivots / permutation are computed from the operand, not
    # broadcast constants: a broadcast OUTPUT is an MLX view over one
    # element, which the executable materializes in a second eval (a
    # batched 1x1 lu measured 1.07-1.18x slower than main that way).
    for shape in ((1, 1), (16, 1, 1), (3, 2, 1, 1)):
        text = _lowered(lu, (shape, c64 if len(shape) == 4 else f32))
        assert "broadcast_in_dim" not in text, (shape, text[-2000:])
    for shape in ((2, 2), (1, 2), (2, 1), (4, 2, 2)):
        assert _LU_CALL.search(_lowered(lu, (shape, f32))), shape


def test_lu_1x1_symbolic_batch_export():
    # Symbolic BATCH, static 1x1 matrix: still the device ops (the zero
    # pivots computed from the operand's bits through a dynamic_reshape),
    # no host call in the
    # artifact, which round-trips through serialization and runs bitwise
    # equal to XLA:CPU.  A symbolic MATRIX dim keeps the host call even when
    # it is 1 at call time.
    from jax import export
    _metal_device()
    rng = np.random.default_rng(5)
    for poly, shape, dtype, host in [("b, 1, 1", (5, 1, 1), np.float32, False),
                                     ("b1, b2, 1, 1", (2, 3, 1, 1),
                                      np.complex64, False),
                                     ("b, m, m", (4, 1, 1), np.float32, True)]:
        x = rng.standard_normal(shape).astype(dtype)
        x[0] = np.nan
        outs = []
        for name in ("metal", "cpu"):
            with jax.default_device(jax.devices(name)[0]):
                e = export.export(jax.jit(jax.lax.linalg.lu),
                                  platforms=[name])(jax.ShapeDtypeStruct(
                                      export.symbolic_shape(poly), dtype))
                if name == "metal":
                    assert bool(_LU_CALL.search(e.mlir_module())) == host, poly
                    e = export.deserialize(e.serialize())
                outs.append([np.asarray(t) for t in e.call(x)])
        for g, w in zip(*outs):
            assert g.shape == w.shape and g.dtype == w.dtype, poly
            np.testing.assert_array_equal(_bits(g), _bits(w), err_msg=poly)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_lu_1x1_f64_declines_like_every_f64_program(dtype):
    # x64 mode: the 1x1 device-op branch is for f32 / c64 only (it bitcasts
    # the operand's parts to int32).  An f64 / c128 1x1 keeps the host call,
    # so the program declines at compile with the f64 policy's own message,
    # exactly as a 2x2 does -- not with a bitcast size error from the rule.
    metal = _metal_device()
    with jax.enable_x64():
        for shape in ((1, 1), (3, 1, 1), (2, 2)):
            x = jax.device_put(np.ones(shape, dtype), metal)
            with pytest.raises(Exception, match=r"element type"):
                jax.jit(jax.lax.linalg.lu)(x)


@pytest.mark.parametrize("donate", [False, True])
def test_lu_1x1_output_owns_its_storage(donate):
    # lu's factor IS the operand in the 1x1 lowering: the result must be
    # its own buffer (XLA's no-alias contract), the input intact and usable
    # when not donated, and repeated calls must agree.
    metal = _metal_device()
    a = _SCALAR_SPECIALS.reshape(-1, 1, 1)
    f = jax.jit(jax.lax.linalg.lu, donate_argnums=(0,) if donate else ())
    outs = []
    for _ in range(3):
        x = jax.device_put(a, metal)
        out = f(x)
        if donate:
            assert x.is_deleted()
        else:
            assert out[0].unsafe_buffer_pointer() != x.unsafe_buffer_pointer()
            out[0].delete()
            np.testing.assert_array_equal(_bits(x), _bits(a))
            np.testing.assert_array_equal(        # usable: a bit-exact op
                _bits(jax.jit(lambda t: t[::-1])(x)), _bits(a[::-1]))
            out = f(x)
        outs.append([np.asarray(t) for t in out])
    for o in outs:
        np.testing.assert_array_equal(_bits(o[0]), _bits(a))
        np.testing.assert_array_equal(o[1], np.zeros((len(a), 1), np.int32))
        np.testing.assert_array_equal(o[2], np.zeros((len(a), 1), np.int32))


def _pivot_cases():
    rng = np.random.default_rng(29)
    piv = _on(jax.devices("cpu")[0], lambda a: jax.lax.linalg.lu(a)[1],
              rng.standard_normal((5, 9, 9)).astype(np.float32))[0]
    return {
        "getrf": (piv, 9),
        "getrf-wider": (piv[:, :6], 9),
        "unbatched": (piv[0], 9),
        "multi-batch": (piv.reshape(5, 1, 9), 12),
        # pivots getrf never returns: negative (wrapping), past the end
        # (the read clamps, the write drops), far negative
        "garbage": (rng.integers(-14, 14, (64, 7)).astype(np.int32), 7),
        "garbage-wide": (rng.integers(-30, 30, (64, 5)).astype(np.int32), 9),
        "empty-k": (np.zeros((3, 0), np.int32), 4),
        "empty-m": (np.zeros((3, 0), np.int32), 0),
        "empty-batch": (np.zeros((0, 4), np.int32), 6),
    }


@pytest.mark.parametrize("case", ["getrf", "getrf-wider", "unbatched",
                                  "multi-batch", "garbage", "garbage-wide",
                                  "empty-k", "empty-m", "empty-batch"])
def test_lu_pivots_to_permutation_matches_cpu(case):
    # lax.linalg.lu_pivots_to_permutation runs on the host (it was jax's
    # generic k-trip device loop of gathers/scatters through 0.12.0's
    # development, 3.7-6.3 ms at n=100); XLA:CPU runs jax's generic rule,
    # so the host sweep must keep its index semantics exactly.
    piv, m = _pivot_cases()[case]
    f = lambda p: jax.lax.linalg.lu_pivots_to_permutation(p, m)
    _against_cpu(f, piv)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("trans", [0, 1, 2])
def test_lu_solve_matches_cpu(trans, dtype):
    rng = np.random.default_rng(31)
    a = _wellcond(rng, (3, 12, 12), dtype)
    b = rng.standard_normal((3, 12, 5)).astype(dtype)
    _against_cpu(lambda a, b: jax.scipy.linalg.lu_solve(
        jax.scipy.linalg.lu_factor(a), b, trans=trans), a, b)


_LU_SOLVE_CHILD = """
import sys, numpy as np, jax, jax.numpy as jnp, jax.scipy.linalg as jsl
a = np.random.default_rng(0).standard_normal((100, 100)).astype(np.float32)
a += 100 * np.eye(100, dtype=np.float32)
with jax.default_device(jax.devices("metal")[0]):
    fac = jsl.lu_factor(a)
    f = jax.jit(jsl.lu_solve)
    np.asarray(f(fac, a[:, :1]))
    print("@@WARM", file=sys.stderr, flush=True)
    np.asarray(f(fac, a[:, :1]))
"""


def test_lu_solve_runs_no_device_pivot_loop():
    # jsl.lu_solve's pivots-to-permutation was jax's generic fori_loop on
    # the device (a while loop of k = 100 trips here); it is a host call now.
    import re
    from helpers import tape_of
    _metal_device()
    narr = tape_of(_LU_SOLVE_CHILD, debug=True, env={"JAX_PLATFORMS": None})
    assert "while gate" not in narr and "chunked loop" not in narr, \
        narr[-3000:]
    warm = narr.split("@@WARM", 1)[1]
    d = [int(x) for x in re.findall(r"jit_lu_solve:.*? dispatches=(\d+)",
                                    warm)]
    assert d and max(d) < 100, (d, warm[-2000:])


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("flags", list(itertools.product([True, False],
                                                         repeat=5)),
                         ids=lambda f: "".join("LlTCU"[i] if v else "-"
                                               for i, v in enumerate(f)))
def test_triangular_solve_flag_matrix_matches_cpu(flags, dtype):
    # Every triangular solve (solve_triangular, cho_solve, lu_solve, the lu
    # jvp, jax's LU-based solve) takes the host's direct row-major CBLAS
    # arm; XLA:CPU calls Accelerate's trsm column-major, so the two round
    # differently (measured <= 2.6e-7 relative, c64) -- held to 1e-5.
    left, lower, trans, conj, unit = flags
    rng = np.random.default_rng(37)
    n = 7
    a = rng.standard_normal((3, n, n))
    bshape = (3, n, 4) if left else (3, 4, n)
    b = rng.standard_normal(bshape)
    if dtype == np.complex64:
        a = a + 1j * rng.standard_normal(a.shape)
        b = b + 1j * rng.standard_normal(b.shape)
    a = (a + n * np.eye(n)).astype(dtype)
    b = b.astype(dtype)
    _against_cpu(lambda a, b: jax.lax.linalg.triangular_solve(
        a, b, left_side=left, lower=lower, transpose_a=trans,
        conjugate_a=conj, unit_diagonal=unit), a, b, tol=1e-5)
