import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import check, run_metal, run_module, tape_of

rng = np.random.default_rng(1)
X = rng.standard_normal((3, 4, 5)).astype(np.float32)


@pytest.mark.parametrize("fn", [jnp.sum, jnp.max, jnp.min, jnp.prod, jnp.mean])
@pytest.mark.parametrize("axis", [None, 0, 2, (0, 1), (1, 2)])
def test_reduce(fn, axis):
    check(lambda x: fn(x, axis=axis), X, rtol=1e-4, atol=1e-5)


def test_keepdims():
    check(lambda x: jnp.sum(x, axis=1, keepdims=True), X, rtol=1e-4, atol=1e-5)


def test_bool_reduce():
    b = X > 0
    check(lambda x: jnp.all(x, axis=1), b)
    check(lambda x: jnp.any(x, axis=(0, 2)), b)


def test_softmax():
    check(lambda x: jax.nn.softmax(x, axis=-1), X, rtol=1e-5, atol=1e-6)


def test_logsumexp():
    check(lambda x: jax.scipy.special.logsumexp(x, axis=1), X, rtol=1e-5, atol=1e-6)


def test_norm():
    check(jnp.linalg.norm, X, rtol=1e-4, atol=1e-5)


def test_var_std():
    check(lambda x: jnp.var(x, axis=0), X, rtol=1e-4, atol=1e-5)


def test_argmax_argmin():
    check(lambda x: jnp.argmax(x, axis=1), X)
    check(lambda x: jnp.argmin(x, axis=0), X)
    check(lambda x: jnp.argmax(x, axis=-1), X)
    # ties resolve to the lowest index
    T = np.zeros((4, 6), np.float32)
    T[:, 2] = T[:, 4] = 7.0
    check(lambda x: jnp.argmax(x, axis=1), T)
    check(lambda x: jnp.argmin(x, axis=1), T)
    XI = (X * 100).astype(np.int32)
    check(lambda x: jnp.argmax(x, axis=2), XI)
    # max+argmax pair as sampling code uses it
    check(lambda x: (jnp.max(x, axis=1), jnp.argmax(x, axis=1)), X)


def test_reduce_precision():
    check(lambda x: jax.lax.reduce_precision(x, 8, 7), X)     # bf16 grid
    check(lambda x: jax.lax.reduce_precision(x, 5, 10), X)    # f16 grid
    check(lambda x: jax.lax.reduce_precision(x, 8, 12), X)    # generic f32


def test_empty_axis_reduce_returns_init():
    # MLX reducers crash on zero-size inputs; an empty fold = init value.
    check(lambda x: jnp.max(x, axis=1, initial=-1.0),
          np.zeros((3, 0), np.float32))
    check(lambda x: jnp.min(x, axis=1, initial=5.0),
          np.zeros((2, 0), np.float32))
    check(lambda x: jnp.sum(x, axis=0), np.zeros((3, 0), np.uint32))
    check(lambda x: jax.nn.softmax(x, axis=-1), np.zeros((2, 0), np.float32))


def test_argmax_argmin_nan_wins():
    # XLA/numpy: NaN wins argmax/argmin; first NaN's index is returned.
    x = np.array([0.0, np.nan], np.float32)
    check(lambda x: jnp.argmax(x), x)
    check(lambda x: jnp.argmin(x), np.array([3.0, np.nan, 1.0], np.float32))
    check(lambda x: (jnp.argmax(x, axis=1), jnp.argmin(x, axis=1)),
          np.array([[1.0, np.nan, 0.5], [2.0, 1.0, 3.0]], np.float32))


def test_popcnt_clz():
    x = np.array([0, 1, 7, 255, 2**31 - 1, -1], np.int32)
    check(lambda x: jax.lax.population_count(x), x)
    check(lambda x: jax.lax.clz(x), x)
    check(lambda x: jax.lax.population_count(x),
          np.array([255, 3], np.uint8))


def test_generic_reduce_bodies():
    x = np.array([0b1100, 0b1010, 0b0110], np.int32)
    check(lambda x: jnp.bitwise_and.reduce(x), x)
    check(lambda x: jnp.bitwise_or.reduce(x), x)
    check(lambda x: jnp.bitwise_xor.reduce(x), x)

    def min_with_index(v):
        def body(a, b):
            (av, ai), (bv, bi) = a, b
            pick = (av < bv) | ((av == bv) & (ai < bi))
            return jnp.where(pick, av, bv), jnp.where(pick, ai, bi)
        return jax.lax.reduce(
            (v, jnp.arange(v.shape[0], dtype=jnp.int32)),
            (jnp.inf, jnp.int32(2**31 - 1)), body, (0,))
    check(min_with_index, np.array([3.0, 1.0, 2.0, 1.0], np.float32))


def test_reduce_window_general():
    x = rng.standard_normal((2, 1, 8, 8)).astype(np.float32)
    from jax import lax
    check(lambda x: lax.reduce_window(x, -jnp.inf, lax.max,
                                      (1, 1, 2, 2), (1, 1, 2, 2), "VALID"), x)
    check(lambda x: lax.reduce_window(x, 0.0, lax.add,
                                      (1, 1, 3, 3), (1, 1, 1, 1), "SAME"), x,
          rtol=1e-5, atol=1e-6)
    check(lambda v: lax.cumlogsumexp(v),
          rng.standard_normal(9).astype(np.float32), rtol=1e-5, atol=1e-6)
    # select_and_scatter (pool backward), overlapping windows included
    check(jax.grad(lambda x: lax.reduce_window(
        x, -jnp.inf, lax.max, (1, 1, 3, 3), (1, 1, 1, 1), "SAME").sum()), x)


def test_reduce_window_dilated():
    # window_dilation makes the strided window view fold into a
    # non-unit-stride axis; MLX's reductions read the wrong elements
    # there (stale device memory in the tail) unless it is materialized.
    from jax import lax
    x2 = rng.standard_normal((4, 6)).astype(np.float32)
    x4 = rng.standard_normal((3, 2, 4, 6)).astype(np.float32)
    for op, iv in ((lax.max, -np.inf), (lax.min, np.inf), (lax.add, 0.0)):
        check(lambda v, op=op, iv=iv: lax.reduce_window(
            v, jnp.float32(iv), op, (1, 2), (1, 1), 'SAME', (1, 1), (1, 2)),
            x2)
        check(lambda v, op=op, iv=iv: lax.reduce_window(
            v, jnp.float32(iv), op, (1, 1, 2, 1), (1, 1, 1, 1),
            ((0, 1), (1, 0), (2, 3), (0, 2)), (2, 1, 3, 2), (1, 2, 2, 1)),
            x4)
    # non-monoid body: goes through the generic pairwise reduce
    check(lambda v: lax.reduce_window(
        v, jnp.float32(-np.inf), jnp.logaddexp, (1, 2), (1, 1), 'SAME',
        (1, 1), (1, 2)), x2, rtol=1e-5, atol=1e-6)


def test_select_and_scatter_bool():
    # PRED pooling gradients: jax emits an `or` scatter body for bool
    # (or == maximum); the handler previously accepted only `add`.
    import numpy as np
    from jax._src.internal_test_util import test_harnesses
    hs = [h for h in test_harnesses.all_harnesses
          if h.fullname.startswith("select_and_scatter_add_dtypes_shape_bool")]
    assert hs, "harness renamed upstream"
    hrng = np.random.RandomState(42)
    for h in hs:
        check(h.dyn_fun, *h.dyn_args_maker(hrng))


# --------------------------------------------------------------------------
# Non-identity inits.  jax's own reductions always pass the body's identity;
# lax.reduce / lax.reduce_window take any init, and jnp.max / jnp.min /
# lax.cummax / lax.cummin of an int1 pass the PREDICATE bounds (iinfo(int1)
# is -1..0, i.e. true..false), which are not the identities of pred max/min.
# XLA:CPU's answer there is not the StableHLO spec's: its simplifier folds a
# same-element-count reduce (and a rank-0 reduce_window) into a reshape and
# drops the init, and its reduce_window reads nothing at a padded or
# base-dilated position, folding the init once.  jax-CPU parity is the bar,
# so these pin CPU's answers (measured on jax 0.12.0.1,
# ~/.cache/metaljax-bench/logs/jax0120/int1/fixround/probe_init-cpu.log).

import ml_dtypes  # noqa: E402
from jax import lax  # noqa: E402

F = np.float32
_X4 = np.array([-3., -1., -2., 4.], F)
_C4 = (np.array([1, 2, 3, 4], F)
       + 1j * np.array([.5, -1, 2, 0], F)).astype(np.complex64)


def _red(init, op, dims):
    return lambda v: lax.reduce(v, init, op, dims)


def _rw(init, op, wd, pad, **kw):
    return lambda v: lax.reduce_window(v, init, op, wd, (1,) * len(wd), pad,
                                       **kw)


@pytest.mark.parametrize("fn,x", [
    # every reduced dim of extent 1, or none reduced: a reshape, init dropped
    (_red(F(5), lax.max, (0,)), np.array([1.], F)),
    (_red(F(5), lax.add, ()), F(2.)),
    (_red(F(5), lax.add, ()), np.ones((2, 3), F)),
    (_red(F(5), lax.add, (0,)), _X4[None]),
    (_red(F(5), lax.add, (1,)), _X4[:, None]),
    (_red(F(5), lax.add, (0, 2)), _X4[None, :, None]),
    (_red(np.int32(3), lax.mul, (0,)), np.array([[2, 4]], np.int32)),
    (_red(np.True_, lax.max, (0,)), np.array([False])),
    (_red(np.True_, lax.bitwise_or, (0,)), np.array([[False, True]])),
    (_red(np.False_, lax.bitwise_and, (0,)), np.array([True])),
    (_red(F(5), lambda a, b: a * 2 + b, (0,)), np.array([1.], F)),
    # (a loop carry folds on the integers; an f32 carry is computed, and its
    # fold declines: test_unit_add_window_decline_cost)
    (lambda v: lax.fori_loop(
        0, 3, lambda i, c: lax.reduce(c[None], np.int32(5), lax.max, (0,)),
        v), np.int32(1)),
    (_red(ml_dtypes.bfloat16(5), lax.max, (0,)),
     np.array([1.], ml_dtypes.bfloat16)),
    (_red(np.float16(-5), lax.min, (0,)), np.array([1.], np.float16)),
    # an init that would overflow int8 if it were folded in
    (_red(np.int8(100), lax.add, (0,)), np.array([[100, -3]], np.int8)),
    # the emulated types: a float8 grid over the argument (CPU's x, where
    # 0.11.9's max with the init gave 1s), an int4 over a computed value
    # (wrapping v + v; 0.11.9 added the 1) -- ~/.cache/metaljax-bench/logs/
    # jax0120/int1-review5b-regression/logs/probe_emul-*.log
    (_red(ml_dtypes.float8_e4m3fn(1), lax.max, (0,)),
     np.array([[-0., .001953125, .5, 1., 448.]], F).astype(
         ml_dtypes.float8_e4m3fn)),
    (lambda v: lax.reduce((v + v)[:, None], ml_dtypes.int4(1), lax.add,
                          (1,)),
     np.array([-8, 7, 0, 1], np.int32).astype(ml_dtypes.int4)),
    # fewer result elements: the init is folded in once, as ever
    (_red(F(5), lax.add, (0,)), _X4),
    (_red(F(5), lax.add, (0, 1)), _X4[None]),
    (_red(F(5), lax.add, (0,)), np.zeros((0,), F)),
    (_red(F(5), lax.add, (1,)), np.zeros((0, 1), F)),
], ids=["max-1", "add-rank0", "add-nodims", "add-1x4", "add-4x1",
        "add-1x4x1", "i32-mul-1x2", "bool-max-1", "bool-or-1x2",
        "bool-and-1", "generic-body-1", "in-while-body", "bf16-max-1",
        "f16-min-1", "i8-add-1x2", "f8e4m3fn-max1-1x5", "i4-add1-computed",
        "control-add-4", "control-add-1x4-all", "control-empty",
        "control-empty-0x1"])
def test_reduce_same_count_drops_init(fn, x):
    check(fn, x)


def test_reduce_same_count_runtime_init():
    # An init passed as an argument is dropped the same way: the fold is
    # decided by the shapes, not by the init's value.
    check(lambda v, i: lax.reduce(v, i, lax.add, (0,)), _X4[None], F(7))
    check(lambda v, i: lax.reduce(v, i, lax.max, (1,)), _X4[:, None], F(9))


def _bits(a):
    a = np.ascontiguousarray(np.asarray(a))
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32,
                   8: np.uint64}[a.dtype.itemsize])


def _check_bits(f, *args):
    """Metal vs CPU, BITWISE: a -0 or a denormal must survive as CPU's does
    (assert_allclose cannot tell -0 from +0)."""
    got = run_metal(f, *args)
    with jax.default_device(jax.devices("cpu")[0]):
        want = [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape, (g, w)
        np.testing.assert_array_equal(_bits(g), _bits(w),
                                      err_msg=f"{g} vs {w}")


_NZ = np.array([-0., 1., -0.], F)
_DEN = np.array([1e-40, -0., -1e-41], F)


@pytest.mark.parametrize("fn,x", [
    # jax's OWN identity-init reductions over a unit dim of the program
    # argument (moved: v[None], v[:, None], a slice): XLA:CPU makes them a
    # reshape, so a -0 stays -0 and a denormal stays itself.  0.11.9 computed
    # sum + 0 and gave +0 / flushed the denormal.  Over a COMPUTED or
    # constant float operand the fold declines and 0.11.9's sum + 0 is kept
    # (test_unit_reduce_of_computed_operand: CPU's x can differ from
    # Metal's there, and 0.11.9 matched it).
    (lambda v: jnp.sum(v[None], axis=0), _NZ),
    (lambda v: jnp.sum(v[:, None], axis=1), _NZ),
    (lambda v: jnp.sum(v[:1]), _NZ),
    (lambda v: jnp.mean(v[None], axis=0), _NZ),
    (lambda v: jnp.sum(v[None], axis=0), _DEN),
    # ...and a window of one element everywhere over the argument:
    # jnp.cumsum over a length-1 axis, a 1-wide sum window -- x itself, as
    # XLA:CPU's 1x1-window rule gives it on f32 (a product is outside that
    # rule: CPU computes 1 * x, which keeps the -0 too).
    (lambda v: jnp.cumsum(v), np.array([-0.], F)),
    (lambda v: jnp.cumsum(v, axis=1), np.full((3, 1), -0., F)),
    (_rw(0., lax.add, (1,), ((0, 0),)), np.array([-0., 1.], F)),
    (_rw(1., lax.mul, (1,), ((0, 0),)), np.array([-0., 1.], F)),
    (_rw(-np.inf, lax.max, (1, 1), ((0, 0), (0, 0))), _NZ[None]),
    # a non-identity init over a unit window is body(init, x), on CPU too
    (_rw(1., lax.add, (1,), ((0, 0),)), np.array([-0., 1., -1.], F)),
], ids=["sum-1x3", "sum-3x1", "sum-slice1", "mean-1x3", "sum-denormal",
        "cumsum-len1", "cumsum-3x1", "win1-add-0", "win1-mul-1",
        "win1x1-max-ninf", "control-win1-add-1"])
def test_unit_reduce_keeps_signed_zero(fn, x):
    _check_bits(fn, x)


# The unit-dim reduce fold hands back Metal's x; on a COMPUTED float operand
# that can differ from CPU's x where 0.11.9's x + 0 on Metal matched it: MLX's
# max returns its second operand on a signed-zero tie (jnp.clip / maximum /
# x * (x > 0) of a -0 give -0 on Metal, +0 on CPU, and -0 + 0 is +0), CPU
# flushes a denormal that Metal's tan / log1p / max / min keep (and Metal's
# add flushes), and XLA turns an R1 constant equal to 0, 1, ... into an iota
# (+0).  0.11.9 matched CPU on every row below; rounds 3-5 folded them all
# (~/.cache/metaljax-bench/logs/jax0120/int1-review5-semantics/
# worse-rows.txt; the bf16 and non-identity-init rows in
# int1/round5/r5b/probe-logs/probe_r5b_more-*.log).  The fold now declines
# for every float or complex operand that is not the program argument
# moved, whatever the body: a max with a +0 init, computed as 0.11.9 did,
# turns Metal's -0 into CPU's +0 where the fold kept it.
_RX = {
    "f32-nz": np.array([[-0.], [-0.], [.5]], F),
    "f32-den": np.array([[1e-40], [3e-40], [.5]], F),
    "f16-nz": np.array([[-0.], [-0.], [.5]], np.float16),
    "bf16-nz": np.array([[-0.], [-0.], [.5]], ml_dtypes.bfloat16),
}


@pytest.mark.parametrize("fn,x", [
    (lambda x: jnp.sum(jnp.clip(x, 0, 1), -1), _RX["f32-nz"]),
    (lambda x: jnp.sum(jnp.clip(x, 0), -1), _RX["f32-nz"]),
    (lambda x: jnp.mean(jnp.maximum(0., x), -1), _RX["f32-nz"]),
    (lambda x: jnp.einsum("ij->i", x * (x > 0)), _RX["f32-nz"]),
    (lambda x: jax.vmap(jnp.sum)(jnp.clip(x, 0, 1)), _RX["f32-nz"]),
    (lambda x: jnp.sum(jnp.maximum(0., x), -1, keepdims=True),
     _RX["f32-nz"]),
    (lambda x: jnp.sum(jnp.clip(x, 0, 1), -1), _RX["f16-nz"]),
    (lambda x: jnp.mean(x * (x > 0), -1), _RX["f16-nz"]),
    (lambda x: jnp.sum(jnp.tan(x), -1), _RX["f32-den"]),
    (lambda x: jnp.sum(jnp.log1p(x), -1), _RX["f32-den"]),
    (lambda x: jnp.sum(jnp.minimum(0., x), -1), _RX["f32-den"]),
    (lambda x: jnp.einsum("ij->i", jnp.clip(x, 0)), _RX["f32-den"]),
    (lambda x: (jnp.sum(jnp.array([[-0.], [1.]], F), 1), x), _RX["f32-nz"]),
    (lambda x: (jnp.sum(jnp.array([[-0.], [1.], [2.], [3.]],
                                  np.float16), 1), x), _RX["f32-nz"]),
    (lambda x: (jnp.sum(jnp.array([-0., 1.], F)[
        jnp.array([0, 1, 0, 0])][:, None], 1), x), _RX["f32-nz"]),
    (lambda x: (jnp.sum(jnp.array([[-0.], [1.], [-0.]], F)[0:2], 1), x),
     _RX["f32-nz"]),
    (lambda x: jnp.sum(jnp.clip(x, 0, 1), -1), _RX["bf16-nz"]),
    (lambda x: lax.reduce(jnp.maximum(F(0), x), F(0), lax.max, (1,)),
     _RX["f32-nz"]),
    (lambda x: lax.reduce(jnp.tan(x), F(0), lax.max, (1,)), _RX["f32-den"]),
    (lambda x: lax.reduce(jnp.clip(x, 0, 1), np.float16(0), lax.max, (1,)),
     _RX["f16-nz"]),
    # controls: the argument moved still folds (CPU's x, kept -0 / denormal;
    # a non-identity init dropped, as XLA:CPU drops it)
    (lambda x: jnp.sum(x, -1), _RX["f32-nz"]),
    (lambda x: jnp.einsum("ij->i", x), _RX["f32-den"]),
    (lambda x: lax.reduce(x, np.float16(0), lax.add, (1,)), _RX["f16-nz"]),
    (lambda x: lax.reduce(x, F(0), lax.max, (1,)), _RX["f32-nz"]),
], ids=["f32-sum-clip01", "f32-sum-clip0", "f32-mean-relu", "f32-einsum-mask",
        "f32-vmap-sum-clip", "f32-sum-keep-relu", "f16-sum-clip01",
        "f16-mean-mask", "f32-sum-tan-denormal", "f32-sum-log1p-denormal",
        "f32-sum-min0-denormal", "f32-einsum-clip-denormal",
        "f32-sum-iota-const", "f16-sum-iota-const4", "f32-sum-gather-const",
        "f32-sum-slice-const", "bf16-sum-clip01", "f32-reduce-max-init0-relu",
        "f32-reduce-max-init0-tan-denormal", "f16-reduce-max-init0-clip",
        "control-f32-sum-arg", "control-f32-einsum-arg-denormal",
        "control-f16-reduce-add-arg", "control-f32-reduce-max-init0-arg"])
def test_unit_reduce_of_computed_operand(fn, x):
    _check_bits(fn, x)


# The same for a RANK-0 reduce_window, which XLA:CPU hands back as its
# operand whatever the body (rounds 3-5 folded it on every operand): over a
# computed float scalar CPU's x can differ from Metal's where 0.11.9's
# body(init, x) matched it (~/.cache/metaljax-bench/logs/jax0120/int1/
# round5/r5b/probe-logs/probe_r5b_more-*.log, group R0).
def _rw0(init, op):
    return lambda v: lax.reduce_window(v, init, op, (), (), "VALID")


@pytest.mark.parametrize("fn,s", [
    (lambda s: (_rw0(F(0), lax.add)(jnp.tan(s)), s), F(1e-40)),
    (lambda s: (_rw0(F(0), lax.add)(jnp.maximum(F(0), s)), s), F(-0.)),
    (lambda s: (_rw0(F(0), lax.add)(jnp.maximum(F(0), s)), s), F(-1e-40)),
    (lambda s: (_rw0(F(1), lax.mul)(jnp.tan(s)), s), F(1e-40)),
    (lambda s: (_rw0(np.float16(0), lax.add)(
        jnp.maximum(np.float16(0), s)), s), np.float16(-0.)),
    # controls: the argument still folds, a non-identity init dropped
    (lambda s: (_rw0(F(0), lax.add)(s), s), F(-0.)),
    (lambda s: (_rw0(F(1), lax.add)(s), s), F(1e-40)),
    # ...and an INTEGER or predicate operand folds whatever it is, computed
    # values included: CPU's x (its rank-0 rule drops the init), where
    # 0.11.9 computed body(init, x) -- 6, 249 and False below, 0.11.9 11,
    # 242 and True (~/.cache/metaljax-bench/logs/jax0120/
    # int1-review5b-regression/logs/probe_int_rank0-*.log)
    (lambda s: _rw0(np.int32(5), lax.add)(s * 2), np.int32(3)),
    (lambda s: _rw0(np.uint8(2), lax.mul)(s - np.uint8(1)), np.uint8(250)),
    (lambda s: _rw0(np.True_, lax.bitwise_or)(~s), np.True_),
], ids=["f32-add-tan-denormal", "f32-add-relu-nz", "f32-add-relu-negden",
        "f32-mul-tan-denormal", "f16-add-relu-nz", "control-f32-add-arg",
        "control-f32-add1-arg-denormal", "i32-add5-of-computed",
        "u8-mul2-of-computed", "bool-or-true-of-computed"])
def test_rank0_window_of_computed_operand(fn, s):
    _check_bits(fn, s)


# A fold whose result has the bf16 program argument's own shape -- a rank-0
# window over the scalar argument, a reduce with no dims -- is a same-shape
# reshape of the argument, which the output-copy rule de-aliases with
# `fresh_copy`.  That must move the bits: through the jax-0.12 port's base a
# bf16 select there flushed a denormal (0x0001 -> 0x0000) and canonicalized
# a NaN (sNaN 0x7f81 -> 0x7fc0) where XLA:CPU's reshape keeps them, worse
# than 0.11.9, whose body(-0, x) matched CPU
# (~/.cache/metaljax-bench/logs/jax0120/int1-review5c-semantics/
# probe_s5c_bf16.py).  runtime/dtypes.cc `bitwise_where` moves floats as the
# unsigned integers of their width, which makes the fold a move.  The
# identity rows are the same copy without a fold.
_BF16_FWD = {n: np.array(b, np.uint16).view(ml_dtypes.bfloat16)
             for n, b in (("den", 0x0001), ("negden", 0x8003),
                          ("snan", 0x7F81), ("negqnan", 0xFFC0))}


@pytest.mark.parametrize("form", ["rank0-window", "reduce-no-dims",
                                  "reduce-no-dims-2x2", "identity"])
@pytest.mark.parametrize("val", sorted(_BF16_FWD))
def test_bf16_same_shape_fold_is_a_move(form, val):
    b = _BF16_FWD[val]
    init = lambda: -jnp.zeros((), ml_dtypes.bfloat16)  # noqa: E731
    if form == "rank0-window":
        _check_bits(lambda t: lax.reduce_window(t, init(), lax.add, (), (),
                                                "VALID"), b[()])
    elif form == "reduce-no-dims":
        _check_bits(lambda t: lax.reduce(t, init(), lax.add, ()), b[()])
    elif form == "reduce-no-dims-2x2":
        u2 = np.array([b, ml_dtypes.bfloat16(1.), b, ml_dtypes.bfloat16(-0.)],
                      ml_dtypes.bfloat16).reshape(2, 2)
        _check_bits(lambda t: lax.reduce(t, init(), lax.add, ()), u2)
    else:
        _check_bits(lambda t: t, b[()])


def test_unit_reduce_of_computed_operand_under_mesh():
    # ...the same under set_mesh of an Explicit and an Auto one-device mesh
    # (~/.cache/metaljax-bench/logs/jax0120/int1-review5-semantics/logs/
    # probe_rv5_mesh-*.log).
    for kw in ({"explicit": True}, {"auto": True}):
        _check_bits_mesh(lambda m: lambda x: jnp.sum(jnp.maximum(0., x), -1),
                         _RX["f32-nz"], **kw)
        _check_bits_mesh(lambda m: lambda x: jnp.sum(jnp.tan(x), -1),
                         _RX["f32-den"], **kw)


# ...but only where XLA:CPU's 1x1-window rule fires and simplifies to x.
# XLA:CPU computes bf16 and float8_e8m0fnu in f32 and the other floats
# narrower than 16 bits in f16 BEFORE its simplifier sees the window (float
# normalization; ~/.cache/metaljax-bench/logs/jax0120/
# int1-review4-regression/cpu_e8m0.log), so the rule does not
# match there and CPU computes init op x in the wider type: -0 + 0 is +0,
# and FTZ flushes a bf16 denormal even through a max.  A window DILATION
# turns the rule off on every type, even for a one-element window.  These
# rows are the round-3 unit-window fold's regressions (0.11.9 matched CPU on
# every one; ~/.cache/metaljax-bench/logs/jax0120/int1/round4/
# probe_unit-*.log has the whole dtype x kind table).  The operand is made
# INSIDE the program (u[:, None]), so the bf16 no-alias output copy of a
# forwarded argument cannot mask a row.
_BF16_ZD = np.array([0x8000, 0x0001, 0x8003, 0x0040, 0x3F80],
                    np.uint16).view(ml_dtypes.bfloat16)   # -0, denormals, 1
_NZ4 = np.array([-0., 1., -0., 2.], F)


def _len1(cum, **kw):
    return lambda u: cum(u[:, None], axis=1, **kw)


def _rw1(init, op, **kw):
    return lambda u: lax.reduce_window(u[:, None], init, op, (1, 1), (1, 1),
                                       "VALID", **kw)


@pytest.mark.parametrize("fn,x", [
    (_len1(lax.cumsum), _BF16_ZD),
    (_len1(lax.cumsum, reverse=True), _BF16_ZD),
    (_len1(lax.cummax), _BF16_ZD),
    (_len1(lax.cummin, reverse=True), _BF16_ZD),
    (_rw1(ml_dtypes.bfloat16(0), lax.add), _BF16_ZD),
    (_rw1(ml_dtypes.bfloat16(-np.inf), lax.max), _BF16_ZD),
    (_len1(lax.cumsum), _NZ4.astype(ml_dtypes.float8_e4m3fn)),
    (_len1(lax.cumsum), _NZ4.astype(ml_dtypes.float8_e5m2)),
    (_len1(lax.cumsum), _NZ4.astype(ml_dtypes.float8_e3m4)),
    (_len1(lax.cumsum), _NZ4.astype(ml_dtypes.float8_e4m3)),
    (_len1(lax.cumsum), _NZ4.astype(ml_dtypes.float4_e2m1fn)),
    (_rw1(ml_dtypes.float8_e5m2(0), lax.add),
     _NZ4.astype(ml_dtypes.float8_e5m2)),
    (_rw(0., lax.add, (1,), ((0, 0),), window_dilation=(2,)), _NZ4[:2]),
    (_rw(np.float16(0), lax.add, (1,), ((0, 0),), window_dilation=(2,)),
     _NZ4.astype(np.float16)),
    (_rw(np.complex64(0), lax.add, (1,), ((0, 0),), window_dilation=(2,)),
     _NZ4.astype(np.complex64)),
    (lambda u: lax.reduce_window(u[None], F(0), lax.add, (1, 1), (1, 1),
                                 "VALID", window_dilation=(2, 3)), _NZ4),
    # controls -- the fold is CPU's answer here and still taken (see
    # test_unit_reduce_is_a_reshape): f32 / f16 / complex64 sums, f16
    # products, maxima, the integers
    (_len1(lax.cumsum), _NZ4),
    (_len1(lax.cumsum), _NZ4.astype(np.float16)),
    (_len1(lax.cumsum), _NZ4.astype(np.complex64)),
    (_len1(lax.cummax), np.array([-0., 1e-40, -1e-41, 1.], F)),
    (_len1(lax.cumprod), np.array([0x8000, 0x0001, 0x8003, 0x3C00],
                                  np.uint16).view(np.float16)),
    (_len1(lax.cummin), _NZ4.astype(ml_dtypes.float8_e4m3fn)),
    (_len1(lax.cumsum), np.array([-3, 0, 7], np.int32)),
], ids=["bf16-cumsum", "bf16-cumsum-rev", "bf16-cummax", "bf16-cummin-rev",
        "bf16-win1x1-add", "bf16-win1x1-max", "f8e4m3fn-cumsum",
        "f8e5m2-cumsum", "f8e3m4-cumsum", "f8e4m3-cumsum", "f4e2m1fn-cumsum",
        "f8e5m2-win1x1-add", "f32-win1-wdil2", "f16-win1-wdil2",
        "c64-win1-wdil2", "f32-win1x1-wdil23",
        "control-f32-cumsum", "control-f16-cumsum", "control-c64-cumsum",
        "control-f32-cummax-denormal", "control-f16-cumprod-denormal",
        "control-f8e4m3fn-cummin", "control-i32-cumsum"])
def test_unit_window_follows_cpu_upcast(fn, x):
    _check_bits(fn, x)


# ...and not for a float or complex SUM whose operand XLA:CPU may see as the
# broadcast of a scalar computed at run time: HandleReduceWindow's
# "cumsum-like reduce-window on broadcasted constants" block runs before the
# 1x1 rule and returns early for a non-constant scalar, so CPU computes
# 0 + x (-0 -> +0, FTZ flushes an f32 denormal).  jnp.full of a traced value
# and the transpose of a sum under a length-1 cumsum (its cotangent is a
# broadcast scalar) are the jax spellings.  0.11.9 matched CPU on every
# non-control row below; round 4 on none, round 4b not on the rows its model
# of XLA missed (~/.cache/metaljax-bench/logs/jax0120/
# int1-review4b-semantics/probe_r4b*.log and int1-review4b-regression/
# probe_gap*.log).  The fold now declines unless metal_lowering.cc's
# FoldIsCpuInput holds -- the program argument moved
# (~/.cache/metaljax-bench/logs/jax0120/int1/round5/cpu_forms5.log, and the
# 3-way probe tables in int1/round5/table3-*.log and int1/round5/r5b/
# table3-*.log).
_NZ3 = np.array([-0., -0., 1.], F)
_DEN3 = np.array([1e-40, -1e-41, 1.], F)


def _bc0(cum=lax.cumsum, shape=(4, 1)):
    return lambda u: cum(jnp.broadcast_to(u[0], shape), axis=1)


@pytest.mark.parametrize("fn,args", [
    (_bc0(), (_NZ3,)),
    (_bc0(), (_DEN3,)),
    (_bc0(), (_NZ3.astype(np.float16),)),
    (_bc0(), (np.array([complex(-0., -0.), 1.], np.complex64),)),
    (_bc0(lambda v, axis: lax.cumsum(v, axis=axis, reverse=True)), (_NZ3,)),
    (lambda u: lax.reduce_window(jnp.broadcast_to(u[0], (2, 3)), F(0),
                                 lax.add, (1, 1), (1, 1), "VALID"), (_NZ3,)),
    (lambda s: jnp.cumsum(jnp.full((3, 1), s), axis=1), (F(-0.),)),
    (lambda u, ct: jax.vjp(lambda v: jnp.sum(jnp.cumsum(v[:, None], axis=1)),
                           u)[1](ct), (np.array([1., 2., 3.], F), F(-0.))),
    (lambda u, k: jax.grad(
        lambda v: k * jnp.sum(jnp.cumsum(v[:, None], axis=1)))(u),
     (np.array([1., 2., 3.], F), F(-0.))),
    (lambda u: lax.cumsum(u[0] * jnp.ones((4, 1), F), axis=1), (_NZ3,)),
    (lambda u: lax.cumsum(jnp.broadcast_to(u[0], (4, 1)) * 2, axis=1),
     (_NZ3,)),
    (lambda u: lax.cumsum(jnp.where(u[2] > 0, jnp.broadcast_to(u[0], (4, 1)),
                                    u[1]), axis=1), (_NZ3,)),
    (lambda u: lax.cumsum(jnp.broadcast_to(u[0], (1, 4)).T, axis=1),
     (_NZ3,)),
    (lambda u: lax.cumsum(jnp.broadcast_to(u[0], (6, 1))[1:4], axis=1),
     (_NZ3,)),
    (lambda u: lax.cumsum(lax.broadcast_in_dim(u[0:1], (4, 1), (1,)),
                          axis=1), (_NZ3,)),
    (lambda h: lax.cumsum(jnp.broadcast_to(h[0], (4, 1)).astype(F), axis=1),
     (_NZ3.astype(np.float16),)),
    # ...and forms a model of XLA's simplifier missed (round 4b): an XLA
    # rewrite drops the program argument and leaves the broadcast
    (lambda u: lax.cumsum(jnp.where(jnp.ones((3, 1), bool),
                                    jnp.broadcast_to(u[0], (3, 1)),
                                    u[:, None]), axis=1), (_NZ3,)),
    (lambda u: lax.cumsum(jnp.concatenate(
        [jnp.broadcast_to(u[0], (4, 1)), u[:, None]])[:4], axis=1), (_NZ3,)),
    (lambda u: lax.cumsum(lax.dynamic_update_slice(
        u[:, None], jnp.broadcast_to(u[0], (3, 1)), (0, 0)), axis=1),
     (_NZ3,)),
    # ...and a COMPUTED operand on which Metal and CPU disagree among the
    # denormals: CPU's tan flushes a positive denormal to +0, Metal's keeps
    # it, and 0.11.9's 0 + x on Metal flushed it too (the fold showed it)
    (lambda u: lax.cumsum(jnp.tan(u[:, None]), axis=1),
     (np.array([1e-40, 2e-40, 1.], F),)),
    # controls: CPU's 1x1 rule fires and returns x, and the fold is taken
    # (a one-element operand, a max, vmap's unbatched argument, the program
    # argument moved: itself, transposed, captured by a cond branch)
    (_bc0(shape=(1, 1)), (_NZ3,)),
    (lambda u: lax.cumsum(jnp.broadcast_to(u[0], (4, 1))[:1], axis=1),
     (_NZ3,)),
    (_bc0(lax.cummax), (_DEN3,)),
    (lambda s, i: jax.vmap(lambda s, i: jnp.cumsum(s[None]),
                           in_axes=(None, 0))(s, i),
     (F(-0.), np.arange(4, dtype=F))),
    (lambda u: lax.cumsum(u[:, None], axis=1), (_NZ3,)),
    (lambda u: lax.cumsum(u.reshape(1, 3).T, axis=1), (_NZ3,)),
    (lambda u: lax.cond(u[2] != 7, lambda: lax.cumsum(u[:, None], axis=1),
                        lambda: u[:, None]), (_NZ3,)),
], ids=["f32-bcast", "f32-bcast-denormal", "f16-bcast", "c64-bcast",
        "f32-bcast-rev", "f32-win1x1-bcast", "full-traced", "vjp-sum-ct",
        "grad-scaled-sum", "scalar-times-ones", "bcast-times-2",
        "where-call", "transpose-bcast", "slice-bcast", "bcast-unit-dims",
        "convert-of-f16-bcast", "select-const-pred-drops-arg",
        "slice-of-concat", "dus-overwrites-arg", "tan-of-denormal-arg",
        "control-one-element", "control-one-element-slice-of-bcast",
        "control-cummax-denormal",
        "control-vmap-unbatched", "control-argument",
        "control-argument-transposed", "control-argument-in-cond"])
def test_unit_add_window_of_runtime_broadcast(fn, args):
    _check_bits(fn, *args)


# Every other spelling of a uniform operand the round-4b model of XLA missed
# (int1 round-4b reviews: probe_r4b*.log, probe_gap*.log), on each element
# type the fold covers: unit dims inserted by a broadcast ([:, None],
# expand_dims), tile / repeat / stack of one value, a broadcast of a
# one-element array, outer, nested elementwise chains, and elementwise ops
# outside any hand list (tan, reduce_precision, chlo erf / atan, compare as
# a where predicate, clip).  Each matched CPU on 0.11.9.
_U3 = {
    "f32-nz": np.array([-0., -0., 1.], F),
    "f32-den": np.array([1e-40, 1e-40, 1.], F),
    "f16-nz": np.array([-0., -0., 1.], np.float16),
    "c64-nz": np.array([complex(-0., -0.), complex(-0., -0.), 1.],
                       np.complex64),
}


def _b4(u):
    return jnp.broadcast_to(u[0], (4, 1))


def _rp(v):
    e, m = (5, 10) if v.dtype == np.float16 else (8, 23)
    return lax.reduce_precision(v, exponent_bits=e, mantissa_bits=m)


_UNIFORM = {   # name -> (operand of u, real types only)
    "bcast-rank1[:, None]": (lambda u: jnp.broadcast_to(u[0], (4,))[:, None],
                             False),
    "expand_dims": (lambda u: jnp.expand_dims(jnp.broadcast_to(u[0], (4,)),
                                              1), False),
    "tile": (lambda u: jnp.tile(u[:1], 4)[:, None], False),
    "tile-2d": (lambda u: jnp.tile(u[:1, None], (4, 1)), False),
    "repeat": (lambda u: jnp.repeat(u[:1], 4)[:, None], False),
    "stack": (lambda u: jnp.stack([u[0]] * 4)[:, None], False),
    "bcast-of-u[:1,None]": (lambda u: jnp.broadcast_to(u[:1, None], (4, 1)),
                            False),
    "outer": (lambda u: jnp.outer(jnp.ones(4, u.dtype), u[:1]), False),
    "(b*2)*3": (lambda u: (_b4(u) * 2) * 3, False),
    "b**3": (lambda u: _b4(u) ** 3, False),
    "tanh(b)*3": (lambda u: jnp.tanh(_b4(u)) * 3, False),
    "b*u1*u2": (lambda u: _b4(u) * u[1] * u[2], False),
    "tan(b)": (lambda u: jnp.tan(_b4(u)), True),
    "reduce_precision(b)": (lambda u: _rp(_b4(u)), True),
    "erf(b)": (lambda u: lax.erf(_b4(u)), True),
    "atan(b)": (lambda u: jnp.arctan(_b4(u)), True),
    "where(b>=0,b,1)": (lambda u: jnp.where(_b4(u) >= 0, _b4(u), 1), True),
    "clip(b)": (lambda u: jnp.clip(_b4(u), -1, 1), True),
}
# Not here: clip of a -0 broadcast, where CPU happens to return x (a cost,
# pinned below), and complex outer, where XLA removes ones * x and Metal
# computes the complex product (DIFF on every binary: the algebraic class).
_UNIFORM_ROWS = [(f, d) for f, (_, real) in _UNIFORM.items() for d in _U3
                 if not (real and d.startswith("c64"))
                 and (f, d) not in {("clip(b)", "f32-nz"), ("clip(b)", "f16-nz"),
                                    ("outer", "c64-nz")}]


@pytest.mark.parametrize("form,data", _UNIFORM_ROWS,
                         ids=[f"{d}-{f}" for f, d in _UNIFORM_ROWS])
def test_unit_add_window_of_uniform_forms(form, data):
    op = _UNIFORM[form][0]
    _check_bits(lambda u: lax.cumsum(op(u), axis=1), _U3[data])


# Nor over a CONSTANT: round 5 folded "constants XLA folds" and Metal's
# run-time value of one is not always CPU's -- XLA folds max(0., full(-0.))
# and clip of it with IEEE semantics (+0; MLX's max gives -0), and turns an R1
# constant equal to 0, 1, ... into an iota (+0) -- the gather table
# [-0., 1.] here, a unit window over an R1 constant, and the fold's own
# result once constant folding makes it an R1 literal (a reshape, a
# concatenate, a stack) -- even through moves alone.  0.11.9's 0 + x
# matched CPU on every row (~/.cache/metaljax-bench/logs/jax0120/
# int1-review5-semantics/worse-rows.txt, group B; int1/round5/r5b/
# probe-logs/probe_r5b_const-*.log).
def _w1(v):
    return lax.reduce_window(v, jnp.zeros((), v.dtype), lax.add,
                             (1,) * v.ndim, (1,) * v.ndim, "VALID")


def _cs1(v):
    return lax.cumsum(v, axis=v.ndim - 1)


_CONST = {   # name -> operand(dtype)
    "max(0,full-0)": lambda dt: jnp.maximum(dt(0), jnp.full((4, 1), -0., dt)),
    "clip(full-0)": lambda dt: jnp.clip(jnp.full((4, 1), -0., dt), 0, 1),
    "max(0,dense[-0,1])": lambda dt: jnp.maximum(
        dt(0), jnp.array(np.array([[-0.], [1.]], dt))),
    "gather(const)": lambda dt: jnp.array(np.array([-0., 1.], dt))[
        jnp.array([0, 1, 0, 0])][:, None],
}
_CONST_ROWS = [(w, c, d) for w in ("cumsum", "win1x1") for c in _CONST
               for d in ("f32", "f16")]


@pytest.mark.parametrize("win,form,dt", _CONST_ROWS,
                         ids=[f"{d}-{w}-{c}" for w, c, d in _CONST_ROWS])
def test_unit_add_window_of_constant(win, form, dt):
    dt = {"f32": F, "f16": np.float16}[dt]
    w = {"cumsum": _cs1, "win1x1": _w1}[win]
    _check_bits(lambda u: (w(_CONST[form](dt)), u), _NZ3)


_LIT_ROWS = {
    "R1-[-0,1,2]": lambda dt: _w1(jnp.array(np.array([-0., 1., 2.], dt))),
    "R1-[-0,1]": lambda dt: _w1(jnp.array(np.array([-0., 1.], dt))),
    "reshape-of-[-0,1]": lambda dt: _cs1(
        jnp.array(np.array([[-0.], [1.]], dt))).reshape(-1),
    "concat-full-0": lambda dt: jnp.concatenate(
        [_cs1(jnp.full((1, 1), -0., dt)).ravel(), jnp.array([1., 2.], dt)]),
    "stack-full-0": lambda dt: jnp.stack(
        [_w1(jnp.full((1, 1), -0., dt))[0, 0], jnp.array(1., dt)]),
}
_LIT_IDS = [(r, d) for r in _LIT_ROWS for d in ("f32", "f16", "c64")]


@pytest.mark.parametrize("row,dt", _LIT_IDS,
                         ids=[f"{d}-{r}" for r, d in _LIT_IDS])
def test_unit_add_window_of_constant_literal(row, dt):
    dt = {"f32": F, "f16": np.float16, "c64": np.complex64}[dt]
    _check_bits(lambda u: (_LIT_ROWS[row](dt), u), _NZ3)


# ...nor over a constant XLA:CPU does NOT fold: it expands cholesky and
# triangular_solve into while loops, which constant folding skips, so the
# broadcast of a scalar computed from them is a run-time broadcast to CPU's
# HandleReduceWindow (0 + x, -0 -> +0).  Round 5's "folded constant" test
# took any region-free stablehlo op; through jax, cholesky's tril mask
# (an iota) hid it, so the module is hand-written
# (~/.cache/metaljax-bench/logs/jax0120/int1-review5-regression/
# probe_rv5raw-*.log).
_LINALG_HEAD = """module @m {
func.func public @main(%u: tensor<2xf32>) -> (tensor<4x1xf32>, tensor<4x1xf32>) {
"""
_LINALG_OPS = {
    "cholesky": """  %k = stablehlo.constant dense<[[4.0]]> : tensor<1x1xf32>
  %ch = stablehlo.cholesky %k, lower = true : tensor<1x1xf32>
  %r = stablehlo.reshape %ch : (tensor<1x1xf32>) -> tensor<f32>
""",
    "triangular_solve": """  %k = stablehlo.constant dense<[[2.0]]> : tensor<1x1xf32>
  %y = stablehlo.constant dense<[[4.0]]> : tensor<1x1xf32>
  %ch = "stablehlo.triangular_solve"(%k, %y) {left_side = true, lower = true, unit_diagonal = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
  %r = stablehlo.reshape %ch : (tensor<1x1xf32>) -> tensor<f32>
""",
}
_LINALG_TAIL = """  %m = stablehlo.constant dense<-0.0> : tensor<f32>
  %p = stablehlo.multiply %r, %m : tensor<f32>
  %b = stablehlo.broadcast_in_dim %p, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
  %z = stablehlo.constant dense<0.0> : tensor<f32>
  %w = "stablehlo.reduce_window"(%b, %z) ({
  ^bb0(%a: tensor<f32>, %c: tensor<f32>):
    %s = stablehlo.add %a, %c : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) {window_dimensions = array<i64: 1, 1>} : (tensor<4x1xf32>, tensor<f32>) -> tensor<4x1xf32>
  return %w, %b : tensor<4x1xf32>, tensor<4x1xf32>
}
}
"""


def _module_on(dev, code, arrays):
    from jax._src.lib import xla_client as xc
    exe = dev.client.compile_and_load(code.encode(), [dev],
                                      xc.CompileOptions())
    outs = exe.execute([jax.device_put(np.asarray(a), dev) for a in arrays])
    return [np.asarray(o) for o in outs]


@pytest.mark.parametrize("op", list(_LINALG_OPS))
def test_unit_add_window_of_host_linalg_constant(op):
    from helpers import metal_device
    code = _LINALG_HEAD + _LINALG_OPS[op] + _LINALG_TAIL
    args = [np.zeros(2, F)]
    want = _module_on(jax.devices("cpu")[0], code, args)
    got = _module_on(metal_device(), code, args)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(_bits(g), _bits(w),
                                      err_msg=f"{g} vs {w}")


# The same under sharding annotations: lax.with_sharding_constraint and
# jax.sharding.reshard, and everything traced under jax.set_mesh of an
# EXPLICIT-axes mesh, which wraps values in sdy.sharding_constraint.
# XLA:CPU's ShardingRemover strips them before it simplifies; the lowering
# aliases them, and now looks through them -- in both directions: the
# program argument under them still folds (CPU returns x there too).
def _check_bits_mesh(make_f, *args, explicit=False, auto=False):
    """`explicit` / `auto`: traced and run under jax.set_mesh of a one-device
    mesh of that axis type; neither: a plain jit (the mesh only for make_f)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    def run(dev):
        jax.clear_caches()
        kw = ({"axis_types": (AxisType.Explicit,)} if explicit else
              {"axis_types": (AxisType.Auto,)} if auto else {})
        m = jax.sharding.Mesh(np.array([dev]), ("x",), **kw)
        f = make_f(m)
        with jax.default_device(dev):
            if not (explicit or auto):
                return [np.asarray(x) for x in
                        jax.tree.leaves(jax.jit(f)(*args))]
            with jax.set_mesh(m):
                xs = [jax.device_put(a, NamedSharding(
                    m, P(*([None] * np.ndim(a))))) for a in args]
                return [np.asarray(x) for x in
                        jax.tree.leaves(jax.jit(f)(*xs))]

    from helpers import metal_device
    got, want = run(metal_device()), run(jax.devices("cpu")[0])
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape, (g, w)
        np.testing.assert_array_equal(_bits(g), _bits(w),
                                      err_msg=f"{g} vs {w}")


def _wsc(v, m):
    from jax.sharding import NamedSharding, PartitionSpec as P
    return lax.with_sharding_constraint(v, NamedSharding(m, P()))


_MESH_ROWS = {
    # name -> (make_f(mesh), args, explicit)
    "wsc(bcast)": (lambda m: lambda u: lax.cumsum(_wsc(_b4(u), m), axis=1),
                   (_NZ3,), False),
    "wsc(bcast)-f16": (lambda m: lambda u: lax.cumsum(_wsc(_b4(u), m),
                                                      axis=1),
                       (_NZ3.astype(np.float16),), False),
    "wsc(bcast*2*3)": (lambda m: lambda u: lax.cumsum(
        _wsc(_b4(u) * 2 * 3, m), axis=1), (_NZ3,), False),
    "set_mesh-bcast": (lambda m: _bc0(), (_NZ3,), True),
    "set_mesh-bcast-denormal": (lambda m: _bc0(), (_DEN3,), True),
    "set_mesh-bcast-c64": (lambda m: _bc0(), (
        np.array([complex(-0., -0.), 1.], np.complex64),), True),
    "set_mesh-full-traced": (lambda m: lambda s: jnp.cumsum(
        jnp.full((3, 1), s), axis=1), (F(-0.),), True),
    "set_mesh-vjp-sum-ct": (lambda m: lambda u, ct: jax.vjp(
        lambda v: jnp.sum(jnp.cumsum(v[:, None], axis=1)), u)[1](ct),
        (np.array([1., 2., 3.], F), F(-0.)), True),
    "set_mesh-grad-scaled-sum": (lambda m: lambda u, k: jax.grad(
        lambda v: k * jnp.sum(jnp.cumsum(v[:, None], axis=1)))(u),
        (np.array([1., 2., 3.], F), F(-0.)), True),
    "set_mesh-reshard(bcast)": (lambda m: lambda u: lax.cumsum(
        jax.sharding.reshard(_b4(u), jax.sharding.PartitionSpec()), axis=1),
        (_NZ3,), True),
    # controls: the program argument, under the annotations, folds
    "control-wsc(argument)": (lambda m: lambda u: lax.cumsum(
        _wsc(u[:, None], m), axis=1), (_NZ3,), False),
    "control-set_mesh-argument": (lambda m: lambda u: lax.cumsum(
        u[:, None], axis=1), (_NZ3,), True),
}


@pytest.mark.parametrize("row", list(_MESH_ROWS))
def test_unit_add_window_under_sharding(row):
    make_f, args, explicit = _MESH_ROWS[row]
    _check_bits_mesh(make_f, *args, explicit=explicit)


# The sum's unit-window fold also needs the one zero init XLA:CPU drops:
# +0 bit for bit, each part +0 on a complex64 (HandleAdd's IsAll(0)
# compares bits).  For any other zero CPU keeps add(x, init) and computes it
# -- always for a mixed-sign complex zero, and for a -0 init over a 1-D
# window of ONE element, where FTZ flushes a denormal -- which 0.11.9's
# windowed arm matched and rounds 3-5b's fold did not
# (~/.cache/metaljax-bench/logs/jax0120/int1/round5/r5c/probe-logs/
# probe_r5c_cinit-*.log and probe_r5c_neg0-*.log;
# int1-review5b-semantics/logs/probe_s5b_cinit-*.log).  A Python or numpy
# scalar init reaches XLA as +0 (jax canonicalizes it); a jnp array built
# inside jit keeps its zero.  Each row is one element of the program
# argument.
_D40 = float(np.float32(1e-40))   # an f32 denormal
_ZERO = {"+0": 0., "-0": -0., "(+0,+0)": complex(0., 0.),
         "(-0,-0)": complex(-0., -0.), "(-0,+0)": complex(-0., 0.),
         "(+0,-0)": complex(0., -0.)}


def _zwin(init, form):
    def f(x):
        v = x[:, None] if form == "col" else x
        k = jnp.asarray(np.asarray(_ZERO[init], x.dtype))
        return lax.reduce_window(v, k, lax.add, (1,) * v.ndim,
                                 (1,) * v.ndim, "VALID")
    return f


@pytest.mark.parametrize("init,form,x", [
    ("(-0,+0)", "1d", complex(1., -0.)),
    ("(-0,+0)", "1d", complex(0., -0.)),
    ("(-0,+0)", "col", complex(_D40, -_D40)),
    ("(-0,+0)", "col", complex(_D40, _D40)),
    ("(+0,-0)", "1d", complex(-0., 0.)),
    ("(+0,-0)", "col", complex(-0., _D40)),
    ("(-0,-0)", "1d", complex(_D40, _D40)),
    ("(-0,-0)", "1d", complex(_D40, 0.)),
    ("-0", "1d", _D40),
    # controls: a +0 init still folds -- the -0 parts and the denormals kept
    # as XLA:CPU keeps them (0.11.9 computed x + 0)
    ("(+0,+0)", "1d", complex(1., -0.)),
    ("(+0,+0)", "col", complex(-0., -0.)),
    ("(+0,+0)", "1d", complex(_D40, -_D40)),
    ("+0", "1d", _D40),
    ("+0", "col", -0.),
], ids=["c64-mixed-1d-one", "c64-mixed-1d-zero", "c64-mixed-col-den",
        "c64-mixed-col-den2", "c64-mixed2-1d-zero", "c64-mixed2-col-den",
        "c64-neg0-1d-den", "c64-neg0-1d-den-real", "f32-neg0-1d-den",
        "control-c64-pos0-1d-one", "control-c64-pos0-col-neg0",
        "control-c64-pos0-1d-den", "control-f32-pos0-1d-den",
        "control-f32-pos0-col-neg0"])
def test_unit_add_window_zero_init(init, form, x):
    dt = np.complex64 if isinstance(x, complex) else F
    _check_bits(_zwin(init, form), np.array([x], dt))


# What declining costs (strict xfails, pinned): forms where XLA:CPU returns
# x -- its 1x1 rule, its rank-0 rule or its same-count reduce rule fires
# first -- while the fold, unable to rule out a run-time scalar broadcast, a
# computed x or a literal CPU canonicalizes, declines and computes 0.11.9's
# body(init, x): uniform forms, the argument through elementwise ops (even
# with constants only; a where= mask; the f32 convert jax wraps an f16 sum
# in), a loop carry, constants, and a reduce or rank-0 window over any of
# those -- a non-identity init included -- and (round 5c) a sum window
# with a zero init other than +0.  Round 5 folded every row from
# "sum-unit-dim-argument-times-2" on, round 5b the last two.  Measured on
# CPU in
# ~/.cache/metaljax-bench/logs/jax0120/int1/round5/cpu_forms5.log (the
# expanding broadcast in int1/round4b/cpu_forms.log, clip in
# int1/round5/probe-logs/probe_r4b-*.log, the zero inits in
# int1/round5/r5c/table3-*.log, the rest in int1/round5/r5b/table3-*.log).
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the unit-window / unit-dim fold declines where CPU "
                   "returns x (0.11.9's answer)")
@pytest.mark.parametrize("fn,args", [
    (lambda u: lax.cumsum(lax.broadcast_in_dim(u[0:1], (4, 1), (0,)),
                          axis=1), (_NZ3,)),
    (lambda u, s: lax.cumsum(u[:, None] * s[0], axis=1),
     (_NZ3, np.ones(1, F))),
    (lambda u: lax.cumsum(u[:, None] + jnp.broadcast_to(u[0], (3, 1)),
                          axis=1), (_NZ3,)),
    (lambda u: lax.cond(u[2] != 7, lambda v: lax.cumsum(v, axis=1),
                        lambda v: v, jnp.broadcast_to(u[0], (4, 1))),
     (_NZ3,)),
    (lambda u: lax.cumsum(jnp.clip(_b4(u), -1, 1), axis=1), (_NZ3,)),
    (lambda u: lax.cumsum(jnp.clip(_b4(u), -1, 1), axis=1),
     (_NZ3.astype(np.float16),)),
    (lambda u: lax.cumsum(jnp.maximum(u[:, None] * 2, -1.), axis=1),
     (_NZ3,)),
    (lambda u: lax.cumsum(jnp.where(u[:, None] <= 0, u[:, None], 1.),
                          axis=1), (_NZ3,)),
    (lambda u: lax.fori_loop(0, 3, lambda i, c: lax.cumsum(c, axis=1),
                             u[:, None]), (_NZ3,)),
    (lambda u: lax.fori_loop(0, 3, lambda i, c: lax.cumsum(c * 2, axis=1),
                             jnp.broadcast_to(u[0], (4, 1))), (_NZ3,)),
    (lambda u: jnp.sum(u[:, None] * 2, axis=1), (_NZ3,)),
    (lambda u: jnp.sum(jnp.broadcast_to(u[0], (4, 1)), axis=1), (_NZ3,)),
    (lambda v: lax.fori_loop(
        0, 3, lambda i, c: lax.reduce(c[None], F(5), lax.max, (0,)), v),
     (F(1.),)),
    (lambda u: (lax.cumsum(jnp.full((4, 1), -0., F), axis=1), u), (_NZ3,)),
    (lambda u: (lax.cumsum(jnp.broadcast_to(-jnp.zeros((), F), (4, 1)),
                           axis=1), u), (_NZ3,)),
    (lambda u: (lax.cumsum(jnp.array(np.array([[-0.], [1.]], F)), axis=1),
                u), (_NZ3,)),
    (lambda u: (jnp.sum(jnp.array(np.array([[1.], [-0.]], F)), axis=1), u),
     (_NZ3,)),
    (lambda u: jnp.sum(u[:, None], axis=1), (_NZ3.astype(np.float16),)),
    (lambda u: jnp.sum(u[:, None], axis=1, where=u[:, None] == u[:, None]),
     (_NZ3,)),
    (lambda s: (_rw0(F(0), lax.add)(s * 2), s), (F(-0.),)),
    # round 5c: a sum window with a -0 init over the argument, in a shape
    # where CPU's codegen does fold x + -0 to x (test_unit_add_window_zero_init
    # has the one where it does not): the computed add flushes the denormal.
    # (The complex64 and f16 rows of this shape, xfails through 0.12.0 only
    # because the baked -0 init lost its sign, pass since the -0 init rides
    # in a buffer: test_unit_add_window_neg0_init_col.)
    (_zwin("-0", "col"), (np.array([-0., _D40], F),)),
], ids=["expanding-bcast", "argument-times-runtime-scalar",
        "argument-plus-bcast", "bcast-into-cond-branch", "clip-bcast-f32",
        "clip-bcast-f16", "argument-times-2", "argument-where",
        "loop-carry", "loop-carry-times-2", "sum-unit-dim-argument-times-2",
        "sum-unit-dim-of-bcast", "reduce-max-init5-in-while-body",
        "full-const", "folded-const", "dense-const", "sum-unit-dim-dense-const",
        "f16-sum-unit-dim-argument-upcast", "sum-unit-dim-where-mask",
        "rank0-window-argument-times-2", "f32-neg0-init-window-argument"])
def test_unit_add_window_decline_cost(fn, args):
    _check_bits(fn, *args)


# The fold declines a -0 init and computes x + init; where no element is a
# denormal the GPU's add then matches CPU's fold to x bit for bit, signed
# zeros included -- the -0 init is never baked into kernel source
# (metal_lowering.cc `RoundTripsAsLiteral`: a -0.0 literal let the Metal
# compiler drop the add, and the MLX of 0.12.0 baked it as +0).  An f16
# denormal is an f32 normal, so the f16 row's 6e-8 survives the add.  (The
# f16 row was 0.12.0's measured uniformity cost, 43 rows in
# ~/.cache/metaljax-bench/logs/jax0120/int1-review5c-regression/
# f16-cost-rows.log; those rows have not been re-measured here.)
@pytest.mark.parametrize("init,x", [
    ("(-0,-0)", np.array([complex(1., -0.), complex(-0., -0.)], np.complex64)),
    ("-0", np.array([-0., 6e-8], np.float16)),
], ids=["c64-neg0-init-window-argument", "f16-neg0-init-window-argument"])
def test_unit_add_window_neg0_init_col(init, x):
    _check_bits(_zwin(init, "col"), x)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the unit-window fold declines over a constant "
                   "where CPU returns x (0.11.9's answer)")
@pytest.mark.parametrize("row", ["wsc", "set_mesh"])
def test_unit_add_window_decline_cost_under_sharding(row):
    # A constant under a sharding annotation: the fold's walk
    # (SeeThroughCalls) steps through the annotation, and the constant then
    # declines as it does without one.
    if row == "wsc":
        _check_bits_mesh(lambda m: lambda u: (lax.cumsum(
            _wsc(jnp.full((4, 1), -0., F), m), axis=1), u), _NZ3)
    else:
        _check_bits_mesh(lambda m: lambda u: (lax.cumsum(
            jnp.full((4, 1), -0., F), axis=1), u), _NZ3, explicit=True)


# The unit-window fold reproduces XLA:CPU's 1x1-window rule, whose pattern
# reads the body -- `Match(root, AddAnyOrder(Parameter(0), Parameter(1)))`
# -- as it stands once XLA:CPU has stripped its SHARDING annotations.  An
# optimization_barrier in the body is still there for it (XLA:CPU expands
# barriers only after scheduling), the rule does not fire, and CPU computes
# 0 + x: a -0 comes back +0 and an f32 denormal flushed.  So the fold
# declines on such a body and the windowed arm computes 0 + x too, as
# 0.11.9 and main did.  (The port onto main's BinaryBodyOp, which looks
# through EVERY alias, folded these: 18 rows worse than 0.11.9 in
# ~/.cache/metaljax-bench/logs/jax0120/int1port/review1-fidelity/logs/
# probe_fid_optbar-*.log.)  No NaN data: the accepted NaN exception.
_ob = lax.optimization_barrier
_OB_BODIES = {
    "ob(a+b)": lambda a, b: _ob(a + b),
    "ob(a)+b": lambda a, b: _ob(a) + b,
    "ob((a,b))": lambda a, b: (lambda t: t[0] + t[1])(_ob((a, b))),
    "ob(ob(a)+ob(b))": lambda a, b: _ob(_ob(a) + _ob(b)),
}
_OB_DATA = {
    "f32": np.array([-0., _D40, -_D40, 1.], F),
    "f16": np.array([-0., 6e-8, -6e-8, 2.], np.float16),
    "c64": np.array([complex(-0., -0.), complex(_D40, -_D40),
                     complex(-_D40, 1.), complex(1., -0.)], np.complex64),
}


@pytest.mark.parametrize("dt", list(_OB_DATA))
@pytest.mark.parametrize("form", ["win1", "win1x1"])
@pytest.mark.parametrize("body", list(_OB_BODIES))
def test_unit_add_window_body_barrier(body, form, dt):
    b = _OB_BODIES[body]

    def f(x):
        v = x if form == "win1" else x[:, None]
        return lax.reduce_window(v, jnp.zeros((), v.dtype), b, (1,) * v.ndim,
                                 (1,) * v.ndim, "VALID")
    _check_bits(f, _OB_DATA[dt])


# ... while a body jax wraps in sharding annotations still folds: under
# jax.set_mesh of an Explicit mesh, with the argument sharded P('x'), jax
# puts sdy.sharding_constraint on a LAMBDA body's arguments and result,
# which XLA:CPU strips before its 1x1-window rule (and the same-count reduce
# rule ignores the body).  The port reaches these folds through main's alias
# readers (r5c's MonoidBodyOp took exactly `op(a, b); return` and declined
# the windows; 0.11.9 and main compute 0 + x).
# ~/.cache/metaljax-bench/logs/jax0120/int1port/review1-fidelity/logs/
# probe_fid_mesh-*.log.
def _check_bits_sharded(f, x):
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    def run(dev):
        jax.clear_caches()
        m = jax.sharding.Mesh(np.array([dev]), ("x",),
                              axis_types=(AxisType.Explicit,))
        with jax.default_device(dev), jax.set_mesh(m):
            xs = jax.device_put(x, NamedSharding(
                m, P("x", *([None] * (x.ndim - 1)))))
            return [np.asarray(t) for t in jax.tree.leaves(jax.jit(f)(xs))]

    from helpers import metal_device
    got, want = run(metal_device()), run(jax.devices("cpu")[0])
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape, (g, w)
        np.testing.assert_array_equal(_bits(g), _bits(w),
                                      err_msg=f"{g} vs {w}")


_SHARDED_DATA = {
    "f32": np.array([-0., _D40, -_D40], F)[:, None],
    "f16": np.array([-0., 6e-8, -6e-8], np.float16)[:, None],
}


@pytest.mark.parametrize("dt", list(_SHARDED_DATA))
@pytest.mark.parametrize("form,body", [
    ("window", "lambda+"), ("reduce", "lambda+"), ("window", "lax.add")],
    ids=["window-lambda", "reduce-lambda", "window-lax.add"])
def test_unit_add_fold_under_explicit_mesh_body(form, body, dt):
    b = (lambda a, c: a + c) if body == "lambda+" else lax.add
    if form == "window":
        f = lambda t: lax.reduce_window(t, jnp.zeros((), t.dtype), b, (1, 1),
                                        (1, 1), "VALID")
    else:
        f = lambda t: lax.reduce(t, jnp.zeros((), t.dtype), b, (1,))
    _check_bits_sharded(f, _SHARDED_DATA[dt])


# A child frame inherits the enclosing splices (the lowering's inline_ops_,
# main 27a1bdf): a nested-jit callee's argument CAPTURED by a cond or switch
# branch resolves through the call to the program argument, and the folds
# fire there as at top level -- CPU inlines the callee and simplifies the
# branch the same way.  New with the port (neither parent had it: r5c's
# walk stopped at the branch, 0.11.9 and main compute 0 + x); measured in
# ~/.cache/metaljax-bench/logs/jax0120/int1port/review1-regression/
# probe-logs/probe_rv1_port-*.log group K and review1-fidelity/logs/
# probe_fid_optbar-*.log group B.  test_folds_through_nested_branches has
# the tapes.
_KDATA = {
    "f32": np.array([-0., _D40, -_D40, 2.], F),
    "c64": _OB_DATA["c64"],
}


def _zwin1(v):
    return lax.reduce_window(v, jnp.zeros((), v.dtype), lax.add,
                             (1,) * v.ndim, (1,) * v.ndim, "VALID")


_KROWS = {
    # name -> (inner(x, k), k)
    "cond-sum1": (lambda x, p: lax.cond(
        p, lambda: jnp.sum(x[:, None], 1), lambda: -x), True),
    "cond-cumsum1": (lambda x, p: lax.cond(
        p, lambda: jnp.cumsum(x[:, None], 1), lambda: -x[:, None]), True),
    "cond-win1": (lambda x, p: lax.cond(
        p, lambda: _zwin1(x), lambda: x * 2), True),
    "cond-win1x1": (lambda x, p: lax.cond(
        p, lambda: _zwin1(x[:, None]), lambda: x[:, None] * 2), True),
    "switch-sum1-0": (lambda x, i: lax.switch(i, [
        lambda: jnp.sum(x[:, None], 1), lambda: jnp.sum(x[::-1][:, None], 1),
        lambda: -x]), 0),
    "switch-sum1-1": (lambda x, i: lax.switch(i, [
        lambda: jnp.sum(x[:, None], 1), lambda: jnp.sum(x[::-1][:, None], 1),
        lambda: -x]), 1),
    "switch-cumsum1-1": (lambda x, i: lax.switch(i, [
        lambda: -x[:, None], lambda: jnp.cumsum(x[::-1][:, None], 1)]), 1),
    "jit>cond>jit-sum1": (lambda x, p: lax.cond(
        p, lambda: jax.jit(lambda y: jnp.sum(y[:, None], 1))(x),
        lambda: -x), True),
}


def _krun(row, dt):
    inner, k = _KROWS[row]
    inner = jax.jit(inner)
    k = np.bool_(k) if isinstance(k, bool) else np.int32(k)
    _check_bits(lambda u, q: inner(u, q), _KDATA[dt], k)


@pytest.mark.parametrize("dt", list(_KDATA))
@pytest.mark.parametrize("row", list(_KROWS))
def test_fold_of_callee_argument_captured_by_branch(row, dt):
    _krun(row, dt)


# ... and the decline next to it: a loop carry -- the callee's argument
# through fori_loop(0, 1, ...) -- is not the program argument (its folds
# keep 0.11.9's 0 + x; CPU, which removes the one-trip loop, returns x).
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the folds decline over a loop carry, where CPU "
                   "returns x (0.11.9's answer)")
@pytest.mark.parametrize("fold", ["sum1", "cumsum1", "win1"])
def test_fold_of_callee_loop_carry_declines(fold):
    fn = {"sum1": lambda c: jnp.sum(c[:, None], 1),
          "cumsum1": lambda c: jnp.cumsum(c[:, None], 1)[:, 0],
          "win1": _zwin1}[fold]
    inner = jax.jit(lambda x: lax.fori_loop(0, 1, lambda i, c: fn(c), x))
    _check_bits(lambda u: inner(u), _KDATA["f32"])


# The f16 product over a length-1 axis is folded (CPU computes 1 * x, which
# is x on f16) -- up to a signalling NaN, which CPU's multiply quiets
# (0x7C01 -> 0x7E01) and the fold, a move, hands back bit-exact as it came.
# Pre-existing and unchanged: 0.11.9's 1 * x on Metal returns the identical
# unquieted bits (~/.cache/metaljax-bench/logs/jax0120/
# int1-review5-semantics/logs/probe_rv5_snan-*.log).  Pinned, not changed:
# matching CPU would mean quieting a NaN in a move.
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="CPU's 1 * x quiets an f16 sNaN; Metal's fold (a "
                   "move) and 0.11.9's multiply keep it")
def test_unit_window_f16_product_snan():
    x = np.array([0x7C01, 0xFC03, 0x3C00], np.uint16).view(np.float16)
    _check_bits(_len1(lax.cumprod), x)


# A body is a monoid only if its one op combines the body's two arguments:
# `a + a` or `max(b, b)` is not a sum or a maximum (XLA:CPU's sequential
# fold gives 0 for the first with init 0, and the window's last element for
# the second), and the monoid arms, the scan peephole and the unit-window
# fold all named the monoid by the op alone -- pre-existing since Stage 1.
# Such bodies now take the generic arm, which computes them as written.
@pytest.mark.parametrize("fn,x", [
    (_red(F(0), lambda a, b: a + a, (0,)), np.array([1., 2., 3.], F)),
    (_red(F(0), lambda a, b: a + a, (1,)), np.ones((2, 4), F)),
    (lambda v: lax.reduce_window(v, F(0), lambda a, b: a + a, (4,), (1,),
                                 ((3, 0),)), np.array([1., 2., 3., 4.], F)),
    (_rw(F(0), lambda a, b: a + a, (2,), ((0, 0),)), _X4),
    (_rw(F(0), lambda a, b: a + a, (1,), ((0, 0),)), _X4),
    (_rw(-np.inf, lambda a, b: lax.max(b, b), (2,), ((0, 0),)),
     np.array([1., -2., 3., 4.], F)),
    # controls: jax's own monoid bodies
    (lambda v: jnp.sum(v, axis=0), _X4),
    (lambda v: jnp.cumsum(v), _X4),
    (_rw(-np.inf, lax.max, (2,), ((0, 0),)), _X4),
], ids=["reduce-a+a", "reduce-a+a-ax1", "cum-a+a", "win2-a+a", "win1-a+a",
        "win2-max(b,b)", "control-sum", "control-cumsum", "control-maxpool"])
def test_monoid_body_must_combine_both_arguments(fn, x):
    check(fn, x)


# The same rule in msl_scan's generated kernels: a counted loop whose body
# reduces with `a + a` compiled to a kernel that SUMMED (pre-existing, as on
# 0.11.9: max |metal - cpu| 0.76, ~/.cache/metaljax-bench/logs/jax0120/
# int1-review4-regression/msl_aa-*.log).  msl_scan now declines the body
# ("non-add reduce") and the loop takes the compiled path, whose generic
# arm computes it as written; jax's own sum keeps the kernel.
_H48 = np.linspace(-1, 1, 32, dtype=F).reshape(4, 8)
_W88 = np.linspace(-.5, .5, 64, dtype=F).reshape(8, 8)


def _loop_reduce(body):
    return lambda h: lax.fori_loop(0, 8, lambda i, c: jnp.tanh(
        c * .5 + lax.reduce(c[:, :, None] * _W88, F(0), body, (1,))), h)


# (Values for `a + a` only: `b + b` is not associative, and the generic
# arm's pairwise fold differs from CPU's sequential one there -- the
# pre-existing class of non-associative custom bodies.)
@pytest.mark.parametrize("body", [lambda a, b: a + a, lax.add],
                         ids=["a+a", "control-add"])
def test_msl_scan_reduce_body_must_be_a_sum(body):
    check(_loop_reduce(body), _H48)


_MSL_CHILD = r'''
import sys
import jax, jax.numpy as jnp, numpy as np
from jax import lax
F = np.float32
h0 = np.linspace(-1, 1, 32, dtype=F).reshape(4, 8)
w = np.linspace(-.5, .5, 64, dtype=F).reshape(8, 8)
loop = lambda body: (lambda h: lax.fori_loop(0, 8, lambda i, c: jnp.tanh(
    c * .5 + lax.reduce(c[:, :, None] * w, F(0), body, (1,))), h))
for tag, body in (("a+a", lambda a, b: a + a), ("b+b", lambda a, b: b + b),
                  ("add", lax.add)):
    print("== " + tag, file=sys.stderr, flush=True)
    with jax.default_device(jax.devices("metal")[0]):
        np.asarray(jax.jit(loop(body))(h0))
print("== end", file=sys.stderr, flush=True)
'''


def test_msl_scan_declines_a_non_sum_reduce_body():
    stderr = tape_of(_MSL_CHILD, debug=True, timeout=600,
                     env={"METALJAX_MSL": None})
    by_tag, tag = {}, None
    for line in stderr.splitlines():
        if line.startswith("== "):
            tag = line[3:]
            by_tag[tag] = []
        elif tag is not None and "msl_scan:" in line:
            by_tag[tag].append(line)
    assert "end" in by_tag, stderr[-4000:]
    for tag in ("a+a", "b+b"):
        assert any("not eligible (non-add reduce)" in l for l in by_tag[tag]), (
            tag, by_tag[tag])
        assert not any("compiled plan" in l for l in by_tag[tag]), by_tag[tag]
    assert any("compiled plan" in l for l in by_tag["add"]), by_tag["add"]


# A body that returns its ACCUMULATOR, or a constant, comes back rank-0 from
# the generic arm's folds; it is broadcast to the shape it stands for
# (pre-existing: "result 0 came back as [], the module declares f32[4]").
_V5 = np.array([1., 2., 3., 4., 5.], F)


@pytest.mark.parametrize("fn,x", [
    (_red(F(7), lambda a, b: a, (1,)), np.ones((4, 3), F)),
    (_red(F(7), lambda a, b: a, (0,)), _V5),
    (_red(F(0), lambda a, b: jnp.float32(3.), (0,)), _V5),
    (_red(F(0), lambda a, b: jnp.float32(3.), (1,)), np.ones((2, 3), F)),
    (_rw(F(7), lambda a, b: a, (2,), ((0, 0),)), _V5),
    (_rw(F(7), lambda a, b: a, (3,), ((1, 1),)), _V5),
    # control: the last-wins body keeps the operand's shape anyway
    (_red(F(7), lambda a, b: b, (0,)), _V5),
], ids=["first-wins-4x3", "control-first-wins-to-scalar", "const-5",
        "const-2x3", "win2-first-wins", "win3-pad-first-wins",
        "control-last-wins"])
def test_generic_body_rank0_results(fn, x):
    check(fn, x)


# A PROMOTABLE reduce_window -- the StableHLO spec lets init, body and result
# be wider than the operand: here bf16 in, f32 out -- is computed, never
# folded: the unit-window and rank-0 folds hand the OPERAND back, which bound
# a bf16 array to an f32 result ("main result 0 came back as [4,1], the
# module declares f32[4,1]").  jax never emits one, and XLA:CPU's HLO
# verifier refuses it ("Shape mismatch between to_apply computation
# parameter and operand 0"), so the reference is the spec's answer,
# init + f32(x), bitwise.
_PROMO = """
func.func public @main(%x: tensor<{s}bf16>) -> tensor<{s}f32> {{
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %r = "stablehlo.reduce_window"(%x, %init) ({{
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %t = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %t : tensor<f32>
  }}) {{window_dimensions = array<i64{w}>}}
      : (tensor<{s}bf16>, tensor<f32>) -> tensor<{s}f32>
  return %r : tensor<{s}f32>
}}
"""


@pytest.mark.parametrize("s,w,x", [
    ("4x1x", ": 1, 1",
     np.array([[-0.], [1.5], [2.], [3.]], F).astype(ml_dtypes.bfloat16)),
    ("", "", np.array(-1.5, F).astype(ml_dtypes.bfloat16)),
], ids=["unit-window", "rank0"])
def test_promotable_reduce_window_is_computed(s, w, x):
    (got,) = run_module(_PROMO.format(s=s, w=w), [x])
    want = (np.float32(0) + x.astype(F)).astype(F)
    assert got.dtype == np.float32 and got.shape == x.shape, got
    np.testing.assert_array_equal(_bits(got), _bits(want))


_CSPECIAL = [complex(np.nan, np.inf), complex(np.inf, np.inf),
             complex(0., np.inf),
             complex(np.nan, 0), complex(-0., -0.), complex(np.inf, 0),
             complex(-0., 1.)]


@pytest.mark.parametrize("fn", [
    jnp.cumsum, jnp.cumprod, lambda v: lax.cumprod(v, reverse=True),
], ids=["cumsum", "cumprod", "cumprod-rev"])
@pytest.mark.parametrize("z", _CSPECIAL, ids=[str(z) for z in _CSPECIAL])
def test_unit_window_complex(fn, z):
    # A one-element complex scan: XLA:CPU returns x itself for a SUM (its
    # 1x1-window rule, then add(x, 0) -> x: the -0s survive) but computes
    # (1, 0) * x for a PRODUCT, which is not x at the poles -- so only the
    # sum may take the unit-window reshape.  NaN signs are not compared
    # (an accepted exception, Oleg 2026-11-03); -0 and infinities are.
    x = np.array([z], np.complex64)
    got = run_metal(fn, x)[0]
    with jax.default_device(jax.devices("cpu")[0]):
        want = np.asarray(jax.jit(fn)(x))
    for part in (np.real, np.imag):
        g, w = part(got), part(want)
        np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
        np.testing.assert_array_equal(_bits(np.where(np.isnan(g), 0, g)),
                                      _bits(np.where(np.isnan(w), 0, w)))


def test_reduce_same_count_variadic_and_argmax():
    # The variadic form folds the same way (every operand reshaped).
    check(lambda a, b: lax.reduce(
        (a, b), (F(5), np.int32(7)),
        lambda x, y: (lax.max(x[0], y[0]), lax.max(x[1], y[1])), (0,)),
        np.array([1.], F), np.array([2], np.int32))
    check(lambda v: jnp.argmax(v, axis=0), _X4[None])
    check(lambda v: (jnp.max(v, axis=0), jnp.argmin(v, axis=0)), _X4[None])


@pytest.mark.parametrize("fn,x", [
    # the cumulative pattern (the scan peephole): init folded in once
    (_rw(0., lax.max, (4,), ((3, 0),)), _X4),
    (_rw(1., lax.add, (4,), ((3, 0),)), _X4),
    (_rw(1., lax.add, (4,), ((0, 3),)), _X4),
    (_rw(0., lax.min, (4,), ((0, 3),)), -_X4),
    (_rw(2., lax.mul, (4,), ((3, 0),)), _X4),
    (_rw(5, lax.add, (4,), ((3, 0),)), np.array([1, 2, 3, 4], np.int32)),
    (_rw(np.uint8(250), lax.add, (4,), ((3, 0),)),
     np.array([1, 2, 3, 4], np.uint8)),
    (_rw(np.float16(0), lax.max, (4,), ((3, 0),)), _X4.astype(np.float16)),
    (_rw(ml_dtypes.bfloat16(1), lax.add, (4,), ((3, 0),)),
     _X4.astype(jnp.bfloat16)),
    (_rw(np.nan, lax.max, (4,), ((3, 0),)), _X4),
    (_rw(np.finfo(F).min, lax.max, (4,), ((3, 0),)),
     np.array([-np.inf, 1., -np.inf, 2.], F)),
    (_rw(1., lax.add, (1, 4), ((0, 0), (3, 0))), np.stack([_X4, 2 * _X4])),
    (_rw(1., lax.add, (16,), ((15, 0),)),
     np.arange(16, dtype=F) - 7.),
    (_rw(True, lax.bitwise_or, (4,), ((3, 0),)),
     np.array([False, True, False, True])),
    (_rw(False, lax.bitwise_and, (4,), ((3, 0),)),
     np.array([True, True, False, True])),
    (_rw(False, lax.max, (4,), ((0, 3),)),
     np.array([False, True, False, False])),
    # windowed, no padding: the init folded in once per window
    (_rw(1., lax.add, (2,), ((0, 0),)), _X4),
    (_rw(1., lax.add, (1,), ((0, 0),)), _X4),
    # windowed, padded or base-dilated, an idempotent body: every reading
    # of the padding agrees
    (_rw(0., lax.max, (2,), ((0, 0),), base_dilation=(2,)), _X4),
    (_rw(-1., lax.max, (2,), ((1, 1),)), _X4),
    # rank 0: the operand itself, init dropped
    (_rw(1., lax.add, (), ()), F(2.)),
    # complex: jax's own (0, 0) / (1, 0) seeds are identities (no fold), a
    # (1, 1) one is folded once
    (lambda v: jnp.cumsum(v), _C4),
    (lambda v: jnp.cumprod(v), _C4),
    (lambda v: lax.cumsum(v, reverse=True), _C4),
    (_rw(np.complex64(1 + 1j), lax.add, (4,), ((3, 0),)), _C4),
], ids=["cum-max-0", "cum-add-1", "cum-add-1-rev", "cum-min-0-rev",
        "cum-mul-2", "cum-i32-add-5", "cum-u8-add-250", "cum-f16-max-0",
        "cum-bf16-add-1", "cum-max-nan", "cum-max-lowest", "cum-2d-add-1",
        "cum-add-1-len16", "cum-bool-or-T",
        "cum-bool-and-F", "cum-bool-max-F-rev", "win-add-nopad",
        "win1-add-nopad", "win-max-basedil", "win-max-pad", "rank0-add",
        "c64-cumsum", "c64-cumprod", "c64-cumsum-rev", "c64-cum-add-1+1j"])
def test_reduce_window_nonidentity_init(fn, x):
    # (cum-bool-* and cum-min-0-rev passed before the round-2 fix as well:
    # they guard the predicate scans' new routing rather than a repair.)
    check(fn, x)


def test_reduce_window_runtime_init():
    # An init that is not a constant cannot be proven the identity, so it is
    # always folded -- once, as XLA:CPU does.
    for init in (F(0.), F(3.)):
        check(lambda v, i: lax.reduce_window(v, i, lax.add, (4,), (1,),
                                             ((3, 0),)), _X4, init)
        check(lambda v, i: lax.reduce_window(v, i, lax.max, (2,), (1,),
                                             ((1, 1),)), _X4, init)


def test_reduce_window_jvp_primal_is_the_primal():
    # jax's JVP of a reduce_window whose init is not the body's identity runs
    # the window as a VARIADIC reduce (primal, tangent) -- the generic arm --
    # and checks its primal against the plain call's.  Every arm must read
    # padding and base-dilation holes alike for the two to agree (upstream
    # lax_test testReduceWindowGeneralJVP1/6/7 caught a split between the
    # monoid and generic arms) -- and must fold the init in as often: an ODD
    # window is where the generic arm's pairwise fold used to pad with the
    # init and fold it once more than the monoid arm.
    x = np.random.default_rng(11).standard_normal((4, 6)).astype(F)
    for init, op in ((F(1), lambda a, b: a + b), (F(1), lax.add),
                     (F(2), lax.mul)):
        for wd in ((2, 1), (3, 1), (3, 3)):
            def f(v, init=init, op=op, wd=wd):
                return lax.reduce_window(v, init, op, wd, (1, 1), "SAME",
                                         (2, 3), (1, 1))
            with jax.default_device(jax.devices("metal")[0]):
                plain = np.asarray(jax.jit(f)(x))
                primal, _ = jax.jit(lambda v: jax.jvp(f, (v,), (v,)))(x)
            np.testing.assert_allclose(np.asarray(primal), plain, rtol=1e-6,
                                       atol=1e-6)


# Where XLA:CPU's answer for a non-identity init depends on how its passes
# rewrite the GRAPH, it is not reproduced: a reduce feeding a reduce with the
# same body and init is merged into one (the init folded once instead of per
# inner element), a reduce of a concatenate becomes one reduce per piece (the
# init folded once per piece), and a cumulative reduce_window longer than
# xla_reduce_window_rewrite_base_length (16) is tiled into a tree that folds
# the init once per level; a reduce over more than 32 elements is tiled by
# 32 (TreeReductionRewriter) and folds a non-identity init in once per tile
# and once more (lax.reduce of 33 int32 ones with init 5: CPU 48, the
# program as written 38).  The plugin computes the program as written.
# Nor is CPU's reduce_window reading of padding and base-dilation holes: it
# skips them, where the StableHLO spec -- and jax's own numpy reference,
# lax_reference.reduce_window -- reads them as init values, which is what
# the windowed arms here do; a sum or product with a non-identity init
# differs (max / min / or / and cannot).  Matching CPU there needs a
# per-element validity mask in the generic arm (the monoid arm alone could
# pad with its identity for free, but would then disagree with the generic
# arm jax's JVP uses -- `test_reduce_window_jvp_primal_is_the_primal`).
# That mask is prototyped behind METALJAX_REDUCE_WINDOW_SKIP_HOLES=1, off by
# default (`test_skip_holes_prototype_*` below): it matches CPU on the five
# win-* rows here, and costs every padded custom-body window: +17-29 %
# (medians) on cumlogsumexp and the padded custom-body pools and their JVP,
# +0-19 % on the upstream testReduceWindowGeneralJVP shapes, the monoid arm
# free (~/.cache/metaljax-bench/logs/jax0120/int1/round3/
# bench_mask-summary-final-53eba017.log).
# None of this is reachable with the identity inits jax's own reductions
# use; pinned so that a change on either side is seen.
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="XLA:CPU rewrites and padding rule assume an "
                   "identity init; not reproduced (hole rule: Oleg, "
                   "2026-11-03, decision (d) stays off)")
@pytest.mark.parametrize("fn,args", [
    (lambda v: lax.reduce(lax.reduce(v, F(5), lax.add, (1,)), F(5), lax.add,
                          (0,)), (np.ones((2, 3), F),)),
    (lambda a, b: lax.reduce(jnp.concatenate([a, b]), F(5), lax.add, (0,)),
     (_X4, _X4)),
    (lambda v: lax.reduce_window(v, F(1), lax.add, (64,), (1,), ((63, 0),)),
     (np.ones(64, F),)),
    (_rw(1., lax.add, (2,), ((1, 0),)), (_X4,)),
    (_rw(1., lax.add, (1,), ((1, 1),)), (_X4,)),
    (_rw(2., lax.mul, (2,), ((1, 1),)), (_X4,)),
    (_rw(1., lax.add, (2,), ((0, 0),), base_dilation=(2,)), (_X4,)),
    (_rw(5, lax.add, (3,), ((2, 2),)), (np.array([1, 2, 3, 4], np.int32),)),
    (_red(np.int32(5), lax.add, (0,)), (np.ones(33, np.int32),)),
], ids=["merged-reduces", "reduce-of-concat", "cum-tree-len64",
        "win-add-pad", "win1-add-pad", "win-mul-pad", "win-add-basedil",
        "win-i32-add-pad", "reduce-tiled-len33"])
def test_xla_cpu_graph_rewrites_not_reproduced(fn, args):
    check(fn, *args)


# The other half of HandleReduceWindow's "cumsum-like reduce-window on
# broadcasted constants" block: a cumsum of a broadcast CONSTANT is
# c * (iota + 1) on XLA:CPU, not the sequential sums the scan computes (6
# of 12 elements a few ULP apart, so compared bitwise; within the 16 that
# CPU scans untiled; pre-existing, as on 0.11.9 --
# ~/.cache/metaljax-bench/logs/jax0120/int1-review4-semantics/
# probe_bcast3-*.log).  Not reproduced; pinned.
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="XLA:CPU rewrites a cumsum of a broadcast constant "
                   "to c * (iota + 1); not reproduced")
def test_cumsum_of_broadcast_constant_not_reproduced():
    _check_bits(lambda u: (jnp.cumsum(jnp.full((12,), .1, F)), u), F(0))


# --------------------------------------------------------------------------
# The generic (custom-body) arm folds a non-identity init in ONCE however the
# extent splits: its pairwise fold used to pad an odd extent with the init,
# folding it in once more per odd level (lax.reduce of [1, 2, 3] with init 5
# and a custom add gave 16, XLA 11) -- pre-existing since Stage 1, and the
# reason a reduce_window's JVP (which runs the generic arm) disagreed with
# the plain window (monoid arm) on odd windows.

def _gadd(a, b):
    # a custom add the monoid table does not recognize (two ops in the body)
    return (a + b) * jnp.ones((), a.dtype)


_X5 = np.array([1., 2., 3., 4., 5.], F)


@pytest.mark.parametrize("fn,x", [
    (_red(F(5), _gadd, (0,)), _X5[:3]),
    (_red(F(5), _gadd, (0,)), _X5),
    (_red(F(5), _gadd, (1,)), np.stack([_X5[:3], -_X5[:3]])),
    (_red(F(5), _gadd, (0,)), np.arange(7, dtype=F)),
    (_red(np.int32(5), _gadd, (0,)), np.array([1, 2, 3], np.int32)),
    (_red(F(0), _gadd, (0,)), _X5[:3]),
    (_rw(F(1), _gadd, (3,), ((0, 0),)), _X5),
    (_rw(F(1), _gadd, (5,), ((0, 0),)), _X5),
    (lambda v: jax.jvp(lambda u: lax.reduce_window(
        u, F(1), lambda a, b: a + b, (3,), (1,), ((0, 0),)), (v,), (v,)),
     _X5),
], ids=["reduce-3", "reduce-5", "reduce-2x3-ax1", "reduce-7", "reduce-i32-3",
        "control-identity-3", "win3", "win5", "jvp-win3"])
def test_generic_body_folds_init_once(fn, x):
    check(fn, x)


# float8_e8m0fnu has no negative values (and no zero): jax seeds its cummax
# AND its cummin with the format's NaN, which XLA:CPU folds in -- all-NaN
# results.  Asking LLVM for the type's most negative value, as the identity
# check once did for cummax, is llvm_unreachable: undefined behaviour in an
# optimized build, which happened to give the right answer on the round-2
# binary (so these rows cannot fail there; they fail on the 0.11.9 release,
# which ignored the init: [1, 4, 4, 8]).
_E8 = np.array([1., 4., 2., 8.], F).astype(ml_dtypes.float8_e8m0fnu)


@pytest.mark.parametrize("fn", [
    lax.cummax, lax.cummin,
    lambda v: lax.cummax(v, reverse=True),
    lambda v: lax.cummin(v, reverse=True),
], ids=["cummax", "cummin", "cummax-rev", "cummin-rev"])
def test_cumulative_e8m0(fn):
    got = run_metal(fn, _E8)[0]
    with jax.default_device(jax.devices("cpu")[0]):
        want = np.asarray(jax.jit(fn)(_E8))
    assert got.dtype == want.dtype == ml_dtypes.float8_e8m0fnu
    np.testing.assert_array_equal(np.isnan(got.astype(F)),
                                  np.isnan(want.astype(F)))
    np.testing.assert_array_equal(got.astype(F), want.astype(F))


# NaN DATA through a max / min scan: XLA propagates it.  MLX's cummax /
# cummin kernels dropped it through v0.32.0 ([1, nan, 0, 2] -> [1, 1, 1, 2];
# a leading NaN became -inf / +inf; 0.11.9 the same).  Upstream #4047
# (v0.32.1) and the vendored fork's scan-nan-propagation delta
# (notes/patches/07) fix it; tests/test_cumulative_nan.py pins the payloads.
_NAN_MID = np.array([1., np.nan, 0., 2.], F)
_NAN_FIRST = np.array([np.nan, 1., 0., 2.], F)


@pytest.mark.parametrize("dt", [F, ml_dtypes.bfloat16], ids=["f32", "bf16"])
@pytest.mark.parametrize("fn,x", [
    (lax.cummax, _NAN_MID), (lax.cummax, _NAN_FIRST),
    (lax.cummin, _NAN_MID), (lax.cummin, _NAN_FIRST),
    (lambda v: lax.cummax(v, reverse=True), _NAN_MID),
    (lambda v: lax.cummax(v, reverse=True), _NAN_FIRST),
    (lambda v: lax.cummin(v, reverse=True), _NAN_MID),
    (lambda v: lax.cummin(v, reverse=True), _NAN_FIRST),
    # the init in the operand's dtype (an f32 init on a bf16 operand is a
    # TypeError while tracing, which would pin nothing)
    (lambda v: lax.reduce_window(v, jnp.zeros((), v.dtype), lax.max, (3,),
                                 (1,), ((2, 0),)),
     np.array([1., np.nan, -1.], F)),
    # a max / min body with an optimization_barrier in it: main's alias
    # readers (27a1bdf, BinaryBodyOp) send it into the same scan, where
    # 0.11.9 ran the generic arm and propagated the NaN -- the same MLX drop
    # through more bodies, worse than 0.11.9 on main itself
    # (~/.cache/metaljax-bench/logs/jax0120/int1port/review1-fidelity/logs/
    # probe_fid_optbar-*.log, 'scan ... body ob(max)')
    (lambda v: lax.reduce_window(
        v, jnp.asarray(-np.inf, v.dtype),
        lambda a, b: lax.optimization_barrier(lax.max(a, b)), (4,), (1,),
        ((3, 0),)), _NAN_MID),
    (lambda v: lax.reduce_window(
        v, jnp.asarray(np.inf, v.dtype),
        lambda a, b: lax.optimization_barrier(lax.min(a, b)), (4,), (1,),
        ((3, 0),)), _NAN_MID),
], ids=["cummax-mid", "cummax-first", "cummin-mid", "cummin-first",
        "cummax-rev-mid", "cummax-rev-first", "cummin-rev-mid",
        "cummin-rev-first", "cum-max-init0-mid", "cum-max-ob-body-mid",
        "cum-min-ob-body-mid"])
def test_cumulative_nan_data(fn, x, dt):
    check(fn, x.astype(dt))


# --------------------------------------------------------------------------
# The tape, read back (METALJAX_DUMP_TAPE=1 in a fresh process): which path
# a program TOOK, not only whether its values match.

_TAPE_CHILD = r'''
import sys
import jax, jax.numpy as jnp, numpy as np, ml_dtypes
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P
F = np.float32
mesh = jax.sharding.Mesh(np.array(jax.devices("metal")[:1]), ("x",))
x = np.arange(12, dtype=F).reshape(3, 4) - 5
c = (x + 1j * x[::-1]).astype(np.complex64)
e8 = np.abs(x).astype(ml_dtypes.float8_e8m0fnu)
rw = lambda init, op, wd, pad: (lambda v: lax.reduce_window(
    v, init, op, wd, (1,) * len(wd), pad))
CHOL = sys.argv[1]
ob = lax.optimization_barrier
k_sum = jax.jit(lambda u, p: lax.cond(p, lambda: jnp.sum(u[:, None], 1),
                                      lambda: -u))
k_cs = jax.jit(lambda u, p: lax.cond(p, lambda: jnp.cumsum(u[:, None], 1),
                                     lambda: -u[:, None]))
k_win = jax.jit(lambda u, p: lax.cond(p, lambda: lax.reduce_window(
    u, F(0), lax.add, (1,), (1,), "VALID"), lambda: u * 2))
k_sw = jax.jit(lambda u, i: lax.switch(i, [
    lambda: -u, lambda: jnp.sum(u[::-1][:, None], 1)]))
k_fori = jax.jit(lambda u: lax.fori_loop(
    0, 1, lambda i, c: jnp.sum(c[:, None], 1), u))
cases = {
    "cumsum f32": (lambda v: jnp.cumsum(v, axis=1), x),
    "cumprod f32": (lambda v: jnp.cumprod(v, axis=0), x),
    "cummax f32": (lambda v: lax.cummax(v, axis=1), x),
    "cummin f32 rev": (lambda v: lax.cummin(v, axis=1, reverse=True), x),
    "cumsum i32": (lambda v: jnp.cumsum(v, axis=1), x.astype(np.int32)),
    "cummax u8": (lambda v: lax.cummax(v, axis=1), x.astype(np.uint8)),
    "cummax bf16": (lambda v: lax.cummax(v, axis=1),
                    x.astype(ml_dtypes.bfloat16)),
    "cummax f8e4m3fn": (lambda v: lax.cummax(v, axis=1),
                        x.astype(ml_dtypes.float8_e4m3fn)),
    "cumsum c64": (lambda v: jnp.cumsum(v, axis=1), c),
    "cumprod c64": (lambda v: jnp.cumprod(v, axis=1), c),
    "cummax e8m0": (lambda v: lax.cummax(v, axis=1), e8),
    "cummin e8m0": (lambda v: lax.cummin(v, axis=1), e8),
    "cum add init 1": (rw(F(1), lax.add, (1, 4), ((0, 0), (3, 0))), x),
    "cumsum len-1 axis": (lambda v: jnp.cumsum(v, axis=1), x[:, :1]),
    "unit window add 0": (rw(F(0), lax.add, (1, 1), ((0, 0), (0, 0))), x),
    "unit window add 1": (rw(F(1), lax.add, (1, 1), ((0, 0), (0, 0))), x),
    "sum over unit dim": (lambda v: jnp.sum(v[None], axis=0), x),
    "cumsum len-1 bf16": (lambda v: jnp.cumsum(v[:, :1], axis=1),
                          x.astype(ml_dtypes.bfloat16)),
    "cummax len-1 bf16": (lambda v: lax.cummax(v[:, :1], axis=1),
                          x.astype(ml_dtypes.bfloat16)),
    "cumsum len-1 f8e4m3fn": (lambda v: jnp.cumsum(v[:, :1], axis=1),
                              x.astype(ml_dtypes.float8_e4m3fn)),
    "cumprod len-1 f32": (lambda v: jnp.cumprod(v[:, :1], axis=1), x),
    "cumprod len-1 c64": (lambda v: jnp.cumprod(v[:, :1], axis=1), c),
    "unit window add 0 wdil": (lambda v: lax.reduce_window(
        v, F(0), lax.add, (1, 1), (1, 1), ((0, 0), (0, 0)),
        window_dilation=(2, 2)), x),
    "cumsum len-1 f16": (lambda v: jnp.cumsum(v[:, :1], axis=1),
                         x.astype(np.float16)),
    "cumsum len-1 c64": (lambda v: jnp.cumsum(v[:, :1], axis=1), c),
    "cumsum len-1 i32": (lambda v: jnp.cumsum(v[:, :1], axis=1),
                         x.astype(np.int32)),
    "cummax len-1 f32": (lambda v: lax.cummax(v[:, :1], axis=1), x),
    "cumprod len-1 f16": (lambda v: jnp.cumprod(v[:, :1], axis=1),
                          x.astype(np.float16)),
    "reduce a+a": (lambda v: lax.reduce(v, F(0), lambda a, b: a + a, (1,)),
                   x),
    "window a+a": (rw(F(0), lambda a, b: a + a, (1, 2), ((0, 0), (0, 0))),
                   x),
    "sum f32": (lambda v: jnp.sum(v, axis=1), x),
    "maxpool f32": (rw(-np.inf, lax.max, (1, 2), ((0, 0), (0, 0))), x),
    "win add 1 pad": (rw(F(1), lax.add, (2, 2), ((0, 1), (0, 1))), x),
    "win add 0 pad": (rw(F(0), lax.add, (2, 2), ((0, 1), (0, 1))), x),
    "win logaddexp pad": (rw(F(-np.inf), jnp.logaddexp, (1, 3),
                             ((0, 0), (1, 1))), x),
    "win logaddexp nopad": (rw(F(-np.inf), jnp.logaddexp, (1, 3),
                               ((0, 0), (0, 0))), x),
    "cumsum len-1 of bcast": (lambda v: lax.cumsum(
        jnp.broadcast_to(v[0, 0], (4, 1)), axis=1), x),
    "cummax len-1 of bcast": (lambda v: lax.cummax(
        jnp.broadcast_to(v[0, 0], (4, 1)), axis=1), x),
    "cumsum len-1 of full const": (lambda v: lax.cumsum(
        jnp.full((4, 1), -0., F), axis=1) + v[0, 0], x),
    "max f32": (lambda v: jnp.max(v, axis=1), x),
    "prod f32": (lambda v: jnp.prod(v, axis=1), x),
    "any bool": (lambda v: jnp.any(v > 0, axis=1), x),
    "argmax f32": (lambda v: jnp.argmax(v, axis=1), x),
    # the round-5 rule: the program argument MOVED (a column, under wsc /
    # set_mesh) folds; uniform operands, the argument through elementwise
    # ops, loop carries and (round 5b) constants do not
    "cumsum len-1 of arg col": (lambda v: jnp.cumsum(v[0][:, None], axis=1),
                                x),
    "cumsum len-1 of arg chain": (lambda v: lax.cumsum(
        jnp.tanh(v[:, :1] * 2), axis=1), x),
    "cumsum len-1 of erf arg": (lambda v: lax.cumsum(lax.erf(v[:, :1]),
                                                     axis=1), x),
    "cumsum len-1 of loop carry": (lambda v: lax.fori_loop(
        0, 3, lambda i, c: lax.cumsum(c, axis=1), v[:, :1]), x),
    "cumsum len-1 of wsc arg": (lambda v: lax.cumsum(
        lax.with_sharding_constraint(v[:, :1], NamedSharding(mesh, P())),
        axis=1), x),
    "cumsum len-1 set_mesh arg": (lambda v: lax.cumsum(v[:, :1], axis=1), x,
                                  "explicit"),
    "cumsum len-1 of bcast chain": (lambda v: lax.cumsum(
        (jnp.broadcast_to(v[0, 0], (4, 1)) * 2) * 3, axis=1), x),
    "cumsum len-1 of tile": (lambda v: lax.cumsum(
        jnp.tile(v[0, :1], 4)[:, None], axis=1), x),
    "cumsum len-1 select const pred": (lambda v: lax.cumsum(jnp.where(
        jnp.ones((3, 1), bool), jnp.broadcast_to(v[0, 0], (3, 1)),
        v[:, :1]), axis=1), x),
    "cumsum len-1 set_mesh bcast": (lambda v: lax.cumsum(
        jnp.broadcast_to(v[0, 0], (4, 1)), axis=1), x, "explicit"),
    "cumsum len-1 set_mesh full const": (lambda v: lax.cumsum(
        jnp.full((4, 1), -0., F), axis=1) + v[0, 0], x, "explicit"),
    # round 5b: the unit-dim reduce fold, the same rule on a float operand
    "sum1 of tan arg": (lambda v: jnp.sum(jnp.tan(v[:, :1]), axis=1), x),
    "sum1 of max0 arg": (lambda v: jnp.sum(jnp.maximum(0., v[:, :1]),
                                           axis=1), x),
    "sum1 of dense const": (lambda v: jnp.sum(jnp.array(
        [[-0.], [1.]], F), axis=1) + v[0, 0], x),
    "sum1 of arg col": (lambda v: jnp.sum(v[0][:, None], axis=1), x),
    "sum1 of i32 computed": (lambda v: jnp.sum(v[:, :1] * 3, axis=1),
                             x.astype(np.int32)),
    "max1 of tan arg": (lambda v: jnp.max(jnp.tan(v[:, :1]), axis=1), x),
    "reduce max init0 of max0 arg": (lambda v: lax.reduce(
        jnp.maximum(F(0), v[:, :1]), F(0), lax.max, (1,)), x),
    "reduce max init0 of arg": (lambda v: lax.reduce(
        v[:, :1], F(0), lax.max, (1,)), x),
    "rank0 window of tan arg": (lambda v: lax.reduce_window(
        jnp.tan(v[0, 0]), F(0), lax.add, (), (), "VALID"), x),
    "rank0 window add1 of tan arg": (lambda v: lax.reduce_window(
        jnp.tan(v[0, 0]), F(1), lax.add, (), (), "VALID"), x),
    "rank0 window add1 of arg": (lambda v: lax.reduce_window(
        v[0, 0], F(1), lax.add, (), (), "VALID"), x),
    # round 5c: the integer arms over COMPUTED values, and the sum window's
    # zero init (+0 alone folds a float or complex sum)
    "cumsum len-1 of i32 computed": (lambda v: jnp.cumsum(
        (v[:, :1] * 3).astype(np.int32), axis=1), x),
    "rank0 window i32 add5 of computed": (lambda v: lax.reduce_window(
        (v[0, 0] * 2).astype(np.int32), np.int32(5), lax.add, (), (),
        "VALID"), x),
    "unit window c64 init (+0,+0) of arg": (lambda v: lax.reduce_window(
        v[:, :1], jnp.asarray(np.complex64(complex(0., 0.))), lax.add,
        (1, 1), (1, 1), "VALID"), c),
    "unit window c64 init (-0,+0) of arg": (lambda v: lax.reduce_window(
        v[:, :1], jnp.asarray(np.complex64(complex(-0., 0.))), lax.add,
        (1, 1), (1, 1), "VALID"), c),
    "unit window c64 init (-0,-0) of arg": (lambda v: lax.reduce_window(
        v[:, :1], jnp.asarray(np.complex64(complex(-0., -0.))), lax.add,
        (1, 1), (1, 1), "VALID"), c),
    "unit window f32 init +0 of arg": (lambda v: lax.reduce_window(
        v[:, :1], jnp.asarray(F(0.)), lax.add, (1, 1), (1, 1), "VALID"), x),
    "unit window f32 init -0 of arg": (lambda v: lax.reduce_window(
        v[:, :1], jnp.asarray(F(-0.)), lax.add, (1, 1), (1, 1), "VALID"), x),
    # port review 1: the unit-window fold reads the body as XLA:CPU's rule
    # does (a barrier in it declines; sharding annotations, as jax puts
    # them on a lambda body under an explicit mesh, do not), and a
    # nested-jit callee's argument captured by a branch folds
    "unit window ob(a+b) of arg": (rw(F(0), lambda a, b: ob(a + b), (1, 1),
                                      ((0, 0), (0, 0))), x),
    "unit window ob(a)+b of arg": (rw(F(0), lambda a, b: ob(a) + b, (1, 1),
                                      ((0, 0), (0, 0))), x),
    "unit window lambda+ set_mesh P(x) arg": (rw(
        F(0), lambda a, b: a + b, (1, 1), ((0, 0), (0, 0))), x, "explicit-x"),
    "reduce lambda+ set_mesh P(x) arg": (lambda v: lax.reduce(
        v[:, :1], F(0), lambda a, b: a + b, (1,)), x, "explicit-x"),
    "nested cond sum1 of callee arg": (lambda t: k_sum(*t),
                                       (x[0], np.bool_(True))),
    "nested cond cumsum1 of callee arg": (lambda t: k_cs(*t),
                                          (x[0], np.bool_(True))),
    "nested cond win1 of callee arg": (lambda t: k_win(*t),
                                       (x[0], np.bool_(True))),
    "nested switch sum1 of callee arg": (lambda t: k_sw(*t),
                                         (x[0], np.int32(1))),
    "nested fori sum1 of carry": (lambda v: k_fori(v[0]), x),
}
dev = jax.devices("metal")[0]
emesh = jax.sharding.Mesh(np.array([dev]), ("x",),
                          axis_types=(jax.sharding.AxisType.Explicit,))
for tag, (f, a, *mode) in cases.items():
    print("== " + tag, file=sys.stderr, flush=True)
    with jax.default_device(dev):
        if mode:
            spec = P("x", None) if mode[0] == "explicit-x" else P(None, None)
            with jax.set_mesh(emesh):
                np.asarray(jax.jit(f)(jax.device_put(
                    a, NamedSharding(emesh, spec))))
        else:
            np.asarray(jax.jit(f)(a))
# a hand-written module: a unit sum window over broadcast(cholesky(const))
from jax._src.lib import xla_client as xc
print("== raw cholesky window", file=sys.stderr, flush=True)
exe = dev.client.compile_and_load(CHOL.encode(), [dev], xc.CompileOptions())
[np.asarray(o) for o in exe.execute([jax.device_put(np.zeros(2, F), dev)])]
print("== end", file=sys.stderr, flush=True)
'''


def _tape(skip_holes):
    chol = _LINALG_HEAD + _LINALG_OPS["cholesky"] + _LINALG_TAIL
    stderr = tape_of(_TAPE_CHILD, timeout=600, argv=(chol,), env={
        "METALJAX_REDUCE_WINDOW_SKIP_HOLES": "1" if skip_holes else None})
    by_tag, tag = {}, None
    for line in stderr.splitlines():
        if line.startswith("== "):
            tag = line[3:]
            by_tag[tag] = []
        elif tag is not None and line.startswith("[tape] region"):
            by_tag[tag].append(("region", []))   # a sub-Program (body) follows
        elif tag is not None and line.startswith("  [tape] stablehlo."):
            # an entry of a sub-Program (a loop body), after its `region`
            by_tag[tag].append(("body:" + line.split()[1], []))
        elif tag is not None and line.startswith("[tape] stablehlo."):
            name = line.split()[1]
            attrs = line[line.rindex("[") + 1:line.rindex("]")]
            by_tag[tag].append(
                (name, [int(a) for a in attrs.split(",") if a.strip()]
                 if attrs and not attrs.startswith("'") else attrs))
    assert "end" in by_tag, stderr[-4000:]
    return by_tag


def _entries(by_tag, tag, name):
    return [a for n, a in by_tag[tag] if n == name]


@pytest.fixture(scope="module")
def tapes():
    return _tape(False), _tape(True)


def test_cumulative_init_fold_taken(tapes):
    plain, _ = tapes
    # The scan peephole's entry is [0, kind, axis, reverse, fold].  jax's own
    # cumulative ops seed it with the identity -- complex64 included -- so
    # nothing is folded (no extra op on a hot path) ...
    for tag in ("cumsum f32", "cumprod f32", "cummax f32", "cummin f32 rev",
                "cumsum i32", "cummax u8", "cummax bf16", "cummax f8e4m3fn",
                "cumsum c64", "cumprod c64"):
        rws = _entries(plain, tag, "stablehlo.reduce_window")
        assert len(rws) == 1 and len(rws[0]) == 5 and rws[0][0] == 0, (
            tag, plain[tag])
        assert rws[0][4] == 0, (tag, rws[0])
    # ... and a seed that is not the identity is folded once: e8m0's NaN
    # (the unsigned format's maximum bound is never taken for an identity)
    # and an explicit init 1.
    for tag in ("cummax e8m0", "cummin e8m0", "cum add init 1"):
        rws = _entries(plain, tag, "stablehlo.reduce_window")
        assert len(rws) == 1 and rws[0][0] == 0 and rws[0][4] == 1, (
            tag, plain[tag])


def test_unit_reduce_is_a_reshape(tapes):
    plain, _ = tapes
    # Unit windows and unit-dim reduces with an identity init are reshapes
    # (no reduce, no reduce_window entry); a non-identity init keeps the
    # window.
    for tag in ("cumsum len-1 axis", "unit window add 0", "sum over unit dim",
                "cumsum len-1 f16", "cumsum len-1 c64", "cumsum len-1 i32",
                "cummax len-1 f32", "cumprod len-1 f16"):
        names = [n for n, _ in plain[tag]]
        assert "stablehlo.reshape" in names, (tag, plain[tag])
        assert not any(n.startswith("stablehlo.reduce") for n in names), (
            tag, plain[tag])
    assert _entries(plain, "unit window add 1", "stablehlo.reduce_window")
    # ... and only where XLA:CPU's answer IS x
    # (test_unit_window_follows_cpu_upcast): bf16 and narrower floats, f32
    # and complex products, and window-dilated windows keep the window.
    for tag in ("cumsum len-1 bf16", "cummax len-1 bf16",
                "cumsum len-1 f8e4m3fn", "cumprod len-1 f32",
                "cumprod len-1 c64", "unit window add 0 wdil"):
        assert _entries(plain, tag, "stablehlo.reduce_window"), (
            tag, plain[tag])
    # ... and, for a sum, only over the program argument MOVED: not over a
    # broadcast run-time scalar, which XLA:CPU
    # computes as 0 + x (the broadcast itself, a chain of elementwise ops
    # over it, a tile, a select that drops the argument for it, the
    # broadcast under set_mesh), nor over a COMPUTED operand -- the argument
    # through elementwise ops, a loop carry -- whose value Metal and CPU can
    # disagree on among the denormals
    # (test_unit_add_window_of_runtime_broadcast and the tests after it).
    for tag in ("cumsum len-1 of bcast", "cumsum len-1 of bcast chain",
                "cumsum len-1 of tile", "cumsum len-1 select const pred",
                "cumsum len-1 set_mesh bcast", "cumsum len-1 of arg chain",
                "cumsum len-1 of erf arg", "cumsum len-1 of full const",
                "cumsum len-1 set_mesh full const", "raw cholesky window"):
        assert _entries(plain, tag, "stablehlo.reduce_window"), (
            tag, plain[tag])
    assert ("body:stablehlo.reduce_window" in
            [n for n, _ in plain["cumsum len-1 of loop carry"]]), (
        plain["cumsum len-1 of loop carry"])
    # ... nor a constant (round 5b: not even through moves alone -- XLA
    # canonicalizes R1 literals -- nor one computed by host linalg, which
    # XLA:CPU does not fold: the raw cholesky module), and the unit-dim
    # REDUCE follows the same rule on a float operand: a computed one or a
    # constant keeps the reduce (test_unit_reduce_of_computed_operand).
    # Whatever the body: a max over a computed operand, with the identity
    # init or a +0 one, keeps the reduce too.
    for tag in ("sum1 of tan arg", "sum1 of max0 arg", "sum1 of dense const",
                "max1 of tan arg", "reduce max init0 of max0 arg"):
        assert _entries(plain, tag, "stablehlo.reduce"), (tag, plain[tag])
    # A rank-0 window over a computed scalar is computed as well, init 0 or
    # init 1 (test_rank0_window_of_computed_operand); so is a sum window
    # whose zero init is not +0 bit for bit, over the argument too
    # (test_unit_add_window_zero_init).
    for tag in ("rank0 window of tan arg", "rank0 window add1 of tan arg",
                "unit window c64 init (-0,+0) of arg",
                "unit window c64 init (-0,-0) of arg",
                "unit window f32 init -0 of arg"):
        assert _entries(plain, tag, "stablehlo.reduce_window"), (
            tag, plain[tag])
    # The max of a broadcast run-time scalar, the sum of the program
    # argument moved -- a column of it, under a sharding constraint or
    # set_mesh, with a +0 init as a jnp array too --, a max with a +0 init
    # and a rank-0 window over the argument, and the integer unit-dim
    # reduce, unit window and rank-0 window of a computed value still fold.
    for tag in ("cummax len-1 of bcast", "cumsum len-1 of arg col",
                "cumsum len-1 of wsc arg", "cumsum len-1 set_mesh arg",
                "sum1 of arg col", "sum1 of i32 computed",
                "reduce max init0 of arg", "rank0 window add1 of arg",
                "cumsum len-1 of i32 computed",
                "rank0 window i32 add5 of computed",
                "unit window c64 init (+0,+0) of arg",
                "unit window f32 init +0 of arg"):
        assert not any(n.startswith("stablehlo.reduce")
                       for n, _ in plain[tag]), (tag, plain[tag])


def test_folds_through_nested_branches(tapes):
    plain, _ = tapes
    # A nested-jit callee's argument captured by a cond / switch branch
    # folds -- a reshape in the branch region, no reduce anywhere
    # (test_fold_of_callee_argument_captured_by_branch) -- and so does a
    # lambda body under an explicit mesh with the argument sharded P('x')
    # (test_unit_add_fold_under_explicit_mesh_body) ...
    for tag in ("nested cond sum1 of callee arg",
                "nested cond cumsum1 of callee arg",
                "nested cond win1 of callee arg",
                "nested switch sum1 of callee arg",
                "unit window lambda+ set_mesh P(x) arg",
                "reduce lambda+ set_mesh P(x) arg"):
        names = [n for n, _ in plain[tag]]
        assert not any(n.startswith(("stablehlo.reduce",
                                     "body:stablehlo.reduce"))
                       for n in names), (tag, plain[tag])
        assert ("stablehlo.reshape" in names or
                "body:stablehlo.reshape" in names), (tag, plain[tag])
    # ... while a loop carry, the callee's argument through a one-trip
    # fori_loop, keeps its reduce in the loop body
    # (test_fold_of_callee_loop_carry_declines), and a sum window whose body
    # has an optimization_barrier keeps the window
    # (test_unit_add_window_body_barrier).
    assert ("body:stablehlo.reduce" in
            [n for n, _ in plain["nested fori sum1 of carry"]]), (
        plain["nested fori sum1 of carry"])
    for tag in ("unit window ob(a+b) of arg", "unit window ob(a)+b of arg"):
        assert _entries(plain, tag, "stablehlo.reduce_window"), (
            tag, plain[tag])


def test_monoid_arms_need_a_monoid_body(tapes):
    plain, _ = tapes
    # `a + a` is no sum: the generic arms, not the monoid ones ...
    assert _entries(plain, "reduce a+a", "stablehlo.reduce.generic"), (
        plain["reduce a+a"])
    assert not _entries(plain, "reduce a+a", "stablehlo.reduce")
    # the generic window arm runs the body: a region follows its entry
    names = [n for n, _ in plain["window a+a"]]
    assert "stablehlo.reduce_window" in names and "region" in names, names
    # ... while jax's own bodies keep their fast paths: the monoid reduce,
    # the windowed monoid arm (no body region) and the scan peephole
    # (entry[0] == 0).
    assert _entries(plain, "sum f32", "stablehlo.reduce"), plain["sum f32"]
    assert not _entries(plain, "sum f32", "stablehlo.reduce.generic")
    (m,) = _entries(plain, "maxpool f32", "stablehlo.reduce_window")
    assert m[0] == 1, m
    assert "region" not in [n for n, _ in plain["maxpool f32"]]
    (c,) = _entries(plain, "cumsum f32", "stablehlo.reduce_window")
    assert c[0] == 0, c
    # max / prod / any keep the monoid reduce, argmax the arg-pair reduce
    for tag, name in (("max f32", "stablehlo.reduce"),
                      ("prod f32", "stablehlo.reduce"),
                      ("any bool", "stablehlo.reduce"),
                      ("argmax f32", "stablehlo.reduce.arg_pair")):
        assert _entries(plain, tag, name), (tag, plain[tag])
        assert not _entries(plain, tag, "stablehlo.reduce.generic"), (
            tag, plain[tag])


def test_skip_holes_prototype_is_off_by_default(tapes):
    # METALJAX_REDUCE_WINDOW_SKIP_HOLES (a measured prototype) changes only
    # the MODE of a window with holes -- the monoid fold (mode 5: kind, 1
    # for the sequential fold, the separable fold's linear-dimension cap 64)
    # becomes the prototype's materializing arm
    # (mode 3: kind) when the init is not the identity, generic 2 -> 4 --
    # and nothing without the variable.
    plain, skip = tapes
    a = _entries(plain, "win add 1 pad", "stablehlo.reduce_window")
    b = _entries(skip, "win add 1 pad", "stablehlo.reduce_window")
    assert len(a) == len(b) == 1, (a, b)
    assert a[0][:-4] == b[0][:-2], (a, b)
    assert a[0][-4:] == [5, 0, 1, 64] and b[0][-2:] == [3, 0], (a, b)
    for tag, before, after in (("win logaddexp pad", 2, 4),):
        a = _entries(plain, tag, "stablehlo.reduce_window")
        b = _entries(skip, tag, "stablehlo.reduce_window")
        assert len(a) == len(b) == 1 and len(a[0]) == len(b[0]), (a, b)
        diff = [(x, y) for x, y in zip(a[0], b[0]) if x != y]
        assert diff == [(before, after)], (tag, a, b)
    for tag in ("win add 0 pad", "win logaddexp nopad", "cumsum f32"):
        assert plain[tag] == skip[tag], (tag, plain[tag], skip[tag])


_SKIP_CHILD = r'''
import jax, jax.numpy as jnp, numpy as np
from jax import lax
F = np.float32
x4 = np.array([-3., -1., -2., 4.], F)
x46 = np.random.default_rng(5).standard_normal((4, 6)).astype(F)
gadd = lambda a, b: (a + b) * F(1)
rw = lambda init, op, wd, pad, bd=None: (lambda v: lax.reduce_window(
    v, init, op, wd, (1,) * len(wd), pad, bd))
cases = [
    (rw(F(1), lax.add, (2,), ((1, 0),)), x4),
    (rw(F(1), lax.add, (1,), ((1, 1),)), x4),
    (rw(F(1), lax.add, (2,), ((0, 0),), (2,)), x4),
    (rw(F(2), lax.mul, (2,), ((1, 1),)), x4),
    (rw(np.int32(5), lax.add, (3,), ((2, 2),)),
     np.array([1, 2, 3, 4], np.int32)),
    (rw(F(1), gadd, (2,), ((1, 0),)), x4),
    (rw(F(1), gadd, (3,), ((1, 1),), (2,)), x4),
    (rw(F(1), lambda a, b: a + b, (2, 1), "SAME", (2, 3)), x46),
    (lambda v: lax.cumlogsumexp(v, axis=1), x46),
]
cpu, metal = jax.devices("cpu")[0], jax.devices("metal")[0]
bad = 0
for i, (f, a) in enumerate(cases):
    with jax.default_device(cpu):
        want = np.asarray(jax.jit(f)(a))
    with jax.default_device(metal):
        got = np.asarray(jax.jit(f)(a))
        primal = got if a.dtype != F else np.asarray(
            jax.jit(lambda v: jax.jvp(f, (v,), (v,)))(a)[0])
    if not np.allclose(got, want, rtol=1e-5, atol=1e-5):
        bad += 1
        print("DIFF", i, want.tolist(), got.tolist())
    if not np.allclose(primal, got, rtol=1e-5, atol=1e-5):
        bad += 1
        print("SPLIT", i, primal.tolist(), got.tolist())
print("BAD", bad)
'''


def test_skip_holes_prototype_matches_cpu():
    # The prototype is what its measured cost is the cost OF: with it on,
    # the padding / base-dilation cases test_xla_cpu_graph_rewrites_not_
    # reproduced pins as divergent give XLA:CPU's answers, in the monoid and
    # the generic arm alike, and a JVP's primal still matches the plain call.
    import os
    import subprocess
    import sys
    env = dict(os.environ, METALJAX_REDUCE_WINDOW_SKIP_HOLES="1")
    proc = subprocess.run([sys.executable, "-c", _SKIP_CHILD], env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("BAD 0"), proc.stdout
