"""Two-operand reduces: jax's argmin/argmax, and everything else.

`LowerReduce` runs jax's argmax/argmin reduction (`lax.py`
`_compute_argminmax`) as one `kArgReduce` entry that never evaluates the
body: the max (min) along the axis, the first NaN winning both, ties broken
by POSITION, the inits ignored.  Through 0.11.9 the arm was taken for ANY
two-operand single-axis reduce whose body held a compare, read off the first
compare's direction -- so `lax.reduce` over a (values, weights) pair with a
max-and-sum body silently returned an argmax-gather instead.  The arm now
checks the body op for op against jax's reducer, the indices for an iota
along the axis, and the inits for the identities; anything else is the
generic reduce, which runs the body.

Round 3 tightened the match.  XLA folds a reduce body as body(acc, elem), and
jax's reducer is written with the ACCUMULATOR pair first, so the first NaN
wins; the mirrored body (element pair first, the natural spelling of a
hand-written argmax) lets the LAST NaN win and is not this reduction.  A
narrow index dtype whose iota wraps (`lax.argmax(x, 0, np.int8)` over 300
elements) breaks "lowest index == first position".  And the arm's VALUE
output is a canonicalized max, not XLA's fold (which keeps the later of two
tied zeros and the first NaN's bits), so the arm is taken only when nothing
reads it -- jax never does.  Under an explicit mesh (jax 0.12's
`make_mesh` default) jax wraps the iota, and under `jax.set_mesh` every body
value, in `sdy.sharding_constraint`; the match looks through it, and the
tape tests at the end pin that jax's argmax/argmin still take the arm.

Every value case compares Metal against XLA:CPU bit for bit.
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax

from helpers import run_metal, tape_of

NAN = np.float32(np.nan)


def _cpu(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]


def _check_bits(f, *args):
    got, want = run_metal(f, *args), _cpu(f, *args)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape
        assert g.tobytes() == w.tobytes(), f"metal {g} != cpu {w}"


def _jax_reducer(value_cmp=lax.gt):
    """jax's `_ArgMinMaxReducer`, spelled out so a test can vary one part."""
    def body(op, acc):
        (ov, oi), (av, ai) = op, acc
        pick_val = lax.bitwise_or(value_cmp(ov, av), lax.ne(ov, ov))
        pick_idx = lax.bitwise_or(
            pick_val, lax.bitwise_and(lax.eq(ov, av), lax.lt(oi, ai)))
        return lax.select(pick_val, ov, av), lax.select(pick_idx, oi, ai)
    return body


V = np.array([1.0, 5.0, 3.0, 5.0, 2.0], np.float32)
W = np.array([10.0, 20.0, 30.0, 40.0, 50.0], np.float32)


# --- not argmax: the generic reduce must run these bodies -----------------

def test_max_and_sum_pair():
    def f(v, w):
        def body(a, b):
            (av, aw), (bv, bw) = a, b
            return lax.select(av > bv, av, bv), aw + bw
        return lax.reduce((v, w), (np.float32(-np.inf), np.float32(0)), body,
                          (0,))
    _check_bits(f, V, W)


def test_max_and_min_pair():
    def f(v, w):
        def body(a, b):
            (av, aw), (bv, bw) = a, b
            return lax.select(av > bv, av, bv), lax.select(aw < bw, aw, bw)
        return lax.reduce((v, w), (np.float32(-np.inf), np.float32(np.inf)),
                          body, (0,))
    _check_bits(f, V, W)


def test_argmax_reducer_over_non_iota_indices():
    """jax's reducer exactly, but the indices are an operand (descending), so
    a tie goes to the lowest index VALUE, not the first position: 5.0 sits at
    positions 1 and 3, whose indices are 3 and 1."""
    def f(v, idx):
        return lax.reduce((v, idx), (np.float32(-np.inf), np.int32(0)),
                          _jax_reducer(), (0,))
    _check_bits(f, V, np.arange(4, -1, -1, dtype=np.int32))


def test_argmax_reducer_with_a_winning_init():
    """jax's reducer and an iota, but an init above every value: XLA folds it
    in and it wins, which `kArgReduce` (it ignores the inits) cannot see."""
    def f(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 0)
        return lax.reduce((v, idx), (np.float32(10.0), np.int32(0)),
                          _jax_reducer(), (0,))
    _check_bits(f, V)


def test_argmax_reducer_with_a_tie_breaking_index_init():
    """The values are all the identity, so every element ties the init; the
    init's index -1 is the lowest and wins."""
    def f(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 0)
        return lax.reduce((v, idx), (np.float32(-np.inf), np.int32(-1)),
                          _jax_reducer(), (0,))
    _check_bits(f, np.full((4,), -np.inf, np.float32))


def test_argmin_reducer_with_totalorder_value_compare():
    """jax's reducer with its value compare made TOTALORDER (`lt_to_p`): -0
    now orders below +0, so argmin picks position 1, not the tie at 0."""
    def f(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 0)
        return lax.reduce((v, idx), (np.float32(np.inf), np.int32(0)),
                          _jax_reducer(lambda a, b: lax.lt_to_p.bind(a, b)),
                          (0,))
    _check_bits(f, np.array([0.0, -0.0, 1.0], np.float32))


def test_argmax_reducer_over_an_empty_axis():
    """An empty reduced axis returns the inits (XLA); `kArgReduce` returned
    zeros."""
    def f(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 1)
        return lax.reduce((v, idx), (np.float32(-np.inf), np.int32(0)),
                          _jax_reducer(), (1,))
    _check_bits(f, np.zeros((3, 0), np.float32))


# --- jax's own argmax/argmin: still the fast arm, still right --------------

ARGS = {
    "f32": np.array([[1.0, NAN, np.inf, NAN, 3.0],
                     [0.0, -0.0, 1.0, 2.0, 2.0],
                     [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf]],
                    np.float32),
    "bf16": np.array([[1.0, 4.0, 4.0, -2.0], [np.nan, 1.0, np.nan, 0.0]],
                     ml_dtypes.bfloat16),
    "f16": np.array([[1.0, 4.0, 4.0, -2.0], [-np.inf, 1.0, np.nan, 0.0]],
                    np.float16),
    "i32": np.array([[3, -7, 3, 9, 9], [np.iinfo(np.int32).min] * 5],
                    np.int32),
    "u8": np.array([[3, 0, 255, 255], [0, 0, 0, 0]], np.uint8),
}


@pytest.mark.parametrize("dtype", sorted(ARGS))
@pytest.mark.parametrize("axis", [0, 1])
def test_jax_argmax_argmin(dtype, axis):
    x = ARGS[dtype]
    _check_bits(lambda x: (jnp.argmax(x, axis=axis), jnp.argmin(x, axis=axis),
                           jnp.argmax(x, axis=axis, keepdims=True)), x)


def test_jax_argmax_vmapped_and_in_scan():
    x = np.random.default_rng(3).standard_normal((6, 4, 5)).astype(np.float32)
    x[2, 1, 3] = np.nan

    def f(x):
        a = jax.vmap(lambda r: jnp.argmax(r, axis=-1))(x)
        _, b = lax.scan(lambda c, r: (c, jnp.argmin(r, axis=0)), 0, x)
        return a, b
    _check_bits(f, x)


# --- round 3: the mirrored body, a wrapping index, a consumed value -------

def _f32bits(*u):
    return np.array(u, np.uint32).view(np.float32)


def _mirrored(is_max):
    r = _jax_reducer(lax.gt if is_max else lax.lt)
    return lambda acc, x: r(x, acc)


@pytest.mark.parametrize("is_max", [True, False], ids=["max", "min"])
@pytest.mark.parametrize("x", [
    np.array([2.0, NAN, 5.0, NAN, 1.0], np.float32),
    np.array([1.0, -NAN, NAN], np.float32),
    _f32bits(0x7FC00001, 0x3F800000, 0x7FC00002),
], ids=["two_nans", "signed_nans", "nan_payloads"])
def test_mirrored_reducer_lets_the_last_nan_win(x, is_max):
    """XLA folds body(acc, elem): with the element pair first, a later NaN
    replaces an earlier one.  `kArgReduce` returned the first NaN's index."""
    def f(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 0)
        init = np.float32(-np.inf if is_max else np.inf)
        return lax.reduce((v, idx), (init, np.int32(0)), _mirrored(is_max),
                          (0,))[1]
    _check_bits(f, x)


def test_mirrored_reducer_rows():
    x = np.array([[2.0, NAN, 5.0, NAN, 1.0], [NAN, 3.0, 3.0, 0.0, NAN]],
                 np.float32)

    def f(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 1)
        return lax.reduce((v, idx), (np.float32(-np.inf), np.int32(0)),
                          _mirrored(True), (1,))[1]
    _check_bits(f, x)


@pytest.mark.parametrize("dtype,hi", [(np.int8, 130), (np.uint8, 266)],
                         ids=["int8", "uint8"])
def test_argmax_index_dtype_that_wraps(dtype, hi):
    """jax does not check that the axis fits `index_dtype`: over 300
    elements an int8 iota wraps (position 130 is -126), and the reducer's
    tie-break compares the wrapped VALUES -- so of two maxima at 20 and `hi`,
    XLA returns the one with the lower wrapped index."""
    x = np.zeros(300, np.float32)
    x[20] = x[hi] = 1.0
    _check_bits(lambda x: (lax.argmax(x, 0, dtype), lax.argmin(-x, 0, dtype)),
                x)


@pytest.mark.parametrize("x", [
    np.array([0.0, -0.0], np.float32),
    np.array([-0.0, 0.0], np.float32),
    np.array([-1.0, 0.0, -0.0], np.float32),
    np.array([1.0, -NAN, NAN], np.float32),
    _f32bits(0x7FC00001, 0x3F800000, 0x7FC00002),
], ids=["z+-", "z-+", "z-1+-", "signed_nans", "nan_payloads"])
@pytest.mark.parametrize("is_max", [True, False], ids=["max", "min"])
def test_jax_reducer_value_output(x, is_max):
    """jax's reducer exactly, iota and identity inits, but the VALUE output
    returned too: XLA's fold keeps the later of two tied zeros and the first
    NaN's sign and payload; `kArgReduce`'s value is a canonicalized max.
    (Selects are moves, so the generic reduce is bit-exact here.)"""
    def f(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 0)
        init = np.float32(-np.inf if is_max else np.inf)
        return lax.reduce((v, idx), (init, np.int32(0)),
                          _jax_reducer(lax.gt if is_max else lax.lt), (0,))
    _check_bits(f, x)


# --- the arm is TAKEN where it should be ---------------------------------

_TAPE_PRELUDE = """
import numpy as np, jax, jax.numpy as jnp, ml_dtypes
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P
metal = jax.devices("metal")[0]
mesh = jax.make_mesh((1,), ("x",), devices=[metal])
def put(x, how):
    if how == "plain":
        return jax.device_put(x, metal)
    return jax.device_put(x, NamedSharding(mesh, P()))
def run(f, how, *args):
    if how == "set_mesh":
        with jax.set_mesh(mesh):
            return jax.tree.map(np.asarray,
                                jax.jit(f)(*[put(a, how) for a in args]))
    with jax.default_device(metal):
        return jax.tree.map(np.asarray,
                            jax.jit(f)(*[put(a, how) for a in args]))
"""


def _arms(src):
    tape = tape_of(_TAPE_PRELUDE + src)
    return [ln for ln in tape.splitlines()
            if "stablehlo.reduce" in ln and "[tape]" in ln]


@pytest.mark.parametrize("how", ["plain", "explicit", "set_mesh"])
@pytest.mark.parametrize("dtype", ["np.float32", "ml_dtypes.bfloat16",
                                   "np.int32"])
@pytest.mark.parametrize("fn", ["argmax", "argmin"])
def test_jax_argminmax_takes_the_arm(fn, dtype, how):
    """jnp.argmax/argmin is ONE `reduce.arg_pair` entry -- also on an input
    placed on an explicit mesh, where jax 0.12 wraps the iota (and, under
    `jax.set_mesh`, every body value) in `sdy.sharding_constraint`: through
    round 2 that fell to the generic reduce, 2.4-3.5x slower."""
    arms = _arms(f"""
x = (np.arange(24) % 7).reshape(4, 6).astype({dtype})
run(lambda x: (jnp.{fn}(x, axis=1), jnp.{fn}(x, axis=0)), "{how}", x)
""")
    assert len(arms) == 2 and all("reduce.arg_pair" in a for a in arms), arms


def test_index_dtype_that_fits_takes_the_arm():
    """int8 indices over 128 elements: every position fits, the arm runs."""
    arms = _arms("""
x = np.arange(128).astype(np.float32)
run(lambda x: lax.argmax(x, 0, np.int8), "plain", x)
""")
    assert len(arms) == 1 and "reduce.arg_pair" in arms[0], arms


@pytest.mark.parametrize("case", ["mirrored", "value_used", "int8_wraps"])
def test_not_jax_argmax_is_the_generic_reduce(case):
    src = {
        "mirrored": """
def body(acc, x):
    (av, ai), (xv, xi) = acc, x
    pv = lax.bitwise_or(lax.gt(xv, av), lax.ne(xv, xv))
    pi = lax.bitwise_or(pv, lax.bitwise_and(lax.eq(xv, av), lax.lt(xi, ai)))
    return lax.select(pv, xv, av), lax.select(pi, xi, ai)
f = lambda v: lax.reduce((v, lax.broadcasted_iota(np.int32, v.shape, 0)),
                         (np.float32(-np.inf), np.int32(0)), body, (0,))[1]
""",
        "value_used": """
def body(op, acc):
    (ov, oi), (av, ai) = op, acc
    pv = lax.bitwise_or(lax.gt(ov, av), lax.ne(ov, ov))
    pi = lax.bitwise_or(pv, lax.bitwise_and(lax.eq(ov, av), lax.lt(oi, ai)))
    return lax.select(pv, ov, av), lax.select(pi, oi, ai)
f = lambda v: lax.reduce((v, lax.broadcasted_iota(np.int32, v.shape, 0)),
                         (np.float32(-np.inf), np.int32(0)), body, (0,))
""",
        "int8_wraps": """
f = lambda v: lax.argmax(v, 0, np.int8)
""",
    }[case]
    arms = _arms(src + """
run(f, "plain", np.arange(300).astype(np.float32))
""")
    assert len(arms) == 1 and "reduce.generic" in arms[0], arms
