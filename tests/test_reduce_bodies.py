"""Bodies the lowering READS instead of running.

Several arms never evaluate a region: they recognize what it computes and run
their own kernel.  The monoid arms of reduce and reduce_window (and the
cumulative peephole, and msl_scan's in-kernel sum) named the reduction by the
body's first op; select_and_gather_add took any body with one compare and
enough selects; select_and_scatter read its select's direction and its
scatter body's op name; the scatter combiner did not check that the body
returns the op it names.  So through 0.11.9 a body that uses one argument
twice -- `max(b, b)`, `a + a` -- or picks the wrong pair, or returns an
argument, silently ran as the textbook reduction instead.  Now each arm
checks the body op for op (metal_alias.h `BinaryBodyOp`, `MatchSelectGather`,
the select/scatter checks): anything else is the generic fold, which lowers
the body, or -- where there is none (select_and_scatter) -- a decline that
names it.

A caveat for the generic fold: it combines adjacent halves (a balanced tree),
where XLA:CPU folds left to right.  The two agree for an associative body,
which every legal reduce body is; for a non-associative one such as `b + b`
XLA leaves the result implementation-defined, so those cases are checked by
the tape only.  The tree keeps the elements in order and folds the init in
once, as the accumulator: an odd level's last element is carried up.
Through 0.11.9 it was PADDED with the init, an extra right-hand element,
which a body whose init is only a left identity lets win -- `max(b, b)` at
an odd extent returned the init, and so did a select-gather body with a NaN
init (what jax's max-pool JVP writes on an infinity-free f8 grid) whenever
it reached the fold.

Every value case compares Metal against XLA:CPU bit for bit.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from helpers import run_metal, run_module, tape_of

X = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0], np.float32)
NINF = np.float32(-np.inf)


def _cpu(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]


def _run_cpu(text, args):
    from jax._src.lib import xla_client as xc

    cpu = jax.devices("cpu")[0]
    exe = cpu.client.compile_and_load(text, [cpu], xc.CompileOptions())
    outs = exe.execute([jax.device_put(np.asarray(a), cpu) for a in args])
    return [np.asarray(o) for o in outs]


def _same_bits(xs, ys):
    return len(xs) == len(ys) and all(
        x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        for x, y in zip(xs, ys))


def _check_bits(f, *args):
    got, want = run_metal(f, *args), _cpu(f, *args)
    assert _same_bits(got, want), f"metal {got} != cpu {want}"


# --- reduce / reduce_window: the monoid arms -------------------------------

REDUCE_BODIES = {
    "max(a,a)": (lambda a, b: jnp.maximum(a, a), NINF),
    "max(b,b)": (lambda a, b: jnp.maximum(b, b), NINF),
    "min(b,b)": (lambda a, b: jnp.minimum(b, b), np.float32(np.inf)),
    "max(a,b)": (lambda a, b: jnp.maximum(a, b), NINF),   # control
}


@pytest.mark.parametrize("name", sorted(REDUCE_BODIES))
def test_reduce_body_using_one_argument(name):
    body, init = REDUCE_BODIES[name]
    _check_bits(lambda v: lax.reduce(v, init, body, (0,)), X)


@pytest.mark.parametrize("name", sorted(REDUCE_BODIES))
def test_reduce_body_using_one_argument_rows(name):
    """The same over one axis of a matrix: a body that ignores the array
    argument (`max(a, a)`) folds to the init's own rank-0 shape, which the
    generic reduce now broadcasts to the result's."""
    body, init = REDUCE_BODIES[name]
    _check_bits(lambda v: lax.reduce(v, init, body, (1,)), X.reshape(2, 4))


@pytest.mark.parametrize("name", sorted(REDUCE_BODIES))
def test_reduce_window_body_using_one_argument(name):
    body, init = REDUCE_BODIES[name]
    _check_bits(lambda v: lax.reduce_window(v, init, body, (2,), (2,),
                                            "VALID"), X)


@pytest.mark.parametrize("name", ["max(a,a)", "max(b,b)", "max(a,b)"])
def test_cumulative_window_body_using_one_argument(name):
    """The cumulative peephole (a full-width window, prefix-padded): with
    `max(b, b)` every window returns its last element, so the result is the
    input itself, not its running max."""
    body, init = REDUCE_BODIES[name]
    n = X.shape[0]
    _check_bits(lambda v: lax.reduce_window(v, init, body, (n,), (1,),
                                            ((n - 1, 0),)), X)


@pytest.mark.parametrize("n", [3, 5, 7])
@pytest.mark.parametrize("name", sorted(REDUCE_BODIES))
def test_reduce_body_using_one_argument_odd(name, n):
    """At an odd extent the generic fold has an unpaired element on some
    level.  `max(b, b)` keeps the right operand, so XLA returns the LAST
    element; padding that level with the init (-inf) made the init win."""
    body, init = REDUCE_BODIES[name]
    _check_bits(lambda v: lax.reduce(v, init, body, (0,)), X[:n])


@pytest.mark.parametrize("name", sorted(REDUCE_BODIES))
def test_reduce_body_using_one_argument_odd_rows(name):
    body, init = REDUCE_BODIES[name]
    _check_bits(lambda v: lax.reduce(v, init, body, (1,)),
                np.concatenate([X, X[:2]]).reshape(2, 5))


@pytest.mark.parametrize("w", [3, 5])
@pytest.mark.parametrize("name", sorted(REDUCE_BODIES))
def test_reduce_window_body_using_one_argument_odd(name, w):
    body, init = REDUCE_BODIES[name]
    _check_bits(lambda v: lax.reduce_window(v, init, body, (w,), (1,),
                                            "VALID"), X)


def _reduce_entries(src):
    return [ln for ln in tape_of(src).splitlines()
            if re.search(r"\[tape\] stablehlo\.reduce[ .]", ln)]


_BODIES_BY_TAPE = [
    ("lambda a, b: b + b", False),
    ("lambda a, b: a * a", False),
    ("lambda a, b: b + a", True),       # either operand order is the monoid
    ("lax.add", True),
]


@pytest.mark.parametrize("body,monoid", _BODIES_BY_TAPE)
def test_reduce_arm_by_tape(body, monoid):
    """A non-associative body (`b + b`) has no XLA-defined value -- XLA:CPU
    folds left to right, and even simplifies a one-element reduce to the
    element itself -- so the ARM is what is checked: the monoid entry only
    for a true monoid, the generic fold otherwise."""
    entries = _reduce_entries(f"""
import numpy as np, jax
from jax import lax
with jax.default_device(jax.devices("metal")[0]):
    np.asarray(jax.jit(lambda v: lax.reduce(v, np.float32(0), {body}, (0,)))(
        np.arange(8, dtype=np.float32)))
""")
    want = "stablehlo.reduce " if monoid else "stablehlo.reduce.generic"
    assert len(entries) == 1 and want in entries[0], entries


@pytest.mark.parametrize("body,monoid", _BODIES_BY_TAPE)
def test_reduce_window_arm_by_tape(body, monoid):
    """The same for reduce_window: its generic fold runs the body as a
    region, the monoid arm has none."""
    tape = tape_of(f"""
import numpy as np, jax
from jax import lax
with jax.default_device(jax.devices("metal")[0]):
    np.asarray(jax.jit(lambda v: lax.reduce_window(
        v, np.float32(0), {body}, (2,), (2,), "VALID"))(
        np.arange(8, dtype=np.float32)))
""")
    lines = [ln for ln in tape.splitlines() if "[tape]" in ln]
    assert any("stablehlo.reduce_window" in ln for ln in lines), lines
    assert any("region" in ln for ln in lines) != monoid, lines


# --- msl_scan's in-kernel sum ----------------------------------------------

@pytest.mark.parametrize("body,monoid", _BODIES_BY_TAPE[:1] + _BODIES_BY_TAPE[2:])
def test_msl_scan_reduce_by_tape(body, monoid):
    """Inside a scan body a multiply + reduce contraction (texmo's lrnn
    shape) is msl_scan's in-kernel dot: only a body that is `a + b` gets the
    kernel; `b + b` leaves the loop to the interpreter, whose generic reduce
    runs the body."""
    tape = tape_of(f"""
import numpy as np, jax, jax.numpy as jnp
from jax import lax
rng = np.random.default_rng(0)
w = (rng.standard_normal((8, 8)) / 8).astype(np.float32)
def f(h0, xs, w):
    def cell(h, x):
        r = lax.reduce(h[:, :, None] * w[None, :, :], np.float32(0), {body},
                       (1,))
        h = jnp.tanh(r + x)
        return h, h
    return lax.scan(cell, h0, xs)
xs = rng.standard_normal((6, 4, 8)).astype(np.float32)
with jax.default_device(jax.devices("metal")[0]):
    jax.tree.map(np.asarray, jax.jit(f)(np.zeros((4, 8), np.float32), xs, w))
""")
    assert ("metaljax.msl_scan" in tape) == monoid, tape[-3000:]


# --- select_and_gather_add (the max-pool JVP) --------------------------------

_SGA = """
module @sga {
  func.func public @main(%x: tensor<8xf32>, %t: tensor<8xf32>) -> tensor<4xf32> {
    %vinit = stablehlo.constant dense<VINIT> : tensor<f32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %0:2 = "stablehlo.reduce_window"(%x, %t, %vinit, %zero) ({
    ^bb0(%kx: tensor<f32>, %vx: tensor<f32>, %ky: tensor<f32>, %vy: tensor<f32>):
      %w = stablehlo.compare DIR, %kx, %ky, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %a = stablehlo.select %w, %kx, %ky : tensor<i1>, tensor<f32>
      %b = stablehlo.select %w, %vx, %vy : tensor<i1>, tensor<f32>
      stablehlo.return %a, %b : tensor<f32>, tensor<f32>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 2>} : (tensor<8xf32>, tensor<8xf32>, tensor<f32>, tensor<f32>) -> (tensor<4xf32>, tensor<4xf32>)
    return %0#1 : tensor<4xf32>
  }
}
"""
_SGA_K = np.array([1.0, 1.0, 3.0, 2.0, 5.0, 5.0, 0.0, 4.0], np.float32)
_SGA_T = np.arange(10, 18, dtype=np.float32)


@pytest.mark.parametrize("dir_,vinit,k", [
    ("GE", "0xFF800000", _SGA_K),        # jax's: the arm (control)
    ("GT", "0xFF800000", _SGA_K),        # strict: ties go to the LAST
    ("GE", "0.0", _SGA_K - 10.0),        # a winning init: XLA returns it
], ids=["jax_ge", "strict_gt", "winning_init"])
def test_select_and_gather_add_bodies(dir_, vinit, k):
    text = _SGA.replace("DIR", dir_).replace("VINIT", vinit)
    args = (k, _SGA_T)
    want = _run_cpu(text, args)
    if dir_ != "GE" or vinit != "0xFF800000":
        # the case must tell itself apart from jax's body
        jax_body = _SGA.replace("DIR", "GE").replace("VINIT", "0xFF800000")
        assert not _same_bits(want, _run_cpu(jax_body, args))
    got = run_module(text, args)
    assert _same_bits(got, want), f"metal {got} != cpu {want}"


_SGA3 = (_SGA.replace("tensor<4xf32>", "tensor<6xf32>")
        .replace("window_dimensions = array<i64: 2>, window_strides = "
                 "array<i64: 2>", "window_dimensions = array<i64: 3>, "
                 "window_strides = array<i64: 1>"))


@pytest.mark.parametrize("dir_", ["GE", "GT"])
def test_select_and_gather_add_nan_init_generic_fold(dir_):
    """A NaN value init through the GENERIC fold, at an odd window (3).  XLA
    folds the init as the accumulator: `compare GE|GT, NaN, k` is false, so
    the first element replaces it and the NaN is never seen again.  The fold
    used to pad odd levels with the init as an extra ELEMENT, where
    `GE(k, NaN)` is false the other way and the NaN won: every window came
    back with the init's tangent, 0.  f32 has infinities, so even GE is no arm here (the
    arm takes a NaN init only on an infinity-free grid, as jax writes it)."""
    text = _SGA3.replace("DIR", dir_).replace("VINIT", "0x7FC00000")
    assert "array<i64: 3>" in text and "tensor<6xf32>" in text
    args = (_SGA_K, _SGA_T)
    want = _run_cpu(text, args)
    assert not np.any(want[0] == 0.0), want   # no window keeps the init
    got = run_module(text, args)
    assert _same_bits(got, want), f"metal {got} != cpu {want}"


# --- the max/min-pool JVP on float grids without infinities ----------------
#
# jax's `_select_and_gather_add_lowering` writes the key init as
# `np.array(-inf if GE else inf, dtype)`: a NaN on the grids that have NaNs
# but no infinities (0xFF / 0x7F on f8E4M3FN, 0x80 on the FNUZ types, 0xFF
# on the unsigned f8E8M0FNU).  An unreleased version of `MatchSelectGather`
# wanted the largest finite value there, declined jax's own program, and the
# generic fold's odd-level padding let the NaN init win: every odd window
# (3, 5, 3x3) returned a zero tangent (NaN on f8E8M0FNU, whose 0 is a NaN).
# 0.11.9 took the arm and was right.

_INF_FREE = ["float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2fnuz",
             "float8_e4m3b11fnuz", "float8_e8m0fnu"]

_POOL_RNG = np.random.default_rng(1)
_POOL_X = _POOL_RNG.integers(-6, 7, (1, 7, 7, 2)).astype(np.float32) / 2
_POOL_T = _POOL_RNG.integers(1, 9, (1, 7, 7, 2)).astype(np.float32)
_POOL_X1 = np.array([1.0, 3.0, 2.0, 3.0, 0.5, 4.0, 1.0, 2.0], np.float32)
_POOL_T1 = np.arange(1, 9, dtype=np.float32)
_POOLS = {
    # (window, strides, padding, x, t)
    "3wide": ((3,), (1,), "VALID", _POOL_X1, _POOL_T1),
    "3x3s2_valid": ((1, 3, 3, 1), (1, 2, 2, 1), "VALID", _POOL_X, _POOL_T),
    "3x3s2_same": ((1, 3, 3, 1), (1, 2, 2, 1), "SAME", _POOL_X, _POOL_T),
}


def _pool_jvp(kind, window, strides, padding, shape):
    """jax.jvp of jax's max (min) pool primitive, whose JVP is
    select_and_gather_add.  Bound directly: `lax.reduce_window` reaches the
    primitive only when its init equals jax's identity, and on f8E8M0FNU
    jax's identity is a NaN (`dtypes.supports_inf` says True there), which
    nothing equals."""
    from jax._src.lax import windowed_reductions as wr

    red = wr._reduce_window_max if kind == "max" else wr._reduce_window_min
    pads = lax.padtype_to_pads(shape, window, strides, padding)

    def f(x, t):
        return jax.jvp(lambda y: red(y, window, strides, pads), (x,), (t,))[1]
    return f


def _pool_args(dt, x, t):
    # f8E8M0FNU is unsigned with no zero: keep the keys positive.
    if dt.__name__ == "float8_e8m0fnu":
        x = np.abs(x) + 0.5
    return x.astype(dt), t.astype(dt)


@pytest.mark.parametrize("pool", sorted(_POOLS))
@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("dtype", _INF_FREE)
def test_pool_jvp_on_inf_free_grids(dtype, kind, pool):
    import ml_dtypes

    dt = getattr(ml_dtypes, dtype)
    window, strides, padding, x, t = _POOLS[pool]
    _check_bits(_pool_jvp(kind, window, strides, padding, x.shape),
                *_pool_args(dt, x, t))


@pytest.mark.parametrize("dtype", _INF_FREE + ["float8_e5m2", "bfloat16"])
def test_pool_jvp_on_inf_free_grids_takes_the_arm(dtype):
    """The max- and min-pool JVPs are both the one-entry select-gather arm:
    two four-operand reduce_window entries and no region (the generic fold
    lowers its body as one).  e5m2 and bf16, which have infinities, are
    controls."""
    lines = _window_entries(f"""
import numpy as np, jax, ml_dtypes
from jax import lax
from jax._src.lax import windowed_reductions as wr
x = np.full((1, 7, 7, 2), 2.0, ml_dtypes.{dtype})
pads = lax.padtype_to_pads(x.shape, (1, 3, 3, 1), (1, 2, 2, 1), "SAME")
for red in (wr._reduce_window_max, wr._reduce_window_min):
    f = lambda x, t, red=red: jax.jvp(lambda y: red(
        y, (1, 3, 3, 1), (1, 2, 2, 1), pads), (x,), (t,))[1]
    with jax.default_device(jax.devices("metal")[0]):
        np.asarray(jax.jit(f)(x, x))
""")
    gathers = [ln for ln in lines
               if re.search(r"stablehlo\.reduce_window [0-9]+,[0-9]+,[0-9]+,"
                            r"[0-9]+ -> [0-9]+,[0-9]+ ", ln)]
    assert len(gathers) == 2, lines
    assert not any("region" in ln for ln in lines), lines


def _window_entries(src):
    tape = tape_of(src)
    return [ln for ln in tape.splitlines() if "[tape]" in ln]


@pytest.mark.parametrize("swap", [False, True], ids=["jax", "swapped"])
def test_select_and_gather_add_arm_by_tape(swap):
    """jax's max-pool JVP is the one-entry arm (no region); a body whose
    tangent select is swapped is the generic fold (a region) -- not checked
    by value, since it is not associative and XLA leaves its result
    implementation-defined."""
    text = _SGA.replace("DIR", "GE").replace("VINIT", "0xFF800000")
    if swap:
        text = text.replace("%w, %vx, %vy", "%w, %vy, %vx")
    lines = _window_entries(f"""
import numpy as np, jax
from jax._src.lib import xla_client as xc
dev = jax.devices("metal")[0]
exe = dev.client.compile_and_load({text!r}, [dev], xc.CompileOptions())
exe.execute([jax.device_put(np.zeros(8, np.float32), dev)] * 2)
""")
    has_region = any("region" in ln for ln in lines)
    assert any("stablehlo.reduce_window" in ln for ln in lines), lines
    assert has_region == swap, lines


# --- select_and_scatter (the max-pool gradient) ------------------------------

_SAS = """
module @sas {
  func.func public @main(%x: tensor<8xf32>, %s: tensor<4xf32>) -> tensor<8xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %0 = "stablehlo.select_and_scatter"(%x, %s, %zero) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = stablehlo.compare SELECT, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }, {
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.add SCATTER : tensor<f32>
      stablehlo.return %r : tensor<f32>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 2>} : (tensor<8xf32>, tensor<4xf32>, tensor<f32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""
_SAS_X = np.array([1.0, 1.0, 3.0, 2.0, 5.0, 5.0, 0.0, 4.0], np.float32)
_SAS_S = np.array([10.0, 20.0, 30.0, 40.0], np.float32)


def _sas(select, scatter):
    return _SAS.replace("SELECT", select).replace("SCATTER", scatter)


def test_select_and_scatter_jax_body():
    text = _sas("GE, %a, %b", "%a, %b")
    args = (_SAS_X, _SAS_S)
    got, want = run_module(text, args), _run_cpu(text, args)
    assert _same_bits(got, want), f"metal {got} != cpu {want}"


@pytest.mark.parametrize("select,scatter,why", [
    ("GT, %a, %b", "%a, %b", "select_and_scatter compare GT"),
    ("GE, %b, %a", "%a, %b", "select_and_scatter bodies"),
    ("GE, %a, %b", "%b, %b", "select_and_scatter bodies"),
], ids=["strict_gt", "swapped_select", "doubling_scatter"])
def test_select_and_scatter_other_bodies_decline(select, scatter, why):
    """No generic fallback exists for select_and_scatter, so a body that is
    not jax's declines by name instead of running as one (each of these
    differs from jax's body on XLA:CPU)."""
    text = _sas(select, scatter)
    args = (_SAS_X, _SAS_S)
    assert not _same_bits(_run_cpu(text, args),
                          _run_cpu(_sas("GE, %a, %b", "%a, %b"), args))
    with pytest.raises(Exception, match=why):
        run_module(text, args)


# --- the scatter combiner ----------------------------------------------------

_SCATTER = """
module @sc {
  func.func public @main(%x: tensor<4xf32>, %i: tensor<2x1xi32>, %u: tensor<2xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.scatter"(%x, %i, %u) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return RET : tensor<f32>
    }) {indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false} : (tensor<4xf32>, tensor<2x1xi32>, tensor<2xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""


_SCATTER_ARGS = (np.array([1.0, 2.0, 3.0, 4.0], np.float32),
                 np.array([[1], [3]], np.int32),
                 np.array([10.0, 20.0], np.float32))


def test_scatter_combiner_add():
    text = _SCATTER.replace("RET", "%r")
    got, want = run_module(text, _SCATTER_ARGS), _run_cpu(text, _SCATTER_ARGS)
    assert _same_bits(got, want), f"metal {got} != cpu {want}"


def test_scatter_combiner_returning_the_operand_is_no_add():
    """A body that computes an add and returns the OPERAND is no add (XLA
    leaves the operand as it is).  The module reaches the plugin with the
    dead add already dropped, so this declines as a body returning a
    non-update value -- on the round-2 binary too; the combiner's own check
    of what the body returns is defense in depth, pinned here."""
    text = _SCATTER.replace("RET", "%a")
    assert not _same_bits(_run_cpu(text, _SCATTER_ARGS),
                          _run_cpu(_SCATTER.replace("RET", "%r"),
                                   _SCATTER_ARGS))
    with pytest.raises(Exception, match="scatter body"):
        run_module(text, _SCATTER_ARGS)
