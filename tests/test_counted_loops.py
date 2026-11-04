"""While loops the lowering calls "counted": the trip count is read off the
IR, and the cond is never evaluated.

`AnalyzeCounted` recognizes jax's scan / fori_loop shape -- a cond
`i < N` and a body returning `i + 1` -- and the executor then runs
`N - start` iterations without ever evaluating the cond (and an msl_scan
kernel bakes the trip count in).  That is the loop only when the counter's
arithmetic is exact INTEGER arithmetic.  Through 0.11.9 a FLOAT counter was
taken too, with its constants truncated (`SplatInt`): `i < 2.5` ran 2
iterations where XLA runs 3, a step of 1.5 counted as 1, a carried or
captured bound or a non-integral start was truncated at run time.  Plain
`lax.while_loop`, silently wrong.  A float counter now takes the dynamic
path, which evaluates the cond every iteration; integer counters (every
scan and fori_loop jax emits) are unchanged.

Every case compares Metal against XLA:CPU bit for bit: the values are small
integers in f32, exact on both.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from helpers import run_metal, tape_of


def _cpu(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]


def _check_bits(f, *args):
    got, want = run_metal(f, *args), _cpu(f, *args)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape
        assert g.tobytes() == w.tobytes(), f"metal {g} != cpu {w}"


def _float_loop(start, bound, step, h, dtype=np.float32):
    def body(c):
        i, h = c
        return i + jnp.asarray(step, dtype), h + 1.0
    return lax.while_loop(lambda c: c[0] < jnp.asarray(bound, dtype), body,
                          (jnp.asarray(start, dtype), h))


H4 = np.zeros((4,), np.float32)

# (start, bound, step, dtype): XLA's trip count, and what truncation made of
# it.  The last two are integral and were always right; they stay counted
# in spirit (the dynamic path gives the same answer) and pin that the fix
# changed nothing for them.
FLOAT_LOOPS = {
    "bound_2.5": (0.0, 2.5, 1.0, np.float32),      # 3 trips; was 2
    "step_1.5": (0.0, 10.0, 1.5, np.float32),      # 7 trips; was 10
    "bound_f16_2.5": (0.0, 2.5, 1.0, np.float16),  # 3 trips; was 2
    "bound_bf16_2.5": (0.0, 2.5, 1.0, jnp.bfloat16),
    "integral_f32": (0.0, 10.0, 1.0, np.float32),  # 10 trips, both
    "integral_f16": (2.0, 9.0, 1.0, np.float16),   # 7 trips, both
}


@pytest.mark.parametrize("name", sorted(FLOAT_LOOPS))
def test_float_counter_static(name):
    start, bound, step, dtype = FLOAT_LOOPS[name]
    _check_bits(lambda h: _float_loop(start, bound, step, h, dtype), H4)


def test_float_counter_carried_bound():
    """The bound rides in the loop state (Counted::kCarry): 3.5 is 4 trips,
    and truncating it at run time made 3."""
    def f(lim, h):
        def body(c):
            i, l, h = c
            return i + 1.0, l, h + 1.0
        return lax.while_loop(lambda c: c[0] < c[1], body,
                              (np.float32(0.0), lim, h))
    _check_bits(f, np.float32(3.5), H4)


def test_float_counter_captured_bound():
    """The bound is captured by the cond from the enclosing scope
    (Counted::kValue)."""
    def f(lim, h):
        def body(c):
            i, h = c
            return i + 1.0, h + 1.0
        return lax.while_loop(lambda c: c[0] < lim, body, (np.float32(0.0), h))
    _check_bits(f, np.float32(3.5), H4)


def test_float_counter_runtime_start():
    """A non-integral START, known only at run time: -0.5 < 2 is 3 trips
    (-0.5, 0.5, 1.5); `item_int(-0.5)` = 0 made 2."""
    def f(i0, h):
        def body(c):
            i, h = c
            return i + 1.0, h + 1.0
        return lax.while_loop(lambda c: c[0] < 2.0, body, (i0, h))
    _check_bits(f, np.float32(-0.5), H4)


def test_float_counter_msl_body():
    """The same `i < 2.5` loop with an elementwise body msl_scan would plan a
    kernel for -- whose trip count is baked into the kernel."""
    def f(h):
        def body(c):
            i, h = c
            return i + 1.0, h * 0.5 + 1.0
        return lax.while_loop(lambda c: c[0] < 2.5, body, (np.float32(0.0), h))
    _check_bits(f, np.ones((4, 32), np.float32))


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int8])
def test_integer_counter_controls(dtype):
    """Integer counters, which are counted (static, carried and captured
    bounds): unchanged by the fix."""
    def static(h):
        return lax.fori_loop(dtype(0), dtype(7), lambda i, h: h * 0.5 + 1.0, h)

    def carried(n, h):
        def body(c):
            i, n, h = c
            return i + dtype(1), n, h + 1.0
        return lax.while_loop(lambda c: c[0] < c[1], body, (dtype(1), n, h))

    def captured(n, h):
        def body(c):
            i, h = c
            return i + dtype(1), h + 1.0
        return lax.while_loop(lambda c: c[0] < n, body, (dtype(0), h))

    h = np.ones((4, 32), np.float32)
    _check_bits(static, h)
    _check_bits(carried, dtype(5), H4)
    _check_bits(captured, dtype(6), H4)


# --- the fast paths are still TAKEN ----------------------------------------
#
# Every value check above passes on the dynamic path too (it is bit-exact),
# so these read the tape: a loop is `metaljax.msl_scan` (a planned kernel) or
# `stablehlo.while`, whose 4th attribute says whether it is counted.

_LOOPS = """
import numpy as np, jax, jax.numpy as jnp
from jax import lax
h = np.ones((4, 32), np.float32)
x = np.random.default_rng(0).standard_normal((9, 4, 32)).astype(np.float32)
with jax.default_device(jax.devices("metal")[0]):
    jax.tree.map(np.asarray, jax.jit(F)(h, x))
"""

_WHILE = re.compile(r"\[tape\] (stablehlo\.while|metaljax\.msl_scan) "
                    r"[0-9,]* -> [0-9,]* \[([-0-9,]*)\]")


def _loops(prog):
    tape = tape_of(_LOOPS.replace("jax.jit(F)", f"jax.jit({prog})"))
    return [(m.group(1), [int(a) for a in m.group(2).split(",")])
            for m in _WHILE.finditer(tape)]


@pytest.mark.parametrize("prog,want", [
    # an int32 fori_loop whose body msl_scan cannot plan (a sort): counted
    ("lambda h, x: lax.fori_loop(0, 9, lambda i, h: jnp.sort(h, axis=1) * 0.5"
     " + i, h)", ("stablehlo.while", 1)),
    # an int32 fori_loop with an elementwise body: a kernel
    ("lambda h, x: lax.fori_loop(0, 9, lambda i, h: h * 0.5 + i, h)",
     ("metaljax.msl_scan", 1)),
    # a scan (a mingru-style cell): a kernel
    ("lambda h, x: lax.scan(lambda h, x: (jax.nn.sigmoid(x) * h + x,) * 2, "
     "h, x)", ("metaljax.msl_scan", 1)),
    # a float counter: the dynamic path, cond evaluated every trip
    ("lambda h, x: lax.while_loop(lambda c: c[0] < 2.5, lambda c: (c[0] + 1.0,"
     " jnp.sort(c[1], axis=1)), (np.float32(0.0), h))",
     ("stablehlo.while", 0)),
], ids=["fori_int32", "fori_int32_msl", "scan_msl", "float_counter"])
def test_loop_path_by_tape(prog, want):
    loops = _loops(prog)
    assert len(loops) == 1, loops
    kind, attrs = loops[0]
    assert (kind, attrs[3]) == want, loops
