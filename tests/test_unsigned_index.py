"""Unsigned (and wide) indices >= 2^31 against jax's CPU backend.

The plugin cast every gather / scatter start component and every
dynamic-slice start to int32 BEFORE clamping, so a uint32 index >= 2^31
wrapped to a negative one and clamped to 0: `take_along_axis(x, [2^31],
mode="clip")` read x[0] where XLA reads the last element (jax 0.12.1's
lax_numpy_indexing_test testUnsignedOutOfBoundsIndexing0, a silent wrong
value), a scatter with such an index wrote row 0 instead of dropping the
update, and a dynamic_slice started at 0 instead of at the bound.  Now
`index_as_int32` (runtime/ops_index.cc) saturates instead of wrapping; the
int32 path is the cast it always was.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from helpers import check, run_metal

X = np.arange(10, dtype=np.float32) * 1.5
BIG = np.array([0, 3, 2**31 - 1, 2**31, 2**31 + 5, 2**32 - 1], np.uint32)


@pytest.mark.parametrize("mode", ["clip", "fill"])
def test_take_along_axis_uint32(mode):
    check(lambda x, i: jnp.take_along_axis(x, i, axis=0, mode=mode), X, BIG)


@pytest.mark.parametrize("dt", [np.uint8, np.uint16, np.uint32, np.int32])
def test_take_clip_every_index_dtype(dt):
    i = np.array([0, 5, 9, 200, 255], np.int64)
    if np.dtype(dt) == np.uint32:
        i = np.concatenate([i, [2**31, 2**32 - 1]])
    if np.dtype(dt) == np.int32:
        i = np.concatenate([i, [-1, -2**31, 2**31 - 1]])
    check(lambda x, i: jnp.take(x, i, mode="clip"), X, i.astype(dt))


def test_gather_2d_uint32():
    x = np.arange(48, dtype=np.float32).reshape(6, 8)
    i = np.array([[0, 2**31], [2**32 - 1, 3], [5, 7]], np.uint32)
    check(lambda x, i: x.at[i[:, 0], i[:, 1]].get(mode="clip"), x, i)


@pytest.mark.parametrize("mode", ["drop", "clip"])
def test_scatter_uint32(mode):
    upd = np.arange(1, 7, dtype=np.float32) * 100
    # add: every index (clip sends the four big ones to the last row, drop
    # drops them); set: one big index, so no two updates race for a row
    check(lambda x, i, u: x.at[i].add(u, mode=mode), X, BIG, upd)
    one = np.array([0, 3, 2**31], np.uint32)
    check(lambda x, i, u: x.at[i].set(u, mode=mode), X, one, upd[:3])


@pytest.mark.parametrize("start", [0, 4, 2**31 - 1, 2**31, 2**32 - 1])
def test_dynamic_slice_uint32_start(start):
    s = np.uint32(start)
    check(lambda x, s: lax.dynamic_slice(x, (s,), (3,)), X, s)
    check(lambda x, s: lax.dynamic_update_slice(
        x, jnp.full((3,), -1.0, jnp.float32), (s,)), X, s)
    # ...and the same start as a compile-time constant (the lowering's start
    # plan resolves it, with its own clamp).  Against StableHLO's clamp, not
    # XLA:CPU: with a CONSTANT uint32 start >= 2^31 XLA:CPU (jax 0.12.1)
    # slices at 0 -- it reads the constant as signed -- while the same start
    # passed at run time slices at the bound (probes/uds_ir.txt); metal
    # answers the bound both ways.
    lo = min(start, X.size - 3)
    got = run_metal(lambda x: lax.dynamic_slice(x, (s,), (3,)), X)[0]
    np.testing.assert_array_equal(got, X[lo:lo + 3])
    got = run_metal(lambda x: lax.dynamic_update_slice(
        x, jnp.full((3,), -1.0, jnp.float32), (s,)), X)[0]
    want = X.copy()
    want[lo:lo + 3] = -1
    np.testing.assert_array_equal(got, want)


def test_dynamic_slice_uint32_in_a_loop():
    def f(x):
        def body(c, s):
            return c + lax.dynamic_slice(x, (s,), (2,)).sum(), None
        return lax.scan(body, jnp.float32(0),
                        jnp.array([1, 2**31, 2**32 - 1, 3], jnp.uint32))[0]
    check(f, X)


_SCAN_CHILD = r"""
import json, sys
import jax, jax.numpy as jnp, numpy as np
from jax import lax
T = np.arange(128, dtype=np.float32).reshape(8, 16)
v = np.linspace(0.5, 1.5, 16).astype(np.float32)
k = {"u32": np.uint32(2**31 + 5), "u8": np.uint8(200)}[sys.argv[1]]
z = type(k)(0)
def f(T, v):
    def body(c, _):
        return c * 0.5 + lax.dynamic_slice(T, (k, z), (1, 16))[0] * v, None
    return lax.scan(body, jnp.zeros(16, jnp.float32), None, length=6)[0]
with jax.default_device(jax.devices("metal")[0]):
    print("@@OUT " + json.dumps(np.asarray(jax.jit(f)(T, v)).tolist()))
"""


@pytest.mark.parametrize("msl", ["0", "1"])
@pytest.mark.parametrize("which", ["u32", "u8"])
def test_constant_unsigned_start_in_a_scan_body(which, msl):
    # One reading on every path (round-2 review N3): a CONSTANT unsigned
    # dynamic_slice start inside a loop body is its unsigned value clamped,
    # as StableHLO says -- row 7 of 8 for u32 2^31 + 5 and for u8 200 --
    # whether msl_scan takes the loop (its `DsStaticIndex`) or the compiled
    # path does (`AppendStartPlan`).  Before, the kernel read the signed
    # value (row 0, XLA:CPU's reading of a constant start) and METALJAX_MSL=0
    # the bound.  XLA:CPU itself is not the oracle here: it reads a constant
    # start signed and the same start at run time unsigned.
    import json
    import os
    import subprocess
    import sys
    env = dict(os.environ, METALJAX_MSL=msl, METALJAX_DEBUG="1")
    r = subprocess.run([sys.executable, "-c", _SCAN_CHILD, which], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(next(ln for ln in r.stdout.splitlines()
                          if ln.startswith("@@OUT "))[6:])
    T = np.arange(128, dtype=np.float32).reshape(8, 16)
    v = np.linspace(0.5, 1.5, 16).astype(np.float32)
    c = np.zeros(16, np.float32)
    for _ in range(6):
        c = c * np.float32(0.5) + T[7] * v
    np.testing.assert_allclose(np.asarray(out, np.float32), c, rtol=1e-6)
    plans = "msl_scan: compiled plan" in r.stderr
    assert plans == (msl == "1"), r.stderr[-3000:]
