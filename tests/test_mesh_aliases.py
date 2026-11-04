"""jax programs on an explicit mesh: the identity aliases jax 0.12 inserts.

jax 0.12's `jax.make_mesh` defaults to Explicit axes.  An input placed on
such a mesh -- or any program traced under `jax.set_mesh` -- comes back from
jax full of `sdy.sharding_constraint`: around argmax's iota, around every
scalar of a sort comparator, around the values of a user's reduce, scatter
or max-pool body.  Single-device they compute nothing, and the lowering binds
them to their operands' slots; but the arms that recognize a body by its
STRUCTURE did not look through them.  Through round 2 (and on the 0.11.9
release under jax 0.12): jnp.sort, argsort, lexsort, complex sort and
multi-key `lax.sort` DECLINED ("comparator op sdy.sharding_constraint"), as
did the max-pool gradient and `x.at[i].add(u)` under `jax.set_mesh`;
argmax/argmin and `lax.reduce` with a lambda fell to the generic reduce;
and every scan or fori_loop lost its counted path (its cond compares a
wrapped counter) and so its msl_scan kernel, syncing the host every
iteration.  metal_alias.h now peels them everywhere a body is read (the loop
analyses peel only the sharding annotations, so a program without a mesh
lowers exactly as before).

Values are compared against XLA:CPU (no mesh) bit for bit; the arms are
checked on the tape.
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from helpers import metal_device, tape_of

NAN = np.float32(np.nan)
RNG = np.random.default_rng(0)
X = RNG.standard_normal((4, 6)).astype(np.float32)
X[1, 2] = NAN
X[2, 3] = -0.0
X[0, 4] = 0.0
I = RNG.integers(0, 3, (4, 6)).astype(np.int32)
C = (X + 1j * X[::-1]).astype(np.complex64)
B = X.astype(ml_dtypes.bfloat16)


def _pool(x):
    return lax.reduce_window(x, -jnp.inf, lax.max, (2, 2), (2, 2), "VALID")


PROGRAMS = {
    "argmax": (lambda x: (jnp.argmax(x, axis=1), jnp.argmin(x, axis=0)),
               (X,)),
    "argmax_bf16": (lambda x: jnp.argmax(x, axis=1), (B,)),
    "argmax_i32": (lambda i: jnp.argmin(i, axis=1), (I,)),
    "sort": (lambda x: jnp.sort(x, axis=1), (X,)),
    "argsort": (lambda x: jnp.argsort(x, axis=0), (X,)),
    "sort_bf16": (lambda x: jnp.sort(x, axis=1), (B,)),
    "sort_c64": (lambda c: jnp.sort(c, axis=1), (C,)),
    "lexsort": (lambda x, i: jnp.lexsort((x, i), axis=1), (X, I)),
    "sort2": (lambda x, y: lax.sort((x, y), num_keys=2),
              (X, X[::-1].copy())),
    "top_k": (lambda x: lax.top_k(x, 3), (X,)),
    "pool_grad": (lambda x: jax.grad(lambda x: _pool(x).sum())(x),
                  (np.nan_to_num(X),)),
    "pool_jvp": (lambda x: jax.jvp(_pool, (x,), (x * 2.0,))[1],
                 (np.nan_to_num(X),)),
    "scatter_add": (lambda x: x.at[jnp.array([0, 1, 1, 3])].add(2.0), (X,)),
    "scatter_set": (lambda x: x.at[jnp.array([0, 2])].set(5.0), (X,)),
    "scatter_max": (lambda x: x.at[jnp.array([0, 1, 1])].max(0.25),
                    (np.nan_to_num(X),)),
    "scatter_mul": (lambda x: x.at[jnp.array([3, 1])].multiply(2.0), (X,)),
    "embed_grad": (lambda w, i: jax.grad(
        lambda w: jnp.take(w, i[:, 0], axis=0).sum())(w), (X, I)),
    "reduce_lambda": (lambda x: lax.reduce(x, np.float32(0),
                                           lambda a, b: a + b, (1,)),
                      (np.nan_to_num(X),)),
}


def _on_metal(f, args, how):
    dev = metal_device()
    mesh = jax.make_mesh((1,), ("x",), devices=[dev])
    if how == "explicit":
        xs = [jax.device_put(a, NamedSharding(mesh, P())) for a in args]
        out = jax.jit(f)(*xs)
    else:
        with jax.set_mesh(mesh):
            xs = [jax.device_put(a, NamedSharding(mesh, P())) for a in args]
            out = jax.jit(f)(*xs)
    return [np.asarray(x) for x in jax.tree.leaves(out)]


def _on_cpu(f, args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]


@pytest.mark.parametrize("how", ["explicit", "set_mesh"])
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_on_a_mesh_matches_cpu(name, how):
    f, args = PROGRAMS[name]
    got, want = _on_metal(f, args, how), _on_cpu(f, args)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape
        assert g.tobytes() == w.tobytes(), f"metal {g} != cpu {w}"


_PRELUDE = """
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P
metal = jax.devices("metal")[0]
mesh = jax.make_mesh((1,), ("x",), devices=[metal])
x = np.random.default_rng(0).standard_normal((4, 6)).astype(np.float32)
pool = lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (2, 2), (2, 2),
                                   "VALID")
with jax.set_mesh(mesh):
    xs = jax.device_put(x, NamedSharding(mesh, P()))
    jax.tree.map(np.asarray, jax.jit(F)(xs))
"""

TAPE_CASES = {
    # (program, a line that must be on the tape, may a region appear?)
    "scatter_add": ("lambda x: x.at[jnp.array([0, 1, 1, 3])].add(2.0)",
                    "stablehlo.scatter", False),
    "pool_jvp": ("lambda x: jax.jvp(pool, (x,), (x,))[1]",
                 "stablehlo.reduce_window", False),
    "pool_grad": ("lambda x: jax.grad(lambda x: pool(x).sum())(x)",
                  "stablehlo.select_and_scatter", False),
    "reduce_lambda": ("lambda x: lax.reduce(x, np.float32(0), "
                      "lambda a, b: a + b, (1,))", "stablehlo.reduce ", False),
    "sort": ("lambda x: jnp.sort(x, axis=1)", "stablehlo.sort", False),
    "sort2": ("lambda x: lax.sort((x, -x), num_keys=2)", "metaljax.lex_sort",
              False),
}


@pytest.mark.parametrize("name", sorted(TAPE_CASES))
def test_on_a_mesh_takes_the_arm(name):
    """Under `jax.set_mesh`: the scatter is the add method and the max-pool
    JVP the select-gather arm (neither runs its body as a region), the
    reduce is the monoid entry, the sorts the sort entries."""
    prog, want, region_ok = TAPE_CASES[name]
    tape = tape_of(_PRELUDE.replace("jax.jit(F)", f"jax.jit({prog})"))
    lines = [ln for ln in tape.splitlines() if "[tape]" in ln]
    assert any(want in ln for ln in lines), lines
    if not region_ok:
        assert not any("region" in ln for ln in lines), lines


# --- loops ---------------------------------------------------------------

def _mingru(a, x, h0):
    def cell(h, ax):
        h = jax.nn.sigmoid(ax[0]) * h + ax[1]
        return h, h
    return lax.scan(cell, h0, (a, x))


def _fori_sort(h):
    return lax.fori_loop(0, 5, lambda i, h: jnp.sort(h, axis=1) * 0.5 + i, h)


_A = RNG.standard_normal((12, 4, 32)).astype(np.float32)
_XS = RNG.standard_normal((12, 4, 32)).astype(np.float32)
_H0 = RNG.standard_normal((4, 32)).astype(np.float32)


@pytest.mark.parametrize("how", ["explicit", "set_mesh"])
def test_scan_on_a_mesh_matches_cpu(how):
    """A kernel's sigmoid is not XLA:CPU's to the bit: f32 tolerance."""
    got = _on_metal(_mingru, (_A, _XS, _H0), how)
    want = _on_cpu(_mingru, (_A, _XS, _H0))
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("how", ["explicit", "set_mesh"])
def test_fori_loop_on_a_mesh_matches_cpu(how):
    got = _on_metal(_fori_sort, (_H0,), how)
    want = _on_cpu(_fori_sort, (_H0,))
    assert [g.tobytes() for g in got] == [w.tobytes() for w in want]


_LOOP_PRELUDE = """
import re
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P
metal = jax.devices("metal")[0]
mesh = jax.make_mesh((1,), ("x",), devices=[metal])
rng = np.random.default_rng(0)
a = rng.standard_normal((12, 4, 32)).astype(np.float32)
h0 = rng.standard_normal((4, 32)).astype(np.float32)
def mingru(a, x, h0):
    def cell(h, ax):
        h = jax.nn.sigmoid(ax[0]) * h + ax[1]
        return h, h
    return lax.scan(cell, h0, (a, x))
fori = lambda a, x, h: lax.fori_loop(
    0, 5, lambda i, h: jnp.sort(h, axis=1) * 0.5 + i, h)
args = (a, a, h0)
if HOW == "set_mesh":
    with jax.set_mesh(mesh):
        xs = [jax.device_put(v, NamedSharding(mesh, P())) for v in args]
        jax.tree.map(np.asarray, jax.jit(PROG)(*xs))
else:
    xs = [jax.device_put(v, NamedSharding(mesh, P())) for v in args]
    jax.tree.map(np.asarray, jax.jit(PROG)(*xs))
"""


@pytest.mark.parametrize("how", ["explicit", "set_mesh"])
@pytest.mark.parametrize("prog,want", [
    ("mingru", ("metaljax.msl_scan", 1)),
    ("fori", ("stablehlo.while", 1)),
])
def test_loop_on_a_mesh_takes_the_fast_path(prog, how, want):
    """The scan is one msl_scan kernel and the fori_loop a COUNTED while
    (4th attribute 1), exactly as without a mesh."""
    import re
    tape = tape_of(_LOOP_PRELUDE.replace("HOW", repr(how))
                   .replace("PROG", prog))
    loops = re.findall(r"\[tape\] (stablehlo\.while|metaljax\.msl_scan) "
                       r"[0-9,]* -> [0-9,]* \[([-0-9,]*)\]", tape)
    assert len(loops) == 1, loops
    kind, attrs = loops[0]
    assert (kind, int(attrs.split(",")[3])) == want, loops


# --- a counted loop whose bound rides in the carry ---------------------------
#
# `lax.fori_loop` with a TRACED bound becomes a while loop that carries the
# bound (and, with a traced lower bound too, starts the counter from it):
# `AnalyzeCounted`'s kCarry.  On a mesh the cond reads both through
# `sdy.sharding_constraint`; the analysis peels them and the loop is
# counted -- it runs `hi - lo` trips and never evaluates the cond -- where
# 0.11.9 left it dynamic.  A wrong count would be silent, so the
# values are pinned bit for bit (the body has no transcendental: h * 0.5 + i
# is exact up to its one rounding on both backends), at an empty, a
# backwards and a negative range too.

def _fori_hi(h, hi):
    return lax.fori_loop(0, hi, lambda i, h: h * 0.5 + i, h)


def _fori_lo_hi(h, lo, hi):
    return lax.fori_loop(lo, hi, lambda i, h: h * 0.5 + i, h)


_HI = [5, 0, -3]
_LO_HI = [(2, 7), (7, 2), (-3, 4), (-5, -2), (3, 3)]


@pytest.mark.parametrize("how", ["explicit", "set_mesh"])
@pytest.mark.parametrize("hi", _HI)
def test_fori_loop_traced_bound_on_a_mesh(how, hi):
    args = (_H0, np.int32(hi))
    got, want = _on_metal(_fori_hi, args, how), _on_cpu(_fori_hi, args)
    assert [g.tobytes() for g in got] == [w.tobytes() for w in want]


@pytest.mark.parametrize("how", ["explicit", "set_mesh"])
@pytest.mark.parametrize("lo,hi", _LO_HI)
def test_fori_loop_traced_range_on_a_mesh(how, lo, hi):
    args = (_H0, np.int32(lo), np.int32(hi))
    got, want = _on_metal(_fori_lo_hi, args, how), _on_cpu(_fori_lo_hi, args)
    assert [g.tobytes() for g in got] == [w.tobytes() for w in want]


_CARRIED_PRELUDE = """
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P
metal = jax.devices("metal")[0]
mesh = jax.make_mesh((1,), ("x",), devices=[metal])
h = np.random.default_rng(0).standard_normal((4, 32)).astype(np.float32)
hi_only = lambda h, lo, hi: lax.fori_loop(0, hi, lambda i, h: h * 0.5 + i, h)
lo_hi = lambda h, lo, hi: lax.fori_loop(lo, hi, lambda i, h: h * 0.5 + i, h)
args = (h, np.int32(2), np.int32(7))
if HOW == "set_mesh":
    with jax.set_mesh(mesh):
        xs = [jax.device_put(v, NamedSharding(mesh, P())) for v in args]
        np.asarray(jax.jit(PROG)(*xs))
elif HOW == "explicit":
    xs = [jax.device_put(v, NamedSharding(mesh, P())) for v in args]
    np.asarray(jax.jit(PROG)(*xs))
else:
    with jax.default_device(metal):
        np.asarray(jax.jit(PROG)(*args))
"""


@pytest.mark.parametrize("how", ["plain", "explicit", "set_mesh"])
@pytest.mark.parametrize("prog", ["hi_only", "lo_hi"])
def test_fori_loop_traced_bound_is_counted(prog, how):
    """The loop is counted (4th attribute 1) with its bound in the carry
    (6th attribute, the bound kind, 1), on a mesh exactly as without one.
    (jax never lets a cond CAPTURE a bound -- `_while_lowering` carries
    every cond constant -- so the kValue kind does not arise from jax.)"""
    import re
    tape = tape_of(_CARRIED_PRELUDE.replace("HOW", repr(how))
                   .replace("PROG", prog))
    loops = re.findall(r"\[tape\] (stablehlo\.while|metaljax\.msl_scan) "
                       r"[0-9,]* -> [0-9,]* \[([-0-9,]*)\]", tape)
    assert len(loops) == 1, loops
    kind, attrs = loops[0]
    attrs = [int(a) for a in attrs.split(",")]
    assert kind == "stablehlo.while" and attrs[3] == 1 and attrs[5] == 1, \
        loops
