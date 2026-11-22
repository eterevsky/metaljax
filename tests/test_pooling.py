"""Pooling: the reduce_window family at every size.

Through the 0.12.0 candidates a reduce_window MATERIALIZED every window --
an [out..., window] copy of the operand -- and declined at compile past 2e8
window elements ("reduce_window materialization too large"): a ResNet stem
3x3/2 max pool on (B, 112, 112, 64) stopped compiling at B = 111, a VGG
2x2/2 pool on (B, 224, 224, 64) at B = 63, their average-pool gradients
about 4x earlier (B = 28 / 16).  XLA:CPU computes all of them.  Now
(notes/pooling-size-cap-2026-11.md):

* a MONOID window (max / min / add / mul / and / or), the select of
  select_and_scatter (the max-pool gradient) and the select of
  select_and_gather_add (the max-pool JVP) FOLD over the window's offsets
  -- one strided slice per offset, combined elementwise: sequentially in
  row-major window order for small windows (METALJAX_WINDOW_FOLD_MAX = 64
  elements for a monoid, METALJAX_WINDOW_SELECT_SEQ_MAX = 9 for a select),
  one window dimension at a time past that (a monoid dimension longer than
  64 by doubling) -- so nothing of size [out x window] exists;
* everything else (a generic or variadic body, a select with a window
  dimension past 64) still materializes: in one piece up to 2e8 elements
  (METALJAX_WINDOW_ONE_PIECE_MAX, the old cap), and past it in SLABS of at
  most METALJAX_WINDOW_SLAB_BYTES (64 MiB) that run op by op, each slab
  evaluated before the next is built.

The matrix below runs in this process on the default knobs (the sequential
folds, unslabbed materialization) and again in child processes that force
the other paths at small sizes: the separable folds and tiny slabs,
doubling for every monoid dimension, the separable select everywhere, the
materializing arm alone (fold off) in tiny slabs, and the whole matrix op by
op (METALJAX_COMPILE=0).  Metal is compared against XLA:CPU throughout:
exactly for integers, bools and max / min, with an f32 / f16 tolerance for
float sums and products.  The sequential monoid fold sums in row-major
window order, bit-identical to the old materializing arm's MLX reduce;
XLA:CPU's own f32 summation order changes with the window shape (pairwise
for a 2x2/2 window, sequential for stride-1 3x3 and 5x5, other orders
elsewhere), so neither arm is bit-equal to it for f32 sums -- hence the
tolerance.

Op by op (METALJAX_COMPILE=0, or any impure block) a sequential monoid
window whose copy is small (METALJAX_WINDOW_EAGER_ONE_PIECE_BYTES, 8 MiB)
materializes in one piece instead -- fewer kernels -- and must be bit for
bit the compiled fold, with one known exception: where a float max / min
window holds both -0 and +0 the two may return different zeros (equal
values; a strict xfail pins the bit difference, and the values must agree).

Then: NaN and tie semantics of the selects against XLA:CPU (and, on the
materializing select arms, against a numpy model of their own rule), shapes
past the old cap, peak memory of the formerly slabbed paths and of the
materializing selects (each in a child process: growth must stay well under
the window copy those paths used to build, or a small multiple of the copy
the selects do build), and the cost walk's view of cumulative scans (a
cumsum is one scan entry, whatever its length).

Runtime ~1 min on an M5 Max; peak RSS ~1 GB for the matrix and its child
processes, ~4.8 GB for the past-the-cap group (one 0.4-0.8 GB batch, its
gradient's intermediates and the plugin's buffer pool; the CPU reference
runs on four batch rows), up to ~3 GB for a memory child.
"""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax

from helpers import metal_device

rng = np.random.default_rng(11)

# ---------------------------------------------------------------------------
# the matrix
# ---------------------------------------------------------------------------

# (shape, window, strides, padding, base dilation, window dilation)
CONFIGS = {
    "r4-3x3s2-same": ((2, 9, 10, 3), (1, 3, 3, 1), (1, 2, 2, 1), "SAME",
                      None, None),
    "r2-dil-pad": ((7, 9), (2, 3), (1, 2), ((1, 0), (2, 1)), (2, 1), (1, 2)),
    "r1-4s3": ((11,), (4,), (3,), "VALID", None, None),
    "r5-mixed": ((2, 4, 5, 6, 2), (1, 2, 2, 3, 1), (1, 2, 1, 2, 1), "SAME",
                 None, None),
    "r2-empty": ((3, 4), (5, 1), (1, 1), "VALID", None, None),
    "r1-negpad": ((10,), (3,), (1,), ((-2, 1),), None, None),
    "r3-mid": ((2, 8, 3), (1, 3, 1), (1, 1, 1), ((0, 0), (1, 1), (0, 0)),
               None, None),
    "r2-7x7": ((9, 9), (7, 7), (1, 1), "VALID", None, None),
    # an EMPTY dimension base-dilated stays empty, its padding gives one
    # window of nothing but holes (until round 1 the dilated size went
    # negative and the result came back [0, 4] for [1, 4])
    "r2-empty-bd": ((0, 4), (2, 1), (1, 1), ((1, 1), (0, 0)), (2, 1), None),
}

F8 = ml_dtypes.float8_e4m3fn
BF16 = ml_dtypes.bfloat16

# body -> (lax op, init for a dtype, dtypes)
_INIT = {
    "max": lambda dt: _lowest(dt),
    "min": lambda dt: _highest(dt),
    "add": lambda dt: np.array(0, dt),
    "mul": lambda dt: np.array(1, dt),
    "or": lambda dt: np.array(False),
    "and": lambda dt: np.array(True),
}
_OP = {"max": lax.max, "min": lax.min, "add": lax.add, "mul": lax.mul,
       "or": lax.bitwise_or, "and": lax.bitwise_and}
_DTYPES = {
    "max": [np.float32, BF16, np.float16, np.int8, F8],
    "min": [np.float32, np.int32, np.uint8],
    "add": [np.float32, BF16, np.float16, np.int32, np.uint8, np.complex64],
    "mul": [np.float32, np.float16, np.int32, np.complex64],
    "or": [np.bool_],
    "and": [np.bool_],
}


def _lowest(dt):
    if np.dtype(dt).kind in "iu":
        return np.array(np.iinfo(dt).min, dt)
    if np.dtype(dt) == np.dtype(F8):   # no infinities: the lowest finite
        return np.array(ml_dtypes.finfo(dt).min, dt)
    return np.array(-np.inf, dt)


def _highest(dt):
    if np.dtype(dt).kind in "iu":
        return np.array(np.iinfo(dt).max, dt)
    return np.array(np.inf, dt)


def _data(shape, dt, body):
    if np.dtype(dt) == np.bool_:
        return rng.random(shape) < (0.3 if body == "or" else 0.8)
    if np.dtype(dt).kind in "iu":
        lo, hi = (0, 9) if np.dtype(dt).kind == "u" else (-9, 9)
        return rng.integers(lo, hi, shape).astype(dt)
    if body == "mul":   # near 1, so products stay well scaled
        x = rng.uniform(0.6, 1.4, shape)
    else:
        x = rng.standard_normal(shape)
    if np.dtype(dt) == np.complex64:
        x = x + 1j * (rng.uniform(0.6, 1.4, shape) if body == "mul"
                      else rng.standard_normal(shape))
    return x.astype(dt)


def _window(op, init, cfg):
    _, wd, st, pad, bd, wdl = CONFIGS[cfg]
    return lambda x: lax.reduce_window(x, init, op, wd, st, pad, bd, wdl)


def _monoid_cases():
    out = []
    for body, dts in _DTYPES.items():
        for dt in dts:
            for cfg in CONFIGS:
                shape = CONFIGS[cfg][0]
                out.append((f"{body}-{np.dtype(dt).name}-{cfg}",
                            _window(_OP[body], _INIT[body](dt), cfg),
                            (_data(shape, dt, body),)))
    return out


def _variadic(cfg):
    # (max of the first, sum of the second): a two-operand generic body,
    # the materializing arm's generic fold.
    _, wd, st, pad, bd, wdl = CONFIGS[cfg]

    def body(a, b):
        return (lax.max(a[0], b[0]), a[1] + b[1])

    return lambda x, y: lax.reduce_window(
        (x, y), (np.int32(-1000), np.int32(0)), body, wd, st, pad, bd, wdl)


def _maxpool(cfg, op=lax.max):
    _, wd, st, pad, bd, wdl = CONFIGS[cfg]
    init = -np.inf if op is lax.max else np.inf
    return lambda x: lax.reduce_window(x, init, op, wd, st, pad, bd, wdl)


def _avgpool(cfg):
    _, wd, st, pad, bd, wdl = CONFIGS[cfg]
    return lambda x: lax.reduce_window(x, 0., lax.add, wd, st, pad, bd, wdl)


def _sq_grad(f):
    return jax.grad(lambda x: jnp.sum(f(x).astype(jnp.float32) ** 2))


def _other_cases():
    out = []
    i32 = lambda s: rng.integers(-50, 50, s).astype(np.int32)  # noqa: E731
    for cfg in ("r4-3x3s2-same", "r2-dil-pad", "r1-4s3", "r1-negpad"):
        s = CONFIGS[cfg][0]
        out.append((f"variadic-{cfg}", _variadic(cfg), (i32(s), i32(s))))
    # grad (select_and_scatter / the sum's transpose), jvp
    # (select_and_gather_add); jax has no max-pool VJP with window dilation.
    for cfg in ("r4-3x3s2-same", "r1-4s3", "r5-mixed", "r3-mid", "r2-7x7"):
        s = CONFIGS[cfg][0]
        x = rng.standard_normal(s).astype(np.float32)
        out.append((f"maxgrad-{cfg}", _sq_grad(_maxpool(cfg)), (x,)))
        out.append((f"mingrad-{cfg}", _sq_grad(_maxpool(cfg, lax.min)), (x,)))
        out.append((f"avggrad-{cfg}", _sq_grad(_avgpool(cfg)), (x,)))
        out.append((f"maxgrad-bf16-{cfg}", _sq_grad(_maxpool(cfg)),
                    (x.astype(BF16),)))
    for cfg in ("r4-3x3s2-same", "r2-dil-pad", "r1-negpad", "r2-7x7"):
        s = CONFIGS[cfg][0]
        x = rng.standard_normal(s).astype(np.float32)
        t = rng.standard_normal(s).astype(np.float32)
        out.append((f"maxjvp-{cfg}",
                    lambda x, t, f=_maxpool(cfg): jax.jvp(f, (x,), (t,)),
                    (x, t)))
        out.append((f"avgjvp-{cfg}",
                    lambda x, t, f=_avgpool(cfg): jax.jvp(f, (x,), (t,)),
                    (x, t)))
    # max-pool ties: the first maximum of a window takes the gradient, as on
    # XLA:CPU (integer-valued data, many equal maxima).
    x = rng.integers(0, 3, (2, 9, 10, 3)).astype(np.float32)
    out.append(("maxgrad-ties", _sq_grad(_maxpool("r4-3x3s2-same")), (x,)))
    # forms: vmapped, inside a scan body (a 7x7 fold per step), nested grad
    xs = rng.standard_normal((3, 2, 9, 10, 3)).astype(np.float32)
    out.append(("vmap-maxpool", jax.vmap(_maxpool("r4-3x3s2-same")), (xs,)))
    out.append(("vmap-maxgrad", jax.vmap(_sq_grad(_maxpool("r4-3x3s2-same"))),
                (xs,)))

    def scanned(c):
        def step(h, _):
            p = lax.reduce_window(h, 0., lax.add, (7, 7), (1, 1),
                                  ((3, 3), (3, 3))) / 49.
            return jnp.tanh(p + h), jnp.max(p)
        return lax.scan(step, c, None, length=6)

    out.append(("scan-avg7x7", scanned,
                (rng.standard_normal((12, 12)).astype(np.float32),)))
    out.append(("scan-avg7x7-grad",
                jax.grad(lambda c: jnp.sum(scanned(c)[0])),
                (rng.standard_normal((12, 12)).astype(np.float32),)))
    out.append(("hessian-vec-maxpool",
                lambda x, t: jax.jvp(_sq_grad(_maxpool("r1-4s3")), (x,), (t,)),
                (rng.standard_normal((11,)).astype(np.float32),
                 rng.standard_normal((11,)).astype(np.float32))))
    return out


MONOID_CASES = _monoid_cases()
CASES = MONOID_CASES + _other_cases()


def _run(f, args, device):
    with jax.default_device(device):
        out = jax.jit(f)(*args)
    return [np.asarray(o) for o in jax.tree.leaves(out)]


def _tol(dt):
    dt = np.dtype(dt)
    if dt in (np.dtype(BF16), np.dtype(F8)):
        return 2e-2
    if dt == np.float16:
        return 2e-3
    return 2e-5


def _compare(got, want):
    """None if `got` matches XLA:CPU's `want`, else a short reason."""
    if len(got) != len(want):
        return f"{len(got)} outputs vs {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        if g.shape != w.shape or g.dtype != w.dtype:
            return f"out[{i}] {g.dtype}{g.shape} vs {w.dtype}{w.shape}"
        if g.dtype.kind in "biu":
            if not np.array_equal(g, w):
                return f"out[{i}] differs ({np.sum(g != w)} elements)"
            continue
        gf = g.astype(np.complex64 if g.dtype.kind == "c" else np.float32)
        wf = w.astype(gf.dtype)
        scale = float(np.max(np.abs(wf[np.isfinite(wf)]), initial=1.0))
        t = _tol(g.dtype)
        if not np.allclose(gf, wf, rtol=t, atol=t * scale, equal_nan=True):
            return (f"out[{i}] max abs diff "
                    f"{float(np.nanmax(np.abs(gf - wf))):.3g} (scale {scale:.3g})")
    return None


def _check_case(f, args):
    metal = _run(f, args, metal_device())
    cpu = _run(f, args, jax.devices("cpu")[0])
    return _compare(metal, cpu)


@pytest.mark.parametrize("name,f,args", CASES, ids=[c[0] for c in CASES])
def test_matrix_default_knobs(name, f, args):
    bad = _check_case(f, args)
    assert bad is None, bad


# The same matrix in a child process per path the default knobs do not take
# at these sizes.  The child prints one line per mismatch and "BAD <n>".
_CHILD = r'''
import sys
sys.path.insert(0, ".")
import test_pooling as T
bad = 0
for name, f, args in T.CASES:
    try:
        why = T._check_case(f, args)
    except Exception as e:   # a decline or a crash is a failure too
        why = f"{type(e).__name__}: {str(e)[:300]}"
    if why is not None:
        bad += 1
        print("MISMATCH", name, why, flush=True)
print("BAD", bad)
'''

_SLABS = {"METALJAX_WINDOW_SLAB_BYTES": "64",
          "METALJAX_WINDOW_ONE_PIECE_MAX": "0"}
_PATHS = {
    # monoid windows past 3 elements fold one dimension at a time, a
    # dimension past 3 by doubling; selects with a dimension past 3 and
    # generic bodies materialize in slabs of a few elements' bytes (op by
    # op, each slab evaluated before the next)
    "separable-fold+slabs": {"METALJAX_WINDOW_FOLD_MAX": "3", **_SLABS},
    # every monoid dimension by doubling
    "doubling-fold": {"METALJAX_WINDOW_FOLD_MAX": "1"},
    # every select (scatter and gather) one dimension at a time
    "separable-selects": {"METALJAX_WINDOW_SELECT_SEQ_MAX": "0"},
    # no fold at all: every window materialized, in tiny slabs
    "materialized-slabs": {"METALJAX_WINDOW_FOLD_MAX": "0", **_SLABS},
    # op by op: no compiled graph anywhere
    "eager": {"METALJAX_COMPILE": "0"},
}


@pytest.mark.parametrize("path", list(_PATHS))
def test_matrix_forced_paths(path):
    env = dict(os.environ, **_PATHS[path])
    r = subprocess.run([sys.executable, "-c", _CHILD], env=env,
                       capture_output=True, text=True, timeout=900,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    assert r.stdout.strip().endswith("BAD 0"), r.stdout[-6000:]


# Op by op, a sequential monoid window whose copy is small (up to
# METALJAX_WINDOW_EAGER_ONE_PIECE_BYTES, 8 MiB) is materialized in one piece
# instead of folded: ~4 kernels in place of two per window offset (review 2
# measured the eager 3x3 avg-pool gradient 1.14x slower than the 0.12.0
# candidates when it folded).  The two arms must agree BIT FOR BIT, or a
# program's answer would depend on whether it compiled: every monoid case,
# op by op in a child, against the compiled fold here.  The matrix data has
# no signed zeros; the one known bit difference -- which zero a float
# max / min returns from a window holding both -0 and +0 -- is pinned
# separately below (`test_eager_one_piece_signed_zeros`).  Positive
# control: the round-2 draft (arm dev6) also materialized complex products
# and failed this test on every mul-complex64 case (MLX's prod rounds them
# differently); on older arms both paths fold, so it cannot fail there.
_EAGER_CHILD = r'''
import sys
sys.path.insert(0, ".")
import numpy as np
import test_pooling as T
from helpers import metal_device
outs = {}
for name, f, args in getattr(T, sys.argv[2]):
    for i, o in enumerate(T._run(f, args, metal_device())):
        outs[f"{name}#{i}"] = T._bits(o)
np.savez(sys.argv[1], **outs)
'''


def _bits(a):
    """`a`'s bit patterns (np.savez stores ml_dtypes' types as raw void)."""
    return np.ascontiguousarray(a).view(f"u{a.dtype.itemsize}")


def _eager_bits(cases, cap, tmp_path):
    """The bit patterns of every case in the module-level list `cases`, run
    op by op (METALJAX_COMPILE=0) in a child; "always-fold" (cap 0) turns
    the eager one-piece path off, so the eager fold itself runs."""
    env = dict(os.environ, METALJAX_COMPILE="0")
    if cap == "always-fold":
        env["METALJAX_WINDOW_EAGER_ONE_PIECE_BYTES"] = "0"
    path = str(tmp_path / "eager.npz")
    r = subprocess.run([sys.executable, "-c", _EAGER_CHILD, path, cases],
                       env=env, capture_output=True, text=True, timeout=900,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    return np.load(path)


@pytest.mark.parametrize("cap", ["default", "always-fold"])
def test_eager_one_piece_is_the_fold_bitwise(cap, tmp_path):
    # "always-fold" (cap 0) runs the eager fold itself: the same answer.
    eager = _eager_bits("MONOID_CASES", cap, tmp_path)
    bad = []
    for name, f, args in MONOID_CASES:
        for i, g in enumerate(_run(f, args, metal_device())):
            e, g = eager[f"{name}#{i}"], _bits(g)
            if not (g.shape == e.shape and np.array_equal(g, e)):
                bad.append(f"{name}: {int(np.sum(g != e))} of {g.size}"
                           if g.shape == e.shape else name)
    assert not bad, bad


# Signed zeros: float max / min over windows that hold both -0 and +0 (mostly
# zeros of both signs, a few -1 for max / +1 for min).  -0 and +0 compare
# equal, so which one a max / min returns is a choice: the compiled fold
# (an elementwise max per offset) and the eager one-piece path (MLX's max
# reduce, as the 0.12.0 candidates computed every window) make it
# differently on some outputs.  Neither matches XLA:CPU's choice everywhere
# either (about half the outputs on every arm, review 3); Oleg's standing
# decision is that the zero sign of max / min gets no fix.  So the values
# must agree -- with each other and with XLA:CPU -- and the bit difference is
# a STRICT xfail that raises only `SignedZeroBitsDiffer`: a value difference
# fails the test outright, and the day both paths pick the same zeros the
# xfail XPASSes and fails too, so neither can rot silently.  The eager fold
# ("always-fold") is the compiled fold bit for bit here as well.
def _signed_zero_cases():
    r = np.random.default_rng(31)
    out = []
    for body, other, dts in (("max", -1.0, (np.float32, BF16, np.float16, F8)),
                             ("min", 1.0, (np.float32, BF16, np.float16))):
        for dt in dts:
            for cfg in ("r4-3x3s2-same", "r2-7x7", "r1-4s3", "r2-dil-pad"):
                shape = CONFIGS[cfg][0]
                x = r.choice(np.array([-0.0, 0.0, other]), size=shape,
                             p=[0.45, 0.45, 0.1]).astype(dt)
                out.append((f"sz-{body}-{np.dtype(dt).name}-{cfg}",
                            _window(_OP[body], _INIT[body](dt), cfg), (x,)))
    return out


SIGNED_ZERO_CASES = _signed_zero_cases()


class SignedZeroBitsDiffer(Exception):
    pass


@pytest.mark.parametrize("cap", [
    pytest.param("default", marks=pytest.mark.xfail(
        strict=True, raises=SignedZeroBitsDiffer, reason=(
            "op by op, a float max / min over a window holding both -0 and "
            "+0 may return the other zero than the compiled fold (equal "
            "values; no fix, per Oleg's decision on max / min zero signs)"))),
    "always-fold"])
def test_eager_one_piece_signed_zeros(cap, tmp_path):
    eager = _eager_bits("SIGNED_ZERO_CASES", cap, tmp_path)
    value_bad, bit_bad = [], []
    for name, f, args in SIGNED_ZERO_CASES:
        cpu = _run(f, args, jax.devices("cpu")[0])
        for i, g in enumerate(_run(f, args, metal_device())):
            e = eager[f"{name}#{i}"]
            assert g.shape == e.shape, name
            ev = e.view(g.dtype).astype(np.float32)
            gv, cv = g.astype(np.float32), cpu[i].astype(np.float32)
            # not vacuous: zeros of both signs go in, zeros come out
            xv = args[0].astype(np.float32)
            z = np.signbit(xv[xv == 0])
            assert z.any() and not z.all() and (gv == 0).any(), name
            if not (np.array_equal(gv, ev) and np.array_equal(gv, cv)):
                value_bad.append(name)
            elif not np.array_equal(_bits(g), e):
                bit_bad.append(f"{name}: {int(np.sum(_bits(g) != e))} of "
                               f"{g.size}")
    assert not value_bad, value_bad
    if bit_bad:
        raise SignedZeroBitsDiffer(bit_bad)


# ---------------------------------------------------------------------------
# past the old cap: each of these declined at compile on the 0.12.0
# candidates (the first failing batch, measured in
# ~/.cache/metaljax-bench/logs/jax0120/pool/logs/thresholds-BEFORE.log)
# ---------------------------------------------------------------------------

def _stem(kind):   # ResNet stem: 3x3 stride 2 SAME on (B, 112, 112, 64)
    if kind == "max":
        return lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (1, 3, 3, 1),
                                           (1, 2, 2, 1), "SAME")
    return lambda x: lax.reduce_window(x, 0., lax.add, (1, 3, 3, 1),
                                       (1, 2, 2, 1), "SAME") / 9.


def _vgg(kind):    # VGG: 2x2 stride 2 VALID on (B, 224, 224, 64)
    if kind == "max":
        return lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (1, 2, 2, 1),
                                           (1, 2, 2, 1), "VALID")
    return lambda x: lax.reduce_window(x, 0., lax.add, (1, 2, 2, 1),
                                       (1, 2, 2, 1), "VALID") / 4.


_BIG = [
    ("stem-max-fwd-b111", _stem("max"), (111, 112, 112, 64)),
    ("stem-max-grad-b111", _sq_grad(_stem("max")), (111, 112, 112, 64)),
    ("stem-avg-grad-b28", _sq_grad(_stem("avg")), (28, 112, 112, 64)),
    ("vgg-max-fwd-b63", _vgg("max"), (63, 224, 224, 64)),
    ("vgg-avg-fwd-b63", _vgg("avg"), (63, 224, 224, 64)),
    ("vgg-avg-grad-b16", _sq_grad(_vgg("avg")), (16, 224, 224, 64)),
    # the max pool's JVP is select_and_gather_add: the gather fold (its
    # window copy would be 1.7 GB)
    ("stem-max-jvp-b111", None, (111, 112, 112, 64)),
]


@pytest.mark.parametrize("name,f,shape", _BIG, ids=[b[0] for b in _BIG])
def test_past_the_old_cap(name, f, shape):
    # Pooling and its gradients are per-example, so the CPU reference runs
    # on four batch rows only and Metal's full batch is checked at those
    # rows: the process holds one full batch on one backend, not two.
    x = np.random.default_rng(3).standard_normal(shape, dtype=np.float32)
    args = (x,)
    if f is None:
        t = np.random.default_rng(4).standard_normal(shape, dtype=np.float32)
        f = lambda x, t: jax.jvp(_stem("max"), (x,), (t,))  # noqa: E731
        args = (x, t)
    rows = np.array([0, 1, shape[0] // 2, shape[0] - 1])
    metal = [o[rows] for o in _run(f, args, metal_device())]
    cpu = _run(f, tuple(a[rows] for a in args), jax.devices("cpu")[0])
    bad = _compare(metal, cpu)
    assert bad is None, bad


# ---------------------------------------------------------------------------
# select semantics: NaN and ties against XLA:CPU
# ---------------------------------------------------------------------------
#
# Both selects fold XLA's own loop: the first element (for the gather: the
# init) is selected, and a candidate replaces it wherever GE (LE) does not
# hold -- the first of equal maxima wins and a NaN gives way to the next
# element.  Sequential up to METALJAX_WINDOW_SELECT_SEQ_MAX (9) elements.
# There select_and_scatter's select (the max-pool VJP) is exact on NaN data,
# padding included; select_and_gather_add's fold (the max-pool JVP) is exact
# on NaN data only without holes -- XLA:CPU skips holes, the fold reads them
# as a key no element loses to.  Past 9 elements, one dimension at a time:
# the same winner on ordered data, but a NaN may select differently.  Three
# strict xfails below pin these differences (the separable VJP select, the
# separable JVP fold, a JVP window whose data ends in a NaN followed by
# padding); the materializing arms (further below) have their own.  The
# cotangent is all ones, so the max-pool VJP COUNTS how many windows picked
# each input: an exact comparison.

def _nan_data(shape, seed, frac=0.1):
    r = np.random.default_rng(seed)
    x = r.standard_normal(shape).astype(np.float32)
    x[r.random(shape) < frac] = np.nan
    return x


def _maxpool_vjp_counts(wd, st, pad, is_max=True):
    init, op = (-jnp.inf, lax.max) if is_max else (jnp.inf, lax.min)

    def f(x):
        y, pull = jax.vjp(lambda v: lax.reduce_window(
            v, init, op, wd, st, pad), x)
        return pull(jnp.ones_like(y))[0]
    return f


def _maxpool_jvp(wd, st, pad, is_max=True, bd=None, wdl=None):
    init, op = (-jnp.inf, lax.max) if is_max else (jnp.inf, lax.min)
    return lambda x, t: jax.jvp(lambda v: lax.reduce_window(
        v, init, op, wd, st, pad, bd, wdl), (x,), (t,))


def _exact(f, args):
    metal = _run(f, args, metal_device())
    cpu = _run(f, args, jax.devices("cpu")[0])
    for g, w in zip(metal, cpu):
        assert g.shape == w.shape and g.dtype == w.dtype, (g.shape, w.shape)
        bad = ~((g == w) | (np.isnan(g) & np.isnan(w)))
        assert not bad.any(), f"{int(bad.sum())} of {g.size} differ"


_W33 = ((1, 3, 3, 1), (1, 2, 2, 1))


@pytest.mark.parametrize("pad", ["SAME", "VALID"])
def test_maxpool_vjp_nan_is_xla_exact(pad):
    # 3x3: the sequential select.  SAME puts NaNs and -inf next to padding.
    x = _nan_data((4, 15, 16, 8), 21)
    x[0, :3, :3] = -np.inf
    _exact(_maxpool_vjp_counts(*_W33, pad), (x,))


def test_maxpool_vjp_ties_are_xla_exact():
    x = np.random.default_rng(22).integers(0, 3, (4, 15, 16, 8)).astype(
        np.float32)
    _exact(_maxpool_vjp_counts(*_W33, "SAME"), (x,))
    # 5x5 stride 1: the separable select; on ordered data the same winner
    _exact(_maxpool_vjp_counts((1, 5, 5, 1), (1, 1, 1, 1), "SAME"), (x,))


@pytest.mark.xfail(strict=True, reason=(
    "the separable select (windows past 9 elements) may pick a different "
    "element than XLA's sequential loop when a window holds a NaN"))
def test_maxpool_vjp_nan_separable_differs():
    x = _nan_data((4, 15, 16, 8), 23)
    _exact(_maxpool_vjp_counts((1, 5, 5, 1), (1, 1, 1, 1), "SAME"), (x,))


@pytest.mark.parametrize("data", ["ties", "nan"])
def test_maxpool_jvp_is_xla_exact(data):
    # select_and_gather_add, 3x3/2 VALID: the sequential gather fold from
    # the inits, XLA's own loop.  Ties: half-integers, many equal maxima.
    # Exact on NaN data only for the SEQUENTIAL fold (windows of up to 9
    # elements) without holes: the two strict xfails below pin the other
    # two NaN differences (the separable fold; a window whose data ends in
    # a NaN followed by padding).
    r = np.random.default_rng(24)
    shape = (4, 15, 17, 8)
    if data == "ties":
        x = (r.integers(0, 4, shape) / 2).astype(np.float32)
    else:
        x = _nan_data(shape, 25)
    t = r.standard_normal(shape).astype(np.float32)
    _exact(_maxpool_jvp(*_W33, "VALID"), (x, t))
    if data == "ties":
        _exact(_maxpool_jvp(*_W33, "SAME"), (x, t))
        _exact(_maxpool_jvp((1, 5, 5, 1), (1, 1, 1, 1), "SAME"), (x, t))


@pytest.mark.xfail(strict=True, reason=(
    "the separable gather fold (windows past 9 elements) may pick a different "
    "(key, value) pair than XLA's sequential loop when a window holds a NaN, "
    "even without padding (review 2: 1718 of 4576 tangents at 10 % NaN)"))
def test_maxpool_jvp_nan_separable_differs():
    r = np.random.default_rng(26)
    shape = (4, 15, 17, 8)
    x = _nan_data(shape, 27)
    t = r.standard_normal(shape).astype(np.float32)
    _exact(_maxpool_jvp((1, 5, 5, 1), (1, 1, 1, 1), "VALID"), (x, t))


@pytest.mark.xfail(strict=True, reason=(
    "padding: XLA:CPU skips holes, the gather fold reads them as a key no "
    "element loses to, so a window whose data ENDS in a NaN followed by "
    "padding keeps the NaN on CPU and the padding's pair here (review 2: 56 "
    "of 2304 tangents at 10 % NaN; more often under base dilation)"))
def test_maxpool_jvp_nan_then_padding_differs():
    r = np.random.default_rng(28)
    shape = (4, 15, 17, 8)
    x = _nan_data(shape, 29)
    t = r.standard_normal(shape).astype(np.float32)
    _exact(_maxpool_jvp(*_W33, "SAME"), (x, t))


# The MATERIALIZING arms of both selects (a window dimension past
# METALJAX_WINDOW_FOLD_MAX, or every fold off) are MLX's argmax / argmin over
# the window copy, every NaN read as the select's losing extreme
# (ops_reduce.cc `select_keys` / `select_arg`): the first maximum, and a NaN
# never wins -- the v0.32.0 build's rule.  select_and_gather_add's arm also
# reads holes as `select_loser` and lets the inits keep the selection where
# GE / LE holds against the winner's raw key, as its fold does (an all -inf
# window of a max pool returns the inits' pair, as on XLA:CPU; the v0.32.0
# build returned the window's first element).  On ordered data both arms are
# XLA:CPU's selection.  With a NaN inside a window XLA's loop differs (a NaN
# takes the selection, the element after it takes it back): the exactness
# tests above forced onto these arms fail, on the v0.32.0 build too (894 and
# 1005 of 7680 VJP counts, the JVP case as well), and so does a 65-wide
# window under the default knobs.  NaN-in-window exactness of the selects is
# deferred past 0.12.0 (the separable folds' strict xfails above are the
# same deferral); a closed form of XLA's loop was tried on these arms and
# withdrawn for its cost (notes/pooling-size-cap-2026-11.md, last section).

_NAN_DEFERRED = ("NaN-in-window select exactness is deferred past 0.12.0; "
                 "the materializing arm keeps 'a NaN never wins'")

_CHILD_SELECT = r'''
import sys
sys.path.insert(0, ".")
import test_pooling as T
run = {"vjp_nan_SAME": lambda: T.test_maxpool_vjp_nan_is_xla_exact("SAME"),
       "vjp_nan_VALID": lambda: T.test_maxpool_vjp_nan_is_xla_exact("VALID"),
       "vjp_ties": T.test_maxpool_vjp_ties_are_xla_exact,
       "jvp_ties": lambda: T.test_maxpool_jvp_is_xla_exact("ties"),
       "jvp_nan": lambda: T.test_maxpool_jvp_is_xla_exact("nan"),
       "ordered": T._ordered_selects}[sys.argv[1]]
try:
    run()
    print("RESULT OK")
except AssertionError as e:
    print("RESULT DIFFER", str(e)[:300])
'''


def _forced_select(name):
    """One select test in a child with every fold off (the materializing
    arms).  A value difference is an AssertionError; anything else (a crash,
    a decline) is a RuntimeError, so a strict xfail cannot absorb it."""
    env = dict(os.environ, METALJAX_WINDOW_FOLD_MAX="0")
    r = subprocess.run([sys.executable, "-c", _CHILD_SELECT, name], env=env,
                       capture_output=True, text=True, timeout=600,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if r.returncode != 0 or not last.startswith("RESULT"):
        raise RuntimeError((r.stdout[-3000:], r.stderr[-3000:]))
    assert last == "RESULT OK", last


def _ordered_selects():
    # Ordered data beyond the ties above: whole windows of -inf (the gather's
    # inits keep the selection), signed zeros, a min pool, explicit padding,
    # base and window dilation (the JVP; jax has no max-pool VJP with
    # dilation).
    # Odd spatial sizes.  On some shapes with one-sided SAME padding (e.g.
    # 3x3/2 over (2, 15, 16, 4)) XLA:CPU's JVP does not return the first of
    # tied maxima, and every arm differs from it alike, the folds included
    # (found while testing these arms; not investigated).
    r = np.random.default_rng(35)
    shape = (2, 11, 13, 3)
    x = r.integers(0, 3, shape).astype(np.float32)
    x[r.random(shape) < 0.3] = -np.inf
    x[:, :4, :4] = -np.inf
    z = r.choice(np.array([-0.0, 0.0, -1.0], np.float32), shape)
    t = r.standard_normal(shape).astype(np.float32)
    pad = ((0, 0), (1, 2), (2, 0), (0, 0))
    for v in (x, z):
        _exact(_maxpool_vjp_counts(*_W33, "SAME"), (v,))
        _exact(_maxpool_vjp_counts((1, 3, 3, 1), (1, 1, 1, 1), pad), (v,))
        _exact(_maxpool_jvp(*_W33, "SAME"), (v, t))
        _exact(_maxpool_jvp((1, 3, 3, 1), (1, 1, 1, 1), pad), (v, t))
    s1 = (1, 1, 1, 1)
    _exact(_maxpool_jvp((1, 3, 3, 1), s1, ((0, 0), (1, 1), (1, 1), (0, 0)),
                        bd=(1, 2, 2, 1)), (x, t))
    _exact(_maxpool_jvp((1, 3, 3, 1), s1, "SAME", wdl=(1, 2, 2, 1)), (x, t))
    m = -x                   # a min pool on the mirrored data: +inf windows
    _exact(_maxpool_vjp_counts(*_W33, "SAME", is_max=False), (m,))
    _exact(_maxpool_jvp(*_W33, "SAME", is_max=False), (m, t))


@pytest.mark.parametrize("name", ["vjp_ties", "jvp_ties", "ordered"])
def test_materializing_selects_on_ordered_data_are_xla_exact(name):
    _forced_select(name)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_NAN_DEFERRED)
@pytest.mark.parametrize("name", ["vjp_nan_SAME", "vjp_nan_VALID", "jvp_nan"])
def test_materializing_selects_nan_in_window(name):
    _forced_select(name)


_W65 = ((1, 65, 1), (1, 7, 1))


def _w65_ordered(seed):
    # Ties, -inf and a whole -inf stretch longer than a window.
    r = np.random.default_rng(seed)
    x = (r.integers(0, 4, (3, 400, 4)) / 2).astype(np.float32)
    x[r.random(x.shape) < 0.2] = -np.inf
    x[0, :70] = -np.inf
    return x


@pytest.mark.parametrize("pad", ["SAME", "VALID"])
def test_wide_window_maxpool_vjp_is_xla_exact(pad):
    # A 65-wide window does not fold: the materializing select, default knobs.
    _exact(_maxpool_vjp_counts(*_W65, pad), (_w65_ordered(32),))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_NAN_DEFERRED)
@pytest.mark.parametrize("pad", ["SAME", "VALID"])
def test_wide_window_maxpool_vjp_nan(pad):
    x = _nan_data((3, 400, 4), 31)
    x[0, :70] = -np.inf
    _exact(_maxpool_vjp_counts(*_W65, pad), (x,))


@pytest.mark.parametrize("pad", ["SAME", "VALID"])
def test_wide_window_maxpool_jvp_is_xla_exact(pad):
    r = np.random.default_rng(33)
    t = r.standard_normal((3, 400, 4)).astype(np.float32)
    _exact(_maxpool_jvp(*_W65, pad), (_w65_ordered(36), t))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_NAN_DEFERRED)
def test_wide_window_maxpool_jvp_nan():
    r = np.random.default_rng(33)
    shape = (3, 400, 4)
    x = _nan_data(shape, 34)
    t = r.standard_normal(shape).astype(np.float32)
    _exact(_maxpool_jvp(*_W65, "VALID"), (x, t))


# What the scatter arm DOES on NaN data, pinned against a numpy model of its
# rule: every window's first maximum with NaN read as the losing extreme (a
# window holding nothing above it -- NaN and -inf only -- picks its first
# element, padding included, whose count is then dropped).  That is the
# v0.32.0 build's argmax, bit for bit.  A 65-wide window under the default
# knobs, and a 3x3 one forced onto the arm (and in slabs).

def _first_max_counts(x, wd, st, pad, is_max):
    """Max- (min-) pool VJP counts of a rank-3 (N, L, C) operand over a 1-D
    window, the select being numpy's first arg-max of the NaN-mapped
    window."""
    lose = -np.inf if is_max else np.inf
    n, length, c = x.shape
    lo, hi = lax.padtype_to_pads((length,), (wd,), (st,), pad)[0] \
        if isinstance(pad, str) else pad
    xp = np.full((n, lo + length + hi, c), lose, np.float32)
    xp[:, lo:lo + length] = np.where(np.isnan(x), lose, x)
    counts = np.zeros_like(xp)
    for o in range((xp.shape[1] - wd) // st + 1):
        w = xp[:, o * st:o * st + wd]
        k = np.argmax(w, axis=1) if is_max else np.argmin(w, axis=1)
        np.add.at(counts, (np.arange(n)[:, None], o * st + k,
                           np.arange(c)[None, :]), 1)
    return counts[:, lo:lo + length]


def _scatter_nan_data(seed, shape):
    x = _nan_data(shape, seed, 0.2)
    x[0, :80] = np.nan                         # NaN-only windows
    x[1, :90] = np.where(np.arange(90)[:, None] % 3 == 0, -np.inf, np.nan)
    return x


_CHILD_SCATTER = r'''
import sys, json
sys.path.insert(0, ".")
import numpy as np
import test_pooling as T
from helpers import metal_device
bad = []
for wd, st, pad in [(3, 2, "SAME"), (3, 1, "VALID"), (5, 2, (2, 1))]:
    for is_max in (True, False):
        bad += T._scatter_vs_model(wd, st, pad, is_max, 41 + wd, (3, 120, 4))
print("RESULT", json.dumps(bad))
'''


def _scatter_vs_model(wd, st, pad, is_max, seed, shape):
    x = _scatter_nan_data(seed, shape)
    if not is_max:
        x = -x               # NaN stays, -inf becomes the min's losing +inf
    pads = pad if isinstance(pad, str) else ((0, 0), pad, (0, 0))
    got = _run(_maxpool_vjp_counts((1, wd, 1), (1, st, 1), pads, is_max),
               (x,), metal_device())[0]
    want = _first_max_counts(x, wd, st, pad, is_max)
    if np.array_equal(got, want):
        return []
    return [f"{wd}/{st}/{pad}/{'max' if is_max else 'min'}: "
            f"{int((got != want).sum())} of {got.size} counts differ"]


@pytest.mark.parametrize("is_max", [True, False], ids=["max", "min"])
@pytest.mark.parametrize("pad", ["SAME", "VALID"])
def test_wide_window_scatter_on_nan_data_is_the_first_max(pad, is_max):
    bad = _scatter_vs_model(65, 7, pad, is_max, 37, (3, 400, 4))
    assert not bad, bad


@pytest.mark.parametrize("env", [{}, _SLABS], ids=["one-piece", "slabs"])
def test_forced_scatter_on_nan_data_is_the_first_max(env):
    r = subprocess.run([sys.executable, "-c", _CHILD_SCATTER],
                       env=dict(os.environ, METALJAX_WINDOW_FOLD_MAX="0", **env),
                       capture_output=True, text=True, timeout=600,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    last = r.stdout.strip().splitlines()[-1]
    assert last == "RESULT []", last


# What the GATHER arm (the JVP) does on NaN data, pinned the same way: the
# pick is the scatter arm's (the first maximum, a NaN never winning, holes
# read as the losing extreme), then the inits' pair (tangent 0) takes over
# wherever the PICKED element's raw key is the losing extreme itself (GE / LE
# holds): an all -inf window, or a NaN / -inf-only window whose first
# position is a -inf or a hole.  A picked NaN keeps the selection (GE / LE
# against a NaN is false), as on the v0.32.0 build -- and as on XLA:CPU
# where the NaN is the window's only data element and sits in its first
# position, padding after it (the review's repro: [1, 2, NaN], window 65,
# padding (0, 64) -- the third window), which is checked against XLA:CPU
# directly.  Behind LEADING padding the pick is a hole and the inits' pair
# wins, as on the v0.32.0 build; XLA:CPU skips holes and takes the NaN.

def _first_max_tangents(x, t, wd, st, pad, is_max):
    """The gather arm's tangents of a rank-3 (N, L, C) operand over a 1-D
    window, and the mask of windows whose only data element is a NaN in the
    window's first position (holes after it)."""
    lose = -np.inf if is_max else np.inf
    n, length, c = x.shape
    lo, hi = lax.padtype_to_pads((length,), (wd,), (st,), pad)[0] \
        if isinstance(pad, str) else pad
    xp = np.full((n, lo + length + hi, c), lose, np.float32)
    xp[:, lo:lo + length] = x
    tp = np.zeros_like(xp)
    tp[:, lo:lo + length] = t
    data = np.zeros(xp.shape[1], bool)
    data[lo:lo + length] = True
    outs, lone = [], []
    for o in range((xp.shape[1] - wd) // st + 1):
        w = xp[:, o * st:o * st + wd]
        m = np.where(np.isnan(w), lose, w)
        k = (np.argmax(m, axis=1) if is_max else np.argmin(m, axis=1))[:, None]
        raw = np.take_along_axis(w, k, 1)[:, 0]
        got = np.take_along_axis(tp[:, o * st:o * st + wd], k, 1)[:, 0]
        outs.append(np.where(raw == lose, np.float32(0), got))
        d = data[o * st:o * st + wd]
        lone.append(d[0] & (d.sum() == 1) & np.isnan(w[:, 0]))
    return np.stack(outs, 1), np.stack(lone, 1)


def _gather_vs_model(wd, st, pad, is_max, seed, shape):
    x = _scatter_nan_data(seed, shape)
    x[2, 0] = x[2, -1] = np.nan     # one-element NaN windows (padding after)
    x[2, 1] = -np.inf
    if not is_max:
        x = -x
    t = np.random.default_rng(seed + 1).standard_normal(shape).astype(
        np.float32)
    pads = pad if isinstance(pad, str) else ((0, 0), pad, (0, 0))
    f = _maxpool_jvp((1, wd, 1), (1, st, 1), pads, is_max)
    got = _run(f, (x, t), metal_device())[1]
    cpu = _run(f, (x, t), jax.devices("cpu")[0])[1]
    want, lone = _first_max_tangents(x, t, wd, st, pad, is_max)
    tag = f"{wd}/{st}/{pad}/{'max' if is_max else 'min'}"
    bad = []
    if not np.array_equal(got, want):
        bad.append(f"{tag}: {int((got != want).sum())} of {got.size} "
                   f"tangents differ from the model")
    if isinstance(pad, tuple):
        if not lone.any():
            bad.append(f"{tag}: no one-element NaN window")
        elif not np.array_equal(got[lone], cpu[lone]):
            bad.append(f"{tag}: {int((got[lone] != cpu[lone]).sum())} of "
                       f"{int(lone.sum())} one-element NaN windows differ "
                       f"from XLA:CPU")
    return bad


_CHILD_GATHER = r'''
import sys, json
sys.path.insert(0, ".")
import test_pooling as T
bad = []
for wd, st, pad in [(3, 2, "SAME"), (3, 1, (2, 2)), (5, 7, (0, 4))]:
    for is_max in (True, False):
        bad += T._gather_vs_model(wd, st, pad, is_max, 51 + wd, (3, 120, 4))
print("RESULT", json.dumps(bad))
'''


@pytest.mark.parametrize("is_max", [True, False], ids=["max", "min"])
@pytest.mark.parametrize("pad", ["SAME", (63, 64), (0, 64)],
                         ids=["SAME", "pad63-64", "pad0-64"])
def test_wide_window_gather_on_nan_data_is_the_first_max(pad, is_max):
    bad = _gather_vs_model(65, 7, pad, is_max, 47, (3, 400, 4))
    assert not bad, bad


@pytest.mark.parametrize("env", [{}, _SLABS], ids=["one-piece", "slabs"])
def test_forced_gather_on_nan_data_is_the_first_max(env):
    r = subprocess.run([sys.executable, "-c", _CHILD_GATHER],
                       env=dict(os.environ, METALJAX_WINDOW_FOLD_MAX="0", **env),
                       capture_output=True, text=True, timeout=600,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    last = r.stdout.strip().splitlines()[-1]
    assert last == "RESULT []", last


# ---------------------------------------------------------------------------
# peak memory: the paths the slabbed materialization used to take
# ---------------------------------------------------------------------------
#
# Each case runs in a fresh child: one small warm-up call of the same
# function, then the measured call; the growth of the process's physical
# footprint (macOS phys_footprint, lifetime max minus the footprint before
# the measured call) must stay under `limit` x the window copy those
# programs used to materialize ([out..., window] elements of every operand).
# Measured on the first slab candidate (all slabs alive at once): the
# max-pool JVP at B128 grew 2.9 GB (window copy 1.7 GB), the 65-wide sum at
# B32 2.2 GB (copy 2.0 GB).

_MEM_CHILD = r'''
import ctypes, json, os, sys
import numpy as np, jax, jax.numpy as jnp
from jax import lax
_lib = ctypes.CDLL("/usr/lib/libproc.dylib")
def footprint():
    buf = (ctypes.c_uint64 * 64)()
    _lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf))
    return buf[2 + 7], buf[2 + 28]   # ri_phys_footprint, lifetime max
case = sys.argv[1]
def mp(x):
    return lax.reduce_window(x, -jnp.inf, lax.max, (1, 3, 3, 1), (1, 2, 2, 1),
                             "SAME")
if case == "maxpool-jvp":       # select_and_gather_add: the gather fold
    shape, nin, wflat = (128, 112, 112, 64), 2, 9
    f = lambda x, t: jax.jvp(mp, (x,), (t,))[1]
    out = (128, 56, 56, 64)
elif case == "sum-1x65":        # a monoid dimension past 64: doubling
    shape, nin, wflat = (32, 64, 256, 16), 1, 65
    f = lambda x: lax.reduce_window(x, 0., lax.add, (1, 1, 65, 1),
                                    (1, 1, 1, 1), "SAME")
    out = shape
elif case == "logaddexp-slabs": # a generic body, slabbed (forced small)
    shape, nin, wflat = (128, 56, 56, 64), 1, 9
    f = lambda x: lax.reduce_window(x, -jnp.inf, jnp.logaddexp,
                                    (1, 3, 3, 1), (1, 1, 1, 1), "SAME")
    out = shape
elif case.startswith("select-"):  # a 65-wide max pool: the materializing
    w65 = lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (1, 65, 1),
                                      (1, 1, 1), "VALID")
    shape, out = (4, 4096, 64), (4, 4032, 64)
    if case == "select-grad":     # select_and_scatter
        nin, wflat = 1, 65
        f = jax.grad(lambda x: jnp.sum(w65(x) ** 2))
    else:                         # select_and_gather_add (keys and tangents)
        nin, wflat = 2, 65
        f = lambda x, t: jax.jvp(w65, (x,), (t,))[1]
g = jax.jit(f)
r = np.random.default_rng(0)
small = [r.standard_normal((2,) + shape[1:], dtype=np.float32)
         for _ in range(nin)]
np.asarray(g(*small))
xs = [jax.device_put(r.standard_normal(shape, dtype=np.float32))
      for _ in range(nin)]
np.asarray(xs[0] + 0)
before = footprint()[0]
np.asarray(g(*xs))
grow = footprint()[1] - before
copy = nin * 4 * wflat * int(np.prod(out))
print(json.dumps({"case": case, "growth": grow, "copy": copy}))
'''

_MEM = [
    ("maxpool-jvp", {}, 0.75),
    ("sum-1x65", {}, 0.25),
    ("logaddexp-slabs", {"METALJAX_WINDOW_ONE_PIECE_MAX": "0",
                         "METALJAX_WINDOW_SLAB_BYTES": str(16 << 20)}, 0.75),
]


@pytest.mark.parametrize("case,env,limit", _MEM, ids=[m[0] for m in _MEM])
def test_peak_memory_stays_below_the_window_copy(case, env, limit):
    import json
    r = subprocess.run([sys.executable, "-c", _MEM_CHILD, case],
                       env=dict(os.environ, JAX_PLATFORMS="metal", **env),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    m = json.loads(r.stdout.strip().splitlines()[-1])
    assert m["growth"] < limit * m["copy"], (
        f"grew {m['growth'] / 2**20:.0f} MB, the window copy is "
        f"{m['copy'] / 2**20:.0f} MB (limit {limit})")


# The materializing selects (a window dimension past 64, one piece) hold the
# window copy and little else: an argmax over the NaN-mapped copy.  Measured
# growth over the copy (3 runs each, ~/.cache/metaljax-bench/logs/jax0120/
# select/logs/mem-*.log): 1.14x for the gradient, 1.02x for the JVP, as on
# the v0.32.0 build (1.14x / 1.02x); the closed form of XLA's loop tried on
# these arms (2026-11-21) held 3.67x / 2.42x.
@pytest.mark.parametrize("case,limit", [("select-grad", 1.5),
                                        ("select-jvp", 1.5)],
                         ids=["select-grad", "select-jvp"])
def test_peak_memory_of_the_materializing_select(case, limit, monkeypatch):
    # The default window knobs: the forward max pool folds.  With every fold
    # off (METALJAX_WINDOW_FOLD_MAX=0) it materializes a window copy of its
    # own as well, and the gradient grows 2.05x the copy here against 1.05x
    # on the v0.32.0 build (3.58x on the closed form; mem-fold0-*.log): the
    # NaN-mapped copy is not the forward's plain copy, which the old argmax
    # apparently shared.
    for k in [k for k in os.environ if k.startswith("METALJAX_WINDOW_")]:
        monkeypatch.delenv(k)
    test_peak_memory_stays_below_the_window_copy(case, {}, limit)


# ---------------------------------------------------------------------------
# the cost walk: a cumulative scan is ONE scan entry
# ---------------------------------------------------------------------------
#
# jnp.cumsum is a reduce_window on every platform; the lowering turns it into
# one scan entry, and the compile decisions' cost walk must charge it as one,
# whatever its length -- the first slab candidate charged a length-n cumsum
# as a window fold or a slabbed materialization of n x n elements, and a
# while loop around a 262144-long cumsum went from one flush per 64
# iterations to one per 4 (+21 % wall time).

_COST_CHILD = r'''
import sys
import numpy as np, jax, jax.numpy as jnp
from jax import lax
n = int(sys.argv[1])
def f(x):
    def body(i, c):
        return jnp.cumsum(c, axis=-1) * 1e-3 + c
    return lax.fori_loop(0, 64, body, x)
np.asarray(jax.jit(f)(np.ones((8, n), np.float32)))
'''


def test_cumsum_cost_does_not_depend_on_its_length():
    import re
    costs = {}
    for n in (3, 64, 65536):
        r = subprocess.run([sys.executable, "-c", _COST_CHILD, str(n)],
                           env=dict(os.environ, JAX_PLATFORMS="metal",
                                    METALJAX_DEBUG="1"),
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-3000:]
        costs[n] = re.findall(r"while gate: cost=(\d+)", r.stderr)
        assert costs[n], r.stderr[-3000:]
    assert costs[3] == costs[64] == costs[65536], costs
