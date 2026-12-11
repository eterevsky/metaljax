"""Gathers whose window on axis 0 has as many elements as an operand row
without being one row: (4, 1) or (2, 2) of an (N, 4) operand, (2, 1, 2) of
an (N, 2, 2) one.

MLX's Metal gather took its whole-row shortcut (`gather_front`, one row per
index) whenever the plugin's `mx::gather` had one index array on axis 0, a
row-contiguous operand and a slice of exactly a row's element count -- the
shape of the slice was never checked, so these windows came back as row
`start` instead (vendored MLX fork branch
fix-0.32.5/gather-front-whole-row).  The plugin issues such a gather for a
StableHLO gather with `start_index_map = (0,)` and a partial window -- or
with an EMPTY start_index_map and no batching dims, where it synthesises a
zero index on axis 0 -- and from three scatter arms that read the operand
back over the update window: the single-window SET's out-of-bounds guard,
the apply body (jax's `scatter_apply`, unique or not) and the complex
MULTIPLY.

Every comparison here is bit-exact against the CPU backend (a gather and
these scatters only move values), and every case first checks that the
right answer differs from what the shortcut returned, so a pass means the
window was read.
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax

GDN = lax.GatherDimensionNumbers
SDN = lax.ScatterDimensionNumbers
PROMISE = lax.GatherScatterMode.PROMISE_IN_BOUNDS

DTYPES = [np.float32, ml_dtypes.bfloat16, np.int32, np.int8, np.bool_,
          np.complex64]
DTYPE_IDS = ["f32", "bf16", "i32", "i8", "bool", "c64"]

# (operand shape, window): one start index on axis 0, window[0] > 1 or a
# partial trailing window, and prod(window) == prod(shape[1:]).
WINDOWS = [
    ((4, 4), (4, 1)),
    ((8, 4), (2, 2)),
    ((8, 4), (4, 1)),
    ((6, 6), (2, 3)),
    ((6, 6), (3, 2)),
    ((16, 12), (3, 4)),
    ((8, 2, 2), (2, 1, 2)),
    ((8, 2, 2), (2, 2, 1)),
    ((5, 3, 4), (3, 1, 4)),
]
WINDOW_IDS = ["x".join(map(str, s)) + "-" + "x".join(map(str, w))
              for s, w in WINDOWS]


def _operand(shape, dtype, seed=1):
    n = int(np.prod(shape))
    if dtype == np.bool_:
        return np.random.default_rng(seed).integers(0, 2, n).astype(
            np.bool_).reshape(shape)
    if dtype == np.int8:
        return ((np.arange(n) % 251) - 125).astype(np.int8).reshape(shape)
    if dtype == np.complex64:
        a = np.arange(n, dtype=np.float32)
        return (a - 1j * (a + 0.5)).astype(np.complex64).reshape(shape)
    return np.arange(n).astype(dtype).reshape(shape)


def _run(f, args, device, jit):
    g = jax.jit(f) if jit else f
    with jax.default_device(device):
        out = g(*[jax.device_put(a, device) for a in args])
    return np.asarray(out)


def _exact(f, args, jit=True):
    """f on metal vs on cpu, bit for bit; returns the CPU result."""
    want = _run(f, args, jax.devices("cpu")[0], jit)
    got = _run(f, args, jax.devices("metal")[0], jit)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert got.tobytes() == want.tobytes(), (
        f"metal != cpu\nmetal:\n{got}\ncpu:\n{want}")
    return want


def _rows(x, starts, window):
    """What the whole-row shortcut returned: row `start` per index, read
    as the window's element count."""
    flat = x.reshape(x.shape[0], -1)
    return np.stack([flat[s] for s in starts]).reshape(
        (len(starts),) + tuple(window))


def _gather(window, mode=PROMISE):
    r = len(window)
    dn = GDN(offset_dims=tuple(range(1, r + 1)), collapsed_slice_dims=(),
             start_index_map=(0,))
    return lambda a, i: lax.gather(a, i, dn, slice_sizes=window, mode=mode)


def _starts(n, k, batch):
    # in-bounds starts, the first one 0 (the reviewers' case) and the
    # last one the largest legal start
    top = n - k
    s = [0, top, min(1, top), top // 2][:batch]
    return np.array(s, np.int32)


@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape,window", WINDOWS, ids=WINDOW_IDS)
def test_gather_window_one_index(shape, window, dtype, jit):
    x = _operand(shape, dtype)
    starts = _starts(shape[0], window[0], 1)
    want = _exact(_gather(window), (x, starts[:, None]), jit=jit)
    assert want.tobytes() != _rows(x, starts, window).tobytes()


@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape,window", WINDOWS, ids=WINDOW_IDS)
def test_gather_window_index_batch(shape, window, dtype, jit):
    x = _operand(shape, dtype)
    starts = _starts(shape[0], window[0], 4)
    want = _exact(_gather(window), (x, starts[:, None]), jit=jit)
    assert want.tobytes() != _rows(x, starts, window).tobytes()


def test_gather_window_index_batch_2d():
    # a (2, 3) batch of starts, index_vector_dim last
    x = _operand((8, 4), np.float32)
    starts = np.array([[0, 2, 6], [5, 1, 3]], np.int32)
    dn = GDN(offset_dims=(2, 3), collapsed_slice_dims=(),
             start_index_map=(0,))
    f = lambda a, i: lax.gather(a, i, dn, slice_sizes=(2, 2), mode=PROMISE)
    want = _exact(f, (x, starts[..., None]))
    assert want.tobytes() != _rows(x, starts.ravel(), (2, 2)).tobytes()


@pytest.mark.parametrize("mode", ["clip", "fill"])
def test_gather_window_modes(mode):
    # jax's default gather mode (fill) masks out-of-bounds starts around
    # the gather (in-bounds starts here: the fill value is a NaN whose bits
    # are the backend's); clip clamps them (start 3 of a (2, 2) window of a
    # (4, 4) operand reads at 2).
    x = _operand((4, 4), np.float32)
    starts = np.array([0, 1, 3 if mode == "clip" else 2], np.int32)
    _exact(_gather((2, 2), mode=mode), (x, starts[:, None]))
    want = _exact(_gather((2, 2), mode=mode), (x, starts[:1, None]))
    assert want.tobytes() != _rows(x, starts[:1], (2, 2)).tobytes()


@pytest.mark.parametrize("src", ["transposed", "strided", "sliced"])
def test_gather_window_noncontiguous_source(src):
    # The operand is produced inside the program by a view-making op.  MLX
    # receives the view itself, which is not row-contiguous, so the
    # shortcut was never taken here: this passed before the fix too, and
    # stays as the guard that the window is read through the view.
    base = _operand((8, 8), np.float32)
    view = {"transposed": lambda a: a.T,
            "strided": lambda a: a[:, ::2],
            "sliced": lambda a: a[:, 2:6]}[src]
    v = np.asarray(view(base))
    window = (v.shape[1], 1)
    starts = np.array([0], np.int32)
    f = lambda a, i: _gather(window)(view(a), i)
    want = _exact(f, (base, starts[:, None]))
    assert want.tobytes() != _rows(v, starts, window).tobytes()


# -- scatter arms that gather the operand back over the update window -----

SCATTER_WINDOWS = [((4, 4), (4, 1), 1), ((8, 4), (2, 2), 7),
                   ((8, 2, 2), (2, 1, 2), 7)]
SCATTER_IDS = ["4x4-4x1", "8x4-2x2", "8x2x2-2x1x2"]


def _sdn(window):
    r = len(window)
    return SDN(update_window_dims=tuple(range(1, r + 1)),
               inserted_window_dims=(), scatter_dims_to_operand_dims=(0,))


def _updates(window, dtype):
    u = _operand((1,) + tuple(window), dtype, seed=1)
    if dtype == np.bool_:
        return np.ones_like(u)
    return (u + u.dtype.type(100)).astype(dtype) if dtype != np.int8 else (
        u // 2 + 50).astype(np.int8)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape,window,oob", SCATTER_WINDOWS,
                         ids=SCATTER_IDS)
def test_scatter_set_single_window_oob_drop(shape, window, oob, dtype):
    # One window whose start is out of bounds: XLA drops the update, so
    # the result is the operand.  The plugin writes the window back over
    # itself (gathered at the clamped start) -- that gather is the one.
    x = _operand(shape, dtype)
    u = _updates(window, dtype)
    f = lambda o, i, u: lax.scatter(o, i, u, _sdn(window), mode="drop")
    want = _exact(f, (x, np.array([[oob]], np.int32), u))
    assert want.tobytes() == x.tobytes()


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("unique", [True, False], ids=["unique", "seq"])
@pytest.mark.parametrize("shape,window,oob", SCATTER_WINDOWS,
                         ids=SCATTER_IDS)
def test_scatter_apply_window(shape, window, oob, unique, dtype):
    # jax's scatter_apply: the body runs on the gathered window.  With
    # unique_indices it is one gather + set; without, one window at a time.
    x = _operand(shape, dtype)
    body = jnp.logical_not if dtype == np.bool_ else (lambda v: v * 2 + 1)
    idx = np.array([[0]], np.int32)
    f = lambda o, i: lax.scatter_apply(
        o, i, body, _sdn(window), update_shape=(1,) + tuple(window),
        indices_are_sorted=True, unique_indices=unique, mode=PROMISE)
    want = _exact(f, (x, idx))
    # the window really changed (and the rest did not)
    assert want.tobytes() != x.tobytes()


@pytest.mark.parametrize("unique", [True, False], ids=["unique", "seq"])
def test_scatter_apply_window_two_windows(unique):
    x = _operand((8, 4), np.float32)
    idx = np.array([[0], [4]], np.int32)
    f = lambda o, i: lax.scatter_apply(
        o, i, lambda v: v * 3 - 1, _sdn((2, 2)), update_shape=(2, 2, 2),
        indices_are_sorted=True, unique_indices=unique, mode=PROMISE)
    _exact(f, (x, idx))


@pytest.mark.parametrize("mode", ["promise_in_bounds", "drop", "clip"])
@pytest.mark.parametrize("shape,window,oob", SCATTER_WINDOWS,
                         ids=SCATTER_IDS)
def test_scatter_mul_complex_window(shape, window, oob, mode):
    # The complex MULTIPLY arm (unique indices only): gather the window,
    # multiply, set.
    x = _operand(shape, np.complex64)
    u = (_operand((1,) + tuple(window), np.complex64, seed=2) * 0.5
         + (1 + 2j)).astype(np.complex64)
    f = lambda o, i, u: lax.scatter_mul(
        o, i, u, _sdn(window), indices_are_sorted=True, unique_indices=True,
        mode=mode)
    want = _exact(f, (x, np.array([[0]], np.int32), u))
    assert want.tobytes() != x.tobytes()


# -- no index components at all: the plugin synthesises a zero index on axis 0

EMPTY_MAP = [((4, 4), (4, 1), (1, 0)), ((8, 4), (2, 2), (3, 0)),
             ((4, 4), (4, 1), (0,))]
EMPTY_MAP_IDS = ["4x4-4x1-idx1x0", "8x4-2x2-idx3x0", "4x4-4x1-idx0"]


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("shape,window,ishape", EMPTY_MAP, ids=EMPTY_MAP_IDS)
def test_gather_window_empty_index_map(shape, window, ishape, dtype):
    # start_index_map = () and no batching dims: every window starts at the
    # origin; the plugin's mx::gather gets one constant-zero index on axis 0.
    x = _operand(shape, dtype)
    r = len(window)
    lead = len(ishape) - 1
    dn = GDN(offset_dims=tuple(range(lead, lead + r)), collapsed_slice_dims=(),
             start_index_map=())
    f = lambda a, i: lax.gather(a, i, dn, slice_sizes=window)
    want = _exact(f, (x, np.zeros(ishape, np.int32)))
    nb = int(np.prod(ishape[:-1]))
    assert want.tobytes() != _rows(x, [0] * nb, window).tobytes()


def _sdn_empty(window):
    return SDN(update_window_dims=tuple(range(1, len(window) + 1)),
               inserted_window_dims=(), scatter_dims_to_operand_dims=())


@pytest.mark.parametrize("unique", [True, False], ids=["unique", "seq"])
def test_scatter_apply_window_empty_index_map(unique):
    x = _operand((4, 4), np.float32)
    f = lambda o, i: lax.scatter_apply(
        o, i, lambda v: v * 2 + 1, _sdn_empty((4, 1)), update_shape=(1, 4, 1),
        unique_indices=unique, mode=PROMISE)
    want = _exact(f, (x, np.zeros((1, 0), np.int32)))
    assert want.tobytes() != x.tobytes()


def test_scatter_mul_complex_window_empty_index_map():
    x = _operand((4, 4), np.complex64)
    u = np.full((1, 4, 1), 2 + 1j, np.complex64)
    f = lambda o, i, u: lax.scatter_mul(
        o, i, u, _sdn_empty((4, 1)), unique_indices=True, mode=PROMISE)
    want = _exact(f, (x, np.zeros((1, 0), np.int32), u))
    assert want.tobytes() != x.tobytes()
