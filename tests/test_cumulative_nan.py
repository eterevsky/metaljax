"""Cumulative max/min with NaN, and the scans' grid, Metal vs CPU.

lax.cummax / lax.cummin (and every reduce_window jax spells as a full-width
cumulative window) reach MLX's scan through the cumulative peephole in
`Lowering::LowerReduceWindow` -> `mx::cummax` / `mx::cummin`.  Through MLX
v0.32.0 that scan DROPPED NaN: lax.cummax([1, nan, 0, 2]) gave [1, 1, 1, 2]
(XLA:CPU: [1, nan, nan, nan]), and a leading NaN came out as the -inf init,
a value not in the input.  Upstream #4047 (v0.32.1) made the scan propagate
NaN; the vendored MLX's fork branch fix-0.32.4/scan-nan-propagation
(notes/patches/07-scan-nan-propagation.patch, the remaining delta over
#4047: the payload rule, and f16/bf16 NaN on the CPU device) makes every output from the first NaN on (in scan order) a NaN, in both
directions, and the NaN it carries is the FIRST one in scan order -- also
across threads, simdgroups and blocks, which the payload tests pin.

What matches XLA:CPU bit for bit: f32 and f16, when every NaN in a window has
the same bit pattern (payload NaNs included).  What does not, pinned here as
strict xfails (NaN sign and payload follow the GPU: a recorded decision,
notes/gap-vs-jax-0.12.0.1-2026-11-11.md section 6):
  * bf16 -NaN: Metal's bfloat select returns a canonical +NaN (0x7fc0) where
    XLA:CPU keeps the sign (MLX's own bf16 `maximum` does the same);
  * windows holding NaNs with DIFFERENT bits: in reverse XLA:CPU keeps the
    lowest-index NaN (Metal: the first in reverse scan order, the highest
    index), and forward past 16 elements XLA:CPU's choice follows its
    ReduceWindowRewriter tiling;
  * signaling NaNs: XLA:CPU quiets them, Metal passes the bits through.
Signed zeros: XLA:CPU orders -0 < +0; Metal's max/min scans keep the LATER
tied element (in scan order), pinned in test_cumulative_minmax_signed_zero_ties.

The same MLX scan also sized its grid wrong (fixed upstream by #4420 in
v0.32.3) and, for a sliced size-1 scanned axis, ran its column blocks past
the data (upstream #4430, not in a tag yet; the fork cherry-picks it with its
own test, notes/patches/08-scan-grid-rows.patch -- the plugin hands MLX
contiguous copies, so it never reached that case): its strided kernel got
more rows
than the array has when an outer extent divides the scanned extent times the
stride ((5, 40, 37) over axis 1: 40 rows for 5), and a first version of the
fix counted rows in the LOGICAL shape, which over-runs broadcast inputs
(their data and the scan's output hold only the non-broadcast elements).
Both read and write past the arrays -- other arrays' values, and in some
sequences the scan's own answer, come out wrong.
"""

import os
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax

import helpers

BF16 = ml_dtypes.bfloat16
FLOATS = [np.float32, np.float16, BF16]
# NaN bit patterns per dtype: a negative quiet NaN, and a positive quiet NaN
# with payload bits (both written as bits, so no host conversion touches them).
NAN_BITS = {
    np.float32: {"-nan": (np.uint32, 0xFFC00000), "payload": (np.uint32, 0x7FC00123)},
    np.float16: {"-nan": (np.uint16, 0xFE00), "payload": (np.uint16, 0x7E23)},
    BF16: {"-nan": (np.uint16, 0xFFC0), "payload": (np.uint16, 0x7FE3)},
}


def _both(f, *args):
    got = helpers.run_metal(f, *args)
    with jax.default_device(jax.devices("cpu")[0]):
        want = [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]
    return got, want


def _bits(a):
    a = np.asarray(a)
    return a.view({4: np.uint32, 2: np.uint16, 1: np.uint8}[a.dtype.itemsize])


def _assert_select_equal(got, want):
    """A max/min scan returns one of its inputs: NaN positions, every other
    value and the NaN bit patterns must all match exactly."""
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.dtype == w.dtype
        with np.errstate(invalid="ignore"):   # a signaling NaN warns on cast
            gf, wf = g.astype(np.float64), w.astype(np.float64)
        np.testing.assert_array_equal(np.isnan(gf), np.isnan(wf),
                                      err_msg="NaN positions differ")
        m = ~np.isnan(wf)
        np.testing.assert_array_equal(gf[m], wf[m])
        np.testing.assert_array_equal(_bits(g), _bits(w),
                                      err_msg="NaN bit patterns differ")


def _x(n, dtype, pos, val, seed=0):
    x = np.random.default_rng(seed).standard_normal(n).astype(np.float32)
    x = x.astype(dtype)
    i = {"first": 0, "mid": n // 2, "last": n - 1}[pos]
    if val in ("-nan", "payload"):
        ut, b = NAN_BITS[dtype][val]
        x.view(ut)[i] = b
    else:
        x[i] = {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}[val]
    return x


def _bf16_sign_xfail(dtype, val):
    """bf16 -NaN: Metal returns +NaN (see module docstring).  A bf16 payload
    NaN needs no mark: XLA:CPU's bf16 max drops the payload too (0x7fe3 ->
    0x7fc0), so the two agree."""
    if dtype is BF16 and val == "-nan":
        return pytest.mark.xfail(
            strict=True, reason="Metal bf16 select canonicalizes the NaN sign "
            "(NaN sign follows the GPU: recorded decision)")
    return None


VALS = ("nan", "-nan", "payload", "inf", "-inf")


def _cases():
    out = []
    for dt in FLOATS:
        for n in (4, 1000, 5000):
            for pos in ("first", "mid", "last"):
                for val in VALS:
                    if n != 1000 and val in ("inf", "-inf", "payload"):
                        continue
                    marks = [m for m in [_bf16_sign_xfail(dt, val)] if m]
                    out.append(pytest.param(
                        dt, n, pos, val, marks=marks,
                        id=f"{np.dtype(dt).name}-n{n}-{val}@{pos}"))
    return out


@pytest.mark.parametrize("dtype,n,pos,val", _cases())
@pytest.mark.parametrize("op", ["cummax", "cummin"])
@pytest.mark.parametrize("reverse", [False, True])
def test_cumulative_minmax_nan(dtype, n, pos, val, op, reverse):
    x = _x(n, dtype, pos, val)
    fn = getattr(lax, op)
    got, want = _both(lambda v: fn(v, reverse=reverse), x)
    _assert_select_equal(got, want)


@pytest.mark.parametrize("dtype", FLOATS, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("shape,axis", [((64, 300), 0), ((64, 300), 1),
                                        ((300, 64), 0), ((5, 40, 37), 1),
                                        ((5, 40, 37), 2), ((2, 4, 3), 1)])
@pytest.mark.parametrize("op", ["cummax", "cummin"])
def test_cumulative_minmax_nan_nd(dtype, shape, axis, op):
    """Contiguous and strided kernels, NaN scattered over many rows."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(shape).astype(np.float32)
    flat = x.reshape(-1)
    flat[rng.choice(flat.size, max(1, flat.size // 97), replace=False)] = np.nan
    x = x.astype(dtype)
    fn = getattr(lax, op)
    for reverse in (False, True):
        got, want = _both(lambda v: fn(v, axis=axis, reverse=reverse), x)
        _assert_select_equal(got, want)


@pytest.mark.parametrize("dtype,val", [
    pytest.param(dt, val, marks=[m for m in [_bf16_sign_xfail(dt, val)] if m],
                 id=f"{np.dtype(dt).name}-{val}")
    for dt in FLOATS for val in ("nan", "-nan")])
def test_reduce_window_full_width_nan(dtype, val):
    """The windows jax's own cumulative lowering emits, written by hand:
    full width, prefix padding (forward) and suffix padding (reverse)."""
    n = 37
    x = _x(n, dtype, "mid", val)
    cases = [
        lambda v: lax.reduce_window(v, -jnp.inf, lax.max, (n,), (1,),
                                    [(n - 1, 0)]),
        lambda v: lax.reduce_window(v, -jnp.inf, lax.max, (n,), (1,),
                                    [(0, n - 1)]),
        lambda v: lax.reduce_window(v, jnp.inf, lax.min, (n,), (1,),
                                    [(n - 1, 0)]),
        lambda v: lax.reduce_window(v, jnp.inf, lax.min, (n,), (1,),
                                    [(0, n - 1)]),
    ]
    for f in cases:
        got, want = _both(f, x)
        _assert_select_equal(got, want)


@pytest.mark.parametrize("dtype", FLOATS, ids=lambda d: np.dtype(d).name)
def test_ufunc_accumulate_nan(dtype):
    x = _x(1000, dtype, "mid", "nan")
    for f in (jnp.maximum.accumulate, jnp.minimum.accumulate):
        got, want = _both(f, x)
        _assert_select_equal(got, want)


@pytest.mark.parametrize("dtype", [np.int32, np.int8, np.uint8],
                         ids=lambda d: np.dtype(d).name)
def test_cumulative_minmax_integers_unchanged(dtype):
    rng = np.random.default_rng(5)
    x = rng.integers(0 if dtype is np.uint8 else -50, 50,
                     (64, 300)).astype(dtype)
    for op in (lax.cummax, lax.cummin):
        for axis in (0, 1):
            for reverse in (False, True):
                helpers.check(lambda v: op(v, axis=axis, reverse=reverse), x)


@pytest.mark.parametrize("dtype", FLOATS, ids=lambda d: np.dtype(d).name)
def test_cumsum_cumprod_nan_inf(dtype):
    """The other scans the peephole sends to MLX propagate NaN and inf like
    XLA:CPU already (checked here so a scan change cannot regress them)."""
    for vals in ([1, np.nan, 2, 3], [np.inf, 1, -np.inf, 2],
                 [1, np.inf, np.inf, 2], [0, np.inf, 2, 3]):
        x = np.array(vals * 300, np.float32).astype(dtype)
        for f in (lax.cumsum, lax.cumprod):
            for reverse in (False, True):
                got, want = _both(lambda v: f(v, reverse=reverse), x)
                for g, w in zip(got, want):
                    g, w = g.astype(np.float64), w.astype(np.float64)
                    np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
                    np.testing.assert_array_equal(np.isinf(g) * np.sign(g),
                                                  np.isinf(w) * np.sign(w))


# --- the path these tests exercise ------------------------------------------

_TAPE_DRIVER = r"""
import jax, jax.numpy as jnp, numpy as np
from jax import lax
x = np.array([1.0, np.nan, 0.0, 2.0], np.float32)
with jax.default_device(jax.devices("metal")[0]):
    for f in (lax.cummax, lambda v: lax.cummax(v, reverse=True),
              lax.cummin, lambda v: lax.cummin(v, reverse=True)):
        print("RESULT", np.asarray(jax.jit(f)(x)).tolist(), flush=True)
"""


def test_cumulative_minmax_takes_the_scan_peephole():
    """The values above test MLX's scan only if lax.cummax/cummin lower to
    the cumulative peephole (attrs [0, kind, axis, reverse, fold]; kind in
    ReduceKind's numbering, 2 = max, 3 = min; fold 0 = the init is the
    identity) and not to the windowed or generic reduce_window arms."""
    env = dict(os.environ, METALJAX_DUMP_TAPE="1")
    proc = subprocess.run([sys.executable, "-c", _TAPE_DRIVER], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    text = proc.stdout + proc.stderr
    attrs = re.findall(r"\[tape\] stablehlo\.reduce_window \S* -> \S* "
                       r"\[([0-9,]*)\]", text)
    assert attrs == ["0,2,0,0,0", "0,2,0,1,0", "0,3,0,0,0", "0,3,0,1,0"], \
        text[-3000:]
    results = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
    assert len(results) == 4
    assert results[0].endswith("[1.0, nan, nan, nan]"), results
    assert results[2].endswith("[1.0, nan, nan, nan]"), results
    assert results[1].endswith("[nan, nan, 2.0, 2.0]"), results
    assert results[3].endswith("[nan, nan, 0.0, 2.0]"), results


# --- the strided scan grid ----------------------------------------------------

_GRID_DRIVER = r"""
import numpy as np, jax, jax.numpy as jnp
met = jax.devices("metal")[0]
rng = np.random.default_rng(0)
wrong = 0
for rep in range(4):
    for dt in (np.complex64, np.float32):
        for shape in ((5, 40, 37), (7, 40, 37), (3, 6, 5, 7)):
            x = rng.integers(-20, 20, shape).astype(dt)
            if dt == np.complex64:
                x = x + 1j * rng.integers(-20, 20, shape).astype(dt)
            xd = jax.device_put(x, met)
            canaries = [jax.device_put(np.full((1024,), i, np.int32), met)
                        for i in range(16)]
            with jax.default_device(met):
                g = np.asarray(jax.jit(
                    lambda v: (jnp.cumsum(v, axis=1), v * 2))(xd)[0])
            wrong += int(not np.array_equal(g, np.cumsum(x, axis=1)))
            wrong += sum(int(not np.all(np.asarray(c) == i))
                         for i, c in enumerate(canaries))
print("WRONG", wrong, flush=True)
"""


def test_strided_scan_grid_rows():
    """Integer-valued cumsums over the middle axis of shapes whose strided
    scan grid had too many rows.  Run in a fresh process: on the unfixed
    MLX the over-long grid writes past the output into whatever the
    allocator placed after it, so the damage depends on the process's
    allocation history; this exact sequence reproduces it on the 0.11.9
    release binary
    (~/.cache/metaljax-bench/logs/jax0120/cumnan/round3/jax_grid_probe2.log)."""
    proc = subprocess.run([sys.executable, "-c", _GRID_DRIVER],
                          env=dict(os.environ), capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("WRONG")]
    assert line == ["WRONG 0"], proc.stdout[-2000:]


# --- broadcast inputs ---------------------------------------------------------

_BCAST_DRIVER = r"""
import numpy as np, jax, jax.numpy as jnp
from jax import lax
met = jax.devices("metal")[0]
mk = jax.jit(lambda v, k: v * 3 + k)
base = jax.device_put(np.arange(4, dtype=np.int32), met)
exp = np.arange(4, dtype=np.int32) * 3
cases = [((4,), (64, 4), (1,), 1), ((4,), (256, 4), (1,), 1),
         ((4,), (4, 512), (0,), 0), ((2, 2), (2, 256, 2), (0, 2), 0),
         ((3, 4), (3, 64, 4), (0, 2), 0)]
total = 0
for name, fn, npfn in (("cumsum", jnp.cumsum, np.cumsum),
                       ("cummax", lambda v, axis: lax.cummax(v, axis=axis),
                        np.maximum.accumulate)):
    for src, bs, bdims, ax in cases:
        f = jax.jit(lambda v: fn(lax.broadcast_in_dim(v, bs, bdims), axis=ax))
        x = np.arange(int(np.prod(src)), dtype=np.float32).reshape(src) - 3.0
        ref = npfn(np.asarray(lax.broadcast_in_dim(x, bs, bdims)), axis=ax)
        xd = jax.device_put(x, met)
        with jax.default_device(met):
            np.asarray(f(xd))
        for rep in range(2):
            # Program outputs as canaries, every other one freed, so the
            # scan's (small) output reuses a hole between two live ones.
            with jax.default_device(met):
                arrs = [mk(base, np.int32(i)) for i in range(1024)]
            np.asarray(arrs[-1])
            for a in arrs[0::2]:
                a.delete()
            with jax.default_device(met):
                g = np.asarray(f(xd))
            ok = np.array_equal(g, ref)
            bad = sum(int(not np.array_equal(np.asarray(arrs[i]), exp + i))
                      for i in range(1, 1024, 2))
            total += bad + (0 if ok else 1)
            print(f"CASE {name} {src}->{bs} axis={ax} rep={rep}: "
                  f"{'ok' if ok else 'WRONG'} canaries_bad={bad}", flush=True)
            del arrs
print("TOTAL_BAD", total, flush=True)
"""


def test_broadcast_scan_rows():
    """cumsum / cummax of a broadcast_in_dim, contiguous and strided kernels.
    The broadcast reaches MLX's scan as a stride-0 view (asserted from the
    tape: the reduce_window's input IS the broadcast_in_dim's result), whose
    data and whose scan output hold only the non-broadcast elements.  The
    round-3 grid fix counted rows in the logical shape and wrote past the
    output into neighbouring live arrays (60 corrupted canaries on the r3
    binary: ~/.cache/metaljax-bench/logs/jax0120/cumnan-review3-regr/
    jax_bcast3-frozen-j012-cumnan-r3-5f981785.log); the release binary's
    grid skipped stride-0 dimensions and was right here."""
    env = dict(os.environ, METALJAX_DUMP_TAPE="1")
    proc = subprocess.run([sys.executable, "-c", _BCAST_DRIVER], env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    text = proc.stdout + proc.stderr
    bcast_out = set(re.findall(
        r"\[tape\] stablehlo\.broadcast_in_dim \d+ -> (\d+) ", text))
    # [0, kind, axis, reverse, fold]: kind 0 = cumsum, 2 = cummax
    scans = re.findall(r"\[tape\] stablehlo\.reduce_window (\d+),\d+ -> \d+ "
                       r"\[0,([02]),(\d),0,0\]", text)
    assert len(scans) == 10, text[-3000:]
    assert all(i in bcast_out for i, _, _ in scans), text[-3000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("CASE")]
    assert len(lines) == 20, proc.stdout[-2000:]
    assert "TOTAL_BAD 0" in proc.stdout.splitlines(), "\n".join(
        ln for ln in lines if not ln.endswith("ok canaries_bad=0"))


# --- which NaN propagates -------------------------------------------------------

def _first_nan_bits(x, op, reverse):
    """Inclusive scan along the last axis: from the first NaN on (in scan
    order) the output is THAT NaN's bit pattern, before it the running
    max/min."""
    ut = {4: np.uint32, 2: np.uint16}[x.dtype.itemsize]
    x = np.flip(x, -1) if reverse else x
    n = x.shape[-1]
    nan = np.isnan(x.astype(np.float32))
    first = np.minimum.accumulate(np.where(nan, np.arange(n), n), axis=-1)
    npop = np.maximum if op == "cummax" else np.minimum
    init = -np.inf if op == "cummax" else np.inf
    vals = npop.accumulate(np.where(nan, init, x.astype(np.float32)),
                           axis=-1).astype(x.dtype)
    pick = np.take_along_axis(x.view(ut), np.minimum(first, n - 1), -1)
    out = np.where(first < n, pick, vals.view(ut))
    return np.flip(out, -1) if reverse else out


def _payload_inputs(dtype):
    """Distinct NaN payloads (both signs) in the same thread, simdgroup,
    block and in different 4096-element blocks; and in the strided kernel."""
    ut = {np.float32: np.uint32, np.float16: np.uint16}[dtype]
    nb = {np.float32: (0x7FC00001, 0xFFC00001),
          np.float16: (0x7E01, 0xFE01)}[dtype]
    rng = np.random.default_rng(7)
    pos = [100, 101, 130, 1000, 4095, 4096, 4200, 4203, 9000, 13000, 19998,
           19999] + rng.choice(20000, 40, replace=False).tolist()
    x = rng.uniform(-10, 10, 20000).astype(dtype)
    for k, p in enumerate(pos):
        x.view(ut)[p] = nb[k % 2] + k
    x2 = rng.uniform(-10, 10, (300, 70)).astype(dtype)
    for k, (r, c) in enumerate([(10, 5), (100, 5), (250, 5), (40, 33),
                                (41, 33), (299, 69), (0, 69), (150, 0)]):
        x2.view(ut)[r, c] = nb[k % 2] + 100 + k
    return x, x2


@pytest.mark.parametrize("dtype", [np.float32, np.float16],
                         ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("op", ["cummax", "cummin"])
@pytest.mark.parametrize("reverse", [False, True])
def test_cumulative_minmax_first_nan_payloads(dtype, op, reverse):
    """Pins the fold order of the patched scan: each output carries the
    FIRST NaN in scan order.  NaN positions and the other values also match
    XLA:CPU; WHICH NaN does not always (see the xfails below)."""
    x, x2 = _payload_inputs(dtype)
    fn = getattr(lax, op)
    for v, axis in ((x, 0), (x2, 0)):
        got, want = _both(lambda a: fn(a, axis=axis, reverse=reverse), v)
        g, w = got[0], want[0]
        np.testing.assert_array_equal(np.isnan(g.astype(np.float32)),
                                      np.isnan(w.astype(np.float32)))
        m = ~np.isnan(w.astype(np.float32))
        np.testing.assert_array_equal(g[m], w[m])
        ref = _first_nan_bits(np.moveaxis(v, axis, -1), op, reverse)
        np.testing.assert_array_equal(np.moveaxis(_bits(g), axis, -1), ref)


def _multi_payload(n):
    """cumnan-review3-sem/cpu_multi.py's input."""
    x = np.random.default_rng(0).standard_normal(n).astype(np.float32)
    for p, b in zip((1, n // 2, n - 1), (0x7FC00001, 0x7FC00003, 0xFFC00005)):
        x.view(np.uint32)[p] = b
    return x


_VS_CPU_PINS = {
    # reverse window [1, nan1, 2, nan3, 3, -nan5]: XLA:CPU keeps the NaN
    # nearest each output (lowest index), Metal the first in reverse scan
    # order (cumnan-review3-sem/jax_rev-frozen-*.out)
    "reverse-two-payloads": (
        np.array([0x3F800000, 0x7FC00001, 0x40000000, 0x7FC00003,
                  0x40400000, 0xFFC00005], np.uint32).view(np.float32), True),
    # forward, n=5000: XLA:CPU's tiling lets the chunk-local NaN 0x7fc00003
    # beat the prefix NaN 0x7fc00001 at 2500..2575 (cumnan-review3-sem/
    # cpu_multi.out)
    "forward-payloads-n5000": (_multi_payload(5000), False),
    # a signaling NaN: XLA:CPU quiets it (0x7fc00123), Metal passes 0x7f800123
    # through (cumnan-review3-sem/snan.out)
    "signaling-nan": (
        np.array([1.0, 0.0, 2.0, 3.0], np.float32).copy(), False),
}
_VS_CPU_PINS["signaling-nan"][0].view(np.uint32)[1] = 0x7F800123


@pytest.mark.xfail(strict=True, reason="which NaN bits a multi-NaN window "
                   "or a signaling NaN yields differs from XLA:CPU (NaN sign "
                   "and payload follow the GPU: recorded decision)")
@pytest.mark.parametrize("case", sorted(_VS_CPU_PINS))
@pytest.mark.parametrize("op", ["cummax", "cummin"])
def test_cumulative_minmax_nan_bits_vs_xla_cpu(case, op):
    x, reverse = _VS_CPU_PINS[case]
    fn = getattr(lax, op)
    got, want = _both(lambda v: fn(v, reverse=reverse), x)
    _assert_select_equal(got, want)


def _seq_ties(x, op, reverse):
    """Sequential scan in which a tie keeps the LATER element (scan order)."""
    xs = x[::-1] if reverse else x
    out = np.empty_like(xs)
    run = xs[0]
    for i, v in enumerate(xs):
        if (v >= run) if op == "cummax" else (v <= run):
            run = v
        out[i] = run
    return out[::-1] if reverse else out


@pytest.mark.parametrize("zeros", [(0.0, -0.0), (-0.0, 0.0)],
                         ids=["+0,-0", "-0,+0"])
@pytest.mark.parametrize("op", ["cummax", "cummin"])
@pytest.mark.parametrize("reverse", [False, True])
def test_cumulative_minmax_signed_zero_ties(zeros, op, reverse):
    """A +-0 tie in two different 4096-element blocks: Metal keeps the later
    tied element in scan order, whatever the block structure (the patched
    fold order; the unpatched scan's answer depended on where the zeros
    fell).  XLA:CPU orders -0 < +0 instead -- the zero sign of max / min gets
    no fix (a recorded decision) -- so only the values, not the zero signs,
    are compared with it."""
    n = 8192
    fill = -1.0 if op == "cummax" else 1.0
    x = np.full(n, fill, np.float32)
    x[0], x[4096] = zeros
    if reverse:
        x = x[::-1].copy()
    fn = getattr(lax, op)
    got, want = _both(lambda v: fn(v, reverse=reverse), x)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(_bits(got[0]),
                                  _bits(_seq_ties(x, op, reverse)))
