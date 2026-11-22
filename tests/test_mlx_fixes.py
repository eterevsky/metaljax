"""MLX wrong-result bugs the vendored fork fixed on top of v0.32.0 -- upstream
fixes backported and the fork's own (0020, 0029, 0030) -- Metal against the
CPU backend.  The 0014-0032 numbers below are the v0.32.0 series; on the
v0.32.4 base (metaljax 0.12.0) several are in the tag and the rest are
renumbered: notes/patches/old-to-new.md maps them.

Each case below returned a silently wrong answer through plain jax.numpy
before the fix (on main's shipped MLX and on the vendored e387a21d tree):

* FFT above 2**20 (ml-explore/mlx#4013, 0014): the four-step plan's first
  factor outgrew the largest single-threadgroup FFT;
* FFT batches that do not fill the last threadgroup (#4740, 0017): the
  copy in and out of threadgroup memory was bounded by the full tile, so it
  read past the input and wrote past the output -- into another FFT's
  output in the same program;
* concatenate / pad outputs past 2**31 elements (#4758 / #4744, 0015 /
  0016): 32-bit indexing chosen from an operand's element count;
* rms_norm / layer_norm past 2**27 rows (#4717, 0019): one 32-thread
  threadgroup per row, a grid past 2**32 threads, truncated by Metal; the
  plugin's norm recognizers emit MLX's fused fast::rms_norm/layer_norm;
* column reductions past 2**29 output columns (#4437, 0018): 256 threads
  per 32 columns, a grid past 2**32 threads, truncated;
* irfft at Bluestein lengths of a half spectrum whose DC term is not real
  (0020, the fork's own; upstream main has the same code): the padded load
  kept the DC term's imaginary part, which numpy and XLA drop;
* sorts of several rows that each need 1024 or more merge blocks (#4807,
  0021): every row's block partitions were read at a row stride capped at
  1024 -- rows past 2,095,104 elements for 4-byte keys, past 1,047,552 for
  the plugin's u64 complex keys; and rows past a 2**32-element offset (the
  32-bit row offset of the single-block sort);
* sorts along a middle axis whose rows start past 2**32 elements (#4252,
  0028): the non-contiguous single-block sort (and the multi-block sort's
  input) took the row offset from a 32-bit unsigned elem_to_loc;
* sorts along axis 0 whose (size - 1) * stride passes 2**31 (0029, the
  fork's own; upstream main has the same code): jax emits these as a sort
  with dimension 0, and MLX indexed the sorted axis as an int product,
  reading and writing at wrapped negative offsets;
* reductions of a strided view whose span passes 2**31 elements while its
  own size does not (#4549, 0022): the 64-bit kernels were picked from the
  view's size, so rows past the 2**31 offset read the wrong data;
* gather / take_along_axis from such a view (#4724, 0023): the same, for
  the indexing kernels -- jnp.take, and jnp.sort / lax.top_k, whose values
  the plugin gathers from the (view) operand;
* convolutions with more than 32767 output channels, a filter wider than
  32768, or a winograd weight transform past 2**31 elements (#4672, 0024):
  16-bit tile bounds and loader counters, a 32-bit transform offset;
* complex64 division at large or small magnitudes (#4644, 0027): the
  textbook formula squared the divisor's components, so finite quotients
  came back inf/nan or 0 where XLA:CPU (Smith's algorithm) is finite;
* fused elementwise chains over a view whose span passes 2**32 elements
  while the output is small (0030, the fork's own): the strided compiled
  kernel chose its 32-bit index from the output size alone;
* complex64 power at |z| past ~1.84e19 or below ~1e-19 (#4345, 0031):
  the Metal kernel took log|z| from re**2 + im**2, which overflows or is
  flushed to zero, so z**0.5, jnp.power and lax.pow returned nan+nanj.
* complex64 power with a zero base and a zero exponent (the fork's own,
  26 on the v0.32.4 series; upstream main has the same code): 0**0 was 0
  where XLA:CPU gives 1, so `jnp.vander` of a complex vector with a zero,
  `z ** 0.0` and `jnp.power(z, 0.0)` were wrong.

Two fixes are undefined behaviour with no wrong value observed (#4772
layer_norm's fill loop wrote below a thread-private array, 0025; #4660 a
3-D convolution's zero pad scalar was not kept alive, 0026): their tests
here are regression guards of the paths and pass unfixed too.

The layout-flag fixes the fork backports with these (#4587/#4588/#4589)
are covered by test_view_layout.py.

The tests that need several GB of device memory skip, rather than fail,
when the plugin's memory governor refuses them (RESOURCE_EXHAUSTED on a
loaded machine): an OOM says nothing about the bug either way.
"""

import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax


def _dev(backend):
    return jax.devices(backend)[0]


def _phys_mem_gib():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        return 0


# Tests that hold a 2 GB (or larger) operand on both backends: skipped on
# small machines, where they would put the default suite under memory
# pressure.
needs_32gb = pytest.mark.skipif(_phys_mem_gib() < 32, reason="2 GB operands on both backends")


def _or_skip_oom(fn, *args):
    """fn(*args), skipping the test when the plugin's memory governor refuses
    it (RESOURCE_EXHAUSTED): inconclusive, neither a pass nor a detection."""
    try:
        return fn(*args)
    except jax.errors.JaxRuntimeError as e:
        if "RESOURCE_EXHAUSTED" in str(e):
            pytest.skip("device memory refused: " + str(e)[:300])
        raise


# --- FFT above 2**20 (ml-explore/mlx#4013, 0014-fft-four-step-large.patch) ---

def _rel_err(got, want):
    return float(np.max(np.abs(np.asarray(got).astype(np.complex128) - want))
                 / np.max(np.abs(want)))


@pytest.mark.parametrize("n", [1 << 21, 1 << 22, 3 << 20, 1 << 23, 1 << 24],
                         ids=["2e21", "2e22", "3x2e20", "2e23", "2e24"])
def test_fft_above_2_20(n):
    """MLX's four-step plan for a power of two n > 65536 fixed n2 = 1024, so
    n1 = n / 1024 passed the largest single-threadgroup FFT (4096) above 2**22:
    the 2**23 and 2**24 transforms came back as garbage (relative error
    ~1.6), and so did the Bluestein length 3 * 2**20 (padded to 2**23;
    relative error 1.0).  n1 = 2048/4096 (2**21, 2**22) asked for a
    threadgroup buffer no compiled kernel has and failed to load
    four_step_mem_8192/16384.  Not bit-exact by nature (a different FFT
    algorithm than XLA:CPU's): held to 1e-5 of the largest magnitude
    (measured ~1e-6 fixed)."""
    rng = np.random.default_rng(n)
    z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    want = np.asarray(jax.jit(jnp.fft.fft)(jax.device_put(z, _dev("cpu"))))
    got = np.asarray(jax.jit(jnp.fft.fft)(jax.device_put(z, _dev("metal"))))
    err = _rel_err(got, want)
    assert err < 1e-5, f"fft n={n}: relative error {err:.3g}"


@pytest.mark.parametrize("n", [1 << 25, 3 << 22, (1 << 24) + 1],
                         ids=["2e25", "3x2e22-bluestein", "2e24plus1-bluestein"])
def test_fft_past_the_four_step_plan_is_an_error(n):
    """More than the four-step plan can decompose (a power of two above
    2**24, or a Bluestein length whose padded size is): MLX now throws
    instead of running a kernel that returns the wrong answer (all three were
    silently wrong before: relative error 1.48 / 1.0 / 1.0), and the plugin
    reports it as an error -- never a silently wrong transform.  (XLA:CPU
    computes these; Metal does not -- a CPU-parity gap, not wrongness.)"""
    z = np.zeros(n, np.complex64)
    z[1] = 1
    try:
        got = np.asarray(jax.jit(jnp.fft.fft)(jax.device_put(z, _dev("metal"))))
    except Exception as e:      # noqa: BLE001 -- the error, not a wrong value
        assert "FFT" in str(e), str(e)[:300]
        return
    want = np.exp(-2j * np.pi * np.arange(n) / n)
    assert np.max(np.abs(got - want)) < 1e-4


# --- FFT batches that do not fill a threadgroup (#4740, 0017) -----------------

@pytest.mark.parametrize("op,shape", [("fft", (5, 17)), ("fft", (7, 17)), ("fft", (5, 41)),
                                      ("fft", (7, 41)), ("fft", (9, 41)), ("ifft", (5, 41))],
                         ids=lambda v: v if isinstance(v, str) else f"{v[0]}x{v[1]}")
def test_fft_partial_threadgroup(op, shape):
    """A batch of rows that does not fill the last threadgroup (5, 7 or 9
    rows of length 17 or 41, which take more than n slots per row): the copy
    into and out of threadgroup memory was bounded by the full tile, so it
    read past the input and wrote past the output, into whatever buffer the
    allocator placed behind it.  Upstream's test idea (a victim right behind
    the output), made deterministic through jax: device programs make
    'holes' of the output's size, each followed by a victim; the holes are
    freed, the FFT runs, and the run counts only if the FFT's output really
    took a hole's buffer and that hole's victim really starts right behind
    it (device pointers).  A first drain takes the cached buffers of that size earlier
    tests left behind, which the output would otherwise reuse.  Unfixed,
    every placed run overwrites the victim's first elements; fixed, none do
    -- the output itself is right either way."""
    rows, n = shape
    m = jax.devices("metal")[0]
    rng = np.random.default_rng(rows * 100 + n)
    x_np = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    want = getattr(np.fft, op)(x_np)
    nbytes, nv = x_np.nbytes, 4 * rows * n
    expected = (np.arange(nv, dtype=np.int32) * 7 + 1000).astype(np.int32)
    x = jax.device_put(x_np, m)
    s1, s0 = jax.device_put(np.complex64(1), m), jax.device_put(np.int32(0), m)
    mk_hole = jax.jit(lambda x, s: x * s)
    mk_victim = jax.jit(lambda s: lax.iota(jnp.int32, nv) * 7 + 1000 + s)
    f = jax.jit(getattr(jnp.fft, op))
    keep = [mk_hole(x, s1) for _ in range(2048)]     # everything stays alive
    placed, attempts, bad = 0, 0, []
    while placed < 8 and attempts < 2000:
        attempts += 1
        # take the holes the last attempt left unused (and any other cached
        # buffer of that size), then three (hole, victim) pairs: the program
        # may take a buffer of the output's size for an intermediate first
        keep += [mk_hole(x, s1) for _ in range(4)]
        pairs = [(mk_hole(x, s1), mk_victim(s0)) for _ in range(3)]
        ptrs = [(h.unsafe_buffer_pointer(), v.unsafe_buffer_pointer()) for h, v in pairs]
        for h, _ in pairs:
            h.delete()
        y = f(x)
        keep += [v for _, v in pairs] + [y]
        k = next((i for i, (hp, vp) in enumerate(ptrs)
                  if y.unsafe_buffer_pointer() == hp and 0 < vp - hp < nbytes + 4096), None)
        if k is None:
            continue          # not placed: the output is elsewhere, or no victim behind it
        v = pairs[k][1]
        hp, vp = ptrs[k]
        placed += 1
        err = _rel_err(np.asarray(y), want)
        if err > 1e-5:
            bad.append(f"run {placed}: output relative error {err:.3g}")
        nbad = int(np.sum(np.asarray(v) != expected))
        if nbad:
            bad.append(f"run {placed}: {nbad} of the victim's {nv} elements overwritten "
                       f"(victim {vp - hp} bytes past the output's start)")
    assert placed, f"no run placed a victim behind the FFT output in {attempts} attempts"
    assert not bad, "; ".join(bad[:6])


# --- irfft of a non-Hermitian half spectrum at Bluestein lengths (0020) -------

@pytest.mark.parametrize("n", [47, 59, 83, 94, 289])
def test_irfft_bluestein_non_real_dc(n):
    """irfft reads a half spectrum and, like numpy and XLA, ignores the
    imaginary parts of its DC term (and of the Nyquist term for even n).
    MLX's Bluestein IRFFT (lengths whose padded transform fits one
    threadgroup: 47, 59, 83, 94, 289, ...) dropped only the Nyquist one, so a
    random complex half spectrum came back 1-5% off; the half spectrum of a
    real signal (an rfft output) has a real DC term and was right."""
    rng = np.random.default_rng(n)
    m = n // 2 + 1
    z = (rng.standard_normal((3, m)) + 1j * rng.standard_normal((3, m))).astype(np.complex64)
    f = jax.jit(lambda z: jnp.fft.irfft(z, n=n))
    want = np.asarray(f(jax.device_put(z, _dev("cpu"))))
    got = np.asarray(f(jax.device_put(z, _dev("metal"))))
    err = float(np.max(np.abs(got - want)) / np.max(np.abs(want)))
    assert err < 1e-5, f"irfft n={n}: relative error {err:.3g}"


# --- sorts along axis 0 past (size - 1) * stride = 2**31 (0029) ---------------

_AXIS0_CHILD = r"""
import json, sys
import numpy as np, jax, jax.numpy as jnp
L, C = int(sys.argv[1]), int(sys.argv[2])
cols = np.array([0, 1, 2, C // 2, C - 2, C - 1], np.int32)
progs = {
    "sort": lambda r, c: jnp.take(jnp.sort(r[:, None] + c[None, :], axis=0),
                                  jnp.asarray(cols), axis=1),
    "argsort": lambda r, c: jnp.take(jnp.argsort(r[:, None] + c[None, :], axis=0, stable=True),
                                     jnp.asarray(cols), axis=1),
}
try:
    d = jax.devices("metal")[0]
    # x[i, j] = (7 i + 13 j + 3) mod 256, built on the device from two small
    # uint8 vectors (each column holds every residue L / 256 times)
    r = jax.device_put((np.arange(L) * 7 % 256).astype(np.uint8), d)
    c = jax.device_put(((np.arange(C) * 13 + 3) % 256).astype(np.uint8), d)
    out = {name: np.asarray(jax.jit(f)(r, c)).tolist() for name, f in progs.items()}
except Exception as e:  # noqa: BLE001 -- an OOM is inconclusive, anything else fails
    if "RESOURCE_EXHAUSTED" in str(e):
        print(json.dumps({"oom": str(e)[:300]})); sys.exit(3)
    raise
print(json.dumps(out))
"""


@pytest.mark.skipif(_phys_mem_gib() < 32, reason="needs ~14 GB on the device")
@pytest.mark.parametrize("C", [pytest.param(1_100_000, id="2048x1.1M"),
                               pytest.param(1_048_000, id="2048x1.048M-control")])
def test_sort_axis0_offsets_past_2_31(C):
    """jnp.sort / jnp.argsort(x, axis=0) of a contiguous (2048, C) uint8
    array: jax emits a sort with dimension 0, and MLX's sort kernels read
    and wrote the sorted axis at i * C, an int product -- past 2**31 for
    C = 1.1M, so the elements of rows i >= 1953 were read from (and the
    argsort written to) wrapped negative offsets, about 2 GB before the
    buffers (unfixed: ~2000 of 2048 elements of every sampled column wrong,
    the argsort not a permutation).  0029, the fork's own fix: upstream main
    has the same code.  Run in a child process: unfixed, the out-of-bounds
    writes land in whatever lies before the output buffer.  The operand
    (2 GB) is built on the device; six columns are checked against numpy."""
    L = 2048
    r = subprocess.run([sys.executable, "-c", _AXIS0_CHILD, str(L), str(C)],
                       capture_output=True, text=True, timeout=600, env=dict(os.environ),
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode == 3 or (r.returncode != 0 and "RESOURCE_EXHAUSTED" in r.stderr):
        pytest.skip("device memory refused: " + (r.stdout + r.stderr)[-300:])
    assert r.returncode == 0, (r.returncode, r.stdout[-1000:], r.stderr[-3000:])
    got = json.loads(r.stdout.strip().splitlines()[-1])
    cols = np.array([0, 1, 2, C // 2, C - 2, C - 1], np.uint32)
    i = np.arange(L, dtype=np.uint32)[:, None]
    x = ((i * 7 + cols[None, :] * 13 + 3) & 255).astype(np.uint8)
    for k, c in enumerate(cols):
        sorted_got = np.array(got["sort"], np.uint8)[:, k]
        idx_got = np.array(got["argsort"], np.int64)[:, k]
        np.testing.assert_array_equal(sorted_got, np.sort(x[:, k]), err_msg=f"sort column {c}")
        np.testing.assert_array_equal(idx_got, np.argsort(x[:, k], kind="stable"),
                                      err_msg=f"argsort column {c}")


# --- concatenate / pad outputs past 2**31 elements (#4758, #4744) ------------

ROWS = (1 << 27) + 1          # row 2**27 of a 16-wide uint8 output starts at 2**31


@needs_32gb
@pytest.mark.parametrize("form", ["concatenate", "pad"])
def test_output_past_2_31_elements(form):
    """concatenate and pad wrote each operand through a view of the output
    whose data_size was the operand's element count, not the span it covers,
    so the copy picked 32-bit indexing and the rows past 2**31 elements landed
    at wrong offsets (0015/0016 patches: the view is taken with slice(), which
    records the span).  A 2 GB uint8 output; only its last rows come back."""
    def f(p, q):
        u = jnp.broadcast_to(p, (ROWS, 3))
        if form == "concatenate":
            y = jnp.concatenate([u, jnp.broadcast_to(q, (ROWS, 13))], axis=1)
        else:
            y = jnp.pad(u, ((0, 0), (2, 11)), constant_values=7)
        return y[-3:], y[(1 << 26):(1 << 26) + 2]
    p = np.array([[1, 2, 3]], np.uint8)
    q = np.full((1, 13), 4, np.uint8)
    outs = {}
    for b in ("cpu", "metal"):
        d = _dev(b)
        outs[b] = _or_skip_oom(lambda: [np.asarray(v) for v in
                                        jax.jit(f)(jax.device_put(p, d), jax.device_put(q, d))])
    for w, g in zip(outs["cpu"], outs["metal"]):
        np.testing.assert_array_equal(g, w)


# --- rms_norm / layer_norm past 2**27 rows (#4717, 0019) -----------------------

NORM_ROWS = (1 << 27) + 4096       # x (NORM_ROWS, 4) float32: 2 GB
_NORM_W = np.arange(4, dtype=np.float32) / 4 + 0.5
_NORM_B = np.arange(4, dtype=np.float32) / 12 - 0.1


def _rms(x, w, b):
    v = jnp.mean(x * x, axis=-1, keepdims=True)
    return x * lax.rsqrt(v + 1e-6) * w


def _ln(x, w, b):
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.maximum(0.0, jnp.mean(x * x, axis=-1, keepdims=True) - mu * mu)
    return (x - mu) * lax.rsqrt(var + 1e-6) * w + b


_NORMS = {"rms": _rms, "layer": _ln}


def _norm_prog(kind, rows):
    def prog(p, w, b):
        # rows x 4 built on device from a small pattern (no 2 GB transfer)
        i = lax.broadcasted_iota(jnp.int32, (rows, 4), 0)
        j = lax.broadcasted_iota(jnp.int32, (rows, 4), 1)
        x = ((i * 7 + j * 13) % 29).astype(jnp.float32) / 5.0 - 2.0 + p
        y = _NORMS[kind](x, w, b)
        m = 1 << 26
        return y[-4:], y[m:m + 3], y[:3]
    return jax.jit(prog)


@needs_32gb
@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_norm_past_2_27_rows(kind):
    """One 32-thread threadgroup per row of 4: (2**27 + 4096) rows is a grid
    of 2**32 + 131072 threads, which Metal truncates silently -- only the
    first 4096 rows were normalized, the rest came back as x (relative error
    ~1.1 rms, ~1.4 layer norm).  test_norm_recognizer_matches shows these
    programs do reach fast::rms_norm / fast::layer_norm."""
    outs = {}
    for b in ("cpu", "metal"):
        d = _dev(b)
        args = [jax.device_put(v, d) for v in (np.float32(0.25), _NORM_W, _NORM_B)]
        outs[b] = _or_skip_oom(lambda: [np.asarray(o) for o in
                                        _norm_prog(kind, NORM_ROWS)(*args)])
    for i, (w, g) in enumerate(zip(outs["cpu"], outs["metal"])):
        np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-6, err_msg=f"output {i}")


_NORM_CHILD = r"""
import sys
import numpy as np, jax
sys.path.insert(0, ".")
import test_mlx_fixes as T
d = jax.devices("metal")[0]
print("@@BEGIN", file=sys.stderr, flush=True)
args = [jax.device_put(v, d) for v in (np.float32(0.25), T._NORM_W, T._NORM_B)]
[np.asarray(o) for o in T._norm_prog(sys.argv[1], (1 << 16) + 8)(*args)]
"""


@pytest.mark.parametrize("kind,narration", [("rms", r"norm: matched an rms norm"),
                                            ("layer", r"norm: matched a layer norm")])
def test_norm_recognizer_matches(kind, narration):
    """The programs of test_norm_past_2_27_rows (at a small row count) are
    rewritten into MLX's fused norm -- the kernel #4717 fixed."""
    env = dict(os.environ, METALJAX_DEBUG="1")
    r = subprocess.run([sys.executable, "-c", _NORM_CHILD, kind], env=env,
                       capture_output=True, text=True, timeout=300,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    assert re.search(narration, r.stderr.split("@@BEGIN", 1)[1]), r.stderr[-3000:]


# --- column reductions past 2**29 output columns (#4437, 0018) ----------------

COLS = (1 << 29) + 64              # x (32, COLS) uint8: 16 GB on the device


@pytest.mark.skipif(_phys_mem_gib() < 64, reason="needs a 16 GB device array")
def test_column_reduction_past_2_32_threads():
    """max over axis 0 of a (32, 2**29 + 64) uint8 array: the column
    reduction launches 256 threads per 32 output columns, a grid of
    2**32 + 512 threads that Metal truncated to 512 -- every column past the
    first 64 came back 0.  The reference for the sampled columns is computed
    on the host (the 16 GB operand never leaves the device)."""
    a_np = (np.arange(32, dtype=np.uint32) * 7 % 101).astype(np.uint8)

    def prog(p):
        a = (jnp.arange(32, dtype=jnp.uint32) * 7 % 101).astype(jnp.uint8)
        b = ((jnp.arange(COLS, dtype=jnp.uint32) * 13 + p) % 151).astype(jnp.uint8)
        m = jnp.max(a[:, None] + b[None, :], axis=0)
        return m[:64], m[COLS // 2:COLS // 2 + 64], m[-64:]

    got = _or_skip_oom(lambda: [np.asarray(o) for o in
                                jax.jit(prog)(jax.device_put(np.uint32(3), _dev("metal")))])
    for k, start in enumerate((0, COLS // 2, COLS - 64)):
        cols = np.arange(start, start + 64, dtype=np.uint64)
        b_np = (((cols * 13 + 3) % (1 << 32)) % 151).astype(np.uint8)   # uint32 wraps
        want = (a_np[:, None] + b_np[None, :]).max(axis=0)   # uint8 wraps, as on device
        np.testing.assert_array_equal(got[k], want, err_msg=f"columns {start}..{start + 63}")


# --- multi-row sorts past 1024 merge blocks (#4807, 0021) ---------------------

def _cpu_metal(f, *args):
    outs = {}
    for b in ("cpu", "metal"):
        d = _dev(b)
        outs[b] = [np.asarray(v) for v in jax.tree.leaves(
            jax.jit(f)(*[jax.device_put(a, d) for a in args]))]
    return outs["cpu"], outs["metal"]


def _assert_bits_equal(cpu, metal, label):
    for i, (w, g) in enumerate(zip(cpu, metal)):
        assert g.shape == w.shape and g.dtype == w.dtype, (label, i, g.shape, w.shape)
        gb = np.ascontiguousarray(g).view(np.uint8)
        wb = np.ascontiguousarray(w).view(np.uint8)
        nbad = int(np.sum(np.any((gb != wb).reshape(g.size, -1), axis=1))) if g.size else 0
        assert nbad == 0, f"{label} output {i}: {nbad} of {g.size} elements differ"


_SORT_FORMS = {
    "sort": lambda x: jnp.sort(x, axis=-1),
    "argsort": lambda x: jnp.argsort(x, axis=-1, stable=True),
    "top_k": lambda x: lax.top_k(x, 8),
    "lexsort": lambda x: jnp.lexsort((x, jnp.floor(x * 4)), axis=-1),
}


def _sort_data(shape, dt, seed):
    rng = np.random.default_rng(seed)
    if np.dtype(dt) == np.complex64:
        # few distinct real parts: the imaginary key decides most comparisons
        return (np.round(rng.standard_normal(shape), 1)
                + 1j * rng.standard_normal(shape)).astype(np.complex64)
    return rng.standard_normal(shape).astype(dt)


@pytest.mark.parametrize("form", list(_SORT_FORMS))
@pytest.mark.parametrize("shape", [
    pytest.param((2, (1 << 21) + 8), id="2x2e21plus8"),     # 1025 blocks per row
    pytest.param((3, 2_200_000), id="3x2.2M"),
    pytest.param((2, 1 << 20), id="2x2e20-control"),         # 512 blocks
    pytest.param((1, 1 << 22), id="1x2e22-control"),         # one row
])
def test_sort_rows_past_1024_blocks(form, shape):
    """The multi-block merge sort keeps n_blocks + 1 partition entries per
    row, but each row found its own at row * min(n_blocks + 1, 1024) -- the
    partition kernel's threadgroup width.  Rows of 1024 or more blocks of
    2048 (4-byte keys: past 2,095,104 elements) read another row's
    partitions: about half of every row but the first came back wrong
    (unfixed: 2,097,160 of 4,194,320 for (2, 2**21 + 8)).  jnp.sort,
    argsort, top_k and lexsort all reach it: the plugin's only sort is
    mx::argsort of a contiguous key.  Bit for bit against XLA:CPU."""
    x = _sort_data(shape, np.float32, shape[1])
    cpu, metal = _cpu_metal(_SORT_FORMS[form], x)
    _assert_bits_equal(cpu, metal, f"{form} {shape}")


@pytest.mark.parametrize("shape", [
    pytest.param((2, 1_100_000), id="2x1.1M"),               # 1075 blocks of 1024
    pytest.param((2, 1_000_000), id="2x1.0M-control"),       # 977 blocks
])
def test_complex_sort_rows_past_1024_blocks(shape):
    """A complex64 sort runs on a 64-bit key (total-order real part, then
    imaginary part), whose merge blocks hold 1024 elements: the threshold is
    1,047,552 elements per row."""
    z = _sort_data(shape, np.complex64, 7)
    cpu, metal = _cpu_metal(lambda z: jnp.sort(z, axis=-1), z)
    _assert_bits_equal(cpu, metal, f"complex sort {shape}")


def test_sort_axis0_tall():
    """jnp.sort(axis=0) of a (2**22, 2) array: jax emits a sort with
    dimension 0 and MLX sorts that axis in place (stride 2), each of the two
    columns one partition 'row' of 2**22 elements (2048 blocks each).  (The
    strided sorted axis has its own overflow, past (size - 1) * stride =
    2**31: test_sort_axis0_offsets_past_2_31.)"""
    x = _sort_data((1 << 22, 2), np.float32, 3)
    cpu, metal = _cpu_metal(lambda x: (jnp.sort(x, axis=0), jnp.argsort(x, axis=0)), x)
    _assert_bits_equal(cpu, metal, "sort axis 0")


@pytest.mark.skipif(_phys_mem_gib() < 64, reason="needs ~24 GB on the device")
def test_sort_row_offsets_past_2_32():
    """Rows of at most 2048 elements are sorted one threadgroup per row, at
    the row offset tid.y * row_stride -- a 32-bit product unfixed, so in a
    (2**21 + 1, 2048) uint8 sort the last row (offset 2**32) read row 0
    and came back wrong.  The operand is built on the device from two small
    uint8 vectors (4 GB; the argsort indices take 16 GB) and four rows are
    checked against numpy."""
    R, C = (1 << 21) + 1, 2048
    rows = np.array([0, 1, (1 << 21) - 1, 1 << 21], np.int32)
    ri = np.arange(R, dtype=np.uint32)
    r_np = ((ri * 7 + (ri >> 8)) & 255).astype(np.uint8)
    c_np = ((np.arange(C, dtype=np.uint32) * 13 + 3) & 255).astype(np.uint8)

    def prog(r, c):
        x = r[:, None] + c[None, :]       # (7 i + (i >> 8) + 13 j + 3) mod 256
        return jnp.take(jnp.sort(x, axis=-1), jnp.asarray(rows), axis=0)

    m = _dev("metal")
    got = _or_skip_oom(lambda: np.asarray(
        jax.jit(prog)(jax.device_put(r_np, m), jax.device_put(c_np, m))))
    i = rows.astype(np.uint32)[:, None]
    j = np.arange(C, dtype=np.uint32)[None, :]
    want = np.sort(((i * 7 + j * 13 + (i >> 8) + 3) & 255).astype(np.uint8), axis=-1)
    for k, r in enumerate(rows):
        np.testing.assert_array_equal(got[k], want[k], err_msg=f"row {r}")


@pytest.mark.skipif(_phys_mem_gib() < 64, reason="needs ~26 GB on the device")
def test_sort_middle_axis_row_offsets_past_2_32():
    """jnp.sort(x, axis=1) of a contiguous (2**20 + 16, 256, 16) uint8 array:
    the sorted axis has stride 16, so MLX sorts it with the non-contiguous
    single-block kernel, which took each row's offset from elem_to_loc on a
    32-bit unsigned index (#4252, 0028; 0021's 64-bit row offsets do not
    cover it).  Rows (a, :, c) start at a * 4096 + c: from a = 2**20 they
    are past 2**32 and read row a - 2**20's data (unfixed: rows 2**20,
    2**20 + 1 and the last wrong).  Row (a, :, c) holds k(a, c) zeros, then
    255s, so its sorted form is known; the operand is built on the device
    (4 GB; the argsort indices take 16 GB)."""
    A, B, C = (1 << 20) + 16, 256, 16
    a_ = np.arange(A, dtype=np.int64)[:, None, None]
    c_ = np.arange(C, dtype=np.int64)[None, None, :]
    k = ((a_ * 7 + c_ * 3) % 251).astype(np.int32)              # (A, 1, 16)
    bb = np.arange(B, dtype=np.int32)[None, :, None]            # (1, 256, 1)
    rows = np.array([0, 1, 15, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, A - 1], np.int32)

    def prog(k, bb):
        x = jnp.where(bb < k, jnp.uint8(0), jnp.uint8(255))     # (A, 256, 16)
        return jnp.take(jnp.sort(x, axis=1), jnp.asarray(rows), axis=0)

    m = _dev("metal")
    got = _or_skip_oom(lambda: np.asarray(jax.jit(prog)(jax.device_put(k, m),
                                                        jax.device_put(bb, m))))
    for i, r in enumerate(rows):
        kk = (int(r) * 7 + np.arange(C) * 3) % 251
        want = (np.arange(B)[:, None] >= kk[None, :]).astype(np.uint8) * 255
        np.testing.assert_array_equal(got[i], want, err_msg=f"row {r}")


# --- strided views whose span passes 2**31 elements (#4549 0022, #4724 0023) ---

_VR, _VC, _VLO = (1 << 16) + 64, 1 << 15, 64   # x[:, 64:] spans 2**31 + 2**21, holds < 2**31


@pytest.fixture(scope="module")
def big_rows():
    """(2**16 + 64, 2**15) uint8, 2.1 GB: row r holds r % 251, plus 1 in the
    columns divisible by 3 -- so a row read from the wrong place shows."""
    x = np.empty((_VR, _VC), np.uint8)
    col = (np.arange(_VC) % 3 == 0).astype(np.uint8)
    for r0 in range(0, _VR, 4096):
        r = np.arange(r0, min(_VR, r0 + 4096))
        x[r0:r0 + r.size] = ((r % 251).astype(np.uint8)[:, None] + col[None, :])
    return x, _or_skip_oom(jax.device_put, x, _dev("metal"))


@needs_32gb
@pytest.mark.parametrize("width", [pytest.param(8, id="w8"), pytest.param(64, id="w64"),
                                   pytest.param(4096, id="w4096-control")])
def test_reduce_of_a_view_past_2_31(big_rows, width):
    """x[:, 64:64+w] is a view whose span reaches past 2**31 elements while
    its size does not: MLX picked the reductions' 64-bit kernels from the
    view's size alone, so the small-row kernel (rows up to 64 here) read the
    rows past the 2**31 offset -- rows 65536 on -- from the wrong place
    (unfixed: those 64 rows' max and min wrong).  Longer rows (4096) take a
    kernel that was right unfixed: the control, with a column reduction and
    a full sum of the same view."""
    x, xd = big_rows
    sl = slice(_VLO, _VLO + width)
    f = jax.jit(lambda a: (jnp.max(a[:, sl], axis=1), jnp.min(a[:, sl], axis=1),
                           jnp.sum(a[:, sl], axis=1, dtype=jnp.uint32),
                           jnp.max(a[:, sl], axis=0), jnp.sum(a[:, sl], dtype=jnp.uint32)))
    got = _or_skip_oom(lambda: [np.asarray(v) for v in f(xd)])
    v = x[:, sl]
    want = [v.max(axis=1), v.min(axis=1), v.sum(axis=1, dtype=np.uint32), v.max(axis=0),
            np.uint32(v.sum(dtype=np.uint64) % (1 << 32))]
    for name, g, w in zip(("row max", "row min", "row sum", "column max", "sum"), got, want):
        bad = np.nonzero(np.atleast_1d(g != w))[0]
        assert bad.size == 0, f"{name}: {bad.size} wrong, first at {bad[0]}"


@needs_32gb
def test_gather_from_a_view_past_2_31(big_rows):
    """The indexing kernels picked 64-bit offsets from the source's size too:
    jnp.take of rows past the 2**31 offset from the view read the wrong rows,
    and so did jnp.sort / lax.top_k of the view, whose values the plugin
    gathers (take_along_axis) from the operand itself.  argsort, which
    gathers nothing from the view, is the control."""
    x, xd = big_rows
    ids = np.array([0, 1, 65535, 65536, 65537, _VR - 1], np.int32)
    f = jax.jit(lambda a, i: (jnp.take(a[:, _VLO:], i, axis=0),
                              jnp.sort(a[:, _VLO:_VLO + 8], axis=1),
                              lax.top_k(a[:, _VLO:_VLO + 8], 3)[0],
                              jnp.argsort(a[:, _VLO:_VLO + 8], axis=1, stable=True)))
    got = _or_skip_oom(lambda: [np.asarray(v) for v in f(xd, jax.device_put(ids, _dev("metal")))])
    w8 = x[:, _VLO:_VLO + 8]
    want = [x[ids, _VLO:], np.sort(w8, axis=1), -np.sort(-w8.astype(np.int16), axis=1)[:, :3],
            np.argsort(w8, axis=1, kind="stable")]
    for name, g, w in zip(("take", "sort", "top_k", "argsort"), got, want):
        bad = np.nonzero(np.any((g != w).reshape(g.shape[0], -1), axis=1))[0]
        assert bad.size == 0, f"{name}: {bad.size} rows wrong, first {bad[0]}"


# --- fused chains over a view whose span passes 2**32 (0030) -----------------

@needs_32gb
@pytest.mark.parametrize("R", [pytest.param(131136, id="131136x32768"),
                               pytest.param(131008, id="131008x32768-control")])
@pytest.mark.parametrize("form", ["u8", "f32"])
def test_fused_chain_over_a_view_past_2_32(R, form):
    """A fused elementwise chain over the column slice x[:, 4:12] of a
    (R, 32768) uint8 array: for R = 131136 the slice spans 2**32 + 2**21
    elements while the output holds 1M, and MLX's strided compiled kernel
    chose its 32-bit index from the output size alone -- the 64 rows past
    offset 2**32 read wrapped addresses (unfixed: all 64 wrong).  R = 131008
    spans less than 2**32: the control.  0030, the fork's own fix: upstream
    main has the same code.  The operand (4 GB) is built on the device;
    exact arithmetic, so the reference is numpy's."""
    C = 32768
    m = _dev("metal")
    # x[i, j] = i % 251 + 13 j % 256 (uint8, wrapping), built on the device from
    # two small vectors
    r_np = (np.arange(R) % 251).astype(np.uint8)
    c_np = (np.arange(C) * 13 % 256).astype(np.uint8)
    make = jax.jit(lambda r, c: r[:, None] + c[None, :])
    if form == "u8":
        f = jax.jit(lambda a: (a[:, 4:12] * jnp.uint8(3) + jnp.uint8(1)) ^ jnp.uint8(5))
    else:
        f = jax.jit(lambda a: a[:, 4:12].astype(jnp.float32) * 0.5 + 3.0)
    got = _or_skip_oom(lambda: np.asarray(f(make(jax.device_put(r_np, m),
                                                 jax.device_put(c_np, m)))))
    v = r_np[:, None] + c_np[None, 4:12]
    want = (v * np.uint8(3) + np.uint8(1)) ^ np.uint8(5) if form == "u8" \
        else v.astype(np.float32) * np.float32(0.5) + np.float32(3.0)
    bad = np.nonzero(np.any(got != want, axis=1))[0]
    assert bad.size == 0, f"{bad.size} rows wrong, first {bad[0]} (offset {bad[0] * C})"


# --- convolutions past 16-bit tile bounds / 32-bit offsets (#4672, 0024) ------

def _conv2d(x, w, **kw):
    return lax.conv_general_dilated(
        x, w, kw.get("strides", (1, 1)), kw.get("padding", "SAME"),
        rhs_dilation=kw.get("rhs_dil", (1, 1)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"))


def _int_data(shape, lo, hi, seed):
    return np.random.default_rng(seed).integers(lo, hi + 1, size=shape).astype(np.float32)


@pytest.mark.parametrize("O,hw,kw", [
    pytest.param(33000, 32, {}, id="O33000"),
    pytest.param(33000, 40, {"strides": (2, 2)}, id="O33000-stride2"),
    pytest.param(32800, 32, {"rhs_dil": (2, 2)}, id="O32800-dilated"),
    pytest.param(32767, 32, {}, id="O32767-control"),
])
def test_conv_more_than_32767_output_channels(O, hw, kw):
    """The general implicit-GEMM convolution (here 8 input channels) bounded
    its output tile with `short diff = N - offset_n`: past 32767 output
    channels the first tiles' bound overflowed and their channels were never
    written (O=33000: channels 0-249 of every pixel).  Integer-valued f32
    data, so the result is exact: bit for bit against XLA:CPU."""
    x = _int_data((1, hw, hw, 8), -2, 2, O)
    w = _int_data((3, 3, 8, O), -1, 1, O + 1)
    cpu, metal = _cpu_metal(lambda a, k: _conv2d(a, k, **kw), x, w)
    _assert_bits_equal(cpu, metal, f"conv O={O}")


@pytest.mark.parametrize("KW", [pytest.param(33000, id="W33000"),
                                pytest.param(32767, id="W32767-control")])
def test_conv_filter_wider_than_32768(KW):
    """The input loaders counted filter positions in a 16-bit short: a filter
    wider than 32768 taps (a long 1-D FIR as a 1 x KW 2-D conv) wrapped the
    counter and read the wrong input columns -- 1611 of 1616 outputs wrong
    at KW=33000."""
    x = _int_data((1, 1, KW + 100, 16), -2, 2, KW)
    w = _int_data((1, KW, 16, 16), -1, 1, KW + 1)
    cpu, metal = _cpu_metal(lambda a, k: _conv2d(a, k, padding="VALID"), x, w)
    _assert_bits_equal(cpu, metal, f"conv filter width {KW}")


@needs_32gb
@pytest.mark.parametrize("C", [pytest.param(5856, id="C5856"),
                               pytest.param(2048, id="C2048-control")])
def test_winograd_weight_transform_past_2_31(C):
    """The winograd 3x3 convolution writes its transformed weights at
    ohw * C * O + ko, an int: past 2**31 (C = O = 5856 gives 63*C*O =
    1.01 * 2**31) the high tiles landed at wrong offsets and every output
    channel came back wrong (relative error ~15).  The reference is XLA:CPU
    on 32 output channels (the first and last 16); winograd rounds
    differently from a direct convolution, so the bound is 1e-3 relative."""
    x = _int_data((1, 64, 64, C), -2, 2, C)
    w = _int_data((3, 3, C, C), -1, 1, C + 1)
    got = _or_skip_oom(lambda: np.asarray(jax.jit(_conv2d)(jax.device_put(x, _dev("metal")),
                                                           jax.device_put(w, _dev("metal")))))
    sel = np.r_[0:16, C - 16:C]
    want = np.asarray(jax.jit(_conv2d)(jax.device_put(x, _dev("cpu")),
                                       jax.device_put(np.ascontiguousarray(w[..., sel]), _dev("cpu"))))
    err = float(np.abs(got[..., sel] - want).max() / np.abs(want).max())
    assert err < 1e-3, f"winograd C=O={C}: relative error {err:.3g}"


# --- undefined behaviour, no wrong value observed: regression guards ---------

@pytest.mark.parametrize("d", [1, 3, 100, 129, 1000, 4097])
def test_layer_norm_short_rows(d):
    """#4772 (0025): MLX's layer_norm kernel filled its 8-wide register
    array from n = axis_size - lid * 8, negative for the threads past the
    row's end, so its fill loop wrote below the array (undefined behaviour;
    no wrong value seen, unfixed or fixed).  The plugin's layer-norm
    recognizer reaches that kernel; short rows against XLA:CPU."""
    rng = np.random.default_rng(d)
    x = rng.standard_normal((64, d)).astype(np.float32)
    w = rng.standard_normal(d).astype(np.float32)
    b = rng.standard_normal(d).astype(np.float32)
    cpu, metal = _cpu_metal(_ln, x, w, b)
    np.testing.assert_allclose(metal[0], cpu[0], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("c", [3, 5, 20])
def test_conv3d_unaligned_channels(c):
    """#4660 (0026): a 3-D convolution whose input channels are not a
    multiple of 16 is padded to one, with a zero scalar that MLX did not keep
    alive until the pad ran (undefined behaviour; no wrong value seen).
    Integer-valued data: bit for bit against XLA:CPU."""
    x = _int_data((2, 6, 7, 8, c), -2, 2, c)
    w = _int_data((3, 3, 3, c, 8), -1, 1, c + 1)
    f = lambda a, k: lax.conv_general_dilated(  # noqa: E731
        a, k, (1, 1, 1), "SAME", dimension_numbers=("NDHWC", "DHWIO", "NDHWC"))
    cpu, metal = _cpu_metal(f, x, w)
    _assert_bits_equal(cpu, metal, f"conv3d C={c}")


# --- complex64 division at large/small magnitudes (#4644, 0027) --------------

_CMAGS = [1e-38, 1e-30, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30, 3e38]
_CPHASE = [1 + 1j, 1 - 0.5j, 0.25 + 1j, 1 + 0j, 0 + 1j, -1 + 1e-3j]


def test_complex_divide_extreme_magnitudes():
    """MLX divided complex64 numbers by the textbook formula, which squares
    the divisor's components: |b| past ~1.8e19 overflowed the denominator to
    inf and |b| below ~1e-19 underflowed it to 0, so finite quotients came
    back as 0, inf or nan (846 of these 2916 pairs non-finite, and 324 of
    2916 reciprocals).  Fixed with Smith's algorithm, as numpy and XLA:CPU
    do: every pair XLA:CPU computes as finite is finite, and the normal-range
    results agree to 1e-6."""
    v = np.array([m * p for m in _CMAGS for p in _CPHASE], np.complex64)
    a, b = np.repeat(v, v.size), np.tile(v, v.size)
    cpu, metal = _cpu_metal(lambda a, b: (a / b, 1 / b, jnp.reciprocal(b)), a, b)
    for name, w, g in zip(("a / b", "1 / b", "reciprocal"), cpu, metal):
        wf = np.isfinite(w.real) & np.isfinite(w.imag)
        gf = np.isfinite(g.real) & np.isfinite(g.imag)
        assert np.array_equal(wf, gf), f"{name}: {int(np.sum(wf & ~gf))} finite on CPU, not on Metal"
        normal = wf & (np.abs(w) > 1e-30) & (np.abs(w) < 1e30)
        rel = np.abs(g[normal] - w[normal]) / np.abs(w[normal])
        assert rel.max() < 1e-6, f"{name}: relative error {rel.max():.3g}"


def test_complex_divide_ordinary_values():
    """Moderate magnitudes (the control): right before the fix too."""
    rng = np.random.default_rng(17)
    a = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64)
    b = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64)
    cpu, metal = _cpu_metal(lambda a, b: a / b, a, b)
    np.testing.assert_allclose(metal[0], cpu[0], rtol=2e-6, atol=0)


# --- complex64 power at large/small magnitudes (#4345, 0031) -----------------

_PMAGS = [3e20, 2e19, 1.9e19, 1e19, 1.0, 2e-19, 1.1e-19, 1e-19, 1e-25]
_PPHASE = [0.3, -2.0, 1.5, 3.1, -0.7]
_POWER_FORMS = {
    "z**0.5": lambda z: z ** 0.5,
    "power(z, 1/3)": lambda z: jnp.power(z, 1 / 3),
    "z**-0.5": lambda z: z ** -0.5,
    "lax.pow(z, 0.25+0.5j)": lambda z: lax.pow(z, jnp.complex64(0.25 + 0.5j)),
    "power(z, w)": lambda z: jnp.power(
        z, jnp.full(z.shape, 0.5 - 0.25j, jnp.complex64)),
    "fused (z*2)**0.5*3": lambda z: (z * 2) ** 0.5 * 3,
}


@pytest.mark.parametrize("form", list(_POWER_FORMS))
def test_complex_power_extreme_magnitudes(form):
    """stablehlo.power on complex64 lowers to mx::power, whose Metal kernel
    took log|z| as 0.5 * log(re**2 + im**2): the sum overflows to inf past
    |z| ~ 1.84e19 and is flushed to zero below ~1e-19, so z**0.5,
    jnp.power(z, 1/3), lax.pow(z, w) ... came back nan+nanj where XLA:CPU
    is finite (and a few percent off just above the flush; inside a fused
    kernel from |z| = 1e19, since z * 2 crosses).  Fixed with hypot
    (ml-explore/mlx#4345): every result XLA:CPU computes as finite is
    finite and agrees to 1e-5."""
    z = np.array([m * np.exp(1j * p) for m in _PMAGS for p in _PPHASE],
                 np.complex64)
    (w,), (g,) = _cpu_metal(_POWER_FORMS[form], z)
    wf = np.isfinite(w.real) & np.isfinite(w.imag)
    gf = np.isfinite(g.real) & np.isfinite(g.imag)
    bad = wf & ~gf
    assert not bad.any(), (
        f"{form}: {int(bad.sum())} of {int(wf.sum())} finite on CPU, not on "
        f"Metal, e.g. z={z[bad][0]!r}: cpu={w[bad][0]!r} metal={g[bad][0]!r}")
    rel = np.abs(g[wf] - w[wf]) / np.abs(w[wf])
    i = int(np.argmax(rel))
    assert rel[i] < 1e-5, (f"{form}: relative error {rel[i]:.3g} at "
                           f"z={z[wf][i]!r}: cpu={w[wf][i]!r} metal={g[wf][i]!r}")


def test_complex_power_ordinary_values():
    """Moderate magnitudes (the control): right before the fix too."""
    rng = np.random.default_rng(23)
    a = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64)
    b = (0.5 * rng.standard_normal(4096) + 0.5j * rng.standard_normal(4096)).astype(np.complex64)
    (w,), (g,) = _cpu_metal(lambda a, b: a ** b, a, b)
    rel = np.abs(g - w) / np.abs(w)
    assert rel.max() < 1e-5, rel.max()


# --- complex64 power with a zero base and a zero exponent (fork, 26) ---------

_ZERO_BASE = np.array([0j, 1 + 1j, -2 + 0.5j, 0j, 0.5 - 3j], np.complex64)
_ZERO_EXP_FORMS = {
    "vander(z, 4)": lambda z: jnp.vander(z, 4),
    "vander(z, 4, increasing)": lambda z: jnp.vander(z, 4, increasing=True),
    "z[:, None] ** arange(4)": lambda z: z[:, None] ** jnp.arange(4),
    "power(z, 0.0)": lambda z: jnp.power(z, 0.0),
    "z ** 0.0": lambda z: z ** 0.0,
    "lax.pow(z, 0j)": lambda z: lax.pow(z, jnp.complex64(0)),
    "power(z, zeros)": lambda z: jnp.power(z, jnp.zeros(z.shape, jnp.complex64)),
}


@pytest.mark.parametrize("form", list(_ZERO_EXP_FORMS))
def test_complex_power_zero_base_zero_exponent(form):
    """MLX's complex Power kernel answered every non-NaN exponent of a zero
    base with 0, so 0**0 was 0 where XLA:CPU (and numpy, C99 cpow) give 1:
    `jnp.vander` of a complex vector holding a zero lost its constant column
    ([0, 0, 0, 0] for [0, 0, 0, 1]), and `z ** 0.0` / `jnp.power(z, 0.0)`
    gave 0.  Fixed in the fork (notes/patches/26-complex-power-zero-base):
    inside the zero-base branch, a zero exponent is {1, 0}.  The poles
    (0 ** -1, 0 ** -0.5, 0 ** 1j) keep MLX's answer -- the complex pole
    class documented as intentional -- and are not asserted here."""
    (w,), (g,) = _cpu_metal(_ZERO_EXP_FORMS[form], _ZERO_BASE)
    assert g.shape == w.shape and g.dtype == w.dtype
    zero_rows = _ZERO_BASE == 0
    if form.startswith("vander") or form.startswith("z[:"):
        # a zero base's row: bit-exact (1 where the exponent is 0, else 0)
        np.testing.assert_array_equal(g[zero_rows], w[zero_rows])
        np.testing.assert_allclose(g[~zero_rows], w[~zero_rows], rtol=1e-5)
    else:
        np.testing.assert_array_equal(g, w)
