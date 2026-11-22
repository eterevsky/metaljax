"""A bitcast VIEW at a byte offset its result type cannot be addressed at,
Metal against the CPU backend, bit for bit.

`lax.bitcast_convert_type` of a byte (or 16-bit) slice that starts at an
offset not a multiple of the result's itemsize --
`bitcast_convert_type(t[1:n+1].reshape(-1, 4), jnp.uint32)`, on-device parsing
of packed byte blocks (quantized-weight loaders, record tables) -- lowers to
`mx::view` of a slice (runtime/ops_shape.cc kBitcastConvert).  MLX's
`View::eval_gpu` (and `eval_cpu`) SHARED the slice's buffer whenever it was
row-contiguous, so the result held a byte offset of, say, 1 for a uint32.
A host read (pointer + offset) was right; every Metal kernel was not: they
bind the buffer at the array's byte offset and address it as the result
type, which reads the aligned-down address -- the +1, +2 and +3 uint32 views
all read the +0 words (an 8-byte type at +4 happens to read right on this
GPU; Metal requires the offset to be aligned to the type).  So every device
consumer misread it: a later program, `jit(identity)`, a duplicated output,
`device_put(may_alias=False)`, and the view's own program wherever the view
is also evaluated as an array -- elementwise kernels, reductions, matmul,
mx::compile'd graphs, the msl_scan kernels.  XLA:CPU has no such state.

Fixed in the vendored MLX fork (notes/patches/09-view-misaligned-offset.patch,
the remainder over ml-explore/mlx#4585, which fixed the GPU half in v0.32.4): a view
shares its input's buffer only when the input's byte offset is a multiple of
the result's itemsize, and otherwise copies the input to a fresh buffer first
-- on the GPU stream and on the CPU stream (a view made on the CPU stream is
read in place by GPU kernels too).

Producers covered here: a static slice + widening bitcast (uint8 -> every
16/32-bit type, uint16 -> the 32-bit types), small and > 8 MB; 64-bit
results through a raw StableHLO module (jax with x64 off cannot ask for one);
a dynamic_slice the plugin's loop-position specialization (P49, on by
default) folds into a static slice VIEW at the loop position; 16-bit FLOAT
sources (float16/bfloat16 -> 32-bit) holding every bit pattern, sliced
straight off the parameter and read by the consumers that move bits without
arithmetic (the fix's copy must keep NaN payloads, signaling NaNs, -0 and
denormals).  Controls: every aligned offset; a dynamic_slice at a runtime
offset (MLX copies it into a fresh buffer, so it is aligned by construction);
an rng_bit_generator state that is a slice at 4 bytes (the plugin views it as
uint64).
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
from jax._src.lib import xla_client as xc


_UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_JUINT = {2: jnp.uint16, 4: jnp.uint32}

SMALL = 64            # elements of the result type
LARGE = 5 << 20       # 10 MB of a 16-bit type, 20 MB of a 32-bit one


def _dev(backend):
    return jax.devices(backend)[0]


def _bits(a):
    a = np.ascontiguousarray(np.asarray(a))
    return a.view(_UINT[a.dtype.itemsize])


def _known(dt, n):
    """n values of `dt` that every consumer below handles exactly: small
    integers for the floats (an identity matmul and a sum are exact), random
    bits for the integers."""
    d = jnp.dtype(dt)
    if d.kind == "f" or d == jnp.bfloat16:
        return ((np.arange(n) % 64) - 32).astype(d)
    rng = np.random.default_rng(n + d.itemsize)
    return rng.integers(0, 2 ** (8 * d.itemsize) - 1, size=n,
                        dtype=np.uint64).astype(d)


def _source(values, off_bytes, src_dt):
    """A `src_dt` array whose bytes at [off_bytes, off_bytes + nbytes) are
    `values`' bytes, with junk around them."""
    b = np.frombuffer(values.tobytes(), np.uint8)
    junk = (np.arange(off_bytes + 16) * 37 + 11).astype(np.uint8)
    s = np.concatenate([junk[:off_bytes], b, junk[off_bytes:]])
    w = np.dtype(src_dt).itemsize
    return s[: len(s) // w * w].view(src_dt).copy()


# (source dtype, result dtype): every width jax's bitcast can widen to from
# bytes or 16-bit words with x64 off.
_TARGETS = [
    ("uint8", "uint16"), ("uint8", "int16"), ("uint8", "float16"),
    ("uint8", "bfloat16"), ("uint8", "uint32"), ("uint8", "int32"),
    ("uint8", "float32"), ("uint16", "uint32"), ("uint16", "int32"),
    ("uint16", "float32"),
]


def _cases():
    for src, dst in _TARGETS:
        r = jnp.dtype(dst).itemsize // np.dtype(src).itemsize
        for off in range(r + 1):              # in SOURCE elements
            ob = off * np.dtype(src).itemsize
            kind = "aligned" if ob % jnp.dtype(dst).itemsize == 0 else "MIS"
            yield pytest.param(src, dst, off, id=f"{src}->{dst}@{ob}B-{kind}")


def _consumers(src_dt, dt, off, n):
    """name -> fn(x, z, o) of every way a program reads the view.  `x` is the
    source array, `z` a runtime zero of its dtype (so the slice is of a
    computed intermediate, not of a constant), `o` the view as one program's
    OUTPUT."""
    sw = np.dtype(src_dt).itemsize
    w = jnp.dtype(dt).itemsize
    r = w // sw
    uw = _JUINT[w]
    is_float = jnp.dtype(dt).kind == "f" or jnp.dtype(dt) == jnp.bfloat16

    def view(t, z):
        return lax.bitcast_convert_type(
            (t + z)[off:off + n * r].reshape(-1, r), dt)

    def ub(v):                                # same-width unsigned bits
        return lax.bitcast_convert_type(v, uw)

    rows = 8 if n < 4096 else 4096
    c = {
        "host": lambda x, z, o: o,
        "next: bits + 0": lambda x, z, o: jax.jit(lambda v: ub(v) + 0)(o),
        "next: bits >> 1": lambda x, z, o: jax.jit(lambda v: ub(v) >> 1)(o),
        "next: sum": lambda x, z, o: jax.jit(
            lambda v: jnp.sum(ub(v), dtype=uw))(o),
        "next: identity": lambda x, z, o: jax.jit(lambda v: v)(o),
        "next: (t, t)": lambda x, z, o: jax.jit(lambda v: (v, v))(o),
        "next: donated (t, t[1:])": lambda x, z, o: jax.jit(
            lambda v: (v, v[1:]), donate_argnums=0)(jax.jit(view)(x, z)),
        "device_put(may_alias=False)": lambda x, z, o: jax.device_put(
            o, may_alias=False),
        "same: (view, bits + 0)": lambda x, z, o: jax.jit(
            lambda t, z: (view(t, z), ub(view(t, z)) + 0))(x, z),
        "same: sum": lambda x, z, o: jax.jit(
            lambda t, z: jnp.sum(ub(view(t, z)), dtype=uw))(x, z),
        # a scan over the view: the msl_scan kernel path (asserted below)
        "next: scan": lambda x, z, o: jax.jit(lambda v: lax.scan(
            lambda acc, a: (acc + a, acc), jnp.zeros((rows,), uw),
            ub(v).reshape(-1, rows)))(o),
    }
    if is_float:
        eye = lambda: jnp.eye(8, dtype=dt)   # noqa: E731
        c["same: matmul"] = lambda x, z, o: jax.jit(
            lambda t, z: view(t, z).reshape(-1, 8) @ eye())(x, z)
        c["next: matmul"] = lambda x, z, o: jax.jit(
            lambda v: v.reshape(-1, 8) @ eye())(o)
    return view, c


def _run(backend, src_dt, dt, off, n):
    """Every consumer's outputs (as bits) on one backend."""
    d = _dev(backend)
    sw = np.dtype(src_dt).itemsize
    values = _known(dt, n)
    S = _source(values, off * sw, src_dt)
    view, consumers = _consumers(src_dt, dt, off, n)
    with jax.default_device(d):
        x = jax.device_put(S, d)
        z = jax.device_put(np.zeros((), src_dt), d)
        o = jax.jit(view)(x, z)
        out = {}
        for name, fn in consumers.items():
            out[name] = [_bits(a) for a in jax.tree.leaves(fn(x, z, o))]
    return values, out


def _compare(label, values, cpu, metal):
    """Every consumer's Metal bits against CPU's; one failure lists them all."""
    # the CPU reference reads the bytes it was given
    np.testing.assert_array_equal(cpu["host"][0], _bits(values))
    wrong = []
    for name, want in cpu.items():
        got = metal[name]
        if len(got) != len(want) or any(
                g.shape != w_.shape or not np.array_equal(g, w_)
                for g, w_ in zip(got, want)):
            bad = sum(int(np.sum(g != w_)) for g, w_ in zip(got, want)
                      if g.shape == w_.shape)
            wrong.append(f"{name} ({bad} elements)")
    assert not wrong, f"{label}: " + ", ".join(wrong)


def _check(src_dt, dt, off, n):
    values, cpu = _run("cpu", src_dt, dt, off, n)
    _, metal = _run("metal", src_dt, dt, off, n)
    _compare(f"{src_dt}->{dt} at +{off} elements", values, cpu, metal)


@pytest.mark.parametrize("src_dt,dt,off", list(_cases()))
def test_bitcast_view_small(src_dt, dt, off):
    _check(src_dt, dt, off, SMALL)


@pytest.mark.parametrize("src_dt,dt,off", list(_cases()))
def test_bitcast_view_large(src_dt, dt, off):
    _check(src_dt, dt, off, LARGE)


@pytest.mark.parametrize("off", range(9))
def test_only_a_misaligned_view_is_copied(off):
    """The fix copies a view ONLY when its offset is misaligned: an aligned
    bitcast of a slice still shares its source's storage, so the output's
    address is the source buffer's plus the slice offset (MLX's buffers are
    page-aligned at this size), while a misaligned one is a fresh, aligned
    buffer.  Metal only -- XLA:CPU has no views to keep -- and the values are
    held to CPU by the tests above.  (It reads the view through a program
    OUTPUT, which the plugin's output de-aliasing leaves sharing at dd7c167;
    a change there that copies such outputs changes the aligned branch.)"""
    n = 4096                                   # 16 KB: a whole-page buffer
    d = _dev("metal")
    S = _source(_known(jnp.uint32, n), off, np.uint8)
    with jax.default_device(d):
        o = jax.jit(lambda t, z: lax.bitcast_convert_type(
            (t + z)[off:off + 4 * n].reshape(-1, 4), jnp.uint32))(
            jax.device_put(S, d), jax.device_put(np.zeros((), np.uint8), d))
        p = o.unsafe_buffer_pointer()
    if off % 4 == 0:
        # +0 cannot tell sharing from a copy (a fresh buffer is 256-aligned
        # too); +4 and +8 are what prove that an aligned view is zero-copy.
        assert p % 256 == off, f"aligned view at +{off}: pointer {p:#x}"
    else:
        assert p % 256 == 0, f"misaligned view at +{off}: pointer {p:#x}"


# --- 16-bit float sources: every bit pattern ---------------------------------

# (source dtype, result dtype).  A misaligned slice of a 16-bit FLOAT source is
# copied by the half/bfloat copy kernels once the fix copies it; those must
# move bits, not values.
_FLOAT_TARGETS = [("float16", "float32"), ("bfloat16", "uint32"),
                  ("float16", "int32")]
_ALL16 = np.arange(1 << 16, dtype=np.uint16)  # NaN payloads, sNaN, -0, denormals


def _float_cases():
    for src, dst in _FLOAT_TARGETS:
        for off in range(3):                  # in source elements
            kind = "aligned" if off % 2 == 0 else "MIS"
            yield pytest.param(src, dst, off,
                               id=f"{src}->{dst}@{2 * off}B-{kind}")


def _run_bits(backend, src_dt, dt, off):
    """The bit-moving consumers of a widening bitcast of a 16-bit float source
    that holds every 16-bit pattern, as bits, on one backend.  The slice is
    taken straight off the jit PARAMETER: the `(t + z)` of the matrix above
    turns -0 into +0 and quiets NaNs (on both backends), so it cannot see a
    copy that does the same."""
    d = _dev(backend)
    n = _ALL16.size // 2                      # result elements
    values = _ALL16.view(np.dtype(dt))
    S = _source(values, 2 * off, jnp.dtype(src_dt))

    def view(t):
        return lax.bitcast_convert_type(t[off:off + 2 * n].reshape(-1, 2), dt)

    def ub(v):                                # the same bits as uint32
        return lax.bitcast_convert_type(v, jnp.uint32)

    consumers = {
        "host": lambda x, o: o,
        "next: identity": lambda x, o: jax.jit(lambda v: v)(o),
        "next: (t, t)": lambda x, o: jax.jit(lambda v: (v, v))(o),
        "next: bits + 0": lambda x, o: jax.jit(lambda v: ub(v) + 0)(o),
        "device_put(may_alias=False)": lambda x, o: jax.device_put(
            o, may_alias=False),
        "same: (view, bits + 0)": lambda x, o: jax.jit(
            lambda t: (view(t), ub(view(t)) + 0))(x),
    }
    with jax.default_device(d):
        x = jax.device_put(S, d)
        o = jax.jit(view)(x)
        out = {name: [_bits(a) for a in jax.tree.leaves(fn(x, o))]
               for name, fn in consumers.items()}
    return values, out


@pytest.mark.parametrize("src_dt,dt,off", list(_float_cases()))
def test_bitcast_view_float_source_bits(src_dt, dt, off):
    values, cpu = _run_bits("cpu", src_dt, dt, off)
    _, metal = _run_bits("metal", src_dt, dt, off)
    _compare(f"{src_dt}->{dt} at +{off} elements", values, cpu, metal)


# --- 64-bit results: a raw StableHLO module ----------------------------------

_HLO64 = """
func.func public @main(%arg0: tensor<80xui8>) -> (tensor<8x{ty}>, tensor<8x{ty}>, tensor<8x{ty}>) {{
  %0 = stablehlo.slice %arg0 [{off}:{end}] : (tensor<80xui8>) -> tensor<64xui8>
  %1 = stablehlo.reshape %0 : (tensor<64xui8>) -> tensor<8x8xui8>
  %2 = stablehlo.bitcast_convert %1 : (tensor<8x8xui8>) -> tensor<8x{ty}>
  %c0 = stablehlo.constant dense<0> : tensor<8x{ty}>
  %c1 = stablehlo.constant dense<1> : tensor<8x{ty}>
  %3 = stablehlo.add %2, %c0 : tensor<8x{ty}>
  %4 = stablehlo.shift_right_logical %2, %c1 : tensor<8x{ty}>
  return %2, %3, %4 : tensor<8x{ty}>, tensor<8x{ty}>, tensor<8x{ty}>
}}"""

_HLO64_NEXT = """
func.func public @main(%arg0: tensor<8x{ty}>) -> tensor<8x{ty}> {{
  %c0 = stablehlo.constant dense<0> : tensor<8x{ty}>
  %0 = stablehlo.add %arg0, %c0 : tensor<8x{ty}>
  return %0 : tensor<8x{ty}>
}}"""


def _hlo64(backend, ty, off, S):
    d = _dev(backend)
    exe = d.client.compile_and_load(
        _HLO64.format(ty=ty, off=off, end=off + 64), [d], xc.CompileOptions())
    outs = exe.execute([jax.device_put(S, d)])
    nxt = d.client.compile_and_load(
        _HLO64_NEXT.format(ty=ty), [d], xc.CompileOptions()).execute([outs[0]])
    return [_bits(o) for o in outs] + [_bits(nxt[0])]


@pytest.mark.parametrize("off", range(9))
@pytest.mark.parametrize("ty", ["ui64", "i64"])
def test_bitcast_view_64bit_stablehlo(ty, off):
    """uint8 -> ui64/si64 at every byte offset: the view itself, view + 0 and
    view >> 1 in its program, and view + 0 in the next.  (An 8-byte view at
    +4 reads right on this GPU even unfixed: its loads only need 4-byte
    alignment here.  Metal does not promise it, and the fix copies it too.)"""
    S = (np.arange(80) * 37 % 251).astype(np.uint8)
    want = _hlo64("cpu", ty, off, S)
    np.testing.assert_array_equal(want[0].reshape(-1),
                                  S[off:off + 64].view(np.uint64))
    got = _hlo64("metal", ty, off, S)
    for i, (g, w_) in enumerate(zip(got, want)):
        np.testing.assert_array_equal(g, w_, err_msg=f"output {i}")


# --- loop-position specialization (P49) --------------------------------------

def _rows_scan(backend, width, dt, trip=100):
    """A scan over uint8 rows of an ODD length L, each row's first bytes
    bitcast whole.  The plugin reads xs[j] with a dynamic_slice at the loop
    counter; with P49 (METALJAX_LOOP_SPECIALIZE, default on) that start folds
    on the host into a static slice VIEW at byte L*j, misaligned for most j.
    (Unfolded, MLX's DynamicSlice copies into a fresh buffer: aligned.)"""
    d = _dev(backend)
    r = jnp.dtype(dt).itemsize
    L = 64 * width + 1
    xs = [jax.device_put((np.arange(trip * L, dtype=np.uint64)
                          * (2654435761 + 97 * q) % 251).astype(np.uint8)
                         .reshape(trip, L), d) for q in range(4)]

    def f(a, b, c, e):
        def body(acc, rows):
            v = sum(lax.bitcast_convert_type(row[: 64 * r].reshape(64, r), dt)
                    for row in rows)
            return acc + v, v
        return lax.scan(body, jnp.zeros((64,), dt), (a, b, c, e))
    with jax.default_device(d):
        return [_bits(o) for o in jax.tree.leaves(jax.jit(f)(*xs))]


@pytest.mark.parametrize("width,dt", [(5, jnp.uint32), (3, jnp.uint16),
                                      (6, jnp.int32), (2, jnp.int16)])
def test_loop_position_view(width, dt):
    # integers only: random bytes read as floats are NaNs, whose sums' bits
    # are the separate NaN sign/payload question
    want = _rows_scan("cpu", width, dt)
    got = _rows_scan("metal", width, dt)
    for i, (g, w_) in enumerate(zip(got, want)):
        np.testing.assert_array_equal(g, w_, err_msg=f"output {i}")


# --- controls ----------------------------------------------------------------

@pytest.mark.parametrize("off", range(5))
def test_dynamic_slice_runtime_offset(off):
    """A dynamic_slice at a RUNTIME byte offset, then the bitcast: MLX's
    DynamicSlice copies the window into a fresh buffer, so the view is aligned
    whatever the offset (a control: right before the fix too)."""
    n = SMALL
    values = _known(jnp.uint32, n)
    S = _source(values, off, np.uint8)

    def f(t, i):
        return lax.bitcast_convert_type(
            lax.dynamic_slice(t, (i,), (4 * n,)).reshape(-1, 4), jnp.uint32)

    outs = {}
    for b in ("cpu", "metal"):
        d = _dev(b)
        with jax.default_device(d):
            o = jax.jit(f)(jax.device_put(S, d), jax.device_put(np.int32(off), d))
            outs[b] = [_bits(o), _bits(jax.jit(lambda v: v + 0)(o))]
    np.testing.assert_array_equal(outs["cpu"][0], _bits(values))
    for g, w_ in zip(outs["metal"], outs["cpu"]):
        np.testing.assert_array_equal(g, w_)


@pytest.mark.parametrize("algorithm", [lax.RandomAlgorithm.RNG_PHILOX,
                                       lax.RandomAlgorithm.RNG_THREE_FRY])
@pytest.mark.parametrize("off", range(3))
def test_rng_state_slice(off, algorithm):
    """rng_bit_generator on a uint32[4] state that is a slice at 4*off bytes:
    the plugin views it as uint64[2] (runtime/ops_rng.cc), at +4 bytes for
    off=1 -- tolerated by this GPU before the fix, a copy after it."""
    k = np.array([7, 11, 13, 17, 19, 23], np.uint32)
    outs = {}
    for b in ("cpu", "metal"):
        d = _dev(b)
        with jax.default_device(d):
            outs[b] = [_bits(o) for o in jax.jit(
                lambda k: lax.rng_bit_generator(k[off:off + 4], (64,),
                                                jnp.uint32,
                                                algorithm=algorithm))(
                jax.device_put(k, d))]
    for g, w_ in zip(outs["metal"], outs["cpu"]):
        np.testing.assert_array_equal(g, w_)


# --- the paths the cases above take -------------------------------------------

_PATHS_CHILD = r"""
import json, sys
import numpy as np, jax, jax.numpy as jnp
from jax import lax
sys.path.insert(0, ".")
import test_misaligned_view as T
which = sys.argv[1]
src, dt, off = "uint8", "uint32", 1
d = jax.devices("metal")[0]
view, consumers = T._consumers(src, dt, off, T.SMALL)
values = T._known(dt, T.SMALL)
S = T._source(values, off, np.uint8)
with jax.default_device(d):
    x = jax.device_put(S, d)
    z = jax.device_put(np.zeros((), np.uint8), d)
    o = jax.jit(view)(x, z)
    print("@@BEGIN", which, file=sys.stderr, flush=True)
    print("@@BEGIN", which, flush=True)
    if which == "loop":
        got = T._rows_scan("metal", 5, jnp.uint32)
    else:
        got = [T._bits(a) for a in jax.tree.leaves(consumers[which](x, z, o))]
print("@@RESULT", json.dumps([g.tolist() for g in got]), flush=True)
"""


def _narrate(which):
    """METALJAX_DEBUG narration (stdout + stderr) of one consumer of the
    uint8->uint32 +1 view, and the consumer's values."""
    env = dict(os.environ, METALJAX_DEBUG="1")
    r = subprocess.run([sys.executable, "-c", _PATHS_CHILD, which], env=env,
                       capture_output=True, text=True, timeout=300,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    out = r.stdout.split("@@BEGIN", 1)[1]
    err = r.stderr.split("@@BEGIN", 1)[1]
    res = json.loads(r.stdout.split("@@RESULT", 1)[1])
    return out + err, [np.asarray(v) for v in res]


@pytest.mark.parametrize("which,narration", [
    pytest.param("next: scan", r"msl_scan: compiled plan", id="msl_scan"),
    pytest.param("same: (view, bits + 0)", r"main: pure=1 .*compile=1",
                 id="compiled-main-pair"),
    pytest.param("same: sum", r"main: pure=1 .*compile=1",
                 id="compiled-main-sum"),
    pytest.param("loop", r"loop specialize: trip=100 K=\d+ variants=\d+ "
                 r"static starts=5/5", id="p49-loop"),
])
def test_misaligned_view_paths(which, narration):
    """The msl_scan kernel, a compiled (mx::compile) main and the P49
    specialized loop body really are what read the misaligned view in the
    cases above -- and read it right."""
    text, got = _narrate(which)
    assert re.search(narration, text), text[-3000:]
    if which == "loop":
        want = _rows_scan("cpu", 5, jnp.uint32)
    else:
        _, cpu = _run("cpu", "uint8", "uint32", 1, SMALL)
        want = cpu[which]
    for g, w_ in zip(got, want):
        np.testing.assert_array_equal(g.astype(w_.dtype), w_)
