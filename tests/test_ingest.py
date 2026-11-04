"""Host ingest copies BYTES: every host view `device_put` can be handed must
arrive bit for bit, whatever its strides.

`MetalClient::BufferFromHostBuffer` stages a host array through
`StridedGather` (plugin-native/metal/metal_client.cc), which copies in RUNS:
the dense innermost suffix of the view is one block, so a dense array is one
memcpy, a row slice a memcpy per row, and only a view whose innermost dim is
itself strided goes element by element.  Each of those arms is a different
loop, so each gets the same question here, for every dtype family the wire
carries: does what the DEVICE holds equal what jax-CPU holds, bit for bit,
and does the host round trip give the view's own bytes back?

Bits, never values: NaN payloads and signs, signaling NaNs, -0, infinities
and subnormals are where a copy that went through a float register, or a
gather that read the wrong element of a symmetric pattern, would still
compare "equal".  The device side is read by a bitcast on the device (a
view, no arithmetic), the host side by viewing the returned array as
unsigned integers.

`test_ingest_copy_shape_is_the_one_taken` pins which arm each view takes,
from the plugin's METALJAX_DEBUG narration, so the fast paths cannot stop
being TAKEN without a test noticing.
"""

import os
import re
import subprocess
import sys

import ml_dtypes
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _metal():
    return jax.devices("metal")[0]


def _cpu():
    return jax.devices("cpu")[0]


# --- the dtypes, each with its unsigned bit view and its special patterns ---

def _u(dt):
    return {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[
        np.dtype(dt).itemsize]


# Bit patterns every float family must carry unchanged: quiet NaNs with
# payloads, a negative NaN, signaling NaNs (both signs), -0, +-inf, the
# smallest and largest subnormal, the largest finite.
_F32 = [0x7FC00001, 0xFFC00000, 0x7FA00000, 0x7F800001, 0xFF800001,
        0x80000000, 0x7F800000, 0xFF800000, 0x00000001, 0x807FFFFF,
        0x7F7FFFFF, 0x3F800000]
_F16 = [0x7E01, 0xFE00, 0x7D00, 0x7C01, 0xFC01, 0x8000, 0x7C00, 0xFC00,
        0x0001, 0x83FF, 0x7BFF, 0x3C00]
_BF16 = [0x7FC1, 0xFFC0, 0x7FA0, 0x7F81, 0xFF81, 0x8000, 0x7F80, 0xFF80,
         0x0001, 0x807F, 0x7F7F, 0x3F80]

DTYPES = {
    "float32": (np.float32, _F32),
    "float16": (np.float16, _F16),
    "bfloat16": (ml_dtypes.bfloat16, _BF16),
    "int8": (np.int8, [0x80, 0x7F, 0xFF, 0x00]),
    "uint8": (np.uint8, [0x80, 0x7F, 0xFF, 0x00]),
    "int32": (np.int32, [0x80000000, 0x7FFFFFFF, 0xFFFFFFFF, 0]),
    # x64 is off: jax narrows an int64 host array to int32 BEFORE the
    # transfer, on both backends -- what reaches the wire is int32.
    "int64": (np.int64, None),
    "bool": (np.bool_, None),
    # complex64: the float patterns in both halves (real lane, imag lane).
    "complex64": (np.complex64, None),
    # Emulated grids: their NaN, -0 and (f8) signaling-NaN codes planted,
    # and a sample of the rest (`_base`).
    "float8_e4m3fn": (ml_dtypes.float8_e4m3fn, None),
    "int4": (ml_dtypes.int4, None),
}

# The other emulated grids.  The gather is the same one-byte gather for all of
# them (int8 above walks every view), so what these add is the DECODE into the
# device's wider storage and the encode back -- on the views that take each
# copy shape, the format's special codes and a sample of the rest.
_EMULATED = {
    "float8_e4m3fnuz": ml_dtypes.float8_e4m3fnuz,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "float8_e5m2fnuz": ml_dtypes.float8_e5m2fnuz,
    "float8_e4m3b11fnuz": ml_dtypes.float8_e4m3b11fnuz,
    "float8_e4m3": ml_dtypes.float8_e4m3,
    "float8_e3m4": ml_dtypes.float8_e3m4,
    "float8_e8m0fnu": ml_dtypes.float8_e8m0fnu,
    "float4_e2m1fn": ml_dtypes.float4_e2m1fn,
    "float6_e2m3fn": ml_dtypes.float6_e2m3fn,
    "float6_e3m2fn": ml_dtypes.float6_e3m2fn,
    "uint4": ml_dtypes.uint4,
    "int2": ml_dtypes.int2,
    "uint2": ml_dtypes.uint2,
}
for _n, _dt in _EMULATED.items():
    DTYPES[_n] = (_dt, None)
_EMULATED_VIEWS = ("c_contiguous", "row_slice", "transposed", "rank0")

# The SIGNALING NaN codes of the IEEE-like f8 grids (exponent all ones, the
# mantissa's top bit clear, the rest not all zero).  The ingest decode used
# to go through llvm::APFloat to f32, which QUIETS them (e5m2 0x7D came back
# 0x7F); narrowfloat's decode tables (metal_dtypes.cc) carry every code by
# its bits.  `_base` plants them in the view cases above, and
# `test_ingest_f8_signaling_nan_codes` pins them on their own.
_SNAN = {
    "float8_e5m2": [0x7D, 0xFD],
    "float8_e4m3": [0x79, 0x7A, 0x7B, 0xF9, 0xFA, 0xFB],
    "float8_e3m4": list(range(0x71, 0x78)) + list(range(0xF1, 0xF8)),
}


def _code_bits(name):
    """How many low bits of the byte a sub-byte grid uses (8 for f8)."""
    if name.startswith("float8"):
        return 8
    if name.startswith("float6"):
        return 6
    return 4 if name in ("float4_e2m1fn", "int4", "uint4") else 2


def _base(name, shape, seed=0):
    """A C-contiguous host array of `shape`: random bits with every special
    pattern of the dtype planted at the front (so each view below sees some
    of them)."""
    dt, specials = DTYPES[name]
    n = int(np.prod(shape))
    rng = np.random.default_rng(seed)
    if name == "bool":
        flat = rng.integers(0, 2, n).astype(np.bool_)
    elif name == "complex64":
        lanes = rng.integers(0, 1 << 32, 2 * n, dtype=np.uint64).astype(
            np.uint32)
        k = min(len(_F32), n)
        lanes[0:2 * k:2] = _F32[:k]                 # real lanes
        lanes[1:2 * k:2] = _F32[::-1][:k]           # imag lanes
        flat = lanes.view(np.complex64)
    elif name == "float8_e4m3fn":
        flat = (np.arange(n) % 256).astype(np.uint8)[
            rng.permutation(n)].view(dt)
        flat[:4] = np.array([0x7F, 0xFF, 0x80, 0x00], np.uint8).view(dt)
    elif name == "int4":
        # ml_dtypes keeps an int4 in the low nibble of its byte; every code.
        flat = (np.arange(n) % 16).astype(np.uint8)[rng.permutation(n)].view(dt)
    elif name in _EMULATED:
        # Codes 0, 1, 2, ... of the grid (in the low bits of its byte, as
        # ml_dtypes keeps a sub-byte type), shuffled -- every code of the 2-
        # and 4-bit grids, a sample of the 6- and 8-bit ones at (6, 8);
        # test_narrow_bitcast.py sweeps all 256 f8 codes dense.  The top
        # code, the sign-bit code and the signaling NaNs (`_SNAN`) are
        # planted in the EVEN rows, which every view here but rank0 reads.
        width = _code_bits(name)
        codes = (np.arange(n) % (1 << width)).astype(np.uint8)[
            rng.permutation(n)]
        planted = [(1 << width) - 1, 1 << (width - 1)] + _SNAN.get(name, [])
        index = np.arange(n).reshape(shape)
        slots = (index[::2] if index.ndim else index).reshape(-1)
        k = min(len(planted), len(slots))
        codes[slots[:k]] = planted[:k]
        flat = codes.view(dt)
    elif name == "int64":
        # Inside int32's range, so the narrowing is exact on both backends.
        flat = rng.integers(-(1 << 31), 1 << 31, n).astype(np.int64)
        flat[:4] = [-(1 << 31), (1 << 31) - 1, -1, 0]
    else:
        u = _u(dt)
        width = 8 * np.dtype(u).itemsize
        flat = rng.integers(0, 1 << width, n, dtype=np.uint64).astype(u)
        k = min(len(specials), n)
        flat[:k] = np.array(specials[:k], dtype=np.uint64).astype(u)
        flat = flat.view(dt)
    return flat.reshape(shape)


# --- the views: one per arm of the gather, and the strides that test it ----

def _record_field(a):
    """`a`'s values as a field of a PACKED record array: an item-size-
    mismatched (and, for 2-byte and wider items, misaligned) stride."""
    rec = np.zeros(a.shape, np.dtype([("pad", np.uint8), ("v", a.dtype)],
                                     align=False))
    rec["v"] = a
    return rec["v"]


def _unit_dims(a):
    """`a` with size-1 dims around and between its own, whose strides are
    absurd: a size-1 dim is never stepped, so its stride must not matter."""
    item = a.dtype.itemsize
    r, c = a.shape
    return np.lib.stride_tricks.as_strided(
        a, shape=(1, r, 1, c, 1),
        strides=(-987654321 * item, a.strides[0], 12345 * item, a.strides[1],
                 -3 * item))


VIEWS = {
    "c_contiguous": lambda a: a,
    "f_contiguous": lambda a: np.asfortranarray(a),
    "transposed": lambda a: a.T,
    "row_slice": lambda a: a[::2],
    "row_block": lambda a: a[1:4],
    "column_range": lambda a: a[:, 2:7],
    "column_step": lambda a: a[:, ::2],
    "flipped_rows": lambda a: a[::-1],
    "flipped_columns": lambda a: a[:, ::-1],
    "flipped_both": lambda a: a[::-1, ::-1],
    "unit_dims": _unit_dims,
    "broadcast_rows": lambda a: np.broadcast_to(a[2], (5,) + a.shape[1:]),
    "broadcast_columns": lambda a: np.broadcast_to(a[:, 3:4], a.shape),
    "rank0": lambda a: a[2, 3, ...],
    "rank1_step": lambda a: a.reshape(-1)[1::3],
    "rank1_negative": lambda a: a.reshape(-1)[::-2],
    "inner_block_3d": lambda a: a.reshape(2, 3, 8)[:, 1:, :],
    "record_field": _record_field,
}


def _host_bits(a):
    """The bytes of `a` in logical (C) order, as unsigned integers."""
    a = np.ascontiguousarray(a)
    if a.dtype == np.complex64:
        return a.view(np.uint32)
    if a.dtype == np.bool_:
        return a.view(np.uint8)
    return a.view(_u(a.dtype))


def _device_bits(x):
    """What the device holds, read by a bitcast ON the device (no
    arithmetic): one unsigned integer per element (two for complex).

    The emulated float grids are the exception: the plugin keeps their
    VALUE in a wider dtype and declines a bitcast of it, so the device side
    is read through an exact widening to f32 -- every code but the NaNs maps
    to a distinct f32 there.  The NaN lanes are compared as NaN-ness only:
    the device's f8 -> f32 convert drops a NaN's sign (code 0xFF reads
    0x7FC00000 where CPU reads 0xFFC00000; logs/jax0120/ingest/dev/
    f8probe-76cb273b.log), an arithmetic-path matter, not the transfer's.
    The host round trip below still checks those codes bit for bit.  The
    sub-byte integers widen to int8/uint8, which is exact."""
    dt = x.dtype
    if dt == jnp.complex64:
        return (lax.bitcast_convert_type(jnp.real(x), jnp.uint32),
                lax.bitcast_convert_type(jnp.imag(x), jnp.uint32))
    if dt == jnp.bool_:
        return x.astype(jnp.uint8)
    if dt == ml_dtypes.int4:
        return lax.bitcast_convert_type(x, ml_dtypes.uint4).astype(jnp.uint8)
    if dt in (ml_dtypes.int2,):
        return x.astype(jnp.int8)
    if dt in (ml_dtypes.uint4, ml_dtypes.uint2):
        return x.astype(jnp.uint8)
    if dt == ml_dtypes.float8_e4m3fn or np.dtype(dt).name in _EMULATED:
        wide = x.astype(jnp.float32)
        nan = jnp.isnan(wide)
        return (jnp.where(nan, jnp.uint32(0),
                          lax.bitcast_convert_type(wide, jnp.uint32)), nan)
    return lax.bitcast_convert_type(x, _u(dt))


def _on(dev, view):
    """(device bits, host round trip) of `view` transferred to `dev`."""
    buf = jax.device_put(view, dev)
    with jax.default_device(dev):
        bits = jax.jit(_device_bits)(buf)
    bits = tuple(np.asarray(b) for b in jax.tree.leaves(bits))
    return buf, bits, np.asarray(buf)


def _host_widened(view):
    """`_device_bits` of an emulated float grid computed by ml_dtypes on the
    host, the reference the CPU backend's own conversions come from -- for
    the fp6 grids, whose f32 convert XLA:CPU cannot compile."""
    wide = np.asarray(view).astype(np.float32)   # rank 0 stays rank 0
    nan = np.isnan(wide)
    return (np.where(nan, np.uint32(0), wide.view(np.uint32)), nan)


def _cases():
    for name in sorted(DTYPES):
        for view in sorted(VIEWS):
            if name not in _EMULATED or view in _EMULATED_VIEWS:
                yield name, view


@pytest.mark.parametrize("name,view", list(_cases()))
def test_ingest_bits_match_cpu(name, view):
    host = VIEWS[view](_base(name, (6, 8)))
    m_buf, m_bits, m_back = _on(_metal(), host)
    if name.startswith("float6"):
        c_buf = jax.device_put(host, _cpu())
        c_bits, c_back = _host_widened(host), np.asarray(c_buf)
    else:
        c_buf, c_bits, c_back = _on(_cpu(), host)
    assert m_buf.dtype == c_buf.dtype and m_buf.shape == c_buf.shape, (
        m_buf.dtype, m_buf.shape, c_buf.dtype, c_buf.shape)
    # What the device holds, against what CPU holds.
    assert len(m_bits) == len(c_bits)
    for got, want in zip(m_bits, c_bits):
        assert got.dtype == want.dtype and got.shape == want.shape
        np.testing.assert_array_equal(got, want)
    # The round trip: the view's own bytes (after jax's x64-off narrowing,
    # which CPU's round trip shows), on both backends.
    assert m_back.dtype == c_back.dtype
    np.testing.assert_array_equal(_host_bits(m_back), _host_bits(c_back))
    if host.dtype == m_back.dtype:
        np.testing.assert_array_equal(_host_bits(m_back), _host_bits(host))


@pytest.mark.parametrize("name", sorted(_SNAN))
def test_ingest_f8_signaling_nan_codes(name):
    """The signaling-NaN codes of the IEEE-like f8 grids, round-tripped:
    they must come back as the same bytes (jax-CPU's round trip is exact)."""
    codes = np.array(_SNAN[name], np.uint8)
    host = codes.view(DTYPES[name][0])
    back = np.asarray(jax.device_put(host, _metal())).view(np.uint8)
    np.testing.assert_array_equal(
        np.asarray(jax.device_put(host, _cpu())).view(np.uint8), codes)
    np.testing.assert_array_equal(back, codes)


def test_ingest_bits_large_dense_and_row_slice():
    """The same at a size where the dense arm is one big memcpy and the row
    arm many: 1 MB of f32 random bits (every NaN payload a 32-bit draw can
    hit), dense and as every other row."""
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 1 << 32, 512 * 512, dtype=np.uint64).astype(
        np.uint32).reshape(512, 512)
    for host in (raw.view(np.float32), raw.view(np.float32)[::2],
                 raw.view(np.float32)[::-1, 3:500]):
        _, m_bits, m_back = _on(_metal(), host)
        np.testing.assert_array_equal(m_bits[0], np.ascontiguousarray(
            host).view(np.uint32))
        np.testing.assert_array_equal(m_back.view(np.uint32),
                                      np.ascontiguousarray(host).view(
                                          np.uint32))


# --- which copy shape a transfer takes -------------------------------------

_SHAPES_CHILD = r"""
import sys
import numpy as np, jax, ml_dtypes
d = jax.devices("metal")[0]
base = np.arange(256 * 64, dtype=np.float32).reshape(256, 64)
rec = np.zeros(base.shape, np.dtype([("pad", np.uint8), ("v", np.float32)]))
rec["v"] = base
cases = [
    ("dense", base),
    ("unit_dims", np.lib.stride_tricks.as_strided(
        base, (1, 256, 1, 64), (-99999 * 4, 256, 777 * 4, 4))),
    ("rank0", base[3, 5, ...]),
    ("bf16_dense", base.astype(ml_dtypes.bfloat16)),
    ("int8_dense", base.astype(np.int8)),
    ("rows", base[::2]),
    ("flipped", base[::-1]),
    ("column_range", base[:, 8:40]),
    ("inner_block_3d", base.reshape(16, 16, 64)[:, 1:, :]),
    ("broadcast_rows", np.broadcast_to(base[0], (8, 64))),
    ("fortran", np.asfortranarray(base)),
    ("transposed", base.T),
    ("columns", base[:, ::2]),
    ("broadcast_columns", np.broadcast_to(base[:, :1], (256, 64))),
    ("record_field", rec["v"]),
]
for name, v in cases:
    print("CASE", name, file=sys.stderr, flush=True)   # with the narration
    jax.device_put(v, d).block_until_ready()
print("CASE flood", file=sys.stderr, flush=True)
for _ in range(40):
    jax.device_put(base, d).block_until_ready()
"""

_NARRATION = re.compile(r"\[metaljax-native\] ingest (\w+) (\d+) bytes: "
                        r"([a-z ]+) \((\d+)-byte runs\)")


def test_ingest_copy_shape_is_the_one_taken():
    """A dense host array is staged by ONE memcpy (size-1 dims with any
    stride and rank 0 included), a view whose innermost dims are dense (a
    row slice, a flipped view, a column range, a broadcast row) by a memcpy
    per run, and only a view whose innermost dim is itself strided (Fortran
    order, a transpose, a column step, a broadcast column, a packed record
    field) element by element.  Read from METALJAX_DEBUG=1's narration, so
    the test fails if a fast path stops being TAKEN -- and the narration
    stops after 16 transfers of a shape, so a model load under
    METALJAX_DEBUG does not print a line per tensor."""
    env = dict(os.environ, METALJAX_DEBUG="1", JAX_PLATFORMS="metal")
    proc = subprocess.run([sys.executable, "-c", _SHAPES_CHILD], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    shapes, case = {}, None
    for line in proc.stderr.splitlines():
        if line.startswith("CASE "):
            case = line.split()[1]
            continue
        m = _NARRATION.search(line)
        if m and case not in (None, "flood") and case not in shapes:
            shapes[case] = (m.group(1), int(m.group(2)), m.group(3),
                            int(m.group(4)))
    assert shapes == {
        "dense": ("F32", 65536, "one memcpy", 65536),
        "unit_dims": ("F32", 65536, "one memcpy", 65536),
        "rank0": ("F32", 4, "one memcpy", 4),
        "bf16_dense": ("BF16", 32768, "one memcpy", 32768),
        "int8_dense": ("S8", 16384, "one memcpy", 16384),
        "rows": ("F32", 32768, "run gather", 256),
        "flipped": ("F32", 65536, "run gather", 256),
        "column_range": ("F32", 32768, "run gather", 128),
        "inner_block_3d": ("F32", 61440, "run gather", 3840),
        "broadcast_rows": ("F32", 2048, "run gather", 256),
        "fortran": ("F32", 65536, "element gather", 4),
        "transposed": ("F32", 65536, "element gather", 4),
        "columns": ("F32", 32768, "element gather", 4),
        "broadcast_columns": ("F32", 65536, "element gather", 4),
        "record_field": ("F32", 65536, "element gather", 4),
    }, shapes
    # The cap, judged on the whole of stderr rather than on a count of the
    # child's own transfers (jax may make dense transfers of its own): the
    # one-memcpy shape ran far past 16 transfers, so exactly 16 are
    # narrated, then exactly one line says the rest are not, and no
    # one-memcpy line follows it.
    lines = proc.stderr.splitlines()
    narrated = [i for i, ln in enumerate(lines)
                if (m := _NARRATION.search(ln)) and m.group(3) == "one memcpy"]
    further = [i for i, ln in enumerate(lines) if ln.endswith(
        "ingest: further one memcpy transfers are not narrated")]
    assert len(narrated) == 16, [lines[i] for i in narrated]
    assert len(further) == 1, [lines[i] for i in further]
    assert narrated[-1] < further[0], (narrated[-1], further[0])
