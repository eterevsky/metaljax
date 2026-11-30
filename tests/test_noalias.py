"""A copy jax asks for is a REAL copy: storage of its own, the same bits.

jax reaches `MetalBuffer::CopyToMemorySpace` (plugin-native/metal/
metal_buffer.cc) through jaxlib's IFRT (pjrt_array.cc `CopySinglePjRtBuffer`)
for ArrayCopySemantics::kAlwaysCopy on the buffer's own memory kind --
`jax.device_put(x, [device | sharding], may_alias=False)` -- and for every
semantics across memory kinds ("device" <-> "pinned_host").  It used to
answer with `mx::copy`, which MLX evaluates as `copy_shared_buffer`: the
"copy" was the source's storage under a second buffer (same
`unsafe_buffer_pointer`, +0 bytes resident).  XLA:CPU makes a fresh buffer
on every one of those routes, so these tests hold Metal to CPU:

  * the copy owns its buffer, and holds the source's bits -- every dtype
    class (NaN signs and payloads, signalling NaNs, -0, complex, bool, the
    sub-byte ints, the emulated narrow floats, int1 from a program) and a
    non-row-major layout;
  * what sharing broke, observably: a raw-pointer writer of the copy changed
    the source, and a donated identity handed back a live, NON-donated
    argument's storage (XLA's no-alias contract);
  * the donating device_puts, which never reach the copy: IFRT reuses the
    source's buffer on its own memory kind (and leaves the source alive),
    and refuses donation across kinds -- on both backends;
  * the footprint: the copy is resident (a fresh process, so MLX's buffer
    cache holds nothing a copy could quietly reuse).

Nothing a jax API does writes into a buffer that another live buffer shares:
MLX donates an input only when it holds the input's only reference, dlpack
and the buffer protocol refuse a Metal array, host callbacks get copies
(logs/jax0120/noalias/consequences-*.log).
"""

import ctypes
import json
import os
import subprocess
import sys

import ml_dtypes
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.layout import Format, Layout
from jax.sharding import SingleDeviceSharding

from test_layouts import (_MOVE_DTYPES, _SUB_BYTE_INTS, _bits, _both, _dev,
                          _m2m, _raw, _values)


def _ptr(a):
    return a.unsafe_buffer_pointer()


def _read(a):
    """The device value through a fresh program: never np.asarray twice --
    a jax.Array caches its first host copy, which would hide a write made
    after it."""
    return np.asarray(jax.jit(lambda t: t + 0)(a))


def _sharding(d, kind=None):
    return SingleDeviceSharding(d, memory_kind=kind)


def _put(host, where):
    """device_put of a PRIVATE host copy: XLA:CPU may take a host array
    zero-copy, and a write into (or a donation of) the device buffer would
    then change the caller's reference array."""
    return jax.device_put(np.array(host, copy=True), where)


# Every jax route to a copy that lands in CopyToMemorySpace.  `src` is where
# the source lives (memory kind), `copy` makes the copy.
_ROUTES = {
    "device_put(x, dev, may_alias=False)": (
        None, lambda x, d: jax.device_put(x, d, may_alias=False)),
    "device_put(x, may_alias=False)": (
        None, lambda x, d: jax.device_put(x, may_alias=False)),
    "device_put(x, sharding, may_alias=False)": (
        None, lambda x, d: jax.device_put(x, _sharding(d), may_alias=False)),
    "device -> pinned_host": (
        None, lambda x, d: jax.device_put(x, _sharding(d, "pinned_host"))),
    "device -> pinned_host, may_alias=False": (
        None, lambda x, d: jax.device_put(x, _sharding(d, "pinned_host"),
                                          may_alias=False)),
    "pinned_host -> device": (
        "pinned_host", lambda x, d: jax.device_put(x, _sharding(d, "device"))),
    "pinned_host, may_alias=False": (
        "pinned_host", lambda x, d: jax.device_put(
            x, _sharding(d, "pinned_host"), may_alias=False)),
}

# every dtype class _MOVE_DTYPES has, plus the rest of the narrow grids
_COPY_DTYPES = _MOVE_DTYPES + ["int16", "uint8", "float8_e4m3",
                               "float8_e3m4", "float8_e4m3fnuz",
                               "float8_e5m2fnuz", "float8_e4m3b11fnuz",
                               "float8_e8m0fnu", "float6_e3m2fn"]


def _copied(route, x_host, b):
    """(distinct storage, the copy's bits, the source's bits after, the
    copy's memory kind) for `route` of `x_host` on backend `b`."""
    d = _dev(b)
    kind, copy = _ROUTES[route]
    x = _put(x_host, _sharding(d, kind) if kind else d)
    y = copy(x, d)
    distinct = x.size == 0 or _ptr(x) != _ptr(y)
    return distinct, _bits(y), _bits(x), y.sharding.memory_kind


@pytest.mark.parametrize("route", list(_ROUTES))
@pytest.mark.parametrize("dtype", _COPY_DTYPES)
def test_copy_owns_its_buffer(dtype, route):
    x = _values((4, 6), dtype)
    cpu, metal = _both(lambda b: _copied(route, x, b))
    assert cpu[0], "XLA:CPU shares storage here; the test's premise is wrong"
    assert metal[0], f"{route}: the copy shares the source's storage"
    np.testing.assert_array_equal(metal[1], _bits(x))
    np.testing.assert_array_equal(metal[1], cpu[1])
    np.testing.assert_array_equal(metal[2], _bits(x))
    assert metal[3] == cpu[3]


@pytest.mark.parametrize("shape", [(), (1,), (3, 1, 5), (1 << 20,)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "complex64",
                                   "int4", "bool"])
def test_copy_owns_its_buffer_shapes(dtype, shape):
    """Rank 0 and size 1 (MLX's all-scalar select), a unit dim, and 1M
    elements (a real kernel launch, not a one-threadgroup one)."""
    x = _values(shape, dtype)
    route = "device_put(x, dev, may_alias=False)"
    cpu, metal = _both(lambda b: _copied(route, x, b))
    assert cpu[0] and metal[0]
    np.testing.assert_array_equal(metal[1], _bits(x))
    np.testing.assert_array_equal(metal[1], cpu[1])


# The bool routes beyond CopyToMemorySpace: the execute's own de-aliasing
# copies (a jnp.copy, a forwarded identity) go through the same select.
_BOOL_ROUTES = dict(_ROUTES, **{
    "jnp.copy": (None, lambda x, d: jnp.copy(x)),
    "jit identity": (None, lambda x, d: jax.jit(lambda t: t)(x)),
})


@pytest.mark.parametrize("route", list(_BOOL_ROUTES))
def test_copy_keeps_a_non_canonical_bool(route):
    """numpy holds any byte in a bool (a 0/255 mask read with np.fromfile);
    XLA:CPU's copies keep the bytes, and so must ours -- a select ON bool
    normalises every nonzero byte to 1."""
    x = np.frombuffer(bytes([0, 1, 2, 255, 0, 7, 1, 128]),
                      np.bool_).reshape(2, 4)

    def run(b):
        d = _dev(b)
        kind, copy = _BOOL_ROUTES[route]
        a = _put(x, _sharding(d, kind) if kind else d)
        y = copy(a, d)
        return _bits(y), _bits(a)

    cpu, metal = _both(run)
    np.testing.assert_array_equal(cpu[0], _bits(x))
    np.testing.assert_array_equal(metal[0], cpu[0])
    np.testing.assert_array_equal(metal[1], _bits(x))


def test_copy_of_an_empty_array():
    """Zero elements: no storage to compare, but the copy must work and keep
    the shape (MLX hands out null-backed zero-size buffers)."""
    x = np.zeros((0, 3), np.float32)
    for b in ("cpu", "metal"):
        y = jax.device_put(_put(x, _dev(b)), _dev(b), may_alias=False)
        assert y.shape == (0, 3) and np.asarray(y).shape == (0, 3)


def test_copy_of_an_int1_program_result():
    """int1 has no host transfer on this backend, but a program can make one;
    its copy is distinct and holds the same values (read back through a
    device-side convert)."""
    src = np.array([0, 1, 1, 0, 1, 0, 0, 1], np.int8)

    def run(b):
        d = _dev(b)
        to1 = jax.jit(lambda t: lax.convert_element_type(t, ml_dtypes.int1))
        back = jax.jit(lambda t: lax.convert_element_type(t, jnp.int8))
        x = to1(_put(src, d))
        y = jax.device_put(x, d, may_alias=False)
        return _ptr(x) != _ptr(y), np.asarray(back(y)), np.asarray(back(x))

    cpu, metal = _both(run)
    assert cpu[0] and metal[0]
    np.testing.assert_array_equal(metal[1], cpu[1])
    np.testing.assert_array_equal(metal[2], cpu[2])


@pytest.mark.parametrize("touched", [False, True], ids=["fresh", "pointer-read"])
@pytest.mark.parametrize("m2m", [(1, 0), (0, 1)], ids=["col-major", "row-major"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "int8", "bool"])
def test_copy_of_a_laid_out_buffer(dtype, m2m, touched):
    """A buffer in a layout keeps its format through the copy, and the copy's
    PHYSICAL bytes (what unsafe_buffer_pointer exposes) are its own: the
    source's kept relayout (`touched`: its pointer was read first) must not
    become the copy's."""
    x = _values((4, 6), dtype)

    def run(b):
        d = _dev(b)
        a = _put(x, Format(Layout(m2m), SingleDeviceSharding(d)))
        if touched:
            _ptr(a)
        y = jax.device_put(a, d, may_alias=False)
        # raw bytes are read behind jax's back: wait for XLA:CPU's ASYNC
        # copy first (its pointer is handed out before the bytes land)
        jax.block_until_ready((a, y))
        return (_ptr(a) != _ptr(y), _m2m(y.format), _raw(y), _raw(a),
                _bits(y))

    cpu, metal = _both(run)
    assert cpu[0] and metal[0]
    assert metal[1] == cpu[1] == m2m
    assert metal[2] == cpu[2] == metal[3]
    np.testing.assert_array_equal(metal[4], _bits(x))


# --- what the sharing broke, observably ---------------------------------------

@pytest.mark.parametrize("written", ["copy", "source"])
def test_raw_writer_of_one_leaves_the_other(written):
    """FFI/interop code handed one buffer's address writes through it: the
    other buffer of the pair must not change (it did, when the copy was the
    source's storage)."""
    base = np.arange(64, dtype=np.float32)

    def run(b):
        d = _dev(b)
        x = _put(base, d)
        y = jax.device_put(x, d, may_alias=False)
        target, other = (y, x) if written == "copy" else (x, y)
        # XLA:CPU's copy is ASYNC: a write into the source before it has
        # finished lands in the copy too (seen in the full suite's timing).
        # On Metal every buffer is ready when handed out.
        jax.block_until_ready((x, y))
        ctypes.c_float.from_address(_ptr(target)).value = -9.0
        return _read(target)[0], _read(other)

    cpu, metal = _both(run)
    assert cpu[0] == metal[0] == -9.0      # the write itself is visible
    np.testing.assert_array_equal(cpu[1], base)
    np.testing.assert_array_equal(metal[1], base)


def test_donated_identity_does_not_return_a_live_argument():
    """XLA's no-alias contract: an output may share storage only with a
    DONATED input.  Donating the copy into an identity must not hand back the
    storage of the source, a live argument of the same call."""
    base = np.arange(64, dtype=np.float32)

    def run(b):
        d = _dev(b)
        x = _put(base, d)
        y = jax.device_put(x, d, may_alias=False)
        o = jax.jit(lambda a, c: a, donate_argnums=0)(y, x)
        y2 = jax.device_put(x, d, may_alias=False)
        o2 = jax.jit(lambda a: a, donate_argnums=0)(y2)
        return _ptr(o) != _ptr(x), _ptr(o2) != _ptr(x), _read(o), _read(x)

    cpu, metal = _both(run)
    assert cpu[:2] == metal[:2] == (True, True)
    np.testing.assert_array_equal(metal[2], base)
    np.testing.assert_array_equal(metal[3], base)


@pytest.mark.parametrize("program", ["scatter", "dynamic_update_slice",
                                     "binary"])
@pytest.mark.parametrize("donated", ["copy", "source"])
def test_donating_one_of_the_pair_into_an_in_place_update(donated, program):
    """The reason to make a copy: donate one, keep the other.  The donated
    one may be written in place (MLX donation, the plugin's in-place
    updates); the kept one must keep its value.  (Held even while the pair
    shared storage -- MLX donates only a buffer's sole holder -- and pinned
    here so it stays held.)"""
    base = np.arange(64, dtype=np.float32)
    f = {"scatter": lambda a: a.at[3].set(-1.0),
         "dynamic_update_slice": lambda a: lax.dynamic_update_slice(
             a, jnp.full((8,), -1.0), (5,)),
         "binary": lambda a: a * 2.0}[program]

    def run(b):
        d = _dev(b)
        x = _put(base, d)
        y = jax.device_put(x, d, may_alias=False)
        gone, kept = (y, x) if donated == "copy" else (x, y)
        out = jax.jit(f, donate_argnums=0)(gone)
        return gone.is_deleted(), np.asarray(out), _read(kept)

    cpu, metal = _both(run)
    assert cpu[0] and metal[0]
    np.testing.assert_array_equal(metal[1], cpu[1])
    np.testing.assert_array_equal(metal[2], base)


# --- the donating device_puts (they never reach the copy) ---------------------

_DONATING = {
    "device_put(x, dev, donate=True)":
        lambda x, d: jax.device_put(x, d, donate=True),
    "device_put(x, donate=True)": lambda x, d: jax.device_put(x, donate=True),
    "device_put(x, sharding, donate=True)":
        lambda x, d: jax.device_put(x, _sharding(d), donate=True),
}


@pytest.mark.parametrize("route", list(_DONATING))
def test_donating_device_put_reuses_the_buffer(route):
    """On the buffer's own memory kind jax (pxla.batched_device_put) and IFRT
    (CopySinglePjRtBuffer, kDonateInput) hand back the SOURCE's buffer and
    leave the source alive -- donation is best effort; nothing is copied, so
    a model load that donates its staging arrays does not double."""
    base = np.arange(64, dtype=np.float32)

    def run(b):
        d = _dev(b)
        x = _put(base, d)
        z = _DONATING[route](x, d)
        return _ptr(z) == _ptr(x), x.is_deleted(), _read(z)

    cpu, metal = _both(run)
    assert cpu[:2] == metal[:2] == (True, False)
    np.testing.assert_array_equal(metal[2], base)


def test_donation_across_memory_kinds_matches_cpu():
    """...and across memory kinds.  Through jaxlib 0.12.0.1 IFRT copied
    (CopyToMemorySpace) and then refused: "Donation across different memory
    kinds is not implemented", the source surviving.  jaxlib 0.12.1 no
    longer raises on CPU (first-contact cpu-donation-memkind.txt: no raise,
    x not deleted) -- a jaxlib change above the plugin -- so the test now
    holds Metal to whatever CPU does: raise or not, the source deleted or
    not, and the copy's values."""
    base = np.arange(64, dtype=np.float32)

    def run(b):
        d = _dev(b)
        x = _put(base, d)
        try:
            y = jax.device_put(x, _sharding(d, "pinned_host"), donate=True)
            raised, val = None, np.asarray(y)
        except jax.errors.JaxRuntimeError as e:
            raised, val = str(e).split("\n")[0], None
        return raised, x.is_deleted(), (_read(x) if not x.is_deleted()
                                        else None), val

    cpu, metal = _both(run)
    assert metal[0] == cpu[0] and metal[1] == cpu[1], (metal[:2], cpu[:2])
    if cpu[2] is not None:
        np.testing.assert_array_equal(metal[2], base)
    if cpu[3] is not None:
        np.testing.assert_array_equal(metal[3], base)


# --- the copy is resident -------------------------------------------------------

_RESIDENT_CHILD = r"""
import ctypes, json, os
import numpy as np, jax
from jax.sharding import SingleDeviceSharding

def footprint_mb():
    # phys_footprint (rusage_info_v2's eighth field after the uuid): the
    # number the plugin's governor reads its budget against.
    info = (ctypes.c_uint64 * 32)()
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    assert libc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(info)) == 0
    return info[9] / float(1 << 20)

d = jax.devices("metal")[0]
mb = 128
x = jax.device_put(np.ones((mb << 20) // 4, np.float32), d)
np.asarray(x[:1])
out, kept = {}, []
for name, copy in [
        ("may_alias=False", lambda: jax.device_put(x, d, may_alias=False)),
        ("pinned_host", lambda: jax.device_put(
            x, SingleDeviceSharding(d, memory_kind="pinned_host")))]:
    f0 = footprint_mb()
    kept.append(copy())   # kept alive: no copy's buffer is ever freed, so
    out[name] = footprint_mb() - f0   # none can come back from MLX's cache
print(json.dumps({"mb": mb, "grew": out}))
"""


def test_copy_is_resident():
    """A 128 MB copy grows the process's footprint by ~128 MB (it grew by 0
    when MLX's `copy` shared the storage).  A fresh process, and every copy
    kept alive: MLX's buffer cache never holds a 128 MB buffer a copy could
    quietly reuse."""
    env = dict(os.environ, JAX_PLATFORMS="metal")
    proc = subprocess.run([sys.executable, "-c", _RESIDENT_CHILD], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    for name, grew in rec["grew"].items():
        assert grew >= 0.9 * rec["mb"], (name, rec)
