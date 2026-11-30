"""Non-default (permutation) array LAYOUTS, Metal against the CPU backend.

A layout says where a value's bytes sit, never what the values are.  This
backend keeps every buffer's value dense row-major and carries the layout as
metadata (`mhlo.layout_mode` on a program's arguments and results,
`device_layout` on a host transfer, compile-option layouts), laying the bytes
out physically only when they leave AS bytes: a host read in the buffer's
layout (numpy strides), `unsafe_buffer_pointer`, raw copies.  So what has to
match CPU here is (a) every reported layout -- arrays' `format`, compiled
executables' `input_formats`/`output_formats` (including the AUTO choices
XLA:CPU makes), the compiled text's entry layout -- (b) the values, and
(c) the PHYSICAL bytes: numpy strides of a host copy, and the raw memory
behind `unsafe_buffer_pointer` (host-visible on both backends).

The upstream suite (jax-v0.12.0.1/tests/layout_test.py) skips 45 tests on a
one-device backend: 34 need 2 or 4 devices and 11 are TPU-only.  The ports
here run the multi-device ones that SET or PASS a concrete layout (the
scenarios below) on a 1x1 mesh against CPU; test_default_layout,
test_in_layouts_out_layouts, test_sharding_and_layouts,
test_no_error_dced_args, test_dot_4d_output_and_chained_layout,
test_reshape_sharded_layout and test_squeeze_layout are not ported (the
round-2 review ported the whole file to one device in a scratch copy:
Metal equals CPU on all of it, logs/jax0120/layouts-review-regr/port1-*.log).
The PJRT surface jax never reaches (BufferFromHostBuffer's device_layout,
CopyRawToHost, a literal in a foreign layout, what each keeps resident) is
plugin-native/metal/buffer_layout_test.cc.

Every MOVE -- a copy, an identity program, a transfer, a donation, a
constant output -- is checked BIT FOR BIT against CPU, NaN signs and
payloads included (test_moves_are_bit_exact,
test_constant_outputs_are_bit_exact).  Arithmetic and converts are not
moves; their NaN-sign behaviour, and whether select counts as a move, are an
open decision (test_bf16_select_keeps_nan_bits pins today's select).
"""

import ctypes
import io
import json
import math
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
from jax._src import test_util as jtu
from jax._src.lib import xla_client as xc
from jax.experimental.layout import Format, Layout, with_layout_constraint
from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding


BACKENDS = ("cpu", "metal")


def _dev(backend):
    return jax.devices(backend)[0]


def _mesh(backend):
    return jax.sharding.Mesh(np.array([_dev(backend)]).reshape(1, 1),
                             ("x", "y"))


def _m2m(fmt):
    """major_to_minor of a Format/Layout, None when there is none."""
    lay = getattr(fmt, "layout", fmt)
    return None if lay is None else tuple(lay.major_to_minor)


def _host(a):
    h = np.asarray(a)
    return h, tuple(h.strides)


def _raw(a):
    """The bytes behind unsafe_buffer_pointer: the buffer's PHYSICAL order."""
    n = a.size * a.dtype.itemsize
    if n == 0:
        return b""   # zero elements: no bytes to point at
    return ctypes.string_at(a.unsafe_buffer_pointer(), n)


def _both(fn):
    """fn(backend) on CPU and on Metal, CPU first."""
    out = {}
    for b in BACKENDS:
        with jax.default_device(_dev(b)):
            out[b] = fn(b)
    return out["cpu"], out["metal"]


_SUB_BYTE_INTS = ("int4", "uint4", "int2", "uint2")


def _bits(a):
    """The array's elements as integers of their width (sub-byte ints as
    int8: numpy cannot serialize nibbles) -- what a bitwise compare reads."""
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype.name in _SUB_BYTE_INTS:
        return a.astype(np.int8)
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32,
                   8: np.uint64}[a.dtype.itemsize])


def _same_values(g, w):
    """Bitwise: a relayout must not touch a single bit."""
    assert g.shape == w.shape and g.dtype == w.dtype
    np.testing.assert_array_equal(_bits(g), _bits(w))


# --- device_put into a layout: format, values, strides, raw bytes ----------

_PERMS = [
    ((4, 6), (1, 0)),
    ((4, 6), (0, 1)),
    ((2, 3, 5), (2, 0, 1)),
    ((2, 3, 5), (1, 2, 0)),
    ((2, 3, 5), (0, 2, 1)),
    ((3, 1, 4, 2), (3, 1, 0, 2)),   # a unit dim moving
    # edge shapes: rank 0, rank 1, zero elements, a unit dim in the middle
    ((), ()),
    ((5,), (0,)),
    ((0, 3), (1, 0)),
    ((0, 3), (0, 1)),
    ((3, 1, 4), (2, 0, 1)),
    ((3, 1, 4), (1, 0, 2)),         # only the unit dim moves
]

# dtype -> whether the device storage is the wire's bits (raw compare)
_DTYPES = {
    "float32": True, "bfloat16": True, "float16": True, "int8": True,
    "int32": True, "bool": True, "complex64": True,
    "float8_e4m3fn": False,   # emulated: wider device storage
    "float8_e5m2": False,
    "float8_e8m0fnu": False,
    "int4": False,            # emulated, and packed on CPU
}


# Bit patterns every float test value set starts with (then ordinary values):
# +-qNaN, a -qNaN with a payload, a signalling NaN of each sign (quiet bit
# clear), +-0 and +-inf.  A MOVE must keep every one of them.
_SPECIAL_BITS = {
    "float32": [0x7FC00000, 0xFFC00000, 0xFFA00001, 0x7F800001, 0xFF812345,
                0x80000000, 0x00000000, 0x7F800000, 0xFF800000],
    "bfloat16": [0x7FC0, 0xFFC0, 0xFFA1, 0x7F81, 0xFF85, 0x8000, 0x0000,
                 0x7F80, 0xFF80],
    "float16": [0x7E00, 0xFE00, 0xFE01, 0x7C01, 0xFD00, 0x8000, 0x0000,
                0x7C00, 0xFC00],
    # emulated grids (the device holds VALUES): their NaN codes, -0, +-inf
    "float8_e4m3fn": [0x7F, 0xFF, 0x80],
    "float8_e5m2": [0x7F, 0xFF, 0x7E, 0xFE, 0x80, 0x7C, 0xFC],
}


def _values(shape, dtype):
    n = math.prod(shape)
    if dtype == "bool":
        return (np.arange(n) % 3 == 0).reshape(shape)
    if dtype == "complex64":
        # Interleaved float32 BIT PATTERNS (re, im, re, im, ...): the special
        # values in both parts, each next to an ordinary one.  Complex
        # arithmetic in numpy would quiet the sNaNs and pick NaN signs by the
        # host's propagation rules instead.
        u = _values((n,), "float32").view(np.uint32)
        parts = np.empty(2 * n, np.uint32)
        parts[0::2] = u
        parts[1::2] = u[::-1]
        return parts.view(np.complex64).reshape(shape)
    if dtype == "float8_e8m0fnu":
        # exponent-only codes (no zero, no sign), the NaN 0xFF first
        codes = ((np.arange(n) * 7 + 100) % 255).astype(np.uint8)
        codes[:1] = 0xFF
        return codes.view(jnp.dtype(dtype)).reshape(shape)
    if dtype in _SUB_BYTE_INTS:
        info = ml_dtypes.iinfo(dtype)
        span = int(info.max) - int(info.min) + 1
        return ((np.arange(n) % span) + int(info.min)).astype(
            jnp.dtype(dtype)).reshape(shape)
    dt = jnp.dtype(dtype)
    if dt.kind in "iu":
        return (np.arange(n) * 3 - 20).astype(dt).reshape(shape)
    # floats (bf16 and the ml_dtypes grids have numpy kind 'V')
    step, base = (0.25, -3) if dt.itemsize == 1 else (3, -20)
    x = (np.arange(n) * step + base).astype(dt)
    special = _SPECIAL_BITS.get(dtype, [])
    if special:
        u = x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[dt.itemsize])
        k = min(len(special), n)
        u[:k] = np.array(special[:k], u.dtype)
        x = u.view(dt)
    return x.reshape(shape)


@pytest.mark.parametrize("dtype", list(_DTYPES))
@pytest.mark.parametrize("shape,m2m", _PERMS)
def test_device_put_layout(shape, m2m, dtype):
    x = _values(shape, dtype)

    def run(b):
        a = jax.device_put(x, Format(Layout(m2m), SingleDeviceSharding(_dev(b))))
        h, strides = _host(a)
        raw = _raw(a) if _DTYPES[dtype] else None
        return _m2m(a.format), h, strides, raw

    (cl, ch, cs, craw), (ml, mh, ms, mraw) = _both(run)
    assert ml == cl == m2m
    _same_values(mh, ch)
    _same_values(mh, x)
    # CPU packs int4 (its strides are nibbles); an empty array's strides
    # address nothing (and differ: Metal (4, 4), CPU (0, 4) for (3, 0) --
    # logs/jax0120/layouts/round3/zero_strides-release-c8577cab.log).
    if dtype != "int4" and x.size:
        assert ms == cs
    if craw is not None:
        assert mraw == craw, "physical bytes differ from CPU's"


def test_unsafe_buffer_pointer_is_stable_for_a_layout():
    x = np.arange(24, dtype=np.float32).reshape(4, 6)
    a = jax.device_put(x, Format(Layout((1, 0)),
                                 SingleDeviceSharding(_dev("metal"))))
    p = a.unsafe_buffer_pointer()
    assert p == a.unsafe_buffer_pointer()   # the buffer's identity to jax
    np.asarray(a)                           # a host read in between
    assert p == a.unsafe_buffer_pointer()
    assert _raw(a) == np.ascontiguousarray(x.T).tobytes()


# --- sub-byte integers through jit layouts ----------------------------------
#
# jax spells E(bits) into every sub-byte integer layout whose tiling is `()`
# -- any layout taken from an array's `.format` -- and this backend stores
# them unpacked, reporting E(0).  The plugin's one layout reader drops E(bits)
# everywhere (metal_lowering.h DensePermutationLayout); before that a
# parameter kept E(4) while the buffer passed to it said E(0), and jax relaid
# in a loop (RecursionError) where CPU runs.  E itself is not compared: CPU
# reports 4 (it packs), Metal 0 -- the open "int4 default layout" question.


@pytest.mark.parametrize("form", ["jit_in", "jit_in_out", "aot_in",
                                  "aot_in_out", "explicit_E"])
@pytest.mark.parametrize("dtype", _SUB_BYTE_INTS)
def test_sub_byte_layouts_through_jit(dtype, form):
    x = _values((4, 6), dtype)

    def run(b):
        s = SingleDeviceSharding(_dev(b))
        if form == "explicit_E":
            bits = ml_dtypes.iinfo(dtype).bits
            fmt = Format(Layout((1, 0), tiling=(),
                                sub_byte_element_size_in_bits=bits), s)
            a = jax.device_put(x, fmt)
        else:
            a = jax.device_put(x, Format(Layout((1, 0)), s))
            fmt = a.format
        kw = dict(in_shardings=fmt)
        if form.endswith("in_out") or form == "explicit_E":
            kw["out_shardings"] = fmt
        f = jax.jit(lambda t: t + 1 if form != "jit_in_out" else t, **kw)
        if form.startswith("aot"):
            c = f.lower(a).compile()
            out = c(a)
            ins = [_m2m(i) for i in c.input_formats[0]]
        else:
            out = f(a)
            ins = None
        # the same format, reached two ways, must be the same format
        b1 = jax.device_put(a, a.format)
        b2 = jax.device_put(np.asarray(a), a.format)
        return (ins, _m2m(a.format), _m2m(out.format), _bits(out),
                b1.format == b2.format, _bits(b2))

    cpu, metal = _both(run)
    assert metal[0] == cpu[0] and metal[1] == cpu[1] == (1, 0)
    assert metal[2] == cpu[2]
    np.testing.assert_array_equal(metal[3], cpu[3])
    assert metal[4] and cpu[4]
    np.testing.assert_array_equal(metal[5], _bits(x))


# --- every MOVE is bit-exact --------------------------------------------------
#
# A move copies a value without computing on it: jnp.copy, an output that IS
# an input (jax's device_put into an explicit Format is exactly such an
# identity program), two outputs that are one array, donation, and the
# transfers.  The forwarded-output copy used to be a float select, which this
# GPU's compiler treats as float arithmetic: bf16 -NaN 0xFFC0 came back
# 0x7FC0, a payload NaN 0xFFA1 too (runtime/dtypes.cc bitwise_where).


_MOVE_DTYPES = ["bfloat16", "float16", "float32", "complex64",
                "float8_e4m3fn", "float8_e5m2", "float6_e2m3fn",
                "float4_e2m1fn", "int8", "uint16", "int32", "uint32", "bool",
                *_SUB_BYTE_INTS]

_MOVES = {
    "jnp.copy": lambda a, d: jnp.copy(a),
    "two outputs": lambda a, d: jax.jit(lambda t: (t, t))(a)[1],
    "two outputs, donated": lambda a, d: jax.jit(
        lambda t: (t, t), donate_argnums=0)(a)[1],
    "duplicate computed outputs": lambda a, d: jax.jit(
        lambda t: (t.T, t.T))(a)[1],
    "donated identity": lambda a, d: jax.jit(
        lambda t: t, donate_argnums=0)(a),
    "device_put row-major Format": lambda a, d: jax.device_put(
        a, Format(Layout((0, 1)), SingleDeviceSharding(d))),
    "device_put col-major Format": lambda a, d: jax.device_put(
        a, Format(Layout((1, 0)), SingleDeviceSharding(d))),
    "may_alias=False": lambda a, d: jax.device_put(a, d, may_alias=False),
    "transpose": lambda a, d: jax.jit(lambda t: t.T)(a),
}


@pytest.mark.parametrize("move", list(_MOVES))
@pytest.mark.parametrize("dtype", _MOVE_DTYPES)
def test_moves_are_bit_exact(dtype, move):
    x = _values((4, 6), dtype)

    def run(b):
        d = _dev(b)
        return _bits(_MOVES[move](jax.device_put(x, d), d))

    cpu, metal = _both(run)
    np.testing.assert_array_equal(metal, cpu)
    want = _bits(x.T if move in ("transpose", "duplicate computed outputs")
                 else x)
    np.testing.assert_array_equal(metal, want)


# Constant OUTPUTS, each program in a FRESH process: a warm process can hide
# the bug (the rank-0 case failed alone on round 2's binary and passed inside
# the whole file), and METALJAX_DUMP_TAPE=1 shows which path the program took.
_CONST_CHILD = r"""
import json, sys
import numpy as np, jax, jax.numpy as jnp
from jax import lax
bf = jnp.bfloat16
# +qNaN, -qNaN, a -NaN with a payload, an sNaN, another, -0
C = np.array([0x7FC0, 0xFFC0, 0xFFA1, 0x7F81, 0xFF85, 0x8000],
             np.uint16).view(bf).reshape(2, 3)


def nan_iota():
    # -NaNs with payloads (0xFFA1..0xFFA6) made from an iota alone -- iota,
    # static slice, bitcast: nothing a loop body could take from outside
    return lax.bitcast_convert_type(
        lax.iota(jnp.uint16, 65536)[0xFFA1:0xFFA7].reshape(2, 3), bf)


def fori(body):
    return lambda t: lax.fori_loop(0, 5, lambda i, c: (c[0] * 2, body()),
                                   (t, jnp.zeros((2, 3), bf)))


def scan(carry, ys):
    return lambda t: lax.scan(lambda c, _: ((c[0] * 2, carry()), ys()),
                              (t, jnp.zeros((2, 3), bf)), None, length=7)


PROGRAMS = {
    "beside a computed output": lambda t: (t + 1, jnp.asarray(C)),
    "two equal constants": lambda t: (t + 1, jnp.asarray(C), jnp.asarray(C)),
    "a rank-0 constant": lambda t: (t + 1, jnp.asarray(C)[0, 2]),
    "fori constant carry": fori(lambda: jnp.asarray(C)),
    "scan constant carry and ys": scan(lambda: jnp.asarray(C),
                                       lambda: jnp.asarray(C)),
    "fori body-made NaNs": fori(nan_iota),
    "scan body-made NaNs": scan(nan_iota, lambda: nan_iota()[0]),
    "fori in-body NaN splat": fori(lambda: jnp.full((2, 3), C[0, 2], bf)),
}
f = PROGRAMS[sys.argv[1]]
x = np.ones((2, 3), np.float32)
out = {}
for b in ("cpu", "metal"):
    d = jax.devices(b)[0]
    with jax.default_device(d):
        leaves = jax.tree.leaves(jax.jit(f)(jax.device_put(x, d)))
        out[b] = [np.asarray(o).view(np.uint16).ravel().tolist()
                  for o in leaves if o.dtype == bf]
print("BITS " + json.dumps(out), flush=True)
"""

# program -> the path its constant takes, read off the tape dump:
#   "main": main's compile ANCHORS it (runtime/compile.cc anchor_outputs),
#   "body": a compiled loop body anchors it (the second anchor_outputs site),
#   "copy": main hands it out through the no-alias output copy (fresh_copy).
_CONST_PATHS = {
    "beside a computed output": "main",
    "two equal constants": "main",
    "a rank-0 constant": "main",
    "fori constant carry": "copy",
    "scan constant carry and ys": "copy",
    "fori body-made NaNs": "body",
    "scan body-made NaNs": "body",
    "fori in-body NaN splat": None,
}


# "fori in-body NaN splat" is a constant a generated msl_scan kernel writes:
# its bf16 NaN SPLAT came out as 0x7FC0 (the kernel spelled every NaN
# constant `NAN`) until the msl dtype-semantics fix gave non-canonical NaN
# constants their own bits (notes/msl-dtype-semantics.md; it was a strict
# xfail here, logs/jax0120/layouts/round4/msl_nan_probe-*.log).
@pytest.mark.parametrize("prog", list(_CONST_PATHS))
def test_constant_outputs_are_bit_exact(prog):
    """An output that IS a constant of the program is copied out of the
    executable (the no-alias contract) and, in a compiled main or loop body,
    anchored to an input first (runtime/compile.cc anchor_outputs): all moves
    of the constant's bits.  They were float selects, which lost a bf16 NaN's
    sign and payload.  Each program runs in a fresh process with
    METALJAX_DUMP_TAPE=1, so the test also fails if the path stops being
    TAKEN."""
    env = dict(os.environ, METALJAX_DUMP_TAPE="1", JAX_PLATFORMS="metal,cpu")
    proc = subprocess.run([sys.executable, "-c", _CONST_CHILD, prog], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = [l for l in proc.stdout.splitlines() if l.startswith("BITS ")]
    assert len(line) == 1, proc.stdout[-2000:]
    bits = json.loads(line[0][5:])
    assert bits["cpu"] and len(bits["metal"]) == len(bits["cpu"])
    path = _CONST_PATHS[prog]
    tape = proc.stderr
    if path == "main":
        assert re.search(r"^\[tape\] compile anchors \d", tape, re.M), tape
    elif path == "body":
        assert re.search(r"^ +\[tape\] compile anchors \d", tape, re.M), tape
    elif path == "copy":
        assert re.search(r"^\[tape\] outputs \S+ copies \d", tape, re.M), tape
    for m, c in zip(bits["metal"], bits["cpu"]):
        assert m == c, (m, c)


# --- select is float arithmetic, not a move ----------------------------------


@pytest.mark.xfail(strict=True, reason="the accepted NaN exception (Oleg, "
                   "2026-11-03): this GPU's compiler treats a bf16 select as "
                   "float arithmetic, so -NaN and payload NaNs come back "
                   "0x7FC0 (release c8577cab too); XLA:CPU moves the bits.  "
                   "Selecting on integer views (runtime/dtypes.cc "
                   "bitwise_where) would keep them, but a View splits MLX's "
                   "fused elementwise kernels, so only the pure moves "
                   "(fresh_copy, output anchors) take it.")
def test_bf16_select_keeps_nan_bits():
    x = _values((3, 3), "bfloat16")
    y = np.full((3, 3), 2, jnp.bfloat16)
    mask = (np.arange(9) % 4 != 3).reshape(3, 3)

    def run(b):
        return _bits(jax.jit(lambda m, a, c: jnp.where(m, a, c))(mask, x, y))

    cpu, metal = _both(run)
    np.testing.assert_array_equal(metal, cpu)


# --- jit with explicit argument and result layouts --------------------------


def test_jit_explicit_layouts():
    x = np.arange(24, dtype=np.float32).reshape(4, 6)
    y = np.arange(30, dtype=np.float32).reshape(6, 5) / 7

    def f(x, y):
        return (x @ y) * 2, x.T + 1, jnp.sin(x)

    def run(b):
        s = SingleDeviceSharding(_dev(b))
        fx = Format(Layout((1, 0)), s)
        fy = Format(Layout((0, 1)), s)
        outs = (Format(Layout((1, 0)), s), Format(Layout((0, 1)), s),
                Format(Layout((1, 0)), s))
        jf = jax.jit(f, in_shardings=(fx, fy), out_shardings=outs)
        c = jf.lower(x, y).compile()
        args = (jax.device_put(x, fx), jax.device_put(y, fy))
        res = c(*args)
        again = jf(*args)                   # the C++ fast path
        return ([_m2m(i) for i in c.input_formats[0]],
                [_m2m(o) for o in c.output_formats],
                [_m2m(r.format) for r in res],
                [_host(r) for r in res], [_raw(r) for r in res],
                [np.asarray(r) for r in again])

    cpu, metal = _both(run)
    assert metal[0] == cpu[0] == [(1, 0), (0, 1)]
    assert metal[1] == cpu[1] == metal[2] == cpu[2]
    for (mh, ms), (ch, cs) in zip(metal[3], cpu[3]):
        np.testing.assert_allclose(mh, ch, rtol=2e-6, atol=1e-5)
        assert ms == cs
    # the same bytes up to float rounding: compare as arrays in place
    for mr, cr, (ch, _) in zip(metal[4], cpu[4], cpu[3]):
        np.testing.assert_allclose(np.frombuffer(mr, np.float32),
                                   np.frombuffer(cr, np.float32),
                                   rtol=2e-6, atol=1e-5)
    for g, (ch, _) in zip(metal[5], cpu[3]):
        np.testing.assert_allclose(g, ch, rtol=2e-6, atol=1e-5)


def test_mismatched_argument_layouts():
    # An array in one layout passed to a default-layout jit: jax relays it
    # before the call (both backends) and the value must survive.  Passed to
    # a jit that NAMES another layout, jax refuses (both backends).
    x = np.arange(24, dtype=np.float32).reshape(4, 6)

    def run(b):
        s = SingleDeviceSharding(_dev(b))
        a = jax.device_put(x, Format(Layout((1, 0)), s))
        out = jax.jit(lambda v: v * 3)(a)
        try:
            jax.jit(lambda v: v - 1,
                    in_shardings=Format(Layout((0, 1)), s))(a)
            err = None
        except ValueError as e:
            err = "does not match the layout" in str(e)
        return np.asarray(out), _m2m(out.format), err

    cpu, metal = _both(run)
    np.testing.assert_array_equal(metal[0], cpu[0])
    assert metal[1:] == cpu[1:]
    assert cpu[2] is True


# --- AUTO: the layouts XLA:CPU picks --------------------------------------

_x2 = np.arange(24, dtype=np.float32).reshape(4, 6)
_s4 = np.arange(16, dtype=np.float32).reshape(4, 4)
_x3 = np.arange(120, dtype=np.float32).reshape(2, 3, 20)
_b3 = np.arange(32, dtype=np.float32).reshape(2, 4, 4)

_a3 = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
_u3 = np.arange(12, dtype=np.float32).reshape(3, 1, 4)
_v4 = np.arange(4, dtype=np.float32)
_v6 = np.arange(6, dtype=np.float32)


def _cond(f, g):
    return lambda x: lax.cond(x[0, 0] > 0, f, g, x)


# Nested calls whose callee arguments are themselves call results: the
# callee frame of `_inner_id` is entered while `_inner_add`'s is still being
# walked, so each frame has to name its own caller (AutoResultOrders
# Frame::parent; a "frame below" rule mapped these through the wrong body).
_inner_add = jax.jit(lambda z: z + 1)
_inner_T = jax.jit(lambda w: w.T * 2)
_inner_id = jax.jit(lambda w: w * 3)
_outer = jax.jit(lambda u: _inner_T(_inner_add(u.T)))
_outer2 = jax.jit(lambda u: _inner_id(_inner_add(u)))
_outer3 = jax.jit(lambda u: _inner_add(_inner_add(u)) * 2)
_barrier = lax.optimization_barrier
_barrier_T = jax.jit(lambda z: _barrier(z.T))
_mlp_x = (np.arange(64 * 48, dtype=np.float32).reshape(64, 48) % 7 - 3) / 5


def _mlp_grad(v):
    """A 2-layer MLP's weight gradient pytree, and its transpose."""
    w1 = jnp.ones((48, 128)) * 0.01
    w2 = jnp.ones((128, 10)) * 0.01

    def loss(p, v):
        return jnp.mean(jax.nn.log_softmax(jnp.tanh(v @ p[0]) @ p[1]))

    g = jax.grad(loss)((w1, w2), v)
    return g, jax.tree.map(lambda a: a.T, g)


# Programs whose AUTO layouts XLA:CPU decides by a rule the plugin models
# (metal_lowering.cc AutoResultOrders).  The probe sets the rules were fitted
# to, and a held-out set, are under logs/jax0120/layouts/round3/autoprobe/;
# logs/jax0120/layouts/round4/autoprobe/README.md has round 4's numbers:
# 3 of 465 fitted-set cases differ from XLA:CPU -- the `cond2(...)` miss
# below (xfailed), and one where XLA:CPU itself raises (an AUTO result next
# to an unconstrained one and an explicit column-major one: it overrides the
# explicit request) -- and 0 of 96 on the round-3 semantics review's
# independent set.  Realistic multi-layer programs still miss: the MLP
# gradient pytree below (xfailed) and a 60-op elementwise chain on a
# transposed value.  A miss reports a different -- self-consistent --
# layout, never a different value.
_AUTO = {
    "T": (lambda x: x.T, [_x2]),
    "T*2": (lambda x: x.T * 2, [_x2]),
    "T+T": (lambda x: x.T + x.T, [_x2]),
    "T+y": (lambda x, y: x.T + y, [_x2, _x2.reshape(6, 4)]),
    "TT": (lambda x: x.T.T, [_x2]),
    "T3": (lambda x: jnp.transpose(x, (2, 0, 1)), [_x3]),
    "T3*3": (lambda x: jnp.transpose(x, (1, 2, 0)) * 3, [_x3]),
    "dot(T)": (lambda x, y: x.T @ y.T, [_s4, _s4]),
    "T(dot)": (lambda x, y: (x @ y).T, [_s4, _s4]),
    "T(bdot)01": (lambda a, b: jnp.einsum("bij,bjk->bik", a, b)
                  .transpose(0, 2, 1), [_b3, _b3]),
    "T(bdot)10": (lambda a, b: jnp.einsum("bij,bjk->bik", a, b)
                  .transpose(1, 0, 2), [_b3, _b3]),
    "T(dot*2)": (lambda x, y: ((x @ y) * 2).T, [_s4, _s4]),
    "T+dot": (lambda x, y: x.T + x @ y, [_s4, _s4]),
    "reshape(T)": (lambda x: x.T.reshape(3, 8), [_x2]),
    "slice(T)": (lambda x: x.T[1:4], [_x2]),
    "T(slice)": (lambda x: x[1:3].T, [_x2]),
    "T(reduce)": (lambda x: jnp.sum(x[None] * 2, 0).T, [_x2]),
    "T(pad)": (lambda x: jnp.pad(x, 1).T, [_x2]),
    "T+const": (lambda x: x.T + jnp.asarray(np.ones((6, 4), np.float32)),
                [_x2]),
    "T+iota": (lambda x: x.T + jnp.arange(24.).reshape(6, 4), [_x2]),
    "sin(T)": (lambda x: jnp.sin(x.T), [_x2]),
    "convert(T)": (lambda x: x.T.astype(jnp.int32), [_x2]),
    "select(T)": (lambda x: jnp.where(x.T > 3, x.T, 0.), [_x2]),
    "clamp(T)": (lambda x: jnp.clip(x.T, 1., 5.), [_x2]),
    "bitcast(T)": (lambda x: jax.lax.bitcast_convert_type(x.T, jnp.int32),
                   [_x2]),
    "two": (lambda x: (x.T, x * 2), [_x2]),
    "wlc": (lambda x: with_layout_constraint(x * 2, Layout((0, 1))), [_x2]),
    "T(wlc)": (lambda x: with_layout_constraint(x, Layout((0, 1))).T, [_x2]),
    "loop(T)": (lambda x: jax.lax.fori_loop(0, 3, lambda i, c: c * 2, x.T),
                [_x2]),
    "nested jit": (lambda x: jax.jit(lambda z: z.T)(x) + 1, [_x2]),
    # a transpose of a dot that XLA cannot fold (both free dims on one side)
    "T(matvec)": (lambda a, v: jnp.einsum("ijk,k->ij", a, v).T, [_a3, _v6]),
    "T(vecmat)": (lambda v, a: jnp.einsum("i,ijk->jk", v, a).T, [_v4, _a3]),
    # transposes that only move unit dims are reshapes; zero-size is folded
    "T(1,5)": (lambda x: x.T, [np.arange(5, dtype=np.float32)[None]]),
    "T(5,1)": (lambda x: x.T, [np.arange(5, dtype=np.float32)[:, None]]),
    "T(x[:1])": (lambda x: x[:1].T, [_x2]),
    "T(1,1,4)": (lambda x: jnp.transpose(x, (2, 0, 1)),
                 [np.arange(4, dtype=np.float32).reshape(1, 1, 4)]),
    "T(2,1,3)": (lambda x: jnp.transpose(x, (2, 0, 1)),
                 [np.arange(6, dtype=np.float32).reshape(2, 1, 3)]),
    "T(0,3)": (lambda x: x.T, [np.zeros((0, 3), np.float32)]),
    # conditionals: the layout the branches agree on
    "cond(T, T*2)": (_cond(lambda t: t.T, lambda t: t.T * 2), [_x2]),
    "cond(T, dot)": (_cond(lambda t: t.T, lambda t: t.T @ jnp.eye(4)), [_x2]),
    "cond(T, const)": (_cond(lambda t: t.T, lambda t: jnp.zeros((6, 4))),
                       [_x2]),
    "cond(T, x)": (_cond(lambda t: t.T, lambda t: t), [_s4]),
    "switch(T, T+1, sin T)": (lambda x: lax.switch(
        jnp.int32(x[0, 0]) % 3,
        [lambda t: t.T, lambda t: t.T + 1, lambda t: jnp.sin(t.T)], x),
        [_x2]),
    # broadcasts of real data take their user's layout
    "T*v": (lambda x, v: x.T * v, [_x2, _v4]),
    "T*v[:,None]": (lambda x, v: x.T * v[:, None], [_x2, _v6]),
    "T-mean(T)": (lambda x: x.T - x.T.mean(1, keepdims=True), [_x2]),
    "T(bcast)": (lambda x: jnp.broadcast_to(x[:, :1], (4, 6)).T, [_x2]),
    "T(bcast*2)": (lambda x: (jnp.broadcast_to(x[:, :1], (4, 6)) * 2).T,
                   [_x2]),
    "T(outer)": (lambda u, w: (u[:, None] * w[None, :]).T, [_v4, _v6]),
    # a value read directly and through other elementwise ops: row-major
    "t*2+t": (lambda x: (lambda t: t * 2 + t)(x.T), [_x2]),
    "(t, t*2)": (lambda x: (lambda t: (t, t * 2))(x.T), [_x2]),
    "(t+1)*(t+2)": (lambda x: (lambda t: (t + 1) * (t + 2))(x.T), [_x2]),
    "silu(T)": (lambda x: jax.nn.silu(x.T), [_x2]),
    "softplus(T)": (lambda x: jax.nn.softplus(x.T), [_x2]),
    "gelu(T)": (lambda x: jax.nn.gelu(x.T), [_x2]),
    "sigmoid(T)": (lambda x: jax.nn.sigmoid(x.T), [_x2]),
    "relu(T)": (lambda x: jax.nn.relu(x.T), [_x2]),
    "log_softmax(T)": (lambda x: jax.nn.log_softmax(x.T, axis=1), [_x2]),
    "erf(T)": (lambda x: jax.scipy.special.erf(x.T), [_x2]),
    "erf(T)*T": (lambda x: (lambda t: jax.scipy.special.erf(t) * t)(x.T),
                 [_x2]),
    "jit where": (lambda x: jax.jit(lambda z: jnp.where(z > 0, z, 0.))(x.T),
                  [_x2]),
    # a branch returning an AUTO parameter as it stands: XLA:CPU lays the
    # PARAMETER out transposed to match the other branch (in AUTO mode);
    # Metal keeps every AUTO parameter row-major -- the known miss
    "cond2(T, y)": (lambda x, y: lax.cond(x[0, 0] > 0, lambda a, b: a.T,
                                          lambda a, b: b, x, y),
                    [_s4, _s4 + 1]),
    "cond2(y*2, T)": (lambda x, y: lax.cond(x[0, 0] > 0, lambda a, b: b * 2,
                                            lambda a, b: a.T, x, y),
                      [_s4, _s4 + 1]),
    # nested calls (see _outer above)
    "outer(T)": (lambda x: _outer(x.T), [_x2]),
    "outer2(T)": (lambda x: _outer2(x.T), [_x2]),
    "outer3(T)": (lambda x: _outer3(x.T), [_x2]),
    # chains of transposes: as the ONE transpose they compose to, which
    # then folds into a dot, moves unit dims or is a bitcast
    "(x@y).T.T": (lambda x, y: (x @ y).T.T, [_s4, _s4]),
    "T(T(bdot)) identity": (lambda a, b: jnp.einsum("bij,bjk->bik", a, b)
                            .transpose(0, 2, 1).transpose(0, 2, 1),
                            [_b3, _b3]),
    "T(T(bdot)) merged folds": (lambda a, b: jnp.einsum(
        "bij,bjk->bik", a, b).transpose(1, 0, 2).transpose(1, 2, 0),
        [_b3, _b3]),
    "T(T(bdot)) merged does not fold": (lambda a, b: jnp.einsum(
        "bij,bjk->bik", a, b).transpose(0, 2, 1).transpose(1, 0, 2),
        [_b3, _b3]),
    "T(T(unit)) bitcast": (lambda x: x.transpose(1, 0, 2).transpose(2, 0, 1),
                           [_u3]),
    "T(T(unit)) unit-only": (lambda x: x.transpose(2, 0, 1)
                             .transpose(1, 0, 2), [_u3]),
    # an optimization barrier: its result is row-major where an op reads
    # it, and keeps its operand's layout where main returns it
    "barrier(T)": (lambda x: _barrier(x.T), [_x2]),
    "barrier(T)*1.5": (lambda x: _barrier(x.T) * 1.5, [_x2]),
    "barrier(T).T": (lambda x: _barrier(x.T).T, [_x2]),
    "barrier(barrier(T))": (lambda x: _barrier(_barrier(x.T)), [_x2]),
    "(barrier(T), barrier(T)*2)": (
        lambda x: (lambda t: (t, t * 2))(_barrier(x.T)), [_x2]),
    "jit(barrier(z.T))": (lambda x: _barrier_T(x), [_x2]),
    "jit(barrier(z.T))*2": (lambda x: _barrier_T(x) * 2, [_x2]),
    # a realistic program the rules still miss (see _AUTO_KNOWN_MISSES)
    "mlp grad": (_mlp_grad, [_mlp_x]),
}

# (name, inout) cases where the plugin is KNOWN to report another layout,
# and why.
_AUTO_KNOWN_MISSES = {
    ("cond2(T, y)", True): "known AUTO miss: XLA:CPU relays an AUTO "
    "parameter a conditional branch returns",
    ("mlp grad", False): "known AUTO miss: a multi-layer gradient pytree "
    "(XLA:CPU lays the weight gradients out column-major and their "
    "transposes row-major; the model gives the opposite)",
    ("mlp grad", True): "known AUTO miss: a multi-layer gradient pytree",
    # the merged transpose (0, 2, 1) of a (3, 1, 4) value moves only the
    # unit dim, which the model calls row-major; XLA:CPU reports (2, 0, 1)
    # -- the same bytes, the unit dim placed most major
    ("T(T(unit)) unit-only", False): "known AUTO miss: where XLA:CPU puts "
    "a unit dim after a transpose chain",
    ("T(T(unit)) unit-only", True): "known AUTO miss: where XLA:CPU puts "
    "a unit dim after a transpose chain",
}


@pytest.mark.parametrize("name,inout", [
    pytest.param(n, io, id=f"{n}-{'inout' if io else 'out'}",
                 marks=[pytest.mark.xfail(
                     strict=True, reason=_AUTO_KNOWN_MISSES[(n, io)])]
                 if (n, io) in _AUTO_KNOWN_MISSES else [])
    for n in _AUTO for io in (False, True)])
def test_auto_layouts_match_cpu(name, inout):
    f, args = _AUTO[name]
    auto = Format(Layout.AUTO)

    def run(b):
        kw = dict(out_shardings=auto)
        if inout:
            kw["in_shardings"] = auto
        c = jax.jit(f, **kw).lower(*args).compile()
        ins = [_m2m(i) for i in c.input_formats[0]]
        outs = [_m2m(o) for o in jax.tree.leaves(
            c.output_formats, is_leaf=lambda t: isinstance(t, Format))]
        dargs = ([jax.device_put(a, i) for a, i in zip(args, c.input_formats[0])]
                 if inout else args)
        res = jax.tree.leaves(c(*dargs))
        return ins, outs, [_m2m(r.format) for r in res], [_host(r) for r in res]

    cpu, metal = _both(run)
    assert metal[0] == cpu[0], "input layouts"
    assert metal[1] == cpu[1], "output layouts"
    assert metal[2] == cpu[2]
    for (mh, ms), (ch, cs) in zip(metal[3], cpu[3]):
        np.testing.assert_allclose(mh, ch, rtol=2e-6, atol=1e-5)
        if mh.size:   # an empty array's strides address nothing
            assert ms == cs


def test_auto_layout_round_trip():
    """layout_test.py test_auto_layout, on a 1x1 mesh against CPU."""
    shape = (128, 128)
    np1 = np.arange(math.prod(shape), dtype=np.int32).reshape(shape)

    def run(b):
        mesh = _mesh(b)
        s1, s2 = NamedSharding(mesh, P("x", "y")), NamedSharding(mesh, P("x"))
        sds1 = jax.ShapeDtypeStruct(shape, np.int32, sharding=s1)
        sds2 = jax.ShapeDtypeStruct(shape, np.int32, sharding=s2)
        apply = jax.jit(lambda x, y: (x.T, y.T),
                        in_shardings=Format(Layout.AUTO),
                        out_shardings=Format(Layout.AUTO)).lower(
                            sds1, sds2).compile()
        arg_formats, kw = apply.input_formats
        assert not kw
        init = jax.jit(lambda x, y: (x * 2, y * 2),
                       out_shardings=arg_formats).lower(sds1, sds2).compile()
        a1, a2 = jax.device_put(np1, s1), jax.device_put(np1, s2)
        with jtu.count_aot_jit_cpp_cache_miss() as init_count:
            init_out = init(a1, a2)
            init(a1, a2)
        with jtu.count_aot_jit_cpp_cache_miss() as apply_count:
            apply_out = apply(*init_out)
            apply(*init_out)
        assert [o.format for o in init_out] == list(init.output_formats)
        assert [o.format for o in apply_out] == list(apply.output_formats)
        return ([_m2m(f) for f in arg_formats],
                [_m2m(f) for f in apply.output_formats],
                [_m2m(o.format) for o in init_out],
                init_count(), apply_count(),
                [np.asarray(o) for o in apply_out])

    cpu, metal = _both(run)
    assert metal[:5] == cpu[:5]
    for g in metal[5]:
        np.testing.assert_array_equal(g, (np1 * 2).T)


def test_concrete_layout_scenarios():
    """The 2x2-mesh tests of layout_test.py that set or pass a concrete
    layout, ported to a 1x1 mesh: every format and value vs CPU."""
    def run(b):
        mesh = _mesh(b)
        s = NamedSharding(mesh, P("x"))
        np_inp = np.arange(16 * 128).reshape(16, 128)
        arr = jax.device_put(np_inp, s)
        dll = Layout(major_to_minor=(0, 1))
        rec = {}
        # test_wsc_concrete_layout (+ bf16)
        for dt in (np.int32, jnp.bfloat16):
            a = jax.device_put(np_inp.astype(dt), s)
            out = jax.jit(lambda x: jax.lax.with_sharding_constraint(
                x.T, Format(dll, s)))(a)
            rec[f"wsc {dt}"] = (_m2m(out.format), out.format == a.format,
                                np.asarray(out).astype(np.float32).sum())
        # test_concrete_layout_jit
        out = jax.jit(lambda x: x.T, out_shardings=Format(dll, s))(arr)
        rec["concrete jit"] = (_m2m(out.format), _host(out)[1])
        # test_concrete_layout_in_shardings
        out = jax.jit(lambda x: x.T, in_shardings=Format(dll, s),
                      out_shardings=Format(Layout.AUTO))(arr)
        rec["concrete in"] = (_m2m(out.format), _host(out)[1])
        # test_device_put_user_concrete_layout_multi_device
        cf = Format(Layout(major_to_minor=(1, 0)), s)
        outs = [jax.device_put(arr, cf)]
        with jax.set_mesh(mesh):
            outs += [jax.device_put(arr, cf),
                     jax.device_put(jnp.asarray(np_inp), cf),
                     jax.device_put(np_inp, cf)]
        rec["device_put"] = [(_m2m(o.format), _host(o)[1]) for o in outs]
        for o in outs:
            np.testing.assert_array_equal(np.asarray(o), np_inp)
        # test_device_put_concrete_layout / test_layout_on_sds
        col = jax.jit(lambda x: x * 2, out_shardings=Format(Layout.AUTO)
                      ).lower(arr).compile().output_formats
        o = jax.device_put(np_inp, col)
        sds = jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=col)
        af, _ = jax.jit(lambda x: x * 2).lower(sds).compile().input_formats
        rec["sds"] = (_m2m(col), o.format == col, af[0] == col)
        # test_eval_shape_format
        l = Format(dll, s)
        rec["eval_shape"] = jax.eval_shape(
            jax.jit(lambda x: x * x, in_shardings=l, out_shardings=l),
            jax.device_put(np_inp, l)).format == l
        # test_cpp_layout_cache_miss
        a2 = jax.device_put(np_inp, Format(Layout(major_to_minor=(1, 0)), s))
        f = jax.jit(lambda x: x @ x.T)
        with jtu.count_pjit_cpp_cache_miss() as count:
            r1, r2 = f(arr), f(a2)
        np.testing.assert_array_equal(np.asarray(r1), np.asarray(r2))
        rec["cache miss"] = count()
        # test_make_array_from_callback
        fmt = jax.jit(lambda x: x * 2).lower(
            jax.ShapeDtypeStruct((8, 2), np.int32, sharding=s)
        ).compile().output_formats
        src = np.arange(16, dtype=np.int32).reshape(8, 2)
        m = jax.make_array_from_callback((8, 2), fmt, lambda idx: src[idx])
        rec["callback"] = (m.format == fmt, np.asarray(m).tolist())
        return rec

    cpu, metal = _both(run)
    assert metal == cpu


@pytest.mark.parametrize("variant", ["identity", "matching", "auto_out",
                                     "default_out"])
def test_donation_with_layouts(variant):
    np_inp = np.arange(128 * 16).reshape(128, 16)

    def run(b):
        s = NamedSharding(_mesh(b), P("x", "y"))
        l = Format(Layout(major_to_minor=(0, 1)), s)
        lc = Format(Layout(major_to_minor=(1, 0)), s)
        if variant == "identity":
            arr = jax.device_put(np_inp, lc)
            f = jax.jit(lambda x: x, in_shardings=lc, donate_argnums=0)
        elif variant == "matching":
            arr = jax.device_put(np_inp, lc)
            f = jax.jit(lambda x: x * x, in_shardings=lc, out_shardings=lc,
                        donate_argnums=0)
        elif variant == "auto_out":
            arr = jax.device_put(np_inp, s)
            f = jax.jit(lambda x: x.T * 2, out_shardings=Format(Layout.AUTO),
                        donate_argnums=0)
        else:
            arr = jax.device_put(np_inp, s)
            f = jax.jit(lambda x: x * 2, out_shardings=l, donate_argnums=0)
        text = f.lower(arr).as_text()
        out = f(arr)
        return (arr.is_deleted(), "tf.aliasing_output" in text,
                _m2m(out.format), _host(out)[1], np.asarray(out))

    cpu, metal = _both(run)
    assert metal[:4] == cpu[:4]
    np.testing.assert_array_equal(metal[4], cpu[4])


def test_memory_kinds_keep_layout():
    """device <-> pinned_host copies of a laid-out array (test_valid_layout_
    after_copy_across_memories, which upstream runs on TPU only)."""
    x = np.arange(128 * 8, dtype=np.float32).reshape(128, 8)
    dll = Layout(major_to_minor=(1, 0))

    def run(b):
        mesh = _mesh(b)
        rec = []
        for src, dst in [("device", "pinned_host"), ("pinned_host", "device")]:
            ss = NamedSharding(mesh, P(), memory_kind=src)
            ds = NamedSharding(mesh, P(), memory_kind=dst)
            a = jax.device_put(x, Format(dll, ss))
            c = jax.device_put(a, ds)
            can = jax.device_put(x, Format(dll, ds))
            rec.append((_m2m(a.format), _m2m(c.format), _m2m(can.format),
                        c.sharding.memory_kind, _host(c)[1]))
            np.testing.assert_array_equal(np.asarray(c), x)
        return rec

    # jaxlib 0.12.1's CPU refuses the pinned_host -> device copy of a laid-out
    # array ("UNIMPLEMENTED: Unsupported layout used for PjRt CPU buffers:
    # {0,1:S(5)}", first-contact cpu-layout-probe.txt) where 0.12.0.1's ran
    # it; Metal keeps running it.  Not followed (refusing a copy that works
    # is no parity worth having): Metal is held to CPU where CPU answers, and
    # to the 0.12.0.1 CPU's answer -- the same layouts, the values -- where it
    # no longer does.
    cpu = []
    with jax.default_device(_dev("cpu")):
        try:
            cpu = run("cpu")
        except jax.errors.JaxRuntimeError as e:
            assert "Unsupported layout used for PjRt CPU buffers" in str(e)
    with jax.default_device(_dev("metal")):
        metal = run("metal")
    if cpu:
        assert metal == cpu
    else:
        for a, c, can, kind, _ in metal:
            assert a == c == can == (1, 0), metal
        assert [r[3] for r in metal] == ["pinned_host", "device"]


# --- the compiled text's entry layout ----------------------------------------

def _entry(text):
    """The `entry_computation_layout={...}` of an HLO module's text."""
    key = "entry_computation_layout={"
    i = text.find(key)
    assert i >= 0, text[:400]
    j, depth = i + len(key), 1
    while depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + len(key):j - 1]


def test_compiled_text_reports_layouts():
    x = np.arange(24, dtype=np.float32).reshape(4, 6)

    def run(b):
        s = SingleDeviceSharding(_dev(b))
        c = jax.jit(lambda v, w: (v.T * 2, v + w),
                    in_shardings=(Format(Layout((1, 0)), s), Format()),
                    out_shardings=(Format(Layout((0, 1)), s),
                                   Format(Layout.AUTO))).lower(x, x).compile()
        return _entry(c.as_text())

    cpu, metal = _both(run)
    # The first result asked for {0,1}.  XLA:CPU 0.12.0.1 reported it; 0.12.1's
    # reports {1,0} -- it no longer honours a requested non-default output
    # layout (first-contact cpu-layout-probe.txt).  Not followed: Metal hands
    # back the layout the program asked for, as 0.12.0.1's CPU did; every
    # other field must equal CPU's.
    want = "(f32[4,6]{0,1}, f32[4,6]{1,0})->(f32[6,4]{0,1}, f32[4,6]{1,0})"
    assert metal == want, (metal, cpu)
    assert cpu in (want, want.replace("f32[6,4]{0,1}", "f32[6,4]{1,0}")), cpu


def test_compiled_text_with_shardy_and_host_memory():
    """layout_test.py test_host_auto_layout's assertions, at a small shape: a
    program with sdy ops still has a text view (it had none before), and an
    AUTO pinned_host result reports its layout and the host memory space."""
    shape = (5, 2, 4, 8, 3)
    with jax.default_device(_dev("metal")):
        mesh = jax.sharding.Mesh(np.array([_dev("metal")]), ("data",))
        host = NamedSharding(mesh, P()).with_memory_kind("pinned_host")
        hf = Format(Layout((0, 1, 4, 3, 2)), host)
        inner = jax.jit(lambda y: with_layout_constraint(y * 2, hf.layout),
                        out_shardings=hf)
        outer = jax.jit(lambda y: inner(y),
                        out_shardings=Format(Layout.AUTO, host))
        x = jnp.ones(shape, jnp.float32)
        compiled = outer.lower(x).compile()
        text = compiled.as_text()
        assert text is not None
        m = re.search(r"->\s*f32\[5,2,4,8,3\]\{([^}]+)\}", text)
        assert m, text[:600]
        assert "2,3,4,1,0" in m.group(1) and "S(5)" in m.group(1)
        out = compiled(x)
        assert _m2m(out.format) == (0, 1, 4, 3, 2)
        assert out.sharding.memory_kind == "pinned_host"
        np.testing.assert_array_equal(np.asarray(out), np.full(shape, 2.0))
        # and any sharding-constrained program has a text view now
        s = NamedSharding(mesh, P())
        t = jax.jit(lambda v: jax.lax.with_sharding_constraint(v * 3, s)
                    ).lower(x).compile().as_text()
        assert t is not None and "multiply" in t


# --- compile-option layouts (a PJRT caller that is not jax) -----------------


def _lowered_bytes(f, *args):
    buf = io.BytesIO()
    jax.jit(f).lower(*args).compiler_ir().operation.write_bytecode(buf)
    return buf.getvalue()


_F32 = np.dtype(np.float32)


@pytest.mark.parametrize("case", ["args", "args+result", "result-only"])
def test_compile_option_layouts(case):
    """CompileOptions.argument_layouts / ExecutableBuildOptions.result_layout
    follow XLA:CPU's rule: argument layouts given -> they and result_layout
    (else the default) decide; result_layout alone is ignored."""
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    code = _lowered_bytes(lambda a, b: (a.T * 2, a + b), x, x)
    arg_m2m = [(1, 0), None] if case != "result-only" else [None, None]

    def options():
        o = xc.CompileOptions()
        if case != "result-only":
            o.argument_layouts = [xc.Shape.array_shape(_F32, (3, 4), (0, 1)),
                                  xc.Shape.array_shape(_F32, (3, 4))]
        if case in ("args+result", "result-only"):
            o.executable_build_options.result_layout = xc.Shape.tuple_shape(
                [xc.Shape.array_shape(_F32, (4, 3), (0, 1)),
                 xc.Shape.array_shape(_F32, (3, 4), (0, 1))])
        return o

    def run(b):
        d = _dev(b)
        exe = d.client.compile_and_load(code, [d], options())
        params = [str(l) for l in exe.get_parameter_layouts()]
        outs = [str(l) for l in exe.get_output_layouts()]
        # Arguments in the layouts the executable takes: XLA:CPU reads a
        # buffer's bytes AS the parameter's layout and does not check (a
        # mismatched one computes on reinterpreted bytes there; here values
        # are logical, so it would compute the right thing -- not a parity
        # point, and jax always relays first).
        args = [jax.device_put(x, Format(Layout(m), SingleDeviceSharding(d)))
                if m else jax.device_put(x, d) for m in arg_m2m]
        res = exe.execute(args)
        return params, outs, [_host(r) for r in res]

    cpu, metal = _both(run)
    assert metal[0] == cpu[0] and metal[1] == cpu[1], (metal[:2], cpu[:2])
    for (mh, ms), (ch, cs) in zip(metal[2], cpu[2]):
        np.testing.assert_array_equal(mh, ch)
        assert ms == cs
    np.testing.assert_array_equal(metal[2][0][0], x.T * 2)


def test_compile_option_layouts_wrong_count():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    code = _lowered_bytes(lambda a, b: a + b, x, x)
    d = _dev("metal")
    o = xc.CompileOptions()
    o.argument_layouts = [xc.Shape.array_shape(_F32, (3, 4), (0, 1))]
    with pytest.raises(Exception, match="CompileOptions specify 1 argument"):
        d.client.compile_and_load(code, [d], o)


# --- what declines -----------------------------------------------------------


def test_tiled_layout_declines_by_name():
    x = np.arange(64 * 256, dtype=np.float32).reshape(64, 256)
    d = _dev("metal")
    tiled = Layout(major_to_minor=(0, 1), tiling=((8, 128),))
    with pytest.raises(Exception, match="(?i)tiling|tile"):
        jax.jit(lambda v: v * 2, out_shardings=Format(
            tiled, SingleDeviceSharding(d))).lower(x).compile()


def test_default_program_text_entry_layout():
    """No layout asked for, a transposed result: the compiled text's entry
    layout is the executable's own -- row-major, as on CPU.  (Before the
    executable wrote its entry layout, the text carried the StableHLO
    converter's guess, `f32[6,4]{0,1}`: a layout the result never had.)"""
    x = np.arange(24, dtype=np.float32).reshape(4, 6)

    def run(b):
        with jax.default_device(_dev(b)):
            c = jax.jit(lambda v: (v.T * 2, jnp.sin(v))).lower(x).compile()
            return _entry(c.as_text()), [_m2m(o) for o in c.output_formats]

    cpu, metal = _both(run)
    assert metal == cpu, (metal, cpu)
    assert "f32[6,4]{1,0}" in metal[0]


def test_default_layouts_unchanged():
    """No layout asked for: everything reports the dense row-major default
    (the path every ordinary program takes)."""
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

    def run(b):
        c = jax.jit(lambda v: (v.transpose(2, 0, 1) * 2, v + 1)
                    ).lower(x).compile()
        out = c(x)
        return ([_m2m(i) for i in c.input_formats[0]],
                [_m2m(o) for o in c.output_formats],
                [_m2m(o.format) for o in out], [_host(o)[1] for o in out])

    cpu, metal = _both(run)
    assert metal == cpu
    assert metal[1] == [(0, 1, 2), (0, 1, 2)]
