"""MLX array LAYOUT metadata after a bitcast view or a reshape, Metal against
the CPU backend, bit for bit.

An MLX array carries, next to its shape and strides, contiguity FLAGS
(row_contiguous, col_contiguous, contiguous) that kernels trust instead of
the strides: a binary op on two arrays that are both row- or both
col-contiguous walks both buffers flat, in memory order (VectorVector),
and so do `where` (VectorVectorVector) and mx::compile'd elementwise
kernels whose non-scalar inputs are all col-contiguous; a unary op copies
its input's strides AND flags to its output.  Two MLX v0.32.0 producers left
stale flags behind (fixed upstream in v0.32.4, #4588 and #4589; on the
v0.32.0 fork they were backports 0012/0013, and the fork now carries only
0012's test, notes/patches/28-view-contiguity-flags.patch):

* `View` (ml-explore/mlx#4588).  A view to a NARROWER type grows the last
  axis, but kept the input's flags.  metaljax's narrowing
  `bitcast_convert_type` is `view(expand_dims(x, -1))` (runtime/ops_shape.cc
  kBitcastConvert), and `x` keeps col_contiguous through the unit axis: so
  the bitcast of every array with at most one non-unit dimension (a 1-D
  array, (1, n), (n, 1) -- row AND col contiguous) or of a transpose (col
  contiguous) was a (..., k) array flagged col-contiguous whose strides are
  not col major (row major for a vector, neither for a transpose).  Paired element-wise with a genuinely
  col-contiguous array of the same shape (`y.T`, a reversed transpose), the
  pairing was flat: `bitcast(x, uint8) + y.T` was wrong in every element
  but the diagonal of the two layouts.
* `shared_buffer_reshape` (ml-explore/mlx#4589).  A reshape that shares a
  NON-row-contiguous array's buffer kept its flags: `x.T.reshape(b, a//2, 2)`
  (strides (1, 2b, b)) stayed col-contiguous -- no bitcast needed.

The consumers that read the stale flag are the flat pairings (add, maximum,
where, a unary op's output, astype -- which also keeps strides and flags --
an mx::compile'd chain with no splat constant, argsort of such a pairing,
and a scan over such a result); those are the "STALE" cases below.
Everything that reads STRIDES is right even unfixed and is held here as a
control: reductions over each axis, matmul, transpose (which recomputes the
flags), a reshape that copies, a pairing with a row-major operand, a pairing
of two views with IDENTICAL layouts (their strides agree, so a flat walk is
right too; with correct flags they take the strided kernel instead), a fused
chain WITH a splat constant (the plugin's broadcast constant is a non-scalar
input that is neither row nor col contiguous, so the compiled kernel takes
its strided path), host reads, identity and duplicated outputs,
device_put(may_alias=False), a scan over the view itself (msl_scan's inputs
are made row-contiguous).

The NEXT program.  An output that is not row contiguous is materialized at
the output (fresh flags), so a later program reading it is a control.  A
row-contiguous view -- of a vector, (1, n), (n, 1) -- is handed out as the
MLX array itself, stale flag and all, when the program is its sole holder:
"next: o + col" reads it in the next program and is STALE for those views.
The view's source here is an intermediate (`prod(x) ^ c`).  When the view
shares an ARGUMENT's storage instead, main since cf79b7a copies it at the
output (DealiasOutputs: XLA's no-alias contract), which refreshes the flags:
"next(arg): o + col" is a control there ("control-dealiased": it was stale
before cf79b7a, on the dd7c167 tree).

Plugin paths that hand the stale-flagged array through unchanged are
producers of their own: a bitcast carried through a `lax.fori_loop` or
returned by a `lax.cond` (control flow does not copy), and the bitcast of a
unit column sliced from a transpose (`x.T[:, 1:2]`, a row-major (b, 1, k)
view flagged col contiguous).  After a cond even the fused chain with splat
constants pairs the view flat.

Widening and same-width bitcasts never had stale flags (a widening view
needs a row-contiguous input; a same-width one keeps the layout) -- except a
same-width view OF a narrowing one, which inherits its stale flag.
ml-explore/mlx#4587 (a size-1 last axis with a non-unit stride viewed
narrower) is backported too (0011-view-last-axis-stride.patch) but metaljax
cannot reach it: the plugin's narrowing view always splits a fresh stride-1
unit axis -- its cases are controls.

Not covered here: an XOR-carrying scan over uint8 rows is wrong on Metal for
an unrelated reason (the msl_scan kernel, owned by the mslbits item), so the
scans below accumulate with `+`; a bfloat16 `where` flushes subnormals and
canonicalizes NaN payloads on Metal for any layout (the FTZ/NaN category),
so its bfloat16 values are normal and finite.  The other MLX wrong-result
fixes the fork carries with these live in test_mlx_fixes.py.
"""

import os
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax


SMALL = (8, 16)          # (a, b) of the uint32 source
LARGE = (1024, 2304)     # 9.4 MB of uint32

_UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
bc = lax.bitcast_convert_type


def _dev(backend):
    return jax.devices(backend)[0]


def _bits(a):
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype == np.bool_:
        return a
    return a.view(_UINT[a.dtype.itemsize])


def _u32(shape, salt=0):
    n = int(np.prod(shape))
    return ((np.arange(n, dtype=np.uint64) + salt) * 2654435761 % (1 << 32)
            ).astype(np.uint32).reshape(shape)


def _small_ints(shape, dt, salt=0, mod=251):
    n = int(np.prod(shape))
    return ((np.arange(n) * 7 + salt) % mod).astype(dt).reshape(shape)


def _rev(t):
    return jnp.transpose(t, tuple(range(t.ndim))[::-1])


def _slug(s):
    s = (s.replace("->", " to ").replace("+", " plus ").replace("^", " xor ")
         .replace("~", "not ").replace("*", " x ").replace("2**", "2e"))
    return re.sub(r"[^A-Za-z0-9.]+", "_", s).strip("_")


# --- the layouts fed to the bitcast ------------------------------------------

# name -> (fn(x, a, b) -> uint32 array, does the narrowing view of it carry a
# stale col_contiguous flag unfixed?).  `x` is the (a, b) uint32 parameter.
_PRODUCERS = {
    "vector": (lambda x, a, b: x.reshape(-1), True),
    "row (1,n)": (lambda x, a, b: x.reshape(1, -1), True),
    "col (n,1)": (lambda x, a, b: x.reshape(-1, 1), True),
    "transpose": (lambda x, a, b: x.T, True),
    "reversed 3-D transpose": (
        lambda x, a, b: jnp.transpose(x.reshape(a, 2, b // 2), (2, 1, 0)), True),
    "op on a transpose": (lambda x, a, b: x.T ^ jnp.uint32(0x5A5A5A5A), True),
    "reshape of a transpose": (lambda x, a, b: x.T.reshape(b, a // 2, 2), True),
    "row-major": (lambda x, a, b: x, False),
    "row-stepped slice": (lambda x, a, b: x[::2], False),
    "column-stepped slice": (lambda x, a, b: x[:, ::2], False),
    "row broadcast": (lambda x, a, b: jnp.broadcast_to(x[:1], (a, b)), False),
}

# Producers whose bitcast crosses a plugin path before the consumer reads it:
# name -> (fn(x, a, b, dt) -> the narrowed array, stale unfixed?).  A
# while-loop carry and a cond result hand the stale-flagged MLX array through
# unchanged (control flow, not a copy), and the bitcast of a unit column
# sliced from a transpose is a row-major (b, 1, k) view flagged col
# contiguous.  Paired with the in-program consumers only (no next-program
# forms).  After a cond, even the compiled chain with splat constants pairs
# the view flat (measured: wrong unfixed, right fixed), so that consumer is
# STALE there (_EXTRA_STALE).
_VIEW_PRODUCERS = {
    "fori carry bc(x.T)": (lambda x, a, b, dt: lax.fori_loop(
        0, 3, lambda i, c: c, bc(x.T, dt)), True),
    "cond bc(x.T)": (lambda x, a, b, dt: lax.cond(
        x[0, 0] > 7, lambda: bc(x.T, dt), lambda: bc(x.T ^ jnp.uint32(1), dt)), True),
    "x.T[:, 1:2]": (lambda x, a, b, dt: bc(x.T[:, 1:2], dt), True),
}
_EXTRA_STALE = {("cond bc(x.T)", "compiled (r ^ col) * 3 + 1")}

# name -> (fn(r, colp, rowp, cond, r2), reads the stale flag?).  `r` is the
# bitcast, `colp` a col-contiguous array of r's shape (the reversed transpose
# of a row-major one), `rowp` a row-major one, `cond` a col-contiguous bool,
# `r2` a second bitcast with r's exact layout (the same producer applied to
# another argument).
_CONSUMERS = {
    "r + col": (lambda r, c, w, m, r2: r + c, True),
    "maximum(r, col)": (lambda r, c, w, m, r2: jnp.maximum(r, c), True),
    "where(col cond, r, col)": (lambda r, c, w, m, r2: jnp.where(m, r, c), True),
    "~r + col": (lambda r, c, w, m, r2: ~r + c, True),
    "astype(r) + astype(col)": (
        lambda r, c, w, m, r2: r.astype(jnp.float32) + c.astype(jnp.float32), True),
    "compiled (r + col) + (r ^ col)": (
        lambda r, c, w, m, r2: (r + c) + (r ^ c), True),
    "scan over r + col": (lambda r, c, w, m, r2: lax.scan(
        lambda acc, row: (acc + row, acc), jnp.zeros((r.size // 64,), r.dtype),
        (r + c).reshape(64, -1)), True),
    # controls: strides, not flags
    "r + row-major": (lambda r, c, w, m, r2: r + w, False),
    "r ^ r2 (same layout)": (lambda r, c, w, m, r2: r ^ r2, False),
    "compiled (r + r2) + (r ^ r2) (same layout)": (
        lambda r, c, w, m, r2: (r + r2) + (r ^ r2), False),
    "compiled (r ^ col) * 3 + 1": (lambda r, c, w, m, r2: (r ^ c) * 3 + 1, False),
    "transpose(r) + transpose(col)": (
        lambda r, c, w, m, r2: jnp.transpose(r) + jnp.transpose(c), False),
    "reshape(r, -1)": (lambda r, c, w, m, r2: r.reshape(-1) + 0, False),
    "sum over each axis": (lambda r, c, w, m, r2: tuple(
        jnp.sum(r.astype(jnp.uint32), axis=i) for i in range(r.ndim)), False),
    "matmul": (lambda r, c, w, m, r2: jnp.einsum(
        "...k,kn->...n", (r % 16).astype(jnp.float32),
        jnp.arange(3.0 * r.shape[-1]).reshape(r.shape[-1], 3)), False),
    "scan over r": (lambda r, c, w, m, r2: lax.scan(
        lambda acc, row: (acc + row, acc), jnp.zeros((r.size // 64,), r.dtype),
        r.reshape(64, -1)), False),
    "host": (lambda r, c, w, m, r2: r, False),
    "(r, r)": (lambda r, c, w, m, r2: (r, r), False),
}

# consumers that take the view as a PROGRAM OUTPUT and read it in the next
# program (module docstring).  The view's source is an intermediate, except
# for "next(arg)", whose source is the argument itself.
_NEXT = ["next: o + col", "next: identity", "device_put(may_alias=False)",
         "device_put(may_alias=False) + col", "next(arg): o + col"]
_ROW_VIEW = ("vector", "row (1,n)", "col (n,1)")   # views that are row contiguous
_SALT = jnp.uint32(0x01010101)


def _partner_sources(shape, dt, backend):
    """Row-major device arrays from which the consumer program builds its
    partners: a program ARGUMENT is dense row-major in MLX (outputs are
    materialized), so a col-contiguous partner has to be a transpose taken
    inside the program that pairs it."""
    d = _dev(backend)
    return (jax.device_put(_small_ints(shape[::-1], dt, 3), d),
            jax.device_put(_small_ints(shape, dt, 5), d),
            # a bool ARGUMENT: a condition computed with a splat constant
            # (`% 3 == 0`) would fuse with the select into a compiled
            # kernel that takes its strided path
            jax.device_put(_small_ints(shape[::-1], np.uint8, 1) % 3 == 0, d))


def _run(backend, producer, consumer, dt, size):
    a, b = size
    d = _dev(backend)
    if producer in _VIEW_PRODUCERS:
        vprod = _VIEW_PRODUCERS[producer][0]
        view = lambda x: vprod(x, a, b, dt)   # noqa: E731
    else:
        prod = _PRODUCERS[producer][0]
        view = lambda x: bc(prod(x, a, b), dt)   # noqa: E731
    with jax.default_device(d):
        x = jax.device_put(_u32((a, b)), d)
        x2 = jax.device_put(_u32((a, b), 11), d)
        shape = jax.eval_shape(view, x).shape
        zc, rowp, zm = _partner_sources(shape, dt, backend)
        if consumer in _CONSUMERS:
            f = _CONSUMERS[consumer][0]
            out = jax.jit(lambda x, x2, zc, w, zm: f(
                view(x), _rev(zc), w, _rev(zm), view(x2)))(x, x2, zc, rowp, zm)
        else:
            if consumer == "next(arg): o + col":
                o = jax.jit(view)(x)
            else:
                o = jax.jit(lambda x: bc(prod(x, a, b) ^ _SALT, dt))(x)
            if consumer in ("next: o + col", "next(arg): o + col"):
                out = jax.jit(lambda o, zc: o + _rev(zc))(o, zc)
            elif consumer == "next: identity":
                out = jax.jit(lambda o: o)(o)
            elif consumer == "device_put(may_alias=False)":
                out = jax.device_put(o, may_alias=False)
            else:
                out = jax.jit(lambda o, zc: o + _rev(zc))(
                    jax.device_put(o, may_alias=False), zc)
        return [_bits(v) for v in jax.tree.leaves(out)]


def _compare(label, cpu, metal):
    assert len(cpu) == len(metal), label
    for i, (w, g) in enumerate(zip(cpu, metal)):
        assert g.shape == w.shape, f"{label} output {i}: {g.shape} vs {w.shape}"
        bad = int(np.sum(g != w))
        assert bad == 0, f"{label} output {i}: {bad} of {w.size} elements differ"


_FEW = ("vector", "transpose", "reshape of a transpose", "row-major")


def _kind(producer, consumer):
    p_stale = (_VIEW_PRODUCERS if producer in _VIEW_PRODUCERS else _PRODUCERS)[producer][1]
    if consumer in _CONSUMERS:
        if (producer, consumer) in _EXTRA_STALE:
            return "STALE"
        return "STALE" if p_stale and _CONSUMERS[consumer][1] else "control"
    if p_stale and producer in _ROW_VIEW:
        if consumer == "next: o + col":
            return "STALE"
        if consumer == "next(arg): o + col":
            return "control-dealiased"
    return "control"


def _cases():
    # every producer to uint8 (small); a few to uint16 (small) and > 8 MB
    for size, dt in ((SMALL, jnp.uint8), (SMALL, jnp.uint16), (LARGE, jnp.uint8)):
        for p in _PRODUCERS:
            if (size == LARGE or dt == jnp.uint16) and p not in _FEW:
                continue
            for c in list(_CONSUMERS) + _NEXT:
                tag = "large" if size == LARGE else "small"
                yield pytest.param(
                    p, c, dt, size,
                    id=f"{tag}-u32to{jnp.dtype(dt).name}-{_slug(p)}-{_slug(c)}-{_kind(p, c)}")
    for size in (SMALL, LARGE):
        for p in _VIEW_PRODUCERS:
            for c in _CONSUMERS:
                tag = "large" if size == LARGE else "small"
                yield pytest.param(
                    p, c, jnp.uint8, size,
                    id=f"{tag}-u32touint8-{_slug(p)}-{_slug(c)}-{_kind(p, c)}")


@pytest.mark.parametrize("producer,consumer,dt,size", list(_cases()))
def test_narrowing_bitcast_layout(producer, consumer, dt, size):
    cpu = _run("cpu", producer, consumer, dt, size)
    metal = _run("metal", producer, consumer, dt, size)
    _compare(f"{producer} / {consumer}", cpu, metal)


# --- other element types, chains and call forms -------------------------------

def _bf16_normal_u32(shape, salt):
    """uint32 words whose two bfloat16 halves are both normal and finite."""
    n = int(np.prod(shape))
    i = np.arange(2 * n, dtype=np.uint64) + salt
    half = (((i * 40503) % 2 << 15) | ((i * 2654435761 % 200 + 20) << 7)
            | (i * 7 % 128)).astype(np.uint32)
    return (half[0::2] | (half[1::2] << 16)).reshape(shape)


def _variant(form, size):
    """(fn, args, donate): one program, its numpy arguments."""
    a, b = size
    x = _u32((a, b))
    z8 = _small_ints((4, a, b), np.uint8, 3)          # _rev(z8) is (b, a, 4) col
    if form == "i32->i8 bitcast(x.T) + col":
        return (lambda x, z: bc(x.T, jnp.int8) + _rev(z),
                (x.view(np.int32), _small_ints((4, a, b), np.int8, 3, 127)), ())
    if form == "u16->u8 bitcast(vector) + y.T":
        return (lambda v, y: bc(v, jnp.uint8) + y.T,
                (_small_ints((a * b,), np.uint16, 1, 65521),
                 _small_ints((2, a * b), np.uint8, 2)), ())
    if form == "f32->bf16 where(col cond, bitcast(x.T), col)":
        xf = _bf16_normal_u32((a, b), 1).view(np.float32)
        zb = _bf16_normal_u32((a, b), 7).view(np.float32).view(jnp.bfloat16).reshape(2, a, b)
        m = _small_ints((2, a, b), np.uint8, 7) % 3 == 0
        return (lambda x, z, m: jnp.where(_rev(m), bc(x.T, jnp.bfloat16), _rev(z)),
                (xf, zb, m), ())
    if form == "same width after narrow: bitcast(bitcast(x.T, u8), i8) + col":
        return (lambda x, z: bc(bc(x.T, jnp.uint8), jnp.int8) + _rev(z),
                (x, _small_ints((4, a, b), np.int8, 3, 127)), ())
    if form == "argsort(bitcast(x.T) ^ col)":
        return (lambda x, z: jnp.argsort(bc(x.T, jnp.uint8) ^ _rev(z), axis=1, stable=True),
                (x, z8), ())
    if form == "min(max(bitcast(x.T), col), col2)":
        return (lambda x, z, z2: jnp.minimum(jnp.maximum(bc(x.T, jnp.uint8), _rev(z)), _rev(z2)),
                (x, z8, _small_ints((4, a, b), np.uint8, 11)), ())
    if form == "donated x: bitcast(x.T) + col":
        # the second output has x's aval, so the donation is usable (XLA may
        # write it into x's buffer, which the view reads)
        return (lambda x, z: (bc(x.T, jnp.uint8) + _rev(z), x ^ jnp.uint32(0x00FF00FF)),
                (x, z8), (0,))
    if form == "donated y: bitcast(vector) + y.T":
        return (lambda x, y: bc(x.reshape(-1), jnp.uint8) + y.T,
                (x, _small_ints((4, a * b), np.uint8, 4)), (1,))
    if form == "reshape(bitcast(x.T), (b/2, 2, a, 4)) + col":
        return (lambda x, z: jnp.reshape(bc(x.T, jnp.uint8), (b // 2, 2, a, 4))
                + _rev(z.reshape(4, a, 2, b // 2)), (x, z8), ())
    raise KeyError(form)


_VARIANTS = [
    "i32->i8 bitcast(x.T) + col",
    "u16->u8 bitcast(vector) + y.T",
    "f32->bf16 where(col cond, bitcast(x.T), col)",
    "same width after narrow: bitcast(bitcast(x.T, u8), i8) + col",
    "argsort(bitcast(x.T) ^ col)",
    "min(max(bitcast(x.T), col), col2)",
    "donated x: bitcast(x.T) + col",
    "donated y: bitcast(vector) + y.T",
    "reshape(bitcast(x.T), (b/2, 2, a, 4)) + col",
]


@pytest.mark.parametrize("size", [SMALL, LARGE], ids=["small", "large"])
@pytest.mark.parametrize("form", [pytest.param(f, id=f"{_slug(f)}-STALE") for f in _VARIANTS])
def test_narrowing_bitcast_variants(form, size):
    f, args, donate = _variant(form, size)
    outs = {}
    for b in ("cpu", "metal"):
        d = _dev(b)
        with jax.default_device(d), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outs[b] = [_bits(v) for v in jax.tree.leaves(
                jax.jit(f, donate_argnums=donate)(*[jax.device_put(v, d) for v in args]))]
        if donate:
            # the donation must be usable, or the case is the undonated one
            unusable = [str(w.message) for w in caught if "not usable" in str(w.message)]
            assert not unusable, unusable
    _compare(form, outs["cpu"], outs["metal"])


# --- widening and same-width bitcasts: never stale (controls) ----------------

def _wide_run(backend, form, size):
    a, b = size
    d = _dev(backend)
    z = jax.device_put(_small_ints((4, b, a), np.uint8, 9), d)
    zr = jax.device_put(_small_ints((a, b, 4), np.uint8, 2), d)
    x = jax.device_put(_u32((a, b)), d)
    q = jax.device_put(_u32((b, a), 13), d)      # q.T, taken in the program, is col
    fs = {
        "widen row-major + col": lambda z, zr, x, c: bc(zr, jnp.uint32) + c,
        "widen reversed transpose + col": lambda z, zr, x, c: bc(
            jnp.transpose(z, (2, 1, 0)), jnp.uint32) + c,
        "widen row-stepped + col[::2]": lambda z, zr, x, c: bc(zr[::2], jnp.uint32) + c[::2],
        # moves only: random bits read as f32 include NaNs, whose arithmetic
        # differs (canonical NaN on Metal) for reasons unrelated to layout
        "same-width transpose (f32) + col (f32)": lambda z, zr, x, c: bc(
            jnp.where(c % 2 == 0, bc(c, jnp.float32), bc(c ^ 1, jnp.float32)),
            jnp.uint32) + c,
        "same-width transpose (i32) + transpose": lambda z, zr, x, c: (
            bc(c, jnp.int32) + bc(c ^ 5, jnp.int32)),
    }
    with jax.default_device(d):
        return [_bits(v) for v in jax.tree.leaves(
            jax.jit(lambda z, zr, x, q: fs[form](z, zr, x, q.T))(z, zr, x, q))]


@pytest.mark.parametrize("size", [SMALL, LARGE], ids=["small", "large"])
@pytest.mark.parametrize("form", [pytest.param(f, id=f"{_slug(f)}-control") for f in [
    "widen row-major + col", "widen reversed transpose + col",
    "widen row-stepped + col[::2]", "same-width transpose (f32) + col (f32)",
    "same-width transpose (i32) + transpose"]])
def test_widening_and_same_width_bitcast_layout(form, size):
    _compare(form, _wide_run("cpu", form, size), _wide_run("metal", form, size))


# --- a reshape of a transpose, no bitcast (ml-explore/mlx#4589) ---------------

_RESHAPE = {
    "+ col": (lambda r, p, m: r + p, True),
    "where(col cond)": (lambda r, p, m: jnp.where(m, r, p), True),
    "compiled (r + col) + (r ^ col)": (lambda r, p, m: (r + p) + (r ^ p), True),
    "astype f32 + col": (lambda r, p, m: r.astype(jnp.float32) + p.astype(jnp.float32), True),
    "f32 reshape * 2 + col": (None, False),   # a splat constant: strided kernel
    "+ row-major": (lambda r, p, m: r + jnp.transpose(p, (2, 1, 0)).reshape(r.shape), False),
    "sum over each axis": (lambda r, p, m: tuple(jnp.sum(r, axis=i) for i in range(3)), False),
    "host": (lambda r, p, m: r, False),
}


def _reshape_run(backend, form, size):
    a, b = size
    d = _dev(backend)
    x = jax.device_put(_u32((a, b)), d)
    q = jax.device_put(_u32((2, a // 2, b), 17), d)   # transpose(q) is (b, a/2, 2) col
    qm = jax.device_put(_u32((2, a // 2, b), 19) % 3 == 0, d)
    if form == "f32 reshape * 2 + col":
        f = lambda x, p, m: (x.T.astype(jnp.float32).reshape(b, a // 2, 2) * 2.0   # noqa: E731
                             + p.astype(jnp.float32))
    else:
        g = _RESHAPE[form][0]
        f = lambda x, p, m: g(x.T.reshape(b, a // 2, 2), p, m)   # noqa: E731
    t = lambda v: jnp.transpose(v, (2, 1, 0))   # noqa: E731
    with jax.default_device(d):
        return [_bits(v) for v in jax.tree.leaves(
            jax.jit(lambda x, q, qm: f(x, t(q), t(qm)))(x, q, qm))]


@pytest.mark.parametrize("size", [SMALL, LARGE], ids=["small", "large"])
@pytest.mark.parametrize("form", [pytest.param(
    k, id=f"{_slug(k)}-{'STALE' if v[1] else 'control'}") for k, v in _RESHAPE.items()])
def test_reshape_of_transpose_layout(form, size):
    _compare(form, _reshape_run("cpu", form, size), _reshape_run("metal", form, size))


# --- a size-1 last axis viewed narrower (ml-explore/mlx#4587): controls ------

@pytest.mark.parametrize("form", [pytest.param(f, id=f"{_slug(f)}-control") for f in [
    "x[:1].T", "x[:, :1].T", "x.T[:, :1]", "x[:1].T + 0"]])
@pytest.mark.parametrize("dt", [jnp.uint8, jnp.uint16], ids=["u8", "u16"])
def test_unit_last_axis_bitcast(form, dt):
    """The (n, 1) transpose of a (1, n) slice has a last-axis stride of n; MLX
    viewed it narrower with that stride kept (#4587).  The plugin's bitcast
    adds its own stride-1 unit axis first, so it never hands View such an
    array: right before the fix too."""
    fs = {"x[:1].T": lambda x: bc(x[:1].T, dt),
          "x[:, :1].T": lambda x: bc(x[:, :1].T, dt),
          "x.T[:, :1]": lambda x: bc(x.T[:, :1], dt),
          "x[:1].T + 0": lambda x: bc(x[:1].T, dt) + 0}
    outs = {}
    for b in ("cpu", "metal"):
        d = _dev(b)
        with jax.default_device(d):
            outs[b] = [_bits(jax.jit(fs[form])(jax.device_put(_u32(SMALL), d)))]
    _compare(form, outs["cpu"], outs["metal"])


# --- the paths the stale cases take -------------------------------------------

_PATHS_CHILD = r"""
import json, sys
import numpy as np, jax
sys.path.insert(0, ".")
import test_view_layout as T
producer, consumer = sys.argv[1], sys.argv[2]
print("@@BEGIN", file=sys.stderr, flush=True)
print("@@BEGIN", flush=True)
got = T._run("metal", producer, consumer, jax.numpy.uint8, T.SMALL)
print("@@RESULT", json.dumps([g.tolist() for g in got]), flush=True)
"""


@pytest.mark.parametrize("consumer,narration", [
    pytest.param("compiled (r + col) + (r ^ col)", r"main: pure=1 .*compile=1",
                 id="compiled-main-STALE"),
    pytest.param("scan over r + col", r"msl_scan: compiled plan", id="msl_scan-STALE"),
])
def test_stale_layout_paths(consumer, narration):
    """An mx::compile'd main and an msl_scan loop really are what read the
    bitcast of a vector in the stale cases above -- and read it right."""
    env = dict(os.environ, METALJAX_DEBUG="1")
    r = subprocess.run([sys.executable, "-c", _PATHS_CHILD, "vector", consumer],
                       env=env, capture_output=True, text=True, timeout=300,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    text = r.stdout.split("@@BEGIN", 1)[1] + r.stderr.split("@@BEGIN", 1)[1]
    assert re.search(narration, text), text[-3000:]
    got = [np.asarray(v) for v in __import__("json").loads(
        r.stdout.split("@@RESULT", 1)[1])]
    want = _run("cpu", "vector", consumer, jnp.uint8, SMALL)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g.astype(w.dtype), w)
