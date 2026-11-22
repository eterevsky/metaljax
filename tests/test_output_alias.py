"""An execute's outputs own their storage: XLA's no-alias contract, on Metal.

XLA's contract is that a program's output may share storage only with a
DONATED input -- and then with one output, not two.  XLA:CPU never hands out
anything else: not an argument's storage under a reshape, not two outputs
over one allocation, not a constant the executable keeps.  MLX evaluates
every view op as `copy_shared_buffer` (the result shares its operand's
allocation, offset included), and the plugin's handlers hand an operand
straight back where an op changes nothing (a zero pad, a unit-axis reverse,
an exact reduce_precision), so before the fix (plugin-native/metal/
metal_executable.cc `DealiasOutputs`) a program OUTPUT that was a view of a
live, non-donated argument handed jax that argument's storage, two outputs
where one viewed the other shared theirs, and a zero pad of a constant
handed out the executable's own payload on every call: `jit(reshape)(x)`
returned `x`'s pointer, a raw-pointer write through it changed `x`, and
`x[2:]` pointed into `x` (logs/jax0120/viewalias/hunt_ext*-*.log have the
whole route map, CPU against before and after).

So, Metal held to CPU:
  * every view route -- reshape/ravel/expand/squeeze, contiguous slices at
    any offset, bitcasts (same and different widths), unit-dim transposes
    and broadcasts, zero pads, unit-axis reverses, tiles/repeats by one,
    the reduce folds that keep every element (a sum, max, any/all or
    lax.reduce over a unit axis, of floats, ints, bools and int1), converts
    that are the identity on the storage (an emulated int4/uint2/f8/f4
    stored as its target), an int1 argument's views, numpy's view, vmap,
    the region results built from them (cond/switch/while/fori/scan,
    zero-trip loops, counted loops' passthrough carries), call/custom_vjp/
    custom_jvp/checkpoint/composite, optimization_barrier, sharding
    constraints, shard_map, a one-device pmap's collectives (psum,
    all_gather, ppermute), ordered effects, shape-polymorphic export, a
    pinned_host argument, a previous program's output -- returns storage
    that overlaps no live input, with the same bits as CPU (small copies on
    the host, large ones on the device: both bit-exact; a view at a
    MISALIGNED byte offset, which a device copy misread, on the host at any
    size);
  * two outputs never overlap (an output and its view, two views of an
    argument, jnp.split's pieces, two executes of one program), and a
    second call never hands out the first call's constant (nor an empty
    reduction's init);
  * where outputs' bytes overlap on one allocation (a computed value or a
    donated buffer), the LARGEST keeps it and the ones overlapping it are
    copied -- so where one output spans the others the copy is the row,
    never the whole value -- while DISJOINT pieces of one value
    (jnp.split, an unstack, unravel_pytree) all keep it, uncopied: no byte
    is shared, and copying them apart left one piece pinning the whole
    allocation next to copies of the rest (up to 2x the memory, a copy per
    call: logs/jax0120/viewalias/review2-regression/mem2.log);
  * a raw-pointer writer through an output leaves the argument untouched;
  * an argument is live for the whole run: another thread donating it
    while the run waits in a host callback (or the callback donating it)
    does not let the run hand out a view of it;
  * a donating run that fails or is refused -- its host callback raising,
    a refused second donation of a buffer in flight, the governor refusing
    its output copy -- leaves every donated buffer the caller's, intact,
    and it donates again;
  * DONATION keeps its zero-copy aliasing -- a donated reshape (or reduce
    fold) is the donated buffer on both backends, Metal's donated identity
    stays the donated buffer, the KV in-place rewrite still writes the
    cache in place -- but a donated buffer's bytes back at most ONE output
    (disjoint pieces of it may each back one, and so may a donated piece
    whose sibling on the same allocation is a live argument of the call),
    through jit and through a donating pmap;
  * the check's own bookkeeping (METALJAX_DEBUG's dealias counts): no copy
    where nothing overlaps, no table where nothing is shared, and a table
    over thousands of pieces that costs what a linear pass costs
    (METALJAX_TIMING); its copies are admitted by the memory governor, and
    one it refuses is a clean RESOURCE_EXHAUSTED;
  * (neighbours of the same contract) a raw write into a LAID-OUT buffer's
    physical bytes is seen by later reads, as on XLA:CPU, and every empty
    buffer has a pointer of its own.

Some cases pass before the fix too and stay as pins: the constant routes
the static copy rule already covered; the donated zero-copy paths (the
donated reshape, identity and reduce folds, the disjoint pieces of a donated
buffer, a donated piece's views next to its live sibling); the disjoint-
pieces memory cases (regression guards against copying pieces apart); a
donated run whose callback raises (the in-flight marks are this change's,
and that test guards their reset); and the row-major control of the
laid-out writer.
"""

import ctypes
import json
import os
import re
import subprocess
import sys
import threading

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.layout import Format, Layout
from jax.sharding import SingleDeviceSharding

from test_layouts import _MOVE_DTYPES, _bits, _both, _dev, _values

BASE = np.arange(24, dtype=np.float32).reshape(4, 6)


def _put(host, d):
    """device_put of a PRIVATE host copy (XLA:CPU may take a host array
    zero-copy, and a raw write would then reach the caller's array)."""
    return jax.device_put(np.array(host, copy=True), d)


def _span(a):
    """[first, last) byte addresses of a's storage, None when empty.  Raw
    pointers are read behind jax's back: wait for XLA:CPU's async work."""
    jax.block_until_ready(a)
    if a.size == 0:
        return None
    p = a.unsafe_buffer_pointer()
    return p, p + a.nbytes


def _overlap(a, b):
    return _ov(_span(a), _span(b))


def _read(a):
    """The device value through a fresh program (a jax.Array caches its first
    host copy, which would hide a write made after it)."""
    return np.asarray(jax.jit(lambda t: t + 0)(a))


def _ov(s, t):
    return s is not None and t is not None and s[0] < t[1] and t[0] < s[1]


def _obits(a):
    """_bits, with int1/uint1 compared as values (a byte holds one element,
    and which byte pattern stands for int1's -1 is the host transfer's)."""
    if a.dtype.name in ("int1", "uint1"):
        return np.asarray(a).astype(np.int8)
    return _bits(a)


def _sharing(fn, hosts, b, make=None):
    """Run fn on fresh device copies of `hosts` on backend b (each passed
    through `make` first when given: an input only a program can make):
    (which outputs overlap a live input, which overlap an earlier output, the
    outputs' bits)."""
    d = _dev(b)
    xs = [_put(h, d) for h in hosts]
    if make is not None:
        xs = [make(x) for x in xs]
        jax.block_until_ready(xs)
    outs = jax.tree_util.tree_leaves(fn(*xs))
    sx = [_span(x) for x in xs]
    so = [_span(o) for o in outs]
    with_in = [[i for i, t in enumerate(sx) if _ov(s, t)] for s in so]
    with_out = [[k for k in range(j) if _ov(so[j], so[k])]
                for j in range(len(so))]
    return with_in, with_out, [_obits(o) for o in outs]


def _check_owned(fn, hosts=(BASE,), make=None):
    cpu, metal = _both(lambda b: _sharing(fn, hosts, b, make))
    clean = [[] for _ in cpu[0]]
    assert cpu[0] == clean and cpu[1] == clean, (
        "XLA:CPU shares storage here; the test's premise is wrong", cpu[:2])
    assert metal[0] == clean, f"outputs overlapping a live input: {metal[0]}"
    assert metal[1] == clean, f"outputs overlapping another output: {metal[1]}"
    assert len(metal[2]) == len(cpu[2])
    for g, w in zip(metal[2], cpu[2]):
        np.testing.assert_array_equal(g, w)


J = jax.jit
_COL = BASE[:, :1].copy()        # (4, 1)
_ROW = BASE[:1].copy()           # (1, 6)
_U8 = np.arange(96, dtype=np.uint8).reshape(4, 24)
_I32 = np.arange(24, dtype=np.int32).reshape(4, 6)
_U16 = np.arange(24, dtype=np.uint16).reshape(4, 6)
_I8 = np.arange(-12, 12, dtype=np.int8).reshape(4, 6)
_BF16 = BASE.astype(jnp.bfloat16)
_Z = (np.arange(4, dtype=np.float32) + 1j * np.arange(4, dtype=np.float32)
      ).astype(np.complex64).reshape(4, 1)
_BCOL = np.array([[True], [False], [True], [True]])
_B16 = np.array([True, False, True, True] * 4).reshape(16, 1)
# The emulated dtypes, each stored in a wider dtype on Metal (int4/uint2 in
# an int8/uint8, f8/f4 in an f16, f8e8m0fnu in an f32).
_I4 = (np.arange(24) % 7 - 3).astype(jnp.int4).reshape(4, 6)
_U2 = (np.arange(24) % 4).astype(jnp.uint2).reshape(4, 6)
_F8 = (BASE / 4 - 2).astype(jnp.float8_e4m3fn)
_F8M = (2.0 ** (np.arange(24) % 9 - 4)).astype(np.float32).astype(
    jnp.float8_e8m0fnu).reshape(4, 6)
_F4 = (BASE / 8 - 1).astype(jnp.float4_e2m1fn)


def _int1(x):
    """An int1 argument as jax makes one (a device_put of a numpy int1 array
    is a packed s1 buffer, which XLA:CPU refuses as a pred parameter)."""
    return jax.jit(lambda u: u.astype(jnp.int1))(x)


def _cond(pred_branch):
    return lambda t: J(lambda a, p: lax.cond(p, *pred_branch, a))(t, True)


_inner = jax.jit(lambda u: u.reshape(-1))


def _pm(f, **kw):
    """f under a one-device pmap on the argument's own device: the
    collectives are identities there (review5-semantics/rv5-cmp-BEFORE.txt:
    each shared the argument's storage on 65731c9f)."""
    return lambda t: jax.pmap(f, axis_name="i", devices=list(t.devices()),
                              **kw)(t)


@jax.custom_vjp
def _cvjp(u):
    return u.reshape(-1)


_cvjp.defvjp(lambda u: (u.reshape(-1), None), lambda r, g: (g.reshape(4, 6),))


@jax.custom_jvp
def _cjvp(u):
    return u[:2]


_cjvp.defjvp(lambda p, t: (p[0][:2], t[0][:2]))

# Every route that returned (a view of) a live argument's storage before the
# fix, one output each.  name -> (fn, hosts[, make]): `make` builds the live
# inputs from the device copies of `hosts` (`_sharing`).
_VIEWS = {
    "jit reshape(-1)": (J(lambda t: t.reshape(-1)), (BASE,)),
    "eager reshape(-1)": (lambda t: t.reshape(-1), (BASE,)),
    "eager ravel": (lambda t: jnp.ravel(t), (BASE,)),
    "eager x[None]": (lambda t: t[None], (BASE,)),
    "expand_dims": (J(lambda t: lax.expand_dims(t, (0,))), (BASE,)),
    "squeeze(x[None])": (J(lambda t: jnp.squeeze(t[None])), (BASE,)),
    "squeeze (4,1)": (J(lambda t: jnp.squeeze(t, 1)), (_COL,)),
    "prefix x[:2]": (J(lambda t: t[:2]), (BASE,)),
    "suffix x[2:] (offset)": (J(lambda t: t[2:]), (BASE,)),
    "middle x[1:3] (offset)": (J(lambda t: t[1:3]), (BASE,)),
    "bitcast f32->i32": (J(lambda t: lax.bitcast_convert_type(t, jnp.int32)),
                         (BASE,)),
    "bitcast f32->u8": (J(lambda t: lax.bitcast_convert_type(t, jnp.uint8)),
                        (BASE,)),
    "bitcast u8->f32": (J(lambda t: lax.bitcast_convert_type(
        t.reshape(4, 6, 4), jnp.float32)), (_U8,)),
    "bitcast f32->bf16": (J(lambda t: lax.bitcast_convert_type(
        t, jnp.bfloat16)), (BASE,)),
    "(4,1).T": (J(lambda t: t.T), (_COL,)),
    "(1,6).T": (J(lambda t: t.T), (_ROW,)),
    "x.T.T": (J(lambda t: t.T.T), (BASE,)),
    "unit-dim transpose": (J(lambda t: jnp.transpose(
        t.reshape(4, 1, 6), (1, 0, 2))), (BASE,)),
    "broadcast to (1,4,6)": (J(lambda t: lax.broadcast_in_dim(
        t, (1, 4, 6), (1, 2))), (BASE,)),
    "zero pad": (J(lambda t: lax.pad(t, 0.0, [(0, 0, 0), (0, 0, 0)])),
                 (BASE,)),
    "rev of a unit axis": (J(lambda t: lax.rev(t, (0,))), (_ROW,)),
    "vmap reshape": (J(jax.vmap(lambda r: r.reshape(2, 3))), (BASE,)),
    "rank-0 reshape": (J(lambda t: t.reshape(1)), (np.float32(3.0),)),
    "1M-element reshape": (J(lambda t: t.reshape(-1)), (np.arange(
        1 << 20, dtype=np.float32).reshape(1024, 1024),)),
    "cond -> reshape of operand": (_cond((lambda u: u.reshape(-1),
                                          lambda u: (u * 2).reshape(-1))),
                                   (BASE,)),
    "cond -> suffix slice": (lambda t: J(lambda a, p: lax.cond(
        p, lambda u: u[:2], lambda u: u[2:], a))(t, False), (BASE,)),
    "switch -> reshape": (lambda t: J(lambda a, i: lax.switch(
        i, [lambda u: u.reshape(-1), lambda u: (u + 1).reshape(-1)],
        a))(t, 0), (BASE,)),
    "cond -> reshape of a capture": (lambda t: J(lambda a, p: lax.cond(
        p, lambda: a.reshape(-1), lambda: jnp.zeros(24)))(t, True), (BASE,)),
    "zero-trip while -> reshape": (lambda t: J(lambda a, n: lax.while_loop(
        lambda c: c[1] < n, lambda c: (c[0] * 2, c[1] + 1),
        (a, 0))[0].reshape(-1))(t, 0), (BASE,)),
    "zero-trip while over a reshaped carry": (
        lambda t: J(lambda a, n: lax.while_loop(
            lambda c: c[1] < n, lambda c: (c[0] * 2, c[1] + 1),
            (a.reshape(-1), 0))[0])(t, 0), (BASE,)),
    "fori invariant carry, reshaped": (lambda t: J(lambda a, b: lax.fori_loop(
        0, 4, lambda i, c: (c[0] * 2, c[1]), (a, b))[1].reshape(-1))(t * 1, t),
        (BASE,)),
    "static fori returning a capture's reshape": (
        lambda t: J(lambda a: lax.fori_loop(
            0, 3, lambda i, c: a.reshape(-1), jnp.zeros(24)))(t), (BASE,)),
    "nested jit": (J(lambda t: _inner(t)), (BASE,)),
    "custom_vjp": (J(_cvjp), (BASE,)),
    "custom_jvp": (J(_cjvp), (BASE,)),
    "optimization_barrier": (J(lambda t: lax.optimization_barrier(
        t.reshape(-1))), (BASE,)),
    "sharding constraint": (lambda t: (lambda s: J(
        lambda a: lax.with_sharding_constraint(a.reshape(-1), s))(t))(
        SingleDeviceSharding(list(t.devices())[0])), (BASE,)),
    "stop_gradient": (J(lambda t: lax.stop_gradient(t).reshape(-1)), (BASE,)),
    "checkpoint": (J(jax.checkpoint(lambda t: t.reshape(-1))), (BASE,)),
    "composite": (J(lambda t: lax.composite(
        lambda u: u.reshape(-1), name="test.view")(t)), (BASE,)),
    # handlers that hand an operand straight back where the op changes nothing
    "exact reduce_precision": (J(lambda t: lax.reduce_precision(t, 8, 23)),
                               (BASE,)),
    "tile by one": (J(lambda t: jnp.tile(t, (1, 1))), (BASE,)),
    "repeat by one": (J(lambda t: jnp.repeat(t, 1, axis=0)), (BASE,)),
    "atleast_3d": (J(jnp.atleast_3d), (BASE,)),
    "einsum ij->ji of a column": (J(lambda t: jnp.einsum("ij->ji", t)),
                                  (_COL,)),
    "rng_bit_generator, zero blocks": (J(lambda k: lax.rng_bit_generator(
        k, (0,), dtype=jnp.uint32)[0]), (np.arange(4, dtype=np.uint32),)),
    "zero-length scan, reshaped carry": (J(lambda t: lax.scan(
        lambda c, r: (c * 2, None), t.reshape(-1), jnp.zeros((0,)))[0]),
        (BASE,)),
    # (int arithmetic, which wraps alike on both: the body is exact)
    "counted loop passthrough carry, reshaped": (J(lambda a, b: (
        lambda r: (r[0], r[1].reshape(-1)))(lax.fori_loop(
            0, 64, lambda i, c: (c[0] * 3 + c[1], c[1]), (a * 1, b)))),
        (_I32, _I32 + 7)),
    # ...and more of the same (logs/jax0120/viewalias/review1-semantics/
    # r1hunt-*.out: each shared before the fix).  Handler shortcuts are what
    # a cheaper check would have to list one by one: these pin them.
    "squeeze (1,1)->()": (J(lambda t: jnp.squeeze(t)), (np.float32([[5.0]]),)),
    "row x[1] (offset)": (J(lambda t: t[1]), (BASE,)),
    "last row x[3] (offset)": (J(lambda t: t[3]), (BASE,)),
    "index_in_dim 2": (J(lambda t: lax.index_in_dim(t, 2, keepdims=False)),
                       (BASE,)),
    "bitcast f32->u16": (J(lambda t: lax.bitcast_convert_type(t, jnp.uint16)),
                         (BASE,)),
    "bitcast u16->f32": (J(lambda t: lax.bitcast_convert_type(
        t.reshape(4, 3, 2), jnp.float32)), (_U16,)),
    "bitcast i8->u8": (J(lambda t: lax.bitcast_convert_type(t, jnp.uint8)),
                       (_I8,)),
    "exact bf16 reduce_precision": (J(lambda t: lax.reduce_precision(t, 8, 7)),
                                    (_BF16,)),
    "interior pad of a unit axis": (J(lambda t: lax.pad(
        t, 0.0, [(0, 0, 0), (0, 0, 5)])), (_COL,)),
    "strided slice of a unit axis": (J(lambda t: lax.slice(
        t, (0, 0), (4, 1), (1, 5))), (_COL,)),
    "dynamic_update_slice of an empty update": (J(
        lambda t: lax.dynamic_update_slice(t, jnp.zeros((0, 6), t.dtype),
                                           (0, 0))), (BASE,)),
    "unit-length fft": (J(lambda z: jnp.fft.fft(z, axis=1)), (_Z,)),
    "unit-length ifft": (J(lambda z: jnp.fft.ifft(z, axis=1)), (_Z,)),
    "fftn over unit axes": (J(lambda z: jnp.fft.fftn(z, axes=(1,))), (_Z,)),
    "conj of a real input, reshaped": (J(lambda t: jnp.conj(t).reshape(-1)),
                                       (BASE,)),
    "astype to its own dtype, reshaped": (J(
        lambda t: t.astype(jnp.float32).reshape(-1)), (BASE,)),
    "while passthrough carry, reshaped": (lambda t: J(
        lambda a, n: lax.while_loop(lambda c: c[1] < n,
                                    lambda c: (c[0], c[1] + 1),
                                    (a, 0))[0].reshape(-1))(t, 3), (BASE,)),
    "while over a reshaped passthrough carry": (lambda t: J(
        lambda a, n: lax.while_loop(lambda c: c[1] < n,
                                    lambda c: (c[0], c[1] + 1),
                                    (a.reshape(-1), 0))[0])(t, 3), (BASE,)),
    "ordered effect": (J(lambda t: (jax.experimental.io_callback(
        lambda: None, None, ordered=True), t.reshape(-1))[1]), (BASE,)),
    # dd7c167's reduce folds, which follow XLA:CPU's simplifier: a reduce
    # keeping every element is a reshape of its operand (any body and init),
    # a unit window is the operand -- here the program argument itself
    # (logs/jax0120/viewalias/r4/hunt_fold-*.log: each shared on 65731c9f)
    "sum over a unit axis": (J(lambda t: jnp.sum(t, axis=1)), (_COL,)),
    "sum over a unit leading axis": (J(lambda t: jnp.sum(t, axis=0)),
                                     (_ROW,)),
    "lax.reduce add over a unit dim": (J(lambda t: lax.reduce(
        t, np.float32(0), lax.add, (1,))), (_COL,)),
    "lax.reduce max, -inf init, over a unit dim": (J(lambda t: lax.reduce(
        t, np.float32(-np.inf), lax.max, (1,))), (_COL,)),
    "lax.reduce mul over a unit dim": (J(lambda t: lax.reduce(
        t, np.float32(1), lax.mul, (1,))), (_COL,)),
    "max over a unit axis": (J(lambda t: jnp.max(t, axis=1)), (_COL,)),
    "int32 min over a unit axis": (J(lambda t: jnp.min(t, axis=1)),
                                   (_I32[:, :1].copy(),)),
    "int32 sum over a unit axis": (J(lambda t: jnp.sum(t, axis=1)),
                                   (_I32[:, :1].copy(),)),
    "bool any over a unit axis": (J(lambda t: jnp.any(t, axis=1)), (_BCOL,)),
    "bool all over a unit axis": (J(lambda t: jnp.all(t, axis=1)), (_BCOL,)),
    "bool max over a unit axis": (J(lambda t: jnp.max(t, axis=1)), (_BCOL,)),
    "int1 max over a unit axis": (J(lambda t: jnp.max(t.astype(jnp.int1),
                                                      axis=1)), (_BCOL,)),
    "sum over a unit axis, reshaped": (J(lambda t: jnp.sum(t, axis=1).reshape(
        2, 2)), (_COL,)),
    # dd7c167's int1 on the wire, as an ARGUMENT (an int1 is stored a byte
    # per element on Metal), and numpy's view of an argument
    # (logs/jax0120/viewalias/review4-semantics/rv4c-*.out: each shared on
    # 65731c9f)
    "int1 argument reshape(-1)": (J(lambda t: t.reshape(-1)), (_B16,),
                                  _int1),
    "int1 argument x[1:] (offset)": (J(lambda t: t[1:]), (_B16,), _int1),
    "eager x.view(int32)": (lambda t: t.view(jnp.int32), (BASE,)),
    "shard_map": (lambda t: J(jax.shard_map(
        lambda u: u.reshape(-1),
        mesh=jax.sharding.Mesh(np.array(list(t.devices())), ("x",)),
        in_specs=jax.sharding.PartitionSpec(),
        out_specs=jax.sharding.PartitionSpec()))(t), (BASE,)),
    "pmap psum": (_pm(lambda u: lax.psum(u, "i")), (BASE[None],)),
    "pmap all_gather tiled": (_pm(lambda u: lax.all_gather(
        u, "i", tiled=True)), (BASE[None],)),
    "pmap ppermute [(0, 0)]": (_pm(lambda u: lax.ppermute(
        u, "i", [(0, 0)])), (BASE[None],)),
    "pmap (psum, x)": (_pm(lambda u: (lax.psum(u, "i"), u)), (BASE[None],)),
}


@pytest.mark.parametrize("route", list(_VIEWS))
def test_a_view_output_owns_its_storage(route):
    fn, hosts, *make = _VIEWS[route]
    _check_owned(fn, hosts, *make)


# Converts that are the IDENTITY on the storage: an emulated dtype already
# stored in its target's dtype, which the convert handler hands back as is
# (logs/jax0120/viewalias/review4-semantics/rv4-*.out: on 65731c9f each
# shared the live argument's storage, alone and next to its own reshape).
# name -> (host, target)
_STORAGE_CONVERTS = {
    "int4->int8": (_I4, jnp.int8),
    "uint2->uint8": (_U2, jnp.uint8),
    "f8e4m3fn->f16": (_F8, jnp.float16),
    "f8e8m0fnu->f32": (_F8M, jnp.float32),
    "f4e2m1fn->f16": (_F4, jnp.float16),
}


@pytest.mark.parametrize("pair", [False, True],
                         ids=["alone", "with its reshape"])
@pytest.mark.parametrize("case", list(_STORAGE_CONVERTS))
def test_a_storage_identity_convert_owns_its_storage(case, pair):
    """The argument's span is jax's nbytes, narrower than its storage on
    Metal (an f8 is stored as an f16), but every output here starts at the
    argument's address when it shares, so the overlap is seen anyway."""
    host, dt = _STORAGE_CONVERTS[case]
    if pair:
        fn = J(lambda t: ((c := t.astype(dt)), c.reshape(-1)))
    else:
        fn = J(lambda t: t.astype(dt))
    _check_owned(fn, (host,))


@pytest.mark.parametrize("dtype", _MOVE_DTYPES)
def test_a_reshape_owns_its_storage_bit_exact(dtype):
    """Every dtype class (NaN payloads, -0, complex, bool, the emulated grids,
    the sub-byte ints): the copy that de-aliases a small output is a host
    memcpy (CopyApart), bit-exact for every dtype; the device path
    (`fresh_copy`) is test_large_views_own_their_storage_bit_exact's.
    Pointer equality is the test here (an emulated grid or a sub-byte int is
    stored wider than jax's itemsize, so jax's nbytes does not span its
    storage)."""
    x = _values((4, 6), dtype)

    def run(b):
        a = _put(x, _dev(b))
        y = jax.jit(lambda t: t.reshape(-1))(a)
        jax.block_until_ready((a, y))
        return a.unsafe_buffer_pointer() != y.unsafe_buffer_pointer(), _bits(y)

    cpu, metal = _both(run)
    assert cpu[0], "XLA:CPU shares storage here; the test's premise is wrong"
    assert metal[0], "the reshape is the argument's storage"
    np.testing.assert_array_equal(metal[1], cpu[1])
    np.testing.assert_array_equal(metal[1], _bits(x.reshape(-1)))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "bool",
                                   "float8_e4m3fn", "int4"])
def test_large_views_own_their_storage_bit_exact(dtype):
    """Past 8 MB of copies in one execute the copy that de-aliases runs on
    the device (`fresh_copy`, a select over unsigned views) instead of a host
    memcpy: a > 8 MB reshape takes that path, and of a split's two halves
    the first is copied on the host and the second on the device.  Both
    bit-exact, every dtype class."""
    storage = {"float32": 4, "bfloat16": 2, "bool": 1, "float8_e4m3fn": 2,
               "int4": 1}[dtype]
    rows = (12 << 20) // storage // 1024
    x = _values((rows, 1024), dtype)

    def run(b):
        a = _put(x, _dev(b))
        r = jax.jit(lambda t: t.reshape(-1))(a)
        h1, h2 = jax.jit(lambda t: jnp.split(t, 2))(a)
        arrs = (a, r, h1, h2)
        jax.block_until_ready(arrs)
        # Byte ranges, not just start pointers: h2 sat at an OFFSET inside a.
        # Metal's storage is `storage` bytes per element; XLA:CPU's is jax's
        # itemsize, except int4, which it packs two to a byte.
        width = (storage if b == "metal" else
                 {"int4": 0.5}.get(dtype, x.dtype.itemsize))
        sp = [(p, p + int(o.size * width)) for o in arrs
              for p in [o.unsafe_buffer_pointer()]]
        pairs = [(i, j) for i in range(4) for j in range(i) if _ov(sp[i], sp[j])]
        return pairs, [_bits(o) for o in (r, h1, h2)]

    cpu, metal = _both(run)
    assert cpu[0] == [], f"XLA:CPU overlaps here: {cpu[0]}"
    assert metal[0] == [], f"overlapping storage (a, r, h1, h2): {metal[0]}"
    want = [_bits(x.reshape(-1)), *(_bits(h) for h in np.split(x, 2))]
    for g, c, w in zip(metal[1], cpu[1], want):
        np.testing.assert_array_equal(g, c)
        np.testing.assert_array_equal(g, w)


# --- a view at a misaligned byte offset ---------------------------------------

_MIS_N = 12 << 20
_MIS_U8 = (np.arange(_MIS_N + 64, dtype=np.uint32) * 2654435761 % 251
           ).astype(np.uint8)


def _as_u32(v, at, n=_MIS_N):
    """n bytes of v from byte `at`, as uint32: at a byte offset that is not a
    multiple of 4 when at % 4 (a packed-record field, say)."""
    return lax.bitcast_convert_type(v[at:at + n].reshape(-1, 4), jnp.uint32)


def _as_u16(v, at, n=_MIS_N):
    return lax.bitcast_convert_type(v[at:at + n].reshape(-1, 2), jnp.uint16)


_MISALIGNED = {
    "u32 at +1 of the argument": lambda t: _as_u32(t, 1),
    "u16 at +1 of the argument": lambda t: _as_u16(t, 1),
    "u32 at +1 of a kept output": lambda t: ((y := t + 1), _as_u32(y, 1)),
    "u32 at +2 of a kept output": lambda t: ((y := t + 1), _as_u32(y, 2)),
    # 8 MB of host copies first: a small misaligned one after them is past
    # the host budget
    "a small one after 8 MB of copies": lambda t: (t[:8 << 20],
                                                   _as_u32(t, 3, 4096)),
    "u32 at +4 of a kept output (aligned control)": lambda t: (
        (y := t + 1), _as_u32(y, 4)),
}


@pytest.mark.parametrize("case", list(_MISALIGNED))
def test_a_misaligned_view_is_copied_exactly(case):
    """A view at a byte offset that is not a multiple of its element size
    -- a bitcast of a byte slice at an odd offset -- is copied exactly
    however large it is.  MLX's View shares a buffer at any byte offset, and
    a Metal kernel binds such an array at the aligned-down address, so the
    device copy past the 8 MB host budget (`fresh_copy`) read the wrong
    bytes: wrong host values, and wrong values in every later program
    (logs/jax0120/viewalias/review3-semantics/r3mis2-*.out).  CopyApart
    copies a misaligned source on the host at any size (`memcpy` reads the
    array's own bytes).  The outputs own their storage, and both the host
    value and a later jit's read of it are CPU's."""
    fn = J(_MISALIGNED[case])
    consume = J(lambda v: v + 0)

    def run(b):
        x = _put(_MIS_U8, _dev(b))
        outs = jax.tree_util.tree_leaves(fn(x))
        jax.block_until_ready(outs)
        sx = _span(x)
        so = [_span(o) for o in outs]
        return ([_ov(t, sx) for t in so],
                [[k for k in range(j) if _ov(so[j], so[k])]
                 for j in range(len(so))],
                [np.asarray(o) for o in outs],
                [np.asarray(consume(o)) for o in outs])

    cpu, metal = _both(run)
    clean = [[] for _ in cpu[1]]
    assert not any(cpu[0]) and cpu[1] == clean, cpu[:2]
    assert not any(metal[0]), f"outputs on the argument: {metal[0]}"
    assert metal[1] == clean, f"outputs overlap: {metal[1]}"
    for k, (g, w) in enumerate(zip(metal[2], cpu[2])):
        np.testing.assert_array_equal(g, w, err_msg=f"output {k}, host value")
    for k, (g, w) in enumerate(zip(metal[3], cpu[3])):
        np.testing.assert_array_equal(g, w, err_msg=f"output {k}, a later jit")


def test_a_misaligned_donated_buffer_is_copied_exactly():
    """A buffer that IS at a misaligned offset -- a kept u32 view at +1,
    alone on its allocation (the vendored MLX's View keeps it there; that is
    MLX's to fix, not this copy's) -- donated into (t, t[1:]): t keeps the
    donated bytes and t[1:], which overlaps them, is copied, on the host at
    any size (the device copy read 12 MB of wrong bytes:
    review3-semantics/r3b2-metal-NEW.out).  Host values, and a later jit's
    read of the copy: a GPU read of the misaligned t itself is the MLX
    View's."""
    make = J(lambda t: _as_u32(t + 1, 1))
    pair = J(lambda t: (t, t[1:]), donate_argnums=0)
    consume = J(lambda v: v + 0)

    def run(b):
        x = _put(_MIS_U8, _dev(b))
        o = make(x)
        jax.block_until_ready(o)
        d0, d1 = pair(o)
        jax.block_until_ready((d0, d1))
        return (o.is_deleted(), _overlap(d0, d1), np.asarray(d0),
                np.asarray(d1), np.asarray(consume(d1)))

    cpu, metal = _both(run)
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res[0], f"{b}: the donation was not used"
        assert not res[1], f"{b}: the two outputs overlap"
    for k in (2, 3, 4):
        np.testing.assert_array_equal(metal[k], cpu[k])


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "int8", "bool",
                                   "complex64", "uint16"])
def test_an_offset_slice_owns_its_storage(dtype):
    """x[2:] starts at another address than x but sat inside x's
    allocation: the pointers differ, the ranges overlapped.  (Dtypes whose
    device storage is jax's itemsize: an emulated grid is stored wider, and
    jax's nbytes would not span it.)"""
    _check_owned(J(lambda t: t[2:]), (_values((4, 6), dtype),))


# --- two outputs -------------------------------------------------------------

_PAIRS = {
    "(y, y.reshape)": J(lambda t: ((y := t * 2), y.reshape(-1))),
    "(y, y[:2])": J(lambda t: ((y := t * 2), y[:2])),
    "(y, bitcast(y))": J(lambda t: ((y := t * 2),
                                    lax.bitcast_convert_type(y, jnp.int32))),
    "(x[:2], x[2:])": J(lambda t: (t[:2], t[2:])),
    "(x.reshape(-1), x.reshape(2, 12))": J(lambda t: (t.reshape(-1),
                                                      t.reshape(2, 12))),
    "(x, x.reshape)": J(lambda t: (t, t.reshape(-1))),
    "optimization_barrier((x, x.reshape))": J(
        lambda t: lax.optimization_barrier((t, t.reshape(-1)))),
    "eager jnp.split": lambda t: jnp.split(t, 2),
    "array_split 3": J(lambda t: jnp.array_split(t, 3)),
    "(x.reshape(-1), x.reshape(-1))": J(lambda t: (t.reshape(-1),
                                                   t.reshape(-1))),
    "22 overlapping slices": J(lambda t: tuple(
        t.reshape(-1)[i:i + 2] for i in range(22))),
    "300 reshapes of one argument": J(lambda t: tuple(
        t.reshape(-1) for _ in range(300))),
    "unstack": J(lambda t: list(t)),
    # partial overlaps on one computed value: the largest (the first of
    # equals) keeps it, an output overlapping a kept one is copied, a
    # disjoint one keeps it too -- each neighbour of the kept set checked
    "(y[:2], y[1:3], y[3:])": J(lambda t: ((y := t * 2)[:2], y[1:3], y[3:])),
    "(y[1:3], y[:2], y[2:])": J(lambda t: ((y := t * 2)[1:3], y[:2], y[2:])),
    "(y[:1], y[3:], y[1:3], y)": J(lambda t: ((y := t * 2)[:1], y[3:],
                                              y[1:3], y)),
    "export, shape-polymorphic": None,   # built per backend below
}


def _exported(t):
    from jax import export
    platform = list(t.devices())[0].platform
    exp = export.export(
        jax.jit(lambda u: (u.reshape(-1), u[:1])), platforms=[platform])(
        jax.ShapeDtypeStruct(export.symbolic_shape("b, 6"), jnp.float32))
    return exp.call(t)


@pytest.mark.parametrize("case", list(_PAIRS))
def test_two_outputs_never_share(case):
    _check_owned(_PAIRS[case] or _exported)


def test_one_argument_in_two_positions():
    """f(x, x): two views of the one buffer, neither may be it, nor each
    other."""
    _check_owned(lambda t: J(lambda a, b: (a.reshape(-1), b[:2]))(t, t))


def test_two_executes_of_one_program():
    """Each call's output is its own -- neither the argument's nor the
    previous call's."""
    def run(b):
        x = _put(BASE, _dev(b))
        f = jax.jit(lambda t: t.reshape(-1))
        y1, y2 = f(x), f(x)
        return (_overlap(y1, x), _overlap(y2, x), _overlap(y1, y2),
                _bits(y2))

    cpu, metal = _both(run)
    assert cpu[:3] == (False, False, False)
    assert metal[:3] == (False, False, False), metal[:3]
    np.testing.assert_array_equal(metal[3], cpu[3])


# --- what an executable HOLDS: its constants ----------------------------------

_BIG = np.arange(1 << 16, dtype=np.float32).reshape(256, 256)

# name -> fn(C) building a program with no arguments (or a traced flag)
# whose output is the constant C handed on through a route that changes
# nothing.  The static copy rule knew a constant only along the ops it calls
# views; these routes were handed out as the executable's own payload.
_CONSTANT_ROUTES = {
    "as is": lambda C: J(lambda: jnp.asarray(C)),
    "reshaped": lambda C: J(lambda: jnp.asarray(C).reshape(-1)),
    "zero pad": lambda C: J(lambda: lax.pad(
        jnp.asarray(C), 0.0, [(0, 0, 0), (0, 0, 0)])),
    "rev of a unit axis": lambda C: J(lambda: lax.rev(
        jnp.asarray(np.array(C[:1])), (0,))),
    "exact reduce_precision": lambda C: J(lambda: lax.reduce_precision(
        jnp.asarray(C), 8, 23)),
    "optimization_barrier": lambda C: J(
        lambda: lax.optimization_barrier(jnp.asarray(C))),
    "cond": lambda C: (lambda f: lambda: f(True))(J(lambda p: lax.cond(
        p, lambda: jnp.asarray(C), lambda: jnp.asarray(C) * 2))),
    "zero-trip while": lambda C: (lambda f: lambda: f(0))(J(
        lambda n: lax.while_loop(lambda c: c[1] < n,
                                 lambda c: (c[0] * 2, c[1] + 1),
                                 (jnp.asarray(C), 0))[0])),
    "twice in one call": lambda C: J(lambda: (jnp.asarray(C),
                                              lax.pad(jnp.asarray(C), 0.0,
                                                      [(0, 0, 0)] * 2))),
}


@pytest.mark.parametrize("size", ["small", "64k"])
@pytest.mark.parametrize("route", list(_CONSTANT_ROUTES))
def test_a_constant_is_handed_out_fresh(route, size):
    """Two calls of a program returning a constant: each call's outputs are
    their own -- not the executable's payload, which the next call would hand
    out again (two live jax arrays on one buffer)."""
    C = BASE if size == "small" else _BIG

    def run(b):
        f = _CONSTANT_ROUTES[route](C)
        first = jax.tree_util.tree_leaves(f())
        second = jax.tree_util.tree_leaves(f())
        across = [[k for k, o in enumerate(first) if _overlap(t, o)]
                  for t in second]
        within = [[k for k in range(j) if _overlap(second[j], second[k])]
                  for j in range(len(second))]
        return across, within, [_bits(o) for o in second]

    cpu, metal = _both(run)
    clean = [[] for _ in cpu[0]]
    assert cpu[:2] == (clean, clean), cpu[:2]
    assert metal[0] == clean, f"the second call handed out the first's: {metal[0]}"
    assert metal[1] == clean, f"two outputs on one constant: {metal[1]}"
    for g, w in zip(metal[2], cpu[2]):
        np.testing.assert_array_equal(g, w)


_E10 = np.zeros((1, 0), np.float32)

# A reduction over an empty axis is its init, broadcast -- and the init is a
# constant the executable keeps, or a live argument: the output was it, so
# every call handed out the same payload.  name -> (fn, hosts)
_EMPTY_REDUCTIONS = {
    "sum over an empty axis": (J(lambda t: jnp.sum(t, axis=1)), (_E10,)),
    "prod of (0,)": (J(lambda t: jnp.prod(t)), (np.zeros((0,), np.float32),)),
    "reduce, a constant init": (J(lambda t: lax.reduce(
        t, np.float32(5), lax.add, (1,))), (_E10,)),
    "reduce, an argument as init": (J(lambda t, i: lax.reduce(
        t, i, lax.add, (1,))), (_E10, np.float32(3))),
}


@pytest.mark.parametrize("case", list(_EMPTY_REDUCTIONS))
def test_an_empty_reduction_hands_out_a_fresh_init(case):
    """Two calls: the second call's output overlaps neither the arguments
    nor the first call's output, and has CPU's bits."""
    fn, hosts = _EMPTY_REDUCTIONS[case]

    def run(b):
        d = _dev(b)
        xs = [_put(h, d) for h in hosts]
        first = jax.tree_util.tree_leaves(fn(*xs))
        jax.block_until_ready(first)
        second = jax.tree_util.tree_leaves(fn(*xs))
        live = [_span(a) for a in xs + first]
        return ([[i for i, t in enumerate(live) if _ov(_span(o), t)]
                 for o in second], [_bits(o) for o in second])

    cpu, metal = _both(run)
    clean = [[] for _ in cpu[0]]
    assert cpu[0] == clean, cpu[0]
    assert metal[0] == clean, (
        f"the output is an argument's or the first call's: {metal[0]}")
    for g, w in zip(metal[1], cpu[1]):
        np.testing.assert_array_equal(g, w)


def test_a_view_of_a_previous_programs_output():
    """An argument that is itself an execute's output is just as live."""
    def run(b):
        x = _put(BASE, _dev(b))
        y = J(lambda t: t * 2)(x)
        z = J(lambda t: t.reshape(-1))(y)
        return _overlap(z, y), _overlap(z, x), _bits(z)

    cpu, metal = _both(run)
    assert cpu[:2] == (False, False)
    assert metal[:2] == (False, False), metal[:2]
    np.testing.assert_array_equal(metal[2], cpu[2])


@pytest.mark.parametrize("out", ["pinned_host", "device"])
def test_a_view_of_a_pinned_host_argument(out):
    """The host memory kind is the same unified pool on Metal: its buffers
    are arguments like any other."""
    def run(b):
        d = _dev(b)
        host = SingleDeviceSharding(d, memory_kind="pinned_host")
        x = jax.device_put(np.array(BASE, copy=True), host)
        f = J(lambda t: t.reshape(-1),
              out_shardings=host if out == "pinned_host" else None)
        y = f(x)
        return _overlap(y, x), y.sharding.memory_kind, _bits(y)

    cpu, metal = _both(run)
    assert cpu[0] is False
    assert metal[0] is False, "the reshape is the argument's storage"
    assert metal[1] == cpu[1]
    np.testing.assert_array_equal(metal[2], cpu[2])


def test_empty_buffers_have_distinct_pointers():
    """An empty buffer has no storage, but `unsafe_buffer_pointer` is a
    buffer's identity to jax: XLA:CPU gives each its own non-null address
    (stable for the buffer's life), and Metal reported 0 for all of them."""
    def run(b):
        d = _dev(b)
        x = jax.device_put(np.zeros((0, 3), np.float32), d)
        y = jax.device_put(x, d, may_alias=False)
        z = jax.device_put(np.zeros((0,), np.int8), d)
        w = J(lambda t: t * 2)(x)
        v = J(lambda t: t.reshape(3, 0))(x)
        arrs = (x, y, z, w, v)
        jax.block_until_ready(arrs)
        ps = [a.unsafe_buffer_pointer() for a in arrs]
        return ps, [a.unsafe_buffer_pointer() for a in arrs]

    cpu, metal = _both(run)
    for b, (ps, again) in (("cpu", cpu), ("metal", metal)):
        assert all(p != 0 for p in ps), (b, ps)
        assert len(set(ps)) == len(ps), (b, ps)
        assert ps == again, (b, "a pointer moved", ps, again)


# --- which outputs keep a shared allocation ----------------------------------

def _mlx_active_memory():
    """MLX's live device bytes, read from the vendored MLX the plugin loaded
    (the image whose name ends in libmlx_metaljax.dylib), or None."""
    libc = ctypes.CDLL(None)
    count, name = libc._dyld_image_count, libc._dyld_get_image_name
    count.restype = ctypes.c_uint32
    name.restype, name.argtypes = ctypes.c_char_p, [ctypes.c_uint32]
    for i in range(count()):
        n = name(i)
        if n and n.decode().endswith("/libmlx_metaljax.dylib"):
            f = ctypes.CDLL(n.decode())._ZN3mlx4core17get_active_memoryEv
            f.restype = ctypes.c_size_t
            return f
    return None


def _settled(active):
    """`active()` once it stops moving: a released buffer leaves MLX's live
    count when the last command buffer that used it completes, which can be
    a moment after the wait for it returned."""
    import time
    last = active()
    for _ in range(100):
        time.sleep(0.01)
        now = active()
        if now == last:
            return now
        last = now
    return last


_Y = np.arange(1 << 20, dtype=np.float32).reshape(1024, 1024)     # 4 MB


def _unravel_update():
    """A flat-parameter update handed back through unravel_pytree: the
    parameters are disjoint pieces of ONE updated flat vector (biases next
    to weights, unequal sizes)."""
    from jax.flatten_util import ravel_pytree
    shapes = {"b": (512,), "w0": (512, 512), "w1": (512, 512),
              "w2": (512, 512), "w3": (511, 512)}
    _, unravel = ravel_pytree({k: np.zeros(v, np.float32)
                               for k, v in shapes.items()})
    return lambda t: unravel(t.reshape(-1) * 0.5 + 1.0)


_HOLD_CASES = {
    # one output spans the others: the largest keeps the allocation, the
    # views of it are copied
    "(y[-1], y)": lambda t: ((y := t * 2)[-1], y),
    "(y[0], y)": lambda t: ((y := t * 2)[0], y),
    "(y[:2], y)": lambda t: ((y := t * 2)[:2], y),
    "(y[0], y[1:], y)": lambda t: ((y := t * 2)[0], y[1:], y),
    "(y, y[-1]) (control)": lambda t: ((y := t * 2), y[-1]),
    # pieces only: no output spans the allocation, none overlaps another,
    # and all of them keep it
    "jnp.split(y, 2)": lambda t: jnp.split(t * 2, 2),
    "jnp.split(y, 4)": lambda t: jnp.split(t * 2, 4),
    "array_split(y, 3)": lambda t: jnp.array_split(t * 2, 3),
    "unstack of y, 8 pieces": lambda t: tuple((t * 2).reshape(8, 128, 1024)),
    "unravel_pytree of an update": None,      # built below (imports)
}


@pytest.mark.parametrize("case", list(_HOLD_CASES))
def test_outputs_on_one_allocation_hold_only_their_own_bytes(case):
    """Outputs that are pieces of one computed value hold no more memory
    than their own bytes.  Where one output spans the others (y and views
    of y), it keeps the allocation and the views are copied -- the LARGEST
    keeps it, so what is copied is the row, not the whole value: keeping
    the first instead copied y whenever a view of it came first, and left
    the view holding y's whole allocation, twice the time and memory of the
    run (logs/jax0120/viewalias/review1-regression/order_cost.log).  Where
    the outputs are disjoint pieces that tile it (jnp.split, an unstack,
    unravel_pytree), all of them keep it and nothing is copied: copying
    all but the largest left that one pinning the whole allocation next to
    copies of the rest -- split4 held 1.75x its bytes and paid a copy per
    call (logs/jax0120/viewalias/review2-regression/mem2.log, ab.jsonl,
    unravel.jsonl).  Measured as MLX's live bytes the outputs hold, which
    is then their own bytes (give or take a page each)."""
    fn = _HOLD_CASES[case] or _unravel_update()

    def run(b):
        d = _dev(b)
        x = _put(_Y, d)
        f = jax.jit(fn)
        jax.block_until_ready(f(x))            # compiled, warm, released
        active = _mlx_active_memory() if b == "metal" else None
        before = _settled(active) if active else 0
        outs = jax.tree_util.tree_leaves(f(x))
        jax.block_until_ready(outs)
        held = _settled(active) - before if active else None
        sx = _span(x)
        so = [_span(o) for o in outs]
        on_out = [[k for k in range(j) if _ov(so[j], so[k])]
                  for j in range(len(so))]
        return ((held, sum(o.nbytes for o in outs), len(outs)), on_out,
                [_ov(t, sx) for t in so], [_bits(o) for o in outs])

    cpu, metal = _both(run)
    clean = [[] for _ in cpu[1]]
    assert cpu[1] == clean and not any(cpu[2]), cpu[1:3]
    assert metal[1] == clean, f"outputs overlap: {metal[1]}"
    assert not any(metal[2]), "an output is the argument's storage"
    held, own, n = metal[0]
    assert held is not None, "no libmlx_metaljax image in this process"
    assert held <= own + n * (64 << 10), (
        f"the outputs hold {held / _Y.nbytes:.2f} y for "
        f"{own / _Y.nbytes:.2f} y of their own: an output was copied while "
        "a smaller one (or a disjoint piece) kept the allocation")
    for g, w in zip(metal[3], cpu[3]):
        np.testing.assert_array_equal(g, w)


# --- what the sharing broke: a raw-pointer writer -----------------------------

@pytest.mark.parametrize("program", ["reshape", "suffix slice", "view of y"])
def test_a_raw_writer_through_an_output_leaves_the_rest(program):
    """FFI/interop code handed an output's address writes through it: the
    argument (and the program's other output) must not change -- they did on
    Metal while the output was their storage."""
    f = {"reshape": J(lambda t: (t.reshape(-1),)),
         "suffix slice": J(lambda t: (t[2:].reshape(-1),)),
         "view of y": J(lambda t: ((y := t * 2).reshape(-1), y))}[program]

    def run(b):
        x = _put(BASE, _dev(b))
        outs = f(x)
        jax.block_until_ready((x, outs))
        ctypes.c_float.from_address(outs[0].unsafe_buffer_pointer()).value = -9.0
        return (_read(outs[0])[0], _read(x),
                _read(outs[1]) if len(outs) > 1 else None)

    cpu, metal = _both(run)
    assert cpu[0] == metal[0] == -9.0      # the write itself is visible
    np.testing.assert_array_equal(metal[1], BASE)
    np.testing.assert_array_equal(cpu[1], BASE)
    if cpu[2] is not None:
        np.testing.assert_array_equal(metal[2], cpu[2])
        np.testing.assert_array_equal(metal[2], BASE * 2)


# --- donation: the one aliasing the contract allows ---------------------------

def _donating(fn, b, keep=(), host=BASE):
    """fn jitted with its first argument (`host`) donated; (the donated
    pointer, the outputs' pointers, outputs overlapping a kept argument,
    outputs overlapping each other, outputs' bits)."""
    d = _dev(b)
    x = _put(host, d)
    kept = [_put(h, d) for h in keep]
    # XLA:CPU's transfer is async, and its pointer before the transfer has
    # landed is not the buffer the donation then reuses.
    jax.block_until_ready((x, kept))
    p = x.unsafe_buffer_pointer()
    outs = jax.tree_util.tree_leaves(
        jax.jit(fn, donate_argnums=0)(x, *kept))
    jax.block_until_ready(outs)
    ps = [o.unsafe_buffer_pointer() for o in outs]
    on_kept = [[i for i, k in enumerate(kept) if _overlap(o, k)] for o in outs]
    on_out = [[k for k in range(j) if _overlap(outs[j], outs[k])]
              for j in range(len(outs))]
    return p, ps, on_kept, on_out, [_bits(o) for o in outs], x.is_deleted()


def test_a_donated_reshape_stays_zero_copy():
    """The donated buffer comes back as the reshape (XLA's reshape is a
    bitcast of the aliased buffer, and XLA:CPU reuses it too -- when it OWNS
    the buffer: a host array it took zero-copy, which depends on the numpy
    allocation's alignment, is copied instead, so CPU's pointer is not
    asserted).  The copy this file's fix makes must not reach a donated
    input."""
    cpu, metal = _both(lambda b: _donating(lambda t: t.reshape(-1), b))
    assert cpu[5] and metal[5]
    assert metal[1] == [metal[0]], "the donated reshape was copied"
    np.testing.assert_array_equal(metal[4][0], cpu[4][0])


def test_a_donated_identity_stays_zero_copy():
    """Metal hands the donated buffer itself back (XLA:CPU makes a fresh one
    here -- the contract allows either): the LoRA row's 2,255 donated
    identities are why it must stay a pointer, not a copy."""
    cpu, metal = _both(lambda b: _donating(lambda t: t, b))
    assert cpu[5] and metal[5]
    assert metal[1] == [metal[0]], "the donated identity was copied"
    np.testing.assert_array_equal(metal[4][0], cpu[4][0])


_DONATED_FOLDS = {
    "sum over a unit axis": (lambda t: jnp.sum(t, axis=1), _COL),
    "lax.reduce max over a unit dim": (lambda t: lax.reduce(
        t, np.float32(-np.inf), lax.max, (1,)), _COL),
    "bool any over a unit axis": (lambda t: jnp.any(t, axis=1), _BCOL),
    "cumsum over a length-1 axis": (lambda t: jnp.cumsum(t, axis=1), _COL),
    "a unit reduce_window": (lambda t: lax.reduce_window(
        t, np.float32(0), lax.add, (1, 1), (1, 1), "VALID"), BASE),
    "(sum over a unit axis, t * 2)": (lambda t: (jnp.sum(t, axis=1), t * 2),
                                      _COL),
}


@pytest.mark.parametrize("case", list(_DONATED_FOLDS))
def test_a_donated_reduce_fold_stays_zero_copy(case):
    """dd7c167's reduce folds hand the operand back reshaped (a reduce that
    keeps every element) or as is (a unit window): of a DONATED argument
    that is the donated buffer, zero-copy, like a donated reshape -- XLA:CPU
    reuses it too (logs/jax0120/viewalias/r4/hunt_fold-cpu.log).  Of a live
    one it is a copy (test_a_view_output_owns_its_storage's fold routes)."""
    fn, host = _DONATED_FOLDS[case]
    cpu, metal = _both(lambda b: _donating(fn, b, host=host))
    assert cpu[5] and metal[5]
    assert metal[1][0] == metal[0], "the donated fold was copied"
    assert all(not o for o in metal[3]), f"outputs overlap: {metal[3]}"
    for g, w in zip(metal[4], cpu[4]):
        np.testing.assert_array_equal(g, w)


_BACKS_ONE = {
    "(t, t.reshape)": (lambda t: (t, t.reshape(-1)), BASE),
    "(t.reshape, t)": (lambda t: (t.reshape(-1), t), BASE),
    "(t, t[:2])": (lambda t: (t, t[:2]), BASE),
    "(t, t, t.reshape)": (lambda t: (t, t, t.reshape(-1)), BASE),
    "(t.reshape, t.reshape(2, 12))": (lambda t: (t.reshape(-1),
                                                 t.reshape(2, 12)), BASE),
    "(t[:2], t[2:], t)": (lambda t: (t[:2], t[2:], t), BASE),
    # a convert that is the identity on the storage, next to a view
    # (review4-semantics/rv4-metal-BEFORE.out: both on the donated bytes)
    "(int4->int8, t[1:])": (lambda t: (t.astype(jnp.int8), t[1:]), _I4),
}


@pytest.mark.parametrize("case", list(_BACKS_ONE))
def test_a_donated_buffer_backs_one_output(case):
    """Donation licenses ONE output on the donated bytes, not two (disjoint
    pieces of the buffer each have bytes of their own:
    test_disjoint_pieces_of_a_donated_buffer_stay_on_it).  XLA:CPU aliases
    no output of another byte size -- an int4 argument is packed, its int8
    convert is not -- and then keeps the donated buffer, and so does Metal
    (tests/test_donation_consumed.py has the whole rule): a KEPT donor is a
    live argument, which no output may overlap, the storage-identity convert
    included."""
    fn, host = _BACKS_ONE[case]
    cpu, metal = _both(lambda b: _donating(fn, b, host=host))
    kept = host is _I4
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res[5] != kept, b
        assert sum(q == res[0] for q in res[1]) <= (0 if kept else 1), (
            b, res[0], res[1])
        assert all(not o for o in res[3]), f"{b}: outputs overlap: {res[3]}"
    if not kept:
        assert sum(q == metal[0] for q in metal[1]) == 1, (
            "no output kept the donated buffer (a copy donation did not need)")
    for g, w in zip(metal[4], cpu[4]):
        np.testing.assert_array_equal(g, w)


def test_a_donated_pmap_buffer_backs_one_output():
    """The same contract through a donating one-device pmap, whose psum is an
    identity: on 65731c9f both outputs sat on the donated bytes
    (review5-semantics/rv5-cmp-BEFORE.txt)."""
    def run(b):
        d = _dev(b)
        x = _put(BASE[None], d)
        jax.block_until_ready(x)
        s = _span(x)
        outs = jax.tree_util.tree_leaves(_pm(
            lambda u: (lax.psum(u, "i"), u.reshape(-1)), donate_argnums=0)(x))
        so = [_span(o) for o in outs]
        return ([j for j, t in enumerate(so) if _ov(t, s)], _ov(so[0], so[1]),
                [_bits(o) for o in outs], x.is_deleted())
    cpu, metal = _both(run)
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert len(res[0]) <= 1, f"{b}: outputs on the donated bytes: {res[0]}"
        assert not res[1], f"{b}: the two outputs overlap"
    assert metal[3], "the donated argument was not deleted"
    for g, w in zip(metal[2], cpu[2]):
        np.testing.assert_array_equal(g, w)


@pytest.mark.parametrize("case", ["(t[0], t.reshape)", "(t[-1], t.reshape)",
                                  "(t[:2], t.reshape(2, 12))"])
def test_a_donated_buffer_is_kept_by_its_largest_view(case):
    """Of the outputs on a donated buffer, the LARGEST keeps it (zero-copy)
    and the smaller ones are copied.  Keeping the first instead copied the
    whole-buffer view and left a row holding the donated allocation
    (logs/jax0120/viewalias/review1-regression/donor_choice.log)."""
    fn = {"(t[0], t.reshape)": lambda t: (t[0], t.reshape(-1)),
          "(t[-1], t.reshape)": lambda t: (t[-1], t.reshape(-1)),
          "(t[:2], t.reshape(2, 12))": lambda t: (t[:2],
                                                  t.reshape(2, 12))}[case]
    cpu, metal = _both(lambda b: _donating(fn, b))
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res[5]
        assert all(not o for o in res[3]), f"{b}: outputs overlap: {res[3]}"
    assert metal[1][1] == metal[0], (
        "the whole-buffer view was copied", metal[0], metal[1])
    assert metal[1][0] != metal[0]
    for g, w in zip(metal[4], cpu[4]):
        np.testing.assert_array_equal(g, w)


_DONATED_PIECES = {
    # name -> (fn, the pieces' byte offsets into the donated buffer).  Each
    # also returns t * 2, an output of t's own shape: without one, jax finds
    # the donation "not usable" and keeps t live -- and then every view of
    # it is copied (review2-regression/mem2.log's `don_halves` measured
    # exactly that: x2 never deleted, so the copies were the fix).
    "(t[:2], t[2:])": (lambda t: (t[:2], t[2:], t * 2), (0, 48)),
    "unstack": (lambda t: (*t, t * 2), (0, 24, 48, 72)),
    "(t[2:].reshape(-1), t[:2])": (
        lambda t: (t[2:].reshape(-1), t[:2], t * 2), (48, 0)),
}


@pytest.mark.parametrize("case", list(_DONATED_PIECES))
def test_disjoint_pieces_of_a_donated_buffer_stay_on_it(case):
    """Donation licenses an output on the donated bytes, and disjoint pieces
    overlap no byte: each stays where it is in the donated buffer, zero-copy
    (XLA:CPU computes t * 2 into the buffer and copies the pieces -- the
    contract allows either).  Keeping only the largest piece (the first of
    equals) copied the others and left that one pinning the whole donated
    allocation next to them."""
    fn, offsets = _DONATED_PIECES[case]
    cpu, metal = _both(lambda b: _donating(fn, b))
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res[5], f"{b}: the donation was not used"
        assert all(not o for o in res[3]), f"{b}: outputs overlap: {res[3]}"
    assert [q - metal[0] for q in metal[1][:len(offsets)]] == list(offsets), (
        "a piece was copied off the donated buffer", metal[0], metal[1])
    for g, w in zip(metal[4], cpu[4]):
        np.testing.assert_array_equal(g, w)


_LIVE_SIBLING = {
    # name -> (fn(a, b), which outputs stay on a's bytes)
    "(a.reshape(-1), b[:1] + 1)": (lambda a, b: (a.reshape(-1), b[:1] + 1),
                                   [True, False]),
    "(a[:1], a * 2, b[:1] + 1)": (lambda a, b: (a[:1], a * 2, b[:1] + 1),
                                  [True, False, False]),
    "(a, b[:1] + 1)": (lambda a, b: (a, b[:1] + 1), [True, False]),
    "(a.reshape(-1), b.reshape(-1))": (
        lambda a, b: (a.reshape(-1), b.reshape(-1)), [True, False]),
}


@pytest.mark.parametrize("case", list(_LIVE_SIBLING))
def test_a_donated_piece_next_to_its_live_sibling(case):
    """a and b are the halves of one jitted split -- on Metal two pieces of
    ONE allocation -- and a call donates a and reads b.  a's bytes are a's
    own (no two live buffers' bytes overlap), so a view of a stays on them,
    zero-copy, as before the fix and as on XLA:CPU (where the halves are two
    buffers); a view of b is a copy, b being live.  The previous rule copied
    every output on an allocation a live argument was on -- a's own reshape
    included -- and left the old allocation pinned by b next to the copy
    (logs/jax0120/viewalias/review3-regression/livepiece.log, mem.jsonl)."""
    fn, on_a = _LIVE_SIBLING[case]
    split = J(lambda t: jnp.split(t * 2, 2))
    f = J(fn, donate_argnums=0)

    def run(b):
        d = _dev(b)
        a, s = split(_put(np.arange(48, dtype=np.float32).reshape(8, 6), d))
        jax.block_until_ready((a, s))
        pa = a.unsafe_buffer_pointer()
        adjacent = s.unsafe_buffer_pointer() == pa + a.nbytes
        outs = jax.tree_util.tree_leaves(f(a, s))
        jax.block_until_ready(outs)
        ss = _span(s)
        so = [_span(o) for o in outs]
        return (adjacent, a.is_deleted(), [o.unsafe_buffer_pointer() == pa
                                           for o in outs],
                [_ov(t, ss) for t in so],
                [[k for k in range(j) if _ov(so[j], so[k])]
                 for j in range(len(so))],
                [_bits(o) for o in outs], _bits(s))

    cpu, metal = _both(run)
    assert metal[0], "the split's halves are no longer one allocation on Metal"
    clean = [[] for _ in on_a]
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res[1], f"{b}: the donation was not used"
        assert not any(res[3]), f"{b}: an output on the live half: {res[3]}"
        assert res[4] == clean, f"{b}: outputs overlap: {res[4]}"
    assert metal[2] == on_a, (
        "which outputs stayed on the donated half's bytes", metal[2], on_a)
    for g, w in zip(metal[5], cpu[5]):
        np.testing.assert_array_equal(g, w)
    np.testing.assert_array_equal(metal[6], cpu[6])


@pytest.mark.parametrize("case", ["(d * 1, k.reshape)",
                                  "(d.reshape, k.reshape)"])
def test_a_donated_call_still_protects_its_live_argument(case):
    """Donating one argument licenses nothing about the others: a view of
    the live one is a copy (and the donated one's view may stay)."""
    fn = {"(d * 1, k.reshape)": lambda d, k: (d * 1, k.reshape(-1)),
          "(d.reshape, k.reshape)": lambda d, k: (d.reshape(-1),
                                                  k.reshape(-1))}[case]
    cpu, metal = _both(lambda b: _donating(fn, b, keep=(BASE,)))
    assert cpu[2] == [[], []]
    assert metal[2] == [[], []], f"outputs on the live argument: {metal[2]}"
    assert metal[3] == [[], []], f"outputs overlap: {metal[3]}"
    for g, w in zip(metal[4], cpu[4]):
        np.testing.assert_array_equal(g, w)


def test_two_donated_arguments_each_back_one_output():
    """(a, a.reshape, b * 1) with a and b donated: a's storage backs one
    output, the reshape gets its own."""
    def run(b):
        d = _dev(b)
        xs = [_put(BASE, d), _put(BASE + 1, d)]
        jax.block_until_ready(xs)
        pa = xs[0].unsafe_buffer_pointer()
        outs = J(lambda a, c: (a, a.reshape(-1), c * 1),
                 donate_argnums=(0, 1))(*xs)
        jax.block_until_ready(outs)
        on_out = [[k for k in range(j) if _overlap(outs[j], outs[k])]
                  for j in range(len(outs))]
        on_a = sum(o.unsafe_buffer_pointer() == pa for o in outs)
        return on_out, on_a, [_bits(o) for o in outs]

    cpu, metal = _both(run)
    assert cpu[0] == [[], [], []] and cpu[1] <= 1
    assert metal[0] == [[], [], []], f"outputs overlap: {metal[0]}"
    assert metal[1] == 1, "a's buffer backs no output, or two"
    for g, w in zip(metal[2], cpu[2]):
        np.testing.assert_array_equal(g, w)


# --- a run paused in a host callback -----------------------------------------

def _paused_run(b, inner, same_thread):
    """f(x) = (pure_callback(cb, x), x.reshape(-1)) with x NOT donated; while
    f is inside cb -- where Metal's run yields the submission lock -- g(x)
    DONATES x, from another thread or from cb itself.  The view f returns
    and g's output must not share storage."""
    d = _dev(b)
    x = _put(BASE, d)
    g = J({"identity": lambda u: u,
           "reshape": lambda u: u.reshape(-1)}[inner], donate_argnums=0)
    armed, in_cb, g_done = (threading.Event() for _ in range(3))
    box = {}

    def donate_x():
        try:
            box["h"] = g(x)
            jax.block_until_ready(box["h"])
        except Exception as e:                       # noqa: BLE001
            box["err"] = f"{type(e).__name__}: {e}"
        g_done.set()

    def cb(v):
        if armed.is_set():
            if same_thread:
                donate_x()
            else:
                in_cb.set()
                # bounded: XLA:CPU runs the donation only after f
                box["inside"] = g_done.wait(2.0)
        return np.zeros((), np.float32)

    f = J(lambda t: (jax.pure_callback(
        cb, jax.ShapeDtypeStruct((), jnp.float32), t), t.reshape(-1)))
    jax.block_until_ready(f(_put(BASE, d)))      # both compiled, unarmed
    jax.block_until_ready(g(_put(BASE, d)))
    armed.set()
    other = None
    if not same_thread:
        other = threading.Thread(target=lambda: (in_cb.wait(10.0), donate_x()))
        other.start()
    _, r = f(x)
    jax.block_until_ready(r)
    if other is not None:
        other.join(30.0)
    h = box.get("h")
    assert h is not None, box.get("err")
    res = {"inside": box.get("inside"), "deleted": x.is_deleted(),
           "overlap": _overlap(r, h)}
    # what the sharing breaks: a raw write through g's output reached f's
    ctypes.c_float.from_address(h.unsafe_buffer_pointer()).value = 99.0
    res["r"] = _read(r)
    res["h0"] = float(_read(h).reshape(-1)[0])
    return res


@pytest.mark.parametrize("inner", ["identity", "reshape"])
def test_a_donation_while_the_run_waits_in_a_callback(inner):
    """Another thread donates the running program's undonated argument
    while the run is inside a host callback.  The run still reads it, and
    its view of it was left uncopied: the argument's buffer was deleted by
    the time the outputs were checked, so nothing held its allocation in
    the table -- but the donating program's output did, and a write through
    one changed the other (logs/jax0120/viewalias/review3-semantics/
    r3race2-*.out).  The check now reads the arguments as the run TOOK them
    (metal_executable.cc `ArgEntry`).  XLA:CPU orders the donation after the
    run; Metal runs it inside the callback, which is the premise here."""
    cpu, metal = _both(lambda b: _paused_run(b, inner, same_thread=False))
    assert metal["inside"] is True, (
        "the donating thread no longer runs while the callback waits: this "
        "test no longer reaches the race")
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res["deleted"], b
        assert not res["overlap"], (
            f"{b}: the run's view of x shares storage with the donation's "
            "output")
        np.testing.assert_array_equal(res["r"], BASE.reshape(-1), err_msg=b)
        assert res["h0"] == 99.0, b


@pytest.mark.parametrize("inner", ["identity", "reshape"])
def test_a_callback_that_donates_its_runs_argument(inner):
    """The same, with the callback ITSELF donating the run's argument (on
    the run's own thread, one execute nested in another).  XLA:CPU
    deadlocks on this program -- the donation waits for the run it is
    called from -- so Metal is held to the contract alone: no live buffer
    shares another's bytes (review3-semantics/r3race-*.out)."""
    with jax.default_device(_dev("metal")):
        res = _paused_run("metal", inner, same_thread=True)
    assert res["deleted"]
    assert not res["overlap"], "the run's view of x is the donation's output"
    np.testing.assert_array_equal(res["r"], BASE.reshape(-1))
    assert res["h0"] == 99.0


@pytest.mark.parametrize("inner", ["identity", "reshape"])
def test_a_second_donation_while_the_first_waits_in_a_callback(inner):
    """f(x) DONATES x and waits in a host callback; meanwhile another thread
    donates x to g.  XLA:CPU deleted x at f's call and refuses g ("Array has
    been deleted"); Metal deleted it only after f's run, so g took it too
    and both outputs sat on x's bytes (logs/jax0120/viewalias/r4/
    dbldon-*.out).  Now a donation in flight refuses a second one
    (MetalBuffer `donation_in_flight`), and f's output is x's alone."""
    view = {"identity": lambda u: u, "reshape": lambda u: u.reshape(-1)}[inner]

    def run(b):
        d = _dev(b)
        x = _put(BASE, d)
        g = J(lambda u: u.reshape(-1), donate_argnums=0)
        armed, in_cb, g_done = (threading.Event() for _ in range(3))
        box = {}

        def cb(v):
            if armed.is_set():
                in_cb.set()
                box["inside"] = g_done.wait(2.0)
            return np.zeros((), np.float32)

        def donate_again():
            in_cb.wait(10.0)
            try:
                box["h"] = g(x)
                jax.block_until_ready(box["h"])
            except Exception as e:                   # noqa: BLE001
                box["err"] = f"{type(e).__name__}: {e}"
            g_done.set()

        f = J(lambda t: (jax.pure_callback(
            cb, jax.ShapeDtypeStruct((), jnp.float32), t), view(t)),
            donate_argnums=0)
        jax.block_until_ready(f(_put(BASE, d)))     # both compiled, unarmed
        jax.block_until_ready(g(_put(BASE, d)))
        armed.set()
        other = threading.Thread(target=donate_again)
        other.start()
        _, r = f(x)
        jax.block_until_ready(r)
        other.join(30.0)
        h = box.get("h")
        return {"inside": box.get("inside"), "err": box.get("err"),
                "deleted": x.is_deleted(),
                "overlap": h is not None and _overlap(r, h),
                "r": _read(r).reshape(-1)}

    cpu, metal = _both(run)
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res["deleted"], b
        assert not res["overlap"], f"{b}: two donations' outputs share x"
        assert res["err"] is not None, f"{b}: the second donation ran"
        np.testing.assert_array_equal(res["r"], BASE.reshape(-1), err_msg=b)
    assert "deleted" in cpu["err"], cpu["err"]
    assert "donated to an execute that is still running" in metal["err"], (
        metal["err"])


# --- a donating run that FAILS ------------------------------------------------

def _redonate(x):
    """Donate x once more (jit(reshape)): its bits, or the error."""
    try:
        y = J(lambda t: t.reshape(-1), donate_argnums=0)(x)
        return _bits(y), x.is_deleted()
    except Exception as e:                           # noqa: BLE001
        return f"{type(e).__name__}: {e}", None


def _callback_raises(b):
    """f(x) donates x, and its host callback raises."""
    d = _dev(b)
    x = _put(BASE, d)
    jax.block_until_ready(x)

    def boom(v):
        raise RuntimeError("the test's own callback failure")

    f = J(lambda t: (jax.pure_callback(
        boom, jax.ShapeDtypeStruct((), jnp.float32), t[:1]), t.reshape(-1)),
        donate_argnums=0)
    try:
        jax.block_until_ready(f(x))
        err = None
    except Exception as e:                           # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    deleted = x.is_deleted()
    return {"err": err, "deleted": deleted,
            "again": None if deleted else _redonate(x)}


def _refused_after_marking(b):
    """g(y, x) donates both while f(x), which donates x, waits in a host
    callback: g is refused at x, after it has taken y."""
    d = _dev(b)
    x, y = _put(BASE, d), _put(BASE + 100, d)
    jax.block_until_ready((x, y))
    armed, in_cb, g_done = (threading.Event() for _ in range(3))
    box = {}

    def cb(v):
        if armed.is_set():
            in_cb.set()
            box["inside"] = g_done.wait(2.0)
        return np.zeros((), np.float32)

    f = J(lambda t: (jax.pure_callback(
        cb, jax.ShapeDtypeStruct((), jnp.float32), t[:1]), t * 2),
        donate_argnums=0)
    g = J(lambda u, t: (u * 3, t * 3), donate_argnums=(0, 1))
    jax.block_until_ready(f(_put(BASE, d)))         # both compiled, unarmed
    jax.block_until_ready(g(_put(BASE, d), _put(BASE, d)))

    def donate_both():
        in_cb.wait(10.0)
        try:
            jax.block_until_ready(g(y, x))
            box["err"] = None
        except Exception as e:                       # noqa: BLE001
            box["err"] = f"{type(e).__name__}: {e}"
        g_done.set()

    armed.set()
    other = threading.Thread(target=donate_both)
    other.start()
    _, r = f(x)
    jax.block_until_ready(r)
    other.join(30.0)
    deleted = y.is_deleted()
    return {"err": box.get("err"), "inside": box.get("inside"),
            "x_deleted": x.is_deleted(), "r": _read(r), "deleted": deleted,
            "again": None if deleted else _redonate(y)}


@pytest.mark.parametrize("how", ["a host callback raises",
                                 "refused after taking another argument"])
def test_a_failed_donating_run_leaves_its_buffer_redonatable(how):
    """A donating execute marks each donated argument in flight at entry
    (MetalBuffer `donation_in_flight`) and deletes it after a run that
    succeeds; one that FAILS or is refused must put every mark back
    (metal_executable.cc `DonationsInFlight`), or the buffer is refused
    forever: a training step retried after one failure would fail on every
    retry.  Two of RunOnce's exits: the run's exception (a host callback
    raising) and a refusal in the argument loop after an earlier argument
    was taken (the second donation of a buffer in flight;
    test_a_refused_donated_output_copy_leaves_its_buffer_redonatable has
    the governor's).  Metal leaves a failed run's donated buffer the
    caller's, intact, and it donates again.  XLA:CPU deletes a donated
    buffer at the CALL, so its failed run's buffer is gone (no re-donation
    to compare), while the refused call -- refused by jax there, x is
    already deleted -- leaves the other argument alone on both
    (logs/jax0120/viewalias/review4-regression/guard.log)."""
    run = {"a host callback raises": _callback_raises,
           "refused after taking another argument": _refused_after_marking}[
        how]
    cpu, metal = _both(run)
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res["err"] is not None, f"{b}: the run did not fail"
    host = BASE
    if how == "a host callback raises":
        assert "callback failure" in metal["err"], metal["err"]
    else:
        host = BASE + 100
        assert metal["inside"] is True, (
            "the refused call no longer runs while the callback waits: this "
            "test no longer reaches the in-flight refusal")
        assert "deleted" in cpu["err"], cpu["err"]
        assert "donated to an execute that is still running" in metal["err"], (
            metal["err"])
        for b, res in (("cpu", cpu), ("metal", metal)):
            assert res["x_deleted"], b
            np.testing.assert_array_equal(res["r"], BASE * 2, err_msg=b)
            assert not res["deleted"], f"{b}: the refused call deleted y"
            assert not isinstance(res["again"][0], str), (b, res["again"])
            np.testing.assert_array_equal(res["again"][0],
                                          _bits(host.reshape(-1)), err_msg=b)
    assert not metal["deleted"], "the failed run deleted its donated buffer"
    again, deleted_after = metal["again"]
    assert not isinstance(again, str), (
        f"the failed run left its donated buffer unusable: {again}")
    np.testing.assert_array_equal(again, _bits(host.reshape(-1)))
    assert deleted_after, "the re-donation did not delete the buffer"


_KV_CHILD = r"""
import json, re, sys
import numpy as np, jax, jax.numpy as jnp
from jax import lax
dev = jax.devices("metal")[0]
KV = (2, 256, 128)
BASE = np.arange(np.prod(KV), dtype=np.float32).reshape(KV)

def kv_loop(c):
    def body(s):
        i, c = s
        k = lax.dynamic_update_slice(c[0:1], jnp.full((1, 1, KV[2]), -1.0),
                                     (0, i, 0))
        v = lax.dynamic_update_slice(c[1:2], jnp.full((1, 1, KV[2]), -2.0),
                                     (0, i, 0))
        return i + 1, jnp.concatenate([k, v], axis=0)
    return lax.while_loop(lambda s: s[0] < KV[1] // 2, body,
                          (jnp.int32(0), c))[1]

for name, f in (("plain", jax.jit(kv_loop, donate_argnums=0)),
                ("with a view", jax.jit(
                    lambda c: (lambda r: (r, r.reshape(-1)))(kv_loop(c)),
                    donate_argnums=0))):
    for rep in range(2):
        x = jax.device_put(np.array(BASE, copy=True), dev)
        outs = f(x)
        outs = outs if isinstance(outs, tuple) else (outs,)
        ps = [o.unsafe_buffer_pointer() for o in outs]
        print("KV " + json.dumps({
            "case": name, "deleted": x.is_deleted(),
            "distinct": len(set(ps)) == len(ps),
            "sum": float(np.asarray(outs[0]).astype(np.float64).sum())}),
            flush=True)
"""


def test_the_kv_inplace_rewrite_still_writes_in_place():
    """The decode-loop cache (a donated, stacked [k; v] carry rebuilt from
    slices of itself) is still rewritten into in-place window writes, and
    MLX still writes them into the carry's buffer: of the 256 slice updates
    a call makes, all but the first iteration's donate -- the counts
    METALJAX_DEBUG prints, unchanged by the fix (255/1, then 254/2 with the
    speculative step, give or take the GPU's timing).  A view of the result
    next to it is its own storage."""
    env = dict(os.environ, JAX_PLATFORMS="metal", METALJAX_DEBUG="1")
    proc = subprocess.run([sys.executable, "-c", _KV_CHILD], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    text = proc.stdout + proc.stderr
    assert "kv inplace: rewrote carry" in text, text[-2000:]
    counts = [(int(a), int(b)) for a, b in re.findall(
        r"jit_\w+: .*?slice_update_donated=(\d+) slice_update_copied=(\d+)",
        text)]
    counts = [c for c in counts if sum(c) > 0]
    assert len(counts) == 4, counts
    # How many of a call's updates find their carry still pinned by an
    # in-flight command buffer depends on GPU timing: measured 1-4 copied per
    # call, before the fix and after alike (logs/jax0120/viewalias/kvrep-*).
    for donated, copied in counts:
        assert donated + copied == 256 and copied <= 8, counts
    rows = [json.loads(ln[3:]) for ln in proc.stdout.splitlines()
            if ln.startswith("KV ")]
    want = float(np.where(
        np.arange(256)[None, :, None] < 128,
        np.array([-1.0, -2.0])[:, None, None],
        np.arange(2 * 256 * 128, dtype=np.float64).reshape(2, 256, 128)).sum())
    assert len(rows) == 4
    for r in rows:
        assert r["deleted"] and r["distinct"], r
        assert r["sum"] == want, (r, want)


# --- the check's own bookkeeping ---------------------------------------------

_DEALIAS_CHILD = r"""
import sys
import numpy as np, jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
dev = jax.devices("metal")[0]
N = int(sys.argv[1])
put = lambda h: jax.device_put(np.array(h, copy=True), dev)
base = np.arange(24, dtype=np.float32).reshape(4, 6)
_, unravel = ravel_pytree({"b": np.zeros(6, np.float32),
                           "w": np.zeros((3, 6), np.float32)})

def add(a, b): return a + b
def io200(*t): return tuple(u * 2 + 1 for u in t)
def donated_identities(*t): return t
def donated_view_flat(*t): return (*t[:-1], t[-1].reshape(-1))
def donated_view_square(*t): return (*t[:-1], t[-1].reshape(4, 4))
def split_pieces(t): return jnp.split(t * 2, 4)
def unstack_pieces(t): return tuple(t * 2)
def unravel_update(t): return unravel(t.reshape(-1) * 0.5 + 1.0)
def donated_halves(t): return (t[:2], t[2:], t * 2)
def view_of_argument(t): return t.reshape(-1)
def value_and_row(t): return ((y := t * 2), y[0])
def donated_piece_view(a, b): return (a.reshape(-1), b[:1] + 1)

a, b = put(np.ones(1000, np.float32)), put(np.ones(1000, np.float32))
f = jax.jit(add)
for _ in range(N): f(a, b)
xs = [put(np.full(64, i, np.float32)) for i in range(200)]
f = jax.jit(io200)
for _ in range(N): f(*xs)
f = jax.jit(donated_identities, donate_argnums=tuple(range(200)))
st = tuple(put(np.full((4, 4), i, np.float32)) for i in range(200))
for _ in range(N): st = f(*st)
fs = [jax.jit(g, donate_argnums=tuple(range(200)))
      for g in (donated_view_flat, donated_view_square)]
for k in range(2 * N): st = fs[k % 2](*st)
x = put(base)
for g in (split_pieces, unstack_pieces, unravel_update, view_of_argument,
          value_and_row):
    f = jax.jit(g)
    for _ in range(N): f(x)
f = jax.jit(donated_halves, donate_argnums=0)
for _ in range(N): f(put(base))
np.asarray(f(put(base))[1])
split = jax.jit(lambda t: jnp.split(t * 2, 2))
f = jax.jit(donated_piece_view, donate_argnums=0)
for _ in range(N): f(*split(x))
"""


def test_the_check_copies_only_overlapping_bytes():
    """What METALJAX_DEBUG counts per execute (`dealias=copies(+checked
    tables, internal kept)`), the overhead's guard: no copy where no byte is
    shared -- plain programs, donated identities, a donated view, and the
    disjoint pieces of one value (jnp.split, an unstack, unravel_pytree, a
    donated buffer's halves next to an output of its shape, which keeps the
    donation usable), which copied all but one piece before, and a view of
    a donated piece next to its live sibling, which a live argument on the
    same allocation copied before -- and
    the holder table only now and then where nothing is shared at all (the
    sole-holder test can fail on GPU timing: measured 3 of 18,003 plain
    executes).  The controls copy exactly one output per call."""
    n = 30
    env = dict(os.environ, JAX_PLATFORMS="metal", METALJAX_DEBUG="1")
    proc = subprocess.run([sys.executable, "-c", _DEALIAS_CHILD, str(n)],
                          env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    got = {}
    for name, c, k, i in re.findall(
            r"\] jit_(\w+): .*?dealias=(\d+)\(\+checked (\d+), "
            r"internal (\d+)\)", proc.stderr):
        row = got.setdefault(name, [0, 0, 0, 0])
        row[0] += 1
        row[1] += int(c)
        row[2] += int(k)
        row[3] += int(i)
    calls = {"donated_view_flat": n, "donated_view_square": n,
             "donated_halves": n + 1}
    nothing_shared = ("add", "io200", "donated_identities")
    for name in nothing_shared + (
            "donated_view_flat", "donated_view_square", "split_pieces",
            "unstack_pieces", "unravel_update", "donated_halves",
            "donated_piece_view"):
        execs, copies, checked, _ = got.get(name, (0, 0, 0, 0))
        assert execs == calls.get(name, n), (name, got)
        assert copies == 0, f"{name}: {copies} dealias copies in {execs} calls"
        if name in nothing_shared:
            assert checked < execs // 2, (
                f"{name}: the holder table in {checked} of {execs} calls")
    for name in ("view_of_argument", "value_and_row"):
        execs, copies, _, _ = got.get(name, (0, 0, 0, 0))
        assert execs == n and copies == n, (name, got.get(name))


_TIMING_CHILD = r"""
import numpy as np, jax, jax.numpy as jnp, sys
from jax.flatten_util import ravel_pytree
dev = jax.devices("metal")[0]
put = lambda h: jax.device_put(np.array(h, copy=True), dev)
tree = {f"p{i}": np.zeros((64, 16 + i % 7), np.float32) for i in range(3000)}
flat, unravel = ravel_pytree(tree)
x = put(np.asarray(flat) + 1)
rows = put(np.ones((3000, 16), np.float32))

def computed3000(t): return tuple(r * 2 for r in t)
def unravel3000(t): return unravel(t * 0.5 + 1.0)
def overlap3000(t):
    leaves = jax.tree_util.tree_leaves(unravel(t * 0.5 + 1.0))
    return (*leaves, leaves[7].reshape(-1)[:5])

for g, a in ((computed3000, rows), (unravel3000, x), (overlap3000, x)):
    f = jax.jit(g)
    print("BEGIN " + g.__name__, file=sys.stderr, flush=True)
    for _ in range(50):
        outs = f(a)
    np.asarray(jax.tree_util.tree_leaves(outs)[-1])
    print("END", file=sys.stderr, flush=True)
"""


def test_the_holder_table_is_linear_in_the_pieces():
    """The cost guard of the pieces path: a step that returns many disjoint
    pieces of one value builds the holder table on EVERY call and copies
    nothing, so the table's cost is all it adds.  Inserting each kept span
    into a sorted vector made that quadratic -- 3,000 unravel leaves spent
    ~450 us per call there (review3-regression/timing.log) -- where a check
    that the pieces are in offset order and one sweep are linear.  Measured
    as METALJAX_TIMING's `contig` phase (the materialization check, the
    table and the copies) against a 3,000-output program that needs no
    table; with one overlapping view among the pieces only that stretch of
    two runs the largest-first pass (logs/jax0120/viewalias/r4/timing-*).

    The child runs at the plugin's own command-buffer cadence: how many of
    the computed outputs need a check depends on where the buffers split, so
    an MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER override (a cadence
    sweep) moved `checked` past its bound without touching the table."""
    env = dict(os.environ, JAX_PLATFORMS="metal", METALJAX_DEBUG="1",
               METALJAX_TIMING="1")
    env.pop("MLX_MAX_OPS_PER_BUFFER", None)
    env.pop("MLX_MAX_MB_PER_BUFFER", None)
    proc = subprocess.run([sys.executable, "-c", _TIMING_CHILD], env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    got, cur = {}, None
    for ln in proc.stderr.splitlines():
        if ln.startswith("BEGIN "):
            cur = got.setdefault(ln[6:], {"contig": [], "copies": 0,
                                          "checked": 0})
        elif ln.startswith("END"):
            cur = None
        elif cur is not None:
            m = re.search(r"\[metaljax-timing\] .*?contig=(\d+) ", ln)
            if m:
                cur["contig"].append(int(m.group(1)))
            m = re.search(r"dealias=(\d+)\(\+checked (\d+)", ln)
            if m:
                cur["copies"] += int(m.group(1))
                cur["checked"] += int(m.group(2))
    med = {k: float(np.median(v["contig"][10:])) for k, v in got.items()}
    assert set(med) == {"computed3000", "unravel3000", "overlap3000"}, got
    assert all(len(v["contig"]) == 50 for v in got.values()), got
    assert got["computed3000"]["checked"] < 25, got["computed3000"]
    assert got["unravel3000"]["checked"] == 50, got["unravel3000"]
    assert got["unravel3000"]["copies"] == 0, got["unravel3000"]
    assert got["overlap3000"]["copies"] == 50, got["overlap3000"]
    base = med["computed3000"]
    assert med["unravel3000"] <= base + 120, (
        f"the table over 3,000 pieces: {med['unravel3000']} us against "
        f"{base} us without one")
    assert med["overlap3000"] <= base + 200, (
        f"3,000 pieces and one overlapping view: {med['overlap3000']} us "
        f"against {base} us without a table")


# --- outputs that are one array: Program::run's duplicate pass -----------------

_DUPLICATES = {
    # past the pairwise scan's 16 outputs, where the hash set runs
    "40 x one computed value": J(lambda t: (t * 2,) * 40),
    "64 outputs, every 3rd a repeat": J(lambda t: (lambda vs: tuple(
        vs[i % 5] if i % 3 == 0 else t * i for i in range(64)))(
            [t + k for k in range(5)])),
    "30 x the argument": J(lambda t: (t,) * 30),
    "2 x 20 repeats, interleaved": J(lambda t: (lambda a, b: tuple(
        a if i % 2 else b for i in range(40)))(t * 2, t - 1)),
    "8 x one value (the pairwise scan)": J(lambda t: (t * 3,) * 8),
}


@pytest.mark.parametrize("case", list(_DUPLICATES))
def test_outputs_that_are_one_array_are_separate_buffers(case):
    """Control (passes before and after): every output its own buffer, the
    values XLA:CPU's, on both the pairwise path and the hashed one."""
    _check_owned(_DUPLICATES[case])


def test_a_donated_identity_repeated_backs_one_output():
    """Control: `(t,) * 30` with t donated -- the lowering names every output
    an identity of the donated argument, and only the duplicate pass keeps
    them apart: one output on the donated buffer, 29 copies, no overlap."""
    cpu, metal = _both(lambda b: _donating(lambda t: (t,) * 30, b))
    for b, res in (("cpu", cpu), ("metal", metal)):
        assert res[5], b
        assert sum(q == res[0] for q in res[1]) <= 1, (b, res[1])
        assert all(not o for o in res[3]), f"{b}: outputs overlap: {res[3]}"
    assert sum(q == metal[0] for q in metal[1]) == 1
    for g, w in zip(metal[4], cpu[4]):
        np.testing.assert_array_equal(g, w)


_DUP_TIMING_CHILD = r"""
import numpy as np, jax, sys
from jax.flatten_util import ravel_pytree
dev = jax.devices("metal")[0]
progs = {}
for n in (1000, 3000):
    tree = {f"p{i:05d}": np.zeros((8 + i % 5,), np.float32) for i in range(n)}
    flat, unravel = ravel_pytree(tree)
    x = jax.device_put(np.asarray(flat), dev)
    f = jax.jit((lambda u: lambda t: u(t * 0.5 + 1.0))(unravel))
    np.asarray(jax.tree_util.tree_leaves(f(x))[-1])   # compiled, warm
    progs[n] = (f, x)
# Interleaved blocks, so that drift (another job, thermal) lands on both
# sizes alike; the first calls of a block are dropped by the parent.
for _ in range(4):
    for n in (1000, 3000):
        f, x = progs[n]
        print(f"BEGIN {n}", file=sys.stderr, flush=True)
        for _ in range(30):
            outs = f(x)
        np.asarray(jax.tree_util.tree_leaves(outs)[-1])
        print("END", file=sys.stderr, flush=True)
"""


def test_the_duplicate_pass_is_linear_in_the_outputs():
    """The duplicate pass compared every output with every earlier one:
    ~1 ms per call at 3,000 outputs (unravel_pytree-shaped programs), where
    the program itself takes ~0.2 ms to run.  Measured as METALJAX_TIMING's
    `run` phase (Program::run, which ends with the pass) at 1,000 and 3,000
    outputs: tripling the outputs multiplied it by ~6.6 before
    (logs/jax0120/donfollow/timing_a.log: 193 -> 1,275 us) and by ~3.3 with
    the hash set (71 -> 232 us).  A wall-clock ratio, so the median of 100
    calls per size, in interleaved blocks, against a bound of 5x: between
    the two, with room for a loaded machine on either side."""
    env = dict(os.environ, JAX_PLATFORMS="metal", METALJAX_TIMING="1")
    proc = subprocess.run([sys.executable, "-c", _DUP_TIMING_CHILD], env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    got, cur = {}, None
    for ln in proc.stderr.splitlines():
        if ln.startswith("BEGIN "):
            cur = []
            got.setdefault(int(ln[6:]), []).append(cur)
        elif ln.startswith("END"):
            cur = None
        elif cur is not None:
            m = re.search(r"\[metaljax-timing\] .*? run=(\d+) ", ln)
            if m:
                cur.append(int(m.group(1)))
    assert sorted(got) == [1000, 3000] and all(
        len(b) == 30 for v in got.values() for b in v) and all(
        len(v) == 4 for v in got.values()), got
    med = {n: float(np.median([t for b in v for t in b[5:]]))
           for n, v in got.items()}
    assert med[3000] <= 5.0 * med[1000], (
        f"run phase {med[1000]} us at 1,000 outputs, {med[3000]} us at "
        f"3,000: superlinear")


_GOV_CHILD = r"""
import ctypes, json, os, sys, time
import numpy as np, jax, jax.numpy as jnp


class _RU(ctypes.Structure):   # rusage_info_v2, whole: the kernel writes all of it
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups",
        "ri_interrupt_wkups", "ri_pageins", "ri_wired_size", "ri_resident_size",
        "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime",
        "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups",
        "ri_child_interrupt_wkups", "ri_child_pageins",
        "ri_child_elapsed_abstime", "ri_diskio_bytesread",
        "ri_diskio_byteswritten")]


libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


def foot_mb():
    r = _RU()
    libc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(r))
    return r.ri_phys_footprint >> 20


def clear_mlx_cache():
    libc._dyld_get_image_name.restype = ctypes.c_char_p
    for i in range(libc._dyld_image_count()):
        name = libc._dyld_get_image_name(i).decode()
        if name.endswith("libmlx_metaljax.dylib"):
            ctypes.CDLL(name)._ZN3mlx4core11clear_cacheEv()


R = 131072                      # 512 MB of float32, made on the device
x = jax.jit(lambda: (jnp.arange(R * 1024, dtype=jnp.int32) % 7).astype(
    jnp.float32).reshape(R, 1024))()
pad = jax.jit(lambda: jnp.ones((R, 1024), jnp.float32))()
head = jax.jit(lambda t: t.reshape(-1)[:16] * 1)
np.asarray(head(x)), np.asarray(head(pad))
g = jax.jit(lambda t: t.reshape(-1)).lower(x).compile()
# donated: the identity keeps x's storage, and its reshape is the copy
gd = jax.jit(lambda t: (t, t.reshape(-1)), donate_argnums=0).lower(x).compile()
clear_mlx_cache()
time.sleep(1.0)       # the OS takes released Metal pages back asynchronously
res = {"foot_mb": foot_mb()}
if sys.argv[1] == "budget":
    try:
        y = g(x)
        res["first"] = "ok"
        del y
    except Exception as e:                                  # noqa: BLE001
        res["first"] = " ".join(str(e).split())[:400]
    res["x_after"] = np.asarray(head(x)).tolist()
    del pad           # 512 MB the governor's hard line can give back
    try:
        y = g(x)
        res["retry"] = "ok"
        res["retry_own"] = y.unsafe_buffer_pointer() != x.unsafe_buffer_pointer()
        res["retry_head"] = np.asarray(head(y)).tolist()
    except Exception as e:                                  # noqa: BLE001
        res["retry"] = " ".join(str(e).split())[:400]
elif sys.argv[1] == "donated":
    px = x.unsafe_buffer_pointer()
    try:
        y = gd(x)
        res["first"] = "ok"
        del y
    except Exception as e:                                  # noqa: BLE001
        res["first"] = " ".join(str(e).split())[:400]
    res["x_deleted"] = x.is_deleted()
    res["x_after"] = None if x.is_deleted() else np.asarray(head(x)).tolist()
    del pad
    try:
        y = gd(x)
        res["retry"] = "ok"
        res["x_deleted_after"] = x.is_deleted()
        res["retry_heads"] = [np.asarray(head(o)).tolist() for o in y]
        res["retry_ptrs"] = [o.unsafe_buffer_pointer() == px for o in y]
    except Exception as e:                                  # noqa: BLE001
        res["retry"] = " ".join(str(e).split())[:400]
print("GOV " + json.dumps(res), flush=True)
"""


def _gov_child(mode, **extra):
    env = dict(os.environ, JAX_PLATFORMS="metal", METALJAX_MEM_STALL_MS="200",
               **extra)
    proc = subprocess.run([sys.executable, "-c", _GOV_CHILD, mode], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    rows = [json.loads(ln[4:]) for ln in proc.stdout.splitlines()
            if ln.startswith("GOV ")]
    assert len(rows) == 1, proc.stdout[-2000:]
    return rows[0]


_GOV_PROBE = {}


def _gov_budget():
    """METALJAX_MEM_BUDGET_MB for the budgeted children: 256 MB above the
    footprint an unbudgeted run of the same child measures at that point
    (one probe per session)."""
    if "probe" not in _GOV_PROBE:
        _GOV_PROBE["probe"] = _gov_child("probe")
    return _GOV_PROBE["probe"]["foot_mb"] + 256, _GOV_PROBE["probe"]


_GOV_HEAD = (np.arange(16) % 7).astype(np.float32).tolist()


def test_a_refused_output_copy_is_resource_exhausted():
    """The copy that de-aliases an output is an allocation of known size,
    and the governor admits it before it is made (the no-panic contract).
    With METALJAX_MEM_BUDGET_MB between what the process holds and that plus
    the copy, jit(reshape) of a 512 MB argument -- whose only allocation is
    that copy -- comes back RESOURCE_EXHAUSTED at execute, naming the
    budget; the argument reads back intact; and the same call succeeds once
    memory is freed (512 MB the hard line reclaims), with storage of its
    own.  XLA:CPU allocates its outputs too; before the fix the reshape was
    the argument's storage and allocated nothing
    (logs/jax0120/viewalias/review3-regression/gov2.log).  The budget sits
    256 MB above the footprint an unbudgeted run of the same child measures
    at that point (`_gov_budget`)."""
    budget, probe = _gov_budget()
    res = _gov_child("budget", METALJAX_MEM_BUDGET_MB=str(budget))
    want = _GOV_HEAD
    assert "RESOURCE_EXHAUSTED" in res["first"], (budget, probe, res)
    assert "METALJAX_MEM_BUDGET_MB" in res["first"], res["first"]
    assert "at execute" in res["first"], res["first"]
    assert res["x_after"] == want, res
    assert res["retry"] == "ok", (budget, probe, res)
    assert res["retry_own"], "the retried reshape is the argument's storage"
    assert res["retry_head"] == want, res


def test_a_refused_donated_output_copy_leaves_its_buffer_redonatable():
    """The governor's refusal is a third exit of a DONATING run, after the
    run itself: `(t, t.reshape(-1))` of a donated 512 MB argument keeps the
    identity on its storage and copies the reshape, and under the same
    budget that copy is refused.  The donated argument must come back the
    caller's -- not deleted, intact, its in-flight mark put back -- so that
    the same call succeeds once memory is freed, with the identity on the
    donated storage and the reshape on its own.  A mark left behind refused
    the retry for good ("donated to an execute that is still running";
    test_a_failed_donating_run_leaves_its_buffer_redonatable has the other
    exits).  Before the fix the reshape was the donated storage too: no
    copy, nothing refused."""
    budget, probe = _gov_budget()
    res = _gov_child("donated", METALJAX_MEM_BUDGET_MB=str(budget))
    assert "RESOURCE_EXHAUSTED" in res["first"], (budget, probe, res)
    assert "METALJAX_MEM_BUDGET_MB" in res["first"], res["first"]
    assert "at execute" in res["first"], res["first"]
    assert not res["x_deleted"], "the refused run deleted its donated buffer"
    assert res["x_after"] == _GOV_HEAD, res
    assert res["retry"] == "ok", (
        f"the refused run left its donated buffer unusable: {res['retry']}")
    assert res["x_deleted_after"], res
    assert res["retry_heads"] == [_GOV_HEAD, _GOV_HEAD], res
    assert res["retry_ptrs"] == [True, False], (
        "the identity left the donated storage, or the reshape stayed on it",
        res["retry_ptrs"])


# --- a raw write into a LAID-OUT buffer ---------------------------------------

_X3 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


@pytest.mark.parametrize("host,m2m", [
    (BASE, (1, 0)), (BASE, (0, 1)),
    # 3-D: the two orders whose physical permutation is a 3-cycle (its own
    # inverse in no case, unlike every 2-D one) and a transposition
    (_X3, (1, 2, 0)), (_X3, (2, 0, 1)), (_X3, (0, 2, 1))],
    ids=["col-major", "row-major", "3d-(1,2,0)", "3d-(2,0,1)", "3d-(0,2,1)"])
def test_a_raw_write_into_a_laid_out_buffer_is_seen(host, m2m):
    """`unsafe_buffer_pointer` of a buffer in a layout points at its PHYSICAL
    bytes; a writer through it changes the buffer's value, which every later
    read -- a program, a host read, a copy -- sees on XLA:CPU.  On Metal the
    write landed in the kept relayout while reads used the logical array.
    The physical order is the logical array transposed by major_to_minor, so
    a raw write at physical index k lands at the logical element numpy's
    transpose puts there; in 3-D a swapped permutation and inverse (which
    every 2-D layout would forgive) puts it elsewhere."""
    first_at, second_at = (5, 17), (10,)

    def run(b):
        d = _dev(b)
        x = jax.device_put(np.array(host, copy=True),
                           Format(Layout(m2m), SingleDeviceSharding(d)))
        jax.block_until_ready(x)
        p = x.unsafe_buffer_pointer()
        for k in first_at:
            ctypes.c_float.from_address(p + 4 * k).value = -k - 0.5
        first = _read(x)
        # ...again, after the first read: every read re-derives
        for k in second_at:
            ctypes.c_float.from_address(p + 4 * k).value = -k - 0.5
        second = _read(x)
        copy = jax.device_put(x, d, may_alias=False)
        return (first, second, np.asarray(x), _read(copy),
                p == x.unsafe_buffer_pointer())

    cpu, metal = _both(run)
    # logical flat index at each physical position
    where = np.arange(host.size).reshape(host.shape).transpose(m2m).ravel()
    want1 = host.copy().reshape(-1)
    for k in first_at:
        want1[where[k]] = -k - 0.5
    want2 = want1.copy()
    for k in second_at:
        want2[where[k]] = -k - 0.5
    want1, want2 = want1.reshape(host.shape), want2.reshape(host.shape)
    for res in (cpu, metal):
        np.testing.assert_array_equal(res[0], want1)
        np.testing.assert_array_equal(res[1], want2)
        np.testing.assert_array_equal(res[2], want2)
        np.testing.assert_array_equal(res[3], want2)
        assert res[4], "the pointer moved"
