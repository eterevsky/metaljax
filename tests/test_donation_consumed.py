"""Which donated arguments an execute CONSUMES: XLA:CPU's rule, on Metal.

jax DECLARES donation (`mlir._set_up_aliases`): an argument whose aval
(shape and dtype) matches an output gets `tf.aliasing_output`, one that only
matches an output's ELEMENT COUNT gets `jax.buffer_donor` -- and jax warns
about neither.  XLA decides which of them an execute consumes:
`tf.aliasing_output` always, a `jax.buffer_donor` only when XLA:CPU's alias
pass (OptimizeInputOutputBufferAlias) pairs it with an unaliased output of
the same BYTE size -- sub-byte types packed, both lists largest first, ties
in argument and result order.  XLA:CPU deletes the consumed ones and keeps
every other donor: intact, usable, donatable again.  Metal used to delete
EVERY declared donor, so `jit(lambda t: t.astype(f32), donate_argnums=0)` on
an f16 array left user code that works on CPU with "Array has been deleted"
(logs/jax0120/viewalias/review4-semantics/rv4f-*.out; the whole matrix,
CPU against before and after: logs/jax0120/donfollow/probe-*.out).

Pinned here, against XLA:CPU every time: which arguments are deleted, the
kept ones' values and their use after the call (read, computed with,
donated again), that no output overlaps a kept donor's storage (a kept donor
is a live argument for the whole contract: its views and its identity are
copies), the clash check following the same set (`f(donate(a), a)` runs when
`a`'s donation is kept), the compiled HLO naming the same aliases, and the
consumed paths staying zero-copy on Metal.

The cases where XLA:CPU keeps a declared donor fail before the fix; the ones
where it consumes every donor (CONSUMED, and the zero-copy pins) pass before
it too and stay as controls.

One more rule of XLA:CPU's is NOT followed, and is pinned as an expected
failure: at execute, XLA:CPU keeps ANY donor it would consume -- a
`tf.aliasing_output` one too -- while something external references its
buffer.  PJRT's PrepareArguments (common_pjrt_client.cc,
allow_fallback_for_donation on CPU) falls back from a donation hold to a
usage hold, and a donation hold fails only while the buffer has an
external-reference hold (abstract_tracked_device_buffer.cc).  On CPU,
`np.asarray(x)` is such a reference: a zero-copy view (jaxlib's
IsZeroCopyableCpuBuffer) that holds it for as long as the numpy array lives.
So `v = np.asarray(x); jit(f, donate_argnums=0)(x)` leaves `x` usable on CPU
and deletes it on Metal, where `np.asarray` is a host COPY that leaves no
reference to detect (jaxlib zero-copies only buffers on a CPU device;
logs/jax0120/donfollow/review3-semantics/r3don-*.out, X1-X3).  GPU and TPU
refuse a donation the caller still references; only CPU tolerates it.
"""

import re
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import SingleDeviceSharding

from test_layouts import _both, _dev
from test_output_alias import _obits, _ov, _put, _span

A = np.arange(24, dtype=np.float32).reshape(4, 6)
F16 = A.astype(np.float16)
I32 = A.astype(np.int32)
I8 = (np.arange(24) % 13 - 6).astype(np.int8).reshape(4, 6)
U2 = (np.arange(24) % 4).astype(jnp.uint2).reshape(4, 6)
F4 = (A / 8 - 1).astype(jnp.float4_e2m1fn)
F8 = (A / 4 - 2).astype(jnp.float8_e4m3fn)
F8M = (2.0 ** (np.arange(24) % 9 - 4)).astype(np.float32).astype(
    jnp.float8_e8m0fnu).reshape(4, 6)
C64 = (A + 1j * A[::-1]).astype(np.complex64)


def _to_i4(x):
    return x.astype(jnp.int4)


def _to_i1(x):
    return x.astype(jnp.int1)


# name -> (fn, host arguments, donate_argnums, a program applied to each
# argument after its transfer: a dtype a device_put cannot make directly).
# XLA:CPU KEEPS at least one declared donor in each (fail before the fix).
KEPT = {
    "f16 -> f32": (lambda t: t.astype(jnp.float32), [F16], (0,), None),
    "f32 -> f16": (lambda t: t.astype(jnp.float16), [A], (0,), None),
    "scalar f16 -> f32": (lambda t: t.astype(jnp.float32),
                          [np.float16(2.5)], (0,), None),
    "c64 -> f32 (abs)": (lambda t: jnp.abs(t), [C64], (0,), None),
    "c64 -> f32 (real)": (lambda t: t.real, [C64], (0,), None),
    # packed sub-byte types: XLA:CPU's sizes, not Metal's unpacked storage
    "int4 -> int8 (12 vs 24 bytes)": (lambda t: t.astype(jnp.int8), [I8],
                                      (0,), _to_i4),
    "int4[2] -> int8[2] (1 vs 2 bytes)": (lambda t: t.astype(jnp.int8),
                                          [np.array([3, -2], np.int8)], (0,),
                                          _to_i4),
    "int8 -> int4": (lambda t: t.astype(jnp.int4), [I8], (0,), None),
    "uint2 -> int8": (lambda t: t.astype(jnp.int8), [U2], (0,), None),
    "uint2 -> int4 (6 vs 12 bytes)": (lambda t: t.astype(jnp.int4), [U2],
                                      (0,), None),
    "uint2[3] -> int4[3] (1 vs 2 bytes)": (
        lambda t: t.astype(jnp.int4),
        [np.array([1, 3, 2], np.uint8).astype(jnp.uint2)], (0,), None),
    "f4 -> int8": (lambda t: t.astype(jnp.int8), [F4], (0,), None),
    "f4 -> f8": (lambda t: t.astype(jnp.float8_e4m3fn), [F4], (0,), None),
    "f8 -> f32": (lambda t: t.astype(jnp.float32), [F8], (0,), None),
    "f8 -> bf16": (lambda t: t.astype(jnp.bfloat16), [F8], (0,), None),
    "f8e8m0 -> f32": (lambda t: t.astype(jnp.float32), [F8M], (0,), None),
    # several donors: jax pairs by element count, XLA re-pairs by bytes
    "x:f16 y:f32 -> i32[24] (jax gives x the output, XLA keeps it)": (
        lambda x, y: (x.astype(jnp.int32) + y.astype(jnp.int32)).reshape(-1),
        [F16, A], (0, 1), None),
    "x:f32 y:f16 -> (i32[24], i32[24]): x consumed, y kept": (
        lambda x, y: (x.astype(jnp.int32).reshape(-1),
                      y.astype(jnp.int32).reshape(-1)), [A, F16], (0, 1),
        None),
    "x:f16 y:f32 -> (i32[24], i32[24]): y consumed, x kept": (
        lambda x, y: (x.astype(jnp.int32).reshape(-1),
                      y.astype(jnp.int32).reshape(-1)), [F16, A], (0, 1),
        None),
    "a:f32 b:i32 -> (f32[24], f16[24]): equal bytes, the first wins": (
        lambda a, b: ((a + b).reshape(-1),
                      (a - b).reshape(-1).astype(jnp.float16)), [A, I32],
        (0, 1), None),
    "b:i32 a:f32 -> (f32[24], f16[24]): equal bytes, the first wins": (
        lambda b, a: ((a + b).reshape(-1),
                      (a - b).reshape(-1).astype(jnp.float16)), [I32, A],
        (0, 1), None),
    "f16 donor next to a live f32 passthrough": (
        lambda x, y: (y, x.astype(jnp.float32)), [F16, A + 1], (0,), None),
    "pytree {a: f32, b: f16} -> {a*2, b f32}": (
        lambda p: {"a": p["a"] * 2, "b": p["b"].astype(jnp.float32)},
        [{"a": A, "b": F16}], (0,), None),
    "pytree [f16, i32] -> i32[24]": (
        lambda p: (p[0].astype(jnp.int32) + p[1]).reshape(-1),
        [[F16, I32]], (0,), None),
    # a kept donor's storage under the contract: its views and its identity
    # are outputs that must not overlap it
    "kept f16 donor and its views (t f32, t[:2], t[1:3])": (
        lambda t: (t.astype(jnp.float32), t[:2], t[1:3]), [F16], (0,), None),
    "kept int4 donor and its storage-identity convert to int8": (
        lambda t: (t.astype(jnp.int8), t[1:]), [I8], (0,), _to_i4),
    "kept donor b returned as is, a consumed into its output": (
        lambda a, b: (b, (a + b).astype(jnp.float32)), [F16, F16 * 2],
        (0, 1), None),
}

# ...and in each of these XLA:CPU consumes every declared donor (controls:
# Metal deleted them before the fix too).
CONSUMED = {
    "same aval t * 2": (lambda t: t * 2, [A], (0,), None),
    "same aval identity": (lambda t: t, [A], (0,), None),
    "f32 -> i32 (astype)": (lambda t: t.astype(jnp.int32), [A], (0,), None),
    "f32 -> i32 (bitcast)": (
        lambda t: jax.lax.bitcast_convert_type(t, jnp.int32), [A], (0,),
        None),
    "f32 (4,6) -> (24,) view": (lambda t: t.reshape(-1), [A], (0,), None),
    "f32 (4,6) -> (6,4) * 2": (lambda t: t.reshape(6, 4) * 2, [A], (0,),
                               None),
    "f32 transpose": (lambda t: t.T, [A], (0,), None),
    "bf16 -> f16": (lambda t: t.astype(jnp.float16),
                    [A.astype(jnp.bfloat16)], (0,), None),
    "bool -> int8": (lambda t: t.astype(jnp.int8), [A > 5], (0,), None),
    "int8 -> bool": (lambda t: t != 0, [I8], (0,), None),
    "int4 -> uint4 (both packed)": (lambda t: t.astype(jnp.uint4), [I8],
                                    (0,), _to_i4),
    "int4 (4,6) -> (24,)": (lambda t: t.reshape(-1), [I8], (0,), _to_i4),
    "int4[1] -> int8[1] (1 byte each)": (lambda t: t.astype(jnp.int8),
                                         [np.array([3], np.int8)], (0,),
                                         _to_i4),
    "uint2[2] -> int4[2] (1 byte each)": (
        lambda t: t.astype(jnp.int4),
        [np.array([1, 3], np.uint8).astype(jnp.uint2)], (0,), None),
    "f8 -> int8": (lambda t: t.astype(jnp.int8), [F8], (0,), None),
    "int1 -> int8 (int1 is the predicate)": (
        lambda t: t.astype(jnp.int8),
        [(np.arange(24) % 2).astype(np.int8).reshape(4, 6)], (0,), _to_i1),
    "empty bool[0] -> f32[0]": (lambda t: t.astype(jnp.float32),
                                [np.zeros((0,), bool)], (0,), None),
    "scalar f32 -> i32": (lambda t: t.astype(jnp.int32), [np.float32(3.5)],
                          (0,), None),
    "x:i32 y:f16 -> (f16[24], f32[2,12]): crossed sizes": (
        lambda x, y: (y.reshape(-1) * 2,
                      x.astype(jnp.float32).reshape(2, 12)), [I32, F16],
        (0, 1), None),
    "aliased f16 and paired i32 -> (f32[24], f16[4,6])": (
        lambda x, y: (y.astype(jnp.float32).reshape(-1), x * 2), [F16, I32],
        (0, 1), None),
    "(t, t.astype f32) f16: aliased by aval": (
        lambda t: (t, t.astype(jnp.float32)), [F16], (0,), None),
    # paired with the reshape (48 bytes), not with the f32 output jax's
    # element count chose: consumed, and of its two views the larger keeps
    # the donated bytes
    "f16 donor and its views (t f32, t[:2], t.reshape)": (
        lambda t: (t.astype(jnp.float32), t[:2], t.reshape(-1)), [F16], (0,),
        None),
}


def _snap(a):
    """The bits of `a`, as an array of their own.  A numpy view of an XLA:CPU
    buffer is an external reference to it, and XLA:CPU does not consume a
    donated buffer something external references (PrepareArguments falls
    back to a usage hold: the call copies, and the jax array stays live --
    the divergence `test_a_donor_with_a_live_numpy_view` pins): every
    snapshot this file keeps must be a copy."""
    return np.array(_obits(a), copy=True)


def _place(host, d, cast):
    def one(h):
        x = _put(h, d)
        return jax.jit(cast)(x) if cast is not None else x
    return jax.tree_util.tree_map(one, host)


def _declared(lowered_text):
    """Per argument of the lowered @main: 'alias' / 'donor' / '-'."""
    sig = re.search(r"func\.func public @main\((.*?)\)\s*->", lowered_text,
                    re.S).group(1)
    out = []
    for part in re.split(r"%arg\d+:", sig)[1:]:
        out.append("alias" if "tf.aliasing_output" in part else
                   "donor" if "jax.buffer_donor" in part else "-")
    return out


def _consume(fn, hosts, donate, cast, b):
    """fn jitted with `donate` on backend b: what the call did to each
    argument leaf (deleted; kept ones: bits intact, read through a program,
    donated again), which outputs overlap a KEPT argument's storage, and the
    outputs' bits."""
    d = _dev(b)
    args = [_place(h, d, cast) for h in hosts]
    jax.block_until_ready(args)
    leaves = jax.tree_util.tree_leaves(args)
    donated = [k in donate for k, a in enumerate(args)
               for _ in jax.tree_util.tree_leaves(a)]
    spans = [_span(x) for x in leaves]
    before = [_snap(x) for x in leaves]
    f = jax.jit(fn, donate_argnums=donate)
    with warnings.catch_warnings():
        # jax's "not usable" warning, for a second donor no output matched
        warnings.simplefilter("ignore")
        declared = _declared(f.lower(*args).as_text())
        outs = jax.tree_util.tree_leaves(f(*args))
    jax.block_until_ready(outs)
    deleted = [x.is_deleted() for x in leaves]
    so = [_span(o) for o in outs]
    on_kept = sorted((j, i) for j, s in enumerate(so)
                     for i, t in enumerate(spans)
                     if not deleted[i] and _ov(s, t))
    intact, read, again = [], [], []
    for x, b0, gone in zip(leaves, before, deleted):
        if gone:
            intact.append(None)
            read.append(None)
            again.append(None)
            continue
        intact.append(bool(np.array_equal(_snap(x), b0)))
        read.append(_snap(jax.jit(lambda t: t.reshape(-1))(x)))
        y = jax.jit(lambda t: t, donate_argnums=0)(x)
        jax.block_until_ready(y)
        again.append(bool(x.is_deleted()))
    return dict(declared=declared, donated=donated, deleted=deleted,
                on_kept=on_kept,
                intact=intact, read=read, again=again,
                outs=[_snap(o) for o in outs])


def _check(case, table):
    fn, hosts, donate, cast = table[case]
    cpu, metal = _both(lambda b: _consume(fn, hosts, donate, cast, b))
    assert any(k != "-" for k in cpu["declared"]), (
        "jax declared no donation here; the case is vacuous", cpu["declared"])
    assert metal["declared"] == cpu["declared"]
    kept = [i for i, (dn, gone) in enumerate(zip(cpu["donated"],
                                                  cpu["deleted"]))
            if dn and not gone]
    if table is KEPT:
        assert kept, "XLA:CPU consumed every donor: the case is a CONSUMED one"
    else:
        assert not kept, f"XLA:CPU kept donors {kept}: the case is a KEPT one"
    assert metal["deleted"] == cpu["deleted"], (
        "which arguments the call consumed", metal["deleted"], cpu["deleted"])
    assert cpu["on_kept"] == [], ("XLA:CPU shares a kept argument's storage; "
                                  "the test's premise is wrong", cpu["on_kept"])
    assert metal["on_kept"] == [], (
        "(output, argument) pairs overlapping a kept argument's storage",
        metal["on_kept"])
    assert metal["intact"] == cpu["intact"]
    assert metal["again"] == cpu["again"]
    assert all(a is None or a for a in metal["again"]), metal["again"]
    for g, w in zip(metal["read"], cpu["read"]):
        if w is not None:
            np.testing.assert_array_equal(g, w)
    assert len(metal["outs"]) == len(cpu["outs"])
    for g, w in zip(metal["outs"], cpu["outs"]):
        np.testing.assert_array_equal(g, w)


@pytest.mark.parametrize("case", list(KEPT))
def test_a_donor_xla_keeps_stays_the_callers(case):
    _check(case, KEPT)


@pytest.mark.parametrize("case", list(CONSUMED))
def test_a_donor_xla_consumes_is_deleted(case):
    _check(case, CONSUMED)


# --- a donor the caller still references (a known divergence) ---------------

_VIEWED = {
    "same aval (t * 2)": (lambda t: t * 2, A),
    "f32 -> i32, a paired buffer donor": (lambda t: t.astype(jnp.int32), A),
}


class DonorDiverges(Exception):
    """The one failure the strict xfail below expects: Metal deleted a donor
    XLA:CPU kept.  Anything else in that test -- a wrong CPU premise, a
    wrong output, a disturbed view -- fails it plainly instead of hiding
    behind the known divergence."""


@pytest.mark.xfail(strict=True, raises=DonorDiverges, reason=(
    "known divergence, not fixed: XLA:CPU keeps a donor it would consume "
    "while an external reference holds its buffer -- np.asarray's zero-copy "
    "view on CPU (PrepareArguments' allow_fallback_for_donation) -- and "
    "Metal deletes it, because np.asarray of a Metal array is a host copy "
    "that leaves no reference to detect"))
@pytest.mark.parametrize("case", list(_VIEWED))
def test_a_donor_with_a_live_numpy_view(case):
    """`v = np.asarray(x)` held across `jit(f, donate_argnums=0)(x)`, for a
    donor XLA:CPU consumes when nothing references it (the view dropped
    first, it does -- X5 in the probe): CPU keeps `x` (the call copies) and
    `v` intact; Metal deletes `x`.  Only that deletion is the expected
    failure (`DonorDiverges`); the premise, the outputs and the view are
    checked as in any test."""
    fn, host = _VIEWED[case]

    def run(b):
        x = _put(host, _dev(b))
        jax.block_until_ready(x)
        v = np.asarray(x)
        before = v.copy()
        out = np.asarray(jax.jit(fn, donate_argnums=0)(x))
        kept = not x.is_deleted()
        return (kept, out, bool(np.array_equal(v, before)),
                _snap(x) if kept else None)

    cpu, metal = _both(run)
    assert cpu[0], "XLA:CPU consumed a donor with a live view: premise wrong"
    np.testing.assert_array_equal(metal[1], cpu[1])
    assert metal[2] and cpu[2]
    if metal[0] != cpu[0]:
        raise DonorDiverges("Metal deleted the donor CPU kept")
    np.testing.assert_array_equal(metal[3], cpu[3])


# --- the clash check follows the same set -------------------------------------

_TWICE = {
    # f(donate(a), a): a's donation kept -> the call runs on both backends
    "kept: f(donate(a), a)": (
        lambda x, y: x.astype(jnp.float32) + y.astype(jnp.float32), F16,
        (0,), False),
    "kept: f(a, donate(a))": (
        lambda x, y: x.astype(jnp.float32) + y.astype(jnp.float32), F16,
        (1,), False),
    "kept: f(donate(a), donate(a)) (jax declares the first only)": (
        lambda x, y: x.astype(jnp.float32) + y.astype(jnp.float32), F16,
        (0, 1), False),
    # ...consumed -> XLA's refusal, word for word, and a stays the caller's
    "consumed (buffer donor): f(donate(a), a)": (
        lambda x, y: (x + y).astype(jnp.int32), A, (0,), True),
    "consumed (aliased): f(donate(a), a)": (lambda x, y: x + y, A, (0,),
                                            True),
}


@pytest.mark.parametrize("case", list(_TWICE))
def test_a_buffer_passed_twice(case):
    """XLA:CPU's clash check asks only about the CONSUMED parameters (its
    execute's "parameters that may be donated" are the compiled alias
    config's), so a buffer whose donation was kept may also be read in the
    same call.  The kept cases fail before the fix (Metal refused them); the
    consumed ones are controls."""
    fn, host, donate, refused = _TWICE[case]

    def run(b):
        a = _put(host, _dev(b))
        jax.block_until_ready(a)
        try:
            out = np.asarray(jax.jit(fn, donate_argnums=donate)(a, a))
            err = None
        except Exception as e:  # noqa: BLE001
            out, err = None, str(e).splitlines()[0]
        return err, out, a.is_deleted(), _snap(a)

    cpu, metal = _both(run)
    assert (cpu[0] is not None) == refused, cpu[0]
    assert (metal[0] is not None) == refused, metal[0]
    if refused:
        assert metal[0].split(":", 1)[-1] == cpu[0].split(":", 1)[-1]
    else:
        np.testing.assert_array_equal(metal[1], cpu[1])
    assert not cpu[2] and not metal[2]
    np.testing.assert_array_equal(metal[3], cpu[3])


# --- what the compiled program says --------------------------------------------

def _aliased_params(hlo_text):
    m = re.search(r"input_output_alias=\{(.*?)\}\s*,\s*(?:buffer_donor|entry|"
                  r"allow|frontend|num)", hlo_text)
    if m is None:
        return []
    return sorted(set(int(p) for p in re.findall(r"\((\d+),", m.group(1))))


_TEXT = {
    "aliased by aval": (lambda t: t * 2, [A]),
    "paired buffer donor": (lambda t: t.astype(jnp.int32), [A]),
    "kept buffer donor": (lambda t: t.astype(jnp.float32), [F16]),
    "x consumed, y kept": (lambda x, y: (x.astype(jnp.int32).reshape(-1),
                                         y.astype(jnp.int32).reshape(-1)),
                           [A, F16]),
}


@pytest.mark.parametrize("case", list(_TEXT))
def test_compiled_text_names_the_consumed_donors(case):
    """`compiled.as_text()`: XLA:CPU's compiled module carries a paired
    buffer donor as an input/output alias; Metal's HLO view says the same
    (the paired-donor cases fail before the fix, which left them donors)."""
    fn, hosts = _TEXT[case]

    def run(b):
        args = [_put(h, _dev(b)) for h in hosts]
        donate = tuple(range(len(args)))
        text = jax.jit(fn, donate_argnums=donate).lower(*args).compile()
        return _aliased_params(text.as_text())

    cpu, metal = _both(run)
    assert metal == cpu


# --- memory spaces: XLA pairs within one --------------------------------------

def _pinned(b):
    return SingleDeviceSharding(_dev(b), memory_kind="pinned_host")


@pytest.mark.parametrize("case", ["f32 -> i32 (paired)", "f16 -> f32 (kept)"])
def test_a_pinned_host_donor(case):
    """A pinned_host donor, its output pinned_host too (jax declares nothing
    across memory kinds): paired and kept exactly as in device memory."""
    host, fn = {"f32 -> i32 (paired)": (A, lambda t: t.astype(jnp.int32)),
                "f16 -> f32 (kept)": (F16,
                                      lambda t: t.astype(jnp.float32))}[case]

    def run(b):
        x = jax.device_put(np.array(host, copy=True), _pinned(b))
        jax.block_until_ready(x)
        out = jax.jit(fn, donate_argnums=0, out_shardings=_pinned(b))(x)
        return (x.is_deleted(), out.sharding.memory_kind, np.asarray(out),
                None if x.is_deleted() else np.asarray(x))

    cpu, metal = _both(run)
    assert metal[:2] == cpu[:2]
    np.testing.assert_array_equal(metal[2], cpu[2])
    if cpu[3] is not None:
        np.testing.assert_array_equal(metal[3], cpu[3])


_RAW = """
module @donor_spaces attributes {{mhlo.num_partitions = 1 : i32,
                                  mhlo.num_replicas = 1 : i32}} {{
  func.func public @main(%arg0: tensor<4x6xf32> {{jax.buffer_donor = true,
                                                  mhlo.memory_kind = "{a}"}})
      -> (tensor<4x6xi32> {{mhlo.memory_kind = "{r}"}}) {{
    %0 = stablehlo.convert %arg0 : (tensor<4x6xf32>) -> tensor<4x6xi32>
    return %0 : tensor<4x6xi32>
  }}
}}
"""


@pytest.mark.parametrize("spaces", [("pinned_host", "device"),
                                    ("device", "pinned_host"),
                                    ("pinned_host", "pinned_host")])
def test_a_raw_module_pairs_within_a_memory_space(spaces):
    """XLA's pass pairs a donor and an output only in the same memory space;
    jax never declares across spaces, so a hand-written module pins it.  The
    cross-space cases fail before the fix; same-space is a control."""
    from jax._src.lib import xla_client as xc
    code = _RAW.format(a=spaces[0], r=spaces[1])

    def run(b):
        d = _dev(b)
        exe = d.client.compile_and_load(code, [d], xc.CompileOptions())
        x = jax.device_put(np.array(A, copy=True),
                           SingleDeviceSharding(d, memory_kind=spaces[0]))
        jax.block_until_ready(x)
        out = exe.execute([x])
        return x.is_deleted(), np.asarray(out[0])

    cpu, metal = _both(run)
    assert cpu[0] == (spaces[0] == spaces[1])
    assert metal[0] == cpu[0]
    np.testing.assert_array_equal(metal[1], cpu[1])


# --- the consumed paths stay zero-copy (controls) ------------------------------

_ZERO_COPY = {
    "aliased identity": (lambda t: t, A, None),
    "paired reshape view": (lambda t: t.reshape(-1), A, None),
    "paired bitcast f32 -> i32": (
        lambda t: jax.lax.bitcast_convert_type(t, jnp.int32), A, None),
    "paired int4 reshape (packed sizes equal)": (lambda t: t.reshape(-1), I8,
                                                 _to_i4),
}


@pytest.mark.parametrize("case", list(_ZERO_COPY))
def test_a_consumed_donor_stays_zero_copy_on_metal(case):
    """A consumed donor's storage comes back as its output, uncopied, as
    before: the rule only takes the KEPT donors out of donation."""
    fn, host, cast = _ZERO_COPY[case]
    d = _dev("metal")
    x = _place(host, d, cast)
    jax.block_until_ready(x)
    p = x.unsafe_buffer_pointer()
    out = jax.jit(fn, donate_argnums=0)(x)
    jax.block_until_ready(out)
    assert x.is_deleted()
    assert out.unsafe_buffer_pointer() == p, "the consumed donor was copied"
