"""lax.ragged_dot's dense fallback through the ragged-dot recognizer.

metal_ragged.cc rewrites jax's dense `ragged_dot` fallback (every row
against every group, masked to the group's row interval) into one gathered
matmul.  The interval STARTS are spelled two ways depending on the jax that
lowered the program, and the recognizer accepts both (MatchStarts):

  * jax <= 0.11 (and artifacts exported by one): `concatenate([0],
    ends[:-1])`;
  * jax 0.12: `ends - group_sizes` (`stablehlo.subtract %cumsum, %counts`).

An unrecognized spelling is not wrong, only slow -- the masked dense GEMM
runs as written -- which is how jax 0.12 silently cost row 10 its fast path.
Values alone cannot see that, so `test_ragged_match_decisions` reads the
plugin's narration (METALJAX_DEBUG=1, in a child process) and pins the
DECISION per program: plain `lax.ragged_dot` (incl. one group, whose cumsum
window jax writes without a padding attribute; an absorbed inline pad;
int32 sizes that wrap or step down) and both fixture spellings fire, the
one-expert top-1 decode layer fires in the decode form, and group sizes of
any dtype but int32 decline by name.  execute_test.py's "ragged spellings"
contract pins the rest (dispatch counts, every arm).  The other tests pin
the values through the real backend against jax-CPU:

  * the two fixtures (tests/data/ragged_decode_{concat,subtract}_starts.mlir:
    one MoE layer stack lowered by jax 0.11.2 and by jax 0.12.0.1, which
    differ ONLY in the starts spelling) agree with the CPU and with each
    other bit for bit;
  * subtract-spelled starts that are NOT `cumsum(gs) - gs` (the subtrahend
    is not the cumsum's counts, the operands are swapped, the minuend is not
    a cumsum) must decline: the dense chain then computes intervals that are
    not a partition, the CPU runs it literally, and a wrongly accepted match
    would return the partition's answer instead;
  * `lax.ragged_dot` as the installed jax spells it, end to end (f32, bf16,
    f16; one group; sizes covering more rows than there are);
  * int32 sizes whose cumsum WRAPS past 2^31 - 1 or steps DOWN (negative
    sizes): the fused path reads each row's group off the cumsum's running
    maximum, which is the dense mask's answer for every row in at most one
    interval (it put every row of [2^31 - 1, 5] on group 1 before);
  * group sizes of every other dtype -- narrower than 32 bits (the dense
    chain wraps with its iota: int8 [100, 100] over 200 rows put rows 0..99
    on expert 1 before), uint32 (unsigned bounds past INT32_MAX, no x64
    needed), 64-bit under x64 (a child process) -- must decline;
  * the ONE remaining deviation, a row inside two intervals (negative sizes
    re-covering rows, or int32 sizes summing past 2^32): the dense chain
    sums the groups, the fused path takes the first -- pinned both ways, as
    a strict xfail against the CPU and as the exact first-member answer.

The bf16 layer stack is compared on its FIRST layer (identical inputs on
both backends); the residual stream amplifies the router's bf16 rounding
layer by layer, which execute_test's ragged-decode contract pins by
bit-identity across arms instead of a CPU tolerance.
"""

import os

import ml_dtypes
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax

from helpers import check, run_metal, run_module

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

DATA = os.path.join(os.path.dirname(__file__), "data")
CONCAT = "ragged_decode_concat_starts.mlir"
SUBTRACT = "ragged_decode_subtract_starts.mlir"

# The tolerance execute_test's BF16DOT rule uses: |got - want| <= rtol |want|
# + atol.
RTOL = ATOL = 2e-2


def _text(name):
    with open(os.path.join(DATA, name)) as f:
        return f.read()


def _inputs(seed=7):
    """The fixtures' parameters: x [1, 1, 32], the router [L, 32, 8], the
    gate/up/down stacks [g, L, k, n], three shared-expert matrices."""
    rng = np.random.RandomState(seed)

    def rnd(shape, scale):
        return (rng.standard_normal(shape) * scale).astype(ml_dtypes.bfloat16)

    return [rnd((1, 1, 32), 1.0), rnd((3, 32, 8), 0.3),
            rnd((8, 3, 32, 16), 0.2), rnd((8, 3, 32, 16), 0.2),
            rnd((8, 3, 16, 32), 0.2), rnd((3, 32, 16), 0.2),
            rnd((3, 32, 16), 0.2), rnd((3, 16, 32), 0.2)]


def _run_cpu(text, args):
    from jax._src.lib import xla_client as xc

    dev = jax.devices("cpu")[0]
    exe = dev.client.compile_and_load(text, [dev], xc.CompileOptions())
    outs = exe.execute([jax.device_put(np.asarray(a), dev) for a in args])
    return [np.asarray(o) for o in outs]


def _f32(outs):
    return [np.asarray(o).astype(np.float32) for o in outs]


def _first_layer(outs):
    """[expert rows, shared output] of layer 0 (results 1 and 2 stack them
    per layer; result 0 is the final activation after all three)."""
    return [outs[1][0], outs[2][0]]


def _assert_close(got, want, what):
    for i, (g, w) in enumerate(zip(got, want)):
        assert g.shape == w.shape, f"{what}[{i}]: {g.shape} != {w.shape}"
        np.testing.assert_allclose(g, w, rtol=RTOL, atol=ATOL,
                                   err_msg=f"{what}[{i}]")


@pytest.mark.parametrize("fixture", [CONCAT, SUBTRACT])
def test_spelling_matches_cpu(fixture):
    args = _inputs()
    text = _text(fixture)
    got = _f32(run_module(text, args))
    want = _f32(_run_cpu(text, args))
    assert len(got) == len(want) == 3
    _assert_close(_first_layer(got), _first_layer(want), fixture)


def test_spellings_bit_identical():
    # The same program up to the starts spelling: once both match, the
    # rewritten programs are the same, so the answers are the same bits.
    args = _inputs(11)
    a = run_module(_text(CONCAT), args)
    b = run_module(_text(SUBTRACT), args)
    assert len(a) == len(b) == 3
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(x.view(np.uint16), y.view(np.uint16)), (
            f"result {i} differs between the spellings")


# Each mutant rewrites the FIRST (gate) dot's starts in the jax 0.12 fixture
# into something that is not `cumsum(gs) - gs`; the up and down dots keep
# the real spelling and still match.
_GATE_STARTS = "%52 = stablehlo.subtract %51, %47 : tensor<8xi32>"
_GATE_CUMSUM = \
    "%51 = func.call @cumsum(%47) : (tensor<8xi32>) -> tensor<8xi32>"
MUTANTS = {
    # starts = ends - 0: every interval empty, the gate dot is all zeros.
    "subtrahend is not the counts": (
        _GATE_STARTS, "%52 = stablehlo.subtract %51, %38 : tensor<8xi32>"),
    # starts = gs - ends: intervals [-ends[j-1], ends[j]) overlap, and the
    # dense form sums every group covering a row.
    "operands swapped": (
        _GATE_STARTS, "%52 = stablehlo.subtract %47, %51 : tensor<8xi32>"),
    # ends = 2 gs, starts = gs: not a cumsum, not a partition.
    "ends are not a cumsum": (
        _GATE_CUMSUM, "%51 = stablehlo.add %47, %47 : tensor<8xi32>"),
}


def _mutant(old, new):
    text = _text(SUBTRACT)
    assert text.count(old) == 1, f"the fixture no longer spells {old!r}"
    return text.replace(old, new)


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_non_cumsum_starts_decline(name):
    args = _inputs(13)
    text = _mutant(*MUTANTS[name])
    got = _f32(run_module(text, args))
    want = _f32(_run_cpu(text, args))
    _assert_close(_first_layer(got), _first_layer(want), name)
    # Teeth: the mutant's dense answer is NOT the partition's, so a match
    # that wrongly fired (computing ragged_dot's own answer) would fail the
    # comparison above.
    real = _f32(_run_cpu(_text(SUBTRACT), args))
    gap = max(float(np.max(np.abs(a - b) - (RTOL * np.abs(b) + ATOL)))
              for a, b in zip(_first_layer(want), _first_layer(real)))
    assert gap > 0, f"{name}: the mutant does not change the answer"


# lax.ragged_dot as the INSTALLED jax lowers it (whichever spelling that is),
# through jax.jit on the metal device against jax-CPU.
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_ragged_dot_installed_jax(dtype):
    rng = np.random.RandomState(3)
    npdt = {jnp.float32: np.float32, jnp.bfloat16: ml_dtypes.bfloat16,
            jnp.float16: np.float16}[dtype]
    x = rng.standard_normal((10, 8)).astype(npdt)
    w = rng.standard_normal((4, 8, 6)).astype(npdt)
    gs = np.array([3, 2, 0, 4], np.int32)  # the last row is uncovered
    tol = {jnp.float32: dict(rtol=1e-5, atol=1e-5),
           jnp.bfloat16: dict(rtol=2e-2, atol=2e-2),
           jnp.float16: dict(rtol=5e-3, atol=5e-3)}[dtype]
    # `lax.pad` inline: the recognizer absorbs it (m10M16) and the emit's
    # zero-pad branch runs; `jnp.pad` would be a `@_pad` call it reads past.
    check(lambda a, b, g: jax.lax.ragged_dot(
        lax.pad(a, jnp.zeros((), dtype), ((0, 6, 0), (0, 0, 0))), b, g,
        preferred_element_type=dtype),
        x, w, gs, **tol)


# Group sizes outside the common case.  One group: jax writes the cumsum's
# reduce_window with no padding attribute.  Sizes covering MORE rows than
# there are: exact, the excess holds no rows.
@pytest.mark.parametrize("sizes,m", [([7], 10), ([4, 9, 5], 10)],
                         ids=["one group", "sizes past the rows"])
def test_ragged_dot_group_sizes(sizes, m):
    rng = np.random.RandomState(5)
    x = rng.standard_normal((m, 8)).astype(np.float32)
    w = rng.standard_normal((len(sizes), 8, 6)).astype(np.float32)
    check(jax.lax.ragged_dot, x, w, np.array(sizes, np.int32),
          rtol=1e-5, atol=1e-5)


B31 = 2**31


def _ragged_case(sizes, dt, m, seed, pad=0):
    """(fn, x, w, gs): `lax.ragged_dot` over m rows (and an inline, absorbed
    zero pad of `pad` rows), g = len(sizes)."""
    rng = np.random.RandomState(seed)
    x = rng.standard_normal((m, 8)).astype(np.float32)
    w = rng.standard_normal((len(sizes), 8, 4)).astype(np.float32)

    def fn(a, b, g):
        if pad:
            a = lax.pad(a, jnp.float32(0), ((0, pad, 0), (0, 0, 0)))
        return jax.lax.ragged_dot(a, b, g)
    return fn, x, w, np.array(sizes, dt)


# group_sizes may be any integer dtype (lax.py's dtype rule) and the dense
# fallback builds its row iota AND its cumsum in it; the fused path compares
# as signed int32.  So everything but int32 must DECLINE (metal_ragged.cc,
# "the bounds' dtype") and match the CPU's dense chain:
#   * narrower than 32 bits: a VALID partition past the type's range wraps
#     -- int8 [100, 100] over 200 rows gives ends [100, -56] -- the dense
#     chain wraps with its iota, and the fused answer put rows 0..99 on
#     expert 1; oversized sizes wrap at any row count;
#   * uint32 (no x64 needed): bounds compare unsigned past INT32_MAX
#     without wrapping -- [10, 3e9] over 20 rows is all group 0 in the
#     dense chain, the fused path's int32 cast made it negative.
NON_INT32 = [
    (np.int8, [100, 100], 200),
    (np.uint8, [150, 150], 300),
    (np.int16, [20000, 20000], 40000),
    (np.uint16, [40000, 40000], 80000),
    (np.int8, [100, 100], 10),  # oversized: the cumsum wraps at ten rows
    (np.uint32, [10, 3_000_000_000], 20),
    (np.uint32, [5, B31], 10),
    (np.uint32, [2**32 - 1, 2, 5], 10),  # wraps, re-covers rows 1..5
    (np.uint32, [3, 4, 3], 10),  # a partition: declines all the same
    (np.int32, [20000, 20000], 40000),  # the control, which still fires
]


@pytest.mark.parametrize(
    "dt,sizes,m", NON_INT32,
    ids=[f"{np.dtype(d).name} {s} m={m}" for d, s, m in NON_INT32])
def test_ragged_dot_non_int32_group_sizes(dt, sizes, m):
    fn, x, w, gs = _ragged_case(sizes, dt, m, seed=9)
    check(fn, x, w, gs, rtol=1e-5, atol=1e-5)


# int32 sizes whose cumsum is NOT a non-decreasing partition: it wraps past
# 2^31 - 1, or a negative size steps it down.  The fused path FIRES on all
# of these (test_ragged_match_decisions) and reads each row's group off the
# cumsum's running maximum, which is the dense mask's answer whenever a row
# lies in at most one interval -- every case here.  The bare `#(ends <= row)`
# it replaced put every row of [2^31 - 1, 5] on group 1, rows 0..4 of
# [5, 2^31 - 1] on group 1 (the dense chain: group 0, then zero rows), and
# every row of [5, -10, 3] on group 2.
WRAPPED = [
    ([2**30, 2**30], 0),  # the second end wraps to -2^31
    ([B31 - 1, 5], 0),  # group 1 straddles the wrap: holds no rows
    ([5, B31 - 1], 0),  # rows 5.. are in no group
    ([B31 - 1, 1], 0),
    ([B31 - 1, B31 - 1], 0),  # ends [2^31 - 1, -2]
    ([10, B31 - 1, 3], 0),  # ends [10, -2^31 + 9, -2^31 + 12]
    ([5, B31 - 1], 6),  # ...through an absorbed tiling pad (m10M16)
    ([5, -10, 3], 0),  # steps down below zero: rows 5.. in no group
    ([-3, 8, 5], 0),  # a negative first size
    ([12, -1, 5], 0),  # re-covers only rows past m
    ([4, 9, 5], 0),  # sizes past the rows
]


@pytest.mark.parametrize(
    "sizes,pad", WRAPPED,
    ids=[f"{s}{' pad' + str(p) if p else ''}" for s, p in WRAPPED])
def test_ragged_dot_int32_wrapped_sizes(sizes, pad):
    fn, x, w, gs = _ragged_case(sizes, np.int32, 10, seed=17, pad=pad)
    check(fn, x, w, gs, rtol=1e-5, atol=1e-5)


# The one deviation left (metal_ragged.cc, deviation 2): a row inside TWO
# intervals.  The dense chain SUMS those groups' products; the fused path
# takes the first.  Only negative sizes that re-cover rows ([6, -4, 2]: rows
# 2 and 3 in groups 0 and 2) or int32 sizes summing past 2^32 ([2^31 - 1,
# 2^31 - 1, 5]: rows 0..2 in groups 0 and 2) get there -- no partition, no
# bincount.  Exactness would cost the dense GEMM or a host read per
# dispatch (pending Oleg's call), so: a strict xfail against the CPU, and
# the deviation itself pinned exactly -- the first member, on exactly the
# double-covered rows.
TWO_INTERVALS = [[6, -4, 2], [B31 - 1, B31 - 1, 5]]


@pytest.mark.xfail(strict=True, reason=(
    "metal_ragged.cc deviation 2: a row in two intervals gets its first "
    "group, the dense chain sums them (negative or past-2^32 int32 sizes)"))
@pytest.mark.parametrize("sizes", TWO_INTERVALS, ids=str)
def test_ragged_dot_rows_in_two_intervals_match_cpu(sizes):
    fn, x, w, gs = _ragged_case(sizes, np.int32, 10, seed=19)
    check(fn, x, w, gs, rtol=1e-5, atol=1e-5)


def _membership(sizes, m):
    """[m, g] dense-mask membership over int32 bounds (the cumsum and the
    compares wrap as jax's do)."""
    gs = np.array(sizes, np.int32)
    with np.errstate(over="ignore"):
        ends = np.cumsum(gs, dtype=np.int32)
        starts = ends - gs
    rows = np.arange(m, dtype=np.int32)[:, None]
    return (starts[None, :] <= rows) & (rows < ends[None, :])


@pytest.mark.parametrize("sizes", TWO_INTERVALS, ids=str)
def test_ragged_dot_rows_in_two_intervals_take_first(sizes):
    fn, x, w, gs = _ragged_case(sizes, np.int32, 10, seed=19)
    got = run_metal(fn, x, w, gs)[0]
    with jax.default_device(jax.devices("cpu")[0]):
        want = np.asarray(jax.jit(fn)(x, w, gs))
    member = _membership(sizes, 10)
    first = np.where(member.any(1), member.argmax(1), -1)
    ref = np.stack([x[i] @ w[j] if j >= 0 else np.zeros(4, np.float32)
                    for i, j in enumerate(first)])
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    # The deviation is confined to the double-covered rows, and real there.
    differs = np.any(np.abs(got - want) > 1e-4, axis=1)
    assert np.array_equal(differs, member.sum(1) >= 2), (
        f"rows differing from the CPU {np.where(differs)[0].tolist()}, "
        f"double-covered {np.where(member.sum(1) >= 2)[0].tolist()}")


# 64-bit group sizes (x64, or an exported artifact) must decline too: the
# bounds pass INT32_MAX without wrapping and the fused path's int32 cast
# truncated them ([2^31, 5] put every row on group 1, [5, 2^32] zeroed rows
# 5..9 of group 1).  x64 is process-wide, so a child runs the cases on both
# backends with the narration on; each case must match the CPU and its one
# candidate must be rejected as "wider than 32 bits".
WIDE = [("int64", [B31, 5]), ("int64", [5, 2**32]), ("int64", [2**32, 5]),
        ("int64", [6, -4, 2]), ("int64", [3, 4, 3]), ("uint64", [3, 4, 3])]


def _child_x64():
    import json
    import sys

    assert jax.config.jax_enable_x64
    for i, (dt, sizes) in enumerate(WIDE):
        fn, x, w, gs = _ragged_case(sizes, np.dtype(dt), 10, seed=23)
        fn.__name__ = f"rgt_x64_{i}"
        print(f"RGT-BEGIN jit_rgt_x64_{i}", file=sys.stderr, flush=True)
        got = run_metal(fn, x, w, gs)[0]
        with jax.default_device(jax.devices("cpu")[0]):
            want = np.asarray(jax.jit(fn)(x, w, gs))
        print("RGT-X64 " + json.dumps(
            [i, float(np.max(np.abs(got.astype(np.float64) - want)))]),
            flush=True)


def test_ragged_dot_64bit_group_sizes():
    import json
    import subprocess
    import sys

    env = dict(os.environ, METALJAX_DEBUG="1", JAX_ENABLE_X64="1")
    proc = subprocess.run([sys.executable, os.path.abspath(__file__), "--x64"],
                          env=env, capture_output=True, text=True,
                          cwd=os.path.dirname(__file__), timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    errs = dict(json.loads(ln[8:]) for ln in proc.stdout.splitlines()
                if ln.startswith("RGT-X64 "))
    chunks = _chunks(proc.stderr)
    problems = []
    for i, (dt, sizes) in enumerate(WIDE):
        if errs.get(i, np.inf) > 1e-5:
            problems.append(f"{dt} {sizes}: max|err| {errs.get(i)} vs CPU")
        n, d, rej, _names = _decision(chunks, f"jit_rgt_x64_{i}")
        want = f"(the row iota's values are wider than 32 bits (i{dt[-2:]}))" \
            if dt.startswith("int") else \
            f"(the row iota's values are wider than 32 bits (ui{dt[-2:]}))"
        if (n, d, rej) != (0, 0, [want]):
            problems.append(f"{dt} {sizes}: {n} ragged, rejections {rej}; "
                            f"want 0, {want}")
    assert not problems, "\n".join(problems)


# The decode form at ONE group: top-1 routing over a single expert.  Its
# cumsum window, like every g = 1 cumsum, carries no padding attribute, which
# MatchCumsum reads as [g - 1, 0] = [0, 0]; the decode proof then fires on
# all three dots (gate and up `decode nopad`, down `decode-rows nopad`).
G1_TILE = 16


def _g1_decode_fn():
    def rgt_g1_decode(x2d, wr, wg, wu, wd):
        probs = jax.nn.softmax((x2d @ wr).astype(jnp.float32), axis=-1)
        _vals, ids = lax.top_k(probs, 1)
        V = ids.reshape(-1)
        perm = jnp.argsort(V)
        rows = jnp.repeat(x2d, 1, axis=0)[perm]
        gs = jnp.bincount(V, length=1)
        zero = jnp.zeros((), x2d.dtype)
        rp = lax.pad(rows, zero, ((0, G1_TILE - 1, 0), (0, 0, 0)))
        a = lax.ragged_dot(rp, wg, gs, preferred_element_type=x2d.dtype)[:1]
        b = lax.ragged_dot(rp, wu, gs, preferred_element_type=x2d.dtype)[:1]
        hm = (a * jax.nn.sigmoid(a)) * b
        hp = lax.pad(hm, zero, ((0, G1_TILE - 1, 0), (0, 0, 0)))
        o = lax.ragged_dot(hp, wd, gs, preferred_element_type=x2d.dtype)[:1]
        return o[jnp.argsort(perm)]

    rng = np.random.RandomState(29)
    args = [(rng.standard_normal(s) * sc).astype(np.float32) for s, sc in
            [((1, 32), 1.0), ((32, 1), 0.3), ((1, 32, 16), 0.2),
             ((1, 32, 16), 0.2), ((1, 16, 32), 0.2)]]
    return rgt_g1_decode, args


def test_ragged_dot_g1_decode_matches_cpu():
    fn, args = _g1_decode_fn()
    check(fn, *args, rtol=1e-5, atol=1e-5)


# The match DECISIONS, which the value tests above cannot see: a base form
# that stopped matching still computes the right answer through the dense
# chain (that is how jax 0.12's starts spelling went unnoticed).  A child
# process runs each program under METALJAX_DEBUG=1 and the plugin's
# narration is checked per program: (program, sizes dtype, sizes, m, g, pad,
# expect) with expect = (ragged dispatches, decode dispatches, a substring
# of the matched name or None), or the reason the one candidate is
# rejected with.
_NARROW_WHY = "the row iota's values are narrower than 32 bits"
_UNSIGNED_WHY = "the row iota's values are unsigned"
DECISIONS = [
    ("rgt_f32", "int32", [3, 2, 0, 4], 10, 4, 0, (1, 0, "g4m10M10")),
    ("rgt_padded", "int32", [3, 2, 0, 4], 10, 4, 6, (1, 0, "g4m10M16")),
    ("rgt_g1", "int32", [7], 10, 1, 0, (1, 0, "g1m10M10")),
    ("rgt_over", "int32", [4, 9, 5], 10, 3, 0, (1, 0, None)),
    ("rgt_wrap", "int32", [5, B31 - 1], 10, 2, 0, (1, 0, None)),
    ("rgt_wrap_pad", "int32", [5, B31 - 1], 10, 2, 6, (1, 0, "g2m10M16")),
    ("rgt_stepdown", "int32", [5, -10, 3], 10, 3, 0, (1, 0, None)),
    ("rgt_i8", "int8", [100, 100], 200, 2, 0, f"{_NARROW_WHY} (i8)"),
    ("rgt_u8", "uint8", [150, 150], 300, 2, 0, f"{_NARROW_WHY} (ui8)"),
    ("rgt_i8_over", "int8", [100, 100], 10, 2, 0, f"{_NARROW_WHY} (i8)"),
    ("rgt_u32", "uint32", [10, 3_000_000_000], 20, 2, 0,
     f"{_UNSIGNED_WHY} (ui32)"),
]


def _chunks(stderr):
    """The narration lines after each `RGT-BEGIN <program>` marker."""
    chunks, cur = {}, None
    for ln in stderr.splitlines():
        if ln.startswith("RGT-BEGIN "):
            cur = ln.split()[1]
            chunks[cur] = []
        elif cur is not None:
            chunks[cur].append(ln)
    return chunks


def _decision(chunks, prog):
    """(ragged dispatches, decode dispatches, rejections, matched names)."""
    import re

    lines = chunks[prog]
    n = d = 0
    for ln in lines:
        m = re.search(rf"\] {prog}: .*?(\d+) ragged dispatch\(es\) \((\d+) decode\)", ln)
        if m:
            n, d = int(m.group(1)), int(m.group(2))
    rej = [ln.split("rejected a candidate ", 1)[1] for ln in lines
           if "ragged: rejected a candidate" in ln]
    names = [ln.split("matched a ragged dispatch (", 1)[1].split(",")[0]
             for ln in lines if "ragged: matched a ragged dispatch" in ln]
    return n, d, rej, names


def _child_decisions():
    """Child process: each DECISIONS program, the g = 1 decode layer and
    both fixtures on the metal device, a marker line on stderr (where the
    plugin narrates) before each."""
    import sys

    dev = jax.devices("metal")[0]
    for i, (prog, dt, sizes, m, g, pad, _expect) in enumerate(DECISIONS):
        fn, x, w, gs = _ragged_case(sizes, np.dtype(dt), m, seed=31 + i,
                                    pad=pad)
        fn.__name__ = prog
        print(f"RGT-BEGIN jit_{prog}", file=sys.stderr, flush=True)
        with jax.default_device(dev):
            np.asarray(jax.jit(fn)(x, w, gs))
    fn, args = _g1_decode_fn()
    print("RGT-BEGIN jit_rgt_g1_decode", file=sys.stderr, flush=True)
    with jax.default_device(dev):
        np.asarray(jax.jit(fn)(*args))
    for name, prog in ((CONCAT, "jit_rgx_concat"), (SUBTRACT, "jit_rgx_subtract")):
        print(f"RGT-BEGIN {prog}", file=sys.stderr, flush=True)
        run_module(_text(name), _inputs())


def test_ragged_match_decisions():
    import subprocess
    import sys

    env = dict(os.environ, METALJAX_DEBUG="1")
    proc = subprocess.run([sys.executable, os.path.abspath(__file__)],
                          env=env, capture_output=True, text=True,
                          cwd=os.path.dirname(__file__), timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    chunks = _chunks(proc.stderr)

    problems = []
    for prog, _dt, _sizes, _m, _g, _pad, expect in DECISIONS:
        n, d, rej, names = _decision(chunks, f"jit_{prog}")
        if isinstance(expect, tuple):
            want_n, want_d, want_name = expect
            ok = (n, d, rej) == (want_n, want_d, []) and len(names) == want_n \
                and (want_name is None or all(want_name in x for x in names))
            want = f"{want_n} ragged ({want_d} decode), named {want_name}"
        else:
            ok = (n, d, rej) == (0, 0, [f"({expect})"])
            want = f"0 ragged, rejected ({expect})"
        if not ok:
            problems.append(f"jit_{prog}: {n} ragged ({d} decode), "
                            f"rejections {rej}, names {names}; want {want}")
    # The g = 1 decode layer and both fixture spellings: the gate, up and
    # down dots all in the decode form (execute_test's "ragged spellings"
    # pins the rest).
    for prog in ("jit_rgt_g1_decode", "jit_rgx_concat", "jit_rgx_subtract"):
        n, d, rej, names = _decision(chunks, prog)
        if (n, d, rej) != (3, 3, []):
            problems.append(f"{prog}: {n} ragged ({d} decode), rejections "
                            f"{rej}; want 3 (3 decode)")
    names = _decision(chunks, "jit_rgt_g1_decode")[3]
    if sorted(names) != ["g1m1M16k16n32 decode-rows nopad",
                         "g1m1M16k32n16 decode nopad",
                         "g1m1M16k32n16 decode nopad"]:
        problems.append(f"jit_rgt_g1_decode: matched {names}")
    assert not problems, "\n".join(problems)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--x64"]:
        _child_x64()
    else:
        _child_decisions()
