"""Which order a float compare runs in: the readers that do not lower it.

A `stablehlo.compare` on floats is IEEE (compare_type FLOAT, or none) or
IEEE totalOrder (TOTALORDER -- and, as XLA reads them, SIGNED/UNSIGNED):
-NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN.  `LowerCompare` implements
both, the latter by integer keys.  Several readers instead take a compare's
DIRECTION and run their own arithmetic, which is IEEE, and through 0.11.9
none of them asked for the type -- so a TOTALORDER compare there ran as an
IEEE one, silently wrong on NaNs and signed zeros:

  * the msl_scan codegen.  `lax.lt_to_p`, `le_to_p` and `eq_to_p` are public
    jax and emit TOTALORDER; inside a `lax.scan` body they got a kernel and
    an IEEE compare.  Now the analyzer declines any order but the plain one
    (metal_compare.h is an allowlist): an invariant compare is hoisted and
    computed by `LowerCompare`, anything else leaves the loop interpreted;
  * select_and_gather_add (now the generic window fold, which lowers the
    body) and select_and_scatter (now a decline) -- hand-written programs:
    jax's selects are `ge`/`le`, FLOAT;
  * the bare sort comparator, the other way round: a FLOAT `LT` of the
    argument pair sorted by totalOrder keys, putting every -0 before every
    +0 where XLA's stable IEEE sort keeps them in input order.

And `LowerCompare` itself read SIGNED/UNSIGNED on floats as IEEE, where XLA
reads them as totalOrder.  Every case compares Metal against XLA:CPU bit for
bit, and checks on CPU that its inputs tell the two orders apart.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from helpers import metal_device, run_metal, run_module

NAN = np.float32(np.nan)


def _cpu(f, *args):
    with jax.default_device(jax.devices("cpu")[0]):
        return [np.asarray(x) for x in jax.tree.leaves(jax.jit(f)(*args))]


def _run_cpu(text, args):
    from jax._src.lib import xla_client as xc

    cpu = jax.devices("cpu")[0]
    exe = cpu.client.compile_and_load(text, [cpu], xc.CompileOptions())
    outs = exe.execute([jax.device_put(np.asarray(a), cpu) for a in args])
    return [np.asarray(o) for o in outs]


def _same_bits(xs, ys):
    return len(xs) == len(ys) and all(
        x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        for x, y in zip(xs, ys))


def _assert_bits(got, want):
    assert _same_bits(got, want), f"metal {got} != cpu {want}"


def _lower(f, args):
    with jax.default_device(metal_device()):
        return jax.jit(f).lower(*args).as_text()


def _retype(text, old, new):
    """Every `old` compare type in `text` made `new`."""
    n = text.count(f", {old} :")
    assert n > 0, f"the module holds no {old} compare"
    return text.replace(f", {old} :", f", {new} :")


# --- msl_scan: TOTALORDER inside a counted loop body -----------------------

def _scan_total(prim):
    def f(h0, xs):
        def cell(h, x):
            h = jnp.where(prim.bind(x, h), h + 1.0, h - 1.0)
            return h, h
        return lax.scan(cell, h0, xs)
    return f


def _scan_ieee(cmp):
    def f(h0, xs):
        def cell(h, x):
            h = jnp.where(cmp(x, h), h + 1.0, h - 1.0)
            return h, h
        return lax.scan(cell, h0, xs)
    return f


# x walks -0 / NaN / -NaN / +0 against an h that starts at +0 and moves.
_XS = np.broadcast_to(
    np.resize(np.array([-0.0, NAN, -NAN, 0.0], np.float32), 12)[:, None, None],
    (12, 4, 32)).astype(np.float32).copy()
_H0 = np.zeros((4, 32), np.float32)


@pytest.mark.parametrize("name,prim,ieee", [
    ("lt", lax.lt_to_p, lax.lt),
    ("le", lax.le_to_p, lax.le),
    ("eq", lax.eq_to_p, lax.eq),
])
def test_msl_scan_totalorder_compare(name, prim, ieee):
    f = _scan_total(prim)
    want = _cpu(f, _H0, _XS)
    assert not _same_bits(want, _cpu(_scan_ieee(ieee), _H0, _XS)), (
        "these inputs no longer tell totalOrder from IEEE")
    _assert_bits(run_metal(f, _H0, _XS), want)


# A counted while whose compare reads only values captured from main: the
# msl analyzer hoists it out of the kernel (`TryHoist`), and `LowerCompare`
# computes it once per call.
_HOIST = """
module @hoist {
  func.func public @main(%h0: tensor<4x32xf32>, %w: tensor<4x32xf32>) -> tensor<4x32xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %n = stablehlo.constant dense<12> : tensor<i32>
    %half = stablehlo.constant dense<5.000000e-01> : tensor<4x32xf32>
    %one = stablehlo.constant dense<1.000000e+00> : tensor<4x32xf32>
    %r:2 = stablehlo.while(%i = %c0, %h = %h0) : tensor<i32>, tensor<4x32xf32>
     cond {
      %p = stablehlo.compare LT, %i, %n, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
     } do {
      %c = stablehlo.compare GE, %w, %half, CMPTYPE : (tensor<4x32xf32>, tensor<4x32xf32>) -> tensor<4x32xi1>
      %hp = stablehlo.add %h, %one : tensor<4x32xf32>
      %hm = stablehlo.subtract %h, %one : tensor<4x32xf32>
      %hn = stablehlo.select %c, %hp, %hm : tensor<4x32xi1>, tensor<4x32xf32>
      %i1 = stablehlo.add %i, %c1 : tensor<i32>
      stablehlo.return %i1, %hn : tensor<i32>, tensor<4x32xf32>
     }
    return %r#1 : tensor<4x32xf32>
  }
}
"""

_HOIST_W = np.where(np.arange(128).reshape(4, 32) % 3 == 0, NAN,
                    np.float32(0.75)).astype(np.float32)


@pytest.mark.parametrize("cmptype", ["FLOAT", "TOTALORDER"])
def test_msl_scan_hoisted_compare(cmptype):
    text = _HOIST.replace("CMPTYPE", cmptype)
    args = (_H0, _HOIST_W)
    want = _run_cpu(text, args)
    if cmptype == "TOTALORDER":
        assert not _same_bits(
            want, _run_cpu(_HOIST.replace("CMPTYPE", "FLOAT"), args))
    _assert_bits(run_module(text, args), want)


# --- LowerCompare: SIGNED / UNSIGNED on floats are totalOrder in XLA -------

_ELEMENTWISE = """
module @cmp {
  func.func public @main(%x: tensor<8xf32>, %y: tensor<8xf32>) -> (tensor<8xi1>, tensor<8xi1>, tensor<8xi1>) {
    %a = stablehlo.compare LT, %x, %y, CMPTYPE : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
    %b = stablehlo.compare EQ, %x, %y, CMPTYPE : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
    %c = stablehlo.compare GE, %x, %y, CMPTYPE : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
    return %a, %b, %c : tensor<8xi1>, tensor<8xi1>, tensor<8xi1>
  }
}
"""

_PAIR_X = np.array([-0.0, 0.0, NAN, -NAN, NAN, 1.0, -np.inf, NAN], np.float32)
_PAIR_Y = np.array([0.0, -0.0, NAN, NAN, np.inf, NAN, -NAN, -1.0], np.float32)


@pytest.mark.parametrize("cmptype", ["FLOAT", "TOTALORDER", "SIGNED",
                                     "UNSIGNED"])
def test_elementwise_float_compare_types(cmptype):
    text = _ELEMENTWISE.replace("CMPTYPE", cmptype)
    args = (_PAIR_X, _PAIR_Y)
    want = _run_cpu(text, args)
    ieee = _run_cpu(_ELEMENTWISE.replace("CMPTYPE", "FLOAT"), args)
    assert _same_bits(want, ieee) == (cmptype == "FLOAT")
    _assert_bits(run_module(text, args), want)


# --- the windowed selects: read for a direction, run as IEEE ----------------

def _pool(x):
    return lax.reduce_window(x, -jnp.inf, lax.max, (2,), (2,), "VALID")


# Each window holds a -0/+0 pair or a NaN in LEADING position (a NaN behind
# the leader is a separate, pre-existing IEEE-path difference of these
# kernels; see the module notes in test_weakorder.py).
_POOL_X = np.array([-0.0, 0.0, 0.0, -0.0, NAN, 1.0, -NAN, -1.0], np.float32)
_POOL_T = np.arange(1, 9, dtype=np.float32)


def test_select_and_gather_add_totalorder():
    """jvp of max-pool is select_and_gather_add; under TOTALORDER +0 beats
    -0 and +NaN beats everything, -NaN nothing.  Not the arm's (it runs an
    IEEE max), so the generic window fold lowers the body."""
    text = _lower(lambda x, t: jax.jvp(_pool, (x,), (t,))[1],
                  (_POOL_X, _POOL_T))
    total = _retype(text, "FLOAT", "TOTALORDER")
    args = (_POOL_X, _POOL_T)
    want = _run_cpu(total, args)
    assert not _same_bits(want, _run_cpu(text, args))
    _assert_bits(run_module(text, args), _run_cpu(text, args))
    _assert_bits(run_module(total, args), want)


def test_select_and_scatter_totalorder_declined():
    """grad of max-pool is select_and_scatter, whose kernel is an IEEE max:
    a TOTALORDER select is declined rather than run as one."""
    text = _lower(lambda x: jax.grad(lambda x: _pool(x).sum())(x), (_POOL_X,))
    total = _retype(text, "FLOAT", "TOTALORDER")
    assert not _same_bits(_run_cpu(total, (_POOL_X,)),
                          _run_cpu(text, (_POOL_X,)))
    _assert_bits(run_module(text, (_POOL_X,)), _run_cpu(text, (_POOL_X,)))
    with pytest.raises(Exception,
                       match="select_and_scatter: compare_type TOTALORDER"):
        run_module(total, (_POOL_X,))


# --- the bare sort comparator under FLOAT ----------------------------------

_BARE_SORT = """
module @bare_sort {
  func.func public @main(%x: tensor<8xf32>, %i: tensor<8xi32>) -> (tensor<8xf32>, tensor<8xi32>) {
    %0:2 = "stablehlo.sort"(%x, %i) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>, %c: tensor<i32>, %d: tensor<i32>):
      %r = stablehlo.compare DIR, %a, %b, CMPTYPE : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %r : tensor<i1>
    }) {dimension = 0 : i64, is_stable = true} : (tensor<8xf32>, tensor<8xi32>) -> (tensor<8xf32>, tensor<8xi32>)
    return %0#0, %0#1 : tensor<8xf32>, tensor<8xi32>
  }
}
"""


@pytest.mark.parametrize("direction", ["LT", "GT"])
@pytest.mark.parametrize("cmptype", ["FLOAT", "TOTALORDER"])
def test_bare_sort_signed_zeros(cmptype, direction):
    """No NaNs: IEEE leaves them unordered, and XLA's placement of an
    unordered element is its sort algorithm's, not a semantics."""
    x = np.array([0.0, -0.0, 1.0, -0.0, 0.0, -1.0, -0.0, 2.0], np.float32)
    args = (x, np.arange(8, dtype=np.int32))
    text = (_BARE_SORT.replace("CMPTYPE", cmptype)
            .replace("DIR", direction))
    want = _run_cpu(text, args)
    other = "TOTALORDER" if cmptype == "FLOAT" else "FLOAT"
    assert not _same_bits(want, _run_cpu(
        _BARE_SORT.replace("CMPTYPE", other).replace("DIR", direction), args))
    _assert_bits(run_module(text, args), want)


# --- the lexicographic comparator tree ---------------------------------------
#
# A multi-key sort's comparator is a select tree, which the plugin never runs:
# `kLexSort` sorts by keys it builds itself.  Through round 2 it trusted the
# tree's vocabulary and keyed every float canonicalized (kind 4) -- right for
# jax's tree, which canonicalizes and then decides under TOTALORDER, but a
# hand-written tree deciding on the RAW arguments under TOTALORDER orders -0
# below +0 and NaNs by sign.  Now the tree is matched op for op (`MatchLexTree`)
# and its compares pick the key: raw TOTALORDER -> raw totalOrder keys;
# anything that is not a lexicographic LT over the leading operands declines.

_LEX = """
module @lex {
  func.func public @main(%x: tensor<4xf32>, %y: tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>) {
    %0:2 = "stablehlo.sort"(%x, %y) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>, %c: tensor<i32>, %d: tensor<i32>):
      %lt0 = stablehlo.compare LT, %a, %b, CT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %eq0 = stablehlo.compare EQ, %a, %b, CT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %lt1 = stablehlo.compare LT, %c, %d, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %and = stablehlo.and %eq0, %lt1 : tensor<i1>
      %or = stablehlo.or %lt0, %and : tensor<i1>
      stablehlo.return %or : tensor<i1>
    }) {dimension = 0 : i64, is_stable = true} : (tensor<4xf32>, tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xi32>
  }
}
"""
_LEX_Y = np.array([3, 2, 1, 0], np.int32)


@pytest.mark.parametrize("x", [
    np.array([0.0, -0.0, 0.0, -0.0], np.float32),
    np.array([NAN, 1.0, -NAN, 1.0], np.float32),
], ids=["signed_zeros", "signed_nans"])
def test_lex_tree_raw_totalorder(x):
    """[0, -0, 0, -0] by (x, y): raw totalOrder puts both -0 first, and the
    tie on x is broken by y -- y sorts to [0, 2, 1, 3], where canonicalized
    keys tie all four zeros and give [0, 1, 2, 3]."""
    text = _LEX.replace("CT", "TOTALORDER")
    args = (x, _LEX_Y)
    want = _run_cpu(text, args)
    assert not _same_bits(want, _run_cpu(_LEX.replace("CT", "FLOAT"), args))
    _assert_bits(run_module(text, args), want)


def test_lex_tree_float_signed_zeros():
    """The IEEE tree ties -0 with +0 (canonicalized keys, unchanged)."""
    text = _LEX.replace("CT", "FLOAT")
    args = (np.array([0.0, -0.0, 0.0, -0.0], np.float32), _LEX_Y)
    _assert_bits(run_module(text, args), _run_cpu(text, args))


@pytest.mark.parametrize("edit,why", [
    # OR of the two keys' LTs: not lexicographic.
    (("%and = stablehlo.and %eq0, %lt1", "%and = stablehlo.and %lt1, %lt1"),
     "comparator tree"),
    # the first key decided on a clamp of x, not x: sorted by the clamp.
    (("%lt0 = stablehlo.compare LT, %a, %b, CT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n"
      "      %eq0 = stablehlo.compare EQ, %a, %b, CT",
      "%z = stablehlo.constant dense<0.0> : tensor<f32>\n"
      "      %na = stablehlo.compare LT, %a, %z, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n"
      "      %ca = stablehlo.select %na, %z, %a : tensor<i1>, tensor<f32>\n"
      "      %nb = stablehlo.compare LT, %b, %z, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n"
      "      %cb = stablehlo.select %nb, %z, %b : tensor<i1>, tensor<f32>\n"
      "      %lt0 = stablehlo.compare LT, %ca, %cb, CT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n"
      "      %eq0 = stablehlo.compare EQ, %ca, %cb, CT"),
     "comparator tree does not decide key 0"),
    # the first key's tie read off the SECOND pair.
    (("%eq0 = stablehlo.compare EQ, %a, %b, CT : (tensor<f32>, tensor<f32>)",
      "%eq0 = stablehlo.compare EQ, %c, %d, SIGNED : (tensor<i32>, tensor<i32>)"),
     "comparator tree"),
], ids=["or_of_lts", "clamped_key", "tie_on_other_pair"])
def test_lex_tree_not_lexicographic_declines(edit, why):
    """Trees the old vocabulary check accepted and ran as a plain two-key
    sort; each orders differently on XLA:CPU."""
    old, new = edit
    assert old in _LEX
    text = _LEX.replace(old, new).replace("CT", "TOTALORDER")
    plain = _LEX.replace("CT", "TOTALORDER")
    x = np.array([-2.0, 1.0, -1.0, 1.0], np.float32)
    args = (x, _LEX_Y)
    assert not _same_bits(_run_cpu(text, args), _run_cpu(plain, args))
    with pytest.raises(Exception, match=why):
        run_module(text, args)


# jax's canonicalization, spelled out: per side `select(ne(s, s), NaN,
# select(eq(s, Z1), 0, s))`.  jax's Z1 is 0 (every zero to +0); its
# constant rounds to a NaN only on f8E8M0FNU, which has no zero to merge.
# Any other grid with a NaN Z1 merges nothing -- the tree keeps -0 below +0
# under TOTALORDER -- but `ReadLexSide` took the NaN step on every grid and
# keyed the side canonicalized (kind 4, -0 == +0): [0, 2, 1, 3] on CPU,
# [0, 1, 2, 3] on Metal.  Now a NaN Z1 is a canonicalization only where the
# grid has no zero, and the f32 tree declines.
_LEX_CANON = """
module @lex {
  func.func public @main(%x: tensor<4xf32>, %y: tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>) {
    %0:2 = "stablehlo.sort"(%x, %y) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>, %c: tensor<i32>, %d: tensor<i32>):
      %nan = stablehlo.constant dense<0x7FC00000> : tensor<f32>
      %z1 = stablehlo.constant dense<Z1> : tensor<f32>
      %z2 = stablehlo.constant dense<0.0> : tensor<f32>
      %ea = stablehlo.compare EQ, %a, %z1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %ia = stablehlo.select %ea, %z2, %a : tensor<i1>, tensor<f32>
      %na = stablehlo.compare NE, %a, %a, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %ka = stablehlo.select %na, %nan, %ia : tensor<i1>, tensor<f32>
      %eb = stablehlo.compare EQ, %b, %z1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %ib = stablehlo.select %eb, %z2, %b : tensor<i1>, tensor<f32>
      %nb = stablehlo.compare NE, %b, %b, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %kb = stablehlo.select %nb, %nan, %ib : tensor<i1>, tensor<f32>
      %lt0 = stablehlo.compare LT, %ka, %kb, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %eq0 = stablehlo.compare EQ, %ka, %kb, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %lt1 = stablehlo.compare LT, %c, %d, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %and = stablehlo.and %eq0, %lt1 : tensor<i1>
      %or = stablehlo.or %lt0, %and : tensor<i1>
      stablehlo.return %or : tensor<i1>
    }) {dimension = 0 : i64, is_stable = true} : (tensor<4xf32>, tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xi32>
  }
}
"""
_SIGNED_ZEROS = np.array([0.0, -0.0, 0.0, -0.0], np.float32)


@pytest.mark.parametrize("z1", ["0.0", "-0.0"])
def test_lex_tree_canonical_zero_step(z1):
    """jax's zero step (Z1 = 0) and a -0 one, which FLOAT EQ also matches:
    both merge the zeros, so -0 and +0 tie and y breaks the tie."""
    text = _LEX_CANON.replace("Z1", z1)
    args = (_SIGNED_ZEROS, _LEX_Y)
    _assert_bits(run_module(text, args), _run_cpu(text, args))


def test_lex_tree_nan_zero_step_on_a_grid_with_zeros_declines():
    text = _LEX_CANON.replace("Z1", "0x7FC00000")
    args = (_SIGNED_ZEROS, _LEX_Y)
    assert not _same_bits(_run_cpu(text, args),
                          _run_cpu(_LEX_CANON.replace("Z1", "0.0"), args))
    with pytest.raises(Exception, match="comparator tree does not decide"):
        run_module(text, args)


def test_lex_tree_e8m0fnu_takes_the_lex_sort():
    """f8E8M0FNU, the one grid where jax's zero constant IS a NaN: its
    multi-key sort keeps the lexicographic arm, and matches CPU."""
    import ml_dtypes
    from helpers import tape_of

    x = np.array([4.0, 1.0, 0.5, 4.0, 2.0, 1.0], ml_dtypes.float8_e8m0fnu)
    y = np.array([0, 5, 1, 4, 2, 3], np.int32)
    f = lambda x, y: lax.sort((x, y), num_keys=2)
    _assert_bits(run_metal(f, x, y), _cpu(f, x, y))
    tape = tape_of("""
import numpy as np, jax, ml_dtypes
from jax import lax
x = np.array([4.0, 1.0, 0.5, 4.0], ml_dtypes.float8_e8m0fnu)
y = np.arange(4, dtype=np.int32)
with jax.default_device(jax.devices("metal")[0]):
    jax.tree.map(np.asarray, jax.jit(lambda x, y: lax.sort((x, y),
                                                           num_keys=2))(x, y))
""")
    assert "metaljax.lex_sort" in tape, tape[-3000:]
