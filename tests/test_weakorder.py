"""`compare_type WEAKORDER` (VHLO 1.22) is declined at compile, by name.

StableHLO 1.22 -- XLA d8679698, jax 0.12's pin -- adds a fifth comparison
type for floats: WEAKORDER, under which NaN == NaN, every NaN orders above
+inf, and -0 == +0.  jax never emits it (its float compares are FLOAT, and
TOTALORDER in sort comparators and the public `lax.lt_to_p` / `le_to_p` /
`eq_to_p`).  The plugin runs a float compare as IEEE or as TOTALORDER's
integer keys -- and several of its readers (the sort, argmax-pair and
select-and-scatter arms, the msl_scan codegen) as IEEE only -- so running a
WEAKORDER compare as either would be silently wrong on NaNs and signed
zeros.  Oleg's call for the jax 0.12 move is to decline it rather than
implement it.  `metal_compare.h` makes that an allowlist (a compare type a
reader does not implement is never run as IEEE by default), and
`LowerModule` declines a WEAKORDER compare anywhere in the module before any
reader sees it; the cases below put one in front of each reader -- the
elementwise lowering, the sort comparator recognizer (the bare compare, the
key chain and the lexicographic select tree), the argmax/argmin-pair reduce,
select_and_gather_add, select_and_scatter, the generic reduce and
reduce_window bodies, and the msl_scan kernel codegen (whose loop would
otherwise run its kernel with no interpreted fallback), directly and through
the hoist path.  test_compare_order.py covers TOTALORDER at the same readers.

The modules are jax's own lowerings with their float compares rewritten to
WEAKORDER, sent as raw StableHLO through `compile_and_load`.  jaxlib
serializes a module at min(plugin VHLO, its own), so these reach the plugin
only when it advertises VHLO >= 1.22.0 (the 1.20 plugins built on XLA
91888df6 cannot receive them at all).  XLA:CPU implements WEAKORDER, so each
case also checks, on CPU, that its inputs give a different answer under
WEAKORDER than under the reading the plugin would otherwise have applied --
i.e. that a plugin which ran the compare as IEEE would have been caught.
"""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from helpers import metal_device, run_module
from test_compare_order import _H0, _HOIST, _HOIST_W

NAN = np.float32(np.nan)
_DECLINED = r"compare_type WEAKORDER"


def _plugin_vhlo():
    from jax._src import xla_bridge as xb

    metal_device()   # a plugin that fails to load fails the test, loudly
    return tuple(xb.backend_stablehlo_version("metal") or ())


@pytest.fixture(autouse=True)
def _needs_vhlo_1_22():
    # An older plugin cannot receive a WEAKORDER module at all: jaxlib refuses
    # to serialize it below VHLO 1.22.0, before the plugin sees anything.
    # Asked per test, not at import, so collecting this file initializes no
    # backend.
    if _plugin_vhlo() < (1, 22, 0):
        pytest.skip("the plugin advertises VHLO < 1.22.0: WEAKORDER cannot "
                    "reach it")


def _to_weakorder(text, pick=lambda line: True):
    """Every float compare in `text` (FLOAT or TOTALORDER) on a line `pick`
    accepts made WEAKORDER."""
    out, n = [], 0
    for line in text.splitlines():
        if "stablehlo.compare" in line and pick(line):
            line, k = re.subn(r"\b(FLOAT|TOTALORDER)\b", "WEAKORDER", line)
            n += k
        out.append(line)
    assert n > 0, "the module holds no float compare to rewrite"
    return "\n".join(out)


def _run_cpu(text, args):
    from jax._src.lib import xla_client as xc

    cpu = jax.devices("cpu")[0]
    exe = cpu.client.compile_and_load(text, [cpu], xc.CompileOptions())
    outs = exe.execute([jax.device_put(np.asarray(a), cpu) for a in args])
    return [np.asarray(o) for o in outs]


def _lower(f, args):
    with jax.default_device(metal_device()):
        return jax.jit(f).lower(*args).as_text()


def _same_bits(xs, ys):
    return len(xs) == len(ys) and all(
        x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        for x, y in zip(xs, ys))


def _assert_matches(got, want):
    # Bit for bit: an elementwise compare would call -0 == +0 and ignore NaN
    # signs, which are what these inputs are about.
    assert _same_bits(got, want), f"metal {got} != cpu {want}"


def _pool(x):
    return lax.reduce_window(x, -jnp.inf, lax.max, (2,), (2,), "VALID")


def _scan_with_compare(h0, xs):
    def cell(h, x):
        h = jnp.where(x >= h, h + 1.0, h - 1.0)
        return h, h
    return lax.scan(cell, h0, xs)


# Each NaN LEADS its (stride-2) window: there IEEE `NaN >= x` is false, so the
# select moves on, while WEAKORDER keeps the NaN.  A NaN in a later window
# position is avoided on purpose: Metal's select_and_scatter and
# select_and_gather_add keep the earlier element there where XLA:CPU picks the
# NaN -- a pre-existing IEEE-path difference, independent of WEAKORDER, which
# would fail the as-jax-wrote-it check below for the wrong reason.
_POOL_X = np.array([NAN, 1.0, -0.0, 0.0, 2.0, 3.0, NAN, np.inf], np.float32)

# name -> (function, args, whether the inputs tell WEAKORDER from the reading
# the plugin would otherwise apply).  The two sorts are jax's canonicalizing
# comparators: -0 -> +0 and every NaN -> one NaN BEFORE the compare, which is
# exactly what makes a weak order and a total order agree, so their answers
# coincide (the plugin's lexicographic arm canonicalizes the same way); they
# are here for the decline, and `test_bare_sort_comparator` below is the
# sort case that discriminates.
CASES = {
    # LowerCompare: NaN == NaN, NaN above +inf.
    "elementwise": (
        lambda x, y: (x == y, x < y, x >= y),
        (np.array([NAN, NAN, -0.0, 0.0, np.inf, 1.0], np.float32),
         np.array([NAN, np.inf, 0.0, -0.0, NAN, NAN], np.float32)),
        True),
    # The argmin-pair reduce never lowers its body; IEEE argmin lets the NaN
    # win, WEAKORDER puts NaN above +inf.
    "argmin_pair_reduce": (
        lambda x: jnp.argmin(x, axis=-1),
        (np.array([[1.0, NAN, np.inf, NAN], [0.0, -0.0, 1.0, 2.0]],
                  np.float32),),
        True),
    # ...with ONLY its NaN test (`ne(x, x)`) rewritten: WEAKORDER's NaN == NaN
    # makes it false, and the NaN stops winning.
    "argmin_pair_reduce_ne_only": (
        lambda x: jnp.argmin(x, axis=-1),
        (np.array([[1.0, NAN, np.inf, NAN], [0.0, -0.0, 1.0, 2.0]],
                  np.float32),),
        True, lambda line: " NE," in line),
    # The sort recognizer's key chain (jax's canonicalization) ending in a
    # TOTALORDER compare.
    "sort_key_chain": (
        lambda x: jnp.sort(x),
        (np.array([0.0, -0.0, NAN, 1.0, -1.0, 2.0], np.float32),),
        False),
    # ...with ONLY the chain's FLOAT compares rewritten (the final compare
    # stays TOTALORDER): a -NaN escapes the canonicalization and sorts first.
    "sort_key_chain_only": (
        lambda x: jnp.sort(x),
        (np.array([0.0, -0.0, -NAN, 1.0, -1.0, 2.0], np.float32),),
        True, lambda line: "FLOAT" in line),
    # The lexicographic select tree, read structurally.
    "lexsort_tree": (
        lambda a, b: lax.sort((a, b), num_keys=2),
        (np.array([0.0, -0.0, NAN, 1.0, 0.0, NAN], np.float32),
         np.array([3.0, 2.0, 1.0, 0.0, -1.0, NAN], np.float32)),
        False),
    # grad of max-pool: select_and_scatter's GE select.
    "select_and_scatter": (
        lambda x: jax.grad(lambda x: _pool(x).sum())(x),
        (_POOL_X,),
        True),
    # jvp of max-pool: select_and_gather_add, a two-operand reduce_window.
    "select_and_gather_add": (
        lambda x, t: jax.jvp(
            _pool, (x,), (t,))[1],
        (_POOL_X, np.arange(8, dtype=np.float32)),
        True),
    # A counted loop with an elementwise body: an msl_scan kernel, which
    # runs without an interpreted fallback once planned.
    "msl_scan_body": (
        _scan_with_compare,
        (np.zeros((4, 32), np.float32),
         np.where(np.arange(12 * 4 * 32).reshape(12, 4, 32) % 3 == 0, NAN,
                  np.float32(0.5)).astype(np.float32)),
        True),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_weakorder_declined(name):
    f, args, discriminates, *pick = CASES[name]
    text = _lower(f, args)
    weak_text = _to_weakorder(text, *pick)
    # The module as jax wrote it runs, and agrees with CPU: the decline below
    # is the compare type and nothing else.
    _assert_matches(run_module(text, args), _run_cpu(text, args))
    if discriminates:
        assert not _same_bits(_run_cpu(weak_text, args),
                              _run_cpu(text, args)), (
            "these inputs no longer tell WEAKORDER from the IEEE reading")
    with pytest.raises(Exception, match=_DECLINED):
        run_module(weak_text, args)


_BARE_SORT = """
module @bare_sort {
  func.func public @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.sort"(%x) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = stablehlo.compare LT, %a, %b, CMPTYPE : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) {dimension = 0 : i64, is_stable = true} : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""


def test_bare_sort_comparator():
    """A comparator that is ONE compare of the argument pair: the recognizer
    reads it as a sort by the operand's totalOrder key and lowers nothing of
    the comparator, so only its own check can decline WEAKORDER.  The two
    orders differ on these inputs: WEAKORDER ties -0 with +0 and every NaN
    with every other NaN (above +inf), totalOrder does neither."""
    x = np.array([0.0, -0.0, NAN, -NAN, 1.0, -1.0, np.inf, -np.inf],
                 np.float32)
    total = _BARE_SORT.replace("CMPTYPE", "TOTALORDER")
    weak = _BARE_SORT.replace("CMPTYPE", "WEAKORDER")
    _assert_matches(run_module(total, (x,)), _run_cpu(total, (x,)))
    assert not _same_bits(_run_cpu(weak, (x,)), _run_cpu(total, (x,)))
    with pytest.raises(Exception, match=_DECLINED):
        run_module(weak, (x,))


# Hand-written bodies jax does not emit in this form: a single-operand
# reduce and reduce_window whose body is NOT a monoid (a compare and a
# select), so the body itself is lowered as the generic fold's sub-program.
_GENERIC_REDUCE = """
module @generic_reduce {
  func.func public @main(%x: tensor<6xf32>) -> tensor<f32> {
    %init = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %0 = "stablehlo.reduce"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = stablehlo.compare GT, %a, %b, CMPTYPE : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %s = stablehlo.select %c, %a, %b : tensor<i1>, tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {dimensions = array<i64: 0>} : (tensor<6xf32>, tensor<f32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
}
"""

_GENERIC_REDUCE_WINDOW = """
module @generic_reduce_window {
  func.func public @main(%x: tensor<8xf32>) -> tensor<4xf32> {
    %init = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %0 = "stablehlo.reduce_window"(%x, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = stablehlo.compare GT, %a, %b, CMPTYPE : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %s = stablehlo.select %c, %a, %b : tensor<i1>, tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 2>} : (tensor<8xf32>, tensor<f32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# name -> (module, inputs the FLOAT control runs on, inputs that tell
# WEAKORDER from FLOAT).  The reduce controls hold no NaN: with one, a
# select-max body is not associative, and the reduction order -- the plugin's
# pairwise fold vs XLA:CPU's sequential one -- would decide the answer.
HAND_WRITTEN = {
    "generic_reduce": (
        _GENERIC_REDUCE,
        (np.array([1.0, 5.0, -0.0, 0.0, 3.0, 2.0], np.float32),),
        (np.array([1.0, NAN, -0.0, 0.0, np.inf, 2.0], np.float32),)),
    "generic_reduce_window": (
        _GENERIC_REDUCE_WINDOW,
        (np.array([1.0, 5.0, -0.0, 0.0, 3.0, 2.0, -1.0, 3.0], np.float32),),
        (np.array([1.0, NAN, -0.0, 0.0, np.inf, 2.0, NAN, 3.0], np.float32),)),
    # A counted while whose compare reads only values captured from main:
    # msl_scan hoists it out of the kernel (`TryHoist`) instead of emitting
    # it, so `LowerCompare` sees it -- inside a loop already given a kernel.
    "msl_scan_hoisted": (_HOIST, (_H0, _HOIST_W), (_H0, _HOIST_W)),
}


@pytest.mark.parametrize("name", sorted(HAND_WRITTEN))
def test_weakorder_declined_hand_written(name):
    text, ctl_args, args = HAND_WRITTEN[name]
    plain = text.replace("CMPTYPE", "FLOAT")
    weak = text.replace("CMPTYPE", "WEAKORDER")
    _assert_matches(run_module(plain, ctl_args), _run_cpu(plain, ctl_args))
    assert not _same_bits(_run_cpu(weak, args), _run_cpu(plain, args))
    with pytest.raises(Exception, match=_DECLINED):
        run_module(weak, args)
