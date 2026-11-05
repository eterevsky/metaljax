"""jnp.int1 / jnp.uint1 (ml_dtypes >= 0.6, which a fresh jax 0.12 install
pulls in), compared against jax-CPU outcome for outcome.

What CPU supports, measured on jax 0.12.0.1 + ml_dtypes 0.6.0
(~/.cache/metaljax-bench/logs/jax0120/int1/probe_ops-cpu.log):

  * host transfer, both directions, every layout, and device<->device copies;
  * NO computation on an int1/uint1 buffer: jax lowers int1 to `i1`, which is
    the predicate, so every program expects pred and XLA's argument check
    refuses an s1[n] buffer -- by BYTE SIZE, and XLA packs int1 eight to a
    byte, so a buffer of at most one element passes and is read as the bit.
    That accident is what makes jnp.zeros/ones/full(..., int1) and a 0-d
    numpy int1 argument run there (the fill value is a 0-d int1 argument),
    with a pred result -- and it makes int1(-1).astype(int32) a 1, the
    predicate's answer.  A pred-backed int1 made ON the device (an astype)
    runs everywhere, with pred semantics: jax's max/min inits for it are
    iinfo(int1)'s -1 / 0, the predicate true / false, which XLA:CPU folds in
    or drops by its own rules (tests/test_reduction.py, non-identity inits);
  * uint1 lowers to `ui1`, which the StableHLO verifier rejects for nearly
    every op, and which VHLO cannot spell at all: the few uint1 programs CPU
    compiles and runs -- identities and copies of <= 1 element or of none --
    cannot be serialized for ANY PJRT plugin, so they never reach this one.
    That is jax's limit, not the plugin's: the parity table below pins it as
    the one exception, a strict xfail until it is signed off.  (The 0.12
    builder also counted jnp.zeros/ones/full(..., uint1) as CPU successes;
    that was the jit-cache aliasing `_fresh_jit_caches` describes -- in a
    fresh process CPU refuses all three at the verifier.)

The plugin holds an int1 as its VALUE in an int8 (0 / -1) and a uint1 in a
uint8, like the int2/int4 grids (metal_dtypes.cc `wire_only`), and refuses an
s1/u1 buffer for any parameter except the CPU-compatible <= 1-element pred one
(metal_executable.cc `int1_as_pred`).
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax

needs_int1 = pytest.mark.skipif(
    not hasattr(jnp, "int1"),
    reason="needs ml_dtypes >= 0.6 (jnp.int1 / jnp.uint1)")


@pytest.fixture(scope="module", autouse=True)
def _fresh_jit_caches():
    # jax 0.12 itself (any backend, CPU included) lets int1 and bool share
    # jit-cache entries: after jnp.zeros((2, 3), jnp.int1),
    # jnp.zeros((2, 3), bool).dtype is int1; after jnp.cumsum of an int1
    # array, jnp.cumsum of a bool one returns int1 [F, T, T, T, T] instead of
    # int32 [0, 1, 2, 2, 3] -- wrong values, no error
    # (~/.cache/metaljax-bench/logs/jax0120/int1-review/poison-*.log; an
    # upstream jax bug).  So this module must neither inherit nor leave
    # behind such entries, and every case below also starts from empty
    # caches (`_outcome`): an in-process int1 measurement is only
    # order-independent that way.
    jax.clear_caches()
    yield
    jax.clear_caches()

NAMES = ("int1", "uint1")


def _dt(name):
    return np.dtype(getattr(ml_dtypes, name))


def _vals(name):
    # The type's whole range, in a pattern that is not symmetric.
    return [0, -1, -1, 0, -1] if name == "int1" else [0, 1, 1, 0, 1]


def _metal():
    return jax.devices("metal")[0]


def _cpu():
    return jax.devices("cpu")[0]


def _host_equal(got, want):
    """Same dtype, same shape, same BYTES (int1 has one canonical byte per
    value, so equal bytes is equal values and no non-canonical leftovers)."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert got.shape == want.shape, (got.shape, want.shape)
    np.testing.assert_array_equal(
        np.ascontiguousarray(got).view(np.uint8),
        np.ascontiguousarray(want).view(np.uint8))


# --------------------------------------------------------------------------
# Transfer.

@needs_int1
@pytest.mark.parametrize("name", NAMES)
def test_int1_roundtrip_every_byte(name):
    # All 256 host bytes: ml_dtypes reads a byte by its low bit, and the
    # backend hands back the canonical byte (0x00 / 0x01) -- CPU's answer.
    raw = np.arange(256, dtype=np.uint8)
    host = raw.view(_dt(name))
    got = jax.device_put(host, _metal())
    assert got.dtype == _dt(name)
    _host_equal(got, jax.device_put(host, _cpu()))
    np.testing.assert_array_equal(np.asarray(got).view(np.uint8), raw & 1)
    # ...and the VALUES are the low bit's: -1 (int1) or 1 (uint1).
    sign = -1 if name == "int1" else 1
    np.testing.assert_array_equal(np.asarray(got).astype(np.int32),
                                  (raw & 1).astype(np.int32) * sign)


def _layouts(name):
    v = np.array(_vals(name), _dt(name))
    m = np.array([_vals(name)[:3], _vals(name)[2:5]], _dt(name))
    big = np.resize(np.array(_vals(name), _dt(name)), (3, 4, 5))
    return {
        "0-d": v[1],
        "0-d zero": v[0],
        "empty": v[:0],
        "empty 2-d": np.zeros((0, 3), _dt(name)),
        "1-d": v,
        "2-d": m,
        "3-d": big,
        "strided": v[::2],
        "negative stride": v[::-1],
        "fortran": np.asfortranarray(m),
        "transposed": m.T,
        "3-d permuted": big.transpose(2, 0, 1),
        "3-d sliced": big[1:, ::-2, 1::2],
    }


@needs_int1
@pytest.mark.parametrize("name", NAMES)
def test_int1_transfer_layouts(name):
    for tag, host in _layouts(name).items():
        got = jax.device_put(host, _metal())
        assert got.dtype == _dt(name), tag
        assert got.shape == np.shape(host), tag
        _host_equal(got, jax.device_put(host, _cpu()))
        _host_equal(got, host)


@needs_int1
@pytest.mark.parametrize("name", NAMES)
def test_int1_cross_device_and_host_views(name):
    host = np.array(_vals(name), _dt(name))
    m = jax.device_put(host, _metal())
    c = jax.device_put(host, _cpu())
    _host_equal(jax.device_put(m, _cpu()), host)          # metal -> cpu
    _host_equal(jax.device_put(c, _metal()), host)        # cpu -> metal
    _host_equal(jax.device_put(m, _metal()), host)        # metal -> metal
    _host_equal(jax.device_get(m), host)
    assert m.tolist() == c.tolist() == host.tolist()
    assert repr(m) == repr(c)
    assert jax.device_put(host[1], _metal()).item() == host[1].item()
    assert (m.nbytes, m.itemsize) == (c.nbytes, c.itemsize)
    m.copy_to_host_async()
    _host_equal(m, host)


# --------------------------------------------------------------------------
# Programs: every outcome as CPU's -- the same values where CPU runs, an
# error where CPU raises one.

def _put(name, vals, dev):
    return jax.device_put(np.array(vals, _dt(name)), dev)


def _small_cases(name, one):
    """Programs handed (or making) at most ONE int1 element -- the ones
    CPU's byte-size check lets through, read as the predicate -- run once
    for each of the type's two values (`one`)."""
    dt = getattr(jnp, name, None)
    d1 = lambda dev: _put(name, [one], dev)      # 1 element
    d11 = lambda dev: _put(name, [[one]], dev)   # [1, 1]
    s = lambda dev: _put(name, one, dev)         # 0-d
    h1 = lambda: np.array([one], _dt(name))      # host [1]
    jit = jax.jit
    return {
        "identity n=1": lambda dev: jit(lambda a: a)(d1(dev)),
        "identity 0-d": lambda dev: jit(lambda a: a)(s(dev)),
        "identity [1,1]": lambda dev: jit(lambda a: a)(d11(dev)),
        "astype int32 0-d": lambda dev: s(dev).astype(jnp.int32),
        "astype int32 [1,1]": lambda dev: d11(dev).astype(jnp.int32),
        "astype f32 n=1": lambda dev: d1(dev).astype(jnp.float32),
        "astype bool 0-d": lambda dev: s(dev).astype(jnp.bool_),
        "add 0-d": lambda dev: s(dev) + s(dev),
        "mul n=1": lambda dev: d1(dev) * d1(dev),
        "and 0-d": lambda dev: s(dev) & s(dev),
        "not 0-d": lambda dev: ~s(dev),
        "eq n=1": lambda dev: d1(dev) == d1(dev),
        "copy 0-d": lambda dev: s(dev).copy(),
        "donated identity 0-d":
            lambda dev: jit(lambda a: a, donate_argnums=0)(s(dev)),
        "full": lambda dev: jnp.full(4, one, dt),
        "numpy 0-d arg": lambda dev: jit(lambda a: a)(np.array(one, dt)),
        "numpy 0-d arg astype":
            lambda dev: jit(lambda a: a.astype(jnp.int32))(np.array(one, dt)),
        "broadcast numpy 0-d": lambda dev: jit(
            lambda a: lax.broadcast(a, (3,)))(np.array(one, dt)),
        # Reductions: jax's max/min inits for an int1 are its iinfo bounds,
        # the predicate true/false -- NOT the identities of pred max/min --
        # and XLA:CPU drops an init where the reduce keeps every element.
        "jnp.max n=1": lambda dev: jnp.max(d1(dev)),
        "jnp.min n=1": lambda dev: jnp.min(d1(dev)),
        "jnp.max numpy n=1": lambda dev: jit(jnp.max)(h1()),
        "jnp.min numpy n=1": lambda dev: jit(jnp.min)(h1()),
        "jnp.max [1,1] axis 0": lambda dev: jnp.max(d11(dev), axis=0),
        "jnp.min [1,1] axis 1": lambda dev: jnp.min(d11(dev), axis=1),
        "jnp.max [1,1] keepdims":
            lambda dev: jnp.max(d11(dev), axis=0, keepdims=True),
        "jnp.argmax n=1": lambda dev: jnp.argmax(d1(dev)),
        "jnp.argmin [1,1] axis 0": lambda dev: jnp.argmin(d11(dev), axis=0),
        "jnp.any n=1": lambda dev: jnp.any(d1(dev)),
        "jnp.all [1,1]": lambda dev: jnp.all(d11(dev)),
        "jnp.sort n=1": lambda dev: jnp.sort(d1(dev)),
        "jnp.argsort n=1": lambda dev: jnp.argsort(d1(dev)),
        "lax.cummax n=1": lambda dev: lax.cummax(d1(dev)),
        "lax.cummin numpy n=1": lambda dev: jit(lax.cummin)(h1()),
    }


def _big_cases(name):
    """Programs handed two or more int1 elements (refused, as on CPU), none,
    or making their int1 values themselves (a pred buffer behind an int1
    aval -- the lowering's `i1` -- whatever CPU makes of it)."""
    dt = getattr(jnp, name, None)
    v = _vals(name)
    one = v[1]
    d = lambda dev: _put(name, v, dev)           # 5 elements
    d0 = lambda dev: _put(name, [], dev)         # 0 elements
    d03 = lambda dev: jax.device_put(np.zeros((0, 3), _dt(name)), dev)
    jit = jax.jit
    # A pred-backed int1 made on the device, in a pattern whose scans tell
    # an ignored init from a folded one.
    made = lambda: jnp.array([1, 0, 1, 1, 0], jnp.int32).astype(dt)
    made0 = lambda: jnp.array([0, 1, 0, 0, 1], jnp.int32).astype(dt)
    # ...and at length 40: XLA:CPU tiles a cumulative window past 16
    # elements (ReduceWindowRewriter), folding the init in once per level.
    made40 = lambda: (jnp.arange(40) % 7 == 5).astype(dt)
    made40n = lambda: (jnp.arange(40) % 7 != 5).astype(dt)
    return {
        "identity n=5": lambda dev: jit(lambda a: a)(d(dev)),
        "identity n=0": lambda dev: jit(lambda a: a)(d0(dev)),
        "identity [0,3]": lambda dev: jit(lambda a: a)(d03(dev)),
        "astype int32 n=5": lambda dev: d(dev).astype(jnp.int32),
        "astype int32 [0,3]": lambda dev: d03(dev).astype(jnp.int32),
        "add n=5": lambda dev: d(dev) + d(dev),
        "neg": lambda dev: -d(dev),
        "xor n=5": lambda dev: d(dev) ^ d(dev),
        "not n=5": lambda dev: ~d(dev),
        "max n=5": lambda dev: jnp.maximum(d(dev), d(dev)),
        "lt n=5": lambda dev: d(dev) < d(dev),
        "sum": lambda dev: d(dev).sum(),
        "jnp.max n=5": lambda dev: jnp.max(d(dev)),
        "index": lambda dev: d(dev)[1],
        "slice": lambda dev: d(dev)[1:3],
        "concat": lambda dev: jnp.concatenate([d(dev), d(dev)]),
        "where n=5": lambda dev: jnp.where(d(dev) != 0, d(dev), d(dev)),
        "copy n=5": lambda dev: d(dev).copy(),
        "jnp.asarray(host)": lambda dev: jnp.asarray(np.array(v, _dt(name))),
        "jnp.array(list)": lambda dev: jnp.array(v, dtype=dt),
        "donated identity n=5":
            lambda dev: jit(lambda a: a, donate_argnums=0)(d(dev)),
        "bitcast": lambda dev: lax.bitcast_convert_type(d(dev), jnp.bool_),
        "arange": lambda dev: jnp.arange(2, dtype=dt),
        "zeros": lambda dev: jnp.zeros((2, 3), dt),
        "ones": lambda dev: jnp.ones(3, dt),
        "zeros_like n=5": lambda dev: jnp.zeros_like(d(dev)),
        "numpy n=2 arg": lambda dev: jit(lambda a: a)(np.array([0, one], dt)),
        "i32 -> astype": lambda dev: jnp.array([0, 1, 2, 3, -1, -2],
                                               jnp.int32).astype(dt),
        "f32 -> astype": lambda dev: jnp.array([0., 1., -1., .5, 2.],
                                               jnp.float32).astype(dt),
        "bool -> astype": lambda dev: jnp.array([True, False]).astype(dt),
        "jit constant out": lambda dev: jit(lambda: jnp.array(v, dt))(),
        # The pred-backed values through jax's cumulative ops: lax.cumsum is
        # an `add` scan on the predicate (XLA's PRED add is `or`, and the
        # result stays a pred), cummax / cummin fold jax's int1 inits (true
        # / false: not identities), cumprod is an `and` scan.
        "made lax.cumsum": lambda dev: jit(lambda: lax.cumsum(made()))(),
        "made lax.cumsum reverse":
            lambda dev: jit(lambda: lax.cumsum(made(), reverse=True))(),
        "made lax.cummax": lambda dev: jit(lambda: lax.cummax(made0()))(),
        "made lax.cummax reverse":
            lambda dev: jit(lambda: lax.cummax(made(), reverse=True))(),
        "made lax.cummin": lambda dev: jit(lambda: lax.cummin(made()))(),
        "made lax.cumprod": lambda dev: jit(lambda: lax.cumprod(made()))(),
        "made lax.cumsum n=40":
            lambda dev: jit(lambda: lax.cumsum(made40()))(),
        "made lax.cumsum reverse n=40":
            lambda dev: jit(lambda: lax.cumsum(made40(), reverse=True))(),
        "made lax.cummax n=40":
            lambda dev: jit(lambda: lax.cummax(made40()))(),
        "made lax.cummin n=40":
            lambda dev: jit(lambda: lax.cummin(made40n()))(),
        "made lax.cummin reverse n=40":
            lambda dev: jit(lambda: lax.cummin(made40n(), reverse=True))(),
        "made jnp.max [1,5] axis 0":
            lambda dev: jit(lambda: jnp.max(made()[None], axis=0))(),
        "made jnp.min": lambda dev: jit(lambda: jnp.min(made()))(),
    }


def _case_table(name):
    table = dict(_big_cases(name))
    for one in (_vals(name)[1], 0):
        for tag, fn in _small_cases(name, one).items():
            table[f"{tag} v={one}"] = fn
    return table


# uint1: the programs that pass the StableHLO verifier (identities, in
# effect) are the ones VHLO -- and so every PJRT plugin -- cannot carry: jax
# raises while serializing and the module never reaches the plugin.  CPU,
# which compiles them in-process, RUNS the ones below (a pred result, as for
# int1): THE uint1 EXCEPTION, pending Oleg's sign-off (Q14) -- pinned as a
# strict xfail, so it is listed rather than passed.  Measured on jax
# 0.12.0.1 + ml_dtypes 0.6.0 from empty jit caches,
# ~/.cache/metaljax-bench/logs/jax0120/int1/fixround/table-*.log.
_VHLO_UINT1_CPU_RUNS = {
    "identity n=0", "identity [0,3]",
} | {f"{tag} v={v}" for v in (0, 1)
     for tag in ("identity n=1", "identity 0-d", "identity [1,1]",
                 "copy 0-d", "donated identity 0-d", "numpy 0-d arg")}
# ...and the ones both backends refuse but differently: CPU with its own
# argument check (E0102 RuntimeProgramInputMismatch, six of them) or at
# jax's StableHLO verifier (the broadcast_in_dim of a ui1 fill: zeros, ones,
# full, zeros_like), Metal in jax's serializer.
_VHLO_UINT1_BOTH_FAIL = {
    "identity n=5", "copy n=5", "donated identity n=5", "jnp.asarray(host)",
    "jnp.array(list)", "numpy n=2 arg", "zeros", "ones", "zeros_like n=5",
    "full v=0", "full v=1",
}


def _outcome(fn, dev):
    jax.clear_caches()     # see `_fresh_jit_caches`
    try:
        with jax.default_device(dev):
            out = fn(dev)
        return ("ok", [np.asarray(x) for x in jax.tree.leaves(out)],
                [x.dtype for x in jax.tree.leaves(out)])
    except Exception as e:     # noqa: BLE001 -- the outcome IS the test
        msg = " ".join(str(e).split())
        code = msg.split(":")[0] if type(e).__name__ == "JaxRuntimeError" \
            else ""
        return ("error", type(e).__name__, code, msg)


_PROGRAM_IDS = [(name, tag) for name in NAMES for tag in _case_table(name)]


def _program_param(name, tag):
    marks = [needs_int1]
    if name == "uint1" and tag in _VHLO_UINT1_CPU_RUNS:
        marks.append(pytest.mark.xfail(
            strict=True,
            reason="uint1 exception (decision for Oleg, Q14): CPU runs it; "
                   "VHLO cannot spell ui1, so jax cannot hand it to any "
                   "PJRT plugin"))
    return pytest.param(name, tag, marks=marks, id=f"{name}-{tag}")


@pytest.mark.parametrize("name,tag", [_program_param(n, t)
                                      for n, t in _PROGRAM_IDS])
def test_int1_program_matches_cpu(name, tag):
    fn = _case_table(name)[tag]
    cpu = _outcome(fn, _cpu())
    metal = _outcome(fn, _metal())
    if name == "uint1" and tag in _VHLO_UINT1_BOTH_FAIL:
        # Both refuse; Metal's refusal is jax's serializer.
        assert cpu[0] == "error", cpu
        assert metal[0] == "error" and \
            "Failed to serialize StableHLO" in metal[3], metal
        return
    assert cpu[0] == metal[0], (cpu, metal)
    if cpu[0] == "error":
        assert cpu[1:3] == metal[1:3], (cpu, metal)   # exception and status
        return
    assert len(cpu[1]) == len(metal[1]), (cpu, metal)
    for (c, m, cav, mav) in zip(cpu[1], metal[1], cpu[2], metal[2]):
        assert cav == mav, (cav, mav)
        _host_equal(m, c)


# --------------------------------------------------------------------------
# The raw PJRT boundary: what jax cannot hand over, a client can.

_PRED1 = """
module @m {
  func.func public @main(%a: tensor<1xi1>) -> tensor<1xi32> {
    %0 = stablehlo.convert %a : (tensor<1xi1>) -> tensor<1xi32>
    return %0 : tensor<1xi32>
  }
}
"""

_PRED5 = """
module @m {
  func.func public @main(%a: tensor<5xi1>) -> tensor<5xi32> {
    %0 = stablehlo.convert %a : (tensor<5xi1>) -> tensor<5xi32>
    return %0 : tensor<5xi32>
  }
}
"""

_I8 = """
module @m {
  func.func public @main(%a: tensor<2xi8>) -> tensor<2xi8> {
    %0 = stablehlo.add %a, %a : tensor<2xi8>
    return %0 : tensor<2xi8>
  }
}
"""


def _raw(text, host, dev):
    from jax._src.lib import xla_client as xc

    exe = dev.client.compile_and_load(text, [dev], xc.CompileOptions())
    return np.asarray(exe.execute([jax.device_put(host, dev)])[0])


@needs_int1
@pytest.mark.parametrize("name", NAMES)
def test_int1_refusals_name_the_buffer(name):
    # >= 2 elements into a pred parameter -- what every int1 program jax
    # builds receives: INVALID_ARGUMENT naming both sides, as on CPU, and
    # never a silent read of the int8 storage as a predicate.  (A uint1 one
    # cannot even be compiled through jax, hence the raw module.)
    host = np.array(_vals(name), _dt(name))
    with pytest.raises(Exception, match=r"INVALID_ARGUMENT"):
        _raw(_PRED5, host, _cpu())
    with pytest.raises(Exception, match=r"INVALID_ARGUMENT.*argument 0 is "
                       + ("s1" if name == "int1" else "u1")
                       + r"\[5\].*expects pred\[5\]"):
        _raw(_PRED5, host, _metal())


@needs_int1
@pytest.mark.parametrize("name", NAMES)
def test_int1_raw_pred_parameter(name):
    # One element into pred[1]: the bit, as on CPU (an int1 -1 is TRUE, so
    # the convert gives 1 -- the predicate's answer, not the int's).
    for v in (0, _vals(name)[1]):
        host = np.array([v], _dt(name))
        np.testing.assert_array_equal(_raw(_PRED1, host, _metal()),
                                      _raw(_PRED1, host, _cpu()))


@pytest.mark.parametrize("host", [
    np.array([0, -1], ml_dtypes.int1) if hasattr(ml_dtypes, "int1") else None,
    np.array([1, -2], ml_dtypes.int2),
    np.array([7, -8], ml_dtypes.int4),
], ids=["int1", "int2", "int4"])
def test_subbyte_buffer_refused_by_wider_parameter(host):
    # The storage is an int8 for all three, so only the ELEMENT TYPE tells an
    # s1/s2/s4[2] buffer from the s8[2] the program wants: refused, as XLA
    # refuses it (different byte sizes on CPU), never added as int8s.
    if host is None:
        pytest.skip("needs ml_dtypes >= 0.6")
    with pytest.raises(Exception, match=r"INVALID_ARGUMENT"):
        _raw(_I8, host, _cpu())
    with pytest.raises(Exception, match=r"INVALID_ARGUMENT.*argument 0 is "
                       r"s\d\[2\].*expects s8\[2\]"):
        _raw(_I8, host, _metal())


_I8_1 = _I8.replace("2xi8", "1xi8")


@pytest.mark.parametrize("host", [
    np.array([-1], ml_dtypes.int1) if hasattr(ml_dtypes, "int1") else None,
    np.array([1], ml_dtypes.int2),
    np.array([7], ml_dtypes.int4),
], ids=["int1", "int2", "int4"])
def test_subbyte_one_element_divergence(host):
    # A deliberate divergence, pinned: one s1/s2/s4 element is exactly one
    # byte, the size of the s8[1] parameter, so XLA:CPU's byte-size check
    # RUNS it (adding the packed byte to itself); this plugin checks the
    # element type and refuses.  Raw PJRT only -- jax checks avals first.
    if host is None:
        pytest.skip("needs ml_dtypes >= 0.6")
    assert _raw(_I8_1, host, _cpu()).shape == (1,)
    with pytest.raises(Exception, match=r"INVALID_ARGUMENT.*argument 0 is "
                       r"s\d\[1\].*expects s8\[1\]"):
        _raw(_I8_1, host, _metal())
