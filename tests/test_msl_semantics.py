"""msl_scan's generated kernels answer what XLA:CPU answers, dtype by dtype.

msl_scan spells every elementwise op of a counted-loop body into one
generated Metal kernel (plugin-native/metal/metal_msl.cc, metal_msl_emit.cc).
Until 0.12.0 it spelled them from dtype-blind tables: an integer xor came out
as `!=`, and/or/not as their LOGICAL twins (a u32 xor-carry scan answered 1
in every lane), float max/min as Metal's NaN-dropping fmax/fmin (relu(NaN)
was 0), sign(NaN) as 0, log1p as log(1 + x) (0 below 2^-24), expm1 as NaN
for x past ~88.7, a concatenation as a float ADD (-0, subnormals and NaN
payloads lost), NaN constants as the canonical NaN, a bf16 in-lane dot
summed in bf16, i32/i64 arithmetic as C's signed (undefined-on-overflow)
operators the shader compiler folded compares through, INT64_MIN as a
literal Metal read as 0, a -0.0 pad as +0, a bf16 weight-gradient
accumulator summed in f32 over all steps (9 % off XLA:CPU over 256 steps),
a 16-bit float register reduce folded sequentially past 32 elements where
XLA:CPU tree-reduces, and a float -> i64 convert that wrapped.  Review round 2
added the tree for the exact bf16 bias accumulator too (one sequential fold
over a batch above 32 was up to 9 ULP off).  Review round 3: integer x / 0
and INT_MIN / -1 as XLA:CPU answers them, on both paths (Metal's own `/`
answered -sign(x) for x / 0, and a divisor the shader compiler could prove
zero was UB); and three emitters that read a value at the wrong lane
because a VIEW's metadata was ignored -- a scalar-mode state read through a
slice or transpose of itself (`a + a[0]` answered 2a), the coop dot CSE
keyed without the weight's strides (`h @ W` and `h @ W.T` shared one
value), and a register reduce transposed or broadcast across lane dims.
Review round 4, the same class node by node: a dot's RESULT transposed or
broadcast between lane dims (the coop emitter computed `h @ W` for
`(h @ W).T`; `CheckDotView`), coop lane spaces with interior unit dims (a
stacked `hn[:, None, :]` put the state and the write on different lanes),
the vector iota's axis under interior unit dims, a batched dot's weight
index likewise, a weight source also read per step (the weight-layout copy
served the read), and a broadcast static-index update stack (its parts kept
their shape; one form crashed the planner -- group `stackunit`, alone, so a
crash takes no other case with it).  Review round 5: counter-indexed rows
(a while_loop's dynamic_slice / dynamic_update_slice with
`allow_negative_indices=False` is affine in the counter, and the kernels
addressed it unclamped: past the end, negative, reversed, strided, constant
and partially covering indices read and wrote other rows or left rows
uninitialized -- groups `bounds`, `stackclamp`), a dynamic_slice of a VIEW
of its buffer (`bview`), integer accumulators (retired at launch on round
4's binary -- the run-time-failure assertion; an integer cross-lane DOT
accumulator on every binary -- `intacc`) and f16 / bf16 accumulators over
several reduced dims of a stacked input (`acc16`).  Review round 6: a
window over an update stack that is not one written row (read from the
stack's init -- jax's own nested scan read back by dynamic_slice_in_dim:
`stackwin`), an accumulator over a counter-indexed read of a carry the loop
mutates (summed at the carry's init rows: `accmut`), prefix views that
keep the kernel (`bview-ok-*`) and unsigned static starts (`uclamp`).
notes/msl-dtype-semantics.md has the audit.

Each case here is a loop body in a harness that msl_cases.py documents, run
on the metal device in a CHILD process under METALJAX_DEBUG=1, whose
narration proves the body took the kernel in the mode the case names (or,
for a declined pair, that it did NOT), and again under METALJAX_MSL=0 (the
compiled-graph path).  The oracle, element by element, bit for bit:

* equal to XLA:CPU, or
* within the case's ULP budget (only for ops neither side rounds correctly:
  log1p, expm1 -- their edges are among the special values, exact), or
* one of the accepted differences, where the kernel must equal the
  METALJAX_MSL=0 path BIT FOR BIT -- at EVERY element of the class, also
  where the interpreted path alone leaves XLA:CPU (the kernel may follow it
  there, not go beyond it; a case whose kernel does go beyond it declares
  the class in `beyond`, the decision named beside it in msl_cases.py),
  and the failure message names the item (`PENDING`):
    - a subnormal XLA:CPU keeps and Metal flushes to its signed zero (the
      known FTZ difference, CLAUDE.md; a bf16 select moves through float;
      checked one way only -- where the kernel flushes),
    - the sign/payload of a NaN that arithmetic, a conversion or a float
      select produced (docs/coverage.md known differences: the GPU
      canonicalizes),
    - which zero max/min/clamp return on a -0/+0 tie (MLX's Maximum answers
      its second operand; a fork fix is pending Oleg's decision) -- only at
      elements whose operands ARE zeros of opposite sign (each such case
      carries a tie-mask program, run on CPU).

Integer division by zero is no longer one of them (it was the third until
0.12.0's review round 3): both paths answer what XLA:CPU does, and the cases
fixed on BOTH paths (`m0exact`: integer divide, sign) hold METALJAX_MSL=0 to
XLA:CPU too.

Cases that already passed on the pre-fix binary are CONTROLS (the
`control-` ids: the kernel, and for an `m0exact` case the interpreted path,
were right there); every other case fails on the pre-fix binary.
"""

import functools
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import jax

import msl_cases as C

HERE = os.path.dirname(os.path.abspath(__file__))

# Passed on the pre-fix binary (main cf79b7a, frozen-j012-merge10-196b3119):
# the kernel (and an m0exact case's interpreted path) was right already.
# Everything else here failed there -- a kernel that never BUILT on it
# (integer clip/sign, f16 relu: the executor retired it and reran the
# program) included, since a fallback's right answer is not the kernel's.
CONTROLS = frozenset(C.CONTROLS)


def _group(name):
    return name.split("-", 1)[0]


GROUPS = sorted({_group(n) for n in C.CASES})


@functools.lru_cache(maxsize=None)
def _child(group, msl):
    """Run one group of cases on metal in a fresh process; returns
    {case: (result record, narration text)}."""
    names = [n for n in C.CASES if _group(n) == group]
    env = dict(os.environ, METALJAX_DEBUG="1")
    env.pop("JAX_PLATFORMS", None)
    if not msl:
        env["METALJAX_MSL"] = "0"
    r = subprocess.run([sys.executable, os.path.join(HERE, "msl_cases.py"),
                        *names], env=env, capture_output=True, text=True,
                       timeout=1800, cwd=HERE)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    out = {}
    # stdout: the plugin's debug_print lines (a kernel that fails to build
    # says so there) precede the @@RESULT line of their case.
    pending = []
    for line in r.stdout.splitlines():
        if line.startswith("@@RESULT "):
            rec = json.loads(line[9:])
            out[rec["case"]] = [rec, "\n".join(pending)]
            pending = []
        else:
            pending.append(line)
    cur = None
    for line in r.stderr.splitlines():
        if line.startswith("@@CASE "):
            cur = line[7:].strip()
            buf = []
        elif line.startswith("@@END "):
            if cur in out:
                out[cur][1] += "\n" + "\n".join(buf)
            cur = None
        elif cur is not None:
            buf.append(line)
    return out


@functools.lru_cache(maxsize=None)
def _cpu(name):
    return C.tree_bits(C.run(name, jax.devices("cpu")[0], ref=True))


def _uint(a):
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[
        a.dtype.itemsize])


def _ordered(a):
    u = _uint(a).astype(np.int64)
    sign = 1 << (8 * a.dtype.itemsize - 1)
    return np.where(u & sign, -(u & (sign - 1)), u)


# The two accepted classes and the item each stands for.  Inside a class the
# kernel must equal METALJAX_MSL=0 bit for bit, WHATEVER XLA:CPU says: it may
# follow the interpreted path there, not go beyond it.  A case that does go
# beyond it (the kernel equals XLA:CPU where the interpreted path does not)
# declares that with `beyond`, naming why.  (Integer x / 0 was a third class
# until review round 3; both paths answer XLA:CPU's -1 / all-ones now.)
PENDING = {
    "nan": "exception 1, a computed NaN's sign/payload (docs/coverage.md "
           "known differences: the GPU canonicalizes)",
    "tie": "exception 2, the zero max/min/clamp return on a -0/+0 tie "
           "(MLX's Maximum answers its second operand; fork fix pending "
           "Oleg's decision)",
}


def _check_leaf(name, k, got, cpu, m0, allow, ulp, noise, tie=None,
                beyond=()):
    if got.shape != cpu.shape or got.dtype != cpu.dtype:
        pytest.fail(f"{name} out[{k}]: {got.dtype}{got.shape} vs CPU "
                    f"{cpu.dtype}{cpu.shape}")
    isfloat = got.dtype.kind == "f" or got.dtype == C.BF16
    if noise or ulp < 0:
        # Float matvec rounding (a harness carry) or an AD loss/gradient:
        # NaN / inf placement exact, finite values to a float tolerance.
        g, c = got.astype(np.float32), cpu.astype(np.float32)
        np.testing.assert_array_equal(np.isnan(g), np.isnan(c),
                                      err_msg=f"{name} out[{k}] NaN mask")
        np.testing.assert_array_equal(np.isposinf(g), np.isposinf(c))
        np.testing.assert_array_equal(np.isneginf(g), np.isneginf(c))
        fin = np.isfinite(c)
        np.testing.assert_allclose(g[fin], c[fin], rtol=2e-4 if ulp < 0 else 3e-5,
                                   atol=1e-5, err_msg=f"{name} out[{k}]")
        return
    gb, cb, mb = _uint(got), _uint(cpu), _uint(m0)
    # every element where the kernel OR the interpreted path leaves XLA:CPU
    idx = np.flatnonzero((gb != cb) | (mb != cb))
    bad = []
    for i in idx:
        g, c, m = got.flat[i], cpu.flat[i], m0.flat[i]
        same_as_m0 = gb.flat[i] == mb.flat[i]
        same_as_cpu = gb.flat[i] == cb.flat[i]
        cls = None
        if isfloat:
            gf, cf, mf = float(g), float(c), float(m)
            if np.isnan(gf) and np.isnan(cf) and np.isnan(mf):
                cls = "nan"
            elif (gf == 0.0 and cf == 0.0 and mf == 0.0 and "tie" in allow
                  and tie is not None and bool(tie.flat[i])):
                cls = "tie"
        if cls is not None:
            if same_as_m0 or (same_as_cpu and cls in beyond):
                continue
            bad.append((i, f"{PENDING[cls]}: kernel must equal "
                           "METALJAX_MSL=0", g, c, m))
            continue
        if same_as_cpu:
            continue           # the interpreted path's own difference
        if isfloat:
            if (gf == 0.0 and cf != 0.0 and abs(cf) < float(np.finfo(
                    np.float32).tiny) and np.signbit(gf) == np.signbit(cf)
                    and same_as_m0):
                continue       # subnormal flushed (the FTZ class, as decided)
            if gf == 0.0 and cf == 0.0:
                bad.append((i, "sign of zero", g, c, m))
                continue
            if (ulp and np.isfinite(gf) and np.isfinite(cf) and
                    abs(int(_ordered(got.flat[i:i + 1])[0]) -
                        int(_ordered(cpu.flat[i:i + 1])[0])) <= ulp):
                continue
        bad.append((i, "value", g, c, m))
    if bad:
        lines = [f"[{i}] {why}: kernel={g!r} cpu={c!r} msl0={m!r}"
                 for i, why, g, c, m in bad[:8]]
        pytest.fail(f"{name} out[{k}]: {len(bad)} of {got.size} elements "
                    f"wrong\n  " + "\n  ".join(lines))


def _check_m0(name, k, m0, cpu):
    """`m0exact` cases: the interpreted path (METALJAX_MSL=0) equals XLA:CPU
    bit for bit too, NaN against NaN excepted (docs/coverage.md's
    canonicalizing GPU)."""
    mb, cb = _uint(m0), _uint(cpu)
    idx = np.flatnonzero(mb != cb)
    if m0.dtype.kind == "f" or m0.dtype == C.BF16:
        f32 = lambda a: a.astype(np.float32)  # noqa: E731
        idx = [i for i in idx if not (np.isnan(f32(m0.flat[i:i + 1]))[0] and
                                      np.isnan(f32(cpu.flat[i:i + 1]))[0])]
    if len(idx):
        lines = [f"[{i}] msl0={m0.flat[i]!r} cpu={cpu.flat[i]!r}"
                 for i in idx[:8]]
        pytest.fail(f"{name} out[{k}] (METALJAX_MSL=0): {len(idx)} of "
                    f"{m0.size} elements off XLA:CPU\n  " + "\n  ".join(lines))


@functools.lru_cache(maxsize=None)
def _ties(name):
    """The case's tie masks per output leaf (None: the leaf admits no tie),
    from its tie-mask program run on CPU."""
    make = C.CASES[name]["tie"]
    if make is None:
        return None
    fn, args, _ = make()
    dev = jax.devices("cpu")[0]
    with jax.default_device(dev):
        out = jax.jit(fn)(*[jax.device_put(a, dev) for a in args])
    return [np.asarray(x) if np.asarray(x).dtype == np.bool_ else None
            for x in jax.tree_util.tree_leaves(out)]


def _ids():
    return [pytest.param(n, id=("control-" if n in CONTROLS else "") + n)
            for n in C.CASES]


@pytest.mark.parametrize("name", _ids())
def test_msl_semantics(name):
    spec = C.CASES[name]
    rec, narr = _child(_group(name), True)[name]
    assert "err" not in rec, rec["err"]
    mode = spec["mode"]
    plans = re.findall(r"msl_scan: compiled plan .*?mode=(\w+)", narr)
    if isinstance(mode, str) and mode.startswith("decline:"):
        assert not plans, (name, plans, narr[-2000:])
        assert re.search(r"msl_scan: not eligible \(.*" + re.escape(mode[8:]),
                         narr), narr[-2000:]
    else:
        want = mode if isinstance(mode, list) else [mode]
        assert plans == want, (name, plans, narr[-3000:])
        # A kernel that does not BUILD is retired at its first launch and the
        # loop reruns on the compiled-graph path: right answers, wrong reason.
        assert "failed to build" not in narr, narr[-3000:]
        # ...nor one that failed at RUN time (MslPlan::run threw -- a fold
        # kernel, a reshape): the executor retires it and reruns the loop
        assert not re.search(r"msl_scan kernel[^\n]*failed", narr), narr[-3000:]
    m0rec, _ = _child(_group(name), False)[name]
    cpu = _cpu(name)
    got = rec["outs"]
    m0 = m0rec["outs"]
    assert len(got) == len(cpu) == len(m0)
    _, _, noise = spec["make"]()
    ties = _ties(name)
    for k, (g, c, m) in enumerate(zip(got, cpu, m0)):
        tie = ties[k] if ties is not None and k < len(ties) else None
        _check_leaf(name, k, C.from_bits(g), C.from_bits(c), C.from_bits(m),
                    spec["allow"], spec["ulp"], k in noise, tie,
                    spec["beyond"])
        if spec["m0exact"] and k not in noise:
            _check_m0(name, k, C.from_bits(m), C.from_bits(c))


_X64_CHILD = r"""
import json, sys
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
from jax import lax
dev = jax.devices(sys.argv[1])[0]
I64 = np.array([0, 1, -1, 7, -7, 2**63 - 1, -2**63, 2**32, -(2**40) - 3,
                0x0123456789ABCDEF, -2**63 + 1, 3037000500], np.int64)
U64 = np.array([0, 1, 7, 2**63, 2**64 - 1, 2**32 - 1, 0xDEADBEEFCAFEF00D],
               np.uint64)
MIN, MAX, UMAX = np.int64(-2**63), np.int64(2**63 - 1), np.uint64(2**64 - 1)
out = {}


def scan1(name, f, *cols):
    A = [np.stack([c] * 3) for c in cols]
    def g(c0, *xs):
        return lax.scan(lambda c, x: (c + 1, f(*x)), c0, xs)
    z = np.zeros(cols[0].shape, np.int64)
    r = jax.jit(g)(*[jax.device_put(a, dev) for a in [z] + A])
    out[name] = [np.asarray(x).tolist() for x in r]


for nm, v in (("i64", I64), ("u64", U64)):
    a, b = np.repeat(v, len(v)), np.tile(v, len(v))
    for op in ("bitwise_xor", "bitwise_and", "bitwise_or", "max", "min"):
        scan1(f"{op}-{nm}", getattr(lax, op), a, b)
    def h(c0, A):
        return lax.scan(lambda c, x: (~(c ^ x), c), c0, A)
    r = jax.jit(h)(jax.device_put(a, dev), jax.device_put(np.stack([a] * 3), dev))
    out[f"not-xor-fold-{nm}"] = [np.asarray(x).tolist() for x in r]
# signed overflow wraps (the kernel spells i64 arithmetic through ulong)
scan1("neg-gt0-i64", lambda x: (-x) > 0, I64)
scan1("add1-gt-i64", lambda x: (x + 1) > x, I64)
scan1("sq-ge0-i64", lambda x: (x * x) >= 0, I64)
scan1("mul-val-i64", lambda x: x * np.int64(6364136223846793005), I64)
# 64-bit edge constants (INT64_MIN has no decimal literal)
p = np.arange(len(I64)) % 2 == 0
for nm, f in (("add-min", lambda x: x + MIN), ("sub-min", lambda x: x - MIN),
              ("lt-min1", lambda x: x < MIN + 1), ("gt-min", lambda x: x > MIN),
              ("eq-min", lambda x: x == MIN), ("xor-min", lambda x: x ^ MIN),
              ("mul-min", lambda x: x * MIN), ("max-min", lambda x: jnp.maximum(x, MIN)),
              ("add-max", lambda x: x + MAX), ("min-max", lambda x: jnp.minimum(x, MAX))):
    scan1(f"{nm}-i64", f, I64)
scan1("select-min-i64", lambda q, x: jnp.where(q, x, MIN), p, I64)
for nm, f in (("add-umax", lambda x: x + UMAX), ("xor-umax", lambda x: x ^ UMAX),
              ("lt-umax", lambda x: x < UMAX), ("gt-half", lambda x: x > np.uint64(2**63))):
    scan1(f"{nm}-u64", f, U64)
# integer divide: INT64_MIN over every divisor but zero
da = np.repeat(I64, len(I64)); db = np.tile(I64, len(I64))
nz = db != 0
scan1("div-i64", lax.div, da[nz], db[nz])
# ...and over EVERY divisor: x / 0 (XLA:CPU -1, all-ones unsigned) and
# INT64_MIN / -1, in a kernel and in plain jit; the remainder and jnp's //
# and % (a remainder declines in a kernel) in plain jit
ua, ub = np.repeat(U64, len(U64)), np.tile(U64, len(U64))
scan1("div-all-i64", lax.div, da, db)
scan1("div-all-u64", lax.div, ua, ub)
for nm, f in (("div", lax.div), ("rem", lax.rem),
              ("floordiv", lambda x, y: x // y), ("mod", lambda x, y: x % y)):
    for tn, (x, y) in (("i64", (da, db)), ("u64", (ua, ub))):
        r = jax.jit(f)(jax.device_put(x, dev), jax.device_put(y, dev))
        out[f"plain-{nm}-all-{tn}"] = [np.asarray(r).tolist()]
# a 64-bit counter wraps at 64 bits
def ctr(acc):
    def body(i, acc):
        return acc * 3 + (((i * np.int64(4611686018427387903)) > 0).astype(jnp.int64)
                          + (i + np.int64(2**63 - 4)))
    return lax.fori_loop(np.int64(0), np.int64(8), body, acc)
r = jax.jit(ctr)(jax.device_put(np.zeros((4,), np.int64), dev))
out["counter-i64"] = [np.asarray(r).tolist()]
# float -> i64 saturates (NaN -> 0); Metal's own conversion wraps past 2^63.
# In a kernel, and in plain jit (the interpreted convert, prefix "plain-").
FV = np.array([0., -0., 1.5, -1.5, 1e20, -1e20, 9.3e18, -9.3e18, 2.**63,
               -2.**63, np.inf, -np.inf, np.nan, 1.8e19, 4e9, -4e9,
               9.2233715e18, -9.2233715e18], np.float32)
for fn, fv in (("f32", FV), ("bf16", FV.astype(jnp.bfloat16)),
               ("f16", FV.astype(np.float16))):
    for to in ("int64", "uint64"):
        f = lambda x, to=to: x.astype(getattr(jnp, to))
        scan1(f"cvt-{fn}-{to}", f, fv)
        r = jax.jit(f)(jax.device_put(fv, dev))
        out[f"plain-cvt-{fn}-{to}"] = [np.asarray(r).tolist()]
print("@@X64 " + json.dumps(out), flush=True)
"""


def _x64(backend):
    env = dict(os.environ, METALJAX_DEBUG="1")
    env.pop("JAX_PLATFORMS", None)
    r = subprocess.run([sys.executable, "-c", _X64_CHILD, backend], env=env,
                       capture_output=True, text=True, timeout=600, cwd=HERE)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    res = json.loads(r.stdout.split("@@X64 ", 1)[1])
    return res, r.stderr


def test_x64_integers():
    """The 64-bit integers msl_scan admits (reached under jax_enable_x64):
    bitwise ops, max/min, a ~(c ^ x) fold, overflow-then-compare, the edge
    constants (INT64_MIN, INT64_MAX, UINT64_MAX), division at INT64_MIN and
    by zero (kernel and plain jit; remainder, // and % plain), a wrapping
    64-bit loop counter, and saturating float -> i64 / u64 converts (kernel
    and plain jit), bit-exact vs XLA:CPU."""
    got, narr = _x64("metal")
    want, _ = _x64("cpu")
    plans = re.findall(r"msl_scan: compiled plan .*?mode=(\w+)", narr)
    assert "not eligible" not in narr, narr[-3000:]
    assert not re.search(r"msl_scan kernel[^\n]*failed", narr), narr[-3000:]
    nloops = sum(not k.startswith("plain-") for k in want)
    assert len(plans) == nloops and set(plans) == {"scalar"}, plans
    bad = sorted(k for k in want if got.get(k) != want[k])
    assert not bad, [(k, got.get(k), want[k]) for k in bad][:4]


# dynamic_update_slice into a VIEW of a loop carry, as raw StableHLO (jax's
# own lowerings clamp the index, which msl_scan declines first).  The
# emitters write step t at the carry's own row-major layout whatever the
# target's view is, and a view of the updated carry returned as the carry
# carried no update record: until 0.12.0 the transposed form crashed the
# process (a null dereference in the planner).  Now each view declines and
# the loop runs on the compiled-graph path; the natural target is the
# control (a scalar-mode kernel).
_DUS_TPL = """
module @m {{
  func.func public @main(%ys0: tensor<8x8xf32>, %a0: tensor<8xf32>) -> (tensor<8x8xf32>, tensor<8xf32>) {{
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %r:3 = stablehlo.while(%i = %c0, %ys = %ys0, %a = %a0) : tensor<i32>, tensor<8x8xf32>, tensor<8xf32>
     cond {{
      %n = stablehlo.constant dense<{trip}> : tensor<i32>
      %p = stablehlo.compare LT, %i, %n, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    }} do {{
      %one = stablehlo.constant dense<1> : tensor<i32>
      %z = stablehlo.constant dense<0> : tensor<i32>
      %h = stablehlo.constant dense<5.000000e-01> : tensor<8xf32>
      %o = stablehlo.constant dense<1.000000e+00> : tensor<8xf32>
      %m = stablehlo.multiply %a, %h : tensor<8xf32>
      %a2 = stablehlo.add %m, %o : tensor<8xf32>
{body}
      %i2 = stablehlo.add %i, %one : tensor<i32>
      stablehlo.return %i2, %out, %a2 : tensor<i32>, tensor<8x8xf32>, tensor<8xf32>
    }}
    return %r#1, %r#2 : tensor<8x8xf32>, tensor<8xf32>
  }}
}}
"""
_DUS_BODIES = {
    "natural": (8, """
      %u = stablehlo.reshape %a2 : (tensor<8xf32>) -> tensor<1x8xf32>
      %out = stablehlo.dynamic_update_slice %ys, %u, %i, %z : (tensor<8x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>"""),
    "transpose": (8, """
      %u = stablehlo.reshape %a2 : (tensor<8xf32>) -> tensor<1x8xf32>
      %t = stablehlo.transpose %ys, dims = [1, 0] : (tensor<8x8xf32>) -> tensor<8x8xf32>
      %d = stablehlo.dynamic_update_slice %t, %u, %i, %z : (tensor<8x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
      %out = stablehlo.transpose %d, dims = [1, 0] : (tensor<8x8xf32>) -> tensor<8x8xf32>"""),
    "reshape": (8, """
      %u = stablehlo.reshape %a2 : (tensor<8xf32>) -> tensor<1x1x8xf32>
      %t = stablehlo.reshape %ys : (tensor<8x8xf32>) -> tensor<8x1x8xf32>
      %d = stablehlo.dynamic_update_slice %t, %u, %i, %z, %z : (tensor<8x1x8xf32>, tensor<1x1x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1x8xf32>
      %out = stablehlo.reshape %d : (tensor<8x1x8xf32>) -> tensor<8x8xf32>"""),
    "broadcast": (4, """
      %u = stablehlo.reshape %a2 : (tensor<8xf32>) -> tensor<1x8xf32>
      %s = stablehlo.slice %ys [0:1, 0:8] : (tensor<8x8xf32>) -> tensor<1x8xf32>
      %t = stablehlo.broadcast_in_dim %s, dims = [0, 1] : (tensor<1x8xf32>) -> tensor<8x8xf32>
      %out = stablehlo.dynamic_update_slice %t, %u, %i, %z : (tensor<8x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>"""),
}
_DUS_CHILD = r"""
import json, sys
import numpy as np
import jax
from jax._src.lib import xla_client as xc
dev = jax.devices(sys.argv[1])[0]
mods = json.loads(sys.stdin.read())
ys = np.arange(64, dtype=np.float32).reshape(8, 8) * 0.25
a = np.arange(8, dtype=np.float32)
res = {}
for name, code in mods.items():
    sys.stderr.write(f"@@CASE {name}\n"); sys.stderr.flush()
    exe = dev.client.compile_and_load(code, [dev], xc.CompileOptions())
    outs = exe.execute([jax.device_put(ys, dev), jax.device_put(a, dev)])
    res[name] = [np.asarray(o).tolist() for o in outs]
    sys.stderr.write(f"@@END {name}\n"); sys.stderr.flush()
print("@@DUS " + json.dumps(res), flush=True)
"""


def _dus(backend):
    mods = {k: _DUS_TPL.format(trip=t, body=b)
            for k, (t, b) in _DUS_BODIES.items()}
    env = dict(os.environ, METALJAX_DEBUG="1")
    env.pop("JAX_PLATFORMS", None)
    r = subprocess.run([sys.executable, "-c", _DUS_CHILD, backend],
                       input=json.dumps(mods), env=env, capture_output=True,
                       text=True, timeout=600, cwd=HERE)
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:],
                               r.stderr[-4000:])
    narr = {}
    for blk in r.stderr.split("@@CASE ")[1:]:
        name, _, rest = blk.partition("\n")
        narr[name.strip()] = rest.split("@@END")[0]
    return json.loads(r.stdout.split("@@DUS ", 1)[1]), narr


def test_dus_into_carry_view():
    got, narr = _dus("metal")
    want, _ = _dus("cpu")
    for name in _DUS_BODIES:
        plans = re.findall(r"msl_scan: compiled plan .*?mode=(\w+)",
                           narr[name])
        if name == "natural":
            assert plans == ["scalar"], (name, narr[name][-2000:])
        else:
            assert not plans, (name, narr[name][-2000:])
            assert "msl_scan: not eligible (dynamic_update_slice target: a " \
                   "view" in narr[name], narr[name][-2000:]
        assert got[name] == want[name], (name, got[name], want[name])
