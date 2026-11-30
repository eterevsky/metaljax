"""Cases for test_msl_semantics.py: counted-loop bodies that take msl_scan's
generated kernels, in each emitter mode, over special values.

Shared by the test process (which computes the XLA:CPU reference) and the
child processes that run the cases on the metal device under METALJAX_DEBUG
(the msl_scan narration proves which mode -- or which decline -- a body
took), with and without METALJAX_MSL=0.  Run as a script it is that child:

    python msl_cases.py NAME...     (metal; one "@@CASE"/"@@END" pair per case
                                     on stderr around the plugin's narration,
                                     one "@@RESULT" JSON line per case on stdout)

The harnesses (each proven, by narration, to take the mode it is named for):

  map    a (N,) f32 state fixes the lane space, the op under test is a
         stacked per-step output -- SCALAR mode
  fold   the op's result is the state itself, c' = f(c, x_t) -- SCALAR mode
  vec    a (B, 3) f32 matvec carry beside the op (square F < 4 cells stay
         vector) -- VECTOR mode
  coop   the same with F = 8 (square multiples of the state width) -- COOP
  red    a register reduce (no dot) makes the body need registers -- VECTOR
"""

import json
import sys

import ml_dtypes
import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

BF16 = ml_dtypes.bfloat16
NP = {"f32": np.float32, "f16": np.float16, "bf16": BF16, "i32": np.int32,
      "u32": np.uint32, "i16": np.int16, "u16": np.uint16, "i8": np.int8,
      "u8": np.uint8, "bool": np.bool_}
FLOATS = ("f32", "f16", "bf16")
INTS = ("i32", "u32", "i16", "u16", "i8", "u8")


def _bits(np_dt, *bits):
    u = np.uint32 if np.dtype(np_dt).itemsize == 4 else np.uint16
    return np.array(bits, u).view(np_dt)


# Special values.  NaNs with a sign and a payload are part of every float
# set; subnormals only where `subnormals=True` (moves): Metal flushes f32
# subnormals in arithmetic and compares on BOTH paths, a known difference
# that is not this file's subject.
def spec(dt, subnormals=False):
    if dt == "f32":
        v = [0., -0., 1., -1., 0.5, -2.5, 3., 16777217., -16777216., np.inf,
             -np.inf, np.nan, 3.4028235e38, -3.4028235e38, 1e-7, 100., -100.,
             88.8, 2.**31, -2.**31 - 256., 4.5e9, -7., 1e-20, 2.**-126]
        out = np.concatenate([np.array(v, np.float32),
                              _bits(np.float32, 0xFFC00000, 0x7FC00001,
                                    0xFFC00123)])
        if subnormals:
            out = np.concatenate([out, np.array([1e-40, -1e-40], np.float32)])
        return out
    if dt == "f16":
        v = [0., -0., 1., -1., 0.5, -2.5, 3., 2048., np.inf, -np.inf, np.nan,
             65504., -65504., 1e-3, 100., -100., 11.5, -7., 2.**-14]
        out = np.concatenate([np.array(v, np.float16),
                              _bits(np.float16, 0xFE00, 0x7E01)])
        if subnormals:
            out = np.concatenate([out, np.array([6e-8, -6e-8], np.float16)])
        return out
    if dt == "bf16":
        v = [0., -0., 1., -1., 0.5, -2.5, 3., 256., np.inf, -np.inf, np.nan,
             3.38e38, -3.38e38, 1e-3, 100., -100., 88.5, -7., 2.**-126]
        out = np.concatenate([np.array(v, BF16), _bits(BF16, 0xFFC0, 0x7FC1)])
        if subnormals:
            out = np.concatenate([out, np.array([1e-40, -1e-40], BF16)])
        return out
    return {
        "i32": np.array([0, 1, -1, 2, -2, 7, -7, 31, 32, 2**31 - 1, -2**31,
                         -2**31 + 1, 2**24 + 1, -(2**24 + 1), 123456789,
                         -1000000007, 65536, 3], np.int32),
        "u32": np.array([0, 1, 2, 7, 31, 32, 2**31, 2**31 - 1, 2**32 - 1,
                         2**32 - 2, 2**24 + 1, 0xDEADBEEF, 65536, 3], np.uint32),
        "i16": np.array([0, 1, -1, 2, -2, 7, -7, 15, 16, 32767, -32768,
                         -32767, 255, -300], np.int16),
        "u16": np.array([0, 1, 2, 7, 15, 16, 32768, 32767, 65535, 65534, 255],
                        np.uint16),
        "i8": np.array([0, 1, -1, 2, -2, 7, -7, 8, 127, -128, -127, 100],
                       np.int8),
        "u8": np.array([0, 1, 2, 7, 8, 127, 128, 255, 254, 100], np.uint8),
        "bool": np.array([False, True], np.bool_),
    }[dt]


def pairs(v):
    return np.repeat(v, len(v)), np.tile(v, len(v))


def stack(a, n=3):
    return np.ascontiguousarray(np.broadcast_to(a, (n,) + a.shape))


def pad_to(v, f):
    m = -(-len(v) // f) * f
    return (np.resize(v, m) if m > len(v) else v).reshape(m // f, f)


# --------------------------------------------------------------- harnesses
# Each returns (fn, args, noise): `noise` lists output leaves that carry
# float matvec rounding (compared with a tolerance, not bit for bit).

def h_map(f, *cols):
    def g(c0, *xs):
        return lax.scan(lambda c, x: (c + 1.0, f(*x)), c0, xs)
    return g, [np.zeros(cols[0].shape, np.float32)] + [stack(c) for c in cols], ()


def h_fold(f, init, col):
    def g(c0, xs):
        def body(c, x):
            c2 = f(c, x)
            return c2, c2
        return lax.scan(body, c0, xs)
    return g, [init, stack(col, 4)], ()


def h_mat(f, F, *cols):
    W = np.eye(F, dtype=np.float32) * 0.5 + np.full((F, F), 0.01, np.float32)
    mats = [pad_to(c, F) for c in cols]
    bt = mats[0].shape[0]

    def g(W, h0, *xs):
        def body(h, x):
            return jnp.tanh(h @ W + x[0]), f(*x[1:])
        return lax.scan(body, h0, xs)
    U = stack(np.full((bt, F), 0.1, np.float32))
    return (g, [W, np.zeros((bt, F), np.float32), U] + [stack(m) for m in mats],
            (0,))


def h_red(f, F, *cols):
    mats = [pad_to(c, F) for c in cols]
    bt = mats[0].shape[0]

    def g(z0, *xs):
        def body(z, x):
            x0 = x[0].astype(jnp.float32)
            return z + x0, (f(*x), jnp.sum(x0, -1))
        return lax.scan(body, z0, xs)
    return g, [np.zeros((bt, F), np.float32)] + [stack(m) for m in mats], (0, 2)


HARNESS = {"map": "scalar", "fold": "scalar", "vec": "vector", "coop": "coop",
           "red": "vector"}


def zero_tie(x, y):
    """True where x and y are zeros of opposite sign: the -0/+0 tie of
    max/min, the one place the kernel may follow METALJAX_MSL=0 instead of
    XLA:CPU (a pending fork decision)."""
    return (x == 0) & (y == 0) & (jnp.signbit(x) != jnp.signbit(y))


def build(f, cols, harness, init=None):
    if harness == "map":
        return h_map(f, *cols)
    if harness == "fold":
        return h_fold(f, init, cols[-1])
    if harness == "vec":
        return h_mat(f, 3, *cols)
    if harness == "coop":
        return h_mat(f, 8, *cols)
    return h_red(f, 4, *cols)


def build_tie(f, t, cols, harness, init=None):
    """The TIE MASK program of `build(f, cols, harness, init)`: the same
    output leaves, with the op's results replaced by `t(*operands)` (True
    where the operands make a -0/+0 tie).  Run on CPU by the test; a leaf
    that is not boolean here admits no tie.  The fold harness evolves its
    state with `f` itself and masks by the operands each step saw."""
    if harness != "fold":
        return build(t, cols, harness, init)
    col = cols[-1]

    def g(c0, xs):
        def body(c, x):
            return f(c, x), t(c, x)
        _, ts = lax.scan(body, c0, xs)
        return ts[-1], ts
    return g, [init, stack(col, 4)], ()


# ------------------------------------------------------------------- cases
#
# CASES[name] = dict(make=callable -> (fn, args, noise), mode=expected msl
# narration: "scalar"/"vector"/"coop" for one plan, a list for several
# loops, "decline:<substring>" for a body that must NOT take a kernel),
# allow=extra shared-deviation classes, ulp=float tolerance for ops that are
# not correctly rounded on either side).

CASES = {}


def case(name, make, mode, allow=(), ulp=0, tie=None, beyond=(),
         m0exact=False, ref=None):
    """`tie`: a make-like callable for the case's tie-mask program
    (`build_tie`); "tie" in `allow` admits a zero-sign difference only where
    that mask is True.  `beyond`: the accepted classes ("nan", "tie") in
    which this case's kernel may equal XLA:CPU where the interpreted path
    does not -- each use says why.  `m0exact`: METALJAX_MSL=0 (the
    interpreted path) must equal XLA:CPU too, bit for bit outside the NaN
    class -- for the ops 0.12.0 fixed on BOTH paths (integer divide, sign).
    `ref`: a make-like callable whose program XLA:CPU runs as the oracle in
    place of the case's own -- where the plugin follows StableHLO and
    XLA:CPU does not (`uclamp`: a constant unsigned start)."""
    CASES[name] = dict(make=make, mode=mode, allow=tuple(allow), ulp=ulp,
                       tie=tie, beyond=tuple(beyond), m0exact=m0exact,
                       ref=ref)


UNARY_BITS = {"not": lax.bitwise_not}
BINARY_BITS = {"and": lax.bitwise_and, "or": lax.bitwise_or,
               "xor": lax.bitwise_xor}

for dt in INTS + ("bool",):
    v = spec(dt)
    a, b = pairs(v)
    for op, f in UNARY_BITS.items():
        for h in ("map", "vec", "coop", "red"):
            case(f"bits-{op}-{dt}-{h}",
                 lambda f=f, v=v, h=h: build(f, [v], h), HARNESS[h])
    for op, f in BINARY_BITS.items():
        for h in ("map", "fold", "vec", "coop"):
            case(f"bits-{op}-{dt}-{h}",
                 lambda f=f, a=a, b=b, h=h, v=v: build(
                     f, [a, b], h, init=a.copy()), HARNESS[h])

# float max / min: NaN propagation and the -0/+0 tie (pinned to METALJAX_MSL=0,
# and only where the operands really are opposite zeros: `zero_tie`)
for dt in FLOATS:
    v = spec(dt)
    a, b = pairs(v)
    for op, f in (("max", lax.max), ("min", lax.min)):
        for h in ("map", "fold", "vec", "coop"):
            case(f"minmax-{op}-{dt}-{h}",
                 lambda f=f, a=a, b=b, h=h: build(f, [a, b], h, init=a.copy()),
                 HARNESS[h], allow=("tie",),
                 tie=lambda f=f, a=a, b=b, h=h: build_tie(
                     f, zero_tie, [a, b], h, init=a.copy()))
    c0, c1 = NP[dt](0.0), NP[dt](1.5)
    # (every `dt` bound by default argument: the forms run long after this
    # loop has moved on, and a late-bound `dt` clipped every float case with
    # the LAST module-level loop's int32 bounds)
    vb = np.concatenate([v, np.array([-1.5, 2.0, -1.4, 2.1], NP[dt])])
    forms = {
        "relu": (lambda x, c0=c0: jnp.maximum(x, c0),
                 lambda x, c0=c0: zero_tie(x, c0)),
        "relu-constfirst": (lambda x, c0=c0: jnp.maximum(c0, x),
                            lambda x, c0=c0: zero_tie(x, c0)),
        "min-const": (lambda x, c1=c1: jnp.minimum(x, c1), None),
        "min-constfirst": (lambda x, c1=c1: jnp.minimum(c1, x), None),
        "clip": (lambda x, dt=dt: jnp.clip(x, NP[dt](-1.5), NP[dt](2.0)), None),
        "clip-lo": (lambda x, dt=dt: jnp.clip(x, NP[dt](-1.5), None), None),
        "clip-hi": (lambda x, dt=dt: jnp.clip(x, None, NP[dt](2.0)), None),
        "clip-py": (lambda x: jnp.clip(x, -1.5, 2.0), None),
        # int32 bounds promote to the float type through a `convert` -- the
        # one-compare constant form must see through it
        "clip-i32bounds": (lambda x: jnp.clip(x, np.int32(-1), np.int32(2)),
                           None),
    }
    for fn_name, (f, t) in forms.items():
        for h in ("map", "vec", "coop"):
            case(f"minmax-{fn_name}-{dt}-{h}",
                 lambda f=f, vb=vb, h=h: build(f, [vb], h), HARNESS[h],
                 allow=("tie",) if t is not None else (),
                 tie=(lambda f=f, t=t, vb=vb, h=h: build_tie(f, t, [vb], h))
                 if t is not None else None)
    sel = v if len(v) <= 12 else v[np.linspace(0, len(v) - 1, 12).astype(int)]
    lo = np.repeat(sel, len(sel) ** 2)
    x = np.tile(np.repeat(sel, len(sel)), len(sel))
    hi = np.tile(sel, len(sel) ** 2)

    def clamp_tie(l, y, u):
        return zero_tie(l, y) | zero_tie(y, u) | zero_tie(l, u)
    for h in ("map", "vec", "coop"):
        case(f"minmax-clamp-{dt}-{h}",
             lambda lo=lo, x=x, hi=hi, h=h: build(
                 lambda l, y, u: lax.clamp(l, y, u), [lo, x, hi], h),
             HARNESS[h], allow=("tie",),
             tie=lambda lo=lo, x=x, hi=hi, h=h: build_tie(
                 None, clamp_tie, [lo, x, hi], h))

# integer max/min/clamp (controls; the clip spellings with a literal bound
# failed to BUILD before, which the executor survived by falling back)
for dt in ("i32", "u32", "i16", "u16", "i8", "u8"):
    v = spec(dt)
    a, b = pairs(v)
    lo_, hi_ = (1, 100) if dt.startswith("u") else (-5, 100)
    for h in ("map", "coop"):
        case(f"intminmax-max-{dt}-{h}",
             lambda a=a, b=b, h=h: build(lax.max, [a, b], h), HARNESS[h])
        case(f"intminmax-clip-{dt}-{h}",
             lambda v=v, h=h, lo_=lo_, hi_=hi_, dt=dt: build(
                 lambda x: jnp.clip(x, NP[dt](lo_), NP[dt](hi_)), [v], h),
             HARNESS[h])

# sign: NaN and both zeros map to themselves -- on the interpreted path too
# since 0.12.0 (`m0exact`; MLX's Sign answered +0 for -0), and an f32/bf16
# subnormal to its signed zero (Metal's compare flushes it; so does
# XLA:CPU's), an f16 one to +-1
for dt in FLOATS:
    v = spec(dt)
    for h in ("map", "vec", "coop"):
        case(f"sign-{dt}-{h}", lambda v=v, h=h: build(lax.sign, [v], h),
             HARNESS[h], m0exact=True)
    vs = spec(dt, subnormals=True)
    case(f"sign-sub-{dt}-map", lambda vs=vs: build(lax.sign, [vs], "map"),
         "scalar", m0exact=True)
for dt in ("i32", "i16", "i8"):
    v = spec(dt)
    case(f"sign-{dt}-map", lambda v=v: build(lax.sign, [v], "map"), "scalar",
         m0exact=True)

# log1p / expm1: exact at the edges, a few ULP elsewhere
for dt in FLOATS:
    v = spec(dt)
    for op, f in (("log1p", lax.log1p), ("expm1", lax.expm1)):
        for h in ("map", "vec", "coop"):
            case(f"{op}-{dt}-{h}", lambda f=f, v=v, h=h: build(f, [v], h),
                 HARNESS[h], ulp=4)
small = np.array([1e-7, -1e-7, 1e-10, 3e-8, 1e-20, 2.**-126, 2.**-24,
                  -2.**-25, 0.0, -0.0], np.float32)
case("log1p-small-f32-map", lambda: build(lax.log1p, [small], "map"),
     "scalar", ulp=1)
case("expm1-small-f32-map", lambda: build(lax.expm1, [small], "map"),
     "scalar", ulp=1)

# exp2 / log2 (StableHLO 1.23): `mj_exp2` (the interpreted exp2_f32's
# composition, statement for statement) and precise::log2; halves through f32.
# Budgets as tests/test_exp2_log2_fma.py measured against XLA:CPU (exp2 1,
# log2 3 ULP in f32).  fma (StableHLO 1.24): f32 only here, `metal::fma`,
# bit-exact against XLA:CPU on both paths (XLA:CPU refuses f16 fma, so its
# kernel is tested against lax_reference there; bf16 declines).
for dt in FLOATS:
    v = spec(dt)
    for op, f, u in (("exp2", lax.exp2, 1), ("log2", lax.log2, 3)):
        for h in ("map", "vec", "coop"):
            case(f"{op}-{dt}-{h}", lambda f=f, v=v, h=h: build(f, [v], h),
                 HARNESS[h], ulp=u)
_fv = spec("f32")
for h in ("map", "vec", "coop"):
    case(f"fma-f32-{h}",
         lambda h=h: build(lax.fma, [_fv, np.roll(_fv, 1), np.roll(_fv, 2)], h),
         HARNESS[h], m0exact=True)

# concatenation is a MOVE: -0, subnormals and NaN payloads come through
for dt in ("f32", "f16", "bf16", "i32", "u32", "bool"):
    v = spec(dt, subnormals=True)

    def mk(v=v):
        a, b = pad_to(v, 2), pad_to(v[::-1].copy(), 2)

        def g(z0, A, B):
            def body(z, x):
                return z + 1.0, jnp.concatenate([x[0], x[1]], -1)
            return lax.scan(body, z0, (A, B))
        return g, [np.zeros((a.shape[0], 4), np.float32), stack(a), stack(b)], ()
    case(f"concat-{dt}-vec", mk, "vector")

# constants inside the body: a NaN with a sign/payload is MOVED by a select
# (exact bits), canonicalized by arithmetic (pinned to METALJAX_MSL=0)
#
# BEYOND the interpreted path, declared: a bf16 select of a NaN constant.
# The kernel moves the constant's bits as XLA:CPU does; the interpreted bf16
# select (MLX's where on bf16 goes through float) canonicalizes them --
# decided (Oleg, review round 3): kept as declared, inside the documented
# NaN exception.  f32/f16 agree on all three.
for dt, bits in (("f32", (0x7FC00001, 0xFFC00000)), ("f16", (0x7E01, 0xFE00)),
                 ("bf16", (0x7FC1, 0xFFC0))):
    v = spec(dt, subnormals=True)
    p = np.arange(len(v)) % 2 == 0
    for k, c in enumerate(_bits(NP[dt], *bits)):
        for h in ("map", "vec", "coop"):
            case(f"const-nan{k}-select-{dt}-{h}",
                 lambda p=p, v=v, c=c, h=h: build(
                     lambda q, x: jnp.where(q, x, c), [p, v], h), HARNESS[h],
                 beyond=("nan",) if dt == "bf16" else ())
        case(f"const-nan{k}-add-{dt}-map",
             lambda v=v, c=c, dt=dt: build(lambda x: x * NP[dt](2) + c, [v],
                                           "map"),
             "scalar")
    for k, c in enumerate([NP[dt](-0.0), NP[dt](np.inf), NP[dt](-np.inf)]):
        case(f"const-special{k}-select-{dt}-vec",
             lambda p=p, v=v, c=c: build(lambda q, x: jnp.where(q, x, c),
                                         [p, v], "vec"), "vector")

# BEYOND the interpreted path, declared: IEEE identities against a constant
# (x + -0, x - 0, x * 1, x / 1).  The shader compiler folds them to x, so an
# input NaN keeps its sign/payload (as on XLA:CPU), where the interpreted
# path computes them and the GPU canonicalizes -- decided (Oleg, review
# round 3): kept as declared, inside the documented NaN exception (pre-0.12
# the same).  Every other element exact.
for dt in FLOATS:
    v = spec(dt)
    one, zero = NP[dt](1.0), NP[dt](0.0)
    for nm, f in (("addnz", lambda x, z=zero: x + (-z)),
                  ("subz", lambda x, z=zero: x - z),
                  ("mul1", lambda x, o=one: x * o),
                  ("div1", lambda x, o=one: x / o)):
        for h in ("map", "coop"):
            case(f"const-ident-{nm}-{dt}-{h}",
                 lambda f=f, v=v, h=h: build(f, [v], h), HARNESS[h],
                 beyond=("nan",))
for dt, cs in (("u32", (0xFFFFFFFF, 0x80000000)), ("i32", (-2**31, 2**31 - 1)),
               ("u8", (255,)), ("i8", (-128,)), ("u16", (65535,))):
    v = spec(dt)
    for k, c in enumerate(cs):
        c = NP[dt](c)
        case(f"const-int{k}-xor-{dt}-map",
             lambda v=v, c=c: build(lambda x: x ^ c, [v], "map"), "scalar")
        case(f"const-int{k}-lt-{dt}-map",
             lambda v=v, c=c: build(lambda x: x < c, [v], "map"), "scalar")

# converts, compares, select, iota, integer register reduce (controls)
for src, dst in (("f32", "i32"), ("f32", "u32"), ("f32", "i8"), ("f32", "u8"),
                 ("f32", "bool"), ("f32", "f16"), ("f32", "bf16"),
                 ("bf16", "f32"), ("f16", "f32"), ("i32", "f32"),
                 ("u32", "f32"), ("i32", "u32"), ("u32", "i8"), ("i32", "bf16"),
                 ("bool", "f32"), ("bool", "i32")):
    v = spec(src)
    for h in ("map", "coop"):
        case(f"cvt-{src}-{dst}-{h}",
             lambda v=v, dst=dst, h=h: build(
                 lambda x: lax.convert_element_type(x, NP[dst]), [v], h),
             HARNESS[h])
for dt in ("f32", "bf16", "u32", "i8", "bool"):
    a, b = pairs(spec(dt))
    for op, f in (("lt", lax.lt), ("ne", lax.ne), ("ge", lax.ge)):
        case(f"cmp-{op}-{dt}-map", lambda f=f, a=a, b=b: build(f, [a, b], "map"),
             "scalar")
    case(f"cmp-lt-{dt}-coop", lambda a=a, b=b: build(lax.lt, [a, b], "coop"),
         "coop")
    p = np.arange(len(a)) % 3 == 0
    case(f"select-{dt}-vec", lambda p=p, a=a, b=b: build(
        lambda q, x, y: lax.select(q, x, y), [p, a, b], "vec"), "vector")
for dt in ("f32", "bf16", "i32", "u8"):
    def mk(dt=dt):
        a = pad_to(spec(dt), 4)

        def g(h0, A):
            def body(h, x):
                io = lax.broadcasted_iota(NP[dt], x.shape, 1)
                return h + 1.0, (x + io, jnp.sum(x.astype(jnp.float32), -1))
            return lax.scan(body, h0, A)
        return g, [np.zeros(a.shape, np.float32), stack(a)], (2,)
    case(f"iota-{dt}-vec", mk, "vector")
for dt in ("i32", "u32", "i8"):
    def mk(dt=dt):
        a = pad_to(spec(dt), 4)

        def g(z0, A):
            def body(z, x):
                r = jnp.sum(x, -1, dtype=NP[dt])
                return z + x, r
            return lax.scan(body, z0, A)
        return g, [np.zeros(a.shape, NP[dt]), stack(a)], ()
    case(f"redreg-{dt}-vec", mk, "vector")

# a 16-bit float register reduce past 32 registers: XLA:CPU's 32-wide tree
# (the kRedReg emitter, `TreeRegSum`), where the kernel folded sequentially
# (round 1's binary, these seed-12 cases: bf16 W=33 8/24 outputs off, 16/24
# with the multiply; W=64 22/24, 16/24 with the multiply; f16 W=33 11/24,
# W=64 21/24 -- a few ULP each).  W <= 32 are the controls.  f16 sums the carry itself (an f16 product-sum differs from
# XLA:CPU on both paths: its FMA contraction keeps the product unrounded).
def _redreg_tree(dtn, W, mul):
    rng = np.random.default_rng(12)
    dt = NP[dtn]
    X = (rng.random((6, 4, W)) * 4 - 1.0).astype(dt)

    def g(z0, X):
        def body(z, x):
            z2 = z + x
            return z2, lax.reduce_sum(z2 * x if mul else z2, axes=(1,))
        return lax.scan(body, z0, X)
    return g, [np.zeros((4, W), dt), X], ()


for W in (8, 32, 33, 64, 100):
    case(f"redreg-tree-bf16-W{W}-mul-vec",
         lambda W=W: _redreg_tree("bf16", W, True), "vector")
    case(f"redreg-tree-bf16-W{W}-vec",
         lambda W=W: _redreg_tree("bf16", W, False), "vector")
    case(f"redreg-tree-f16-W{W}-vec",
         lambda W=W: _redreg_tree("f16", W, False), "vector")

# a bf16 in-lane dot between two loop-computed values (matrix-state cell):
# f32 products and sum, one rounding (XLA's dot) -- was summed in bf16
for dt in ("bf16", "f32"):
    def mk(dt=dt):
        rng = np.random.default_rng(3)
        q = rng.standard_normal((5, 4, 8)).astype(NP[dt])
        k = (rng.standard_normal((5, 4, 8)) * 0.5).astype(NP[dt])
        v = rng.standard_normal((5, 4, 8)).astype(NP[dt])

        def g(S0, q, k, v):
            def body(S, qkv):
                qq, kk, vv = qkv
                S2 = S + kk[:, :, None] * vv[:, None, :]
                return S2, jnp.einsum("bij,bj->bi", S2, qq)
            return lax.scan(body, S0, (q, k, v))
        # f32: XLA:CPU contracts the S + k v^T update into an FMA (Metal does
        # not, on either path), so the f32 control compares to a tolerance.
        return g, [np.zeros((4, 8, 8), NP[dt]), q, k, v], (0, 1) if dt == "f32" else ()
    case(f"inlane-dot-{dt}-vec", mk, "vector")

# 64-bit integers are admitted too (jax_enable_x64 is off for the suite, so
# they are reached under jax_enable_x64: test_x64_integers covers them)

# ----------------------------------------------------------- integer divide
# XLA:CPU's integer divide (elemental_ir_emitter.cc `EmitIntegerDivide`):
# truncation, x / 0 == -1 (all-ones unsigned) for EVERY x, INT_MIN / -1 ==
# INT_MIN.  The kernel spells it `mj_div` and the interpreted handler
# `int_safe_div` (a safe divisor and a select), so no divisor is UB on
# either path: a runtime zero, a literal zero (declined until 0.12.0), or one
# the shader compiler can PROVE zero (`x - x`, `x & 0` -- compile-time UB it
# folded to 0 in the kernel and to x on the interpreted path).  Until 0.12.0
# both paths ran Metal's own `/`: x / 0 was -sign(x) at 32 bits and
# narrower, 0 for an unsigned 0 / 0.  `m0exact`: the interpreted path must
# match XLA:CPU too.
DIVIDEND = {"i32": np.array([7, -7, 100, -100, 2**31 - 1, 1, 0, 3, -2**31,
                             -2**31 + 1], np.int32),
            "u32": np.array([7, 100, 2**32 - 1, 1, 0, 3, 2**31], np.uint32),
            "i16": np.array([7, -7, 100, -100, 32767, 1, 0, -32768, -32767],
                            np.int16),
            "u16": np.array([7, 100, 65535, 1, 0, 32768], np.uint16),
            "i8": np.array([7, -7, 100, -100, 127, 1, 0, -128, -127], np.int8),
            "u8": np.array([7, 100, 255, 1, 0, 128], np.uint8)}
DIVISOR = {"i32": np.array([1, -1, 2, -2, -3, 7, 2**31 - 1, -2**31], np.int32),
           "u32": np.array([1, 2, 3, 7, 2**32 - 1, 2**31], np.uint32),
           "i16": np.array([1, -1, 2, -2, -3, 7, 32767, -32768], np.int16),
           "u16": np.array([1, 2, 3, 7, 65535], np.uint16),
           "i8": np.array([1, -1, 2, -2, -3, 7, 127, -128], np.int8),
           "u8": np.array([1, 2, 3, 7, 255, 128], np.uint8)}
for dt in DIVIDEND:
    a = np.repeat(DIVIDEND[dt], len(DIVISOR[dt]))
    b = np.tile(DIVISOR[dt], len(DIVIDEND[dt]))
    for h in ("map", "coop"):
        case(f"div-{dt}-{h}", lambda a=a, b=b, h=h: build(lax.div, [a, b], h),
             HARNESS[h], m0exact=True)
    v = DIVIDEND[dt]
    z = np.zeros_like(v)
    for h in ("map", "coop"):
        case(f"div-zero-{dt}-{h}",
             lambda v=v, z=z, h=h: build(lax.div, [v, z], h), HARNESS[h],
             m0exact=True)
    # every dividend over every divisor, zero and -1 included (INT_MIN / 0,
    # 0 / 0, INT_MIN / -1 among them), and the quotient carried: c' = c / x
    dv = np.concatenate([DIVISOR[dt], np.array([0, 0], NP[dt])])
    if np.iinfo(NP[dt]).min < 0:
        dv[-1] = -1
    a2, b2 = np.repeat(v, len(dv)), np.tile(dv, len(v))
    for h in ("map", "coop"):
        case(f"div-mixed-{dt}-{h}",
             lambda a2=a2, b2=b2, h=h: build(lax.div, [a2, b2], h),
             HARNESS[h], m0exact=True)
    case(f"div-mixed-{dt}-fold",
         lambda a2=a2, b2=b2: build(lax.div, [a2, b2], "fold",
                                    init=a2.copy()), "scalar", m0exact=True)
    # a LITERAL zero divisor, and divisors the shader compiler can prove
    # zero; and a compare on the quotient (no fold through the old UB)
    for nm, f in (("constzero", lambda x, dt=dt: lax.div(x, NP[dt](0))),
                  ("xminusx", lambda x: lax.div(x, x - x)),
                  ("xand0", lambda x, dt=dt: lax.div(x, x & NP[dt](0))),
                  ("zero-eq", lambda x, dt=dt: lax.div(x, NP[dt](0)) ==
                   NP[dt](-1 if np.iinfo(NP[dt]).min < 0
                          else np.iinfo(NP[dt]).max))):
        case(f"div-{nm}-{dt}-map", lambda v=v, f=f: build(f, [v], "map"),
             "scalar", m0exact=True)
for dt in ("i32", "i16", "i8"):
    lo = np.iinfo(NP[dt]).min
    a = np.array([lo, lo, lo, lo, lo, lo + 1, lo, lo], NP[dt])
    b = np.array([2, -2, 3, 7, -1, 2, 1, np.iinfo(NP[dt]).max], NP[dt])
    for h in ("map", "coop"):
        case(f"div-intmin-{dt}-{h}",
             lambda a=a, b=b, h=h: build(lax.div, [a, b], h), HARNESS[h],
             m0exact=True)
    # `(x / -1) > 0` at INT_MIN: no fold through the division's overflow
    case(f"div-negone-gt0-{dt}-map",
         lambda a=a, dt=dt: build(lambda x: lax.div(x, NP[dt](-1)) > 0, [a],
                                  "map"), "scalar", m0exact=True)
    # remainder (declined: no kernel spelling) and jnp's // and %, which jax
    # builds from div and rem: the interpreted handler is the reference
    # there, and its INT_MIN arm divided magnitudes until 0.12.0
    for nm, f in (("rem", lax.rem), ("floordiv", lambda x, y: x // y),
                  ("mod", lambda x, y: x % y)):
        case(f"intmin-{nm}-{dt}-map",
             lambda a=a, b=b, f=f: build(f, [a, b], "map"),
             f"decline:remainder on {dt}", m0exact=True)
# ...and at zero and -1 divisors: XLA:CPU's x % 0 == x, INT_MIN % -1 == 0
# (`int_trunc_rem`), jnp's x // 0 == -2 (signed x != 0; -1 at 0 // 0) and
# x % 0 == 0 on top.  Unsigned `//` is the divide alone: a kernel.
for dt in DIVIDEND:
    v = DIVIDEND[dt]
    sgn = np.iinfo(NP[dt]).min < 0
    dv = np.array([0, -1, 2] if sgn else [0, 2], NP[dt])
    a2, b2 = np.repeat(v, len(dv)), np.tile(dv, len(v))
    for nm, f in (("rem", lax.rem), ("floordiv", lambda x, y: x // y),
                  ("mod", lambda x, y: x % y)):
        uns = dt.startswith("u")
        mode = ("scalar" if uns and nm == "floordiv" else
                f"decline:remainder on {'ui' + dt[1:] if uns else dt}")
        case(f"divzero-{nm}-{dt}-map",
             lambda a2=a2, b2=b2, f=f: build(f, [a2, b2], "map"), mode,
             m0exact=True)

# ------------------------------------------------------ integer overflow
# XLA's i32 arithmetic wraps; C's signed `int` overflow is undefined, and the
# shader compiler folded compares through it (`(-x) > 0` as `x < 0`, true at
# INT_MIN).  The kernel spells add/sub/mul/negate through `uint`.
I32X = np.array([2**31 - 1, 2**31 - 2, -2**31, -2**31 + 1, 0, 1, -1, 5, -5,
                 2**30, -2**30, 123456789, 46341, 65536, -46341, 2**31 - 100],
                np.int32)
OVF = {
    "neg-gt0": lambda x: (-x) > 0,
    "sq-ge0": lambda x: (x * x) >= 0,
    "add1-gt": lambda x: (x + 1) > x,
    "sub1-lt": lambda x: (x - 1) < x,
    "add100-gt100": lambda x: (x + 100) > 100,
    "max-add1": lambda x: jnp.maximum(x + 1, x) == x + 1,
    "mul2-gt": lambda x: (x * 2) > x,
    "neg-val": lambda x: -x,
    "add1-val": lambda x: x + 1,
    "abs-ge0": lambda x: jnp.abs(x) >= 0,
}
for nm, f in OVF.items():
    for h in ("map", "coop"):
        case(f"ovf-{nm}-i32-{h}", lambda f=f, h=h: build(f, [I32X], h),
             HARNESS[h])
_oa, _ob = pairs(I32X)
case("ovf-addxy-gt-i32-map",
     lambda: build(lambda x, y: (x + y) > x, [_oa, _ob], "map"), "scalar")
case("ovf-mulxy-neg-i32-map",
     lambda: build(lambda x, y: (x * y) < 0, [_oa, _ob], "map"), "scalar")
# narrow and unsigned types promote (a uint16 product overflows `int`)
for dt in ("i16", "i8", "u16", "u8", "u32"):
    ii = np.iinfo(NP[dt])
    v = np.array([ii.max, ii.max - 1, ii.min, ii.min + 1, 0, 1, 5,
                  ii.max // 2 + 1], NP[dt])
    for nm, f in (("add1-gt", lambda x, dt=dt: (x + NP[dt](1)) > x),
                  ("sq-gt", lambda x: (x * x) > x),
                  ("sat-inc", lambda x, dt=dt: jnp.where(x + NP[dt](1) > x,
                                                         x + NP[dt](1), x))):
        case(f"ovf-{nm}-{dt}-map", lambda f=f, v=v: build(f, [v], "map"),
             "scalar")


def _ovf_fold():
    def g(c0, xs):
        def body(c, x):
            c2 = c + x
            return c2, c2 > c
        return lax.scan(body, c0, xs)
    return g, [np.array([2**31 - 3, 0, -5, 2**31 - 1], np.int32),
               np.ones((5, 4), np.int32)], ()


case("ovf-fold-add-gt-i32", _ovf_fold, "scalar")


def _sat(kind):
    c0 = np.array([2**31 - 4, 0, 100, 2**31 - 1] * 4, np.int32)

    def g(c0, xs):
        def body(c, x):
            if kind == "add":
                n = c + x
                c2 = jnp.where(n < c, jnp.int32(2**31 - 1), n)
            else:
                n = c + 1
                c2 = jnp.where(n > c, n, c) + 0 * x
            return c2, c2
        return lax.scan(body, c0, xs)
    return g, [c0, np.ones((6, 16), np.int32)], ()


case("ovf-real-saturating-add-i32", lambda: _sat("add"), "scalar")
case("ovf-real-saturating-inc-i32", lambda: _sat("inc"), "scalar")


def _dsq():
    def g(c0, xs):
        def body(c, x):
            return c + 1, (x * x + c * c) >= 0
        return lax.scan(body, c0, xs)
    return g, [np.array([0, 1, 40000, 50000] * 4, np.int32),
               stack(np.array([40000, 46341, 3, 65536] * 4, np.int32))], ()


case("ovf-real-distance-sq-i32", _dsq, "scalar")


def _ovf_counter(f):
    def g(acc):
        def body(i, acc):
            v = f(i)
            v = v.astype(jnp.int32) if v.dtype == jnp.bool_ else v
            return acc * 3 + v
        return lax.fori_loop(0, 8, body, acc)
    return g, [np.zeros((16,), np.int32)], ()


for nm, f in (("add-big-gt0", lambda i: (i + 2147483644) > 0),
              ("add-add-gt0", lambda i: ((i + 2000000000) + 2000000000) > 0),
              ("mul-big-gt0", lambda i: (i * 1000000007) > 0),
              ("mul-big-val", lambda i: i * 1000000007),
              ("sub-min-lt0", lambda i: (i - 2147483647 - 3) < 0)):
    case(f"ovf-counter-{nm}-i32", lambda f=f: _ovf_counter(f), "scalar")


def _ovf_redreg():
    a = pad_to(I32X, 4)

    def g(z0, A):
        def body(z, x):
            r = jnp.sum(x * x, -1, dtype=jnp.int32)
            return z + x, (r, r >= 0)
        return lax.scan(body, z0, A)
    return g, [np.zeros(a.shape, np.int32), stack(a)], ()


case("ovf-redreg-sq-ge0-i32-vec", _ovf_redreg, "vector")

# ---------------------------------------------------------------- padding
# A pad fills with its value's BITS: -0.0 is not the `(T)0` the kernel fills
# with, so that pad declines (+0 stays a kernel: the control).
for dt in ("f32", "bf16"):
    v = np.array([-0., -0., 1., -0., -0., 2., -0., -0.] * 4, NP[dt])
    for k, (pv, mode) in enumerate(((-0.0, "decline:pad with -0.0"),
                                    (0.0, "vector"))):
        case(f"pad{'-negzero' if k == 0 else '-zero'}-{dt}-vec",
             lambda v=v, pv=pv, dt=dt: build(
                 lambda x: jnp.pad(x, ((0, 0), (0, 2)),
                                   constant_values=NP[dt](pv)), [v], "vec"),
             mode)

# ----------------------------------------------------- realistic producers
_rng = np.random.default_rng(0)
_X = _rng.integers(0, 2**32 - 1, size=(16, 64), dtype=np.uint64).astype(np.uint32)
_XI = _X.view(np.int32)
_XF = _rng.standard_normal((16, 64)).astype(np.float32)
_XN = _XF.copy()
_XN[3, ::5] = np.nan
_XN[7, 1::7] = -np.inf


def _scan(body, init, xs):
    return lambda c0, xs_: lax.scan(body, c0, xs_), [init, xs], ()


case("real-xor-carry-u32",
     lambda: _scan(lambda c, a: (c ^ a, c), np.zeros((64,), np.uint32), _X),
     "scalar")
case("real-fnv-hash-u32",
     lambda: _scan(lambda h, x: ((h ^ x) * np.uint32(16777619), h),
                   np.full((64,), 2166136261, np.uint32), _X), "scalar")
case("real-int-mask-i32",
     lambda: _scan(lambda m, x: ((m & x) | (x & 7), m), _XI[0], _XI), "scalar")
case("real-not-xor-u32",
     lambda: _scan(lambda m, x: (~(m ^ x), m), _X[0], _X), "scalar")
case("real-lcg-u32",
     lambda: _scan(lambda s, x: (s * np.uint32(1664525) + np.uint32(1013904223)
                                 + x, s), _X[0], _X), "scalar")
case("real-int-counter-i32",
     lambda: _scan(lambda c, x: (c + (x > 0).astype(jnp.int32), c),
                   np.zeros((64,), np.int32), _XI), "scalar")
case("real-bool-mask",
     lambda: _scan(lambda m, x: ((m & (x > 0)) | ~(x < -1.0), m),
                   np.ones((64,), bool), _XF), "scalar")
case("real-bool-xor",
     lambda: _scan(lambda m, x: (m ^ (x > 0), m), np.ones((64,), bool), _XF),
     "scalar")
case("real-relu-nan",
     lambda: _scan(lambda c, x: (jax.nn.relu(c + x), c),
                   np.zeros((64,), np.float32), _XN), "scalar")
case("real-clip-nan",
     lambda: _scan(lambda c, x: (jnp.clip(c + x, -1.0, 1.0), c),
                   np.zeros((64,), np.float32), _XN), "scalar")
case("real-minmax-nan",
     lambda: _scan(lambda c, x: (jnp.minimum(jnp.maximum(c, x), 2.0), c),
                   np.zeros((64,), np.float32), _XN), "scalar")
case("real-log1p-small",
     lambda: _scan(lambda c, x: (c + jnp.log1p(x * 1e-9), c),
                   np.zeros((64,), np.float32), _XF), "scalar", ulp=2)


def _random_bits():
    def g(k):
        def body(k, _):
            k1, k2 = jax.random.split(k)
            return k1, jax.random.bits(k2, (8,))
        return lax.scan(body, k, None, length=6)[1]
    return g, [np.array(jax.random.key_data(jax.random.PRNGKey(0)),
                        np.uint32)], ()


case("real-random-bits-scan", _random_bits, "decline:op stablehlo.shift_left")


def _random_fold_in():
    def g(k, acc):
        def body(i, acc):
            return acc ^ jax.random.bits(jax.random.fold_in(
                jax.random.wrap_key_data(k), i), (8,))
        return lax.fori_loop(0, 8, body, acc)
    return g, [np.array(jax.random.key_data(jax.random.PRNGKey(1)), np.uint32),
               np.zeros((8,), np.uint32)], ()


case("real-random-fold-in-fori", _random_fold_in,
     "decline:op stablehlo.shift_right_logical")


def _hoist_xor(dt):
    v = spec(dt)

    def g(c0, A):
        def body(c, x):
            k = lax.shift_left(lax.iota(NP[dt], x.shape[0]), NP[dt](3))
            c2 = c ^ x ^ k
            return c2, c2
        return lax.scan(body, c0, A)
    return g, [v, stack(v, 4)], ()


for dt in ("u32", "i32"):
    case(f"real-hoisted-shift-xor-{dt}", lambda dt=dt: _hoist_xor(dt), "scalar")

# ------------------------------------------------------------------ AD forms
_ACTS = {
    "relu": lambda v: jnp.maximum(v, 0.0),
    "min": lambda v: jnp.minimum(v, 0.5),
    "clip": lambda v: jnp.clip(v, -1.0, 1.0),
    "maxvar": lambda v: jnp.maximum(v, v * 0.5 - 0.25),
}


def _ad_mat(act, F, nan):
    rng = np.random.default_rng(1)
    W = (rng.standard_normal((F, F)) * 0.4).astype(np.float32)
    X = rng.standard_normal((6, 4, F)).astype(np.float32)
    if nan:
        X[2, 1, 0] = np.nan
        X[4, 0, 1] = np.inf

    def loss(W, X):
        def body(h, x):
            h2 = act(h @ W + x)
            return h2, h2
        hT, ys = lax.scan(body, jnp.zeros((X.shape[1], X.shape[2]), jnp.float32),
                          X)
        return jnp.sum(ys) + jnp.sum(hT)
    return jax.value_and_grad(loss, argnums=(0, 1)), [W, X], ()


def _ad_scalar(act, nan):
    rng = np.random.default_rng(2)
    A = (rng.random((6, 4, 5)) * 0.9).astype(np.float32)
    X = rng.standard_normal((6, 4, 5)).astype(np.float32)
    if nan:
        X[2, 1, 0] = np.nan
        X[4, 0, 1] = np.inf

    def loss(A, X):
        def body(h, ax):
            h2 = act(ax[0] * h + ax[1])
            return h2, h2
        hT, ys = lax.scan(body, jnp.zeros((4, 5), jnp.float32), (A, X))
        return jnp.sum(ys) + jnp.sum(hT)
    return jax.value_and_grad(loss, argnums=(0, 1)), [A, X], ()


for an, act in _ACTS.items():
    for nan in (True, False):
        tag = "nan" if nan else "clean"
        case(f"ad-{an}-coop-{tag}", lambda act=act, nan=nan: _ad_mat(act, 8, nan),
             ["coop", "coop"], ulp=-1)
        case(f"ad-{an}-vec-{tag}", lambda act=act, nan=nan: _ad_mat(act, 3, nan),
             ["vector", "vector"], ulp=-1)
        case(f"ad-{an}-scalar-{tag}", lambda act=act, nan=nan: _ad_scalar(act, nan),
             ["scalar", "scalar"], ulp=-1)


# ------------------------------------------- bf16 accumulators (fission)
# A cross-lane weight/bias gradient accumulates outside the kernel (loop
# fission).  A bf16 carry rounds every step -- `acc = bf16(acc + dot_t)` --
# where the f32 path's one sum over all steps rounds once: 9 % off over 256
# steps.  Bit-exact vs XLA:CPU (the per-step dot rounds once, XLA's dot).


def _fission(kind, dtn):
    rng = np.random.default_rng(5)
    dt = NP[dtn]
    T, B, F = 256, 8, 8
    X = (rng.random((T, B, F)) + 0.5).astype(dt)
    Y = (rng.random((T, B, F)) + 0.5).astype(dt)

    def g(acc0, h0, X, Y):
        def body(c, xy):
            acc, h = c
            x, y = xy
            h2 = jnp.tanh(h * 0.5 + x.astype(jnp.float32))
            hb = h2.astype(x.dtype)
            if kind == "dw":
                term = jnp.einsum("bi,bj->ij", hb, y)
            else:                       # a raw bf16 reduce (jnp.sum upcasts)
                term = lax.reduce_sum(hb * y, axes=(0,))
            return (acc + term, h2), h2
        return lax.scan(body, (acc0, h0), (X, Y))
    acc0 = np.zeros((F, F) if kind == "dw" else (F,), dt)
    # the f32 tanh state and its stack: f32 transcendental rounding
    return g, [acc0, np.zeros((B, F), np.float32), X, Y], (1, 2)


def _rnn_grad(dtn, F, twice=False, B=8, seed=6):
    rng = np.random.default_rng(seed)
    dt = NP[dtn]
    T = 128
    W = (rng.standard_normal((F, F)) * 0.3).astype(dt)
    bb = (rng.standard_normal((F,)) * 0.1).astype(dt)
    XS = rng.standard_normal((T, B, F)).astype(dt)

    def loss(W, bb, XS):
        def body(h, x):
            h2 = jnp.tanh(h @ W + x + bb)
            # W used twice: jax's transpose sums the two cotangents of W
            # (`(0 + A1) + A2`) before they reach the accumulator
            return h2, (h2 @ W if twice else h2)
        _, ys = lax.scan(body, jnp.zeros((B, F), dt), XS)
        return jnp.sum(ys.astype(jnp.float32))
    return jax.value_and_grad(loss, argnums=(0, 1)), [W, bb, XS], (0,)


for dtn in ("bf16", "f32"):
    for kind in ("dw", "db"):
        case(f"acc-{kind}-{dtn}-coop", lambda kind=kind, dtn=dtn: _fission(kind, dtn),
             "coop", ulp=0 if dtn == "bf16" else -1)
    case(f"acc-rnn-grad-{dtn}-coop", lambda dtn=dtn: _rnn_grad(dtn, 8),
         ["coop", "coop"], ulp=0 if dtn == "bf16" else -1)
    case(f"acc-rnn-grad-twice-{dtn}-coop",
         lambda dtn=dtn: _rnn_grad(dtn, 8, twice=True), ["coop", "coop"],
         ulp=0 if dtn == "bf16" else -1)
    case(f"acc-rnn-grad-{dtn}-vec", lambda dtn=dtn: _rnn_grad(dtn, 3),
         ["vector", "vector"], ulp=0 if dtn == "bf16" else -1)


# A bias gradient over more than 32 batch rows: XLA:CPU does not fold a bf16
# reduce sequentially past 32 elements -- TreeReductionRewriter turns it into
# 32-wide windows (kSame-padded) and a reduce of the window sums, recursively
# (runtime/msl.cc `MslPlan::xla_cpu_reduce`).  Round 1's one sequential fold
# read, on these seed-0 coop cases, B=33 3/8 elements off (1 ULP), B=256 6/8
# (up to 5 ULP), B=1100 8/8 (up to 9) -- at B=256 worse than the pre-0.12
# f32 sum.  A raw bf16 reduce (`lax.reduce_sum`; jnp.sum would upcast) and
# jax.grad's own bias cotangent, in coop (F=8) and vector (F=3) mode.  (An
# f16 accumulator over a COMPUTED operand declines, "accumulator operand
# dtype f16"; over a direct stacked-input slice it runs the exact chain --
# the `acc16-*` cases.)
def _fission_tree(dtn, B, F, seed=13):
    rng = np.random.default_rng(seed)
    dt = NP[dtn]
    T = 64
    W = (np.eye(F) * 0.5 + 0.01).astype(np.float32)
    X = (rng.random((T, B, F)) + 0.5).astype(dt)
    Y = (rng.random((T, B, F)) - 0.3).astype(dt)

    def g(W, acc0, h0, X, Y):
        def body(c, xy):
            acc, h = c
            x, y = xy
            h2 = jnp.tanh(h @ W + x.astype(jnp.float32))
            hb = h2.astype(x.dtype)
            term = lax.reduce_sum(hb * y, axes=(0,))
            return (acc + term, h2), h2
        return lax.scan(body, (acc0, h0), (X, Y))
    return (g, [W, np.zeros((F,), dt), np.zeros((B, F), np.float32), X, Y],
            (1, 2))


# (seed 0: with F=3 a vector-mode bias has 3 elements, and the default seeds
# happened to round alike under both fold orders at B=33)
for B in (33, 64, 256, 1100):
    for h, F in (("coop", 8), ("vec", 3)):
        case(f"acc-dbtree-B{B}-bf16-{h}",
             lambda B=B, F=F: _fission_tree("bf16", B, F, seed=0), HARNESS[h])
        case(f"acc-rnn-grad-B{B}-bf16-{h}",
             lambda B=B, F=F: _rnn_grad("bf16", F, B=B, seed=0),
             [HARNESS[h]] * 2)
case("acc-dbtree-B32-bf16-coop", lambda: _fission_tree("bf16", 32, 8, seed=0),
     "coop")


# ...and over TWO reduced dims, (B, 3): per-dim windows min(d, 32), row-major
# inside a window (B=40: windows (32, 3) at offsets -12, 20; B=8: no rewrite,
# one row-major fold -- the control)
def _fission_tree2(B, F=8, seed=0):
    rng = np.random.default_rng(seed)
    T = 32
    X = (rng.random((T, B, 3, F)) + 0.5).astype(BF16)
    Y = (rng.random((T, B, 3, F)) - 0.3).astype(BF16)

    def g(acc0, h0, X, Y):
        def body(c, xy):
            acc, h = c
            x, y = xy
            h2 = jnp.tanh(h * 0.5 + x.astype(jnp.float32))
            term = lax.reduce_sum(h2.astype(x.dtype) * y, axes=(0, 1))
            return (acc + term, h2), h2
        return lax.scan(body, (acc0, h0), (X, Y))
    return (g, [np.zeros((F,), BF16), np.zeros((B, 3, F), np.float32), X, Y],
            (1, 2))


for B in (8, 40, 100):
    case(f"acc-dbtree2d-B{B}-bf16-coop", lambda B=B: _fission_tree2(B),
         "coop")


# ...over two reduced dims BOTH past 32 ((40, 40): windows 32 x 32 on each,
# two levels), and over dims (0, 2) of (B, 3, F) -- a kept dim between the
# reduced ones, so the window transpose moves it (B = 40: (32, 3, 8) windows
# at offsets -12, 20 on dim 0, one window on F)
def _fission_tree3(shape, axes, seed=0):
    rng = np.random.default_rng(seed)
    T = 16
    X = (rng.random((T,) + shape) + 0.5).astype(BF16)
    Y = (rng.random((T,) + shape) - 0.3).astype(BF16)
    kept = tuple(d for i, d in enumerate(shape) if i not in axes)

    def g(acc0, h0, X, Y):
        def body(c, xy):
            acc, h = c
            x, y = xy
            h2 = jnp.tanh(h * 0.5 + x.astype(jnp.float32))
            term = lax.reduce_sum(h2.astype(x.dtype) * y, axes=axes)
            return (acc + term, h2), h2
        return lax.scan(body, (acc0, h0), (X, Y))
    return (g, [np.zeros(kept, BF16), np.zeros(shape, np.float32), X, Y],
            (1, 2))


case("acc-dbtree2d-40x40-bf16-coop",
     lambda: _fission_tree3((40, 40, 8), (0, 1)), "coop")
case("acc-dbtree-dims02-B40-bf16-coop",
     lambda: _fission_tree3((40, 3, 8), (0, 2)), "coop")
case("acc-dbtree-dims02-B8-bf16-coop",
     lambda: _fission_tree3((8, 3, 8), (0, 2)), "coop")


# A bf16 multiply followed by a reduce is NOT a dot: every product rounds to
# bf16 and the sum rounds per partial sum.  It stays a multiply and an
# in-lane register reduce (f32 keeps the dot recognition: the control).
def _mulred(dtn, D):
    rng = np.random.default_rng(11)
    dt = NP[dtn]
    B, C, T = 4, 4, 8
    W = (rng.standard_normal((D, C)) * 0.3).astype(dt)
    X = rng.standard_normal((T, B, D)).astype(dt)

    def g(W, h0, X):
        def body(h, x):
            prod = h[:, None, :] * W[None, :, :]          # (B, D, C)
            r = lax.reduce_sum(prod, axes=(2,))           # (B, D) in dt
            h2 = jnp.tanh(r[:, :C] + x[:, :C])
            return h2, r
        return lax.scan(body, h0, X)
    return g, [W, np.full((B, C), 0.5, dt), X], () if dtn == "bf16" else (0, 1)


# (bf16: no kernel mode reduces a (B, D, C) product over C in registers, so
# the loop runs on the compiled-graph path -- exact; f32: the dot, a control)
case("mulred-matvec-bf16", lambda: _mulred("bf16", 4), "decline:vec shape")
case("mulred-matvec-f32", lambda: _mulred("f32", 4), "coop", ulp=-1)


# ------------------------------------------------- views of the loop state
# A scalar-mode state lives in ONE register per lane, and until 0.12.0 the
# scalar emitter read every use of it as that register, whatever the use's
# view: a slice, transpose or broadcast of the loop's own state read the
# lane's own element instead of another lane's -- `a + a[0]` answered 2a,
# `h + h[:, :1]` 2h, in every dtype (review round 3).  Vector and coop mode
# declined them all along (`CheckStateView`); scalar mode now does too
# (`CheckScalarStateView`).  A use that addresses the lane's own element --
# a unit reshape, a state of fewer dims broadcast over the lane space -- keeps
# the kernel, and views of pass-through carries and stacked inputs are read
# through their own strides (controls).  Dyadic values: every sum and
# product is exact, so the comparison is bit for bit.
def _dy(rng, shape, den, dt, lo=-8, hi=8):
    return (rng.integers(lo, hi, shape) / den).astype(dt)


def _sv(f, dtn="f32", shape=(8, 8), T=4, ys=None, extra=None):
    rng = np.random.default_rng(21)
    dt = NP[dtn]
    h0 = _dy(rng, shape, 8, dt)
    X = _dy(rng, (T,) + shape, 4, dt)
    if extra is None:
        def g(h0, X):
            return lax.scan(lambda h, x: (f(h, x), ys(h, x) if ys else h),
                            h0, X)
        return g, [h0, X], ()
    P = _dy(rng, extra, 4, dt)

    def g2(h0, P, X):
        def body(c, x):
            h, p = c
            return (f(h, x, p), p), h
        return lax.scan(body, (h0, P), X)
    return g2, [h0, P, X], ()


_SV_DECLINE = "decline:state carry"
for nm, f in (("col0", lambda h, x: h * 0.5 + x + h[:, :1]),
              ("collast", lambda h, x: h * 0.5 + x + h[:, -1:]),
              ("row0", lambda h, x: h * 0.5 + x + h[:1, :]),
              ("T", lambda h, x: h * 0.5 + x + h.T),
              ("elem-T", lambda h, x: h * 0.5 + x + (h * 2.0 + 1.0).T),
              ("bcast-row3", lambda h, x: h * 0.5 + x +
               jnp.broadcast_to(h[3], (8, 8)))):
    case(f"stview-{nm}-f32-map", lambda f=f: _sv(f), _SV_DECLINE)
case("stview-ys-col0-f32-map",
     lambda: _sv(lambda h, x: h * 0.5 + x, ys=lambda h, x: h[:, :1] + x),
     _SV_DECLINE)
case("stview-hlast-bf16-map",
     lambda: _sv(lambda h, x: h * 0.5 + x + h[:, -1:], "bf16", T=3),
     _SV_DECLINE)


def _sv_fori(f, a0):
    return (lambda a: lax.fori_loop(0, 6, f, a)), [a0], ()


case("stview-a0-i32-map",
     lambda: _sv_fori(lambda i, a: a + a[0], np.arange(16, dtype=np.int32)),
     _SV_DECLINE)
case("stview-a5-f32-map",
     lambda: _sv_fori(lambda i, a: a * 0.5 + a[5],
                      np.arange(16, dtype=np.float32) / 4), _SV_DECLINE)
case("stview-iplus-a0-i32-map",
     lambda: _sv_fori(lambda i, a: a * 3 + (i + a[0]),
                      np.arange(16, dtype=np.int32) * 1000), _SV_DECLINE)


def _sv_hash():
    rng = np.random.default_rng(23)
    U = np.uint32
    X = rng.integers(0, 2**32, (6, 4, 8), dtype=np.uint64).astype(U)
    return (lambda h0, X: lax.scan(
        lambda h, x: ((h ^ x) * U(16777619) ^ h[:, :1], h), h0, X),
        [np.full((4, 8), 2166136261, U), X], ())


case("stview-fnv-col0-u32-map", _sv_hash, _SV_DECLINE)


def _sv_two(f, s0):
    rng = np.random.default_rng(24)
    h0, X = _dy(rng, (8, 8), 8, np.float32), _dy(rng, (5, 8, 8), 4, np.float32)

    def g(c0, X):
        def body(c, x):
            h, v = c
            return f(h, v, x), h
        return lax.scan(body, c0, X)
    return g, [(h0, s0), X], ()


# a second state of fewer dims, read through a view of the first: declines
# (the (8,) row case was NONDETERMINISTIC on the old binaries: eight lanes of
# the (8, 8) space each stored their own value into one element of the (8,)
# state -- right on one run, 8/8 wrong on another; the rank-0 one was wrong)
case("stview-vec-from-row0-f32-map",
     lambda: _sv_two(lambda h, v, x: (h * 0.5 + x, v * 0.5 + h[0]),
                     np.arange(8, dtype=np.float32) / 4), _SV_DECLINE)
case("stview-rank0-from-h-f32-map",
     lambda: _sv_two(lambda h, s, x: (h * 0.5 + x, s * 0.5 + h[2, 3]),
                     np.float32(2.0)), _SV_DECLINE)
# controls: uses that ARE the lane's own element keep the kernel
case("stview-ok-reshape-f32-map",
     lambda: _sv(lambda h, x: h * 0.5 + x + h.reshape(8, 1, 8).reshape(8, 8)),
     "scalar")
case("stview-ok-self-f32-map", lambda: _sv(lambda h, x: h * 0.5 + x + h),
     "scalar")
case("stview-ok-vec-state-f32-map",
     lambda: _sv_two(lambda h, v, x: (h * 0.5 + x + v, v * 0.5 + x[0]),
                     np.arange(8, dtype=np.float32) / 4), "scalar")
case("stview-ok-rank0-state-f32-map",
     lambda: _sv_two(lambda h, s, x: (h * 0.5 + x + s, s * 0.5 + 1.0),
                     np.float32(2.0)), "scalar")
for nm, f in (("pt-col0", lambda h, x, p: h * 0.5 + x + p[:, :1]),
              ("pt-T", lambda h, x, p: h * 0.5 + x + p.T),
              ("pt-row3", lambda h, x, p: h * 0.5 + x + p[3:4, :])):
    case(f"stview-ok-{nm}-f32-map", lambda f=f: _sv(f, extra=(8, 8)),
         "scalar")
for nm, f in (("xs-T", lambda h, x: h * 0.5 + x.T),
              ("xs-col0", lambda h, x: h * 0.5 + x[:, :1])):
    case(f"stview-ok-{nm}-f32-map", lambda f=f: _sv(f), "scalar")


# ------------------------------------------------ one weight at two views
# The coop emitter shares a dot between uses with the same data and weight
# WINDOW (residual copies differ by unit dims).  Until 0.12.0 the window key
# had the weight's offset and shape but not its strides: `h @ W` and
# `h @ W.T` -- a square weight read at two views -- both answered the first
# dot's value.  Vector mode never shared them (the controls).  Integer-valued
# weights and dyadic states: every dot is exact.
def _wv(f, F, B=2, dtn="f32", T=3, ys=None):
    rng = np.random.default_rng(25)
    dt = NP[dtn]
    W = rng.integers(-1, 2, (F, F)).astype(dt)
    h0 = _dy(rng, (B, F), 2, dt, -2, 2)
    X = _dy(rng, (T, B, F), 2, dt, -2, 2)

    def g(W, h0, X):
        return lax.scan(lambda h, x: (f(h, x, W),
                                      ys(h, x, W) if ys else h), h0, X)
    return g, [W, h0, X], ()


_WWT = lambda h, x, W: (h @ W) * 0.25 + (h @ W.T) * 0.125 + x  # noqa: E731
_WTW = lambda h, x, W: (h @ W.T) * 0.25 + (h @ W) * 0.125 + x  # noqa: E731
for h, F in (("coop", 8), ("vec", 3)):
    case(f"wview-W-WT-f32-{h}", lambda F=F: _wv(_WWT, F), HARNESS[h])
    case(f"wview-WT-W-f32-{h}", lambda F=F: _wv(_WTW, F), HARNESS[h])
    case(f"wview-ys-WT-f32-{h}",
         lambda F=F: _wv(lambda h, x, W: (h @ W) * 0.25 + x, F,
                         ys=lambda h, x, W: h @ W.T), HARNESS[h])
case("wview-W-WT-bf16-coop", lambda: _wv(_WWT, 8, dtn="bf16", T=2), "coop")
case("wview-W-WT-f32-coop16", lambda: _wv(_WWT, 16, T=2), "coop")


# ------------------------------------------------- views of a register reduce
# The vector emitter computes a register reduce from its OPERAND's lane
# layout, whatever the result's own shape says.  A transpose of the result
# across lane dims, or a broadcast that put a dim on another lane coordinate,
# kept the SIZES and lost the rest: on a (4, 4) lane space `sum(x, -1).T`
# read `sum(x, -1)`, and a reduce of a (4, 3) read broadcast as
# `s[:, None, None]` read the read's own lane coordinate (1) where the
# program indexes 0.  `Sym::rmap` carries which operand dim each result dim
# is, and `CheckRedRegView` declines a mismatch; a broadcast that keeps the
# dims where they are stays a kernel (controls).
def _rv(f, ys=None):
    rng = np.random.default_rng(26)
    W = (np.eye(3) * 0.5).astype(np.float32)
    h0 = _dy(rng, (4, 4, 3), 4, np.float32)
    X = _dy(rng, (5, 4, 4, 3), 4, np.float32)
    X1 = _dy(rng, (5, 4, 3), 4, np.float32)

    def g(W, h0, X, X1):
        def body(h, xs):
            x, x1 = xs
            return f(h, x, x1, W), (ys(h, x, x1, W) if ys else h)
        return lax.scan(body, h0, (X, X1))
    return g, [W, h0, X, X1], ()


_RV_DECLINE = "decline:register reduce viewed"
for nm, f, mode in (
        ("same", lambda h, x, x1, W: h @ W + x + jnp.sum(x, -1)[..., None],
         "vector"),
        ("trail", lambda h, x, x1, W: h @ W + x + jnp.sum(x1, -1)[None, :, None],
         "vector"),
        ("T", lambda h, x, x1, W: h @ W + x + jnp.sum(x, -1).T[..., None],
         _RV_DECLINE),
        ("T-keepdims", lambda h, x, x1, W: h @ W + x + jnp.swapaxes(
            jnp.sum(x, -1, keepdims=True), 0, 1), _RV_DECLINE),
        ("lead", lambda h, x, x1, W: h @ W + x + jnp.sum(x1, -1)[:, None, None],
         _RV_DECLINE),
        ("h-T", lambda h, x, x1, W: h @ W + x +
         jnp.sum(h @ W, -1).T[..., None], _RV_DECLINE)):
    case(f"rrview-{nm}-f32-vec", lambda f=f: _rv(f), mode)
case("rrview-ys-T-f32-vec",
     lambda: _rv(lambda h, x, x1, W: h @ W + x,
                 ys=lambda h, x, x1, W: jnp.sum(x, -1).T), _RV_DECLINE)


# ------------------------------------------- review round 4: views, by node
# Every emitter computes a value at the lane its own layout puts it on, so a
# view the analyzer records on a node -- a transpose or a broadcast of a DOT
# (its roles), interior unit dims of a coop value (its lane coordinates), the
# axis of an iota, a broadcast of a static-index update stack (its parts) --
# must still sit there, or the kernel computes another element.  Each group
# below was WRONG (`stackunit`: crashed the planner) on the pre-fix binary
# and on round 3's (r3d), with METALJAX_MSL=0 exact; the controls are the
# neighbouring forms that were right.  Two cases pin the MODE of a kernel
# admitted now and were right by value on every old binary:
# `unitlane-state-mid-f32-coop` / `-coop8b` (a vector kernel or the
# compiled-graph path there; they fail the old binaries on the mode
# assertion only).  By value: 59 round-4 cases wrong or crashing on r3d,
# 60 on main.  Integer weights and dyadic states: bit for bit.
def _ri(rng, shape, lo=-2, hi=3, dt=np.float32):
    return rng.integers(lo, hi, shape).astype(dt)


def _dv(body, F, B, T=3, dtn="f32", seed=41, square=False, xshape=None):
    """scan(body) over a (B, F) state (B = F when `square`), weight W (F, F),
    per-step input of `xshape` (default (B, F)); body(h, x, W) -> (h', y)."""
    rng = np.random.default_rng(seed)
    dt = NP[dtn]
    B = F if square else B
    W = _ri(rng, (F, F), -1, 2, dt)
    h0 = _ri(rng, (B, F), dt=dt)
    X = _ri(rng, (T,) + (xshape(B, F) if xshape else (B, F)), dt=dt)

    def g(W, h0, X):
        return lax.scan(lambda h, x: body(h, x, W), h0, X)
    return g, [W, h0, X], ()


# dot results under a transpose (`TransposeSym` permutes the roles; the coop
# emitter ignored them and computed `h @ W`) and under a broadcast between
# lane dims (`Broadcasted` inserts a kOne dim; both emitters read the data's
# own lane coordinate) -- `CheckDotView`.  F = 32 takes coop directly (no
# vector retry), so its narration is the coop check's own.
_DOTV = {
    "T-state": lambda h, x, W: ((h @ W).T * 0.5 + x, h),
    "T-ys": lambda h, x, W: ((h @ W) * 0.5 + x, (h @ W).T),
    "T-both": lambda h, x, W: ((h @ W) * 0.25 + (h @ W).T * 0.25 + x, h),
    "T-elem": lambda h, x, W: (jnp.tanh((h @ W).T * 0.0) + (h @ W).T * 0.5 + x,
                               h),
}
for nm, f in _DOTV.items():
    for h, F in (("coop", 8), ("coop16", 16), ("coop32", 32)):
        case(f"dotview-{nm}-f32-{h}",
             lambda f=f, F=F: _dv(f, F, 0, square=True),
             "decline:dot output reg dim not last" if F < 32 else
             "decline:dot viewed as")
case("dotview-T-state-bf16-coop",
     lambda: _dv(_DOTV["T-state"], 8, 0, T=2, dtn="bf16", square=True),
     "decline:dot output reg dim not last")
def _dv3(F=8, A=4, swap=True, seed=42):
    """A (A, A, F) state: `swapaxes(h @ W, 0, 1)` permutes two lane dims."""
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (A, A, F))
    X = _ri(rng, (3, A, A, F))

    def g(W, h0, X):
        def body(h, x):
            y = h @ W
            return (jnp.swapaxes(y, 0, 1) if swap else y) * 0.5 + x, h
        return lax.scan(body, h0, X)
    return g, [W, h0, X], ()


case("dotview-swap01-f32-coop", lambda: _dv3(),
     "decline:dot output lane dims permuted")


def _bid(mul, F, B, dims, seed=43):
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    X = _ri(rng, (3, B, F))
    X2 = _ri(rng, (3, B, B, F))

    def g(W, h0, X, X2):
        def body(h, xs):
            x, x2 = xs
            y = lax.broadcast_in_dim(h @ W, (B, B, F), dims)
            return (h @ W) * 0.5 + x, (y * x2 if mul else y)
        return lax.scan(body, h0, (X, X2))
    return g, [W, h0, X, X2], ()


for h, F, B, want in (("vec", 3, 4, "decline:dot viewed as"),
                      ("coop", 8, 2, "decline:dot viewed as"),
                      ("coop8b", 8, 8, "decline:dot data register width"),
                      ("coop32", 32, 2, "decline:dot viewed as")):
    case(f"dotview-bidmid-f32-{h}", lambda F=F, B=B: _bid(False, F, B, (0, 2)),
         want)
    case(f"dotview-bidmid-mul-f32-{h}",
         lambda F=F, B=B: _bid(True, F, B, (0, 2)), want)
case("dotview-bidtrail-f32-coop8b",
     lambda: _dv(lambda h, x, W: ((h @ W) * 0.5 + x,
                                  lax.broadcast_in_dim(h @ W, (8, 8, 8), (0, 1))),
                 8, 8), "decline:dot viewed as")


def _dv_ad(F, seed=44):
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2) * 0.5
    h0 = _ri(rng, (F, F)) * 0.25
    X = _ri(rng, (3, F, F)) * 0.25

    def loss(W, h0, X):
        hT, ys = lax.scan(lambda h, x: ((h @ W).T * 0.25 + x, h), h0, X)
        return jnp.sum(hT * hT) + jnp.sum(ys)
    return jax.grad(loss, argnums=(0, 1, 2)), [W, h0, X], ()


case("dotview-adT-f32-coop", lambda: _dv_ad(8),
     "decline:dot output reg dim not last")


# a batched dot (weight indexed by a lane dim) whose data has an interior
# unit dim: the weight's lane index aligned the data WITHOUT dropping it
# (`c0` where the data sits on `c1` of the (4, 4) space a (4, 1, 3) state
# makes) -- the emitter now takes `VecLanePos`.
def _batched_unit(F=3, B=4, seed=45):
    rng = np.random.default_rng(seed)
    Wb = _ri(rng, (B, F, F), -1, 2)
    h0 = _ri(rng, (B, 1, F))
    X = _ri(rng, (3, B, 1, F))

    def g(Wb, h0, X):
        return lax.scan(lambda h, x: (jnp.einsum("bjf,bfg->bjg", h, Wb) * 0.5
                                      + x, h), h0, X)
    return g, [Wb, h0, X], ()


case("dotview-batched-unitdata-f32-vec", _batched_unit, "vector")
# controls: views the emitters did place right
case("dotview-ok-T-state-f32-vec",
     lambda: _dv(_DOTV["T-state"], 3, 0, square=True),
     "decline:dot output reg dim not last")
case("dotview-ok-noT-f32-coop",
     lambda: _dv(lambda h, x, W: ((h @ W) * 0.5 + x, h), 8, 0, square=True),
     "coop")
case("dotview-ok-noswap-f32-coop", lambda: _dv3(swap=False), "coop")
for h, F, B, want in (("vec", 3, 4, "vector"), ("coop", 8, 2, "coop")):
    case(f"dotview-ok-bidlead-f32-{h}",
         lambda F=F, B=B: _bid(True, F, B, (1, 2)), want)


def _bid_kne(F=3, B=4, seed=43):
    """broadcast_in_dim between lane dims with an inserted size != B: the
    lane spaces do not broadcast, a decline on every binary."""
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    X = _ri(rng, (3, B, F))
    X3 = _ri(rng, (3, B, B + 1, F))

    def g(W, h0, X, X3):
        def body(h, xs):
            x, x3 = xs
            return ((h @ W) * 0.5 + x, lax.broadcast_in_dim(
                h @ W, (B, B + 1, F), (0, 2)) * x3)
        return lax.scan(body, h0, (X, X3))
    return g, [W, h0, X, X3], ()


case("dotview-ok-bidmid-KneB-f32-vec", _bid_kne, "decline:broadcast")


# coop lane spaces and interior unit dims: `CoopOff` kept unit dims in place
# and Bshape made a (B, B) space of a stacked `[:, None, :]` value beside a
# (B, F) state -- the state and every dot on lane 1, the stacked write on
# lane 0, several threadgroups writing each element with different values.
# Unit dims are dropped now as in vector mode; the cells keep their coop
# kernels (a (B, 1, F) state is one too now -- it took vector mode before).
_UNIT = {
    "ys-hn-mid": lambda h, x, W: ((h @ W) * 0.5 + x,
                                  ((h @ W) * 0.5 + x)[:, None, :]),
    "ys-elem-mid": lambda h, x, W: ((h @ W) * 0.5 + x,
                                    (h * 2.0 + x)[:, None, :]),
    "ys-dot-mid": lambda h, x, W: ((h @ W) * 0.5 + x, (h @ W + x)[:, None, :]),
    "ys-two-mid": lambda h, x, W: ((h @ W) * 0.5 + x,
                                   ((h @ W) + x)[:, None, None, :]),
    "ys-dotonly-mid": lambda h, x, W: ((h @ W) * 0.5 + x, (h @ W)[:, None, :]),
}
for nm, f in _UNIT.items():
    for h, F, B in (("coop", 8, 2), ("coop4b", 8, 4), ("coop16", 16, 3)):
        case(f"unitlane-{nm}-f32-{h}", lambda f=f, F=F, B=B: _dv(f, F, B),
             "coop")
case("unitlane-ys-hn-mid-bf16-coop",
     lambda: _dv(_UNIT["ys-hn-mid"], 8, 2, T=2, dtn="bf16"), "coop")
def _unit_state(F, B, seed=46):
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, 1, F))
    X = _ri(rng, (3, B, F))

    def g(W, h0, X):
        return lax.scan(lambda h, x: ((h @ W) * 0.5 + x[:, None, :],
                                      h[:, 0, :] * 2.0), h0, X)
    return g, [W, h0, X], ()


for h, F, B in (("coop", 8, 2), ("coop8b", 8, 8)):
    case(f"unitlane-state-mid-f32-{h}", lambda F=F, B=B: _unit_state(F, B),
         "coop")
# controls
for nm, f in (("ys-lead", lambda h, x, W: ((h @ W) * 0.5 + x,
                                           ((h @ W) * 0.5 + x)[None])),
              ("ys-x-mid", lambda h, x, W: ((h @ W) * 0.5 + x,
                                            (x * 2.0)[:, None, :]))):
    case(f"unitlane-ok-{nm}-f32-coop", lambda f=f: _dv(f, 8, 2), "coop")
case("unitlane-ok-ys-hn-mid-f32-vec",
     lambda: _dv(_UNIT["ys-hn-mid"], 3, 4), "vector")
case("unitlane-ok-xs-mid-f32-coop",
     lambda: _dv(lambda h, x, W: ((h @ W) * 0.5 + x[:, 0, :], h), 8, 2,
                 xshape=lambda B, F: (B, 1, F)), "coop")


# vector-mode iota with interior unit dims: the emitter aligned the iota's
# axis without dropping them, on a (B, B) space (lane 0 where every other
# value sits on lane 1) -- now `VecLanePos`.
def _io(ysf, F=3, B=4, seed=47):
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    X = _ri(rng, (3, B, F))

    def g(W, h0, X):
        def body(h, x):
            hn = h @ W * 0.5 + x
            return hn, ysf(hn, B, F)
        return lax.scan(body, h0, X)
    return g, [W, h0, X], ()


_F32 = jnp.float32
_IOTA = {
    "arangeB-unit-ys": lambda hn, B, F: (hn + jnp.arange(B, dtype=_F32)[:, None])
    [:, None, :],
    "B1F-ax0": lambda hn, B, F: hn[:, None, :] + lax.broadcasted_iota(
        _F32, (B, 1, F), 0),
    "B11F-ax0": lambda hn, B, F: hn[:, None, None, :] + lax.broadcasted_iota(
        _F32, (B, 1, 1, F), 0),
}
for nm, f in _IOTA.items():
    for F, B in ((3, 4), (3, 5)):
        case(f"iotalane-{nm}-f32-F{F}B{B}", lambda f=f, F=F, B=B: _io(f, F, B),
             "vector")
case("iotalane-B11F-ax0-f32-F4B4", lambda: _io(_IOTA["B11F-ax0"], 4, 4),
     "vector")
# controls
for nm, f in (
        ("arangeB", lambda hn, B, F: hn + jnp.arange(B, dtype=_F32)[:, None]),
        ("arangeB-lead-ys", lambda hn, B, F: (hn + jnp.arange(
            B, dtype=_F32)[:, None])[None]),
        ("arangeF-unit-ys", lambda hn, B, F: (hn + jnp.arange(
            F, dtype=_F32))[:, None, :]),
        ("B1F-ax2", lambda hn, B, F: hn[:, None, :] + lax.broadcasted_iota(
            _F32, (B, 1, F), 2))):
    case(f"iotalane-ok-{nm}-f32-F3B4", lambda f=f: _io(f), "vector")


# one source as a transposed dot weight AND a per-step row read: the launch
# replaced the source with the weight-layout copy for every use, so the row
# came out of the transposed matrix.  A while_loop's counter-indexed
# dynamic_slice is affine there (fori_loop / scan clamp it and decline).
def _wn(f, F, B, dtn="f32", seed=48):
    rng = np.random.default_rng(seed)
    dt = NP[dtn]
    M = _ri(rng, (F, F), -1, 2, dt)
    h0 = _ri(rng, (B, F), dt=dt)
    T = min(F, 5)

    def rd(M, i):
        return lax.dynamic_slice(M, (i, 0), (1, M.shape[1]),
                                 allow_negative_indices=False)[0]

    def g(M, h0):
        return lax.while_loop(lambda c: c[0] < T,
                              lambda c: (c[0] + 1, f(c[0], c[1], M, rd)),
                              (jnp.int32(0), h0))[1]
    return g, [M, h0], ()


_WN = {
    "MT+row": lambda i, h, M, rd: (h @ M.T) * 0.5 + rd(M, i),
    "MT+M+row": lambda i, h, M, rd: (h @ M.T) * 0.25 + (h @ M) * 0.25
    + rd(M, i),
}
for h, F, B in (("coop", 8, 2), ("vec", 3, 4), ("coop16", 16, 3)):
    case(f"wnormrd-MT+row-f32-{h}", lambda F=F, B=B: _wn(_WN["MT+row"], F, B),
         "vector" if h == "vec" else "coop")
for h, F, B in (("coop", 8, 2), ("vec", 3, 4)):
    case(f"wnormrd-MT+row-bf16-{h}",
         lambda F=F, B=B: _wn(_WN["MT+row"], F, B, "bf16"),
         "coop" if h == "coop" else "vector")
# two layouts of one source are never normalized; this one was wrong on main
# only through round 3's coop CSE fix (one weight at two views)
case("wnormrd-MT+M+row-f32-coop", lambda: _wn(_WN["MT+M+row"], 8, 2), "coop")
# controls
for nm, f, want in (
        ("M+row", lambda i, h, M, rd: (h @ M) * 0.5 + rd(M, i), "coop"),
        ("MT-only", lambda i, h, M, rd: (h @ M.T) * 0.5 + 1.0, "coop"),
        ("row-only", lambda i, h, M, rd: h * 0.5 + rd(M, i), "scalar")):
    case(f"wnormrd-ok-{nm}-f32-coop", lambda f=f: _wn(f, 8, 2), want)


# a static-index update stack (`dynamic_update_slice` at constant offsets:
# what an unrolled inner loop leaves) under `broadcast_in_dim`: the parts
# kept their shape whatever the broadcast did -- a dim inserted in front of
# the stack axis was written at index 0 only, one after it shifted the
# strides, and a unit dim inserted inside the stack crashed the planner (a
# bus error; its own group `stackunit`, so a crash cannot take the others
# with it).  The parts are broadcast with the stack now.
def _st(ysf, F, B, seed=49):
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    X = _ri(rng, (3, B, F))
    DUS = lax.dynamic_update_slice

    def g(W, h0, X):
        def body(h, x):
            hn = h @ W * 0.5 + x
            buf = jnp.zeros((2, B, F), jnp.float32)
            buf = DUS(buf, hn[None], (0, 0, 0))
            buf = DUS(buf, (hn * 2.0 + x)[None], (1, 0, 0))
            return hn, ysf(buf, B, F)
        return lax.scan(body, h0, X)
    return g, [W, h0, X], ()


for h, F, B in (("vec", 3, 4), ("vec8", 8, 2)):
    case(f"stackview-bidmid-f32-{h}",
         lambda F=F, B=B: _st(lambda s, B, F: lax.broadcast_in_dim(
             s, (2, 3, B, F), (0, 2, 3)), F, B), "vector")
    case(f"stackview-bidlead-f32-{h}",
         lambda F=F, B=B: _st(lambda s, B, F: lax.broadcast_in_dim(
             s, (3, 2, B, F), (1, 2, 3)), F, B), "decline:vec shape")
    case(f"stackunit-mid-f32-{h}",
         lambda F=F, B=B: _st(lambda s, B, F: s[:, :, None, :], F, B),
         "vector")
case("stackview-ok-plain-f32-vec", lambda: _st(lambda s, B, F: s, 3, 4),
     "vector")


# ------------------------------ review round 5: counter-indexed rows, ints
# A while_loop's dynamic_slice / dynamic_update_slice with
# `allow_negative_indices=False` (a public jax kwarg; raw StableHLO from other
# frontends spells the same) has an index AFFINE in the counter, which
# msl_scan admits -- and the kernels addressed row `a*i + b` as it is, where
# XLA clamps the start into range: past the end, negative, reversed, strided
# and constant indices read and wrote other rows (or outside the buffer),
# and a write that did not visit every row left the rest as whatever the
# fresh output buffer held instead of the carry's init (0.0 for XLA:CPU's
# -7.0, every index in range).  Now every counter-indexed row must stay in
# range over the whole loop and a write must cover every row of its carry
# (else the loop declines: `CounterRows`, metal_msl.cc), and a STATIC start
# is clamped as XLA clamps it (the kernel kept).  A dynamic_slice of a VIEW
# of the buffer (transposed, row-sliced, broadcast) read the buffer's own
# row (round 5's audit) and declines too.  Each group's non-`ok` cases were
# wrong on the pre-fix binary and on round 4's (r4d), METALJAX_MSL=0 exact;
# integer weights and dyadic states, bit for bit.  (jax's own spellings --
# the default `allow_negative_indices=True`, fori_loop-as-scan, `.at[]`,
# jnp indexing -- clamp or wrap the index first, which is not affine and
# declines before any of this.)
_BDIMS = {"map": (3, 2), "vec": (3, 4), "coop": (8, 2)}


def _bd(kind, ix, mode, lo=0, T=4, n=6, seed=50):
    """A while_loop over i in [lo, lo + T) (the counter a carry, so the index
    stays affine) whose (B, F) state reads row ix(i) of an (n, F) buffer
    ("read"), or writes its new value at row ix(i) of an (n, B, F) carry
    initialized to -7 ("write")."""
    F, B = _BDIMS[mode]
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    M = _ri(rng, (n, F), -4, 5)
    h0 = _ri(rng, (B, F))

    def cell(h, W):
        return h * 0.5 if mode == "map" else (h @ W) * 0.5

    def loop(body, init):
        return lax.while_loop(lambda c: c[0] < lo + T,
                              lambda c: (c[0] + 1,) + body(c[0], *c[1:]),
                              (jnp.int32(lo),) + init)[1:]

    if kind == "read":
        def g(W, M, h0):
            return loop(lambda i, h: (cell(h, W) + lax.dynamic_slice(
                M, (ix(i), 0), (1, F), allow_negative_indices=False)[0],),
                (h0,))
        return g, [W, M, h0], ()

    def g(W, h0):
        def body(i, h, ys):
            hn = cell(h, W) + 1.0
            return hn, lax.dynamic_update_slice(
                ys, hn[None], (ix(i), 0, 0), allow_negative_indices=False)
        return loop(body, (h0, jnp.full((n,) + h0.shape, -7.0, jnp.float32)))
    return g, [W, h0], ()


_RD = "decline:dynamic_slice index"
_WI = "decline:dynamic_update_slice index"
_WR = "decline:dynamic_update_slice rows"
# (name, kind, index, lo, n, expected) with T = 4 trips
_BOUNDS = (
    ("read-past", "read", lambda i: i + 3, 0, 6, _RD),        # rows 3..6
    ("read-neg", "read", lambda i: i - 2, 0, 6, _RD),         # -2..1
    ("read-rev", "read", lambda i: 7 - i, 0, 6, _RD),         # 7..4
    ("read-x2", "read", lambda i: 2 * i, 0, 6, _RD),          # 0,2,4,6
    ("read-start", "read", lambda i: i, 3, 6, _RD),           # 3..6
    ("read-const", "read", lambda i: i * 0 + 6, 0, 6, None),  # clamps to 5
    ("write-part", "write", lambda i: i, 0, 6, _WR),          # 0..3 of 6
    ("write-past", "write", lambda i: i + 3, 0, 6, _WI),
    ("write-neg", "write", lambda i: i - 2, 0, 6, _WI),
    ("write-rev", "write", lambda i: 5 - i, 0, 6, _WR),       # 5..2 of 6
    ("write-x2", "write", lambda i: 2 * i, 0, 6, _WI),        # ..6 of 6
    ("write-x2in", "write", lambda i: 2 * i, 0, 8, _WR),      # 0,2,4,6 of 8
    ("write-start", "write", lambda i: i, 2, 4, _WI),         # 2..5 of 4
    ("write-startpart", "write", lambda i: i, 2, 6, _WR),     # 2..5 of 6
    ("write-const", "write", lambda i: i * 0 + 1, 0, 6, _WR),
    ("write-constoob", "write", lambda i: i * 0 + 6, 0, 6, _WI),
    # controls: in range (and, for a write, every row)
    ("ok-read-zero", "read", lambda i: i, 0, 6, None),
    ("ok-read-max", "read", lambda i: i + 2, 0, 6, None),
    ("ok-read-revin", "read", lambda i: 5 - i, 0, 6, None),
    ("ok-read-startin", "read", lambda i: i, 2, 6, None),
    ("ok-read-constin", "read", lambda i: i * 0 + 5, 0, 6, None),
    ("ok-write-full", "write", lambda i: i, 0, 4, None),
    ("ok-write-fullrev", "write", lambda i: 3 - i, 0, 4, None),
    ("ok-write-fullstart", "write", lambda i: i - 2, 2, 4, None),
    ("ok-write-dim1", "write", lambda i: i * 0, 0, 1, None),
)
for nm, kind, ix, lo, n, want in _BOUNDS:
    for h in _BDIMS:
        case(f"bounds-{nm}-f32-{h}",
             lambda kind=kind, ix=ix, h=h, lo=lo, n=n: _bd(kind, ix, h, lo,
                                                          n=n),
             want or HARNESS[h])


# dynamic_slice of a view of the buffer: the read leaf addressed row i of
# the buffer itself (`i * numel(row)`) and dropped the view's strides and
# offset -- M.T read M's row, M[1:] read row i instead of i + 1, a
# broadcast row read the whole matrix.  A contiguous reshape of the whole
# buffer is that layout (the control).
def _bv(view, mode, square=False, seed=53):
    F, B = _BDIMS[mode]
    rng = np.random.default_rng(seed)
    n = F + 2
    W = _ri(rng, (F, F), -1, 2)
    M = _ri(rng, (F, F) if square else (n, F), -4, 5)
    h0 = _ri(rng, (B, F))

    def cell(h, W):
        return h * 0.5 if mode == "map" else (h @ W) * 0.5

    def g(W, M, h0):
        return lax.while_loop(
            lambda c: c[0] < 3,
            lambda c: (c[0] + 1, cell(c[1], W) + lax.dynamic_slice(
                view(M), (c[0], 0), (1, F), allow_negative_indices=False)[0]),
            (jnp.int32(0), h0))[1]
    return g, [W, M, h0], ()


for h in _BDIMS:
    for nm, view, sq in (("T", lambda M: M.T, True),
                         ("rows1", lambda M: M[1:], False),
                         ("bcast", lambda M: jnp.broadcast_to(M[1], M.shape),
                          False)):
        case(f"bview-{nm}-f32-{h}", lambda view=view, h=h, sq=sq: _bv(
            view, h, sq), "decline:dynamic_slice of a view")
    case(f"bview-ok-reshape-f32-{h}", lambda h=h: _bv(
        lambda M: M.reshape(M.shape[0], 1, M.shape[1])[:, 0, :], h), HARNESS[h])


# a static-index update stack (the DUS chain an unrolled inner loop leaves)
# written and read at a constant start past the end: XLA clamps it onto the
# last row.  The read went to the stack's base (zeros) instead of the part
# written there; the write (`oob-write`, `big`) was a part nobody read, and
# the body declined ("partial stack write") -- right by value, so those two
# pin the mode of a kernel admitted now, as `unitlane-state-mid` does.
def _sc(k1, kr, F=3, B=4, seed=54):
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    X = _ri(rng, (3, B, F))

    def g(W, h0, X):
        def body(h, x):
            hn = h @ W * 0.5 + x
            buf = jnp.zeros((2, B, F), jnp.float32)
            buf = lax.dynamic_update_slice(buf, hn[None], (0, 0, 0))
            buf = lax.dynamic_update_slice(buf, (hn * 2.0 + x)[None],
                                           (k1, 0, 0))
            rd = lax.dynamic_slice(buf, (kr, 0, 0), (1, B, F))[0]
            return hn + rd * 0.25, buf
        return lax.scan(body, h0, X)
    return g, [W, h0, X], ()


for nm, k1, kr in (("oob-read", 1, 9), ("oob-write", 5, 1),
                   ("big", 2**30, 2**30), ("ok-in", 1, 1)):
    case(f"stackclamp-{nm}-f32-vec", lambda k1=k1, kr=kr: _sc(k1, kr),
         "vector")


# ------------------------------ review round 6
# (a) A window over a static-index stack -- the DUS chain an unrolled inner
# loop leaves, jax's own nested `lax.scan` included -- that is not one whole
# written row (two rows, a column or batch window, a clamped multi-row
# start) was sliced from the stack's BASE, the init, where the program wrote
# (`lax.dynamic_slice_in_dim(ys, 0, 2)` of an inner scan's ys: zeros for
# 0.5, 1.0, -0.25, ...).  It declines now; one written row and an unwritten
# row (the base) keep the kernel.  Wrong on the pre-fix binary too.
_SDIMS = {"map": (4, 2), "vec": (4, 4), "coop": (8, 2)}


def _sw(rd, mode, build="dus", state=False, rows=2, seed=60):
    F, B = _SDIMS[mode]
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    X = _ri(rng, (3, B, F))
    h0 = _ri(rng, (B, F))

    def cell(h, W):
        return h * 0.5 if mode == "map" else jnp.maximum(h @ W, 0.0) * 0.5

    def stack(hn):
        if build == "scan":     # jax's own nested scan: 3 rows
            def ib(c, k):
                c2 = c * 0.5 + k
                return c2, c2
            return lax.scan(ib, hn, jnp.arange(3, dtype=jnp.float32))[1]
        if build == "fori":     # an unrolled fori_loop's update chain
            def inner(j, z):
                return lax.dynamic_update_index_in_dim(
                    z, hn * (j + 1.0), j, 0, allow_negative_indices=False)
            return lax.fori_loop(0, 2, inner,
                                 jnp.zeros((2, B, F), jnp.float32))
        z = jnp.full((rows, B, F), -7.0, jnp.float32)
        z = lax.dynamic_update_slice(z, hn[None], (0, 0, 0))
        return lax.dynamic_update_slice(z, (hn * 2.0 + 1.0)[None], (1, 0, 0))

    def g(W, h0, X):
        def body(h, x):
            hn = cell(h, W) + x
            w = rd(stack(hn), B, F)
            if state:   # the window also feeds the carried state
                hn = hn + jnp.broadcast_to(
                    w.reshape(-1, w.shape[-1])[:1, :1], hn.shape) * 0.25
            return hn, w
        return lax.scan(body, h0, X)
    return g, [W, h0, X], ()


_WS = "decline:window over written stack rows"
# (name, build, rows, read, expected); every non-ok read overlaps a part
_SWIN = (
    ("rows01", "dus", 2,
     lambda z, B, F: lax.dynamic_slice(z, (0, 0, 0), (2, B, F)), _WS),
    ("rows01sum", "dus", 2, lambda z, B, F: (lambda w: w[0] + w[1])(
        lax.dynamic_slice(z, (0, 0, 0), (2, B, F))), _WS),
    ("row1cols", "dus", 2,
     lambda z, B, F: lax.dynamic_slice(z, (1, 0, 0), (1, B, F - 1)), _WS),
    ("row1colsoff", "dus", 2,
     lambda z, B, F: lax.dynamic_slice(z, (1, 0, 1), (1, B, F - 1)), _WS),
    ("row0b0", "dus", 2,
     lambda z, B, F: lax.dynamic_slice(z, (0, 0, 0), (1, 1, F)), _WS),
    ("clamped2", "dus", 2,
     lambda z, B, F: lax.dynamic_slice(z, (5, 0, 0), (2, B, F)), _WS),
    ("fori-rows01", "fori", 2,
     lambda z, B, F: lax.dynamic_slice(z, (0, 0, 0), (2, B, F)), _WS),
    ("scan-tworows", "scan", 3,
     lambda z, B, F: lax.dynamic_slice_in_dim(z, 0, 2, axis=0), _WS),
    ("scan-rowcols", "scan", 3,
     lambda z, B, F: lax.dynamic_slice(z, (1, 0, 0), (1, B, F - 1)), _WS),
    # controls: one whole written row (the part), an unwritten row (the base)
    ("ok-row1", "dus", 2,
     lambda z, B, F: lax.dynamic_slice(z, (1, 0, 0), (1, B, F)), None),
    ("ok-untouched", "dus", 3,
     lambda z, B, F: lax.dynamic_slice(z, (2, 0, 0), (1, B, F)), None),
    ("ok-scan-row", "scan", 3,
     lambda z, B, F: lax.dynamic_index_in_dim(z, 1, 0, keepdims=True), None),
)
# jax's nested scan (`scan-*`): the outer body declines, and the inner
# scan, run on its own, takes its own scalar kernel.  The `-state` variants
# also feed the window into the carried state; of the controls only the
# unwritten row keeps a kernel that way (one written row read into the state
# declines for other reasons: a state lane view, a slice of a dot).
for nm, bld, rows, rd, want in _SWIN:
    for h in _SDIMS:
        for st in ((False, True) if want or nm == "ok-untouched" else (False,)):
            if bld == "scan":
                exp = ["scalar"]
            else:
                exp = want or ("scalar" if h == "map" else "coop")
            case(f"stackwin-{nm}{'-state' if st else ''}-f32-{h}",
                 lambda rd=rd, h=h, bld=bld, st=st, rows=rows: _sw(
                     rd, h, bld, st, rows), exp)


# (b) An accumulator term whose operand is a counter-indexed read of a carry
# the loop MUTATES (a state, a stacked output being written, another state)
# was summed post-kernel from that carry's INIT rows, where the program reads
# its value at step t (`acc + dsl(S, i).sum(0)` with S a state: [-1, 1, 7]
# for [-30, -12, -10]).  It declines now; a pass-through read keeps the
# kernel.  Wrong on the pre-fix binary too.
_AMD = {"map": (3, 2), "vec": (3, 4), "coop": (8, 2)}


def _am(form, mode, dtn="f32", seed=62, T=4):
    F, B = _AMD[mode]
    rng = np.random.default_rng(seed)
    dt = NP[dtn]
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    S0 = _ri(rng, (T, B, F), -3, 4, dt)
    Y = _ri(rng, (T, B, F), -3, 4)
    A0 = _ri(rng, (F,), dt=dt)
    D0 = _ri(rng, (F, F))
    Z = _ri(rng, (T, B, F))

    def cell(h, W):
        if mode == "map":
            return h * 0.5 + 1.0
        return jnp.maximum(h @ W, 0.0) * 0.5 + 1.0

    def dsl(M, i):
        return lax.dynamic_index_in_dim(M, i, 0, keepdims=False,
                                        allow_negative_indices=False)

    def dus(M, v, i):
        return lax.dynamic_update_index_in_dim(M, v, i, 0,
                                               allow_negative_indices=False)

    def wl(body, init):
        return lax.while_loop(
            lambda c: c[0] < T,
            lambda c: (c[0] + 1,) + tuple(body(c[0], *c[1:])),
            (jnp.int32(0),) + tuple(init))[1:]

    ys0 = jnp.full((T, B, F), -7.0, jnp.float32)
    if form == "state":
        two = dt(2) if dtn == "f32" else dt(3)
        return (lambda W, h0, s0, a0: wl(
            lambda i, h, S, acc: (cell(h, W), S * two - dt(1),
                                  acc + dsl(S, i).sum(0)), (h0, s0, a0)),
            [W, h0, S0, A0], ())
    if form == "pass":
        return (lambda W, h0, s0, a0: wl(
            lambda i, h, S, acc: (cell(h, W), S, acc + dsl(S, i).sum(0)),
            (h0, s0, a0)), [W, h0, S0, A0], ())
    if form == "dot":
        return (lambda W, h0, s0, y, d0: wl(
            lambda i, h, S, Y, D: (cell(h, W), S * 2.0 - 1.0, Y,
                                   D + lax.dot_general(
                                       dsl(S, i), dsl(Y, i),
                                       (((0,), (0,)), ((), ())))),
            (h0, s0, y, d0)), [W, h0, S0, Y, D0], ())
    if form == "state2":
        return (lambda W, h0, a2, z, a0: wl(
            lambda i, h, A2, Z, acc: (cell(h, W), A2 + Z, Z,
                                      acc + dsl(A2, i).sum(0)),
            (h0, a2, z, a0)), [W, h0, S0, Z, A0], ())

    def ys_body(rd_ix, wr_ix):
        def body(i, h, ys, acc):
            r = dsl(ys, rd_ix(i))
            hn = cell(h, W)
            return hn, dus(ys, hn, wr_ix(i)), acc + r.sum(0)
        return body
    rd_ix, wr_ix = {"ysrevwrite": (lambda i: i, lambda i: (T - 1) - i),
                    "ysrevread": (lambda i: (T - 1) - i, lambda i: i),
                    "ysfwd": (lambda i: i, lambda i: i)}[form]
    return (lambda W, h0, a0: wl(ys_body(rd_ix, wr_ix), (h0, ys0, a0)),
            [W, h0, A0], ())


_AM = "decline:accumulator read of a mutated carry"
for h in _AMD:
    for form, dtns in (("state", ("f32", "i32")), ("dot", ("f32",)),
                       ("state2", ("f32",)), ("ysrevwrite", ("f32",)),
                       ("ysrevread", ("f32",)), ("ysfwd", ("f32",))):
        for dtn in dtns:
            case(f"accmut-{form}-{dtn}-{h}",
                 lambda form=form, h=h, dtn=dtn: _am(form, h, dtn), _AM)
    case(f"accmut-ok-pass-f32-{h}", lambda h=h: _am("pass", h),
         "coop" if h == "map" else HARNESS[h])


# (c) Round 5's "dynamic_slice of a view" decline took every view that was
# not the whole buffer, at ~8.4x -- also a contiguous PREFIX of its layout
# (`M[:k]`, a unit-dim reshape, `expand_dims`), whose row i IS row i of the
# buffer.  Those keep the kernel (controls: right on every binary).
def _bp(rd, mode, seed=63):
    F, B = _BDIMS[mode]
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    M = _ri(rng, (F + 2, F), -4, 5)
    h0 = _ri(rng, (B, F))

    def cell(h, W):
        return h * 0.5 if mode == "map" else (h @ W) * 0.5

    def g(W, M, h0):
        return lax.while_loop(
            lambda c: c[0] < 3,
            lambda c: (c[0] + 1, cell(c[1], W) + rd(M, c[0], F)),
            (jnp.int32(0), h0))[1]
    return g, [W, M, h0], ()


_BPV = {
    "prefix": lambda M, i, F: lax.dynamic_slice(
        M[:4], (i, 0), (1, F), allow_negative_indices=False)[0],
    "unit": lambda M, i, F: lax.dynamic_slice(
        M.reshape(M.shape[0], 1, F), (i, 0, 0), (1, 1, F),
        allow_negative_indices=False)[0, 0],
    "expand": lambda M, i, F: lax.dynamic_slice(
        jnp.expand_dims(M, 1), (i, 0, 0), (1, 1, F),
        allow_negative_indices=False)[0, 0],
}
for h in _BDIMS:
    for nm, rd in _BPV.items():
        case(f"bview-ok-{nm}-f32-{h}", lambda rd=rd, h=h: _bp(rd, h),
             HARNESS[h])


# (d) A static dynamic_slice start of an UNSIGNED constant.  XLA:CPU reads a
# CONSTANT one as the signed value of its width (u32 0xFFFFFFFF and 2**31 +
# 5, u16 40000, u8 200: row 0) but the same start at run time, and every
# dynamic_update_slice start, as unsigned (the last row) -- it disagrees
# with itself.  Since the 0.12.1 port both plugin paths read every start as
# StableHLO says, the unsigned value clamped (the last row; round-2 review
# N3: the kernel read row 0 and METALJAX_MSL=0 the last row), so the oracle
# is XLA:CPU on the same program with the clamped start as an int32 (`ref`).
# Round 5 had clamped both already; the pre-fix binary read out of bounds.
def _us(k, mode, seed=64, as_ref=False):
    F, B = _BDIMS[mode]
    M = (np.arange(6)[:, None] * 10 + np.arange(F)[None, :]).astype(np.float32)
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    if as_ref:
        k = np.int32(min(int(k), M.shape[0] - 1))
    z = type(k)(0)

    def cell(h, W):
        return h * 0.5 if mode == "map" else (h @ W) * 0.5

    def g(W, M, h0):
        return lax.while_loop(
            lambda c: c[0] < 2,
            lambda c: (c[0] + 1, cell(c[1], W) + lax.dynamic_slice(
                M, (k, z), (1, F))[0]),
            (jnp.int32(0), h0))[1]
    return g, [W, M, h0], ()


_UK = {"u32max": np.uint32(2**32 - 1), "u32half": np.uint32(2**31 + 5),
       "u16": np.uint16(40000), "u8": np.uint8(200)}
for h in _BDIMS:
    for nm, k in _UK.items():
        case(f"uclamp-{nm}-f32-{h}", lambda k=k, h=h: _us(k, h), HARNESS[h],
             ref=lambda k=k, h=h: _us(k, h, as_ref=True))
    case(f"uclamp-ok-u32in-f32-{h}", lambda h=h: _us(np.uint32(3), h),
         HARNESS[h])


# ...and through a static update stack (rows 0 and `kw` written): a u32
# 0xFFFFFFFF WRITE start clamps to the last row (unsigned), and so does a
# READ start of the same value (XLA:CPU's constant read gives row 0; the
# oracle is the clamped int32 start, as above)
def _usc(kw, kr, F=3, B=4, seed=65, as_ref=False):
    rng = np.random.default_rng(seed)
    W = _ri(rng, (F, F), -1, 2)
    h0 = _ri(rng, (B, F))
    X = _ri(rng, (3, B, F))
    z = np.uint32(0)
    if as_ref:
        kw, kr, z = np.int32(min(int(kw), 1)), np.int32(min(int(kr), 1)), np.int32(0)

    def g(W, h0, X):
        def body(h, x):
            hn = h @ W * 0.5 + x
            buf = jnp.full((2, B, F), -7.0, jnp.float32)
            buf = lax.dynamic_update_slice(buf, hn[None], (z, z, z))
            buf = lax.dynamic_update_slice(buf, (hn * 2.0 + x)[None],
                                           (kw, z, z))
            rd = lax.dynamic_slice(buf, (kr, z, z), (1, B, F))[0]
            return hn + rd * 0.25, buf
        return lax.scan(body, h0, X)
    return g, [W, h0, X], ()


case("uclamp-stack-write-f32-vec",
     lambda: _usc(np.uint32(2**32 - 1), np.uint32(1)), "vector",
     ref=lambda: _usc(np.uint32(2**32 - 1), np.uint32(1), as_ref=True))
case("uclamp-stack-read-f32-vec",
     lambda: _usc(np.uint32(1), np.uint32(2**32 - 1)), "vector",
     ref=lambda: _usc(np.uint32(1), np.uint32(2**32 - 1), as_ref=True))


# Integer accumulators.  Round 1 routed every non-f32 accumulator carry
# through the exact per-step chain, which runs bf16 and f16 only: an integer
# one (`cnt + xs.sum(0)` over int32 -- jnp's sum keeps int32) planned a
# kernel whose launch threw ("exact accumulation of an unsupported dtype"),
# was retired, and reran the loop (right, 5-24x slower).  Integers keep the
# one post-kernel sum (wrapping addition is associative: exact in any
# order); every reduce case here is a CONTROL against main and failed on
# r4d (the launch-failure assertion).  An integer cross-lane DOT
# accumulator threw at launch on every binary (the post-kernel matmul is
# float-only) and declines now.  (Any accumulator makes the plan coop or
# vector; scalar mode never carries one -- `nodot` is the no-dot body.)
_IAD = {"nodot": (3, 4, "coop"), "vec": (3, 6, "vector"), "coop": (8, 4, "coop")}


def _ia(dtn, mode, kind="red", seed=51):
    F, B, _ = _IAD[mode]
    T = 6
    rng = np.random.default_rng(seed)
    dt = NP[dtn]
    ii = np.iinfo(dt)
    W = _ri(rng, (F, F), -1, 2)
    X = _ri(rng, (T, B, F))
    h0 = _ri(rng, (B, F))
    full = lambda shape: rng.integers(ii.min, int(ii.max) + 1, shape,  # noqa: E731
                                      dtype=np.int64).astype(dt)
    if kind == "jnp":
        XI = rng.integers(-1000, 1000, (T, B, F)).astype(dt)
    else:
        XI = full((T, B, F))
    YI = full((T, B, F))
    a0 = full((F, F) if kind == "dot" else (F,))
    z = np.zeros((), dt)
    term = {
        "red": lambda a, xi, yi: a + lax.reduce(xi, z, lax.add, (0,)),
        "red2": lambda a, xi, yi: (lax.reduce(xi, z, lax.add, (0,)) + a)
        + lax.reduce(xi, z, lax.add, (0,)),
        "jnp": lambda a, xi, yi: a + xi.sum(0),
        "dot": lambda a, xi, yi: a + lax.dot_general(
            xi, yi, (((0,), (0,)), ((), ()))),
    }[kind]

    def cell(h, x, W):
        return h * 0.5 + x if mode == "nodot" else (h @ W) * 0.5 + x

    def g(W, h0, X, XI, YI, a0):
        def body(c, xs):
            h, a = c
            x, xi, yi = xs
            return (cell(h, x, W), term(a, xi, yi)), None
        return lax.scan(body, (h0, a0), (X, XI, YI))[0]
    return g, [W, h0, X, XI, YI, a0], ()


for dtn in ("i8", "u8", "i32", "u32"):
    for h, (_, _, want) in _IAD.items():
        case(f"intacc-red-{dtn}-{h}", lambda dtn=dtn, h=h: _ia(dtn, h), want)
for h, (_, _, want) in _IAD.items():
    case(f"intacc-jnpsum-i32-{h}", lambda h=h: _ia("i32", h, "jnp"), want)
case("intacc-red2-i16-coop", lambda: _ia("i16", "coop", "red2"), "coop")
for dtn, h in (("i32", "vec"), ("i8", "coop")):
    case(f"intacc-dot-{dtn}-{h}", lambda dtn=dtn, h=h: _ia(dtn, h, "dot"),
         "decline:integer cross-lane dot accumulator")


# f16 / bf16 accumulators whose operand is a DIRECT stacked-input reduce (a
# kind-1 slice skips the operand-dtype check) over several dims with a kept
# dim between them, and over B > 32: the exact per-step chain folds each
# term as XLA:CPU does (32-wide windows per dim).  The pre-fix binary's f32
# one-sum was up to 20 ULP off; these guard the chain.
def _a16(dtn, shape, dims, seed=52):
    rng = np.random.default_rng(seed)
    dt = NP[dtn]
    T = 6
    XI = (rng.standard_normal((T,) + shape) * 9).astype(np.float32).astype(dt)
    kept = [s for i, s in enumerate(shape) if i not in dims]
    a0 = (rng.standard_normal(kept) * 3).astype(np.float32).astype(dt)
    X = _ri(rng, (T, 4, 3))
    h0 = _ri(rng, (4, 3))
    z = np.zeros((), dt)

    def g(h0, X, XI, a0):
        def body(c, xs):
            h, a = c
            x, xi = xs
            return (h * 0.5 + x, a + lax.reduce(xi, z, lax.add, dims)), None
        return lax.scan(body, (h0, a0), (X, XI))[0]
    return g, [h0, X, XI, a0], ()


case("acc16-dims02-B40-f16-coop", lambda: _a16("f16", (40, 3, 8), (0, 2)),
     "coop")
case("acc16-dims02-B40-bf16-coop", lambda: _a16("bf16", (40, 3, 8), (0, 2)),
     "coop")
case("acc16-dim0-B36-f16-coop", lambda: _a16("f16", (36, 3), (0,)), "coop")


# The cases that already passed on the pre-fix binary (main cf79b7a,
# frozen-j012-merge10-196b3119): the kernel -- and, for an `m0exact` case,
# the interpreted path too -- was right there.  test_msl_semantics.py labels
# them `control-`.  Filled from a run of this file against that binary; every
# case NOT listed failed there.
CONTROLS = (
    "bits-not-bool-map",
    "bits-not-bool-vec",
    "bits-not-bool-coop",
    "bits-not-bool-red",
    "bits-and-bool-map",
    "bits-and-bool-fold",
    "bits-and-bool-vec",
    "bits-and-bool-coop",
    "bits-or-bool-map",
    "bits-or-bool-fold",
    "bits-or-bool-vec",
    "bits-or-bool-coop",
    "bits-xor-bool-map",
    "bits-xor-bool-fold",
    "bits-xor-bool-vec",
    "bits-xor-bool-coop",
    "intminmax-max-i32-map",
    "intminmax-clip-i32-map",
    "intminmax-max-i32-coop",
    "intminmax-clip-i32-coop",
    "intminmax-max-u32-map",
    "intminmax-max-u32-coop",
    "intminmax-max-i16-map",
    "intminmax-max-i16-coop",
    "intminmax-max-u16-map",
    "intminmax-max-u16-coop",
    "intminmax-max-i8-map",
    "intminmax-max-i8-coop",
    "intminmax-max-u8-map",
    "intminmax-max-u8-coop",
    "expm1-small-f32-map",
    "concat-i32-vec",
    "concat-u32-vec",
    "concat-bool-vec",
    "const-nan0-add-f32-map",
    "const-nan1-add-f32-map",
    "const-special0-select-f32-vec",
    "const-special1-select-f32-vec",
    "const-special2-select-f32-vec",
    "const-nan0-add-f16-map",
    "const-nan1-add-f16-map",
    "const-special0-select-f16-vec",
    "const-special1-select-f16-vec",
    "const-special2-select-f16-vec",
    "const-nan0-select-bf16-map",
    "const-nan0-select-bf16-vec",
    "const-nan0-select-bf16-coop",
    "const-nan0-add-bf16-map",
    "const-nan1-select-bf16-map",
    "const-nan1-select-bf16-vec",
    "const-nan1-select-bf16-coop",
    "const-nan1-add-bf16-map",
    "const-special0-select-bf16-vec",
    "const-special1-select-bf16-vec",
    "const-special2-select-bf16-vec",
    "const-ident-addnz-f32-map",
    "const-ident-addnz-f32-coop",
    "const-ident-subz-f32-map",
    "const-ident-subz-f32-coop",
    "const-ident-mul1-f32-map",
    "const-ident-mul1-f32-coop",
    "const-ident-div1-f32-map",
    "const-ident-div1-f32-coop",
    "const-ident-addnz-f16-map",
    "const-ident-addnz-f16-coop",
    "const-ident-subz-f16-map",
    "const-ident-subz-f16-coop",
    "const-ident-mul1-f16-map",
    "const-ident-mul1-f16-coop",
    "const-ident-div1-f16-map",
    "const-ident-div1-f16-coop",
    "const-ident-addnz-bf16-map",
    "const-ident-addnz-bf16-coop",
    "const-ident-subz-bf16-map",
    "const-ident-subz-bf16-coop",
    "const-ident-mul1-bf16-map",
    "const-ident-mul1-bf16-coop",
    "const-ident-div1-bf16-map",
    "const-ident-div1-bf16-coop",
    "const-int0-lt-u32-map",
    "const-int1-lt-u32-map",
    "const-int0-lt-i32-map",
    "const-int1-lt-i32-map",
    "const-int0-lt-u8-map",
    "const-int0-lt-i8-map",
    "const-int0-lt-u16-map",
    "cvt-f32-i32-map",
    "cvt-f32-i32-coop",
    "cvt-f32-u32-map",
    "cvt-f32-u32-coop",
    "cvt-f32-i8-map",
    "cvt-f32-i8-coop",
    "cvt-f32-u8-map",
    "cvt-f32-u8-coop",
    "cvt-f32-bool-map",
    "cvt-f32-bool-coop",
    "cvt-f32-f16-map",
    "cvt-f32-f16-coop",
    "cvt-f32-bf16-map",
    "cvt-f32-bf16-coop",
    "cvt-bf16-f32-map",
    "cvt-bf16-f32-coop",
    "cvt-f16-f32-map",
    "cvt-f16-f32-coop",
    "cvt-i32-f32-map",
    "cvt-i32-f32-coop",
    "cvt-u32-f32-map",
    "cvt-u32-f32-coop",
    "cvt-i32-u32-map",
    "cvt-i32-u32-coop",
    "cvt-u32-i8-map",
    "cvt-u32-i8-coop",
    "cvt-i32-bf16-map",
    "cvt-i32-bf16-coop",
    "cvt-bool-f32-map",
    "cvt-bool-f32-coop",
    "cvt-bool-i32-map",
    "cvt-bool-i32-coop",
    "cmp-lt-f32-map",
    "cmp-ne-f32-map",
    "cmp-ge-f32-map",
    "cmp-lt-f32-coop",
    "select-f32-vec",
    "cmp-lt-bf16-map",
    "cmp-ne-bf16-map",
    "cmp-ge-bf16-map",
    "cmp-lt-bf16-coop",
    "select-bf16-vec",
    "cmp-lt-u32-map",
    "cmp-ne-u32-map",
    "cmp-ge-u32-map",
    "cmp-lt-u32-coop",
    "select-u32-vec",
    "cmp-lt-i8-map",
    "cmp-ne-i8-map",
    "cmp-ge-i8-map",
    "cmp-lt-i8-coop",
    "select-i8-vec",
    "cmp-lt-bool-map",
    "cmp-ne-bool-map",
    "cmp-ge-bool-map",
    "cmp-lt-bool-coop",
    "select-bool-vec",
    "iota-f32-vec",
    "iota-bf16-vec",
    "iota-i32-vec",
    "iota-u8-vec",
    "redreg-i32-vec",
    "redreg-u32-vec",
    "redreg-i8-vec",
    "redreg-tree-bf16-W8-mul-vec",
    "redreg-tree-bf16-W8-vec",
    "redreg-tree-f16-W8-vec",
    "redreg-tree-bf16-W32-mul-vec",
    "redreg-tree-bf16-W32-vec",
    "redreg-tree-f16-W32-vec",
    "inlane-dot-f32-vec",
    "div-u32-map",
    "div-u32-coop",
    "div-u16-map",
    "div-u16-coop",
    "div-u8-map",
    "div-u8-coop",
    "div-negone-gt0-i32-map",
    "div-negone-gt0-i16-map",
    "div-negone-gt0-i8-map",
    "divzero-rem-i32-map",
    "divzero-mod-i32-map",
    "divzero-rem-u32-map",
    "divzero-mod-u32-map",
    "divzero-rem-i16-map",
    "divzero-mod-i16-map",
    "divzero-rem-u16-map",
    "divzero-mod-u16-map",
    "divzero-rem-i8-map",
    "divzero-mod-i8-map",
    "divzero-rem-u8-map",
    "divzero-mod-u8-map",
    "ovf-mul2-gt-i32-map",
    "ovf-mul2-gt-i32-coop",
    "ovf-neg-val-i32-map",
    "ovf-neg-val-i32-coop",
    "ovf-add1-val-i32-map",
    "ovf-add1-val-i32-coop",
    "ovf-abs-ge0-i32-map",
    "ovf-abs-ge0-i32-coop",
    "ovf-mulxy-neg-i32-map",
    "ovf-add1-gt-i16-map",
    "ovf-sq-gt-i16-map",
    "ovf-sat-inc-i16-map",
    "ovf-add1-gt-i8-map",
    "ovf-sq-gt-i8-map",
    "ovf-sat-inc-i8-map",
    "ovf-add1-gt-u16-map",
    "ovf-sq-gt-u16-map",
    "ovf-sat-inc-u16-map",
    "ovf-add1-gt-u8-map",
    "ovf-sq-gt-u8-map",
    "ovf-sat-inc-u8-map",
    "ovf-add1-gt-u32-map",
    "ovf-sq-gt-u32-map",
    "ovf-sat-inc-u32-map",
    "ovf-counter-add-add-gt0-i32",
    "ovf-counter-mul-big-val-i32",
    "ovf-counter-sub-min-lt0-i32",
    "pad-zero-f32-vec",
    "pad-zero-bf16-vec",
    "real-lcg-u32",
    "real-int-counter-i32",
    "real-bool-mask",
    "real-bool-xor",
    "real-random-bits-scan",
    "real-random-fold-in-fori",
    "ad-relu-coop-clean",
    "ad-relu-vec-clean",
    "ad-relu-scalar-clean",
    "ad-min-coop-clean",
    "ad-min-vec-clean",
    "ad-min-scalar-clean",
    "ad-clip-coop-clean",
    "ad-clip-vec-clean",
    "ad-clip-scalar-clean",
    "ad-maxvar-coop-nan",
    "ad-maxvar-vec-nan",
    "ad-maxvar-scalar-nan",
    "ad-maxvar-coop-clean",
    "ad-maxvar-vec-clean",
    "ad-maxvar-scalar-clean",
    "acc-dw-f32-coop",
    "acc-db-f32-coop",
    "acc-rnn-grad-f32-coop",
    "acc-rnn-grad-twice-f32-coop",
    "acc-rnn-grad-f32-vec",
    "mulred-matvec-f32",
    "stview-ok-reshape-f32-map",
    "stview-ok-self-f32-map",
    "stview-ok-vec-state-f32-map",
    "stview-ok-rank0-state-f32-map",
    "stview-ok-pt-col0-f32-map",
    "stview-ok-pt-T-f32-map",
    "stview-ok-pt-row3-f32-map",
    "stview-ok-xs-T-f32-map",
    "stview-ok-xs-col0-f32-map",
    "wview-W-WT-f32-vec",
    "wview-WT-W-f32-vec",
    "wview-ys-WT-f32-vec",
    "rrview-same-f32-vec",
    "rrview-trail-f32-vec",
    "dotview-ok-T-state-f32-vec",
    "dotview-ok-noT-f32-coop",
    "dotview-ok-noswap-f32-coop",
    "dotview-ok-bidlead-f32-vec",
    "dotview-ok-bidlead-f32-coop",
    "dotview-ok-bidmid-KneB-f32-vec",
    "unitlane-ok-ys-lead-f32-coop",
    "unitlane-ok-ys-x-mid-f32-coop",
    "unitlane-ok-ys-hn-mid-f32-vec",
    "unitlane-ok-xs-mid-f32-coop",
    "iotalane-ok-arangeB-f32-F3B4",
    "iotalane-ok-arangeB-lead-ys-f32-F3B4",
    "iotalane-ok-arangeF-unit-ys-f32-F3B4",
    "iotalane-ok-B1F-ax2-f32-F3B4",
    "wnormrd-ok-M+row-f32-coop",
    "wnormrd-ok-MT-only-f32-coop",
    "wnormrd-ok-row-only-f32-coop",
    "stackview-ok-plain-f32-vec",
    # review round 5 (the integer accumulators were right on main and failed
    # on round 4's binary: the launch-failure assertion)
    "bounds-ok-read-zero-f32-map",
    "bounds-ok-read-zero-f32-vec",
    "bounds-ok-read-zero-f32-coop",
    "bounds-ok-read-max-f32-map",
    "bounds-ok-read-max-f32-vec",
    "bounds-ok-read-max-f32-coop",
    "bounds-ok-read-revin-f32-map",
    "bounds-ok-read-revin-f32-vec",
    "bounds-ok-read-revin-f32-coop",
    "bounds-ok-read-startin-f32-map",
    "bounds-ok-read-startin-f32-vec",
    "bounds-ok-read-startin-f32-coop",
    "bounds-ok-read-constin-f32-map",
    "bounds-ok-read-constin-f32-vec",
    "bounds-ok-read-constin-f32-coop",
    "bounds-ok-write-full-f32-map",
    "bounds-ok-write-full-f32-vec",
    "bounds-ok-write-full-f32-coop",
    "bounds-ok-write-fullrev-f32-map",
    "bounds-ok-write-fullrev-f32-vec",
    "bounds-ok-write-fullrev-f32-coop",
    "bounds-ok-write-fullstart-f32-map",
    "bounds-ok-write-fullstart-f32-vec",
    "bounds-ok-write-fullstart-f32-coop",
    "bounds-ok-write-dim1-f32-map",
    "bounds-ok-write-dim1-f32-vec",
    "bounds-ok-write-dim1-f32-coop",
    "bview-ok-reshape-f32-map",
    "bview-ok-reshape-f32-vec",
    "bview-ok-reshape-f32-coop",
    "stackclamp-ok-in-f32-vec",
    "intacc-red-i8-nodot",
    "intacc-red-i8-vec",
    "intacc-red-i8-coop",
    "intacc-red-u8-nodot",
    "intacc-red-u8-vec",
    "intacc-red-u8-coop",
    "intacc-red-i32-nodot",
    "intacc-red-i32-vec",
    "intacc-red-i32-coop",
    "intacc-red-u32-nodot",
    "intacc-red-u32-vec",
    "intacc-red-u32-coop",
    "intacc-jnpsum-i32-nodot",
    "intacc-jnpsum-i32-vec",
    "intacc-jnpsum-i32-coop",
    "intacc-red2-i16-coop",
    # review round 6: right on the pre-fix binary (kernels kept; the map
    # nested-scan forms declined there for another reason)
    "stackwin-scan-tworows-f32-map",
    "stackwin-scan-tworows-state-f32-map",
    "stackwin-scan-rowcols-f32-map",
    "stackwin-scan-rowcols-state-f32-map",
    "stackwin-ok-row1-f32-map",
    "stackwin-ok-row1-f32-vec",
    "stackwin-ok-row1-f32-coop",
    "stackwin-ok-untouched-f32-map",
    "stackwin-ok-untouched-state-f32-map",
    "stackwin-ok-untouched-f32-vec",
    "stackwin-ok-untouched-state-f32-vec",
    "stackwin-ok-untouched-f32-coop",
    "stackwin-ok-untouched-state-f32-coop",
    "stackwin-ok-scan-row-f32-map",
    "stackwin-ok-scan-row-f32-vec",
    "stackwin-ok-scan-row-f32-coop",
    "accmut-ok-pass-f32-map",
    "accmut-ok-pass-f32-vec",
    "accmut-ok-pass-f32-coop",
    "bview-ok-prefix-f32-map",
    "bview-ok-unit-f32-map",
    "bview-ok-expand-f32-map",
    "bview-ok-prefix-f32-vec",
    "bview-ok-unit-f32-vec",
    "bview-ok-expand-f32-vec",
    "bview-ok-prefix-f32-coop",
    "bview-ok-unit-f32-coop",
    "bview-ok-expand-f32-coop",
    "uclamp-ok-u32in-f32-map",
    "uclamp-ok-u32in-f32-vec",
    "uclamp-ok-u32in-f32-coop",
)

# ---------------------------------------------------------------- the child

def tree_bits(out):
    res = []
    for leaf in jax.tree_util.tree_leaves(out):
        a = np.ascontiguousarray(np.asarray(leaf))
        res.append({"dtype": str(a.dtype), "shape": list(a.shape),
                    "hex": a.tobytes().hex()})
    return res


def from_bits(rec):
    dt = {"bfloat16": BF16}.get(rec["dtype"], rec["dtype"])
    return np.frombuffer(bytes.fromhex(rec["hex"]), dtype=dt).reshape(rec["shape"])


def run(name, device, ref=False):
    """`ref`: the case's oracle program (`case(ref=)`) where it has one."""
    spec = CASES[name]
    fn, args, _ = (spec["ref"] if ref and spec["ref"] is not None
                   else spec["make"])()
    with jax.default_device(device):
        return jax.jit(fn)(*[jax.device_put(a, device) for a in args])


if __name__ == "__main__":
    dev = jax.devices("metal")[0]
    for nm in sys.argv[1:]:
        sys.stderr.write(f"@@CASE {nm}\n")
        sys.stderr.flush()
        try:
            rec = tree_bits(run(nm, dev))
            print("@@RESULT " + json.dumps({"case": nm, "outs": rec}), flush=True)
        except Exception as e:  # noqa: BLE001
            print("@@RESULT " + json.dumps({"case": nm, "err": repr(e)[:500]}),
                  flush=True)
        sys.stderr.write(f"@@END {nm}\n")
        sys.stderr.flush()
