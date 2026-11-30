"""Constants XLA hoists out of a loop body still fold (0.12.1, row 10's decode).

jax 0.11 lowered a `lax.scan` body behind `func.call @closed_call`; jax 0.12
inlines it into the while region, and XLA's parse (ahead of the plugin) then
hoists every constant of the body into @main.  The lowering's constant fold
(`FoldConstants`, a REGION frame's argument-independent subgraphs evaluated
once at lower time) started only from constants of the frame itself, so a
body that builds a table from `jnp.arange` and literals -- maxtext's YaRN
rope table, [163840, 32] complex64, rebuilt in every layer chunk of every
decode step -- stopped folding: row 10 decoded at 42.3 ms/token in the 0.12.0
release cell (the other complete run read 40.8) against 20.3 at 0.11.9
(notes/release-gates-0.12.0.md).  Now a capture whose value is an enclosing
frame's constant is a leaf the fold evaluates through (`const_leaves_`), at
any nesting depth.  Under the same flag (METALJAX_FOLD_HOISTED, default on):
a size-1 payload the %.7g guard rejects is kept on the tape, with the size-1
cone that computes it, instead of costing the frame its fold; a payload whose
elements are all equal is a zero-stride view when every reader is lazy (an
elementwise op or a pure view; otherwise it is held dense); and an evaluation
through leaves whose interior would peak over METALJAX_FOLD_EVAL_MB (a
broadcast charged in full where a reduce, a matmul ... reads it) gives the
leaves up for that frame.

Three kinds of test:
  * values, Metal against XLA:CPU.  These pass before the fix too -- the
    unfolded program computes the same table every iteration -- and pin that
    the fold changes no answer beyond f32 rounding;
  * the fold is TAKEN (METALJAX_DEBUG's narration and METALJAX_DUMP_TAPE's
    body ops, read through `tape_of`, and the executor's kernel launches per
    call): these fail on the 0.12.0 plugin, whose fold reads only the iotas;
  * bounds and kill switches (METALJAX_FOLD_MAX_MB / _TOTAL_MB / _EVAL_MB /
    _HOISTED).  The MAX_MB and TOTAL_MB bound tests pass vacuously on 0.12.0,
    which folds nothing big here.

Untested: the rerun-without-leaves after an EVALUATION FAILURE (no input is
known to make a leaf evaluation throw); the retry path itself is covered
through the evaluation bound (`test_eval_bound_gives_up_the_leaves`).
"""

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from helpers import check, run_metal, tape_of

N = 8192    # table rows: 8192 x 32 complex64 = 2 MiB
HALF = 32


def _freqs():
    # maxtext's YaRN frequencies (embeddings.py YarnRotaryEmbedding), at
    # small size: every input a literal or an iota.
    dim = 2 * HALF
    i = jnp.arange(HALF, dtype=jnp.float32)
    freqs = 1.0 / (10000.0 ** (2.0 * i / dim))
    ramp = jnp.clip((i - 10.0) / (13.0 - 10.0), 0.0, 1.0)
    smooth = 1.0 - ramp
    return freqs / 40.0 * (1.0 - smooth) + freqs * smooth


def _table(n=N):
    t = jnp.arange(n, dtype=jnp.float32)
    return jnp.exp(1j * jnp.outer(t, _freqs()))          # complex64 [n, 32]


def _iota_table(n=N):
    # No literal anywhere: iota, slice, broadcast, multiply, sin -- this one
    # folds WITHOUT leaves (the 0.12.0 binary folds it too).
    t = jnp.arange(n, dtype=jnp.float32)
    return jnp.sin(jnp.outer(t, t[:HALF]))               # f32 [n, 32] = 1 MiB


def _rotate(x, row):
    # x: f32 [..., 2*HALF] as interleaved (re, im) pairs; row: c64 [HALF]
    z = x[..., 0::2] + 1j * x[..., 1::2]
    z = z * row
    return jnp.stack([jnp.real(z), jnp.imag(z)], axis=-1).reshape(x.shape)


def rope_scan(x, pos):
    """26 'layers', each rebuilding the table and reading one row of it."""
    def body(c, _):
        x, p = c
        x = _rotate(x, _table()[p % N])
        return (x, p + 7), None
    return lax.scan(body, (x, pos), None, length=26)[0][0]


def rope_scan_nested(x, pos):
    def inner(c, _):
        x, p = c
        return (_rotate(x, _table()[p % N]), p + 3), None

    def outer(c, _):
        c, _ = lax.scan(inner, c, None, length=3)
        return c, None
    return lax.scan(outer, (x, pos), None, length=4)[0][0]


def rope_scan_cond(x, pos):
    def body(c, _):
        x, p = c
        x = lax.cond(p % 2 == 0,
                     lambda x: _rotate(x, _table()[p % N]),
                     lambda x: _rotate(x, jnp.conj(_table(N // 2)[p % (N // 2)])),
                     x)
        return (x, p + 5), None
    return lax.scan(body, (x, pos), None, length=10)[0][0]


def mixed_scan(x, pos):
    """The table's argument reads the CARRY: argument-dependent, never
    folded -- only its literal-only feeders (the 32 frequencies) may be."""
    def body(c, _):
        x, p, s = c
        t = jnp.arange(N, dtype=jnp.float32) + s
        tab = jnp.exp(1j * jnp.outer(t, _freqs()))
        x = _rotate(x, tab[p % N])
        return (x, p + 11, s + 0.25), None
    return lax.scan(body, (x, pos, jnp.float32(0.5)), None, length=6)[0][0]


def _x():
    return np.random.default_rng(0).standard_normal((2, 4, 2 * HALF)).astype(
        np.float32)


POS = np.int32(57)
CASES = {"yarn": rope_scan, "nested": rope_scan_nested,
         "cond": rope_scan_cond, "mixed": mixed_scan}


# --- the size-1 guard: one rejected scalar no longer costs the frame -------

def retry_scan(x, pos):
    """A [1] f32 that does not round-trip %.7g, computed from a hoisted
    literal, next to a table that needs no leaf."""
    def body(c, _):
        x, p = c
        s = jnp.sin(jnp.full((1,), 0.3, jnp.float32))      # [1], leaf-derived
        x = x * s + jnp.tile(_iota_table()[p % N], 2)
        return (x, p + 7), None
    return lax.scan(body, (x, pos), None, length=6)[0][0]


def retry_yarn(x, pos):
    """The same stray [1] next to the YaRN-style table that NEEDS a leaf."""
    def body(c, _):
        x, p = c
        s = jnp.sin(jnp.full((1,), 0.3, jnp.float32))
        x = _rotate(x, _table()[p % N]) * s
        return (x, p + 7), None
    return lax.scan(body, (x, pos), None, length=6)[0][0]


def size1_iota(x, pos):
    """(arange(1) + 1) / 3: a [1] f32 through a leaf, rejected by the guard;
    the cos table in the same body must still fold."""
    def body(c, _):
        x, p = c
        k = (jnp.arange(1, dtype=jnp.float32) + 1.0) / 3.0          # [1]
        tab = jnp.cos(jnp.arange(N * HALF, dtype=jnp.float32).reshape(N, HALF)
                      * 0.01)
        return (x * k + jnp.tile(tab[p % N], 2), p + 3), None
    return lax.scan(body, (x, pos), None, length=9)[0][0]


def size1_complex(x, pos):
    """A [1] complex64 (and the [1] f32 parts of it) next to a tanh table.
    (The lowering spells complex exp as a cos/sin pair: those stay, on the
    kept [1] chain.)"""
    def body(c, _):
        x, p = c
        z = jnp.exp(1j * (jnp.arange(1, dtype=jnp.float32) + 0.5))  # [1] c64
        tab = jnp.tanh(jnp.arange(N * HALF, dtype=jnp.float32).reshape(N, HALF)
                      * 0.02)
        return (x * jnp.real(z) + jnp.imag(z) + jnp.tile(tab[p % N], 2),
                p + 3), None
    return lax.scan(body, (x, pos), None, length=9)[0][0]


# --- bf16 payload through a leaf --------------------------------------------

def bf16_scan(x, pos):
    def body(c, _):
        x, p = c
        t = jnp.arange(N, dtype=jnp.float32)
        tab = jnp.cos(jnp.outer(t, _freqs()) * 0.5).astype(jnp.bfloat16)
        x = x * tab[p % N][None, None, :].repeat(2, -1).astype(jnp.float32)
        return (x, p + 7), None
    return lax.scan(body, (x, pos), None, length=6)[0][0]


CASES.update({"retry": retry_scan, "retry_yarn": retry_yarn,
              "size1_iota": size1_iota, "size1_complex": size1_complex,
              "bf16": bf16_scan})


# --- the fold, case by case (ported from the 2026-11-30 review's probes) ----
#
# Every program takes its own arguments: PROGRAMS[name] = (f, args()).

_rng = np.random.default_rng(1)
# (Two [64, 16] draws kept only so that X16 and TI stay the arrays they were.)
_rng.standard_normal((64, 16))
_rng.standard_normal((64, 16))
X16 = _rng.standard_normal((16,)).astype(np.float32)
_rng.standard_normal((64, 16))
_rng.standard_normal((64, 16))
# 1024 bytes: jax 0.12.1 turns a closed-over constant LARGER than 1 KiB into
# an executable argument (`jax.const = true`), which the fold cannot read;
# at 1 KiB it stays a constant on both pins.
TI = _rng.integers(-20, 20, (64, 16)).astype(np.int8)


# The [64, 16] tables, built from an iota and Python scalars inside each body
# (as real models build theirs), not closed over as numpy arrays: under jax
# 0.12.1 a closed-over table over 1 KiB becomes an executable ARGUMENT and
# these programs would fold nothing.  Built this way they fold the same thing
# on 0.12.0 and 0.12.1, through hoisted leaves (the scalars).
def _T():
    i = jnp.arange(64 * 16, dtype=jnp.float32).reshape(64, 16)
    return jnp.sin(i * 0.731) * 1.3 + jnp.cos(i * 0.0173)


def _TB():
    return (_T() * 2.3).astype(jnp.bfloat16)


def _TH():
    return (_T() * 2.3).astype(jnp.float16)
C13 = np.float32(1.0) / np.float32(3.0)    # does not round-trip %.7g


def p_rank0(x):
    def body(c, i):
        k = jnp.multiply(C13, C13) + jnp.divide(C13, np.float32(7.0))
        return c * k + jnp.float32(i), None
    return lax.scan(body, x, jnp.arange(9))[0]


def p_bf16(x):
    xb = x.astype(jnp.bfloat16)

    def body(c, i):
        tb = _TB()
        r = jnp.exp(tb * jnp.bfloat16(0.37)) * jnp.bfloat16(1.1) + jnp.sin(tb)
        return c * jnp.bfloat16(0.5) + r[i], None
    return lax.scan(body, xb, jnp.arange(9))[0]


def p_f16(x):
    xh = x.astype(jnp.float16)

    def body(c, i):
        th = _TH()
        r = jnp.exp(th * jnp.float16(0.37)) / (1 + th * th) + jnp.cos(th)
        return c * jnp.float16(0.5) + r[i], None
    return lax.scan(body, xh, jnp.arange(9))[0]


def p_int4(x):
    def body(c, i):
        q = (jnp.asarray(TI) // 3).astype(jnp.int4)
        r = (q + q).astype(jnp.float32)          # i4 wrap
        return c + r[i], None
    return lax.scan(body, x, jnp.arange(9))[0]


def p_int_bool(x):
    def body(c, i):
        ti = jnp.asarray(TI)
        m = (ti > 3) ^ (ti % 3 == 0)
        v = jnp.where(m, ti.astype(jnp.int32) * 7, -ti.astype(jnp.int32))
        return c + v[i].astype(jnp.float32) + m[i], None
    return lax.scan(body, x, jnp.arange(9))[0]


def p_rng_const_key(x):
    def body(c, i):
        u = jax.random.uniform(jax.random.PRNGKey(42), (64, 16))
        return c + u[i], None
    return lax.scan(body, x, jnp.arange(9))[0]


def p_grad_remat_scan(x):
    def loss(x):
        @jax.checkpoint
        def body(c, i):
            c = jnp.sin(c + jnp.exp(_T() * 0.05)[i])
            return c, None
        c, _ = lax.scan(body, x, jnp.arange(7))
        return (c * c).sum()
    return jax.grad(loss)(x)


def p_vmap_scan(x):
    xs = jnp.stack([x, x * 2, x - 1])

    def one(x):
        def body(c, i):
            return c * 0.5 + jnp.cos(_T() * 1.3)[i], c.sum()
        return lax.scan(body, x, jnp.arange(10))
    return jax.vmap(one)(xs)


def p_while_dyn(x, n):
    def cond(c):
        return c[1] < n

    def body(c):
        x, i = c
        return (x * 0.8 + jnp.cos(_T() * 0.4)[i % 64], i + 1)
    return lax.while_loop(cond, body, (x, jnp.int32(0)))


def _two_const_carries(length):
    def f(x):
        def body(c, _):
            h, a, b = c
            a = jnp.sin((jnp.arange(16, dtype=jnp.float32) + 0.0) * 0.3)
            b = jnp.sin((jnp.arange(16, dtype=jnp.float32) + 0.0) * 0.3) * 1.0
            return (h * 0.5 + a + b, a, b), None
        z = jnp.zeros(16, jnp.float32)
        return lax.scan(body, (x, z, z), None, length=length)[0]
    return f


p_const_carries_unroll = _two_const_carries(3)     # unrolled into main's trace
p_const_carries_body = _two_const_carries(300)     # a compiled body


def p_const_carries_only(x):
    """The scan returns ONLY the two equal constant carries."""
    def body(c, _):
        return (jnp.sin((jnp.arange(16, dtype=jnp.float32) + 1.0) * 0.3),
                jnp.sin((jnp.arange(16, dtype=jnp.float32) + 1.0) * 0.3)
                * 1.0), None
    z = x * 0.0
    return lax.scan(body, (z, z), None, length=3)[0]


# --- the uniform rule: a payload of equal elements is a view ----------------

def p_splat(x):
    """An expression over splats only: 8 MiB of equal elements (2.125), read
    by a multiply (a lazy reader), so the payload is a view.  Exact: every
    partial sum of 1024 x 2.125 i is a multiple of 1/8 below 2^21."""
    def body(c, i):
        k = jnp.full((1024, 2048), 0.375, jnp.float32) * 3.0 + 1.0
        return c + (k * i.astype(jnp.float32)).sum(0), None
    return lax.scan(body, x, jnp.arange(5))[0]


def p_splat_dslice(x):
    """The same payload read by a dynamic slice (not a lazy reader): held
    dense."""
    def body(c, i):
        k = jnp.full((1024, 2048), 0.375, jnp.float32) * 3.0 + 1.0
        return c + k[i], None
    return lax.scan(body, x, jnp.arange(5))[0]


def p_uniform_dus(x):
    """A uniform folded value updated in place every step: the update must
    never reach the payload's one shared element."""
    def body(c, i):
        buf, acc = c
        fresh = jnp.full((64, 16), 0.375, jnp.float32) * 2.0
        buf = lax.dynamic_update_slice(
            fresh, (acc * 0.0)[None, :] + i.astype(jnp.float32), (i % 64, 0))
        return (buf, acc + buf[i % 64] + buf[(i + 1) % 64]), None
    return lax.scan(body, (jnp.zeros((64, 16), jnp.float32), x),
                    jnp.arange(20))[0]


def p_uniform_dot(x):
    """A uniform folded matrix read by a contraction."""
    def body(c, _):
        w = jnp.full((16, 16), 0.25, jnp.float32) * 0.5
        return jnp.tanh(c @ w + c), None
    return lax.scan(body, x, None, length=6)[0]


def _dot_body(uniform, m=512, steps=10):
    """The 2026-11-30 review's uniform-dot pair: a folded [m, m] weight read
    by a contraction, uniform (0.25 * 0.5) or one element off (the dense
    twin, which the uniform rule cannot take)."""
    def f(x):
        xs = jnp.broadcast_to(x[None, :m], (64, m))

        def body(c, i):
            if uniform:
                w = jnp.full((m, m), np.float32(0.25)) * np.float32(0.5)
            else:
                io = lax.broadcasted_iota(jnp.int32, (m, m), 0)
                w = jnp.where(io == 0, np.float32(0.3),
                              np.float32(0.25)) * np.float32(0.5)
            return jnp.tanh(c @ w + c * np.float32(0.01)), None
        return lax.scan(body, xs, jnp.arange(steps))[0]
    return f


# --- near-uniform payloads: all elements equal but one ----------------------

IDX = np.arange(1024, dtype=np.int32)[::-1].copy()


def _near(make):
    """Every element of the folded 1024-element payload read back, as integer
    bits, through a carry-dependent ELEMENTWISE op (a lazy reader, so a
    payload the uniform rule wrongly took would be stored as a view of the
    wrong element), then a carry-dependent gather."""
    def f(idx):
        def body(c, i):
            t = make()
            if t.dtype == jnp.float32:
                v = lax.bitcast_convert_type(t * (c + 1).astype(t.dtype),
                                             jnp.int32)
            else:
                v = t + c.astype(t.dtype)
            return c, v[(idx + c) % 1024]
        return lax.scan(body, jnp.int32(0), jnp.arange(2))[1]
    return f


def _nu_last():
    return jnp.concatenate([jnp.full((1023,), 0.75, jnp.float32),
                            jnp.full((1,), 1.0, jnp.float32)])


def _nu_first():
    return jnp.concatenate([jnp.full((1,), 1.0, jnp.float32),
                            jnp.full((1023,), 0.75, jnp.float32)])


def _nu_signzero():
    z = jnp.zeros((1024,), jnp.float32) * -1.0
    return lax.bitcast_convert_type(
        jnp.where(jnp.arange(1024) == 1023, 0.0, z), jnp.int32)


def _nu_bf16_last():
    return lax.bitcast_convert_type(jnp.concatenate(
        [jnp.full((1023,), 0.75, jnp.bfloat16),
         jnp.full((1,), 0.7578125, jnp.bfloat16)]), jnp.int16)


NEAR = {"nu_last": _nu_last, "nu_first": _nu_first,
        "nu_signzero": _nu_signzero, "nu_bf16_last": _nu_bf16_last}


# --- consumers of a uniform payload (the review's uprobe.py, a subset) -------

UX = np.random.default_rng(7).standard_normal((2048,)).astype(np.float32)


def _ud(shape, val):
    """A dense uniform payload: cos(iota * 0) * val (the memcmp path)."""
    n = int(np.prod(shape))
    z = jnp.arange(n, dtype=jnp.float32).reshape(shape) * np.float32(0.0)
    return jnp.cos(z) * np.float32(val)


def _u_scan(step, length=5):
    def f(x):
        return lax.scan(lambda c, i: (step(c, i), None), x,
                        jnp.arange(length))[0]
    return f


def _u_reduce_ax0(c, i):
    return c * 0.5 + lax.reduce(_ud((64, 2048), 1.25), c[0], lax.add,
                                (0,)) * 1e-3


def _u_reduce_ax1(c, i):
    return c * 0.5 + lax.reduce(_ud((2048, 64), 1.25), c[0], lax.add,
                                (1,)) * 1e-3


def _u_reduce_window(c, i):
    r = lax.reduce_window(_ud((64, 2048), 0.5), c[2], lax.max, (3, 5),
                          (1, 1), "SAME")
    return c * 0.5 + r[i % 64]


def _u_sort_key(c, i):
    k, v = lax.sort((_ud((2048,), 1.0), c), num_keys=1)
    return v * 0.5 + k


def _u_conv2d(c, i):
    y = lax.conv_general_dilated(c.reshape(1, 8, 16, 16),
                                 _ud((8, 8, 3, 3), 0.05), (1, 1), "SAME")
    return c * 0.5 + y.reshape(2048)


def _u_conv2d_lhs(c, i):
    w = c[:8 * 8 * 9].reshape(8, 8, 3, 3)
    y = lax.conv_general_dilated(_ud((1, 8, 16, 16), 0.5), w, (1, 1), "SAME")
    return c * 0.5 + y.reshape(2048)


def _u_scatter_add(c, i):
    idx = (jnp.abs(c[:16]) * 100).astype(jnp.int32) % 64
    s = _ud((64, 2048), 0.3).at[idx].add(jnp.broadcast_to(c[None, :],
                                                          (16, 2048)))
    return c * 0.5 + s.sum(0) * 1e-2


def _u_inner_msl(c, i):
    p = _ud((2048,), 0.9)
    return lax.scan(lambda h, t: (h * p + c * 1e-3, None), c, None,
                    length=8)[0]


def _u_out_carry(x):
    """The carry becomes a uniform payload the program returns."""
    def body(c, i):
        return _ud((2048,), 2.5) * 1.5, None
    return lax.scan(body, x, jnp.arange(3))[0]


# name: (program, tolerance against CPU; 0 = bitwise, as the probe measured)
UNIFORM_READERS = {
    "u_reduce_ax0": (_u_scan(_u_reduce_ax0), 1e-6),
    "u_reduce_ax1": (_u_scan(_u_reduce_ax1), 0),
    "u_reduce_window": (_u_scan(_u_reduce_window), 0),
    "u_sort_key": (_u_scan(_u_sort_key), 0),
    "u_conv2d": (_u_scan(_u_conv2d), 0),
    "u_conv2d_lhs": (_u_scan(_u_conv2d_lhs), 0),
    "u_scatter_add": (_u_scan(_u_scatter_add), 1e-6),
    "u_inner_msl": (_u_scan(_u_inner_msl), 1e-6),
    "u_out_carry": (_u_out_carry, 0),
}


# --- the size-1 cone: a chain of rejected scalars beside the table ----------

def _chain(k):
    """A [1] f32 chain of k `sin(s) * scale` links from a hoisted literal,
    next to the 2 MiB YaRN-style table that needs a leaf (the review's
    chain_probe.py)."""
    def f(x, pos):
        def body(c, _):
            x, p = c
            s = jnp.full((1,), 0.3, jnp.float32)
            for j in range(k):
                s = jnp.sin(s) * np.float32(1.0 + 0.01 * j)
            x = _rotate(x, _table()[p % N]) * s
            return (x, p + 7), None
        return lax.scan(body, (x, pos), None, length=6)[0][0]
    return f


# --- a payload that IS a hoisted leaf (the capture-alias rule) --------------
#
# jnp.clip / jnp.where with a Python scalar, and any jitted helper that casts
# a weak-typed scalar, spell `convert` of the scalar to its OWN type; XLA
# hoists the scalar into @main, so in the body that convert reads a capture,
# and MLX's astype to the same dtype returns its operand.  Folded, the payload
# was the capture's own mx::array: a compiled chunk / body (whose inputs are
# the carries AND the captures) met its input as a constant inside the trace
# and MLX refused it ("uncaptured inputs"), so the loop fell back to single
# steps and then to eager.  Reduced from texmo's db06 (rglru + clip).

_as_f32 = jax.jit(lambda v: lax.convert_element_type(v, jnp.float32))
XA = np.random.default_rng(4).standard_normal((64, 16)).astype(np.float32)
XSA = np.random.default_rng(5).standard_normal((256, 64, 16)).astype(
    np.float32) * np.float32(0.1)


def alias_chunk(x, xs):
    """A counted 256-step scan: compiled in chunks."""
    def body(c, xi):
        return jnp.tanh(jnp.clip(c * 0.9 + xi, -0.75, 0.75)), None
    return lax.scan(body, x, xs)[0]


def alias_body(x, n):
    """A while whose trip the carry decides: not chunkable, so its body is
    compiled and replayed one step at a time."""
    def cond(s):
        return (s[0] < n) & (jnp.abs(s[1]).max() < 100.0)

    def body(s):
        return s[0] + 1, jnp.tanh(jnp.clip(s[1] * 0.9 + 0.1, -0.75, 0.75))
    return lax.while_loop(cond, body, (jnp.int32(0), x))[1]


def alias_spec(x, a, b, c, d):
    """Four stacked inputs read at the loop counter: the P49 specialized
    chunk variants (loop specialization)."""
    def body(h, rows):
        r = rows[0] + rows[1] * 0.5 + rows[2] * 0.25 + rows[3] * 0.125
        return jnp.tanh(jnp.clip(h * 0.9 + r, -0.75, 0.75)), None
    return lax.scan(body, x, (a, b, c, d))[0]


def alias_msl(x, xs):
    """The aliasing payload read by an inner scan msl_scan compiles into a
    kernel, inside an outer body that is compiled in chunks."""
    perm = jnp.arange(16)[::-1]

    def body(c, xi):
        s = _as_f32(0.75)
        h = lax.scan(lambda h, t: (jnp.tanh(h * s + xi), None), c, None,
                     length=8)[0]
        # A gather: msl_scan cannot take the OUTER loop, which stays a
        # compiled chunk with the inner kernel traced into it.
        return jnp.take(h, perm, axis=1), None
    return lax.scan(body, x, xs)[0]


def alias_leafless(x, pos):
    """A leafless table (iota and sin only: it folds without leaves, on the
    0.12.0 fold too) next to clip scalars that only same-dtype converts read:
    the capture-alias rule keeps those converts on the tape, and the leaves
    only they read must not be narrated as a fold through leaves."""
    def body(c, _):
        x, p = c
        row = lax.dynamic_index_in_dim(_iota_table(), p, keepdims=False)
        x = jnp.clip(x + jnp.tile(row, 2), -0.75, 0.75)
        return (x, p + 7), None
    return lax.scan(body, (x, pos), None, length=6)[0][0]


def alias_main(x, xs):
    """A 3-step scan: unrolled into the compiled @main's trace."""
    def body(c, xi):
        return jnp.tanh(jnp.clip(c * 0.9 + xi, -0.75, 0.75)), None
    return lax.scan(body, x, xs[:3])[0]


_XS4 = [np.random.default_rng(6 + q).standard_normal((100, 64, 16)).astype(
    np.float32) * np.float32(0.1) for q in range(4)]
ALIAS = {
    # name: (program, args, the child's env)
    "alias_chunk": (alias_chunk, lambda: (XA, XSA), {"METALJAX_MSL": "0"}),
    "alias_body": (alias_body, lambda: (XA, np.int32(200)),
                   {"METALJAX_MSL": "0"}),
    "alias_spec": (alias_spec, lambda: (XA, *_XS4), {"METALJAX_MSL": "0"}),
    "alias_msl": (alias_msl, lambda: (XA, XSA), {}),
}
PROGRAMS_EXTRA_ALIAS = {"alias_leafless": (alias_leafless,
                                           lambda: (_x(), POS))}
# Not an alias-hazard case (no fold runs in @main): its own test below.
MAIN_UNROLL = (alias_main, lambda: (XA, XSA), {"METALJAX_MSL": "0"})


# --- the evaluation bound: a branch that never runs -------------------------

X2K = np.random.default_rng(2).standard_normal((2048,)).astype(np.float32)


def p_never_taken_sum(x):
    """A never-taken branch that REDUCES a 64 MiB splat: the broadcast is
    charged in full (MLX's reduce densifies it at evaluation)."""
    def body(c, i):
        return lax.cond(
            i > 100,
            lambda c: c + jnp.full((4096, 4096),
                                   np.float32(2.0)).sum(0)[:2048],
            lambda c: c * 0.5, c), None
    return lax.scan(body, x, jnp.arange(3))[0]


def p_never_taken(x):
    """The fold evaluates a cond branch that never runs (i > 100 over a
    3-step scan): a 16 MiB iota, multiply and exp behind one [2048] sum."""
    def body(c, i):
        return lax.cond(
            i > 100,
            lambda c: c + jnp.exp(
                jnp.arange(2048 * 2048, dtype=jnp.float32).reshape(-1, 2048)
                * np.float32(1e-9)).sum(0) + c[0],
            lambda c: c * 0.5, c), None
    return lax.scan(body, x, jnp.arange(3))[0]


# --- an msl_scan loop inside a body that folds through leaves ---------------

def p_msl_leaf(x):
    """An outer scan whose body folds a payload through hoisted literals
    (`read N hoisted`) and hands it to an inner scan msl_scan compiles into
    one kernel (`msl_scan: compiled plan`)."""
    return _u_scan(_u_inner_msl)(x)


PROGRAMS = {name: (f, lambda: (_x(), POS)) for name, f in CASES.items()}
PROGRAMS.update({
    "rank0": (p_rank0, lambda: (X16,)),
    "p_bf16": (p_bf16, lambda: (X16,)),
    "f16": (p_f16, lambda: (X16,)),
    "int4": (p_int4, lambda: (X16,)),
    "int_bool": (p_int_bool, lambda: (X16,)),
    "rng_const_key": (p_rng_const_key, lambda: (X16,)),
    "grad_remat_scan": (p_grad_remat_scan, lambda: (X16,)),
    "vmap_scan": (p_vmap_scan, lambda: (X16,)),
    "while_dyn0": (p_while_dyn, lambda: (X16, np.int32(0))),
    "while_dyn7": (p_while_dyn, lambda: (X16, np.int32(7))),
    "const_carries_unroll": (p_const_carries_unroll, lambda: (X16,)),
    "const_carries_body": (p_const_carries_body, lambda: (X16,)),
    "const_carries_only": (p_const_carries_only, lambda: (X16,)),
    "splat": (p_splat, lambda: (X2K,)),
    "uniform_dus": (p_uniform_dus, lambda: (X16,)),
    "uniform_dot": (p_uniform_dot, lambda: (X16,)),
    "splat_dslice": (p_splat_dslice, lambda: (X2K,)),
    "dot_uniform": (_dot_body(True), lambda: (X2K,)),
    "dot_dense": (_dot_body(False), lambda: (X2K,)),
    "never_taken": (p_never_taken, lambda: (X2K,)),
    "never_taken_sum": (p_never_taken_sum, lambda: (X2K,)),
    "msl_leaf": (p_msl_leaf, lambda: (UX,)),
    "chain8": (_chain(8), lambda: (_x(), POS)),
    "chain14": (_chain(14), lambda: (_x(), POS)),
})
PROGRAMS.update({name: (_near(mk), lambda: (IDX,)) for name, mk in NEAR.items()})
PROGRAMS.update({name: (f, a) for name, (f, a, _) in ALIAS.items()})
PROGRAMS["alias_main"] = MAIN_UNROLL[:2]
PROGRAMS.update(PROGRAMS_EXTRA_ALIAS)
PROGRAMS.update({name: (f, lambda: (UX,))
                 for name, (f, _) in UNIFORM_READERS.items()})


# --- narration --------------------------------------------------------------

# One child per (programs, env): each program is jitted and executed on the
# metal device behind a `### case <name>` marker on stderr, so the parent can
# cut the narration and the tape dump into per-program segments.
_CHILD = """
import sys, numpy as np, jax
sys.path.insert(0, ".")
import test_fold_hoisted as t
with jax.default_device(jax.devices("metal")[0]):
    for name in sys.argv[1:]:
        f, args = t.PROGRAMS[name]
        sys.stderr.write("### case %s\\n" % name)
        sys.stderr.flush()
        jax.tree.map(np.asarray, jax.jit(f)(*args()))
"""

# Values under an env the parent cannot set (METALJAX_* is read once, at
# plugin load): metal against CPU in the child, which fails on a mismatch.
_VALUES = """
import sys, numpy as np, jax
sys.path.insert(0, ".")
import test_fold_hoisted as t
rtol = float(sys.argv[1])
for name in sys.argv[2:]:
    f, args = t.PROGRAMS[name]
    with jax.default_device(jax.devices("metal")[0]):
        got = [np.asarray(v) for v in jax.tree.leaves(jax.jit(f)(*args()))]
    with jax.default_device(jax.devices("cpu")[0]):
        want = [np.asarray(v) for v in jax.tree.leaves(jax.jit(f)(*args()))]
    assert len(got) == len(want), (name, len(got), len(want))
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.dtype == w.dtype, (
            name, g.shape, w.shape, g.dtype, w.dtype)
        np.testing.assert_allclose(g, w, rtol=rtol, atol=rtol, err_msg=name)
"""

_FOLD = re.compile(r"fold: (\d+) const entries -> (\d+) payloads "
                   r"\(([0-9.]+) MB\)")
_LEAVES = re.compile(r"fold: read (\d+) hoisted constant capture\(s\) as "
                     r"leaves(?: \(evaluation peak ([0-9.]+) MB\))?")
_VIEWS = re.compile(r"fold: (\d+) uniform payload\(s\) stored as views "
                    r"\(([0-9.]+) MB not materialized\)")
_RETRY = "fold: retrying without the hoisted leaves"
_DENSE = re.compile(r"fold: (\d+) uniform payload\(s\) held dense for a "
                    r"reader that is not lazy \(([0-9.]+) MB\)")
_CAP = "still rejected after"
_EVAL_BOUND = "over METALJAX_FOLD_EVAL_MB"
_KEPT = re.compile(r"fold: kept (\d+) size-1 payload\(s\)")
# A transcendental inside a region (indented by the dump), by op name.
_BODY_OP = r"^[ \t]+\[tape\] stablehlo\.{op} "


@functools.lru_cache(maxsize=None)
def _segments(names, env=()):
    text = tape_of(_CHILD, debug=True, argv=names, env=dict(env))
    parts = re.split(r"^### case (\S+)\n", text, flags=re.M)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _seg(name, env=()):
    return _segments((name,), tuple(sorted(env)))[name]


def _folds(text):
    return [(int(a), int(b), float(c)) for a, b, c in _FOLD.findall(text)]


def _leaves(text):
    return [int(m.group(1)) for m in _LEAVES.finditer(text)]


def _body_ops(text, *ops):
    return sum(len(re.findall(_BODY_OP.format(op=op), text, flags=re.M))
               for op in ops)


_TABLE_OPS = ("exponential", "cosine", "sine")


# --- values -----------------------------------------------------------------

@pytest.mark.parametrize("name", ["yarn", "nested", "cond", "mixed"])
def test_scan_table_matches_cpu(name):
    # The table's arguments reach ~8e3 rad, where f32 sin/cos of the SAME
    # argument differ by a few ULP across backends; 26 rotations compound it.
    check(CASES[name], _x(), POS, rtol=2e-4, atol=2e-4)


def test_folded_table_matches_cpu():
    """The table itself, returned from inside a scan body (the scan's stacked
    output is the folded payload, read once per iteration)."""
    def f(pos):
        def body(p, _):
            return p + 1, _table()[p % N]
        return lax.scan(body, pos, None, length=5)[1]
    check(f, POS, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("name,rtol", [
    ("retry", 1e-4), ("retry_yarn", 2e-4), ("size1_iota", 1e-5),
    ("size1_complex", 1e-5), ("bf16", 2e-2)])
def test_size1_and_bf16_values_match_cpu(name, rtol):
    check(CASES[name], _x(), POS, rtol=rtol, atol=rtol)


_PORTED = {
    # name: (rtol, atol, the narration child's env)
    "rank0": (1e-6, 1e-6, ()),
    "p_bf16": (1e-2, 1e-2, ()),
    "f16": (1e-3, 1e-3, ()),
    "int4": (0, 0, ()),
    "int_bool": (0, 0, ()),
    "rng_const_key": (1e-6, 1e-6, ()),
    "grad_remat_scan": (2e-5, 1e-6, ()),
    "vmap_scan": (1e-5, 1e-5, ()),
    "while_dyn0": (1e-5, 1e-5, ()),
    "while_dyn7": (1e-5, 1e-5, ()),
    # msl_scan takes these loops whole; the fold shows with it off.
    "const_carries_unroll": (1e-5, 1e-5, (("METALJAX_MSL", "0"),)),
    "const_carries_body": (1e-5, 1e-5, (("METALJAX_MSL", "0"),)),
    "const_carries_only": (1e-5, 1e-5, (("METALJAX_MSL", "0"),)),
}


@pytest.mark.parametrize("name", list(_PORTED))
def test_ported_case_matches_cpu(name):
    f, args = PROGRAMS[name]
    rtol, atol, _ = _PORTED[name]
    check(f, *args(), rtol=rtol, atol=atol)


# while_dyn7 is the same executable as while_dyn0 (the trip count is an
# argument): one compile, one narration, so it is only a VALUE case.
_PORTED_NARRATED = [n for n in _PORTED if n != "while_dyn7"]


@pytest.mark.parametrize("name", _PORTED_NARRATED)
def test_ported_case_reads_leaves(name):
    env = _PORTED[name][2]
    seg = _segments(tuple(n for n in _PORTED_NARRATED
                          if _PORTED[n][2] == env), env)[name]
    assert _leaves(seg) and min(_leaves(seg)) > 0, seg[-2000:]


# --- the fold is taken ------------------------------------------------------

@pytest.mark.parametrize("name,min_mb,frames", [
    ("yarn", 1.9, 1),       # the 2 MiB table, in the scan body
    ("nested", 1.9, 1),     # in the INNER body: leaves through two frames
    ("cond", 0.9, 2),       # in each branch of the case (2 and 1 MiB)
])
def test_hoisted_table_folds(name, min_mb, frames):
    seg = _seg(name)
    folds, leaves = _folds(seg), _leaves(seg)
    big = [f for f in folds if f[2] >= min_mb]
    assert len(big) >= frames, (folds, leaves)
    assert len(leaves) >= frames and min(leaves) > 0, (folds, leaves)


@pytest.mark.parametrize("name", ["yarn", "nested", "cond"])
def test_hoisted_table_leaves_the_body(name):
    """Timing-free: the table's transcendentals are gone from every region
    of the tape (0.12.0 keeps 4, 4 and 8 of them)."""
    seg = _seg(name)
    assert _body_ops(seg, *_TABLE_OPS) == 0, seg[-3000:]


def test_carry_dependent_table_stays_in_the_body():
    """The positive control: the mixed table reads the carry, so its exp,
    cos and sin stay on the body's tape."""
    seg = _seg("mixed")
    assert _body_ops(seg, *_TABLE_OPS) >= 1, seg[-3000:]


def test_carry_dependent_table_does_not_fold():
    """Only the 32 frequencies may fold; the [N, 32] table reads the carry."""
    folds = _folds(_seg("mixed"))
    assert folds and all(mb < 1.0 for _, _, mb in folds), folds


def test_fold_hoisted_off_restores_the_old_fold():
    """METALJAX_FOLD_HOISTED=0: the fold reads no hoisted leaf and the table
    is rebuilt in the body, as in 0.12.0.  (That the whole tape is the 0.12.0
    tape is a release-level identity check over the tape corpora; on this
    file's cases the dumps were identical on 2026-11-30.)"""
    seg = _seg("yarn", (("METALJAX_FOLD_HOISTED", "0"),))
    assert not _LEAVES.search(seg), seg[-2000:]
    assert all(mb < 1.0 for _, _, mb in _folds(seg))
    assert _body_ops(seg, *_TABLE_OPS) > 0, seg[-3000:]


def test_inline_body_folds_like_a_called_body():
    """The folded table is the one the same body folds behind a func.call
    (jax 0.11's shape, still what a jitted callee lowers to): bit for bit.
    Unfolded, the table is recomputed inside a fused kernel and differs in
    the last bits of some rows."""
    x = _x()

    def via(layer):
        def g(x, pos):
            def body(c, _):
                x, p = c
                return (layer(x, p), p + 7), None
            return lax.scan(body, (x, pos), None, length=26)[0][0]
        return g

    def layer(x, p):
        return _rotate(x, _table()[p % N])

    inline = run_metal(via(layer), x, POS)[0]
    called = run_metal(via(jax.jit(layer)), x, POS)[0]
    assert inline.tobytes() == called.tobytes(), np.abs(inline - called).max()


# --- kernel launches per call (what row 10 actually lost) -------------------
#
# Each arm is compiled and run once, then called once more between markers;
# the executor's METALJAX_DEBUG statistics line for that warm call
# (`jit_<name>: ... dispatches=N`, runtime.cc) is the count, as in
# tests/test_linalg.py's routing test.

_DISPATCH_CHILD = """
import sys, numpy as np, jax
from jax import lax
sys.path.insert(0, ".")
import test_fold_hoisted as t


def via(layer, name):
    def g(x, pos):
        def body(c, _):
            x, p = c
            return (layer(x, p), p + 7), None
        return lax.scan(body, (x, pos), None, length=26)[0][0]
    g.__name__ = name
    return jax.jit(g), (t._x(), t.POS)


def layer(x, p):
    return t._rotate(x, t._table()[p % t.N])


def named(name, prog):
    f, args = t.PROGRAMS[prog]
    def g(*a):
        return f(*a)
    g.__name__ = name
    return jax.jit(g), args()


arms = {"inline": lambda: via(layer, "arm_inline"),
        "called": lambda: via(jax.jit(layer), "arm_called"),
        "uniform": lambda: named("arm_uniform", "dot_uniform"),
        "dense": lambda: named("arm_dense", "dot_dense")}
with jax.default_device(jax.devices("metal")[0]):
    for name in sys.argv[1:]:
        f, args = arms[name]()
        jax.tree.map(np.asarray, f(*args))          # compile + first call
        sys.stderr.write("@@WARM %s\\n" % name)
        sys.stderr.flush()
        jax.tree.map(np.asarray, f(*args))
        sys.stderr.write("@@DONE %s\\n" % name)
        sys.stderr.flush()
"""


def _dispatches(arms, env=None):
    narr = tape_of(_DISPATCH_CHILD, debug=True, env=env, argv=arms)
    out = {}
    for arm in arms:
        warm = narr.split("@@WARM %s\n" % arm, 1)[1].split(
            "@@DONE %s\n" % arm, 1)[0]
        d = [int(v) for v in re.findall(
            r"jit_arm_%s: .*? dispatches=(\d+)" % arm, warm)]
        # Fail closed: no statistics line means nothing was measured.
        assert len(d) == 1, (arm, d, warm[-2000:])
        out[arm] = d[0]
    return out


def test_inline_scan_body_launches_no_more_than_a_called_one():
    """An inlined scan body (jax 0.12's shape) launches no more kernels per
    call than the same body behind a func.call (jax 0.11's): with the table
    folded both arms run the same kernels.  The 0.12.0 fold fails this
    (327 vs 314 on the 2026-11-30 binaries).  Today `<=` holds by EQUALITY
    (314 == 314), so an unrelated lowering difference between an inline and
    a called body fails it too -- loudly, the safe direction."""
    d = _dispatches(("inline", "called"))
    assert d["inline"] <= d["called"], d


def test_the_dispatch_guard_sees_the_unfolded_body():
    """The control: with the leaves off (the 0.12.0 fold) the same metric
    tells the arms apart, or the test above has gone vacuous."""
    d = _dispatches(("inline", "called"), {"METALJAX_FOLD_HOISTED": "0"})
    assert d["inline"] > d["called"], d


def test_uniform_dot_weight_launches_like_its_dense_twin():
    """A uniform folded weight read by a matmul is held dense: as a
    zero-stride view MLX copies it to contiguous on every call (one more
    dispatch per step, 1.5x the step time and +0.6 GB of transients in the
    review's [2048, 2048] measurement)."""
    d = _dispatches(("uniform", "dense"))
    assert d["uniform"] == d["dense"], d


# --- the size-1 guard -------------------------------------------------------

def test_stray_size1_payload_does_not_cost_the_table():
    """One non-round-tripping [1] f32 computed from a hoisted literal is kept
    on the tape alone; the table that needs a leaf still folds (the draft of
    this fix gave the whole leaf pass up and rebuilt the table)."""
    seg = _seg("retry_yarn")
    assert any(mb >= 1.9 for _, _, mb in _folds(seg)), seg[-3000:]
    assert _KEPT.search(seg) and _RETRY not in seg, seg[-3000:]


def test_size1_payload_keeps_the_leafless_fold():
    """The same stray scalar next to an iota-only table: the table folds
    (it did on 0.12.0 too), and nothing is retried."""
    seg = _seg("retry")
    assert any(mb >= 0.9 for _, _, mb in _folds(seg)), seg[-3000:]
    assert _RETRY not in seg, seg[-3000:]
    # Only the stray scalar's own sine is left in the body.
    assert _body_ops(seg, "sine") <= 1, seg[-3000:]


@pytest.mark.parametrize("name,op", [("size1_iota", "cosine"),
                                     ("size1_complex", "tanh")])
def test_size1_payload_beside_a_table(name, op):
    """A rejected [1] f32 (and a [1] complex64 with its parts) in the frame
    of a 1 MiB table: the table folds and leaves the body."""
    seg = _seg(name)
    assert _KEPT.search(seg), seg[-3000:]
    assert any(mb >= 0.9 for _, _, mb in _folds(seg)), seg[-3000:]
    assert _body_ops(seg, op) == 0, seg[-3000:]


@pytest.mark.parametrize("name", ["chain8", "chain14"])
def test_size1_chain_does_not_cost_the_table(name):
    """A chain of 8 (14) rejected [1] f32 links beside the table that needs a
    leaf: the chain's whole size-1 cone is demoted in ONE round, so the table
    folds.  (Demoting one link per round, the previous draft spent its 16
    rounds on 8 links and fell back to the leafless fold.)"""
    seg = _segments(("chain8", "chain14"))[name]
    assert any(mb >= 1.9 for _, _, mb in _folds(seg)), seg[-3000:]
    assert len(_KEPT.findall(seg)) <= 1, _KEPT.findall(seg)
    assert _CAP not in seg and _RETRY not in seg, seg[-3000:]


@pytest.mark.parametrize("name", ["chain8", "chain14"])
def test_size1_chain_values(name):
    f, args = PROGRAMS[name]
    check(f, *args(), rtol=2e-4, atol=2e-4)


# --- the uniform rule -------------------------------------------------------

def test_uniform_payload_is_a_view():
    """jnp.full * 3 + 1 inside a body, read by a multiply: folded, and held
    as one element, not as 8 MiB for the executable's lifetime."""
    seg = _seg("splat")
    views = [(int(a), float(b)) for a, b in _VIEWS.findall(seg)]
    assert views and max(mb for _, mb in views) >= 7.9, seg[-3000:]
    folds = _folds(seg)
    assert folds and all(mb < 1.0 for _, _, mb in folds), seg[-3000:]
    assert not _DENSE.search(seg), seg[-3000:]


def test_uniform_payload_with_a_strict_reader_is_dense():
    """The same payload read by a dynamic slice (not an elementwise op or a
    pure view) is held dense: folded, 8 MiB materialized, no view."""
    seg = _seg("splat_dslice")
    dense = [float(b) for _, b in _DENSE.findall(seg)]
    assert dense and max(dense) >= 7.9, seg[-3000:]
    assert not _VIEWS.search(seg), seg[-3000:]
    assert any(mb >= 7.9 for _, _, mb in _folds(seg)), seg[-3000:]


@pytest.mark.parametrize("name,tol", [("splat", 0.0), ("splat_dslice", 0.0),
                                      ("uniform_dus", 1e-6),
                                      ("uniform_dot", 1e-5),
                                      ("dot_uniform", 1e-5),
                                      ("dot_dense", 1e-5)])
def test_uniform_payload_values(name, tol):
    # splat: 0.375 * 3 + 1 is exact in f32, so the view must be bit-exact.
    f, args = PROGRAMS[name]
    check(f, *args(), rtol=tol, atol=tol)


@pytest.mark.parametrize("name", list(NEAR))
def test_near_uniform_payload_is_not_a_view(name):
    """All elements equal but one (the last, the first, one +0 among -0s, the
    last of a bf16): folded, never taken by the uniform rule, and every
    element read back bit for bit (integer bitcasts) against the CPU."""
    seg = _segments(tuple(NEAR))[name]
    assert _folds(seg), seg[-3000:]
    assert "uniform payload(s)" not in seg, seg[-3000:]
    f, args = PROGRAMS[name]
    check(f, *args())


@pytest.mark.parametrize("name", list(UNIFORM_READERS))
def test_uniform_payload_readers(name):
    """A uniform payload read by a reduce (either axis), a reduce_window, a
    sort key, a convolution (kernel or lhs), a scatter-add, an inner msl
    kernel, or returned from the program: none of these reads a zero-stride
    view in place, so each is held dense (and narrated so); the values
    match the CPU (bitwise where the review's probe measured them so)."""
    seg = _segments(tuple(UNIFORM_READERS))[name]
    assert _DENSE.search(seg), seg[-3000:]
    assert not _VIEWS.search(seg), seg[-3000:]
    f, tol = UNIFORM_READERS[name]
    if tol == 0:
        got, want = run_metal(f, UX), None
        with jax.default_device(jax.devices("cpu")[0]):
            want = [np.asarray(v) for v in jax.tree.leaves(jax.jit(f)(UX))]
        assert len(got) == len(want)
        for g, w in zip(got, want):
            assert g.tobytes() == w.tobytes(), np.abs(g - w).max()
    else:
        check(f, UX, rtol=tol, atol=tol)


# --- bounds -----------------------------------------------------------------

def test_bf16_table_folds():
    seg = _seg("bf16")
    assert any(mb >= 0.4 for _, _, mb in _folds(seg)), seg[-3000:]
    assert _LEAVES.search(seg), seg[-3000:]


def test_fold_max_mb_bounds_leaf_payloads():
    # MAX_MB=0: nothing folds through a leaf, and the table stays in the body
    # (the yarn frame prints no fold line at all then, so the positive sign
    # is the tape).  (MAX_MB=1 folds the table's two 1 MiB f32 feeders,
    # 2.0 MB in total: the narration gives totals only, so a per-payload
    # bound cannot be asserted from it.)
    seg = _seg("yarn", (("METALJAX_FOLD_MAX_MB", "0"),))
    assert not _LEAVES.search(seg), seg[-3000:]
    assert _body_ops(seg, *_TABLE_OPS) > 0, seg[-3000:]
    assert all(mb == 0.0 for _, _, mb in _folds(seg)), _folds(seg)


def test_fold_total_mb_bounds_leaf_payloads():
    # Per FRAME: TOTAL_MB caps one frame's payloads, not an executable's.
    seg = _seg("yarn", (("METALJAX_FOLD_TOTAL_MB", "1"),))
    folds = _folds(seg)
    assert folds and all(mb <= 1.0 for _, _, mb in folds), folds


@pytest.mark.parametrize("env", [{"METALJAX_FOLD_MAX_MB": "0"},
                                 {"METALJAX_FOLD_HOISTED": "0"},
                                 {"METALJAX_FOLD_EVAL_MB": "0"}])
def test_values_under_off_arms(env):
    tape_of(_VALUES, argv=("2e-4", "yarn", "retry_yarn", "size1_complex"),
            env=env)


def test_never_taken_branch_folds_under_the_default_bound():
    """The untaken branch's interior (16 MiB iota, multiply and exp) is
    evaluated through the leaves at the default bound, and the narration
    reports its estimated peak."""
    seg = _seg("never_taken")
    peaks = [float(m.group(2)) for m in _LEAVES.finditer(seg) if m.group(2)]
    # Measured 32.0 (the iota and the exp live at once): a 2x over- or
    # under-count fails.
    assert peaks and 24.0 <= max(peaks) <= 48.0, seg[-3000:]


_BIG_UNTAKEN = """
import numpy as np, jax, jax.numpy as jnp
from jax import lax


def f(x):
    # A branch that never runs over a 256 MiB iota: estimated, never
    # evaluated (the bound is checked before the throwaway Program runs).
    def body(c, i):
        return lax.cond(
            i > 100,
            lambda c: c + jnp.exp(jnp.arange(1024 * 4096 * 16,
                                             dtype=jnp.float32
                                             ).reshape(-1, 2048)
                                  * np.float32(1e-9)).sum(0) + c[0],
            lambda c: c * 0.5, c), None
    return lax.scan(body, x, jnp.arange(3))[0]


x = np.ones((2048,), np.float32)
with jax.default_device(jax.devices("metal")[0]):
    np.testing.assert_array_equal(np.asarray(jax.jit(f)(x)), x * 0.125)
"""


def test_eval_bound_default_refuses_a_big_interior():
    """At the DEFAULT bound (no knob set): the interior is estimated at
    512 MB, over METALJAX_FOLD_EVAL_MB=256, and the frame gives the leaves
    up."""
    narr = tape_of(_BIG_UNTAKEN, debug=True,
                   env={"METALJAX_FOLD_EVAL_MB": None})
    assert "over METALJAX_FOLD_EVAL_MB=256" in narr, narr[-2000:]
    assert _RETRY in narr, narr[-2000:]


def test_eval_bound_charges_a_densified_broadcast():
    """A never-taken reduce of a 64 MiB splat: the broadcast feeds a reduce,
    which MLX densifies, so the estimate charges its 64 MiB and
    METALJAX_FOLD_EVAL_MB=16 gives the leaves up (the previous estimate read
    0.0 MB and the evaluation allocated the 64 MiB at compile time); values
    still match the CPU."""
    env = (("METALJAX_FOLD_EVAL_MB", "16"),)
    seg = _seg("never_taken_sum", env)
    assert _EVAL_BOUND in seg and _RETRY in seg, seg[-3000:]
    assert not _LEAVES.search(seg), seg[-3000:]
    tape_of(_VALUES, argv=("0", "never_taken_sum"), env=dict(env))


def test_eval_bound_gives_up_the_leaves():
    """METALJAX_FOLD_EVAL_MB below the interior: the frame gives the leaves
    up (the rerun-without-leaves path) and folds what 0.12.0 folded (at
    most the bare iota); the values still match the CPU."""
    env = (("METALJAX_FOLD_EVAL_MB", "8"),)
    seg = _seg("never_taken", env)
    assert _EVAL_BOUND in seg and _RETRY in seg, seg[-3000:]
    assert not _LEAVES.search(seg), seg[-3000:]
    tape_of(_VALUES, argv=("1e-5", "never_taken"), env=dict(env))


def test_never_taken_values():
    f, args = PROGRAMS["never_taken"]
    check(f, *args(), rtol=1e-5, atol=1e-5)


# --- what the leaves must not move ------------------------------------------

def test_msl_plan_is_unchanged_by_the_leaves():
    """msl_scan plans a loop from its IR; the leaves change the body's tape
    only.  In a segment that both folds through leaves (the outer body) and
    compiles an msl plan (the inner scan reading the folded payload), the
    plan line is the same with the leaves on and off."""
    plan = re.compile(r"msl_scan: compiled plan .*")
    seg_on = _seg("msl_leaf")
    seg_off = _seg("msl_leaf", (("METALJAX_FOLD_HOISTED", "0"),))
    assert _leaves(seg_on) and min(_leaves(seg_on)) > 0, seg_on[-3000:]
    assert not _LEAVES.search(seg_off), seg_off[-3000:]
    on, off = plan.findall(seg_on), plan.findall(seg_off)
    assert on and on == off, (on, off)
    f, args = PROGRAMS["msl_leaf"]
    check(f, *args(), rtol=1e-6, atol=1e-6)


def carry_consts(x, pos):
    """Two carries the fold turns into constants of EQUAL value, in a body
    small enough to be compiled."""
    def body(c, _):
        h, a, b = c
        a = jnp.sin(jnp.arange(2 * HALF, dtype=jnp.float32) * 0.3)
        b = jnp.sin(jnp.arange(2 * HALF, dtype=jnp.float32) * 0.3) * 1.0
        return (h * 0.5 + a + b, a, b), None
    z = jnp.zeros(2 * HALF, jnp.float32)
    return lax.scan(body, (x, z, z), None, length=5)[0]


CASES["carry"] = carry_consts
PROGRAMS["carry"] = (carry_consts, lambda: (_x(), POS))


def test_folded_carry_outputs_match_cpu():
    check(carry_consts, _x(), POS, rtol=1e-5, atol=1e-5)


def test_folded_carry_outputs_are_anchored():
    """MLX's compiler keys a traced constant output by value (the 0.2.2
    collision: two equal-valued constant outputs killed the compiled call),
    so the lowering anchors the outputs with no data path from an argument.
    `UnderivedOutputs` reads that off the IR, where these carries derive
    from captures; the fold made them constants of the tape, and they are
    anchored too (body outputs 2 and 3: the loop counter is output 0)."""
    text = tape_of(_CHILD, argv=("carry",),
                   env={"METALJAX_MSL": "0", "METALJAX_DEBUG": None})
    anchors = re.findall(r"compile anchors ([0-9,]*) max_repeat", text)
    assert any({"2", "3"} <= set(a.split(",")) for a in anchors), anchors


# --- the capture-alias rule: compiled loops stay compiled -------------------

_ALIAS_CHILD = """
import sys, numpy as np, jax
sys.path.insert(0, ".")
import test_fold_hoisted as t
with jax.default_device(jax.devices("metal")[0]):
    for name in sys.argv[1:]:
        f, args = t.PROGRAMS[name]
        a = args()
        g = jax.jit(f)
        print("@@CALL", name, flush=True)
        sys.stderr.write("@@CALL %s\\n" % name)
        sys.stderr.flush()
        jax.tree.map(np.asarray, g(*a))
        jax.tree.map(np.asarray, g(*a))
        print("@@DONE", name, flush=True)
        sys.stderr.write("@@DONE %s\\n" % name)
        sys.stderr.flush()
"""

_COUNTERS = ("compiles", "compiled_calls", "drops")


@functools.lru_cache(maxsize=None)
def _alias_run(name, hoisted):
    """(narration of both calls -- stdout and stderr, where the runtime's
    `[metaljax]` lines and the per-call statistics go --, the counters of
    the program's two calls), under the case's own env."""
    import os
    import subprocess
    import sys
    case_env = ALIAS[name][2] if name in ALIAS else MAIN_UNROLL[2]
    env = dict(os.environ, METALJAX_DEBUG="1", **case_env)
    env.pop("METALJAX_DUMP_TAPE", None)
    if not hoisted:
        env["METALJAX_FOLD_HOISTED"] = "0"
    r = subprocess.run([sys.executable, "-c", _ALIAS_CHILD, name], env=env,
                       capture_output=True, text=True, timeout=300,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])

    def seg(text):
        return text.split("@@CALL %s\n" % name, 1)[1].split(
            "@@DONE %s\n" % name, 1)[0]
    text = seg(r.stdout) + seg(r.stderr)
    stats = re.findall(r"\] jit_%s: (.*)" % name, text)
    # Fail closed: one statistics line per call.
    assert len(stats) == 2, (name, stats, text[-3000:])
    counters = [{k: re.search(r"\b%s=(\S+)" % k, line).group(1)
                 for k in _COUNTERS} for line in stats]
    return text, counters


_FAILED_TRACE = ("uncaptured inputs", "compiled while body failed",
                 "chunked loop failed", "variant failed")


@pytest.mark.parametrize("name", list(ALIAS))
def test_folded_capture_alias_keeps_the_loop_compiled(name):
    """A fold payload must never BE a capture's array: with the leaves on,
    the compiled chunk / body / specialized variant / msl-carrying chunk
    keeps exactly the compiled path the leafless fold gets (compiles,
    compiled_calls, drops), drops nothing, and never reports a failed
    trace.  (On j012-fold3 they fell back: `chunked loop failed ([compile]
    Attempting to compile a function with uncaptured inputs ...)`,
    `compiled while body failed; retrying eagerly`.)"""
    on, c_on = _alias_run(name, True)
    off, c_off = _alias_run(name, False)
    for bad in _FAILED_TRACE:
        assert bad not in on, (bad, on[-3000:])
    assert all(c["drops"] == "0/0" for c in c_on), c_on
    assert c_on == c_off, (c_on, c_off)
    # The compiled path really ran (equal counters would also hold if both
    # arms had run eagerly): the first call built a trace and replayed it.
    assert int(c_on[0]["compiles"]) >= 1, c_on
    assert int(c_on[0]["compiled_calls"]) >= 1, c_on
    # ...in the form this case is about:
    marker = {"alias_chunk": r"chunked loop:",
              "alias_body": r"while gate: .* body_compile=[1-9]",
              "alias_spec": r"loop specialize: trip=",
              "alias_msl": r"msl_scan: compiled plan"}[name]
    assert re.search(marker, on), on[-3000:]
    if name == "alias_body":
        assert "chunked loop:" not in on, on[-3000:]
    if name == "alias_msl":
        assert "chunked loop:" in on, on[-3000:]
    # The hazard was really there: the fold kept identity converts of a
    # capture on the tape.
    assert "would be a hoisted leaf itself" in on, on[-3000:]


@pytest.mark.parametrize("name", list(ALIAS))
def test_folded_capture_alias_values(name):
    """Values against the CPU UNDER THE CASE'S OWN ENV (METALJAX_MSL=0 for
    the chunk, body and specialization cases: with msl_scan on, those loops
    would be kernels, not the compiled paths the rule protects)."""
    tape_of(_VALUES, argv=("1e-5", name), env=dict(ALIAS[name][2]))


def test_unrolled_body_in_a_compiled_main():
    """Not an alias hazard, pinned as such: FoldConstants runs on region
    frames only, and a short scan unrolled into a compiled @main is
    interpreted inside main's trace, whose inputs are main's arguments --
    a payload equal to a main constant is a constant there.  The main is
    compiled, nothing fails, and the values match the CPU."""
    on, c_on = _alias_run("alias_main", True)
    for bad in _FAILED_TRACE:
        assert bad not in on, (bad, on[-3000:])
    assert re.search(r"main: pure=1 .*compile=1", on), on[-3000:]
    assert all(c["drops"] == "0/0" for c in c_on), c_on
    tape_of(_VALUES, argv=("1e-5", "alias_main"), env=dict(MAIN_UNROLL[2]))


def test_alias_kept_leaves_are_not_narrated_as_a_leaf_fold():
    """A leafless iota/sin table beside clip scalars read only by same-dtype
    converts: the converts stay on the tape, and since no remaining payload
    reads a leaf the pass prints no `read N hoisted` line (it did on
    j012-fold4) -- its fold lines are the leafless fold's (HOISTED=0)."""
    on = _seg("alias_leafless")
    off = _seg("alias_leafless", (("METALJAX_FOLD_HOISTED", "0"),))
    assert "would be a hoisted leaf itself" in on, on[-3000:]
    assert not _LEAVES.search(on), on[-3000:]
    assert _folds(on) and _folds(on) == _folds(off), (_folds(on), _folds(off))
    check(alias_leafless, _x(), POS, rtol=1e-4, atol=1e-4)


# --- a size-1 -0.0 payload in a region frame (the merged literal rule) ------
#
# The 0.12.1 merge carried the vendored MLX's literal rule (`LiteralSafe`:
# no -0.0 of any float width is baked into a fused kernel) into this fold's
# size-1 guard.  A REGION frame computes a [1] payload whose value is -0.0
# and reads it through an add and a divide, so the sign shows (1 / (x + p) at
# x = -0.0 is -inf; a +0.0 would read +inf).  The payload comes from iotas
# in the frame (folded with or without leaves) or from a constant XLA hoists
# out of it (a leaf in a cond branch; a scan's constant arrives as a while
# OPERAND instead, so that form does not fold in a scan body at all).  With
# the hoisted fold on, a folded entry is DEMOTED (kept on the tape, "kept N
# size-1 payload(s)"); under METALJAX_FOLD_HOISTED=0 the iota form gives the
# frame's fold up ("not literal-safe; keeping the literal tape") and the
# hoisted form does not fold.  Bits against XLA:CPU in every case.

_NZ_DTYPES = {"f32": jnp.float32, "f16": jnp.float16, "bf16": jnp.bfloat16}


def _nz_payload(src, dt):
    if src == "iota":
        # no constant anywhere (jnp.arange(1) would be one, and XLA hoists
        # it): -(iota - iota), computed in the frame, folds without leaves
        i = lax.broadcasted_iota(dt, (1,), 0)
        return -(i - i)                                              # [1] -0.0
    z = jnp.asarray(np.array([1.0, 2.0, 3.0], np.float32).astype(dt))
    return -(z[1:2] * jnp.asarray(0, dt))                            # [1] -0.0


def nz_program(region, src, dtname):
    dt = _NZ_DTYPES[dtname]

    def read(x):
        return jnp.asarray(1, dt) / (x + _nz_payload(src, dt))

    if region == "cond":
        return lambda x: lax.cond(x[1] < 10, read, lambda v: v, x)
    return lambda x: lax.scan(lambda c, _: (c, read(c)), x, None, length=3)[1]


def nz_input(dtname):
    return np.array([-0.0, -1.0, 2.0, -0.0, 0.5, -3.0, 0.0, -0.0],
                    np.float32).astype(_NZ_DTYPES[dtname])


_NZ_CHILD = """
import sys, numpy as np, jax
sys.path.insert(0, ".")
import test_fold_hoisted as t
region, src, dt = sys.argv[1:4]
f = jax.jit(t.nz_program(region, src, dt))
x = t.nz_input(dt)
with jax.default_device(jax.devices("metal")[0]):
    got = np.asarray(f(x))
with jax.default_device(jax.devices("cpu")[0]):
    want = np.asarray(f(x))
bits = lambda a: a.view({2: np.uint16, 4: np.uint32}[a.dtype.itemsize])
sys.stderr.write("NZ SAME %s\\n" % bool(np.array_equal(bits(got), bits(want))))
"""

_NOT_SAFE = "a size-1 payload is not literal-safe; keeping the literal tape"


@pytest.mark.parametrize("hoisted", ["1", "0"])
@pytest.mark.parametrize("src", ["iota", "hoisted"])
@pytest.mark.parametrize("region", ["cond", "scan"])
@pytest.mark.parametrize("dtname", sorted(_NZ_DTYPES))
def test_negative_zero_size1_payload(dtname, region, src, hoisted):
    out = tape_of(_NZ_CHILD, debug=True, argv=(region, src, dtname),
                  env={"METALJAX_FOLD_HOISTED": hoisted})
    assert "NZ SAME True" in out, out[-3000:]
    folds = src == "iota" or region == "cond"
    if hoisted == "1" and folds:
        m = _KEPT.search(out)
        assert m and int(m.group(1)) >= 1, out[-3000:]
    elif hoisted == "0" and src == "iota":
        assert _NOT_SAFE in out, out[-3000:]
    else:
        assert not _KEPT.search(out) and not _LEAVES.search(out), out[-3000:]
