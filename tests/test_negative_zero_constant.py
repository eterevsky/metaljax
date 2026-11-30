"""A baked scalar constant keeps its exact value, signed zeros included.

MLX inlines a size-1 constant of a fused kernel into the kernel source.
Through MLX v0.32.5 a -0.0 was printed as `-0`, an INTEGER literal, so the
kernel computed with +0.0: `x + (-0.0)` at x = -0.0 gave +0.0 (and 1/that
+inf) where XLA:CPU gives -0.0 (-inf).  The vendored MLX's fork branch
`compiled-negative-zero-constant` prints `-0.0`, and the plugin's own literal
guard (metal_lowering.cc `RoundTripsAsLiteral`) keeps every -0.0 out of kernel
source anyway: given the literal, the Metal compiler folds x + (-0.0) to x and
skips the add that flushes a denormal x.  Either fix alone keeps the sign
(both pass these tests).  These pin the behaviour end to end,
by bit pattern against jax-CPU, for rank-0 programs and rank-1 operands of
fewer and more than 8 elements, float32 / float16 / bfloat16 and complex64
(the plugin bakes rank-0 complex constants too).

Denormal operands are pinned only where Metal and CPU agree by bits.  They do
not agree, and nothing here pins, for f32 and bf16 `x + (-0.0)` and
`x * 1 + (-0.0)` at every shape (CPU folds the add away and keeps the
denormal; the GPU computes it and flushes to a zero of x's sign), nor for a
complex64 `x + (-0, -0)` over a rank-1 operand (same, per part).  f16 agrees
in every form (an f16 denormal is an f32 normal), and the rank-0 complex64
form agrees (CPU computes that add too).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

DTYPES = [jnp.float32, jnp.float16, jnp.bfloat16]


def _run(f, *args):
    out = []
    for dev in (jax.devices("metal")[0], jax.devices("cpu")[0]):
        moved = [jax.device_put(a, dev) for a in args]
        out.append(np.asarray(jax.jit(f, device=dev)(*moved)))
    return out


def _bits(a):
    a = np.asarray(a).reshape(-1)
    if a.dtype == np.complex64:
        return np.asarray(a).view(np.uint32)
    if a.dtype.itemsize == 2:
        return a.view(np.uint16)
    return a.view(np.uint32)


def _same_bits(f, *args):
    got, want = _run(f, *args)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert np.array_equal(_bits(got), _bits(want)), (got, want)


def _forms(dt):
    nz = dt(-0.0)
    return {
        "x + (-0.0)": lambda x: x + nz,
        "x * 1 + (-0.0)": lambda x: x * dt(1.0) + nz,
        "select(x > 0, x, -0.0)": lambda x: jnp.where(x > 0, x, nz),
        "copysign(1, x + (-0.0))": lambda x: jnp.copysign(dt(1.0), x + nz),
        "1 / (x + (-0.0))": lambda x: dt(1.0) / (x + nz),
    }


@pytest.mark.parametrize("dt", DTYPES, ids=lambda d: jnp.dtype(d).name)
@pytest.mark.parametrize("shape", [(), (5,), (12,)], ids=["rank0", "n5", "n12"])
def test_negative_zero_constant(dt, shape):
    # -0.0 and -1.0 inputs: x + (-0.0) at x = -0.0 must stay -0.0
    x = np.full(shape, -0.0, dtype=jnp.dtype(dt))
    if shape:
        x = np.where(np.arange(shape[0]) % 2 == 0, x, np.asarray(-1.0, x.dtype)).astype(x.dtype)
    for name, f in _forms(dt).items():
        _same_bits(f, x)


@pytest.mark.parametrize("shape", [(), (5,)], ids=["rank0", "n5"])
def test_negative_zero_complex_constant(shape):
    c = np.complex64(complex(-0.0, -0.0))
    x = np.full(shape, c, np.complex64)
    _same_bits(lambda x: x + c, x)
    # a value that needs 9 digits in each part
    d = np.complex64(complex(1 + 2.0**-23, -(1 + 2.0**-22)))
    _same_bits(lambda x: x + d, x)


# Denormal operands where Metal and CPU agree by bits (module docstring has
# the forms where they do not).  f32 / bf16: forms that do not hand the
# denormal itself back -- the select's compare, the sign of x + (-0.0), and
# 1 / (x + (-0.0)), which is inf either way (overflow on CPU, a flushed zero
# on the GPU); f16: every form.
_DEN = {jnp.float32: 1e-40, jnp.float16: 6e-8, jnp.bfloat16: 1e-40}
_FLUSH_SAFE = ("select(x > 0, x, -0.0)", "copysign(1, x + (-0.0))",
               "1 / (x + (-0.0))")


@pytest.mark.parametrize("dt", DTYPES, ids=lambda d: jnp.dtype(d).name)
@pytest.mark.parametrize("shape", [(), (5,), (12,)], ids=["rank0", "n5", "n12"])
@pytest.mark.parametrize("sign", [1, -1], ids=["pos", "neg"])
def test_negative_zero_constant_denormal(dt, shape, sign):
    d = np.asarray(sign * _DEN[dt], jnp.dtype(dt))
    assert d != 0 and abs(float(d)) < float(jnp.finfo(dt).tiny)
    x = np.full(shape, d, dtype=jnp.dtype(dt))
    if shape:
        x = np.where(np.arange(shape[0]) % 2 == 0, x,
                     np.asarray(-0.0, x.dtype)).astype(x.dtype)
    for name, f in _forms(dt).items():
        if dt is jnp.float16 or name in _FLUSH_SAFE:
            _same_bits(f, x)


@pytest.mark.parametrize("c", [complex(1e-40, -1e-40), complex(-1e-40, 1e-40)],
                         ids=["pos-neg", "neg-pos"])
def test_negative_zero_complex_constant_denormal(c):
    z = np.complex64(complex(-0.0, -0.0))
    _same_bits(lambda x: x + z, np.asarray(np.complex64(c)))
