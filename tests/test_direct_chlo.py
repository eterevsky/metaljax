"""chlo.cosh / sinh / acos / asin composites as ONE op, against XLA:CPU.

Since XLA 97b8433b (jax 0.12.1) XLA:CPU compiles these four CHLO ops as
direct elementwise ops (cpu_client.cc getCpuChloToHighLevelMhloOptions:
libm's coshf etc.), where it used to run their CHLO decompositions -- the
formulas the plugin inlined from the composites.  XLA:CPU's f32 cosh / sinh
moved by up to 24 ULP (cosh mean -9.8 ULP), leaving the decomposition 25 ULP
away; the plugin now lowers the composites to MLX's precise ops
(metal_lowering.cc `LowerDirectComposite`).  Budgets are the measured maxima
on frozen-j0121-jax-6ca0ea31 (port notes probes/trig_metal_direct.txt): f32
cosh / sinh max 2 ULP (cosh mean +0.35), acos / asin max 3; halves
bit-identical but for f16 arccos / sinh (1 ULP, `HALF`).

Known difference (round-2 review N4, new against 0.12.0, whose decomposition
flushed like CPU): f32 SUBNORMAL inputs of sinh and arcsin come back
unchanged (MLX's precise ops return x for tiny x), where XLA:CPU (DAZ) gives
the signed zero -- the denormal class of tan / log1p.  Not flushed: that is a
per-element select on the hot path (CLAUDE.md, perf-costing correctness
fixes need Oleg's sign-off); `test_subnormal_inputs_pass_through` pins it.
"""
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from helpers import run_metal, tape_of

F32 = {"cosh": (2, 0.40), "sinh": (2, 0.05), "arccos": (3, 0.25),
       "arcsin": (3, 0.05)}
# Halves, per (op, dtype), as measured (probes/trig_metal_direct.txt; round-2
# review T4): bit-identical except f16 arccos and sinh, 1 ULP on 0.02 % /
# 0.01 % of the points.
HALF = {("arccos", "float16"): (1, 0.001), ("sinh", "float16"): (1, 0.001)}


def _key(v):
    w = 8 * v.itemsize
    b = v.view({2: np.uint16, 4: np.uint32}[v.itemsize]).astype(np.int64)
    top = 1 << (w - 1)
    return np.where(b & top, -(b & (top - 1)), b)


def _inputs(name, dtype):
    rng = np.random.default_rng(5)
    if name in ("arccos", "arcsin"):
        x = np.concatenate([rng.uniform(-1, 1, 1 << 15),
                            [-1, 1, 0, -0.0, 1 - 2**-24, -1 + 2**-24, 1.5,
                             np.nan]])
    else:
        x = np.concatenate([rng.uniform(-90, 90, 1 << 15),
                            [0, -0.0, 1e-30, 88.7, 89.5, -89.5, np.inf,
                             np.nan]])
    with np.errstate(over="ignore"):
        return x.astype(np.float32).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, ml_dtypes.bfloat16])
@pytest.mark.parametrize("name", list(F32))
def test_against_cpu(name, dtype):
    f = getattr(jnp, name)
    x = _inputs(name, dtype)
    got = run_metal(f, x)[0]
    with jax.default_device(jax.devices("cpu")[0]):
        want = np.asarray(jax.jit(f)(x))
    nan = np.isnan(want.astype(np.float32))
    assert np.array_equal(np.isnan(got.astype(np.float32)), nan)
    d = (_key(got) - _key(want))[~nan]
    mx, bias = (F32[name] if dtype is np.float32 else
                HALF.get((name, np.dtype(dtype).name), (0, 0.0)))
    assert np.abs(d).max() <= mx, (name, int(np.abs(d).max()))
    assert abs(d.mean()) <= bias, (name, float(d.mean()))


@pytest.mark.parametrize("name,op", [("cosh", "metaljax.cosh"),
                                     ("sinh", "metaljax.sinh"),
                                     ("arccos", "metaljax.acos"),
                                     ("arcsin", "metaljax.asin")])
def test_the_composite_is_one_op(name, op):
    src = ("import jax, jax.numpy as jnp, numpy as np\n"
           "with jax.default_device(jax.devices('metal')[0]):\n"
           f"    np.asarray(jax.jit(jnp.{name})("
           "np.linspace(-0.9, 0.9, 16, dtype=np.float32)))\n")
    tape = tape_of(src)
    assert op in tape, tape[-3000:]


@pytest.mark.parametrize("name", ["sinh", "arcsin"])
def test_subnormal_inputs_pass_through(name):
    # The known difference above, pinned both ways so a change of either
    # side is seen: Metal returns the f32 subnormal input, XLA:CPU its
    # signed zero.
    x = np.array([1e-38, -1e-38, 1e-39, -1e-39, -2.0**-130], np.float32)
    f = getattr(jnp, name)
    got = run_metal(f, x)[0]
    with jax.default_device(jax.devices("cpu")[0]):
        want = np.asarray(jax.jit(f)(x))
    np.testing.assert_array_equal(got.view(np.uint32), x.view(np.uint32))
    assert np.all(want == 0) and np.array_equal(np.signbit(want),
                                                np.signbit(x)), want
