"""f32 must never reach the neural accelerators (NAX) silently.

The M5's f32 GEMM on NAX is the ~4e-3 class; the plugin keeps f32 exact by
setting MLX_ENABLE_TF32=0, which MLX reads as "f32 stays off NAX" at every
NAX route (`enable_tf32() || dtype != float32`). A review of the vendored
MLX v0.32.5 found every route gated that way or half-precision-only -- but
the f32 exactness tests elsewhere pin plain GEMM only. These are GUARDS
against a future ungated route: f32 programs at the shapes v0.32.5's NAX
routes take, compared against jax-CPU at the f32-exact class (an NAX f32
answer is ~4e-3 off; the exact class measures ~1e-6). The machine must have
NAX (an M5-class GPU) for them to mean anything; elsewhere they still pass.

Covered: fused attention at head dim 256 with a mask from 1024 query rows
(the head-dim-split NAX kernel), head dim 512 at 1024 rows x 32 heads (the
D=512 NAX kernel, >= 1024 query blocks), and an int4 quantized matmul with
f32 activations at M = 16, N = 1024, K = 4096 -- the NAX split-K route of
quantized.cpp `dispatch_qmm_t` / `use_qmm_nax_splitk` (it needs
M * N >= 16384, 8 <= M below the vector limit, N % 64 == 0, K % 64 == 0) --
and at M = 128. Each case was checked to FAIL with
METALJAX_MATMUL_PRECISION=default (TF32 on: f32 on the accelerators) and to
pass under the default `high`. Not covered: gather_qmm / gather_qmm_rhs
(MoE) with f32.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import test_qmm

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

TOL = 1e-5  # relative to max |ref|; NAX f32 would be ~4e-3


def _rel(got, ref):
    return float(np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1e-30))


def _both(f, args):
    outs = []
    for dev in (jax.devices("metal")[0], jax.devices("cpu")[0]):
        moved = [jax.device_put(a, dev) for a in args]
        outs.append(np.asarray(jax.jit(f, device=dev)(*moved)).astype(np.float64))
    return outs


def _causal_attention(q, k, v):
    d = q.shape[-1]
    t = q.shape[1]
    lg = jnp.einsum("bqhd,bkhd->bhqk", q, k) * (d ** -0.5)
    mask = jnp.tril(jnp.ones((t, t), bool))
    lg = jnp.where(mask, lg, jnp.finfo(lg.dtype).min)
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(lg, -1), v)


@pytest.mark.parametrize("T,H,D", [(1024, 8, 256), (1024, 32, 512)])
def test_f32_attention_stays_exact(T, H, D):
    rng = np.random.default_rng(D)
    q, k, v = (rng.standard_normal((1, T, H, D)).astype(np.float32) * 0.5
               for _ in range(3))
    got, ref = _both(_causal_attention, [q, k, v])
    assert _rel(got, ref) < TOL, _rel(got, ref)


@pytest.mark.parametrize("m,cols", [(16, 1024), (128, 256)])
def test_f32_int4_matmul_stays_exact(m, cols):
    rows = 4096
    _q, packed, scale, zero, g_idx, wref = test_qmm._quantize(
        rows, cols, 128, "float32", seed=5)
    x = (np.random.default_rng(6).standard_normal((m, rows)) * 0.5
         ).astype(np.float32)
    f = lambda *a: test_qmm.dense_sub(*a, columns=cols)
    got, ref = _both(f, [packed, scale, zero, g_idx, x])
    assert _rel(got, ref) < TOL, _rel(got, ref)
