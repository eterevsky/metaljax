"""MLX bug #8: two fused kernels with different sources shared one name.

MLX caches a fused (Compiled) kernel's Metal library by name for the life
of the process.  Up to the vendored fix (MLX fork branch 31,
fix-0.32.4/compiled-constant-names; notes/mlx-fusion-bug8-2026-11.md) two
parts of that name were ambiguous:

* the inlined scalar constants were hashed as their decimal text written
  back to back, so (2, 14) and (21, 4) both read "214";
* each fused node's inputs were listed by name (A..Z, AA, AB, ...) back to
  back, so Add(A, AB) and Add(AA, B) both read "AddAAB".

The second program with a colliding name ran the first one's kernel.
Through the plugin the victim was the scatter's out-of-bounds drop mask
(i0 < 0) | (i0 > top0) | (i1 < 0) | (i1 > top1), fused with constants
(0, top0, top1): a scatter-add into 3x15 and one into 22x5 both spell
"0214", so the second one dropped every update the first one's bounds put
out of range.  Each case below runs a TRIGGER program and then a VICTIM in
this process and checks BOTH against the CPU backend, so whichever of the
two built the shared library first, the other one is caught.

Plain jnp elementwise programs with colliding constants ((x + 2) * 14 then
(x + 21) * 4, and five more patterns) did NOT collide through the plugin on
the unfixed build (fuse8/fix/elem_probe.py), presumably because jax-level
constants do not reach the fused kernel as inlined scalars the way the
scatter lowering's own bounds do (not investigated further).
"""

import numpy as np
import pytest

from helpers import check


def _meshgrid(shape):
    return [g.astype(np.int32)
            for g in np.meshgrid(*[np.arange(n) for n in shape],
                                 indexing="ij")]


def _scatter(shape, op, seed, dtype=np.float32):
    rng = np.random.RandomState(seed)
    idx = _meshgrid(shape)
    if np.issubdtype(dtype, np.integer):
        u = rng.randint(1, 9, shape).astype(dtype)
    else:
        u = (rng.rand(*shape) + 1).astype(dtype)
    # mul's neutral start is one: zeros would hide a dropped update
    x = (np.ones if op == "mul" else np.zeros)(shape, dtype)

    def f(x, u, *idx):
        return getattr(x.at[tuple(idx)], op)(u)

    check(f, x, u, *idx, rtol=0, atol=0)


@pytest.mark.parametrize("op", ["add", "max"])
@pytest.mark.parametrize("trigger,victim", [
    ((3, 15), (22, 5)),    # bug #8 as found: bounds (2, 14) / (21, 4)
    ((22, 5), (3, 15)),    # either order
    ((2, 13), (12, 3)),    # "0112"
    ((2, 12, 5), (12, 2, 5)),   # three index components: "01114"
])
def test_scatter_after_scatter_with_same_bound_digits(op, trigger, victim):
    """jnp .at[].add / .max with every index in bounds, two shapes whose
    upper bounds concatenate to the same digits (bug #8, upstream tests
    sparse_bcoo_bcsr_test.py::test_bcoo_spdot_general0/6 after
    test_bcoo_concatenate5)."""
    _scatter(trigger, op, 0)
    _scatter(victim, op, 1)


@pytest.mark.parametrize("op,dtype", [
    ("add", np.float16), ("add", "bfloat16"), ("add", np.int32),
    ("max", np.int32), ("mul", np.float32),
])
def test_scatter_after_scatter_other_dtypes_and_mul(op, dtype):
    """The same collision with the updates in other dtypes, and for the
    multiplicative combiner (its dropped update is neutralized to one): the
    drop mask's constants are the int32 bounds whatever the update dtype."""
    if dtype == "bfloat16":
        import ml_dtypes
        dtype = ml_dtypes.bfloat16
    _scatter((3, 15), op, 0, dtype)
    _scatter((22, 5), op, 1, dtype)


def _wired(swap):
    def f(*xs):
        nodes = []

        def tree(ys):
            if len(ys) == 1:
                return ys[0]
            out = (tree(ys[:len(ys) // 2]) + tree(ys[len(ys) // 2:]))
            nodes.append(out)
            return out

        total = tree(list(xs))
        if swap:
            return total * (nodes[6] + xs[1])
        return total * (xs[0] + nodes[7])

    return f


def test_elementwise_wiring_with_same_names():
    """A sum of 20 inputs times (x0 + its 8th node) and times (its 7th node
    + x1): one fused kernel each, whose input lists read alike once the
    kernel has more than 26 named arrays."""
    rng = np.random.RandomState(2)
    xs = [rng.rand(4, 8).astype(np.float32) for _ in range(20)]
    for swap in (False, True):
        check(_wired(swap), *xs)
