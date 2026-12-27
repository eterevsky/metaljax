"""Sorting and stable top-k selection on Metal, compared with the CPU backend."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import check, run_metal, tape_of

rng = np.random.default_rng(7)


def test_sort_float_total_order():
    x = np.array([3.0, -0.0, 1.0, np.nan, 0.0, -2.0, np.inf, -np.inf],
                 np.float32)
    check(lambda x: jnp.sort(x), x)
    check(lambda x: jnp.sort(x, descending=True), x)


@pytest.mark.parametrize("dt", [np.int32, np.uint32, np.int8, np.float16])
def test_sort_dtypes(dt):
    x = (rng.standard_normal(50) * 100).astype(dt)
    check(lambda x: jnp.sort(x), x)


def test_argsort_stable_ties():
    x = np.tile(np.array([3, 1, 2, 1], np.int32), 50)
    check(lambda x: jnp.argsort(x), x)


def test_sort_axis_and_kv():
    x = rng.standard_normal((4, 6)).astype(np.float32)
    check(lambda x: jnp.sort(x, axis=0), x)
    k = np.array([2, 1, 2], np.int32)
    v = np.array([10, 20, 30], np.int32)
    check(lambda k, v: jax.lax.sort((k, v), num_keys=1), k, v)


def test_sort_consumers():
    x = rng.standard_normal(9).astype(np.float32)
    check(lambda x: jnp.median(x), x)
    check(lambda x: jnp.partition(x, 3), x)
    check(lambda x: jnp.percentile(x, 50), x)
    check(lambda x: jax.lax.top_k(x, 3), x)


def test_searchsorted_nan_total_order():
    a = np.array([1.0, 2.0, np.nan], np.float32)
    v = np.array([2.0, np.nan, 3.0], np.float32)
    check(lambda a, v: jnp.searchsorted(a, v), a, v)


def test_sort_complex_lexicographic():
    z = np.array([3 + 1j, 1 + 5j, 1 + 2j, 3 - 1j], np.complex64)
    check(lambda z: jnp.sort(z), z)


def test_approx_top_k_no_aggregate():
    # aggregate_to_topk=False asks for a wider (unsorted, approximate)
    # result than backend_config's top_k; filling only top_k left the
    # rest of the output buffer uninitialised.
    x = rng.standard_normal((3, 8, 32)).astype(np.float32)
    check(lambda a: jax.lax.approx_max_k(a, k=4, reduction_dimension=1,
                                         aggregate_to_topk=False), x)


def test_top_k_non_last_axis():
    # JAX lowers a non-last axis as transpose -> chlo.top_k -> transpose,
    # so selection must handle a strided view.
    xf = rng.standard_normal((3, 5, 3)).astype(np.float32)
    xi = rng.integers(0, 45, size=(3, 5, 3)).astype(np.int32)
    for v in (xf, xi):
        for axis in (0, 1, -1):
            check(lambda a, axis=axis: jax.lax.top_k(a, k=2, axis=axis)[0], v)
            check(lambda a, axis=axis: jax.lax.top_k(a, k=2, axis=axis)[1], v)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, jnp.bfloat16])
@pytest.mark.parametrize("width,k", [
    (8, 2), (32, 16), (65, 32), (113, 7), (1024, 32), (1024, 33),
    (1025, 1), (2051, 16), (65537, 17),
])
def test_top_k_tiled(dtype, width, k):
    # Ties across lanes and tiles, including a third pass for 65 * 17 winners.
    x = np.random.default_rng(42).standard_normal((2, 3, width)).astype(dtype)
    x[0, :, 0] = 10
    x[..., -1] = 10
    check(lambda a: jax.lax.top_k(a, k), x, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [
    np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32,
])
@pytest.mark.parametrize("k", [16, 33])
def test_top_k_integer(dtype, k):
    info = np.iinfo(dtype)
    x = np.full((2, 2051), info.min, dtype)
    x[0, [0, 32, -1]] = info.max
    x[0, [1, 10]] = info.max // 2
    x[0, [7, 1024]] = info.min + 1
    check(lambda a: jax.lax.top_k(a, k), x, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, jnp.bfloat16])
def test_top_k_total_order_bits(dtype):
    # The all-ones negative NaN has the lowest possible key. Even this key
    # must beat padding and previously selected positions.
    unsigned = np.uint32 if dtype == np.float32 else np.uint16
    highest = np.iinfo(unsigned).max
    bits = np.full(2051, highest, unsigned)
    bits[[1, 32, 2050]] = 0
    bits[[7, 11]] = (highest >> 1) + 1
    bits[[1024, 2048]] = highest >> 1
    bits[31] = (highest >> 1) - 1
    expected = [1024, 2048, 31, 1, 32, 2050, 7, 11, 0, 2, 3, 4]
    values, indices = run_metal(lambda x: jax.lax.top_k(x, len(expected)),
                                bits.view(dtype))
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_array_equal(values.view(unsigned), bits[expected])


@pytest.mark.parametrize("k", [16, 33])
def test_top_k_strided_gradient(k):
    x = np.random.default_rng(13).integers(-8, 8, (3, 1025, 5)).astype(np.float32)

    def top_k(a):
        return jax.lax.top_k(a, k, axis=1)

    check(top_k, x)
    check(jax.grad(lambda a: top_k(a)[0].sum()), x)


def test_top_k_two_candidates():
    # A two-element second pass uses MLX's constant address space.
    x = np.arange(1025, dtype=np.float32)
    check(lambda a: jax.lax.top_k(a, 1), x)


def test_top_k_packed_minimum():
    # Seven elements use constant memory and leave 25 lanes as padding.
    check(lambda a: jax.lax.top_k(a, 3), np.zeros(7, np.uint8))


def test_top_k_selection_tape():
    tape = tape_of("""
import jax
import numpy as np
from helpers import run_metal
x = np.arange(65, dtype=np.float32)
run_metal(lambda x: jax.lax.top_k(x, 32), x)
run_metal(lambda x: jax.lax.top_k(x, 33), x)
run_metal(lambda x: jax.lax.top_k(x, 16), x.astype(np.int32))
run_metal(lambda x: jax.lax.top_k(x, 16, is_stable=False), x)
""")
    # [k, key kind, select] for the two selection kernels and the sliced sort.
    attrs = [line.split()[-1] for line in tape.splitlines()
             if "[tape] chlo.top_k " in line]
    assert attrs == ["[32,1,1]", "[33,1,0]", "[16,0,1]"], tape
    assert tape.count("[tape] stablehlo.sort ") == 1, tape


def test_complex_sort_signed_zero_ties():
    # The complex comparator is recognized structurally (not evaluated),
    # so the -0/+0 and NaN canonicalization jax bakes into the real-key
    # comparator has to be applied to the packed complex key by hand.
    # Without it -0 sorts strictly before +0 and splits groups whose
    # order is then decided by the imaginary part.
    z = np.array([complex(-0.0, 1.0), complex(0.0, -1.0),
                  complex(-0.0, -1.0), complex(0.0, 1.0),
                  complex(np.nan, 2.0), complex(1.0, np.nan)],
                 np.complex64)
    check(lambda z: jnp.sort(z), z)


def test_unique_complex_nans():
    # jnp.unique lexsorts, then marks group boundaries by comparing
    # neighbours: a mis-ordered tie shows up as extra "unique" values.
    # Not jittable (data-dependent shape), so pin the device instead of
    # going through check().
    try:
        metal = jax.devices("metal")[0]
    except RuntimeError:
        pytest.skip("metal plugin not available")
    x = [-0.0, 0.0, 1.0, 1.0, np.nan, -np.nan]
    z = np.array([complex(i, j) for i in x for j in x], np.complex64)
    with jax.default_device(metal):
        u = np.asarray(jnp.unique(jnp.asarray(z)))
    assert u.shape == (5,), u
