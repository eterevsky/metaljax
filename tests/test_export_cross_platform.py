"""jax.export across platforms, with metal as one of them.

`jax.export` serializes a jitted FUNCTION (its StableHLO, lowered for a list
of platforms named at export time), not arrays.  An artifact can be called on
any platform in that list, in another process or on another machine; on a
platform outside it jax refuses at call time ("exported for platforms ... but
it is used on ...") unless the caller disables that check.  These tests pin
what works with metal in the list, against the same artifact run on CPU, and
always through a real serialize / deserialize:

- the default export on a metal device records the platform name "metal";
- multi-platform artifacts naming "metal" run on metal and on cpu, including
  lax.platform_dependent branches, the loader's own linalg lowerings
  (metaljax_* custom calls next to jax's LAPACK ones), shape polymorphism,
  the VJP carried by the artifact, bf16, and donation;
- the cross-process round trip: an artifact exported for ("cpu", "metal") by
  a CPU-only process WITHOUT metaljax runs here on metal, and one exported
  here runs in such a process on CPU.

The refusals are jax's own contract and are pinned only where they say what
a user meets: an artifact without "metal" in its platforms, and f64 (the
plugin declines f64 programs at compile, by policy).
"""

import os
import subprocess
import sys
import textwrap

import ml_dtypes
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import export, lax


def _metal():
    return jax.devices("metal")[0]


def _cpu():
    return jax.devices("cpu")[0]


def _roundtrip(exp, vjp_order=0):
    return export.deserialize(exp.serialize(vjp_order=vjp_order))


def _call_on(exp, device, *args):
    """exp.call with every argument committed to `device` (so jax lowers the
    call for that device's platform); returns host arrays and the platform
    the result lives on."""
    with jax.default_device(device):
        out = exp.call(*[jax.device_put(a, device) for a in args])
    leaves = jax.tree.leaves(out)
    platforms = {d.platform for leaf in leaves for d in leaf.devices()}
    assert platforms == {device.platform}, platforms
    return [np.asarray(leaf) for leaf in leaves]


def _assert_close(got, want, rtol=1e-5, atol=1e-6):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.dtype == w.dtype, (g, w)
        if g.dtype == ml_dtypes.bfloat16:
            g, w = g.astype(np.float32), w.astype(np.float32)
        np.testing.assert_allclose(g, w, rtol=rtol, atol=atol)


def _both(exp, *args, rtol=1e-5, atol=1e-6):
    """Run one artifact on cpu and on metal; metal must match cpu."""
    want = _call_on(exp, _cpu(), *args)
    got = _call_on(exp, _metal(), *args)
    _assert_close(got, want, rtol=rtol, atol=atol)
    return got, want


X8 = np.arange(8, dtype=np.float32) / 3.0
A3 = np.array([[4., 1., .5], [1., 3., .2], [.5, .2, 2.]], np.float32)


def _sin(x):
    return jnp.sin(x) * 2.0 + 1.0


def test_default_export_on_metal_names_metal(tmp_path):
    # The default export platform is the default BACKEND's
    # (export.default_export_platform; jax.default_device does not move it),
    # so this needs a process where metal is the default backend.
    out = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent("""
            import sys
            import numpy as np, jax, jax.numpy as jnp
            from jax import export
            print(export.default_export_platform())
            x = np.arange(8, dtype=np.float32) / 3.0
            exp = export.export(jax.jit(lambda x: jnp.sin(x) * 2.0 + 1.0))(x)
            with open(sys.argv[1], "wb") as fh:
                fh.write(exp.serialize())
            """), str(tmp_path / "default.bin")],
        env=dict(os.environ, JAX_PLATFORMS="metal"), capture_output=True,
        text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-4000:]
    assert out.stdout.split() == ["metal"]
    exp = export.deserialize(bytearray((tmp_path / "default.bin").read_bytes()))
    assert exp.platforms == ("metal",)
    got = _call_on(exp, _metal(), X8)
    _assert_close(got, [np.asarray(jax.jit(_sin)(jax.device_put(X8, _cpu())))])
    with pytest.raises(ValueError, match="exported for platforms"):
        _call_on(exp, _cpu(), X8)


@pytest.mark.parametrize("platforms", [
    ("cpu", "metal"),
    ("metal", "cpu"),
    ("cpu", "tpu", "cuda", "rocm", "oneapi", "metal"),
])
def test_multi_platform_runs_on_metal_and_cpu(platforms):
    exp = _roundtrip(export.export(jax.jit(_sin), platforms=platforms)(X8))
    assert exp.platforms == platforms
    _both(exp, X8)


def test_artifact_without_metal_is_refused_on_metal():
    # jax's call-time platform check (jax/_src/export/_export.py,
    # _call_exported_lowering); the artifact itself is fine on cpu.
    exp = _roundtrip(export.export(jax.jit(_sin), platforms=("cpu",))(X8))
    _call_on(exp, _cpu(), X8)
    with pytest.raises(ValueError, match="exported for platforms"):
        _call_on(exp, _metal(), X8)
    # With the check disabled, a generic (custom-call-free) artifact runs.
    exp = _roundtrip(export.export(
        jax.jit(_sin), platforms=("cpu",),
        disabled_checks=[export.DisabledSafetyCheck.platform()])(X8))
    _assert_close(_call_on(exp, _metal(), X8), _call_on(exp, _cpu(), X8))


@pytest.mark.parametrize("branches,metal_scale,cpu_scale", [
    ("metal_branch", 100.0, 10.0),
    ("default_only", 1000.0, 1000.0),
])
def test_platform_dependent(branches, metal_scale, cpu_scale):
    per_platform = dict(
        metal_branch=dict(metal=lambda x: x * 100.0, cpu=lambda x: x * 10.0,
                          default=lambda x: x * 1000.0),
        default_only=dict(default=lambda x: x * 1000.0))[branches]
    f = jax.jit(lambda x: lax.platform_dependent(x, **per_platform))
    exp = _roundtrip(export.export(f, platforms=("cpu", "metal"))(X8))
    np.testing.assert_allclose(_call_on(exp, _metal(), X8)[0],
                               X8 * metal_scale, rtol=1e-6)
    np.testing.assert_allclose(_call_on(exp, _cpu(), X8)[0],
                               X8 * cpu_scale, rtol=1e-6)


def test_platform_dependent_without_a_metal_branch_names_metal():
    # No metal branch and no default: jax refuses to lower for metal.
    f = jax.jit(lambda x: lax.platform_dependent(
        x, cpu=lambda x: x * 10.0, cuda=lambda x: x * 100.0))
    with pytest.raises(NotImplementedError, match="metal"):
        export.export(f, platforms=("cpu", "metal"))(X8)


def _eigvals(a):
    return jnp.linalg.eigh(a)[0]


def _singular_values(a):
    return jnp.linalg.svd(a, compute_uv=False)


def _solve(a):
    return jnp.linalg.solve(a, jnp.ones((3,), a.dtype))


@pytest.mark.parametrize("fn,metal_target,cpu_target", [
    (_eigvals, "metaljax_eigh", "lapack_ssyevd_ffi"),
    (_singular_values, "metaljax_svd", "lapack_sgesdd_ffi"),
    (_solve, "metaljax_lu", "lapack_sgetrf_ffi"),
    (jnp.linalg.cholesky, None, "lapack_spotrf_ffi"),
])
def test_platform_specific_linalg(fn, metal_target, cpu_target):
    # One artifact carries both lowerings: jax's LAPACK custom call for cpu
    # and the loader's metaljax_* call for metal (cholesky has no metal
    # custom call); each platform runs its own.
    exp = _roundtrip(export.export(jax.jit(fn), platforms=("cpu", "metal"))(A3))
    text = exp.mlir_module()
    assert cpu_target in text
    if metal_target:
        assert metal_target in text
    _both(exp, A3, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("platforms", [("metal",), ("cpu", "metal")])
def test_shape_polymorphic(platforms):
    f = jax.jit(lambda x: jnp.sum(jnp.tanh(x), axis=1) * x.shape[0])
    spec = jax.ShapeDtypeStruct(export.symbolic_shape("b, 4"), np.float32)
    exp = _roundtrip(export.export(f, platforms=platforms)(spec))
    for b in (1, 3, 17):
        x = np.arange(b * 4, dtype=np.float32).reshape(b, 4) / 7
        want = [np.sum(np.tanh(x), axis=1, dtype=np.float32) * np.float32(b)]
        _assert_close(_call_on(exp, _metal(), x), want, rtol=1e-5)
        if "cpu" in platforms:
            _assert_close(_call_on(exp, _cpu(), x), want, rtol=1e-5)


def test_shape_polymorphic_eigh():
    spec = jax.ShapeDtypeStruct(export.symbolic_shape("n, n"), np.float32)
    exp = _roundtrip(export.export(jax.jit(_eigvals),
                                   platforms=("cpu", "metal"))(spec))
    _both(exp, A3, rtol=1e-4, atol=1e-5)


def test_vjp_carried_by_the_artifact():
    exp = _roundtrip(export.export(jax.jit(_sin), platforms=("cpu", "metal"))(
        X8), vjp_order=1)
    assert exp.vjp().platforms == ("cpu", "metal")
    grads = []
    for dev in (_cpu(), _metal()):
        g = jax.grad(lambda x: jnp.sum(exp.call(x)))(jax.device_put(X8, dev))
        assert g.devices() == {dev}
        grads.append(np.asarray(g))
    np.testing.assert_allclose(grads[1], grads[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grads[1], 2.0 * np.cos(X8), rtol=1e-5,
                               atol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_half_precision(dtype):
    x = np.asarray(X8).astype(dtype)
    exp = _roundtrip(export.export(jax.jit(_sin), platforms=("cpu", "metal"))(x))
    _both(exp, x, rtol=2e-2, atol=2e-2)


def test_donation_multi_platform():
    f = jax.jit(jnp.sin, donate_argnums=(0,))
    exp = _roundtrip(export.export(f, platforms=("cpu", "metal"))(X8))
    for dev in (_cpu(), _metal()):
        x = jax.device_put(X8, dev)
        out = jax.jit(lambda x: x + exp.call(x))(x)
        np.testing.assert_allclose(np.asarray(out), X8 + np.sin(X8),
                                   rtol=1e-6)


def test_f64_is_declined_on_metal():
    with jax.enable_x64(True):
        x = np.arange(4, dtype=np.float64)
        exp = _roundtrip(export.export(jax.jit(lambda x: jnp.sin(x) * 2.0),
                                       platforms=("cpu", "metal"))(x))
        np.testing.assert_allclose(_call_on(exp, _cpu(), x)[0],
                                   np.sin(x) * 2.0)
        with pytest.raises(Exception, match="element type f64"):
            _call_on(exp, _metal(), x)


# --- across processes --------------------------------------------------------

# A child that has never heard of metaljax: the plugin module is blocked
# before jax imports, so jax's plugin discovery skips it, and only CPU exists.
_CHILD_PRELUDE = textwrap.dedent("""
    import sys
    sys.modules["jax_plugins.metal"] = None
    import numpy as np
    import jax, jax.numpy as jnp
    from jax import export, lax
    assert {d.platform for d in jax.devices()} == {"cpu"}
    """)


def _child(src, *argv):
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, "-B", "-c", _CHILD_PRELUDE + src,
                        *argv], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    return r.stdout


def _pdep(x):
    return x + lax.platform_dependent(
        x, metal=lambda x: x * 100.0, default=lambda x: x * 10.0)


def test_exported_without_metaljax_runs_on_metal(tmp_path):
    # Exported by a CPU-only process without the plugin, for ("cpu", "metal"):
    # jax lowers for any platform name, so generic programs need nothing
    # from metaljax at export time.
    _child(textwrap.dedent("""
        def pdep(x):
            return x + lax.platform_dependent(
                x, metal=lambda x: x * 100.0, default=lambda x: x * 10.0)
        x = np.arange(8, dtype=np.float32) / 3.0
        spec = jax.ShapeDtypeStruct(export.symbolic_shape("b"), np.float32)
        for name, f, arg in [
                ("sin", lambda x: jnp.sin(x) * 2.0 + 1.0, x),
                ("pdep", pdep, x),
                ("poly", lambda x: jnp.cumsum(jnp.tanh(x)) * x.shape[0], spec),
                ("bf16", lambda x: jnp.sin(x) * 2.0 + 1.0,
                 x.astype(jnp.bfloat16))]:
            exp = export.export(jax.jit(f), platforms=("cpu", "metal"))(arg)
            with open(sys.argv[1] + "/" + name + ".bin", "wb") as fh:
                fh.write(exp.serialize(vjp_order=1))
        """), str(tmp_path))

    def load(name):
        with open(tmp_path / f"{name}.bin", "rb") as fh:
            exp = export.deserialize(bytearray(fh.read()))
        assert exp.platforms == ("cpu", "metal")
        return exp

    _both(load("sin"), X8)
    _both(load("poly"), X8[:5])
    _both(load("bf16"), X8.astype(jnp.bfloat16), rtol=2e-2, atol=2e-2)
    pdep = load("pdep")
    np.testing.assert_allclose(_call_on(pdep, _metal(), X8)[0], X8 * 101.0,
                               rtol=1e-6)
    np.testing.assert_allclose(_call_on(pdep, _cpu(), X8)[0], X8 * 11.0,
                               rtol=1e-6)
    sin = load("sin")
    g = jax.grad(lambda x: jnp.sum(sin.call(x)))(jax.device_put(X8, _metal()))
    np.testing.assert_allclose(np.asarray(g), 2.0 * np.cos(X8), rtol=1e-5,
                               atol=1e-6)


def test_exported_on_metal_runs_without_metaljax(tmp_path):
    # Exported here (metaljax loaded, metal the default device) for
    # ("metal", "cpu"), including a metaljax_eigh custom call, and run by a
    # CPU-only process that has no metaljax: the cpu branch is selected
    # before XLA:CPU compiles, so the metal-only custom call never reaches it.
    arts = {
        "sin": (jax.jit(_sin), X8),
        "pdep": (jax.jit(_pdep), X8),
        "eigh": (jax.jit(_eigvals), A3),
    }
    want = {}
    with jax.default_device(_metal()):
        for name, (f, arg) in arts.items():
            exp = export.export(f, platforms=("metal", "cpu"))(arg)
            (tmp_path / f"{name}.bin").write_bytes(exp.serialize())
            np.save(tmp_path / f"{name}.in.npy", arg)
            want[name] = _call_on(_roundtrip(exp), _metal(), arg)[0]
    assert "metaljax_eigh" in export.deserialize(
        bytearray((tmp_path / "eigh.bin").read_bytes())).mlir_module()
    _child(textwrap.dedent("""
        for name in ("sin", "pdep", "eigh"):
            with open(sys.argv[1] + "/" + name + ".bin", "rb") as fh:
                exp = export.deserialize(bytearray(fh.read()))
            assert exp.platforms == ("metal", "cpu"), exp.platforms
            arg = np.load(sys.argv[1] + "/" + name + ".in.npy")
            out = exp.call(arg)
            assert out.devices() == {jax.devices("cpu")[0]}
            np.save(sys.argv[1] + "/" + name + ".out.npy", np.asarray(out))
        """), str(tmp_path))
    got = {name: np.load(tmp_path / f"{name}.out.npy") for name in arts}
    np.testing.assert_allclose(got["sin"], want["sin"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got["eigh"], want["eigh"], rtol=1e-4, atol=1e-5)
    # platform_dependent picks per platform: the metal branch here, the
    # default branch on the CPU-only side.
    np.testing.assert_allclose(want["pdep"], X8 * 101.0, rtol=1e-6)
    np.testing.assert_allclose(got["pdep"], X8 * 11.0, rtol=1e-6)
