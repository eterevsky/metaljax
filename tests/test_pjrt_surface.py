"""PJRT-boundary behaviour that is not about computing anything:
unsafe_buffer_pointer's aliasing contract, and compile-option validation.
Both run through the real backend.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp


def _metal():
    return jax.devices("metal")[0]


# --- unsafe_buffer_pointer --------------------------------------------


@pytest.mark.parametrize(
    "dtype", ["float32", "bfloat16", "float16", "int8", "complex64", "bool"])
def test_buffer_pointer_of_broadcast(dtype):
    """jnp.ones is a broadcast: stride 0, and no contiguous memoryview.
    The pointer must still exist and be stable across calls."""
    with jax.default_device(_metal()):
        x = jnp.ones(10, dtype=dtype)
        p = x.unsafe_buffer_pointer()
        assert p != 0
        assert x.unsafe_buffer_pointer() == p


def test_buffer_pointer_distinguishes_views_from_copies():
    with jax.default_device(_metal()):
        x = jnp.ones(10)
        ptr = lambda a: a.unsafe_buffer_pointer()
        # asarray of a jax array is the same array
        assert ptr(jnp.asarray(x)) == ptr(x)
        # a jitted identity and any copy must own fresh buffers
        assert ptr(jax.jit(jnp.asarray)(x)) != ptr(x)
        assert ptr(jnp.copy(x)) != ptr(x)
        assert ptr(jax.jit(jnp.copy)(x)) != ptr(x)


def test_buffer_pointer_of_strided_result():
    with jax.default_device(_metal()):
        x = jax.jit(lambda a: a[::2])(jnp.arange(20.0))
        assert x.unsafe_buffer_pointer() == x.unsafe_buffer_pointer()


# --- compiler_options -------------------------------------------------


def test_compile_options_accepts_xla_flags():
    with jax.default_device(_metal()):
        f = lambda x: x * 2.0 + 1.0
        jax.jit(f, compiler_options={
            "xla_embed_ir_in_executable": True,
            "xla_dump_max_hlo_modules": 200,
            "xla_gpu_auto_spmd_partitioning_memory_budget_ratio": 0.5,
            # A string-valued option must not be mistaken for a bad bool.
            "xla_dump_to": "",
        })(1.0)


def test_compile_options_rejects_unknown_name():
    with jax.default_device(_metal()):
        with pytest.raises(jax.errors.JaxRuntimeError,
                           match="No such compile option: 'invalid_key'"):
            jax.jit(lambda x: x * 2.0,
                    compiler_options={"invalid_key": "invalid_value"})(1.0)


def test_compile_options_rejects_bad_bool():
    with jax.default_device(_metal()):
        with pytest.raises(jax.errors.JaxRuntimeError,
                           match="is not a valid bool value."):
            jax.jit(lambda x: x * 2.0, compiler_options={
                "xla_embed_ir_in_executable": "invalid_value"})(1.0)


def test_effort_levels_are_not_env_overrides():
    """jax applies these on ExecutableBuildOptions itself, so they must
    never reach (and be refused by) the option validator."""
    from jax._src import config as jconfig
    if jax.__version_info__ >= (0, 11, 2):
        # jax 0.11.2 removed exec_time_optimization_effort /
        # memory_fitting_effort from its build options, so the key falls
        # through to XLA's validator and is refused -- by jax-CPU exactly
        # as by this plugin.  Pin that parity; optimization_level remains a
        # build option and must still pass.
        for dev in (_metal(), jax.devices("cpu")[0]):
            with jax.default_device(dev):
                with pytest.raises(jax.errors.JaxRuntimeError,
                                   match="No such compile option"):
                    jax.jit(lambda x: x * 2.0, compiler_options={
                        "exec_time_optimization_effort": 0.0})(1.0)
        with jax.default_device(_metal()):
            from jax._src.compiler import CompilerEffortLevel
            jax.jit(lambda x: x * 2.0, compiler_options={
                "optimization_level": CompilerEffortLevel.O1.value})(1.0)
        return
    with jax.default_device(_metal()):
        jax.jit(lambda x: x * 2.0, compiler_options={
            "exec_time_optimization_effort": 0.0})(1.0)
        jax.jit(lambda x: x * 2.0, compiler_options={
            "optimization_level": jconfig.EffortLevel.O1.value})(1.0)


def test_device_assignment_after_the_id_removal():
    """XLA 97b8433b deleted PjRtDevice::id(); the executable's device
    assignment is now global_device_id().value() (metal_executable.cc), and
    addressable_device_logical_ids() a StatusOr.  jaxlib reads the assignment
    through PJRT_LoadedExecutable_GetDeviceAssignment."""
    import jax
    import numpy as np
    dev = jax.devices("metal")[0]
    assert dev.id == 0
    x = np.arange(8, dtype=np.float32)
    with jax.default_device(dev):
        c = jax.jit(lambda v: v * 2).lower(x).compile()
        (s,), _ = c.input_shardings
        assert list(s.device_set) == [dev]
        assert c.runtime_executable().local_devices() == [dev]
        np.testing.assert_array_equal(np.asarray(c(x)), x * 2)
        out = jax.pmap(lambda v: v + 1, devices=[dev])(x[None])
        np.testing.assert_array_equal(np.asarray(out), (x + 1)[None])


_CACHE_CHILD = r"""
import logging, sys, tempfile
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
import jax, numpy as np
from jax._src import compilation_cache as cc
mode, order = sys.argv[1], sys.argv[2].split(",")
if mode == "dir":
    jax.config.update("jax_compilation_cache_dir", tempfile.mkdtemp())
for plat in order:          # the compiles, in this order
    with jax.default_device(jax.devices(plat)[0]):
        for i in range(2):
            np.asarray(jax.jit(lambda x, i=i: x * i + len(plat))(
                np.ones(4, np.float32)))
jax.devices("metal")        # the metal backend exists in every case
print("CACHE_USED", cc._cache_used, file=sys.stderr)
"""

_OFF_TEXT = "first program this process compiled runs on metal"
_NOT_STORED_TEXT = "programs compiled for metal are not stored"


@pytest.mark.parametrize("platforms,order,mode,off,not_stored,used", [
    # metal compiles first: the latch is metal's, the cache is off for all
    ("metal,cpu", "metal,cpu", "dir", 1, 0, False),
    ("metal", "metal", "dir", 1, 0, False),
    (None, "metal,cpu", "dir", 1, 0, False),   # JAX_PLATFORMS unset
    # cpu compiles first: CPU is cached, metal programs are not stored
    (None, "cpu,metal", "dir", 0, 1, True),
    ("metal,cpu", "cpu,metal", "dir", 0, 1, True),
    # no metal compile, or no cache asked for: nothing
    (None, "cpu", "dir", 0, 0, True),
    ("metal,cpu", "metal,cpu", "none", 0, 0, False),
])
def test_compilation_cache_warning_once(platforms, order, mode, off,
                                        not_stored, used):
    """The loader says ONCE per process what jax's persistent compilation
    cache does for metal, decided where jax decides: jax latches cache use at
    the FIRST compile of the process (compilation_cache.is_cache_used, which
    the loader wraps transparently; notes/compilation-cache-plan-2026-11-30.md
    Stage 0).  A first compile on metal turns the cache off for the whole
    process, CPU included (said once); a first compile on CPU keeps CPU
    cached and metal programs unstored (said once, at the first metal
    compile); nothing for a process that never compiles for metal or sets no
    cache directory (round-3 C2 / T2: round 2 decided at client creation from
    the DEFAULT backend, which is not what jax latches on).  The child prints
    jax's own latch, so the test pins the real decision too."""
    import os
    import subprocess
    import sys
    env = dict(os.environ)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    if platforms is None:
        env.pop("JAX_PLATFORMS", None)
    else:
        env["JAX_PLATFORMS"] = platforms
    r = subprocess.run([sys.executable, "-c", _CACHE_CHILD, mode, order],
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stderr.count(_OFF_TEXT) == off, r.stderr[-3000:]
    assert r.stderr.count(_NOT_STORED_TEXT) == not_stored, r.stderr[-3000:]
    assert f"CACHE_USED {used}" in r.stderr, r.stderr[-3000:]


def test_cache_latch_wrapper_is_transparent():
    """The wrapped compilation_cache.is_cache_used returns what jax's own
    does (for metal that is False on a fresh latch too, metal not being in
    jax's list), is installed once, and survives jax's reset_cache()."""
    import tempfile
    import types
    from jax._src import compilation_cache as cc
    import jax_plugins.metal as M
    f = cc.is_cache_used
    assert getattr(f, "_metaljax_watch", False)
    M._watch_cache_latch()
    assert cc.is_cache_used is f
    orig = f.__wrapped__
    saved = (cc._cache_checked, cc._cache_used)
    try:
        for backend in (types.SimpleNamespace(platform="metal"),
                        jax.devices("cpu")[0].client):
            for with_dir in (False, True):
                from jax._src import config as jcfg
                ctx = (jcfg.compilation_cache_dir.value,)
                if with_dir:
                    jax.config.update("jax_compilation_cache_dir",
                                      tempfile.mkdtemp())
                cc.reset_cache()
                got = f(backend)
                cc.reset_cache()
                want = orig(backend)
                assert got == want, (backend, with_dir)
                jax.config.update("jax_compilation_cache_dir", ctx[0])
        assert getattr(cc.is_cache_used, "_metaljax_watch", False)
    finally:
        cc.reset_cache()
        cc._cache_checked, cc._cache_used = saved
