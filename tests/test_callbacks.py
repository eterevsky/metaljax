"""Host callbacks on metal observe what they observe on CPU.

`pure_callback`, `io_callback`, `debug.callback`, `debug.print` and checkify's
`check` lower on metal through jax's OWN rules (the loader replaces only the
platform-gated `emit_python_callback` they all funnel into), so what the user's
function sees -- argument types, devices, values, the mesh it runs under, where
its own jnp computations go -- and what jax does with its results and errors
must be the same on both backends.  Each test runs one scenario with the jit on
metal and again on CPU and compares the two RECORDS, rather than checking
metal against a hand-written expectation: whatever jax decides a callback
sees, metal has to agree with it.

Needs both backends (the suite's default: JAX_PLATFORMS unset).  The
metal-only configurations, and the scenarios whose failure is a HANG, run in
subprocesses (the latter under a timeout).
"""

import gc
import logging
import os
import subprocess
import sys
import traceback
import weakref

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import io_callback

from helpers import metal_device


def cpu_device():
    return jax.devices("cpu")[0]


DEVICES = {"metal": metal_device, "cpu": cpu_device}


def on_both(scenario):
    """Run `scenario(device)` with jit placed on metal and then on CPU (the
    default device); return both records.  Fresh jitted functions per run
    (the scenario builds them)."""
    records = {}
    for name, dev in DEVICES.items():
        with jax.default_device(dev()):
            records[name] = scenario(dev())
        jax.effects_barrier()
    return records["metal"], records["cpu"]


def describe(v):
    """What a callback can observe about one argument."""
    d = {"type": type(v).__name__, "is_jax_array": isinstance(v, jax.Array),
         "dtype": str(v.dtype), "shape": tuple(v.shape)}
    if isinstance(v, jax.Array):
        d["platforms"] = sorted(dv.platform for dv in v.devices())
        d["committed"] = v.committed
    if isinstance(v, np.ndarray):
        d["writeable"] = bool(v.flags.writeable)
    a = np.asarray(v)
    # ml_dtypes types (bf16, the f8/sub-byte grids) have numpy kind 'V'
    d["values"] = (a.astype(np.float32) if a.dtype.kind == "V" else a).tolist()
    return d


FLAVORS = {
    "pure": lambda cb, out, *a: jax.pure_callback(cb, out, *a),
    "io": lambda cb, out, *a: io_callback(cb, out, *a),
    "io_ordered": lambda cb, out, *a: io_callback(cb, out, *a, ordered=True),
}

ARGS = [
    np.float32(1.5),
    np.arange(6, dtype=np.float32).reshape(2, 3) - 2.5,
    np.arange(5, dtype=np.int32) - 2,
    np.array([True, False, True]),
    np.arange(4, dtype=np.uint8) * 60,
    np.array([-128, -1, 0, 127], np.int8),
    np.array([-32768, -1, 0, 32767], np.int16),
    np.array([0, 1, 65535], np.uint16),
    np.array([0, 1, 4294967295], np.uint32),
    (np.arange(4) * 0.75).astype(np.float16),
    (np.arange(4) * 0.75).astype(ml_dtypes.bfloat16),
    (np.arange(3) + 1j * np.arange(3)).astype(np.complex64),
    np.zeros((0, 3), np.float32),
]


@pytest.mark.parametrize("flavor", sorted(FLAVORS))
@pytest.mark.parametrize("i", range(len(ARGS)),
                         ids=[f"{a.dtype}{list(a.shape)}" for a in ARGS])
def test_arguments_seen_by_callback(flavor, i):
    x = ARGS[i]

    def scenario(dev):
        seen = []

        def cb(v):
            seen.append(describe(v))
            return v

        f = jax.jit(lambda v: FLAVORS[flavor](
            cb, jax.ShapeDtypeStruct(v.shape, v.dtype), v))
        out = f(x)
        return seen, describe(out)["values"], str(out.dtype)

    metal, cpu = on_both(scenario)
    assert metal == cpu
    if x.size or flavor != "pure":
        assert metal[0][0]["is_jax_array"]   # not a numpy view
    else:
        # a pure call whose results are all empty is dead code to XLA:CPU,
        # which never runs it; neither may metal
        assert metal[0] == []


def test_debug_callback_arguments():
    x = np.arange(6, dtype=np.float32).reshape(3, 2)

    def scenario(dev):
        seen = []
        f = jax.jit(lambda v, w: (jax.debug.callback(
            lambda a, b, *, k: seen.append((describe(a), describe(b), k)),
            v, w + 1, k="kw"), v * 2)[1])
        out = f(x, np.int32(3))
        jax.effects_barrier()
        return seen, np.asarray(out).tolist()

    metal, cpu = on_both(scenario)
    assert metal == cpu


def test_debug_print_text(capsys):
    def scenario(dev):
        f = jax.jit(lambda v: (jax.debug.print(
            "x={x} sum={s:.2f}", x=v, s=v.sum(), ordered=True), v)[1])
        f(np.arange(3, dtype=np.float32))
        f(np.arange(3, dtype=np.float32) + 1)
        jax.effects_barrier()
        return capsys.readouterr().out

    metal, cpu = on_both(scenario)
    assert metal == cpu
    assert "x=[0. 1. 2.] sum=3.00" in metal


EMULATED = ["int4", "uint4", "int2", "uint2", "float4_e2m1fn",
            "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz",
            "float8_e8m0fnu"]


@pytest.mark.parametrize("name", EMULATED)
def test_emulated_dtypes_cross_both_ways(name):
    """Sub-byte and f8 grids live on the device as values in a wider storage
    dtype; the callback must see (and return) the logical ml_dtypes type,
    one element per byte, as XLA:CPU unpacks them."""
    dt = np.dtype(getattr(ml_dtypes, name))
    if name == "float8_e8m0fnu":
        x = np.array([0.25, 1, 2, 64], np.float32).astype(dt)
    else:
        x = np.arange(8).astype(dt)

    def scenario(dev):
        seen = []

        def cb(v):
            seen.append((type(v).__name__, str(v.dtype), v.shape,
                         np.asarray(v).astype(np.float32).tolist()))
            return np.asarray(v)[::-1].copy()

        f = jax.jit(lambda v: jax.pure_callback(
            cb, jax.ShapeDtypeStruct(v.shape, v.dtype), v))
        out = f(x)
        return seen, str(out.dtype), np.asarray(out).astype(
            np.float32).tolist()

    metal, cpu = on_both(scenario)
    assert metal == cpu


@pytest.mark.parametrize("name", ["float6_e2m3fn", "float6_e3m2fn"])
def test_f6_callbacks_exceed_cpu(name):
    """XLA:CPU cannot hand a callback an f6 array at all (jaxlib's handler
    has no numpy type for it: `Unimplemented primitive type
    PRIMITIVE_TYPE_INVALID`); metal carries the f6 grids like the others.
    Checked against numpy, there being no CPU answer to compare with."""
    dt = np.dtype(getattr(ml_dtypes, name))
    x = (np.arange(8) * 0.5).astype(dt)
    seen = []

    def cb(v):
        seen.append((str(v.dtype), np.asarray(v).astype(np.float32).tolist()))
        return np.asarray(v) * 2

    with jax.default_device(metal_device()):
        out = jax.jit(lambda v: jax.pure_callback(
            cb, jax.ShapeDtypeStruct(v.shape, v.dtype), v))(x)
    want = (x.astype(np.float32) * 2).astype(dt)
    assert seen == [(name, x.astype(np.float32).tolist())]
    assert str(out.dtype) == name
    np.testing.assert_array_equal(np.asarray(out).astype(np.float32),
                                  want.astype(np.float32))


@pytest.mark.parametrize("dtype", ["float32", "int4"])
def test_non_default_stride_results(dtype):
    x = np.arange(24).astype(np.dtype(getattr(ml_dtypes, dtype, dtype)))
    x = x.reshape(2, 3, 4)

    def scenario(dev):
        f = jax.jit(lambda v: jax.pure_callback(
            lambda a: np.asfortranarray(a), jax.ShapeDtypeStruct.like(v), v))
        return np.asarray(f(x)).astype(np.float32).tolist()

    metal, cpu = on_both(scenario)
    assert metal == cpu == x.astype(np.float32).tolist()


@pytest.mark.parametrize("flavor", sorted(FLAVORS))
def test_mesh_and_default_device_inside_callback(flavor):
    """jax 0.12 clears the dispatching thread's concrete and abstract mesh
    around a callback and runs it under default_device(cpu): the callback's
    own jnp work lands on CPU, never back on the device that called it."""
    from jax._src import mesh as mesh_lib

    def scenario(dev):
        seen = []

        def cb(v):
            y = jnp.asarray(v) * 2.0 + 1.0
            seen.append((jax.sharding.get_abstract_mesh().empty,
                         mesh_lib.get_concrete_mesh().empty,
                         sorted(d.platform for d in y.devices())))
            return np.asarray(y)

        mesh = jax.sharding.Mesh(np.array([dev]), ("x",))
        f = jax.jit(lambda v: FLAVORS[flavor](
            cb, jax.ShapeDtypeStruct(v.shape, v.dtype), v))
        with jax.set_mesh(mesh):
            out = f(jnp.zeros((4, 8), jnp.float32))
        return seen, np.asarray(out).tolist()

    metal, cpu = on_both(scenario)
    assert metal == cpu
    assert metal[0] == [(True, True, ["cpu"])]


def test_kept_arguments_stay_valid():
    """A callback may keep its argument.  The plugin's buffer dies when the
    call returns (and is recycled by the next execution), so what the
    callback got must be an owned copy -- the old numpy views read freed
    memory here: [7.0, 7.0, 7.0] instead of [0.0, 1.0, 2.0]."""
    def scenario(dev):
        kept = {"debug": [], "pure": []}
        f = jax.jit(lambda v: (jax.debug.callback(kept["debug"].append, v),
                               v + 1)[1])
        g = jax.jit(lambda v: jax.pure_callback(
            lambda a: (kept["pure"].append(a), a)[1],
            jax.ShapeDtypeStruct(v.shape, v.dtype), v))
        for i in range(3):
            np.asarray(f(jnp.full((256,), float(i), jnp.float32)))
            np.asarray(g(jnp.full((256,), float(i), jnp.float32)))
        jax.effects_barrier()
        # churn the allocator so freed buffers are reused
        _ = [np.asarray(jnp.full((256,), 7.0) * k) for k in range(20)]
        return {k: [np.asarray(a).tolist() for a in v]
                for k, v in kept.items()}

    metal, cpu = on_both(scenario)
    assert metal == cpu
    assert [a[0] for a in metal["debug"]] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("flavor", sorted(FLAVORS))
def test_callback_exception(flavor, caplog):
    def scenario(dev):
        def boom(v):
            raise ValueError("deliberate failure")

        f = jax.jit(lambda v: FLAVORS[flavor](
            boom, jax.ShapeDtypeStruct(v.shape, v.dtype), v))
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger="jax._src.callback"):
            try:
                np.asarray(f(jnp.ones(3)))
                jax.effects_barrier()
            except Exception as e:  # noqa: BLE001
                text = "".join(traceback.format_exception(e))
                logged = [r.getMessage() for r in caplog.records]
                return (type(e).__name__, isinstance(e, RuntimeError),
                        "ValueError: deliberate failure" in text,
                        "Traceback (most recent call last)" in str(e),
                        logged)
        return "no error"

    metal, cpu = on_both(scenario)
    assert metal == cpu
    assert metal[2] and metal[4]   # message carried, failure logged by jax


@pytest.mark.parametrize("case,needle", [
    ("count", "Mismatched number of outputs from callback"),
    ("shape", "Incorrect output shape for return value #0"),
    ("dtype", "Incorrect output dtype for return value #0"),
    ("args", "missing 1 required positional argument"),
])
@pytest.mark.parametrize("flavor", sorted(FLAVORS))
def test_result_checks(flavor, case, needle):
    """jax's result checks (emit_python_callback's wrapper), with jax's
    messages, on both backends."""
    out = jax.ShapeDtypeStruct((4,), np.float32)
    fns = {
        "count": lambda v: (v, v),
        "shape": lambda v: np.ones(3, np.float32),
        "dtype": lambda v: np.ones(4, np.int32),
        "args": lambda v, w: v,
    }

    def scenario(dev):
        f = jax.jit(lambda v: FLAVORS[flavor](fns[case], out, v))
        try:
            np.asarray(f(jnp.ones(4, jnp.float32)))
            jax.effects_barrier()
        except Exception as e:  # noqa: BLE001
            return type(e).__name__, needle in "".join(
                traceback.format_exception(e))
        return "no error"

    metal, cpu = on_both(scenario)
    assert metal == cpu == ("JaxRuntimeError", True)


def test_python_literal_results_are_canonicalized():
    def scenario(dev):
        outs = []
        for literal, dt in ((42, np.int32), (42.0, np.float32),
                            (np.float64(2.5), np.float32)):
            f = jax.jit(lambda v, literal=literal, dt=dt: jax.pure_callback(
                lambda a: literal, jax.ShapeDtypeStruct((), dt), v))
            r = f(jnp.float32(0))
            outs.append((str(r.dtype), float(r)))
        return outs

    metal, cpu = on_both(scenario)
    assert metal == cpu


def test_64_bit_result_type_is_refused_at_trace():
    for dev in DEVICES.values():
        with jax.default_device(dev()):
            with pytest.raises(ValueError, match="cannot specify 64-bit"):
                jax.jit(lambda v: jax.pure_callback(
                    lambda a: a, jax.ShapeDtypeStruct((), np.float64), v))(
                        jnp.float32(0))


def test_ordered_io_callback_order():
    def scenario(dev):
        log = []

        @jax.jit
        def f(x):
            def body(i, c):
                io_callback(lambda a, b: log.append((int(a), float(b))),
                            None, i, c, ordered=True)
                return c + 1.0
            return jax.lax.fori_loop(0, 4, body, x)

        r = [float(f(jnp.float32(10.0))), float(f(jnp.float32(20.0)))]
        jax.effects_barrier()
        return log, r

    metal, cpu = on_both(scenario)
    assert metal == cpu


def test_callbacks_in_scan_and_while():
    def scenario(dev):
        log = []

        def step(c, x):
            y = jax.pure_callback(lambda a, b: np.asarray(a * b + 1.0),
                                  jax.ShapeDtypeStruct((), jnp.float32), c, x)
            io_callback(lambda a: log.append(float(a)), None, y,
                        ordered=True)
            return y, y

        f = jax.jit(lambda xs: jax.lax.scan(step, jnp.float32(1.0), xs))
        g = jax.jit(lambda n: jax.lax.while_loop(
            lambda c: jax.pure_callback(
                lambda a: np.asarray(a < 5), jax.ShapeDtypeStruct(
                    (), jnp.bool_), c[0]),
            lambda c: (c[0] + 1, c[1] * 2.0), (n, jnp.float32(1.0))))
        a = f(jnp.arange(5, dtype=jnp.float32))
        b = g(jnp.int32(0))
        jax.effects_barrier()
        return (log, [np.asarray(t).tolist() for t in a],
                [np.asarray(t).tolist() for t in b])

    metal, cpu = on_both(scenario)
    assert metal == cpu


@pytest.mark.parametrize("method", ["sequential", "sequential_unrolled",
                                    "expand_dims", "broadcast_all",
                                    "legacy_vectorized"])
def test_vmap_method(method):
    def scenario(dev):
        shapes = []

        def cb(x, y):
            shapes.append((np.shape(x), np.shape(y)))
            return np.asarray(x + y)

        def fun(x, y):
            out = jax.ShapeDtypeStruct(
                jnp.broadcast_shapes(jnp.shape(x), jnp.shape(y)),
                jnp.result_type(x, y))
            return jax.pure_callback(cb, out, x, y, vmap_method=method)

        r = jax.jit(jax.vmap(fun, in_axes=(0, None)))(
            jnp.arange(4.0, dtype=jnp.float32), jnp.float32(1.0))
        return shapes, np.asarray(r).tolist()

    metal, cpu = on_both(scenario)
    assert metal == cpu


def test_unused_pure_callback_is_not_called():
    def scenario(dev):
        log = []

        @jax.jit
        def f(x):
            _ = jax.pure_callback(lambda a: (log.append(1), a)[1], x, x)
            return x * 2.0

        return float(f(jnp.float32(2.0))), log

    metal, cpu = on_both(scenario)
    assert metal == cpu == (4.0, [])


def test_export_refuses_host_callbacks():
    """jax.export cannot serialize a host callback (the callable is not part
    of the artifact); metal must refuse as CPU does instead of exporting a
    module that names a registry slot of THIS process."""
    from jax import export

    def scenario(dev):
        f = jax.jit(lambda v: jax.pure_callback(
            lambda a: a, jax.ShapeDtypeStruct((3,), jnp.float32), v))
        try:
            export.export(f, platforms=[dev.platform])(
                jax.ShapeDtypeStruct((3,), jnp.float32))
        except NotImplementedError as e:
            return "host_callbacks" in str(e)
        return "exported"

    metal, cpu = on_both(scenario)
    assert metal == cpu == True  # noqa: E712


def test_checkify_check_lowers_on_metal():
    """checkify's `check` lowering rule (cpu/gpu only upstream) is registered
    for metal: an unfunctionalized check under jit raises jax's own error, a
    debug_check is a no-op, and the functionalized form works."""
    from jax.experimental import checkify

    def scenario(dev):
        out = []

        @jax.jit
        def bad():
            checkify.check(False, "hi")
        try:
            bad()
        except ValueError as e:
            out.append("Cannot abstractly evaluate" in str(e))

        def g(x):
            checkify.debug_check(jnp.all(x != x), "{x} cannot be {x}", x=x)
            return x
        out.append(float(jax.jit(g)(jnp.ones(()))))

        h = jax.jit(checkify.checkify(
            lambda x: (checkify.check(x > 0, "must be positive"),
                       jnp.log(x))[1]))
        err, _ = h(jnp.float32(-1.0))
        out.append(err.get())
        return out

    metal, cpu = on_both(scenario)
    assert metal == cpu
    assert metal[0] is True


def test_emit_python_callback_for_custom_primitives():
    """Third-party primitives build callbacks on jax's emit_python_callback
    (jaxpr_effects_test's `callback_p` is the upstream example); on metal it
    hands the callable numpy arrays, as XLA:CPU's FFI handler does."""
    from jax._src import callback as cb
    from jax._src import core
    from jax._src import debugging
    from jax._src.interpreters import mlir

    prim = core.Primitive("metaljax_test_host_log")
    prim.multiple_results = True
    prim.def_impl(lambda *a, fn: fn(*a) or [])
    # an effect, or jax's DCE drops the unused call before lowering
    prim.def_effectful_abstract_eval(
        lambda *a, fn: ([], {debugging.debug_effect}))

    def lowering(ctx, *args, fn):
        res, _, _ = cb.emit_python_callback(
            ctx, fn, None, list(args), list(ctx.avals_in),
            list(ctx.avals_out), has_side_effect=True, returns_token=False)
        return res

    mlir.register_lowering(prim, lowering)

    def scenario(dev):
        seen = []

        def fn(*a):
            seen.extend((type(x).__name__, x.flags.writeable, x.tolist())
                        for x in a)
            return ()

        jax.jit(lambda v: (prim.bind(v, fn=fn), v)[1])(
            np.arange(3, dtype=np.float32))
        jax.effects_barrier()
        return seen

    metal, cpu = on_both(scenario)
    assert metal == cpu == [("ndarray", False, [0.0, 1.0, 2.0])]


def test_callable_is_released_with_its_program():
    """The registry holds weak references: once jax drops the lowering and
    the executables that can call it, the callable (and its closure) go."""
    class Payload:
        pass

    def make():
        payload = Payload()

        def cb(a):
            payload  # noqa: B018 - keep it in the closure
            return a
        f = jax.jit(lambda v: jax.pure_callback(
            cb, jax.ShapeDtypeStruct((2,), jnp.float32), v))
        with jax.default_device(metal_device()):
            np.asarray(f(jnp.ones(2)))
        return weakref.ref(payload)

    ref = make()
    jax.clear_caches()
    gc.collect()
    assert ref() is None


def _run(code, env_extra, timeout=300):
    env = dict(os.environ, **env_extra)
    return subprocess.run([sys.executable, "-c", code], env=env,
                          capture_output=True, text=True, timeout=timeout)


_METAL_ONLY = """
import json
import jax, jax.numpy as jnp, numpy as np
from jax.experimental import io_callback
x = jnp.arange(3, dtype=jnp.float32)
out = jax.ShapeDtypeStruct((3,), jnp.float32)
cases = {
    "pure_callback": lambda: np.asarray(jax.jit(
        lambda v: jax.pure_callback(lambda a: a, out, v))(x)),
    "io_callback": lambda: np.asarray(jax.jit(
        lambda v: io_callback(lambda a: a, out, v))(x)),
    "io_callback ordered": lambda: np.asarray(jax.jit(
        lambda v: io_callback(lambda a: a, out, v, ordered=True))(x)),
    "debug.callback": lambda: (np.asarray(jax.jit(
        lambda v: (jax.debug.callback(lambda a: None, v), v)[1])(x)),
        jax.effects_barrier()),
    "debug.print jit": lambda: (np.asarray(jax.jit(
        lambda v: (jax.debug.print("{v}", v=v), v)[1])(x)),
        jax.effects_barrier()),
    "debug.print eager": lambda: jax.debug.print("{v}", v=x),
}
rec = {}
for name, run in cases.items():
    try:
        run()
        rec[name] = "no error"
    except Exception as e:
        msg = str(e)
        rec[name] = [type(e).__name__,
                     "failed to find a local CPU device" in msg,
                     "JAX_PLATFORMS" in msg]
# checkify's runtime check takes the bridge's numpy arrays as they are (no
# device_put): it needs no CPU device, and runs as under metal,cpu
from jax._src import config as jax_config
from jax.experimental import checkify
with jax_config.xla_runtime_errors(True):
    chk = jax.jit(lambda v: (checkify.check(
        jnp.all(v > 0), "must be positive, got {v}", v=v[0]), v * 2)[1])
    got = [np.asarray(chk(x + 1)).tolist()]
    try:
        np.asarray(chk(x - 1))
        jax.effects_barrier()
        got.append("no error")
    except Exception as e:
        msg = str(e)
        got.append([type(e).__name__, "must be positive, got -1.0" in msg,
                    "failed to find a local CPU device" in msg])
rec["checkify"] = got
print("REC", json.dumps(rec), flush=True)
"""


def test_metal_only_process_raises_jaxs_error():
    """JAX_PLATFORMS=metal (cpu not listed): the impls of pure_callback,
    io_callback, debug.callback and debug.print place their operands on a
    CPU device, there is none, and they raise JAX'S OWN error naming the fix
    -- as jax does on any accelerator listed without cpu.  There is no
    metal-only fallback (Oleg, 2026-11-02; the 0.11.9 release ran
    pure/io_callback there on views of its buffers).  A callback inside a
    compiled program fails that program (JaxRuntimeError, jax's message
    inside); an eager debug.print raises jax's RuntimeError directly.
    checkify's runtime check places nothing, so it needs no CPU device: it
    runs, and fails with its own message, as under metal,cpu (and as on a
    CUDA-only process)."""
    proc = _run(_METAL_ONLY, {"JAX_PLATFORMS": "metal"})
    lines = [x for x in proc.stdout.splitlines() if x.startswith("REC ")]
    assert lines, proc.stdout + proc.stderr[-2000:]
    import json
    rec = json.loads(lines[-1][4:])
    in_program = ["JaxRuntimeError", True, True]
    assert rec == {
        "pure_callback": in_program,
        "io_callback": in_program,
        "io_callback ordered": in_program,
        "debug.callback": in_program,
        "debug.print jit": in_program,
        "debug.print eager": ["RuntimeError", True, True],
        "checkify": [[2.0, 4.0, 6.0], ["JaxRuntimeError", True, False]],
    }, proc.stderr[-2000:]


_VERIFY_COMPILE = """
import json
import numpy as np, jax
from jax.experimental import io_callback
rec = {}
for plat in ("metal", "cpu"):
    dev = jax.devices(plat)[0]
    straight, loop = [], []

    def f(v):
        io_callback(lambda a: straight.append(float(a)), None, v[0],
                    ordered=True)
        return v * 2.0 + 1.0

    def g(c):
        def body(i, c):
            io_callback(lambda a: loop.append(int(a)), None, i, ordered=True)
            return c + 1.0
        return jax.lax.fori_loop(0, 3, body, c)

    a = np.asarray(jax.jit(f)(jax.device_put(
        np.arange(4, dtype=np.float32), dev))).tolist()
    b = float(np.asarray(jax.jit(g)(jax.device_put(np.float32(0), dev))))
    jax.effects_barrier()
    rec[plat] = [straight, a, loop, b]
print("VERIFY", json.dumps(rec), flush=True)
"""


def test_verify_compile_runs_callbacks_once():
    """METALJAX_VERIFY_COMPILE=1 (a debug flag) walks each program a second
    time, op by op, to compare it with the compiled walk -- which, for a
    program with host calls, ran its callbacks twice (round 2: a straight
    ordered io_callback logged [0.0, 0.0], a fori_loop(0, 3) body's
    [0, 1, 2, 0, 1, 2]).  Such programs are not walked again; the counts
    are XLA:CPU's."""
    proc = _run(_VERIFY_COMPILE, {"JAX_PLATFORMS": "metal,cpu",
                                  "METALJAX_VERIFY_COMPILE": "1"})
    lines = [x for x in proc.stdout.splitlines() if x.startswith("VERIFY ")]
    assert lines, proc.stdout + proc.stderr[-2000:]
    import json
    rec = json.loads(lines[-1][7:])
    want = [[0.0], [1.0, 3.0, 5.0, 7.0], [0, 1, 2], 3.0]
    assert rec == {"metal": want, "cpu": want}, proc.stderr[-2000:]


_THREADS = """
import threading
import jax, jax.numpy as jnp, numpy as np
from jax.experimental import io_callback
metal = jax.devices("metal")[0]
shared = jax.jit(lambda v: jax.pure_callback(
    lambda a: np.asarray(a) + np.float32(1),
    jax.ShapeDtypeStruct((), jnp.float32), v))
big = jax.device_put(np.arange(1 << 16, dtype=np.float32), metal)
bad, errors, done = [], [], [0]
lock = threading.Lock()
def worker(k):
    try:
        if k % 2 == 0:
            g, add = shared, 1.0
        else:
            g = jax.jit(lambda v, k=k: io_callback(
                lambda a: np.asarray(a) + np.float32(k),
                jax.ShapeDtypeStruct((), jnp.float32), v))
            add = float(k)
        for i in range(30):
            got = float(g(jax.device_put(np.float32(i), metal)))
            tail = float(np.asarray(big)[-1])
            with lock:
                done[0] += 1
                if got != i + add or tail != float((1 << 16) - 1):
                    bad.append((k, i, got, tail))
    except BaseException as e:
        errors.append(repr(e)[:200])
ts = [threading.Thread(target=worker, args=(k,), daemon=True)
      for k in range(8)]
[t.start() for t in ts]
[t.join() for t in ts]
print("RESULT", done[0], bad[:2], errors[:1], flush=True)
"""


def test_threaded_callbacks_with_concurrent_host_reads():
    """Callbacks on eight threads while the same threads read metal arrays
    back (float()/np.asarray, which jaxlib does WITH the GIL held).  Until
    0.12.0 the plugin called the trampoline (which takes the GIL) with its
    submission lock held, and a reader held the GIL waiting for that lock:
    the process hung, every time.  The timeout is the watchdog."""
    try:
        proc = _run(_THREADS, {"JAX_PLATFORMS": "metal,cpu"}, timeout=180)
    except subprocess.TimeoutExpired:
        pytest.fail("callbacks on several threads deadlocked (killed after "
                    "180 s)")
    assert "RESULT 240 [] []" in proc.stdout, proc.stdout + proc.stderr[-2000:]


def test_escaping_trampoline_error_is_never_success():
    """If formatting a callback's error itself fails, the trampoline must
    still report the failure, with the user's exception in it.  ctypes
    swallows an exception that escapes a callback and returns the first
    argument (the registry index; measured on arm64): a failure with "no
    message" -- or, at index 0, SUCCESS with zero-filled results.  The
    trampoline now catches everything (falling back to a one-line message),
    and index 0 is never handed out."""
    code = (
        "import jax, jax.numpy as jnp, numpy as np\n"
        "import jax_plugins.metal as m\n"
        "def broken(*a, **k):\n"
        "    raise RuntimeError('formatting broke')\n"
        "m._callback_error_text = broken\n"
        "def host(a):\n"
        "    raise ValueError('deliberate')\n"
        "f = jax.jit(lambda v: jax.pure_callback(host,"
        " jax.ShapeDtypeStruct((3,), jnp.float32), v))\n"
        "x = jax.device_put(np.ones(3, np.float32), jax.devices('metal')[0])\n"
        "try:\n"
        "    print('NO ERROR', np.asarray(f(x)).tolist())\n"
        "except Exception as e:\n"
        "    print('ERROR', 'ValueError: deliberate' in str(e))\n")
    proc = _run(code, {"JAX_PLATFORMS": "metal,cpu"})
    assert proc.stdout.strip().splitlines()[-1] == "ERROR True", \
        proc.stdout + proc.stderr[-2000:]


# --- every bit pattern, both directions ------------------------------------

F8 = ["float8_e4m3fn", "float8_e5m2", "float8_e4m3", "float8_e3m4",
      "float8_e8m0fnu", "float8_e4m3b11fnuz", "float8_e5m2fnuz",
      "float8_e4m3fnuz"]
SUB_BYTE_INT = ["int4", "uint4", "int2", "uint2"]


def _f32_specials():
    bits = [0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000,
            0xFF800000, 0x7FC00000, 0xFFC00000, 0x7FC00001, 0x7F800001,
            0x7FBFFFFF, 0xFFFFFFFF, 0x00000001, 0x80000001, 0x007FFFFF,
            0x807FFFFF, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x3EAAAAAB]
    return np.array(bits, np.uint32).view(np.float32)


def _patterns(name):
    """Every encoding of an 8/6/4-bit float grid, the whole range of a
    sub-byte integer grid, all 65536 encodings of f16/bf16, and the f32/c64
    special values (NaN payloads incl. signaling, -0, subnormals, inf)."""
    if name in F8:
        return np.arange(256, dtype=np.uint8).view(getattr(ml_dtypes, name))
    if name.startswith("float6"):
        return np.arange(64, dtype=np.uint8).view(getattr(ml_dtypes, name))
    if name == "float4_e2m1fn":
        return np.arange(16, dtype=np.uint8).view(ml_dtypes.float4_e2m1fn)
    if name in SUB_BYTE_INT:
        info = ml_dtypes.iinfo(getattr(ml_dtypes, name))
        return np.arange(int(info.min), int(info.max) + 1).astype(
            getattr(ml_dtypes, name))
    if name in ("float16", "bfloat16"):
        dt = np.float16 if name == "float16" else ml_dtypes.bfloat16
        return np.arange(1 << 16, dtype=np.uint16).view(dt)
    if name == "float32":
        return _f32_specials()
    if name == "complex64":
        f = _f32_specials()
        return (np.stack([f, f[::-1]], -1).reshape(-1).view(np.complex64))
    raise ValueError(name)


def _raw(a):
    """(dtype, raw bytes as ints, value view for NaN-aware compare)."""
    a = np.asarray(a)
    if a.dtype.name in SUB_BYTE_INT:
        return a.dtype.name, a.astype(np.int16).tolist(), None
    width = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint32}[
        a.dtype.itemsize]
    raw = np.ascontiguousarray(a).view(width).reshape(-1).tolist()
    if a.dtype == np.complex64:
        vals = np.ascontiguousarray(a).view(np.float32).reshape(-1)
    else:
        with np.errstate(invalid="ignore"):
            vals = a.astype(np.float32).reshape(-1)
    return a.dtype.name, raw, vals


# The f8 grids with IEEE-style NaNs (any nonzero mantissa under an all-ones
# exponent), by mantissa width: the only ones with SIGNALLING NaNs.
F8_PAYLOAD_NAN = {"float8_e5m2": 2, "float8_e4m3": 3, "float8_e3m4": 4}


def _f8_nan_codes(name, quiet):
    """The quiet (top mantissa bit set) or signalling NaN codes of one of
    the F8_PAYLOAD_NAN grids, both signs."""
    m = F8_PAYLOAD_NAN[name]
    codes = np.arange(256, dtype=np.uint8)
    nan = (codes & 0x7F) > (0x7F & ~((1 << m) - 1))
    q = (codes & (1 << (m - 1))) != 0
    return codes[nan & (q if quiet else ~q)].view(getattr(ml_dtypes, name))


def _same_bits(metal, cpu, name):
    """Bit-identical -- with ONE pinned exception: a SIGNALLING NaN of the
    F8_PAYLOAD_NAN grids comes back quieted (its quiet bit set, payload and
    sign kept), because the host transfer quiets it, as IEEE conversion
    does (test_f8_signalling_nans_cross_callbacks_bit_exact, strict xfail).
    Every quiet NaN, every value and every other grid is exact."""
    dm, rm, _ = _raw(metal)
    dc, rc, _ = _raw(cpu)
    assert dm == dc
    if name not in F8_PAYLOAD_NAN:
        assert rm == rc
        return
    m = F8_PAYLOAD_NAN[name]
    rm, rc = np.array(rm), np.array(rc)
    snan = (((rc & 0x7F) > (0x7F & ~((1 << m) - 1)))
            & ((rc & (1 << (m - 1))) == 0))
    assert np.array_equal(rm[~snan], rc[~snan])
    assert np.array_equal(rm[snan], rc[snan] | (1 << (m - 1)))


PATTERN_TYPES = (F8 + ["float4_e2m1fn"] + SUB_BYTE_INT
                 + ["float16", "bfloat16", "float32", "complex64"])


@pytest.mark.parametrize("name", PATTERN_TYPES)
def test_every_bit_pattern_crosses_both_ways(name):
    """Operand path (what the callback sees), result path for a returned
    operand, and result path for a constant the callback makes itself --
    each metal == CPU on the raw bytes."""
    pat = _patterns(name)

    def scenario(dev):
        seen = []

        def echo(v):
            seen.append(np.array(np.asarray(v)))
            return np.asarray(v)

        def const(v):
            return pat.copy()

        out = jax.ShapeDtypeStruct(pat.shape, pat.dtype)
        f = jax.jit(lambda v: (jax.pure_callback(echo, out, v),
                               jax.pure_callback(const, out, v)))
        a, b = f(pat)
        return seen[0], np.asarray(a), np.asarray(b)

    metal, cpu = on_both(scenario)
    for m, c in zip(metal, cpu):
        _same_bits(m, c, name)
    _same_bits(metal[2], pat, name)   # the constant, as the callback made it


@pytest.mark.parametrize("name", ["float6_e2m3fn", "float6_e3m2fn"])
def test_every_f6_bit_pattern_crosses_both_ways(name):
    """The f6 grids against identity (XLA:CPU cannot carry them, so there is
    no CPU answer): all 64 encodings, operand and result paths."""
    pat = _patterns(name)
    seen = []

    def echo(v):
        seen.append(np.array(v))
        return np.asarray(v)

    with jax.default_device(metal_device()):
        out = jax.jit(lambda v: jax.pure_callback(
            echo, jax.ShapeDtypeStruct(pat.shape, pat.dtype), v))(pat)
    assert _raw(seen[0])[:2] == _raw(pat)[:2]
    assert _raw(out)[:2] == _raw(pat)[:2]


# --- the remaining paths, metal against CPU ---------------------------------

def test_checkify_runtime_errors():
    """checkify's `check` under jax_experimental_unsafe_xla_runtime_errors:
    the failed check raised from a host callback, at run time."""
    from jax._src import config as jax_config
    from jax.experimental import checkify

    def scenario(dev):
        out = []
        with jax_config.xla_runtime_errors(True):
            f = jax.jit(lambda x: (checkify.check(
                x > 0, "must be positive, got {x}", x=x), x * 2)[1])
            out.append(float(f(jnp.float32(3.0))))
            try:
                np.asarray(f(jnp.float32(-1.0)))
                jax.effects_barrier()
                out.append("no error")
            except Exception as e:  # noqa: BLE001
                out.append((type(e).__name__,
                            "must be positive, got -1.0" in str(e)))
        return out

    metal, cpu = on_both(scenario)
    assert metal == cpu == [6.0, ("JaxRuntimeError", True)]


def test_callback_with_explicit_sharding():
    """`sharding=` reaches emit_python_callback as an op sharding, which the
    lowering attaches to the custom call (mlir.set_sharding)."""
    def scenario(dev):
        f = jax.jit(lambda v: jax.pure_callback(
            lambda a: np.asarray(a) * 3,
            jax.ShapeDtypeStruct((4,), jnp.float32), v,
            sharding=jax.sharding.SingleDeviceSharding(dev)))
        return np.asarray(f(jnp.arange(4, dtype=jnp.float32))).tolist()

    metal, cpu = on_both(scenario)
    assert metal == cpu == [0.0, 3.0, 6.0, 9.0]


def test_long_error_message_keeps_its_tail():
    """A message longer than the 16 KiB error buffer is cut from the FRONT:
    the exception line, which is what says what went wrong, survives."""
    def scenario(dev):
        def boom(v):
            raise ValueError("x" * 20000 + " THE END")

        f = jax.jit(lambda v: jax.pure_callback(
            boom, jax.ShapeDtypeStruct((3,), jnp.float32), v))
        try:
            np.asarray(f(jnp.ones(3)))
        except Exception as e:  # noqa: BLE001
            return type(e).__name__, str(e).rstrip().endswith("THE END")
        return "no error"

    metal, cpu = on_both(scenario)
    assert metal == cpu == ("JaxRuntimeError", True)


@pytest.mark.parametrize("case", ["count", "shape", "dtype"])
def test_result_check_errors_carry_a_traceback(case):
    """jax's result-check errors arrive with a traceback header on both
    backends (the checking wrapper's frame stays in the text, as jax's
    `_wrapped_callback` does on CPU)."""
    fns = {"count": lambda v: (v, v),
           "shape": lambda v: np.ones(3, np.float32),
           "dtype": lambda v: np.ones(4, np.int32)}

    def scenario(dev):
        f = jax.jit(lambda v: jax.pure_callback(
            fns[case], jax.ShapeDtypeStruct((4,), np.float32), v))
        try:
            np.asarray(f(jnp.ones(4, jnp.float32)))
        except Exception as e:  # noqa: BLE001
            return "Traceback (most recent call last)" in str(e)
        return "no error"

    metal, cpu = on_both(scenario)
    assert metal == cpu == True  # noqa: E712


@pytest.mark.parametrize("platforms", [("cpu", "metal"), ("cpu", "cuda")])
def test_multi_platform_export_refuses_callbacks(platforms):
    """A multi-platform lowering of a callback is refused with jax's own
    error, whether or not metal is among the platforms."""
    from jax import export
    f = jax.jit(lambda v: jax.pure_callback(
        lambda a: a, jax.ShapeDtypeStruct((3,), jnp.float32), v))
    with pytest.raises(NotImplementedError,
                       match="multi-platform lowering for python_callback"):
        export.export(f, platforms=platforms)(
            jax.ShapeDtypeStruct((3,), jnp.float32))


def test_partitioned_callback_with_results_is_refused():
    """emit_python_callback's `partitioned` + results refusal, in jax's
    words, on both backends."""
    from jax._src import callback as cb
    from jax._src import core
    from jax._src.interpreters import mlir

    prim = core.Primitive("metaljax_test_partitioned")
    prim.multiple_results = True
    prim.def_abstract_eval(lambda x: [core.ShapedArray(x.shape, x.dtype)])

    def lowering(ctx, x):
        res, _, _ = cb.emit_python_callback(
            ctx, lambda a: (a,), None, [x], list(ctx.avals_in),
            list(ctx.avals_out), has_side_effect=False, returns_token=False,
            partitioned=True)
        return res

    mlir.register_lowering(prim, lowering)

    def scenario(dev):
        try:
            jax.jit(lambda v: prim.bind(v)[0])(jnp.ones(3))
        except ValueError as e:
            return str(e)
        return "no error"

    metal, cpu = on_both(scenario)
    assert metal == cpu == \
        "Partitioned callback not supported with return values."


def test_f64_callback_declines_on_metal():
    """Under jax_enable_x64 an f64 callback declines at compile, naming f64,
    as every f64 program does (the strict-f64 policy: the tape has no f64
    dtype code; tests/test_f64_policy.py).  CPU runs it."""
    with jax.enable_x64():
        f = jax.jit(lambda v: jax.pure_callback(
            lambda a: np.asarray(a) * 2,
            jax.ShapeDtypeStruct((3,), np.float64), v))
        x = np.arange(3, dtype=np.float64)
        with jax.default_device(cpu_device()):
            assert np.asarray(f(x)).tolist() == [0.0, 2.0, 4.0]
        with jax.default_device(metal_device()):
            with pytest.raises(Exception, match="f64"):
                np.asarray(f(x))


def test_bridge_preplaces_operands_for_jax_impls():
    """The bridge hands jax's own callback impls their operands ALREADY on
    the CPU device (`_operand_preplacer`: saves jax's numpy device_put,
    ~2.5 us an operand); what the user's function sees is unchanged (the
    tests above compare it with CPU).  Guards against the saving silently
    switching off: jax's closures must still be found by code object, and
    the impl must receive jax Arrays on metal -- while on CPU, which this
    must not touch, it receives XLA:CPU's numpy arrays."""
    import types
    from jax._src import callback as jcb
    from jax._src import debugging
    for rule in (jcb.pure_callback_lowering, jcb.io_callback_lowering,
                 debugging.debug_callback_lowering):
        assert [c.co_name for c in rule.__code__.co_consts
                if isinstance(c, types.CodeType)] == ["_callback"]

    impl = jcb.pure_callback_impl
    received = []

    def recording(*args, **params):
        received.append(type(args[0]).__name__)
        return impl(*args, **params)

    jcb.pure_callback_impl = recording
    try:
        def scenario(dev):
            received.clear()
            f = jax.jit(lambda v: jax.pure_callback(
                lambda a: np.asarray(a) + 1,
                jax.ShapeDtypeStruct((3,), jnp.float32), v))
            out = np.asarray(f(jnp.arange(3, dtype=jnp.float32))).tolist()
            return list(received), out

        metal, cpu = on_both(scenario)
    finally:
        jcb.pure_callback_impl = impl
    assert metal == (["ArrayImpl"], [1.0, 2.0, 3.0])
    assert cpu == (["ndarray"], [1.0, 2.0, 3.0])


# --- a failing callback runs once ------------------------------------------

def _raise_with_the_words_in_the_message():
    raise ValueError("Resource limit of the user's quota exceeded")


def _raise_with_the_words_in_a_source_line():
    raise ValueError("quota")  # Resource limit


_RAISERS = {"message": _raise_with_the_words_in_the_message,
            "source line": _raise_with_the_words_in_a_source_line}


@pytest.mark.parametrize("where", sorted(_RAISERS))
@pytest.mark.parametrize("shape", ["straight", "loop"])
def test_failing_callback_is_not_retried(shape, where, caplog):
    """A callback's error text is the user's whole traceback -- source lines
    and chained causes included -- and the runtime's recovery ladders look
    for Metal's "Resource limit" in error text.  A callback failure must
    never read as one (round-2 metal ran the straight program 3 times and
    the loop body 4 times on every program attempt: 6 -> 36 calls, the
    ordered io_callback repeated), and no program or loop body is ever run
    again once a callback in it has run.  XLA:CPU runs it once.

    The calls form ONE chain -- the pure callback reads the io callback's
    result, and the next io reads the carry the pure one fed -- so the log's
    order is the program's, not a schedule XLA:CPU happens to pick (an
    unordered pure_callback is otherwise free to run first)."""
    raiser = _RAISERS[where]

    def scenario(dev):
        log = []

        def bad(a):
            log.append(("pure", int(a)))
            if shape == "straight" or int(a) == 2:
                raiser()
            return np.asarray(a, np.float32)

        def io(a, _):
            log.append(("io", int(a)))
            return np.asarray(a, np.int32)

        def step(i, c):
            j = io_callback(io, jax.ShapeDtypeStruct((), jnp.int32), i, c,
                            ordered=True)
            return c + jax.pure_callback(
                bad, jax.ShapeDtypeStruct((), jnp.float32), j)

        words = None
        if shape == "straight":
            f = jax.jit(lambda c: step(jnp.int32(0), c))
        else:
            f = jax.jit(lambda c: jax.lax.fori_loop(0, 4, step, c))
        with caplog.at_level(logging.CRITICAL, logger="jax._src.callback"):
            try:
                np.asarray(f(jnp.float32(0)))
                jax.effects_barrier()
                res = "no error"
            except Exception as e:  # noqa: BLE001
                res = [type(e).__name__, str(e).split(":")[0]]
                words = "Resource limit" in str(e)
        return res, log, words

    metal, cpu = on_both(scenario)
    assert metal[:2] == cpu[:2]
    assert metal[0] == ["JaxRuntimeError", "INTERNAL"]
    assert len(metal[1]) == (2 if shape == "straight" else 6)
    # ...and the words did reach metal's runtime (its error text quotes the
    # source lines, which XLA:CPU's does not), so the test is not vacuous
    assert metal[2]


def test_callback_error_with_the_governors_words_is_internal(caplog):
    """A callback whose error says "metaljax out of memory" (say, a program
    it ran was refused by the memory governor) is a failed callback --
    INTERNAL, as on XLA:CPU -- not this program's RESOURCE_EXHAUSTED (which
    round 2 reported)."""
    def scenario(dev):
        def bad(a):
            raise MemoryError("metaljax out of memory (the user's own words)")

        f = jax.jit(lambda v: jax.pure_callback(
            bad, jax.ShapeDtypeStruct((), jnp.float32), v))
        with caplog.at_level(logging.CRITICAL, logger="jax._src.callback"):
            try:
                np.asarray(f(jnp.float32(1)))
                return "no error"
            except Exception as e:  # noqa: BLE001
                return type(e).__name__, str(e).split(":")[0]

    metal, cpu = on_both(scenario)
    assert metal == cpu == ("JaxRuntimeError", "INTERNAL")


# --- a callback calling its own program -------------------------------------

_REENTRY = """
import numpy as np, jax, jax.numpy as jnp

def attempt(dev, kind):
    depth, holder = [], {}

    def host(a):
        if not depth:
            depth.append(1)
            try:
                return np.asarray(holder["call"](
                    jax.device_put(np.asarray(a), dev)))
            finally:
                depth.pop()
        return np.asarray(a) + np.float32(1)

    f = jax.jit(lambda v: jax.pure_callback(
        host, jax.ShapeDtypeStruct((), jnp.float32), v))
    x = jax.device_put(np.float32(1), dev)
    holder["call"] = f if kind == "jit" else f.lower(x).compile()
    try:
        return "returned %s" % float(holder["call"](x))
    except Exception as e:
        guard = "a host callback called the program that is running it" in str(e)
        return "raised %s guard=%s" % (type(e).__name__, guard)

for plat in ("metal", "cpu"):
    for kind in ("jit", "aot"):
        print("REENTRY", plat, kind, attempt(jax.devices(plat)[0], kind),
              flush=True)
"""


def test_callback_calling_its_own_program():
    """A callback that calls the function it runs in.

    Through jax.jit it works on both backends: inside the callback jax runs
    under default_device(cpu), so the recursive call is a fresh cache entry
    -- a SECOND executable.  Through an AOT `Compiled` object it is the very
    same executable: XLA:CPU runs it re-entrantly; metal raises its guard
    (`Program::run`: one run's state is not re-entrant).  A DOCUMENTED
    DIVERGENCE, pinned here so that a change to the guard or to the
    submission-lock yield cannot quietly turn it into a hang (without the
    guard, the run would wait on its own program lock forever; the 0.11.9
    release raised a different error there, from jax).  The timeout is the
    watchdog."""
    try:
        proc = _run(_REENTRY, {"JAX_PLATFORMS": "metal,cpu"}, timeout=180)
    except subprocess.TimeoutExpired:
        pytest.fail("a callback calling its own program hung (killed after "
                    "180 s)")
    got = [x for x in proc.stdout.splitlines() if x.startswith("REENTRY ")]
    assert got == [
        "REENTRY metal jit returned 2.0",
        "REENTRY metal aot raised JaxRuntimeError guard=True",
        "REENTRY cpu jit returned 2.0",
        "REENTRY cpu aot returned 2.0",
    ], proc.stdout + proc.stderr[-2000:]


# --- f8 NaN payloads ---------------------------------------------------------

def _nan_paths(codes):
    """What a callback sees of `codes` (they reach it through a host
    transfer), what comes back when it returns them, and what comes back of
    a copy it makes itself -- as raw bytes, metal and CPU."""
    def scenario(dev):
        seen = []

        def echo(v):
            seen.append(np.array(np.asarray(v)).view(np.uint8).tolist())
            return np.asarray(v)

        def const(v):
            return codes.copy()

        out = jax.ShapeDtypeStruct(codes.shape, codes.dtype)
        a, b = jax.jit(lambda v: (jax.pure_callback(echo, out, v),
                                  jax.pure_callback(const, out, v)))(codes)
        return (seen[0], np.asarray(a).view(np.uint8).tolist(),
                np.asarray(b).view(np.uint8).tolist())

    return on_both(scenario)


@pytest.mark.parametrize("name", sorted(F8_PAYLOAD_NAN))
def test_f8_quiet_nan_payloads_cross_callbacks_bit_exact(name):
    """Every QUIET NaN of the payload-carrying f8 grids, through the operand,
    an echoed result and a constant result: bit for bit, as on XLA:CPU.  The
    device's f16 storage and the host transfer carry the payload; the
    bridge moves it by its bits (round 3 cast through ml_dtypes, which
    collapsed all of them to the canonical NaN)."""
    q = _f8_nan_codes(name, quiet=True)
    metal, cpu = _nan_paths(q)
    assert cpu == (q.view(np.uint8).tolist(),) * 3
    assert metal == cpu


@pytest.mark.parametrize("layout", ["scalar", "fortran", "reversed"])
def test_f8_nan_payloads_in_any_layout(layout):
    """The bit-level NaN move on a 0-d operand and result, and on results
    the callback returns in a non-default layout (numpy hands the bridge
    strided views): e4m3's quiet NaNs among ordinary values."""
    q = _f8_nan_codes("float8_e4m3", quiet=True)
    vals = np.arange(-7, 7, dtype=np.float32).astype(ml_dtypes.float8_e4m3)
    x = np.concatenate([q, vals]).reshape(2, -1)
    if layout == "scalar":
        x = x[0, 3]
    ret = {"scalar": lambda a: np.asarray(a),
           "fortran": lambda a: np.asfortranarray(np.asarray(a)),
           "reversed": lambda a: np.asarray(a)[::-1, ::-1]}[layout]

    def scenario(dev):
        seen = []

        def cb(a):
            seen.append(np.array(np.asarray(a)).view(np.uint8).tolist())
            return ret(a)

        out = jax.ShapeDtypeStruct(x.shape, x.dtype)
        r = jax.jit(lambda v: jax.pure_callback(cb, out, v))(x)
        return seen[0], np.asarray(r).view(np.uint8).tolist()

    metal, cpu = on_both(scenario)
    assert cpu[0] == np.asarray(x).view(np.uint8).tolist()
    assert metal == cpu


@pytest.mark.parametrize("name", F8 + ["float4_e2m1fn"])
def test_every_float_code_crosses_bridge_to_bridge(name):
    """The bridge alone, no host transfer in the way: a callback's result
    handed straight to a second callback, and that one's result to a third.
    Every encoding of every emulated float grid stored in f16 or f32 --
    SIGNALLING NaNs included, which only the transfer quiets -- arrives
    bit for bit, as on XLA:CPU."""
    pat = _patterns(name)

    def scenario(dev):
        seen = []

        def make(v):
            return pat.copy()

        def echo(v):
            seen.append(np.array(np.asarray(v)).view(np.uint8).tolist())
            return np.asarray(v)

        def look(v):
            seen.append(np.array(np.asarray(v)).view(np.uint8).tolist())

        out = jax.ShapeDtypeStruct(pat.shape, pat.dtype)

        def f(v):
            a = jax.pure_callback(make, out, v)
            b = jax.pure_callback(echo, out, a)
            io_callback(look, None, b, ordered=True)
            return v

        np.asarray(jax.jit(f)(jnp.float32(0)))
        jax.effects_barrier()
        return seen

    metal, cpu = on_both(scenario)
    assert cpu == [pat.view(np.uint8).tolist()] * 2
    assert metal == cpu


@pytest.mark.xfail(strict=True, reason=(
    "the host transfer, not the callback bridge: an emulated f8 value "
    "crosses into and out of its f16 device storage through "
    "llvm::APFloat::convert (EmulatedDecode in metal_client.cc, "
    "EmulatedEncode in metal_buffer.cc), which QUIETS a signalling NaN, as "
    "IEEE 754 conversion does -- so the signalling NaNs (e5m2 2 of 256, "
    "e4m3 6, e3m4 14) reach a callback and come back from one with their "
    "quiet bit set (sign and payload kept).  XLA:CPU passes them through.  "
    "The bridge itself carries them bit for bit "
    "(test_every_float_code_crosses_bridge_to_bridge); the fix is a "
    "non-quieting storage encoding for the transfer (the narrowfloat "
    "item)."))
@pytest.mark.parametrize("name", sorted(F8_PAYLOAD_NAN))
def test_f8_signalling_nans_cross_callbacks_bit_exact(name):
    s = _f8_nan_codes(name, quiet=False)
    metal, cpu = _nan_paths(s)
    assert cpu == (s.view(np.uint8).tolist(),) * 3
    assert metal == cpu
