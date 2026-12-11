"""jax_plugins entry for the metaljax Metal PJRT plugin.

jax discovers this via the `jax_plugins` namespace package and calls
initialize() at backend-discovery time.  The plugin is the fully-native
dylib (an xla::PjRtClient; plugin-native/): since the Stage-1 retirement
(0.11.6) there is no other engine, and nothing here imports the `metaljax`
package -- the loader locates its lib/ directory with find_spec, so no
Python is pulled into the process beyond this module.
"""

import ctypes
import functools
import importlib.util
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_NATIVE_DYLIB = "libmetal_pjrt_native.dylib"


def _library_path() -> Path | None:
    env = os.environ.get("METALJAX_PLUGIN_PATH")
    if env:  # an explicit override always wins (measurements pin builds this
        p = Path(env)             # way, often under a frozen file name)
        return p if p.exists() else None
    # Packaged location (wheel and editable installs alike), found WITHOUT
    # importing metaljax.
    try:
        spec = importlib.util.find_spec("metaljax")
    except (ImportError, ValueError):
        spec = None
    locations = getattr(spec, "submodule_search_locations", None) if spec else None
    if locations:
        p = Path(next(iter(locations))) / "lib" / _NATIVE_DYLIB
        if p.exists():
            return p
    # Repo layout fallback: <root>/src/jax_plugins/metal/__init__.py, with
    # the plugin freshly built by bazel.
    root = Path(__file__).resolve().parents[3]
    p = root / "plugin-native" / "bazel-bin" / "metal" / _NATIVE_DYLIB
    return p if p.exists() else None


# METALJAX_MATMUL_PRECISION is THE switch between exact f32 and the neural
# accelerators' faster, less precise f32 path; MLX's own variables are an
# implementation detail of the current engine, not an interface (Oleg,
# 2026-11-30).  The same rule lives in the plugin's static initializer
# (plugin-native/metal/metal_client.cc `ApplyMatmulPrecision`), which runs
# when jax dlopens the dylib below; applying it here first, through
# `logging`, gives a Python user exactly one message.
#   "high" (unset, or any unrecognised value): f32 GEMM / attention /
#       quantized matmul stay OFF the accelerators -- MLX_ENABLE_TF32=0,
#       overriding an exported value (bf16/f16 keep them);
#   "highest": the historical whole-arch pin -- MLX_METAL_GPU_ARCH=
#       applegpu_g16g (no accelerator kernels for any dtype) and
#       MLX_ENABLE_TF32=0, both overriding exported values;
#   "default": MLX's own behaviour -- MLX_ENABLE_TF32=1 unless exported
#       (accelerator f32 at ~4e-3 relative error).
# METALJAX_PRECISION_APPLIED ("<pid>:K=V,...", the two precision variables
# only) records what METALJAX wrote -- in this process, plus an ancestor's
# entries whose value is still unchanged -- never a user's export, so neither
# the plugin's copy of this rule nor a child process warns about values
# metaljax itself set; a child that inherits a STRICTER value than its mode
# asks for keeps it (nothing is erased) and is told once.  The override is process-wide: any other MLX loaded into
# the process (a pip `mlx` imported later) sees the same values.  The
# command-buffer budgets (MLX_MAX_OPS_PER_BUFFER, MLX_MAX_MB_PER_BUFFER,
# MLX_MAX_MB_TRANSIENT_ONLY) are not touched here: exported values win.
_PRECISION_MARKER = "METALJAX_PRECISION_APPLIED"


_PRECISION_VARS = ("MLX_ENABLE_TF32", "MLX_METAL_GPU_ARCH")


def _parse_precision_record(text):
    """("<pid>", {var: value}) from METALJAX_PRECISION_APPLIED; a record
    without the "<pid>:" prefix is ignored, and only the two precision
    variables are ever read from it."""
    pid, colon, body = text.partition(":")
    if not colon:
        return None, {}
    recorded = {}
    for kv in body.split(","):
        k, eq, v = kv.partition("=")
        if eq and k in _PRECISION_VARS:
            recorded[k] = v
    return pid, recorded


def _apply_matmul_precision(environ=None, log=None, pid=None):
    env = os.environ if environ is None else environ
    log = logger if log is None else log
    pid = os.getpid() if pid is None else pid
    mode = env.get("METALJAX_MATMUL_PRECISION", "high")
    if mode not in ("high", "highest", "default"):
        mode = "high"
    # The record a metaljax loader / plugin left (this process's or an
    # ancestor's): what METALJAX itself wrote.  It decides only whether to
    # warn or note; nothing is ever erased -- an inherited value is honoured
    # like an export (0.12.0's behaviour, and the exact side).
    _rec_pid, recorded = _parse_precision_record(
        env.get(_PRECISION_MARKER, ""))

    def from_metaljax(k):
        return k in env and recorded.get(k) == env[k]

    applied = {}
    if mode == "default":
        if "MLX_ENABLE_TF32" not in env:
            applied["MLX_ENABLE_TF32"] = "1"
    else:
        applied["MLX_ENABLE_TF32"] = "0"
        if mode == "highest":
            applied["MLX_METAL_GPU_ARCH"] = "applegpu_g16g"
    # A value this mode would not set, inherited from a metaljax ancestor
    # and STRICTER than the mode asks for: kept, but said once.
    if (mode == "default" and "MLX_ENABLE_TF32" not in applied
            and from_metaljax("MLX_ENABLE_TF32")
            and _same_setting("MLX_ENABLE_TF32", env["MLX_ENABLE_TF32"], "0")):
        log.warning(
            "metaljax: note: keeping MLX_ENABLE_TF32=%s inherited from a "
            "metaljax parent process: under METALJAX_MATMUL_PRECISION=default "
            "f32 matmuls still stay off the neural accelerators (exact, "
            "slower). Unset MLX_ENABLE_TF32 in this process's environment "
            "for MLX's default.", env["MLX_ENABLE_TF32"])
    if (mode != "highest" and from_metaljax("MLX_METAL_GPU_ARCH")):
        log.warning(
            "metaljax: note: keeping MLX_METAL_GPU_ARCH=%s inherited from a "
            "metaljax parent process (METALJAX_MATMUL_PRECISION=highest "
            "there): under =%s bf16 / f16 / quantized matmuls also stay off "
            "the neural accelerators (slower). Unset MLX_METAL_GPU_ARCH in "
            "this process's environment for this mode's kernels.",
            env["MLX_METAL_GPU_ARCH"], mode)
    for k, v in applied.items():
        user = env.get(k)
        if (user is not None and not from_metaljax(k)
                and not _same_setting(k, user, v)):
            log.warning(
                "metaljax: ignoring %s=%s: METALJAX_MATMUL_PRECISION=%s sets "
                "%s=%s (f32 matmuls %s), for this whole process -- any other "
                "MLX loaded into it too. MLX_* variables are not a metaljax "
                "interface; use METALJAX_MATMUL_PRECISION=default for MLX's "
                "faster, less precise f32 path, or =highest for no "
                "accelerator kernels.", k, user, mode, k, v,
                "with no accelerator kernels" if mode == "highest"
                else "exact, off the neural accelerators")
    record = {k: v for k, v in recorded.items()
              if env.get(k) == v and k not in applied}
    for k, v in applied.items():
        env[k] = v
        record[k] = v
    env[_PRECISION_MARKER] = f"{pid}:" + ",".join(
        f"{k}={v}" for k, v in sorted(record.items()))


def _same_setting(k, a, b):
    if k == "MLX_ENABLE_TF32":  # MLX reads it with atoi
        import re

        def num(x):  # C's atoi: leading integer, else 0
            m = re.match(r"\s*([+-]?\d+)", x)
            return int(m.group(1)) if m else 0
        return num(a) == num(b)
    return a == b


def initialize():
    path = _library_path()
    if path is None:
        logger.warning(
            "metaljax native plugin dylib not found; install the wheel or "
            "build it (cd plugin-native && bazel build "
            "//metal:libmetal_pjrt_native.dylib)")
        return
    _apply_matmul_precision()
    import jax._src.xla_bridge as xb

    # Keep CPU (priority 0) as the default backend; select metal explicitly
    # via JAX_PLATFORMS=metal / jax.config.update('jax_platforms', 'metal')
    # or jax.devices('metal').
    _watch_cache_latch()
    xb.register_plugin("metal", priority=-1, library_path=str(path))
    _register_linalg_lowerings(callbacks=_install_native_callbacks(path),
                               donation=True)
    _install_gc_hook(path)


_CACHE_WARNED = False

_CACHE_OFF_FOR_PROCESS = (
    "metaljax: the first program this process compiled runs on metal, so "
    "jax's persistent compilation cache (jax_compilation_cache_dir) is now "
    "off for the whole process, CPU programs included: jax decides once, at "
    "the first compile, whether the cache is used, and jax does not cache "
    "metal programs")

_CACHE_METAL_NOT_STORED = (
    "metaljax: programs compiled for metal are not stored in jax's persistent "
    "compilation cache (jax_compilation_cache_dir: a serialized metal "
    "executable is its program, and loading one compiles it again, so "
    "metaljax keeps metal programs out of the cache); the programs of the "
    "backend that compiled first still are")

_CACHE_HOOK_MISSING = (
    "metaljax: this jax has no callable "
    "jax._src.compilation_cache.is_cache_used, so metaljax cannot keep metal "
    "programs out of jax's persistent compilation cache "
    "(jax_compilation_cache_dir): metal programs may enter it, and a hit "
    "compiles the program again")


def _cache_note(backend, latched_before, used):
    """Called after each compilation_cache.is_cache_used(backend): says ONCE
    per process what the persistent cache does for metal, when a cache
    directory is set and a metal program is compiled.  Nothing otherwise."""
    global _CACHE_WARNED
    if _CACHE_WARNED or getattr(backend, "platform", None) != "metal":
        return
    from jax._src import compilation_cache as cc
    if not cc.is_persistent_cache_enabled():
        return
    if not latched_before:
        _CACHE_WARNED = True
        logger.warning(_CACHE_OFF_FOR_PROCESS)
    elif used:
        _CACHE_WARNED = True
        logger.warning(_CACHE_METAL_NOT_STORED)


def _watch_cache_latch():
    """Stage 0 of notes/compilation-cache-plan-2026-11-30.md, at the place
    jax decides: compiler._get_cache_key calls compilation_cache.
    is_cache_used(backend) on EVERY compile, and the FIRST call latches the
    answer for the whole process (compilation_cache.py: `_cache_checked`,
    `_cache_used`; platforms tpu / gpu / cpu / neuron only, so a metal first
    compile turns the cache off for CPU too).  The function is wrapped once
    -- jax's own answer for every backend but metal, False for metal (see the
    wrapper), jax's latch untouched, never a raise of its own, and jax's
    reset_cache() (which resets the latch, not the function) keeps it -- and
    `_cache_note` reports, once per process:
      * the latch taken by a metal compile: the cache is off process-wide;
      * the latch taken earlier by a backend that caches: metal programs are
        not stored, that backend's still are.
    Nothing for processes that never compile for metal, nothing when no
    cache directory is set (round-3 review C2 / T2: the round-2 check, at
    client creation and keyed on the default backend, said the wrong thing
    in both orders).  Through logging, never warnings.warn: jax's tests run
    with warnings as errors.  The planned cache work hooks the same function.
    """
    try:
        from jax._src import compilation_cache as cc
        orig = getattr(cc, "is_cache_used", None)
    except Exception:  # noqa: BLE001 - a missing hook point is not fatal
        cc = orig = None
    if not callable(orig):
        # Not fatal, but no longer silent: the plugin serializes executables,
        # so without the hook jax may store metal programs in its cache.
        logger.warning(_CACHE_HOOK_MISSING)
        return
    if getattr(orig, "_metaljax_watch", False):
        return

    @functools.wraps(orig)
    def is_cache_used(backend):
        latched_before = bool(getattr(cc, "_cache_checked", True))
        used = orig(backend)
        try:
            _cache_note(backend, latched_before, used)
        except Exception:  # noqa: BLE001 - a note must never break a compile
            pass
        # The plugin serializes executables (for jax.experimental.
        # serialize_executable), so once a backend that caches has latched
        # the cache ON, jax would store and reload metal programs too -- and a
        # metal "hit" compiles the program again (the blob is the program, not
        # a compiled artifact).  Admitting metal to the cache is a decision of
        # its own (notes/compilation-cache-plan-2026-11-30.md, Stage 2), not a
        # side effect of serialization: metal programs stay out.  jax's own
        # latch is untouched (`orig` ran above), so CPU caching is unchanged.
        if getattr(backend, "platform", None) == "metal":
            return False
        return used

    is_cache_used._metaljax_watch = True
    cc.is_cache_used = is_cache_used


# --------------------------------------------------------------------------
# the plugin's callback bridge (P13)
# --------------------------------------------------------------------------
#
# jax's debug.print / debug.callback / pure_callback / io_callback lower, on
# every backend, to something that eventually calls the user's Python. The
# native plugin holds no interpreter, so the callable stays HERE, in the
# registry below, and the dylib reaches it through one C function pointer.
#
# ctypes is what makes that safe: a CFUNCTYPE callback acquires the GIL for the
# duration of the call and releases it after, so the GIL enters the native
# engine only inside a user callback.
#
# The registry holds WEAK references.  The strong one is jax's own: the
# lowering hands every callable to `module_context.add_host_callback`, exactly
# as XLA:CPU's does, and jax keeps that list with the Lowered object and with
# every executable compiled from it -- so a callable lives as long as some
# program that can call it, and no longer (the registry used to keep every
# callback ever lowered, and everything its closure held, for the life of the
# process).
#
# Slot 0 is never handed out.  ctypes cannot report an exception that escapes
# a CFUNCTYPE callback: it prints it and returns whatever the result register
# holds, which on arm64 is the FIRST ARGUMENT -- the index.  The trampoline
# catches everything, but if anything ever escaped it anyway, index 0 would
# read as success (rc 0) with zero-filled results; from slot 1 on it cannot.
_NATIVE_CALLBACKS: list = [lambda: None]
# The ctypes callback object: freeing it would leave the dylib holding a
# dangling function pointer.
_NATIVE_TRAMPOLINE = None


class _HostBuffer(ctypes.Structure):
    """`MetaljaxHostBuffer` (plugin-native/runtime/host_callback.h)."""

    _fields_ = [("data", ctypes.c_void_p),
                ("dtype", ctypes.c_int32),
                ("rank", ctypes.c_int32),
                ("dims", ctypes.POINTER(ctypes.c_int64))]


_TRAMPOLINE_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(_HostBuffer), ctypes.c_int32, ctypes.POINTER(_HostBuffer),
    ctypes.POINTER(ctypes.c_char), ctypes.c_int32)


def _host_dtypes():
    """`MetaljaxHostDtype` -> (storage dtype, logical dtype), in the enum's
    order.  The logical one is None for the plain types and set only for the
    EMULATED grids (codes 13 on), whose buffer holds the VALUE in a wider
    storage dtype -- the device's own representation (plugin-native/runtime/
    dtypes.cc) -- while the callback sees the ml_dtypes type jax declared, as
    XLA:CPU hands it over.  A grid this ml_dtypes lacks is left as its name,
    and a buffer of it raises."""
    import ml_dtypes
    import numpy as np
    plain = [np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8,
             np.uint16, np.uint32, np.uint64, np.float16, ml_dtypes.bfloat16,
             np.float32, np.complex64]
    table = [(np.dtype(t), None) for t in plain]
    f16, f32 = np.dtype(np.float16), np.dtype(np.float32)
    i8, u8 = np.dtype(np.int8), np.dtype(np.uint8)
    for storage, name in [
            (f16, "float8_e4m3fn"), (f16, "float8_e5m2"),
            (f16, "float8_e4m3"), (f16, "float8_e3m4"),
            (f32, "float8_e8m0fnu"), (f16, "float8_e4m3b11fnuz"),
            (f16, "float8_e5m2fnuz"), (f16, "float8_e4m3fnuz"),
            (f16, "float6_e2m3fn"), (f16, "float6_e3m2fn"),
            (f16, "float4_e2m1fn"), (i8, "int4"), (u8, "uint4"),
            (i8, "int2"), (u8, "uint2")]:
        logical = getattr(ml_dtypes, name, None)
        table.append((storage, name if logical is None
                      else np.dtype(logical)))
    return table


def _callback_error_text(exc: BaseException, limit: int) -> bytes:
    """The PJRT error text for a callback's exception: the whole formatted
    traceback, as XLA:CPU reports it (its handler raises `CpuCallback error
    calling callback: <traceback>`), cut to `limit` bytes from the FRONT when
    it must be cut -- the exception itself is the last line."""
    import traceback
    te = traceback.TracebackException.from_exception(exc)
    # The trampoline's own frame is the bridge, not the user's business; the
    # traceback starts at the result-checking wrapper, which is where XLA:CPU's
    # starts too (jax's `_wrapped_callback`).
    te.stack = traceback.StackSummary.from_list(
        [f for f in te.stack
         if not (f.filename == __file__ and f.name == "trampoline")])
    text = "".join(te.format()).rstrip("\n")
    data = text.encode("utf-8", "replace")
    if len(data) <= limit:
        return data
    marker = b"...\n"
    keep = data[len(data) - max(limit - len(marker), 0):]
    # never start inside a multi-byte character
    keep = keep.decode("utf-8", "ignore").encode("utf-8")
    return (marker + keep)[:limit]


def _install_native_callbacks(path: Path):
    """Install the trampoline, and return the registrar the lowerings use.

    Returns None when the dylib predates the bridge (or ctypes cannot open
    it), which leaves the callback lowerings unregistered -- so jax refuses
    debug.print at TRACE time with its own message rather than the plugin
    failing at execute.

    What crosses here is what XLA:CPU's `xla_ffi_python_cpu_callback`
    handler (jaxlib/py_client_cpu.cc) does on its side of the same contract:
    each operand becomes a read-only numpy array that OWNS its bytes (a
    callback may keep its arguments -- `debug.callback(saved.append, x)` is
    the common case -- and the plugin's buffers die when the call returns),
    and each result, already checked against the declared types by the
    lowering's wrapper, is copied into the plugin's staging buffer.  One copy
    each way, as on CPU.  The copy is also what makes the next step free:
    jax's callback impls device_put the operands onto the CPU device, and an
    owned buffer is something the CPU client may alias instead of copying
    again (it does at 64-byte alignment -- every allocation of 1 KiB and up).

    The copies are ordinary pageable host memory, which the plugin's memory
    governor does not count: a multi-GB operand briefly doubles its bytes on
    the host, as it does on CPU.  Pageable memory swaps rather than wedging
    the machine, so this is a cost, not a no-panic hazard.
    """
    global _NATIVE_TRAMPOLINE
    import ml_dtypes
    import numpy as np

    try:
        lib = ctypes.CDLL(str(path))
        setter = lib.metaljax_native_set_callback_trampoline
    except (OSError, AttributeError) as e:
        logger.warning("metaljax: no callback bridge in the plugin: %s", e)
        return None

    dtypes = _host_dtypes()

    def layout(buf):
        """(storage dtype, logical dtype or None for a plain type, shape,
        element count) of one host buffer."""
        storage, logical = dtypes[buf.dtype]
        if isinstance(logical, str):
            raise TypeError(
                f"metaljax: a host callback buffer of {logical} needs an "
                f"ml_dtypes that has it")
        shape = tuple(buf.dims[i] for i in range(buf.rank))
        n = 1
        for d in shape:
            n *= d
        return storage, logical, shape, n

    def view(buf, storage, shape, n):
        """The numpy array over one host buffer, in its STORAGE dtype -- a
        view, never a copy."""
        raw = (ctypes.c_char * (n * storage.itemsize)).from_address(buf.data)
        return np.frombuffer(raw, dtype=storage).reshape(shape)

    # The f8 grids whose NaN carries a payload (IEEE-style: an all-ones
    # exponent and ANY nonzero mantissa -- 6 NaN encodings of 256 in e5m2,
    # 14 in e4m3, 30 in e3m4), by their mantissa width.  ml_dtypes' cast
    # collapses every one of them to its canonical NaN (sign kept), in both
    # directions, while the device's f16 storage carries the payload: the
    # host transfer (metal_dtypes.cc's code tables) puts an f8 NaN's
    # mantissa in the TOP bits of the f16 one and reads it back from there,
    # signalling NaNs included (tests/test_callbacks.py
    # test_f8_signalling_nans_cross_callbacks_bit_exact).  So for these
    # three the bridge moves a NaN by its bits, on that same rule.  The
    # other grids need nothing: e4m3fn has one NaN per sign, the FNUZ grids
    # and e8m0fnu one NaN, f4/f6 none -- ml_dtypes' cast lands on it.
    nan_mant = {np.dtype(getattr(ml_dtypes, k)): m for k, m in
                (("float8_e5m2", 2), ("float8_e4m3", 3), ("float8_e3m4", 4))
                if hasattr(ml_dtypes, k)}

    def nan_from_storage(store, out, m):
        """Overwrite `out`'s NaN elements with the f8 NaN whose sign and
        mantissa are the f16 storage's sign and top `m` mantissa bits.  A
        payload with none of those bits set (no transfer or callback writes
        one; arithmetic could) becomes the quiet NaN rather than an
        infinity, which is what the device-to-host transfer's encode table
        makes of it too."""
        h = store.view(np.uint16)
        nan = (h & 0x7FFF) > 0x7C00
        if not nan.any():
            return
        h = h[nan]
        kept = (h & 0x3FF) >> (10 - m)
        kept = np.where(kept == 0, 1 << (m - 1), kept)
        exp = 0x7F & ~((1 << m) - 1)
        out.view(np.uint8)[nan] = (((h >> 8) & 0x80) | exp | kept).astype(
            np.uint8)

    def nan_to_storage(value, store, m):
        """The inverse: `value`'s f8 NaN elements into `store` as the f16
        NaN with the same sign and the mantissa in its top bits -- bit for
        bit, a signalling NaN staying signalling, as the host transfer's
        decode table stores it."""
        b = value.view(np.uint8)
        nan = (b & 0x7F) > (0x7F & ~((1 << m) - 1))
        if not nan.any():
            return
        b = b[nan].astype(np.uint16)
        store.view(np.uint16)[nan] = (((b & 0x80) << 8) | 0x7C00
                                      | ((b & ((1 << m) - 1)) << (10 - m)))

    def operand(buf):
        storage, logical, shape, n = layout(buf)
        if n == 0 or not buf.data:
            out = np.empty(shape, storage if logical is None else logical)
        elif logical is None:
            out = view(buf, storage, shape, n).copy()
        else:
            # an emulated grid: the storage holds exact values, so the cast
            # IS the decode (and is the copy) -- for every encoding but the
            # payload-carrying f8 NaNs, which move by their bits.
            store = view(buf, storage, shape, n)
            # (a signalling NaN in the storage makes the cast raise numpy's
            # "invalid value" warning; the bits below are what count)
            with np.errstate(invalid="ignore"):
                out = store.astype(logical)
            m = nan_mant.get(logical)
            if m is not None:
                nan_from_storage(store, out, m)
        out.flags.writeable = False
        return out

    def result(buf, value):
        storage, logical, shape, n = layout(buf)
        if n == 0 or not buf.data:
            return
        value = np.asarray(value)
        if logical is not None:
            # exact: the values are on-grid (and the f8 NaNs move by bits)
            with np.errstate(invalid="ignore"):
                store = value.astype(storage)
            m = nan_mant.get(logical)
            if m is not None and value.dtype == logical:
                nan_to_storage(value, store, m)
            value = store
        view(buf, storage, shape, n)[...] = value

    def trampoline(index, nin, ins, nout, outs, error, error_len):
        try:
            fn = _NATIVE_CALLBACKS[index]()
            if fn is None:
                raise RuntimeError(
                    "metaljax: this program's host callback was released "
                    "with the jax objects that lowered it")
            outputs = fn(*[operand(ins[i]) for i in range(nin)])
            if len(outputs) != nout:
                raise RuntimeError(
                    f"Mismatched number of outputs from callback. "
                    f"Expected: {nout}, Actual: {len(outputs)}")
            for i in range(nout):
                result(outs[i], outputs[i])
            return 0
        except BaseException as e:   # noqa: BLE001 - it becomes a PJRT error
            # Nothing may escape from here (see _NATIVE_CALLBACKS): formatting
            # a traceback reads source files and can itself fail.
            room = max(error_len - 1, 0)
            try:
                msg = _callback_error_text(e, room)
            except BaseException:   # noqa: BLE001
                try:
                    msg = f"{type(e).__name__}: {e}".encode(
                        "utf-8", "replace")[:room]
                except BaseException:   # noqa: BLE001
                    msg = b"metaljax: host callback failed"[:room]
            try:
                ctypes.memmove(error, msg, len(msg))
                error[len(msg)] = b"\0"
            except BaseException:   # noqa: BLE001
                pass
            return 1

    _NATIVE_TRAMPOLINE = _TRAMPOLINE_TYPE(trampoline)
    setter.argtypes = [ctypes.c_void_p]
    setter.restype = None
    setter(ctypes.cast(_NATIVE_TRAMPOLINE, ctypes.c_void_p))

    import threading
    import weakref
    lock = threading.Lock()

    def register(fn) -> int:
        # Under the lock: jax lowers on any thread, and two registrations
        # interleaving between the append and the len() would hand both call
        # sites ONE index -- one of them calling the other's callback.
        with lock:
            _NATIVE_CALLBACKS.append(weakref.ref(fn))
            return len(_NATIVE_CALLBACKS) - 1

    return register


# --------------------------------------------------------------------------
# the plugin's cycle-collector hook
# --------------------------------------------------------------------------
#
# Metal caps a process at ~499k LIVE buffers, and what holds buffers that
# MLX's cache clear cannot free is dead Python objects in reference cycles: a
# config sweep's dropped model managers, each holding its parameters' device
# arrays.  CPython reaches those late -- on 3.14.4, whose old generation is
# collected incrementally, a worker with a 2M-object heap had 331 dead
# managers (~497k buffers) uncollected when Metal's cap refused the next
# execute.  So an execute asks for a collection where it recovers from that
# cap, and where it reaches the memory governor's hard line (at most once a
# second there), and nowhere else (plugin-native/runtime/program.h
# `gc_collect` names every point and why).
#
# The hook below never runs on the thread that asked.  That thread holds its
# program's run lock, and a collection runs arbitrary finalizers: one that
# blocked on a lock held by a thread waiting for that run wedged both for good
# when it ran there.  The plugin calls the hook on a collector thread of its
# own, which holds no plugin lock (ctypes takes the GIL there), while the
# asking thread waits for the round, bounded (METALJAX_GC_TIMEOUT_MS, 10 s),
# with the submission lock yielded -- and goes on without it past the bound
# (plugin-native/runtime/host.cc `gc_collect`).  A dylib that predates the
# setter keeps its recoveries without a collection, as before.
_GC_HOOK = None
# Rounds the hook answered with a full collection begun after it was called
# (its own, or another thread's), and rounds that first waited out another
# thread's collection (diagnostics; tests read them).
_GC_HOOK_CALLS = 0
_GC_HOOK_WAITS = 0
# How long a round waits for collections it cannot use to end, in seconds
# (see `hook` below): the plugin's own bound on the asking thread's wait,
# METALJAX_GC_TIMEOUT_MS, read the way the plugin reads it (host.cc
# `gc_bound_ns`), once, at install.  A collector thread that waited longer
# than the asking thread would sit in a round nobody waits for any more --
# and host.cc answers every request with nothing while a round is older than
# the bound.  0, as in the plugin, turns the collection off.
_GC_HOOK_WAIT_S = 10.0


def _gc_timeout_s() -> float:
    # std::atoll: leading blanks, an optional sign, the digits that follow
    # (anything else ends the number; no digits at all is 0); unset or empty
    # is the 10 s default, and anything not above 0 is "off".
    raw = os.environ.get("METALJAX_GC_TIMEOUT_MS")
    if not raw:
        return 10.0
    import re
    m = re.match(r"[ \t\n\v\f\r]*([+-]?[0-9]+)", raw)
    ms = int(m.group(1)) if m else 0
    return ms / 1000.0 if ms > 0 else 0.0


def _install_gc_hook(path: Path) -> bool:
    global _GC_HOOK, _GC_HOOK_WAIT_S
    try:
        lib = ctypes.CDLL(str(path))
        setter = lib.metaljax_native_set_gc_hook
    except (OSError, AttributeError):
        return False
    import atexit
    import gc
    import threading
    import time

    _GC_HOOK_WAIT_S = _gc_timeout_s()

    # Which thread's collection is running, how many FULL collections have
    # begun, and the number of the newest full one that has finished.
    # CPython runs one collection at a time, hands a second thread's
    # `gc.collect()` 0 at once without collecting (measured, 3.14.4), and
    # calls `gc.callbacks` only for a collection that runs, on the thread
    # running it.  One cheap call per collection.
    running = [None]
    full = [0, 0]      # [begun, newest finished]
    this = [0]         # the running collection's number, 0 unless full
    # A child forked while ANOTHER thread was inside a collection: that
    # thread does not exist in the child, so its collection never ends there
    # -- and CPython keeps it marked as running, refusing every `gc.collect()`
    # in the child for good (3.14.4: 0 at once, no callbacks; measured,
    # logs/jax0120/donfollow/p1/forkgc.log).  No round can be answered
    # there, so the hook answers each at once instead of waiting out a
    # collection that will never finish.
    orphaned = [False]

    def after_fork_in_child():
        if running[0] is not None and running[0] != threading.get_ident():
            orphaned[0] = True
            running[0] = None
            this[0] = 0
        # `full` stays: both counts are monotonic, a round compares against
        # the begun count it reads on entry, and the orphan's number is
        # simply one that never finishes.  A collection the FORKING thread
        # was running carries on in the child (it is this thread's), and
        # keeps its state.

    os.register_at_fork(after_in_child=after_fork_in_child)

    def track(phase, info):
        try:
            if phase == "start":
                running[0] = threading.get_ident()
                if info.get("generation") == 2:
                    full[0] += 1
                    this[0] = full[0]
                else:
                    this[0] = 0
            else:
                if this[0]:
                    full[1] = this[0]
                running[0] = None
        except BaseException:   # noqa: BLE001 - e.g. at interpreter exit
            pass

    gc.callbacks.append(track)

    def hook(who):
        # On the plugin's collector thread; `who` is the asking thread's
        # ident (pthread_self, which threading.get_ident() returns).  1 once
        # a full collection begun after this call has finished, 0 for a
        # return without one (runtime/program.h `GcHook`): the plugin
        # lowers a failed compile again only after a 1.
        global _GC_HOOK_CALLS, _GC_HOOK_WAITS
        try:
            if _GC_HOOK_WAIT_S <= 0 or orphaned[0]:
                return 0   # collection off, or impossible in this process
            if running[0] == who:
                return 0   # a finalizer of the asking thread's own collection
            begun = full[0]
            deadline = time.monotonic() + _GC_HOOK_WAIT_S
            waited = False
            while full[1] <= begun:
                # Done once a FULL collection begun after this round has
                # finished -- this thread's or another's.  One that was
                # already running may have taken its census before the asking
                # thread dropped what it needs freed, and an automatic one
                # (generation 1 on 3.14) reaches only part of the old
                # generation; either is waited out, then a full one is run.
                # Another thread collecting back to back therefore costs a
                # round at most the remainder of one collection and one more,
                # not the bound.
                if running[0] is None:
                    gc.collect()
                    if full[1] > begun or track not in gc.callbacks:
                        break   # ran (or no tracker to tell: one try only)
                    time.sleep(0.002)   # another one began in between
                elif running[0] == who:
                    return 0
                else:
                    if not waited:
                        waited = True
                        _GC_HOOK_WAITS += 1
                    time.sleep(0.002)
                if time.monotonic() >= deadline:
                    return 0
            _GC_HOOK_CALLS += 1
            return 1
        except BaseException:   # noqa: BLE001 - nothing may escape ctypes
            return 0

    _GC_HOOK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)(hook)
    setter.argtypes = [ctypes.c_void_p]
    setter.restype = None
    setter(ctypes.cast(_GC_HOOK, ctypes.c_void_p))
    # ...and gone before the interpreter is: a round after this asks for no
    # collection, and the GIL is no longer handed out to the collector thread.
    atexit.register(setter, None)
    return True


def _register_linalg_lowerings(callbacks=None, donation=True):
    """eigh/svd/eig have no generic StableHLO lowering — jax only
    registers per-platform rules, and those reject bf16/f16 outright
    (LAPACK routine tables). Emit our own custom_calls instead, with the
    primitive's declared result types; the plugin implements them on
    Accelerate's LAPACK (plugin-native/runtime/host_lapack.cc)."""
    try:
        from jax._src.interpreters import mlir
        from jax._src.lax import linalg as ll

        def emit(ctx, target, operands, config=""):
            out_types = [mlir.aval_to_ir_type(ctx.module_context, a)
                         for a in ctx.avals_out]
            kwargs = {}
            if any(not isinstance(d, int)
                   for a in ctx.avals_out for d in a.shape):
                # symbolic dims (jax.export shape polymorphism): declare
                # result shapes so the refine-polymorphic-shapes pass can
                # staticize our custom calls
                kwargs["result_shapes"] = [
                    mlir.eval_dynamic_shape_as_tensor(ctx, a.shape)
                    for a in ctx.avals_out]
            op = mlir.custom_call(
                target, result_types=out_types, operands=operands,
                backend_config=config, **kwargs)
            return op.results

        def eigh_rule(ctx, operand, *, lower, sort_eigenvalues,
                      subset_by_index, algorithm=None, **_):
            n = ctx.avals_in[0].shape[-1]
            if not (subset_by_index is None or subset_by_index == (0, n)):
                raise NotImplementedError("eigh subset_by_index on metal")
            return emit(ctx, "metaljax_eigh", [operand],
                        "L" if lower else "U")

        def svd_rule(ctx, operand, *, full_matrices, compute_uv, **_):
            return emit(ctx, "metaljax_svd", [operand])

        def eig_rule(ctx, operand, *, compute_left_eigenvectors,
                     compute_right_eigenvectors, **_):
            cfg = ("L" if compute_left_eigenvectors else "") + \
                  ("R" if compute_right_eigenvectors else "")
            return emit(ctx, "metaljax_eig", [operand], cfg)

        def schur_rule(ctx, operand, **_):
            return emit(ctx, "metaljax_schur", [operand])

        def hessenberg_rule(ctx, operand, **_):
            return emit(ctx, "metaljax_hessenberg", [operand])

        def tridiagonal_rule(ctx, operand, *, lower=True, **_):
            return emit(ctx, "metaljax_tridiagonal", [operand],
                        "L" if lower else "U")

        # LU: every shape but a static 1x1 (below) goes to the host getrf
        # (Accelerate LAPACK; the 'metaljax_lu' custom call ->
        # plugin-native/runtime/host_lapack.cc RunLu), static and
        # shape-polymorphic alike, batch dimensions looped on the host.
        # jax's generic (non-cpu/gpu/tpu) rule is a Python blocked
        # factorization that runs as a device loop -- ~5,800 dispatches per
        # call at n=100, 25-150x slower than XLA:CPU -- and its fori_loop
        # carry breaks under shard_map with a mesh-varying operand.  The
        # host result may round differently from XLA:CPU's (the way
        # jax-on-CUDA's cusolver does); Oleg's ruling (2026-11-11): that is
        # acceptable GPU behavior.  jax 0.12 refuses f16/bf16 (and integer)
        # lu at trace time on every backend, so only f32/c64 reach this
        # rule; the handler's f16/bf16 upcast serves old serialized
        # artifacts' metaljax_lu calls only.
        #
        # The exception: both matrix dims the static int 1 (any batch,
        # static or symbolic).  getrf of a scalar is the identity with pivot
        # 0, so lu = operand, pivots = permutation = 0 -- what RunLu's 1x1
        # shortcut returns, bitwise XLA:CPU's -- as plain device ops: no
        # host call, so the LU no longer makes its program impure (a 1x1
        # solve in a scan body paid a host round trip per step for it; grad
        # of a 1000-step scan measured 1.11-1.14x slower than BEFORE, main's
        # jax generic device-loop LU).  The zeros are COMPUTED from the
        # operand's bits (i ^ i, i - i: exact for every bit pattern), not
        # broadcast constants: a broadcast output reaches the plugin as an
        # MLX view over one element, which the executable materializes in a
        # second eval -- full_like_aval zeros cost a batched 1x1 lu ~0.35 ms
        # vs ~0.19 (1.07-1.18x BEFORE at batch 2..4096).  Two different ops,
        # so the two results are not one array the de-aliasing pass copies.
        # A symbolic matrix dim never takes this branch, and neither does an
        # f64 / c128 operand (x64 mode): its parts do not bitcast to int32,
        # and it keeps the host call so that the program declines at compile
        # with the f64 policy's own message, like every other f64 program.
        # notes/host-lu-2026-11.md has the routing rule and the cost map.
        def lu_1x1(a):
            import numpy as np
            from jax import lax
            r = lax.real(a) if np.issubdtype(a.dtype, np.complexfloating) else a
            i = lax.bitcast_convert_type(r, np.int32)   # pivots are int32
            i = lax.squeeze(i, (i.ndim - 1,))      # (..., 1, 1) -> (..., 1)
            return [a, lax.bitwise_xor(i, i), lax.sub(i, i)]

        def lu_rule(ctx, operand, **_):
            import numpy as np
            m, n = ctx.avals_in[0].shape[-2:]
            narrow = np.dtype(ctx.avals_in[0].dtype) in (
                np.dtype(np.float32), np.dtype(np.complex64))
            if (narrow and isinstance(m, int) and isinstance(n, int)
                    and m == n == 1):
                return mlir.lower_fun(lu_1x1, multiple_results=True)(
                    ctx, operand)
            return emit(ctx, "metaljax_lu", [operand])

        mlir.register_lowering(ll.lu_p, lu_rule, platform="metal")

        # lu's permutation step, which jax.scipy.linalg.lu_solve applies to
        # lu_factor's pivots: jax's generic rule (XLA:CPU's too) is a k-trip
        # fori_loop of gathers and scatters, a loop of dispatches on the
        # device (3.7-6.3 ms at n=100, 32-45 ms at n=1000).  The host sweep
        # (host_lapack.cc RunPivotsToPermutation) keeps the generic rule's
        # index semantics, out-of-range pivots included.
        def lu_pivots_rule(ctx, pivots, *, permutation_size, **_):
            # permutation_size reaches the host through the declared result
            # type (emit() takes it from ctx.avals_out), not as an argument.
            return emit(ctx, "metaljax_lu_pivots_to_permutation", [pivots])

        mlir.register_lowering(ll.lu_pivots_to_permutation_p, lu_pivots_rule,
                               platform="metal")

        def tri_solve_rule(ctx, a, b, *, left_side, lower, transpose_a,
                           conjugate_a, unit_diagonal,
                           perturb_singular=False, **_):
            cfg = (("L" if left_side else "R") + ("l" if lower else "u")
                   + ("t" if transpose_a else "n")
                   + ("c" if conjugate_a else "-")
                   + ("1" if unit_diagonal else "0")
                   + ("p" if perturb_singular else "-"))
            return emit(ctx, "metaljax_triangular_solve", [a, b], cfg)

        mlir.register_lowering(ll.triangular_solve_p, tri_solve_rule,
                               platform="metal")

        def tridiag_solve_rule(ctx, dl, d, du, b, *,
                               perturb_singular=False, **_):
            return emit(ctx, "metaljax_tridiagonal_solve", [dl, d, du, b],
                        "p" if perturb_singular else "-")

        mlir.register_lowering(ll.tridiagonal_solve_p, tridiag_solve_rule,
                               platform="metal")
        mlir.register_lowering(ll.schur_p, schur_rule, platform="metal")
        mlir.register_lowering(ll.hessenberg_p, hessenberg_rule,
                               platform="metal")
        mlir.register_lowering(ll.tridiagonal_p, tridiagonal_rule,
                               platform="metal")
        mlir.register_lowering(ll.eigh_p, eigh_rule, platform="metal")
        mlir.register_lowering(ll.svd_p, svd_rule, platform="metal")
        mlir.register_lowering(ll.eig_p, eig_rule, platform="metal")
        # erfc: jax 0.12.1's default rule (any platform but cpu) is the
        # exp2-based erfc_default_impl; CPU registers the same rule with
        # use_exp2=False.  Metal takes CPU's rule, so the two backends
        # evaluate one formula (parity is judged against CPU).  Guarded on
        # its own: the private names are 0.12.1's.
        try:
            import functools
            from jax._src.lax import special as lsp
            if "use_exp2" in lsp._erfc_lowering.__code__.co_varnames:
                mlir.register_lowering(
                    lsp.erfc_p,
                    functools.partial(lsp._erfc_lowering, use_exp2=False),
                    platform="metal")
        except Exception as e:  # noqa: BLE001 - jax's default rule stands
            logger.warning("metaljax: erfc lowering registration failed: %s",
                           e)
        if callbacks is not None:
            # `callbacks` is the plugin's registrar, installed by
            # _install_native_callbacks; None (no bridge in the dylib)
            # leaves the callback lowerings unregistered so jax refuses
            # debug.print at TRACE time with its own message.  Guarded on
            # its own: the callback wiring reaches deeper into jax's
            # internals than anything here, and a rename there must not
            # also cost donation and the export registrations below.
            try:
                _register_callback_lowerings(mlir, callbacks)
            except Exception as e:  # noqa: BLE001 - degrade to unsupported
                logger.warning(
                    "metaljax: callback lowering registration failed: %s", e)

        # Buffer donation: jax only sets up input-output aliasing for
        # platforms in this list. With metal added, donate_argnums marks
        # arguments in the lowered module (tf.aliasing_output /
        # jax.buffer_donor) and the plugin invalidates those buffers
        # after execute — the standard XLA contract. Reusing a donated
        # array afterwards raises, exactly as on cpu/cuda/tpu.
        if donation:
            mlir._platforms_with_donation.append("metal")

        # jax.export refuses to serialize custom calls without a
        # registered stability guarantee; ours are versioned with the
        # plugin itself, so they are as stable as the platform.
        from jax._src.export import _export
        _export._CUSTOM_CALL_TARGETS_GUARANTEED_STABLE |= {
            "metaljax_eigh", "metaljax_svd", "metaljax_eig",
            "metaljax_lu", "metaljax_schur", "metaljax_hessenberg",
            "metaljax_tridiagonal", "metaljax_triangular_solve",
            "metaljax_tridiagonal_solve", "metaljax_callback",
            "metaljax_lu_pivots_to_permutation",
        }
    except Exception as e:  # jax internals moved; degrade to unsupported
        logger.warning("metaljax: linalg lowering registration failed: %s", e)


def _register_callback_lowerings(mlir, register):
    """jax's host callbacks on metal, by jax's OWN lowering rules.

    Every one of them -- pure_callback, io_callback, debug.callback,
    debug.print, checkify's runtime errors, and any third-party primitive
    built the same way -- funnels into one function,
    `jax._src.callback.emit_python_callback`, which wraps the rule's callable
    in jax's result checks and emits XLA's FFI python-callback custom call.
    That function refuses every platform outside cpu/cuda/rocm/tpu/oneapi, so
    it is the one thing replaced here: for a metal module it emits a
    `metaljax_callback` custom call whose backend_config indexes this
    module's registry, and for any other platform it is jax's own.

    Everything above that line stays jax's: `pure_callback_impl` /
    `io_callback_impl` / `debug_callback_impl` hand the user CPU jax.Arrays,
    clear the dispatching thread's concrete and abstract mesh (new in jax
    0.12), run under `default_device(cpu)` and log a failing callback; the
    rules compute the op sharding, the ordered-effect tokens and the effect
    bookkeeping.  So a metal callback observes what a CPU one does, and
    tracks jax as it changes -- where the hand-written rules this replaced
    called the user's function directly with views of the plugin's buffers
    (which a callback that KEPT its argument read after they were freed).

    That includes jax's requirement of a CPU backend: with JAX_PLATFORMS=metal
    alone (cpu not listed) pure_callback, io_callback, debug.callback and
    debug.print -- whose impls place their operands on a CPU device -- raise
    jax's own "failed to find a local CPU device ... JAX_PLATFORMS" error,
    exactly as on any accelerator listed without cpu.  A callable that takes
    the bridge's numpy arrays as they are, such as checkify's runtime check,
    needs no CPU device and runs (as on a CUDA-only process).  There is
    deliberately no metal-only fallback (Oleg, 2026-11-02); 0.11.9 ran
    pure_callback/io_callback there on views of the plugin's buffers.
    """
    import numpy as np
    from jax._src import callback as jcb
    from jax._src import debugging
    from jax._src import dtypes as jdtypes

    jax_emit = getattr(jcb.emit_python_callback, "_metaljax_wrapped",
                       jcb.emit_python_callback)
    try:
        preplacer = _operand_preplacer()
    except Exception as e:  # noqa: BLE001 - jax moved it; the saving goes
        logger.warning("metaljax: callback operand pre-placement off: %s", e)
        preplacer = lambda callback: None  # noqa: E731

    def emit_python_callback(ctx, callback, token, operands, operand_avals,
                             result_avals, *, has_side_effect,
                             returns_token=True, partitioned=False,
                             sharding=None, **kwargs):
        platforms = tuple(ctx.module_context.platforms)
        if "metal" not in platforms:
            return jax_emit(ctx, callback, token, operands, operand_avals,
                            result_avals, has_side_effect=has_side_effect,
                            returns_token=returns_token,
                            partitioned=partitioned, sharding=sharding,
                            **kwargs)
        # jax's own refusals, in jax's words.
        if len(platforms) > 1:
            raise NotImplementedError(
                "multi-platform lowering for python_callback")
        if partitioned and result_avals:
            raise ValueError(
                "Partitioned callback not supported with return values.")
        result_avals = list(result_avals)
        place = preplacer(callback)

        # emit_python_callback's `_wrapped_callback`, check for check: the
        # same errors, raised by the same tests, in the same words.
        def checked(*args):
            out_vals = callback(*(place(args) if place else args))
            if len(out_vals) != len(result_avals):
                raise RuntimeError(
                    "Mismatched number of outputs from callback. "
                    "Expected: {}, Actual: {}".format(
                        len(result_avals), len(out_vals)))
            # Handle Python literals, and custom arrays, e.g., tf.Tensor.
            out_vals = tuple(jdtypes.canonicalize_value(np.asarray(a))
                             for a in out_vals)
            for i, (out_val, out_aval) in enumerate(
                    zip(out_vals, result_avals)):
                if out_val.shape != out_aval.shape:
                    raise RuntimeError(
                        f"Incorrect output shape for return value #{i}: "
                        f"Expected: {out_aval.shape}, "
                        f"Actual: {out_val.shape}")
                if out_val.dtype != out_aval.dtype:
                    raise RuntimeError(
                        f"Incorrect output dtype for return value #{i}: "
                        f"Expected: {out_aval.dtype}, "
                        f"Actual: {out_val.dtype}")
            return out_vals

        # The strong reference, where XLA:CPU keeps it: jax hands the module's
        # host callbacks to compile, and the executable holds them.  This is
        # also what makes jax treat the program as one with host callbacks
        # everywhere else -- the python dispatch path with runtime tokens, and
        # jax.export's refusal to serialize it -- as it does on CPU.
        ctx.module_context.add_host_callback(checked)
        if not has_side_effect and all(
                isinstance(d, int) for a in result_avals for d in a.shape) \
                and all(np.prod(a.shape) == 0 for a in result_avals):
            # A pure call whose every result is EMPTY is dead code to XLA
            # (its simplifier answers zero-element values with constants and
            # DCE drops the call): XLA:CPU never runs such a callback, so
            # neither does metal.
            return ([mlir.ir_constant(np.zeros(a.shape, a.dtype))
                     for a in result_avals], token, checked)
        index = register(checked)

        result_types = [mlir.aval_to_ir_type(ctx.module_context, a)
                        for a in result_avals]
        kw = {}
        if any(not isinstance(d, int) for a in result_avals
               for d in a.shape):
            # symbolic dims (jax.export shape polymorphism), as for the
            # linalg calls: declare result shapes for refinement
            kw["result_shapes"] = [
                mlir.eval_dynamic_shape_as_tensor(ctx, a.shape)
                for a in result_avals]
        op = mlir.custom_call(
            "metaljax_callback", result_types=result_types,
            operands=list(operands), backend_config=str(index),
            has_side_effect=has_side_effect, **kw)
        if sharding is not None:
            mlir.set_sharding(ctx.module_context, op, sharding)
        # The token is not threaded THROUGH the call: the plugin runs a
        # program's side-effecting custom calls in program order, which is
        # the ordering an ordered effect asks for, so the token that comes
        # out is the one that went in.
        return list(op.results), token, checked

    emit_python_callback._metaljax_wrapped = jax_emit
    jcb.emit_python_callback = emit_python_callback
    # The public re-export (jax.interpreters.mlir.emit_python_callback) is a
    # separate binding of the same function; third-party lowerings use it.
    try:
        import jax.interpreters.mlir as public_mlir
        public_mlir.emit_python_callback = emit_python_callback
    except Exception:  # noqa: BLE001 - jax moved it; the internal one stands
        pass

    # pure_callback_p / io_callback_p: jax registers its rules for EVERY
    # platform, and with emit_python_callback answering for metal they need
    # nothing more.  The debug primitives' rules are registered per platform
    # (cpu/gpu/tpu), so metal is added -- the same rules, not copies, which
    # is what keeps a parameter jax adds to debug_print from breaking metal
    # at trace time.
    mlir.register_lowering(debugging.debug_callback_p,
                           debugging.debug_callback_lowering,
                           platform="metal")
    mlir.register_lowering(debugging.debug_print_p,
                           debugging.debug_print_lowering_rule,
                           platform="metal")
    # checkify's `check` primitive, likewise registered for cpu and gpu only:
    # its rule raises jax's functionalization error for an unchecked `check`
    # under jit, lowers `debug_check` to nothing, and under
    # jax_xla_runtime_errors raises the failed check from a host callback.
    try:
        from jax._src import checkify
        mlir.register_lowering(checkify.check_p, checkify.check_lowering_rule,
                               platform="metal")
    except Exception as e:  # noqa: BLE001 - jax moved it; jit refuses checks
        logger.warning("metaljax: checkify lowering unavailable: %s", e)


def _operand_preplacer():
    """The lowering's operand hook: `preplacer(callback)` is None, or a
    function the metal wrapper passes a bridge call's operands through.

    jax's own lowering closures (pure_callback / io_callback /
    debug.callback's `_callback`) hand their operands straight to a callback
    impl, which device_puts them onto its CPU device -- ~10 us an operand, the
    bulk of a small callback's cost, for numpy input.  Placing the bridge's
    numpy copies there first with the C++ `batched_device_put` that jax's own
    device_put ends in (~1.6 us) leaves jax a same-device device_put
    (~5.6 us): the same committed CPU arrays over the same bytes (both alias
    the copy), ~2.5 us cheaper an operand.  Only those closures get it --
    found by code object, so a jax that renames them just loses the saving --
    and only dtypes jax would not canonicalize; any other callable (a
    third-party primitive's) keeps the numpy arrays XLA:CPU hands it, and any
    failure falls back to them for good.  Nothing on the CPU backend's own
    callback path is touched.  With no CPU backend there is nothing to place
    on: the operands go to jax's impl as they are, and it raises its own
    error.
    """
    import types

    import numpy as np
    from jax._src import callback as jcb
    from jax._src import core
    from jax._src import debugging
    from jax._src import dtypes as jdtypes
    from jax._src import sharding_impls
    from jax._src import xla_bridge as xb
    from jax._src.lib import xla_client as xc

    codes = set()
    for rule in (jcb.pure_callback_lowering, jcb.io_callback_lowering,
                 debugging.debug_callback_lowering):
        for c in getattr(getattr(rule, "__code__", None), "co_consts", ()):
            if isinstance(c, types.CodeType) and c.co_name == "_callback":
                codes.add(c)
    state = {}

    def place(args):
        if state.get("off"):
            return args
        try:
            out = []
            for a in args:
                if type(a) is np.ndarray and \
                        jdtypes.canonicalize_dtype(a.dtype) == a.dtype:
                    a = xc.batched_device_put(
                        core.ShapedArray(a.shape, a.dtype), state["sharding"],
                        [a], [state["cpu"]], True)
                out.append(a)
            return tuple(out)
        except Exception as e:  # noqa: BLE001 - jax's own device_put stands
            state["off"] = True
            logger.warning("metaljax: callback operand pre-placement off: %s",
                           e)
            return args

    def preplacer(callback):
        if getattr(callback, "__code__", None) not in codes:
            return None
        if "cpu" not in state:   # jax's own pick: local_devices("cpu")[0]
            try:
                state["cpu"] = xb.local_devices(backend="cpu")[0]
                state["sharding"] = sharding_impls.SingleDeviceSharding(
                    state["cpu"])
            except RuntimeError:
                state["cpu"] = None
        return place if state["cpu"] is not None else None

    return preplacer
