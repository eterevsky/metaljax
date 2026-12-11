"""PJRT executable serialization on metal (MetalExecutable::SerializeExecutable,
MetalClient::LoadSerializedExecutable; the blob format is
plugin-native/metal/metal_serialize.h).

What a blob is: the program the executable was compiled from (its StableHLO,
as MLIR bytecode), the compile options and a text of the boundary, behind a
checked header.  Loading one COMPILES the program again: nothing is cached and
no time is saved.  These tests pin that `jax.experimental.serialize_executable`
round-trips in one process and across processes with outputs bit-identical to
the original executable's; that every damaged, foreign or newer blob is
refused with a status of the documented kind (never a crash, never a
UnicodeDecodeError) and the process keeps working; that crafted bytes with a
valid CRC -- the CRC detects damage, it does not authenticate -- are refused
or load, never crash, and do not make a load allocate more than an ordinary
compile would; that a program holding a host callback is refused at
serialize and at load; and that jax's persistent compilation cache does not
start storing metal programs because the plugin can now serialize them.
"""

import os
import re
import struct
import subprocess
import sys
import tempfile
import textwrap

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.serialize_executable import (deserialize_and_load,
                                                    serialize)
from jax._src.lib import xla_client as xc

from helpers import metal_device

MAGIC = b"MJXEXEC\0"
HEADER = 48


def _compile(f, *args, lower_kw=None, **jit_kw):
    dev = metal_device()
    with jax.default_device(dev):
        traced = jax.jit(f, **jit_kw).trace(*args)
        lowered = traced.lower(**(lower_kw or {}))
        return lowered.compile()


def _reload(compiled):
    dev = metal_device()
    blob, in_tree, out_tree = serialize(compiled)
    return deserialize_and_load(blob, in_tree, out_tree, backend=dev.client,
                                execution_devices=[dev])


def _host(tree):
    return [np.asarray(x) for x in jax.tree.leaves(tree)]


def _bitwise_equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape, (x.dtype, y.dtype)
        assert x.tobytes() == y.tobytes(), (x, y)


def _raw(compiled):
    """The bytes jaxlib's client writes (IFRT's metadata, then ours)."""
    exe = compiled._executable.xla_executable
    raw = exe.client.serialize_executable(exe)
    at = raw.find(MAGIC)
    assert at >= 0 and raw.count(MAGIC) == 1
    return raw[:at], raw[at:]


def _raw_exe(exe):
    """Like _raw, for a loaded executable of the raw client."""
    raw = exe.client.serialize_executable(exe)
    at = raw.find(MAGIC)
    assert at >= 0 and raw.count(MAGIC) == 1
    return raw[:at], raw[at:]


def _load_raw(raw):
    dev = metal_device()
    return dev.client.deserialize_executable(
        raw, executable_devices=xc.DeviceList((dev,)))


def _crc32c(data: bytes) -> int:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        table.append(c)
    crc = 0xFFFFFFFF
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _parts(ours):
    """identity, options, module, signature of one of our blobs."""
    il = struct.unpack_from("<I", ours, 20)[0]
    ol, ml, sl = struct.unpack_from("<QQQ", ours, 24)
    p = HEADER
    out = []
    for n in (il, ol, ml, sl):
        out.append(ours[p:p + n])
        p += n
    return tuple(out)


def _build(identity, options, module, signature, crc=True):
    """A well-formed blob around the given parts, CRC recomputed (as anyone
    who can write a blob can)."""
    b = bytearray(MAGIC + struct.pack("<IIII", 1, 0, 0, len(identity))
                  + struct.pack("<QQQ", len(options), len(module),
                                len(signature))
                  + identity + options + module + signature)
    if crc:
        struct.pack_into("<I", b, 16, _crc32c(bytes(b[24:])))
    return bytes(b)


def _scan(x):
    def body(c, v):
        c = jnp.tanh(c * 0.9 + v)
        return c, c * 2
    return jax.lax.scan(body, x[0], x)


_ROUND_TRIP = [
    ("f32", lambda x, y: (x * 2 + y, jnp.sin(x).sum()),
     (np.arange(8, dtype=np.float32), np.linspace(-1, 1, 8, dtype=np.float32))),
    ("bf16", lambda x: (x * x - 1).astype(jnp.bfloat16) @ jnp.ones(
        (16, 4), jnp.bfloat16),
     (np.linspace(-2, 2, 64, dtype=np.float32).reshape(4, 16)
      .astype(ml_dtypes.bfloat16),)),
    ("f16", lambda x: jnp.exp(x) / jnp.sum(jnp.exp(x)),
     (np.linspace(-2, 2, 12, dtype=np.float16),)),
    ("i32_bool", lambda x: (x // 3, x % 2 == 0, jnp.cumsum(x)),
     (np.arange(-6, 10, dtype=np.int32),)),
    ("f8", lambda x: (x.astype(ml_dtypes.float8_e4m3fn) * 2).astype(
        jnp.float32),
     (np.linspace(-3, 3, 16, dtype=np.float32),)),
    ("c64", lambda x: jnp.fft.fft(x) * (1 + 2j),
     (np.linspace(0, 1, 8, dtype=np.float32).astype(np.complex64),)),
    ("scan", _scan, (np.linspace(-1, 1, 24, dtype=np.float32).reshape(6, 4),)),
    ("matmul_softmax", lambda w, x: jax.nn.softmax(x @ w, axis=-1),
     (np.linspace(-1, 1, 64 * 32, dtype=np.float32).reshape(64, 32),
      np.linspace(1, -1, 8 * 64, dtype=np.float32).reshape(8, 64))),
]


@pytest.mark.parametrize("name,f,args", _ROUND_TRIP,
                         ids=[c[0] for c in _ROUND_TRIP])
def test_round_trip_bitwise(name, f, args):
    """A reloaded executable gives the original executable's outputs bit for
    bit (it is the same program compiled again by the same plugin), and both
    match CPU."""
    compiled = _compile(f, *args)
    want = _host(compiled(*args))
    reloaded = _reload(compiled)
    got = _host(reloaded(*args))
    _bitwise_equal(want, got)
    # ...and the reloaded one again (its cached execution path).
    _bitwise_equal(want, _host(reloaded(*args)))
    with jax.default_device(jax.devices("cpu")[0]):
        ref = _host(jax.jit(f)(*args))
    for g, r in zip(got, ref):
        assert g.dtype == r.dtype and g.shape == r.shape
        if g.dtype.kind in "biu":
            np.testing.assert_array_equal(g, r)
        else:
            wide = np.complex128 if g.dtype.kind == "c" else np.float64
            tol = 2e-2 if g.dtype in (ml_dtypes.bfloat16, np.float16) else 2e-3
            np.testing.assert_allclose(g.astype(wide), r.astype(wide),
                                       rtol=tol, atol=tol)


def test_round_trip_donation():
    """Donated inputs survive the round trip: the module carries the
    donation, the reload rebuilds it, and the donated argument is consumed
    by the reloaded executable as by the original."""
    dev = metal_device()
    f = lambda x, y: (x + y, y * 2)
    x = np.arange(16, dtype=np.float32)
    y = np.ones(16, np.float32)
    compiled = _compile(f, x, y, donate_argnums=(0,))
    reloaded = _reload(compiled)
    a = jax.device_put(x, dev)
    b = jax.device_put(x, dev)
    want = _host(compiled(a, y))
    got = _host(reloaded(b, y))
    _bitwise_equal(want, got)
    assert a.is_deleted() and b.is_deleted()


@pytest.mark.parametrize("hoist", [True, False])
def test_round_trip_constants(hoist):
    """jax 0.12.1's const-args (hoisted constants, carried by jax's own
    pickle) and constants embedded in the module (carried in the bytecode)
    both survive."""
    from jax._src.interpreters import mlir
    const = np.arange(1024, dtype=np.float32) * 0.5 + 3
    f = lambda x: (const[:512] * x, jnp.sum(const) + x[0])
    x = np.linspace(0, 1, 512, dtype=np.float32)
    compiled = _compile(f, x, lower_kw=dict(
        _private_parameters=mlir.LoweringParameters(
            hoist_constants_as_args=hoist)))
    _bitwise_equal(_host(compiled(x)), _host(_reload(compiled)(x)))


def test_round_trip_pinned_host_output():
    """A result annotated for the host memory space comes back there."""
    dev = metal_device()
    mesh = jax.sharding.Mesh(np.array([dev]), ("x",))
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(),
                                    memory_kind="pinned_host")
    x = np.arange(8, dtype=np.float32)
    compiled = _compile(lambda v: v * 3, x, out_shardings=sh)
    reloaded = _reload(compiled)
    out = reloaded(x)
    assert out.sharding.memory_kind == "pinned_host"
    _bitwise_equal(_host(compiled(x)), _host(out))


def test_bytes_deterministic():
    """The same executable serializes to the same bytes, and so does its
    reload (whose kept bytecode the reload wrote again) -- nothing time- or
    process-dependent is in the blob."""
    x = np.arange(32, dtype=np.float32).reshape(4, 8)
    compiled = _compile(lambda v: jnp.tanh(v) @ v.T, x)
    _, ours1 = _raw(compiled)
    _, ours2 = _raw(compiled)
    assert ours1 == ours2
    _, again = _raw(_reload(compiled))
    assert again == ours1


def test_identity_names_this_build():
    _, ours = _raw(_compile(lambda v: v + 1, np.ones(3, np.float32)))
    assert ours[:8] == MAGIC
    assert int.from_bytes(ours[8:12], "little") == 1
    idlen = int.from_bytes(ours[20:24], "little")
    identity = ours[HEADER:HEADER + idlen].decode()
    assert identity.startswith("metaljax-native plugin=")
    assert "plugin=none" not in identity
    assert " stablehlo=" in identity and " pjrt-c-api=" in identity


_CHILD_SAVE = textwrap.dedent(r"""
    import sys, pickle
    import jax, jax.numpy as jnp, numpy as np
    from jax.experimental.serialize_executable import serialize
    dev = jax.devices("metal")[0]
    x = np.linspace(-1, 1, 96, dtype=np.float32).reshape(8, 12)
    with jax.default_device(dev):
        c = jax.jit(lambda v: (jnp.tanh(v) @ v.T, jnp.cumsum(v, axis=1))
                    ).lower(x).compile()
        out = c(x)
    blob, _, _ = serialize(c)
    with open(sys.argv[1], "wb") as fh:
        pickle.dump((blob, [np.asarray(o) for o in out]), fh)
""")

_CHILD_LOAD = textwrap.dedent(r"""
    import sys, pickle
    import jax, jax.numpy as jnp, numpy as np
    from jax.experimental.serialize_executable import deserialize_and_load
    dev = jax.devices("metal")[0]
    x = np.linspace(-1, 1, 96, dtype=np.float32).reshape(8, 12)
    if sys.argv[3] == "busy":
        # Other programs first, a host callback among them: the load must
        # not depend on what this process compiled before.
        with jax.default_device(dev):
            for k in range(4):
                np.asarray(jax.jit(lambda v, k=k: jnp.sin(v * k) @ v.T)(x))
            np.asarray(jax.jit(lambda v: jax.pure_callback(
                lambda a: np.asarray(a) + 1,
                jax.ShapeDtypeStruct(v.shape, v.dtype), v))(x))
    with open(sys.argv[1], "rb") as fh:
        blob, _ = pickle.load(fh)
    in_tree = jax.tree_util.tree_structure(((x,), {}))
    out_tree = jax.tree_util.tree_structure((x, x))
    r = deserialize_and_load(blob, in_tree, out_tree, backend=dev.client,
                             execution_devices=[dev])
    out = [np.asarray(o) for o in r(x)]
    with open(sys.argv[2], "wb") as fh:
        pickle.dump(out, fh)
""")


def _child(script, *argv, timeout=300):
    env = dict(os.environ)
    # A child never writes to (or reads from) a persistent cache a caller
    # may have configured.
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    r = subprocess.run([sys.executable, "-B", "-c", script, *argv], env=env,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:],
                               r.stderr[-3000:])
    return r.stdout


@pytest.mark.parametrize("busy", [False, True], ids=["fresh", "busy"])
def test_round_trip_across_processes(busy):
    """Serialized in one process, loaded and run in another -- a fresh one,
    and one that has already compiled and run other programs (and holds a
    host callback of its own): the outputs equal the saving process's bit
    for bit."""
    import pickle
    with tempfile.TemporaryDirectory() as d:
        saved = os.path.join(d, "exe.pkl")
        loaded = os.path.join(d, "out.pkl")
        _child(_CHILD_SAVE, saved)
        _child(_CHILD_LOAD, saved, loaded, "busy" if busy else "fresh")
        with open(saved, "rb") as fh:
            _, want = pickle.load(fh)
        with open(loaded, "rb") as fh:
            got = pickle.load(fh)
    _bitwise_equal(want, got)


def _refused(raw, code, pattern):
    """The load fails with jaxlib's runtime error carrying status `code`,
    whose message matches `pattern` and is printable ASCII (refusal texts
    escape whatever came out of the blob)."""
    with pytest.raises(jax.errors.JaxRuntimeError) as info:
        _load_raw(raw)
    text = str(info.value)
    assert text.startswith(code + ":"), text[:300]
    assert re.search(pattern, text), text[:300]
    assert all(c == "\n" or " " <= c <= "~" for c in text), text[:300]


def test_refusals_never_crash():
    """Every damaged, foreign or newer blob is a status of its documented
    kind (metal_serialize.h) -- and the process still compiles, loads and
    runs afterwards."""
    x = np.linspace(0, 1, 64, dtype=np.float32)
    compiled = _compile(lambda v: jnp.sqrt(v) + v[::-1], x)
    head, ours = _raw(compiled)
    n = len(ours)

    # Truncated at many lengths: inside the magic, the header, the identity,
    # the options, the module and the last byte.
    for cut in sorted({0, 1, 7, 8, 11, 12, 20, 47, 48, 60, 200, n // 3,
                       n // 2, n - 100, n - 1}):
        if cut >= n:
            continue
        if cut < 8:
            _refused(head + ours[:cut], "INVALID_ARGUMENT", "not a metaljax")
        else:
            _refused(head + ours[:cut], "DATA_LOSS", "truncated")
    # Trailing bytes.
    _refused(head + ours + b"\0\0", "DATA_LOSS", "trailing")
    # Flipped bytes: header fields and payload, every region.
    for at in [0, 5, 8, 12, 16, 20, 24, 33, 41, HEADER, HEADER + 10, n // 2,
               n - 1]:
        b = bytearray(ours)
        b[at] ^= 0x41
        if at < 8:
            want = ("INVALID_ARGUMENT", "not a metaljax")
        elif at < 12:
            want = ("FAILED_PRECONDITION", "format")
        elif at < 16:
            want = ("FAILED_PRECONDITION", "flags")
        elif 16 <= at < 20 or at >= HEADER:
            # The CRC field itself, or a payload byte: exactly the CRC.
            want = ("DATA_LOSS", r"corrupt \(CRC-32C mismatch\)$")
        else:
            want = ("DATA_LOSS", "truncated|trailing")   # a length field
        _refused(head + bytes(b), *want)
    # Wrong magic.
    _refused(head + b"XLAEXEC\0" + ours[8:], "INVALID_ARGUMENT",
             "not a metaljax")
    # Another (newer) format version.
    b = bytearray(ours)
    b[8:12] = (2).to_bytes(4, "little")
    _refused(head + bytes(b), "FAILED_PRECONDITION", "format 2")
    # Another build: a well-formed blob, CRC and all, from another identity.
    identity, options, module, signature = _parts(ours)
    other = b"metaljax-native plugin=00000000-0000-3000-0000-000000000000"
    _refused(head + _build(other, options, module, signature),
             "FAILED_PRECONDITION", "another build")
    # ...one with raw bytes in it: shown escaped, still a status.
    _refused(head + _build(b"metaljax\xff\xfe\x00\x1b[31m", options, module,
                           signature),
             "FAILED_PRECONDITION", r"another build \(metaljax\\xff")
    # An identity of 4097 bytes.
    _refused(head + _build(b"i" * 4097, options, module, signature),
             "DATA_LOSS", "an identity of 4097 bytes")
    # A declared length of 2^60.
    b = bytearray(ours)
    b[32:40] = (1 << 60).to_bytes(8, "little")
    _refused(head + bytes(b), "DATA_LOSS", "truncated")
    # ...and the process is fine.
    _bitwise_equal(_host(compiled(x)), _host(_reload(compiled)(x)))
    assert _load_raw(head + ours) is not None


def test_crafted_parts_are_refused():
    """Bytes with a valid CRC whose parts are not what a serialize writes:
    each refused by kind, and the message printable."""
    x = np.linspace(0, 1, 64, dtype=np.float32)
    compiled = _compile(lambda v: jnp.sqrt(v) + v[::-1], x)
    head, ours = _raw(compiled)
    identity, options, module, signature = _parts(ours)
    # Compile options over the cap (1 MiB): refused before the CRC is read.
    _refused(head + _build(identity, b"\0" * ((1 << 20) + 1), module,
                           signature, crc=False),
             "DATA_LOSS", "compile options of 1048577 bytes")
    # A text (not bytecode) module: MLIR's text parser recurses without bound.
    text = b"module {\n" + b'"builtin.module"() ({\n' * 4 + \
        b"}) : () -> ()\n" * 4 + b"}\n"
    _refused(head + _build(identity, options, text, signature),
             "DATA_LOSS", "not MLIR bytecode")
    # A signature that is not printable ASCII.
    _refused(head + _build(identity, options, module,
                           signature + b"\xff\xfe"),
             "DATA_LOSS", "signature is not printable")
    # A boundary shifted in the stored signature: the program compiles, and
    # the comparison refuses it.
    shifted = signature.replace(b"f32[64]", b"f32[65]", 1)
    assert shifted != signature
    _refused(head + _build(identity, options, module, shifted),
             "FAILED_PRECONDITION", "another boundary(.|\n)*f32\\[65\\]")
    # Options that do not parse.
    _refused(head + _build(identity, b"\xff\xff\xff", module, signature),
             "DATA_LOSS", "compile options do not parse")
    # A module that is bytecode by its magic and garbage after it.
    _refused(head + _build(identity, options, b"ML\xefR" + b"\xff" * 64,
                           signature),
             "DATA_LOSS", "does not parse")
    assert _load_raw(head + ours) is not None


def _varint(n):
    out = b""
    while True:
        b, n = n & 0x7F, n >> 7
        if n:
            out += bytes([b | 0x80])
        else:
            return out + bytes([b])


def _ld(tag, payload):
    """A length-delimited protobuf field."""
    return _varint((tag << 3) | 2) + _varint(len(payload)) + payload


def _shape(dims=(), etype=11, layout=None, tuple_shapes=(), extra=b""):
    """A ShapeProto: element_type (2), dimensions (3, packed), tuple_shapes
    (4), layout (5, its minor_to_major packed in field 1)."""
    b = _varint(2 << 3) + _varint(etype)
    if dims:
        b += _ld(3, b"".join(_varint(d) for d in dims))
    for el in tuple_shapes:
        b += _ld(4, el)
    if layout is not None:
        b += _ld(5, _ld(1, b"".join(_varint(d) for d in layout)) if layout
                 else b"")
    return b + extra


def _arg_layouts(*shapes):
    """CompileOptionsProto.argument_layouts (1), one field per shape."""
    return b"".join(_ld(1, sh) for sh in shapes)


def _result_layout(shape):
    """CompileOptionsProto.executable_build_options (3) .result_layout (2)."""
    return _ld(3, _ld(2, shape))


_F32_64 = _shape((64,), layout=(0,))      # the program's own f32[64]{0}


def _crafted_ctx():
    x = np.linspace(0, 1, 64, dtype=np.float32)
    head, ours = _raw(_compile(lambda v: v * 2, x))
    return head, _parts(ours)


_CHILD_CRAFTED_OPTIONS = textwrap.dedent(r"""
    import resource, sys
    import jax, numpy as np
    sys.path.insert(0, sys.argv[1])
    import test_serialize as t
    head, (identity, options, module, signature) = t._crafted_ctx()
    V, L = t._varint, t._ld
    case = sys.argv[2]
    CAP = 1 << 20
    BUDGET = 65536 + 2 * (256 + 32)     # f32[64] -> f32[64]
    if case.startswith("da"):
        # CompileOptionsProto.executable_build_options (3)
        # .device_assignment (9) = {replica_count: N, computation_count: 1,
        # one computation_devices}: XLA's DeviceAssignment::Deserialize
        # zero-fills N x 1 int64s before it validates anything (13 bytes
        # once asked for 1.6 GiB).
        n = int(case[2:])
        da = V(1 << 3) + V(n) + V(2 << 3) + V(1) + L(3, b"")
        crafted = options + L(3, L(9, da))
    elif case == "args_full":       # 1 MiB of empty argument layouts
        crafted = options + b"\x0a\x00" * ((CAP - len(options)) // 2)
    elif case == "result_full":     # a 1 MiB result tuple of empty shapes
        n = (CAP - len(options) - 16) // 2
        crafted = options + L(3, L(2, V(2 << 3) + V(13) + b"\x22\x00" * n))
    elif case == "args_budget":     # just under the budget: parsed, then
        crafted = options + b"\x0a\x00" * ((BUDGET - len(options)) // 2)
    elif case == "result_budget":   # one real argument layout, then a tuple
        head_part = options + t._arg_layouts(t._F32_64)
        n = (BUDGET - len(head_part) - 16) // 2
        crafted = head_part + L(3, L(2, V(2 << 3) + V(13) + b"\x22\x00" * n))
    assert len(crafted) <= CAP
    print("BYTES", len(crafted))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        t._load_raw(head + t._build(identity, crafted, module, signature))
        print("RESULT LOADED")
    except jax.errors.JaxRuntimeError as e:
        print("RESULT REFUSED", str(e).split("\n")[0][:300])
    print("GREW", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)
""")


def _crafted_child(case):
    out = _child(_CHILD_CRAFTED_OPTIONS, os.path.dirname(__file__), case)
    result = [l for l in out.splitlines() if l.startswith("RESULT")][0]
    grew = int([l for l in out.splitlines() if l.startswith("GREW")][0]
               .split()[1])
    return result, grew, out


@pytest.mark.parametrize("case,want", [
    ("da134217728", "ask for 1 replicas x 1 partitions and a device "
                    "assignment of 134217728 x 1; a serialize writes exactly "
                    "1 x 1 and no assignment"),
    ("da2", "device assignment of 2 x 1"),
    ("args_full", "compile options are 10485"),
    ("result_full", "compile options are 10485"),
    ("args_budget", r"give 3\d{4} argument layouts; the program has 1 "
                    "arguments"),
    ("result_budget", r"result layout of 3\d{4} elements; the program has "
                      "1 results"),
])
def test_crafted_options_bounded(case, want):
    """Crafted options -- the real stored options plus a payload, at whole-
    field boundaries -- refused before XLA's FromProto builds anything from
    them, with the process's peak RSS growing < 16 MiB (measured in a child
    of its own: 2.1 MB for the full 1 MiB regions -- the bytes themselves --
    and 3.9 MB, the worst, for a region just under the program's options
    budget, which protobuf parses):
      * a device assignment of 2^27 x 1 (XLA zero-fills it before validating)
        and of 2 x 1;
      * a full 1 MiB of empty argument layouts / of empty result-tuple
        elements: over the program's options budget, refused unparsed;
      * the same just under the budget: parsed, then refused by the layout
        count against @main."""
    result, grew, out = _crafted_child(case)
    assert result.startswith("RESULT REFUSED DATA_LOSS:"), out
    assert re.search(want, result), out
    if case.endswith("_full"):
        assert "a serialized executable holds at most 66112 for this " \
            "program (64 KiB plus 256 bytes per argument and result and " \
            "32 per dimension, 1 MiB at most: 1 arguments, 1 results)" \
            in result, out
    assert grew < 16 << 20, out


def test_crafted_one_by_one_assignment_loads():
    """A 1 x 1 device assignment is harmless: dropped unread, and the
    program loads."""
    result, grew, out = _crafted_child("da1")
    assert result == "RESULT LOADED", out


_LAYOUT_CASES = [
    # (name, stored options payload, status, message)
    ("zero_replicas", _ld(3, _varint(4 << 3) + _varint(0)), "DATA_LOSS",
     "ask for 0 replicas x 1 partitions; a serialize writes exactly 1 x 1"),
    ("three_args", _arg_layouts(_F32_64, _F32_64, _F32_64), "DATA_LOSS",
     "give 3 argument layouts; the program has 1 arguments"),
    ("tuple_arg", _arg_layouts(_shape(etype=13, tuple_shapes=[_F32_64])),
     "DATA_LOSS", r"argument 0 \(rank 1\) a tuple layout"),
    ("arg_dims", _arg_layouts(_shape((64, 1), layout=(1, 0))), "DATA_LOSS",
     r"argument 0 \(rank 1\) a layout of 2 dims"),
    ("arg_m2m", _arg_layouts(_shape((64,), layout=(0, 1, 2))), "DATA_LOSS",
     "a layout of 3 minor_to_major entries"),
    ("arg_tiles", _arg_layouts(_shape((64,), extra=_ld(5, _ld(1, b"\x00")
                                                       + _ld(6, b"")))),
     "DATA_LOSS", "a tiled, split or physical-shape layout"),
    ("result_tuple_count",
     _arg_layouts(_F32_64) + _result_layout(
         _shape(etype=13, tuple_shapes=[_F32_64] * 5)),
     "DATA_LOSS", "result layout of 5 elements; the program has 1 results"),
    ("result_nested",
     _arg_layouts(_F32_64) + _result_layout(
         _shape(etype=13, tuple_shapes=[_shape(etype=13)])),
     "DATA_LOSS", r"result 0 \(rank 1\) a tuple layout"),
    # Structurally fine, refused by the compile: the shape is not the
    # program's (ApplyCompileOptionLayouts).
    ("arg_wrong_shape", _arg_layouts(_shape((65,), layout=(0,))),
     "INVALID_ARGUMENT", r"give argument 0 the shape f32\[65\]"),
    # Structurally fine, refused by XLA's FromProto (with its RET_CHECK's
    # stack trace on stderr): no such element type.
    ("arg_bad_type", _arg_layouts(_shape((64,), etype=999, layout=(0,))),
     "INTERNAL", "Malformed shape proto"),
]


@pytest.mark.parametrize("name,payload,code,pattern", _LAYOUT_CASES,
                         ids=[c[0] for c in _LAYOUT_CASES])
def test_stored_layouts_checked_against_program(name, payload, code,
                                                 pattern):
    """Stored layouts are checked structurally against @main before anything
    is built from them, each refusal naming the counts; layouts that pass
    the structure reach XLA's FromProto or the compile, and are refused
    there with a status."""
    head, (identity, options, module, signature) = _crafted_ctx()
    _refused(head + _build(identity, options + payload, module, signature),
             code, pattern)


def test_result_layout_without_argument_layouts_dropped():
    """A result layout with no argument layouts is ignored by the compile
    (XLA:CPU's rule), so it is dropped at save and at load: a blob that
    carries one loads, and serialize(load(blob)) equals serialize of the
    original -- byte for byte."""
    dev = metal_device()
    x = np.arange(64, dtype=np.float32)
    text = jax.jit(lambda v: v * 2).lower(x).as_text(debug_info=False)
    opts = xc.CompileOptions()
    opts.executable_build_options.result_layout = xc.Shape.array_shape(
        np.dtype(np.float32), (64,), (0,))
    exe = dev.client.compile_and_load(text, xc.DeviceList((dev,)), opts)
    raw = exe.client.serialize_executable(exe)
    at = raw.find(MAGIC)
    head, ours = raw[:at], raw[at:]
    identity, options, module, signature = _parts(ours)
    plain = dev.client.compile_and_load(text, xc.DeviceList((dev,)),
                                        xc.CompileOptions())
    _, plain_ours = _raw_exe(plain)
    assert _parts(plain_ours)[1] == options    # dropped at save
    # A crafted blob that does carry it: loads, and re-serializes without it.
    carried = _build(identity, options + _result_layout(_F32_64), module,
                     signature)
    loaded = _load_raw(head + carried)
    _, again = _raw_exe(loaded)
    assert again == ours
    _, again2 = _raw_exe(_load_raw(head + ours))
    assert again2 == ours


# An ordered effect: jax threads a token through @main (argument 0 and
# result 0 are !stablehlo.token), registered once, on first use.
_ORDERED = []


def _ordered_effect_fn():
    if not _ORDERED:
        from jax._src import core, effects
        from jax._src.interpreters import mlir

        class _MjOrdered(effects.Effect):
            def __str__(self):
                return "MjOrdered"

        for registry in (effects.ordered_effects, effects.lowerable_effects,
                         effects.control_flow_allowed_effects):
            registry.add_type(_MjOrdered)
        eff = _MjOrdered()
        prim = core.Primitive("mj_serialize_ordered")
        prim.def_effectful_abstract_eval(lambda x: (x, {eff}))

        def lower(ctx, x):
            ctx.set_tokens_out(ctx.tokens_in)
            return [x]
        mlir.register_lowering(prim, lower)
        _ORDERED.append(lambda x: (prim.bind(x) * 2, x + 1))
    return _ORDERED[0]


_TOKEN_MODULE = """
module @m attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%t: !stablehlo.token, %x: tensor<2x3xf32>) -> (!stablehlo.token, tensor<2x3xf32>) {
    %y = stablehlo.add %x, %x : tensor<2x3xf32>
    return %t, %y : !stablehlo.token, tensor<2x3xf32>
  }
}"""


def _saved_and_loaded(exe):
    """Save `exe` (a raw-client executable); None when the save refuses.
    Otherwise the load MUST accept the blob (a save never writes what a load
    refuses) and its re-serialization equals the blob byte for byte."""
    try:
        head, ours = _raw_exe(exe)
    except jax.errors.JaxRuntimeError as e:
        return None, str(e)
    loaded = _load_raw(head + ours)
    _, again = _raw_exe(loaded)
    assert again == ours
    return loaded, ours


# What the token program's @main stores at most: 64 KiB plus 256 per value
# plus 32 per dim, a token counting as rank 0 -- args [token, f32[4]],
# results [token, f32[4], f32[4]].
_TOKEN_BUDGET = 65536 + 5 * 256 + 32 * 3


@pytest.mark.parametrize("over", [False, True], ids=["fits", "over"])
def test_token_program_budget_same_at_save_and_load(over):
    """The save judges its blob with the load's own code: a token counts as
    rank 0 on both sides (it once counted as rank 1 at save -- 32 bytes more
    per token -- so an ordered-effect program with ~66 KB of
    `compiler_options` saved a blob its own load refused).  Just under the
    program's budget it saves and loads; 23 bytes over, the SAVE refuses,
    naming the limit (the budget is fixed by the program, and the caller's
    option overrides do not fit in it)."""
    dev = metal_device()
    x = np.arange(4, dtype=np.float32)
    size = _TOKEN_BUDGET - 58 + 20 if over else _TOKEN_BUDGET - 58 - 40
    with jax.default_device(dev):
        comp = jax.jit(_ordered_effect_fn()).lower(x).compile(
            compiler_options={"xla_dump_hlo_pass_re": "a" * size})
    loaded, ours = _saved_and_loaded(comp._executable.xla_executable)
    if not over:
        assert loaded is not None, ours
        assert len(_parts(ours)[1]) <= _TOKEN_BUDGET
        return
    assert loaded is None
    assert ours.startswith(
        "FAILED_PRECONDITION: metaljax: this executable cannot be "
        "serialized: its compile options are "), ours
    assert (f"bytes; a serialized executable holds at most {_TOKEN_BUDGET} "
            "for this program (64 KiB plus 256 bytes per argument and "
            "result and 32 per dimension, 1 MiB at most: 2 arguments, "
            "3 results)") in ours, ours


def test_token_with_array_layout_round_trips():
    """A raw compile may give a token argument (and result) an array layout:
    the compile ignores a token's layout.  The save writes the token shape
    there, so the load accepts it, re-serializes the same bytes, and the
    loaded executable's layouts are the original's."""
    dev = metal_device()
    f32 = np.dtype(np.float32)
    opts = xc.CompileOptions()
    opts.argument_layouts = [xc.Shape.array_shape(f32, (2,), (0,)),
                             xc.Shape.array_shape(f32, (2, 3), (0, 1))]
    opts.executable_build_options.result_layout = xc.Shape.tuple_shape(
        [xc.Shape.array_shape(f32, (7,), (0,)),
         xc.Shape.array_shape(f32, (2, 3), (0, 1))])
    exe = dev.client.compile_and_load(_TOKEN_MODULE, xc.DeviceList((dev,)),
                                      opts)
    loaded, ours = _saved_and_loaded(exe)
    assert loaded is not None, ours
    token = xc.Shape.token_shape()
    stored = xc.CompileOptions.ParseFromString(_parts(ours)[1])
    assert stored.argument_layouts[0] == token
    assert stored.argument_layouts[1] == opts.argument_layouts[1]
    for get in ("get_parameter_layouts", "get_output_layouts"):
        want = getattr(exe, get)()
        got = getattr(loaded, get)()
        assert got == want
        assert [str(l._xla_layout()) for l in got] == \
            [str(l._xla_layout()) for l in want]
    assert [str(l._xla_layout()) for l in loaded.get_output_layouts()] == \
        ["{}", "{0,1}"]     # the given result layout, the token's ignored


@pytest.mark.parametrize("size,refused", [(60000, False), (70000, True)])
def test_compile_options_over_the_budget(size, refused):
    """The caller's `compiler_options` are stored (the load validates and
    applies them as the compile did), within the program's budget: 64 KiB
    plus 256 bytes per argument and result and 32 per dimension, 1 MiB at
    most.  For this one-argument program a 60,000-byte value fits (the
    control) and a 70,000-byte one compiles and runs, but its executable
    cannot be serialized, and the refusal says why and names the limit."""
    dev = metal_device()
    x = np.arange(4, dtype=np.float32)
    with jax.default_device(dev):
        comp = jax.jit(lambda v: v * 2).lower(x).compile(
            compiler_options={"xla_dump_hlo_pass_re": "a" * size})
        np.testing.assert_array_equal(np.asarray(comp(x)), x * 2)
    loaded, ours = _saved_and_loaded(comp._executable.xla_executable)
    if not refused:
        assert loaded is not None, ours
        return
    budget = 65536 + 2 * 256 + 32 * 2
    assert loaded is None
    assert ours == (
        "FAILED_PRECONDITION: metaljax: this executable cannot be "
        "serialized: its compile options are 70061 bytes; a serialized "
        f"executable holds at most {budget} for this program (64 KiB plus "
        "256 bytes per argument and result and 32 per dimension, 1 MiB at "
        "most: 1 arguments, 1 results)"), ours


def test_every_saved_blob_loads():
    """The invariant, over every program kind this file round-trips: a save
    either refuses or writes a blob that the load accepts, re-serializing to
    the same bytes.  The save runs the load's own acceptance (MainRanks,
    HonouredOptions, FromProto, DecodeExecutable) on what it writes, so no
    parallel copy of the rules can drift."""
    from jax._src.interpreters import mlir
    dev = metal_device()
    exes = []
    for name, f, args in _ROUND_TRIP:
        exes.append((name, _compile(f, *args)))
    x16 = np.arange(16, dtype=np.float32)
    exes.append(("donation", _compile(lambda a, b: (a + b, b * 2), x16, x16,
                                      donate_argnums=(0,))))
    for hoist in (True, False):
        const = np.arange(64, dtype=np.float32)
        exes.append((f"constants_{hoist}", _compile(
            lambda v: const * v, const, lower_kw=dict(
                _private_parameters=mlir.LoweringParameters(
                    hoist_constants_as_args=hoist)))))
    mesh = jax.sharding.Mesh(np.array([dev]), ("x",))
    exes.append(("pinned_host", _compile(
        lambda v: v * 3, x16, out_shardings=jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(), memory_kind="pinned_host"))))
    exes.append(("ordered_effect", _compile(_ordered_effect_fn(),
                                            np.arange(4, dtype=np.float32))))
    exes = [(n, c._executable.xla_executable) for n, c in exes]
    f32 = np.dtype(np.float32)
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    text = jax.jit(lambda v: (v.T * 2, v + 1)).lower(x).as_text(
        debug_info=False)
    permuted = xc.CompileOptions()
    permuted.argument_layouts = [xc.Shape.array_shape(f32, (3, 4), (0, 1))]
    permuted.executable_build_options.result_layout = xc.Shape.tuple_shape(
        [xc.Shape.array_shape(f32, (4, 3), (0, 1)),
         xc.Shape.array_shape(f32, (3, 4), (1, 0))])
    exes.append(("raw_permuted", dev.client.compile_and_load(
        text, xc.DeviceList((dev,)), permuted)))
    for given in (None, (2,)):
        opts = xc.CompileOptions()
        if given is not None:
            opts.argument_layouts = [
                xc.Shape.array_shape(f32, given, (0,)),
                xc.Shape.array_shape(f32, (2, 3), (1, 0))]
        exes.append((f"raw_token_{given}", dev.client.compile_and_load(
            _TOKEN_MODULE, xc.DeviceList((dev,)), opts)))
    saved = []
    for name, exe in exes:
        loaded, ours = _saved_and_loaded(exe)
        assert loaded is not None, (name, ours)     # all of these fit
        saved.append(name)
    assert len(saved) == len(exes) == 16


_CHILD_CALLBACK_CRAFT = textwrap.dedent(r"""
    import pickle, sys
    import jax, jax.numpy as jnp, numpy as np
    sys.path.insert(0, sys.argv[1])
    import test_serialize as t
    dev = jax.devices("metal")[0]
    x = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    def secret(a):
        print("SECRET RAN", flush=True)
        return np.asarray(a) * 0 + 42
    g = jax.jit(lambda v: jax.pure_callback(
        secret, jax.ShapeDtypeStruct((8, 8), jnp.float32), v))
    with jax.default_device(dev):
        g(x)
        lowered = g.lower(x)
        head, ours = t._raw(jax.jit(lambda v: v * 2).lower(x).compile())
    text = lowered.as_text()
    assert "metaljax_callback" in text, text
    # The callback program as MLIR bytecode, framed with a valid CRC and this
    # build's identity: what a serialize would never write.
    import io
    buf = io.BytesIO()
    lowered.compiler_ir("stablehlo").operation.write_bytecode(buf)
    identity, options, module, signature = t._parts(ours)
    blob = head + t._build(identity, options, buf.getvalue(), signature)
    try:
        t._load_raw(blob)
        print("LOADED-A")
    except jax.errors.JaxRuntimeError as e:
        print("REFUSED-A", str(e).split("\n")[0][:300])
    with open(sys.argv[2], "wb") as fh:
        pickle.dump(blob, fh)
""")

_CHILD_CALLBACK_LOAD = textwrap.dedent(r"""
    import pickle, sys
    import jax, jax.numpy as jnp, numpy as np
    sys.path.insert(0, sys.argv[1])
    import test_serialize as t
    dev = jax.devices("metal")[0]
    x = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    def unrelated(a):
        print("UNRELATED RAN", flush=True)
        return np.asarray(a)
    with jax.default_device(dev):
        jax.jit(lambda v: jax.pure_callback(
            unrelated, jax.ShapeDtypeStruct((8, 8), jnp.float32), v))(x)
    with open(sys.argv[2], "rb") as fh:
        blob = pickle.load(fh)
    try:
        t._load_raw(blob)
        print("LOADED-B")
    except jax.errors.JaxRuntimeError as e:
        print("REFUSED-B", str(e).split("\n")[0][:300])
""")


def test_host_callback_is_refused_at_load():
    """Crafted bytes (valid CRC, this build's identity) holding a program
    that calls a host callback are refused at load, in the process that
    crafted them and in another one that registered a callable of its own
    under the same registry index -- before anything compiles or runs."""
    here = os.path.dirname(__file__)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "blob.pkl")
        a = _child(_CHILD_CALLBACK_CRAFT, here, path)
        b = _child(_CHILD_CALLBACK_LOAD, here, path)
    for out, tag in ((a, "A"), (b, "B")):
        line = [l for l in out.splitlines() if l.startswith(("REFUSED-",
                                                              "LOADED-"))]
        assert line and line[0].startswith(
            f"REFUSED-{tag} FAILED_PRECONDITION:"), out
        assert "host callback" in line[0] and "metaljax_callback" in line[0]
    assert b.count("UNRELATED RAN") == 1, b   # its own call only
    assert "SECRET RAN" not in b


_CHILD_FUZZ = textwrap.dedent(r"""
    import random, signal, struct, sys, time
    import jax, jax.numpy as jnp, numpy as np
    from jax._src.lib import xla_client as xc
    sys.path.insert(0, sys.argv[1])
    import test_serialize as t
    regions = sys.argv[2].split(",")
    first, last, dump = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    dev = jax.devices("metal")[0]
    # The program as text without locations, compiled through the raw
    # client: its kept bytecode does not depend on where this script or the
    # test file sit, so mutation i is the same input every run.
    x = np.linspace(-1, 1, 24, dtype=np.float32).reshape(6, 4)
    text = jax.jit(t._scan).lower(x).as_text(debug_info=False)
    exe = dev.client.compile_and_load(text, xc.DeviceList((dev,)),
                                      xc.CompileOptions())
    head, ours = t._raw_exe(exe)
    parts = list(t._parts(ours))
    names = ["identity", "options", "module", "signature"]

    def mutate(rng, m):
        kind = rng.choice(["flip", "flip3", "byte", "trunc", "dup", "zero"])
        if not m:
            return m + bytes([rng.randrange(256)]), "grow"
        if kind == "flip":
            p = rng.randrange(len(m)); m[p] ^= 1 << rng.randrange(8)
        elif kind == "flip3":
            for _ in range(3):
                p = rng.randrange(len(m)); m[p] ^= rng.randrange(1, 256)
        elif kind == "byte":
            p = rng.randrange(len(m)); m[p] = rng.choice([0, 0xFF, 0x7F, 0x80])
        elif kind == "trunc":
            m = m[:rng.randrange(0, len(m))]
        elif kind == "dup":
            p = rng.randrange(len(m)); q = rng.randrange(p, min(len(m), p + 64))
            m[q:q] = m[p:q]
        else:
            p = rng.randrange(len(m)); m[p:p + rng.randrange(1, 32)] = b""
        return m, kind

    counts = {}
    slowest = 0.0
    for i in range(first, last):
        rng = random.Random(20261211 + i)   # mutation i alone reproduces
        region = rng.choice(regions)
        if region == "header":
            # Any of the 48 header bytes; the CRC is recomputed unless the
            # mutation touched the CRC field itself.
            blob = bytearray(t._build(*parts))
            at = rng.randrange(t.HEADER)
            blob[at] = rng.choice([blob[at] ^ (1 << rng.randrange(8)), 0,
                                   0xFF, rng.randrange(256)])
            kind = "byte@%d" % at
            if not 16 <= at < 20:
                struct.pack_into("<I", blob, 16, t._crc32c(bytes(blob[24:])))
            blob = bytes(blob)
        else:
            k = names.index(region)
            mutated, kind = mutate(rng, bytearray(parts[k]))
            new = list(parts); new[k] = bytes(mutated)
            blob = t._build(*new)
        # What the parent needs should this load kill the process: which
        # mutation, and the module it fed the bytecode reader.
        with open(dump, "wb") as fh:
            fh.write(t._parts(blob)[2] if len(blob) >= t.HEADER else b"")
        print("TRY", i, region, kind, flush=True)
        signal.alarm(60)   # a load that hangs dies by SIGALRM
        t0 = time.perf_counter()
        try:
            t._load_raw(head + blob)   # never executed
            outcome = "loaded"
        except jax.errors.JaxRuntimeError as e:
            outcome = str(e).split(":")[0]
            text = str(e)
            if not all(c == "\n" or " " <= c <= "~" for c in text):
                print("UNPRINTABLE", i, region, kind, repr(text[:200]))
        except Exception as e:   # anything else is a finding
            print("UNEXPECTED", i, region, kind, type(e).__name__,
                  repr(str(e)[:200]))
            outcome = "unexpected"
        signal.alarm(0)
        slowest = max(slowest, time.perf_counter() - t0)
        counts[outcome] = counts.get(outcome, 0) + 1
    # A death past this line is not any mutation's.
    print("LOOP-END", flush=True)
    print("COUNTS", sorted(counts.items()))
    print("SLOWEST", slowest)
    # ...and the process still compiles and runs.
    print("ALIVE", float(np.asarray(jax.jit(lambda v: v * 2)(np.float32(3)))))
""")


def _fuzz_child(regions, first, last, dump, timeout=300):
    env = dict(os.environ)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    return subprocess.run(
        [sys.executable, "-B", "-c", _CHILD_FUZZ, os.path.dirname(__file__),
         regions, str(first), str(last), dump],
        env=env, capture_output=True, text=True, timeout=timeout)


def _fuzz_verdict(out):
    assert "UNEXPECTED" not in out and "UNPRINTABLE" not in out, out
    assert "ALIVE 6.0" in out, out
    slowest = float([l for l in out.splitlines()
                     if l.startswith("SLOWEST")][0].split()[1])
    assert slowest < 10, out
    return out


def test_mutation_fuzz_parsed_regions():
    """1,000 mutations (seeds 20261211 + i) of the regions this plugin's own
    code parses -- the 48-byte header, the identity, the compile options and
    the signature -- each loaded in one child: the CRC is recomputed unless
    the mutation is of the CRC field itself (anyone who can write a blob can
    recompute it).  Every load returns a status or loads (nothing loaded from
    a mutated blob is executed); zero signal deaths, the child exits 0, no
    load reaches the 60 s alarm, every message is printable.  The module
    region -- MLIR's bytecode reader, not ours -- is the opt-in test below."""
    with tempfile.TemporaryDirectory() as d:
        r = _fuzz_child("header,identity,options,signature", 0, 1000,
                        os.path.join(d, "module.bc"))
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:],
                               r.stderr[-3000:])
    out = _fuzz_verdict(r.stdout)
    counts = [l for l in out.splitlines() if l.startswith("COUNTS")][0]
    assert "loaded" in counts, counts   # some mutations are benign


# The same bytes through jaxlib's own MLIR (the reader an ordinary
# `compile_and_load(bytes)` runs before the plugin sees anything).
_CHILD_JAXLIB_PARSE = textwrap.dedent(r"""
    import signal, sys
    from jax._src.interpreters import mlir
    from jax._src.lib.mlir import ir
    with open(sys.argv[1], "rb") as fh:
        data = fh.read()
    signal.alarm(10)
    with mlir.make_ir_context():
        try:
            ir.Module.parse(data)
            print("PARSED")
        except Exception as e:
            print("ERROR", type(e).__name__)
""")


@pytest.mark.skipif(
    os.environ.get("METALJAX_TEST_FUZZ_MODULE") != "1",
    reason="the module-region fuzz feeds MLIR's bytecode reader (upstream, "
           "not robust against crafted bytes: its deaths are expected and "
           "write crash reports); set METALJAX_TEST_FUZZ_MODULE=1 to run it")
def test_mutation_fuzz_module_region():
    """1,000 CRC-recomputed mutations of the MODULE region, opt-in
    (METALJAX_TEST_FUZZ_MODULE=1).  MLIR's bytecode reader is not robust
    against crafted bytes: on the round-3 build this met segfaults
    (mutations 217, 222, 617) and an endless loop (411).  A child that dies by a
    signal is accepted only when jaxlib's own MLIR dies or hangs on the same
    module bytes -- an ordinary `compile_and_load` of them would fail the same
    way before the plugin is reached -- and the fuzz resumes past it; the
    death list is printed as information.  Each death writes a macOS crash
    report (~/Library/Logs/DiagnosticReports), and the list moves with the
    build (the module bytes are the bytecode this build writes).  A death
    after the loop ended is no mutation's and fails the test."""
    total, upstream, start = 1000, [], 0
    with tempfile.TemporaryDirectory() as d:
        dump = os.path.join(d, "module.bc")
        while True:
            r = _fuzz_child("module", start, total, dump, timeout=600)
            if r.returncode == 0:
                break
            assert "LOOP-END" not in r.stdout, (
                "died after the loop ended", r.returncode, r.stderr[-3000:])
            tries = [l for l in r.stdout.splitlines() if l.startswith("TRY")]
            assert r.returncode < 0 and tries, (r.returncode, r.stdout[-2000:],
                                                r.stderr[-3000:])
            died_at = int(tries[-1].split()[1])
            env = dict(os.environ, JAX_PLATFORMS="cpu")
            env.pop("JAX_COMPILATION_CACHE_DIR", None)
            q = subprocess.run([sys.executable, "-B", "-c",
                                _CHILD_JAXLIB_PARSE, dump],
                               env=env, capture_output=True, text=True,
                               timeout=60)
            assert q.returncode < 0, (
                f"mutation {died_at} killed the load by signal "
                f"{-r.returncode}, but jaxlib's MLIR reads the same bytes "
                f"({q.stdout.strip()}): the plugin's own bug",
                r.stderr[-3000:])
            upstream.append((died_at, -r.returncode, -q.returncode))
            start = died_at + 1
            assert len(upstream) <= 20, upstream
    _fuzz_verdict(r.stdout)
    print("upstream MLIR bytecode-reader deaths (mutation, signal here, "
          "signal in jaxlib):", upstream)


def test_boundary_mismatch_is_refused():
    """Compile options that override the stored ones (PJRT's contract) and
    move the boundary -- a column-major argument layout -- are refused at
    load by the boundary check, rather than handing jax metadata (IFRT keeps
    the saver's) that no longer describes the executable."""
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    compiled = _compile(lambda v: v * 2, x)
    head, ours = _raw(compiled)
    opts = xc.CompileOptions()
    opts.argument_layouts = [
        xc.Shape.array_shape(np.dtype(np.float32), (2, 3), (0, 1))]
    dev = metal_device()
    with pytest.raises(jax.errors.JaxRuntimeError,
                       match="^FAILED_PRECONDITION: .*another boundary"):
        dev.client.deserialize_executable(
            head + ours, executable_devices=xc.DeviceList((dev,)),
            compile_options=opts)


@pytest.mark.parametrize("kind", ["debug_print", "pure_callback"])
def test_host_callback_is_refused(kind):
    """A program with a host callback is refused at serialize, by name: its
    callback is an index into this process's registry, which a load in
    another process could resolve to an unrelated live function.  The
    executable itself keeps working."""
    x = np.arange(4, dtype=np.float32)
    if kind == "debug_print":
        def f(v):
            jax.debug.print("v={v}", v=v)
            return v + 1
    else:
        def f(v):
            return jax.pure_callback(lambda a: np.asarray(a) * 2,
                                     jax.ShapeDtypeStruct(v.shape, v.dtype),
                                     v)
    compiled = _compile(f, x)
    with pytest.raises(jax.errors.JaxRuntimeError,
                       match="^FAILED_PRECONDITION: .*host callback"):
        serialize(compiled)
    np.testing.assert_array_equal(
        _host(compiled(x))[0], x + 1 if kind == "debug_print" else x * 2)


_CHILD_LARGE = textwrap.dedent(r"""
    import resource, sys, time
    import jax, numpy as np
    from jax._src.interpreters import mlir
    from jax.experimental.serialize_executable import (deserialize_and_load,
                                                        serialize)
    sys.path.insert(0, sys.argv[1])
    import test_serialize as t
    const = np.linspace(-1, 1, 1 << 20, dtype=np.float32)
    f = lambda x: (const.reshape(1024, 1024) @ x, x * 2)
    x = np.linspace(0, 1, 1024, dtype=np.float32)
    compiled = t._compile(f, x, lower_kw=dict(
        _private_parameters=mlir.LoweringParameters(
            hoist_constants_as_args=False)))
    want = t._host(compiled(x))
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    blob, in_tree, out_tree = serialize(compiled)
    dev = jax.devices("metal")[0]
    reloaded = deserialize_and_load(blob, in_tree, out_tree,
                                    backend=dev.client,
                                    execution_devices=[dev])
    got = t._host(reloaded(x))
    dt = time.perf_counter() - t0
    grew = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0  # bytes
    t._bitwise_equal(want, got)
    print("RESULT", len(blob), dt, grew)
""")


def test_large_program_bounded():
    """A program of a few MB (an embedded 4 MiB constant) serializes and
    loads in bounded time and memory, measured in a child of its own: the
    blob is about the program's size, and the load is one compile."""
    out = _child(_CHILD_LARGE, os.path.dirname(__file__))
    line = [l for l in out.splitlines() if l.startswith("RESULT")][0]
    size, dt, grew = line.split()[1:]
    # One 4 MiB constant in the module; the blob is the module plus a few KB.
    assert 4 << 20 <= int(size) < (4 << 20) + (256 << 10), line
    assert float(dt) < 30, line
    assert int(grew) < 256 << 20, line


_CACHE_CHILD = textwrap.dedent(r"""
    import os, sys
    import jax, numpy as np
    d = sys.argv[1]
    jax.config.update("jax_compilation_cache_dir", d)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    x = np.ones(4, np.float32)
    with jax.default_device(jax.devices("cpu")[0]):
        np.asarray(jax.jit(lambda v: v * 3 + 1)(x))
    n_cpu = len(os.listdir(d))
    with jax.default_device(jax.devices("metal")[0]):
        np.asarray(jax.jit(lambda v: v * 5 - 2)(x))
    print("ENTRIES", n_cpu, len(os.listdir(d)))
""")


def test_persistent_cache_stays_off_for_metal():
    """Serialization does not by itself admit metal to jax's persistent
    compilation cache: in a process whose first compile was on CPU (jax
    latched the cache ON), CPU programs are stored and metal programs are
    not (the loader keeps them out: a metal 'hit' would compile again)."""
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ)
        env.pop("JAX_COMPILATION_CACHE_DIR", None)
        r = subprocess.run([sys.executable, "-B", "-c", _CACHE_CHILD, d],
                           env=env, capture_output=True, text=True,
                           timeout=300)
        assert r.returncode == 0, r.stderr[-3000:]
        line = [s for s in r.stdout.splitlines() if s.startswith("ENTRIES")]
        _, n_cpu, n_all = line[0].split()
        assert int(n_cpu) >= 1, r.stdout
        assert int(n_all) == int(n_cpu), r.stdout
        assert "Error writing persistent compilation cache" not in r.stderr


def test_missing_cache_hook_warns(monkeypatch, caplog):
    """A jax without a callable compilation_cache.is_cache_used: the loader
    cannot keep metal programs out of jax's cache, and says so (once, at
    registration) instead of returning silently."""
    import logging
    from jax._src import compilation_cache as cc
    import jax_plugins.metal as loader
    monkeypatch.setattr(cc, "is_cache_used", None)
    with caplog.at_level(logging.WARNING, logger=loader.logger.name):
        loader._watch_cache_latch()
    assert any("may enter it" in r.getMessage() for r in caplog.records)
