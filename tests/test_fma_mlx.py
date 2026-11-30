"""stablehlo.fma through MLX's fusing primitive (kFmaMlx).

The vendored MLX declares the fusing `mx::fma` (fork branch
fix-0.32.5/fma-primitive) and defines MLX_HAS_FMA beside it; the plugin
derives METALJAX_MLX_HAS_FMA from that (runtime/program.h), so an f32
`stablehlo.fma` lowers to `mx::fma` once `prove_mlx_fma` has proven it --
standalone AND inside an mx::compile graph -- at first use; f16 stays on the
plugin's own kernel (kFmaKernel), bf16 still declines, and METALJAX_FMA=kernel
takes the kernel for f32 too (the run-time A/B switch).  The port's value
tests (test_exp2_log2_fma.py) run on this path for f32 (and their f32 legs
once more on the kernel: test_f32_legs_on_the_kernel_path); this file adds
what the fusing path promises or newly reaches:

* an f32 fma CHAIN inside one jit is one fused kernel: every fma entry on the
  tape carries mode 0 (kFmaMlx), the executable is compiled and its first
  call costs ONE dispatch (the kernel path pays one per fma).  A compiled
  graph with several outputs costs two dispatches whatever its ops (plain
  a * b + c in three outputs too: logs/jax0121/integrate/probes/
  fma_dispatch.out), so the one-kernel test uses a single-output chain;
* bit for bit against XLA:CPU on inputs built so that EVERY fma of the chain
  answers differently when rounded twice, on many lanes (asserted);
* rank-0 -0.0 CONSTANTS in each operand position (review FMA-1), result and
  reciprocal against CPU by bit pattern: MLX v0.32.5 baked a size-1 -0.0
  into a fused kernel as the integer literal `-0` (+0.0).  In this tree only
  the BUFFER route can run: the plugin's literal guard (RoundTripsAsLiteral /
  LiteralSafe) never bakes a -0.0, so it reaches mx::fma in a one-element
  buffer.  The LITERAL route (the fork's branch compiled-negative-zero-
  constant prints `-0.0`) was checked with these same six cases on the r9
  build without the guard, frozen-j0121-int2-792b704e (all six pass there);
* jax's real polynomials (jnp.polyval with argument coefficients, past the
  unroll threshold, and lax.polynomial with python-float coefficients) bit
  for bit against CPU at 65,536 inputs;
* a symbolic-shape export: an explicit fma cannot be exported at jax 0.12.1
  (VHLO 1.22 target), erfc exports without one -- against CPU;
* the fallbacks: f16 keeps the kernel; METALJAX_FMA=kernel and a failed MLX
  proof (METALJAX_TEST_FMA_PROBE=mlx-fail) take the kernel with CPU's bits;
  an out-of-memory kernel proof (the f16 leg) is RESOURCE_EXHAUSTED.
"""

import os
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax._src import lax_reference

from helpers import run_metal
from test_exp2_log2_fma import _cpu, _plugin_vhlo, _same_bits

HERE = os.path.dirname(os.path.abspath(__file__))
_PROVEN = re.compile(r"mx::fma proven for f32 \(standalone and fused")
_MODES = re.compile(r"^\[tape\] stablehlo\.fma \S+ -> \d+ \[(\d+)\]", re.M)
# ...at any depth (region entries are indented in the dump)
_MODES_ANY = re.compile(r"^\s*\[tape\] stablehlo\.fma \S+ -> \d+ \[(\d+)\]",
                        re.M)


@pytest.fixture(autouse=True)
def _needs_jax_0121_and_vhlo_1_24():
    # as test_exp2_log2_fma.py's: under jax >= 0.12.1 a plugin that cannot
    # receive stablehlo.fma is a FAILURE (a stale binary), not a skip
    if not hasattr(lax, "fma"):
        pytest.skip("lax.fma is new in jax 0.12.1")
    assert _plugin_vhlo() >= (1, 24, 0), (
        "the plugin advertises VHLO < 1.24.0 under jax 0.12.1")


# ---------------------------------------------------------------- the chain

def chain(x, m1, n1, m2, n2, m3, n3):
    """Three dependent fmas, each output the next one's multiplicand."""
    t = lax.fma(x, m1, n1)
    u = lax.fma(t, m2, n2)
    v = lax.fma(u, m3, n3)
    return t, u, v


def chain1(x, m1, n1, m2, n2, m3, n3):
    """The same three fmas feeding one output."""
    return chain(x, m1, n1, m2, n2, m3, n3)[2]


def _exact(a, b, c):
    return np.asarray(lax_reference.fma(a, b, c)).astype(np.float32)


def chain_inputs(n=4096, seed=29):
    """(x, m1, n1, m2, n2, m3, n3) with every n_i = -round(y_i * m_i) times
    (1 + noise), y_i the chain's own value before step i: each step cancels,
    so its single and double roundings differ on most lanes.  Returns the
    inputs and, per step, how many lanes differ between fma(y, m, n) and
    (y * m) + n rounded twice in float32."""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n).astype(np.float32)
    ins, differ = [y], []
    for _ in range(3):
        m = rng.standard_normal(n).astype(np.float32)
        p = (y * m).astype(np.float32)
        c = (-p * (1 + rng.uniform(-1e-3, 1e-3, n))).astype(np.float32)
        fused = _exact(y, m, c)
        twice = ((y * m).astype(np.float32) + c).astype(np.float32)
        differ.append(int((fused.view(np.uint32) != twice.view(np.uint32)).sum()))
        ins += [m, c]
        y = fused
    return tuple(ins), differ


def test_chain_inputs_discriminate_every_step():
    # TESTS-2: a later change of the inputs cannot silently disarm the chain
    _, differ = chain_inputs()
    assert all(d >= 1000 for d in differ), differ   # of 4096 lanes, per fma


def test_fma_chain_matches_cpu_bit_for_bit():
    args, _ = chain_inputs()
    got = run_metal(chain, *args)
    want = _cpu(chain, *args)
    for name, g, w in zip("tuv", got, want):
        _same_bits(g, w, f"fma chain {name} vs CPU")
    # and each step is the exact single rounding (lax_reference)
    t = _exact(*args[:3])
    u = _exact(t, *args[3:5])
    _same_bits(got[2], _exact(u, *args[5:7]), "fma chain vs exact")
    _same_bits(run_metal(chain1, *args)[0], _cpu(chain1, *args)[0],
               "fma chain1 vs CPU")


def _narration(src, **extra):
    """stdout + stderr of `src` in a child with METALJAX_DUMP_TAPE and
    METALJAX_DEBUG (the tape dump goes to stderr, the probes' narration to
    stdout -- helpers.tape_of returns stderr only)."""
    env = dict(os.environ, METALJAX_DUMP_TAPE="1", METALJAX_DEBUG="1", **extra)
    r = subprocess.run([sys.executable, "-c", src], env=env, timeout=300,
                       cwd=HERE, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0, r.stdout[-4000:]
    return r.stdout


def _stats(out, name):
    m = [l for l in out.splitlines()
         if f"] {name}: flushes=" in l and " dispatches=" in l]
    assert m, out[-3000:]
    return int(re.search(r" dispatches=(\d+) ", m[0]).group(1))


def _bits_line(out):
    line = [l for l in out.splitlines() if l.startswith("BITS ")][0]
    return np.frombuffer(bytes.fromhex(line[5:]), np.uint32).view(np.float32)


_CHAIN_SRC = """
import numpy as np, jax
import test_fma_mlx as T
args, _ = T.chain_inputs()
args = [a.astype(np.{dtype}) for a in args]
with jax.default_device(jax.devices('metal')[0]):
    r = np.asarray(jax.jit(T.{fn})(*args))
print('BITS', r.astype(np.float32).view(np.uint32).tobytes().hex())
"""


def test_fma_chain_is_one_fused_kernel():
    out = _narration(_CHAIN_SRC.format(dtype="float32", fn="chain1"))
    assert _PROVEN.search(out), out[-3000:]
    assert _MODES.findall(out) == ["0", "0", "0"], out[-3000:]   # kFmaMlx
    lowered = [l for l in out.splitlines() if "lowered jit_chain1:" in l]
    assert lowered and "compiled=1" in lowered[0], lowered
    assert _stats(out, "jit_chain1") == 1, out[-3000:]


def test_fma_f16_keeps_the_kernel():
    out = _narration(_CHAIN_SRC.format(dtype="float16", fn="chain1"))
    assert _MODES.findall(out) == ["2", "2", "2"], out[-3000:]   # kFmaKernel
    assert "fma kernel proven for f16" in out, out[-3000:]


@pytest.mark.parametrize("env", [{"METALJAX_FMA": "kernel"},
                                 {"METALJAX_TEST_FMA_PROBE": "mlx-fail"}],
                         ids=["kernel_switch", "mlx_proof_fails"])
def test_kernel_fallback_has_cpus_bits(env):
    # METALJAX_FMA=kernel skips the MLX proof; mlx-fail fails it (and only
    # it): either way f32 lands on the plugin's kernel, mode 2, one dispatch
    # per fma, with CPU's bits (review FMA-2 / TESTS-4).
    out = _narration(_CHAIN_SRC.format(dtype="float32", fn="chain1"), **env)
    assert not _PROVEN.search(out), out[-3000:]
    assert "fma kernel proven for f32" in out, out[-3000:]
    assert _MODES.findall(out) == ["2", "2", "2"], out[-3000:]
    assert _stats(out, "jit_chain1") >= 3, out[-3000:]
    args, _ = chain_inputs()
    _same_bits(_bits_line(out), _cpu(chain1, *args)[0], "kernel vs CPU")


def test_kernel_proof_oom_is_resource_exhausted():
    # The kernel's own OOM outcome, reached through the f16 leg (an f32 fma
    # meets prove_mlx_fma's OOM first): RESOURCE_EXHAUSTED, not a decline.
    src = ("import jax, numpy as np\nfrom jax import lax\n"
           "a = np.full(4, np.float16(1.5))\n"
           "try:\n"
           "    with jax.default_device(jax.devices('metal')[0]):\n"
           "        np.asarray(jax.jit(lax.fma)(a, a, a))\n"
           "    print('NO ERROR')\n"
           "except Exception as e:\n"
           "    print('ERROR', type(e).__name__, str(e)[:400])\n")
    out = _narration(src, METALJAX_TEST_FMA_PROBE="oom")
    assert "ERROR" in out and "RESOURCE_EXHAUSTED" in out, out[-3000:]
    assert "out of memory while building the fma kernel" in out, out[-3000:]


# ----------------------------------------------- rank-0 -0.0 constants (FMA-1)

_NEG0 = np.float32(-0.0)
_NEG0_CASES = {
    # (function of two rank-0 arguments, the arguments); the constant -0.0
    # sits in one operand position, the result's exact value is -0.0
    "c": (lambda a, b: -(-lax.fma(a, b, jnp.float32(-0.0))),
          (_NEG0, np.float32(1.0))),
    "a": (lambda b, c: -(-lax.fma(jnp.float32(-0.0), b, c)),
          (np.float32(1.0), _NEG0)),
    "b": (lambda a, c: -(-lax.fma(a, jnp.float32(-0.0), c)),
          (np.float32(1.0), _NEG0)),
}


@pytest.mark.parametrize("pos", sorted(_NEG0_CASES))
@pytest.mark.parametrize("recip", [False, True], ids=["fma", "1_over_fma"])
def test_negative_zero_constant_keeps_its_sign(pos, recip):
    f, args = _NEG0_CASES[pos]
    g = (lambda a, b: 1.0 / f(a, b)) if recip else f
    got = run_metal(g, *args)[0]
    want = _cpu(g, *args)[0]
    _same_bits(got, want, f"-0.0 constant as {pos}, recip={recip}")
    assert np.signbit(got), got


# ------------------------------------------------ jax's polynomials (TESTS-1)

def _x65k(seed=5):
    return np.random.default_rng(seed).uniform(-1.5, 1.5, 1 << 16).astype(
        np.float32)


_COEFFS = np.random.default_rng(7).standard_normal(21).astype(np.float32)


def _poly_cases():
    return {
        # coefficients passed as an ARGUMENT, more than the unroll threshold
        # (8): a scan over most coefficients and an unrolled tail.  By default
        # the scan's 16 steps run as an msl_scan kernel (its own
        # `metal::fma`); only the unrolled tail is mx::fma.  With msl_scan off
        # (METALJAX_MSL=0, test_polyval_scan_body_on_mx_fma) the scan body's
        # fmas run as mx::fma inside the compiled while
        "polyval_argument_coefficients": (lambda c, x: jnp.polyval(c, x),
                                          (_COEFFS, _x65k())),
        # python-float coefficients, erf.py's spelling (unroll = len)
        "lax_polynomial_python_floats": (
            lambda x: lax.polynomial(x, [float(v) for v in _COEFFS[:12]],
                                     unroll=12), (_x65k(),)),
    }


@pytest.mark.parametrize("name", ["polyval_argument_coefficients",
                                  "lax_polynomial_python_floats"])
def test_polynomials_bit_identical_to_cpu(name):
    f, args = _poly_cases()[name]
    _same_bits(run_metal(f, *args)[0], _cpu(f, *args)[0], name)


_POLY_SRC = """
import sys, numpy as np, jax, test_fma_mlx as T
bits = lambda a: a.view(np.uint32)
for name, (f, args) in T._poly_cases().items():
    sys.stderr.write("### case %s\\n" % name)
    sys.stderr.flush()
    with jax.default_device(jax.devices('metal')[0]):
        got = np.asarray(jax.jit(f)(*args))
    with jax.default_device(jax.devices('cpu')[0]):
        want = np.asarray(jax.jit(f)(*args))
    sys.stderr.write("POLY SAME %s %s\\n" % (name, bool(np.array_equal(bits(got), bits(want)))))
    sys.stderr.flush()
"""


def _poly_segments(**env):
    out = _narration(_POLY_SRC, **env)
    parts = re.split(r"^### case (\S+)\n", out, flags=re.M)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def test_polynomials_take_mx_fma():
    # per case: every fma entry on the tape (main and regions) is mode 0
    for name, seg in _poly_segments().items():
        modes = _MODES_ANY.findall(seg)
        assert modes and set(modes) == {"0"}, (name, seg[-3000:])
        assert f"POLY SAME {name} True" in seg, (name, seg[-3000:])


def test_polyval_scan_body_on_mx_fma():
    # msl_scan off: the polyval scan body's fmas run as mx::fma inside the
    # compiled while, bit for bit against CPU at the 65,536 inputs
    segs = _poly_segments(METALJAX_MSL="0")
    seg = segs["polyval_argument_coefficients"]
    assert "msl_scan: compiled plan" not in seg, seg[-3000:]
    body = re.findall(r"^\s+\[tape\] stablehlo\.fma \S+ -> \d+ \[(\d+)\]",
                      seg, re.M)   # region (body) entries only
    assert body and set(body) == {"0"}, seg[-3000:]
    for name, seg in segs.items():
        assert f"POLY SAME {name} True" in seg, (name, seg[-3000:])


# ------------------------------------------- a symbolic shape (TESTS-6 / 9)
#
# The fused path has no static-shape requirement, where the kernel needs a
# static shape under 2^31 elements; neither a dynamic-shape nor a 2^31-
# element fma has been run.  At jax 0.12.1 no dynamic-shape stablehlo.fma
# reaches the plugin: jax.export serializes for VHLO 1.22 (its forward-
# compatibility target), which has no fma, so exporting an explicit lax.fma
# fails in jax itself on every platform ("failed to convert VHLO to
# v1.22.0"), and lax.fmuladd (every polynomial: erfc, erf_inv, ...) exports
# as a multiply and an add.  The tests pin both facts.  The erfc test checks
# jax's export lowering for the metal platform and the values of the program
# it runs -- jax refines the symbolic dimension to a static shape before the
# plugin compiles anything, so it is NOT a dynamic shape in the plugin.

def test_explicit_fma_cannot_be_exported_at_this_jax():
    from jax import export
    (n,) = export.symbolic_shape("n")
    for plat in ("metal", "cpu"):
        with pytest.raises(Exception, match="v1.22.0|fma"):
            export.export(jax.jit(lambda a: lax.fma(a, a, -a)),
                          platforms=[plat])(
                jax.ShapeDtypeStruct((n,), jnp.float32))


def test_symbolic_shape_erfc_exports_without_fma():
    from jax import export
    from test_exp2_log2_fma import _within
    x = np.random.default_rng(3).uniform(-6, 12, 4099).astype(np.float32)
    res = {}
    for plat in ("metal", "cpu"):
        (n,) = export.symbolic_shape("n")
        exp = export.export(jax.jit(lax.erfc), platforms=[plat])(
            jax.ShapeDtypeStruct((n,), jnp.float32))
        assert "stablehlo.fma" not in exp.mlir_module()
        with jax.default_device(jax.devices(plat)[0]):
            res[plat] = np.asarray(exp.call(x))
    # Exported, fmuladd is a multiply and an add: XLA:CPU contracts them into
    # an fma, Metal rounds twice -- so this is the erfc rule plus one
    # rounding per Horner step, not ERFC_F32 (measured max 4 ULP on the
    # interim bundle 65bcab0a): (6, 0.3).  The point is the export path.
    _within(res["metal"], res["cpu"], (6, 0.3), "exported erfc, symbolic n")


# ------------------------------- a uniform fold payload read by fma (CROSS-3)

_FOLD_SRC = """
import numpy as np, jax, jax.numpy as jnp
from jax import lax
K = np.linspace(0.1, 0.9, 8).astype(np.float32)
def branch(v):
    # computed from a constant XLA hoists out of the branch: the fold makes
    # it a payload, uniform, read only by the fma
    kb = jnp.broadcast_to(jnp.asarray(K)[3], v.shape) * 2.0
    return lax.fma(v, kb, v)
f = lambda v: lax.cond(v[0] > -10, branch, lambda v: v, v)
x = np.random.default_rng(0).uniform(-3, 3, 1 << 16).astype(np.float32)
with jax.default_device(jax.devices('metal')[0]):
    r = np.asarray(jax.jit(f)(x))
with jax.default_device(jax.devices('cpu')[0]):
    w = np.asarray(jax.jit(f)(x))
print('SAME', bool(np.array_equal(r.view(np.uint32), w.view(np.uint32))))
"""


@pytest.mark.parametrize("fma_env", [{}, {"METALJAX_FMA": "kernel"}],
                         ids=["default", "kernel"])
def test_uniform_payload_read_by_fma_is_a_view(fma_env):
    # An fma is a lazy fold reader (metal_lowering.cc FoldLazyElementwise):
    # the uniform payload is stored as a one-element view, not held dense
    # (0.25 MB here before kFma was admitted), in both exact modes, with
    # CPU's bits.  (A scan body does not make such a payload: jax 0.12.1
    # carries the constant through the while's operands, not as a capture.)
    out = _narration(_FOLD_SRC, **fma_env)
    assert "SAME True" in out, out[-3000:]
    assert re.search(r"fold: 1 uniform payload\(s\) stored as views", out), \
        out[-3000:]
    assert "held dense" not in out, out[-3000:]


# ------------------- a size-1 -0.0 fold payload read by an fma (the merge)
#
# test_fold_hoisted.py test_negative_zero_size1_payload reads a [1] -0.0
# payload, computed in a region frame, through an add and a divide; here the
# reader is an fma: 1 / fma(x, 1, broadcast(p)) at x = -0.0 is -inf only if
# p kept its sign.  Same frames, sources and HOISTED legs; f32 (mx::fma) and
# f16 (the plugin's kernel); bf16 fma declines.

def nz_fma_program(region, src, dtname):
    import test_fold_hoisted as F
    dt = F._NZ_DTYPES[dtname]

    def read(x):
        p = jnp.broadcast_to(F._nz_payload(src, dt), x.shape)
        return jnp.asarray(1, dt) / lax.fma(x, jnp.ones_like(x), p)

    if region == "cond":
        return lambda x: lax.cond(x[1] < 10, read, lambda v: v, x)
    return lambda x: lax.scan(lambda c, _: (c, read(c)), x, None, length=3)[1]


_NZ_FMA_SRC = """
import sys, numpy as np, jax
import test_fma_mlx as T, test_fold_hoisted as F
region, src, dt = sys.argv[1:4]
f = jax.jit(T.nz_fma_program(region, src, dt))
x = F.nz_input(dt)
with jax.default_device(jax.devices("metal")[0]):
    got = np.asarray(f(x))
with jax.default_device(jax.devices("cpu")[0]):
    want = np.asarray(f(x)) if dt == "f32" else None
if want is None:   # XLA:CPU refuses an f16 fma: the exact answer by hand
    from jax._src import lax_reference
    xx = x.astype(np.float32)
    want = (1 / np.asarray(lax_reference.fma(xx, np.ones_like(xx),
                                            np.float32(-0.0)))).astype(x.dtype)
    want = np.stack([want] * 3) if region == "scan" else want
bits = lambda a: a.view({2: np.uint16, 4: np.uint32}[a.dtype.itemsize])
print("NZ SAME", bool(np.array_equal(bits(got), bits(want))))
"""


@pytest.mark.parametrize("hoisted", ["1", "0"])
@pytest.mark.parametrize("src", ["iota", "hoisted"])
@pytest.mark.parametrize("region", ["cond", "scan"])
@pytest.mark.parametrize("dtname", ["f16", "f32"])
def test_negative_zero_size1_payload_read_by_fma(dtname, region, src, hoisted):
    import test_fold_hoisted as F
    src_ = _NZ_FMA_SRC
    r = subprocess.run([sys.executable, "-c", src_, region, src, dtname],
                       env=dict(os.environ, METALJAX_DEBUG="1",
                                METALJAX_DUMP_TAPE="1",
                                METALJAX_FOLD_HOISTED=hoisted),
                       cwd=HERE, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=300)
    out = r.stdout
    assert r.returncode == 0, out[-4000:]
    assert "NZ SAME True" in out, out[-3000:]
    modes = set(_MODES_ANY.findall(out))
    assert modes == ({"0"} if dtname == "f32" else {"2"}), out[-3000:]
    folds = src == "iota" or region == "cond"
    if hoisted == "1" and folds:
        m = F._KEPT.search(out)
        assert m and int(m.group(1)) >= 1, out[-3000:]
    elif hoisted == "0" and src == "iota":
        assert F._NOT_SAFE in out, out[-3000:]
    else:
        assert not F._KEPT.search(out) and not F._LEAVES.search(out), \
            out[-3000:]
