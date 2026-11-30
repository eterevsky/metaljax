"""`compiled.as_text()` for a program holding a constant of each dtype class.

`as_text()` (and `runtime_executable().hlo_modules()`) reach PJRT's
OptimizedProgram, i.e. `MetalExecutable::GetHloModules`: the StableHLO the
executable runs, converted to HLO by XLA's own converter.  That converter
cannot spell a float6 constant and does not fail when asked to -- it kills
the process: `mhlo::CreateLiteralFromAttribute` reads an f6 element as a
whole byte through `DenseElementsAttr::getValues`, which MLIR refuses for a
6-bit type (a dense constant SIGSEGVs), and `LiteralBase::ToProto` has no F6
case (a splat LOG(FATAL)s, "Unhandled primitive type F6E2M3FN").  XLA:CPU
compiles through the same converter and aborts on these modules too, so
there is no CPU text to match: the plugin checks the module after XLA's own
pre-export passes and refuses it with UNIMPLEMENTED naming the dtype, which
jax turns into `as_text() is None`.  The check runs after the passes because
the optimizer among them folds constants: `asarray(f32 constant).astype(f6)`
holds no f6 constant when compiled, and one when exported.

Every case runs in its own process, so that an abort fails the case it
belongs to (and nothing else); the program still has to RUN afterwards.

For every other dtype class the text is checked against jax's own in-process
converter (`Lowered.as_text(dialect="hlo")`, MlirToXlaComputation, the path
XLA:CPU compiles through): the same constant instructions, literal values
included, for the literal and the folded program alike.
"""
import json
import os
import subprocess
import sys

import pytest

_CHILD = r"""
import json, re, sys
import jax, jax.numpy as jnp, ml_dtypes, numpy as np
from jax import lax

name, prog = sys.argv[1], sys.argv[2]
dt = np.dtype(np.bool_ if name == "bool" else
              getattr(ml_dtypes, name, None) or getattr(np, name))
if dt == np.bool_:
    c, s, v = (np.array([True, False, True, True]), np.array(True),
               np.array([False, True, False, False]))
    wide = np.int32
elif dt.kind == "c":
    c = np.array([1 + 2j, 0.5 - 1j, 2, 4j], dt)
    s, v, wide = np.array(1 - 1j, dt), np.array([3j, 1, 2 - 2j, 0.5], dt), dt
elif dt.kind in "iu" or name in ("int1", "int2", "int4", "uint2", "uint4"):
    ii = ml_dtypes.iinfo(dt)
    lo, hi = int(ii.min), int(ii.max)
    c = np.array([hi, lo, hi, lo]).astype(dt)
    s = np.array(lo if lo else hi).astype(dt)
    v, wide = np.array([lo, hi, lo, hi]).astype(dt), np.int32
else:
    c = np.array([1.0, 0.5, 2.0, 4.0], np.float32).astype(dt)
    s = np.array(2.0, np.float32).astype(dt)
    v, wide = np.array([4.0, 2.0, 1.0, 0.5], np.float32).astype(dt), np.float32
p = np.array([True, False, True, False])
cw = c.astype(wide)


def literal(v, p):          # a dense and a splat constant of the dtype
    return jnp.where(p, v, c), jnp.where(p, s, v)


def folded(v, p):           # none in the module; XLA's optimizer makes one
    return jnp.where(p, v, jnp.asarray(cw).astype(dt))


def scan(v, p):             # one inside a loop body (sunk into the region)
    return lax.scan(lambda a, _: (jnp.where(p, a, c), None), v, None,
                    length=2)[0]


def no_constant(v, p):
    return jnp.where(p, v, v[::-1])


def wide_constant(v, p):    # constants only of the wide type
    return jnp.where(p, v.astype(wide), cw)


def sharded(v, p):          # an f6 constant next to an sdy op
    mesh = jax.sharding.Mesh(np.array(jax.devices("metal")[:1]), ("x",))
    return lax.with_sharding_constraint(
        jnp.where(p, v, c),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))


want = {"literal": lambda: [np.where(p, v, c), np.where(p, s, v)],
        "folded": lambda: [np.where(p, v, c)],
        "scan": lambda: [np.where(p, v, c)],
        "no_constant": lambda: [np.where(p, v, v[::-1])],
        "wide_constant": lambda: [np.where(p, v.astype(wide), cw)],
        "sharded": lambda: [np.where(p, v, c)]}


def consts(text):
    out = []
    for line in text.splitlines():
        m = re.search(r"= (\S+) constant\((.*)\)(, metadata.*)?$", line.strip())
        if m:
            out.append([re.sub(r"\{[^}]*\}", "", m.group(1)), m.group(2)])
    return sorted(out)


res = {}
progs = {"literal": literal, "folded": folded, "scan": scan,
         "no_constant": no_constant, "wide_constant": wide_constant,
         "sharded": sharded}
with jax.default_device(jax.devices("metal")[0]):
    for pname in prog.split(","):
        lowered = jax.jit(progs[pname]).lower(v, p)
        compiled = lowered.compile()
        text = compiled.as_text()
        r = {"text": text, "err": None}
        try:
            compiled.runtime_executable().hlo_modules()
        except Exception as e:  # noqa: BLE001
            r["err"] = f"{type(e).__name__}: {e}"
        if text is not None:
            r["consts"] = consts(text)
            if not name.startswith("float6"):
                # jax's own converter; it aborts on f6 constants in-process
                r["ref_consts"] = consts(lowered.as_text(dialect="hlo"))
        try:
            got = [np.asarray(o) for o in jax.tree.leaves(compiled(v, p))]
        except Exception as e:  # noqa: BLE001
            got, r["run_err"] = None, f"{type(e).__name__}: {e}"
        r["runs"] = got is not None and len(got) == len(want[pname]()) and all(
            g.dtype == e.dtype and g.tobytes() == e.tobytes()
            for g, e in zip(got, want[pname]()))
        res[pname] = r
print("RESULT " + json.dumps(res), flush=True)
"""


def _child(dtype, progs):
    env = dict(os.environ, JAX_PLATFORMS="metal,cpu")
    proc = subprocess.run([sys.executable, "-c", _CHILD, dtype, progs],
                          env=env, capture_output=True, text=True,
                          timeout=300, cwd=os.path.dirname(__file__))
    assert proc.returncode == 0, (
        f"{dtype} {progs}: the child exited rc {proc.returncode}",
        proc.stderr[-3000:])
    line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert len(line) == 1, proc.stdout[-2000:]
    return json.loads(line[0][7:])


# One per class the converter treats differently -- 32/16-bit floats, the
# 8-bit floats it reads as bytes (incl. the scale-only e8m0fnu, an "MX" type
# to XLA), the 4-bit MX float, the sub-byte ints (one byte per element in
# the attribute), whole-byte ints, pred, complex -- with its HLO spelling.
# (int1's is pred: jax 0.12 lowers it to a signless i1, which is what HLO's
# pred is too -- both converters say so.)
_TEXT_DTYPES = {"float32": "f32", "float16": "f16", "bfloat16": "bf16",
                "float8_e4m3fn": "f8e4m3fn", "float8_e5m2": "f8e5m2",
                "float8_e4m3b11fnuz": "f8e4m3b11fnuz",
                "float8_e8m0fnu": "f8e8m0fnu", "float4_e2m1fn": "f4e2m1fn",
                "int1": "pred", "int2": "s2", "uint4": "u4", "int8": "s8",
                "uint32": "u32", "bool": "pred", "complex64": "c64"}


@pytest.mark.parametrize("dtype", _TEXT_DTYPES)
def test_text_constants_match_jax_converter(dtype):
    res = _child(dtype, "literal,folded")
    for prog, r in res.items():
        assert r["text"] is not None, (prog, r["err"])
        assert r["err"] is None, (prog, r["err"])
        etype = _TEXT_DTYPES[dtype]
        assert any(t.startswith(etype + "[") for t, _ in r["consts"]), (
            prog, etype, r["consts"])
        assert r["consts"] == r["ref_consts"], (prog, r["consts"],
                                                r["ref_consts"])
        # int1 has no host transfer on this backend yet: its text is the
        # point here, not its run.
        if dtype != "int1":
            assert r["runs"], (prog, r.get("run_err"))


@pytest.mark.parametrize("dtype", ["float6_e2m3fn", "float6_e3m2fn"])
@pytest.mark.parametrize("prog", ["literal", "folded", "scan", "no_constant",
                                  "wide_constant", "sharded"])
def test_f6_text_is_refused_not_an_abort(dtype, prog):
    r = _child(dtype, prog)[prog]
    assert r["runs"], ("the executable must still run after the refusal",
                       r.get("run_err"))
    if prog == "no_constant":
        # f6 parameters and ops are fine; only constants are unspellable
        assert r["text"] is not None and r["err"] is None, r["err"]
        assert dtype.replace("float6_", "f6") + "[4]" in r["text"], r["text"]
        assert r["consts"] == [], r["consts"]
        return
    if prog == "wide_constant":
        # the check refuses f6 constants, not every constant of an f6 program
        assert r["text"] is not None and r["err"] is None, r["err"]
        assert r["consts"] and all(t.startswith("f32[") for t, _ in
                                   r["consts"]), r["consts"]
        return
    assert r["text"] is None
    assert r["err"] is not None and "UNIMPLEMENTED" in r["err"], r["err"]
    assert f"{dtype} constant" in r["err"], r["err"]


# --- the ops the jax 0.12.1 pin added, and the pass-list change -------------
#
# `ExportCheckedHloModule` mirrors XLA 97b8433b's StablehloToMhlo, which now
# passes getDefaultChloToHighLevelMhloOptions() (cosh / sinh kept as mhlo ops
# rather than decomposed).  Each program in its own child: the text must
# exist, name the same opcodes as jax's own converter, and the program run.
_OPS_CHILD = r"""
import json, re, sys
import jax, jax.numpy as jnp, numpy as np
from jax import lax
progs = {"cosh": jnp.cosh, "sinh": jnp.sinh, "exp2": jnp.exp2,
         "log2": jnp.log2, "fma": lambda x: lax.fma(x, x, x)}
f = progs[sys.argv[1]]
x = np.linspace(0.5, 2.0, 8, dtype=np.float32)
def opcodes(text):
    return sorted(set(m.group(1) for m in re.finditer(
        r"= \S+ ([a-z][a-z0-9-]*)\(", text)))
with jax.default_device(jax.devices("metal")[0]):
    lowered = jax.jit(f).lower(x)
    compiled = lowered.compile()
    text = compiled.as_text()
    res = {"text": text is not None,
           "ops": opcodes(text) if text else None,
           "ref": opcodes(lowered.as_text(dialect="hlo")),
           "runs": bool(np.isfinite(np.asarray(compiled(x))).all())}
print("RESULT " + json.dumps(res), flush=True)
"""


@pytest.mark.parametrize("op", ["cosh", "sinh", "exp2", "log2", "fma"])
def test_text_of_new_and_kept_ops(op):
    env = dict(os.environ, JAX_PLATFORMS="metal,cpu")
    proc = subprocess.run([sys.executable, "-c", _OPS_CHILD, op], env=env,
                          capture_output=True, text=True, timeout=300,
                          cwd=os.path.dirname(__file__))
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    r = json.loads(line[0][7:])
    assert r["text"] and r["runs"], r
    assert r["ops"] == r["ref"], r
    assert {"cosh": "cosh", "sinh": "sinh", "exp2": "exp2", "log2": "log2",
            "fma": "fma"}[op] in r["ops"] or op in ("cosh", "sinh"), r
