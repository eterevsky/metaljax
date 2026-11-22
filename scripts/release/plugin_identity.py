"""The measured binary of a gate step: the plugin, the runtime it loads, and
the metaljax Python files the step's interpreter imports.

    .venv/bin/python scripts/release/plugin_identity.py check <plugin.dylib>
        [--probe] [--interpreter PY]... [--json OUT] [--tsv]
    .venv/bin/python scripts/release/plugin_identity.py freeze <built.dylib>
        --tag <tag> [--root ~/.cache/metaljax-bench]
    .venv/bin/python scripts/release/plugin_identity.py verify-wheel <wheel>
        --bundle <frozen-dir> (--gate-dir <gate dir> | --identity <hex>)

Release rule 1 says every number comes from THE release binary.  The plugin
dylib is not the whole binary: it links `@rpath/libmlx_metaljax.dylib` (the
vendored MLX, which links `@rpath/libjaccl_metaljax.dylib`), and MLX loads
its Metal kernels from `mlx.metallib` next to libmlx (mlx/backend/metal/
device.cpp load_colocated_library: the directory of the loaded libmlx image;
only when that file is missing does it fall back to Resources/ and to the
compiled-in METAL_PATH).  A bazel-built plugin's LC_RPATHs are, in order,
@loader_path/../_solib_*, @loader_path/<runfiles>, @loader_path/mlx/lib and
the ABSOLUTE staged tree <checkout>/src/metaljax/lib/mlx/lib
(plugin-native/third_party/mlx/workspace.bzl).  A plugin frozen as a single
file therefore loads the dev tree's MLX, whose bytes nobody recorded and
which a re-vendor replaces under an unchanged plugin sha256.

So a gate measures a frozen BUNDLE, self-contained by construction:

    frozen-<tag>-<sha8>/libmetal_pjrt_native.dylib
    frozen-<tag>-<sha8>/mlx/lib/{libmlx_metaljax.dylib,libjaccl_metaljax.dylib,
                                 mlx.metallib}
    frozen-<tag>-<sha8>/MANIFEST        (sha256 of every file, provenance)

The bundle's own @loader_path/mlx/lib rpath resolves libmlx there, ahead of
the absolute dev-tree rpath.  `freeze` builds one from a built plugin (copying
the runtime that plugin resolves TODAY), `check` verifies one:

  * the plugin's directory is named frozen-*;
  * every non-system image it loads (resolved the way dyld does: the image's
    own LC_RPATHs in order with @loader_path = its directory, then its
    loaders' rpaths, then the executable's) and the colocated mlx.metallib
    lie INSIDE that directory -- never in src/, bazel-bin or a shared dir;
  * no DYLD_* variable at all is set (fix round 4: a prefix, not a list --
    DYLD_VERSIONED_LIBRARY_PATH swapped libmlx under an unchanged identity);
  * with --probe, a child of EACH step interpreter (--interpreter, else
    --python) dlopens the plugin and reads the images dyld actually loaded
    (_dyld_get_image_name); they must be the statically resolved ones.
    (dlopen runs the plugin's static initializers, which only set
    environment defaults; no Metal device is created.)  gatelib.sh probes
    at every step start and end.

THE PYTHON SIDE (fix round 3).  The plugin is driven by the loader
`jax_plugins/metal/__init__.py` (it registers the metal linalg lowerings and
host callbacks and sets the MLX precision environment) and ships in the
same wheel.  The gate venvs import it from a checkout's src/ (editable
install; a dry run selects a worktree's with PYTHONPATH), so a commit
landing mid-gate would change later steps under an unchanged binary.  So
the identity also covers every .py file of the `jax_plugins.metal` and
`metaljax` packages AS THE STEP'S INTERPRETER RESOLVES THEM
(importlib.util.find_spec in a child of that interpreter, with the step's
environment and working directory; nothing is imported), keyed by their
package-relative path ("jax_plugins/metal/__init__.py") -- the same paths
the wheel carries, so verify-wheel can compare.  Excluded: metaljax/lib/
(the binary runtime, already covered above, plus the vendored MLX build's
include/ tree, which holds one header-generator script that is neither
shipped nor imported).  --interpreter may be given several times (the model
step runs three venvs): they must all resolve the same files.

THE ENVIRONMENT.  Every variable of the ENV_RECORDED families is recorded
(recorded_env).  Refused when INHERITED (refused_env), unless on the
allowlist MJ_ENV_ALLOW in scripts/release/gatelib.sh (the single source;
each entry carries its reason):
  * always (they change WHAT is measured): METALJAX_* / MJDBG_* / MLX_*
    (the plugin reads ~40 such knobs; the loader turns
    METALJAX_MATMUL_PRECISION into MLX_ENABLE_TF32 / MLX_METAL_GPU_ARCH),
    every DYLD_* (library lookup), and (fix round 5) EVERY JAX_* / XLA_*
    (JAX_PLATFORMS: run_bench.py takes it with setdefault, an inherited
    "metal" ran the model step's CPU reference legs on Metal;
    JAX_ENABLE_X64: the runner's setdefault; XLA_FLAGS: the CPU reference's
    compiler; JAX_DISABLE_JIT: the suite op by op, without the fused paths)
    except the gate-reference names JAX_SUITE_* / JAX_SMOKE_FILTER below;
  * for the jax step only (--pytest): PYTEST_ADDOPTS / PYTEST_PLUGINS,
    which reach every pytest the runner starts;
  * recorded only: MTL_* / METAL_* (Metal validation and debug layers),
    VECLIB_* (host LAPACK), PYTEST_*, PJRT_*, PYTHON*;
  * every step interpreter's jax AND jaxlib must be the pin's version
    (pin_version: run_jax_tests.py PIN_DIR), outside --smoke; plugin.txt
    records each interpreter with its versions;
  * outside --smoke (they change what a measurement is JUDGED against, or
    which workload runs; fix round 4): TEXMO_* / MODEL_* / BENCH_* /
    JAX_SUITE_* / KERAS_* / MAXTEXT_* and CHECK_TOL -- the gate's
    whitelist / baseline / anchors / suite CSV / tolerances / verdict
    switches come from the tracked files and the scripts' defaults, never
    from an inherited variable (MODEL_REGRESS_FAIL=0 turned every model
    regression into a WARN; TEXMO_GEOMEAN_TOL=0.6 a 2x slowdown into a
    PASS; an older JAX_SUITE_WHITELIST a new failure into a PASS).  A smoke
    run (not release-valid, refused by --emit-whitelist) may set them; they
    are recorded.
An allowlist entry written NAME= allows only an EMPTY value.  The
environment is not part of the digest (steps set JAX_PLATFORMS etc. on
purpose, per cell); it is recorded next to it.

The identity digest is sha256 over "name sha256" lines of the plugin, every
resolved image, the metallib and the "py/<path> sha256" lines of the Python
files: one value per measured binary + loader.  gatelib.sh records it per
step in $GATE_DIR/plugin.txt, run_jax_tests.py in run.json (start and end of
the run), and summary.py / jax_suite_diff.py refuse a gate whose steps or
runs measured different identities.

verify-wheel proves that a built wheel carries the gated bytes: the bundle's
MANIFEST still matches its files; the wheel's plugin, libmlx_metaljax,
libjaccl_metaljax, mlx.metallib (and VENDOR_STAMP) hash to the MANIFEST; the
wheel holds no other binary; and the identity recomputed from the bundle's
binaries plus the WHEEL's Python files equals the gate's identity (so the
wheel's loader is byte for byte the one every gate step imported).  Fix
round 5: its dist-info too -- entry_points.txt exactly the jax_plugins ->
jax_plugins.metal registration, Requires-Dist jax / jaxlib pyproject.toml's
ranges, the WHEEL Tag the one hatch_build.py declares.

THE LOADER A MEASURED PROCESS RAN (fix round 5).  The identity resolves the
Python side in a child of each step interpreter, which is not the measured
process's own context (pytest runs with cwd = the checkout's parent and
`-m`; a script gets its own directory as sys.path[0]).  So every measured
process stamps the loader it ran from inside itself (LOADER_STAMP_SRC:
jax_plugins.metal.__file__ and that file's sha256) into its records, and
each step compares the stamp with the identity's loader hash
(loader_problems).  Deliberate routes around it (a compiled module or a
path hook planted beside the source) are out of scope: RELEASING.md,
"Known limits".
Exit: 0 ok, 2 problems (printed).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PLUGIN_NAME = "libmetal_pjrt_native.dylib"
SYSTEM_PREFIXES = ("/usr/lib/", "/System/")
GATELIB = Path(__file__).resolve().parent / "gatelib.sh"
# recorded: prefixes (an exact name is its own prefix, e.g. CHECK_TOL)
ENV_RECORDED = ("METALJAX_", "MJDBG_", "MLX_", "JAX_", "XLA_", "DYLD_",
                "TEXMO_", "MODEL_", "BENCH_", "KERAS_", "MAXTEXT_",
                "CHECK_TOL",
                # fix round 5: recorded, not refused (Metal validation /
                # debug layers, host LAPACK threads, pytest, PJRT, Python)
                "MTL_", "METAL_", "VECLIB_", "PYTEST_", "PJRT_", "PYTHON")
# refused when inherited unless on MJ_ENV_ALLOW (see the module docstring).
# Fix round 5: EVERY JAX_* / XLA_* (JAX_DISABLE_JIT runs the suite op by op,
# without the fused paths), except the gate-reference names below.
ENV_REFUSED_ALWAYS = ("METALJAX_", "MJDBG_", "MLX_", "DYLD_", "JAX_", "XLA_")
ENV_REFUSED_ALWAYS_NAMES = ()
ENV_REFUSED_GATE = ("TEXMO_", "MODEL_", "BENCH_", "JAX_SUITE_", "KERAS_",
                    "MAXTEXT_")
ENV_REFUSED_GATE_NAMES = ("CHECK_TOL", "JAX_SMOKE_FILTER")
# refused for the jax step (they reach every pytest run_jax_tests.py starts)
ENV_REFUSED_PYTEST = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")
# the Python packages of the wheel (pyproject: src/metaljax, src/jax_plugins
# -- whose only member is metal) and the subtrees not hashed (see header)
PY_PACKAGES = ("jax_plugins.metal", "metaljax")
PY_EXCLUDED = {"metaljax": ("lib",)}
# wheel path -> bundle MANIFEST path of every binary the wheel must carry
WHEEL_BINARIES = {
    "metaljax/lib/libmetal_pjrt_native.dylib": PLUGIN_NAME,
    "metaljax/lib/mlx/lib/libmlx_metaljax.dylib": "mlx/lib/libmlx_metaljax.dylib",
    "metaljax/lib/mlx/lib/libjaccl_metaljax.dylib":
        "mlx/lib/libjaccl_metaljax.dylib",
    "metaljax/lib/mlx/lib/mlx.metallib": "mlx/lib/mlx.metallib",
    "metaljax/lib/mlx/VENDOR_STAMP": "mlx/VENDOR_STAMP",
}


def env_allowlist(gatelib=GATELIB):
    """{name: (reason, empty_only)} from gatelib.sh's MJ_ENV_ALLOW block
    (the single source; "NAME=" allows only an empty value).  Raises
    RuntimeError when it cannot be read."""
    try:
        text = Path(gatelib).read_text()
    except OSError as e:
        raise RuntimeError(f"cannot read the env allowlist ({gatelib}): {e}")
    m = re.search(r"^MJ_ENV_ALLOW='\n(.*?)^'", text, re.M | re.S)
    if not m:
        raise RuntimeError(f"no MJ_ENV_ALLOW block in {gatelib}")
    out = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, _, reason = line.partition(" ")
            out[name.rstrip("=")] = (reason.strip(), name.endswith("="))
    return out


def recorded_env(environ=None):
    """Every variable of the ENV_RECORDED families."""
    environ = os.environ if environ is None else environ
    return {k: environ[k] for k in sorted(environ)
            if k.startswith(ENV_RECORDED)}


def _refused_name(k, smoke, pytest=False):
    # the gate-reference families first: JAX_SUITE_* / JAX_SMOKE_FILTER are
    # smoke knobs of jax_suite.sh, not jax's
    if k.startswith(ENV_REFUSED_GATE) or k in ENV_REFUSED_GATE_NAMES:
        if smoke:
            return None
        return ("changes what the gate judges against (a reference, "
                "tolerance, workload or verdict switch; only a --smoke run "
                "may set it)")
    if k.startswith(ENV_REFUSED_ALWAYS) or k in ENV_REFUSED_ALWAYS_NAMES:
        return "changes what is measured"
    if pytest and k in ENV_REFUSED_PYTEST:
        return ("reaches every pytest of the jax step (options or plugins "
                "the suite was not judged with)")
    return None


def refused_env(environ=None, gatelib=GATELIB, smoke=False, pytest=False):
    """-> list of problems: inherited variables of the refused families
    that the allowlist does not cover (pytest=True: the jax step, which also
    refuses PYTEST_ADDOPTS / PYTEST_PLUGINS)."""
    environ = os.environ if environ is None else environ
    try:
        allow = env_allowlist(gatelib)
    except RuntimeError as e:
        return [str(e)]
    out = []
    for k in sorted(environ):
        why = _refused_name(k, smoke, pytest)
        if why is None:
            continue
        if k in allow:
            reason, empty_only = allow[k]
            if not empty_only or environ[k] == "":
                continue
            why += " (allowlisted only with an EMPTY value)"
        out.append(f"inherited {k}={environ[k]!r} {why} and is not on "
                   f"gatelib.sh's MJ_ENV_ALLOW (unset it for a gate run)")
    return out


PY_RESOLVE = r"""
import importlib.metadata, importlib.util, json, sys
res = {}
for name in sys.argv[1:]:
    try:
        s = importlib.util.find_spec(name)
    except Exception as e:
        res[name] = {"error": repr(e)}
        continue
    res[name] = None if s is None else {
        "origin": s.origin,
        "locations": list(s.submodule_search_locations or [])}
vers = {}
for dist in ("jax", "jaxlib"):
    try:
        vers[dist] = importlib.metadata.version(dist)
    except Exception:
        vers[dist] = None
res["__versions__"] = vers
print(json.dumps(res))
"""

ROOT = Path(__file__).resolve().parent.parent.parent


def pin_version(root=ROOT):
    """The jax / jaxlib version every gate interpreter must have (fix round
    5): "0.12.0.1" from <root>/scripts/run_jax_tests.py PIN_DIR (the single
    place the pin is named), or None."""
    try:
        text = (Path(root) / "scripts" / "run_jax_tests.py").read_text()
    except OSError:
        return None
    m = re.search(r'^PIN_DIR = "jax-v([^"]+)"', text, re.M)
    return m.group(1) if m else None


# What a measured process records about the loader it EXECUTED (fix round
# 5): the jax step's pytest processes (scripts/pytest_plugin/mj_outcomes.py),
# texmo's (bench_texmo_pjrt.py; scripts/release/stamp_run.py around
# plugin-native/texmo_gate.py) and the model cells' (run_bench.py,
# adapter_maxtext.py) each carry a copy of this function -- they import
# nothing of the gate's.  -> {"file": jax_plugins.metal.__file__ when it was
# imported, else what importlib WOULD import in that process (its cwd, its
# sys.path[0]), "sha256" of that file, "imported"}.
LOADER_STAMP_SRC = r"""
def _mj_loader_stamp():
    import hashlib, importlib.util, sys
    m = sys.modules.get("jax_plugins.metal")
    f = getattr(m, "__file__", None) if m is not None else None
    imported = f is not None
    if f is None:
        try:
            s = importlib.util.find_spec("jax_plugins.metal")
            f = s.origin if s is not None else None
        except Exception:
            f = None
    sha = None
    if f:
        try:
            with open(f, "rb") as fh:
                sha = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            pass
    return {"file": f, "sha256": sha, "imported": imported}
"""
LOADER_REL = "jax_plugins/metal/__init__.py"


def loader_sha256(rec):
    """An identity record's hash of the loader (jax_plugins/metal/
    __init__.py), or None."""
    return (((rec or {}).get("python") or {}).get("files") or {}).get(
        LOADER_REL)


def loader_problems(stamp, want_sha, what):
    """A measured process's loader stamp against the gate identity's loader
    hash -> problems (empty = it ran the gated loader source file)."""
    if not want_sha:
        return [f"{what}: the gate identity names no loader hash"]
    if not isinstance(stamp, dict) or not stamp.get("file"):
        return [f"{what}: no loader stamp (the measured process did not "
                f"record which jax_plugins.metal it ran)"]
    out = []
    if not str(stamp["file"]).endswith("/" + LOADER_REL):
        out.append(f"{what}: ran loader {stamp['file']}, not a "
                   f"{LOADER_REL} source file")
    if stamp.get("sha256") != want_sha:
        out.append(f"{what}: ran loader {stamp['file']} sha256 "
                   f"{(stamp.get('sha256') or 'unreadable')[:16]}, the gate "
                   f"identity's is {want_sha[:16]}")
    return out


def tracked_unmodified(path, root=ROOT):
    """Release references are pinned by CONTENT (fix round 5; the texmo,
    jax and model steps share this): `path` must lie in `root`'s git tree
    and its bytes must be the blob HEAD holds for it (`git rev-parse
    HEAD:<rel>` == `git hash-object <path>` -- an uncommitted edit, staged
    or not, and a file HEAD does not have are both refused).  -> (problem
    or None, record {path, sha256, git_blob, head})."""
    p = Path(path)
    rec = {"path": str(p.resolve()) if p.exists() else str(p),
           "sha256": sha256(p) if p.is_file() else None,
           "git_blob": None, "head": None}
    root = Path(root).resolve()
    try:
        rel = p.resolve().relative_to(root).as_posix()
    except ValueError:
        return f"{path} is outside the tree {root}", rec

    def git(*a):
        r = subprocess.run(["git", "-C", str(root), *a], capture_output=True,
                           text=True, timeout=60)
        return r.stdout.strip() if r.returncode == 0 else None
    try:
        rec["head"] = git("rev-parse", "HEAD")
        want = git("rev-parse", f"HEAD:./{rel}")
        got = git("hash-object", str(p)) if p.is_file() else None
    except (OSError, subprocess.SubprocessError) as e:
        return f"cannot ask git about {rel}: {e}", rec
    rec["git_blob"] = want
    if rec["head"] is None:
        return f"{root} is not a git tree with a HEAD", rec
    if not p.is_file():
        return f"{rel} does not exist" + (
            " (HEAD has it: removed by hand)" if want else ""), rec
    if want is None:
        return f"{rel} is not in HEAD {rec['head'][:12]} (untracked or not " \
               f"committed)", rec
    if got != want:
        return f"{rel} differs from HEAD {rec['head'][:12]} (an " \
               f"uncommitted edit)", rec
    return None, rec


def python_files(interpreter):
    """The metaljax Python files `interpreter` resolves (with this process's
    environment and cwd) -> ({package-relative path: sha256}, loader path,
    problems, {"jax": version, "jaxlib": version})."""
    problems, files, loader = [], {}, None
    try:
        out = subprocess.run([interpreter, "-c", PY_RESOLVE, *PY_PACKAGES],
                             capture_output=True, text=True, timeout=300)
        res = json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        return {}, None, [f"{interpreter}: cannot resolve the metaljax "
                          f"Python packages: {e!r}"], {}
    versions = res.get("__versions__") or {}
    for name in PY_PACKAGES:
        r = res.get(name)
        if not r or r.get("error") or not r.get("locations"):
            problems.append(f"{interpreter} does not resolve {name} "
                            f"({(r or {}).get('error', 'not found')}): the "
                            f"loader it runs is unknown")
            continue
        if len(r["locations"]) != 1:
            problems.append(f"{interpreter}: {name} spans {r['locations']}")
            continue
        base = Path(r["locations"][0]).resolve()
        if name == "jax_plugins.metal":
            loader = r["origin"]
        top = name.replace(".", "/")
        skip = PY_EXCLUDED.get(name, ())
        for p in sorted(base.rglob("*.py")):
            rel = p.relative_to(base)
            if "__pycache__" in rel.parts or (rel.parts and rel.parts[0] in skip):
                continue
            files[f"{top}/{rel.as_posix()}"] = sha256(p)
    return files, loader, problems, versions


def python_digest(files):
    return hashlib.sha256("\n".join(
        f"{k} {files[k]}" for k in sorted(files)).encode()).hexdigest()


def python_part(interpreters, pin=None):
    """-> (record, problems): the Python side as every interpreter resolves
    it; they must agree.  pin (a jax version): every interpreter's jax AND
    jaxlib must be it (fix round 5; None = recorded only)."""
    rec, problems = {"interpreters": {}, "files": None, "digest": None,
                     "loader": None}, []
    for py in interpreters:
        files, loader, probs, vers = python_files(py)
        problems.extend(probs)
        d = python_digest(files) if files else None
        rec["interpreters"][py] = {"digest": d, "loader": loader,
                                   "n_files": len(files),
                                   "jax": vers.get("jax"),
                                   "jaxlib": vers.get("jaxlib")}
        if pin and (vers.get("jax") != pin or vers.get("jaxlib") != pin):
            problems.append(f"{py} has jax {vers.get('jax')} / jaxlib "
                            f"{vers.get('jaxlib')}, not the pin's {pin} "
                            f"(scripts/run_jax_tests.py PIN_DIR): a gate "
                            f"step measures on the pinned jax")
        if rec["files"] is None and files:
            rec.update(files=files, digest=d, loader=loader)
        elif files and d != rec["digest"]:
            problems.append(f"{py} resolves different metaljax Python files "
                            f"(loader {loader}, digest {d[:16]}) than "
                            f"{interpreters[0]} (loader {rec['loader']}, "
                            f"digest {(rec['digest'] or '?')[:16]})")
    return rec, problems


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _otool(flag, path):
    out = subprocess.run(["otool", flag, str(path)], capture_output=True,
                         text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"otool {flag} {path}: {out.stderr.strip()}")
    return out.stdout


def rpaths(path):
    return re.findall(r"cmd LC_RPATH\n\s+cmdsize \d+\n\s+path (.+?) \(offset",
                      _otool("-l", path))


def deps(path):
    """Load commands of `path` (its own install name excluded)."""
    lines = _otool("-L", path).splitlines()[1:]
    names = [l.strip().split(" (compatibility")[0] for l in lines if l.strip()]
    own = _otool("-D", path).splitlines()[1:]
    own = own[0].strip() if own else None
    return [n for n in names if n != own]


def _expand(rp, loader_dir, exe_dir):
    return (rp.replace("@loader_path", loader_dir)
              .replace("@executable_path", exe_dir))


def resolve(plugin, executable=None):
    """Static dyld-order resolution of every non-system image `plugin` pulls
    in.  -> (images [{name, path}], problems)."""
    executable = executable or os.path.realpath(sys.executable)
    exe_dir = os.path.dirname(executable)
    try:
        exe_rpaths = [(r, exe_dir) for r in rpaths(executable)]
    except RuntimeError:
        exe_rpaths = []
    images, problems, seen = [], [], set()

    def walk(img, chain):
        # chain: [(rpath, loader_dir)] of the image's loaders, nearest first
        own = [(r, os.path.dirname(img)) for r in rpaths(img)]
        search = own + chain
        for d in deps(img):
            if d.startswith(SYSTEM_PREFIXES):
                continue
            if d.startswith("@rpath/"):
                leaf = d[len("@rpath/"):]
                hit = None
                for rp, ldir in search + exe_rpaths:
                    cand = os.path.join(_expand(rp, ldir, exe_dir), leaf)
                    if os.path.isfile(cand):
                        hit = cand
                        break
                if hit is None:
                    problems.append(f"{os.path.basename(img)}: {d} resolves "
                                    f"nowhere (searched {len(search)} rpaths)")
                    continue
            elif d.startswith("@loader_path/"):
                hit = os.path.join(os.path.dirname(img), d[len("@loader_path/"):])
            elif d.startswith("@executable_path/"):
                hit = os.path.join(exe_dir, d[len("@executable_path/"):])
            else:
                hit = d
            hit = os.path.normpath(hit)
            if hit in seen:
                continue
            seen.add(hit)
            images.append({"name": os.path.basename(hit), "path": hit})
            if os.path.isfile(hit):
                walk(hit, own + chain)

    walk(plugin, [])
    return images, problems


PROBE = r"""
import ctypes, json, sys
h = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_LOCAL)
libc = ctypes.CDLL(None)
libc._dyld_image_count.restype = ctypes.c_uint32
libc._dyld_get_image_name.restype = ctypes.c_char_p
libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
names = [libc._dyld_get_image_name(i).decode()
         for i in range(libc._dyld_image_count())]
print(json.dumps(names))
"""


def probe(plugin, python=None):
    """dlopen `plugin` in a child; -> list of loaded image paths."""
    env = {k: v for k, v in os.environ.items()}
    out = subprocess.run([python or sys.executable, "-I", "-c", PROBE,
                          str(plugin)], capture_output=True, text=True,
                         timeout=300, env=env)
    if out.returncode != 0:
        raise RuntimeError(f"probe dlopen failed rc={out.returncode}: "
                           f"{out.stderr.strip()[-400:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def identity(plugin, do_probe=False, python=None, interpreters=None,
             py_files=None, binary_only=False, smoke=False, env_check=True,
             pytest=False):
    """-> dict with plugin / images / metallib digests, the Python side
    (python_part over `interpreters`, default [python or this one]; or the
    given {path: sha256} `py_files`, which verify-wheel takes from a wheel),
    the combined identity digest, the recorded environment and a list of
    problems (empty = a valid gate binary).  env_check=False leaves the
    inherited-variable verdict to the caller (run_jax_tests.py records the
    environment; jax_suite_diff.py judges it, knowing --smoke); the DYLD_*
    check is never skipped.  With do_probe, every interpreter dlopens the
    plugin.  With env_check and not smoke, every interpreter's jax / jaxlib
    must be the pin's (pin_version); pytest=True (the jax step) also refuses
    PYTEST_ADDOPTS / PYTEST_PLUGINS."""
    problems = []
    p = os.path.realpath(plugin)
    interps = list(interpreters or [python or sys.executable])
    rec = {"plugin": {"path": p}, "images": [], "metallib": None,
           "identity": None, "problems": problems, "probed": False,
           "python": None, "env": recorded_env()}
    if not os.path.isfile(p):
        problems.append(f"{plugin} does not exist")
        return rec
    if binary_only:              # freeze: the bundle's own self-check
        pyrec = None
    elif py_files is None:
        if env_check:
            problems.extend(refused_env(smoke=smoke, pytest=pytest))
        pin = None
        if env_check and not smoke:
            pin = pin_version()
            if pin is None:
                problems.append("cannot read the pin (scripts/run_jax_tests."
                                "py PIN_DIR): the interpreters' jax is "
                                "unchecked")
        pyrec, pyprob = python_part(interps, pin)
        problems.extend(pyprob)
    else:
        if env_check:
            problems.extend(refused_env(smoke=smoke, pytest=pytest))
        pyrec = {"interpreters": {}, "files": dict(py_files),
                 "digest": python_digest(py_files), "loader": None}
    rec["python"] = pyrec
    bundle = os.path.dirname(p)
    rec["bundle"] = bundle
    rec["plugin"]["sha256"] = sha256(p)
    if not os.path.basename(bundle).startswith("frozen-"):
        problems.append(
            f"{p} is not inside a frozen bundle (frozen-<tag>/): a single "
            f"frozen file loads the dev tree's MLX through its absolute rpath; "
            f"freeze it with `scripts/release/plugin_identity.py freeze`")
    for v in sorted(os.environ):
        if v.startswith("DYLD_"):
            problems.append(f"{v} is set ({os.environ[v]}): library lookup "
                            f"is not the bundle's")
    try:
        images, rproblems = resolve(p)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        problems.append(f"cannot resolve the plugin's libraries: {e}")
        return rec
    problems.extend(rproblems)
    libmlx = None
    for im in images:
        if os.path.isfile(im["path"]):
            im["sha256"] = sha256(im["path"])
        else:
            problems.append(f"{im['name']}: {im['path']} is missing")
        # realpath: a symlink inside the bundle pointing elsewhere is outside
        if not os.path.realpath(im["path"]).startswith(bundle + "/"):
            problems.append(f"{im['name']} resolves OUTSIDE the bundle: "
                            f"{im['path']} -> {os.path.realpath(im['path'])}")
        if im["name"].startswith("libmlx"):
            libmlx = im["path"]
    rec["images"] = images
    if libmlx is None:
        problems.append("the plugin does not load an MLX library (unexpected "
                        "link line)")
    else:
        ml = os.path.join(os.path.dirname(libmlx), "mlx.metallib")
        if os.path.isfile(ml):
            rec["metallib"] = {"path": ml, "sha256": sha256(ml)}
            if not os.path.realpath(ml).startswith(bundle + "/"):
                problems.append(f"mlx.metallib OUTSIDE the bundle: {ml}")
        else:
            problems.append(f"no mlx.metallib beside {libmlx}: MLX would fall "
                            f"back to its compiled-in METAL_PATH")
    if do_probe:
        want = {os.path.realpath(im["path"]) for im in images}
        names = {im["name"] for im in images}
        rec["probe_loaded"] = {}
        for py in interps:
            try:
                loaded = probe(p, py)
            except (RuntimeError, OSError, subprocess.SubprocessError,
                    ValueError) as e:
                problems.append(f"probe ({py}): {e}")
                continue
            # the non-system images dyld loaded under one of the plugin's
            # library names (a substitute -- DYLD_*, a planted copy -- shows
            # up here under another path)
            got = {os.path.realpath(n) for n in loaded
                   if not n.startswith(SYSTEM_PREFIXES)
                   and os.path.basename(n) in names}
            if got != want:
                problems.append(f"dlopen ({py}) loaded {sorted(got)}, static "
                                f"resolution says {sorted(want)}")
            rec["probe_loaded"][py] = sorted(got)
        rec["probed"] = not any(x.startswith(("probe (", "dlopen ("))
                                for x in problems)
    parts = [f"{PLUGIN_NAME} {rec['plugin']['sha256']}"]
    parts += [f"{im['name']} {im.get('sha256')}" for im in images]
    if rec["metallib"]:
        parts.append(f"mlx.metallib {rec['metallib']['sha256']}")
    files = (pyrec or {}).get("files") or {}
    if not files and not binary_only:
        problems.append("no metaljax Python files resolved: the loader the "
                        "step runs is unknown")
    parts += [f"py/{k} {files[k]}" for k in sorted(files)]
    rec["identity"] = hashlib.sha256("\n".join(parts).encode()).hexdigest()
    return rec


def tsv(rec):
    """plugin.txt columns after step/time: plugin path, plugin sha, identity,
    libmlx path, libmlx sha, metallib sha, Python digest, loader path, the
    recorded environment (JSON), and (fix round 5) the loader's sha256 and
    the step interpreters {path: {jax, jaxlib}} (JSON)."""
    mlx = next((i for i in rec["images"] if i["name"].startswith("libmlx")),
               {})
    py = rec.get("python") or {}
    interps = {k: {"jax": v.get("jax"), "jaxlib": v.get("jaxlib")}
               for k, v in (py.get("interpreters") or {}).items()}
    return "\t".join([rec["plugin"]["path"], rec["plugin"].get("sha256", ""),
                      rec.get("identity") or "", mlx.get("path", ""),
                      mlx.get("sha256", ""),
                      (rec.get("metallib") or {}).get("sha256", ""),
                      py.get("digest") or "", py.get("loader") or "",
                      json.dumps(rec.get("env") or {}, sort_keys=True),
                      loader_sha256(rec) or "",
                      json.dumps(interps, sort_keys=True)])


def freeze(built, tag, root):
    src = os.path.realpath(built)
    images, problems = resolve(src)
    if problems:
        sys.exit("freeze: " + "; ".join(problems))
    libmlx = next((i["path"] for i in images
                   if i["name"].startswith("libmlx")), None)
    if libmlx is None:
        sys.exit("freeze: the plugin loads no libmlx")
    # fix round 5: a bazel-bin plugin resolves libmlx through a _solib_*
    # directory of SYMLINKS that holds only the dylib; the metallib and
    # VENDOR_STAMP sit beside the REAL file (the vendored tree)
    libmlx = os.path.realpath(libmlx)
    ml = os.path.join(os.path.dirname(libmlx), "mlx.metallib")
    if not os.path.isfile(ml):
        sys.exit(f"freeze: no mlx.metallib beside {libmlx}")
    sha8 = sha256(src)[:8]
    dest = Path(root).expanduser() / f"frozen-{tag}-{sha8}"
    if dest.exists():
        sys.exit(f"freeze: {dest} exists (bundles are immutable)")
    (dest / "mlx" / "lib").mkdir(parents=True)
    shutil.copy2(src, dest / PLUGIN_NAME)
    for im in images:
        shutil.copy2(im["path"], dest / "mlx" / "lib" / im["name"])
    shutil.copy2(ml, dest / "mlx" / "lib" / "mlx.metallib")
    stamp = Path(libmlx).parent.parent / "VENDOR_STAMP"
    if stamp.is_file():
        shutil.copy2(stamp, dest / "mlx" / "VENDOR_STAMP")
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    man = [f"# frozen {time.strftime('%Y-%m-%d %H:%M:%S')} by "
           f"scripts/release/plugin_identity.py freeze",
           f"# plugin from {src}",
           f"# runtime from {os.path.dirname(libmlx)}"]
    man += [f"{sha256(p)}  {p.relative_to(dest)}" for p in files]
    (dest / "MANIFEST").write_text("\n".join(man) + "\n")
    for p in [*files, dest / "MANIFEST"]:
        p.chmod(0o444)
    rec = identity(dest / PLUGIN_NAME, binary_only=True)
    if rec["problems"]:
        sys.exit(f"freeze: {dest} does not verify: {rec['problems']}")
    print(dest / PLUGIN_NAME)
    return 0


def read_manifest(bundle):
    """-> ({relative path: sha256}, problems): the bundle's MANIFEST, each
    entry re-hashed, and every file of the bundle listed."""
    bundle = Path(bundle)
    man, problems = {}, []
    try:
        lines = (bundle / "MANIFEST").read_text().splitlines()
    except OSError as e:
        return {}, [f"{bundle}: no MANIFEST ({e})"]
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        sha, _, rel = line.partition("  ")
        man[rel.strip()] = sha.strip()
    for rel, sha in man.items():
        p = bundle / rel
        if not p.is_file():
            problems.append(f"MANIFEST lists {rel}, missing from {bundle}")
        elif sha256(p) != sha:
            problems.append(f"{bundle}/{rel} no longer matches its MANIFEST "
                            f"entry ({sha[:16]})")
    present = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*")
               if p.is_file() and p.name != "MANIFEST"}
    for rel in sorted(present - set(man)):
        problems.append(f"{bundle}/{rel} is not in the MANIFEST")
    return man, problems


def gate_identity(gate_dir):
    """-> (identity, python digest, problems) of a gate directory's
    plugin.txt: every step must have recorded the same identity."""
    p = Path(gate_dir) / "plugin.txt"
    try:
        rows = [l.split("\t") for l in p.read_text().splitlines() if l.strip()]
    except OSError as e:
        return None, None, [f"no gate record {p} ({e})"]
    problems = []
    if any(r[0].endswith("-end") for r in rows):
        problems.append(f"{p}: the measured binary changed during a step")
    ids = {(r + [""] * 13)[4] for r in rows}
    pys = {(r + [""] * 13)[8] for r in rows}
    if len(ids) != 1 or "" in ids:
        problems.append(f"{p}: {len(ids)} different identities "
                        f"{sorted(i[:16] for i in ids)}")
    if len(pys) != 1 or "" in pys:
        problems.append(f"{p}: {len(pys)} different Python digests (or none) "
                        f"{sorted(i[:16] for i in pys)}")
    return (next(iter(ids)) if len(ids) == 1 else None,
            next(iter(pys)) if len(pys) == 1 else None, problems)


ENTRY_POINTS = {"jax_plugins": {"metal": "jax_plugins.metal"}}


def _req_key(req):
    """'jax<0.12.1,>=0.12.0' / 'jax>=0.12.0,<0.12.1' -> ('jax',
    frozenset of specifiers); None for anything with a marker or extra."""
    m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*(?:\(([^)]*)\)|([^;\[]*))\s*$",
                 req)
    if not m:
        return None
    spec = (m.group(2) if m.group(2) is not None else m.group(3)) or ""
    return (m.group(1).lower().replace("_", "-"),
            frozenset(x.replace(" ", "") for x in spec.split(",") if x.strip()))


def wheel_tag(root=ROOT):
    """The tag hatch_build.py declares (build_data["tag"] = "..."), or None
    -- read, never hard-coded: it moved from macosx_14_0_arm64 to
    macosx_26_0_arm64 at 0.12.0a1."""
    try:
        text = (Path(root) / "hatch_build.py").read_text()
    except OSError:
        return None
    m = re.search(r'''build_data\["tag"\]\s*=\s*["']([^"']+)["']''', text)
    return m.group(1) if m else None


def dist_info_problems(wheel, zf, distinfo, root=ROOT):
    """Fix round 5: the wheel's dist-info is part of what installs and runs.
    entry_points.txt must be exactly the jax_plugins -> jax_plugins.metal
    registration (and pyproject.toml's); Requires-Dist jax / jaxlib must be
    pyproject.toml's ranges; WHEEL's Tag (and the file name's) must be the
    one hatch_build.py declares.  -> (problems, record)."""
    import configparser
    import tomllib
    problems, rec = [], {}
    try:
        pj = tomllib.loads((Path(root) / "pyproject.toml").read_text())
        proj = pj["project"]
    except (OSError, ValueError, KeyError) as e:
        return [f"cannot read {root}/pyproject.toml: {e}"], rec
    # entry points
    ep_name = distinfo.get("entry_points.txt")
    if ep_name is None:
        problems.append("the wheel has no entry_points.txt: jax would not "
                        "discover the plugin")
    else:
        cp = configparser.ConfigParser(delimiters=("=",))
        cp.optionxform = str
        try:
            cp.read_string(zf.read(ep_name).decode())
            got = {s: {k: v.strip() for k, v in cp[s].items()}
                   for s in cp.sections()}
        except (configparser.Error, UnicodeDecodeError) as e:
            got = {"<unparsable>": {"error": str(e)}}
        rec["entry_points"] = got
        want_pj = {k: dict(v) for k, v in
                   (proj.get("entry-points") or {}).items()}
        if got != ENTRY_POINTS or want_pj != ENTRY_POINTS:
            problems.append(f"entry_points.txt registers {got} (pyproject "
                            f"{want_pj}); want exactly {ENTRY_POINTS}")
    # Requires-Dist of jax / jaxlib
    md_name = distinfo.get("METADATA")
    want = {}
    for d in proj.get("dependencies") or []:
        k = _req_key(d)
        if k and k[0] in ("jax", "jaxlib"):
            want[k[0]] = k[1]
    got = {}
    if md_name is None:
        problems.append("the wheel has no METADATA")
    else:
        for line in zf.read(md_name).decode(errors="replace").splitlines():
            if line.startswith("Requires-Dist:"):
                k = _req_key(line.split(":", 1)[1])
                if k and k[0] in ("jax", "jaxlib"):
                    got.setdefault(k[0], set()).add(k[1])
    rec["requires"] = {k: sorted(map(sorted, v)) for k, v in got.items()}
    for dist in ("jax", "jaxlib"):
        if dist not in want:
            problems.append(f"pyproject.toml declares no {dist} range")
        elif got.get(dist) != {want[dist]}:
            problems.append(f"Requires-Dist {dist} is "
                            f"{sorted(map(sorted, got.get(dist, [])))}, "
                            f"pyproject.toml's is {sorted(want[dist])}")
    # the platform tag
    tag = wheel_tag(root)
    rec["tag_declared"] = tag
    wh_name = distinfo.get("WHEEL")
    tags = []
    if wh_name is not None:
        tags = [l.split(":", 1)[1].strip() for l in
                zf.read(wh_name).decode(errors="replace").splitlines()
                if l.startswith("Tag:")]
    rec["tags"] = tags
    if tag is None:
        problems.append("hatch_build.py declares no build_data['tag']")
    elif tags != [tag]:
        problems.append(f"WHEEL Tag {tags}, hatch_build.py declares {tag!r}")
    if tag and not Path(wheel).name.endswith(f"-{tag}.whl"):
        problems.append(f"the file name {Path(wheel).name} does not carry "
                        f"the tag {tag!r}")
    return problems, rec


def verify_wheel(wheel, bundle, gate_dir=None, want_identity=None):
    """-> record with problems (see the module docstring)."""
    import zipfile
    bundle = Path(bundle).resolve()
    if bundle.is_file():
        bundle = bundle.parent
    man, problems = read_manifest(bundle)
    rec = {"wheel": str(wheel), "wheel_sha256": None, "bundle": str(bundle),
           "binaries": {}, "python": None, "identity": None,
           "gate_identity": None, "problems": problems}
    try:
        rec["wheel_sha256"] = sha256(wheel)
        zf = zipfile.ZipFile(wheel)
    except (OSError, zipfile.BadZipFile) as e:
        problems.append(f"cannot read {wheel}: {e}")
        return rec
    names = [n for n in zf.namelist() if not n.endswith("/")]
    py_files, unexpected, distinfo = {}, [], {}
    for n in names:
        if ".dist-info/" in n.split("/", 1)[-1] or n.split("/")[0].endswith(
                ".dist-info"):
            distinfo[n.split("/", 1)[-1]] = n
            continue
        if n in WHEEL_BINARIES:
            continue
        top = n.split("/")
        if n.endswith(".py") and (n.startswith("jax_plugins/metal/") or (
                n.startswith("metaljax/") and top[1] != "lib")):
            py_files[n] = hashlib.sha256(zf.read(n)).hexdigest()
        else:
            unexpected.append(n)
    if unexpected:
        problems.append(f"the wheel carries files outside the gated set: "
                        f"{unexpected[:8]}")
    for wpath, mpath in WHEEL_BINARIES.items():
        want = man.get(mpath)
        got = (hashlib.sha256(zf.read(wpath)).hexdigest()
               if wpath in names else None)
        rec["binaries"][wpath] = {"wheel": got, "manifest": want}
        if want is None and got is None and mpath == "mlx/VENDOR_STAMP":
            continue                 # provenance stamp: optional on both sides
        if got is None:
            problems.append(f"the wheel lacks {wpath}")
        elif want is None:
            problems.append(f"the bundle's MANIFEST has no {mpath}")
        elif got != want:
            problems.append(f"{wpath} in the wheel ({got[:16]}) != the "
                            f"bundle's {mpath} ({want[:16]}): the wheel does "
                            f"not carry the gated bytes")
    rec["python"] = {"files": py_files, "digest": python_digest(py_files)}
    dprob, rec["dist_info"] = dist_info_problems(wheel, zf, distinfo)
    problems.extend(dprob)
    if gate_dir:
        gid, gpy, gprob = gate_identity(gate_dir)
        problems.extend(gprob)
        if gpy and gpy != rec["python"]["digest"]:
            problems.append(f"the wheel's Python files (digest "
                            f"{rec['python']['digest'][:16]}) are not the ones "
                            f"the gate's steps imported ({gpy[:16]})")
        want_identity = want_identity or gid
    if not want_identity:
        problems.append("no gate identity to compare with (--gate-dir or "
                        "--identity)")
    # the identity of (the bundle's binaries + the wheel's Python files)
    ident = identity(bundle / PLUGIN_NAME, py_files=py_files)
    problems.extend(f"bundle: {p}" for p in ident["problems"])
    rec["identity"] = ident["identity"]
    rec["gate_identity"] = want_identity
    if want_identity and ident["identity"] != want_identity:
        problems.append(f"identity of the bundle's binaries + the wheel's "
                        f"Python files {(ident['identity'] or '?')[:16]} != "
                        f"the gate's {want_identity[:16]}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("plugin")
    c.add_argument("--probe", action="store_true")
    c.add_argument("--python", default=None,
                   help="interpreter for the dlopen probe (default: this one)")
    c.add_argument("--interpreter", action="append", default=None,
                   help="interpreter whose resolution of the metaljax Python "
                        "packages is part of the identity (repeatable; "
                        "default: --python, else this one)")
    c.add_argument("--json", default=None)
    c.add_argument("--tsv", action="store_true")
    c.add_argument("--smoke", action="store_true",
                   help="a smoke gate: the gate-reference families "
                        "(TEXMO_*, MODEL_*, ...) may be inherited (recorded)")
    c.add_argument("--pytest", action="store_true",
                   help="the jax step: PYTEST_ADDOPTS / PYTEST_PLUGINS are "
                        "refused too")
    f = sub.add_parser("freeze")
    f.add_argument("built")
    f.add_argument("--tag", required=True)
    f.add_argument("--root", default="~/.cache/metaljax-bench")
    v = sub.add_parser("verify-wheel")
    v.add_argument("wheel")
    v.add_argument("--bundle", required=True)
    v.add_argument("--gate-dir", default=None)
    v.add_argument("--identity", default=None)
    v.add_argument("--json", default=None)
    ns = ap.parse_args()
    if ns.cmd == "freeze":
        return freeze(ns.built, ns.tag, ns.root)
    if ns.cmd == "verify-wheel":
        rec = verify_wheel(ns.wheel, ns.bundle, ns.gate_dir, ns.identity)
        if ns.json:
            Path(ns.json).write_text(json.dumps(rec, indent=1) + "\n")
        for w, b in rec["binaries"].items():
            print(f"  {w:48s} wheel {(b['wheel'] or '-')[:16]}  "
                  f"manifest {(b['manifest'] or '-')[:16]}")
        for k, s in sorted((rec["python"] or {}).get("files", {}).items()):
            print(f"  {k:48s} {s[:16]}")
        print(f"wheel {rec['wheel_sha256']}\nidentity (bundle binaries + "
              f"wheel Python) {rec['identity']}\ngate identity "
              f"{rec['gate_identity']}")
        for p in rec["problems"]:
            print(f"verify-wheel: {p}", file=sys.stderr)
        print("verify-wheel: " + ("FAIL" if rec["problems"] else
                                  "OK -- the wheel carries the gated bytes"))
        return 2 if rec["problems"] else 0
    rec = identity(ns.plugin, ns.probe, ns.python, ns.interpreter,
                   smoke=ns.smoke, pytest=ns.pytest)
    if ns.json:
        Path(ns.json).write_text(json.dumps(rec, indent=1) + "\n")
    if ns.tsv:
        print(tsv(rec))
    elif not ns.json:
        print(json.dumps(rec, indent=1))
    for p in rec["problems"]:
        print(f"plugin_identity: {p}", file=sys.stderr)
    return 2 if rec["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
