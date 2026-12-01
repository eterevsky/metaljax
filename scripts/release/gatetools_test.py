"""Self-test of the release-gate tooling (no GPU, no jax test is run).

    .venv/bin/python -m pytest scripts/release/gatetools_test.py -q

Drives scripts/run_jax_tests.py over synthetic pinned trees (plain pytest /
unittest files whose behaviour an environment variable switches; the trees
are named like the pin, jax-v0.12.1/tests, with a jax/version.py) and
judges each run with scripts/release/jax_suite_diff.py, covering the verdict
rules a release gate depends on:

  * node ids with spaces (the fix-round-2 truncation bug); FIXED only for an
    id whose own report PASSED; coverage lost when tests turn into skips or
    a file collects nothing; whitelist ids that name no test; truncated logs;
  * (fix round 3) unittest `self.subTest` failures -- a parent whose own
    report says PASSED is a FAILED test: a new one, a swap within a file, a
    whitelisted failure moving into a subtest, failures.txt;
  * whitelist classes: UNCLASSIFIED entries, ACCEPTED-REGRESSION, bogus and
    duplicate entries; --emit-whitelist refusing REGRESSION / INCOMPLETE /
    smoke runs, exiting 0 on success, recording an accepted coverage drop;
    --bootstrap writing UNCLASSIFIED entries that cannot pass;
  * identity and environment: an inherited METALJAX_MATMUL_PRECISION, a run
    of another tree or another jax, a loader change between / during steps
    (gatelib.sh against a real frozen bundle when one is available:
    $MJ_TEST_BUNDLE, default the gate-tooling dry-run bundle -- skipped
    otherwise), summary.py refusing a jax record of another identity and
    reporting REGRESSION-ACCEPTED;
  * (fix round 4) subtest SKIPS (coverage lost; a whitelisted subtest
    failure that is now skipped is not FIXED); the closed class vocabulary
    (near-misses of ACCEPTED-REGRESSION / UNCLASSIFIED never pass); the
    verdict reference pinned to the pin's own whitelist + baseline (an older
    same-pin copy, a lowered baseline); --emit-whitelist / --bootstrap
    writing only the pair they judged against; the refused environment
    families (DYLD_*, JAX_PLATFORMS, TEXMO_* / MODEL_* / JAX_SUITE_* /
    CHECK_TOL outside smoke); the texmo report (truncated correctness run,
    a reduced suite, a killed / stale / foreign sweep, inherited tolerances)
    and the model report (records of another identity, a CPU leg run on
    metal, missing CPU legs, MODEL_REGRESS_FAIL); summary.py refusing a jax
    record judged against another whitelist and texmo / model records of
    another identity.
  * (fix round 5) run_gates.sh carrying summary.py's verdict (a partial
    batch never reads clean; a gate directory of another identity is
    refused); the jax reference pinned by CONTENT (an uncommitted edit of
    the whitelist / baseline is INCOMPLETE, the rm + --bootstrap route is
    refused); --emit-whitelist keeping skipped-now entries; a failed
    verify-wheel leaving no *.whl; RELEASING.md's upload steps naming one
    verified file; the loader each measured process ran (its own stamp);
    the model ledger column pinned by name and by content; the step
    interpreters' jax / jaxlib; every JAX_* / XLA_* and the jax step's
    PYTEST_ADDOPTS / PYTEST_PLUGINS refused; the owner-checked lock;
    verify-wheel's dist-info checks; the texmo sweep under the gate
    directory (never over a tracked file); freeze through a bazel _solib
    symlink.
  * (release prep 0.12.0) the one-hold overnight run: final_run.sh's
    METALJAX_GATE_LOCK switch under an outer hold; run_gates.sh exporting
    GATE_DATE / RELEASE_GATE_DIR (a run across midnight); summary.py not
    reading gatelib's own exports as an environment difference; the
    big-memory rows' driver (scripts/model_bench/stage_c3.sh: every row's
    0.11.9 envelope, order and interpreter, inside one outer hold; a cell
    without a number fails it; its refusals) and the one-hold driver
    (scripts/release/rc_gate_run.sh: one hold, refusals, the tree moving,
    a TERM while waiting, an abort that waits for the phase's process
    group, an orphaned grandchild; and the real stage_c3.sh + mem_guard.sh
    under it never freeing a loaded model) -- with stub interpreters /
    phases, a TEST lock directory and a stub vm_stat, sysctl, sleep, pmset,
    caffeinate, top and bazel on PATH; nothing here loads a model or
    touches /tmp/metaljax-bench.lock.
  * (2026-11-30) the RUN-ANYWAY pass and the helper table: the second pass
    never moves the normal pass's records or the headline; mj_run_anyway
    admits only the listed gate of a listed id and leaves in-test device
    questions true (a "cpu" device tag fails these cases); a listed id that
    fails (new / whitelisted with a class / UNCLASSIFIED), is skipped for
    another reason, is not collected, is run upstream now, or touches no
    Metal device; missing or unreadable second-pass records; the list's
    annotation form and its committed reference; --emit-run-anyway dropping
    gone / upstream-run ids and refusing failures and skips; the helper
    table injecting exactly its modules (never one the installed jax has,
    never writing bytecode into the tree) and the diff requiring the run's
    record to be the committed table's; --filter naming a file exactly; and
    with neither list nor table, the diff's report and record on the 0.12.0
    release run byte-identical to the pre-feature diff's.
  * (2026-12-01) a run whose preflight.txt names a package the baseline
    was made with (hypothesis: state_test.py collected tests) is
    INCOMPLETE, naming it; against a baseline made without it, the same
    run is judged on its own merits.
  * no developer-tools shim: every environment handed to a script (and
    this process's own PATH) finds the real git and otool (resolved once,
    at import) before /usr/bin's xcrun shims.
The jax cases run the runner and the diff from a COPY of this tree's
scripts (a "gate root", a git repository since fix round 5), whose
notes/data/pinned-<pin>-*.{txt,csv} each case installs AND COMMITS -- the
diff accepts no other reference outside --smoke, and only the committed
content.  The
measured-binary identity is faked in run.json for the runner cases (the
real one needs a frozen plugin bundle; the gatelib cases use one).  The
texmo / model report cases use this tree's tracked anchors and synthetic
logs / records.
"""

import atexit
import csv
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
GATELIB = ROOT / "scripts" / "release" / "gatelib.sh"
TEXMO_REPORT = ROOT / "scripts" / "release" / "texmo_gate_report.py"
MODEL_REPORT = ROOT / "scripts" / "release" / "model_gate_report.py"
TEXMO_SH = ROOT / "scripts" / "release" / "texmo_gate.sh"
BUNDLE = Path(os.environ.get(
    "MJ_TEST_BUNDLE",
    Path.home() / ".cache/metaljax-bench/logs/jax0120/gatetools/round2/"
    "frozen-j012-merge15-69d44675/libmetal_pjrt_native.dylib"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- the real developer tools ----------------------------------------------
# On macOS /usr/bin/git and /usr/bin/otool (with python3, make, clang, ...:
# hard links of ONE binary) are developer-tools shims: each looks its tool up
# through xcrun, and when that lookup fails it asks macOS to install the
# Command Line Tools -- a dialog on the owner's screen (2026-11-22: a /usr/bin
# shim, most plausibly rc_gate_run.sh's git, under SDKROOT=/x in a scratch
# HOME / TMPDIR).  The scripts under test run two of them through PATH: git
# (gatelib, rc_gate_run, run_gates, stage_c3, c3_lock, build_native_wheel,
# run_jax_tests, summary, plugin_identity) and otool (plugin_identity).  So
# the real binaries are resolved ONCE, here at import, before anything in
# this process runs git, and _TOOL_DIR holds `git` and `otool` as symlinks to
# them (the same process, pid and exit status as the shim's exec).  _TOOL_DIR
# goes first on this process's own PATH and on every PATH the tests build;
# the test process's own git calls run REAL_GIT by its path.  One difference
# from the shim: the shim exports SDKROOT, CPATH, LIBRARY_PATH and MANPATH to
# the tool's own children (hooks, aliases); the scripts' git calls start none.
# LIMIT: a script under test that starts running another /usr/bin developer
# tool through PATH must add it to _DEV_TOOLS (the hook checks only these).
_DEV_TOOLS = ("git", "otool")
_XCODE_VARS = ("DEVELOPER_DIR", "SDKROOT", "TOOLCHAINS")
_PYBIN = os.path.realpath(sys.executable)
# per tool: the probes that show it works (and, run through a symlink, that
# it behaves as when run by its own path)
_PROBES = {"git": (("--version",), ("--exec-path",)),
           "otool": (("-L", _PYBIN),)}


def _shim_stats():
    out = set()
    for p in ("/usr/bin/git", "/usr/bin/xcrun"):
        try:
            st = os.stat(p)
        except OSError:
            continue
        out.add((st.st_dev, st.st_ino))
    return out


_SHIM_STATS = _shim_stats() if sys.platform == "darwin" else set()


def _is_dev_shim(path):
    """A developer-tools shim (macOS): a lookup that can fail -- a tool that
    resolves into /usr/bin, or another hard link of the shim binary."""
    if sys.platform != "darwin":
        return False
    if os.path.dirname(os.path.realpath(path)) == "/usr/bin":
        return True
    try:
        st = os.stat(path)
    except OSError:
        return False
    return (st.st_dev, st.st_ino) in _SHIM_STATS


def _runs_dev_shim(path, name):
    """`path` (the `name` a child would run) is a shim, or a script that runs
    one (it names /usr/bin/<name>, or xcrun)."""
    if _is_dev_shim(path):
        return True
    if sys.platform != "darwin":
        return False
    try:
        with open(path, "rb") as f:
            if f.read(2) != b"#!":
                return False
            text = f.read(65536).decode("utf-8", "replace")
    except OSError:
        return False
    return f"/usr/bin/{name}" in text or "xcrun" in text


def _run_out(cmd, env=None):
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True,
                           text=True, timeout=60, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None


def _git_version(path, env=None):
    out = _run_out([path, "--version"], env)
    return out if out and out.startswith("git version") else None


def _probe(name, path):
    """The probes' outputs, or None when one fails."""
    outs = tuple(_run_out([path, *args]) for args in _PROBES[name])
    if None in outs or (name == "git" and not outs[0].startswith("git ")):
        return None
    return outs


def _lookup_env():
    """The environment of the lookups at import: this process's, without the
    variables that steer (and can break) an xcrun lookup, with the account's
    own HOME."""
    env = {k: v for k, v in os.environ.items() if k not in _XCODE_VARS}
    try:
        import pwd
        env["HOME"] = pwd.getpwuid(os.getuid()).pw_dir
    except (ImportError, KeyError, OSError):
        pass
    return env


def _tool_candidates(name, path_dirs):
    # the active developer directory (xcode-select is no shim); only when it
    # names an existing directory, xcrun's own answer -- the binary the shim
    # would exec -- then that directory's usual places; then PATH (a machine
    # without the developer tools, or whose tool is no shim).  Without a
    # developer directory xcrun is never run: its lookup could only fail.
    env = _lookup_env()
    sel = shutil.which("xcode-select")
    dev = _run_out([sel, "-p"], env) if sel else None
    if dev and os.path.isdir(dev):
        xcrun = shutil.which("xcrun")
        found = _run_out([xcrun, "-f", name], env) if xcrun else None
        if found:
            yield found
        yield os.path.join(dev, "usr", "bin", name)
        yield os.path.join(dev, "Toolchains", "XcodeDefault.xctoolchain",
                           "usr", "bin", name)
    for d in path_dirs:
        yield os.path.join(d, name)


def _resolve_tool(name, path_dirs):
    for c in _tool_candidates(name, path_dirs):
        # the shim test comes first: a shim is never run
        if os.path.isabs(c) and os.path.isfile(c) and os.access(c, os.X_OK) \
                and not _runs_dev_shim(c, name) and _probe(name, c):
            return c
    return None


def _resolve_tools():
    path_dirs = os.environ.get("PATH", os.defpath).split(os.pathsep)
    tools = {}
    for name in _DEV_TOOLS:
        real = _resolve_tool(name, path_dirs)
        if real is not None:
            tools[name] = real
        elif name == "git" or os.path.exists(f"/usr/bin/{name}"):
            raise RuntimeError(
                f"gatetools_test: no {name} outside the /usr/bin developer "
                f"shims (xcode-select -p, xcrun -f {name}, PATH)")
    return tools


def _make_tool_dir(tools):
    d = Path(tempfile.mkdtemp(prefix="gatetools-devtools-"))
    atexit.register(shutil.rmtree, d, True)
    for name, real in tools.items():
        link = d / name
        os.symlink(real, link)
        if _probe(name, link) != _probe(name, real):
            # a tool that behaves by the path it was run by: a wrapper that
            # execs the real one instead
            link.unlink()
            link.write_text(f'#!/bin/sh\nexec {shlex.quote(real)} "$@"\n')
            link.chmod(0o755)
    return str(d)


REAL_TOOLS = _resolve_tools()
REAL_GIT = os.path.realpath(REAL_TOOLS["git"])
_TOOL_DIR = _make_tool_dir(REAL_TOOLS)


def _real_tools_first(path):
    """`path` (a PATH value) with _TOOL_DIR in front (once)."""
    if path.split(os.pathsep, 1)[0] == _TOOL_DIR:
        return path
    return f"{_TOOL_DIR}{os.pathsep}{path}"


# this process's own PATH too: the modules loaded below (run_jax_tests'
# main_checkout_root at import, plugin_identity) and the children given no
# env= find the real tools
os.environ["PATH"] = _real_tools_first(os.environ.get("PATH", os.defpath))


def _env_tools(env):
    """{tool: what a child given `env` runs} (resolved, never executed)."""
    return {n: shutil.which(n, path=env.get("PATH", os.defpath))
            for n in _DEV_TOOLS}


class _ShimCheckedPopen(subprocess.Popen):
    """Every child process this module starts (env= given, or this process's
    own): its git and otool are no developer shims -- refused BEFORE
    anything is executed."""
    def __init__(self, args, *a, **kw):
        env = kw.get("env")
        for name, found in _env_tools(os.environ if env is None
                                      else env).items():
            assert found is None or not _runs_dev_shim(found, name), (
                f"a child environment finds {name} at {found} (a developer "
                f"shim): build it with _clean_env / _env; args={args!r}")
        super().__init__(args, *a, **kw)


@pytest.fixture(scope="session", autouse=True)
def _no_dev_shim_tools():
    orig = subprocess.Popen
    subprocess.Popen = _ShimCheckedPopen
    try:
        yield
    finally:
        subprocess.Popen = orig


R = _load("run_jax_tests", ROOT / "scripts" / "run_jax_tests.py")
PI = _load("plugin_identity", ROOT / "scripts" / "release" /
           "plugin_identity.py")
PIN = R.PIN_DIR                                  # "jax-v0.12.1"
PIN_VERSION = PIN.removeprefix("jax-v")
KNOWN = "harness [synthetic]: a fixture failure"


# ---- the gate root: a copy of this tree's scripts, so that the pin's own
# notes/data/pinned-<pin>-* files can be installed per case
def _git(root, *args):
    r = subprocess.run([REAL_GIT, "-C", str(root), "-c", "user.name=gatetools",
                        "-c", "user.email=gatetools@invalid",
                        "-c", "commit.gpgsign=false", *args],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _commit_all(root, msg="gatetools"):
    _git(root, "add", "-A")
    if _git(root, "status", "--porcelain").strip():
        _git(root, "commit", "-q", "-m", msg)


def _make_gateroot(base):
    root = base / "gateroot"
    (root / "scripts" / "release").mkdir(parents=True)
    (root / "scripts" / "model_bench").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "run_jax_tests.py", root / "scripts")
    shutil.copy(ROOT / "scripts" / "model_bench" / "compare_tokens.py",
                root / "scripts" / "model_bench")
    shutil.copytree(ROOT / "scripts" / "pytest_plugin",
                    root / "scripts" / "pytest_plugin",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for f in (ROOT / "scripts" / "release").iterdir():
        if f.is_file():
            shutil.copy(f, root / "scripts" / "release")
    shutil.copy(ROOT / "pyproject.toml", root)
    shutil.copy(ROOT / "hatch_build.py", root)
    (root / "notes" / "data").mkdir(parents=True)
    # fix round 5: references are pinned by CONTENT (git HEAD)
    _git(root, "init", "-q")
    _commit_all(root, "gate root")
    return root


@pytest.fixture(scope="session")
def groot(tmp_path_factory):
    return _make_gateroot(tmp_path_factory.mktemp("groot"))


def _paths(root):
    return (root / "scripts" / "run_jax_tests.py",
            root / "scripts" / "release" / "jax_suite_diff.py",
            root / "scripts" / "release" / "summary.py",
            root / "notes" / "data" / f"pinned-{PIN_VERSION}-failures.txt",
            root / "notes" / "data" / f"pinned-{PIN_VERSION}-counts.csv")

SPACED_A = "test_map_(2, 3)_P('x', 'y')"
SPACED_B = "test_map_(2, 3)_P(None, 'y')"

ALPHA = '''
import os, unittest, pytest
MODE = os.environ.get("FAKE_MODE", "base")
if MODE == "nocollect":
    pytest.skip("collects nothing now", allow_module_level=True)

class Spaced(unittest.TestCase):
    pass

def _mk(name, should_fail):
    def t(self):
        if MODE == "skipall":
            self.skipTest("all skipped now")
        if should_fail():
            self.fail("boom - with a dash")
    t.__name__ = name
    setattr(Spaced, name, t)

_mk(%(a)r, lambda: MODE != "fixa")                 # whitelisted failure
_mk(%(b)r, lambda: MODE == "siblingfail")          # its spaced sibling
for i in range(3):
    _mk("test_plain%%d" %% i, lambda: False)

def test_sub(subtests):
    for i in range(2):
        with subtests.test(msg="m sg", i=i):
            assert not (MODE == "subfail" and i == 1)
''' % {"a": SPACED_A, "b": SPACED_B}

BETA = '''
def test_one():
    pass
'''

# unittest self.subTest -- what jax's absltest files use.  Under pytest 9.1.1
# a failing subtest leaves the parent's own report PASSED.
SUB = '''
import os, unittest
MODE = os.environ.get("FAKE_MODE", "base")

class Sub(unittest.TestCase):
    def test_x(self):            # whitelisted: one failing subtest in base
        for i in range(3):
            with self.subTest(i=i):
                if MODE == "xskip" and i == 1:     # the failing one skips
                    self.skipTest("the failing iteration is skipped now")
                self.assertFalse(i == 1 and MODE not in ("subswap", "fixx"))
    def test_y(self):
        for i in range(3):
            with self.subTest(i=i):
                if MODE == "subskipall":           # every iteration skips
                    self.skipTest("sub skipped")
                self.assertFalse(i == 2 and MODE == "subswap")
    def test_z(self):
        for i in range(2):
            with self.subTest(i=i):
                self.assertFalse(i == 0 and MODE == "subnew")
    def test_direct(self):       # whitelisted direct failure ...
        if MODE == "moveinto":   # ... that moves into a subtest
            with self.subTest(k=1):
                self.fail("now inside a subtest")
        else:
            self.fail("direct")
'''


REFUSED_PREFIXES = ("METALJAX_", "MJDBG_", "MLX_", "DYLD_", "TEXMO_",
                    "MODEL_", "BENCH_", "JAX_", "XLA_", "KERAS_", "MAXTEXT_")
REFUSED_NAMES = ("CHECK_TOL", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "MJ_PY")


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(REFUSED_PREFIXES) and k not in REFUSED_NAMES}
    env["PATH"] = _real_tools_first(env.get("PATH", os.defpath))
    env.update(extra)
    return env


def _make_tree(base, name, files):
    tree = base / name / "tests"
    tree.mkdir(parents=True)
    (tree.parent / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\nfilterwarnings = ['error']\n")
    (tree.parent / "jax").mkdir()
    (tree.parent / "jax" / "version.py").write_text(
        f'_version = "{name.removeprefix("jax-v")}"\n')
    for fname, text in files.items():
        (tree / fname).write_text(text)
    return tree


def _run(tree, out, mode, ident="feedface" * 8, root=None, loader_sha=None,
         **env_extra):
    env = _clean_env(FAKE_MODE=mode, **env_extra)
    runner = _paths(root or _GROOT[0])[0]
    r = subprocess.run([sys.executable, str(runner), str(out), "--tests",
                        str(tree), "--python", sys.executable],
                       capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    # fake the measured binary (run.json would record the frozen bundle's);
    # the identity's loader hash is the one the pytest processes stamped
    # (their own loader) unless the case names another
    meta = json.loads((out / "run.json").read_text())
    stamps = [json.loads(f.read_text()).get("loader") or {}
              for f in sorted(out.glob("*.outcomes.json"))]
    lsha = loader_sha or next((x.get("sha256") for x in stamps
                               if x.get("sha256")), "cd" * 32)
    rec = {"identity": ident, "problems": [], "images": [], "metallib": None,
           "python": {"digest": "ab" * 32, "loader": "/fake/loader.py",
                      "files": {"jax_plugins/metal/__init__.py": lsha}}}
    meta.update(metaljax_plugin_path="/fake/frozen-x/libmetal_pjrt_native.dylib",
                metaljax_plugin_sha256="0" * 64, plugin_identity=rec,
                plugin_identity_end=rec)
    (out / "run.json").write_text(json.dumps(meta))
    return out


_GROOT = []          # the session's gate root (set by the fixtures)


def _install(wl, counts=None):
    """Make `wl` (+ its sibling csv, or `counts`) the pin's own whitelist +
    baseline in the gate root; wl=None removes them."""
    _, _, _, dwl, dcounts = _paths(_GROOT[0])
    if wl is None:
        dwl.unlink(missing_ok=True)
        dcounts.unlink(missing_ok=True)
        _commit_all(_GROOT[0], "remove the pair")
        return
    if Path(wl).resolve() != dwl.resolve():
        shutil.copy(wl, dwl)
    src = Path(counts) if counts else Path(wl).with_name(
        Path(wl).name.replace("-failures.txt", "-counts.csv"))
    if src.exists() and src.resolve() != dcounts.resolve():
        shutil.copy(src, dcounts)
    elif not src.exists():
        dcounts.unlink(missing_ok=True)
    _commit_all(_GROOT[0], "install the pair")      # reviewed and committed


def _diff(run, wl, *extra, counts=None, explicit=False, install=True):
    """The diff from the gate root.  By default `wl` (+ counts) is installed
    as the pin's own pair and judged with the defaults; explicit=True passes
    --whitelist / --counts instead (the reference-pinning cases)."""
    diff = _paths(_GROOT[0])[1]
    name = Path(wl).stem if wl else "default"
    js = run.parent / (run.name + "-" + name + ".json")
    js.unlink(missing_ok=True)
    args = [sys.executable, str(diff), str(run), "--json", str(js), *extra]
    if explicit:
        args += ["--whitelist", str(wl)]
        if counts:
            args += ["--counts", str(counts)]
    elif install and wl is not None:
        _install(wl, counts)
    r = subprocess.run(args, capture_output=True, text=True,
                       env=_clean_env(), timeout=600)
    rec = json.loads(js.read_text()) if js.exists() else {}
    return r.returncode, rec, r.stdout + r.stderr


def _baseline_rows(run):
    """The per-file baseline AS THE CODE UNDER TEST DEFINES IT (its
    outcomes loader's test-level counts when it has them, else pytest's
    report counts) -- so each case below fails on older code for the hole
    it covers, not for a baseline format change."""
    rows = []
    for rel in (run / "selection.txt").read_text().split():
        o = R.load_outcomes(run / R.outcomes_name(rel))
        tc = (o or {}).get("test_counts")
        if tc is None:
            c = R.parse_pytest_output(
                (run / R.log_name(rel)).read_text())["counts"]
            ex = c["passed"] + c["failed"] + c["xfailed"] + c["xpassed"]
            tc = {"collected": ex + c["skipped"], "executed": ex,
                  **{k: c[k] for k in ("passed", "failed", "skipped",
                                       "errors", "xfailed", "xpassed")}}
        rows.append({"file": rel, **tc})
    return rows


def _write_wl(path, prefix, entries, rows):
    """A hand-written whitelist: entries = [(key, annotation)]."""
    path.write_text("# synthetic whitelist\n" + "".join(
        f"{k}  # {note}\n" for k, note in entries))
    fields = ["file"] + [k for k in R.TEST_COUNT_FIELDS if k in rows[0]]
    cp = path.with_name(path.name.replace("-failures.txt", "-counts.csv"))
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    return path


@pytest.fixture(scope="module")
def setup(tmp_path_factory, groot):
    _GROOT[:] = [groot]
    base = tmp_path_factory.mktemp("gate")
    tree = _make_tree(base, PIN, {"alpha_test.py": ALPHA,
                                  "beta_test.py": BETA})
    run0 = _run(tree, base / "run-base", "base")
    prefix = f"{PIN}/tests"
    wl = _write_wl(base / "pinned-FAKE-failures.txt", prefix,
                   [(f"{prefix}/alpha_test.py::Spaced::{SPACED_A}", KNOWN)],
                   _baseline_rows(run0))
    return base, tree, wl


@pytest.fixture(scope="module")
def subsetup(tmp_path_factory, groot):
    _GROOT[:] = [groot]
    base = tmp_path_factory.mktemp("subgate")
    tree = _make_tree(base, PIN, {"sub_test.py": SUB, "beta_test.py": BETA})
    run0 = _run(tree, base / "run-base", "base")
    prefix = f"{PIN}/tests"
    wl = _write_wl(base / "pinned-SUB-failures.txt", prefix,
                   [(f"{prefix}/sub_test.py::Sub::test_x", KNOWN),
                    (f"{prefix}/sub_test.py::Sub::test_direct", KNOWN)],
                   _baseline_rows(run0))
    return base, tree, wl


def _id(test, f="alpha_test.py"):
    return f"{PIN}/tests/{f}::{test}"


# ---- parsing / accounting ------------------------------------------------

def test_parse_spaced_ids_and_subfailed():
    text = "\n".join([
        f"FAILED jax-v/tests/a_test.py::T::{SPACED_A} - AssertionError: x - y",
        f"FAILED jax-v/tests/a_test.py::T::{SPACED_B}",
        "SUBFAILED[m sg] (i=1) jax-v/tests/a_test.py::test_sub - assert 1",
        "FAILED jax-v/tests/a_test.py::test_sub - contains 1 failed subtest",
        "ERROR jax-v/tests/b_test.py",
        "ERROR jax-v/tests/c_test.py::T::test_x - RuntimeError: td",
        "4 failed, 2 passed, 2 errors in 0.10s",
    ])
    p = R.parse_pytest_output(text)
    assert p["failed_ids"] == [f"jax-v/tests/a_test.py::T::{SPACED_A}",
                               f"jax-v/tests/a_test.py::T::{SPACED_B}",
                               "jax-v/tests/a_test.py::test_sub"]
    assert p["n_subfailed"] == 1
    assert p["error_ids"] == ["jax-v/tests/b_test.py",
                              "jax-v/tests/c_test.py::T::test_x"]
    assert p["counts"]["failed"] == 4 and p["complete"]


def test_baseline_pass_and_ids_whole(setup):
    base, tree, wl = setup
    rc, rec, out = _diff(base / "run-base", wl)
    assert (rc, rec["status"]) == (0, "PASS"), out


def test_spaced_sibling_failure_is_regression(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-sibling", "siblingfail")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["new_failures"] == [_id(f"Spaced::{SPACED_B}")]


def test_fixed_only_when_passed(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-fixa", "fixa")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert rec["fixed"] == [_id(f"Spaced::{SPACED_A}")]


def test_all_skipped_is_coverage_lost_not_fixed(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-skipall", "skipall")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["fixed"] == [] and rec["coverage_lost"], out


def test_collects_nothing_is_regression(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-nocollect", "nocollect")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["fixed"] == [], out


def test_subtests_fixture_failure_is_regression(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-subfail", "subfail")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["new_failures"] == [_id("test_sub")]


def test_truncated_whitelist_id_is_not_pass(setup):
    base, tree, wl = setup
    bad = base / "trunc-failures.txt"
    trunc = _id(f"Spaced::{SPACED_A.split(' ')[0]}")
    bad.write_text(wl.read_text().replace(_id(f"Spaced::{SPACED_A}"), trunc))
    shutil.copy(wl.with_name("pinned-FAKE-counts.csv"),
                base / "trunc-counts.csv")
    rc, rec, out = _diff(base / "run-base", bad)
    assert rc != 0 and rec["status"] != "PASS", out
    assert trunc in rec["unresolved_whitelist_ids"]


def test_truncated_log_and_missing_outcomes_incomplete(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-trunc", "base")
    log = run / "beta_test.log"
    log.write_text(log.read_text().splitlines()[0] + "\n")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    run2 = _run(tree, base / "run-nooutc", "base")
    (run2 / "beta_test.outcomes.json").unlink()
    rc, rec, out = _diff(run2, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


def test_identity_change_during_run_incomplete(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-ident", "base")
    meta = json.loads((run / "run.json").read_text())
    meta["plugin_identity_end"] = dict(meta["plugin_identity"],
                                       identity="0" * 64)
    (run / "run.json").write_text(json.dumps(meta))
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


def test_counts_baseline_matches_runner_columns(setup):
    base, tree, wl = setup
    rows = list(csv.DictReader(
        l for l in open(wl.with_name("pinned-FAKE-counts.csv"))
        if not l.startswith("#")))
    alpha = next(r for r in rows if r["file"] == "alpha_test.py")
    # 5 unittest methods + test_sub; one fails
    assert (alpha["collected"], alpha["executed"], alpha["failed"]) == \
        ("6", "6", "1")


# ---- D1: unittest self.subTest (fix round 3) ------------------------------

def test_unittest_subtest_base_is_pass_and_not_fixed(subsetup):
    """A whitelisted test failing only inside a subTest is still failing
    (round 2: its parent's PASSED report made it 'FIXED')."""
    base, tree, wl = subsetup
    rc, rec, out = _diff(base / "run-base", wl)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert rec["fixed"] == [], out
    failures = (base / "run-base" / "failures.txt").read_text().split("\n")
    assert _id("Sub::test_x", "sub_test.py") in failures


def test_unittest_subtest_new_failure_is_regression(subsetup):
    base, tree, wl = subsetup
    run = _run(tree, base / "run-subnew", "subnew")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["new_failures"] == [_id("Sub::test_z", "sub_test.py")], out


def test_unittest_subtest_swap_within_file_is_regression(subsetup):
    """One subtest failure replaced by another in the same file: report
    counts unchanged (round 2 said PASS)."""
    base, tree, wl = subsetup
    run = _run(tree, base / "run-subswap", "subswap")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["new_failures"] == [_id("Sub::test_y", "sub_test.py")], out
    assert rec["fixed"] == [_id("Sub::test_x", "sub_test.py")], out


def test_whitelisted_failure_moving_into_subtest_is_not_fixed(subsetup):
    base, tree, wl = subsetup
    run = _run(tree, base / "run-moveinto", "moveinto")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert rec["fixed"] == [], out
    assert rec["still_failing"] == 2, out


def test_subtest_fixed_only_when_no_failed_subtest(subsetup):
    base, tree, wl = subsetup
    run = _run(tree, base / "run-fixx", "fixx")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert rec["fixed"] == [_id("Sub::test_x", "sub_test.py")], out


# ---- D2: whitelist classes and --emit-whitelist ---------------------------

def _variant(base, wl, name, transform):
    p = base / f"{name}-failures.txt"
    p.write_text(transform(wl.read_text()))
    shutil.copy(wl.with_name(wl.name.replace("-failures.txt", "-counts.csv")),
                base / f"{name}-counts.csv")
    return p


def test_unclassified_entry_failing_is_regression(setup):
    base, tree, wl = setup
    v = _variant(base, wl, "uncl", lambda t: t.replace(KNOWN, "UNCLASSIFIED"))
    rc, rec, out = _diff(base / "run-base", v)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["unvetted"] == [_id(f"Spaced::{SPACED_A}")], out
    v2 = _variant(base, wl, "nocls", lambda t: t.replace("  # " + KNOWN, ""))
    rc, rec, out = _diff(base / "run-base", v2)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out


def test_accepted_regression_status(setup):
    base, tree, wl = setup
    signoff = "ACCEPTED-REGRESSION: notes/x.md (Oleg, 2026-11-21)"
    v = _variant(base, wl, "acc", lambda t: t.replace(KNOWN, signoff))
    rc, rec, out = _diff(base / "run-base", v)
    assert (rc, rec["status"]) == (4, "REGRESSION-ACCEPTED"), out
    assert "PASS" not in rec["markdown"].split("\n")[0], out
    assert rec["accepted_regressions"] == [
        {"id": _id(f"Spaced::{SPACED_A}"),
         "signoff": "notes/x.md (Oleg, 2026-11-21)"}], out
    # no sign-off location: unvetted
    v2 = _variant(base, wl, "acc2",
                  lambda t: t.replace(KNOWN, "ACCEPTED-REGRESSION"))
    rc, rec, out = _diff(base / "run-base", v2)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out


def test_bogus_and_duplicate_entries_incomplete(setup):
    base, tree, wl = setup
    a = _id(f"Spaced::{SPACED_A}")
    v = _variant(base, wl, "bogus", lambda t: t + f"ERROR {a}  # {KNOWN}\n")
    rc, rec, out = _diff(base / "run-base", v)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert rec["fixed"] == [], out
    v2 = _variant(base, wl, "dup", lambda t: t + f"{a}  # {KNOWN}\n")
    rc, rec, out = _diff(base / "run-base", v2)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


def _default_pair():
    _, _, _, dwl, dcounts = _paths(_GROOT[0])
    return dwl, dcounts


def _snapshot():
    dwl, dcounts = _default_pair()
    return tuple(f.read_bytes() if f.exists() else None
                 for f in (dwl, dcounts))


def test_emit_refuses_regression(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-sibling-e", "siblingfail")
    _install(wl)
    before = _snapshot()
    rc, rec, out = _diff(run, wl, "--emit-whitelist",
                         str(_default_pair()[0]))
    assert rc == 2 and "REFUSED" in out, out
    assert _snapshot() == before, "a refused emit wrote something"


def test_emit_refuses_incomplete_verdict(setup):
    """The run itself is complete; the verdict is INCOMPLETE (a whitelist id
    that names no test): regeneration would silently drop it."""
    base, tree, wl = setup
    v = _variant(base, wl, "stale", lambda t: t + _id("Spaced::test_gone")
                 + f"  # {KNOWN}\n")
    _install(v)
    before = _snapshot()
    rc, rec, out = _diff(base / "run-base", v, "--emit-whitelist",
                         str(_default_pair()[0]))
    assert rec["status"] == "INCOMPLETE", out
    assert rc == 2 and _snapshot() == before, out


def test_emit_success_exits_0_and_drops_fixed(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-fixa-e", "fixa")
    dwl, _ = _default_pair()
    rc, rec, out = _diff(run, wl, "--emit-whitelist", str(dwl))
    assert rc == 0, out
    assert _id(f"Spaced::{SPACED_A}") not in dwl.read_text()
    _commit_all(_GROOT[0], "regenerated pair")       # reviewed, committed
    rc, rec, out = _diff(run, None)          # the regenerated pair
    assert (rc, rec["status"]) == (0, "PASS"), out


def test_emit_coverage_drop_needs_explicit_flag(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-skipall-e", "skipall")
    dwl, dcounts = _default_pair()
    _install(wl)
    before = _snapshot()
    rc, rec, out = _diff(run, wl, "--emit-whitelist", str(dwl))
    assert rc == 2 and _snapshot() == before, out
    rc, rec, out = _diff(run, wl, "--emit-whitelist", str(dwl),
                         "--accept-coverage-drop", "alpha_test.py")
    assert rc == 0, out
    assert "ACCEPTED-COVERAGE-DROP alpha_test.py" in dcounts.read_text()
    _commit_all(_GROOT[0], "regenerated pair")
    rc, rec, out = _diff(run, None)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert "accepted coverage drops" in rec["markdown"], out


def test_emit_refuses_smoke(setup):
    base, tree, wl = setup
    _install(wl)
    before = _snapshot()
    rc, rec, out = _diff(base / "run-base", wl, "--smoke",
                         "--emit-whitelist", str(_default_pair()[0]))
    assert rc == 2 and _snapshot() == before, out


def test_bootstrap_writes_unclassified_and_cannot_pass(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-sibling-b", "siblingfail")
    prev = base / "pinned-OLD-failures.txt"
    prev.write_text(f"jax-v0.11.2/tests/alpha_test.py::Spaced::{SPACED_A}"
                    f"  # {KNOWN}\n")
    dwl, dcounts = _default_pair()
    _install(None)                           # a pin move: nothing yet
    rc, rec, out = _diff(run, None, "--emit-whitelist", str(dwl),
                         "--bootstrap", "--previous", str(prev))
    assert rc == 0 and dwl.exists() and dcounts.exists(), out
    assert "reviewed by nobody" in out, out
    text = dwl.read_text()
    assert f"Spaced::{SPACED_B}  # UNCLASSIFIED" in text, text
    assert f"Spaced::{SPACED_A}  # {KNOWN}" in text, text
    _commit_all(_GROOT[0], "bootstrapped pair")
    rc, rec, out = _diff(run, None)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["unvetted"] == [_id(f"Spaced::{SPACED_B}")], out
    # never once the pin's whitelist exists
    rc, rec, out = _diff(run, None, "--emit-whitelist", str(dwl),
                         "--bootstrap", "--previous", str(prev))
    assert rc == 2, out


# ---- fix round 4: the verdict reference, emit / bootstrap targets --------

def test_reference_must_be_the_pins_own(setup):
    """An older same-pin copy that lists a new failure, or any other file
    named on the command line, never yields PASS outside --smoke."""
    base, tree, wl = setup
    run = _run(tree, base / "run-sibling-r", "siblingfail")
    _install(wl)
    rc, rec, out = _diff(run, None)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    old = base / "elsewhere" / f"pinned-{PIN_VERSION}-failures.txt"
    old.parent.mkdir(exist_ok=True)
    old.write_text(wl.read_text() + _id(f"Spaced::{SPACED_B}")
                   + f"  # {KNOWN}\n")
    shutil.copy(wl.with_name(wl.name.replace("-failures.txt", "-counts.csv")),
                old.with_name(f"pinned-{PIN_VERSION}-counts.csv"))
    rc, rec, out = _diff(run, old, explicit=True)
    assert rec["status"] != "PASS" and rc != 0, out
    assert rec["status"] == "INCOMPLETE", out
    # the official whitelist with another baseline
    rc, rec, out = _diff(base / "run-base", _default_pair()[0], explicit=True,
                         counts=old.with_name(
                             f"pinned-{PIN_VERSION}-counts.csv"))
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    # smoke runs may name their own (not release-valid)
    rc, rec, out = _diff(base / "run-base", wl, "--smoke", explicit=True)
    assert rec["status"] == "PASS", out


def test_emit_writes_only_the_pair_it_judged(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-sibling-l", "siblingfail")
    dwl, dcounts = _default_pair()
    _install(wl)
    before = _snapshot()
    # (a) judged against an older copy that lists the new failure, written
    # over the official file: the laundering of review round 3
    old = base / "old2" / "pinned-old-failures.txt"
    old.parent.mkdir(exist_ok=True)
    old.write_text(wl.read_text() + _id(f"Spaced::{SPACED_B}")
                   + f"  # {KNOWN}\n")
    shutil.copy(dcounts, old.with_name("pinned-old-counts.csv"))
    rc, rec, out = _diff(run, old, "--emit-whitelist", str(dwl),
                         explicit=True)
    assert rc == 2 and _snapshot() == before, out
    rc, rec, out = _diff(run, None)
    assert rec["status"] == "REGRESSION", out
    # (b) a lowered baseline: alpha_test.py now collects nothing (coverage
    # lost against the official row); judged against a csv whose alpha row
    # is 0 and emitted, it would write the drop with no record
    wl_b = _variant(base, wl, "nob", lambda t: "".join(
        l + "\n" for l in t.splitlines() if SPACED_A not in l))
    _install(wl_b)
    before_b = _snapshot()
    run_n = _run(tree, base / "run-nocollect-l", "nocollect")
    rc, rec, out = _diff(run_n, None)
    assert rec["status"] == "REGRESSION" and rec["coverage_lost"], out
    low = base / "old2" / "low-counts.csv"
    rows = list(csv.DictReader(l for l in open(dcounts)
                               if not l.startswith("#")))
    with open(low, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            if r["file"] == "alpha_test.py":
                r = {**r, **{k: "0" for k in r if k != "file"}}
            w.writerow(r)
    rc, rec, out = _diff(run_n, dwl, "--emit-whitelist", str(dwl),
                         explicit=True, counts=low)
    assert rc == 2 and _snapshot() == before_b, out
    _install(wl)
    # (c) any target other than the pin's own whitelist
    other = base / "old2" / "pinned-new-failures.txt"
    rc, rec, out = _diff(base / "run-base", None, "--emit-whitelist",
                         str(other))
    assert rc == 2 and not other.exists(), out


def test_bootstrap_guards(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-sibling-g", "siblingfail")
    dwl, dcounts = _default_pair()
    _install(wl)
    before = _snapshot()
    prev = base / "pinned-OLD2-failures.txt"
    prev.write_text(f"jax-v0.11.2/tests/alpha_test.py::Spaced::{SPACED_A}"
                    f"  # {KNOWN}\n")
    # the pin's whitelist exists: refused whatever --whitelist names
    rc, rec, out = _diff(run, base / "none-failures.txt", "--emit-whitelist",
                         str(dwl), "--bootstrap", "--previous", str(prev),
                         explicit=True)
    assert rc == 2 and _snapshot() == before, out
    # --previous keyed on THIS tree (every class carried, nothing reviewed)
    _install(None)
    rc, rec, out = _diff(run, None, "--emit-whitelist", str(dwl),
                         "--bootstrap", "--previous", str(wl))
    assert rc == 2 and not dwl.exists(), out
    _install(wl)


# ---- fix round 4: subtest skips -------------------------------------------

def test_subtest_skips_are_coverage_lost(subsetup):
    """Every iteration of a passing test's subTest loop now skips: the test
    is still 'passed', its coverage is gone (round 3 said PASS)."""
    base, tree, wl = subsetup
    run = _run(tree, base / "run-subskipall", "subskipall")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert any("SUBTESTS" in x for x in rec["coverage_lost"]), out


def test_whitelisted_subtest_failure_now_skipped_is_not_fixed(subsetup):
    """The failing iteration of a whitelisted test now skips: not FIXED
    (round 3 listed it FIXED, and --emit-whitelist dropped it)."""
    base, tree, wl = subsetup
    run = _run(tree, base / "run-xskip", "xskip")
    rc, rec, out = _diff(run, wl)
    assert rec["fixed"] == [], out
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    _install(wl)
    before = _snapshot()
    rc, rec, out = _diff(run, wl, "--emit-whitelist",
                         str(_default_pair()[0]))
    assert rc == 2 and _snapshot() == before, out


def test_subtest_counts_in_baseline(subsetup):
    base, tree, wl = subsetup
    o = R.load_outcomes(base / "run-base" / "sub_test.outcomes.json")
    # test_x 3 + test_y 3 + test_z 2 subtests, one of test_x's failing
    assert o["test_counts"]["sub_executed"] == 8, o["test_counts"]
    assert o["test_counts"]["sub_skipped"] == 0


# ---- fix round 4: the closed class vocabulary -----------------------------

NEAR_MISSES = ["ACCEPTED_REGRESSION: oleg 2026-11-21 chat",
               "Accepted-Regression: oleg chat",
               "ACCEPTED REGRESSION: oleg chat",
               "ACCEPTED-REGRESSION oleg chat",
               "UNCLASIFIED", "[UNCLASSIFIED] new since prev",
               "TODO: UNCLASSIFIED", "?", "unclassified"]


@pytest.mark.parametrize("note", NEAR_MISSES)
def test_class_near_miss_never_passes(setup, note):
    base, tree, wl = setup
    v = _variant(base, wl, "nm", lambda t: t.replace(KNOWN, note))
    rc, rec, out = _diff(base / "run-base", v)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["unvetted"] == [_id(f"Spaced::{SPACED_A}")], out


def test_malformed_class_on_passing_entry_incomplete(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-fixa-m", "fixa")
    v = _variant(base, wl, "nm2", lambda t: t.replace(
        KNOWN, "ACCEPTED_REGRESSION: chat"))
    rc, rec, out = _diff(run, v)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


# ---- D3: identity, environment, pin ---------------------------------------

def test_inherited_knob_in_run_env_incomplete(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-knob", "base",
               METALJAX_MATMUL_PRECISION="default")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert "METALJAX_MATMUL_PRECISION" in out


def test_other_tree_or_jax_incomplete(setup, tmp_path):
    base, tree, wl = setup
    other = _make_tree(tmp_path, "jax-v0.11.2", {"alpha_test.py": ALPHA,
                                                 "beta_test.py": BETA})
    run = _run(other, tmp_path / "run-other", "base")
    owl = _write_wl(tmp_path / "pinned-OTHER-failures.txt", "",
                    [(f"jax-v0.11.2/tests/alpha_test.py::Spaced::{SPACED_A}",
                      KNOWN)], _baseline_rows(run))
    rc, rec, out = _diff(run, owl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    run2 = _run(tree, base / "run-vers", "base")
    meta = json.loads((run2 / "run.json").read_text())
    meta["versions"] = ["0.11.2", "0.11.2"] + meta["versions"][2:]
    (run2 / "run.json").write_text(json.dumps(meta))
    rc, rec, out = _diff(run2, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out

# a file that, like jax 0.12.1's state_test.py, imports an optional package
# at module level: a collection error without it
HYPO = '''
import os
if os.environ.get("FAKE_MODE") == "nohypothesis":
    import mj_gatetools_absent_package     # `import hypothesis`, uninstalled
def test_h():
    pass
'''


def test_missing_package_the_baseline_had_is_incomplete(setup, tmp_path):
    """A run whose preflight record (the runner's preflight.txt) names a
    package the pin's baseline was made WITH -- state_test.py, a collection
    error without hypothesis, collected tests in its row -- is INCOMPLETE
    and names the package, not a REGRESSION of new errors / lost coverage.
    Against a baseline made without the package the same run is judged on
    its own merits."""
    tree = _make_tree(tmp_path, PIN, {"state_test.py": HYPO,
                                      "beta_test.py": BETA})
    run0 = _run(tree, tmp_path / "run-with", "base")
    wl = _write_wl(tmp_path / "pinned-HYP-failures.txt", f"{PIN}/tests", [],
                   _baseline_rows(run0))
    rc, rec, out = _diff(run0, wl)
    assert (rc, rec["status"]) == (0, "PASS"), out
    run = _run(tree, tmp_path / "run-without", "nohypothesis")
    # what the runner writes when the interpreter lacks hypothesis (this
    # test's interpreter has it, so the record is written by hand)
    (run / "preflight.txt").write_text(
        "MISSING OPTIONAL TEST DEPENDENCIES — the tests below cannot run; "
        "counts are not comparable to a run that has them:\n"
        "  hypothesis: affects hypothesis_test_util_test, state_test "
        "(collection errors without it)\n"
        "  install with: VIRTUAL_ENV=/x/.venv uv pip install hypothesis\n")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert any("lacks hypothesis" in x for x in rec["incomplete"]), out
    wl2 = _write_wl(tmp_path / "pinned-NOHYP-failures.txt", f"{PIN}/tests",
                    [(f"ERROR {PIN}/tests/state_test.py", KNOWN)],
                    _baseline_rows(run))
    rc, rec, out = _diff(run, wl2)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert not any("lacks hypothesis" in x for x in rec["incomplete"]), out


def _gatelib(script, tmp, **env):
    # (no MJ_PY: an inherited one is refused outside --smoke since fix round
    # 5; gatelib's default is this tree's -- or the primary checkout's --
    # .venv, the interpreter running this self-test)
    e = _clean_env(RELEASE_GATE_DIR=str(tmp / "gate"), **env)
    return subprocess.run(["bash", "-c", f'. "{GATELIB}"; gate_init; {script}'],
                          capture_output=True, text=True, env=e, timeout=600)


def _loader_copy(tmp, name):
    """A copy of this tree's metaljax Python packages, importable via
    PYTHONPATH (stands in for a checkout's src/)."""
    d = tmp / name
    shutil.copytree(ROOT / "src", d, ignore=shutil.ignore_patterns(
        "lib", "__pycache__"))
    return d


needs_bundle = pytest.mark.skipif(not BUNDLE.is_file(),
                                  reason=f"no frozen bundle at {BUNDLE}")


@needs_bundle
def test_gate_refuses_inherited_matmul_precision(tmp_path):
    r = _gatelib("gate_require_plugin x", tmp_path,
                 METALJAX_PLUGIN_PATH=str(BUNDLE),
                 METALJAX_MATMUL_PRECISION="default")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "METALJAX_MATMUL_PRECISION" in r.stdout + r.stderr


@needs_bundle
def test_loader_change_between_and_during_steps(tmp_path):
    a = _loader_copy(tmp_path, "srcA")
    b = _loader_copy(tmp_path, "srcB")
    with open(b / "jax_plugins" / "metal" / "__init__.py", "a") as f:
        f.write("\n# a commit that landed mid-gate\n")
    # step 1 on loader A pins the identity; step 2 resolves loader B
    r = _gatelib(f'export PYTHONPATH="{a}"; gate_require_plugin one || exit 10;'
                 f' export PYTHONPATH="{b}"; gate_require_plugin two; '
                 f'echo "rc2=$?"', tmp_path, METALJAX_PLUGIN_PATH=str(BUNDLE))
    assert r.returncode == 0 and "rc2=2" in r.stdout, r.stdout + r.stderr
    # during a step: the loader file changes before gate_recheck_plugin
    r = _gatelib(f'export PYTHONPATH="{a}"; gate_require_plugin one || exit 10;'
                 f' echo "# changed" >> "{a}/jax_plugins/metal/__init__.py";'
                 f' gate_recheck_plugin one; echo "rc=$?"', tmp_path,
                 METALJAX_PLUGIN_PATH=str(BUNDLE))
    assert "rc=2" in r.stdout, r.stdout + r.stderr


# ---- fix round 4: refused environment families ----------------------------

@pytest.mark.parametrize("name,value,smoke,refused", [
    ("DYLD_VERSIONED_LIBRARY_PATH", "/tmp/vers", False, True),
    ("DYLD_VERSIONED_FRAMEWORK_PATH", "/tmp/vers", True, True),
    ("JAX_PLATFORMS", "metal", False, True),
    ("JAX_PLATFORMS", "metal", True, True),
    ("JAX_ENABLE_X64", "1", False, True),
    ("TEXMO_GEOMEAN_TOL", "0.6", False, True),
    ("TEXMO_GEOMEAN_TOL", "0.6", True, False),
    ("MODEL_REGRESS_FAIL", "0", False, True),
    ("MODEL_RUN_JSONL", "/tmp/old.jsonl", False, True),
    ("JAX_SUITE_WHITELIST", "/tmp/wl.txt", False, True),
    ("JAX_SUITE_WHITELIST", "/tmp/wl.txt", True, False),
    ("CHECK_TOL", "1", False, True),
    ("BENCH_PLATFORM", "cpu", False, True),
    ("TEXMO_PREV_RELEASE", "", False, False),
    ("TEXMO_PREV_RELEASE", "/tmp/slow.jsonl", False, True),
    ("METALJAX_GATE_LOCK", "0", False, False),
    ("JAX_TRACEBACK_FILTERING", "off", False, False),
])
def test_refused_env_families(name, value, smoke, refused):
    probs = PI.refused_env({name: value}, smoke=smoke)
    assert bool(probs) == refused, probs
    assert name in PI.recorded_env({name: value}) or not refused


@needs_bundle
def test_gate_refuses_dyld_and_gate_knobs(tmp_path):
    # exported INSIDE the shell: /bin/bash is SIP-protected, so macOS strips
    # DYLD_* from its own environment at exec (a non-system bash, or a
    # variable exported by a script, keeps it)
    for k, v in (("DYLD_VERSIONED_LIBRARY_PATH", str(tmp_path)),
                 ("TEXMO_GEOMEAN_TOL", "0.6"), ("MODEL_REGRESS_FAIL", "0"),
                 ("JAX_SUITE_WHITELIST", "/tmp/x.txt"),
                 ("JAX_PLATFORMS", "metal")):
        r = _gatelib(f'export {k}="{v}"; gate_require_plugin x', tmp_path,
                     METALJAX_PLUGIN_PATH=str(BUNDLE))
        assert r.returncode == 2 and k in r.stdout + r.stderr, \
            (k, r.stdout + r.stderr)
    # a smoke step may set a gate-reference knob (recorded), never DYLD_*
    r = _gatelib("MJ_GATE_SMOKE=1; gate_require_plugin x", tmp_path,
                 METALJAX_PLUGIN_PATH=str(BUNDLE), TEXMO_GEOMEAN_TOL="0.6")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TEXMO_GEOMEAN_TOL" in (tmp_path / "gate" / "plugin.txt").read_text()


@needs_bundle
def test_gate_probe_runs_in_every_interpreter(tmp_path):
    """gate_require_plugin dlopen-probes the bundle in each step
    interpreter (round 3 ran the static check only)."""
    rec = tmp_path / "rec.json"
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "release" /
                             "plugin_identity.py"), "check", str(BUNDLE),
         "--probe", "--interpreter", sys.executable, "--json", str(rec)],
        capture_output=True, text=True, env=_clean_env(), timeout=600)
    assert r.returncode == 0, r.stderr
    loaded = json.loads(rec.read_text())["probe_loaded"]
    assert isinstance(loaded, dict) and sys.executable in loaded, loaded
    text = GATELIB.read_text()
    body = text[text.index("gate_require_plugin() {"):]
    assert "--probe" in body[:body.index("\n}\n")], "start check not probed"
    body = text[text.index("gate_recheck_plugin() {"):]
    assert "--probe" in body[:body.index("\n}\n")], "end check not probed"


# ---- summary.py ----------------------------------------------------------

def _pin_reference(root):
    d = root / "notes" / "data"
    return (str((d / f"pinned-{PIN_VERSION}-failures.txt").resolve()),
            str((d / f"pinned-{PIN_VERSION}-counts.csv").resolve()))


LOADER_SHA = "5" * 64


def _gate_dir(tmp, jax_identity, jax_status="PASS", accepted=(),
              whitelist=None, step_identity="a" * 64, references=True,
              step_loader=LOADER_SHA):
    gd = tmp / "gd"
    gd.mkdir(parents=True)
    env = json.dumps({"METALJAX_PLUGIN_PATH": "/b/frozen-x/p.dylib"})
    interps = json.dumps({"/v/bin/python": {"jax": PIN_VERSION,
                                            "jaxlib": PIN_VERSION}})
    row = ["/b/frozen-x/p.dylib", "1" * 64, "a" * 64, "/b/frozen-x/mlx/lib/"
           "libmlx_metaljax.dylib", "2" * 64, "3" * 64, "4" * 64,
           "/src/jax_plugins/metal/__init__.py", env, LOADER_SHA, interps]
    (gd / "plugin.txt").write_text("".join(
        "\t".join([s, "2026-11-21 00:00:00", *row]) + "\n"
        for s in ("run_gates", "jax_suite", "texmo_gate", "model_gate")))
    wl, base = _pin_reference(_GROOT[0])
    refs = {k: {"path": v, "sha256": "6" * 64, "git_blob": "7" * 40,
                "head": "8" * 40, "problem": None}
            for k, v in (("whitelist", wl), ("baseline", base))}
    (gd / "jax_suite.json").write_text(json.dumps({
        "status": jax_status, "headline": "h", "markdown": "### jax",
        "plugin": {"identity": jax_identity},
        "whitelist": whitelist or wl, "baseline": base,
        **({"references": refs} if references else {}),
        "accepted_regressions": [{"id": i, "signoff": "notes/x.md"}
                                 for i in accepted]}))
    for stem in ("texmo_gate", "model_gate"):
        (gd / f"{stem}.json").write_text(json.dumps(
            {"status": "PASS", "headline": "h", "markdown": f"### {stem}",
             "identity": step_identity, "loader_sha256": step_loader}))
    return gd


def _summary(gd):
    return subprocess.run([sys.executable, str(_paths(_GROOT[0])[2]),
                           "--gate-dir", str(gd)], capture_output=True,
                          text=True, env=_clean_env())


def test_summary_passes_a_consistent_gate(tmp_path, groot):
    _GROOT[:] = [groot]
    r = _summary(_gate_dir(tmp_path, "a" * 64))
    assert r.returncode == 0, r.stdout


def test_summary_refuses_jax_record_of_another_identity(tmp_path, groot):
    _GROOT[:] = [groot]
    r = _summary(_gate_dir(tmp_path, "b" * 64))
    assert r.returncode == 3 and "INCOMPLETE" in r.stdout, r.stdout


def test_summary_regression_accepted_is_not_pass(tmp_path, groot):
    _GROOT[:] = [groot]
    gd = _gate_dir(tmp_path, "a" * 64, "REGRESSION-ACCEPTED",
                   accepted=[f"{PIN}/tests/x_test.py::T::t"])
    r = _summary(gd)
    head = next(l for l in r.stdout.splitlines() if l.startswith("**Overall"))
    assert r.returncode == 4, r.stdout
    assert "REGRESSION-ACCEPTED" in head and "x_test.py::T::t" in head, head
    assert "PASS" not in head.replace("REGRESSION-ACCEPTED (not a pass)", "")


def test_summary_refuses_other_reference_and_step_identity(tmp_path, groot):
    _GROOT[:] = [groot]
    r = _summary(_gate_dir(tmp_path / "w", "a" * 64,
                           whitelist="/tmp/elsewhere/pinned-x-failures.txt"))
    assert r.returncode == 3, r.stdout
    r = _summary(_gate_dir(tmp_path / "t", "a" * 64, step_identity="c" * 64))
    assert r.returncode == 3, r.stdout


# ---- fix round 4: the texmo report ----------------------------------------

def _supports(script, flag):
    h = subprocess.run([sys.executable, str(script), "--help"],
                       capture_output=True, text=True, env=_clean_env())
    return flag in h.stdout


# "prev" follows the report's tracked default (the last release's sweep): a
# release-mode report refuses any other --prev-release file
TEXMO_DEFAULT_REFS = _load("texmo_gate_report_refs", TEXMO_REPORT).DEFAULT_REFS
TEXMO_REFS = {"anchor": ROOT / "notes/data/topconfs16k-metal-2026-08-22.jsonl",
              "prev": ROOT / TEXMO_DEFAULT_REFS["prev_release"],
              "suite": ROOT / "benchmarks/texmo-suite.csv",
              "top": ROOT / "top_confs.jsonl"}
needs_texmo_refs = pytest.mark.skipif(
    not all(p.is_file() for p in TEXMO_REFS.values()),
    reason="the tracked texmo references are not in this tree")
IDENT = "e" * 64
TEXMO_LOADER = "9" * 64
STAMP = {"file": "/src/jax_plugins/metal/__init__.py", "sha256": TEXMO_LOADER,
         "imported": True}


def _check_log(path, n=106, summary=True, of=None):
    lines = [f"plugin: /b/frozen-x/libmetal_pjrt_native.dylib (1.0 MB)",
             f"{n} configurations, 8 steps per chunk", ""]
    lines += [f"ok     c{i:03d}               {'spec' + str(i):<46} err 1e-5 3s"
              for i in range(n)]
    if summary:
        lines += ["", f"SUMMARY: {n} ok (0 via sensitivity scaling), 0 "
                      f"decline, 0 FAIL, 0 error, of {of or n}"]
    path.write_text("\n".join(lines) + "\n")
    return path


def _sweep(path, identity=IDENT, started=None, scale=1.0, drop=0,
           loader=None):
    recs = [json.loads(l) for l in TEXMO_REFS["prev"].read_text().splitlines()
            if l.strip()]
    recs = recs[:len(recs) - drop]
    with open(path, "w") as f:
        for r in recs:
            r = dict(r)
            if isinstance(r.get("ms_step"), (int, float)):
                r["ms_step"] *= scale
            if identity is not None:
                r.update(gate_identity=identity,
                         run_started=started or 2e9, loader=loader or STAMP)
            f.write(json.dumps(r) + "\n")
    return len(recs)


def _texmo(tmp, check, check_rc, top_log, top_rc, new, smoke=False,
           check_loader=None, **env):
    js = tmp / f"tx-{len(list(tmp.glob('tx-*.json')))}.json"
    args = [sys.executable, str(TEXMO_REPORT), "--check-log", str(check),
            "--check-rc", str(check_rc), "--topconfs-log", str(top_log),
            "--topconfs-rc", str(top_rc), "--compare-log", "/dev/null",
            "--anchor", str(TEXMO_REFS["anchor"]), "--new", str(new),
            "--prev-release", str(TEXMO_REFS["prev"]), "--prev-label", "prev",
            "--json", str(js)]
    if smoke:
        args.append("--smoke")
    if _supports(TEXMO_REPORT, "--identity"):
        args += ["--identity", IDENT, "--start", "1e9",
                 "--plugin", "/b/frozen-x/libmetal_pjrt_native.dylib"]
    if _supports(TEXMO_REPORT, "--loader-sha256"):
        st = tmp / f"stamp-{len(list(tmp.glob('stamp-*.json')))}.json"
        st.write_text(json.dumps({"loader": check_loader or STAMP}))
        args += ["--loader-sha256", TEXMO_LOADER, "--check-stamp", str(st)]
    r = subprocess.run(args, capture_output=True, text=True,
                       env=_clean_env(**env))
    rec = json.loads(js.read_text()) if js.exists() else {}
    return r.returncode, rec, r.stdout + r.stderr


def _top_log(path, n, err=0):
    path.write_text(f"# platform=metal\nSUMMARY: {n} ok, {err} error -> x\n")
    return path


@needs_texmo_refs
def test_texmo_complete_run_passes(tmp_path):
    n = _sweep(tmp_path / "new.jsonl")
    rc, rec, out = _texmo(tmp_path, _check_log(tmp_path / "c.log"), 0,
                          _top_log(tmp_path / "t.log", n), 0,
                          tmp_path / "new.jsonl")
    assert (rc, rec.get("status")) == (0, "PASS"), out


@needs_texmo_refs
def test_texmo_truncated_or_reduced_correctness_fails(tmp_path):
    n = _sweep(tmp_path / "new.jsonl")
    top = _top_log(tmp_path / "t.log", n)
    # killed after 5 configs: no SUMMARY, rc 137
    rc, rec, out = _texmo(tmp_path, _check_log(tmp_path / "c1.log", n=5,
                                               summary=False), 137,
                          top, 0, tmp_path / "new.jsonl")
    assert rec.get("status") == "FAIL" and rc == 1, out
    # a one-config suite (an inherited TEXMO_SUITE_CSV), complete in itself
    rc, rec, out = _texmo(tmp_path, _check_log(tmp_path / "c2.log", n=1), 0,
                          top, 0, tmp_path / "new.jsonl")
    assert rec.get("status") == "FAIL" and rc == 1, out


@needs_texmo_refs
def test_texmo_killed_stale_or_foreign_sweep_fails(tmp_path):
    check = _check_log(tmp_path / "c.log")
    # the bench was killed before writing (empty log, rc 137); the --out
    # file is another run's complete sweep
    n = _sweep(tmp_path / "stale.jsonl", identity="f" * 64)
    (tmp_path / "t0.log").write_text("")
    rc, rec, out = _texmo(tmp_path, check, 0, tmp_path / "t0.log", 137,
                          tmp_path / "stale.jsonl")
    assert rec.get("status") == "FAIL", out
    # a finished-looking log over a sweep of ANOTHER identity
    rc, rec, out = _texmo(tmp_path, check, 0, _top_log(tmp_path / "t1.log", n),
                          0, tmp_path / "stale.jsonl")
    assert rec.get("status") == "FAIL", out
    # a sweep short of the top_confs configs
    m = _sweep(tmp_path / "short.jsonl", drop=10)
    rc, rec, out = _texmo(tmp_path, check, 0, _top_log(tmp_path / "t2.log", m),
                          0, tmp_path / "short.jsonl")
    assert rec.get("status") == "FAIL", out


@needs_texmo_refs
def test_texmo_inherited_tolerances_are_not_honoured(tmp_path):
    n = _sweep(tmp_path / "slow.jsonl", scale=2.0)
    check = _check_log(tmp_path / "c.log")
    top = _top_log(tmp_path / "t.log", n)
    rc, rec, out = _texmo(tmp_path, check, 0, top, 0, tmp_path / "slow.jsonl",
                          TEXMO_GEOMEAN_TOL="0.6", TEXMO_CONFIG_TOL="2.5")
    assert rec.get("status") == "FAIL", out
    errs = tmp_path / "e.log"
    errs.write_text("plugin: /b/frozen-x/libmetal_pjrt_native.dylib (1.0 MB)\n"
                    + "".join(f"ERROR  c{i:03d}               {'s' + str(i):<46}"
                              f" RuntimeError: INTERNAL miscompiled\n"
                              for i in range(106))
                    + "\nSUMMARY: 0 ok (0 via sensitivity scaling), 0 "
                      "decline, 0 FAIL, 106 error, of 106\n")
    n2 = _sweep(tmp_path / "ok.jsonl")
    rc, rec, out = _texmo(tmp_path, errs, 1, _top_log(tmp_path / "t3.log", n2),
                          0, tmp_path / "ok.jsonl",
                          TEXMO_KNOWN_ENV_SPEC=".", TEXMO_KNOWN_ENV_MSG=".")
    assert rec.get("status") == "FAIL", out


def test_texmo_gate_defaults_match_report():
    """texmo_gate.sh's defaults are the report's tracked references."""
    sh = TEXMO_SH.read_text()
    mod = _load("texmo_gate_report_t", TEXMO_REPORT)
    refs = getattr(mod, "DEFAULT_REFS", None)
    assert refs, "texmo_gate_report.py has no DEFAULT_REFS"
    for var, key in (("SUITE_CSV", "suite_csv"), ("TOPCONFS", "topconfs"),
                     ("ANCHOR", "anchor"),
                     ("TEXMO_PREV_RELEASE", "prev_release")):
        assert f"$MJ_ROOT/{refs[key]}" in sh, (var, refs[key])


def test_texmo_default_prev_release_is_tracked_and_complete():
    """(post-0.12.0) The default last-release sweep exists, git tracks it
    unmodified, and it times every configuration of the anchor and of
    top_confs.jsonl: a reference config missing from it would not be
    compared, and the report fails a new sweep that lacks one of ITS
    configs."""
    prev = ROOT / TEXMO_DEFAULT_REFS["prev_release"]
    assert prev.is_file(), prev
    _git(ROOT, "ls-files", "--error-unmatch", TEXMO_DEFAULT_REFS["prev_release"])
    assert not _git(ROOT, "status", "--porcelain", "--",
                    TEXMO_DEFAULT_REFS["prev_release"]).strip(), prev
    cmp_mod = _load("texmo_cmp_refs", ROOT / "scripts" / "texmo_topconfs_compare.py")
    timed = {k for k, v in cmp_mod.load(str(prev), "metal").items() if v.get("ms")}
    anchor = set(cmp_mod.load(str(ROOT / TEXMO_DEFAULT_REFS["anchor"]), "metal"))
    lines = [l for l in (ROOT / TEXMO_DEFAULT_REFS["topconfs"])
             .read_text().splitlines() if l.strip()]
    top = {(r["spec"], r["precision"], r["batch"], r["length"])
           for r in map(json.loads, lines)}
    assert anchor and len(top) == len(lines), (len(anchor), len(top))
    assert not anchor - timed, sorted(anchor - timed)[:3]
    assert not top - timed, sorted(top - timed)[:3]
    assert len([l for l in prev.read_text().splitlines() if l.strip()]) \
        == len(top), prev


# ---- fix round 4: the model report ----------------------------------------

_MODEL_MOD = _load("model_gate_report_baseline", MODEL_REPORT)
MODEL_BASELINE = _MODEL_MOD.LEDGER_BASELINE
# Rows the last release shipped over accepted regressions on, and the rows
# among them whose speed reference is held on an older column: the tool's
# own reviewed constants (model_gate_report.py), not a copy here.
ACCEPTED_REGRESSION_ROWS = _MODEL_MOD.ACCEPTED_REGRESSION_ROWS
HELD_BASELINE = _MODEL_MOD.HELD_BASELINE


def test_model_baseline_column_covers_every_judged_row():
    """(post-0.12.0) The tracked models.md has exactly one LEDGER_BASELINE
    header cell, and every row the report judges has a number in it (a
    judged row without a baseline would be reported NEW, never REGRESSED)."""
    mod = _load("model_gate_report_ledger", MODEL_REPORT)
    label, rows = mod.parse_ledger(ROOT / "models.md")
    assert label is not None, mod.LEDGER_BASELINE
    missing = [n for n in mod.ROW_BENCH
               if n not in rows or rows[n][1] is None]
    assert not missing, (mod.LEDGER_BASELINE, missing)


def test_model_baseline_is_the_column_left_of_head():
    """(post-0.12.0, review F2) LEDGER_BASELINE is the LAST release: the
    tracked models.md's header cell immediately left of 'HEAD'.  One step
    further left is allowed only while the cell left of HEAD is this tree's
    own version (src/metaljax/__init__.py): the release in preparation has
    its column appended (RELEASING.md 4.5) before it ships, and the baseline
    moves after -- the tree at the release tag must not fail its own
    self-test.  A baseline two releases behind, or on any other column,
    fails."""
    lines = [l for l in (ROOT / "models.md").read_text().splitlines()
             if l.strip().startswith("|")]
    header = [c.replace("*", "").strip()
              for c in lines[0].strip().strip("|").split("|")]
    assert header.count("HEAD") == 1, header
    head = header.index("HEAD")
    own = re.search(r'^__version__\s*=\s*"([^"]+)"',
                    (ROOT / "src/metaljax/__init__.py").read_text(),
                    re.M).group(1)
    if header[head - 1] == own and MODEL_BASELINE != own:
        assert header[head - 2] == MODEL_BASELINE, (own, header)
    else:
        assert header[head - 1] == MODEL_BASELINE, (own, header)


def test_texmo_default_prev_release_is_the_last_release_bundle():
    """(post-0.12.0, review F2) Every record of the default last-release
    texmo sweep was measured by ONE gate identity on the plugin of
    LAST_RELEASE_BUNDLE, the bundle the LEDGER_BASELINE release shipped (a
    revert to 0.11.9's 2026-09-27 sweep, whose records carry no identity,
    fails here)."""
    prev = ROOT / TEXMO_DEFAULT_REFS["prev_release"]
    recs = [json.loads(l) for l in prev.read_text().splitlines() if l.strip()]
    assert recs, prev
    idents = {r.get("gate_identity") for r in recs}
    assert len(idents) == 1 and None not in idents, idents
    bundles = {Path(r.get("plugin_path") or "").parent.name for r in recs}
    assert bundles == {_MODEL_MOD.LAST_RELEASE_BUNDLE}, bundles


def test_model_accepted_regression_rows_stay_off_the_ledger_baseline():
    """(post-0.12.0) The report judges no row 0.12.0 shipped over a
    regression on.  Row 10's LEDGER_BASELINE cell holds the accepted speed
    regression (42.3 against 0.11.9's 20.3); row 15 is off ROW_BENCH because
    it is a C3 row, and its accepted regression is peak memory, which has no
    ledger cell.  Every held row is one of them, and the hand judgment that
    keeps them on 0.11.9 is written where it is done."""
    mod = _load("model_gate_report_rows", MODEL_REPORT)
    judged = [n for n in mod.ACCEPTED_REGRESSION_ROWS if n in mod.ROW_BENCH]
    assert not judged, (f"rows {judged} would be judged against "
                        f"{mod.LEDGER_BASELINE}: give them a per-row "
                        f"baseline first (RELEASING.md, big-memory rows)")
    assert set(mod.HELD_BASELINE) <= set(mod.ACCEPTED_REGRESSION_ROWS), \
        (mod.HELD_BASELINE, mod.ACCEPTED_REGRESSION_ROWS)
    rel = (ROOT / "RELEASING.md").read_text()
    c3 = (ROOT / "scripts" / "model_bench" / "stage_c3.sh").read_text()
    assert ("row 10's speed, and the peak memory of rows 10 and 15, are "
            "judged against 0.11.9") in " ".join(rel.split())
    for text in (rel, c3):
        assert "20.3" in text and "53 GiB" in text and "83 GiB" in text


def test_model_held_row_shows_its_held_baseline(tmp_path, groot):
    """(post-0.12.0, review F1) A HELD_BASELINE row's line in the step-4
    table carries the held column's figure, named, and the hand-judgment
    note -- never the LEDGER_BASELINE cell (the accepted regression); a
    ledger with that row but without the held column FAILs."""
    if not HELD_BASELINE:
        pytest.skip("no held rows")
    _GROOT[:] = [groot]
    for num, column in sorted(HELD_BASELINE.items()):
        body = LEDGER.strip().splitlines()
        rows = []
        for l in body[2:]:     # each fixture row: the same figure in both
            v = l.split("**")[1]
            rows.append(l.replace(f"| **{v}** |", f"| **{v}** | **{v}** |", 1))
        text = "\n".join(
            [f"| # | benchmark | {column} | {MODEL_BASELINE} | HEAD |",
             "|---|---|---:|---:|---:|"] + rows
            + [f"| {num} | held row ᵖ | **20.3** | **42.3** ᵖ ᴿ | |"]) + "\n"
        rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "ok.jsonl"),
                              ledger_text=text)
        assert (rc, rec.get("status")) == (0, "PASS"), out
        line = [l for l in rec["markdown"].splitlines()
                if l.startswith(f"| {num} |")]
        assert len(line) == 1, rec["markdown"]
        assert f"| 20.3 ({column}) |" in line[0], line
        assert f"judged by hand vs {column} = 20.3" in line[0], line
        assert "42.3" not in line[0], line
        row = [r for r in rec["rows"] if r["row"] == num]
        assert row and row[0]["prev"] == 20.3 \
            and row[0]["prev_column"] == column, row
        # the held column missing: FAIL, never the baseline cell instead
        text = "\n".join(
            [f"| # | benchmark | {MODEL_BASELINE} | HEAD |",
             "|---|---|---:|---:|"] + body[2:]
            + [f"| {num} | held row ᵖ | **42.3** ᵖ ᴿ | |"]) + "\n"
        rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "ok.jsonl"),
                              ledger_text=text)
        assert rec.get("status") == "FAIL", out
        assert any("HELD_BASELINE" in p for p in rec.get("problems", [])), \
            rec.get("problems")
        assert "42.3" not in [l for l in rec["markdown"].splitlines()
                              if l.startswith(f"| {num} |")][0], out


LEDGER = f"""| # | benchmark | {MODEL_BASELINE} | HEAD |
|---|---|---:|---:|
| 2 | gemma4-12B | **50.0** | |
| 4 | gemma4-E2B | **10.0** | |
| 5 | Qwen3-8B | **30.0** | |
| 6 | Llama-3.1-8B | **30.0** | |
| 11 | Qwen3-0.6B decode | **5.0** | |
"""
MODEL_ROWS = {"gemma4-12b-bf16": 50.0, "gemma4-e2b-bf16": 10.0,
              "qwen3-8b-bf16": 30.0, "llama31-8b-bf16": 30.0,
              "qwen3-06b-keras": 5.0}


def _model_raw(path, scale=1.0, identity=IDENT, started=2e9, cpu=True,
               cpu_platform="cpu", loader=None):
    with open(path, "w") as f:
        for bid, ms in MODEL_ROWS.items():
            for be in (("metaljax", "cpu") if cpu else ("metaljax",)):
                r = {"id": bid, "backend": be, "ok": True,
                     "decode_ms_tok": ms * scale if be == "metaljax" else 999,
                     "token_ids": list(range(8)),
                     "platform": "metal" if be == "metaljax" else cpu_platform}
                if identity is not None:
                    r.update(gate_identity=identity, run_started=started)
                if be == "metaljax":
                    r["loader"] = loader or STAMP
                f.write(json.dumps(r) + "\n")
    return path


def _model(tmp, raw, smoke=False, ledger_text=LEDGER, commit=True, **env):
    """The model report from the gate root, whose models.md (the tracked
    ledger, fix round 5) is `ledger_text`, committed unless commit=False."""
    root = _GROOT[0]
    report = root / "scripts" / "release" / "model_gate_report.py"
    ledger = root / "models.md"
    ledger.write_text(LEDGER)
    _commit_all(root, "ledger")
    if ledger_text != LEDGER:
        ledger.write_text(ledger_text)
        if commit:
            _commit_all(root, "ledger edit")
    js = tmp / f"md-{len(list(tmp.glob('md-*.json')))}.json"
    args = [sys.executable, str(report), "--raw", str(raw),
            "--merged", str(tmp / "merged.jsonl"), "--tokens-log",
            str(tmp / "tok.log"), "--ledger", str(ledger), "--json", str(js)]
    if smoke:
        args.append("--smoke")
    if _supports(report, "--identity"):
        args += ["--identity", IDENT, "--start", "1e9"]
    if _supports(report, "--loader-sha256"):
        args += ["--loader-sha256", TEXMO_LOADER]
    r = subprocess.run(args, capture_output=True, text=True,
                       env=_clean_env(**env))
    rec = json.loads(js.read_text()) if js.exists() else {}
    return r.returncode, rec, r.stdout + r.stderr


def test_model_consistent_battery_passes(tmp_path, groot):
    _GROOT[:] = [groot]
    rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "raw.jsonl"))
    assert (rc, rec.get("status")) == (0, "PASS"), out


def test_model_regress_fail_switch_is_gone(tmp_path, groot):
    _GROOT[:] = [groot]
    raw = _model_raw(tmp_path / "raw.jsonl", scale=1.5)
    rc, rec, out = _model(tmp_path, raw, MODEL_REGRESS_FAIL="0")
    assert rec.get("status") == "FAIL" and rc == 1, out


def test_model_missing_cpu_legs_fail(tmp_path, groot):
    _GROOT[:] = [groot]
    raw = _model_raw(tmp_path / "raw.jsonl", cpu=False)
    rc, rec, out = _model(tmp_path, raw)
    assert rec.get("status") == "FAIL", out


def test_model_records_of_another_identity_or_platform_fail(tmp_path, groot):
    _GROOT[:] = [groot]
    rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "a.jsonl",
                                               identity="f" * 64))
    assert rec.get("status") == "FAIL", out
    rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "b.jsonl",
                                               started=5e8))
    assert rec.get("status") == "FAIL", out
    rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "c.jsonl",
                                               cpu_platform="metal"))
    assert rec.get("status") == "FAIL", out


# ===========================================================================
# fix round 5 -- one case per item; each fails on the round-4 tooling
# (round5/base) and passes now.
# ===========================================================================

def _venv_link(root):
    """gatelib's default interpreter for a synthetic root: <root>/.venv ->
    this venv (an inherited MJ_PY is refused outside --smoke)."""
    os.symlink(sys.prefix, root / ".venv")


def _copy_root(groot, dest):
    shutil.copytree(groot, dest, ignore=shutil.ignore_patterns(
        ".git", "__pycache__"))
    _git(dest, "init", "-q")
    return dest


STUB_STEP = r'''#!/usr/bin/env bash
HERE=$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")
. "$HERE/gatelib.sh"
SMOKE=0; [ "${1:-}" = "--smoke" ] && SMOKE=1; MJ_GATE_SMOKE=$SMOKE
gate_init
gate_require_plugin @STEP@ || exit 2
ST=${STUB_STATUS_@STEP@:-PASS}
"$MJ_PY" - "$GATE_DIR/@STEM@$([ $SMOKE -eq 1 ] && echo -smoke).json" "$ST" <<'PYX'
import json, os, sys
i = os.environ["METALJAX_GATE_IDENTITY"]
json.dump({"status": sys.argv[2], "headline": "stub", "markdown": "### stub",
           "smoke": True, "plugin": {"identity": i}, "identity": i},
          open(sys.argv[1], "w"))
PYX
case "$ST" in PASS|WARN) exit 0 ;; REGRESSION|FAIL) exit 1 ;; *) exit 3 ;; esac
'''


@needs_bundle
def test_r5_1_run_gates_carries_the_summary_verdict(tmp_path, groot):
    """Item 1 (V0): run_gates.sh exits with -- and prints -- summary.py's
    verdict; a partial batch never reads clean; a gate directory of another
    identity is refused (round 4: exit 0, failed_steps=0 over REGRESSION)."""
    root = _copy_root(groot, tmp_path / "rg")
    _venv_link(root)
    rel = root / "scripts" / "release"
    for step, stem, script in (("jax_suite", "jax_suite", "jax_suite.sh"),
                               ("texmo_gate", "texmo_gate", "texmo_gate.sh"),
                               ("model_gate", "model_gate", "model_gate.sh")):
        (rel / script).write_text(STUB_STEP.replace("@STEP@", step)
                                  .replace("@STEM@", stem))
        (rel / script).chmod(0o755)
    gd = tmp_path / "gate"

    def rg(*args, gate=gd, **env):
        r = subprocess.run(["bash", str(rel / "run_gates.sh"), "--smoke",
                            *args], capture_output=True, text=True,
                           env=_clean_env(RELEASE_GATE_DIR=str(gate),
                                          METALJAX_PLUGIN_PATH=str(BUNDLE),
                                          **env), timeout=900)
        last = [l for l in r.stdout.splitlines()
                if l.startswith("RELEASE_GATES_DONE")]
        return r.returncode, (last[-1] if last else ""), r.stdout + r.stderr

    rc, last, out = rg("--only", "jax", STUB_STATUS_jax_suite="REGRESSION")
    assert rc == 1 and "overall=PARTIAL(REGRESSION)" in last, out
    # the stale REGRESSION record stays the verdict of a later partial batch
    rc, last, out = rg("--only", "texmo")
    assert rc == 1 and "overall=PARTIAL(REGRESSION)" in last, out
    # a full clean batch
    rc, last, out = rg()
    assert rc == 0 and "overall=PASS" in last, out
    # a partial batch over clean records still never exits 0
    rc, last, out = rg("--only", "texmo")
    assert rc == 3 and "overall=PARTIAL(PASS)" in last, out
    # a directory holding another identity's records: refused
    other = tmp_path / "other"
    other.mkdir()
    (other / "plugin.txt").write_text("\t".join(
        ["run_gates", "t", "/b/frozen-x/p.dylib", "1" * 64, "f" * 64]) + "\n")
    rc, last, out = rg(gate=other)
    assert rc == 2 and "One gate directory measures one identity" in out, out


def test_r5_2_reference_pinned_by_content(setup):
    """Item 2 (V1): an uncommitted edit of the pin's whitelist / baseline
    is INCOMPLETE, never PASS; the record carries both sha256 and HEAD;
    summary.py requires them; the rm + --bootstrap route is refused."""
    base, tree, wl = setup
    root = _GROOT[0]
    dwl, dcounts = _default_pair()
    run = _run(tree, base / "run-sibling-c", "siblingfail")
    _install(wl)
    rc, rec, out = _diff(run, None, install=False)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    # (a) the new failure whitelisted by hand, not committed
    with open(dwl, "a") as f:
        f.write(_id(f"Spaced::{SPACED_B}") + "  # harness: hand-added\n")
    rc, rec, out = _diff(run, None, install=False)
    assert rec["status"] == "INCOMPLETE" and rc == 3, out
    assert "differs from HEAD" in (rec["references"]["whitelist"]["problem"]
                                   or ""), rec.get("references")
    _install(wl)
    # (b) a lowered baseline row, not committed: never PASS
    run_n = _run(tree, base / "run-nocollect-c", "nocollect")
    rows = list(csv.DictReader(l for l in open(dcounts)
                               if not l.startswith("#")))
    with open(dcounts, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            if r["file"] == "alpha_test.py":
                r = {**r, **{k: "0" for k in r if k != "file"}}
            w.writerow(r)
    rc, rec, out = _diff(run_n, None, install=False)
    assert rec["status"] != "PASS" and rc != 0, out
    _install(wl)
    # (c) the committed pair: recorded by content
    rc, rec, out = _diff(base / "run-base", None, install=False)
    assert (rc, rec["status"]) == (0, "PASS"), out
    head = _git(root, "rev-parse", "HEAD").strip()
    for name, f in (("whitelist", dwl), ("baseline", dcounts)):
        r = rec["references"][name]
        assert r["sha256"] == PI.sha256(f) and r["head"] == head, r
    # (d) rm the pair, then --bootstrap: refused (HEAD still has it)
    run_s = _run(tree, base / "run-sibling-rm", "siblingfail")
    dwl.unlink()
    dcounts.unlink()
    prev = base / "pinned-OLD3-failures.txt"
    prev.write_text(f"jax-v0.11.2/tests/alpha_test.py::Spaced::{SPACED_A}"
                    f"  # {KNOWN}\n")
    rc, rec, out = _diff(run_s, None, "--emit-whitelist", str(dwl),
                         "--bootstrap", "--previous", str(prev),
                         install=False)
    assert rc == 2 and not dwl.exists(), out
    _git(root, "checkout", "--", ".")
    _install(wl)


def test_r5_2_summary_requires_the_reference_content(tmp_path, groot):
    _GROOT[:] = [groot]
    r = _summary(_gate_dir(tmp_path, "a" * 64, references=False))
    assert r.returncode == 3 and "pinned by content" in r.stdout, r.stdout


def test_r5_3_emit_keeps_entries_that_are_not_fixed(subsetup):
    """Item 3 (V2): a whitelisted test whose failing iteration is now
    skipped is unverified, not FIXED: --emit-whitelist keeps it with its
    annotation and names it (round 4 dropped it silently)."""
    base, tree, wl = subsetup
    run = _run(tree, base / "run-xskip-k", "xskip")
    _install(wl)
    dwl, _ = _default_pair()
    rc, rec, out = _diff(run, wl, "--emit-whitelist", str(dwl),
                         "--accept-coverage-drop", "sub_test.py")
    assert rc == 0, out
    x = _id("Sub::test_x", "sub_test.py")
    line = next((l for l in dwl.read_text().splitlines()
                 if l.startswith(x + " ")), None)
    assert line and KNOWN in line, dwl.read_text()
    assert f"KEPT {x}" in out, out
    _commit_all(_GROOT[0], "regenerated pair")
    # when it fails again it is a KNOWN failure, not a new one
    rc, rec, out = _diff(base / "run-base", None, install=False)
    assert x not in rec["new_failures"], out
    _install(wl)


def _wheel_env(fakebin):
    """build_native_wheel.sh's: a stub uv first on PATH."""
    return _clean_env(
        PATH=f"{fakebin}:{_real_tools_first(os.environ['PATH'])}")


@needs_bundle
def test_r5_4_failed_verify_leaves_no_wheel(tmp_path):
    """Item 4 (I0): a wheel that fails verify-wheel is never left under a
    publishable name in --out (round 4 left it there)."""
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    (fakebin / "uv").write_text(
        "#!/bin/bash\nwhile [ $# -gt 0 ]; do [ \"$1\" = --out-dir ] && "
        "{ OUT=$2; shift; }; shift; done\n"
        f"exec \"{sys.executable}\" -c \"import sys, zipfile; "
        "z = zipfile.ZipFile(sys.argv[1] + '/metaljax-0.12.0-py3-none-"
        "macosx_14_0_arm64.whl', 'w'); z.writestr('junk.txt', 'x'); "
        "z.close()\" \"$OUT\"\n")
    (fakebin / "uv").chmod(0o755)
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "plugin.txt").write_text("\t".join(
        ["jax_suite", "t", "/b/frozen-x/p.dylib", "1" * 64, "a" * 64, "",
         "", "", "4" * 64]) + "\n")
    out = tmp_path / "out"
    env = _wheel_env(fakebin)
    r = subprocess.run(["bash", str(ROOT / "scripts" / "build_native_wheel.sh"),
                        "--bundle", str(BUNDLE.parent), "--gate-dir",
                        str(gate), "--out", str(out)],
                       capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode != 0, r.stdout + r.stderr
    left = sorted(p.name for p in out.iterdir()) if out.exists() else []
    assert not [n for n in left if n.endswith(".whl")], left
    assert any(n.endswith(".whl.UNVERIFIED") for n in left), left


def test_r5_5_releasing_uploads_one_verified_file():
    """Item 5 (I1): every upload in RELEASING.md names ONE file -- the
    verified wheel, its sha256 checked against verify-wheel.json -- never a
    glob or uv's dist/* default; no stale tag text."""
    text = (ROOT / "RELEASING.md").read_text()
    pubs = [l.strip() for l in text.splitlines()
            if l.strip().startswith("uv publish")]
    assert len(pubs) >= 2, pubs
    for l in pubs:
        cmd = l.split("#")[0]
        assert '"$W"' in cmd and "*" not in cmd, l
    assert "git tag v0.11.3" not in text
    assert "wheel_sha256" in text and "never a release artifact" in text
    assert "W=$(ls" not in text, "a glob picks the wheel"


LOADER_COPIES = ("scripts/release/stamp_run.py",
                 "scripts/pytest_plugin/mj_outcomes.py",
                 "scripts/bench_texmo_pjrt.py",
                 "scripts/model_bench/run_bench.py",
                 "scripts/model_bench/adapter_maxtext.py")


def test_r5_6_measured_processes_carry_the_loader_stamp():
    """Item 6 (I2): every measured process stamps the loader it ran with
    the same function (plugin_identity.LOADER_STAMP_SRC)."""
    src = PI.LOADER_STAMP_SRC.strip("\n")
    for rel in LOADER_COPIES:
        assert src in (ROOT / rel).read_text(), rel
    assert "stamp_run.py" in TEXMO_SH.read_text()


def test_r5_6_pytest_process_ran_another_loader(setup, tmp_path):
    """Item 6 (I2, the accidental half): pytest runs from the checkout's
    parent with `-m`, so a jax_plugins/ there shadows the hashed loader
    (round 4: identity unchanged, PASS).  The pytest processes' own stamps
    catch it."""
    base, tree, wl = setup
    files, *_ = PI.python_files(sys.executable)
    real = files["jax_plugins/metal/__init__.py"]
    t2 = _make_tree(tmp_path, PIN, {"alpha_test.py": ALPHA,
                                    "beta_test.py": BETA})
    _install(wl)
    run = _run(t2, tmp_path / "run-clean", "base", loader_sha=real)
    rc, rec, out = _diff(run, None, install=False)
    assert (rc, rec["status"]) == (0, "PASS"), out
    shadow = tmp_path / "jax_plugins" / "metal"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("# NOT THE GATED LOADER\n")
    run = _run(t2, tmp_path / "run-shadow", "base", loader_sha=real)
    rc, rec, out = _diff(run, None, install=False)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert "ran loader" in out, out


@needs_texmo_refs
def test_r5_6_texmo_wrong_loader_fails(tmp_path):
    bad = {"file": "/x/jax_plugins/metal/__init__.py", "sha256": "0" * 64}
    n = _sweep(tmp_path / "new.jsonl", loader=bad)
    rc, rec, out = _texmo(tmp_path, _check_log(tmp_path / "c.log"), 0,
                          _top_log(tmp_path / "t.log", n), 0,
                          tmp_path / "new.jsonl")
    assert rec.get("status") == "FAIL", out
    n = _sweep(tmp_path / "ok.jsonl")
    rc, rec, out = _texmo(tmp_path, _check_log(tmp_path / "c2.log"), 0,
                          _top_log(tmp_path / "t2.log", n), 0,
                          tmp_path / "ok.jsonl", check_loader=bad)
    assert rec.get("status") == "FAIL", out


def test_r5_6_model_wrong_loader_fails(tmp_path, groot):
    _GROOT[:] = [groot]
    bad = {"file": "/x/jax_plugins/metal/__init__.cpython-314-darwin.so",
           "sha256": TEXMO_LOADER}
    rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "raw.jsonl",
                                               loader=bad))
    assert rec.get("status") == "FAIL", out


def test_r5_7_model_baseline_is_the_last_release_by_name(tmp_path, groot):
    """Item 7 (I3): the baseline column is LEDGER_BASELINE by name, in the
    tracked, unmodified models.md (round 4: the rightmost bold column, any
    file -- a 1.5x regression PASSed against an appended column)."""
    _GROOT[:] = [groot]
    slow = _model_raw(tmp_path / "slow.jsonl", scale=1.5)
    appended = "".join(
        # a column whose name merely BEGINS with the baseline's (the shape a
        # later 0.12.0.1 column has) is never taken as the baseline
        l + (f" {MODEL_BASELINE}.1 |" if i == 0 else " ---: |" if i == 1 else
             f" **{float(l.split('**')[1]) * 1.5:g}** |")
        + "\n" for i, l in enumerate(LEDGER.strip().splitlines()))
    rc, rec, out = _model(tmp_path, slow, ledger_text=appended)
    assert rec.get("status") == "FAIL" and rec.get("regressed"), out
    # an uncommitted edit of the baseline column: never PASS
    raised = LEDGER.replace("**50.0**", "**80.0**").replace(
        "**10.0**", "**16.0**").replace("**30.0**", "**48.0**").replace(
        "**5.0**", "**8.0**")
    rc, rec, out = _model(tmp_path, slow, ledger_text=raised, commit=False)
    assert rec.get("status") == "FAIL", out
    # no column of that name: FAIL
    rc, rec, out = _model(tmp_path, _model_raw(tmp_path / "ok.jsonl"),
                          ledger_text=LEDGER.replace(f"| {MODEL_BASELINE} |",
                                                     "| an older release |"))
    assert rec.get("status") == "FAIL", out


def _fake_jax_interpreter(tmp, version="0.11.2", marker=None):
    """A wrapper around this interpreter whose importlib.metadata sees jax /
    jaxlib `version` (dist-info on PYTHONPATH) -- another venv's jax."""
    fake = tmp / f"fakejax-{version}"
    for dist in ("jax", "jaxlib"):
        d = fake / f"{dist}-{version}.dist-info"
        d.mkdir(parents=True)
        (d / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    w = tmp / f"py-{version}"
    w.write_text("#!/bin/bash\n"
                 + (f'echo run >> "{marker}"\n' if marker else "")
                 + f'export PYTHONPATH="{fake}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
                 f'exec "{sys.executable}" "$@"\n')
    w.chmod(0o755)
    return w


@needs_bundle
def test_r5_8_every_interpreter_has_the_pins_jax(tmp_path):
    """Item 8 (I4): an interpreter with another jax / jaxlib is refused
    outside --smoke (round 4: same identity, rc 0); plugin.txt's columns
    record every interpreter with its versions; an inherited MJ_PY is
    refused."""
    old = _fake_jax_interpreter(tmp_path)
    cmd = [sys.executable, str(ROOT / "scripts" / "release" /
                               "plugin_identity.py"), "check", str(BUNDLE),
           "--tsv", "--interpreter", sys.executable, "--interpreter",
           str(old)]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       env=_clean_env(), timeout=600)
    assert r.returncode == 2 and "not the pin's" in r.stderr, r.stderr
    r = subprocess.run(cmd + ["--smoke"], capture_output=True, text=True,
                       env=_clean_env(), timeout=600)
    assert r.returncode == 0, r.stderr
    interps = json.loads(r.stdout.strip().split("\t")[10])
    assert interps[str(old)]["jax"] == "0.11.2", interps
    assert interps[sys.executable]["jaxlib"] == PIN_VERSION, interps
    r = _gatelib("gate_require_plugin x", tmp_path,
                 METALJAX_PLUGIN_PATH=str(BUNDLE), MJ_PY=sys.executable)
    assert r.returncode == 2 and "inherited MJ_PY" in r.stdout, r.stdout


def test_r5_9_jax_xla_refused_pytest_for_the_jax_step():
    """Item 9 (I5): every JAX_* / XLA_* is refused unless allowlisted
    (JAX_DISABLE_JIT ran the suite op by op, recorded only in round 4);
    PYTEST_ADDOPTS / PYTEST_PLUGINS are refused for the jax step; MTL_* /
    METAL_* / VECLIB_* / PYTEST_* / PJRT_* / PYTHON* are recorded."""
    for k in ("JAX_DISABLE_JIT", "JAX_DEFAULT_MATMUL_PRECISION",
              "XLA_PYTHON_CLIENT_PREALLOCATE"):
        assert PI.refused_env({k: "1"}, smoke=True), k
    assert not PI.refused_env({"JAX_TRACEBACK_FILTERING": "off"})
    assert not PI.refused_env({"JAX_SMOKE_FILTER": "aot"}, smoke=True)
    assert PI.refused_env({"JAX_SMOKE_FILTER": "aot"}, smoke=False)
    assert not PI.refused_env({"JAX_SUITE_WHITELIST": "/x"}, smoke=True)
    for k in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        assert PI.refused_env({k: "-x"}, pytest=True), k
        assert not PI.refused_env({k: "-x"}, pytest=False), k
    rec = PI.recorded_env({"MTL_SHADER_VALIDATION": "1", "METAL_DEVICE_WRAPPER_TYPE": "1",
                           "VECLIB_MAXIMUM_THREADS": "1", "PYTEST_ADDOPTS": "-x",
                           "PJRT_NAMES_AND_LIBRARY_PATHS": "x", "PYTHONPATH": "/x",
                           "HOME": "/h"})
    assert set(rec) == {"MTL_SHADER_VALIDATION", "METAL_DEVICE_WRAPPER_TYPE",
                        "VECLIB_MAXIMUM_THREADS", "PYTEST_ADDOPTS",
                        "PJRT_NAMES_AND_LIBRARY_PATHS", "PYTHONPATH"}, rec


def test_r5_9_pytest_addopts_in_the_run_is_incomplete(setup):
    base, tree, wl = setup
    run = _run(tree, base / "run-addopts", "base",
               PYTEST_ADDOPTS="--strict-markers")
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert "PYTEST_ADDOPTS" in out, out


def test_r5_10_unlock_removes_only_its_own_lock(tmp_path):
    """Item 10 (I6): on a SCRATCH lock directory (never the machine's):
    an inherited MJ_LOCK_HELD=1, or a lock re-taken by another job, is never
    removed by gate_unlock (round 4 removed both)."""
    lock = tmp_path / "lock"

    def sh(script, **env):
        return subprocess.run(
            ["bash", "-c", f'. "{GATELIB}"; MJ_LOCK="{lock}"; {script}'],
            capture_output=True, text=True, timeout=120,
            env=_clean_env(RELEASE_GATE_DIR=str(tmp_path / "g"), **env))
    lock.mkdir()
    (lock / "owner").write_text("999 another-job\n")
    sh("gate_unlock", MJ_LOCK_HELD="1")
    assert lock.is_dir() and (lock / "owner").is_file(), \
        "an inherited MJ_LOCK_HELD=1 removed another job's lock"
    assert (lock / "owner").read_text() == "999 another-job\n"
    shutil.rmtree(lock)
    r = sh(f'gate_lock; echo "777 another-job" > "{lock}/owner"; gate_unlock')
    assert lock.is_dir() and "777" in (lock / "owner").read_text(), r.stdout
    shutil.rmtree(lock)
    r = sh("gate_lock; gate_unlock")
    assert not lock.exists(), r.stdout + r.stderr


def _wheel(path, ep=None, requires=None, tag=None):
    tag = tag or _hatch_tag(ROOT)
    name = path / f"metaljax-0.12.0-py3-none-{tag}.whl"
    import zipfile
    di = "metaljax-0.12.0.dist-info"
    with zipfile.ZipFile(name, "w") as z:
        z.writestr("jax_plugins/metal/__init__.py", "# loader\n")
        z.writestr(f"{di}/entry_points.txt",
                   ep or "[jax_plugins]\nmetal = jax_plugins.metal\n")
        z.writestr(f"{di}/METADATA", "Metadata-Version: 2.4\nName: metaljax\n"
                   "Version: 0.12.0\n" + "".join(
                       f"Requires-Dist: {x}\n" for x in (requires or [
                           d for d in __import__("tomllib").loads((
                               ROOT / "pyproject.toml").read_text())[
                               "project"]["dependencies"]
                           if d.startswith(("jax>", "jaxlib>"))] + [
                           "numpy", "ml-dtypes"])))
        z.writestr(f"{di}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: false\n"
                   f"Tag: py3-none-{tag}\n")
    return name


def _hatch_tag(root):
    import re
    return re.search(r'build_data\["tag"\]\s*=\s*"([^"]+)"',
                     (root / "hatch_build.py").read_text()).group(1).split(
                         "-", 2)[2]


def test_r5_11_verify_wheel_checks_the_dist_info(tmp_path):
    """Item 11 (I7): entry_points.txt, Requires-Dist jax / jaxlib and the
    WHEEL tag (the one hatch_build.py declares) are verified (round 4
    skipped the whole dist-info)."""
    def dist_problems(w):
        rec = PI.verify_wheel(w, tmp_path / "nobundle", want_identity="x")
        return [p for p in rec["problems"] if any(
            k in p for k in ("entry_points", "Requires-Dist", "Tag",
                             "carry the tag"))]
    good = tmp_path / "good"
    good.mkdir()
    assert dist_problems(_wheel(good)) == []
    for kind, kw in (("entry_points", {"ep": "[jax_plugins]\nmetal = "
                                       "jax_plugins.metal\nevil = evil\n"}),
                     ("Requires-Dist", {"requires": ["jax>=0.11", "jaxlib"]}),
                     ("Tag", {"tag": "macosx_99_0_arm64"})):
        d = tmp_path / kind
        d.mkdir()
        probs = dist_problems(_wheel(d, **kw))
        assert any(kind in p for p in probs), (kind, probs)
    # the tag follows hatch_build.py, it is not hard-coded (the alt root
    # declares a tag the real hatch_build.py never will; macosx_26_0 was
    # used here until it became the real tag at 0.12.0a1)
    alt = tmp_path / "altroot"
    alt.mkdir()
    shutil.copy(ROOT / "pyproject.toml", alt)
    (alt / "hatch_build.py").write_text(
        'build_data["tag"] = "py3-none-macosx_98_0_arm64"\n')
    import zipfile
    w = _wheel(good)
    zf = zipfile.ZipFile(w)
    di = {n.split("/", 1)[1]: n for n in zf.namelist() if ".dist-info/" in n}
    probs, _ = PI.dist_info_problems(w, zf, di, root=alt)
    assert any("macosx_98_0_arm64" in p for p in probs), probs


TEXMO_STUB_DRIVER = r'''
import csv, json, os, sys
def configs_from_csv(path):
    return [(r["name"], r["spec"], r["precision"], int(r["batch"]),
             int(r["length"])) for r in csv.DictReader(open(path))]
def configs_from_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]
if __name__ == "__main__":
    print(f"plugin: {os.environ['METALJAX_PLUGIN_PATH']} (1.0 MB)")
    print("ok     c000               spec                                           x 1s")
    print("SUMMARY: 1 ok (0 via sensitivity scaling), 0 decline, 0 FAIL, 0 error, of 1")
'''
TEXMO_STUB_BENCH = r'''
import json, os, sys, time
out = sys.argv[sys.argv.index("--out") + 1]
with open(out, "w") as f:
    f.write(json.dumps({"spec": "s", "ms_step": 1.0, "platform": "metal",
                        "gate_identity": os.environ.get("METALJAX_GATE_IDENTITY"),
                        "run_started": time.time()}) + "\n")
print(f"SUMMARY: 1 ok, 0 error -> {out}")
'''
TEXMO_STUB_CMP = r'''
def load(path, platform):
    return {}
def geomean(xs):
    return 1.0
if __name__ == "__main__":
    print("stub compare")
'''


@needs_bundle
def test_r5_12_texmo_sweep_under_the_gate_dir_never_a_reference(tmp_path, groot):
    """Item 12 (I8): GATE_DATE naming a tracked sweep is refused before any
    work (round 4 rm'd and rewrote notes/data/texmo-topconfs-2026-09-27.
    jsonl); an alpha snapshot (GATE_DATE=0.12.0a1, no --smoke) writes the
    sweep under the gate directory and copies it to notes/data after the
    report (stubbed drivers, no GPU work)."""
    root = _copy_root(groot, tmp_path / "tx")
    _venv_link(root)
    # METALJAX_GATE_LOCK=0 below: a TEST lock held by "the caller" (gate_lock
    # refuses a 0 with no lock since round 4 of the release prep)
    gl = root / "scripts" / "release" / "gatelib.sh"
    _with_test_lock(gl, gl, tmp_path / "lock")
    (tmp_path / "lock").mkdir()
    # (the owner's pid must be a caller of the step: this test's own pid)
    (tmp_path / "lock" / "owner").write_text(f"{os.getpid()} the-test\n")
    (root / "plugin-native").mkdir()
    (root / "plugin-native" / "texmo_gate.py").write_text(TEXMO_STUB_DRIVER)
    (root / "scripts" / "bench_texmo_pjrt.py").write_text(TEXMO_STUB_BENCH)
    (root / "scripts" / "texmo_topconfs_compare.py").write_text(TEXMO_STUB_CMP)
    (root / "benchmarks").mkdir()
    (root / "benchmarks" / "texmo-suite.csv").write_text(
        "name,spec,precision,batch,length,mode\nc000,s,fp32,1,1,scan\n")
    (root / "top_confs.jsonl").write_text('{"spec": "s"}\n')
    # the anchor and the CURRENT last-release default (2026-09-27 until
    # 0.12.0 shipped); GATE_DATE below names the latter's date
    prev_ref = TEXMO_DEFAULT_REFS["prev_release"]
    prev_date = re.fullmatch(r"notes/data/texmo-topconfs-(.+)\.jsonl",
                             prev_ref).group(1)
    for ref in ("notes/data/topconfs16k-metal-2026-08-22.jsonl", prev_ref):
        (root / ref).write_text('{"SENTINEL": "tracked reference"}\n')
    _commit_all(root, "texmo root")
    prev = root / prev_ref
    sh = root / "scripts" / "release" / "texmo_gate.sh"

    def run(gate_date, gd):
        return subprocess.run(
            ["bash", str(sh)], capture_output=True, text=True, timeout=900,
            env=_clean_env(RELEASE_GATE_DIR=str(gd), GATE_DATE=gate_date,
                           METALJAX_PLUGIN_PATH=str(BUNDLE),
                           METALJAX_GATE_LOCK="0"))
    r = run(prev_date, tmp_path / "g1")
    assert r.returncode == 2, r.stdout + r.stderr
    assert prev.read_text() == '{"SENTINEL": "tracked reference"}\n'
    r = run("0.12.0a1", tmp_path / "g2")
    sweep = tmp_path / "g2" / "texmo-topconfs-0.12.0a1.jsonl"
    copy = root / "notes" / "data" / "texmo-topconfs-0.12.0a1.jsonl"
    assert sweep.is_file() and (tmp_path / "g2" / "texmo_gate.json").is_file(), \
        r.stdout + r.stderr
    assert copy.is_file() and copy.read_bytes() == sweep.read_bytes(), r.stdout
    assert prev.read_text() == '{"SENTINEL": "tracked reference"}\n'


@needs_bundle
def test_r5_13_freeze_through_a_solib_symlink(tmp_path):
    """Item 13: a bazel-bin plugin resolves libmlx through
    _solib_*/ SYMLINKS; the metallib and VENDOR_STAMP sit beside the real
    file (round 4 died: 'no mlx.metallib beside ...')."""
    bb = tmp_path / "bazel-bin"
    (bb / "metal").mkdir(parents=True)
    shutil.copy(BUNDLE, bb / "metal" / BUNDLE.name)
    vend = tmp_path / "vendored"
    (vend / "lib").mkdir(parents=True)
    solib = bb / "_solib_darwin_arm64" / "_U_A_Amlx_S_S_Clibmlx_Uimport___Ulib"
    solib.mkdir(parents=True)
    for lib in ("libmlx_metaljax.dylib", "libjaccl_metaljax.dylib"):
        shutil.copy(BUNDLE.parent / "mlx" / "lib" / lib, vend / "lib" / lib)
        os.symlink(vend / "lib" / lib, solib / lib)
    (vend / "lib" / "mlx.metallib").write_bytes(b"fake metallib")
    (vend / "VENDOR_STAMP").write_text("synthetic\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "release" /
                                            "plugin_identity.py"), "freeze",
                        str(bb / "metal" / BUNDLE.name), "--tag", "solib",
                        "--root", str(tmp_path / "frozen")],
                       capture_output=True, text=True, env=_clean_env(),
                       timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    dest = Path(r.stdout.strip().splitlines()[-1]).parent
    assert (dest / "mlx" / "lib" / "mlx.metallib").read_bytes() == \
        b"fake metallib"
    assert (dest / "mlx" / "VENDOR_STAMP").read_text() == "synthetic\n"
    assert not any(p.is_symlink() for p in dest.rglob("*"))


def test_r5_v4_failed_file_id_entry_is_unresolved(setup):
    """Nit V4: a FAILED entry that is a bare file id names no test."""
    base, tree, wl = setup
    v = _variant(base, wl, "fileid", lambda t: t + f"{PIN}/tests/beta_test.py"
                 f"  # harness: a stale file id\n")
    rc, rec, out = _diff(base / "run-base", v)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


def test_final_summary_over_a_smoke_only_directory_is_not_pass(tmp_path,
                                                               groot):
    """Final review: a gate directory that holds only a SMOKE batch (its
    steps.tsv says PASS, its records are *-smoke.json) never reads PASS for
    the non-smoke summary -- a step with no record of this mode is NOT RUN."""
    _GROOT[:] = [groot]
    gd = _gate_dir(tmp_path, "a" * 64)
    for stem in ("jax_suite", "texmo_gate", "model_gate"):
        (gd / f"{stem}.json").rename(gd / f"{stem}-smoke.json")
    (gd / "steps.tsv").write_text("".join(
        f"{k}\tPASS\t1.0\t0\n" for k in ("jax", "texmo", "models")))
    r = _summary(gd)
    assert r.returncode != 0, r.stdout
    assert "**Overall: PASS**" not in r.stdout, r.stdout
    assert "NOT RUN" in r.stdout, r.stdout


def test_final_failed_rebuild_leaves_no_older_wheel(tmp_path):
    """Final review: a rebuild that fails BEFORE the build (a typo'd
    --gate-dir, a wrong --bundle, an unknown argument) removes the older
    verified wheel and its verify-wheel.json from --out -- an older wheel is
    never left publishable beside a newer gate."""
    script = str(ROOT / "scripts" / "build_native_wheel.sh")
    cases = (["--bundle", str(BUNDLE.parent), "--gate-dir",
              str(tmp_path / "no-such-gate")],
             ["--bundle", str(tmp_path / "no-such-bundle"), "--gate-dir",
              str(tmp_path)],
             ["--bundle", str(BUNDLE.parent), "--gate-dir", str(tmp_path),
              "--bogus"],
             ["--gate-dir", str(tmp_path)])
    for n, args in enumerate(cases):
        out = tmp_path / f"out{n}"
        out.mkdir()
        (out / "metaljax-0.12.0-py3-none-macosx_26_0_arm64.whl").write_text("x")
        (out / "verify-wheel.json").write_text("{}")
        r = subprocess.run(["bash", script, *args, "--out", str(out)],
                           capture_output=True, text=True, env=_clean_env(),
                           timeout=600)
        assert r.returncode != 0, (args, r.stdout + r.stderr)
        assert sorted(p.name for p in out.iterdir()) == [], (args, r.stderr)


# ===========================================================================
# release prep 0.12.0 -- the one-hold overnight run.  Every driver runs from
# a COPY of its scripts whose machine-lock path is replaced by a test
# directory (each test asserts the replacement happened), with HOME pointing
# into the test's tmp directory (the interpreters ~/.cache/metaljax-bench/...
# are stubs there) and stub system tools first on PATH.
# ===========================================================================

REAL_LOCK = "/tmp/metaljax-bench.lock"
ENV_STRIP = ("GUARD_", "BENCH_", "MJ_INGEST_", "KMP_", "MAXTEXT_", "KERAS_",
             "RELEASE_GATE_DIR", "GATE_DATE", "MJ_DEBUG", "MX_SETTLE_MAX",
             "C3_", "FAKE_")


def _exe(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def _with_test_lock(src, dest, lock):
    """Copy a script, its machine lock replaced by `lock` (exactly once)."""
    text = src.read_text()
    line = f"LOCK={REAL_LOCK}\n"
    if src.name == "c3_lock.sh":
        line = f"C3_LOCK={REAL_LOCK}\n"
    assert text.count(line) == 1, f"{src}: no single {line!r}"
    new = text.replace(line, line.replace(REAL_LOCK, str(lock)))
    assert REAL_LOCK not in new, f"{src}: another use of the real lock"
    _exe(dest, new)


def _env(tmp, **extra):
    env = {k: v for k, v in _clean_env().items()
           if not k.startswith(ENV_STRIP)}
    env.update(HOME=str(tmp / "home"),
               PATH=f"{tmp / 'bin'}:{_TOOL_DIR}:/usr/bin:/bin:/usr/sbin:/sbin",
               PYTHONDONTWRITEBYTECODE="1")
    env.update(extra)
    return env


# stub system tools: a quiet machine that never makes a test wait
STUB_VM_STAT = r'''#!/bin/bash
echo "Mach Virtual Memory Statistics: (page size of 16384 bytes)"
echo "Pages free:                               100000."
echo "Pages wired down:                         100000."
echo "Anonymous pages:                          100000."
echo "Pages occupied by compressor:                  0."
echo "File-backed pages:                        100000."
'''
STUB_SYSCTL = r'''#!/bin/bash
if [ "$*" = "-n vm.swapusage" ]; then
  echo "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)"
else exec /usr/sbin/sysctl "$@"; fi
'''
# sleep: a sleep of 10 s or more (the settle / between-row / between-phase
# sleeps, part of a row's envelope) is recorded and returns at once (with
# FAKE_SLEEP_REAL set it is recorded and real); a shorter one (a 2 s wait
# for children, mem_guard.sh's sample period) is real
STUB_SLEEP = r'''#!/bin/bash
if [ "${1%%.*}" -ge 10 ] 2>/dev/null; then
  [ -n "${FAKE_SLEEP_LOG:-}" ] && echo "$1" >> "$FAKE_SLEEP_LOG"
  [ -n "${FAKE_SLEEP_REAL:-}" ] && exec /bin/sleep "$@"
  exit 0
fi
exec /bin/sleep "$@"
'''


def _stub_tools(tmp):
    b = tmp / "bin"
    _exe(b / "vm_stat", STUB_VM_STAT)
    _exe(b / "sysctl", STUB_SYSCTL)
    _exe(b / "sleep", STUB_SLEEP)
    return b


# a stub interpreter: records how it was called and under which lock owner,
# writes a plausible record (run_bench.py's jsonl, adapter_maxtext.py's
# RESULT line, row15_forensics.py's RESULT: probes), exits with FAKE_RC's
# status for its bench id.  FAKE_NOTOK: bench ids whose record says
# ok=false / has no RESULT line (exit 0, as run_bench.py on
# RESOURCE_EXHAUSTED); FAKE_OTHER_IDENT: bench ids whose record carries
# another identity; FAKE_MODEL_SECS: stay loaded that long, and take 2 s to
# tear down on TERM (logging the lock owner at each end)
FAKE_PY = r'''#!/bin/bash
owner() { cat "$FAKE_LOCK/owner" 2>/dev/null || echo NONE; }
{ printf '%s' "$0"; printf ' %q' "$@"
  printf ' | lock=%s | identity=%s\n' "$(owner)" "${METALJAX_GATE_IDENTITY:-NONE}"; } >> "$FAKE_LOG"
spec=${2:-}; [ "$(basename "${1:-}")" = row15_forensics.py ] && spec=${3:-}
out=""; prev=""
for a in "$@"; do [ "$prev" = --out ] && out=$a; prev=$a; done
/bin/sleep 0.05
if [ -n "${FAKE_MODEL_SECS:-}" ]; then
  trap 'trap "" TERM; echo "model TERM $spec | lock=$(owner)" >> "$FAKE_LOG"; /bin/sleep 2
        echo "model exit $spec (TERM) | lock=$(owner)" >> "$FAKE_LOG"; exit 143' TERM
  /bin/sleep "$FAKE_MODEL_SECS" & wait $!
  echo "model exit $spec (done) | lock=$(owner)" >> "$FAKE_LOG"
fi
rc=0
for kv in ${FAKE_RC:-}; do [ "${kv%%=*}" = "$spec" ] && rc=${kv#*=}; done
ok=true; ident=${METALJAX_GATE_IDENTITY:-}
case " ${FAKE_NOTOK:-} " in *" $spec "*) ok=false;; esac
case " ${FAKE_OTHER_IDENT:-} " in *" $spec "*) ident=$(printf 'd%.0s' {1..64});; esac
if [ -n "$out" ]; then
  echo "{\"id\": \"$spec\", \"ok\": $ok, \"decode_ms_tok\": 1.0, \"gate_identity\": \"$ident\"}" >> "$out"
elif [ "$(basename "${1:-}")" = row15_forensics.py ]; then
  for pr in run draws decode; do
    [ "$ok" = true ] || [ "$pr" != decode ] || continue
    echo "RESULT:{\"probe\": \"$pr\", \"gate_identity\": \"$ident\"}"
  done
elif [ "$ok" = true ]; then
  echo "RESULT {\"decode_ms_tok\": 1.0, \"gate_identity\": \"$ident\"}"
fi
exit $rc
'''


def _fake_venvs(home, *rel):
    b = home / ".cache" / "metaljax-bench"
    for r in rel:
        _exe(b / r, FAKE_PY)
    return b


def _start(cmd, env, cwd=None):
    """A driver in its own session, so a test can stop every process it
    started (a killed waiter must not keep polling a test lock)."""
    return subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)


def _stop(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):   # (a group of zombies)
        pass
    return p.communicate()[0]


def _cells(log):
    return log.read_text().splitlines() if log.exists() else []


def test_relprep_a_final_run_runs_inside_a_callers_hold(tmp_path):
    """final_run.sh with METALJAX_GATE_LOCK=0 runs every cell inside the
    caller's hold and leaves its lock alone; without the switch it waits
    for that lock (before the fix it always waited: the one-hold overnight
    run deadlocked in the model step)."""
    root = tmp_path / "root"
    lock = tmp_path / "lock"
    fr = root / "scripts" / "model_bench" / "final_run.sh"
    _with_test_lock(ROOT / "scripts" / "model_bench" / "final_run.sh", fr, lock)
    home = tmp_path / "home"
    b = _fake_venvs(home, "venvs/gemma/bin/python", "venvs/bench/bin/python",
                    "maxtext/venv0121/bin/python")
    (b / "logs").mkdir(parents=True)
    _stub_tools(tmp_path)
    lock.mkdir()
    # the holder is a caller of final_run.sh: this test's own pid
    holder = f"{os.getpid()} the-outer-holder"
    (lock / "owner").write_text(holder + "\n")
    log = tmp_path / "cells.log"
    env = _env(tmp_path, FAKE_LOG=str(log), FAKE_LOCK=str(lock))

    r = subprocess.run(["bash", str(fr)], capture_output=True, text=True,
                       env={**env, "METALJAX_GATE_LOCK": "0"}, timeout=60)
    assert r.returncode == 0 and "FINAL_RUN_DONE" in r.stdout, r.stdout + r.stderr
    cells = _cells(log)
    assert len(cells) == 25, cells
    assert all(c.endswith(f"lock={holder} | identity=NONE")
               for c in cells), cells
    assert (lock / "owner").read_text() == holder + "\n"

    log.unlink()
    p = _start(["bash", str(fr)], env)       # no switch: it must wait
    time.sleep(4)
    assert p.poll() is None, _stop(p)
    _stop(p)
    assert _cells(log) == [], "a cell ran without the lock"
    assert (lock / "owner").read_text() == holder + "\n"


def test_relprep_a_lock_switch_takes_0_or_1_only(tmp_path):
    """final_run.sh and gatelib.sh's gate_lock take METALJAX_GATE_LOCK=0 or 1
    only, and 0 only while a lock with an owner file exists whose owner pid
    is a caller (as c3_lock.sh's c3_switch_check): a 0 typed outside a
    lock-holding script, beside another job's lock, or a typo, is refused
    (exit 2) before anything runs (before round 4 both read anything but 1
    as "the caller holds it" and ran with no lock; before round 5 any
    owner was taken for the caller)."""
    root = tmp_path / "root"
    lock = tmp_path / "lock"
    fr = root / "scripts" / "model_bench" / "final_run.sh"
    _with_test_lock(ROOT / "scripts" / "model_bench" / "final_run.sh", fr, lock)
    gl = root / "scripts" / "release" / "gatelib.sh"
    _with_test_lock(ROOT / "scripts" / "release" / "gatelib.sh", gl, lock)
    _venv_link(root)
    home = tmp_path / "home"
    b = _fake_venvs(home, "venvs/gemma/bin/python", "venvs/bench/bin/python",
                    "maxtext/venv0121/bin/python")
    (b / "logs").mkdir(parents=True)
    _stub_tools(tmp_path)
    log = tmp_path / "cells.log"
    env = _env(tmp_path, FAKE_LOG=str(log), FAKE_LOCK=str(lock),
               RELEASE_GATE_DIR=str(tmp_path / "gate"))

    def final_run(value):
        return subprocess.run(["bash", str(fr)], capture_output=True, text=True,
                              env={**env, "METALJAX_GATE_LOCK": value},
                              timeout=60)

    def gate_lock(value):
        return subprocess.run(
            ["bash", "-c", '. "$1"; gate_lock; echo "AFTER rc=$?"', "_", str(gl)],
            capture_output=True, text=True,
            env={**env, "METALJAX_GATE_LOCK": value}, timeout=60)

    for value, why in (("0", "nobody holds"), ("yes", "METALJAX_GATE_LOCK=yes"),
                       ("2", "METALJAX_GATE_LOCK=2")):
        r = final_run(value)
        assert r.returncode == 2 and why in r.stderr, (value, r.stdout + r.stderr)
        assert "FINAL_RUN_DONE" not in r.stdout and _cells(log) == [], r.stdout
        r = gate_lock(value)
        assert r.returncode == 2 and why in r.stdout, (value, r.stdout + r.stderr)
        assert "AFTER" not in r.stdout, r.stdout
    assert not lock.exists()
    # 0 with a lock whose owner is a caller (this test's pid): accepted, the
    # lock left alone
    lock.mkdir()
    holder = f"{os.getpid()} the-outer-holder"
    (lock / "owner").write_text(holder + "\n")
    r = gate_lock("0")
    assert r.returncode == 0 and "AFTER rc=0" in r.stdout and \
        f"held by the caller ({holder})" in r.stdout, r.stdout
    r = final_run("0")
    assert r.returncode == 0 and "FINAL_RUN_DONE" in r.stdout, r.stdout + r.stderr
    assert len(_cells(log)) == 25 and (lock / "owner").read_text() == holder + "\n"
    log.unlink()
    # ... but not another job's lock (fix round 5, c3_switch_check's rule): a
    # live process that is no caller (a sibling), pid 1, a dead pid, a
    # non-numeric or blank-led owner -- refused, nothing runs, lock left alone
    other = subprocess.Popen(["/bin/sleep", "60"])
    try:
        for owner in (f"{other.pid} another-job", "1 launchd", "999999 gone",
                      "x-job", f" {os.getpid()} blank-led"):
            (lock / "owner").write_text(owner + "\n")
            r = final_run("0")
            assert r.returncode == 2 and "not by a caller" in r.stderr, \
                (owner, r.stdout + r.stderr)
            r = gate_lock("0")
            assert r.returncode == 2 and "not by a caller" in r.stdout and \
                "AFTER" not in r.stdout, (owner, r.stdout)
            assert _cells(log) == [] and \
                (lock / "owner").read_text() == owner + "\n"
    finally:
        other.kill()
        other.wait()
    # ... but an empty owner file is not an owner
    (lock / "owner").write_text("")
    r = final_run("0")
    assert r.returncode == 2 and "nobody holds" in r.stderr, r.stderr
    r = gate_lock("0")
    assert r.returncode == 2 and "AFTER" not in r.stdout, r.stdout
    assert _cells(log) == []


STUB_IDENTITY = r'''import json, os, sys
a = sys.argv[1:]
if os.environ.get("FAKE_LOG"):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write("identity " + " ".join(a) + "\n")
if a[0] == "check":
    if "--json" in a:
        open(a[a.index("--json") + 1], "w").write("{}")
    print("\t".join([a[1], os.environ.get("FAKE_SHA", "1" * 64),
                     os.environ.get("FAKE_IDENT", "e" * 64),
                     "/b/mlx/lib/libmlx_metaljax.dylib", "2" * 64, "3" * 64,
                     "4" * 64, "/src/jax_plugins/metal/__init__.py",
                     json.dumps({}), "5" * 64, json.dumps({})]))
    sys.exit(int(os.environ.get("FAKE_IDENT_RC", "0")))
'''
# date: the first `date +%F` of the run answers one day, every later one the
# next (a gate started before midnight)
STUB_DATE = r'''#!/bin/bash
if [ "$*" = "+%F" ]; then
  n=$(cat "$FAKE_DATE_N" 2>/dev/null || echo 0); echo $((n + 1)) > "$FAKE_DATE_N"
  if [ "$n" -eq 0 ]; then echo 2026-11-22; else echo 2026-11-23; fi
else exec /bin/date "$@"; fi
'''
STUB_ENV_STEP = r'''#!/usr/bin/env bash
echo "@STEP@ GATE_DATE=${GATE_DATE-UNSET} RELEASE_GATE_DIR=${RELEASE_GATE_DIR-UNSET}" >> "$FAKE_LOG"
HERE=$(dirname "$0"); . "$HERE/gatelib.sh"
gate_init
echo '{"status": "PASS", "headline": "stub", "markdown": "### stub"}' > "$GATE_DIR/@STEM@.json"
'''
STUB_SUMMARY = r'''import sys
a = sys.argv
open(a[a.index("--verdict-out") + 1], "w").write("PASS\n")
'''


def test_relprep_b_run_gates_steps_share_the_parents_gate_dir(tmp_path):
    """Every step of run_gates.sh sees the parent's GATE_DATE and gate
    directory, also when `date` moves past midnight during the run (before
    the fix each step recomputed the date: the later steps wrote into the
    next day's directory and read ERROR here)."""
    root = tmp_path / "root"
    rel = root / "scripts" / "release"
    for f in ("run_gates.sh", "gatelib.sh"):
        _exe(rel / f, (ROOT / "scripts" / "release" / f).read_text())
    (rel / "plugin_identity.py").write_text(STUB_IDENTITY)
    (rel / "summary.py").write_text(STUB_SUMMARY)
    for step, stem in (("jax_suite", "jax_suite"), ("texmo_gate", "texmo_gate"),
                       ("model_gate", "model_gate")):
        _exe(rel / f"{step}.sh", STUB_ENV_STEP.replace("@STEP@", step)
             .replace("@STEM@", stem))
    _venv_link(root)
    plugin = tmp_path / "frozen-x" / "libmetal_pjrt_native.dylib"
    plugin.parent.mkdir()
    plugin.write_text("plugin")
    _exe(tmp_path / "bin" / "date", STUB_DATE)
    log = tmp_path / "steps.log"
    env = _env(tmp_path, FAKE_LOG=str(log),
               FAKE_DATE_N=str(tmp_path / "date.n"),
               METALJAX_PLUGIN_PATH=str(plugin), METALJAX_GATE_LOCK="0")
    r = subprocess.run(["bash", str(rel / "run_gates.sh")], capture_output=True,
                       text=True, env=env, timeout=300)
    gd = tmp_path / "home" / ".cache/metaljax-bench/logs/release-gate/2026-11-22"
    seen = [l for l in log.read_text().splitlines()
            if not l.startswith("identity ")]
    assert seen == [f"{s} GATE_DATE=2026-11-22 RELEASE_GATE_DIR={gd}"
                    for s in ("jax_suite", "texmo_gate", "model_gate")], \
        r.stdout + r.stderr + "\n".join(seen)
    steps = [l.split("\t")[:2] for l in
             (gd / "steps.tsv").read_text().splitlines()]
    assert steps == [["jax", "PASS"], ["texmo", "PASS"], ["models", "PASS"]], \
        r.stdout
    assert r.returncode == 0 and "overall=PASS" in r.stdout, r.stdout


def test_relprep_c_summary_ignores_gatelibs_own_exports(tmp_path, groot):
    """summary.py: no "(differs between steps)" when the only difference
    between the steps' environments is the three variables gatelib.sh
    exports after the first step's check; a real difference still shows."""
    _GROOT[:] = [groot]
    gd = _gate_dir(tmp_path, "a" * 64)

    def rewrite(extra_on_last=None):
        rows = []
        for i, line in enumerate((gd / "plugin.txt").read_text().splitlines()):
            f = line.split("\t")
            env = {"METALJAX_PLUGIN_PATH": "/b/frozen-x/p.dylib"}
            if i:                          # exported by the first step
                env.update(METALJAX_PLUGIN_SHA256="1" * 64,
                           METALJAX_GATE_IDENTITY="a" * 64)
            if extra_on_last and i == 3:
                env.update(extra_on_last)
            f[10] = json.dumps(env)
            rows.append("\t".join(f))
        (gd / "plugin.txt").write_text("\n".join(rows) + "\n")
        md = gd / "summary-test.md"
        r = subprocess.run([sys.executable, str(_paths(_GROOT[0])[2]),
                            "--gate-dir", str(gd), "--out", str(md)],
                           capture_output=True, text=True, env=_clean_env())
        return r, md.read_text()

    r, text = rewrite()
    assert "Environment at each step start" in text, text
    assert "differs between steps" not in text, text
    r, text = rewrite({"METALJAX_GATE_LOCK": "0"})
    assert "differs between steps" in text, text


# ---- the big-memory rows (scripts/model_bench/stage_c3.sh) ----------------

C3_SCRIPTS = ("stage_c3.sh", "c3_lock.sh", "c3_row.sh", "c3_row12_mixtral.sh",
              "c3_maxtext_cell.sh", "c3_bench_cell.sh", "c3_redraw_cell.sh")
# test stub of mem_guard.sh: records the budget, the row's environment and
# the command, then runs the command
STUB_MEM_GUARD = r'''#!/usr/bin/env bash
BUDGET=$1; LOG=$2; shift 2
mkdir -p "$(dirname "$LOG")"
echo "# guard budget_gb=$BUDGET sys_gb=${GUARD_SYS_GB:-100} rss_gb=${GUARD_RSS_GB:-110} cmd=$*" > "$LOG"
"$FAKE_JSON_PY" - "$BUDGET" "$LOG" "$@" >> "$FAKE_GUARD_LOG" <<'PY'
import json, os, sys
keep = ("GUARD_", "BENCH_", "MJ_INGEST_", "METALJAX_", "MAXTEXT_", "JAX_",
        "KERAS_", "KMP_", "MX_SETTLE_MAX", "MJ_DEBUG")
print(json.dumps({"budget": sys.argv[1], "log": sys.argv[2],
                  "cmd": sys.argv[3:],
                  "env": {k: v for k, v in os.environ.items()
                          if k.startswith(keep)}}))
PY
"$@"
rc=$?
echo "# child exit=$rc killed=0" >> "$LOG"
exit $rc
'''
C3_IDENT = "e" * 64
# Every cell of the default rows, in order, with its 0.11.9 envelope: the
# mem_guard budget, the variables the measured process got, the interpreter
# and its arguments.  Sources (B = ~/.cache/metaljax-bench/logs):
# B/gate-0.11.9/models/stageC3.sh:54-55 (15t), :61-65 (15d), :74-79 (9, 8,
# 17a, 17b), :111/:113 (10m), :119 (21), :123 (c4 row 7); gate_model.sh:49-57
# (the per-route variables of 15t, 9, 8, 17a, 17b); row12_gate.sh:17-18 and
# :47-55 (12); B/head-final/mx.sh:50-54, bn.sh:48-52, run.sh:49-52; the
# flight-log headers of the 0.11.9 cells (B/gate-0.11.9/models/*-0927-*,
# B/head-final/*g0119*) confirm every budget / sys / rss guard.
BENCH_PY = "venvs/bench/bin/python"
MAXT_PY = "maxtext/venv0121/bin/python"
C3_EXPECT = [
    ("row15t", "92", MAXT_PY, ["scripts/model_bench/adapter_maxtext.py",
                               "qwix-int8-qwen3-8b", "--decode-tokens", "8"],
     dict(GUARD_SYS_GB="110", GUARD_RSS_GB="105", JAX_PLATFORMS="metal",
          KERAS_BACKEND="jax", KMP_DUPLICATE_LIB_OK="TRUE",
          METALJAX_DEBUG="1")),
    ("row15d", "92", MAXT_PY, ["scripts/model_bench/row15_forensics.py",
                               "--bench", "qwix-int8-qwen3-8b",
                               "--prefill-reps", "10", "--decode", "3"],
     dict(GUARD_RSS_GB="105", JAX_PLATFORMS="metal,cpu",
          KMP_DUPLICATE_LIB_OK="TRUE", METALJAX_SYNC="1")),
    ("row9", "80", BENCH_PY, ["scripts/model_bench/run_bench.py",
                              "r1-distill-32b", "metaljax", "--out"],
     dict(GUARD_RSS_GB="95", BENCH_STREAM_THROTTLE_GBPS="0.30",
          MJ_INGEST_THROTTLE_GBPS="0.30", KERAS_BACKEND="jax",
          KMP_DUPLICATE_LIB_OK="TRUE", METALJAX_DEBUG="1")),
    ("row8", "105", BENCH_PY, ["scripts/model_bench/run_bench.py",
                               "qwen36-35b-a3b", "metaljax", "--out"],
     dict(GUARD_SYS_GB="110", GUARD_RSS_GB="112", KERAS_BACKEND="jax",
          KMP_DUPLICATE_LIB_OK="TRUE", METALJAX_DEBUG="1")),
    ("row17a", "45", BENCH_PY, ["scripts/model_bench/run_bench.py",
                                "sd35-large", "metaljax", "--out"],
     dict(BENCH_IMAGE_SIZE="512", KERAS_BACKEND="jax",
          KMP_DUPLICATE_LIB_OK="TRUE", METALJAX_DEBUG="1")),
    ("row17b", "70", BENCH_PY, ["scripts/model_bench/run_bench.py",
                                "sd35-large", "metaljax", "--out"],
     dict(BENCH_IMAGE_SIZE="1024", METALJAX_COMPILE_BYTES_MB="16384",
          KERAS_BACKEND="jax", KMP_DUPLICATE_LIB_OK="TRUE",
          METALJAX_DEBUG="1")),
    ("row12", "114", BENCH_PY, ["scripts/model_bench/run_bench.py",
                                "mixtral-8x7b", "metaljax", "--out"],
     dict(GUARD_SYS_GB="116", GUARD_RSS_GB="118",
          METALJAX_MEM_SYS_MB="112640", METALJAX_MEM_BUDGET_MB="112640",
          JAX_PLATFORMS="metal", KERAS_BACKEND="jax",
          KMP_DUPLICATE_LIB_OK="TRUE", METALJAX_DEBUG="1", METALJAX_MEMDBG="1",
          BENCH_STREAM_THROTTLE_GBPS="0.30", MJ_INGEST_THROTTLE_GBPS="0.30",
          BENCH_STREAM_MARK="10")),
    ("row10m", "105", MAXT_PY, ["scripts/model_bench/adapter_maxtext.py",
                                "deepseek-v2-lite", "--decode-tokens", "128",
                                "--prompt", "@PROMPT@"],
     dict(GUARD_SYS_GB="110", GUARD_RSS_GB="112", METALJAX_MEM_SYS_MB="107520",
          MAXTEXT_PREFILL_LEN="64", JAX_PLATFORMS="metal", KERAS_BACKEND="jax",
          KMP_DUPLICATE_LIB_OK="TRUE", METALJAX_DEBUG="1", MX_SETTLE_MAX="22")),
    ("row10m-p", "105", MAXT_PY, ["scripts/model_bench/adapter_maxtext.py",
                                  "deepseek-v2-lite", "--decode-tokens", "128",
                                  "--prompt", "@PROMPT@"],
     dict(GUARD_SYS_GB="110", GUARD_RSS_GB="112", METALJAX_MEM_SYS_MB="107520",
          MAXTEXT_PREFILL_LEN="64", MAXTEXT_RNG_PRESPLIT="1",
          JAX_PLATFORMS="metal", KERAS_BACKEND="jax",
          KMP_DUPLICATE_LIB_OK="TRUE", METALJAX_DEBUG="1", MX_SETTLE_MAX="22")),
    ("row21", "85", BENCH_PY, ["scripts/model_bench/run_bench.py",
                               "qwen38-27b-bf16", "metaljax",
                               "--decode-tokens", "128", "--out"],
     dict(KERAS_BACKEND="jax", KMP_DUPLICATE_LIB_OK="TRUE",
          METALJAX_DEBUG="1", MX_SETTLE_MAX="22")),
    ("c4-r7a", "45", BENCH_PY, ["scripts/model_bench/run_bench.py",
                                "gpt-oss-20b", "metaljax", "--decode-tokens",
                                "128", "--out"],
     dict(KERAS_BACKEND="jax", KMP_DUPLICATE_LIB_OK="TRUE",
          METALJAX_DEBUG="1", MX_SETTLE_MAX="22")),
    ("c4-r7b", "45", BENCH_PY, ["scripts/model_bench/run_bench.py",
                                "gpt-oss-20b", "metaljax", "--decode-tokens",
                                "128", "--out"],
     dict(KERAS_BACKEND="jax", KMP_DUPLICATE_LIB_OK="TRUE",
          METALJAX_DEBUG="1", MX_SETTLE_MAX="22")),
]
# the sleeps of the default rows on a settled machine (no settle polls):
# the cell scripts' post-precheck sleeps (c3_row 20, row 12 20, the maxtext
# and bench cells 10, the re-draw cell 20) and stage_c3's between rows
# (stageC3.sh:49 60, :71 30, :86 60, :112 30 / :114 20, :120 20, :122 60 /
# :123 15)
C3_SLEEPS = ["20", "60", "30", "20", "60", "20", "60", "20", "60", "20", "60",
             "20", "60", "10", "30", "10", "20", "10", "20", "60", "20", "15",
             "20", "15"]


def _c3_root(tmp):
    root = tmp / "root"
    lock = tmp / "lock"
    mb = root / "scripts" / "model_bench"
    for f in C3_SCRIPTS:
        src = ROOT / "scripts" / "model_bench" / f
        if f == "c3_lock.sh":
            _with_test_lock(src, mb / f, lock)
        else:
            assert REAL_LOCK not in src.read_text(), f
            _exe(mb / f, src.read_text())
    shutil.copy(ROOT / "scripts" / "model_bench" / "manifest.json", mb)
    _exe(mb / "mem_guard.sh", STUB_MEM_GUARD)
    _venv_link(root)
    home = tmp / "home"
    _fake_venvs(home, BENCH_PY, MAXT_PY, "maxtext/venv/bin/python")
    plugin = home / ".cache/metaljax-bench/frozen-rc-1234/libmetal_pjrt_native.dylib"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("plugin")
    _stub_tools(tmp)
    return root, lock, plugin


def _c3_env(tmp, plugin, **extra):
    return _env(tmp, FAKE_LOG=str(tmp / "cells.log"),
                FAKE_GUARD_LOG=str(tmp / "guard.log"),
                FAKE_SLEEP_LOG=str(tmp / "sleeps.log"),
                FAKE_LOCK=str(tmp / "lock"), FAKE_JSON_PY=sys.executable,
                METALJAX_PLUGIN_PATH=str(plugin), **extra)


def _guard_cells(tmp):
    out = []
    for line in _cells(tmp / "guard.log"):
        rec = json.loads(line)
        name = Path(rec["log"]).name          # <spec>-<tag>-<stamp>-flight.log
        stem = name[:-len("-flight.log")].rsplit("-", 2)[0]
        spec = rec["cmd"][2] if "row15_forensics" not in rec["cmd"][1] \
            else rec["cmd"][3]
        tag = "row15d" if stem == "row15d" else stem[len(spec) + 1:]
        out.append((tag, rec))
    return out


def test_relprep_d_stage_c3_every_row_once_with_its_envelope(tmp_path):
    """The big-memory rows' driver, stub interpreters, inside an OUTER hold
    of a test lock: every default row's cell is launched once, in the 0.11.9
    order, with the 0.11.9 envelope (budget, variables, interpreter, decode
    length, sleeps), the maxtext rows on maxtext/venv0121, the gate identity
    in every record; a guard-killed and a failing cell do not stop the later
    rows; the outer lock is never touched; row 20 does not exist.  (The
    outer holder is this test process: an ancestor of the stage, as
    c3_switch_check requires for METALJAX_GATE_LOCK=0.)"""
    root, lock, plugin = _c3_root(tmp_path)
    holder = f"{os.getpid()} the-outer-holder"
    home = tmp_path / "home"
    venvs = home / ".cache" / "metaljax-bench"
    lock.mkdir()
    (lock / "owner").write_text(holder + "\n")
    gd = tmp_path / "gate"
    st = str(root / "scripts" / "model_bench" / "stage_c3.sh")
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_LOCK="0",
                  METALJAX_GATE_IDENTITY=C3_IDENT,
                  FAKE_RC="r1-distill-32b=137 sd35-large=1")
    r = subprocess.run(["bash", st, "", str(gd)], capture_output=True,
                       text=True, env=env, timeout=300)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out                 # two cells failed ...
    assert "STAGE C3 END" in out and "failed_cells=3" in out, out
    prompt = json.loads((root / "scripts/model_bench/manifest.json")
                        .read_text())["prompt"]
    plugin_real = str(plugin.resolve())
    common = dict(METALJAX_PLUGIN_PATH=plugin_real,
                  METALJAX_PLUGIN_SHA256=__import__("hashlib").sha256(
                      b"plugin").hexdigest(),
                  METALJAX_GATE_IDENTITY=C3_IDENT, METALJAX_GATE_LOCK="0")
    cells = _guard_cells(tmp_path)
    assert [t for t, _ in cells] == [e[0] for e in C3_EXPECT], cells
    for (tag, rec), (etag, budget, py, args, envs) in zip(cells, C3_EXPECT):
        assert rec["budget"] == budget, (tag, rec)
        assert rec["cmd"][0] == str(venvs / py), (tag, rec)
        want = [a.replace("@PROMPT@", prompt) for a in args]
        assert rec["cmd"][1:1 + len(want)] == want, (tag, rec["cmd"])
        assert rec["env"] == {**envs, **common}, (tag, rec["env"])
    # ... and the rows after them still ran (row 9 guard-killed, 17a/b failed)
    assert (tmp_path / "sleeps.log").read_text().split() == C3_SLEEPS
    calls = _cells(tmp_path / "cells.log")
    assert len(calls) == len(C3_EXPECT), calls
    assert all(c.endswith(f"lock={holder} | identity={C3_IDENT}")
               for c in calls), calls
    assert not any("/maxtext/venv/" in c for c in calls), calls
    assert (lock / "owner").read_text() == holder + "\n"
    index = [l.split("\t") for l in
             (gd / "c3" / "cells.tsv").read_text().splitlines()]
    assert [(x[1], x[3]) for x in index] == [
        (e[0], {"row9": "137", "row17a": "1", "row17b": "1"}.get(e[0], "0"))
        for e in C3_EXPECT], index
    for x in index:          # every record has a number of this gate's identity
        assert x[4] == "ok" and x[5] == C3_IDENT[:16], x
        assert C3_IDENT in Path(x[6]).read_text(), x
    driver = (gd / "c3" / "driver.log").read_text()
    for tag in ("row9", "row17a", "row17b"):
        assert f"CELL {tag} NOT OK: exit " in driver, driver

    # row 20 is never run in any form; refusals cost nothing
    def refused(*args, **extra):
        e = {**env, **extra}
        rr = subprocess.run(["bash", st, *args], capture_output=True,
                            text=True, env=e, timeout=60)
        assert rr.returncode == 2, rr.stdout + rr.stderr
        return rr.stderr
    assert "row 20 is excluded" in refused("row9,row20", str(gd))
    assert "unknown row" in refused("row10", str(gd))
    assert "no gate directory" in refused("row9")
    assert "GUARD_RSS_GB" in refused("row9", str(gd), GUARD_RSS_GB="200")
    assert "C3_HOLDS_LOCK" in refused("row9", str(gd), C3_HOLDS_LOCK="1")
    e2 = {k: v for k, v in env.items() if k != "METALJAX_GATE_IDENTITY"}
    rr = subprocess.run(["bash", st, "row9", str(tmp_path / "gate2")],
                        capture_output=True, text=True, env=e2, timeout=60)
    assert rr.returncode == 2 and "no gate identity" in rr.stderr, rr.stderr
    (tmp_path / "gate3").mkdir()
    (tmp_path / "gate3" / "plugin.txt").write_text("\t".join(
        ["run_gates", "t", plugin_real, common["METALJAX_PLUGIN_SHA256"],
         "f" * 64]) + "\n")
    assert "METALJAX_GATE_IDENTITY" in refused("row9", str(tmp_path / "gate3"))
    assert len(_cells(tmp_path / "cells.log")) == len(C3_EXPECT)


def test_relprep_d_stage_c3_lock_its_own_or_wait(tmp_path):
    """Without the switch stage_c3.sh takes the lock once for the stage (the
    nested cell scripts take none and never wait), removes it at the end;
    with a foreign holder and no switch it waits and runs nothing."""
    root, lock, plugin = _c3_root(tmp_path)
    st = str(root / "scripts" / "model_bench" / "stage_c3.sh")
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT)
    r = subprocess.run(["bash", st, "row9,row12,row10m,row21,c4r7",
                        str(tmp_path / "gate")], capture_output=True,
                       text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = _cells(tmp_path / "cells.log")
    assert len(calls) == 7, calls
    owners = {c.split(" | lock=")[1].split(" | ")[0] for c in calls}
    assert len(owners) == 1 and "stage_c3.sh" in owners.pop(), calls
    assert not lock.exists(), "the stage's lock was left behind"

    (tmp_path / "cells.log").unlink()
    lock.mkdir()
    (lock / "owner").write_text("999 another-job\n")
    p = _start(["bash", st, "row9", str(tmp_path / "gate")], env)
    time.sleep(3)
    assert p.poll() is None, _stop(p)
    # killed while it waits: its waiter gives up too, and takes nothing
    # when the other job leaves (an ownerless lock would stop every job)
    os.kill(p.pid, signal.SIGTERM)
    p.wait(timeout=30)
    assert (lock / "owner").read_text() == "999 another-job\n"
    shutil.rmtree(lock)
    time.sleep(1)
    assert not lock.exists(), "a killed stage's waiter took the lock"
    _stop(p)
    assert _cells(tmp_path / "cells.log") == []


def test_relprep_d_stage_c3_a_cell_without_a_number_fails(tmp_path):
    """A cell that exits 0 without a number of this gate (run_bench.py's
    ok=false on RESOURCE_EXHAUSTED, a maxtext cell without its RESULT line,
    a record of another identity) fails the stage: cells.tsv says why,
    driver.log says NOT OK, the exit status is 1 (0.11.9's in-sequence row
    12 read "rc=0" with ok=false)."""
    root, lock, plugin = _c3_root(tmp_path)
    st = str(root / "scripts" / "model_bench" / "stage_c3.sh")
    gd = tmp_path / "gate"
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT,
                  FAKE_NOTOK="mixtral-8x7b deepseek-v2-lite qwix-int8-qwen3-8b",
                  FAKE_OTHER_IDENT="qwen38-27b-bf16")
    r = subprocess.run(["bash", st, "row15d,row12,row10m,row21,c4r7", str(gd)],
                       capture_output=True, text=True, env=env, timeout=300)
    out = r.stdout + r.stderr
    assert r.returncode == 1 and "failed_cells=5" in out, out
    index = {x[1]: x for x in (l.split("\t") for l in
             (gd / "c3" / "cells.tsv").read_text().splitlines())}
    assert {k: (v[3], v[4]) for k, v in index.items()} == {
        "row15d": ("0", "NO NUMBER: no decode probe"),
        "row12": ("0", "NO NUMBER: ok=false"),
        "row10m": ("0", "NO NUMBER: no RESULT line"),
        "row10m-p": ("0", "NO NUMBER: no RESULT line"),
        "row21": ("0", "IDENTITY " + "d" * 16),
        "c4-r7a": ("0", "ok"), "c4-r7b": ("0", "ok")}, index
    driver = (gd / "c3" / "driver.log").read_text()
    for tag in ("row15d", "row12", "row10m", "row10m-p", "row21"):
        assert f"CELL {tag} NOT OK" in driver, driver
    assert "CELL c4-r7" not in driver, driver


def test_relprep_d_stage_c3_refusals(tmp_path):
    """Refused before anything runs: METALJAX_GATE_LOCK=0 with nobody holding
    the lock, any switch value but 0/1, a row list with blanks or empty
    elements (`row9, row8` dropped row 8 silently), a plugin outside a
    frozen-* bundle, an inherited PYTHONPATH / PYTHONHOME / BASH_ENV / ENV
    (the last two were let through before round 4); a cell script
    run on its own refuses row 20's spec and a stray switch; --check-rows
    checks the list only."""
    root, lock, plugin = _c3_root(tmp_path)
    mb = root / "scripts" / "model_bench"
    st = str(mb / "stage_c3.sh")
    gd = str(tmp_path / "gate")
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT)

    def run(cmd, **extra):
        return subprocess.run(cmd, capture_output=True, text=True,
                              env={**env, **extra}, timeout=60)
    for extra, args, why in [
        ({"METALJAX_GATE_LOCK": "0"}, ("row9", gd), "nobody holds"),
        ({"METALJAX_GATE_LOCK": "yes"}, ("row9", gd), "METALJAX_GATE_LOCK=yes"),
        ({}, ("row9, row8", gd), "without blanks"),
        ({}, ("row9 ,row8", gd), "without blanks"),
        ({}, ("row9,,row8", gd), "empty elements"),
        ({}, ("row9,", gd), "empty elements"),
        ({"PYTHONPATH": "/x"}, ("row9", gd), "PYTHONPATH"),
        ({"PYTHONHOME": "/x"}, ("row9", gd), "PYTHONHOME"),
        # every nested bash would source it after the checks
        ({"BASH_ENV": str(tmp_path / "bashenv")}, ("row9", gd), ": BASH_ENV ("),
        ({"ENV": str(tmp_path / "bashenv")}, ("row9", gd), ": ENV ("),
        # round 5: an exported `sleep` would zero the between-row sleeps;
        # SHELLOPTS=errexit ended the stage silently
        ({"BASH_FUNC_sleep%%": "() {  :\n}"}, ("row9", gd), "BASH_FUNC_sleep%%"),
        ({"SHELLOPTS": "errexit"}, ("row9", gd), "SHELLOPTS"),
        ({"CDPATH": "/tmp"}, ("row9", gd), ": CDPATH ("),
        ({"GIT_DIR": "/x"}, ("row9", gd), ": GIT_DIR ("),
        ({"HTTPS_PROXY": "http://x"}, ("row9", gd), ": HTTPS_PROXY ("),
    ]:
        (tmp_path / "bashenv").write_text("")
        r = run(["bash", st, *args], **extra)
        assert r.returncode == 2 and why in r.stderr, (extra, args, r.stderr)
    loose = tmp_path / "loose" / "libmetal_pjrt_native.dylib"
    loose.parent.mkdir()
    loose.write_text("plugin")
    r = run(["bash", st, "row9", gd], METALJAX_PLUGIN_PATH=str(loose))
    assert r.returncode == 2 and "frozen-*" in r.stderr, r.stderr
    assert run(["bash", st, "--check-rows", ""]).returncode == 0
    assert run(["bash", st, "--check-rows", "row9,c4r3"]).returncode == 0
    for bad in ("row20", "row9, row8", "rowX"):
        r = run(["bash", st, "--check-rows", bad])
        assert r.returncode == 2 and "REFUSED" in r.stderr, (bad, r.stderr)
    assert not lock.exists()
    # the cell scripts, on their own
    cdir = tmp_path / "gate" / "c3"
    redraw = [str(mb / "c3_redraw_cell.sh"), "aspirational-235b-3bit",
              str(tmp_path / "home/.cache/metaljax-bench" / BENCH_PY), "100", "x"]
    r = run(["bash", *redraw], C3_DIR=str(cdir))
    assert r.returncode == 2 and "row 20" in r.stderr, r.stderr
    r = run(["bash", str(mb / "c3_bench_cell.sh"), "aspirational-235b-3bit",
             "100", "x"], C3_DIR=str(cdir))
    assert r.returncode == 2 and "row 20" in r.stderr, r.stderr
    r = run(["bash", str(mb / "c3_row.sh"), "gpt-oss-20b", "bench",
             str(tmp_path / "home/.cache/metaljax-bench" / BENCH_PY), "45",
             "x"], C3_DIR=str(cdir), METALJAX_GATE_LOCK="0")
    assert r.returncode == 2 and "nobody holds" in r.stderr, r.stderr
    assert not (tmp_path / "cells.log").exists(), "a fake model ran"
    assert not lock.exists()


def test_relprep_d_stage_c3_switch_0_needs_a_callers_lock(tmp_path):
    """METALJAX_GATE_LOCK=0 is accepted only when the lock's owner pid is the
    script itself or an ANCESTOR of it: another job's lock (a live process
    that is not a caller) is refused by stage_c3.sh and by a cell script
    run on its own, nothing runs and that lock is left alone (before round
    4 any lock with an owner file let the big rows run beside its job); a
    lock-holding script around the stage is accepted."""
    root, lock, plugin = _c3_root(tmp_path)
    mb = root / "scripts" / "model_bench"
    st = str(mb / "stage_c3.sh")
    gd = str(tmp_path / "gate")
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT,
                  METALJAX_GATE_LOCK="0")
    other = subprocess.Popen(["/bin/sleep", "120"])       # another job
    try:
        lock.mkdir()
        (lock / "owner").write_text(f"{other.pid} another-job\n")
        r = subprocess.run(["bash", st, "row9", gd], capture_output=True,
                           text=True, env=env, timeout=60)
        assert r.returncode == 2 and "not by a caller" in r.stderr and \
            f"{other.pid} another-job" in r.stderr, r.stdout + r.stderr
        r = subprocess.run(
            ["bash", str(mb / "c3_row.sh"), "r1-distill-32b", "bench",
             str(tmp_path / "home/.cache/metaljax-bench" / BENCH_PY), "80",
             "row9"], capture_output=True, text=True, timeout=60,
            env={**env, "C3_DIR": str(tmp_path / "gate" / "c3")})
        assert r.returncode == 2 and "not by a caller" in r.stderr, \
            r.stdout + r.stderr
        assert not (tmp_path / "cells.log").exists(), "a fake model ran"
        assert (lock / "owner").read_text() == f"{other.pid} another-job\n"
    finally:
        other.kill()
        other.wait()
    # a lock-holding script around the stage (the step 9 / step 11 pattern)
    shutil.rmtree(lock)
    holder = ('mkdir "$1" && echo "$$ holder" > "$1/owner" || exit 9\n'
              'bash "$2" row9 "$3"; rc=$?\n'
              'rm -f "$1/owner"; rmdir "$1"; exit $rc')
    r = subprocess.run(["bash", "-c", holder, "_", str(lock), st, gd],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = _cells(tmp_path / "cells.log")
    assert len(calls) == 1 and " holder | identity=" in calls[0], calls
    assert not lock.exists()


def _guard_pid(*parts):
    """The pid of the one (real) mem_guard.sh whose command line holds every
    part."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="],
                         capture_output=True, text=True).stdout
    procs = {}
    for l in out.splitlines():
        f = l.split(None, 2)
        if len(f) == 3 and all(x in f[2] for x in ("mem_guard.sh",) + parts):
            procs[int(f[0])] = int(f[1])
    # (its $(...) subshells carry the same command line: the top one)
    top = [p for p, pp in procs.items() if pp not in procs]
    return top[0] if len(top) == 1 else None


def test_relprep_d_stage_c3_waits_for_a_killed_cells_model(tmp_path):
    """The real stage_c3.sh -> c3_row.sh -> mem_guard.sh with a stub model
    that stays loaded 8 s: a mem_guard.sh KILLed by hand (no trap runs, its
    model is orphaned and unguarded) does not let the next cell start beside
    that model, nor the stage free its lock while it is loaded -- the stage
    waits for the model's pid (its flight-log header).  Before round 4 row 8
    started at once beside row 9's model, and a stage whose last cell's
    guard was KILLed freed the lock while the model still ran."""
    root, lock, plugin, g = _rc_c3_root(tmp_path)
    st = str(root / "scripts" / "model_bench" / "stage_c3.sh")
    log = tmp_path / "cells.log"
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT,
                  FAKE_MODEL_SECS="8")
    for rows, spec, budget, nxt in (("row9,row8", "r1-distill-32b", "80",
                                     "qwen36-35b-a3b"),
                                    ("row8", "qwen36-35b-a3b", "105", None)):
        if log.exists():
            log.unlink()
        gd = tmp_path / f"gate-{rows.replace(',', '-')}"
        p = _start(["bash", st, rows, str(gd)], env)
        try:
            assert _wait_for(lambda: any(spec in c for c in _cells(log)), 60), \
                _stop(p)
            who = (f"mem_guard.sh {budget} ", f"/{gd.name}/c3/{spec}-")
            found = []
            assert _wait_for(lambda: found.append(_guard_pid(*who)) or
                             found[-1] is not None, 10), _stop(p)
            pid = found[-1]
            os.kill(pid, signal.SIGKILL)         # the guard only, by hand
            out = p.communicate(timeout=120)[0]
        finally:
            _stop(p)
        calls = _cells(log)
        done = [i for i, c in enumerate(calls)
                if c.startswith(f"model exit {spec} (done)")]
        assert len(done) == 1, calls
        assert "stage_c3.sh" in calls[done[0]], calls   # still inside the hold
        if nxt:
            start = [i for i, c in enumerate(calls) if nxt in c and
                     not c.startswith("model")]
            assert start and done[0] < start[0], calls  # the next cell after it
        driver = (gd / "c3" / "driver.log").read_text()
        assert "WAIT before " in driver and "is still running" in driver, driver
        assert not lock.exists(), out
        # round 5: after the wait, 0.11.9's longest between-row gap again
        # (it had run while the orphan was loaded): one more 60 s sleep
        assert "60 s more before it starts" in driver, driver
        sleeps = (tmp_path / "sleeps.log").read_text().split()
        # (row 9: settle 20, gap 60, +60; row 8: settle 20, gap 60[, +60])
        assert sleeps == (["20", "60", "60", "20", "60"] if nxt
                          else ["20", "60", "60"]), sleeps
        (tmp_path / "sleeps.log").unlink()


# ---- the one-hold driver (scripts/release/rc_gate_run.sh) -----------------

RC_GD = "2026-11-23"
STUB_RECORDER = r'''
rec() {  # one line: who ran, under which lock owner (and lock inode: the
         # same hold, not a re-take), with which gate variables
  echo "$1 | lock=$(cat "$FAKE_LOCK/owner" 2>/dev/null || echo NONE) | LOCKINO=$(stat -f %i "$FAKE_LOCK" 2>/dev/null || echo NONE) | GATE_LOCK=${METALJAX_GATE_LOCK-UNSET} | GATE_DATE=${GATE_DATE-UNSET} | RELEASE_GATE_DIR=${RELEASE_GATE_DIR-UNSET} | IDENT=${METALJAX_GATE_IDENTITY-UNSET} | PLUGIN=${METALJAX_PLUGIN_PATH-UNSET} | PYC=${PYTHONDONTWRITEBYTECODE-UNSET}" >> "$FAKE_LOG"
}
probe() {  # what a phase inherits beyond its variables: SIGPIPE's
           # disposition (141 = default: `yes` killed by SIGPIPE), locale,
           # SIGINT / SIGQUIT (perl's %SIG: IGNORE or DEFAULT)
  yes 2>/dev/null | head -1 > /dev/null
  local pipe=${PIPESTATUS[0]} sig
  sig=$(/usr/bin/perl -e 'print "int=", ($SIG{INT} // "DEFAULT"), " quit=", ($SIG{QUIT} // "DEFAULT")')
  echo "probe $1 pipe=$pipe lc_ctype=${LC_CTYPE-UNSET} lc_all=${LC_ALL-UNSET} lang=${LANG-UNSET} $sig" >> "$FAKE_LOG"
}
'''
STUB_RUN_GATES = "#!/usr/bin/env bash\n" + STUB_RECORDER + r'''
rec "run_gates $*"
probe run_gates
# FAKE_G_GRANDCHILD: a foreground grandchild (model_gate.sh -> final_run.sh)
# that outlives this script when only this script is killed
if [ -n "${FAKE_G_GRANDCHILD:-}" ]; then
  bash -c '/bin/sleep "$1"; echo "late cell | lock=$(cat "$FAKE_LOCK/owner" 2>/dev/null || echo NONE)" >> "$FAKE_LOG"' _ "$FAKE_G_GRANDCHILD"
fi
mkdir -p "$RELEASE_GATE_DIR"
printf 'run_gates\tt\t%s\t%s\t%s\n' "$METALJAX_PLUGIN_PATH" "$METALJAX_PLUGIN_SHA256" "${FAKE_G_IDENT:-$METALJAX_GATE_IDENTITY}" >> "$RELEASE_GATE_DIR/plugin.txt"
echo "RELEASE_GATES_DONE overall=${FAKE_G_VERDICT:-PASS} failed_steps=0 dir=$RELEASE_GATE_DIR"
exit ${FAKE_G_RC:-0}
'''
STUB_STAGE_C3 = "#!/usr/bin/env bash\n" + STUB_RECORDER + r'''
# the row-list check is the real script's (a copy beside this stub)
[ "${1:-}" = --check-rows ] && exec bash "$(dirname "$0")/stage_c3_real.sh" "$@"
rec "stage_c3 rows=[$1] dir=$2"
probe stage_c3
touch "$FAKE_MARK"
[ "${FAKE_MOVE_HEAD:-0}" = 1 ] && git -c user.name=t -c user.email=t@invalid \
  -c commit.gpgsign=false commit -q --allow-empty -m "a merge during the run"
[ "${FAKE_C3_STEAL:-0}" = 1 ] && echo "another-job" > "$FAKE_LOCK/owner"
# FAKE_C3_TEARDOWN: on TERM, take that long to exit (a model unloading)
if [ -n "${FAKE_C3_TEARDOWN:-}" ]; then
  trap 'trap "" TERM; rec "stage_c3 TERM"; /bin/sleep $FAKE_C3_TEARDOWN; rec "stage_c3 exit"; exit 143' TERM
fi
/bin/sleep "${FAKE_C3_SLEEP:-0}" & wait $!
echo "STAGE C3 END"
'''
STUB_SUITE = r'''import os, sys
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(f"{os.path.basename(sys.argv[0])} | GATE_LOCK={os.environ.get('METALJAX_GATE_LOCK')} | PLUGIN={os.environ.get('METALJAX_PLUGIN_PATH')}\n")
print("ok")
'''
STUB_TEST = r'''import os
def test_env():
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(f"pytest | GATE_LOCK={os.environ.get('METALJAX_GATE_LOCK')} | PLUGIN={os.environ.get('METALJAX_PLUGIN_PATH')}\n")
'''
STUB_PMSET = '#!/bin/bash\necho "Now drawing from \'${FAKE_POWER:-AC Power}\'"\n'
STUB_CAFFEINATE = '#!/bin/bash\necho "caffeinate $*" >> "$FAKE_LOG"\n'
STUB_BAZEL = '#!/bin/bash\necho "bazel $* | cwd=$(basename "$PWD") | GATE_LOCK=${METALJAX_GATE_LOCK-UNSET}" >> "$FAKE_LOG"\n'
STUB_TOP = '#!/bin/bash\necho "PhysMem: 20G used (2G wired), 100G unused."\n'
# zprint: the real one's two header lines and the iokit.OSSet row; with
# FAKE_ZPRINT_FAIL, what an unprivileged or missing zprint says
STUB_ZPRINT = r'''#!/bin/bash
if [ -n "${FAKE_ZPRINT_FAIL:-}" ]; then echo "zprint: insufficient privileges" >&2; exit 1; fi
echo "zone name                   size        size        size      #elts       #elts       inuse   size  count"
echo "-------------------------------------------------------------------------------------------------------------"
echo "iokit.OSSet                   32          0K          0K          0           0      ${FAKE_OSSET:-113486}     0K      0"
'''


def _rc_root(tmp):
    root = tmp / "root"
    lock = tmp / "lock"
    _with_test_lock(ROOT / "scripts" / "release" / "rc_gate_run.sh",
                    root / "scripts" / "release" / "rc_gate_run.sh", lock)
    (root / "scripts" / "release" / "plugin_identity.py").write_text(
        STUB_IDENTITY)
    _exe(root / "scripts" / "release" / "run_gates.sh", STUB_RUN_GATES)
    mb = root / "scripts" / "model_bench"
    _exe(mb / "stage_c3.sh", STUB_STAGE_C3)
    _exe(mb / "stage_c3_real.sh",
         (ROOT / "scripts" / "model_bench" / "stage_c3.sh").read_text())
    _with_test_lock(ROOT / "scripts" / "model_bench" / "c3_lock.sh",
                    mb / "c3_lock.sh", lock)
    shutil.copy(ROOT / "scripts" / "model_bench" / "final_run.sh", mb)
    for f in ("execute_test.py", "ingest_test.py"):
        (root / "plugin-native").mkdir(exist_ok=True)
        (root / "plugin-native" / f).write_text(STUB_SUITE)
    (root / "tests").mkdir()
    (root / "tests" / "test_stub.py").write_text(STUB_TEST)
    (root / ".gitignore").write_text(".venv\n")
    _git(root, "init", "-q")
    _commit_all(root, "rc root")
    _venv_link(root)
    home = tmp / "home"
    b = home / ".cache" / "metaljax-bench"
    for py in ("venvs/gemma/bin/python", BENCH_PY, MAXT_PY):
        _exe(b / py, "#!/bin/bash\nexit 0\n")
    plugin = b / "frozen-rc-1234" / "libmetal_pjrt_native.dylib"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("plugin")
    bins = _stub_tools(tmp)                    # sleep 60 between phases: skipped
    for name, text in (("pmset", STUB_PMSET), ("caffeinate", STUB_CAFFEINATE),
                       ("bazel", STUB_BAZEL), ("top", STUB_TOP),
                       ("zprint", STUB_ZPRINT)):
        _exe(bins / name, text)
    return root, lock, plugin, b / "logs" / "release-gate" / RC_GD


def _rc_env(tmp, **extra):
    env = _env(tmp, FAKE_LOG=str(tmp / "calls.log"), FAKE_LOCK=str(tmp / "lock"),
               FAKE_MARK=str(tmp / "c3.started"), USER="gatetools",
               TMPDIR=str(tmp), FAKE_SLEEP_LOG=str(tmp / "sleeps.log"))
    # a launch under env -i: nothing but these
    env = {k: env[k] for k in ("HOME", "PATH", "USER", "TMPDIR", "FAKE_LOG",
                               "FAKE_LOCK", "FAKE_MARK", "FAKE_SLEEP_LOG")}
    env.update(extra)
    return env


def _rc(root, plugin, *args, env, timeout=300):
    r = subprocess.run(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                        str(plugin), RC_GD, *args], capture_output=True,
                       text=True, env=env, timeout=timeout)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    return r.returncode, (lines[-1] if lines else ""), r.stdout + r.stderr


def test_relprep_e_rc_gate_run_one_hold(tmp_path):
    """rc_gate_run.sh with stub phases: ONE hold (every phase ran under the
    same owner and the same lock directory, the lock is gone afterwards),
    the clean environment it gives each phase (METALJAX_GATE_LOCK=0,
    run_gates.sh's GATE_DATE / gate directory, the identity; no
    PYTHONDONTWRITEBYTECODE for C3), bazel shut down after its test,
    60 s between G and C3, caffeinate on its own pid, a step log and the
    memory state around every phase, the overall result on the last line."""
    root, lock, plugin, g = _rc_root(tmp_path)
    rc, last, out = _rc(root, plugin, "V,G,C3", env=_rc_env(tmp_path))
    assert rc == 0, out
    assert last == (f"RC_GATE_DONE overall=PASS phases=V.pytest:0,"
                    f"V.execute_test:0,V.ingest_test:0,V.bazel_test:0,G:0,C3:0 "
                    f"gates=PASS tree=unchanged dir={g}"), out
    assert not lock.exists(), out
    calls = _cells(tmp_path / "calls.log")
    caf = [c for c in calls if c.startswith("caffeinate")]
    assert len(caf) == 1 and caf[0].startswith("caffeinate -ims -w "), calls
    held = {(c.split(" | lock=")[1].split(" | ")[0],
             c.split(" | LOCKINO=")[1].split(" | ")[0])
            for c in calls if " | LOCKINO=" in c}
    assert len(held) == 1, held                 # one owner, one lock directory
    owner, ino = held.pop()
    assert f"RC gate {RC_GD}" in owner and ino != "NONE", (owner, ino)
    plugin_real = str(plugin.resolve())
    for c in calls:
        if c.startswith(("pytest", "execute_test", "ingest_test", "bazel")):
            assert "GATE_LOCK=0" in c, c
    assert [c.split(" | ")[0] for c in calls if c.startswith("bazel")] == \
        ["bazel test //...", "bazel shutdown"], calls
    assert "PLUGIN=" + plugin_real in next(c for c in calls
                                           if c.startswith("pytest")), calls
    rg = next(c for c in calls if c.startswith("run_gates"))
    assert (f"GATE_LOCK=0 | GATE_DATE={RC_GD} | RELEASE_GATE_DIR={g} | "
            f"IDENT={'e' * 64} | PLUGIN={plugin_real} | PYC=1") in rg, rg
    c3 = next(c for c in calls if c.startswith("stage_c3"))
    assert c3.startswith(f"stage_c3 rows=[] dir={g} |") and \
        f"IDENT={'e' * 64}" in c3 and "GATE_LOCK=0" in c3 and \
        c3.endswith("PYC=UNSET"), c3
    ident = next(c for c in calls if c.startswith("identity check"))
    assert ident.count("--interpreter") == 4 and "--probe" in ident, ident
    phases = [l.split("\t")[:2] for l in
              (g / "driver" / "phases.tsv").read_text().splitlines()]
    assert phases == [[p, "0"] for p in ("V.pytest", "V.execute_test",
                                          "V.ingest_test", "V.bazel_test",
                                          "G", "C3")], phases
    steps = (g / "driver" / "steps.log").read_text()
    assert "pause 60 s before C3" in steps and "(process group " in steps, steps
    assert (tmp_path / "sleeps.log").read_text().split() == ["60"]
    state = (g / "driver" / "machine-state.txt").read_text()
    for p in ("V.pytest", "G", "C3"):
        assert f"before {p}" in state and f"after {p}" in state, state
    assert "claimed (wired+anonymous+compressor)" in state, state
    assert "power: Now drawing from 'AC Power'" in state, state
    # a second run into the same G/driver is refused (the logs would mix)
    rc, last, out = _rc(root, plugin, "C3", env=_rc_env(tmp_path))
    assert rc == 2 and "earlier run's driver logs" in out, out


def test_relprep_e_rc_gate_run_refusals(tmp_path):
    """Refused before the lock, nothing run: an inherited RELEASE_GATE_DIR,
    GATE_DATE or measured knob (since round 4 also XDG_*, LC_*, LANG,
    BASH_ENV, ENV and the JAXLIB_ / ENABLE_PJRT / UV_ / OBJC_ / NPY_ / TPU_ /
    CUDA_ families; since round 5 BASH_FUNC_*, SHELLOPTS, BASHOPTS, CDPATH,
    GLOBIGNORE, GIT_DIR & co., proxies, CA bundles), battery power, a plugin
    outside a frozen bundle, tracked changes, an existing gate directory, an
    unknown phase or a phase list with blanks or empty items (round 5),
    a bad C3 row list (checked by stage_c3.sh before the hold), a
    final_run.sh without the lock switch; and a failed identity check
    inside the hold: no phase, the lock freed."""
    root, lock, plugin, g = _rc_root(tmp_path)
    base = _rc_env(tmp_path)
    cases = [
        ({"RELEASE_GATE_DIR": str(tmp_path / "x")}, (), "RELEASE_GATE_DIR"),
        ({"GATE_DATE": "2026-01-01"}, (), "GATE_DATE"),
        ({"METALJAX_DEBUG": "1"}, (), "METALJAX_DEBUG"),
        ({"GUARD_SYS_GB": "120"}, (), "GUARD_SYS_GB"),
        ({"PYTHONPATH": "/x"}, (), "PYTHONPATH"),
        ({"HF_HUB_OFFLINE": "1"}, (), "HF_HUB_OFFLINE"),
        ({"MallocStackLogging": "1"}, (), "MallocStackLogging"),
        # round 4: huggingface_hub's cache is $XDG_CACHE_HOME/huggingface
        # (every HF row would download inside a timed cell); every nested
        # bash sources BASH_ENV; the locale and the other stacks' knobs
        ({"XDG_CACHE_HOME": str(tmp_path / "x")}, (), "XDG_CACHE_HOME"),
        ({"BASH_ENV": str(tmp_path / "bashenv")}, (), ": BASH_ENV "),
        ({"ENV": str(tmp_path / "bashenv")}, (), ": ENV "),
        ({"LANG": "en_US.UTF-8"}, (), ": LANG "),
        ({"LC_ALL": "C"}, (), "LC_ALL"),
        ({"UV_CACHE_DIR": "/x"}, (), "UV_CACHE_DIR"),
        ({"JAXLIB_X": "1"}, (), "JAXLIB_X"),
        ({"ENABLE_PJRT_COMPATIBILITY": "1"}, (), "ENABLE_PJRT_COMPATIBILITY"),
        ({"OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES"}, (), "OBJC_DISABLE"),
        ({"NPY_X": "1"}, (), "NPY_X"),
        ({"TPU_X": "1"}, (), "TPU_X"),
        ({"CUDA_VISIBLE_DEVICES": "0"}, (), "CUDA_VISIBLE_DEVICES"),
        ({"FAKE_POWER": "Battery Power"}, (), "not on AC power"),
        ({}, ("V,X",), "unknown phase"),
        # round 5: a phase list with blanks or empty items dropped phases
        # silently and read PASS ("V, G, C3" ran V only; "," ran nothing)
        ({}, ("V, G, C3",), "without blanks or empty items"),
        ({}, ("V,G, C3",), "without blanks or empty items"),
        ({}, ("CAP, V",), "without blanks or empty items"),
        ({}, (",",), "without blanks or empty items"),
        ({}, ("V,,G",), "without blanks or empty items"),
        # round 5: an exported function replaces a command in every nested
        # bash (a no-op sleep zeroes the envelopes' sleeps); SHELLOPTS=errexit
        # ended the driver silently; the repository-locating GIT_ variables,
        # the proxies and CA bundles
        ({"BASH_FUNC_sleep%%": "() {  :\n}"}, (), "BASH_FUNC_sleep%%"),
        ({"SHELLOPTS": "errexit"}, (), "SHELLOPTS"),
        ({"BASHOPTS": "nullglob"}, (), "BASHOPTS"),
        ({"CDPATH": "/tmp"}, (), ": CDPATH "),
        ({"GLOBIGNORE": "*"}, (), ": GLOBIGNORE "),
        ({"GIT_WORK_TREE": "/x"}, (), "GIT_WORK_TREE"),
        ({"GIT_CONFIG_GLOBAL": "/x"}, (), "GIT_CONFIG_GLOBAL"),
        ({"HTTPS_PROXY": "http://x"}, (), ": HTTPS_PROXY "),
        ({"https_proxy": "http://x"}, (), ": https_proxy "),
        ({"SSL_CERT_FILE": "/x"}, (), "SSL_CERT_FILE"),
        ({"REQUESTS_CA_BUNDLE": "/x"}, (), "REQUESTS_CA_BUNDLE"),
        ({"CURL_CA_BUNDLE": "/x"}, (), "CURL_CA_BUNDLE"),
        ({}, ("C3", "row9,row20"), "row 20 is excluded"),
        ({}, ("C3", "row9, row8"), "without blanks"),
        ({}, ("C3", "row9,rowX"), "unknown row"),
    ]
    (tmp_path / "bashenv").write_text("")
    for extra, args, why in cases:
        rc, last, out = _rc(root, plugin, *args, env={**base, **extra})
        assert rc == 2 and why in out, (extra, out)
        assert last.startswith("RC_GATE_DONE overall=REFUSED"), out
    loose = tmp_path / "loose" / "libmetal_pjrt_native.dylib"
    loose.parent.mkdir()
    loose.write_text("plugin")
    rc, last, out = _rc(root, loose, env=base)
    assert rc == 2 and "frozen-*" in out, out
    (root / "tests" / "test_stub.py").write_text(STUB_TEST + "# edited\n")
    rc, last, out = _rc(root, plugin, env=base)
    assert rc == 2 and "tracked changes" in out, out
    _git(root, "checkout", "--", "tests/test_stub.py")
    fr = root / "scripts" / "model_bench" / "final_run.sh"
    keep = fr.read_text()
    fr.write_text(keep.replace("METALJAX_GATE_LOCK:-1", "NO_SWITCH"))
    _commit_all(root, "a final_run.sh without the switch")
    rc, last, out = _rc(root, plugin, "G", env=base)
    assert rc == 2 and "no METALJAX_GATE_LOCK switch" in out, out
    fr.write_text(keep)
    _commit_all(root, "the switch back")
    (g).mkdir(parents=True)
    (g / "plugin.txt").write_text("x\n")
    rc, last, out = _rc(root, plugin, "G", env=base)
    assert rc == 2 and "already holds gate records" in out, out
    assert not lock.exists() and not (tmp_path / "calls.log").exists()
    rc, last, out = _rc(root, plugin, "V,C3", env={**base, "FAKE_IDENT_RC": "2"})
    assert rc == 2 and last == f"RC_GATE_DONE overall=REFUSED(identity) dir={g}", out
    assert f"(driver/identity.err in {g})" in out, out
    calls = _cells(tmp_path / "calls.log")
    assert all(c.startswith(("caffeinate", "identity")) for c in calls), calls
    assert not lock.exists(), out
    # a CAP run's refusal names ITS directory (round 5: it said G/driver/)
    rc, last, out = _rc(root, plugin, "CAP", env={**base, "FAKE_IDENT_RC": "2"})
    assert rc == 2 and f"(driver-cap/identity.err in {g})" in out and \
        (g / "driver-cap" / "identity.err").is_file(), out
    assert not lock.exists(), out


def test_relprep_e_rc_gate_run_continues_and_warns(tmp_path):
    """A failed phase does not stop the later ones; a commit during the
    last phase is a WARNING and the run does not read PASS (also when every
    phase passed); a commit during G: C3 does not start."""
    root, lock, plugin, g = _rc_root(tmp_path)
    rc, last, out = _rc(root, plugin, "G,C3", env=_rc_env(
        tmp_path, FAKE_G_RC="1", FAKE_G_VERDICT="REGRESSION",
        FAKE_MOVE_HEAD="1"))
    assert rc == 1, out
    assert last == (f"RC_GATE_DONE overall=FAIL phases=G:1,C3:0 "
                    f"gates=REGRESSION tree=MOVED dir={g}"), out
    assert "WARNING: the tree moved during the run" in out, out
    assert any(c.startswith("stage_c3") for c in _cells(tmp_path / "calls.log"))
    assert not lock.exists()

    for n, (phases, moved_by) in enumerate((("C3", "C3"), ("G,C3", "G"))):
        gd = f"{RC_GD}-{n}"
        (tmp_path / "calls.log").unlink()
        rg = root / "scripts" / "release" / "run_gates.sh"
        if moved_by == "G":     # run_gates.sh commits instead of stage_c3.sh
            rg.write_text(STUB_RUN_GATES.replace(
                'rec "run_gates $*"', 'rec "run_gates $*"\n'
                'git -c user.name=t -c user.email=t@invalid -c commit.gpgsign=false '
                'commit -q --allow-empty -m "a merge during G"'))
            _commit_all(root, "a run_gates.sh that commits")
        r = subprocess.run(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                            str(plugin), gd, phases], capture_output=True,
                           text=True, timeout=300,
                           env=_rc_env(tmp_path, FAKE_MOVE_HEAD="1"))
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        gdir = g.parent / gd
        want = ("phases=C3:0" if moved_by == "C3"
                else "phases=G:0,C3:not-run")
        assert r.returncode == 1 and lines[-1] == (
            f"RC_GATE_DONE overall=FAIL {want} gates="
            f"{'n/a' if moved_by == 'C3' else 'PASS'} tree=MOVED dir={gdir}"), \
            r.stdout + r.stderr
        started = any(c.startswith("stage_c3") for c in
                      _cells(tmp_path / "calls.log"))
        assert started == (moved_by == "C3"), r.stdout
        assert not lock.exists()


def test_relprep_e_rc_gate_run_never_removes_a_lock_it_does_not_own(tmp_path):
    """A phase that replaced the owner file: the driver leaves that lock."""
    root, lock, plugin, g = _rc_root(tmp_path)
    rc, last, out = _rc(root, plugin, "C3", env=_rc_env(tmp_path,
                                                        FAKE_C3_STEAL="1"))
    assert rc == 0, out
    assert (lock / "owner").read_text() == "another-job\n", out


def _wait_for(pred, secs=30):
    end = time.time() + secs
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.1)
    return False


def test_relprep_e_rc_gate_run_term_while_waiting_takes_nothing(tmp_path):
    """Waiting for another holder it runs nothing; a TERM then ends it at
    once (overall=ABORTED) and its waiter takes nothing when the other job
    leaves (an ownerless lock would stop every job on the machine)."""
    root, lock, plugin, g = _rc_root(tmp_path)
    lock.mkdir()
    (lock / "owner").write_text("999 another-job\n")
    p = _start(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                str(plugin), RC_GD, "C3"], _rc_env(tmp_path))
    try:
        time.sleep(2)
        assert p.poll() is None and not (tmp_path / "c3.started").exists()
        os.kill(p.pid, signal.SIGTERM)
        out = p.communicate(timeout=30)[0]
        last = [l for l in out.splitlines() if l.strip()][-1]
        assert last.startswith("RC_GATE_DONE overall=ABORTED phases= "), out
        assert (lock / "owner").read_text() == "999 another-job\n"
        shutil.rmtree(lock)                     # the other job ends
        time.sleep(1)
        assert not lock.exists(), "a killed driver's waiter took the lock"
        assert not (tmp_path / "c3.started").exists()
    finally:
        _stop(p)


def test_relprep_e_rc_gate_run_abort_waits_for_the_phase_group(tmp_path):
    """TERM to the driver during a phase: it TERMs the phase's process group,
    keeps the lock until the group is gone (the stub C3 takes 2 s to tear
    down), frees the lock, says ABORTED.  (C3 is the last phase since
    round 4 -- CAP runs first --; that no later phase starts after an abort
    is ..._term_in_the_pause_acts_at_once's.)"""
    root, lock, plugin, g = _rc_root(tmp_path)
    env = _rc_env(tmp_path, FAKE_C3_SLEEP="30", FAKE_C3_TEARDOWN="2")
    p = _start(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                str(plugin), RC_GD, "C3"], env)
    try:
        assert _wait_for(lambda: (tmp_path / "c3.started").exists()), _stop(p)
        os.kill(p.pid, signal.SIGTERM)          # the driver only
        time.sleep(1)
        assert lock.is_dir() and f"RC gate {RC_GD}" in \
            (lock / "owner").read_text(), "lock freed while C3 still ran"
        out = p.communicate(timeout=60)[0]
        assert not lock.exists(), out
        last = [l for l in out.splitlines() if l.strip()][-1]
        assert last == (f"RC_GATE_DONE overall=ABORTED phases=C3:aborted "
                        f"gates=n/a tree=unchanged dir={g}"), out
        calls = _cells(tmp_path / "calls.log")
        ex = next(c for c in calls if c.startswith("stage_c3 exit"))
        assert f"RC gate {RC_GD}" in ex, calls   # still held at its exit
        assert not any(c.startswith(("bazel", "pytest")) for c in calls), calls
    finally:
        _stop(p)


def test_relprep_e_rc_gate_run_waits_for_an_orphaned_grandchild(tmp_path):
    """Killing only a phase's top script (run_gates.sh) orphans its
    foreground grandchild (model_gate.sh -> final_run.sh): the next phase
    starts only when that grandchild has exited, inside the same hold."""
    root, lock, plugin, g = _rc_root(tmp_path)
    env = _rc_env(tmp_path, FAKE_G_GRANDCHILD="3")
    p = _start(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                str(plugin), RC_GD, "G,C3"], env)
    try:
        steps = g / "driver" / "steps.log"
        assert _wait_for(lambda: steps.exists() and "START G" in
                         steps.read_text()), _stop(p)
        pg = int(steps.read_text().split("(process group ")[1].split(")")[0])
        assert _wait_for(lambda: any(c.startswith("run_gates") for c in
                                     _cells(tmp_path / "calls.log")))
        os.kill(pg, signal.SIGTERM)             # run_gates.sh only
        out = p.communicate(timeout=60)[0]
        calls = [c.split(" | ")[0:2] for c in _cells(tmp_path / "calls.log")
                 if not c.startswith(("caffeinate", "identity"))]
        names = [c[0] for c in calls]
        assert names.index("late cell") < next(
            i for i, n in enumerate(names) if n.startswith("stage_c3")), calls
        late = next(c for c in calls if c[0] == "late cell")
        assert f"RC gate {RC_GD}" in late[1], calls
        last = [l for l in out.splitlines() if l.strip()][-1]
        assert last.startswith("RC_GATE_DONE overall=FAIL phases=G:143,C3:0 "), out
        assert "the phase ends when its process group does" in out, out
        assert not lock.exists()
    finally:
        _stop(p)


def _rc_c3_root(tmp):
    """The real stage_c3.sh, its cell scripts and the REAL mem_guard.sh under
    rc_gate_run.sh (stub interpreters, a test lock)."""
    root, lock, plugin = _c3_root(tmp)
    mb = root / "scripts" / "model_bench"
    _exe(mb / "mem_guard.sh", (ROOT / "scripts/model_bench/mem_guard.sh")
         .read_text())
    rel = root / "scripts" / "release"
    _with_test_lock(ROOT / "scripts" / "release" / "rc_gate_run.sh",
                    rel / "rc_gate_run.sh", lock)
    (rel / "plugin_identity.py").write_text(STUB_IDENTITY)
    shutil.copy(ROOT / "scripts" / "model_bench" / "final_run.sh", mb)
    (root / ".gitignore").write_text(".venv\n")
    _git(root, "init", "-q")
    _commit_all(root, "rc+c3 root")
    b = tmp / "home" / ".cache" / "metaljax-bench"
    _exe(b / "venvs/gemma/bin/python", "#!/bin/bash\nexit 0\n")
    bins = tmp / "bin"
    for name, text in (("pmset", STUB_PMSET), ("caffeinate", STUB_CAFFEINATE),
                       ("bazel", STUB_BAZEL), ("top", STUB_TOP),
                       ("zprint", STUB_ZPRINT)):
        _exe(bins / name, text)
    return root, lock, plugin, b / "logs" / "release-gate" / RC_GD


@pytest.mark.parametrize("kill", ["driver", "stage"])
def test_relprep_e_real_stage_c3_never_frees_a_loaded_model(tmp_path, kill):
    """The real stage_c3.sh -> c3_row.sh -> mem_guard.sh under rc_gate_run.sh,
    a stub model that stays loaded and takes 2 s to unload: a TERM to the
    driver (the abort) or to stage_c3.sh alone never frees the lock while
    the model is loaded (before the fix a killed stage_c3.sh exited at once,
    the driver freed the lock and the model ran on without it)."""
    root, lock, plugin, g = _rc_c3_root(tmp_path)
    sha = __import__("hashlib").sha256(b"plugin").hexdigest()
    env = _rc_env(tmp_path, FAKE_SHA=sha, FAKE_JSON_PY=sys.executable,
                  FAKE_GUARD_LOG=str(tmp_path / "guard.log"),
                  FAKE_MODEL_SECS="6" if kill == "stage" else "60")
    p = _start(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                str(plugin), RC_GD, "C3", "row9,row8"], env)
    try:
        log = tmp_path / "calls.log"
        assert _wait_for(lambda: any("r1-distill-32b" in c for c in _cells(log)),
                         60), _stop(p)
        time.sleep(1)
        if kill == "driver":
            os.kill(p.pid, signal.SIGTERM)
        else:
            steps = (g / "driver" / "steps.log").read_text()
            pg = int(steps.split("(process group ")[1].split(")")[0])
            os.kill(pg, signal.SIGTERM)         # stage_c3.sh only
        time.sleep(1)
        assert lock.is_dir() and f"RC gate {RC_GD}" in \
            (lock / "owner").read_text(), "lock freed while the model ran"
        out = p.communicate(timeout=120)[0]
        calls = _cells(log)
        ends = [c for c in calls if c.startswith("model exit r1-distill-32b")]
        assert len(ends) == 1 and f"RC gate {RC_GD}" in ends[0], calls
        assert ("(TERM)" in ends[0]) == (kill == "driver"), ends
        assert not any("qwen36-35b-a3b" in c for c in calls), calls  # row 8
        assert not lock.exists(), out
        last = [l for l in out.splitlines() if l.strip()][-1]
        want = ("overall=ABORTED phases=C3:aborted" if kill == "driver"
                else "overall=FAIL phases=C3:143")
        assert last.startswith(f"RC_GATE_DONE {want} "), out
    finally:
        _stop(p)


def test_relprep_d_stage_c3_standalone_group_term_waits_for_the_model(tmp_path):
    """stage_c3.sh on its own (it holds the lock), a TERM to its whole process
    group (a Ctrl-C, a killed job): mem_guard.sh waits for its model to
    unload and every script waits for its children, so the stage frees the
    lock only after the model has exited (before the fix mem_guard.sh
    exited at once and the lock went while the model still unloaded)."""
    root, lock, plugin, g = _rc_c3_root(tmp_path)
    st = str(root / "scripts" / "model_bench" / "stage_c3.sh")
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT,
                  FAKE_MODEL_SECS="60")
    p = _start(["bash", st, "row9,row8", str(tmp_path / "gate")], env)
    try:
        log = tmp_path / "cells.log"
        assert _wait_for(lambda: any("r1-distill-32b" in c for c in _cells(log)),
                         60), _stop(p)
        time.sleep(1)
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(1)
        assert lock.is_dir() and "stage_c3.sh" in (lock / "owner").read_text(), \
            "lock freed while the model unloaded"
        p.wait(timeout=60)
        calls = _cells(log)
        ends = [c for c in calls if c.startswith("model exit r1-distill-32b")]
        assert len(ends) == 1 and "(TERM)" in ends[0] and \
            "stage_c3.sh" in ends[0], calls          # unloaded inside the hold
        assert not any("qwen36-35b-a3b" in c for c in calls), calls
        assert _wait_for(lambda: not lock.exists(), 10), "lock left behind"
    finally:
        _stop(p)


# ---- round 4: CAP first, the pause, what a phase inherits ------------------

STUB_CAP_TEST = r'''import os
def test_cap():
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(f"gc_hook pytest | CAP={os.environ.get('METALJAX_TEST_BUFFER_CAP')} | GATE_LOCK={os.environ.get('METALJAX_GATE_LOCK')}\n")
'''


def _machine_sections(path):
    """machine-state.txt as {label: text} ("--- <date> <time> <label>")."""
    out = {}
    for block in path.read_text().split("--- ")[1:]:
        head, _, body = block.partition("\n")
        out[head.split(" ", 2)[2]] = body
    return out


def test_relprep_e_rc_gate_run_cap_first_in_its_own_driver_dir(tmp_path):
    """Oleg, 2026-11-22: the real-cap tests run FIRST.  CAP alone logs into
    G/driver-cap/, and the gate after it (V,G,C3 into the same G) is NOT
    refused; a second CAP-alone run into that G is (its driver-cap/ holds a
    run).  CAP,V,G,C3 in one hold runs CAP first, then the 60 s pause, then
    V, G, the pause, C3, logging into G/driver/.  `zprint iokit.OSSet` is
    recorded at the start of every run and around CAP; a zprint that cannot
    be read says so.  (Before round 4 CAP ran last, every run logged into
    G/driver/ -- the gate after a CAP run was refused -- and zprint was
    read around CAP only.)"""
    root, lock, plugin, g = _rc_root(tmp_path)
    (root / "tests" / "test_gc_hook.py").write_text(STUB_CAP_TEST)
    _commit_all(root, "the real-cap test")
    log = tmp_path / "calls.log"
    # 1. CAP alone, Oleg at the machine
    rc, last, out = _rc(root, plugin, "CAP", env=_rc_env(tmp_path, FAKE_OSSET="1813486"))
    assert rc == 0 and last == (f"RC_GATE_DONE overall=PASS phases=CAP.pytest:0,"
                                f"CAP.bazel_test:0 gates=n/a tree=unchanged "
                                f"dir={g}"), out
    assert (g / "driver-cap" / "steps.log").is_file() and \
        not (g / "driver").exists(), out
    calls = _cells(log)
    assert [c.split(" | ")[0] for c in calls if not c.startswith(
        ("caffeinate", "identity"))] == [
        "gc_hook pytest", "bazel test //metal:buffer_layout_test "
        "--test_env=METALJAX_TEST_BUFFER_CAP", "bazel shutdown"], calls
    assert "CAP=real | GATE_LOCK=0" in calls[[c.split(" | ")[0] for c in calls]
                                             .index("gc_hook pytest")], calls
    sec = _machine_sections(g / "driver-cap" / "machine-state.txt")
    for label in ("start", "before CAP.pytest", "after CAP.bazel_test"):
        assert "zprint: iokit.OSSet" in sec[label] and "1813486" in sec[label], sec
    assert (tmp_path / "sleeps.log").exists() is False, "a pause after CAP alone"
    assert not lock.exists()
    # 1b. round 5: CAP named again for the same G (CAP,V,G,C3 typed instead
    # of V,G,C3) is refused -- a second real-cap run in the same boot adds a
    # second wired leftover -- nothing run
    n = len(_cells(log))
    for phases in ("CAP,V,G,C3", "CAP,G"):
        rc, last, out = _rc(root, plugin, phases, env=_rc_env(tmp_path))
        assert rc == 2 and "CAP already ran for" in out and \
            "the next step is V,G,C3" in out, (phases, out)
        assert len(_cells(log)) == n and not (g / "driver").exists(), out
    # 2. (after the reboot) the gate into the same G is not refused
    log.unlink()
    rc, last, out = _rc(root, plugin, "V,G,C3", env=_rc_env(tmp_path))
    assert rc == 0 and last.startswith("RC_GATE_DONE overall=PASS phases="
                                       "V.pytest:0,"), out
    sec = _machine_sections(g / "driver" / "machine-state.txt")
    assert "zprint: iokit.OSSet" in sec["start"] and "113486" in sec["start"], sec
    assert "zprint" not in sec["before G"], sec
    assert not any(c.startswith("bazel test //metal") for c in _cells(log))
    # 3. a second CAP-alone run into that G: refused, nothing run
    log.unlink()
    rc, last, out = _rc(root, plugin, "CAP", env=_rc_env(tmp_path))
    assert rc == 2 and "driver-cap holds an earlier run's driver logs" in out, out
    assert not log.exists()
    # 4. CAP,V,G,C3 in one hold (no reboot), zprint unreadable
    (tmp_path / "sleeps.log").unlink()
    gd2 = f"{RC_GD}-nocap-reboot"
    g2 = g.parent / gd2
    r = subprocess.run(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                        str(plugin), gd2, "CAP,V,G,C3"], capture_output=True,
                       text=True, timeout=300,
                       env=_rc_env(tmp_path, FAKE_ZPRINT_FAIL="1"))
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert r.returncode == 0 and lines[-1] == (
        f"RC_GATE_DONE overall=PASS phases=CAP.pytest:0,CAP.bazel_test:0,"
        f"V.pytest:0,V.execute_test:0,V.ingest_test:0,V.bazel_test:0,G:0,C3:0 "
        f"gates=PASS tree=unchanged dir={g2}"), r.stdout + r.stderr
    assert not (g2 / "driver-cap").exists()
    phases = [l.split("\t")[0] for l in
              (g2 / "driver" / "phases.tsv").read_text().splitlines()]
    assert phases == ["CAP.pytest", "CAP.bazel_test", "V.pytest",
                      "V.execute_test", "V.ingest_test", "V.bazel_test", "G",
                      "C3"], phases
    steps = [l.split(" ", 2)[2] for l in
             (g2 / "driver" / "steps.log").read_text().splitlines()]
    i = next(n for n, l in enumerate(steps) if l.startswith("END   CAP.bazel_test"))
    assert steps[i + 1] == "pause 60 s before V" and \
        steps[i + 2].startswith("START V.pytest"), steps
    assert "pause 60 s before C3" in steps, steps
    assert (tmp_path / "sleeps.log").read_text().split() == ["60", "60"]
    sec = _machine_sections(g2 / "driver" / "machine-state.txt")
    for label in ("start", "before CAP.pytest", "after CAP.bazel_test"):
        assert "zprint iokit.OSSet: could not be read (rc=1: zprint: " \
            "insufficient privileges)" in sec[label], sec
    names = [c.split(" | ")[0] for c in _cells(log)]
    assert names.index("bazel shutdown") < names.index("pytest"), names
    assert not lock.exists()


def test_relprep_e_rc_gate_run_term_in_the_pause_acts_at_once(tmp_path):
    """A TERM during the 60 s pause before C3 aborts at once (the pause
    sleeps in the background; before round 4 a foreground `sleep 60`
    delayed the trap until it ended): ABORTED, C3 never starts, the lock is
    freed."""
    root, lock, plugin, g = _rc_root(tmp_path)
    env = _rc_env(tmp_path, FAKE_SLEEP_REAL="1")
    p = _start(["bash", str(root / "scripts/release/rc_gate_run.sh"),
                str(plugin), RC_GD, "G,C3"], env)
    try:
        steps = g / "driver" / "steps.log"
        assert _wait_for(lambda: steps.exists() and "pause 60 s before C3" in
                         steps.read_text(), 60), _stop(p)
        t0 = time.time()
        os.kill(p.pid, signal.SIGTERM)
        out = p.communicate(timeout=20)[0]
        assert time.time() - t0 < 15, out
        last = [l for l in out.splitlines() if l.strip()][-1]
        assert last == (f"RC_GATE_DONE overall=ABORTED phases=G:0 gates=PASS "
                        f"tree=unchanged dir={g}"), out
        assert not (tmp_path / "c3.started").exists(), out
        assert not lock.exists(), out
    finally:
        _stop(p)


def test_relprep_e_rc_gate_run_phases_inherit_what_bash_gives(tmp_path):
    """The process-group wrapper changes nothing but the group: a phase sees
    SIGPIPE at its default disposition (`yes | head -1` -> 141) and no
    locale variable the launch did not have (the Python wrapper before round
    4 left SIGPIPE ignored -- 1, "Broken pipe" -- and added LC_CTYPE=C.UTF-8
    under env -i), and SIGINT / SIGQUIT at their default, as a stage run in
    the foreground by 0.11.9's chain.sh (bash starts a background job with
    both ignored; before round 5 every phase ran with them ignored)."""
    root, lock, plugin, g = _rc_root(tmp_path)
    rc, last, out = _rc(root, plugin, "G,C3", env=_rc_env(tmp_path))
    assert rc == 0, out
    probes = [c for c in _cells(tmp_path / "calls.log") if c.startswith("probe")]
    assert probes == [
        f"probe {who} pipe=141 lc_ctype=UNSET lc_all=UNSET lang=UNSET "
        f"int=DEFAULT quit=DEFAULT"
        for who in ("run_gates", "stage_c3")], probes
    steps = (g / "driver" / "steps.log").read_text()
    pg = int(steps.split("(process group ")[1].split(")")[0])
    assert f"START G -> {g}/driver/gates.log (process group {pg})" in steps, steps


# ---- round 5: the real caffeinate, stale flight logs, a TERM in the wait ---

def test_relprep_e_launch_through_the_real_caffeinate_ends(tmp_path):
    """The documented launches go through the REAL /usr/bin/caffeinate (a
    power assertion for a second): `caffeinate -ims bash rc_gate_run.sh`
    for CAP and for V,G,C3, and step 11's `caffeinate -ims bash
    stage_c3.sh`.  caffeinate runs the command in its own pid and forks a
    helper that becomes a CHILD of the driver (of the stage) and lives as
    long as it does: each must still end, print its last line and free the
    lock (before round 5 release() and c3_unlock waited for that helper
    forever, the lock held; the stub caffeinate could not show it)."""
    caf = "/usr/bin/caffeinate"
    if not os.access(caf, os.X_OK):
        pytest.skip("no /usr/bin/caffeinate")
    root, lock, plugin, g = _rc_root(tmp_path)
    (root / "tests" / "test_gc_hook.py").write_text(STUB_CAP_TEST)
    _commit_all(root, "the real-cap test")
    rcs = str(root / "scripts/release/rc_gate_run.sh")
    for phases, want in (("CAP", "phases=CAP.pytest:0,CAP.bazel_test:0 "),
                         ("V,G,C3", "phases=V.pytest:0,")):
        p = _start([caf, "-ims", "bash", rcs, str(plugin), RC_GD, phases],
                   _rc_env(tmp_path))
        try:
            out = p.communicate(timeout=90)[0]
        finally:
            _stop(p)
        last = [l for l in out.splitlines() if l.strip()][-1]
        assert p.returncode == 0 and last.startswith(
            f"RC_GATE_DONE overall=PASS {want}"), out
        assert "lock KEPT" not in out and not lock.exists(), out

    croot, clock, cplugin = _c3_root(tmp_path / "c3")
    st = str(croot / "scripts" / "model_bench" / "stage_c3.sh")
    env = _c3_env(tmp_path / "c3", cplugin, METALJAX_GATE_IDENTITY=C3_IDENT)
    p = _start([caf, "-ims", "bash", st, "row9", str(tmp_path / "c3" / "gate")],
               env)
    try:
        out = p.communicate(timeout=90)[0]
    finally:
        _stop(p)
    assert p.returncode == 0 and "STAGE C3 END [row9] failed_cells=0" in out, out
    assert "kept while children still run" not in out and not clock.exists(), out
    assert len(_cells(tmp_path / "c3" / "cells.log")) == 1


def test_relprep_d_stage_c3_never_waits_on_a_stale_flight_log(tmp_path):
    """c3_models_gone counts a flight log's pid only while it is still that
    cell's model: a stale flight log in the gate directory (an earlier run
    into the same G; pids wrap every 20-35 min) naming a pid that now
    belongs to a LIVE scripts/model_bench/ process started after the log,
    or naming the stage itself (a wrapper that wrote it, then exec'd the
    stage), does not make the stage wait (before round 5 it waited forever,
    holding the lock)."""
    root, lock, plugin = _c3_root(tmp_path)
    st = str(root / "scripts" / "model_bench" / "stage_c3.sh")
    gd = tmp_path / "gate"
    (gd / "c3").mkdir(parents=True)
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT)
    stale = gd / "c3" / "old-cell-1122-010101-flight.log"
    stale.write_text("# guard budget_gb=80 pid=0 cmd=x\n")
    time.sleep(1.5)                     # the pid is reused after the log
    other = subprocess.Popen(["bash", "-c", "while :; do /bin/sleep 1; done",
                              "scripts/model_bench/monitor-loop"])
    try:
        with open(stale, "w") as f:     # (the same file: its birth stays)
            f.write(f"# guard budget_gb=80 sys_gb=100 rss_gb=110 period=1 "
                    f"pid={other.pid} cmd=x\n")
        r = subprocess.run(["bash", st, "row9", str(gd)], capture_output=True,
                           text=True, env=env, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        assert other.poll() is None     # it was alive all along
    finally:
        other.kill()
        other.wait()
    driver = (gd / "c3" / "driver.log").read_text()
    assert "WAIT before" not in driver, driver
    assert len(_cells(tmp_path / "cells.log")) == 1
    assert not lock.exists()
    # a flight log naming the stage's own pid (written by its wrapper)
    gd2 = tmp_path / "gate2"
    wrap = ('mkdir -p "$1/c3"; echo "# guard budget_gb=80 sys_gb=100 rss_gb=110 '
            'period=1 pid=$$ cmd=x" > "$1/c3/self-1122-010101-flight.log"; '
            'exec bash "$2" row9 "$1"')
    r = subprocess.run(["bash", "-c", wrap, "_", str(gd2), st],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WAIT before" not in (gd2 / "c3" / "driver.log").read_text()
    assert not lock.exists()


def test_relprep_d_stage_c3_term_in_the_model_wait_keeps_the_lock(tmp_path):
    """A standalone stage (it holds its own lock) TERMed while it waits for
    a model orphaned by a hand-KILLed mem_guard.sh: the stage's exit waits
    for that model before it frees the lock, and no later cell starts
    (before round 5 the lock went at once, the model still loaded and
    unguarded: it is no child of the stage, so c3_unlock did not see it)."""
    root, lock, plugin, g = _rc_c3_root(tmp_path)
    st = str(root / "scripts" / "model_bench" / "stage_c3.sh")
    log = tmp_path / "cells.log"
    gd = tmp_path / "gate"
    env = _c3_env(tmp_path, plugin, METALJAX_GATE_IDENTITY=C3_IDENT,
                  FAKE_MODEL_SECS="15")
    p = _start(["bash", st, "row9,row8", str(gd)], env)
    try:
        spec = "r1-distill-32b"
        assert _wait_for(lambda: any(spec in c for c in _cells(log)), 60), \
            _stop(p)
        found = []
        assert _wait_for(lambda: found.append(_guard_pid(
            "mem_guard.sh 80 ", f"/{gd.name}/c3/{spec}-")) or
            found[-1] is not None, 10), _stop(p)
        os.kill(found[-1], signal.SIGKILL)       # the guard only, by hand
        drv = gd / "c3" / "driver.log"
        assert _wait_for(lambda: drv.exists() and "WAIT before row8" in
                         drv.read_text(), 30), _stop(p)
        os.kill(p.pid, signal.SIGTERM)           # the stage
        time.sleep(4)
        model_done = lambda: any(c.startswith(f"model exit {spec} (done)")
                                 for c in _cells(log))
        assert not model_done() and lock.is_dir() and \
            "stage_c3.sh" in (lock / "owner").read_text(), \
            "lock freed while the orphaned model was loaded"
        out = p.communicate(timeout=60)[0]
        calls = _cells(log)
        done = [c for c in calls if c.startswith(f"model exit {spec} (done)")]
        assert len(done) == 1 and "stage_c3.sh" in done[0], calls  # in the hold
        assert not any("qwen36-35b-a3b" in c for c in calls), calls  # no row 8
        assert not lock.exists(), out
    finally:
        _stop(p)


# ---- no developer-tools shim from a test environment -----------------------

def test_gitstub_every_env_finds_the_real_tools(tmp_path, monkeypatch):
    """Every environment builder hands its scripts the real git and otool
    before /usr/bin: there they are xcrun shims, and a failing lookup
    (SDKROOT=/x, a scratch HOME / TMPDIR) makes one ask macOS to install the
    Command Line Tools -- a dialog on the owner's screen (2026-11-22).
    Nothing runs in a built environment here: the tools are resolved on its
    PATH, and what is found runs in this process's own environment.  A child
    environment that would find a shim is refused before anything executes
    (and the refused command is /bin/sh's builtin echo: no shim either)."""
    envs = {"_clean_env": _clean_env(),
            "_clean_env(extra)": _clean_env(RELEASE_GATE_DIR=str(tmp_path)),
            "_env": _env(tmp_path),
            "_rc_env": _rc_env(tmp_path),
            "_c3_env": _c3_env(tmp_path, tmp_path / "p.dylib"),
            "_wheel_env": _wheel_env(tmp_path / "bin"),
            "this process (env=None)": dict(os.environ)}
    assert "git" in REAL_TOOLS, REAL_TOOLS
    if sys.platform == "darwin" and os.path.exists("/usr/bin/otool"):
        assert "otool" in REAL_TOOLS, REAL_TOOLS
    # ... each finds the session's real tools, from _TOOL_DIR, which holds
    # nothing else
    want = {n: os.path.join(_TOOL_DIR, n) for n in REAL_TOOLS}
    assert sorted(os.listdir(_TOOL_DIR)) == sorted(REAL_TOOLS), \
        os.listdir(_TOOL_DIR)
    for k, e in envs.items():
        for n, g in _env_tools(e).items():
            assert g is None or not _runs_dev_shim(g, n), f"{k}: {n} -> {g}"
            if n in want:
                assert g == want[n], f"{k}: {n} -> {g}, not {want[n]}"
    for n, real in REAL_TOOLS.items():
        assert os.path.isabs(real) and not _runs_dev_shim(real, n), (n, real)
        probe = _probe(n, real)
        assert probe and _probe(n, want[n]) == probe, (n, real, probe)
        if os.path.islink(want[n]):
            assert os.path.realpath(want[n]) == os.path.realpath(real), n
        else:
            assert shlex.quote(real) in Path(want[n]).read_text(), n
    assert REAL_GIT == os.path.realpath(REAL_TOOLS["git"])
    assert _git_version(REAL_GIT), REAL_GIT
    # ... and the hook every child process of this module passes
    assert subprocess.Popen is _ShimCheckedPopen
    if sys.platform == "darwin" and _is_dev_shim("/usr/bin/git"):
        gitonly = tmp_path / "gitonly"     # the real git, but otool's shim
        gitonly.mkdir()
        os.symlink(REAL_TOOLS["git"], gitonly / "git")
        wrap = tmp_path / "wrap"           # a script that runs the shim
        wrap.mkdir()
        (wrap / "git").write_text('#!/bin/sh\nexec /usr/bin/git "$@"\n')
        (wrap / "git").chmod(0o755)
        mark = tmp_path / "ran"
        cases = [("/usr/bin:/bin", "git"),
                 (f"{gitonly}:/usr/bin:/bin", "otool"),
                 (f"{wrap}:{_TOOL_DIR}:/usr/bin:/bin", "git")]
        for path, tool in cases:
            with pytest.raises(AssertionError,
                               match=f"finds {tool} at .*developer shim"):
                subprocess.run(["/bin/sh", "-c", f'echo > "{mark}"'],
                               env={"PATH": path})
            assert not mark.exists(), path
        # an inherited environment (no env=) is checked as well
        with monkeypatch.context() as m:
            m.setenv("PATH", "/usr/bin:/bin")
            with pytest.raises(AssertionError,
                               match="finds git at .*developer shim"):
                subprocess.run(["/bin/sh", "-c", f'echo > "{mark}"'])
        assert not mark.exists()


# ---- run-anyway: tests upstream skips on this backend, run anyway --------
# (2026-11-30.)  A synthetic file gated like upstream's (a
# @jtu.run_on_devices("cpu") decorator, an in-body test_device_matches
# check) against the REAL jax._src.test_util, with the device under test
# faked to "metal" (no backend is initialised: no GPU).  "Touching" a
# platform is faked through the probe's own lever: a call of
# compiler.compile_or_get_cached with a stand-in backend of that platform.

GATED = '''
import os, unittest
import pytest
import jax._src.test_util as jtu
MODE = os.environ.get("FAKE_MODE", "base")
jtu._get_device_tags = lambda: {"metal"}
jtu.device_under_test = lambda: "metal"
cpu_only = jtu.run_on_devices("cpu")     # an alias the line parser cannot see
import functools
from absl.testing import parameterized
import jax
from jax._src import dispatch as _dispatch
# device_put is stubbed (no backend may start here); the probe wraps the stub
_dispatch._device_put_impl = lambda x, *a, **k: None

def call_twice(f):                       # a wrapper calling the test twice
    @functools.wraps(f)
    def w(self):
        f(self)
        f(self)
    return w

def touch(platform):
    from jax._src import compiler
    class B:
        pass
    b = B()
    b.platform = platform
    try:
        compiler.compile_or_get_cached(b, None, None, None, None, None)
    except Exception:
        pass

class G(unittest.TestCase):
    @jtu.run_on_devices("cpu")
    def test_deco(self):
        # an in-test device branch keeps answering truly (a "cpu" tag on the
        # device would flip it)
        self.assertFalse(jtu.test_device_matches(["cpu"]))
        self.assertEqual(jtu.device_under_test(), "metal")
        touch("cpu" if MODE == "cpuonly" else "metal")
        if MODE == "cpumixed":           # a computation on the CPU device too
            touch("cpu")
        if MODE == "decofail":
            self.fail("boom - deco")

    def test_body(self):
        if not jtu.test_device_matches(["cpu", "gpu"]):
            self.skipTest("cpu or gpu only")
        touch("metal")
        if MODE == "bodyfail":
            self.fail("boom - body")

    @jtu.run_on_devices("cpu")
    def test_unlisted(self):
        touch("metal")

    @jtu.run_on_devices("cpu")
    def test_other_skip(self):
        touch("metal")
        self.skipTest("needs 2 devices")

    def test_plain(self):
        touch("metal")

    @jtu.run_on_devices("cpu")
    @jtu.run_on_devices("gpu")
    def test_stacked(self):          # two gates: only one may be listed
        touch("metal")

    @jtu.run_on_devices("cpu")
    def test_subs(self):
        touch("metal")
        for k in range(3):
            with self.subTest(k=k):
                if MODE == "subskip" and k > 0:
                    self.skipTest("these iterations skip now")

    @jtu.run_on_devices("cpu")
    @unittest.expectedFailure
    def test_xfail(self):
        touch("metal")
        self.fail("an expected failure")

    @jtu.run_on_devices("cpu")
    @jtu.run_on_devices("cpu")
    def test_dup(self):              # the same list twice: ambiguous
        touch("metal")

    @jtu.run_on_devices("cpu")
    @cpu_only
    def test_alias(self):            # a second "cpu" gate through an alias
        touch("metal")

    def test_body_twice(self):       # an in-body gate evaluated twice
        for _ in range(2):
            if not jtu.test_device_matches(["cpu", "gpu"]):  # body-twice
                self.skipTest("cpu or gpu only")
        touch("metal")

    @call_twice
    @jtu.run_on_devices("cpu")
    def test_twocalls(self):         # one gate evaluated twice, sequentially
        touch("metal")

    @jtu.run_on_devices("cpu")
    def test_memspace(self):         # a memory-space device_put
        touch("metal")
        _dispatch._device_put_impl(1.0, device=jax.memory.Space.Device)


class P(parameterized.TestCase):
    @parameterized.parameters(1, 2)
    @jtu.run_on_devices("cpu")
    def test_param(self, k):         # two listed ids on one decorator site
        touch("metal")


@pytest.fixture(autouse=True)
def _teardown_error(request):
    yield
    # only in the second pass (its pytest process alone has the spec): the
    # normal pass's skipped test_deco stays clean
    if MODE == "tderr" and request.node.name == "test_deco" and \
            os.environ.get("MJ_RUN_ANYWAY_SPEC"):
        raise RuntimeError("a teardown error after a passing call")
'''


def _gated_line(pattern, nth=0):
    hits = [n for n, l in enumerate(GATED.split("\n"), 1) if pattern in l]
    return hits[nth]


RA_DECO = _gated_line('@jtu.run_on_devices("cpu")', 0)
RA_BODY = _gated_line('if not jtu.test_device_matches(["cpu", "gpu"])')
RA_UNL = _gated_line('@jtu.run_on_devices("cpu")', 1)
RA_OTHER = _gated_line('@jtu.run_on_devices("cpu")', 2)
RA_STACK = _gated_line('@jtu.run_on_devices("cpu")', 3)
RA_SUBS = _gated_line('@jtu.run_on_devices("cpu")', 4)
RA_XFAIL = _gated_line('@jtu.run_on_devices("cpu")', 5)
RA_DUP = _gated_line('@jtu.run_on_devices("cpu")', 6)
RA_ALIAS = _gated_line('@jtu.run_on_devices("cpu")', 8)
RA_TWICE_BODY = _gated_line("# body-twice")
RA_TWOCALLS = _gated_line('@jtu.run_on_devices("cpu")', 9)
RA_MEMSPACE = _gated_line('@jtu.run_on_devices("cpu")', 10)
RA_PARAM = _gated_line('@jtu.run_on_devices("cpu")', 11)
RA_TRUTH = _gated_line('self.assertFalse(jtu.test_device_matches(["cpu"]))')


def _ra_paths():
    d = _GROOT[0] / "notes" / "data"
    return (d / f"pinned-{PIN_VERSION}-run-anyway.txt",
            d / f"pinned-{PIN_VERSION}-run-anyway-counts.csv",
            d / f"pinned-{PIN_VERSION}-test-helpers.tsv")


def _ra_entry(test, line, f="gated_test.py", text='@jtu.run_on_devices("cpu")'):
    return (f"{PIN}/tests/{f}::G::{test}  # gate {f}:{line} {text} | "
            f"synthetic: meaningful on Metal")


RA_STD = [_ra_entry("test_deco", RA_DECO),
          _ra_entry("test_body", RA_BODY,
                    text='test_device_matches(["cpu", "gpu"])')]


class _RA:
    """Install (and commit) a run-anyway list -- with its baseline when
    given -- and/or a helper table in the gate root for the duration of a
    case; everything is removed (and committed) on exit, so the other cases
    of this module keep running with the feature off."""

    def __init__(self, entries=None, counts=None, helpers=None):
        self.entries, self.counts, self.helpers = entries, counts, helpers

    def __enter__(self):
        lst, cnt, hlp = _ra_paths()
        if self.entries is not None:
            lst.write_text("# synthetic run-anyway list\n"
                           + "".join(e + "\n" for e in self.entries))
        if self.counts is not None:
            cnt.write_text(self.counts)
        if self.helpers is not None:
            hlp.write_text(self.helpers)
        _commit_all(_GROOT[0], "install run-anyway")
        return self

    def __exit__(self, *exc):
        for p in _ra_paths():
            p.unlink(missing_ok=True)
        _commit_all(_GROOT[0], "remove run-anyway")


def _ra_counts_text(run):
    """The run-anyway baseline as the code under test defines it (the
    second pass's test-level counts per listed file)."""
    rows = list(csv.DictReader(open(run / "run_anyway_summary.csv")))
    out = ["file," + ",".join(R.TEST_COUNT_FIELDS)]
    for r in sorted(rows, key=lambda r: r["file"]):
        tc = R.load_outcomes(run / R.ra_outcomes_name(r["file"]))["test_counts"]
        out.append(r["file"] + "," + ",".join(str(tc[k])
                                              for k in R.TEST_COUNT_FIELDS))
    return "\n".join(out) + "\n"


@pytest.fixture(scope="module")
def rasetup(tmp_path_factory, groot):
    """A gated tree, its normal-pass reference (no failures), and the
    standard list's baseline (measured with the list installed)."""
    _GROOT[:] = [groot]
    base = tmp_path_factory.mktemp("ragate")
    tree = _make_tree(base, PIN, {"gated_test.py": GATED, "beta_test.py": BETA})
    run0 = _run(tree, base / "run-off", "base")
    wl = _write_wl(base / "pinned-RA-failures.txt", f"{PIN}/tests", [],
                   _baseline_rows(run0))
    with _RA(RA_STD):
        run1 = _run(tree, base / "run-on", "base")
    counts = _ra_counts_text(run1)
    return base, tree, wl, counts


def _ra_case(rasetup, name, mode="base", entries=None, counts=None, wl=None,
             extra=(), mutate=None, **env):
    """Run the gated tree with `entries` installed (default: the standard
    list and its baseline) and judge it; mutate(run) edits a COPY of the
    records first."""
    base, tree, wl0, counts0 = rasetup
    entries = RA_STD if entries is None else entries
    with _RA(entries, counts0 if counts is None else counts):
        run = _run(tree, base / name, mode, **env)
        if mutate is not None:
            mutate(run)
        rc, rec, out = _diff(run, wl or wl0, *extra)
    return rc, rec, out, run


def test_ra_second_pass_never_moves_the_headline(rasetup):
    base, tree, wl, counts = rasetup
    off, on = base / "run-off", base / "run-on"
    strip = lambda p: [{k: v for k, v in r.items() if k != "seconds"}
                       for r in csv.DictReader(open(p))]
    assert strip(off / "summary.csv") == strip(on / "summary.csv")
    for f in ("failures.txt", "errors.txt", "selection.txt"):
        assert (off / f).read_text() == (on / f).read_text(), f
    for rel in ("gated_test.py", "beta_test.py"):
        a = json.loads((off / R.outcomes_name(rel)).read_text())
        b = json.loads((on / R.outcomes_name(rel)).read_text())
        assert sorted(map(str, a["reports"])) == sorted(map(str, b["reports"]))
        la = R.parse_pytest_output((off / R.log_name(rel)).read_text())
        lb = R.parse_pytest_output((on / R.log_name(rel)).read_text())
        assert la["counts"] == lb["counts"], rel
    # the normal pass still skips the gated tests; only the second pass ran
    tests = json.loads((on / R.outcomes_name("gated_test.py")).read_text())
    assert tests["tests"][_id("G::test_deco", "gated_test.py")] == "skipped"
    assert "run_anyway" not in json.loads((off / "run.json").read_text())
    assert not list(off.glob("*.run-anyway.*"))
    # the verdicts: the headline totals are the same numbers
    with _RA(RA_STD, counts):
        rc, rec_on, out = _diff(on, wl)
    assert (rc, rec_on["status"]) == (0, "PASS"), out
    rc, rec_off, out = _diff(off, wl)
    assert (rc, rec_off["status"]) == (0, "PASS"), out
    assert rec_on["totals"] == rec_off["totals"]
    assert rec_on["test_totals"] == rec_off["test_totals"]
    assert rec_on["headline"].removesuffix(
        " (run-anyway pass included)") == rec_off["headline"]
    assert rec_on["headline"] != rec_off["headline"]
    ra = rec_on["run_anyway"]
    assert ra["totals"]["passed"] == 2 and ra["totals"]["deselected"] == 13
    assert "run_anyway" not in rec_off
    assert "Run-anyway pass" in rec_on["markdown"]
    assert "Run-anyway pass" not in rec_off["markdown"]


def test_ra_plugin_admits_only_listed_gates_and_answers_truly(rasetup):
    """test_deco asserts test_device_matches(["cpu"]) is False inside the
    test: the lever lifts the gate, not the device.  test_unlisted (gated
    like test_deco) is never run, and a listed id whose annotation names
    ANOTHER gate line is refused (it stays skipped: coverage lost)."""
    base, tree, wl, counts = rasetup
    run = base / "run-on"
    g = json.loads((run / R.ra_gates_name("gated_test.py")).read_text())
    assert sorted(g["selected"]) == sorted(
        _id(f"G::{t}", "gated_test.py") for t in ("test_deco", "test_body"))
    deco = g["tests"][_id("G::test_deco", "gated_test.py")]
    assert [x["kind"] for x in deco["admitted"]] == ["decorator"]
    assert {"site": f"gated_test.py:{RA_TRUTH}", "answer": False,
            "call": "test_device_matches(['cpu'])"} in deco["queries"]
    assert deco["compiles"] == {"metal": 1}
    body = g["tests"][_id("G::test_body", "gated_test.py")]
    assert body["admitted"] == [{"site": f"gated_test.py:{RA_BODY}",
                                 "kind": "call", "devices": ["cpu", "gpu"]}]
    o = R.load_outcomes(run / R.ra_outcomes_name("gated_test.py"))
    assert _id("G::test_unlisted", "gated_test.py") not in o["tests"]
    # the wrong gate line: refused, the test stays skipped
    wrong = [_ra_entry("test_deco", RA_UNL)]
    rc, rec, out, run2 = _ra_case(rasetup, "run-wronggate", entries=wrong,
                                  counts="")
    g2 = json.loads((run2 / R.ra_gates_name("gated_test.py")).read_text())
    t2 = g2["tests"][_id("G::test_deco", "gated_test.py")]
    assert t2["admitted"] == [] and t2["refused"], t2
    assert rec["status"] == "REGRESSION", out
    assert any("no listed gate was admitted" in x
               for x in rec["run_anyway"]["coverage_lost"]), out


def test_ra_new_failure_is_regression_and_whitelist_classes_apply(rasetup):
    base, tree, wl, counts = rasetup
    rc, rec, out, run = _ra_case(rasetup, "run-decofail", "decofail")
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    deco = _id("G::test_deco", "gated_test.py")
    assert rec["run_anyway"]["new_failures"] == [deco], out
    assert rec["new_failures"] == [], out           # the headline's own list
    assert (run / "run_anyway_failures.txt").read_text().split() == [deco]
    assert (run / "failures.txt").read_text() == ""
    # whitelisted with a class: still failing, PASS; UNCLASSIFIED: REGRESSION
    known = _write_wl(base / "pinned-RAK-failures.txt", f"{PIN}/tests",
                      [(deco, KNOWN)], _baseline_rows(run))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, known)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert rec["run_anyway"]["still_failing"] == [deco]
    uncl = _write_wl(base / "pinned-RAU-failures.txt", f"{PIN}/tests",
                     [(deco, "UNCLASSIFIED")], _baseline_rows(run))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, uncl)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["run_anyway"]["unvetted"] == [deco]
    # ... and the whitelisted id that passes in the second pass is FIXED,
    # never "skipped now" by the normal pass
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(base / "run-on", known)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert rec["run_anyway"]["fixed"] == [deco] and not rec["coverage_lost"]


def test_ra_listed_id_skipped_for_another_reason_is_coverage_lost(rasetup):
    entries = RA_STD + [_ra_entry("test_other_skip", RA_OTHER)]
    rc, rec, out, run = _ra_case(rasetup, "run-otherskip", entries=entries)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    lost = rec["run_anyway"]["coverage_lost"]
    assert any("test_other_skip" in x and "skipped for another reason" in x
               for x in lost), out


def test_ra_listed_id_not_collected_is_coverage_lost(rasetup):
    entries = RA_STD + [_ra_entry("test_gone", RA_DECO)]
    rc, rec, out, run = _ra_case(rasetup, "run-gone", entries=entries)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert any("test_gone: not collected" in x and "no longer exists" in x
               for x in rec["run_anyway"]["coverage_lost"]), out
    # the other ids still ran: a stale id costs only itself
    assert rec["run_anyway"]["totals"]["passed"] == 2, out


def test_ra_baseline_coverage_lost_and_drift(rasetup):
    base, tree, wl, counts = rasetup
    # the baseline says 3 executed: the file's coverage is lost
    more = counts.replace("gated_test.py,2,2,2", "gated_test.py,3,3,3")
    assert more != counts
    rc, rec, out, run = _ra_case(rasetup, "run-baselost", counts=more)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    # no baseline at all, and a row for a file the list does not name
    rc, rec, out, run = _ra_case(rasetup, "run-nobase", counts="")
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    stale = counts + "beta_test.py," + ",".join(["1"] * 10) + "\n"
    rc, rec, out, run = _ra_case(rasetup, "run-stalebase", counts=stale)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


def test_ra_upstream_runs_it_now_is_incomplete(rasetup):
    entries = RA_STD + [_ra_entry("test_plain", RA_DECO)]
    base, tree, wl, counts = rasetup
    c = counts.replace("gated_test.py,2,2,2", "gated_test.py,3,3,3")
    rc, rec, out, run = _ra_case(rasetup, "run-upstream", entries=entries,
                                 counts=c)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert rec["run_anyway"]["upstream_runs_now"] == [
        _id("G::test_plain", "gated_test.py")], out


def test_ra_no_metal_touch_is_incomplete(rasetup):
    rc, rec, out, run = _ra_case(rasetup, "run-cpuonly", "cpuonly")
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert rec["run_anyway"]["no_metal"] == [
        _id("G::test_deco", "gated_test.py")], out
    # the probe recorded where the CPU request came from, and never failed
    g = json.loads((run / R.ra_gates_name("gated_test.py")).read_text())
    t = g["tests"][_id("G::test_deco", "gated_test.py")]
    assert t["compiles"] == {"cpu": 1}, t
    assert t["origins"]["compiles"]["cpu"] == {"jax": 1}, t
    assert t["first_stack"]["cpu"] and "probe_errors" not in t, t
    assert not any("probe_errors" in x for x in g["tests"].values())


def test_ra_cpu_computation_is_incomplete(rasetup):
    """A listed test that touched metal but also ran something on the CPU
    device of its own is not a Metal test (DLPack imports of CPU tensors)."""
    rc, rec, out, run = _ra_case(rasetup, "run-cpumixed", "cpumixed")
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert rec["run_anyway"]["cpu_own"] == [
        _id("G::test_deco", "gated_test.py")], out
    assert rec["run_anyway"]["no_metal"] == [], out


@pytest.mark.parametrize("what", ["outcomes", "gates", "log", "csv",
                                  "runjson", "listedit"])
def test_ra_missing_or_unreadable_second_pass_record_is_incomplete(
        rasetup, what):
    def mutate(run):
        if what == "outcomes":
            (run / R.ra_outcomes_name("gated_test.py")).unlink()
        elif what == "gates":
            (run / R.ra_gates_name("gated_test.py")).write_text("{trunc")
        elif what == "log":
            (run / R.ra_log_name("gated_test.py")).unlink()
        elif what == "csv":
            (run / "run_anyway_summary.csv").unlink()
        elif what == "runjson":
            m = json.loads((run / "run.json").read_text())
            del m["run_anyway"]
            (run / "run.json").write_text(json.dumps(m))
        elif what == "listedit":
            m = json.loads((run / "run.json").read_text())
            m["run_anyway"]["sha256"] = "0" * 64
            (run / "run.json").write_text(json.dumps(m))
    rc, rec, out, run = _ra_case(rasetup, f"run-mut-{what}", mutate=mutate)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


def test_ra_list_annotation_and_reference_rules(rasetup):
    base, tree, wl, counts = rasetup
    # an entry without '# gate <file>:<line> <text> | <reason>'
    bad = RA_STD + [f"{PIN}/tests/gated_test.py::G::test_unlisted  # reason"]
    rc, rec, out, run = _ra_case(rasetup, "run-badnote", entries=bad)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    # a list judged from another file outside --smoke; an uncommitted edit
    with _RA(RA_STD, counts):
        run = _run(tree, base / "run-ref", "base")
        other = base / "other-run-anyway.txt"
        shutil.copy(_ra_paths()[0], other)
        shutil.copy(_ra_paths()[1], base / "other-run-anyway-counts.csv")
        rc, rec, out = _diff(run, wl, "--run-anyway", str(other))
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
        rc, rec, out = _diff(run, wl, "--run-anyway", str(other), "--smoke")
        assert rec["status"] == "PASS", out
        rc, rec, out = _diff(run, wl)
        assert (rc, rec["status"]) == (0, "PASS"), out
        assert rec["references"]["run_anyway"]["git_blob"], out
        with open(_ra_paths()[1], "a") as f:
            f.write("\n")                                   # not committed
        rc, rec, out = _diff(run, wl, install=False)
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    # the list removed, a run that made the pass: INCOMPLETE (stale run)
    rc, rec, out = _diff(run, wl)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out


def test_ra_emit_regenerates_and_refuses_to_absorb(rasetup):
    base, tree, wl, counts = rasetup
    lst = lambda: _ra_paths()[0]
    gone = _ra_entry("test_gone", RA_DECO)
    plain = _ra_entry("test_plain", RA_DECO)
    c3 = counts.replace("gated_test.py,2,2,2", "gated_test.py,3,3,3")
    with _RA(RA_STD + [gone, plain], c3):
        run = _run(tree, base / "run-emit", "base")
        before = lst().read_bytes()
        # never from a smoke run, never into another file
        rc, rec, out = _diff(run, wl, "--smoke", "--emit-run-anyway",
                             str(lst()))
        assert rc == 2 and "REFUSED" in out and lst().read_bytes() == before
        rc, rec, out = _diff(run, wl, "--emit-run-anyway",
                             str(base / "x-run-anyway.txt"))
        assert rc == 2 and not (base / "x-run-anyway.txt").exists(), out
        rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(lst()))
        assert rc == 0, out
        assert f"REMOVED {gone.split('  #')[0]}: no longer exists" in out
        assert f"REMOVED {plain.split('  #')[0]}: upstream no longer" in out
        text = lst().read_text()
        assert RA_STD[0] in text and RA_STD[1] in text, text
        assert "# synthetic run-anyway list" in text, text   # provenance kept
        assert text.count("# Run-anyway list:") == 1, text
        assert "::G::test_gone" not in text
        assert "::G::test_plain" not in text
        new_counts = _ra_paths()[1].read_text()
        _commit_all(_GROOT[0], "regenerated")
        assert "gated_test.py,2,2,2" in new_counts, new_counts
        run2 = _run(tree, base / "run-emit2", "base")
        rc, rec, out = _diff(run2, wl, install=False)
        assert (rc, rec["status"]) == (0, "PASS"), out
    # a failing or skipped listed id is never absorbed
    for mode, entries in (("decofail", RA_STD),
                          ("base", RA_STD + [_ra_entry("test_other_skip",
                                                       RA_OTHER)])):
        with _RA(entries, counts):
            run = _run(tree, base / f"run-emit-{mode}-{len(entries)}", mode)
            before = lst().read_bytes()
            rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(lst()))
            assert rc == 2 and "REFUSED" in out, out
            assert lst().read_bytes() == before


HELPER_SRC = "VALUE = 41\n"
HELPED = '''
from jax._src import mj_synthetic_helper as h

def test_helped():
    assert h.VALUE + 1 == 42
'''


def test_helpers_table_injects_exactly_its_modules(rasetup, tmp_path):
    base = tmp_path
    tree = _make_tree(base, PIN, {"helped_test.py": HELPED,
                                  "beta_test.py": BETA})
    srcdir = tree.parent / "jax" / "_src"
    srcdir.mkdir(parents=True)
    (srcdir / "mj_synthetic_helper.py").write_text(HELPER_SRC)
    # off: the module is not in the installed jax -> collection error
    off = _run(tree, base / "run-hoff", "base")
    assert R.parse_pytest_output((off / "helped_test.log").read_text())[
        "counts"]["errors"] == 1
    assert "helpers" not in json.loads((off / "run.json").read_text())
    table = ("# synthetic helper table\n"
             "helped_test.py\tjax._src.mj_synthetic_helper,jax._src.test_util"
             "\tsynthetic: a source-tree-only helper\n")
    with _RA(helpers=table):
        on = _run(tree, base / "run-hon", "base")
        c = R.parse_pytest_output((on / "helped_test.log").read_text())
        assert (c["counts"]["passed"], c["counts"]["errors"]) == (1, 0)
        meta = json.loads((on / "run.json").read_text())
        rec = meta["helpers"]["files"]["helped_test.py"]
        assert rec["jax._src.mj_synthetic_helper"]["injected"] is True
        # a module the installed jax has is never shadowed
        assert rec["jax._src.test_util"]["injected"] is False
        assert "installed jax" in rec["jax._src.test_util"]["why"]
        h = json.loads((on / R.helpers_out_name("helped_test.py")).read_text())
        assert h["modules"]["jax._src.mj_synthetic_helper"]["imported"]
        assert "beta_test.py" not in meta["helpers"]["files"]
        assert not (srcdir / "__pycache__").exists()      # read-only tree
        wl = _write_wl(base / "pinned-H-failures.txt", f"{PIN}/tests", [],
                       _baseline_rows(on))
        rc, recd, out = _diff(on, wl)
        assert (rc, recd["status"]) == (0, "PASS"), out
        assert "Helper modules injected" in recd["markdown"]
        # the table committed but the run made without it
        rc, recd, out = _diff(off, wl)
        assert recd["status"] != "PASS", out
        # ... and a run whose record names another table
        on2 = _run(tree, base / "run-hon2", "base")
    m = json.loads((on2 / "run.json").read_text())
    m["helpers"]["sha256"] = "1" * 64
    (on2 / "run.json").write_text(json.dumps(m))
    with _RA(helpers=table):
        rc, recd, out = _diff(on2, wl, install=False)
        assert (rc, recd["status"]) == (3, "INCOMPLETE"), out
    # no table, a run that injected: INCOMPLETE
    rc, recd, out = _diff(on, wl)
    assert (rc, recd["status"]) == (3, "INCOMPLETE"), out


def test_filter_names_a_file_exactly(tmp_path):
    tree = _make_tree(tmp_path, PIN, {"lax_test.py": BETA,
                                      "random_lax_test.py": BETA,
                                      "aot_test.py": BETA,
                                      "api_test.py": BETA,
                                      "array_api_test.py": BETA,
                                      "custom_api_test.py": BETA})
    pick = lambda *f: [str(p) for p in R.select_files(tree, list(f))]
    assert pick("lax_test.py") == ["lax_test.py"]
    # the port's case (0.12.1 port.md 8.1): api_test.py is a substring of
    # array_api_test.py and custom_api_test.py
    assert pick("api_test.py") == ["api_test.py"]
    assert pick("api_test") == ["api_test.py", "array_api_test.py",
                                "custom_api_test.py"]
    assert pick("lax_test") == ["lax_test.py", "random_lax_test.py"]
    assert pick("aot_test") == ["aot_test.py"]
    assert pick("lax_test.py", "aot") == ["aot_test.py", "lax_test.py"]


# the last commit before the run-anyway feature: its diff is the reference
# for "no list -> byte-identical output"
PRE_RUN_ANYWAY = "9bc67c9"
RELEASE_RUN = Path.home() / (".cache/metaljax-bench/logs/release-gate/"
                             "2026-11-26/jaxtests")


def test_ra_off_output_is_byte_identical_to_before(tmp_path):
    """No list, no table: the diff's report and record on the 0.12.0
    release run (a COPY) are byte-identical to the pre-feature diff's."""
    old = subprocess.run([REAL_GIT, "-C", str(ROOT), "show",
                          f"{PRE_RUN_ANYWAY}:scripts/release/jax_suite_diff.py"],
                         capture_output=True, text=True, timeout=60)
    if old.returncode != 0 or not RELEASE_RUN.is_dir():
        pytest.skip("pre-feature commit or the 0.12.0 release run not here")
    root = _make_gateroot(tmp_path / "g")
    (root / "scripts" / "release" / "jax_suite_diff_pre.py").write_text(
        old.stdout)
    for name in (f"pinned-{PIN_VERSION}-failures.txt",
                 f"pinned-{PIN_VERSION}-counts.csv"):
        shutil.copy(ROOT / "notes" / "data" / name, root / "notes" / "data")
    _commit_all(root, "pair + the pre-feature diff")
    run = tmp_path / "jaxtests"
    shutil.copytree(RELEASE_RUN, run)
    outs = {}
    for tag, script in (("pre", "jax_suite_diff_pre.py"),
                        ("now", "jax_suite_diff.py")):
        md, js = tmp_path / f"{tag}.md", tmp_path / f"{tag}.json"
        r = subprocess.run([sys.executable, str(root / "scripts" / "release" /
                                                 script), str(run),
                            "--md", str(md), "--json", str(js)],
                           capture_output=True, text=True, env=_clean_env(),
                           timeout=600)
        outs[tag] = (r.returncode, r.stdout, md.read_bytes(), js.read_bytes())
    assert outs["pre"] == outs["now"]
    assert b"Run-anyway" not in outs["now"][2]


def test_ra_regression_blocks_whitelist_regeneration(rasetup):
    """--emit-whitelist never runs over a run-anyway REGRESSION."""
    base, tree, wl, counts = rasetup
    with _RA(RA_STD, counts):
        run = _run(tree, base / "run-emitwl-decofail", "decofail")
        _install(wl)
        before = _snapshot()
        rc, rec, out = _diff(run, wl, "--emit-whitelist",
                             str(_default_pair()[0]))
        assert rc == 2 and "REFUSED" in out and "run-anyway" in out, out
        assert _snapshot() == before
        # the same run without the failure regenerates
        run2 = _run(tree, base / "run-emitwl-base", "base")
        rc, rec, out = _diff(run2, wl, "--emit-whitelist",
                             str(_default_pair()[0]))
        assert rc == 0, out


# ---- run-anyway, review round 1 (2026-11-30): each case fails on the code
# before its fix ------------------------------------------------------------

def _ra_self(rasetup, name, entries, mode="base", extra=(), wl=None,
             mutate=None, **env):
    """Run with `entries` and judge the run against a baseline measured
    from that same run (for cases whose verdict is about the second pass's
    statuses, not its counts)."""
    base, tree, wl0, _ = rasetup
    with _RA(entries, ""):
        run = _run(tree, base / name, mode, **env)
    counts = _ra_counts_text(run)
    if mutate is not None:
        mutate(run)
    with _RA(entries, counts):
        rc, rec, out = _diff(run, wl or wl0, *extra)
    return rc, rec, out, run, counts


DECO_ID = _id("G::test_deco", "gated_test.py")


def test_ra1_teardown_error_of_a_passing_listed_test(rasetup):
    """(fix 1) the call passes, the teardown errors: an ERROR node."""
    base, tree, wl, counts = rasetup
    rc, rec, out, run = _ra_case(rasetup, "run-tderr", "tderr")
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert rec["run_anyway"]["new_errors"] == [DECO_ID], out
    # whitelisted 'ERROR <id>' with a class: still failing, PASS, and the
    # entry is neither FIXED by the normal pass's skip (fix 5) nor removed
    known = _write_wl(base / "pinned-RAE-failures.txt", f"{PIN}/tests",
                      [(f"ERROR {DECO_ID}", KNOWN)], _baseline_rows(run))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, known)
        assert (rc, rec["status"]) == (0, "PASS"), out
        assert rec["run_anyway"]["still_failing"] == [f"ERROR {DECO_ID}"]
        assert f"ERROR {DECO_ID}" not in rec["fixed"], out
        rc, rec, out = _diff(run, known, "--emit-whitelist",
                             str(_default_pair()[0]), install=False)
        assert rc == 0, out
        assert f"ERROR {DECO_ID}" in _default_pair()[0].read_text(), out
        # on a clean run the entry is not FIXED by the normal pass's skip
        rc, rec, out = _diff(base / "run-on", known)
        assert f"ERROR {DECO_ID}" not in rec["fixed"], out
    # --emit-run-anyway refuses an erroring listed id
    with _RA(RA_STD, counts):
        before = _ra_paths()[0].read_bytes()
        rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(_ra_paths()[0]))
        assert rc == 2 and "REFUSED --emit-run-anyway" in out, out
        assert _ra_paths()[0].read_bytes() == before


def test_ra1_emit_refuses_a_subtest_loss(rasetup):
    """(fix 2) every id still 'passed', but subtests turned into skips."""
    base, tree, wl, _ = rasetup
    entries = RA_STD + [_ra_entry("test_subs", RA_SUBS)]
    with _RA(entries, ""):
        run0 = _run(tree, base / "run-subs-base", "base")
    counts = _ra_counts_text(run0)
    with _RA(entries, counts):
        run = _run(tree, base / "run-subs-skip", "subskip")
        rc, rec, out = _diff(run, wl)
        assert (rc, rec["status"]) == (1, "REGRESSION"), out
        assert any("SUBTESTS" in x for x in rec["run_anyway"]["coverage_lost"])
        before = _ra_paths()[1].read_bytes()
        rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(_ra_paths()[0]))
        assert rc == 2 and "REFUSED" in out, out
        assert _ra_paths()[1].read_bytes() == before


def test_ra1_emit_refuses_drift_unless_accepted(rasetup):
    """(fix 2 / R5) drift is INCOMPLETE; the emit absorbs it only with the
    flag, recorded in the csv header."""
    base, tree, wl, counts = rasetup
    drift = counts.replace("gated_test.py,2,2,2,0,0,0,0,0,0,0",
                           "gated_test.py,2,2,2,0,0,0,0,0,0,1")
    assert drift != counts
    with _RA(RA_STD, drift):
        run = _run(tree, base / "run-drift", "base")
        rc, rec, out = _diff(run, wl)
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
        assert rec["run_anyway"]["baseline_drift"], out
        assert "BASELINE DRIFT" in rec["markdown"], out
        rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(_ra_paths()[0]))
        assert rc == 2 and "--accept-baseline-drift" in out, out
        rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(_ra_paths()[0]),
                             "--accept-baseline-drift")
        assert rc == 0, out
        assert "# BASELINE-DRIFT absorbed" in _ra_paths()[1].read_text()


def test_ra1_emit_refuses_an_uncommitted_whitelist(rasetup):
    """(fix 2) reference problems computed before the emit decision."""
    base, tree, wl, counts = rasetup
    with _RA(RA_STD, counts):
        run = _run(tree, base / "run-uncommitted", "base")
        _install(wl)
        dwl = _default_pair()[0]
        with open(dwl, "a") as f:
            f.write("# an uncommitted edit\n")
        try:
            before = _ra_paths()[0].read_bytes()
            rc, rec, out = _diff(run, wl, "--emit-run-anyway",
                                 str(_ra_paths()[0]), install=False)
            assert rc == 2 and "committed" in out, out
            assert _ra_paths()[0].read_bytes() == before
        finally:
            _install(wl)


def test_ra1_listed_file_outside_the_selection(rasetup):
    """(fix 2 / R7d) a listed file the run did not select: INCOMPLETE outside
    --smoke, and the emit refuses (no traceback)."""
    base, tree, wl, counts = rasetup
    other = f"{PIN}/tests/nosuch_test.py::G::test_x  # gate nosuch_test.py:3 " \
            f"@jtu.run_on_devices(\"cpu\") | synthetic"
    with _RA(RA_STD + [other], counts):
        run = _run(tree, base / "run-unselected", "base")
        rc, rec, out = _diff(run, wl)
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
        assert any("not in the run's selection" in x
                   for x in rec["incomplete"]), out
        rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(_ra_paths()[0]))
        assert rc == 2 and "REFUSED" in out and "Traceback" not in out, out


def test_ra1_emit_drops_no_metal_and_cpu_own(rasetup):
    """(R7c) the two probe drops of --emit-run-anyway."""
    base, tree, wl, counts = rasetup
    for mode, why in (("cpuonly", "passed without touching the metal device"),
                      ("cpumixed", "ran something on the CPU device of its "
                                   "own")):
        with _RA(RA_STD, counts):
            run = _run(tree, base / f"run-emit-{mode}", mode)
            rc, rec, out = _diff(run, wl, "--emit-run-anyway",
                                 str(_ra_paths()[0]))
            assert rc == 0, out
            assert f"REMOVED {DECO_ID}: {why}" in out, out
            assert "::G::test_deco" not in _ra_paths()[0].read_text()


def test_ra1_non_default_reference_outside_smoke(rasetup):
    """(fix 3) naming another list or table -- even a missing one -- never
    switches the pin's own off outside --smoke."""
    base, tree, wl, counts = rasetup
    run = base / "run-off"                       # made without the pass
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, wl)
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
        for flag in ("--run-anyway", "--helpers"):
            rc, rec, out = _diff(run, wl, flag, "/nonexistent/x.txt")
            assert (rc, rec["status"]) == (3, "INCOMPLETE"), (flag, out)
            assert any("not the pin's" in x for x in rec["incomplete"]), out


def test_ra1_fixed_in_the_second_pass_leaves_the_whitelist(rasetup):
    """(fix 4) a whitelisted listed id that passes is removed by
    --emit-whitelist, so its later failure is a REGRESSION again."""
    base, tree, wl, counts = rasetup
    known = _write_wl(base / "pinned-RAF-failures.txt", f"{PIN}/tests",
                      [(DECO_ID, KNOWN)], _baseline_rows(base / "run-on"))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(base / "run-on", known)
        assert rec["run_anyway"]["fixed"] == [DECO_ID], out
        rc, rec, out = _diff(base / "run-on", known, "--emit-whitelist",
                             str(_default_pair()[0]), install=False)
        assert rc == 0, out
        assert f"REMOVED {DECO_ID}: FIXED in the run-anyway pass" in out, out
        assert DECO_ID not in _default_pair()[0].read_text()
        _commit_all(_GROOT[0], "regenerated")
        run = _run(tree, base / "run-fixed-then-fail", "decofail")
        rc, rec, out = _diff(run, None, install=False)
        assert (rc, rec["status"]) == (1, "REGRESSION"), out


def test_ra1_accepted_regression_is_named_everywhere(rasetup):
    """(fix 6 / R4) a run-anyway failure carried on a sign-off."""
    base, tree, wl, counts = rasetup
    signoff = "ACCEPTED-REGRESSION: notes/x.md (Oleg, 2026-11-30)"
    run = _run_ra(rasetup, "run-acc", "decofail", counts)
    acc = _write_wl(base / "pinned-RAA-failures.txt", f"{PIN}/tests",
                    [(DECO_ID, signoff)], _baseline_rows(run))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, acc)
    assert (rc, rec["status"]) == (4, "REGRESSION-ACCEPTED"), out
    want = {"id": DECO_ID, "signoff": "notes/x.md (Oleg, 2026-11-30)"}
    assert rec["accepted_regressions"] == [want], out       # summary.py's
    assert rec["run_anyway"]["accepted_regressions"] == [want], out
    md = rec["markdown"]
    assert "1 failing test(s) are carried" in md, md
    assert "ACCEPTED REGRESSIONS: 1**" in md, md
    assert md.count(DECO_ID) >= 2, md
    assert "1 accepted regressions" in rec["headline"], rec["headline"]
    # the headline counts the run-anyway failures too
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, wl)
    assert "1 new failures" in rec["headline"], rec["headline"]


def _run_ra(rasetup, name, mode, counts, entries=None):
    base, tree, wl, _ = rasetup
    with _RA(RA_STD if entries is None else entries, counts):
        return _run(tree, base / name, mode)


def test_ra1_smoke_selecting_no_listed_file_reads_as_without(rasetup):
    """(fix 7) with the list committed, a smoke whose filter selects no
    listed file is exactly the run without a list."""
    base, tree, wl, counts = rasetup

    def smoke_run(out):
        env = _clean_env(FAKE_MODE="base")
        r = subprocess.run([sys.executable, str(_paths(_GROOT[0])[0]),
                            str(out), "--tests", str(tree), "--python",
                            sys.executable, "--filter", "beta_test.py"],
                           capture_output=True, text=True, env=env,
                           timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        meta = json.loads((out / "run.json").read_text())
        rec = {"identity": "feedface" * 8, "problems": [], "images": [],
               "metallib": None,
               "python": {"digest": "ab" * 32, "loader": "/fake/loader.py",
                          "files": {}}}
        meta.update(metaljax_plugin_path="/fake/x.dylib",
                    metaljax_plugin_sha256="0" * 64, plugin_identity=rec,
                    plugin_identity_end=rec)
        (out / "run.json").write_text(json.dumps(meta))
        return out
    off = smoke_run(base / "smoke-off")
    with _RA(RA_STD, counts):
        on = smoke_run(base / "smoke-on")
        assert json.loads((on / "run.json").read_text())["run_anyway"]
        assert (on / "run_anyway_summary.csv").read_text().startswith("file,")
        rc_on, rec_on, out_on = _diff(on, wl, "--smoke")
    rc_off, rec_off, out_off = _diff(off, wl, "--smoke")
    assert rec_on["status"] == rec_off["status"], (out_on, out_off)
    assert "run_anyway" not in rec_on, out_on
    norm = lambda m: re.sub(r"HEAD `[0-9a-f]+`", "HEAD", m.replace(
        str(on), "X").replace(str(off), "X"))
    assert norm(rec_on["markdown"]) == norm(rec_off["markdown"])


def test_ra1_stacked_decorators_lift_only_the_listed_one(rasetup):
    """(fix 8) a second, unlisted run_on_devices on the same def stays
    truthful: the test skips, COVERAGE LOST."""
    entries = RA_STD + [_ra_entry("test_stacked", RA_STACK)]
    rc, rec, out, run = _ra_case(rasetup, "run-stacked", entries=entries)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    g = json.loads((run / R.ra_gates_name("gated_test.py")).read_text())
    t = g["tests"][_id("G::test_stacked", "gated_test.py")]
    assert [x["devices"] for x in t["admitted"]] == [["cpu"]], t
    assert t["admitted"][0]["listed_devices"] == ["cpu"], t
    assert [x["devices"] for x in t["refused"]] == [["gpu"]], t
    assert any("test_stacked" in x and "['gpu']" in x
               for x in rec["run_anyway"]["coverage_lost"]), \
        rec["run_anyway"]["coverage_lost"]


@pytest.mark.parametrize("what", ["errors", "origins"])
def test_ra1_probe_failures_fail_closed(rasetup, what):
    """(fix 9) probe errors, or a CPU count its origins do not explain."""
    def mutate(run):
        p = run / R.ra_gates_name("gated_test.py")
        d = json.loads(p.read_text())
        t = d["tests"][DECO_ID]
        if what == "errors":
            t["probe_errors"] = ["origin: RuntimeError('x')"]
        else:
            t["compiles"]["cpu"] = 1          # no origin recorded for it
        p.write_text(json.dumps(d))
    rc, rec, out, run = _ra_case(rasetup, f"run-probe-{what}", mutate=mutate)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert DECO_ID in rec["run_anyway"]["probe_unverified"], out
    # and an origin the plugin could not compute counts as the test's own
    D = _load("jsd_probe", _paths(_GROOT[0])[1])
    for kind in ("compiles", "transfers"):
        assert D._ra_cpu_own({"origins": {kind: {"cpu": {"unknown": 1}}}})


@pytest.mark.parametrize("what", ["patch_error", "listed", "stray",
                                  "extra_id"])
def test_ra1_gates_record_integrity(rasetup, what):
    """(R6) the lever's own record must match the pass."""
    unl = _id("G::test_unlisted", "gated_test.py")

    def mutate(run):
        p = run / R.ra_gates_name("gated_test.py")
        d = json.loads(p.read_text())
        if what == "patch_error":
            d["patch_error"] = "ImportError('x')"
        elif what == "listed":
            d["listed"] = d["listed"][:1]
        elif what == "stray":
            d["tests"][unl] = {"admitted": [{"site": "x", "kind": "call",
                                             "devices": ["cpu"]}]}
        else:
            o = run / R.ra_outcomes_name("gated_test.py")
            rec = json.loads(o.read_text())
            rec["reports"].append({"cat": "passed", "id": unl,
                                   "when": "call", "sub": False})
            o.write_text(json.dumps(rec))
            lg = run / R.ra_log_name("gated_test.py")
            lines = lg.read_text().splitlines()
            k = max(n for n, l in enumerate(lines)
                    if R.FINAL_RE.match(l.strip()))
            lines[k] = lines[k].replace("2 passed", "3 passed")
            lg.write_text("\n".join(lines) + "\n")
            sm = run / "run_anyway_summary.csv"
            sm.write_text(sm.read_text().replace("gated_test.py,2,",
                                                 "gated_test.py,3,"))
        p.write_text(json.dumps(d))
    rc, rec, out, run = _ra_case(rasetup, f"run-integrity-{what}",
                                 mutate=mutate)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    want = {"patch_error": "could not install its lever",
            "listed": "another id list", "stray": "admitted a gate for",
            "extra_id": "ran 1 unlisted test"}[what]
    assert any(want in x for x in rec["incomplete"]), out


def test_ra1_xfailed_listed_test_is_executed(rasetup):
    """(M25) an expected failure in the second pass is not a new failure."""
    entries = RA_STD + [_ra_entry("test_xfail", RA_XFAIL)]
    rc, rec, out, run, _ = _ra_self(rasetup, "run-xfail", entries)
    assert (rc, rec["status"]) == (0, "PASS"), out
    assert rec["run_anyway"]["test_totals"]["xfailed"] == 1, out


def test_ra1_baseline_without_a_row_for_a_listed_file(rasetup):
    """(item 20) a listed file with no row reads INCOMPLETE, not smoke."""
    base, tree, wl, counts = rasetup
    header = counts.splitlines()[0] + "\n"
    rc, rec, out, run = _ra_case(rasetup, "run-norow", counts=header)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert any("gated_test.py: no baseline row" in x
               for x in rec["incomplete"]), out


def test_ra1_runner_override_and_comment_only_list(rasetup, tmp_path):
    """(R7a, R7e) --run-anyway LIST is the list the runner records; a list
    of comments only records nothing."""
    base, tree, wl, counts = rasetup
    other = tmp_path / "other-run-anyway.txt"
    other.write_text("# other\n" + "".join(e + "\n" for e in RA_STD[:1]))
    env = _clean_env(FAKE_MODE="base")
    runner = _paths(_GROOT[0])[0]
    out = tmp_path / "run-override"
    r = subprocess.run([sys.executable, str(runner), str(out), "--tests",
                        str(tree), "--python", sys.executable, "--run-anyway",
                        str(other)], capture_output=True, text=True, env=env,
                       timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    m = json.loads((out / "run.json").read_text())
    assert m["run_anyway"]["list"] == str(other.resolve())
    assert m["run_anyway"]["sha256"] == R.sha256(other)
    assert m["run_anyway"]["n_ids"] == 1
    with _RA(["# nothing listed"]):
        out2 = _run(tree, tmp_path / "run-comments", "base")
    assert "run_anyway" not in json.loads((out2 / "run.json").read_text())
    assert not (out2 / "run_anyway_summary.csv").exists()


HELPGATED = '''
import unittest
from jax._src import mj_synthetic_helper as h
import jax._src.test_util as jtu
jtu._get_device_tags = lambda: {"metal"}

class H(unittest.TestCase):
    @jtu.run_on_devices("cpu")
    def test_h(self):
        from jax._src import compiler
        class B:
            platform = "metal"
        try:
            compiler.compile_or_get_cached(B(), None, None, None, None, None)
        except Exception:
            pass
        self.assertEqual(h.VALUE, 41)
'''


def test_ra1_helpers_reach_the_second_pass(rasetup, tmp_path):
    """(R7b) a file in both tables gets its helpers in the second pass too."""
    tree = _make_tree(tmp_path, PIN, {"helpgated_test.py": HELPGATED})
    srcdir = tree.parent / "jax" / "_src"
    srcdir.mkdir(parents=True)
    (srcdir / "mj_synthetic_helper.py").write_text(HELPER_SRC)
    table = ("helpgated_test.py\tjax._src.mj_synthetic_helper\tsynthetic\n")
    hid = _id("H::test_h", "helpgated_test.py")
    line = next(n for n, l in enumerate(HELPGATED.split("\n"), 1)
                if "run_on_devices" in l)
    entry = (f"{hid}  # gate helpgated_test.py:{line} "
             f"@jtu.run_on_devices(\"cpu\") | synthetic")
    with _RA([entry], helpers=table):
        run = _run(tree, tmp_path / "run", "base")
    o = R.load_outcomes(run / R.ra_outcomes_name("helpgated_test.py"))
    assert o["tests"] == {hid: "passed"}, o
    h = json.loads((run / "helpgated_test.run-anyway.helpers.json")
                   .read_text())
    assert h["modules"]["jax._src.mj_synthetic_helper"]["imported"]


def test_ra1_installed_has_unknown_never_injects(tmp_path, monkeypatch):
    """(fix 11) a failed probe is 'unknown': not injected, recorded."""
    monkeypatch.setattr(R, "PY", tmp_path / "no-such-python")
    assert R.installed_has(["jax._src.x"]) == {"jax._src.x": None}
    tree = _make_tree(tmp_path, PIN, {"a_test.py": BETA})
    (tree.parent / "jax" / "_src").mkdir(parents=True)
    (tree.parent / "jax" / "_src" / "x.py").write_text("V = 1\n")
    rec = R.resolve_helpers({"files": {"a_test.py": ["jax._src.x"]},
                             "reasons": {}, "malformed": []},
                            tree, [Path("a_test.py")])
    assert rec["a_test.py"]["jax._src.x"]["injected"] is False
    assert "unknown" in rec["a_test.py"]["jax._src.x"]["why"]
    # the finder defers to an installed module even when it is mapped
    monkeypatch.setenv("MJ_HELPER_MODULES",
                       json.dumps({"json.decoder": str(tree / "x.py")}))
    H = _load("mj_helpers_t", ROOT / "scripts" / "pytest_plugin" /
              "mj_helpers.py")
    try:
        assert H._HelperFinder().find_spec("json.decoder") is None
        assert "json.decoder" in H._DEFERRED
    finally:
        sys.meta_path[:] = [f for f in sys.meta_path
                            if type(f).__name__ != "_HelperFinder"]


# ---- run-anyway, review round 2 (2026-11-30) ------------------------------

@pytest.mark.parametrize("what", ["list-deleted", "list-comments",
                                  "baseline-deleted", "helpers-deleted"])
@pytest.mark.parametrize("which", ["run-off", "run-on"])
def test_ra2_pin_files_always_pinned_by_content(rasetup, what, which):
    """(J2) deleting or emptying a committed pin file (uncommitted) never
    switches the second pass off silently: INCOMPLETE, on a run that made
    no second pass and on one that did."""
    base, tree, wl, counts = rasetup
    table = "beta_test.py\tjax._src.test_util\tsynthetic\n"
    lst, cnt, hlp = _ra_paths()
    with _RA(RA_STD, counts, helpers=table if what == "helpers-deleted"
             else None):
        _install(wl)
        run = _run(tree, base / f"run-j2-{what}-{which}",
                   "base") if which == "run-on" else base / "run-off"
        if what == "list-deleted":
            lst.unlink()
        elif what == "list-comments":
            lst.write_text("# nothing listed any more\n")
        elif what == "baseline-deleted":
            cnt.unlink()
        else:
            hlp.unlink()
        rc, rec, out = _diff(run, wl, install=False)
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
        name = {"list-deleted": "run_anyway", "list-comments": "run_anyway",
                "baseline-deleted": "run_anyway_baseline",
                "helpers-deleted": "helpers"}[what]
        assert rec["references"][name]["problem"], rec["references"]


def test_ra2_summary_requires_the_run_anyway_references(tmp_path, groot,
                                                         rasetup):
    """(J2) once HEAD holds the list, a jax record without its pinned
    references is not a consistent gate."""
    base, tree, wl, counts = rasetup
    with _RA(RA_STD, counts):
        gd = _gate_dir(tmp_path, "a" * 64)
        js = json.loads((gd / "jax_suite.json").read_text())
        head = _git(groot, "rev-parse", "HEAD").strip()   # judged here
        for r in js["references"].values():
            r["head"] = head
        (gd / "jax_suite.json").write_text(json.dumps(js))
        r = _summary(gd)
        assert r.returncode == 3 and "run_anyway" in r.stdout, r.stdout


def test_ra2_error_entry_of_a_listed_id_is_fixed_and_removed(rasetup):
    """(J1, J6) an 'ERROR <listed id>' whose test now runs clean is FIXED,
    counted in the headline, and removed by --emit-whitelist."""
    base, tree, wl, counts = rasetup
    run = base / "run-on"
    known = _write_wl(base / "pinned-RAJ1-failures.txt", f"{PIN}/tests",
                      [(f"ERROR {DECO_ID}", KNOWN)], _baseline_rows(run))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, known)
        assert (rc, rec["status"]) == (0, "PASS"), out
        assert rec["run_anyway"]["fixed"] == [f"ERROR {DECO_ID}"], out
        assert rec["run_anyway_fixed"] == [f"ERROR {DECO_ID}"], out
        assert "1 fixed (run-anyway pass included)" in rec["headline"]
        rc, rec, out = _diff(run, known, "--emit-whitelist",
                             str(_default_pair()[0]), install=False)
        assert rc == 0, out
        assert f"REMOVED ERROR {DECO_ID}: FIXED in the run-anyway pass" in out
        assert DECO_ID not in _default_pair()[0].read_text()


def test_ra2_whitelisted_failure_that_now_xfails_is_not_ignored(rasetup):
    """(J1) like judge()'s skipped_now: coverage lost, not FIXED."""
    base, tree, wl, _ = rasetup
    xid = _id("G::test_xfail", "gated_test.py")
    entries = RA_STD + [_ra_entry("test_xfail", RA_XFAIL)]
    with _RA(entries, ""):
        run = _run(tree, base / "run-j1-xfail", "base")
    counts = _ra_counts_text(run)
    known = _write_wl(base / "pinned-RAX-failures.txt", f"{PIN}/tests",
                      [(xid, KNOWN)], _baseline_rows(run))
    with _RA(entries, counts):
        rc, rec, out = _diff(run, known)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    assert any("test_xfail" in x and "not verified fixed" in x
               for x in rec["run_anyway"]["coverage_lost"]), out
    assert xid not in rec["run_anyway"]["fixed"], out


def test_ra2_fixed_only_after_the_probe_checks(rasetup):
    """(J3) a whitelisted listed id that passes without touching Metal is
    not FIXED, and --emit-whitelist keeps its entry."""
    base, tree, wl, counts = rasetup
    run = _run_ra(rasetup, "run-j3-cpuonly", "cpuonly", counts)
    known = _write_wl(base / "pinned-RAJ3-failures.txt", f"{PIN}/tests",
                      [(DECO_ID, KNOWN)], _baseline_rows(run))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, known)
        assert rec["run_anyway"]["fixed"] == [], out
        assert rec["run_anyway"]["no_metal"] == [DECO_ID], out
        rc, rec, out = _diff(run, known, "--emit-whitelist",
                             str(_default_pair()[0]), install=False)
        assert DECO_ID in _default_pair()[0].read_text(), out


def test_ra2_emit_refuses_a_helper_incomplete(rasetup):
    """(J4) the step's helper judgment blocks --emit-run-anyway too."""
    base, tree, wl, counts = rasetup
    run = _run_ra(rasetup, "run-j4", "base", counts)        # no helpers
    table = "beta_test.py\tjax._src.mj_none\tsynthetic\n"
    with _RA(RA_STD, counts, helpers=table):
        rc, rec, out = _diff(run, wl)
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
        before = _ra_paths()[0].read_bytes()
        rc, rec, out = _diff(run, wl, "--emit-run-anyway",
                             str(_ra_paths()[0]), install=False)
        assert rc == 2 and "REFUSED --emit-run-anyway" in out, out
        assert _ra_paths()[0].read_bytes() == before


@pytest.mark.parametrize("field", ["probe", "patched"])
def test_ra2_gates_record_without_probe_or_lever(rasetup, field):
    """(J5) a record without the probe (or the lever) cannot vouch."""
    def mutate(run):
        p = run / R.ra_gates_name("gated_test.py")
        d = json.loads(p.read_text())
        d[field] = False
        for t in d["tests"].values():
            t["compiles"], t["transfers"] = {"cpu": 5}, {}
        p.write_text(json.dumps(d))
    rc, rec, out, run = _ra_case(rasetup, f"run-j5-{field}", mutate=mutate)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert any(f"{field}=False" in x for x in rec["incomplete"]), out


def test_ra2_first_baseline_of_a_committed_list(rasetup):
    """(T1) pin-move step 3: a committed list without its csv reads
    INCOMPLETE, and --emit-run-anyway writes the csv (rc 0)."""
    base, tree, wl, _ = rasetup
    lst, cnt, _h = _ra_paths()
    with _RA(RA_STD):
        assert not cnt.exists()
        run = _run(tree, base / "run-t1", "base")
        rc, rec, out = _diff(run, wl)
        assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
        rc, rec, out = _diff(run, wl, "--emit-run-anyway", str(lst),
                             install=False)
        assert rc == 0, out
        assert cnt.read_text().count("gated_test.py,") == 1, cnt.read_text()
        _commit_all(_GROOT[0], "first baseline")
        # the emit rewrote the list (its provenance line): the next gate run
        # judges against the committed pair of list + csv
        run2 = _run(tree, base / "run-t1-after", "base")
        rc, rec, out = _diff(run2, wl, install=False)
        assert (rc, rec["status"]) == (0, "PASS"), out
    # an uncommitted list is still refused
    with _RA(RA_STD):
        lst.write_text(lst.read_text() + "# an edit\n")
        rc, rec, out = _diff(base / "run-t1", wl, "--emit-run-anyway",
                             str(lst), install=False)
        assert rc == 2, out


@pytest.mark.parametrize("test,line", [("test_dup", "RA_DUP"),
                                       ("test_alias", "RA_ALIAS")])
def test_ra2_second_gate_with_the_same_list_stays_truthful(rasetup, test,
                                                          line):
    """(T5, L1-a) two run_on_devices("cpu") on one def, one listed: the
    same-line guard (test_dup: nothing admitted) and the once-per-site rule
    (test_alias: the alias is invisible to the line parser) keep it
    skipped, with a refusal recorded."""
    entries = RA_STD + [_ra_entry(test, globals()[line])]
    rc, rec, out, run = _ra_case(rasetup, f"run-t5-{test}", entries=entries)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    g = json.loads((run / R.ra_gates_name("gated_test.py")).read_text())
    t = g["tests"][_id(f"G::{test}", "gated_test.py")]
    assert t["refused"], t
    if test == "test_dup":
        assert t["admitted"] == [], t
    else:
        assert len(t["admitted"]) == 1, t
        assert t["refused"][0]["why"].startswith(
            "listed site already admitted"), t
    o = R.load_outcomes(run / R.ra_outcomes_name("gated_test.py"))
    assert o["tests"][_id(f"G::{test}", "gated_test.py")] == "skipped"


@pytest.mark.parametrize("how", ["concurrent", "unmarked"])
def test_ra2_double_admission_in_a_record_is_incomplete(rasetup, how):
    """(L1-a, L3-2) the judge reads a decorator admission made while
    another of the same site was active -- marked concurrent, or, from a
    record without the marker, the site admitted twice -- as INCOMPLETE."""
    def mutate(run):
        p = run / R.ra_gates_name("gated_test.py")
        d = json.loads(p.read_text())
        t = d["tests"][DECO_ID]
        a = dict(t["admitted"][0])
        if how == "concurrent":
            a["concurrent"] = True
            t["admitted"] = t["admitted"] + [a]
        else:
            a.pop("concurrent", None)
            t["admitted"] = [a, dict(a)]
        p.write_text(json.dumps(d))
    rc, rec, out, run = _ra_case(rasetup, f"run-l1a-{how}", mutate=mutate)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert any("more than once" in x for x in rec["incomplete"]), out


def test_ra2_unknown_platform_is_unverified(rasetup):
    """(L2-a) work on a platform the probe could not read."""
    D = _load("jsd_l2a", _paths(_GROOT[0])[1])
    g = {"compiles": {"metal": 1}, "transfers": {"?": 1},
         "origins": {"transfers": {"?": {"jax": 1}}}}
    assert D._ra_probe_unverified(g)
    assert D._ra_probe_unverified({"compiles": {"metal": 1}}) is None


def test_ra2_helper_finder_defers_a_top_level_module(tmp_path, monkeypatch):
    """(L4-a) a top-level name the environment provides is not shadowed."""
    (tmp_path / "x.py").write_text("V = 1\n")
    monkeypatch.setenv("MJ_HELPER_MODULES",
                       json.dumps({"json": str(tmp_path / "x.py")}))
    H = _load("mj_helpers_l4a", ROOT / "scripts" / "pytest_plugin" /
              "mj_helpers.py")
    try:
        assert H._HelperFinder().find_spec("json") is None
        assert "json" in H._DEFERRED
    finally:
        sys.meta_path[:] = [f for f in sys.meta_path
                            if type(f).__name__ != "_HelperFinder"]


def test_ra2_pin_move_sequence_of_item_5a(tmp_path, rasetup):
    """(T1) notes/jax-0.12-pin.md item 5a, walked end to end in a scratch
    gate root whose pin is a fake second one: (1) hand-written list
    committed; (2) gate run; the pair bootstrapped and committed; the step
    then reads INCOMPLETE for the missing run-anyway baseline only; (3)
    --emit-run-anyway writes the baseline; (4) committed, the next gate run
    PASSes."""
    pin2 = "jax-v0.12.0.2"
    root = _make_gateroot(tmp_path / "g2")
    rn = root / "scripts" / "run_jax_tests.py"
    rn.write_text(rn.read_text().replace(f'PIN_DIR = "{PIN}"',
                                         f'PIN_DIR = "{pin2}"'))
    _commit_all(root, "a fake second pin")
    tree = _make_tree(tmp_path, pin2, {"gated_test.py": GATED,
                                       "beta_test.py": BETA,
                                       "fail_test.py": "def test_f():\n"
                                       "    assert False, 'a normal-pass "
                                       "failure of the new tree'\n"})
    data = root / "notes" / "data"
    lst = data / "pinned-0.12.0.2-run-anyway.txt"
    lst.write_text("# hand re-keyed list (step 1)\n" + "".join(
        e.replace(f"{PIN}/tests", f"{pin2}/tests") + "\n" for e in RA_STD))
    _commit_all(root, "step 1: the hand-written list")

    def gate_run(name):
        out = _run(tree, tmp_path / name, "base", root=root)
        m = json.loads((out / "run.json").read_text())
        m["versions"] = ["0.12.0.2", "0.12.0.2"] + (m.get("versions") or
                                                     [])[2:]
        (out / "run.json").write_text(json.dumps(m))
        return out

    def diff(run, *extra):
        js = run.parent / (run.name + f"-{len(extra)}.json")
        js.unlink(missing_ok=True)
        r = subprocess.run([sys.executable, str(root / "scripts" / "release"
                                                / "jax_suite_diff.py"),
                            str(run), "--json", str(js), *extra],
                           capture_output=True, text=True, env=_clean_env(),
                           timeout=600)
        rec = json.loads(js.read_text()) if js.exists() else {}
        return r.returncode, rec, r.stdout + r.stderr

    run = gate_run("pm-run1")                                  # step 2
    old = tmp_path / "pinned-0.12.0.1-failures.txt"
    old.write_text("# the previous pin's (empty) whitelist\n")
    wl2 = data / "pinned-0.12.0.2-failures.txt"
    rc, rec, out = diff(run, "--emit-whitelist", str(wl2), "--bootstrap",
                        "--previous", str(old))
    assert rc == 0, out
    _commit_all(root, "the bootstrapped pair")
    # the bootstrap wrote the new tree's failure UNCLASSIFIED: REGRESSION,
    # and step 3 is refused until every entry is classed (item 5)
    rc, rec, out = diff(run)
    assert (rc, rec["status"]) == (1, "REGRESSION"), out
    rc, rec, out = diff(run, "--emit-run-anyway", str(lst))
    assert rc == 2 and "REFUSED" in out, out
    wl2.write_text(re.sub(r"# UNCLASSIFIED[^\n]*", f"# {KNOWN}",
                          wl2.read_text()))
    _commit_all(root, "the pair, every entry classed and reviewed")
    rc, rec, out = diff(run)
    assert (rc, rec["status"]) == (3, "INCOMPLETE"), out
    assert rec["incomplete"] and all(
        "run-anyway baseline" in x for x in rec["incomplete"]), \
        rec["incomplete"]
    rc, rec, out = diff(run, "--emit-run-anyway", str(lst))    # step 3
    assert rc == 0, out
    assert (data / "pinned-0.12.0.2-run-anyway-counts.csv").exists()
    _commit_all(root, "step 4: list + baseline, reviewed")     # step 4
    rc, rec, out = diff(gate_run("pm-run2"))
    assert (rc, rec["status"]) == (0, "PASS"), out


# ---- run-anyway, review round 3 (2026-11-30) ------------------------------

def _ra_self_pass(rasetup, name, entries, mode="base"):
    rc, rec, out, run, _ = _ra_self(rasetup, name, entries, mode)
    return rc, rec, out, run


def test_ra3_in_body_gate_evaluated_twice_passes(rasetup):
    """(L3-1) an in-body gate admitted each time its line runs is healthy."""
    e = _ra_entry("test_body_twice", RA_TWICE_BODY,
                  text='test_device_matches(["cpu", "gpu"])')
    rc, rec, out, run = _ra_self_pass(rasetup, "run-l31", RA_STD + [e])
    assert (rc, rec["status"]) == (0, "PASS"), out
    g = json.loads((run / R.ra_gates_name("gated_test.py")).read_text())
    t = g["tests"][_id("G::test_body_twice", "gated_test.py")]
    assert [x["kind"] for x in t["admitted"]] == ["call", "call"], t


def test_ra3_sequential_reevaluation_is_admitted(rasetup):
    """(L3-2) a wrapper that calls the test function twice evaluates the
    listed gate twice in sequence: both admitted, the test passes; the
    nested alias case stays refused (test_ra2_second_gate_...)."""
    e = _ra_entry("test_twocalls", RA_TWOCALLS)
    rc, rec, out, run = _ra_self_pass(rasetup, "run-l32", RA_STD + [e])
    assert (rc, rec["status"]) == (0, "PASS"), out
    g = json.loads((run / R.ra_gates_name("gated_test.py")).read_text())
    t = g["tests"][_id("G::test_twocalls", "gated_test.py")]
    assert len(t["admitted"]) == 2 and not t["refused"], t
    assert all(x["concurrent"] is False for x in t["admitted"]), t


def test_ra3_memory_space_put_is_not_unknown_work(rasetup):
    """(L3-3) a device_put to a jax.memory.Space is not counted as '?'."""
    e = _ra_entry("test_memspace", RA_MEMSPACE)
    rc, rec, out, run = _ra_self_pass(rasetup, "run-l33", RA_STD + [e])
    assert (rc, rec["status"]) == (0, "PASS"), out
    g = json.loads((run / R.ra_gates_name("gated_test.py")).read_text())
    t = g["tests"][_id("G::test_memspace", "gated_test.py")]
    assert "?" not in t["transfers"], t
    # and an unknown platform's INCOMPLETE says what to do
    D = _load("jsd_l33", _paths(_GROOT[0])[1])
    why = D._ra_probe_unverified({"transfers": {"?": 1},
                                  "origins": {"transfers": {"?": {"jax": 1}}}})
    assert "first_stack" in why and "drop the id" in why, why


def test_ra3_two_listed_ids_on_one_decorator_site(rasetup):
    """(L3-4a) the active-admission rule is per test: two parameterized ids
    sharing one decorator site are both admitted and pass."""
    ids = [f"{PIN}/tests/gated_test.py::P::test_param{k}" for k in (0, 1)]
    entries = RA_STD + [f"{i}  # gate gated_test.py:{RA_PARAM} "
                        f"@jtu.run_on_devices(\"cpu\") | synthetic"
                        for i in ids]
    rc, rec, out, run = _ra_self_pass(rasetup, "run-l34a", entries)
    assert (rc, rec["status"]) == (0, "PASS"), out
    o = R.load_outcomes(run / R.ra_outcomes_name("gated_test.py"))
    assert all(o["tests"][i] == "passed" for i in ids), o["tests"]


def test_ra3_error_entry_still_erroring_is_kept(rasetup):
    """(L3-4b) a whitelisted 'ERROR <listed id>' whose call passes and whose
    teardown still errors is not FIXED, and --emit-whitelist keeps it."""
    base, tree, wl, counts = rasetup
    run = _run_ra(rasetup, "run-l34b", "tderr", counts)
    known = _write_wl(base / "pinned-RAL34-failures.txt", f"{PIN}/tests",
                      [(f"ERROR {DECO_ID}", KNOWN)], _baseline_rows(run))
    with _RA(RA_STD, counts):
        rc, rec, out = _diff(run, known)
        assert (rc, rec["status"]) == (0, "PASS"), out
        assert rec["run_anyway_fixed"] == [], out
        rc, rec, out = _diff(run, known, "--emit-whitelist",
                             str(_default_pair()[0]), install=False)
        assert rc == 0 and "REMOVED" not in out, out
        assert f"ERROR {DECO_ID}" in _default_pair()[0].read_text()


def test_ra3_summary_keys_on_the_judged_head(tmp_path, groot, rasetup):
    """(G1) the run-anyway references are required of a record only when
    the HEAD it was judged at held the list."""
    base, tree, wl, counts = rasetup
    before = _git(groot, "rev-parse", "HEAD").strip()
    with _RA(RA_STD, counts):
        after = _git(groot, "rev-parse", "HEAD").strip()
        for head, want in ((before, 0), (after, 3)):
            gd = _gate_dir(tmp_path / head[:8], "a" * 64)
            js = json.loads((gd / "jax_suite.json").read_text())
            for r in js["references"].values():
                r["head"] = head
            (gd / "jax_suite.json").write_text(json.dumps(js))
            r = _summary(gd)
            assert r.returncode == want, (head, r.stdout)
