"""Self-test of the release-gate tooling (no GPU, no jax test is run).

    .venv/bin/python -m pytest scripts/release/gatetools_test.py -q

Drives scripts/run_jax_tests.py over synthetic pinned trees (plain pytest /
unittest files whose behaviour an environment variable switches; the trees
are named like the pin, jax-v0.12.0.1/tests, with a jax/version.py) and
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

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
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


R = _load("run_jax_tests", ROOT / "scripts" / "run_jax_tests.py")
PI = _load("plugin_identity", ROOT / "scripts" / "release" /
           "plugin_identity.py")
PIN = R.PIN_DIR                                  # "jax-v0.12.0.1"
PIN_VERSION = PIN.removeprefix("jax-v")
KNOWN = "harness [synthetic]: a fixture failure"

# ---- the gate root: a copy of this tree's scripts, so that the pin's own
# notes/data/pinned-<pin>-* files can be installed per case
def _git(root, *args):
    r = subprocess.run(["git", "-C", str(root), "-c", "user.name=gatetools",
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
                   accepted=["jax-v0.12.0.1/tests/x_test.py::T::t"])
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


TEXMO_REFS = {"anchor": ROOT / "notes/data/topconfs16k-metal-2026-08-22.jsonl",
              "prev": ROOT / "notes/data/texmo-topconfs-2026-09-27.jsonl",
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


# ---- fix round 4: the model report ----------------------------------------

LEDGER = """| # | benchmark | 0.11.9 | HEAD |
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
    env = _clean_env(PATH=f"{fakebin}:{os.environ['PATH']}")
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
        l + (" 0.12.0 gate |" if i == 0 else " ---: |" if i == 1 else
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
                          ledger_text=LEDGER.replace("0.11.9", "0.11.8"))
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
                           "jax<0.12.1,>=0.12.0", "jaxlib<0.12.1,>=0.12.0",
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
    (root / "plugin-native").mkdir()
    (root / "plugin-native" / "texmo_gate.py").write_text(TEXMO_STUB_DRIVER)
    (root / "scripts" / "bench_texmo_pjrt.py").write_text(TEXMO_STUB_BENCH)
    (root / "scripts" / "texmo_topconfs_compare.py").write_text(TEXMO_STUB_CMP)
    (root / "benchmarks").mkdir()
    (root / "benchmarks" / "texmo-suite.csv").write_text(
        "name,spec,precision,batch,length,mode\nc000,s,fp32,1,1,scan\n")
    (root / "top_confs.jsonl").write_text('{"spec": "s"}\n')
    for ref in ("notes/data/topconfs16k-metal-2026-08-22.jsonl",
                "notes/data/texmo-topconfs-2026-09-27.jsonl"):
        (root / ref).write_text('{"SENTINEL": "tracked reference"}\n')
    _commit_all(root, "texmo root")
    prev = root / "notes/data/texmo-topconfs-2026-09-27.jsonl"
    sh = root / "scripts" / "release" / "texmo_gate.sh"

    def run(gate_date, gd):
        return subprocess.run(
            ["bash", str(sh)], capture_output=True, text=True, timeout=900,
            env=_clean_env(RELEASE_GATE_DIR=str(gd), GATE_DATE=gate_date,
                           METALJAX_PLUGIN_PATH=str(BUNDLE),
                           METALJAX_GATE_LOCK="0"))
    r = run("2026-09-27", tmp_path / "g1")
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
