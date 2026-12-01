"""Run the pinned upstream jax test suite against metaljax, one process per file.

    .venv/bin/python scripts/run_jax_tests.py <outdir> [--jobs N] [--filter FILE|SUBSTR]...
                                             [--tests DIR] [--collect-only]
                                             [--python PY]
                                             [--run-anyway LIST] [--helpers TABLE]

The suite is the PINNED release's test tree, `jax-v0.12.1/tests` (a
read-only checkout of the jax-v0.12.1 tag next to this repo's root; the
pin and how to move it: notes/jax-0.12-pin.md).  --tests points at another
tree (an older pin, a scout checkout); the node ids it produces are prefixed
by that tree's checkout directory name, e.g. "jax-v0.12.1/tests/...".

Each file runs in its own process with JAX_PLATFORMS=metal,cpu (metal the
default device, CPU available for comparisons), sequentially by default:
--jobs 1 is load-bearing for a release gate -- parallel runs UNDER-report
failures (CLAUDE.md roadmap item 20: fft_test showed 3 failures at 4 jobs vs
5 sequentially).

Outputs under <outdir>:
  run.json         what ran: tests tree, selection, interpreter, jax/jaxlib,
                   METALJAX_PLUGIN_PATH, its sha256 and the identity of the
                   whole measured binary -- plugin + the MLX runtime and
                   metallib it loads, dlopen-probed, + the metaljax Python
                   files (loader) the interpreter resolves -- at the start
                   and the end of the run (scripts/release/
                   plugin_identity.py; rule 1), and every METALJAX_* /
                   MJDBG_* / MLX_* / JAX_* / XLA_* variable of the
                   environment ("env")
  selection.txt    the selected files, relative to the tests tree
  <file>.log       pytest's own output per file ("pallas/ops_test.py" ->
                   "pallas__ops_test.log"; top-level files keep "<stem>.log")
  <file>.outcomes.json  every report pytest's final line counts, with its
                   exact node id (observer plugin scripts/pytest_plugin/
                   mj_outcomes.py, loaded with -p): the PASSED ids, the ids
                   that ran, exact FAILED/ERROR ids, and the per-TEST
                   verdict (a test with a failed subtest is FAILED)
  summary.csv      per-file counts PARSED FROM PYTEST'S OWN FINAL LINE, plus
                   rc, seconds and `complete` (1 = the final line was found)
  failures.txt     every FAILED test id: a "FAILED <id>" line, or a parent
                   test with any failed subtest ("SUBFAILED ... <id>"; the
                   ids come from the outcomes record, keyed by the parent)
  errors.txt       every ERROR node id (setup/teardown/collection errors)
  (run-anyway pass, only when the pin's list names ids -- see below)
  <file>.run-anyway.log / .run-anyway.outcomes.json  the second pass's own
                   pytest output and mj_outcomes record
  <file>.run-anyway.gates.json  mj_run_anyway's record: the ids it selected,
                   the gates it admitted / refused, the test's other device
                   questions, and per platform what each test compiled and
                   transferred
  <file>.run-anyway.spec.json   the ids + gates handed to that pass
  run_anyway_summary.csv / run_anyway_failures.txt  the pass's per-file
                   counts and FAILED ids (never folded into summary.csv)
  <file>.helpers.json  for a file of the helper table (below): which helper
                   modules its pytest process imported, from where

Selection.  --filter X (repeatable) keeps a file whose relative path IS X
when X names a selected file exactly ("lax_test.py" selects lax_test.py and
not random_lax_test.py; fixed 2026-11-30), else every file whose path
contains X ("aot_test", the gate's smoke filter).

RUN-ANYWAY (2026-11-30, Oleg: "Let's introduce a list of tests that are
skipped by the upstream, but that we still want to run").  Upstream gates
some tests with device ALLOW-lists (`@jtu.run_on_devices("cpu")`, `if not
jtu.test_device_matches(["cpu", "gpu", "tpu"]): self.skipTest(...)`) that an
out-of-tree backend can never be on, though the test is meaningful on Metal.
notes/data/pinned-<pin>-run-anyway.txt (--run-anyway overrides it, for
smoke runs and the self-test) lists such ids, one per line, each annotated
with the gate it bypasses ("# gate <file>:<line>[,<file>:<line>] <gate
text> | <reason>").  After the normal pass -- which is untouched: same
processes, same files, same counts -- each file with listed ids gets a
SECOND pytest process with the plugin scripts/pytest_plugin/mj_run_anyway.py,
which selects exactly the listed ids and admits exactly their listed gates
(its header: the lever, and why in-test device checks keep answering
truthfully).  Its totals are printed on their own RUN-ANYWAY line;
jax_suite_diff.py judges it against the list's own baseline
(pinned-<pin>-run-anyway-counts.csv).  An absent or empty list: no second
pass, nothing recorded, the run is what it was before.

HELPERS (2026-11-30).  A test file that imports a helper module present in
the pinned SOURCE tree but not in the installed jax wheel (jax._src.
hypothesis_test_util: state_test.py, hypothesis_test_util_test.py) cannot
collect.  notes/data/pinned-<pin>-test-helpers.tsv (--helpers overrides it)
names, per file, the modules to make importable for that file's pytest
processes (plugin scripts/pytest_plugin/mj_helpers.py: a finder for exactly
those module names, from <checkout>/<module path>.py; the rest of the source
tree's jax never shadows the installed one).  A module the installed jax
already has is not injected.  This DOES change the normal pass of those
files (collection errors become tests), so the table is per pin, absent
unless the pin's references were made with it, and run.json records what
was injected ("helpers"); jax_suite_diff.py requires the run's record to be
the committed table's.

Accounting (fixed 2026-11-21).  The counts are pytest's: the runner parses
the final summary line ("1 failed, 2 passed, 33 skipped, 33 errors in
0.36s") of each file and nothing else.  The previous parser only looked at
lines containing " passed" / " failed" / " error", so a file whose tests
were all skipped ("24 skipped in 0.2s") contributed 0 skips -- 712 skips
missing from the 2026-11-11 census.  pytest runs with -rfE so that ERROR
node ids are listed next to FAILED ones (with -rf alone the 33 teardown
errors of compilation_cache_test were counted but never named).  A file
whose final line is missing (timeout, crash, truncated log) is marked
complete=0; the release gate treats it as INCOMPLETE, never as a pass.
Node ids contain spaces; the short-summary parser keeps them whole (fix
round 2, see SHORT_RE), and jax_suite_diff.py requires its ids and counts
to equal the outcomes plugin's.  Subtests (fix round 3; what pytest 9.1.1
reports is measured in scripts/pytest_plugin/mj_outcomes.py): pytest's
counts are REPORT counts -- a unittest `self.subTest` failure is a
SUBFAILED report counted under "failed" while its parent's own report is
counted under "passed", with no FAILED line for the parent.  The gate's
verdicts and its per-file baseline are TEST-level (mj_outcomes.test_level):
such a parent is one FAILED test, keyed by its parent id; the report counts
are kept only to reconcile with pytest's final line, which they do exactly
(fix round 4: "N subtests passed" included).  Skipped subtests leave their
parent "passed", so the baseline also carries the file's executed and
skipped SUBTEST counts (sub_executed / sub_skipped).

Which directories run.  Upstream's own pytest CI runs `pytest tests examples`
recursively (jax-v0.12.0.1/ci/run_pytest_cpu.sh:62, run_pytest_cuda.sh:113),
so subdirectories are part of the ordinary suite there.  Each subdirectory
of the pinned tree that holds collectable files (pytest's default
`*_test.py` / `test_*.py`) is decided here.  Evidence, measured 2026-11-21 on
main's binary (frozen-j012-merge15-69d44675), per file with this runner's
run_file, JAX_PLATFORMS=metal,cpu -- logs in
~/.cache/metaljax-bench/logs/jax0120/gatetools/subdirs/ (perfile/, collect*):

  INCLUDED (real coverage for a non-CPU PJRT backend):
    third_party/  scipy's line-search tests (third_party/scipy/
                  line_search_test.py) against jax.scipy.optimize, executed
                  on the default device: 7 collected, 7 passed on Metal.
  EXCLUDED (cannot exercise this backend; nothing here is a hidden failure
  of a feature metaljax claims):
    pallas/       64 files, 10,276 collected.  Pallas kernels have no Metal
                  lowering: every test that reaches pallas_call fails with
                  "MLIR translation rule for primitive 'pallas_call' not
                  found for platform metal" (64 tests; the same tests SKIP on
                  CPU, whose interpret-mode classes require a CPU device);
                  15 files do not import outside Bazel (jax._src.pallas.
                  pallas_test_util / jax._src.hypothesis_test_util are not in
                  the jax wheel, or `hypothesis`); the 471 that pass are
                  trace-/numpy-level utilities (fuser, splash-attention
                  masks, cost estimates) that never run a kernel.  Whether
                  to gate on Pallas-on-Metal at all is Oleg's call.
    mosaic/       Mosaic GPU: 144 pass (a pure-Python constraint solver),
                  52 skip, 7 files error on import (CUDA-only dialect).
    multiprocess/ 195 collected, all skip ("Test requires multiple
                  processes"): needs jax's multi-process launcher.
    thunky/       50 collected, all skip ("requires a GPU backend"):
                  XLA:GPU ThunkExecutor programs.
    numerics/     every file calls pytest.skip("Only runs under Bazel",
                  allow_module_level=True): 10 skipped, nothing collected.
    filecheck/    `*.filecheck.py` lit tests; pytest never collects them.
  (config/, notebooks/, testdata/ hold no test files.)
  examples/ (the other half of upstream's `pytest tests examples`) was
  considered and adds nothing: its only test files are examples/ffi/tests/*,
  which upstream's own pytest config excludes (jax-v0.12.0.1/pyproject.toml
  addopts `--ignore='examples/ffi'`).
  Re-decided for jax-v0.12.1 (2026-12-01; collect-only per file with the
  gate interpreter, ~/.cache/metaljax-bench/logs/jax0121/suite-step/
  subdirs/collect-0121.{out,json}, against the 0.12.0.1 collect.json above):
  the same subdirectories, no decision changed.  third_party/ 1 file, 7
  collected (unchanged); pallas/ 60 files, 9,892 collected, 16 erroring
  (the five Triton / GPU files are gone, fuser_shard_map_test is new);
  mosaic/ 11 files, 199; multiprocess/ 18 files, 197 (ppermute_test new);
  thunky/ 3 files, 50; numerics/ now fails to collect (its files import
  `jax.tests.numerics`, a Bazel-only path), and upstream's own pytest
  config ignores it (jax-v0.12.1/pyproject.toml addopts
  `--ignore='tests/numerics'`).

A subdirectory that appears in a future pinned tree and is in neither list
stops the runner with an error: decide it here, with evidence, rather than
silently running or dropping it.  In the normal pass no test is deselected
and no test's behaviour is changed (the run-anyway pass and the helper table,
below, are the two recorded exceptions).
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIN_DIR = "jax-v0.12.1"             # the pinned checkout (notes/jax-0.12-pin.md)

SUBDIRS_INCLUDED = ("third_party",)
SUBDIRS_EXCLUDED = {   # reasons and evidence: the module docstring
    "pallas": "no Pallas lowering for metal; Bazel-only helpers",
    "mosaic": "Mosaic GPU: CUDA-only dialect and runtime",
    "multiprocess": "needs jax's multi-process launcher; all skip",
    "thunky": "XLA:GPU ThunkExecutor programs; all skip",
    "numerics": "Bazel-only (0.12.0.1: module-level skip; 0.12.1: imports "
                "jax.tests.numerics, ignored by upstream's pytest config)",
    "filecheck": "lit/FileCheck *.filecheck.py; not pytest-collectable",
}


def main_checkout_root():
    """The primary checkout (a git worktree has no jax-v*/ of its own)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute",
             "--git-common-dir"], capture_output=True, text=True, timeout=30)
        if out.returncode == 0 and out.stdout.strip():
            return Path(out.stdout.strip()).parent
    except (OSError, subprocess.SubprocessError):
        pass
    return ROOT


def default_tests_dir():
    for base in (ROOT, main_checkout_root()):
        p = base / PIN_DIR / "tests"
        if p.is_dir():
            return p
    return ROOT / PIN_DIR / "tests"


def resolve_tests_dir(arg):
    if not arg:
        return default_tests_dir()
    p = Path(arg)
    if p.is_absolute():
        return p
    for base in (Path.cwd(), ROOT, main_checkout_root()):
        if (base / p).is_dir():
            return (base / p).resolve()
    return (Path.cwd() / p).resolve()


# --python (what the release gate passes: gatelib's $MJ_PY) or
# METALJAX_TEST_PY overrides the interpreter (e.g. a venv with a newer
# jax/jaxlib, to run the next pinned release before main's venv moves).  The
# gate refuses an inherited METALJAX_TEST_PY (gatelib.sh MJ_ENV_ALLOW), and
# jax_suite_diff.py requires the run's jax/jaxlib to be the pinned ones.
def default_python():
    env = os.environ.get("METALJAX_TEST_PY")
    if env:
        return Path(env)
    for base in (ROOT, main_checkout_root()):
        p = base / ".venv" / "bin" / "python"
        if p.exists():
            return p
    return ROOT / ".venv" / "bin" / "python"


PY = default_python()

# Optional third-party packages the upstream suite imports. Missing ones do
# not announce themselves: without `flatbuffers`, jax.export's serializer
# raises ImportError from inside test bodies (5 phantom failures in the
# 2026-08-05 gate: export_test::test_dict_non_string_key and the four
# error_check_test AOT tests) and export_serialization_back_compat_test dies
# at collection, so its 21 tests vanish from the totals instead of failing.
# Check up front and say so.
OPTIONAL_DEPS = {
    "flatbuffers": "jax.export serialization — export_test, error_check_test "
                   "AOT tests, export_serialization_back_compat_test",
    "hypothesis": "hypothesis_test_util_test, state_test (collection errors "
                  "without it)",
    "mpmath": "numerics/ accuracy references",
}
# The selected files (tests-dir-relative) that are COLLECTION ERRORS without
# the package -- they import it at module level.  A pin baseline row that
# collected tests in one of them was made WITH the package, so a run whose
# preflight names it missing cannot be compared with that baseline
# (jax_suite_diff.py: INCOMPLETE, naming the package).  jax 0.12.1:
# tests/state_test.py:24 and hypothesis_test_util_test.py:21.  (flatbuffers
# is not here: export_serialization_back_compat_test imports it under
# try/except since at least jax 0.12.0.1.)
OPTIONAL_DEPS_COLLECT = {
    "hypothesis": ("hypothesis_test_util_test.py", "state_test.py"),
}
PREFLIGHT = "preflight.txt"
PREFLIGHT_HEAD = ("MISSING OPTIONAL TEST DEPENDENCIES — the tests below cannot "
                  "run; counts are not comparable to a run that has them:")


def preflight_text(missing, py):
    """The preflight record (and console banner) for {name: what}."""
    lines = [PREFLIGHT_HEAD]
    lines += [f"  {n}: affects {what}" for n, what in missing.items()]
    lines.append(f"  install with: VIRTUAL_ENV={Path(py).parent.parent} "
                 f"uv pip install {' '.join(missing)}")
    return "\n".join(lines)


def preflight_missing(outdir):
    """The packages a run's preflight record names missing ([] when the
    runner wrote none: nothing was missing)."""
    p = Path(outdir) / PREFLIGHT
    if not p.exists():
        return []
    return [m.group(1) for m in re.finditer(r"^  (\S+): affects ",
                                            p.read_text(), re.M)]

# ---- pytest output parsing (shared with scripts/release/jax_suite_diff.py)

# pytest's final summary line, -q form:  "1 failed, 2 passed, 3 skipped,
# 4 errors, 5 subtests passed in 0.36s"  /  "... in 104.20s (0:01:44)"  /
# "no tests ran in 0.01s".  With verbosity >= 0 it is wrapped in "=".
FINAL_RE = re.compile(
    r"^(?:=+ )?(no tests ran|\d+ [a-z][a-z ]*?(?:, \d+ [a-z][a-z ]*?)*)"
    r" in \d+(?:\.\d+)?s(?: \(\d+:\d\d:\d\d\))?(?: =+)?$")
PART_RE = re.compile(r"(\d+) ([a-z][a-z ]*)")
# pytest.terminal.KNOWN_TYPES, singular/plural folded to one column name
COUNT_KEYS = {
    "passed": "passed", "failed": "failed", "skipped": "skipped",
    "error": "errors", "errors": "errors", "xfailed": "xfailed",
    "xpassed": "xpassed", "deselected": "deselected",
    "warning": "warnings", "warnings": "warnings",
    "subtests passed": "subtests_passed", "subtests failed": "subtests_failed",
    "subtests skipped": "subtests_skipped",
}
COLUMNS = ("passed", "failed", "skipped", "errors", "xfailed", "xpassed",
           "deselected", "warnings", "subtests_passed", "subtests_failed",
           "subtests_skipped")
# short-summary lines (-rfE): "FAILED <id> - msg" / "ERROR <id> - msg", or
# without " - msg" when the id leaves no room on the line (pytest never
# truncates the id itself).  Node ids CONTAIN SPACES (absl-parameterized
# names: "test_random_bits_is_pure_map_2d_(2, 3)_P('x', 'y')" -- 445 ids in
# the 0.12.0.1 selection), so the id is everything up to the first " - "
# (no collected id contains " - ": checked against the whole-tree
# --collect-only listing, 2026-11-21) or the whole rest of the line.  (Until
# fix round 2 the id stopped at the first space: 445 ids collapsed onto 58
# truncated keys, and a whitelist written from them covered every sibling.)
# "SUBFAILED(k=v) <id> - msg" / "SUBFAILED[msg] (k=v) <id> - msg" lines
# (pytest 9 subtests) are counted under "failed" by pytest and carry a
# free-text description before the id.  For unittest `self.subTest` (what
# jax uses) the parent gets NO FAILED line of its own -- its report stays
# "passed" (until fix round 3 this comment claimed the opposite, and such
# failures could never be new).  So the lines are kept (subfailed_lines) and
# counted (n_subfailed), the parent ids come from the mj_outcomes plugin
# (scripts/pytest_plugin/), and jax_suite_diff.py requires every SUBFAILED
# line to name one of the plugin's subtest-failed parent ids and vice versa.
SHORT_RE = re.compile(r"^(FAILED|ERROR) (.+?)(?: - .*)?$")
SUBFAILED_RE = re.compile(r"^SUBFAILED\S* ")

# holds only the runner's own pytest plugins (mj_outcomes, mj_run_anyway,
# mj_helpers): appended LAST to PYTHONPATH, and no test imports these names
PLUGIN_DIR = ROOT / "scripts" / "pytest_plugin"
PIN_VERSION = PIN_DIR.removeprefix("jax-v")
DATA_DIR = ROOT / "notes" / "data"
DEFAULT_RUN_ANYWAY = DATA_DIR / f"pinned-{PIN_VERSION}-run-anyway.txt"
DEFAULT_HELPERS = DATA_DIR / f"pinned-{PIN_VERSION}-test-helpers.tsv"


def parse_pytest_output(text):
    """-> dict: counts (pytest's own), complete, failed_ids (FAILED lines),
    error_ids (ERROR lines), n_subfailed / subfailed_lines (SUBFAILED
    lines), unknown (count words we do not know)."""
    counts = {k: 0 for k in COLUMNS}
    complete, unknown = False, []
    lines = text.splitlines()
    for line in reversed(lines):
        m = FINAL_RE.match(line.strip())
        if not m:
            continue
        complete = True
        if m.group(1) != "no tests ran":
            for n, word in PART_RE.findall(m.group(1)):
                word = word.strip()
                key = COUNT_KEYS.get(word)
                if key is None:
                    unknown.append(word)
                else:
                    counts[key] = int(n)
        break
    failed_ids, error_ids, subfailed_lines = [], [], []
    for line in lines:
        if SUBFAILED_RE.match(line):
            subfailed_lines.append(line)
            continue
        m = SHORT_RE.match(line)
        if not m:
            continue
        nid = m.group(2)
        (error_ids if m.group(1) == "ERROR" else failed_ids).append(nid)
    return {"counts": counts, "complete": complete, "unknown": unknown,
            "failed_ids": failed_ids, "error_ids": error_ids,
            "n_subfailed": len(subfailed_lines),
            "subfailed_lines": subfailed_lines}


def subfailed_line_names(line, nid):
    """Does a SUBFAILED short-summary line name test `nid`?  The line is
    "SUBFAILED<desc> <id> - <msg>" or "SUBFAILED<desc> <id>" (the
    description and the id both may contain spaces), so the id is matched
    as a whole word ending the line or followed by " - "."""
    return line.endswith(" " + nid) or (" " + nid + " - ") in line


# ---- per-id outcomes (scripts/pytest_plugin/mj_outcomes.py) -------------

OUTCOME_COUNT = {"passed": "passed", "failed": "failed", "skipped": "skipped",
                 "error": "errors", "xfailed": "xfailed", "xpassed": "xpassed",
                 "subtests passed": "subtests_passed"}


def outcomes_name(rel):
    return log_name(rel)[:-len(".log")] + ".outcomes.json"


def _stem(rel):
    return log_name(rel)[:-len(".log")]


def ra_log_name(rel):
    return _stem(rel) + ".run-anyway.log"


def ra_outcomes_name(rel):
    return _stem(rel) + ".run-anyway.outcomes.json"


def ra_gates_name(rel):
    return _stem(rel) + ".run-anyway.gates.json"


def ra_spec_name(rel):
    return _stem(rel) + ".run-anyway.spec.json"


def helpers_out_name(rel):
    return _stem(rel) + ".helpers.json"


# ---- the run-anyway list and the helper table ----------------------------

# "# gate <file>:<line>[,<file>:<line>...] <gate text> | <reason>"
GATE_RE = re.compile(
    r"^gate ((?:[^\s:,]+:\d+)(?:,[^\s:,]+:\d+)*)\s+(\S.*?)\s+\|\s+(\S.*)$")


def parse_gate_note(note):
    """annotation -> ([(file rel to the tests tree, line)], gate text,
    reason), or None when it is not of the list's form."""
    m = GATE_RE.match((note or "").strip())
    if not m:
        return None
    gates = []
    for g in m.group(1).split(","):
        f, _, line = g.rpartition(":")
        gates.append((f, int(line)))
    return gates, m.group(2), m.group(3)


def load_run_anyway(path):
    """notes/data/pinned-<pin>-run-anyway.txt -> None (no file) or dict:
    ids {id: {"gates": [(rel, line)], "text", "reason", "note"}} in file
    order, header (comment lines), dups (ids listed twice), malformed
    [(line number, text)] (an entry whose annotation is not
    "gate <file>:<line> <text> | <reason>")."""
    p = Path(path)
    if not p.exists():
        return None
    ids, header, dups, bad = {}, [], [], []
    for n, raw in enumerate(p.read_text().splitlines(), 1):
        line, _, note = raw.partition("#")
        line = line.strip()
        if not line:
            if raw.strip().startswith("#"):
                header.append(raw)
            continue
        g = parse_gate_note(note)
        if g is None:
            bad.append((n, raw[:160]))
            continue
        if line in ids:
            dups.append(line)
        ids[line] = {"gates": g[0], "text": g[1], "reason": g[2],
                     "note": note.strip()}
    return {"ids": ids, "header": header, "dups": dups, "malformed": bad}


def load_helpers(path):
    """notes/data/pinned-<pin>-test-helpers.tsv -> None (no file) or dict:
    files {rel: [module, ...]}, reasons {rel: text}, malformed [lines].
    Rows: "<file rel to the tests tree>\t<module>[,<module>]\t<reason>"."""
    p = Path(path)
    if not p.exists():
        return None
    files, reasons, bad = {}, {}, []
    for raw in p.read_text().splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) != 3 or not all(x.strip() for x in parts):
            bad.append(raw[:160])
            continue
        rel, mods, why = (x.strip() for x in parts)
        files[rel] = [m.strip() for m in mods.split(",") if m.strip()]
        reasons[rel] = why
    return {"files": files, "reasons": reasons, "malformed": bad}


def helper_source(tests_dir, module):
    """The module's source file in the pinned checkout (the tree that holds
    tests_dir): <checkout>/<a>/<b>/<c>.py."""
    return Path(tests_dir).parent.joinpath(*module.split(".")).with_suffix(".py")


def installed_has(modules):
    """{module: True / False / None} -- does PY's installed jax already
    provide it?  None = unknown (the probe failed, find_spec raised, no
    answer line, a non-zero exit): never injected, recorded, and the judge
    reads the file as unverified."""
    probe = ("import importlib.util,sys\n"
             "for n in sys.argv[1:]:\n"
             "    try: ok = int(importlib.util.find_spec(n) is not None)\n"
             "    except Exception: ok = 'unknown'\n"
             "    print('MJHAS', n, ok)")
    try:
        out = subprocess.run([str(PY), "-B", "-c", probe, *modules],
                             capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return {m: None for m in modules}
    if out.returncode != 0:
        return {m: None for m in modules}
    got = {}
    for l in out.stdout.splitlines():
        parts = l.split()
        if len(parts) == 3 and parts[0] == "MJHAS":
            got[parts[1]] = parts[2]
    return {m: {"1": True, "0": False}.get(got.get(m)) for m in modules}


def resolve_helpers(table, tests_dir, selection):
    """-> {rel: {module: {source, sha256, injected, why}}} for the selected
    files the table names."""
    if not table:
        return {}
    want = sorted({m for rel, mods in table["files"].items()
                   if Path(rel) in selection or rel in map(str, selection)
                   for m in mods})
    have = installed_has(want) if want else {}
    out = {}
    for rel, mods in table["files"].items():
        if rel not in {str(p) for p in selection}:
            continue
        rec = {}
        for m in mods:
            src = helper_source(tests_dir, m)
            if have.get(m) is None:
                rec[m] = {"source": str(src), "sha256": None,
                          "injected": False,
                          "why": "unknown whether the installed jax "
                                 "provides it (probe failed)"}
            elif have.get(m):
                rec[m] = {"source": str(src), "sha256": None,
                          "injected": False,
                          "why": "the installed jax provides it"}
            elif not src.is_file():
                rec[m] = {"source": str(src), "sha256": None,
                          "injected": False,
                          "why": "no such file in the pinned checkout"}
            else:
                rec[m] = {"source": str(src), "sha256": sha256(src),
                          "injected": True, "why": None}
        out[rel] = rec
    return out


def _load_mj_outcomes():
    """The observer plugin module itself: test_level() is THE subtest rule,
    shared by the plugin (which records it) and this loader (which
    re-derives it from the raw reports)."""
    spec = importlib.util.spec_from_file_location(
        "mj_outcomes", PLUGIN_DIR / "mj_outcomes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MJ_OUTCOMES = _load_mj_outcomes()

# the per-file baseline columns (notes/data/pinned-<pin>-counts.csv).
# sub_executed / sub_skipped (fix round 4): subtest REPORTS of the file --
# executed = passed + failed/errored + xfailed subtests, skipped = skipped
# subtests -- because a test whose self.subTest iterations turn into skips
# stays "passed" at test level and its lost coverage shows only there.
TEST_COUNT_FIELDS = ("collected", "executed", "passed", "failed", "skipped",
                     "errors", "xfailed", "xpassed", "sub_executed",
                     "sub_skipped")
SUB_COUNT_FIELDS = ("sub_executed", "sub_skipped")


def load_outcomes(path):
    """-> None (no file / unreadable) or dict:
         counts   {column: n} -- REPORT counts: every report pytest's final
                  line counts (subtest reports included), for reconciling
                  with that line
         ids      {id: set of categories} of each test's OWN reports, plus
                  "failed" for a parent with a failed subtest
         tests    {id: test-level status} (mj_outcomes.test_level)
         test_counts {TEST_COUNT_FIELDS: n} -- TEST-level per-file counts
                  (the baseline's columns; errors = pytest's error count)
         collect  {file id: category} for collection reports
         failed   TEST-level failed ids: a failed own report OR any failed
                  subtest (keyed by the parent id)
         failed_reports  ids with a failed OWN report ("FAILED <id>" lines)
         subfailed  {parent id: number of failed subtest reports}
         subskipped {parent id: number of skipped subtest reports}
         errors   ids with an "error" report (collection errors: file ids)
         loader   the jax_plugins.metal that pytest process ran (file,
                  sha256; mj_outcomes' stamp, fix round 5)"""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    counts = {k: 0 for k in COLUMNS}
    ids, collect, failed_reports, errors = {}, {}, set(), set()
    subfailed, subskipped = {}, {}
    sub_exec = 0
    rows = [r for r in d.get("reports", []) if r.get("cat") in OUTCOME_COUNT]
    for r in rows:
        cat = r["cat"]
        counts[OUTCOME_COUNT[cat]] += 1
        nid = r.get("id") or ""
        if r.get("when") == "collect":
            collect[nid] = cat
            if cat == "error":
                errors.add(nid)
            continue
        if r.get("sub"):
            if cat in ("failed", "error"):
                subfailed[nid] = subfailed.get(nid, 0) + 1
            if cat == "skipped":
                subskipped[nid] = subskipped.get(nid, 0) + 1
            elif cat in ("subtests passed", "failed", "error", "xfailed"):
                sub_exec += 1
            continue
        ids.setdefault(nid, set()).add(cat)
        if cat == "failed":
            failed_reports.add(nid)
        elif cat == "error":
            errors.add(nid)
    tests = MJ_OUTCOMES.test_level(rows)
    failed = {i for i, s in tests.items() if s == "failed"}
    for i in subfailed:
        ids.setdefault(i, set()).add("failed")
    tc = {k: 0 for k in TEST_COUNT_FIELDS}
    for s in tests.values():
        if s in ("passed", "failed", "xfailed", "xpassed", "skipped"):
            tc[s] += 1
    tc["executed"] = tc["passed"] + tc["failed"] + tc["xfailed"] + tc["xpassed"]
    tc["collected"] = tc["executed"] + tc["skipped"]
    tc["errors"] = counts["errors"]
    tc["sub_executed"] = sub_exec
    tc["sub_skipped"] = sum(subskipped.values())
    return {"counts": counts, "ids": ids, "tests": tests, "test_counts": tc,
            "collect": collect, "failed": failed,
            "failed_reports": failed_reports, "subfailed": subfailed,
            "subskipped": subskipped,
            "errors": errors, "collected": d.get("collected"),
            "exitstatus": d.get("exitstatus"),
            "recorded_tests": d.get("tests"),
            # fix round 5: the loader that pytest process ran (its own stamp)
            "loader": d.get("loader")}


# ---- selection ---------------------------------------------------------

def _collectable(p):
    return p.suffix == ".py" and (p.name.endswith("_test.py")
                                  or p.name.startswith("test_"))


def select_files(tests_dir, name_filter=None):
    """The runner's selection, as paths relative to tests_dir (sorted).

    Raises SystemExit on a subdirectory holding test files that is neither
    included nor excluded above."""
    tests_dir = Path(tests_dir)
    files = [p.relative_to(tests_dir) for p in tests_dir.glob("*.py")
             if _collectable(p)]
    undecided = []
    for sub in sorted(d for d in tests_dir.iterdir() if d.is_dir()):
        found = sorted(p for p in sub.rglob("*.py") if _collectable(p))
        if sub.name in SUBDIRS_INCLUDED:
            files += [p.relative_to(tests_dir) for p in found]
        elif sub.name in SUBDIRS_EXCLUDED:
            continue
        elif found:
            undecided.append(f"{sub.name}/ ({len(found)} test files)")
    if undecided:
        raise SystemExit(
            "run_jax_tests.py: undecided test subdirectories in "
            f"{tests_dir}: {', '.join(undecided)} -- classify them in "
            "SUBDIRS_INCLUDED / SUBDIRS_EXCLUDED (scripts/run_jax_tests.py "
            "header) with evidence before running")
    files = sorted(files, key=lambda p: (len(p.parts) > 1, str(p)))
    if name_filter:
        # a filter that IS a selected file's relative path selects that file
        # alone ("lax_test.py" never also selects random_lax_test.py);
        # anything else is a substring ("aot_test", the smoke filter)
        subs = [name_filter] if isinstance(name_filter, str) else name_filter
        names = {str(p) for p in files}
        files = [p for p in files
                 if any(str(p) == f if f in names else f in str(p)
                        for f in subs)]
    return files


def log_name(rel):
    return "__".join(Path(rel).with_suffix("").parts) + ".log"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _plugin_identity_mod():
    spec = importlib.util.spec_from_file_location(
        "plugin_identity", ROOT / "scripts" / "release" / "plugin_identity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _identity(plugin):
    """plugin_identity.identity(plugin, probe, the interpreter's Python
    side) -- never raises.  The environment is recorded ("env"), not judged
    here: jax_suite_diff.py judges it, knowing whether the run is a smoke
    run."""
    try:
        mod = _plugin_identity_mod()
        return mod.identity(plugin, do_probe=True, python=str(PY),
                            interpreters=[str(PY)], env_check=False)
    except Exception as e:  # recorded, judged by jax_suite_diff.py
        return {"identity": None, "problems": [f"identity failed: {e!r}"]}


def recorded_env():
    """Every METALJAX_* / MJDBG_* / MLX_* / JAX_* / XLA_* variable."""
    try:
        return _plugin_identity_mod().recorded_env()
    except Exception as e:
        return {"<error>": repr(e)}


def missing_optional_deps():
    """Return {name: what it affects} for optional deps PY cannot import."""
    probe = ("import importlib.util,sys;"
             "print(' '.join(n for n in sys.argv[1:]"
             " if importlib.util.find_spec(n) is None))")
    try:
        out = subprocess.run([str(PY), "-c", probe, *OPTIONAL_DEPS],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return {}
    return {n: OPTIONAL_DEPS[n] for n in out.stdout.split()}


def run_file(rel, tests_dir, outdir, timeout, collect_only=False,
             run_anyway=None, helpers=None, probe=True):
    """One pytest process over one file.  run_anyway = {id: [(rel, line)]}
    makes it the RUN-ANYWAY pass of that file (its own log / outcomes names,
    plugin mj_run_anyway selecting exactly those ids); helpers =
    {module: record} (resolve_helpers) loads mj_helpers for the modules
    marked injected."""
    # pytest prints node ids relative to its working directory: run from the
    # directory that CONTAINS the checkout, so every id reads
    # "<checkout>/tests/<file>.py::..." wherever this script lives.
    cwd = tests_dir.parent.parent
    arg = str(tests_dir.relative_to(cwd) / rel)
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "metal,cpu"
    env.setdefault("JAX_ENABLE_X64", "0")
    cmd = [str(PY), "-m", "pytest", arg, "-q", "--tb=no", "-rfE",
           "-p", "no:cacheprovider", "--color=no"]
    ra = run_anyway is not None
    logn = ra_log_name(rel) if ra else log_name(rel)
    inject = {m: r["source"] for m, r in (helpers or {}).items()
              if r.get("injected")}
    if collect_only:
        cmd.append("--collect-only")
    else:
        # per-id outcomes (observer plugin; appended LAST to PYTHONPATH so
        # nothing a test imports can resolve to it)
        oc = outdir / (ra_outcomes_name(rel) if ra else outcomes_name(rel))
        oc.unlink(missing_ok=True)
        env["MJ_OUTCOMES_OUT"] = str(oc)
        env["PYTHONPATH"] = os.pathsep.join(
            [x for x in (env.get("PYTHONPATH"), str(PLUGIN_DIR)) if x])
        cmd += ["-p", "mj_outcomes"]
        if ra:
            spec = outdir / ra_spec_name(rel)
            gates = outdir / ra_gates_name(rel)
            gates.unlink(missing_ok=True)
            spec.write_text(json.dumps(
                {"tests_dir": str(tests_dir.resolve()), "probe": bool(probe),
                 "ids": {i: [list(g) for g in v]
                         for i, v in sorted(run_anyway.items())}},
                indent=1) + "\n")
            env["MJ_RUN_ANYWAY_SPEC"] = str(spec)
            env["MJ_RUN_ANYWAY_OUT"] = str(gates)
            cmd += ["-p", "mj_run_anyway"]
    if inject:
        if collect_only:
            env["PYTHONPATH"] = os.pathsep.join(
                [x for x in (env.get("PYTHONPATH"), str(PLUGIN_DIR)) if x])
        hout = outdir / helpers_out_name(rel)
        if not ra:
            hout.unlink(missing_ok=True)
        env["MJ_HELPER_MODULES"] = json.dumps(inject, sort_keys=True)
        env["MJ_HELPERS_OUT"] = str(hout) if not ra else str(
            outdir / (_stem(rel) + ".run-anyway.helpers.json"))
        cmd += ["-p", "mj_helpers"]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                              timeout=timeout, cwd=str(cwd))
        out = proc.stdout + proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired as e:
        # TimeoutExpired carries bytes even under text=True
        def _txt(v):
            if v is None:
                return ""
            return v.decode(errors="replace") if isinstance(v, bytes) else v
        out = _txt(e.stdout) + _txt(e.stderr) + f"\n\nTIMEOUT {timeout}s\n"
        rc = -9
    dt = time.perf_counter() - t0
    (outdir / logn).write_text(out)
    if collect_only:
        # --collect-only prints ids relative to pytest's rootdir (the
        # checkout, whose pyproject.toml holds the pytest config), while the
        # run's short summary prints them relative to the working directory:
        # prefix the checkout name so both read "<checkout>/tests/...".
        ids = [ln.strip() for ln in out.splitlines() if "::" in ln
               and not ln.startswith(("ERROR", "FAILED"))]
        rootrel = tests_dir.name + "/"
        ids = [f"{tests_dir.parent.name}/{i}" if i.startswith(rootrel) else i
               for i in ids]
        return {"file": str(rel), "collected": len(ids), "rc": rc,
                "seconds": round(dt, 1)}, ids
    p = parse_pytest_output(out)
    # failures.txt lists TEST-level failures: the outcomes record's (a
    # parent with a failed unittest subTest has no FAILED line), falling
    # back to the FAILED lines when the record is missing (the gate's diff
    # calls such a file INCOMPLETE anyway)
    o = load_outcomes(outdir / (ra_outcomes_name(rel) if ra
                                else outcomes_name(rel)))
    p["test_failed_ids"] = (sorted(o["failed"]) if o is not None
                            else list(p["failed_ids"]))
    row = {"file": str(rel), **p["counts"], "rc": rc,
           "seconds": round(dt, 1), "complete": int(p["complete"])}
    return row, p


def main():
    global PY
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel files (default 1; a gate must use 1)")
    ap.add_argument("--filter", action="append", default=None,
                    help="only the file whose relative path IS this, "
                         "else files whose path contains it (repeatable: "
                         "any of them)")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--tests", default=None,
                    help=f"tests tree (default: {PIN_DIR}/tests)")
    ap.add_argument("--collect-only", action="store_true",
                    help="collect each selected file, write collected.txt")
    ap.add_argument("--python", default=None,
                    help="interpreter that runs pytest (default: "
                         "$METALJAX_TEST_PY, else the checkout's .venv)")
    ap.add_argument("--run-anyway", default=None, metavar="LIST",
                    help="the run-anyway list (default: the pin's "
                         f"{DEFAULT_RUN_ANYWAY.name} when it exists)")
    ap.add_argument("--helpers", default=None, metavar="TABLE",
                    help="the helper-module table (default: the pin's "
                         f"{DEFAULT_HELPERS.name} when it exists)")
    args = ap.parse_args()
    if args.python:
        PY = Path(args.python)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tests_dir = resolve_tests_dir(args.tests)
    if not tests_dir.is_dir():
        sys.exit(f"run_jax_tests.py: no tests tree at {tests_dir}")
    files = select_files(tests_dir, args.filter)
    print(f"{len(files)} test files from {tests_dir}, {args.jobs} jobs "
          f"-> {outdir}", flush=True)
    (outdir / "selection.txt").write_text(
        "".join(f"{p}\n" for p in files))

    prefix = f"{tests_dir.parent.name}/{tests_dir.name}"
    ra_path = Path(args.run_anyway) if args.run_anyway else DEFAULT_RUN_ANYWAY
    ra_list = load_run_anyway(ra_path)
    ra_by_file, ra_foreign = {}, []
    if ra_list and not args.collect_only:
        for i, e in ra_list["ids"].items():
            if not i.startswith(prefix + "/"):
                ra_foreign.append(i)
                continue
            rel = i[len(prefix) + 1:].split("::")[0]
            ra_by_file.setdefault(rel, {})[i] = e["gates"]
    sel_names = {str(p) for p in files}
    ra_files = sorted((r for r in ra_by_file if r in sel_names),
                      key=lambda r: (len(Path(r).parts) > 1, r))
    hp_path = Path(args.helpers) if args.helpers else DEFAULT_HELPERS
    hp_table = load_helpers(hp_path)
    helpers = resolve_helpers(hp_table, tests_dir, files)

    plugin = os.environ.get("METALJAX_PLUGIN_PATH") or None
    ident = _identity(plugin) if plugin and not args.collect_only else None
    meta = {
        "tests_dir": str(tests_dir),
        "tests_prefix": f"{tests_dir.parent.name}/{tests_dir.name}",
        "filter": args.filter, "jobs": args.jobs,
        "collect_only": args.collect_only,
        "subdirs_included": list(SUBDIRS_INCLUDED),
        "subdirs_excluded": SUBDIRS_EXCLUDED,
        "python": str(PY),
        "metaljax_plugin_path": plugin,
        "metaljax_plugin_sha256": (sha256(plugin) if plugin
                                   and Path(plugin).is_file() else None),
        # the plugin AND the MLX runtime + metallib it loads, resolved and
        # dlopen-probed (scripts/release/plugin_identity.py); re-taken at the
        # end of the run as plugin_identity_end
        "plugin_identity": ident,
        "pythonpath": os.environ.get("PYTHONPATH"),
        # behaviour-changing knobs are refused by plugin_identity (problems
        # in the identity record); everything in these families is recorded
        "env": recorded_env(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_files": len(files),
    }
    # recorded only when the feature is on: a run without a list / table is
    # the run it was before
    if ra_list is not None and ra_list["ids"]:
        meta["run_anyway"] = {
            "list": str(ra_path.resolve()), "sha256": sha256(ra_path),
            "n_ids": len(ra_list["ids"]),
            "n_ids_selected": sum(len(ra_by_file[r]) for r in ra_files),
            "files": ra_files, "foreign_ids": len(ra_foreign),
            "dups": ra_list["dups"], "malformed": len(ra_list["malformed"]),
            "plugin": str(PLUGIN_DIR / "mj_run_anyway.py"),
            "plugin_sha256": sha256(PLUGIN_DIR / "mj_run_anyway.py"),
            "probe": True}
    if hp_table is not None:
        meta["helpers"] = {
            "table": str(hp_path.resolve()), "sha256": sha256(hp_path),
            "malformed": hp_table["malformed"], "files": helpers}
    try:
        meta["versions"] = subprocess.run(
            [str(PY), "-c", "import jax,jaxlib,numpy,ml_dtypes,pytest;"
             "print(jax.__version__,jaxlib.__version__,numpy.__version__,"
             "ml_dtypes.__version__,pytest.__version__)"],
            capture_output=True, text=True, timeout=300).stdout.split()
    except (OSError, subprocess.SubprocessError):
        meta["versions"] = None
    (outdir / "run.json").write_text(json.dumps(meta, indent=1) + "\n")

    missing = missing_optional_deps()
    if missing:
        banner = preflight_text(missing, PY)
        print(f"\n{banner}\n", flush=True)
        (outdir / PREFLIGHT).write_text(banner + "\n")

    if args.collect_only:
        rows, all_ids = [], []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [(p, pool.submit(run_file, p, tests_dir, outdir,
                                    args.timeout, True)) for p in files]
            for i, (p, fut) in enumerate(futs, 1):
                row, ids = fut.result()
                rows.append(row)
                all_ids.extend(ids)
                print(f"[{i}/{len(files)}] {row['file']:48s} "
                      f"collected={row['collected']:6d} rc={row['rc']}",
                      flush=True)
        (outdir / "collected.txt").write_text("".join(f"{i}\n" for i in all_ids))
        with open(outdir / "collect_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nCOLLECTED {len(all_ids)} ids in {len(files)} files")
        return 0

    rows, all_fails, all_errors = [], [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [(p, pool.submit(run_file, p, tests_dir, outdir, args.timeout,
                                helpers=helpers.get(str(p))))
                for p in files]
        for i, (p, fut) in enumerate(futs, 1):
            row, parsed = fut.result()
            rows.append(row)
            all_fails.extend(parsed["test_failed_ids"])
            all_errors.extend(parsed["error_ids"])
            flag = "" if row["complete"] else "  INCOMPLETE (no final line)"
            print(f"[{i}/{len(files)}] {row['file']:48s} "
                  f"pass={row['passed']:5d} fail={row['failed']:4d} "
                  f"skip={row['skipped']:4d} err={row['errors']:3d} "
                  f"{row['seconds']:6.1f}s{flag}", flush=True)

    rows.sort(key=lambda r: (-r["failed"], r["file"]))
    with open(outdir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (outdir / "failures.txt").write_text(
        "".join(f"{i}\n" for i in sorted(set(all_fails))))
    (outdir / "errors.txt").write_text(
        "".join(f"{i}\n" for i in sorted(set(all_errors))))

    # ---- the RUN-ANYWAY pass: after the normal pass, never mixed into it
    ra_rows, ra_fails = [], []
    for i, rel in enumerate(ra_files, 1):
        row, parsed = run_file(Path(rel), tests_dir, outdir, args.timeout,
                               run_anyway=ra_by_file[rel],
                               helpers=helpers.get(rel))
        row["listed"] = len(ra_by_file[rel])
        ra_rows.append(row)
        ra_fails.extend(parsed["test_failed_ids"])
        flag = "" if row["complete"] else "  INCOMPLETE (no final line)"
        print(f"[run-anyway {i}/{len(ra_files)}] {row['file']:37s} "
              f"listed={row['listed']:4d} pass={row['passed']:4d} "
              f"fail={row['failed']:3d} skip={row['skipped']:3d} "
              f"err={row['errors']:2d} {row['seconds']:6.1f}s{flag}",
              flush=True)
    if "run_anyway" in meta:
        # written whenever the pass is recorded, header-only when no
        # selected file has listed ids (a smoke run's filter)
        with open(outdir / "run_anyway_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "file", *COLUMNS, "rc", "seconds", "complete", "listed"])
            w.writeheader()
            w.writerows(sorted(ra_rows, key=lambda r: r["file"]))
        (outdir / "run_anyway_failures.txt").write_text(
            "".join(f"{i}\n" for i in sorted(set(ra_fails))))

    if plugin:
        meta["plugin_identity_end"] = _identity(plugin)
        meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (outdir / "run.json").write_text(json.dumps(meta, indent=1) + "\n")

    tot = {k: sum(r[k] for r in rows) for k in COLUMNS}
    incomplete = [r["file"] for r in rows if not r["complete"]]
    executed = tot["passed"] + tot["failed"]
    print(f"\nTOTAL passed={tot['passed']} failed={tot['failed']} "
          f"skipped={tot['skipped']} errors={tot['errors']} "
          f"xfailed={tot['xfailed']} xpassed={tot['xpassed']} "
          f"-> {100.0 * tot['passed'] / max(executed, 1):.2f}% pass")
    print(f"failing ids: {len(set(all_fails))} -> {outdir}/failures.txt; "
          f"error ids: {len(set(all_errors))} -> {outdir}/errors.txt")
    if incomplete:
        print(f"INCOMPLETE files (no pytest final line): {len(incomplete)}: "
              + ", ".join(incomplete))
    if ra_list is not None and ra_list["ids"]:
        rt = {k: sum(r[k] for r in ra_rows) for k in COLUMNS}
        print(f"RUN-ANYWAY (second pass, {len(ra_rows)} files, "
              f"{sum(r['listed'] for r in ra_rows)} listed ids; NOT in the "
              f"TOTAL above): passed={rt['passed']} failed={rt['failed']} "
              f"skipped={rt['skipped']} errors={rt['errors']} "
              f"deselected={rt['deselected']}"
              + (f"; {len(ra_foreign)} id(s) of another tree ignored"
                 if ra_foreign else ""))
        bad = [r["file"] for r in ra_rows if not r["complete"]]
        if bad:
            print(f"RUN-ANYWAY INCOMPLETE files: {', '.join(bad)}")
    if helpers:
        print("HELPERS injected: " + "; ".join(
            f"{rel}: " + (", ".join(m for m, r in mods.items()
                                    if r["injected"]) or "none")
            for rel, mods in sorted(helpers.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
