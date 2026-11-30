"""pytest plugin for scripts/run_jax_tests.py: per-id outcomes, as pytest counts them.

Loaded with `-p mj_outcomes` (the runner puts this directory -- which holds
only the runner's own plugins, mj_outcomes / mj_run_anyway / mj_helpers, so
it can shadow no module a test imports -- at the END of PYTHONPATH).  It only observes: at the terminal summary it writes, to
$MJ_OUTCOMES_OUT, every report pytest's own final line counts
(terminalreporter.stats, the reports with count_towards_summary -- the same
selection _pytest.terminal uses for "N passed, M failed, ..."), each with its
node id in the cwd-relative form the short summary prints
("jax-v0.12.0.1/tests/<file>.py::Class::test"), plus the per-TEST verdict
`tests` (test_level below).

Why: the -rfE short-summary lines are text ("FAILED <id> - <message>",
"SUBFAILED(<k>=<v>) <id> - ..."), and ids contain spaces; a parser of that
text alone cannot be proven right.  These records give the exact ids, the
PASSED ids (a whitelisted failure is FIXED only when its id passed), the set
of ids that ran (a whitelist id that names no test is caught), and counts the
runner cross-checks against the final line.

SUBTESTS (fix round 3).  What pytest 9.1.1 reports, measured on a synthetic
file (~/.cache/metaljax-bench/logs/jax0120/gatetools/round3/subtest/):
  * unittest `self.subTest` (absltest is unittest; 20 pinned jax files use
    it): a failing subtest gives a SubtestReport "failed" (a
    "SUBFAILED(i=1) <parent id> - ..." line, counted under "failed" in the
    final line) while the PARENT's own call report stays "passed" (counted
    under "passed") -- there is NO "FAILED <parent id>" line.  A skipped
    subtest is a SubtestReport "skipped" (counted under "skipped"), its parent
    again "passed".  Passing subtests are counted separately
    ("N subtests passed").
  * the pytest `subtests` fixture: the same SUBFAILED report, and the parent
    itself is reported "failed" ("contains 1 failed subtest").
  * (fix round 4) passing subtests are SubtestReports in the category
    "subtests passed", recorded here too ("sub": true): the per-file
    baseline counts EXECUTED subtests (passed + failed) and SKIPPED subtests
    separately, because a test whose subTest iterations turn into skips is
    still "passed" at test level -- its lost coverage shows only there.
    (pytest files passing/skipped subtests under "" -- uncounted -- when
    verbosity_subtests is 0; the runner passes -q, i.e. -1, and the pinned
    pyproject sets no verbosity_subtests.)
So a report-level count is not a test-level verdict.  The release rule is
test-level: a test with ANY failed subtest report is a FAILED test, keyed by
its parent node id (test_level), whatever its own report says.  The raw
reports stay in the record unchanged, so the counts still reconcile exactly
with pytest's final line (a parent that passed with one failed subtest is 1
"passed" + 1 "failed" on BOTH sides); the test-level view is derived from
them.

THE LOADER (fix round 5).  The record also carries `loader`: the
jax_plugins.metal this pytest process ran (its __file__ and that file's
sha256, or what importlib would import here when jax never imported it) --
taken INSIDE the measured process, with its real cwd and sys.path, so
jax_suite_diff.py can compare it with the gate identity's loader hash.
"""

import json
import os

# The metaljax loader THIS pytest process ran (fix round 5; a copy of
# scripts/release/plugin_identity.py LOADER_STAMP_SRC -- gatetools_test.py
# checks the copies agree): jax_suite_diff.py compares it with the identity.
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


CATEGORIES = ("passed", "failed", "skipped", "error", "xfailed", "xpassed",
              "subtests passed")
EXECUTED = {"passed", "failed", "xfailed", "xpassed"}


def test_level(reports):
    """Per-test verdict from the raw report rows -> {id: status}.

    Only test reports (when != "collect"); a parent's own reports and its
    SubtestReports share the id.  status is one of
      failed   the parent failed, or ANY subtest report failed/errored
      passed   the parent passed and no subtest failed (skipped subtests
               are counted per file by the caller, not here)
      xpassed  the parent xpassed and no subtest failed
      xfailed  the parent xfailed and no subtest failed
      skipped  the test never executed (skipped in setup or call)
      error    only an error report (setup error: the test never ran)
    Errors are tracked separately by the caller (an "error" report in
    setup/teardown is its own whitelist entry, "ERROR <id>")."""
    own, sub = {}, {}
    for r in reports:
        if r.get("when") == "collect":
            continue
        nid = r.get("id") or ""
        (sub if r.get("sub") else own).setdefault(nid, set()).add(r.get("cat"))
    out = {}
    for nid in sorted(set(own) | set(sub)):
        cats, scats = own.get(nid, set()), sub.get(nid, set())
        if "failed" in cats or scats & {"failed", "error"}:
            out[nid] = "failed"
        elif "passed" in cats:
            out[nid] = "passed"
        elif "xpassed" in cats:
            out[nid] = "xpassed"
        elif "xfailed" in cats:
            out[nid] = "xfailed"
        elif "skipped" in cats:
            out[nid] = "skipped"
        elif "error" in cats:
            out[nid] = "error"
        else:                      # only subtest reports (cannot happen)
            out[nid] = "skipped"
    return out


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    out = os.environ.get("MJ_OUTCOMES_OUT")
    if not out:
        return
    rows = []
    for cat, reps in terminalreporter.stats.items():
        if cat not in CATEGORIES:
            continue
        for r in reps:
            if not getattr(r, "count_towards_summary", True):
                continue
            nid = getattr(r, "nodeid", None)
            if nid is None:
                continue
            rows.append({
                "cat": cat,
                "id": config.cwd_relative_nodeid(nid) if nid else nid,
                "when": getattr(r, "when", None) or "collect",
                "sub": type(r).__name__ == "SubtestReport",
            })
    with open(out, "w") as f:
        json.dump({"exitstatus": int(exitstatus),
                   "loader": _mj_loader_stamp(),
                   "collected": getattr(terminalreporter, "_numcollected", None),
                   "reports": rows,
                   "tests": test_level(rows)}, f)
