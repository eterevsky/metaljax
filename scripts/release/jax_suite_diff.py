"""Release gate step 2 — verdict of a pinned-suite run against the whitelist.

    .venv/bin/python scripts/release/jax_suite_diff.py <run-outdir> \
        [--whitelist notes/data/pinned-<pin>-failures.txt] \
        [--counts notes/data/pinned-<pin>-counts.csv] \
        [--collected COLLECTED.txt] \
        [--driver-log LOG] [--driver-rc N] [--seconds S] \
        [--md OUT.md] [--json OUT.json] [--smoke] \
        [--emit-whitelist NEW.txt [--accept-coverage-drop FILE]...
                                  [--accept-baseline-drift]]
        [--emit-whitelist NEW.txt --bootstrap --previous OLD-PIN.txt]
        [--run-anyway notes/data/pinned-<pin>-run-anyway.txt]
        [--helpers notes/data/pinned-<pin>-test-helpers.tsv]
        [--emit-run-anyway notes/data/pinned-<pin>-run-anyway.txt
                           [--accept-baseline-drift]]

<run-outdir> is what scripts/run_jax_tests.py wrote (run.json, selection.txt,
per test file a .log and an .outcomes.json, summary.csv).  The pin -- which
tests tree, which whitelist -- has ONE source: run_jax_tests.PIN_DIR (today
"jax-v0.12.1"); the default whitelist is notes/data/pinned-<version>-
failures.txt derived from it, its per-file baseline the sibling
pinned-<version>-counts.csv.  Outside --smoke the run must BE that pin: its
tests_prefix PIN_DIR/tests and its jax and jaxlib both the pinned version
(which the checkout's own jax/version.py must state too); a whitelist keyed
on another tree's prefix is refused (INCOMPLETE).  Outside --smoke the
REFERENCE is the pin's too (fix round 4): --whitelist and --counts, as
resolved paths, must be DEFAULT_WHITELIST and its sibling csv -- a judgment
against any other file (an older same-pin copy, a dry run's) is INCOMPLETE,
and the report prints both full paths.  Fix round 5: and by CONTENT -- both
files must be tracked in the git tree this script lives in and
byte-identical to HEAD's blobs (plugin_identity.tracked_unmodified, the
helper the texmo and model steps use), else INCOMPLETE; their sha256, git
blob and the HEAD commit go into the json record ("references") and the
report, and summary.py requires them.  (A dry run of the tooling from a
worktree whose pair is staged but not committed therefore reads INCOMPLETE
outside --smoke -- deliberately: the index is not an audit trail.  The
self-test commits each case's pair in its gate root, a git repository.)
Each pytest process's own loader stamp (mj_outcomes) must be the
identity's loader hash, else that file is INCOMPLETE.

Two independent sources per file, required to agree: pytest's own text
(final summary line + -rfE short summary, parsed by run_jax_tests.
parse_pytest_output) and the per-id reports of the mj_outcomes observer
plugin (exact node ids -- ids contain spaces -- and the PASSED ids).

TESTS, NOT REPORTS (fix round 3).  A test with ANY failed subtest -- the
unittest `self.subTest` jax uses (its parent's own report says PASSED and
pytest prints only "SUBFAILED ... <id>") as well as the pytest `subtests`
fixture -- is a FAILED test keyed by its PARENT node id: whitelisted,
judged and listed by that id, and FIXED only when the parent PASSED with no
failed subtest.  pytest's report counts still reconcile exactly with the
outcomes record (a parent that passed with one failed subtest is 1 passed +
1 failed on both sides); coverage and the baseline use TEST-level counts
(run_jax_tests.load_outcomes test_counts), which subtest multiplicity does
not move.
SUBTEST COVERAGE (fix round 4).  A test whose subTest iterations turn into
skips stays "passed" at test level, so the baseline also carries the file's
subtest reports: sub_executed (passed + failed + xfailed subtests) and
sub_skipped.  Fewer executed subtests than the baseline row is COVERAGE
LOST; a different sub_skipped with no fewer executed is BASELINE DRIFT; a
baseline row without the two columns is BASELINE DRIFT (regenerate with
--accept-baseline-drift).  A whitelisted test that no longer fails but has a
SKIPPED subtest is not FIXED: its failing iteration may be the one skipped
(coverage lost, like a whitelisted failure that is now skipped).

Whitelist entries.  One per line: a node id (expected FAILED) or
"ERROR <id>" (expected setup/teardown/collection error); after "#" the
CLASS and reason ("<class> [<triage class>]: <reason>").  The class is
the annotation's first word, from a CLOSED vocabulary (fix round 4; exact,
case-sensitive):
  * VETTED_CLASSES below (f64-policy, harness, ...) -- a vetted known
    failure;
  * "ACCEPTED-REGRESSION: <where Oleg's sign-off is recorded>" carries a
    KNOWN regression into a release -- a human act; if its test fails the
    status is REGRESSION-ACCEPTED (never PASS), the ids printed;
  * UNCLASSIFIED, or no annotation: UNVETTED -- if its test fails (errors)
    the verdict is REGRESSION, listed under its own heading;
  * anything else -- a near-miss ("ACCEPTED_REGRESSION", "Accepted-
    Regression", "ACCEPTED-REGRESSION" without ": <where>", "UNCLASIFIED",
    "[UNCLASSIFIED]", "?") -- is MALFORMED: unvetted when its test fails
    (REGRESSION), and an unresolved whitelist (INCOMPLETE) in any case, so
    one mistyped character can neither pass a regression silently nor hide
    a sign-off from the report.
A duplicate entry, or an "ERROR <id>" whose test now FAILS without
erroring, is an unresolved entry (INCOMPLETE).

Verdict (release rule 2: never PASS over a regression):

  REGRESSION  * a FAILED test that is not whitelisted, or an ERROR node not
                whitelisted as "ERROR <id>";
              * an UNVETTED (UNCLASSIFIED / unclassed) entry whose test fails
                or errors;
              * COVERAGE LOST: a file executes fewer TESTS (passed + failed +
                xfailed + xpassed, test-level) than its baseline row, e.g.
                tests turned into skips or a file that collects nothing; or a
                whitelisted failure that is now skipped rather than passing.
                (Measured: per-file executed counts are identical across the
                m12/m14/m15/m16 runs of different binaries except one id that
                went skipped -> passed, so the tolerance is 0.)
  INCOMPLETE  the run cannot vouch for itself: a selected file without a
              log or outcomes record, a log without pytest's final line
              (crash, timeout, truncation), a negative/internal-error exit,
              the text and the outcomes plugin disagreeing (counts, FAILED /
              ERROR ids, SUBFAILED lines), summary.csv missing or disagreeing
              with the logs, outside --smoke: a selection that differs from
              the pinned tree's (filtered or stale run), --jobs != 1, a
              tests_prefix or jax/jaxlib that is not the pin's, a whitelist
              or baseline that is not the pin's own file; release rule
              1 (no METALJAX_PLUGIN_PATH; the plugin's MLX runtime/metallib
              not resolved inside its frozen bundle, the binary or the
              metaljax Python loader changed during the run or not the
              identity the gate pinned; an environment with a refused
              variable -- plugin_identity.refused_env, smoke-aware -- or none
              recorded); whitelist entries that name no test, duplicates,
              MALFORMED classes, ERROR entries for tests that fail; BASELINE
              DRIFT: a file whose collected count (or skipped-subtest count)
              differs from its baseline row while executing no fewer tests
              (subtests), a file without a row, a row without the subtest
              columns, or no baseline; a run whose preflight.txt (the
              runner's missing-optional-dependencies record) names a package
              the baseline was made with -- a selected file that is a
              collection error without it (run_jax_tests.
              OPTIONAL_DEPS_COLLECT) collected tests in its baseline row --
              which reads INCOMPLETE, naming the package, even over new
              failures (as a whitelist of another tree does).  INCOMPLETE is
              never PASS.
  REGRESSION-ACCEPTED  none of the above, and some failing test is
              whitelisted "ACCEPTED-REGRESSION: <sign-off>" -- its own
              status and exit code; the report names every such id.
  PASS        none of the above.

RUN-ANYWAY PASS (2026-11-30; run_jax_tests.py header).  With the pin's list
(--run-anyway, default notes/data/pinned-<pin>-run-anyway.txt, its baseline
the sibling -run-anyway-counts.csv; another file only with --smoke, both
committed like the pair) the second pass is judged as strictly as the
normal one, and folded into the step's status, headline and
accepted_regressions:
  REGRESSION  a listed id that fails, or errors (setup, teardown or
              collection), and is not whitelisted with a vetted class
              (UNCLASSIFIED / MALFORMED: unvetted); a listed id not
              collected, or collected and skipped; a listed file executing
              fewer tests or subtests than its baseline row.
  INCOMPLETE  a selected listed file without its log, outcomes, gates
              record or csv row (or with records that disagree); the run's
              list sha256 not this list's; a malformed, duplicate or
              foreign entry; a listed file outside a non-smoke selection;
              an id the normal pass now runs; one that touched no metal
              device, or ran something on the CPU device of its own; one
              the probe cannot vouch for (probe errors, or CPU work with no
              recorded origin); the plugin's record not matching the pass
              (patch error, another id list, an admission or a test for an
              unlisted id); baseline drift, a missing baseline or row, stale
              rows; a run that made the pass judged without a list.
  REGRESSION-ACCEPTED  a listed id failing under ACCEPTED-REGRESSION.
The helper table (--helpers, default notes/data/pinned-<pin>-test-helpers.tsv)
must match the run's "helpers" record, else INCOMPLETE.  No list and no
table, or a smoke run selecting no listed file: exactly the verdict and
output without this feature.  --emit-run-anyway regenerates the list and its
baseline (drops: ids gone, run upstream, without metal, with their own CPU
work; refuses everything else the gate would flag, drift unless
--accept-baseline-drift, recorded in the csv).

FIXED -- a whitelisted FAILED id whose own report is PASSED (or XPASS) with no
failed AND no skipped subtest, a whitelisted "ERROR <id>" that ran without an error, a
whitelisted collection error whose file now collects -- never fails the
gate: listed for removal from the whitelist when Oleg approves the release.
Ids of incomplete files are reported as unverified, never as fixed.

Exit: 0 PASS, 1 REGRESSION, 3 INCOMPLETE, 4 REGRESSION-ACCEPTED,
2 harness/usage error or a refused --emit-whitelist / --emit-run-anyway.

--emit-whitelist NEW.txt regenerates the whitelist (annotations carried over
by id) AND its per-file baseline (<stem minus -failures>-counts.csv, test-
level counts) from this run -- at the gate, from the release binary's full
run (release rule 1).  It NEVER turns a regression into a pass: it REFUSES
(exit 2, writes nothing) a --smoke run, a run that is itself incomplete,
and any run whose verdict against the current whitelist + baseline is
REGRESSION or INCOMPLETE.  NEW.txt must BE the whitelist the run was
judged against (fix round 4: --emit-whitelist == --whitelist == the pin's
DEFAULT_WHITELIST, --counts its sibling) -- judging against one pair and
writing another laundered a new failure through an older same-pin copy and
wrote a lowered executed count without a record.  So regeneration only
removes FIXED ids (fix round 5: an entry that is not FIXED -- e.g. its test,
or its failing subtest iteration, is now skipped -- stays with its
annotation, tagged "[SKIPPED-ACCEPTED <date>: ...]" so that its skip --
the drop --accept-coverage-drop accepted -- is not coverage lost again;
every removed entry is printed "REMOVED <id>: <why>", every kept skipped
one "KEPT") and raises counts.  Two explicit, recorded exceptions: --accept-coverage-drop FILE
(repeatable) lets the new baseline keep FILE's lower executed count when
that drop is the run's only regression (the csv and the report say so), and
--accept-baseline-drift lets it absorb collected-count drift (the run's only
incompleteness).  A successful emit exits 0.
--bootstrap (a pin move) writes every failing/erroring id of a complete
run to NEW.txt = the pin's DEFAULT_WHITELIST, and is REFUSED when that file
or its baseline csv already exists, whatever --whitelist names; --previous
must be an OLDER pin's whitelist (no id keyed on this run's prefix).  A
class is carried over from it by the id below "<checkout>/tests/" or the
entry is written UNCLASSIFIED -- so a bootstrapped whitelist cannot PASS
until a human has classed every entry; the carried classes are printed as
reviewed by nobody for this tree.
scripts/release/gatetools_test.py is the self-test of these rules
(synthetic tree, real pytest processes, no GPU).
"""

import argparse
import csv
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("run_jax_tests", ROOT / "scripts" / "run_jax_tests.py")
PI = _load("plugin_identity", ROOT / "scripts" / "release" /
           "plugin_identity.py")
PIN_VERSION = R.PIN_DIR.removeprefix("jax-v")
DEFAULT_WHITELIST = ROOT / "notes" / "data" / f"pinned-{PIN_VERSION}-failures.txt"
# the run-anyway list (its baseline: ra_counts_path_for) and the helper
# table, derived from the same pin (run_jax_tests.DEFAULT_*)
DEFAULT_RUN_ANYWAY = R.DEFAULT_RUN_ANYWAY
DEFAULT_HELPERS = R.DEFAULT_HELPERS

EXIT = {"PASS": 0, "REGRESSION": 1, "INCOMPLETE": 3,
        "REGRESSION-ACCEPTED": 4}
COUNT_FIELDS = R.TEST_COUNT_FIELDS
SUB_FIELDS = R.SUB_COUNT_FIELDS
ACCEPTED = "ACCEPTED-REGRESSION"
DROP_TAG = "# ACCEPTED-COVERAGE-DROP"
# (fix round 5) the annotation suffix --emit-whitelist --accept-coverage-drop
# gives a whitelisted entry that no longer fails but is SKIPPED: it is kept
# (unverified, not fixed), and its skip is the accepted drop, not a new one
SKIP_ACCEPTED = "[SKIPPED-ACCEPTED"
# The closed class vocabulary of a whitelist entry (its annotation's first
# word).  Adding a class is an edit here, reviewed like any other.
VETTED_CLASSES = (
    "f64-policy", "export-platform-allowlist", "harness", "CPU-also-fails",
    "PJRT-surface", "better-than-reference", "environment",
    "registration-artifact", "numerics/FD-reference", "jax-side-allowlist",
    "denormals", "tracked-open")
CLASS_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9/_.-]*(?=$|[\s:\[,(])")


def counts_path_for(whitelist):
    p = Path(whitelist)
    stem = p.name.removesuffix(".txt").removesuffix("-failures")
    return p.with_name(f"{stem}-counts.csv")


def ra_counts_path_for(ra_list):
    """pinned-<pin>-run-anyway.txt -> pinned-<pin>-run-anyway-counts.csv"""
    p = Path(ra_list)
    return p.with_name(p.name.removesuffix(".txt") + "-counts.csv")


def entry_class(note):
    """annotation -> (kind, detail): kind is "CLASSED" (a VETTED_CLASSES
    word), ACCEPTED ("ACCEPTED-REGRESSION: <where>", detail = where),
    "UNCLASSIFIED" (the word, or no annotation) or "MALFORMED" (anything
    else, detail = why).  Exact and case-sensitive: a near-miss is never
    vetted and never a sign-off."""
    n = (note or "").strip()
    if not n:
        return "UNCLASSIFIED", None
    m = CLASS_TOKEN.match(n)
    word = m.group(0) if m else None
    if word == "UNCLASSIFIED":
        return "UNCLASSIFIED", None
    if word == ACCEPTED:
        rest = n[len(ACCEPTED):].lstrip()
        if rest.startswith(":") and rest[1:].strip():
            return ACCEPTED, rest[1:].strip()
        return "MALFORMED", (f"{ACCEPTED} without ': <where Oleg's sign-off "
                             f"is recorded>'")
    if word in VETTED_CLASSES:
        return "CLASSED", n
    return "MALFORMED", (f"unknown class {(word or n[:24])!r} (classes: "
                         f"{', '.join(VETTED_CLASSES)}, {ACCEPTED}: <where>, "
                         f"UNCLASSIFIED)")


def load_whitelist(path):
    """-> dict: fails / errs (id sets), notes {key: annotation} with key = id
    or 'ERROR id', header (comment lines), dups (keys listed twice)."""
    fails, errs, notes, header, dups = set(), set(), {}, [], []
    for raw in Path(path).read_text().splitlines():
        line, _, note = raw.partition("#")
        line = line.strip()
        if not line:
            if raw.strip().startswith("#"):
                header.append(raw)
            continue
        if line.startswith("ERROR "):
            nid = line[6:].strip()
            key, bucket = "ERROR " + nid, errs
        else:
            nid = key = line
            bucket = fails
        if key in notes:
            dups.append(key)
        bucket.add(nid)
        notes[key] = note.strip()
    return {"fails": fails, "errs": errs, "notes": notes, "header": header,
            "dups": dups}


def load_counts(path):
    """baseline csv -> ({file: {field: int}}, accepted-drop comment lines)
    (None, []) when absent."""
    p = Path(path)
    if not p.exists():
        return None, []
    out, drops = {}, []
    with open(p) as f:
        lines = f.readlines()
    drops = [l.rstrip("\n") for l in lines if l.startswith(DROP_TAG)]
    for r in csv.DictReader(l for l in lines if not l.startswith("#")):
        out[r["file"]] = {k: int(r[k]) for k in COUNT_FIELDS
                          if r.get(k) not in (None, "")}
    return out, drops


def file_counts(c):
    """pytest report counts -> the baseline fields (only a fallback when a
    file has no outcomes record -- such a file is INCOMPLETE anyway)."""
    executed = c["passed"] + c["failed"] + c["xfailed"] + c["xpassed"]
    return {"collected": executed + c["skipped"], "executed": executed,
            **{k: c[k] for k in ("passed", "failed", "skipped", "errors",
                                 "xfailed", "xpassed")},
            "sub_executed": c["subtests_passed"], "sub_skipped": 0}


def file_of(nid):
    return nid.split("::")[0]


def rel_id(nid):
    """'jax-v<pin>/tests/a_test.py::T::t' -> 'a_test.py::T::t'."""
    return nid.split("/tests/", 1)[1] if "/tests/" in nid else nid


def by_file(ids):
    out = {}
    for i in sorted(ids):
        out.setdefault(file_of(i), []).append(i)
    return out


def pinned_checkout_version(tests_dir):
    """`_version` of the checkout's jax/version.py, or None."""
    try:
        text = (Path(tests_dir).parent / "jax" / "version.py").read_text()
    except OSError:
        return None
    m = re.search(r'^_version\s*=\s*"([^"]+)"', text, re.M)
    return m.group(1) if m else None


def check_identity(meta, inc, smoke=False):
    """Release rule 1 on run.json: the binary, the loader, the environment."""
    env = meta.get("env")
    if env is None:
        inc.append("run.json records no environment: METALJAX_*/MLX_* knobs "
                   "of the run are unknown (release rule 1)")
    else:
        inc.extend(f"run environment: {p}"
                   for p in PI.refused_env(env, smoke=smoke, pytest=True))
    if not meta.get("metaljax_plugin_path"):
        inc.append("METALJAX_PLUGIN_PATH was not set for the run: the "
                   "measured binary is unknown (release rule 1)")
        return
    if not meta.get("metaljax_plugin_sha256"):
        inc.append(f"METALJAX_PLUGIN_PATH {meta['metaljax_plugin_path']} "
                   f"did not exist when the run started")
    want_sha = os.environ.get("METALJAX_PLUGIN_SHA256")
    if want_sha and meta.get("metaljax_plugin_sha256") != want_sha:
        inc.append(f"run measured plugin sha256 "
                   f"{meta.get('metaljax_plugin_sha256')}, gate expected "
                   f"{want_sha}")
    start, end = meta.get("plugin_identity"), meta.get("plugin_identity_end")
    if not start or not start.get("identity"):
        inc.append("run.json has no plugin identity (the MLX runtime the "
                   "plugin loaded is unknown; release rule 1)")
        return
    for p in start.get("problems") or []:
        inc.append(f"measured binary: {p}")
    if not (start.get("python") or {}).get("digest"):
        inc.append("run.json's identity has no Python part: the metaljax "
                   "loader the run imported is unknown")
    if not end:
        inc.append("run.json has no end-of-run plugin identity")
    else:
        for p in end.get("problems") or []:
            inc.append(f"measured binary at the end of the run: {p}")
        if end.get("identity") != start["identity"]:
            inc.append(f"the measured binary or loader changed during the "
                       f"run: identity {start['identity'][:16]} -> "
                       f"{(end.get('identity') or '?')[:16]}")
    want = os.environ.get("METALJAX_GATE_IDENTITY")
    if want and start["identity"] != want:
        inc.append(f"run measured identity {start['identity'][:16]}, the "
                   f"gate pinned {want[:16]} (gatelib.sh)")


def check_pin(meta, inc):
    """Outside --smoke: the run is the pinned tree on the pinned jax."""
    want_prefix = f"{R.PIN_DIR}/tests"
    if meta.get("tests_prefix") != want_prefix:
        inc.append(f"run's tests tree is {meta.get('tests_prefix')!r}, not "
                   f"the pinned {want_prefix!r}")
    vers = meta.get("versions") or []
    if len(vers) < 2 or vers[0] != PIN_VERSION or vers[1] != PIN_VERSION:
        inc.append(f"run's jax/jaxlib are {vers[:2]}, not the pinned "
                   f"{PIN_VERSION} (interpreter {meta.get('python')})")
    cv = pinned_checkout_version(meta.get("tests_dir", ""))
    if cv != PIN_VERSION:
        inc.append(f"the checkout's jax/version.py says {cv!r}, the pin "
                   f"{R.PIN_DIR} says {PIN_VERSION!r}")


def analyse_file(log, outcomes, row, have_csv, prefix, want_loader):
    """One pytest process's records: its log (pytest's own text) and its
    mj_outcomes record, cross-checked, plus its summary csv row.  ->
    (problems, data) with data None when there is no log; data = {c (report
    counts), tc (test-level counts), failed, errors, rc, p (parsed text), o
    (load_outcomes or None)}."""
    problems = []
    if not log.exists():
        return problems, None
    p = R.parse_pytest_output(log.read_text(errors="replace"))
    c = p["counts"]
    o = R.load_outcomes(outcomes)
    rc = int(row["rc"]) if row and row.get("rc") not in (None, "") else None
    if not p["complete"]:
        problems.append("no pytest final line (crash, timeout or "
                        "truncated log)")
    if p["unknown"]:
        problems.append(f"unknown count words {p['unknown']}")
    if row is None:
        if have_csv:
            problems.append("missing from summary.csv")
    else:
        for k in R.COLUMNS:
            if k in row and int(row[k]) != c[k]:
                problems.append(f"summary.csv {k}={row[k]} but the log "
                                f"says {c[k]}")
    if rc is not None:
        if rc < 0:
            problems.append(f"rc={rc} (timeout or signal)")
        elif rc in (3, 4):
            problems.append(f"rc={rc} (pytest internal/usage error)")
        elif rc == 2 and c["errors"] == 0:
            problems.append("rc=2 (interrupted) without a collection "
                            "error")
    n_fail_lines = len(p["failed_ids"]) + p["n_subfailed"]
    if n_fail_lines != c["failed"]:
        problems.append(f"pytest counted {c['failed']} failed but "
                        f"listed {n_fail_lines}")
    if len(p["error_ids"]) != c["errors"]:
        problems.append(f"pytest counted {c['errors']} errors but "
                        f"listed {len(p['error_ids'])}")
    # the second source: exact ids and counts from the outcomes plugin
    if o is None:
        problems.append("no per-id outcomes record (.outcomes.json): "
                        "PASSED ids and exact failing ids unknown")
        failed, errors = set(p["failed_ids"]), set(p["error_ids"])
        tc = file_counts(c)
    else:
        # report counts: pytest's final line counts every report,
        # subtest reports included -- so does the record
        for k in ("passed", "failed", "skipped", "errors", "xfailed",
                  "xpassed", "subtests_passed"):
            if o["counts"][k] != c[k]:
                problems.append(f"outcomes plugin counts {k}="
                                f"{o['counts'][k]}, pytest's final line "
                                f"{c[k]}")
        if set(p["failed_ids"]) != o["failed_reports"]:
            d1 = sorted(set(p["failed_ids"]) - o["failed_reports"])
            d2 = sorted(o["failed_reports"] - set(p["failed_ids"]))
            problems.append(f"FAILED ids parsed from the log differ from "
                            f"the outcomes plugin's: log-only {d1[:2]}, "
                            f"plugin-only {d2[:2]}")
        # SUBFAILED lines <-> the plugin's failed subtest reports, by
        # parent id (each line names exactly one such parent)
        sub = o["subfailed"]
        named = {i: 0 for i in sub}
        for line in p["subfailed_lines"]:
            hits = [i for i in sub if R.subfailed_line_names(line, i)]
            if len(hits) != 1:
                problems.append(f"SUBFAILED line names {len(hits)} of the "
                                f"plugin's subtest-failed tests: "
                                f"{line[:120]!r}")
                continue
            named[hits[0]] += 1
        off = {i: (n, sub[i]) for i, n in named.items() if n != sub[i]}
        if off:
            problems.append(f"SUBFAILED lines per test differ from the "
                            f"outcomes plugin's failed subtest reports: "
                            f"{sorted(off.items())[:2]}")
        problems.extend(PI.loader_problems(
            o.get("loader"), want_loader, "the pytest process"))
        failed, errors = o["failed"], o["errors"]
        if set(p["error_ids"]) != errors:
            d1 = sorted(set(p["error_ids"]) - errors)
            d2 = sorted(errors - set(p["error_ids"]))
            problems.append(f"ERROR ids parsed from the log differ from "
                            f"the outcomes plugin's: log-only {d1[:2]}, "
                            f"plugin-only {d2[:2]}")
        tc = o["test_counts"]
    bad_ids = [i for i in failed | errors
               if not i.startswith(prefix + "/")]
    if bad_ids:
        problems.append(f"{len(bad_ids)} id(s) outside {prefix}/: "
                        f"{bad_ids[:2]}")
    return problems, {"c": c, "tc": tc, "failed": failed, "errors": errors,
                      "rc": rc, "p": p, "o": o}


def analyse(outdir, smoke):
    """Parse a run directory.  -> dict (never raises on bad runs)."""
    outdir = Path(outdir)
    a = {"incomplete": [], "failures": set(), "errors": set(),
         "files": [], "complete_files": set(), "rows": [], "meta": {},
         "ran": {}, "collect": {}, "subfailed": {}, "subskipped": {},
         "tests": {}, "preflight_missing": R.preflight_missing(outdir)}
    inc = a["incomplete"]
    meta_p = outdir / "run.json"
    if not meta_p.exists():
        inc.append("no run.json: not a run of the current "
                   "scripts/run_jax_tests.py")
        return a
    meta = a["meta"] = json.loads(meta_p.read_text())
    prefix = meta.get("tests_prefix", "")
    a["prefix"] = prefix
    sel_p = outdir / "selection.txt"
    if not sel_p.exists():
        inc.append("no selection.txt")
        return a
    selection = [l.strip() for l in sel_p.read_text().splitlines() if l.strip()]
    a["files"] = selection
    check_identity(meta, inc, smoke)
    # fix round 5: the loader each pytest process RAN (mj_outcomes' stamp,
    # taken inside that process) must be the identity's
    want_loader = PI.loader_sha256(meta.get("plugin_identity"))
    a["want_loader"] = want_loader

    if not smoke:
        check_pin(meta, inc)
        if meta.get("jobs") != 1:
            inc.append(f"run used --jobs {meta.get('jobs')}: parallel runs "
                       f"under-report failures; a gate run is --jobs 1")
        if meta.get("filter"):
            inc.append(f"run was filtered (--filter {meta['filter']!r})")
        tdir = Path(meta.get("tests_dir", ""))
        if tdir.is_dir():
            try:
                expected = [str(p) for p in R.select_files(tdir)]
            except SystemExit as e:
                expected = None
                inc.append(str(e))
            if expected is not None and expected != selection:
                miss = sorted(set(expected) - set(selection))
                extra = sorted(set(selection) - set(expected))
                inc.append(f"selection differs from the pinned tree's: "
                           f"{len(miss)} file(s) not run {miss[:5]}, "
                           f"{len(extra)} unexpected {extra[:5]}")
        else:
            inc.append(f"tests tree {tdir} not found: cannot verify the "
                       f"selection")

    csv_rows = {}
    csv_p = outdir / "summary.csv"
    if not csv_p.exists():
        inc.append("no summary.csv: the runner did not finish")
    else:
        with open(csv_p) as f:
            for r in csv.DictReader(f):
                csv_rows[r["file"]] = r

    for rel in selection:
        row = csv_rows.get(rel)
        problems, d = analyse_file(outdir / R.log_name(rel),
                                   outdir / R.outcomes_name(rel), row,
                                   bool(csv_rows), prefix, want_loader)
        if d is None:
            inc.append(f"{rel}: no log (file never ran)")
            continue
        o = d["o"]
        if o is not None:
            a["ran"].update(o["ids"])
            a["collect"].update(o["collect"])
            a["subfailed"].update(o["subfailed"])
            a["subskipped"].update(o.get("subskipped") or {})
            a["tests"].update(o["tests"])
        a["failures"].update(d["failed"])
        a["errors"].update(d["errors"])
        a["rows"].append({"file": rel, **d["c"], "rc": d["rc"], "tc": d["tc"],
                          "seconds": float(row["seconds"]) if row else None,
                          "complete": not problems})
        if problems:
            inc.extend(f"{rel}: {x}" for x in problems)
        else:
            a["complete_files"].add(rel)
    return a


def coverage(a, baseline, smoke):
    """Per-file TEST-level counts against the baseline.
    -> (lost {file: text}, drift [text], inc [text])."""
    lost, drift, inc = {}, [], []
    if baseline is None:
        inc.append("no per-file baseline (pinned-<pin>-counts.csv): "
                   "coverage cannot be checked")
        return lost, drift, inc
    for r in a["rows"]:
        if r["file"] not in a["complete_files"]:
            continue
        now = r["tc"]
        base = baseline.get(r["file"])
        if base is None:
            inc.append(f"{r['file']}: no baseline row")
            continue
        has_sub = all(k in base for k in SUB_FIELDS)
        if now["executed"] < base["executed"]:
            lost[r["file"]] = (
                f"{r['file']}: executed {now['executed']} tests, baseline "
                f"{base['executed']} ({now['skipped']} skipped vs "
                f"{base['skipped']}, collected {now['collected']} vs "
                f"{base['collected']})")
        elif has_sub and now["sub_executed"] < base["sub_executed"]:
            lost[r["file"]] = (
                f"{r['file']}: executed {now['sub_executed']} SUBTESTS, "
                f"baseline {base['sub_executed']} ({now['sub_skipped']} "
                f"skipped subtests vs {base['sub_skipped']}; tests executed "
                f"{now['executed']} vs {base['executed']})")
        elif now["collected"] != base["collected"]:
            drift.append(f"{r['file']}: collected {now['collected']} tests, "
                         f"baseline {base['collected']} (executed "
                         f"{now['executed']} vs {base['executed']}; different "
                         f"tree or environment -- BASELINE DRIFT)")
        elif not has_sub:
            drift.append(f"{r['file']}: its baseline row has no subtest "
                         f"columns ({', '.join(SUB_FIELDS)}; a pre-round-4 "
                         f"baseline) -- BASELINE DRIFT")
        elif now["sub_skipped"] != base["sub_skipped"]:
            drift.append(f"{r['file']}: {now['sub_skipped']} skipped "
                         f"subtests, baseline {base['sub_skipped']} (executed "
                         f"subtests {now['sub_executed']} vs "
                         f"{base['sub_executed']}) -- BASELINE DRIFT")
    if not smoke:
        missing = sorted(set(baseline) - set(a["files"]))
        if missing:
            inc.append(f"{len(missing)} baseline file(s) not in the run's "
                       f"selection (e.g. {missing[0]})")
    return lost, drift, inc


def env_missing(a, baseline):
    """Optional packages the run's preflight names missing although the
    baseline was made WITH them: a selected file that is a collection error
    without the package (run_jax_tests.OPTIONAL_DEPS_COLLECT) has a baseline
    row that collected tests.  -> [(package, [(file, collected)])].  Such a
    run measured another environment, not the binary: INCOMPLETE, never a
    REGRESSION of new collection errors and lost coverage."""
    out = []
    if not baseline:
        return out
    sel = set(a.get("files") or ())
    for pkg in a.get("preflight_missing") or ():
        hits = [(f, baseline[f].get("collected", 0))
                for f in R.OPTIONAL_DEPS_COLLECT.get(pkg, ())
                if f in sel and f in baseline
                and baseline[f].get("collected", 0) > 0]
        if hits:
            out.append((pkg, hits))
    return out


def judge(a, wl, baseline, smoke, collected=None, ra_ids=frozenset()):
    """The verdict of analysed run `a` against whitelist `wl` (load_whitelist)
    and `baseline` (load_counts()[0]).  -> dict (see main)."""
    inc = list(a["incomplete"])
    prefix = a.get("prefix") or f"{R.PIN_DIR}/tests"
    wl_fail, wl_err, notes = wl["fails"], wl["errs"], wl["notes"]
    wl_all = wl_fail | wl_err
    foreign = sorted(i for i in wl_all if not i.startswith(prefix + "/"))
    if foreign:
        inc.append(f"whitelist has {len(foreign)} id(s) outside {prefix}/ "
                   f"(e.g. {foreign[0]}): wrong pin?")
    # (a whitelist of another tree already makes the comparison
    # meaningless; its report stays what it was)
    missing_env = [] if foreign else env_missing(a, baseline)
    for pkg, hits in missing_env:
        inc.append(
            f"the run's interpreter lacks {pkg} (preflight.txt), which the "
            f"pin's baseline was made with: "
            + ", ".join(f"{f} collected {n}" for f, n in hits)
            + f" -- install {pkg} in the step interpreter and re-run")
    if wl["dups"]:
        inc.append(f"whitelist lists {len(wl['dups'])} entr(y/ies) twice "
                   f"(e.g. {wl['dups'][0]!r}): an unresolved whitelist")

    selected = {f"{prefix}/{f}" for f in a["files"]}
    complete = {f"{prefix}/{f}" for f in a["complete_files"]}
    in_sel = lambda i: file_of(i) in selected
    out_of_scope = sorted(i for i in wl_all if not in_sel(i))
    if out_of_scope and not smoke and not foreign:
        inc.append(f"{len(out_of_scope)} whitelisted id(s) in files outside "
                   f"the run's selection (e.g. {out_of_scope[0]})")

    # whitelist ids must name real tests: among the ids that ran in their
    # (complete) file, and in --collected when given.  Collection-error
    # entries are file ids.
    ran, collect = a["ran"], a["collect"]
    is_file_id = lambda i: "::" not in i
    # (fix round 5) only an ERROR entry may be a file id (a collection
    # error); a FAILED entry that is a file id can never match a failure
    unresolved = sorted(
        i for i in wl_all
        if in_sel(i) and file_of(i) in complete
        and not ((is_file_id(i) and i in wl_err) or i in ran))
    if collected is not None:
        unresolved = sorted(set(unresolved) | {
            i for i in wl_all if not (is_file_id(i) and i in wl_err)
            and i not in collected})
    if unresolved:
        inc.append(f"{len(unresolved)} whitelist id(s) name no test that ran"
                   f"{' or was collected' if collected is not None else ''} "
                   f"(e.g. {unresolved[0]!r}): a truncated or stale whitelist")

    failures, errors = a["failures"], a["errors"]
    new_fail = sorted(failures - wl_fail)
    new_err = sorted(errors - wl_err)
    fixed_fail, skipped_now, sub_skipped_now = [], [], {}
    subskipped = a.get("subskipped") or {}
    for i in sorted(wl_fail - failures):
        if not (in_sel(i) and file_of(i) in complete and i in ran):
            continue
        if i in ra_ids:
            continue             # skipped upstream by design: judged by the
                                 # run-anyway pass (judge_run_anyway)
        cats = ran[i]
        if cats & {"failed", "error"}:
            continue
        if subskipped.get(i):
            # no failure, but a subtest SKIPPED: the iteration that failed
            # may be the one now skipped -- not verified fixed
            skipped_now.append(i)
            sub_skipped_now[i] = subskipped[i]
        elif cats & {"passed", "xpassed"}:
            fixed_fail.append(i)
        else:
            skipped_now.append(i)          # skipped / xfailed: not a fix
    fixed_err, bogus_err = [], []
    for i in sorted(wl_err - errors):
        if not (in_sel(i) and file_of(i) in complete):
            continue
        if i in ra_ids:
            continue             # skipped upstream by design: an 'ERROR
                                 # <listed id>' is judged by the run-anyway
                                 # pass, never FIXED by the normal pass's skip
        if i in failures:
            bogus_err.append(i)            # it fails, it does not error
        elif is_file_id(i):
            if collect.get(i) != "error":
                fixed_err.append(i)
        elif i in ran and "error" not in ran[i]:
            fixed_err.append(i)
    if bogus_err:
        inc.append(f"{len(bogus_err)} 'ERROR <id>' entr(y/ies) whose test now "
                   f"FAILS without erroring (e.g. {bogus_err[0]!r}): a wrong "
                   f"or duplicated entry -- an unresolved whitelist")
    verified = set(fixed_fail) | set(fixed_err) | set(skipped_now)
    unverified = sorted(i for i in wl_all - failures - errors - verified
                        if in_sel(i) and file_of(i) not in complete)
    still_fail = failures & wl_fail
    still_err = errors & wl_err
    still = still_fail | still_err

    # classes of the entries whose tests still fail / error
    unvetted, accepted = [], []
    for key in sorted(still_fail) + [f"ERROR {i}" for i in sorted(still_err)]:
        kind, detail = entry_class(notes.get(key))
        if kind in ("UNCLASSIFIED", "MALFORMED"):
            unvetted.append(key)
        elif kind == ACCEPTED:
            accepted.append((key, detail))
    # a malformed class is an unresolved whitelist whether or not its test
    # fails today (a mistyped sign-off must not wait for a failure to show)
    malformed = sorted((k, entry_class(n)[1]) for k, n in notes.items()
                       if entry_class(n)[0] == "MALFORMED")
    if malformed:
        inc.append(f"{len(malformed)} whitelist entr(y/ies) with a MALFORMED "
                   f"class (e.g. {malformed[0][0]!r}: {malformed[0][1]}): an "
                   f"unresolved whitelist")

    lost, drift, cov_inc = coverage(a, baseline, smoke)
    inc.extend(cov_inc)
    skip_accepted = [i for i in skipped_now
                     if SKIP_ACCEPTED in (notes.get(i) or "")]
    lost_items = list(lost.values()) + [
        (f"{i}: whitelisted failure no longer fails but "
         f"{sub_skipped_now[i]} of its subtests are SKIPPED: not verified "
         f"fixed" if i in sub_skipped_now else
         f"{i}: whitelisted failure is now SKIPPED, not passing")
        for i in skipped_now if i not in skip_accepted]

    if foreign or missing_env:
        # a whitelist for another tree, or a run without a package the
        # baseline had: the comparison itself is meaningless (every failure
        # would read "new", every pass "fixed"; the package's files collect
        # nothing)
        status = "INCOMPLETE"
    elif new_fail or new_err or lost_items or unvetted:
        status = "REGRESSION"
    elif inc or drift:
        status = "INCOMPLETE"
    elif accepted:
        status = "REGRESSION-ACCEPTED"
    else:
        status = "PASS"
    return {"status": status, "incomplete": inc, "drift": drift,
            "foreign": foreign, "missing_env": missing_env,
            "new_fail": new_fail, "new_err": new_err,
            "lost": lost, "lost_items": lost_items, "skipped_now": skipped_now,
            "unvetted": unvetted, "accepted": accepted,
            "malformed": malformed,
            "fixed_fail": fixed_fail, "fixed_err": fixed_err,
            "bogus_err": bogus_err, "unverified": unverified,
            "unresolved": unresolved, "still": still,
            "skip_accepted": skip_accepted,
            "still_fail": still_fail, "still_err": still_err,
            "out_of_scope": out_of_scope}


# ---- the run-anyway pass ------------------------------------------------

RA_EXECUTED = {"passed", "failed", "xfailed", "xpassed"}


def _ra_metal(g):
    """Did the listed test touch the metal device (mj_run_anyway's probe:
    an executable compiled for, or a transfer to, platform "metal")?"""
    g = g or {}
    return bool((g.get("compiles") or {}).get("metal")
                or (g.get("transfers") or {}).get("metal"))


def _ra_cpu_own(g):
    """Did the listed test run something on the CPU device of its own
    (mj_run_anyway's origins): a CPU compile from anywhere but a host
    callback, or a CPU transfer its own code or a DLPack import asked for?
    jax's own staging (callback operands, scan's numpy constants) is not."""
    o = (g or {}).get("origins") or {}
    comp = (o.get("compiles") or {}).get("cpu") or {}
    tran = (o.get("transfers") or {}).get("cpu") or {}
    return bool(sum(n for k, n in comp.items() if k != "callback")
                or sum(n for k, n in tran.items()
                       if k in ("test", "dlpack", "other", "unknown")))


def _ra_nested_admission(admitted):
    """A listed DECORATOR site admitted while another admission of it was
    still active (a nested second gate under the listed one's name): an
    admission marked concurrent, or -- from a record without the marker --
    the same decorator site admitted more than once.  In-body gates are an
    exact file:line, admitted each time that line runs (a loop, a helper
    called twice): never counted here."""
    deco = [x for x in admitted if x.get("kind") == "decorator"]
    if any(x.get("concurrent") for x in deco):
        return True
    unmarked = [x["site"] for x in deco if "concurrent" not in x]
    return len(set(unmarked)) < len(unmarked)


def _ra_probe_unverified(g):
    """Why the probe cannot vouch for a listed test, or None: it recorded
    errors, or a non-metal compile / transfer count exceeds the origins it
    recorded for it (missing evidence is never read as 'no CPU work')."""
    g = g or {}
    if g.get("probe_errors"):
        return f"probe errors ({g['probe_errors'][0][:120]})"
    o = g.get("origins") or {}
    for kind in ("compiles", "transfers"):
        for plat, n in (g.get(kind) or {}).items():
            if plat == "metal":
                continue
            if plat != "cpu":
                return (f"{n} {kind} on platform {plat!r}: the probe could "
                        f"not tell where that work ran -- read the call "
                        f"chain in the record's first_stack[{plat!r}], then "
                        f"either teach mj_run_anyway's probe that device "
                        f"kind or drop the id from the list")
            got = sum(((o.get(kind) or {}).get(plat) or {}).values())
            if got < n:
                return (f"{n} {kind} on {plat} but origins for {got}: the "
                        f"probe lost track of who asked")
    return None


def judge_run_anyway(a, outdir, ra, ra_path, ra_base, wl, smoke):
    """The RUN-ANYWAY pass of run `a` against the list `ra`
    (run_jax_tests.load_run_anyway) and its baseline `ra_base`.  -> None when
    the feature is off (no list or an empty one, and the run made no such
    pass: the verdict is exactly the one without this feature), else a dict
    (keys below)."""
    meta = a["meta"]
    rec = meta.get("run_anyway")
    on = ra is not None and bool(ra["ids"])
    r = {"on": on, "incomplete": [], "drift": [], "new_fail": [],
         "new_err": [], "lost": [], "unvetted": [], "accepted": [],
         "still": [], "fixed": [], "upstream_runs": [], "no_metal": [],
         "cpu_own": [],
         "unverified": [], "files": [], "rows": [], "status": {},
         "queries": {}, "complete_files": set(), "n_ids": 0,
         "list": str(ra_path), "lost_ids": {}, "list_problems": [],
         # coverage(): {file: text} kept apart from the per-id losses (the
         # emit tells them apart); inc_regen: the INCOMPLETE items a
         # regeneration of the list resolves (drops, a missing baseline)
         "cov_lost": {}, "inc_regen": [], "probe_unverified": {},
         # FIXED whitelist entries of listed ids (decided after the probe
         # checks, see the end of the file loop): FAILED ids / ERROR ids
         "fixed_err": [], "_fixed_cand": [], "_fixed_err_cand": []}
    inc = r["incomplete"]
    if not on:
        if rec and rec.get("n_ids"):
            inc.append(f"the run made a run-anyway pass over "
                       f"{rec['n_ids']} id(s) of {rec.get('list')}, but the "
                       f"reference {ra_path} lists none: a stale run or a "
                       f"removed list")
            return r
        return None
    ids_all = ra["ids"]
    r["n_ids"] = len(ids_all)
    prefix = a.get("prefix") or f"{R.PIN_DIR}/tests"
    if smoke and not any(file_of(i)[len(prefix) + 1:] in set(a["files"])
                         for i in ids_all if i.startswith(prefix + "/")):
        # a smoke run whose filter selects no listed file: the feature has
        # nothing to judge, the step reads exactly as without a list
        return None
    if ra["dups"]:
        r["list_problems"].append(f"run-anyway list lists {len(ra['dups'])} id(s) twice "
                   f"(e.g. {ra['dups'][0]!r})")
    if ra["malformed"]:
        n, t = ra["malformed"][0]
        r["list_problems"].append(f"run-anyway list has {len(ra['malformed'])} entr(y/ies) "
                   f"without a '# gate <file>:<line> <text> | <reason>' "
                   f"annotation (line {n}: {t!r})")
    foreign = sorted(i for i in ids_all if not i.startswith(prefix + "/"))
    if foreign:
        r["list_problems"].append(f"run-anyway list has {len(foreign)} id(s) outside "
                   f"{prefix}/ (e.g. {foreign[0]}): wrong pin?")
    if rec is None:
        r["list_problems"].append("run.json records no run-anyway pass: the runner ran "
                   "without this list")
    elif rec.get("sha256") != R.sha256(ra_path):
        r["list_problems"].append(f"the run's run-anyway pass used {rec.get('list')} "
                   f"(sha256 {(rec.get('sha256') or '?')[:16]}), not this "
                   f"list (sha256 {R.sha256(ra_path)[:16]})")
    inc.extend(r["list_problems"])
    by_file = {}
    for i in ids_all:
        if i.startswith(prefix + "/"):
            by_file.setdefault(i[len(prefix) + 1:].split("::")[0], []).append(i)
    ra_csv = {}
    csv_p = outdir / "run_anyway_summary.csv"
    selected = set(a["files"])
    if csv_p.exists():
        with open(csv_p) as f:
            ra_csv = {row["file"]: row for row in csv.DictReader(f)}
    elif rec is not None and any(f in selected for f in by_file):
        inc.append("no run_anyway_summary.csv: the second pass did not "
                   "finish")
    wl_fail, wl_err, notes = wl["fails"], wl["errs"], wl["notes"]
    for rel in sorted(by_file):
        ids = by_file[rel]
        if rel not in selected:
            if not smoke:
                inc.append(f"{rel}: has run-anyway ids but is not in the "
                           f"run's selection")
            continue
        r["files"].append(rel)
        problems, d = analyse_file(
            outdir / R.ra_log_name(rel), outdir / R.ra_outcomes_name(rel),
            ra_csv.get(rel), bool(ra_csv), prefix, a.get("want_loader"))
        if d is None:
            inc.append(f"{rel}: no run-anyway log (the second pass of this "
                       f"file never ran)")
            r["unverified"].extend(ids)
            continue
        try:
            g = json.loads((outdir / R.ra_gates_name(rel)).read_text())
        except (OSError, ValueError):
            g = None
            problems.append("no readable gates record (.run-anyway.gates."
                            "json): what the plugin admitted is unknown")
        o = d["o"]
        if g is not None:
            if g.get("patch_error"):
                problems.append(f"mj_run_anyway could not install its lever: "
                                f"{g['patch_error']}")
            if sorted(g.get("listed") or []) != sorted(ids):
                problems.append("the plugin was handed another id list than "
                                "this file's entries")
            stray = sorted(i for i, t in (g.get("tests") or {}).items()
                           if i not in ids and (t.get("admitted")))
            if stray:
                problems.append(f"the plugin admitted a gate for {len(stray)}"
                                f" unlisted test(s) (e.g. {stray[0]})")
            if not smoke and (g.get("probe") is not True
                              or g.get("patched") is not True):
                # without the probe the no-metal / own-CPU / probe-error
                # checks cannot run; without the lever nothing was lifted
                problems.append(f"the gates record has probe="
                                f"{g.get('probe')!r}, patched="
                                f"{g.get('patched')!r}: a gate's second pass "
                                f"runs with both")
            twice = sorted(i for i, t in (g.get("tests") or {}).items()
                           if i in ids and _ra_nested_admission(
                               t.get("admitted") or []))
            if twice:
                problems.append(f"{len(twice)} listed id(s) had one listed "
                                f"gate site admitted more than once (e.g. "
                                f"{twice[0]}): a second gate was lifted "
                                f"under the listed one's name")
        if o is not None:
            extra = sorted(set(o["tests"]) - set(ids))
            if extra:
                problems.append(f"the pass ran {len(extra)} unlisted "
                                f"test(s) (e.g. {extra[0]})")
        r["rows"].append({"file": rel, **d["c"], "tc": d["tc"],
                          "listed": len(ids), "complete": not problems})
        if problems:
            inc.extend(f"{rel} (run-anyway pass): {x}" for x in problems)
            r["unverified"].extend(ids)
            continue
        r["complete_files"].add(rel)
        tests = o["tests"]
        gt = (g or {}).get("tests") or {}
        for i in ids:
            st = tests.get(i)
            r["status"][i] = st or "not collected"
            q = (gt.get(i) or {}).get("queries") or []
            if q:
                r["queries"][i] = q
            if a["ran"].get(i, set()) & RA_EXECUTED:
                r["upstream_runs"].append(i)
            if st is None:
                gone = i not in a["ran"]
                r["lost_ids"][i] = "gone" if gone else "not collected"
                r["lost"].append(
                    f"{i}: not collected by the run-anyway pass"
                    + (" (nor by the normal pass: it no longer exists)"
                       if gone else ""))
            elif st == "skipped":
                r["lost_ids"][i] = "skipped"
                ref = (gt.get(i) or {}).get("refused") or []
                adm = (gt.get(i) or {}).get("admitted") or []
                q0 = [x for x in (gt.get(i) or {}).get("queries") or []
                      if x.get("answer") is False and
                      x.get("call", "").startswith("test_device_matches")]
                why = (f"its listed gate was admitted, another "
                       f"run_on_devices was refused ({ref[0]['site']} "
                       f"{ref[0].get('devices')})" if adm and ref else
                       "its listed gate was admitted, then it skipped for "
                       "another reason" if adm else
                       "no listed gate was admitted"
                       + (f" (refused {ref[0]['site']} "
                          f"{ref[0].get('devices')})" if ref else
                          f" (an unlisted check answered False: "
                          f"{q0[0]['call']} at {q0[0]['site']})" if q0
                          else ""))
                r["lost"].append(f"{i}: collected by the run-anyway pass "
                                 f"but not run (skipped; {why})")
            elif st in ("failed", "error"):
                key = i if st == "failed" else f"ERROR {i}"
                if (st == "failed" and i in wl_fail) or \
                        (st == "error" and i in wl_err):
                    kind, detail = entry_class(notes.get(key))
                    if kind in ("UNCLASSIFIED", "MALFORMED"):
                        r["unvetted"].append(key)
                    elif kind == ACCEPTED:
                        r["accepted"].append((key, detail))
                    else:
                        r["still"].append(key)
                else:
                    (r["new_fail"] if st == "failed" else
                     r["new_err"]).append(i)
            else:                                  # passed / xpassed / xfailed
                if i in wl_fail and st in ("passed", "xpassed") and \
                        not o["subskipped"].get(i):
                    r["_fixed_cand"].append(i)
                elif i in wl_fail:
                    # a whitelisted failure that now xfails (or passes with
                    # a skipped subtest): judge()'s skipped_now -- not
                    # verified fixed, coverage lost
                    r["lost_ids"][i] = "whitelisted failure not verified"
                    r["lost"].append(f"{i}: whitelisted failure now "
                                     f"{st}" + (" with skipped subtests"
                                                if st != "xfailed" else "")
                                     + " in the run-anyway pass: not "
                                     f"verified fixed")
                if i in wl_err and i not in d["errors"]:
                    r["_fixed_err_cand"].append(i)
                pu = _ra_probe_unverified(gt.get(i)) \
                    if (g or {}).get("probe") else None
                if pu:
                    r["probe_unverified"][i] = pu
                elif (g or {}).get("probe") and not _ra_metal(gt.get(i)):
                    r["no_metal"].append(i)
                elif (g or {}).get("probe") and _ra_cpu_own(gt.get(i)):
                    r["cpu_own"].append(i)
        # error reports (setup, teardown, collection) of this pass: a test
        # whose call passed and whose teardown errored is "passed" at test
        # level but an ERROR node all the same (judge() does this for the
        # normal pass through a["errors"]); a setup error is st == "error"
        # above and is not counted twice
        for e in sorted(d["errors"]):
            if r["status"].get(e) == "error":
                continue
            key = f"ERROR {e}"
            if e in wl_err:
                kind, detail = entry_class(notes.get(key))
                if kind in ("UNCLASSIFIED", "MALFORMED"):
                    r["unvetted"].append(key)
                elif kind == ACCEPTED:
                    r["accepted"].append((key, detail))
                else:
                    r["still"].append(key)
            else:
                r["new_err"].append(e)
    regen = r["inc_regen"]
    if r["upstream_runs"]:
        regen.append(f"{len(r['upstream_runs'])} run-anyway id(s) are no "
                     f"longer skipped upstream: the normal pass ran them "
                     f"(e.g. {r['upstream_runs'][0]}) -- drop the entries "
                     f"(--emit-run-anyway)")
    if r["no_metal"]:
        regen.append(f"{len(r['no_metal'])} run-anyway id(s) passed without "
                     f"touching the metal device (nothing compiled for or "
                     f"transferred to it; e.g. {r['no_metal'][0]}): they add "
                     f"no Metal coverage -- drop the entries")
    if r["cpu_own"]:
        regen.append(f"{len(r['cpu_own'])} run-anyway id(s) ran something "
                     f"on the CPU device of their own (a CPU computation "
                     f"outside host callbacks, or a transfer the test asked "
                     f"for; e.g. {r['cpu_own'][0]}): not a Metal test -- "
                     f"drop the entries")
    inc.extend(regen)
    if r["probe_unverified"]:
        i0, why = sorted(r["probe_unverified"].items())[0]
        inc.append(f"{len(r['probe_unverified'])} run-anyway id(s) the "
                   f"probe cannot vouch for (e.g. {i0}: {why}): where their "
                   f"work ran is unknown")
        r["unverified"].extend(sorted(r["probe_unverified"]))
    # the list's own per-file baseline, judged like the main one's
    pseudo = {"rows": r["rows"], "complete_files": r["complete_files"],
              "files": r["files"]}
    # FIXED only what this pass verifies: not failing / erroring in the
    # normal pass, not run upstream, vouched for by the probe, on metal and
    # without CPU work of its own (J3)
    bad = (set(a["failures"]) | set(a["errors"]) | set(r["upstream_runs"])
           | set(r["probe_unverified"]) | set(r["no_metal"])
           | set(r["cpu_own"]))
    r["fixed"] = [i for i in r["_fixed_cand"] if i not in bad]
    r["fixed_err"] = [i for i in r["_fixed_err_cand"] if i not in bad]
    if ra_base is None:
        x = (f"no run-anyway baseline ({ra_counts_path_for(ra_path).name}):"
             f" its coverage cannot be checked")
        inc.append(x)
        regen.append(x)
    else:
        # smoke=True here is right in every mode: coverage()'s smoke flag
        # only switches off ITS check that every baseline row is in the
        # run's selection, which the main baseline needs; for this baseline
        # the same rule is the stale-row check below, and a listed file
        # outside a non-smoke selection is INCOMPLETE above.  A listed file
        # with no row still reads "no baseline row" (INCOMPLETE).
        lost, drift, cinc = coverage(pseudo, ra_base, True)
        r["cov_lost"] = dict(lost)
        r["lost"] = list(lost.values()) + r["lost"]
        r["drift"] = drift
        inc.extend(cinc)
        regen.extend(cinc)
        stale = sorted(set(ra_base) - set(by_file))
        if stale:
            x = (f"run-anyway baseline has {len(stale)} row(s) for files "
                 f"the list does not name (e.g. {stale[0]})")
            inc.append(x)
            regen.append(x)
    return r


def combined_status(j, rj, hj):
    """The step's status from the main judgment `j` and the run-anyway /
    helper judgments (None = off): the same precedence as judge's."""
    if j["foreign"] or j.get("missing_env"):
        return "INCOMPLETE"
    rj = rj or {}
    if j["status"] == "REGRESSION" or rj.get("new_fail") or \
            rj.get("new_err") or rj.get("lost") or rj.get("unvetted"):
        return "REGRESSION"
    if j["status"] == "INCOMPLETE" or rj.get("incomplete") or \
            rj.get("drift") or (hj or {}).get("incomplete"):
        return "INCOMPLETE"
    if j["status"] == "REGRESSION-ACCEPTED" or rj.get("accepted"):
        return "REGRESSION-ACCEPTED"
    return "PASS"


def ra_unexplained_loss(rj, ra_base):
    """The run-anyway losses a regeneration may NOT absorb -> [text]: every
    per-id loss but kind "gone" (collected by neither pass), a file whose
    executed SUBTESTS fell below its baseline row, and a file whose
    executed tests fell by more than its "gone" ids explain."""
    out = [f"{i}: {k}" for i, k in sorted((rj or {}).get("lost_ids", {})
                                          .items()) if k != "gone"]
    if not rj or ra_base is None:
        return out
    gone = {}
    for i, k in rj.get("lost_ids", {}).items():
        if k == "gone":
            f = file_of(i).split("/tests/", 1)[-1]
            gone[f] = gone.get(f, 0) + 1
    for r in rj.get("rows", []):
        if r["file"] not in rj.get("complete_files", ()):
            continue
        b, n = ra_base.get(r["file"]), r["tc"]
        if not b:
            continue
        if "sub_executed" in b and n["sub_executed"] < b["sub_executed"]:
            out.append(f"{r['file']}: executed {n['sub_executed']} "
                       f"subtests, baseline {b['sub_executed']}")
        short = b.get("executed", 0) - n["executed"]
        if short > gone.get(r["file"], 0):
            out.append(f"{r['file']}: executed {n['executed']} tests, "
                       f"baseline {b['executed']}, {gone.get(r['file'], 0)} "
                       f"listed id(s) gone")
    return out


def judge_helpers(a, table, table_path, smoke):
    """The helper modules the run injected (run.json "helpers") against the
    pin's table.  -> None when neither has any (feature off), else
    {"incomplete": [...], "files": {rel: {module: record}}}."""
    rec = a["meta"].get("helpers")
    if table is None and rec is None:
        return None
    out = {"incomplete": [], "files": (rec or {}).get("files") or {},
           "table": str(table_path)}
    inc = out["incomplete"]
    if table is None:
        inc.append(f"the run injected helper modules from "
                   f"{rec.get('table')}, but the reference has no table "
                   f"({table_path}): its normal pass is not the reference's")
        return out
    if rec is None:
        inc.append(f"the helper table {table_path} names files, but the run "
                   f"recorded no helpers: it ran without them")
        return out
    if rec.get("sha256") != R.sha256(table_path):
        inc.append(f"the run's helper table {rec.get('table')} is not "
                   f"{table_path} (sha256 differs)")
    if table["malformed"]:
        inc.append(f"helper table has {len(table['malformed'])} malformed "
                   f"row(s) (e.g. {table['malformed'][0]!r})")
    for rel, mods in sorted(table["files"].items()):
        if rel not in set(a["files"]):
            if not smoke:
                inc.append(f"helper table names {rel}, not in the run's "
                           f"selection")
            continue
        got = (rec.get("files") or {}).get(rel) or {}
        for m in mods:
            mr = got.get(m)
            if mr is None:
                inc.append(f"{rel}: helper {m} not recorded by the run")
            elif not mr.get("injected") and mr.get("why") != \
                    "the installed jax provides it":
                inc.append(f"{rel}: helper {m} not injected ({mr.get('why')})")
    return out


def _header(a, run_dir, path, kind):
    meta = a["meta"]
    ident = (meta.get("plugin_identity") or {}).get("identity") or "?"
    return [
        f"# Pinned {a.get('prefix')} suite whitelist, {kind} "
        f"{time.strftime('%Y-%m-%d')} by scripts/release/jax_suite_diff.py",
        f"# from {run_dir}",
        f"# plugin {meta.get('metaljax_plugin_path')} sha256 "
        f"{(meta.get('metaljax_plugin_sha256') or '?')[:16]}, identity "
        f"{ident[:16]} (binary + MLX + metallib + Python); versions "
        f"{meta.get('versions')}",
        "# Format: node id (expected FAILED test -- a test with a failed "
        "subtest is keyed by its parent id) or 'ERROR <id>' (expected error "
        "node);",
        "# after '#': '<class> [<triage class>]: <reason>'.  Classes: "
        "UNCLASSIFIED (or none) = unvetted, its failure is a REGRESSION;",
        "# 'ACCEPTED-REGRESSION: <where Oleg signed off>' = a known "
        "regression carried into a release (status REGRESSION-ACCEPTED);",
        f"# vetted classes (closed vocabulary): {', '.join(VETTED_CLASSES)}; "
        f"any other first word is MALFORMED.",
        f"# Per-file baseline (test-level counts): {counts_path_for(path).name}",
    ]


def write_counts(path, a, run_dir, drops):
    cp = counts_path_for(path)
    ident = ((a["meta"].get("plugin_identity") or {}).get("identity")
             or "?")
    with open(cp, "w", newline="") as f:
        f.write(f"# per-file TEST-level baseline for {Path(path).name}, "
                f"generated {time.strftime('%Y-%m-%d')} from {run_dir} "
                f"(identity {ident[:16]}); a test with a failed subtest "
                f"counts once, as failed\n")
        for d in drops:
            f.write(d.rstrip("\n") + "\n")
        w = csv.DictWriter(f, fieldnames=["file", *COUNT_FIELDS])
        w.writeheader()
        for r in sorted(a["rows"], key=lambda r: r["file"]):
            w.writerow({"file": r["file"],
                        **{k: r["tc"][k] for k in COUNT_FIELDS}})
    return cp


def emit_regular(path, a, wl, j, run_dir, drops, ra_fixed=(),
                 ra_fixed_err=()):
    """Every whitelisted entry with its annotation EXCEPT the FIXED ones
    (fix round 5: an entry whose test is now skipped, or whose failing
    subtest iteration is skipped, is unverified, not fixed -- it stays).  A
    refused emit never gets here, so there are no new ids.  -> (counts path,
    [(removed key, why)])."""
    notes = dict(wl["notes"])
    today = time.strftime("%Y-%m-%d")
    for i in j["skipped_now"]:
        if SKIP_ACCEPTED not in (notes.get(i) or ""):
            notes[i] = (f"{notes.get(i) or 'UNCLASSIFIED'} {SKIP_ACCEPTED} "
                        f"{today}: no longer fails, SKIPPED; "
                        f"--accept-coverage-drop]")
    fixed_f, fixed_e = set(j["fixed_fail"]), set(j["fixed_err"])
    ra_f = set(ra_fixed) - fixed_f
    ra_fe = set(ra_fixed_err) - fixed_e
    removed = ([(i, "FIXED: its own report PASSED, no failed or skipped "
                    "subtest") for i in sorted(fixed_f)]
               + [(i, "FIXED in the run-anyway pass") for i in sorted(ra_f)]
               + [(f"ERROR {i}", "FIXED in the run-anyway pass (ran without "
                                 "an error)") for i in sorted(ra_fe)]
               + [(f"ERROR {i}", "FIXED: ran without an error")
                  for i in sorted(fixed_e)])
    lines = _header(a, run_dir, path, "regenerated")
    fixed_f |= ra_f
    fixed_e = fixed_e | ra_fe
    lines += [f"{i}  # {notes.get(i) or 'UNCLASSIFIED'}"
              for i in sorted(wl["fails"] - fixed_f)]
    lines += [f"ERROR {i}  # {notes.get('ERROR ' + i) or 'UNCLASSIFIED'}"
              for i in sorted(wl["errs"] - fixed_e)]
    lines.append(f"# regenerated {time.strftime('%Y-%m-%d')}: {len(removed)} "
                 f"FIXED entr(y/ies) removed (each named in the emit output "
                 f"and the git diff); every other entry kept with its "
                 f"annotation")
    Path(path).write_text("\n".join(lines) + "\n")
    return write_counts(path, a, run_dir, drops), removed


def emit_bootstrap(path, a, prev, prev_path, run_dir):
    """Every failing/erroring id; class carried from the previous pin's
    whitelist by the id below <checkout>/tests/, else UNCLASSIFIED."""
    carry = {}
    for key, note in prev["notes"].items():
        if key.startswith("ERROR "):
            carry["ERROR " + rel_id(key[6:])] = note
        else:
            carry[rel_id(key)] = note
    lines = _header(a, run_dir, path, "BOOTSTRAPPED (pin move)")
    out, n_uncl = [], 0
    for i in sorted(a["failures"]):
        note = carry.get(rel_id(i))
        if entry_class(note)[0] in ("UNCLASSIFIED", "MALFORMED"):
            n_uncl += 1
            out.append(f"{i}  # UNCLASSIFIED (new since "
                       f"{Path(prev_path).name})")
        else:
            out.append(f"{i}  # {note} (carried by id from "
                       f"{Path(prev_path).name})")
    for i in sorted(a["errors"]):
        note = carry.get("ERROR " + rel_id(i))
        if entry_class(note)[0] in ("UNCLASSIFIED", "MALFORMED"):
            n_uncl += 1
            out.append(f"ERROR {i}  # UNCLASSIFIED (new since "
                       f"{Path(prev_path).name})")
        else:
            out.append(f"ERROR {i}  # {note} (carried by id from "
                       f"{Path(prev_path).name})")
    n_carried = len(out) - n_uncl
    lines.append(f"# BOOTSTRAP from {prev_path}: {n_uncl} entr(y/ies) "
                 f"UNCLASSIFIED -- the gate cannot PASS until a human has "
                 f"classed every one; {n_carried} class(es) carried by id, "
                 f"reviewed by nobody for this tree -- review them too.")
    Path(path).write_text("\n".join(lines + out) + "\n")
    return write_counts(path, a, run_dir, []), n_uncl, n_carried


_REF_NAMES = {"run_anyway": "run-anyway list",
              "run_anyway_baseline": "run-anyway baseline",
              "helpers": "helper table"}


def _full(p):
    return str(Path(p).expanduser().resolve())


def reference_content(whitelist, counts_p):
    """Fix round 5: the reference pinned by CONTENT -- each file tracked in
    the git tree this script lives in (ROOT) and byte-identical to HEAD's
    blob (plugin_identity.tracked_unmodified, the helper the texmo and model
    steps use).  -> ({"whitelist": rec, "baseline": rec}, problems); rec =
    {path, sha256, git_blob, head, problem}."""
    refs, out = {}, []
    for name, path in (("whitelist", whitelist), ("baseline", counts_p)):
        why, rec = PI.tracked_unmodified(path, ROOT)
        rec["problem"] = why
        refs[name] = rec
        if why:
            out.append(f"the {name} is not the committed reference: {why} "
                       f"(a gate verdict is judged against what HEAD holds; "
                       f"commit the change, reviewed, or revert it)")
    return refs, out


def reference_problems(whitelist, counts_p, smoke):
    """Outside --smoke: the whitelist and baseline judged against must be
    the pin's own files (DEFAULT_WHITELIST and its sibling csv)."""
    if smoke:
        return []
    out = []
    want_wl, want_c = _full(DEFAULT_WHITELIST), _full(
        counts_path_for(DEFAULT_WHITELIST))
    if _full(whitelist) != want_wl:
        out.append(f"judged against whitelist {_full(whitelist)}, not the "
                   f"pin's {want_wl}: a gate verdict uses the pin's own "
                   f"whitelist")
    if _full(counts_p) != want_c:
        out.append(f"judged against baseline {_full(counts_p)}, not the "
                   f"pin's {want_c}: a gate verdict uses the pin's own "
                   f"baseline")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--whitelist", default=str(DEFAULT_WHITELIST))
    ap.add_argument("--counts", default=None,
                    help="per-file baseline (default: the whitelist's "
                         "sibling -counts.csv)")
    ap.add_argument("--collected", default=None,
                    help="a --collect-only id listing (run_jax_tests.py "
                         "--collect-only -> collected.txt): every whitelist "
                         "id must be in it")
    ap.add_argument("--driver-log", default=None)
    ap.add_argument("--driver-rc", type=int, default=0)
    ap.add_argument("--seconds", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--emit-whitelist", default=None)
    ap.add_argument("--accept-coverage-drop", action="append", default=[],
                    metavar="FILE", help="with --emit-whitelist: keep FILE's "
                    "lower executed count (recorded in the csv)")
    ap.add_argument("--accept-baseline-drift", action="store_true",
                    help="with --emit-whitelist or --emit-run-anyway: absorb "
                    "collected-count drift (recorded in the csv header)")
    ap.add_argument("--bootstrap", action="store_true",
                    help="with --emit-whitelist and --previous: a pin move")
    ap.add_argument("--previous", default=None,
                    help="--bootstrap: the previous pin's whitelist")
    ap.add_argument("--run-anyway", default=str(DEFAULT_RUN_ANYWAY),
                    metavar="LIST", help="the run-anyway list (default: the "
                    "pin's; another file only with --smoke); its baseline is "
                    "the sibling -counts.csv")
    ap.add_argument("--helpers", default=str(DEFAULT_HELPERS),
                    metavar="TABLE", help="the helper-module table (default: "
                    "the pin's; another file only with --smoke)")
    ap.add_argument("--emit-run-anyway", default=None, metavar="LIST",
                    help="regenerate the run-anyway list (= --run-anyway, "
                    "the pin's) and its baseline from this run")
    ns = ap.parse_args()

    outdir = Path(ns.outdir)
    if not outdir.is_dir():
        print(f"HARNESS ERROR: no run directory {outdir}")
        return 2
    if ns.bootstrap and not (ns.emit_whitelist and ns.previous):
        print("HARNESS ERROR: --bootstrap needs --emit-whitelist and "
              "--previous")
        return 2
    if ns.emit_whitelist and ns.emit_run_anyway:
        print("HARNESS ERROR: --emit-whitelist and --emit-run-anyway are "
              "separate regenerations; run one, review, commit, then the "
              "other")
        return 2
    if ns.accept_coverage_drop and not ns.emit_whitelist:
        print("HARNESS ERROR: --accept-coverage-drop only qualifies "
              "--emit-whitelist")
        return 2
    if ns.accept_baseline_drift and not (ns.emit_whitelist
                                         or ns.emit_run_anyway):
        print("HARNESS ERROR: --accept-baseline-drift only qualifies "
              "--emit-whitelist / --emit-run-anyway")
        return 2
    wl_exists = Path(ns.whitelist).exists()
    if not wl_exists and not ns.bootstrap:
        print(f"HARNESS ERROR: no whitelist {ns.whitelist}")
        return 2
    counts_p = Path(ns.counts) if ns.counts else counts_path_for(ns.whitelist)

    a = analyse(outdir, ns.smoke)
    run_problems = list(a["incomplete"])   # the run's own, before any whitelist
    wl = (load_whitelist(ns.whitelist) if wl_exists else
          {"fails": set(), "errs": set(), "notes": {}, "header": [],
           "dups": []})
    baseline, base_drops = load_counts(counts_p)
    listing = None
    if ns.collected:
        listing = {l.strip() for l in Path(ns.collected).read_text()
                   .splitlines() if l.strip()}
    ra_path = Path(ns.run_anyway)
    ra = R.load_run_anyway(ra_path)
    ra_base, _ = load_counts(ra_counts_path_for(ra_path))
    ra_ids = frozenset(ra["ids"]) if ra else frozenset()
    j = judge(a, wl, baseline, ns.smoke, listing, ra_ids)
    inc = j["incomplete"]
    j["main_incomplete"] = list(inc)
    rj = judge_run_anyway(a, outdir, ra, ra_path, ra_base, wl, ns.smoke)
    hp_path = Path(ns.helpers)
    hj = judge_helpers(a, R.load_helpers(hp_path), hp_path, ns.smoke)
    if rj is not None or hj is not None:
        j["status"] = combined_status(j, rj, hj)
        added = ((rj["incomplete"] + rj["drift"]) if rj is not None else []) \
            + (hj["incomplete"] if hj is not None else [])
        inc.extend(added)
        # the whitelist's regeneration is judged on the normal pass alone
        # (the run-anyway list has its own, --emit-run-anyway)
        j["ra_items"] = list(rj["incomplete"] + rj["drift"]) \
            if rj is not None else []
        # (D2) a listed id that no longer exists is list maintenance
        # (--emit-run-anyway drops it), not a regression the whitelist's
        # regeneration must wait for; every other run-anyway loss is
        j["ra_regression"] = bool(rj and (rj["new_fail"] or rj["new_err"]
                                          or rj["unvetted"]
                                          or ra_unexplained_loss(rj, ra_base)))
    if ns.driver_rc not in (0, None):
        inc.append(f"driver rc={ns.driver_rc}")
        run_problems.append(f"driver rc={ns.driver_rc}")
        if j["status"] in ("PASS", "REGRESSION-ACCEPTED"):
            j["status"] = "INCOMPLETE"
    # the reference is the pin's own (fix round 4): outside --smoke a
    # verdict against any other whitelist / baseline file is not a gate's
    ref_problems = reference_problems(ns.whitelist, counts_p, ns.smoke)
    refs, content_problems = reference_content(ns.whitelist, counts_p)
    extra_refs = {}
    if rj is not None and rj["on"]:
        extra_refs["run_anyway"] = ra_path
        extra_refs["run_anyway_baseline"] = ra_counts_path_for(ra_path)
    if hj is not None and Path(ns.helpers).exists():
        extra_refs["helpers"] = hp_path
    if not ns.smoke:
        # (J2) the pin's own run-anyway list, its baseline and the helper
        # table are checked ALWAYS: one HEAD holds that is missing or edited
        # on disk (deleting or emptying the list switches the second pass
        # off) is not the committed reference, whether or not the feature
        # is on; a file neither HEAD nor the disk has is simply off
        for name, path in (
                ("run_anyway", DEFAULT_RUN_ANYWAY),
                ("run_anyway_baseline", ra_counts_path_for(DEFAULT_RUN_ANYWAY)),
                ("helpers", DEFAULT_HELPERS)):
            if name in extra_refs:
                continue
            _, rec0 = PI.tracked_unmodified(path, ROOT)
            if rec0.get("git_blob") or Path(path).exists():
                extra_refs[name] = path
    emit_exempt = []
    list_ok = None
    for name, path in extra_refs.items():
        why, rec = PI.tracked_unmodified(path, ROOT)
        rec["problem"] = why
        refs[name] = rec
        if name == "run_anyway":
            list_ok = why is None
        if why:
            msg = (f"the {_REF_NAMES[name]} is not the committed "
                   f"reference: {why} (commit the change, reviewed, or "
                   f"revert it)")
            content_problems.append(msg)
            # (T1) the first baseline of a hand-written, committed list is
            # what --emit-run-anyway writes: a missing or untracked one does
            # not stop that emit (the judgment still reads INCOMPLETE)
            if name == "run_anyway_baseline" and not rec.get("git_blob"):
                emit_exempt.append(msg)
    if not list_ok:
        emit_exempt = []
    if not ns.smoke:
        # unconditionally, as for the whitelist: naming any other file
        # (a missing one included) must not switch the pin's list off
        for name, path, want in (
                ("run-anyway list", ra_path, DEFAULT_RUN_ANYWAY),
                ("helper table", hp_path, DEFAULT_HELPERS)):
            if _full(path) != _full(want):
                ref_problems.append(f"judged against {name} {_full(path)}, "
                                    f"not the pin's {_full(want)}")
        ref_problems += content_problems
    if ref_problems:
        inc.extend(ref_problems)
        if j["status"] in ("PASS", "REGRESSION-ACCEPTED"):
            j["status"] = "INCOMPLETE"
    status = j["status"]
    prefix = a.get("prefix") or f"{R.PIN_DIR}/tests"
    wl_fail, wl_err = wl["fails"], wl["errs"]
    wl_all = wl_fail | wl_err
    new_fail, new_err, lost = j["new_fail"], j["new_err"], j["lost_items"]

    rows = a["rows"]
    tot = {k: sum(r[k] for r in rows) for k in R.COLUMNS}
    ttot = {k: sum(r["tc"][k] for r in rows) for k in COUNT_FIELDS}
    executed = tot["passed"] + tot["failed"]
    pct = 100.0 * tot["passed"] / max(executed, 1)
    meta = a["meta"]
    sha = meta.get("metaljax_plugin_sha256") or ""
    ident = meta.get("plugin_identity") or {}
    pyid = ident.get("python") or {}
    mlx = next((i for i in ident.get("images", [])
                if i.get("name", "").startswith("libmlx")), {})
    fixed = j["fixed_fail"] + [f"ERROR {i}" for i in j["fixed_err"]]
    # (release rule 2) the counts of the step include the run-anyway pass:
    # a regression accepted there is named in the banner, the headline and
    # the top-level accepted_regressions summary.py reads, like any other
    acc_all = j["accepted"] + (rj["accepted"] if rj is not None else [])
    n_new_fail = len(new_fail) + (len(rj["new_fail"]) if rj else 0)
    n_new_err = len(new_err) + (len(rj["new_err"]) if rj else 0)
    n_unvetted = len(j["unvetted"]) + (len(rj["unvetted"]) if rj else 0)
    n_lost = len(lost) + (len(rj["lost"]) if rj else 0)
    with_ra = " (run-anyway pass included)" if rj is not None else ""
    ra_fixed = ((rj["fixed"] + [f"ERROR {i}" for i in rj["fixed_err"]])
                if rj is not None else [])

    L = []
    L.append(f"### Step 2 — JAX pinned suite (`{prefix}`): **{status}**")
    L.append("")
    if ns.smoke:
        L.append("> SMOKE RUN — a filtered subset, not a release-valid gate.")
        L.append("")
    if status == "REGRESSION-ACCEPTED":
        L.append(f"> **REGRESSION-ACCEPTED — not a PASS.** {len(acc_all)} "
                 f"failing test(s) are carried into the release as known "
                 f"regressions on Oleg's recorded sign-off (release rule 2); "
                 f"they are listed below and in the gate summary.")
        L.append("")
    files_line = f"{len(a['files'])} test files"
    if ns.seconds:
        files_line += f", {float(ns.seconds) / 60:.1f} min"
    L.append(f"- run: `--jobs {meta.get('jobs')}` over `{prefix}` "
             f"({files_line}), driver rc={ns.driver_rc}; versions "
             f"{meta.get('versions')}")
    L.append(f"- binary: plugin `{meta.get('metaljax_plugin_path')}` sha256 "
             f"`{sha[:16]}`; MLX `{mlx.get('path')}` sha256 "
             f"`{(mlx.get('sha256') or '')[:16]}`; metallib sha256 "
             f"`{((ident.get('metallib') or {}).get('sha256') or '')[:16]}`;"
             f" Python `{pyid.get('loader')}` ({len(pyid.get('files') or {})} "
             f"files, digest `{(pyid.get('digest') or '')[:16]}`); identity "
             f"`{(ident.get('identity') or '')[:16]}`")
    env = meta.get("env")
    L.append(f"- environment (recorded families, plugin_identity."
             f"ENV_RECORDED): "
             + (", ".join(f"`{k}={v}`" for k, v in env.items()) or "none"
                if env is not None else "NOT RECORDED"))
    L.append(f"- totals (pytest's own report counts): **{tot['passed']:,} "
             f"passed / {tot['failed']:,} failed** / {tot['skipped']:,} "
             f"skipped / {tot['errors']} errors / {tot['xfailed']} xfailed / "
             f"{tot['xpassed']} xpassed → **{pct:.2f}%**; tests (a failed "
             f"subtest fails its test): {ttot['executed']:,} executed, "
             f"{ttot['failed']:,} failed")
    L.append(f"- reference content: whitelist sha256 "
             f"`{(refs['whitelist']['sha256'] or '?')[:16]}`, baseline sha256 "
             f"`{(refs['baseline']['sha256'] or '?')[:16]}`, HEAD "
             f"`{(refs['whitelist']['head'] or '?')[:12]}`"
             + ("" if not content_problems else
                " -- **NOT the committed files**: "
                + "; ".join(x.split(' (')[0] for x in content_problems)))
    L.append(f"- whitelist `{_full(ns.whitelist)}`: {len(wl_fail)} "
             f"failures + {len(wl_err)} error nodes "
             f"({len(wl_all) - len(j['out_of_scope'])} in scope, "
             f"{len(j['out_of_scope'])} in files not run); baseline "
             f"`{_full(counts_p)}`"
             f"{'' if baseline is not None else ' MISSING'}"
             + ("" if not ref_problems else " -- **NOT the pin's own**"))
    L.append(f"- **NEW failures: {n_new_fail} · NEW errors: "
             f"{n_new_err} · UNVETTED: {n_unvetted} · COVERAGE "
             f"LOST: {n_lost} · ACCEPTED REGRESSIONS: "
             f"{len(acc_all)}**{with_ra} · fixed (remove from whitelist): "
             f"{len(fixed) + len(ra_fixed)} · still failing: {len(j['still'])} · unverified "
             f"(incomplete files): {len(j['unverified'])}")
    L.append("")
    if inc or j["drift"]:
        items = inc + j["drift"]
        L.append(f"**INCOMPLETE — the run cannot vouch for itself "
                 f"({len(items)}):**")
        L.append("")
        for x in items[:40]:
            L.append(f"- {x}")
        if len(items) > 40:
            L.append(f"- … {len(items) - 40} more")
        L.append("")
    for title, ids in (("NEW failures (REGRESSION — fix, or whitelist "
                        "case by case with Oleg)", new_fail),
                       ("NEW error nodes (REGRESSION)", new_err)):
        if not ids:
            continue
        L.append(f"**{title}:**")
        L.append("")
        for f, fids in by_file(ids).items():
            L.append(f"- `{f}` ({len(fids)})")
            for i in fids[:20]:
                sub = a["subfailed"].get(i)
                L.append(f"  - `{i.split('::', 1)[1] if '::' in i else i}`"
                         + (f" ({sub} failed subtest(s))" if sub else ""))
            if len(fids) > 20:
                L.append(f"  - … {len(fids) - 20} more")
        L.append("")
    if j["unvetted"]:
        L.append("**UNVETTED failures (REGRESSION — whitelist entries "
                 "classed UNCLASSIFIED, not at all, or with a MALFORMED "
                 "class; class each one, with Oleg, before the gate can "
                 "pass):**")
        L.append("")
        for k in j["unvetted"]:
            L.append(f"- `{k}`")
        L.append("")
    if j["malformed"]:
        L.append("**MALFORMED whitelist classes (INCOMPLETE — the class is "
                 "the annotation's first word, from a closed vocabulary):**")
        L.append("")
        for k, why in j["malformed"]:
            L.append(f"- `{k}`: {why}")
        L.append("")
    if lost:
        L.append("**COVERAGE LOST (REGRESSION — tests that executed in the "
                 "baseline no longer do):**")
        L.append("")
        for x in lost[:40]:
            L.append(f"- {x}")
        L.append("")
    if acc_all:
        L.append("**ACCEPTED REGRESSIONS (known regressions carried into the "
                 "release; each entry names where Oleg's sign-off is "
                 "recorded):**")
        L.append("")
        for k, where in acc_all:
            L.append(f"- `{k}` — sign-off: {where}")
        L.append("")
    if j["skip_accepted"]:
        L.append(f"Whitelisted entries kept while SKIPPED (`{SKIP_ACCEPTED}`, "
                 f"an earlier accepted coverage drop; unverified, not "
                 f"fixed): " + ", ".join(f"`{i}`" for i in j["skip_accepted"]))
        L.append("")
    if base_drops:
        L.append("Baseline carries accepted coverage drops (from an earlier "
                 "`--emit-whitelist --accept-coverage-drop`):")
        L.append("")
        for d in base_drops:
            L.append(f"- {d.removeprefix('# ')}")
        L.append("")
    if fixed:
        L.append(f"**FIXED since the whitelist ({len(fixed)}; each id's own "
                 f"report PASSED, no failed or skipped subtest) — remove from "
                 f"`{Path(ns.whitelist).name}` on approval (not a gate "
                 f"failure):**")
        L.append("")
        for i in fixed:
            L.append(f"- `{i}`")
        L.append("")
    worst = [r for r in sorted(rows, key=lambda r: -r["failed"])[:8]
             if r["failed"]]
    if worst:
        L.append("| file | pass | fail | skip | err | s |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for r in worst:
            L.append(f"| `{r['file']}` | {r['passed']} | {r['failed']} | "
                     f"{r['skipped']} | {r['errors']} | "
                     f"{(r['seconds'] or 0):.0f} |")
        L.append("")
    if rj is not None:
        L.extend(ra_section(rj, refs, ns.smoke))
    if hj is not None:
        L.extend(helpers_section(hj))
    L.append(f"Raw: `{outdir}` (run.json, selection.txt, per-file logs and "
             f"outcomes, summary.csv, failures.txt, errors.txt)"
             + (f", driver log `{ns.driver_log}`" if ns.driver_log else ""))
    md = "\n".join(L)
    print(md)

    if ns.md:
        Path(ns.md).write_text(md + "\n")
    if ns.json:
        problems = (([f"{len(new_fail)} new failing test(s)"] if new_fail
                     else [])
                    + ([f"{len(new_err)} new error node(s)"] if new_err
                       else [])
                    + ([f"{len(j['unvetted'])} UNVETTED whitelist entr(y/ies) "
                        f"failing: {', '.join(j['unvetted'][:3])}"]
                       if j["unvetted"] else [])
                    + ([f"{len(j['malformed'])} whitelist entr(y/ies) with a "
                        f"MALFORMED class: "
                        f"{', '.join(k for k, _ in j['malformed'][:3])}"]
                       if j["malformed"] else [])
                    + [f"coverage lost: {x}" for x in lost[:10]]
                    + [f"incomplete run: {x}" for x in (inc + j["drift"])[:10]])
        if rj is not None:
            problems += (
                ([f"run-anyway pass: {len(rj['new_fail'])} new failing "
                  f"test(s)"] if rj["new_fail"] else [])
                + ([f"run-anyway pass: {len(rj['new_err'])} new error "
                    f"node(s)"] if rj["new_err"] else [])
                + ([f"run-anyway pass: {len(rj['unvetted'])} UNVETTED "
                    f"whitelist entr(y/ies) failing"] if rj["unvetted"] else [])
                + [f"run-anyway coverage lost: {x}" for x in rj["lost"][:10]])
        Path(ns.json).write_text(json.dumps({
            "step": "jax_suite",
            "title": "Step 2 — JAX pinned suite",
            "status": status,
            "smoke": ns.smoke,
            "seconds": float(ns.seconds) if ns.seconds else None,
            "headline": (f"{tot['passed']} passed / {tot['failed']} failed "
                         f"({pct:.2f}%), {n_new_fail} new failures, "
                         f"{n_new_err} new errors, {n_unvetted} "
                         f"unvetted, {n_lost} coverage lost, "
                         f"{len(acc_all)} accepted regressions, "
                         f"{len(fixed) + len(ra_fixed)} fixed{with_ra}"
                         + (f", INCOMPLETE ({len(inc) + len(j['drift'])})"
                            if inc or j["drift"] else "")),
            "totals": tot,
            "test_totals": ttot,
            "new_failures": new_fail,
            "new_errors": new_err,
            "unvetted": j["unvetted"],
            "accepted_regressions": [{"id": k, "signoff": w}
                                     for k, w in acc_all],
            "coverage_lost": lost,
            "baseline_drift": j["drift"],
            "fixed": fixed,
            **({"run_anyway_fixed": ra_fixed} if rj is not None else {}),
            "unverified": j["unverified"],
            "skipped_accepted": j["skip_accepted"],
            "unresolved_whitelist_ids": j["unresolved"],
            "bogus_error_entries": j["bogus_err"],
            "still_failing": len(j["still"]),
            "incomplete": inc,
            "problems": problems,
            "files_run": len(a["files"]),
            "plugin": {"path": meta.get("metaljax_plugin_path"),
                       "sha256": meta.get("metaljax_plugin_sha256"),
                       "identity": ident.get("identity"),
                       "mlx": mlx or None,
                       "metallib": ident.get("metallib"),
                       "python_digest": pyid.get("digest"),
                       "loader": pyid.get("loader")},
            "env": env,
            "tests_prefix": prefix,
            "whitelist": _full(ns.whitelist),
            "baseline": _full(counts_p),
            "reference_is_pins": not reference_problems(
                ns.whitelist, counts_p, False),
            "references": refs,
            "malformed_entries": [k for k, _ in j["malformed"]],
            **({"run_anyway": ra_record(rj)} if rj is not None else {}),
            **({"helpers": hj} if hj is not None else {}),
            "markdown": md,
            "logs": {"run_dir": str(outdir), "driver_log": ns.driver_log},
        }, indent=1) + "\n")

    if ns.emit_run_anyway:
        return emit_run_anyway(
            ns, a, j, rj, ra, ra_path, run_problems, outdir, ra_base,
            [x for x in ref_problems if x not in emit_exempt],
            [x for x in j["incomplete"] if x not in emit_exempt])
    if not ns.emit_whitelist:
        return EXIT[status]
    return emit(ns, a, wl, j, status, run_problems, baseline, base_drops,
                outdir, rj)


def _ra_totals(rj):
    tot = {k: sum(r[k] for r in rj["rows"]) for k in R.COLUMNS}
    ttot = {k: sum(r["tc"][k] for r in rj["rows"]) for k in COUNT_FIELDS}
    return tot, ttot


def ra_record(rj):
    tot, ttot = _ra_totals(rj)
    return {"list": rj["list"], "on": rj["on"], "n_ids": rj["n_ids"],
            "files": rj["files"], "totals": tot, "test_totals": ttot,
            "new_failures": rj["new_fail"], "new_errors": rj["new_err"],
            "unvetted": rj["unvetted"],
            "accepted_regressions": [{"id": k, "signoff": w}
                                     for k, w in rj["accepted"]],
            "coverage_lost": rj["lost"], "baseline_drift": rj["drift"],
            "upstream_runs_now": rj["upstream_runs"],
            "no_metal": rj["no_metal"], "cpu_own": rj["cpu_own"],
            "probe_unverified": rj["probe_unverified"],
            "coverage_lost_files": rj["cov_lost"],
            "fixed": rj["fixed"] + [f"ERROR {i}" for i in rj["fixed_err"]],
            "still_failing": rj["still"], "unverified": rj["unverified"],
            "incomplete": rj["incomplete"],
            "device_queries": rj["queries"]}


def ra_section(rj, refs, smoke):
    """The step report's run-anyway section (separate from the headline)."""
    tot, ttot = _ra_totals(rj)
    rr = refs.get("run_anyway") or {}
    rb = refs.get("run_anyway_baseline") or {}
    L = [f"#### Run-anyway pass — tests upstream skips on this backend, run "
         f"anyway (`{Path(rj['list']).name}`)", ""]
    L.append(f"- list `{_full(rj['list'])}`: {rj['n_ids']} ids in "
             f"{len(rj['files'])} files; sha256 "
             f"`{(rr.get('sha256') or '?')[:16]}`, baseline sha256 "
             f"`{(rb.get('sha256') or '?')[:16]}`")
    L.append(f"- totals of the second pass (NOT in the headline above): "
             f"{tot['passed']:,} passed / {tot['failed']:,} failed / "
             f"{tot['skipped']:,} skipped / {tot['errors']} errors; tests: "
             f"{ttot['executed']:,} executed of {rj['n_ids']:,} listed")
    L.append(f"- **NEW failures: {len(rj['new_fail'])} · NEW errors: "
             f"{len(rj['new_err'])} · UNVETTED: {len(rj['unvetted'])} · "
             f"COVERAGE LOST: {len(rj['lost'])}** · no longer skipped "
             f"upstream (drop): {len(rj['upstream_runs'])} · touched no "
             f"Metal device: {len(rj['no_metal'])} · ran on the CPU "
             f"device: {len(rj['cpu_own'])} · accepted: "
             f"{len(rj['accepted'])} · still failing (whitelisted): "
             f"{len(rj['still'])} · fixed: {len(rj['fixed'])} · unverified: "
             f"{len(rj['unverified'])}")
    L.append("")
    for title, items in (
            ("Run-anyway NEW failures (REGRESSION)", rj["new_fail"]),
            ("Run-anyway NEW error nodes (REGRESSION)", rj["new_err"]),
            ("Run-anyway UNVETTED whitelist entries failing (REGRESSION)",
             rj["unvetted"]),
            ("Run-anyway COVERAGE LOST (REGRESSION -- a listed id did not "
             "run)", rj["lost"]),
            ("No longer skipped upstream (INCOMPLETE -- drop the entries)",
             rj["upstream_runs"]),
            ("Passed without touching the metal device (INCOMPLETE -- drop "
             "the entries)", rj["no_metal"]),
            ("Ran something on the CPU device of their own (INCOMPLETE -- "
             "drop the entries)", rj["cpu_own"]),
            ("Run-anyway ACCEPTED REGRESSIONS (carried into the release on "
             "Oleg's recorded sign-off)",
             [f"`{k}` — sign-off: {w}" for k, w in rj["accepted"]]),
            ("Probe cannot vouch (INCOMPLETE)",
             [f"`{i}`: {w}" for i, w in sorted(rj["probe_unverified"].items())]),
            ("Whitelisted, now passing in the run-anyway pass (FIXED -- "
             "--emit-whitelist removes them)",
             rj["fixed"] + [f"ERROR {i}" for i in rj["fixed_err"]])):
        if not items:
            continue
        L.append(f"**{title}:**")
        L.append("")
        for x in items[:40]:
            L.append(f"- `{x}`" if "::" in x and ": " not in x else f"- {x}")
        if len(items) > 40:
            L.append(f"- … {len(items) - 40} more")
        L.append("")
    return L


def helpers_section(hj):
    L = [f"#### Helper modules injected (`{Path(hj['table']).name}`)", ""]
    for rel, mods in sorted((hj.get("files") or {}).items()):
        L.append(f"- `{rel}`: " + ", ".join(
            f"`{m}` " + ("injected from the pinned source tree" if r.get(
                "injected") else f"NOT injected ({r.get('why')})")
            for m, r in sorted(mods.items())))
    if not hj.get("files"):
        L.append("- none recorded")
    L.append("")
    return L


RA_HEADER = [
    "# Run-anyway list: tests UPSTREAM SKIPS on this backend that metaljax",
    "# runs anyway (scripts/run_jax_tests.py's second pass, plugin",
    "# scripts/pytest_plugin/mj_run_anyway.py; judged by",
    "# scripts/release/jax_suite_diff.py against the sibling -counts.csv).",
    "# Format: one node id per line, then",
    "#   # gate <file>:<line>[,<file>:<line>] <gate text> | <reason>",
    "# <file>:<line> is the upstream gate the id bypasses (a",
    "# @jtu.run_on_devices(...) decorator line, or the line of an in-body",
    "# `if not jtu.test_device_matches([...]): skipTest` check), relative to",
    "# the pinned tests tree; the plugin admits exactly that gate for exactly",
    "# that id, and every other device question in the test answers truly",
    "# (the metal device).  <reason>: why the test is meaningful on Metal,",
    "# and anything its body does with the device.  Grouped by file.",
    "# A listed test must ASSERT something that reaches the plugin: a Metal",
    "# compile or transfer in its setup is not enough (a test whose only",
    "# assertion is a trace-time jax error, or that asserts nothing the",
    "# plugin does, is left out).",
    "# Maintained from a full gate run of THIS pin with",
    "#   jax_suite_diff.py <run> --emit-run-anyway <this file>",
    "# which carries annotations over, drops ids that no longer exist,",
    "# upstream now runs, that touched no Metal device or that ran something",
    "# on the CPU device of their own, writes the baseline, and refuses a run",
    "# with a failing, erroring or skipped listed id or an unexplained",
    "# coverage loss (a human decides those).  At a pin move the new pin's",
    "# list is re-keyed by hand first (notes/jax-0.12-pin.md, item 5a).",
]


def write_run_anyway(path, entries, header_extra):
    """entries: {id: note} (file order kept within each file) -> the list,
    grouped by file."""
    by = {}
    for i, note in entries.items():
        by.setdefault(file_of(i), []).append((i, note))
    lines = list(RA_HEADER) + [f"# {x}" for x in header_extra]
    for f in sorted(by):
        lines += ["", f"# --- {rel_id(f)} ({len(by[f])})"]
        lines += [f"{i}  # {note}" for i, note in by[f]]
    Path(path).write_text("\n".join(lines) + "\n")


def ra_file_counts(outcomes_path, keep):
    """TEST-level counts of one run-anyway outcomes record restricted to
    the ids in `keep` (run_jax_tests.load_outcomes on the filtered reports)."""
    import tempfile
    d = json.loads(Path(outcomes_path).read_text())
    d["reports"] = [x for x in d.get("reports", [])
                    if x.get("when") == "collect" or x.get("id") in keep]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(d, f)
    try:
        return R.load_outcomes(f.name)["test_counts"]
    finally:
        os.unlink(f.name)


def refuse_ra(msg):
    return refuse(msg, "--emit-run-anyway")


def emit_run_anyway(ns, a, j, rj, ra, ra_path, run_problems, outdir,
                    ra_base=None, ref_problems=(), step_incomplete=()):
    out = Path(ns.emit_run_anyway)
    if ns.smoke:
        return refuse_ra("a --smoke run is a filtered subset; the run-anyway "
                      "list and its baseline come only from the full run")
    if run_problems:
        return refuse_ra(f"the run itself is incomplete ({len(run_problems)} "
                      f"problem(s), first: {run_problems[0]})")
    want = _full(DEFAULT_RUN_ANYWAY)
    if _full(out) != want or _full(ra_path) != want:
        return refuse_ra(f"--emit-run-anyway {_full(out)} / --run-anyway "
                      f"{_full(ra_path)}: only the pin's own list {want} is "
                      f"regenerated, from a run judged against it")
    if rj is None or not rj["on"]:
        return refuse_ra(f"no run-anyway list at {ra_path}: nothing to "
                      f"regenerate (a first list is written by hand, "
                      f"reviewed, and committed)")
    if ref_problems:
        return refuse_ra(f"the references are not the pin's committed ones "
                      f"({len(ref_problems)}, first: {ref_problems[0]})")
    if j["new_fail"] or j["new_err"] or j["unvetted"] or j["lost_items"] \
            or j["main_incomplete"] or j["drift"]:
        return refuse_ra("the normal pass is not clean (REGRESSION or "
                      "INCOMPLETE against the whitelist + baseline): "
                      "regenerate the whitelist first")
    if rj["list_problems"] or rj["unverified"]:
        return refuse_ra(f"the run-anyway pass cannot vouch for itself "
                      f"({(rj['list_problems'] + rj['unverified'])[:1]})")
    unexplained = ra_unexplained_loss(rj, ra_base)
    if rj["new_fail"] or rj["new_err"] or rj["unvetted"] or unexplained:
        return refuse_ra(
            f"the run-anyway pass is a REGRESSION ({len(rj['new_fail'])} new "
            f"failures, {len(rj['new_err'])} new errors, "
            f"{len(rj['unvetted'])} unvetted, {len(unexplained)} coverage "
            f"loss(es) that no gone id explains, e.g. "
            f"{(unexplained or ['-'])[0]}): a human fixes it, whitelists "
            f"it with a class, or removes the entry -- regeneration never "
            f"absorbs it")
    # INCOMPLETE items a regeneration resolves: the drops below, a missing
    # baseline or row, stale rows; anything else refuses
    # (J4) any item of the STEP's incomplete list (the helper judgment, the
    # references, the run) beyond what a regeneration resolves refuses;
    # drift is decided by the flag below
    ok = set(rj["inc_regen"]) | set(rj["drift"])
    other = [x for x in list(rj["incomplete"]) + list(step_incomplete)
             if x not in ok]
    if other:
        return refuse_ra(f"the run-anyway pass is INCOMPLETE beyond what a "
                      f"regeneration resolves ({len(other)}, first: "
                      f"{other[0]})")
    if rj["drift"] and not ns.accept_baseline_drift:
        return refuse_ra(f"run-anyway BASELINE DRIFT in {len(rj['drift'])} "
                      f"file(s) (first: {rj['drift'][0]}); pass "
                      f"--accept-baseline-drift to absorb it deliberately")
    drop = {}
    for i, k in rj["lost_ids"].items():
        drop[i] = "no longer exists (collected by neither pass)"
    for i in rj["upstream_runs"]:
        drop.setdefault(i, "upstream no longer skips it (the normal pass "
                           "ran it)")
    for i in rj["no_metal"]:
        drop.setdefault(i, "passed without touching the metal device")
    for i in rj["cpu_own"]:
        drop.setdefault(i, "ran something on the CPU device of its own")
    keep = {i: e["note"] for i, e in ra["ids"].items() if i not in drop}
    today = time.strftime("%Y-%m-%d")
    ident = ((a["meta"].get("plugin_identity") or {}).get("identity") or "?")
    # the list's own provenance lines are carried over (the format text
    # and the per-file group lines are rewritten)
    std = set(RA_HEADER)
    carried = [h[2:] if h.startswith("# ") else h.lstrip("#")
               for h in ra["header"]
               if h not in std and not re.match(r"^# --- .* \(\d+\)$", h)]
    write_run_anyway(out, keep, carried + [
        f"regenerated {today} from {outdir} (identity {ident[:16]}): "
        f"{len(keep)} ids kept, {len(drop)} removed (each named in the "
        f"emit output and the git diff)"])
    prefix = a.get("prefix")
    cp = ra_counts_path_for(out)
    files = sorted({file_of(i)[len(prefix) + 1:] for i in keep})
    with open(cp, "w", newline="") as f:
        f.write(f"# per-file TEST-level baseline of {out.name} (the "
                f"run-anyway pass: listed ids only), generated {today} from "
                f"{outdir} (identity {ident[:16]})\n")
        if rj["drift"]:
            f.write(f"# BASELINE-DRIFT absorbed {today} "
                    f"(--accept-baseline-drift): "
                    + "; ".join(d.split(" (")[0] for d in rj["drift"][:20])
                    + "\n")
            print(f"ABSORBED BASELINE DRIFT in {len(rj['drift'])} file(s)")
        w = csv.DictWriter(f, fieldnames=["file", *COUNT_FIELDS])
        w.writeheader()
        for rel in files:
            ids = {i for i in keep if file_of(i) == f"{prefix}/{rel}"}
            tc = ra_file_counts(outdir / R.ra_outcomes_name(rel), ids)
            w.writerow({"file": rel, **{k: tc[k] for k in COUNT_FIELDS}})
    for i, why in sorted(drop.items()):
        print(f"REMOVED {i}: {why}")
    print(f"\nwrote {out} ({len(keep)} ids in {len(files)} files; removed "
          f"{len(drop)}) and {cp}")
    return 0


def refuse(msg, what="--emit-whitelist"):
    print(f"\nREFUSED {what} (nothing written): {msg}")
    return 2


def emit(ns, a, wl, j, status, run_problems, baseline, base_drops, outdir,
         rj=None):
    out = Path(ns.emit_whitelist)
    if ns.smoke:
        return refuse("a --smoke run is a filtered subset; a whitelist and "
                      "baseline come only from the full pinned run")
    if run_problems:
        return refuse(f"the run itself is incomplete ({len(run_problems)} "
                      f"problem(s), first: {run_problems[0]})")
    # the files written are the pin's own, and the files judged against
    # (fix round 4: judging against one pair and writing another laundered
    # a regression through an older copy)
    want_wl = _full(DEFAULT_WHITELIST)
    want_c = _full(counts_path_for(DEFAULT_WHITELIST))
    if _full(out) != want_wl:
        return refuse(f"--emit-whitelist {_full(out)} is not the pin's "
                      f"whitelist {want_wl}: only the pin's own whitelist and "
                      f"baseline are (re)generated")
    if ns.bootstrap:
        for f in (want_wl, want_c):
            why, rec = PI.tracked_unmodified(f, ROOT)
            if rec.get("git_blob") or (why and "differs from HEAD" in why):
                return refuse(f"{f} exists in HEAD "
                              f"{(rec.get('head') or '?')[:12]}: --bootstrap "
                              f"is only for a pin move (fix round 5: removing "
                              f"the files does not make it one)")
            if Path(f).exists():
                return refuse(f"{f} exists: --bootstrap is only for a pin "
                              f"move (no whitelist or baseline for "
                              f"{a.get('prefix')} yet), whatever --whitelist "
                              f"names; regenerate without --bootstrap")
        prev_p = Path(ns.previous)
        if not prev_p.exists():
            return refuse(f"no previous whitelist {prev_p}")
        prev = load_whitelist(prev_p)
        prefix = a.get("prefix") or f"{R.PIN_DIR}/tests"
        own = sorted(i for i in prev["fails"] | prev["errs"]
                     if i.startswith(prefix + "/"))
        if own:
            return refuse(f"--previous {prev_p} is keyed on this run's own "
                          f"tree ({prefix}, e.g. {own[0]}): a bootstrap "
                          f"carries classes from an OLDER pin's whitelist")
        cp, n_uncl, n_carried = emit_bootstrap(out, a, prev, prev_p, outdir)
        print(f"\nBOOTSTRAPPED {out} ({len(a['failures'])} failures, "
              f"{len(a['errors'])} error nodes) and {cp} "
              f"({len(a['rows'])} files): {n_uncl} UNCLASSIFIED -- the gate "
              f"cannot PASS until each is classed; {n_carried} class(es) "
              f"CARRIED by id from {prev_p.name}, reviewed by nobody for "
              f"this tree -- review each one too")
        return 0
    if _full(ns.whitelist) != want_wl or (
            ns.counts and _full(ns.counts) != want_c):
        return refuse(f"the run was judged against {_full(ns.whitelist)} / "
                      f"{_full(ns.counts) if ns.counts else 'its sibling'}, "
                      f"not the pin's {want_wl} / {want_c}: regeneration "
                      f"rewrites exactly the pair it judged against")
    # regular regeneration: only a run that passes against the current
    # whitelist + baseline (or one whose sole regression / incompleteness
    # is a coverage drop / baseline drift the caller names explicitly)
    accept = set(ns.accept_coverage_drop)
    unknown = sorted(accept - set(a["files"]))
    if unknown:
        return refuse(f"--accept-coverage-drop names files not in the run: "
                      f"{unknown[:3]}")
    lost_files = set(j["lost"])
    skipped_files = {file_of(i).removeprefix(f"{a.get('prefix')}/")
                     for i in j["skipped_now"]
                     if i not in j["skip_accepted"]}
    unaccepted = sorted((lost_files | skipped_files) - accept)
    if j.get("ra_regression"):
        return refuse("the run-anyway pass is a REGRESSION (new failures, "
                      "unvetted entries or coverage lost); a regression is "
                      "fixed or whitelisted with a class by a human")
    if j["new_fail"] or j["new_err"] or j["unvetted"] or unaccepted:
        return refuse(
            f"the run is a REGRESSION against {Path(ns.whitelist).name} + "
            f"its baseline ({len(j['new_fail'])} new failures, "
            f"{len(j['new_err'])} new errors, {len(j['unvetted'])} unvetted, "
            f"coverage lost in {unaccepted[:3]}); a regression is fixed or "
            f"whitelisted with a class by a human -- regeneration never "
            f"absorbs it")
    main_inc = [x for x in j["incomplete"] if x not in j.get("ra_items", ())]
    if main_inc:
        return refuse(f"the verdict is INCOMPLETE ({len(main_inc)}, "
                      f"first: {main_inc[0]})")
    if j["drift"] and not ns.accept_baseline_drift:
        return refuse(f"BASELINE DRIFT in {len(j['drift'])} file(s) (first: "
                      f"{j['drift'][0]}); pass --accept-baseline-drift to "
                      f"absorb it deliberately")
    drops = list(base_drops)
    today = time.strftime("%Y-%m-%d")
    for f in sorted((lost_files | skipped_files) & accept):
        b = (baseline or {}).get(f, {})
        n = next(r["tc"] for r in a["rows"] if r["file"] == f)
        what = (f"executed {b.get('executed')} -> {n['executed']}, "
                f"subtests {b.get('sub_executed')} -> {n['sub_executed']}")
        drops.append(f"{DROP_TAG} {f}: {what} "
                     f"(--accept-coverage-drop, {today}, run {outdir})")
        print(f"ACCEPTED COVERAGE DROP {f}: {what} (recorded in the "
              f"baseline)")
    if j["drift"]:
        drops.append(f"# BASELINE-DRIFT absorbed {today} "
                     f"(--accept-baseline-drift): "
                     + "; ".join(d.split(" (")[0] for d in j["drift"][:20]))
        print(f"ABSORBED BASELINE DRIFT in {len(j['drift'])} file(s)")
    cp, removed = emit_regular(out, a, wl, j, outdir, drops,
                               (rj or {}).get("fixed") or [],
                               (rj or {}).get("fixed_err") or [])
    for k, why in removed:
        print(f"REMOVED {k}: {why}")
    kept = sorted(set(j["skipped_now"]))
    for i in kept:
        print(f"KEPT {i} [{wl['notes'].get(i) or 'UNCLASSIFIED'}]: no longer "
              f"fails but is (partly) SKIPPED -- unverified, not fixed")
    print(f"\nwrote {out} ({len(wl['fails']) - len([k for k, _ in removed if not k.startswith('ERROR ')])} "
          f"failure entries, {len(wl['errs']) - len([k for k, _ in removed if k.startswith('ERROR ')])} error "
          f"entries; removed {len(removed)}, each named above, all FIXED; "
          f"kept {len(kept)} skipped-now entr(y/ies)) and {cp} "
          f"({len(a['rows'])} files); verdict of this run was {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
