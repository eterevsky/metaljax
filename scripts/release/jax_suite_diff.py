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

<run-outdir> is what scripts/run_jax_tests.py wrote (run.json, selection.txt,
per test file a .log and an .outcomes.json, summary.csv).  The pin -- which
tests tree, which whitelist -- has ONE source: run_jax_tests.PIN_DIR (today
"jax-v0.12.0.1"); the default whitelist is notes/data/pinned-<version>-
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
              columns, or no baseline.  INCOMPLETE is never PASS.
  REGRESSION-ACCEPTED  none of the above, and some failing test is
              whitelisted "ACCEPTED-REGRESSION: <sign-off>" -- its own
              status and exit code; the report names every such id.
  PASS        none of the above.

FIXED -- a whitelisted FAILED id whose own report is PASSED (or XPASS) with no
failed AND no skipped subtest, a whitelisted "ERROR <id>" that ran without an error, a
whitelisted collection error whose file now collects -- never fails the
gate: listed for removal from the whitelist when Oleg approves the release.
Ids of incomplete files are reported as unverified, never as fixed.

Exit: 0 PASS, 1 REGRESSION, 3 INCOMPLETE, 4 REGRESSION-ACCEPTED,
2 harness/usage error or a refused --emit-whitelist.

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
    """'jax-v0.12.0.1/tests/a_test.py::T::t' -> 'a_test.py::T::t'."""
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


def analyse(outdir, smoke):
    """Parse a run directory.  -> dict (never raises on bad runs)."""
    outdir = Path(outdir)
    a = {"incomplete": [], "failures": set(), "errors": set(),
         "files": [], "complete_files": set(), "rows": [], "meta": {},
         "ran": {}, "collect": {}, "subfailed": {}, "subskipped": {}}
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
        problems = []
        log = outdir / R.log_name(rel)
        if not log.exists():
            inc.append(f"{rel}: no log (file never ran)")
            continue
        p = R.parse_pytest_output(log.read_text(errors="replace"))
        c = p["counts"]
        o = R.load_outcomes(outdir / R.outcomes_name(rel))
        row = csv_rows.get(rel)
        rc = int(row["rc"]) if row and row.get("rc") not in (None, "") else None
        if not p["complete"]:
            problems.append("no pytest final line (crash, timeout or "
                            "truncated log)")
        if p["unknown"]:
            problems.append(f"unknown count words {p['unknown']}")
        if row is None:
            if csv_rows:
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
            a["ran"].update(o["ids"])
            a["collect"].update(o["collect"])
            a["subfailed"].update(sub)
            a["subskipped"].update(o.get("subskipped") or {})
            tc = o["test_counts"]
        bad_ids = [i for i in failed | errors
                   if not i.startswith(prefix + "/")]
        if bad_ids:
            problems.append(f"{len(bad_ids)} id(s) outside {prefix}/: "
                            f"{bad_ids[:2]}")
        a["failures"].update(failed)
        a["errors"].update(errors)
        a["rows"].append({"file": rel, **c, "rc": rc, "tc": tc,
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


def judge(a, wl, baseline, smoke, collected=None):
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

    if foreign:
        # a whitelist for another tree: the comparison itself is meaningless
        # (every failure would read "new", every pass "fixed")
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
            "foreign": foreign, "new_fail": new_fail, "new_err": new_err,
            "lost": lost, "lost_items": lost_items, "skipped_now": skipped_now,
            "unvetted": unvetted, "accepted": accepted,
            "malformed": malformed,
            "fixed_fail": fixed_fail, "fixed_err": fixed_err,
            "bogus_err": bogus_err, "unverified": unverified,
            "unresolved": unresolved, "still": still,
            "skip_accepted": skip_accepted,
            "still_fail": still_fail, "still_err": still_err,
            "out_of_scope": out_of_scope}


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


def emit_regular(path, a, wl, j, run_dir, drops):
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
    removed = ([(i, "FIXED: its own report PASSED, no failed or skipped "
                    "subtest") for i in sorted(fixed_f)]
               + [(f"ERROR {i}", "FIXED: ran without an error")
                  for i in sorted(fixed_e)])
    lines = _header(a, run_dir, path, "regenerated")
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
                    help="with --emit-whitelist: absorb collected-count "
                    "drift (recorded in the csv header)")
    ap.add_argument("--bootstrap", action="store_true",
                    help="with --emit-whitelist and --previous: a pin move")
    ap.add_argument("--previous", default=None,
                    help="--bootstrap: the previous pin's whitelist")
    ns = ap.parse_args()

    outdir = Path(ns.outdir)
    if not outdir.is_dir():
        print(f"HARNESS ERROR: no run directory {outdir}")
        return 2
    if ns.bootstrap and not (ns.emit_whitelist and ns.previous):
        print("HARNESS ERROR: --bootstrap needs --emit-whitelist and "
              "--previous")
        return 2
    if (ns.accept_coverage_drop or ns.accept_baseline_drift) and \
            not ns.emit_whitelist:
        print("HARNESS ERROR: --accept-* only qualify --emit-whitelist")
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
    j = judge(a, wl, baseline, ns.smoke, listing)
    inc = j["incomplete"]
    if ns.driver_rc not in (0, None):
        inc.append(f"driver rc={ns.driver_rc}")
        run_problems.append(f"driver rc={ns.driver_rc}")
        if j["status"] in ("PASS", "REGRESSION-ACCEPTED"):
            j["status"] = "INCOMPLETE"
    # the reference is the pin's own (fix round 4): outside --smoke a
    # verdict against any other whitelist / baseline file is not a gate's
    ref_problems = reference_problems(ns.whitelist, counts_p, ns.smoke)
    refs, content_problems = reference_content(ns.whitelist, counts_p)
    if not ns.smoke:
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

    L = []
    L.append(f"### Step 2 — JAX pinned suite (`{prefix}`): **{status}**")
    L.append("")
    if ns.smoke:
        L.append("> SMOKE RUN — a filtered subset, not a release-valid gate.")
        L.append("")
    if status == "REGRESSION-ACCEPTED":
        L.append(f"> **REGRESSION-ACCEPTED — not a PASS.** {len(j['accepted'])} "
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
    L.append(f"- **NEW failures: {len(new_fail)} · NEW errors: "
             f"{len(new_err)} · UNVETTED: {len(j['unvetted'])} · COVERAGE "
             f"LOST: {len(lost)} · ACCEPTED REGRESSIONS: "
             f"{len(j['accepted'])}** · fixed (remove from whitelist): "
             f"{len(fixed)} · still failing: {len(j['still'])} · unverified "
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
    if j["accepted"]:
        L.append("**ACCEPTED REGRESSIONS (known regressions carried into the "
                 "release; each entry names where Oleg's sign-off is "
                 "recorded):**")
        L.append("")
        for k, where in j["accepted"]:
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
        Path(ns.json).write_text(json.dumps({
            "step": "jax_suite",
            "title": "Step 2 — JAX pinned suite",
            "status": status,
            "smoke": ns.smoke,
            "seconds": float(ns.seconds) if ns.seconds else None,
            "headline": (f"{tot['passed']} passed / {tot['failed']} failed "
                         f"({pct:.2f}%), {len(new_fail)} new failures, "
                         f"{len(new_err)} new errors, {len(j['unvetted'])} "
                         f"unvetted, {len(lost)} coverage lost, "
                         f"{len(j['accepted'])} accepted regressions, "
                         f"{len(fixed)} fixed"
                         + (f", INCOMPLETE ({len(inc) + len(j['drift'])})"
                            if inc or j["drift"] else "")),
            "totals": tot,
            "test_totals": ttot,
            "new_failures": new_fail,
            "new_errors": new_err,
            "unvetted": j["unvetted"],
            "accepted_regressions": [{"id": k, "signoff": w}
                                     for k, w in j["accepted"]],
            "coverage_lost": lost,
            "baseline_drift": j["drift"],
            "fixed": fixed,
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
            "markdown": md,
            "logs": {"run_dir": str(outdir), "driver_log": ns.driver_log},
        }, indent=1) + "\n")

    if not ns.emit_whitelist:
        return EXIT[status]
    return emit(ns, a, wl, j, status, run_problems, baseline, base_drops,
                outdir)


def refuse(msg):
    print(f"\nREFUSED --emit-whitelist (nothing written): {msg}")
    return 2


def emit(ns, a, wl, j, status, run_problems, baseline, base_drops, outdir):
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
    if j["new_fail"] or j["new_err"] or j["unvetted"] or unaccepted:
        return refuse(
            f"the run is a REGRESSION against {Path(ns.whitelist).name} + "
            f"its baseline ({len(j['new_fail'])} new failures, "
            f"{len(j['new_err'])} new errors, {len(j['unvetted'])} unvetted, "
            f"coverage lost in {unaccepted[:3]}); a regression is fixed or "
            f"whitelisted with a class by a human -- regeneration never "
            f"absorbs it")
    if j["incomplete"]:
        return refuse(f"the verdict is INCOMPLETE ({len(j['incomplete'])}, "
                      f"first: {j['incomplete'][0]})")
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
    cp, removed = emit_regular(out, a, wl, j, outdir, drops)
    for k, why in removed:
        print(f"REMOVED {k}: {why}")
    kept = sorted(set(j["skipped_now"]))
    for i in kept:
        print(f"KEPT {i} [{wl['notes'].get(i) or 'UNCLASSIFIED'}]: no longer "
              f"fails but is (partly) SKIPPED -- unverified, not fixed")
    print(f"\nwrote {out} ({len(wl['fails']) - len(j['fixed_fail'])} "
          f"failure entries, {len(wl['errs']) - len(j['fixed_err'])} error "
          f"entries; removed {len(removed)}, each named above, all FIXED; "
          f"kept {len(kept)} skipped-now entr(y/ies)) and {cp} "
          f"({len(a['rows'])} files); verdict of this run was {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
