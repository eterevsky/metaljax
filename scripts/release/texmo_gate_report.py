"""Release gate step 3 — classify the texmo correctness + perf run.

Consumes the three logs produced by scripts/release/texmo_gate.sh and the
two benchmark JSONLs, applies the gate policy, writes a markdown block and a
machine-readable record.

Both legs run through the PJRT plugin since the Stage-1 retirement
(0.11.6): correctness is `plugin-native/texmo_gate.py` (was
`scripts/texmo_check.py`), perf is `scripts/bench_texmo_pjrt.py` (was
`scripts/texmo_topconfs.py`).  The anchor re-baseline that came with the
route change is documented in scripts/release/texmo_gate.sh.

Policy
------
correctness (plugin-native/texmo_gate.py):
  * any FAIL line                                   -> gate fail
  * any ERROR                                       -> gate fail, unless it
    is known-environmental (spec matches TEXMO_KNOWN_ENV_SPEC *and* the
    message looks like a missing tokenset), which is a warning.  That
    covered the 8 tokens.32.raw_fold.* configs whose tokenset was absent
    from ~/texmo/tokens; the driver remaps the renamed tokenset
    (.raw_fold -> .fold), so the expected baseline is 106 ok / 0 errors.
    The classifier stays as a safety net — it matches either spelling.
  * any `decline` (the plugin refusing a program by name) -> warning: a
    coverage TODO, not a correctness regression.  The baseline is 0.
performance (scripts/bench_texmo_pjrt.py):
  * any error in the sweep                          -> gate fail
  * geomean(anchor/new metal ms/step) < 1 - TEXMO_GEOMEAN_TOL (default .03)
                                                    -> gate fail
  * any single config slower than TEXMO_CONFIG_TOL x (default 1.3)
                                                    -> gate fail
  * the same two thresholds against --prev-release, the last release's own
    sweep (0.12.0's gate run, notes/data/texmo-topconfs-2026-11-26.jsonl,
    since 0.12.0 shipped; 0.11.9's 2026-09-27 run before): a regression
    against the last release fails the gate even when the standing anchor
    is far behind (release rule 2).  Without --prev-release (TEXMO_PREV_RELEASE set
    empty) the step is at best WARN, and the report and the record say the
    last-release comparison was OFF.
  * a config of the anchor (or of the last release's sweep) that the new
    sweep lacks, or measured without a time, is a gate fail (outside
    --smoke, whose sweep is a filtered slice): a comparison over the
    configs that happened to survive is not a comparison.

COMPLETENESS AND PROVENANCE (fix round 4; each is a gate fail):
  correctness  the driver's "SUMMARY: ... of T" line must be there, T must be
               the number of configurations the suite CSV yields
               (plugin-native/texmo_gate.py's own configs_from_csv; 106 for
               the tracked benchmarks/texmo-suite.csv), the per-config lines
               must number T, and the driver must exit 0 -- or 1 with FAIL /
               ERROR lines to show for it.  A driver killed part-way (jetsam,
               the memory guard, a segfault) writes no SUMMARY and is never
               a pass.  The log's "plugin:" line must name the gated bundle.
  perf sweep   bench_texmo_pjrt.py must exit 0 and print its SUMMARY, whose
               ok + error must equal the sweep's record count, which must
               equal the number of configurations in --topconfs (outside
               --smoke); every record must carry this gate's identity
               (METALJAX_GATE_IDENTITY, stamped by bench_texmo_pjrt.py) and
               a start time not before the step's: a sweep left by another
               run or binary is never compared.  texmo_gate.sh removes the
               old --out file before the sweep.
  references   outside --smoke the suite CSV, top_confs, the anchor and the
               last-release sweep must be the tracked default files
               (unmodified in git), their sha256 recorded; the policy knobs
               TEXMO_GEOMEAN_TOL / TEXMO_CONFIG_TOL / TEXMO_KNOWN_ENV_SPEC /
               TEXMO_KNOWN_ENV_MSG and the driver's CHECK_TOL are honoured
               only in --smoke -- an inherited one is a gate fail outside it
               (gatelib.sh refuses them at the step start too).

Exit: 0 pass, 1 gate fail, 2 harness error.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# The policy (defaults); an environment override is honoured only in --smoke
# (see the module docstring) -- policy() below.
DEFAULT_KNOBS = {
    "TEXMO_KNOWN_ENV_SPEC": r"tokens\.\d+\.(raw_)?fold",
    "TEXMO_KNOWN_ENV_MSG": (r"(FileNotFoundError|No such file|not found|"
                            r"Unknown token|tokenset|tokens32|KeyError|"
                            r"Errno 2)"),
    "TEXMO_GEOMEAN_TOL": "0.03",
    "TEXMO_CONFIG_TOL": "1.3",
}
# read by plugin-native/texmo_gate.py itself (the correctness tolerance)
DRIVER_KNOBS = ("CHECK_TOL", "TEXMO_DIR")
KNOWN_ENV_SPEC = DEFAULT_KNOBS["TEXMO_KNOWN_ENV_SPEC"]
KNOWN_ENV_MSG = DEFAULT_KNOBS["TEXMO_KNOWN_ENV_MSG"]
GEOMEAN_TOL = float(DEFAULT_KNOBS["TEXMO_GEOMEAN_TOL"])
CONFIG_TOL = float(DEFAULT_KNOBS["TEXMO_CONFIG_TOL"])

# The tracked references a release gate uses (texmo_gate.sh's defaults --
# gatetools_test.py checks the two agree).
DEFAULT_REFS = {
    "suite_csv": "benchmarks/texmo-suite.csv",
    "topconfs": "top_confs.jsonl",
    "anchor": "notes/data/topconfs16k-metal-2026-08-22.jsonl",
    # the last release's own sweep: 0.12.0's gate run (frozen-0120rc2-
    # 07ccf7b6, jax 0.12.0.1, macOS 27.2.1); move it after a release ships
    "prev_release": "notes/data/texmo-topconfs-2026-11-26.jsonl",
}


def policy(smoke):
    """-> (problems) and sets the module policy from the environment in
    --smoke only."""
    global KNOWN_ENV_SPEC, KNOWN_ENV_MSG, GEOMEAN_TOL, CONFIG_TOL
    set_knobs = [k for k in (*DEFAULT_KNOBS, *DRIVER_KNOBS)
                 if k in os.environ]
    if not smoke:
        return [f"inherited {k}={os.environ[k]!r}: a release gate judges "
                f"with the default policy (honoured only in --smoke)"
                for k in set_knobs]
    env = {k: os.environ.get(k, v) for k, v in DEFAULT_KNOBS.items()}
    KNOWN_ENV_SPEC = env["TEXMO_KNOWN_ENV_SPEC"]
    KNOWN_ENV_MSG = env["TEXMO_KNOWN_ENV_MSG"]
    GEOMEAN_TOL = float(env["TEXMO_GEOMEAN_TOL"])
    CONFIG_TOL = float(env["TEXMO_CONFIG_TOL"])
    return []


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _plugin_identity():
    spec = importlib.util.spec_from_file_location(
        "plugin_identity", ROOT / "scripts" / "release" / "plugin_identity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PI = _plugin_identity()


def git_clean(path):
    """None if `path` is tracked and byte-identical to HEAD's blob in ROOT's
    git, else why (plugin_identity.tracked_unmodified -- the helper the jax
    and model steps share since fix round 5)."""
    return PI.tracked_unmodified(path, ROOT)[0]


def reference_problems(refs, smoke):
    """refs {name: path or None} -> (problems, record {name: {path,
    sha256}})."""
    problems, rec = [], {}
    for name, path in refs.items():
        if path is None:
            rec[name] = None
            continue
        p = Path(path)
        rec[name] = {"path": str(p.resolve()) if p.exists() else str(p),
                     "sha256": sha256(p) if p.is_file() else None}
        if smoke:
            continue
        want = (ROOT / DEFAULT_REFS[name]).resolve()
        if not p.exists() or p.resolve() != want:
            problems.append(f"{name} is {path}, not the tracked {want}: a "
                            f"release gate uses the tracked reference")
            continue
        why = git_clean(p)
        if why:
            problems.append(f"{name}: {why}")
    return problems, rec


def expected_suite_configs(suite_csv):
    """How many configurations plugin-native/texmo_gate.py runs from
    `suite_csv` -- its own reader, loaded read-only."""
    path = ROOT / "plugin-native" / "texmo_gate.py"
    spec = importlib.util.spec_from_file_location("texmo_gate_driver", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if str(suite_csv).endswith(".jsonl"):
        return len(mod.configs_from_jsonl(str(suite_csv)))
    return len(mod.configs_from_csv(str(suite_csv)))


def topconfs_count(path):
    """Configurations bench_texmo_pjrt.py reads from a JSONL / suite CSV."""
    if str(path).endswith(".jsonl"):
        return sum(1 for l in open(path) if l.strip())
    return expected_suite_configs(path)

LINE_RE = re.compile(r"^(ok~?|decline|FAIL|ERROR)\s+(\S+)\s+(.*)$")
# plugin-native/texmo_gate.py: "SUMMARY: N ok (M via sensitivity scaling),
# D decline, F FAIL, E error, of T"
CHECK_SUM_RE = re.compile(
    r"SUMMARY:\s+(\d+) ok\s+\((\d+) via[^)]*\),\s+(\d+) decline,\s+"
    r"(\d+) FAIL,\s+(\d+) error(?:,\s+of\s+(\d+))?")
CHECK_PLUGIN_RE = re.compile(r"^plugin: (.+?) \([\d.]+ MB\)$", re.M)
# scripts/bench_texmo_pjrt.py: "SUMMARY: N ok, E error -> path"
BENCH_SUM_RE = re.compile(r"SUMMARY:\s+(\d+) ok,\s+(\d+) error")


def _load_comparator():
    """Reuse the tracked comparator's own load()/geomean() (interface parity)."""
    path = ROOT / "scripts" / "texmo_topconfs_compare.py"
    spec = importlib.util.spec_from_file_location("texmo_topconfs_compare", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_check(path):
    rows = {"ok": [], "ok~": [], "decline": [], "FAIL": [], "ERROR": []}
    env_re = re.compile(KNOWN_ENV_SPEC)
    msg_re = re.compile(KNOWN_ENV_MSG)
    summary = None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = CHECK_SUM_RE.search(line)
        if m:
            summary = tuple(int(x) if x is not None else None
                            for x in m.groups())
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        tag, name, rest = m.group(1), m.group(2), m.group(3)
        spec, msg = rest[:46].strip(), rest[46:].strip()
        rec = {"name": name, "spec": spec, "detail": msg}
        if tag == "ERROR":
            rec["known_env"] = bool(env_re.search(spec) and msg_re.search(msg))
        rows[tag].append(rec)
    return rows, summary


def sweep_records(path):
    """The new sweep's records (bench_texmo_pjrt.py JSONL) -> list."""
    out = []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append({"_unparsable": line[:80]})
    return out


def parse_topconfs(path):
    """(summary tuple, error lines) from the bench log.

    bench_texmo_pjrt writes one line per config; a failed config carries
    its exception text in the ms_step column, so the error LINES are found
    through the JSONL, not the log -- here we only take the summary and any
    line that names a Python exception.
    """
    txt = Path(path).read_text(errors="replace")
    m = BENCH_SUM_RE.search(txt)
    errs = [l for l in txt.splitlines()
            if re.search(r"\b(Error|Exception|UNIMPLEMENTED|Traceback)\b", l)]
    return (tuple(int(x) for x in m.groups()) if m else None), [], errs


def perf_gate(anchor, new):
    cmp_mod = _load_comparator()
    old, cur = cmp_mod.load(anchor, "metal"), cmp_mod.load(new, "metal")
    keys = sorted(set(old) & set(cur), key=lambda k: old[k]["weights"])
    ratios = [(k, old[k]["ms"] / cur[k]["ms"]) for k in keys
              if old[k].get("ms") and cur[k].get("ms")]
    cold, cnew = cmp_mod.load(anchor, "cpu"), cmp_mod.load(new, "cpu")
    cpu = [cold[k]["ms"] / cnew[k]["ms"] for k in set(cold) & set(cnew)
           if cold[k].get("ms") and cnew[k].get("ms")]
    gm = cmp_mod.geomean([r for _, r in ratios])
    gm_cpu = cmp_mod.geomean(cpu)
    worst = sorted(ratios, key=lambda kr: kr[1])[:8]
    best = sorted(ratios, key=lambda kr: -kr[1])[:5]
    over = [(k, r) for k, r in ratios if r < 1.0 / CONFIG_TOL]
    missing = sorted(set(old) - set(cur), key=lambda k: old[k]["weights"])
    unmeasured = [k for k in keys
                  if old[k].get("ms") and not cur[k].get("ms")]
    return {
        "missing": [list(k) for k in missing],
        "unmeasured": [list(k) for k in unmeasured],
        "matched": len(ratios), "only_anchor": len(old) - len(keys),
        "only_new": len(cur) - len(keys),
        "geomean": gm, "geomean_cpu": gm_cpu,
        "worst": [(list(k), r, old[k]["ms"], cur[k]["ms"]) for k, r in worst],
        "best": [(list(k), r, old[k]["ms"], cur[k]["ms"]) for k, r in best],
        "over_threshold": [(list(k), r, old[k]["ms"], cur[k]["ms"])
                           for k, r in over],
        "improved_5pct": sum(1 for _, r in ratios if r > 1.05),
        "regressed_5pct": sum(1 for _, r in ratios if r < 0.95),
    }


def coverage_problems(res, label, smoke):
    """configs of `label` the new sweep lacks or did not time."""
    if smoke or not res:
        return []
    out = []
    if res["missing"]:
        out.append(f"{len(res['missing'])} config(s) of {label} missing from "
                   f"the new sweep (e.g. {fmt_cfg(res['missing'][0])})")
    if res["unmeasured"]:
        out.append(f"{len(res['unmeasured'])} config(s) of {label} have no "
                   f"time in the new sweep (e.g. "
                   f"{fmt_cfg(res['unmeasured'][0])})")
    return out


def fmt_cfg(k):
    # spec strings contain '|' — escape it or the markdown table breaks
    spec = k[0][:46].replace("|", "\\|")
    return f"`{spec}` {k[1]} b{k[2]} l{k[3]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-log", required=True)
    ap.add_argument("--check-rc", type=int, default=0)
    ap.add_argument("--topconfs-log", required=True)
    ap.add_argument("--topconfs-rc", type=int, default=0)
    ap.add_argument("--compare-log", required=True)
    ap.add_argument("--compare-rc", type=int, default=0)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--prev-release", default=None,
                    help="the last release's own sweep (same thresholds)")
    ap.add_argument("--prev-label", default="last release")
    ap.add_argument("--seconds", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--suite-csv", default=str(ROOT / DEFAULT_REFS["suite_csv"]),
                    help="the CSV the correctness driver ran")
    ap.add_argument("--topconfs", default=str(ROOT / DEFAULT_REFS["topconfs"]),
                    help="the configurations the perf sweep ran")
    ap.add_argument("--identity", default=None,
                    help="the gate identity every sweep record must carry "
                         "(texmo_gate.sh: $METALJAX_GATE_IDENTITY)")
    ap.add_argument("--plugin", default=None,
                    help="the gated plugin path the check log must name")
    ap.add_argument("--start", type=float, default=None,
                    help="the step's start (epoch s): no sweep record may "
                         "predate it")
    ap.add_argument("--loader-sha256", default=None,
                    help="the gate identity's loader hash: every sweep "
                         "record's and the correctness driver's own loader "
                         "stamp must equal it (fix round 5)")
    ap.add_argument("--check-stamp", default=None,
                    help="the loader stamp scripts/release/stamp_run.py "
                         "wrote for the correctness driver's process")
    ns = ap.parse_args()

    problems, warnings = [], []
    problems.extend(policy(ns.smoke))
    ref_probs, refs = reference_problems(
        {"suite_csv": ns.suite_csv, "topconfs": ns.topconfs,
         "anchor": ns.anchor, "prev_release": ns.prev_release}, ns.smoke)
    problems.extend(ref_probs)
    if not ns.smoke and not ns.identity:
        problems.append("no --identity: the perf sweep's provenance cannot "
                        "be checked (release rule 1)")

    if not Path(ns.check_log).exists():
        print(f"HARNESS ERROR: missing {ns.check_log}")
        return 2
    check, check_sum = parse_check(ns.check_log)
    n_ok = len(check["ok"]) + len(check["ok~"])
    env_errs = [r for r in check["ERROR"] if r.get("known_env")]
    bad_errs = [r for r in check["ERROR"] if not r.get("known_env")]
    if check["FAIL"]:
        problems.append(f"texmo_gate: {len(check['FAIL'])} FAIL")
    if bad_errs:
        problems.append(f"texmo_gate: {len(bad_errs)} unclassified ERROR")
    if env_errs:
        warnings.append(f"texmo_gate: {len(env_errs)} known-environmental "
                        f"ERROR (raw_fold tokensets missing)")
    if check["decline"]:
        warnings.append(f"texmo_gate: {len(check['decline'])} decline "
                        f"(plugin coverage TODO; baseline is 0)")
    # completeness of the correctness run (a driver killed part-way prints
    # no SUMMARY; a reduced CSV prints a small one)
    n_lines = n_ok + len(check["decline"]) + len(check["FAIL"]) + \
        len(check["ERROR"])
    expected = None
    try:
        expected = expected_suite_configs(ns.suite_csv)
    except Exception as e:  # noqa: BLE001 -- recorded as a problem
        problems.append(f"cannot count the suite CSV's configurations "
                        f"({ns.suite_csv}): {type(e).__name__}: {e}")
    if check_sum is None:
        problems.append("texmo_gate: no SUMMARY line -- the driver did not "
                        "finish (killed, crashed or truncated log)")
    else:
        total = check_sum[5]
        if total is None:
            problems.append("texmo_gate: SUMMARY line without 'of T'")
        elif expected is not None and total != expected:
            problems.append(f"texmo_gate: checked {total} configs, the suite "
                            f"CSV yields {expected}")
        if (total is not None and n_lines != total) or \
                check_sum[0] + check_sum[2] + check_sum[3] + check_sum[4] \
                != (total if total is not None else n_lines):
            problems.append(f"texmo_gate: {n_lines} per-config lines, SUMMARY "
                            f"says {check_sum}")
    if expected is not None and n_lines != expected:
        problems.append(f"texmo_gate: {n_lines} configs reported, the suite "
                        f"CSV yields {expected}")
    if ns.check_rc != 0 and not (ns.check_rc == 1 and (check["FAIL"]
                                                        or check["ERROR"])):
        problems.append(f"texmo_gate driver rc={ns.check_rc} (only 0, or 1 "
                        f"with FAIL/ERROR lines, is a finished run)")
    cplug = CHECK_PLUGIN_RE.search(Path(ns.check_log).read_text(
        errors="replace"))
    check_plugin = cplug.group(1) if cplug else None
    if ns.plugin and (check_plugin is None or os.path.realpath(check_plugin)
                      != os.path.realpath(ns.plugin)):
        problems.append(f"texmo_gate measured plugin {check_plugin}, not the "
                        f"gated {ns.plugin}")

    top_sum, top_fails, top_errs = parse_topconfs(ns.topconfs_log)
    if top_sum and top_sum[1]:
        problems.append(f"bench_texmo_pjrt: {top_sum[1]} error")
    elif top_errs:
        problems.append(f"bench_texmo_pjrt: {len(top_errs)} error line(s)")
    # completeness + provenance of the perf sweep
    if ns.topconfs_rc != 0:
        problems.append(f"bench_texmo_pjrt rc={ns.topconfs_rc}: the sweep did "
                        f"not finish")
    if top_sum is None:
        problems.append("bench_texmo_pjrt: no SUMMARY line -- the sweep did "
                        "not finish (killed, crashed or truncated log)")
    recs = sweep_records(ns.new) if Path(ns.new).is_file() else []
    if not Path(ns.new).is_file():
        problems.append(f"no sweep file {ns.new}")
    if top_sum is not None and top_sum[0] + top_sum[1] != len(recs):
        problems.append(f"bench_texmo_pjrt: SUMMARY {top_sum[0]} ok + "
                        f"{top_sum[1]} error, the sweep file holds "
                        f"{len(recs)} records")
    n_topconfs = None
    try:
        n_topconfs = topconfs_count(ns.topconfs)
    except Exception as e:  # noqa: BLE001
        problems.append(f"cannot count {ns.topconfs}: {type(e).__name__}: "
                        f"{e}")
    if not ns.smoke and n_topconfs is not None and len(recs) != n_topconfs:
        problems.append(f"the sweep holds {len(recs)} records, "
                        f"{ns.topconfs} has {n_topconfs} configurations")
    if ns.identity:
        foreign = [r for r in recs if r.get("gate_identity") != ns.identity]
        if foreign:
            problems.append(
                f"{len(foreign)} of {len(recs)} sweep record(s) do not carry "
                f"this gate's identity {ns.identity[:16]} (e.g. "
                f"{(foreign[0].get('gate_identity') or 'none')[:16]}): a "
                f"sweep of another run or binary is never compared")
    if ns.start is not None:
        old = [r for r in recs
               if not isinstance(r.get("run_started"), (int, float))
               or r["run_started"] < ns.start - 1]
        if old:
            problems.append(f"{len(old)} sweep record(s) started before this "
                            f"step (or carry no start time)")
    # fix round 5: the loader each measured process RAN, stamped from inside
    # it, is the identity's (the sweep's records; the correctness driver via
    # stamp_run.py)
    if not ns.smoke and not ns.loader_sha256:
        problems.append("no --loader-sha256: the loader the measured "
                        "processes ran cannot be checked (release rule 1)")
    if ns.loader_sha256:
        lp = []
        for r in recs:
            lp.extend(PI.loader_problems(r.get("loader"), ns.loader_sha256,
                                         "perf sweep"))
        if lp:
            problems.append(f"{len(lp)} sweep loader problem(s), first: "
                            f"{lp[0]}")
        stamp = None
        if ns.check_stamp and Path(ns.check_stamp).is_file():
            try:
                stamp = json.loads(Path(ns.check_stamp).read_text()).get(
                    "loader")
            except ValueError:
                stamp = None
        if ns.check_stamp or not ns.smoke:
            problems.extend(PI.loader_problems(
                stamp, ns.loader_sha256, "correctness driver"))

    perf, perf_err = None, None
    try:
        perf = perf_gate(ns.anchor, ns.new)
    except Exception as e:  # missing/short jsonl, etc.
        perf_err = f"{type(e).__name__}: {e}"
        problems.append(f"perf comparison unavailable ({perf_err})")

    if perf and perf["matched"]:
        if perf["geomean"] < 1.0 - GEOMEAN_TOL:
            problems.append(
                f"geomean {perf['geomean']:.4f}x < {1 - GEOMEAN_TOL:.2f} "
                f"(>{GEOMEAN_TOL:.0%} regression vs anchor)")
        if perf["over_threshold"]:
            problems.append(f"{len(perf['over_threshold'])} config(s) more than "
                            f"{CONFIG_TOL}x slower than anchor")
    elif perf is not None and not perf["matched"]:
        problems.append("perf comparison matched 0 configs")
    problems.extend(coverage_problems(perf, "the anchor", ns.smoke))

    prev, prev_err = None, None
    if ns.prev_release:
        try:
            prev = perf_gate(ns.prev_release, ns.new)
        except Exception as e:
            prev_err = f"{type(e).__name__}: {e}"
            problems.append(f"comparison with {ns.prev_label} unavailable "
                            f"({prev_err})")
        if prev and prev["matched"]:
            if prev["geomean"] < 1.0 - GEOMEAN_TOL:
                problems.append(
                    f"geomean {prev['geomean']:.4f}x vs {ns.prev_label} < "
                    f"{1 - GEOMEAN_TOL:.2f} (>{GEOMEAN_TOL:.0%} regression "
                    f"against the last release)")
            if prev["over_threshold"]:
                problems.append(f"{len(prev['over_threshold'])} config(s) "
                                f"more than {CONFIG_TOL}x slower than "
                                f"{ns.prev_label}")
        elif prev is not None:
            problems.append(f"comparison with {ns.prev_label} matched 0 "
                            f"configs")
        problems.extend(coverage_problems(prev, ns.prev_label, ns.smoke))
    else:
        warnings.append("the last-release comparison is OFF "
                        "(TEXMO_PREV_RELEASE is empty): only the standing "
                        "anchor was compared, which lags the last release")

    status = "FAIL" if problems else ("WARN" if warnings else "PASS")

    L = []
    L.append(f"### Step 3 — texmo (correctness + perf): **{status}**")
    L.append("")
    if ns.smoke:
        L.append("> SMOKE RUN — a 2-3 config slice, not a release-valid gate.")
        L.append("")
    if ns.seconds:
        L.append(f"- wall: {float(ns.seconds) / 60:.1f} min")
    L.append(f"- references: suite CSV `{ns.suite_csv}` "
             f"({expected} configs), top_confs `{ns.topconfs}` "
             f"({n_topconfs} configs), sweep `{ns.new}` ({len(recs)} records"
             + (f", identity `{ns.identity[:16]}`" if ns.identity else "")
             + ")")
    L.append(f"- **correctness** (`plugin-native/texmo_gate.py`): {n_ok} ok "
             f"({len(check['ok~'])} via sensitivity scaling), "
             f"{len(check['decline'])} decline, "
             f"{len(check['FAIL'])} FAIL, {len(bad_errs)} unexpected error, "
             f"{len(env_errs)} known-environmental error"
             + (f" · script summary line: {check_sum[0]} ok / "
                f"{check_sum[2]} decline / {check_sum[3]} FAIL / "
                f"{check_sum[4]} error" if check_sum else ""))
    if top_sum:
        L.append(f"- **perf sweep** (`scripts/bench_texmo_pjrt.py`): "
                 f"{top_sum[0]} ok, {top_sum[1]} error → `{ns.new}`")
    if perf and perf["matched"]:
        L.append(f"- **geomean vs anchor** (`{Path(ns.anchor).name}`, old/new, "
                 f">1 = faster): **{perf['geomean']:.4f}x** over "
                 f"{perf['matched']} matched configs "
                 f"(CPU control {perf['geomean_cpu']:.4f}x); "
                 f"improved >5%: {perf['improved_5pct']}, "
                 f"regressed >5%: {perf['regressed_5pct']}")
        L.append(f"- thresholds: geomean ≥ {1 - GEOMEAN_TOL:.2f}x, "
                 f"no config > {CONFIG_TOL}x slower "
                 f"(`TEXMO_GEOMEAN_TOL` / `TEXMO_CONFIG_TOL`)")
    if not ns.prev_release:
        L.append("- **WARN: the last-release comparison is OFF** "
                 "(`TEXMO_PREV_RELEASE` empty) -- a regression against the "
                 "last release would not be seen")
    if prev and prev["matched"]:
        L.append(f"- **geomean vs {ns.prev_label}** "
                 f"(`{Path(ns.prev_release).name}`): "
                 f"**{prev['geomean']:.4f}x** over {prev['matched']} matched "
                 f"configs (CPU control {prev['geomean_cpu']:.4f}x); "
                 f"improved >5%: {prev['improved_5pct']}, regressed >5%: "
                 f"{prev['regressed_5pct']}; same thresholds")
    L.append("")

    if check["FAIL"] or bad_errs:
        L.append("**Correctness problems (gate-fail):**")
        L.append("")
        for r in check["FAIL"]:
            L.append(f"- FAIL `{r['name']}` `{r['spec']}` — {r['detail']}")
        for r in bad_errs:
            L.append(f"- ERROR `{r['name']}` `{r['spec']}` — {r['detail']}")
        L.append("")
    if env_errs:
        L.append(f"<details><summary>Known-environmental errors "
                 f"({len(env_errs)}) — missing tokensets in ~/texmo/tokens, "
                 f"not a metaljax defect</summary>")
        L.append("")
        for r in env_errs:
            L.append(f"- `{r['name']}` `{r['spec']}` — {r['detail']}")
        L.append("")
        L.append("</details>")
        L.append("")
    if check["decline"]:
        L.append(f"<details><summary>Declines ({len(check['decline'])}) — "
                 f"programs the plugin refused by name; a coverage TODO, "
                 f"not a correctness regression</summary>")
        L.append("")
        for r in check["decline"]:
            L.append(f"- `{r['name']}` `{r['spec']}` — {r['detail']}")
        L.append("")
        L.append("</details>")
        L.append("")
    if top_fails or top_errs:
        L.append("**Perf-sweep problems:**")
        L.append("")
        for l in (top_fails + top_errs)[:20]:
            L.append(f"- `{l.strip()[:160]}`")
        L.append("")

    if perf and perf["matched"]:
        if perf["over_threshold"]:
            L.append(f"**Configs beyond the {CONFIG_TOL}x single-config "
                     f"threshold:**")
            L.append("")
            for k, r, o, n in perf["over_threshold"]:
                L.append(f"- {1 / r:.2f}x slower — {fmt_cfg(k)} "
                         f"({o} → {n} ms/step)")
            L.append("")
        if prev and prev["over_threshold"]:
            L.append(f"**Configs beyond the {CONFIG_TOL}x threshold against "
                     f"{ns.prev_label}:**")
            L.append("")
            for k, r, o, n in prev["over_threshold"]:
                L.append(f"- {1 / r:.2f}x slower — {fmt_cfg(k)} "
                         f"({o} → {n} ms/step)")
            L.append("")
        L.append("| | config | anchor ms | new ms | ratio |")
        L.append("|---|---|---:|---:|---:|")
        for k, r, o, n in perf["worst"]:
            L.append(f"| worst | {fmt_cfg(k)} | {o} | {n} | {r:.3f}x |")
        for k, r, o, n in perf["best"][:3]:
            L.append(f"| best | {fmt_cfg(k)} | {o} | {n} | {r:.3f}x |")
        L.append("")

    L.append(f"Raw: `{ns.check_log}`, `{ns.topconfs_log}`, `{ns.compare_log}`; "
             f"data `{ns.new}` (commit under notes/data/)")
    md = "\n".join(L)
    print(md)

    if ns.md:
        Path(ns.md).write_text(md + "\n")
    if ns.json:
        Path(ns.json).write_text(json.dumps({
            "step": "texmo",
            "title": "Step 3 — texmo correctness + perf",
            "status": status,
            "smoke": ns.smoke,
            "seconds": float(ns.seconds) if ns.seconds else None,
            "headline": (f"{n_ok} ok / {len(check['FAIL'])} FAIL / "
                         f"{len(bad_errs)} unexpected err "
                         f"({len(env_errs)} env), geomean "
                         + (f"{perf['geomean']:.4f}x" if perf and perf["matched"]
                            else "n/a")
                         + (f" (vs {ns.prev_label}: {prev['geomean']:.4f}x)"
                            if prev and prev["matched"] else "")),
            "problems": problems,
            "warnings": warnings,
            "check": {"ok": n_ok, "fail": len(check["FAIL"]),
                      "declines": [r["name"] for r in check["decline"]],
                      "env_errors": [r["name"] for r in env_errs],
                      "other_errors": [r["name"] for r in bad_errs],
                      "summary_line": check_sum},
            "topconfs": {"summary_line": top_sum,
                         "fails": top_fails[:20], "errors": top_errs[:20]},
            "perf": perf, "perf_error": perf_err,
            "prev_release": {"path": ns.prev_release, "label": ns.prev_label,
                             "off": not ns.prev_release,
                             "perf": prev, "error": prev_err},
            "anchor": ns.anchor, "new": ns.new,
            "identity": ns.identity,
            "loader_sha256": ns.loader_sha256,
            "check_stamp": ns.check_stamp,
            "references": refs,
            "expected_configs": {"correctness": expected,
                                 "perf": n_topconfs},
            "sweep_records": len(recs),
            "check_plugin": check_plugin,
            "env": {k: v for k, v in sorted(os.environ.items())
                    if k.startswith(("TEXMO_", "CHECK_TOL", "BENCH_",
                                     "JAX_", "METALJAX_", "MLX_"))},
            "markdown": md,
            "logs": {"check": ns.check_log, "topconfs": ns.topconfs_log,
                     "compare": ns.compare_log},
        }, indent=1) + "\n")

    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
