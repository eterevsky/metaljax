"""Release gate step 5 — consolidate every gate step into one report.

    .venv/bin/python scripts/release/summary.py \
        [--gate-dir ~/.cache/metaljax-bench/logs/release-gate/<date>] \
        [--out summary.md] [--smoke]

Reads the per-step records the wrappers wrote (jax_suite.json,
texmo_gate.json, model_gate.json — with a `-smoke` suffix in smoke mode) plus
steps.tsv (per-step wall time / exit status written by run_gates.sh) and
emits ONE markdown report: overall verdict, per-step PASS/FAIL with wall
time, new-failure lists, perf tables, links to every raw log.

Steps whose record is missing are reported as NOT RUN rather than silently
dropped.

Overall verdict (release rules 1 and 2):
  REGRESSION  any step FAIL or REGRESSION (a regression is never a PASS;
              releasing over one needs Oleg's explicit confirmation AND the
              regression stated in the gate report itself);
  INCOMPLETE  otherwise, any step that is not PASS/WARN/REGRESSION-ACCEPTED
              (ERROR, NOT RUN, INCOMPLETE, or any status this script does not
              know), or steps that measured different binaries (the identity
              over plugin + MLX runtime + metallib + the metaljax Python
              files), a binary or loader that changed during a step, a record
              without the identity, no plugin record at all (plugin.txt,
              written by gatelib.sh), or a jax_suite.json whose own measured
              identity (from its run.json) is not plugin.txt's single one;
              outside --smoke also (fix round 4): a step record that is a
              smoke record, a jax record judged against another whitelist
              or baseline than the pin's own notes/data/pinned-<pin>-*
              files, a texmo or model record whose identity (the one its
              sweep / battery records had to carry) is not plugin.txt's;
              (fix round 5) a jax record without its reference CONTENT
              (whitelist and baseline sha256 + HEAD, both committed and
              unmodified when judged), a texmo or model record that did
              not check its measured processes' loader stamps against
              plugin.txt's loader hash, plugin.txt rows without the loader
              hash or the interpreters columns;
  REGRESSION-ACCEPTED  otherwise, a step carrying known regressions that
              Oleg signed off (jax whitelist entries "ACCEPTED-REGRESSION:
              <where>"): never the word PASS, the ids are printed in the
              overall line and listed;
  WARN / PASS otherwise.
Exit: 0 PASS/WARN, 1 REGRESSION, 3 INCOMPLETE, 4 REGRESSION-ACCEPTED;
--verdict-out FILE also writes the verdict word (run_gates.sh carries it in
its exit code and final line).
FIXED ids from the jax step are listed for removal from the whitelist.
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def pin_reference():
    """The pin's own whitelist and baseline (as jax_suite_diff.py derives
    them from run_jax_tests.PIN_DIR)."""
    text = (ROOT / "scripts" / "run_jax_tests.py").read_text()
    pin = re.search(r'^PIN_DIR = "jax-v([^"]+)"', text, re.M).group(1)
    d = ROOT / "notes" / "data"
    return (str((d / f"pinned-{pin}-failures.txt").resolve()),
            str((d / f"pinned-{pin}-counts.csv").resolve()))


def pin_run_anyway_references(head=None):
    """{reference name: path} of the pin's run-anyway list, its baseline and
    its helper table that the commit the jax step judged at held
    (jax_suite_diff.py records each under `references` whenever its HEAD
    holds it): each must then be in the jax record, pinned by content.
    `head` is that commit (the record's whitelist reference); the current
    HEAD only when the record carries none -- so a gate judged before the
    list existed summarises as it did."""
    import subprocess
    text = (ROOT / "scripts" / "run_jax_tests.py").read_text()
    pin = re.search(r'^PIN_DIR = "jax-v([^"]+)"', text, re.M).group(1)
    # the commit the record was judged at decides; the current HEAD only
    # when the record names none (a head this clone does not have holds
    # nothing here: such a record is not asked for references it could not
    # have known about)
    rev = head or "HEAD"
    out = {}
    for name, rel in (("run_anyway", f"notes/data/pinned-{pin}-run-anyway.txt"),
                      ("run_anyway_baseline",
                       f"notes/data/pinned-{pin}-run-anyway-counts.csv"),
                      ("helpers", f"notes/data/pinned-{pin}-test-helpers.tsv")):
        try:
            r = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e",
                                f"{rev}:{rel}"], capture_output=True,
                               timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0:
            out[name] = rel
    return out
DEFAULT_DIR = Path(os.environ.get(
    "RELEASE_GATE_DIR",
    Path.home() / ".cache" / "metaljax-bench" / "logs" / "release-gate"
    / os.environ.get("GATE_DATE", datetime.now().strftime("%Y-%m-%d"))))

STEPS = [("jax", "jax_suite", "Step 2 — JAX pinned suite"),
         ("texmo", "texmo_gate", "Step 3 — texmo correctness + perf"),
         ("models", "model_gate", "Step 4 — model suite")]

BADGE = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL (regression)",
         "REGRESSION": "REGRESSION", "INCOMPLETE": "INCOMPLETE",
         "ERROR": "ERROR (incomplete)", "SKIP": "SKIP",
         "NOT RUN": "NOT RUN (incomplete)",
         "REGRESSION-ACCEPTED": "REGRESSION-ACCEPTED (not a pass)"}
EXIT = {"PASS": 0, "WARN": 0, "REGRESSION": 1, "INCOMPLETE": 3,
        "REGRESSION-ACCEPTED": 4}


def load_plugin_records(path):
    """gatelib.sh's plugin.txt: step, time, plugin path, plugin sha256,
    identity, libmlx path, libmlx sha256, metallib sha256, Python digest,
    loader path, environment (JSON), loader sha256, interpreters {path:
    {jax, jaxlib}} (JSON) per line (a "<step>-end" line records a binary
    that changed during the step)."""
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split("\t") + [""] * 13
            if parts[0]:
                try:
                    env = json.loads(parts[10]) if parts[10] else None
                except ValueError:
                    env = None
                try:
                    interps = json.loads(parts[12]) if parts[12] else None
                except ValueError:
                    interps = None
                out.append({"step": parts[0], "time": parts[1],
                            "path": parts[2], "sha256": parts[3],
                            "identity": parts[4], "mlx_path": parts[5],
                            "mlx_sha256": parts[6],
                            "metallib_sha256": parts[7],
                            "python_digest": parts[8], "loader": parts[9],
                            "env": env, "loader_sha256": parts[11],
                            "interpreters": interps})
    return out


def load_steps_tsv(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 4:
            out[parts[0]] = {"status": parts[1], "seconds": float(parts[2]),
                             "rc": int(parts[3])}
    return out


def hms(seconds):
    if seconds is None:
        return "—"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--verdict-out", default=None,
                    help="write the overall verdict word (one line) here "
                         "(run_gates.sh carries it)")
    ns = ap.parse_args()

    gd = Path(ns.gate_dir).expanduser()
    suffix = "-smoke" if ns.smoke else ""
    tsv = load_steps_tsv(gd / "steps.tsv")

    records, total = [], 0.0
    for key, stem, title in STEPS:
        p = gd / f"{stem}{suffix}.json"
        rec = None
        if p.exists():
            try:
                rec = json.loads(p.read_text())
            except json.JSONDecodeError:
                rec = None
        t = tsv.get(key, {})
        tstat = t.get("status")
        # the step's own record is the evidence; steps.tsv only overrides it
        # when the wrapper died before writing one, or when the step was
        # skipped in this batch (then the record is from an earlier run).
        note = ""
        if rec is None:
            # no record of this mode: never a PASS / WARN taken from
            # steps.tsv (a smoke batch's steps.tsv says PASS, and the
            # non-smoke summary over that directory must not repeat it)
            status = "ERROR" if tstat == "ERROR" else "NOT RUN"
        elif tstat == "ERROR":
            status = "ERROR"
        elif tstat == "SKIP":
            status = rec.get("status", "NOT RUN")
            note = " (not re-run in this batch — record from an earlier run)"
        else:
            status = rec.get("status") or tstat or "NOT RUN"
        secs = t.get("seconds") if tstat not in (None, "SKIP") \
            else (rec or {}).get("seconds")
        if secs:
            total += secs
        records.append({"key": key, "title": title, "record": rec,
                        "status": status, "seconds": secs, "note": note,
                        "rc": t.get("rc"), "path": p})

    plugins = load_plugin_records(gd / "plugin.txt")
    # the measured binary = plugin + MLX runtime + metallib: one identity
    shas = sorted({p["identity"] for p in plugins})
    plugin_problem = None
    changed = [p["step"] for p in plugins if p["step"].endswith("-end")]
    if not plugins:
        plugin_problem = ("no plugin record (plugin.txt): the measured binary "
                          "is unknown (release rule 1)")
    elif any(not p["identity"] for p in plugins):
        plugin_problem = ("plugin.txt lacks the binary identity (plugin + "
                          "MLX runtime + metallib) for "
                          + ", ".join(p["step"] for p in plugins
                                      if not p["identity"])
                          + ": the MLX the plugin loaded is unknown")
    elif changed:
        plugin_problem = ("the measured binary changed during "
                          + ", ".join(changed))
    elif len(shas) > 1:
        plugin_problem = (f"steps measured {len(shas)} different binaries "
                          f"(plugin + MLX + metallib + Python identities): "
                          + ", ".join(s[:16] for s in shas))
    elif any(not p["python_digest"] for p in plugins):
        plugin_problem = ("plugin.txt lacks the Python digest for "
                          + ", ".join(p["step"] for p in plugins
                                      if not p["python_digest"])
                          + ": the metaljax loader the step ran is unknown")
    elif any(not p["loader_sha256"] or not p["interpreters"]
             for p in plugins):
        plugin_problem = ("plugin.txt lacks the loader hash or the step "
                          "interpreters (fix round 5 columns) for "
                          + ", ".join(p["step"] for p in plugins
                                      if not p["loader_sha256"]
                                      or not p["interpreters"])
                          + ": a record of older gate tooling")
    # the jax step's record carries the identity its own run.json measured:
    # it must be THE identity (a diff re-run by hand over another run
    # directory, without METALJAX_GATE_IDENTITY, would otherwise pass)
    jrec = next((r["record"] for r in records if r["key"] == "jax"), None)
    if not plugin_problem and jrec is not None:
        jid = (jrec.get("plugin") or {}).get("identity")
        if jid != shas[0]:
            plugin_problem = (f"jax_suite.json measured identity "
                              f"{(jid or 'none')[:16]}, not the gate's "
                              f"{shas[0][:16]} (plugin.txt): its run is not "
                              f"of this binary")
    # outside smoke: real records, the pin's own reference, and texmo /
    # model records of THIS identity (their sweep / battery records carry
    # it; the step reports refuse records of another one)
    ref_problems = []
    want_wl, want_c = pin_reference()
    if not ns.smoke:
        for r in records:
            rec = r["record"]
            if rec is None:
                continue
            if rec.get("smoke"):
                ref_problems.append(f"{r['title']}: a SMOKE record in a "
                                    f"release gate")
            if r["key"] in ("texmo", "models") and shas and \
                    rec.get("identity") != shas[0]:
                ref_problems.append(
                    f"{r['title']}: its record checked identity "
                    f"{(rec.get('identity') or 'none')[:16]}, not the "
                    f"gate's {shas[0][:16]}")
            # fix round 5: the loader each measured process RAN (its own
            # stamp) was checked against THIS identity's loader hash
            lsha = plugins[0]["loader_sha256"] if plugins else None
            if r["key"] in ("texmo", "models") and lsha and \
                    rec.get("loader_sha256") != lsha:
                ref_problems.append(
                    f"{r['title']}: its record checked the measured "
                    f"processes' loader stamps against "
                    f"{(rec.get('loader_sha256') or 'nothing')[:16]}, not "
                    f"the gate's loader {lsha[:16]}")
        if jrec is not None:
            if jrec.get("whitelist") != want_wl or \
                    jrec.get("baseline") != want_c:
                ref_problems.append(
                    f"jax step judged against {jrec.get('whitelist')} / "
                    f"{jrec.get('baseline')}, not the pin's {want_wl} / "
                    f"{want_c}")
            # fix round 5: the reference is pinned by CONTENT -- both files
            # tracked and unmodified against HEAD when the step judged,
            # their sha256 and the HEAD commit recorded
            refs = jrec.get("references") or {}
            for name in ["whitelist", "baseline"] + sorted(
                    pin_run_anyway_references(
                        (refs.get("whitelist") or {}).get("head"))):
                rr = refs.get(name) or {}
                if not rr.get("sha256") or not rr.get("head") or \
                        rr.get("problem") or not rr.get("git_blob"):
                    ref_problems.append(
                        f"jax step's {name} was not pinned by content "
                        f"({rr.get('problem') or 'no sha256 / HEAD recorded'})"
                        f": a gate verdict uses the committed reference")

    statuses = [r["status"] for r in records]
    accepted = []
    for r in records:
        for a in (r["record"] or {}).get("accepted_regressions") or []:
            accepted.append(f"{a.get('id')} (sign-off: {a.get('signoff')})")
    if any(s in ("FAIL", "REGRESSION") for s in statuses):
        worst = "REGRESSION"
    elif plugin_problem or ref_problems or any(
            s not in ("PASS", "WARN", "REGRESSION-ACCEPTED")
            for s in statuses):
        worst = "INCOMPLETE"
    elif "REGRESSION-ACCEPTED" in statuses or accepted:
        worst = "REGRESSION-ACCEPTED"
    elif "WARN" in statuses:
        worst = "WARN"
    else:
        worst = "PASS"

    try:
        import subprocess
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short",
                               "HEAD"], capture_output=True, text=True
                              ).stdout.strip()
        dirty = len(subprocess.run(["git", "-C", str(ROOT), "status",
                                    "--porcelain"], capture_output=True,
                                   text=True).stdout.strip().splitlines())
    except Exception:
        head, dirty = "?", "?"
    version = "?"
    pj = (ROOT / "pyproject.toml").read_text().splitlines()
    for line in pj:
        if line.strip().startswith("version"):
            version = line.split("=", 1)[1].strip().strip('"')
            break

    L = []
    L.append(f"# metaljax release gates — {gd.name}")
    L.append("")
    if ns.smoke:
        L.append("> **SMOKE RUN** — filtered/skipped workloads. "
                 "NOT a release-valid gate.")
        L.append("")
    L.append(f"**Overall: {BADGE.get(worst, worst)}** · version `{version}` · "
             f"tree `{head}`{'' if dirty == 0 else f' (+{dirty} dirty files)'} · "
             f"total gate wall time **{hms(total)}**"
             + (f" · ACCEPTED REGRESSIONS ({len(accepted)}): "
                + "; ".join(f"`{x}`" for x in accepted) if accepted else ""))
    L.append("")
    if plugins and not plugin_problem:
        p0 = plugins[0]
        L.append(f"Release binary (every step): plugin `{p0['path']}` sha256 "
                 f"`{p0['sha256'][:16]}`, MLX `{p0['mlx_path']}` sha256 "
                 f"`{p0['mlx_sha256'][:16]}`, mlx.metallib sha256 "
                 f"`{p0['metallib_sha256'][:16]}`, Python loader "
                 f"`{p0['loader']}` digest `{p0['python_digest'][:16]}` -- "
                 f"identity `{shas[0][:16]}` ({len(plugins)} records in "
                 f"`plugin.txt`).")
        L.append("")
        L.append("Step interpreters (jax / jaxlib): " + "; ".join(
            f"`{p['step']}`: " + ", ".join(
                f"{k} ({v.get('jax')} / {v.get('jaxlib')})"
                for k, v in (p["interpreters"] or {}).items())
            for p in plugins) + f". Loader sha256 `{p0['loader_sha256'][:16]}`.")
        L.append("")
        # the three variables gatelib.sh itself exports after the first
        # step's check are left out here as in the listing below; with them
        # every gate read "differs between steps"
        pinned = ("METALJAX_PLUGIN_PATH", "METALJAX_PLUGIN_SHA256",
                  "METALJAX_GATE_IDENTITY")
        envs = {json.dumps({k: v for k, v in (p["env"] or {}).items()
                            if k not in pinned}, sort_keys=True)
                for p in plugins}
        L.append("Environment at each step start (the recorded families -- "
                 "METALJAX_ MJDBG_ MLX_ JAX_ XLA_ DYLD_ TEXMO_ MODEL_ BENCH_ "
                 "KERAS_ MAXTEXT_ CHECK_TOL; refused unless allowlisted in "
                 "gatelib.sh, the gate-reference ones outside smoke only): "
                 + "; ".join(f"`{p['step']}`: "
                             + (", ".join(f"{k}={v}" for k, v in
                                          (p["env"] or {}).items()
                                          if k not in ("METALJAX_PLUGIN_PATH",
                                                       "METALJAX_PLUGIN_SHA256",
                                                       "METALJAX_GATE_IDENTITY"))
                                or "nothing else")
                             for p in plugins)
                 + ("" if len(envs) <= 1 else " (differs between steps)"))
        L.append("")
    if jrec is not None:
        jrefs = jrec.get("references") or {}
        L.append(f"jax reference: whitelist `{jrec.get('whitelist')}` "
                 f"sha256 `{((jrefs.get('whitelist') or {}).get('sha256') or '?')[:16]}`, "
                 f"baseline `{jrec.get('baseline')}` sha256 "
                 f"`{((jrefs.get('baseline') or {}).get('sha256') or '?')[:16]}` "
                 f"at HEAD `{((jrefs.get('whitelist') or {}).get('head') or '?')[:12]}` "
                 f"(the pin's own: `{want_wl}`).")
        L.append("")
    if worst == "REGRESSION":
        L.append("> Release rule 2: a regression is never a PASS. Releasing "
                 "over it needs Oleg's explicit confirmation and the "
                 "regression stated in the gate report itself.")
        L.append("")
    if accepted:
        L.append("> Release rule 2: this gate carries KNOWN REGRESSIONS that "
                 "Oleg signed off (whitelist class ACCEPTED-REGRESSION); "
                 "they are stated here and in the jax step below:")
        L.append("")
        for x in accepted:
            L.append(f"> - `{x}`")
        L.append("")
    L.append("| step | status | wall | headline |")
    L.append("|---|---|---:|---|")
    for r in records:
        rec = r["record"] or {}
        L.append(f"| {r['title']} | {BADGE.get(r['status'], r['status'])} | "
                 f"{hms(r['seconds'])} | {rec.get('headline', '—')}"
                 f"{r['note']} |")
    L.append("")

    # actionable roll-up
    todo = []
    if plugin_problem:
        todo.append(f"Release binary: {plugin_problem}")
    for x in ref_problems:
        todo.append(f"Gate record: {x}")
    for r in records:
        rec = r["record"] or {}
        if r["status"] not in ("PASS", "WARN", "NOT RUN",
                               "REGRESSION-ACCEPTED") and not \
                rec.get("problems") and not rec.get("new_failures"):
            todo.append(f"{r['title']}: status {r['status']}"
                        f"{' (rc=' + str(r['rc']) + ')' if r['rc'] else ''}")
        if r["status"] == "NOT RUN":
            todo.append(f"{r['title']}: no record at `{r['path']}` — did the "
                        f"step run?")
        for p in rec.get("problems", []):
            todo.append(f"{r['title']}: {p}")
        if rec.get("new_failures") and not rec.get("problems"):
            todo.append(f"{r['title']}: {len(rec['new_failures'])} NEW test "
                        f"failures vs the whitelist")
    warns = []
    for r in records:
        for w in (r["record"] or {}).get("warnings", []):
            warns.append(f"{r['title']}: {w}")
    if todo:
        L.append("## Blocking")
        L.append("")
        for t in todo:
            L.append(f"- ❌ {t}")
        L.append("")
    if warns:
        L.append("## Non-blocking")
        L.append("")
        for w in warns:
            L.append(f"- ⚠️ {w}")
        L.append("")
    fixed = []
    for r in records:
        fixed += (r["record"] or {}).get("fixed", [])
        # entries FIXED in the jax step's run-anyway pass (--emit-whitelist
        # removes them too)
        fixed += [f"{i} (run-anyway pass)" for i in
                  (r["record"] or {}).get("run_anyway_fixed", [])]
    if fixed:
        L.append(f"## Fixed since the whitelist ({len(fixed)}) — remove on "
                 f"approval")
        L.append("")
        for i in fixed:
            L.append(f"- `{i}`")
        L.append("")
    if not todo and worst in ("PASS", "WARN"):
        L.append("No blocking findings — ready for step 5 sign-off "
                 "(then 5.5 wheel smoke, then TestPyPI on Oleg's approval).")
        L.append("")

    L.append("---")
    L.append("")
    for r in records:
        rec = r["record"]
        if not rec:
            L.append(f"### {r['title']}: {BADGE.get(r['status'], r['status'])}")
            L.append("")
            L.append(f"No record at `{r['path']}`.")
            L.append("")
            continue
        L.append(rec.get("markdown", "").rstrip())
        L.append("")
        L.append("")

    L.append("---")
    L.append("")
    L.append("## Raw artifacts")
    L.append("")
    L.append(f"- gate directory: `{gd}`")
    for r in records:
        for name, path in ((r["record"] or {}).get("logs") or {}).items():
            if path:
                L.append(f"- {r['key']} / {name}: `{path}`")
    L.append("")
    L.append("Per-step wall time (from `steps.tsv`): "
             + ", ".join(f"{r['key']} {hms(r['seconds'])}" for r in records))
    md = "\n".join(L)
    print(md)
    if ns.out:
        Path(ns.out).write_text(md + "\n")
    if ns.verdict_out:
        Path(ns.verdict_out).write_text(worst + "\n")
    return EXIT.get(worst, 3)


if __name__ == "__main__":
    raise SystemExit(main())
