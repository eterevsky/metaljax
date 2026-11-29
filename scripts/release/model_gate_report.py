"""Release gate step 4 — audit a model-suite run.

    .venv/bin/python scripts/release/model_gate_report.py \
        --raw ~/.cache/metaljax-bench/logs/final_run.jsonl \
        --merged OUT.jsonl --tokens-log OUT.log \
        --ledger models.md [--md OUT.md] [--json OUT.json]

Three jobs:

1. MERGE.  scripts/model_bench/final_run.sh writes the ordinary rows to
   final_run.jsonl but appends the maxtext rows to a separate
   final_run.jsonl.maxtext as raw adapter stdout: a tag line
   `[maxtext] <id> / <backend> -> '<text>'` (or `[maxtext-train] <id> /
   <backend> step_ms=... loss ...`) followed by `RESULT {json}` — the JSON
   carries neither id nor backend.  We pair each RESULT with the preceding
   tag and emit records shaped like final_run.jsonl (id/backend/ok/...).

2. TOKEN AUDIT.  scripts/model_bench/compare_tokens.py over the merged
   file: bf16 LLM rows must match CPU token-for-token; rows in its
   QUANT_ROWS policy set (int4/int8) are informational.

3. TIMING TABLE.  Compares each benchmark against the LAST RELEASE's column
   of models.md (transposed ledger: benchmark rows, run columns), named in
   one reviewed constant, LEDGER_BASELINE (fix round 5: no "rightmost bold
   column" heuristic -- a re-measure after this release's own column was
   appended is still judged against the last release); a ledger without
   that column is a FAIL.  Outside --smoke --ledger must be the tracked
   models.md, byte-identical to HEAD (plugin_identity.tracked_unmodified,
   the helper the texmo and jax steps share), its sha256 recorded.

Fix round 4 (release rules 1 and 2), each a gate FAIL outside --smoke:
  * provenance: every record must carry this gate's identity (--identity;
    run_bench.py / adapter_maxtext.py stamp METALJAX_GATE_IDENTITY) and a
    start time not before the step's (--start) -- the numbers audited are
    the ones THIS binary produced in THIS step;
  * platform: a record's `platform` (jax.default_backend(), stamped) must be
    the one its backend names -- metaljax -> metal, cpu -> cpu (also when
    present in --smoke) -- so the token audit never compares metal with
    metal;
  * token audit: every TOKEN_PAIRS row needs both legs ok with token_ids
    (an audit with nothing to compare is not a pass);
  * the verdict knobs MODEL_REGRESS_TOL / MODEL_TOKEN_KNOWN are honoured
    only in --smoke; MODEL_REGRESS_FAIL (which turned every regression into
    a warning) is deleted: carrying a model regression into a release is a
    recorded human sign-off stated in the gate report, not a switch.

  * (fix round 5) the loader: every metaljax-backend record carries the
    stamp of the jax_plugins.metal its own process ran (run_bench.py /
    adapter_maxtext.py), which must equal the identity's loader hash
    (--loader-sha256).

Exit: 0 pass, 1 gate fail, 2 harness error.
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
_spec = importlib.util.spec_from_file_location(
    "plugin_identity", ROOT / "scripts" / "release" / "plugin_identity.py")
PI = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PI)
# The ledger column every model row is judged against: the LAST RELEASE's
# label in models.md's header.  Move it after a release ships (with
# texmo_gate.sh's TEXMO_PREV_RELEASE and texmo_gate_report.py DEFAULT_REFS),
# reviewed like any code change.  0.12.0 since that release shipped; it
# judges only the ROW_BENCH rows below.  Rows 10 and 15,
# whose 0.12.0 regressions Oleg accepted for that release only, are not
# among them: the big-memory rows are judged by hand, row 10's speed and
# the peak memory of rows 10 and 15 against 0.11.9 (RELEASING.md, "The
# big-memory rows").
LEDGER_BASELINE = "0.12.0"
# The frozen bundle the LEDGER_BASELINE release was built from: every record
# of texmo_gate_report.py's DEFAULT_REFS["prev_release"] must carry its
# plugin path (gatetools_test.py checks it).  Move it WITH LEDGER_BASELINE.
LAST_RELEASE_BUNDLE = "frozen-0120rc2-07ccf7b6"
# Rows the LEDGER_BASELINE release shipped over an accepted regression on
# (0.12.0: Oleg, 2026-11-27; notes/release-gates-0.12.0.md, Verdict).  None
# may enter ROW_BENCH while listed (gatetools_test.py checks it).  Row 10:
# speed (42.3 ms/token at 0.12.0 against 20.3 at 0.11.9) and peak memory;
# row 15: peak memory only, which this report does not measure (its 0.12.0
# speed cell, 266.0 against 265.5, is a valid baseline).  Remove a row with
# its RELEASING.md exception.
ACCEPTED_REGRESSION_ROWS = (10, 15)
# Rows whose SPEED reference stays on an older ledger column (a subset of
# ACCEPTED_REGRESSION_ROWS): the step-4 table shows that column's figure,
# named in the cell, never the LEDGER_BASELINE cell, which holds the accepted
# regression.  A ledger that has such a row but not the held column (or no
# figure in it) is a gate FAIL.
HELD_BASELINE = {10: "0.11.9"}
DEFAULT_REGRESS_TOL = 0.10
DEFAULT_TOKEN_KNOWN = "gemma4-e2b-bf16,llama31-8b-bf16"
REGRESS_TOL = DEFAULT_REGRESS_TOL
# knobs honoured only in --smoke (policy() below)
KNOBS = ("MODEL_REGRESS_TOL", "MODEL_TOKEN_KNOWN", "MODEL_REGRESS_FAIL",
         "MODEL_RUN_JSONL")

# The bf16 rows of the token policy that final_run.sh runs on BOTH backends
# (compare_tokens.py: bf16 rows must match CPU exactly; QUANT_ROWS are
# informational).  Each needs both legs, ok, with token_ids.  UPDATE THIS
# with final_run.sh's metaljax+cpu pairs.
TOKEN_PAIRS = ("gemma4-12b-bf16", "gemma4-e2b-bf16", "qwen3-8b-bf16",
               "llama31-8b-bf16", "qwen3-06b-keras")
PLATFORM_OF = {"metaljax": "metal", "cpu": "cpu"}

# Benchmark ids whose greedy stream is ALLOWED to diverge from CPU:
# certified-benign tie-flips, competing logits within 1-2 bf16 ULPs
# (STATUS.md footnote 21 / notes/int8-divergence-verdict.md).  A divergence
# on any OTHER bf16 row fails the gate.  compare_tokens.py itself only
# exempts its QUANT_ROWS, so its exit code is advisory here; the
# authoritative classification is this list.
TOKEN_KNOWN = set(filter(None, DEFAULT_TOKEN_KNOWN.split(",")))


def policy(smoke):
    """-> problems; in --smoke the knobs set the policy."""
    global REGRESS_TOL, TOKEN_KNOWN
    set_knobs = [k for k in KNOBS if k in os.environ]
    if not smoke:
        return [f"inherited {k}={os.environ[k]!r}: a release gate judges "
                f"with the default policy (honoured only in --smoke)"
                for k in set_knobs]
    REGRESS_TOL = float(os.environ.get("MODEL_REGRESS_TOL",
                                       DEFAULT_REGRESS_TOL))
    TOKEN_KNOWN = set(filter(None, os.environ.get(
        "MODEL_TOKEN_KNOWN", DEFAULT_TOKEN_KNOWN).split(",")))
    return []


def provenance_problems(recs, identity, start, smoke):
    """Records of another binary / run, legs on the wrong platform."""
    out = []
    keyed = [r for r in recs if "id" in r and "backend" in r]
    if not smoke:
        if not identity:
            out.append("no --identity: the records' provenance cannot be "
                       "checked (release rule 1)")
        else:
            foreign = [r for r in keyed if r.get("gate_identity") != identity]
            if foreign:
                out.append(
                    f"{len(foreign)} of {len(keyed)} record(s) do not carry "
                    f"this gate's identity {identity[:16]} (e.g. "
                    f"{foreign[0].get('id')}/{foreign[0].get('backend')}: "
                    f"{(foreign[0].get('gate_identity') or 'none')[:16]}): "
                    f"numbers this binary did not produce in this step")
        if start is not None:
            old = [r for r in keyed
                   if not isinstance(r.get("run_started"), (int, float))
                   or r["run_started"] < start - 1]
            if old:
                out.append(f"{len(old)} record(s) started before this step "
                           f"(or carry no start time), e.g. "
                           f"{old[0].get('id')}/{old[0].get('backend')}")
    wrong, unknown = [], []
    for r in keyed:
        want = PLATFORM_OF.get(r["backend"])
        if want is None:
            continue
        got = r.get("platform")
        if got is None:
            unknown.append(r)
        elif got != want:
            wrong.append(r)
    if wrong:
        out.append(f"{len(wrong)} record(s) ran on another platform than "
                   f"their backend names, e.g. {wrong[0].get('id')}/"
                   f"{wrong[0].get('backend')} ran on "
                   f"{wrong[0].get('platform')!r}")
    if unknown and not smoke:
        out.append(f"{len(unknown)} record(s) carry no platform (e.g. "
                   f"{unknown[0].get('id')}/{unknown[0].get('backend')}): "
                   f"the platform each leg ran on is unknown")
    return out


def token_leg_problems(by_key):
    """Each TOKEN_PAIRS row needs both legs ok with token_ids."""
    out = []
    for bid in TOKEN_PAIRS:
        for be in ("metaljax", "cpu"):
            r = by_key.get((bid, be))
            if r is None:
                out.append(f"token audit: {bid}/{be} missing")
            elif not r.get("ok"):
                out.append(f"token audit: {bid}/{be} ok=false "
                           f"({str(r.get('error'))[:60]})")
            elif not r.get("token_ids"):
                out.append(f"token audit: {bid}/{be} has no token_ids")
    return out

# models.md row number -> (bench id in final_run.sh, metric field).
# Rows absent from this map are not produced by final_run.sh (blocked cells:
# 8, 9, 10, 12, 15, 17, 20) and are reported as "not in this run".
# UPDATE THIS MAP whenever final_run.sh's row list or models.md changes.
# Never add an ACCEPTED_REGRESSION_ROWS row (10, 15) here while RELEASING.md's
# 0.11.9 exception for it stands: this map judges against LEDGER_BASELINE,
# whose row-10 cell is the accepted 2.1x regression
# (notes/release-gates-0.12.0.md, Verdict); gatetools_test.py checks it.
ROW_BENCH = {
    1:  ("gemma4-31b-bf16", "decode_ms_tok"),
    2:  ("gemma4-12b-bf16", "decode_ms_tok"),
    3:  ("gemma4-26b-a4b", "decode_ms_tok"),
    4:  ("gemma4-e2b-bf16", "decode_ms_tok"),
    5:  ("qwen3-8b-bf16", "decode_ms_tok"),
    6:  ("llama31-8b-bf16", "decode_ms_tok"),
    7:  ("gpt-oss-20b", "decode_ms_tok"),
    # Row 11's headline is the keras-hub harness since 2026-09-02; the
    # maxtext arm (qwen3-06b-maxtext) is a same-harness baseline for rows
    # 14/19, not the row, so it never stands in for the ledger cell.
    11: ("qwen3-06b-keras", "decode_ms_tok"),
    13: ("gemma4-e2b-int4", "decode_ms_tok"),
    14: ("maxtext-qwix-int8", "decode_ms_tok"),
    16: ("siglip2-so400m", "step_ms"),
    18: ("lora-gemma4-e2b", "step_ms"),
    19: ("maxtext-train-06b", "step_ms"),
}

TAG_RE = re.compile(r"^\[maxtext(?:-train)?\]\s+(\S+)\s+/\s+(\S+)")
# Ledger-cell dressing around the number: superscript digits (footnote
# references like ᴾ²⁷) and modifier-letter run annotations (ᴳ ᶠ ᶜ ᵛ ʷ ᴾ ...,
# U+02B0-02FF and U+1D00-1DBF), plus stray bold asterisks.
FOOTNOTE_RE = re.compile(
    "[*¹²³"          # latin-1 superscript digits
    "ʰ-˿"                 # spacing modifier letters (ʷ ˟ ...)
    "ᴀ-ᶿ"                 # phonetic ext. modifier caps (ᴳ ᶠ ᶜ ᵛ ᴾ)
    "⁰-₟]")               # superscripts and subscripts block
PAREN_RE = re.compile(r"\s*\([^()]*\)\s*$")
NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def merge_maxtext(raw, merged):
    """final_run.jsonl + normalized <raw>.maxtext RESULT lines -> merged."""
    recs, n_base, n_mx = [], 0, 0
    if Path(raw).exists():
        for line in Path(raw).read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
                n_base += 1
            except json.JSONDecodeError:
                pass
    side = Path(str(raw) + ".maxtext")
    if side.exists():
        tag = None
        mx_by_key = {}
        for line in side.read_text(errors="replace").splitlines():
            m = TAG_RE.match(line.strip())
            if m:
                tag = (m.group(1), m.group(2))
                continue
            if line.startswith("RESULT ") and tag:
                try:
                    r = json.loads(line[len("RESULT "):])
                except json.JSONDecodeError:
                    continue
                r.update(id=tag[0], backend=tag[1], ok=True, source="maxtext")
                # keep the merged file readable: the echoed sample text is
                # long and is already in the raw side file
                r.pop("text", None)
                # the side file is APPENDED to across runs — last wins
                mx_by_key[(tag[0], tag[1])] = r
                n_mx += 1
                tag = None
        recs.extend(mx_by_key.values())
        n_mx = len(mx_by_key)
    Path(merged).write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs, n_base, n_mx


def parse_ledger(path, column=LEDGER_BASELINE):
    """-> (column label, {row number: (label, value or None)}); (None, {})
    when the ledger has no header cell `column` (exact, '*' stripped)."""
    lines = Path(path).read_text().splitlines()
    tbl = [l for l in lines if l.strip().startswith("|")]
    if len(tbl) < 3:
        return None, {}
    header = [c.strip() for c in tbl[0].strip().strip("|").split("|")]
    hits = [i for i, h in enumerate(header) if h.replace("*", "").strip()
            == column]
    if len(hits) != 1:
        return None, {}
    col = hits[0]
    label = header[col]
    rows = {}
    for l in tbl[2:]:
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        if len(cells) <= col:
            continue
        try:
            num = int(cells[0])
        except ValueError:
            continue
        rows[num] = (cells[1], clean_cell(cells[col]))
    return label, rows


def clean_cell(cell):
    """Leading number of a ledger cell, or None if the cell has none.

    Cells carry markdown bold, footnote glyphs and trailing parentheticals:
    "**21.9** ᶜ (spread 21.9–24.2)" -> 21.9.  ✗/—/n/a cells -> None.
    """
    s = cell.replace("**", "")
    s = PAREN_RE.sub("", s)
    s = FOOTNOTE_RE.sub("", s).strip()
    if not s or s.startswith("✗") or s in {"—", "-", "n/a"}:
        return None
    m = NUM_RE.match(s)
    return float(m.group()) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--tokens-log", required=True)
    ap.add_argument("--run-log", default=None)
    ap.add_argument("--run-rc", type=int, default=0)
    ap.add_argument("--ledger", default=str(ROOT / "models.md"))
    ap.add_argument("--seconds", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--identity", default=None,
                    help="the gate identity every record must carry")
    ap.add_argument("--start", type=float, default=None,
                    help="the step's start (epoch s)")
    ap.add_argument("--loader-sha256", default=None,
                    help="the gate identity's loader hash: every metaljax "
                         "record's own loader stamp must equal it")
    ns = ap.parse_args()
    knob_problems = policy(ns.smoke)
    # fix round 5: the baseline is the tracked ledger, pinned by content
    ledger_why, ledger_rec = PI.tracked_unmodified(ns.ledger, ROOT)
    if not ns.smoke:
        want = (ROOT / "models.md").resolve()
        if Path(ns.ledger).resolve() != want:
            knob_problems.append(f"--ledger {ns.ledger} is not the tracked "
                                 f"{want}")
        elif ledger_why:
            knob_problems.append(f"ledger: {ledger_why} (the baseline is "
                                 f"what HEAD holds)")

    if not Path(ns.raw).exists():
        print(f"HARNESS ERROR: no {ns.raw} — did final_run.sh run?")
        return 2

    recs, n_base, n_mx = merge_maxtext(ns.raw, ns.merged)
    by_key = {}
    for r in recs:
        if "id" in r and "backend" in r:
            by_key[(r["id"], r["backend"])] = r
    failed_cells = [r for r in recs if r.get("ok") is False]

    # ---- token agreement
    tok = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "model_bench" / "compare_tokens.py"),
         ns.merged], capture_output=True, text=True)
    tok_out = tok.stdout + tok.stderr
    Path(ns.tokens_log).write_text(tok_out)
    tok_div = re.findall(r"^\s*(\S+)\s+FAIL: diverges at token (\d+)/(\d+)",
                         tok_out, re.M)
    tok_new = [(i, a, b) for i, a, b in tok_div if i not in TOKEN_KNOWN]
    tok_known = [(i, a, b) for i, a, b in tok_div if i in TOKEN_KNOWN]
    tok_fail = bool(tok_new)

    # ---- timing vs ledger
    col_label, ledger = parse_ledger(ns.ledger)
    if col_label is None:
        knob_problems.append(f"the ledger {ns.ledger} has no column "
                             f"{LEDGER_BASELINE!r} (LEDGER_BASELINE, the last "
                             f"release): no baseline to judge against")
        col_label = f"{LEDGER_BASELINE} (MISSING)"
    # rows held on an older column (HELD_BASELINE): shown with that column's
    # figure, never the LEDGER_BASELINE cell (the accepted regression)
    held_col = {}
    for num, column in sorted(HELD_BASELINE.items()):
        if num not in ledger:
            continue
        held_col[num] = column
        hlabel, hrows = parse_ledger(ns.ledger, column)
        hprev = hrows.get(num, (None, None))[1] if hlabel is not None else None
        if hprev is None:
            knob_problems.append(
                f"the ledger {ns.ledger} has no {column!r} figure for row "
                f"{num} (HELD_BASELINE: its {LEDGER_BASELINE} cell is an "
                f"accepted regression, not a baseline)")
        ledger[num] = (ledger[num][0], hprev)
    table, regressed, newly_failing, newly_passing = [], [], [], []
    for num in sorted(ledger):
        name, prev = ledger[num]
        bench = ROW_BENCH.get(num)
        if num in held_col:
            table.append((num, name, prev, None, None,
                          f"not in final_run.sh; judged by hand vs "
                          f"{held_col[num]}"
                          + (f" = {prev:g}" if prev is not None else "")
                          + f" ({LEDGER_BASELINE} accepted regression, "
                          f"RELEASING.md big-memory rows)"))
            continue
        if not bench:
            table.append((num, name, prev, None, None, "not in final_run.sh"))
            continue
        bid, field = bench
        rec = by_key.get((bid, "metaljax"))
        val = rec.get(field) if rec and rec.get("ok") else None
        if val is None:
            note = "MISSING" if rec is None else (
                f"FAILED: {str(rec.get('error'))[:70]}" if rec.get("ok") is False
                else f"no {field}")
            if prev is not None:
                newly_failing.append((num, name, note))
            table.append((num, name, prev, None, None, note))
            continue
        val = float(val)
        if prev is None:
            newly_passing.append((num, name, val))
            table.append((num, name, None, val, None, "NEW (was blocked)"))
            continue
        delta = (val - prev) / prev
        note = ""
        if delta > REGRESS_TOL:
            note = "REGRESSED"
            regressed.append((num, name, prev, val, delta))
        elif delta < -REGRESS_TOL:
            note = "improved"
        table.append((num, name, prev, val, delta, note))

    problems, warns = list(knob_problems), []
    problems.extend(provenance_problems(recs, ns.identity, ns.start,
                                        ns.smoke))
    # fix round 5: the loader each metaljax cell's process RAN
    if not ns.smoke and not ns.loader_sha256:
        problems.append("no --loader-sha256: the loader the measured "
                        "processes ran cannot be checked (release rule 1)")
    if ns.loader_sha256 and not ns.smoke:
        # (--smoke audits a pre-existing battery, which another binary and
        # loader may have produced: provenance is a release-gate check)
        lp = []
        for r in recs:
            if r.get("backend") == "metaljax" and "id" in r:
                lp.extend(PI.loader_problems(r.get("loader"),
                                             ns.loader_sha256,
                                             f"{r['id']}/metaljax"))
        if lp:
            problems.append(f"{len(lp)} model record loader problem(s), "
                            f"first: {lp[0]}")
    leg_problems = token_leg_problems(by_key)
    problems.extend(leg_problems)
    if tok_new:
        problems.append("token agreement: unexpected bf16 divergence on "
                        + ", ".join(i for i, _, _ in tok_new))
    if tok_known:
        warns.append("token agreement: certified-benign divergence on "
                     + ", ".join(f"{i} (token {a}/{b})" for i, a, b in tok_known))
    if newly_failing:
        problems.append(f"{len(newly_failing)} row(s) newly failing/missing")
    if regressed:
        problems.append(
            f"{len(regressed)} row(s) regressed > {REGRESS_TOL:.0%}")
    if failed_cells:
        warns.append(f"{len(failed_cells)} cell(s) reported ok=false")
    if ns.run_rc != 0:
        # final_run.sh ends every cell with `|| true`: a non-zero exit means
        # the battery died part-way, or (rc=2 from model_gate.sh) the plugin
        # changed under it -- either way the table is not the release
        # binary's complete answer (release rule 1).
        problems.append(f"final_run.sh rc={ns.run_rc} (battery incomplete "
                        f"or the plugin changed during the run)")
    status = "FAIL" if problems else ("WARN" if warns else "PASS")

    L = []
    L.append(f"### Step 4 — model suite: **{status}**")
    L.append("")
    if ns.smoke:
        L.append("> SMOKE RUN — `final_run.sh` was NOT executed; this audits "
                 "the previously recorded raw data.")
        L.append("")
    if ns.seconds:
        L.append(f"- wall: {float(ns.seconds) / 60:.1f} min")
    L.append(f"- merged records: {n_base} from `{Path(ns.raw).name}` + "
             f"{n_mx} maxtext RESULT rows → `{ns.merged}`")
    tok_fail = tok_fail or bool(leg_problems)
    L.append(f"- token agreement (`compare_tokens.py`): "
             f"**{'FAIL' if tok_fail else 'PASS'}** — "
             + (f"{len(leg_problems)} leg(s) missing/failed/without tokens "
                f"(of {len(TOKEN_PAIRS)} bf16 pairs); " if leg_problems
                else "")
             + f"{len(tok_div)} divergent row(s), {len(tok_known)} certified-benign "
             f"(`MODEL_TOKEN_KNOWN`), {len(tok_new)} unexpected"
             + (f"; script verdict: "
                f"{tok_out.strip().splitlines()[-1].strip()}"
                if tok_out.strip() else ""))
    L.append(f"- timing vs ledger column **{col_label.replace('*', '')}** "
             f"(`{Path(ns.ledger).name}`); regression threshold "
             f"{REGRESS_TOL:.0%} (`MODEL_REGRESS_TOL`)")
    L.append("")

    L.append(f"| # | benchmark | {col_label.replace('*', '')} | this run | Δ | |")
    L.append("|---|---|---:|---:|---:|---|")
    for num, name, prev, val, delta, note in table:
        p = "—" if prev is None else f"{prev:g}"
        if num in held_col:
            p += f" ({held_col[num]})"
        v = "—" if val is None else f"{val:.4g}"
        d = "—" if delta is None else f"{delta:+.1%}"
        L.append(f"| {num} | {name} | {p} | {v} | {d} | {note} |")
    L.append("")

    if regressed:
        L.append("**Regressions:**")
        L.append("")
        for num, name, prev, val, delta in regressed:
            L.append(f"- row {num} {name}: {prev:g} → {val:.4g} ({delta:+.1%})")
        L.append("")
    if newly_failing:
        L.append("**Newly failing / missing rows:**")
        L.append("")
        for num, name, note in newly_failing:
            L.append(f"- row {num} {name}: {note}")
        L.append("")
    if newly_passing:
        L.append("**Newly measured (previously blocked):**")
        L.append("")
        for num, name, val in newly_passing:
            L.append(f"- row {num} {name}: {val:.4g}")
        L.append("")
    if failed_cells:
        L.append(f"<details><summary>Cells reporting ok=false "
                 f"({len(failed_cells)})</summary>")
        L.append("")
        for r in failed_cells:
            L.append(f"- `{r.get('id')}` / `{r.get('backend')}`: "
                     f"{str(r.get('error'))[:160]}")
        L.append("")
        L.append("</details>")
        L.append("")

    L.append("<details><summary>compare_tokens.py output</summary>")
    L.append("")
    L.append("```")
    L.append(tok_out.strip())
    L.append("```")
    L.append("")
    L.append("</details>")
    L.append("")
    L.append(f"Raw: `{ns.run_log}`, `{ns.raw}`, `{ns.raw}.maxtext`, "
             f"merged `{ns.merged}`, tokens `{ns.tokens_log}`")
    md = "\n".join(L)
    print(md)

    if ns.md:
        Path(ns.md).write_text(md + "\n")
    if ns.json:
        Path(ns.json).write_text(json.dumps({
            "step": "models",
            "title": "Step 4 — model suite",
            "status": status,
            "smoke": ns.smoke,
            "seconds": float(ns.seconds) if ns.seconds else None,
            "headline": (f"tokens {'FAIL' if tok_fail else 'PASS'} "
                         f"({len(tok_new)} unexpected / {len(tok_known)} known "
                         f"divergences), {len(regressed)} regressed, "
                         f"{len(newly_failing)} newly failing"),
            "problems": problems,
            "warnings": warns,
            "ledger_column": col_label,
            "rows": [{"row": n, "name": nm, "prev": p, "value": v,
                      "delta": d, "note": no,
                      "prev_column": held_col.get(n, LEDGER_BASELINE)}
                     for n, nm, p, v, d, no in table],
            "regressed": [{"row": n, "name": nm, "prev": p, "value": v,
                           "delta": d} for n, nm, p, v, d in regressed],
            "newly_failing": [{"row": n, "name": nm, "note": no}
                              for n, nm, no in newly_failing],
            "newly_passing": [{"row": n, "name": nm, "value": v}
                              for n, nm, v in newly_passing],
            "token_audit_pass": not tok_fail,
            "token_divergences_unexpected": tok_new,
            "token_divergences_known": tok_known,
            "compare_tokens_rc": tok.returncode,
            "token_leg_problems": leg_problems,
            "identity": ns.identity,
            "loader_sha256": ns.loader_sha256,
            "ledger": ledger_rec | {"problem": ledger_why,
                                   "column": LEDGER_BASELINE},
            "raw": str(Path(ns.raw).resolve()),
            "env": {k: v for k, v in sorted(os.environ.items())
                    if k.startswith(("MODEL_", "JAX_", "METALJAX_", "MLX_",
                                     "KERAS_", "MAXTEXT_"))},
            "merged": ns.merged,
            "markdown": md,
            "logs": {"run": ns.run_log, "raw": ns.raw,
                     "tokens": ns.tokens_log, "merged": ns.merged},
        }, indent=1) + "\n")

    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
