#!/usr/bin/env bash
# Release gate step 3 — texmo correctness + performance.
#
#   scripts/release/texmo_gate.sh [--smoke]
#
# Chains, strictly sequentially, holding the machine lock throughout:
#   (a) plugin-native/texmo_gate.py benchmarks/texmo-suite.csv
#       whole-model vs jax-CPU on every suite configuration, through the
#       PJRT plugin.  Baseline: 106 ok, 0 decline, 0 FAIL/ERROR.
#   (b) scripts/bench_texmo_pjrt.py top_confs.jsonl --out $GATE_DIR/<dated>
#       223-config perf sweep, also through the plugin (the jax route);
#       copied to notes/data/ only after the step's report exists.
#   (c) scripts/texmo_topconfs_compare.py <anchor> <new>
#       geomean of per-config metal ms/step ratios vs the anchor.
#       Gate: geomean regression > TEXMO_GEOMEAN_TOL (default 3%) or any
#       single config > TEXMO_CONFIG_TOL x slower (default 1.3).
#
# ROUTE + ANCHOR RE-BASELINE (0.11.6, the Stage-1 retirement).  Both legs
# used to run Stage-1-only drivers -- scripts/texmo_check.py and
# scripts/texmo_topconfs.py drove `metaljax.engine` in-process, so they
# could not see a PJRT plugin at all and were deleted with the engine.
# Consequences, decided with Oleg before the switch:
#   * correctness moves to plugin-native/texmo_gate.py (same
#     sensitivity-scaled tolerance, now over the plugin), 106/106;
#   * perf moves to scripts/bench_texmo_pjrt.py, whose records are
#     per-platform (`ms_step`/`platform`), not the retired dual-leg
#     (`metal_ms_step`/`cpu_ms_step`) shape;
#   * the 0.11.2-era anchor notes/data/texmo-topconfs-final.jsonl is
#     RETIRED twice over: wrong route, and it covers the superseded
#     163-config set (top_confs.jsonl became the 223-config 16k set at
#     112ae10).  The anchor is now
#     notes/data/topconfs16k-metal-2026-08-22.jsonl -- same route, same
#     config set.
#   * the suite-CSV (106-config) perf anchor, for runs that bench the
#     suite rather than top_confs, is the 0.11.5 release native arm:
#     $TEXMO_SUITE_ANCHOR (see below).  It still lives in the bench cache;
#     commit it under notes/data/ with the next release's raw data.
#
# LAST-RELEASE COMPARISON (0.12.0, release rule 2).  The standing anchor
# above is the 2026-08-22 run; 0.11.9's gate measured 1.139x faster than it
# and 0.12.0's 1.178x, so a 10 % regression against the last release would
# still clear the 3 % geomean bar.  The sweep is therefore ALSO compared,
# with the same thresholds, against the last release's own gate run on its
# release binary: $TEXMO_PREV_RELEASE, default
# notes/data/texmo-topconfs-2026-11-26.jsonl (0.12.0 gate,
# frozen-0120rc2-07ccf7b6, jax 0.12.0.1, macOS 27.2.1; 0.11.9's
# texmo-topconfs-2026-09-27.jsonl, jax 0.11.2 on macOS 26.6.2, until 0.12.0
# shipped).  A regression against either is a gate failure, and so is an
# anchor or last-release config the new sweep lacks.  TEXMO_PREV_RELEASE=
# (empty) turns the second comparison off -- loudly: WARN in the log, the
# report and the record.  Move TEXMO_PREV_RELEASE to this release's sweep
# after it ships.  (A pin move or an OS change between the reference and the
# new sweep can move a config by itself -- jax 0.12 reordered the AD sums of
# 22 norm/rmsnorm backward configs -- so attribute a delta before calling it
# the plugin's either way.)
#
# Wall time: (a) ~40-60 min, (b) ~1-1.5 h.
#
# Output under $GATE_DIR:
#   texmo_check.log, texmo_check.stamp.json, texmo_topconfs.log,
#   texmo_compare.log, texmo_gate.md, texmo_gate.json,
#   texmo-topconfs-$GATE_DATE.jsonl (the sweep)
#   perf raw data: a copy of the sweep as notes/data/texmo-topconfs-
#   $GATE_DATE.jsonl (commit it), made only AFTER the report exists (fix
#   round 5); the step refuses to start (exit 2) when that path -- or the
#   sweep's -- resolves to a file git tracks (GATE_DATE=2026-09-27 would
#   have overwritten 0.11.9's reference, GATE_DATE=2026-11-26 would
#   overwrite 0.12.0's).  GATE_DATE is just a
#   name: an alpha snapshot runs with RELEASE_GATE_DIR=<alpha dir>
#   GATE_DATE=0.12.0a1, without --smoke.
#
# THE LOADER (fix round 5): the correctness driver runs under
# scripts/release/stamp_run.py (exactly `python plugin-native/texmo_gate.py`,
# plus a stamp of the jax_plugins.metal it ran), every sweep record carries
# its process's own stamp, and the report compares both with the identity's
# loader hash.
#
# REFERENCES AND PROVENANCE (fix round 4).  Outside --smoke every reference
# is the tracked default below (texmo_gate_report.py DEFAULT_REFS): an
# inherited TEXMO_* / CHECK_TOL / BENCH_* is refused at the step start
# (gatelib.sh; TEXMO_PREV_RELEASE only when non-empty), and the report
# requires the tracked, unmodified files and records their sha256.  The
# correctness run must be complete (its SUMMARY's "of T" = the suite CSV's
# 106 configurations), the perf sweep must finish, and every sweep record
# must carry this gate's identity (bench_texmo_pjrt.py stamps
# METALJAX_GATE_IDENTITY): the old --out file is removed before (b), so a
# sweep killed before it writes cannot leave another run's data in place.
#
# Exit: 0 pass, 1 gate fail, 2 harness error.
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")
. "$HERE/gatelib.sh"

SMOKE=0
[ "${1:-}" = "--smoke" ] && SMOKE=1
MJ_GATE_SMOKE=$SMOKE

gate_init
gate_require_plugin texmo_gate || exit 2
SUITE_CSV=${TEXMO_SUITE_CSV:-$MJ_ROOT/benchmarks/texmo-suite.csv}
TOPCONFS=${TEXMO_TOPCONFS:-$MJ_ROOT/top_confs.jsonl}
ANCHOR=${TEXMO_ANCHOR:-$MJ_ROOT/notes/data/topconfs16k-metal-2026-08-22.jsonl}
# The last release's own sweep (0.12.0 gate run; see the header).
TEXMO_PREV_RELEASE=${TEXMO_PREV_RELEASE-$MJ_ROOT/notes/data/texmo-topconfs-2026-11-26.jsonl}
TEXMO_PREV_LABEL=${TEXMO_PREV_LABEL:-0.12.0 release gate (frozen-0120rc2-07ccf7b6, jax 0.12.0.1, macOS 27.2.1)}
# Not used by this gate's compare leg; recorded so the suite-perf anchor
# has one home.  (0.11.5 release native arm.)
TEXMO_SUITE_ANCHOR=${TEXMO_SUITE_ANCHOR:-$HOME/.cache/metaljax-bench/logs/release-0.11.5/suite106-native.jsonl}
NEW_JSONL=$GATE_DIR/texmo-topconfs-$GATE_DATE.jsonl
NOTES_COPY=$MJ_ROOT/notes/data/texmo-topconfs-$GATE_DATE.jsonl
CHECK_STEPS=${TEXMO_CHECK_STEPS:-8}
SUFFIX=""
CHECK_ARGS=()
BENCH_ARGS=()

if [ $SMOKE -eq 1 ]; then
  SUFFIX="-smoke"
  SUITE_CSV=${TEXMO_SUITE_CSV:-$HERE/smoke_texmo_configs.csv}
  NEW_JSONL=${TEXMO_OUT:-$GATE_DIR/texmo-topconfs-smoke.jsonl}
  NOTES_COPY=""
  CHECK_STEPS=${TEXMO_CHECK_STEPS:-2}
  BENCH_ARGS=(--only "${TEXMO_SMOKE_FILTER:-rnn.1.tanh-suffix.4-dense.1.tanh}")
  gate_say "SMOKE mode: csv=$SUITE_CSV steps=$CHECK_STEPS" \
           "filter=${TEXMO_SMOKE_FILTER:-rnn.1.tanh-suffix.4-dense.1.tanh}"
fi

# An output path must never be a file git tracks (a reference): refuse
# before any GPU work.  (realpath: a symlink or ../ spelling is the same
# file.)
tracked_output() {  # path -> prints the tracked relative path, if any
  "$MJ_PY" - "$MJ_ROOT" "$1" <<'PYX'
import os, subprocess, sys
root, path = os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])
if path.startswith(root + os.sep):
    rel = os.path.relpath(path, root)
    idx = subprocess.run(["git", "-C", root, "ls-files", "--error-unmatch",
                          "--", rel], capture_output=True).returncode == 0
    head = subprocess.run(["git", "-C", root, "cat-file", "-e",
                           "HEAD:./" + rel], capture_output=True).returncode == 0
    if idx or head:
        print(rel)
PYX
}
for _out in "$NEW_JSONL" ${NOTES_COPY:+"$NOTES_COPY"}; do
  _t=$(tracked_output "$_out")
  if [ -n "$_t" ]; then
    gate_say "ERROR: output $_out is the tracked file $_t (GATE_DATE=$GATE_DATE /" \
             "TEXMO_OUT): a gate step never overwrites a reference; pick another GATE_DATE"
    exit 2
  fi
done

if [ -z "$TEXMO_PREV_RELEASE" ]; then
  gate_say "WARN: TEXMO_PREV_RELEASE is empty -- the last-release comparison is OFF" \
           "(the report and texmo_gate.json say so; the step is at best WARN)"
fi

CHECK_LOG=$GATE_DIR/texmo_check$SUFFIX.log
TOP_LOG=$GATE_DIR/texmo_topconfs$SUFFIX.log
CMP_LOG=$GATE_DIR/texmo_compare$SUFFIX.log
MD=$GATE_DIR/texmo_gate$SUFFIX.md
JSON=$GATE_DIR/texmo_gate$SUFFIX.json

trap gate_unlock EXIT
gate_lock
T0=$(gate_now)

CHECK_STAMP=$GATE_DIR/texmo_check$SUFFIX.stamp.json
gate_say "(a) plugin-native/texmo_gate.py $SUITE_CSV ($CHECK_STEPS steps/chunk) -> $CHECK_LOG"
# stamp_run.py: exactly `python plugin-native/texmo_gate.py ...` (cwd, argv,
# sys.path[0]) plus a stamp of the loader that process ran
(cd "$MJ_ROOT" && "$MJ_PY" "$MJ_ROOT/scripts/release/stamp_run.py" \
    --stamp "$CHECK_STAMP" -- plugin-native/texmo_gate.py "$SUITE_CSV" \
    "$CHECK_STEPS" ${CHECK_ARGS[@]+"${CHECK_ARGS[@]}"}) > "$CHECK_LOG" 2>&1
CHECK_RC=$?
gate_say "    check rc=$CHECK_RC; $(grep -c '^ok' "$CHECK_LOG" 2>/dev/null) ok lines"

# never compare a sweep this step did not write (another run, another binary)
rm -f "$NEW_JSONL"
gate_say "(b) bench_texmo_pjrt.py -> $NEW_JSONL (log $TOP_LOG)"
# ${BENCH_ARGS[@]+...}: bash 3.2 + set -u errors on an empty array expansion
(cd "$MJ_ROOT" && "$MJ_PY" scripts/bench_texmo_pjrt.py "$TOPCONFS" \
    --out "$NEW_JSONL" ${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"}) > "$TOP_LOG" 2>&1
TOP_RC=$?
gate_say "    topconfs rc=$TOP_RC"

gate_say "(c) texmo_topconfs_compare.py $ANCHOR $NEW_JSONL -> $CMP_LOG"
(cd "$MJ_ROOT" && "$MJ_PY" scripts/texmo_topconfs_compare.py \
    "$ANCHOR" "$NEW_JSONL") > "$CMP_LOG" 2>&1
CMP_RC=$?
gate_say "    compare rc=$CMP_RC"

T1=$(gate_now)
SECS=$(gate_elapsed "$T0" "$T1")
gate_unlock
gate_recheck_plugin texmo_gate || CHECK_RC=2

rm -f "$MD" "$JSON"
"$MJ_PY" "$MJ_ROOT/scripts/release/texmo_gate_report.py" \
    --check-log "$CHECK_LOG" --check-rc "$CHECK_RC" \
    --topconfs-log "$TOP_LOG" --topconfs-rc "$TOP_RC" \
    --compare-log "$CMP_LOG" --compare-rc "$CMP_RC" \
    --anchor "$ANCHOR" --new "$NEW_JSONL" \
    --suite-csv "$SUITE_CSV" --topconfs "$TOPCONFS" \
    --identity "$METALJAX_GATE_IDENTITY" --plugin "$METALJAX_PLUGIN_PATH" \
    --start "$T0" --loader-sha256 "$MJ_LOADER_SHA256" --check-stamp "$CHECK_STAMP" \
    ${TEXMO_PREV_RELEASE:+--prev-release "$TEXMO_PREV_RELEASE" --prev-label "$TEXMO_PREV_LABEL"} \
    --seconds "$SECS" --md "$MD" --json "$JSON" \
    $([ $SMOKE -eq 1 ] && echo --smoke)
RRC=$?

# the raw sweep goes to notes/data/ only now that the report exists (and
# never over a tracked file: checked at the start)
if [ -n "${NOTES_COPY:-}" ]; then
  if [ -f "$MD" ] && [ -f "$JSON" ] && [ -f "$NEW_JSONL" ]; then
    cp -f "$NEW_JSONL" "$NOTES_COPY" && gate_say "sweep copied to $NOTES_COPY (commit it with the release)"
  else
    gate_say "no report or no sweep: nothing copied to notes/data"
  fi
fi

gate_say "TEXMO_GATE_DONE rc=$RRC (${SECS}s)"
exit $RRC
