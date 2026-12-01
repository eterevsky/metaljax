#!/usr/bin/env bash
# Release gate step 2 — the pinned jax test suite (jax-v0.12.1/tests).
#
#   METALJAX_PLUGIN_PATH=~/.cache/metaljax-bench/frozen-<tag>-<sha8>/libmetal_pjrt_native.dylib \
#       scripts/release/jax_suite.sh [--smoke]
#
# (the plugin of a frozen bundle -- plugin + its MLX runtime + mlx.metallib,
# made by scripts/release/plugin_identity.py freeze; gatelib.sh refuses
# anything else)
#
# Runs scripts/run_jax_tests.py over the PINNED checkout -- its default tree,
# run_jax_tests.PIN_DIR, the single place the pin is named (notes/
# jax-0.12-pin.md) -- sequentially:
#
#     .venv/bin/python scripts/run_jax_tests.py <outdir> --python .venv/bin/python --jobs 1
#
# --jobs 1 is load-bearing: parallel (3/4-job) runs UNDER-report failures
# (campaign lesson, CLAUDE.md item 20 — fft_test showed 3 failures at 4 jobs
# vs 5 sequentially); jax_suite_diff.py calls a --jobs != 1 run INCOMPLETE.
# Node ids read "jax-v0.12.1/tests/<file>.py::..." (the runner runs pytest
# from the directory that contains the checkout), which is how the whitelist
# notes/data/pinned-0.12.1-failures.txt is keyed.
#
# Run-anyway pass: when notes/data/pinned-<pin>-run-anyway.txt lists ids, the
# runner runs them in a second pytest process per file after the normal pass
# (never mixed into its counts) and jax_suite_diff.py judges them against
# pinned-<pin>-run-anyway-counts.csv (RELEASING.md step 2).
#
# Wall time: ~25-35 min for the top-level files (168 in jax-v0.12.1, 163 in
# jax-v0.12.0.1: 24.0 min at the 0.11.9 gate on jax 0.11.2; 25.8 min for
# gap-1111/suite-m12 on jax 0.12.0.1), plus the included subdirectory
# third_party/ (one file, so 169 selected on 0.12.1; the runner header says
# why pallas/, mosaic/, multiprocess/, thunky/, numerics/, filecheck/ are not).
#
# Output (all under $GATE_DIR = ~/.cache/metaljax-bench/logs/release-gate/<date>):
#   jaxtests/            run.json, selection.txt, per-file .log and
#                        .outcomes.json, summary.csv, failures.txt, errors.txt
#   jax_suite.log        raw driver stdout/stderr
#   jax_suite.md         markdown gate summary
#   jax_suite.json       machine-readable step record (read by summary.py)
#
# Verdict (jax_suite_diff.py): PASS / REGRESSION (a failing or erroring test
# not in the whitelist -- a test with a failed subtest counts, keyed by its
# parent id -- an UNCLASSIFIED whitelist entry whose test fails, or coverage
# lost against the per-file baseline notes/data/pinned-0.12.1-counts.csv)
# / INCOMPLETE (the run cannot vouch for itself) / REGRESSION-ACCEPTED (only
# entries classed "ACCEPTED-REGRESSION: <sign-off>" fail; never a PASS).
# Fix round 5: the whitelist and baseline must be COMMITTED (byte-identical
# to HEAD; their sha256 and HEAD go into jax_suite.json), every pytest
# process stamps the loader it ran (mj_outcomes) and it must be the
# identity's, and PYTEST_ADDOPTS / PYTEST_PLUGINS are refused at the start
# (gatelib.sh passes --pytest for this step) -- otherwise INCOMPLETE / exit 2.
# Exit code: 0 PASS, 1 REGRESSION, 3 INCOMPLETE, 4 REGRESSION-ACCEPTED,
# 2 harness error.
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")
. "$HERE/gatelib.sh"

SMOKE=0
[ "${1:-}" = "--smoke" ] && SMOKE=1
MJ_GATE_SMOKE=$SMOKE

gate_init
gate_require_plugin jax_suite || exit 2
# The run's tree, whitelist and baseline are the pin's own (run_jax_tests.
# PIN_DIR, notes/data/pinned-<pin>-{failures.txt,counts.csv}).  The
# JAX_SUITE_* overrides exist for smoke runs only: outside --smoke
# gate_require_plugin refuses them when inherited, and jax_suite_diff.py
# calls a run judged against any other whitelist / baseline INCOMPLETE.
OVR=()
if [ $SMOKE -eq 1 ]; then
  [ -n "${JAX_SUITE_TESTS:-}" ] && OVR+=(--tests "$JAX_SUITE_TESTS")
  # another run-anyway list (smoke only; the gate's is the pin's own,
  # notes/data/pinned-<pin>-run-anyway.txt)
  [ -n "${JAX_SUITE_RUN_ANYWAY:-}" ] && OVR+=(--run-anyway "$JAX_SUITE_RUN_ANYWAY")
fi
OUTDIR=$GATE_DIR/jaxtests
LOG=$GATE_DIR/jax_suite.log
EXTRA=()
if [ $SMOKE -eq 1 ]; then
  OUTDIR=$GATE_DIR/jaxtests-smoke
  LOG=$GATE_DIR/jax_suite-smoke.log
  # JAX_SMOKE_FILTER: comma-separated file paths (an exact relative path
  # selects that file alone) or substrings of them (any matches)
  IFS=, read -r -a _SMOKE_F <<< "${JAX_SMOKE_FILTER:-aot_test}"
  for _f in "${_SMOKE_F[@]}"; do EXTRA+=(--filter "$_f"); done
  gate_say "SMOKE mode: file filter '${JAX_SMOKE_FILTER:-aot_test}'"
fi

trap gate_unlock EXIT
gate_lock

# Fresh outdir: stale per-file logs would leak old FAILED lines into the diff.
rm -rf "$OUTDIR"
mkdir -p "$OUTDIR"

gate_say "jax pinned suite -> $OUTDIR"
T0=$(gate_now)
# ${EXTRA[@]+...}: bash 3.2 + set -u errors on an empty array expansion
# --python: the runner's interpreter is the gate's (the one whose Python side
# gate_require_plugin hashed into the identity), never an inherited
# METALJAX_TEST_PY
"$MJ_PY" "$MJ_ROOT/scripts/run_jax_tests.py" "$OUTDIR" --python "$MJ_PY" \
    --jobs "$([ $SMOKE -eq 1 ] && echo "${JAX_SUITE_JOBS:-1}" || echo 1)" \
    ${OVR[@]+"${OVR[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} \
    > "$LOG" 2>&1
RC=$?
T1=$(gate_now)
SECS=$(gate_elapsed "$T0" "$T1")
gate_unlock
gate_say "driver rc=$RC after ${SECS}s -> $LOG"
gate_recheck_plugin jax_suite || RC=2

MD=$GATE_DIR/jax_suite.md
JSON=$GATE_DIR/jax_suite.json
[ $SMOKE -eq 1 ] && { MD=$GATE_DIR/jax_suite-smoke.md; JSON=$GATE_DIR/jax_suite-smoke.json; }
# A record left by an earlier run must never stand in for this one (if the
# diff dies, summary.py then reads this step as NOT RUN / ERROR).
rm -f "$MD" "$JSON"

REF=()
if [ $SMOKE -eq 1 ]; then
  [ -n "${JAX_SUITE_WHITELIST:-}" ] && REF+=(--whitelist "$JAX_SUITE_WHITELIST")
  [ -n "${JAX_SUITE_COUNTS:-}" ] && REF+=(--counts "$JAX_SUITE_COUNTS")
  [ -n "${JAX_SUITE_RUN_ANYWAY:-}" ] && REF+=(--run-anyway "$JAX_SUITE_RUN_ANYWAY")
fi
"$MJ_PY" "$MJ_ROOT/scripts/release/jax_suite_diff.py" "$OUTDIR" \
    ${REF[@]+"${REF[@]}"} \
    --driver-log "$LOG" --driver-rc "$RC" --seconds "$SECS" \
    --md "$MD" --json "$JSON" $([ $SMOKE -eq 1 ] && echo --smoke)
DRC=$?

gate_say "JAX_SUITE_DONE rc=$DRC (${SECS}s)"
exit $DRC
