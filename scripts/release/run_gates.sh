#!/usr/bin/env bash
# Release-gate orchestrator — steps 2, 3, 4 then the consolidated summary.
#
#   nohup scripts/release/run_gates.sh > ~/gates.log 2>&1 &
#   scripts/release/run_gates.sh --smoke        # cheap plumbing check
#   scripts/release/run_gates.sh --only texmo   # one step (jax|texmo|models)
#
# Runs the three gates STRICTLY SEQUENTIALLY (they all want the whole GPU)
# and CONTINUES ON GATE FAILURE, so one overnight run yields the complete
# picture rather than stopping at the first problem.  Per-step wall time and
# exit status are recorded in $GATE_DIR/steps.tsv; scripts/release/summary.py
# then consolidates every step into $GATE_DIR/summary.md — the step-5 report
# Oleg greenlights from.
#
# Everything lands in ~/.cache/metaljax-bench/logs/release-gate/<date>/
# (override: RELEASE_GATE_DIR, or GATE_DATE for the directory name only).
#
# Every step measures METALJAX_PLUGIN_PATH, which must name the plugin of
# the frozen release BUNDLE -- plugin + its MLX runtime + mlx.metallib, made
# by scripts/release/plugin_identity.py freeze (release rule 1; gatelib.sh
# gate_require_plugin): there is no default and no fallback to a dev build.
#
# THE VERDICT IS summary.py's (fix round 5).  The final line is
#   RELEASE_GATES_DONE overall=<VERDICT> failed_steps=N dir=<gate dir>
# and the exit code is the overall verdict's: 0 PASS/WARN, 1 REGRESSION,
# 3 INCOMPLETE, 4 REGRESSION-ACCEPTED, 2 harness error (summary.py died or
# wrote no verdict: overall=ERROR).  failed_steps counts the steps of THIS
# batch that are not PASS/WARN; it is never the verdict.  A PARTIAL batch
# (--only) never reads clean: its line says overall=PARTIAL(<verdict>) and,
# when the consolidated verdict is PASS/WARN, it exits 3 -- the whole gate's
# verdict is then summary.py's own, run over the directory (RELEASING.md).
# One gate directory measures ONE identity: a rerun into a directory whose
# plugin.txt holds another binary's records is refused (exit 2; gatelib.sh
# gate_require_plugin) -- pick a new GATE_DATE / RELEASE_GATE_DIR.
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")
. "$HERE/gatelib.sh"
# Every step runs in its own process and re-sources gatelib.sh, which takes
# GATE_DATE from `date` when it is not in the environment: without these
# exports a run started before midnight put the steps that start after it
# into the next day's directory (their records missing here: ERROR).
export GATE_DATE
export RELEASE_GATE_DIR=$GATE_DIR

SMOKE=""
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE="--smoke" ;;
    --only) shift; ONLY="${1:-}" ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

case "$ONLY" in ""|jax|texmo|models) ;; *) echo "--only takes jax, texmo or models, not '$ONLY'" >&2; exit 2 ;; esac
[ -n "$SMOKE" ] && MJ_GATE_SMOKE=1
gate_init
gate_require_plugin run_gates || exit 2
STEPS=$GATE_DIR/steps.tsv
: > "$STEPS"
gate_say "release gates -> $GATE_DIR ${SMOKE:+(SMOKE)}"
gate_say "tree: $(cd "$MJ_ROOT" && git rev-parse --short HEAD) $(cd "$MJ_ROOT" && git status --porcelain | wc -l | tr -d ' ') dirty files"

FAILS=0

run_step() {  # name json-stem script...
  local name=$1 stem=$2; shift 2
  if [ -n "$ONLY" ] && [ "$ONLY" != "$name" ]; then
    gate_say "skip $name (--only $ONLY)"
    printf '%s\tSKIP\t0\t0\n' "$name" >> "$STEPS"
    return 0
  fi
  local t0 t1 secs rc status json
  json=$GATE_DIR/$stem${SMOKE:+-smoke}.json
  # A record left by an earlier run must never stand in for this one: remove
  # it, so a step that dies before writing its verdict reads ERROR.
  rm -f "$json"
  gate_say "==== START $name"
  t0=$(gate_now)
  "$@" ${SMOKE:+$SMOKE}
  rc=$?
  t1=$(gate_now)
  secs=$(gate_elapsed "$t0" "$t1")
  # The step's own verdict is the status (PASS / WARN / FAIL / REGRESSION /
  # INCOMPLETE); without a fresh record the step died: ERROR.  A record that
  # says PASS with a non-zero exit is contradictory and reads ERROR too.
  status=ERROR
  if [ -f "$json" ]; then
    status=$("$MJ_PY" -c \
      'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' \
      "$json" 2>/dev/null)
    [ -z "$status" ] && status=ERROR
    { [ "$status" = PASS ] || [ "$status" = WARN ]; } && [ $rc -ne 0 ] && status=ERROR
    # REGRESSION-ACCEPTED (known regressions Oleg signed off) is its own
    # status with its own exit code 4 -- anything else is contradictory
    [ "$status" = REGRESSION-ACCEPTED ] && [ $rc -ne 4 ] && status=ERROR
  fi
  case "$status" in PASS|WARN) ;; *) FAILS=$((FAILS + 1)) ;; esac
  printf '%s\t%s\t%s\t%s\n' "$name" "$status" "$secs" "$rc" >> "$STEPS"
  gate_say "==== END   $name status=$status rc=$rc ${secs}s"
}

run_step jax    jax_suite  "$HERE/jax_suite.sh"
run_step texmo  texmo_gate "$HERE/texmo_gate.sh"
run_step models model_gate "$HERE/model_gate.sh"

gate_say "consolidating summary"
VERDICT_FILE=$GATE_DIR/summary${SMOKE:+-smoke}.verdict
rm -f "$VERDICT_FILE"
"$MJ_PY" "$HERE/summary.py" --gate-dir "$GATE_DIR" ${SMOKE:+--smoke} \
    --out "$GATE_DIR/summary${SMOKE:+-smoke}.md" --verdict-out "$VERDICT_FILE"
SRC=$?
OVERALL=$(cat "$VERDICT_FILE" 2>/dev/null | head -1)
case "$OVERALL:$SRC" in
  PASS:0|WARN:0) RC=0 ;;
  REGRESSION:1) RC=1 ;;
  INCOMPLETE:3) RC=3 ;;
  REGRESSION-ACCEPTED:4) RC=4 ;;
  *) OVERALL="ERROR(summary rc=$SRC, verdict '${OVERALL:-none}')"; RC=2 ;;
esac
# a batch that ran no step clean can never be overall clean
if [ $RC -eq 0 ] && [ $FAILS -ne 0 ]; then OVERALL="ERROR(summary $OVERALL with $FAILS failed step(s))"; RC=2; fi
if [ -n "$ONLY" ]; then
  OVERALL="PARTIAL($OVERALL)"
  [ $RC -eq 0 ] && RC=3
fi

echo
echo "per-step wall time:"
awk -F'\t' '{printf "  %-8s %-6s %8.1f s (%.2f h) rc=%s\n", $1, $2, $3, $3/3600, $4}' "$STEPS"
echo
gate_say "summary: $GATE_DIR/summary${SMOKE:+-smoke}.md"
echo "RELEASE_GATES_DONE overall=$OVERALL failed_steps=$FAILS dir=$GATE_DIR"
exit $RC
