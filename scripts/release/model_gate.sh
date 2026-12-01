#!/usr/bin/env bash
# Release gate step 4 — real-model benchmark suite.
#
#   scripts/release/model_gate.sh [--smoke]
#
# Wraps scripts/model_bench/final_run.sh (unmodified) and then audits its
# output:
#   (a) merge/normalize the '[maxtext] <id> / <backend>' + 'RESULT {json}'
#       lines from $OUT.maxtext into records shaped like final_run.jsonl
#   (b) scripts/model_bench/compare_tokens.py on the merged file
#       (bf16 rows must agree with CPU token-for-token; QUANT_ROWS are
#        informational per notes/int8-divergence-verdict.md)
#   (c) per-row timing table vs models.md's LAST-RELEASE column
#       (model_gate_report.py LEDGER_BASELINE, by name; the tracked file,
#       unmodified against HEAD), flagging rows regressed > 10% and rows
#       that newly fail
#
# LOCKING: this wrapper deliberately takes NO lock.  final_run.sh grabs
# /tmp/metaljax-bench.lock around EVERY cell and releases between cells,
# unless METALJAX_GATE_LOCK=0 (exported by a caller that holds the lock for
# the whole gate, as for steps 2 and 3): then it takes none and runs every
# cell inside the caller's hold.  (Before that switch an outer holder
# deadlocked final_run.sh, and per-cell takes let other jobs run between
# cells.)  final_run.sh runs its cells strictly sequentially; we run it once,
# in the foreground, and never in parallel with anything else.
#
# Wall time: 22.2 min at 0.11.9 (release-gate/2026-09-27/steps.tsv).  The
# big-memory rows (8, 9, 10, 12, 15, 17, 21) are not in final_run.sh and
# not judged here: scripts/model_bench/stage_c3.sh measures them.
#
# --smoke SKIPS final_run.sh entirely and exercises the merge + compare +
# table code against the existing ~/.cache/metaljax-bench/logs/final_run.jsonl*
# from the previous gate.
#
# Output under $GATE_DIR: model_final_run.log, model_merged.jsonl,
# model_tokens.log, model_gate.md, model_gate.json
# (final_run.sh itself writes ~/.cache/metaljax-bench/logs/final_run.jsonl{,.maxtext}.)
#
# Venvs: final_run.sh picks them itself (venvs/bench, venvs/gemma and
# maxtext/venv0121, all jax 0.12.1 since the 2026-12-01 move; 0.12.0.1 from
# 13f7ed0 on); METALJAX_PLUGIN_PATH is
# exported to every cell, so each venv's loader loads the gated binary, and
# gate_require_plugin hashes the metaljax Python files each of the three
# resolves into the identity (they must agree).  final_run.sh runs the
# scripts of the tree it lives in (this one) and prints each cell's
# environment into model_final_run.log.
#
# PROVENANCE (fix round 4).  Outside --smoke the report reads exactly the
# file final_run.sh writes ($BENCH_LOGS/final_run.jsonl{,.maxtext}; the
# MODEL_RUN_JSONL override is smoke-only, and gatelib.sh refuses an
# inherited MODEL_* outside --smoke), and every record must carry this
# gate's identity (run_bench.py / adapter_maxtext.py stamp
# METALJAX_GATE_IDENTITY), a start time not before this step's, and the
# platform its backend names (a "cpu" leg that ran on metal is refused); the
# bf16 token-policy rows need BOTH legs.  The verdict knobs (MODEL_REGRESS_TOL,
# MODEL_TOKEN_KNOWN) are honoured only in --smoke; MODEL_REGRESS_FAIL is gone
# (carrying a model regression is a recorded human sign-off, not a switch).
#
# Exit: 0 pass, 1 gate fail, 2 harness error.
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")
. "$HERE/gatelib.sh"

SMOKE=0
[ "${1:-}" = "--smoke" ] && SMOKE=1
MJ_GATE_SMOKE=$SMOKE

gate_init
# The identity's Python side must be what EVERY venv final_run.sh runs
# resolves (they import the loader through editable installs / PYTHONPATH),
# so all three interpreters are hashed and must agree.
MODEL_PYS=()
if [ $SMOKE -eq 0 ]; then
  MODEL_PYS=("$HOME/.cache/metaljax-bench/venvs/gemma/bin/python"
             "$HOME/.cache/metaljax-bench/venvs/bench/bin/python"
             "$HOME/.cache/metaljax-bench/maxtext/venv0121/bin/python")
fi
gate_require_plugin model_gate ${MODEL_PYS[@]+"${MODEL_PYS[@]}"} || exit 2
BENCH_LOGS=$HOME/.cache/metaljax-bench/logs
# final_run.sh's own output file (its OUT); an override only in smoke mode
RAW=$BENCH_LOGS/final_run.jsonl
[ $SMOKE -eq 1 ] && RAW=${MODEL_RUN_JSONL:-$RAW}
SUFFIX=""; [ $SMOKE -eq 1 ] && SUFFIX="-smoke"
RUN_LOG=$GATE_DIR/model_final_run$SUFFIX.log
MERGED=$GATE_DIR/model_merged$SUFFIX.jsonl
TOK_LOG=$GATE_DIR/model_tokens$SUFFIX.log
MD=$GATE_DIR/model_gate$SUFFIX.md
JSON=$GATE_DIR/model_gate$SUFFIX.json

T0=$(gate_now)
if [ $SMOKE -eq 1 ]; then
  gate_say "SMOKE mode: skipping final_run.sh, auditing existing $RAW"
  echo "SMOKE: final_run.sh not executed; auditing pre-existing $RAW" > "$RUN_LOG"
  RUN_RC=0
else
  # final_run.sh APPENDS to $OUT.maxtext (only $OUT itself is truncated):
  # rotate the old side file away so the merge cannot pick up stale rows.
  if [ -s "$RAW.maxtext" ]; then
    mv -f "$RAW.maxtext" "$RAW.maxtext.prev-$(date +%Y%m%dT%H%M%S)"
    gate_say "rotated previous $RAW.maxtext out of the way"
  fi
  # Historical guard: final_run.sh used to end with a texmo re-baseline that
  # rewrote notes/data/texmo-topconfs-final.jsonl in place (it no longer
  # does -- see its trailing NB -- and step 3's anchors are other files).
  # Kept deliberately: if the file changes under the run, the fresh copy is
  # saved under a dated name and the committed one restored.
  ANCHOR_FILE=$MJ_ROOT/notes/data/texmo-topconfs-final.jsonl
  ANCHOR_BAK=$GATE_DIR/texmo-topconfs-final.anchor.bak
  [ -f "$ANCHOR_FILE" ] && cp -f "$ANCHOR_FILE" "$ANCHOR_BAK"

  gate_say "final_run.sh (sequential, per-cell lock, hours) -> $RUN_LOG"
  (cd "$MJ_ROOT" && bash scripts/model_bench/final_run.sh) > "$RUN_LOG" 2>&1
  RUN_RC=$?
  gate_say "final_run.sh rc=$RUN_RC"

  if [ -f "$ANCHOR_BAK" ]; then
    if ! cmp -s "$ANCHOR_BAK" "$ANCHOR_FILE"; then
      cp -f "$ANCHOR_FILE" "$MJ_ROOT/notes/data/texmo-topconfs-$GATE_DATE-finalrun.jsonl"
      cp -f "$ANCHOR_BAK" "$ANCHOR_FILE"
      gate_say "final_run.sh overwrote the topconfs anchor; fresh sweep saved as" \
               "notes/data/texmo-topconfs-$GATE_DATE-finalrun.jsonl, anchor restored"
    fi
  fi
  # Snapshot the raw data next to the gate logs so a later re-run can't
  # overwrite the evidence (final_run.sh truncates final_run.jsonl).
  cp -f "$RAW" "$GATE_DIR/final_run.jsonl" 2>/dev/null || true
  cp -f "$RAW.maxtext" "$GATE_DIR/final_run.jsonl.maxtext" 2>/dev/null || true
fi

T1=$(gate_now)
SECS=$(gate_elapsed "$T0" "$T1")
[ $SMOKE -eq 1 ] || gate_recheck_plugin model_gate || RUN_RC=2

rm -f "$MD" "$JSON"
"$MJ_PY" "$MJ_ROOT/scripts/release/model_gate_report.py" \
    --raw "$RAW" --merged "$MERGED" --tokens-log "$TOK_LOG" \
    --run-log "$RUN_LOG" --run-rc "$RUN_RC" \
    --identity "$METALJAX_GATE_IDENTITY" --start "$T0" \
    --loader-sha256 "$MJ_LOADER_SHA256" \
    --ledger "$MJ_ROOT/models.md" \
    --seconds "$SECS" --md "$MD" --json "$JSON" \
    $([ $SMOKE -eq 1 ] && echo --smoke)
RRC=$?

gate_say "MODEL_GATE_DONE rc=$RRC (${SECS}s)"
exit $RRC
