#!/usr/bin/env bash
# Release gate, the big-memory model rows: the rows of models.md that
# final_run.sh (gate step 4) does not run -- 8, 9, 10, 12, 15, 17, 21 -- and
# row 7's two standalone re-draws, one guarded process per cell, on the
# frozen release bundle.  These are the rows the no-panic contract is about
# (CLAUDE.md): a clean RESOURCE_EXHAUSTED or a guard kill is a data point, a
# wedge never.
#
#   stage_c3.sh [rows] [gate dir]
#     rows: comma list (default below); run in this script's order, which is
#           the 0.11.9 order, whatever order the list has
#     gate dir: the argument, else RELEASE_GATE_DIR (required); logs and
#           records land in <gate dir>/c3/, indexed in <gate dir>/c3/cells.tsv
#   METALJAX_PLUGIN_PATH (required): the plugin of the frozen bundle
#   METALJAX_GATE_IDENTITY: the gate identity; else read from <gate
#           dir>/plugin.txt (written by run_gates.sh); refused without one
#   METALJAX_GATE_LOCK=0: the caller holds the machine lock
#           (scripts/release/rc_gate_run.sh; refused when no lock with an
#           owner file exists, or when its owner's pid is not this script
#           or an ancestor of it); unset or 1: this script takes it for the
#           whole stage; any other value is refused.  Either way every
#           nested script runs with METALJAX_GATE_LOCK=0 and takes no lock
#           (c3_lock.sh).
#   stage_c3.sh --check-rows <rows>: only check the row list (exit 0 or 2),
#           as rc_gate_run.sh does before its hold.
#
# A port of the 0.11.9 gate's stage C3 (logs/gate-0.11.9/models/stageC3.sh,
# run by logs/gate-0.11.9/chain.sh on 2026-09-27 22:59-23:54) and the
# scripts it called: gate_model.sh -> c3_row.sh, row12_gate.sh ->
# c3_row12_mixtral.sh, logs/head-final/mx.sh -> c3_maxtext_cell.sh, bn.sh ->
# c3_bench_cell.sh, run.sh -> c3_redraw_cell.sh.  What changed, and nothing
# else:
#   * the plugin is METALJAX_PLUGIN_PATH, never a hard-coded binary: refused
#     when unset, not a file or a build output (bazel-bin, plugin-native/,
#     src/); its sha256 replaces the hard-coded sha assertion and must match
#     METALJAX_PLUGIN_SHA256 and plugin.txt when either is there;
#   * the gate identity is exported to every cell, so run_bench.py /
#     adapter_maxtext.py write it into their records (gate_identity);
#   * the maxtext rows (10, 15) run on maxtext/venv0121 (jax 0.12.1); the
#     0.12.0 gate ran them on maxtext/venv012 (jax 0.12.0.1), 0.11.9 on
#     maxtext/venv (jax 0.11.0);
#   * logs go to <gate dir>/c3/, never logs/gate-0.11.9 or logs/head-final;
#   * one lock switch for every script (c3_lock.sh); the trap removes only a
#     lock whose owner file is ours, and no script of the stage exits while
#     a child still runs (a killed stage waits for its cell's model);
#   * before every cell and before the stage ends it waits until no model
#     process of an earlier cell is left (c3_models_gone: a hand-KILLed
#     mem_guard.sh or cell script no longer lets the next cell start beside
#     a loaded model), then 60 s more when it did wait; the stage's own exit
#     (a TERM included) waits the same way before it frees a lock it took;
#     waiting only, no envelope value changes;
#   * a cell's exit status is logged (0.11.9 logged tee's for row 12), and
#     so is what its record says (cells.tsv: "ok" or why there is no
#     number); a cell with no number fails the stage (0.11.9's in-sequence
#     row 12 was RESOURCE_EXHAUSTED with exit 0 and read "rc=0");
#   * row 20 is absent (excluded since 0.11.9, Oleg 2026-09-28: never run in
#     any form); rows row10 (8-token) and row11k were in stageC3.sh but not in
#     the 0.11.9 run (row 10's ledger cell is the manifest workload, row10m;
#     row 11 is final_run.sh's) and are not ported;
#   * 0.11.9's step c4 (rows 7 x2, 3 x2, 17b standalone) is split: c4r7 (the
#     two row-7 re-draws: models.md's 0.11.9 row-7 cell is the standalone
#     reading, so the battery cell needs them beside it) is a default row,
#     c4r3 and c4r17b run only when named.  A re-draw is reported next to the
#     battery cell, never in its place.
#
# THE ENVELOPES ARE 0.11.9's (Oleg approved each): the mem_guard budget, the
# system and RSS guards (mem_guard.sh's defaults 100 / 110 where a row sets
# none), the governor variables, the stream throttle, the compile-bytes
# cap, the settle prechecks and the sleeps between rows, the decode lengths
# and METALJAX_DEBUG.  Each is set per cell below or in the cell script --
# never inherited: this script refuses an inherited variable of those
# families (the measured process sees exactly the 0.11.9 settings).  Several
# are of families gatelib.sh refuses when INHERITED by a gate step
# (METALJAX_*, JAX_*, BENCH_*, KERAS_*, MAXTEXT_*); here they are the rows'
# own settings, passed with `env` to the one cell, as final_run.sh passes
# its per-cell JAX_PLATFORMS / MAXTEXT_*.
#
# Exit: 0 every cell exited 0 AND its record holds a number of this gate's
# identity; 1 a cell did not (a guard kill 137, a crash, a clean
# RESOURCE_EXHAUSTED -- run_bench.py exits 0 with ok=false -- a missing
# RESULT line, another identity: driver.log says "CELL <tag> NOT OK");
# 2 refused; 75 the lock was not obtained in 4 h.  A failing cell never
# stops the later rows.  The cells are judged by hand against models.md's
# last release column (model_gate_report.py does not read them), as at
# 0.11.9 (notes/release-gates-0.11.9.md, "Stage C3"), EXCEPT rows 10 and 15,
# whose 0.12.0 regressions Oleg accepted for that release only: row10m's
# speed against 0.11.9's 20.3 ms/token (presplit 19.1), never 0.12.0's
# 42.3; peak memory against 0.11.9's flight logs, row 15t 53 GiB (26-28
# held after the load), row 10 83 GiB (presplit 87).  RELEASING.md ("The
# big-memory rows") says where the numbers come from and when the
# exception ends.
# an inherited SHELLOPTS (errexit would end the stage silently at the first
# failing command) or BASHOPTS: refused before anything can fail
if env | grep -qE '^(SHELLOPTS|BASHOPTS)='; then
  echo "stage_c3: REFUSED: inherited SHELLOPTS / BASHOPTS (launch it under env -i)" >&2
  exit 2
fi
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/c3_lock.sh"
C3_STAGE_UP=0    # 1 once the stage logs into its gate directory
C3_DEFAULT=row15t,row15d,row9,row8,row17a,row17b,row12,row10m,row21,c4r7
C3_ALL=row15t,row15d,row9,row8,row17a,row17b,row12,row10m,row21,c4r7,c4r3,c4r17b
CHECK_ONLY=0
if [ "${1:-}" = --check-rows ]; then CHECK_ONLY=1; shift; fi
STEPS=${1:-$C3_DEFAULT}
GD=${2:-${RELEASE_GATE_DIR:-}}
B=$HOME/.cache/metaljax-bench
BENCH=$B/venvs/bench/bin/python
MAXT=$B/maxtext/venv0121/bin/python
has() { case ",$STEPS," in *",$1,"*) return 0;; *) return 1;; esac; }
die() { echo "stage_c3: REFUSED: $*" >&2; exit 2; }

# ---- preconditions (before the lock: refusing costs nothing) -------------
# a comma list without blanks or empty elements ("row9, row8" would drop
# row 8 silently: the loop splits on blanks, has() matches ",row8,")
case "$STEPS" in
  *[[:space:]]*|,*|*,|*,,*) die "row list '$STEPS': a comma list without blanks or empty elements (rows: $C3_ALL)" ;;
esac
for s in ${STEPS//,/ }; do
  case "$s" in
    row20) die "row 20 is excluded (Oleg, 2026-09-28; models.md note e): it is never run in any form" ;;
  esac
  case ",$C3_ALL," in *",$s,"*) ;; *) die "unknown row '$s' (rows: $C3_ALL)" ;; esac
done
[ "$CHECK_ONLY" = 0 ] || exit 0
[ -n "$GD" ] || die "no gate directory (argument 2 or RELEASE_GATE_DIR)"
case "$GD" in *gate-0.11.9*|*head-final*) die "$GD is a 0.11.9 log directory" ;; esac
# the rows' own settings are set per cell; an inherited one would change the
# envelope (and the old per-script switches would now be ignored silently);
# BASH_ENV / ENV: every nested bash would source it after this check;
# BASH_FUNC_*: an exported function (e.g. `sleep`) would replace a command
# in every nested bash -- a no-op sleep zeroes the between-row sleeps;
# SHELLOPTS / BASHOPTS / CDPATH / GLOBIGNORE reach every nested bash; GIT_DIR
# and the other repository-locating GIT_ variables (not GIT_EDITOR & co.)
# would point the tree record at another repository; the proxy and CA
# variables would change rows 12 and 17's Kaggle requests at load
BAD=$(env | cut -d= -f1 | grep -E '^(GUARD_|BENCH_|MJ_INGEST_|MJDBG_|MLX_|JAX_|XLA_|DYLD_|KERAS_|MAXTEXT_|KMP_|METALJAX_|BASH_FUNC_|SSL_CERT_|GIT_(DIR|WORK_TREE|INDEX_FILE|CONFIG|OBJECT_DIRECTORY|ALTERNATE_OBJECT_DIRECTORIES|COMMON_DIR|CEILING_DIRECTORIES|NAMESPACE|DISCOVERY_ACROSS_FILESYSTEM))|^(MJ_DEBUG|MX_SETTLE_MAX|PYTHONPATH|PYTHONHOME|BASH_ENV|ENV|SHELLOPTS|BASHOPTS|CDPATH|GLOBIGNORE|HTTP_PROXY|HTTPS_PROXY|http_proxy|https_proxy|ALL_PROXY|all_proxy|NO_PROXY|no_proxy|REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE|G5_HOLDS_LOCK|MX_HOLDS_LOCK|OV_HOLDS_LOCK|C3_HOLDS_LOCK)$' \
      | grep -vE '^METALJAX_(PLUGIN_PATH|PLUGIN_SHA256|GATE_IDENTITY|GATE_LOCK)$' | tr '\n' ' ')
[ -z "$BAD" ] || die "inherited variables that would change a row's envelope: $BAD(the lock switch is METALJAX_GATE_LOCK=0)"
msg=$(c3_switch_check 2>&1) || die "${msg#REFUSED: }"
P=${METALJAX_PLUGIN_PATH:-}
[ -n "$P" ] || die "METALJAX_PLUGIN_PATH is not set: name the frozen bundle's plugin (release rule 1)"
[ -f "$P" ] || die "METALJAX_PLUGIN_PATH=$P is not a file"
case "$(basename "$(dirname "$P")")" in
  frozen-*) ;; *) die "$P is not inside a frozen-* bundle (scripts/release/plugin_identity.py freeze)" ;;
esac
PREAL=$(cd "$(dirname "$P")" && pwd -P)/$(basename "$P")
case "$PREAL" in
  */bazel-bin/*|*/bazel-out/*|*/_bazel_*|"$C3_ROOT"/plugin-native/*|"$C3_ROOT"/src/*|"$C3_MAIN"/plugin-native/*|"$C3_MAIN"/src/*)
    die "$P -> $PREAL is a build output; the gate measures a frozen bundle" ;;
esac
SHA=$(shasum -a 256 "$PREAL" | cut -d' ' -f1)
[ -z "${METALJAX_PLUGIN_SHA256:-}" ] || [ "$SHA" = "$METALJAX_PLUGIN_SHA256" ] || \
  die "plugin sha256 $SHA != METALJAX_PLUGIN_SHA256 $METALJAX_PLUGIN_SHA256"
IDENT=${METALJAX_GATE_IDENTITY:-}
if [ -f "$GD/plugin.txt" ]; then
  ids=$(awk -F'\t' '$1 !~ /-end$/ {print $5}' "$GD/plugin.txt" | sort -u)
  shas=$(awk -F'\t' '$1 !~ /-end$/ {print $4}' "$GD/plugin.txt" | sort -u)
  [ "$(echo "$ids" | grep -c .)" -le 1 ] || die "$GD/plugin.txt holds more than one identity"
  [ -z "$shas" ] || [ "$shas" = "$SHA" ] || die "$GD/plugin.txt measured plugin sha256 ${shas:0:16}, this one is ${SHA:0:16}"
  if [ -n "$ids" ]; then
    [ -z "$IDENT" ] || [ "$IDENT" = "$ids" ] || die "METALJAX_GATE_IDENTITY ${IDENT:0:16} != $GD/plugin.txt's ${ids:0:16}"
    IDENT=$ids
  fi
fi
[ -n "$IDENT" ] || die "no gate identity: set METALJAX_GATE_IDENTITY (plugin_identity.py check) or run the gate into $GD first"
for x in "$BENCH" "$MAXT" "$C3_PY"; do [ -x "$x" ] || die "no interpreter $x"; done

mkdir -p "$GD/c3" || exit 2
GD=$(cd "$GD" && pwd)
C3_DIR=$GD/c3
D=$C3_DIR/driver.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$D"; }
C3_STAGE_UP=1
cd "$C3_ROOT" || exit 2

# ---- the lock: ours for the whole stage, or the caller's -----------------
LOCKNOTE="held by the caller (METALJAX_GATE_LOCK=0, owner: $(cat "$C3_LOCK/owner" 2>/dev/null))"
if [ "${METALJAX_GATE_LOCK:-1}" = "1" ]; then
  c3_lock >> "$D" 2>&1          # exits 75 itself after 4 h
  LOCKNOTE="taken: $(tail -1 "$D")"
fi
# from here on, every nested script runs inside this hold
export METALJAX_GATE_LOCK=0
export METALJAX_PLUGIN_PATH=$PREAL METALJAX_PLUGIN_SHA256=$SHA METALJAX_GATE_IDENTITY=$IDENT
export C3_DIR
say "STAGE C3 START rows=$STEPS; lock $LOCKNOTE; plugin $PREAL sha256 ${SHA:0:16}; identity ${IDENT:0:16}; tree $(git rev-parse --short HEAD 2>/dev/null) ($(git status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ') changed files)"
FAILS=0
# a cell failed when it exited non-zero or its cells.tsv line does not read
# "ok" (no record, ok=false, no RESULT line, another identity); counted once
nidx() { if [ -f "$C3_DIR/cells.tsv" ]; then wc -l < "$C3_DIR/cells.tsv" | tr -d ' '; else echo 0; fi; }
cell_done() {  # label rc index-lines-before
  local label=$1 rc=$2 n0=$3 new bad="" tag outcome
  [ "$rc" = 0 ] || bad="exit $rc"
  new=$(tail -n +$((n0 + 1)) "$C3_DIR/cells.tsv" 2>/dev/null)
  if [ -z "$new" ]; then
    bad="${bad:+$bad; }no cells.tsv line"
  else
    while IFS=$'\t' read -r _ tag _ _ outcome _; do
      [ "$outcome" = ok ] || bad="${bad:+$bad; }$tag: $outcome"
    done <<< "$new"
  fi
  if [ -n "$bad" ]; then
    FAILS=$((FAILS + 1))
    say "CELL $label NOT OK: $bad"
  fi
}

# Before every cell, and before the stage ends: wait until no model process
# of an earlier cell is left.  A cell's mem_guard.sh or cell script killed by
# hand (KILL: no trap runs) lets its caller move on while the model -- a
# grandchild, reparented -- is still loaded and, after a mem_guard KILL,
# unguarded; the settle precheck covers every transition but 15t -> 15d
# (none under row 15d's 0.11.9 envelope), and 15t + 15d peak at ~124 GB.
# The model's pid is the `pid=` of its flight log's header (mem_guard.sh).
# A pid counts only while it is still THAT process (fix round 5: pids wrap
# every 20-35 min on this machine, and a stale flight log of an earlier run
# into the same gate directory used to make the stage wait forever on a
# reused pid): its command is still a scripts/model_bench/ one, it is not
# this shell or an ancestor of it, and it started no later than the flight
# log was created (mem_guard.sh starts the model, then creates the log; a
# reused pid starts after the old model died).  After a wait, the stage
# sleeps 60 s more (0.11.9's longest between-row gap, which ran while the
# orphan was still loaded) before the next cell or the end of the stage.
# Waiting only: no envelope value moves.
c3_pstart() {  # pid -> its start, epoch seconds (empty when unknown)
  local s
  s=$(LC_ALL=C ps -o lstart= -p "$1" 2>/dev/null) || return 0
  s=$(echo $s)
  [ -n "$s" ] && LC_ALL=C date -j -f '%a %b %e %T %Y' "$s" +%s 2>/dev/null
}
c3_self_chain() {  # this shell and its ancestors
  local p=$$
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
    printf ' %s' "$p"
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  done
  echo ' '
}
c3_is_model() {  # pid flight-log self-chain: still that cell's model?
  local cmd st bt
  cmd=$(ps -o command= -p "$1" 2>/dev/null) || return 1
  case "$cmd" in *scripts/model_bench/*) ;; *) return 1 ;; esac
  case "$3" in *" $1 "*) return 1 ;; esac
  st=$(c3_pstart "$1"); bt=$(stat -f %B "$2" 2>/dev/null)
  if [ -n "$st" ] && [ -n "$bt" ] && [ "$st" -gt "$bt" ] 2>/dev/null; then
    return 1
  fi
  return 0
}
c3_models_gone() {  # what is about to start
  local f p n=0 self
  self=$(c3_self_chain)
  for f in "$C3_DIR"/*-flight.log; do
    [ -f "$f" ] || continue
    p=$(sed -n '1s/^# guard .* pid=\([0-9][0-9]*\) .*/\1/p' "$f")
    [ -n "$p" ] || continue
    while c3_is_model "$p" "$f" "$self"; do
      [ $((n % 30)) = 0 ] && say "WAIT before $1: the model of $(basename "$f") (pid $p) is still running"
      n=$((n + 1)); sleep 2
    done
  done
  if [ "$n" != 0 ]; then
    say "WAIT before $1: no model of an earlier cell left (waited ~$((n * 2))s); 60 s more before it starts"
    sleep 60
  fi
}
# the stage's own exit (a TERM included) waits for them too, before
# c3_unlock frees a lock this stage took: a model orphaned by a hand KILL is
# no child of this shell, so c3_unlock alone would not wait for it
c3_stage_exit() {
  trap '' TERM INT HUP PIPE
  [ "$C3_STAGE_UP" = 1 ] && c3_models_gone "the stage exits"
  c3_unlock
}
trap c3_stage_exit EXIT

R() {  # R <label> <spec> <route> <python> <budget> [env=val ...] -- [args]
  local label=$1 spec=$2 route=$3 py=$4 budget=$5; shift 5
  local envs=() args=() rc
  while [ $# -gt 0 ]; do
    case "$1" in --) shift; args=("$@"); break;; *) envs+=("$1"); shift;; esac
  done
  c3_models_gone "$label"
  say "ROW $label ($spec) START"
  local t0=$SECONDS n0
  n0=$(nidx)
  env ${envs[@]+"${envs[@]}"} \
    bash "$HERE/c3_row.sh" "$spec" "$route" "$py" "$budget" "$label" \
      ${args[@]+"${args[@]}"} 2>&1 | tee -a "$D"
  rc=${PIPESTATUS[0]}; cell_done "$label" "$rc" "$n0"
  say "ROW $label END rc=$rc elapsed=$((SECONDS-t0))s"
  sleep 60
}

# ---- the rows, in the 0.11.9 order (stageC3.sh:52-126) -------------------
# row 15, maxtext route, 8 decode tokens (stageC3.sh:54-55)
has row15t && R row15t qwix-int8-qwen3-8b maxtext "$MAXT" 92 \
                       GUARD_SYS_GB=110 GUARD_RSS_GB=105 -- --decode-tokens 8

# row 15 forensics: 10 prefill draws + 3 decode steps (stageC3.sh:57-72);
# no settle precheck, no METALJAX_DEBUG, GUARD_SYS_GB left at mem_guard's 100
if has row15d; then
  c3_models_gone row15d
  say "ROW row15d (qwix-int8-qwen3-8b forensics, 10 draws + decode) START"
  t0=$SECONDS; n0=$(nidx)
  OUT=$C3_DIR/row15d-$(date +%m%d-%H%M%S)
  env JAX_PLATFORMS=metal,cpu KMP_DUPLICATE_LIB_OK=TRUE GUARD_RSS_GB=105 \
      METALJAX_SYNC=1 METALJAX_PLUGIN_PATH="$PREAL" \
    bash scripts/model_bench/mem_guard.sh 92 "$OUT-flight.log" \
    "$MAXT" scripts/model_bench/row15_forensics.py --bench qwix-int8-qwen3-8b \
      --prefill-reps 10 --decode 3 > "$OUT.log" 2>&1
  rc=$?
  c3_index row15d qwix-int8-qwen3-8b "$rc" "$OUT.log" "$OUT-flight.log"
  cell_done row15d "$rc" "$n0"
  say "ROW row15d END rc=$rc elapsed=$((SECONDS-t0))s  $(basename "$OUT").log"
  grep -h "^RESULT" "$OUT.log" | tee -a "$D"
  awk 'NR>1 && $2+0>m {m=$2+0} END{printf "peak footprint: %.1f GB\n", m}' \
    "$OUT-flight.log" | tee -a "$D"
  sleep 30
fi

# row 9: the stream throttle (stageC3.sh:74-75)
has row9   && R row9   r1-distill-32b bench "$BENCH" 80 GUARD_RSS_GB=95 \
                       BENCH_STREAM_THROTTLE_GBPS=0.30 MJ_INGEST_THROTTLE_GBPS=0.30
# row 8 (stageC3.sh:76)
has row8   && R row8   qwen36-35b-a3b bench "$BENCH" 105 GUARD_SYS_GB=110 GUARD_RSS_GB=112
# row 17, 512^2 and 1024^2 with the compile-bytes cap (stageC3.sh:77-79)
has row17a && R row17a sd35-large     bench "$BENCH" 45 BENCH_IMAGE_SIZE=512
has row17b && R row17b sd35-large     bench "$BENCH" 70 BENCH_IMAGE_SIZE=1024 \
                       METALJAX_COMPILE_BYTES_MB=16384

# row 12: Oleg's approved 110 GiB envelope, in its own script (stageC3.sh:81-87)
if has row12; then
  c3_models_gone row12
  say "ROW row12 (mixtral-8x7b, approved envelope 110 GiB) START"
  t0=$SECONDS; n0=$(nidx)
  bash "$HERE/c3_row12_mixtral.sh" 2>&1 | tee -a "$D"
  rc=${PIPESTATUS[0]}; cell_done row12 "$rc" "$n0"
  say "ROW row12 END rc=$rc elapsed=$((SECONDS-t0))s"
  sleep 60
fi

# row 10: the manifest workload (51-token prompt in a 64-slot prefill, 128
# tokens), then the RNG-presplit variant (stageC3.sh:109-114)
if has row10m; then
  say "ROW row10m (deepseek-v2-lite, manifest workload: 51-token prompt, 128 tokens) START"; t0=$SECONDS
  PROMPT=$("$C3_PY" -c 'import json;print(json.load(open("scripts/model_bench/manifest.json"))["prompt"])')
  c3_models_gone row10m
  n0=$(nidx)
  MX_SETTLE_MAX=22 bash "$HERE/c3_maxtext_cell.sh" deepseek-v2-lite 105 row10m GUARD_SYS_GB=110 GUARD_RSS_GB=112 METALJAX_MEM_SYS_MB=107520 MAXTEXT_PREFILL_LEN=64 -- --decode-tokens 128 --prompt "$PROMPT" 2>&1 | tee -a "$D"
  rc=${PIPESTATUS[0]}; cell_done row10m "$rc" "$n0"; say "ROW row10m cell rc=$rc"
  sleep 30
  c3_models_gone row10m-p
  n0=$(nidx)
  MX_SETTLE_MAX=22 bash "$HERE/c3_maxtext_cell.sh" deepseek-v2-lite 105 row10m-p GUARD_SYS_GB=110 GUARD_RSS_GB=112 METALJAX_MEM_SYS_MB=107520 MAXTEXT_PREFILL_LEN=64 MAXTEXT_RNG_PRESPLIT=1 -- --decode-tokens 128 --prompt "$PROMPT" 2>&1 | tee -a "$D"
  rc=${PIPESTATUS[0]}; cell_done row10m-p "$rc" "$n0"
  say "ROW row10m END rc=$rc elapsed=$((SECONDS-t0))s"; sleep 20
fi

# row 21, 128 tokens (stageC3.sh:118-120)
if has row21; then
  c3_models_gone row21
  say "ROW row21 (qwen38-27b-bf16, 128 tokens) START"; t0=$SECONDS; n0=$(nidx)
  MX_SETTLE_MAX=22 bash "$HERE/c3_bench_cell.sh" qwen38-27b-bf16 85 row21 -- --decode-tokens 128 2>&1 | tee -a "$D"
  rc=${PIPESTATUS[0]}; cell_done row21 "$rc" "$n0"
  say "ROW row21 END rc=$rc elapsed=$((SECONDS-t0))s"; sleep 20
fi

# standalone re-draws, 0.11.9's c4 (stageC3.sh:121-126), one step per row.
# (MX_SETTLE_MAX reaches c3_redraw_cell.sh as it reached run.sh, which never
# read it: its settle bar is a fixed 30 GB.)
if has c4r7; then
  say "ROW c4r7 standalone re-draws (row 7 x2) START"; t0=$SECONDS
  sleep 60
  for t in a b; do
    c3_models_gone c4-r7$t
    n0=$(nidx)
    MX_SETTLE_MAX=22 bash "$HERE/c3_redraw_cell.sh" gpt-oss-20b "$BENCH" 45 c4-r7$t --decode-tokens 128 2>&1 | tee -a "$D"
    rc=${PIPESTATUS[0]}; cell_done c4-r7$t "$rc" "$n0"; sleep 15
  done
  say "ROW c4r7 END elapsed=$((SECONDS-t0))s"
fi
if has c4r3; then
  say "ROW c4r3 standalone re-draws (row 3 x2) START"; t0=$SECONDS
  for t in a b; do
    c3_models_gone c4-r3$t
    n0=$(nidx)
    MX_SETTLE_MAX=22 bash "$HERE/c3_bench_cell.sh" gemma4-26b-a4b 60 c4-r3$t -- --decode-tokens 128 2>&1 | tee -a "$D"
    rc=${PIPESTATUS[0]}; cell_done c4-r3$t "$rc" "$n0"; sleep 15
  done
  say "ROW c4r3 END elapsed=$((SECONDS-t0))s"
fi
if has c4r17b; then
  say "ROW c4r17b standalone re-draw (row 17 1024^2) START"; t0=$SECONDS
  sleep 60; c3_models_gone c4-r17b; n0=$(nidx)
  env BENCH_IMAGE_SIZE=1024 METALJAX_COMPILE_BYTES_MB=16384 MX_SETTLE_MAX=22 \
    bash "$HERE/c3_redraw_cell.sh" sd35-large "$BENCH" 70 c4-r17b 2>&1 | tee -a "$D"
  rc=${PIPESTATUS[0]}; cell_done c4-r17b "$rc" "$n0"
  say "ROW c4r17b END elapsed=$((SECONDS-t0))s"
fi

c3_models_gone "the end of the stage"
say "STAGE C3 END [$STEPS] failed_cells=$FAILS index=$C3_DIR/cells.tsv"
[ "$FAILS" -eq 0 ] && exit 0
exit 1
