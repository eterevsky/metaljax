#!/usr/bin/env bash
# One bench-route model cell (keras-hub / bench harness), one plugin
# (stage_c3.sh row21, c4r3).  The 0.11.9 gate's logs/head-final/bn.sh (shape
# copied from dense-band-combined/cb_run.sh): settle to claimed <
# MX_SETTLE_MAX GB (default 15; stage_c3.sh passes 22, as 0.11.9 did) and
# swap < 2 GB, polled every 30 s for up to 900 s, then 10 s; METALJAX_DEBUG=1
# (MJ_DEBUG, which stage_c3.sh refuses to inherit); mem_guard at the cell's
# budget.  Changed: the log directory is $C3_DIR, the tree is this script's
# own, the lock switch is METALJAX_GATE_LOCK (c3_lock.sh; was MX_HOLDS_LOCK),
# the cell is indexed in $C3_DIR/cells.tsv.
#
#   c3_bench_cell.sh <spec> <budget_gb> <tag> [env=val ...] -- [args...]
set -uo pipefail
SPEC=$1; BUDGET=$2; TAG=$3; shift 3
envs=(); args=()
while [ $# -gt 0 ]; do
  case "$1" in --) shift; args=("$@"); break;; *) envs+=("$1"); shift;; esac
done
. "$(dirname "$0")/c3_lock.sh"
L=${C3_DIR:?set by stage_c3.sh: <gate dir>/c3}
W=$C3_ROOT
BENCH=$HOME/.cache/metaljax-bench/venvs/bench/bin/python
mkdir -p "$L"
cd "$W" || exit 2
: "${METALJAX_PLUGIN_PATH:?pin the frozen binary}"
c3_lock

settled=0
while :; do
  claimed=$(vm_stat | awk '/page size of/{ps=$8} /Pages wired down/{w=$4+0}
    /Anonymous pages/{a=$3+0} /Pages occupied by compressor/{c=$5+0}
    END{printf "%d", (w+a+c)*ps/1073741824}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); printf "%d", $6/1024}')
  if [ "$claimed" -lt "${MX_SETTLE_MAX:-15}" ] && [ "$swap" -lt 2 ]; then break; fi
  if [ $settled -ge 900 ]; then
    echo "SYSTEM NOT RECOVERED after ${settled}s (claimed=${claimed}G swap=${swap}G) -- refusing $SPEC"
    c3_index "$TAG" "$SPEC" 78 "(refused: machine not recovered)" ""
    exit 78
  fi
  [ $settled -eq 0 ] && echo "settle: claimed=${claimed}G swap=${swap}G, waiting ..."
  sleep 30; settled=$((settled+30))
done
sleep 10
STAMP=$(date +%m%d-%H%M%S)
OUT=$L/$SPEC-$TAG-$STAMP
echo "=== $SPEC [$TAG] budget=${BUDGET}G claimed=${claimed}G swap=${swap}G plugin=$(basename "$METALJAX_PLUGIN_PATH") $(date +%H:%M:%S)"
env KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE \
    METALJAX_DEBUG=${MJ_DEBUG:-1} ${envs[@]+"${envs[@]}"} \
  bash scripts/model_bench/mem_guard.sh "$BUDGET" "$OUT-flight.log" \
    "$BENCH" scripts/model_bench/run_bench.py "$SPEC" metaljax \
    ${args[@]+"${args[@]}"} --out "$OUT.jsonl" > "$OUT.log" 2>&1
rc=$?
c3_index "$TAG" "$SPEC" "$rc" "$OUT.jsonl" "$OUT-flight.log"
echo "exit=$rc"
grep -oE '"(decode_ms_tok|prefill_ms|load_s|out_tokens|error)": ?("[^"]*"|[0-9.]+)' \
  "$OUT.jsonl" 2>/dev/null | tr '\n' ' '; echo
awk 'NR>1 && $2+0>m {m=$2+0} END{printf "peak footprint: %.2f GB\n", m}' "$OUT-flight.log" 2>/dev/null
echo "log: $OUT.log"
exit $rc
