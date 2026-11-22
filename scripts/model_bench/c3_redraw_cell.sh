#!/usr/bin/env bash
# One guarded standalone re-draw of a battery row, one process (stage_c3.sh
# c4r7, c4r17b).  The 0.11.9 gate's logs/head-final/run.sh (the 0.11.7
# combined-validation battery's ov_run.sh, a copy of dense-band-diag/
# dd_run.sh): settle to claimed < 30 GB and swap < 2 GB, polled every 30 s
# for up to 900 s, then 20 s; METALJAX_DEBUG=1 (MJ_DEBUG, which stage_c3.sh
# refuses to inherit); mem_guard at the cell's budget; durable logs; never
# chains.  Changed: the log directory is $C3_DIR, the tree is this script's
# own, the lock switch is METALJAX_GATE_LOCK (c3_lock.sh; was OV_HOLDS_LOCK),
# the cell is indexed in $C3_DIR/cells.tsv.
#
#   c3_redraw_cell.sh <spec> <python> <budget_gb> <tag> [run_bench args...]
#
# Env inherited: METALJAX_PLUGIN_PATH (REQUIRED), METALJAX_GATE_IDENTITY,
# GUARD_RSS_GB, GUARD_SYS_GB, BENCH_IMAGE_SIZE, METALJAX_COMPILE_BYTES_MB.
set -uo pipefail
SPEC=$1; PY=$2; BUDGET=$3; TAG=$4; shift 4
. "$(dirname "$0")/c3_lock.sh"
L=${C3_DIR:?set by stage_c3.sh: <gate dir>/c3}
cd "$C3_ROOT" || exit 2
: "${METALJAX_PLUGIN_PATH:?pin the frozen binary}"
c3_lock

settled=0
while :; do
  claimed=$(vm_stat | awk '/page size of/{ps=$8} /Pages wired down/{w=$4+0}
    /Anonymous pages/{a=$3+0} /Pages occupied by compressor/{c=$5+0}
    END{printf "%d", (w+a+c)*ps/1073741824}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); printf "%d", $6/1024}')
  if [ "$claimed" -lt 30 ] && [ "$swap" -lt 2 ]; then break; fi
  if [ $settled -ge 900 ]; then
    echo "SYSTEM NOT RECOVERED after ${settled}s (claimed=${claimed}G swap=${swap}G) -- refusing $SPEC"
    c3_index "$TAG" "$SPEC" 78 "(refused: machine not recovered)" ""
    exit 78
  fi
  [ $settled -eq 0 ] && echo "settle: claimed=${claimed}G swap=${swap}G, waiting ..."
  sleep 30; settled=$((settled+30))
done
sleep 20
echo "precheck: claimed=${claimed}G swap=${swap}G settled=${settled}s"
mkdir -p "$L"
STAMP=$(date +%m%d-%H%M%S)
OUT=$L/$SPEC-$TAG-$STAMP
echo "=== $SPEC [$TAG] budget=${BUDGET}G plugin=$(basename "$METALJAX_PLUGIN_PATH") $(date +%H:%M:%S)"
env KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE METALJAX_DEBUG=${MJ_DEBUG:-1} \
  bash scripts/model_bench/mem_guard.sh "$BUDGET" "$OUT-flight.log" \
  "$PY" scripts/model_bench/run_bench.py "$SPEC" metaljax "$@" \
  --out "$OUT.jsonl" > "$OUT.log" 2>&1
rc=$?
c3_index "$TAG" "$SPEC" "$rc" "$OUT.jsonl" "$OUT-flight.log"
echo "exit=$rc (137 = guard kill)  artifacts: $(basename "$OUT").{jsonl,log,flight.log}"
grep -oE '"(decode_ms_tok|prefill_ms|mem_gb|load_s|warmup_s|out_tokens|error)": ?("[^"]*"|[0-9.]+)' \
  "$OUT.jsonl" 2>/dev/null || tail -5 "$OUT.log"
awk 'NR>1 && $2+0>m {m=$2+0} END{printf "peak footprint: %.1f GB\n", m}' \
  "$OUT-flight.log" 2>/dev/null
awk 'NR>1 && $3+0>m {m=$3+0} END{printf "peak rss: %.2f GB\n", m}' \
  "$OUT-flight.log" 2>/dev/null
exit $rc
