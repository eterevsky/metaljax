#!/usr/bin/env bash
# One guarded big-memory model row, one process (stage_c3.sh rows 8, 9, 15t,
# 17a, 17b).  The 0.11.9 gate's logs/gate-0.11.9/models/gate_model.sh (a copy
# of the 0.11.5 gate's g5_model.sh) with its policy unchanged: lock unless
# the caller holds it, settle to a recovered machine (claimed < 30 GB and
# swap < 2 GB, polled every 30 s for up to 900 s, then 20 s), guard at the
# row's budget, durable logs, never chains, never removes a lock it does not
# own.  Changed: the log directory is $C3_DIR (stage_c3.sh: <gate dir>/c3),
# the tree is this script's own, the lock switch is METALJAX_GATE_LOCK
# (c3_lock.sh), the plugin must be named, and the cell is indexed in
# $C3_DIR/cells.tsv.
#
#   c3_row.sh <spec> <route:bench|maxtext> <python> <budget_gb> <tag> [args...]
#
# Env inherited (set per cell by stage_c3.sh): METALJAX_PLUGIN_PATH,
# METALJAX_GATE_IDENTITY, GUARD_RSS_GB, GUARD_SYS_GB, BENCH_IMAGE_SIZE,
# BENCH_STREAM_THROTTLE_GBPS, MJ_INGEST_THROTTLE_GBPS,
# METALJAX_COMPILE_BYTES_MB.
set -uo pipefail
SPEC=$1; ROUTE=$2; PY=$3; BUDGET=$4; TAG=$5; shift 5
. "$(dirname "$0")/c3_lock.sh"
L=${C3_DIR:?set by stage_c3.sh: <gate dir>/c3}
mkdir -p "$L"
cd "$C3_ROOT" || exit 2
: "${METALJAX_PLUGIN_PATH:?pin the frozen binary}"
c3_lock

settled=0
while :; do
  claimed=$(vm_stat | awk '/page size of/{ps=$8} /Pages wired down/{w=$4+0}
    /Anonymous pages/{a=$3+0} /Pages occupied by compressor/{c=$5+0}
    END{printf "%d", (w+a+c)*ps/1073741824}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); printf "%d", $6/1024}')
  [ "$claimed" -lt 30 ] && [ "$swap" -lt 2 ] && break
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

STAMP=$(date +%m%d-%H%M%S)
OUT=$L/$SPEC-$TAG-$STAMP
echo "=== $SPEC [$TAG] route=$ROUTE budget=${BUDGET}G rss=${GUARD_RSS_GB:-110} \
plugin=$METALJAX_PLUGIN_PATH identity=${METALJAX_GATE_IDENTITY:0:16} $(date +%H:%M:%S)"
if [ "$ROUTE" = maxtext ]; then
  env JAX_PLATFORMS=metal KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE METALJAX_DEBUG=${MJ_DEBUG:-1} \
    bash scripts/model_bench/mem_guard.sh "$BUDGET" "$OUT-flight.log" \
    "$PY" scripts/model_bench/adapter_maxtext.py "$SPEC" "$@" \
    > "$OUT.log" 2>&1
  rc=$?
  c3_index "$TAG" "$SPEC" "$rc" "$OUT.log" "$OUT-flight.log"   # its RESULT line
else
  env KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE METALJAX_DEBUG=${MJ_DEBUG:-1} \
    bash scripts/model_bench/mem_guard.sh "$BUDGET" "$OUT-flight.log" \
    "$PY" scripts/model_bench/run_bench.py "$SPEC" metaljax "$@" \
    --out "$OUT.jsonl" > "$OUT.log" 2>&1
  rc=$?
  c3_index "$TAG" "$SPEC" "$rc" "$OUT.jsonl" "$OUT-flight.log"
fi
echo "exit=$rc (137 = guard kill)  artifacts: $(basename "$OUT").*"
if [ "$ROUTE" = maxtext ]; then
  grep -m1 '^RESULT' "$OUT.log" || tail -5 "$OUT.log"
else
  grep -oE '"(decode_ms_tok|prefill_ms|mem_gb|step_ms|step_ms_b32|ms_per_diffusion_step|ms_per_step|load_s|out_tokens|image_size|final_loss|error)": ?("[^"]*"|[0-9.]+)' \
    "$OUT.jsonl" 2>/dev/null || tail -5 "$OUT.log"
fi
awk 'NR>1 && $2+0>m {m=$2+0} END{printf "peak footprint: %.1f GB\n", m}' "$OUT-flight.log" 2>/dev/null
awk 'NR>1 && $3+0>m {m=$3+0} END{printf "peak rss: %.2f GB\n", m}' "$OUT-flight.log" 2>/dev/null
echo "msl narration lines: $(grep -c 'msl_scan' "$OUT.log" 2>/dev/null)"
echo "--- sdpa/qmm/moe emits ---"
grep -hoE "(sdpa|qmm|moe)[a-z_]*: [0-9]+ [a-z ]+" "$OUT.log" 2>/dev/null | sort | uniq -c | head -6
exit $rc
