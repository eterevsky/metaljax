#!/usr/bin/env bash
# One maxtext-route model cell, one plugin (stage_c3.sh row10m).  The 0.11.9
# gate's logs/head-final/mx.sh (same invocation shape as dense-band-combined/
# cb_mx.sh): settle to claimed < MX_SETTLE_MAX GB (default 15; stage_c3.sh
# passes 22, as 0.11.9 did) and swap < 2 GB, polled every 30 s for up to
# 900 s, then 10 s; JAX_PLATFORMS=metal, METALJAX_DEBUG=1; mem_guard at the
# cell's budget.  Changed: the interpreter is maxtext/venv0121 (jax 0.12.1;
# the 0.12.0 gate ran maxtext/venv012, jax 0.12.0.1; 0.11.9 ran maxtext/venv,
# jax 0.11.0), the log directory is $C3_DIR, the
# tree is this script's own, the lock switch is METALJAX_GATE_LOCK
# (c3_lock.sh; was MX_HOLDS_LOCK), the cell is indexed in $C3_DIR/cells.tsv.
#
#   c3_maxtext_cell.sh <spec> <budget_gb> <tag> [env=val ...] -- [adapter args...]
set -uo pipefail
SPEC=$1; BUDGET=$2; TAG=$3; shift 3
envs=(); args=()
while [ $# -gt 0 ]; do
  case "$1" in --) shift; args=("$@"); break;; *) envs+=("$1"); shift;; esac
done
. "$(dirname "$0")/c3_lock.sh"
L=${C3_DIR:?set by stage_c3.sh: <gate dir>/c3}
W=$C3_ROOT
MAXT=$HOME/.cache/metaljax-bench/maxtext/venv0121/bin/python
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
env JAX_PLATFORMS=metal KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE \
    METALJAX_DEBUG=1 ${envs[@]+"${envs[@]}"} \
  bash scripts/model_bench/mem_guard.sh "$BUDGET" "$OUT-flight.log" \
    "$MAXT" scripts/model_bench/adapter_maxtext.py "$SPEC" \
    ${args[@]+"${args[@]}"} > "$OUT.log" 2>&1
rc=$?
c3_index "$TAG" "$SPEC" "$rc" "$OUT.log" "$OUT-flight.log"   # its RESULT line
echo "exit=$rc"
grep -m1 '^RESULT' "$OUT.log" || tail -4 "$OUT.log"
grep -m2 'mla: matched\|mla: declined' "$OUT.log" || true
awk 'NR>1 && $2+0>m {m=$2+0} END{printf "peak footprint: %.2f GB\n", m}' "$OUT-flight.log" 2>/dev/null
echo "log: $OUT.log"
exit $rc
