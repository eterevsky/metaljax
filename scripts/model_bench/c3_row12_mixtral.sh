#!/usr/bin/env bash
# Row 12 (Mixtral 8x7B bf16, keras) -- the release-gate cell (stage_c3.sh
# row12).  The 0.11.9 gate's logs/gate-0.11.9/models/row12_gate.sh, itself a
# verbatim copy of logs/row12/row12_run.sh arm=fixed: the envelope Oleg
# APPROVED, METALJAX_MEM_SYS_MB=METALJAX_MEM_BUDGET_MB=112640 (110 GiB),
# mem_guard 114 GB, GUARD_SYS_GB 116, GUARD_RSS_GB 118, the 0.30 GB/s stream
# throttle.  Changed: the plugin is METALJAX_PLUGIN_PATH (0.11.9 hard-coded
# its binary), OUT lands in $C3_DIR, the tree is this script's own, the cell
# is indexed in $C3_DIR/cells.tsv, and the script takes the machine lock
# when run on its own (0.11.9's took none; under stage_c3.sh
# METALJAX_GATE_LOCK=0 and it takes none).
#
# 0.11.9: refused cleanly in sequence (RESOURCE_EXHAUSTED: a browser held
# ~7 GB of the machine), 70.5 ms/token standalone on the quiet machine.
set -uo pipefail
. "$(dirname "$0")/c3_lock.sh"

L=${C3_DIR:?set by stage_c3.sh: <gate dir>/c3}
REPO=$C3_ROOT
PY=$HOME/.cache/metaljax-bench/venvs/bench/bin/python
FROZEN=${METALJAX_PLUGIN_PATH:?pin the frozen binary}
SPEC=mixtral-8x7b
STAMP=$(date +%m%d-%H%M%S)
OUT=$L/$SPEC-row12-$STAMP
mkdir -p "$L"

BUDGET=114; export GUARD_SYS_GB=116 GUARD_RSS_GB=118
export METALJAX_MEM_SYS_MB=112640 METALJAX_MEM_BUDGET_MB=112640

say() { echo "[$(date '+%F %T')] $*"; }
c3_lock

# ---------------------------------------------------------- settle precheck
settled=0
while :; do
  claimed=$(vm_stat | awk '/page size of/{ps=$8} /Pages wired down/{w=$4+0}
      /Anonymous pages/{a=$3+0} /Pages occupied by compressor/{c=$5+0}
      END{printf "%d", (w+a+c)*ps/1073741824}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); printf "%d", $6/1024}')
  fileb=$(vm_stat | awk '/page size of/{ps=$8} /File-backed pages/{f=$3+0}
      END{printf "%d", f*ps/1073741824}')
  [ "$claimed" -lt 30 ] && [ "$swap" -lt 2 ] && break
  if [ "$settled" -ge 900 ]; then
    say "SYSTEM NOT RECOVERED after ${settled}s (claimed=${claimed}G swap=${swap}G) -- refusing $SPEC"
    c3_index row12 "$SPEC" 78 "(refused: machine not recovered)" ""
    exit 78
  fi
  say "settling: claimed=${claimed}G swap=${swap}G file=${fileb}G"
  sleep 30; settled=$((settled+30))
done
sleep 20
say "precheck: claimed=${claimed}G swap=${swap}G file=${fileb}G settled=${settled}s"
say "arm=fixed-gate budget=${BUDGET} sys=${GUARD_SYS_GB} rss=${GUARD_RSS_GB} out=$OUT"
say "plugin=$FROZEN identity=${METALJAX_GATE_IDENTITY:-(none)}"
shasum -a 256 "$FROZEN"

# --------------------------------------------------------------- the run
cd "$REPO" || exit 1
env METALJAX_PLUGIN_PATH="$FROZEN" \
    JAX_PLATFORMS=metal \
    KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE \
    METALJAX_DEBUG=1 METALJAX_MEMDBG=1 \
    BENCH_STREAM_THROTTLE_GBPS=0.30 MJ_INGEST_THROTTLE_GBPS=0.30 \
    BENCH_STREAM_MARK=10 \
    bash scripts/model_bench/mem_guard.sh "$BUDGET" "$OUT-flight.log" \
    "$PY" scripts/model_bench/run_bench.py "$SPEC" metaljax \
    --out "$OUT.jsonl" > "$OUT.log" 2>&1
RC=$?
c3_index row12 "$SPEC" "$RC" "$OUT.jsonl" "$OUT-flight.log"
say "child rc=$RC"

# ------------------------------------------------------------- extraction
awk 'NR>1 && $2+0>m {m=$2+0} END{printf "peak footprint: %.1f GB\n", m}' "$OUT-flight.log"
awk 'NR>1 && $3+0>m {m=$3+0} END{printf "peak rss: %.2f GB\n", m}' "$OUT-flight.log"
grep -E "^# (GUARD FIRED|child exit)" "$OUT-flight.log"
echo "--- RESULT lines:"; grep -aE "^RESULT[ :]" "$OUT.log" || echo "(none)"
echo "--- refusals: $(grep -c 'metaljax out of memory' "$OUT.log" 2>/dev/null)"
echo "OUT=$OUT"
exit $RC
