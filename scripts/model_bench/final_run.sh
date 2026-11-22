#!/usr/bin/env bash
# Release gate step 4 (scripts/release/model_gate.sh runs this): sequential
# re-measurement of every runnable metaljax/CPU cell at shipped defaults,
# with token-agreement data recorded for compare_tokens.py.  One process at
# a time; the machine lock is taken per cell.
#
# The measured plugin is whatever METALJAX_PLUGIN_PATH names (model_gate.sh
# requires a frozen bundle and exports it); the scripts are this tree's
# (a worktree dry run measures the worktree's run_bench.py, not main's).
# Each cell prints the METALJAX_/MJDBG_/MLX_/JAX_/XLA_/KERAS_/MAXTEXT_
# variables it runs with: the row's own settings are recorded with the row.
set -uo pipefail

L=~/.cache/metaljax-bench/logs
V=~/.cache/metaljax-bench/venvs
M=~/.cache/metaljax-bench/maxtext/venv012/bin/python
OUT=$L/final_run.jsonl
LOCK=/tmp/metaljax-bench.lock
cd "$(dirname "$0")/../.." || exit 2

# The machine-lock protocol: the trap that removes the lock is installed only
# once THIS process holds it, and it removes only a lock whose owner file is
# ours -- so being killed while waiting can never delete another job's lock.
HELD=0
grab() {
  until mkdir "$LOCK" 2>/dev/null; do sleep 20; done
  echo "$$ $0" > "$LOCK/owner"
  HELD=1
  trap drop EXIT
}
drop() {
  if [ "$HELD" = 1 ] && [ "$(cat "$LOCK/owner" 2>/dev/null)" = "$$ $0" ]; then
    rm -f "$LOCK/owner"
    rmdir "$LOCK" 2>/dev/null || true
  fi
  HELD=0
  trap - EXIT
}

cellenv() {  # print the row's environment (recorded with the row)
  env "$@" | grep -E '^(METALJAX|MJDBG|MLX|JAX|XLA|KERAS|KMP|MAXTEXT)_' | sort | tr '\n' ' '
}

run() {  # venv-python id backend
  # JAX_PLATFORMS is set per cell, explicitly (fix round 4): run_bench.py
  # only setdefaults it, so an inherited value used to decide where the CPU
  # reference legs ran (gatelib.sh now also refuses an inherited one)
  local plat=cpu
  [ "$3" = metaljax ] && plat=metal
  grab
  echo "=== $2 $3"
  echo "    env: $(cellenv JAX_PLATFORMS=$plat KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE)"
  env JAX_PLATFORMS=$plat KERAS_BACKEND=jax KMP_DUPLICATE_LIB_OK=TRUE "$1" \
    scripts/model_bench/run_bench.py "$2" "$3" --out "$OUT" || true
  drop
}

: > "$OUT"
run $V/gemma/bin/python gemma4-12b-bf16 metaljax
run $V/gemma/bin/python gemma4-12b-bf16 cpu
run $V/gemma/bin/python gemma4-31b-bf16 metaljax
run $V/bench/bin/python gemma4-e2b-bf16 metaljax
run $V/bench/bin/python gemma4-e2b-bf16 cpu
run $V/bench/bin/python qwen3-8b-bf16 metaljax
run $V/bench/bin/python qwen3-8b-bf16 cpu
run $V/bench/bin/python llama31-8b-bf16 metaljax
run $V/bench/bin/python llama31-8b-bf16 cpu
run $V/bench/bin/python gpt-oss-20b metaljax
run $V/bench/bin/python gemma4-26b-a4b metaljax
run $V/bench/bin/python gemma4-e2b-int4 metaljax
run $V/bench/bin/python qwen3-06b-keras metaljax
run $V/bench/bin/python qwen3-06b-keras cpu
run $V/bench/bin/python gemma4-e2b-int4 cpu
run $V/bench/bin/python siglip2-so400m metaljax
run $V/bench/bin/python siglip2-so400m cpu
run $V/bench/bin/python lora-gemma4-e2b cpu
# lora metal: attempt once; the guard may kill the load transient
run $V/bench/bin/python lora-gemma4-e2b metaljax

# maxtext rows (decode + int8 + train WITH timing)
for spec in "qwen3-06b-maxtext metal" "qwen3-06b-maxtext cpu" \
            "maxtext-qwix-int8 metal" "maxtext-qwix-int8 cpu"; do
  set -- $spec
  grab; echo "=== $1 $2"
  echo "    env: $(cellenv JAX_PLATFORMS=$2 MAXTEXT_PREFILL_LEN=64 KMP_DUPLICATE_LIB_OK=TRUE)"
  env JAX_PLATFORMS=$2 MAXTEXT_PREFILL_LEN=64 KMP_DUPLICATE_LIB_OK=TRUE \
    $M scripts/model_bench/adapter_maxtext.py $1 --decode-tokens 64 \
    >> "$OUT.maxtext" 2>>$L/final_maxtext.err || true
  drop
done
for plat in metal cpu; do
  grab; echo "=== maxtext-train-06b $plat"
  echo "    env: $(cellenv JAX_PLATFORMS=$plat MAXTEXT_TRAIN_STEPS=4 MAXTEXT_TRAIN_SEQ=256 KMP_DUPLICATE_LIB_OK=TRUE)"
  env JAX_PLATFORMS=$plat MAXTEXT_TRAIN_STEPS=4 MAXTEXT_TRAIN_SEQ=256 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    $M scripts/model_bench/adapter_maxtext.py maxtext-train-06b --train \
    >> "$OUT.maxtext" 2>>$L/final_maxtext.err || true
  drop
done

# NB the texmo topconfs sweep moved to the release-gate step 3
# (scripts/release/texmo_gate.sh) — it must NOT run here: writing
# notes/data/texmo-topconfs-final.jsonl in place would clobber the perf
# anchor that step 3 compares against.

echo FINAL_RUN_DONE
