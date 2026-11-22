#!/usr/bin/env bash
# Shared helpers for the release-gate wrappers (scripts/release/*.sh).
# Sourced, never executed.  Every wrapper is safely re-runnable: output
# lands in a dated directory and per-step files are overwritten in place.
set -uo pipefail

# The tree being gated is the one these scripts live in (main's checkout for
# a release gate; a worktree for a dry run of the tooling itself).
MJ_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# The primary checkout holds the venv and the read-only jax-v*/ trees; a git
# worktree has neither.
MJ_MAIN=$(dirname "$(git -C "$MJ_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$MJ_ROOT/.git")")
# The step interpreter: the tree's venv (a worktree: the primary checkout's).
# An INHERITED MJ_PY (a stale export, another venv) is refused outside
# --smoke by gate_require_plugin (fix round 5); every interpreter's jax /
# jaxlib must be the pin's in any case, and plugin.txt records each one.
MJ_PY_INHERITED=${MJ_PY:-}
if [ -z "${MJ_PY:-}" ]; then
  if [ -x "$MJ_ROOT/.venv/bin/python" ]; then MJ_PY=$MJ_ROOT/.venv/bin/python
  else MJ_PY=$MJ_MAIN/.venv/bin/python; fi
fi
MJ_LOCK=/tmp/metaljax-bench.lock
# Fix round 5: never inherited -- gate_unlock removes the lock only when THIS
# process took it (MJ_LOCK_HELD=1 and the owner file is still ours).
MJ_LOCK_HELD=0
MJ_LOCK_TOKEN=""

# Dated gate directory.  Override the whole path with RELEASE_GATE_DIR, or
# just the date component with GATE_DATE (e.g. GATE_DATE=2026-08-04-rerun).
GATE_DATE=${GATE_DATE:-$(date +%F)}
GATE_DIR=${RELEASE_GATE_DIR:-$HOME/.cache/metaljax-bench/logs/release-gate/$GATE_DATE}

gate_init() {
  mkdir -p "$GATE_DIR" || exit 2
}

gate_ts() { date "+%Y-%m-%d %H:%M:%S"; }

gate_say() { echo "[$(gate_ts)] $*"; }

# ---- the measured binary (release rule 1) --------------------------------
# Every number in a release table comes from THE release binary, so every
# gate step measures an explicitly named, frozen binary -- the plugin AND the
# MLX runtime + mlx.metallib it loads (the plugin links
# @rpath/libmlx_metaljax.dylib; a single frozen dylib resolves it through the
# absolute rpath into the dev tree's src/metaljax/lib/mlx/lib, whose bytes a
# re-vendor changes under an unchanged plugin sha256) -- AND the metaljax
# Python side (the loader jax_plugins/metal/__init__.py and every other .py
# of the jax_plugins.metal / metaljax packages) as the step's interpreter(s)
# resolve it:
#   * METALJAX_PLUGIN_PATH must be set by the caller -- there is no default
#     and no hint.  (Until 0.12.0 this file fell back to logs/mlx-vendoring/
#     frozen-path.txt and, failing that, to whatever the loader resolved --
#     src/metaljax/lib or plugin-native/bazel-bin, i.e. possibly a stale dev
#     build; round 2 still printed frozen-path.txt as a hint, which named a
#     0.11.9 single-file plugin the gate itself refuses.  All gone: a gate
#     that does not name its binary does not run.)
#   * it must be the plugin of a frozen BUNDLE, made by
#       .venv/bin/python scripts/release/plugin_identity.py freeze \
#           plugin-native/bazel-bin/metal/libmetal_pjrt_native.dylib --tag <tag>
#     -> ~/.cache/metaljax-bench/frozen-<tag>-<sha8>/libmetal_pjrt_native.dylib
#     with mlx/lib/{libmlx_metaljax,libjaccl_metaljax}.dylib + mlx.metallib
#     beside it; every library it loads (resolved in dyld's rpath order) and
#     the metallib must lie inside the bundle (plugin_identity.py check), and
#     the bundle must not sit in a build output (bazel-bin, src/);
#   * the environment: every variable of plugin_identity.py's ENV_RECORDED
#     families (METALJAX_ MJDBG_ MLX_ JAX_ XLA_ DYLD_ TEXMO_ MODEL_ BENCH_
#     KERAS_ MAXTEXT_ CHECK_TOL, and since fix round 5 MTL_ METAL_ VECLIB_
#     PYTEST_ PJRT_ PYTHON) is recorded (plugin.txt; run.json "env"), and an
#     INHERITED one of the refused families not on MJ_ENV_ALLOW below
#     refuses the gate (exit 2):
#       - always: METALJAX_* / MJDBG_* / MLX_* (the plugin reads ~40 such
#         knobs; the loader maps METALJAX_MATMUL_PRECISION onto
#         MLX_ENABLE_TF32 / MLX_METAL_GPU_ARCH), every DYLD_*, every JAX_* /
#         XLA_* (fix round 5: JAX_DISABLE_JIT would run the suite without the
#         fused paths) -- they change what is measured;
#       - the jax step: PYTEST_ADDOPTS / PYTEST_PLUGINS;
#       - outside --smoke (MJ_GATE_SMOKE=1, set by the step scripts
#         themselves): TEXMO_* / MODEL_* / BENCH_* / JAX_SUITE_* / KERAS_* /
#         MAXTEXT_* / CHECK_TOL / JAX_SMOKE_FILTER -- they change what a
#         measurement is judged against (whitelist, baseline, anchors, suite
#         CSV, tolerances, verdict switches) or which workload runs; a
#         release gate takes all of that from the tracked files and the
#         scripts' defaults;
#   * (fix round 5) every step interpreter -- MJ_PY, plus the model step's
#     venvs -- must have the pin's jax AND jaxlib (plugin.txt records each
#     with its versions), and an inherited MJ_PY is refused outside --smoke;
#   * (fix round 5) one gate directory = one identity: a step refuses a
#     $GATE_DIR whose plugin.txt holds another identity's records;
#   * the identity -- sha256 over the plugin's, every resolved library's, the
#     metallib's and the Python files' digests -- is recorded in
#     $GATE_DIR/plugin.txt by every step and re-checked when the step ends (a
#     binary or loader replaced mid-run is an error); run_jax_tests.py also
#     records it (dlopen-probed) in run.json; summary.py refuses a gate whose
#     steps measured different identities, and build_native_wheel.sh refuses
#     a wheel whose bytes are not this identity's.
# METALJAX_PLUGIN_SHA256 / METALJAX_GATE_IDENTITY (optional) additionally pin
# the expected plugin digest / identity.
# Returns non-zero (and says why) on any violation; callers exit 2.

# The environment allowlist: the ONLY variables of the refused families a
# gate step may inherit, each with its reason.  Single source: parsed by
# scripts/release/plugin_identity.py (env_allowlist).  The rows of the gates
# set no such variable on purpose except per cell -- read 2026-11-21:
# texmo_gate.sh, plugin-native/texmo_gate.py, scripts/bench_texmo_pjrt.py,
# model_gate.sh, scripts/model_bench/final_run.sh, run_bench.py and the
# adapters set only JAX_PLATFORMS (final_run.sh per cell since fix round 4;
# texmo_gate.py / bench_texmo_pjrt.py inside their own processes),
# KERAS_BACKEND, KMP_DUPLICATE_LIB_OK, MAXTEXT_* (per cell, printed into the
# model log); METALJAX_BENCH_* / METALJAX_DEBUG are read by the harnesses
# only when set, so inheriting one is refused like any other knob.  (The
# loader's own MLX_ENABLE_TF32 / MLX_METAL_GPU_ARCH are set inside the
# measured process, after this check.)
# Format: NAME, a space, the reason (no single quotes); "NAME=" allows only
# an EMPTY value.
MJ_ENV_ALLOW='
METALJAX_PLUGIN_PATH    names the frozen bundle under test; required, checked by gate_require_plugin
METALJAX_PLUGIN_SHA256  pins the expected plugin digest; exported by gate_require_plugin to later steps
METALJAX_GATE_IDENTITY  pins the expected identity; exported by gate_require_plugin to later steps
METALJAX_GATE_LOCK      gatelib switch for the machine lock when the caller already holds it; never read by the plugin or the loader
JAX_TRACEBACK_FILTERING changes only how jax prints a traceback, never what is traced, compiled or run
TEXMO_PREV_RELEASE=     empty value only: turns the texmo last-release comparison OFF, loudly (WARN in the log, the report and the record); any other value is refused
'

# Smoke mode relaxes only the gate-reference families (see above).  Each step
# script sets MJ_GATE_SMOKE itself after parsing --smoke; an inherited value
# is overwritten here, so a release gate is strict by default.
MJ_GATE_SMOKE=0

gate_require_plugin() {  # step-name [extra interpreter]...
  local step=${1:-?} p=${METALJAX_PLUGIN_PATH:-} real line sha ident
  shift || true
  local interp=(--interpreter "$MJ_PY") x
  for x in "$@"; do interp+=(--interpreter "$x"); done
  if [ -n "$MJ_PY_INHERITED" ] && [ "${MJ_GATE_SMOKE:-0}" != "1" ]; then
    gate_say "ERROR: inherited MJ_PY=$MJ_PY_INHERITED -- a gate step's interpreter is" \
             "the tree's own venv ($MJ_ROOT/.venv or $MJ_MAIN/.venv); unset MJ_PY" \
             "(only a --smoke run may name another one)"
    return 2
  fi
  if [ -z "$p" ]; then
    gate_say "ERROR: METALJAX_PLUGIN_PATH is not set -- a gate must name the frozen" \
             "release bundle's plugin (release rule 1): freeze one with" \
             "$MJ_PY $MJ_ROOT/scripts/release/plugin_identity.py freeze <built dylib> --tag <tag>"
    return 2
  fi
  if [ ! -f "$p" ]; then
    gate_say "ERROR: METALJAX_PLUGIN_PATH=$p does not exist (the loader would silently" \
             "not register metal)"
    return 2
  fi
  real=$("$MJ_PY" -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$p")
  # (~/.cache/metaljax-bench may itself resolve into the checkout -- it is a
  # symlink to metaljax/cache/bench on this machine -- so the test names the
  # build outputs, not the checkout as a whole.)
  case "$real" in
    "$MJ_ROOT"/plugin-native/*|"$MJ_MAIN"/plugin-native/*|"$MJ_ROOT"/src/*|"$MJ_MAIN"/src/*|*/bazel-out/*|*/bazel-bin/*|*/_bazel_*)
      gate_say "ERROR: $p -> $real is a build output (bazel-bin / src/metaljax/lib);" \
               "a gate measures a frozen bundle outside them"; return 2 ;;
  esac
  # --probe: every step interpreter dlopens the plugin, and what dyld really
  # loads must be the statically resolved bundle (fix round 4: a
  # DYLD_VERSIONED_LIBRARY_PATH swap passed the static check)
  local smk=()
  [ "${MJ_GATE_SMOKE:-0}" = "1" ] && smk=(--smoke)
  # the jax step also refuses PYTEST_ADDOPTS / PYTEST_PLUGINS (fix round 5)
  [ "$step" = jax_suite ] && smk+=(--pytest)
  MJ_STEP_SMOKE=(${smk[@]+"${smk[@]}"})
  if ! line=$("$MJ_PY" "$MJ_ROOT/scripts/release/plugin_identity.py" check "$real" --tsv --probe ${smk[@]+"${smk[@]}"} "${interp[@]}" 2>"$GATE_DIR/.plugin_identity.err"); then
    gate_say "ERROR: $real / the environment is not a valid gate binary (release rule 1):"
    sed 's/^/    /' "$GATE_DIR/.plugin_identity.err"
    gate_say "(a frozen bundle: $MJ_PY $MJ_ROOT/scripts/release/plugin_identity.py freeze <built dylib> --tag <tag>;" \
             "allowed inherited variables: MJ_ENV_ALLOW in scripts/release/gatelib.sh)"
    return 2
  fi
  sha=$(printf '%s' "$line" | cut -f2)
  ident=$(printf '%s' "$line" | cut -f3)
  if [ -n "${METALJAX_PLUGIN_SHA256:-}" ] && [ "$sha" != "$METALJAX_PLUGIN_SHA256" ]; then
    gate_say "ERROR: $real sha256 $sha != METALJAX_PLUGIN_SHA256 $METALJAX_PLUGIN_SHA256"
    return 2
  fi
  if [ -n "${METALJAX_GATE_IDENTITY:-}" ] && [ "$ident" != "$METALJAX_GATE_IDENTITY" ]; then
    gate_say "ERROR: $real identity $ident != METALJAX_GATE_IDENTITY $METALJAX_GATE_IDENTITY" \
             "(a different binary, MLX runtime or metaljax Python loader than the gate's)"
    return 2
  fi
  # ONE gate directory = ONE identity (fix round 5): a rerun into a directory
  # holding another binary's records (a same-day re-freeze, a reused
  # RELEASE_GATE_DIR) is refused -- its summary could only read INCOMPLETE,
  # and deleting the old records would destroy evidence.
  if [ -f "$GATE_DIR/plugin.txt" ]; then
    local other
    other=$(awk -F'\t' -v id="$ident" '$1 !~ /-end$/ && $5 != id {print $5; exit}' "$GATE_DIR/plugin.txt")
    if [ -n "$other" ]; then
      gate_say "ERROR: $GATE_DIR already holds records of identity ${other:0:16};" \
               "this binary is ${ident:0:16}. One gate directory measures one identity:" \
               "use a new one (GATE_DATE=<date>-<tag> or RELEASE_GATE_DIR=...)"
      return 2
    fi
  fi
  export METALJAX_PLUGIN_PATH=$real
  export METALJAX_PLUGIN_SHA256=$sha
  export METALJAX_GATE_IDENTITY=$ident
  MJ_STEP_INTERP=("${interp[@]}")
  # the identity's hash of the loader (jax_plugins/metal/__init__.py): what
  # every measured process's own loader stamp must equal (fix round 5)
  MJ_LOADER_SHA256=$(printf '%s' "$line" | cut -f10)
  # plugin.txt: step, time, plugin path, plugin sha256, identity, libmlx path,
  # libmlx sha256, metallib sha256, Python digest, loader path, env (JSON),
  # loader sha256, interpreters {path: {jax, jaxlib}} (JSON)
  printf '%s\t%s\t%s\n' "$step" "$(gate_ts)" "$line" >> "$GATE_DIR/plugin.txt"
  gate_say "plugin: $real sha256 ${sha:0:16}, identity ${ident:0:16}" \
           "(MLX $(printf '%s' "$line" | cut -f5 | cut -c1-16), metallib $(printf '%s' "$line" | cut -f6 | cut -c1-16)," \
           "Python $(printf '%s' "$line" | cut -f7 | cut -c1-16) loader $(printf '%s' "$line" | cut -f8))"
  gate_say "interpreters: $(printf '%s' "$line" | cut -f11)"
  return 0
}

# Re-check at the end of a step: the bytes measured are the bytes named --
# the plugin, its MLX runtime, the metallib and the Python side, resolved by
# the same interpreter(s) as at the start.
gate_recheck_plugin() {  # step-name
  local step=${1:-?} line ident
  local rc
  line=$("$MJ_PY" "$MJ_ROOT/scripts/release/plugin_identity.py" check "$METALJAX_PLUGIN_PATH" --tsv --probe ${MJ_STEP_SMOKE[@]+"${MJ_STEP_SMOKE[@]}"} ${MJ_STEP_INTERP[@]+"${MJ_STEP_INTERP[@]}"} 2>"$GATE_DIR/.plugin_identity-end.err")
  rc=$?
  ident=$(printf '%s' "$line" | cut -f3)
  if [ $rc -ne 0 ] || [ -z "$ident" ] || [ "$ident" != "${METALJAX_GATE_IDENTITY:-}" ]; then
    gate_say "ERROR: the measured binary, loader or environment changed during step $step" \
             "(identity ${METALJAX_GATE_IDENTITY:-?} -> ${ident:-unresolvable}, check rc=$rc)"
    sed 's/^/    /' "$GATE_DIR/.plugin_identity-end.err"
    printf '%s-end\t%s\t%s\n' "$step" "$(gate_ts)" "${line:-$METALJAX_PLUGIN_PATH	missing	missing}" >> "$GATE_DIR/plugin.txt"
    return 2
  fi
  return 0
}

# ---- machine lock -------------------------------------------------------
# The convention for GPU-exclusive work on this machine (same protocol as
# scripts/model_bench/final_run.sh).  NOT used by model_gate.sh: final_run.sh
# takes the lock per cell itself.  Set METALJAX_GATE_LOCK=0 to skip (when the
# caller already holds it); final_run.sh honours the same switch, so one
# outer hold can cover every step of run_gates.sh.  The switch takes 0 or 1
# (unset = 1) and nothing else, and 0 only while a lock with an owner file
# exists whose owner is a CALLER of this step -- the owner file's first field
# (the holder's pid) is this process or one of its ancestors, as
# scripts/model_bench/c3_lock.sh's c3_switch_check: a typo, or a 0 typed
# outside a lock-holding script, would run the step with no lock, or beside
# another job that holds it.  A refusal exits the step (2).
gate_lock() {
  case "${METALJAX_GATE_LOCK:-1}" in
    1) ;;
    0) local owner op p mine
       if [ -d "$MJ_LOCK" ] && [ -s "$MJ_LOCK/owner" ]; then
         owner=$(head -1 "$MJ_LOCK/owner" 2>/dev/null); op=${owner%% *}; p=$$; mine=0
         while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do   # (pid 1 is never a caller)
           [ "$p" = "$op" ] && { mine=1; break; }
           p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
         done
         if [ "$mine" = 1 ]; then
           gate_say "lock: held by the caller ($owner)"
           return 0
         fi
         gate_say "ERROR: METALJAX_GATE_LOCK=0 but $MJ_LOCK is held by '$owner'," \
                  "not by a caller of this step (0 = a caller holds the machine lock;" \
                  "unset it to take the lock here)"
         exit 2
       fi
       gate_say "ERROR: METALJAX_GATE_LOCK=0 but nobody holds $MJ_LOCK" \
                "(0 = the caller holds the machine lock; unset it to take the lock here)"
       exit 2 ;;
    *) gate_say "ERROR: METALJAX_GATE_LOCK=$METALJAX_GATE_LOCK" \
                "(0 = the caller holds the machine lock, 1 or unset = take it here)"
       exit 2 ;;
  esac
  local waited=0
  until mkdir "$MJ_LOCK" 2>/dev/null; do
    if [ $waited -eq 0 ]; then gate_say "lock: waiting for $MJ_LOCK ..."; fi
    # 2 s, the machine's own convention (fix round 5: at 20 s a step was
    # starved for an hour by jobs that re-take the lock back to back)
    sleep 2
    waited=$((waited + 2))
  done
  MJ_LOCK_TOKEN="$$ $0 $(date +%s)"
  echo "$MJ_LOCK_TOKEN" > "$MJ_LOCK/owner" 2>/dev/null
  MJ_LOCK_HELD=1
  gate_say "lock: acquired after ${waited}s"
}

# Removes the lock only when this process took it AND the owner file is
# still the one it wrote (fix round 5: an inherited MJ_LOCK_HELD, or a
# trap firing in a step killed while waiting, never removes another job's).
gate_unlock() {
  if [ "${MJ_LOCK_HELD:-0}" = "1" ] && [ -n "$MJ_LOCK_TOKEN" ] && \
     [ "$(cat "$MJ_LOCK/owner" 2>/dev/null)" = "$MJ_LOCK_TOKEN" ]; then
    rm -f "$MJ_LOCK/owner" 2>/dev/null
    rmdir "$MJ_LOCK" 2>/dev/null || true
  fi
  MJ_LOCK_HELD=0
  MJ_LOCK_TOKEN=""
}

# ---- misc ---------------------------------------------------------------
gate_now() { $MJ_PY -c 'import time; print(time.time())'; }

# elapsed seconds between two gate_now stamps
gate_elapsed() { $MJ_PY -c "import sys; print(f'{float(sys.argv[2]) - float(sys.argv[1]):.1f}')" "$1" "$2"; }
