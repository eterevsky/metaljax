#!/usr/bin/env bash
# The release-candidate gate in ONE machine-lock hold: the local suites, the
# release gate (run_gates.sh) and the big-memory model rows (stage_c3.sh),
# one after another on one frozen bundle, so no other job can run between
# them (RELEASING.md "The overnight run").
#
#   rc_gate_run.sh <plugin of the frozen bundle> <GATE_DATE> [phases] [C3 rows]
#
# phases: a comma list, default V,G,C3, always run in the order CAP, V, G, C3:
#   CAP  the real-cap buffer tests (RELEASING.md step 1, once per RC: pytest
#        tests/test_gc_hook.py and bazel test //metal:buffer_layout_test at
#        METALJAX_TEST_BUFFER_CAP=real, then `bazel shutdown`): ONLY when
#        named, and FIRST.  They leave ~1.7 GB of wired kernel memory behind
#        until a reboot (the big rows' envelopes assume it is not there), so
#        Oleg runs them before the gate, at the machine (2026-11-22: "Rather
#        run them first, while I'm next to the machine."):
#          1. freeze the release candidate;
#          2. `rc_gate_run.sh <plugin> <GATE_DATE> CAP` -- an invocation of
#             its own, logs in G/driver-cap/;
#          3. recommended: reboot.  It frees the 1.7 GB; it also wipes /tmp
#             (and with it the machine lock directory) and the scratchpads;
#             the frozen bundle, the gate directory G and the bazel output
#             bases survive;
#          4. `rc_gate_run.sh <plugin> <GATE_DATE> V,G,C3 [rows]`, unattended,
#             into the same G (logs in G/driver/; CAP named again for this
#             GATE_DATE is refused).
#        Without the reboot the same hold may be `CAP,V,G,C3` (CAP, the 60 s
#        pause, then the rest; logs in G/driver/); the gate report then says
#        the gate ran with the leftover.  `zprint iokit.OSSet` (the pool the
#        leftover draws on) is recorded at the start of every run and around
#        CAP (G/driver*/machine-state.txt).
#   V    pytest tests/, plugin-native/execute_test.py, ingest_test.py,
#        bazel test //... and then `bazel shutdown` (RELEASING.md step 1; an
#        idle bazel server holds 1-1.5 GB for 3 h, and row 12's in-sequence
#        margin at 0.11.9 was 0.4 GB)
#   G    scripts/release/run_gates.sh into ~/.cache/metaljax-bench/logs/
#        release-gate/<GATE_DATE> (= G below; steps 2-5)
#   C3   scripts/model_bench/stage_c3.sh into G/c3 (rows 8, 9, 10, 12, 15, 17,
#        21 and row 7's re-draws; [C3 rows] overrides its default list and is
#        checked before the hold), 60 s after the phase before it, as
#        0.11.9's chain.sh:30 slept between its stages G and C3
#   (and 60 s between CAP and the first phase after it)
#
# Launch from a clean environment, from the main agent's own Bash tool with
# run_in_background and no trailing & (the agent is told when it exits; a
# workflow-hosted agent kills its background children); nohup keeps a
# hangup from aborting the run (a HUP ignored at entry cannot be trapped):
#   env -i HOME="$HOME" PATH="$PATH" USER="$USER" TMPDIR="${TMPDIR:-/tmp}" \
#     nohup bash /Users/oleg/metaljax/scripts/release/rc_gate_run.sh "$P" "$GD" V,G,C3 \
#     > ~/.cache/metaljax-bench/logs/release-gate/rc-"$GD".out 2>&1
# (the CAP run before it: the same line with CAP and rc-"$GD"-cap.out).  No
# outer caffeinate: the driver keeps the machine awake itself from its first
# lines (below); a launch through `caffeinate -ims bash ...` still ends (fix
# round 5), it only adds nothing.
#
# What it guarantees, and why:
#   * ONE hold of the machine lock (LOCK below) for every phase, taken by one
#     waiter retrying every 2 ms (other jobs re-take the lock within
#     milliseconds; a 2 s poll waited 28 min during the 0.12.0a1 alpha); the
#     waiter writes the owner file itself and gives up when this script is
#     signalled or gone, so a driver killed while it waits leaves no lock
#     (an ownerless lock would stop every job on the machine).  Every phase
#     runs with METALJAX_GATE_LOCK=0, the switch gatelib.sh, final_run.sh
#     and stage_c3.sh (and its cell scripts) honour.
#   * each phase runs in a PROCESS GROUP of its own: the next phase starts,
#     and the lock is freed, only when no process of that group is left --
#     not when the phase's top script exits (killing run_gates.sh or
#     stage_c3.sh alone would otherwise orphan a loaded model and hand the
#     machine to the next phase or another job).  The group is made by
#     /usr/bin/perl (setpgrp, then exec).  A phase starts as 0.11.9's
#     chain.sh started its stages (in the foreground, from bash): SIGINT and
#     SIGQUIT at their default (bash starts a background job with both
#     ignored; perl puts them back), SIGPIPE at its default, the environment
#     as given (a Python wrapper had left SIGPIPE ignored and added LC_CTYPE
#     under env -i).
#   * TO ABORT: `kill -TERM <this script's pid>` (the first line of
#     D/steps.log names it, D below), and nothing else.  It TERMs the running phase's group, waits until the
#     group is gone (mem_guard.sh and the stage_c3 scripts wait for their
#     model), starts no later phase, frees the lock and prints
#     `RC_GATE_DONE overall=ABORTED ...`.  Further signals are ignored while
#     it waits.  Never kill workload processes one by one first.  A TERM in
#     the 60 s pause acts at once; one during the identity probe (seconds)
#     acts when the probe returns; one during a phase waits for the group,
#     up to about two minutes (a model unloading, mem_guard's 5 s KILL,
#     then, during C3, the stage's 60 s wait after a model).
#   * the lock is removed only when its owner file is this run's.
#   * a phase list with blanks or empty items is refused (`V, G, C3` used to
#     run V only and read PASS), and so is CAP named for a GATE_DATE whose
#     G/driver-cap/ exists (the real-cap tests once per boot: CAP,V,G,C3
#     typed after the CAP run instead of V,G,C3 would add a second wired
#     leftover).
#   * a clean environment: the launch above (env -i) is what makes it
#     clean; on top of that it refuses (exit 2) an inherited
#     RELEASE_GATE_DIR, GATE_DATE or MJ_PY, every family gatelib.sh refuses
#     (METALJAX_ MJDBG_ MLX_ JAX_ XLA_ DYLD_ TEXMO_ MODEL_ BENCH_ KERAS_
#     MAXTEXT_ CHECK_TOL PYTEST_ADDOPTS PYTEST_PLUGINS), the big rows'
#     envelope families stage_c3.sh refuses (GUARD_ MJ_INGEST_ KMP_ MJ_DEBUG
#     MX_SETTLE_MAX and the old *_HOLDS_LOCK switches), and others known to
#     move a measurement or a download (PYTHON* HF_ HUGGINGFACE_ KAGGLE*
#     TRANSFORMERS_ TORCH* PJRT_ TF_ MTL_ METAL_ Malloc* OMP_ VECLIB_
#     OPENBLAS_ VIRTUAL_ENV CONDA_PREFIX; XDG_ -- huggingface_hub's cache is
#     $XDG_CACHE_HOME/huggingface, so an inherited one would download every
#     HF row inside a timed cell -- LC_ LANG JAXLIB_ ENABLE_PJRT* UV_ OBJC_
#     NPY_ TPU_ CUDA_; BASH_ENV and ENV, which every nested bash would
#     source after these checks; since round 5 BASH_FUNC_* -- an exported
#     function, e.g. a no-op `sleep`, would zero the big rows' sleeps --
#     SHELLOPTS and BASHOPTS (checked first: errexit ended the driver with no
#     last line), CDPATH, GLOBIGNORE, the repository-locating GIT_ variables
#     (GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE, GIT_CONFIG*, ...: the tree
#     check would judge another repository), the proxies and CA bundles
#     (rows 12 and 17 make Kaggle requests at load)) -- a deny-list, not an
#     allow-list:
#     launch it under env -i.  It sets METALJAX_PLUGIN_PATH,
#     METALJAX_GATE_LOCK=0 and (for V, G, CAP; not C3, whose 0.11.9 cells
#     ran without it) PYTHONDONTWRITEBYTECODE=1 itself, and gives
#     run_gates.sh its GATE_DATE and RELEASE_GATE_DIR (= G);
#   * the machine stays awake: `caffeinate -ims -w <this pid>` for the whole
#     run; it refuses to start on battery power (pmset), and logs the power
#     source around every phase;
#   * the identity: plugin_identity.py check --probe over the four step
#     interpreters (the tree's venv, venvs/gemma, venvs/bench,
#     maxtext/venv0121) inside the hold, before any phase; G and C3 get it as
#     METALJAX_GATE_IDENTITY (gatelib.sh refuses a step of another identity;
#     stage_c3.sh writes it into every record);
#   * HEAD and the tree's tracked state are recorded at the start (a tree
#     with tracked changes is refused) and compared before every phase and
#     at the end: once the tree moved (a commit or an edit), no later phase
#     starts and the run reads FAIL (the gate runs this tree's scripts and
#     judges against its HEAD);
#   * a step log with times and exit codes (D/steps.log, D/phases.tsv) and
#     the machine's memory, swap, power and bazel servers before and after
#     each phase, `zprint iokit.OSSet` at the start and around CAP
#     (D/machine-state.txt), where D = G/driver-cap for a run of CAP alone
#     and G/driver for any run that names V, G or C3 (so the CAP run does
#     not block the gate into the same G); a D of an earlier run is refused
#     (move it aside); a failed phase never stops the later ones; the LAST
#     line is
#       RC_GATE_DONE overall=<PASS|FAIL|ABORTED> phases=<name:rc,...> gates=<run_gates.sh's overall=> tree=<unchanged|MOVED> dir=<G>
#     No such line: the driver is still running, or was killed with KILL --
#     `ps -p <driver pid>` first; if it is gone, read D/steps.log and check
#     the lock by hand (RELEASING.md).
#
# Exit: 0 every phase exited 0 and the tree did not move; 1 otherwise
# (including an abort, overall=ABORTED); 2 a precondition refused (nothing
# ran); 75 the lock was not obtained in 1 h.
#
# Fix round 5: an inherited SHELLOPTS / BASHOPTS is refused before anything
# can fail (SHELLOPTS=errexit used to end the driver silently, with no
# RC_GATE_DONE line); the processes that are already children of this shell
# when it starts are never waited for (a launch through `caffeinate CMD`
# makes caffeinate's own helper a child of this shell that lives exactly as
# long as it does: release() used to wait for it forever, the lock held).
if env | grep -qE '^(SHELLOPTS|BASHOPTS)='; then
  echo "$(date '+%F %T') REFUSED: inherited SHELLOPTS / BASHOPTS (launch it under env -i, see the header)"
  echo "RC_GATE_DONE overall=REFUSED"
  exit 2
fi
set +e
set -uo pipefail
PRE=" $(pgrep -P $$ | tr '\n' ' ')" || true
HERE=$(cd "$(dirname "$0")" && pwd)
MJ_ROOT=$(cd "$HERE/../.." && pwd)
MJ_MAIN=$(dirname "$(git -C "$MJ_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$MJ_ROOT/.git")")
if [ -x "$MJ_ROOT/.venv/bin/python" ]; then PY=$MJ_ROOT/.venv/bin/python
else PY=$MJ_MAIN/.venv/bin/python; fi
LOCK=/tmp/metaljax-bench.lock
USAGE="usage: rc_gate_run.sh <plugin of the frozen bundle> <GATE_DATE> [CAP,V,G,C3] [C3 rows]"
P=${1:?$USAGE}
GD=${2:?$USAGE}
PHASES=${3:-V,G,C3}
C3ROWS=${4:-}
B=$HOME/.cache/metaljax-bench
G=$B/logs/release-gate/$GD
has() { case ",$PHASES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
# the driver's own logs: a run of CAP alone has a directory of its own, so
# the gate run after it (and after the reboot) goes into the same G
if has V || has G || has C3; then O=$G/driver; else O=$G/driver-cap; fi
die() { echo "$(date '+%F %T') REFUSED: $*"; echo "RC_GATE_DONE overall=REFUSED dir=$G"; exit 2; }

# ---- preconditions (before the lock: refusing costs nothing) -------------
# a comma list without blanks or empty items ("V, G, C3" would run V only:
# the loop below splits on blanks, has() matches ",G,")
case ",$PHASES," in
  *[[:space:]]*|*,,*) die "phase list '$PHASES': a comma list of V, G, C3, CAP without blanks or empty items" ;;
esac
for x in ${PHASES//,/ }; do
  case "$x" in V|G|C3|CAP) ;; *) die "unknown phase '$x' (V, G, C3, CAP)" ;; esac
done
case "$GD" in *[!A-Za-z0-9._-]*|""|.|..) die "GATE_DATE '$GD' must be a plain name (a date, e.g. 2026-11-23)" ;; esac
BAD=$(env | cut -d= -f1 | grep -E '^(METALJAX_|MJDBG_|MLX_|JAX_|XLA_|DYLD_|TEXMO_|MODEL_|BENCH_|KERAS_|MAXTEXT_|GUARD_|MJ_INGEST_|KMP_|PYTHON|HF_|HUGGINGFACE_|KAGGLE|TRANSFORMERS_|TORCH|PJRT_|TF_|MTL_|METAL_|Malloc|OMP_|VECLIB_|OPENBLAS_|XDG_|LC_|JAXLIB_|ENABLE_PJRT|UV_|OBJC_|NPY_|TPU_|CUDA_|BASH_FUNC_|SSL_CERT_|GIT_(DIR|WORK_TREE|INDEX_FILE|CONFIG|OBJECT_DIRECTORY|ALTERNATE_OBJECT_DIRECTORIES|COMMON_DIR|CEILING_DIRECTORIES|NAMESPACE|DISCOVERY_ACROSS_FILESYSTEM))|^(RELEASE_GATE_DIR|GATE_DATE|MJ_PY|MJ_GATE_SMOKE|CHECK_TOL|PYTEST_ADDOPTS|PYTEST_PLUGINS|MJ_DEBUG|MX_SETTLE_MAX|G5_HOLDS_LOCK|MX_HOLDS_LOCK|OV_HOLDS_LOCK|C3_HOLDS_LOCK|C3_DIR|VIRTUAL_ENV|CONDA_PREFIX|BASH_ENV|ENV|LANG|SHELLOPTS|BASHOPTS|CDPATH|GLOBIGNORE|HTTP_PROXY|HTTPS_PROXY|http_proxy|https_proxy|ALL_PROXY|all_proxy|NO_PROXY|no_proxy|REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE)$' | tr '\n' ' ')
[ -z "$BAD" ] || die "inherited variables (launch it under env -i, see the header): $BAD"
[ -x /usr/bin/perl ] || die "no /usr/bin/perl: it starts each phase in a process group of its own"
POWER=$(pmset -g batt 2>/dev/null | head -1)
case "$POWER" in *"AC Power"*) ;; *) die "not on AC power ('$POWER'): on battery this machine sleeps after a minute" ;; esac
command -v caffeinate > /dev/null || die "no caffeinate: nothing would keep the machine awake"
[ -f "$P" ] || die "no plugin $P"
case "$(basename "$(dirname "$P")")" in frozen-*) ;; *) die "$P is not inside a frozen-* bundle (scripts/release/plugin_identity.py freeze)" ;; esac
PREAL=$(cd "$(dirname "$P")" && pwd -P)/$(basename "$P")
case "$PREAL" in
  */bazel-bin/*|*/bazel-out/*|*/_bazel_*|"$MJ_ROOT"/plugin-native/*|"$MJ_ROOT"/src/*|"$MJ_MAIN"/plugin-native/*|"$MJ_MAIN"/src/*)
    die "$P -> $PREAL is a build output" ;;
esac
cd "$MJ_ROOT" || exit 2
H0=$(git rev-parse HEAD 2>/dev/null)
S0=$(git status --porcelain --untracked-files=no 2>/dev/null)
[ -n "$H0" ] || die "$MJ_ROOT is not a git checkout"
[ -z "$S0" ] || die "tracked changes in $MJ_ROOT: $(echo "$S0" | tr '\n' ' ')"
if has G; then
  [ ! -e "$G/plugin.txt" ] || die "$G already holds gate records (one directory = one identity; pick another GATE_DATE)"
  grep -q 'METALJAX_GATE_LOCK:-1' scripts/model_bench/final_run.sh || \
    die "scripts/model_bench/final_run.sh has no METALJAX_GATE_LOCK switch: its model step would wait for this hold forever"
fi
if has C3; then
  [ -f scripts/model_bench/stage_c3.sh ] || die "no scripts/model_bench/stage_c3.sh"
  # the row list is stage_c3.sh's to judge; a typo (or row20) found only
  # after V + G would lose every big row of the night
  why=$(bash scripts/model_bench/stage_c3.sh --check-rows "$C3ROWS" 2>&1) || \
    die "C3 rows '$C3ROWS': $why"
fi
INTERPS=("$PY" "$B/venvs/gemma/bin/python" "$B/venvs/bench/bin/python" "$B/maxtext/venv0121/bin/python")
for x in "${INTERPS[@]}"; do [ -x "$x" ] || die "no interpreter $x"; done
# one run per driver directory (G/driver, or G/driver-cap for CAP alone): a
# second run would mix its steps, phases and machine state into the first's
[ ! -e "$O" ] || die "$O holds an earlier run's driver logs: move it aside (mv $O $O.1) or pick another GATE_DATE"
# the real-cap tests once per GATE_DATE: a second run in the same boot would
# add a second ~1.7 GB of wired leftover the big rows' envelopes do not
# budget for (`CAP,V,G,C3` typed after the CAP run, instead of `V,G,C3`)
if has CAP && [ -e "$G/driver-cap" ]; then
  die "CAP already ran for $GD ($G/driver-cap): the next step is V,G,C3 into the same GATE_DATE (after the reboot, RELEASING.md step 1)"
fi

mkdir -p "$O" || exit 2
note() { echo "$(date '+%F %T') $*" | tee -a "$O/steps.log"; }
machine() {
  { echo "--- $(date '+%F %T') $1"
    vm_stat | awk '/page size of/{ps=$8} /Pages wired down/{w=$4+0}
      /Anonymous pages/{a=$3+0} /Pages occupied by compressor/{c=$5+0}
      /File-backed pages/{f=$3+0} /Pages free/{fr=$3+0}
      END{printf "claimed (wired+anonymous+compressor) %.1f GB, file-backed %.1f GB, free %.1f GB\n",
          (w+a+c)*ps/1073741824, f*ps/1073741824, fr*ps/1073741824}'
    echo "swap: $(sysctl -n vm.swapusage)"
    echo "power: $(pmset -g batt 2>/dev/null | head -1)"
    top -l 1 -n 0 | grep -E 'PhysMem|Load Avg'
    ps -axo rss=,pid=,comm= | awk '$1 > 4000000 {printf "  rss %.1f GB pid %s %s\n", $1/1048576, $2, $3}'
    ps -axo rss=,pid=,command= | awk '/bazel\(/ && !/awk/ {printf "  bazel server rss %.1f GB pid %s %s\n", $1/1048576, $2, substr($0, index($0, "bazel("), 40)}'
    case "$1" in start|*CAP*) oset ;; esac
  } >> "$O/machine-state.txt" 2>&1
}
# the kernel pool the real-cap tests' leftover draws on (~1.28M records is
# all of it): at the start of every run (after a reboot it reads low) and
# around CAP; a zprint that cannot be read says so
oset() {
  local out rc
  out=$(zprint iokit.OSSet 2>&1); rc=$?
  if [ "$rc" = 0 ] && printf '%s\n' "$out" | grep -q '^iokit\.OSSet '; then
    printf '%s\n' "$out" | grep -E '^ *zone name|^iokit\.OSSet ' | sed 's/^/  zprint: /'
  else
    echo "  zprint iokit.OSSet: could not be read (rc=$rc: $(printf '%s' "$out" | head -1 | cut -c1-160))"
  fi
}

# ---- awake, then ONE hold -----------------------------------------------
caffeinate -ims -w $$ &
CAF=$!
TOKEN="$$ $0 $(date +%s) metaljax RC gate $GD"
LW=""            # the lock waiter, while it runs
PG=""            # the running phase's process group (= its leader's pid)
CUR=""           # the running phase's name
SLP=""           # the 60 s pause's sleep, while it runs
ABORT=0
FAILED=""
RCS=""
GATES="n/a"
TREE=unchanged
# the children of this shell but its caffeinate and the processes that were
# already its children when it started (PRE: a `caffeinate CMD` launch's
# helper); pgrep never lists itself or its ancestors
kids() {
  local p
  for p in $(pgrep -P $$); do
    case " $CAF $PRE " in *" $p "*) ;; *) printf '%s ' "$p" ;; esac
  done
}
group_alive() { [ -n "$PG" ] && pgrep -g "$PG" > /dev/null; }
wait_group() {  # until no process of the phase group is left
  local n=0
  while group_alive; do
    [ $((n % 30)) = 0 ] && note "  waiting for process group $PG of $CUR (pids $(pgrep -g "$PG" | tr '\n' ' '))"
    n=$((n + 1)); sleep 2
  done
}
release() {
  trap '' TERM INT HUP
  if [ -n "$LW" ] && kill -0 "$LW" 2>/dev/null; then
    kill -TERM "$LW" 2>/dev/null; wait "$LW" 2>/dev/null   # it removes a lock it just took
  fi
  wait_group
  if [ -n "$(kids | tr -d ' ')" ]; then
    note "lock KEPT while children still run (pids $(kids)); released when they exit"
    while [ -n "$(kids | tr -d ' ')" ]; do sleep 2; done
  fi
  if [ "$(cat "$LOCK/owner" 2>/dev/null)" = "$TOKEN" ]; then
    rm -f "$LOCK/owner"
    rmdir "$LOCK" 2>/dev/null || true
    note "lock released"
  fi
}
on_term() {
  trap '' TERM INT HUP
  ABORT=1
  note "ABORT: signal received${CUR:+ during $CUR}; no later phase starts"
  if [ -n "$LW" ]; then            # still waiting for the lock: stop the waiter
    kill -TERM "$LW" 2>/dev/null; wait "$LW" 2>/dev/null; LW=""
  fi
  if [ -n "$SLP" ]; then           # in the pause between phases: end it
    kill -TERM "$SLP" 2>/dev/null; wait "$SLP" 2>/dev/null; SLP=""
  fi
  if [ -n "$PG" ]; then
    note "ABORT: TERM to process group $PG ($CUR: pids $(pgrep -g "$PG" | tr '\n' ' '))"
    kill -TERM -- -"$PG" 2>/dev/null || kill -TERM "$PG" 2>/dev/null
    wait "$PG" 2>/dev/null
    wait_group
    RCS="$RCS,$CUR:aborted"
    printf '%s\t%s\t%s\t%s\t%s\n' "$CUR" aborted - - "$(date '+%F %T')" >> "$O/phases.tsv"
    note "ABORT: process group $PG is gone"
    PG=""
  fi
  finish ABORTED
}
finish() {  # [ABORTED]
  local h1 s1 overall
  h1=$(git rev-parse HEAD 2>/dev/null)
  s1=$(git status --porcelain --untracked-files=no 2>/dev/null)
  if [ "$h1" != "$H0" ] || [ -n "$s1" ]; then
    TREE=MOVED
    note "WARNING: the tree moved during the run (HEAD $H0 -> $h1; tracked changes: $(echo "$s1" | tr '\n' ' ')): the gate ran a moving tree's scripts against a moving HEAD"
  fi
  machine "end"
  overall=PASS
  { [ -n "$FAILED" ] || [ "$TREE" != unchanged ]; } && overall=FAIL
  [ -z "${1:-}" ] || overall=$1
  release
  trap - EXIT
  note "phases failed:${FAILED:- none}"
  echo "RC_GATE_DONE overall=$overall phases=${RCS#,} gates=$GATES tree=$TREE dir=$G" | tee -a "$O/steps.log"
  [ "$overall" = PASS ] && exit 0
  exit 1
}
trap release EXIT
trap on_term TERM INT HUP
note "RC gate $GD: driver pid $$ (to abort: kill -TERM $$, nothing else), plugin $PREAL, phases $PHASES, HEAD $H0 (clean), power '$POWER', caffeinate pid $CAF"
t0=$(date +%s)
"$PY" -I -c 'import os, signal, sys, time
lock, limit, token = sys.argv[1], float(sys.argv[2]), sys.argv[3]
parent = os.getppid()
stop = []
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    if signal.getsignal(s) is not signal.SIG_IGN:
        signal.signal(s, lambda *a: stop.append(1))
def gone():
    return bool(stop) or os.getppid() != parent
end = time.time() + limit
while True:
    if gone():
        sys.exit(75)
    try:
        os.mkdir(lock)
        break
    except FileExistsError:
        if time.time() > end:
            sys.exit(75)
        time.sleep(0.002)
ok = False
try:
    with open(os.path.join(lock, "owner"), "w") as f:
        f.write(token + "\n")
    ok = not gone()
finally:
    if not ok:
        for f in (lambda: os.remove(os.path.join(lock, "owner")),
                  lambda: os.rmdir(lock)):
            try:
                f()
            except OSError:
                pass
sys.exit(0 if ok else 75)' "$LOCK" 3600 "$TOKEN" &
LW=$!
wait "$LW"; lrc=$?
LW=""
if [ "$lrc" != 0 ]; then
  note "lock not obtained in 1 h (owner: $(cat "$LOCK/owner" 2>/dev/null))"
  echo "RC_GATE_DONE overall=NOT-RUN(lock) dir=$G"; exit 75
fi
note "lock taken after $(( $(date +%s) - t0 ))s; held until RC_GATE_DONE"
export METALJAX_PLUGIN_PATH=$PREAL METALJAX_GATE_LOCK=0 PYTHONDONTWRITEBYTECODE=1
machine "start"
pgrep -f 'bazel\(' > /dev/null && note "WARNING: bazel servers are alive at the start (machine-state.txt): each holds 1-1.5 GB the big rows' envelopes do not budget for; bazel shutdown in their workspaces"

# ---- the identity (dlopen only, no model), inside the hold ---------------
ICHECK=(--interpreter "${INTERPS[0]}" --interpreter "${INTERPS[1]}" --interpreter "${INTERPS[2]}" --interpreter "${INTERPS[3]}")
LINE=$("$PY" scripts/release/plugin_identity.py check "$PREAL" --probe --tsv "${ICHECK[@]}" \
       --json "$O/identity.json" 2> "$O/identity.err")
rc=$?
SHA=$(printf '%s' "$LINE" | cut -f2)
IDENT=$(printf '%s' "$LINE" | cut -f3)
if [ $rc -ne 0 ] || [ -z "$IDENT" ]; then
  note "REFUSED: plugin_identity.py check rc=$rc (${O#"$G"/}/identity.err in $G):"
  sed 's/^/    /' "$O/identity.err" | tee -a "$O/steps.log"
  release
  trap - EXIT
  echo "RC_GATE_DONE overall=REFUSED(identity) dir=$G"
  exit 2
fi
note "identity ${IDENT:0:16} (plugin sha256 ${SHA:0:16}) over ${#INTERPS[@]} interpreters"

# ---- the phases ----------------------------------------------------------
# the tree at a phase boundary: once it moved, no later phase starts
tree_ok() {
  local h s
  [ "$TREE" = unchanged ] || return 1
  h=$(git rev-parse HEAD 2>/dev/null)
  s=$(git status --porcelain --untracked-files=no 2>/dev/null)
  [ "$h" = "$H0" ] && [ -z "$s" ] && return 0
  TREE=MOVED
  note "WARNING: the tree moved (HEAD $H0 -> $h; tracked changes: $(echo "$s" | tr '\n' ' ')): no later phase starts"
  return 1
}
# a phase in a process group of its own (setpgrp, then exec), stdin closed.
# bash starts a background job (`&`, no job control) with SIGINT and SIGQUIT
# ignored; 0.11.9's chain.sh ran its stages in the foreground, where both
# were at their default, so perl puts them back (SIG_DFL survives exec) and
# changes nothing else the phase inherits (the environment, SIGPIPE, umask,
# fds, limits)
SETPGID='$SIG{INT} = $SIG{QUIT} = "DEFAULT"; setpgrp(0, 0) or die "setpgrp: $!\n"; exec { $ARGV[0] } @ARGV or die "exec $ARGV[0]: $!\n"'
run_phase() {  # name log command...
  local name=$1 log=$2 t s0 rc secs
  shift 2
  if ! tree_ok; then
    RCS="$RCS,$name:not-run"; FAILED="$FAILED $name"
    note "SKIP  $name: the tree moved"
    return
  fi
  machine "before $name"
  s0=$(date '+%F %T'); t=$(date +%s)
  CUR=$name; PAUSED=0
  /usr/bin/perl -e "$SETPGID" "$@" > "$log" 2>&1 < /dev/null &
  PG=$!
  note "START $name -> $log (process group $PG)"
  wait "$PG"; rc=$?
  if group_alive; then
    note "  $name: its top process exited rc=$rc; the phase ends when its process group does"
    wait_group
  fi
  PG=""; CUR=""
  secs=$(( $(date +%s) - t ))
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "$secs" "$s0" "$(date '+%F %T')" >> "$O/phases.tsv"
  note "END   $name rc=$rc ${secs}s: $(grep -v '^[[:space:]]*$' "$log" 2>/dev/null | tail -1 | cut -c1-200)"
  machine "after $name"
  RCS="$RCS,$name:$rc"
  [ "$rc" = 0 ] || FAILED="$FAILED $name"
}
RAN=0
PAUSED=0
pause() {  # 60 s between stages, as 0.11.9's chain.sh:30 / :35
  # (once between two phases; in the background, so a TERM acts at once)
  [ "$RAN" = 1 ] && [ "$PAUSED" = 0 ] || return 0
  PAUSED=1
  note "pause 60 s before $1"
  sleep 60 & SLP=$!
  wait "$SLP"; SLP=""
}

# CAP first: Oleg, 2026-11-22, "Rather run them first, while I'm next to the
# machine." (the header); best alone, then a reboot, then V,G,C3
if has CAP; then
  RAN=1
  run_phase CAP.pytest "$O/realcap_pytest.log" env METALJAX_TEST_BUFFER_CAP=real \
    "$PY" -m pytest tests/test_gc_hook.py -q -p no:cacheprovider
  run_phase CAP.bazel_test "$O/realcap_bazel.log" bash -c \
    'cd plugin-native && METALJAX_TEST_BUFFER_CAP=real bazel test //metal:buffer_layout_test --test_env=METALJAX_TEST_BUFFER_CAP; rc=$?; echo "bazel shutdown:"; bazel shutdown; exit $rc'
  for x in V G C3; do has "$x" && { pause "$x"; break; }; done
fi

if has V; then
  RAN=1
  run_phase V.pytest "$O/pytest.log" \
    "$PY" -m pytest tests/ -q -rfE -p no:cacheprovider --junitxml "$O/pytest.xml"
  run_phase V.execute_test "$O/execute_test.log" "$PY" plugin-native/execute_test.py
  run_phase V.ingest_test "$O/ingest_test.log" "$PY" plugin-native/ingest_test.py
  # the server would stay resident through G and C3 (bazel's 3 h idle
  # timeout); the phase's rc is bazel test's
  run_phase V.bazel_test "$O/bazel_test.log" bash -c \
    'cd plugin-native && bazel test //...; rc=$?; echo "bazel shutdown:"; bazel shutdown; exit $rc'
fi

if has G; then
  RAN=1
  run_phase G "$O/gates.log" env GATE_DATE="$GD" RELEASE_GATE_DIR="$G" \
    METALJAX_PLUGIN_SHA256="$SHA" METALJAX_GATE_IDENTITY="$IDENT" \
    bash scripts/release/run_gates.sh
  GATES=$(grep '^RELEASE_GATES_DONE' "$O/gates.log" | tail -1 | sed -n 's/.*overall=\([^ ]*\).*/\1/p')
  GATES=${GATES:-none}
  other=$(awk -F'\t' -v id="$IDENT" '$1 !~ /-end$/ && $5 != id {print $5; exit}' "$G/plugin.txt" 2>/dev/null)
  if [ -n "$other" ]; then note "WARNING: $G/plugin.txt holds identity ${other:0:16}, not ${IDENT:0:16}"; FAILED="$FAILED G.identity"; fi
fi

if has C3; then
  pause C3
  pgrep -f 'bazel\(' > /dev/null && note "WARNING: bazel servers are alive before C3 (machine-state.txt): 1-1.5 GB each beside the big rows"
  RAN=1
  run_phase C3 "$O/c3.log" env -u PYTHONDONTWRITEBYTECODE \
    METALJAX_PLUGIN_SHA256="$SHA" METALJAX_GATE_IDENTITY="$IDENT" \
    bash scripts/model_bench/stage_c3.sh "$C3ROWS" "$G"
fi

finish
