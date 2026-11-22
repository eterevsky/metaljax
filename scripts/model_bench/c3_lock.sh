#!/usr/bin/env bash
# The machine lock for the big-memory model rows (scripts/model_bench/
# stage_c3.sh and the per-cell scripts it calls).  Sourced, never executed.
#
# ONE switch for every script of the stage: METALJAX_GATE_LOCK, gatelib.sh's
# (on its MJ_ENV_ALLOW list; final_run.sh honours it too).  Unset or 1: the
# script takes the machine lock itself.  0: the caller holds it (stage_c3.sh
# exports 0 once it holds the lock, a one-hold caller such as
# scripts/release/rc_gate_run.sh passes 0) and nothing here waits -- but the
# lock must exist with an owner file whose pid is this script or one of its
# ancestors, or the script refuses (a stray 0 would run a big row with no
# lock, or beside another job that holds it).  Any other value is refused.  At 0.11.9 each script had a switch of its own (stageC3.sh none,
# gate_model.sh G5_HOLDS_LOCK, head-final/mx.sh + bn.sh MX_HOLDS_LOCK, run.sh
# OV_HOLDS_LOCK), and a guard that missed one of them would have left that
# row waiting four hours for its own caller's lock.
#
# The take is one waiter process retrying every 2 ms (other jobs on this
# machine re-take the lock within milliseconds of releasing it; a 2 s poll
# lost that race for 28 min during the 0.12.0a1 alpha), giving up after 4 h
# with exit 75 as the 0.11.9 scripts did.  The waiter writes the owner file
# itself and gives up when this shell is gone or signalled, so a script
# killed while it waits leaves no lock behind (an ownerless lock would stop
# every job on the machine).
#
# The EXIT trap is installed when this file is sourced, in every script of
# the stage, holder or not: it waits while a child of this shell still runs
# (bash runs the EXIT trap on TERM / HUP / INT even while a child is in the
# foreground, L/verify/trap_test.sh on 2026-11-22), so a killed stage_c3.sh
# or cell script does not exit -- and its caller does not move on or free the
# lock -- while the model cell under it is loaded.  Then it removes the lock
# only when THIS process took it and the owner file is still the one it
# wrote.
#
# Row 20 (aspirational-235b-3bit) is excluded (Oleg, 2026-09-28: never run in
# any form): every script that sources this refuses it.

case " ${SPEC:-} $* " in
  *aspirational-235b-3bit*)
    echo "REFUSED: row 20 (aspirational-235b-3bit) is never run in any form (Oleg, 2026-09-28)" >&2
    exit 2 ;;
esac

C3_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# the primary checkout holds the venv (a git worktree has none)
C3_MAIN=$(dirname "$(git -C "$C3_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$C3_ROOT/.git")")
if [ -x "$C3_ROOT/.venv/bin/python" ]; then C3_PY=$C3_ROOT/.venv/bin/python
else C3_PY=$C3_MAIN/.venv/bin/python; fi
C3_LOCK=/tmp/metaljax-bench.lock
# the processes that are already children of this shell when it sources this
# file are never waited for: a launch through `caffeinate CMD` makes
# caffeinate's own helper a child of the script that lives exactly as long as
# it does (fix round 5: c3_unlock used to wait for it forever, the lock held)
C3_PRE=" $(pgrep -P $$ | tr '\n' ' ')" || true
C3_LOCK_HELD=0
C3_LOCK_TOKEN=""
C3_WAITER=""

# the lock waiter: mkdir every 2 ms; on success it writes the owner file
# (argv[3]) itself; it exits 75 on time-out, on TERM / INT / HUP, or when
# its parent shell is gone, and then leaves no lock of its own behind
C3_WAITER_PY='import os, signal, sys, time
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
sys.exit(0 if ok else 75)'

# 0 = the caller holds the lock: refuse unless a lock with an owner exists
# AND its owner is a CALLER of this script -- the owner file's first field
# (the holder's pid: rc_gate_run.sh's and stage_c3.sh's tokens start with
# it) is this process or one of its ancestors.  Another job's lock is not
# this script's hold: a stray 0 would run a big row beside that job.
c3_switch_check() {
  case "${METALJAX_GATE_LOCK:-1}" in
    1) return 0 ;;
    0) local owner op p
       if [ -d "$C3_LOCK" ] && [ -s "$C3_LOCK/owner" ]; then
         owner=$(head -1 "$C3_LOCK/owner" 2>/dev/null)
         op=${owner%% *}
         p=$$
         while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
           [ "$p" = "$op" ] && return 0
           p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
         done
         echo "REFUSED: METALJAX_GATE_LOCK=0 but $C3_LOCK is held by '$owner', not by a caller of this script (0 = a caller of this script holds the machine lock; unset it to take the lock here)" >&2
         return 2
       fi
       echo "REFUSED: METALJAX_GATE_LOCK=0 but nobody holds $C3_LOCK (0 = the caller holds the machine lock; unset it to take the lock here)" >&2
       return 2 ;;
    *) echo "REFUSED: METALJAX_GATE_LOCK=$METALJAX_GATE_LOCK (0 = the caller holds the machine lock, 1 or unset = take it here)" >&2
       return 2 ;;
  esac
}

c3_lock() {
  c3_switch_check || exit 2
  if [ "${METALJAX_GATE_LOCK:-1}" = 0 ]; then
    echo "lock: held by the caller ($(cat "$C3_LOCK/owner" 2>/dev/null))"
    return 0
  fi
  local t0 rc
  t0=$(date +%s)
  [ -d "$C3_LOCK" ] && echo "lock: waiting for $C3_LOCK ($(cat "$C3_LOCK/owner" 2>/dev/null)) ..."
  C3_LOCK_TOKEN="$$ $0 $(date +%s)"
  "$C3_PY" -I -c "$C3_WAITER_PY" "$C3_LOCK" 14400 "$C3_LOCK_TOKEN" &
  C3_WAITER=$!
  wait "$C3_WAITER"; rc=$?
  C3_WAITER=""
  if [ "$rc" != 0 ]; then
    C3_LOCK_TOKEN=""
    echo "lock: gave up after $(( $(date +%s) - t0 ))s"; exit 75
  fi
  C3_LOCK_HELD=1
  echo "lock: acquired after $(( $(date +%s) - t0 ))s"
}

c3_kids() {
  local p
  for p in $(pgrep -P $$); do
    case "$C3_PRE " in *" $p "*) ;; *) printf '%s ' "$p" ;; esac
  done
}

c3_unlock() {
  # no second signal may cut this short, and a closed pipe (a killed tee)
  # must not kill the shell while it waits
  trap '' TERM INT HUP PIPE
  if [ -n "$C3_WAITER" ] && kill -0 "$C3_WAITER" 2>/dev/null; then
    kill -TERM "$C3_WAITER" 2>/dev/null; wait "$C3_WAITER" 2>/dev/null
  fi
  # (pgrep never lists itself or its ancestors, so it sees only the real
  # children of this shell; those of C3_PRE are not this script's)
  if [ -n "$(c3_kids)" ]; then
    [ "$C3_LOCK_HELD" = 1 ] && echo "lock: kept while children still run (pids $(c3_kids))"
    while [ -n "$(c3_kids)" ]; do sleep 2; done
  fi
  if [ -n "$C3_LOCK_TOKEN" ] && \
     [ "$(cat "$C3_LOCK/owner" 2>/dev/null)" = "$C3_LOCK_TOKEN" ]; then
    rm -f "$C3_LOCK/owner"
    rmdir "$C3_LOCK" 2>/dev/null || true
  fi
  C3_LOCK_HELD=0
  C3_LOCK_TOKEN=""
}
trap c3_unlock EXIT

# What a cell's record says: "ok" (a number, of this gate's identity), or
# why not: "NO RECORD", "NO NUMBER: ok=false <error>" (run_bench.py catches
# every exception and exits 0 with ok=false -- 0.11.9's in-sequence row 12
# was RESOURCE_EXHAUSTED with exit 0), "NO NUMBER: no RESULT line" (maxtext
# route), "NO NUMBER: no <probe> probe" (row 15d), "IDENTITY <other>".
C3_OUTCOME_PY='import json, os, sys
rec, want = sys.argv[1], os.environ.get("METALJAX_GATE_IDENTITY") or ""
def done(s):
    print(" ".join(str(s).split())[:160])
    sys.exit(0)
if rec.startswith("("):
    done(rec)
if not os.path.isfile(rec):
    done("NO RECORD")
lines = open(rec, errors="replace").read().splitlines()
def js(s):
    try:
        d = json.loads(s)
        return d if isinstance(d, dict) else None
    except ValueError:
        return None
if rec.endswith(".jsonl"):
    recs = [d for d in map(js, lines) if d is not None]
    if not recs:
        done("NO RECORD")
    r = recs[-1]
    if r.get("ok") is not True:
        done("NO NUMBER: ok=false " + str(r.get("error", "")))
    ident = r.get("gate_identity")
elif os.path.basename(rec).startswith("row15d-"):
    probes = {}
    for l in lines:
        d = js(l[7:]) if l.startswith("RESULT:") else None
        if d is not None:
            probes.setdefault(d.get("probe"), d)
    missing = [p for p in ("run", "draws", "decode") if p not in probes]
    if missing:
        done("NO NUMBER: no " + "/".join(missing) + " probe")
    ident = probes["run"].get("gate_identity")
else:
    res = [d for d in (js(l[7:]) for l in lines if l.startswith("RESULT ")) if d]
    if not res:
        done("NO NUMBER: no RESULT line")
    ident = res[-1].get("gate_identity")
if ident != want:
    done("IDENTITY " + str(ident)[:16])
done("ok")'

# One line per cell in <gate dir>/c3/cells.tsv: time, tag, bench id, exit
# status (137 = guard kill, 78 = machine not settled), the record's outcome
# ("ok" or why there is no number, above), the gate identity the cell ran
# under (16 hex), the cell's record, its mem_guard flight log.  stage_c3.sh
# counts a cell whose exit status is not 0 or whose outcome is not "ok" as
# failed.
c3_index() {  # tag spec rc record flight
  [ -n "${C3_DIR:-}" ] || return 0
  local outcome ident=${METALJAX_GATE_IDENTITY:-}
  outcome=$("$C3_PY" -I -c "$C3_OUTCOME_PY" "$4" 2>&1 | tail -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" "$3" \
    "${outcome:-NO OUTCOME}" "${ident:0:16}" "$4" "$5" \
    >> "$C3_DIR/cells.tsv"
}
