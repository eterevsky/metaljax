"""Run a Python script exactly as `python SCRIPT ARGS...` would, and record
which metaljax loader that process ran.

    .venv/bin/python scripts/release/stamp_run.py --stamp OUT.json -- \
        plugin-native/texmo_gate.py benchmarks/texmo-suite.csv 8

For measured processes whose source the gate may not edit (fix round 5:
plugin-native/texmo_gate.py, the texmo correctness driver).  The script runs
in THIS process with the context `python SCRIPT` gives it -- sys.argv =
[SCRIPT, ARGS...], sys.path[0] = the script's (real) directory, the caller's
cwd, __name__ == "__main__" -- and at exit the loader stamp (the same
function plugin_identity.LOADER_STAMP_SRC defines: jax_plugins.metal.
__file__ and its sha256, taken inside the measured process) is written to
OUT.json.  The exit status is the script's.  A process that dies without
running atexit (os._exit, a signal) writes no stamp, and the step's report
then fails it.
"""

import atexit
import json
import os
import runpy
import sys
import time


def _mj_loader_stamp():
    import hashlib, importlib.util, sys
    m = sys.modules.get("jax_plugins.metal")
    f = getattr(m, "__file__", None) if m is not None else None
    imported = f is not None
    if f is None:
        try:
            s = importlib.util.find_spec("jax_plugins.metal")
            f = s.origin if s is not None else None
        except Exception:
            f = None
    sha = None
    if f:
        try:
            with open(f, "rb") as fh:
                sha = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            pass
    return {"file": f, "sha256": sha, "imported": imported}


def main():
    argv = sys.argv[1:]
    if len(argv) < 4 or argv[0] != "--stamp" or argv[2] != "--":
        sys.exit("usage: stamp_run.py --stamp OUT.json -- SCRIPT [ARGS...]")
    out, script, args = argv[1], argv[3], argv[4:]
    started = time.time()
    try:
        os.unlink(out)                 # a stamp of an earlier run never stays
    except FileNotFoundError:
        pass

    def write():
        try:
            with open(out, "w") as f:
                json.dump({"script": script, "args": args, "pid": os.getpid(),
                           "started": started, "ended": time.time(),
                           "loader": _mj_loader_stamp()}, f)
        except OSError as e:
            print(f"stamp_run: cannot write {out}: {e}", file=sys.stderr)
    atexit.register(write)
    sys.argv = [script, *args]
    sys.path[0] = os.path.dirname(os.path.realpath(script))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
