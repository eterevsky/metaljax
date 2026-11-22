"""Run every metal-failing test on the JAX CPU backend; classify each as
cpu-pass (parity target) or cpu-fail (best effort).

    .venv/bin/python scripts/cpu_parity.py <failing_ids.json> <outdir>
        [--tests <jax checkout>/tests]

<failing_ids.json> maps a test file's stem to its failing test names
({"lax_test": ["LaxTest::test_x", ...]}); results land in
<outdir>/cpu_parity.json and <outdir>/cpu_logs/.

HISTORY: until 0.12.0 this script took no arguments: it read
scripts/jaxtests/failing_ids.json (a scratch file of the 0.4.x campaign that
no longer exists) and ran the tests of the retired HEAD clone
/Users/oleg/metaljax/jax/tests.  It now names both explicitly, defaults the
tree to the pinned checkout (scripts/run_jax_tests.py PIN_DIR), and parses
the short summary with the runner's SHORT_RE (node ids contain spaces).
Not gate tooling: a test that fails only inside a unittest subTest (a
SUBFAILED line, parent reported PASSED) is classified cpu-pass here.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

SC = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_jax_tests",
                                               SC / "run_jax_tests.py")
RUNNER = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RUNNER)

_ap = argparse.ArgumentParser()
_ap.add_argument("failing_ids")
_ap.add_argument("outdir")
_ap.add_argument("--tests", default=None)
_ns = _ap.parse_args()
if not Path(_ns.failing_ids).is_file():
    sys.exit(f"cpu_parity.py: no failing-ids file {_ns.failing_ids}")
TESTS = RUNNER.resolve_tests_dir(_ns.tests)
if not TESTS.is_dir():
    sys.exit(f"cpu_parity.py: no tests tree {TESTS}")
S = Path(_ns.outdir)
S.mkdir(parents=True, exist_ok=True)
IDS = json.loads(Path(_ns.failing_ids).read_text())
PYTEST = [str(RUNNER.PY), "-m", "pytest"]
ENV = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1")
(S / "cpu_logs").mkdir(exist_ok=True)

lock = threading.Lock()
queue = sorted(IDS.items())
results = {}


def work():
    while True:
        with lock:
            if not queue:
                return
            name, ids = queue.pop(0)
        path = f"{TESTS}/{name}.py"
        t0 = time.time()
        # chunk ids to keep argv sane
        passed, failed, errored = set(), set(), set()
        for i in range(0, len(ids), 150):
            chunk = ids[i:i + 150]
            try:
                p = subprocess.run(
                    [*PYTEST, "-q", "-rfE", "-p", "no:cacheprovider",
                     *[f"{path}::{t}" for t in chunk]],
                    cwd=str(S), env=ENV, timeout=2400,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                out = p.stdout.decode(errors="replace")
            except subprocess.TimeoutExpired as e:
                out = (e.stdout or b"").decode(errors="replace")
            (S / "cpu_logs" / f"{name}.log").open("a").write(out)
            for line in out.splitlines():
                m = RUNNER.SHORT_RE.match(line)
                if m and ".py::" in m.group(2):
                    (failed if m.group(1) == "FAILED" else errored).add(
                        m.group(2).split(".py::", 1)[1])
            for t in chunk:
                if t not in failed and t not in errored:
                    passed.add(t)
        with lock:
            results[name] = {"cpu_pass": sorted(passed),
                             "cpu_fail": sorted(failed),
                             "cpu_error": sorted(errored)}
            done = len(results)
            print(f"[{done}/{len(IDS)}] {name}: cpu-pass={len(passed)} "
                  f"cpu-fail={len(failed)} err={len(errored)} "
                  f"{time.time()-t0:.0f}s", flush=True)
            (S / "cpu_parity.json").write_text(json.dumps(results, indent=0))


threads = [threading.Thread(target=work) for _ in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()
tp = sum(len(r["cpu_pass"]) for r in results.values())
tf = sum(len(r["cpu_fail"]) + len(r["cpu_error"]) for r in results.values())
print(f"\nPARITY TOTALS: {tp} pass on CPU (targets), {tf} fail on CPU too")
