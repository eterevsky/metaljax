"""The plugin's cycle-collector hook: Metal's live-buffer cap and dead cycles.

Metal caps a process at ~499k LIVE buffers.  What holds buffers MLX's cache
clear cannot free is dead Python objects in reference cycles -- a config
sweep's dropped model managers, each holding its parameters' device arrays
(CLAUDE.md item 19) -- and CPython reaches them late: on 3.14.4, whose old
generation is collected incrementally, a worker with a 2M-object heap had
331 dead managers (~497k buffers) uncollected when the cap refused the next
execute (logs/jax0120/donfollow/gc-*.log).  The plugin's recovery paths ran
`gc_collect()` before they cleared the cache and retried, but nothing in the
native plugin installed the collector (the Stage-1 bindings that did were
deleted in 0.11.6), and an execute's own output evaluation -- where a
compiled program meets the cap -- had no recovery at all.

Pinned here, each in a fresh interpreter, most with the collector disabled
(the worst case of a collector that reaches the cycles late, and
deterministic):
  * dead cycles holding more buffers than the cap are collected at the cap,
    the sweep runs on, and the call that met the cap is right in full;
  * the same when the cap is met inside a host callback (a recovery nested in
    a paused run, whose submission lock the callback already yielded);
  * the concurrent shape: several threads executing and dropping cycles,
    two threads converting fresh arrays to numpy back to back (jaxlib holds
    the GIL through that PJRT read, which takes the plugin's submission lock
    -- the lock a recovery yields while it waits for the collection), and a
    callback thread, all under a timeout that turns a deadlock into a
    failure;
  * a recovery that meets the cap during ANOTHER thread's collection waits
    for it (CPython hands the second caller's gc.collect() 0 at once), and
    one that meets it while another thread collects back to back is
    answered within about two of those collections, not the bound;
  * a finalizer that blocks on a lock held by a thread waiting for the
    recovering run: the collection runs on the plugin's collector thread, the
    run waits for it at most METALJAX_GC_TIMEOUT_MS, and nothing wedges;
  * a while loop that meets the cap with its carries encoded in the open
    command buffer: committed before anything is freed, so a retry reads
    them right (or, with no collection, fails as RESOURCE_EXHAUSTED);
  * a recovery from inside its own thread's collection while another
    thread's round waits for that collection: answered at once, not both
    stalled to the bound;
  * the cap met by a COMPILE (a lowering's constants are Metal buffers):
    RESOURCE_EXHAUSTED, or with dead cycles holding the cap, a collection
    and a second lowering -- and only after a collection RAN: not when the
    round timed out, nor from a finalizer of the compiling thread's own
    collection (each counted where the lowering is entered);
  * the cap met in RunOnce's dealias copies (`CopyApart`'s own rung);
  * the loader's own wait reading METALJAX_GC_TIMEOUT_MS as the plugin
    does, and a child forked mid-collection answering at once;
and where the hook must NOT run (program.h `gc_collect` names every point):
  * a pack wave at the governor's hard line, two threads repacking -- a
    collection there yielded the submission lock under the executable's
    `fuse_mu_` and wedged both;
  * the governor's soft-line squeeze, a step's own path;
  * the ingest cadence and a transfer at the hard line (while an execute at
    the same line does collect, once);
  * and, as a control, a training loop.
Every case that meets the cap meets a tenth of Metal's real one, its sizes
scaled with it ("the cap the children meet", below: a process past 65,536
live Metal resources leaves kernel memory behind until a reboot); the
counts in the docstrings are the real cap's, and METALJAX_TEST_BUFFER_CAP=real
runs them there.  At the lowered cap (logs/jax0120/donfollow/p2/r/gc-low-*):
before any fix (no hook) 19 of the 29 fail (merge10 196b3119 with this
tree's loader; logs/jax0120/donfollow/pr3-regression/logs/gc-arms-b.log)
-- every case that meets the cap, including the compile ones,
the execute-only one, and the loader's bound in a forked child; the seven
bound-parsing cases (the worktree's loader), the pack wave, the soft line and
the control pass (at the real cap, 13 of round 2's 16 failed).  On round 1's
fix (FIX1 0d99753c) the locked finalizer cases hang, the unlocked one and
the three loop cases return wrong carries (55 of 300 across command buffers,
299 of 300 in one; 604 of 3000 and 2999 at the real cap), and the
back-to-back case stalls the 10 s bound.  On round 2's (FIX2 2ea14cb1, with
its loader) the twelve added since fail: the own-collection cases stall and
a waiter's call fails, a compile at the cap is INTERNAL, the loader waits a
fixed 10 s (and 10 s in the forked child) and has no parser to call.  On
round 3's (FIX3 ae80e32d) the two added after it fail: eight waiters stall
behind its eight-thread pool, and the blocked compile lowers twice.  On
round 4's (FIX4 c7e74706, with its loader) the three compile cases fail
(logs/jax0120/donfollow/p3/gc-low-FIX4.log): it prints no lowering count,
and from a finalizer of its own thread's collection it lowers again ('a
collection round answered ... lowering again').  Round 0's fix (d383d1fb)
fails the race case, and its no-yield mutant hangs the concurrency case (6
of 6 runs, p3/probe-noyield0.log), and this tree with the yield removed
fails it (the recovery stalls to the bound, then RESOURCE_EXHAUSTED; 10 of
10, p3/probe-noyield5.log; mutants/...-noyield5-2946fd8d).  The
round-0 fix also hung on the pack wave and collected on the soft line, the
ingest cadence and the transfer.
"""

import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

import pytest

_PRELUDE = textwrap.dedent("""
    import gc, json, os, sys, threading, time
    import numpy as np
    import jax, jax.numpy as jnp
    import jax_plugins.metal as loader
    gc.disable()
    dev = jax.devices("metal")[0]
    S = float(os.environ.get("METALJAX_TEST_CAP_SCALE", "1"))

    def sz(n):
        # a size written for Metal's real cap (~499k buffers), at the cap
        # this child meets ("the cap the children meet", test_gc_hook.py)
        return max(1, int(round(n * S)))

    class Holder:
        # a dead model manager: its arrays, and a cycle through itself
        def __init__(self, arrays):
            self.arrays = arrays
            self.me = self

    def rsrc_answers():
        # how many lookups of Metal's cap the interposer answered (None: not
        # loaded) -- "the cap the children meet", test_gc_hook.py
        lib = os.environ.get("DYLD_INSERT_LIBRARIES")
        if not lib:
            return None
        try:
            import ctypes
            return ctypes.c_int.in_dll(
                ctypes.CDLL(lib), "metaljax_test_rsrc_limit_answers").value
        except (OSError, ValueError):
            return None

    def report(**kw):
        kw["hook_calls"] = loader._GC_HOOK_CALLS
        kw["rsrc_answers"] = rsrc_answers()
        print("RESULT " + json.dumps(kw), flush=True)
""")


# --- the cap the children meet ----------------------------------------------
#
# macOS 26.5's GPU driver (IOGPUFamily) keeps part of what a process's Metal
# resources cost once that process has held more than 65,536 of them at once:
# ~188 bytes of wired kernel memory, and a record of a machine-wide pool
# (zprint's iokit.OSSet) per ~250 resources, at that peak -- until a reboot,
# whether the process exits holding them, releases them first, or is killed;
# plain Metal without MLX alike (64,000 leave nothing, 65,535 already do;
# logs/jax0120/donfollow/p2/r/leak{1,2,3,4}.log).  A child at Metal's real
# cap (~499k) leaves ~92 MB wired and ~1,950 records behind, and ~650 such
# children exhaust the pool: every process then gets ~12k buffers before
# newBuffer returns nil, until a reboot (2026-11-07, after two days of these
# suites: 57.6 GiB wired under IOGPUFamily.API, ~1.27M records).  So the
# children meet a cap of `_TEST_CAP` -- MLX's resource limit, which it reads
# from sysctl iogpu.rsrc_limit, answered for the child by an interposer
# (plugin-native/metal/rsrc_limit_interpose.c) -- with every size scaled to
# it by exactly a tenth (`sz` in the prelude): the same crossings, the same
# recoveries, a peak well under 65,536, nothing left behind.  Each cap child
# is checked to have had its lookup answered by the interposer and to have
# met no other cap.  METALJAX_TEST_BUFFER_CAP=real runs them at the real cap,
# with the sizes they were written with (the counts in the docstrings) --
# each such child costs the machine ~92 MB until a reboot.  Without a C
# compiler for the interposer the cap cases skip.
_REAL_CAP = 499_000
_REAL = os.environ.get("METALJAX_TEST_BUFFER_CAP", "") == "real"
_SCALE = 1 if _REAL else 0.1
_TEST_CAP = _REAL_CAP if _REAL else round(_REAL_CAP * _SCALE)
_interposer = []      # [the built dylib's path, or None], once per session


def _sz(n):
    """A size written for the real cap, at the cap the children meet (the
    prelude's `sz`, for the parametrizations)."""
    return max(1, int(round(n * _SCALE)))


_INTERPOSER_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "plugin-native", "metal", "rsrc_limit_interpose.c")


def _interposer_path():
    if not _interposer:
        path = None
        try:
            d = tempfile.mkdtemp(prefix="metaljax-rsrc-limit-")
            atexit.register(shutil.rmtree, d, True)
            out = os.path.join(d, "rsrc_limit.dylib")
            r = subprocess.run(
                ["clang", "-dynamiclib", "-O1", "-o", out, _INTERPOSER_SRC],
                capture_output=True, text=True, timeout=120)
            if r.returncode == 0 and os.path.exists(out):
                path = out
        except (OSError, subprocess.SubprocessError):
            pass
        _interposer.append(path)
    return _interposer[0]


def _cap_env():
    """What a cap case's child runs with: the cap and the sizes' scale."""
    if _REAL:
        return {"METALJAX_TEST_CAP_SCALE": "1"}
    path = _interposer_path()
    if path is None:
        pytest.skip("no C compiler to build " + _INTERPOSER_SRC + ": the "
                    "cap cases run only at a lowered cap (or, at a cost to "
                    "the machine, with METALJAX_TEST_BUFFER_CAP=real)")
    return {"DYLD_INSERT_LIBRARIES": path,
            "METALJAX_TEST_RSRC_LIMIT": str(_TEST_CAP),
            "METALJAX_TEST_CAP_SCALE": str(_SCALE)}


def _gpu_pool_in_use():
    """zprint's in-use count of iokit.OSSet (machine-wide; the pool above),
    or None where it cannot be read."""
    try:
        out = subprocess.run(["zprint", "iokit.OSSet"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 7 and f[0] == "iokit.OSSet":
            try:
                return int(f[6])
            except ValueError:
                return None
    return None


def _degraded(text):
    """Metal refused a new buffer before the live-buffer cap: newBuffer
    returned nil, which is the MACHINE (the pool above exhausted, or real
    memory exhaustion), not a metaljax result."""
    if "[malloc] Unable to allocate" not in text:
        return None
    return ("Metal refused a buffer before the live-buffer cap ('[malloc] "
            "Unable to allocate': newBuffer returned nil) -- the machine's "
            "IOGPU resource pool is exhausted (zprint iokit.OSSet in use: "
            f"{_gpu_pool_in_use()}; ~1.28M is all of it, see 'the cap the "
            "children meet') or memory is; every cap case fails this way "
            "until a reboot")


def _child(body, timeout=240, env=None, log=False, cap=False):
    """Run PRELUDE + body in a fresh interpreter on this process's plugin;
    the RESULT line it printed, as a dict -- and, if asked, everything it
    wrote, in order (the plugin's narration goes to both streams: the
    runtime's to stdout, the executable's to stderr).  A `cap` child meets
    `_TEST_CAP` (above): its lookup of Metal's cap was answered by the
    interposer, and it met no other cap.  At the real cap (the opt-in) the
    number is the machine's, and is not checked."""
    full = dict(os.environ, JAX_PLATFORMS="metal,cpu")
    if cap:
        full.update(_cap_env())
    full.update(env or {})
    try:
        r = subprocess.run([sys.executable, "-c", _PRELUDE + body], env=full,
                           stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT if log else subprocess.PIPE,
                           text=True, timeout=timeout,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
    except subprocess.TimeoutExpired:
        pytest.fail(f"the child did not finish in {timeout} s (a deadlock?)")
    text = r.stdout + (r.stderr or "")
    degraded = _degraded(text)
    if degraded:
        pytest.fail(degraded + "\n" + r.stdout[-1500:])
    if cap and not _REAL:
        met = set(re.findall(r"Resource limit \((\d+)\)", text))
        assert met <= {str(_TEST_CAP)}, (
            f"the child met a cap of {sorted(met)}, not the {_TEST_CAP} it "
            "was given")
    lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    assert r.returncode == 0 and lines, (r.returncode, r.stdout[-3000:],
                                         (r.stderr or "")[-3000:])
    res = json.loads(lines[-1][len("RESULT "):])
    if cap and not _REAL:
        assert (res.get("rsrc_answers") or 0) >= 1, (
            "the interposer did not answer the child's lookup of Metal's cap "
            f"(rsrc_answers={res.get('rsrc_answers')}): it met the real one, "
            "or none", res)
    return (res, r.stdout) if log else res


_SWEEP = textwrap.dedent("""
    N = sz(2000)
    make = jax.jit(lambda b: [b * (i + 1) - i for i in range(N)])
    host = np.arange(8, dtype=np.float32) + 0.5
    base = jax.device_put(host, dev)
    want = np.stack([host * (i + 1) - i for i in range(N)])
    calls, bad, recovered = 0, 0, []
    for k in range(300):            # 1.2 caps' worth made, all dropped dead
        h0 = loader._GC_HOOK_CALLS
        out = make(base)
        Holder(out)
        calls += 1
        if loader._GC_HOOK_CALLS != h0:
            recovered.append(k)     # the call whose evaluation met the cap
        if loader._GC_HOOK_CALLS != h0 or k % 50 == 0:
            got = np.stack([np.asarray(o) for o in out])     # every output
            bad += not np.array_equal(got, want)
        del out
    report(calls=calls, bad=bad, recovered=recovered)
""")


def test_dead_cycles_at_the_buffer_cap_are_collected():
    """600k buffers, every one held by a dead cycle the disabled collector
    never reaches: past ~499k the next execute meets Metal's cap, the
    recovery collects, and the sweep runs on (before the fix: the 250th call
    or so raised RESOURCE_EXHAUSTED).  Every output of the call that met
    the cap -- re-evaluated after a partial eval (`EvalRecovering`) -- is
    checked, not only a sample of calls."""
    res = _child(_SWEEP, cap=True)
    assert res["calls"] == 300
    assert res["hook_calls"] >= 1
    assert res["recovered"], res
    assert res["bad"] == 0, res


_NESTED = textwrap.dedent("""
    N = sz(2000)
    make = jax.jit(lambda b: [b + i for i in range(N)])
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    seen = []

    def inside(x):
        # a paused run's callback that sweeps past the cap itself
        for k in range(300):
            Holder(make(base))
        seen.append(float(np.asarray(make(base)[N - 1])[0]))
        return np.asarray(x) * 2

    f = jax.jit(lambda v: jax.pure_callback(
        inside, jax.ShapeDtypeStruct(v.shape, v.dtype), v) + 1)
    out = np.asarray(f(jax.device_put(np.ones(4, np.float32), dev)))
    report(out=out.tolist(), seen=seen, n=N)
""")


def test_a_recovery_inside_a_host_callback():
    """The cap met by programs a host callback runs: the inner execute's
    recovery collects while the outer run is paused in the callback (the
    callback already yielded the submission lock; the collection yields the
    inner run's), and both runs finish with the right values."""
    res = _child(_NESTED, cap=True)
    assert res["out"] == [3.0] * 4
    assert res["seen"] == [float(res["n"] - 1)]
    assert res["hook_calls"] >= 1


_STRESS = textwrap.dedent("""
    N = sz(1000)
    ITERS = int(os.environ.get("STRESS_ITERS", "960"))
    errors, done = [], {}
    shared = jax.jit(lambda b: [b * 1 + i for i in range(N)])
    host = np.arange(1 << 12, dtype=np.float32)
    small = jax.device_put(host, dev)
    FAN = 32
    fan = jax.jit(lambda b: [b * 1 + i for i in range(FAN)])
    sums = [float((host + np.float32(i)).sum()) for i in range(FAN)]
    stop = threading.Event()

    def worker(k):
        try:
            own = jax.jit(lambda b, k=k: [b + (k * N + i) for i in range(N)])
            base = jax.device_put(np.full(8, float(k), np.float32), dev)
            for it in range(ITERS):
                outs = (own if it % 2 else shared)(base)
                Holder(outs)
                if it % 40 == 0:
                    v = float(np.asarray(outs[-1])[0])
                    want = (k + k * N + N - 1) if it % 2 else (k + N - 1)
                    if v != want:
                        errors.append(f"worker {k}: {v} != {want}")
                del outs
            done[f"worker{k}"] = True
        except BaseException as e:   # noqa
            errors.append(f"worker {k}: {type(e).__name__}: {str(e)[:160]}")

    def reader(r):
        # jaxlib keeps the GIL through the PJRT read, which takes the
        # plugin's submission lock: the ABBA partner of a collection.  One
        # execute makes FAN fresh arrays (a jax.Array keeps its first host
        # copy, and a cached read never reaches the plugin), then FAN reads
        # back to back -- so a reader is almost always in, or about to enter,
        # a read holding the GIL when another thread's recovery begins.
        try:
            n = 0
            while not stop.is_set():
                outs = fan(small)
                for i, o in enumerate(outs):
                    s = float(np.asarray(o).sum())
                    if s != sums[i]:
                        errors.append(f"reader {r}: {s} != {sums[i]}")
                n += 1
            done[f"reader{r}"] = n
        except BaseException as e:   # noqa
            errors.append(f"reader {r}: {type(e).__name__}: {str(e)[:160]}")

    def caller():
        try:
            make = jax.jit(lambda b: [b - i for i in range(N)])
            base = jax.device_put(np.zeros(8, np.float32), dev)

            def inside(x):
                for _ in range(40):
                    Holder(make(base))
                return np.asarray(x) + 1

            f = jax.jit(lambda v: jax.pure_callback(
                inside, jax.ShapeDtypeStruct(v.shape, v.dtype), v))
            for it in range(ITERS // 20):
                got = np.asarray(f(jax.device_put(np.full(4, float(it),
                                                          np.float32), dev)))
                if not np.array_equal(got, np.full(4, it + 1.0)):
                    errors.append(f"caller: {got}")
            done["caller"] = True
        except BaseException as e:   # noqa
            errors.append(f"caller: {type(e).__name__}: {str(e)[:160]}")

    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(3)]
    threads.append(threading.Thread(target=caller))
    readers = [threading.Thread(target=reader, args=(r,)) for r in range(2)]
    for t in readers:
        t.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    for t in readers:
        t.join()
    report(errors=errors[:5], done=sorted(done),
           secs=round(time.monotonic() - t0, 2),
           waits=getattr(loader, "_GC_HOOK_WAITS", None))
""")


def test_the_collection_under_concurrency():
    """~9.6 caps' worth of buffers (4.8M at the real cap) made by four
    threads (three sweeping, one inside host callbacks), all dropped into
    dead cycles, while two more convert fresh arrays to numpy back to back:
    ~9 cap crossings, ~38 collection rounds answered (hook_calls; ~29 of
    them first wait out another thread's collection), on whichever thread
    meets the cap, and
    nothing deadlocks or fails -- the collection yields the submission lock
    that a reader, holding the GIL through its PJRT read, waits on.  A build
    that does not yield it stalls there: until the bound, after which the
    recovery goes on without its collection and the call fails
    RESOURCE_EXHAUSTED (this tree with the yield removed), or for good
    (round 0's noyield mutant, which had no bound: the child's timeout).
    How often a run catches that is the chance that SOME recovery begins
    while a reader holds the GIL into a read.  The first design (one reader
    alternating one execute and one read, ~2.4 caps: two recoveries) caught
    round 0's mutant in 3 of 6 runs (logs/jax0120/donfollow/pr2-regression/
    noyield5.log) and this tree's in 2 of 10 (p3/concold-noyield5.log).
    Readers that read FAN fresh arrays per execute catch this tree's in 10
    of 10 (p3/probe-noyield5.log; 2 of 2 at the real cap,
    p3/probe-noyield5-real.log) -- 6 of 6 even at the first design's sweep
    (STRESS_ITERS=240, p3/probe-noyield5-240.log) -- and round 0's in 6 of
    6 (p3/probe-noyield0.log); the four-times sweep (STRESS_ITERS, 960) is
    margin.  The fixed build passed 10 of 10 (p3/probe-p3a-10.log)."""
    res = _child(_STRESS, timeout=600 if _REAL else 120, cap=True)
    assert res["errors"] == [], res
    assert res["done"] == ["caller", "reader0", "reader1", "worker0",
                           "worker1", "worker2"], res
    assert res["hook_calls"] >= 4, res


_RACE = textwrap.dedent("""
    N = sz(2000)
    make = jax.jit(lambda b: [b + i for i in range(N)])
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    first = make(base)
    want = float(np.asarray(first[N - 1])[0])
    del first
    for k in range(245):            # 98% of the cap held by dead cycles
        Holder(make(base))

    started = threading.Event()

    class Slow:
        # garbage whose finalizers make thread A's collection last ~1.5 s.
        # CPython finalizes ALL of a collection's garbage before it clears
        # any cycle, so the dead Holders' arrays are freed at its very end.
        def __init__(self):
            self.me = self

        def __del__(self):
            started.set()
            time.sleep(0.0005)

    for _ in range(3000):
        Slow()
    res = {}

    def a():
        t0 = time.monotonic()
        res["a_found"] = gc.collect()
        res["a_s"] = round(time.monotonic() - t0, 2)

    def b():
        # meets the cap while A is collecting: its recovery's own collection
        # is a no-op (CPython hands a second thread's gc.collect() 0 at once)
        started.wait(60)
        res["b_while_a"] = "a_s" not in res
        try:
            keep = [make(base) for _ in range(12)]   # +5% live: the cap
            res["b_value"] = float(np.asarray(keep[-1][N - 1])[0])
        except Exception as e:   # noqa
            res["b_error"] = str(e).splitlines()[0][:200]

    ta = threading.Thread(target=a)
    tb = threading.Thread(target=b)
    ta.start()
    tb.start()
    ta.join()
    tb.join()
    report(want=want, waits=getattr(loader, "_GC_HOOK_WAITS", None), **res)
""")


def test_a_recovery_waits_for_another_threads_collection():
    """Thread A collects 490k buffers' worth of dead cycles slowly (their
    arrays are freed at the END of its collection); thread B meets the cap
    meanwhile.  CPython runs one collection at a time and hands B's
    `gc.collect()` 0 at once, so a recovery that went on would clear and
    retry before anything was freed -- and fail (the earlier fix's hook did:
    2 of 25 concurrency stress runs).  B's recovery waits for A's collection,
    collects after it, and B's calls succeed."""
    res = _child(_RACE, cap=True)
    assert res["b_while_a"], res
    assert "b_error" not in res, res
    assert res["b_value"] == res["want"]
    assert res["a_found"] > 0
    assert res["waits"] >= 1


_FINALIZER_LOCK = textwrap.dedent("""
    import os
    SHAPE, LOCKED = __SHAPE__, __LOCKED__
    N = sz(2000)
    make = jax.jit(lambda b: [b + i for i in range(N)])
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    L = threading.Lock()
    fins = [0]

    class Pooled:
        # a dead resource-pool object whose finalizer takes a lock
        def __init__(self, arrays):
            self.arrays = arrays
            self.me = self

        def __del__(self):
            if LOCKED:
                with L:
                    fins[0] += 1
            else:
                fins[0] += 1

    if SHAPE == "loop":
        # warm, compiled and proven: the cap is met inside a data-dependent
        # while loop (control.cc), with the program's run lock held
        K = sz(3000)
        P = jax.jit(lambda b, lim: jax.lax.while_loop(
            lambda c: c[0][0] < lim, lambda c: [x + 1 for x in c],
            [b + k for k in range(K)]))
        lims = [jax.device_put(np.float32(v), dev) for v in (4.0, 1.0)]
        w = P(base, lims[1])
        del w
        calls = {"a": lambda: P(base, lims[0]), "b": lambda: P(base, lims[1])}
        wants = {"a": K + 3.0, "b": K + 0.0}
        holders = 246
        for _ in range(holders):        # ~98.6% of the cap, in dead cycles
            Pooled(make(base))
    else:
        # an AOT executable's FIRST call: the cap is met proving its compiled
        # graph (program.cc `run_recovering`)
        holders = 247
        for _ in range(holders):        # ~99% of the cap, in dead cycles
            Pooled(make(base))
        M = sz(6000)
        P = jax.jit(lambda b: [b - i for i in range(M)]).lower(
            base).compile()
        calls = {"a": lambda: P(base), "b": lambda: P(base)}
        wants = {"a": 1.0 - M, "b": 1.0 - M}
    res = {}
    a_in = threading.Event()

    def run(tag, which):
        t0 = time.monotonic()
        try:
            out = calls[which]()
            v = float(np.asarray(out[-1])[0])
            res[tag] = "ok" if v == wants[which] else f"wrong {v}"
            del out
        except Exception as e:   # noqa
            res[tag] = "raised " + str(e).splitlines()[0][:120]
        res[tag + "_s"] = round(time.monotonic() - t0, 2)

    def a():
        a_in.set()
        run("a", "a")

    def b():
        # holds the finalizers' lock while it calls the same program
        with L:
            a_in.wait(30)
            time.sleep(0.05)
            run("b", "b")

    tb = threading.Thread(target=b, daemon=True)
    ta = threading.Thread(target=a, daemon=True)
    tb.start()
    time.sleep(0.02)
    ta.start()
    ta.join(40)
    tb.join(10)
    hung = [n for n, t in (("a", ta), ("b", tb)) if t.is_alive()]
    if not hung:
        # the collection the finalizers held up ends once B lets go of L...
        t0 = time.monotonic()
        while fins[0] < holders and time.monotonic() - t0 < 30:
            time.sleep(0.05)
        res["fins_s"] = round(time.monotonic() - t0, 2)
        # ...and the process is whole again: both calls give their values
        run("a_after", "a")
        run("b_after", "b")
    report(hung=hung, fins=fins[0], holders=holders, **res)
    os._exit(0)          # a hung thread would keep the process up
""")


@pytest.mark.parametrize("shape,locked", [("loop", True), ("first", True),
                                          ("loop", False)])
def test_a_finalizer_that_blocks_on_a_waiter(shape, locked):
    """~494k buffers held by dead cycles whose finalizers take a lock L;
    thread A meets Metal's cap in program P (inside a while loop, or proving
    an AOT executable's first call) while thread B holds L and calls P.  A
    collection run on A -- which holds P's run lock -- blocks in the first
    finalizer on L, and B waits for A: both threads hung for good (the
    earlier fix; logs/jax0120/donfollow/review2-semantics/hang*).  The
    collection runs on the plugin's collector thread instead, A waits for it
    at most METALJAX_GC_TIMEOUT_MS and goes on without it, B runs and lets go
    of L, and the collection finishes behind them; afterwards both calls
    work.  The unlocked control collects at A's cap and both succeed."""
    body = _FINALIZER_LOCK.replace("__SHAPE__", repr(shape)).replace(
        "__LOCKED__", repr(locked))
    res, log = _child(body, timeout=180, log=True, cap=True,
                      env={"METALJAX_GC_TIMEOUT_MS": "1500",
                           "METALJAX_DEBUG": "1"})
    assert res["hung"] == [], res
    assert res["fins"] == res["holders"], res
    assert res["a_after"] == "ok" and res["b_after"] == "ok", res
    # during the standoff: a value or the clean RESOURCE_EXHAUSTED -- never
    # a wrong value, and never another error (an INTERNAL "Invalid Resource"
    # is a poisoned command buffer, program.h `retire_failed_eval`)
    for tag in ("a", "b"):
        assert res[tag] == "ok" or res[tag].startswith(
            "raised RESOURCE_EXHAUSTED"), res
    if locked:
        assert "did not finish inside METALJAX_GC_TIMEOUT_MS" in log, \
            log[-3000:]
        assert res["a_s"] < 15, res     # the bound, not a wedge
    else:
        assert res["a"] == "ok" and res["b"] == "ok", res
        assert res["hook_calls"] >= 1
        # the collection freed the cap: the compiled graph is retried, not
        # retired for the life of the process
        assert "compiled native tape failed" not in log, log[-3000:]


_LOOP_AT_CAP = textwrap.dedent("""
    N, K, NQ = sz(2000), sz(3000), sz(500)
    make = jax.jit(lambda b: [b + i for i in range(N)])
    host = np.arange(8, dtype=np.float32)
    base = jax.device_put(host, dev)
    # an eager main whose K carries are LAZY until the loop's first body
    # evaluates them -- the eval that meets the cap
    P = jax.jit(lambda b, lim: jax.lax.while_loop(
        lambda c: c[0][0] < lim, lambda c: [x + 1 for x in c],
        [b + k for k in range(K)]))
    Q = jax.jit(lambda b: [b * 2 + k for k in range(NQ)])
    lims = [jax.device_put(np.float32(v), dev) for v in (1.0, 4.0)]
    w = P(base, lims[0])
    w2 = Q(base)
    del w, w2
    for _ in range(244):            # ~98% of the cap held by dead cycles
        Holder(make(base))
    wantP = np.stack([host + k + 4 for k in range(K)])
    wantQ = np.stack([host * 2 + k for k in range(NQ)])
    res = {}

    def check(tag, f, want):
        try:
            got = np.stack([np.asarray(o) for o in f()])
            res[tag] = int((got != want).any(1).sum())     # wrong outputs
        except Exception as e:   # noqa
            res[tag] = str(e).splitlines()[0][:160]

    check("first", lambda: P(base, lims[1]), wantP)
    res["collected"] = gc.collect()
    check("P", lambda: P(base, lims[1]), wantP)
    check("Q", lambda: Q(base), wantQ)
    report(**res)
""")


# The carries' command-buffer shape as written: the plugin's 800 kernels a
# buffer (metal_client.cc) over 3000 carries -- scaled with them, or a tenth
# of the carries would all land in one buffer, as the second case's do.
_OPS = {"MLX_MAX_OPS_PER_BUFFER": str(_sz(800))}


@pytest.mark.parametrize("env", [
    _OPS, {"MLX_MAX_OPS_PER_BUFFER": "100000"},
    dict(_OPS, METALJAX_GC_TIMEOUT_MS="0")],
    ids=["collect", "one-command-buffer", "no-collection"])
def test_a_retry_at_the_cap_reads_what_the_failed_eval_encoded(env):
    """A while loop meets Metal's cap in its first body eval, which had
    already encoded the loop's lazy carries into the open command buffer.
    The recovery used to clear MLX's cache before that buffer was committed:
    Metal then failed it at execution (InvalidResource), the carries it held
    came back as zeros, and a retry that the collection let succeed returned
    them -- 604 of 3000 outputs wrong (all 2999 in one command buffer); with
    no collection the buffer's failure surfaced as INTERNAL instead of
    RESOURCE_EXHAUSTED (logs/jax0120/donfollow/r2/).  The buffer is committed
    first now: every output right, or a clean RESOURCE_EXHAUSTED -- and the
    next calls right either way."""
    res, log = _child(_LOOP_AT_CAP, env=dict(env, METALJAX_DEBUG="1"),
                      log=True, cap=True)
    assert "Metal buffer limit hit" in log, log[-3000:]    # the cap was met
    if env.get("METALJAX_GC_TIMEOUT_MS") == "0":
        assert isinstance(res["first"], str), res
        assert res["first"].startswith("RESOURCE_EXHAUSTED"), res
        assert res["hook_calls"] == 0
    else:
        assert res["first"] == 0, res
        assert res["hook_calls"] >= 1
    assert res["P"] == 0 and res["Q"] == 0, res


_STARVE = textwrap.dedent("""
    N = sz(2000)
    make = jax.jit(lambda b: [b + i for i in range(N)])
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    w = make(base)
    want = float(np.asarray(w[N - 1])[0])
    del w
    for k in range(245):                # 98% of the cap held by dead cycles
        Holder(make(base))

    class Slow:
        def __init__(self):
            self.me = self

        def __del__(self):
            time.sleep(0.0005)

    stop, started = threading.Event(), threading.Event()
    res = {}

    def c():
        # collects back to back, each ~0.6 s of finalizers that release the
        # GIL; the first frees every dead Holder
        n = 0
        while not stop.is_set():
            for _ in range(1200):
                Slow()
            started.set()
            gc.collect()
            n += 1
        res["c_collections"] = n

    def b():
        started.wait(30)
        time.sleep(0.05)
        t0 = time.monotonic()
        try:
            keep = [make(base) for _ in range(12)]   # +5% live: the cap
            res["b_value"] = float(np.asarray(keep[-1][N - 1])[0])
        except Exception as e:   # noqa
            res["b_error"] = str(e).splitlines()[0][:160]
        res["b_s"] = round(time.monotonic() - t0, 2)
        stop.set()

    tc = threading.Thread(target=c, daemon=True)
    tb = threading.Thread(target=b, daemon=True)
    tc.start()
    tb.start()
    tb.join(60)
    stop.set()
    tc.join(10)
    report(want=want, waits=loader._GC_HOOK_WAITS, **res)
""")


def test_a_recovery_against_back_to_back_collections():
    """Thread C collects back to back (~0.6 s each); thread B meets the cap
    meanwhile.  B's round waits out the collection in progress and is
    answered by the next full one to begin -- seconds at most -- where the
    earlier fix waited for a gap between C's collections and stalled the
    whole 10 s bound (logs/jax0120/donfollow/review2-semantics/starve.py)."""
    res = _child(_STARVE, cap=True)
    assert "b_error" not in res, res
    assert res["b_value"] == res["want"]
    assert res["waits"] >= 1
    assert res["b_s"] < 5, res


_SELF_WAIT = textwrap.dedent("""
    import os
    NB = int(os.environ["WAITERS"])
    N, NO, NI = sz(2000), sz(50), sz(1000)
    make = jax.jit(lambda b: [b + i for i in range(N)])
    # one program per waiter: two threads running ONE program serialize on
    # its run lock, and the second would wait there, not in a round
    others = [jax.jit(lambda b, k=k: [b * 2 - (k * 100 + i) for i in range(NO)])
              for k in range(NB)]
    inner = jax.jit(lambda b: [b - i for i in range(NI)])
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    for f in [make, inner] + others:      # every program compiled up front
        np.asarray(f(base)[0])
    for k in range(245):                    # 98% of the cap, in dead cycles
        Holder(make(base))
    res = {}
    in_collection = threading.Event()

    class Trigger:
        # the first finalizer of the main thread's own collection: it waits
        # until every waiter's round is waiting out that collection, then
        # meets Metal's cap itself -- a request from inside the collection
        # they all wait for, posted while every collector thread so far is
        # busy with theirs
        def __init__(self):
            self.me = self

        def __del__(self):
            in_collection.set()
            t0 = time.monotonic()
            while loader._GC_HOOK_WAITS < NB and time.monotonic() - t0 < 20:
                time.sleep(0.005)
            res["waits_seen"] = loader._GC_HOOK_WAITS
            t1 = time.monotonic()
            try:
                keep = [inner(base) for _ in range(30)]   # +6% live: the cap
                res["a"] = "ok"
                del keep
            except Exception as e:   # noqa
                res["a"] = "raised " + str(e).splitlines()[0][:100]
            res["a_s"] = round(time.monotonic() - t1, 2)

    bres = {}

    def b(k):
        in_collection.wait(30)
        time.sleep(0.02 * k)
        t0 = time.monotonic()
        try:
            keep = [others[k](base) for _ in range(400)]  # meets the cap
            got = np.asarray(keep[-1][NO - 1])
            ok = bool(np.array_equal(
                got, np.arange(8, dtype=np.float32) * 2 - (k * 100 + NO - 1)))
            bres[k] = ["ok" if ok else "WRONG", round(time.monotonic() - t0, 2)]
        except Exception as e:   # noqa
            bres[k] = ["raised " + str(e).splitlines()[0][:120],
                       round(time.monotonic() - t0, 2)]

    Trigger()
    ts = [threading.Thread(target=b, args=(k,), daemon=True)
          for k in range(NB)]
    for t in ts:
        t.start()
    gc.collect()                 # the main thread's own collection
    for t in ts:
        t.join(60)
    report(hung=[k for k, t in enumerate(ts) if t.is_alive()],
           b={str(k): v for k, v in sorted(bres.items())}, **res)
""")


@pytest.mark.parametrize("waiters", [1, 8])
def test_a_recovery_inside_its_own_collection_beside_another_waiter(waiters):
    """Threads B meet Metal's cap while the main thread collects, so each
    B's round waits that collection out; then a finalizer of the main
    thread's own collection meets the cap too.  One collector thread
    answered one request at a time: the main thread's request queued behind
    B's round, which waited for the main thread's collection, which waited
    for the main thread -- both stalled to METALJAX_GC_TIMEOUT_MS, and B's
    call failed after it (FIX2: 4.05 s).  A pool capped at 8 threads did the
    same with 8 waiters (FIX3: 3.86 s, and a waiter failed;
    logs/jax0120/donfollow/pr1-semantics/cap2.log).  Each request has a
    collector call of its own now, however many wait: the main thread's is
    answered at once (no collection can run inside its own), its finalizer's
    call fails cleanly in milliseconds, the collection ends, and every B's
    round collects after it -- every B's call succeeds."""
    res = _child(_SELF_WAIT, cap=True,
                 env={"METALJAX_GC_TIMEOUT_MS": "4000",
                      "WAITERS": str(waiters)})
    assert not res["hung"] and res["waits_seen"] >= waiters, res
    assert res["a"] == "ok" or res["a"].startswith(
        "raised RESOURCE_EXHAUSTED"), res
    assert res["a_s"] < 2, res            # answered at once, not the bound
    assert len(res["b"]) == waiters, res
    for k, (verdict, secs) in res["b"].items():
        assert verdict == "ok", (k, res)
        assert secs < 4, (k, res)


_WAIT_BOUND = textwrap.dedent("""
    import os
    res = {"wait_s": loader._GC_HOOK_WAIT_S}
    # a child forked while another thread is inside a collection (a finalizer
    # that sleeps): CPython keeps that collection marked as running in the
    # child for good, so no hook round can be answered there
    started = threading.Event()

    class Slow:
        def __init__(self):
            self.me = self

        def __del__(self):
            started.set()
            time.sleep(0.002)

    for _ in range(300):
        Slow()
    tc = threading.Thread(target=gc.collect)
    tc.start()
    started.wait(30)
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        t0 = time.monotonic()
        loader._GC_HOOK(12345)           # a round, as the plugin would call it
        os.write(w, json.dumps({"s": round(time.monotonic() - t0, 2),
                                "calls": loader._GC_HOOK_CALLS}).encode())
        os._exit(0)
    os.close(w)
    got = os.read(r, 4096)
    os.waitpid(pid, 0)
    tc.join()
    res["child"] = json.loads(got) if got else None
    report(**res)
""")


@pytest.mark.parametrize("ms,want", [(None, 10.0), ("", 10.0),
                                     ("1500", 1.5), ("0", 0.0),
                                     ("  2500ms", 2.5), ("-3", 0.0),
                                     ("x", 0.0)])
def test_the_loaders_wait_reads_the_bound_as_the_plugin_does(ms, want,
                                                             monkeypatch):
    """METALJAX_GC_TIMEOUT_MS as host.cc `gc_bound_ns` reads it (std::atoll;
    unset or empty: 10 s; not above 0: the collection off)."""
    import jax_plugins.metal as loader
    if ms is None:
        monkeypatch.delenv("METALJAX_GC_TIMEOUT_MS", raising=False)
    else:
        monkeypatch.setenv("METALJAX_GC_TIMEOUT_MS", ms)
    assert loader._gc_timeout_s() == want


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_the_loaders_wait_follows_the_plugins_bound():
    """The loader's own wait for a round is METALJAX_GC_TIMEOUT_MS, read at
    install -- not a fixed 10 s that outlives a lowered bound, during which
    the plugin answers every request with nothing.  And a child forked while
    another thread was inside a collection answers a round at once: CPython
    refuses every collection in that child for good
    (logs/jax0120/donfollow/p1/forkgc.log), and the tracker's stale
    `running` made each round wait the whole bound."""
    res = _child(_WAIT_BOUND, env={"METALJAX_GC_TIMEOUT_MS": "3000"},
                 timeout=120)
    assert res["wait_s"] == 3.0, res
    assert res["child"] is not None, res
    assert res["child"]["s"] < 0.5, res
    assert res["child"]["calls"] == 0, res


_COMPILE_AT_CAP = textwrap.dedent("""
    big = jax.jit(lambda b: [b + i for i in range(sz(2000))])
    mid = jax.jit(lambda b: [b + i for i in range(sz(50))])
    one = jax.jit(lambda b: b + 1)
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    for f in (big, mid, one):
        np.asarray(f(base) if f is one else f(base)[0])
    live = []
    for f in (big, mid, one):          # LIVE arrays, to exactly the cap
        while True:
            try:
                live.append(f(base))
            except Exception as e:   # noqa
                res_fill = str(e).splitlines()[0][:120]
                break
    res = {"fill": res_fill}

    def compile_and_run(tag, fn, want):
        try:
            got = float(np.asarray(jax.jit(fn)(base))[3])
            res[tag] = "ok" if got == want else f"wrong {got}"
        except Exception as e:   # noqa
            res[tag] = "raised " + str(e).splitlines()[0][:160]

    # a new program's lowering allocates (its constants): at the cap
    compile_and_run("live", lambda b: b * 3.5 - 0.25, 3 * 3.5 - 0.25)
    # ...and the same cap held by DEAD cycles, as a sweep's dropped managers
    holders = [Holder(o) for o in live]
    del live, holders
    compile_and_run("dead", lambda b: b * 1.5 + 0.75, 3 * 1.5 + 0.75)
    compile_and_run("after", lambda b: b - 7.25, 3 - 7.25)
    report(**res)
""")


def _cap_compiles(out):
    """What each compile that met the cap did, in order, as the plugin
    counts it (metal_client.cc, under METALJAX_DEBUG): (lowerings, how the
    collection round ended, whether it lowered)."""
    return re.findall(r"compile at Metal's buffer cap: lowerings=(\d+) "
                      r"round=(\S+) result=(\S+)", out)


def test_a_compile_at_the_buffer_cap():
    """Metal's cap met by a compile: every constant a lowering makes is a
    Metal buffer, so a program compiled at the cap fails in its lowering.
    That used to be INTERNAL ('lowering failed: [metal::malloc] Resource
    limit') -- the no-panic contract's clean OOM is RESOURCE_EXHAUSTED -- and
    a compile collected nothing, so a sweep whose crossing landed in a
    per-config compile died with the hook installed
    (logs/jax0120/donfollow/review3-semantics/chaos-*.out).  Now: with the
    cap held by live arrays the compile collects, lowers once more (a
    collection ran; what it freed the compile cannot tell) and fails as
    RESOURCE_EXHAUSTED; held by dead cycles it collects, lowers again and
    runs; and the next programs are right."""
    res, out = _child(_COMPILE_AT_CAP, log=True, cap=True,
                      env={"METALJAX_DEBUG": "1"})
    _at_metals_cap(res)
    assert res["live"].startswith("raised RESOURCE_EXHAUSTED"), res
    assert "lowering failed" in res["live"], res
    assert res["dead"] == "ok", res
    assert res["hook_calls"] >= 1, res
    assert res["after"] == "ok", res
    assert _cap_compiles(out) == [("2", "collected", "failed"),
                                  ("2", "collected", "lowered")], out[-3000:]


def _at_metals_cap(res):
    """A fill of live arrays ends at Metal's cap -- or, on a machine under
    memory pressure, at the governor's ceiling first (which counts the
    machine's wired memory: logs/jax0120/donfollow/p1/set-FIX3.log, 13:06),
    where there is no cap to compile at: skipped, not failed."""
    if "metaljax out of memory" in res["fill"]:
        pytest.skip("the memory governor refused before Metal's buffer cap "
                    "(machine memory, not the cap): " + res["fill"])
    assert res["fill"].startswith("RESOURCE_EXHAUSTED"), res
    assert "Resource limit" in res["fill"], res


_COMPILE_BLOCKED = textwrap.dedent("""
    big = jax.jit(lambda b: [b + i for i in range(sz(2000))])
    mid = jax.jit(lambda b: [b + i for i in range(sz(50))])
    one = jax.jit(lambda b: b + 1)
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    for f in (big, mid, one):
        np.asarray(f(base) if f is one else f(base)[0])
    L = threading.Lock()
    fin_done = threading.Event()

    class Blocker:
        # dead garbage whose finalizer needs the lock the compiling thread
        # holds: the compile's collection cannot finish until it is released
        def __init__(self):
            self.me = self

        def __del__(self):
            with L:
                pass
            fin_done.set()

    live = []
    for f in (big, mid, one):          # LIVE arrays, to exactly the cap
        while True:
            try:
                live.append(f(base))
            except Exception as e:   # noqa
                res_fill = str(e).splitlines()[0][:120]
                break
    res = {"fill": res_fill}
    holders = [Holder(o) for o in live]    # ...then dead cycles
    Blocker()
    del live, holders

    def compile_and_run(tag, fn, want):
        t0 = time.monotonic()
        try:
            got = float(np.asarray(jax.jit(fn)(base))[3])
            res[tag] = "ok" if got == want else f"wrong {got}"
        except Exception as e:   # noqa
            res[tag] = "raised " + str(e).splitlines()[0][:160]
        res[tag + "_s"] = round(time.monotonic() - t0, 2)

    with L:
        compile_and_run("blocked", lambda b: b * 3.5 - 0.25, 3 * 3.5 - 0.25)
    res["fin_done"] = fin_done.wait(30)
    compile_and_run("after", lambda b: b * 1.5 + 0.75, 3 * 1.5 + 0.75)
    compile_and_run("again", lambda b: b - 7.25, 3 - 7.25)
    report(**res)
""")


def test_a_compile_whose_collection_is_blocked():
    """A compile at the cap whose collection cannot finish: the dead cycles'
    finalizer needs a lock the compiling thread holds.  The round times out
    at METALJAX_GC_TIMEOUT_MS and the compile fails RESOURCE_EXHAUSTED --
    without lowering the module a second time: nothing was freed for it
    (the round before this said "collected, cleared the cache, lowering
    again" right after the timeout and lowered again to fail the same way,
    logs/jax0120/donfollow/pr1-semantics/cap2.log).  Once the lock is
    released the collection ends, and the next compiles are right."""
    res, out = _child(_COMPILE_BLOCKED, log=True, cap=True,
                      env={"METALJAX_GC_TIMEOUT_MS": "2000",
                           "METALJAX_DEBUG": "1"})
    _at_metals_cap(res)
    assert res["blocked"].startswith("raised RESOURCE_EXHAUSTED"), res
    assert "lowering failed" in res["blocked"], res
    assert res["blocked_s"] < 5, res
    # one lowering, counted where the lowering is entered (the narration
    # aside: a renamed message must not pass a second lowering)
    # The narration first: an arm without the lowering counter (FIX4 and
    # older) then fails on its real second lowering, not on the missing line.
    assert "cleared the cache, lowering again" not in out, out[-3000:]
    assert _cap_compiles(out) == [("1", "timed-out", "failed")], out[-3000:]
    assert res["fin_done"], res
    assert res["after"] == "ok" and res["again"] == "ok", res


_COMPILE_OWN = textwrap.dedent("""
    big = jax.jit(lambda b: [b + i for i in range(sz(2000))])
    mid = jax.jit(lambda b: [b + i for i in range(sz(50))])
    one = jax.jit(lambda b: b + 1)
    base = jax.device_put(np.arange(8, dtype=np.float32), dev)
    for f in (big, mid, one):
        np.asarray(f(base) if f is one else f(base)[0])
    live = []
    for f in (big, mid, one):          # LIVE arrays, to exactly the cap
        while True:
            try:
                live.append(f(base))
            except Exception as e:   # noqa
                res_fill = str(e).splitlines()[0][:120]
                break
    res = {"fill": res_fill}

    class Trigger:
        # garbage whose finalizer compiles: CPython runs every finalizer of
        # a collection before it frees any cycle, so this compile meets the
        # cap that the collection running it is about to free
        def __init__(self):
            self.me = self

        def __del__(self):
            try:
                f = jax.jit(lambda b: b * 3.5 - 0.25)
                got = float(np.asarray(f(base))[3])
                res["fin"] = "ok" if got == 3 * 3.5 - 0.25 else f"wrong {got}"
            except Exception as e:   # noqa
                res["fin"] = "raised " + str(e).splitlines()[0][:160]

    holders = [Holder(o) for o in live]    # ...then dead cycles
    del live, holders
    Trigger()
    res["found"] = gc.collect()            # THIS thread's own collection
    got = float(np.asarray(jax.jit(lambda b: b - 7.25)(base))[3])
    res["after"] = "ok" if got == 3 - 7.25 else f"wrong {got}"
    report(**res)
""")


def test_a_compile_inside_its_own_threads_collection():
    """A compile at the cap from a finalizer of its own thread's collection
    (an explicit gc.collect(), or an automatic one): the dead cycles that
    hold the cap are freed only once that collection -- which runs the
    finalizer -- ends, so the round can collect nothing for it, and the hook
    answers it at once without a collection.  The compile fails
    RESOURCE_EXHAUSTED after ONE lowering.  The round before this took any
    answer for a collection and lowered the module a second time to fail the
    same way (logs/jax0120/donfollow/pr2-semantics/battery1.log,
    pb_owncompile: 'a collection round answered ... lowering again').  The
    collection then ends, and the next compile is right."""
    res, out = _child(_COMPILE_OWN, log=True, cap=True,
                      env={"METALJAX_DEBUG": "1"})
    _at_metals_cap(res)
    assert res["fin"].startswith("raised RESOURCE_EXHAUSTED"), res
    assert "lowering failed" in res["fin"], res
    assert "cleared the cache, lowering again" not in out, out[-3000:]
    assert _cap_compiles(out) == [("1", "declined", "failed")], out[-3000:]
    assert res["found"] > 0, res
    assert res["after"] == "ok", res


_COPYAPART = textwrap.dedent("""
    K = sz(1000)
    f = jax.jit(lambda b: [(b + 1.0)[i:i + 8] for i in range(K)])
    b = jax.device_put(np.arange(K + 8, dtype=np.float32), dev)
    want = np.arange(K + 8, dtype=np.float32) + 1
    full = np.stack([want[i:i + 8] for i in range(K)])
    bad, recovered = 0, []
    for k in range(700):
        h0 = loader._GC_HOOK_CALLS
        out = f(b)    # ~7/8 of its K overlapping outputs are copied apart
        if loader._GC_HOOK_CALLS != h0:
            # the call whose copies met the cap: every output, as rebuilt
            # from the same sources by the rung
            recovered.append(k)
            bad += not np.array_equal(
                np.stack([np.asarray(o) for o in out]), full)
        elif k % 25 == 0:
            for i in (0, K // 2, K - 1):
                bad += not np.array_equal(np.asarray(out[i]), want[i:i + 8])
        Holder(out)
        del out
    report(calls=700, bad=bad, recovered=recovered)
""")


def test_the_dealias_copies_at_the_buffer_cap():
    """1,000 overlapping views of one intermediate: RunOnce copies ~875 of
    them apart per call (`DealiasOutputs` -> `CopyApart`), so nearly every
    buffer the sweep makes is one of those copies, and the cap is met
    there.  Its rung collects, clears and copies again from the same
    sources (before the fix the 569th call raised RESOURCE_EXHAUSTED), and
    says so under METALJAX_DEBUG."""
    res, err = _child(_COPYAPART, env={"METALJAX_DEBUG": "1"}, log=True,
                      cap=True)
    assert res["calls"] == 700 and res["bad"] == 0, res
    assert res["hook_calls"] >= 1 and res["recovered"], res
    assert "Metal buffer limit hit copying outputs apart" in err
    assert "limit_retries=1" in err


_PACK = textwrap.dedent("""
    import ctypes, os

    class RUsage(ctypes.Structure):      # struct rusage_info_v2, whole
        _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
            (n, ctypes.c_uint64) for n in (
                "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups",
                "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
                "ri_resident_size", "ri_phys_footprint",
                "ri_proc_start_abstime", "ri_proc_exit_abstime",
                "ri_child_user_time", "ri_child_system_time",
                "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
                "ri_child_pageins", "ri_child_elapsed_abstime",
                "ri_diskio_bytesread", "ri_diskio_byteswritten")]

    libc = ctypes.CDLL(None)

    def footprint():
        ru = RUsage()
        assert libc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(ru)) == 0
        return ru.ri_phys_footprint

    budget = int(os.environ["METALJAX_MEM_BUDGET_MB"]) << 20
    K, N = 2048, 7680            # two 60 MB f32 members: a 120 MB pack
    rng = np.random.RandomState(0)
    x = jax.device_put(rng.standard_normal((1, K)).astype(np.float32), dev)
    host_b = (rng.standard_normal((K, N)) * 0.02).astype(np.float32)
    host_a = (rng.standard_normal((K, N)) * 0.02).astype(np.float32)
    # a heap whose collection takes tens of ms: the window a yield opens
    ballast = [(i, str(i)) for i in range(1_500_000)]
    f = jax.jit(lambda x, wb, wa: (x @ wb, x @ wa))
    wb0, wa0 = jax.device_put(host_b, dev), jax.device_put(host_a, dev)
    np.asarray(f(x, wb0, wa0)[0][:, :2])      # the first pack
    del wb0, wa0
    wb1, wa1 = jax.device_put(host_b, dev), jax.device_put(host_a, dev)
    fillers = []
    for _ in range(16):          # 60 MB under the budget: the pack crosses it
        room = budget - footprint() - (60 << 20)
        if abs(room) < (8 << 20):
            break
        if room > 0:
            n = int(min(room, 1 << 30)) // 4
            fillers.append(jax.jit(lambda: jnp.ones((n,), jnp.float32))())
            np.asarray(fillers[-1][:1])
        elif fillers:
            fillers.pop()
            jax.jit(lambda: jnp.zeros((1,)))()
        else:
            break
    headroom = (budget - footprint()) >> 20
    print("THREADS", flush=True)
    res = {}
    bar = threading.Barrier(2)

    def run(tag):
        bar.wait()
        try:
            out = f(x, wb1, wa1)      # new weights: a repack, at the line
            np.asarray(out[0][:, :2])
            res[tag] = "ok"
        except Exception as e:   # noqa
            res[tag] = "raised " + str(e).splitlines()[0][:80]

    ts = [threading.Thread(target=run, args=(t,), daemon=True) for t in "AB"]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    report(hung=sum(t.is_alive() for t in ts), res=res, headroom_mb=headroom)
    os._exit(0)                  # a hung thread would keep the process up
""")


def test_two_threads_repacking_at_the_hard_line():
    """Two threads call a projection-pack program with new weights while
    the process sits 60 MB under METALJAX_MEM_BUDGET_MB: one repacks inside
    `Tape` (holding the executable's `fuse_mu_`), its pack copy reaches the
    governor's hard line, the other waits.  The earlier fix collected there,
    yielding the submission lock: the waiter took it, blocked on `fuse_mu_`
    while holding it, and the first could never take it back -- both
    threads hung (logs/jax0120/donfollow/review1-semantics/dl-FIX*).  A pack
    wave is no collection point, and both calls finish."""
    env = {"METALJAX_MEM_BUDGET_MB": "3000", "METALJAX_MEM_FREE_FLOOR_MB": "0",
           "METALJAX_MEM_SYS_MB": "0", "METALJAX_MEM_STALL_MS": "200",
           "METALJAX_MEMDBG": "1", "METALJAX_DEBUG": "1"}
    res, err = _child(_PACK, env=env, log=True, timeout=240)
    assert res["hung"] == 0, res
    assert set(res["res"]) == {"A", "B"}, res
    tail = err[err.index("THREADS"):]
    assert "repacking" in tail, tail[-3000:]
    assert "hard line" in tail[tail.index("repacking"):], tail[-3000:]


_SQUEEZE = textwrap.dedent("""
    gc.enable()
    ballast = [(i, str(i)) for i in range(300_000)]
    w = jax.device_put(np.full((256, 256), 0.01, np.float32), dev)
    step = jax.jit(lambda x, w: jnp.tanh(x @ w))
    x = jax.device_put(np.ones((1, 256), np.float32), dev)
    x = step(x, w)
    np.asarray(x)
    c0 = loader._GC_HOOK_CALLS
    t0 = time.monotonic()
    n = 0
    while time.monotonic() - t0 < 1.5:
        x = step(x, w)
        n += 1
    np.asarray(x)
    report(steps=n, during=loader._GC_HOOK_CALLS - c0)
""")


def test_the_soft_line_never_collects():
    """A decode-like loop under the governor's soft-line squeeze (forced
    with an impossible free floor): every admit lands in the ladder, which
    reclaims MLX's pool every 250 ms -- and runs no Python collection there,
    which cost such a loop 8% per step (the earlier fix collected at every
    such reclaim)."""
    env = {"METALJAX_MEM_FREE_FLOOR_MB": "100000000", "METALJAX_MEM_SYS_MB": "0",
           "METALJAX_MEMDBG": "1"}
    res, err = _child(_SQUEEZE, env=env, log=True)
    assert "reclaimed: squeeze" in err
    assert res["steps"] > 100
    assert res["during"] == 0


_LINES = textwrap.dedent("""
    gc.enable()
    keep = jax.device_put(np.ones(1024, np.float32), dev)
    double = jax.jit(lambda a: a * 2)
    np.asarray(double(keep))
    calls = lambda: loader._GC_HOOK_CALLS
    out = {}
    c = calls()
    print("INGEST-BEGIN", flush=True)
    for _ in range(64):        # METALJAX_INGEST_CLEAR_MB=1: 64 cadence clears
        np.asarray(jax.device_put(np.ones(1 << 18, np.float32), dev)[:1])
    print("INGEST-END", flush=True)
    out["ingest"] = calls() - c
    import mmap
    hog = mmap.mmap(-1, 3 << 30)           # 3 GB of this process: past budget
    view = np.frombuffer(hog, np.uint8)
    view[::16384] = 1                      # resident, page by page
    del view
    time.sleep(0.1)                        # ...and past the governor's sample
    c = calls()
    try:
        jax.device_put(np.ones(1024, np.float32), dev)
        out["put"] = "ok"
    except Exception as e:   # noqa
        out["put"] = str(e).split(":")[0]
    out["put_calls"] = calls() - c
    c = calls()
    try:
        np.asarray(double(keep))
        out["run"] = "ok"
    except Exception as e:   # noqa
        out["run"] = str(e).split(":")[0]
    out["run_calls"] = calls() - c
    hog.close()                            # unmapped: back under the budget
    time.sleep(0.1)
    out["after"] = float(np.asarray(double(keep))[0])
    report(**out)
""")


def test_only_an_execute_collects():
    """Where the hook runs, from the other side: the ingest cadence (fired 64
    times at METALJAX_INGEST_CLEAR_MB=1) and a transfer refused at the
    budget's hard line run no collection -- a transfer's own path, and
    state a yield would hand away -- while an execute refused at the same
    line collects first (once: the hard line collects at most once a
    second).  The earlier fix collected at the cadence and the transfer
    too."""
    env = {"METALJAX_INGEST_CLEAR_MB": "1", "METALJAX_MEM_BUDGET_MB": "2500",
           "METALJAX_MEM_FREE_FLOOR_MB": "0", "METALJAX_MEM_SYS_MB": "0",
           "METALJAX_MEM_STALL_MS": "100", "METALJAX_MEMDBG": "1"}
    res, log = _child(_LINES, env=env, log=True)
    ingest = log[log.index("INGEST-BEGIN"):log.index("INGEST-END")]
    assert ingest.count("ingest clear #") >= 60, ingest[-2000:]   # it fired
    assert res["ingest"] == 0, res
    assert res["put"] == "RESOURCE_EXHAUSTED" and res["put_calls"] == 0, res
    assert res["run"] == "RESOURCE_EXHAUSTED" and res["run_calls"] == 1, res
    assert res["after"] == 2.0


_TRAIN = textwrap.dedent("""
    gc.enable()
    key = jax.random.PRNGKey(0)
    w1 = jax.random.normal(key, (64, 128)) * 0.1
    w2 = jax.random.normal(key, (128, 10)) * 0.1
    params = jax.device_put((w1, w2), dev)
    opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    x = jax.device_put(np.random.default_rng(0).normal(
        size=(32, 64)).astype(np.float32), dev)
    y = jax.device_put(np.arange(32) % 10, dev)

    def loss(p, x, y):
        h = jnp.tanh(x @ p[0])
        logits = h @ p[1]
        return -jnp.mean(jax.nn.log_softmax(logits)[jnp.arange(32), y])

    @jax.jit
    def step(p, m, x, y):
        l, g = jax.value_and_grad(loss)(p, x, y)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + b, m, g)
        p = jax.tree_util.tree_map(lambda a, b: a - 0.01 * b, p, m)
        return p, m, l

    step = jax.jit(step, donate_argnums=(0, 1))
    for i in range(300):
        params, opt, l = step(params, opt, x, y)
    report(loss=float(l))
""")


def test_a_training_loop_never_runs_the_hook():
    """Control: the hook is a recovery path's, never a step's -- 300
    donated training steps ask for no collection."""
    res = _child(_TRAIN)
    assert res["hook_calls"] == 0
    assert res["loss"] < 2.5
