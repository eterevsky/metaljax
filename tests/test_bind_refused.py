"""A thread's first entry, refused a command queue: RESOURCE_EXHAUSTED.

Every PJRT entry point binds the calling thread to an MLX stream of its own
on its first arrival (plugin-native/metal/metal_stream.h `BindThread`), and
the stream's encoder asks Metal for a command queue; MLX throws
`[metal::CommandEncoder] Failed to make new command queue.` when Metal
answers nil.  Thrown out of the entry point, that crossed the PJRT C API,
which does not catch: in jax a bare RuntimeError, in another embedder
std::terminate.  Nothing has made queue creation fail for real
(notes/bindthread-race-2026-11.md, "Thread churn"), so here, in a child, the
interposer of tests/test_gc_hook.py refuses it (`metaljax_test_refuse_queue`;
no cap is lowered and nothing is filled).  Pinned, on a fresh
`threading.Thread` while the main thread, bound before, keeps working:
  * a `jax.device_put`, a jit call (compiled on the main thread), a host
    read (`np.asarray` of the main thread's array) and a compile (a program
    compiled on the worker itself) each raise jax's error -- its runtime
    error, and for the jit call the ValueError its C++ dispatch raises for
    any failed execute -- RESOURCE_EXHAUSTED by name, each having asked
    Metal for exactly one queue;
  * with queues allowed again, the SAME thread's next entries bind and
    return right values (the compile compiles and runs right): a refused
    bind is not sticky.
Before the fix (frozen-putcatch-FIX2-78589fb1): MLX's bare text, `[metal::
CommandEncoder] Failed to make new command queue.`, as a RuntimeError (the
transfer, the read) or a ValueError (the jit call), with no status
(logs/jax0120/putcatch/bind/).  The compile, before CompileAndLoad bound
first (frozen-j012-putcatch-MECH-4a948c24): INTERNAL ("metaljax-native:
lowering failed: [metal::CommandEncoder] Failed to make new command
queue."), two queues asked (logs/jax0120/putcatch/rebase/).

The same class of refusal met by a BOUND thread: Metal refusing the shared
event MLX makes for every eval (`metaljax_test_refuse_event`; MLX throws
`[Event::Event] Failed to create Metal shared event.`).  A jit call, a device
copy and a compile, on the main thread and on a fresh one, raise jax's error,
RESOURCE_EXHAUSTED by name (before: INTERNAL); events allowed again, the
next call is right.
"""

import textwrap

import pytest

from test_gc_hook import _child, _interposer_path

_BIND_REFUSED = textwrap.dedent("""
    import ctypes
    lib = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"])
    refuse = lib.metaljax_test_refuse_queue
    refused = ctypes.c_int.in_dll(lib, "metaljax_test_queue_refused")
    host = np.arange(64, dtype=np.float32)
    f = jax.jit(lambda x: x * 2 + 1)
    on_main = jax.device_put(host, dev)
    warm = np.asarray(f(on_main))                  # main bound, f compiled

    def attempt(fn):
        try:
            return fn(), None
        except Exception as e:
            return None, {"type": type(e).__name__,
                          "mro": [c.__name__ for c in type(e).__mro__],
                          "text": str(e)[:400]}

    # The host read retries on ANOTHER array: jax keeps an array's host copy
    # once asked for it (its future, failed or not), so re-reading the
    # refused one raises the same error however the plugin answers now.
    readable = [on_main, jax.device_put(host, dev)]   # neither read before
    # The compile: a program no thread has compiled (a fresh function each
    # time, so jax's caches cannot answer it), compiled on the worker and
    # then run there.
    def compile_and_run():
        g = jax.jit(lambda t: t * 3 - 1).lower(on_main).compile()
        return np.asarray(g(on_main))

    entries = {
        "put": lambda: np.asarray(jax.device_put(host, dev)),
        "jit": lambda: np.asarray(f(on_main)),
        "read": lambda: np.asarray(readable.pop(0)),
        "compile": compile_and_run,
    }
    want = {"put": host, "read": host, "jit": host * 2 + 1,
            "compile": host * 3 - 1}
    out = {"refused": {}, "retried": {}, "queues": {}}
    go = threading.Event()
    done_first = threading.Event()

    def worker():
        for k, fn in entries.items():
            n = refused.value
            out["refused"][k] = attempt(fn)[1]
            out["queues"][k] = refused.value - n
        done_first.set()
        go.wait()
        for k, fn in entries.items():
            v, err = attempt(fn)
            out["retried"][k] = (err if err is not None else
                                 bool(np.array_equal(v, want[k])))

    swapped = refuse(1)
    n0 = refused.value
    t = threading.Thread(target=worker)
    t.start()
    done_first.wait(120)
    queues = refused.value - n0
    main_while = bool(np.array_equal(np.asarray(f(jax.device_put(host, dev))),
                                     host * 2 + 1))
    refuse(0)
    go.set()
    t.join(120)
    reread = attempt(lambda: np.asarray(on_main))[1]   # jax's kept copy
    report(swapped=swapped, queues=queues, main_while=main_while,
           reread=reread and reread["text"][:120], refused=out["refused"],
           retried=out["retried"], out_queues=out["queues"])
""")


def test_a_refused_first_bind_is_resource_exhausted():
    """A fresh thread's device_put, jit call, host read and compile, Metal
    refusing it a command queue: jax's runtime error, RESOURCE_EXHAUSTED by
    name, one queue asked each (before the fix: a bare RuntimeError with
    MLX's text; the compile INTERNAL after two queues); the main thread works
    meanwhile; queues allowed again, the same thread's retries are right."""
    path = _interposer_path()
    if path is None:
        pytest.skip("no C compiler to build the interposer")
    res = _child(_BIND_REFUSED, env={"DYLD_INSERT_LIBRARIES": path})
    print(res)
    assert res["swapped"] == 0, res        # the interposer's switch took
    assert res["queues"] >= 1, res         # MLX really asked Metal for one
    # ...and ONE per refused entry: the bind's, nothing after it (before the
    # compile bound first, its lowering asked for two: MLX's lazily made
    # default stream, then a retire's synchronize making another).
    for k, n in res["out_queues"].items():
        assert n == 1, (k, n, res)
    assert res["main_while"], res
    for k, err in res["refused"].items():
        assert err is not None, (k, res)
        # The jit call's error is jax's C++ dispatch path's, which raises
        # every failed execute's status as a ValueError (jaxlib pjit.cc
        # PjitFunction_tp_vectorcall); the status text is what tells the
        # two plugins apart there.
        jax_error = (["ValueError"] if k == "jit" else
                     ["JaxRuntimeError", "XlaRuntimeError"])
        assert any(c in err["mro"] for c in jax_error), (
            f"{k}: a {err['type']} escaped, not jax's error: {err['text']}")
        assert err["text"].startswith("RESOURCE_EXHAUSTED"), (k, err)
        assert "Failed to make new command queue" in err["text"], (k, err)
    for k, ok in res["retried"].items():
        assert ok is True, (k, ok, res)


_EVENT_REFUSED = textwrap.dedent("""
    import ctypes
    from jax.sharding import SingleDeviceSharding
    lib = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"])
    refuse = lib.metaljax_test_refuse_event
    refused = ctypes.c_int.in_dll(lib, "metaljax_test_event_refused")
    host = np.arange(64, dtype=np.float32)
    f = jax.jit(lambda x: x * 2 + 1)
    on_main = jax.device_put(host, dev)
    warm = np.asarray(f(on_main))                  # main bound, f compiled

    def attempt(fn):
        try:
            return fn(), None
        except Exception as e:
            return None, {"type": type(e).__name__,
                          "mro": [c.__name__ for c in type(e).__mro__],
                          "text": str(e)[:400]}

    # Reads go to arrays never read before (jax keeps a host copy, failed or
    # not); compiles are of programs no thread compiled (a constant of their
    # own), so each one lowers.
    readable = [jax.device_put(host, dev) for _ in range(4)]
    K = [0]

    def compile_and_run():
        K[0] += 1
        k = float(K[0])
        g = jax.jit(lambda t: t * 3 - k + jnp.arange(64.0)).lower(
            on_main).compile()
        return np.asarray(g(on_main)), host * 4 - k

    entries = {
        "put": lambda: (np.asarray(jax.device_put(host, dev)), host),
        "jit": lambda: (np.asarray(f(on_main)), host * 2 + 1),
        "read": lambda: (np.asarray(readable.pop(0)), host),
        "copy": lambda: (np.asarray(jax.device_put(on_main, dev,
                                                   may_alias=False)), host),
        "copy_pinned": lambda: (np.asarray(jax.device_put(
            on_main, SingleDeviceSharding(dev, memory_kind="pinned_host"))),
            host),
        "compile": compile_and_run,
    }

    def one(fn, gate=None):
        n = refused.value
        refuse(1)
        v, err = attempt(fn)
        events = refused.value - n
        if gate is None:
            refuse(0)
        else:
            gate()
        v2, err2 = attempt(fn)
        right = err2 if err2 is not None else bool(
            np.array_equal(v2[0], v2[1]))
        first = err if err is not None else bool(np.array_equal(v[0], v[1]))
        return {"first": first, "events": events, "retried": right}

    swapped = refuse(0)
    out = {"main": {}, "fresh": {}}
    for k, fn in entries.items():
        out["main"][k] = one(fn)
    for k, fn in entries.items():
        # A fresh thread per entry: refused, then -- events allowed by the
        # MAIN thread -- the same thread's retry.
        box = {}
        allowed = threading.Event()
        released = threading.Event()

        def gate():
            released.set()
            allowed.wait(60)

        t = threading.Thread(target=lambda: box.update(one(fn, gate)))
        t.start()
        released.wait(60)
        refuse(0)
        allowed.set()
        t.join(120)
        out["fresh"][k] = box
    report(swapped=swapped, out=out, total=refused.value)
""")

# The entries that evaluate (and so make MLX's per-eval event) and must be
# refused; the rest evaluate nothing and must either work or be refused the
# same way.
_EVALUATES = ("jit", "copy", "copy_pinned", "compile")


def test_a_refused_event_is_resource_exhausted():
    """Metal refusing a shared event -- the object MLX makes for EVERY eval
    (mlx/transforms.cpp eval_impl), "[Event::Event] Failed to create Metal
    shared event." -- on the main (bound) thread and on a fresh one: a jit
    call, a device copy (also to pinned host memory) and a compile raise
    jax's error, RESOURCE_EXHAUSTED by name, naming the event (before:
    INTERNAL, on merge17 and on frozen-j012-putcatch-C1-0d61b822 alike,
    one event asked each; logs/jax0120/putcatch/rebase/r2/evidence/
    pytest-new-{BEFORE,C1}.log); a transfer and a host read
    evaluate nothing and work or are refused the same way; events allowed
    again, the same thread's next call is right."""
    path = _interposer_path()
    if path is None:
        pytest.skip("no C compiler to build the interposer")
    res = _child(_EVENT_REFUSED, env={"DYLD_INSERT_LIBRARIES": path})
    print(res)
    assert res["swapped"] == 0, res        # the interposer's switch took
    for where in ("main", "fresh"):
        for k, r in res["out"][where].items():
            assert r, (where, k, res)          # the thread finished
            first = r["first"]
            if k in _EVALUATES:
                assert isinstance(first, dict), (where, k, r)
                assert r["events"] >= 1, (where, k, r)
            if isinstance(first, dict):
                jax_error = (["ValueError"] if k == "jit" else
                             ["JaxRuntimeError", "XlaRuntimeError"])
                assert any(c in first["mro"] for c in jax_error), (
                    f"{where} {k}: a {first['type']} escaped, not jax's "
                    f"error: {first['text']}")
                assert first["text"].startswith("RESOURCE_EXHAUSTED"), (
                    where, k, first)
                assert "Failed to create Metal shared event" in first["text"], (
                    where, k, first)
            else:
                assert first is True, (where, k, r)
            assert r["retried"] is True, (where, k, r)
