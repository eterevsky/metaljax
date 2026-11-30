"""pytest plugin for scripts/run_jax_tests.py's RUN-ANYWAY pass.

Loaded with `-p mj_run_anyway` (from this directory, put at the END of
PYTHONPATH like mj_outcomes) only by the runner's second pass over a test
file, never by the normal pass.  $MJ_RUN_ANYWAY_SPEC names a json file
written by the runner:

    {"tests_dir": "<abs>/jax-v<pin>/tests",
     "ids": {"<checkout>/tests/<file>.py::Class::test": [["<file>.py", 123], ...]},
     "probe": true}

-- the listed ids of THIS file (notes/data/pinned-<pin>-run-anyway.txt) and,
per id, the upstream device gate(s) it bypasses, as (file relative to the
tests tree, line).  The plugin

  1. SELECTS exactly the listed ids (pytest_collection_modifyitems; every
     other collected item is deselected, so a stale id costs only itself:
     pytest would refuse the whole command line for a node id that does not
     exist);
  2. ADMITS the listed gate and nothing else.  The lever is
     jax._src.test_util.test_device_matches, replaced after collection (the
     test module has imported test_util by then; importing it earlier would
     bind sys.stdout before pytest's capture, which test_util's
     capture_stdout relies on).  The replacement answers truthfully EXCEPT
     when all of these hold:
       * the running test is a listed id (pytest_runtest_protocol);
       * the truthful answer is False;
       * the call site is one of that id's listed gates:
           - a decorator gate: the call comes from the predicate of
             jtu.run_on_devices (`run_on_devices.<locals>.<lambda>` in
             test_util.py), through _device_filter's wrapper, the listed
             line lies within the decorator lines of the function that
             wrapper decorates, AND the predicate's own device list (the
             argument it passes) equals the device names on the listed
             line, no other run_on_devices line of that block carrying the
             same list, and no earlier admission of the same listed site
             still active in this test (its _device_filter wrapper on the
             stack: a nested second gate, e.g. an alias, is refused with
             "listed site already admitted (an admission still active)";
             a sequential re-evaluation, a wrapper calling the test twice,
             is admitted again) -- so each admission is tied to the listed
             decorator itself;
           - an in-body gate (`if not jtu.test_device_matches([...]):
             self.skipTest(...)` in setUp or the test): the caller frame's
             file and current line are the listed file:line.
     So upstream's gate admits this backend for that id only, and every
     OTHER device question inside the test -- `if
     jtu.test_device_matches(["cpu"]): tol = ...`, device_under_test(),
     the device tags -- gets the true answer (the metal device), unlike
     tagging the device "cpu", which flips those branches too.  Gates of
     other forms (a device_under_test() string compare, a device count) are
     not lifted: such a test stays skipped and its entry reads COVERAGE
     LOST.
  3. RECORDS, per listed test, to $MJ_RUN_ANYWAY_OUT:
       admitted  the gate calls it admitted (site, kind, the predicate's
                 device list and, for a decorator, the listed line's)
       refused   DECORATOR gates it did not admit (a run_on_devices
                 predicate of this test whose line is not listed, whose
                 device list differs from the listed line's, or a nested
                 second request for a listed site whose admission is still
                 active -- why "listed site already admitted (...)"); each
                 decorator admission records concurrent=False; an unlisted
                 in-body test_device_matches call that answered False is a
                 query (answer False), not a refusal -- the judge cites the
                 first such query when a listed test stays skipped
       queries   the test's OTHER device questions (calls from a file of
                 the tests tree to test_device_matches / device_under_test),
                 each with its true answer -- a listed test whose body
                 branches on the device shows up here
       compiles / transfers  with "probe": jax.clear_caches() before the
                 test, then per platform the executables compiled
                 (jax._src.compiler.compile_or_get_cached) and the
                 transfers to a device (pxla.shard_args, dispatch.
                 _device_put_impl) during it -- where the test's arrays
                 live: a test that compiled and placed nothing on "metal"
                 adds no Metal coverage (string arrays on
                 jax.devices("cpu"), DLPack imports of CPU tensors)
       origins   per kind (compiles / transfers) and other platform, who
                 asked for it (_origin): "test" (the test's line names the
                 CPU), "dlpack" (a DLPack import of a CPU tensor), "jax"
                 (jax chose it: scan's numpy constants, or a computation on
                 an array already on the CPU) or "callback" (inside a host
                 callback: jax stages its operands on the CPU device on
                 every backend); first_stack: the first such request's
                 call chain.  The list keeps a test only if it touched
                 metal and ran nothing on the CPU outside host callbacks
                 (no CPU compile but "callback"; no CPU transfer of
                 "test" / "dlpack" origin): jax's own staging of
                 constants is incidental, a CPU computation is not.
       probe_errors  anything the probe could not do (an origin or stack
                 that raised, a failed jax.clear_caches()): the judge reads
                 such an id as unverified (INCOMPLETE)
     plus the ids it selected and deselected and `unlisted_refusals`
     (admissions asked for while no listed test was running: always 0
     unless something calls the gate outside a test).

Nothing here changes a test that is not listed, and the normal pass never
loads this plugin.
"""

import json
import os
import re
import sys

SPEC_ENV = "MJ_RUN_ANYWAY_SPEC"
OUT_ENV = "MJ_RUN_ANYWAY_OUT"

_SPEC = None          # {"tests_dir", "ids": {id: [(rel, line)]}, "probe"}
_STATE = {"current": None, "tests": {}, "selected": [], "deselected": 0,
          "patched": False, "unlisted_refusals": 0, "patch_error": None,
          # {(test id, listed decorator site): [wrapper frames of its
          # admissions]} -- per test, cleared when the test ends
          "active": {}}
_ORIG = {}


def _load_spec():
    global _SPEC
    if _SPEC is None:
        p = os.environ.get(SPEC_ENV)
        if not p:
            _SPEC = {"tests_dir": "", "ids": {}, "probe": False}
        else:
            with open(p) as f:
                d = json.load(f)
            d["ids"] = {k: [(g[0], int(g[1])) for g in v]
                        for k, v in d.get("ids", {}).items()}
            _SPEC = d
    return _SPEC


def _abs(rel):
    return os.path.realpath(os.path.join(_SPEC["tests_dir"], rel))


def _rel(path):
    td = os.path.realpath(_SPEC["tests_dir"]) + os.sep
    p = os.path.realpath(path)
    return p[len(td):] if p.startswith(td) else None


def _rec():
    cur = _STATE["current"]
    return _STATE["tests"].setdefault(cur, {
        "admitted": [], "refused": [], "queries": [],
        "compiles": {}, "transfers": {}})


def _decorator_lines(fn):
    """(file, first decorator line, def line) of the function a
    _device_filter wrapper decorates (inspect.unwrap through functools.wraps
    layers), or None."""
    import inspect
    try:
        orig = inspect.unwrap(fn)
        lines, start = inspect.getsourcelines(orig)
    except (TypeError, OSError, ValueError):
        return None
    for k, ln in enumerate(lines):
        s = ln.lstrip()
        if s.startswith(("def ", "async def ")):
            return orig.__code__.co_filename, start, start + k
    return None


def _gate_site(frame, jtu_file):
    """-> (kind, rel file, line or (lo, hi) decorator range) for the caller
    of test_device_matches, or None when the call is not gate-shaped."""
    code = frame.f_code
    if (os.path.realpath(code.co_filename) == jtu_file and
            getattr(code, "co_qualname", "").startswith("run_on_devices.")):
        w = frame.f_back
        fn = w.f_locals.get("test_method") if w is not None else None
        dl = _decorator_lines(fn) if fn is not None else None
        if dl is None:
            return ("decorator", None, None)
        return ("decorator", _rel(dl[0]), (dl[1], dl[2]))
    rel = _rel(code.co_filename)
    if rel is None:
        return None
    return ("call", rel, frame.f_lineno)


_DEV_RE = re.compile(r"""['"]([A-Za-z0-9_]+)['"]""")


def _decorator_devices(rel, line):
    """The device names of a `@jtu.run_on_devices(...)` source line, or
    None when the line is not one."""
    import linecache
    text = linecache.getline(_abs(rel), line)
    if "run_on_devices(" not in text:
        return None
    args = text.split("run_on_devices(", 1)[1].split(")", 1)[0]
    return _DEV_RE.findall(args)


def _matches(site, gates, devs):
    """-> (the listed site text, the listed line's devices) when this gate
    call is one of the listed gates, else None.  A decorator call is tied to
    ITS decorator: the predicate's own device list (what run_on_devices'
    lambda passes, `devs`) must equal the device names on the listed
    decorator line, and no other run_on_devices line of the same decorator
    block may carry the same list (so a second, unlisted run_on_devices on
    the same def stays truthful)."""
    kind, rel, where = site
    if rel is None:
        return None
    for g_rel, g_line in gates:
        if g_rel != rel:
            continue
        if kind == "decorator" and where[0] <= g_line <= where[1]:
            listed = _decorator_devices(g_rel, g_line)
            if listed is None or listed != list(devs):
                continue
            same = [k for k in range(where[0], where[1] + 1) if k != g_line
                    and _decorator_devices(g_rel, k) == listed]
            if same:
                continue                 # ambiguous: refuse
            return f"{g_rel}:{g_line}", listed
        if kind == "call" and where == g_line:
            return f"{g_rel}:{g_line}", None
    return None


def _site_text(site):
    kind, rel, where = site
    if isinstance(where, tuple):
        return f"{rel}:{where[0]}-{where[1]}"
    return f"{rel}:{where}"


def _patch():
    try:
        import jax._src.test_util as jtu
    except Exception as e:          # nothing to lift; recorded
        _STATE["patch_error"] = repr(e)
        return
    jtu_file = os.path.realpath(jtu.__file__)
    orig_tdm = jtu.test_device_matches
    orig_dut = jtu.device_under_test
    _ORIG.update(test_device_matches=orig_tdm, device_under_test=orig_dut)

    def test_device_matches(device_types):
        real = orig_tdm(device_types)
        cur = _STATE["current"]
        frame = sys._getframe(1)
        if cur is None:
            if not real and getattr(frame.f_code, "co_qualname",
                                    "").startswith("run_on_devices."):
                _STATE["unlisted_refusals"] += 1
            return real
        try:
            return decide(device_types, real, cur, frame)
        except Exception as e:            # never raise into the test
            _rec().setdefault("probe_errors", []).append(repr(e)[:200])
            return real

    def decide(device_types, real, cur, frame):
        site = _gate_site(frame, jtu_file)
        if site is None:
            return real
        rec = _rec()
        devs = list(device_types)
        if real:
            if site[0] == "call":
                rec["queries"].append({"site": _site_text(site),
                                       "call": f"test_device_matches({devs})",
                                       "answer": True})
            return real
        hit = _matches(site, _SPEC["ids"].get(cur, ()), devs)
        if hit and site[0] == "decorator":
            # one ACTIVE admission per listed decorator site and test: while
            # an earlier admission's _device_filter wrapper is still on the
            # stack, a second request under the same name is another,
            # nested gate (a multi-line, aliased or *args run_on_devices the
            # line parser cannot see) -- refused; a later, sequential
            # request (a wrapper that calls the test function again) is the
            # same gate evaluated again -- admitted
            active = _STATE["active"].setdefault((cur, hit[0]), [])
            stack = set()
            f = frame
            while f is not None:
                stack.add(id(f))
                f = f.f_back
            if any(id(w) in stack for w in active):
                rec["refused"].append({"site": hit[0], "kind": "decorator",
                                       "devices": devs,
                                       "why": "listed site already admitted "
                                              "(an admission still active)"})
                return real
            if frame.f_back is not None:
                active.append(frame.f_back)       # the wrapper's frame
        if hit:
            e = {"site": hit[0], "kind": site[0], "devices": devs}
            if hit[1] is not None:
                e["listed_devices"] = hit[1]
            if site[0] == "decorator":
                # judged: an admission while another of the same site was
                # active never happens with this plugin
                e["concurrent"] = False
            rec["admitted"].append(e)
            return True
        entry = {"site": _site_text(site), "kind": site[0], "devices": devs}
        if site[0] == "decorator":
            rec["refused"].append(entry)
        else:
            # an in-body call that is not a listed gate: a gate we were not
            # told about, or a branch -- either way the true answer
            rec["queries"].append({"site": _site_text(site),
                                   "call": f"test_device_matches({devs})",
                                   "answer": False})
        return real

    def device_under_test():
        real = orig_dut()
        if _STATE["current"] is not None:
            rel = _rel(sys._getframe(1).f_code.co_filename)
            if rel is not None:
                _rec()["queries"].append({
                    "site": f"{rel}:{sys._getframe(1).f_lineno}",
                    "call": "device_under_test()", "answer": real})
        return real

    jtu.test_device_matches = test_device_matches
    jtu.device_under_test = device_under_test
    _STATE["patched"] = True

    if _SPEC.get("probe"):
        try:
            from jax._src import compiler, dispatch
            from jax._src.interpreters import pxla
        except Exception as e:
            _STATE["patch_error"] = f"probe: {e!r}"
            return
        orig_cc = compiler.compile_or_get_cached
        orig_sa = pxla.shard_args
        orig_dp = dispatch._device_put_impl
        from jax._src import core as _jcore

        def count(kind, platform):
            # the probe only observes: it must never raise into jax
            try:
                _count(kind, platform)
            except Exception as e:        # recorded, never propagated
                _rec().setdefault("probe_errors", []).append(repr(e)[:200])

        def _count(kind, platform):
            rec = _rec()
            c = rec[kind]
            c[platform] = c.get(platform, 0) + 1
            if platform != "metal":
                # who asked for the other device (_origin), per kind; an
                # origin that cannot be computed is "unknown", which the
                # judge counts as the test's own CPU work (fail closed)
                o = rec.setdefault("origins", {}).setdefault(
                    kind, {}).setdefault(platform, {})
                try:
                    w = _origin(sys._getframe(3))
                except Exception as e:
                    w = "unknown"
                    rec.setdefault("probe_errors", []).append(
                        f"origin: {e!r}"[:200])
                o[w] = o.get(w, 0) + 1
                # the first such request's call chain, for the reviewer
                st = rec.setdefault("first_stack", {})
                if platform not in st:
                    try:
                        st[platform] = _stack(sys._getframe(3))
                    except Exception as e:
                        st[platform] = [f"<stack failed: {e!r}>"[:200]]

        def compile_or_get_cached(backend, *a, **k):
            if _STATE["current"] is not None:
                count("compiles", getattr(backend, "platform", "?"))
            return orig_cc(backend, *a, **k)

        def shard_args(shardings, *a, **k):
            if _STATE["current"] is not None:
                for s in shardings:
                    try:
                        p = next(iter(s.device_set)).platform
                    except Exception:
                        p = "?"
                    count("transfers", p)
            return orig_sa(shardings, *a, **k)

        def _device_put_impl(x, *a, device=None, **k):
            # a memory-space target (jax.memory.Space.Device / Host: no
            # platform, no device set) is not counted: jax serves that put
            # through apply_primitive, whose compile and transfer the probe
            # counts on the real platform downstream
            if isinstance(device, getattr(_jcore, "MemorySpace", ())):
                return orig_dp(x, *a, device=device, **k)
            if _STATE["current"] is not None and device is not None:
                try:
                    d = getattr(device, "sharding", device)   # a Format
                    p = (d.platform if hasattr(d, "platform")
                         else next(iter(d.device_set)).platform)
                except Exception:
                    p = "?"
                count("transfers", p)
            return orig_dp(x, *a, device=device, **k)

        compiler.compile_or_get_cached = compile_or_get_cached
        pxla.shard_args = shard_args
        dispatch._device_put_impl = _device_put_impl


_CALLBACK_FILES = (os.path.join("jax", "_src", "callback.py"),
                   os.path.join("jax", "_src", "debugging.py"))
_DLPACK_FILES = (os.path.join("jax", "_src", "dlpack.py"),)


def _stack(frame, n=12):
    """The call chain from `frame` outwards, short (tests-tree-relative or
    the last three path parts), for the reviewer."""
    out = []
    while frame is not None and len(out) < n:
        f = frame.f_code.co_filename
        r = _rel(f)
        short = r if r is not None else "/".join(f.split(os.sep)[-3:])
        out.append(f"{short}:{frame.f_lineno} {frame.f_code.co_name}")
        frame = frame.f_back
    return out


def _origin(frame):
    """Who asked for a device other than metal, walking out from the request:
      "callback"  the request is made inside a host callback (callback.py /
                  debugging.py is on the stack, at any depth -- the callback
                  body itself may be test code): jax stages callback
                  operands on the CPU device on every backend -- incidental;
      "dlpack"    jax's DLPack import (dlpack.py: the array lands on the
                  device its producer names, a CPU tensor on CPU);
      "test"      the innermost frame of the tests tree names the CPU in its
                  source line (jax.devices("cpu"), device_type="cpu", ...);
      "jax"       anything else from a test: jax chose the CPU device by
                  itself (scan stages numpy constants there; a computation
                  on an array that already lives on the CPU);
      "other"     no frame of the tests tree on the stack."""
    import linecache
    first_test, dl = None, False
    while frame is not None:
        f = frame.f_code.co_filename
        if f.endswith(_CALLBACK_FILES):
            return "callback"
        if f.endswith(_DLPACK_FILES) and first_test is None:
            dl = True
        if first_test is None and _rel(f) is not None:
            first_test = frame
        frame = frame.f_back
    if first_test is None:
        return "other"
    if dl:
        return "dlpack"
    line = linecache.getline(first_test.f_code.co_filename,
                             first_test.f_lineno or 0).lower()
    return "test" if "cpu" in line else "jax"


def pytest_collection_modifyitems(session, config, items):
    ids = _load_spec()["ids"]
    keep, drop = [], []
    for it in items:
        (keep if config.cwd_relative_nodeid(it.nodeid) in ids
         else drop).append(it)
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep
    _STATE["selected"] = [config.cwd_relative_nodeid(it.nodeid) for it in keep]
    _STATE["deselected"] = len(drop)


def pytest_collection_finish(session):
    _load_spec()
    if _SPEC["ids"]:
        _patch()


def _hookwrapper(f):
    import pytest
    return pytest.hookimpl(hookwrapper=True, tryfirst=True)(f)


@_hookwrapper
def pytest_runtest_protocol(item, nextitem):
    nid = item.config.cwd_relative_nodeid(item.nodeid)
    listed = nid in _load_spec()["ids"]
    if listed:
        _STATE["current"] = nid
        rec = _rec()
        if _SPEC.get("probe") and _STATE["patched"]:
            try:
                import jax
                jax.clear_caches()
            except Exception as e:
                # stale executables could then run uncounted: recorded,
                # and the judge reads the id as unverified
                rec.setdefault("probe_errors", []).append(
                    f"clear_caches: {e!r}"[:200])
    try:
        yield
    finally:
        _STATE["current"] = None
        _STATE["active"].clear()


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get(OUT_ENV)
    if not out:
        return
    spec = _load_spec()
    with open(out, "w") as f:
        json.dump({"listed": sorted(spec["ids"]),
                   "selected": _STATE["selected"],
                   "deselected": _STATE["deselected"],
                   "patched": _STATE["patched"],
                   "patch_error": _STATE["patch_error"],
                   "probe": bool(spec.get("probe")),
                   "unlisted_refusals": _STATE["unlisted_refusals"],
                   "tests": _STATE["tests"]}, f, indent=0)
