"""A host transfer the machine refuses is RESOURCE_EXHAUSTED, not an exception.

2026-11-07, on a machine whose Metal driver refused new buffers
(logs/jax0120/donfollow/p1/allocprobe.log): `jax.device_put` of a 64-element
float32 array raised a bare `RuntimeError: [malloc] Unable to allocate 256
bytes.` -- an MLX exception that escaped the plugin's BufferFromHostBuffer
and crossed the PJRT C API, which does not catch (in jax a RuntimeError, in
another embedder std::terminate).  It left the transfer's staging block
leaked and the caller's host-buffer callback never run.

MLX makes a transfer's array by wrapping the staging block as a no-copy
Metal buffer, which Metal's live-buffer limit does not count; a machine that
refuses buffers refuses that wrap, and MLX falls back to a buffer of its own
-- the allocation that throws.  Here, in a child at a LOWERED cap (the
interposer of tests/test_gc_hook.py, "the cap the children meet": never the
real one), the interposer refuses the wrap (`metaljax_test_refuse_nocopy`)
and the cap refuses the fallback.  Pinned:
  * the device_put raises jax's runtime error, RESOURCE_EXHAUSTED by name;
  * the host array's reference count does not grow over refused transfers
    (a guard only: jax 0.12 hands this plugin no reference for the callback
    to drop, so the count held steady before the fix too -- that the
    callback runs exactly once is pinned in //metal:buffer_layout_test);
  * once the live arrays are dropped the same process transfers and computes
    right, by MLX's fallback copy and by the wrap.
Before the fix (frozen-j012-merge15-69d44675): a bare RuntimeError naming
the cap, on every one of the refused transfers (logs/jax0120/putcatch/).
"""

import textwrap

from test_gc_hook import _child

_PUT_AT_CAP = textwrap.dedent("""
    import ctypes
    lib = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"])
    refuse = lib.metaljax_test_refuse_nocopy
    refused = ctypes.c_int.in_dll(lib, "metaljax_test_nocopy_refused")
    host = np.arange(64, dtype=np.float32)
    warm = np.asarray(jax.device_put(host, dev) * 2)       # off the cap
    make = jax.jit(lambda b: [b + i for i in range(sz(2000))])
    base = jax.device_put(np.ones(8, np.float32), dev)
    keep, cap_err = [], None
    try:
        while len(keep) < 2000:     # live arrays up to Metal's (lowered) cap
            keep.append(make(base))
    except Exception as e:
        cap_err = str(e)[:300]

    def put(x):
        try:
            return np.asarray(jax.device_put(x, dev)), None
        except Exception as e:
            return None, {"type": type(e).__name__,
                          "mro": [c.__name__ for c in type(e).__mro__],
                          "text": str(e)[:400]}

    swapped = refuse(1)
    wraps0 = refused.value
    # The failed execute gave its own buffers back: top the cap up with the
    # very transfer under test, held, until the cap refuses one.
    rc_base = sys.getrefcount(host)
    topped, got, err = [], None, None
    while err is None and len(topped) < sz(100000):
        try:
            topped.append(jax.device_put(host, dev))
        except Exception as e:
            err = {"type": type(e).__name__,
                   "mro": [c.__name__ for c in type(e).__mro__],
                   "text": str(e)[:400]}
    n_topped = len(topped)
    rc0 = sys.getrefcount(host)
    got, err1 = put(host)
    rc1 = sys.getrefcount(host)
    wraps = refused.value - wraps0
    errors = [put(host)[1] for _ in range(50)]      # many refusals, one process
    rc2 = sys.getrefcount(host)
    del keep, topped
    after_copied = put(host)[0]                     # the fallback copy
    refuse(0)
    after_wrapped = put(host)[0]                    # the wrap
    doubled = np.asarray(jax.device_put(host, dev) * 2)
    report(swapped=swapped, cap_err=cap_err, got=got is not None, err=err,
           err1=err1, topped=n_topped, rc_base=rc_base, rc0=rc0, rc1=rc1,
           rc2=rc2, wraps=wraps,
           all_exhausted=all(e is not None and
                             e["text"].startswith("RESOURCE_EXHAUSTED")
                             for e in errors),
           after_copied=after_copied is not None and
                        bool(np.array_equal(after_copied, host)),
           after_wrapped=after_wrapped is not None and
                         bool(np.array_equal(after_wrapped, host)),
           doubled=bool(np.array_equal(doubled, host * 2)))
""")


def test_a_refused_host_transfer_is_resource_exhausted():
    """`jax.device_put` of a 64-element float32 array at the cap, its wrap
    refused: jax's runtime error, RESOURCE_EXHAUSTED by name (before the
    fix: a bare RuntimeError naming the cap), on each of 50 more; and once
    the live arrays are dropped, transfers and an execute right in the same
    process."""
    res = _child(_PUT_AT_CAP, cap=True)
    print(res)
    assert res["swapped"] == 0, res        # the interposer's switch took
    assert res["cap_err"] and "RESOURCE_EXHAUSTED" in res["cap_err"], res
    assert not res["got"], res
    err = res["err"]
    assert err is not None, res
    assert "JaxRuntimeError" in err["mro"] or "XlaRuntimeError" in err["mro"], (
        f"a {err['type']} escaped, not jax's runtime error: {err['text']}")
    assert err["text"].startswith("RESOURCE_EXHAUSTED"), err
    assert res["wraps"] >= 1, res           # MLX really took the fallback
    assert res["all_exhausted"], res
    assert res["rc1"] == res["rc0"] and res["rc2"] == res["rc0"], (
        "refused transfers kept references to the host array", res)
    assert res["after_copied"] and res["after_wrapped"], res
    assert res["doubled"], res
