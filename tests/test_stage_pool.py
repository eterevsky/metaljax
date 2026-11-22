"""The host-transfer staging pool (plugin-native/runtime/stage_pool.h).

A host transfer stages the caller's bytes in a block that becomes the device
array's storage and is given back when the array dies.  Through 0.12.0a1
that block came from malloc, and macOS 26's allocator (xzone) keeps a freed
block of 2 MiB to 4 GiB in its "huge cache": still in the process footprint,
out of reach of every reclaim step the memory governor has.  So under a
budget the governor enforces, "put 2 GB, delete, put 2 GB" was REFUSED
(RESOURCE_EXHAUSTED after the 5 s stall) although the second put would
have reused the kept block, and a 0.9 GB put or an on-device program in
that state were refused the same way (notes/staging-pool-2026-11.md;
logs/jax0120/stagepool/gov_probe-before.log).

Blocks of 2 MiB and more now come from the plugin's own pool, which the
governor sees.  Pinned here, each in a fresh interpreter under a TIGHT
budget (METALJAX_MEM_BUDGET_MB = a calibrated base footprint + a little;
only that line armed, as the original probe ran):
  * the same-size re-put after a delete fits, without the governor's hard
    line (the reused block is taken off what the transfer admits), with
    values right against the CPU backend;
  * a smaller put and an on-device program in that state fit too: the hard
    line unmaps the pool and says so;
  * a refusal names the part of the footprint nobody in the process can
    give back -- a host array the program freed, kept by the allocator --
    and MallocLargeCache=0 as the way out, which the same steps then show
    working;
  * ...and counts a staging block the refused transfer had already taken
    from the pool as metaljax's, not as that hidden part;
  * the pool is bounded: many put+delete cycles of mixed sizes keep no more
    than its byte cap, and under a tight budget with the default cap they
    run without a refusal;
  * the pool gives its blocks back on its own: an idle process is back at
    its base footprint once the idle limit has passed;
  * transfers and deletes from several threads at once (a block is given
    back on whatever thread drops the array), values right;
  * an emulated narrow-float transfer through pooled blocks, read back
    byte for byte.
On frozen-j012-merge19-ec64bf6c (b2219fd, before the pool) every test fails
but the threads and narrow-float cases, which pin the pool's own paths
rather than the bug and pass there too (logs/jax0120/stagepool/round2/).
Two of the failures there rest on this macOS release's allocator keeping
freed blocks (the cap and refusal tests); the refusal test skips, with the
reason, where a freed 2 GB host block is not kept.
"""

import re
import textwrap

import pytest

from test_gc_hook import _child

# The child's own footprint (phys_footprint, what the budget line reads), in
# MB, and the 2 GB host array every budgeted child holds -- the calibration
# child builds the same, so the base it reports is the state the test
# child's first transfer starts from.  Host arrays are filled in 1 MB pieces:
# a whole-array numpy temporary of 2 MiB or more, once freed, is itself a
# block the allocator keeps in the footprint -- the very effect under test,
# here in the harness.
_FOOT = textwrap.dedent("""
    import ctypes
    _libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    def fp_mb():
        info = (ctypes.c_uint64 * 32)()
        _libc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(info))
        return info[9] / float(1 << 20)

    np.asarray(jax.device_put(np.ones(4, np.float32), dev))   # client up
    GB = 1 << 30

    def pattern(nbytes):
        h = np.empty(nbytes // 4, np.float32)
        for i in range(0, h.size, 1 << 18):
            j = min(i + (1 << 18), h.size)
            h[i:j] = np.arange(i, j, dtype=np.uint32) % 4093
        return h
""")

_HOST2 = _FOOT + textwrap.dedent("""
    host2 = pattern(2 * GB)
    gc.collect()
""")

_CALIB = textwrap.dedent("""
    report(base_mb=fp_mb())
""")

# Only the per-process budget line: the machine-wide lines read other
# processes, which a test cannot hold still.
_LINES = {"METALJAX_MEM_SYS_MB": "0", "METALJAX_MEM_FREE_FLOOR_MB": "0",
          "METALJAX_MEMDBG": "1"}

_bases = {}


def _budget(prep, headroom_mb):
    """The budget for a child that runs `prep` first: its calibrated
    footprint plus `headroom_mb`."""
    if prep not in _bases:
        res = _child(prep + _CALIB, env=dict(_LINES))
        _bases[prep] = int(res["base_mb"])
    return _bases[prep] + headroom_mb


def _sample_check():
    # Values against the CPU backend: every 4096th element of the Metal
    # array, doubled on Metal, against the same elements doubled on CPU.
    # (Not the whole array on CPU: a 2 GB CPU copy would itself be a freed
    # host block the allocator keeps, in the footprint the budget reads.)
    return textwrap.dedent("""
        cpu = jax.devices("cpu")[0]
        _dbl = jax.jit(lambda x: x * 2)
        _pick = jax.jit(lambda x: x[::4096] * 2)
        def right(a, h):
            got = np.asarray(_pick(a))
            want = np.asarray(_dbl(jax.device_put(np.ascontiguousarray(
                h[::4096]), cpu)))
            return bool(np.array_equal(got, want))
    """)


_REPUT = _HOST2 + _sample_check() + textwrap.dedent("""
    def put(h):
        t0 = time.perf_counter()
        try:
            a = jax.device_put(h, dev)
            np.asarray(a[:1])
            return a, None, (time.perf_counter() - t0) * 1e3
        except Exception as e:
            return None, str(e)[:600], (time.perf_counter() - t0) * 1e3

    a, err0, ms0 = put(host2)
    ok0 = err0 is None and right(a, host2)
    a.delete(); del a
    after_delete = fp_mb()
    b, err1, ms1 = put(host2)
    ok1 = err1 is None and right(b, host2)
    report(err0=err0, err1=err1, ms0=ms0, ms1=ms1, ok0=ok0, ok1=ok1,
           after_delete_mb=after_delete)
""")


def test_same_size_reput_after_delete_fits():
    """Put 2 GB, delete it, put 2 GB again under a budget of base + 2.5 GB:
    admitted at once -- no hard line, no stall -- and right.  Before the
    pool: RESOURCE_EXHAUSTED after the 5 s stall ('this process would hold
    6.2 GB, over the 4.6 GB ... budget')."""
    budget = _budget(_HOST2, 2560)
    res, out = _child(_REPUT, env=dict(_LINES, METALJAX_MEM_BUDGET_MB=str(budget)),
                      log=True)
    print(res)
    assert res["err0"] is None and res["ok0"], res
    assert res["err1"] is None, res["err1"]
    assert res["ok1"], "the re-put's values differ from the CPU backend's"
    assert res["ms1"] < 2000, f"the re-put stalled: {res['ms1']:.0f} ms"
    # The reused block was taken off what the transfer admitted: the
    # governor never reached its hard line (where it would have unmapped the
    # pool and let the put through anyway, a reclaim later).
    hard = [ln for ln in out.splitlines() if "[metaljax-gov] hard line" in ln
            or "reclaimed: hard line" in ln]
    assert not hard, hard


_OTHER_AFTER_DELETE = _HOST2 + _sample_check() + textwrap.dedent("""
    import jax.numpy as jnp
    res = {}
    a = jax.device_put(host2, dev); np.asarray(a[:1]); a.delete(); del a
    host09 = host2[: int(0.9 * GB) // 4]          # a view: no new host memory
    try:
        c = jax.device_put(host09, dev)
        res["small_ok"] = right(c, host09)
        c.delete(); del c
    except Exception as e:
        res["small_err"] = str(e)[:600]
    # ...and the same state again for a program that stages nothing.  (Its
    # own try: before the pool this put was refused as well, and the program
    # below must still run to show it refused too.)
    try:
        a = jax.device_put(host2, dev); np.asarray(a[:1]); a.delete(); del a
    except Exception as e:
        res["put2_err"] = str(e)[:600]
    try:
        z = jax.jit(lambda: jnp.arange(GB // 4, dtype=jnp.float32) % 7,
                    device=dev)()
        y = jax.jit(lambda x: x * 2)(z)
        want = (np.arange(0, GB // 4, 4096) % 7).astype(np.float32) * 2
        res["exec_ok"] = bool(np.array_equal(np.asarray(y[::4096]), want))
    except Exception as e:
        res["exec_err"] = str(e)[:600]
    report(**res)
""")


def test_hard_line_unmaps_the_staging_pool():
    """After 'put 2 GB, delete' a 0.9 GB put (which cannot reuse the 2 GB
    block) and a 1 GB on-device program fit under base + 2.5 GB: the
    governor's hard line unmaps the pool, and its narration says how much.
    Before the pool: both RESOURCE_EXHAUSTED after the 5 s stall (and the
    second 2 GB put between them too)."""
    budget = _budget(_HOST2, 2560)
    res, out = _child(_OTHER_AFTER_DELETE,
                      env=dict(_LINES, METALJAX_MEM_BUDGET_MB=str(budget)),
                      log=True)
    print({k: (v[:200] if isinstance(v, str) else v) for k, v in res.items()})
    refused = [k for k in ("small_err", "put2_err", "exec_err") if k in res]
    assert not refused, {k: res[k] for k in refused}
    assert res["small_ok"] and res["exec_ok"], res
    unmapped = [float(x) for x in re.findall(
        r"reclaimed: hard line .*staging pool ([\d.]+) GB unmapped", out)]
    assert unmapped and max(unmapped) >= 1.9, (
        f"the hard line did not unmap the 2 GB block: {unmapped}")


_FREED_HOST = _HOST2 + textwrap.dedent("""
    # A host array the PROGRAM frees: the allocator keeps its block (unless
    # MallocLargeCache=0), where no reclaim in the process can reach it.
    before = fp_mb()
    tmp = np.ones((2 * GB) // 4, np.float32)
    del tmp
    gc.collect()
    kept = fp_mb() - before
    try:
        a = jax.device_put(host2, dev)
        np.asarray(a[:1])
        report(err=None, kept_mb=kept)
    except Exception as e:
        report(err=str(e)[:2000], kept_mb=kept)
""")

# The refusal's split of what the process holds, in GB: footprint, live
# MLX arrays, MLX's cache, the staging pool's kept blocks, staging blocks
# metaljax holds that MLX does not count, and the rest.
_SPLIT = re.compile(
    r"this process holds ([\d.]+) GB \(([\d.]+) GB in live MLX arrays, "
    r"([\d.]+) GB in MLX's buffer cache, ([\d.]+) GB kept in the "
    r"host-transfer staging pool, ([\d.]+) GB in staging blocks of transfers "
    r"under way and unused tails of reused ones, ([\d.]+) GB other\)\.")


def test_refusal_names_the_hidden_footprint():
    """A 2 GB host array the program built and freed, then a 2 GB put under
    base + 2.5 GB: refused (nothing in the process can give the freed block
    back), and the refusal says where the footprint is -- the part held by
    neither MLX nor the staging pool, by size -- and names MallocLargeCache=0;
    with MallocLargeCache=0 in the environment the same steps fit.  Before:
    the refusal named an 'other' with no way out."""
    budget = _budget(_HOST2, 2560)
    env = dict(_LINES, METALJAX_MEM_BUDGET_MB=str(budget),
               METALJAX_MEM_STALL_MS="500")
    res = _child(_FREED_HOST, env=env)
    print(res)
    if res["kept_mb"] < 1800:
        # A property of the OS, not of the plugin: this allocator returned
        # the freed block at once, so there is no hidden part to name.
        pytest.skip(f"the allocator did not keep a freed 2 GB host block "
                    f"(footprint +{res['kept_mb']:.0f} MB after the free)")
    err = res["err"]
    assert err is not None, ("the put fit although a freed 2 GB host block "
                             f"was kept (+{res['kept_mb']:.0f} MB)")
    assert "RESOURCE_EXHAUSTED" in err, err
    m = _SPLIT.search(err)
    assert m, err
    other = float(m.group(6))
    assert other >= 1.8, ("the freed 2 GB host block is not in the 'other' "
                          f"part: {err}")
    assert re.search(r"The other ([\d.]+) GB is held by neither MLX nor "
                     r"metaljax", err), err
    assert "MallocLargeCache=0" in err, err
    # ...and the way out works: the freed block goes back at once.
    res0 = _child(_FREED_HOST, env=dict(env, MallocLargeCache="0"))
    print(res0)
    assert res0["err"] is None, res0["err"]


_RESERVED = _HOST2 + textwrap.dedent("""
    GB4 = GB // 4
    a = jax.device_put(host2[:GB4], dev); np.asarray(a[:1])      # 1 GB, kept
    b = jax.device_put(host2[GB4:2 * GB4], dev); np.asarray(b[:1])
    b.delete(); del b                    # its 1 GB block, kept by the pool
    gc.collect()
    filler = pattern(int(1.2 * GB))      # the program's own host memory
    try:
        c = jax.device_put(host2[:GB4], dev)   # reuses b's block
        np.asarray(c[:1])
        report(err=None)
    except Exception as e:
        report(err=str(e)[:3000])
""")


def test_refusal_counts_a_reserved_staging_block_as_metaljax():
    """1 GB kept on the device, a 1 GB array deleted (its block kept by the
    pool), 1.2 GB of the program's own host memory, then a 1 GB put under
    base + 2.5 GB: the put takes the kept block BEFORE its admit (so the
    governor's hard line cannot unmap it), wants nothing new, and is refused
    because the program's host memory put the process over the line.  The
    refusal counts that taken block -- resident, metaljax's, not yet any
    array's -- as the staging pool's, not in the part 'held by neither MLX
    nor metaljax', and says the step needs no new memory rather than
    'Needed 0.0 GB more'.  (The first draft of the pool put the block in
    that part: 4.4 GB 'other' of which 1.0 GB was metaljax's own block;
    logs/jax0120/stagepool/review-correctness/msg-reserved.log.)"""
    budget = _budget(_HOST2, 2560)
    env = dict(_LINES, METALJAX_MEM_BUDGET_MB=str(budget),
               METALJAX_MEM_STALL_MS="500")
    res = _child(_RESERVED, env=env)
    print(res)
    err = res["err"]
    assert err is not None and "RESOURCE_EXHAUSTED" in err, (
        f"the put fit over the program's host memory: {err}")
    m = _SPLIT.search(err)
    assert m, err
    foot, live, cache, kept, held, other = (float(g) for g in m.groups())
    assert held >= 0.9, (f"the 1 GB block the transfer took is not counted "
                         f"as the staging pool's ({held} GB): {err}")
    # The rest is the runtime plus the 1.2 GB of host memory -- not the block.
    assert other <= foot - live - held + 0.1, err
    assert "Needed 0.0 GB more" not in err, err
    assert "needs no memory the process does not already hold" in err, err


_IDLE = _HOST2 + textwrap.dedent("""
    base = fp_mb()
    a = jax.device_put(host2, dev); np.asarray(a[:1]); a.delete(); del a
    t0 = time.time()
    gc.collect()
    seen = {}
    for at in (1, 13):
        time.sleep(max(0.0, t0 + at - time.time()))
        seen[at] = fp_mb() - base
    report(at1_mb=seen[1], at13_mb=seen[13])
""")


def test_an_idle_pool_gives_its_blocks_back():
    """Put 2 GB, delete, then do nothing: a second later the block is still
    kept (the next put of that size would reuse it); 13 s later -- past the
    10 s idle limit -- it has been unmapped and the footprint is back at
    base, with no call from the program and no memory pressure.  Before the
    pool, the allocator kept such a block for as long as the process stayed
    idle (+2049 MB for 140 s and more: logs/jax0120/answers-1109/
    q16-allocator/mprobe2-1x2g-300s.log); the first draft of the pool kept it
    until the governor needed the memory."""
    res = _child(_IDLE, timeout=120)
    print(res)
    assert res["at1_mb"] >= 1800, (
        f"the block was not kept for reuse: +{res['at1_mb']:.0f} MB at 1 s")
    assert res["at13_mb"] <= 256, (
        f"+{res['at13_mb']:.0f} MB still held 13 s after the delete")


_CYCLES = _FOOT + _sample_check() + textwrap.dedent("""
    import random
    rnd = random.Random(7)
    host = pattern(MAXB)
    gc.collect()
    start = fp_mb()
    errors, wrong, peak = [], 0, 0.0
    for i in range(CYCLES):
        n = rnd.randrange(2 << 20, MAXB, 4096) // 4
        h = host[:n]                       # a view: no new host memory
        try:
            a = jax.device_put(h, dev)
            peak = max(peak, fp_mb() - start)
            a.delete(); del a
        except Exception as e:
            errors.append(str(e)[:300])
    held = fp_mb() - start
    # Values after the footprint is read: a check compiles for its shape and
    # leaves its program's buffers in MLX's cache (~25 MB a check at these
    # sizes: logs/jax0120/stagepool/cycles_diag.log), footprint that is not
    # the staging pool's.  Eight more cycles, each checked.
    for i in range(8):
        n = rnd.randrange(2 << 20, MAXB, 4096) // 4
        try:
            a = jax.device_put(host[:n], dev)
            wrong += not right(a, host[:n])
            a.delete(); del a
        except Exception as e:
            errors.append(str(e)[:300])
    report(errors=errors[:3], n_errors=len(errors), wrong=wrong,
           held_mb=held, peak_mb=peak, start_mb=start)
""")


def test_pool_keeps_no_more_than_its_cap():
    """200 put+delete cycles of random sizes from 2 to 128 MB with the pool
    capped at 256 MB: afterwards the process holds at most the cap (plus
    64 MB of allocator noise) over where it started, values right.  Before
    the pool the allocator kept the freed blocks, a gigabyte and more."""
    body = _CYCLES.replace("MAXB", str(128 << 20)).replace("CYCLES", "200")
    res = _child(body, env={"METALJAX_STAGE_POOL_MB": "256"})
    print(res)
    assert res["n_errors"] == 0 and res["wrong"] == 0, res
    assert res["held_mb"] <= 256 + 64, (
        f"{res['held_mb']:.0f} MB held after the cycles, over the 256 MB cap")


def test_mixed_cycles_under_a_tight_budget():
    """300 put+delete cycles of random sizes from 2 to 512 MB under a
    budget of base + 1.5 GB, with the pool's default 4 GB cap: never
    refused -- the pool fills to the budget and the hard line unmaps it --
    and values right.  Before the pool the freed blocks the allocator kept
    pushed the footprint over the budget, where nothing could reclaim them."""
    body = _CYCLES.replace("MAXB", str(512 << 20)).replace("CYCLES", "300")
    prep = body.split("gc.collect()")[0] + "gc.collect()\n"
    budget = _budget(prep, 1536)
    res = _child(body, env=dict(_LINES, METALJAX_MEM_BUDGET_MB=str(budget),
                                METALJAX_MEM_STALL_MS="1000"), timeout=600)
    print({k: v for k, v in res.items() if k != "errors"}, res["errors"])
    assert res["n_errors"] == 0, res["errors"]
    assert res["wrong"] == 0, res


_THREADS = _FOOT + textwrap.dedent("""
    import queue, random
    host = pattern(40 << 20)
    double = jax.jit(lambda x: x[::1024] * 2)
    drops = queue.Queue()
    wrong, errors = [0], []
    lock = threading.Lock()

    def worker(t):
        rnd = random.Random(t)
        for i in range(40):
            n = rnd.randrange(2 << 20, 40 << 20, 4096) // 4
            off = rnd.randrange(0, 1024)
            h = host[off:off + n - 1024]
            try:
                a = jax.device_put(h, dev)
                if not np.array_equal(np.asarray(double(a)), h[::1024] * 2):
                    with lock:
                        wrong[0] += 1
                drops.put(a)            # deleted on another thread
            except Exception as e:
                with lock:
                    errors.append(str(e)[:300])

    def dropper():
        while True:
            a = drops.get()
            if a is None:
                return
            a.delete()

    ds = [threading.Thread(target=dropper) for _ in range(2)]
    ws = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
    for th in ds + ws:
        th.start()
    for th in ws:
        th.join()
    for _ in ds:
        drops.put(None)
    for th in ds:
        th.join()
    report(wrong=wrong[0], errors=errors[:3], n_errors=len(errors))
""")


def test_transfers_and_deletes_from_several_threads():
    """Six threads transfer pooled-size arrays (2-40 MB) and check them while
    two others delete them: a block is given back on whatever thread drops
    its array, racing the other threads' takes.  Every value right, nothing
    raised, nothing hung (the child's timeout)."""
    res = _child(_THREADS, timeout=300)
    print(res)
    assert res["n_errors"] == 0, res["errors"]
    assert res["wrong"] == 0, res


_NARROW = _FOOT + textwrap.dedent("""
    import ml_dtypes
    codes = (np.arange(3 << 20, dtype=np.uint32) % 120 + 8).astype(np.uint8)
    host = codes.view(ml_dtypes.float8_e4m3fn)      # 3 MB of codes
    same = []
    for i in range(4):          # each through blocks the last one gave back
        a = jax.device_put(host, dev)
        back = np.asarray(a)
        same.append(bool(np.array_equal(back.view(np.uint8), codes)))
        a.delete(); del a
    cpu = np.asarray(jax.device_put(host, jax.devices("cpu")[0]).astype(
        np.float32))
    a = jax.device_put(host, dev)
    on = np.asarray(a.astype(np.float32))
    report(same=same, values=bool(np.array_equal(on, cpu, equal_nan=True)))
""")


def test_emulated_narrow_float_through_the_pool():
    """A 3 MB float8_e4m3fn array (3 MB of codes staged, 6 MB decoded: both
    pooled blocks) put and deleted four times, each time read back byte for
    byte, and its values against the CPU backend's."""
    res = _child(_NARROW)
    print(res)
    assert all(res["same"]), res
    assert res["values"], res
